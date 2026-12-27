import sys
sys.path.append('..')
import argparse
import logging
import math
import os
from pathlib import Path

import torch
import transformers
import numpy as np
from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import diffusers
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    cast_training_params,
)
from diffusers.utils import check_min_version, is_wandb_available, convert_unet_state_dict_to_peft
from diffusers.utils.torch_utils import is_compiled_module

from data.dataset_layered import LVOI_Dataset_VE
from utils.visualization import data_visualization

# kyujinpy: wan version
from diffusers import (
    AutoencoderKLWan,
    AutoencoderKLWan_RGBA,
    UniPCMultistepScheduler,
    WanVACEPipeline,
    UniconWanVACETransformer3DModel_Compact,
    WanVACETransformer3DModel,
)

from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict, get_peft_model
from transformers import AutoTokenizer, T5EncoderModel, T5Tokenizer

from safetensors.torch import save_file, load_file

# if is_wandb_available():
#     import wandb

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.31.0.dev0")

logger = get_logger(__name__)


def get_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script for CogVideoX.")

    # kyujin add
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=None,
        required=True,
        help="lora rank",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=None,
        required=True,
        help="lora alpha",
    )
    parser.add_argument(
        "--dora_rank",
        type=int,
        default=None,
        required=True,
        help="lora rank",
    )
    parser.add_argument(
        "--dora_alpha",
        type=int,
        default=None,
        required=True,
        help="lora alpha",
    )
    parser.add_argument(
        "--x_lora_target_modules",
        type=str,
        default=None,
        required=True,
        help="lora_target_modules",
    )
    parser.add_argument(
        "--x_lora_joint_modules",
        type=str,
        default=None,
        required=True,
        help="lora_target_modules",
    )
    parser.add_argument(
        "--y_dora_target_modules",
        type=str,
        default=None,
        required=True,
        help="dora_target_modules",
    )
    parser.add_argument(
        "--y_dora_joint_modules",
        type=str,
        default=None,
        required=True,
        help="dora_target_modules",
    )
    
    parser.add_argument(
        "--ve_threshold",
        type=float,
        default=0.0,
        help="ve_threshold",
    )
    parser.add_argument(
        "--flow_shift",
        type=float,
        default=5.0,
        help="scheduler flow shift",
    )
    parser.add_argument("--wandb_name", type=str, default=None, help="Run name in Project")
    parser.add_argument("--dataset_name", type=str, default=None, help="dataset_name")
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )

    parser.add_argument(
        "--using_dora_lora",
        action="store_true",
        help="apply dora both",
    )
    parser.add_argument(
        "--rgba_vae_checkpoint",
        type=str,
        default=None,
    )

    # Model information
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--controlnet_transformer_num_layers",
        type=int,
        default=2,
        required=False,
        help=("Count of controlnet blocks."),
    )
    parser.add_argument(
        "--downscale_coef",
        type=int,
        default=8,
        required=False,
        help=("Downscale coef as encoder decreases resolutio before apply transformer."),
    )
    parser.add_argument(
        "--controlnet_input_channels",
        type=int,
        default=3,
        required=False,
        help=("Controlnet encoder input channels."),
    )
    parser.add_argument(
        "--controlnet_weights",
        type=float,
        default=1.0,
        required=False,
        help=("Controlnet blocks weight."),
    )
    parser.add_argument(
        "--controlnet_stride",
        type=int,
        default=1,
        required=False,
        help=("Controlnet block stride. Controlnet block is applied each N step."),
    )
    parser.add_argument(
        "--save_checkpoint_postfix",
        type=str,
        default="",
        required=False,
        help=("Postfix for model .pt checkpoint."),
    )
    parser.add_argument(
        "--init_from_transformer",
        action="store_true",
        help="Whether or not load start controlnet parameters from transformer model.",
    )
    parser.add_argument(
        "--pretrained_controlnet_path",
        type=str,
        default=None,
        required=False,
        help=("Path to controlnet .pt checkpoint."),
    )
    parser.add_argument(
        "--weighting_scheme",
        type=str,
        default="none",
        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"],
        help=('We default to the "none" weighting scheme for uniform sampling and uniform loss'),
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    # Training information
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--dataset_folder",
        type=str,
        default="",
        help="The dataset folder",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=4, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform. If provided, overrides `--num_train_epochs`.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints can be used both as final"
            " checkpoints in case they are better than the last checkpoint, and are also suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of hard resets of the lr in cosine_with_restarts scheduler.",
    )
    parser.add_argument("--lr_power", type=float, default=1.0, help="Power factor of the polynomial scheduler.")
    # Optimizer
    parser.add_argument(
        "--optimizer",
        type=lambda s: s.lower(),
        default="adam",
        choices=["adam", "adamw", "prodigy"],
        help=("The optimizer type to use."),
    )
    parser.add_argument(
        "--use_8bit_adam",
        action="store_true",
        help="Whether or not to use 8-bit Adam from bitsandbytes. Ignored if optimizer is not set to AdamW",
    )
    parser.add_argument(
        "--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam and Prodigy optimizers."
    )
    parser.add_argument(
        "--adam_beta2", type=float, default=0.95, help="The beta2 parameter for the Adam and Prodigy optimizers."
    )
    parser.add_argument(
        "--prodigy_beta3",
        type=float,
        default=None,
        help="Coefficients for computing the Prodigy optimizer's stepsize using running averages. If set to None, uses the value of square root of beta2.",
    )
    parser.add_argument("--prodigy_decouple", action="store_true", help="Use AdamW style decoupled weight decay")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-04, help="Weight decay to use for unet params")
    parser.add_argument(
        "--adam_epsilon",
        type=float,
        default=1e-08,
        help="Epsilon value for the Adam optimizer and Prodigy optimizers.",
    )
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--prodigy_use_bias_correction", action="store_true", help="Turn on Adam's bias correction.")
    parser.add_argument(
        "--prodigy_safeguard_warmup",
        action="store_true",
        help="Remove lr from the denominator of D estimate to avoid issues during warm-up stage.",
    )

    # Other information
    parser.add_argument("--tracker_name", type=str, default=None, help="Project tracker name")
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help="Directory where logs are stored.",
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default=None,
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )

    return parser.parse_args()


def get_optimizer(args, params_to_optimize, use_deepspeed: bool = False):
    # Use DeepSpeed optimzer
    if use_deepspeed:
        from accelerate.utils import DummyOptim

        return DummyOptim(
            params_to_optimize,
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
            weight_decay=args.adam_weight_decay,
        )

    # Optimizer creation
    supported_optimizers = ["adam", "adamw", "prodigy"]
    if args.optimizer not in supported_optimizers:
        logger.warning(
            f"Unsupported choice of optimizer: {args.optimizer}. Supported optimizers include {supported_optimizers}. Defaulting to AdamW"
        )
        args.optimizer = "adamw"

    if args.use_8bit_adam and not (args.optimizer.lower() not in ["adam", "adamw"]):
        logger.warning(
            f"use_8bit_adam is ignored when optimizer is not set to 'Adam' or 'AdamW'. Optimizer was "
            f"set to {args.optimizer.lower()}"
        )

    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
            )

    if args.optimizer.lower() == "adamw":
        optimizer_class = bnb.optim.AdamW8bit if args.use_8bit_adam else torch.optim.AdamW

        optimizer = optimizer_class(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
            weight_decay=args.adam_weight_decay,
        )
    elif args.optimizer.lower() == "adam":
        optimizer_class = bnb.optim.Adam8bit if args.use_8bit_adam else torch.optim.Adam

        optimizer = optimizer_class(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
            weight_decay=args.adam_weight_decay,
        )

        optimizer = optimizer_class(
            params_to_optimize,
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            beta3=args.prodigy_beta3,
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
            decouple=args.prodigy_decouple,
            use_bias_correction=args.prodigy_use_bias_correction,
            safeguard_warmup=args.prodigy_safeguard_warmup,
        )

    return optimizer


def main(args):
    if torch.backends.mps.is_available() and args.mixed_precision == "bf16":
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    logging_dir = Path(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[kwargs],
    )

    # Disable AMP for MPS.
    if torch.backends.mps.is_available():
        accelerator.native_amp = False

    if args.report_to == "wandb":
        if not is_wandb_available():
            raise ImportError("Make sure to install wandb if you want to use it for logging during training.")

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)


    ###### model loading
    # Prepare models and scheduler
    tokenizer = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="tokenizer", revision=args.revision
    )

    text_encoder = T5EncoderModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision
    )
    
    ######################################################
    ## load RGBA VAE
    vae = AutoencoderKLWan.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="vae"
    )
    vae_rgba = AutoencoderKLWan_RGBA.from_vae(vae).to(device=accelerator.device, dtype=torch.bfloat16) # torch.bfloat16

    ## lora adapt
    vae_rgba_lora_config = LoraConfig(
        r=128,
        lora_alpha=256,
        init_lora_weights=True,
        target_modules=['attentions.0.to_qkv','attentions.0.proj'],
    )

    # rgb lora
    vae_rgba.decoder_rgb = get_peft_model(vae_rgba.decoder_rgb, vae_rgba_lora_config)

    # alpha lora
    vae_rgba.decoder_alpha = get_peft_model(vae_rgba.decoder_alpha, vae_rgba_lora_config)

    ## weight start
    weight_path = os.path.join(args.rgba_vae_checkpoint, 'rgba') + '/diffusion_pytorch_model.safetensors'
    config_path = os.path.join(args.rgba_vae_checkpoint, 'rgba') + '/config.json'
    
    state_dict = load_file(weight_path)
    for key in state_dict:
        #print(key, state_dict[key].shape) # decoder_rgb.base_model.model. ...
        pass

    print('\n===============================############################===============================\n')
    for k, v in vae_rgba.state_dict().items():
        #print(k, v.shape) # decoder_rgb.base_model.model. ...
        pass
    
    vae_rgba.load_state_dict(state_dict)
    vae_rgba.requires_grad_(False) # freeze
    print('# RGBA VAE finish ...')

    del vae # remove
    ####################################################


    load_dtype = torch.bfloat16 
    transformer = WanVACETransformer3DModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        torch_dtype=load_dtype,
    )
    transformer_patch_size = transformer.config.patch_size[1] # 2
    num_layers = transformer.config.num_layers # 2
    vace_layers = transformer.config.vace_layers # 2
    print(f'transformer_patch_size: {transformer_patch_size}')
    print(f'vace_layers: {vace_layers}')
    
    # TODO kyujin
    unicon_transformer = UniconWanVACETransformer3DModel_Compact.from_transformer(
        transformer
    )

    del transformer

    noise_scheduler = UniPCMultistepScheduler.from_pretrained(
        args.pretrained_model_name_or_path, 
        subfolder="scheduler",
    )
    print('# scheduler:', noise_scheduler)

    noise_scheduler.set_timesteps(num_inference_steps=50)
    
    # noise_scheduler.flow_shift = args.flow_shift # default: 3.0
    print(f'# flow_shift: {args.flow_shift}')
    print('# timesteps:', noise_scheduler.timesteps)
    print('# sigmas:', noise_scheduler.sigmas)
    print(f'# timestep length: {len(noise_scheduler.timesteps)}') # 1000

    # We only train the additional adapter LoRA layers
    text_encoder.requires_grad_(False)
    unicon_transformer.requires_grad_(False)
    vae_rgba.requires_grad_(False)

    # For mixed precision training we cast all non-trainable weights (vae, text_encoder and transformer) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.state.deepspeed_plugin:
        # DeepSpeed is handling precision, use what's in the DeepSpeed config
        if (
            "fp16" in accelerator.state.deepspeed_plugin.deepspeed_config
            and accelerator.state.deepspeed_plugin.deepspeed_config["fp16"]["enabled"]
        ):
            weight_dtype = torch.float16
        if (
            "bf16" in accelerator.state.deepspeed_plugin.deepspeed_config
            and accelerator.state.deepspeed_plugin.deepspeed_config["bf16"]["enabled"]
        ):
            weight_dtype = torch.float16
    else:
        if accelerator.mixed_precision == "fp16":
            weight_dtype = torch.float16
        elif accelerator.mixed_precision == "bf16":
            weight_dtype = torch.bfloat16

    if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    text_encoder.to(accelerator.device, dtype=weight_dtype)
    unicon_transformer.to(accelerator.device, dtype=weight_dtype)
    vae_rgba.to(accelerator.device, dtype=torch.float32) # vae manner

    if args.gradient_checkpointing:
        unicon_transformer.enable_gradient_checkpointing()

    ## set lora
    print(unicon_transformer)

    print("## Set LoRA")
    
    # both apply dora
    if args.using_dora_lora:
        rgb_lora_modules = ''
        rgba_dora_modules = ''

        ## RGB lora
        for i in range(num_layers):
            for module in args.x_lora_target_modules.split(","):
                rgb_lora_modules += f'x_blocks.{i}.{module},'
        for j in range(len(vace_layers)):
            for module in args.x_lora_target_modules.split(","):
                rgb_lora_modules += f'x_vace_blocks.{j}.{module},'
        for module in args.x_lora_joint_modules.split(","):
            rgb_lora_modules += f'{module},'
        rgb_lora_modules = rgb_lora_modules[:-1]
        print(f'### rgb modules length: {len(rgb_lora_modules.split(','))}') # 453

        ## Depth dora
        for i in range(num_layers):
            for module in args.y_dora_target_modules.split(","):
                rgba_dora_modules += f'y_blocks.{i}.{module},'
        for j in range(len(vace_layers)):
            for module in args.y_dora_target_modules.split(","):
                rgba_dora_modules += f'y_vace_blocks.{j}.{module},'
        for module in args.y_dora_joint_modules.split(","):
            rgba_dora_modules += f'{module},'
        rgba_dora_modules = rgba_dora_modules[:-1]
        print(f'### rgba modules length: {len(rgba_dora_modules.split(','))}') # 453
        
        assert len(rgb_lora_modules.split(',')) == len(rgba_dora_modules.split(',')), 'some strage...'

        transformer_lora_config = LoraConfig(
            use_dora=False, # using lora
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            init_lora_weights=True,
            target_modules=rgb_lora_modules.split(","),
        )

        transformer_dora_config = LoraConfig(
            use_dora=True, # using dora
            r=args.dora_rank,
            lora_alpha=args.dora_alpha,
            init_lora_weights=True,
            target_modules=rgba_dora_modules.split(","),
        )

        unicon_transformer.add_adapter(transformer_lora_config, adapter_name = "x_lora")
        unicon_transformer.add_adapter(transformer_dora_config, adapter_name = "y_dora")

        # must need (2/10);
        unicon_transformer.set_adapters(['x_lora', 'y_dora']) # need to modify diffusers.loaders.peft.py

    else:
        raise Exception('Not implemented')

    count = 0
    for name, param in unicon_transformer.named_parameters():
        #print(name)
        if ("joint_attn" in name) and ('joint_proj_out' in name):
            param.requires_grad = True # only joint cross-attn output-proj layer
            count += 1
    assert count == 30, print(f'{count} different model layers')

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    # https://github.com/huggingface/finetrainers/blob/0affacb2296027fc40a6f3900ce9157b4f4ea46d/training/cogvideox_image_to_video_lora.py#L382
    def save_model_hook(models, weights, output_dir):
        if accelerator.is_main_process:
            for model in models:
                if isinstance(unwrap_model(model), type(unwrap_model(unicon_transformer))):
                    model: UniconWanVACETransformer3DModel_Compact
                    model = unwrap_model(model)
                    model.save_pretrained(
                        os.path.join(output_dir, "unicon_transformer"), safe_serialization=True, max_shard_size="5GB"
                    )
                
                else:
                    raise ValueError(f"Unexpected save model: {model.__class__}")

                if weights:
                    weights.pop()

    def load_model_hook(models, input_dir):
        while len(models) > 0:
            model = models.pop()

            load_model = UniconWanVACETransformer3DModel_Compact.from_pretrained(input_dir, subfolder="unicon_transformer")
            model.register_to_config(**load_model.config)

            model.load_state_dict(load_model.state_dict())
            del load_model

        # Make sure the trainable params are in float32. This is again needed since the base models
        # are in `weight_dtype`. More details:
        # https://github.com/huggingface/diffusers/pull/6514#discussion_r1449796804
        if args.mixed_precision == "fp16":
            # only upcast trainable parameters (LoRA) into fp32
            cast_training_params([model])

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Make sure the trainable params are in float32.
    if args.mixed_precision == "fp16":
        # only upcast trainable parameters into fp32
        cast_training_params([unicon_transformer], dtype=torch.float32)

    trainable_parameters = list(filter(lambda p: p.requires_grad, unicon_transformer.parameters()))

    # Optimization parameters
    trainable_parameters_with_lr = {"params": trainable_parameters, "lr": args.learning_rate}
    params_to_optimize = [trainable_parameters_with_lr]

    use_deepspeed_optimizer = (
        accelerator.state.deepspeed_plugin is not None
        and "optimizer" in accelerator.state.deepspeed_plugin.deepspeed_config
    )
    use_deepspeed_scheduler = (
        accelerator.state.deepspeed_plugin is not None
        and "scheduler" not in accelerator.state.deepspeed_plugin.deepspeed_config
    )

    optimizer = get_optimizer(args, params_to_optimize, use_deepspeed=use_deepspeed_optimizer)

    # TODO
    train_dataset = LVOI_Dataset_VE(
        data_dir=args.dataset_folder,
        dataset=args.dataset_name,
        height=480, # 480
        width=832, # 832
        max_num_frames=81,
        ve_threshold=args.ve_threshold,
        device=accelerator.device
    )
    
    # TODO
    def collate_fn(examples):
        '''
        {
            'video_path': video_path,
            'video': video,
            'rose_video': rose_video,
            'fg_video': fg_video,
            'sam_fg_video': sam_fg_video,
            'alpha_video': alpha_video,
            'mask_video': mask_video,
            'bg_video': bg_color,
            'prompt': prompt,
            'layered_prompt': layered_prompt
        }
        '''
        videos = [example["video"] for example in examples]
        rose_videos = [example["rose_video"] for example in examples]
        
        fg_videos = [example["fg_video"] for example in examples]
        sam_fg_videos = [example["sam_fg_video"] for example in examples]
        alpha_videos = [example["alpha_video"] for example in examples]
        bg_videos = [example["bg_video"] for example in examples]

        mask_videos = [example["mask_video"] for example in examples]
        prompts = [example["prompt"] for example in examples]
        layered_prompts = [example["layered_prompt"] for example in examples]
        video_paths = [example["video_path"] for example in examples]

        videos = torch.stack(videos)
        videos = videos.to(memory_format=torch.contiguous_format)

        rose_videos = torch.stack(rose_videos)
        rose_videos = rose_videos.to(memory_format=torch.contiguous_format)

        fg_videos = torch.stack(fg_videos)
        fg_videos = fg_videos.to(memory_format=torch.contiguous_format)

        sam_fg_videos = torch.stack(sam_fg_videos)
        sam_fg_videos = sam_fg_videos.to(memory_format=torch.contiguous_format)

        alpha_videos = torch.stack(alpha_videos)
        alpha_videos = alpha_videos.to(memory_format=torch.contiguous_format)

        bg_videos = torch.stack(bg_videos)
        bg_videos = bg_videos.to(memory_format=torch.contiguous_format)

        mask_videos = torch.stack(mask_videos)
        mask_videos = mask_videos.to(memory_format=torch.contiguous_format)

        return {
            "video_paths": video_paths,
            "videos": videos,
            "rose_videos": rose_videos,
            "fg_videos": fg_videos,
            "sam_fg_videos": sam_fg_videos,
            "alpha_videos": alpha_videos,
            "bg_videos": bg_videos,
            "mask_videos": mask_videos,
            "prompts": prompts,
            "layered_prompts": layered_prompts
        }

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.dataloader_num_workers,
    )

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    if use_deepspeed_scheduler:
        from accelerate.utils import DummyScheduler

        lr_scheduler = DummyScheduler(
            name=args.lr_scheduler,
            optimizer=optimizer,
            total_num_steps=args.max_train_steps * accelerator.num_processes,
            num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        )
    else:
        lr_scheduler = get_scheduler(
            args.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
            num_training_steps=args.max_train_steps * accelerator.num_processes,
            num_cycles=args.lr_num_cycles,
            power=args.lr_power,
        )

    if args.resume_from_checkpoint is not None:
        ### Load model weight ###
        weight_path = os.path.join(args.resume_from_checkpoint, 'unicon_transformer')
        config_path = os.path.join(args.resume_from_checkpoint, 'unicon_transformer') + '/config.json'

        merge_dict = {}
        for safetensor in os.listdir(weight_path):
            if 'diffusion_pytorch_model-0000' in safetensor:
                #print(safetensor)
                state_dict = load_file(f'{weight_path}/{safetensor}')

                for key in state_dict:
                    #print(key, state_dict[key].shape)
                    merge_dict[key] = state_dict[key]
                    #pass
        
        unicon_transformer.load_state_dict(merge_dict)
        print('### loading unicon_transformer finish ...')

    # Prepare everything with our `accelerator`.
    unicon_transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unicon_transformer, optimizer, train_dataloader, lr_scheduler
    )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_name = args.tracker_name or "wan2.1-unicon_transformer"
        accelerator.init_trackers(tracker_name,
                                config=vars(args),
                                init_kwargs={"wandb": {"name": args.wandb_name}}
                                )

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    num_trainable_parameters = sum(param.numel() for model in params_to_optimize for param in model["params"])

    logger.info("***** Running training *****")
    logger.info(f"  Num trainable parameters = {num_trainable_parameters}")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0
    initial_global_step = 0

    # Potentially load in the weights and states from a previous save
    if not args.resume_from_checkpoint:
        initial_global_step = 0
        save_step = 0
    else:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the mos recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
            save_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            #accelerator.load_state(os.path.join(args.output_dir, path))
            if 'epoch' in args.resume_from_checkpoint:
                save_step = 0
                first_epoch = int(path.split("-")[1])
                global_step = initial_global_step = int(args.max_train_steps * (first_epoch/args.num_train_epochs))
            else:
                save_step = int(path.split("-")[1]) # 6000
                global_step = initial_global_step = save_step // args.gradient_accumulation_steps # 6000 // 4 = 
                first_epoch = 1
                if first_epoch > 0:
                    global_step = initial_global_step = int(args.max_train_steps * (first_epoch/args.num_train_epochs)) + save_step//args.gradient_accumulation_steps
            print('######################')
            print('first_epoch:', first_epoch)
            print('######################')

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    def compute_density_for_timestep_sampling(
        weighting_scheme: str,
        batch_size: int,
        logit_mean: float = None,
        logit_std: float = None,
        mode_scale: float = None,
        device = "cpu",
        generator = None,
    ):
        if weighting_scheme == "logit_normal":
            u = torch.normal(mean=logit_mean, std=logit_std, size=(batch_size,), device=device, generator=generator)
            u = torch.nn.functional.sigmoid(u)
        elif weighting_scheme == "mode":
            u = torch.rand(size=(batch_size,), device=device, generator=generator)
            u = 1 - u - mode_scale * (torch.cos(math.pi * u / 2) ** 2 - 1 + u)
        else:
            u = torch.rand(size=(batch_size,), device=device, generator=generator)
        return u

    def compute_loss_weighting(weighting_scheme: str, sigmas=None):
        if weighting_scheme == "sigma_sqrt":
            weighting = (sigmas**-2.0).float()
        elif weighting_scheme == "cosmap":
            bot = 1 - 2 * sigmas + 2 * sigmas**2
            weighting = 2 / (math.pi * bot)
        else:
            weighting = torch.ones_like(sigmas)
        return weighting

    def get_sigmas(noise_scheduler, timesteps, n_dim=4, dtype=torch.float32):
        sigmas = noise_scheduler.sigmas.to(device=accelerator.device, dtype=dtype)
        schedule_timesteps = noise_scheduler.timesteps.to(accelerator.device)
        timesteps = timesteps.to(accelerator.device)

        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma
    
    # TODO
    #transformer_patch_size = transformer.config.patch_size[1] # 2
    vae_scale_factor_temporal = 2 ** sum(vae_rgba.temperal_downsample)
    vae_scale_factor_spatial = 2 ** len(vae_rgba.temperal_downsample)
    #print(f"vae_scale_factor_temporal: {vae_scale_factor_temporal}") # 4
    #print(f"vae_scale_factor_spatial: {vae_scale_factor_spatial}") # 8
    print(f"vae dtype: {vae_rgba.dtype}") # float32
    
    conditioning_scale = 1.0

    for epoch in range(first_epoch, args.num_train_epochs):
        unicon_transformer.train()

        for step, batch in enumerate(train_dataloader):
            models_to_accumulate = [unicon_transformer]

            with accelerator.accumulate(models_to_accumulate):
                '''
                {
                    "video_paths": video_paths,
                    "videos": videos,
                    "rose_videos": rose_videos,
                    "fg_videos": fg_videos,
                    "sam_fg_videos": sam_fg_videos,
                    "alpha_videos": alpha_videos,
                    "bg_videos": bg_videos,
                    "mask_videos": mask_videos,
                    "prompts": prompts,
                    "layered_prompts": layered_prompts
                }
                '''
                video_input = batch["videos"].to(device=accelerator.device, dtype=vae_rgba.dtype)
                rose_video_input = batch["rose_videos"].to(device=accelerator.device, dtype=vae_rgba.dtype)
                
                fg_video_input = batch["fg_videos"].to(device=accelerator.device, dtype=vae_rgba.dtype)
                sam_fg_video_input = batch["sam_fg_videos"].to(device=accelerator.device, dtype=vae_rgba.dtype)
                alpha_video_input = batch["alpha_videos"].to(device=accelerator.device, dtype=vae_rgba.dtype)
                bg_video_input = batch["bg_videos"].to(device=accelerator.device, dtype=vae_rgba.dtype)
                
                mask_video_input = batch["mask_videos"].to(device=accelerator.device, dtype=vae_rgba.dtype)
                prompt = batch["prompts"]
                layered_prompt = batch["layered_prompts"]
                video_path = batch["video_paths"][0].split("/")[-1][:-4]
                #print(f'video_path: {video_path}')
                
                ### size = (B, C, T, H, W)
                video_input = video_input.permute(0,2,1,3,4)
                rose_video_input = rose_video_input.permute(0,2,1,3,4)
                rose_video_input[:,:,0] = video_input[:,:,0].clone() # first frame already (e.g., nano-banana-pro)
                
                ## TODO
                fg_video_input = fg_video_input.permute(0,2,1,3,4)
                alpha_video_input = alpha_video_input.permute(0,2,1,3,4)
                sam_fg_video_input = sam_fg_video_input.permute(0,2,1,3,4)
                
                # (v3-1,-2,-3,-4,-7); first frame = (sam+VE)
                #bg_video_input = bg_video_input.permute(0,2,1,3,4)
                #bg_video_input[:,:,0] = fg_video_input[:,:,0].clone() # first frame => hard-rendered (naive approach v1)

                ## (v3-5, -6, -8); first frame = sam
                bg_video_input = bg_video_input.permute(0,2,1,3,4)
                bg_video_input[:,:,0] = sam_fg_video_input[:,:,0].clone() # first frame => hard-rendered (naive approach v1)

                # option
                #data_visualization(alpha_video_input.permute(0,2,1,3,4), fg_video_input.permute(0,2,1,3,4), f'video_{str(step)}')
                #data_visualization(alpha_video_input.permute(0,2,1,3,4), fg_video_input.permute(0,2,1,3,4), f'{video_path}_{str(step)}')
                #data_visualization(alpha_video_input.permute(0,2,1,3,4), sam_fg_video_input.permute(0,2,1,3,4), f'{video_path}_{str(step)}')

                mask_video_input = mask_video_input.permute(0,2,1,3,4)
                mask_video_input[:,:,0] = 0 # first frame not editing

                ### wan2.1 vae_rgba encoder
                latents_mean = torch.tensor(vae_rgba.config.latents_mean, device=accelerator.device, dtype=torch.float32).view(
                    1, vae_rgba.config.z_dim, 1, 1, 1
                )
                latents_std = 1.0 / torch.tensor(vae_rgba.config.latents_std, device=accelerator.device, dtype=torch.float32).view(
                    1, vae_rgba.config.z_dim, 1, 1, 1
                )

                video_latents = vae_rgba.encode(video_input).latent_dist.mode()
                video_latents = ((video_latents.float() - latents_mean) * latents_std).to(weight_dtype)

                fg_video_input = vae_rgba.encode(fg_video_input).latent_dist.mode()    
                alpha_video_input = vae_rgba.encode(alpha_video_input).latent_dist.mode()
                
                layered_latents = vae_rgba.feature_merge_block(fg_video_input, alpha_video_input)
                layered_latents = ((layered_latents.float() - latents_mean) * latents_std).to(weight_dtype) # v1-1
                ###

                def make_vcu(mask, video_input):
                    inactive = video_input * (1 - mask)
                    reactive = video_input * mask
                    inactive_latents = vae_rgba.encode(inactive).latent_dist.mode()
                    reactive_latents = vae_rgba.encode(reactive).latent_dist.mode()
                    inactive_latents = ((inactive_latents.float() - latents_mean) * latents_std).to(weight_dtype)
                    reactive_latents = ((reactive_latents.float() - latents_mean) * latents_std).to(weight_dtype)
                    latents = torch.cat([inactive_latents, reactive_latents], dim=1)

                    return latents

                def preprocess_mask(mask):
                    # transformer_patch_size: 2
                    # vae_scale_factor_spatial: 8 
                    mask = mask[0]

                    num_channels, num_frames, height, width = mask.shape
                    new_num_frames = (num_frames + vae_scale_factor_temporal - 1) // vae_scale_factor_temporal
                    new_height = height // (vae_scale_factor_spatial * transformer_patch_size) * transformer_patch_size
                    new_width = width // (vae_scale_factor_spatial * transformer_patch_size) * transformer_patch_size
                    mask = mask[0, :, :, :]
                    mask = mask.view(
                        num_frames, new_height, vae_scale_factor_spatial, new_width, vae_scale_factor_spatial
                    )
                    mask = mask.permute(2, 4, 0, 1, 3).flatten(0, 1)  # [8x8, num_frames, new_height, new_width]
                    mask = torch.nn.functional.interpolate(
                        mask.unsqueeze(0), size=(new_num_frames, new_height, new_width), mode="nearest-exact"
                    ).squeeze(0)
                    
                    return torch.stack([mask])

                ### wan2.1 vace manner (make conditioning)
                #mask = torch.ones(video_input.shape).to(device=accelerator.device, dtype=weight_dtype) # editing (one)
                #mask[:, :, 0] = 0 # first frame not editing (zero)

                ## TODO (1/28)
                x_conditioning_latents = make_vcu(mask_video_input, rose_video_input) # video
                y_conditioning_latents = make_vcu(mask_video_input, bg_video_input) # layered background
                
                mask = preprocess_mask(mask_video_input)

                # video
                x_conditioning_latents = torch.cat([x_conditioning_latents, mask], dim=1)
                x_conditioning_latents = x_conditioning_latents.to(weight_dtype)
                #print(f'x_conditioning_latents.shape: {x_conditioning_latents.shape}') # (1, 96, 21, 60, 104)

                # rgba
                y_conditioning_latents = torch.cat([y_conditioning_latents, mask], dim=1)
                y_conditioning_latents = y_conditioning_latents.to(weight_dtype)
                #print(f'y_conditioning_latents.shape: {y_conditioning_latents.shape}') # (1, 96, 21, 60, 104)

                # conditioning scale (default: 1.0)
                control_hidden_states_scale = torch.tensor([conditioning_scale] * len(vace_layers)).to(device=accelerator.device, dtype=weight_dtype)


                ### text prompt
                def make_prompt_embeds(input_prompt):
                    with torch.no_grad():
                        prompts = tokenizer(
                            input_prompt,
                            max_length=512, # WAN setting
                            padding="max_length",
                            add_special_tokens=True,
                            truncation=True,
                            return_tensors="pt",
                            return_attention_mask=True,
                        )
                        prompts_input_ids, mask = prompts.input_ids, prompts.attention_mask
                        seq_lens = mask.gt(0).sum(dim=1).long()
                        prompt_embeds = text_encoder(prompts_input_ids.to(accelerator.device), mask.to(accelerator.device)).last_hidden_state
                        prompt_embeds = prompt_embeds.to(dtype=weight_dtype, device=accelerator.device)

                        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
                        prompt_embeds = torch.stack(
                            [torch.cat([u, u.new_zeros(512 - u.size(0), u.size(1))]) for u in prompt_embeds], dim=0
                        )
                        #prompt_embeds = torch.stack(
                        #    [torch.cat([u, u.new_zeros(args.max_context_length - u.size(0), u.size(1))]) for u in prompt_embeds], dim=0
                        #)
                        #print(f'prompt_embeds.shape: {prompt_embeds.shape}') # (1, 512, 4096)
                    
                    return prompt_embeds
                
                x_prompt_embeds = make_prompt_embeds(prompt)
                y_prompt_embeds = make_prompt_embeds(layered_prompt)


                # TODO
                ### Sample using scheduler------------------------------------
                #print(f'video_latents.shape: {video_latents.shape}') # (1, 16, 21, 60, 104)
                def make_noisy_video_latent(input_latents):
                    bsz = input_latents.shape[0]
                    noise = torch.randn_like(input_latents, device=accelerator.device, dtype=weight_dtype)
                    u = compute_density_for_timestep_sampling(
                        weighting_scheme=args.weighting_scheme,
                        batch_size=bsz,
                        logit_mean=0.0,
                        logit_std=1.0,
                        mode_scale=1.29, # when weighting_scheme is none, not effect
                    )
                    #indices = (u * noise_scheduler.config.num_train_timesteps).long()
                    indices = (u * len(noise_scheduler.timesteps)).long()
                    timesteps = noise_scheduler.timesteps[indices].to(device=video_latents.device)

                    # Add noise according to flow matching.
                    sigmas = get_sigmas(noise_scheduler, timesteps, n_dim=input_latents.ndim, dtype=input_latents.dtype)
                    noisy_video_latents = (1.0 - sigmas) * input_latents + sigmas * noise
                    target = noise - input_latents

                    noisy_video_latents = noisy_video_latents.to(dtype=weight_dtype)
                    target = target.to(dtype=weight_dtype)

                    return target, noisy_video_latents, timesteps, sigmas

                x_target, x_noisy_video_latents, x_timesteps, x_sigmas = make_noisy_video_latent(video_latents)
                y_target, y_noisy_video_latents, y_timesteps, y_sigmas = make_noisy_video_latent(layered_latents)

                # disentangle
                #print(f'x timestep: {x_timesteps}')
                #print(f'y timestep: {y_timesteps}')

                ## model training TODO
                model_output_x, model_output_y = unicon_transformer(
                    x_hidden_states=x_noisy_video_latents,
                    y_hidden_states=y_noisy_video_latents,
                    x_timestep=x_timesteps,
                    y_timestep=y_timesteps,
                    x_encoder_hidden_states=x_prompt_embeds,
                    x_control_hidden_states=x_conditioning_latents,
                    y_encoder_hidden_states=y_prompt_embeds,
                    y_control_hidden_states=y_conditioning_latents,
                    control_hidden_states_scale=control_hidden_states_scale,
                    return_dict=False,
                )

                ## Decoder loss TODO
                ##

                x_weighting = compute_loss_weighting(weighting_scheme=args.weighting_scheme, sigmas=x_sigmas)
                y_weighting = compute_loss_weighting(weighting_scheme=args.weighting_scheme, sigmas=y_sigmas)
                #print(weighting)
                loss_x = torch.mean(
                    (x_weighting.float() * (model_output_x.float() - x_target.float()) ** 2).reshape(x_target.shape[0], -1),
                    1,
                )
                loss_y = torch.mean(
                    (y_weighting.float() * (model_output_y.float() - y_target.float()) ** 2).reshape(y_target.shape[0], -1),
                    1,
                )
                loss = (loss_x + loss_y).mean()
                accelerator.backward(loss)


                if accelerator.sync_gradients:
                    params_to_clip = unicon_transformer.parameters()
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)

                if accelerator.state.deepspeed_plugin is None:
                    optimizer.step()
                    optimizer.zero_grad()
                lr_scheduler.step()


            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                # step saving
                if accelerator.is_main_process:
                    if (step+1) % args.checkpointing_steps == 0:
                        print("## LoRA Saving")

                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        save_path = os.path.join(args.output_dir, f"checkpoint_steps-{step+1}")
                        logger.info(f"Start to save state to {save_path}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")

            logs = {"Step": step, "loss_x": loss_x.mean().detach().item(), "loss_y": loss_y.mean().detach().item(), "loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0], "x_timesteps": x_timesteps.detach().item(), "y_timesteps": y_timesteps.detach().item()}
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break
        
        # epoch saving
        if accelerator.is_main_process:
            print("## LoRA Saving")

            save_path = os.path.join(args.output_dir, f"checkpoint_epoch-{epoch+1}")
            logger.info(f"Start to save state to {save_path}")
            accelerator.save_state(save_path)
            logger.info(f"Saved state to {save_path}")

    accelerator.wait_for_everyone()

    # final saving
    if accelerator.is_main_process:
        unicon_transformer = unwrap_model(unicon_transformer)
        dtype = (
            torch.float16
            if args.mixed_precision == "fp16"
            else torch.bfloat16
            if args.mixed_precision == "bf16"
            else torch.float32
        )
        unicon_transformer = unicon_transformer.to(dtype)
        transformer_lora_layers = get_peft_model_state_dict(unicon_transformer, adapter_name="unicon_lora")

        WanVACEPipeline.save_lora_weights(
            save_directory=args.output_dir,
            transformer_lora_layers=transformer_lora_layers,
        )
    accelerator.end_training()


if __name__ == "__main__":
    args = get_args()
    main(args)