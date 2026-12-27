from diffusers import (
    AutoencoderKLWan,
    AutoencoderKLWan_RGBA,
    UniPCMultistepScheduler,
    WanVACETransformer3DModel,
    UniconWanVACETransformer3DModel_Compact,
    WanUniconLvoiPipeline
)

import gc
import torch
import os
import random
import argparse

from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from data.dataset_layered import LVOI_Dataset_VE_Inference
from torch.utils.data import DataLoader

from utils.make_checkboard import save_rgba_checkerboard_video
from diffusers.utils import export_to_video

from tqdm import tqdm


def free_memory():
    """
    Runs garbage collection. Then clears the cache of the available accelerator.
    """
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()

def get_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script for WAN2.1.")

    # Model information
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )

    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="./output_dir/checkpoint_epoch-1",
        help="training model checkpoint",
    )

    parser.add_argument(
        "--dataset_folder",
        type=str,
        default="./dataset",
        help="dataset folder",
    )

    parser.add_argument(
        "--save_folder",
        type=str,
        default="./results_dbl_insert",
        help="save folder",
    )
        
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
        "--dataset_name",
        type=str,
        default="/home/kyujin/FloVOI/LVOI_train/",
        help="dataset name",
    )
    parser.add_argument(
        "--rgba_vae_checkpoint",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--using_dora_lora",
        action="store_true",
        help="apply dora both",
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

    return parser.parse_args()


def prepare_mask(height: int, width: int, num_frames: int):

    mask = torch.ones((1, num_frames, 3, height, width)) # (n-1) frames
    mask[:, 0] = 0 # first frame zero
    return mask


def main(args):
    ## load model
    model_id = args.checkpoint_path

    ### model loading ###
    load_dtype = torch.bfloat16 
    transformer = WanVACETransformer3DModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        torch_dtype=load_dtype,
    )

    unicon_transformer = UniconWanVACETransformer3DModel_Compact.from_transformer(
        transformer
    )

    del transformer

    num_layers = unicon_transformer.config.num_layers # 2
    vace_layers = unicon_transformer.config.vace_layers # 2
    print(f'vace_layers: {vace_layers}')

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

    ### Load model weight ###
    weight_path = os.path.join(args.checkpoint_path, 'unicon_transformer')
    config_path = os.path.join(args.checkpoint_path, 'unicon_transformer') + '/config.json'

    merge_dict = {}
    for safetensor in os.listdir(weight_path):
        if 'diffusion_pytorch_model-0000' in safetensor:
            #print(safetensor)
            state_dict = load_file(f'{weight_path}/{safetensor}')

            for key in state_dict:
                #print(key, state_dict[key].shape)
                merge_dict[key] = state_dict[key]
                #pass

    #for k, v in unicon_transformer.state_dict().items():
    #    print(k, v.shape)
    #    pass
    
    unicon_transformer.load_state_dict(merge_dict)
    unicon_transformer.requires_grad_(False) # freeze
    print('### loading unicon_transformer finish ...')

    #### load RGBA VAE
    vae = AutoencoderKLWan.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="vae", torch_dtype=torch.float32
    )
    vae_rgba = AutoencoderKLWan_RGBA.from_vae(vae).to(device='cuda', dtype=torch.bfloat16) # torch.bfloat16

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
    
    # add original rgb decoder
    vae_rgba.orig_decoder = vae.decoder.to(device='cuda', dtype=torch.bfloat16) # torch.bfloat16

    vae_rgba.requires_grad_(False) # freeze
    
    print('# RGBA VAE finish ...')
    del vae

    ## load model
    pipe = WanUniconLvoiPipeline.from_pretrained(args.pretrained_model_name_or_path, vae=vae_rgba, transformer=unicon_transformer, torch_dtype=torch.bfloat16)
    flow_shift = 3.0  # 5.0 for 720P, 3.0 for 480P
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=flow_shift)
    pipe.to("cuda")

    ## Inference
    valid_dataset = LVOI_Dataset_VE_Inference(
        dataset_path=args.dataset_name,
        data_dir=args.dataset_folder,
        height=480, # 480
        width=832, # 832
        max_num_frames=81,
        device='cuda:0',
    )

    def collate_fn(examples):
        '''
        {
            'rose_video': rose_video,
            'fg_first_frame': fg_first_frame,
            'first_frame': first_frame,
            'bg_video': bg_color,
            'mask_video': bbox_mask,
            'prompt': prompt,
            'layered_prompt': layered_prompt
        }
        '''
        rose_videos = [example["rose_video"] for example in examples]
        fg_first_frames = [example["fg_first_frame"] for example in examples]
        first_frames = [example["first_frame"] for example in examples]
        bg_videos = [example["bg_video"] for example in examples]
        mask_videos = [example["mask_video"] for example in examples]

        prompts = [example["prompt"] for example in examples]
        layered_prompts = [example["layered_prompt"] for example in examples]
        seed = [example["seed"] for example in examples]

        rose_videos = torch.stack(rose_videos)
        rose_videos = rose_videos.to(memory_format=torch.contiguous_format)

        fg_first_frames = torch.stack(fg_first_frames)
        fg_first_frames = fg_first_frames.to(memory_format=torch.contiguous_format)

        first_frames = torch.stack(first_frames)
        first_frames = first_frames.to(memory_format=torch.contiguous_format)

        bg_videos = torch.stack(bg_videos)
        bg_videos = bg_videos.to(memory_format=torch.contiguous_format)

        mask_videos = torch.stack(mask_videos)
        mask_videos = mask_videos.to(memory_format=torch.contiguous_format)

        return {
            "rose_videos": rose_videos,
            "fg_first_frames": fg_first_frames,
            "first_frames": first_frames,
            "bg_videos": bg_videos,
            "mask_videos": mask_videos,
            "prompts": prompts,
            "layered_prompts": layered_prompts,
            "seed": seed
        }


    valid_dataloader = DataLoader(
        valid_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        persistent_workers=False
    )

    print("# device:", pipe.device)

    # TODO (2/10)
    count = 0
    save_folder = args.save_folder
    os.makedirs(save_folder, exist_ok=True)
    
    for step, batch in tqdm(enumerate(valid_dataloader)):
        
        torch.cuda.empty_cache()

        rose_video_input = batch["rose_videos"].to(device=pipe.device, dtype=vae_rgba.dtype)

        fg_first_frame = batch["fg_first_frames"].to(device=pipe.device, dtype=vae_rgba.dtype)
        first_frame = batch["first_frames"].to(device=pipe.device, dtype=vae_rgba.dtype)
        bg_video_input = batch["bg_videos"].to(device=pipe.device, dtype=vae_rgba.dtype)

        mask_video_input = batch["mask_videos"].to(device=pipe.device, dtype=vae_rgba.dtype)
        
        prompt = batch["prompts"]
        layered_prompt = batch["layered_prompts"]
        #print(layered_prompt)
        print(prompt)

        ### size = (B, T, C, H, W) 
        rose_video_input[:,0] = first_frame[:,0].clone() # ---(in pipe)---> (B, C, T, H, W)
        bg_video_input[:,0] = fg_first_frame[:,0].clone() # ---(in pipe)---> (B, C, T, H, W)
        mask_video_input[:,0] = 0 # first frame not editing

        # run
        k=0

        try:
            seed = int(batch["seed"][0])
        except:
            seed = random.randint(0, 2**32 - 1)
        print(f"# Seed: {seed}")

        negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards, changing color"
        layer_negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards, changing color, body transparency"
        video, rgb_video, alpha_video = pipe(
            video=rose_video_input,
            layer_video=bg_video_input,
            mask=mask_video_input,
            prompt=prompt[0],
            layer_prompt=layered_prompt[0],
            negative_prompt=negative_prompt,
            layer_negative_prompt=layer_negative_prompt,
            height=480,
            width=832,
            num_frames=81,
            num_inference_steps=50,
            guidance_scale=5.0, # manually
            generator=torch.Generator().manual_seed(seed),
            return_dict=True,
        )

        video = video.frames[0]
        rgb_video = rgb_video.frames[0]
        alpha_video = alpha_video.frames[0] 
        print(rgb_video.shape) # (81, 480, 832, 3)
        #print(np.unique(rgb_video)) # [0,1] ?
        print('####')
        #print(np.unique(alpha_video))

        export_to_video(video, f"./{save_folder}/output_video_{step}_{k}.mp4", fps=16)
        export_to_video(rgb_video, f"./{save_folder}/output_rgb_{step}_{k}.mp4", fps=16)
        export_to_video(alpha_video, f"./{save_folder}/output_alpha_{step}_{k}.mp4", fps=16)

        # TODO (RGBA merge video)
        # option) RGBA video saving
        alpha_video = torch.tensor(alpha_video) # tensor
        rgb_video = torch.tensor(rgb_video) # tensor
        alpha_video = alpha_video * 2 - 1 # [-1,1]
        rgb_video = rgb_video * 2 - 1 # [-1,1]
        save_rgba_checkerboard_video(alpha_video.permute(0,3,1,2).unsqueeze(0), 
                                    rgb_video.permute(0,3,1,2).unsqueeze(0), 
                                    f"output_rgba_{step}_{k}.mp4", 
                                    out_dir=f"./{save_folder}")

        count += 1

    free_memory()


# implementation
if __name__ == '__main__':
    args = get_args()
    main(args)
