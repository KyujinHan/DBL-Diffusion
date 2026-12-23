import os
import math
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio

from importlib import import_module
from typing import Any, Dict, List, Optional, Tuple, TypedDict, Union, cast

import torch
import torch.nn.functional as F
from torch import nn

from diffusers.utils import deprecate, logging
from diffusers.utils.import_utils import is_xformers_available
from diffusers.models.attention import Attention
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.attention_dispatch import dispatch_attention_fn


# https://github.com/TencentARC/MasaCtrl/blob/main/run_synthesis_sdxl_processor.py
def register_attention_processor(
    model: Optional[nn.Module] = None,
    processor_type: str = "MasaCtrlProcessor",
    **attn_args,
):
    """
    Args:
        model: a unet model or a list of unet models
        processor_type: the type of the processor
    """
    if not isinstance(model, (list, tuple)):
        model = [model]

    if processor_type == "MasaCtrlProcessor":
        # start_step=4, start_layer=10, layer_idx=None, step_idx=None, total_layers=32, total_steps=50, model_type="SD"
        # start_step = 
        # start_layer = 
        processor = MasaCtrlProcessor(**attn_args)

    else:
        processor = WanAttnProcessor2_0()

    for m in model:
        m.set_attn_processor(processor)
        print(f"Model {m.__class__.__name__} is registered attention processor: {processor_type}")


def _get_added_kv_projections(attn: "WanAttention", encoder_hidden_states_img: torch.Tensor):
    if attn.fused_projections:
        key_img, value_img = attn.to_added_kv(encoder_hidden_states_img).chunk(2, dim=-1)
    else:
        key_img = attn.add_k_proj(encoder_hidden_states_img)
        value_img = attn.add_v_proj(encoder_hidden_states_img)
    return key_img, value_img

def _get_qkv_projections(attn: "WanAttention", hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor):
    # encoder_hidden_states is only passed for cross-attention
    if encoder_hidden_states is None:
        encoder_hidden_states = hidden_states

    if attn.fused_projections:
        if attn.cross_attention_dim_head is None:
            # In self-attention layers, we can fuse the entire QKV projection into a single linear
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            # In cross-attention layers, we can only fuse the KV projections into a single linear
            query = attn.to_q(hidden_states)
            key, value = attn.to_kv(encoder_hidden_states).chunk(2, dim=-1)
    else:
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
    return query, key, value

class WanAttnProcessor2_0:

    _attention_backend = None
    _parallel_config = None

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("WanAttnProcessor2_0 requires PyTorch 2.0. To use it, please upgrade PyTorch to 2.0.")

    def __call__(
        self,
        attn: "WanAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
    
        encoder_hidden_states_img = None
        if attn.add_k_proj is not None:
            # 512 is the context length of the text encoder, hardcoded for now
            image_context_length = encoder_hidden_states.shape[1] - 512
            encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
            encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

        query, key, value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:

            def apply_rotary_emb(
                hidden_states: torch.Tensor,
                freqs_cos: torch.Tensor,
                freqs_sin: torch.Tensor,
            ):
                x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
                cos = freqs_cos[..., 0::2]
                sin = freqs_sin[..., 1::2]
                out = torch.empty_like(hidden_states)
                out[..., 0::2] = x1 * cos - x2 * sin
                out[..., 1::2] = x1 * sin + x2 * cos
                return out.type_as(hidden_states)

            query = apply_rotary_emb(query, *rotary_emb)
            key = apply_rotary_emb(key, *rotary_emb)

        # I2V task
        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            key_img, value_img = _get_added_kv_projections(attn, encoder_hidden_states_img)
            key_img = attn.norm_added_k(key_img)

            key_img = key_img.unflatten(2, (attn.heads, -1))
            value_img = value_img.unflatten(2, (attn.heads, -1))

            hidden_states_img = dispatch_attention_fn(
                query,
                key_img,
                value_img,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )
            hidden_states_img = hidden_states_img.flatten(2, 3)
            hidden_states_img = hidden_states_img.type_as(query)

        hidden_states = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


class MasaCtrlProcessor(nn.Module):

    _attention_backend = None
    _parallel_config = None

    def __init__(
            self, 
            start_step=4, 
            end_step=40, 
            start_layer=10,
            end_layer=42,
            layer_idx=None, 
            step_idx=None, 
            total_layers=42, 
            total_vace_layers=15,
            total_steps=50, 
            model_type="wan", 
            masking=False, 
            masking_layer = [0],
            frame_num=49,
            source_idx = [0],
            target_idx = [0],
            #source_threshold = 0.55,
            #target_threshold = 0.55
            ):
        """
        Mutual self-attention control for Stable-Diffusion model
        Args:
            start_step: the step to start mutual self-attention control
            start_layer: the layer to start mutual self-attention control
            layer_idx: list of the layers to apply mutual self-attention control
            step_idx: list the steps to apply mutual self-attention control
            total_steps: the total number of steps, must be same to the denoising steps used in denoising scheduler
            model_type: the model type, SD or SDXL
        """

        super().__init__()
        self.frame_num = frame_num
        self.total_steps = total_steps
        self.num_attn_layers = total_layers
        self.num_attn_vace_layers = total_vace_layers

        self.start_step = start_step
        self.end_step = end_step
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.attn_layer_idx = layer_idx if layer_idx is not None else list(range(start_layer, self.end_layer+1))
        self.step_idx = step_idx if step_idx is not None else list(range(start_step, self.end_step+1))

        print("MasaCtrl at denoising steps: ", self.step_idx)
        print("MasaCtrl at attn layers: ", self.attn_layer_idx)

        # we only consider dit block, not consider vace block
        self.cur_step = 1
        self.cur_att_layer = -self.num_attn_vace_layers*2 # self-attn + cross-attn in vace

        self.masactrl_apply = 0
        self.mask_apply = 0
        self.masking = masking
        self.masking_layer = masking_layer

        self.source_attn_map_list = []
        self.target_attn_map_list = []

        self.source_idx = source_idx
        self.target_idx = target_idx
        self.save_path = './results/mask/'
        os.makedirs(self.save_path, exist_ok=True)

        #self.source_threshold = source_threshold
        #self.target_threshold = target_threshold

        # TODO: check model embedding dimension (6/7)
        self.text_length = 512
        self.video_length = 20280
        self.F_out = frame_num//4 + 1 # flexible
        self.H_out = 30
        self.W_out = 52 
        #self.local_blending_source = None
        #self.local_blending_target = None

        self.flag_count = False

    def after_step(self):
        #print("## After step")
        
        ## when use simple masking,
        #self.source_attn_map_list = []
        #self.target_attn_map_list = []

        print("Masking Apply number:", self.mask_apply)
        print("MasaCtrl Apply number:", self.masactrl_apply) # 30
        self.mask_apply = 0
        self.masactrl_apply = 0

        pass

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[torch.Tensor] = None,
    ):

        out = self.attn_forward(
            attn,
            hidden_states,
            encoder_hidden_states,
            attention_mask,
            rotary_emb
        )

        # add multiply 2 -> because self-attn + cross-attn
        #print(self.cur_att_layer, self.num_attn_layers, self.is_cross, self.cur_step) # 60, 30
        if self.cur_att_layer == self.num_attn_layers*2:
            self.cur_att_layer = -self.num_attn_vace_layers*2
            #self.cur_step %= self.total_steps

            # after step
            self.after_step()

            if self.flag_count == False: # negative prompt (CFG)
                self.flag_count = True
            else: # positive prompt
                self.cur_step += 1
                self.flag_count = False

        return out

    # TODO: visualization attention map
    def attn_map_visualization(
        self,
        attn_map,
        target_flag=False,
        file_save=False,
        image_save=True,
    ):
        
        # pt & gif 저장할 폴더
        gif_name = 'block_'+str((self.cur_att_layer+1)//2)+'.gif'
        file_name = 'block_'+str((self.cur_att_layer+1)//2)+'.pt'
        if target_flag:
            os.makedirs(self.save_path + 'target/step_' + str(self.cur_step+1), exist_ok=True)
            save_name = self.save_path + 'target/step_' + str(self.cur_step+1) + "/" + gif_name
            file_save_name = self.save_path + 'target/step_' + str(self.cur_step+1) + "/" + file_name
        else:
            os.makedirs(self.save_path + 'source/step_' + str(self.cur_step+1), exist_ok=True)
            save_name = self.save_path + 'source/step_' + str(self.cur_step+1) + "/" + gif_name
            file_save_name = self.save_path + 'source/step_' + str(self.cur_step+1) + "/" + file_name
        
        if file_save:
            #print("Attention map file saving...")
            torch.save(attn_map, file_save_name)

        if image_save:
            #print("Attention map image saving...")

            # 임시 이미지 저장 폴더
            temp_dir = "./temp_frames"
            os.makedirs(temp_dir, exist_ok=True)

            # 각 frame 별로 저장
            filenames = []
            for i in range(len(attn_map)):
                fig, ax = plt.subplots()
                ax.imshow(attn_map[i].cpu())
                ax.axis('off')
                filename = os.path.join(temp_dir, f"frame_{i:02d}.png")
                plt.savefig(filename, bbox_inches='tight', pad_inches=0)
                plt.close(fig)
                filenames.append(filename)

            # gif로 저장
            with imageio.get_writer(save_name, mode='I', duration=250) as writer:
                for filename in filenames:
                    image = imageio.imread(filename)
                    writer.append_data(image)

            # 임시 파일 삭제
            for filename in filenames:
                os.remove(filename)
            os.rmdir(temp_dir)


    # make attention map
    def make_attn_map(
        self,
        attn_weight
    ) -> torch.Tensor:
        
        '''
        [src_uncond, tar_uncond, src_cond, tar_cond]
        '''
        B, H, L, D = attn_weight.shape

        attn_weight = attn_weight.mean(1) # [B, 20280, 512]

        # TODO: FlowEdit
        #src_attn_weight = attn_weight[2, :, self.source_idx]
        #tar_attn_weight = attn_weight[3, :, self.target_idx]
        
        # TODO: FlowAlign
        src_attn_weight = attn_weight[0, :, self.source_idx]
        tar_attn_weight = attn_weight[2, :, self.target_idx]

        ## 만약 단어가 2개 이상이면
        if len(self.source_idx) >= 2:
            src_attn_weight = src_attn_weight.sum(-1)
            #print(src_attn_weight.shape) # (20280, )
        if len(self.target_idx) >= 2:
            tar_attn_weight = tar_attn_weight.sum(-1)

        ## Reshape
        src_attn_weight = src_attn_weight.reshape(self.F_out, self.H_out, self.W_out)
        tar_attn_weight = tar_attn_weight.reshape(self.F_out, self.H_out, self.W_out)
        #print(tar_attn_weight.shape) # torch.Size([13, 30, 52])

        ## Normalization (each frame)
        #print(src_attn_weight.min(dim=1, keepdim=True)[0].shape) # (13, 1, 52)
        #'''
        src_attn_weight_min = src_attn_weight.min(dim=1, keepdim=True)[0].min(dim=2, keepdim=True)[0] 
        src_attn_weight_max = src_attn_weight.max(dim=1, keepdim=True)[0].max(dim=2, keepdim=True)[0]
        tar_attn_weight_min = tar_attn_weight.min(dim=1, keepdim=True)[0].min(dim=2, keepdim=True)[0] 
        tar_attn_weight_max = tar_attn_weight.max(dim=1, keepdim=True)[0].max(dim=2, keepdim=True)[0]
        
        src_attn_weight = (src_attn_weight - src_attn_weight_min) / (src_attn_weight_max - src_attn_weight_min)
        tar_attn_weight = (tar_attn_weight - tar_attn_weight_min) / (tar_attn_weight_max - tar_attn_weight_min)
        #'''

        ## File save & Visualization
        #self.attn_map_visualization(src_attn_weight, target_flag=False, file_save=True, image_save=False)
        #self.attn_map_visualization(tar_attn_weight, target_flag=True, file_save=True, image_save=False)

        #return (src_attn_weight, tar_attn_weight)

        ## cumulative masking
        self.source_attn_map_list.append(src_attn_weight)
        self.target_attn_map_list.append(tar_attn_weight)

    def attn_forward(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        # check current layer type
        self.cur_att_layer += 1
        self.is_cross = False if encoder_hidden_states == None else True # check cross attn

        encoder_hidden_states_img = None
        if attn.add_k_proj is not None:
            # 512 is the context length of the text encoder, hardcoded for now
            image_context_length = encoder_hidden_states.shape[1] - 512
            encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
            encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

        query, key, value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        #print(f'query: {query.shape}') # torch.Size([2, 32760, 12, 128])
        #print(f'key: {key.shape}') # torch.Size([2, 512, 12, 128])
        #print(f'value: {value.shape}') # torch.Size([2, 512, 12, 128])

        if rotary_emb is not None:

            def apply_rotary_emb(
                hidden_states: torch.Tensor,
                freqs_cos: torch.Tensor,
                freqs_sin: torch.Tensor,
            ):
                x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
                cos = freqs_cos[..., 0::2]
                sin = freqs_sin[..., 1::2]
                out = torch.empty_like(hidden_states)
                out[..., 0::2] = x1 * cos - x2 * sin
                out[..., 1::2] = x1 * sin + x2 * cos
                return out.type_as(hidden_states)

            query = apply_rotary_emb(query, *rotary_emb)
            key = apply_rotary_emb(key, *rotary_emb)

        # I2V task
        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            key_img, value_img = _get_added_kv_projections(attn, encoder_hidden_states_img)
            key_img = attn.norm_added_k(key_img)

            key_img = key_img.unflatten(2, (attn.heads, -1))
            value_img = value_img.unflatten(2, (attn.heads, -1))

            hidden_states_img = dispatch_attention_fn(
                query,
                key_img,
                value_img,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )
            hidden_states_img = hidden_states_img.flatten(2, 3)
            hidden_states_img = hidden_states_img.type_as(query)

        ############## kyujin ##############
        if not self.is_cross and ((self.cur_att_layer+1)//2) in self.attn_layer_idx and self.cur_step in self.step_idx:
            #print(f'{self.is_cross}, {self.cur_att_layer}')

            query_refined = query[0:1].repeat(2, 1, 1, 1)
            key_refined = key[0:1].repeat(2, 1, 1, 1)
            value_refined = value[0:1].repeat(2, 1, 1, 1)

            hidden_states = dispatch_attention_fn(
                query,
                key,
                value_refined,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )

            self.masactrl_apply += 1
        
        else:
            hidden_states = dispatch_attention_fn(
                query,
                key, 
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )

        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states