# 1) define
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import cv2
import numpy as np
import torch
import pandas as pd
import argparse
import omegaconf

from diffusers.utils import export_to_video
from diffusers import AutoencoderKLWan, WanVACEPipeline # pipeline_wan.py
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

from vace_attention import register_attention_processor

from tqdm import tqdm

# 1) load video
# helper function to load videos
def prepare_video(video_path):

    cap = cv2.VideoCapture(video_path)
    assert cap.isOpened(), "Failed to open video"

    depth_frames = []

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        depth = frame_rgb.astype(np.float32)

        depth_frames.append(depth)

    cap.release()

    depth_frames = np.stack(depth_frames)  # (T, H, W, 3)
    depth_frames = torch.from_numpy(depth_frames).permute(0,3,1,2).unsqueeze(0)
    #print(depth_frames.shape, depth_frames.dtype) # (1, T, C, H, W)

    #print(torch.max(depth_frames), torch.min(depth_frames))
    depth_frames = depth_frames / 255.0 # [0,1]
    
    return depth_frames

def prepare_mask(mask_path, dilation_kernel=7, dilation_iter=1, flag_bbox=False):

    cap = cv2.VideoCapture(mask_path)
    assert cap.isOpened(), "Failed to open video"

    masks_list = []

    # dilation kernel
    kernel = np.ones((dilation_kernel, dilation_kernel), np.uint8)

    while True:
        ret, mask = cap.read()
        if not ret:
            break
        
        if mask.ndim == 3:
            mask = mask[..., 0]
        mask = mask.astype(np.float32)

        if mask.max() > 1.0:
            mask /= 255.0

        if not flag_bbox:
            mask = (mask > 0.05).astype(np.uint8)
            
            # dilation
            mask = cv2.dilate(mask, kernel, iterations=dilation_iter)

        if flag_bbox:
            #mask = np.where(mask > 0.5, 1., .0)
            mask = np.where(mask > 0.1, mask, 0) # threshold-filtering
            mask = (mask > 0).astype(np.uint8)

            # dilation
            mask = cv2.dilate(mask, kernel, iterations=dilation_iter)

            #### make bbox
            bin_mask = mask > 0.5
            h, w = bin_mask.shape
            new_mask = np.zeros((h, w), dtype=np.float32)

            ys, xs = np.where(bin_mask)
            xmin, xmax = xs.min(), xs.max()
            ymin, ymax = ys.min(), ys.max()

            new_mask[ymin:ymax+1, xmin:xmax+1] = 1.0
            ####
            
            masks_list.append(new_mask)

        else:
            masks_list.append(mask)

    cap.release()

    masks = np.stack(masks_list)  # (T, H, W)
    masks = torch.from_numpy(masks).unsqueeze(1).expand(-1, 3, -1, -1).unsqueeze(0) # (1, T, 3, H, W)

    return masks.clone()


if __name__ == '__main__':

    model_id = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
    flow_shift = 3.0  # 5.0 for 720P, 3.0 for 480P
    scheduler = UniPCMultistepScheduler(prediction_type='flow_prediction', use_flow_sigmas=True, num_train_timesteps=1000, flow_shift=flow_shift)
    pipe = WanVACEPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = scheduler
    pipe.to("cuda")

    num_layers = pipe.transformer.config.num_layers
    vace_layers = len(pipe.transformer.config.vace_layers)

    # load video
    dataset = pd.read_excel('./trilayer_inpainting_caption_subset.xlsx')
    save_path = './background_refine_agbi'
    os.makedirs(save_path, exist_ok=True)

    for i in tqdm(range(len(dataset))):

        video_path = dataset.iloc[i, 0].strip()

        print(f'video name: {video_path}')

        video = prepare_video(f'./comp_video/{video_path}')

        mask_path = f'./mask_video/{video_path[:-4]}_alpha.mp4' # object-mask

        bbox_mask_video = prepare_mask(mask_path, 
                                dilation_kernel=7, 
                                dilation_iter=1, 
                                flag_bbox=True)

        segment_mask_video = prepare_mask(mask_path, 
                                        dilation_kernel=7, 
                                        dilation_iter=1, 
                                        flag_bbox=False)

        source_bg_video_path = f'./source_bg_video/ROSE_{video_path}'

        naive_video = prepare_video(source_bg_video_path) # with ghosting-effect
        fps = 16 # fixed

        #print(len(video)) # 81
        #print(fps) # 16.0
        #print(video.shape) # ()

        ########################################### prompt
        prompt = dataset.iloc[i, -1].strip()
        negative_prompt = 'Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards'
        print(prompt)
        ###########################################

        # inference
        # model register
        ## agbi hyperparameters
        num_inference_steps = 50
        source_strength = 0.8
        change_cond_steps = 10
        target_guidance_scale = 5.0
        num_frames = len(video[0]) 

        # condition
        bbox_final_video = video.clone()
        bbox_final_video = torch.where(bbox_mask_video == 1, 0.5, bbox_final_video) # in [0,1] 0.5 is gray

        #export_to_video(bbox_final_video[0].permute(0, 2, 3, 1).cpu().float().numpy(), './bbox_mask_video.mp4', fps=16)

        segment_final_video = video.clone()
        segment_final_video = torch.where(segment_mask_video == 1, 0.5, segment_final_video) # in [0,1] 0.5 is gray

        #export_to_video(segment_final_video[0].permute(0, 2, 3, 1).cpu().float().numpy(), './segment_mask_video.mp4', fps=16)

        # attention
        register_attention_processor(pipe.transformer, 
                                    processor_type = "WanAttnProcessor2_0",
                                )

        print(f'source_strength: {source_strength}')
        print(f'## Dual mask version: {change_cond_steps}')
        
        output = pipe.refinement(
            video = bbox_final_video, # masked_video (condition)
            mask = bbox_mask_video, # mask_sequence (condition)
            source_video = naive_video,
            source_video_condition = segment_final_video, #final_video, # (masked_)video (condition)
            source_mask_condition = segment_mask_video, #mask_video, #torch.zeros(mask_video.shape), # mask_sequence (condition)
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=480,
            width=832,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            strength=source_strength,
            change_cond_steps=change_cond_steps,
            guidance_scale=target_guidance_scale,
            generator=torch.Generator().manual_seed(42),
        ).frames[0]

        # save
        export_to_video(output, 
                        f'{save_path}/{video_path[:-4]}_bg_refine_agbi.mp4', 
                        fps=16)
    
    print("### AGBI Finish!! ###")