import torch
import cv2
import os
import imageio
import numpy as np
import matplotlib.pyplot as plt

# 각 데이터셋 별 시각화
## alpha_video
## fg_video (input, hard-rendered)

def data_visualization(alpha_video, fg_video, dataset_name, out_dir = './checking', fps=16):
    '''
    shape: (1, T, C, H, W)
    fg_video: [-1,1]
    alpha_vide: [-1,1]
    '''
    
    T, C, H, W = fg_video[0].shape
    os.makedirs(out_dir, exist_ok=True)

    # to cpu, remove gradients
    fg = fg_video[0].detach().cpu()
    alpha = alpha_video[0].detach().cpu()

    # denormalization
    alpha = (alpha + 1)/2 # [0,1]
    fg = (fg + 1)/2 # [0,1]

    # OpenCV VideoWriter 설정 (mp4)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(os.path.join(out_dir, f"{dataset_name}_fg_video.mp4"), fourcc, fps, (W, H))

    T = fg.shape[0]
    for t in range(T):

        # --------------------------
        # 1) FG frame 저장
        # --------------------------
        fg_frame = fg[t]                       # (3, H, W)

        # If float, convert to uint8
        if fg_frame.dtype != torch.uint8:
            fg_frame = (fg_frame * 255).clamp(0, 255).byte()

        # CHW -> HWC
        fg_img = fg_frame.permute(1, 2, 0).numpy()  # RGB

        # RGB → BGR
        fg_bgr = cv2.cvtColor(fg_img, cv2.COLOR_RGB2BGR)

        writer.write(fg_bgr)
    writer.release()

    # OpenCV VideoWriter 설정 (mp4)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(os.path.join(out_dir, f"{dataset_name}_alpha_video.mp4"), fourcc, fps, (W, H))
        
    for t in range(T):
        # --------------------------
        # 2) Alpha frame 저장
        # --------------------------
        alpha_frame = alpha[t]  # (3, H, W)

        # -------------------------------
        # 3채널 → 1채널 (mean)
        # -------------------------------
        alpha_gray = alpha_frame.mean(dim=0)  # (H, W)

        if alpha_gray.dtype != torch.uint8:
            alpha_gray = (alpha_gray * 255).clamp(0, 255).byte()
            
        alpha_gray = alpha_gray.unsqueeze(0).expand(3,-1,-1)
        alpha_img = alpha_gray.permute(1, 2, 0).numpy()  # H×W (1ch)

        writer.write(alpha_img)
    writer.release()

    print(f"Saved {T} frames to: {out_dir}")