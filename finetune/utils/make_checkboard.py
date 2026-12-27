import torch
import numpy as np
import cv2
import os

from tqdm import tqdm

def make_checkerboard(H, W, tile=40):
    board = np.zeros((H, W, 3), dtype=np.float32)
    for y in range(0, H, tile):
        for x in range(0, W, tile):
            if (x//tile + y//tile) % 2 == 0:
                board[y:y+tile, x:x+tile] = 0.8
            else:
                board[y:y+tile, x:x+tile] = 0.6
    return board

def composite_on_checkerboard(rgb, alpha):
    """
    rgb   : (3,H,W) float [0,1]
    alpha : (1,H,W)   float [0,1]
    """
    _, H, W = alpha.shape
    bg = make_checkerboard(H, W)
    bg = torch.tensor(bg).permute(2,0,1)
    #print(bg.shape) # (3, H, W)

    comp = rgb * alpha + bg * (1 - alpha)
    return comp

def save_rgba_checkerboard_video(
    alpha_video,
    fg_video,
    dataset_name,
    out_dir = './checking_RGBA', 
    fps=16
):
    """
    rgb_video   : (T,3,H,W) float [0,1]
    alpha_video : (T,3,H,W)   float [0,1]
    """

    os.makedirs(out_dir, exist_ok=True)

    T, C, H, W = fg_video[0].shape

    # to cpu, remove gradients
    fg_video = fg_video[0].detach().cpu()
    alpha_video = alpha_video[0].detach().cpu()

    #print(fg_video.shape)
    #print(alpha_video.shape)

    # denormalization
    alpha_video = (alpha_video + 1)/2 # [0,1]
    fg_video = (fg_video + 1)/2 # [0,1]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(os.path.join(out_dir, f"{dataset_name}_RGBA_video.mp4"), fourcc, fps, (W, H))

    for t in range(T):
        fg   = fg_video[t]
        alpha = alpha_video[t]

        alpha_gray = alpha.mean(dim=0)  # (H, W)
        alpha_gray = alpha_gray.unsqueeze(0) # (1, H, W)
        
        #print(fg.shape)
        #print(alpha_gray.shape)

        # checkerboard composite
        comp = composite_on_checkerboard(fg, alpha_gray)

        # float → uint8
        comp_uint8 = (comp * 255).clamp(0, 255).byte()

        # CHW -> HWC
        comp_uint8 = comp_uint8.permute(1, 2, 0).numpy() # RGB

        # RGB → BGR (OpenCV)
        comp_bgr = cv2.cvtColor(comp_uint8, cv2.COLOR_RGB2BGR)

        writer.write(comp_bgr)

    writer.release()


#############################################
#if __name__ == '__main__':
#    out_path = './checkboard_RGBA'
#    pred_results = './checking-epoch2-v3/'
#    rgb_videos = [rgb for rgb in os.listdir(pred_results) if 'fg' in rgb]
#
#    for rgb_path in tqdm(rgb_videos):
#        save_rgba_checkerboard_video(out_path, rgb_videos, rgb_videos.replace('fg', 'alpha'))