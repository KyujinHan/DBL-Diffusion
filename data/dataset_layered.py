import os
import cv2
import math
import pandas as pd
import torch
import numpy as np
import random

from torch.utils.data.dataset import Dataset


############################## Training
class LVOI_Dataset_VE(Dataset):
    def __init__(
        self,
        data_dir,
        dataset,
        height, # 480
        width, # 720
        max_num_frames,
        ve_threshold,
        device = 'cuda'
    ):
        self.defalut_path = data_dir
        self.height = height
        self.width = width
        self.max_num_frames = max_num_frames
        self.ve_threshold = ve_threshold
        print(f'## ve_threshold: {ve_threshold}')

        self.dataset = pd.read_excel(dataset)
        self.length = len(self.dataset)
        print(f"## Dataset length: {self.length}")

        self.random_color = [
            (0,0,0),
            (0,0,255),
            (0,255,0),
            (0,255,255),
            (255,0,0),
            (255,0,255),
            (255,255,0),
            (255,255,255)
        ]

        self.video_path = []
        self.rose_video_path = []
        self.alpha_path = []
        self.sam_video_path = []
        self.gen_mask_video_path = []
        self.gen_fg_video_path = []
        self.prompt = []
        self.layered_prompt = []
        self.quality1 = []
        self.quality2 = []
        self.load_videos()

        ### 통계
        print("## video_path", len(self.video_path))
        print("## rose_video_path", len(self.rose_video_path))
        print("## alpha_path", len(self.alpha_path))

        assert len(self.video_path) == len(self.rose_video_path)
        assert len(self.video_path) == len(self.alpha_path)


    def load_videos(self):
        for i in range(self.length):
            quality1 = self.dataset.iloc[i,2].strip()
            quality2 = self.dataset.iloc[i,3].strip()

            if quality2 == 'BAD':
                raise Exception('Please remove BAD cases')

            else:
                self.quality1.append(quality1) # matting results (sam or matanyone or sam+matanyone)
                self.quality2.append(quality2) # Visual effect (using gen-omnimatte result or not)

                video_name = self.dataset.iloc[i,0].strip()
                prompt = self.dataset.iloc[i,-1].strip()[len('The background is transparent. '):].strip()
                layered_prompt = self.dataset.iloc[i,-1].strip()
                #print(prompt)

                video_path = self.defalut_path + f'gt_video/{video_name}' # comp. video
                rose_video_path = self.defalut_path + f'ROSE_bg_video/ROSE_{video_name}' # bg video
                alpha_path = self.defalut_path + f'matanyone_mask_video/{video_name[:-4]}_pha.mp4' # alpha mask (matting)
                sam_video_path = self.defalut_path + f'sam_mask_video/Mask_{video_name}' # sam mask
                gen_fg_video_path = self.defalut_path + f'gen_omnimatte_rgba_fg_video/{video_name}/dt_fg00_rgb.mp4' # fg mask (VE)
                gen_mask_video_path = self.defalut_path + f'gen_omnimatte_rgba_fg_video/{video_name}/fg00_alpha.mp4' # alpha video (VE)

                self.video_path.append(video_path)
                self.rose_video_path.append(rose_video_path)
                self.alpha_path.append(alpha_path)
                self.sam_video_path.append(sam_video_path)
                self.gen_mask_video_path.append(gen_mask_video_path)
                self.gen_fg_video_path.append(gen_fg_video_path)
                self.prompt.append(prompt)
                self.layered_prompt.append(layered_prompt)


    def read_videos(self, video_path):
        cap = cv2.VideoCapture(video_path)
        assert cap.isOpened(), "Failed to open video"

        frames_list = []

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame = frame_rgb.astype(np.float32)

            frames_list.append(frame)

        cap.release()

        frames = np.stack(frames_list)  # (T, H, W, 3)
        frames = torch.from_numpy(frames).permute(0,3,1,2)
        #print(frames.shape, frames.dtype)

        #print(torch.max(frames), torch.min(frames))
        
        return frames

    def save_mask_video(self, video, out_path, fps=16):
        assert video.ndim == 4
        assert video.shape[1] == 3

        video = video.detach().cpu()

        T, C, H, W = video.shape

        # value range 처리
        if video.max() <= 1.0:
            video = video * 255.0

        video = video.clamp(0, 255).byte()

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H), isColor=True)

        for t in range(T):
            frame = video[t].permute(1, 2, 0).numpy()  # (H,W,3)
            writer.write(frame)

        writer.release()

    def read_mask_videos(self, mask_path):
        cap = cv2.VideoCapture(mask_path)
        assert cap.isOpened(), "Failed to open video"

        masks_list = []

        while True:
            ret, mask = cap.read()
            if not ret:
                break
            
            if mask.ndim == 3:
                mask = mask[..., 0]
            mask = mask.astype(np.float32)

            if mask.max() > 1.0:
                mask /= 255.0

            mask = np.where(mask > 0.5, 1., 0.)

            #### make bbox
            bin_mask = mask > 0.5
            h, w = bin_mask.shape
            new_mask = np.zeros((h, w), dtype=np.float32)

            ys, xs = np.where(bin_mask)
            xmin, xmax = xs.min(), xs.max()
            ymin, ymax = ys.min(), ys.max()

            new_mask[ymin:ymax+1, xmin:xmax+1] = 1.0
            ####

            #### mask seq upgrade (나중에)
            # TODO
            ####

            masks_list.append(new_mask)

        cap.release()

        masks = np.stack(masks_list)  # (T, H, W)
        masks = torch.from_numpy(masks).unsqueeze(1).expand(-1, 3, -1, -1) # (T, 3, H, W)

        return masks

    def read_sam_fg_alpha_videos(self, mask_path, sam_video_path, quality, threshold=0.05):
        cap_mat = cv2.VideoCapture(mask_path)
        cap_sam = cv2.VideoCapture(sam_video_path)
        
        assert cap_mat.isOpened(), "Failed to open video"
        assert cap_sam.isOpened(), "Failed to open video"

        masks_list = []

        while True:
            ret1, mask = cap_mat.read()
            ret2, sam = cap_sam.read()
            if not ret1 and not ret2:
                break
            
            if mask.ndim == 3:
                mask = mask[..., 0]
            mask = mask.astype(np.float32)

            if sam.ndim == 3:
                sam = sam[..., 0]
            sam = sam.astype(np.float32)

            if mask.max() > 1.0:
                mask /= 255.0
            if sam.max() > 1.0:
                sam /= 255.0

            if quality == 'mat-GOOD':
                mat_mask = np.where(mask > threshold, mask, 0.) # default 0.05 (filtering)
                masks_list.append(mat_mask)
            elif quality == 'sam-GOOD':
                sam_mask = np.where(sam > 0.5, 1., 0.)
                masks_list.append(sam_mask)
            elif (quality == 'GOOD') or (quality == 'NOT-BAD'):
                sam_mask = np.where(sam > 0.5, 1., 0.)
                mat_mask = np.where(mask > threshold, mask, 0.)
                merge_mask = np.where(sam_mask==1., 1., mat_mask)
                masks_list.append(merge_mask)
            else:
                raise Exception('Please check type')

        cap_mat.release()
        cap_sam.release()

        masks = np.stack(masks_list)  # (T, H, W)
        masks = torch.from_numpy(masks).unsqueeze(1).expand(-1, 3, -1, -1) # (T, 3, H, W)

        return masks

    def read_alpha_videos(self, mask_path, sam_video_path, gen_mask_video_path, gen_fg_video_path, video_path, quality1, quality2, threshold=0.05):
        cap_mat = cv2.VideoCapture(mask_path)
        cap_sam = cv2.VideoCapture(sam_video_path)
        cap_gen_mask = cv2.VideoCapture(gen_mask_video_path)
        cap_gen_fg = cv2.VideoCapture(gen_fg_video_path)
        cap_rgb = cv2.VideoCapture(video_path)
        
        assert cap_mat.isOpened(), "Failed to open video"
        assert cap_sam.isOpened(), "Failed to open video"
        assert cap_gen_mask.isOpened(), "Failed to open video"
        assert cap_gen_fg.isOpened(), "Failed to open video"
        assert cap_rgb.isOpened(), "Failed to open video"

        masks_list = []
        fg_video_list = []

        while True:
            ret1, mask = cap_mat.read()
            ret2, sam = cap_sam.read()
            ret3, gen_mask = cap_gen_mask.read()
            ret4, gen_fg = cap_gen_fg.read()
            ret5, rgb = cap_rgb.read()
            if not ret1 and not ret2 and not ret3 and not ret4 and not ret5: 
                break

            gen_fg = cv2.cvtColor(gen_fg, cv2.COLOR_BGR2RGB)
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            
            if mask.ndim == 3:
                mask = mask[..., 0]
            mask = mask.astype(np.float32)

            if sam.ndim == 3:
                sam = sam[..., 0]
            sam = sam.astype(np.float32)

            if gen_mask.ndim == 3:
                #print(np.array_equal(gen_mask[..., 0], gen_mask[..., 1])) # True
                #print(np.array_equal(gen_mask[..., 1], gen_mask[..., 2])) # True
                gen_mask = gen_mask[..., 0]
            gen_mask = gen_mask.astype(np.float32)

            if mask.max() > 1.0:
                mask /= 255.0
            if sam.max() > 1.0:
                sam /= 255.0
            if gen_mask.max() > 1.0:
                gen_mask /= 255.0

            mask = mask[:,:,None]
            sam = sam[:,:,None]
            gen_mask = gen_mask[:,:,None]

            if quality2 == 'mat-GOOD':
                if quality1 == 'mat-GOOD':
                    mat_mask = np.where(mask > 0.05, mask, 0.) # default 0.05 (filtering)
                    masks_list.append(mat_mask)

                    fg_video = np.where(mat_mask > 0, rgb, 0) # hard-rendered
                    fg_video_list.append(fg_video)

                elif quality1 == 'sam-GOOD':
                    sam_mask = np.where(sam > 0.5, 1., 0.)
                    masks_list.append(sam_mask)

                    fg_video = np.where(sam_mask > 0, rgb, 0) # hard-rendered
                    fg_video_list.append(fg_video)

                elif (quality1 == 'GOOD') or (quality1 == 'NOT-BAD'):
                    sam_mask = np.where(sam > 0.5, 1., 0.)
                    mat_mask = np.where(mask > 0.05, mask, 0.)
                    merge_mask = np.where(sam_mask==1., 1., mat_mask)
                    masks_list.append(merge_mask)
                    
                    fg_video = np.where(merge_mask > 0, rgb, 0) # hard-rendered
                    fg_video_list.append(fg_video)

                else:
                    raise Exception('Please check type')
                
            elif quality2 == 'gen-GOOD':
                gen_mask = np.where(gen_mask > 0.05, gen_mask, 0.)
                fg_video = np.where(gen_mask > 0, gen_fg, 0.).astype(np.uint8) # hard-rendered
                masks_list.append(gen_mask)
                fg_video_list.append(fg_video)

            elif quality2 == 'GOOD':
                if quality1 == 'mat-GOOD':
                    final_mask = np.where(mask > 0.05, mask, 0.) # default 0.05 (filtering)

                elif quality1 == 'sam-GOOD':
                    final_mask = np.where(sam > 0.5, 1., 0.)

                elif (quality1 == 'GOOD') or (quality1 == 'NOT-BAD'):
                    sam_mask = np.where(sam > 0.5, 1., 0.)
                    mat_mask = np.where(mask > 0.05, mask, 0.)
                    final_mask = np.where(sam_mask==1., 1., mat_mask)

                else:
                    raise Exception('Please check type')

                if self.ve_threshold > 0.0:
                    gen_mask = np.where(gen_mask > self.ve_threshold, gen_mask, 0.)

                mask_flag = np.where(final_mask > gen_mask, final_mask, 0.0) # important
                mask_flag = (mask_flag > 0.05).astype(np.uint8)

                merge_mask = np.where(final_mask > gen_mask, final_mask, gen_mask) # important
                #print(mask_flag.shape, merge_mask.shape, rgb.shape)

                gen_fg[mask_flag[:,:,0]==1] = rgb[mask_flag[:,:,0]==1]
                gen_fg = np.where(merge_mask > 0, gen_fg, 0.).astype(np.uint8) # hard-rendered # gray bg

                masks_list.append(merge_mask)
                fg_video_list.append(gen_fg)

            else:
                raise Exception('Please check type')

        cap_mat.release()
        cap_sam.release()
        cap_gen_mask.release()
        cap_gen_fg.release()
        cap_rgb.release()

        masks = np.stack(masks_list)  # (T, H, W, 1)
        masks = torch.from_numpy(masks).permute(0,3,1,2).expand(-1, 3, -1, -1) # (T, 3, H, W)

        fg_video = np.stack(fg_video_list)  # (T, H, W, 3)
        fg_video = torch.from_numpy(fg_video).permute(0,3,1,2)
        #print(f'fg_video shape: {fg_video.shape}')

        return fg_video, masks

    def __len__(self):
        return len(self.video_path)

    def __getitem__(self, index):
        quality1 = self.quality1[index] # mat
        quality2 = self.quality2[index] # VE
        video_path = self.video_path[index] # comp
        rose_video_path = self.rose_video_path[index] # bg
        alpha_path = self.alpha_path[index] # matanyone result
        sam_video_path = self.sam_video_path[index] # sam
        gen_mask_video_path = self.gen_mask_video_path[index] # gen-omnimatte alpha matte
        gen_fg_video_path = self.gen_fg_video_path[index] # gen-omnimatte fg rgb

        prompt = self.prompt[index]
        layered_prompt = self.layered_prompt[index]

        video = self.read_videos(video_path)
        rose_video = self.read_videos(rose_video_path)

        # GT RGBA foreground video
        fg_video, alpha_video = self.read_alpha_videos(alpha_path, sam_video_path, gen_mask_video_path, gen_fg_video_path, video_path, quality1, quality2) # [0,1]
        
        sam_alpha_video = self.read_sam_fg_alpha_videos(alpha_path, sam_video_path, quality1) # sam_video (for first frame region)
        mask_video = self.read_mask_videos(sam_video_path) # maks bbox [0,1]

        #
        T, C, H, W = video.shape
        sam_fg_video = torch.where(sam_alpha_video > 0, video, 0) # hard-rendered (sam-region)

        # bg color
        color = random.sample(self.random_color, 1)
        bg_color = (torch.tensor(color).view(1,3,1,1)/255.0) * 2 - 1 # [-1, 1]
        bg_color = bg_color.expand(T, -1, H, W) # (81, 3, 480, 832)
        #print(bg_color)

        # normalize
        video = (video / 255.0) * 2 - 1
        rose_video = (rose_video / 255.0) * 2 - 1
        fg_video = (fg_video / 255.0) * 2 - 1
        alpha_video = alpha_video * 2 - 1 # [-1, 1]
        sam_fg_video = (sam_fg_video / 255.0) * 2 - 1
        sam_alpha_video = sam_alpha_video * 2 - 1 # [-1, 1]

        # apply bg_color (hard-rendered)
        fg_video = torch.where(alpha_video>-1, fg_video, bg_color)
        sam_fg_video = torch.where(sam_alpha_video>-1, sam_fg_video, bg_color)

        return {
            'video_path': video_path,
            'video': video,
            'rose_video': rose_video,
            'sam_fg_video': sam_fg_video,
            'fg_video': fg_video,
            'alpha_video': alpha_video,
            'mask_video': mask_video,
            'bg_video': bg_color,
            'prompt': prompt,
            'layered_prompt': layered_prompt
        }
    
########### Inference
class LVOI_Dataset_VE_Inference(Dataset):
    def __init__(
        self,
        dataset_path,
        data_dir,
        height, # 480
        width, # 720
        max_num_frames,
        device = 'cuda'
    ):
        self.defalut_path = data_dir
        self.height = height
        self.width = width
        self.max_num_frames = max_num_frames

        self.random_color = [
            (0,0,0),
            (0,0,255),
            (0,255,0),
            (0,255,255),
            (255,0,0),
            (255,0,255),
            (255,255,0),
            (255,255,255)
        ]

        self.rose_video_path = []
        self.first_frame_path = []
        self.sam_mask_path = []
        self.bbox_mask_path = []
        self.prompt = []
        self.layered_prompt = []
        self.seed_list = []

        self.dataset = pd.read_excel(dataset_path)
        self.load_videos()

        ### 통계
        print("## first_frame_path", len(self.first_frame_path))
        print("## rose_video_path", len(self.rose_video_path))
        print("## bbox_mask_path", len(self.bbox_mask_path))

    # TODO: upgrade
    def load_videos(self):

        for i in range(len(self.dataset)):
            
            folder_name = self.dataset.iloc[i,0].strip()
            prompt = self.dataset.iloc[i,-2].strip()
            layered_prompt = 'The background is transparent. ' + prompt
            #print(prompt)

            rose_video_path = f'{self.defalut_path}/{folder_name}/example_{i+1}_resized.mp4' # orig video
            first_frame_path = f'{self.defalut_path}/{folder_name}/first_frame_{i+1}_resized.png'
            sam_mask_path = f'{self.defalut_path}/{folder_name}/first_mask_{i+1}.jpg'
            bbox_mask_path =  f'{self.defalut_path}/{folder_name}/example_{i+1}_bbox.mp4'

            self.rose_video_path.append(rose_video_path)
            self.first_frame_path.append(first_frame_path)
            self.sam_mask_path.append(sam_mask_path)
            self.bbox_mask_path.append(bbox_mask_path)
            self.prompt.append(prompt)
            self.layered_prompt.append(layered_prompt)
            self.seed_list.append(self.dataset.iloc[i,-1])

    def read_images(self, image_path):
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        assert img is not None, f"Failed to load image: {image_path}"

        # (H, W, 3)
        img = img.astype(np.uint8)

        # (1, H, W, 3)
        img = np.expand_dims(img, axis=0)

        imgs = torch.from_numpy(img).permute(0,3,1,2)

        return imgs

    def read_mask(self, mask_path):

        # grayscale로 읽기
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        assert mask is not None, f"Failed to load mask: {mask_path}"

        # binary mask (0 or 255)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # uint8
        mask = mask.astype(np.uint8)

        # (1, H, W)
        mask = np.expand_dims(mask, axis=0)

        # torch tensor
        masks = torch.from_numpy(mask)

        # optional: normalize to 0~1
        masks = masks.float() / 255.0

        # (1, 1, H, W)
        masks = masks.unsqueeze(1)

        return masks

    def read_videos(self, video_path):
        cap = cv2.VideoCapture(video_path)
        assert cap.isOpened(), "Failed to open video"

        frames_list = []

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame = frame_rgb.astype(np.float32)

            frames_list.append(frame)

        cap.release()

        frames = np.stack(frames_list)  # (T, H, W, 3)
        frames = torch.from_numpy(frames).permute(0,3,1,2)
        #print(frames.shape, frames.dtype)

        #print(torch.max(frames), torch.min(frames))
        
        return frames

    def read_mask_videos(self, mask_path):
        cap = cv2.VideoCapture(mask_path)
        assert cap.isOpened(), "Failed to open video"

        masks_list = []

        while True:
            ret, mask = cap.read()
            if not ret:
                break
            
            if mask.ndim == 3:
                mask = mask[..., 0]
            mask = mask.astype(np.float32)

            if mask.max() > 1.0:
                mask /= 255.0

            mask = np.where(mask > 0.5, 1., 0.)

            #### mask seq upgrade (나중에)
            # TODO
            ####

            masks_list.append(mask)

        cap.release()

        masks = np.stack(masks_list)  # (T, H, W)
        masks = torch.from_numpy(masks).unsqueeze(1).expand(-1, 3, -1, -1) # (T, 3, H, W)

        return masks

    def __len__(self):
        return len(self.rose_video_path)

    def __getitem__(self, index):
        
        rose_video_path = self.rose_video_path[index]
        first_frame_path = self.first_frame_path[index]
        sam_mask_path = self.sam_mask_path[index]
        bbox_mask_path = self.bbox_mask_path[index]
        seed = self.seed_list[index]

        prompt = self.prompt[index]
        layered_prompt = self.layered_prompt[index]

        rose_video = self.read_videos(rose_video_path)
        first_frame = self.read_images(first_frame_path)
        bbox_mask = self.read_mask_videos(bbox_mask_path) # [0,1]
        first_frame_mask = self.read_mask(sam_mask_path)
        print(first_frame_mask.shape)

        T, C, H, W = rose_video.shape
        fg_first_frame = torch.where(first_frame_mask > 0, first_frame, 0) # hard-rendered (sam-region)
        
        # bg color
        color = random.sample(self.random_color, 1)
        bg_color = (torch.tensor(color).view(1,3,1,1)/255.0) # [-1, 1]
        bg_color = bg_color.expand(T, -1, H, W) # (81, 3, 480, 832)
        #print(bg_color)

        # normalize
        rose_video = (rose_video / 255.0)
        first_frame = (first_frame / 255.0)
        fg_first_frame = (fg_first_frame / 255.0)

        # apply bg_color (hard-rendered)
        fg_first_frame = torch.where(first_frame_mask>0, fg_first_frame, bg_color[0])
        #print(first_frame.shape) # 1, 3, 480, 832
        #print(fg_first_frame.shape) # 1, 3, 480, 832

        return {
            'rose_video': rose_video,
            'fg_first_frame': fg_first_frame,
            'first_frame': first_frame,
            'bg_video': bg_color,
            'mask_video': bbox_mask,
            'prompt': prompt,
            'layered_prompt': layered_prompt,
            'seed': seed
        }