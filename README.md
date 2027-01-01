# DBL-Diffusion: Explicit Layer Modeling for Video Object Insertion and Video Layer Decomposition🔥

<p align="center">
    <a href="https://arxiv.org/abs/2607.25802"><img alt="badge1" src="https://img.shields.io/badge/Paper-arXiv-red"></a>
    <a href="https://kyujinhan.github.io/dual-branch-layered-diffusion/"><img alt="badge1" src="https://img.shields.io/badge/Project%20page-8A2BE2"></a>
    <!-- <a href="https://huggingface.co/datasets/kyujinpy/TriLayer-RGBA"><img alt="badge1" src="https://img.shields.io/badge/TriLayer-Huggingface-yellow"></a> -->
    <a href="https://youtu.be/dFPH_xYZdYY?si=7SMl0tmdE5jhEnKw"><img src="https://img.shields.io/badge/YouTube-Teaser-FF0000?logo=youtube&amp;logoColor=white" alt="YouTube Video"></a>
</p>

🤗 If DBL-Diffusion is useful for your research, a star ⭐ on the github repository would be greatly appreciated!

<p align="center">
    <a href="#"><b>Kyujin Han</b></a> &ensp;
    <a href="#"><b>Seungjoo Shin</b></a> &ensp;
    <a href="#"><b>Sunghyun Cho</b></a><sup>†</sup> &ensp;
</p>

<p align="center">
Computer Graphics Lab, POSTECH
</p>

<p align="center">
<sup>†</sup>Corresponding authors
</p>

<p align="center">
  <b>One scene. Two explicit representation. RGB scene content & RGBA foreground layer.</b>
</p>

![](./images/teaser.png)   

<!--
Most video editing systems still lack explicit layered video representations, limiting realistic compositing, object reuse, and consistent manipulation.
This limitation is particularly evident in video object insertion and video layer decomposition, where existing methods lack direct supervision for foreground layers that capture both objects and their associated visual effects.
We introduce **🔥TriLayer🔥**, a triplet video dataset containing aligned composite--background--foreground videos, where the foreground layers include both object appearance and associated visual effects. 
With aligned triplet supervision, **TriLayer** enables explicit supervised learning of layered video representations for the first time.
Building on this dataset, we propose **🔥DBL-Diffusion🔥**, a dual-branch diffusion framework that jointly models scene-level RGB content and RGBA foreground layers through cross-branch interaction during denoising.
We instantiate the framework in two tasks: **⭐DBL-Insert⭐** for layered object insertion, which generates explicit RGBA layers for realistic compositing and flexible post-editing, and **⭐DBL-Decompose⭐** for video layer decomposition, which recovers foreground and background layers using triplet supervision. 
Experiments demonstrate that explicit layer modeling substantially improves both insertion fidelity and decomposition quality.
-->

**🤗We will publicly release the code, dataset, and pretrained models soon ([issue #1](https://github.com/KyujinHan/DBL-Diffusion/issues/1)).🤗**  

## 📢 News
- **2026.12.27** 🔥 **DBL-Insert** is now available! Download it on [DBL-Insert](https://huggingface.co/kyujinpy/DBL-Insert).
- **2026.12.24** 🔥 **TriLayer Dataset** is now available! Download it on [TriLayer-RGBA](https://huggingface.co/datasets/kyujinpy/TriLayer-RGBA).
- **2026.12.23** 🔥 **Video Layer Decomposition Benchmark** is now available! Check out [VLD-Benchmark](https://huggingface.co/datasets/kyujinpy/VLD-Benchmark).
- **2026.12.18** 🎉 **DBL-Diffusion** has been accepted to [ICLR 2027](https://openreview.net/forum?id=fDWkoNKQ9E&noteId=zwwPfhSXmg)!
- **2026.09.27** 🚀 We have released our [project page](https://kyujinhan.github.io/dual-branch-layered-diffusion/) and teaser video! Explore controllable video editing with explicit RGB and RGBA layers.
- ~~[2026. 07. 26.] - Release the [paper](https://arxiv.org/abs/2607.25802v2) on arXiv!~~

# Table of Contents📖
1. [TriLayer Datasets📚](https://github.com/KyujinHan/DBL-Diffusion#trilayer-dataset)
2. [Conda🤖](https://github.com/KyujinHan/DBL-Diffusion#conda)
3. [Inference🌊](https://github.com/KyujinHan/DBL-Diffusion#inference)
4. [Training🤗](https://github.com/KyujinHan/DBL-Diffusion#training)
5. [VFX ComfyUI🌠](https://github.com/KyujinHan/DBL-Diffusion#comfyui)
6. [BibTex](https://github.com/KyujinHan/DBL-Diffusion#comfyui)

  
# TriLayer Dataset📚
| ![](./images/dataset.jpg) | 
|:--:| 
| *🔥TriLayer🔥 provides aligned composite, background, and foreground videos for each sample.* |

- The composite video contains the original scene with the object present.   
- The foreground video and its alpha matte capture both opaque object regions and semi-transparent effects such as shadows and reflections.   
- The background video contains neither the object nor its associated effects, serving as a clean reference for decomposition and as the input for layered object insertion.   
  
Although each sample contains three aligned videos, these are not independent layers; the composite is physically formed by alpha-compositing the foreground layer onto the background.   
The dataset contains **3,908 video triplets** spanning diverse objects, motions, environments, and lighting conditions.

```bash
# Key File Description

TriLayer-RGBA/
├── transparency_pexels_final_alpha_quality_final.xlsx # Video Object Insertion Caption
├── trilayer_inpainting_caption_final.xlsx # Video Inpainting Caption
├── gt_video/ # Composite ground-truth
│   └── {video_name}.mp4
├── sam_mask_video/ # Object SAM binary mask
│   └── Mask_{video_name}.mp4
├── matanyone_mask_video/ # Object alpha matte
│   ├── {video_name}_fgr.mp4
│   └── {video_name}_pha.mp4
├── bg_agbi_video/ # Refined BG ground-truth
│   └── {video_name}_BG.mp4
├── ROSE_bg_video/ # Naive BG videos
│   └── ROSE_{video_name}.mp4
├── gen_omnimatte_rgba_fg_video/
│   └── {video_name}.mp4/
│       ├── bg.mp4
│       ├── fg00_alpha.mp4 # FG alpha matte w/ visual effect
│       └── dt_fg00_rgb.mp4 # FG RGB w/ visual effect
```
> `{video_name}` denotes the video filename without the .mp4 extension, and the corresponding video names can be found in the Excel file.

| Dataset | **Link🤗** | Number of videos | Frames | Resolution | Public |
| --- | --- | --- | --- | --- | --- |
| **TriLayer** | **[kyujinpy/TriLayer-RGBA🤗](https://huggingface.co/datasets/kyujinpy/TriLayer-RGBA)** | 3,908 | 81 | 480 x 832 | ✅ |
| **VLD-Benchmark** | **[kyujinpy/VLD-Benchmark🤗](https://huggingface.co/datasets/kyujinpy/VLD-Benchmark)** | 50 | 81 | 480 x 832 | ✅ |
> VLD-Benchmark: Independent video layer decomposition benchmark

## Background refinement
| ![](./images/agbi.jpg) | 
|:--:| 
| *Comparison of background refinement with inpainting-based results.* |

Existing video object removal methods can remove the target object and their visual effects, but often leave residual artifacts (e.g., afterimage and ghosting) in the reconstructed background.   
  
To this end, we propose the **✨Appearance-Guided Background Inpainting (AGBI)✨** for refining residual artifacts in object-removed backgrounds with appearance guidance from the source video.

```python
cd ./AGBI

python agbi_refined.py
```  
For more implementation details, please refer to the code [AGBI_README.md](https://github.com/KyujinHan/DBL-Diffusion/tree/master/AGBI)🤗.  
> ✨Code reference: [Training-free video editing](https://github.com/KyujinHan/Awesome-Training-Free-WAN2.1-Editing). 

# Conda🤖
```bash
conda env create -f dbl_diffusion_environment.yml
conda activate dbl-diffusion

cd ./diffusers
pip install -e .
```
  
# Inference🌊
```bash
# Model weights location (recommendation)
├── finetune
│   ├── dbl-decompose-checkpoint # [User Configuration]
│   |   └── unicon_transformer/
│   |   |   ├── config.json
│   |   |   └── diffusion_pytorch_model.safetensors
│   └── dbl-insert-checkpoint # [User Configuration]
│   |   ├── unicon_transformer/
│   |   |   ├── config.json
│   |   |   └── diffusion_pytorch_model.safetensors
│   ├── dataset/
│   |   ├── insert/ # insertion examples
│   |   ├── LVOI_subset_examples.xlsx
│   |   ├── decompose/ # decomposition examples
│   |   └── LD_subset_examples.xlsx
```

| Model | **Link🤗** | Frames | Resolution | CFG | Public |
| --- | --- | --- | --- | --- | --- |
| **RGBA VAE(WAN-Alpha)** | **[kyujinpy/WAN-Alpha-v1.0🤗](https://huggingface.co/kyujinpy/WAN-Alpha-v1.0)** | - | - | - | ✅ (unofficial) |
| **DBL-Insert** | **[kyujinpy/DBL-Insert🤗](https://huggingface.co/kyujinpy/DBL-Insert)** | 81 | 480 x 832 | 5.0 | ✅ |
| **DBL-Decompose** | **[kyujinpy/DBL-Decompose🤗](https://huggingface.co/kyujinpy/DBL-Decompose)** | 81 | 480 x 832 | 5.0 | ❌(TODO) |
> ⚠️Inference time (`one A100 80GB`): about 60 min per video.

## DBL-Insert⭐
```bash
sh ./scripts/unicon_vace_LVOI_inference.sh
```
> Inference script: [unicon_vace_LVOI_inference.sh](https://github.com/KyujinHan/DBL-Diffusion/blob/master/finetune/scripts/unicon_vace_LVOI_inference.sh)

> [!IMPORTANT]
> Before training, please update the following paths in
> `./scripts/unicon_vace_LVOI_inference.sh`.
> ```bash
> --checkpoint_path ./dbl-insert-checkpoint \
> --rgba_vae_checkpoint ./VAE-checkpoints \
> ```

## DBL-Decompose⭐
```python
sh ./scripts/unicon_vace_LD_inference.sh
```
> Inference script: [unicon_vace_LD_inference.sh](https://github.com/KyujinHan/DBL-Diffusion/blob/master/finetune/scripts/unicon_vace_LD_inference.sh)

> [!IMPORTANT]
> Before training, please update the following paths in
> `./scripts/unicon_vace_LD_inference.sh`.
> ```bash
> --checkpoint_path ./dbl-decompose-checkpoint \
> --rgba_vae_checkpoint ./VAE-checkpoints \
> ```

# Training🤗
First, you need to prepare [TriLayer](https://huggingface.co/datasets/kyujinpy/TriLayer-RGBA) dataset and ensure that its directory structure matches the format above.  
Our training scripts are configured for `four NVIDIA A100 80GB GPUs`.  

> [!WARNING]
> Compatibility between the newly updated **TriLayer dataset** on HuggingFace
> and our training code has not yet been tested.
> Please verify the dataset structure before training.

Below are example paths for the dataset and checkpoints used in training.  
```bash
# Example path

DBL-Diffusion/
├── finetune/
│   ├── VAE-checkpoints/
│   |   └── rgba/ # RGBA VAE checkpoint [User Configuration]
│   ├── scripts/
│   ├── utils/
│   ├── data/
│   ├── dataset/
│   |   ├── TriLayer-RGBA/ # TriLayer Dataset [User Configuration]
│   |   └── transparency_pexels_final_alpha_quality_final.xlsx # training file [User Configuration]
│   ├── dbl-decompose-checkpoint/
│   └── dbl-insert-checkpoint/
```

## DBL-Insert⭐
```bash
sh ./scripts/train_unicon_compact_vace_LVOI.sh
```
> Training script: [train_unicon_compact_vace_LVOI.sh](https://github.com/KyujinHan/DBL-Diffusion/blob/master/finetune/scripts/train_unicon_compact_vace_LVOI.sh)

> [!IMPORTANT]
> Before training, please update the following paths in
> `./scripts/train_unicon_compact_vace_LVOI.sh`.
> ```bash
> --dataset_folder ./dataset/TriLayer-RGBA \
> --output_dir ./dbl-insert-checkpoint \
> --rgba_vae_checkpoint ./VAE-checkpoints \
> ```

## DBL-Decompose⭐
```bash
sh ./scripts/train_unicon_compact_vace_LD.sh
```
> Training script: [train_unicon_compact_vace_LD.sh](https://github.com/KyujinHan/DBL-Diffusion/blob/master/finetune/scripts/train_unicon_compact_vace_LD.sh)

> [!IMPORTANT]
> Before training, please update the following paths in
> `./scripts/train_unicon_compact_vace_LD.sh`.
> ```bash
> --dataset_folder ./dataset/TriLayer-RGBA \
> --output_dir ./dbl-decompose-checkpoint \
> --rgba_vae_checkpoint ./VAE-checkpoints \
> ```

# VFX🔥 ComfyUI Guideline🌠
![](./images/comfyui.PNG)  

| Model | **Link🤗** | Frames | Resolution | CFG | Public |
| --- | --- | --- | --- | --- | --- |
| **RGBA VAE(WAN-Alpha)** | **[kyujinpy/WAN-Alpha-v1.0🤗](https://huggingface.co/kyujinpy/WAN-Alpha-v1.0)** | - | - | - | ✅ (unofficial) |
| **DBL-Insert-VFX** | **[kyujinpy/DBL-Insert-VFX🤗](https://huggingface.co/kyujinpy/DBL-Insert-VFX)** | 81 | 480 x 832 | 5.0 | ❌(TODO) |
| **DBL-Decompose-VFX** | **[kyujinpy/DBL-Decompose-VFX🤗](https://huggingface.co/kyujinpy/DBL-Decompose-VFX)** | 81 | 480 x 832 | 5.0 | ❌(TODO) |
> Our VFX models support four types of effects: `fire`, `smoke`, `water`, and `explosion`.

```python
(To be continue...)
```


# TO-DO list
- [x] Release demo video
- [x] Release dataset and benchmark
- [x] Release training code
- [ ] Release inference code and weights
- [ ] Release `diffusers🤗` library.
- [ ] Release VFX ComfyUI (with `ETRI`)

# BibTex
```
@inproceedings{han2027explicitlayer,
  author    = {Han, kyujin and Shin, seungjoo and Cho, sunghyun},
  title     = {Explicit Layer Modeling for Video Object Insertion and Video Layer Decomposition},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
}
```

# Acknowledgement
This work was supported by the Institute of Information & Communications Technology Planning & Evaluation (IITP) grants funded by the Korea government (MSIT) (No. RS-2024-00395401, Development of VFX creation and combination using generative AI; No. RS-2026-25511821; No. RS-2019-II191906, Artificial Intelligence Graduate School Program (POSTECH); No. RS-2024-00457882, AI Research Hub Project).
