# Appearance-Guided Background Inpainting✨
A training-free approach to removing residual artifacts and restoring background appearance.

## Implementation✨
```python
python agbi_refined.py
```
> Implement `trilayer_inpainting_caption_subset.xlsx`

## Prepare Videos
```bash
AGBI/
├── background_refine_agbi # Results (folder)
├── comp_video # Input composite videos (folder)
├── mask_video # Foreground binary mask videos (folder)
└── source_bg_video # Naive background reconstruction results (folder)
```
> Here, we generate `source_bg_video` using [ROSE](https://rose2025-inpaint.github.io/).

## Core Codes✨
- ??
- ??

## Hyperparameters
| Hyperparameter | Value |
| :--- | :--- |
| Pretrained | [Wan2.1-VACE-1.3B-diffusers](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers) |
| Scheduler | UniPCMultistepScheduler |
| Target Sampling Steps | 50 |
| Classifier-Free Guidance Scale | 5.0 |
| Noise Strength | 0.8 |
| Start Timestep Index | 11 |
| Flow Shift | 3.0 |
| Initial Injection Steps | 10 |

## References
- [Training-free video editing](https://github.com/KyujinHan/Awesome-Training-Free-WAN2.1-Editing). 
