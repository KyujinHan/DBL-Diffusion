export MODEL_PATH="Wan-AI/Wan2.1-VACE-1.3B-diffusers"
export DATASET_EXCEL="./dataset/transparency_pexels_final_alpha_quality_final.xlsx"
export CUDA_VISIBLE_DEVICES=0,1,2,3

# bash train_controlnet.sh
accelerate launch train_unicon_compact_vace_LVOI.py \
  --tracker_name wan2.1-vace-unicon-lvoi \
  --wandb_name lora128-dora32-batch8-1e04 \
  --pretrained_model_name_or_path $MODEL_PATH \
  --dataset_name $DATASET_EXCEL \
  --weighting_scheme 'none' \
  --lora_rank 128 \
  --lora_alpha 256 \
  --dora_rank 32 \
  --dora_alpha 64 \
  --ve_threshold 0.05 \
  --x_lora_target_modules 'attn1.to_q,attn1.to_k,attn1.to_v,attn1.to_out.0,attn2.to_q,attn2.to_k,attn2.to_v,attn2.to_out.0,ffn.net.0.proj,ffn.net.2' \
  --x_lora_joint_modules 'joint_attn1.to_q_x,joint_attn1.to_k_x,joint_attn1.to_v_x' \
  --y_dora_target_modules 'attn1.to_q,attn1.to_k,attn1.to_v,attn1.to_out.0,attn2.to_q,attn2.to_k,attn2.to_v,attn2.to_out.0,ffn.net.0.proj,ffn.net.2' \
  --y_dora_joint_modules 'joint_attn1.to_q_y,joint_attn1.to_k_y,joint_attn1.to_v_y' \
  --flow_shift 3.0 \
  --mixed_precision bf16 \
  --dataset_folder ...[write-your-default-path]... \
  --output_dir ...[write-your-output-path]... \
  --train_batch_size 1 \
  --dataloader_num_workers 0 \
  --num_train_epochs 3 \
  --checkpointing_steps 500 \
  --gradient_accumulation_steps 2 \
  --learning_rate 1e-4 \
  --lr_scheduler constant \
  --optimizer AdamW \
  --adam_beta1 0.9 \
  --adam_beta2 0.95 \
  --max_grad_norm 1.0 \
  --allow_tf32 \
  --gradient_checkpointing \
  --report_to wandb \
  --rgba_vae_checkpoint ...[write-your-checkpoint-path]... \
  --using_dora_lora \