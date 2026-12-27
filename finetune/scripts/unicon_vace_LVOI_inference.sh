export MODEL_PATH="Wan-AI/Wan2.1-VACE-1.3B-diffusers"
export DATASET_EXCEL="./dataset/LVOI_subset_examples.xlsx"
export CUDA_VISIBLE_DEVICES=0

# bash
accelerate launch unicon_vace_LVOI_inference.py \
  --pretrained_model_name_or_path $MODEL_PATH \
  --dataset_name $DATASET_EXCEL \
  --dataset_folder ./dataset/insert/ \
  --save_folder ./dataset/results_dbl_insert \
  --lora_rank 128 \
  --lora_alpha 256 \
  --dora_rank 32 \
  --dora_alpha 64 \
  --checkpoint_path ...[write-your-checkpoint-path]... \
  --x_lora_target_modules 'attn1.to_q,attn1.to_k,attn1.to_v,attn1.to_out.0,attn2.to_q,attn2.to_k,attn2.to_v,attn2.to_out.0,ffn.net.0.proj,ffn.net.2' \
  --x_lora_joint_modules 'joint_attn1.to_q_x,joint_attn1.to_k_x,joint_attn1.to_v_x' \
  --y_dora_target_modules 'attn1.to_q,attn1.to_k,attn1.to_v,attn1.to_out.0,attn2.to_q,attn2.to_k,attn2.to_v,attn2.to_out.0,ffn.net.0.proj,ffn.net.2' \
  --y_dora_joint_modules 'joint_attn1.to_q_y,joint_attn1.to_k_y,joint_attn1.to_v_y' \
  --rgba_vae_checkpoint ...[write-your-checkpoint-path]... \
  --using_dora_lora \
  --ve_threshold 0.05 \