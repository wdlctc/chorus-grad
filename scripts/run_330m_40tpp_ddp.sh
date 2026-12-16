#!/usr/bin/env bash
# 330M Dense 40-TPP Full Training + 8-Task Downstream Eval (Matches arXiv:2611.10556v2 Table 1 & 2!)
# Config: 24L / d=1024 / 16Q-8KV / d_ff=2752 / V=50304 / 50,349 steps * 262,144 tok = 13.2B tokens (40 TPP)
# Paper reference numbers (330M Dense 40-TPP):
#   - Standard 24L:      val=2.5868 | LAMBADA=30.6 | WT2=42.7 | 8-task avg=52.39%
#   - onóna 24L:         val=2.5803 | LAMBADA=29.6 | WT2=42.2 | 8-task avg=53.27%
#   - Standard 28L:      beat onóna by -0.0071 nats in Sec. 4.3!
#
# Runs TWO 4x-H100 DDP jobs in parallel (or set MODE=8gpu_champ for 8x H100 single job):
#   - GPUs 0-3: 330M Champion (Chorus-PLE 250M + Grad-Tied Sigsoftmax + Foldable Byte-CNN)
#   - GPUs 4-7: 330M Standard 28L (Iso-FLOP Strong Control that beat onóna!)
set -euo pipefail

PY="${PY:-python3}"
TORCHRUN="${TORCHRUN:-torchrun}"
TRAIN_DATA="${TRAIN_DATA:-data/climbmix/train.bin}"
VAL_DATA="${VAL_DATA:-data/climbmix/val.bin}"
OUT="${OUT:-runs/scale_330m_40tpp}"
TOTAL_STEPS="${TOTAL_STEPS:-50349}"
mkdir -p "${OUT}/logs" .tmp .inductor_cache .triton_cache

export TMPDIR="$(pwd)/.tmp"
export TORCHINDUCTOR_CACHE_DIR="$(pwd)/.inductor_cache"
export TRITON_CACHE_DIR="$(pwd)/.triton_cache"

# Global batch = 4 GPUs * micro_batch 8 * grad_accum 8 * seq_len 1024 = 262,144 tokens/step
COMMON=(
  --train_data "${TRAIN_DATA}" --val_data "${VAL_DATA}" --data_dtype uint16
  --vocab_size 50304 --d_model 1024 --n_heads 16 --n_kv_heads 8 --seq_len 1024
  --micro_batch 8 --grad_accum 8 --total_steps "${TOTAL_STEPS}" --warmup_steps 1000
  --lr 1e-3 --weight_decay 0.1 --bf16 --compile --ce_chunk_size 2048
  --log_every 200 --eval_every 2000 --val_max_batches 32 --diag_every 10000
  --save_ckpt_every 10000 --out_dir "${OUT}"
)

# GPUs 0-3: 330M Dense Champion (Chorus-PLE 250M + Grad-Tied Sigsoftmax + Foldable Byte-CNN)
CUDA_VISIBLE_DEVICES=0,1,2,3 nohup "${TORCHRUN}" --standalone --nproc_per_node=4 --master_port=29601 \
  train_pretrain.py "${COMMON[@]}" \
  --n_layers 24 --head_type champion_grad_byte_sigsm \
  --grad_tie_lambda 0.25 --grad_tie_rank 256 --vocab_bytes_path assets/gpt2_vocab_bytes.pt \
  --mem_type chorus_ple --mem_target_params 250000000 --mem_lr_mult 3.0 \
  --run_name "champ_330m_24L_40tpp" \
  > "${OUT}/logs/champ_330m_24L_40tpp.log" 2>&1 &

# GPUs 4-7: 330M Dense Standard 28L (Iso-FLOP Strong Control — beat onóna in paper Sec 4.3!)
CUDA_VISIBLE_DEVICES=4,5,6,7 nohup "${TORCHRUN}" --standalone --nproc_per_node=4 --master_port=29602 \
  train_pretrain.py "${COMMON[@]}" \
  --n_layers 28 --head_type standard \
  --run_name "std_330m_28L_isoflop_40tpp" \
  > "${OUT}/logs/std_330m_28L_isoflop_40tpp.log" 2>&1 &

echo "Launched 330M 40-TPP parallel 4+4 H100 DDP runs (Champion 24L vs Standard 28L Iso-FLOP)!"
