#!/usr/bin/env bash
# 1B Dense 40-TPP Full Training + 8-Task Eval on 8x H100/B200 (Matches arXiv:2611.10556v2 Table 7)
# Config: 20L / d=2048 / 16Q-8KV / d_ff=5504 / V=50304 / 78,800 steps * 524,288 tok = 41.3B tokens
set -euo pipefail

TORCHRUN="${TORCHRUN:-torchrun}"
PY="${PY:-python3}"
TRAIN_DATA="${TRAIN_DATA:-data/climbmix/train.bin}"
VAL_DATA="${VAL_DATA:-data/climbmix/val.bin}"
OUT="${OUT:-runs/scale_1b_dense_40tpp}"
NPROC="${NPROC:-8}"
mkdir -p "${OUT}/logs" .tmp .inductor_cache .triton_cache

export TMPDIR="$(pwd)/.tmp"
export TORCHINDUCTOR_CACHE_DIR="$(pwd)/.inductor_cache"
export TRITON_CACHE_DIR="$(pwd)/.triton_cache"

# Global batch = 8 GPUs * micro_batch 8 * grad_accum 8 * seq_len 1024 = 524,288 tokens/step
COMMON=(
  --train_data "${TRAIN_DATA}" --val_data "${VAL_DATA}" --data_dtype uint16
  --vocab_size 50304 --n_layers 20 --d_model 2048 --d_ff 5504 --n_heads 16 --n_kv_heads 8 --seq_len 1024
  --micro_batch 8 --grad_accum 8 --total_steps 78800 --warmup_steps 2000
  --lr 6e-4 --weight_decay 0.1 --bf16 --compile --ce_chunk_size 2048
  --log_every 200 --eval_every 2000 --val_max_batches 32 --diag_every 20000
  --save_ckpt_every 20000 --out_dir "${OUT}"
)

# 1. 1B Dense Champion (Chorus-PLE 400M + Grad-Tied Sigsoftmax + Foldable Byte-CNN)
"${TORCHRUN}" --standalone --nproc_per_node="${NPROC}" train_pretrain.py "${COMMON[@]}" \
  --head_type champion_grad_byte_sigsm \
  --grad_tie_lambda 0.25 --grad_tie_rank 256 --vocab_bytes_path assets/gpt2_vocab_bytes.pt \
  --mem_type chorus_ple --mem_target_params 400000000 --mem_lr_mult 3.0 \
  --run_name "champ_1b_dense_40tpp"

# Auto-run exact 8-task + PPL evaluation
CUDA_VISIBLE_DEVICES=0 "${PY}" eval_paper_suite.py \
  --ckpt "${OUT}/champ_1b_dense_40tpp/final_ckpt.pt"
