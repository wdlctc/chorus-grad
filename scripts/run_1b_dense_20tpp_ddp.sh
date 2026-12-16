#!/usr/bin/env bash
# 1B Dense 20-TPP Head-to-Head on 8x H100 (4+4 DDP in parallel, coexists safely with alpha-struggle)
#   GPUs 0-3: champ_1b_20L_20tpp (20L / d=2048 / d_ff=5504 / Chorus-PLE 500M + Grad-Tied Byte-CNN Sigsoftmax)
#   GPUs 4-7: std_1b_20L_20tpp   (20L / d=2048 / d_ff=5504 / Standard tied baseline, exact Paper Table 7 1B)
# Budget: 39,400 steps * (4 GPUs * micro_batch 8 * grad_accum 16 * seq 1024 = 524,288 tok/step) = 20.66B tok = 20.0 TPP
set -euo pipefail

TORCHRUN="${TORCHRUN:-torchrun}"
TRAIN_DATA="${TRAIN_DATA:-data/climbmix/train.bin}"
VAL_DATA="${VAL_DATA:-data/climbmix/val.bin}"
OUT="${OUT:-runs/scale_1b_dense_20tpp}"
MICRO_BATCH="${MICRO_BATCH:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
EXTRA_FLAGS="${EXTRA_FLAGS:---grad_ckpt}"

mkdir -p "${OUT}/logs" .tmp .inductor_cache .triton_cache

export PATH="/usr/local/cuda/bin:${PATH}"
export TMPDIR="$(pwd)/.tmp"
export TORCHINDUCTOR_CACHE_DIR="$(pwd)/.inductor_cache"
export TRITON_CACHE_DIR="$(pwd)/.triton_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

COMMON=(
  --train_data "${TRAIN_DATA}" --val_data "${VAL_DATA}" --data_dtype uint16
  --vocab_size 50304 --n_layers 20 --d_model 2048 --d_ff 5504 --n_heads 16 --n_kv_heads 8 --seq_len 1024
  --micro_batch "${MICRO_BATCH}" --grad_accum "${GRAD_ACCUM}" --total_steps 39400 --warmup_steps 1000
  --lr 6e-4 --weight_decay 0.1 --bf16 --compile --ce_chunk_size 2048 ${EXTRA_FLAGS}
  --log_every 100 --eval_every 1000 --val_max_batches 32 --diag_every 10000
  --save_ckpt_every 10000 --out_dir "${OUT}"
)

echo "=== Launching 1B Dense 20-TPP Head-to-Head (4+4 H100 DDP) ==="
echo "  GPUs 0-3: champ_1b_20L_20tpp (Chorus-PLE 500M + Champion Grad-Tied Byte-CNN Sigsoftmax)"
echo "  GPUs 4-7: std_1b_20L_20tpp   (Standard 20L 1B Dense Baseline)"

CUDA_VISIBLE_DEVICES=0,1,2,3 nohup "${TORCHRUN}" --standalone --nproc_per_node=4 --master_port=29611 \
  train_pretrain.py "${COMMON[@]}" \
  --head_type champion_grad_byte_sigsm \
  --grad_tie_lambda 0.25 --grad_tie_rank 256 --vocab_bytes_path assets/gpt2_vocab_bytes.pt \
  --mem_type chorus_ple --mem_target_params 500000000 --mem_lr_mult 3.0 \
  --run_name "champ_1b_20L_20tpp" \
  > "${OUT}/logs/champ_1b_20L_20tpp.log" 2>&1 < /dev/null &
PID1=$!

CUDA_VISIBLE_DEVICES=4,5,6,7 nohup "${TORCHRUN}" --standalone --nproc_per_node=4 --master_port=29612 \
  train_pretrain.py "${COMMON[@]}" \
  --head_type standard \
  --run_name "std_1b_20L_20tpp" \
  > "${OUT}/logs/std_1b_20L_20tpp.log" 2>&1 < /dev/null &
PID2=$!

echo "Launched DDP masters: champ PID=${PID1}, std PID=${PID2}"
echo "Logs: ${OUT}/logs/champ_1b_20L_20tpp.log & ${OUT}/logs/std_1b_20L_20tpp.log"
