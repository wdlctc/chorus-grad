#!/usr/bin/env bash
# 1B MoE Head-to-Head on 8x H100 (4+4 DDP with ZeRO-1 + grad_ckpt, directly attacking onóna's ONLY failure mode!)
#   GPUs 0-3: champ_1b_moe (20L / d=2048 / 8 experts of width d_ff/2=2752, top-2, aux=0.01 + Chorus-PLE 400M + Champion Head)
#   GPUs 4-7: std_1b_moe   (20L / d=2048 / 8 experts of width d_ff/2=2752, top-2, aux=0.01 + Standard Head)
# Default budget: 19,700 steps * 524,288 tok/step = 10.33B tok (10 TPP active) — override TOTAL_STEPS=39400 for 20 TPP!
set -euo pipefail

TORCHRUN="${TORCHRUN:-torchrun}"
TRAIN_DATA="${TRAIN_DATA:-data/climbmix/train.bin}"
VAL_DATA="${VAL_DATA:-data/climbmix/val.bin}"
OUT="${OUT:-runs/scale_1b_moe_h2h}"
MICRO_BATCH="${MICRO_BATCH:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-32}"
TOTAL_STEPS="${TOTAL_STEPS:-19700}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"

mkdir -p "${OUT}/logs" .tmp .inductor_cache .triton_cache

export PATH="/usr/local/cuda/bin:${PATH}"
export TMPDIR="$(pwd)/.tmp"
export TORCHINDUCTOR_CACHE_DIR="$(pwd)/.inductor_cache"
export TRITON_CACHE_DIR="$(pwd)/.triton_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

COMMON=(
  --train_data "${TRAIN_DATA}" --val_data "${VAL_DATA}" --data_dtype uint16
  --vocab_size 50304 --n_layers 20 --d_model 2048 --d_ff 5504 --n_heads 16 --n_kv_heads 8 --seq_len 1024
  --moe_num_experts 8 --moe_top_k 2 --moe_aux_loss_weight 0.01
  --micro_batch "${MICRO_BATCH}" --grad_accum "${GRAD_ACCUM}" --total_steps "${TOTAL_STEPS}" --warmup_steps "${WARMUP_STEPS}"
  --lr 6e-4 --weight_decay 0.1 --bf16 --grad_ckpt --fsdp --ce_chunk_size 2048
  --log_every 100 --eval_every 1000 --val_max_batches 32 --diag_every 5000
  --save_ckpt_every 10000 --out_dir "${OUT}"
)

echo "=== Launching 1B MoE Head-to-Head (4+4 H100 DDP + ZeRO-1, ${TOTAL_STEPS} steps) ==="
CUDA_VISIBLE_DEVICES=0,1,2,3 nohup "${TORCHRUN}" --standalone --nproc_per_node=4 --master_port=29621 \
  train_pretrain.py "${COMMON[@]}" \
  --head_type champion_grad_byte_sigsm \
  --grad_tie_lambda 0.25 --grad_tie_rank 256 --vocab_bytes_path assets/gpt2_vocab_bytes.pt \
  --mem_type chorus_ple --mem_target_params 400000000 --mem_lr_mult 3.0 \
  --run_name "champ_1b_moe" \
  > "${OUT}/logs/champ_1b_moe.log" 2>&1 < /dev/null &
PID1=$!

CUDA_VISIBLE_DEVICES=4,5,6,7 nohup "${TORCHRUN}" --standalone --nproc_per_node=4 --master_port=29622 \
  train_pretrain.py "${COMMON[@]}" \
  --head_type standard \
  --run_name "std_1b_moe" \
  > "${OUT}/logs/std_1b_moe.log" 2>&1 < /dev/null &
PID2=$!

echo "Launched 1B MoE DDP masters: champ PID=${PID1}, std PID=${PID2}"
