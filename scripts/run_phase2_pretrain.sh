#!/usr/bin/env bash
# Phase 2: 330M Dense Iso-FLOP Pretraining on 8x H100/H800 or B200 (Qwen3 V=151,936)
# Usage:
#   TRAIN_DATA="/data/fineweb_edu/train_*.bin" VAL_DATA="/data/fineweb_edu/val_*.bin" \
#     bash scripts/run_phase2_pretrain.sh
set -euo pipefail

NPROC="${NPROC:-8}"
TRAIN_DATA="${TRAIN_DATA:-}"
VAL_DATA="${VAL_DATA:-}"
OUT_DIR="${OUT_DIR:-runs/phase2_330m_V152k}"

# Global batch = 8 GPUs * micro_batch 8 * grad_accum 4 * seq_len 1024 = 262,144 tokens/step
# 76,294 steps ~= 20B tokens (~60 TPP for 330M Dense)
COMMON_ARGS=(
  --vocab_size 151936
  --d_model 1024 --n_heads 16 --n_kv_heads 8 --seq_len 1024
  --micro_batch 8 --grad_accum 4 --total_steps 76294 --warmup_steps 1000
  --lr 1e-3 --weight_decay 0.1 --bf16 --compile --ce_chunk_size 2048
  --out_dir "${OUT_DIR}"
)

if [[ -n "${TRAIN_DATA}" ]]; then
  COMMON_ARGS+=(--train_data "${TRAIN_DATA}" --val_data "${VAL_DATA}")
fi

# Arm 1: Standard 24L Baseline
torchrun --nproc_per_node="${NPROC}" train_pretrain.py \
  "${COMMON_ARGS[@]}" --n_layers 24 --head_type standard --run_name "std_24L"

# Arm 2: Standard 28L (Iso-FLOP Strong Control — beat onóna in Sec. 4.3!)
torchrun --nproc_per_node="${NPROC}" train_pretrain.py \
  "${COMMON_ARGS[@]}" --n_layers 28 --head_type standard --run_name "std_28L_isoflop"

# Arm 3: onóna Baseline (arXiv:2611.10556v2)
torchrun --nproc_per_node="${NPROC}" train_pretrain.py \
  "${COMMON_ARGS[@]}" --n_layers 24 --head_type onona --run_name "onona_24L"

# Arm 4: [5B-Aux] PWR-Aux (Zero Inference Overhead)
torchrun --nproc_per_node="${NPROC}" train_pretrain.py \
  "${COMMON_ARGS[@]}" --n_layers 24 --head_type pwr_aux --wide_source ffn \
  --pwr_k 4 --pwr_m 1024 --pwr_aux_weight 0.25 --ortho_codebook_weight 0.01 \
  --run_name "pwr_aux_24L"

# Arm 5: [5B-Anneal] PWR-Anneal + Cooldown KD (Zero Inference Overhead)
torchrun --nproc_per_node="${NPROC}" train_pretrain.py \
  "${COMMON_ARGS[@]}" --n_layers 24 --head_type pwr_anneal --wide_source ffn \
  --pwr_k 4 --pwr_m 1024 --pwr_residual_scale 0.10 --pwr_aux_weight 0.15 --pwr_kd_weight 0.10 \
  --run_name "pwr_anneal_24L"

# Arm 6: [5A-Aux] Wide-HSM with 10% Warmup Balanced Semantic Re-clustering (Zero Inference Overhead)
torchrun --nproc_per_node="${NPROC}" train_pretrain.py \
  "${COMMON_ARGS[@]}" --n_layers 24 --head_type wide_hsm_aux --wide_source ffn \
  --hsm_clusters 512 --hsm_aux_weight 0.25 --hsm_recluster_frac 0.10 \
  --run_name "wide_hsm_aux_24L"

# Arm 7: [5C-Aux] Wide-FFN Oracle Upper Bound (Zero Inference Overhead)
torchrun --nproc_per_node="${NPROC}" train_pretrain.py \
  "${COMMON_ARGS[@]}" --n_layers 24 --head_type wide_ffn_oracle --wide_source ffn \
  --oracle_aux_weight 0.25 --run_name "wide_ffn_oracle_24L"
