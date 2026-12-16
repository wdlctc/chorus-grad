#!/usr/bin/env bash
# Real-Data ClimbMix 7B Shootout (142M Dense, exact onóna Appendix C Table 7 geometry)
# Runs ALL 8 arms simultaneously on 8x H100 80GB (1 GPU per arm, 262,144 tok/step, 8000 steps = 2.1B tokens)
# Every Proposal 5 arm is evaluated strictly on its ZERO-INFERENCE-OVERHEAD served head!
set -euo pipefail

PY="${PY:-python3}"
TRAIN_DATA="${TRAIN_DATA:-data/climbmix/train.bin}"
VAL_DATA="${VAL_DATA:-data/climbmix/val.bin}"
OUT="${OUT:-runs/phase2_climbmix_142m_1Btok}"
mkdir -p "${OUT}/logs" .tmp .inductor_cache .triton_cache

export TMPDIR="$(pwd)/.tmp"
export TORCHINDUCTOR_CACHE_DIR="$(pwd)/.inductor_cache"
export TRITON_CACHE_DIR="$(pwd)/.triton_cache"

COMMON=(
  --train_data "${TRAIN_DATA}" --val_data "${VAL_DATA}" --data_dtype uint16
  --vocab_size 50304 --d_model 768 --n_heads 12 --n_kv_heads 6 --seq_len 1024
  --micro_batch 16 --grad_accum 16 --total_steps 4000 --warmup_steps 400
  --lr 1e-3 --weight_decay 0.1 --bf16 --compile --ce_chunk_size 2048
  --log_every 100 --eval_every 500 --diag_every 2000 --out_dir "${OUT}"
)

CUDA_VISIBLE_DEVICES=0 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --n_layers 16 --head_type standard --run_name "gpu0_std_16L" \
  > "${OUT}/logs/gpu0_std_16L.log" 2>&1 &

CUDA_VISIBLE_DEVICES=1 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --n_layers 18 --head_type standard --run_name "gpu1_std_18L_isoflop" \
  > "${OUT}/logs/gpu1_std_18L_isoflop.log" 2>&1 &

CUDA_VISIBLE_DEVICES=2 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --n_layers 16 --head_type onona --run_name "gpu2_onona_16L" \
  > "${OUT}/logs/gpu2_onona_16L.log" 2>&1 &

CUDA_VISIBLE_DEVICES=3 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --n_layers 16 --head_type wide_ffn_oracle --wide_source ffn \
  --oracle_aux_weight 0.25 --wide_kd_weight 0.0 --run_name "gpu3_5C_oracle" \
  > "${OUT}/logs/gpu3_5C_oracle.log" 2>&1 &

CUDA_VISIBLE_DEVICES=4 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --n_layers 16 --head_type wide_ffn_oracle --wide_source ffn \
  --oracle_aux_weight 0.25 --wide_kd_weight 0.20 --run_name "gpu4_5C_oracle_kd" \
  > "${OUT}/logs/gpu4_5C_oracle_kd.log" 2>&1 &

CUDA_VISIBLE_DEVICES=5 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --n_layers 16 --head_type wide_sampled_aux --wide_source ffn \
  --sampled_aux_weight 0.25 --sampled_neg_k 2048 --wide_kd_weight 0.20 \
  --run_name "gpu5_5D_sampled_kd" \
  > "${OUT}/logs/gpu5_5D_sampled_kd.log" 2>&1 &

CUDA_VISIBLE_DEVICES=6 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --n_layers 16 --head_type pwr_anneal --wide_source ffn \
  --pwr_k 4 --pwr_m 1024 --pwr_codebook_mode radix_plus_hash \
  --pwr_residual_scale 0.10 --pwr_aux_weight 0.15 --pwr_kd_weight 0.10 \
  --run_name "gpu6_5B_pwr_anneal" \
  > "${OUT}/logs/gpu6_5B_pwr_anneal.log" 2>&1 &

CUDA_VISIBLE_DEVICES=7 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --n_layers 16 --head_type wide_hsm_aux --wide_source ffn \
  --hsm_clusters 512 --hsm_aux_weight 0.25 --hsm_recluster_frac 0.10 \
  --run_name "gpu7_5A_wide_hsm" \
  > "${OUT}/logs/gpu7_5A_wide_hsm.log" 2>&1 &

echo "Launched all 8 ClimbMix 142M arms on 8x H100! Waiting..."
wait
echo "=== ALL 8 CLIMBMIX ARMS FINISHED ==="
