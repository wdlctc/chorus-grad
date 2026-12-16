#!/usr/bin/env bash
# ClimbMix 142M v2 Shootout (All v2 challengers = STRICT ZERO INFERENCE OVERHEAD!)
# Directly comparable to completed v1 baselines (same seed=0, same data order, 4000 steps = 1.05B tok):
#   - Standard 16L (completed): val_loss = 3.0311
#   - Standard 18L (completed): val_loss = 3.0249
# GPU 0 runs full 4000-step onóna (2x inference head ceiling) right beside 7 zero-overhead v2 arms!
set -euo pipefail

PY="${PY:-python3}"
TRAIN_DATA="${TRAIN_DATA:-data/climbmix/train.bin}"
VAL_DATA="${VAL_DATA:-data/climbmix/val.bin}"
OUT="${OUT:-runs/phase2_climbmix_142m_v2_1Btok}"
mkdir -p "${OUT}/logs" .tmp .inductor_cache .triton_cache

export TMPDIR="$(pwd)/.tmp"
export TORCHINDUCTOR_CACHE_DIR="$(pwd)/.inductor_cache"
export TRITON_CACHE_DIR="$(pwd)/.triton_cache"

COMMON=(
  --train_data "${TRAIN_DATA}" --val_data "${VAL_DATA}" --data_dtype uint16
  --vocab_size 50304 --n_layers 16 --d_model 768 --n_heads 12 --n_kv_heads 6 --seq_len 1024
  --micro_batch 16 --grad_accum 16 --total_steps 4000 --warmup_steps 400
  --lr 1e-3 --weight_decay 0.1 --bf16 --compile --ce_chunk_size 2048
  --log_every 100 --eval_every 500 --diag_every 2000 --out_dir "${OUT}"
)

# GPU 0: Full 4000-step onóna ceiling (2x inference head)
CUDA_VISIBLE_DEVICES=0 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type onona --run_name "gpu0_onona_16L" \
  > "${OUT}/logs/gpu0_onona_16L.log" 2>&1 &

# GPU 1: [v2-D] Twin-Merge (Zero-Inference-Overhead onóna: beta 1->0 during cooldown!)
CUDA_VISIBLE_DEVICES=1 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type twin_merge --cooldown_start 0.80 --run_name "gpu1_twin_merge" \
  > "${OUT}/logs/gpu1_twin_merge.log" 2>&1 &

# GPU 2: [v2-A] Residual-Coupled Wide-FFN Anneal (z = W_base h + alpha(p) W_delta a_last)
CUDA_VISIBLE_DEVICES=2 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type resid_wide_anneal --wide_source ffn --resid_wide_scale 1.0 --wide_kd_weight 0.0 \
  --run_name "gpu2_resid_wide" \
  > "${OUT}/logs/gpu2_resid_wide.log" 2>&1 &

# GPU 3: [v2-A+KD] Residual-Coupled Wide-FFN Anneal + Cooldown Self-Distillation KL
CUDA_VISIBLE_DEVICES=3 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type resid_wide_anneal --wide_source ffn --resid_wide_scale 1.0 --wide_kd_weight 0.20 \
  --run_name "gpu3_resid_wide_kd" \
  > "${OUT}/logs/gpu3_resid_wide_kd.log" 2>&1 &

# GPU 4: [v2-A+MultiTap] Residual-Coupled Wide-FFN + 4-Layer Depth Taps + Cooldown KD
CUDA_VISIBLE_DEVICES=4 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type resid_wide_anneal --wide_source "ffn+multitap" --n_taps 4 \
  --resid_wide_scale 1.0 --wide_kd_weight 0.20 --run_name "gpu4_resid_wide_multitap_kd" \
  > "${OUT}/logs/gpu4_resid_wide_multitap_kd.log" 2>&1 &

# GPU 5: [v2-B] Post-Softmax Residual-Wide Mixture Annealed to 0 (Forward + Backward Bottleneck!)
CUDA_VISIBLE_DEVICES=5 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type resid_wide_post_softmax --wide_source ffn --post_softmax_mix 0.5 \
  --run_name "gpu5_resid_post_sm" \
  > "${OUT}/logs/gpu5_resid_post_sm.log" 2>&1 &

# GPU 6: [v2-C] Residual-Coupled Sampled Wide-FFN (15x-40x cheaper aux, scales to V=152k!)
CUDA_VISIBLE_DEVICES=6 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type resid_wide_sampled --wide_source ffn \
  --sampled_aux_weight 0.25 --sampled_neg_k 2048 --wide_kd_weight 0.15 \
  --run_name "gpu6_resid_sampled" \
  > "${OUT}/logs/gpu6_resid_sampled.log" 2>&1 &

# GPU 7: [v2-B + low-var init] Post-Softmax Residual-Wide + onóna init std (0.02/sqrt(2))
CUDA_VISIBLE_DEVICES=7 "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type resid_wide_post_softmax --wide_source ffn --post_softmax_mix 0.5 \
  --embed_init_std 0.014142 --run_name "gpu7_resid_post_sm_init014" \
  > "${OUT}/logs/gpu7_resid_post_sm_init014.log" 2>&1 &

echo "Launched all 8 v2 ClimbMix 142M arms on 8x H100! Waiting..."
wait
echo "=== ALL 8 V2 CLIMBMIX ARMS FINISHED ==="
