#!/usr/bin/env bash
# Phase 0: SpamLang Gradient Bottleneck Litmus Test (Godey & Artzi Sec. 3.2)
# Runs ALL 6 heads (standard, onona, pwr_aux, pwr_anneal, wide_hsm_aux, wide_ffn_oracle)
# across V in {32768, 65536, 131072} on 1x H100/B200 (or parallelize across GPUs).
# Each run is 41M tokens (~5-10 min on H100 / ~3-5 min on B200).
set -euo pipefail

OUT_DIR="${OUT_DIR:-runs/phase0_spamlang}"
VOCABS=(32768 65536 131072)
HEADS=(standard onona pwr_aux pwr_anneal wide_hsm_aux wide_ffn_oracle)

for V in "${VOCABS[@]}"; do
  for H in "${HEADS[@]}"; do
    echo "============================================================"
    echo "[Phase 0] V=${V} | head=${H}"
    echo "============================================================"
    python3 train_spamlang.py \
      --vocab_size "${V}" \
      --head_type "${H}" \
      --wide_source ffn \
      --pwr_k 4 --pwr_m 1024 \
      --hsm_clusters 512 \
      --batch_size 64 --seq_len 128 --total_steps 5000 \
      --lr 5e-4 --bf16 --compile \
      --ce_chunk_size 1024 \
      --out_dir "${OUT_DIR}"
  done
done
