#!/usr/bin/env bash
# Phase 1: Micro-Ablations on Wide Stream Source, Codebook Construction & Orthogonalization
# Target: V=65536 SpamLang + V=151936 real-data short runs to lock best hyperparams for Phase 2.
set -euo pipefail

OUT_DIR="${OUT_DIR:-runs/phase1_ablations}"

# 1. Wide stream source ablation (ffn vs multitap vs ffn+multitap)
for SRC in ffn multitap "ffn+multitap"; do
  python3 train_spamlang.py \
    --vocab_size 65536 --head_type pwr_aux --wide_source "${SRC}" \
    --pwr_k 4 --pwr_m 1024 --bf16 --compile --out_dir "${OUT_DIR}/wide_source"
done

# 2. Orthogonalization & Codebook Mode ablation
for MODE in orthogonal_hash radix_plus_hash; do
  for ORTH in 0.0 0.01; do
    python3 train_spamlang.py \
      --vocab_size 65536 --head_type pwr_aux --wide_source ffn \
      --pwr_codebook_mode "${MODE}" --ortho_codebook_weight "${ORTH}" \
      --bf16 --compile --out_dir "${OUT_DIR}/codebook_${MODE}_orth${ORTH}"
  done
done

# 3. Isolate onona's init-std confound (0.02 vs 0.02/sqrt(2)=0.014142)
python3 train_spamlang.py \
  --vocab_size 65536 --head_type standard --embed_init_std 0.014142 \
  --bf16 --compile --out_dir "${OUT_DIR}/std_init_control"
