#!/usr/bin/env bash
# ClimbMix 142M Embedding Expansion Shootout (Proposals 2, 3, 4 & clean 5D on 8x H100 80GB)
# Directly comparable to locked-in ClimbMix 142M baselines (same seed=0, 4000 steps = 1.05B tok):
#   - Standard 16L (done):  val_loss = 3.0311
#   - Standard 18L (done):  val_loss = 3.0249
#   - onóna 16L (done):     val_loss = 3.0115 (2x LM Head, +38.63M params)
set -euo pipefail

PY="${PY:-python3}"
TRAIN_DATA="${TRAIN_DATA:-data/climbmix/train.bin}"
VAL_DATA="${VAL_DATA:-data/climbmix/val.bin}"
OUT="${OUT:-runs/phase3_emb_scaling_142m_1Btok}"
mkdir -p "${OUT}/logs" .tmp .inductor_cache .triton_cache

export TMPDIR="$(pwd)/.tmp"
export TORCHINDUCTOR_CACHE_DIR="$(pwd)/.inductor_cache"
export TRITON_CACHE_DIR="$(pwd)/.triton_cache"

COMMON=(
  --train_data "${TRAIN_DATA}" --val_data "${VAL_DATA}" --data_dtype uint16
  --vocab_size 50304 --n_layers 16 --d_model 768 --n_heads 12 --n_kv_heads 6 --seq_len 1024
  --micro_batch 16 --grad_accum 16 --total_steps 4000 --warmup_steps 400
  --lr 1e-3 --weight_decay 0.1 --bf16 --compile --ce_chunk_size 2048
  --log_every 100 --eval_every 500 --diag_every 4000 --out_dir "${OUT}"
)

# GPU 0: [Proposal 4] Foldable Byte-CNN Tied Embedding (STRICT 0 inference overhead!)
CUDA_VISIBLE_DEVICES=0 nohup "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type foldable_byte_tied --vocab_bytes_path assets/gpt2_vocab_bytes.pt \
  --run_name "gpu0_byte_tied_0infer" \
  > "${OUT}/logs/gpu0_byte_tied_0infer.log" 2>&1 &

# GPU 1: [Proposal 2] Grad-Tied Residual Embedding + Generalized Sigsoftmax (0 extra infer FLOPs!)
CUDA_VISIBLE_DEVICES=1 nohup "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type grad_tied_sigsoftmax --grad_tie_lambda 0.25 --grad_tie_rank 192 \
  --run_name "gpu1_grad_tied_sigsm" \
  > "${OUT}/logs/gpu1_grad_tied_sigsm.log" 2>&1 &

# GPU 2: [Proposal 5D Clean] Detached-Anchor ResidWideSampled WITHOUT biased KD (STRICT 0 infer!)
CUDA_VISIBLE_DEVICES=2 nohup "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type resid_wide_sampled --wide_source ffn \
  --sampled_aux_weight 0.25 --sampled_neg_k 2048 --wide_kd_weight 0.0 \
  --run_name "gpu2_resid_sampled_clean" \
  > "${OUT}/logs/gpu2_resid_sampled_clean.log" 2>&1 &

# GPU 3: [Proposal 3 - Gemma 4 PLE] Per-Layer 1-gram Embeddings (38.6M sparse = Iso-Param onóna!)
CUDA_VISIBLE_DEVICES=3 nohup "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type standard --mem_type ple_gemma4 --mem_target_params 38630000 --mem_lr_mult 3.0 \
  --run_name "gpu3_ple_gemma4_38m" \
  > "${OUT}/logs/gpu3_ple_gemma4_38m.log" 2>&1 &

# GPU 4: [Proposal 3 - DeepSeek Engram] Multi-Head Hashed 2/3-gram Memory (38.6M = Iso-Param onóna!)
CUDA_VISIBLE_DEVICES=4 nohup "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type standard --mem_type engram_deepseek --mem_target_params 38630000 --mem_lr_mult 3.0 \
  --run_name "gpu4_engram_38m" \
  > "${OUT}/logs/gpu4_engram_38m.log" 2>&1 &

# GPU 5: [Proposal 3 - Chorus-PLE 38M] Unified Shared Multi-Granularity + CP Latents + Basis Gate (Iso-Param onóna!)
CUDA_VISIBLE_DEVICES=5 nohup "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type standard --mem_type chorus_ple --mem_target_params 38630000 --mem_lr_mult 3.0 \
  --run_name "gpu5_chorus_ple_38m" \
  > "${OUT}/logs/gpu5_chorus_ple_38m.log" 2>&1 &

# GPU 6: [Proposal 3 - Chorus-PLE 150M] 4x Sparse Conditional Memory Scaling (SAME active FLOPs!)
CUDA_VISIBLE_DEVICES=6 nohup "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type standard --mem_type chorus_ple --mem_target_params 150000000 --mem_lr_mult 3.0 \
  --run_name "gpu6_chorus_ple_150m" \
  > "${OUT}/logs/gpu6_chorus_ple_150m.log" 2>&1 &

# GPU 7: [Combo] Chorus-PLE 150M + Foldable Byte-CNN Tied Embedding (Proposals 3 + 4!)
CUDA_VISIBLE_DEVICES=7 nohup "${PY}" train_pretrain.py "${COMMON[@]}" \
  --head_type foldable_byte_tied --vocab_bytes_path assets/gpt2_vocab_bytes.pt \
  --mem_type chorus_ple --mem_target_params 150000000 --mem_lr_mult 3.0 \
  --run_name "gpu7_chorus150m_plus_byte" \
  > "${OUT}/logs/gpu7_chorus150m_plus_byte.log" 2>&1 &

echo "Launched all 8 Embedding Expansion arms (detached via nohup)!"
