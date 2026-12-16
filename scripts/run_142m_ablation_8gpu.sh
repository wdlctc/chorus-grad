#!/usr/bin/env bash
# 142M Complete Component Ablation Suite (8 GPUs in parallel, 4000 steps = 1.05B tok, ~18 min total!)
# Isolates EVERY component of CHORUS-GRAD cleanly:
#   GPU 0: Foldable Byte-CNN only (full 4000 steps)
#   GPU 1: Grad-Tied Residual only (standard Softmax)
#   GPU 2: Generalized Sigsoftmax only (standard Tying)
#   GPU 3: Chorus-PLE 150M w/o CP-Bigram (unigram + hash only)
#   GPU 4: Chorus-PLE 150M w/ Scalar Gate (vs FactorEngram basis-level vector gate)
#   GPU 5: Full 4-Component CHORUS-GRAD 142M (Chorus-PLE 150M + Grad-Tied + Sigsoftmax + Byte-CNN)
#   GPU 6: 142M MoE Standard (8 experts top-2, aux=0.01) — quick MoE sanity
#   GPU 7: 142M MoE CHORUS-GRAD (8 experts top-2 + Chorus-PLE 150M + Champion Head)
set -euo pipefail

PY="${PY:-python3}"
TRAIN_DATA="data/climbmix/train.bin"
VAL_DATA="data/climbmix/val.bin"
OUT="runs/phase4_142m_ablation_1Btok"

mkdir -p "${OUT}/logs" .tmp .inductor_cache .triton_cache
export PATH="/usr/local/cuda/bin:${PATH}"
export TMPDIR="$(pwd)/.tmp"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

COMMON=(
  --train_data "${TRAIN_DATA}" --val_data "${VAL_DATA}" --data_dtype uint16
  --vocab_size 50304 --n_layers 16 --d_model 768 --n_heads 12 --n_kv_heads 6 --seq_len 1024
  --micro_batch 16 --grad_accum 16 --total_steps 4000 --warmup_steps 400
  --lr 1e-3 --weight_decay 0.1 --bf16 --compile --ce_chunk_size 2048
  --log_every 250 --eval_every 500 --val_max_batches 32 --diag_every 2000
  --out_dir "${OUT}"
)

launch() {
  local gpu="$1"
  local name="$2"
  shift 2
  CUDA_VISIBLE_DEVICES="${gpu}" \
    TORCHINDUCTOR_CACHE_DIR="$(pwd)/.inductor_cache/ab_gpu${gpu}" \
    TRITON_CACHE_DIR="$(pwd)/.triton_cache/ab_gpu${gpu}" \
    nohup "${PY}" -u train_pretrain.py "${COMMON[@]}" --run_name "${name}" "$@" \
    > "${OUT}/logs/${name}.log" 2>&1 < /dev/null &
  echo "  GPU ${gpu}: ${name} (PID=$!)"
}

echo "=== Launching 142M Component Ablation + 142M MoE Shootout (8x H100) ==="
launch 0 "ab0_byte_cnn_only" --head_type foldable_byte_tied --vocab_bytes_path assets/gpt2_vocab_bytes.pt
launch 1 "ab1_grad_tied_only" --head_type grad_tied_only --grad_tie_lambda 0.25 --grad_tie_rank 192
launch 2 "ab2_sigsoftmax_only" --head_type sigsoftmax_only
launch 3 "ab3_chorus150m_nocp" --head_type standard --mem_type chorus_ple_nocp --mem_target_params 150000000 --mem_lr_mult 3.0
launch 4 "ab4_chorus150m_scalar" --head_type standard --mem_type chorus_ple_scalar --mem_target_params 150000000 --mem_lr_mult 3.0
launch 5 "ab5_full_chorus_grad_142m" --head_type champion_grad_byte_sigsm --grad_tie_lambda 0.25 --grad_tie_rank 192 --vocab_bytes_path assets/gpt2_vocab_bytes.pt --mem_type chorus_ple --mem_target_params 150000000 --mem_lr_mult 3.0
launch 6 "ab6_moe_142m_std" --head_type standard --moe_num_experts 8 --moe_top_k 2 --moe_aux_loss_weight 0.01
launch 7 "ab7_moe_142m_chorus_grad" --head_type champion_grad_byte_sigsm --grad_tie_lambda 0.25 --grad_tie_rank 192 --vocab_bytes_path assets/gpt2_vocab_bytes.pt --mem_type chorus_ple --mem_target_params 150000000 --mem_lr_mult 3.0 --moe_num_experts 8 --moe_top_k 2 --moe_aux_loss_weight 0.01

echo "All 8 ablation jobs launched in ${OUT}!"
