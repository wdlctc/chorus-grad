"""Phase 0 & Phase 1 Runner: SpamLang Gradient Bottleneck Litmus Test + Eq.10 Diagnostics.

Directly reproduces Godey & Artzi (COLM 2026, arXiv:2603.10145, Sec. 3.2):
  - Default model: ~106M non-embedding params (n_layers=12, d_model=576, n_heads=9, n_kv_heads=3)
  - Token budget: 41M tokens across V in {16384, 32768, 65536, 131072}
  - Strictly evaluates the ZERO-INFERENCE-OVERHEAD served head (`forward_inference`)!

Quick local smoke test:
  python3 train_spamlang.py --vocab_size 2048 --n_layers 4 --d_model 128 --n_heads 4 \
      --n_kv_heads 2 --seq_len 32 --batch_size 16 --total_steps 50 --head_type pwr_aux

H100 / B200 full Phase 0 run (~10 min per arm):
  python3 train_spamlang.py --vocab_size 65536 --head_type pwr_aux --bf16 --compile
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict

import torch
import torch.nn.functional as F

from src.data import SpamLangBatchGenerator
from src.diagnostics import compute_nullspace_metrics, measure_wide_gradient_flow
from src.heads import build_head
from src.model import ModelConfig, WideGradLM


def get_wsd_lr(step: int, total_steps: int, peak_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    decay_start = int(0.8 * total_steps)
    if step < decay_start:
        return peak_lr
    frac = float(step - decay_start) / float(max(1, total_steps - decay_start))
    return peak_lr * (1.0 - frac * (1.0 - min_lr_ratio))


@torch.no_grad()
def evaluate_spamlang_served(
    model: WideGradLM,
    val_gen: SpamLangBatchGenerator,
    batch_size: int,
    num_batches: int = 8,
    use_bf16: bool = False,
) -> Dict[str, float]:
    """Evaluate ONLY the 0-overhead inference head (exact serving parity)."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    device_type = next(model.parameters()).device.type

    for _ in range(num_batches):
        x, y = val_gen.next_batch(batch_size)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model.forward_inference(x)  # STRICT 0-overhead path!
        # Compute loss & top-1 copy accuracy in fp32
        logits_f = logits.float()
        loss = F.cross_entropy(logits_f.reshape(-1, logits_f.shape[-1]), y.reshape(-1))
        preds = logits_f.argmax(dim=-1)
        total_loss += float(loss.item())
        total_correct += int((preds == y).sum().item())
        total_tokens += int(y.numel())

    model.train()
    return {
        "val_loss_served": total_loss / float(num_batches),
        "val_copy_acc_served": float(total_correct) / float(max(1, total_tokens)),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 0: SpamLang Gradient Bottleneck Benchmark")
    # Model geometry (defaults match Godey & Artzi Sec. 3.2: ~106M non-emb, D=576)
    p.add_argument("--vocab_size", type=int, default=65536)
    p.add_argument("--n_layers", type=int, default=12)
    p.add_argument("--d_model", type=int, default=576)
    p.add_argument("--n_heads", type=int, default=9)
    p.add_argument("--n_kv_heads", type=int, default=3)
    p.add_argument("--d_ff", type=int, default=None)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--tie_embeddings", action="store_true", default=True)
    p.add_argument("--no_tie_embeddings", dest="tie_embeddings", action="store_false")
    p.add_argument("--embed_init_std", type=float, default=0.02)

    # Head & Proposal 5 options
    p.add_argument(
        "--head_type",
        type=str,
        default="pwr_aux",
        choices=["standard", "onona", "pwr_aux", "pwr_anneal", "wide_hsm_aux", "wide_ffn_oracle", "wide_sampled_aux"],
    )
    p.add_argument("--wide_source", type=str, default="ffn", choices=["ffn", "multitap", "ffn+multitap"])
    p.add_argument("--n_taps", type=int, default=4)
    p.add_argument("--pwr_k", type=int, default=4)
    p.add_argument("--pwr_m", type=int, default=1024)
    p.add_argument(
        "--pwr_codebook_mode",
        type=str,
        default="orthogonal_hash",
        choices=["orthogonal_hash", "radix_plus_hash", "semantic_plus_hash"],
    )
    p.add_argument("--pwr_aux_weight", type=float, default=0.5)
    p.add_argument("--pwr_residual_scale", type=float, default=0.15)
    p.add_argument("--pwr_kd_weight", type=float, default=0.1)
    p.add_argument("--ortho_codebook_weight", type=float, default=0.0)
    p.add_argument("--hsm_clusters", type=int, default=512)
    p.add_argument("--hsm_aux_weight", type=float, default=0.5)
    p.add_argument("--oracle_aux_weight", type=float, default=0.5)
    p.add_argument("--sampled_aux_weight", type=float, default=0.5)
    p.add_argument("--sampled_neg_k", type=int, default=1024)
    p.add_argument("--wide_kd_weight", type=float, default=0.0)
    p.add_argument("--ce_chunk_size", type=int, default=1024)

    # Training recipe (default: 41M tokens = 5000 steps * 64 * 128)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--total_steps", type=int, default=5000)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", type=str, default="auto")

    # Logging & Diagnostics
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--diag_every", type=int, default=1000)
    p.add_argument("--out_dir", type=str, default="runs/phase0_spamlang")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    use_bf16 = args.bf16 and (device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = ModelConfig(
        vocab_size=args.vocab_size,
        n_layers=args.n_layers,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        max_seq_len=args.seq_len,
        tie_embeddings=args.tie_embeddings,
        head_type=args.head_type,
        wide_source=args.wide_source,
        n_taps=args.n_taps,
        pwr_k=args.pwr_k,
        pwr_m=args.pwr_m,
        pwr_codebook_mode=args.pwr_codebook_mode,
        pwr_aux_weight=args.pwr_aux_weight,
        pwr_residual_scale=args.pwr_residual_scale,
        pwr_kd_weight=args.pwr_kd_weight,
        ortho_codebook_weight=args.ortho_codebook_weight,
        hsm_clusters=args.hsm_clusters,
        hsm_aux_weight=args.hsm_aux_weight,
        oracle_aux_weight=args.oracle_aux_weight,
        sampled_aux_weight=args.sampled_aux_weight,
        sampled_neg_k=args.sampled_neg_k,
        wide_kd_weight=args.wide_kd_weight,
        ce_chunk_size=args.ce_chunk_size,
        embed_init_std=args.embed_init_std,
    )

    head = build_head(cfg)
    raw_model = WideGradLM(cfg, head).to(device)
    param_info = raw_model.count_parameters()
    print(
        f"[Phase0 SpamLang] head={cfg.head_type} V={cfg.vocab_size} D={cfg.d_model} "
        f"wide={cfg.wide_source}({cfg.wide_dim}) device={device} bf16={use_bf16}"
    )
    print(
        f"  Params: train_total={param_info['total_train']/1e6:.2f}M | "
        f"served_inference={param_info['total_served_inference']/1e6:.2f}M | "
        f"train_only_extra={param_info['train_only_extra']/1e6:.2f}M"
    )

    model = torch.compile(raw_model) if (args.compile and device.type == "cuda") else raw_model

    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    train_gen = SpamLangBatchGenerator(cfg.vocab_size, cfg.max_seq_len, seed=args.seed, device=device)
    val_gen = SpamLangBatchGenerator(cfg.vocab_size, cfg.max_seq_len, seed=args.seed + 9999, device=device)

    run_name = (
        f"{cfg.head_type}_V{cfg.vocab_size}_{cfg.wide_source}"
        f"_orth{args.ortho_codebook_weight}_kd{args.wide_kd_weight}_lr{args.lr}_s{args.seed}"
    )
    run_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "metrics.jsonl")
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "param_info": param_info}, f, indent=2)

    t0 = time.time()
    tokens_per_step = args.batch_size * args.grad_accum * cfg.max_seq_len
    model.train()

    for step in range(1, args.total_steps + 1):
        progress = float(step) / float(args.total_steps)
        lr = get_wsd_lr(step - 1, args.total_steps, args.lr, args.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        acc_loss = 0.0
        acc_served = 0.0
        acc_aux = 0.0

        for _ in range(args.grad_accum):
            x, y = train_gen.next_batch(args.batch_size)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x, targets=y, progress=progress)
                loss = out["loss"] / float(args.grad_accum)
            loss.backward()
            acc_loss += float(out["loss"].item()) / float(args.grad_accum)
            acc_served += float(out["loss_served"].item()) / float(args.grad_accum)
            acc_aux += float(out["loss_aux"].item()) / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        optimizer.step()

        record: Dict[str, float] = {
            "step": step,
            "tokens_M": (step * tokens_per_step) / 1e6,
            "lr": lr,
            "train_loss": acc_loss,
            "train_loss_served": acc_served,
            "train_loss_aux": acc_aux,
        }

        if step == 1 or step % args.log_every == 0 or step == args.total_steps:
            elapsed = max(1e-6, time.time() - t0)
            ktok_s = (step * tokens_per_step) / elapsed / 1e3
            peak_gb = (
                torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
            )
            record["ktok_s"] = ktok_s
            record["peak_gb"] = peak_gb
            print(
                f"step {step:5d}/{args.total_steps} | tok={record['tokens_M']:5.1f}M | "
                f"served={acc_served:.4f} | aux={acc_aux:.4f} | {ktok_s:6.1f} ktok/s | {peak_gb:.2f} GB"
            )

        if step % args.eval_every == 0 or step == args.total_steps:
            val_metrics = evaluate_spamlang_served(
                raw_model, val_gen, batch_size=min(32, args.batch_size), use_bf16=use_bf16
            )
            record.update(val_metrics)
            print(
                f"  [EVAL 0-overhead served] val_loss={val_metrics['val_loss_served']:.4f} | "
                f"copy_acc={val_metrics['val_copy_acc_served']*100:.2f}%"
            )

        if step == 1 or step % args.diag_every == 0 or step == args.total_steps:
            dx, dy = val_gen.next_batch(min(8, args.batch_size))
            ns = compute_nullspace_metrics(raw_model, dx, dy, max_tokens=256)
            gf = measure_wide_gradient_flow(raw_model, dx, dy, progress=progress)
            record.update(ns)
            record.update(gf)
            print(
                f"  [DIAG Eq.10] base_lost={ns['base_grad_lost_ratio']*100:.2f}% | "
                f"joint_lost={ns['joint_grad_lost_ratio']*100:.2f}% | "
                f"cos_base={ns['base_grad_cos_sim']:.4f} -> cos_joint={ns['joint_grad_cos_sim']:.4f} | "
                f"grad_u_wide={gf['grad_norm_u_wide']:.4f}"
            )

        if step == 1 or step % args.log_every == 0 or step % args.eval_every == 0 or step == args.total_steps:
            with open(log_path, "a") as f:
                f.write(json.dumps(record) + "\n")

    print(f"Done! Logs saved to {log_path}")


if __name__ == "__main__":
    main()
