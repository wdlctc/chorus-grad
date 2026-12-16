"""Phase 2 & 3 Production DDP Pretraining Runner for H100/H800 & B200 Clusters.

Features:
  - Multi-GPU DDP via `torchrun --nproc_per_node=8 train_pretrain.py ...`
  - bf16 autocast, TF32, torch.compile, WSD schedule (matches onóna & Godey/Artzi)
  - Supports ALL 6 heads (standard, onona, pwr_aux, pwr_anneal, wide_hsm_aux, wide_ffn_oracle)
  - Automatic DDP-synchronized semantic re-clustering for Wide-HSM (5A) after warmup
  - Frequency-bucketed validation loss (Head/Mid/Tail) evaluated strictly on the 0-overhead served head
  - Periodic Godey & Artzi Eq. (10) gradient bottleneck audit
  - Exports a clean ZERO-INFERENCE-OVERHEAD served checkpoint (`served_model.pt`)!
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.data import MemmapTokenDataset, SyntheticZipfBatchGenerator
from src.diagnostics import compute_nullspace_metrics, measure_wide_gradient_flow
from src.heads import WideHSMAuxHead, build_head
from src.model import ModelConfig, WideGradLM


def init_distributed() -> tuple[int, int, int, bool]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank, True
    return 0, 1, 0, False


def get_wsd_lr(
    step: int, total_steps: int, peak_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1
) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    decay_start = int(0.8 * total_steps)
    if step < decay_start:
        return peak_lr
    frac = float(step - decay_start) / float(max(1, total_steps - decay_start))
    return peak_lr * (1.0 - frac * (1.0 - min_lr_ratio))


@torch.no_grad()
def evaluate_served_stratified(
    raw_model: WideGradLM,
    val_loader,
    device: torch.device,
    use_bf16: bool,
    max_batches: int = 32,
    head_cutoff: int = 8192,
    mid_cutoff: int = 50000,
) -> Dict[str, float]:
    """Evaluate strictly on the 0-overhead served head, stratified by BPE token frequency bucket."""
    raw_model.eval()
    sum_all, n_all = 0.0, 0
    sum_head, n_head = 0.0, 0
    sum_mid, n_mid = 0.0, 0
    sum_tail, n_tail = 0.0, 0

    for b_idx, (x, y) in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if isinstance(raw_model, WideGradLM):
                logits = raw_model.forward_inference(x)
            else:
                logits = raw_model(x, targets=None)["logits_served"]
        logits_f = logits.float().reshape(-1, logits.shape[-1])
        y_f = y.reshape(-1)
        tok_loss = F.cross_entropy(logits_f, y_f, reduction="none")

        sum_all += float(tok_loss.sum().item())
        n_all += int(y_f.numel())

        m_head = y_f < head_cutoff
        m_mid = (y_f >= head_cutoff) & (y_f < mid_cutoff)
        m_tail = y_f >= mid_cutoff
        if m_head.any():
            sum_head += float(tok_loss[m_head].sum().item())
            n_head += int(m_head.sum().item())
        if m_mid.any():
            sum_mid += float(tok_loss[m_mid].sum().item())
            n_mid += int(m_mid.sum().item())
        if m_tail.any():
            sum_tail += float(tok_loss[m_tail].sum().item())
            n_tail += int(m_tail.sum().item())

    if dist.is_initialized():
        stats = torch.tensor(
            [sum_all, n_all, sum_head, n_head, sum_mid, n_mid, sum_tail, n_tail],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        sum_all, n_all, sum_head, n_head, sum_mid, n_mid, sum_tail, n_tail = stats.tolist()

    raw_model.train()
    return {
        "val_loss_served": sum_all / max(1.0, n_all),
        "val_loss_head": sum_head / max(1.0, n_head),
        "val_loss_mid": sum_mid / max(1.0, n_mid),
        "val_loss_tail": sum_tail / max(1.0, n_tail),
    }


def export_zero_overhead_checkpoint(
    raw_model: WideGradLM, path: str, step: int = 0, full_sd: Optional[Dict[str, torch.Tensor]] = None
) -> None:
    """Export a clean inference checkpoint (folds Foldable Byte-CNN & strips training-only aux heads)."""
    keep_head_keys = {
        "head.weight", "head.A", "head.B", "head.w.weight",
        "head.U_in", "head.V_in", "head.sig_alpha", "head.sig_gamma",
    }
    src_sd = full_sd if full_sd is not None else {k: v.cpu() for k, v in raw_model.state_dict().items()}
    served_sd = {}
    for k, v in src_sd.items():
        if k.startswith("head.") and k not in keep_head_keys:
            continue
        served_sd[k] = v.cpu()
    # Fold byte-CNN morphological prior permanently into head.weight for 0 inference overhead!
    if raw_model.cfg.head_type in ("foldable_byte_tied", "champion_grad_byte_sigsm"):
        if full_sd is None:
            served_sd["head.weight"] = raw_model.head.export_served_weight().cpu()
        else:
            # Re-fold cleanly on CPU from gathered full_sd
            from src.heads import build_head as _bh
            tmp_head = _bh(raw_model.cfg)
            head_sd = {k[len("head."):]: v.cpu() for k, v in src_sd.items() if k.startswith("head.")}
            tmp_head.load_state_dict(head_sd, strict=True)
            served_sd["head.weight"] = tmp_head.export_served_weight().cpu()
    torch.save({"step": step, "config": vars(raw_model.cfg), "state_dict": served_sd}, path)


def save_full_checkpoint(
    raw_model: WideGradLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    path: str,
    full_sd: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    tmp = path + ".tmp"
    sd_cpu = full_sd if full_sd is not None else {k: v.cpu() for k, v in raw_model.state_dict().items()}
    torch.save(
        {
            "step": step,
            "config": vars(raw_model.cfg),
            "model": sd_cpu,
        },
        tmp,
    )
    os.replace(tmp, path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 2/3: Production DDP Pretraining for Proposal 5")
    # Data
    p.add_argument("--train_data", type=str, default="", help="Glob for training .bin memmap shards (empty = synthetic Zipf smoke mode)")
    p.add_argument("--val_data", type=str, default="", help="Glob for validation .bin memmap shards")
    p.add_argument("--data_dtype", type=str, default="uint32", choices=["uint16", "uint32"])

    # Architecture (default: 330M Dense, Qwen3 V=151,936)
    p.add_argument("--vocab_size", type=int, default=151936)
    p.add_argument("--n_layers", type=int, default=24)
    p.add_argument("--d_model", type=int, default=1024)
    p.add_argument("--n_heads", type=int, default=16)
    p.add_argument("--n_kv_heads", type=int, default=8)
    p.add_argument("--d_ff", type=int, default=None)
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--tie_embeddings", action="store_true", default=True)
    p.add_argument("--no_tie_embeddings", dest="tie_embeddings", action="store_false")
    p.add_argument("--embed_init_std", type=float, default=0.02)

    # Head & Proposal 5 options
    p.add_argument(
        "--head_type",
        type=str,
        default="pwr_aux",
        choices=[
            "standard", "onona", "pwr_aux", "pwr_anneal",
            "wide_hsm_aux", "wide_ffn_oracle", "wide_sampled_aux",
            "resid_wide_anneal", "resid_wide_post_softmax", "resid_wide_sampled", "twin_merge",
            "foldable_byte_tied", "grad_tied_only", "sigsoftmax_only",
            "grad_tied_sigsoftmax", "champion_grad_byte_sigsm",
        ],
    )
    p.add_argument("--wide_source", type=str, default="ffn", choices=["ffn", "multitap", "ffn+multitap"])
    p.add_argument("--n_taps", type=int, default=4)
    p.add_argument("--pwr_k", type=int, default=4)
    p.add_argument("--pwr_m", type=int, default=1024)
    p.add_argument("--pwr_codebook_mode", type=str, default="radix_plus_hash")
    p.add_argument("--pwr_aux_weight", type=float, default=0.25)
    p.add_argument("--pwr_residual_scale", type=float, default=0.10)
    p.add_argument("--pwr_kd_weight", type=float, default=0.10)
    p.add_argument("--ortho_codebook_weight", type=float, default=0.01)
    p.add_argument("--hsm_clusters", type=int, default=512)
    p.add_argument("--hsm_aux_weight", type=float, default=0.25)
    p.add_argument("--hsm_recluster_frac", type=float, default=0.10)
    p.add_argument("--oracle_aux_weight", type=float, default=0.25)
    p.add_argument("--sampled_aux_weight", type=float, default=0.25)
    p.add_argument("--sampled_neg_k", type=int, default=2048)
    p.add_argument("--wide_kd_weight", type=float, default=0.0)
    p.add_argument("--resid_wide_scale", type=float, default=1.0)
    p.add_argument("--post_softmax_mix", type=float, default=0.5)
    p.add_argument("--cooldown_start", type=float, default=0.80)
    p.add_argument("--grad_tie_lambda", type=float, default=0.25)
    p.add_argument("--grad_tie_rank", type=int, default=192)
    p.add_argument("--vocab_bytes_path", type=str, default="assets/gpt2_vocab_bytes.pt")
    p.add_argument("--byte_cnn_dim", type=int, default=64)
    p.add_argument(
        "--mem_type",
        type=str,
        default="none",
        choices=["none", "ple_gemma4", "engram_deepseek", "chorus_ple", "chorus_ple_nocp", "chorus_ple_scalar"],
    )
    p.add_argument("--mem_target_params", type=int, default=38_630_000)
    p.add_argument("--mem_lr_mult", type=float, default=3.0)
    p.add_argument("--moe_num_experts", type=int, default=0)
    p.add_argument("--moe_top_k", type=int, default=2)
    p.add_argument("--moe_aux_loss_weight", type=float, default=0.01)
    p.add_argument("--ce_chunk_size", type=int, default=2048)
    p.add_argument("--grad_ckpt", action="store_true", help="Enable per-layer activation checkpointing for 1B+ scale")

    # Optimization (WSD schedule matching onóna / Godey & Artzi)
    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--total_steps", type=int, default=50000)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--zero1", action="store_true", help="Shard AdamW optimizer states across DDP ranks (ZeRO-1, essential for 1B MoE)")
    p.add_argument("--fsdp", action="store_true", help="Use PyTorch FSDP FULL_SHARD with bf16 mixed precision (cuts 1B MoE VRAM to ~22 GB)")

    # Logging & Checkpointing
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--val_max_batches", type=int, default=32)
    p.add_argument("--diag_every", type=int, default=2500)
    p.add_argument("--save_ckpt_every", type=int, default=0)
    p.add_argument("--out_dir", type=str, default="runs/phase2_pretrain")
    p.add_argument("--run_name", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rank, world_size, local_rank, is_ddp = init_distributed()
    is_master = rank == 0

    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    use_bf16 = args.bf16 and (device.type == "cuda")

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
        resid_wide_scale=args.resid_wide_scale,
        post_softmax_mix=args.post_softmax_mix,
        cooldown_start=args.cooldown_start,
        grad_tie_lambda=args.grad_tie_lambda,
        grad_tie_rank=args.grad_tie_rank,
        vocab_bytes_path=args.vocab_bytes_path,
        byte_cnn_dim=args.byte_cnn_dim,
        mem_type=args.mem_type,
        mem_target_params=args.mem_target_params,
        mem_lr_mult=args.mem_lr_mult,
        moe_num_experts=args.moe_num_experts,
        moe_top_k=args.moe_top_k,
        moe_aux_loss_weight=args.moe_aux_loss_weight,
        ce_chunk_size=args.ce_chunk_size,
        grad_ckpt=args.grad_ckpt,
        embed_init_std=args.embed_init_std,
    )

    head = build_head(cfg)
    raw_model = WideGradLM(cfg, head)
    param_info = raw_model.count_parameters()

    use_fsdp = is_ddp and args.fsdp
    ddp_model: Optional[torch.nn.Module] = None
    model: torch.nn.Module = raw_model
    if use_fsdp:
        from functools import partial
        from torch.distributed.fsdp import (
            FullyShardedDataParallel as FSDP,
            MixedPrecision,
            ShardingStrategy,
            StateDictType,
            FullStateDictConfig,
        )
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        from src.model import TransformerBlock

        mp_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        ) if use_bf16 else None
        wrap_policy = partial(transformer_auto_wrap_policy, transformer_layer_cls={TransformerBlock})
        # FSDP requires >=1D parameters: temporarily reshape 0-D scalars to (1,) and squeeze back on save!
        scalar_param_names = set()
        for n, p in raw_model.named_parameters():
            if p.ndim == 0:
                scalar_param_names.add(n)
                p.data = p.data.reshape(1)
        # Tag sparse conditional memory params BEFORE FSDP wraps them
        sparse_param_names = set()
        if raw_model.cond_mem is not None:
            sp_ids = raw_model.cond_mem.sparse_param_ids()
            for n, p in raw_model.named_parameters():
                if id(p) in sp_ids:
                    sparse_param_names.add(n)
        ddp_model = FSDP(
            raw_model,
            auto_wrap_policy=wrap_policy,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=mp_policy,
            device_id=local_rank,
            use_orig_params=True,
        )
        model = ddp_model
    else:
        raw_model = raw_model.to(device)
        if is_ddp:
            ddp_model = DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None)
            model = ddp_model
    if args.compile and device.type == "cuda" and not use_fsdp:
        # Isolate Inductor/Triton cache per rank to prevent multi-rank write races on first compile
        if is_ddp:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(
                os.environ.get("TORCHINDUCTOR_CACHE_DIR", ".inductor_cache"), f"rank{local_rank}"
            )
            os.environ["TRITON_CACHE_DIR"] = os.path.join(
                os.environ.get("TRITON_CACHE_DIR", ".triton_cache"), f"rank{local_rank}"
            )
        model = torch.compile(model)

    # Separate optimizer group for sparse conditional memory tables (DeepSeek Engram recipe:
    # weight_decay=0.0 and higher LR multiplier so infrequent n-grams learn rapidly!)
    if use_fsdp:
        main_params, sparse_params = [], []
        for n, p in model.named_parameters():
            clean_n = n.replace("_fsdp_wrapped_module.", "")
            if clean_n in sparse_param_names:
                sparse_params.append(p)
            else:
                main_params.append(p)
    else:
        sparse_ids = raw_model.cond_mem.sparse_param_ids() if raw_model.cond_mem is not None else set()
        main_params = [p for p in raw_model.parameters() if id(p) not in sparse_ids]
        sparse_params = [p for p in raw_model.parameters() if id(p) in sparse_ids]
    param_groups = [{"params": main_params, "lr": args.lr, "weight_decay": args.weight_decay, "lr_mult": 1.0}]
    if sparse_params:
        param_groups.append(
            {"params": sparse_params, "lr": args.lr * args.mem_lr_mult, "weight_decay": 0.0, "lr_mult": args.mem_lr_mult}
        )

    if is_ddp and args.zero1 and not use_fsdp:
        from torch.distributed.optim import ZeroRedundancyOptimizer

        optimizer = ZeroRedundancyOptimizer(
            param_groups[0]["params"],
            optimizer_class=torch.optim.AdamW,
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
            fused=(device.type == "cuda"),
        )
        optimizer.param_groups[0]["lr_mult"] = 1.0
        for extra_pg in param_groups[1:]:
            optimizer.add_param_group(extra_pg)
    else:
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=args.lr,
            betas=(0.9, 0.95),
            fused=(device.type == "cuda"),
        )

    # Data loaders
    use_memmap = bool(args.train_data)
    if use_memmap:
        train_ds = MemmapTokenDataset(args.train_data, seq_len=cfg.max_seq_len, dtype=args.data_dtype)
        val_ds = MemmapTokenDataset(
            args.val_data or args.train_data, seq_len=cfg.max_seq_len, dtype=args.data_dtype
        )
        train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if is_ddp else None
        val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False) if is_ddp else None
        train_loader = DataLoader(
            train_ds, batch_size=args.micro_batch, sampler=train_sampler,
            shuffle=(train_sampler is None), num_workers=4, pin_memory=(device.type == "cuda"), drop_last=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.micro_batch, sampler=val_sampler,
            shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"), drop_last=True,
        )
        train_iter = iter(train_loader)
        epoch = 0
    else:
        syn_train = SyntheticZipfBatchGenerator(cfg.vocab_size, cfg.max_seq_len, seed=args.seed + rank, device=device)
        syn_val = SyntheticZipfBatchGenerator(cfg.vocab_size, cfg.max_seq_len, seed=9999 + rank, device=device)

        def _val_gen():
            for _ in range(16):
                yield syn_val.next_batch(args.micro_batch)

    run_name = args.run_name or f"{cfg.head_type}_L{cfg.n_layers}_D{cfg.d_model}_V{cfg.vocab_size}_s{args.seed}"
    run_dir = os.path.join(args.out_dir, run_name)
    log_path = os.path.join(run_dir, "metrics.jsonl")
    if is_master:
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump({**vars(args), "world_size": world_size, "param_info": param_info}, f, indent=2)
        print(
            f"[Phase2 Pretrain] {run_name} | world_size={world_size} | "
            f"train_params={param_info['total_train']/1e6:.2f}M | "
            f"served_params={param_info['total_served_inference']/1e6:.2f}M (0-overhead)"
        )

    global_tokens_per_step = world_size * args.micro_batch * args.grad_accum * cfg.max_seq_len
    recluster_step = int(args.hsm_recluster_frac * args.total_steps)
    reclustered = False
    t0 = time.time()
    model.train()

    for step in range(1, args.total_steps + 1):
        progress = float(step) / float(args.total_steps)
        lr = get_wsd_lr(step - 1, args.total_steps, args.lr, args.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr * pg.get("lr_mult", 1.0)

        # Warm-start semantic re-clustering for Wide-HSM (5A)
        if (
            isinstance(raw_model.head, WideHSMAuxHead)
            and not reclustered
            and recluster_step > 0
            and step == recluster_step
        ):
            if is_master:
                print(f"  [Wide-HSM] Re-clustering {cfg.vocab_size} tokens into {raw_model.head.C} balanced semantic clusters...")
                raw_model.head.recluster_from_embeddings(raw_model.head.weight.detach())
            if is_ddp:
                dist.broadcast(raw_model.head.cluster_ids, src=0)
                dist.broadcast(raw_model.head.intra_ids, src=0)
                dist.broadcast(raw_model.head.cluster_mask, src=0)
            reclustered = True

        optimizer.zero_grad(set_to_none=True)
        acc_loss, acc_served, acc_aux = 0.0, 0.0, 0.0

        for micro in range(args.grad_accum):
            if use_memmap:
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    epoch += 1
                    if train_sampler is not None:
                        train_sampler.set_epoch(epoch)
                    train_iter = iter(train_loader)
                    x, y = next(train_iter)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
            else:
                x, y = syn_train.next_batch(args.micro_batch)

            sync_ctx = ddp_model.no_sync() if (ddp_model is not None and micro < args.grad_accum - 1) else _nullcontext()
            with sync_ctx:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(x, targets=y, progress=progress)
                    loss = out["loss"] / float(args.grad_accum)
                loss.backward()

            acc_loss += float(out["loss"].item()) / float(args.grad_accum)
            acc_served += float(out["loss_served"].item()) / float(args.grad_accum)
            acc_aux += float(out["loss_aux"].item()) / float(args.grad_accum)

        if use_fsdp:
            ddp_model.clip_grad_norm_(1.0)
        else:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        optimizer.step()

        record: Dict[str, float] = {
            "step": step,
            "tokens_B": (step * global_tokens_per_step) / 1e9,
            "lr": lr,
            "train_loss": acc_loss,
            "train_loss_served": acc_served,
            "train_loss_aux": acc_aux,
        }

        if is_master and (step == 1 or step % args.log_every == 0 or step == args.total_steps):
            elapsed = max(1e-6, time.time() - t0)
            ktok_s = (step * global_tokens_per_step) / elapsed / 1e3
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
            record["ktok_s"] = ktok_s
            record["peak_gb"] = peak_gb
            print(
                f"step {step:6d}/{args.total_steps} | tok={record['tokens_B']:.3f}B | "
                f"served={acc_served:.4f} | aux={acc_aux:.4f} | {ktok_s:7.1f} ktok/s | {peak_gb:.2f} GB"
            )

        if step % args.eval_every == 0 or step == args.total_steps:
            loader_for_eval = val_loader if use_memmap else _val_gen()
            val_metrics = evaluate_served_stratified(
                ddp_model if use_fsdp else raw_model, loader_for_eval, device, use_bf16, max_batches=args.val_max_batches
            )
            record.update(val_metrics)
            if is_master:
                print(
                    f"  [VAL 0-overhead] all={val_metrics['val_loss_served']:.4f} | "
                    f"head={val_metrics['val_loss_head']:.4f} | mid={val_metrics['val_loss_mid']:.4f} | "
                    f"tail={val_metrics['val_loss_tail']:.4f}"
                )

        if (not use_fsdp) and is_master and (step == 1 or step % args.diag_every == 0 or step == args.total_steps):
            dx, dy = (next(iter(val_loader)) if use_memmap else syn_val.next_batch(min(4, args.micro_batch)))
            dx, dy = dx.to(device), dy.to(device)
            ns = compute_nullspace_metrics(raw_model, dx, dy, max_tokens=256)
            gf = measure_wide_gradient_flow(raw_model, dx, dy, progress=progress)
            record.update(ns)
            record.update(gf)
            print(
                f"  [DIAG Eq.10] base_lost={ns['base_grad_lost_ratio']*100:.2f}% | "
                f"joint_lost={ns['joint_grad_lost_ratio']*100:.2f}% | "
                f"eff_rank={ns['effective_rank_wbase']:.1f}"
            )

        if args.save_ckpt_every > 0 and step % args.save_ckpt_every == 0 and step < args.total_steps:
            if use_fsdp:
                with FSDP.state_dict_type(
                    ddp_model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
                ):
                    fsd = ddp_model.state_dict()
                if is_master:
                    fsd = {k: (v.squeeze(0) if k in scalar_param_names and v.ndim == 1 else v) for k, v in fsd.items()}
                    save_full_checkpoint(raw_model, optimizer, step, os.path.join(run_dir, f"ckpt_step{step}.pt"), full_sd=fsd)
            elif is_master:
                save_full_checkpoint(raw_model, optimizer, step, os.path.join(run_dir, f"ckpt_step{step}.pt"))

        if is_master and (step == 1 or step % args.log_every == 0 or step % args.eval_every == 0 or step == args.total_steps):
            with open(log_path, "a") as f:
                f.write(json.dumps(record) + "\n")

    if use_fsdp:
        with FSDP.state_dict_type(
            ddp_model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        ):
            final_fsd = ddp_model.state_dict()
        if is_master:
            final_fsd = {k: (v.squeeze(0) if k in scalar_param_names and v.ndim == 1 else v) for k, v in final_fsd.items()}
            save_full_checkpoint(raw_model, optimizer, args.total_steps, os.path.join(run_dir, "final_ckpt.pt"), full_sd=final_fsd)
            export_path = os.path.join(run_dir, "served_model_zero_overhead.pt")
            export_zero_overhead_checkpoint(raw_model, export_path, step=args.total_steps, full_sd=final_fsd)
            print(f"Saved final_ckpt.pt and exported served checkpoint to {export_path}")
    elif is_master:
        save_full_checkpoint(raw_model, optimizer, args.total_steps, os.path.join(run_dir, "final_ckpt.pt"))
        export_path = os.path.join(run_dir, "served_model_zero_overhead.pt")
        export_zero_overhead_checkpoint(raw_model, export_path, step=args.total_steps)
        print(f"Saved final_ckpt.pt and exported served checkpoint to {export_path}")

    if is_ddp:
        dist.destroy_process_group()


class _nullcontext:
    def __enter__(self):
        return None
    def __exit__(self, *args):
        return False


if __name__ == "__main__":
    main()
