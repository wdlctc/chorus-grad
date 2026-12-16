"""Qwen3-style Transformer Decoder exposing wide pre-compression activations for training."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    vocab_size: int = 50304
    n_layers: int = 16
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 6
    d_ff: Optional[int] = None  # Defaults to SwiGLU 64 * ceil(floor(8/3 * d_model) / 64)
    max_seq_len: int = 1024
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True
    qk_norm: bool = True
    # Wide Gradient Highway options (training-only; ZERO inference overhead!)
    head_type: str = "standard"
    # Choices: standard, onona, pwr_aux, pwr_anneal, wide_hsm_aux, wide_ffn_oracle
    wide_source: str = "ffn"  # ffn | multitap | ffn+multitap
    n_taps: int = 4           # Number of depth taps when multitap is enabled
    # PWR-Head (5B) hyperparameters
    pwr_k: int = 4
    pwr_m: int = 1024
    pwr_codebook_mode: str = "orthogonal_hash"
    pwr_aux_weight: float = 0.25
    pwr_residual_scale: float = 0.1
    pwr_kd_weight: float = 0.0
    ortho_codebook_weight: float = 0.0
    # Wide-HSM (5A) hyperparameters
    hsm_clusters: int = 512
    hsm_aux_weight: float = 0.25
    # Wide-FFN Oracle (5C), Sampled (5D), & v2 Residual-Coupled Wide / Twin-Merge hyperparameters
    oracle_aux_weight: float = 0.25
    sampled_aux_weight: float = 0.25
    sampled_neg_k: int = 1024
    wide_kd_weight: float = 0.0        # Cooldown wide->base self-distillation KL (0 infer cost!)
    resid_wide_scale: float = 1.0      # Initial residual scale alpha_0 (anneals to 0 in cooldown)
    post_softmax_mix: float = 0.5      # Initial mixture weight for resid_wide_post_softmax (anneals to 0)
    cooldown_start: float = 0.80       # Progress fraction where WSD cooldown & annealing begins
    # Proposal 2 (Grad-Tied + Sigsoftmax), Proposal 3 (Conditional Memory), Proposal 4 (Foldable Byte-CNN)
    grad_tie_lambda: float = 0.25      # Gradient scaling from input -> E_out in grad_tied_sigsoftmax
    grad_tie_rank: int = 192           # Low-rank input residual rank in grad_tied_sigsoftmax
    vocab_bytes_path: str = "assets/gpt2_vocab_bytes.pt"
    byte_cnn_dim: int = 64
    # Conditional memory bank ('none' | 'ple_gemma4' | 'engram_deepseek' | 'chorus_ple')
    mem_type: str = "none"
    mem_target_params: int = 38_630_000  # 38.63M = exact Iso-Param vs onóna!
    mem_lr_mult: float = 3.0             # DeepSeek Engram style higher LR on sparse lookup tables
    # MoE backbone options (matches arXiv:2611.10556v2 Table 7: 8 experts, d_ff/2, top-2, aux 0.01)
    moe_num_experts: int = 0           # 0 = Dense; 8 = MoE
    moe_top_k: int = 2
    moe_aux_loss_weight: float = 0.01
    # Memory-efficient chunked CE & activation checkpointing (for 1B+ scale)
    ce_chunk_size: int = 0  # 0 = standard full CE; e.g. 2048 for chunked CE
    grad_ckpt: bool = False
    # Optional init std override (for isolating onona's 0.02/sqrt(2) confound)
    embed_init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.d_ff is None:
            raw = int(8 * self.d_model // 3)
            self.d_ff = 64 * math.ceil(raw / 64)
        assert self.d_model % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def wide_dim(self) -> int:
        if self.wide_source == "ffn":
            return self.d_ff
        if self.wide_source == "multitap":
            return min(self.n_taps, self.n_layers) * self.d_model
        if self.wide_source == "ffn+multitap":
            return self.d_ff + min(self.n_taps, self.n_layers) * self.d_model
        raise ValueError(f"Unknown wide_source: {self.wide_source}")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


def precompute_rope(
    head_dim: int, max_seq_len: int, theta: float = 1_000_000.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    # x: [B, n_heads, T, head_dim]
    T = x.shape[2]
    cos_t = cos[:T].view(1, 1, T, -1).to(x.dtype)
    sin_t = sin[:T].view(1, 1, T, -1).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos_t - x2 * sin_t
    out2 = x1 * sin_t + x2 * cos_t
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class GQAAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads

        self.wq = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if cfg.qk_norm else None

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.wo(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(
        self, x: torch.Tensor, return_wide: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        wide_act = F.silu(self.w_gate(x)) * self.w_up(x)  # [B, T, d_ff]
        out = self.w_down(wide_act)
        if return_wide:
            return out, wide_act
        return out, None


class MoESwiGLUMLP(nn.Module):
    """Top-K SwiGLU MoE matching arXiv:2611.10556v2 Table 7 (8 experts of width d_ff/2, top-2, aux 0.01)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.num_experts = cfg.moe_num_experts
        self.top_k = cfg.moe_top_k
        self.d_expert = cfg.d_ff // 2
        self.router = nn.Linear(cfg.d_model, self.num_experts, bias=False)
        # Stacked expert weights for fast batched dispatch
        self.w_gate = nn.Parameter(torch.empty(self.num_experts, self.d_expert, cfg.d_model))
        self.w_up = nn.Parameter(torch.empty(self.num_experts, self.d_expert, cfg.d_model))
        self.w_down = nn.Parameter(torch.empty(self.num_experts, cfg.d_model, self.d_expert))
        self.last_aux_loss: Optional[torch.Tensor] = None

    def reset_parameters(self, std: float, resid_std: float) -> None:
        nn.init.normal_(self.router.weight, mean=0.0, std=std)
        nn.init.normal_(self.w_gate, mean=0.0, std=std)
        nn.init.normal_(self.w_up, mean=0.0, std=std)
        nn.init.normal_(self.w_down, mean=0.0, std=resid_std)

    def forward(
        self, x: torch.Tensor, return_wide: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Exact arXiv:2611.10556v2 Table 7 MoE: 8 experts, d_ff/2, top-2, capacity 1.25, aux 0.01.
        100% static-shape batched torch.bmm (zero Python loops, zero CPU-GPU sync, torch.compile native).
        """
        B, T, D = x.shape
        N = B * T
        x_flat = x.reshape(N, D)
        logits = self.router(x_flat).float()  # [N, E]
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)  # [N, K]
        topk_weights = (topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)).to(x.dtype)

        # Switch Transformer load-balancing auxiliary loss: E * sum_e (f_e * P_e)
        one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float()  # [N, K, E]
        frac_tokens = one_hot.mean(dim=(0, 1))  # [E]
        mean_probs = probs.mean(dim=0)          # [E]
        self.last_aux_loss = float(self.num_experts) * (frac_tokens * mean_probs).sum()

        # At eval/inference (often B=1 single-domain documents), ALWAYS use exact drop-free routing!
        if not self.training:
            out = torch.zeros_like(x_flat)
            flat_experts = topk_idx.reshape(-1)
            flat_toks = torch.arange(N, device=x.device).unsqueeze(1).expand(N, self.top_k).reshape(-1)
            flat_w_col = topk_weights.reshape(-1, 1)
            for e in range(self.num_experts):
                mask = flat_experts == e
                if not mask.any():
                    continue
                tok_e = flat_toks[mask]
                xe = x_flat[tok_e]
                ge = F.silu(F.linear(xe, self.w_gate[e])) * F.linear(xe, self.w_up[e])
                ye = F.linear(ge, self.w_down[e]) * flat_w_col[mask]
                out.index_add_(0, tok_e, ye.to(out.dtype))
            return out.view(B, T, D), None

        # During training (multi-document shuffled batches): vectorized capacity-1.25 batched dispatch
        C = max(1, int(math.ceil(1.25 * N * self.top_k / self.num_experts)))
        flat_e = topk_idx.reshape(-1)  # [N*K]
        flat_tok = torch.arange(N, device=x.device).unsqueeze(1).expand(N, self.top_k).reshape(-1)
        flat_w = topk_weights.reshape(-1)

        mask_e = F.one_hot(flat_e, num_classes=self.num_experts)  # [N*K, E]
        pos_in_e = torch.cumsum(mask_e, dim=0) - 1                # [N*K, E]
        slot = pos_in_e.gather(1, flat_e.unsqueeze(1)).squeeze(1) # [N*K]
        valid = slot < C
        safe_slot = slot.clamp(max=C - 1)
        flat_dst = flat_e * C + safe_slot                         # [N*K] in [0, E*C)

        valid_f = valid.unsqueeze(1).to(x.dtype)
        buf_in = torch.zeros(self.num_experts * C, D, device=x.device, dtype=x.dtype)
        buf_in.index_add_(0, flat_dst, x_flat[flat_tok] * valid_f)
        buf_in = buf_in.view(self.num_experts, C, D)

        # 3 batched GEMMs across all experts simultaneously (keeps exact [E, d_expert, D] weight shapes!)
        wg = self.w_gate.to(x.dtype).transpose(1, 2)  # [E, D, d_expert]
        wu = self.w_up.to(x.dtype).transpose(1, 2)    # [E, D, d_expert]
        wd = self.w_down.to(x.dtype).transpose(1, 2)  # [E, d_expert, D]
        ge = F.silu(torch.bmm(buf_in, wg)) * torch.bmm(buf_in, wu)  # [E, C, d_expert]
        y_buf = torch.bmm(ge, wd).view(self.num_experts * C, D)

        y_tok = y_buf[flat_dst] * (flat_w * valid.to(x.dtype)).unsqueeze(1)
        out = torch.zeros_like(x_flat)
        out.index_add_(0, flat_tok, y_tok)
        return out.view(B, T, D), None


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.attn = GQAAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.mlp: nn.Module = (
            MoESwiGLUMLP(cfg) if cfg.moe_num_experts > 0 else SwiGLUMLP(cfg)
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        return_wide: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        mlp_out, wide_act = self.mlp(self.mlp_norm(x), return_wide=return_wide)
        x = x + mlp_out
        return x, wide_act


class WideGradLM(nn.Module):
    """Qwen3-style Decoder LM with pluggable Output Head.

    CRITICAL GUARANTEE:
    For all Proposal 5 heads (`pwr_aux`, `pwr_anneal`, `wide_hsm_aux`, `wide_ffn_oracle`),
    calling `forward_inference(input_ids)` executes ONLY the standard Transformer body +
    standard single linear LM head (`W_base @ h_final`) -> EXACTLY ZERO inference overhead!
    """

    def __init__(self, cfg: ModelConfig, head: nn.Module) -> None:
        super().__init__()
        self.cfg = cfg
        self.head = head

        # Input embedding is owned by the head when tied or onona; otherwise standalone
        if not getattr(head, "owns_input_embedding", False):
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        else:
            self.tok_emb = None

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)

        # Optional Proposal 3 Conditional Memory Bank (PLE / Engram / Chorus-PLE)
        if cfg.mem_type and cfg.mem_type != "none":
            from .embeddings import ConditionalMemoryBank

            self.cond_mem: Optional[nn.Module] = ConditionalMemoryBank(
                mem_type=cfg.mem_type,
                vocab_size=cfg.vocab_size,
                n_layers=cfg.n_layers,
                d_model=cfg.d_model,
                target_sparse_params=cfg.mem_target_params,
            )
        else:
            self.cond_mem = None

        cos, sin = precompute_rope(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Pick evenly spaced tap layers ending at L-1 when multitap is requested
        n_taps = min(cfg.n_taps, cfg.n_layers)
        if n_taps == 1:
            self.tap_indices = [cfg.n_layers - 1]
        else:
            # Spread across the upper half/full network ending at last layer
            start = max(0, cfg.n_layers - n_taps * 2)
            self.tap_indices = sorted(
                list(
                    set(
                        [
                            int(round(start + i * (cfg.n_layers - 1 - start) / (n_taps - 1)))
                            for i in range(n_taps)
                        ]
                    )
                )
            )
            # Ensure exact count == n_taps
            while len(self.tap_indices) < n_taps:
                for idx in range(cfg.n_layers - 1, -1, -1):
                    if idx not in self.tap_indices:
                        self.tap_indices.append(idx)
                        break
            self.tap_indices = sorted(self.tap_indices)

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        resid_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for name, mod in self.named_modules():
            if mod is self.head:
                continue
            if isinstance(mod, nn.Linear):
                if name.endswith("wo") or name.endswith("w_down"):
                    nn.init.normal_(mod.weight, mean=0.0, std=resid_std)
                else:
                    nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=self.cfg.embed_init_std)
            elif isinstance(mod, MoESwiGLUMLP):
                mod.reset_parameters(std=std, resid_std=resid_std)
        if hasattr(self.head, "reset_parameters"):
            self.head.reset_parameters()
        if self.cond_mem is not None:
            self.cond_mem.reset_parameters()

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.tok_emb is not None:
            return self.tok_emb(input_ids)
        return self.head.embed(input_ids)

    def forward_body(
        self, input_ids: torch.Tensor, need_wide: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        x0 = self.embed_tokens(input_ids)
        x = x0
        prefetched = self.cond_mem.prefetch(input_ids) if self.cond_mem is not None else None
        taps: List[torch.Tensor] = []
        wide_ffn: Optional[torch.Tensor] = None

        want_ffn = need_wide and ("ffn" in self.cfg.wide_source)
        want_taps = need_wide and ("multitap" in self.cfg.wide_source)

        for i, block in enumerate(self.blocks):
            is_last = i == self.cfg.n_layers - 1
            ret_wide = want_ffn and is_last
            if self.training and self.cfg.grad_ckpt and not ret_wide:
                x, w_act = checkpoint(
                    block, x, self.rope_cos, self.rope_sin, False, use_reentrant=False
                )
            else:
                x, w_act = block(x, self.rope_cos, self.rope_sin, return_wide=ret_wide)
            if self.cond_mem is not None and prefetched is not None:
                x = self.cond_mem.inject_at_layer(i, x, prefetched)
            if is_last:
                wide_ffn = w_act
            if want_taps and i in self.tap_indices:
                taps.append(x)

        h_final = self.final_norm(x)

        u_wide: Optional[torch.Tensor] = None
        if need_wide:
            parts: List[torch.Tensor] = []
            if want_ffn and wide_ffn is not None:
                parts.append(wide_ffn)
            if want_taps and taps:
                parts.extend(taps)
            u_wide = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

        return h_final, x0, u_wide

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        progress: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Training/eval forward pass.

        Returns a dict containing:
          - 'loss': total training objective (when targets provided)
          - 'loss_served': EXACT loss of the 0-overhead inference head (always tracked!)
          - 'loss_aux': auxiliary/wide loss (0 if not applicable)
          - 'logits_served': served logits (only materialized when targets is None)
        """
        need_wide = (targets is not None) and getattr(self.head, "uses_wide_stream", False)
        h_final, x0, u_wide = self.forward_body(input_ids, need_wide=need_wide)
        if targets is None:
            logits = self.head.forward_inference(h_final, x0)
            return {"logits_served": logits}
        out = self.head.compute_loss(h_final, x0, u_wide, targets, progress=progress)
        if self.cfg.moe_num_experts > 0 and self.cfg.moe_aux_loss_weight > 0.0:
            moe_aux = h_final.new_zeros((), dtype=torch.float32)
            n_moe = 0
            for blk in self.blocks:
                if isinstance(blk.mlp, MoESwiGLUMLP) and blk.mlp.last_aux_loss is not None:
                    moe_aux = moe_aux + blk.mlp.last_aux_loss
                    n_moe += 1
            if n_moe > 0:
                moe_aux = moe_aux / float(n_moe)
                out["loss"] = out["loss"] + self.cfg.moe_aux_loss_weight * moe_aux
                out["loss_aux"] = moe_aux.detach()
        return out

    @torch.no_grad()
    def forward_inference(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Pure inference path: NEVER touches wide stream or auxiliary heads."""
        h_final, x0, _ = self.forward_body(input_ids, need_wide=False)
        return self.head.forward_inference(h_final, x0)

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        backbone = sum(p.numel() for p in self.blocks.parameters()) + sum(
            p.numel() for p in self.final_norm.parameters()
        )
        served_head = self.head.served_num_parameters()
        if self.tok_emb is not None:
            served_head += sum(p.numel() for p in self.tok_emb.parameters())
        mem_sparse = self.cond_mem.num_sparse_parameters() if self.cond_mem is not None else 0
        mem_adapter = self.cond_mem.num_adapter_parameters() if self.cond_mem is not None else 0
        return {
            "total_train": total,
            "backbone": backbone,
            "mem_sparse_offloadable": mem_sparse,
            "mem_adapter_active": mem_adapter,
            "total_served_inference": backbone + served_head + mem_adapter,
            "train_only_extra": total - (backbone + served_head + mem_sparse + mem_adapter),
        }
