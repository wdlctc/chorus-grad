"""Godey & Artzi (COLM 2026, arXiv:2603.10145) Exact Gradient Bottleneck Diagnostics.

Implements:
  1. Eq. (10) Null-Space Gradient Loss Ratio via memory-efficient thin-QR:
       R_lost = ||p_{ker(W^T)}(grad_L)||_F / ||grad_L||_F = sqrt(1 - ||grad_L @ Q||_F^2 / ||grad_L||_F^2)
  2. Joint Effective Jacobian Probe for PWR-Head (5B) & Wide-FFN (5C), directly measuring
     how much additional gradient norm escapes the rank-D null-space!
  3. Projected vs Ideal Logit Gradient Cosine Similarity.
  4. Fig. 8 Update Direction Efficiency Curve (loss drop per unit logit-norm step).
  5. Wide-vs-Main Backbone Gradient Flow Audit (checks grad norm reaching last SwiGLU a_last).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from .heads import (
    OnonaHead,
    PWRAnnealHead,
    PWRAuxHead,
    ResidWideAnnealHead,
    ResidWidePostSoftmaxHead,
    ResidWideSampledHead,
    TwinMergeHead,
    WideFFNOracleHead,
    WideSampledAuxHead,
)
from .model import WideGradLM


@torch.no_grad()
def _thin_orthonormal_basis(mat: torch.Tensor, max_cols: int = 4096) -> torch.Tensor:
    """Return orthonormal column basis Q ([V, r]) of `mat` ([V, C]) in fp32 without OOM."""
    m = mat.float()
    if m.shape[1] > max_cols:
        # Subsample columns if extremely wide (still exact lower bound on captured norm)
        m = m[:, :max_cols]
    if m.device.type == "mps":
        q, _ = torch.linalg.qr(m.cpu(), mode="reduced")
        return q.to(m.device)
    q, _ = torch.linalg.qr(m, mode="reduced")
    return q


@torch.no_grad()
def compute_nullspace_metrics(
    model: WideGradLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    max_tokens: int = 256,
    max_basis_cols: int = 4096,
) -> Dict[str, float]:
    """Compute Godey & Artzi Eq. (10) null-space gradient destruction ratio & cosine similarity.

    Measures:
      - `base_grad_lost_ratio`: fraction of ||grad_L||_F destroyed by the served rank-D W_base
      - `base_grad_cos_sim`:    cosine similarity between projected and ideal logit gradient
      - `joint_grad_lost_ratio`: fraction destroyed by the FULL training-time Jacobian
                                 (e.g. [W_base, G_1 W_1, ..., G_K W_K] for PWR-Head!)
      - `joint_grad_cos_sim`:   cosine similarity of the joint wide training channel
      - `effective_rank_wbase`: Shannon entropy effective rank of W_base singular values
    """
    was_training = model.training
    model.eval()

    # Slice batch so [N, V] logits fit comfortably in memory even at V=152k
    B, T = input_ids.shape
    keep_b = max(1, min(B, max(1, max_tokens // T)))
    x_sub = input_ids[:keep_b]
    y_sub = targets[:keep_b]

    h_final, x0, _ = model.forward_body(x_sub, need_wide=False)
    logits = model.head.forward_inference(h_final, x0).float()  # [b, T, V]
    N, V = logits.shape[0] * logits.shape[1], logits.shape[2]
    logits_flat = logits.reshape(N, V)
    y_flat = y_sub.reshape(N)

    # Exact logit gradient: grad_L = (softmax(L) - one_hot(y)) / N
    probs = F.softmax(logits_flat, dim=-1)
    grad_L = probs
    grad_L[torch.arange(N, device=grad_L.device), y_flat] -= 1.0
    grad_L = grad_L / float(N)
    grad_norm_sq = float((grad_L * grad_L).sum().item())
    if grad_norm_sq <= 1e-30:
        if was_training:
            model.train()
        return {"base_grad_lost_ratio": 0.0, "base_grad_cos_sim": 1.0}

    # 1. Base served head matrix W_base ([V, D])
    head = model.head
    if isinstance(head, OnonaHead):
        W_base = head.A.detach().float()
    else:
        W_base = head.weight.detach().float()

    Q_base = _thin_orthonormal_basis(W_base, max_cols=max_basis_cols)  # [V, D]
    proj_base = grad_L @ Q_base  # [N, D]
    captured_base_sq = float((proj_base * proj_base).sum().item())
    frac_captured_base = min(1.0, max(0.0, captured_base_sq / grad_norm_sq))
    base_lost = math.sqrt(max(0.0, 1.0 - frac_captured_base))
    base_cos = math.sqrt(frac_captured_base)

    # Effective rank of W_base via SVD of small D x D Gram matrix W^T W
    gram = (W_base.T @ W_base).float()
    eigvals = torch.linalg.eigvalsh(gram.cpu() if gram.device.type == "mps" else gram).clamp(min=1e-12)
    svals = torch.sqrt(eigvals)
    p_s = svals / svals.sum()
    eff_rank = float(torch.exp(-(p_s * torch.log(p_s)).sum()).item())

    metrics: Dict[str, float] = {
        "base_grad_lost_ratio": base_lost,
        "base_grad_cos_sim": base_cos,
        "effective_rank_wbase": eff_rank,
        "joint_grad_lost_ratio": base_lost,
        "joint_grad_cos_sim": base_cos,
    }

    # 2. Joint effective column space for wide-channel heads
    extra_cols: Optional[torch.Tensor] = None
    if isinstance(head, OnonaHead):
        extra_cols = head.B.detach().float()
    elif isinstance(head, (PWRAuxHead, PWRAnnealHead)):
        # Each codebook k spans columns G_k @ W_code[k] of shape [V, d_sub]
        parts = []
        for k in range(head.K):
            wk = head.W_code[k].detach().float()          # [M, d_sub]
            parts.append(wk[head.codebook_ids[k]])        # [V, d_sub]
        extra_cols = torch.cat(parts, dim=1)              # [V, D_eff]
    elif isinstance(head, (WideFFNOracleHead, WideSampledAuxHead)):
        extra_cols = head.W_wide.detach().float()         # [V, D_eff]
    elif isinstance(head, (ResidWideAnnealHead, ResidWidePostSoftmaxHead, ResidWideSampledHead)):
        extra_cols = head.W_delta.detach().float()        # [V, D_eff]
    elif isinstance(head, TwinMergeHead):
        extra_cols = head.Delta.detach().float()          # [V, D]

    if extra_cols is not None:
        W_joint = torch.cat([W_base, extra_cols], dim=1)
        Q_joint = _thin_orthonormal_basis(W_joint, max_cols=max_basis_cols)
        proj_joint = grad_L @ Q_joint
        captured_joint_sq = float((proj_joint * proj_joint).sum().item())
        frac_captured_joint = min(1.0, max(0.0, captured_joint_sq / grad_norm_sq))
        metrics["joint_grad_lost_ratio"] = math.sqrt(max(0.0, 1.0 - frac_captured_joint))
        metrics["joint_grad_cos_sim"] = math.sqrt(frac_captured_joint)
        metrics["captured_norm_gain_x"] = (
            metrics["joint_grad_cos_sim"] / max(1e-8, metrics["base_grad_cos_sim"])
        )

    if was_training:
        model.train()
    return metrics


@torch.no_grad()
def compute_update_efficiency_curve(
    model: WideGradLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    step_scales: Optional[List[float]] = None,
    max_tokens: int = 256,
) -> Dict[str, List[float]]:
    """Reproduce Godey & Artzi Fig. 8: loss drop along ideal grad_L vs rank-D projected update."""
    if step_scales is None:
        step_scales = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]

    was_training = model.training
    model.eval()
    B, T = input_ids.shape
    keep_b = max(1, min(B, max(1, max_tokens // T)))
    h_final, x0, _ = model.forward_body(input_ids[:keep_b], need_wide=False)
    logits = model.head.forward_inference(h_final, x0).float()
    N, V = logits.shape[0] * logits.shape[1], logits.shape[2]
    L0 = logits.reshape(N, V)
    y = targets[:keep_b].reshape(N)

    loss0 = float(F.cross_entropy(L0, y).item())
    probs = F.softmax(L0, dim=-1)
    grad_L = probs
    grad_L[torch.arange(N, device=grad_L.device), y] -= 1.0
    grad_L = grad_L / float(N)

    # Ideal unit direction in logit space
    ideal_dir = grad_L / (grad_L.norm() + 1e-12)

    # Realized direction from hidden-state gradient: (grad_L @ W) @ W^T
    head = model.head
    W = head.A.detach().float() if isinstance(head, OnonaHead) else head.weight.detach().float()
    realized = (grad_L @ W) @ W.T
    realized_dir = realized / (realized.norm() + 1e-12)

    base_norm = float(L0.norm().item())
    ideal_losses, realized_losses = [], []
    for s in step_scales:
        step = s * base_norm
        ideal_losses.append(float(F.cross_entropy(L0 - step * ideal_dir, y).item()) - loss0)
        realized_losses.append(float(F.cross_entropy(L0 - step * realized_dir, y).item()) - loss0)

    if was_training:
        model.train()
    return {
        "step_scales": step_scales,
        "loss0": [loss0],
        "delta_loss_ideal": ideal_losses,
        "delta_loss_realized_base": realized_losses,
    }


def measure_wide_gradient_flow(
    model: WideGradLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    progress: float = 0.0,
) -> Dict[str, float]:
    """Audit actual backward gradient norms reaching the backbone's last SwiGLU activation."""
    model.zero_grad(set_to_none=True)
    h_final, x0, u_wide = model.forward_body(
        input_ids, need_wide=getattr(model.head, "uses_wide_stream", False)
    )
    h_final.retain_grad()
    if u_wide is not None:
        u_wide.retain_grad()

    out = model.head.compute_loss(h_final, x0, u_wide, targets, progress=progress)
    out["loss"].backward()

    stats: Dict[str, float] = {
        "grad_norm_h_final": float(h_final.grad.float().norm().item()) if h_final.grad is not None else 0.0,
        "grad_norm_u_wide": float(u_wide.grad.float().norm().item()) if (u_wide is not None and u_wide.grad is not None) else 0.0,
    }
    # Check first block and last block MLP up-proj gradient norms (supports both Dense Linear and MoE Parameter)
    w_last = model.blocks[-1].mlp.w_up
    w_first = model.blocks[0].mlp.w_up
    g_last_up = w_last.weight.grad if hasattr(w_last, "weight") else w_last.grad
    g_first_up = w_first.weight.grad if hasattr(w_first, "weight") else w_first.grad
    stats["grad_norm_last_mlp_up"] = float(g_last_up.float().norm().item()) if g_last_up is not None else 0.0
    stats["grad_norm_first_mlp_up"] = float(g_first_up.float().norm().item()) if g_first_up is not None else 0.0
    model.zero_grad(set_to_none=True)
    return stats
