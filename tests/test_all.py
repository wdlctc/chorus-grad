"""Comprehensive unit & invariant tests for wide_grad_head."""
from __future__ import annotations

import os
import sys
import tempfile

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.diagnostics import (
    compute_nullspace_metrics,
    compute_update_efficiency_curve,
    measure_wide_gradient_flow,
)
from src.heads import WideHSMAuxHead, build_head, chunked_linear_cross_entropy
from src.model import ModelConfig, WideGradLM
from train_pretrain import export_zero_overhead_checkpoint


def test_chunked_ce_exactness() -> None:
    torch.manual_seed(0)
    h1 = torch.randn(4, 16, 64, requires_grad=True)
    w1 = torch.randn(257, 64, requires_grad=True)
    y = torch.randint(0, 257, (4, 16))

    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)

    loss_full = F.cross_entropy(F.linear(h1.reshape(-1, 64), w1), y.reshape(-1))
    loss_chunk = chunked_linear_cross_entropy(h2, w2, y, chunk_size=13)
    assert torch.allclose(loss_full, loss_chunk, atol=1e-5), (loss_full, loss_chunk)

    loss_full.backward()
    loss_chunk.backward()
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5)
    print("[PASS] test_chunked_ce_exactness")


def test_all_heads_forward_backward_and_zero_overhead_export() -> None:
    torch.manual_seed(1)
    V, D, L = 1003, 64, 4  # Non-divisible V to stress-test cluster masking!
    x = torch.randint(0, V, (2, 16))
    y = torch.randint(0, V, (2, 16))

    std_cfg = ModelConfig(
        vocab_size=V, n_layers=L, d_model=D, n_heads=4, n_kv_heads=2,
        max_seq_len=32, head_type="standard",
    )
    std_model = WideGradLM(std_cfg, build_head(std_cfg))
    std_served_params = std_model.count_parameters()["total_served_inference"]

    all_heads = [
        "standard", "onona", "pwr_aux", "pwr_anneal",
        "wide_hsm_aux", "wide_ffn_oracle", "wide_sampled_aux",
        "resid_wide_anneal", "resid_wide_post_softmax", "resid_wide_sampled", "twin_merge",
        "foldable_byte_tied", "grad_tied_sigsoftmax", "champion_grad_byte_sigsm",
    ]
    for head_type in all_heads:
        sources = (
            ["ffn"]
            if head_type in (
                "standard", "onona", "twin_merge",
                "foldable_byte_tied", "grad_tied_sigsoftmax", "champion_grad_byte_sigsm",
            )
            else ["ffn", "multitap", "ffn+multitap"]
        )
        for wide_source in sources:
            cfg = ModelConfig(
                vocab_size=V, n_layers=L, d_model=D, n_heads=4, n_kv_heads=2,
                max_seq_len=32, head_type=head_type, wide_source=wide_source,
                n_taps=2, pwr_k=4, pwr_m=32, hsm_clusters=17,
                pwr_aux_weight=0.25, pwr_kd_weight=0.1, ortho_codebook_weight=0.01,
                wide_kd_weight=0.1, sampled_neg_k=64,
                ce_chunk_size=11,
            )
            model = WideGradLM(cfg, build_head(cfg))
            out = model(x, targets=y, progress=0.5)
            assert torch.isfinite(out["loss"]), f"Non-finite loss for {head_type}/{wide_source}"
            out["loss"].backward()

            # Check gradients reach first and last blocks
            if hasattr(model.blocks[0].mlp, "w_up"):
                assert model.blocks[0].mlp.w_up.weight.grad is not None
                assert model.blocks[-1].mlp.w_up.weight.grad.norm() > 0

            # Test zero-inference-overhead export for all Proposal 4 & Proposal 5 heads!
            if head_type not in ("onona", "grad_tied_sigsoftmax", "champion_grad_byte_sigsm"):
                assert model.count_parameters()["total_served_inference"] == std_served_params
                with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
                    export_zero_overhead_checkpoint(model, tmp.name)
                    ckpt = torch.load(tmp.name, weights_only=False)
                # Must load cleanly into a pure StandardHead model with strict=True!
                fresh_std = WideGradLM(std_cfg, build_head(std_cfg))
                fresh_std.load_state_dict(ckpt["state_dict"], strict=True)
                with torch.no_grad():
                    logits_orig = model.forward_inference(x)
                    logits_exported = fresh_std.forward_inference(x)
                max_diff = float((logits_orig - logits_exported).abs().max().item())
                assert max_diff == 0.0, f"Inference parity mismatch {max_diff} for {head_type}"

            # Test Wide-HSM balanced semantic re-clustering on non-divisible V=1003, C=17
            if isinstance(model.head, WideHSMAuxHead):
                model.head.recluster_from_embeddings(model.head.weight.detach(), num_iters=5)
                assert int(model.head.cluster_mask.sum().item()) == V
                out2 = model(x, targets=y, progress=0.5)
                assert torch.isfinite(out2["loss"])

            # Test PWR-Anneal exact alpha=0 at progress=1.0
            if head_type == "pwr_anneal":
                out_end = model(x, targets=y, progress=1.0)
                assert model.head.current_alpha(1.0) == 0.0
                # With pwr_aux_weight > 0, loss_served equals pure W_base CE
                with torch.no_grad():
                    logits_inf = model.forward_inference(x)
                    ce_inf = F.cross_entropy(logits_inf.reshape(-1, V), y.reshape(-1))
                assert torch.allclose(out_end["loss_served"], ce_inf, atol=1e-5)

    print("[PASS] test_all_heads_forward_backward_and_zero_overhead_export")


def test_godey_artzi_diagnostics() -> None:
    torch.manual_seed(2)
    V, D = 1024, 64
    x = torch.randint(0, V, (2, 16))
    y = torch.randint(0, V, (2, 16))

    cfg = ModelConfig(
        vocab_size=V, n_layers=2, d_model=D, n_heads=4, n_kv_heads=2,
        max_seq_len=32, head_type="pwr_aux", wide_source="ffn", pwr_k=4, pwr_m=64,
    )
    model = WideGradLM(cfg, build_head(cfg))
    ns = compute_nullspace_metrics(model, x, y, max_tokens=64)
    # Random rank-64 in V=1024 should lose ~sqrt(1 - 64/1024) ~= 0.968 of norm
    assert 0.85 < ns["base_grad_lost_ratio"] < 0.999, ns
    # Joint wide PWR channel MUST capture strictly more gradient norm than base alone!
    assert ns["joint_grad_lost_ratio"] < ns["base_grad_lost_ratio"], ns
    assert ns["captured_norm_gain_x"] > 1.2, ns

    eff = compute_update_efficiency_curve(model, x, y, max_tokens=64)
    assert eff["delta_loss_ideal"][0] < 0.0, eff

    gf = measure_wide_gradient_flow(model, x, y)
    assert gf["grad_norm_u_wide"] > 0.0 and gf["grad_norm_last_mlp_up"] > 0.0, gf
    print(
        f"[PASS] test_godey_artzi_diagnostics | base_lost={ns['base_grad_lost_ratio']*100:.2f}% "
        f"-> joint_lost={ns['joint_grad_lost_ratio']*100:.2f}% (gain={ns['captured_norm_gain_x']:.2f}x)"
    )


def test_conditional_memory_banks() -> None:
    torch.manual_seed(3)
    V, D, L = 1024, 64, 4
    x = torch.randint(0, V, (2, 16))
    y = torch.randint(0, V, (2, 16))
    for mem_type in ["ple_gemma4", "engram_deepseek", "chorus_ple"]:
        cfg = ModelConfig(
            vocab_size=V, n_layers=L, d_model=D, n_heads=4, n_kv_heads=2,
            max_seq_len=32, head_type="standard", mem_type=mem_type,
            mem_target_params=200_000,
        )
        m = WideGradLM(cfg, build_head(cfg))
        out = m(x, targets=y)
        assert torch.isfinite(out["loss"]), mem_type
        out["loss"].backward()
        # Verify sparse memory tables and per-layer adapters both get gradients!
        assert any(p.grad is not None and p.grad.norm() > 0 for p in m.cond_mem.parameters()), mem_type
        pinfo = m.count_parameters()
        print(
            f"[PASS] cond_mem={mem_type:<16} | sparse={pinfo['mem_sparse_offloadable']/1e3:.1f}K | "
            f"adapter={pinfo['mem_adapter_active']/1e3:.1f}K"
        )


def test_moe_champion_combo() -> None:
    torch.manual_seed(4)
    V, D, L = 1024, 64, 2
    x = torch.randint(0, V, (2, 16))
    y = torch.randint(0, V, (2, 16))
    cfg = ModelConfig(
        vocab_size=V, n_layers=L, d_model=D, n_heads=4, n_kv_heads=2,
        max_seq_len=32, head_type="champion_grad_byte_sigsm",
        mem_type="chorus_ple", mem_target_params=200_000,
        moe_num_experts=8, moe_top_k=2, moe_aux_loss_weight=0.01,
    )
    m = WideGradLM(cfg, build_head(cfg))
    out = m(x, targets=y)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert m.blocks[0].mlp.w_up.grad is not None and m.blocks[0].mlp.w_up.grad.norm() > 0
    # Verify Byte-CNN folding parity inside ChampionGradByteSigsoftmaxHead!
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        export_zero_overhead_checkpoint(m, tmp.name, step=10)
        from eval_paper_suite import load_model_from_ckpt
        loaded, _ = load_model_from_ckpt(tmp.name, device="cpu")
    with torch.no_grad():
        diff = float((m.forward_inference(x) - loaded.forward_inference(x)).abs().max().item())
    assert diff < 1e-5, f"Champion folded export diff={diff}"
    print(f"[PASS] test_moe_champion_combo (MoE + Chorus-PLE + GradTied-Byte-Sigsm folded diff={diff:.2e})")


if __name__ == "__main__":
    test_chunked_ce_exactness()
    test_all_heads_forward_backward_and_zero_overhead_export()
    test_godey_artzi_diagnostics()
    test_conditional_memory_banks()
    test_moe_champion_combo()
    print("\nALL TESTS PASSED!")
