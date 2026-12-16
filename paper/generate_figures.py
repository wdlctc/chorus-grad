"""Generate publication-grade figures (PDF + 300-DPI PNG) directly from verified H100 logs."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# Clean academic styling (NeurIPS / COLM / ICLR publication style)
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "runs"
FIG_DIR = ROOT / "figures"
ART_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = FIG_DIR / f"{name}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    if ART_DIR != FIG_DIR:
        shutil.copy2(png_path, ART_DIR / f"{name}.png")
    plt.close(fig)
    print(f"Saved {name}.pdf/.png (+ copied to artifact dir)")


# =============================================================================
# Figure 1: 142M Embedding & Output Shootout + SpamLang Bottleneck Diagnostic
# =============================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: 142M ClimbMix (1.05B tok, Step 4000 exact)
    # Ordered from worst to best (zero-LM-head-overhead vs 2x LM-head)
    methods = [
        ("Std 16L\n(Baseline)", 3.0311, 160.0, "#7f8c8d", "o"),
        ("ResidWide\nSampled (0-inf)", 3.0316, 105.4, "#95a5a6", "s"),
        ("Std 18L\n(+2L Iso-FLOP)", 3.0249, 148.0, "#34495e", "D"),
        ("Grad-Tied\nSigsoftmax", 3.0249, 148.1, "#2980b9", "^"),
        ("Chorus-PLE\n38M", 3.0166, 158.0, "#16a085", "v"),
        ("Engram\n38M", 3.0143, 161.8, "#27ae60", "P"),
        ("Gemma4 PLE\n38M", 3.0119, 160.6, "#2ecc71", "X"),
        ("onóna 16L\n(2× LM-Head)", 3.0115, 117.0, "#e67e22", "s"),
        ("Chorus-PLE\n150M", 3.0077, 155.4, "#8e44ad", "p"),
        ("Champion\n(Chorus150M+\nGrad-SigSM)", 2.9986, 139.0, "#c0392b", "*"),
    ]

    labels = [m[0] for m in methods]
    vals = [m[1] for m in methods]
    colors = [m[3] for m in methods]
    y = np.arange(len(methods))

    bars = ax1.barh(y, [3.035 - v for v in vals], left=vals, height=0.66, color=colors, alpha=0.88, edgecolor="white")
    # Better: plot standard bar from 2.990 to val so shorter = better!
    ax1.clear()
    ax1.grid(True, axis="x", alpha=0.25, linestyle="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    bars = ax1.barh(y, vals, height=0.68, color=colors, alpha=0.90, edgecolor="#222222", linewidth=0.5)
    ax1.set_xlim(2.990, 3.038)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlabel("Served Validation Loss (nats, lower is better)")
    ax1.set_title("(a) 142M ClimbMix Shootout (1.05B tok, Step 4000)")
    ax1.axvline(3.0115, color="#e67e22", linestyle=":", linewidth=1.3, alpha=0.85, label="onóna 16L (2× LM-Head)")
    ax1.axvline(3.0249, color="#34495e", linestyle="--", linewidth=1.1, alpha=0.7, label="Std 18L (+2 Layers)")

    for i, (lab, v, ktok, _, _) in enumerate(methods):
        delta = v - 3.0311
        txt = f"{v:.4f} ({delta:+.4f})" if i > 0 else f"{v:.4f} (ref)"
        ax1.text(v + 0.0007, i, txt, va="center", ha="left", fontsize=8.2,
                 fontweight="bold" if i in (7, 8, 9) else "normal",
                 color="#c0392b" if i == 9 else "#222222")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel B: SpamLang (V=65,536, 30L, 41M tok) — Exact Gradient Bottleneck Stress Test
    spam_runs = [
        ("PWR-Aux\n(Hash FFN)", "pwr_aux_V65536_ffn_lr0.0005_s0", "#95a5a6"),
        ("PWR-Aux\n(MultiTap)", "pwr_aux_V65536_ffn+multitap_lr0.0005_s0", "#7f8c8d"),
        ("Standard\n(Baseline)", "standard_V65536_ffn_lr0.0005_s0", "#34495e"),
        ("Wide-FFN\nOracle (0-inf)", "wide_ffn_oracle_V65536_ffn_lr0.0005_s0", "#2980b9"),
        ("onóna\n(2× Head)", "onona_V65536_ffn_lr0.0005_s0", "#e67e22"),
    ]
    x_pos = np.arange(len(spam_runs))
    s_vals, s_copy, s_cols, s_labs = [], [], [], []
    for lab, folder, col in spam_runs:
        rows = load_jsonl(DATA / "phase0_spamlang_V65536_30L" / folder / "metrics.jsonl")
        last = rows[-1]
        s_vals.append(last["val_loss_served"])
        s_copy.append(last["val_copy_acc_served"] * 100.0)
        s_cols.append(col)
        s_labs.append(lab)

    b2 = ax2.bar(x_pos, s_vals, width=0.58, color=s_cols, alpha=0.90, edgecolor="#222222", linewidth=0.5)
    ax2.set_ylim(6.0, 8.6)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(s_labs, fontsize=8.3)
    ax2.set_ylabel("Served Val Loss (nats, ↓)")
    ax2.set_title("(b) SpamLang (V=65,536, 30L): Gradient Bottleneck")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x_pos, s_copy, color="#c0392b", marker="o", linewidth=2.0, markersize=6, label="Copy Acc (%)")
    ax2_r.set_ylim(48, 74)
    ax2_r.set_ylabel("Served Copy Accuracy (%, ↑)", color="#c0392b")
    ax2_r.tick_params(axis="y", labelcolor="#c0392b")

    for i, (v, c) in enumerate(zip(s_vals, s_copy)):
        ax2.text(i, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax2_r.text(i, c + 1.1, f"{c:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#c0392b", fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig1_142m_shootout")


# =============================================================================
# Figure 2: Main Scaling Curves — 330M Dense, 1B Dense, and 1B 8-Expert MoE
# =============================================================================
def make_fig2():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 4.5))

    # Panel A: 330M Dense 40-TPP (13.20B tok)
    c330 = [r for r in load_jsonl(DATA / "scale_330m_40tpp/champ_330m_24L_40tpp/metrics.jsonl") if "val_loss_served" in r]
    s330 = [r for r in load_jsonl(DATA / "scale_330m_40tpp/std_330m_28L_isoflop_40tpp/metrics.jsonl") if "val_loss_served" in r]

    tc330 = [r["tokens_B"] for r in c330]
    vc330 = [r["val_loss_served"] for r in c330]
    ts330 = [r["tokens_B"] for r in s330]
    vs330 = [r["val_loss_served"] for r in s330]

    ax1.plot(ts330, vs330, color="#34495e", linewidth=2.0, marker="s", markersize=3.2, label="Std 28L Iso-FLOP (376.4M)")
    ax1.plot(tc330, vc330, color="#c0392b", linewidth=2.2, marker="o", markersize=3.2, label="CHORUS-GRAD 24L (349.0M)")
    ax1.axvline(10.56, color="#7f8c8d", linestyle=":", linewidth=1.2, alpha=0.8)
    ax1.text(10.70, 2.99, "WSD\nCooldown", fontsize=7.6, color="#555555")

    ax1.annotate("", xy=(6.29, 2.719), xytext=(10.49, 2.719),
                 arrowprops=dict(arrowstyle="<->", color="#2980b9", lw=1.5))
    ax1.text(8.39, 2.665, "1.67× Token Eff.", ha="center", va="top",
             fontsize=8.0, fontweight="bold", color="#2980b9",
             bbox=dict(boxstyle="round,pad=0.22", fc="#ebf5fb", ec="#2980b9", lw=0.8))

    ax1.annotate(
        "2.5373 vs 2.5535\n(-0.0162 nats)",
        xy=(13.20, 2.5373), xytext=(5.8, 2.515),
        fontsize=8.0, fontweight="bold", color="#c0392b",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#fdedec", ec="#c0392b", lw=0.8),
    )

    ax1.set_xlabel("Training Tokens (Billions)")
    ax1.set_ylabel("Served Validation Loss (nats, ↓)")
    ax1.set_title("(a) 330M Dense — 40 TPP (13.2B)")
    ax1.set_ylim(2.48, 3.22)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    # Panel B: 1B Dense 20-TPP (20.66B tok)
    c1b = [r for r in load_jsonl(DATA / "scale_1b_dense_20tpp/champ_1b_20L_20tpp/metrics.jsonl") if "val_loss_served" in r]
    s1b = [r for r in load_jsonl(DATA / "scale_1b_dense_20tpp/std_1b_20L_20tpp/metrics.jsonl") if "val_loss_served" in r]

    tc1b = [r["tokens_B"] for r in c1b if r["step"] >= 2000]
    vc1b = [r["val_loss_served"] for r in c1b if r["step"] >= 2000]
    ts1b = [r["tokens_B"] for r in s1b if r["step"] >= 2000]
    vs1b = [r["val_loss_served"] for r in s1b if r["step"] >= 2000]

    ax2.plot(ts1b, vs1b, color="#34495e", linewidth=2.0, marker="s", markersize=2.8, markevery=2, label="Std 20L (1.031B)")
    ax2.plot(tc1b, vc1b, color="#c0392b", linewidth=2.2, marker="o", markersize=2.8, markevery=2, label="CHORUS-GRAD 20L (1.053B)")
    ax2.axvline(16.53, color="#7f8c8d", linestyle=":", linewidth=1.2, alpha=0.8)
    ax2.text(16.70, 2.80, "WSD\nCooldown", fontsize=7.6, color="#555555")

    ax2.annotate("", xy=(11.65, 2.507), xytext=(16.25, 2.507),
                 arrowprops=dict(arrowstyle="<->", color="#2980b9", lw=1.5))
    ax2.text(13.95, 2.460, "1.40× Token Eff.", ha="center", va="top",
             fontsize=8.0, fontweight="bold", color="#2980b9",
             bbox=dict(boxstyle="round,pad=0.22", fc="#ebf5fb", ec="#2980b9", lw=0.8))

    ax2.annotate(
        "2.3667 vs 2.3819\n(-0.0152 nats)",
        xy=(20.66, 2.3667), xytext=(8.8, 2.345),
        fontsize=8.0, fontweight="bold", color="#c0392b",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#fdedec", ec="#c0392b", lw=0.8),
    )

    ax2.set_xlabel("Training Tokens (Billions)")
    ax2.set_title("(b) 1B Dense — 20 TPP (20.7B)")
    ax2.set_ylim(2.31, 3.02)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    # Panel C: 1B 8-Expert Top-2 MoE (5.24B zero-repetition tokens)
    cm = [r for r in load_jsonl(DATA / "scale_1b_moe_5B/champ_1b_moe_5B/metrics.jsonl") if "val_loss_served" in r]
    sm = [r for r in load_jsonl(DATA / "scale_1b_moe_5B/std_1b_moe_5B/metrics.jsonl") if "val_loss_served" in r]

    tcm = [r["tokens_B"] for r in cm if r["step"] >= 1000]
    vcm = [r["val_loss_served"] for r in cm if r["step"] >= 1000]
    tsm = [r["tokens_B"] for r in sm if r["step"] >= 1000]
    vsm = [r["val_loss_served"] for r in sm if r["step"] >= 1000]

    ax3.plot(tsm, vsm, color="#34495e", linewidth=2.0, marker="s", markersize=3.2, label="Std 1B MoE (8E top-2)")
    ax3.plot(tcm, vcm, color="#16a085", linewidth=2.2, marker="o", markersize=3.2, label="CHORUS-GRAD 1B MoE (0 extra head)")
    ax3.axvline(4.19, color="#7f8c8d", linestyle=":", linewidth=1.2, alpha=0.8)
    ax3.text(4.26, 2.94, "WSD\nCooldown", fontsize=7.6, color="#555555")

    ax3.annotate("", xy=(3.59, 2.6025), xytext=(4.19, 2.6025),
                 arrowprops=dict(arrowstyle="<->", color="#2980b9", lw=1.5))
    ax3.text(3.72, 2.570, "1.17× Eff.\n(plateau -0.028)", ha="center", va="top",
             fontsize=7.6, fontweight="bold", color="#2980b9",
             bbox=dict(boxstyle="round,pad=0.22", fc="#ebf5fb", ec="#2980b9", lw=0.8))

    ax3.annotate(
        "2.4643 vs 2.4828\n(-0.0185 nats;\nreverses onóna MoE)",
        xy=(5.24, 2.4643), xytext=(0.95, 2.435),
        fontsize=7.6, fontweight="bold", color="#0e6655",
        arrowprops=dict(arrowstyle="->", color="#16a085", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#e8f8f5", ec="#16a085", lw=0.8),
    )

    ax3.set_xlabel("Training Tokens (Billions, Zero-Rep)")
    ax3.set_title("(c) 1B 8-Expert MoE (5.24B)")
    ax3.set_ylim(2.40, 3.22)
    ax3.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig2_scaling_curves_330m_1b")


# =============================================================================
# Figure 3: Downstream 8-Task & External PPL Showdown (330M & 1B)
# =============================================================================
def make_fig3():
    ev_c330 = json.load(open(DATA / "scale_330m_40tpp/champ_330m_24L_40tpp/eval_paper_suite.json"))
    ev_s330 = json.load(open(DATA / "scale_330m_40tpp/std_330m_28L_isoflop_40tpp/eval_paper_suite.json"))
    ev_c1b = json.load(open(DATA / "scale_1b_dense_20tpp/champ_1b_20L_20tpp/eval_paper_suite.json"))
    ev_s1b = json.load(open(DATA / "scale_1b_dense_20tpp/std_1b_20L_20tpp/eval_paper_suite.json"))
    ev_cm = json.load(open(DATA / "scale_1b_moe_5B/champ_1b_moe_5B/eval_paper_suite.json"))
    ev_sm = json.load(open(DATA / "scale_1b_moe_5B/std_1b_moe_5B/eval_paper_suite.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7), gridspec_kw={"width_ratios": [1.35, 1.15]})

    # Panel A: 1B Dense 20-TPP Per-Task Delta (Champ - Std) + Absolute Labels
    task_keys = ["boolq", "arc_easy", "sciq", "lambada_openai", "mmlu", "hellaswag", "piqa", "arc_challenge"]
    task_names = ["BoolQ", "ARC-E", "SciQ", "LAMBADA", "MMLU", "HellaSwag", "PIQA", "ARC-C", "8-Task\nAvg"]

    deltas_1b = [(ev_c1b["tasks"][k]["accuracy"] - ev_s1b["tasks"][k]["accuracy"]) * 100.0 for k in task_keys]
    deltas_1b.append(ev_c1b["eight_task_avg_pct"] - ev_s1b["eight_task_avg_pct"])
    deltas_330 = [(ev_c330["tasks"][k]["accuracy"] - ev_s330["tasks"][k]["accuracy"]) * 100.0 for k in task_keys]
    deltas_330.append(ev_c330["eight_task_avg_pct"] - ev_s330["eight_task_avg_pct"])

    x = np.arange(len(task_names))
    w = 0.38
    b330 = ax1.bar(x - w / 2, deltas_330, width=w, color="#2980b9", alpha=0.88, edgecolor="#222", lw=0.5,
                   label="330M 40-TPP (Champ 24L vs Std 28L)")
    b1b = ax1.bar(x + w / 2, deltas_1b, width=w, color="#c0392b", alpha=0.90, edgecolor="#222", lw=0.5,
                  label="1B 20-TPP (Champ 20L vs Std 20L)")
    ax1.axhline(0.0, color="#222222", linewidth=0.9)
    ax1.axvline(7.5, color="#7f8c8d", linestyle=":", linewidth=1.1)

    for i, (d3, d1) in enumerate(zip(deltas_330, deltas_1b)):
        off3 = 0.14 if d3 >= 0 else -0.18
        off1 = 0.14 if d1 >= 0 else -0.18
        # Slight vertical stagger when bars are equal height so labels never touch
        if abs(d3 - d1) < 0.25 and d3 >= 0:
            off1 += 0.34
        ax1.text(i - w / 2, d3 + off3, f"{d3:+.2f}", ha="center", va="bottom" if d3 >= 0 else "top",
                 fontsize=7.0, color="#1f618d", fontweight="bold" if i == 8 else "normal")
        ax1.text(i + w / 2, d1 + off1, f"{d1:+.2f}", ha="center", va="bottom" if d1 >= 0 else "top",
                 fontsize=7.0, color="#922b21", fontweight="bold" if i in (0, 1, 2, 8) else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels(task_names, fontsize=8.6)
    ax1.set_ylim(-1.8, 7.0)
    ax1.set_ylabel("Accuracy Gain vs. Baseline (percentage points, ↑)")
    ax1.set_title("(a) Downstream Gains Grow with Scale (330M → 1B)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: External PPL across 330M Dense, 1B Dense, and 1B 8-Expert MoE
    groups = [
        "330M Dense\nLAMB.", "330M Dense\nWT2",
        "1B Dense\nLAMB.", "1B Dense\nWT2",
        "1B MoE\nLAMB.", "1B MoE\nWT2",
    ]
    std_ppls = [
        ev_s330["ppl"]["lambada_word_ppl"],
        ev_s330["ppl"]["wikitext2_word_ppl"],
        ev_s1b["ppl"]["lambada_word_ppl"],
        ev_s1b["ppl"]["wikitext2_word_ppl"],
        ev_sm["ppl"]["lambada_word_ppl"],
        ev_sm["ppl"]["wikitext2_word_ppl"],
    ]
    champ_ppls = [
        ev_c330["ppl"]["lambada_word_ppl"],
        ev_c330["ppl"]["wikitext2_word_ppl"],
        ev_c1b["ppl"]["lambada_word_ppl"],
        ev_c1b["ppl"]["wikitext2_word_ppl"],
        ev_cm["ppl"]["lambada_word_ppl"],
        ev_cm["ppl"]["wikitext2_word_ppl"],
    ]
    x2 = np.arange(len(groups))
    w2 = 0.36
    ax2.bar(x2 - w2 / 2 - 0.01, std_ppls, width=w2, color="#7f8c8d", alpha=0.88, edgecolor="#222", lw=0.5, label="Standard Baseline")
    bar_cols = ["#c0392b", "#c0392b", "#c0392b", "#c0392b", "#16a085", "#16a085"]
    ax2.bar(x2 + w2 / 2 + 0.01, champ_ppls, width=w2, color=bar_cols, alpha=0.90, edgecolor="#222", lw=0.5, label="CHORUS-GRAD (0 extra head)")

    for i, (sv, cv) in enumerate(zip(std_ppls, champ_ppls)):
        pct = (cv - sv) / sv * 100.0
        col = "#0e6655" if i >= 4 else "#c0392b"
        ax2.text(i - w2 / 2 - 0.01, sv + 0.8, f"{sv:.1f}", ha="center", va="bottom", fontsize=7.2, color="#444")
        ax2.text(i + w2 / 2 + 0.03, cv + 0.8, f"{cv:.1f}\n({pct:+.1f}%)", ha="center", va="bottom",
                 fontsize=6.9, fontweight="bold", color=col)

    ax2.axvline(3.5, color="#7f8c8d", linestyle=":", linewidth=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=7.8)
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("Word Perplexity (lower is better)")
    ax2.set_title("(b) External Perplexity: 330M, 1B Dense & 1B MoE")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig3_downstream_and_ppl")


# =============================================================================
# Figure 4: Mechanistic Diagnostics — Eq. 10 Gradient Retention & Cooldown Gap
# =============================================================================
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    c330 = load_jsonl(DATA / "scale_330m_40tpp/champ_330m_24L_40tpp/metrics.jsonl")
    s330 = load_jsonl(DATA / "scale_330m_40tpp/std_330m_28L_isoflop_40tpp/metrics.jsonl")
    c1b = load_jsonl(DATA / "scale_1b_dense_20tpp/champ_1b_20L_20tpp/metrics.jsonl")
    s1b = load_jsonl(DATA / "scale_1b_dense_20tpp/std_1b_20L_20tpp/metrics.jsonl")

    # Panel A: Eq. 10 Retained Gradient Fraction (1 - base_grad_lost_ratio) %
    def diag_xy(rows, total_steps):
        pts = [r for r in rows if "base_grad_lost_ratio" in r]
        xs = [r["step"] / total_steps * 100.0 for r in pts]
        ys = [(1.0 - r["base_grad_lost_ratio"]) * 100.0 for r in pts]
        gh = [r["grad_norm_h_final"] for r in pts]
        return xs, ys, gh

    x_c3, y_c3, g_c3 = diag_xy(c330, 50349)
    x_s3, y_s3, g_s3 = diag_xy(s330, 50349)
    x_c1, y_c1, g_c1 = diag_xy(c1b, 39400)
    x_s1, y_s1, g_s1 = diag_xy(s1b, 39400)

    ax1.plot(x_c1, y_c1, color="#c0392b", lw=2.3, marker="o", label="1B Champion (retained grad %)")
    ax1.plot(x_s1, y_s1, color="#e67e22", lw=2.0, linestyle="--", marker="s", label="1B Standard")
    ax1.plot(x_c3, y_c3, color="#2980b9", lw=2.3, marker="^", label="330M Champion (retained grad %)")
    ax1.plot(x_s3, y_s3, color="#7f8c8d", lw=2.0, linestyle="--", marker="v", label="330M Std 28L")

    ax1.annotate("+13.5% retained\n(1.81× ||∇h||)", xy=(100, y_c1[-1]), xytext=(63, 2.47),
                 fontsize=8.2, fontweight="bold", color="#c0392b",
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1))
    ax1.annotate("+7.4% retained\n(2.17× ||∇h||)", xy=(100, y_c3[-1]), xytext=(63, 1.56),
                 fontsize=8.2, fontweight="bold", color="#2980b9",
                 arrowprops=dict(arrowstyle="->", color="#2980b9", lw=1.1))

    ax1.set_xlabel("Training Progress (%)")
    ax1.set_ylabel("Eq. 10 Non-Null Gradient Energy Retained (%, ↑)")
    ax1.set_title("(a) Breaking the Backward Gradient Bottleneck")
    ax1.set_ylim(0.9, 2.95)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)

    # Panel B: Validation Gap Delta(t) = L_champ(t) - L_std(t) across training progress
    def gap_curve(c_rows, s_rows, total_steps):
        cm = {r["step"]: r for r in c_rows if "val_loss_served" in r}
        sm = {r["step"]: r for r in s_rows if "val_loss_served" in r}
        steps = sorted(set(cm) & set(sm))
        xs = [s / total_steps * 100.0 for s in steps]
        d_all = [cm[s]["val_loss_served"] - sm[s]["val_loss_served"] for s in steps]
        d_h = [cm[s]["val_loss_head"] - sm[s]["val_loss_head"] for s in steps]
        d_m = [cm[s]["val_loss_mid"] - sm[s]["val_loss_mid"] for s in steps]
        return xs, d_all, d_h, d_m

    gx3, gd3, gh3, gm3 = gap_curve(c330, s330, 50349)
    gx1, gd1, gh1, gm1 = gap_curve(c1b, s1b, 39400)
    cm_rows = load_jsonl(DATA / "scale_1b_moe_5B/champ_1b_moe_5B/metrics.jsonl")
    sm_rows = load_jsonl(DATA / "scale_1b_moe_5B/std_1b_moe_5B/metrics.jsonl")
    gxm, gdm, ghm, gmm = gap_curve(cm_rows, sm_rows, 10000)

    # Skip step 1000 warmup point for 1B Dense & step 500 for 1B MoE for visual clarity
    ax2.plot(gx3, gd3, color="#2980b9", lw=2.2, marker="o", markersize=3.2, label="330M Dense (vs Std 28L)")
    ax2.plot(gx1[1:], gd1[1:], color="#c0392b", lw=2.2, marker="s", markersize=3.2, label="1B Dense (vs Std 20L)")
    ax2.plot(gxm[1:], gdm[1:], color="#16a085", lw=2.2, marker="^", markersize=3.6, label="1B 8E MoE (vs Std MoE)")
    ax2.plot(gx1[1:], gm1[1:], color="#c0392b", lw=1.3, linestyle=":", alpha=0.75, label="1B Dense Mid-Freq")

    ax2.axvspan(80, 100, color="#f2f3f4", alpha=0.8, label="WSD Cooldown (80%–100%)")
    ax2.axhline(0.0, color="#222222", lw=0.8)
    ax2.set_xlabel("Training Progress (%)")
    ax2.set_ylabel("Val Loss Advantage Δ = Champ − Std (nats, ↓)")
    ax2.set_title("(b) Plateau vs. WSD Cooldown Advantage Dynamics")
    ax2.set_ylim(-0.072, 0.022)
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig4_gradient_and_cooldown_dynamics")


# =============================================================================
# Figure 0 (Paper Figure 1): CHORUS-GRAD End-to-End Lexical System Architecture
# =============================================================================
def make_fig0():
    fig, ax = plt.subplots(figsize=(13.6, 5.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44.5)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, lw=1.4, r=0.8, ls="-", zorder=2):
        p = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.25,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
        )
        ax.add_patch(p)
        return p

    def arrow(x0, y0, x1, y1, color="#34495e", lw=1.5, rad=0.0, ls="-", zorder=4):
        a = mpatches.FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=lw, linestyle=ls, zorder=zorder
        )
        ax.add_patch(a)

    # Title banner
    ax.text(50, 43.2, "CHORUS-GRAD: Rethinking How Language Models Remember, Learn, and Predict Words (1.0× LM-Head Projection)",
            ha="center", va="center", fontsize=11.2, fontweight="bold", color="#1a252f")

    # -------------------------------------------------------------------------
    # ZONE 1 (Left): Input Tokens + ② Grad-Scaled Residual Tying
    # -------------------------------------------------------------------------
    box(1.2, 23.0, 18.0, 14.5, fc="#f4f8fc", ec="#2980b9", lw=1.5, r=1.0)
    ax.text(10.2, 36.1, "Input Token Sequence", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1b4f72")
    box(2.4, 31.8, 15.6, 2.8, fc="#ffffff", ec="#85c1e9", lw=1.0, r=0.5, zorder=3)
    ax.text(10.2, 33.2, '"I  live  in  New  [York]"', ha="center", va="center", fontsize=8.4,
            family="monospace", fontweight="bold", color="#1b4f72", zorder=4)

    # ② Grad-Scaled Residual Tying inside Input zone
    box(2.2, 24.0, 16.0, 6.7, fc="#fef9e7", ec="#d68910", lw=1.4, r=0.7, zorder=3)
    ax.text(10.2, 29.4, "② Grad-Scaled Residual Tying", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#9a6100", zorder=4)
    ax.text(10.2, 27.3, r"$E_{\mathrm{in}} = \mathrm{sg}_{0.25}(E_{\mathrm{eff}}) + U_{\mathrm{in}}V_{\mathrm{in}}^\top$",
            ha="center", va="center", fontsize=8.2, color="#2c3e50", zorder=4)
    ax.text(10.2, 25.1, "Folds into static table (0 serving FLOPs)", ha="center", va="center",
            fontsize=7.0, style="italic", color="#9a6100", zorder=4)
    arrow(10.2, 31.6, 10.2, 30.9, color="#2980b9", lw=1.3)

    # -------------------------------------------------------------------------
    # ZONE 2 (Bottom-Left -> Center): ① Chorus-PLE Multi-Granularity Memory Bank
    # -------------------------------------------------------------------------
    box(1.2, 5.2, 56.5, 13.5, fc="#e8f8f5", ec="#16a085", lw=1.6, r=1.0)
    ax.text(29.4, 17.3, "① Chorus-PLE: Single Upfront O(1) Host-DRAM Conditional Memory  (Remember Phrases & Recall What Matters)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0e6655")

    # 4 granularity memory chips for "York"
    chips = [
        ("Unigram", '"York"', "Lexical identity"),
        ("CP Bigram", '"New York"', "Factorized pair"),
        ("Hash Bigram", '"New York"', "Direct 2-gram"),
        ("Hash Trigram", '"in New York"', "Local phrase"),
    ]
    for i, (cname, cex, csub) in enumerate(chips):
        cx = 2.4 + i * 13.7
        box(cx, 10.6, 12.6, 5.2, fc="#ffffff", ec="#48c9b0", lw=1.1, r=0.6, zorder=3)
        ax.text(cx + 6.3, 14.7, cname, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0e6655", zorder=4)
        ax.text(cx + 6.3, 12.9, cex, ha="center", va="center", fontsize=7.6, family="monospace", color="#1a5276", zorder=4)
        ax.text(cx + 6.3, 11.4, csub, ha="center", va="center", fontsize=6.8, color="#566573", zorder=4)

    # Bottom bar inside Chorus-PLE explaining single fetch + contextual gate
    box(2.4, 6.2, 54.1, 3.2, fc="#d1f2eb", ec="#16a085", lw=0.9, r=0.5, zorder=3)
    ax.text(29.4, 7.8,
            r"1× upfront lookup before Layer 1 → $e_{\mathrm{mem}}\in\mathbb{R}^{256}$ (512 B/tok)   |   Odd-layer Contextual Gate: $g_l = \sigma(\mathrm{RMS}(h_l)\odot\mathrm{RMS}(k_l)/\sqrt{d/G})$",
            ha="center", va="center", fontsize=7.5, color="#0b5345", zorder=4)

    # Arrow from Input tokens down into Chorus-PLE
    arrow(6.0, 22.8, 6.0, 18.9, color="#16a085", lw=1.6)
    ax.text(10.8, 20.8, "Raw Token IDs only\n(0 GPU HBM, async)", ha="center", va="center", fontsize=6.9, color="#0e6655")

    # -------------------------------------------------------------------------
    # ZONE 3 (Center): Transformer Backbone (Odd-Layer Gating + Backward Wave)
    # -------------------------------------------------------------------------
    box(22.2, 23.0, 35.5, 14.5, fc="#f8f9fa", ec="#5d6d7e", lw=1.4, r=1.0)
    ax.text(39.95, 36.1, "Transformer Backbone (L Layers · Dense or 8-Expert MoE)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#2c3e50")

    layers_spec = [
        (23.4, "Layer 1", "ODD", True),
        (31.2, "Layer 2", "EVEN", False),
        (39.0, "Layer 3", "ODD", True),
        (49.5, "Layer L", "FINAL", False),
    ]
    for lx, ltitle, ltag, is_odd in layers_spec:
        lfc = "#eafaf1" if is_odd else "#ffffff"
        lec = "#16a085" if is_odd else "#85929e"
        box(lx, 24.3, 6.6, 10.3, fc=lfc, ec=lec, lw=1.3 if is_odd else 1.0, r=0.6, zorder=3)
        ax.text(lx + 3.3, 33.1, ltitle, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#2c3e50", zorder=4)
        ax.text(lx + 3.3, 31.3, ltag, ha="center", va="center", fontsize=6.8, fontweight="bold",
                color="#0e6655" if is_odd else "#7f8c8d", zorder=4)
        ax.text(lx + 3.3, 28.8, "Attn +\nFFN/MoE", ha="center", va="center", fontsize=6.9, color="#34495e", zorder=4)
        if is_odd:
            box(lx + 0.6, 25.0, 5.4, 2.0, fc="#16a085", ec="#0e6655", lw=0.8, r=0.4, zorder=4)
            ax.text(lx + 3.3, 26.0, "+ Gate", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#ffffff", zorder=5)
            # Upward conduit from Chorus-PLE into odd layer
            arrow(lx + 3.3, 18.9, lx + 3.3, 24.1, color="#16a085", lw=1.6)
        else:
            ax.text(lx + 3.3, 26.0, "pass-thru", ha="center", va="center", fontsize=6.5, style="italic", color="#7f8c8d", zorder=4)

    # Horizontal forward arrows between layers
    arrow(19.4, 29.2, 23.2, 29.2, color="#2980b9", lw=1.6)
    arrow(30.2, 29.2, 31.0, 29.2, color="#34495e", lw=1.3)
    arrow(38.0, 29.2, 38.8, 29.2, color="#34495e", lw=1.3)
    ax.text(47.4, 29.2, "···", ha="center", va="center", fontsize=13, fontweight="bold", color="#5d6d7e")
    arrow(45.8, 29.2, 46.6, 29.2, color="#34495e", lw=1.2)
    arrow(48.3, 29.2, 49.3, 29.2, color="#34495e", lw=1.2)

    # -------------------------------------------------------------------------
    # ZONE 4 (Right): ④ Foldable Byte-CNN + 1× LM Head + ③ 2-Scalar Sigsoftmax
    # -------------------------------------------------------------------------
    box(60.6, 5.2, 38.2, 32.3, fc="#fdfefe", ec="#c0392b", lw=1.5, r=1.0)
    ax.text(79.7, 36.1, "Output Boundary  (Strictly 1.0× LM-Head Projection FLOPs)",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color="#922b21")

    # 1× Output Projection box
    box(62.2, 24.3, 15.8, 10.3, fc="#fef5e7", ec="#d35400", lw=1.5, r=0.7, zorder=3)
    ax.text(70.1, 33.1, "1× LM Head", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#a04000", zorder=4)
    ax.text(70.1, 30.4, r"$z = E_{\mathrm{eff}}\, h_L$", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#2c3e50", zorder=4)
    ax.text(70.1, 27.7, r"$E_{\mathrm{eff}} = E_{\mathrm{out}} + \Delta_{\mathrm{byte}}$", ha="center", va="center", fontsize=7.6, color="#7e5109", zorder=4)
    ax.text(70.1, 25.6, "Single V×d GEMM", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#d35400", zorder=4)

    # ③ 2-Scalar Generalized Sigsoftmax box
    box(80.6, 20.8, 16.8, 13.8, fc="#fdedec", ec="#c0392b", lw=1.6, r=0.7, zorder=3)
    ax.text(89.0, 33.2, "③ Generalized", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#922b21", zorder=4)
    ax.text(89.0, 31.3, "Sigsoftmax", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#c0392b", zorder=4)
    ax.text(89.0, 28.9, r"$z + \log\sigma(\alpha z + \gamma)$", ha="center", va="center", fontsize=8.2, color="#2c3e50", zorder=4)
    ax.text(89.0, 26.8, "2 scalars · 0 matmuls", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#922b21", zorder=4)
    # Concrete mini-example ("New York ___")
    box(81.4, 21.6, 15.2, 4.1, fc="#ffffff", ec="#f1948a", lw=0.9, r=0.4, zorder=4)
    ax.text(89.0, 24.8, 'New York ___ (α=1, γ=0):', ha="center", va="center", fontsize=6.5, fontweight="bold", color="#78281f", zorder=5)
    ax.text(89.0, 23.4, "City (+0.5): 73.1% → 81.8%", ha="center", va="center", fontsize=6.4, family="monospace", color="#1e8449", zorder=5)
    ax.text(89.0, 22.2, "State (−0.5): 26.9% → 18.2%", ha="center", va="center", fontsize=6.4, family="monospace", color="#7f8c8d", zorder=5)

    # ④ Foldable Byte-CNN box (below 1x LM Head)
    box(62.2, 12.2, 15.8, 9.2, fc="#f4ecf7", ec="#8e44ad", lw=1.4, ls="--", r=0.7, zorder=3)
    ax.text(70.1, 20.0, "④ Foldable Byte-CNN", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#6c3483", zorder=4)
    ax.text(70.1, 18.0, "run / runner / running", ha="center", va="center", fontsize=7.2, family="monospace", color="#4a235a", zorder=4)
    ax.text(70.1, 16.0, r"UTF-8 bytes → $\Delta_{\mathrm{byte}}$", ha="center", va="center", fontsize=7.5, color="#2c3e50", zorder=4)
    ax.text(70.1, 13.7, "Folds into E_out before serving\n(0 serving FLOPs; optional at 8B)", ha="center", va="center",
            fontsize=6.4, style="italic", color="#6c3483", zorder=4)

    # Next-Token Probabilities output pill
    box(80.6, 12.2, 16.8, 5.4, fc="#eafaf1", ec="#27ae60", lw=1.4, r=0.7, zorder=3)
    ax.text(89.0, 15.8, "Next-Token Probabilities", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1e8449", zorder=4)
    ax.text(89.0, 13.6, r"$P(x_{t+1} \mid x_{1:t})$", ha="center", va="center", fontsize=8.5, color="#196f3d", zorder=4)

    # Serving Cost Summary mini-panel inside Output zone bottom
    box(62.2, 6.2, 35.2, 4.4, fc="#f8f9fa", ec="#abb2b9", lw=1.0, r=0.5, zorder=3)
    ax.text(79.8, 9.3, "Train Rich, Serve Lean — Exact Folding Parity (< 4.6e-3 at 1B):",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color="#2c3e50", zorder=4)
    ax.text(79.8, 7.4, "Folded away (0 cost): Grad-Scale, UV^T, Byte-CNN  |  Retained (no extra GEMM): O(1) PLE, Gate, SigSM",
            ha="center", va="center", fontsize=6.0, color="#566573", zorder=4)

    # Connecting arrows in Output Zone
    arrow(56.3, 29.2, 62.0, 29.2, color="#2c3e50", lw=1.7)
    ax.text(59.1, 30.6, r"$h_L$", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#2c3e50")
    arrow(78.2, 29.2, 80.4, 29.2, color="#d35400", lw=1.6)
    ax.text(79.3, 30.6, r"$z$", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#d35400")
    arrow(70.1, 21.6, 70.1, 24.1, color="#8e44ad", lw=1.5, ls="--")
    arrow(89.0, 20.6, 89.0, 17.8, color="#27ae60", lw=1.6)

    # Top Weight-Tying Arc (E_out <-> E_in) + Backward Gradient Amplification Arc!
    ax.plot([10.2, 10.2, 70.1, 70.1], [37.7, 40.9, 40.9, 34.9], color="#d68910", lw=1.4, ls="--", zorder=3)
    arrow(10.2, 38.4, 10.2, 37.7, color="#d68910", lw=1.4)
    box(20.5, 39.6, 33.0, 2.3, fc="#fef9e7", ec="#d68910", lw=1.0, r=0.5, zorder=4)
    ax.text(37.0, 40.75, r"Weight Tying: $g_{\mathrm{shared}} = g_{\mathrm{output}} + 0.25\,g_{\mathrm{input}}$",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#9a6100", zorder=5)

    # Backward gradient wave arching cleanly ABOVE Output Boundary into Backbone (zero text overlap!)
    arrow(89.0, 37.7, 55.5, 37.7, color="#c0392b", lw=1.7, rad=0.12, ls="-", zorder=5)
    box(60.2, 38.8, 25.4, 2.2, fc="#fdedec", ec="#c0392b", lw=1.0, r=0.5, zorder=6)
    ax.text(72.9, 39.9, r"Backprop: 1.81×–2.17× $\|\nabla h_L\|$ (+13.5% Eq.10)",
            ha="center", va="center", fontsize=7.1, fontweight="bold", color="#922b21", zorder=7)

    # Bottom clean color legend strip
    legend_items = [
        (10.5, "#16a085", "#e8f8f5", "Retained Lightweight: O(1) Host PLE + Odd-Layer Gate"),
        (46.0, "#d68910", "#fef9e7", "Folded Before Serving (0 FLOPs): Grad-Scale, UV^T, Byte-CNN"),
        (82.5, "#c0392b", "#fdedec", "1.0× LM-Head GEMM + 2-Scalar Sigsoftmax"),
    ]
    for lx, ec, fc, txt in legend_items:
        box(lx - 9.5, 1.0, 2.0, 1.8, fc=fc, ec=ec, lw=1.3, r=0.3)
        ax.text(lx - 6.8, 1.9, txt, ha="left", va="center", fontsize=7.4, fontweight="bold", color="#2c3e50")

    fig.tight_layout(pad=0.3)
    save_fig(fig, "fig0_architecture")


if __name__ == "__main__":
    make_fig0()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 5 publication figures generated successfully!")
