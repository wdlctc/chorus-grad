# CHORUS-GRAD: Escaping the Vocabulary Bottleneck at Zero LM-Head Overhead

> **Multi-Granularity Conditional Memory and Gradient-Balanced Unembeddings**  
> Strictly **`1.0×` LM-head inference FLOPs** · Validated across **142M Dense/MoE**, **330M Dense (40 TPP)**, **1B Dense (20 TPP)**, and **1B 8-Expert Top-2 MoE (5.24B zero-repetition tokens)**.

[![Paper](https://img.shields.io/badge/LaTeX-paper%2Fmain.tex-b31b1b.svg)](paper/main.tex)
[![Bundle](https://img.shields.io/badge/arXiv-chorus__grad__arxiv.zip-2980b9.svg)](paper/chorus_grad_arxiv.zip)
[![Inference](https://img.shields.io/badge/LM--Head%20FLOPs-1.0x%20(Zero%20Overhead)-16a085.svg)](#architecture)

---

## Overview

Autoregressive language models pass every token through a single narrow tied vocabulary matrix $E \in \mathbb{R}^{V \times d}$, creating a **Dual Vocabulary Bottleneck**:
1. **Forward Softmax Bottleneck** (*Yang et al., 2018; Luo et al., 2026*): output log-probabilities are rank-limited ($\operatorname{rank} \le d \ll V$), while input embeddings starve early layers of local lexical/$n$-gram capacity.
2. **Backward Null-Space Gradient Bottleneck** (*Godey & Artzi, 2026; Lopardo et al., 2026*): projecting logit gradients through $E^\top$ annihilates $\sim 98.6\%$ of gradient energy in $\ker(E^\top)$, while weight tying entangles dense output gradients with sparse input lookups.

After exposing the **Offloading Trap** in training-only wide auxiliary heads on natural language (where the base head coasts on the plateau and collapses by `+0.30 nats` upon cooldown annealing), we introduce **`CHORUS-GRAD`**, uniting four orthogonal mechanisms with **zero extra LM-head matrix multiplications at serving**:

1. **`Chorus-PLE` (Multi-Granularity Conditional Memory)**: Single upfront $O(1)$ host-DRAM/NVMe-offloadable fetch combining Unigram, CP-factorized Bigram, and multi-head prime-hashed 2/3-grams, injected at odd Transformer layers via basis-level contextual RMS gating (`0` GPU HBM overhead, orthogonal to MoE routing).
2. **`Gradient-Scaled Residual Tying`**: Decouples input/output gradient scales via $E_{\text{in}} = \operatorname{sg}_\lambda(E_{\text{eff}}) + U_{\text{in}}V_{\text{in}}^\top$ ($\lambda=0.25$) and folds algebraically into a static input table before deployment.
3. **`Generalized Sigsoftmax` (2 Scalars)**: $\log p_v = z_v + \log\sigma(\alpha z_v + \gamma) - \log Z$ lifts output rank and amplifies backward $\|\nabla h_{\text{final}}\|$ by $1.81\times\text{–}2.17\times$ with **2 parameters and 0 extra matmuls**—beating a +2-layer deeper baseline on its own.
4. **`Foldable Byte-CNN` Morphological Prior**: Lightweight UTF-8 byte-level prior folded algebraically into $E_{\text{out}}$ before serving (`max |Δ logit| < 4.6e-3`, `train_only_extra = 0`).

---

## Headline Scaling Results (330M Dense, 1B Dense & 1B 8-Expert MoE)

![Scaling Curves across 330M Dense, 1B Dense, and 1B 8-Expert MoE](paper/figures/fig2_scaling_curves_330m_1b.png)

| Scale / Budget | Model | Layers / Params | Val Loss (↓) | LAMBADA PPL (↓) | WikiText-2 PPL (↓) | 8-Task Avg (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **330M Dense** (40 TPP, `13.2B`) | Std 28L Iso-FLOP | 28L / `376.4M` act. | `2.5535` | `30.41` | `42.44` | `52.97%` |
| | **🏆 `CHORUS-GRAD` 24L** | **24L / `349.0M` act.** | **`2.5373`** (`-0.0162`) | **`26.71`** (`-12.2%`) | **`40.71`** (`-4.1%`) | **`53.70%`** (`+0.73 pp`) |
| **1B Dense** (20 TPP, `20.7B`) | Std 20L | 20L / `1.031B` act. | `2.3819` | `17.58` | `31.05` | `56.89%` |
| | **🏆 `CHORUS-GRAD` 20L** | **20L / `1.053B` act.** | **`2.3667`** (`-0.0152`) | **`15.71`** (`-10.6%`) | **`30.90`** (`-0.5%`) | **`58.51%`** (`+1.62 pp`, **7/8 wins**)\* |
| **1B 8E MoE** (`5.24B` 0-rep) | Std 1B MoE (8E top-2) | 20L / `3.06B` tot. | `2.4828` | `23.99` | `37.52` | `54.84%`† |
| | **🏆 `CHORUS-GRAD` 1B MoE** | **20L / `3.08B` tot.** | **`2.4643`** (`-0.0185`) | **`21.84`** (`-9.0%`) | **`35.73`** (`-4.8%`) | **7/8 wins** (`+0.90 pp` 7-task†) |

- \*At **1B Dense (20 TPP)**, `CHORUS-GRAD` (`58.51%`) surpasses 40-TPP *onóna* (`58.08%`) using **half the training tokens** and **zero extra LM-head FLOPs**.
- †At **1B 8-Expert MoE (`5.24B` zero-rep)**, `CHORUS-GRAD` completely overturns *onóna*'s `+0.027`-nat MoE regression, winning **7 of 8 tasks** (`54.97%` vs. `54.07%` across all 7 multi-choice/generative benchmarks; binary BoolQ `52.63%` vs. `60.24%` brings the raw 8-task mean to `54.67%` vs. `54.84%`).
- At **142M 8-Expert MoE (`1.05B`)**, `CHORUS-GRAD` gains **`-0.0352 nats`** (`2.9244` vs. `2.9596`), **`-15.4%`** LAMBADA PPL, **`-7.5%`** WikiText-2 PPL, and **`+0.99 pp`** 8-task accuracy (`46.42%` vs. `45.43%`).

![Downstream Accuracy Gains and External Perplexity](paper/figures/fig3_downstream_and_ppl.png)

---

## Repository Layout

```text
.
├── src/
│   ├── model.py              # Decoder-only Transformer (Dense & 8-Expert MoE w/ drop-free eval)
│   ├── embeddings.py         # Chorus-PLE, Gemma-4 PLE, DeepSeek Engram, Foldable Byte-CNN
│   ├── heads.py              # Grad-Tied Residual, Generalized Sigsoftmax, Wide-Head baselines
│   ├── diagnostics.py        # Exact Godey & Artzi Eq. 10 null-space QR gradient diagnostics
│   ├── codebooks.py          # Product-Wide Residual (PWR) & Balanced HSM codebooks
│   └── data.py               # ClimbMix memmap & SpamLang synthetic benchmark loader
├── train_pretrain.py         # DDP & FSDP FULL_SHARD pretraining + algebraic serving fold export
├── train_spamlang.py         # Phase 0 SpamLang (V=65,536) gradient-bottleneck litmus test
├── eval_paper_suite.py       # Exact arXiv:2611.10556v2 8-task + WT2/LAMBADA PPL evaluation
├── scripts/                  # Launch scripts for 142M, 330M 40-TPP, 1B Dense, and 1B MoE FSDP
├── tests/test_all.py         # Unit tests + exact algebraic folding parity verification
├── assets/gpt2_vocab_bytes.pt# Precomputed GPT-2 UTF-8 token byte table (V=50,304)
└── paper/
    ├── main.tex              # Complete camera-ready LaTeX manuscript
    ├── references.bib        # Verified BibTeX bibliography
    ├── figures/              # Publication PDF + 300-DPI PNG figures
    ├── generate_figures.py   # Reproduces all 4 paper figures directly from paper/data/runs/
    ├── data/runs/            # Verified H100 metrics.jsonl & eval_paper_suite.json logs
    └── chorus_grad_arxiv.zip # Ready-to-upload Overleaf / arXiv bundle
```

---

## Quick Start

```bash
# 1. Verify installation, MoE routing & exact zero-overhead folding parity
python3 tests/test_all.py

# 2. Reproduce all 4 publication figures from cached H100 logs
python3 paper/generate_figures.py

# 3. Run 142M 8-GPU ablation suite (1.05B tokens)
bash scripts/run_142m_ablation_8gpu.sh

# 4. Run 330M Dense 40-TPP (13.2B tokens) or 1B Dense 20-TPP (20.7B tokens) on 4+4 H100 DDP
bash scripts/run_330m_40tpp_ddp.sh
bash scripts/run_1b_dense_20tpp_ddp.sh

# 5. Run 1B 8-Expert Top-2 MoE (5.24B zero-rep tokens) on 4+4 H100 FSDP
bash scripts/run_1b_moe_head2head_ddp.sh

# 6. Evaluate folded zero-overhead serving checkpoint
python3 eval_paper_suite.py \
  --ckpt runs/scale_1b_dense_20tpp/champ_1b_20L_20tpp/served_model_zero_overhead.pt \
  --out  runs/scale_1b_dense_20tpp/champ_1b_20L_20tpp/eval_paper_suite.json
```

---

## Citation

```bibtex
@article{luo2026chorusgrad,
  title   = {Escaping the Vocabulary Bottleneck at Zero LM-Head Overhead: Multi-Granularity Conditional Memory and Gradient-Balanced Unembeddings},
  author  = {Cheng Luo},
  year    = {2026},
  note    = {Preprint}
}
```
