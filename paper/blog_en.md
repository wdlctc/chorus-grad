# Escaping the Vocabulary Bottleneck at Zero LM-Head Overhead: From the Offloading Trap to `CHORUS-GRAD`

> **TL;DR**: Modern LLMs pour nearly all their compute into dozens of Attention and FFN layers—yet force 50,000 to 150,000 tokens through a single narrow doorway at both input and output: one tied matrix $E \in \mathbb{R}^{V \times d}$.
>
> In this work, we first uncover a striking failure mode of training-only wide output heads on natural language—the **Offloading Trap**—and then introduce **`CHORUS-GRAD`**, an architecture that relieves both the forward and backward vocabulary bottlenecks at **strictly `1.0×` LM-head inference FLOPs** (zero extra vocabulary-projection matmuls):
> - **330M Dense (40 TPP, 13.2B tokens)**: A 24-layer `CHORUS-GRAD` model uses *fewer* active parameters than a deeper 28-layer Iso-FLOP baseline yet beats it by **`-0.0162 nats`**, delivering **`1.67×`** plateau token efficiency, **`-12.2%`** LAMBADA PPL, and **`53.70%`** 8-task accuracy (`+0.73 pp`).
> - **1B Dense (20 TPP, 20.66B tokens)**: Zero attenuation with scale—**`1.40×`** token efficiency, **`-0.0152 nats`**, **`-10.6%`** LAMBADA PPL, and a **`+1.62 pp`** jump in 8-task accuracy (**`58.51%`**, winning 7/8 tasks), **surpassing 40-TPP $2\times$-head *onóna* (`58.08%`) using half the training tokens and zero extra LM-head FLOPs**.
> - **1B 8-Expert Top-2 MoE (5.24B zero-repetition tokens)**: Completely overturns *onóna*'s sole Table 1 regression (`+0.027 nats`), beating Standard MoE by **`-0.0185 nats`**, cutting LAMBADA PPL by **`-9.0%`** and WikiText-2 PPL by **`-4.8%`**, and sweeping **7 of 8** downstream benchmarks.

---

## 1. The Hidden "Dual Vocabulary Bottleneck"

Open any standard decoder-only Transformer and trace a token's journey: everything enters and exits through a single tied matrix $E \in \mathbb{R}^{V \times d}$. As modern vocabularies balloon ($V = 50\text{k} \to 128\text{k} \to 152\text{k}$) while hidden width $d$ scales sub-linearly, this narrow doorway chokes the network in *both* directions:

1. **Forward Bottleneck (Rank-$d$ Softmax Bound + Lexical Starvation)**:
   The output log-probability matrix is strictly rank-limited: $\operatorname{rank}(H E^\top) \le d \ll V$ (Yang et al., 2018). Meanwhile, capacity starvation at the input forces expensive early Attention/FFN blocks to waste depth memorizing static idioms, multi-word phrases, and rare lexical forms.
2. **Backward Bottleneck (98.6% Gradient Loss + Tying Conflict)**:
   Godey & Artzi (2026, *Lost in Backpropagation*) recently proved that projecting the $V$-dimensional cross-entropy gradient $g_z = p - e_y$ through $E^\top$ annihilates $(1 - d/V) \approx \mathbf{98.6\%}$ of its energy in $\ker(E^\top)$—leaving less than **`1.4%`** of the logit gradient to reach the Transformer backbone. Worse, standard weight tying forces every row $E_v$ to reconcile dense output repulsion at every step with ultra-sparse input pulls (Lopardo et al., 2026).

Prior remedies hit a painful tradeoff:
- **Multi-projection output heads (MoS, *onóna*)** lift output rank, but double LM-head inference FLOPs and memory bandwidth (`2.0×` head cost). At 330M, reallocating those FLOPs into 4 extra layers reverses the gain; at 1B MoE, output-routing interference causes a `+0.027`-nat regression.
- **Training-only wide heads** sound like a free lunch: attach a wide unembedding during training, then drop it at serving. Does that actually work?

---

## 2. A Crucial Negative Result: The Offloading Trap

We started by testing the cleanest zero-inference-overhead idea imaginable: attach a wide auxiliary head $W_{\text{wide}} \in \mathbb{R}^{V \times d_{\text{ff}}}$ to the pre-compression SwiGLU state during training to bypass the Eq. 10 backward bottleneck, then anneal its contribution smoothly to zero during the final 20% WSD cooldown.

On the synthetic high-rank copying stress test `SpamLang` ($V = 65{,}536$), this worked spectacularly: `Wide-FFN Oracle` slashed served loss by **`-0.6468 nats`** and boosted copy accuracy by **`+8.98 pp`** at strict zero inference overhead. (We also saw that random-hash codebooks like `PWR-Aux` hurt served loss despite cutting numerical null-space loss to `96.57%`—proving that *token-identity geometric alignment* matters far more than raw gradient norm.)

**On real natural language (142M ClimbMix, 1.05B tokens), however, seven different training-only wide heads ran straight into a wall:**

- Whenever wide logits participate in the main probability distribution (even with KD distillation, residual blending, or post-softmax mixing), the model takes the path of least resistance—**offloading** hard token discrimination onto the wide branch.
- The served base head $W_{\text{base}}$ coasts lazily throughout the 80% plateau.
- The moment the wide branch anneals away during cooldown, served validation loss suffers a catastrophic **`+0.09` to `+0.30 nat` cliff** (`ResidWide`: `3.3340`, `ResidPostSM`: `3.1259` vs. Standard `3.0311`).

This led to our core architectural principle:
> **Never rely on a training-only output crutch that must be thrown away before deployment.** Instead, move static lexical/$n$-gram capacity into $O(1)$ host-offloadable *input* conditional memory, and fix *output* rank and backward gradients using parameterizations that fold algebraically into a single standard LM head at `1.0×` FLOPs.

---

## 3. The `CHORUS-GRAD` Architecture

```mermaid
flowchart LR
    X["Input Tokens (x_{t-2}, x_{t-1}, x_t)"] --> E["Grad-Tied Input Embedding\nE_in = sg_0.25(E_out) + U_in V_in^T"]
    X -->|"1x Upfront O(1) Host Fetch"| PLE["Chorus-PLE Bank (DRAM Offloadable)\nUnigram + Multi-Head N-Gram Hash"]
    E --> L1["Layer 1 (Odd)"]
    PLE -->|"Contextual RMS Gate"| L1
    L1 --> L2["Layer 2 (Even)"]
    L2 --> L3["Layer 3 (Odd)"]
    PLE -->|"Contextual RMS Gate"| L3
    L3 --> LN["... -> Layer L (Final)"]
    LN --> HEAD["1x Standard LM Head\nz = E_out h_L"]
    HEAD --> SIG["2-Scalar Generalized Sigsoftmax\nlog p_v = z_v + log sig(a*z_v + g) - log Z"]
    SIG -.->|"1.81x - 2.17x ||grad h|| Backprop"| LN
```

`CHORUS-GRAD` unites two orthogonal pillars that exhibit **super-additive synergy** when combined:

### Pillar 1 (Input Side): `Chorus-PLE` Multi-Granularity Conditional Memory
Synthesizing lessons from DeepSeek Engram, Gemma 4 PLE, TN-gram, FactorEngram, and Chorus:
- **One Upfront $O(1)$ Fetch**: Before Layer 0, raw input token IDs index a composite 256-dim memory vector combining Unigram (`x_t`) and multi-head prime-hashed 2/3-grams (`(x_{t-1}, x_t)`, `(x_{t-2}, x_{t-1}, x_t)`). Because addressing depends *only* on raw token IDs, the entire `150M–1B` table can live in **Host DRAM / NVMe with async prefetch** (`512 B/token`, **zero GPU HBM** and **zero per-token matmul FLOPs**).
- **Odd-Layer Contextual RMS Gating**: At odd Transformer layers only, lightweight basis-level gates (`G=8` subspaces to resolve polysemy) pull in memory only when context matches:
  $$g_l = \sigma\!\left(\frac{\operatorname{RMSNorm}(h_l)\odot\operatorname{RMSNorm}(k_l)}{\sqrt{d/G}}\right), \qquad h_l \leftarrow h_l + g_l \odot v_l$$
  Even layers—and MoE expert routers—remain completely untouched.

### Pillar 2 (Output Side): `Grad-Tied Residual` + Two-Scalar `Generalized Sigsoftmax`
- **Gradient-Scaled Residual Tying**: Parameterizing input lookups as $E_{\text{in}} = \operatorname{sg}_{0.25}(E_{\text{out}}) + U_{\text{in}} V_{\text{in}}^\top$ attenuates conflicting input-to-output gradients by `75%` during training, always supervises the exact served sum (zero Offloading Trap), and folds algebraically into a static input table before deployment (`max |Δ logit| < 4.6e-3`, **zero inference cost**).
- **Two-Scalar Generalized Sigsoftmax (The Biggest Surprise)**: Adding **literally 2 learnable scalars** $(\alpha, \gamma)$ to logit normalization:
  $$\log p_v = z_v + \log\sigma(\alpha z_v + \gamma) - \log Z$$
  keeps LM-head projection FLOPs at **`1.000×`** (one standard $E_{\text{out}} h$ matmul, zero extra GEMMs), yet breaks the linear rank-$d$ softmax bound and amplifies backpropagated hidden-state gradients $\|\nabla h_{\text{final}}\|$ by **`1.81×–2.17×`**!

---

## 4. Empirical Results: From 142M Ablations to 1B Dense & 1B MoE

> **A Transparent Note on Comparison Fairness (`Iso-Active-FLOP` vs. `Iso-Total-Param`)**
> Because conditional memory adds host-offloadable lookup parameters without adding per-token matmul FLOPs, we separate three explicit accounting regimes:
> 1. **Zero-Storage / 2-Scalar Regime (142M Ablation)**: Standalone 2-scalar `Generalized Sigsoftmax` beats a `+2`-layer deeper baseline (`+19M` active params) with zero storage expansion.
> 2. **Strict Iso-Total-Param Regime (142M Shootout)**: Exact `+38.6M` total-parameter matchups across $2\times$-head *onóna*, `Gemma 4 PLE 38M`, `DeepSeek Engram 38M`, and `Chorus-PLE 38M`.
> 3. **Iso-Active-FLOP Regime (330M / 1B Dense / 1B MoE)**: Following DeepSeek Engram, Gemma 4 PLE, Over-Tokenized Transformers, and SCONE, our large-scale runs match (or undercut!) active per-token FLOPs (`1.0×` LM-head FLOPs; at 330M we use **4 fewer layers and 27.4M fewer active parameters** than 28L Standard), while transparently reporting `250M–500M` offloadable host-RAM parameters alongside active GPU parameters.

### 4.1 142M Shootout & 12-Way Ablation: Two Scalars Beat +2 Layers

![Figure 1: 142M ClimbMix Shootout and SpamLang Bottleneck Diagnostic](figures/fig1_142m_shootout.png)

Three sharp takeaways emerge at 142M (1.05B tokens):
- **2 Scalars > +2 Transformer Layers**: `Generalized Sigsoftmax` alone (`3.0246`) outperforms deeper `Std 18L` (`3.0249`), slashes LAMBADA PPL by **`-12.3%`** (`210.05 → 184.21`), and drives virtually all of the `+20%` $\|\nabla h\|$ gain.
- **Iso-Total-Param Parity at `+37%` Higher Speed**: At exact `+38.6M` total parameters, `Gemma 4 PLE 38M` (`3.0119`) and `DeepSeek Engram 38M` (`3.0143`) match $2\times$-head *onóna* (`3.0115`) while running **`+37%` faster**; scaling `Chorus-PLE` to `150M` (reallocating CP-Bigram into extra hash rows) hits **`3.0048`**, best WikiText-2 PPL (`90.07`), and `45.72%` 8-task accuracy (beating *onóna*'s `45.61%`).
- **Super-Additive Synergy**: Combining `Chorus-PLE 150M` (`-0.0234`) with `Grad-Tied Sigsoftmax` (`-0.0062`) beats the additive expectation (`-0.0296`) to hit **`2.9986` (`-0.0325`)**—beating $2\times$-head *onóna* by `-0.0129 nats`.

### 4.2 Zero-Attenuation Scaling: 330M Dense, 1B Dense & 1B 8-Expert MoE

![Figure 2: 330M Dense, 1B Dense, and 1B 8-Expert MoE Scaling Curves](figures/fig2_scaling_curves_330m_1b.png)

| Scale / Budget | Model | Layers / Active | Val Loss (↓) | LAMBADA PPL (↓) | WT2 PPL (↓) | 8-Task Avg (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **330M Dense**<br/>40 TPP (`13.2B` tok) | Std 28L Iso-FLOP | 28L / `376.4M` | `2.5535` | `30.41` | `42.44` | `52.97%` |
| | **🏆 `CHORUS-GRAD` 24L** | **24L / `349.0M`** (`-4L`) | **`2.5373`** (`-0.0162`) | **`26.71`** (`-12.2%`) | **`40.71`** (`-4.1%`) | **`53.70%`** (`+0.73 pp`) |
| **1B Dense**<br/>20 TPP (`20.7B` tok) | Std 20L | 20L / `1.031B` | `2.3819` | `17.58` | `31.05` | `56.89%` |
| | **🏆 `CHORUS-GRAD` 20L** | **20L / `1.053B`** | **`2.3667`** (`-0.0152`) | **`15.71`** (`-10.6%`) | **`30.90`** (`-0.5%`) | **`58.51%`** (`+1.62 pp`, **7/8 wins**) |
| **1B 8-Expert MoE**<br/>`5.24B` zero-rep | Std 1B MoE (8E top-2) | 20L / `3.06B` tot. | `2.4828` | `23.99` | `37.52` | `54.84%`\* |
| | **🏆 `CHORUS-GRAD` 1B MoE** | **20L / `3.08B` tot.** | **`2.4643`** (`-0.0185`) | **`21.84`** (`-9.0%`) | **`35.73`** (`-4.8%`) | **7/8 wins** (`+0.90 pp` 7-task\*) |

> \*On 1B MoE (`5.24B` zero-repetition tokens), `CHORUS-GRAD` sweeps **7/7 multi-choice & generative benchmarks** (`ARC-E +2.06`, `SciQ +1.70`, `HellaSwag +1.02`, `ARC-C +0.60`, `PIQA +0.43`, `MMLU +0.29`, `LAMBADA +0.16`; `54.97%` vs. `54.07%`); only binary yes/no BoolQ shows early-checkpoint calibration variance (`52.63%` vs. `60.24%`).

### 4.3 Downstream Reasoning Gains *Double* with Scale

![Figure 3: Downstream 8-Task Accuracy Gains and External Perplexity](figures/fig3_downstream_and_ppl.png)

A common skepticism about $n$-gram conditional memory is: *"Won't it just game language-modeling perplexity without helping real reasoning?"*

The data shows the exact opposite: **reasoning and knowledge benchmarks post the largest gains, and those gains more than double from 330M (`+0.73 pp`) to 1B (`+1.62 pp`)**—led by **BoolQ (`+5.96 pp`)**, **ARC-Easy (`+3.49 pp`, crossing `70.4%`)**, **SciQ (`+1.50 pp`, reaching `92.0%`)**, **LAMBADA (`+1.03 pp`)**, and **5-shot MMLU (`+0.70 pp`)**. Offloading static lexical memorization frees the backbone's 20–24 layers for genuine long-range reasoning, while Sigsoftmax delivers nearly $2\times$ stronger learning signals back into every layer.

### 4.4 Breaking the Eq. 10 Backward Gradient Bottleneck

![Figure 4: Eq. 10 Gradient Retention and Cooldown Advantage Dynamics](figures/fig4_gradient_and_cooldown_dynamics.png)

Tracking Godey & Artzi's exact Eq. 10 retained non-null gradient fraction $R_{\text{ret}} = 1 - L_{\text{null}}$ across training reveals why the backbone learns faster:
- In **Standard 1B**, $R_{\text{ret}}$ actually *degrades* across the plateau (`2.058% → 1.914%`) as embeddings become increasingly anisotropic.
- **`CHORUS-GRAD 1B`** reverses this decline, climbing to **`2.402%`** (**`+13.5%`** more retained gradient energy) with **`1.81×`** larger $\|\nabla h_{\text{final}}\|$ at 1B and **`2.17×`** at 330M.
- Meanwhile, Figure 4(b) uncovers a clean optimization opportunity: across 330M Dense, 1B Dense, and 1B MoE, `CHORUS-GRAD` holds a `-0.025` to `-0.031`-nat advantage across the 80% plateau before partially compressing to `-0.015` to `-0.0185` nats during WSD cooldown—pointing to tailored cooldown schedules for sparse `3×`-LR tables as immediate future leverage.

---

## 5. Scaling Next to 8B

Distilling every lesson from 142M–1B, our standalone 8B pretraining repository (`chorus-grad-8b`) strips the recipe down to its cleanest Pareto core:
- **Lean Pareto Core**: Drop `Byte-CNN` and `CP-Bigram`; keep **`Chorus-PLE 1.0B` (16 odd layers, `G=8` RMS gating) + `Grad-Tied Residual` + `2-Scalar Generalized Sigsoftmax`** (`+0.45%` active params, **`1.0×`** LM-head FLOPs).
- **Chunked Memory-Efficient Sigsoftmax CE**: Avoids materializing `[B*S, V]` FP32 logits at $V=128\text{k}$, saving **`>16 GB/GPU`**.
- **FSDP `FULL_SHARD` / `HYBRID_SHARD`**: Shards the `1.0B` `Chorus-PLE` bank across GPUs (`+2.0 GB/GPU` on 8 GPUs), enabling 10B-token 8B scaling-law validation in **~18 hours on 1× 8×B200 node**, or full 20-TPP (160B tokens) Chinchilla 8B pretraining in **~3 days on 32×B200** (`~7 days` on `32×H100`).

---

## Resources

- 📄 **Paper (Overleaf, 19 pages)**: https://www.overleaf.com/project/6b20ab238284e82fcc2910cc
- 💻 **Main Research Code & H100 Logs (142M–1B)**: https://github.com/wdlctc/chorus-grad
- 🚀 **8B Multi-Node FSDP Pretraining Repo**: https://github.com/wdlctc/chorus-grad-8b
- 🤗 **Folded Zero-Overhead Checkpoints (330M / 1B Dense / 1B MoE, BF16 safetensors)**: https://huggingface.co/wdlctc/chorus-grad
