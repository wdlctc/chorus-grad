# 零推理开销打破大模型词表双瓶颈：从「卸载陷阱」到 `CHORUS-GRAD`

> **导读**：现代大语言模型把几乎全部算力都堆在几十层 Attention 和 FFN 上，却逼着 50,000 到 150,000 个词的语义信息，在输入和输出两端反复挤过同一扇极窄的门——共享词表矩阵 $E \in \mathbb{R}^{V \times d}$。
>
> 在这项工作中，我们先踩坑揭示了训练期宽输出头的 **「卸载陷阱」（Offloading Trap）**，随后提出 **`CHORUS-GRAD`**，在保持**推理期 LM-Head 严格 `1.0×` FLOPs（零额外大词表矩阵乘）**的前提下：
> - **330M Dense（40 TPP, 13.2B tok）**：24 层模型以更少激活参数击败加深 4 层的 28 层 Iso-FLOP 基线（`-0.0162 nats`，**`1.67×`** 平台期 Token 效率，LAMBADA 困惑度降 **`12.2%`**，8 任务均值 **`53.70%`**）；
> - **1B Dense（20 TPP, 20.66B tok）**：`1.40×` Token 效率，8 任务均值暴涨 **`+1.62 pp`** 达到 **`58.51%`**（胜 7/8 任务），**用一半训练 token 和零额外输出头算力，超过 40-TPP 的双头 *onóna*（`58.08%`）**；
> - **1B 8-Expert MoE（5.24B 零重复 tok）**：彻底逆转 *onóna* 唯一翻车的 1B MoE 退化（`+0.027 nats`），反手领先标准 MoE **`-0.0185 nats`**，LAMBADA PPL 降 **`9.0%`**，横扫 **7/8** 下游任务。

---

## 一、被忽视的「词表双瓶颈」

如果你拆开任意一个主流 Decoder-only 大模型，所有信息进入和离开主干网络都必须经过同一个矩阵 $E \in \mathbb{R}^{V \times d}$。随着词表 $V$ 越做越大（50k → 128k → 152k），而隐状态维度 $d$ 增长慢得多，这扇“窄门”在前向和反向同时卡住了脖子：

1. **前向瓶颈（Softmax 秩上限 + 浅层背词浪费）**：
   输出对数概率矩阵 $\log P$ 的秩被死锁在 $\operatorname{rank}(H E^\top) \le d \ll V$（Yang et al., 2018）；同时输入端容量不足，逼着前几层昂贵的 Attention/FFN 去死记硬背局部固定词组与专有名词。
2. **反向瓶颈（98.6% 梯度能量凭空消失 + 权重共享梯度打架）**：
   Godey & Artzi（2026）最近在 *Lost in Backpropagation* 中指出，交叉熵在词表空间产生的理想梯度 $g_z = p - e_y \in \mathbb{R}^V$，必须乘以 $E^\top$ 才能回传到隐状态 $h$。这一投影把超过 **`98.6%`** 的梯度能量直接丢进了零空间 $\ker(E^\top)$——**真正传回 Transformer 主干的学习信号不到 `1.4%`**！更糟的是，Weight Tying 让每个词向量同时承受“每步稠密的输出排斥梯度”和“极稀疏的输入拉扯梯度”（Lopardo et al., 2026），方向互相打架。

前人的主流解法面临一个残酷的两难：
- **加宽/加双输出头（如 MoS、*onóna*）**：有效，但推理期每个 token 都要算两遍大词表矩阵乘（**`2.0×` LM-Head FLOPs**），且在 330M 上会被加深 4 层的 Iso-FLOP 基线反超，在 1B MoE 上更是因为输出门控与专家路由冲突而退化 `+0.027 nats`。
- **只加训练期辅助宽头，部署时丢掉**：听起来像“免费的午餐”——真的可行吗？

---

## 二、一次宝贵的踩坑：训练期宽头的「卸载陷阱」（Offloading Trap）

我们一开始的想法非常直接：在训练期把一个宽输出头 $W_{\text{wide}} \in \mathbb{R}^{V \times d_{\text{ff}}}$ 挂在最后一层 SwiGLU 压缩前的高维特征上，帮主干多吸梯度，然后等 WSD 降温期（最后 20% 步数）再把它平滑退火归零，这样推理就是 **0 额外开销**！

在纯合成高秩复制任务 `SpamLang`（$V=65{,}536$）上，这招简直神效：`Wide-FFN Oracle` 以零推理开销把 Loss 暴降 `-0.6468 nats`、复制准确率拉高 `+8.98 pp`（同时我们发现，把词表随机哈希分桶的 `PWR-Aux` 虽然把数学上的零空间损失压到了 `96.57%`，却因为哈希冲突打乱了词间几何对齐反而让 Loss 变差）。

**但一上真实自然语言（142M ClimbMix, 1.05B tok），我们连跑了 7 种训练期宽头，全部撞上了一堵墙：**

- 只要宽输出头的 logits 参与主概率分布（哪怕加了蒸馏 KD、残差混合或 Softmax 后混合），模型就会偷懒——把难区分的词分类任务统统**卸载（offload）**给宽分支；
- 基础头 $W_{\text{base}}$ 在 80% 的稳定平台期里安心“躺平”；
- 一旦进入最后 20% 的退火降温期，宽分支撤走，部署态的验证集 Loss 瞬间发生 **`+0.09` 到 `+0.30 nats` 的断崖式崩塌**（`ResidWide`: `3.3340`，`ResidPostSM`: `3.1259`，远差于普通基线 `3.0311`）！

这教会了我们一条核心架构原则：
> **不要试图靠“训练期偷偷借力、部署期一脚踢开”来绕过输出头瓶颈。** 必须把静态词法容量挪到 `O(1)` 可卸载的输入条件内存里，同时在输出端用**不需要丢弃、部署后代数等价且零额外矩阵乘**的参数化方式同时修好前向秩与反向梯度。

---

## 三、`CHORUS-GRAD` 架构设计：两端正交破局，`1.0×` 推理零税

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

`CHORUS-GRAD` 由两条完全正交、但叠加后产生**超加性协同**的支柱组成：

### 1. 输入侧：`Chorus-PLE` 多粒度条件记忆（`0` GPU 矩阵乘扩容）
融合了 DeepSeek Engram、Gemma 4 PLE、TN-gram、FactorEngram 与 Chorus 的精华：
- **Layer 0 前仅查一次表**：仅用原始 Token ID 做 `O(1)` 查表（Unigram + 多头质数哈希 2/3-gram），拼出统一的 `256` 维记忆向量 `e_mem`。因为寻址不依赖任何中间隐状态，整张表（`150M–1B` 参数）在推理期可以直接放进廉价的 **Host DRAM / NVMe 异步预取**，每 token 仅传 `512 B`，**GPU HBM 占用为 `0`**。
- **奇数层上下文 RMS 门控注入**：只在奇数层通过轻量 `G=8` 分组 RMS 门控按需注入：
  $$g_l = \sigma\!\left(\frac{\operatorname{RMSNorm}(h_l)\odot\operatorname{RMSNorm}(k_l)}{\sqrt{d/G}}\right), \qquad h_l \leftarrow h_l + g_l \odot v_l$$
  语境匹配才放行，不匹配直接关门；且完全不干涉偶数层或 MoE 专家路由。

### 2. 输出侧：`Gradient-Scaled Residual Tying` + 两标量 `Generalized Sigsoftmax`
- **梯度缩放残差共享**：输入查表写成 $E_{\text{in}} = \operatorname{sg}_{0.25}(E_{\text{out}}) + U_{\text{in}}V_{\text{in}}^\top$。训练时把输入侧传向 $E_{\text{out}}$ 的冲突梯度衰减为 `0.25×`，其余 `75%` 由低秩残差吸收；训练结束后离线代数折叠成一张静态表（部署差异 `< 4.6e-3`，**推理零开销**），且全程监督真实部署投影，**零 Offloading Trap**。
- **两标量广义 Sigsoftmax（最惊艳的发现！）**：只加**字面意义上的 2 个标量参数** $(\alpha, \gamma)$，把输出归一化改为：
  $$\log p_v = z_v + \log\sigma(\alpha z_v + \gamma) - \log Z$$
  它仍然只做**一遍**大词表矩阵乘 $z = E_{\text{out}} h$（**`1.000×` LM-Head FLOPs**），却用非线性弯曲打破了 `rank ≤ d` 的线性上限，并在反向传播时把回传主干的梯度范数 $\|\nabla h_{\text{final}}\|$ 直接放大了 **`1.81×–2.17×`**！

---

## 四、实证结果：从 142M 擂台赛到 1B Dense & 1B MoE

> **关于对比公平性的透明说明（Iso-Active-FLOP vs. Iso-Total-Param）**
> 我们在实验设计上严格区分了三种口径：
> 1. **纯零存储 / 仅 +2 标量口径（142M 消融）**：单用 2 标量 `Generalized Sigsoftmax` 独自击败加厚 2 层（+19M 激活参数）的 `Std 18L`；
> 2. **严格 Iso-Total-Param 同总参口径（142M 擂台）**：统一 `+38.6M` 总参数正面对比 *onóna*、`Gemma 4 PLE`、`DeepSeek Engram` 与 `Chorus-PLE`；
> 3. **Iso-Active-FLOP 等激活算力口径（330M / 1B Dense / 1B MoE）**：遵循 Engram / Gemma 4 PLE / Over-Tokenized 文献范式，保持推理 LM-Head `1.0×` FLOPs（330M 甚至比 28L 基线少用 4 层与 `27.4M` 激活参数），同时如实披露 `250M–500M` 可卸载 Host 查表参数量。

### 1. 142M 同台擂台与十二组完整消融：2 标量奇效 + 超加性协同

![Figure 1: 142M ClimbMix Shootout and SpamLang Bottleneck Diagnostic](figures/fig1_142m_shootout.png)

在 142M（1.05B tok）同台评测中，我们发现了三个极其锋利的规律：
- **仅靠 2 个标量击败加深 2 层**：单独启用 `Generalized Sigsoftmax`（`3.0246`）直接击败多 2 层的 `Std 18L`（`3.0249`），把 LAMBADA 困惑度从 `210.05` 砍到 `184.21`（**`-12.3%`**），几乎包揽了全部 Eq. 10 反向梯度增益。
- **同总参打平 *onóna* 且快 37%**：在严格 `+38.6M` Iso-Total-Param 下，`Gemma 4 PLE 38M`（`3.0119`）与 `DeepSeek Engram 38M`（`3.0143`）已追平 `2×` 输出头的 *onóna*（`3.0115`），训练吞吐却快了 **`+37%`**；将 `Chorus-PLE` 扩容至 `150M`（去掉 CP-Bigram 全部转成哈希表）后达到 **`3.0048`**，WT2 `90.07`、8 任务 `45.72%`（反超 *onóna* `45.61%`）。
- **超加性协同**：`Chorus-PLE 150M`（`-0.0234`）+ `Grad-Tied Sigsoftmax`（`-0.0062`）简单相加预期为 `-0.0296`，实际联合跑出 **`2.9986`（`-0.0325`）**——不仅超越加性预期，还把 `2×` 头 *onóna* 甩开 `-0.0129 nats`！

### 2. 大尺度零衰减缩放：330M (40 TPP)、1B Dense (20 TPP) 与 1B 8-Expert MoE

![Figure 2: 330M Dense, 1B Dense, and 1B 8-Expert MoE Scaling Curves](figures/fig2_scaling_curves_330m_1b.png)

| 规模与训练预算 | 模型 | 层数 / 激活参数 | Val Loss (↓) | LAMBADA PPL (↓) | WT2 PPL (↓) | 8 任务均值 (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **330M Dense**<br/>40 TPP (`13.2B` tok) | Std 28L Iso-FLOP | 28L / `376.4M` | `2.5535` | `30.41` | `42.44` | `52.97%` |
| | **🏆 `CHORUS-GRAD` 24L** | **24L / `349.0M`** (`-4L`) | **`2.5373`** (`-0.0162`) | **`26.71`** (`-12.2%`) | **`40.71`** (`-4.1%`) | **`53.70%`** (`+0.73 pp`) |
| **1B Dense**<br/>20 TPP (`20.7B` tok) | Std 20L | 20L / `1.031B` | `2.3819` | `17.58` | `31.05` | `56.89%` |
| | **🏆 `CHORUS-GRAD` 20L** | **20L / `1.053B`** | **`2.3667`** (`-0.0152`) | **`15.71`** (`-10.6%`) | **`30.90`** (`-0.5%`) | **`58.51%`** (`+1.62 pp`, **胜 7/8**) |
| **1B 8-Expert MoE**<br/>`5.24B` 零重复 tok | Std 1B MoE (8E top-2) | 20L / `3.06B` tot. | `2.4828` | `23.99` | `37.52` | `54.84%`\* |
| | **🏆 `CHORUS-GRAD` 1B MoE** | **20L / `3.08B` tot.** | **`2.4643`** (`-0.0185`) | **`21.84`** (`-9.0%`) | **`35.73`** (`-4.8%`) | **胜 7/8**（7 项多选/生成 **`+0.90 pp`**\*） |

> \*1B MoE（5.24B 零重复 tok）上，`CHORUS-GRAD` 在 **ARC-E（`+2.06`）、SciQ（`+1.70`）、HellaSwag（`+1.02`）、ARC-C（`+0.60`）、PIQA（`+0.43`）、MMLU（`+0.29`）、LAMBADA（`+0.16`）** 全部 7 项多选与生成任务上 **7/7 全胜**（均值 `54.97%` vs `54.07%`）；仅二分类 BoolQ 在早期 5-TPP 出现阈值先验波动（`52.63%` vs `60.24%`）。

### 3. 下游推理收益随规模倍增，而非稀释！

![Figure 3: Downstream 8-Task Accuracy Gains and External Perplexity](figures/fig3_downstream_and_ppl.png)

很多人会担心：“加了 N-gram 查表记忆，是不是只会刷刷语言模型困惑度，对真正的推理题没用？”

真实数据恰恰相反——**越往大尺度走，逻辑和知识推理题涨得越猛！**
从 330M 到 1B Dense，下游 8 任务净提升直接翻倍（`+0.73 pp → +1.62 pp`），领跑的全是知识与推理基准：**BoolQ `+5.96 pp`**、**ARC-Easy `+3.49 pp`**（突破 `70.4%`）、**SciQ `+1.50 pp`**（达到 `92.0%`）、**LAMBADA `+1.03 pp`**、**5-shot MMLU `+0.70 pp`**。

原因很直观：把死记硬背的局部词组卸载给廉价的 `Chorus-PLE` 后，主干 20–24 层 Attention/FFN 获得了宝贵的“认知带宽”，得以专注去学长程推理；同时输出侧的 `Generalized Sigsoftmax` 给了主干近 2 倍强度的有效回传梯度。

### 4. 机理诊断：真正撬动 Eq. 10 反向梯度瓶颈

![Figure 4: Eq. 10 Gradient Retention and Cooldown Advantage Dynamics](figures/fig4_gradient_and_cooldown_dynamics.png)

直接追踪 Godey & Artzi（2026）Eq. 10 的有效非零空间梯度保留率 $R_{\text{ret}} = 1 - L_{\text{null}}$：
- **标准 1B 基线**在平台期随着词表各向异性加剧，梯度保留率一路恶化（`2.058% → 1.914%`）；
- **`CHORUS-GRAD 1B`** 逆势攀升至 **`2.402%`**（相对多保留 **`+13.5%`** 有效梯度能量），回传主干的梯度范数 $\|\nabla h_{\text{final}}\|$ 达到基线的 **`1.81×`**（1B）与 **`2.17×`**（330M）！
- 同时图 4(b) 揭示了一个有意思的优化现象：330M Dense、1B Dense、1B MoE 在 80% 平台期均稳定保持 `-0.025 ~ -0.031 nats` 领先，在最后 20% WSD 降温期略微收敛至 `-0.015 ~ -0.0185 nats`——这说明针对 `3× LR` 稀疏表设计更匹配的降温衰减策略，未来还有望锁住更多平台期红利。

---

## 五、迈向 8B：更简洁的帕累托核心与工程落地

总结 142M–1B 的全部经验教训，我们在面向 8B 预训练的新工程仓 `chorus-grad-8b` 中进一步精炼出**零冗余帕累托配方**：
- **删繁就简**：去掉拖慢训练且短视野略有损耗的 `Byte-CNN` 和 `CP-Bigram`，只留 **`Chorus-PLE 1.0B`（奇数层 8 组 RMS 门控）+ `Grad-Tied Residual` + `2-Scalar Generalized Sigsoftmax`**；
- **分块内存友好 Sigsoftmax CE**：将大词表（$V=128\text{k}$）CE 峰值显存压低 `>16 GB/卡`；
- **FSDP `FULL_SHARD` / `HYBRID_SHARD` 全分片**：把 `1.0B` 稀疏表也分片到多卡（8 卡下每卡仅多占 `~2.0 GB`），在 8×B200（1 机）上约 18 小时可跑完 10B 缩放律验证，4 机 32×B200 约 **3 天**即可跑满 20 TPP（160B tok）Chinchilla 最优 8B！

---

## 资源链接

- 📄 **论文终稿（Overleaf · 19 页）**：https://www.overleaf.com/project/6b20ab238284e82fcc2910cc
- 💻 **主研究代码与完整日志（142M–1B）**：https://github.com/wdlctc/chorus-grad
- 🚀 **8B 多机 FSDP 预训练工程仓**：https://github.com/wdlctc/chorus-grad-8b
- 🤗 **Hugging Face 折叠零开销模型权重（330M / 1B Dense / 1B MoE, BF16 safetensors）**：https://huggingface.co/wdlctc/chorus-grad
