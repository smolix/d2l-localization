<!--en:07a5ff2e-->
# 注意力回路

<!--en:8fb72da2-->
如 :numref:`sec_queries-keys-values` 所指出，注意力热力图只是关于层在计算什么的假设，而非证明。热力图展示的是头看向何处，但这只占其计算的一半；头真正写入输出的内容取决于其值投影与输出投影。一个锐利关注某词元的头，可能复制该词元的身份、提取单个子空间特征，也可能仅贡献一个微不足道的向量。

<!--en:5483a8f3-->
为了理解训练好的注意力头究竟在计算什么，我们在纯注意力语言模型 `TinyCharLM`（:numref:`sec_positional-information`）上采用 :citet:`Elhage.Nanda.Olsson.ea.2021` 的机制回路表述。每个头分解为作用于*残差流*上的两个秩至多为 $d_h$ 的双线性/线性算子：决定关注哪些位置的 *QK 回路*，以及决定被关注向量如何改变输出 logit（未规范化对数概率）的 *OV 回路*。借助这一分解，我们证明为何单层模型只能表达二元语法与跳三元语法（含单词元复制），却无法完成上下文模式补全（$[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$），而两层模型则可将*前词元头*与*匹配复制头*组合为*归纳头* :cite:`Olsson.Elhage.Nanda.ea.2022`。最后，我们通过权重检查与因果头消融检验这一回路假设。

<!--en:a0d5299d-->
## 回路与残差流

<!--en:97dde2ec-->
### QK 回路与 OV 回路

<!--en:6520a2c0-->
在 `TinyCharLM`（:numref:`subsec_tinycharlm`）中，词元嵌入 $\mathbf{e}_{x_i} \in \mathbb{R}^d$（$d = 128$）依次经过 $N$ 个残差块——每块包含 $H = 4$ 个宽度 $d_h = d/H = 32$ 的因果注意力头，不含多层感知机、规范化或偏置项——最后经绑定反嵌入投影 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 输出 logit。

<!--en:fc500027-->
将词元向量写成列向量 $\mathbf{h}_j \in \mathbb{R}^d$，每个头通过 $\mathbf{W}_v \in \mathbb{R}^{d_h \times d}$ 投影 $\mathbf{h}_j$ 并形成加权和 $\sum_{j \le i} \alpha_{ij} \mathbf{W}_v \mathbf{h}_j$。将块的输出矩阵切分为 $H$ 个列切片 $\mathbf{W}_o \in \mathbb{R}^{d \times d_h}$（每头一个），即可把连结再投影的步骤改写为各头独立贡献之和：

<!--en:a0c5bf54-->
类似地，查询位置 $i$ 与键位置 $j$ 之间的 softmax 前得分为 $(\mathbf{W}_q \mathbf{h}_i)^\top (\mathbf{W}_k \mathbf{h}_j) / \sqrt{d_h}$，其中 $\mathbf{W}_q, \mathbf{W}_k \in \mathbb{R}^{d_h \times d}$。因此，每个头完全由两个秩至多为 $d_h$ 的 $d \times d$ 矩阵刻画 :cite:`Elhage.Nanda.Olsson.ea.2021`：

<!--en:0ad8fe51-->
* **QK 回路** $\mathbf{W}_{\mathrm{QK}}$（在 RoPE 下为 $\mathbf{W}_q^\top \mathbf{R}_{j-i} \mathbf{W}_k$，:numref:`subsec_pos-rope`）决定头关注*何处*。

<!--en:b1ec01dc-->
* **OV 回路** $\mathbf{W}_{\mathrm{OV}}$ 决定当某个源位置被关注时，头向目标位置写入*何种*向量。

<!--en:884a1a25-->
研究乘积 $\mathbf{W}_{\mathrm{QK}}$ 与 $\mathbf{W}_{\mathrm{OV}}$ 而非单个因子，既消除了规范自由度（对任意可逆矩阵 $\mathbf{G} \in \mathbb{R}^{d_h \times d_h}$，$\mathbf{W}_o \mathbf{G}^{-1}$ 与 $\mathbf{G}\mathbf{W}_v$ 给出完全相同的 $\mathbf{W}_{\mathrm{OV}}$），又显式揭示了秩 $d_h$ 的子空间瓶颈。

<!--en:7e9f97de-->
### 跨层的残差表示

<!--en:9dc74be1-->
令 $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$，第 $\ell \in \{1, \ldots, N\}$ 块以加法更新位置 $i$ 的表示：

<!--en:0f0d95f2-->
随后绑定输出头生成 logit $\mathbf{z}_i = \mathbf{E}\, \mathbf{h}_i^{(N)}$。序列 $\mathbf{h}_i^{(0)}, \ldots, \mathbf{h}_i^{(N)}$ 即位置 $i$ 的*残差流*（:numref:`fig_residual-stream`）：一条每个头都以加法读写的共享通信通道。

<!--en:e75097b9-->
![残差流。每个位置从其嵌入一直携带一个向量到输出 logit。QK 回路决定注意力权重 $\alpha_{3j}$，OV 回路决定每个被关注向量对目标流的贡献。](../img/mdl-attention-residual-stream.svg)

<!--en:8f2af948-->
### 二元语法、跳三元语法与单层的局限

<!--en:47f2be2d-->
按深度展开 :eqref:`eq_stream-update` 可以看清 $N$ 层注意力能够表达哪些函数：

<!--en:30bdff45-->
* **零块（$N = 0$）**：$\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$，仅通过对称且半正定的格拉姆矩阵 $\mathbf{E}\mathbf{E}^\top$ 建模受限的词元二元语法 logit（练习 :exref:`ex_what-attention-computes-tied-bigrams`）。

<!--en:510045ab-->
* **一块（$N = 1$）**：

  $$
  \mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^{H} \sum_{j \leq i} \alpha_{ij}^{m}\; \mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^{m}\,\mathbf{e}_{x_j}.
  $$
  :eqlabel:`eq_one-layer-paths`

  每个头项实现一条形如 $x_j \ldots x_i \to x_{\textrm{next}}$ 的*跳三元语法*规则（例如从“*in*”关注更早的“*keep*”并提升“*mind*”，或通过提升 $x_j$ 本身实现*复制*）。

<!--en:da2791f3-->
* **两块（$N = 2$）与归纳头**：设上下文包含 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$，模型须通过上下文查找预测 $[\mathrm{B}]$。单块模型无法凭内容匹配做到这一点：要从位置 $j$ 复制 $[\mathrm{B}]$，头必须关注位置 $j$，但在 :eqref:`eq_one-layer-paths` 中，位置 $j$ 的键仅依赖 $\mathbf{e}_{x_j} = \mathbf{e}_{[\mathrm{B}]}$，对其前驱 $x_{j-1} = [\mathrm{A}]$ 一无所知。

  两块通过 *K-组合* 解决此问题（:numref:`fig_induction-circuit`，练习 :exref:`ex_what-attention-computes-paths`）：在第 1 块中，*前词元头*关注偏移 $-1$ 并将 $x_{j-1} = [\mathrm{A}]$ 写入位置 $j$ 的残差流 $\mathbf{h}_j^{(1)}$；在第 2 块中，*归纳头*用其查询 $[\mathrm{A}]$ 匹配 $\mathbf{h}_j^{(1)}$ 中的该键特征，再用其 OV 回路把 $x_j = [\mathrm{B}]$ 复制进预测 logit。

<!--en:ec65f413-->
![归纳回路横跨两层。第 1 层的前词元头将每个词元的前驱写入其残差流，使 B 位置的键得以宣告“紧随 A”。第 2 层归纳头的 QK 回路将当前 A 与该宣告匹配，其 OV 回路则把 B 复制进预测结果。](../img/mdl-attention-induction-circuit.svg)

<!--en:988058d1-->
## 复制与归纳

<!--en:dadd9db6-->
### 重复序列任务

<!--en:fd2b32de-->
为了检验梯度下降能否发现这一两层回路，我们在*重复随机词元*合成序列上训练：每条序列从大小 $64$ 的词表中均匀抽取长度 $L \in [L_{\min}, L_{\max}]$ 的随机模式，并将其平铺至长度 $64$。因每个模式均全新抽取，第一份副本（$t < L$）不可预测（随机猜测交叉熵 $\log 64 \approx 4.16$ 奈特）。位置 $t = L$ 处模式重启的词元同样不可预测：上下文中尚无任何重复，模型无从得知 $L$。因此我们将 $t \le L$ 的目标统算作第一份副本；后续副本（$t > L$）则可通过上下文查找从前文预测。

<!--en:e7df75f3-->
`eval_copy` 测量第一份副本（$t \le L$）的交叉熵、后续副本（$t > L$）的交叉熵，以及后续副本的 top-1 准确率：

<!--en:af51fdbb-->
### 固定偏移捷径

<!--en:3fc218c8-->
在测试变周期之前，假设模式周期固定为 $L = 32$。一个*单块*模型（`num_blks=1, bias=True`）轻而易举便在第二份副本上达到 $100\%$ 准确率：

<!--en:b3b2bfad-->
既然回路分析指出基于内容的归纳需要两层，单层如何复制出后继词元？当 $L = 32$ 恒定时，位置 $i + 1$ 的目标词元总等于固定偏移 $j = i - 31$ 处的词元。单个带常偏置查询与键的 RoPE 头根本无需匹配内容，纯粹按相对偏移 $-31$ 关注即可（练习 :exref:`ex_what-attention-computes-shortcut-bias`）。在周期 $L = 24$（目标位于偏移 $-23$）的模式上评估 `model_shortcut` 立刻揭穿了这一捷径：注意力依然锁死在偏移 $-31$，准确率骤降至随机水平（$1/64 \approx 0.02$）：

<!--en:a3bd48f8-->
### 两块归纳回路

<!--en:19b936d7-->
从 $L \in \{16, \ldots, 32\}$ 均匀采样模式周期彻底堵死了任何固定偏移捷径。我们训练三个独立的两块模型与一个单块对照模型（全部 `bias=False`），共 $5{,}000$ 步：

<!--en:dad9bbc2-->
全部三次两块运行都取得了超过 $90\%$ 的后续副本准确率（损失约 $0.2$～$0.4$ 奈特），而单块模型停滞在 $3$ 奈特以上（$\sim 10\%$ 准确率，仅能提升上下文中出现过的词元集合）。每次运行的第一份副本损失最终都略*高于*随机值 $\log 64$：四个模型都学会了偏好前文出现过的词元，而在第一周期内这种自信反而弄巧成拙——当某词元在第一周期内碰巧重复时，两块模型会预测它先前出现时的后继。此外，训练曲线在一段初始平台后呈现陡峭的相变：

<!--en:74cb450f-->
## 回路的证据

<!--en:75d397ff-->
为了验证 `model_two` 是否真正实现了 :numref:`fig_induction-circuit` 中的两步归纳回路，我们依次检查：(1) 注意力图、(2) OV 复制矩阵与 (3) 头消融。

<!--en:7d300a69-->
### 学得头的注意力模式

<!--en:a3111dc1-->
在周期 $L = 24$ 的测试序列上，我们的回路预测：第 1 块至少有一个头应回看前一位置（$j = i - 1$），而第 2 块的头应在 $i \ge 24$ 后关注归纳目标 $j = i + 1 - L = i - 23$：

<!--en:a5a6cfd6-->
为了跨变周期 $L \in \{16, \ldots, 32\}$ 及全部三次运行量化这两种角色，`head_scores` 计算每个头落在前一词元（$j = i - 1$）以及归纳目标（$i \ge L$ 时的 $j = i + 1 - L$）上的平均注意力权重：

<!--en:8d20f638-->
在每次运行中，第 1 块都有一到三个头专职为前词元头，而第 2 块的头将注意力权重聚焦于归纳目标 $j = i + 1

<!--en:f21f8c94-->
- L$ 上。

<!--en:1c548db7-->
### 复制矩阵

<!--en:3b1569b2-->
关注位置 $j$ 唯有在第 2 块的 OV 回路提升词元 $x_j$ 的 logit 时，才能预测出 $x_j$。记

<!--en:ed1a3e57-->
为块内各头之和的 OV 回路读取词元 $a$ 所在位置的平均残差流向量 $\bar{\mathbf{h}}_a$（或原始嵌入 $\mathbf{e}_a$）时，赋予词元 $b$ 的 logit 增量。执行复制的 OV 回路几乎在全部 $64$ 行上都将行最大值落在对角线（$b = a$）处（对比随机猜测的 $1/64 \approx 0.02$）：

<!--en:5c509a52-->
在全部三次两块训练运行（分别作用在平均第 1 块残差流 $\bar{\mathbf{h}}_a$ 与原始词元嵌入 $\mathbf{e}_a$ 上）以及单块对照模型上评估 `diagonal_share(copy_matrix(...))`，可见 OV 回路形成了近乎对角的复制矩阵：

<!--en:81054cb5-->
留意两处颇具启发性的细节：(1) 单块对照模型*同样*学出了对角 OV 复制矩阵，说明没有 QK 的 K-组合，单靠 OV 复制无法检索上下文后继（见练习 :exref:`ex_what-attention-computes-k-composition`）；(2) 第 2 块从第 1 块残差流 $\bar{\mathbf{h}}_a$ 复制远比单从原始嵌入 $\mathbf{e}_a$ 复制可靠——后者在不同运行间的对角占比波动很大。

<!--en:ae39b506-->
### 头消融

<!--en:44e946a9-->
为了检验因果必要性，`ablate` 将块内所选头的输出投影切片 $\mathbf{W}_o^m$ 置零。我们对比移除第 1 块的前词元头（得分 $> 0.2$）、移除第 1 块的其余头，以及由强到弱累加移除第 2 块的归纳头：

<!--en:2f113c13-->
在全部三个训练好的两块模型上执行 `ablate`，量化移除第 1 块前词元头与移除第 2 块最强归纳头分别使后续副本交叉熵和复制准确率退化多少：

<!--en:b721adcb-->
消融第 1 块的前词元头使后续副本准确率骤降至不足 $0.2$（退回单块模型水平），证实其必要性。有趣的是，消融第 1 块的*其余*头同样会破坏检索：由于 `copy_matrix` 依赖第 1 块变换后的残差流（且在无规范化网络中置零消融会偏移流范数；关于均值消融见练习 :exref:`ex_what-attention-computes-circuit-ablation`），第 2 块同样依赖这些头。在第 2 块中，四个头冗余分担归纳任务，必须同时消融多个头准确率才会跌回随机水平。

<!--en:6a9930c4-->
## 上下文学习

<!--en:c68500e1-->
### 泛化至未见模式

<!--en:8684f784-->
由于存在 $64^{16} \approx 8 \times 10^{28}$ 种可能模式，每条测试序列都是全新的，且整个训练分布上任意词元对均等概率出现。归纳回路仅凭上下文窗口中的单次接触，便在运行中即时将每个词元绑定到其后继——这正是*上下文学习*的一个极简实例：

<!--en:52f1826f-->
准确率在第一份副本（以及内容匹配尚未见到重复词元的重启边界 $t = 24$）处为 $1/64$，到位置 $25$ 跃升至约 $0.8$，数个位置后突破 $0.9$。

<!--en:efbdf9fd-->
重启后的剩余误差从何而来？当某词元在 $L$ 词元模式中带着不同后继出现 $K > 1$ 次时，仅凭当前词元匹配存在歧义：在 $K$ 次出现中均匀挑选的成功率为 $1/K$。对 $L = 24$ 与 $p = 1/64$，某词元在模式内重复的概率为 $1 - (63/64)^{23} \approx 0.30$，均匀单词元匹配预测的总体准确率为

<!--en:ba2e09f9-->
而仅在重复词元上为 $\approx 0.47$。将测试位置按 $K = 1$（唯一）与 $K > 1$（重复）拆分可见，三次运行在唯一词元上均达到 $0.97$ 以上，在重复词元上约达 $0.7$～$0.9$，远超 $0.47$ 的单词元基线。一个合理但此处未检验的解释是：模型同时匹配了更长的 $n$ 元上下文并偏好特定 RoPE 偏移（练习 :exref:`ex_what-attention-computes-paths`）：

<!--en:b32a8533-->
### 更大模型中的归纳头

<!--en:0c8550c3-->
:citet:`Olsson.Elhage.Nanda.ea.2022` 表明，各种规模的语言模型在训练中都会经历一次陡峭相变以形成归纳头，且恰与通用上下文学习能力的涌现同步（练习 :exref:`ex_what-attention-computes-text`）。除复制与模糊模式补全外，注意力层还能在回归任务上实现上下文梯度下降步（练习 :exref:`ex_what-attention-computes-in-context-regression`，:cite:`Oswald.Niklasson.Randazzo.ea.2023`），不过预训练语言模型是否真以此方式执行上下文学习仍有争论 :cite:`Shen.Mishra.Khashabi.2024`。

<!--en:9f19e80d-->
前文分析依托于无规范化且无多层感知机的模型，而真实的 Transformer 块（:numref:`chap_transformers`）两者兼备。它们改变分析手法，却不改变核心思想。层规范化会按流自身范数重缩放残差流，因此从流到 logit 的映射唯有在固定该尺度后才呈线性；回路分析会将该尺度冻结在观测值上，其余处理照旧。多层感知机则增添了不经注意力模式的通路，某头的输出在被后续头读取前可能被多层感知机改写。最后，训练好的语言模型中的归纳头执行模糊匹配：它们能对仅相似而非完全相同的词元补全 $[\mathrm{A}^*][\mathrm{B}^*] \ldots [\mathrm{A}] \to [\mathrm{B}]$。

<!--en:2c4350f5-->
## 作为解释的注意力权重

<!--en:7f9ed73a-->
我们的探究表明，单凭注意力热力图不足以构成机制解释：

<!--en:1c4952b0-->
* **重要头可能拥有平淡无奇的热力图**：第 1 块的非前词元头在热力图中看似无所事事，消融它们却会破坏第 2 块的检索。

<!--en:74426518-->
* **锐利的热力图可能几乎毫无作用**：在预训练语言模型中，空闲头常把大部分权重放在首个词元（*注意力汇点*）上，而其 OV 向量的范数近乎为零 :cite:`Xiao.Tian.Chen.ea.2024,Gu.Pang.Du.ea.2025`。

<!--en:c4d031e1-->
:numref:`tab_induction-evidence` 汇总了用于验证归纳回路的多层级证据体系。

<!--en:53e70893-->
: 按层级划分的归纳头解释证据。

<!--en:513c843a-->
| 本节检验 | 证据层级 | 支持结论 | 遗留局限 |

<!--en:7bd7c8ae-->
| 后续副本损失 | 行为层 | 两块可解重复词元任务，单块不能 | 未定位具体组件 |

<!--en:dc1997fb-->
| 变更周期 | 输入干预 | 固定周期模型利用位置而非内容 | 同步改变了任务与输入 |

<!--en:43077ecc-->
| 头得分 | 激活层 | 各头按预测偏移分配注意力 | 忽略了值变换 |

<!--en:3bf5165d-->
| 复制矩阵 | 权重与均值激活 | 第 2 块 OV 回路复制词元 | 不具备检索能力的模型中同样存在 |

<!--en:1bce30ca-->
| 头消融 | 组件干预 | 后续副本预测需要整个第 1 块（不仅前词元头）与第 2 块归纳头 | 置零会使残差流偏离训练分布 |

<!--en:30ac03ff-->
## 小结

<!--en:063b2e90-->
每个注意力头通过两个秩至多为 $d_h$ 的矩阵作用于残差流：决定关注位置的 **QK 回路** $\mathbf{W}_q^\top \mathbf{W}_k$，以及决定向目标位置写入何种向量的 **OV 回路** $\mathbf{W}_o \mathbf{W}_v$。单层注意力可表达二元语法与跳三元语法（含单词元复制），而补全全新上下文模式 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$ 至少需要两层，以便**前词元头**与匹配复制**归纳头**通过残差流组合。在变周期重复随机模式上训练时，两块模型经历陡峭相变并达到超过 $90\%$ 的上下文准确率，而固定周期则会让单块模型钻脆弱的位置捷径。因此，在实践中确立一个头究竟计算了什么，必须综合注意力模式探针、OV 权重检查与因果头消融。

<!--en:2294243a-->
## 练习

<!--en:b68fb3bc-->
1. **绑定二元语法**。在零块模型中，词元 $a$ 之后出现词元 $b$ 的 logit 为 $\mathbf{e}_b^\top \mathbf{e}_a$，因此仅嵌入几何结构就决定了模型偏好的后继。当 $\mathbf{e}_b^\top \mathbf{e}_a$ 为该行最大 logit 时称 $b$ 为 $a$ 的*首选后继*（假设无并列）。
    1. 证明若所有嵌入范数相等，每个词元的首选后继都是它自己。
    1. 去掉等范数假设。证明 $b \neq a$ 成为 $a$ 的首选后继仅当 $\|\mathbf{e}_b\| > \|\mathbf{e}_a\|$，由此推出首选后继无法形成长度 $k \geq 2$ 的环 $a_1 \to a_2 \to \cdots \to a_k \to a_1$。
    1. 设语料中字符 `t` 最常见的后继是 `h`，`h` 是 `e`，`e` 是空格，空格是 `t`。证明无论训练多久，没有任何零块模型能同时将这四者复现为首选后继。
    1. 在单块模型中，首位置的每个头只关注该位置自身。将此处的 logit 写为 $\mathbf{E}\mathbf{M} \mathbf{e}_{x_0}$（其中矩阵 $\mathbf{M}$ 由 OV 回路构成），并解释为何前几问的两项约束均不再适用于 $\mathbf{E}\mathbf{M}\mathbf{E}^\top$。
   :exlabel:`ex_what-attention-computes-tied-bigrams`

<!--en:40336399-->
1. **穿过两块的路径**。固定一个含 $N$ 块、每块 $H$ 头的模型在长度为 $T$ 的序列上的注意力模式，记 $\mathbf{A}^{\ell m}$ 为元素为 $\alpha_{ij}^{\ell m}$ 的 $T \times T$ 矩阵。
    1. 将 $N = 2$ 时的 :eqref:`eq_stream-update` logit 展开为路径项之和。证明穿过第 1 块头 $m$ 与第 2 块头 $m'$ 的路径等价于单个模式为 $\mathbf{A}^{2m'}\mathbf{A}^{1m}$、OV 回路为 $\mathbf{W}_{\mathrm{OV}}^{2m'}\mathbf{W}_{\mathrm{OV}}^{1m}$ 的头，并给出该回路秩的上界。
    1. 统计 $N$ 块的路径项数，并计算 `model_two` 的路径项数。
    1. 在训练好的模型中，第 2 块的注意力模式并不固定：它通过第 2 块的 QK 回路依赖 $\mathbf{h}^{(1)}$。将 $\mathbf{h}_i^{(1)}$ 与 $\mathbf{h}_j^{(1)}$ 代入 :eqref:`eq_qkov` 的得分中，按查询侧、键侧或两侧同时包含第 1 块头输出将各项分类。这些项分别称为 *Q-组合* 与 *K-组合*，第一问中的路径则称为 *V-组合* :cite:`Elhage.Nanda.Olsson.ea.2021`。:numref:`fig_induction-circuit` 中的归纳回路依赖哪一种项？
    1. 证明当第 1 块包含关注偏移 $-1$ 与 $-2$ 的头时，两块模型能够匹配双词元前缀 $(x_{i-1}, x_i)$，并指明承担该匹配两半的各自组合项。
   :exlabel:`ex_what-attention-computes-paths`

<!--en:4af21001-->
1. [code] **无偏置时的捷径**。:numref:`subsec_fixed-offset-shortcut` 中的固定偏移模型带有投影偏置。
    1. 设某头旋转前的查询与键在每个位置均为相同的常向量 $\mathbf{q}$ 与 $\mathbf{k}$。利用 $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ 证明得分仅依赖偏移 $j - i$，并说明如何选取 $\mathbf{q}$ 与 $\mathbf{k}$ 使偏移 $-31$ 处得分最大。
    1. 去掉偏置后，每个查询与键都是残差流的线性函数。词元嵌入必须包含什么，头才能生成近乎恒定的查询与键？
    1. 用 `bias=False` 将正文的单块模型训练三次，报告第二份副本准确率以及每个头在偏移 31 处的注意力权重。无偏置时这一捷径形成得有多可靠？它能通过周期 24 探针吗？
   :exlabel:`ex_what-attention-computes-shortcut-bias`

<!--en:3fe27ab2-->
1. **什么也不改变的权重**。由 :eqref:`eq_stream-update`，头在查询 $i$ 处的输出为 $\mathbf{W}_{\mathrm{OV}} \sum_j \alpha_{ij}\, \mathbf{h}_j$，而 softmax 使每个未掩码键上的权重 $\alpha_{ij}$ 均严格为正。:citet:`Jain.Wallace.2019` 发现，在训练好的文本分类器中，迥然不同的注意力分布往往不改变预测，从而得出注意力权重不能解释预测的结论。
    1. 证明在 $n$ 个键上给出与 $\boldsymbol{\alpha}_i$ 相同头输出的注意力分布集合，在 $\boldsymbol{\alpha}_i$ 附近包含一个维度至少为 $n - 1 - d_h$ 的仿射子空间片。针对 `model_two` 的 63 词元输入的最后一个查询计算该下界。
    1. 第一问中的替代分布是逐输入构造的，正如 :citet:`Jain.Wallace.2019` 所做。:citet:`Wiegreffe.Pinter.2019` 指出，唯有单个训练好的模型在每个输入上都能产生此类替代分布且保持预测几乎不变，才构成对解释的反证。解释为何第一问的维度计数无法说明此类模型是否存在，并为 `model_two` 设计一个可判定此事的实验。

<!--en:e95788ec-->
1. [code] **置零消融与均值消融**。:numref:`subsec_head-ablation` 的消融将头的输出置零。
    1. 解释为何置零 `proj` 中某头对应的列恰好移除了该头对残差流的贡献。移除一个第 1 块头后，哪些注意力模式保持不变、哪些可能改变？
    1. 训练中头的输出从不为零，因此置零会把残差流推入模型未见过的状态。*均值消融*改为用头 $m$ 跨位置与序列的平均输出 $\bar{\mathbf{o}}_m$ 替换其输出 $\mathbf{o}_m$。实现它：构建 `bias=True` 的 `TinyCharLM`，将 `model_two` 的权重复制进去（`qkv` 偏置置零），置零 `proj` 中头 $m$ 的列，并将 `proj` 的偏置设为置零前这些列与 $\bar{\mathbf{o}}_m$ 的乘积。重做正文中的消融实验：移除第 1 块的非前词元头是否仍会破坏检索？结果支持 :numref:`subsec_head-ablation` 中的哪一种解读？
    1. 单独移除第 2 块第二强的归纳头。将两次单头移除导致的后续副本损失增量之和，与两头同时移除时的损失增量对比。这一对比揭示了各头如何分担工作？
    1. 均值消融消除了 :numref:`tab_induction-evidence` 中的哪些局限，又留下了哪些？
   :exlabel:`ex_what-attention-computes-circuit-ablation`

<!--en:88d071d9-->
1. [code] **权重中的 K-组合**。● 归纳头的匹配之所以有效，是因为第 2 块的 QK 回路读取了第 1 块 OV 回路写入残差流的信息。
    1. 对 `model_two` 中第 1 块头 $m$ 与第 2 块头 $m'$ 的每一对，计算 $64 \times 64$ 矩阵
       $$\mathbf{E}\, \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{W}_{\mathrm{OV}}^{1m}\, \mathbf{E}^\top,$$
       其元素 $(a, b)$ 将查询词元 $a$ 与前驱为 $b$ 的键打分。仿照 :eqref:`eq_copy-matrix` 对复制的检验，测量最大元素位于对角线上的行占比。
    1. 与同一批第 2 块头的直接路径 $\mathbf{E}\, \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{E}^\top$ 对比。哪些头对承担了匹配任务？它们与 `head_scores` 基于注意力的得分是否吻合？
    1. 上述计算忽略了 RoPE 在 QK 回路内部施加的旋转。对固定偏移纳入相对旋转 $\mathbf{R}_{j-i}$，检验在偏移 $-23$ 处这样做是否会改变头对的排序。
   :exlabel:`ex_what-attention-computes-k-composition`

<!--en:d7c763f0-->
1. [code] **执行梯度步的注意力头**。● 归纳头通过复制从上下文学习；模型也能从上下文的带标签样本中推断规则。设一条序列包含样本对 $(\mathbf{x}_i, y_i)$（$i = 1, \ldots, n$），其中 $\mathbf{x}_i \in \mathbb{R}^p$ 服从标准正态分布，$y_i = \mathbf{w}^\top \mathbf{x}_i$（每条序列独立重抽向量 $\mathbf{w}$），末尾接一个待预测标签的查询 $\mathbf{x}_q$。
    1. 证明从 $\mathbf{w} = \mathbf{0}$ 出发、以学习率 $\eta$ 在 $\frac{1}{2}\sum_i (y_i - \mathbf{w}^\top \mathbf{x}_i)^2$ 上走一步梯度下降，预测结果为 $\hat{y}_q = \eta \sum_i y_i\, \mathbf{x}_i^\top \mathbf{x}_q$。将其解读为无 softmax 的注意力：什么充当查询、键和值？将其与 :numref:`sec_windowed-linear-attention` 中特征映射 $\phi(\mathbf{x}) = \mathbf{x}$ 的线性注意力对比。
    1. 为每个样本赋予词元 $\mathbf{z}_i = [\mathbf{x}_i; y_i] \in \mathbb{R}^{p+1}$，为查询赋予词元 $\mathbf{z}_q = [\mathbf{x}_q; 0]$。为一个无 softmax 的头选取查询、键和值映射，使其在查询词元处的输出恰为 $\hat{y}_q$。为何查询词元同时关注自身并无大碍？实现该头并与梯度步核对。该头的权重依赖 $\mathbf{w}$ 吗？
    1. 取 $\eta = 1/n$，证明该步给出 $\mathbf{w}_1 = \big(\frac{1}{n}\sum_i \mathbf{x}_i \mathbf{x}_i^\top\big) \mathbf{w}$，且 $\mathbb{E}\,\|\mathbf{w}_1 - \mathbf{w}\|^2 = \frac{p+1}{n}\|\mathbf{w}\|^2$。（提示：对标准正态 $\mathbf{x}$，$\mathbb{E}[(\mathbf{x}^\top \mathbf{w})^2 \|\mathbf{x}\|^2] = (p+2)\|\mathbf{w}\|^2$。）由此得出结论：$\hat{y}_q$ 相对于 $y_q$ 方差的期望平方误差为 $(p+1)/n$。
    1. 取 $p = 8$，在 $n = 10$、100 与 1000 上跨 500 条序列测量相对误差，并与理论预测 $9/n$ 对比。在 $n = 10$ 处，该头与恒预测零相比如何？
   :exlabel:`ex_what-attention-computes-in-context-regression`

<!--en:dabe3f69-->
1. [extended] **文本中的归纳头**。●● :citet:`Olsson.Elhage.Nanda.ea.2022` 将语言模型中归纳头的形成与上下文学习的陡峭增益联系起来，后者用上下文早期位置到晚期位置的损失降幅度量。在 :numref:`subsec_pos-experiment` 的字节级模型上检验这一点。
    1. 在 :numref:`subsec_pos-experiment` 的 WikiText-103 字节上，分 30 轮每轮 100 步 `d2l.train_steps` 训练 `pos='rope'` 的 `d2l.TinyCharLM`。每轮结束后记录两个量：一是用 `head_scores` 在文本词表上模式长度 16 至 32 的重复随机序列上算出的第 2 块各头最大归纳目标得分；二是上下文增益，即目标位置 0 至 15 的验证损失减去位置 96 至 127 的验证损失。
    1. 将两个量随训练步数的变化绘制在一起。归纳得分与上下文增益是否在同一窗口内攀升？
    1. 训练结束后，用 `ablate` 移除归纳得分最高的第 2 块头，重新测量上下文增益与验证损失。这些头承载了多大比例的增益？
    1. 重复随机序列除重复外别无结构，而真实文本以不规则距离重复词与短语。如果文本中不含任何重复单词，你的哪些结果会发生变化？为什么？
   :exlabel:`ex_what-attention-computes-text`

<!--en:03980222-->
[讨论](https://d2l.discourse.group/t/36773)

<!--en:9e19b826-->
注意力回路：残差流、QK/OV 分解与归纳头<br>**残差流 · QK 与 OV 回路 · 跳三元语法 · 两层归纳头 · 因果头消融 · 上下文学习**

<!--en:1bfbdb4d-->
::: {.slide title="为何仅凭注意力热力图无法解释一个头"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:fb9908ea-->
- **位置捷径可伪装成检索**：在重复 32 词元随机模式的 64 词元序列上训练的 1 块模型，仅凭向后看 $31$ 位即可在第二份副本达到 **$100\%$ 准确率**。

<!--en:10bc21cc-->
- **在周期 24 上测试戳破假象**：在 24 词元模式上评估时，其准确率暴跌至 **$1.6\%$（随机水平）**，因为它的头依然盲目盯着偏移 $-31$。

<!--en:52559156-->
::: {.slide title="将多头输出分解为各头贡献之和"}

<!--en:04d93862-->
[可加头分解]{.kicker}

<!--en:fb205b2d-->
- 将 $\mathbf{W}_o \in \mathbb{R}^{d \times H d_h}$ 切分为 $H$ 个列切片 $\mathbf{W}_o^m \in \mathbb{R}^{d \times d_h}$，把多头注意力改写为 $H$ 个独立更新之和：
  $$\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m = \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\big(\mathbf{W}_o^m \mathbf{W}_v^m\big)\,\mathbf{h}_j$$

<!--en:fe47a2e6-->
- **唯有乘积 $\mathbf{W}_o^m \mathbf{W}_v^m$ 起作用**：值投影 $\mathbf{W}_v^m$ 与输出切片 $\mathbf{W}_o^m$ 仅通过其秩 $d_h$ 乘积产生影响。

<!--en:2cc4a47a-->
::: {.slide title="每头两个秩 d_h 矩阵：QK 与 OV"}

<!--en:8475a0cd-->
[QK 与 OV 回路]{.kicker}

<!--en:4a6019dd-->
- 每个宽度为 $d_h$ 的注意力头完全由两个秩 $\le d_h$ 的 $d \times d$ 矩阵决定（Elhage 等，2021）：
  $$\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k, \qquad \mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$$

<!--en:5eeec445-->
- **QK 回路（$\mathbf{W}_{\mathrm{QK}}$）**：决定头关注*何处*（$\alpha_{ij}$）的双线性形式。

<!--en:8c094dee-->
- **OV 回路（$\mathbf{W}_{\mathrm{OV}}$）**：决定向目标位置 $i$ 加上*何种*向量 $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ 的线性算子。

<!--en:f02695e8-->
::: {.slide title="作为共享通信总线的残差流"}

<!--en:50f47a36-->
[残差流]{.kicker}

<!--en:40e02f78-->
- 从词元嵌入 $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$ 出发，每块 $\ell = 1, \ldots, N$ 将各头输出直接累加进位置 $i$ 的运行向量：
  $$\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^{\ell m}\,\mathbf{W}_{\mathrm{OV}}^{\ell m}\,\mathbf{h}_j^{(\ell-1)}$$

<!--en:27aba8c1-->
- **共享读写通道**：每个头经由 QK 与 OV 回路读取 $\mathbf{h}^{(\ell-1)}$ 的子空间并将结果加回 $\mathbf{h}^{(\ell)}$，终点为绑定输出 logit $\mathbf{z}_i = \mathbf{E}\,\mathbf{h}_i^{(N)}$。

<!--en:19d34c3d-->
![每个头通过 QK 回路读取更早的残差流，并通过 OV 回路以加法写入。](../img/mdl-attention-residual-stream.svg){.nostretch width=100%}

<!--en:d2c382f2-->
::: {.slide title="0 层与 1 层注意力能表达什么"}

<!--en:f7765c9c-->
[按深度划分表达力]{.kicker}

<!--en:9453bd78-->
- 将 $N = 1$ 的残差流展开可见 0 层二元语法项与 1 层跳三元语法项：
  $$\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$$

<!--en:16e7e78b-->
- **零块（$N = 0$）**：对称表 $\mathbf{E}\mathbf{E}^\top$（无法表达非对称环）。

<!--en:059fe3a8-->
- **一块（$N = 1$）**：可表达跳三元语法 $x_j \ldots x_i \to x_{\textrm{next}}$，但**无法**补全全新模式 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$，因为 $[\mathrm{B}]$ 的键对其前驱 $[\mathrm{A}]$ 一无所知。

<!--en:cf3141ad-->
::: {.slide title="两层通过 K-组合构成归纳头"}

<!--en:b7379725-->
[两层归纳回路]{.kicker}

<!--en:d1b9888c-->
- 补全 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ 需要**两层通过键通路组合（K-组合）**：

<!--en:cae5455d-->
- **第 1 层（前词元头）**：利用 RoPE 偏移偏好回看 $1$ 步（$j - 1$），将 $\mathbf{W}_{\mathrm{OV}}^{1}\,\mathbf{e}_{[\mathrm{A}]}$ 写入 $[\mathrm{B}]$ 所在位置 $j$ 的残差流 $\mathbf{h}_j^{(1)}$。

<!--en:e2490500-->
- **第 2 层（归纳头）**：其 QK 回路将当前查询 $\mathbf{e}_{[\mathrm{A}]}$ 与写入 $\mathbf{h}_j^{(1)}$ 的该键特征匹配（$\mathbf{e}_{[\mathrm{A}]}^\top \mathbf{W}_{\mathrm{QK}}^{2}\mathbf{W}_{\mathrm{OV}}^{1}\mathbf{e}_{[\mathrm{A}]}$），其 OV 回路再把 $x_j = [\mathrm{B}]$ 复制进输出 logit。

<!--en:aa649f97-->
![两层归纳回路将第 1 层前词元头与第 2 层匹配复制头组合在一起。](../img/mdl-attention-induction-circuit.svg){.nostretch width=100%}

<!--en:5331eb5f-->
::: {.slide title="合成基准：重复随机词元模式"}

<!--en:49023aac-->
[分离上下文检索]{.kicker}

<!--en:2a268c83-->
梯度下降能否找到这一回路？每条序列将长度 $L \in [L_{\min}, L_{\max}]$ 的随机模式平铺为 $64$ 个词元：

<!--en:9f9025b6-->
- **不可预测的第一份副本（$t \le L$）**：每个模式都是全新的，因此第一周期停留在随机水平（交叉熵 $\log 64 \approx 4.16\text{ nats}$，准确率 $1/64 \approx 1.6\%$）。$t = L$ 处的重启词元也是如此：尚无任何重复。

<!--en:2fcd1fab-->
- **可预测的后续副本（$t > L$）**：一旦模式重复，每个词元都可通过查找前文出现位置来预测。

<!--en:8bda1cd7-->
::: {.slide title="陷阱：固定偏移位置捷径"}

<!--en:03853197-->
[为何固定周期会误导]{.kicker}

<!--en:cf794029-->
若在*固定*模式周期 $L = 32$ 的序列上训练**单块**模型（`num_blks=1, bias=True`），会发生什么？

<!--en:0f4800bc-->
**机制陷阱**：在 $L = 32$ 上，单块模型借助 RoPE 下的常偏置查询与键纯粹关注固定偏移 $j - i = -31$，便达到 $1.00$ 准确率（约 $0.1\text{ nats}$）。改在周期 $L = 24$（目标在偏移 $-23$）上测试时，其头仍把超过 $0.9$ 的权重留在偏移 $-31$，准确率崩塌至随机水平 $0.02$。

<!--en:3fc4e0a1-->
::: {.slide title="变周期迫使模型学会基于内容的归纳"}

<!--en:6b1f0238-->
[1 块与 2 块对比实验]{.kicker}

<!--en:83be1b7a-->
每条序列从 $L \in \{16, \ldots, 32\}$ 均匀采样周期，彻底消除固定偏移捷径。以 $5{,}000$ 步 Adam 训练三次两块运行与一次单块对照（`bias=False`）：

<!--en:cb4da30b-->
- **两块攻克检索**：全部三个两块种子均在 $1{,}000$ 至 $3{,}000$ 步之间跌破 $1\text{ nat}$，最终达约 $0.2$～$0.4\text{ nats}$ 与超 $90\%$ 后续副本准确率。

<!--en:ab685f42-->
- **单块失败**：单块对照停滞在 $3.5\text{ nats}$ 以上（约 $10\%$ 准确率）——它最多只能提升前缀中出现过的所有词元的一元集合。

<!--en:035588c3-->
::: {.slide title="归纳头形成过程中的相变"}

<!--en:e7406901-->
[训练动力学]{.kicker}

<!--en:3476cd74-->
- **损失骤降**：在最初一千多步里，两块模型停在接近 $4\text{ nats}$ 的平台上，几乎不优于随机；一旦第 1 块的 OV 输出与第 2 块的 QK 回路对齐，后续副本损失骤降逾 $3\text{ nats}$。

<!--en:3fccc64c-->
- **第一份副本副作用**：恰在相变时刻，第一份副本损失反而略微*升至* $\log 64 \approx 4.16$ 之上：一旦归纳激活，第一周期内偶然重复的词元会诱使模型预测它先前的后继。

<!--en:d6b70a45-->
::: {.slide title="证据层级 1：审视注意力热力图"}

<!--en:a33ee4fe-->
[激活模式]{.kicker}

<!--en:c2c76712-->
- 在周期 $L = 24$ 的测试序列上评估 `model_two`，两块呈现出两种鲜明的几何特征：

<!--en:7ece2c6d-->
- **第 1 块（上排）**：多个头在 $j = i - 1$ 处形成次对角条纹（**前词元头**）。

<!--en:92758ec7-->
- **第 2 块（下排）**：一旦第二份副本于 $i \ge 24$ 开始，全部四个头都在 $j = i + 1 - L = i - 23$ 处形成平行对角条纹（**归纳头**）。

<!--en:4e7cc7bd-->
::: {.slide title="量化前词元头与归纳头得分" layout="tall-output"}

<!--en:d8f4914a-->
[聚合注意力指标]{.kicker}

<!--en:0db6a195-->
`head_scores` 在 $256$ 条 $L \in \{16, \ldots, 32\}$ 的序列上，统计每个头落在前一词元（$j = i - 1$）与可变归纳目标（$i \ge L$ 时的 $j = i + 1 - L$）上的平均注意力权重：

<!--en:88a56f13-->
- **清晰分工**：每次运行中，第 1 块有 $1$～$3$ 个前词元头（得分约 $0.3$ 至 $0.99$）而归纳得分至多 $0.02$；第 2 块的头则把高达 $\approx 0.6$ 的权重直接集中在移动目标 $i + 1 - L$ 上（对比均匀随机 $\approx 0.025$）。

<!--en:5d95262c-->
::: {.slide title="证据层级 2：解读 OV 复制矩阵"}

<!--en:2c4e4ec6-->
[权重空间回路分析]{.kicker}

<!--en:c01b2198-->
- 关注位置 $j$ 唯有在第 2 块 OV 回路提升 $x_j$ 的 logit 时才预测出词元 $x_j$：
  $$C_{ab} \stackrel{\textrm{def}}{=} \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\,\bar{\mathbf{h}}_a$$

<!--en:e96216e6-->
- **复制特征**：若 OV 回路复制词元身份，则第 $a$ 行最大元素落在对角线（$b = a$）上的比例接近 $64$ 个词元的 $100\%$（对比随机初始化的 $1/64 \approx 0.02$）。

<!--en:586f71ce-->
::: {.slide title="OV 复制矩阵结果与两处关键细节" layout="tight"}

<!--en:d10a7fc2-->
[权重检查结果]{.kicker}

<!--en:f9c0b043-->
- **细节 1（残差流对比嵌入）**：第 2 块 OV 矩阵在第 1 块残差流 $\bar{\mathbf{h}}_a$ 上近乎完美复制（对角占比 $0.9$～$1.0$），而在原始嵌入 $\mathbf{e}_a$ 上可靠性差得多（$0.3$ 至近 $1.0$ 不等）——第 2 块同时读取第 1 块 OV 回路变换后的特征（**V-组合**）。

<!--en:56a41d84-->
- **细节 2（复制 $\neq$ 检索）**：单块模型*同样*具有近乎完美的对角 OV 复制矩阵（占比 $\approx 1.00$），但因 QK 回路无法定位目标，准确率仅 $10\%$。

<!--en:11ee6dbd-->
::: {.slide title="证据层级 3：因果头消融"}

<!--en:698dec90-->
[组件干预]{.kicker}

<!--en:550489bb-->
注意力图或权重中的相关性不等于因果性。为检验哪些头因果必要，`ablate` 将所选头的输出投影切片 $\mathbf{W}_o^m$ 置零：

<!--en:dbe88289-->
- **精确加法移除**：因块 $\ell$ 向残差流加上 $\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m$，置零 $\mathbf{W}_o^m$ 可精准删去头 $m$ 的贡献，同时保持其余各头原封不动。

<!--en:1bf71c52-->
- **实验设计**：在第 1 块中对比移除前词元头（得分 $> 0.2$）与移除所有*其他*第 1 块头；在第 2 块中累加移除最强的 $k \in \{1, 2, 3, 4\}$ 个归纳头。

<!--en:dbf62909-->
::: {.slide title="消融结果：必要性、冗余与意外发现" layout="tall-output"}

<!--en:9396f57c-->
[解读干预结果]{.kicker}

<!--en:4e79ed2a-->
- **1. 第 1 块前词元头必要**：移除它们使准确率从 $0.9$ 以上跌至 $0.2$ 以下。

<!--en:ec1d9ea7-->
- **2. 意外——第 1 块“惰性”头同样必要**：移除它们使准确率跌破 $0.15$：第 2 块 OV 复制回路依赖它们的流变换（置零消融也会把流范数推离分布）。

<!--en:7e284b42-->
- **3. 第 2 块冗余**：仅移除单个最强归纳头时准确率仍留于 $0.7$～$0.9$；四个第 2 块头共同分担归纳任务，须一起移除才会跌回随机。

<!--en:feb78033-->
::: {.slide title="上下文学习：泛化至未见模式"}

<!--en:aa006219-->
[单次接触模式补全]{.kicker}

<!--en:0f3c7333-->
- 长度 $24$ 的可能模式高达 $64^{24} \approx 2.2 \times 10^{43}$ 种，模型训练时从未见过任何测试模式，先验上所有词元转移等概率。

<!--en:33c9b25f-->
- **第一份副本（$t < 24$）**：准确率停在随机基线 $1/64 \approx 0.016$。

<!--en:d253f70d-->
- **第二份副本（$t \ge 25$）**：仅凭上下文中的*单次*接触，立刻跃升至约 $0.8$，数位后超过 $0.90$。（在精确重启位 $t = 24$，内容匹配尚未遇到重复词元。）

<!--en:51737fdf-->
::: {.slide title="剖析剩余误差：重复词元"}

<!--en:2362901c-->
[超越单词元匹配]{.kicker}

<!--en:1e62e7eb-->
为何重启后的准确率停在略低于 $100\%$ 的平台？当某词元在 $L$ 词元模式中携不同后继出现 $K > 1$ 次时，仅凭当前词元匹配存在歧义：

<!--en:a5c9ca9c-->
在模式内唯一词元（$K = 1$，占 $70\%$ 位置）上，`model_two` 达到 **$0.97$～$1.00$ 准确率**；在重复词元（$K > 1$，占 $30\%$ 位置）上约达 **$0.7$～$0.9$**，通过结合多词元前缀上下文与 RoPE 距离偏好，大幅超越 $0.47$ 的均匀单词元匹配基线。

<!--en:798a8699-->
::: {.slide title="借由线性注意力实现上下文梯度下降"}

<!--en:164612c3-->
[超越复制]{.kicker}

<!--en:799acb9d-->
- 单个线性注意力头还可在上下文回归任务 $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$ 上执行**一步梯度下降**（Oswald 等，2023）：
  $$\mathbf{w}_1 = \eta \sum_{i=1}^n y_i\,\mathbf{x}_i \;\Longrightarrow\; \hat{y}_q = \sum_{i=1}^n (\mathbf{x}_q^\top \mathbf{x}_i)\,(\eta y_i)$$

<!--en:1beea685-->
- 将样本打包为 $\mathbf{z}_i = [\mathbf{x}_i; y_i]$、查询打包为 $\mathbf{z}_q = [\mathbf{x}_q; 0]$，单次前向传播即可算出 $\hat{y}_q$ 而无需更新模型权重。

<!--en:3dc26334-->
::: {.slide title="机制证据的层级体系"}

<!--en:2f9a0648-->
[可解释性方法论]{.kicker}

<!--en:ef6d62ff-->
对归纳头的探究表明，确立一个回路究竟在计算什么需要多层级证据体系：

<!--en:2afb821a-->
| 诊断探针 | 证据层级 | 确立的结论 | 留白 / 局限 |

<!--en:165f6123-->
| **1. 后续副本损失** | 行为层 | 两块解变周期重复，单块不能 | 未识别任何内部组件或算法 |

<!--en:198df1a6-->
| **2. 周期切换（$32$ $\to$ $24$）** | 输入干预 | 戳破单块模型的固定偏移 $-31$ 捷径 | 探测同时改变了输入分布 |

<!--en:ece3421d-->
| **3. 注意力头得分** | 激活探针 | 第 1 块看 $i-1$；第 2 块看 $i+1-L$ | 只显示头*看向何处*，不显示值*传递什么* |

<!--en:d67fa1b7-->
| **4. OV 复制矩阵（$\mathbf{C}$）** | 权重 + 残差流 | 第 2 块 OV 回路提升被关注词元 logit | 失败的单块对照同样对角（$\approx 1.00$） |

<!--en:3fbcb68d-->
| **5. 置零 / 均值消融** | 因果干预 | 第 1 块两组头与第 2 块头均因果必要 | 置零会偏移流范数（需用均值消融验证） |

<!--en:cb69810b-->
::: {.slide title="概念自测：电路、组合与注意力汇"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:46d623a0-->
检验对 QK/OV 回路与机制干预的理解：

<!--en:e0190e48-->
1. **Q-、K- 与 V-组合**：当第 2 块头计算得分 $\mathbf{h}_i^{(1)\top}\mathbf{W}_{\mathrm{QK}}^{2}\mathbf{h}_j^{(1)}$ 时，归纳回路为何依赖 **K-组合**（$\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2} \mathbf{W}_{\mathrm{OV}}^{1} \mathbf{e}_{x_{j-1}}$）而非 Q-组合？

<!--en:be054e6e-->
2. **注意力汇点**：在预训练大语言模型中，许多头在几乎所有查询上都将 $> 80\%$ 权重放在首个词元（`<bos>`）上。在宣称 `<bos>` 携带关键语义信息之前，应先测量哪两个量？

<!--en:80a9ac2a-->
3. **零块二元语法环**：为何采用绑定嵌入/反嵌入 logit $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$ 的 0 块模型，永远无法让 `t` $\to$ `h` $\to$ `e` $\to$ `␣` $\to$ `t` 各自成为所在词元的首选预测后继？

<!--en:557b98b6-->
**答案**：

<!--en:cb459024-->
1. 因为目标位置 $i$ 的查询正是当前词元 $x_i = [\mathrm{A}]$ 本身（$\mathbf{e}_{x_i}$），而源位置 $j$（$x_j = [\mathrm{B}]$）的*键*必须包含第 1 块 OV 写入的“前驱为 $x_{j-1} = [\mathrm{A}]$”这一特征。

<!--en:5f082b48-->
2. (1) OV 输出向量的范数 $\|\mathbf{W}_{\mathrm{OV}}\mathbf{h}_{\langle\mathrm{bos}\rangle}\|$（对吸收多余 softmax 质量的**注意力汇点**而言近乎为零）；(2) 消融该头后的损失变化。

<!--en:03759624-->
3. 要让 $b \neq a$ 胜过 $a$ 的自 logit $\mathbf{e}_a^\top\mathbf{e}_a$，柯西–施瓦茨不等式要求 $\|\mathbf{e}_b\| > \|\mathbf{e}_a\|$，这无法沿闭合环 $\|\mathbf{e}_{\texttt{t}}\| < \|\mathbf{e}_{\texttt{h}}\| < \|\mathbf{e}_{\texttt{e}}\| < \|\mathbf{e}_{\texttt{␣}}\| < \|\mathbf{e}_{\texttt{t}}\|$ 成立。

<!--en:983eec02-->
::: {.slide title="小结：注意力电路与归纳头"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:aeaee6e3-->
| 概念 / 回路 | 数学表达式 | 秩 / 深度要求 | 在序列模型中的机制角色 |

<!--en:1e60822f-->
| **QK 回路** | $\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k$（或 $\mathbf{W}_q^\top \mathbf{R}_{j-i}\mathbf{W}_k$） | 秩 $\le d_h$（$d \times d$） | 决定头关注*何处*（$\alpha_{ij}$） |

<!--en:fdced10b-->
| **OV 回路** | $\mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$ | 秩 $\le d_h$（$d \times d$） | 决定向目标 $i$ 写入*何种*向量 $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ |

<!--en:c27e0c05-->
| **残差流** | $\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m, j \le i} \alpha_{ij}^{\ell m}\mathbf{W}_{\mathrm{OV}}^{\ell m}\mathbf{h}_j^{(\ell-1)}$ | 宽度 $d$ 的共享向量总线 | 让深层得以读取并组合浅层各头的输出 |

<!--en:de8c0681-->
| **跳三元语法** | $\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$ 经 $\alpha_{ij}^m$ 加权 | $N = 1$ 层注意力 | 实现 $x_j \ldots x_i \to x_{\textrm{next}}$ 与单词元复制 |

<!--en:e6cb6b33-->
| **归纳回路** | K-组合 $\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2m'} \mathbf{W}_{\mathrm{OV}}^{1m} \mathbf{e}_{x_{j-1}}$ | **$N \ge 2$ 层注意力** | 补全全新上下文模式 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ |

<!--en:e0c67418-->
| **复制矩阵与消融** | $C_{ab} = \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\bar{\mathbf{h}}_a$；置零/均值 $\mathbf{W}_o^m$ | 权重 + 干预 | 区分真实因果回路与注意力汇点及捷径 |
