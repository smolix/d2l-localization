<!--en:34366326-->
# 混合专家（MoE）

<!--en:24e56bf8-->
在稠密 Transformer（:numref:`sec_scaling-laws`）中，每个词元都要使用全部参数：将模型容量 $N \approx 12 L d^2$ 翻倍，训练成本（$6 N$ FLOPs/词元）与推理计算量（$2 N$ FLOPs/词元）也会随之翻倍。我们能否在不增加每个词元执行的激活参数量 $N_{\textrm{active}}$ 的前提下，扩大模型存储的参数容量 $N_{\textrm{total}}$？

<!--en:bd9da652-->
回顾 :numref:`sec_transformer-block`，前馈网络占据了稠密块三分之二的参数（$12 d^2$ 中的 $8 d^2$），并且**逐位置**独立作用于每个词元向量 $\mathbf{x} \in \mathbb{R}^d$。**稀疏混合专家**（MoE）层 :cite:`Jacobs.Jordan.Nowlan.ea.1991,Shazeer.Mirhoseini.Maziarz.ea.2017,Lepikhin.Lee.Xu.ea.2021,fedus2022switch` 正是利用了这种独立性（:numref:`fig_moe-layer`）：它用一组 $E$ 个并行 FFN **专家** $\{\textrm{FFN}_1, \dots, \textrm{FFN}_E\}$ 替换块中的单个 FFN，并用一个轻量级线性**路由器** $\mathbf{W}_r \in \mathbb{R}^{d \times E}$ 将每个词元 $\mathbf{x}$ 仅分派给其得分最高的 top-$k$ 个专家（$1 \le k \ll E$）。

<!--en:248a3558-->
## 条件计算：存储参数与激活参数

<!--en:aa179bba-->
在一个 $L$ 层混合专家（MoE）Transformer 中，若每个块包含 $P_{\textrm{attn}}$ 个注意力参数、$E$ 个中间宽度为 $w$ 的路由 SwiGLU 专家（每个专家 $P_{\textrm{exp}} = 3 d w$ 个参数）以及 $E_{\textrm{shared}}$ 个始终激活的共享专家 :cite:`Dai.Deng.Zhao.ea.2024`，那么全部 $E + E_{\textrm{shared}}$ 个专家都必须存放在显存中（$N_{\textrm{total}}$），但每个词元只执行 $k + E_{\textrm{shared}}$ 个专家（$N_{\textrm{active}}$）：

<!--en:85cc1f35-->
注意 $N_{\textrm{total}}$ 与 $N_{\textrm{active}}$ 分别支配不同的系统资源：

<!--en:da877742-->
- **单词元浮点运算量**（训练与预填充）随 **$N_{\textrm{active}}$** 缩放（$C_{\textrm{train}} \approx 6 N_{\textrm{active}} D$）。

<!--en:ba734586-->
- **显存容量**随 **$N_{\textrm{total}}$** 缩放，因为全部 $E$ 个专家都必须常驻设备显存。

<!--en:df01466a-->
- **批处理解码带宽**：在批量大小 $B = 1$ 时，单个词元只需从 HBM 流式读取 $k$ 个专家（$N_{\textrm{active}}$ 字节权重）。但跨 $B$ 个词元的批量时，不同词元会激活不同专家：一旦 $B \gg E / k$，几乎全部 $E$ 个专家都会被批量中至少一个词元触及，因此每步解码要从 HBM 流式读取近乎 **$N_{\textrm{total}}$** 字节权重，而执行的浮点运算仅 $2 B N_{\textrm{active}}$ 次。

<!--en:eb75457c-->
## 混合专家层

<!--en:3e736b30-->
### Top-$k$ 路由

<!--en:6534e9aa-->
对每个词元 $\mathbf{x} \in \mathbb{R}^d$，路由器计算概率 $\mathbf{p}(\mathbf{x}) = \textrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$，选出得分最高的 $k$ 个专家集合 $T(\mathbf{x}) \subset \{1, \dots, E\}$，直接保留其原始概率作为权重 $g_e(\mathbf{x}) = p_e(\mathbf{x})$（在 $T(\mathbf{x})$ 上重新归一化会让 top-1 路由器失去梯度；见练习 :exref:`ex_moe-router-gradient`），并形成加权和：

<!--en:2c19b664-->
![含八个专家、每词元激活其中两个的混合专家层。路由器为每个专家打分。概率最高的两个专家运行，其输出按各自概率加权后相加。其余六个专家虽保存在显存中，但对该词元不做任何计算。](../img/mdl-transformers-moe.svg)

<!--en:5ed65233-->
### 将词元分派至固定容量的专家缓冲区

<!--en:307a0d85-->
在编译或分布式训练中，针对含 $n$ 个词元的批量，每个专家 $e \in \{1, \dots, E\}$ 预分配容量为 $S = \lceil \gamma \cdot n k / E \rceil$ 个槽位的固定缓冲区，其中 $n k / E$ 是完全均衡时每个专家的负载，$\gamma \ge 1$ 称为**容量因子**（设 $\gamma = E$ 则 $S = n k$，从而禁用丢弃）。如果指向专家 $e$ 的词元–专家指派超过 $S$ 条，超出部分会被**丢弃**（对 :eqref:`eq_moe-layer` 贡献为零，相应词元直接经外围块的残差跳跃连接通过）。:numref:`fig_mdl-transformers-moe-capacity` 追踪了六个词元经历这一分派的过程。

<!--en:2f9ece0f-->
![将六个词元按 top-2 分派给四个专家，容量因子 $\gamma = 1.25$，因此每个专家有 $S = 4$ 个槽位。指派按词元顺序在各专家处排队。发往专家 1 的第 5、第 6 条指派超出其 $S$ 个槽位而被丢弃，因此词元 5 和 6 只获得各自的第二专家。若某词元的全部指派均被丢弃，则仅保留其残差。](../img/mdl-transformers-moe-capacity.svg)

<!--en:95562f67-->
`MoELayer` 实现了路由器、向容量 $S$ 槽位缓冲区的分派以及丢弃规则：

<!--en:1c2d7f25-->
两个小工具函数 `moe_layers(model)` 与 `active_params(model)` 负责收集网络中全部 `MoELayer` 子模块，并统计单个词元前向传播参与的参数量（专家库的 $k / E$ 加上全部共享参数）：

<!--en:d1b18641-->
由于 `d2l.TransformerBlock`（:numref:`sec_transformer-block`）接受 `ffn_factory` 钩子，用 8 专家 Top-2 `MoELayer` 替换稠密 FFN 只需传入一行 lambda：

<!--en:25f1d284-->
## 路由坍缩与负载均衡

<!--en:b9e50d4b-->
### 负载不均与正反馈

<!--en:93613a2b-->
即便在初始化时，随机路由器权重也会把更多词元送往某些专家而非另一些。若训练时不加负载均衡机制，**正反馈循环**会将这种不对称放大为**路由坍缩** :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`：第 1 步收到更多词元的专家获得更大的梯度更新，第 2 步降低语言建模损失更快，第 3 步被 $\nabla_{\mathbf{W}_r}\mathcal{L}$ 奖励以更高的路由器 logit。若放任不管，该循环最终会让少数专家占据绝大多数 top-$k$ 槽位，而其余专家因收到的词元过少而什么也学不到。

<!--en:d4a80d0c-->
### 两种方案：辅助均衡损失对比无损失偏置控制器

<!--en:7c05ef14-->
1. **Switch 辅助负载均衡损失** :cite:`fedus2022switch`：令 $f_e = \frac{1}{n k} \sum_{t=1}^n \mathbb{I}[e \in T(\mathbf{x}_t)]$ 表示含 $n$ 个词元的批量中分派给专家 $e$ 的路由槽位经验比例，令 $\bar{p}_e = \frac{1}{n}\sum_{t=1}^n p_e(\mathbf{x}_t)$ 表示赋予专家 $e$ 的平均路由器概率。在训练损失中加入 $\alpha \mathcal{L}_{\textrm{aux}}$，其中

   $$
   \mathcal{L}_{\textrm{aux}} \;=\; E \sum_{e=1}^{E} f_e \, \bar{p}_e,
   $$
   :eqlabel:`eq_moe-aux`

   对高负载专家（大 $f_e$）的高概率 $\bar{p}_e$ 施加惩罚，并在对所有 $e$ 满足 $f_e = 1/E$ 时达到最小值 $\mathcal{L}_{\textrm{aux}} = 1$。

<!--en:847f4a3b-->
2. **无损失动态路由器偏置控制**（:citet:`Wang.Gao.Zeng.ea.2024`，DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` 采用）：由于 $\nabla \mathcal{L}_{\textrm{aux}}$ 即使在专业化能降低语言建模损失时也会把词元表示推向均匀路由，该方法在不引入辅助梯度的情况下均衡负载（DeepSeek-V3 仅在其旁保留一个极小的序列级均衡损失）。具体而言，每个专家维护一个不可微的选择偏置 $b_e$，*仅*在 top-$k$ 选择内部加上（$T(\mathbf{x}) = \textrm{argtop}_k(\mathbf{p}(\mathbf{x}) + \mathbf{b})$，保持门控权重 $g_e(\mathbf{x})$ 无偏），并在每步后由速率为 $\eta_b$ 的符号控制器更新：

   $$
   b_e \;\leftarrow\; b_e \;+\; \eta_b \, \textrm{sign}\!\left(\frac{1}{E} - f_e\right).
   $$
   :eqlabel:`eq_moe-bias`

<!--en:26e114bc-->
### 负载均衡方法对比

<!--en:3f0fa347-->
我们为 `MoELayer` 添加 `balance(rate)`，并在 WikiText-103 上用 2 块字节级 `GPT`（$E = 8, k = 1$，每个专家均为全宽 FFN，从而 1 个激活专家等价于 1 个稠密 FFN）训练 800 步，对比五种配置：（1）初始化，（2）无均衡，（3）**冻结路由器**对照（检验坍缩是否需要路由器–专家反馈），（4）Switch 辅助损失（$\alpha = 0.01$），以及（5）无损失偏置控制（$\eta_b = 10^{-2}$）：

<!--en:3c250a3e-->
为了检查验证集上的路由均衡情况，`evaluate_moe` 记录验证交叉熵、排序后的各专家词元份额以及被丢弃指派的比例，而 `measure` 将配置容量因子下的验证损失与无截断缓冲区（$S = n k$，零丢弃）对比：

<!--en:f152b65b-->
接下来，我们加载 `WikiText103` 并定义宽度为 $d = 128$ 的 2 块字节级 `GPT` `small_gpt`（当 `capacity_factor=None` 时使用稠密 FFN，否则使用 8 专家 Top-1 `MoELayer`），同时定义用于冻结路由器对照组的 `freeze_router`：

<!--en:7a6ad75b-->
驱动函数 `balancing_run` 在选定均衡方案下以容量因子 $\gamma = 1.25$ 训练全新的 `small_gpt` `num_steps=800` 步，并返回 `measure` 摘要：

<!--en:43f73fe0-->
对五种均衡方案各跑两个独立随机种子，制表呈现它们的验证损失（含缓冲区丢弃与不含丢弃）、峰值专家负载与丢弃率：

<!--en:faf6c013-->
将两个 MoE 层平均后的排序专家词元份额与均匀 $1/8 = 12.5\%$ 参考线一同绘制，直观展示两种均衡机制如何防止路由坍缩：

<!--en:178bd4bc-->
不加均衡（`no balancing`）时，最忙的 3 个专家抢占了约 $70\%$ 的路由词元，而最闲的专家几乎颗粒无收；在容量因子 $\gamma = 1.25$ 下，四分之一到三分之一的指派遭到丢弃。冻结路由器（`frozen router`）最终偏斜略轻，但全新模型（`initialization`）本身就几乎和无均衡模型一样失衡，说明在这一规模下大部分偏斜来自输入分布而非专家学习与路由器更新之间的反馈；每行两次运行不足以区分二者（见练习 :exref:`ex_moe-feedback`）。相比之下，Switch 辅助损失与无损失偏置控制器都能将每个专家稳定在理想的 $1/E = 12.5\%$ 份额附近（最忙专家不超过其两倍，在 $\gamma = 1.25$ 下丢弃率至多几个百分点）。

<!--en:d9f18bcb-->
## 混合专家语言模型

<!--en:dc45bb73-->
### 匹配激活参数下的 MoE GPT 对比稠密 GPT

<!--en:a5bbc824-->
在 WikiText-103 上训练 6,000 步，将负载均衡的 8 专家 Top-1 MoE GPT（$N_{\textrm{active}} = 0.43\textrm{M}$，$N_{\textrm{total}} = 2.26\textrm{M}$）与**激活参数量及单词元浮点运算量完全相同**的稠密 GPT（$N_{\textrm{active}} = N_{\textrm{total}} = 0.43\textrm{M}$）对比，即可展示稀疏条件容量的 IsoFLOP 优势：

<!--en:7cad27bf-->
用 Switch 辅助损失（$\alpha = 0.01$）对两个模型各运行两次独立的 $6{,}000$ 步训练，并每 $250$ 步评估一次验证损失，追踪稀疏模型何时反超稠密基线：

<!--en:cfcab959-->
MoE 模型起步落后于稠密模型，但在前 2,000 步内即完成反超，最终在相同的单词元浮点运算开销下验证交叉熵低约 0.05 奈特。

<!--en:44ce90f9-->
### 已发布模型中的细粒度与共享专家

<!--en:8ddbd8ab-->
近期前沿 MoE 家族（:numref:`tab_moe-experts`）从两方面改进了 Mixtral 8x7B 粗粒度的 8 专家 Top-2 配方（:numref:`fig_moe-fine-grained`）：

<!--en:0bb64234-->
1. **细粒度专家切分**：将 $E$ 个全宽专家各自切分为 $m$ 个宽度为 $w / m$ 的专家，并将每个词元路由至 $m E$ 个专家中的 $m k$ 个；这保持存储与激活参数量不变，同时极大扩展了不同的激活专家组合数——例如在 $m = 4$ 时从 $\binom{16}{2} = 120$ 跃升至 $\binom{64}{8} \approx 4.4 \times 10^9$。已发布模型走得更远，采用 $128$–$256$ 个专家并激活其中 $4$–$8$ 个，同时也降低了激活比例。

<!--en:173fe92a-->
2. **共享专家** :cite:`Dai.Deng.Zhao.ea.2024`：专设 $E_{\textrm{shared}} \ge 1$ 个窄专家在*每个*词元上无需路由即始终执行，让共享专家吸收通用的语法与格式变换，使路由专家能够专业化而避免冗余。

<!--en:af320cbc-->
![使用相同专家参数量的三种方式。每个方框代表一个专家，其宽度与大小成正比，高亮专家为单个词元选中的专家。顶行：16 个专家，每词元使用 2 个。中行：相同参数量拆为 64 个四分之一宽度的专家，每词元使用 8 个。底行：其中一个窄专家变为每词元必用的共享专家，每个词元再从其余 63 个中选 7 个。三行存储及每词元使用的参数量完全相同。](../img/mdl-transformers-moe-fine.svg)

<!--en:1192adf1-->
: 已发布混合专家语言模型的路由专家配置。

<!--en:09647520-->
| 模型 | 每层专家数（$E$） | 激活数 $k$ | 专家宽度 / $d$ | 共享专家 | 存储 / 激活参数 |

<!--en:8775ba36-->
| Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` | 8 | 2 | 3.5 | 无 | 46.7B / 12.9B = 3.6 |

<!--en:45fd708e-->
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | 256 | 8 | 0.29 | 1 | 671B / 37B = 18 |

<!--en:a43da2b6-->
| Qwen3-235B :cite:`Yang.Li.Yang.ea.2025` | 128 | 8 | 0.38 | 无 | 235B / 22B = 11 |

<!--en:477bf832-->
| gpt-oss-120b :cite:`OpenAI.2025` | 128 | 4 | 1.0 | 无 | 117B / 5.1B = 23 |

<!--en:30ac03ff-->
## 小结

<!--en:e431bc08-->
**混合专家**（MoE）层（:eqref:`eq_moe-layer`）用 $E$ 个路由专家 FFN 替换稠密 FFN，每个词元仅激活得分最高的 $k \ll E$ 个专家，从而将**存储参数量 $N_{\textrm{total}}$**（显存容量）与**激活参数量 $N_{\textrm{active}}$**（单词元浮点运算量）解耦。没有负载均衡时，专家利用率会严重偏斜：大部分偏斜在初始化时即已存在，而路由器与专家之间的正反馈可能将其放大为**路由坍缩**；**Switch 辅助损失** $\mathcal{L}_{\textrm{aux}} = E \sum_e f_e \bar{p}_e$（:eqref:`eq_moe-aux`）与**无损失动态路由器偏置** $b_e \leftarrow b_e + \eta_b \textrm{sign}(1/E - f_e)$（:eqref:`eq_moe-bias`）都能将专家负载维持在 $1/E$ 附近。在匹配激活参数量与训练浮点运算量下，负载均衡的 MoE 语言模型能达到低于稠密 GPT 的验证交叉熵。近期开源权重 MoE 架构（:numref:`tab_moe-experts`）进一步将专家切分为**细粒度**专家库（$E \in [128, 256], k \in [4, 8]$）以扩展组合专业化，并常配以始终激活的**共享专家**（:numref:`fig_moe-fine-grained`）。

<!--en:2294243a-->
## 练习

<!--en:db75659d-->
1. **$k = 1$ 与 $k > 1$ 重归一化下的路由器梯度**。许多混合专家（MoE）层会按选中概率之和重新归一化：$g_e(\mathbf{x}) = p_e(\mathbf{x}) / \sum_{j \in T(\mathbf{x})} p_j(\mathbf{x})$。
   1. 证明：若在 $k = 1$ 时同样施加这一重归一化，则 $g_{e^*}(\mathbf{x}) = p_e(\mathbf{x}) / p_e(\mathbf{x}) \equiv 1$ 为常数，从而 $\partial \textrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$，路由器永远收不到任务损失梯度。
   2. 在代码中验证 `MoELayer` 通过直接以原始概率加权每个选中专家（即与 Switch Transformer :cite:`fedus2022switch` 一样令 $g_{e^*}(\mathbf{x}) = p_{e^*}(\mathbf{x})$）避免了这一问题。
   :exlabel:`ex_moe-router-gradient`

<!--en:e3657d89-->
2. **Switch 辅助损失的最小值与梯度**。考虑 $\mathcal{L}_{\textrm{aux}} = E \sum_{e=1}^E f_e \bar{p}_e$（:eqref:`eq_moe-aux`），其中 $f_e$ 视为截断梯度常数且 $\sum_e \bar{p}_e = 1$。
   1. 计算关于词元 $t$ 的路由器 logit $s_{t,e} = (\mathbf{x}_t \mathbf{W}_r)_e$ 的偏导数 $\partial \mathcal{L}_{\textrm{aux}} / \partial s_{t,e}$，并证明其为零当且仅当所有经验负载相等（$f_1 = \dots = f_E = 1/E$）。
   2. 利用柯西–施瓦茨不等式证明：当 $\bar{p}_e = f_e$ 时，$\mathcal{L}_{\textrm{aux}} \ge 1$，等号成立当且仅当 $f_e = 1/E$；并求在完全坍缩至单一专家（$f_1 = \bar{p}_1 = 1$）时它的最大值 $E$。

<!--en:318fbb8d-->
3. **分离正反馈与输入分布偏斜**。在 `balancing_run` 中比较 `frozen router` 与 `no balancing` 在第 $100, 200, 400, 800$ 步的表现。从全新模型的最忙专家份额（在此字节级模型中已约占三分之一）出发，在足够多的随机种子下，可训练路由器的最忙专家份额是否比冻结路由器偏离得更远？如果将所有专家输出投影 `W_2` 初始化为零、使所有专家在早期步骤产生相同输出，又会发生什么？
   :exlabel:`ex_moe-feedback`

<!--en:e5a146b3-->
4. **无损失偏置控制器的步长动力学**。以 `bias_rate` $\eta_b \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ 运行 `balancing_run`，并绘制最忙专家份额与验证损失随训练步数的变化。为什么过大的控制器步长（$\eta_b = 10^{-1}$）会导致专家负载在步与步之间剧烈振荡？
   :exlabel:`ex_moe-bias-controller`

<!--en:41fd2669-->
5. **极小数据区间下 MoE 的过拟合**。重复 6,000 步的 `dense` 对比 `MoE` 实验（:numref:`subsec_moe-gpt`），但将 `data.train` 限制为仅前 $65{,}536$ 字节（$64\textrm{ KB}$），使模型反复遍历同一段文本数百次。绘制 `dense` 与 `MoE` 的训练损失和验证损失：尽管两者每词元浮点运算量完全相同，为什么 $2.26\textrm{M}$ 参数的 MoE 记住小语料的速度快得多，而且比 $0.43\textrm{M}$ 参数的稠密模型更早开始过拟合？
   :exlabel:`ex_moe-data-regime`

<!--en:6fc416a1-->
6. **固定预算下的共享专家与细粒度切分**。实现一个 `SharedMoELayer`，运行 1 个宽度为 $w$ 的始终激活共享专家以及 $E$ 个宽度为 $w$ 的路由专家中的 Top-$k$，并在 `small_gpt` 中匹配存储与激活专家宽度（每块存储 $16 \times 170$、激活 $2 \times 170$）的前提下比较三种 FFN 配置：（a）粗粒度 $E = 8, k = 1, w = 340$，（b）中粒度 $E = 16, k = 2, w = 170$，以及（c）细粒度 + 共享 $E_{\textrm{shared}} = 1, E = 15, k = 1, w = 170$。比较它们在 800 步后的验证损失。
   :exlabel:`ex_moe-granularity`

<!--en:1af279af-->
[讨论](https://d2l.discourse.group/t/36779)

<!--en:273e2ae0-->
稀疏混合专家（MoE）Transformer<br>**存储容量对比激活容量 · top-k 路由 · 固定容量缓冲区 · 辅助损失对比偏置控制 · 细粒度与共享专家**

<!--en:af715f66-->
::: {.slide title="打破容量与 FLOPs 的绑定"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:27131ec9-->
- **稠密 Transformer**：每个词元都要乘以全部权重矩阵（$N_{\text{active}} = N_{\text{total}}$）。

<!--en:c9350e15-->
- **稀疏混合专家（MoE）**：用一组 $E$ 个并行 FFN **专家**替换每个块的 FFN（$12d^2$ 参数中的 $8d^2$），并将每个词元仅路由给其 top-$k$ 个专家（$1 \le k \ll E$）。

<!--en:e552c184-->
- **前沿规模**：`DeepSeek-V3` 存储 **$671\text{B}$** 参数，但每个词元仅激活 **$37\text{B}$**。

<!--en:91b963aa-->
::: {.slide title="混合专家层内的 Top-k 路由"}

<!--en:77065343-->
[MoE 层剖析]{.kicker}

<!--en:2904a6ec-->
- **线性路由器（$\mathbf{W}_r \in \mathbb{R}^{d \times E}$）**：将词元 $\mathbf{x} \in \mathbb{R}^d$ 映射为专家概率 $\mathbf{p}(\mathbf{x}) = \mathrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$。

<!--en:9c114451-->
- **稀疏 top-$k$ 选择**：挑出得分最高的 $k$ 个专家索引集 $\mathcal{T}_k(\mathbf{x}) \subset \{1, \dots, E\}$ 并求加权和：
  $$\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x}) \, \mathrm{FFN}_e(\mathbf{x})$$

<!--en:61921192-->
- **未选中专家零计算**：其余 $E - k$ 个专家留在显存中，不对词元 $\mathbf{x}$ 执行任何浮点运算。

<!--en:7267810b-->
::: {.slide title="存储参数（N_total）对比激活参数（N_active）"}

<!--en:90b25bbf-->
[参数核算]{.kicker}

<!--en:daa4bf74-->
在含 $E$ 个中间宽度为 $w$ 的路由 SwiGLU 专家（每专家 $3 d w$ 权重）和 $E_{\text{shared}}$ 个始终激活共享专家的 $L$ 块 MoE 中：

<!--en:9636f9fa-->
| 资源 / 瓶颈 | 主导量 | 原因 |

<!--en:87c40101-->
| **训练与预填充 FLOPs** | **$N_{\text{active}}$** | 每个词元仅执行 $k + E_{\text{shared}}$ 个专家（$C \approx 6 N_{\text{active}} D$） |

<!--en:778bb19f-->
| **GPU 显存容量** | **$N_{\text{total}}$** | 全部 $E + E_{\text{shared}}$ 个专家均须常驻设备 HBM |

<!--en:330811ea-->
| **批处理解码带宽** | **$N_{\text{active}} \to N_{\text{total}}$** | 当批量大小 $B \gg E/k$ 时，批量内词元并集几乎触及全部 $E$ 个专家 |

<!--en:3dc567eb-->
::: {.slide title="路由器如何经离散 Top-k 选择学习"}

<!--en:f575a4a5-->
[路由器梯度]{.kicker}

<!--en:0da5a734-->
- **可微门控 $p_e(\mathbf{x})$**：对每个选中专家 $e \in \mathcal{T}_k(\mathbf{x})$，链式法则穿过标量权重 $p_e(\mathbf{x})$ 求导：
  $$\frac{\partial \mathcal{L}}{\partial p_e(\mathbf{x})} = \bigl(\nabla_{\mathrm{MoE}(\mathbf{x})} \mathcal{L}\bigr)^\top \mathrm{FFN}_e(\mathbf{x})$$

<!--en:3ce8554a-->
- **关键的 $k = 1$ 重归一化陷阱**：若在 **$k = 1$** 时重新归一化，则 $g_{e^*} = p_{e^*} / p_{e^*} \equiv 1$，导致 $\partial \mathrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$，路由器完全学不到东西。

<!--en:bbbf4e86-->
::: {.slide title="固定容量缓冲区与词元丢弃"}

<!--en:e69063d2-->
[编译分派]{.kicker}

<!--en:83ebf274-->
- **静态缓冲区容量 $S$（$\gamma \ge 1$）**：编译后的 GPU/TPU 内核预分配形状为 $(E, S, d)$ 的静态缓冲区：
  $$S = \left\lceil \gamma \cdot \frac{n k}{E} \right\rceil$$
  其中 $\gamma = 1.25$ 在均匀负载之上提供 $25\%$ 的缓冲余量。

<!--en:8af8fa7c-->
- **溢出与词元丢弃**：队列位置 $\text{rank} \ge S$ 的指派被丢入哑溢出槽位，原样经残差流通过。

<!--en:672a83d2-->
::: {.slide title="向量化分派、批量 SwiGLU 与汇聚" only="pytorch"}

<!--en:c6695647-->
[MoELayer 实现]{.kicker}

<!--en:43ebfe90-->
`MoELayer.forward` 通过独热累积和为每个词元的队列位置编号，将词元散布到 `buf`（以槽位 `E * S` 作为哑溢出汇），用一次批量 `bmm` 运行全部 $E$ 个专家，再将结果汇聚回来：

<!--en:b4d27d1a-->
::: {.slide title="向量化分派、批量 SwiGLU 与汇聚" only="jax"}

<!--en:c6695647-2-->
[MoELayer 实现]{.kicker}

<!--en:ea3ed559-->
`MoELayer.__call__` 通过独热累积和为每个词元的队列位置编号，将词元散布到 `buf`（`mode='drop'` 忽略越界槽位 `E * S`），并行运行全部 $E$ 个专家，再汇聚结果（`mode='fill', fill_value=0`）：

<!--en:5088346f-->
::: {.slide title="将 MoELayer 接入 TransformerBlock"}

<!--en:c6695647-3-->
[MoELayer 实现]{.kicker}

<!--en:a9080f6a-->
::: {.slide title="路由失衡的成因：偏斜与反馈"}

<!--en:cb26526d-->
[路由坍缩]{.kicker}

<!--en:fbf5fe9d-->
- **1. 输入分布偏斜（$t = 0$）**：高频字节（`' '` 占 WikiText-103 的 $18.9\%$，已超 $\gamma / E = 15.6\%$）与共享均值表示把初始 logit 推向 1–2 个专家。

<!--en:5ab3ab07-->
- **2. 强者愈强的正反馈**：最忙的专家获得更多梯度更新、更快降低损失，并被 $\nabla_{\mathbf{W}_r}\mathcal{L}$ 赋予更高的 $p_e(\mathbf{x})$，可能令空闲专家因词元太少而无法学习。

<!--en:6c9e9e07-->
::: {.slide title="对策 1：Switch 辅助负载均衡损失"}

<!--en:be4be804-->
[辅助损失均衡]{.kicker}

<!--en:2e72ebb6-->
- Switch Transformer（Fedus 等，2022）添加辅助惩罚 $\alpha \mathcal{L}_{\text{aux}}$（$\alpha = 0.01$）：
  $$\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e \, \bar{p}_e$$

<!--en:269efbe3-->
- 由于 $f_e$ 截断梯度而 $\bar{p}_e$ 可微，$\partial \mathcal{L}_{\text{aux}} / \partial \bar{p}_e = E f_e$ 会压低过载专家（$f_e > 1/E$），在均匀路由下达到最小值 $\mathcal{L}_{\text{aux}} = 1$。

<!--en:6e564aec-->
::: {.slide title="对策 2：无损失动态路由器偏置控制"}

<!--en:10321f9c-->
[无损失均衡]{.kicker}

<!--en:89ca26c4-->
- **DeepSeek-V3 无损失偏置控制器（Wang 等，2024）**：
  $$\mathcal{T}_k(\mathbf{x}) = \operatorname{argtop}_k\bigl(\mathbf{p}(\mathbf{x}) + \mathbf{b}\bigr), \qquad b_e \leftarrow b_e + \eta_b \, \mathrm{sign}\!\left(\frac{1}{E} - f_e\right)$$

<!--en:5e3ccfba-->
- *仅*平移 $\operatorname{argtop}_k$ 选择阈值，同时令 $\sum_{e \in \mathcal{T}_k} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ 中的门控权重 $p_e(\mathbf{x})$ 完全无偏（零梯度干扰）。

<!--en:d41c67a5-->
::: {.slide title="在 WikiText-103 上对比五种路由方案"}

<!--en:76b1be05-->
[负载均衡消融]{.kicker}

<!--en:d448e109-->
在五种路由配置（各两个种子）下训练 2 块、8 专家 Top-1 字节级 GPT（$d = 128, \gamma = 1.25$）$800$ 步：

<!--en:060e7293-->
- **无均衡与初始偏斜**：`initialization` 与 `no balancing` 都将均匀份额的 $2.4\text{--}3.9\times$（全部词元的 $30\%\text{--}49\%$）送往最忙的单个专家，并丢弃 **$20\%\text{--}36\%$** 的指派。

<!--en:acd2e83c-->
- **两种对策均治愈坍缩**：`auxiliary loss`（$\alpha = 0.01$）与 `bias controller`（$\eta_b = 0.01$）都将最忙专家压在理想份额的 $2\times$ 以下，丢弃率至多几个百分点，并将验证损失降低约 **$0.1\text{--}0.25\text{ nats/byte}$**。

<!--en:83d09c9d-->
::: {.slide title="可视化各方法下的专家负载份额"}

<!--en:b9b5f205-->
[负载分布]{.kicker}

<!--en:f83096b3-->
- **排序后的专家份额（从最忙专家 1 到最闲专家 8）**：在 `no balancing`（`C0`）下，前 3 个专家占据约 $70\%$ 的词元，最闲专家几乎为零。

<!--en:1703a36c-->
- **均匀利用（$1/8 = 12.5\%$）**：Switch 辅助损失（`C1`）与无损失偏置控制器（`C2`）在全部 8 个专家上均紧贴 $12.5\%$ 的水平黑线。

<!--en:8142aabb-->
::: {.slide title="IsoFLOP 设置：8 专家 MoE 对比匹配稠密 GPT"}

<!--en:0be646cb-->
[对照基准设置]{.kicker}

<!--en:46779968-->
在**完全相同的激活参数量与单词元 FLOPs** 下，稀疏条件容量能否胜过稠密 Transformer？在 $6{,}000$ 步（$49\text{M}$ 字节）上对比 2 块稠密 GPT 与 8 专家 Top-1 混合专家（MoE）GPT（$\gamma = 2$）：

<!--en:3865b339-->
- **相同的激活计算量（每词元 $0.43\text{M}$ 激活参数）**：在两个模型中，每个词元执行的注意力与 FFN 矩阵乘法次数完全相同。

<!--en:9ebf95a8-->
- **$5.3\times$ 存储参数容量**：MoE 模型存储 $2.26\text{M}$ 参数（每层 $8$ 个而非 $1$ 个专家 FFN），同时使用容量因子 $\gamma = 2$ 以免早期高频字节突发导致指派被丢弃。

<!--en:1b75025a-->
::: {.slide title="MoE 在相同激活 FLOPs 下反超稠密 GPT"}

<!--en:b8b7c7a0-->
[IsoFLOP 学习曲线]{.kicker}

<!--en:e2a002ac-->
- **早期预热滞后（第 $0\text{--}1{,}500$ 步）**：MoE 模型起步略落后，因为 $8$ 个专家各自每步仅见到 $\sim 1/8$ 的梯度更新，且输出被 $p_e(\mathbf{x}) \approx 1/8$ 缩放。

<!--en:672714c0-->
- **交叉反超与 $\sim 0.05\text{-nat}$ 增益**：在前 $2{,}000$ 步内，专业化专家反超稠密 FFN，最终在各随机种子上均低 **$0.05\text{ nats/byte}$**——相当于把稠密模型 FLOPs 扩大三倍的收益。

<!--en:13d5aabe-->
::: {.slide title="细粒度专家切分与共享专家"}

<!--en:e7ab229e-->
[现代 MoE 设计]{.kicker}

<!--en:96680bd3-->
- **1. 细粒度切分（DeepSeekMoE，Dai 等，2024）**：将 $E = 16$ 个全宽专家（$k = 2$）切分为 $m E = 64$ 个四分之一宽度专家（$m k = 8$），存储与激活参数均不变，而激活组合数从 $\binom{16}{2} = 120$ 激增至 $\binom{64}{8} \approx 4.4 \times 10^9$。

<!--en:9777922c-->
- **2. 始终激活的共享专家**：专设 $E_{\text{shared}} \ge 1$ 个专家在*每个*词元上运行，吸收通用句法变换，让路由专家避免冗余。

<!--en:0fb83113-->
::: {.slide title="前沿开源权重 MoE 的专家配置"}

<!--en:3ec0f888-->
[前沿对比]{.kicker}

<!--en:d27b198d-->
- **粗粒度路由（Mixtral 8x7B，2024）**：$E = 8$ 个全宽专家，激活 top-$2$（总计 $47\text{B}$ / 激活 $13\text{B}$，$3.6\times$ 容量比）。

<!--en:a603e28f-->
- **细粒度专家（Qwen3、DeepSeek-V3、gpt-oss）**：$128\text{--}256$ 个窄专家（$w/d \in [0.29, 1.0]$）配 top-$4$ 或 top-$8$ 路由，达到 **$11\times\text{--}23\times$ 存储/激活容量比**；DeepSeek-V3 另配一个共享专家。

<!--en:ea4ae731-->
::: {.slide title="概念自测：MoE 容量、损失与数据预算"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:7c4e6378-->
完成以下三道 MoE 设计计算：

<!--en:0dbfb6ae-->
1. **激活专家比例**：某层含 $E = 64$ 个宽度为 $w$ 的路由专家，每词元激活 $k = 6$ 个，并含 $E_{\text{shared}} = 2$ 个同宽度 $w$ 的始终激活共享专家。单个词元执行该层专家参数的多大比例？

<!--en:01eade3f-->
2. **计算 Switch 辅助损失**：在 $4$ 专家层（$E = 4$）中，某小批量将 $50\%$ 槽位路由给专家 1（$f_1 = \bar{p}_1 = 1/2$），并将 $1/6$ 分别路由给专家 2、3、4（$f_e = \bar{p}_e = 1/6$）。$\mathcal{L}_{\text{aux}} = E \sum_{e=1}^4 f_e \bar{p}_e$ 等于多少？

<!--en:76c26a90-->
3. **每个专家见到的词元数**：在 $6{,}000$ 步 WikiText-103 运行（$64 \times 128 = 8{,}192$ 字节/步）中，稠密 FFN 与均衡 8 专家 Top-1 混合专家（MoE）层的每个专家分别见过多少训练字节？

<!--en:557b98b6-->
**答案**：

<!--en:0d4880a8-->
1. **$(k + E_{\text{shared}}) / (E + E_{\text{shared}}) = (6 + 2) / (64 + 2) = 8 / 66 \approx \mathbf{12.1\%}$**（外加轻量级 $d \times 64$ 路由器矩阵）。

<!--en:8f149bd5-->
2. **$\mathcal{L}_{\text{aux}} = 4 \times \bigl(\frac{1}{2}\cdot\frac{1}{2} + 3 \cdot \frac{1}{6}\cdot\frac{1}{6}\bigr) = 4 \times \bigl(\frac{1}{4} + \frac{1}{12}\bigr) = 4 \times \frac{1}{3} \approx \mathbf{1.333}$**（高于均衡最小值 $1.000$）。

<!--en:8e804441-->
3. **$6{,}000 \times 8{,}192 \approx \mathbf{49.2\text{M}\text{ bytes}}$** 通过稠密 FFN，而每个 Top-1 专家仅见到 $49.2\text{M} / 8 \approx \mathbf{6.1\text{M}\text{ bytes}}$——这解释了为何 MoE 在极小数据集上极易过拟合，需要大规模预训练语料。

<!--en:98a07d21-->
::: {.slide title="小结：稀疏混合专家 Transformer"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:b3f25dfb-->
- **Top-$k$ 条件计算**：$\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ 将存储容量 $N_{\text{total}}$ 与单词元 FLOPs $N_{\text{active}}$ 解耦。

<!--en:c795ea8c-->
- **静态缓冲区与均衡**：固定容量 $S = \lceil \gamma n k / E \rceil$ 配合 Switch 辅助损失或无损失动态偏置控制 $b_e$。

<!--en:b0be0b78-->
- **细粒度专家**：$E \to mE, k \to mk$ 切分是前沿 MoE 的主流模式；DeepSeek-V3 另加共享专家。
