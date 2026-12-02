<!--en:e436e849-->
# 信息论与散度

<!--en:6ef8edf1-->
本书中的大多数模型都通过最小化交叉熵损失来训练：它将“为观测结果赋予高概率”这一非正式目标转化为适合梯度下降的光滑目标函数。然而，这个损失数值本身究竟度量了什么？当一个语言模型报告每个字符 1.2 奈特时，它最低可能降到多少？而当我们用变分自编码器的 KL 惩罚项或生成对抗网络的评判器替代交叉熵时，我们又在比较什么？

<!--en:666cb776-->
Claude Shannon 在 1948 年研究消息如何高效通过噪声信道时回答了这些问题。他对不可预测性的度量——*熵*（entropy）——设定了任何模型的交叉熵都无法突破的硬下界（:numref:`subsec_info_theory_basics`）。由此引出的三个结论贯穿整个深度学习。第一，交叉熵超出数据熵的部分正是从数据到模型的 *KL 散度*，仅当两者一致时为零。第二，以比特计的模型总损失在相差不超过两个额外比特的意义下，字面意义上就是一个压缩文件的大小，这赋予了语言模型困惑度（:numref:`subsec_perplexity`）直接的操作含义。第三，学习得到的评判器只能给出散度与共享信息的下界：在对比学习中，从 $N$ 个候选中辨认出一个配对对象最多只能证明 $\log N$ 奈特的信息，而较弱的对抗评判器（:numref:`sec_gan_objectives`）会让相距甚远的分布显得彼此接近。

<!--en:75196a36-->
本章分三部分展开。第一部分建立熵与交叉熵（:numref:`sec_mdl-information_theory`），并将对数损失直接联系到无损压缩与困惑度（:numref:`sec_mdl-coding-compression`）。第二部分解决密度比散度的关键失效问题（:numref:`sec_mdl-divergences-distances`）：每当模型样本与数据缺乏重叠时，KL 散度发散，有界 $f$-散度饱和且梯度为零。通过比较光滑检验函数的期望或最优传输代价（:numref:`sec_mdl-test-functions-transport`）可以恢复有效梯度，而匹配对数密度的斜率（:numref:`sec_mdl-scores`）则能在无需难以计算的配分函数的情况下比较未归一化模型。第三部分借助互信息、数据处理不等式、Fano 不等式和信息瓶颈（:numref:`sec_mdl-mutual-information`）研究随机变量对，最终落脚于基于样本的估计与 InfoNCE（:numref:`sec_mdl-mi-estimation`）；如果你想把最优传输与分数留到 :numref:`chap_gans` 和 :numref:`chap_diffusion` 再读，最后两节在读完 :numref:`sec_mdl-information_theory` 之后即可自洽阅读。

<!--en:6168ab04-->
我们假定读者已熟悉 Jensen 不等式（:numref:`chap_mdl-optimization`）、条件分布以及最大似然（:numref:`chap_mdl-probability-statistics`）。纠错码、Kolmogorov 复杂度与信息几何在 :numref:`sec_mdl-information-theory-further-reading` 中概述。

<!--en:bb63df72-->
信息论与散度<br>**熵 · 交叉熵 · 信源编码 · f-散度 · 最优传输 · 分数 · 互信息**

<!--en:a1b635eb-->
::: {.slide title="为什么用交叉熵训练模型？"}

<!--en:d19f72f6-->
[第 §{num:chap_mdl-information-theory} 章核心问题]{.kicker}

<!--en:4220ee9e-->
- **损失数值究竟度量了什么**？ 每个交叉熵损失都分解为不可约的数据下界加上非负散度差距：$\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q) \ge H(P)$。

<!--en:f8366967-->
- **为什么对数损失字面意义上就是文件大小**？ 算术编码在 $q(x_i \mid x_{<i})$ 下将 $n$ 个符号压缩为 $n\,\textrm{CE}_2(P, Q) + 2$ 比特。

<!--en:0ba6ec15-->
- **KL 散度发散时怎么办**？ 最优传输（$W_1$）、核 MMD 和分数匹配仅凭样本或斜率即可比较分布。

<!--en:7eb76565-->
::: {.slide title="每位实践者都需要掌握的三条核心定理"}

<!--en:787799c2-->
[核心数学支柱]{.kicker}

<!--en:5e149f89-->
- **Gibbs 不等式（§{sec_mdl-information_theory}）**：$D_{\textrm{KL}}(P \| Q) \ge 0$（$= 0 \iff P = Q$），因此没有分类器能突破条件标签熵 $H(Y \mid X)$。

<!--en:5c3a99c4-->
- **信源编码（§{sec_mdl-coding-compression}）**：Kraft 不等式（$\sum_i 2^{-\ell_i} \le 1$）与算术编码将任意因果大语言模型转化为无损压缩器。

<!--en:efa94483-->
- **变分评判器（§§{sec_mdl-divergences-distances}–§{num:sec_mdl-mi-estimation}）**：$f$-GAN 与 InfoNCE 从样本出发给出散度与互信息的下界；批次大小为 $N$ 时，InfoNCE 下界的上限为 $\log N$ 奈特。

<!--en:6045bd7e-->
::: {.slide title="第 §{num:chap_mdl-information-theory} 章路线图：七个紧密相连的章节"}

<!--en:00be04d1-->
[本章结构]{.kicker}

<!--en:466fc526-->
- **主线 1：对数损失、编码与困惑度（§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}）**：惊奇度、Shannon 熵、Gibbs 下界、标签平滑、蒸馏、Kraft 不等式、算术编码、MDL、AEP 与困惑度。

<!--en:c2ba23fe-->
- **主线 2：散度、传输与分数（§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}）**：$f$-散度、Pinsker 不等式、$f$-GAN、IPM、核 MMD、Wasserstein $W_1$、Sinkhorn 最优传输、Stein 恒等式、分数匹配与 KSD。

<!--en:69a456db-->
- **主线 3：相依性与对比界（§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}）**：互信息、DPI、Fano 不等式、信息瓶颈、KSG 近邻、McAllester–Stratos 上限与 InfoNCE。

<!--en:c98d44c1-->
::: {.slide title="按可访问方式选择分布比较度量"}

<!--en:34675d55-->
[实用决策指南]{.kicker}

<!--en:03a980b7-->
- **归一化密度 $q_{\boldsymbol{\theta}}(\mathbf{x}) > 0$**：通过最大似然最小化**前向 KL** $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$（覆盖众数）。

<!--en:98fc89e4-->
- **未归一化目标 $\tilde{p}(\mathbf{z}, \mathbf{x})$ 配可计算的 $q_{\boldsymbol{\theta}}$**：通过变分推断 / ELBO 最小化**反向 KL** $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$（搜寻众数）。

<!--en:c8340f17-->
- **隐式样本生成器或能量模型（EBM）**：对仅能采样的生成器使用**核 MMD** / **Wasserstein $W_1$**，仅分数 $-\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}$ 可计算时使用 **Fisher 散度** / **KSD**。

<!--en:0abd062d-->
::: {.slide title="贯穿基准与阅读路径"}

<!--en:2aa2f8db-->
[如何阅读本章]{.kicker}

<!--en:8e50e6b0-->
本章中的每条理论界都在具体、可复现的基准上接受检验：

<!--en:7076359f-->
- **离散基准**：二进信源 $(\tfrac12, \tfrac14, \tfrac18, \tfrac18)$、非对称分布对 $P = (0.6, 0.3, 0.1)$ 对 $Q = (0.2, 0.5, 0.3)$、翻转比特（$\delta = 0.1$），以及《时光机器》（*The Time Machine*）的字符级压缩。

<!--en:3fb67706-->
- **连续基准**：平移与方差缩放的高斯分布 $\mathcal{N}(0, 1)$ 对 $\mathcal{N}(d, \sigma^2)$、双峰高斯混合（$70/30$ 比例），以及 $\rho = 0.9$ 和 $\rho = 0.99$ 处的二维相关高斯对。

<!--en:832e47e3-->
- **三条模块化阅读路径**：
  1. **对数损失与语言模型（§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}）**：面向监督学习与困惑度，建议顺次通读。
  2. **生成建模中的分布比较（§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}）**：GAN、流匹配与扩散模型的核心前置基础。
  3. **相依性与对比学习（§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}）**：读完 §{sec_mdl-information_theory} 即可自洽阅读，直接服务于 VAE、SimCLR 与 CLIP。
