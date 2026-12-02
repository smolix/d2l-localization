<!--en:65379d98-->
# 相对目标函数

<!--en:5ea410fa-->
标准分类器评判器针对固定的零阈值（$D(x') > 0$）给每个样本打分。但在许多场景中，成对比较比绝对打分更自然——就像 Bradley–Terry 偏好模型（:numref:`sec_regularized`），它将两个候选者的分数之差转化为胜出概率。:citet:`Jolicoeur-Martineau.2019` 提出了*相对* GAN 评判器：输入一个真实样本 $x \sim p$ 与一个生成样本 $x' \sim q$，依据二者的分数差 $D(x) - D(x')$ 预测哪一个是真实样本。

<!--en:5045403a-->
由于我们在 :numref:`sec_gan_convergence` 中构建并在本章余下部分使用的 R3GAN 方案依赖这一成对目标，本节剖析三个问题：

<!--en:78595a6f-->
1. 最优成对排序评判器是否仍然恢复对数密度比 $\lambda(x) = \log(p(x)/q(x))$？

<!--en:01ace11a-->
2. 成对目标在最优点处度量的是什么散度，与 $\mathrm{JS}(p, q)$ 有何关系？

<!--en:7537a329-->
3. 在何种条件下，成对排序能够消除模式遗漏的局部极小点？

<!--en:f37648b9-->
## 对样本对打分

<!--en:1d856b33-->
### Bradley–Terry 配对评判器

<!--en:40a9ff30-->
给定独立样本对 $(x, x')$（$x \sim p$，$x' \sim q$），*相对配对*目标（RpGAN，:citet:`Jolicoeur-Martineau.2019,Jolicoeur-Martineau.2020`）通过 Bradley–Terry 似然 $\sigma(D(x) - D(x'))$ :cite:`Bradley.Terry.1952` 对 $x$ 比 $x'$ 更逼真的概率建模：

<!--en:e2056be1-->
评判器最大化 $\Phi(D)$（即最小化 $-\Phi(D)$）。在小批量上，`rpgan_loss_D` 对对齐样本对 $(x_i, x'_i)$ 的 $-\log \sigma(D(x_i) - D(x'_i)) = \operatorname{softplus}(D(x'_i) - D(x_i))$ 取平均，而 `rpgan_loss_G` 通过交换两个参数实现非饱和生成器损失：

<!--en:a71a9a67-->
### 平移不变性与最优评判器

<!--en:25861b39-->
与对数损失固定了零阈值的单样本分类器不同，成对排序目标只依赖分数差 $D(x) - D(x')$（:numref:`fig_gan_pairing`）。给 $D$ 加上任意常数 $b$ 都保持 $\Phi(D + b) = \Phi(D)$ 不变。因此，单个分数 $D(x')$ 的正负号并无意义；更自然的准确率指标是成对排序准确率 $P(D(x) > D(x'))$。

<!--en:e53f715e-->
![单样本阈值判决（左）与成对分数差打分（右）。将所有评判器分数平移常数 $b$ 会改变单样本相对零阈值的分类结果，但保持成对差值 $D(x) - D(x')$ 不变。](../img/mdl-gan-pairing.svg)

<!--en:2231494b-->
在单样本对数损失目标中，最大化 $V(D)$ 在各个 $x$ 上逐点解耦。在 :eqref:`eq_gan_rp` 中，所有点通过差值 $D(x) - D(x')$ 彼此耦合，但凹性依然给出闭式最优解。

<!--en:2014a401-->
**命题**。*$\Phi(D)$ 关于 $D$ 是凹函数；当 $p$ 与 $q$ 具有相同支集时，其在加性常数意义下被 $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ 唯一最大化。*

<!--en:e7405a75-->
**证明**。由于 $D \mapsto D(x) - D(x')$ 是线性的且 $\log \sigma$ 严格凹，因此 $\Phi(D)$ 关于 $D$ 凹、关于分数差严格凹。对 $\Phi(D)$ 关于 $D(t)$ 求泛函导数（$t$ 既作为真实样本 $x$ 出现，也作为生成样本 $x'$ 出现），并利用 $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$ 可得：

<!--en:4714b0f3-->
代入 $D = \lambda = \log \rho$（其中 $\rho = p/q$），得 $\sigma(\lambda(x') - \lambda(t)) = \rho(x')/(\rho(x') + \rho(t))$。利用 $q\rho = p$，:eqref:`eq_gan_rp_stationarity` 中的两项均等于 $p(t) \int \frac{p(x)}{\rho(x) + \rho(t)}\,dx$，于是处处有 $\frac{\delta \Phi}{\delta D(t)} = 0$。由 $\log \sigma$ 关于分数差的严格凹性，$D^\star = \lambda + c$ 在加性常数 $c$ 意义下是唯一极大值点。$\blacksquare$

<!--en:2239329d-->
## 配对散度

<!--en:4c5af20e-->
### 二态示例

<!--en:0f51970b-->
为看清 $\Phi(D)$ 的最优值与 Jensen–Shannon 散度的联系，考虑二态空间 $\{0, 1\}$，设 $p = (0.8, 0.2)$ 且 $q = (0.2, 0.8)$。真实样本在前的有序对 $(a_1, a_2)$ 服从乘积分布 $P(a_1, a_2) = p(a_1)q(a_2)$，真实样本在后的有序对则服从 $Q(a_1, a_2) = q(a_1)p(a_2)$：

<!--en:6a711827-->
| 样本对 $(a_1, a_2)$ | $(0, 0)$ | $(1, 1)$ | $(0, 1)$ | $(1, 0)$ |

<!--en:88b04e94-->
| $P = p \otimes q$（真在前） | 0.16 | 0.16 | 0.64 | 0.04 |

<!--en:5a42dbbb-->
| $Q = q \otimes p$（真在后） | 0.16 | 0.16 | 0.04 | 0.64 |

<!--en:bbbc711f-->
平局对 $(0, 0)$ 与 $(1, 1)$ 不携带任何关于谁是真实样本的信息，而混合对 $(0, 1)$ 与 $(1, 0)$ 则以 $0.64/(0.64 + 0.04) = 16/17 \approx 0.94$ 的后验概率识别出真实样本（单样本观测仅为 $0.80$）。在最优分数差 $d = D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$ 处，相对随机猜测（$\Phi(0) = -\log 2$）的增益为 $\sup_D \Phi(D) + \log 2 = 0.68\big(\log 2 - H_b(\tfrac{1}{17})\big) \approx 0.319$ 奈特——这是 $\mathrm{JS}(p, q) = \log 2 - H_b(0.8) \approx 0.193$ 奈特的 $1.66\times$，并且恰好等于两个样本对分布 $P$ 与 $Q$ 之间的 $\mathrm{JS}(P, Q)$：

<!--en:88eff532-->
### 提升至乘积测度

<!--en:aeadd9cd-->
将有序对 $(a_1, a_2) \in \mathcal{X} \times \mathcal{X}$ 视作来自 $P = p \otimes q$（真在前）或 $Q = q \otimes p$（真在后）的单个观测，并在 $\mathcal{X} \times \mathcal{X}$ 上用样本对评判器 $\mathcal{D}(a_1, a_2)$ 考虑 :numref:`sec_basic_gan` 的标准对数损失目标，即可在一般意义下证明上述等价性：

<!--en:76b6ed17-->
**引理（提升至乘积空间）**。*令 $P = p \otimes q$ 且 $Q = q \otimes p$。则：*

<!--en:a0795b87-->
1. *乘积空间上的对数密度比可加分离：$\log \frac{dP}{dQ}(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$。*

<!--en:e04eeeb6-->
2. *任意反对称差分评判器 $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ 均满足 $V_{P,Q}(\mathcal{D}) = 2\,\Phi(D)$。*

<!--en:35739379-->
3. *将 $\mathcal{D}$ 限制在差分评判器 $D(a_1) - D(a_2)$ 内不会降低上确界：$\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = \sup_{D} V_{P,Q}\big(D(a_1) - D(a_2)\big)$。*

<!--en:5f8c4f23-->
**证明**。（1）由 $\frac{dP}{dQ}(a_1, a_2) = \frac{p(a_1)q(a_2)}{q(a_1)p(a_2)} = \frac{\rho(a_1)}{\rho(a_2)}$ 直接得出。对（2），在 $Q$ 下有 $(a_1, a_2) \sim q \otimes p$ 且 $-\mathcal{D}(a_1, a_2) = D(a_2) - D(a_1)$，因此 $V_{P,Q}(\mathcal{D})$ 的两个期望均等于 $\Phi(D)$。对（3），$V_{P,Q}(\mathcal{D})$ 的无约束极大值点为 $\mathcal{D}^\star(a_1, a_2) = \log \frac{dP}{dQ}(a_1, a_2)$，由（1）知其天然具有差分形式 $\lambda(a_1) - \lambda(a_2)$。$\blacksquare$

<!--en:97417d08-->
（注意，性质 3 专门依赖 logistic 收益的对数连接；对于最小二乘等其他收益，最优样本对评判器是 $\lambda(a_1) - \lambda(a_2)$ 的非线性函数，无法可加分离；见练习 :exref:`ex_relativistic-separability-choice-loss-replace`。）

<!--en:37effc34-->
**定理**。*校准后的配对散度 $d_{\mathrm{Rp}}(p, q) := \sup_D \Phi(D) + \log 2$ 满足*

<!--en:e32df4d0-->
**证明**。结合提升引理的第 2、3 部分与 Jensen–Shannon 极小极大恒等式 $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$（:numref:`sec_basic_gan`），可得 $2\sup_D \Phi(D) = \sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$，证毕第一等式。应用熵差恒等式 $\mathrm{JS}(P, Q) = H(\tfrac{1}{2}(P + Q)) - \tfrac{1}{2}(H(P) + H(Q))$（:numref:`sec_basic_gan`）及 $H(p \otimes q) = H(q \otimes p) = H(p) + H(q)$，即得第二等式。$\blacksquare$

<!--en:c0e3aa8c-->
将 $D^\star = \lambda$ 直接代入 :eqref:`eq_gan_rp` 也可得到显式期望形式：

<!--en:2d7c6be6-->
而在样本对空间上应用互信息恒等式 $\mathrm{JS}(P, Q) = I((a_1, a_2); y)$（:numref:`sec_basic_gan`）表明，对带有顺序标签 $y \in \{0, 1\}$ 的随机排序样本对 $(a_1, a_2)$，有

<!--en:efe739f7-->
### 信息界

<!--en:85a970cb-->
利用 :eqref:`eq_gan_rp_mi`，我们可以把 $d_{\mathrm{Rp}}(p, q)$ 直接与 $\mathrm{JS}(p, q)$ 联系起来。随机排序对中的每个边缘元素 $a_k$ 都服从 $m = (p+q)/2$，并携带关于顺序标签 $y$ 的 $I(a_k; y) = \mathrm{JS}(p, q)$ 奈特信息；同时给定 $y$ 时 $a_1$ 与 $a_2$ 条件独立（$H(a_2 \mid a_1, y) = H(a_2 \mid y)$）。由互信息链式法则：

<!--en:df9aaac2-->
由于 $I(a_2; y \mid a_1) \geq 0$、$I(a_1; a_2) \geq 0$ 且 $d_{\mathrm{Rp}}(p, q) \leq \log 2$，我们得到紧夹逼界：

<!--en:10136a66-->
在平衡点附近（$q \to p$），$I(a_1; a_2)$ 是 $p - q$ 的四阶小量，而 $\mathrm{JS}(p, q)$ 是二阶小量，因此 $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$（练习 :exref:`ex_relativistic-gap-twice-js`）。当 $p$ 与 $q$ 支集不相交时，$\mathrm{JS}(p, q)$ 与 $d_{\mathrm{Rp}}(p, q)$ 均在 $\log 2$ 处饱和。

<!--en:320e9bf1-->
## 排序与模式覆盖

<!--en:2426c181-->
### 相对排序权重

<!--en:6917859b-->
通过 $x' = G(z)$ 对 $\Phi(D)$ 关于生成器参数 $\theta$ 求导可得：

<!--en:bbf42228-->
在饱和零和形式（最小化 $\Phi$）中，每个生成样本沿 $\nabla_\theta D(G(z))$ 推移的权重为 $w_{\textrm{Rp}}(x')$——即 $x'$ 排在随机真实样本 $x \sim p$ 之上的软化概率。在非饱和形式（`rpgan_loss_G`，最小化 $-\mathbb{E}[\log \sigma(D(x') - D(x))]$）中，权重变为 $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x) - D(x'))]$。与仅将 $D(x')$ 同零比较的单样本权重 $\sigma(\pm D(x'))$ 不同，相对权重把 $D(x')$ 与真实分数 $D(x)$ 的分布相比较，且对 $D$ 的常数平移不变。

<!--en:64e667b5-->
### 固定配对与全配对损失地形

<!--en:af38e704-->
成对排序能否消除模式遗漏的局部极小点？:citet:`Sun.Fang.Schwing.2020` 分析了离散情形：给定 $n$ 个互异真实点 $x_1, \ldots, x_n$ 与 $n$ 个可自由移动的生成点 $x'_1, \ldots, x'_n$，并在精确最优响应评判器 $D$ 下评估：

<!--en:c88714c2-->
此处 $\mathcal{E}_{\mathrm{GAN}}$ 是经典单样本目标，$\mathcal{E}_{\mathrm{diag}}$ 是*固定配对*目标（真实点 $x_i$ 与生成点 $x'_i$ 永久配对），而 $\mathcal{E}_{\mathrm{all}}$ 则对全部 $n^2$ 对真伪样本取平均。当所有 $x'_i$ 都落在真实点上但至少有两个重合（使某些真实点未被覆盖）时，该构型称为*碰撞*。:citet:`Sun.Fang.Schwing.2020` 证明，每一个碰撞（共 $n^n - n!$ 个）都是 $\mathcal{E}_{\mathrm{GAN}}$ 的严格局部极小点，而 $\mathcal{E}_{\mathrm{diag}}$ 从任意碰撞出发都存在通向全局极小值 $-\log 2$ 的非递增逃逸路径。

<!--en:cf90bd07-->
我们可以在 $n = 2$ 与 $n = 3$ 上直接验证这一结论。记经验分布为 $\hat p$ 与 $\hat q$，则 $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat p, \hat q) - \log 2$，$\mathcal{E}_{\mathrm{all}} = \mathrm{JS}(\hat p \otimes \hat q, \hat q \otimes \hat p) - \log 2$，而 $\mathcal{E}_{\mathrm{diag}}$ 等于 $-\log 2$ 乘以落在有向环上的有向边 $i \to \text{gen}[i]$ 所占比例（练习 :exref:`ex_relativistic-random-repairing`）。

<!--en:a052f601-->
将 $x'_2$ 从 $0$ 移到 $0.1$ 会使经典损失与全配对损失均升高（证实碰撞 `[0, 0]` 对二者都是严格局部极小点），而固定配对损失保持在 $-\frac{1}{2}\log 2$ 不变。为系统检查全部 $n^n$ 种构型，`count_bad_minima(n)` 对每个指派检验 `small_moves(gen)` 产生的局部扰动：

<!--en:351b1bc5-->
对 $n \in \{2, 3\}$ 运行 `count_bad_minima`，将每种目标下的次优严格局部极小点数与理论碰撞数 $n^n - n!$ 作对比：

<!--en:108672dd-->
关键在于，穷举结果表明：虽然固定耦合损失 $\mathcal{E}_{\mathrm{diag}}$ 有零个碰撞极小点，但全配对损失 $\mathcal{E}_{\mathrm{all}}$ 与 $\mathcal{E}_{\mathrm{GAN}}$ 一样保留了全部 $n^n - n!$ 个碰撞极小点。由于标准小批量训练每步都独立重采真实与生成小批量，它在随机配对下的期望目标是 $\mathcal{E}_{\mathrm{all}}$ 而非 $\mathcal{E}_{\mathrm{diag}}$（练习 :exref:`ex_relativistic-random-repairing`）。因此，:citet:`Sun.Fang.Schwing.2020` 的损失地形定理仅适用于固定一对一耦合；小批量 RpGAN 在模式覆盖上是否受益，必须通过实验检验（:numref:`sec_gan_convergence`）。

<!--en:b7bf1cc2-->
### 训练中的饱和配对与非饱和配对

<!--en:24b2d63c-->
饱和生成器损失（$\Phi$）与非饱和生成器损失（`rpgan_loss_G`）共享同一全局极小点 $q = p$。当 $p$ 与 $q$ 已经重叠时，例如在 :numref:`subsec_gan_objectives_testbed` 的三峰高斯混合基准上，两种变体都收敛至千分之几奈特以内：

<!--en:2288bd7b-->
两组均拟合至千分之几奈特或更低。非饱和组在 2,200 至 2,600 步之间跨过 0.01 奈特，与 :numref:`sec_gan_objectives` 中的 logistic 损失表现相当，说明配对在拟合精度上毫无损失；而饱和组在数据附近权重并不小，反而在每次运行中都更早跨过阈值（第 1,800 步）。

<!--en:2b05de8b-->
然而，当生成器远离数据起步时（:numref:`subsec_gan_objectives_separated_start` 中 `d2l.train_shift` 的 $\theta_0 = 6$），每个生成样本的排序都远低于每个真实样本（$D(x') \ll D(x)$），将饱和排序权重 $w_{\textrm{Rp}}(x')$ 压向零：

<!--en:b9dc8c9e-->
从 $\theta_0 = 6$ 出发，饱和配对生成器的梯度中位数低于 $5 \times 10^{-4}$，1,500 步后仍滞留在 $\theta \approx 6.00$；而非饱和配对生成器（`rpgan_loss_G`）获得 $\sim 3$ 的梯度，在所有随机种子上约第 330 步便达到 $|\theta| < 0.5$。因此，本章余下部分一律采用非饱和配对损失。

<!--en:30ac03ff-->
## 小结

<!--en:637dea50-->
相对配对目标（RpGAN）最大化将真实样本排在生成样本之上的 Bradley–Terry 对数似然 $\Phi(D) = \mathbb{E}_{x \sim p, x' \sim q}[\log \sigma(D(x) - D(x'))]$，在加性常数意义下恢复对数密度比 $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$。将 $(a_1, a_2)$ 提升至乘积空间 $\mathcal{X} \times \mathcal{X}$ 表明，校准后的最优值 $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ 等于 $\mathrm{JS}(p \otimes q, q \otimes p) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$，满足 $\mathrm{JS}(p, q) \leq d_{\mathrm{Rp}}(p, q) \leq \min(2\,\mathrm{JS}(p, q), \log 2)$。虽然永久一对一耦合 $\mathcal{E}_{\mathrm{diag}}$ 在最优响应评判器下消除了离散模式遗漏碰撞极小点，但独立小批量重采样平均回全配对目标 $\mathcal{E}_{\mathrm{all}}$，仍保留这些极小点。最后，当生成样本远离数据时，饱和排序权重 $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ 消失，而非饱和权重 $1 - w_{\textrm{Rp}}(x')$ 维持接近 $1$，保留了生成器梯度。

<!--en:2294243a-->
## 练习

<!--en:d378be3e-->
1. [code] **饱和与非饱和排序权重**。考虑一个五态离散空间，数据分布 $p = (0.35, 0.25, 0.20, 0.12, 0.08)$，生成器分布 $q = (0.02, 0.05, 0.13, 0.30, 0.50)$。
    1. 使用二态示例单元中的 `js`，计算 $\mathrm{JS}(p, q)$ 与 $d_{\mathrm{Rp}}(p, q)$，验证 25 个样本对状态上的 $\mathrm{JS}(P, Q)$ 与 $D = \lambda$ 处的 $\sup_D \Phi(D) + \log 2$ 一致（$\approx 0.234$ 与 $0.377$）。
    1. 在 $D = \lambda$ 下计算每个状态处的饱和权重 $w_{\mathrm{Rp}}$（:eqref:`eq_gan_rp_weights`）与非饱和权重 $1 - w_{\mathrm{Rp}}$，并比较二者在 $q$ 下的期望。
    1. 证明在 $D = \lambda$ 处有 $\mathbb{E}_{x' \sim q}[w_{\mathrm{Rp}}(x')] = \iint \frac{P Q}{P + Q}\, da_1\, da_2 \leq \tfrac12$，等号成立当且仅当 $q = p$，且随着 $p$ 与 $q$ 支集分离该期望趋于零。
    1. 从初始偏移 `theta0` $\in \{1, 2, 3, 4\}$ 出发（每个取三个随机种子），用配对评判器与两种生成器损失运行 `d2l.train_shift`，找出饱和生成器开始停滞的分离距离。
   :exlabel:`ex_relativistic-zero-sum-weights`

<!--en:d3b008b1-->
1. **$d_{\mathrm{Rp}}$ 与 $2\,\mathrm{JS}(p, q)$ 之间的差距**。● 考虑 :eqref:`eq_gan_rp_mi` 中的随机排序对 $(a_1, a_2)$ 及其顺序标签 $y$。
    1. 证明给定 $y$ 时 $a_1$ 与 $a_2$ 条件独立，且对 $k \in \{1, 2\}$ 有 $I(a_k; y) = \mathrm{JS}(p, q)$。
    1. 当 $p$ 与 $q$ 支集不相交时，直接从样本对混合 $\tfrac12(P + Q)$ 计算 $I(a_1; a_2)$，并验证 $I(a_1; a_2) = \mathrm{JS}(p, q) = \log 2$。
    1. 对满足 $\mathbb{E}_p[v] = 0$ 的局部扰动 $q = p\,(1 + \epsilon v)$，证明 $\mathrm{JS}(p, q) = \Theta(\epsilon^2)$ 而 $I(a_1; a_2) = \Theta(\epsilon^4)$，因此当 $\epsilon \to 0$ 时 $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) \to 2$。
    1. 在练习 :exref:`ex_relativistic-zero-sum-weights` 的五态分布上数值验证 $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$。
   :exlabel:`ex_relativistic-gap-twice-js`

<!--en:90c57ade-->
1. **两个高斯分布**。令 $\mathbb{R}^d$ 上 $p = \mathcal{N}(0, I_d)$ 且 $q = \mathcal{N}(\mu, I_d)$。
    1. 证明 $\lambda(x)$ 是 $x$ 的仿射函数，且 :eqref:`eq_gan_rp_explicit` 中的 $u = \lambda(x') - \lambda(x)$ 服从高斯分布；求其均值与方差。
    1. 将 $\mathrm{JS}(p, q)$ 写成相同形式，并求缩放常数 $c$，使对所有 $\mu$ 均有 $\mathrm{JS}\big(p, \mathcal{N}(c\mu, I_d)\big) = d_{\mathrm{Rp}}(p, q)$。
    1. 对 $\|\mu\| \in \{0.1, 1, 2, 4\}$ 用一维数值积分计算 $d_{\mathrm{Rp}}(p, q)$ 与 $\mathrm{JS}(p, q)$，并将二者之比同局部极限和大分离极限作比较。
   :exlabel:`ex_relativistic-two-gaussians`

<!--en:56c1a17f-->
1. **样本对评判器的可分离性**。● 将 :eqref:`eq_gan_rp` 中的 $\log \sigma$ 替换为一般凹收益 $\ell$，得 $\Phi_\ell(D) = \mathbb{E}_{x \sim p, x' \sim q}[\ell(D(x) - D(x'))]$。
    1. 对最小二乘收益 $\ell(t) = -(1 - t)^2$，证明 $\mathcal{X} \times \mathcal{X}$ 上的无约束最优样本对评判器为 $2\eta - 1 = \tanh\big(\tfrac{\lambda(a_1) - \lambda(a_2)}{2}\big)$（其中 $\eta = P/(P + Q)$），它不能可加分离为 $D(a_1) - D(a_2)$。
    1. 在练习 :exref:`ex_relativistic-zero-sum-weights` 的五态示例上，计算无约束样本对最优值与 $\sup_{D \in \mathbb{R}^5} 2\,\Phi_\ell(D)$ 之间的差距。
    1. 在不均衡顺序先验 $\alpha \neq \tfrac12$ 的 logistic 收益下，推导贝叶斯最优样本对评判器，并说明差分函数类 $D(a_1) - D(a_2)$ 需如何扩充才能达到该最优解。
   :exlabel:`ex_relativistic-separability-choice-loss-replace`

<!--en:bc16e062-->
1. [code] **固定耦合与随机重配对**。●●
    1. 证明 `losses` 中用于 $\mathcal{E}_{\mathrm{diag}}$ 的环规则：在任意有向无环边上，评判器可令 $D(x_i) - D(x'_i) \to +\infty$ 从而损失消失；而在 $k$-环上差值之和为零，由 $\log \sigma$ 的凹性可知相等分数处取得最大值 $-k\log 2$。
    1. 将 `count_bad_minima` 扩展至 $n = 4$（256 种构型），并验证 $\mathcal{E}_{\mathrm{GAN}}$、$\mathcal{E}_{\mathrm{all}}$ 与 $\mathcal{E}_{\mathrm{diag}}$ 的计数。
    1. 定义排列平均最优响应目标 $\frac{1}{n!} \sum_\pi \sup_D \frac{1}{n} \sum_i \log \sigma(D(x_i) - D(x'_{\pi(i)}))$，统计 $n = 3$ 时其严格次优局部极小点数。将该体制与跨越多个随机配对小批量缓慢适应的评判器（面对的是 $\mathcal{E}_{\mathrm{all}}$）作比较。
   :exlabel:`ex_relativistic-random-repairing`

<!--en:adb62eb1-->
[讨论](https://d2l.discourse.group/t/36810)

<!--en:6b6051e4-->
相对目标函数与成对排序<br>**Bradley–Terry 配对评判器 · 平移不变性 · 乘积测度 JS 散度 · 信息界 · 固定配对与随机配对的损失地形**

<!--en:fa64a2ec-->
::: {.slide title="从绝对阈值到成对排序"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:1e28327e-->
单样本判别器针对固定零阈值（$D(x) \gtrless 0$）给每个观测 $x$ 打分，而成对偏好模型（如 RLHF 中的 Bradley–Terry 奖励模型）则根据分数差预测两个候选者中哪一个更好：

<!--en:5088f224-->
- **分数平移下的阈值脆弱性**：给所有评判器分数加上常数 $b$ 会翻转单样本相对 $0$ 的判决，即便真实样本与生成样本的相对排序并未改变。

<!--en:a1121de6-->
- **相对配对（RpGAN；Jolicoeur-Martineau，2019）**：将一个真实样本 $x \sim p$ 与一个生成样本 $x' \sim q$ 配对，根据差值 $D(x) - D(x')$ 预测哪一个是真实样本。

<!--en:0bfa90d6-->
- **三个核心问题**：（1）最优排序器是否仍估计 $\lambda(x) = \log(p(x)/q(x))$？（2）它度量什么散度？（3）成对排序何时能防止模式坍缩？

<!--en:5720a4f4-->
::: {.slide title="Bradley–Terry 配对目标（RpGAN）"}

<!--en:4704b0ac-->
[数学表述与实现]{.kicker}

<!--en:c1ec06c7-->
给定独立样本对 $(x, x')$（$x \sim p$，$x' \sim q$），相对配对目标通过 **Bradley–Terry 似然** $\sigma(D(x) - D(x'))$ 对 $x$ 胜过 $x'$ 的概率建模：

<!--en:e37eeb14-->
- 评判器最大化 $\Phi(D)$（在对齐的小批量样本对 $(x_i, x'_i)$ 上最小化 $-\Phi(D) = \mathbb{E}[\operatorname{softplus}(D(x') - D(x))]$），而实用非饱和生成器损失 `rpgan_loss_G` 则交换两个参数：

<!--en:fd363a8e-->
::: {.slide title="平移不变性与最优配对评判器"}

<!--en:8fc0c5eb-->
[最优性定理]{.kicker}

<!--en:e8eaf26e-->
- **平移不变性**：对任意常数 $b \in \mathbb{R}$，$\Phi(D + b) = \Phi(D)$。单个分数 $D(x')$ 的符号任意；应监控**成对排序准确率** $P(D(x) > D(x'))$。

<!--en:c123e5dc-->
- **唯一最优排序器**：因 $\log \sigma$ 严格凹，令泛函导数 $\delta \Phi / \delta D(t)$ 为零即可在加性平移 $c$ 意义下唯一确定 $D^\star(x) = \lambda(x) + c$。

<!--en:384990e3-->
::: {.slide title="解析示例：二态空间上的成对排序"}

<!--en:b1fd6283-->
[具体计算]{.kicker}

<!--en:b6177ede-->
考虑二态空间 $\{0, 1\}$，设 $p = (0.8, 0.2)$ 与 $q = (0.2, 0.8)$。比较乘积分布 $P = p \otimes q$（真在前）与 $Q = q \otimes p$（真在后）：

<!--en:5a7ad8de-->
| 有序对 $(a_1, a_2)$ | $(0, 0)$（平局） | $(1, 1)$（平局） | $(0, 1)$（混合） | $(1, 0)$（混合） |

<!--en:8ddcabeb-->
| **$P = p \otimes q$（真在前）** | $0.16$ | $0.16$ | **$0.64$** | $0.04$ |

<!--en:84b72ec3-->
| **$Q = q \otimes p$（真在后）** | $0.16$ | $0.16$ | $0.04$ | **$0.64$** |

<!--en:eb156980-->
- 平局对 $(0, 0)$ 与 $(1, 1)$ 的排序信息为零，而混合对 $(0, 1)$ 以 $\frac{0.64}{0.64 + 0.04} = \frac{16}{17} \approx 94.1\%$ 的后验概率识别出真实样本（单样本为 $80\%$）。

<!--en:2a3ddb1d-->
- 在 $D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$ 处，增益 $\sup_D \Phi(D) + \log 2 \approx 0.319$ 奈特等于 $\mathrm{JS}(P, Q)$（为 $\mathrm{JS}(p, q) \approx 0.193$ 奈特的 $1.66\times$）：

<!--en:22143f9d-->
::: {.slide title="提升至乘积空间：为何差值形式足够"}

<!--en:38fb7b94-->
[提升引理]{.kicker}

<!--en:07bca067-->
- **乘积空间对数损失博弈**：将有序对 $(a_1, a_2)$ 视为来自 $P = p \otimes q$（真在前）与 $Q = q \otimes p$（真在后）的单次抽样。

<!--en:dfad0bd0-->
- **零限制差距**：由于无约束样本对极大值点 $\mathcal{D}^\star(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$ 已呈差值形式，将评判器限制在 $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ 上即可达到精确上确界 $V_{P,Q} = 2\,\Phi(D)$。

<!--en:b6f033e4-->
::: {.slide title="定理：校准后的配对散度"}

<!--en:fab0cf90-->
[乘积空间 Jensen–Shannon]{.kicker}

<!--en:1096a682-->
- **熵形式与显式期望形式**：等于 $H(\frac{1}{2}(p \otimes q + q \otimes p)) - H(p) - H(q) = \log 2 - \mathbb{E}_{p,q}[\log(1 + \frac{q(x)p(x')}{p(x)q(x')})]$。

<!--en:d60f9f9b-->
- **互信息解释**：对带顺序标签 $y \in \{0, 1\}$ 的随机排序对 $(a_1, a_2)$，$d_{\mathrm{Rp}}(p, q) = I((a_1, a_2); y)$ 即为该样本对携带的关于哪一方为真的信息量。

<!--en:ac634560-->
::: {.slide title="信息界：比较 d_Rp 与 JS"}

<!--en:63971820-->
[互信息链式法则]{.kicker}

<!--en:b25b22fe-->
- **平衡点附近（$q \to p$）**：冗余项 $I(a_1; a_2) = \Theta(\|p - q\|^4)$ 比 $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$ 衰减更快，因此 $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$。

<!--en:80302fd1-->
- **一般夹逼界**：$\mathrm{JS}(p, q) \le d_{\mathrm{Rp}}(p, q) \le \min(2\,\mathrm{JS}(p, q), \log 2)$，在支集不相交时依然在 $\log 2$ 处饱和。

<!--en:7f9bbdc9-->
::: {.slide title="生成器更新中的相对排序权重"}

<!--en:53d1dafc-->
[逐样本梯度加权]{.kicker}

<!--en:b00f11f1-->
- **饱和与非饱和排序权重**：$w_{\textrm{Rp}}(x')$ 是 $x'$ 胜过真实数据 $x \sim p$ 的期望概率；在 $D(x') \ll D(x)$ 时，`rpgan_loss_G` 采用 $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x) - D(x'))] \approx 1$。

<!--en:39568240-->
- **平移不变比较**：将 $D(x')$ 与真实分数 $D(x)$ 的实时分布作比较，而非与固定零阈值比较。

<!--en:facbc8de-->
::: {.slide title="离散模式覆盖地形：三种目标函数"}

<!--en:987570b1-->
[Sun、Fang 与 Schwing 分析]{.kicker}

<!--en:ef6f19f6-->
- **三种耦合体制**：$\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat{p}, \hat{q}) - \log 2$（单样本）、$\mathcal{E}_{\mathrm{diag}}$（永久一对一耦合 $x_i \leftrightarrow x'_i$）与 $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$（全部 $n^2$ 对）。

<!--en:17c54863-->
- **碰撞（$n^n - n!$ 种构型）**：每个 $x'_i$ 都落在真实点 $\{x_1, \ldots, x_n\}$ 上，但至少有两个重合，留下未覆盖的真实模式。

<!--en:a8a71a1b-->
::: {.slide title="离开碰撞点：固定配对对比全配对"}

<!--en:19d5f5e9-->
[有向图环规则]{.kicker}

<!--en:08e935b0-->
在固定配对 $\mathcal{E}_{\mathrm{diag}}$ 下，从每个真实索引 $i$ 向其配对生成点 $x'_i$ 的位置画一条有向边。沿任意有向环，分数差之和 $\sum (D(x_i) - D(x'_i)) = 0$ 相互抵消，由 $\log\sigma$ 的凹性迫使分数相等（每条环边贡献 $-\log 2$）；在无环边上，令 $D(x_i) - D(x'_i) \to +\infty$ 可达 $0$：

<!--en:7f3ea63d-->
- 当两个生成点均碰撞在 $x_1$（`[0, 0]`）且 $x'_2$ 朝 $x_2$ 迈出一步（`[0, 0.1]`）时，$\mathcal{E}_{\mathrm{GAN}}$ 与 $\mathcal{E}_{\mathrm{all}}$ 都严格**上升**（从 $-0.477$ 和 $-0.347$ 升至 $-0.347$ 和 $-0.173$），将 $x'_2$ 困在碰撞处。

<!--en:d7661e01-->
- 在固定配对 $\mathcal{E}_{\mathrm{diag}}$ 下，自环 $1 \to 1$ 保持平局 $-\log 2$，而无环边 $2 \to x'_2$ 保持 $0$，因此损失在走向 $x_2$ 的全程**完全平坦**，恒为 $-0.5\log 2 \approx -0.347$。

<!--en:c7e13e66-->
::: {.slide title="穷举次优碰撞极小点"}

<!--en:ea5dd031-->
[固定耦合对比小批量重配对]{.kicker}

<!--en:a97188e2-->
在 $\{0, \ldots, n-1\}^n$（$n = 2, 3$）的所有指派中，统计作为严格局部极小点的碰撞数：

<!--en:d13cacf2-->
::: {.slide title="为何小批量训练面对的是全配对碰撞"}

<!--en:e623fc07-->
[实践陷阱]{.kicker}

<!--en:8a452706-->
- **Sun 等（2020）证明了什么**：固定一对一耦合目标 $\mathcal{E}_{\mathrm{diag}}$ 有 **$0$** 个次优碰撞局部极小点（$0$ 对比 $n^n - n!$），因为不在有向环上的任意碰撞点 $x'_i$ 都能沿平坦高原移向 $x_i$。

<!--en:1dc1d638-->
- **小批量重配对发生了什么**：每步从 $p$ 与 $q$ 独立抽取新小批量相当于对随机配对取平均，实际计算的是**全配对期望** $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$（它保留全部 $n^n - n!$ 个碰撞极小点）。

<!--en:3bb4f5ae-->
- **核心启示**：在 §{sec_gan_convergence} 中，我们在 25 高斯上的 $2 \times 2$ 实验证实，真正驱动模式覆盖的是 $R_1 + R_2$ 梯度惩罚，而非单独的配对。

<!--en:bb42fd8a-->
::: {.slide title="数据附近的饱和与非饱和配对"}

<!--en:b06a0c81-->
[重叠混合基准]{.kicker}

<!--en:6a6444c0-->
当 $p$ 与 $q$ 已重叠时（如三成分二维高斯混合基准，$\mathrm{JS}(p, q_0) = 0.529$ 奈特），饱和配对生成器损失（$\min_G \Phi(D)$，权重 $w_{\textrm{Rp}}$）与非饱和配对损失（`rpgan_loss_G`，权重 $1 - w_{\textrm{Rp}}$）均收敛至千分之几奈特以内：

<!--en:63532489-->
- 在数据分布附近，生成样本经常胜过真实样本（$w_{\textrm{Rp}}(x') \approx \frac{1}{2}$），因此两种权重均不饱和，饱和组甚至略早跨过 $\mathrm{JS} < 0.01$ 奈特（第 $1{,}800$ 步对比 $2{,}200\text{--}2{,}600$ 步）。

<!--en:8b6caa9a-->
::: {.slide title="相距六个单位：饱和配对彻底停滞"}

<!--en:a50ee01c-->
[分离起点基准]{.kicker}

<!--en:5e65481b-->
在一维高斯平移问题（$p = \mathcal{N}(0, 1)$，$q_\theta = \mathcal{N}(\theta, 1)$）上从远离数据的 $\theta_0 = 6.0$ 起步时，每个生成样本排序都远低于每个真实样本（$D(x') \ll D(x)$），导致 $w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x') - D(x))] \to 0$：

<!--en:3e06eb82-->
**为何始终使用 `rpgan_loss_G`**：在 $\theta_0 = 6.0$ 处，饱和配对生成器的梯度中位数低于 $5 \times 10^{-4}$，$1{,}500$ 步后仍停在 $\theta = 6.00$；而非饱和配对生成器（$1 - w_{\textrm{Rp}} \approx 1$）获得 $\approx 3.1$ 的梯度，约第 $330$ 步即抵达 $|\theta| < 0.5$。

<!--en:c26da8a5-->
::: {.slide title="概念检验：相对评判器与配对"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:b4df2e32-->
检验你对相对成对目标的理解：

<!--en:fcb90de7-->
1. **散度比 $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q)$ 的极限行为**：在我们的二态示例中，$d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) = 0.319 / 0.193 \approx 1.66$。当 $q \to p$ 时该比值趋近何值？当 $p$ 与 $q$ 支集不相交时又趋近何值？

<!--en:64c370cc-->
2. **固定配对下的逃逸路径**：对 $n = 2$ 且固定配对 $x_1 \leftrightarrow x'_1$、$x_2 \leftrightarrow x'_2$，假设两个生成点均碰撞在 $x_1$（$x'_1 = x'_2 = x_1$）。最优响应配对损失 $\mathcal{E}_{\mathrm{diag}}$ 是多少？当 $x'_2$ 从 $x_1$ 连续移向 $x_2$ 时它如何变化？

<!--en:557b98b6-->
**解答**：

<!--en:b401ae0b-->
1. 由 $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$：当 $q \to p$ 时，$I(a_1; a_2) = \Theta(\|p - q\|^4)$ $\ll$ $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$，因此比值趋近 **$2$**。在支集不相交时，$d_{\mathrm{Rp}}$ 与 $\mathrm{JS}$ 均在 $\log 2$ 处饱和，因此比值趋近 **$1$**。

<!--en:7e2c3354-->
2. 在 $x'_1 = x'_2 = x_1$ 处，边 $1 \to 1$ 构成 1-环（贡献 $-\frac{1}{2}\log 2$），边 $2 \to 1$ 无环（贡献 $0$），因此 $\mathcal{E}_{\mathrm{diag}} = -\frac{1}{2}\log 2 \approx -0.347$。当 $x'_2$ 穿过空白空间移向 $x_2$ 时，$\mathcal{E}_{\mathrm{diag}}$ 在 $-\frac{1}{2}\log 2$ 处保持**完全平坦**，一旦 $x'_2$ 落到 $x_2$（闭合第二个 1-环 $2 \to 2$）即降至 $-\log 2$。

<!--en:461ab958-->
::: {.slide title="概念检验：相对评判器与配对（续）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:aa55925c-->
3. **解读单个评判器分数**：训练完 RpGAN 评判器后，你在某张生成图像上测得 $D(x') = +3.5$。$D(x') > 0$ 是否意味着评判器认为 $x'$ 更可能是真实图像而非生成图像？

<!--en:23db34b8-->
**解答**：

<!--en:f14baebd-->
3. **不是**。由于 $\Phi(D + b) = \Phi(D)$ 具有平移不变性，$D$ 的零基准是任意的。只有成对差值 $D(x) - D(x')$（或排序准确率 $P(D(x) > D(x'))$）才有意义。

<!--en:d3cb3134-->
::: {.slide title="小结：相对配对目标函数"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:68e3f327-->
| 概念 / 性质 | 数学表达式 | 与经典对数损失 GAN 的关系 | 实践启示 |

<!--en:17f9a47a-->
| **Bradley–Terry 评判器（$\Phi$）** | $\Phi(D) = \mathbb{E}_{x \sim p,\, x' \sim q}[\log\sigma(D(x) - D(x'))]$ | 用成对排序取代阈值 $D(x) \gtrless 0$ | 对常数平移 $D \mapsto D + b$ 不变 |

<!--en:de2935c3-->
| **最优排序评判器** | $D^\star(x) = \lambda(x) + c = \log \frac{p(x)}{q(x)} + c$ | 在平移 $c$ 意义下为相同对数密度比 | 监控成对准确率 $P(D(x) > D(x'))$ 而非符号 |

<!--en:1c4fdadb-->
| **校准配对散度** | $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ $= \mathrm{JS}(p \otimes q, q \otimes p)$ | $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ | $\mathrm{JS} \le d_{\mathrm{Rp}} \le \min(2\,\mathrm{JS}, \log 2)$；在 $\log 2$ 饱和 |

<!--en:1f62d369-->
| **相对排序权重** | $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ | 将 $D(x')$ 与真实分布 $D(x)$ 比较 | 使用非饱和权重 $1 - w_{\textrm{Rp}}(x')$（`rpgan_loss_G`） |

<!--en:d5857cf3-->
| **固定与全配对地形** | $\mathcal{E}_{\mathrm{diag}}$（固定 $x_i \leftrightarrow x'_i$）对比 $\mathcal{E}_{\mathrm{all}}$（$n^2$ 对） | $\mathcal{E}_{\mathrm{diag}}$ 有 $0$ 个碰撞极小点；$\mathcal{E}_{\mathrm{all}}$ 有 $n^n - n!$ 个 | 随机小批量重配对平均为 $\mathcal{E}_{\mathrm{all}}$ |
