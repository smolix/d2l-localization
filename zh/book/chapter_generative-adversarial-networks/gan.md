<!--en:4c69064d-->
# 生成对抗网络

<!--en:46798c9f-->
:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 通过将生成器网络与一个二元分类器（称为*判别器*或*评判器*）配对，提出了*生成对抗网络*（GAN）。该分类器学习区分真实数据与生成样本，非常类似于 :numref:`subsec_covariate-shift-correction` 中用于协变量偏移校正的域分类器。

<!--en:7c902b45-->
两个基本问题随之而来：

<!--en:fcc1f072-->
1. 如果生成器成功骗过了判别器，它是否真的学到了与数据分布 $p$ 相匹配的分布？

<!--en:7f3a4c87-->
2. 当判别器能够轻易将生成样本与真实数据区分开时，它的梯度是否仍能引导生成器朝向 $p$？

<!--en:e455afc8-->
由于固定生成器时的最优判别器存在闭式解，我们可以解析地回答这两个问题。随后，我们在具备精确闭式密度和 KL 散度的二维高斯问题上验证分析结论，最后在 Fashion-MNIST 图像上训练一个多层感知机生成器。

<!--en:6d75088a-->
## 从似然到双样本比较

<!--en:de1afe1e-->
### 隐式生成器

<!--en:b2409eaa-->
最大似然估计需要在每个观测点上计算模型的对数密度 $\log p_\theta(x)$。相比之下，本章的生成器是*隐式*的：它们采样一个潜在向量 $z \sim \mathcal{N}(0, I_{d_z})$，再经确定性网络映射得到 $x' = G(z)$。当潜在维度 $d_z$ 小于数据维度 $d_x$ 时，生成样本落在低维流形上，对 $\mathbb{R}^{d_x}$ 上的勒贝格测度而言不存在密度。即便在 $d_z = d_x$ 时，通过变量替换公式计算诱导密度也要求 $G$ 可逆且雅可比行列式易于计算。

<!--en:0b2e14b3-->
此外，高测试对数似然并不能保证样本逼真 :cite:`Theis.Oord.Bethge.2016`。考虑真实数据分布与均匀噪声或高斯噪声的混合分布：

<!--en:f4b7aae5-->
由于处处满足 $\tilde p(x) \geq 0.01\, p_{\textrm{data}}(x)$，其期望对数似然距真实数据分布至多低 $\log 100 \approx 4.6$ 奈特——对于对数似然跨度数千奈特的图像而言，这一差距微不足道。然而从 $\tilde p$ 中抽取的样本有 99% 是纯噪声。因此，评估样本生成器必须直接检验它生成的样本。

<!--en:26916f90-->
### 区分真实样本与生成样本

<!--en:3fda64e0-->
*双样本检验*用于判断两组样本是否来自同一分布，而实现它的一种自然方式就是训练二元分类器来分离这两组样本。GAN 正是借助该分类器为生成器提供梯度。令 $y \sim \textrm{Bernoulli}(\tfrac12)$ 为均衡来源标签：若 $y = 1$，我们从数据分布采样 $x \sim p$；若 $y = 0$，我们从生成器分布采样 $x \sim q$。样本 $x$ 的边缘分布为均衡混合 $m = (p + q)/2$。

<!--en:42b4cb5e-->
*评判器*（或*判别器*）是一个函数 $D: \mathcal{X} \to \mathbb{R}$，它输出*真实度 logit*，使得 $\sigma(D(x)) = 1/(1 + e^{-D(x)})$ 估计后验概率 $P(y = 1 \mid x)$。沿用 :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 的命名，本书代码对判别器网络使用 `net_D` 与 `update_D`，正文则同时使用*评判器*一词，以涵盖本章后文出现的非概率打分网络。（注意，GAN 中的评判器不同于演员–评论员强化学习中的价值函数评论员，见 :numref:`sec_actorcritic`。）

<!--en:ccf16978-->
如 :numref:`fig_gan` 所示，两个网络交替训练：更新判别器以分离真实小批量与生成小批量，再通过判别器反向传播梯度来更新生成器，使其样本更难被判为伪造。

<!--en:42fe6a92-->
![对抗训练。生成器 $G$ 将潜在采样 $z$ 映射为生成样本，评判器 $D$ 同时对生成样本与真实样本打分。评判器在真实数据上最大化分数、在生成样本上最小化分数，而生成器利用经 $D$ 反传的梯度使两个分布难以区分。](../img/mdl-gan-architecture.svg)

<!--en:625509f0-->
## 对数损失目标函数

<!--en:67148fec-->
在均衡的真实样本与生成样本上用二元交叉熵（对数损失）训练判别器，即得 :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 的极小极大价值函数：

<!--en:2afd792c-->
判别器最大化 $V(D)$，而生成器仅影响第二项并试图最小化 $V(D)$，从而构成极小极大问题 $\min_G \max_D V(D)$。

<!--en:dbfd9dad-->
### 最优评判器

<!--en:313ef184-->
固定生成器分布 $q$ 时，最大化 :eqref:`eq_gan_V` 在各个 $x$ 上逐点解耦。在每个点 $x$ 处，被积函数为 $p(x) \log \sigma(D(x)) + q(x) \log \sigma(-D(x))$。记 $u = \sigma(D(x)) \in (0, 1)$，通过一阶条件 $p/u = q/(1-u)$ 最大化严格凹函数 $p \log u + q \log(1-u)$，可得唯一最优解：

<!--en:528a3953-->
可见，最优判别器输出贝叶斯后验 $P(y = 1 \mid x)$，其 logit $D^\star(x)$ 恰好等于*对数密度比* $\lambda(x) = \log \rho(x)$，其中 $\rho(x) = p(x)/q(x)$。即便 $q(x)$ 没有闭式密度，二元分类也能直接从样本中估计 $\log(p/q)$。此外，对数损失目标唯一确定了 $D^\star$ 的加性常数：将 $D^\star$ 平移任意非零常数 $b$ 都会严格降低 $V$（练习 :exref:`ex_gan-log-loss-game-identifies`），因此 $D^\star(x) > 0$ 当且仅当 $p(x) > q(x)$。

<!--en:92e3c159-->
例如，对于两个单位方差高斯分布 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$，最优 logit 是 $x$ 的仿射函数：

<!--en:607579a0-->
它在中点 $\mu/2$ 处变号。当 $p$ 与 $q$ 具有不同协方差矩阵时，$\lambda(x)$ 是 $x$ 的二次函数，需要非线性判别器才能表示。

<!--en:96d3c188-->
### 与 Jensen–Shannon 散度的联系

<!--en:26a94c3f-->
将最优判别器 $\sigma(D^\star) = p/(2m)$ 与 $\sigma(-D^\star) = q/(2m)$ 代回 :eqref:`eq_gan_V`，即可看出生成器面对最优判别器时实际在最小化什么：

<!--en:0513edb9-->
利用 Jensen–Shannon 散度的定义 $\mathrm{JS}(p, q) = \tfrac12 D_{\textrm{KL}}(p \,\|\, m) + \tfrac12 D_{\textrm{KL}}(q \,\|\, m)$，我们得到：

<!--en:071e6583-->
由于 $\mathrm{JS}(p, q) \geq 0$ 且等号成立当且仅当 $q = p$，最小化 $\max_D V(D)$ 在全局最小值 $-2\log 2$ 处唯一恢复数据分布 $q = p$（此时处处有 $D^\star(x) = 0$，判别器退化为随机猜测）。

<!--en:48d04427-->
将 $D_{\textrm{KL}}(p \,\|\, m)$ 与 $D_{\textrm{KL}}(q \,\|\, m)$ 按微分熵展开，可得到信息论解释：

<!--en:6ddd18a6-->
也就是说，$\mathrm{JS}(p, q)$ 等于样本 $x \sim m$ 与其二元来源标签 $y$ 之间的互信息 $I(x; y)$。由于二元标签至多携带 $\log 2$ 奈特信息，因此 $0 \leq \mathrm{JS}(p, q) \leq \log 2$，只要 $p$ 与 $q$ 的支集不相交便达到上界 $\log 2$。

<!--en:fde6e151-->
### 支集不相交与梯度消失

<!--en:ba7ee6ef-->
由于 $\mathrm{JS}(p, q)$ 在 $\log 2$ 处饱和，只要 $p$ 与 $q$ 的支集互不重叠，极小极大目标便成为常数。例如，若 $p = \delta_0$ 与 $q_\theta = \delta_\theta$ 是 $\mathbb{R}$ 上的点质量，则对所有 $\theta \neq 0$ 均有 $\mathrm{JS}(p, q_\theta) = \log 2$，无论 $\theta$ 离 $0$ 多近，关于 $\theta$ 的梯度都为零。即便支集在尾部重叠，如 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$，在 $\mu = 1, 2, 4$ 处 $\mathrm{JS}(p, q)$ 分别为 $0.11$、$0.34$ 和 $0.63$ 奈特，而在 $\mu = 8$ 处距 $\log 2 \approx 0.6931$ 已不足 $10^{-4}$。:numref:`fig_gan_js_saturation` 展示了完整曲线：早在两个高斯分布形式上停止重叠之前，曲线就已完全趋平。

<!--en:c7f727a2-->
![$p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$ 之间的 Jensen–Shannon 散度随偏移 $\mu$ 的变化。散度在几个标准差内便触及上限 $\log 2$；超出之后曲线完全平坦，平坦的曲线无法为生成器提供任何梯度。](../img/mdl-gan-js-saturation.svg)

<!--en:5a39a98c-->
在高维空间中，支集不相交是常态而非特例：自然图像与满足 $d_z \ll d_x$ 的生成器 $G: \mathbb{R}^{d_z} \to \mathbb{R}^{d_x}$ 的输出都集中在低维流形上，二者的交集通常测度为零 :cite:`Arjovsky.Bottou.2017`。当判别器将它们完美分开时，极小极大值便发生饱和。

<!--en:b9cd5f81-->
最直接的补救办法是使支集重叠。假设在判别器看到样本之前，我们对每个真实样本和每个生成样本都加上尺度为 $s$ 的独立高斯噪声。此时判别器比较的是两个处处为正的平滑密度。对前述点质量而言，它们变为 $\mathcal{N}(0, s^2)$ 与 $\mathcal{N}(\theta, s^2)$，其散度正是 :numref:`fig_gan_js_saturation` 中在 $\mu = \theta/s$ 处的取值：只要 $\theta$ 落在 $s$ 的若干倍范围内，生成器就能获得梯度。这就是*实例噪声* :cite:`Sonderby.Caballero.Theis.ea.2017,Arjovsky.Bottou.2017`。遗憾的是，此时生成器拟合的是模糊后的数据而非原始数据，因此在训练过程中必须将 $s$ 退火至零。这一思想将在 :numref:`sec_gan_beyond` 再度出现，届时样本由扩散模型加噪。

<!--en:5bc537ed-->
## 生成器的梯度

<!--en:67d51059-->
在实践中，生成器是针对固定判别器 $D$ 执行梯度更新，而非直接最小化 $\max_D V(D)$。下面我们剖析生成器目标函数的梯度。

<!--en:c9766b3d-->
### 饱和权重与非饱和权重

<!--en:685cac51-->
在字面极小极大形式中，生成器关于自身参数 $\theta$ 最小化 $\mathbb{E}_z[\log \sigma(-D(G(z)))]$。利用 $\tfrac{d}{du} \log \sigma(-u) = -\sigma(u)$ 与 $x' = G(z)$，可得其梯度为：

<!--en:ba9fe15b-->
每个生成样本 $x'$ 都沿 $\nabla_\theta D(G(z))$ 向上推移，权重为 $\sigma(D(x'))$——即判别器估计 $x'$ 为真的概率。当判别器非常有把握地拒绝某个样本（$D(x') \ll 0$）时，权重 $\sigma(D(x')) \approx e^{D(x')}$ 呈指数级衰减，导致生成器在最需要改进的时刻反而出现梯度*饱和*。

<!--en:49cba533-->
为避免这种饱和，:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 改为训练生成器最大化其样本被判为真的对数概率，即最小化 $-\mathbb{E}_z[\log \sigma(D(G(z)))]$。由 $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$，其梯度为：

<!--en:de8bd813-->
两个目标都沿相同的方向 $\nabla_\theta D(G(z))$ 推动每个样本，区别仅在于逐样本标量权重：

<!--en:4baa81b8-->
如 :numref:`fig_gan_weights` 所示，对于被高置信度拒绝的样本（$D(x') \ll 0$），*非饱和*权重 $w_{\textrm{ns}}(x')$ 趋近于 $1$，而 $w_{\textrm{sat}}(x')$ 按 $e^{D(x')}$ 衰减（两者之比 $w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$，在 $D = -3$ 时为 $20\times$，在 $D = -5$ 时高达 $148\times$）。

<!--en:15f976fd-->
![对数坐标下逐样本生成器梯度权重随判别器 logit $D(x')$ 的变化。对于被高置信度拒绝的样本（$D(x') \ll 0$），饱和权重 $\sigma(D)$ 呈指数级衰减，而非饱和权重 $\sigma(-D)$ 始终接近 1。](../img/mdl-gan-weights.svg)

<!--en:ef626eac-->
### 非饱和损失的等效散度

<!--en:4ab44761-->
当判别器保持在最优响应 $D = \lambda = \log(p/q)$ 时，非饱和生成器损失沿着哪种散度下降？利用 $\log \sigma(-D) - \log \sigma(D) = -D$，可将非饱和目标分解为：

<!--en:559927d0-->
将 $D$ 固定在 $\lambda$ 时，右端第一项关于 $q$ 的梯度与反向 KL 散度 $D_{\textrm{KL}}(q \,\|\, p) = \mathbb{E}_q[\log(q/p)]$ 相同，而第二项是极小极大损失的相反数，由包络定理可知其梯度等于 $2\,\mathrm{JS}(p, q) = D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m)$ 的梯度 :cite:`Arjovsky.Bottou.2017`（练习 :exref:`ex_gan-generator-weight-divergences`）。利用 $\log(q/p) - \log(q/m) = \log(m/p)$ 与 $p + q = 2m$ 合并积分，可得：

<!--en:ea30af27-->
因此，面对最优评判器时，非饱和生成器下降的是 $2\,D_{\textrm{KL}}(m \,\|\, p)$，即*软化反向 KL 散度* :cite:`Shannon.Poole.Mariooryad.ea.2020`，它同样以 $q = p$ 为唯一全局最小值。

<!--en:a3b6bde0-->
观察 $2\,D_{\textrm{KL}}(m \,\|\, p)$ 可以发现两类误差受到的惩罚极不对称：

<!--en:97db6d1f-->
- 在 $q(x) > 0$ 但 $p(x) = 0$ 处（落在数据支集之外的虚假样本），$m(x) > 0 = p(x)$，导致 $D_{\textrm{KL}}(m \,\|\, p) = \infty$，对不真实样本施加极重惩罚。

<!--en:e6359f52-->
- 在 $p(x) > 0$ 但 $q(x) = 0$ 处（数据中被遗漏的模式），$m(x) = p(x)/2$，被积函数仅贡献 $p(x) \log \tfrac12$，惩罚有限且很小。

<!--en:949b2087-->
### 模式遗漏

<!--en:4f425e59-->
当生成器只覆盖多峰分布 $p$ 中的部分模式时，便会出现*模式遗漏*（或*模式坍缩*）。假设 $p$ 是两个不相交模式的等权混合，而 $q$ 完美拟合其中一个模式、完全忽略另一个模式。在被覆盖的模式上 $p = q/2$，于是 $D_{\textrm{KL}}(q \,\|\, p) = \log 2 \approx 0.69$ 奈特，$\mathrm{JS}(p, q) \approx 0.22$ 奈特，而 $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.26$ 奈特。丢掉一半数据分布的代价仅约四分之一奈特。相比之下，最大似然最小化前向 KL 散度 $D_{\textrm{KL}}(p \,\|\, q)$，只要 $p$ 的任意区域被赋予零密度，该散度便为无穷大。

<!--en:4e5f79e7-->
更糟糕的是，在被覆盖的模式上，最优判别器响应 $D^\star(x) = \log(p(x)/q(x)) = -\log 2$，此时 $D^\star$ 在 $q$ 的整个支集上为常数，因此 $\nabla_\theta D^\star(G(z)) = 0$：被覆盖模式上的局部梯度消失，无法提供指向缺失模式的信号。即便使用不完美的判别器——例如给被覆盖模式上的生成样本打 $D = 3$、给未覆盖模式上的真实样本打 $D = 5$——每个生成样本也只与固定的零阈值比较，权重为 $\sigma(-3) \approx 0.05$，未覆盖真实模式上的更高分数根本不会进入生成器更新。:numref:`sec_gan_relativistic` 将探讨把生成样本分数直接与真实样本分数作比较是否有助于缓解这一问题。

<!--en:4fcf3ab3-->
## 在二维高斯分布上验证理论

<!--en:708f0735-->
为定量检验上述理论预测，我们首先在二维高斯数据上训练一个线性生成器；在此设定下，$p$、$q$、$\lambda(x) = \log(p(x)/q(x))$ 以及 $D_{\textrm{KL}}(q \,\|\, p)$ 均可闭式计算。

<!--en:757ab12d-->
### 交替更新规则

<!--en:0778f2d6-->
我们一次性定义 `update_D`、`update_G` 以及交替训练循环 `train_gan`，并保存到 `d2l` 中供全章复用。首先，`update_D` 执行一步判别器更新以最大化 :eqref:`eq_gan_V`（即对真实样本以标签 $1$、对已截断梯度的生成样本以标签 $0$ 最小化二元交叉熵）。将总损失除以批量大小即可估计 $-V(D)$，当 $D = 0$ 时其值等于 $2\log 2 \approx 1.386$。

<!--en:b347e687-->
接着，`update_G` 执行一步生成器更新，最小化非饱和损失 $-\mathbb{E}[\log \sigma(D(G(z)))]$，实现方式是对重新计算的判别器分数 `net_D(net_G(Z))` 以目标标签 $1$ 计算二元交叉熵；当 $D = 0$ 时，每样本损失等于 $\log 2 \approx 0.693$：

<!--en:5ae9e468-->
`train_gan` 在小批量上交替调用 `update_D` 与 `step_G`，并使用 $\beta_1 = 0.5$ 的 Adam 优化器 :cite:`Radford.Metz.Chintala.2015`，使动量能够快速适应不断变化的对手目标。它还支持可选的每轮回调函数 `on_epoch` 以及指数滑动平均 `ema`。

<!--en:78d37663-->
### 密度已知的线性生成器

<!--en:a6b25145-->
我们按 $x = z A + b$（其中 $z \sim \mathcal{N}(0, I_2)$）生成 1,000 个训练点，于是真实数据分布为倾斜的椭圆高斯分布 $p = \mathcal{N}(b, A^\top A)$。

<!--en:14dd4b78-->
生成器是单个线性层 $G(z) = z A_q + \mu_q$，它诱导高斯分布 $q = \mathcal{N}(\mu_q, A_q^\top A_q)$。由于协方差不同的两个高斯分布之间的对数密度比是二次函数，判别器采用 3 层 MLP，包含两个各 16 个 leaky ReLU 单元的隐藏层（负斜率 $0.2$；练习 :exref:`ex_gan-dead-critic` 考察改用饱和 $\tanh$ 激活时会发生什么）。

<!--en:fa01cc25-->
我们以批量大小 8 训练 20 轮，设置 `lr_D=0.05` 与 `lr_G=0.005`，让判别器在生成器移动时能够紧跟自身的最优响应。

<!--en:de4dea45-->
下面我们将 `history` 中每轮的评判器与生成器损失同其理论平衡值（$2\log 2$ 与 $\log 2$）一起绘制，并展示真实样本（`data`）与生成样本（`fake`）的散点图：

<!--en:28609d7f-->
在 10 轮之内，判别器损失便升至平衡值 $2\log 2$，生成器损失稳定在 $\log 2$，生成的点云也与目标椭圆吻合。

<!--en:928e95f5-->
### 以奈特为单位量化拟合度

<!--en:246ab2e4-->
由于 $G(z) = z A_q + \mu_q$ 定义了协方差为 $\Sigma_q = A_q^\top A_q$ 的高斯分布 $q = \mathcal{N}(\mu_q, \Sigma_q)$，我们可以直接计算 $d_x$ 维空间中的精确 KL 散度 $D_{\textrm{KL}}(q \,\|\, p)$ :cite:`Kullback.1959`：

<!--en:8252d890-->
对抗训练全程从未计算过 $q$ 的密度，却将 $D_{\textrm{KL}}(q \,\|\, p)$ 从初始化时的 $\sim 8$ 奈特（主要由初始 $\mathcal{N}(0, 0.02^2)$ 权重的低熵所致）降至仅百分之几奈特。

<!--en:0cc2fdf4-->
### 验证学到的对数密度比

<!--en:21d3aa49-->
为检验训练好的判别器是否准确恢复了 $\lambda(x) = \log(p(x)/q(x))$（:eqref:`eq_gan_dstar`），我们固定一个生成器 $q$，令 $A_q = [[1, 2], [-0.5, 0.5]]$ 且 $\mu_q = (1.5, 1.5)$（$D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ 奈特），并针对这个冻结的 $q$ 从头训练一个新判别器 2,000 步。

<!--en:245493a6-->
我们在 200 个真实点与 200 个生成点上同时计算判别器 logit $D(x)$ 与精确对数密度比 $\lambda(x)$，并报告二者的相关系数与可解释方差（决定系数）$R^2$。

<!--en:7e9cb07c-->
将 200 个真实样本与 200 个生成样本上的评判器 logit `D_out` 对精确对数密度比 `lam` 作图，即可直观看到 $D(x)$ 与恒等线 $D = \lambda$ 的贴合程度：

<!--en:d973174d-->
学到的 logit 与真实对数密度比紧密吻合（$\text{correlation} \approx 0.98$，$R^2 > 0.90$）。偏差仅出现在 $\lambda$ 极端为负的区域（即 $p(x) \approx 0$ 的生成样本）：分段线性的 leaky-ReLU 网络在尾部做的是线性外推而非二次外推；而且当 $D \ll 0$ 时 $\tfrac{d}{dD}[-\log \sigma(-D)] = \sigma(D) \ll 1$，一旦判别器已足够确信，对数损失几乎不再施加使其进一步变陡的梯度。

<!--en:80930c98-->
### 饱和生成器损失与非饱和生成器损失对比

<!--en:e0e9eefc-->
为了在生成器远离数据时对比饱和权重与非饱和权重（:eqref:`eq_gan_weights`），我们将初始生成器偏置平移 $(-6, 6)$（距数据均值 $\sim 8$ 个单位，$D_{\textrm{KL}}(q \,\|\, p) \approx 345$ 奈特），并对比 `update_G` 与直接最小化 $\mathbb{E}_z[\log \sigma(-D(G(z)))]$ 的 `update_G_saturating`。

<!--en:af2089e1-->
我们在完全相同的初始化与小批量顺序下，为每种生成器目标各运行三个随机种子（`lr_G=0.01`，`lr_D=0.05`）。

<!--en:1a31487c-->
为看清最终 KL 散度为何相差如此悬殊，我们绘制两种目标在第 5 轮与第 20 轮的生成点云 `snaps`，并附上对应的评判器损失轨迹：

<!--en:f7516e01-->
在前两轮内，两个判别器就轻易将遥远的生成点与数据分离开来，使判别器损失趋近于零且 $D(x') \ll 0$。由于 $w_{\textrm{sat}}(x') = \sigma(D(x')) \approx 0$，饱和生成器彻底停滞（20 轮后距数据仍有 $335\text{--}340$ 奈特）。相比之下，非饱和权重 $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ 保留了判别器的空间梯度 $\nabla_\theta D(G(z))$，在 20 轮内便将生成器拉回数据分布（$D_{\textrm{KL}}(q \,\|\, p)$ 降至百分之几奈特）。需要注意，$w_{\textrm{ns}}$ 只是对 $\nabla_\theta D$ 重新缩放；它仍然依赖 leaky-ReLU 判别器在 $x'$ 处具有非零空间斜率。

<!--en:712bdfff-->
## 在 Fashion-MNIST 上训练 MLP GAN

<!--en:7979783e-->
在图像数据上，$p(x)$ 与 $q(x)$ 均无闭式表达，因此必须同时观察样本质量与训练损失。作为首个图像实验，我们在 Fashion-MNIST（:numref:`sec_fashion_mnist`）的 60,000 张 $28 \times 28$ 灰度图像（缩放至 $[-1, 1]$）上训练两个 leaky-ReLU MLP。生成器将 100 维潜在向量经 256 与 512 单元的隐藏层映射到 784 个像素，输出采用 $\tanh$ 激活；判别器将 784 个像素经 512 与 256 单元的隐藏层映射为单个 logit。我们将辅助函数 `make_mlp` 保存下来，以便后文快速构建简单 MLP。

<!--en:e2039d20-->
利用 `make_mlp`，我们将 60,000 张 Fashion-MNIST 训练图像重缩放到 $[-1, 1]$ 的 $784$ 维向量，构建小批量加载器 `image_iter`，并实例化生成器 `net_G_img`（末层为 `tanh`）与判别器 `net_D_img`：

<!--en:e8df3c9c-->
我们以学习率 $2 \times 10^{-4}$、批量大小 64 训练两个网络 20 轮（$\sim 18{,}750$ 步）。

<!--en:72ab68e3-->
训练结束后，我们从 $\mathcal{N}(0, I_{100})$ 抽取 30 个潜在向量，送入 `net_G_img` 并将输出重塑为 $28 \times 28$ 图像，以检验生成的服饰样本：

<!--en:d45ca2da-->
我们同时将 `history_img` 中每轮的评判器与生成器损失与参考线 $2\log 2$ 和 $\log 2$ 一并绘出：

<!--en:0132f524-->
生成的图像捕捉到了可辨识的服饰轮廓（衬衫、长裤、鞋靴、包袋），但由于 MLP 缺乏卷积的空间归纳偏置，画面带有颗粒状像素噪声。注意到即使经过 20 轮训练，判别器损失（$\sim 1.05$）仍低于平衡值 $2\log 2 \approx 1.39$，生成器损失（$\sim 1.4$）仍高于 $\log 2 \approx 0.69$。与二维高斯情形不同，在图像任务上单凭损失曲线无法区分生成不足与判别器过拟合（练习 :exref:`ex_gan-finite-sample-critic`），也无法判断所有服饰类别是否都得到了均衡覆盖（练习 :exref:`ex_gan-class-coverage`）。

<!--en:30ac03ff-->
## 小结

<!--en:89a0adac-->
生成对抗网络将隐式生成器 $x' = G(z)$ 与区分真实数据 $x \sim p$ 和生成样本 $x' \sim q$ 的判别器（或评判器）$D$ 配对，从而在无需显式似然的情况下完成训练。在二元对数损失下，最优判别器 logit 恢复对数密度比 $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$，最优价值函数化简为 $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$，其中 $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ 是混合分布 $m = (p + q)/2$ 的样本与其来源标签之间的互信息。当生成样本被高置信度拒绝（$D(x') \ll 0$）时，字面极小极大生成器权重 $w_{\textrm{sat}}(x') = \sigma(D(x'))$ 呈指数级消失，而非饱和生成器损失 $-\mathbb{E}[\log \sigma(D(G(z)))]$ 则维持接近 1 的权重 $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$。面对最优判别器，非饱和损失沿 $2\,D_{\textrm{KL}}(m \,\|\, p)$ 下降：它对支集外样本施加极重惩罚，而对遗漏模式仅施加有界惩罚。

<!--en:2294243a-->
## 练习

<!--en:a8f99211-->
1. **超额损失与加性常数**。令 $\eta = p / (p + q)$，并记 $D_{\textrm{b}}(a \,\|\, u)$ 为参数分别是 $a$ 与 $u$ 的两个伯努利分布之间的 KL 散度。
    1. 证明任意评判器均满足 $V(D^\star) - V(D) = 2\, \mathbb{E}_{m}\big[D_{\textrm{b}}(\eta \,\|\, \sigma(D))\big]$，从而 $D^\star$ 在除去 $m$-零测集的意义下是 :eqref:`eq_gan_V` 的唯一极大值点。
    1. 由此推出：对任意常数 $b \neq 0$，均有 $V(D^\star + b) < V(D^\star)$。
    1. 对 $b$ 作二阶展开，证明

       $$V(D^\star + b) - V(D^\star) = -\frac{b^2}{2} \int \frac{p q}{p + q}\, dx + O(b^3),$$

       且其系数位于 $[0, \tfrac12]$ 内。当 $p$ 与 $q$ 几乎不相交时，有限样本能在多大程度上约束 $D$ 的加性常数？
   :exlabel:`ex_gan-log-loss-game-identifies`

<!--en:df5e90a9-->
1. **零测度支集**。
    1. 具有一维潜在变量 $z \in \mathbb{R}$ 的生成器 $G(z) = z v + \mu_q$ 将样本分布在 $\mathbb{R}^2$ 中的一条直线上。证明对于二维高斯数据分布 $p = \mathcal{N}(\mu_p, A^\top A)$，无论 $v$ 与 $\mu_q$ 取何值，均有 $\mathrm{JS}(p, q) = \log 2$。
    1. 证明对于 1,000 个训练点的经验分布 $\hat p$ 以及任意连续密度 $q$（包括 $q = p$），均有 $\mathrm{JS}(\hat p, q) = \log 2$。
    1. 对 $\kappa$-Lipschitz 评判器 $D$，利用 Kantorovich–Rubinstein 对偶（:numref:`sec_mdl-optimal-transport`）证明：在 :eqref:`eq_gan_V` 中将 $p$ 替换为 $\hat p$ 时，$V(D)$ 的变化至多为 $\kappa\, W_1(\hat p, p)$。为何限制 Lipschitz 常数能让在经验样本上的训练变得有意义？
   :exlabel:`ex_gan-measure-zero-supports`

<!--en:39a88df8-->
1. [code] **饱和评判器激活函数**。● 将 `make_nets` 中的 leaky-ReLU 激活替换为 $\tanh$ 单元，隐藏层宽度设为 5 和 3。
    1. 用五个随机种子重新运行 :numref:`subsec_gan_saturation` 中的非饱和组，记录最终的 $D_{\textrm{KL}}(q \,\|\, p)$ 与评判器损失。
    1. 选取一次停滞的运行，检查真实样本与生成样本处的隐藏层激活值以及 $\|\nabla_x D(x)\|$。为何评判器隐藏单元饱和会阻止非饱和生成器损失恢复训练？
    1. 收敛的生成器（$q = p$）与常数评判器（$D(x) = 0$）都会给出 $2\log 2$ 的评判器损失。本节中的哪项诊断指标可以区分这两种情况？
   :exlabel:`ex_gan-dead-critic`

<!--en:3a3e1670-->
1. [code] **Fashion-MNIST 生成器的类别覆盖度**。●
    1. 在 Fashion-MNIST 上训练 LeNet（:numref:`sec_lenet`），分类来自 `net_G_img` 的 1,000 个样本，并将预测类别直方图与均匀数据分布对比。
    1. 对训练 5 轮和 40 轮的生成器重复上述实验。更长的训练是否使类别分布更均匀？
    1. 当部分生成图像模糊或语义不清时，强制归入 10 个类别会对直方图造成何种偏差？将你的发现与模式遗漏（:numref:`subsec_gan_mode_dropping`）联系起来。
   :exlabel:`ex_gan-class-coverage`

<!--en:ebbd189e-->
1. **生成器权重及其对应散度**。●● 固定评判器 $D$ 时，生成器损失 $\mathbb{E}_z[g(D(G(z)))]$ 的梯度为 $-\mathbb{E}_z[w(D)\, \nabla_\theta D(G(z))]$，其中 $w = -g'$。假设 $D$ 固定在当前生成器 $q_{\theta_0}$ 对应的最优对数密度比 $\lambda = \log(p / q_{\theta_0})$，并记 $\rho = e^D = p / q_{\theta_0}$。
    1. 利用 $\int \nabla_\theta q_\theta = 0$，证明无权重损失 $\mathbb{E}_z[-D(G(z))]$（$w = 1$）在 $\theta = \theta_0$ 处的梯度为 $\nabla_\theta D_{\textrm{KL}}(q_\theta \,\|\, p)$。
    1. 对 $f$-散度 $D_f(p \,\|\, q_\theta) = \mathbb{E}_{q_\theta}[f(p/q_\theta)]$（:numref:`sec_mdl-f-divergences`），证明 $\nabla_\theta D_f\big|_{\theta_0} = -\mathbb{E}_z\big[\rho^2 f''(\rho)\, \nabla_\theta D(G(z))\big]$，因此权重函数 $w$ 对应满足 $\rho^2 f''(\rho) = w(\log \rho)$ 的 $f$-散度。
    1. 确定 $w_{\textrm{sat}}$、$w = 1$、$w(t) = e^t$ :cite:`Goodfellow.2016` 以及 $w_{\textrm{ns}}$（:citet:`Arjovsky.Bottou.2017` 定理 2.5）各自对应的散度。
    1. 利用 :eqref:`eq_gan_ns_divergence` 计算当 $p$ 有 $K$ 个等权不相交模式而 $q$ 仅覆盖其中一个模式时的 $2\,D_{\textrm{KL}}(m \,\|\, p)$，并将其随 $K$ 的增长速度与 $D_{\textrm{KL}}(q \,\|\, p) = \log K$ 作比较。

   *改编自 Stefano Ermon 与 Aditya Grover 的 [CS236: Deep Generative Models](https://cs236.stanford.edu)*。
   :exlabel:`ex_gan-generator-weight-divergences`

<!--en:cf73283c-->
1. [extended] **有限样本与评判器容量**。●● 当样本量超过评判器参数量的 $\tilde O(1/\epsilon^2)$ 倍时，经验评判器值会以 $\epsilon$ 精度集中在其总体值附近 :cite:`Arora.Ge.Liang.ea.2017`。将生成器固定为真实数据分布（$G(z) = z A + \mu_p$，即 $q = p$）。
    1. 在来自 $p$ 的 $n \in \{100, 1000, 10000\}$ 个固定训练点上，训练宽度分别为 4、16、128 和 1,024 的双隐藏层评判器（Adam 学习率 $10^{-3}$，批量大小 256，训练 4,000 步）。绘制训练损失与新采样总体损失之间的泛化差距随参数量变化的曲线。
    1. :numref:`subsec_gan_fashion_mnist` 中的 Fashion-MNIST 评判器有 $\sim 530{,}000$ 个参数，在 60,000 张图像上训练。利用 Fashion-MNIST 测试集设计并运行一项检验，判断其低于 $2\log 2$ 的损失究竟反映了对训练集的记忆，还是 $p$ 与 $q$ 之间的真实差异。
   :exlabel:`ex_gan-finite-sample-critic`

<!--en:e52af3d9-->
[讨论](https://d2l.discourse.group/t/36808)

<!--en:a05054a7-->
生成对抗网络：双人极小极大博弈<br>**隐式生成器 · 二元对数损失评判器 · 最优对数密度比 · Jensen–Shannon 饱和 · 非饱和损失与模式遗漏**

<!--en:56791630-->
::: {.slide title="隐式生成器与似然的误导性"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:f664bbb6-->
最大似然估计需要在每个训练观测上计算 $\log q_\theta(x)$，而**隐式生成器**则直接通过采样程序 $x' = G_\theta(z)$（$z \sim \mathcal{N}(0, I_{d_z})$）定义分布：

<!--en:84b5fc0e-->
- **奇异支集（$d_z \ll d_x$）**：将 $d_z = 100$ 个高斯数映射到 $d_x = 784$ 个 Fashion-MNIST 像素，会使 $q_\theta$ 集中在 $100$ 维流形上，在 $\mathbb{R}^{784}$ 上既无密度也无易算的雅可比行列式。

<!--en:6a399338-->
- **高似然 $\neq$ 样本逼真（Theis 等，2016）**：混合分布 $\tilde{p}(x) = 0.01\,p_{\textrm{data}}(x) + 0.99\,p_{\textrm{noise}}(x)$ 满足 $\log \tilde{p}(x) \ge \log p_{\textrm{data}}(x) - \log 100$，距真实分布至多差 **$4.6$ 奈特**，却产出 **$99\%$ 噪声**。

<!--en:33c6ce76-->
::: {.slide title="借助二元分类器做双样本比较"}

<!--en:e6b8ea39-->
[极小极大架构]{.kicker}

<!--en:6b3b477e-->
正如域分类器可检测训练与测试输入之间的协变量偏移，GAN 训练一个二元**判别器**（评判器）$D: \mathcal{X} \to \mathbb{R}$ 来分离真实数据与生成样本：

<!--en:f8be1a3c-->
- **均衡混合协议**：抽取来源标签 $y \sim \textrm{Bernoulli}(\frac{1}{2})$。若 $y = 1$，采样 $x \sim p$（真实数据）；若 $y = 0$，采样 $x' = G(z) \sim q$（生成器）。汇总样本服从 $m(x) = \frac{1}{2}(p(x) + q(x))$。

<!--en:ea56a1c0-->
- **真实度 logit $D(x)$**：logistic sigmoid $\sigma(t) = 1/(1 + e^{-t})$ 将无约束评判器分数 $D(x)$ 映射为后验 $P(y = 1 \mid x)$ 的估计。

<!--en:ab0ade6a-->
- **交替更新**：$D$ 更新权重以区分真伪小批量；$G$ 利用经 $D$ 反向传播的梯度更新权重。

<!--en:63b372d5-->
::: {.slide title="二元对数损失极小极大目标"}

<!--en:9f50dd3b-->
[数学表述]{.kicker}

<!--en:38aec3d9-->
- **判别器（$\max_D V(D)$）**：在真实数据 $x \sim p$ 上推高 $D(x) > 0$，在生成样本 $x' \sim q$ 上压低 $D(x') < 0$。

<!--en:0a9d0b37-->
- **生成器（$\min_G \max_D V(D)$）**：将 $x' = G(z)$ 沿 $D$ 向上推移，使生成样本与真实数据难以区分。

<!--en:d291b823-->
- **随机猜测基准（$D = 0$）**：处处预测 $\sigma(0) = \frac{1}{2}$，对应 $V(0) = -2\log 2 \approx -1.386$。

<!--en:1b547b6c-->
::: {.slide title="推导最优评判器：对数密度比"}

<!--en:aa142bcf-->
[逐点最优性]{.kicker}

<!--en:79a7bbe8-->
- **逐点解耦**：令 $u = \sigma(D(x)) \in (0, 1)$，最大化 $p(x)\log u + q(x)\log(1 - u)$ 得到 $\frac{p(x)}{u} = \frac{q(x)}{1 - u}$。

<!--en:4108d7a4-->
- **精确对数密度比**：对 logistic sigmoid 求逆即恢复 $D^\star(x) = \log(p(x)/q(x)) = \lambda(x)$。

<!--en:3b68fbc6-->
- **锚定零阈值**：$D^\star(x) > 0 \iff p(x) > q(x)$，且处处 $D^\star(x) = 0$ 当且仅当 $q = p$。

<!--en:f4d569e0-->
::: {.slide title="解析示例：两个高斯分布的最优评判器"}

<!--en:310792c1-->
[解析直觉]{.kicker}

<!--en:5ed205f8-->
- **等方差平移（$p = \mathcal{N}(0, 1)$，$q = \mathcal{N}(\mu, 1)$）**：二次项 $x^2/2$ 相互抵消，留下在中点 $x = \mu/2$ 处变号的**仿射**评判器。

<!--en:21d18887-->
- **不等协方差（$\Sigma_p \neq \Sigma_q$）**：对数密度比保留二次项 $-\frac{1}{2}x^\top(\Sigma_p^{-1} - \Sigma_q^{-1})x$，需要**非线性**神经网络（如 leaky-ReLU MLP）。

<!--en:002f7b06-->
::: {.slide title="极小极大值与 Jensen–Shannon 散度"}

<!--en:dc61838f-->
[总体目标]{.kicker}

<!--en:42b3708c-->
- **代入 $\sigma(D^\star) = \frac{p}{2m}$**：取混合密度 $m = \frac{1}{2}(p + q)$，最优价值函数化简为 **Jensen–Shannon 散度** $\mathrm{JS}(p, q)$。

<!--en:d9e766ad-->
- **唯一全局平衡点（$q = p$）**：由于 $\mathrm{JS}(p, q) \ge 0$ 且取等当且仅当 $q = p$，最小化 $\max_D V(D)$ 在价值 $-2\log 2$ 处唯一恢复 $q = p$。

<!--en:4a441158-->
::: {.slide title="信息论视角与 JS 饱和"}

<!--en:203f9717-->
[支集不相交隐患]{.kicker}

<!--en:6151a0e5-->
- **互信息恒等式**：$\mathrm{JS}(p, q)$ 等于样本 $x \sim m$ 与其二元来源标签 $y \in \{0, 1\}$ 之间的互信息 $I(x; y)$。

<!--en:dde14054-->
- **高维空间中 $\mathrm{JS}$ 为何饱和**：当 $p$ 与 $q$ 位于不相交的低维流形上时，每个样本都唯一暴露标签 $y$，使 $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ 奈特恒定不变、斜率为零。

<!--en:9d7abb0f-->
::: {.slide title="饱和与非饱和生成器梯度"}

<!--en:e20a71f9-->
[梯度重标定]{.kicker}

<!--en:2a48655e-->
实践中，生成器针对固定评判器 $D$ 执行梯度步。两种生成器损失都将每个样本 $x' = G_\theta(z)$ 沿同一空间方向 $\nabla_\theta D(G_\theta(z))$ 推动，区别仅在于标量权重：

<!--en:35cfc4ae-->
- **饱和极小极大损失**（$\min_\theta \mathbb{E}_z[\log \sigma(-D(x'))]$）：
  $$\nabla_\theta \mathcal{L}_{\textrm{sat}} = -\mathbb{E}_z\Big[\underbrace{\sigma(D(x'))}_{w_{\textrm{sat}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  当 $D$ 拒绝 $x'$（$D(x') \ll 0$）时，$w_{\textrm{sat}}(x') \approx e^{D(x')} \to 0$。

<!--en:b99296f0-->
- **非饱和损失**（$\min_\theta -\mathbb{E}_z[\log \sigma(D(x'))]$）：
  $$\nabla_\theta \mathcal{L}_{\textrm{ns}} = -\mathbb{E}_z\Big[\underbrace{\sigma(-D(x'))}_{w_{\textrm{ns}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  对被拒样本，$w_{\textrm{ns}}(x') \to 1$（$w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$，在 $D = -3$ 时权重高出 $20\times$，在 $D = -5$ 时大 $148\times$）。

<!--en:daae955c-->
::: {.slide title="非饱和损失的等效散度"}

<!--en:e6be057a-->
[软化反向 KL]{.kicker}

<!--en:76ab0b59-->
- **包络定理恒等式**：在 $D = \lambda = \log(p/q)$ 处利用 $-\log\sigma(D) = -D - \log\sigma(-D)$，可知非饱和生成器损失沿**软化反向 KL** $2\,D_{\textrm{KL}}(m \,\|\, p)$ 下降。

<!--en:552f0a4f-->
- **不对称惩罚**：虚假样本（$p = 0$ 处 $q > 0$）代价为**无穷大**（$m\log(m/0) = \infty$），而遗漏的数据模式（$p > 0$ 处 $q = 0$）仅贡献有限被积项 $\tfrac{p}{2}\log\tfrac{1}{2}$，因此丢掉两个模式之一仅花费 $\approx 0.26$ 奈特。

<!--en:8af4142d-->
::: {.slide title="模式遗漏：为何丢掉一半数据代价如此之小"}

<!--en:596f0a96-->
[失效模式分析]{.kicker}

<!--en:9fb666c0-->
- **丢掉 2 个等权模式中的 1 个（模式 1 上 $q = 2p$，模式 2 上 $q = 0$）**：
  - 最大似然 $D_{\textrm{KL}}(p \,\|\, q) = \infty$ 严格禁止遗漏模式。
  - 非饱和 GAN 丢掉一半数据集仅付出 $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.262$ 奈特（$\mathrm{JS} \approx 0.216$ 奈特）。

<!--en:597c5f0a-->
- **局部恢复梯度为零**：在被覆盖模式上，$D^\star(x) = \log(p/2p) = -\log 2$ 在 $\operatorname{supp}(q)$ 上为常数，因此 $\nabla_x D^\star(G(z)) = \mathbf{0}$，无法将样本拉向缺失模式。

<!--en:7144e1dc-->
::: {.slide title="实现交替的评判器与生成器更新步" layout="tight"}

<!--en:873e9ee9-->
[框架实现]{.kicker}

<!--en:fc334844-->
`update_D` 截断生成样本的梯度以防反传至 `net_G`，而 `update_G` 在 `net_D` 完成半步更新后重新计算评判器分数，并以目标标签 $1$ 最小化非饱和交叉熵：

<!--en:5b36c026-->
::: {.slide title="实现交替的评判器与生成器更新步（续）" layout="tight"}

<!--en:873e9ee9-2-->
[框架实现]{.kicker}

<!--en:2b503990-->
::: {.slide title="交替 GAN 训练循环" only="pytorch"}

<!--en:d7e2024d-->
[训练基础设施]{.kicker}

<!--en:f84e15b8-->
`train_gan` 在小批量上交替执行 `update_D` 与 `step_G`，采用较低动量 $\beta_1 = 0.5$ 的 Adam（Radford 等，2015），使一阶矩估计能快速响应变化的对手：

<!--en:3d9ecd5c-->
::: {.slide title="交替 GAN 训练循环（续）" only="pytorch"}

<!--en:d7e2024d-2-->
[训练基础设施]{.kicker}

<!--en:c0087243-->
每个小批量抽取新的潜在向量，执行一次评判器步与一次生成器步，并在设备上累加损失：

<!--en:6908984b-->
::: {.slide title="交替 GAN 训练循环" only="jax"}

<!--en:d7e2024d-3-->
[训练基础设施]{.kicker}

<!--en:f84e15b8-2-->
`train_gan` 在小批量上交替执行 `update_D` 与 `step_G`，采用较低动量 $\beta_1 = 0.5$ 的 Adam（Radford 等，2015），使一阶矩估计能快速响应变化的对手：

<!--en:9a58562a-->
::: {.slide title="交替 GAN 训练循环（续）" only="jax"}

<!--en:d7e2024d-4-->
[训练基础设施]{.kicker}

<!--en:c0087243-2-->
每个小批量抽取新的潜在向量，执行一次评判器步与一次生成器步，并在设备上累加损失：

<!--en:39216bea-->
::: {.slide title="基准 1：倾斜二维高斯上的线性生成器"}

<!--en:e3a422f9-->
[闭式验证]{.kicker}

<!--en:1baf7ead-->
为定量检验理论预测，按 $x = zA + b$（$z \sim \mathcal{N}(0, I_2)$）生成 $1{,}000$ 个点使 $p = \mathcal{N}(b, A^\top A)$，并训练单线性层 $G(z) = zA_q + \mu_q$：

<!--en:4ab4f9f3-->
- **精确闭式高斯 $q$**：由于 $G$ 为线性，每一步训练中 $q = \mathcal{N}(\mu_q, A_q^\top A_q)$ 都具有精确的均值与协方差——尽管训练全程从未计算 $q(x)$。

<!--en:7761c022-->
- **非线性评判器需求**：因 $\Sigma_p \neq \Sigma_q$，真实对数密度比 $\lambda(x) = \log(p(x)/q(x))$ 是 $x$ 的二次函数，因此采用 3 层 leaky-ReLU MLP 评判器（$2 \to 16 \to 16 \to 1$，斜率 $0.2$）。

<!--en:0627d10f-->
::: {.slide title="二维高斯上收敛至平衡点"}

<!--en:63718f6d-->
[实验验证]{.kicker}

<!--en:0246a421-->
以批量大小 $8$ 训练 $20$ 轮（`lr_D = 0.05`、`lr_G = 0.005`，让评判器紧跟最优响应），双方损失在 $10$ 轮内即收敛到理论平衡值：

<!--en:515b310e-->
- **平衡损失水平**：评判器损失 $-V(D)$ 升至 $2\log 2 \approx 1.386$（随机猜测），生成器损失稳定在 $\log 2 \approx 0.693$。

<!--en:555f43b4-->
- **以奈特计的精确拟合**：计算多维高斯闭式 KL 散度证实，$D_{\textrm{KL}}(q \,\|\, p)$ 从初始化时的 $7.5\text{--}7.9$ 奈特降至 $0.02\text{--}0.06$ 奈特：

<!--en:e982d74e-->
::: {.slide title="训练好的评判器是否恢复了 log(p/q)？"}

<!--en:94749d80-->
[检验密度比]{.kicker}

<!--en:e9aef6fa-->
冻结一个扰动生成器 $q$（$D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ 奈特），针对它从头训练 leaky-ReLU 评判器 $2{,}000$ 步，检验 $D(x)$ 是否恢复解析对数密度比 $\lambda(x) = \log(p(x)/q(x))$：

<!--en:cb51a299-->
- **样本重叠区高精度吻合**：在 $200$ 个真实点与 $200$ 个生成点上，$D(x)$ 与 $\lambda(x)$ 的相关系数 $\approx 0.98$，可解释方差 $R^2 > 0.90$：

<!--en:a05c970d-->
- **极端负尾部为何趋平（$\lambda \ll 0$）**：分段线性的 leaky-ReLU 网络在尾部仅做线性外推而非二次外推；且当 $D(x') \ll 0$ 时，评判器的对数损失梯度 $\sigma(D(x')) \approx e^{D(x')}$ 趋近于零。

<!--en:4a7f9131-->
::: {.slide title="远距离起点下的饱和与非饱和损失对比"}

<!--en:337d8cee-->
[受控消融]{.kicker}

<!--en:4cf9c11d-->
将初始生成器偏置平移 $(-6, 6)$，使 $q$ 距数据约 $8$ 个单位（$D_{\textrm{KL}}(q \,\|\, p) \approx 345$ 奈特）。在相同小批量下各跑三个随机种子，以隔离生成器权重的影响：

<!--en:f3f1e1fe-->
- 到第 $2$ 轮时，两个评判器都轻易分开了遥远的点云（$D(x') \ll 0$，评判器损失 $\approx 0$）。

<!--en:0bffb05a-->
- **饱和生成器（$w_{\textrm{sat}} = \sigma(D(x')) \approx 0$）**：在起点附近彻底停滞（20 轮后仍有 $335\text{--}340$ 奈特）。

<!--en:4649e9b3-->
- **非饱和生成器（$w_{\textrm{ns}} = \sigma(-D(x')) \approx 1$）**：保留 leaky-ReLU 评判器的空间斜率 $\nabla_x D(x')$，收敛至百分之几奈特以内。

<!--en:7891f162-->
::: {.slide title="扩展至图像：Fashion-MNIST 上的 MLP GAN"}

<!--en:70f46527-->
[高维合成]{.kicker}

<!--en:1ba5b30c-->
在 $60{,}000$ 张 Fashion-MNIST 图像（$28 \times 28 = 784$ 像素，缩放到 $[-1, 1]$）上训练 leaky-ReLU MLP（$G$：$100 \to 256 \to 512 \to 784$ 接 $\tanh$；$D$：$784 \to 512 \to 256 \to 1$）$20$ 轮（Adam $\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$，批量大小 $64$）：

<!--en:8f3d8f35-->
- **视觉质量**：MLP 生成器捕捉到了可辨识的服饰轮廓（长裤、衬衫、鞋靴、包袋），但因全连接层忽略二维空间局部性，像素纹理呈颗粒状。

<!--en:9c52226f-->
- **与平衡点的持续差距**：经过 $20$ 轮，评判器损失（$\sim 1.05$）仍低于 $2\log 2 \approx 1.39$，生成器损失（$\sim 1.4$）仍高于 $\log 2 \approx 0.69$。

<!--en:44c64906-->
- **诊断模糊性**：缺乏闭式密度时，单靠损失曲线无法区分生成质量不足、评判器记忆训练集或服饰类别遗漏。

<!--en:443611b0-->
::: {.slide title="概念自测：最优评判器与梯度权重"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:c0662d79-->
自测对经典极小极大 GAN 分析的理解：

<!--en:5b39da61-->
1. **梯度权重之比**：某生成样本获得判别器 logit $D(x') = -5$。在非饱和损失下，其逐样本梯度权重是饱和极小极大损失下的多少倍？

<!--en:503d8f60-->
2. **解读平衡评判器损失**：训练结束时，判别器损失为 $2\log 2 \approx 1.386$。这能否证明生成器分布 $q$ 已匹配数据分布 $p$？

<!--en:bb3f1034-->
3. **饱和评判器隐藏单元**：若在远距离起点高斯问题中将评判器的 leaky-ReLU 激活值替换为 $\tanh$ 单元，为何连非饱和生成器也会停滞？

<!--en:557b98b6-->
**答案**：

<!--en:e9aab23e-->
1. 权重之比为 $\frac{w_{\textrm{ns}}(x')}{w_{\textrm{sat}}(x')} = \frac{\sigma(-D(x'))}{\sigma(D(x'))}$ $= e^{-D(x')} = e^5 \approx \mathbf{148.4\times}$（在 $D(x') = -3$ 时为 $e^3 \approx 20.1\times$）。

<!--en:aa6408b7-->
2. **不能**。任意常数零评判器 $D(x) = 0$（例如欠训练、失活或过强惩罚的评判器）无论 $q$ 距 $p$ 多远，损失都等于 $2\log 2$。必须直接评估样本或特征距离。

<!--en:8b4e2c35-->
3. 非饱和权重 $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ 仅对空间梯度 $\nabla_\theta D(G_\theta(z))$ 重新缩放。如果评判器内部的 $\tanh$ 隐藏单元在 $\pm 1$ 处饱和，则 $\nabla_x D(x') \approx \mathbf{0}$，于是 $1 \times \mathbf{0} = \mathbf{0}$。

<!--en:bd595cb9-->
::: {.slide title="小结：经典极小极大 GAN 框架"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:b2deb230-->
| 概念 / 组件 | 数学表达式 | 平衡点 / 取值范围 | 实践作用与陷阱 |

<!--en:a5240a60-->
| **极小极大价值函数** | $V(D) = \mathbb{E}_p[\log\sigma(D(x))] + \mathbb{E}_q[\log\sigma(-D(x'))]$ | $V(D^\star) = -2\log 2 \approx -1.386$ | 均衡真伪样本上的二元交叉熵 |

<!--en:c4d5fb5c-->
| **最优评判器 logit** | $D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$ | $D^\star(x) = 0 \iff q(x) = p(x)$ | 仅凭样本即可估计对数密度比 |

<!--en:254f73a9-->
| **总体散度** | $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ | $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ | 只要支集不相交即在 $\log 2$ 处饱和 |

<!--en:90e38f4d-->
| **饱和 $G$ 权重** | $w_{\textrm{sat}}(x') = \sigma(D(x'))$ | $D = 0$ 时 $w_{\textrm{sat}} = \frac{1}{2}$ | $D(x') \ll 0$ 时按 $e^{D(x')} \to 0$ 衰减；远离数据时停滞 |

<!--en:28de8998-->
| **非饱和 $G$ 损失** | $-\mathbb{E}_z[\log\sigma(D(G(z)))]$，$\;w_{\textrm{ns}}(x') = \sigma(-D(x'))$ | 在 $D^\star$ 处沿 $2\,D_{\textrm{KL}}(m \,\|\, p)$ 下降 | $D(x') \ll 0$ 时保持单位权重；实践标准选择 |

<!--en:96f1a3b9-->
| **模式遗漏** | $q$ 仅覆盖 $p$ 的部分模式 | 丢掉一半 $p$ 仅耗费 $\approx 0.26$ 奈特 | 被覆盖模式上 $\nabla_x D^\star = \mathbf{0}$，无拉力指向缺失模式 |
