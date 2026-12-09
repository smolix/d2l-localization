<!--en:b0bebc98-->
# 对抗目标函数与散度

<!--en:f7a226f3-->
大多数 GAN 实现都提供多种可互换的训练目标：非饱和 logistic 损失、最小二乘损失（LSGAN）、合页损失以及 Wasserstein 损失。:numref:`sec_basic_gan` 分析了 logistic 目标，表明其最优判别器恢复对数密度比 $\lambda(x) = \log(p(x)/q(x))$，极小极大值等于 Jensen–Shannon 散度——一个在 $p$ 与 $q$ 支集不再重叠时便发生饱和的量。其他目标函数分别度量什么散度？当生成样本远离数据时，梯度消失究竟源于损失函数、评判器架构，还是底层的散度？

<!--en:1f477316-->
这一族目标函数中的每一种，要么改变了施加在评判器输出上的打分函数，要么改变了评判器优化所用的函数类 $\mathcal{T}$。无约束评判器配合分类损失所计算的是 $f$-散度，它们仅依赖逐点密度比 $p(x)/q(x)$。相反，若将评判器限制在光滑函数类上并使用线性收益，则得到*积分概率度量*（IPM），例如最大均值差异（MMD）与 Wasserstein-1 距离（$W_1$），即便支集不相交，它们仍对空间距离保持敏感。下面我们推导这两类目标，并在分离的一维高斯分布与二维高斯混合分布上比较它们的表现。

<!--en:7e9338cb-->
## 通用模板

<!--en:e7777891-->
在 :numref:`sec_basic_gan` 中，评判器在真实样本 $x \sim p$ 上获得 $\log \sigma(D(x))$，在生成样本 $x' \sim q$ 上获得 $\log \sigma(-D(x'))$。将这些对数似然项替换为定义在评判器函数类 $\mathcal{T}$ 上的一般收益函数 $\ell_p$ 与 $\ell_q$，便得到通用对抗差异：

<!--en:3f48aaea-->
取 $\ell_p(t) = \log \sigma(t)$、$\ell_q(t) = \log \sigma(-t)$ 且 $\mathcal{T}$ 无约束时，即恢复 $2\,\mathrm{JS}(p, q) - 2\log 2$。本节通篇采用评判器最大化期望收益之和的约定（等价于最小化负收益，称为评判器损失）。

<!--en:25de18c5-->
:numref:`tab_gan_objective_families` 按两个维度梳理了本章的目标函数：评判器是对单个样本打分还是对真伪样本对打分，以及评判器函数类 $\mathcal{T}$ 是无约束还是带正则化的。

<!--en:8659ed60-->
: 按评判器输入与函数类约束划分的对抗目标分类。

<!--en:75ec0b3e-->
| | 无约束评判器 | 受约束或带惩罚评判器 |

<!--en:e56c1697-->
| **单样本评判器** | 分类损失（logistic、最小二乘、合页）$\to$ 关于 $p/q$ 的 $f$-散度 | RKHS 球（MMD）或 Lipschitz 球（$W_1$）上的线性收益；带谱规范化的合页损失 |

<!--en:5c5dbbe8-->
| **成对评判器** | 相对配对损失（RpGAN，:numref:`sec_gan_relativistic`） | 带零中心梯度惩罚 $R_1 + R_2$ 的配对损失（R3GAN，:numref:`sec_gan_convergence`、:numref:`sec_dcgan`） |

<!--en:eced794a-->
注意，对任意固定评判器 $T$，:eqref:`eq_gan_template` 中的期望都是分布 $q$ 的线性泛函。由于一族线性泛函的上确界是凸函数，固定 $p$ 时 $d(p, q)$ 关于概率测度 $q$ 总是凸的。然而，由于神经网络 $G_\theta$ 所参数化的分布集合 $\{q_\theta\}$ 并非凸集，分布空间中的凸性并不意味着关于生成器参数 $\theta$ 的凸性（练习 :exref:`ex_objectives-convexity-parameterization`）。

<!--en:88d4aba8-->
## 分类损失与 $f$-散度

<!--en:9947de54-->
### 二元结果示例

<!--en:5eed8745-->
考虑二元结果空间（正面与反面），数据分布为 $p = (\tfrac34, \tfrac14)$，生成器分布为 $q = (\tfrac14, \tfrac34)$，两者以相等先验概率 $\tfrac12$ 采样。给定观测结果，它来自 $p$ 的贝叶斯后验概率为 $\eta = p/(p + q)$，正面取 $\tfrac34$，反面取 $\tfrac14$。盲猜（$D = 0$）无论结果如何均预测 $\tfrac12$。观测结果带来的期望损失降幅取决于所用的分类损失：

<!--en:0ff1989c-->
- *对数损失*：最优预测 $\eta$ 达到二元熵 $H_b(\tfrac34) = 0.562$ 奈特，而盲猜为 $\log 2 = 0.693$ 奈特，节省 $0.131\text{ nats} = \mathrm{JS}(p, q)$。

<!--en:edfdd385-->
- 概率上的*平方误差*：预测 $\eta$ 的期望损失为 $\tfrac34 \cdot \tfrac14 = \tfrac{3}{16}$，而预测 $\tfrac12$ 为 $\tfrac14$，节省 $\tfrac{1}{16}$。

<!--en:998eb833-->
- 分数 $t$ 上的*合页损失*：最优分数 $t = +1$（正面）与 $t = -1$（反面）的期望损失为 $2 \cdot \tfrac14 = \tfrac12$，而 $t = 0$ 为 $1$，节省 $\tfrac12 = \mathrm{TV}(p, q) = \tfrac12 \sum |p - q|$。

<!--en:c3cf71c3-->
每种损失都基于同一后验 $\eta$，为同一对 $(p, q)$ 赋予了不同的非负散度。下面我们证明，每一种基于间隔的分类损失都定义一个 $f$-散度。

<!--en:470f8b73-->
### 贝叶斯风险差

<!--en:20c50e8f-->
对称分类损失将同一个间隔收益 $\ell$ 分别作用于真实样本的 $D(x)$ 与生成样本的 $-D(x')$（$\ell_p(t) = \ell(t)$，$\ell_q(t) = \ell(-t)$）：

<!--en:28a91d63-->
此处带符号分数 $t$（真实数据上为 $+D(x)$，生成数据上为 $-D(x')$）即为分类*间隔*。在每个点 $x$ 处，有 $p(x)\ell(t) + q(x)\ell(-t) = 2m(x)\big[\eta(x)\ell(t) + (1 - \eta(x))\ell(-t)\big]$，其中 $m = (p+q)/2$ 且 $\eta(x) = p(x)/(p(x)+q(x))$。在后验 $\eta$ 处的逐点最小期望损失称为*条件贝叶斯风险*：

<!--en:d1b97b41-->
作为关于 $\eta$ 的仿射函数族的下确界，$L(\eta)$ 在 $[0, 1]$ 上是凹函数。常数评判器（$t = 0$）的风险为 $L(\tfrac12)$。观测 $x$ 所带来的风险降幅称为*贝叶斯风险差*：

<!--en:ebfced29-->
它决定了最优值 $\sup_D V_\ell(D) = 2\Delta_\ell(p, q) - 2L(\tfrac12)$。由 Jensen 不等式及 $\mathbb{E}_m[\eta] = \tfrac12$，有 $\Delta_\ell(p, q) \geq 0$。

<!--en:0e2a300a-->
### 作为 $f$-散度的贝叶斯风险差

<!--en:6fef01ab-->
回顾 :numref:`sec_mdl-f-divergences`，$f$-散度是在 $q$ 下对密度比 $\rho(x) = p(x)/q(x)$ 的凸函数 $f$（满足 $f(1) = 0$）取平均：$D_f(p \,\|\, q) = \mathbb{E}_{x \sim q}[f(\rho(x))]$。

<!--en:8f70fb36-->
**命题**。*若条件贝叶斯风险 $L$ 在 $[0, 1]$ 上有限，则*

<!--en:23e6a157-->
*其中 $f$ 在 $[0, \infty)$ 上为凸函数且满足 $f(1) = 0$*。

<!--en:d3aa66ae-->
**证明**。代入 $u = \rho = p/q$ 得 $m = q\,(u+1)/2$ 与 $\eta = u/(u+1)$，于是

<!--en:c8ed785d-->
将 $L(\tfrac12) = \int q\, L(\tfrac12)$ 移入积分号内即得 $\Delta_\ell(p, q) = \mathbb{E}_q[f(\rho)]$。将凹函数 $L(v) = \inf_j \{\alpha_j v + \beta_j\}$ 写为其切线的下包络，可见 $(u+1)L(u/(u+1)) = \inf_j \{\alpha_j u + \beta_j(u+1)\}$ 关于 $u$ 为凹函数；因此 $f(u)$ 为凸函数，且 $f(1) = L(\tfrac12) - L(\tfrac12) = 0$。$\blacksquare$

<!--en:891a5aec-->
因此，任意搭配无约束评判器的对称分类损失都在计算某个 $f$-散度，且其最优评判器 $D^\star(x)$ 是对数密度比 $\lambda(x) = \log(p(x)/q(x))$ 的单调*连接函数*。

<!--en:1c965359-->
### 常见分类损失对应的散度

<!--en:0fa5b553-->
:numref:`tab_gan_loss_divergences` 汇总了四种标准分类损失及其条件贝叶斯风险 $L(\eta)$、贝叶斯风险差 $\Delta_\ell(p, q)$、最优评判器连接 $D^\star(\lambda)$ 以及配套的实用生成器损失。

<!--en:aa607e3f-->
: 搭配无约束评判器的分类损失：间隔损失 $-\ell(t)$、贝叶斯风险 $L(\eta)$、贝叶斯风险差 $\Delta_\ell(p, q)$、最优评判器连接 $D^\star(\lambda)$，以及作用于 $D = D(x')$ 的实用生成器损失。

<!--en:e7af48ed-->
| 损失 | 间隔损失 $-\ell(t)$ | 贝叶斯风险 $L(\eta)$ | 风险差 $\Delta_\ell(p,q)$ | 最优评判器连接 | 生成器损失 |

<!--en:62955b4c-->
| logistic | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p,q)$ | $\lambda$ | $-\log \sigma(D)$ |

<!--en:6ddefe3f-->
| 最小二乘（LSGAN） | $\tfrac14 (1 - t)^2$，$t = 2D - 1$ | $\eta(1-\eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac12 (D - 1)^2$ |

<!--en:b68a0e1d-->
| 平方合页 | $\max(0, 1 - t)^2$ | $4\eta(1-\eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda/2)$ | $-D$ |

<!--en:18a93d8b-->
| 合页 | $\max(0, 1 - t)$ | $2\min(\eta, 1-\eta)$ | $\mathrm{TV}(p,q)$ | $\operatorname{sign} \lambda$ | $-D$ |

<!--en:6388f2dc-->
在 LSGAN :cite:`Mao.Li.Xie.ea.2017` 中，评判器回归到目标 $1$（真实）与 $0$（伪造），在 $t = 2D - 1$ 下对应平方间隔损失 $\tfrac14(1 - t)^2$，度量的是 Vincze–Le Cam 散度 $\chi^2(p \,\|\, m) = \tfrac12 \int (p-q)^2/(p+q)$ 的四分之一。合页损失 :cite:`Lim.Ye.2017` 度量全变差距离 $\mathrm{TV}(p, q) = \tfrac12 \int |p - q|$，其最优评判器输出 $\operatorname{sign} \lambda$（在 $\eta = \tfrac12$ 处，$[-1, 1]$ 内任意值均最优）。平方合页损失与合页损失共享相同的间隔和生成器目标 $-D(x')$，但其平滑连接 $\tanh(\lambda/2)$ 保留了 $\lambda$ 的幅值信息。实践中，每种损失都采用与 $q = p$ 共享同一平衡点的非饱和生成器目标（最后一列）。

<!--en:cc8ec623-->
### Fenchel–Young 变分界（$f$-GAN）

<!--en:e84895f9-->
由于 :eqref:`eq_gan_margin` 对 $D$ 与 $-D$ 施加相同的收益，其贝叶斯风险满足 $L(\eta) = L(1 - \eta)$，从而每个分类风险差 $\Delta_\ell(p, q)$ 关于 $p$ 与 $q$ 均对称且上界为 $L(\tfrac12)$（练习 :exref:`ex_objectives-divergences-a-loss-can-reach`）。要触及非对称或无界的 $f$-散度（如前向 KL 散度 $D_{\textrm{KL}}(p \,\|\, q)$），就需要非对称收益 $\ell_p \neq \ell_q$。

<!--en:4a6bb0e7-->
设 $f^*(t) = \sup_u \{ut - f(u)\}$ 为凸散度函数 $f$ 的*凸共轭*。由 Fenchel–Young 不等式，对所有 $u, t$ 有 $f(u) \geq ut - f^*(t)$，等号在 $t = f'(u)$ 时成立。令 $u = \rho(x) = p(x)/q(x)$、$t = T(x)$ 并在 $q$ 下取期望（利用 $\mathbb{E}_q[\rho\, T] = \mathbb{E}_p[T]$），即得 $f$-GAN :cite:`Nowozin.Cseke.Tomioka.2016` 的变分下界（:numref:`sec_mdl-f-gan-dual`）：

<!--en:9e3d719f-->
这恰好契合模板 :eqref:`eq_gan_template`，其中 $\ell_p(t) = t$、$\ell_q(t) = -f^*(t)$，且在最优评判器 $T^\star(x) = f'(\rho(x))$ 处取紧（练习 :exref:`ex_objectives-variational-bound-eqref-eq`）。对前向 KL 散度，$f(u) = u \log u$ 的凸共轭为 $f^*(t) = e^{t-1}$，最优评判器为 $T^\star(x) = 1 + \log \rho(x) = 1 + \lambda(x)$。

<!--en:868e7e2f-->
### 实验验证评判器连接函数

<!--en:55a85e78-->
现在我们验证在 logistic、最小二乘、合页与前向 KL 目标下训练的评判器是否各自学到了关于 $\lambda(x)$ 的理论连接函数：$\lambda$、$\sigma(\lambda)$、$\operatorname{sign} \lambda$ 与 $1 + \lambda$。我们将 $p$ 定义为三个二维高斯的等权混合，并构造一个扰动后的三成分混合 $q$，使 $\lambda(x)$ 处处解析已知。

<!--en:78b24c83-->
在固定网格上做数值积分即可求出任意此类混合分布 $q$ 的 $\mathrm{JS}(p, q)$。本节后文也将用同一函数在每一步为训练中的生成器打分。

<!--en:81188469-->
手工设定的 $q$ 距数据仅有百分之几奈特，大致对应训练后期生成器面临的失配规模。评判器是一个小型 leaky-ReLU 网络，包含两个各 64 单元的隐藏层。

<!--en:48ec9dd4-->
每种损失都以二元组形式存储——即 :numref:`tab_gan_loss_divergences` 中的评判器损失与生成器损失，二者均基于评判器对真实小批量的打分 `r` 与对生成小批量的打分 `f` 写出。

<!--en:b921cfd1-->
连接函数刻画的是面对固定 $q$ 时的最优响应，因此我们针对手工设定的 $q$，分别用上述三种损失从头训练新评判器，再用第四个评判器最大化前向 KL 下界 $\mathbb{E}_p[T] - \mathbb{E}_q[e^{T-1}]$。

<!--en:08179a25-->
我们在来自 $p$ 的 300 个点与来自 $q$ 的 300 个点上评估每个训练好的评判器，将其输出对真实对数密度比 $\lambda(x)$ 作图，并与理论连接函数（虚线）对照。

<!--en:3b107ff7-->
四个网络全部紧贴各自预测的 $\lambda(x)$ 理论连接：恒等映射 $\lambda$、sigmoid 函数 $\sigma(\lambda)$、阶跃函数 $\operatorname{sign} \lambda$ 以及平移恒等映射 $1 + \lambda$。注意合页评判器在 $\lambda = 0$ 附近的散点较宽，因为此处 $[-1, 1]$ 内的任意输出都能达到最小条件风险。

<!--en:6cad5a0b-->
## 积分概率度量

<!--en:ebe34999-->
$f$-散度将无约束评判器与非线性收益配对，而*积分概率度量*（IPM）则采用线性收益 $\ell_p(t) = t$ 与 $\ell_q(t) = -t$，并将评判器限制在对称函数类 $\mathcal{F}$ 内（:numref:`sec_mdl-ipm-mmd`）：

<!--en:985bbdcf-->
如果不对 $\mathcal{F}$ 施加约束，只要 $p \neq q$，将 $T$ 乘以任意大正数就会让期望之差趋于 $+\infty$。当 $\mathcal{F}$ 由光滑函数构成时，$d_{\mathcal{F}}(p, q)$ 反映的是 $\mathcal{X}$ 的空间几何，而不仅仅是逐点密度比 $p(x)/q(x)$。

<!--en:237826fe-->
### 最大均值差异（MMD）

<!--en:9ee89f9c-->
给定正定核 $k(x, x')$——例如带宽为 $s$ 的高斯 RBF 核 $k(x, x') = \exp(-\|x - x'\|^2/(2s^2))$——取 $\mathcal{F}$ 为与 $k$ 对应的再生核希尔伯特空间（RKHS）的单位球，即得*最大均值差异* :cite:`Gretton.Borgwardt.Rasch.ea.2012`（:numref:`sec_mdl-ipm-mmd`），其平方可用成对核期望闭式表示：

<!--en:77f3fd92-->
最优检验函数（在缩放意义下）为*见证函数* $w(x) = \mathbb{E}_{\tilde x \sim p}[k(x, \tilde x)] - \mathbb{E}_{\tilde x' \sim q}[k(x, \tilde x')]$，它度量某点对 $p$ 与对 $q$ 平均相似度之差。由于 :eqref:`eq_gan_mmd2` 无需评判器网络，生成器可以直接最小化无偏有限样本估计量 `mmd2_unbiased`（:numref:`sec_dcgan` 也用它计算 KID）。

<!--en:3822fbdf-->
### Wasserstein-1 距离（$W_1$）

<!--en:730a3889-->
取 $\mathcal{F}$ 为 *1-Lipschitz* 函数类（对所有 $x, y$ 满足 $|T(x) - T(y)| \leq \|x - y\|$），由 Kantorovich–Rubinstein 对偶（:numref:`sec_mdl-optimal-transport`）即得 *Wasserstein-1*（又称*推土机*）距离：

<!--en:58e2ba42-->
其中 $\Pi(p, q)$ 是边缘分布为 $p$ 与 $q$ 的联合传输计划集合。最优 1-Lipschitz 评判器（*Kantorovich 势*）沿从 $q$ 到 $p$ 的最优传输射线具有单位梯度范数。在一维情形下，$W_1(p, q) = \int_{-\infty}^\infty |F_p(t) - F_q(t)|\,dt$，因此将分布平移 $\mu$ 恰好给出 $W_1(p, q) = |\mu|$，无论相距多远都保持恒定的单位斜率。

<!--en:db599f66-->
在高维空间中，Wasserstein GAN（WGAN）主要通过三种机制在神经网络评判器 $T$ 上近似 1-Lipschitz 约束：

<!--en:1a69e02c-->
1. *权重裁剪* :cite:`Arjovsky.Chintala.Bottou.2017`：将权重截断至 $[-c, c]$，以牺牲网络容量为代价强制满足某个依赖架构的常数 $\kappa$ 下的 $\kappa$-Lipschitz 连续性。

<!--en:2fc08a11-->
2. *梯度惩罚*（WGAN-GP）:cite:`Gulrajani.Ahmed.Arjovsky.ea.2017`：在真实样本与生成样本之间的随机插值点 $\tilde x = u x + (1-u)x'$ 处加入 $\gamma\,\mathbb{E}[(\|\nabla_x T(\tilde x)\| - 1)^2]$。

<!--en:7f48a98e-->
3. *谱规范化* :cite:`Miyato.Kataoka.Koyama.ea.2018`：用每个权重矩阵的最大奇异值 $\sigma_{\max}(W)$ 对其归一化，将每个线性层的 Lipschitz 常数限制在 $1$ 以内。

<!--en:0191e76e-->
注意合页损失架起了两类度量之间的桥梁：当 $|D(x)| \leq 1$ 时其收益是线性的，因此无约束合页评判器对应受限于 $|D(x)| \leq 1$ 的函数类上的 IPM（度量为 $2\,\mathrm{TV}(p, q) - 2$）。将合页损失与谱规范化结合（使 $D$ 同时有界且 $\kappa$-Lipschitz，如 SAGAN 与 BigGAN 所示），所得到的评判器在距离不超过 $2/\kappa$ 时像 $\kappa\,W_1$ 一样线性增长，超出后才饱和。

<!--en:2ffc5766-->
### 高维空间中的样本复杂度

<!--en:63570ae4-->
固定核 MMD 与经验 $W_1$ 在样本复杂度上差异显著：无偏 $\mathrm{MMD}^2$ 估计量以与维度无关的速率 $O(n^{-1/2})$ 收敛 :cite:`Gretton.Borgwardt.Rasch.ea.2012`（尽管在固定核下，给定偏移量对应的真实 $\mathrm{MMD}^2$ 本身可能随维度升高而缩小 :cite:`Ramdas.Reddi.Poczos.ea.2015`），而在维度 $d_x > 2$ 时，代入式经验 $W_1$ 距离受维度灾难制约，收敛速率仅为 $O(n^{-1/d_x})$ :cite:`Weed.Bach.2019`。与此同时，当 $\rho = p/q$ 较大时，变分 $f$-散度估计量可能出现极高方差：例如在前向 KL 对偶界中，$e^{T^\star(x') - 1} = \rho(x')$ 在 $q$ 下的方差等于 $\chi^2(p \,\|\, q)$，即便 $D_{\textrm{KL}}(p \,\|\, q) < \infty$ 也可能发散（练习 :exref:`ex_objectives-estimation-and-dimension`）。

<!--en:fee94940-->
## 远离数据与靠近数据时的梯度

<!--en:f83e453c-->
### 散度斜率与分离距离

<!--en:8cdbd260-->
为观察总体散度随两个分布分离的变化，考虑 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$ 关于分离距离 $\mu > 0$ 的函数。此处 $W_1(p, q) = \mu$ 具有恒定导数 $1$，$\mathrm{JS}(p, q)$ 可通过数值积分求得，而带宽为 $s$ 的高斯 RBF 核下的 $\mathrm{MMD}^2(p, q)$ 具有精确高斯积分：

<!--en:26b9c8c2-->
其关于 $\mu$ 的导数在 $\mu = \sqrt{s^2 + 2}$（$s = 4$ 时 $\approx 4.2$）处达到峰值，随后按 $e^{-\mu^2/(2(s^2+2))}$ 衰减。

<!--en:3a678a95-->
如上图与 :numref:`fig_gan_critics_separated` 所示，$\mathrm{JS}(p, q)$ 的导数到 $\mu = 7$ 时已下降超过两个数量级（$0.0013$ 对比 $\mu = 1$ 时的 $0.20$），在 $\mu = 20$ 时更是跌至 $1.5 \times 10^{-22}$。相比之下，$W_1$ 在任意距离上都保持单位斜率，而 $\mathrm{MMD}^2$ 在高达核带宽 $s$ 量级的分离距离内都能维持强劲梯度。

<!--en:edb4e05b-->
![当 $p$（蓝）与 $q$（橙）支集不相交时的最优评判器。左：JS 最优评判器 $\log(p/q)$ 在 $\operatorname{supp}(p)$ 上取 $+\infty$、在 $\operatorname{supp}(q)$ 上取 $-\infty$，在两者上斜率均为零。中：$W_1$ 的 Kantorovich 势是单位斜率的线性斜坡。右：MMD 见证函数 $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ 是核峰的光滑之差，其尾部朝向 $p$ 倾斜。](../img/mdl-gan-critics-separated.svg)

<!--en:98df1a64-->
### 从分离起点训练的评判器

<!--en:77f76371-->
理论散度曲线假定评判器在所有可测函数上达到最优。实践中，评判器是一个有限规模的神经网络，每步生成器更新前只训练寥寥数步。为检验训练中的评判器在远距离初始化下的表现，我们从 $\theta_0 = 6$ 出发，用一维位置生成器 $q_\theta = \mathcal{N}(\theta, 1)$（$x' = \theta + z$）去拟合 $p = \mathcal{N}(0, 1)$；生成器采用朴素 SGD 更新 $\theta$（使步长直接反映梯度幅值），评判器为双隐藏层 ReLU 网络，每步生成器更新前更新 5 次。

<!--en:fcc72060-->
`train_shift` 对每步生成器更新执行五步 Adam 评判器更新，使评判器保持在最优响应附近。生成器采用学习率为 $0.01$ 的朴素梯度步：若用 Adam，每一步都会被缩放到接近学习率的量级，从而掩盖我们真正想观察的梯度大小。该函数记录每步的 $\theta$ 与生成器梯度。正的 `gp` 向评判器损失中加入梯度惩罚，`one_sided=True` 仅惩罚大于 1 的斜率 $\max(0, |T'| - 1)^2$；当 `critic_loss` 设为 `None` 时，生成器直接最小化两个小批量上的 `gen_loss`。

<!--en:7dc1085e-->
我们在三个随机种子上对比六种配置：饱和 logistic、非饱和 logistic、合页、WGAN-GP（$\gamma = 10$，双侧惩罚 $(|T'| - 1)^2$）、单侧惩罚 $\max(0, |T'| - 1)^2$ 的 WGAN-GP，以及中位数带宽 MMD。每次运行均报告前 100 步生成器梯度幅值的中位数、$\theta$ 的轨迹、*到达*步数（首次满足 $|\theta| < 0.5$ 的步数），以及到达后的*最远*偏离 $\max |\theta|$。

<!--en:17eacacf-->
实验结果清楚揭示了实用神经评判器与无约束理论最优解之间的差异：

<!--en:6ddf4f87-->
- **饱和与非饱和 logistic**：与 :numref:`sec_basic_gan` 一致，饱和生成器梯度极小（$\sim 0.01$），$\theta$ 几乎纹丝不动（仅从 $6.0$ 移至 $5.76$）；而非饱和生成器获得强劲梯度（$\sim 3$），在 400 步之前便抵达目标。

<!--en:a555fb01-->
- **合页评判器**：尽管理论最优合页评判器 $\operatorname{sign} \lambda$ 在两个点云内部斜率均为零，有限 ReLU MLP 却以 $1.1\text{--}1.7$ 的斜率平滑跨越空白间隔，在 $700\text{--}950$ 步将生成器推向目标。

<!--en:78404f8c-->
- **中位数带宽 MMD**：除饱和组外，这是唯一在 1,500 步时仍未到达的一组（此时 $\theta \approx 1.3$）。这里的生成器推进较慢，但并未停滞。由于中位数启发式使带宽始终与分离距离同量级，梯度从未消失；不过其幅值 $\sim 0.2$ 约为下一项 $W_1$ 评判器斜率的六分之一，因此步长 $0.01$ 的朴素梯度步相应需要更多步数。

<!--en:75587f3d-->
- **双侧与单侧 WGAN-GP**：两组 $W_1$ 都以 $\approx 1.26$ 的斜率将生成器向内拉动（最小化 $-ad + 10(a-1)^2$ 得 $a = 1 + d/20$），并在约 500 步时到达。然而到达之后，每一次双侧 `W1 + GP` 运行都出现剧烈过冲（`farthest` $> 1$，甚至达 $> 7$），而单侧运行从未偏离超过到达点（`farthest` $\le 0.5$），到 1,000 步时全部落在原点 $0.06$ 以内。原因何在？一旦 $\theta$ 跨过 $0$，评判器必须将斜率从负反转为正。由于双侧惩罚 $(|T'| - 1)^2$ 对平坦评判器（$T' = 0$）施加高达 $\gamma$ 的惩罚，它在零斜率处制造了一道势垒，把评判器困在旧斜率符号上（$1 - d/20$）或导致所有 ReLU 单元失活，正如我们在下方第 1,500 步检查评判器斜率与活跃 ReLU 数目时所证实的：

<!--en:3b6d49b8-->
单侧惩罚 $\max(0, |T'| - 1)^2$ 在 $|T'| \leq 1$ 时不施加任何惩罚，允许评判器在 $\theta$ 抵达数据时自由穿过零斜率。:numref:`sec_gan_convergence` 将进一步分析在平衡点处主动把评判器斜率拉向零的零中心惩罚（$R_1$ 与 $R_2$）。

<!--en:c51cc6f3-->
### 在二维高斯混合上对比五种目标函数

<!--en:07949ab4-->
接下来，我们在生成器与数据支集重叠的情形下对比五种目标：非饱和 logistic、最小二乘、合页、平方合页以及多带宽 MMD（$s \in \{0.5, 1.0, 2.0\}$）。生成器 `MixtureGenerator` 参数化一个三成分高斯混合，初始均值偏移为 `mu_0`，初始尺度较窄 `A_0 = 0.4 * I`（$\mathrm{JS}(p, q_0) \approx 0.53$ 奈特）。

<!--en:02efdecb-->
初始分布距数据约半奈特。MMD 组在带宽为 $0.5$、$1$ 和 $2$ 的三个 RBF 核之和下最小化无偏小批量 $\mathrm{MMD}^2$，从而在多个尺度上都保持敏感。

<!--en:2c7d4ef8-->
`train_toy` 接收两个损失函数作为参数，交替执行一步评判器更新与一步生成器更新。评判器损失设为 `None` 的 MMD 组仅执行生成器步，直接作用于 `mmd2_loss(X, fake)` 而非评判器打分。每隔 200 步记录一次精确的 $\mathrm{JS}(p, q_t)$。

<!--en:1ac9d9d8-->
对每种目标的三个随机种子，我们报告最后 2,000 步内 $\mathrm{JS}(p, q_t)$ 的中位数，以及首次达到 $\mathrm{JS}(p, q_t) < 0.1$ 与 $< 0.01$ 奈特的步数。

<!--en:e0236c73-->
五种目标全部将 $\mathrm{JS}(p, q_t)$ 从 $0.53$ 奈特降至千分之几奈特乃至更低。无需跟踪移动评判器的直接 MMD 最小化取得了最紧的最终拟合（$0.0001$ 奈特），而合页损失的稳态略高（$0.003\text{--}0.007$ 奈特），高于平滑连接目标（logistic、最小二乘与平方合页均 $\leq 0.0024$ 奈特；练习 :exref:`ex_objectives-plateaus-lag`）。接下来，:numref:`sec_gan_relativistic` 将考察成对比较真实样本与生成样本、而非孤立打分的评判器。

<!--en:30ac03ff-->
## 小结

<!--en:c3d48236-->
每一种单样本对抗目标都是在评判器函数类 $\mathcal{T}$ 上对期望收益取上确界（:eqref:`eq_gan_template`），因而虽然关于生成器参数 $\theta$ 仍然非凸，关于分布 $q$ 却是凸的。当评判器无约束时，对称间隔分类损失度量由其贝叶斯风险差 $\Delta_\ell(p, q)$ 决定的 $f$-散度（:numref:`tab_gan_loss_divergences`），最优评判器输出 $\lambda = \log(p/q)$ 的单调连接函数；而 Fenchel–Young 变分界（:eqref:`eq_gan_fgan_bound`）则将这一对偶推广至非对称 $f$-散度。若将非线性收益替换为受约束函数类 $\mathcal{F}$ 上的线性期望，则定义积分概率度量，典型代表是 RKHS 单位球上的最大均值差异与 1-Lipschitz 函数类上的 Wasserstein-1 距离。当支集分离时，$f$-散度会饱和，而 $W_1$ 保持单位斜率、$\mathrm{MMD}^2$ 在核带宽范围内仍提供有效梯度；在实践中，只要搭配非饱和生成器损失，有限神经评判器便能平滑插值跨越间隔。

<!--en:2294243a-->
## 练习

<!--en:f64d284f-->
1. [code] **分布空间与参数空间中的凸性**。每个形如 :eqref:`eq_gan_template` 的目标函数关于 $q$ 均为凸函数，但参数化生成器调整的是 $\theta$ 而非直接调整 $q$。使用 `normal_pdf`、`js_1d` 与 `xs` 完成以下任务。
    1. 令 $p = \mathcal{N}(0, 1)$ 与 $q_0 = \mathcal{N}(8, 1)$。通过二阶差分验证沿线性混合路径 $q_t = (1 - t)\, q_0 + t\, p$，$\mathrm{JS}(p, q_t)$ 关于 $t \in [0, 1]$ 是凸函数。
    1. 现令 $p = 0.7\, \mathcal{N}(-4, 1) + 0.3\, \mathcal{N}(4, 1)$ 与 $q_\theta = \mathcal{N}(\theta, 1)$。绘制 $\theta \in [-6, 6]$ 上的 $\mathrm{JS}(p, q_\theta)$，并指出其局部极小值与局部极大值。
    1. 为何关于 $\theta$ 的这些非凸特征并不与关于 $q$ 的凸性矛盾？
   :exlabel:`ex_objectives-convexity-parameterization`

<!--en:fe1858c5-->
1. **Jensen–Shannon 凸共轭**。两倍 Jensen–Shannon 散度对应散度函数 $f(u) = u \log u - (u + 1) \log \frac{u + 1}{2}$。
    1. 推导其凸共轭 $f^*(t) = -\log(2 - e^t)$，定义域为 $t < \log 2$。
    1. 证明在重参数化 $T(x) = \log(2 \sigma(D(x)))$ 下，最优评判器 $T^\star = f'(\rho)$ 对应 $D^\star = \lambda$，且变分界 :eqref:`eq_gan_fgan_bound` 化为 $2 \log 2 + V(D)$，其中 $V(D)$ 是 :numref:`sec_basic_gan` 中的经典对数损失 GAN 目标。
   :exlabel:`ex_objectives-variational-bound-eqref-eq`

<!--en:d0822db7-->
1. [code] **高斯混合上的生成器权重与评判器滞后**。● 使用 :numref:`subsec_gan_objectives_testbed` 中的 `train_toy` 与五种目标函数。
    1. 将 logistic 评判器损失与线性生成器损失 $-D(x')$（权重 $w = 1$）配对，并在三个随机种子上按首次达到 $\mathrm{JS}(p, q_t) < 0.1$ 奈特的步数，与非饱和损失 $-\log \sigma(D(x'))$ 作比较。利用二者的逐样本权重解释差异。
    1. 通过在三个随机种子上运行两组对照实验，检验合页损失略高的最终 $\mathrm{JS}$ 究竟源于评判器滞后还是小批量噪声：（i）每步生成器更新配 5 步评判器更新；（ii）将评判器批量大小增大至 $4\times$。
   :exlabel:`ex_objectives-plateaus-lag`

<!--en:84b3b57e-->
1. [code] **样本复杂度与维度**。● 令 $p = \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_x})$ 与 $q = \mathcal{N}(\boldsymbol{\mu}, \mathbf{I}_{d_x})$，其中 $\|\boldsymbol{\mu}\| = 1$，从而在任意维度 $d_x$ 下均有 $W_1(p, q) = 1$。
    1. 对 $d_x \in \{1, 2, 10, 50\}$ 与 $n \in \{100, 400, 1600\}$，通过最优线性指派（`scipy.optimize.linear_sum_assignment`）从两个大小为 $n$ 的样本集估计 $W_1$，并在双对数坐标上绘制相对误差随 $n$ 的变化。与带宽 $s = \sqrt{d_x}$ 的 RBF 核无偏 $\mathrm{MMD}^2$ 估计量作对比。
    1. 测量维度 $d_x = 50$ 下从*同一*分布 $p$ 抽取的两个大小为 $n = 256$ 的独立样本集之间的经验 $W_1$ 距离。
    1. 在 `grid_2d` 上通过数值积分计算 `critics['forward KL']` 的前向 KL 变分界 :eqref:`eq_gan_fgan_bound`，并将其与真实值 $D_{\textrm{KL}}(p \,\|\, q) \approx 0.16$ 奈特以及大小为 512 的小批量估计值作对比。当 $T(x')$ 在 $q(x')$ 很小的区域超过 $1 + \lambda(x')$ 时，为何来自 $q$ 的有限小批量可能高估该下界？
   :exlabel:`ex_objectives-estimation-and-dimension`

<!--en:c1e425da-->
1. **分类损失诱导的对称 $f$-散度**。●● 每个间隔分类损失 :eqref:`eq_gan_margin` 都具有对称的贝叶斯风险 $L(\eta) = L(1 - \eta)$，从而度量一个对称 $f$-散度。反之（:citet:`Nguyen.Wainwright.Jordan.2009`，推论 3），设 $f$ 在 $(0, \infty)$ 上为凸函数，满足 $f(1) = 0$、$f(u) = u f(1/u)$ 及 $f(0) = \lim_{u \to 0} f(u) < \infty$，并定义

   $$
   L(\eta) = 2 f(0) - 2 (1 - \eta)\, f\!\left( \frac{\eta}{1 - \eta} \right), \qquad 0 < \eta < 1.
   $$

    1. 证明 $L(\eta)$ 是凹函数、关于 $\tfrac12$ 对称、当 $\eta \to 0$ 或 $1$ 时趋于零，且其贝叶斯风险差满足 $\Delta_\ell(p, q) = D_f(p \,\|\, q)$。
    1. 对可微的 $L$ 与 $\hat\eta = \sigma(t)$，定义真实样本损失 $-\ell(t) = L(\hat\eta) + (1 - \hat\eta) L'(\hat\eta)$。证明 $-\ell(-t) = L(\hat\eta) - \hat\eta L'(\hat\eta)$，条件风险在 $\hat\eta = \eta$ 处取最小值 $L(\eta)$，且 $-\ell(t) \geq 0$。
    1. 验证将该构造应用于 Jensen–Shannon 散度恰好恢复 logistic 损失。
   :exlabel:`ex_objectives-divergences-a-loss-can-reach`

<!--en:48fc4d1f-->
[讨论](https://d2l.discourse.group/t/36809)

<!--en:c21b2e3b-->
对抗目标函数与散度<br>**分类收益与 $f$-散度 · 最优评判器连接 · Fenchel–Young $f$-GAN 对偶 · MMD 与 Wasserstein-1 IPM · 分离支集上的梯度**

<!--en:f42e47c8-->
::: {.slide title="为何 GAN 代码库提供多种目标函数"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:6023ceba-->
- **1. 总体散度饱和**：当支集分离（如 $\mathcal{N}(0, 1)$ 与 $\mathcal{N}(7, 1)$）时，$\mathrm{JS}(p, q)$ 距 $\log 2$ 不足 $0.1\%$，导数仅 $0.0013$。

<!--en:550fbd6c-->
- **2. 评判器函数类几何（$\mathcal{T}$）**：评判器 $D \in \mathcal{T}$ 是在支集之间发生跳变，还是跨越空白间隔保持非零空间梯度 $\nabla_x D(x')$？

<!--en:6e0d21c7-->
- **3. 生成器损失加权**：生成器损失是如实传递 $\nabla_x D(x')$（`w_ns ≈ 1`），还是乘以指数衰减的权重（`w_sat ≈ e^D → 0`）？

<!--en:16b48a87-->
::: {.slide title="对抗差异的通用模板"}

<!--en:4b1803a3-->
[统一表述]{.kicker}

<!--en:2906fe06-->
- **分类收益（$\mathcal{T}$ 无约束）**：非线性间隔损失 $(\ell_p, \ell_q)$ 估计 $\lambda(x) = \log(p/q)$ 的单调连接，并计算 **$f$-散度**（配对时为乘积空间 JS）。

<!--en:cf5a4753-->
- **积分概率度量（$\mathcal{T}$ 受约束）**：在 RKHS 球（**MMD**）或 1-Lipschitz 球（**$W_1$**）上采用线性收益 $\ell_p(t) = t, \ell_q(t) = -t$。

<!--en:7fd92f85-->
- **测度空间中的凸性**：作为关于 $q$ 的线性期望族的上确界，$d(p, q)$ 关于 $q$ 总是凸的（尽管关于生成器权重 $\theta$ 非凸）。

<!--en:e5372b4f-->
::: {.slide title="从后验概率到贝叶斯风险差"}

<!--en:ae898812-->
[二元结果直觉]{.kicker}

<!--en:6b488470-->
- **二态示例（$p = (\frac{3}{4}, \frac{1}{4}), q = (\frac{1}{4}, \frac{3}{4})$）**：每种分类损失都在同一贝叶斯后验 $\eta(x) = \frac{p(x)}{p(x) + q(x)}$（正面 $\frac{3}{4}$、反面 $\frac{1}{4}$）与盲猜基准 $\eta = \frac{1}{2}$ 之间打分。

<!--en:3d73a8f6-->
- **由贝叶斯风险差 $\Delta_\ell = L(\frac{1}{2}) - \mathbb{E}_m[L(\eta)]$ 诱导的散度**：
  - **Logistic**：$\log 2 - H_b(\frac{3}{4}) \approx 0.131\text{ nats} = \mathrm{JS}(p, q)$。
  - **平方（LSGAN）**：$\frac{1}{4} - \frac{3}{16} = \frac{1}{16} = \frac{1}{4}\chi^2(p \,\|\, m)$。
  - **合页**：$1 - \frac{1}{2} = \frac{1}{2} = \mathrm{TV}(p, q)$。

<!--en:2ac2aa22-->
::: {.slide title="定理：每种分类损失都是一个 f-散度"}

<!--en:bd11cf1b-->
[贝叶斯风险差]{.kicker}

<!--en:6329130e-->
- **凹条件贝叶斯风险**：作为关于 $\eta$ 的仿射函数下确界，$L(\eta) = \inf_t \{-\eta\,\ell(t) - (1 - \eta)\,\ell(-t)\}$ 在 $[0, 1]$ 上为凹函数。

<!--en:01a22bf8-->
- **凸 $f$-散度生成函数**：换元为密度比 $u = p(x)/q(x)$（此时 $\eta = u/(u+1)$）使 $f(u)$ 在 $[0, \infty)$ 上为凸函数且 $f(1) = 0$。

<!--en:79ffb371-->
- **单调评判器连接 $D^\star(\lambda)$**：逐点最优评判器是对数密度比 $\lambda = \log(p/q)$ 的单调函数。

<!--en:503e87d4-->
::: {.slide title="标准分类损失与评判器连接"}

<!--en:077f2737-->
[间隔损失分类]{.kicker}

<!--en:5c767302-->
每种间隔损失都给出一个散度差 $\Delta_\ell$ 和一个最优评判器 $D^\star$，即 $\lambda = \log(p/q)$ 的单调**连接**：

<!--en:bb2663a3-->
| 目标函数 | 间隔损失 $-\ell(t)$ | 贝叶斯风险 $L(\eta)$ | 风险差 $\Delta_\ell(p, q)$ | 最优连接 $D^\star(\lambda)$ | 实用 $G$ 损失 |

<!--en:e9743e23-->
| **Logistic** | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p, q)$ | $\lambda$ | $-\log \sigma(D)$ |

<!--en:453b95cb-->
| **最小二乘** | $\tfrac{1}{4}(1 - t)^2$（$t = 2D - 1$） | $\eta(1 - \eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac{1}{2}(D - 1)^2$ |

<!--en:13da453b-->
| **平方合页** | $\max(0, 1 - t)^2$ | $4\eta(1 - \eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda / 2)$ | $-D$ |

<!--en:3feeb406-->
| **合页** | $\max(0, 1 - t)$ | $2\min(\eta, 1 - \eta)$ | $\mathrm{TV}(p, q)$ | $\operatorname{sign}(\lambda)$ | $-D$ |

<!--en:ea3091a9-->
::: {.slide title="Fenchel–Young 变分界（f-GAN）"}

<!--en:12f3df2b-->
[非对称与无界散度]{.kicker}

<!--en:0989a0db-->
- **为何需要非对称收益 $\ell_p \neq \ell_q$**：任何对称间隔损失的风险差都有界（$\Delta_\ell \le L(\frac{1}{2})$），无法表示前向 KL $D_{\textrm{KL}}(p \,\|\, q)$ 这类无界非对称散度。

<!--en:f0b922d8-->
- **Fenchel 共轭 $f^*(t) = \sup_u \{ut - f(u)\}$**：在 $T^\star(x) = f'(p(x)/q(x))$ 处取紧；对前向 KL（$f(u) = u\log u$），$f^*(t) = e^{t-1}$ 且 $T^\star(x) = 1 + \lambda(x)$。

<!--en:c6fe870e-->
::: {.slide title="评判器连接函数的实验验证"}

<!--en:dd69a946-->
[二维高斯混合基准]{.kicker}

<!--en:2367903b-->
针对固定的三成分二维高斯混合 $q$（$\mathrm{JS}(p, q) = 0.033$ 奈特，其中 $\lambda(x) = \log(p(x)/q(x))$ 闭式已知），从头训练 3 层 leaky-ReLU MLP 评判器（$2 \to 64 \to 64 \to 1$）$3{,}000$ 步：

<!--en:74aa0cea-->
- **精确恢复连接函数**：在 $300$ 个真实样本与 $300$ 个生成样本上评估，四个训练好的网络全部紧贴各自关于 $\lambda$ 的理论连接：
  - **Logistic**：恒等映射 $D^\star(\lambda) = \lambda$
  - **最小二乘**：sigmoid 函数 $D^\star(\lambda) = \sigma(\lambda)$
  - **合页**：阶跃函数 $D^\star(\lambda) = \operatorname{sign}(\lambda)$（在 $\lambda = 0$ 附近散点较宽，因为任意 $D \in [-1, 1]$ 均达最优风险）
  - **前向 KL**：平移直线 $T^\star(\lambda) = 1 + \lambda$

<!--en:29061718-->
::: {.slide title="积分概率度量（IPM）与 MMD"}

<!--en:a857ad5d-->
[约束评判器函数类]{.kicker}

<!--en:8ca876e0-->
$f$-散度将无约束评判器与非线性收益配对，而**积分概率度量**（IPM）则在受约束的对称函数类 $\mathcal{F}$ 上使用线性收益 $\ell_p(t) = t$ 与 $\ell_q(t) = -t$：

<!--en:4b68dbdf-->
- **IPM 定义**：
  $$d_{\mathcal{F}}(p, q) = \sup_{T \in \mathcal{F}} \Big\{ \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[T(x')\big] \Big\}$$

<!--en:bb9ab86c-->
- **最大均值差异（MMD；Gretton 等，2012）**：取 $\mathcal{F}$ 为正定核 $k(x, x')$（如高斯 RBF $e^{-\|x - x'\|^2 / (2s^2)}$）对应 RKHS 的单位球，即可得到无需评判器网络的闭式平方距离：
  $$\mathrm{MMD}^2(p, q) = \mathbb{E}_{p,p}[k(x, \tilde{x})] + \mathbb{E}_{q,q}[k(x', \tilde{x}')] - 2\mathbb{E}_{p,q}[k(x, x')]$$

<!--en:02e91377-->
::: {.slide title="Wasserstein-1 距离与 Lipschitz 评判器"}

<!--en:d8b43afd-->
[最优传输对偶]{.kicker}

<!--en:539fbcd8-->
- **Kantorovich–Rubinstein 对偶**：将 IPM 见证函数类 $\mathcal{F}$ 限制为 **1-Lipschitz 函数**（$|T(x) - T(y)| \le \|x - y\|$），即可恢复推土机距离 $W_1(p, q)$。

<!--en:ba61fc73-->
- **三种神经网络强制机制**：权重裁剪（限制容量）、WGAN-GP 射线梯度惩罚（双侧单位斜率目标在 $q = p$ 处制造势垒），以及谱规范化（$W \leftarrow W/\sigma_{\max}(W)$）。

<!--en:d27f6b58-->
::: {.slide title="高维样本复杂度：MMD 对比 W₁"}

<!--en:e192f361-->
[统计标度陷阱]{.kicker}

<!--en:fe432632-->
- **固定核 MMD（任意维度均为 $O(n^{-1/2})$）**：无偏 U-统计量估计 `mmd2_unbiased` 以与 $d_x$ 无关的参数速率 $O(n^{-1/2})$ 收敛。

<!--en:1005b8a9-->
- **经验 $W_1$（$d_x > 2$ 时为 $O(n^{-1/d_x})$）**：真实经验最优传输受维度灾难制约（Weed 与 Bach，2019）；WGAN 在实践中有效，是因为其光滑神经架构充当了参数化见证函数。

<!--en:2e0aa962-->
- **变分 $f$-GAN 方差爆炸**：在前向 KL 对偶中，$e^{T^\star(x')-1} = p(x')/q(x')$ 的方差为 $\chi^2(p \,\|\, q)$，即使 $D_{\textrm{KL}}(p \,\|\, q) < \infty$ 也可能发散。

<!--en:2bdc7d7b-->
::: {.slide title="总体散度斜率随分离距离的变化" layout="tight"}

<!--en:05498b2f-->
[远离数据时的梯度]{.kicker}

<!--en:a9f4b9f0-->
比较一维单位方差高斯 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$ 随分离距离 $\mu > 0$ 的变化，可见各总体散度在分布分离时的响应：

<!--en:79ac491b-->
- **Wasserstein-1（$W_1(p, q) = \mu$）**：在任意分离距离 $\mu$ 下均维持恒定单位导数 $\frac{d}{d\mu}W_1 = 1$。

<!--en:aba3f514-->
- **高斯核 $\mathrm{MMD}^2$（带宽 $s = 4$）**：
  $$\mathrm{MMD}^2(\mu) = \frac{2s}{\sqrt{s^2 + 2}}\!\left(1 - \exp\!\left(-\frac{\mu^2}{2(s^2 + 2)}\right)\right)$$
  其斜率在 $\mu = \sqrt{s^2 + 2} \approx 4.2$ 处达峰，随后在高斯尾部衰减。

<!--en:d4bd543e-->
- **Jensen–Shannon $\mathrm{JS}(p, q)$**：斜率从 $\mu = 1$ 时的 $0.20$ 骤降至 $\mu = 7$ 时的 $0.0013$，在 $\mu = 20$ 时仅剩 $1.5 \times 10^{-22}$。

<!--en:3833196c-->
::: {.slide title="不相交支集上最优评判器的几何形态"}

<!--en:d618fbea-->
[光滑评判器为何能提供梯度]{.kicker}

<!--en:5dc8586a-->
- **左（无约束 JS 评判器 $\log(p/q)$）**：在 $\operatorname{supp}(p)$ 上为 $+\infty$，在 $\operatorname{supp}(q)$ 上为 $-\infty$，两处点云上空间斜率均为零。

<!--en:cc11939a-->
- **中（$W_1$ Kantorovich 势）**：连接 $q$ 与 $p$ 的单位斜率线性斜坡，跨越空白间隔提供恒定恢复梯度。

<!--en:46e988a7-->
- **右（MMD 见证函数 $w(x) = \mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$）**：核峰的光滑之差，在带宽 $s$ 量级的距离内尾部持续朝向 $p$ 倾斜。

<!--en:424bddb9-->
::: {.slide title="实现 MMD 与 WGAN-GP 梯度惩罚" layout="tight"}

<!--en:8f069e89-->
[代码原语]{.kicker}

<!--en:a64ac00c-->
`mmd2_loss` 对多个带宽的 RBF 核求和；`mmd2_median` 将单一带宽设为汇总小批量的成对距离中位数：

<!--en:2fc319ff-->
::: {.slide title="实现 MMD 与 WGAN-GP 梯度惩罚（续）" layout="tight"}

<!--en:8f069e89-2-->
[代码原语]{.kicker}

<!--en:11f31c51-->
`gradient_penalty` 在随机插值点 $\tilde{x} = uX + (1 - u)X'$ 上计算双侧 WGAN-GP 惩罚 $(|D'(x)| - 1)^2$ 或单侧 Lipschitz 惩罚 $\max(0, |D'(x)| - 1)^2$：

<!--en:7fa13243-->
::: {.slide title="分离起点下训练的神经评判器" layout="code"}

<!--en:eac50973-->
[理论与神经网络实践]{.kicker}

<!--en:2ba39704-->
从 $\theta_0 = 6.0$ 出发，以一维位置生成器 $q_\theta = \mathcal{N}(\theta, 1)$（$x' = \theta + z$）用朴素 SGD 更新 $\theta$（使步长直接反映梯度幅值）拟合 $p = \mathcal{N}(0, 1)$，双层 ReLU MLP 评判器每步生成器更新前更新 $5$ 次：

<!--en:c705792e-->
**为何有限神经评判器在 logistic 与合页损失下仍能驱动移动**：尽管*无约束*最优合页评判器 $\operatorname{sign}(\lambda)$ 在两片点云上平坦无斜率，有限 ReLU MLP 却以 $1.1\text{--}1.7$ 的斜率线性插值跨越间隔。只要训练中的评判器在 $x'$ 处具有非零斜率**且**生成器损失不饱和，远处的生成器就会移动（`logistic, NS` 在第 $400$ 步前抵达；`logistic, sat.` 停滞在 $5.76$）。

<!--en:d37035a3-->
::: {.slide title="双侧 WGAN-GP 为何在平衡点处过冲"}

<!--en:326ec756-->
[单位斜率势垒陷阱]{.kicker}

<!--en:09522ae7-->
两组 $W_1$ 都在约第 $500$ 步将生成器拉至 $|\theta| < 0.5$，但每次双侧 `W1 + GP` 随后都大幅过冲（$|\theta| > 1.1$，最高达 $> 7$），而每次单侧 `W1 + 1-sided GP` 都稳落在原点 $0.06$ 以内：

<!--en:0cef4424-->
- **零斜率势垒**：一旦 $\theta$ 跨过 $0$，评判器必须将斜率 $D'$ 由负转正。由于双侧惩罚 $\gamma(|D'| - 1)^2$ 在 $D' = 0$ 处施加 $\gamma$ 惩罚，评判器要么被困在旧斜率符号上（把 $\theta$ 向外推），要么令所有隐藏 ReLU 单元失活（`active = 0`）。

<!--en:663fe114-->
- **单侧补救**：惩罚 $\gamma\max(0, |D'| - 1)^2$ 在 $|D'| \le 1$ 时零代价，允许评判器斜率在 $q$ 抵达 $p$ 时自由穿过零点。

<!--en:2974f004-->
::: {.slide title="在二维高斯混合上对比五种目标函数" layout="tight"}

<!--en:0dddbda8-->
[重叠支集基准]{.kicker}

<!--en:f2c956ec-->
当初始生成器已与数据重叠（三成分二维高斯混合上 $\mathrm{JS}(p, q_0) = 0.529$ 奈特），在三个随机种子上对五种目标各运行 $6{,}000$ 步交替更新：

<!--en:b58391a0-->
- **五种非饱和目标全部收敛**：每组都将 $\mathrm{JS}(p, q_t)$ 从 $0.529$ 奈特降至千分之几奈特或更低。

<!--en:77666b70-->
- **直接多带宽 MMD（$s \in \{0.5, 1, 2\}$）**：无需评判器网络，取得最紧最终拟合（$0.0001$ 奈特）。

<!--en:0ae626cc-->
- **平滑连接对比合页阶跃连接**：logistic、最小二乘与平方合页全部达到 $\le 0.0024$ 奈特，而不连续的合页连接（$\operatorname{sign}\lambda$）停在略高的平台（$0.003\text{--}0.007$ 奈特）。

<!--en:d14c936c-->
::: {.slide title="在二维高斯混合上对比五种目标函数（续）"}

<!--en:0dddbda8-2-->
[重叠支集基准]{.kicker}

<!--en:a5830157-->
各目标与各随机种子在最后 2,000 步的 JS 中位数，以及 JS 首次降至 $0.1$ 与 $0.01$ 以下的步数：

<!--en:4e166d4c-->
::: {.slide title="概念自测：散度、连接函数与评判器"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:8c29a79f-->
自测对对抗目标函数与积分概率度量的理解：

<!--en:491bcea7-->
1. **0–1 损失与前向 KL**：$0\text{--}1$ 分类损失的条件贝叶斯风险为 $L(\eta) = \min(\eta, 1 - \eta)$。其贝叶斯风险差 $\Delta_\ell(p, q)$ 是多少？为何没有任何对称非负分类损失能度量前向 KL 散度 $D_{\textrm{KL}}(p \,\|\, q)$？

<!--en:92b810a9-->
2. **MMD 最大梯度距离**：对带宽为 $s = 4$ 的高斯 RBF 核下的一维单位高斯 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$，梯度 $\frac{d}{d\mu}\mathrm{MMD}^2(p, q)$ 在哪个分离距离 $\mu$ 处最大？

<!--en:557b98b6-->
**答案**：

<!--en:88c853ef-->
1. $L(\frac{1}{2}) - \mathbb{E}_m[\min(\eta, 1 - \eta)]$ $= \frac{1}{2}\int |p - q|\,\frac{dx}{2}$ $= \mathbf{\frac{1}{2}\mathrm{TV}(p, q)}$（合页风险差的一半）。任何非负损失满足 $L(\eta) \ge 0$，因此其风险差有上界 $\Delta_\ell(p, q) \le L(\frac{1}{2}) < \infty$，而 $D_{\textrm{KL}}(p \,\|\, q)$ 无界且非对称。

<!--en:4ea948b9-->
2. 对 $1 - \exp(-\mu^2 / (2(s^2 + 2)))$ 关于 $\mu$ 求导得 $\propto \mu\exp(-\mu^2 / (2(s^2 + 2)))$，在 $\mu = \sqrt{s^2 + 2} = \sqrt{18} \approx \mathbf{4.24}$ 处取得峰值。

<!--en:1dd86c36-->
::: {.slide title="概念自测：散度、连接函数与评判器（续）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:8c09a833-->
3. **合页评判器为何仍能推动分离的生成器**：在理论最优点 $D^\star(x) = \operatorname{sign}(\lambda(x))$ 处，合页评判器除决策边界外处处导数为 $0$。为何训练出的合页评判器仍能驱动 $\theta_0 = 6 \to 0$？

<!--en:23db34b8-->
**答案**：

<!--en:0484d819-->
3. 经有限步训练的有限分段线性 ReLU 网络不会从 $+1$ 跳变至 $-1$；它以 $\approx 1.1\text{--}1.7$ 的斜率线性插值跨越两片点云之间的间隔，而线性生成器损失 $-D(x')$ 将该斜率直接传递给 $\theta$。

<!--en:015ad4df-->
::: {.slide title="小结：对抗目标函数与散度"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:4872bde4-->
| 目标函数族 | 评判器损失 / 约束 | 总体差异 | 最优评判器 $D^\star$ | 分离支集上的表现 |

<!--en:67097a0a-->
| **Logistic（非饱和）** | $\operatorname{softplus}(-D(x)) + \operatorname{softplus}(D(x'))$ | $\mathrm{JS}(p, q)$（$G$ 沿 $2\,D_{\textrm{KL}}(m \,\|\, p)$ 下降） | $\lambda(x) = \log \frac{p(x)}{q(x)}$ | 总体 $\mathrm{JS}$ 饱和；神经评判器 + $w_{\textrm{ns}}$ 可推动 $G$ |

<!--en:b0b5722e-->
| **最小二乘（LSGAN）** | $\frac{1}{2}(D(x) - 1)^2 + \frac{1}{2}D(x')^2$ | $\frac{1}{8}\int \frac{(p - q)^2}{p + q}$（$\frac{1}{4}\chi^2(p \,\|\, m)$） | $\sigma(\lambda(x)) = \frac{p(x)}{p(x) + q(x)}$ | 有界连接 $\sigma(\lambda) \in (0, 1)$ 在远尾部趋平 |

<!--en:879ac9d3-->
| **合页 / 平方合页** | $\max(0, 1 - D(x)) + \max(0, 1 + D(x'))$ | $\mathrm{TV}(p, q)$（平方合页为 $\chi^2(p \,\|\, m)$） | $\operatorname{sign}(\lambda(x))$（或 $\tanh \frac{\lambda}{2}$） | 配合 $\kappa$-Lipschitz 评判器时在 $2/\kappa$ 内保持线性斜率 |

<!--en:8a648569-->
::: {.slide title="小结：对抗目标函数与散度（续）"}

<!--en:c5a222f8-2-->
[核心要点]{.kicker}

<!--en:4872bde4-2-->
| 目标函数族 | 评判器损失 / 约束 | 总体差异 | 最优评判器 $D^\star$ | 分离支集上的表现 |

<!--en:5adb6d1a-->
| **$f$-GAN 对偶界** | $-\mathbb{E}_p[T(x)] + \mathbb{E}_q[f^*(T(x'))]$ | 任意 $f$-散度 $D_f(p \,\|\, q)$ | $f'(p(x)/q(x))$ | 可针对前向 KL（$1 + \lambda$），但估计量方差高 |

<!--en:f13db22c-->
| **核 MMD** | 闭式 U-统计量（无评判器网络） | RKHS 球上的 $\mathrm{MMD}^2(p, q)$ | 见证函数 $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ | 任意维度均为 $O(n^{-1/2})$；在带宽 $s$ 内斜率强劲 |

<!--en:a339ef3e-->
| **Wasserstein-1（$W_1$）** | $\mathbb{E}_q[T(x')] - \mathbb{E}_p[T(x)]$ + Lipschitz 正则 | $W_1(p, q)$（推土机距离） | Kantorovich 势（$\|\nabla T^\star\| = 1$） | 任意距离均为单位斜率；双侧 GP 在 $q = p$ 处过冲 |
