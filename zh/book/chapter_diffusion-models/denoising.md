<!--en:a8bb76ca-->
# 去噪与分数

<!--en:75d7c82e-->
用平方误差训练的网络学习给定输入下目标的条件期望（:numref:`sec_gan_beyond`）。当我们向干净数据点 $\mathbf{x}_0 \sim p$ 施加各向同性高斯噪声 $\sigma \boldsymbol\epsilon$ 得到 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$ 时，最优最小二乘去噪器便是后验均值 $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$。由 *Tweedie 公式* :cite:`Robbins.1956,Miyasawa.1961,Efron.2011`，这一后验均值直接由加噪数据对数密度的梯度 $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$（称为*分数*函数）决定。此外，:citet:`Vincent.2011` 证明，将网络回归到高斯扰动核的分数上即可拟合 $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$，而无需访问底层数据密度 $p$。

<!--en:15fee751-->
学习分数而非密度本身，避开了基于能量的模型中难以计算的归一化常数，同时仍能提供通过基于梯度的 MCMC（如 Langevin 动力学）生成样本所需的向量场。本节首先引入一个在每个噪声水平下密度、分数与后验均值均具有精确解的二维高斯混合分布。我们利用该基准验证 Tweedie 公式，剖析为何在任意单一噪声水平 $\sigma$ 下训练的分数模型无法同时解析局部模式结构与全局模式权重，最后将单水平去噪应用于 Fashion-MNIST 图像。

<!--en:5a419206-->
## 贯穿示例

<!--en:d04fb858-->
我们需要一个在每个噪声水平下本章所有量都存在精确解的分布，从而可以将学到的每个向量场与采样器同真值核对。平面上的高斯混合分布正合此意。该混合分布包含三个分量，均值分别为 $(-2.5, -1.5)$、$(2.5, -1.5)$ 与 $(0, 2.5)$，混合权重 $\pi_k = 0.5, 0.3, 0.2$，各坐标共享标准差 $s = 0.5$。各模式间距远大于其宽度，因此密度在模式之间形成深谷，而不等权重也为采样器设置了容易出错的考验。

<!--en:372928da-->
密度 $p$ 的*分数*是其对数的梯度 $\nabla \log p(\mathbf{x})$，即指向密度增长最快方向的向量场。对于混合分布 $p(\mathbf{x}) = \sum_k \pi_k\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I})$，其形式为

<!--en:f139bcdd-->
每个分量都将点拉向自身的均值，这些拉力按*后验权重*（归属度，responsibility）$r_k(\mathbf{x})$——即 $\mathbf{x}$ 来自第 $k$ 个分量的后验概率——加权平均（:numref:`fig_diffusion-score-field`）。权重 $\pi_k$ 仅通过后验权重进入公式。在某个模式附近，无论权重取何值，其中一个后验权重都接近于 1，因此权重仅在几乎没有样本落入的谷底改变分数。这一观察看似无害，却将决定分数模型究竟能学到什么。

<!--en:5cf19119-->
![分数是对数密度的梯度。左：一维双峰密度（上）及其分数（下），分数在两个峰值及两峰之间的谷底均为零。右：贯穿示例，以阴影等高线表示密度，以指向各模式的箭头表示分数场（箭头长度已截断）。](../img/mdl-diffusion-score-field.svg)

<!--en:2642f573-->
加噪后高斯混合分布仍是高斯混合分布。向样本施加标准差为 $\sigma$ 的高斯噪声会使每个分量的方差增加 $\sigma^2$，因此 $s^2$ 变为 $s^2 + \sigma^2$，密度、分数与后验均值在每个噪声水平下都具有闭式表达。下面的类可同时计算这三者；其参数 `alpha` 是干净点的缩放因子，在下一节之前始终保持为 1。

<!--en:deb00be0-->
全章中，该混合分布上的采样器均以同一套标尺评判：样本在真实密度下的平均负对数似然，以及 `summary` 输出的三个指标。*模式权重*按最近均值统计落入各模式的样本比例。*离群点*（strays）是距所有均值均超过 $3s = 1.5$ 的样本比例。*散布度*（spread）是其余样本到其最近均值的平均平方距离；由于排除了离群点，它绝不会超过 $(3s)^2 = 2.25$，而过宽的采样器主要通过离群比例暴露出来。

<!--en:9a67eaa1-->
为配合这些数值汇总直观比较二维点云，`scatter_panels` 在共享坐标轴上并排绘制一组或多组样本（可选以浅灰色叠加参考数据集 `data`）：

<!--en:b01a27a7-->
完美采样器应当打印出什么结果？在抽样误差范围内，权重为 $0.5$、$0.3$ 与 $0.2$。二维高斯样本到其均值的平方距离服从均值为 $2s^2 = 0.5$ 的指数分布，因此有 $e^{-(3s)^2/(2s^2)} = e^{-4.5} \approx 1\%$ 的点成为离群点，其余点的散布度略低于 $0.5$。我们在 2,000 个抽样点上验证这一点，它们也将作为本节二维实验的训练集。

<!--en:866ab11a-->
抽样结果与预测一致。这些数值正是该混合分布上每个采样器的目标。负对数似然需要稍加留意：每点约 $2.5$ 奈特是该混合分布的熵——任何密度模型在新数据上的平均得分都不可能低于它，而正确采样器的样本在 $p$ 下的得分也应接近此值。对采样器而言，它是应匹配的目标而非待突破的下界：聚集在模式中心的点得分更低，落在谷底的点得分更高。

<!--en:7c167b7d-->
## 最优去噪器

<!--en:97ee1d18-->
开篇的回归问题有两个自然目标：干净点本身，以及指向干净点的向量。联系二者极小值点的恒等式是本节最重要的结论。

<!--en:c64fb05a-->
### 噪声与回归目标

<!--en:8ceacdf9-->
选定噪声水平 $\sigma > 0$，抽取干净点 $\mathbf{x}_0 \sim p$ 与标准高斯噪声 $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，构造加噪点 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$。其密度 $p_\sigma$ 是数据密度经宽度为 $\sigma$ 的高斯核平滑后的结果，即便 $p$ 本身不光滑，它也处处为正且光滑。去噪器 $D$ 通过最小化 $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ 训练。如本节开头所回顾，平方误差被给定输入下目标的条件均值最小化（:numref:`sec_gan_beyond`），因此最优去噪器是*后验均值* $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$：即所有可能生成 $\tilde{\mathbf{x}}$ 的干净点按各自后验可能性加权的平均。

<!--en:27ec3d73-->
同一回归也可以瞄准另一个目标。给定干净点时，加噪点围绕它呈高斯分布，这一条件密度的分数为

<!--en:01bd9008-->
这是一个从加噪点指向干净点的向量。*去噪分数匹配*将向量场 $\mathbf{s}_{\boldsymbol\theta}$ 回归到该向量上 :cite:`Vincent.2011`：

<!--en:d6e52403-->
极小值点同样是条件均值，这次是条件分数的条件均值，而 Vincent 定理指明了它的身份：*加噪数据的分数等于条件分数的后验均值*，

<!--en:55cd4860-->
证明只需两行贝叶斯法则。加噪密度是干净密度经噪声平滑的结果：$p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\, d\mathbf{x}_0$。在积分号下求导，将核的梯度写成核乘以其对数的梯度，再除以 $p_\sigma(\tilde{\mathbf{x}})$：

<!--en:88f14be5-->
分数式正是后验 $p(\mathbf{x}_0 \mid \tilde{\mathbf{x}})$ 的贝叶斯法则，因此右端即条件分数的后验均值，这正是 :eqref:`eq_diffusion-posterior-mean-score`。这两行推导并未用到噪声的高斯性；梯度可以移入积分号内的条件见 :numref:`sec_mdl-denoising-score-matching`。

<!--en:f74c7fc4-->
因此，在逐样本对目标上做回归即可拟合从未显式写出的 $p_\sigma$ 的分数。这正是全章能够通过回归训练生成器的根本原因：我们无法计算数据的分数，但能够计算我们自己所加噪声的分数。

<!--en:bc53a216-->
### Tweedie 公式

<!--en:40d693bf-->
分别回归干净点与回归 $-\boldsymbol\epsilon/\sigma$ 的两个目标通过映射 $\mathbf{x}_0 \mapsto (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$ 相连；一旦给定 $\tilde{\mathbf{x}}$，该映射是仿射的，因此两个极小值点（两个条件均值）也满足同一映射。解出后验均值即得 *Tweedie 公式* :cite:`Efron.2011`，

<!--en:701440a2-->
最优去噪器沿加噪密度的分数方向迈出步长为 $\sigma^2$ 的一步（:numref:`fig_mdl-dyn-tweedie`）。因此，去噪器、分数与噪声预测器是同一个后验均值的三种写法：

<!--en:8f3284ac-->
训练网络输出三者之一，即可直接得到另外两者。

<!--en:5bfb0b69-->
最简单的情形展示了这一步的作用。设数据服从高斯分布 $\mathcal{N}(\boldsymbol\mu, v\mathbf{I})$。则 $p_\sigma = \mathcal{N}(\boldsymbol\mu, (v + \sigma^2)\mathbf{I})$ 的分数为 $-(\tilde{\mathbf{x}} - \boldsymbol\mu)/(v + \sigma^2)$，Tweedie 公式给出

<!--en:b9a9329e-->
去噪器将加噪点相对均值的偏移按因子 $v/(v + \sigma^2)$ 收缩，每坐标的后验方差为 $v\sigma^2/(v + \sigma^2)$。取 $v = s^2 = 0.25$ 与 $\sigma = 0.3$ 时，该因子为 $0.74$，每坐标平方误差从 $\sigma^2 = 0.09$ 降至 $0.066$。在远离谷底处，贯穿示例的后验均值正是这种朝最近均值的收缩，因此对二维点的两个坐标而言，去噪应将平方误差从 $0.18$ 降至约 $0.13$。

<!--en:c2060065-->
### 训练好的分数网络

<!--en:9935cb26-->
学到的分数能否达到这一最优去噪器？为验证这一点我们需要一个网络，本章所有二维实验均使用同一个小型 MLP。除坐标点外，它还读取噪声水平（从下一节起为沿数据到噪声路径的时间 $t \in [0, 1]$）的正弦与余弦特征。本节中噪声水平固定，这些特征不起作用。从下一节起，单个网络服务于所有水平并需区分相近水平，因此频率覆盖每单位 $t$ 从 1 到 64 弧度，最快特征在 $[0, 1]$ 上约完成十个周期。:numref:`sec_positional-information` 中为数千级整数词元位置设计的位置编码在该区间上几乎是常数或线性的。:numref:`sec_diffusion-few-step` 的少步生成器会再次降低频率，原因将在该节说明。

<!--en:9ffdeccd-->
全章共用同一个训练循环：每步在新的小批量与新的噪声上执行 Adam。它还维护权重的指数滑动平均（EMA），这从 :numref:`sec_diffusion-images` 起发挥重要作用；其余选项见其文档字符串。

<!--en:cc58a369-->
对于混合分布，一个含两层 128 单元隐藏层的网络最小化 :eqref:`eq_diffusion-dsm` 共 2,000 步，每步从 2,000 个训练点中抽取 256 个并施加新噪声，随后我们将训练好的分数封装为仅以坐标点为输入的函数。

<!--en:e4b2a173-->
在 $\sigma = 0.3$ 下，我们对 20,000 个新点加噪，并比较干净点的三种估计：加噪点本身、精确后验均值，以及使用训练好的分数执行的 Tweedie 步。

<!--en:42e51d7d-->
精确后验均值将平方误差从 $0.18$ 降至约 $0.13$，与高斯情形的预测相符；使用训练好的分数执行的 Tweedie 步与它的差距在约 1% 以内。在 2,000 个点上训练 2,000 步后，网络已成为近乎最优的去噪器，因而也是一个可用的分数模型。

<!--en:65c52458-->
不过作为分数模型，它的精度比听起来要略差一些。分数乘以 $\sigma^2 = 0.09$ 才进入去噪器，在期望意义下，Tweedie 步相对后验均值的超额误差恰好等于分数均方误差的 $\sigma^4$ 倍（交叉项因给定 $\tilde{\mathbf{x}}$ 下后验均值的误差期望为零而消去）。因此约 $0.001$ 的差距对应着约 $0.06$ 的分数误差 $\tfrac12\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$。去噪器看似近乎完美时，其分数可能已有明显偏差，而采样器沿着走的正是分数。

<!--en:24331c68-->
### 分数与归一化常数

<!--en:931ccc28-->
为何学习分数而非密度？输出标量 $E_{\boldsymbol\theta}$（称为*能量*）的网络通过*基于能量的模型*定义密度：

<!--en:91603da5-->
归一化常数赋予学习以意义：由于总概率质量固定，抬高训练点上的密度就会压低别处的密度。遗憾的是，$Z_{\boldsymbol\theta}$ 是遍及整个输入空间的积分且随每次更新而变，对数似然的梯度包含 $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$，这一期望必须通过从模型采样（实践中通常用马尔可夫链）来估计。而分数完全看不见 $Z_{\boldsymbol\theta}$，因为 $Z_{\boldsymbol\theta}$ 不依赖 $\mathbf{x}$：$\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta} = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}$。

<!--en:ea31d3ae-->
向量场 $\mathbf{s}$ 与数据之间的差距由 *Fisher 散度*衡量，即两个场在数据分布处的均方距离：

<!--en:5f365f80-->
其中包含未知的数据分数，而 *Hyvärinen 恒等式* :cite:`Hyvarinen.2005` 通过分部积分将其消去：相差一个常数，$D_{\mathrm{F}}$ 等于 $\mathbb{E}_{p}[\tfrac12\|\mathbf{s}\|^2 + \nabla \cdot \mathbf{s}]$，这是无需归一化常数也无需马尔可夫链的数据期望（:numref:`sec_mdl-score-matching`）。但其第二项 $\nabla \cdot \mathbf{s}$（$\mathbf{s}$ 的雅可比矩阵之迹）对每个输入维度都需要一次反向传播，对图像而言代价过高。去噪进一步消除了这一开销：由 Vincent 定理，:eqref:`eq_diffusion-dsm` 相差一个常数即等于到 $p_\sigma$ 的 Fisher 散度。

<!--en:1dbdba49-->
## 单一噪声水平的局限

<!--en:9f81cb71-->
在单一噪声水平上训练的去噪器给出的是单一平滑分布 $p_\sigma$ 的分数。要从 $p$ 采样我们需要 $p$ 的分数，因此首要问题是如何选择 $\sigma$。

<!--en:4c99c160-->
### 选择噪声水平

<!--en:883be293-->
小噪声水平存在两个问题。第一个是统计层面的。对于贯穿示例这类具有光滑密度的数据，目标 $-\boldsymbol\epsilon/\sigma$ 按 $1/\sigma$ 增长，而它平均后的分数保持有界，因此在小 $\sigma$ 处目标几乎全是噪声，网络难以拟合。即便是精确分数，也会在损失中留下目标围绕其条件均值的方差，在 $d$ 维空间中，这一误差下界随 $\sigma$ 缩小按 $d/\sigma^2$ 增长（:numref:`sec_mdl-denoising-score-matching`）。因此，去噪损失在远高于零处趋于平稳并不意味着网络糟糕。

<!--en:2db2f752-->
第二个问题对图像尤为关键，因为图像通常被认为位于像素空间内的低维流形附近 :cite:`Bengio.Courville.Vincent.2013`。考察数据落在平面一条直线上的极端情形。噪声将直线加厚成一条带，横跨该带时 $p_\sigma$ 是方差为 $\sigma^2$ 的高斯分布，因此距直线 $\tilde{x}_2$ 处的横向分数为 $-\tilde{x}_2/\sigma^2$（练习 :exref:`ex_denoising-data-on-a-line`）。其斜率 $-1/\sigma^2$ 随 $\sigma \to 0$ 无界增长。在横向方向上，目标 $-\epsilon_2/\sigma$ 恰好等于该分数，问题不在于噪声：网络必须表示一个横跨数据集形成峭壁的向量场，而沿数据集方向的目标却几乎全是噪声。

<!--en:1b0d2c5e-->
大噪声水平则面临相反的问题。回归本身良态，但答案是 $p_\sigma$ 的分数而非 $p$ 的分数。对 $d$ 维单个高斯分量 $\mathcal{N}(\boldsymbol\mu, s^2\mathbf{I})$，两个分数分别为 $-(\mathbf{x} - \boldsymbol\mu)/(s^2 + \sigma^2)$ 与 $-(\mathbf{x} - \boldsymbol\mu)/s^2$，将二者之差的平方范数在 $p$ 上取平均得到偏差

<!--en:fddbf6a0-->
偏差起初按 $\sigma^4$ 增长。当 $s = 0.5$、$d = 2$ 时，它在 $\sigma = 0.05$ 处为 $0.0004$，在 $\sigma = 0.3$ 处为 $0.28$，在 $\sigma = 1$ 处为 $2.6$，分离良好的混合分布也几乎相同。除以干净分数的量级 $\tfrac12 \mathbb{E}_p\|\nabla \log p\|^2 = d/(2s^2)$ 后，它变为 $(\sigma^2/(s^2 + \sigma^2))^2$，仅依赖 $\sigma/s$。按均方根衡量，只要 $\sigma < s/3 \approx 0.17$，平滑分数就保持在干净分数的 $10\%$ 以内，因此我们预期偏差会在这附近开始显现。

<!--en:17233bb2-->
在两个问题之间应当存在一个最佳水平。我们在 $0.05$ 到 $1$ 的七个噪声水平上各用两个随机种子训练网络，并在 20,000 个测试点上估计各自相对干净分数的 Fisher 散度 :eqref:`eq_diffusion-esm`，与精确平滑分数的偏差并列对比。

<!--en:1bb1199e-->
学得的误差描出一条 U 形曲线。右侧紧贴偏差曲线，从 $\sigma = 0.5$ 起差距在约 $0.1$ 以内：网络很好地拟合了平滑目标，只是目标本身偏离了真值。左侧尽管偏差趋零，误差却再度攀升，因为目标几乎全是噪声，且更换第二个随机种子会使部分误差变动一半以上。最佳水平位于 $\sigma = 0.1$ 与 $0.2$ 之间——约为分量宽度的五分之一到五分之二，接近偏差准则给出的 $s/3$，误差约 $0.15$ 至 $0.25$。这就是单水平的经验法则：以数据尺度为单位衡量 $\sigma$，在网络仍能拟合的前提下尽量取小。

<!--en:787bf668-->
### 对模式权重的失明

<!--en:da5fd3bc-->
Fisher 散度误差 $0.2$ 听起来不大，但要看与什么相比。将贯穿示例与其等权重版本对比：采用错误权重的模型每点损失 $0.07$ 奈特似然，即二者的 Kullback–Leibler 散度。然而，其分数仅通过 :eqref:`eq_diffusion-mixture-score` 中的后验权重与真实分数不同，而后验权重仅在 $p$ 几乎为零的谷底才有差异，因此按 $p$ 加权平均的 Fisher 散度几乎察觉不到这一区别。

<!--en:2e897aa0-->
我们在 $721 \times 721$ 网格上通过数值积分而非抽样计算两种散度，因为 Fisher 被积函数集中在几乎没有蒙特卡洛样本落入的谷底；随后对经相同噪声平滑后的两个混合分布重复这一比较。

<!--en:2c45aac2-->
在干净混合分布之间，Fisher 散度约为 $10^{-5}$，比所有训练网络（均不低于 $0.1$）的误差低四个数量级，而 KL 散度为 $0.07$ 奈特。因此，在干净数据附近训练的分数模型无法学会模式权重：权重错误的向量场与权重正确的向量场拟合得一样好（:numref:`sec_mdl-fisher-divergence`；:numref:`sec_mdl-scores` 中的练习 :exref:`ex_mdl-divergences-distances-score-blindness`）。分数在数据附近可以极其精确，却对各模式出现的频率一无所知。

<!--en:70fc4225-->
噪声让权重变得可见。随着 $\sigma$ 增大，各分量向谷底扩散（:numref:`fig_diffusion-noise-ladder`），后验权重在 $p_\sigma$ 有概率质量的区域产生差异，Fisher 散度在 $\sigma = 0.5$ 处升至约 $10^{-3}$，在 $\sigma = 1$ 处升至约 $10^{-2}$，而 KL 散度几乎不变。即便在 $\sigma = 1$ 处，这一 Fisher 散度仍比扫频实验中任何网络误差低十倍以上，因此单靠噪声并不能让权重变得容易学习；它首先改变的是马尔可夫链得以跨越谷底。

<!--en:2e457a0d-->
![经标准差 $\sigma$ 递增的高斯噪声平滑后的贯穿示例；叉号标出各分量均值。随着 $\sigma$ 增大，模式之间的谷底逐渐填平，直至 $\sigma = 2$ 时合并为单个宽峰。](../img/mdl-diffusion-noise-ladder.svg)

<!--en:55a61c67-->
### 利用分数采样

<!--en:e7291aa6-->
仅凭分数就足以采样，最简单的方法已有一百多年历史。Paul Langevin 于 1908 年写下了此类方程，用于描述流体中既受外力推动又被周围分子随机撞击的粒子。在离散形式下，*Langevin 动力学*从任意点出发并反复迭代

<!--en:f0f7975e-->
其中 $h$ 为小步长。漂移项推动样本沿对数密度爬坡，噪声项防止它坍缩到峰值上。在连续时间极限下，只要 $\mathbf{s} = \nabla \log p$，$p$ 就是平稳分布（:numref:`sec_mdl-langevin-sampling`），运行足够长的链会遗忘起点。离散更新略有偏差：对方差为 $v$ 的高斯分布，其平稳方差为 $v/(1 - h/(4v))$，在 $h = 0.05$ 下对本节分量多出 5%。更新式本身并不涉及密度，因此任何向量场都能驱动它，包括并不构成任何函数梯度的训练网络。

<!--en:e6993ce0-->
我们从 $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ 启动 2,000 条链（使每个模式起初各分得约三分之一），以 $h = 0.05$ 在五个向量场上各运行 2,000 步：$p$ 的精确分数；$\sigma = 1$ 与 $\sigma = 0.3$ 处 $p_\sigma$ 的精确分数（打印为 `p_1` 与 `p_0.3`）；以及扫频实验中在 $\sigma = 0.3$ 下训练的两个网络（当作 $p$ 的分数使用）。$0.3$ 处的精确场正是网络模仿的目标，由此可以分辨哪些行为源于噪声水平本身、哪些源于网络自身。

<!--en:3b3a0aa3-->
使用 $p$ 的精确分数时，链最终会得到 $0.5$、$0.3$ 与 $0.2$ 的权重吗？如果 2,000 步足够让链遗忘起点，理应如此。$\sigma = 1$ 处的链应采样 $p_\sigma$，其每坐标分量方差为 $s^2 + \sigma^2 = 1.25$，是 $p$ 的五倍。将完美采样器计算中的 $2s^2$ 换为 $2 \cdot 1.25$，预测出 $e^{-2.25/2.5} \approx 41\%$ 的离群点与接近 $1$ 的散布度（仅为真实数据的约两倍）。

<!--en:c8a5226a-->
$p$ 的精确分数将每条链都带入某个模式并保持正确的局部散布，但模式权重停留在初始比例（各为 $\approx 1/3$）。由于模式间的谷底在 $-\log p$ 中高出峰值 10 至 12 奈特，在 $h = 0.05$ 下期望 Kramers 逃逸时间高达 $10^6$ 步量级（练习 :exref:`ex_denoising-escaping-mode`）；2,000 步无法跨模式混合。相反，在 $\sigma = 1$ 处噪声填平了谷底，使链得以混合并恢复真实权重（$0.5, 0.3, 0.2$），但采样的是宽分布 $p_1$（分量方差 $s^2 + \sigma^2 = 1.25$，导致 $\approx 41\%$ 离群点与接近 $1$ 的散布度）。

<!--en:da97d00d-->
在 $\sigma = 0.3$ 下训练的网络近似 $p_{0.3}$ 的分数（分量方差 $0.34$，$\approx 4\%$ 离群点，散布度 $\approx 0.6$）。尽管 $p_{0.3}$ 的精确分数在 2,000 步内几乎无法跨越 7 至 9 奈特的势垒（最重模式偏移至多 $0.03$），学得的网络却在模式间搬运了更多质量，因为它们在数据稀疏谷底的近似误差制造了人为的漂移通道。

<!--en:f7f7c739-->
因此，单一噪声水平面临根本权衡：小 $\sigma$ 保留锐利模式，却将链困在局部并使 Fisher 散度对模式权重失明；大 $\sigma$ 能快速跨模式混合，却只能采样高度平滑的密度。:numref:`sec_diffusion-gaussian-paths` 将通过从粗到细跨越所有噪声水平退火来破解这一困境。

<!--en:8b205eab-->
## 图像去噪

<!--en:204e861a-->
走出二维平面后，这些结论还成立吗？去噪损失中没有任何部分依赖数据维度，因此可以直接应用于图像。失去的是精确标尺：图像的后验均值无法解析计算，因此我们将网络与可计算的最优线性去噪器作比较。我们使用像素值缩放到 $[-1, 1]$ 的 Fashion-MNIST（:numref:`sec_fashion_mnist`），配合两个小型辅助函数加载与展示，并施加标准差 $\sigma = 0.5$ 的噪声。网络由四层 32 通道 $3 \times 3$ 卷积与 SiLU 激活组成，沿用分数网络的同一训练循环，以 128 张图像的小批量与每步新采噪声训练 600 步。我们用两个随机种子各训练一次，让所得结果有平行复现作对照。网络预测噪声 $\boldsymbol\epsilon$，因此由 :eqref:`eq_diffusion-three-predictions`，其输出除以 $-\sigma$ 便是 $784$ 维加噪图像的分数（全程无需写出密度），而 $\tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ 即去噪图像。

<!--en:e276f188-->
准备好辅助函数后，我们加载 $[-1, 1]$ 的 Fashion-MNIST 图像，定义 $\sigma = 0.5$ 下的噪声预测目标 `noise_loss`，并用 `d2l.train_regression` 以两个随机种子训练四层卷积去噪器 600 步：

<!--en:54cf8736-->
作为每像素预测噪声平方误差的损失，在两个随机种子下均平稳在 $0.12$ 附近，远高于零。乘以 $\sigma^2 = 0.25$ 即为去噪图像的每像素平方误差，约 $0.03$；下方在未见测试图像上的评估印证了这一点。

<!--en:5d429226-->
接下来构造参照基准——最优*线性*去噪器。若图像服从均值 $\boldsymbol\mu$、协方差 $\boldsymbol\Sigma$ 的高斯分布，Tweedie 公式会给出上述高斯收缩，沿 $\boldsymbol\Sigma$ 的每个特征向量各自按因子 $\lambda/(\lambda + \sigma^2)$ 收缩：

<!--en:c8bc8e0b-->
这一 *Wiener 滤波器*保留图像变化大于噪声的方向并抑制其余方向；对任意具有该均值与协方差的分布，它都是最优仿射去噪器（练习 :exref:`ex_denoising-linear-denoiser`）。我们从 60,000 张训练图像估计 $\boldsymbol\mu$ 与 $\boldsymbol\Sigma$，并在 1,000 张测试图像上比较加噪输入、Wiener 滤波器与两个网络的每像素平方误差；每个均值旁同时打印跨图像的标准误。图中各行依次展示干净图像、加噪版本、滤波器输出与第一个网络的输出。

<!--en:2296cf05-->
加噪输入的每像素平方误差为 $\sigma^2 = 0.25$，最优线性（Wiener）滤波器达到 $\approx 0.045$，而两个四层卷积网络均达到 $\approx 0.031$（误差降低 $30\%$，相差超过 20 个标准误）。Wiener 滤波器将每张图像向单一全局线性子空间收缩，留下模糊边缘与背景颗粒；卷积网络则将加噪点投影向服饰图像的非线性流形（对照练习 :exref:`ex_denoising-data-on-a-line`）。然而，由于后验均值会对所有与 $\tilde{\mathbf{x}}$ 相容的干净图像取平均，被噪声淹没的高频精细纹理仍会被平滑平均取代。将去噪器转化为保持锐度的生成器，需要跨越多个噪声水平积分（:numref:`sec_diffusion-gaussian-paths` 与 :numref:`sec_diffusion-integration`）。

<!--en:30ac03ff-->
## 小结

<!--en:bc779829-->
对 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 最小化平方去噪误差 $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ 可恢复后验均值 $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$。由 Vincent 定理与 Tweedie 公式，$\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$，因此预测干净点 $\hat{\mathbf{x}}_0$、噪声 $\hat{\boldsymbol\epsilon}$ 与分数 $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma$ 是同一个条件期望的仿射重参数化。学习分数既避开了基于能量的模型中难以计算的归一化常数 $Z_{\boldsymbol\theta}$，也避开了显式分数匹配中的雅可比迹 $\nabla \cdot \mathbf{s}$。然而，单一噪声水平 $\sigma$ 面临尖锐权衡：小 $\sigma$ 导致高方差目标、低维数据流形附近的陡峭梯度、Fisher 散度对模式权重的失明以及难以混合的 Langevin 链；大 $\sigma$ 虽能快速混合并恢复模式权重，却只能采样被严重平滑的密度 $p_\sigma$。

<!--en:2294243a-->
## 练习

<!--en:1ad13b34-->
1. **无归一化学习**。考虑一维模型 $\tilde{p}(x) = \exp(-E(x))$，其中 $E(x) = (x - \mu)^2 / (2 \tau^2)$，拟合至少取两个不同值的数据 $x_1, \ldots, x_n$。
    1. 在不归一化的情况下关于 $\mu$ 与 $\tau$ 最大化 $\sum_i \log \tilde{p}(x_i)$。当目标趋近其上确界时，$\tilde{p}$ 在远离数据处呈现何种形态？
    1. 用归一化模型 $\tilde{p} / Z$ 重复上述过程。目标中的哪一项阻止了（a）中的失效？极大值点是什么？
    1. 神经网络能量通常以带输出偏置 $c$ 的线性层结尾。证明归一化密度 :eqref:`eq_diffusion-ebm` 不依赖 $c$。仅对 $-\sum_i E_{\boldsymbol{\theta}}(\mathbf{x}_i)$ 执行梯度上升会对 $c$ 产生什么效果？
   :exlabel:`ex_denoising-learning-without-normalization`

<!--en:6e8f9333-->
1. [code] **估计归一化常数**。计算能量归一化常数 $Z = \int e^{-E(\mathbf{x})}\, d\mathbf{x}$ 的直接方法是重要性采样（:numref:`sec_mdl-bayes-importance`）：从提议分布 $q$ 抽取 $\mathbf{x}_1, \ldots, \mathbf{x}_n$ 并对权重 $w_i = e^{-E(\mathbf{x}_i)} / q(\mathbf{x}_i)$ 求平均，其期望等于 $Z$。取 $E(\mathbf{x}) = \|\mathbf{x} - \mathbf{m}\|^2 / 2$，使目标相差归一化常数即为 $\mathcal{N}(\mathbf{m}, \mathbf{I})$，并取提议分布 $q = \mathcal{N}(\mathbf{0}, \mathbf{I})$。
    1. 推导 $w / Z = \exp(\mathbf{m}^\top \mathbf{x} - \|\mathbf{m}\|^2 / 2)$，并利用高斯矩母函数证明 $\mathbb{E}_q[w / Z] = 1$ 与 $\mathbb{E}_q[(w / Z)^2] = \exp(\|\mathbf{m}\|^2)$。由此得出 $n$ 样本估计的相对标准误为 $\sqrt{(e^{\|\mathbf{m}\|^2} - 1) / n}$。当 $\|\mathbf{m}\|^2 = 20$ 时，需要多少样本才能达到 $0.1$ 的相对误差？
    1. 令 $\mathbf{m}$ 为 $d$ 维全 1 向量，使提议分布每坐标仅偏移一个标准差。取 $n = 10^5$，对 $d \in \{2, 4, 8, 16, 32\}$ 估计 $Z$，报告估计值与真值 $Z = (2\pi)^{d/2}$ 之比以及*有效样本量* $(\sum_i w_i)^2 / \sum_i w_i^2$，并将二者与（a）中的预测比较（有效样本量应接近 $n\, e^{-\|\mathbf{m}\|^2}$）。为何当 $d$ 很大时它会超出理论预测？这对将其用作诊断指标意味着什么？
    1. 一张图像有数十万个坐标。你的结果对于估计图像能量模型的归一化常数，以及通过最大似然训练该模型说明了什么？
   :exlabel:`ex_denoising-log-normal-weight`

<!--en:da1e0253-->
1. **直线上的数据**。设数据位于 $\mathbb{R}^2$ 的第一坐标轴上，即 $\mathbf{x}_0 = (u, 0)$，其中 $u \sim q$ 服从 $\mathbb{R}$ 上的光滑正密度 $q$，因此 $p$ 在 $\mathbb{R}^2$ 上不存在密度。
    1. 证明 $p_\sigma(\tilde{\mathbf{x}}) = q_\sigma(\tilde{x}_1)\, \mathcal{N}(\tilde{x}_2;\, 0, \sigma^2)$（其中 $q_\sigma$ 是 $q$ 经 $\mathcal{N}(0, \sigma^2)$ 平滑后的密度），并写出分数 $\nabla \log p_\sigma$。
    1. 证明分数的第二分量在 $p_\sigma$ 下的均方值为 $1 / \sigma^2$，关于 $\tilde{x}_2$ 的斜率为 $-1 / \sigma^2$。当 $\sigma \to 0$ 时二者如何变化？这对于必须在小噪声水平下表示分数的网络意味着什么？
    1. 应用 Tweedie 公式（:eqref:`eq_diffusion-tweedie`）。最优去噪器对 $\tilde{\mathbf{x}}$ 的每个坐标执行了什么操作？它完成的是何种几何运算？
    1. 若数据改为位于 $\mathbb{R}^d$ 的 $k$ 维线性子空间上，计算分数正交于该子空间的分量的均方值。
   :exlabel:`ex_denoising-data-on-a-line`

<!--en:4a6fae78-->
1. **两点数据与损失下界**。设一维分布 $p = \tfrac12 \delta_{-1} + \tfrac12 \delta_{+1}$ 经水平 $\sigma$ 加噪。
    1. 用贝叶斯法则计算后验均值 $\mathbb{E}[x_0 \mid \tilde{x}]$，并验证它等于 $\tilde{x} + \sigma^2 \frac{d}{d\tilde{x}} \log p_\sigma(\tilde{x})$，符合 Tweedie 公式（:eqref:`eq_diffusion-tweedie`）。
    1. 最优去噪器在 $\tilde{x} = 0$ 处返回什么值？为何尽管它不是可能的干净值，却仍是平方误差下的最佳答案？
    1. 将 :eqref:`eq_diffusion-dsm` 的最小值写成 $\frac{1}{2 \sigma^4}\, \mathbb{E}\big[\operatorname{tr} \textrm{Cov}(\mathbf{x}_0 \mid \tilde{\mathbf{x}})\big]$，并证明对任意不集中在单点上的数据分布该值均严格为正。
    1. 对两点数据，将该最小值写成关于 $\tilde{x}$ 的一维积分，并对 $\sigma \in \{0.25, 0.5, 1, 2\}$ 用数值积分求值。将每个结果乘以 $2\sigma^2$ 换算为噪声预测损失的量纲。解释为何这一重标定后的下界在 $\sigma \to 0$ 与 $\sigma \to \infty$ 时均趋于零。
   :exlabel:`ex_denoising-regression-identity`

<!--en:440462d9-->
1. [code] **最优线性去噪器**。
    1. 证明对任意均值为 $\boldsymbol{\mu}$、协方差为 $\boldsymbol{\Sigma}$ 的数据分布，Wiener 滤波器 :eqref:`eq_diffusion-wiener` 在所有仿射映射 $D$ 中最小化 $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$，且其每像素平方误差为 $\frac{1}{d} \sum_i \sigma^2 \lambda_i / (\lambda_i + \sigma^2)$，其中 $\lambda_1, \ldots, \lambda_d$ 为 $\boldsymbol{\Sigma}$ 的特征值。
    1. 在 $\sigma = 0.5$ 下由 `Sigma` 计算该预测值，并与 `x_lin` 打印的误差对比。
    1. 统计 $\sigma \in \{0.25, 0.5, 1\}$ 时 `Sigma` 大于 $\sigma^2$ 的特征值个数，并将若干对应特征向量绘成图像。滤波器在每个噪声水平下保留了哪些成分？
   :exlabel:`ex_denoising-linear-denoiser`

<!--en:10b2f440-->
1. [code] **逃离模式**。● 用 $\mathcal{N}(-2.5, 0.25)$ 与 $\mathcal{N}(2.5, 0.25)$ 的等权混合在一维上模拟贯穿示例下方两模式之间的谷底，势能 $U = -\log p$，势阱位于 $a = \pm 2.5$，势垒位于 $b = 0$。当势垒高度 $\Delta U = U(b) - U(a)$ 远大于 1 时，Kramers 公式 :cite:`Kramers.1940` 给出扩散过程 $dX = -\tfrac12 U'(X)\, dt + dW$（:eqref:`eq_diffusion-langevin` 的连续时间极限）从一个势阱跃迁到另一个势阱的期望时间：

   $$
   \tau \approx \frac{4 \pi}{\sqrt{U''(a)\, |U''(b)|}}\, e^{\Delta U}.
   $$

    1. 计算 $\Delta U$、$U''(a)$ 与 $U''(b)$，并将 $\tau$ 换算为 $h = 0.05$ 下的 Langevin 步数。
    1. 贯穿示例的模式 3 距模式 1（及模式 2）约 $4.7$，比下方两模式间距 $5$ 更近。沿两均值连线计算贯穿示例的 $U = -\log p$，读出势垒高度，并用相同方式估计跃迁时间。在 2,000 步内，2,000 条链中应有多少条从模式 1 跃迁到模式 3？
    1. 对 $\sigma = 0.3$ 与 $\sigma = 1$ 处的 $p_\sigma$ 重复（a）（当 $\Delta U$ 较小时将结果视为量级估计），并用它解释 $\sigma = 1$ 链的权重。在 $\sigma = 0.3$ 下，2,000 条链在 2,000 步内应有多少条跃迁？`p_0.3` 打印的一行是否吻合？在 $\sigma = 0.3$ 下训练的网络搬运了至少两倍的质量，这说明学得的模式间向量场具有什么特点？
   :exlabel:`ex_denoising-escaping-mode`

<!--en:772a15d3-->
[讨论](https://d2l.discourse.group/t/36818)

<!--en:71093565-->
去噪与分数函数<br>**后验均值 · 去噪分数匹配 · Tweedie 公式 · Fisher 散度盲区 · Langevin 动力学**

<!--en:3ef19b18-->
::: {.slide title="为何去噪是通往生成建模的大门"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:1120a81f-->
通过最小二乘去除高斯噪声 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 可使网络学到数据的局部几何结构：

<!--en:e12220ce-->
- **非线性流形投影**：在噪声水平 $\sigma = 0.5$（每像素 $\textrm{MSE} = 0.25$）下，4 层卷积网络将 Fashion-MNIST 测试误差降至 **$0.031$**，比最优 $784 \times 784$ 线性 Wiener 滤波器（$0.045$）低 $30\%$。

<!--en:78c0e6f9-->
- **去噪 $\iff$ 分数估计**：由 Tweedie 公式，最优最小二乘去噪器 $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ 等于 $\tilde{\mathbf{x}} + \sigma^2\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$：它对 $\tilde{\mathbf{x}}$ 的修正正是 $\sigma^2$ 倍分数。

<!--en:351dd1ce-->
- **单水平之问**：既然去噪器隐式学到了分数向量场 $\nabla \log p_\sigma$，能否沿该场从噪声爬坡生成全新图像？

<!--en:e6bc2db5-->
::: {.slide title="分数向量场指向对数密度的上坡方向"}

<!--en:6f665dee-->
[贯穿基准：二维高斯混合]{.kicker}

<!--en:e9f668a6-->
为对照精确真值检验学得的去噪器与采样器，在 $\mathbb{R}^2$ 上构造三峰高斯混合分布，均值 $(-2.5, -1.5)$、$(2.5, -1.5)$、$(0, 2.5)$，权重 $\pi_k = (0.5, 0.3, 0.2)$，宽度 $s = 0.5$：

<!--en:3dd2d4c6-->
- **精确分数场**：分数 $\nabla_{\mathbf{x}} \log p(\mathbf{x})$ 以模式的后验权重 $r_k(\mathbf{x}) = \pi_k \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I}) / p(\mathbf{x})$ 对各模式的恢复拉力加权：
  $$\nabla_{\mathbf{x}} \log p(\mathbf{x}) = \sum_{k=1}^3 r_k(\mathbf{x})\,\frac{\boldsymbol\mu_k - \mathbf{x}}{s^2}$$

<!--en:286adea1-->
- **闭式高斯卷积**：施加各向同性噪声 $\sigma\boldsymbol\epsilon$ 仅将每个分量的方差从 $s^2$ 扩大为 $s^2 + \sigma^2$。

<!--en:ed58121c-->
- **模式权重藏身何处**：在模式 $k$ 附近，无论 $\pi_k$ 取何值都有 $r_k(\mathbf{x}) \approx 1$；混合权重*仅*在模式间的低密度谷底改变分数。

<!--en:e9608744-->
::: {.slide title="三峰混合分布上的定量标尺" layout="tight"}

<!--en:56ead355-->
[评估二维采样器]{.kicker}

<!--en:1fa2f4e7-->
- **模式权重（`weights`）**：按最近均值分配到各模式的样本比例；校准良好的采样器在二项误差（$\pm 0.011$）内恢复 $[0.500, 0.300, 0.200]$。

<!--en:c632a9b6-->
- **离群比例（`stray`）**：距所有模式中心超过 $3s = 1.5$ 的点占比；对二维高斯，径向距离平方服从指数分布，尾部概率为 $e^{-4.5} \approx 1.1\%$。

<!--en:c42a7a46-->
- **类内散布（`spread`）**：非离群点到最近均值的平均平方距离（$\approx 2s^2 = 0.50$，上限 $2.25$）。

<!--en:fac4bb31-->
- **负对数似然（`NLL`）**：真实混合熵为 $\approx 2.47$ 奈特/点（需匹配的目标，因为坍缩到模式中心会人为压低 NLL）。

<!--en:7c8fa86d-->
本章每个二维实验均在 $2{,}000$ 个抽样上对照四项真值标尺评估生成点集：

<!--en:728256bb-->
::: {.slide title="最小二乘去噪学习后验均值"}

<!--en:45f2af35-->
[最优去噪]{.kicker}

<!--en:037f21fa-->
- **正交分解**：以 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 为条件，由迭代期望法则交叉项消去。

<!--en:398c6b50-->
- **贝叶斯最优去噪器**：在每个 $\tilde{\mathbf{x}}$ 处，平方误差被**后验均值** $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ 唯一最小化。

<!--en:44a0d5b6-->
::: {.slide title="去噪分数匹配：Vincent 恒等式"}

<!--en:6424cbc4-->
[从条件分数到边缘分数]{.kicker}

<!--en:17998d6f-->
- **已知条件分数**：对 $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_0, \sigma^2\mathbf{I})$，条件分数为 $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2 = -\boldsymbol\epsilon/\sigma$。

<!--en:43f62f46-->
- **Vincent 定理（2011）**：对 $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\,d\mathbf{x}_0$ 求导得 $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}[-\boldsymbol\epsilon/\sigma \mid \tilde{\mathbf{x}}]$，因此回归到 $-\boldsymbol\epsilon/\sigma$ 精确拟合 $\nabla\log p_\sigma$。

<!--en:ea77baab-->
::: {.slide title="Tweedie 公式与预测字典"}

<!--en:1f70213d-->
[去噪器、分数与噪声的等价性]{.kicker}

<!--en:2bbae4ac-->
由于固定 $\tilde{\mathbf{x}}$ 时条件分数 $(\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$ 是 $\mathbf{x}_0$ 的仿射函数，取条件期望即得 **Tweedie 公式**：

<!--en:6be1e3a0-->
- **几何解释**：最优去噪器沿平滑密度 $p_\sigma$ 的分数方向迈出步长为 $\sigma^2$ 的确定性一步。

<!--en:03869b06-->
- **三种等价参数化**：任意训练好的预测器都直接决定另外两者：
  $$\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + \sigma^2 \hat{\mathbf{s}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}(\tilde{\mathbf{x}})$$

<!--en:ee2459a9-->
::: {.slide title="算例：高斯分布上的解析收缩"}

<!--en:a112197e-->
[闭式 Tweedie 公式]{.kicker}

<!--en:c3812658-->
- **James–Stein / Wiener 收缩**：对 $\mathbf{x}_0 \sim \mathcal{N}(\boldsymbol\mu, v\mathbf{I})$，Tweedie 步将加噪偏移向模式中心 $\boldsymbol\mu$ 按信号占总方差之比 $v/(v + \sigma^2)$ 收缩。

<!--en:fc440a5e-->
- **定量检验（$v = s^2 = 0.25, \sigma = 0.3$）**：收缩因子为 $0.25/0.34 = \mathbf{0.735}$，将二维点 MSE 降低 $27\%$（从 $2\sigma^2 = 0.180$ 降至 $0.132$）。

<!--en:f2561cf5-->
::: {.slide title="用训练好的分数 MLP 验证 Tweedie 步"}

<!--en:63718f6d-->
[实验验证]{.kicker}

<!--en:336b9541-->
在 $\sigma = 0.3$ 下用 $J_{\mathrm{DSM}}$ 训练 2 层 MLP（`TimeMLP(128, 2)`）共 $2{,}000$ 步 Adam，并在 $20{,}000$ 个新测试样本上评估 Tweedie 公式：

<!--en:ab343583-->
**分数误差的隐蔽放大**：相对精确后验均值的超额去噪 MSE 为 $\mathbb{E}\|\sigma^2(\hat{\mathbf{s}} - \nabla \log p_\sigma)\|^2 = \sigma^4\,\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$。因 $\sigma^4 = 0.0081$，仅 $0.001$ 的去噪差距背后潜藏着 **$0.06$ 的 Fisher 分数误差**。

<!--en:a5894893-->
::: {.slide title="为何学习分数而非能量密度？"}

<!--en:14024a29-->
[绕开配分函数]{.kicker}

<!--en:e8c1f945-->
基于能量的模型（EBM）利用标量网络 $E_{\boldsymbol\theta}(\mathbf{x})$ 定义密度 $p_{\boldsymbol\theta}(\mathbf{x}) = \exp(-E_{\boldsymbol\theta}(\mathbf{x})) / Z_{\boldsymbol\theta}$：

<!--en:9488f6b3-->
- **难算的归一化常数 $Z_{\boldsymbol\theta}$**：保证总概率质量为 $1$ 需要遍及整个 $\mathbb{R}^d$ 积分：
  $$Z_{\boldsymbol\theta} = \int \exp(-E_{\boldsymbol\theta}(\mathbf{x}))\,d\mathbf{x}$$

<!--en:6e5b0f41-->
- **昂贵的似然梯度**：最大化 $\log p_{\boldsymbol\theta}(\mathbf{x})$ 需要 $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$，每步梯度更新都要在内部运行昂贵的 MCMC 采样。

<!--en:0617697d-->
- **分数不变性**：对 $\log p_{\boldsymbol\theta}(\mathbf{x})$ 关于 $\mathbf{x}$ 求导可彻底消去 $\log Z_{\boldsymbol\theta}$：$\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta}(\mathbf{x}) = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}(\mathbf{x})$。

<!--en:0eefbf5a-->
::: {.slide title="三种分数匹配目标对比"}

<!--en:38e40ada-->
[从 Fisher 散度到去噪]{.kicker}

<!--en:7f0c7fa7-->
- **精确 Fisher 散度 $D_{\mathrm{F}}(p, \mathbf{s}_{\boldsymbol\theta}) = \frac{1}{2}\mathbb{E}_p[\|\mathbf{s}_{\boldsymbol\theta} - \nabla\log p\|^2]$**：理想目标，但因真实数据分数 $\nabla\log p(\mathbf{x})$ 未知而无法直接计算。

<!--en:2cc56934-->
- **显式分数匹配（Hyvärinen，2005）**：通过分部积分消去 $\nabla\log p$，但雅可比散度 $\nabla \cdot \mathbf{s}_{\boldsymbol\theta}$ 需要 $O(d)$ 次反向传播。

<!--en:8c9e7cba-->
- **去噪分数匹配（Vincent，2011）**：在任意维度 $d$ 下仅需 $O(1)$ 次噪声回归前反向传播，以尺度 $\sigma$ 上可控的平滑偏差换去雅可比迹。

<!--en:ce3974ee-->
::: {.slide title="单一噪声水平的两难：方差对比偏差"}

<!--en:2f10aa11-->
[σ 上的统计权衡]{.kicker}

<!--en:d3c3c6ee-->
- **小 $\sigma$（目标方差爆炸）**：条件目标 $-\boldsymbol\epsilon/\sigma$ 的方差在 $\sigma \to 0$ 时按 $d/\sigma^2 \to \infty$ 发散，放大估计方差并将链困在局部模式中。

<!--en:2adad3df-->
- **大 $\sigma$（平滑偏差）**：回归良态，但 $\nabla\log p_\sigma$ 低估锐利的干净分数 $\nabla\log p$（偏差从 $\sigma = 0.05$ 处的 $0.0004$ 攀升至 $\sigma = 1.0$ 处的 $2.6$）。

<!--en:2d197043-->
::: {.slide title="低维流形附近的病态梯度"}

<!--en:fa49430c-->
[小 σ 处的几何失效]{.kicker}

<!--en:d6ef6ace-->
- **各向异性高斯增厚**：对支集落在 $\mathbb{R}^2$ 内一维直线 $x_2 = 0$ 上的数据，切向分数 $\partial_{\tilde{x}_1}\log q_\sigma$ 为 $O(1)$，法向分数却为 $-\tilde{x}_2/\sigma^2$。

<!--en:6b2f9ba6-->
- **流形峭壁隐患**：当 $\sigma \to 0$ 时，网络必须在法向上拟合无限陡峭的峭壁（斜率 $-1/\sigma^2$），同时在切向上平均掉 $O(1/\sigma)$ 的噪声。

<!--en:3d178259-->
::: {.slide title="跨 σ 的分数估计误差 U 形曲线" layout="tight"}

<!--en:9c65169a-->
[实证偏差–方差扫描]{.kicker}

<!--en:a7878d09-->
在七个噪声水平 $\sigma \in [0.05, 1.0]$ 上训练 `TimeMLP` 模型并评估其相对干净分数 $\nabla \log p$ 的 Fisher 散度，呈现经典的 U 形曲线：

<!--en:8d45cc92-->
- **偏差主导区（$\sigma \ge 0.5$）**：两个训练随机种子均落在解析平滑偏差曲线约 $0.1$ 以内——网络准确学到了 $\nabla \log p_\sigma$，但 $p_\sigma \neq p$。

<!--en:c4305295-->
- **方差主导区（$\sigma < 0.1$）**：平滑偏差消失，但 $1/\sigma$ 目标噪声导致测试误差急剧反弹并在种子间大幅波动。

<!--en:faa58119-->
- **单水平甜蜜点**：误差在 $\sigma \approx s/3 \in [0.1, 0.2]$ 附近取得最小（约 $0.15$–$0.25$）。

<!--en:060fd76a-->
::: {.slide title="为何 Fisher 散度对模式权重失明"}

<!--en:6c3b1909-->
[局部分数的结构性局限]{.kicker}

<!--en:9e937740-->
在 $721 \times 721$ 网格上通过二维数值积分对比真实混合 $\pi = (0.5, 0.3, 0.2)$ 与等权混合 $\pi_{\textrm{eq}} = (1/3, 1/3, 1/3)$：

<!--en:7cee7047-->
- **比网络误差低四个数量级**：在 $\sigma = 0$ 处，KL 散度为 $0.069$ 奈特，Fisher 散度却仅为 **$1.5 \times 10^{-5}$**（而最佳训练 MLP 的误差 $\ge 0.15$）。

<!--en:d594db06-->
- **原因**：在每个模式 $k$ 内部，$\nabla \log p(\mathbf{x}) \approx (\boldsymbol\mu_k - \mathbf{x})/s^2$ 与 $\pi_k$ 无关；分数仅在 $p(\mathbf{x}) \approx 0$ 的空白谷底有所不同。

<!--en:3bd2d2ca-->
::: {.slide title="Langevin 动力学：仅凭分数场采样"}

<!--en:bf0c0444-->
[基于分数的 MCMC]{.kicker}

<!--en:8a10a542-->
- **平稳性保证对比步长膨胀**：当 $\mathbf{s} = \nabla\log p$ 且 $h \to 0$ 时，上坡漂移与布朗噪声平衡，保持 $p(\mathbf{x})$ 不变（有限 $h$ 会将方差膨胀至 $v/(1 - h/4v)$）。

<!--en:9f75ce68-->
- **Kramers 势垒瓶颈**：跨越模式间 $\Delta U \approx 10\text{--}12$ 奈特的谷底所需期望时间步数为 $\tau \propto e^{\Delta U} \approx 10^6$。

<!--en:58752f33-->
::: {.slide title="精确与学得分数场上的 Langevin 链"}

<!--en:044dfbc9-->
[实证混合测试]{.kicker}

<!--en:d876b96e-->
从 $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ 启动 $2{,}000$ 条链（每模式占 $\approx 1/3$），在五个分数场上各运行 $2{,}000$ 步 Langevin（$h = 0.05$）：

<!--en:1e99b2d4-->
::: {.slide title="诊断单水平采样的失效"}

<!--en:2767482d-->
[混合速度对比锐度]{.kicker}

<!--en:75dc3015-->
- **精确干净分数（$\nabla\log p$）**：产生锐利模式（$\text{spread} \approx 0.50, \text{strays} = 1\text{--}2\%$），但 $10\text{--}12$ 奈特的谷底将链困在各约三分之一的初始比例中。

<!--en:c5a1b13a-->
- **宽平滑分数（$\nabla\log p_{1.0}$）**：填平谷底以恢复接近真实的权重 $[0.5, 0.3, 0.2]$，但将类内散布翻倍至 $\approx 0.97$（$\text{strays} = 41\text{--}42\%$）。

<!--en:bb254374-->
- **训练好的 MLP 分数（$\sigma = 0.3$）**：仍受阻于 $7\text{--}9$ 奈特势垒；模式间的漂移大致源于空白谷底处的近似误差。

<!--en:88f5b598-->
::: {.slide title="高维去噪：卷积网络对比 Wiener 滤波器"}

<!--en:3f92be53-->
[扩展至 784 维服饰图像]{.kicker}

<!--en:ebefc0d0-->
- **线性子空间对比弯曲流形（Fashion-MNIST，$\sigma = 0.5$）**：最优 $784 \times 784$ Wiener 滤波器将每个 PCA 分量按 $\lambda_i/(\lambda_i + \sigma^2)$ 收缩（$\textrm{MSE} = 0.045$），而 4 层卷积网络投影至非线性服饰流形（$\textrm{MSE} \approx 0.031$，低 20 个以上标准误）。

<!--en:eaa50c97-->
- **为何单步去噪不是生成**：在高噪声下，$\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ 对所有相容服饰取平均而变得模糊。

<!--en:44a7f100-->
::: {.slide title="概念自测：Tweedie 公式与噪声尺度"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:8e1c2299-->
通过三个基础分数匹配计算自测直觉：

<!--en:0768e674-->
1. **将噪声预测换算为分数与干净点**：在噪声水平 $\sigma = 0.5$ 下，噪声预测网络对加噪输入 $\tilde{\mathbf{x}} = (1.0, 1.0)$ 输出 $\hat{\boldsymbol\epsilon} = (0.6, -0.3)$。对应的分数 $\hat{\mathbf{s}}(\tilde{\mathbf{x}})$ 与 Tweedie 去噪估计 $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}})$ 分别是什么？

<!--en:0fa7d9f6-->
2. **计算平滑偏差**：对宽度 $s = 0.5$ 的二维高斯分量（$d = 2$），在 $\sigma = 0.5$ 处的解析 Fisher 偏差 $\frac{1}{2}\mathbb{E}_p\|\nabla \log p_\sigma - \nabla \log p\|^2$ 是多少？当 $\sigma \to \infty$ 时它趋近何值？

<!--en:2c1fc5a8-->
3. **单水平权衡**：为何没有任何单一噪声水平 $\sigma$ 能在 Langevin 动力学下同时给出准确的全局模式权重与锐利的局部样本？

<!--en:557b98b6-->
**答案**：

<!--en:df93b0f2-->
1. **分数**：$\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma = \mathbf{(-1.2, 0.6)}$。**去噪点**：$\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon} = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = (1, 1) - (0.3, -0.15) = \mathbf{(0.7, 1.15)}$。

<!--en:4e961506-->
2. **$\sigma = s = 0.5$ 处的偏差**：$\frac{d\sigma^4}{2s^2(s^2+\sigma^2)^2} = \frac{2(0.0625)}{2(0.25)(0.5)^2} = \mathbf{1.0}$。当 $\sigma \to \infty$ 时，$\nabla \log p_\sigma \to \mathbf{0}$，因此偏差饱和于完整的干净分数范数 $d/(2s^2) = \mathbf{4.0}$。

<!--en:2dd8e481-->
3. 在小 $\sigma$ 处，低密度谷底隔绝了各模式（$D_{\mathrm{F}}$ 对权重失明且 Kramers 逃逸耗时 $\sim 10^6$ 步）；在大 $\sigma$ 处，谷底被填平使链得以混合，但平稳样本服从宽分布 $p_\sigma$。

<!--en:017ce887-->
::: {.slide title="小结：去噪、分数与单水平局限"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:09fa3c65-->
| 概念 / 工具 | 数学形式 | 特性 / 复杂度 | 在生成扩散中的作用 |

<!--en:70b09eb8-->
| **最优 MSE 去噪器** | $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ | 干净点的后验平均 | 以直接回归取代对抗博弈 |

<!--en:d2f73785-->
| **去噪分数匹配** | $\frac{1}{2}\mathbb{E}\big[\|\mathbf{s}_{\boldsymbol\theta}(\mathbf{x}_0 + \sigma\boldsymbol\epsilon) + \boldsymbol\epsilon/\sigma\|^2\big]$ | $O(1)$ 次反向传播；无需 $Z_{\boldsymbol\theta}$ 或雅可比迹 | 拟合平滑边缘分数 $\nabla \log p_\sigma(\tilde{\mathbf{x}})$ |

<!--en:259e8aa8-->
| **Tweedie 公式** | $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ | 联系 $\hat{\mathbf{x}}_0$、$\hat{\mathbf{s}}$ 与 $\hat{\boldsymbol\epsilon}$ 的仿射映射 | 统一去噪、噪声与分数预测器 |

<!--en:d309a924-->
| **小 $\sigma$ 区域** | 目标 $-\boldsymbol\epsilon/\sigma$，法向斜率 $-1/\sigma^2$ | 损失下界 $\propto d/\sigma^2$；Kramers 时间 $\propto e^{\Delta U}$ | 局部模式锐利，但链受困且丢失权重 |

<!--en:96111313-->
| **大 $\sigma$ 区域** | 平滑密度 $p_\sigma = p * \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ | 分数偏差 $\propto \sigma^4$；模式方差 $s^2 + \sigma^2$ | 全局模式快速混合，但样本严重模糊 |

<!--en:17cab15e-->
| **后续（§{sec_diffusion-gaussian-paths} 路径）** | $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$（$t \in [0, 1]$） | 从纯噪声（$t=1$）退火至数据（$t=0$） | 兼得粗尺度混合与细尺度锐度 |
