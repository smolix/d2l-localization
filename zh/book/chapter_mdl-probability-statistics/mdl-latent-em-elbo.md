<!--en:99d95690-->
# 隐变量、EM 算法与 ELBO

<!--en:de44f430-->
在 :numref:`sec_mdl-maximum_likelihood` 中遇到的每一个似然都是干净的因子乘积（每个观测一个因子），因此取对数后化为可以逐项求导的求和。这种便利建立在一个悄然隐藏的假设之上：模型生成的一切都尽收我们眼底。

<!--en:86822ac4-->
但在实践中，我们常常缺失数据中至关重要的一块。想象收集了来自两个不同总体的 $500$ 个测量值——$300$ 个来自其一、$200$ 个来自其二——却发现没人记录每个测量值究竟出自哪个总体。如果这些标签保留了下来，拟合模型只需对每个总体写一行代码：一个混合比例、一个均值和一个方差。没有标签后，每个测量值的概率就变成了对其可能来源的两个总体的求和。遗憾的是，和的对数无法拆开；每个参数最终都纠缠在每一项中，令梯度为零得到的方程没有闭式解。每当模型借助隐藏结构解释观测数据时，同样的障碍就会出现：顾客所属的聚类、文档的主题，或生成器转化为图像的随机编码。这类未观测到的量称为*隐变量*。

<!--en:55750c2b-->
本节的核心思想简洁而惊人地有效：用概率而非硬标签去猜测看不见的东西，然后把这些软猜测当作真实数据来拟合模型。这一想法之所以奏效，是因为我们的猜测甚至不必准确：对*任意*概率猜测，由此得到的简易目标都位于真实对数似然下方，并且恰好当猜测等于隐藏标签的后验分布时触及对数似然。这条下界就是本节最值得铭记的结论。期望最大化算法直接攀爬它，而当精确后验遥不可及时，变分推断与变分自编码器则近似地攀爬它。

<!--en:ba5cfc29-->
我们将把这一思想从头到尾贯彻到底：先建立混合模型，再推导该下界并度量其间隙，最后在我们的 $500$ 个点上运行所得算法——一次从能恢复两个总体的初值出发，另一次从会卡住的对称初值出发。

<!--en:7861a543-->
## 混合模型

<!--en:430bb585-->
让我们把缺失标签的谜题翻译成符号。带隐变量 $z$ 的概率模型指定隐藏量与观测量上的联合分布：

<!--en:0ea4afaa-->
其中我们只观测到 $x$。为了计算实际观测结果的似然，必须对隐藏变量的所有可能取值求和（当 $z$ 连续时积分消去），得到*边缘*似然：

<!--en:5bae3ffe-->
换言之，模型赋予 $x$ 的概率汇总了模型生成 $x$ 的所有可能途径，每个隐变量取值贡献一项。

<!--en:394f126e-->
最经典的例子是**高斯混合模型**（GMM）。这里隐变量 $z \in \{1,\ldots,K\}$ 以混合概率 $\pi_k$ 选择第 $k$ 个分量，随后观测值从该分量的高斯分布中抽取：$x \mid z{=}k \sim \mathcal{N}(\mu_k, \sigma_k^2)$。将 $n$ 个观测合在一起，负对数似然（NLL）为

<!--en:53ef384b-->
全部麻烦都源于坐在对数*里面*的那个求和号。对数止步于混合之外，无法触及各个高斯密度——否则它本可以抵消指数，留下简单的二次式。将它与*完整数据*问题对比：如果神谕把每个标签 $z_i$ 都交给我们，似然就会按分量干净分离，最大似然退化为我们早已熟知的估计量——每个混合权重 $\pi_k$ 就是属于第 $k$ 分量的点数比例（如同 :numref:`sec_mdl-maximum_likelihood` 中的硬币偏置估计 $\hat\theta = n_H/n$），而 $\mu_k$ 与 $\sigma_k^2$ 就是这些点的普通样本均值和方差。既然问题只在标签缺失时才棘手，一个自然策略油然而生：以概率形式估计缺失标签，再去求解简单的完整数据问题。

<!--en:b828adc4-->
对单个点而言，这样的概率猜测长什么样？考虑两个等权分量 $\mathcal{N}(-1, 1)$ 与 $\mathcal{N}(1, 1)$ 下位于 $x = 0.5$ 的一个观测。两者在 $x = 0.5$ 处的密度分别正比于 $e^{-(1.5)^2/2} = e^{-1.125}$ 与 $e^{-(0.5)^2/2} = e^{-0.125}$，因此 贝叶斯法则赋予左侧分量的后验概率为

<!--en:8a5b272b-->
贝叶斯法则并未强行硬选，而是按 $27\%$ 对 $73\%$ 把该点分摊给两个分量。把观测向右推远（比如到 $x = 3$），后验以 $99.8\%$ 的把握判定它属于右侧分量；把它放在中点 $x = 0$，则平分为 $50\%$ 对 $50\%$。软猜测在数据清晰处果断，在分量重叠处恰如其分地保持悬而未决（:numref:`fig_mdl-prob-soft-resp`）。

<!--en:2570b233-->
![两个等权分量 $\mathcal{N}(-1,1)$ 与 $\mathcal{N}(1,1)$ 下作为密度高度之比的软分配。(a) 在 $x=0.5$ 处两密度高度分别为 $h_1$ 与 $h_2$，左侧分量获得占比 $r_1=h_1/(h_1+h_2)=0.27$。(b) 两条后验概率曲线 $r_1(x)$ 与 $r_2(x)$：$x=0$ 处平分，$x=0.5$ 处为 $0.27$ 对 $0.73$，$x=3$ 处右侧分量占 $0.998$。](../img/mdl-prob-soft-resp.svg)

<!--en:fad3c258-->
## 证据下界

<!--en:8d71fdf4-->
为了把这一直觉策略变成有数学保证的算法，我们为对数似然构造一个下界，把对数重新请进求和号里。设 $q(z)$ 是隐变量上的*任意*概率分布，代表我们的软猜测。在边缘似然内同乘同除 $q(z)$ 并应用 Jensen 不等式：因为对数函数是凹函数，$\log \mathbb{E}[\cdot] \ge \mathbb{E}[\log(\cdot)]$（:numref:`subsec_mdl-jensen`），由此得

<!--en:15a82d7d-->
这里求和遍及所有满足 $q(z) > 0$ 的 $z$。如果 $q$ 碰巧对联合分布为正的某些 $z$ 赋予了零概率，第一个等号只是变成 $\ge$，下界依然成立。注意边缘概率 $p(x\mid\boldsymbol{\theta})$ 对隐变量 $z$ 所扮演的角色，正如同证据 $P(X)$（:numref:`subsec_mdl-map` 中 贝叶斯法则的分母）对模型参数所扮演的角色：它是把所有未观测量求和消去之后观测数据的概率。因此它也称为*证据*，而右端 $\mathcal{L}(q, \boldsymbol{\theta})$ 称为**证据下界**（**ELBO**）。拆开比值的对数将 ELBO 分为两个一目了然的部分：

<!--en:b7a8d92b-->
第一项是期望*完整数据*对数似然，即按软猜测 $q$ 加权平均的简易目标；第二项是猜测的熵，完全不依赖于 $\boldsymbol{\theta}$。更妙的是，我们还能精确度量 ELBO 与真实对数似然之间的间隙：它恰好是一个 KL 散度，EM 与变分推断都建立在这条恒等式之上。

<!--en:6d599390-->
**命题（ELBO 间隙是一个 KL 散度）**。*对每个 $\boldsymbol{\theta}$ 以及不把质量放到后验 $p(z\mid x,\boldsymbol{\theta})$ 支撑集之外的任意分布 $q$，有*

<!--en:1b8e7035-->
*因此 $\mathcal{L}(q,\boldsymbol{\theta}) \le \log p(x\mid\boldsymbol{\theta})$，且等号成立当且仅当 $q$ 等于后验 $p(z\mid x,\boldsymbol{\theta})$。*

<!--en:d52523c1-->
**证明**。将 贝叶斯法则 $p(z\mid x,\boldsymbol{\theta}) = p(x,z\mid\boldsymbol{\theta})/p(x\mid\boldsymbol{\theta})$ 直接代入 KL 散度的定义：

<!--en:42c05bfb-->
其中 $\log p(x\mid\boldsymbol{\theta})$ 不依赖于 $z$，可直接提到期望之外。移项即得 :eqref:`eq_mdl-elbo-gap`。由 Gibbs 不等式（:numref:`subsec_mdl-max-entropy-derivation`），KL 散度恒非负且当且仅当两个分布一致时为零。$\blacksquare$

<!--en:f9d09604-->
拿上一小节 $x = 0.5$ 的具体算例检验这条恒等式。那里的真实对数证据为 $\log p(x) = -1.42$。如果采用悬而未决的猜测 $q = (\tfrac{1}{2}, \tfrac{1}{2})$，ELBO 等于 $-1.54$，而缺失的 $0.12$ 奈特正是从 $(\tfrac{1}{2}, \tfrac{1}{2})$ 到后验 $(0.27, 0.73)$ 的精确 KL 散度。换言之，下界低于对数证据的差额不多不少，正好等于猜测与真实后验的失配程度。:numref:`fig_mdl-prob-elbo` 展示了这一随着 $\boldsymbol{\theta}$ 变化的下界曲线。

<!--en:2d31f30c-->
![证据及其下界。对固定猜测 $q$，ELBO $\mathcal{L}(q,\theta)$ 在每个 $\theta$ 处都位于证据 $\log p(x\mid\theta)$ 下方，两条曲线间的竖直间隙是从 $q$ 到后验 $p(z\mid x,\theta)$ 的 KL 散度。在 EM 中，E 步将 $q$ 设为当前迭代点 $\theta^{(t)}$ 处的后验，闭合间隙使下界在该处与证据相切；随后 M 步沿下界爬升至峰值 $\theta^{(t+1)}$。由于下界在 $\theta^{(t)}$ 处触及证据且永不越过它，$\theta^{(t+1)}$ 处的证据必然至少与 $\theta^{(t)}$ 处一样高。](../img/mdl-prob-elbo.svg)

<!--en:c259d428-->
## 期望最大化算法

<!--en:896b4d10-->
ELBO 恒等式把棘手的优化问题转化为在 $\mathcal{L}(q, \boldsymbol{\theta})$ 上的**坐标上升**：固定一个自变量而对另一个最大化，交换角色，如此往复。给定由独立观测组成的数据集 $X = \{x_1,\ldots,x_n\}$，该下界分别适用于每个观测并在整个数据集上求和，每个数据点配一个猜测 $q_i$。**期望最大化**（EM）算法在这两个坐标之间交替迭代 :cite:`Dempster.Laird.Rubin.1977`：

<!--en:787bd987-->
* **E 步**。固定 $\boldsymbol{\theta}^{(t)}$，关于猜测 $q_i$ 最大化。由 :eqref:`eq_mdl-elbo-gap` 的取等条件，每个点的最优选择都是其精确后验 $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$。这将每个 KL 间隙压为零，使下界在当前参数处*紧贴*对数似然：$\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X\mid\boldsymbol{\theta}^{(t)})$。

<!--en:00938340-->
* **M 步**。固定猜测 $q_i^{(t)}$，关于参数 $\boldsymbol{\theta}$ 最大化：

  $$
  \boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_i \mathbb{E}_{q_i^{(t)}}\big[\log p(x_i, z\mid\boldsymbol{\theta})\big],
  $$

  其中熵项 $H(q_i^{(t)})$ 因不依赖于 $\boldsymbol{\theta}$ 而消去。我们又回到了简易的完整数据目标，只是用软概率替代了缺失的神谕标签。

<!--en:090700c3-->
为何我们可以信赖这一交替流程？因为 :numref:`fig_mdl-prob-elbo` 中的几何结构保证每一步都会提升（最坏也保持）真实对数似然。

<!--en:8be9f0e1-->
**命题（EM 永不降低似然）**。*每次 EM 迭代都满足 $\log P(X\mid\boldsymbol{\theta}^{(t+1)}) \ge \log P(X\mid\boldsymbol{\theta}^{(t)})$。*

<!--en:84ab2315-->
**证明**。串联三条一行事实：

<!--en:2c65b5d8-->
第一个不等号是在新参数处评估 ELBO 下界 :eqref:`eq_mdl-elbo`，第二个不等号源于 M 步关于 $\boldsymbol{\theta}$ 最大化该下界，最后的等号则是 E 步确保的紧性。$\blacksquare$

<!--en:96bcb481-->
对高斯混合模型，两步都具有闭式解。E 步计算**响应度**（responsibilities），即点 $i$ 由分量 $k$ 生成的后验概率，与前面手算 $x = 0.5$ 完全一样：

<!--en:b89ce092-->
接着 M 步通过响应度加权计数与加权平均重新拟合每个分量。记 $n_k = \sum_i r_{ik}$ 为分配给分量 $k$ 的有效点数，得

<!--en:5823e2ee-->
注意这些公式何其熟悉：它们就是普通的完整数据估计量（混合比例、样本均值与样本方差）的软化版本。每个数据点不再把硬性的一票全投给单个分量，而是按响应度把选票分摊给各分量。事实上，如果强迫所有分量共享同一固定方差 $\sigma^2$ 并令 $\sigma^2 \to 0$，响应度就会硬化为指向最近均值的 $0/1$ 分配，EM 直接退化为 K-means 算法。

<!--en:49ccbd05-->
整个算法只需十来行代码。下面我们从 $\mathcal{N}(-2, 0.8^2)$ 生成 $300$ 个点、从 $\mathcal{N}(1.5, 0.6^2)$ 生成 $200$ 个点，并编写一个简短的一维 $K$ 分量高斯混合函数 `em`，记录每一步的对数似然及最终拟合参数。

<!--en:5829deca-->
我们的命题保证了单调不降，却没说明 EM 爬升有多快。下面从一个相当糟糕的初值出发——两个中心在 $\pm 0.5$、单位方差、高度重叠的分量——运行 $30$ 步迭代，查看前六步以及最后一步的对数似然值。

<!--en:65eaf735-->
对数似然攀升了约 $400$ 奈特，从约 $-1{,}280$ 升至约 $-860$（两个数字随随机样本会有几十奈特的波动）。惊人的是，几乎全部增益都立竿见影：仅六步之后，对数似然就已落在最终值的约一奈特以内，恢复出的权重、均值与尺度与真实生成参数 $(0.6, 0.4)$、$(-2, 1.5)$ 与 $(0.8, 0.6)$ 相差在约 $0.2$ 以内。

<!--en:1e99e125-->
尽管收敛如此干脆，EM 仍有四条值得了解的局限。第一条无伤大雅：置换 $K$ 个分量的编号会产生每个极大值点的 $K!$ 个等价副本。这种*标签切换*与置换神经网络隐藏单元时的不可识别性如出一辙，不会让任何一个解比另一个差。

<!--en:6b398a63-->
第二条局限后果更重：EM 会在遇到的第一个驻点停下，无论该点是否是全局极大值。对称初始化鲜明地展示了这一点。运行下一个代码单元前，先暂停预测一下：如果两个分量以完全相同的均值和尺度起步，EM 会做什么？

<!--en:9f455298-->
两个分量永远无法分开。因为起步完全相同，它们在每个数据点上获得的响应度也完全相同，于是 M 步永远把它们锁在一起。EM 停在了单高斯拟合——整个数据集的总体均值与标准差——比双簇解低了 $100$ 奈特以上。EM 的每个不动点都是似然的驻点，未必是极大值点，这正是从业者要从多个随机初值重启 EM 的原因。随机初始化打破的正是神经网络层中隐藏单元之间完全相同的对称性（:numref:`sec_numerical_stability`）：起步相同的单元收到相同的梯度，从而永远保持相同。

<!--en:9f7906c0-->
第三条局限是连续混合模型的怪癖：似然本身无上界。把第二个分量直接架在第一个数据点上，令 $\mu_2 = x_1$、权重 $\pi_2 = 1/n$、标准差为 $\epsilon$。它在 $x_1$ 处的密度为 $\tfrac{1}{n}(2\pi)^{-1/2}\epsilon^{-1}$，而第一个分量继续覆盖其余 $n - 1$ 个点，得

<!--en:a851b98a-->
其中常数汇集了其余 $n - 1$ 个点的贡献。当 $\epsilon \to 0$ 时，负对数似然直坠 $-\infty$：全局最大似然“解”无非是一根架在单个数据点上的无限尖刺（:numref:`fig_mdl-prob-gmm-spikes`）。对方差施加下限或放置先验即可消除这些退化尖刺。一旦所有至少不差于起点的参数构成紧集，EM 的每个极限点就保证是正则化问题的驻点 :cite:`Wu.1983`。

<!--en:3f1be359-->
![高斯混合似然的退化极大值。第一分量（蓝色）覆盖 $n-1$ 个数据点（圆点），第二分量（橙色）架在剩余一点 $\mu_2=x_1$ 上，标准差 $\sigma_2=\epsilon$。随着 $\epsilon$ 从 $0.3$ 缩至 $0.1$ 再缩至 $0.03$，它在 $x_1$ 处的密度按 $1/\epsilon$ 暴增，似然随之无界增长。](../img/mdl-prob-gmm-spikes.svg)

<!--en:ec44357c-->
第四条局限则彻底把我们引向 EM 之外。我们的单调性证明依赖在 E 步代入*精确*后验；一旦不得不退而求其次使用近似 E 步，该保证就随之消失。例如，*变分自编码器* :cite:`Kingma.Welling.2014` 保留了完全相同的 ELBO 目标，但因为深度非线性生成器没有闭式后验，它用一个与解码器联合训练的编码器神经网络 $q_{\boldsymbol{\phi}}(z\mid x)$ 替代了精确逐点后验，改用随机梯度攀爬 ELBO 而非精确 EM 步骤。

<!--en:8e333f01-->
至此，这条下界已经超越了引出它的算法。ELBO 丝毫不要求隐变量 $z$ 必须是聚类标签：如果我们把模型参数本身放进 $z$ 的位置，E 步所求的后验就变成了参数上的后验——正是我们在 :numref:`sec_mdl-maximum_likelihood` 末尾所期盼的对象。该后验同样极少拥有闭式解，因此 :numref:`sec_mdl-bayesian-computation` 将转向用于近似它并从中采样的实用方法。

<!--en:30ac03ff-->
## 小结

<!--en:eeae3131-->
当模型包含隐藏变量时，其边缘似然把一个求和号困在了对数内部，把原本简单的计数和平均变成了没有闭式解的优化问题。在隐藏变量上引入概率猜测 $q$ 便把简易的完整数据目标恢复为一条下界：ELBO 低于对数证据的差额恰好等于从 $q$ 到真实隐变量后验的 KL 散度。EM 在闭合该间隙（E 步）与关于参数最大化所得下界（M 步）之间交替进行。尽管每次迭代都保证永不降低似然，EM 可能停在非最优驻点，在连续混合模型中需要方差下限或先验以防退化尖刺，且必须使用精确后验才能保持单调性保证。

<!--en:2294243a-->
## 练习

<!--en:567c5f51-->
1. [code] **EM 速度与缺失信息**。● 考虑混合分布 $p(x\mid\pi)=\pi f_0(x)+(1-\pi)f_1(x)$，其中两个分量 $f_0=\mathcal N(\cdot\,;0,1)$ 与 $f_1=\mathcal N(\cdot\,;\Delta,1)$ 已知，仅混合权重 $\pi$ 未知。
    1. 证明 EM 按 $\pi^{(t+1)}=M(\pi^{(t)})$ 更新权重，其中 $M(\pi)=\tfrac1n\sum_i r_i(\pi)$，响应度 $r_i(\pi)=\pi f_0(x_i)/p(x_i\mid\pi)$。
    1. 在不动点 $\hat\pi=M(\hat\pi)$ 附近，每次迭代将误差近似乘以 $M'(\hat\pi)$。定义 $\hat\pi$ 处的观测信息 $I_{\textrm{obs}}=-\frac{d^2}{d\pi^2}\sum_i\log p(x_i\mid\pi)$ 以及若标签被观测到时所携带的完整数据信息 $I_{\textrm{com}}=n/(\hat\pi(1-\hat\pi))$（对照 :numref:`sec_mdl-maximum_likelihood`）。证明

       $$M'(\hat\pi)=1-\frac{I_{\textrm{obs}}}{I_{\textrm{com}}}.$$

       用响应度表示等式两端并利用 $\sum_i r_i(\hat\pi)=n\hat\pi$。:citet:`Dempster.Laird.Rubin.1977` 证明了该结论的一般形式：EM 的收敛速率由隐变量所隐藏的信息比例决定。
    1. 对每个 $\Delta\in\{0.5,1,2,4\}$ 以 $\pi=0.3$ 抽取 $n=10{,}000$ 个点，从 $\pi^{(0)}=0.5$ 运行 EM，并将实测相邻误差之比与 (b) 的预测对比。以长时间运行的收敛值作为 $\hat\pi$，每个 $\Delta$ 各需多少次迭代才能将误差压到 $10^{-6}$ 以下？
    1. 与标签全部已知的同等规模数据集相比，比值 $I_{\textrm{obs}}/I_{\textrm{com}}$ 对 $\hat\pi$ 的标准误意味着什么？
   :exlabel:`ex_mdl-maximum-likelihood-em-missing-information`

<!--en:6e7f89ec-->
1. **手算下界**。取正文中的单个观测 $x=0.5$ 以及两个等权分量 $\mathcal N(-1,1)$ 与 $\mathcal N(1,1)$。
    1. 计算 $\log p(x)$，以及均匀猜测 $q=(\tfrac12,\tfrac12)$ 与后验 $q=(0.27,0.73)$ 的 ELBO :eqref:`eq_mdl-elbo`，验证正文给出的数值。
    1. 直接计算 KL 散度，在均匀猜测上验证 :eqref:`eq_mdl-elbo-gap`。
    1. 某硬猜测将全部 $q$ 放在右侧分量上。计算其 ELBO 与间隙。将硬猜测与 M 步交替的算法依然永不降低 ELBO；为何它不再保证对数似然递增？
   :exlabel:`ex_mdl-latent-elbo-by-hand`

<!--en:141dc39e-->
1. **作为极限的 K-means**。设高斯混合模型的全部 $K$ 个分量共享相等权重与同一固定方差 $\sigma^2$，仅拟合各均值。
    1. 将响应度 $r_{ik}$ 写成关于 $k$ 在 $-(x_i-\mu_k)^2/(2\sigma^2)$ 上的 softmax。哪一个量扮演温度的角色？证明当最近均值唯一时，随着 $\sigma^2\to0$，最近均值的响应度趋于 $1$。
    1. 证明此时 M 步 :eqref:`eq_mdl-gmm-mstep` 将每个均值设为分配给它的各点平均值，且两步合起来永不增大 $\sum_i (x_i-\mu_{z_i})^2$（其中 $z_i$ 为点 $i$ 被分配的分量）。
    1. 在正文的对称起点中，两个均值从同一点出发。K-means 从这样的起点出发会做什么，这对程序实现如何打破平局有何启示？
   :exlabel:`ex_mdl-latent-kmeans-limit`

<!--en:3bdcae96-->
[讨论](https://d2l.discourse.group/t/36881)

<!--en:188cac3e-->
隐变量模型、EM 算法与 ELBO<br>**混合模型 · 边缘对数似然 · 软响应度 · 证据下界 · 坐标上升 · 常见陷阱**

<!--en:e2108015-->
::: {.slide title="来自两个总体的 500 个点，标签丢失了"}

<!--en:25d9aa8a-->
[动机与核心问题]{.kicker}

<!--en:947d039a-->
- **带观测标签（完整数据）**：拟合 $K$ 个高斯总体只需按簇计算闭式样本比例、均值与方差。

<!--en:c2a79c8f-->
- **缺失标签（隐变量）**：每个观测的概率需要对隐藏总体求和，把求和号困在了似然的对数内部。

<!--en:3063ee5a-->
- **统一策略**：用软后验概率 $q(z)$ 替代缺失标签，并最大化**证据下界（ELBO）**。

<!--en:1a8aa33b-->
::: {.slide title="带隐变量的联合似然与边缘似然"}

<!--en:2eaee2f0-->
[生成结构]{.kicker}

<!--en:0aea5f6e-->
- **生成过程（$z \to x$）**：先采样隐藏原因 $z \sim p(z \mid \boldsymbol{\theta})$，再生成观测 $x \sim p(x \mid z, \boldsymbol{\theta})$。

<!--en:b1c517f4-->
- **边缘似然（证据）**：因仅观测到 $x$，$p(x \mid \boldsymbol{\theta})$ 需对所有可能的隐状态 $z$ 求和或积分。

<!--en:9a9fb89b-->
::: {.slide title="完整数据神谕与观测混合 NLL 对比"}

<!--en:34af3598-->
[高斯混合模型]{.kicker}

<!--en:e7920b93-->
- **完整数据神谕（$z_i$ 已知）**：对数直接作用在 $\mathcal{N}(x_i; \mu_{z_i}, \sigma_{z_i}^2)$ 上，解耦为 $K$ 个闭式二次问题。

<!--en:631cc901-->
- **观测混合（$z_i$ 隐藏）**：求和 $\sum_{k=1}^K$ 困在 $\log(\cdot)$ *内部*，把全部 $3K$ 个参数在每个数据点上耦合在一起。

<!--en:3165b219-->
::: {.slide title="借由 贝叶斯法则给出软概率猜测"}

<!--en:900d509d-->
[后验响应度]{.kicker}

<!--en:c9e33f82-->
- **分数式响应度**：在 $0.5\,\mathcal{N}(-1, 1) + 0.5\,\mathcal{N}(1, 1)$ 下，贝叶斯法则把 $x = 0.5$ 软分配给两个分量（分量 $1$ 占 $27\%$，分量 $2$ 占 $73\%$）。

<!--en:1cb2d43c-->
- **平滑不确定性**：响应度在 $x = 0$ 处呈 $50/50$，在 $x = 3$ 处收紧至 $0.2\% / 99.8\%$。

<!--en:99d26885-->
::: {.slide title="推导证据下界（ELBO）"}

<!--en:19a1ff5f-->
[Jensen 不等式]{.kicker}

<!--en:2183e6e3-->
- **将 $\log$ 推进求和号内**：对隐状态上的*任意*分布 $q(z)$，$\log$ 的凹性（$\log \mathbb{E}_q[Y] \ge \mathbb{E}_q[\log Y]$）给出全局下界。

<!--en:2c20e460-->
- **可处理的联合对数密度**：在 $\mathcal{L}(q, \boldsymbol{\theta})$ 中，对数直接作用于完整数据乘积 $p(x, z \mid \boldsymbol{\theta})$。

<!--en:e76ab7cd-->
::: {.slide title="剖析 ELBO：能量项加熵项"}

<!--en:dd6762a2-->
[分解下界]{.kicker}

<!--en:e2820c9c-->
- **期望完整数据对数似然（$\mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})]$）**：按软概率 $q(z)$ 加权的可解神谕目标。

<!--en:0c723a23-->
- **Shannon 熵奖励（$H(q) = -\sum_z q(z)\log q(z)$）**：鼓励分散的猜测 $q(z)$，并在关于 $\boldsymbol{\theta}$ 优化时消去。

<!--en:53a4db3c-->
::: {.slide title="基本 ELBO–KL 分解"}

<!--en:521417a9-->
[精确间隙恒等式]{.kicker}

<!--en:ffc068f0-->
- **间隙的精确恒等式**：将 $p(x, z \mid \boldsymbol{\theta}) = p(z \mid x, \boldsymbol{\theta})\,p(x \mid \boldsymbol{\theta})$ 代入 $\mathcal{L}(q, \boldsymbol{\theta})$ 证得：
  $$\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$$

<!--en:341d5d53-->
- **非负性与紧性**：因 $D_{\mathrm{KL}} \ge 0$，处处有 $\mathcal{L}(q, \boldsymbol{\theta}) \le \log p(x \mid \boldsymbol{\theta})$，且等号（$\mathcal{L} = \log p$）成立当且仅当 $q(z) = p(z \mid x, \boldsymbol{\theta})$。

<!--en:2981fb5f-->
- **几何相切**：将 $q$ 设为 $\boldsymbol{\theta}^{(t)}$ 处的后验，使下界曲线在 $\boldsymbol{\theta}^{(t)}$ 处与真实对数似然曲线相切。

<!--en:6076c2e7-->
::: {.slide title="算例：手算度量 ELBO 间隙"}

<!--en:32af94d5-->
[x = 0.5 处的数值验证]{.kicker}

<!--en:056db6a5-->
- **$x = 0.5$ 处的精确恒等式（$\log p(x) = -1.42$）**：对任意猜测 $q(z)$，恒有 $\mathcal{L}(q) + D_{\mathrm{KL}}(q \,\|\, p(z \mid x)) = -1.42$ 奈特。

<!--en:fb7e4fa2-->
- **精确后验 $q = (0.27, 0.73)$**：达到 $\mathcal{L} = -1.42$，KL 间隙为零。

<!--en:9dc1a733-->
- **为何硬分配 $(0, 1)$ 比均匀猜测 $(0.5, 0.5)$ 多损失一倍**：取 $q = (0, 1)$ 放弃了熵奖励（$H(q) = 0$），招致 $0.31$ 奈特 KL 间隙，而 $(0.5, 0.5)$ 仅为 $0.12$ 奈特。

<!--en:47d3322a-->
::: {.slide title="作为坐标上升的期望最大化"}

<!--en:2c8c2152-->
[EM 算法]{.kicker}

<!--en:d3c9beb3-->
- **E 步（期望）**：固定 $\boldsymbol{\theta}^{(t)}$，令每个 $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$，将 KL 间隙闭合为零，使 ELBO 触及 $\log P(X \mid \boldsymbol{\theta}^{(t)})$。

<!--en:568ce410-->
- **M 步（最大化）**：固定响应度 $q_i^{(t)}$，关于 $\boldsymbol{\theta}$ 最大化期望完整数据对数似然：
  $$\boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_{i=1}^n \mathbb{E}_{q_i^{(t)}(z)}\bigl[\log p(x_i, z \mid \boldsymbol{\theta})\bigr]$$

<!--en:e866e8ac-->
::: {.slide title="定理：EM 单调提升似然"}

<!--en:bdad95e5-->
[收敛保证]{.kicker}

<!--en:0e2652b2-->
为何每一步 EM 都绝不会降低真实观测数据对数似然 $\log P(X \mid \boldsymbol{\theta})$？串联三条关系即可一行证毕单调性：

<!--en:18313e36-->
1. **全局下界（$\ge$）**：对任意 $q_i^{(t)}$，ELBO 在新参数 $\boldsymbol{\theta}^{(t+1)}$ 处都是 $\log P(X \mid \boldsymbol{\theta})$ 的合法下界。

<!--en:ffae6963-->
2. **M 步优化（$\ge$）**：选择 $\boldsymbol{\theta}^{(t+1)}$ 最大化该下界保证了 $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t+1)}) \ge \sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)})$。

<!--en:8c05bab0-->
3. **E 步紧性（$=$）**：由于 $q_i^{(t)}$ 取为 $\boldsymbol{\theta}^{(t)}$ 处的精确后验，$\boldsymbol{\theta}^{(t)}$ 处的 KL 间隙为零。

<!--en:d015de11-->
**为何精确后验至关重要**：若算法用硬 $0/1$ 分配替代 E 步，它依然单调攀升 ELBO，但第三步不再取等号，因此不再保证真实对数似然 $\log P(X \mid \boldsymbol{\theta})$ 递增。

<!--en:b74b414b-->
::: {.slide title="高斯混合模型的闭式 EM 更新"}

<!--en:2def85f6-->
[软计数与软平均]{.kicker}

<!--en:5df931b0-->
将 E 步与 M 步应用于 $K$ 分量高斯混合模型，得到简洁的响应度加权样本统计量：

<!--en:1bc5666c-->
- **E 步（后验响应度 $r_{ik} = q_i(z=k)$）**：
  $$r_{ik} = \frac{\pi_k\,\mathcal{N}(x_i;\, \mu_k, \sigma_k^2)}{\sum_{j=1}^K \pi_j\,\mathcal{N}(x_i;\, \mu_j, \sigma_j^2)}$$

<!--en:5e80c9b4-->
- **M 步（以 $n_k = \sum_{i=1}^n r_{ik}$ 为权的加权计数、均值与方差）**：
  $$\pi_k \leftarrow \frac{n_k}{n}, \qquad \mu_k \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}\,x_i, \qquad \sigma_k^2 \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}(x_i - \mu_k)^2$$

<!--en:6cbd0af5-->
- **作为零方差极限的 K-means**：当 $\pi_k = 1/K$ 且各分量共享固定方差 $\sigma^2 \to 0$ 时，softmax 响应度 $r_{ik} \propto \exp\bigl(-(x_i-\mu_k)^2/(2\sigma^2)\bigr)$ 硬化为最近质心的 $0/1$ 指示器。

<!--en:c412c457-->
::: {.slide title="用 NumPy 实现一维高斯混合 EM"}

<!--en:a4fbb6b9-->
[代码实现]{.kicker}

<!--en:d39d141d-->
用向量化 NumPy 实现针对来自 $0.6\,\mathcal{N}(-2.0, 0.8^2) + 0.4\,\mathcal{N}(1.5, 0.6^2)$ 的 $n = 500$ 个观测的完整 EM 循环只需十来行：

<!--en:8ec3411d-->
::: {.slide title="用 NumPy 实现一维高斯混合 EM（续）"}

<!--en:a4fbb6b9-2-->
[代码实现]{.kicker}

<!--en:045782e9-->
将形状为 `(n, 1)` 的 `x[:, None]` 与形状为 `(K,)` 的参数数组广播，一步即可算出 `(n, K)` 联合密度矩阵 `joint`；按行归一化得到 `r`（E 步），按列求和得到 `n_k`（M 步）。

<!--en:50ac8a6a-->
::: {.slide title="非对称初始化下的快速收敛"}

<!--en:cebd2814-->
[经验轨迹]{.kicker}

<!--en:da7d1025-->
从中心在 $\mu = (-0.5, 0.5)$、单位方差、等权 $\pi = (0.5, 0.5)$ 的两个高度重叠分量起步，运行 $30$ 次 EM 迭代：

<!--en:7db0e148-->
- **单调攀升**：对数似然上升约 $400$ 奈特（从 $\approx -1{,}280$ 升至 $\approx -860$），几乎全部增益在前 $6$ 步内完成。

<!--en:2d60c465-->
- **缺失信息主宰速度**：在不动点附近，EM 的线性收敛率等于 $1 - I_{\mathrm{obs}}/I_{\mathrm{com}}$——即缺失标签所隐藏的 Fisher 信息比例。分离良好的簇（$I_{\mathrm{obs}} \approx I_{\mathrm{com}}$）寥寥数步即可收敛。

<!--en:6eea4939-->
::: {.slide title="陷阱 1：标签切换与对称陷阱"}

<!--en:be1900bb-->
[不可识别性与鞍点]{.kicker}

<!--en:0e9c1716-->
置换 $K$ 个分量编号会产生 $K!$ 个相同的全局极大值（*标签切换*）。更危险的是把两个分量初始化为完全相同的 $\mu = (0, 0)$ 与 $\sigma = (1, 1)$：

<!--en:1037ad2c-->
- **锁死的响应度**：因两分量起步完全相同，它们在每个观测 $x_i$ 上获得相同响应度 $r_{i1} = r_{i2} = 0.5$，M 步永远把它们更新到完全相同的总体均值与标准差。

<!--en:f5a5af4d-->
- **驻点而非极大值**：EM 被困在比双簇拟合低逾 $100$ 奈特的单高斯鞍点处——这与神经网络隐藏单元以相同权重初始化时遭遇的对称陷阱如出一辙。

<!--en:7f65d636-->
::: {.slide title="陷阱 2：无界似然与方差尖刺"}

<!--en:31bbd596-->
[退化全局极大值]{.kicker}

<!--en:4726169b-->
- **方差尖刺机制**：把分量 $2$ 架在单点上（$\mu_2 = x_1$）并令 $\sigma_2 = \epsilon \to 0$，使其密度 $\frac{1}{\sqrt{2\pi}\epsilon} \to \infty$（正如同异方差回归 NLL 中 $\hat{y}_i = y_i$ 且 $\hat{\sigma}_i \to 0$）。

<!--en:759883df-->
- **实用修复**：强制方差下限 $\sigma_k^2 \ge \sigma_{\min}^2 > 0$，或在 $\sigma_k^2$ 上施加逆 Gamma 先验。

<!--en:73785b50-->
::: {.slide title="从精确 EM 到变分自编码器（VAE）"}

<!--en:b96fafd7-->
[摊销变分推断]{.kicker}

<!--en:5fbc5ccd-->
- **难以处理的深度后验**：当连续隐编码 $z \in \mathbb{R}^d$ 通过深度非线性解码器 $p_{\boldsymbol{\theta}}(x \mid z)$ 时，精确后验 $p(z \mid x, \boldsymbol{\theta})$ 没有闭式解。

<!--en:194cc345-->
- **摊销编码器 $q_{\boldsymbol{\phi}}(z \mid x)$**：神经网络直接由 $x$ 预测 $(\boldsymbol{\mu}_{\boldsymbol{\phi}}(x), \log\boldsymbol{\sigma}_{\boldsymbol{\phi}}(x))$。

<!--en:e75730f9-->
- **在 ELBO 上联合 SGD**：借助重参数化 $z = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$ 穿过 $\sum_i \mathcal{L}(q_{\boldsymbol{\phi}}(\cdot \mid x_i), \boldsymbol{\theta})$ 反向传播，联合训练 $(\boldsymbol{\theta}, \boldsymbol{\phi})$。

<!--en:5357bf55-->
::: {.slide title="统一 EM、VAE 与贝叶斯变分推断"}

<!--en:c7a2ac3a-->
[同一条下界的三种实例]{.kicker}

<!--en:39d253d9-->
分解 $\log \text{Evidence} = \mathrm{ELBO}(q) + D_{\mathrm{KL}}(q \,\|\, \text{Posterior})$ 统一了统计学习与深度生成建模中的三大核心算法：

<!--en:045f7bb5-->
| 方法 | 未观测变量 | 变分分布 $q$ | 如何最大化 $\mathrm{ELBO}$ | KL 间隙是否闭合为 $0$？ |

<!--en:6d6f8fe1-->
| **EM 算法** | 逐样本离散聚类 $z_i \in \{1,\dots,K\}$ | 逐点精确表格分布 $q_i(z_i)$ | 坐标上升（闭式 E 步与 M 步） | **是**（每轮 E 步后 $q_i = p(z_i \mid x_i, \boldsymbol{\theta}^{(t)})$） |

<!--en:edbf40ca-->
| **变分自编码器** | 逐样本连续编码 $\mathbf{z}_i \in \mathbb{R}^d$ | 摊销编码器网络 $q_{\boldsymbol{\phi}}(\mathbf{z}_i \mid \mathbf{x}_i)$ | 借重参数化对 $(\boldsymbol{\theta}, \boldsymbol{\phi})$ 联合 SGD | **否**（受限于编码器族的表达能力） |

<!--en:b2661f87-->
| **贝叶斯 VI（§{sec_mdl-bayesian-computation}）** | 全局模型参数 $\boldsymbol{\theta} \in \mathbb{R}^p$ | 参数化族 $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$（如高斯） | 关于变分参数 $\boldsymbol{\psi}$ 在 $\mathcal{L}(\boldsymbol{\psi})$ 上梯度上升 | **否**（最小化反向 KL $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\boldsymbol{\theta}\mid\mathcal{D}))$） |

<!--en:8830c36d-->
::: {.slide title="概念检验：隐变量、EM 与 ELBO"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:7b469893-->
1. **ELBO 中的熵奖励**：在真实后验为 $(0.27, 0.73)$ 的 $x = 0.5$ 处，为何硬猜测 $q = (0, 1)$ 的 ELBO 间隙（$0.31$ 奈特）大于悬而未决的 $50/50$ 猜测（$0.12$ 奈特）？

<!--en:e71a0fb5-->
2. **GMM EM 的温度极限**：若全部 $K$ 个高斯分量权重相等 $\pi_k = 1/K$ 且共享固定方差 $\sigma^2$，当 $\sigma^2 \to 0$ 时 E 步响应度 $r_{ik}$ 与 M 步均值 $\mu_k$ 会发生什么变化？

<!--en:f99b0e5b-->
3. **为何硬 EM 可能降低似然**：若算法用硬分配 $q_i(z) = \mathbf{1}\{z = k^*(x_i)\}$ 替代 E 步，它依然单调提升 ELBO；为何真实对数似然 $\log P(X \mid \boldsymbol{\theta})$ 反而可能下降？

<!--en:557b98b6-->
**解答**：

<!--en:ea5990ad-->
1. 硬猜测给分量 $1$ 赋零质量（$H(q) = 0$），招致 $D_{\mathrm{KL}} = 1 \cdot \log\frac{1}{0.73} = 0.31$ 奈特；而 $50/50$ 猜测保留了 $H(q) = \log 2 = 0.69$ 奈特的熵，在 KL 散度意义下更接近 $(0.27, 0.73)$。

<!--en:68a459a1-->
2. 响应度 $r_{ik} = \frac{\exp(-(x_i-\mu_k)^2/(2\sigma^2))}{\sum_j \exp(-(x_i-\mu_j)^2/(2\sigma^2))}$ 是温度为 $2\sigma^2$ 的 softmax；当 $\sigma^2 \to 0$ 时，最近质心 $\mu_k$ 的 $r_{ik} \to 1$，EM 直接退化为 **K-means**。

<!--en:3b9017a6-->
3. 由于硬分布 $q_i$ 永不等于软后验 $p(z \mid x_i, \boldsymbol{\theta}^{(t)})$，KL 间隙 $D_{\mathrm{KL}}(q_i \,\|\, p) > 0$ 在 $\boldsymbol{\theta}^{(t)}$ 处并未归零，破坏了相切等式 $\mathcal{L}(q^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X \mid \boldsymbol{\theta}^{(t)})$。

<!--en:082acb9f-->
::: {.slide title="小结：隐变量、EM 与 ELBO"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:f932efc8-->
| 概念 | 数学形式 | 统计学与深度学习作用 |

<!--en:be05e650-->
| **边缘对数似然** | $\log p(x \mid \boldsymbol{\theta}) = \log \sum_z p(z \mid \boldsymbol{\theta})\,p(x \mid z, \boldsymbol{\theta})$ | $\log$ 内的求和耦合全部参数并阻断闭式 MLE |

<!--en:fbed4be2-->
| **证据下界** | $\mathcal{L}(q, \boldsymbol{\theta}) = \mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})] + H(q)$ | 借 Jensen 不等式把 $\log$ 移回联合密度上 |

<!--en:db6f7504-->
| **精确 KL 间隙恒等式** | $\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$ | 表明处处 $\mathcal{L} \le \log p$，当且仅当 $q$ 为真后验时取等 |

<!--en:9be3cd47-->
| **EM 坐标上升** | E 步：$q_i^{(t)} = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$；M 步：$\operatorname{argmax}_{\boldsymbol{\theta}} \sum_i \mathcal{L}$ | 每次迭代单调提升 $\log P(X \mid \boldsymbol{\theta})$ |

<!--en:863db697-->
| **GMM 软计数** | $r_{ik} \propto \pi_k \mathcal{N}(x_i; \mu_k, \sigma_k^2)$；$\mu_k = \frac{1}{n_k}\sum_i r_{ik}x_i$ | 软化神谕估计量；共享 $\sigma^2 \to 0$ 时退化为 K-means |

<!--en:c0ba73e2-->
| **EM 陷阱** | 对称陷阱（$\mu_1 = \mu_2$）与方差尖刺（$\sigma_k \to 0$） | 需要随机重启以及在 $\sigma_k^2$ 上加下限或先验 |
