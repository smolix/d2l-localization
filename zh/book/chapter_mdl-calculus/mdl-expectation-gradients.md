<!--en:3f1a15d6-->
# 期望及其梯度

<!--en:d285a975-->
到目前为止，我们最小化的几乎每一个损失都是一个平均值：在小批量样本上取平均、在随机暂退掩码上取平均，或在注入输入的噪声上取平均。只要随机性来源不依赖于模型参数，对这样的平均值求导就非常直接。平均值的导数等于导数的平均值，因此小批量梯度下降无需任何额外机制即可直接计算。困难出现在参数本身控制概率分布之时。变分自编码器从由编码器生成均值和方差的分布中抽取隐编码；策略梯度智能体（:numref:`sec_policygradient`）从它正试图改进的策略本身中采样动作。在这两种情形中，目标函数都是对分布随参数移动的样本取期望，而一旦样本被抽出来，它就只是一个数字，不再带有生成它的参数的任何记忆。

<!--en:0e647f2b-->
考虑此类问题中最简单的一个。设 $X\sim\mathcal N(\theta,1)$ 为均值为 $\theta$、方差为单位 1 的正态随机变量，并取期望平方损失：

<!--en:70bed0aa-->
将变量写为 $X=\theta+Z$（其中 $Z$ 为标准正态随机变量），闭式解立即可得：$\mathbb{E}[(\theta+Z)^2]=\theta^2+2\theta\,\mathbb{E}[Z]+\mathbb{E}[Z^2]$，由对称性有 $\mathbb{E}[Z]=0$，且 $\mathbb{E}[Z^2]=1$（:numref:`subsec_mdl-integration-by-parts`）。在 $\theta=1.5$ 处，精确导数为 $\ell'(1.5)=3$。然而在实践中，模型能抽取 $X$ 的样本，却无法以闭式求值 $\ell(\theta)$。那么，我们如何仅凭样本来估计 $\ell'(\theta)$？

<!--en:b1d3ee51-->
微积分给出了两种本质不同的答案。两者都将期望表示为积分（:numref:`sec_mdl-integral_calculus`）并将导数移入积分号内。此后两条路径分道扬镳：*分数函数*（score-function）估计器对概率密度求导而保持样本不动，*路径*（pathwise）估计器对样本求导而保持噪声密度不动。两种方法并没有哪一种在所有场景下都占优，比较它们（:numref:`subsec_mdl-stochastic-gradient-estimators`）正是本节的核心目标。首先，我们简要回顾如何将期望写成积分，并阐明何时把导数移入积分号内才是合法的，因为微妙的错误往往就潜伏在这一步。

<!--en:9338789b-->
## 作为积分的期望

<!--en:3b603a20-->
在求导之前，先固定密度与期望的记号。概率论一章会详细展开这两个概念（:numref:`sec_mdl-random_variables`）；这里我们用上一节的积分语言重新陈述它们。定义域 $\mathcal X$ 上的概率**密度**（density）是一个总积分等于 $1$ 的非负函数：

<!--en:373ce6f4-->
具有密度 $p$ 的随机变量 $X$ 落入区间 $[a, b]$ 的概率是 $p$ 在该区间上的曲线下面积，即 $P(a\le X\le b)=\int_a^b p(x)\,dx$（:numref:`sec_mdl-random_variables`）。由于密度度量的是单位长度上的概率而非概率本身，其取值可以超过 $1$；例如，$[0,\tfrac12]$ 上的均匀密度在其支撑集上处处等于 $2$。我们的主要贯穿例子是**标准正态**分布 $\mathcal N(0,1)$，其密度 $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ 由 :numref:`sec_mdl-integral_calculus` 中的高斯积分归一化。

<!--en:d0ccdf79-->
**期望**（expectation）计算 $X$ 或函数 $g(X)$ 的加权平均，以每个结果的概率密度作为权重：

<!--en:8826562a-->
只要积分绝对收敛，即 $\int_{\mathcal X}|g(x)|\,p(x)\,dx<\infty$，期望 $\mathbb{E}[g(X)]$ 就有良好定义。重尾分布可能违背这一条件；例如练习 :exref:`ex_mdl-integral-calculus-heavy-tails` 中的柯西密度就没有有限均值。

<!--en:8228c5e8-->
在深度学习中，期望很少有闭式表达式，且往往处于数千维空间，在网格上做数值求积根本不可行。取而代之，我们从 $p$ 中抽取独立样本 $x_1,\ldots,x_n$ 并构造样本均值 $\frac1n\sum_{i=1}^n g(x_i)$，称为*蒙特卡洛*（Monte Carlo）估计。若单个样本 $g(X)$ 的标准差为 $\sigma$，则无论维度多高，蒙特卡洛均值的均方根误差均为 $\sigma/\sqrt n$（:numref:`subsec_mdl-monte-carlo`）。本节介绍的两种梯度估计器都是这种形式的蒙特卡洛均值。由于两者都是同一个真实梯度的无偏估计，它们仅在单样本的离散程度上有所不同，因此单样本标准差 $\sigma$ 是比较两者的天然标尺。

<!--en:e20f990a-->
## 积分号下求导

<!--en:1477f52a-->
### 交换求导与积分

<!--en:b5602bf7-->
我们的玩具损失 $\ell(\theta)=\mathbb{E}[X^2]$ 是一个随参数 $\theta$ 变化的积分。一般而言，参数可以在两个地方影响积分：通过积分限——这由微积分基本定理（:numref:`sec_mdl-integral_calculus`）处理——或者通过被积函数本身。

<!--en:56d252b2-->
当积分限固定、仅有被积函数依赖于 $\theta$ 时，我们将导数移入积分号内求导：

<!--en:fdc5a885-->
从几何上看，总面积的变化率等于高度逐点变化率的积分。我们将这种求导与积分的互换称为*交换*（swap）；两种梯度估计器都依赖于它。乍一看这一恒等式似乎人畜无害，因为导数是差商的极限，积分是和的极限，而有限和与差分总是可交换的。但交换两个极限绝非理所当然，而是需要正则性条件。在 $x$ 的有界区间上，$\partial_\theta f$ 关于两个变量的联合连续性即已足够。在无界区域上，我们还需要一个关于 $x$ 的可积函数，在 $\theta$ 附近对所有 $\theta'$ 控制住 $|\partial_\theta f(x,\theta')|$（这是控制收敛定理的直接推论，我们不加证明地引用自 :cite:`Folland.1999`）。对于带有正态密度的贯穿例子 $f(x,\theta)=x^2p_\theta(x)$，这样的控制界总是存在，因为高斯尾部的衰减速度超过任何多项式的增长速度。

<!--en:a40c20bc-->
### Leibniz 法则

<!--en:e93e67ef-->
当积分限也随 $\theta$ 移动时，单纯的交换并不完整，会给出错误答案。Leibniz 法则补上了缺失的边界项：内部变化与扫过的边界直接相加（:numref:`fig_mdl-leibniz-boundary`）。

<!--en:fe9a187b-->
**命题（Leibniz 法则）**。*设对某开区间内的 $\theta$，$f$ 与 $\partial_\theta f$ 在包含 $\{(x,\theta):x\in[a(\theta),b(\theta)]\}$ 的区域上连续，且 $a$ 与 $b$ 可微。则*

<!--en:169bec48-->
**证明**。定义 $H(\alpha,\beta,\theta)=\int_\alpha^\beta f(x,\theta)\,dx$。由微积分基本定理，有 $\partial_\beta H=f(\beta,\theta)$ 与 $\partial_\alpha H=-f(\alpha,\theta)$；而有界区间 $[\alpha,\beta]$ 上的交换给出 $\partial_\theta H=\int_\alpha^\beta\partial_\theta f\,dx$。由于三个偏导数均连续，多元链式法则（:numref:`sec_mdl-chain-rule-graphs`）适用于复合映射 $\theta\mapsto H(a(\theta),b(\theta),\theta)$，并以 $a'(\theta)$、$b'(\theta)$ 与 $1$ 为权重将三项相加。$\blacksquare$

<!--en:c19a50dc-->
![$[0,\theta]$ 上均匀分布例 $f(x,\theta)=x/\theta$ 的 Leibniz 法则。当 $\theta$ 增加 $d\theta$ 时，被积曲线移动至 $f(\cdot,\theta+d\theta)$（虚线；此处下降，阴影区域表示减少的面积），同时右边界向外移动并扫入一条高为 $f(b,\theta)$、宽为 $b'\,d\theta$ 的细条。](../img/mdl-cal-leibniz-boundary.svg)

<!--en:247352ce-->
忽略边界项绝非微小的不精确，它甚至会颠倒导数的符号。假设 $X$ 服从 $[0,\theta]$ 上的均匀分布，在该区间上密度为 $1/\theta$。其均值为 $\mathbb{E}[X]=\int_0^\theta\frac x\theta\,dx=\frac\theta2$，导数为 $+\tfrac12$。如果只对被积函数求导，会得到 $\int_0^\theta-\frac{x}{\theta^2}\,dx=-\tfrac12$，符号完全相反。加上上边界贡献 $f(\theta,\theta)\,b'(\theta)=\frac\theta\theta\cdot1=1$ 才恢复了真实导数 $-\tfrac12+1=+\tfrac12$。只要分布的支撑集依赖于参数，单纯的交换就不成立（练习 :exref:`ex_mdl-integral-calculus-moving-support` 推导了 $\mathbb{E}[X^2]$）。

<!--en:32f61b8d-->
### 对数积分指数

<!--en:0c269f13-->
交换法则还给出了对数求和指数函数的连续对应物。对 $\log\int e^{\theta x}p(x)\,dx$ 应用链式法则与 :eqref:`eq_mdl-diff-under-integral`，得

<!--en:e600e67b-->
右端是 $x$ 在与 $e^{\theta x}p(x)$ 成正比的指数*倾斜*（tilted）密度下的均值。对于标准正态密度，配方 $\theta z-\tfrac12z^2=\tfrac12\theta^2-\tfrac12(z-\theta)^2$ 表明倾斜密度为 $\mathcal N(\theta,1)$，且 $\log\mathbb{E}[e^{\theta Z}]=\theta^2/2$，其导数 $\theta$ 正是倾斜均值。正如对数求和指数函数的梯度是 softmax 向量一样，对数积分指数的梯度是一个期望。我们将在 :numref:`sec_mdl-exponential-family` 中以对数配分函数导数 $A'(\eta)$ 的形式再次遇到这一恒等式。

<!--en:1b3e03ee-->
## 分数函数梯度与路径梯度

<!--en:94ff0dca-->
将交换法则应用于期望损失，得到积分 $\int g(x)\,\partial_\theta p_\theta(x)\,dx$。遗憾的是，我们无法直接通过蒙特卡洛采样估计该积分：$\partial_\theta p_\theta$ 不是概率密度（它既有正值又有负值，且积分为零），因此无法从中抽样。两条简洁的恒等式能将该积分重新改写为可以用样本估计的期望。

<!--en:19b0f589-->
### 分数函数估计器

<!--en:1dc30004-->
设 $p_{\boldsymbol\theta}$ 是由 $\boldsymbol\theta$ 参数化的密度。对 $\log p_{\boldsymbol\theta}(x)$ 应用链式法则得到**对数导数恒等式**（log-derivative identity）：

<!--en:56acc4b3-->
用语言来说，密度的梯度等于密度本身乘以其对数的梯度——这一向量称为**分数**（score）$\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}$。只要交换合法且 $p_{\boldsymbol\theta}$ 的支撑集不随 $\boldsymbol\theta$ 移动，分数的期望为零：$\mathbb{E}[\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\int\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}\int p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}1=\mathbf 0$。$[0,\theta]$ 上的均匀密度展示了为什么固定支撑集至关重要：其分数为 $\partial_\theta\log(1/\theta)=-1/\theta$，期望为 $-1/\theta\ne0$，因为对 $\int_0^\theta p_\theta(x)\,dx=1$ 求导还会多出一个边界项 $p_\theta(\theta)=1/\theta$。分数的零均值性质也是 Fisher 信息的出发点（:numref:`sec_mdl-maximum_likelihood`）。

<!--en:07bc2d7f-->
将 :eqref:`eq_mdl-log-derivative` 乘以不依赖于 $\boldsymbol\theta$ 的函数 $g(x)$ 并积分，得到**分数函数恒等式**（score-function identity）：

<!--en:4a3fd967-->
该恒等式将期望损失的梯度重新变回了 $p_{\boldsymbol\theta}$ 下的期望：每个样本的损失 $g(x)$ 都以 $\boldsymbol\theta$ 提高该样本对数概率的程度为权重。为了用蒙特卡洛方法估计它，我们抽取样本 $x_i\sim p_{\boldsymbol\theta}$ 并对 $g(x_i)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x_i)$ 取平均。在强化学习中，这就是策略梯度方法里的 REINFORCE 估计器（:numref:`sec_policygradient`）:cite:`Williams.1992`。（如果 $g$ 也直接依赖于 $\boldsymbol\theta$，乘积法则只需再添一项 $\mathbb{E}[\nabla_{\boldsymbol\theta}g(X,\boldsymbol\theta)]$。）

<!--en:20003492-->
由于分数均值为零，我们可以从 $g(X)$ 中减去任意常数**基线**（baseline）$b$（与 $x$ 无关）而不引入偏差（:numref:`sec_baselines`）：$\mathbb{E}[(g(X)-b)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\mathbb{E}[g(X)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]$。恰当地选取 $b$ 可以大幅降低估计的方差。

<!--en:973453ba-->
### 路径估计器

<!--en:bccdef04-->
第二条恒等式恢复了样本对 $\boldsymbol\theta$ 的记忆。通常，可以通过对分布不依赖于 $\boldsymbol\theta$ 的辅助噪声变量 $\mathbf z\sim q$ 施加确定性变换 $x=T_{\boldsymbol\theta}(\mathbf z)$ 来生成来自 $p_{\boldsymbol\theta}$ 的样本。例如，正态随机变量 $\mathcal N(\mu,\sigma^2)$ 不过是 $\mu+\sigma z$（其中 $z\sim\mathcal N(0,1)$）。将期望改写为关于 $\mathbf z$ 的积分，便把 $\boldsymbol\theta$ 从密度中彻底移除，于是交换法则给出**路径恒等式**（pathwise identity）：

<!--en:aeefe2e5-->
该估计器不是对密度求导，而是直接穿过样本求导：自动微分沿路径从 $\boldsymbol\theta$ 经由 $T_{\boldsymbol\theta}$ 追踪到 $g$。它常被称为*重参数化技巧*（reparameterization trick），正是变分自编码器穿过高斯隐变量进行反向传播的方式 :cite:`Kingma.Welling.2014,rezende2014stochastic`。这一估计器本身的历史更久：仿真文献早已以路径导数和无穷小扰动导数之名使用它 :cite:`Mohamed.Rosca.Figurnov.ea.2020`。合法使用要求 $T_{\boldsymbol\theta}$ 关于 $\boldsymbol\theta$ 可微、$g$ 沿路径可微（当 $X$ 具有连续密度时，$g$ 为 Lipschitz 连续即足够），并且满足交换所需的可积控制界。注意，即便 $X$ 的支撑集随 $\boldsymbol\theta$ 移动，这里也绝不会出现边界项，因为积分是对密度 $q$ 固定不变的 $\mathbf z$ 进行的。

<!--en:a7c17d2f-->
对 $g$ 的可微性要求绝非可以忽略的技术细节。考虑阶跃函数 $g(x)=\mathbf{1}(x>0)$（对正的 $x$ 取 $1$，否则取 $0$）及 $X=\theta+z$。真实期望 $\mathbb{E}[g(X)]=P(z>-\theta)$ 的导数为 $\varphi(\theta)=e^{-\theta^2/2}/\sqrt{2\pi}$，在 $\theta=1.5$ 处约为 $0.13$。然而路径样本 $\partial_\theta\mathbf{1}(\theta+z>0)$ 在除单点 $z=-\theta$（概率为零的事件）外的每个 $z$ 处均为 $0$，因此路径估计器以概率 $1$ 返回 $0$。相比之下，分数函数样本 $\mathbf{1}(x>0)\,z$ 的期望为 $\int_{-\theta}^\infty z\,\varphi(z)\,dz=\bigl[-\varphi(z)\bigr]_{-\theta}^\infty=\varphi(\theta)$，精确还原了导数。由于分数函数估计器从不穿过 $g$ 或采样步骤求导，它同样适用于不连续损失以及伯努利分布、类别分布等离散分布——在这些情形下根本不存在从 $\boldsymbol\theta$ 到样本的可微路径。

<!--en:083e36f9-->
### 两种估计器的比较

<!--en:1ad6927b-->
现在我们拥有同一个导数的两个无偏估计器，而贯穿全节的例子 $\ell(\theta)=\mathbb{E}[X^2]$（$X=\theta+z$）足够简单，可以手算两者的方差。对于路径估计器，单个样本贡献 $\partial_\theta(\theta+z)^2 = 2X$，其方差为 $\textrm{Var}(2X)=4$。对于分数函数估计器，正态位置族的分数为 $\partial_\theta\log p_\theta(X)=X-\theta=z$，因此单样本贡献 $X^2z$，使用基线 $b$ 时为 $(X^2-b)z$。为求 $X^2z$ 的方差，我们用到标准正态矩 $\mathbb{E}[z^2]=1$、$\mathbb{E}[z^4]=3$ 与 $\mathbb{E}[z^6]=15$，它们均可由 Stein 恒等式 $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$（:numref:`subsec_mdl-integration-by-parts`）导出。由对称性，二阶矩中 $z$ 的所有奇次幂均消失：

<!--en:e07e4c80-->
减去均值的平方 $(2\theta)^2$，留下方差 $\theta^4+14\theta^2+15$。使方差最小的常数基线为 $b^\star=\theta^2+3$，可将方差降至 $8\theta^2+6$（练习 :exref:`ex_mdl-integral-calculus-quartic-estimators`）。在 $\theta=1.5$ 处，三个单样本标准差分别为：路径估计器 $2$，朴素分数函数估计器 $7.18$，带最优基线的分数函数估计器 $4.90$。尽管基线带来了显著改善，但在这个损失上它无法抹平差距，因为对所有 $\theta$ 都有 $8\theta^2+6>4$。

<!--en:ebeef0a1-->
让我们在一次蒙特卡洛仿真中检验全部三个闭式预测。由于路径导数只是 $2x_i$，这里甚至不需要自动微分。如果代数无误，三个样本标准差应落在 $2$、$7.18$ 与 $4.90$ 附近，且每个样本均值应落在真实导数 $3$ 周围若干个标准误 $\mathrm{sd}/\sqrt n$ 之内。

<!--en:e2d6216f-->
在典型运行中，三个均值都在 $3$ 的一两个标准误以内，经验标准差与闭式预测的误差在几个百分点之内。在固定样本预算下，路径估计比朴素分数函数估计精确约 $3.6$ 倍；等价地，朴素分数函数估计器需要大约十三倍的样本才能达到同等精度。

<!--en:725435cb-->
然而，若由此断定路径估计器的方差总是更低，那就错了。考虑振荡损失 $g(x)=\sin(\omega x)$，其期望的真实导数为 $\omega\cos(\omega\theta)e^{-\omega^2/2}$。路径样本 $\omega\cos(\omega X)$ 随频率 $\omega$ 线性放大，标准差接近 $\omega/\sqrt2$；而分数函数样本 $\sin(\omega X)\,z$ 由于 $|\sin|\le1$，其标准差至多为 $\sqrt{\mathbb{E}[z^2]}=1$。每当被积函数剧烈振荡时，即使函数值本身有界，其导数也可能大得惊人。让我们复用刚才抽取的样本，在 $\omega=1$ 与 $\omega=3$ 处比较两个估计器。

<!--en:c418b70d-->
即便在 $\omega=1$ 时，分数函数估计器的离散程度就已更小（约 $0.5$ 对比 $0.7$）；到了 $\omega=3$ 时，它以三倍优势胜出（约 $0.7$ 对比 $2.1$）。两个样本均值均在几个标准误之内与精确导数吻合。

<!--en:c9dee437-->
没有哪一种估计器在所有问题上都占优。路径估计器对 $g$ 求导，因此只要 $g'$ 很大，其方差就会增大；分数函数估计器将 $g$ 与分数相乘，因此只要 $g$ 本身很大，其方差就会增大。在两种情形中，单样本标准差 $\sigma$ 都决定了达到给定精度所需的样本数。由于 $\sigma$ 还取决于我们从中抽样的分布，选择一个使 $\sigma$ 变小的提议分布便直接引出了重要性采样，我们将在 :numref:`sec_mdl-bayesian-computation` 中展开讨论。

<!--en:30ac03ff-->
## 小结

<!--en:d111d520-->
当模型参数控制样本的分布时，必须先将期望损失的梯度改写为期望形式，才能用蒙特卡洛采样进行估计。两种改写方式都将导数移入积分号内，这一步需要可积控制界，且在积分限随参数移动时还需加上 Leibniz 法则的边界项。分数函数恒等式对对数密度求导；它适用于任意损失 $g$ 与离散随机变量，尽管其样本量级随 $g$ 的大小变化，在缺乏良好基线时噪声可能较大。路径恒等式穿过重参数化后的样本求导；它要求 $g$ 可微，且常常（但并非总是）能获得低得多的方差。由于两种估计器的均方根误差均为 $\sigma/\sqrt n$（:numref:`subsec_mdl-monte-carlo`），单样本标准差 $\sigma$ 决定了在给定问题上哪一种更为合适。

<!--en:2294243a-->
## 练习

<!--en:dff04ff2-->
1. **移动的支撑集**。设 $X$ 服从 $[0,\theta]$（$\theta>0$）上的均匀分布，于是 $\ell(\theta)=\mathbb{E}[X^2]=\int_0^\theta \tfrac{x^2}{\theta}\,dx=\tfrac{\theta^2}{3}$，且 $\ell'(\theta)=\tfrac{2\theta}{3}$。
    1. 用 Leibniz 法则 :eqref:`eq_mdl-leibniz` 对 $\ell$ 求导。朴素交换 :eqref:`eq_mdl-diff-under-integral` 产生了结果的哪一部分，又漏掉了哪一部分？
    1. 在支撑集上，$\log p_\theta(x)=-\log\theta$。计算 :eqref:`eq_mdl-score-function-gradient` 中分数函数估计器 $X^2\,\partial_\theta\log p_\theta(X)$ 的期望。再设 $g$ 在 $[0,\infty)$ 上连续，证明 $g(X)\,\partial_\theta\log p_\theta(X)$ 的均值等于将朴素交换 :eqref:`eq_mdl-diff-under-integral` 应用于 $\mathbb{E}[g(X)]=\int_0^\theta g(x)\,p_\theta(x)\,dx$ 的结果。作为 $\frac{d}{d\theta}\mathbb{E}[g(X)]$ 的估计，它以 $g(\theta)$ 和 $\theta$ 表示的偏差是多少？
    1. 写作 $X=\theta U$（$U$ 服从 $[0,1]$ 上的均匀分布），并计算 :eqref:`eq_mdl-pathwise-gradient` 中路径估计器的期望。尽管 $X$ 的支撑集随 $\theta$ 移动，为什么它不需要边界项？
   :exlabel:`ex_mdl-integral-calculus-moving-support`

<!--en:65cfcb7c-->
1. [code] **四次损失的估计器方差**。● 设 $X\sim\mathcal N(\theta,1)$，写作 $X=\theta+z$，并令 $s(X)=\partial_\theta\log p_\theta(X)=z$ 为分数。
    1. 取 $g(X)=X^4$，于是 $\frac{d}{d\theta}\mathbb{E}[X^4]=4\theta^3+12\theta$。分别由 :eqref:`eq_mdl-pathwise-gradient` 推导单样本路径估计器，由 :eqref:`eq_mdl-score-function-gradient` 推导单样本分数函数估计器。利用练习 :exref:`ex_mdl-integral-calculus-gaussian-normalizers` (b) 的恒等式证明两者的均值均为 $4\theta^3+12\theta$。
    1. 对常数基线 $b$，证明 $(g(X)-b)\,s(X)$ 的方差在 $b^\star=\mathbb{E}[g(X)s(X)^2]/\mathbb{E}[s(X)^2]$ 处最小。对 $g(X)=X^2$ 证明 $b^\star=\theta^2+3$，并利用 $\mathbb{E}[z^2]=1$、$\mathbb{E}[z^4]=3$ 与 $\mathbb{E}[z^6]=15$ 推导出正文引用的三个方差 $4$、$\theta^4+14\theta^2+15$ 和 $8\theta^2+6$。
    1. 计算 $g(X)=X^4$ 时的 $b^\star$。在 $\theta\in\{0,1,2\}$ 处用 $10^6$ 个样本估计路径估计器、分数函数估计器以及带基线分数函数估计器的标准差。在哪个 $\theta$ 处基线的收益最大？它能抹平与路径估计器的差距吗？从 $g'$ 与 $g$ 的大小解释它们的排序。
    1. 在 $\theta=1.5$ 处取 $g(x)=\mathbf{1}(x>0)$。正文指出路径估计器对几乎所有样本都返回 $0$，而分数函数估计器 $\mathbf{1}(x>0)\,z$ 具有正确均值 $\varphi(\theta)=0.1295$。通过仿真验证两者。
   :exlabel:`ex_mdl-integral-calculus-quartic-estimators`

<!--en:912fec6b-->
1. [extended] **穿过抛硬币求梯度**。●● 当 $x$ 是离散选择时，不存在从 $\theta$ 到样本的可微路径，因此路径估计器不存在。Gumbel-softmax 等连续松弛 :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` 构造了一个可微代理，而直通估计器（straight-through estimator）:cite:`Bengio.Leonard.Courville.2013` 在前向传播中使用硬样本、在反向传播中使用代理；两者对于原目标都是有偏的。本题度量这种偏差。:citet:`Tucker.Mnih.Maddison.ea.2017` 在一个玩具问题上展示了这一点：单个伯努利变量 $b\in\{0,1\}$ 对 logit $\theta$ 满足 $P(b=1)=\sigma(\theta)$，目标为 $\ell(\theta)=\mathbb{E}[(b-t)^2]$（目标值 $t=0.45$）。设 $U$ 服从 $(0,1)$ 上的均匀分布，令 $\zeta=\log U-\log(1-U)$，并对温度 $\tau>0$ 令 $z=\sigma\bigl((\theta+\zeta)/\tau\bigr)$（Gumbel-softmax 松弛的二分类情形）。
    1. 以闭式计算 $\ell(\theta)$ 与 $\ell'(\theta)$。哪个概率 $\sigma(\theta)$ 最小化 $\ell$？有限的 $\theta$ 能取到它吗？
    1. 证明对任意 $\tau$，$b=\mathbf{1}(z>\tfrac12)$ 都满足 $P(b=1)=\sigma(\theta)$。
    1. 实现 $\ell'(\theta)$ 的三个单样本估计器：带基线 $\ell(\theta)$ 的 REINFORCE :eqref:`eq_mdl-score-function-gradient`；松弛估计器 $\frac{d}{d\theta}(z-t)^2$；以及在损失中使用硬样本、在导数中使用松弛样本的直通估计器 $2(b-t)\frac{dz}{d\theta}$。在 $\theta\in\{-2,0,2\}$ 与 $\tau\in\{1,0.5,0.1\}$ 上制表对比各估计器的均值、标准差与 $\ell'(\theta)$。各估计器的偏差如何依赖于 $\theta$ 与 $\tau$？
    1. 在每个 $\tau$ 下，分别用 REINFORCE、松弛估计器与直通估计器从 $\theta=0$ 出发以步长 $1$ 对 $\theta$ 运行 $5000$ 步随机梯度下降（将 REINFORCE 基线替换为过去损失的指数移动平均）。绘制每次运行中 $\ell(\theta)$ 的变化曲线。对 $U$ 做数值求积计算松弛目标 $R_\tau(\theta)=\mathbb{E}[(z-t)^2]$，并将其极小值点与松弛运行收敛到的 $\theta$ 值对比。降低 $\tau$ 如何在松弛估计器的偏差与方差之间权衡？
   :exlabel:`ex_mdl-integral-calculus-coin-flip`

<!--en:bc62d015-->
[讨论](https://d2l.discourse.group/t/36878)

<!--en:bc41bda6-->
期望及其梯度<br>**积分号下求导 · Leibniz 法则 · 分数函数（REINFORCE）· 路径重参数化 · 方差权衡**

<!--en:7bf6c776-->
::: {.slide title="当参数控制采样分布时"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:ddd904f1-->
- **参数化采样出现在何处**：VAE 采样隐编码 $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}_{\boldsymbol{\theta}}, \operatorname{diag}(\boldsymbol{\sigma}_{\boldsymbol{\theta}}^2))$，强化学习策略采样动作 $a \sim \pi_{\boldsymbol{\theta}}(a \mid s)$。

<!--en:d5c84a15-->
- **截断计算图的障碍**：原始样本 $x_i \sim p_{\boldsymbol{\theta}}$ 只是一个数字，没有连接它与 $\boldsymbol{\theta}$ 的计算图。

<!--en:c2bd7d0a-->
- **贯穿基准**：对 $X \sim \mathcal{N}(\theta, 1)$ 与 $\ell(\theta) = \mathbb{E}[X^2] = \theta^2 + 1$，在 $\theta = 1.5$ 处的真实斜率为 $\ell'(1.5) = 2\theta = 3$。

<!--en:9d932056-->
::: {.slide title="作为积分的期望与蒙特卡洛误差"}

<!--en:c645f0a9-->
[基础]{.kicker}

<!--en:57ff7198-->
- **作为积分的期望**：$\mathbb{E}_{X \sim p}[g(X)] = \int_{\mathcal{X}} g(x)p(x)\,dx$，用 $\hat{\mu}_n = \frac{1}{n}\sum_{i=1}^n g(x_i)$ 近似。

<!--en:e33e26cd-->
- **维度无关的 RMSE（$\sigma/\sqrt{n}$）**：无论维度 $d$ 多高，均方根误差均按 $\sigma/\sqrt{n}$ 标度。

<!--en:b0ca989b-->
- **衡量标尺**：任何无偏梯度估计器的样本效率都由其单样本标准差 $\sigma$ 决定。

<!--en:7ecd8cca-->
::: {.slide title="积分号下求导：交换法则"}

<!--en:cd018cc7-->
[交换极限]{.kicker}

<!--en:cf13888c-->
- **内部交换**：在固定支撑集 $\mathcal{X}$ 上，$\frac{d}{d\theta}\int_{\mathcal{X}} f(x, \theta)\,dx = \int_{\mathcal{X}} \frac{\partial f}{\partial\theta}(x, \theta)\,dx$。

<!--en:2a64fffd-->
- **正则性条件**：有界区间 $[a, b]$ 上需要 $\partial_\theta f$ 联合连续；无界 $\mathbb{R}$ 上还需可积控制界 $|\partial_\theta f(x, \theta')| \le M(x)$（高斯尾部满足）。

<!--en:a816b28d-->
::: {.slide title="对数积分指数与指数族倾斜"}

<!--en:995312ec-->
[连续 Softmax]{.kicker}

<!--en:30a12eb6-->
- **对数配分函数导数**：通过交换法则对 $\log\int e^{\theta x}p(x)\,dx$ 求导，得到倾斜分布 $\tilde{p}_\theta(x) \propto e^{\theta x}p(x)$ 下的期望 $\mathbb{E}_{X \sim \tilde{p}_\theta}[X]$。

<!--en:e84b7451-->
- **标准正态检验**：对 $Z \sim \mathcal{N}(0, 1)$，$\log\mathbb{E}[e^{\theta Z}] = \tfrac{1}{2}\theta^2$ 的导数为 $\theta$，与 $\tilde{p}_\theta = \mathcal{N}(\theta, 1)$ 的均值吻合。

<!--en:d1c13cdb-->
::: {.slide title="Leibniz 法则：移动的积分边界"}

<!--en:9f17d24d-->
[移动支撑集]{.kicker}

<!--en:8e640428-->
- **内部变化 + 扫过的边界**：当 $a(\theta)$ 与 $b(\theta)$ 随 $\theta$ 移动时，总面积同时因被积顶面竖直移动（$\int_a^b \partial_\theta f\,dx$）和端点水平扫过（$f(b,\theta)b' - f(a,\theta)a'$）而改变。

<!--en:1ebebf63-->
- **经由多元链式法则的证明（§{sec_mdl-chain-rule-graphs}）**：设 $H(\alpha, \beta, \theta) = \int_\alpha^\beta f(x, \theta)\,dx$。由微积分基本定理得 $\partial_\beta H = f(\beta, \theta)$、$\partial_\alpha H = -f(\alpha, \theta)$，有界交换得 $\partial_\theta H = \int_\alpha^\beta \partial_\theta f\,dx$。计算 $\frac{d}{d\theta}H(a(\theta), b(\theta), \theta)$ 即将三条路径乘积相加。

<!--en:dc8fa72c-->
::: {.slide title="为何忽略边界项会颠倒符号"}

<!--en:66bdb56c-->
[移动支撑集陷阱]{.kicker}

<!--en:d003adf3-->
- **Uniform$(0, \theta)$ 的均值**：$\mathbb{E}[X] = \int_0^\theta \frac{x}{\theta}\,dx = \frac{\theta}{2}$ 的真实导数为 $+\frac{1}{2}$。

<!--en:be336091-->
- **朴素交换给出错误符号**：仅在积分号内求导得到 $\int_0^\theta -\frac{x}{\theta^2}\,dx = -\frac{1}{2}$。

<!--en:31bec4da-->
- **Leibniz 边界项**：加上右边界扫过项 $f(\theta, \theta)b'(\theta) = 1 \cdot 1 = +1$，恢复 $-\frac{1}{2} + 1 = +\frac{1}{2}$。

<!--en:fd48abe7-->
::: {.slide title="为何无法直接对密度导数采样"}

<!--en:c0dd27ee-->
[蒙特卡洛障碍]{.kicker}

<!--en:ba7c2eb4-->
- **$\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)$ 不是密度**：在 $\int g(x)\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)\,dx$ 中，$\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}$ 会取负值且积分为 $\mathbf{0}$。

<!--en:053f5925-->
- **回到期望的两条出路**：
  1. *分数函数*：同乘同除以 $p_{\boldsymbol{\theta}}(x)$（引出 $\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$）。
  2. *路径法*：作变量替换 $X = T_{\boldsymbol{\theta}}(\mathbf{z})$，其中 $\mathbf{z} \sim q(\mathbf{z})$。

<!--en:7e2b12f1-->
::: {.slide title="对数导数技巧与分数函数"}

<!--en:72fb7940-->
[分数函数恒等式]{.kicker}

<!--en:7a4b0e9f-->
- **REINFORCE 恒等式**：利用 $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}}\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$ 得 $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)]$。

<!--en:9189fde2-->
- **零均值分数**：在固定支撑集上，$\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$（对 $\mathcal{N}(\theta, 1)$，$s_\theta(X) = X - \theta = Z$）。

<!--en:45f7cbbd-->
- **通用性**：从不对 $g(x)$ 求导，因此适用于离散动作与黑盒奖励。

<!--en:b6c73342-->
::: {.slide title="经由控制变量基线降低方差"}

<!--en:f3d2f84c-->
[减去基线]{.kicker}

<!--en:18cf286f-->
- **无偏减去基线**：由于 $\mathbb{E}[s_\theta(X)] = 0$，对任意常数 $b$ 将 $g(X)$ 替换为 $g(X) - b$ 都不改变均值。

<!--en:25e62144-->
- **最优常数基线**：$b^\star = \frac{\mathbb{E}[g(X)s_\theta(X)^2]}{\mathbb{E}[s_\theta(X)^2]}$（对 $g(X) = X^2$，$= \theta^2 + 3$），将方差从 $O(\theta^4)$ 降至 $8\theta^2 + 6 = O(\theta^2)$。

<!--en:137c921f-->
::: {.slide title="路径（重参数化）估计器"}

<!--en:73f03067-->
[穿过样本求导]{.kicker}

<!--en:a38b4a2f-->
- **重参数化（$X = T_{\boldsymbol{\theta}}(\mathbf{z})$，$\mathbf{z} \sim q$）**：变量替换为不含参数的噪声 $\mathbf{z}$，得 $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z} \sim q}[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))]$。

<!--en:cb4c414d-->
- **直接穿过 $g$ 应用链式法则**：对 $\mathbf{x} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z}$，反向传播直接以低方差对 $g(\boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z})$ 求导。

<!--en:43e28602-->
::: {.slide title="路径法何时失效：阶跃损失与离散选择"}

<!--en:ff8d5f64-->
[可微性边界]{.kicker}

<!--en:acea94ab-->
- **$\theta = 1.5$ 处的阶跃损失 $g(x) = \mathbf{1}(x > 0)$**：$\Phi(\theta)$ 的真实导数为 $\varphi(1.5) \approx 0.1295$。

<!--en:be87e9a8-->
- **路径法几乎必然返回 $0$**：阶跃函数 $\theta \mapsto \mathbf{1}(\theta + z > 0)$ 除零概率跳变点 $z = -\theta$ 外处处平坦。

<!--en:9012c708-->
- **分数函数成功**：$\mathbb{E}[\mathbf{1}(\theta + Z > 0)Z] = \varphi(\theta) \approx 0.1295$。

<!--en:e220ec5d-->
::: {.slide title="E[X²] 上的解析方差对比"}

<!--en:e8a496ed-->
[精确矩计算]{.kicker}

<!--en:4f532f01-->
- **$\ell(\theta) = \mathbb{E}[X^2]$ 在 $\theta = 1.5$ 处的精确方差**：
  - *路径法（$2X$）*：$\operatorname{Var} = 4 \implies \sigma = 2.000$。
  - *分数函数 + 基线（$b^\star = \theta^2+3$）*：$\operatorname{Var} = 8\theta^2+6 \implies \sigma = 4.899$。
  - *朴素 REINFORCE（$X^2 Z$）*：$\operatorname{Var} = \theta^4+14\theta^2+15 \implies \sigma = 7.181$（方差高出 $12.9\times$）。

<!--en:86fef3fb-->
::: {.slide title="蒙特卡洛验证：路径法对比 REINFORCE"}

<!--en:a55ebaca-->
[经验基准]{.kicker}

<!--en:026d42ef-->
在 $\theta = 1.5$ 处抽取 $n = 200{,}000$ 个样本，证实三种估计器对 $\ell'(1.5) = 3.0000$ 均无偏，并复现了精确理论标准差 $2.000$、$7.181$ 与 $4.899$：

<!--en:038e4738-->
::: {.slide title="分数函数何时胜过路径法：剧烈振荡的损失"}

<!--en:a0923fa5-->
[高频情形]{.kicker}

<!--en:bdacecc5-->
路径估计器的方差是否总是低于分数函数估计器？**不是**。考虑振荡损失 $g(x) = \sin(\omega x)$，其满足 $\frac{d}{d\theta}\mathbb{E}[\sin(\omega X)] = \omega\cos(\omega\theta)e^{-\omega^2/2}$：

<!--en:164bbae1-->
- **路径法方差按 $|g'|^2 = O(\omega^2)$ 标度**：单个路径样本为 $\omega\cos(\omega X)$，其标准差随频率线性增长，为 $\approx \omega/\sqrt{2}$。

<!--en:6e3c9384-->
- **分数函数方差受 $|g|^2 \le 1$ 所界**：单个分数样本为 $\sin(\omega X)\,Z$；由于 $|\sin(\omega X)| \le 1$，无论 $\omega$ 多大，其二阶矩至多为 $\mathbb{E}[Z^2] = 1$。

<!--en:2376a307-->
::: {.slide title="决策指南：选择梯度估计器"}

<!--en:5d233c39-->
[设计权衡]{.kicker}

<!--en:0498280d-->
| 性质 / 要求 | 分数函数（REINFORCE） | 路径法（重参数化） | 松弛 / 直通（如 Gumbel-Softmax） |

<!--en:e17bf90c-->
| **核心公式** | $g(X)\,\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)$ | $\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))$ $= \mathbf{J}_{T}^\top \nabla_x g$ | 对光滑代理 $z_\tau = \sigma((\theta+\zeta)/\tau)$ 求导 |

<!--en:f363d4a4-->
| **是否需要 $g$ 可微** | **否**（适用于阶跃与黑盒奖励） | **是**（$g$ 必须可微/Lipschitz 连续） | **是**（代理损失必须可微） |

<!--en:7d373e79-->
| **是否支持离散 $X$** | **是**（伯努利、类别动作） | **否**（无连续路径 $T_{\boldsymbol{\theta}}(\mathbf{z})$） | **是**（在温度 $\tau$ 下近似离散选择） |

<!--en:3c989dd4-->
| **偏差** | **无偏**（固定支撑集上） | **无偏**（对光滑 $g$） | **有偏**（$\tau \to 0$ 时偏差缩小，方差爆炸） |

<!--en:30aea8c3-->
| **单样本方差** | 按 $\|g(X)\|^2$ 标度（需要基线 $b$） | 按 $\|\nabla_x g(X)\|^2$ 标度（光滑 $g$ 时较低） | 由温度 $\tau$ 控制（偏差–方差权衡） |

<!--en:62658bfe-->
::: {.slide title="概念检验：对期望求导"}

<!--en:b6d9a92f-->
[检验理解]{.kicker}

<!--en:02d1b095-->
思考以下关于 Leibniz 法则、分数函数与路径估计器的三个问题：

<!--en:14ca7ad6-->
1. **移动支撑集偏差**：对 $X \sim \mathrm{Uniform}(0, \theta)$（$[0, \theta]$ 上密度 $p_\theta(x) = 1/\theta$），分数为 $\partial_\theta \log(1/\theta) = -1/\theta$。对于 $\ell(\theta) = \mathbb{E}[X^2] = \theta^2/3$，分数函数估计器 $X^2 \partial_\theta \log p_\theta(X)$ 的期望是多少？它为何漏掉了 $\ell'(\theta) = 2\theta/3$？

<!--en:fae67e1c-->
2. **重参数化 Uniform$(0, \theta)$**：如何用 $U \sim \mathrm{Uniform}(0, 1)$ 重参数化 $X \sim \mathrm{Uniform}(0, \theta)$，使路径估计器无需边界项就能给出精确无偏导数 $\ell'(\theta) = 2\theta/3$？

<!--en:5999e77b-->
3. **高维方差比较**：若 $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\theta}, \mathbf{I}_d)$ 且 $g(\mathbf{x}) = \|\mathbf{x}\|_2^2$，进入 REINFORCE 的 $g(\mathbf{X})$ 与进入路径法的 $\nabla_{\mathbf{x}} g(\mathbf{X}) = 2\mathbf{X}$ 各自的量级如何随维度 $d$ 标度？

<!--en:b908ffa6-->
::: {.slide title="概念检验：对期望求导（续）"}

<!--en:b6d9a92f-2-->
[检验理解]{.kicker}

<!--en:557b98b6-->
**解答**：

<!--en:9f92ab87-->
1. $\mathbb{E}[X^2(-1/\theta)] = -\frac{1}{\theta}\frac{\theta^2}{3} = -\frac{\theta}{3}$——它等于朴素内部交换 $\int_0^\theta x^2 \partial_\theta(1/\theta)\,dx$，漏掉了 Leibniz 上边界项 $f(\theta, \theta)b'(\theta) = \theta^2(1/\theta)(1) = +\theta$（$-\frac{\theta}{3} + \theta = +\frac{2\theta}{3}$）。

<!--en:06a74c08-->
2. 在固定支撑集 $U \in [0, 1]$ 上写作 $X = T_\theta(U) = \theta U$：路径估计器为 $\partial_\theta(\theta U)^2 = 2\theta U^2$，其期望为 $2\theta\mathbb{E}[U^2] = 2\theta(\tfrac{1}{3}) = \frac{2\theta}{3}$。

<!--en:0bc27b7f-->
3. 标量损失 $g(\mathbf{X}) = \sum_{j=1}^d X_j^2 = O(d)$ 乘到分数向量的全部 $d$ 个坐标上，使 REINFORCE 方差按 $O(d^2)$（加基线后按 $O(d)$）增长；而路径法对第 $k$ 个坐标的导数仅为 $2X_k$，方差为与 $d$ 无关的 $O(1)$。

<!--en:f477f248-->
::: {.slide title="小结：期望梯度工具箱"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:b61503d9-->
| 法则 / 估计器 | 数学恒等式 | 条件与方差性质 |

<!--en:ed8ed366-->
| **内部交换** | $\frac{d}{d\theta}\int f(x,\theta)\,dx = \int \frac{\partial f}{\partial \theta}(x,\theta)\,dx$ | 固定积分限；$\partial_\theta f$ 连续 + 可积控制界 |

<!--en:03bb6f7f-->
| **Leibniz 边界法则** | $\frac{d}{d\theta}\int_{a(\theta)}^{b(\theta)} f\,dx = \int_a^b \partial_\theta f\,dx + f(b,\theta)b' - f(a,\theta)a'$ | 积分限或支撑集随 $\theta$ 移动时必须使用 |

<!--en:165e5227-->
| **对数积分指数** | $\frac{d}{d\theta}\log\int e^{\theta x}p(x)\,dx = \mathbb{E}_{\tilde{p}_\theta}[X]$（$\tilde{p}_\theta \propto e^{\theta x}p$） | $\nabla\operatorname{LSE}(\mathbf{z}) = \operatorname{softmax}(\mathbf{z})$ 的连续对应 |

<!--en:e8962950-->
| **分数函数（REINFORCE）** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}\bigl[(g(X)-b)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)\bigr]$ | 适用于不连续 $g$ 与离散 $X$；方差按 $\|g-b\|^2$ 标度 |

<!--en:0fd2db34-->
| **最优基线 $b^\star$** | $b^\star = \mathbb{E}[g(X)s_\theta(X)^2] / \mathbb{E}[s_\theta(X)^2]$ | 因固定支撑集上 $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ 而无偏 |

<!--en:763f7804-->
| **路径法（重参数化）** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z}\sim q}\bigl[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))\bigr]$ | 需光滑 $g$ 与连续 $X = T_{\boldsymbol{\theta}}(\mathbf{z})$；方差按 $\|\nabla g\|^2$ 标度 |
