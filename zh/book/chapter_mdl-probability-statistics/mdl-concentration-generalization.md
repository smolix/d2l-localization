<!--en:55ea9050-->
# 集中不等式

<!--en:007949ca-->
每当我们报告模型的测试准确率时，报告的都是在有限样本上测得的结果。在 :numref:`sec_mdl-statistics` 中，我们借助中心极限定理为该测量值附上了误差棒 $\pm1.96\,\hat\sigma/\sqrt n$。这种高斯近似使用方便且往往颇为准确，但它仅在 $n\to\infty$ 的极限下才精确，而且依赖于代入估计出的标准差 $\hat\sigma$。更早之前，在 :numref:`sec_mdl-random_variables` 中，我们见过一个在任意有限 $n$ 下无需近似即可成立的界——Chebyshev 不等式，但它却宽松得令人沮丧。由此产生了一个自然的问题：如果我们希望得到的保证在现有样本量下严格成立，且即便要求它几乎从不失效时依然实用，那么测试集误差最多可能偏离真值多远？

<!--en:f30d535d-->
为了让这一差距更具体，假设一个分类器在 10,000 张测试图像上犯了 830 次错误，观测到的错误率为 8.3%。Chebyshev 不等式指出，$n$ 次独立抽样的均值偏离期望 $t$ 或更多的概率不超过 $\sigma^2/(nt^2)$。由于 0/1 结果的方差至多为 $\sigma^2\leq\tfrac14$，Chebyshev 保证在 95% 置信度下，真实错误率落在 8.3% 的 $\pm2.2\%$ 范围内。这已经比高斯区间更宽；更糟糕的是，一旦要求高可靠性，它就会彻底失效：若要求保证的失败概率仅为百万分之一，Chebyshev 给出的答案是 $\pm500\%$，毫无信息量。然而，0/1 结果的均值大幅偏离期望的真实概率随 $n$ 呈*指数*衰减，而非按 $1/n$ 衰减。能够捕捉这种指数衰减的界在 95% 置信度下给出 $\pm1.4\%$，在百万分之一失败率下给出 $\pm2.7\%$。

<!--en:5d0fd0fb-->
这些更紧界背后的核心技巧出奇地简单：不要把 Markov 不等式直接用于均值本身，而是用于它的指数函数，从而把独立项之和转化为乘积。Sergei Bernstein 在 20 世纪 20 年代发展了这类界，Herman Chernoff 于 1952 年用这种方法衡量统计检验达到可靠性的速度，而 Wassily Hoeffding 则在 1963 年给出了如今遍布机器学习领域的简洁形式 :cite:`Hoeffding.1963`。

<!--en:032028a3-->
实践者为何会需要失败率低至百万分之一的保证？在实践中，我们很少只评估一个模型：学习算法会比较许多候选模型并保留最优者。要保证其中*没有一个*是碰巧表现出色，就需要每个候选模型都有极小的失败概率，而只有指数级收缩的尾部才能在现实样本量下负担得起这种保证——这一主题将在 :numref:`sec_mdl-generalization-bounds` 中全面展开。在本节中，我们首先使用指数尾部界为目标精度确定测试集规模，然后将完全相同的工具应用于 $\mathbb{R}^d$ 中随机向量的各个坐标，揭示两条令人惊叹的几何事实：$\mathbb{R}^{784}$ 中的标准高斯向量其长度几乎总在 28 的几个百分点以内，而且两个独立随机方向几乎正交。这两条事实共同支撑着神经网络初始化与高维嵌入。

<!--en:a6ba4e13-->
本节有三个结果值得牢记：Chernoff 方法 :eqref:`eq_mdl-chernoff`、Hoeffding 置信区间 :eqref:`eq_mdl-hoeffding-interval`，以及欧几里得范数集中性 :eqref:`eq_mdl-norm-concentration`。

<!--en:b33a5b84-->
## 指数尾部界

<!--en:807af3c1-->
高斯置信区间之所以窄，是因为高斯尾部按 $e^{-z^2/2}$ 衰减——这一速率继承自中心极限定理，因而只在 $n$ 趋于无穷的极限下才得到保证。我们希望将同样迅速的衰减速率与对任意有限样本量都成立的严格保证结合起来。在构造这样的界之前，先看看 Chebyshev 不等式究竟离真值有多远。

<!--en:7e9d791b-->
### Chebyshev 速率

<!--en:5218419a-->
Chebyshev 界无非是将 Markov 不等式（:numref:`sec_mdl-random_variables`）应用于平方偏差。考虑 $n$ 次独立抽样的样本均值 $\bar X$，每次抽样的均值为 $\mu$、有限方差为 $\sigma^2$。由于期望平方偏差为 $\mathbb{E}[(\bar X-\mu)^2]=\textrm{Var}(\bar X)=\sigma^2/n$，Markov 不等式给出

<!--en:cf6871db-->
此处偏离概率仅按 $1/n$ 缩小。在固定偏差 $t$ 下，要把失败概率从 $1$ 压低到 $10^{-6}$，我们必须将样本量扩大一百万倍。

<!--en:fa242b33-->
真实的偏离概率究竟有多小？能够精确计算它的最简单情形是均匀硬币。设 $\hat p$ 表示 $n$ 次独立抛掷中正面的比例，求 $\hat p$ 偏离 $\tfrac12$ 达到 $t=0.1$ 或以上的概率。每次抛掷的方差为 $\tfrac14$，因此 Chebyshev 界为 $0.25/(0.01\,n)=25/n$。精确概率是若干二项概率之和，我们在对数空间中计算它，以免 $n=5{,}000$ 时下溢为零。

<!--en:92f4ff83-->
在 $n=1{,}000$ 时，Chebyshev 允许每四十次实验出现一次偏离。在查看下表前，不妨先猜一猜这种偏离实际上多久才会发生一次。

<!--en:8384497e-->
在 $n=10$ 时，精确尾概率为 $0.75$，而界值 $2.5$ 毫无意义。在 $n=100$ 时，界值降至 $0.25$，大约是精确值 $0.057$ 的四倍。此后两条曲线急剧分道扬镳。到 $n=1{,}000$ 时，精确尾概率已跌至 $2.7\times10^{-10}$，而 Chebyshev 仍允许 $0.025$，大了整整八个数量级；到 $n=5{,}000$ 时，差距更是扩大到了四十二个数量级。$n$ 每增加十倍，Chebyshev 界仅仅除以十；而每多抛一百次硬币，精确尾概率就会减少固定数量的小数位：在对数坐标下，它沿着一条直线笔直下降。

<!--en:6a2cf2c9-->
遗憾的是，如果不对分布做更多假设，Chebyshev 界无法再收紧。正如我们在 :numref:`sec_mdl-random_variables` 中看到的，对于支撑在三个点上的分布，该不等式取等号，因此任何只依赖均值和方差的界在一般情形下都无法超越它。然而，抛硬币拥有的结构远不止两个有限矩：它的取值是有界的，这使得它的所有高阶矩同样保持很小。为了同时利用所有阶矩，我们转向矩母函数。

<!--en:964149b6-->
### Chernoff 方法

<!--en:759d4665-->
要理解如何利用高阶矩，先观察 Markov 不等式与 Chebyshev 不等式的共同点。假设函数 $g$ 处处位于示性函数 $\mathbf 1\{x\geq t\}$ 之上，即它是示性函数的*控制函数*（majorant）。取期望立即得到 $P(X\geq t)=\mathbb{E}[\mathbf 1\{X\geq t\}]\leq\mathbb{E}[g(X)]$。Markov 不等式对非负 $X$ 选用线性控制函数 $g(x)=x/t$，而 Chebyshev 不等式选用二次函数 $g(x)=(x/t)^2$（作用于中心化偏差 $X-\mu$）。现在注意，对任意 $\lambda>0$，指数函数 $e^{\lambda(x-t)}$ 在整条实轴上也位于示性函数之上。:numref:`fig_mdl-conc-majorants` 的图 (a) 对比了非负 $X$ 下的这三种控制函数。既然界就是 $g(X)$ 的平均值，决定其紧致程度的关键就在于：$g$ 在 $X$ 概率质量实际集中的区域里能保持多小。

<!--en:187c8f2f-->
![尾部界是位于示性函数之上的函数的期望。(a) 对于阈值 $t=2$，示性函数 $\mathbf{1}\{x\geq t\}$（黑色）及其上方的三个函数：Markov 的 $x/t$、Chebyshev 的 $(x/t)^2$ 和取 $\lambda=1.5$ 时的 Chernoff 函数 $e^{\lambda(x-t)}$。阴影隆起标出 $X$ 概率质量的所在位置；每个界都是相应函数在该质量下的平均值，增大 $\lambda$ 会使指数函数在该区域变得极小。(b) $n=100$ 枚均匀硬币均值在 $t=0.1$ 处的 Chernoff 指数 $-\lambda nt+n\lambda^2/8$。任意 $\lambda>0$ 都给出有效上界；最优值位于抛物线最低点 $\lambda=4t$ 处，界为 $e^{-2}$。](../img/mdl-prob-conc-majorants.svg)

<!--en:f86ac4d1-->
这一指数函数的期望有一个标准名称：$X$ 的*矩母函数*（moment generating function，MGF）定义为 $\mathbb{E}[e^{\lambda X}]$，在期望有限的范围内视为 $\lambda$ 的函数。对于中心化到零的均匀硬币 $Z\in\{-\tfrac12,\tfrac12\}$，它就是 $\tfrac12(e^{\lambda/2}+e^{-\lambda/2})=\cosh(\lambda/2)$。只要 $X$ 有界，MGF 对一切 $\lambda$ 都有限；但如果右尾仅呈多项式衰减（如 Student-$t$ 变量），则对一切 $\lambda>0$ 其 MGF 都为无穷大，此时下文介绍的指数方法不再适用。

<!--en:d407409d-->
对非负随机变量 $e^{\lambda X}$ 应用 Markov 不等式，一行就能得到该界。因为当 $\lambda>0$ 时 $x\mapsto e^{\lambda x}$ 严格递增，事件 $\{X\geq t\}$ 与 $\{e^{\lambda X}\geq e^{\lambda t}\}$ 完全相同，于是

<!--en:ac5d0580-->
每个 $\lambda>0$ 都给出一个有效上界；取下确界只是保留其中最紧的一个。这个两步法就是 *Chernoff 方法*。

<!--en:e8e3cfd0-->
指数函数之所以是恰当的控制函数，还有第二个同样具有决定性的原因。当 $S=X_1+\cdots+X_n$ 是独立随机变量之和时，$e^{\lambda S}=\prod_{i=1}^n e^{\lambda X_i}$ 变成独立因子的乘积，而独立变量乘积的期望等于各自期望的乘积：

<!--en:fe91d47f-->
由此，和的矩母函数分解为各项 MGF 的乘积，Chernoff 界的对数随之拆成 $n$ 项之和，随 $n$ 呈线性缩放。没有任何多项式控制函数具备这一性质：$\mathbb{E}[S^4]$ 无法分解成四阶矩的乘积。接下来要做的，仅仅是给单个加项的 MGF 找一个上界。

<!--en:f7e3524a-->
### 均匀硬币

<!--en:a275b2d1-->
让我们把均匀硬币从头推到尾，因为这个最简单的例子已经包含了一般证明的全部步骤。中心化抛掷 $Z=X-\tfrac12$ 以等概率取 $\pm\tfrac12$，其 MGF 为 $\mathbb{E}[e^{\lambda Z}]=\cosh(\lambda/2)$。逐项比较 $\cosh u$ 与 $e^{u^2/2}$ 的泰勒级数可得

<!--en:0f0b4527-->
这是因为 $(2k)!\geq2\cdot4\cdots(2k)=2^kk!$：仅 $(2k)!$ 中的偶数因子乘起来就已经等于 $2^kk!$，而每个奇数因子都至少为 $1$。令 $u=\lambda/2$，便知单次中心化抛掷对一切 $\lambda$ 满足 $\mathbb{E}[e^{\lambda Z}]\leq e^{\lambda^2/8}$。作为对比，高斯变量 $\mathcal N(0,\sigma^2)$ 满足 $\mathbb{E}[e^{\lambda X}]=e^{\lambda^2\sigma^2/2}$（在积分中配方即可求得），因此中心化硬币的 MGF 永远不超过标准差为 $\tfrac12$ 的高斯变量的 MGF。

<!--en:45ee01a3-->
现在考虑 $n$ 次独立抛掷。事件 $\hat p-\tfrac12\geq t$ 等价于 $\sum_{i=1}^n Z_i\geq nt$，于是 Chernoff 方法与乘积法则给出

<!--en:11afdb44-->
指数是关于 $\lambda$ 的一条简单抛物线。:numref:`fig_mdl-conc-majorants` 的图 (b) 绘制了 $n=100$、$t=0.1$ 时的曲线，即 $-10\lambda+12.5\lambda^2$。任意 $\lambda>0$ 都给出有效界，例如在 $\lambda=0.1$ 处为 $e^{-0.875}\approx0.42$。最紧的界位于抛物线顶点 $\lambda=4t$，此时指数化简为 $-4nt^2+2nt^2=-2nt^2$。由对称性，下尾服从同样的界，将双尾相加便得

<!--en:c3a2cba4-->
偏离 $t$ 的概率如今随 $nt^2$ 呈指数衰减。在 $n=100$、$t=0.1$ 时该界为 $2e^{-2}\approx0.27$，而在 $n=1{,}000$ 时骤降至 $2e^{-20}\approx4.1\times10^{-9}$，相比 Chebyshev 的 $0.025$ 实现了飞跃式改进。

<!--en:85d63a19-->
指数控制函数为何如此有效？在阈值 $S=nt$ 处，函数 $e^{\lambda(S-nt)}$ 等于 $1$；而在几乎全部概率质量所在的均值 $S=0$ 处，它收缩为 $e^{-\lambda nt}$，随 $n$ 呈指数级减小。阻止我们将 $\lambda$ 推向无穷的原因在于，当 $S>0$ 时该函数陡峭上升，使得向上波动占到不成比例的权重。由 $e^{n\lambda^2/8}$ 界定的 MGF 乘积正好度量了这一代价，而最优值 $\lambda=4t$ 在两者之间达成了精确平衡。

<!--en:e45ea395-->
注意整个推导只用到了硬币的一条性质：中心化抛掷的 MGF 以 $e^{\lambda^2/8}$ 为上界，即标准差为 $\tfrac12$（硬币取值范围的一半）的高斯变量的 MGF。Hoeffding 引理将这关键一步加以推广，证明了限制在区间 $[a,b]$ 内的*任意*随机变量都服从同样的界，只需将 $\tfrac12$ 替换为 $(b-a)/2$。

<!--en:a77781d1-->
### Hoeffding 引理与 Hoeffding 不等式

<!--en:3e396575-->
测试集损失很少是均匀硬币。8.3% 的错误率表现得像一枚严重偏置的硬币，而截断损失则取连续值而非仅仅 $0$ 和 $1$。我们希望均匀硬币的指数界能推广到*任意*有界随机变量。实现这一目标的引理是本节的核心技术步骤，其证明仅依赖于一条关于方差的初等事实。

<!--en:fe825fae-->
**命题（有界变量的方差）**。*若 $Y$ 在 $[a,b]$ 中取值，则 $\textrm{Var}(Y)\leq(b-a)^2/4$，当且仅当 $Y$ 以各 $\tfrac12$ 的概率取 $a$ 和 $b$ 时等号成立。*

<!--en:63211349-->
**证明**。均值使期望平方偏差最小，因为对任意中心 $c$ 都有 $\mathbb{E}[(Y-c)^2]=\textrm{Var}(Y)+(\mathbb{E}[Y]-c)^2$。取 $c=(a+b)/2$，由于 $[a,b]$ 中的每个点到中点的距离都不超过 $(b-a)/2$，因此有

<!--en:5a17d374-->
当 $Y$ 在两个端点 $a$ 和 $b$ 处各放置相等概率质量时，两个不等式均取等号。$\blacksquare$

<!--en:a7424577-->
$[0,1]$ 上的均匀硬币正是这一极端情形，其方差为 $\tfrac14$。有了这条方差界，我们便可以证明 Hoeffding 引理。

<!--en:ccf753de-->
**命题（Hoeffding 引理）**。*设 $X$ 是取值于 $[a,b]$ 且满足 $\mathbb{E}[X]=0$ 的随机变量。则对一切 $\lambda\in\mathbb{R}$，*

<!--en:7fcdc6ac-->
**证明**。我们要证明对数 MGF $\psi(\lambda)=\log\mathbb{E}[e^{\lambda X}]$ 的增长不超过抛物线 $\lambda^2(b-a)^2/8$。因为 $X$ 有界，$\psi$ 处处有限且光滑，允许在期望号下求导。在 $\lambda=0$ 处，有 $\psi(0)=\log 1=0$ 以及

<!--en:acfe3fa8-->
正如指数族的对数配分函数（:numref:`sec_mdl-exponential-family`）一样，$\psi$ 的二阶导数是一个方差。用 $e^{\lambda x}$ 对 $X$ 的分布重新加权并归一化，定义*倾斜*（tilted）分布 $q_\lambda$。在 $q_\lambda$ 下，$\psi'(\lambda)$ 是 $X$ 的均值，再求一次导即得

<!--en:9158a2ab-->
关键在于，指数倾斜只对支撑点重新加权，绝不会把概率质量移出 $[a,b]$。因此我们的方差界对任意 $\lambda$ 下的 $q_\lambda$ 都成立，给出 $\psi''(\lambda)\leq(b-a)^2/4$。应用带 Lagrange 余项的泰勒定理即可完成证明：存在介于 $0$ 与 $\lambda$ 之间的 $\xi$，使得

<!--en:469c63e6-->
两边取指数即得 :eqref:`eq_mdl-hoeffding-lemma`。$\blacksquare$

<!--en:f9b74ef7-->
换言之，任何有界且中心化的随机变量，其矩母函数都不超过标准差为 $(b-a)/2$ 的高斯变量。对于中心化硬币，$b-a=1$，该引理立即还原了我们用泰勒级数证得的 $\cosh(\lambda/2)\leq e^{\lambda^2/8}$。有了这一关键环节，前面硬币的证明便可以原封不动地照搬到任意独立有界变量的均值上。

<!--en:7be4ebfc-->
**命题（Hoeffding 不等式）**。*设 $X_1,\ldots,X_n$ 是满足 $X_i\in[a,b]$ 的独立随机变量，令 $\bar X = \frac1n\sum_i X_i$。则对一切 $t>0$，*

<!--en:1b9f371f-->
**证明**。令 $Z_i = X_i - \mathbb{E}[X_i]$。每个 $Z_i$ 均值为零且落在长度为 $b-a$ 的区间内，因此 Hoeffding 引理适用于每一项。对任意 $\lambda>0$，Chernoff 方法 :eqref:`eq_mdl-chernoff` 与乘积法则给出

<!--en:e2d7d4bc-->
这正是我们在硬币情形下最小化过的同一条抛物线，只是把 $1$ 换成了 $(b-a)^2$。其最小值在 $\lambda = 4t/(b-a)^2$ 处取到，对应指数为 $-2nt^2/(b-a)^2$。对 $-Z_i$ 重复相同论证即可得到同样的下尾界，双尾相加即出现因子 $2$。$\blacksquare$

<!--en:50cf3031-->
由此可见，$n$ 个独立有界变量的样本均值偏离其期望 $t$ 的概率随 $nt^2$ 呈指数衰减，其中 $t$ 以取值跨度 $b-a$ 为单位度量。请注意这个界*不需要*什么：不需要高斯性，不需要方差估计，也不需要渐近极限。它只要求有界性和独立性，且在任意有限 $n$ 下严格成立。不过，独立性是实打实的硬要求：该界不适用于马尔可夫链产生的相关样本。

<!--en:75e82ffc-->
回头看一眼证明就会发现，我们其实从未要求所有区间的长度都相同。若独立中心化变量满足 $Y_i\in[a_i,b_i]$，各 Hoeffding 引理界的乘积将 $n(b-a)^2$ 替换为 $\sum_i(b_i-a_i)^2$，同样的二次最小化给出

<!--en:c2053c1e-->
稍后分析高维随机方向时，我们就会用到这个不等长区间版本。

<!--en:4443fb29-->
现在把 Hoeffding 不等式换算为实际的测试集规模。对于 $[0,1]$ 中的损失，$b-a=1$，因此只要 $n\geq\log(2/\delta)/(2t^2)$，失败概率就至多为 $\delta$。若要在失败概率 $\delta=0.05$ 下将错误率估计在 $t=0.01$ 以内，我们需要 $n\geq\log 40/(2\cdot10^{-4})=18{,}444.4$，即 $18{,}445$ 个测试样本。这正是 :numref:`chap_classification_generalization` 中引用的数字，大约是渐近高斯近似给出的 9,604 个样本的两倍。

<!--en:0ef32e6d-->
等价地，令 :eqref:`eq_mdl-hoeffding` 的右端等于 $\delta$ 并解出 $t$，便得到实践中常用的置信区间形式：以至少 $1-\delta$ 的概率，

<!--en:4feee026-->
与高斯区间 $\hat\mu\pm1.96\,\hat\sigma/\sqrt n$ 一样，半宽按 $1/\sqrt n$ 速率收缩，但附带了严格的有限样本保证。

<!--en:2398c3e5-->
回到我们在 10,000 张图像上犯了 830 次错误的分类器：在 $\delta=0.05$ 时，Hoeffding 给出 $\pm1.36\%$，而高斯区间为 $\pm1.96\sqrt{0.083\cdot0.917/10^4}=\pm0.54\%$。两者的差异只在于常数：Hoeffding 用最坏情况取值 $(b-a)/2=0.5$ 替代了经验标准差 $\hat\sigma=0.28$，又用 $\sqrt{2\log(2/\delta)}=2.72$ 替代了高斯分位数 $1.96$，使区间加宽了 $2.5$ 倍。每当数据的实际离散程度远小于其取值跨度时，Hoeffding 界就难免保守——下文中的 Bernstein 不等式将弥补这一差距。

<!--en:7e5e4b8f-->
有人可能会问，Hoeffding 引理中的常数 $\tfrac18$ 能否进一步收紧？答案是不能：在 $[a,b]$ 两端点各取概率 $\tfrac12$ 的变量在 $\lambda$ 的二阶项上正好达到 $\tfrac18$（练习 :exref:`ex_mdl-concentration-generalization-random-signs`）。

<!--en:58aa8009-->
### 数值验证均匀硬币

<!--en:489840b6-->
让我们看看 Hoeffding 界 $2e^{-2nt^2}$ 在 $t=0.1$ 时离均匀硬币的精确尾概率有多近。我们把两者连同比值一起打印出来，并在对数坐标下将它们与 Chebyshev 界一起随 $n$ 绘图。

<!--en:0cd3e47c-->
在 $n=10$ 时，两个界都超过 $1$，毫无信息量。在 $n=100$ 时，Chebyshev 的 $0.25$ 实际上还比 Hoeffding 的 $0.27$ 略紧一点：样本量较小时由首项常数决定胜负，而 Chebyshev 受益于已知精确方差 $\tfrac14$。然而一旦 $n$ 增大，指数衰减速率便彻底占据主导。在 $n=1{,}000$ 时 Hoeffding 仍保持在精确尾概率的 15 倍以内，到 $n=5{,}000$ 时也只在 57 倍以内。

<!--en:43ff527d-->
在对数图上，精确尾概率与 Hoeffding 界描出近乎平行的两条直线。Hoeffding 界的对数每抛一次硬币下降 $2t^2=0.02$，而精确尾概率每抛一次下降约 $0.0201$。这一更陡的斜率正是偏置概率为 $0.6$ 的硬币与均匀硬币之间的 Kullback–Leibler 散度 $D_{\textrm{KL}}(0.6\|0.5)=0.6\log1.2+0.4\log0.8$（:numref:`sec_mdl-divergences-distances`）。将 Chernoff 方法应用于 Bernoulli 变量的精确 MGF 即可得到这一精确速率（练习 :exref:`ex_mdl-concentration-generalization-chernoff-coins`）。

<!--en:c23553ef-->
当然，当 $n$ 很小时，任何不等式都无法凭空制造出不存在的证据。回想本章开头那枚在 13 次抛掷中出现 9 次正面的硬币，它偏离 $\tfrac12$ 的幅度为 $t=2.5/13$。Hoeffding 对这一偏差给出的界是 $2e^{-2\cdot13\cdot(2.5/13)^2}=2e^{-0.96}\approx0.77$，什么也排除不了。即便是精确双侧二项概率也有 $0.27$：仅仅 13 次抛掷根本无法排除硬币是均匀的。

<!--en:d65dbf46-->
### 次高斯与次指数变量

<!--en:d20055f8-->
对于错误率为 8.3% 的分类器，Hoeffding 区间之所以比高斯区间宽 2.5 倍，是因为它只知道 0/1 损失的取值范围，而忽略了其很小的方差。*Bernstein 不等式*则同时利用了这两者。

<!--en:475564f9-->
**命题（Bernstein 不等式）**。*设 $X_1,\ldots,X_n$ 相互独立，满足 $\textrm{Var}(X_i)\leq\sigma^2$ 且 $|X_i-\mathbb{E}[X_i]|\leq M$。则对一切 $t>0$，*

<!--en:0946fa8b-->
这一证明同样使用 Chernoff 方法 :cite:`Boucheron.Lugosi.Massart.2013`，只是配上了同时追踪方差与取值范围的 MGF 上界（推导见练习 :exref:`ex_mdl-concentration-generalization-bernstein`）。观察分母中的两种状态：当 $t$ 较小时，$\sigma^2$ 主导 $Mt/3$，该界表现得像具有*真实*方差 $\sigma^2$ 的高斯尾部；当 $t$ 较大时，线性项 $Mt/3$ 接管主导地位，尾部不再按 $t^2$ 的高斯方式衰减，而仅按 $t$ 呈指数衰减。

<!--en:c8dd9145-->
考虑方差在实践中能帮上多大忙？设想一个分类器在 $n=10{,}000$ 个测试样本上的错误率为 2%：每个 0/1 损失的方差为 $\sigma^2=0.02\cdot0.98$，中心化偏差满足 $M=1$。令 :eqref:`eq_mdl-bernstein` 右端等于 $\delta$，得到关于 $t$ 的二次方程 $nt^2/(2(\sigma^2+t/3))=\log(2/\delta)$。下面我们在 $\delta=0.05$ 下对 8.3% 和 2% 两种错误率求解这一二次方程，并与 Hoeffding 及高斯区间对比；代码既计算代入估计（将观测错误率代入方差），也计算一个完全严格保证的版本——我们在输出之后紧接着解释它。

<!--en:7e040978-->
在 $8.3\%$ 和 $2.0\%$ 两种错误率下调用 `half_widths(p, 10000)`，可对比四种方法给出的 95% 置信半宽：

<!--en:743b7a97-->
在 2% 错误率下，Bernstein 的代入半宽收窄至 $\pm0.39\%$，而 Hoeffding 为 $\pm1.36\%$：收紧了约三倍半，且仅在渐近高斯区间 $\pm0.27\%$ 的 $1.4$ 倍以内。在 8.3% 错误率下，改进幅度略小但依然可观，将 $\pm1.36\%$ 收窄到了 $\pm0.76\%$。

<!--en:8f5269f3-->
严格来说，那两个代入数值（$\pm0.39\%$ 和 $\pm0.76\%$）还不是真正的有限样本保证。代码把观测错误率 $\hat p$ 代入了方差 $p(1-p)$，而 Bernstein 不等式需要的是*真实*方差的上界——这与我们此前批评高斯区间时的代入问题如出一辙。幸运的是，修补这一漏洞的代价很小。只要该界成立，真实错误率至多为 $\hat p+t$，因此我们只需用最坏情况方差 $(\hat p+t)(1-\hat p-t)$ 求解同一个方程即可。如代码单元所示，迭代求解这个不动点方程只会让半宽略微增大，得到完全有保证的 $\pm0.43\%$ 和 $\pm0.79\%$。这为我们的开篇问题给出了锐利的回答：对于在 10,000 张图像上犯了 830 次错误的分类器，在 95% 置信度下其真实错误率落在 8.3% 的约 $0.8\%$ 以内。由于实际模型通常运行在几个百分点的错误率区间，方差感知的界能带来切实的收益。

<!--en:56216725-->
退一步看，Hoeffding 的证明其实只依赖加项的一条性质：它们的矩母函数受高斯变量的 MGF 控制。给这条性质起个名字，不仅能把同样的证明推广到无界随机变量，还能清楚指明它在哪里失效。如果随机变量 $X$ 的中心化 MGF 永远不超过 $\mathcal N(0,\sigma^2)$ 的 MGF，我们就称它是具有*方差代理*（variance proxy）$\sigma^2$ 的**次高斯**（sub-Gaussian）随机变量：

<!--en:6a7264a1-->
任何次高斯变量的尾部都至少和高斯分布一样轻：在 Chernoff 方法中取 $\lambda=t/\sigma^2$ 即得 $P(|X-\mathbb{E}[X]|\geq t)\leq2e^{-t^2/(2\sigma^2)}$。请记住，这里的 $\sigma^2$ 是*代理*，未必等于真实方差。将 :eqref:`eq_mdl-subgaussian` 两边展开到 $\lambda$ 的二阶项可见，代理永远不会小于 $\textrm{Var}(X)$，且可能大得多：错误率为 2% 的 0/1 结果方差为 $0.0196$，但 Hoeffding 引理给出的代理是 $\tfrac14$，这正是 Hoeffding 区间如此宽大的根源。

<!--en:7780d7b9-->
有三类标准分布是次高斯的。高斯分布 $\mathcal N(\mu,\sigma^2)$ 以 $\sigma^2$ 为代理且取等号；由 Hoeffding 引理，任何取值于 $[a,b]$ 的变量都以 $(b-a)^2/4$ 为代理；而均匀随机符号 $\xi\in\{-1,+1\}$ 以 $1$ 为代理，因为根据前文的级数比较有 $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$。最棒的是，次高斯性在取平均下保持不变：若 $X_1,\ldots,X_n$ 独立且方差代理均为 $\sigma^2$，乘积法则赋予 $\bar X$ 方差代理 $\sigma^2/n$，从而有 $P(|\bar X-\mathbb{E}\bar X|\geq t)\leq2e^{-nt^2/(2\sigma^2)}$。

<!--en:32024fd7-->
然而，并非所有性态良好的随机变量都是次高斯的，我们紧接着要用的量就不是。高斯向量长度的平方是若干标准高斯变量平方之和；对单个标准高斯变量 $x$，在积分中配方可得

<!--en:ca5e4aed-->
而对一切 $\lambda\geq\tfrac12$，该期望发散至无穷大。因为 MGF 在 $\lambda=\tfrac12$ 处爆破，无论取多大的方差代理，:eqref:`eq_mdl-subgaussian` 对 $x^2$ 都不成立：它的右尾按 $e^{-t/2}$ 衰减，对于高斯界来说太慢了。

<!--en:b49dc61b-->
即便如此，在 $\lambda=0$ 附近的一个受限窗口内，高斯形态的 MGF 上界*仍然*成立。如果随机变量 $X$ 满足如下条件，我们称它为参数为 $(\nu,\alpha)$ 的**次指数**（sub-exponential）随机变量：

<!--en:549b8bcd-->
这里 $\nu^2$ 充当 $\lambda=0$ 附近的局部方差代理，而 $1/\alpha$ 设定了允许窗口的半宽，限制了 Chernoff 方法所能选取的最大 $\lambda$。在 :numref:`subsec_mdl-thin-shell` 中我们将看到，$x^2$ 是参数为 $\nu=2$、$\alpha=4$ 的次指数变量。当对次指数变量的均值使用 Chernoff 方法时，优化过程自然会在这个窗口边界处分段。初读时可以跳过证明，下一小节只需用到命题结论。

<!--en:95c2ab41-->
**命题（次指数尾部界）**。*设 $X_1,\ldots,X_n$ 独立且为 $(\nu,\alpha)$-次指数随机变量。则对一切 $t>0$，*

<!--en:a1ee5b0e-->
**证明**。对任意 $0<\lambda\leq1/\alpha$，Chernoff 方法与乘积法则将 $P(\bar X-\mathbb{E}[\bar X]\geq t)$ 界定为不超过 $\exp(-\lambda nt+n\lambda^2\nu^2/2)$。当 $t\leq\nu^2/\alpha$ 时，无约束极小点 $\lambda=t/\nu^2$ 落在窗口内，给出 $e^{-nt^2/(2\nu^2)}$。当 $t>\nu^2/\alpha$ 时，该极小点落在窗口之外，于是我们将 $\lambda$ 截断在最大允许值 $\lambda=1/\alpha$ 处。此时指数变为 $-nt/\alpha+n\nu^2/(2\alpha^2)$，由于 $\nu^2/\alpha<t$，它不超过 $-nt/\alpha+nt/(2\alpha)=-nt/(2\alpha)$。合并两种情形即得指数至多为 $-\tfrac n2\min(t^2/\nu^2,t/\alpha)$。取 $\lambda\in[-1/\alpha,0)$ 可完全对称地证得下尾界。$\blacksquare$

<!--en:f699a82d-->
现在它与次高斯均值的区别一清二楚。有界或次高斯变量的均值在所有尺度上都享有高斯型尾部 $e^{-ct^2}$；而次指数变量的均值只在低于 $\nu^2/\alpha$ 的中等偏差处具有同样的高斯尾部，越过该阈值后便过渡为较慢的指数尾部 $e^{-nt/(2\alpha)}$。

<!--en:45577ad9-->
## 高维空间中的概率

<!--en:b22ac90a-->
到此为止，我们的界都是在保护单个样本均值。现在考虑 $\mathbb{R}^d$ 中一个具有 $d$ 个独立坐标的随机向量：它的长度平方以及它与其他向量的内积，都是这 $d$ 个坐标上的求和。因此，集中不等式支配着高维空间的几何性质。如果你直接跳到这里阅读，只需要前半节的两个结论：用于长度平方的次指数尾部界 :eqref:`eq_mdl-subexponential-tail`，以及用于内积的不等长区间 Hoeffding 界 :eqref:`eq_mdl-hoeffding-unequal`。

<!--en:f7630263-->
### 薄球壳

<!--en:1b2538e2-->
抽取一个标准高斯向量 $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf I_{784})$，它的坐标个数与一张 $28\times28$ 的图像相同。其概率密度在原点处最高。然而令人惊讶的是，$\mathbf x$ 落在距原点距离 14 以内（典型长度的一半）的概率大约只有 $10^{-110}$——也就是 784 个标准高斯变量平方之和不超过 196 的概率。你在计算机上永远不可能抽到接近众数的点；相反，一次典型抽样的范数为 $28.0\pm0.7$。

<!--en:99ae31b5-->
原因在于 $\|\mathbf x\|^2=\sum_{i=1}^d x_i^2$ 是 $d$ 个独立项之和，每项均值为 $1$，所以 $\|\mathbf x\|^2/d$ 不过是一个样本均值。由于 $x_i^2$ 无界，Hoeffding 不等式不适用，但我们的次指数界可以干净利落地处理它。

<!--en:256dd178-->
**命题（范数集中性）**。*设 $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf I_d)$。对一切 $0<\varepsilon\leq 1$，*

<!--en:18b98dc0-->
**证明**。论证分三小步。首先，通过幂级数比较（练习 :exref:`ex_mdl-concentration-generalization-chi-square-tail`）可知，中心化平方项的 MGF $e^{-\lambda}/\sqrt{1-2\lambda}$ 满足

<!--en:99c1f53d-->
按 :eqref:`eq_mdl-subexponential` 的定义，$x_i^2$ 是参数为 $\nu=2$、$\alpha=4$ 的次指数变量。其次，以 $n=d$、$t=\varepsilon$ 应用次指数尾部界 :eqref:`eq_mdl-subexponential-tail` 得

<!--en:96f5249c-->
第三，我们从平方范数过渡到范数本身。令 $z=\|\mathbf x\|/\sqrt d\geq0$。只要 $|z-1|\geq\varepsilon$，由于 $z+1\geq1$，必有 $|z^2-1|=|z-1|\,(z+1)\geq\varepsilon$。因此关于范数的事件包含于关于平方范数的事件之中，从而继承其上界。$\blacksquare$

<!--en:cd78359b-->
简而言之，标准高斯向量的长度偏离 $\sqrt d$ 一定比例的概率随维度 $d$ 呈指数衰减。注意，$\varepsilon\leq1$ 的限制只是界定*平方*范数带来的副产品：平方范数在 $\varepsilon=1$ 之外的上尾仅按 $e^{-d\varepsilon/8}$ 呈指数衰减（练习 :exref:`ex_mdl-concentration-generalization-chi-square-tail`）。而范数本身在所有尺度上都保持高斯尾部：超过 $(1+\varepsilon)\sqrt d$ 会迫使平方范数大于 $(1+2\varepsilon+\varepsilon^2)d$，其概率不超过 $e^{-d\min(s,s^2)/8}$（其中 $s=2\varepsilon+\varepsilon^2$）；因为 $s\geq\varepsilon^2$ 且 $s^2\geq4\varepsilon^2$，该概率至多为 $e^{-d\varepsilon^2/8}$。

<!--en:977f9d39-->
这个容纳典型范数的球壳有多厚？因为 $\mathbb{E}[x^4]=3$，每个坐标平方的方差为 $\textrm{Var}(x^2)=3-1=2$，于是 $\textrm{Var}(\|\mathbf x\|^2)=2d$。在 $d$ 附近对平方根做线性化得 $\|\mathbf x\|\approx\sqrt d+(\|\mathbf x\|^2-d)/(2\sqrt d)$，因此 $\|\mathbf x\|$ 的标准差约为 $\sqrt{2d}/(2\sqrt d)=1/\sqrt2 \approx0.71$，与维度无关。令人称奇的是，$\mathbb{R}^d$ 中的标准高斯分布集中在一个半径为 $\sqrt d$ 的薄球壳上，无论 $d$ 变得多大，其厚度始终保持在常数阶。

<!--en:6576a568-->
为什么所有概率质量都聚集在远离众数的地方？联合密度 $(2\pi)^{-d/2}e^{-\|\mathbf x\|^2/2}$ 仅通过半径 $r=\|\mathbf x\|$ 依赖 $\mathbf x$，而半径为 $r$ 的球面表面积按 $r^{d-1}$ 增长。将密度与表面积相乘，半径 $\|\mathbf x\|$ 的分布正比于 $r^{d-1}e^{-r^2/2}$。随着 $r$ 增大，体积因子 $r^{d-1}$ 急剧膨胀而密度 $e^{-r^2/2}$ 断崖下跌；它们的乘积在 $(d-1)\log r-r^2/2$ 导数为零处达到峰值，即 $r=\sqrt{d-1}$。:numref:`fig_mdl-conc-shell` 的图 (a) 展示了 $d=20$ 时体积与密度之间的这一竞争。

<!--en:9152077f-->
在范数为 $\sqrt d$ 的典型点处，逐点密度只有原点处密度的 $e^{-d/2}$ 倍（当 $d=784$ 时低至 $10^{-170}$），但半径 $\sqrt d$ 处的表面积实在太庞大了，以至于几乎全部质量都居住在那里。图 (b) 给出了 $d=2$ 到 $d=512$ 时 $\|\mathbf x\|$ 的精确密度：峰值按 $\sqrt d$ 向外推移，而宽度始终锚定在 $1/\sqrt2$ 附近。

<!--en:1fa91c78-->
![薄球壳。(a) 在 $d=20$ 时，高斯密度 $e^{-r^2/2}$ 随半径 $r$ 衰减，半径 $r$ 处球壳的体积 $r^{d-1}$ 增大，两者的乘积——即 $\|\mathbf{x}\|$ 的密度——在 $\sqrt{d-1}$ 处达到峰值，远离密度最大的原点；每条曲线都已缩放到最大值为 1。(b) $\mathbf{x}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ 在 $d=2,8,32,128,512$ 时 $\|\mathbf{x}\|$ 的精确密度。中心按 $\sqrt{d}$ 向外移动，宽度始终保持在 $1/\sqrt{2}$ 附近。](../img/mdl-prob-conc-shell.svg)

<!--en:214c2c2a-->
请注意，我们的界捕捉到了随 $d$ 指数衰减的规律，但并非精确数值。在 $d=784$ 时范数小于 14 对应 $\varepsilon=\tfrac12$，:eqref:`eq_mdl-norm-concentration` 给出的界为 $2e^{-784/32}=2e^{-24.5}\approx5\times10^{-11}$，而精确值为 $10^{-110}$。分母中的常数 $8$ 偏松，但定性结论——随 $d$ 指数衰减——完全准确。

<!--en:1aa17ceb-->
### 随机方向的近正交性

<!--en:eb86ec4c-->
在 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中，我们看到 $\mathbb{R}^d$ 中固定单位向量与随机方向夹角余弦的方差为 $1/d$。配合 Chebyshev 不等式，这只给出了 $1/(d\varepsilon^2)$ 量级的弱尾部界。集中不等式将其收紧为指数尾部，从而使我们能够计算多少个随机方向可以同时保持近乎正交。

<!--en:fb502286-->
随机符号向量给出的计算最为简洁。固定任意单位向量 $\mathbf u$，抽取独立均匀符号 $x_i\in\{-1,+1\}$。内积 $\langle\mathbf x,\mathbf u\rangle$ 的每一项 $u_ix_i$ 均值为零且落在 $[-|u_i|,|u_i|]$ 中，区间长度为 $2|u_i|$。将这些区间长度代入不等长区间 Hoeffding 界 :eqref:`eq_mdl-hoeffding-unequal`，分母变为 $4\sum_i u_i^2=4$，从而留下

<!--en:04f2e2e3-->
由于 $\pm|u_i|$ 各项基本相互抵消，随机符号向量与任意固定单位向量的内积保持在常数阶，并具有高斯尾部。同时，$\mathbf x$ 的范数为 $\sqrt d$。令 $s=\varepsilon\sqrt d$ 立即得到 $P(|\cos(\mathbf x,\mathbf u)|\geq\varepsilon)\leq2e^{-d\varepsilon^2/2}$。对标准高斯向量 $\mathbf x$ 同样成立：对任意单位向量 $\mathbf u$，内积 $\langle\mathbf x,\mathbf u\rangle$ 本身就是标准高斯变量，因此服从完全相同的尾部 $2e^{-s^2/2}$，而薄球壳效应又把 $\|\mathbf x\|$ 稳稳控制在 $\sqrt d$ 的几个百分点以内。

<!--en:db8defef-->
手握指数尾部，只需再借用一个额外工具——*并集界*（union bound）——就能同时控制*众多*向量对：若干事件中至少发生一个的概率不超过它们各自概率之和，无论这些事件是否独立。取 $m$ 个独立随机符号向量，它们构成 $m(m-1)/2<m^2/2$ 个不同向量对，每一对满足 $|\cos|\geq\varepsilon$ 的概率至多为 $2e^{-d\varepsilon^2/2}$。由并集界，*任意*一对超过 $\varepsilon$ 的概率不超过 $m^2e^{-d\varepsilon^2/2}$。因此，只要 $m\leq\sqrt\delta\,e^{d\varepsilon^2/4}$，所有成对余弦值就会以至少 $1-\delta$ 的概率同时低于 $\varepsilon$。在高维空间中，你可以向 $\mathbb{R}^d$ 塞进*指数级*数量的近正交向量。

<!--en:86b3fd8e-->
代入 $d=784$ 和 $\delta=0.05$ 看看。即便这个宽松的界也能保证约 570 个方向两两满足 $|\cos|<0.2$，以及约 $10^7$ 个方向两两满足 $|\cos|<0.3$。而且这还是对所有向量对的最坏情况保证；单个典型向量对的 $|\cos|$ 要小得多，约为 $\sqrt{2/(\pi d)}\approx0.028$，即标准差为 $1/\sqrt d$ 的高斯变量绝对值的均值。

<!--en:bd75c022-->
当然，学到的神经网络嵌入并非独立随机向量，而这恰恰是上述计算的价值所在。在 $d=784$ 时，$0.3$ 的余弦相似度位于独立随机方向水平之上超过八个标准差（$1/\sqrt{784}=0.036$）。因此，随机方向充当了零模型，用来衡量训练后嵌入中真正的几何结构。

<!--en:09fdcf78-->
### 数值验证薄球壳

<!--en:d9c8a1a5-->
既然理论界的常数偏松，我们就直接测量真实数值。我们的切线论证预测，在任意维度 $d$ 下 $\|\mathbf x\|$ 的标准差都保持在 $1/\sqrt2\approx0.71$ 附近，而高斯近似预测平均 $|\cos|$ 为 $\sqrt{2/(\pi d)}$。下面我们在 $d=2,20,200,2000$ 处各抽取 10,000 对标准高斯向量以检验这两项预测；请注意其中有一行会不吻合。

<!--en:5b86333e-->
正如所料，范数的标准差在 $d=2$ 时接近 $0.65$，此后便稳定在 $0.7$ 左右，哪怕范数本身已从约 1.3 攀升至 45。唯一与渐近公式不符的一行是 $d=2$，此时平均 $|\cos|$ 约为 $0.64$：在平面上，两个各向同性向量的夹角服从均匀分布，给出 $\mathbb{E}|\cos\theta|=2/\pi$，而 $\sqrt{2/(\pi d)}$ 是高维近似。从 $d=20$ 开始，实测值（约 $0.18$、$0.057$ 和 $0.018$）与公式吻合到几个百分点以内。

<!--en:688000f7-->
再追问两个问题会让高维几何更加直观。第一，有多大比例的概率质量落在典型范数的 10% 以内，即球壳 $(1\pm0.1)\sqrt d$ 之中？第二，欧几里得距离是否仍能将近邻与远邻区分开？为了衡量区分度，我们计算查询点到 200 个随机点距离的*对比度* $(d_{\max}-d_{\min})/d_{\min}$，并报告 100 次查询的中位对比度。

<!--en:951b702a-->
在 $d=2$ 时，10% 球壳只捕获了约 15% 的质量；到 $d=20$ 时升至约 47%；到 $d=200$ 时达到约 95%。这 95% 与我们的切线估计吻合：在 $d=200$ 时，比值 $\|\mathbf x\|/\sqrt d$ 的标准差为 $1/\sqrt{2d}=0.05$，因此 $\pm0.1$ 正好横跨均值两侧各两个标准差。到 $d=2000$ 时，全部 10,000 次抽样都落入了该球壳。与此同时，中位距离对比度从 $d=2$ 时的约 30（每次运行大约在 25 到 40 之间波动）一路坍缩至约 1.2、0.27，最后跌到 0.08。在 $d=2000$ 时，对典型查询点而言，200 个随机点中最远的那个只比最近的那个远不到 10%。

<!--en:01e0df53-->
### 对深度学习的启示

<!--en:a56aa009-->
深度学习中的三项标准实践直接建立在这种高维几何之上。

<!--en:abe06a5f-->
**初始化**。LeCun 初始化 :cite:`LeCun.Bottou.Orr.ea.1998` 以方差 $1/d$ 独立采样 $d\times d$ 权重矩阵的元素，而 He 初始化 :cite:`He.Zhang.Ren.ea.2015` 对 ReLU 网络采用方差 $2/d$（:numref:`sec_numerical_stability`）。这些尺度的经典推导是在权重的全部随机抽样上取期望进行的：在 LeCun 尺度下，每个预激活值 $\langle\mathbf w,\mathbf x\rangle$ 的方差为 $\|\mathbf x\|^2/d$，而对于单位方差坐标的输入，范数集中性使其保持在 $1$ 附近。然而在实践中，我们初始化并训练的是*单个*网络，而不是无穷多个网络的平均。集中不等式告诉我们，这种期望分析何时才真正描述我们手中的那一次抽样。

<!--en:02bebd24-->
对于宽度为 $d$ 的单层 He 初始化 ReLU 层，激活平方范数之比 $\rho=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$ 的均值为 $1$，方差为 $5/d$（练习 :exref:`ex_mdl-concentration-generalization-depth-norms`），因此单层会使平方范数扰动约 $\sqrt{5/d}$，在 $d=512$ 时约为 10%。跨越 $K$ 层时，这些乘性波动在对数尺度上相加，使 $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ 的方差达到约 $5K/d$。因此，期望方差启发式只有在 $K\ll d$ 时才描述典型网络。当 $K=50$ 且 $d=512$ 时，对数方差已达约 $0.5$，这意味着典型初始化网络的平方范数在两个方向上已经偏离了两倍。

<!--en:a0a3b17d-->
**距离与最近邻**。对于两次独立标准高斯抽样，其差满足 $\mathbf x-\mathbf y\sim\mathcal N(\mathbf 0,2\mathbf I)$，因此范数集中性直接适用于 $(\mathbf x-\mathbf y)/\sqrt2$：除至多 $2e^{-d\varepsilon^2/8}$ 的概率外，每对距离都落在 $(1\pm\varepsilon)\sqrt{2d}$ 内。像处理方向那样套用并集界可知，只要 $d\geq(8/\varepsilon^2)\log(n^2/\delta)$，$n$ 个点之间的*全部*成对距离就会同时落入这一窄带——而该阈值仅随 $n$ 对数增长。当所有距离几乎相同时，最近邻与最远邻之间只差很小的相对幅度，正像我们的对比度实验所展示的那样。真实学到的嵌入之所以仍保有有意义的距离对比度，仅仅是因为真实数据位于维度低得多的结构附近。换个角度看，同一计算也孕育出一个强大工具：随机投影到 $k$ 维时，只要 $k$ 在 $\log n$ 量级，就能保持 $n$ 个点之间的全部成对距离，无论环境维度有多高（练习 :exref:`ex_mdl-concentration-generalization-johnson-lindenstrauss`）。

<!--en:95b9cd1a-->
**潜码**。在潜码 $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ 上训练的生成解码器，见到的输入几乎清一色是范数接近 $\sqrt d$ 的向量。无论是先验均值（范数为 $0$），还是连接两个独立潜码的直线弦中点（范数接近 $\sqrt{d/2}$），都深陷解码器从未受训过的空旷内部。正因如此，实践者通常沿着球面弧而非直线在潜码之间插值，如 :numref:`fig_mdl-conc-slerp-vs-lerp` 所示（练习 :exref:`ex_mdl-concentration-generalization-latent-interpolation`）。

<!--en:1812a590-->
![在潜码 $\mathbf{z}_1,\mathbf{z}_2\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ 之间插值的两种方式。(a) 两个潜码都位于半径为 $\sqrt d$ 的薄球壳（阴影）中且几乎正交。直线弦（lerp）穿过内部，其中点范数约为 $\sqrt{d/2}$；球面弧（slerp）则始终停留在球壳中。(b) $d=512$ 时一对随机潜码沿两条路径的范数（除以 $\sqrt d$）。](../img/mdl-prob-conc-slerp-vs-lerp.svg)

<!--en:e1c7a56c-->
还有一个关键局限尚未解决。本节中的每一个界保护的都是在抽取数据*之前*就已固定的单个量。相比之下，学习算法会审视数据，在*事后*从众多候选模型中挑出最优者，而众多均匀硬币中表现最好的一枚看起来总会像是偏置的。在 :numref:`sec_mdl-generalization-bounds` 中，我们将展示如何扩展集中不等式来应对这种选择效应。

<!--en:30ac03ff-->
## 小结

<!--en:3b512fe2-->
在有限样本量 $n$ 下，$n$ 个独立项的均值最多会偏离其期望多远？Chebyshev 不等式给出的尾部概率仅按 $1/n$ 衰减，当我们需要几乎从不失效的保证时远远不够。Chernoff 方法对 $e^{\lambda X}$ 应用 Markov 不等式，将独立和的矩母函数转化为乘积，再对 $\lambda$ 优化。结合 Hoeffding 引理，这为 $[0,1]$ 上的损失给出了指数尾部 $2e^{-2nt^2}$ 以及半宽为 $\sqrt{\log(2/\delta)/(2n)}$ 的有限样本置信区间；只要方差相对于取值跨度较小，Bernstein 不等式就能显著收紧该区间。将同样的思想应用于随机向量的 $d$ 个坐标表明，标准高斯分布集中在半径为 $\sqrt d$、厚度约 $1/\sqrt2$ 的薄球壳上，而且指数级数量的随机方向两两近乎正交。这些结论共同指导我们如何确定测试集规模、何时初始化启发式对单个训练网络仍然有效，以及如何评判高维嵌入中的余弦相似度与距离。

<!--en:2294243a-->
## 练习

<!--en:227e3d82-->
1. **次高斯随机符号**。随机符号 $\xi$ 以各 $\tfrac12$ 的概率取 $-1$ 和 $+1$，因此 $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$。
    1. 用 Chernoff 方法 :eqref:`eq_mdl-chernoff` 推出：$n$ 个独立随机符号的均值 $\bar\xi$ 满足 $P(|\bar\xi|\geq t)\leq 2e^{-nt^2/2}$。
    1. 将 $[a,b]=[-1,1]$ 代入 Hoeffding 引理 :eqref:`eq_mdl-hoeffding-lemma` 同样能给出 $\xi$ 的方差代理。将其与界 $\cosh\lambda\leq e^{\lambda^2/2}$ 比较。在 $\lambda=0$ 附近展开 $\log\cosh\lambda=\lambda^2/2-\lambda^4/12+\cdots$，并解释为何对所有有界变量而言，:eqref:`eq_mdl-hoeffding-lemma` 中的 $\tfrac18$ 无法被比 $\tfrac18$ 更小的常数替代。
   :exlabel:`ex_mdl-concentration-generalization-random-signs`

<!--en:125e54b9-->
1. **潜码插值**。某生成模型对 $d=512$ 的潜码 $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ 进行解码。设 $\mathbf z_1,\mathbf z_2$ 为两个独立潜码，令 $\mathbf z(\gamma)=(1-\gamma)\mathbf z_1+\gamma\mathbf z_2$（$\gamma\in[0,1]$）为它们的线性插值。
    1. 求 $\mathbf z(\gamma)$ 的分布以及 $\|\mathbf z(\gamma)\|$ 的近似值。在哪个 $\gamma$ 处范数最小？
    1. 利用 :eqref:`eq_mdl-norm-concentration` 界定中点 $\mathbf z(\tfrac12)$ 的范数至少为 $0.9\sqrt d$（即进入典型潜码所在的球壳 $(1\pm 0.1)\sqrt d$）的概率。然后计算其精确概率，即自由度为 512 的卡方变量满足 $P(\chi^2_{512}\geq 2\cdot0.81\cdot512)$ 的概率（`scipy.stats.chi2.sf`）。理论界宽松了多少个数量级？
    1. 球面插值 :cite:`White.2016` 用球面弧替代直线弦：

       $$\tilde{\mathbf z}(\gamma)=\frac{\sin((1-\gamma)\theta)}{\sin\theta}\,\mathbf z_1+\frac{\sin(\gamma\theta)}{\sin\theta}\,\mathbf z_2,$$

       其中 $\theta$ 是 $\mathbf z_1$ 与 $\mathbf z_2$ 的夹角。证明当 $\|\mathbf z_1\|=\|\mathbf z_2\|=r$ 时，对一切 $\gamma$ 都有 $\|\tilde{\mathbf z}(\gamma)\|=r$。在 $d=512$ 时 $\theta$ 大约取何值？为什么？
   :exlabel:`ex_mdl-concentration-generalization-latent-interpolation`

<!--en:bc8f83f3-->
1. [code] **硬币的 Chernoff 界**。● 设 $\hat p$ 是偏置概率为 $p$ 的硬币在 $n$ 次独立抛掷中正面的比例，且 $a>p$。
    1. 对矩母函数为 $(1-p+pe^\lambda)^n$ 的 $n\hat p$ 应用 Chernoff 方法 :eqref:`eq_mdl-chernoff`。对 $\lambda$ 优化并证明 $P(\hat p\geq a)\leq e^{-n\,D_{\textrm{KL}}(a\|p)}$，其中 $D_{\textrm{KL}}(a\|p)=a\log\frac ap+(1-a)\log\frac{1-a}{1-p}$。
    1. 通过考察关于 $a$ 的二阶导数证明 $D_{\textrm{KL}}(a\|p)\geq 2(a-p)^2$，从而 (a) 中的界永远不会弱于单侧 Hoeffding 界。计算 $p=\tfrac12$、$a=0.6$ 时两者的指数。
    1. 在 :numref:`subsec_mdl-tail-bounds-numerical` 的表格中增加双侧界 $2e^{-n\,D_{\textrm{KL}}(0.6\|0.5)}$ 一列，取 $n\in\{10,100,1000,5000\}$。精确尾概率与该界之比仍随 $n$ 下降。它随 $n$ 如何缩放？这一缩放规律说明了 Chernoff 方法损失的是哪一类因子？
   :exlabel:`ex_mdl-concentration-generalization-chernoff-coins`

<!--en:4a53418c-->
1. **卡方分布尾部**。● :eqref:`eq_mdl-norm-concentration` 的证明依赖于针对 $x\sim\mathcal N(0,1)$ 时 $x^2-1$ 的界 :eqref:`eq_mdl-chi2-mgf`，正文中并未给出推导。
    1. 通过在高斯积分中配方，证明当 $\lambda<\tfrac12$ 时 $\mathbb{E}[e^{\lambda(x^2-1)}]=e^{-\lambda}/\sqrt{1-2\lambda}$。
    1. 将 $\log\mathbb{E}[e^{\lambda(x^2-1)}]$ 展开为关于 $2\lambda$ 的幂级数并证明 :eqref:`eq_mdl-chi2-mgf`。该级数从二次项开始。
    1. :eqref:`eq_mdl-norm-concentration` 的证明取 $\lambda=\varepsilon/4$，这仅在 $\varepsilon\leq 1$ 时允许。当 $\varepsilon>1$ 时，取 $\lambda=\tfrac14$ 并界定 $P(\|\mathbf x\|^2\geq(1+\varepsilon)d)$。所得结果关于 $\varepsilon$ 是按 $e^{-c\varepsilon^2}$ 还是按 $e^{-c\varepsilon}$ 衰减？它属于 :eqref:`eq_mdl-subexponential-tail` 中的哪一种状态？
   :exlabel:`ex_mdl-concentration-generalization-chi-square-tail`

<!--en:38ab07cc-->
1. [code] **跨深度的激活范数**。● 考虑一个宽度为 $d$、深度为 $K$ 且无偏置的 ReLU 网络 $\mathbf h_k=\mathrm{ReLU}(\mathbf W_k\mathbf h_{k-1})$，其权重独立抽取自 $\mathcal N(0,2/d)$（He 初始化，:numref:`sec_numerical_stability`）。记 $\rho_k=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$。:citet:`Hanin.Nica.2020` 分析了这类范数如何随深度和宽度波动。
    1. 证明在给定 $\mathbf h_{k-1}\ne\mathbf 0$ 时，无论 $\mathbf h_{k-1}$ 的方向如何，比值 $\rho_k$ 都与 $\frac2d\sum_{j=1}^d\mathrm{ReLU}(g_j)^2$ 同分布，其中 $g_j\sim\mathcal N(0,1)$ 相互独立。利用 $\mathbb{E}[g^2]=1$ 与 $\mathbb{E}[g^4]=3$，推出 $\mathbb{E}[\rho_k]=1$ 且 $\textrm{Var}(\rho_k)=5/d$。
    1. 将 $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ 写成 $K$ 个独立项之和（每层 $\rho_k=0$ 的概率为 $2^{-d}$，可忽略）。在 $1$ 附近将 $\log\rho$ 展开至二阶，并用 $K/d$ 预测该和的均值和方差。
    1. 对每种宽度 $d\in\{32,128\}$ 与深度 $K\in\{1,10,50\}$ 模拟 $1{,}000$ 个网络，每个网络配以独立的新标准高斯输入。将 $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ 的均值和方差与 (b) 比较，并报告比值 $\|\mathbf h_K\|^2/\|\mathbf h_0\|^2$ 本身的均值与中位数。:numref:`sec_numerical_stability` 中的方差计算表明在任意深度都有 $\mathbb{E}[\|\mathbf h_K\|^2/\|\mathbf h_0\|^2]=1$。在 $K=50$、$d=32$ 下重复运行多次。为什么 $1{,}000$ 个网络的样本均值在 $1$ 附近如此剧烈地散落？为什么期望在此处不能描述典型网络？
   :exlabel:`ex_mdl-concentration-generalization-depth-norms`

<!--en:2c6ee064-->
1. [code] **随机投影保持距离**。● 设 $\mathbf A\in\mathbb{R}^{k\times d}$ 的元素独立服从 $\mathcal N(0,1/k)$。
    1. 证明对固定的 $\mathbf v\neq\mathbf 0$，比值 $\|\mathbf A\mathbf v\|^2/\|\mathbf v\|^2$ 与 $\|\mathbf g\|^2/k$（其中 $\mathbf g\sim\mathcal N(\mathbf 0,\mathbf I_k)$）同分布，从而由 :eqref:`eq_mdl-norm-concentration` 有 $P(|\|\mathbf A\mathbf v\|/\|\mathbf v\|-1|\geq\varepsilon)\leq
       2e^{-k\varepsilon^2/8}$。提示：做旋转使 $\mathbf v$ 沿第一坐标轴方向。
    1. 对 $n$ 个点，将 (a) 应用于 $n(n-1)/2$ 个差向量并套用并集界。证明只要 $k\geq(8/\varepsilon^2)\log(n^2/\delta)$（该界与 $d$ 无关），所有成对距离就会以至少 $1-\delta$ 的概率保持在 $1\pm\varepsilon$ 倍之内。这就是 Johnson–Lindenstrauss 引理。计算 $n=1{,}000$、$\varepsilon=0.3$、$\delta=0.05$ 时的数值。
    1. 在 $d=2{,}000$ 中抽取 $1{,}000$ 个标准高斯点进行验证。投影到 $k\in\{50,200,800\}$，报告所有点对上的最大畸变 $|\|\mathbf A(\mathbf x_i-\mathbf x_j)\|/\|\mathbf x_i-\mathbf x_j\|-1|$ 以及典型波动 $1/\sqrt{2k}$。请通过 Gram 矩阵 $\|\mathbf x_i-\mathbf x_j\|^2=\|\mathbf x_i\|^2+\|\mathbf x_j\|^2-2\, \mathbf x_i^\top\mathbf x_j$ 计算成对距离，而不要广播 $1{,}000\times1{,}000\times2{,}000$ 的数组。从点对数量的角度解释这两个数之间的比值。在 $k=200$ 时最大畸变就已经低于 $\varepsilon=0.3$，而 (b) 却要求大得多的 $k$。界中偏松的是哪一部分：常数 8 还是 $\log n$？
   :exlabel:`ex_mdl-concentration-generalization-johnson-lindenstrauss`

<!--en:75b62b2d-->
1. **Bernstein 不等式**。● 设 $X$ 是中心化随机变量，满足 $|X|\leq M$ 且 $\textrm{Var}(X)=\sigma^2$。
    1. 证明对 $k\geq2$ 有 $\mathbb{E}[X^k]\leq\sigma^2M^{k-2}$，从而对 $\lambda>0$ 有 $\mathbb{E}[e^{\lambda X}]\leq1+\sigma^2(e^{\lambda M}-1-\lambda M)/M^2$。
    1. 利用 $k!\geq2\cdot3^{k-2}$ 比较 $u^k/k!$ 与 $(u^2/2)(u/3)^{k-2}$，证明对 $0\leq u<3$ 有 $e^u-1-u\leq u^2/(2(1-u/3))$。结合 $1+y\leq e^y$ 推出对 $0<\lambda<3/M$ 有 $\mathbb{E}[e^{\lambda X}]\leq\exp(\lambda^2\sigma^2/(2(1-\lambda M/3)))$。
    1. 取 $\lambda=t/c$（其中 $c=\sigma^2+Mt/3$）对 $n$ 个此类变量的均值应用 Chernoff 方法。验证 $\lambda<3/M$ 且 $1-\lambda M/3=\sigma^2/c$，推出指数恰好为 $-nt^2/(2c)$，从而证得 :eqref:`eq_mdl-bernstein`。
    1. 证明 (b) 使 $X$ 在 :eqref:`eq_mdl-subexponential` 的意义下是参数为 $\nu^2=2\sigma^2$、$\alpha=2M/3$ 的次指数变量。
    1. 在 $n=10{,}000$、$\delta=0.05$ 下，证明在 0/1 结果的最坏方差 $\sigma^2=\tfrac14$ 处，Bernstein 界弱于 Hoeffding 界。方差低于多少时 Bernstein 界胜出？这对应怎样的错误率范围？
   :exlabel:`ex_mdl-concentration-generalization-bernstein`

<!--en:f64ec8df-->
[讨论](https://d2l.discourse.group/t/36834)

<!--en:7d99d695-->
集中不等式与高维测度<br>**Chernoff 方法 · Hoeffding 与 Bernstein 界 · 次高斯与次指数尾部 · 高斯薄球壳 · 近正交性**

<!--en:06612cd9-->
::: {.slide title="10,000 张图像中的 830 次错误：我们能相信均值吗？"}

<!--en:25d9aa8a-->
[动机与核心问题]{.kicker}

<!--en:dab830e9-->
- **渐近 CLT（$95\%$ 下 $\pm 0.54\%$）**：区间很窄，但仅在 $n \to \infty$ 时精确，且依赖代入估计 $\hat{\sigma}$。

<!--en:c93660e1-->
- **Chebyshev 多项式尾部（$\sigma^2 / nt^2 \le \delta$）**：在 $\delta = 0.05$ 时给出 $\pm 2.24\%$，而在 $\delta = 10^{-6}$ 时暴涨至毫无用处的 **$\pm 500\%$**。

<!--en:ee74bb73-->
- **指数集中（Hoeffding 与 Bernstein）**：在 $\delta = 0.05$ 时保证 **$\pm 1.36\%$**，在 $\delta = 10^{-6}$ 时保证 **$\pm 2.69\%$**（方差感知的 Bernstein 进一步收紧至 **$\pm 0.79\%$** 与 **$\pm 1.66\%$**）。

<!--en:043e3df1-->
::: {.slide title="为何 Chebyshev 的多项式尾部力不从心"}

<!--en:ef71b7c8-->
[多项式衰减 vs. 指数衰减]{.kicker}

<!--en:4d7da2fb-->
将 Markov 不等式应用于平方偏差 $(\bar{X} - \mu)^2$ 得到 Chebyshev 不等式 $P(\lvert\bar{X} - \mu\rvert \ge t) \le \frac{\sigma^2}{nt^2}$，其衰减速度仅为 $1/n$。在 $n$ 次均匀硬币抛掷中，对比 Chebyshev 界 $25/n$ 与精确二项尾概率 $P(\lvert\hat{p} - 0.5\rvert \ge 0.1)$ 即可见差距之悬殊：

<!--en:c56bfa83-->
- **$n = 1{,}000$ 时宽松八个数量级**：精确尾概率为 $2.7 \times 10^{-10}$，而 Chebyshev 仍允许 $2.5 \times 10^{-2}$；到 $n = 5{,}000$ 时，差距达到 $42$ 个数量级。

<!--en:0c067d13-->
- **为何仅靠二阶矩不够**：Chebyshev 对离散三点分布取等号；要突破 $1/n$，必须借助矩母函数同时利用*所有*高阶矩。

<!--en:d4f3ac01-->
::: {.slide title="Chernoff 方法：指数控制函数"}

<!--en:4493de6f-->
[一次性调动所有阶矩]{.kicker}

<!--en:dc12ae90-->
- **控制阶跃示性函数**：任意非负函数 $g(x) \ge \mathbf{1}\{x \ge t\}$ 都满足 $P(X \ge t) \le \mathbb{E}[g(X)]$。Markov 用 $x/t$，Chebyshev 用 $(x/t)^2$，而 Chernoff 对 $\lambda > 0$ 使用 $e^{\lambda(x-t)}$：
  $$P(X \ge t) = P\bigl(e^{\lambda X} \ge e^{\lambda t}\bigr) \le \inf_{\lambda > 0}\, e^{-\lambda t}\,\mathbb{E}\bigl[e^{\lambda X}\bigr]$$

<!--en:9de8a3fa-->
- **独立和分解为乘积**：对独立变量 $X_1, \dots, X_n$ 及和 $S = \sum_{i=1}^n X_i$，有 $\mathbb{E}[e^{\lambda S}] = \prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$，从而将指数转化为 $n$ 项之和。

<!--en:342228b7-->
::: {.slide title="推导实例：均匀硬币的指数尾部"}

<!--en:b20cf19b-->
[对中心化抛硬币使用 Chernoff 方法]{.kicker}

<!--en:7d72fb04-->
- **1. 单次抛掷 MGF 上界**：对 $Z_i \in \{-\frac{1}{2}, +\frac{1}{2}\}$，因 $(2k)! \ge 2^k k!$，有 $\mathbb{E}[e^{\lambda Z_i}] = \cosh(\lambda/2) \le e^{\lambda^2/8}$。

<!--en:8ec68eeb-->
- **2. 分解并优化**：对 $\sum_{i=1}^n Z_i \ge nt$ 应用 Chernoff 方法得 $\exp(-\lambda nt + n\lambda^2/8)$，在顶点 $\lambda^* = 4t$ 处取最小值 $e^{-2nt^2}$。

<!--en:6eb220c6-->
::: {.slide title="一般有界变量的 Hoeffding 引理"}

<!--en:fa12bedd-->
[界定累积量生成函数]{.kicker}

<!--en:5b9d4717-->
- **$[a, b]$ 上的最大方差**：支撑在 $[a, b]$ 上的任意分布都满足 $\operatorname{Var}(Y) \le (b-a)^2/4$。

<!--en:0b1ddfec-->
- **倾斜分布的曲率界**：对数 MGF $\psi(\lambda) = \log \mathbb{E}[e^{\lambda X}]$ 满足 $\psi(0) = \psi'(0) = 0$，且二阶导数 $\psi''(\lambda) = \operatorname{Var}_{q_\lambda}(X) \le (b-a)^2/4$，因此由泰勒定理得 $\psi(\lambda) \le \lambda^2(b-a)^2/8$。

<!--en:e9f994a0-->
::: {.slide title="有界独立和的 Hoeffding 不等式"}

<!--en:d72cf239-->
[有限样本尾部保证]{.kicker}

<!--en:1fa03902-->
将带 Hoeffding 引理的 Chernoff 方法应用于独立随机变量 $X_1, \dots, X_n \in [a, b]$，并在 $\lambda^* = \frac{4t}{(b-a)^2}$ 处最小化 $-\lambda nt + \frac{n\lambda^2(b-a)^2}{8}$，即得 **Hoeffding 不等式**：

<!--en:dc57133f-->
- **除有界性与独立性外零分布假设**：在任意有限样本量 $n$ 下成立，无需知道真实方差，也无需借助中心极限定理。

<!--en:b67b4fff-->
- **不等长区间推广**：当独立中心化变量满足 $Y_i \in [a_i, b_i]$ 时，各项 MGF 上界相乘，用 $\sum_{i=1}^n (b_i - a_i)^2$ 替换 $n(b-a)^2$：
  $$P\Biggl(\Biggl\lvert\sum_{i=1}^n Y_i\Biggr\rvert \ge s\Biggr) \le 2\exp\!\left(-\frac{2s^2}{\sum_{i=1}^n (b_i - a_i)^2}\right)$$

<!--en:6a149c06-->
::: {.slide title="用 Hoeffding 置信区间确定测试集规模"}

<!--en:a4984420-->
[评估的样本复杂度]{.kicker}

<!--en:d3343867-->
令失败概率 $2\exp\bigl(-\frac{2nt^2}{(b-a)^2}\bigr) = \delta$，解出半宽 $t$ 或样本量 $n$，即可获得以至少 $1 - \delta$ 概率成立的严格有限样本保证：

<!--en:e3f67938-->
- **基准测试集规模（$[a,b] = [0,1]$）**：以 $95\%$ 置信度（$\delta = 0.05$）将错误率保证在 $t = \pm 0.01$（$1\%$）以内，需要 $n = \frac{\log 40}{2 \cdot 10^{-4}} = 18{,}445$ 个测试样本（约为渐近高斯估算 $9{,}604$ 的两倍）。

<!--en:8f711513-->
- **极高置信度的对数代价**：将可靠性从 $\delta = 0.05$ 提升到 $\delta = 10^{-6}$，$\log(2/\delta)$ 增幅不到 $4\times$（$n = 72{,}544$ 个样本），而 Chebyshev 的 $1/\delta$ 缩放则需要 $2.5 \times 10^9$ 个样本。

<!--en:75c18040-->
::: {.slide title="代码中的尾部竞赛：精确二项分布 vs. Hoeffding"}

<!--en:63718f6d-->
[实验验证]{.kicker}

<!--en:c461ed69-->
- **平行的指数衰减**：在对数坐标轴上，Hoeffding 界 $2e^{-2nt^2}$ 与精确二项尾概率描出近乎平行的直线。

<!--en:2fc78b09-->
- **单次抛掷衰减率**：Hoeffding 每次抛掷下降 $2t^2 = 0.0200$ 奈特，与精确 Cramér–Chernoff KL 速率 $D_{\mathrm{KL}}(0.6 \,\|\, 0.5) = 0.0201$ 奈特吻合到 $1\%$ 以内。

<!--en:7a92d8e3-->
- **小 $n$ 区域（$n \le 13$）**：对于 $13$ 次抛掷中 $9$ 次正面（$t = 2.5/13$），Hoeffding 给出 $0.77$，精确尾概率为 $0.27$——任何不等式都无法从 $13$ 次抛掷中凭空造出证据。

<!--en:dae5ad76-->
::: {.slide title="次高斯随机变量与方差代理"}

<!--en:0478e0c1-->
[推广到有界支撑之外]{.kicker}

<!--en:ca128365-->
Hoeffding 的证明只要求中心化 MGF 受高斯 MGF 控制。称随机变量 $X$ 是具有*方差代理* $\sigma^2$ 的**次高斯**变量，若满足：

<!--en:c631f2bb-->
- **典型次高斯族**：(1) $\mathcal{N}(\mu, \sigma^2)$ 代理为 $\sigma^2$ 且取等号；(2) 由 Hoeffding 引理，任意有界变量 $X \in [a,b]$ 代理为 $\sigma^2 = (b-a)^2/4$；(3) Rademacher 符号 $\xi \in \{-1, +1\}$ 代理为 $\sigma^2 = 1$。

<!--en:26d0b8e1-->
- **平均下的保持性**：若 $X_1, \dots, X_n$ 独立且为 $\sigma^2$-次高斯，则 $\bar{X}$ 为 $(\sigma^2/n)$-次高斯，满足 $P(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t) \le 2e^{-nt^2/(2\sigma^2)}$。

<!--en:af786b82-->
- **为何 $\sigma^2$ 只是代理**：两边展开至 $O(\lambda^2)$ 可得 $\operatorname{Var}(X) \le \sigma^2$；对 $2\%$ 错误率的 $0/1$ 损失，$\operatorname{Var}(X) = 0.0196$ 比 Hoeffding 的最坏代理 $1/4$ 小 $12.7\times$。

<!--en:0aab8484-->
::: {.slide title="为何平方高斯变量仅是次指数的"}

<!--en:0142611c-->
[两段式 MGF 上界]{.kicker}

<!--en:19a017c3-->
- **$\lambda = 1/2$ 处的 MGF 极点**：对 $x_i \sim \mathcal{N}(0, 1)$，$\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = e^{-\lambda}/\sqrt{1 - 2\lambda}$ 在 $\lambda \ge 1/2$ 处发散，因此仅在 $|\lambda| \le 1/\alpha$ 内受 $e^{\lambda^2\nu^2/2}$ 控制。

<!--en:37ac7479-->
- **两种尾部状态**：小偏差 $t \le \nu^2/\alpha$ 处为无约束高斯尾部 $e^{-nt^2/(2\nu^2)}$；大偏差 $t > \nu^2/\alpha$ 处为边界截断的指数尾部 $e^{-nt/(2\alpha)}$。

<!--en:297be539-->
::: {.slide title="Bernstein 不等式：利用小方差"}

<!--en:3e831985-->
[方差感知的集中性]{.kicker}

<!--en:b1253bc2-->
当有界变量 $\lvert X_i - \mathbb{E}[X_i]\rvert \le M$ 同时具有小方差 $\operatorname{Var}(X_i) \le \sigma^2 \ll M^2$ 时，**Bernstein 不等式**同时追踪两阶矩，连接次高斯与次指数两种状态：

<!--en:f1a42811-->
- **弥合与 CLT 的差距**：在 $n = 10{,}000$ 张图像、$2\%$ 错误率下，用最坏真实方差 $(\hat{p}+t)(1-\hat{p}-t)$ 求解不动点方程，可得严格保证的半宽 **$\pm 0.43\%$**——比 Hoeffding 的 $\pm 1.36\%$ 紧 $3\times$ 以上。

<!--en:41b499c0-->
::: {.slide title="高维悖论：高斯分布空荡的众数"}

<!--en:8f65deb7-->
[R^d 中的测度集中]{.kicker}

<!--en:1ecc0192-->
- **$\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{784})$ 落在何处？**尽管密度 $(2\pi)^{-d/2}e^{-\|\mathbf{x}\|^2/2}$ 在原点 $\mathbf{0}$ 处最高，样本落入距原点距离 $14$ 以内的概率仅 $\approx 10^{-110}$。

<!--en:28b6c3fe-->
- **密度与球壳体积之争**：在半径为 $r = \|\mathbf{x}\|$ 的球壳上积分时，衰减的密度 $e^{-r^2/2}$ 要乘以剧增的表面积 $\propto r^{d-1}$：
  $$p(r) \propto r^{d-1}e^{-r^2/2}$$

<!--en:6e4a417a-->
- **薄球壳**：径向密度在 $r_{\mathrm{mode}} = \sqrt{d - 1} \approx \sqrt{d}$ 处达到峰值。在 $d = 784$ 时，几乎全部概率质量都集中在半径 $\sqrt{784} = 28.0 \pm 0.7$ 的薄球壳内。

<!--en:a6f048e8-->
::: {.slide title="定理：欧几里得范数的集中性"}

<!--en:6fd8061f-->
[薄球壳界]{.kicker}

<!--en:36ddef04-->
将 $\frac{1}{d}\|\mathbf{x}\|^2 = \frac{1}{d}\sum_{i=1}^d x_i^2$ 视为 $d$ 个独立平方高斯变量的样本均值，便把高维几何转化为了集中不等式：

<!--en:5f353713-->
1. **次指数坐标**：幂级数展开表明，当 $\lvert\lambda\rvert \le \frac{1}{4}$ 时 $\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = \frac{e^{-\lambda}}{\sqrt{1-2\lambda}} \le e^{2\lambda^2}$，因此每个 $x_i^2$ 都是 $(\nu = 2, \alpha = 4)$-次指数变量。

<!--en:088875f2-->
2. **平方范数集中性**：对 $n = d$ 和 $t = \varepsilon \le 1$ 应用次指数尾部界，得 $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|^2}{d} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2\exp\bigl(-\frac{d}{2}\min(\frac{\varepsilon^2}{4}, \frac{\varepsilon}{4})\bigr) = 2e^{-d\varepsilon^2/8}$。

<!--en:fce6c448-->
3. **从平方范数到范数**：记 $z = \|\mathbf{x}\|/\sqrt{d} \ge 0$，只要 $\lvert z - 1\rvert \ge \varepsilon$，因 $z + 1 \ge 1$ 必有 $\lvert z^2 - 1\rvert = \lvert z - 1\rvert(z + 1) \ge \varepsilon$。

<!--en:1a7c2330-->
::: {.slide title="跨所有维度保持恒定的球壳厚度"}

<!--en:4c33ac31-->
[半径 sqrt(d) 处的 O(1) 宽度]{.kicker}

<!--en:adabf65b-->
半径 $\sqrt{d}$ 附近的球壳有多厚？因为 $\mathbb{E}[x_i^4] = 3$，每个平方坐标的方差为 $\operatorname{Var}(x_i^2) = 3 - 1 = 2$，于是 $\operatorname{Var}(\|\mathbf{x}\|^2) = 2d$。在 $d$ 附近对平方根做线性化表明，球壳厚度与维度无关：

<!--en:2e9293c4-->
::: {.slide title="高维随机向量的近正交性"}

<!--en:9c71e6d5-->
[高维空间中的夹角]{.kicker}

<!--en:d40c5224-->
- **不等长区间 Hoeffding**：对单位向量 $\mathbf{u}$ 与随机符号 $\mathbf{x} \in \{\pm 1\}^d$，$Y_i = u_i x_i \in [-|u_i|, |u_i|]$ 满足 $\sum (2|u_i|)^2 = 4$，使 $\langle\mathbf{x}, \mathbf{u}\rangle = O(1)$ 而 $\|\mathbf{x}\| = \sqrt{d}$。

<!--en:14e713ce-->
- **嵌入基线（$d = 784$）**：随机向量的 $\mathrm{sd}(\cos) = 1/\sqrt{784} = 0.036$（$90^\circ \pm 2.1^\circ$），因此 $\cos = 0.30$ 是 $>8\sigma$ 的显著信号。

<!--en:3a081a62-->
::: {.slide title="装入指数级数量的准正交向量"}

<!--en:080ca3c6-->
[R^d 中的并集界]{.kicker}

<!--en:6122c253-->
- **严格正交 vs. 准正交容量**：严格正交（$\cos = 0$）在 $\mathbb{R}^d$ 中最多只能容纳 $m = d$ 个向量。

<!--en:0be357c1-->
- **$\mathbb{R}^{784}$ 中的指数级空间**：允许 $|\cos| < \varepsilon$ 时，在 $\varepsilon = 0.2$ 下可容纳 $m \approx 570$ 个向量，在 $\varepsilon = 0.3$ 下可容纳 **$m \approx 10^7$ 个向量**（$\delta = 0.05$）。

<!--en:0a1541d6-->
::: {.slide title="成对欧几里得距离对比度的坍缩"}

<!--en:c7cd27e8-->
[最近邻的维度灾难]{.kicker}

<!--en:0e182179-->
对于两个独立高斯向量 $\mathbf{x}, \mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$，其差服从 $\mathbf{x} - \mathbf{y} \sim \mathcal{N}(\mathbf{0}, 2\mathbf{I}_d)$，因此 $\|\mathbf{x} - \mathbf{y}\| / \sqrt{2d}$ 以尾部 $2e^{-d\varepsilon^2/8}$ 集中在 $1$ 附近：

<!--en:23e97b6c-->
- **所有随机点趋于等距**：对 $\binom{n}{2}$ 对点应用并集界，只要 $d \ge \frac{8}{\varepsilon^2}\log(n^2/\delta)$，$n$ 个随机点的所有成对距离都落在 $(1 \pm \varepsilon)\sqrt{2d}$ 内。在 $d = 2000$ 时，$200$ 个随机邻居中距离最远的仅比最近的远 $8\%$。

<!--en:a21608bc-->
::: {.slide title="启示 1：跨深度的权重初始化"}

<!--en:d2b593aa-->
[LeCun 与 He 初始化波动]{.kicker}

<!--en:73ae2fbd-->
- **单层波动**：在 He 初始化（$W_{ij} \sim \mathcal{N}(0, 2/d)$）下，宽度为 $d$ 的 ReLU 层在 $d = 512$ 时的波动为 $\operatorname{sd}(\rho_k) = \sqrt{5/d} \approx 10\%$。

<!--en:94c20c94-->
- **深宽比 $K/d$**：跨越深度 $K$ 时，$\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$，需要 $K \ll d$（或层归一化 / 残差连接）来防止范数漂移。

<!--en:3c004577-->
::: {.slide title="Johnson–Lindenstrauss 与球面潜码弧"}

<!--en:3a8e1700-->
[随机投影与生成式插值]{.kicker}

<!--en:dabb05d0-->
- **Johnson–Lindenstrauss 投影**：元素独立服从 $\mathcal{N}(0, 1/k)$ 的随机矩阵 $\mathbf{A} \in \mathbb{R}^{k \times d}$ 在 $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ 时（与 $d$ 无关）可将 $n$ 个点的全部成对距离保持在 $1 \pm \varepsilon$ 之内。

<!--en:8d89c60e-->
- **球面插值（Slerp）vs. 线性插值（Lerp）**：由于 $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ 范数 $\approx \sqrt{d}$、夹角 $\theta \approx 90^\circ$，其线性中点范数为 $\sqrt{d/2} \approx 0.71\sqrt{d}$（落入空旷内部），而 Slerp 始终停留在 $\sqrt{d}$ 训练球壳上。

<!--en:7defc6e1-->
::: {.slide title="陷阱：单均值界在选择之后失效"}

<!--en:112320e6-->
[通往一致收敛的桥梁]{.kicker}

<!--en:e7b1ad81-->
本节中的每一条集中不等式（Hoeffding、Bernstein 以及次指数范数界）都依赖一个关键前提：

<!--en:364316d4-->
**固定变量假设**：求平均的对象（测试集上的分类器 $f$，或被投影的向量 $\mathbf{v}$）必须在抽取随机样本 $S$ **之前**选定并固定。

<!--en:52e80efc-->
- **训练与模型选择时会发生什么？**学习算法审视数据集 $S$，评估成千上万乃至无穷多个候选函数 $f \in \mathcal{F}$，并挑选经验最优者 $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$。

<!--en:6309428f-->
- **最小值的选择偏差**：即使每个候选函数的真实风险都是 $R(f) = 0.5$，在 $n = 100$ 个样本上从 $1{,}000$ 个经验均值中取最小者也会系统性地落到 $0.34$ 附近。要为依赖数据的选择 $\hat{f}$ 提供保证，就需要整个函数类 $\mathcal{F}$ 上的**一致收敛**（§{sec_mdl-generalization-bounds}）。

<!--en:6b26f071-->
::: {.slide title="集中尾部界比较"}

<!--en:c231a18c-->
[Markov、Chebyshev、Hoeffding、Bernstein、次指数]{.kicker}

<!--en:09ad8349-->
- **多项式 vs. 指数**：Markov（$1/\delta$）与 Chebyshev（$1/(\delta t^2)$）仅用一两阶矩，在 $\delta$ 很小时急剧发散。

<!--en:2eca162f-->
- **MGF 驱动的指数尾部**：次指数、Hoeffding 与 Bernstein 界借助 $e^{\lambda X}$ 调动全部阶矩，使样本量仅按 $\log(2/\delta)$ 对数增长。

<!--en:ad068ac1-->
- **方差感知**：Bernstein 用真实方差 $\sigma^2$ 替换了 Hoeffding 的最坏取值跨度 $(b-a)^2$。

<!--en:650b2a69-->
::: {.slide title="概念检验：集中性与高维空间"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:9fe435dd-->
1. **$99\%$ 置信度下的测试集规模**：对 $0/1$ 分类损失使用 Hoeffding 不等式，需要多少个留出测试样本才能以 $99\%$ 置信度（$\delta = 0.01$）保证经验准确率与真实准确率之差在 $\pm 1\%$（$t = 0.01$）以内？

<!--en:2ccf0686-->
2. **潜码弦中点 vs. 球壳**：将两个独立潜向量 $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{512})$ 线性平均得到中点 $\mathbf{z}_{\mathrm{mid}} = \frac{1}{2}(\mathbf{z}_1 + \mathbf{z}_2)$。$\mathbf{z}_1$、$\mathbf{z}_2$ 和 $\mathbf{z}_{\mathrm{mid}}$ 的典型欧几里得范数分别是多少？

<!--en:2c616021-->
3. **低错误率下 Bernstein 为何胜过 Hoeffding**：对于在 $n = 10{,}000$ 张图像上错误率为 $1\%$ 的分类器，为什么 Hoeffding 的置信区间比 Bernstein 宽 $3\times$ 以上？

<!--en:557b98b6-->
**解答**：

<!--en:9f10097e-->
1. $n \ge \frac{\log(2/\delta)}{2t^2} = \frac{\log(200)}{2 \times 10^{-4}} \approx \frac{5.2983}{0.0002} = 26{,}492$ 个测试样本。

<!--en:32922eda-->
2. 典型抽样的范数为 $\|\mathbf{z}_1\| \approx \|\mathbf{z}_2\| \approx \sqrt{512} \approx 22.6 \pm 0.7$，而 $\mathbf{z}_{\mathrm{mid}} \sim \mathcal{N}(\mathbf{0}, \frac{1}{2}\mathbf{I}_{512})$ 的典型范数为 $\sqrt{256} = 16.0 \pm 0.5$，比训练球壳低了 $9$ 个以上球壳标准差。

<!--en:6e025eb4-->
3. Hoeffding 对所有 $[0,1]$ 变量统一使用最坏方差代理 $\sigma^2 = 1/4 = 0.25$（仅在 $p = 0.5$ 时达到），而 Bernstein 使用真实 Bernoulli 方差 $\sigma^2 = 0.01 \times 0.99 \approx 0.01$，小了 $25\times$。

<!--en:9a38c6d0-->
::: {.slide title="小结：集中性与高维几何"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:f932efc8-->
| 概念 | 数学形式 | 统计与深度学习作用 |

<!--en:dd3c7004-->
| **Chernoff 方法** | $P(S \ge nt) \le \inf_{\lambda > 0} e^{-\lambda nt}\prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$ | 将独立和转化为 MGF 乘积以获得指数衰减 |

<!--en:067ca1ef-->
| **Hoeffding 不等式** | $\lvert\bar{X} - \mu\rvert \le (b-a)\sqrt{\frac{\log(2/\delta)}{2n}}$（概率 $\ge 1-\delta$） | 无分布假设的有限样本误差棒；$\log(1/\delta)$ 支撑并集界 |

<!--en:1858ddd2-->
| **Bernstein 不等式** | $P(\lvert\bar{X} - \mu\rvert \ge t) \le 2\exp\!\left(-\frac{nt^2}{2(\sigma^2 + Mt/3)}\right)$ | 当误差方差 $\sigma^2 \ll (b-a)^2/4$ 时显著收紧置信区间 |

<!--en:c29b407a-->
| **高斯薄球壳** | $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|}{\sqrt{d}} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2e^{-d\varepsilon^2/8}$；$\operatorname{sd}(\|\mathbf{x}\|) \approx \frac{1}{\sqrt{2}}$ | $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ 集中在半径 $\sqrt{d}$、厚度 $O(1)$ 的球壳上；需用 Slerp |

<!--en:ec227f4e-->
| **近正交性** | $P(\lvert\cos(\mathbf{x}, \mathbf{u})\rvert \ge \varepsilon) \le 2e^{-d\varepsilon^2/2}$ | $\mathbb{R}^d$ 中可容纳指数级数量（$e^{d\varepsilon^2/4}$）的准正交方向 |

<!--en:e2b04a0d-->
| **深度与随机投影** | $\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$；JL $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ | 解释为何 He 初始化需要 $K \ll d$ 及 $O(\log n)$ 维投影可保距 |
