<!--en:aa79663f-->
# 一致收敛与泛化

<!--en:5367ada9-->
上一节展示了如何为基于数据计算的均值加上误差棒：在 10,000 张留出图像上评估的分类器，以 95% 置信度其真实错误率落在测试错误率上下约 1.4 个百分点之内。然而这一保证依赖一个极易被忽视的前提：分类器必须在抽取测试图像*之前*就已经固定。实践中我们很少如此行事——我们往往训练多种配置、查看它们的验证集分数，然后留下最好的那个。我们报告的分数属于一场竞赛的胜者，而胜者在一定程度上只是在样本上运气最好的配置。

<!--en:e3a4c85d-->
:numref:`chap_classification_generalization` 介绍了这一问题以及 Vapnik 与 Chervonenkis 提出的对策 :cite:`Vapnik.Chervonenkis.1971`：要求保证对所有候选函数同时成立，从而自动覆盖学习器最终挑出的那一个。当候选列表有限时，界仅随候选数量的对数放宽。这里我们先简要回顾有限函数类的结果，并配以一个具体实验来展示其中可供挑选的“运气”究竟有多大：把 1,000 枚均匀硬币各抛 100 次，保留正面次数最多的一枚。它会出现多少次正面？

<!--en:54d68adb-->
不过，本节的核心是我们实际训练的无穷函数类。针对这类函数类，后来的理论提出以函数类拟合纯抛硬币标签的能力来度量其丰富程度，即 *Rademacher 复杂度*（Rademacher complexity）。这一度量解释了为何线性模型的容量取决于权重范数而非参数数量，也揭示了一致收敛的边界所在——当模型灵活到足以拟合随机标签时（如正文中的深度网络），一致收敛便不再有效。在最后一部分，我们将在一个简单到每个环节都可闭式计算的模型中重访 :numref:`subsec_double_descent` 的双下降实验。

<!--en:0024ab22-->
## 一致收敛

<!--en:0d42aa0c-->
在测试集上评估固定模型与训练学习器，差别仅仅在于两个事件的先后顺序：选择函数与抽取样本。下面我们衡量颠倒这一顺序会对分数造成多大扭曲，以及当选择依赖样本时我们需要多出多少数据。

<!--en:e2cfd7e7-->
### 众多硬币中的最优者

<!--en:60c5decf-->
首先用本节通篇使用的记号写出单函数保证。样本 $S=\{(\mathbf x_1,y_1),\ldots,(\mathbf x_n,y_n)\}$ 由来自未知分布的 $n$ 次独立抽样组成，取值于 $[0,1]$ 的损失 $\ell$ 为每次预测打分，例如 0-1 损失（预测错误取 $1$，否则取 $0$）。

<!--en:43122124-->
函数 $f$ 的*经验风险*（empirical risk）是它在样本上的平均损失 $\hat R(f)=\frac1n\sum_{i=1}^n\ell(f(\mathbf x_i),y_i)$，而其*风险*（risk）是在新抽样上的期望损失 $R(f)=\mathbb{E}[\ell(f(\mathbf x),y)]$。（对于 0-1 损失，它们分别对应正文中的经验误差 $\epsilon_\mathcal{S}(f)$ 与总体误差 $\epsilon(f)$。）当 $f$ 在抽取 $S$ 之前固定时，$\hat R(f)$ 是 $n$ 个取值于 $[0,1]$、均值为 $R(f)$ 的独立项的均值。因此由 Hoeffding 不等式（:numref:`sec_mdl-concentration-generalization`），$P(|\hat R(f)-R(f)|\ge t)$ 不超过 $2e^{-2nt^2}$。令失败概率为 $\delta=0.05$ 并解出 $t$，得到半宽 $\sqrt{\log(2/\delta)/(2n)}$，正文称之为 Hoeffding 半径。当 $n=10{,}000$ 时该值为 $0.0136$，即上文提到的 1.4 个百分点。

<!--en:650361e3-->
学习器则颠倒了事件顺序：它在函数类 $\mathcal F$ 中搜索，并返回在观测样本上经验风险 $\hat R$ 最小的预测器 $\hat f$。每个 $\hat R(f)$ 都会在真实风险 $R(f)$ 附近波动，而学习器自然会挑中那个恰好出现有利随机波动的函数。由于 $\hat R(\hat f)$ 是众多随机波动量中的最小值，逐个对固定 $f$ 成立的不等式不再覆盖它。

<!--en:431042e8-->
我们的抛硬币实验直观展示了这种选择效应可以有多大。假设把 $k=1{,}000$ 枚均匀硬币各抛 $m=100$ 次。对于事先指定的单枚硬币，在 $\delta=0.05$ 下 Hoeffding 不等式允许正面比例偏离 $\sqrt{\log 40/200}=0.136$，因此该硬币以至少 95% 的概率落在 37 到 63 次正面之间（精确概率为 99.3%）。然而 1,000 枚硬币中的最优者并不享有这种保证。让我们将实验重复 2,000 次，测量胜出硬币偏离了多远，以及它逃出单硬币置信带的频率有多高。

<!--en:b11c94e4-->
在典型一次实验中，表现最好的硬币会出现 66 次正面；十次实验中有九次落在 64 到 69 次之间。它在 96% 到 97% 的运行中都会逃出单硬币置信带——也就是说，对每枚事先指定的硬币都成立的保证，用在事后挑选的硬币上几乎次次失效。这些硬币没有一枚有偏；胜出者之所以偏离 16 个百分点，纯粹是因为我们检视了 1,000 次随机波动并留下了最大的那一次。

<!--en:da2dd7ac-->
:numref:`fig_mdl-gen-best-of-many` 让原因一目了然。任意单枚硬币越过置信带上沿的概率只有 $0.0033$，单独看是罕见事件；但在 1,000 枚硬币中，期望会有约 $3.3$ 枚越过上沿。单枚硬币几乎永不触及的尾部，一旦抛出一千枚硬币，就会变得拥挤不堪。

<!--en:f40b6f2c-->
![1,000 枚均匀硬币各抛 100 次后正面比例的期望直方图（对数坐标）。尽管单硬币 95% Hoeffding 置信带覆盖了 99% 的硬币，但期望仍有约 3.3 枚硬币越过其上沿，且最优硬币通常落在 0.66 附近。覆盖全部 1,000 枚硬币的更宽并集界置信带则能涵盖最优硬币。](../img/mdl-prob-gen-best-of-many.svg)

<!--en:d5b4d039-->
在验证集上做模型选择只是换了标签的同一个实验：每种配置就是一枚硬币，每个验证样本就是一次抛掷。尽管不同验证配置共享同一批样本且真实错误率各不相同，与我们相互独立的均匀硬币有所区别，但我们接下来推导的界既不要求候选模型之间相互独立，也不要求它们均值相等。

<!--en:1b67ed81-->
那么，怎样才能获得仍然覆盖所选函数的保证？假设整个函数类上的最大偏差

<!--en:a8287891-->
至多为 $t$。那么每个函数的经验风险都在其真实风险的 $t$ 范围之内，学习器挑出的那个函数自然也不例外。针对这一上确界的界称为*一致收敛*（uniform convergence）界 :cite:`Vapnik.Chervonenkis.1971`。只要在数据到来之前对所有候选函数同时成立保证，那么看到数据后再做选择就是安全的，因为无论我们挑选哪一个候选函数，它都已被涵盖在内（:numref:`fig_mdl-gen-uniform-sup`）。

<!--en:19bf688f-->
![一致收敛。对于函数类中的每一个函数，经验风险 $\hat R(f)$（橙色）都同时保持在真实风险 $R(f)$（蓝色）的 $t$ 范围之内。学习器选择经验风险的极小点 $\hat f$，它位于真实风险下方的一处低谷中。该置信带同样覆盖了这个函数，因此有 $R(\hat f)\le\hat R(\hat f)+t$。](../img/mdl-prob-gen-uniform-sup.svg)

<!--en:3af55a6f-->
### 有限函数类与并集界

<!--en:7ff93c45-->
最简单的情形是事先固定的有限候选列表，例如预先设定的超参数网格。正文在 :numref:`chap_classification_generalization` 中已经给出了这一情形的结果，而其证明只需两行。Hoeffding 不等式将单个固定 $f$ 偏离 $t$ 或更多的概率界定为不超过 $2e^{-2nt^2}$。对全部 $|\mathcal F|$ 个候选函数套用并集界（:numref:`sec_mdl-concentration-generalization`），可知*任意*一个候选函数偏离 $t$ 或更多的概率不超过 $2|\mathcal F|e^{-2nt^2}$。令这一总失败概率等于 $\delta$ 并解出 $t$，便得到第一条一致收敛定理：对于取值于 $[0,1]$ 的损失和大小为 $n$ 的独立同分布样本，以至少 $1-\delta$ 的概率，

<!--en:77248975-->
与评估单个固定函数相比，在 $|\mathcal F|$ 个候选函数中挑选，仅仅是在根号内多加了一项 $\log|\mathcal F|$，仅此而已。

<!--en:c8457aa8-->
在我们的抛硬币实验中，取 $|\mathcal F|=1{,}000$ 和 $n=100$，得半宽 $\sqrt{\log(2{,}000/0.05)/200}=0.230$，因此以至少 95% 的概率，每一枚硬币（包括胜出硬币）都落在 27 到 73 次正面之间。诚然，这个界偏保守：至少有一枚硬币落出 27 到 73 次之外的真实概率约为 0.17%，远低于 5% 的预算。这 30 倍的余量几乎全部来自单硬币上的 Hoeffding 不等式——单枚硬币落出该范围的真实概率为 $1.7\times10^{-6}$，而 Hoeffding 允许 $5\times10^{-5}$；对于罕见的独立事件，并集界本身其实非常紧致。无论保守与否，这条置信带是有效的，而单硬币置信带则无效。

<!--en:f5523c2f-->
对于包含 10,000 个样本的验证集，正文记录了对应的半宽：单个函数为 $0.014$，一百万个函数为 $0.030$。从 :eqref:`eq_mdl-finite-class` 解出样本量 $n$，能让搜索的代价更加一目了然：

<!--en:387316c5-->
$\log|\mathcal F|$ 每增加 1 个单位，就需要多出 $1/(2t^2)$ 个样本。在容差 $t=0.01$ 下，候选模型数量翻倍只需额外付出 $\log 2/(2\cdot 10^{-4})\approx3{,}500$ 个验证样本。

<!--en:c5452f15-->
这种对数依赖正是 Hoeffding 指数尾部的直接馈赠。倘若改用 Chebyshev 不等式（注意 $[0,1]$ 损失的方差至多为 $\tfrac14$），同样的并集界只会给出 $t=\sqrt{|\mathcal F|/(4n\delta)}$。对于 10,000 个样本、$\delta=0.05$ 下的 2,000 种配置，Chebyshev 给出 $t=1$，横跨整个损失范围、毫无信息量；而 Hoeffding 给出的是 $t=0.024$。

<!--en:a950a4c0-->
该证明在第一步就依赖一条关键假设：候选类 $\mathcal F$ 必须在抽取样本之前固定。公开基准排行榜一旦出现每次新提交都参考了先前提交测试分数的情形，就会违反这一假设 :cite:`Dwork.Feldman.Hardt.ea.2015`。只要候选模型自适应于留出集，误差保证就会从 $k$ 个固定候选时的 $\sqrt{\log k/n}$ 量级退化为由 $k$ 个随机猜测器构造自适应多数投票时的 $\sqrt{k/n}$ 量级（练习 :exref:`ex_mdl-concentration-generalization-leaderboard-attack`）。

<!--en:8376d04b-->
## Rademacher 复杂度

<!--en:975406ed-->
我们实际训练的函数类是无穷的。每个权重向量 $\mathbf w\in\mathbb{R}^d$ 都定义了一个不同的线性分类器，而对无穷多个事件取并集界毫无意义。经典学习理论通过两种思路绕过这一障碍：用有限个代表函数近似整个类（覆盖数），或者计算该类在 $n$ 个点上能实现多少种不同标注（VC 维，见 :numref:`chap_classification_generalization` 的概述）。这里我们采取一种更直接的方法 :cite:`Bartlett.Mendelson.2002`，它提出了一个任何实践者都能亲手检验的可操作问题：该函数类拟合纯噪声的能力有多强？

<!--en:893148e5-->
本节的两条核心定理都在这一部分：一致收敛定理 :eqref:`eq_mdl-rademacher-bound`，以及范数有界线性模型的复杂度界 $Br/\sqrt n$ :eqref:`eq_mdl-linear-rademacher`。其中唯一精妙的一步是第一条定理证明中的对称化论证。

<!--en:eebb0e93-->
### 与随机符号的相关性

<!--en:6db7a048-->
如果一个函数类能拟合毫无信号的标签，它就同样能轻而易举地拟合真实标签中的噪声，此时其经验风险几乎不能反映真实风险。为了测试函数类记忆噪声的容量，我们向它喂入虚构的随机标签。设 $\varepsilon_1,\ldots,\varepsilon_n$ 是独立的均匀随机符号，每个以概率 $\tfrac12$ 取 $+1$ 或 $-1$；它们称为 *Rademacher 变量*。对于给定的符号向量 $\boldsymbol\varepsilon$，平均值 $\frac1n\sum_i\varepsilon_if(\mathbf x_i)$ 度量了 $f$ 在样本上与这些符号的契合程度，而在 $f\in\mathcal F$ 上取上确界则度量了该函数类能达到的最佳相关性。

<!--en:3d9f4acc-->
**定义**。实值函数类 $\mathcal F$ 在样本点 $S=(\mathbf x_1,\ldots,\mathbf x_n)$ 上的*经验 Rademacher 复杂度*（empirical Rademacher complexity）定义为该函数类与随机符号所能达到的最佳相关性的期望：

<!--en:7e4707d5-->
而其 *Rademacher 复杂度* $\mathfrak R_n(\mathcal F)=\mathbb{E}_S[\widehat{\mathfrak R}_S(\mathcal F)]$ 则是该量在大小为 $n$ 的随机样本上的平均。

<!--en:4ae16202-->
能够匹配任意符号模式的函数类得分高，自由度很小的函数类得分接近零。具体的上限取决于函数的取值范围。若每个 $f\in\mathcal F$ 都取值于 $[-1,1]$，则每次相关性至多为 $1$；映入 $[-1,1]$ 的*全体*函数类在互异样本点上对每种符号模式取 $f(\mathbf x_i)=\varepsilon_i$ 即可达到 $1$。对于取值于 $[0,1]$ 的函数类，最大可能复杂度为 $\tfrac12$：最优选择是在 $\varepsilon_i=+1$ 处取 $f(\mathbf x_i)=1$、其余处取 $0$，得分为正号比例，其平均值为 $\tfrac12$。无界函数类（例如稍后研究的线性函数）则没有这样的上限：只要它能在样本上插值任意符号模式，其复杂度就至少为 $1$，甚至可以更大。

<!--en:65c2aae9-->
为了对数值量级建立直观感受，考虑最简单的非平凡函数类：两个常函数 $\{+1,-1\}$。它与符号向量的最佳相关性为 $\max(\bar\varepsilon,-\bar\varepsilon)=|\bar\varepsilon|$，其中 $\bar\varepsilon$ 是符号的样本均值。当 $n=2$ 时，四种等可能模式 $(+,+),(+,-),(-,+),(-,-)$ 给出 $|\bar\varepsilon|=1,0,0,1$，因此 $\widehat{\mathfrak R}_S=\tfrac12$。当 $n=4$ 时，符号和以概率 $\tfrac2{16}$ 为 $\pm4$、以概率 $\tfrac8{16}$ 为 $\pm2$、其余为 $0$，因此 $\widehat{\mathfrak R}_S=\tfrac38$。当 $n$ 较大时，$\bar\varepsilon$ 近似服从均值 $0$、方差 $1/n$ 的正态分布，因此 $\widehat{\mathfrak R}_S\approx\sqrt{2/(\pi n)}$；在 $n=100$ 时精确值为 $0.0796$，正态近似给出 $0.0798$。哪怕只有两个函数的类，与噪声的相关性也会按 $1/\sqrt n$ 衰减，这纯粹是因为 $n$ 个随机符号的均值本身就在这一尺度上波动。相比之下，单点类 $\{f\}$ 的复杂度为 $0$：既然别无选择，就有 $\mathbb{E}[\frac1n\sum_i\varepsilon_if(\mathbf x_i)]=0$。

<!--en:f47f10d7-->
对于线性类，最佳相关性有清晰的几何解释，如 :numref:`fig_mdl-gen-rademacher` 所预告：它等于输入向量带符号之和的长度除以 $n$。我们将在 :numref:`subsec_mdl-linear-class` 中证明这一点。

<!--en:e954f19e-->
![平面上八个单位向量与单位范数线性函数类的 Rademacher 复杂度。(a) 对于单个符号模式，实心点表示 $+1$，空心点表示 $-1$。最佳相关性由沿带符号和 $\mathbf s=\sum_i\varepsilon_i\mathbf x_i$ 方向的单位权重向量 $\mathbf w^*$ 达到，数值等于 $\|\mathbf s\|/n=0.27$。(b) 全部 256 种符号模式下最佳相关性的精确分布。其均值——即经验 Rademacher 复杂度——为 0.316，对比正文证明的上界 $Br/\sqrt n=0.354$。](../img/mdl-prob-gen-rademacher.svg)

<!--en:f2e9129f-->
取值于 $[-1,1]$ 的有限函数类满足 *Massart 引理*：$\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$（练习 :exref:`ex_mdl-concentration-generalization-massart-l1`），因此其复杂度仅随函数数量呈对数增长。更一般地，Rademacher 复杂度刻画了函数类在实际样本点上的变化自由度，而不管它有多少参数或成员。

<!--en:a2d98617-->
### 一致收敛定理

<!--en:c0368e92-->
现在我们可以证明，Rademacher 复杂度控制着整个函数类上经验风险与真实风险之间的最大差距。首先需要做一点记号区分，因为预测器与损失分属不同的函数类。*预测器类* $\mathcal F$ 包含我们拟合的模型，而我们比较均值时针对的对象是损失。因此我们定义*损失类*

<!--en:d38e7f64-->
其函数取值于 $[0,1]$。记带标签样本为 $z=(\mathbf x,y)$，对 $g\in\mathcal G$ 定义 $R(g)=\mathbb{E}[g(z)]$ 与 $\hat R_S(g)=\frac1n\sum_ig(z_i)$。预测器的风险就是其对应损失函数的风险。

<!--en:6262cf92-->
**命题（基于 Rademacher 复杂度的一致收敛）**:cite:`Bartlett.Mendelson.2002`。*设 $S=(z_1,\ldots,z_n)$ 为独立同分布样本，$\mathcal G$ 是取值于 $[0,1]$ 的函数类。则以至少 $1-\delta$ 的概率，*

<!--en:e1bcacc5-->
注意，这一上界与有限类界具有完全相同的三段式结构：训练样本上的经验风险、度量函数类丰富程度的复杂度项，以及哪怕只评估单个固定函数也会出现的置信项。此处丰富度项正是函数类拟合随机符号能力的两倍。

<!--en:dc1ff9dc-->
**证明**。我们分三步先界定最坏差距的期望 $\mathbb{E}_S\bigl[\sup_g(R(g)-\hat R_S(g))\bigr]\le2\mathfrak R_n(\mathcal G)$；高概率结论随后由集中不等式得出。

<!--en:50bc79b0-->
I. *幽灵样本*。引入样本 $S$ 的一个独立副本 $S'=(z'_1,\ldots,z'_n)$，它仅作为证明中的分析工具。由于 $R(g)=\mathbb{E}_{S'}[\hat R_{S'}(g)]$，且期望的上确界总不超过上确界的期望，我们有

<!--en:e9708118-->
未知的总体风险由此被替换为一份新样本上的经验风险。

<!--en:6e399da0-->
II. *符号交换*。交换 $z_i$ 与 $z'_i$ 完全不改变 $(S,S')$ 的联合分布，因为两个点是从同一分布独立抽取的。然而这一交换会同时将所有 $g\in\mathcal G$ 的第 $i$ 项差值 $g(z'_i)-g(z_i)$ 取反。因此，对任意固定的符号选择 $\varepsilon_1,\ldots,\varepsilon_n\in\{-1,+1\}$，将第 $i$ 项差值乘以 $\varepsilon_i$ 都不会改变 :eqref:`eq_mdl-symmetrization` 右端的值。对随机符号取平均同样不会改变它：

<!--en:41b59aef-->
III. *拆分*。由于和的上确界不超过上确界之和，右端以如下表达式为上界：

<!--en:b18ef4ec-->
因为 $-\boldsymbol\varepsilon$ 与 $\boldsymbol\varepsilon$ 同分布，两个期望都等于 $\mathfrak R_n(\mathcal G)$。因子 $2$ 正源于这次拆分。

<!--en:c06c8e6e-->
为了从期望过渡到高概率界，定义 $\Phi(S)=\sup_g(R(g)-\hat R_S(g))$。替换单个样本点 $z_i$ 最多使每个经验风险 $\hat R_S(g)$ 变化 $1/n$（因为 $g$ 取值于 $[0,1]$），从而最多使上确界 $\Phi(S)$ 变化 $1/n$。*McDiarmid 不等式* :cite:`McDiarmid.1989` 将 Hoeffding 不等式从求和推广到任何单个输入变动幅度有限的函数，直接给出 $P(\Phi-\mathbb{E}\Phi\ge t)\le e^{-2nt^2}$（练习 :exref:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`）。令右端等于 $\delta$ 并结合 $\mathbb{E}\Phi\le2\mathfrak R_n(\mathcal G)$，即得 :eqref:`eq_mdl-rademacher-bound`。$\blacksquare$

<!--en:b40be63d-->
这一*对称化*（symmetrization）论证的直觉异常清晰。幽灵样本充当总体的替身。由于真实样本点与幽灵样本点可交换，对调任意一对都不改变分布；一旦将这些对调随机化，剩下的就只有抛硬币：训练风险与总体风险之间的最坏差距，完全由函数类追逐随机符号的能力所支配。

<!--en:48dc4a70-->
还有一个实践细节需要补齐。定理用期望复杂度 $\mathfrak R_n(\mathcal G)$ 陈述，但在真实数据集上我们只能计算手头样本上的经验复杂度 $\widehat{\mathfrak R}_S(\mathcal G)$。由于改变单个样本点同样最多使 $\widehat{\mathfrak R}_S(\mathcal G)$ 变动 $1/n$，再次应用 McDiarmid 不等式即可在 :eqref:`eq_mdl-rademacher-bound` 中用 $\widehat{\mathfrak R}_S(\mathcal G)$ 替代 $\mathfrak R_n(\mathcal G)$，代价是将置信项放宽为 $3\sqrt{\log(2/\delta)/(2n)}$。下文的数值检验采用的正是这一经验形式。

<!--en:0615e51f-->
在极端情形下检验定理总是有益的。对于单点类，$\mathfrak R_n=0$，:eqref:`eq_mdl-rademacher-bound` 直接退化为单侧 Hoeffding 界。对于有限类，Massart 引理还原了 :eqref:`eq_mdl-finite-class` 的形式，只是常数偏松：对 10,000 个样本上的 2,000 种配置，单是复杂度项就达 $2\sqrt{2\log 2000/n}=0.078$，而并集界的整个半宽只有 $0.024$。Rademacher 复杂度在有限类上付出常数倍代价，换取的是轻松处理无穷类的能力。对于二元分类器，计算在 $n$ 个点上可实现的标注数可将 $\mathfrak R_n$ 界定为常数乘以 $\sqrt{d_{\mathrm{VC}}\log n/n}$ :cite:`boucheron2005theory`，其中 $d_{\mathrm{VC}}$ 是正文中的 VC 维，即该函数类能够实现全部可能标注的最大点数。

<!--en:c8ad57b7-->
在另一极端，任意取值于 $[0,1]$ 的损失类都满足 $\mathfrak R_n(\mathcal G)\le\tfrac12$。一旦取等，复杂度项 $2\mathfrak R_n(\mathcal G)$ 等于 $1$，界就变得空洞，允许任意不超过 100% 的风险。对于取值于 $\{-1,+1\}$、采用 0-1 损失 $g(\mathbf x,y)=(1-yf(\mathbf x))/2$ 的二元分类器，损失复杂度与预测器复杂度之间恰好差一个因子 2。展开相关性得 $\sum_i\varepsilon_ig(z_i)=\tfrac12\sum_i\varepsilon_i+\tfrac12\sum_i(-\varepsilon_iy_i)f(\mathbf x_i)$。第一项均值为零且与 $f$ 无关，而在固定标签 $y_i\in\{-1,+1\}$ 下，乘积 $-\varepsilon_iy_i$ 仍然是独立的均匀随机符号。取上确界再取期望即得

<!--en:67c564ee-->
因此，如果一个二元预测器类能够拟合样本上的每一种符号模式，那么 $\widehat{\mathfrak R}_S(\mathcal F)=1$，两倍损失复杂度等于 $1$，一致收敛定理便无法给出比“错误率低于 100%”更好的保证。

<!--en:5946db08-->
### 线性函数类

<!--en:9430ba2d-->
泛化定理的实用价值取决于我们能否在真正关心的函数类上算出其复杂度项。对于权重范数有界的线性预测器，计算仅需四行，而且结果出人意料地与输入维度无关。

<!--en:6afe7784-->
**命题（范数有界线性类的 Rademacher 复杂度）**。*设 $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle : \|\mathbf w\|_2\le B\}$，且每个样本输入都满足 $\|\mathbf x_i\|_2\le r$。则*

<!--en:80a2f5f6-->
**证明**。内层上确界有闭式解。由内积线性性与 Cauchy–Schwarz 不等式，最大值在长度为 $B$ 且指向带符号和方向的权重向量 $\mathbf w$ 处取到：

<!--en:179161aa-->
对 $\boldsymbol\varepsilon$ 取期望即得命题中的等式。为求上界，利用平方根的凹性（$\mathbb{E}\|\cdot\|\le\sqrt{\mathbb{E}\|\cdot\|^2}$）并展开平方范数：

<!--en:034cc58d-->
由于独立均匀符号在 $i\ne j$ 时满足 $\mathbb{E}[\varepsilon_i\varepsilon_j]=0$，所有交叉项全部消失。乘以 $B/n$ 即得 $Br/\sqrt n$。$\blacksquare$

<!--en:213392f6-->
:numref:`fig_mdl-gen-rademacher` 的图 (a) 展示了该证明的第一步：对任意符号模式，最优权重向量只需与输入的带符号和对齐即可。

<!--en:5c54286f-->
令人惊叹的是，整个证明中只有一步引入了松弛。由于恒等式 $\mathbb{E}\|\sum_i\varepsilon_i\mathbf x_i\|^2=\sum_i\|\mathbf x_i\|^2$ 是精确的，全部差距仅仅来自用均方根长度替换带符号和的平均长度。只要该长度在各符号模式间波动很小，这一不等式就很紧。对图中的八个点而言，松弛度为 11%（$0.316$ 对比 $0.354$）。在二维空间中，许多分布均匀的单位向量的带符号和表现得像二维高斯向量，其平均长度是均方根长度的 $\sqrt\pi/2\approx0.89$ 倍，因此无论 $n$ 多大，松弛度都保持在 11% 左右。然而在二十维空间中，受 :numref:`subsec_mdl-thin-shell` 的薄球壳现象影响，带符号和的长度紧密集中在均方根周围，松弛度骤降至约 1%。

<!--en:97a7a577-->
注意 :eqref:`eq_mdl-linear-rademacher` 中缺少了什么：输入维度 $d$ 根本没有出现，它只通过 $B$ 和 $r$ 间接发挥作用。在这一上界中，无论线性模型处理十个特征还是一百万个特征，其容量都由权重范数与输入半径之积决定。这为权重衰减（:numref:`sec_weight_decay`）提供了干净的理论动机：将 $\|\mathbf w\|$ 保持在较小范围，就缩小了包含所训练模型的函数类。这种与维度无关的性质也不限于线性模型：对于输出权重 $\ell_1$ 范数不超过 $B_1$、隐藏层权重向量 $\ell_2$ 范数不超过 $B_2$ 的两层 ReLU 网络，无论其宽度多大，Rademacher 复杂度都不超过 $2B_1B_2r/\sqrt n$（练习 :exref:`ex_mdl-generalization-bounds-two-layer-norm-bound`）。

<!--en:ec80e8a3-->
细心的读者可能会提出一个合理的质疑：命题要求在看到数据*之前*固定半径 $B$，而训练后权重向量的范数只有在训练*之后*才知道。这个质疑完全成立，而对一系列阶梯半径取并集界即可化解。对每个半径 $B_j=2^j$ 以失败概率 $\delta_j=\delta/(j(j+1))$（其和为 $\delta$）应用定理，再在包含拟合权重向量的最小 $B_j$ 处取值。对于 $\|\mathbf w\|>1$，这至多在复杂度项上付出 $2$ 倍因子，并附加一项温和的 $\sqrt{\log\log\|\mathbf w\|/n}$ 惩罚（练习 :exref:`ex_mdl-concentration-generalization-margin-bound`）。

<!--en:6ea4c509-->
要将 :eqref:`eq_mdl-linear-rademacher` 转化为线性分类器的泛化界，还差最后一环：一致收敛定理需要的是*损失*类 $\mathcal G$ 的复杂度，而我们的命题界定的是*预测器*类 $\mathcal F$。Lipschitz 损失架起了两者之间的桥梁。

<!--en:35cd9970-->
**引理（收缩引理）**:cite:`Boucheron.Lugosi.Massart.2013`。*设 $\phi_1,\ldots,\phi_n:\mathbb{R}\to\mathbb{R}$ 均为 $L$-Lipschitz 函数。则对任意函数类 $\mathcal F$ 与样本点 $\mathbf x_1,\ldots,\mathbf x_n$，*

<!--en:41a6b654-->
通俗地说，把函数类与最多将距离拉伸 $L$ 倍的变换复合，最多只把其 Rademacher 复杂度放大 $L$ 倍。允许每个 $\phi_i$ 各不相同，恰好契合监督学习损失的形式：在样本 $i$ 处，$\phi_i$ 就是在固定标签 $y_i$ 下的映射 $u\mapsto\ell(u,y_i)$。这里不需要中心化条件，因为给 $\phi_i$ 加上常数 $c$ 只会给求和增加 $c\,\varepsilon_i$，其期望为零。我们不加证明地给出收缩引理。

<!--en:802b4f9f-->
一致收敛定理还要求损失有界于 $[0,1]$。常见的训练损失（如合页损失和逻辑损失）是无界的：在我们的范数有界线性类上它们可达约 $1+Br$，直接套用定理必须先除以该最大值并对缩放后的损失求界。在分析中更干净的选择是天生有界的损失——作用于分类间隔 $u=yf(\mathbf x)$ 的*斜坡损失*（ramp loss）：

<!--en:699da616-->
斜坡损失在预测错误时（$u\le0$）等于 $1$，当预测正确且至少达到间隔 $\gamma$ 时（$u\ge\gamma$）降为 $0$，在两者之间线性插值。如 :numref:`fig_mdl-gen-ramp-margin` 所示，它处处控制 0-1 损失，且是 $(1/\gamma)$-Lipschitz 的。

<!--en:3a4471fa-->
![作为间隔 $u=yf(\mathbf{x})$ 函数的斜坡损失 $\phi_\gamma$（蓝色）以及 0-1 损失 $\mathbf{1}\{u\le0\}$（虚线）。两者除 $0<u<\gamma$（阴影区）外完全重合；在该区间内预测虽正确但未达间隔，斜坡损失以斜率 $-1/\gamma$ 线性下降。](../img/mdl-prob-gen-ramp-margin.svg)

<!--en:b17f9931-->
记样本上的经验斜坡损失为 $\hat R_\gamma(\mathbf w)=\frac1n\sum_i\phi_\gamma(y_i\langle\mathbf w,\mathbf x_i\rangle)$。当所有输入满足 $\|\mathbf x\|\le r$ 时，将收缩引理与线性类命题结合，便将损失类复杂度界定为不超过 $Br/(\gamma\sqrt n)$。将其代入 :eqref:`eq_mdl-rademacher-bound` 即得*间隔界*（margin bound）：以至少 $1-\delta$ 的概率，对所有满足 $\|\mathbf w\|\le B$ 的 $\mathbf w$ 同时成立

<!--en:a1badb83-->
左端是真实分类错误率，右端是训练斜坡损失加上两项可计算的余项。为感受数值尺度，取一组示意参数 $Br/\gamma=10$、$n=50{,}000$、$\delta=0.05$（此处直接选定比值而非在具体数据集上测量）。复杂度项为 $0.089$，置信项为 $0.005$，合计 $0.095$。由此，只要事先固定 $B=10\gamma/r$，该类中任何以间隔 $\gamma$ 分隔训练集的线性分类器都以 95% 置信度保证真实错误率低于 $9.5\%$。反之，强迫线性模型以间隔 $\gamma$ 拟合随机标签会推高 $Br/\gamma$：超过 $Br/\gamma\approx10.6$ 后两项惩罚之和便大于 $0.1$，而在 $Br/\gamma\approx110$ 附近单是复杂度项就达到 $1$，使界彻底失效。

<!--en:6129f6ce-->
### 数值验证 Rademacher 复杂度

<!--en:4b2cb5ac-->
由于 :eqref:`eq_mdl-linear-rademacher` 将线性类的经验 Rademacher 复杂度表达为期望欧几里得范数，我们可以直接对随机符号向量取平均来估计它。下面我们对 $d=2$、$20$ 和 $1{,}000$ 维中的 50 个单位范数点执行这一计算。根据前文的松弛分析，在二维中估计值应比上界 $Br/\sqrt n=1/\sqrt{50}$ 低约 11%，而在达到二十维后应落在上界的约 1% 以内。

<!--en:90c584b1-->
蒙特卡洛 估计在平面上落在 $0.125$ 附近，在 20 维和 1,000 维中则落在 $0.139$ 到 $0.141$ 之间，紧贴上界 $0.141$，与预测完全吻合。将维度从 20 扩大五十倍到 1,000，复杂度纹丝不动。

<!--en:6e331220-->
在光谱的另一端，是丰富到足以*插值*的函数类——即能够精确复现训练样本上的任意标签分配。考虑在 $p=2n$ 个标准高斯特征上做最小二乘，特征矩阵 $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$ 以 $n$ 个点的特征向量为行。使用 :numref:`subsec_mdl-pseudoinverse` 中的伪逆，解 $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ 对每个符号向量 $\boldsymbol\varepsilon$ 返回最小范数插值解，按构造对每种模式都达到相关性 $1$。我们的命题告诉我们，容纳所有这些拟合需要多大的权重球：能插值每种符号模式的类必有 $\widehat{\mathfrak R}_S\ge1$，而 :eqref:`eq_mdl-linear-rademacher` 将其界定为不超过 $Br/\sqrt n$，因此包含所有插值解的任意权重球都必须满足 $Br/\sqrt n\ge1$。实际拟合离这一理论下限有多近？下面我们拟合 2,000 个随机符号向量，将其权重范数与理论预测 $\sqrt{n/(p-n-1)}$（推导见练习 :exref:`ex_mdl-concentration-generalization-fitting-random-signs`）对比，并计算包络它们的最小权重球所对应的 $Br/\sqrt n$。

<!--en:3bee8755-->
每次拟合的权重范数接近 $1$，而 $\boldsymbol\Phi$ 各行的平均长度接近 $\sqrt p=10$，使典型拟合落在 $\|\mathbf w\|r/\sqrt n\approx1.4$。在 2,000 种符号模式下，最大权重范数落在 $1.3$ 到 $1.8$ 之间，最长行落在 $11$ 到 $12.5$ 之间，因此包络全部 2,000 个拟合的权重球对应的 $Br/\sqrt n$ 介于 $2$ 与 $3$ 之间。可见插值纯噪声所需的范数仅比理论下限高出 1.5 到 3 倍：线性类界 $Br/\sqrt n$ 即使在不再具信息量的区域里依然相当紧致。

<!--en:7b58756d-->
同样的算术直接适用于神经网络。考虑某一给定架构所能表示的全体分类器组成的类。每当在随机符号 $\boldsymbol\varepsilon$ 上训练能找到几乎在每个点都匹配它们的函数时，:eqref:`eq_mdl-rademacher` 中的上确界对该 $\boldsymbol\varepsilon$ 就接近 $1$；如果对典型符号向量皆如此，Rademacher 复杂度本身也就接近 $1$。在 :numref:`subsec_random_labels` 中，多层感知机以零误差拟合了训练图像上的随机标签，复现了 :citet:`zhang2021understanding` 的图像分类实验。（那些实验在十类问题上测试了若干组随机标注，因而属于实证证据而非形式证明。）此时两倍损失类复杂度接近 $1$，:eqref:`eq_mdl-rademacher-bound` 允许任意大小的测试误差。然而，同一个网络在真实标签上训练时却泛化良好。由此可见，真正决定其测试误差的机制对整个函数类上的任何最坏情况界都是不可见的：它依赖于数据、优化器，以及训练最终抵达的特定解。为了看清其中的机理，我们转向一个可对所学解进行闭式分析的模型。

<!--en:205cc8f0-->
## 插值与双下降

<!--en:9b28a140-->
在 :numref:`subsec_double_descent` 中，我们扫描了一个隐藏层保持在随机初始化不变的网络的宽度 $h$。测试误差在 $h=n$ 处陡然飙升——这正是插值首次成为可能、同时隐藏表示最小奇异值坍缩的阈值——随后随着 $h$ 继续增大又再度下降。这里我们在合成数据上重现这一构造，使机制中的每一个环节都能显式算出，并在正文叙述的基础上补充两项内容：用奇异值表达拟合权重的闭式公式，以及将测试误差分解为真实目标引起的部分与标签噪声引起的部分。特征采用 $\boldsymbol\phi(\mathbf x)=\mathrm{ReLU}(\mathbf V\mathbf x)$（其中 $\mathbf V$ 为冻结的随机矩阵），称为*随机特征*（random-features）模型 :cite:`Rahimi.Recht.2007`，我们只拟合线性输出头 $\mathbf w$。初读时可以跳过这一部分，不会影响本章的整体脉络。

<!--en:40c58eab-->
### 最小范数插值解

<!--en:311f313e-->
为了理解为何插值阈值 $p=n$ 处会出现如此剧烈的现象，我们将解写成闭式形式。在 $p$ 个特征与 $n$ 个训练样本下，将训练特征向量按行堆叠为 $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$，并拟合 $\mathbf w=\boldsymbol\Phi^+\mathbf y$。在 $p=n$ 以下，这就是普通最小二乘；在 $p=n$ 以上，它则是欧几里得范数最小的插值解。

<!--en:47cc6269-->
最小范数插值解并不是众多插值解中的随意选择，而是训练算法实际找到的解。平方损失的梯度 $\boldsymbol\Phi^\top(\boldsymbol\Phi\mathbf w-\mathbf y)$ 是训练特征向量的线性组合，因此从 $\mathbf w=\mathbf 0$ 出发的梯度下降永远不会离开 $\boldsymbol\Phi$ 的行空间。该行空间中唯一的插值解正是 $\boldsymbol\Phi^+\mathbf y$，于是梯度下降无需任何范数惩罚便会收敛到它。优化器在众多同等拟合数据的解中偏爱某一个解的现象，称为其*隐式偏差*（implicit bias）。

<!--en:349521ab-->
奇异值分解照亮了全部三个区域：阈值以下、阈值处以及阈值以上。假设 $\boldsymbol\Phi$ 具有满秩 $q=\min(n,p)$，其奇异值分解为 $\boldsymbol\Phi=\sum_{i=1}^q\sigma_i\mathbf u_i\mathbf v_i^\top$，且 $\sigma_1\ge\cdots\ge\sigma_q>0$。那么伪逆解为

<!--en:61f45455-->
$\mathbf y$ 沿左奇异向量 $\mathbf u_i$ 的每个分量都要除以对应的奇异值 $\sigma_i$，因此最小奇异值 $\sigma_{\min}=\sigma_q$ 充当了最强的放大器。无论 $\mathbf y$ 沿 $\mathbf u_q$ 落有多少分量，都会被放大 $1/\sigma_{\min}$ 倍进入 $\mathbf w$，而这种放大既作用于标签噪声，也作用于特征近似不佳的那部分真实目标。

<!--en:31217cda-->
当 $p<n$ 时，拟合预测 $\boldsymbol\Phi\mathbf w$ 只是将 $\mathbf y$ 投影到 $\mathbf u_i$ 张成的 $p$ 维子空间上，剩余部分留作训练残差。然而在 $p=n$ 处，这 $n$ 个方向张成了整个 $\mathbb{R}^n$：拟合变得精确，不再有残差来吸收难以表示的分量。一个随机 ReLU 特征方阵几乎必然可逆，但极少*良态*：其最小奇异值通常极小，根据 :numref:`subsec_mdl-condition-number` 中的条件数分析，解会沿着 $\mathbf v_q$ 猛冲出去。当越过 $p=n$ 继续增加特征时，矩阵拥有了更多张成 $\mathbb{R}^n$ 的空间，$\sigma_{\min}$ 随之重新回升。

<!--en:3f81429f-->
越过阈值之后，只要特征集是嵌套的（即 $(p+1)$-特征模型保留此前全部 $p$ 个特征并再追加一个），随着特征增加，解的范数就只会减小而不会增大。这源于 :numref:`subsec_double_descent` 的补零论证：给新特征赋予零权重，就能把最小范数 $p$-特征插值解变成一个范数完全相同的合法 $(p+1)$-特征插值解，因此新的最小范数不可能更大。请注意，这种单调性依赖精确插值。在 $p=n$ 以下，最小二乘拟合并不插值，其范数实际上随 $p$ *增长*：在下面的扫描中，它从 $p=2$ 时的约 $0.5$ 攀升到 $p=15$ 时的近 $2$。

<!--en:c33a0f68-->
我们的线性类界提示了一个在扫描过程中值得监测的自然量：*容量乘积*（capacity product）$\|\mathbf w\|\cdot\max_i\|\boldsymbol\phi(\mathbf x_i)\|/\sqrt n$，它对应包含拟合权重的最小权重球的 $Br/\sqrt n$。我们纯粹将其用作诊断量而非形式上界，因为本次扫描在无界回归目标上使用平方损失，而非有界分类损失。越过阈值后，特征半径按 $\sqrt p$ 增长而 $\|\mathbf w\|$ 缩小，因此该乘积的净变化事先并不显而易见。

<!--en:2e47432d-->
### 双下降扫描实验

<!--en:e42d6931-->
让我们在一个具体问题上观察这些量如何同步变化。我们在 $d=15$ 维中从线性教师模型 $y=\langle\boldsymbol\beta,\mathbf x\rangle$（$\|\boldsymbol\beta\|=1$）抽取 $n=40$ 个训练点，并加入标准差为 $0.1$ 的高斯标签噪声。我们构造嵌套的 ReLU 随机特征并通过 `pinv` 拟合线性输出头，在 $p=40$ 以下得到最小二乘解，以上则得到最小范数插值解。我们将 $p$ 从 $2$ 扫描到 $400$，并特意包含 $p=39$、$40$ 和 $41$ 以清晰分辨阈值峰值。在每个 $p$ 处，我们记录测试 MSE、训练 MSE、$\|\mathbf w\|$、$\sigma_{\min}$ 和容量乘积，以及 :numref:`subsec_mdl-benign-overfitting` 中分析的测试误差两项分量：*干净部分*（拟合无噪声标签的测试误差）与*噪声部分*（标签噪声引入的额外测试误差）。对 20 次独立试验取中位数可使曲线保持清晰可读。

<!--en:0fc6fdc4-->
下图在对数坐标轴上绘制了测试 MSE、解范数与容量乘积的中位数。

<!--en:8540aa71-->
下表打印了七个代表性特征数量下的完整分解。最后两列对应 :numref:`subsec_mdl-benign-overfitting`，而最后一行报告直接在原始输入上拟合最小二乘的经典基线。

<!--en:72a78b8b-->
这张表最适合分成三个区域来读：阈值以下、阈值处和阈值以上。

<!--en:94b8a861-->
*阈值以下*，模型表现得非常经典，参数少于训练点。其测试误差先从 $p=2$ 时的约 $1$ 降至 $p=15$ 附近的约 $0.65$–$0.85$，随后在 $p$ 逼近 $40$ 时再度攀升，描出熟悉的经典 U 形曲线。在与该区域作任何比较之前，必须注意两点。第一，即便在最佳点，这个经典拟合也很弱：目标本身的方差为 $1$（恒预测零的误差），因此 U 形曲线最低点至多只消除了约三分之一的方差。第二，存在好得多的经典模型。因为真实教师在 15 个原始输入上是线性的，直接在原始输入上做普通最小二乘的期望测试误差为 $0.01\cdot15/(40-15-1)\approx0.006$（对 $d=15$ 为噪声方差乘以 $d/(n-d-1)$），输出的最后一行印证了这一点。随机特征模型在设计上就背着包袱：它必须用 ReLU 脊函数去重构线性函数，而四十个点远远不够。

<!--en:2a9de28e-->
*阈值处*，有三列步调一致地剧变。训练误差从 $p=38$ 时的几倍 $10^{-3}$ 暴跌至约 $10^{-28}$，达到浮点精度下的精确插值。与此同时，最小奇异值跌至约 $0.01$–$0.04$，比 $p=38$ 或 $p=42$ 时小了好几倍。由于 :eqref:`eq_mdl-svd-interpolant` 要除以 $\sigma_{\min}$，解随之爆破：$\|\mathbf w\|$ 跃升至 $10$ 到 $30$ 之间，测试 MSE 飙升至 $10$ 到 $70$ 之间，比 U 形曲线最低点高出一到两个数量级。这些区间之所以很宽，是因为峰值服从重尾分布（正如随机高斯方阵有 $\mathbb{E}[1/\sigma_{\min}^2]=\infty$）；即便取 20 次试验的中位数，每次运行之间仍会明显波动。

<!--en:4046b56c-->
*阈值以上*，先前飙升的一切全又回落。最小奇异值在 $p=400$ 时恢复到约 $2.8$。正如补零论证所保证的，$\|\mathbf w\|$ 在每次试验中都单调下降（不只是中位数如此），降至约 $0.4$。测试 MSE 紧随其后下降，在 $p=80$ 时降至约 $0.2$，在 $p=400$ 时降至 $0.04$–$0.07$。与此同时，有一列彻底沉默了：在 $p=40$ 之后的每一处，训练误差都停在浮点意义下的零，因此任何基于训练损失的准则都无法区分 $p=42$ 与 $p=400$，尽管两者的测试误差相差一个多数量级。而解范数、$\sigma_{\min}$ 与容量乘积全都把它们区分得清清楚楚。

<!--en:e1f9c350-->
那么，这次扫描究竟证明了什么？比乍看这条戏剧性曲线时的直觉要少。在嵌套随机特征族内部，最宽的模型击败了所有更窄的模型——包括最佳欠参数化模型——优势约为十倍，哪怕早已远超记住所有标签噪声的阈值。这确实是一个真实而令人惊讶的现象。但它仍然比原始输入上的普通最小二乘差了整整十倍。插值模型能否胜过设定得当的小模型是另一个独立问题，在这里答案是否定的。

<!--en:8fd4a639-->
容量乘积在 $p=40$ 处达到 10 到 35 的峰值，到 $p=400$ 时回落至约 $1.2$–$1.3$。它映射了测试曲线的形态，但我们不应将其误认为泛化证书：本节没有任何定理涵盖无界平方损失，该乘积在目标缩放下不具不变性，而且 $B$ 是从拟合解中读出的，而非在看到数据前固定的。

<!--en:206b889c-->
最后请注意，标签噪声*并非*峰值产生的原因。以 `noise = 0` 重新运行扫描会产生几乎同样高的峰值，而表格解释了缘由：在 $p=40$ 处，测试误差的干净部分本来就大于噪声部分，通常还大上好几倍。因为线性教师无法写成有限个 ReLU 特征的线性组合，$\sigma_{\min}$ 放大的是沿 $\mathbf u_q$ 方向的逼近误差。如果把教师换成前十个特征的精确线性组合并去掉噪声，峰值就会彻底消失（练习 :exref:`ex_mdl-generalization-bounds-square-case`）。

<!--en:fdd6b019-->
### 良性过拟合

<!--en:f1bc5ab2-->
还有一个谜题有待解开。在 $p=400$ 时，模型以零残差插值了每一个带噪声的训练标签，却取得了整次扫描中最低的测试误差。为什么拟合噪声在那里造成的伤害如此之小？

<!--en:9e2591f8-->
我们可以把测试误差拆成两个可计算的部分来回答这个问题。将带噪训练标签写成 $\mathbf y=\mathbf y_0+\boldsymbol\xi$，其中 $\mathbf y_0$ 是无噪声标签，$\boldsymbol\xi$ 是每样本方差为 $\sigma_\xi^2=0.01$ 的独立噪声。由伪逆的线性性，$\mathbf w=\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi^+\boldsymbol\xi$，于是测试预测也拆成 $\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\boldsymbol\xi$。由于 $\boldsymbol\xi$ 均值为零，交叉项在期望下消去，留下 $n_{\mathrm{te}}$ 个测试点上期望测试 MSE 的精确分解：

<!--en:759513ff-->
表格中的 `clean` 列与 `noise` 列打印的正是这两项。在 $p=40$ 时，噪声部分约为 $1$ 到 $4$（标签噪声方差 $0.01$ 的一百倍以上），而干净部分更大。到 $p=42$ 时噪声部分跌至零点几，在 $p=80$ 时约为 $0.02$，在 $p=400$ 时略低于 $0.01$。在同一区间内，干净部分从峰值处的约 8–60 降至 $p=400$ 时的约 $0.05$，因此越过阈值后的大部分改进来自对目标函数更佳的逼近。

<!--en:24508430-->
为何除以小奇异值——正是它在 $p=40$ 处制造了尖峰——到了 $p=400$ 时却几乎无害？由 :eqref:`eq_mdl-svd-interpolant`，沿 $\mathbf u_i$ 的噪声分量按 $1/\sigma_i$ 缩放后沿 $\mathbf v_i$ 进入权重，并按测试特征在 $\mathbf v_i$ 方向的分量比例偏移测试预测。利用 $\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\|_F^2=\sum_i\|\boldsymbol\Phi_{\mathrm{te}}\mathbf v_i\|^2/\sigma_i^2$ 与 $\sigma_i^2=\|\boldsymbol\Phi\mathbf v_i\|^2$，当 $p\ge n$ 时噪声部分呈现如下极具启发性的形式：

<!--en:d7d7a973-->
即噪声方差乘以沿每个右奇异方向 $\mathbf v_i$ 上测试特征均方能量与训练特征均方能量之比的平均值。极小的奇异值 $\sigma_i$ 只有在测试输入恰好在同一方向上携有可观能量时才会惹麻烦。在 $p=n$ 处，极小的 $\sigma_{\min}$ 只是这四十个训练点造成的偶然挤压：沿 $\mathbf v_q$ 方向，测试特征的均方能量通常比训练特征大上几千倍。相比之下，在 $p=400$ 时，小 $\sigma_i$ 标志的是训练点和测试点特征本身都很小的方向。表格的最后两列印证了这一点：`ratio_q`（沿 $\mathbf v_q$）大约只有 $2$，而 `ratio`（对所有方向取平均）略低于 $1$，因此微小的分母被微小的分子抵消了。这就是过拟合被称为*良性*（benign）的含义。注意，良性意味着*有界*，而非为零：在 $p=400$ 时，预测仍携带着大约相当于单个带噪训练标签的方差。

<!--en:2c3e834c-->
:citet:`Bartlett.Long.Lugosi.Tsigler.2020` 通过输入协方差矩阵的两个有效秩对线性回归中的这一现象给出了精确刻画，练习 :exref:`ex_mdl-concentration-generalization-benign-spectra` 将直接计算它们。在深度神经网络中，特征本身是学出来的，其谱在整个训练过程中不断演化，因此能够从第一性原理预测训练后网络测试误差的理论仍然遥不可及。本节中的每一条形式上界覆盖的都是看到数据前所选函数类中的最坏函数，而我们实际部署的预测器则是优化器找到的特定解。如何用依赖算法与数据、而不仅仅依赖函数类的保证来弥合这道鸿沟，是本节留下的核心开放问题。

<!--en:30ac03ff-->
## 小结

<!--en:ef788a32-->
针对数据到来前固定的单个函数所建立的集中界，无法覆盖因在样本上表现最佳而被挑出的模型。一致收敛通过同时界定函数类中每一个函数的估计误差来填补这一缺口。对于有限类 $\mathcal F$，Hoeffding 不等式与并集界在容差 $t$ 下仅需额外 $\log|\mathcal F|/(2t^2)$ 个样本即可实现这一点。对于无穷类，借助幽灵样本的对称化论证将最坏差距归结为与随机符号的相关性，从而在经验风险上加上损失类 Rademacher 复杂度的两倍。对于范数有界的线性模型（$\|\mathbf w\|_2\le B$、$\|\mathbf x_i\|_2\le r$），该复杂度至多为 $Br/\sqrt n$，与维度无关。当函数类灵活到足以插值任意符号模式（如拟合随机标签的深度网络）时，一致收敛抵达边界，上界变得空洞。我们的随机特征扫描说明了为何在该区域内泛化仍能成功：测试误差在 $\sigma_{\min}$ 坍缩处飙升，并随着最小范数插值解收缩而下降——这些是所学特定解的性质，而非整个函数类的性质。

<!--en:2294243a-->
## 练习

<!--en:a03642eb-->
1. **McDiarmid 不等式**。● :citet:`McDiarmid.1989` 的不等式将 Hoeffding 不等式从求和推广到具有*有界差分*（bounded differences）的函数。假设仅改变 $g(x_1,\ldots,x_n)$ 的第 $i$ 个自变量最多使其取值变动 $c_i$，且 $X_1,\ldots,X_n$ 相互独立。则

   $$P\bigl(g(X_1,\ldots,X_n)-\mathbb{E}[g(X_1,\ldots,X_n)]\ge t\bigr)\le\exp\left(-\frac{2t^2}{\sum_{i=1}^n c_i^2}\right),$$

   且下尾服从同样的界。本题暂且直接接受这一结论，其证明需用到鞅论。
    1. 从该不等式推导出独立项 $X_i\in[a_i,b_i]$ 均值的 Hoeffding 不等式。
    1. 设损失类 $\mathcal G$ 取值于 $[0,1]$，令 $\Phi(S)=\sup_{g\in\mathcal G}\bigl(R(g)-\hat R_S(g)\bigr)$。证明 $\Phi$ 具有有界差分 $c_i=1/n$。将 McDiarmid 不等式与正文中的对称化界 $\mathbb{E}_S[\Phi(S)]\le 2\mathfrak R_n(\mathcal G)$ 结合，推导 :eqref:`eq_mdl-rademacher-bound`。
    1. 对 $[0,1]$ 中的数据，样本均值具有有界差分 $1/n$。请构造一个 $[0,1]$ 中奇数样本量 $n$ 的样本，使得改变单个点即可让样本中位数移动 $1$。这对用 McDiarmid 不等式为 :numref:`sec_mdl-statistics` 中的中位数自助法估计添加误差棒意味着什么？
   :exlabel:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`

<!--en:89033090-->
1. **Massart 引理与 $\ell_1$ 球**。● 有限类的 Massart 引理与 $\ell_1$ 有界线性类的 Rademacher 复杂度，都建立在同一条关于次高斯变量最大值期望的上界之上。
    1. 设 $Z_1,\ldots,Z_N$ 是中心化、方差代理为 $\sigma^2$ 的次高斯变量（即对一切 $\lambda$ 有 $\mathbb{E}[e^{\lambda Z_j}]\le e^{\lambda^2\sigma^2/2}$），但不要求相互独立。通过用 $\sum_j \mathbb{E}[e^{\lambda Z_j}]$ 界定 $e^{\lambda \mathbb{E}[\max_j Z_j]}$ 并对 $\lambda>0$ 优化，证明 $\mathbb{E}[\max_j Z_j]\le\sigma\sqrt{2\log N}$。由此推出取值于 $[-1,1]$ 的有限类满足 Massart 引理：$\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$。
    1. 设 $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle: \|\mathbf w\|_1\le B\}$，且对所有 $i$ 有 $\|\mathbf x_i\|_\infty\le r$。仿照 :eqref:`eq_mdl-linear-rademacher` 的证明，用对偶关系 $\sup_{\|\mathbf w\|_1\le B}\langle\mathbf w,\mathbf v\rangle=B\|\mathbf v\|_\infty$ 替换 Cauchy–Schwarz 不等式，证明 $\widehat{\mathfrak R}_S(\mathcal F)\le Br\sqrt{2\log(2d)/n}$。为什么此时维度 $d$ 出现在了界中，且为何仅以对数形式出现？
    1. 设输入位于 $\{-1,+1\}^d$，目标权重向量有 $k$ 个非零元素，每个等于 $\pm1$。分别取包含目标的最小半径 $B$，比较 (b) 中的界与 :eqref:`eq_mdl-linear-rademacher`。当 $d=10^4$ 时，对哪些 $k$ 而言 $\ell_1$ 界更小？
   :exlabel:`ex_mdl-concentration-generalization-massart-l1`

<!--en:0eb0b0ad-->
1. **间隔界**。● 设 $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle:\|\mathbf w\|_2\le B\}$ 且 $\|\mathbf x\|_2\le r$，标签 $y\in\{-1,+1\}$，令固定 $\gamma>0$ 下的斜坡损失 $\phi_\gamma(u)=\min\{1,\max\{0,1-u/\gamma\}\}$ 作用于间隔 $u=yf(\mathbf x)$。
    1. 证明 $\phi_\gamma(yf(\mathbf x))$ 不小于 0-1 损失 $\mathbf 1\{yf(\mathbf x)\le 0\}$，且 $\phi_\gamma$ 是 $(1/\gamma)$-Lipschitz 的。证明将每个预测 $f(\mathbf x_i)$ 乘以固定标签 $y_i$ 不改变 $\widehat{\mathfrak R}_S(\mathcal F)$。
    1. 结合 (a)、收缩引理 :eqref:`eq_mdl-contraction`、:eqref:`eq_mdl-rademacher-bound` 与 :eqref:`eq_mdl-linear-rademacher` 推出 :eqref:`eq_mdl-margin-bound`。当 $n=50{,}000$、$\delta=0.05$ 时，求使复杂度项与置信项之和保持在 $0.1$ 以下的最大比值 $Br/\gamma$。
    1. 该界要求半径 $B$ 在抽取数据前固定，而训练后权重向量的范数事后才知晓。对每个 $j\ge1$ 以半径 $B_j=2^j$ 与置信参数 $\delta_j=\delta/(j(j+1))$ 应用该界，并对 $j$ 取并集界。写出对看到数据后选出的满足 $\|\mathbf w\|>1$ 的权重向量成立的上界。证明自由选择半径的代价至多是复杂度项乘以因子 $2$，加上一项 $\sqrt{\log\log\|\mathbf w\|/n}$ 量级的附加项。
   :exlabel:`ex_mdl-concentration-generalization-margin-bound`

<!--en:4f5adf8b-->
1. [code] **拟合随机符号**。● :numref:`subsec_mdl-coin-flips-code` 的第二个代码单元在 $p=2n$ 个标准高斯特征上用 $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ 拟合了 $2{,}000$ 个符号向量 $\boldsymbol\varepsilon\in\{-1,+1\}^n$，并测量拟合解的范数。
    1. 设 $p<n$ 且 $\boldsymbol\Phi$ 列满秩。证明相关性 $\frac1n\sum_i\varepsilon_i(\boldsymbol\Phi\mathbf w)_i$ 关于符号的期望为 $p/n$。提示：矩阵 $\boldsymbol\Phi\boldsymbol\Phi^+$ 是投影矩阵。
    1. 设 $p>n$，$r$ 为 $\boldsymbol\Phi$ 的最大行范数，$B$ 足够大以使类 $\{\|\mathbf w\|\le B\}$ 包含每个符号向量的插值解。解释为何此时 $Br/\sqrt n$ 不可能小于 $1$。对 $p>n+1$ 的标准高斯矩阵 $\boldsymbol\Phi$，有 $\mathbb{E}[(\boldsymbol\Phi\boldsymbol\Phi^\top)^{-1}]=\mathbf I_n/(p-n-1)$。利用这一恒等式，以 $p$ 和 $n$ 的函数形式预测典型的 $\|\mathbf w\|$，以及典型 $\|\mathbf w\|$ 乘以 $\boldsymbol\Phi$ 典型行范数再除以 $\sqrt n$ 的值。
    1. 在 $n=50$、$p\in\{10,25,45,55,100,400,1000\}$ 下重新运行该代码单元（当 $p<n$ 时打印相关性而非范数），并与 (a) 和 (b) 比较。当 $p\to\infty$ 时，(b) 中的容量值会如何变化？为什么使用最大行范数的版本仍保持在 $1$ 以上？
   :exlabel:`ex_mdl-concentration-generalization-fitting-random-signs`

<!--en:dbecd714-->
1. [code] **排行榜攻击**。●● 某排行榜在包含 $n=4{,}000$ 个样本、标签为 $\mathbf y\in\{0,1\}^n$ 的留出集上报告每次提交标签向量的 0-1 损失。:citet:`Blum.Hardt.2015` 提出的*提升攻击*（boosting attack）不依赖任何任务知识：提交 $k$ 个均匀随机标签向量，保留报告损失不超过 $\tfrac12$ 者，并提交它们的逐坐标多数投票。在新数据上，该多数投票的损失仍为 $\tfrac12$。
    1. 对均匀随机的 $\mathbf y$ 与 $k\in\{10,30,100,300,1000,3000\}$ 实现该攻击，并记录多数投票的报告损失。将其与 $\tfrac12$ 的差距和 :eqref:`eq_mdl-finite-class` 在 $\delta=0.05$ 下对预注册的 $k+1$ 个模型池所允许的偏差作比较。从哪个 $k$ 开始攻击超过了该偏差？它违反了命题中的哪条假设？
    1. :citet:`Blum.Hardt.2015` 证明报告损失为 $\tfrac12-\Omega(\sqrt{k/n})$，但未给出常数。请用高斯近似启发式地推导出该常数：先估计保留向量与 $\mathbf y$ 的期望超额一致数，再估计约 $k/2$ 个此类向量的多数投票在单个坐标上正确的概率。将该常数与 (a) 中的测量结果对比。
    1. :citet:`Blum.Hardt.2015` 的*阶梯*（Ladder）机制仅在提交结果优于当前最佳发布分数超过步长 $\eta$ 时才发布新分数，并将其舍入为 $\eta$ 的倍数，否则重复上一次分数。面对阶梯机制，攻击者只能保留拉低了发布分数的向量。对 $\eta\in\{0.005,0.01\}$ 和 $k\in\{100,1000,3000\}$ 实现两者。此时多数投票能降到 $\tfrac12$ 以下多远？与 (a) 中的偏差相比如何？
   :exlabel:`ex_mdl-concentration-generalization-leaderboard-attack`

<!--en:dcb17416-->
1. [code] **方阵情形**。● 使用 :numref:`subsec_mdl-double-descent-example` 中双下降实验的扫描代码。
    1. 利用记录下的范数证明阈值以下嵌套单调性不成立，并解释为何补零论证在那里不适用。
    1. 在 $p=n$ 处，按 :eqref:`eq_mdl-svd-interpolant` 分解 $\mathbf w$。以各次试验的中位数形式，将最小奇异方向的系数 $|\langle\mathbf u_n,\mathbf y\rangle|/\sigma_{\min}$ 与 $\|\mathbf w\|$ 并排报告。仅这一个方向占到了范数的多大比例？
    1. 以 `noise = 0` 重新运行扫描。然后将教师替换为前十个特征的精确线性组合 $y=\langle\mathbf c,\boldsymbol\phi_{1:10}(\mathbf x)\rangle$（$\|\mathbf c\|=1$ 且无噪声）。描述这两条曲线。在每种情形下，$\sigma_{\min}$ 放大的是什么？当目标只用到前十个特征时，为什么继续增加特征反而会让最小范数插值解变*差*？
    1. 为 (c) 中的目标加入标准差为 $0.1$ 的标签噪声。此时测试误差在何处最高？峰值与噪声方差相比如何？误差又在何处最低？
   :exlabel:`ex_mdl-generalization-bounds-square-case`

<!--en:149b7556-->
1. [extended] **良性谱**。●● :citet:`Bartlett.Long.Lugosi.Tsigler.2020` 刻画了线性回归中最小范数插值解何时具有较小的超额风险——正是 :numref:`subsec_mdl-benign-overfitting` 用文字描述的机制。设 $\mathbf x\sim\mathcal N(\mathbf 0,\boldsymbol\Sigma)$，其中 $\boldsymbol\Sigma=\operatorname{diag}(\lambda_1,\ldots,\lambda_p)$ 且 $\lambda_1\ge\lambda_2\ge\cdots$；设 $y=\langle\boldsymbol\theta^*,\mathbf x\rangle+\xi$，其中 $\xi\sim\mathcal N(0,\sigma^2)$；将 $n<p$ 个训练输入按行堆叠为 $\mathbf X\in\mathbb R^{n\times p}$，并令 $\hat{\boldsymbol\theta}=\mathbf X^+\mathbf y$。超额风险为 $(\hat{\boldsymbol\theta}-\boldsymbol\theta^*)^\top\boldsymbol\Sigma (\hat{\boldsymbol\theta}-\boldsymbol\theta^*)$。
    1. 证明其关于噪声的期望等于偏差项 $\boldsymbol\theta^{*\top}(\mathbf I-\mathbf P)\boldsymbol\Sigma (\mathbf I-\mathbf P)\boldsymbol\theta^*$（其中 $\mathbf P=\mathbf X^+\mathbf X$）与方差项 $\sigma^2\operatorname{tr}\bigl((\mathbf X^+)^\top\boldsymbol\Sigma \mathbf X^+\bigr)$ 之和。实现这两项，无需测试集。
    1. 论文中的两个有效秩定义为 $\rho_k=\sum_{i>k}\lambda_i/\lambda_{k+1}$ 与 $\varrho_k=\bigl(\sum_{i>k}\lambda_i\bigr)^2/\sum_{i>k}\lambda_i^2$。设 $k^*$ 是满足 $\rho_k\ge bn$ 的最小 $k$，则方差项在常数因子内为 $\sigma^2(k^*/n+n/\varrho_{k^*})$ 量级；取 $b=1$。设 $n=100$、$\sigma=1$，五个 $\lambda_i=1$ 的强方向包含单位范数的 $\boldsymbol\theta^*$，另有 $q$ 个 $\lambda_i=1/q$ 的弱方向，取 $q\in\{100,300,10^3,3\cdot10^3,10^4\}$。将实测方差与 $\sigma^2(k^*/n+n/\varrho_{k^*})$ 比较。在 $q=100$ 时发生了什么？为什么？
    1. 改用截断在 $p=40n$ 处的幂律谱 $\lambda_i=i^{-\alpha}$，取 $\alpha\in\{0.5,1,2\}$、$\boldsymbol\theta^*=\mathbf e_1$ 以及 $n\in\{50,100,200,400\}$ 重复实验。对于哪些谱，超额风险随 $n$ 下降？对于其余的谱，失效的是偏差还是方差？$\rho_0/n$、$k^*/n$ 和 $n/\varrho_{k^*}$ 如何揭示这一点？
   :exlabel:`ex_mdl-concentration-generalization-benign-spectra`

<!--en:ff65f71d-->
1. **决定容量的是范数而非宽度：两层网络**。●● 在满足 $\|\mathbf x_i\|\le r$ 的点上，设 $\mathcal F_1=\{\mathbf x\mapsto\mathrm{ReLU}(\langle\mathbf v,\mathbf x\rangle):\|\mathbf v\|_2\le B_2\}$ 与 $\mathcal F_2=\{\mathbf x\mapsto\sum_{j=1}^hw_j\,\mathrm{ReLU}(\langle\mathbf v_j,\mathbf x\rangle):\|\mathbf w\|_1\le B_1,\ \|\mathbf v_j\|_2\le B_2\}$。
    1. 证明 $\widehat{\mathfrak R}_S(\mathcal F_1)\le B_2r/\sqrt n$。
    1. 证明 $\mathcal F_2$ 包含于 $\mathcal F_1\cup(-\mathcal F_1)$ 凸包的 $B_1$ 倍之中，且对函数类取凸包不改变其经验 Rademacher 复杂度。提示：$\sum_jw_jf_j=\|\mathbf w\|_1\sum_j\frac{|w_j|}{\|\mathbf w\|_1}(\pm f_j)$。
    1. 利用 $0\in\mathcal F_1$，证明 $\mathbb{E}_{\boldsymbol\varepsilon}\sup_{f\in\mathcal F_1}|\sum_i\varepsilon_if(\mathbf x_i)|\le2n\,\widehat{\mathfrak R}_S(\mathcal F_1)$，并推出 $\widehat{\mathfrak R}_S(\mathcal F_2)\le2B_1B_2r/\sqrt n$。
    1. 宽度 $h$ 并未出现在上界中。该上界对两层上的权重衰减有何启示？为什么它无法解释 :numref:`subsec_random_labels` 中的随机标签实验？
   :exlabel:`ex_mdl-generalization-bounds-two-layer-norm-bound`

<!--en:05c394e3-->
[讨论](https://d2l.discourse.group/t/36863)

<!--en:30f784c5-->
泛化界、对称化与 Rademacher 复杂度<br>**一致收敛 · 并集界 · 幽灵样本对称化 · Rademacher 复杂度 · 间隔界 · 双下降与良性过拟合**

<!--en:dcb2c367-->
::: {.slide title="1,000 枚均匀硬币中的最优者出现 66 次正面"}

<!--en:81f68873-->
[动机与选择偏差]{.kicker}

<!--en:dc098f08-->
- **事先指定的一枚硬币（$m = 100$ 次抛掷）**：由 Hoeffding 不等式，单枚均匀硬币以至少 $95\%$ 概率（精确为 $99.3\%$）落在 $50 \pm 13.6$ 次正面（$[37, 63]$）之内。

<!--en:67fec8a6-->
- **从 $k = 1{,}000$ 枚均匀硬币中挑选胜者**：尽管单枚硬币超过 $63$ 次正面的概率仅为 $0.0033$，但在 $1{,}000$ 枚硬币中期望约有 $3.3$ 枚越过该阈值。

<!--en:464dbc26-->
- **纯粹波动看似信号**：即便每枚硬币都完全均匀，胜出硬币通常仍会出现 **$66$ 次正面**（$90\%$ 试验落在 $[64, 69]$）。

<!--en:d3f8992d-->
::: {.slide title="模拟模型选择中的赢家诅咒"}

<!--en:63718f6d-->
[实验验证]{.kicker}

<!--en:3a274c7d-->
将 $1{,}000$ 枚硬币实验重复 $2{,}000$ 次表明，单硬币 $95\%$ 置信带套用于事后胜者时几乎次次失效（$96\%\text{--}97\%$）：

<!--en:a07ccea9-->
- **验证集就是抛硬币锦标赛**：每个超参数配置或训练检查点都是一枚硬币，每个验证样本都是一次抛掷。

<!--en:5a42a8cb-->
- **颠倒选择与抽样的顺序**：当我们在看到样本 $S$ *之后*挑选 $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ 时，就会系统性地收割最有利的向下波动。

<!--en:e6cfd0f2-->
::: {.slide title="从逐点集中到一致收敛"}

<!--en:0c02929b-->
[函数类上的上确界]{.kicker}

<!--en:a10bcbcd-->
- **为何逐点界失效**：因为 $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ 依赖 $S$，它会系统性地选中经验风险向下波动最大的点。

<!--en:7408f311-->
- **一致收敛对策**：界定所有 $f \in \mathcal{F}$ 上的上确界，从而同时为每个候选函数（包括 $\hat{f}(S)$）提供保证。

<!--en:8f014ddb-->
::: {.slide title="有限函数类与并集界"}

<!--en:31179a44-->
[搜索的对数代价]{.kicker}

<!--en:ccfb2568-->
- **搜索的对数惩罚**：在 Hoeffding 指数尾部下，在 $n = 10{,}000$ 个样本上搜索 $\lvert\mathcal{F}\rvert$ 个固定模型，仅使 $95\%$ 置信带平缓放宽：从 $\pm 1.36\%$（$1$ 个模型）到 $\pm 2.38\%$（$2{,}000$ 个模型）再到 $\pm 2.96\%$（$10^6$ 个模型）。

<!--en:fe5849fc-->
- **多项式尾部坍缩**：在 Chebyshev 的 $1/n$ 尾部下，对 $2{,}000$ 个模型取并集界会给出空洞的 $\pm 100\%$ 界。

<!--en:a9fd9b2e-->
::: {.slide title="陷阱：自适应排行榜会破坏并集界"}

<!--en:e7a166e0-->
[非自适应 vs. 自适应查询]{.kicker}

<!--en:f46833e8-->
- **非自适应候选池（$\sqrt{\log k / n}$）**：在查看留出集分数*之前*固定全部 $k$ 个候选，即使 $k = 10^6$ 也能保持对数并集界。

<!--en:dab51e40-->
- **自适应 Blum–Hardt 攻击（$\sqrt{k / n}$）**：每次查询后查看排行榜，攻击者提交 $k$ 个随机抛硬币向量、保留错误率 $\le 1/2$ 者并取多数投票——在真实错误率保持 $50\%$ 的同时将留出集错误率压低至 $\frac{1}{2} - \Omega(\sqrt{k/n})$。

<!--en:b9e878a6-->
::: {.slide title="Rademacher 复杂度：与抛硬币噪声的相关性"}

<!--en:5d7ff5c0-->
[度量无穷函数类]{.kicker}

<!--en:2a1ad40f-->
- **可操作的丰富度度量**：衡量 $\mathcal{F}$ 在观测输入 $S$ 上与随机抛硬币符号 $\varepsilon_i \in \{\pm 1\}$ 对齐的能力。

<!--en:1bd004a0-->
- **三个容量层级**：单点类 $\{f\}$ 有 $\widehat{\mathfrak{R}}_S = 0$；两常函数 $\{\pm 1\}$ 有 $\mathbb{E}|\bar{\varepsilon}| \approx \sqrt{2/(\pi n)}$；能打散 $[-1, 1]$ 的函数类有 $\widehat{\mathfrak{R}}_S = 1.0$。

<!--en:e75129ea-->
::: {.slide title="跨函数类的 Rademacher 复杂度谱系"}

<!--en:10de9d42-->
[从单点类到打散函数类]{.kicker}

<!--en:38ba7ba4-->
Rademacher 复杂度从固定函数的零平滑上升到在 $S = (\mathbf{x}_1, \dots, \mathbf{x}_n)$ 上可记忆任意符号模式的 $1$：

<!--en:b3baa3b6-->
| 函数类 $\mathcal{F}$ | 经验 Rademacher 复杂度 $\widehat{\mathfrak{R}}_S(\mathcal{F})$ | 随样本量 $n$ 的缩放 |

<!--en:a10b91ed-->
| **单点类** $\{f\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr] = 0$ | 恒为 $0$（无选择） |

<!--en:c18b5387-->
| **两常函数** $\{+1, -1\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\lvert\bar{\varepsilon}\rvert\bigr] \approx \sqrt{\frac{2}{\pi n}}$ | 按 $O(n^{-1/2})$ 收缩 |

<!--en:7e9d822a-->
| $[-1, 1]$ 中的**有限类** | $\le \sqrt{\frac{2\log\lvert\mathcal{F}\rvert}{n}}$（**Massart 引理**） | 关于 $\lvert\mathcal{F}\rvert$ 呈对数，$O(\sqrt{\log\lvert\mathcal{F}\rvert / n})$ |

<!--en:0b0a9e1e-->
| $\{-1, +1\}$ 中的 **VC 二分类器类** | $\le C\sqrt{\frac{d_{\mathrm{VC}}\log n}{n}}$ | 受 VC 维 $d_{\mathrm{VC}}$ 控制 |

<!--en:263b612a-->
| 映入 $[0, 1]$ 的**所有函数** | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \mathbf{1}\{\varepsilon_i = +1\}\bigr] = \frac{1}{2}$ | 常数 $\frac{1}{2}$（无泛化） |

<!--en:98fb6b89-->
| 映入 $[-1, 1]$ 的**所有函数** | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i^2\bigr] = 1$（在不同 $\mathbf{x}_i$ 上） | 常数 $1$（完全记忆） |

<!--en:e51ea401-->
::: {.slide title="定理：基于 Rademacher 复杂度的一致收敛"}

<!--en:c29774f2-->
[无穷函数类的泛化界]{.kicker}

<!--en:84db3e25-->
为界定泛化风险，我们将 Rademacher 复杂度应用于 **$[0, 1]$ 值损失类** $\mathcal{G} = \{z = (\mathbf{x}, y) \mapsto \ell(f(\mathbf{x}), y) : f \in \mathcal{F}\}$。对于大小为 $n$ 的独立同分布样本 $S$，以至少 $1 - \delta$ 的概率对所有 $g \in \mathcal{G}$ 同时有：

<!--en:7940ea2f-->
- **依赖数据的经验形式**：再应用一次 McDiarmid 不等式，可用可计算的样本量 $\widehat{\mathfrak{R}}_S(\mathcal{G})$ 替换总体期望 $\mathfrak{R}_n(\mathcal{G})$，代价是将置信项放宽为 $3\sqrt{\frac{\log(2/\delta)}{2n}}$。

<!--en:aa8ec4b0-->
- **二元 $0\text{--}1$ 分类的精确关系**：对预测器 $f(\mathbf{x}) \in \{-1, +1\}$ 与标签 $y \in \{-1, +1\}$，$0\text{--}1$ 损失为 $g(\mathbf{x}, y) = \frac{1 - yf(\mathbf{x})}{2}$。由于 $-\varepsilon_i y_i$ 与 $\varepsilon_i$ 同分布，有 $\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F})$ 及 $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = \widehat{\mathfrak{R}}_S(\mathcal{F})$。

<!--en:0ac40014-->
::: {.slide title="对称化证明：幽灵样本与符号交换"}

<!--en:6e807739-->
[三步对称化论证]{.kicker}

<!--en:ad28734e-->
- **1. 幽灵样本 $S'$**：利用 Jensen 不等式将期望 $R(g) = \mathbb{E}_{S'}[\hat{R}_{S'}(g)]$ 提到上确界之外。

<!--en:4535b4c8-->
- **2. 可交换的符号翻转（$z_i \leftrightarrow z'_i$）**：将每项差 $g(z'_i) - g(z_i)$ 乘以独立 Rademacher 符号 $\varepsilon_i \in \{\pm 1\}$，并将上确界拆分为 $2\,\mathfrak{R}_n(\mathcal{G})$。

<!--en:0909e3a4-->
::: {.slide title="线性模型 Rademacher 复杂度的几何意义"}

<!--en:f9f2b37f-->
[范数有界线性预测器]{.kicker}

<!--en:2977f42f-->
- **范数有界线性类**：考虑样本输入满足 $\|\mathbf{x}_i\|_2 \le r$ 时的 $\mathcal{F} = \bigl\{\mathbf{x} \mapsto \langle\mathbf{w}, \mathbf{x}\rangle : \|\mathbf{w}\|_2 \le B\bigr\}$。

<!--en:e25908f2-->
- **经 Cauchy–Schwarz 求精确内层上确界**：由内积线性性，$\frac{1}{n}\sum_{i=1}^n \varepsilon_i \langle\mathbf{w}, \mathbf{x}_i\rangle = \bigl\langle\mathbf{w},\, \frac{1}{n}\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\rangle$，当 $\mathbf{w}^*$ 指向带符号向量和 $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$ 方向时取最大：
  $$\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{B}{n}\,\mathbb{E}_{\boldsymbol{\varepsilon}}\Biggl[\Biggl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\Biggr\|_2\Biggr]$$

<!--en:ddb902b2-->
::: {.slide title="与维度无关的线性 Rademacher 复杂度"}

<!--en:6ec931cf-->
[证明 R_S(F) <= B r / sqrt(n)]{.kicker}

<!--en:8866d33b-->
通过 Jensen 不等式（$\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$）用均方根范数界定 $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$ 的期望欧几里得范数，即可得闭式上界：

<!--en:73042baa-->
- **独立符号的正交性**：由于 $\mathbb{E}[\varepsilon_i \varepsilon_j] = \mathbb{E}[\varepsilon_i]\mathbb{E}[\varepsilon_j] = 0$ 而 $\varepsilon_i^2 = 1$，所有交叉项 $i \neq j$ 全部消去。

<!--en:e1efa9d1-->
- **环境维度 $d$ 完全消失**：无论 $\mathbf{x}_i$ 位于 $\mathbb{R}^{10}$ 还是 $\mathbb{R}^{10^6}$，复杂度仅由范数乘积 $Br$ 决定，这为 **$L_2$ 权重衰减**提供了依据。

<!--en:0434993d-->
- **推广至两层 ReLU 网络**：对于 $\|\mathbf{w}\|_1 \le B_1$、$\|\mathbf{v}_j\|_2 \le B_2$ 的 $f(\mathbf{x}) = \sum_{j=1}^h w_j \mathrm{ReLU}(\langle\mathbf{v}_j, \mathbf{x}\rangle)$，有 $\widehat{\mathfrak{R}}_S \le \frac{2B_1 B_2 r}{\sqrt{n}}$，与隐藏宽度 $h$ 无关。

<!--en:91f775f7-->
::: {.slide title="Talagrand 收缩引理与间隔界"}

<!--en:fcd56210-->
[从实值打分到分类风险]{.kicker}

<!--en:6b666fb0-->
- **斜坡损失 $\phi_\gamma(u)$**：处处控制 $0\text{--}1$ 阶跃损失，且在 $[0, \gamma]$ 上是 $(1/\gamma)$-Lipschitz 的。

<!--en:d4aa5625-->
- **Talagrand 收缩**：将线性 Rademacher 复杂度 $Br/\sqrt{n}$ 乘以 $1/\gamma$，证明在任意维度 $d$ 下大间隔 $\gamma / B$ 都能保证低测试误差。

<!--en:a7b4efd2-->
::: {.slide title="与维度无关复杂度的 蒙特卡洛 验证"}

<!--en:fae9edc0-->
[代码中的经验 Rademacher 复杂度]{.kicker}

<!--en:53cf799e-->
对 $d \in \{2, 20, 1000\}$ 维中的 $n = 50$ 个单位向量（$B = r = 1$），在 $2{,}000$ 个随机符号向量上平均精确上确界 $\frac{B}{n}\bigl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\|_2$，验证了我们的理论：

<!--en:6720488c-->
- **为何高维下界更紧**：证明中唯一的不等式是 Jensen 不等式 $\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$。在 $d = 2$ 时，二维高斯的平均长度是均方根长度的 $\frac{\sqrt{\pi}}{2} \approx 0.89$ 倍（$0.125$ 对比 $0.141$）；在 $d \ge 20$ 时，薄球壳范数集中（§{sec_mdl-concentration-generalization}）使 $\|\mathbf{s}\|_2$ 在不同符号模式下近乎恒定，松弛度降至 $< 1\%$。

<!--en:bfa308da-->
::: {.slide title="一致收敛的终点：拟合随机标签"}

<!--en:f80ab8e6-->
[插值边界]{.kicker}

<!--en:2b3b1b3f-->
当模型族过参数化（在 $n = 50$ 个点上使用 $p = 2n = 100$ 个标准高斯特征）并能通过 $\mathbf{w} = \boldsymbol{\Phi}^+\boldsymbol{\varepsilon}$ 插值任意随机符号向量 $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$ 时，会发生什么？

<!--en:af31ef88-->
- **插值噪声迫使 $Br/\sqrt{n} \ge 1$**：由于 $\boldsymbol{\Phi}\mathbf{w} = \boldsymbol{\varepsilon}$ 在每种符号模式下都达到相关性 $1$，任何包含这些插值解的权重球 $\|\mathbf{w}\|_2 \le B$ 必有 $\widehat{\mathfrak{R}}_S(\mathcal{F}) \ge 1$ 与 $Br/\sqrt{n} \approx 2.4 > 1$。

<!--en:ed69113e-->
- **Zhang 等人（2017）的随机标签谜题**：由于深度神经网络能以零训练误差拟合随机标签，无约束架构类的 $2\mathfrak{R}_n(\mathcal{G}) \approx 1$，使整个类上的一致收敛界变得空洞：泛化取决于优化器所选出的特定解。

<!--en:1ed47356-->
::: {.slide title="最小范数插值与 SVD 谱"}

<!--en:6ad125e8-->
[双下降的解析机制]{.kicker}

<!--en:98e51cd5-->
- **为何 $p = n$ 处爆破**：在插值阈值 $p = n$ 处，残差消失，而随机方阵往往存在极小的奇异值 $\sigma_n \ll 1$，使 $1/\sigma_n$ 与 $\|\mathbf{w}\|_2$ 急剧放大。

<!--en:c4e6987a-->
- **为何 $p \gg n$ 时恢复**：继续增加特征会抬升 $\sigma_n$，并单调缩小最小范数插值解的范数（$\|\mathbf{w}_{p+1}\|_2 \le \|\mathbf{w}_p\|_2$）。

<!--en:68684069-->
::: {.slide title="在随机 ReLU 特征上模拟双下降"}

<!--en:7c26f661-->
[代码中的三个区域]{.kicker}

<!--en:3010b370-->
- **实验设置（$n = 40, d_{\mathrm{in}} = 15, \sigma_\xi = 0.1$）**：在 $20$ 次试验中扫描 $p \in [2, 400]$ 个嵌套随机 ReLU 特征，描出完整的双下降曲线。

<!--en:20253ebb-->
- **欠参数化（$p < 40$）**：经典 U 形曲线在 $p = 15$ 附近触底（$\mathrm{MSE} \approx 0.7$），随后随 $\|\mathbf{w}\|_2$ 增大而向阈值攀升。

<!--en:5e3740f1-->
- **插值峰值（$p = n = 40$）与二次下降（$p > 40$）**：测试 MSE 在 $p = 40$ 处飙升至约 $10\text{--}70$，高出 U 形谷底一到两个数量级，随后随 $\|\mathbf{w}\|_2$ 收缩至 $0.4$ 单调回落到 $p = 400$ 时的 $\approx 0.06$。

<!--en:cca2c9a5-->
::: {.slide title="剖析双下降扫描表"}

<!--en:0be10957-->
[奇异值、范数与基线]{.kicker}

<!--en:f047046f-->
检视 $p \in \{15, 38, 40, 42, 50, 80, 400\}$ 下的全部九项诊断指标，可揭示三个关键细节：

<!--en:554ca998-->
- **越过 $p = 40$ 后训练误差失明**：对所有 $p \ge 40$，训练 MSE 均为浮点零（$\sim 10^{-28}$），但测试 MSE 从 $p = 40$ 到 $400$ 下降超过 $100\times$，而 $\sigma_{\min}$（$0.02 \to 2.8$）与 $\|\mathbf{w}\|_2$（$10$–$30 \to 0.4$）准确追踪了这一变化。

<!--en:d946dd92-->
- **仅靠目标设定失配即可触发尖峰**：即使在 $p = 40$ 处，无噪声 `clean` 误差也大于 `noise` 误差，因为 $40$ 个 ReLU 脊函数沿 $\mathbf{u}_n$ 难以逼近线性教师。

<!--en:8d50675e-->
- **设定得当的小模型依然胜出**：尽管 $p = 400$ 击败了所有更小的 ReLU 模型，直接在 $15$ 个原始输入上做普通最小二乘可达 $\mathrm{MSE} \approx 0.006$，还要低 $10\times$。

<!--en:a2b8ee5f-->
::: {.slide title="插值拟合的偏差–方差分解"}

<!--en:ea128bdb-->
[干净误差 vs. 噪声误差]{.kicker}

<!--en:3fce2bad-->
- **$\boldsymbol{\Phi}^+$ 的线性性**：写出 $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y}_0 + \boldsymbol{\Phi}^+\boldsymbol{\xi}$，即可把无噪声目标逼近误差与标签噪声放大分离开来。

<!--en:190e17de-->
- **平均能量比**：当 $p \ge n$ 时，噪声误差等于 $\sigma_\xi^2$ 乘以 $n$ 个奇异方向上测试与训练特征能量比的平均。

<!--en:eafb138c-->
::: {.slide title="为何大宽度（p >> n）下过拟合变为良性"}

<!--en:607e82dc-->
[测试与训练特征能量比]{.kicker}

<!--en:49638831-->
- **阈值 $p = n = 40$（灾难性）**：$\mathbf{v}_n$ 是 $40$ 个训练点上的偶然挤压方向（$\sigma_{\min}^2/n \approx 10^{-5}$），而测试输入携有 $O(1)$ 能量，导致能量比高达 $\sim 10^4\times$。

<!--en:5532095f-->
- **宽极限 $p = 400$（良性过拟合）**：标签噪声被吸收到测试输入投影*同样*很小的低方差方向中，使平均能量比保持在 $\approx 0.9\times$。

<!--en:0b4839fe-->
::: {.slide title="诊断量 vs. 保证书：一致界的局限"}

<!--en:a201c34f-->
[理论能保证什么、什么依然开放]{.kicker}

<!--en:184dea20-->
如何将 Rademacher 间隔界 $\frac{Br}{\gamma\sqrt{n}}$ 与双下降扫描实验统一起来？

<!--en:ac3e4c9f-->
- **为何不能事后直接代入 $B$**：线性 Rademacher 界要求在观测 $S$ *之前*固定范数半径 $B$。为覆盖依赖数据的范数 $\|\hat{\mathbf{w}}\|_2$，**结构风险最小化**对几何阶梯半径 $B_j = 2^j$ 以失败预算 $\delta_j = \frac{\delta}{j(j+1)}$（$\sum_{j=1}^\infty \delta_j = \delta$）取并集界，至多在 $\|\hat{\mathbf{w}}\|_2$ 上付出 $2$ 倍因子外加 $O\bigl(\sqrt{\frac{\log\log\|\hat{\mathbf{w}}\|_2}{n}}\bigr)$ 置信项。

<!--en:de987bf8-->
- **容量乘积何时是诊断量而非上界**：在回归扫描中，$\|\hat{\mathbf{w}}\|_2 r/\sqrt{n}$ 追踪了测试 MSE 的峰值与回落（$15 \to 1.2$），说明了最小范数插值解落入*哪一个*子类，尽管无界平方损失并不属于 $[0, 1]$-损失定理的适用范围。

<!--en:1f7befbc-->
- **深度学习理论的开放前沿**：一致收敛界定的是预先指定类 $\mathcal{F}$ 中的*最坏*函数，而现代过参数化训练依赖**优化器的隐式偏差**（如最小范数或最大间隔），在足以拟合噪声的大函数类中选出良性解。

<!--en:a6fa62f5-->
::: {.slide title="泛化分析框架比较"}

<!--en:c9af3aca-->
[单模型、有限池、线性间隔、插值区域]{.kicker}

<!--en:13735e1a-->
| 场景 | 复杂度度量 | 泛化差距上界 / 缩放 | 关键前提或局限 |

<!--en:a8f3986d-->
| **单个固定模型** $\{f\}$ | $\mathfrak{R}_n = 0$ | $\sqrt{\frac{\log(2/\delta)}{2n}}$ | $f$ 必须在抽取测试集 $S$ *之前*固定 |

<!--en:3da97a0d-->
| **有限候选池** $\mathcal{F}$ | $\log\lvert\mathcal{F}\rvert$ | $\sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | 候选池 $\mathcal{F}$ 必须非自适应（无排行榜反馈） |

<!--en:48726893-->
| **一般无穷类** $\mathcal{G}$ | $2\,\mathfrak{R}_n(\mathcal{G})$ | $2\,\mathfrak{R}_n(\mathcal{G}) + \sqrt{\frac{\log(1/\delta)}{2n}}$ | 要求损失有界于 $[0, 1]$ 且数据独立同分布 |

<!--en:8f2cadbb-->
| **线性间隔分类器** | $\frac{Br}{\gamma\sqrt{n}}$ | $\hat{R}_\gamma(\mathbf{w}) + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | 与维度无关；当 $Br/\gamma \gtrsim \sqrt{n}$ 时变得空洞 |

<!--en:6bbb9297-->
| **两层 ReLU 网络** | $\frac{2B_1 B_2 r}{\sqrt{n}}$ | 由 $\ell_1 \times \ell_2$ 路径范数控制 | 与宽度无关，但训练后的范数常超过 $\sqrt{n}$ |

<!--en:da427d51-->
| **最小范数插值解** | $\sigma_{\min}(\boldsymbol{\Phi})$ 与有效秩 | 噪声误差 $\frac{\sigma_\xi^2}{n}\sum_i \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | 依赖算法；在 $p = n$ 处飙升，$p \gg n$ 时良性 |

<!--en:81c25b55-->
::: {.slide title="概念检验：一致收敛与双下降"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:6b1fc529-->
1. **超参数网格翻倍的样本代价**：利用有限类并集界 $n = \frac{\log(2/\delta) + \log\lvert\mathcal{F}\rvert}{2t^2}$，要在容差 $t = 0.01$ 下每次将候选模型数 $\lvert\mathcal{F}\rvert$ 翻倍，需要额外增加多少个验证样本？

<!--en:68165fb2-->
2. **插值分类器的 Rademacher 复杂度**：假设二元分类器族 $\mathcal{F} \subseteq \{\pm 1\}^{\mathcal{X}}$ 能打散训练集 $S$（即拟合任意符号模式 $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$）。$\widehat{\mathfrak{R}}_S(\mathcal{F})$ 以及相应的 Rademacher $0\text{--}1$ 风险界分别是多少？

<!--en:3db094a8-->
3. **区分两个零训练误差拟合**：在随机特征扫描中，$p = 42$ 与 $p = 400$ 的训练 MSE 均 $\approx 10^{-28}$。请列举 SVD 分析中能够区分两者泛化表现的三个量。

<!--en:557b98b6-->
**解答**：

<!--en:58e81bc1-->
1. 将 $\lvert\mathcal{F}\rvert$ 翻倍使 $\log\lvert\mathcal{F}\rvert$ 增加 $\log 2 \approx 0.693$，无论当前候选池多大，都只需额外 $\frac{\log 2}{2(0.01)^2} \approx 3{,}466$ 个验证样本。

<!--en:89419820-->
2. 因 $\mathcal{F}$ 精确匹配每个 $\boldsymbol{\varepsilon}$，有 $\widehat{\mathfrak{R}}_S(\mathcal{F}) = 1$。对 $0\text{--}1$ 损失类 $\mathcal{G}$，$\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{1}{2}$，于是复杂度惩罚 $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = 1.0$（$100\%$），上界变得空洞。

<!--en:15266594-->
3. 从 $p = 42$ 到 $p = 400$：(1) 解范数 $\|\mathbf{w}\|_2$ 从 $\sim 5$ 降至 $0.4$；(2) 最小奇异值 $\sigma_{\min}$ 从 $\sim 0.08$ 升至 $2.8$；(3) 沿 $\mathbf{v}_{\min}$ 的测试与训练特征能量比从 $\sim 500$–$800$ 降至 $\sim 2$。

<!--en:058097ff-->
::: {.slide title="小结：泛化与双下降"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:f932efc8-->
| 概念 | 数学形式 | 统计与深度学习作用 |

<!--en:141689ba-->
| **一致收敛** | $\sup_{f \in \mathcal{F}} \lvert\hat{R}_S(f) - R(f)\rvert \le t$ | 保护依赖数据的模型选择 $\hat{f} = \operatorname{argmin}_f \hat{R}_S(f)$ |

<!--en:a9e7841d-->
| **有限类并集界** | $\lvert\hat{R}_S(f) - R(f)\rvert \le \sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | 依托指数尾部，搜索 $\lvert\mathcal{F}\rvert$ 个固定模型仅付出 $\log\lvert\mathcal{F}\rvert$ 代价 |

<!--en:e422bab1-->
| **Rademacher 复杂度** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) = \mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\sup_{f \in \mathcal{F}} \frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr]$ | 幽灵样本对称化将泛化差距归结为拟合随机符号的能力 |

<!--en:574ed392-->
| **线性与间隔界** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) \le \frac{Br}{\sqrt{n}}$；$R_{0\text{--}1} \le \hat{R}_\gamma + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | 容量取决于范数乘积 $Br/\gamma$，而非维度 $d$ |

<!--en:53b2afa5-->
| **SVD 插值峰值** | $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y} = \sum_{i=1}^q \frac{\langle\mathbf{u}_i, \mathbf{y}\rangle}{\sigma_i}\mathbf{v}_i$ | $p = n$ 处 $\sigma_{\min}$ 坍缩导致 $\|\mathbf{w}\|_2$ 与测试误差爆破 |

<!--en:829a33b5-->
| **良性过拟合** | $\text{Noise MSE} = \frac{\sigma_\xi^2}{n}\sum_{i=1}^n \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | 当 $p \gg n$ 时，噪声被吸收进测试特征同样微弱的低能量方向 |
