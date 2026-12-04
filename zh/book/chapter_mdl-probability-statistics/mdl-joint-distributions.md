<!--en:56381601-->
# 联合分布与变换

<!--en:2474da82-->
在 :numref:`sec_mdl-random_variables` 中，我们把半径为 $1$ 的靶盘上的飞镖归约为单一数值：它到圆心的距离 $R$，其密度为 $2r$。然而飞镖实际上落在平面上的一个点，同时具有水平坐标 $X$ 与垂直坐标 $Y$。机器学习中我们建模的大多数对象都是这样成组出现的：一幅图像由成千上万个相互依赖的像素组成，每个监督学习问题都将输入与目标配对。仅仅知道每个变量各自的密度是不够的，因为单独的密度完全无法说明变量之间如何联动。

<!--en:15bbcff8-->
本节围绕两个问题展开。第一个问题是：一个变量能告诉我们关于另一个变量的多少信息？如果飞镖落在靶盘顶部附近的 $Y=0.9$ 处，那么 $X$ 必然位于中线两侧 $0.44$ 以内，因此观测到 $Y$ 显然为我们提供了关于 $X$ 的信息。然而出人意料的是，无论 $Y$ 取何值，我们对 $X$ 的最佳单点猜测依然是 $0$，且两个坐标之间的协方差为零。依赖性、可预测性与相关性是三个截然不同的概念，我们需要二元联合密度才能将它们区分开来。第二个问题是：当我们对随机变量做变换时（例如神经网络层作用于输入，或采样器重塑均匀噪声），密度会发生什么变化？我们已经看到飞镖的距离可以由均匀变量 $U$ 通过 $R=\sqrt U$ 生成，而开平方把平坦密度变成了线性密度 $2r$。显然，变换对密度的影响远不止重新标注坐标轴那么简单。

<!--en:b591a8fe-->
本节有三个结论在全书后续部分承担最主要的分量：全方差公式（:eqref:`eq_mdl-tower`）、作为最优平方误差预测器的条件均值 :eqref:`eq_mdl-best_predictor`，以及变量替换公式（:eqref:`eq_mdl-cov_density`）。协方差矩阵以及“相关系数本质上是余弦”的几何评注在初读时可以放心跳过。

<!--en:e6724ecb-->
## 联合密度与条件密度

<!--en:a253ea56-->
关于一对连续随机变量我们可能提出的一切问题，都浓缩在一个二元函数中。让我们先定义这个函数，再看看如何从中提取三个核心量：单个坐标自身的分布、在观测到另一坐标后该坐标的分布，以及给定另一坐标时它的平均值——这正是回归模型所估计的对象。

<!--en:1debf484-->
### 联合密度与边缘密度

<!--en:fcbb61a4-->
正如一维密度衡量短区间上单位长度的概率，二维密度衡量小正方形上单位面积的概率。二元组 $(X,Y)$ 的*联合密度* $p_{X,Y}$ 给出落点位于 $(x,y)$ 处、边长为 $\epsilon$ 的小正方形内的概率，近似等于面积乘以密度：

<!--en:cd5b1892-->
与一维情形相同，用这样的小正方形铺满平面区域 $\mathcal D$ 便引出正式定义：$p_{X,Y}\ge0$，且 $P((X,Y)\in\mathcal{D})=\iint_{\mathcal{D}} p_{X,Y}(x,y)\,dx\,dy$，因此联合密度在整个平面下的总体积等于 $1$。对 $n$ 个变量，只需将小正方形换为 $n$ 维小长方体、将二重积分换为 $n$ 重积分，定义完全相同。

<!--en:ef023486-->
对于我们的飞镖，单位圆盘内各处等可能，靶盘面积为 $\pi$，因此联合密度在圆盘内为 $p_{X,Y}(x,y)=1/\pi$，在圆盘外为 $0$。注意，尽管该密度在圆盘上是平坦的，却无法写成 $x$ 的函数与 $y$ 的函数之积：靶盘的圆形边界把两个坐标绑定在了一起。

<!--en:00669453-->
我们常常已知联合密度，却只关心其中一个坐标自身的分布，即其*边缘分布*。一条窄竖带 $X\in[x,x+\epsilon]$ 的概率约为 $\epsilon\,p_X(x)$。把这条竖带沿 $y$ 方向切成小正方形并把概率相加，得

<!--en:7811ed48-->
约去一个因子 $\epsilon$，并认出余下的求和是关于 $y$ 的 Riemann 和，便得

<!--en:07fa231a-->
用语言来说，$x$ 处的边缘密度就是联合密度沿 $x$ 处竖带的积分，如 :numref:`fig_mdl-prob-marginal` 所示：我们只需把不需要的变量*积分消去*。对飞镖而言，$x$ 处的竖带穿过靶盘的区间为 $-\sqrt{1-x^2}$ 到 $\sqrt{1-x^2}$，于是

<!--en:04bde322-->
这勾勒出一个半圆。快速验算一下：$\int_{-1}^1\sqrt{1-x^2}\,dx$ 是半个单位圆盘的面积 $\pi/2$，因此 $p_X$ 的积分确为 $1$。尽管联合密度是平的，边缘密度却是弯曲的：穿过靶盘中部的竖带比靠近边缘的竖带更长。

<!--en:73138f70-->
![以等高线呈现的连续联合密度 $p_{X,Y}(x,y)$，其中高亮标出 $x$ 处的一条竖带。沿该竖带对所有 $y$ 积分联合密度，即得下方 $\mathit{x}$ 轴上边缘密度 $p_X(x)$ 的高度。让竖带扫过所有 $x$ 便绘出完整的边缘密度。](../img/mdl-prob-marginal.svg)

<!--en:7a29a033-->
### 条件密度与独立性

<!--en:72fa3869-->
一旦观测到 $Y=y$，我们对 $X$ 的密度应如何更新？对离散变量，答案很简单：$P(X=x\mid Y=y)=P(X=x,Y=y)/P(Y=y)$。然而对连续密度，由于 $P(Y=y)=0$，该公式变成了零除以零。破解办法仍是最初定义密度时的极限论证：先以具有正概率的窄水平带 $Y\in[y,y+\epsilon]$ 为条件，再让带宽趋于零。对分子应用小正方形近似、对分母应用一维法则，得

<!--en:91106c9f-->
在这条带内，短 $x$ 区间的概率等于其长度 $\epsilon$ 乘以 $p_{X,Y}(x,y)/p_Y(y)$。这一比值就是给定 $Y=y$ 时 $X$ 在单位长度上的概率，因此我们定义*条件密度*为

<!--en:87c8fc54-->
对每个满足 $p_Y(y)>0$ 的固定 $y$，这都是关于 $x$ 的合法密度：它非负，且由边缘分布法则 :eqref:`eq_mdl-marginal`，其积分为 $p_Y(y)/p_Y(y)=1$。从几何上看，我们沿水平线 $Y=y$ 切开联合密度曲面，再将该截面重新归一化至单位面积。对飞镖而言，水平线 $Y=y$ 截过靶盘的弦为 $[-\sqrt{1-y^2},\sqrt{1-y^2}]$，于是

<!--en:2d9b9396-->
给定 $Y=y$ 时，水平位置 $X$ 在高度 $y$ 对应的弦上均匀分布。因为弦长随 $|y|$ 增大而缩短，观测到 $Y$ 会改变 $X$ 的分布。

<!--en:edaa42ce-->
移项整理 :eqref:`eq_mdl-cond_density` 即得*链式法则* $p_{X,Y}(x,y)=p_{X\mid Y}(x\mid y)\,p_Y(y)$。用两种方式写出联合密度 $p_{X\mid Y}\,p_Y=p_{Y\mid X}\,p_X$ 并解出 $p_{X\mid Y}$，便得*密度的 贝叶斯法则*：

<!--en:123add04-->
正如 :numref:`sec_prob` 中离散变量的 贝叶斯定理一样，这一恒等式将“由 $X$ 生成 $Y$ 的模型”转化为“见到 $Y$ 之后关于 $X$ 的分布”。

<!--en:ba1fbb35-->
在特殊情形下，观测到 $Y$ 不提供任何关于 $X$ 的新信息，即只要 $p_Y(y)>0$ 就有 $p_{X\mid Y}(x\mid y)=p_X(x)$，此时我们称两变量*相互独立*，记作 $X\perp Y$。由链式法则，独立性等价于联合密度可因式分解为 $p_{X,Y}(x,y)=p_X(x)\,p_Y(y)$（至多相差概率为零的集合）：乘以 $p_Y(y)$ 推出一边，除以它推出另一边。

<!--en:f9d096af-->
直观上，独立性意味着在每一个高度 $y$ 上，$X$ 的条件密度都是同一个关于 $x$ 的函数，位置与形状完全一致。考虑单位正方形 $[0,1]^2$ 上的联合密度 $p_{X,Y}(x,y)=4xy$。其边缘密度为 $p_Y(y)=\int_0^1 4xy\,dx=2y$，从而无论 $y$ 取何值都有 $p_{X\mid Y}(x\mid y)=4xy/(2y)=2x$，因此 $X\perp Y$。飞镖则是反例：它在每个 $y$ 处的条件密度虽都是均匀分布，却支撑在长度随 $y$ 变化的弦上。

<!--en:7ed1524b-->
如 :numref:`fig_mdl-prob-conditional-slice` 所示，仅仅形状相同并不足以构成独立性。对相关变量对，三个高度处的条件密度形状相同但中心发生了偏移，因此两变量相互依赖；只有当联合密度可因式分解时，三条切片曲线才会完全重合。

<!--en:58117802-->
![以切片理解条件分布。左图：联合密度及其在 $y_0=-1,0,1$ 处的三条水平切片。右图：每条切片重新归一化为单位面积后得到的条件密度 $p(x\mid y_0)$。上排：一对相关变量，三个条件密度形状相同但中心偏移，条件分布依赖于 $y_0$，两变量不独立。下排：联合密度可因式分解的一对变量，三个条件密度完全重合，即相互独立。](../img/mdl-prob-conditional-slice.svg)

<!--en:3f2fe5b1-->
独立性还给出了两变量之和的简洁密度公式。当 $X\perp Y$ 时，二元组 $(X,X+Y)$ 在 $(x,s)$ 处的联合密度为 $p_X(x)\,p_Y(s-x)$，按 :eqref:`eq_mdl-marginal` 将 $x$ 积分消去即得*卷积* $p_{X+Y}(s)=\int p_X(x)\,p_Y(s-x)\,dx$。

<!--en:10cd18d3-->
### 条件期望

<!--en:582e3abf-->
回归模型根据输入预测目标。为与上一小节保持一致，我们仍以 $X$ 为目标、$Y$ 为观测输入（而在正文中二者记号相反）。用平方损失训练模型，就是在寻找使 $\mathbb{E}[(X-h(Y))^2]$ 尽可能小的函数 $h$。哪一个函数最优？在任意一条窄带 $Y\approx y$ 内，模型必须为分散分布的众多可能目标给出单一预测值。对任意随机变量 $X$，在均方距离下最接近它的常数 $c$ 是其均值 $\mu_X$，因为围绕 $\mu_X$ 展开平方得 $\mathbb{E}[(X-c)^2]=\textrm{Var}(X)+(\mu_X-c)^2$。这提示我们在每条窄带内预测 $X$ 的平均值。相应地，给定 $Y=y$ 时 $X$ 的*条件期望*就是条件密度的均值：

<!--en:5a4ecc3d-->
它就是所有满足 $Y=y$ 的结果中 $X$ 的平均值。随 $y$ 变化，$\mathbb{E}[X\mid Y{=}y]$ 描绘出一个关于 $y$ 的函数；将其在随机变量 $Y$ 处求值，便得到一个仅依赖于 $Y$ 的随机变量 $\mathbb{E}[X\mid Y]$。同样的带内平均对任意函数 $g$ 定义了 $\mathbb{E}[g(X,Y)\mid Y{=}y]=\int g(x,y)\,p_{X\mid Y}(x\mid y)\,dx$。因为因子 $h(Y)$ 在每条带内为常数，可以直接提到条件期望之外：

<!--en:2859c454-->
类似地，$X$ 在带内的离散程度由*条件方差* $\textrm{Var}(X\mid Y)=\mathbb{E}[X^2\mid Y]-(\mathbb{E}[X\mid Y])^2$ 度量，这无非是在每条带内应用 :numref:`sec_mdl-random_variables` 中的方差计算恒等式。

<!--en:f7bad574-->
直观上，把各条带的均值再求平均应当还原总体均值，而总体方差应当拆分为带内离散程度与带间离散程度之和。这两条结论都成立，其中第二条尤为实用。

<!--en:9035992c-->
**命题（全期望公式与全方差公式）**。*设 $X,Y$ 具有联合密度，且 $X$ 具有有限方差（对离散随机变量对，将积分替换为求和后恒等式照样成立）。则*

<!--en:5037c2b1-->
**证明**。对于第一个等式（又称*迭代期望法则*或*塔性质*），展开内层期望并利用链式法则 $p_{X\mid Y}(x\mid y)\,p_Y(y)=p_{X,Y}(x,y)$ 将各条切片重新拼回联合密度：

<!--en:957b0169-->
使 $p_Y(y)=0$ 的 $y$ 值处条件密度虽无定义，但由于 $Y$ 落在该集合上的概率为零，对等式两端均无贡献。将 $x$ 换为 $g(x,y)$ 重复相同计算，可得 $\mathbb{E}\bigl[\mathbb{E}[g(X,Y)\mid Y]\bigr]=\mathbb{E}[g(X,Y)]$。对于第二个等式，展开右端两项。对 $X^2$ 应用塔性质得

<!--en:a167c9e7-->
对随机变量 $\mathbb{E}[X\mid Y]$（由塔性质，其均值为 $\mathbb{E}[X]$）应用 $\textrm{Var}(Z)=\mathbb{E}[Z^2]-(\mathbb{E}[Z])^2$（:numref:`sec_mdl-random_variables`），得

<!--en:486712b7-->
将两式相加，中间项 $\mathbb{E}[(\mathbb{E}[X\mid Y])^2]$ 相互抵消，留下 $\mathbb{E}[X^2]-\mathbb{E}[X]^2=\textrm{Var}(X)$。$\blacksquare$

<!--en:8c199b27-->
第二个等式常被称为 *Eve 法则*，得名于其右端的字母顺序 E、V、V、E。它将 $X$ 的总方差拆为两部分：各条带内的平均方差（即使知道了 $Y$ 也无法消除），以及各条带均值本身的方差（即 $Y$ 所能解释的那部分变异）。统计学家以“方差分析”之名用这一分解将数据变异归因于不同分组。下面我们将证明，同一分解也彻底回答了我们的回归问题。

<!--en:1ef63c3b-->
**命题（条件均值是最优平方误差预测器）**。*设 $X$ 具有有限方差，$h$ 为任意满足 $\mathbb{E}[h(Y)^2]<\infty$ 的函数。则*

<!--en:5a6743c0-->
**证明**。记 $m(Y)=\mathbb{E}[X\mid Y]$，将预测误差拆成两部分：$X-h(Y)=(X-m(Y))+(m(Y)-h(Y))$。平方后得到两个平方项和一个交叉项，只需小心处理交叉项。由塔性质，第一个平方项的期望为 $\mathbb{E}[\textrm{Var}(X\mid Y)]$。交叉项 $2(X-m(Y))(m(Y)-h(Y))$ 的条件均值为零：因子 $m(Y)-h(Y)$ 仅依赖于 $Y$，可提出带内平均之外，剩下的 $\mathbb{E}[X-m(Y)\mid Y]=m(Y)-m(Y)=0$。再由塔性质，其总体期望同样为零。$\blacksquare$

<!--en:90709fae-->
观察右端两项：第一项完全不依赖于 $h$，而第二项非负，且在 $h(Y)=\mathbb{E}[X\mid Y]$ 时取零。因此，条件均值是平方误差下的最优预测器，没有任何预测器能获得比带内平均方差更低的期望平方误差。于是，用平方损失训练的神经网络本质上是在估计 $\mathbb{E}[\textrm{target}\mid\textrm{input}]$，这正是 :numref:`sec_linear_regression` 对其模型的解释（在那里写作 $\mathbb{E}[y\mid\mathbf x]$）。

<!--en:07ca21b7-->
两个例子可以让这一分解更具体。首先回到飞镖，尝试由 $Y$ 预测 $X$。给定 $Y=y$，水平坐标 $X$ 在关于 $0$ 对称的弦上均匀分布，因此 $\mathbb{E}[X\mid Y=y]=0$。半宽为 $w$ 的区间上的均匀变量方差为 $w^2/3$，从而 $\textrm{Var}(X\mid Y=y)=(1-y^2)/3$。由对称性，$\mathbb{E}[X^2]=\mathbb{E}[Y^2]=\tfrac12\mathbb{E}[R^2]=\tfrac14$，因此 Eve 法则给出

<!--en:13234ce1-->
全部方差都留在不可解释项中。知道 $Y$ 虽缩小了 $X$ 的取值范围，却从未移动其中心，因此即便 $X$ 与 $Y$ 相互依赖，由 $Y$ 预测 $X$ 的最优平方误差预测器仍是常数 $0$。

<!--en:0dc9e2c4-->
第二个例子：抽取一个二元标签 $Z$，以 $0.2$ 的概率取 $1$，以 $0.8$ 的概率取 $0$。给定 $Z=1$，从均值为 $3$、方差为 $1$ 的正态分布 $\mathcal N(3,1)$ 中抽取 $X$；给定 $Z=0$，从 $\mathcal N(-1,1)$ 中抽取 $X$。这种混合产生了 :numref:`fig_mdl-prob-pdf-area` 中的双峰密度。它的总体均值为 $0.2\cdot3+0.8\cdot(-1)=-0.2$。每个分量内部的方差均为 $1$，因此 $\mathbb{E}[\textrm{Var}(X\mid Z)]=1$。在分量之间，$\mathbb{E}[X\mid Z]$ 取值 $3$ 与 $-1$，其方差为 $0.2\cdot0.8\cdot(3-(-1))^2=2.56$。于是总方差为 $3.56$，标签 $Z$ 解释了其中的 $2.56/3.56=72\%$。在一百万次抽样的样本中，经验组内项与组间项会落在 $1$ 和 $2.56$ 附近。运行代码前先猜一猜：二者之和与样本方差只是大致相等，还是精确相等？

<!--en:a52a0cbd-->
精确相等。每一项都落在各自理论值（$1$ 与 $2.56$）附近，在小数点后第三位带有抽样噪声，但二者之和在每次运行中都精确等于样本方差（至多相差末位打印舍入）。Eve 法则对样本本身就是一条精确恒等式，只需让经验分组比例与组内样本方差分别扮演概率和条件方差的角色。

<!--en:ff696632-->
## 协方差与相关性

<!--en:2a06d896-->
条件均值刻画了 $X$ 的平均值如何随 $Y$ 变化，它是一个完整的函数。但我们往往更想要一个汇总数字：$X$ 和 $Y$ 是倾向于一起变大，还是一个变大时另一个倾向于变小？协方差就是这个数字。它有两个局限，本节其余部分将分别解决或揭示它们：第一，协方差带有两个变量的量纲，相关系数可以消除这一问题；第二，协方差只能检测直线趋势，而这是任何重新缩放都无法弥补的。

<!--en:a98ec867-->
### 协方差

<!--en:726f2b3e-->
:numref:`sec_prob` 将*协方差*定义为两个变量各自偏离均值的乘积之期望。对以概率 $p_{ij}$ 取值 $(x_i,y_j)$ 的离散变量 $X,Y$，它是

<!--en:84c48a11-->
其中第二个形式通过展开乘积得到，与方差的计算公式如出一辙。特别地，$\textrm{Cov}(X,X)=\textrm{Var}(X)$。本节全程假设两个方差均有限；由于 $|xy|\le(x^2+y^2)/2$，$XY$ 的期望必然存在。

<!--en:7c52a5eb-->
举个具体例子：设 $X\in\{1,3\}$、$Y\in\{-1,3\}$，其联合概率为

<!--en:2b28a8d8-->
其中参数 $\theta\in[0,1]$。下文称之为*四格例子*。每个变量都以 $\tfrac12$ 的概率取各自的两个值，因此 $\mu_X=2$、$\mu_Y=1$。乘积的期望为

<!--en:bc3285a4-->
从而 $\textrm{Cov}(X,Y)=4\theta-2$：在 $\theta=1$ 时为 $+2$，在 $\theta=0$ 时为 $-2$，在 $\theta=\tfrac12$ 时为 $0$。

<!--en:eb468ba1-->
对具有联合密度的连续变量，求和变为二重积分：

<!--en:2c8bb2ea-->
即按联合密度对偏差乘积求平均。对我们的飞镖，两坐标均值均为 $0$，且 $\textrm{Cov}(X,Y)=\mathbb{E}[XY]=\frac1\pi\iint_{\textrm{disk}}xy\,dx\,dy=0$，因为被积函数关于 $x$ 是奇函数而圆盘对称。然而正如缩短的弦所表明的，$X$ 与 $Y$ 并不独立。协方差只寻找线性趋势，而飞镖的圆形依赖中不存在线性趋势，因此零协方差并不意味着独立（:numref:`sec_prob` 给出了离散反例 $Y=X^2$）。:numref:`fig_mdl-prob-dart-three-questions` 在圆盘上展示了这两项事实。

<!--en:28d5f140-->
![飞镖的坐标相互依赖，却在均值上不可预测且不相关。(a) 高度 $Y=0.9$ 处的弦将 $X$ 限制在 $|X|\le0.44$ 内，而中部的弦要长得多，因此 $X$ 依赖于 $Y$。每条弦的中心都在 $x=0$（绿点），因此 $\mathbb{E}[X\mid Y]=0$。(b) 乘积 $xy$ 在两个象限为正、另两个象限为负，且四个象限面积相等，因此 $\mathrm{Cov}(X,Y)=0$。](../img/mdl-prob-dart-three-questions.svg)

<!--en:e772bdfc-->
协方差还带有两个变量的量纲。在 :numref:`fig_mdl-prob-covariance` 中，下排绘制的与上排完全是同一批抽样，只是把 $Y$ 从美元换算成了美分。尽管点云形状毫无变化，每个样本协方差都骤增了 $100$ 倍。脱离量纲来看，协方差只有正负号有意义；下面的相关系数则彻底剥离了量纲。

<!--en:816b821d-->
![上排：协方差调为负、零、正（从左到右）的 $(X,Y)$ 散点云，$Y$ 以美元计：负协方差使点云向右下倾斜，零协方差使其呈圆形，正协方差使其向右上倾斜。下排：完全相同的抽样将 $Y$ 换算为美分。每个样本协方差都乘以 $100$，而每幅子图左上角的相关系数 $\rho$ 保持不变：协方差的大小带有量纲，唯有符号是无量纲的。](../img/mdl-prob-covariance.svg)

<!--en:750af7e0-->
协方差对每个自变量都是线性的。加上常数会把变量及其均值平移相同幅度，因此平移从偏差中消去，而乘法因子则直接提出：$\textrm{Cov}(cX+d,Y)=c\,\textrm{Cov}(X,Y)$。同理，和的偏差等于偏差之和，由期望线性性有 $\textrm{Cov}(X+Z,Y)=\textrm{Cov}(X,Y)+\textrm{Cov}(Z,Y)$，第二个自变量位置同样满足这些规则。此外，独立变量的协方差必为零：只要联合密度可因式分解，$\mathbb{E}[XY]$ 的二重积分就会拆成 $\mathbb{E}[X]\,\mathbb{E}[Y]$。

<!--en:313a8bc3-->
协方差也补全了和的方差公式。记 $\tilde X=X-\mu_X$、$\tilde Y=Y-\mu_Y$。由线性性，$X+Y$ 的均值为 $\mu_X+\mu_Y$，偏差为 $\tilde X+\tilde Y$。展开 $\mathbb{E}[(\tilde X+\tilde Y)^2]=\mathbb{E}[\tilde X^2]+2\,\mathbb{E}[\tilde X\tilde Y]+\mathbb{E}[\tilde Y^2]$，得

<!--en:e96298d3-->
当 $X$ 与 $Y$ 独立时，协方差为零，方差直接相加。

<!--en:b629c7a5-->
这一法则最重要的推论体现在对大量样本求平均时。同样展开 $n$ 个偏差之和的平方，可得 $\textrm{Var}(\sum_i X_i)=\sum_i\sum_j\textrm{Cov}(X_i,X_j)$。假设 $X_1,\ldots,X_n$ 相互独立且具有共同方差 $\sigma^2$。所有交叉项均为零，因此总和的方差为 $n\sigma^2$；再乘以缩放因子 $c=1/n$ 会使方差除以 $n^2$。于是样本均值 $\bar X_n=\frac1n\sum_{i=1}^n X_i$ 的方差为

<!--en:863fd8b9-->
对 $n$ 个独立样本求平均会把方差除以 $n$、把标准差除以 $\sqrt n$：要想把典型误差减半，需要四倍的样本量。这种 $\sigma/\sqrt n$ 的标度律支撑着每一种*蒙特卡洛*估计——即用模拟样本的平均值来代替期望（:numref:`subsec_mdl-monte-carlo`）。对我们的飞镖，$n$ 次独立投掷的平均距离方差为 $1/(18n)$，因此投掷 $556$ 支飞镖就足以将其标准差压低到 $0.01$。注意，$\sigma/\sqrt n$ 的收敛速率要求方差有限。而*大数定律*本身（断言 $\bar X_n$ 收敛到均值）只需要均值有限（:numref:`sec_mdl-statistics`）。Cauchy 分布二者皆无，无论 $n$ 多大，其样本均值都永远不会稳定下来。

<!--en:41986c8e-->
### 相关性

<!--en:e20db842-->
四格例子里的协方差 $4\theta-2$ 算大还是算小，取决于 $X$ 与 $Y$ 的量纲。为了剥离量纲，我们除以携带完全相同量纲的两个标准差，定义*相关系数*：

<!--en:ede3a592-->
:numref:`sec_prob` 曾指出 $\rho$ 总位于 $-1$ 与 $1$ 之间。下面我们证明这个界，并看清等号究竟何时成立。

<!--en:f64523fb-->
**命题（相关系数界）**。*对任意具有有限非零方差的 $X,Y$，有 $-1\le\rho(X,Y)\le 1$。等号成立当且仅当存在常数 $c\ne0$ 与 $d$ 使 $Y=cX+d$ 以概率一成立，其中 $c>0$ 时 $\rho=1$，$c<0$ 时 $\rho=-1$。*

<!--en:a6e1aa68-->
**证明**。方差永不为负，因此对任意实数 $t$ 都有 $\textrm{Var}(tX+Y)\ge 0$。应用和的方差法则与仿射缩放法则，上式化为关于 $t$ 的二次多项式：

<!--en:b48674cd-->
首项系数为正且永不低于零的二次多项式至多有一个实根，因此其判别式必非正：

<!--en:537f55d7-->
两边同除以 $\sigma_X^2\sigma_Y^2$ 得 $\rho^2\le 1$。若 $\rho^2=1$，则判别式为零，该二次式存在重根 $t^\star$ 满足 $\textrm{Var}(t^\star X+Y)=0$。方差为零的随机变量以概率一为常数，于是 $Y=-t^\star X+d$ 以概率一成立，且因 $\textrm{Var}(Y)>0$ 必有 $t^\star\ne0$。反之，若 $Y=cX+d$（$c\ne0$），则 $\textrm{Cov}(X,Y)=c\,\textrm{Var}(X)$ 且 $\sigma_Y=|c|\sigma_X$，得 $\rho=c/|c|=\pm1$。$\blacksquare$

<!--en:527cc035-->
相关系数度量的是 $X$ 与 $Y$ 紧贴一条直线的程度以及该直线斜率的符号，但忽略斜率的大小：$Y=0.5X$ 与 $Y=2X$ 的相关系数都是 $\rho=1$。在四格例子中，$\sigma_X=1$、$\sigma_Y=2$，因此 $\rho=(4\theta-2)/2=2\theta-1$，当 $\theta$ 从 $0$ 变到 $1$ 时从 $-1$ 扫到 $1$。:numref:`fig_mdl-prob-correlation` 突出了 $\rho$ 的两个盲区：两团相关系数相同但斜率不同的点云，以及一团落在抛物线上却相关系数为零的点云。

<!--en:e110444f-->
![相关系数度量线性关系的紧密程度与斜率符号，而非斜率大小：(a) 与 (b) 的斜率分别为 $0.5$ 和 $2$，却具有相同的 $\rho\approx0.9$。它还会漏掉非线性关系：在 (c) 中 $Y$ 是 $X$ 的确定函数，但 $\rho\approx0$。](../img/mdl-prob-correlation.svg)

<!--en:0a865223-->
注意上面的证明正是 Cauchy–Schwarz 不等式 $|\mathbf u^\top\mathbf v|\le\|\mathbf u\|\,\|\mathbf v\|$ 的经典证法，这绝非巧合：相关系数本质上就是一个余弦值。在有限方差零均值随机变量构成的空间中，乘积的期望充当内积（将以概率一相等的两个变量视为同一元素）。对中心化变量 $\tilde X$ 与 $\tilde Y$，该内积为 $\langle \tilde X,\tilde Y\rangle=\mathbb{E}[\tilde X\tilde Y]=\textrm{Cov}(X,Y)$，诱导长度即标准差 $\|\tilde X\|=\sqrt{\mathbb{E}[\tilde X^2]}=\sigma_X$，而相关系数正是余弦 $\langle \tilde X,\tilde Y\rangle/(\|\tilde X\|\,\|\tilde Y\|)$。从几何上看，不相关变量彼此正交，而 $\rho=\pm1$ 意味着它们彼此平行。

<!--en:886db974-->
### 协方差矩阵

<!--en:b0501049-->
当我们同时跟踪 $n$ 个变量时，每一对变量都有一个协方差，最自然的组织方式就是排成矩阵。对均值为 $\boldsymbol\mu$ 的随机向量 $\mathbf X=(X_1,\ldots,X_n)^\top$，其*协方差矩阵*是偏差向量与自身外积的期望：

<!--en:36a0bb8b-->
它的对角线存放各个方差，非对角线存放两两协方差。因为 $\textrm{Cov}(X_i,X_j)=\textrm{Cov}(X_j,X_i)$，该矩阵是对称的。它还是半正定的：对任意固定向量 $\mathbf a$，标量投影 $\mathbf a^\top\mathbf X=\sum_i a_iX_i$ 的偏差为 $\mathbf a^\top(\mathbf X-\boldsymbol\mu)$，于是

<!--en:3eb12e1b-->
换言之，二次型 $\mathbf a^\top\boldsymbol\Sigma\,\mathbf a$ 就是数据投影到方向 $\mathbf a$ 上的方差，而方差永不为负。对飞镖而言，$\boldsymbol\Sigma=\operatorname{diag}(\tfrac14,\tfrac14)$：两坐标不相关且离散程度相同。在后文中，$\boldsymbol\Sigma$ 的特征向量将作为主成分分析的方向（:numref:`sec_mdl-svd-low-rank`）以及多元高斯分布椭圆等高线的主轴（:numref:`sec_mdl-distributions`）再次登场。

<!--en:e6e593f6-->
## 随机变量的变换

<!--en:9f747979-->
机器学习无时无刻不在对随机变量做变换：激活函数作用于预激活值，采样器重塑均匀噪声，归一化流把简单的高斯分布扭曲成复杂的数据分布。如果 $X$ 具有已知密度且令 $Y=g(X)$，那么 $Y$ 的密度是什么？

<!--en:f2fd984e-->
### 一维法则

<!--en:70961cd6-->
你最初可能会猜 $p_Y(y)=p_X(g^{-1}(y))$，但这是错的，我们的飞镖已经揭示了原因。飞镖的距离可以由 $[0,1]$ 上的均匀变量 $U$ 通过 $R=\sqrt U$ 生成，而这一映射把 $U$ 的平坦密度变成了倾斜密度 $2r$。原因在于变换下守恒的是概率质量，而不是密度高度。$x$ 附近宽为 $\Delta x$ 的窄区间承载约 $p_X(x)\,\Delta x$ 的概率，$g$ 将其映射到 $y=g(x)$ 附近宽约 $\Delta y=|g'(x)|\,\Delta x$ 的区间，后者必须承载相同的概率：

<!--en:2737084e-->
凡是 $g$ 拉伸数轴的地方，同样的概率被摊到更宽的区间上，因此密度必须按拉伸因子 $|g'(x)|$ 变薄；凡是 $g$ 压缩数轴的地方，密度就必须升高。:numref:`fig_mdl-prob-change-of-variables` 以 $Y=e^X$ 为例展示了这两条等面积竖带。

<!--en:179dff8f-->
![变量替换。$p_X$ 下方（底部）宽为 $\Delta x$ 的区间被 $g$ 映射到 $p_Y$ 左侧宽为 $\Delta y=g'(x)\,\Delta x$ 的区间。两块阴影区域的面积对应相同的概率，因此在 $g$ 拉伸之处（$\Delta y>\Delta x$），密度 $p_Y$ 必须按因子 $|g'(x)|$ 降低。此处 $X\sim\mathcal N(0,1)$ 且 $Y=e^X$。](../img/mdl-prob-change-of-variables.svg)

<!--en:08601335-->
**命题（一维变量替换）**。*设 $X$ 具有在开区间 $I$ 上连续的密度 $p_X$，且 $P(X\in I)=1$；设 $g:I\to\mathbb{R}$ 连续可微且在 $I$ 上 $g'\ne0$，从而 $g$ 严格单调且一一对应。则 $Y=g(X)$ 具有密度*

<!--en:c5c32fc8-->
*该式在区间 $g(I)$ 上成立，在区间外为 $0$。*

<!--en:bdb7ea7b-->
**证明**。先假设 $g$ 递增。此时 $g(X)\le y$ 成立当且仅当 $X\le g^{-1}(y)$，因此对 $y\in g(I)$，两者的 CDF 满足 $F_Y(y)=F_X(g^{-1}(y))$。由链式法则和 $F_X' = p_X$（:numref:`sec_mdl-random_variables`）求导，得 $p_Y(y)=p_X(g^{-1}(y))\,\frac{dg^{-1}}{dy}(y)$。若改为 $g$ 递减，则 $g(X)\le y$ 当且仅当 $X\ge g^{-1}(y)$，于是 $F_Y(y)=1-F_X(g^{-1}(y))$。求导引入的负号正好抵消 $dg^{-1}/dy$ 的负号；取绝对值便统一了两种情形。无论哪种情形，$F_Y$ 在承载全部概率的区间 $g(I)$ 上都连续可微，由微积分基本定理，其导数即为 $Y$ 的密度。$\blacksquare$

<!--en:93dc33ff-->
用语言表述，$y$ 处的新密度等于原密度在映射到 $y$ 的原像点处的值，再乘以逆映射的局部压缩因子。由于在 $x=g^{-1}(y)$ 处有 $dg^{-1}/dy=1/g'(x)$，这正是我们从拉伸论证得到的同一因子 $1/|g'(x)|$。

<!--en:8eecd991-->
逆变换采样本身就是一次变量替换，该法则能立刻从采样器还原飞镖距离的密度。取 $X=U$ 在 $I=(0,1)$ 上均匀分布，令 $g(u)=\sqrt u$，则 $g^{-1}(r)=r^2$ 且 $|dg^{-1}/dr|=2r$。:eqref:`eq_mdl-cov_density_1d` 给出 $p_R(r)=1\cdot 2r$，正是飞镖距离的密度。

<!--en:0c493b73-->
当 $g$ 不是一一对应时，多个输入点可能映射到同一个输出 $y$，它们的概率贡献直接相加：

<!--en:a4578f88-->
只要 $y$ 仅有有限个原像且每个原像处都满足 $g'(x)\ne0$。对于 $Y=X^2$ 与 $y>0$，两个原像 $\pm\sqrt y$ 处都有 $|g'|=2\sqrt y$，因此 $p_Y(y)=[p_X(\sqrt y)+p_X(-\sqrt y)]/(2\sqrt y)$。条件 $g'\ne0$ 确实至关重要：ReLU 激活函数在整个负半轴 $(-\infty,0)$ 上都有 $g'=0$，把那里的全部质量折叠到单点 $0$ 上，产生一个点原子而非纯密度（练习 :exref:`ex_mdl-random-variables-rectified-gaussian`）。

<!--en:de8b3d37-->
举一个具体算例：设 $X\sim\mathcal N(0,1)$ 具有标准正态密度 $p_X(x)=e^{-x^2/2}/\sqrt{2\pi}$，令 $Y=e^X$。这里对 $y>0$ 有 $g^{-1}(y)=\log y$ 且 $|dg^{-1}/dy|=1/y$，因此变量替换法则给出*对数正态*密度：

<!--en:d034beba-->
开头的因子 $1/y$ 正是变量替换修正项。令 $\log p_Y(y)=-\log y-\tfrac12(\log y)^2+\textrm{const}$ 的导数为零得 $\log y=-1$，因此真实密度的峰值在 $y=e^{-1}\approx0.368$。相比之下，朴素猜测 $p_X(\log y)$ 的峰值在 $y=1$，而且它甚至不是合法密度：作代换 $y=e^x$，其总面积为 $\int p_X(x)\,e^x\,dx=\mathbb{E}[e^X]=e^{1/2}\approx1.65$（配方得 $x-x^2/2=\tfrac12-\tfrac12(x-1)^2$）。

<!--en:c2636c59-->
同样的计算给出各阶矩 $\mathbb{E}[Y^k]=\mathbb{E}[e^{kX}]=e^{k^2/2}$，每一阶都是有限的。即便如此，上尾 $P(Y>t)=P(X>\log t)$ 仍比任何关于 $t$ 的指数函数衰减得更慢。因此，对数正态分布是重尾分布，但与 Cauchy 分布不同，它拥有全部有限阶矩。

<!--en:1320db2a-->
让我们将 $10^5$ 个 $e^X$ 样本的直方图与这两条候选曲线画在一起。我们已经知道朴素曲线多围出了 $0.65$ 的面积；看图之前，不妨先猜猜这多出来的面积落在哪里。

<!--en:329a728b-->
在抽样噪声允许的范围内，直方图紧贴对数正态密度，峰值明显位于 $y=1$ 左侧、接近 $e^{-1}$ 处。朴素曲线把峰值放错了位置：因为它等于真实密度乘以 $y$，在 $y<1$ 时低于数据，在 $y>1$ 时高于数据，而且高出的倍数越往尾部越大。

<!--en:79b80949-->
### 多元法则

<!--en:81674f5d-->
在高维空间中，变换拉伸的是面积和体积而非长度，因此拉伸因子变成了行列式。先看最简单的情形：线性映射 $\mathbf Y=\mathbf A\mathbf X$，其中 $\mathbf A=\operatorname{diag}(2,3)$。该映射把单位正方形变成面积为 $6=\det\mathbf A$ 的 $2\times3$ 矩形。由于矩形必须承载与原正方形相同的概率，$\mathbf Y$ 的密度在对应点处必须是 $\mathbf X$ 密度的六分之一：$p_{\mathbf Y}(\mathbf y)=p_{\mathbf X}(\mathbf A^{-1}\mathbf y)/6$。

<!--en:38bbf485-->
对非线性映射，局部拉伸因子逐点变化，多元积分的变量替换定理刻画了这一变化（:numref:`sec_mdl-integral_calculus`）。设 $g$ 是 $\mathbb{R}^n$ 中两个区域之间连续可微且逆映射也连续可微的双射，记 $J_{g^{-1}}$ 为逆映射偏导数组成的 Jacobian 矩阵。在局部，$g^{-1}$ 将体积按 $|\det J_{g^{-1}}|$ 缩放，因此在区域 $\mathcal D$ 的原像上的积分作代换 $\mathbf x=g^{-1}(\mathbf y)$ 得

<!--en:01b39b8d-->
现在令 $\mathbf Y=g(\mathbf X)$。事件 $\mathbf Y\in\mathcal D$ 与事件 $\mathbf X\in g^{-1}(\mathcal D)$ 完全相同，于是取 $f=p_{\mathbf X}$ 应用该定理得

<!--en:922bb96c-->
右端被积函数正是 $\mathbf Y$ 的密度：

<!--en:72f6d9cf-->
第二行利用了 $J_{g^{-1}}(\mathbf y)=J_g(\mathbf x)^{-1}$。让样本通过映射 $g$，无非是从其对数密度中减去局部体积拉伸的对数。由于 $\log|\det(J_2 J_1)| = \log|\det J_1| + \log|\det J_2|$，多个映射复合时只需减去各自对数行列式之和。这正是*归一化流*计算精确似然的机制：它们堆叠对数行列式计算代价低廉的可逆层 :cite:`rezende2015variational`，而 :numref:`sec_mdl-continuous-normalizing-flows` 将构造一种以微分方程步进为层的归一化流。练习 :exref:`ex_mdl-random-variables-affine-coupling` 将从零实现一个耦合层。

<!--en:7014b062-->
我们的飞镖提供了最后一个例证。用极坐标——距离 $R$ 与角度 $\Theta$——通过 $(x,y)=(r\cos\theta,r\sin\theta)$ 描述落点位置。从 $(r,\theta)$ 到 $(x,y)$ 的映射的 Jacobian 行列式为 $\cos\theta\cdot r\cos\theta-(-r\sin\theta)\sin\theta=r$，因此多元法则给出

<!--en:592f35e2-->
联合密度干脆利落地因式分解了：角度 $\Theta$ 在 $[0,2\pi)$ 上均匀分布，距离 $R$ 再次恢复密度 $2r$（这次直接来自 Jacobian），且两变量相互独立。在笛卡尔坐标系下，飞镖的 $X$ 与 $Y$ 相互依赖；换到恰当的坐标系后，完全相同的飞镖由两个独立变量描述。

<!--en:94f299eb-->
本节留下了一个关于平均值的核心问题尚未解答。我们现在知道 $n$ 个独立样本均值的方差为 $\sigma^2/n$ :eqref:`eq_mdl-var_mean`，却还不知道它的分布。Chebyshev 不等式（:numref:`sec_mdl-random_variables`）将这一方差转化为样本均值误差达到或超过 $\epsilon$ 的概率上界 $\sigma^2/(n\epsilon^2)$，但对有界或高斯抽样而言，这一上界过于悲观：真实误差概率随 $n$ 呈指数级衰减。我们将在 :numref:`subsec_mdl-gaussian-clt` 确定样本均值逼近的分布，并在 :numref:`sec_mdl-concentration-generalization` 建立指数衰减速率。不过在此之前，我们需要一份比飞镖本身丰富得多的分布目录。

<!--en:30ac03ff-->
## 小结

<!--en:7fb01995-->
边缘密度通过积分消去不需要的变量得到，条件密度通过沿窄带切开联合密度并重新归一化得到。条件均值是平方误差下的最优预测器，全方差公式将变量的方差拆分为条件变量所能解释的部分与无法解释的部分。协方差和相关系数度量的是线性关联而非一般依赖关系，对 $n$ 个具有有限方差的独立样本求平均可将方差降至 $\sigma^2/n$。在光滑可逆映射下，密度要除以局部体积拉伸（由 Jacobian 行列式的绝对值给出）。我们的飞镖将这些概念集于一身：它的笛卡尔坐标相互依赖却不相关，而在极坐标系下它们变成了两个相互独立的变量。

<!--en:2294243a-->
## 练习

<!--en:6d404002-->
1. **不相关但相互依赖**。白化（例如利用 :numref:`sec_mdl-svd-low-rank` 中的主成分）能使各坐标互不相关。下面这对变量的边缘坐标均为高斯分布且协方差为零。设 $X \sim \mathcal{N}(0, 1)$，$S$ 为独立于 $X$ 的随机符号且 $P(S = 1) = P(S = -1) = \tfrac12$，令 $Y = SX$。
    1. 通过计算 CDF 证明 $Y \sim \mathcal{N}(0, 1)$，并证明 $\textrm{Cov}(X, Y) = 0$。
    1. 比较 $P(|X| \le 1, |Y| \le 1)$ 与 $P(|X| \le 1)\,P(|Y| \le 1)$。$X$ 与 $Y$ 相互独立吗？
    1. 证明 $X + Y$ 在 $0$ 处有一个原子，因此 $X + Y$ 不是高斯分布。点 $(X, Y)$ 以概率一落在两条直线 $y = \pm x$ 之一上，而直线没有面积，在其上的二重积分为零。由此得出结论：尽管每个坐标都有密度，二元组 $(X, Y)$ 却没有联合密度。
   :exlabel:`ex_mdl-random-variables-uncorrelated-dependent`

<!--en:75527cf1-->
1. **对相关估计求平均**。正文为独立抽样推导了 $\textrm{Var}(\bar X_n) = \sigma^2/n$。对相关估计求平均的行为则截然不同。
    1. 设 $Y_1, \ldots, Y_n$ 各自的方差均为 $\sigma^2$，且任意两者之间的相关系数均为 $\rho$（正如在同一数据集上训练出的 $n$ 个集成成员的预测那样）。证明

       $$\textrm{Var}\Bigl(\frac1n\sum_{i=1}^n Y_i\Bigr) = \sigma^2\Bigl(\rho + \frac{1-\rho}{n}\Bigr).$$

       当 $n \to \infty$ 时，求平均能做到什么程度？
    1. 对 $Y_1, \ldots, Y_n$ 的协方差矩阵 $\boldsymbol\Sigma$ 应用 $\mathbf{a}^\top \boldsymbol\Sigma\, \mathbf{a} \ge 0$，证明 $\rho \ge -1/(n-1)$。给出达到该下界的随机变量例子。
   :exlabel:`ex_mdl-random-variables-using-textrmvar-x-y`

<!--en:82ac0693-->
1. [code] **高斯变量的 sigmoid 变换**。设 $X \sim \mathcal{N}(0, s^2)$ 是 sigmoid 单元的预激活值，令 $Y = \operatorname{sigmoid}(X)$，其反函数为 $\operatorname{logit}(y) = \log\bigl(y/(1-y)\bigr)$。
    1. 用 :eqref:`eq_mdl-cov_density_1d` 求 $(0, 1)$ 上的密度 $p_Y$。
    1. 对哪些 $s$，$y = \tfrac12$ 是 $p_Y$ 的局部极小点？将 $\log p_Y$ 写成 $z = \operatorname{logit}(y)$ 的函数可简化计算。
    1. 修改 `#random-variables-change-of-variables` 代码单元，对 $s \in \{1, \sqrt{2}, 3\}$ 比较 $Y$ 的直方图与 $p_Y$。$s = 3$ 时的直方图对反向传播流经这些单元时所乘的导数 $\operatorname{sigmoid}'(X) = Y(1 - Y)$ 意味着什么？
   :exlabel:`ex_mdl-random-variables-sigmoid-gaussian`

<!--en:bcd94d31-->
1. **可解释方差**。● 回归模型 $h$ 根据输入 $Y$ 预测目标 $X$。它所解释的方差比例为 $R^2 = 1 - \mathbb{E}\bigl[(X - h(Y))^2\bigr]/\textrm{Var}(X)$。
    1. 利用 :eqref:`eq_mdl-best_predictor` 与全方差公式（:eqref:`eq_mdl-tower`），证明对每个预测器都有 $R^2 \le \textrm{Var}\bigl(\mathbb{E}[X \mid Y]\bigr)/\textrm{Var}(X)$。对正文中的双分量混合（由标签 $Z$ 预测 $X$）以及飞镖（由 $Y$ 预测 $X$），计算这一上限。
    1. 给定输入时，目标以各 $\tfrac12$ 的概率取 $-1$ 或 $+1$。哪一个预测值最小化期望平方误差，目标取到该值的频率是多少？哪些预测值最小化期望绝对误差 $\mathbb{E}\bigl[|X - h(Y)|\bigr]$？
   :exlabel:`ex_mdl-random-variables-best-predictor`

<!--en:c4dd321f-->
1. [code] **仿射耦合层与 Box–Muller 方法**。● 归一化流堆叠在 :eqref:`eq_mdl-cov_density` 中对数行列式易于计算的可逆映射。RealNVP :cite:`dinh2017density` 的仿射耦合层将 $\mathbf{x} \in \mathbb{R}^2$ 映射到

   $$y_1 = x_1, \qquad y_2 = x_2\, e^{s(x_1)} + t(x_1),$$

   其中 $s$ 与 $t$ 是任意函数，例如小型神经网络。
    1. 写出逆映射与 Jacobian $J_g(\mathbf{x})$。证明无论 $s$ 与 $t$ 多复杂，都有 $\log|\det J_g(\mathbf{x})| = s(x_1)$。
    1. 设 $X_1$ 与 $X_2$ 为独立标准正态变量，取 $s(x_1) = \tanh(x_1)$、$t(x_1) = x_1^2/2$。用 :eqref:`eq_mdl-cov_density` 写出 $\log p_{\mathbf{Y}}(\mathbf{y})$ 的闭式表达式。用 NumPy 在 $[-6, 6] \times [-12, 24]$ 上以步长 $0.02$ 的网格求 $p_{\mathbf{Y}}$ 的值，检验其 Riemann 和接近 $1$。在若干随机点处，将对数行列式与有限差分 Jacobian 的行列式对比验证。
    1. 第一个坐标未经改变就通过了该层。无论 $s$ 和 $t$ 如何选择，$Y_1$ 的分布是什么？第二个耦合层应如何排布，才能使复合映射同时改变两个边缘分布，且复合映射的对数行列式是多少？
    1. 流也可以从均匀噪声映射到高斯分布。设 $U_1, U_2$ 在 $(0, 1)$ 上独立均匀分布，令 $R = \sqrt{-2\log U_1}$、$\Theta = 2\pi U_2$ 以及 $(Z_1, Z_2) = (R\cos\Theta, R\sin\Theta)$。用一维法则求 $R$ 的密度，再求 $(R, \Theta)$ 的联合密度，最后利用正文中的极坐标 Jacobian 换回笛卡尔坐标，证明 $Z_1$ 与 $Z_2$ 是独立标准正态变量。这就是 Box–Muller 方法。用 $10^5$ 个样本检验 $(Z_1, Z_2)$ 的样本协方差矩阵接近单位矩阵。
   :exlabel:`ex_mdl-random-variables-affine-coupling`

<!--en:b526d670-->
[讨论](https://d2l.discourse.group/t/36880)

<!--en:15cc7cd3-->
联合分布与变换：条件化、协方差与 Jacobian<br>**联合与边缘密度 · 条件切片 · Eve 法则 · 最优 MSE 预测器 · 协方差与相关性 · Jacobian 变量替换**

<!--en:b0049432-->
::: {.slide title="依赖性、可预测性与相关性各不相同"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:4338afb3-->
- **相互依赖（$p_{X,Y} \ne p_X p_Y$）**：在单位圆盘上，观测到 $Y = 0.9$ 将其限制在 $|X| \le \sqrt{1 - 0.9^2} \approx 0.44$ 之内。

<!--en:fcc63a7c-->
- **均值不可预测（$\mathbb{E}[X \mid Y = y] = 0$）**：每条水平弦都关于 $0$ 对称，因此知道 $Y$ 虽收窄了 $X$ 的范围，却不改变其中心。

<!--en:3d6cf199-->
- **不相关（$\mathrm{Cov}(X, Y) = 0$）**：独立推出 $\mathbb{E}[X \mid Y] = \mathbb{E}[X]$，进而推出 $\mathrm{Cov}(X, Y) = 0$，但**两个箭头都不可逆**。

<!--en:4e7f515e-->
::: {.slide title="联合密度：单位面积上的概率"}

<!--en:4bdfe6fd-->
[多元密度]{.kicker}

<!--en:4e19c66b-->
- **飞镖联合密度**：在面积为 $\pi$ 的单位圆盘 $x^2 + y^2 \le 1$ 内为常数 $p_{X,Y}(x, y) = 1/\pi$，圆盘外为 $0$。

<!--en:6ad82b1b-->
- **为何平坦 $\ne$ 可因式分解**：尽管圆盘内 $1/\pi$ 是常数，圆形支撑集示性函数 $\mathbf{1}_{x^2 + y^2 \le 1}$ 无法分解为 $a(x)\,b(y)$。

<!--en:ce9d4ca6-->
::: {.slide title="边缘密度：将变量积分消去"}

<!--en:ba44c9fe-->
[连续密度的加法法则]{.kicker}

<!--en:b927876b-->
- 为恢复单独的 $X$ 密度，沿 $x$ 处竖带累加小正方形概率 $\epsilon^2 p_{X,Y}(x, \epsilon i)$ 并约去 $\epsilon$：
  $$p_X(x) = \int_{-\infty}^{\infty} p_{X,Y}(x, y)\,dy$$

<!--en:b2ccc0a9-->
- **飞镖边缘密度是半圆**：在水平位置 $x \in [-1, 1]$，竖带穿过圆盘的范围为 $y = -\sqrt{1-x^2}$ 到 $+\sqrt{1-x^2}$：
  $$p_X(x) = \int_{-\sqrt{1-x^2}}^{\sqrt{1-x^2}} \frac{1}{\pi}\,dy = \frac{2}{\pi}\sqrt{1 - x^2}$$

<!--en:e232389e-->
- 平坦的联合密度产生弯曲的边缘密度，因为穿过中心的弦比边缘附近的弦更长。

<!--en:dffbbf46-->
::: {.slide title="条件密度：切片与重新归一化"}

<!--en:fa630499-->
[以零概率事件为条件]{.kicker}

<!--en:98d4d46c-->
- 因 $P(Y = y) = 0$，离散公式 $P(X, Y)/P(Y)$ 会出现零除以零。以窄带 $Y \in [y, y+\epsilon]$ 为条件并令 $\epsilon \downarrow 0$，即得**条件密度**：
  $$p_{X \mid Y}(x \mid y) = \frac{p_{X,Y}(x, y)}{p_Y(y)} \quad \text{for } p_Y(y) > 0$$

<!--en:78b7673a-->
- **几何图像**：沿水平线 $Y = y$ 切开联合密度曲面 $p_{X,Y}$，再除以切片面积 $p_Y(y)$ 使截面曲线积分为 $1$。

<!--en:fe1228dc-->
- **飞镖条件密度**：给定 $Y = y$ 时，$X$ 在弦 $[-\sqrt{1-y^2}, \sqrt{1-y^2}]$ 上均匀分布，密度为 $\frac{1}{2\sqrt{1-y^2}}$。

<!--en:4856a900-->
::: {.slide title="链式法则、贝叶斯法则与独立性"}

<!--en:8597ed3e-->
[因式分解与独立变量之和]{.kicker}

<!--en:6610dcf4-->
- **独立性（$X \perp Y$）**：当且仅当 $p_{X,Y}(x, y) = p_X(x)\,p_Y(y)$（例如 $[0, 1]^2$ 上的 $4xy = (2x)(2y)$，不同于圆盘上的 $1/\pi$）。

<!--en:54e15681-->
- **和的卷积**：当 $X \perp Y$ 时，对 $(X, X+Y)$ 边缘化得到 $p_{X+Y}(s) = \int_{-\infty}^\infty p_X(x)\,p_Y(s - x)\,dx$。

<!--en:bbc37509-->
::: {.slide title="条件期望与塔性质"}

<!--en:1f4270a2-->
[带内求平均]{.kicker}

<!--en:e491b297-->
**条件期望** $\mathbb{E}[X \mid Y = y]$ 是切片 $Y = y$ 上条件密度的质心：

<!--en:1e05aa85-->
- **提出已知因子**：在窄带 $Y = y$ 内，任意函数 $h(Y)$ 都表现为常数：
  $$\mathbb{E}\bigl[h(Y)\,g(X, Y) \mid Y\bigr] = h(Y)\,\mathbb{E}\bigl[g(X, Y) \mid Y\bigr]$$

<!--en:458ec80f-->
- **全期望公式（塔性质）**：对各切片均值求平均可还原总体均值：
  $$\mathbb{E}\bigl[\mathbb{E}[X \mid Y]\bigr] = \int \left(\int x\,p_{X \mid Y}(x \mid y)\,dx\right) p_Y(y)\,dy = \iint x\,p_{X,Y}(x, y)\,dx\,dy = \mathbb{E}[X]$$

<!--en:e9c045fd-->
::: {.slide title="全方差公式（Eve 法则）"}

<!--en:453d5f49-->
[将方差拆分为带内与带间两部分]{.kicker}

<!--en:0b61eb6a-->
- **未解释部分（带内）**：$\mathbb{E}[\mathrm{Var}(X \mid Y)] = \mathbb{E}[X^2] - \mathbb{E}[(\mathbb{E}[X \mid Y])^2]$ 度量每条切片 $Y = y$ 内部残余的平均离散度。

<!--en:08cb816c-->
- **已解释部分（带间）**：$\mathrm{Var}(\mathbb{E}[X \mid Y]) = \mathbb{E}[(\mathbb{E}[X \mid Y])^2] - (\mathbb{E}[X])^2$ 度量各切片中心随 $Y$ 移动的幅度。

<!--en:1c3ad360-->
::: {.slide title="条件均值最小化平方误差"}

<!--en:4c5f8b1e-->
[回归的理论基石]{.kicker}

<!--en:97614d92-->
- **正交分解**：令 $m(Y) = \mathbb{E}[X \mid Y]$，写 $X - h(Y) = (X - m(Y)) + (m(Y) - h(Y))$，交叉项在每条切片 $Y = y$ 内均为零。

<!--en:93be25d7-->
- **唯一 MSE 极小值与 $R^2$ 上限**：令 $h(Y) = \mathbb{E}[X \mid Y]$ 消去第二项，至多可解释 $\mathrm{Var}(X)$ 中占比 $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$ 的变异。

<!--en:9c4674c5-->
::: {.slide title="Eve 法则实战：飞镖与高斯混合对比"}

<!--en:45d13783-->
[解析与经验方差分解]{.kicker}

<!--en:5516c273-->
- **圆盘上的飞镖（解释 $0\%$）**：高度 $y$ 处的弦均对称（$\mathbb{E}[X \mid Y=y] = 0$），均匀方差为 $(1 - y^2)/3$。由 $\mathbb{E}[Y^2] = \frac{1}{2}\mathbb{E}[R^2] = \frac{1}{4}$：
  $$\mathrm{Var}(X) = \frac{1 - 1/4}{3} + \mathrm{Var}(0) = \frac{1}{4} + 0$$

<!--en:c4671428-->
- **双分量混合（解释 $72\%$）**：标签 $Z \sim \mathrm{Bernoulli}(0.2)$ 选择 $\mathcal{N}(3, 1)$ 或 $\mathcal{N}(-1, 1)$。组内方差为 $1$，组间方差为 $0.2(0.8)(3 - (-1))^2 = 2.56$（总计 $3.56$）。

<!--en:3ea5825c-->
模拟 $10^6$ 次混合抽样证实 Eve 法则在经验样本本身上也*精确*成立：

<!--en:ca632152-->
::: {.slide title="协方差：度量线性协同变动"}

<!--en:e1f22bb2-->
[二元二阶矩]{.kicker}

<!--en:65852c40-->
- **协方差**对两个变量各自偏离均值的乘积求平均：
  $$\sigma_{XY} = \mathrm{Cov}(X, Y) = \mathbb{E}\bigl[(X - \mu_X)(Y - \mu_Y)\bigr] = \mathbb{E}[XY] - \mu_X\mu_Y$$

<!--en:fa987398-->
- **双线性性与平移不变性**：
  - $\mathrm{Cov}(X, X) = \mathrm{Var}(X)$
  - $\mathrm{Cov}(cX + d, Y) = c\,\mathrm{Cov}(X, Y)$
  - $\mathrm{Cov}(X + Z, Y) = \mathrm{Cov}(X, Y) + \mathrm{Cov}(Z, Y)$

<!--en:58f9b227-->
- **尺度敏感性**：把 $Y$ 从美元换算成美分会令 $\mathrm{Cov}(X, Y)$ 放大 $100$ 倍，而点云形状丝毫未变。

<!--en:834f2d65-->
::: {.slide title="和的方差与 1/√n 蒙特卡洛速率"}

<!--en:53d6e699-->
[为何求平均能降低噪声]{.kicker}

<!--en:75c2caf3-->
- **独立抽样（$\mathrm{Cov} = 0$）**：$\mathrm{Var}(\bar{X}_n) = \sigma^2/n \implies \sigma_{\bar{X}_n} = \sigma/\sqrt{n}$（误差减半需要 $4\times$ 样本量）。

<!--en:03b7789d-->
- **相关集成（$\mathrm{Corr} = \rho$）**：$\mathrm{Var}(\bar{Y}_n) = \sigma^2\bigl(\rho + \frac{1-\rho}{n}\bigr) \to \rho\sigma^2$，留下不可消除的相关性下限。

<!--en:ed0e8d0b-->
::: {.slide title="相关系数与余弦几何"}

<!--en:40a17cbd-->
[无量纲线性关联]{.kicker}

<!--en:b755e695-->
- 除以两个标准差即可剥离物理量纲，定义**相关系数**：
  $$\rho(X, Y) = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$$

<!--en:1baac071-->
- **$|\rho| \le 1$ 的证明（Cauchy–Schwarz）**：对任意 $t \in \mathbb{R}$，
  $$\mathrm{Var}(tX + Y) = \sigma_X^2 t^2 + 2\,\mathrm{Cov}(X, Y)t + \sigma_Y^2 \ge 0$$
  非负二次式的判别式 $\Delta \le 0$，给出 $\mathrm{Cov}(X,Y)^2 \le \sigma_X^2\sigma_Y^2$，且 $\rho = \pm 1 \iff Y = cX + d$。

<!--en:00325cd2-->
- **Hilbert 空间视角**：在内积 $\langle \tilde{X}, \tilde{Y} \rangle = \mathbb{E}[\tilde{X}\tilde{Y}]$ 下，相关系数正是 $\cos\angle(\tilde{X}, \tilde{Y})$。

<!--en:9b59911a-->
::: {.slide title="陷阱：不相关并不意味着独立"}

<!--en:2ee40c19-->
[三个经典反例]{.kicker}

<!--en:c41a5a9e-->
- **为何 $\mathrm{Cov}(X, Y) = 0$ 弱于 $X \perp Y$**：零协方差只排除*线性*斜率；对称的非线性耦合仍可保持 $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$。

<!--en:2b5376b4-->
- **三个反例**：圆盘（$x^2+y^2 \le 1$）、抛物线（$Y = X^2$），以及随机符号高斯变量（$Y = SX$，满足 $|Y| = |X|$）。

<!--en:e3bdfde7-->
- **表示学习启示**：线性 PCA 白化（$\boldsymbol{\Sigma} = \mathbf{I}$）只消除线性相关，除非特征服从*联合*高斯分布，否则无法使特征相互独立。

<!--en:3f7d28dc-->
::: {.slide title="协方差矩阵与方向方差"}

<!--en:54563a61-->
[随机向量的二阶矩]{.kicker}

<!--en:ce4fdf05-->
对均值向量为 $\boldsymbol{\mu} = \mathbb{E}[\mathbf{X}]$ 的随机向量 $\mathbf{X} = (X_1, \dots, X_n)^\top$，$n \times n$ **协方差矩阵**的对角线存放各分量方差，非对角线存放两两协方差：

<!--en:d68df033-->
- **对称性**：因 $\mathrm{Cov}(X_i, X_j) = \mathrm{Cov}(X_j, X_i)$，有 $\boldsymbol{\Sigma}^\top = \boldsymbol{\Sigma}$。

<!--en:4af6ccf7-->
- **半正定性（$\boldsymbol{\Sigma} \succeq \mathbf{0}$）**：将 $\mathbf{X}$ 投影到任意固定方向向量 $\mathbf{a} \in \mathbb{R}^n$ 得到标量随机变量 $\mathbf{a}^\top \mathbf{X}$，其方差恰好是二次型：
  $$\mathrm{Var}(\mathbf{a}^\top \mathbf{X}) = \mathbb{E}\bigl[\mathbf{a}^\top (\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top \mathbf{a}\bigr] = \mathbf{a}^\top \boldsymbol{\Sigma}\mathbf{a} \ge 0$$

<!--en:e1903941-->
- **谱解释**：$\boldsymbol{\Sigma}$ 的特征向量指向方差的主轴方向（PCA）；而对单位圆盘上的对称飞镖，$\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$。

<!--en:db475f56-->
::: {.slide title="一维变量替换：概率质量守恒"}

<!--en:f55ac4bd-->
[变换如何重塑密度]{.kicker}

<!--en:01f8d489-->
- 若 $X$ 具有密度 $p_X$ 且 $Y = g(X)$（$g$ 光滑严格单调），为何 $p_Y(y) \ne p_X(g^{-1}(y))$？

<!--en:048de1b2-->
- **守恒的是概率质量而非密度高度**：宽度为 $\Delta x$ 的区间承载概率 $p_X(x)\Delta x$，被拉伸至宽度 $\Delta y \approx |g'(x)|\Delta x$：
  $$p_Y(y)\,\Delta y \approx p_X(x)\,\Delta x \implies p_Y(y) = \frac{p_X(x)}{|g'(x)|}$$

<!--en:f12fc474-->
- **正式一维法则**：在像区间 $g(I)$ 上，
  $$p_Y(y) = p_X\bigl(g^{-1}(y)\bigr)\left|\frac{dg^{-1}}{dy}(y)\right|$$

<!--en:999ea26a-->
::: {.slide title="算例：对数正态密度与朴素代入对比"}

<!--en:98f6229e-->
[为何 Jacobian 因子 1/y 会移动峰值]{.kicker}

<!--en:42b21652-->
- 设 $X \sim \mathcal{N}(0, 1)$ 且 $Y = e^X > 0$。这里 $g^{-1}(y) = \log y$，$\left|\frac{dg^{-1}}{dy}\right| = \frac{1}{y}$，得到**对数正态**密度：
  $$p_Y(y) = \frac{1}{y\sqrt{2\pi}}\exp\!\left(-\frac{(\log y)^2}{2}\right), \quad y > 0$$

<!--en:1cc2b201-->
- **峰值偏移**：对 $\log p_Y(y) = -\log y - \frac{1}{2}(\log y)^2 + C$ 求导得众数 **$y = e^{-1} \approx 0.368$**。

<!--en:6c8d3b92-->
- **朴素 $p_X(\log y)$ 的失效**：漏掉 $1/y$ 会把峰值放在 $y = 1$，且围出总面积 $\int p_X(x)e^x\,dx = \mathbb{E}[e^X] = e^{1/2} \approx 1.65 \ne 1$。

<!--en:4921b61c-->
::: {.slide title="多元变量替换与归一化流"}

<!--en:bf9e1d7d-->
[深度生成模型中的 Jacobian 行列式]{.kicker}

<!--en:93b71244-->
- **局部体积拉伸**：可逆映射 $\mathbf{y} = g(\mathbf{x})$ 将体积放大 $|\det J_g(\mathbf{x})|$ 倍，因此堆叠 $L$ 层流会减去 $\sum_{\ell=1}^L \log|\det J_{g_\ell}|$。

<!--en:6aec98ee-->
- **三角仿射耦合（RealNVP）**：令 $y_1 = x_1$ 且 $y_2 = x_2 e^{s(x_1)} + t(x_1)$，使 $J_g$ 呈下三角阵，对数行列式 $s(x_1)$ 的计算代价为 $O(1)$。

<!--en:33f16e0f-->
::: {.slide title="坐标系选择：极坐标下的飞镖"}

<!--en:0ba0afbc-->
[借由 Jacobian 解开变量依赖]{.kicker}

<!--en:cbf6bb36-->
通过 $(x, y) = (r\cos\theta, r\sin\theta)$ 将飞镖的笛卡尔位置 $(x, y)$ 写成极坐标 $(r, \theta)$：

<!--en:7fa24fdb-->
- **应用多元变量替换法则**：从 $(x, y)$（此处 $p_{X,Y} = 1/\pi$）变换到 $(r, \theta) \in [0, 1] \times [0, 2\pi)$：
  $$p_{R,\Theta}(r, \theta) = p_{X,Y}(r\cos\theta, r\sin\theta)\,\bigl|\det J_g(r, \theta)\bigr| = \frac{1}{\pi}\cdot r = \underbrace{2r}_{p_R(r)} \cdot \underbrace{\frac{1}{2\pi}}_{p_\Theta(\theta)}$$

<!--en:41aa91ae-->
- **分解为独立坐标**：在笛卡尔坐标系下，$X$ 与 $Y$ 被圆形边界耦合；在极坐标系下，联合密度干净地分解为 $R \perp \Theta$，其中 $p_R(r) = 2r$ 且 $\Theta \sim \mathrm{Unif}[0, 2\pi)$。

<!--en:962322f8-->
::: {.slide title="概念检验：条件化、方差与 Jacobian"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:6486c975-->
用三道题检验你对联合分布与密度变换的掌握：

<!--en:7fa350b5-->
1. **可解释方差（$R^2$）上限**：利用 Eve 法则与最优预测器分解，当用 $Y$ 预测飞镖的 $X$ 时，任意模型 $h(Y)$ 所能达到的最大 $R^2 = 1 - \frac{\mathbb{E}[(X - h(Y))^2]}{\mathrm{Var}(X)}$ 是多少？

<!--en:0032e632-->
2. **$n$ 个可交换变量的最小相关性**：若 $Y_1, \dots, Y_n$ 各自的方差均为 $\sigma^2$ 且两两相关系数均为 $\rho$，利用 $\mathrm{Var}(\sum_{i=1}^n Y_i) \ge 0$ 求 $\rho$ 可能取到的最小负值。

<!--en:9256bd60-->
3. **无界变换密度**：若 $U \sim \mathrm{Unif}(0, 1)$，求 $Y = U^2$ 在 $(0, 1)$ 上的密度 $p_Y(y)$。为何它在 $y = 0$ 附近发散却依然积分为 $1$？

<!--en:557b98b6-->
**解答**：

<!--en:e7bfca7d-->
1. $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$。对飞镖而言，$\mathbb{E}[X \mid Y] = 0$ 为常数，因此 $\mathrm{Var}(\mathbb{E}[X \mid Y]) = 0$，对*任意*预测器 $h(Y)$ 上限均为 **$R^2 = 0$**。

<!--en:9713c9b2-->
2. $\mathrm{Var}(\sum_{i=1}^n Y_i) = n\sigma^2(1 + (n-1)\rho) \ge 0 \implies \boldsymbol{\rho \ge -\frac{1}{n-1}}$（在 $\sum_{i=1}^n Y_i = 0$ 时取等，例如 $n=2$ 时 $Y_2 = -Y_1$ 得 $\rho = -1$）。

<!--en:4bc2abf6-->
3. $g^{-1}(y) = \sqrt{y}$ 的导数为 $\frac{1}{2\sqrt{y}}$，因此 $(0, 1)$ 上有 **$p_Y(y) = \frac{1}{2\sqrt{y}}$**。平方运算在 $0$ 附近强烈压缩区间，将概率密度推向 $\infty$（$y \downarrow 0$），但积分仍满足 $\int_0^1 \frac{1}{2\sqrt{y}}\,dy = [\sqrt{y}]_0^1 = 1$。

<!--en:c9d5841f-->
::: {.slide title="小结：联合分布与变换"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:ec071c21-->
| 运算 / 定理 | 数学公式 | 飞镖 / 典型算例 | 深度学习中的作用 |

<!--en:bf9dc3dc-->
| **边缘化** | $p_X(x) = \int_{-\infty}^\infty p_{X,Y}(x, y)\,dy$ | 平坦圆盘 $1/\pi \to$ 半圆 $\frac{2}{\pi}\sqrt{1-x^2}$ | 积分消去隐变量 |

<!--en:b21f57ff-->
| **条件化与独立性** | $p_{X\mid Y}(x\mid y) = \frac{p_{X,Y}(x,y)}{p_Y(y)}$；$X \perp Y \iff p_{X,Y} = p_X p_Y$ | 弦 $\|x\| \le \sqrt{1-y^2}$ 上均匀分布（不独立） | 判别模型与自回归模型 |

<!--en:fd457a2f-->
| **最优 MSE 预测器** | $\mathbb{E}[(X-h(Y))^2] = \mathbb{E}[\mathrm{Var}(X\mid Y)] + \mathbb{E}[(\mathbb{E}[X\mid Y]-h(Y))^2]$ | 最优预测器 $h^\star(Y) = \mathbb{E}[X \mid Y]$ | 以 $L_2$ 损失训练的神经网络 |

<!--en:cca8909e-->
::: {.slide title="小结：联合分布与变换（续）"}

<!--en:c5a222f8-2-->
[核心要点]{.kicker}

<!--en:ec071c21-2-->
| 运算 / 定理 | 数学公式 | 飞镖 / 典型算例 | 深度学习中的作用 |

<!--en:43b91bb6-->
| **全方差公式** | $\mathrm{Var}(X) = \mathbb{E}[\mathrm{Var}(X \mid Y)] + \mathrm{Var}(\mathbb{E}[X \mid Y])$ | 混合分布：$1.00\text{ (within)} + 2.56\text{ (between)} = 3.56$ | 方差分析、$R^2$ 上限与噪声分解 |

<!--en:67f30abd-->
| **协方差与和的方差** | $\mathrm{Cov}(X,Y) = \mathbb{E}[XY]-\mu_X\mu_Y$；$\mathrm{Var}(\bar{X}_n) = \sigma^2/n$ | 圆盘上虽相互依赖但 $\mathrm{Cov}(X,Y)=0$ | 蒙特卡洛 $\sigma/\sqrt{n}$ 与集成多样性 |

<!--en:d9aba8ea-->
| **协方差矩阵 $\boldsymbol{\Sigma}$** | $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{X}-\boldsymbol{\mu})(\mathbf{X}-\boldsymbol{\mu})^\top]$；$\mathrm{Var}(\mathbf{a}^\top\mathbf{X}) = \mathbf{a}^\top\boldsymbol{\Sigma}\mathbf{a} \ge 0$ | 圆盘 $\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$ | PCA、特征白化与 Mahalanobis 度量 |

<!--en:2997e9d5-->
| **Jacobian 密度法则** | $\log p_{\mathbf{Y}}(\mathbf{y}) = \log p_{\mathbf{X}}(\mathbf{x}) - \log\|\det J_g(\mathbf{x})\|$ | 对数正态峰值 $e^{-1}$；极坐标 $p_{R,\Theta} = 2r \cdot \frac{1}{2\pi}$ | 归一化流与重参数化密度 |
