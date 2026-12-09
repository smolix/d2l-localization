<!--en:81957c7e-->
# 积分学

<!--en:73387004-->
前面几章使用了连续随机变量，但并未追问它们的概率是如何计算的。我们用密度描述正态分布（:numref:`subsec_normal_distribution_and_squared_loss`），将期望损失写成该密度上的平均，并把两者都当作已知前提。本节我们将探讨如何把连续分布在区间上的量累加起来。

<!--en:5dd8cefa-->
标准正态分布——那条熟悉的钟形曲线——清楚地说明了为什么连续求和需要格外小心。标准正态随机变量 $Z$ 具有密度 $p(z)=e^{-z^2/2}/\sqrt{2\pi}$。在 $z=0$ 处曲线达到高度 $p(0)\approx 0.40$，但落在零点上的概率却是 $P(Z=0)=0$，对其他任意单个点亦然。另一方面，区间确实承载着概率：$P(-1\le Z\le 1)\approx 0.68$。从几何上看，这个数是 $p$ 在 $-1$ 与 $1$ 之间的曲线下面积，而 $1/\sqrt{2\pi}$ 则是使曲线下总面积等于 $1$ 的常数。$\sqrt{2\pi}$ 从何而来？我们又该如何算出 $0.68$？

<!--en:e7ee3c58-->
这些问题的意义远不止于钟形曲线。连续变量上的每一个概率与每一个期望损失都是这种面积。通过随机采样训练模型——正如变分自编码器与策略梯度方法所做的那样——还需要将此类面积关于模型参数求导。

<!--en:c8aae28d-->
我们的策略很简单：把面积切成薄片，把各片面积相加，再让薄片宽度趋于零。这一极限就是积分。微积分基本定理随后用求导的逆运算取代了这种无穷累加，从而一行之内就能解决大多数积分。但它解决不了钟形曲线，其归一化常数 $\sqrt{2\pi}$ 需要绕道二维空间才能求出。三个核心结论撑起全节：基本定理 :eqref:`eq_mdl-ftc`、多元变量替换公式（:eqref:`eq_mdl-change_var_nd`）以及高斯积分 :eqref:`eq_mdl-gaussian-integral`。如果你已熟悉大学一年级微积分，可以略读至 :numref:`subsec_mdl-improper-integrals`。对含参积分求导建立在所有这些工具之上，将在 :numref:`sec_mdl-expectation-gradients` 单独成节讨论。本节略去测度论与 Lebesgue 积分，有兴趣的读者请参阅 :numref:`sec_mdl-calculus-further-reading`。

<!--en:2211b404-->
## 定积分

<!--en:af6782fc-->
### 黎曼和

<!--en:967307db-->
概率密度给出单位长度上的概率，因此在宽度为 $\epsilon$ 的短区间上，概率近似等于密度乘以宽度。对于更长的区间，我们把它切成薄片，在每一片上用高度乘以宽度，再将结果相加。这一思想并非密度所独有：同样的做法适用于任何函数。

<!--en:0ade4caf-->
让我们从一个可以手算的例子开始。取 $[0,1]$ 上的 $f(x)=x^2$，将区间划分为 $N$ 个等宽薄片，每片宽度为 $\epsilon=1/N$。在第 $i$ 片 $[i/N,(i+1)/N]$ 上，我们用一个以 $f$ 在左端点处的取值 $(i/N)^2$ 为高的矩形来近似面积。把全部 $N$ 个矩形相加得到

<!--en:93004c0d-->
其中中间一步用到了经典恒等式 $\sum_{i=0}^{N-1}i^2=(N-1)N(2N-1)/6$。随着 $N$ 增大，矩形和收敛到 $\tfrac13$，与极限的差距约为 $\tfrac1{2N}$，是薄片宽度 $\epsilon$ 的一阶误差。

<!--en:2e9ddb04-->
辅助函数 `left_sum` 为任意函数 $f$ 实现了这种**左端点法则**（left-endpoint rule）：将 $[a,b]$ 划分为宽为 $\epsilon$ 的薄片，并在每片左端点求值 $f$，如 :numref:`fig_mdl-riemann` 所示。本节所有网格求和都将使用 `left_sum`，先在 $x^2$ 上快速核对一下。

<!--en:e08dedd3-->
数值和在打印出的每一位数字上都与闭式公式吻合。

<!--en:a9584cc3-->
**定义**。上述构造并不要求等宽薄片或左端点。更一般地，一个*划分*（partition）$P:a=x_0<x_1<\cdots<x_N=b$ 将 $[a,b]$ 切分为子区间，*标记点*（tag）$\xi_i\in[x_{i-1},x_i]$ 在每片中任选一个采样点，*网格细度*（mesh）$\|P\|=\max_i(x_i-x_{i-1})$ 度量最宽薄片的宽度。如果存在唯一的数 $I$，使得无论标记点如何选取，只要网格细度趋于零，每一个带标记的和都趋近于该数，则称有界函数 $f$ 在 $[a,b]$ 上**黎曼可积**（Riemann integrable）：

<!--en:8e16c1b6-->
简而言之，定积分就是薄片趋于任意薄时薄片和的共同极限。我们上面的手算证明了 $\int_0^1x^2\,dx=\tfrac13$。$[a,b]$ 上的每个连续函数都是黎曼可积的，具有有限个跳跃间断点的有界函数也是如此 :cite:`Rudin.1976`。某些病态有界函数（例如有理数的示性函数）不存在黎曼积分；Lebesgue 积分（:numref:`sec_mdl-calculus-further-reading`）将积分推广到了这些函数，并在黎曼积分存在时与之完全一致。

<!--en:4ff489cd-->
两条基本性质直接由定义得出，并将支撑下面的证明。第一，积分是**单调的**：若在 $[a,b]$ 上处处有 $f\le g$，则 $f$ 的每个带标记和都不超过 $g$ 对应的带标记和，取极限保持不等号，即 $\int_a^b f\,dx\le\int_a^b g\,dx$。第二，积分**关于子区间可加**：对任意 $a\le b\le c$，有 $\int_a^c f\,dx=\int_a^b f\,dx+\int_b^c f\,dx$，因为任何包含点 $b$ 的划分都会干净地拆分为 $[a,b]$ 的划分与 $[b,c]$ 的划分。

<!--en:2bba8b76-->
**贯穿全节的例子**。在抵达高斯积分之前，我们将带着一个具体例子贯穿全节：

<!--en:776f4223-->
一旦建立了求值法则 :eqref:`eq_mdl-ftc-eval`，我们就会看到它的值何以等于 $\tfrac12\log5$。:numref:`fig_mdl-riemann` 展示了三种薄片宽度下该曲线下方的左端点矩形。

<!--en:d4d913a1-->
![$[0,2]$ 上 $f(x)=x/(1+x^2)$ 下方的左端点矩形，薄片宽度分别为 $\epsilon=0.5$、$0.2$ 和 $0.05$。每片取 $f$ 在其左端点的高度，当 $\epsilon\to0$ 时矩形和趋近于面积 $\tfrac12\log 5$。](../img/mdl-cal-riemann.svg)

<!--en:33d74fb0-->
左端点和收敛到 $\tfrac12\log5$ 有多快？对于 $[0,1]$ 上的 $x^2$，误差是 $\tfrac1{2N}=\tfrac\epsilon2$。如果一阶收敛具有普遍性，将薄片宽度缩至十分之一应使误差也缩至十分之一。让我们将误差与 $0.2\,\epsilon$ 并排打印出来检验。

<!--en:2246bccb-->
$\epsilon$ 每缩至十分之一，误差也随之缩至十分之一，且每个和都低于真实值。常数 $0.2$ 恰好是 $f(2)-f(0)=0.4$ 的一半。这绝非巧合，一旦基本定理就位，我们就会推导出它背后的公式。

<!--en:20ce65d1-->
### 有向面积

<!--en:42f8d280-->
位于横轴下方的矩形具有负高度 $f(\xi_i)<0$，以负号进入黎曼和。因此积分度量的是*有向*（signed）面积：$f<0$ 的区域贡献负值，例如 $\int_0^1(-1)\,dx=-1$。按约定，从右向左积分也会使结果变号，即 $\int_b^a f\,dx=-\int_a^b f\,dx$。这一约定保证了无论 $a$、$b$、$c$ 的大小顺序如何，可加性都成立。:numref:`fig_mdl-signed-area` 在同一条曲线上展示了这两项约定。

<!--en:dd655c43-->
![有向面积。横轴上方的区域计为正，下方的区域计为负，因此 $\int_a^b f$ 将各阴影区域带符号累加；颠倒上下限相当于从右向左遍历同一区域并使总和变号。](../img/mdl-cal-signed-area.svg)

<!--en:3e4441c9-->
## 微积分基本定理

<!--en:8b88b7d2-->
### 定理陈述与证明

<!--en:2b543337-->
对 $x^2$ 累加薄片能算出 $\tfrac13$，仅仅是因为 $\sum i^2$ 碰巧有闭式和。对于贯穿全节的例子，左端点和是 $\sum_i\epsilon\cdot i\epsilon/(1+i^2\epsilon^2)$，没有任何代数恒等式能化简它。我们需要一种完全不必累加薄片的求积方法。

<!--en:cb3d5695-->
突破来自把积分上限当作变量。固定基点 $a$，定义**累积面积函数**（area-so-far function）：

<!--en:e90860c0-->
它记录从 $a$ 到 $x$ 累积的有向面积。这单个函数编码了 $f$ 的每一个定积分：由可加性，任意区间 $[x_1,x_2]$ 上的面积不过是两个累积面积之差，

<!--en:0cad1a8f-->
如 :numref:`fig_mdl-area-subtract` 所示。因此求出 $F$ 就解决了整个问题。

<!--en:fff7de60-->
![$f$ 从 $x_1$ 到 $x_2$ 的曲线下面积等于从图像左边缘基点 $a$ 起算的两个累积面积之差：$\int_{x_1}^{x_2} f\,dx=\int_a^{x_2} f\,dx-\int_a^{x_1} f\,dx$。](../img/mdl-cal-sub-area.svg)

<!--en:28ae0544-->
当我们将 $x$ 微微向右移动时，$F$ 如何变化？:numref:`fig_mdl-ftc-sliver` 展示了截至 $x$ 的累积面积，以及移至 $x+\epsilon$ 所新增的宽为 $\epsilon$ 的细条。该细条几乎是一个高为 $f(x)$ 的矩形，因此 $F(x+\epsilon)-F(x)\approx\epsilon f(x)$。两边除以 $\epsilon$ 暗示着 $F'(x)=f(x)$。

<!--en:235afbdb-->
![$f(y)=y/(1+y^2)$ 从 $a=0$ 到 $x=1.2$ 的累积面积 $F(x)$（浅色），以及移至 $x+\epsilon$ 新增的细条（深色）。该细条接近高为 $f(x)$ 的虚线矩形，因此 $F(x+\epsilon)-F(x)\approx\epsilon f(x)$。](../img/mdl-cal-ftc-sliver.svg)

<!--en:e11e10e8-->
**定理**（微积分基本定理）。*设 $f$ 在 $[a,b]$ 上黎曼可积，令 $F(x)=\int_a^x f(y)\,dy$，且设 $f$ 在点 $x\in(a,b)$ 处连续。则 $F$ 在 $x$ 处可微，且*

<!--en:168c283b-->
*用语言来说，面积累积的速率等于曲线当前的高度。*

<!--en:e2549c0c-->
**证明**。将 $x$ 增加 $\epsilon>0$，观察新增面积。由 :eqref:`eq_mdl-area-fn` 与可加性，变化量是单个细条：

<!--en:bd2f9058-->
令 $m_\epsilon = \inf_{[x,x+\epsilon]} f$ 与 $M_\epsilon = \sup_{[x,x+\epsilon]} f$ 为 $f$ 在该细条上最紧的常数上下界；由于可积函数有界，两者均有限。因为在整个 $[x,x+\epsilon]$ 上有 $m_\epsilon\le f\le M_\epsilon$，积分的单调性将细条面积夹在两个宽为 $\epsilon$ 的矩形之间：

<!--en:54357a0c-->
现在两边同除以 $\epsilon$。由于 $f$ 在 $x$ 处连续，对任意 $\delta>0$，整个区间 $[x,x+\epsilon]$ 最终都会落入满足 $|f(y)-f(x)|<\delta$ 的区域内。因此当 $\epsilon \to 0$ 时，$m_\epsilon$ 与 $M_\epsilon$ 均收敛于 $f(x)$，夹逼定理迫使 $\lim_{\epsilon\to 0}\frac{F(x+\epsilon)-F(x)}{\epsilon}=f(x)$。当 $\epsilon<0$ 时，细条位于 $x$ 左侧，同样的不等式成立且两次变号在差商中相互抵消。该极限正是 $F'(x)$。$\blacksquare$

<!--en:c0757783-->
注意证明只用到了单调性与可加性这两条直接来自定义的性质。该定理将求面积的问题转化为求**原函数**（antiderivative）——即满足 $G'=f$ 的函数 $G$——的问题，而我们往往可以直接从 :numref:`sec_mdl-derivative_table` 的导数表中反查得到。任意原函数都通过**求值法则**（evaluation rule）给出定积分：*若 $f$ 在 $[a,b]$ 上连续且在整个 $[a,b]$ 上满足 $G'=f$，则*

<!--en:b85506ac-->
为什么任意原函数都行，而不只是 $F$？因为 $F$ 与 $G$ 在 $(a,b)$ 上共享同一导数 $f$，所以它们的差 $G-F$ 导数为零，由中值定理（:numref:`sec_mdl-mvt`）必为常数。这一加性常数在 $G(b)-G(a)=F(b)-F(a)=\int_a^b f\,dx$ 中恰好抵消。

<!--en:8d02e0d5-->
“在整个 $[a,b]$ 上”这一要求不可或缺。由于 $(-1/x)'=x^{-2}$，盲目套用求值法则会得到 $\int_{-1}^1x^{-2}\,dx=[-1/x]_{-1}^1=-2$——对严格为正的被积函数算出了负值。法则在此处并不适用，因为 $G'=f$ 在 $x=0$ 处失效，两个函数在该点均无定义；事实上该积分发散（:numref:`subsec_mdl-improper-integrals`）。

<!--en:7a88cc9f-->
倒过来读，每条求导公式都是一条积分公式：$(y^3)'=3y^2$ 不必切分任何薄片就给出 $\int_0^1y^2\,dy=\tfrac13$，$(e^t)'=e^t$ 给出 $\int_0^xe^t\,dt=e^x-1$。对于贯穿全节的例子，试取 $G(x)=\tfrac12\log(1+x^2)$。由链式法则，$G'(x)=\tfrac12\cdot\frac{2x}{1+x^2}=\frac{x}{1+x^2}$，于是

<!--en:dda8efd9-->
这证实了我们的黎曼和所趋近的极限。

<!--en:300688aa-->
**左端点法则的误差**。求值法则也解释了左端点和误差中常数 $0.2$ 的由来。在始于 $x_i$ 的薄片上，一阶展开给出 $f(x)\approx f(x_i)+f'(x_i)(x-x_i)$。在 $[x_i,x_i+\epsilon]$ 上积分表明，薄片的真实面积比矩形 $\epsilon f(x_i)$ 多出约 $\tfrac{\epsilon^2}2f'(x_i)$。把所有薄片上的这些三角形余量相加，得到 $\tfrac\epsilon2$ 乘以 $f'$ 的左端点和，它近似于 $\tfrac\epsilon2\int_a^bf'\,dx=\tfrac\epsilon2(f(b)-f(a))$。精确到 $\epsilon$ 的一阶，有

<!--en:31ed91a8-->
对于 $[0,1]$ 上的 $x^2$，这给出 $-\tfrac\epsilon2=-\tfrac1{2N}$，与我们手算得到的主误差项吻合。对于贯穿全节的例子，$f(0)=0$ 与 $f(2)=0.4$ 给出 $-0.2\,\epsilon$。这一估计属于数值分析而非纯粹微积分，但它解释了本节另外三个实验中的残留误差，并充当 :numref:`subsec_mdl-monte-carlo` 中评判随机采样的基线。

<!--en:d1600935-->
事实上，基本定理告诉我们的不止是 $\int_0^2f=G(2)-G(0)$：累积面积函数 $F(x)$ 必须在每个 $x$ 处都等于 $G(x)-G(0)$。让我们通过在 $[0,2]$ 上将 $F$ 计算为累积左端点和，并在每个网格点将其与 $G(x)-G(0)$ 对比来验证这一点。两者不会在机器精度上重合，因为 $[0,x]$ 上的左端点和带有偏差 $\tfrac\epsilon2\bigl(f(0)-f(x)\bigr)$。该偏差在 $f$ 达到峰值的 $x=1$（此处 $f(1)=\tfrac12$）处最大，因此整个区间上的最大偏差应为 $\tfrac\epsilon4$。

<!--en:771398f4-->
在每一种薄片宽度下，最大偏差都恰好是 $\tfrac\epsilon4$，与预测完全一致。累积和在整个区间上追踪着原函数，而不只是在右端点 $x=2$ 处。

<!--en:8e74dd3a-->
### 反常积分

<!--en:6eadbc44-->
正态分布、指数分布以及许多其他概率密度定义在无界区域上，而 :eqref:`eq_mdl-riemann` 只定义了有限区间 $[a,b]$ 上的积分。我们沿用构造定积分的方式——取极限——来推广定义。$[a,\infty)$ 上的**反常积分**（improper integral）定义为

<!--en:5dc23f38-->
即累积至 $b$ 的面积在 $b$ 趋于无穷时的极限。若该极限存在且有限，称积分*收敛*；否则称其*发散*。要在整条实线上积分，我们在任意方便的点将 $\int_{-\infty}^\infty f\,dx$ 拆成两个单侧反常积分，且*两者*必须各自独立收敛。仅有对称极限是不够的：对每个 $b$ 都有 $\int_{-b}^b x\,dx=0$，但 $\int_0^\infty x\,dx=\infty$，因此 $\int_{-\infty}^\infty x\,dx$ 不存在。

<!--en:9cf0fe3f-->
幂律 $x^{-s}$（指数 $s>0$）是判断尾部衰减是否足够快以围成有限面积的标准基准。在 $[1,b]$ 上应用求值法则并令 $b\to\infty$，得到

<!--en:32554d86-->
（在 $s=1$ 处该式呈 $0/0$ 型；定积分为 $\log b$，它是公式在 $s\to 1$ 时的极限，并在 $b\to\infty$ 时发散。）于是 $\int_1^\infty x^{-2}\,dx=1$，而 $\int_1^\infty x^{-1}\,dx=\infty$：有限面积与无限面积的分界线恰好落在 $s=1$。

<!--en:e894816c-->
幂律是典型的**重尾**（heavy-tailed）分布（:numref:`sec_mdl-random_variables` 还会探讨重尾如何影响平均值）。对于尾部满足 $p(x)\propto x^{-s}$ 的密度，仅当 $s>1$ 时归一化常数有限；将同一判别法应用于 $x\cdot x^{-s}=x^{1-s}$ 可知，仅当 $s>2$ 时均值有限。

<!--en:f39f6695-->
同样的极限手段也能处理在端点处发散的被积函数：$\int_0^1 f\,dx=\lim_{a\to0^+}\int_a^1 f\,dx$。对于幂律 $x^{-s}$，条件恰好反转：

<!--en:702f2a49-->
而当 $s\ge1$ 时积分发散。例如在 $s=\tfrac12$ 处，$x^{-1/2}$ 在 $0$ 处冲向无穷，但它下方的面积仅为 $2$。在无穷远处，幂律必须比 $1/x$ 衰减得更快才能围成有限面积；在零附近，它必须比 $1/x$ 增长得更慢。

<!--en:b26a8fb9-->
当我们数值近似一个反常积分时，会引入两种截然不同的误差：我们在有限的 $b$ 处截断了定义域，并且对有限宽度 $\epsilon$ 的薄片求和。对于 $\int_0^\infty e^{-x}\,dx = 1$，我们可以将两者分离开来。下面我们将精确的部分积分 $\int_0^b e^{-x}\,dx = 1-e^{-b}$（由原函数 $-e^{-x}$ 得到）与 $\epsilon = 10^{-3}$ 的左端点和并排打印。

<!--en:c1435161-->
精确部分积分迅速收敛至 $1$：在 $b$ 处截断带来的*截断误差*为 $e^{-b}$，到 $b=20$ 时已低于小数点后第六位。然而左端点和却停在 $1.0005$ 附近而非 $1$。这一残留是*离散误差*，即我们的左端点法则偏差 $\tfrac{\epsilon}{2}\bigl(f(0)-f(b)\bigr)\to\tfrac{\epsilon}{2}=0.0005$。在领头阶上，两种误差简单相加：增大 $b$ 消除截断误差，缩小 $\epsilon$ 消除离散误差。

<!--en:4c957a4a-->
### 分部积分

<!--en:6b0f29d6-->
每一条求导法则通过求值法则反读，都会给出一条对应的积分法则。乘积法则由此变为分部积分。

<!--en:27a6f6bf-->
对于 $[a,b]$ 上的连续可微函数 $u$ 与 $v$，有

<!--en:ad961390-->
其中 $[\,h(x)\,]_a^b$ 是 $h(b)-h(a)$ 的简写。证明只需一行：由乘积法则，$uv$ 是 $u'v + uv'$ 的原函数，因此 :eqref:`eq_mdl-ftc-eval` 给出 $\int_a^b (u'v + uv')\,dx = [\,u(x)v(x)\,]_a^b$，两边减去 $\int_a^b u'v\,dx$ 即得 :eqref:`eq_mdl-parts`。

<!--en:7e7f1d5d-->
该公式的作用是以一个边界项为代价，将导数从一个因子转移到另一个因子上。只要新的被积函数 $u'v$ 比 $uv'$ 更简单，它就能派上用场。取 $u(x)=x$ 与 $v'(x)=e^{-x}$（于是 $u'=1$、$v=-e^{-x}$），在 $[0,b]$ 上应用 :eqref:`eq_mdl-parts` 并令 $b\to\infty$，得

<!--en:818d9f3f-->
由于 $x e^{-x}\to 0$ 在两端均成立，边界项消失，只留下我们刚刚算过的反常积分。该积分正是指数分布的均值（:numref:`sec_mdl-distributions`）。

<!--en:7d820ae9-->
由于期望是乘积的积分，概率论与机器学习中一个反复出现的技巧是将导数从难以处理的因子转移到易于处理的因子上。钟形曲线最干净地展示了这一技巧。考虑未归一化的钟形权重 $w(z)=e^{-z^2/2}$，它满足 $w'(z)=-z\,w(z)$。设 $g$ 连续可微且当 $z\to\pm\infty$ 时 $g(z)w(z)\to0$，并假设下面两个积分收敛。在 $[-a,b]$ 上分部积分，再分别令 $a\to\infty$ 与 $b\to\infty$，得到

<!--en:49d13c7a-->
在钟形权重下，乘以 $z$ 与对 $g$ 求导具有相同效果。两条假设对任意多项式 $g$ 均成立。取 $g(z)=z$ 得 $\int z^2 w\,dz=\int w\,dz$：无论归一化常数 $\int w\,dz$ 最终是多少（我们将在 :eqref:`eq_mdl-normal-normalizer` 证明它等于 $\sqrt{2\pi}$），$z^2$ 在钟形权重下的均值恒为 $1$。取 $g(z)=z^3$ 得 $\int z^4 w\,dz=3\int z^2 w\,dz=3\int w\,dz$，因此 $z^4$ 的均值为 $3$。一旦将 $w$ 归一化为标准正态密度 $p=w/\sqrt{2\pi}$，这便成为标准正态分布的 Stein 恒等式 $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$。将导数从未知因子转移到已知因子也是分数匹配（score matching）背后的关键步骤（:numref:`sec_mdl-score-matching-diffusion-flow`，:cite:`Hyvarinen.2005`）。在 $\mathbb{R}^d$ 中，相应法则移动的是散度而非一维导数；:numref:`sec_mdl-dyn-vector-calculus` 将在首次需要它们之处引入散度、拉普拉斯算子以及这一多元恒等式。

<!--en:de0b02a1-->
### 换元法

<!--en:abb50eeb-->
通过求值法则反读链式法则即得换元法。假设 $u$ 在 $[a,b]$ 上连续可微，$f$ 在包含 $u([a,b])$ 的区间上连续且有原函数 $G$。由链式法则，$(G\circ u)'(x)=f(u(x))\,u'(x)$，因此

<!--en:b05fe747-->
从右向左读，这就是**变量替换公式**（change-of-variables formula）：

<!--en:ae4e6292-->
换言之，关于 $y$ 的积分可以改写为关于 $x$ 的积分，只要把被积函数乘以局部拉伸因子 $du/dx$。注意 $u$ 甚至不必单调。

<!--en:3389df6d-->
单个薄片足以让拉伸因子一目了然。将 $[a,b]$ 划分为宽为 $\epsilon$ 的薄片。映射 $u$ 将 $x$ 处的薄片映至 $y=u(x)$ 处宽约 $\epsilon\,u'(x)$ 的薄片，该处曲线高度为 $f(y)=f(u(x))$。因此其面积为 $f(u(x))\,u'(x)\,\epsilon$，这正是 $x$ 积分所累加的量（:numref:`fig_mdl-rect-transform`）。

<!--en:6d9d886b-->
![换元 $y=u(x)$ 下的细条。左为 $x$ 侧（公式右端）：位于 $x$ 处宽为 $\epsilon$、高为 $f(u(x))$ 的细条。右为 $y$ 侧：其像的宽度为 $\epsilon\,u'(x)$、高度相同。匹配两处面积需要因子 $du/dx$。](../img/mdl-cal-rect-trans.svg)

<!--en:f8f236fc-->
在实践中，换元法的关键是在被积函数中认出 $f(u(x))\,u'(x)$ 的模式。在 $\int_0^1 x\,e^{-x^2}\,dx$ 中，令 $u(x)=x^2$，则 $u'(x)=2x$：被积函数即为 $\tfrac12 e^{-u(x)}u'(x)$，于是

<!--en:a7c9b2bc-->
这里因子 $x$ 恰好提供了换元所需的 $u'(x)$。拿掉这个 $x$，剩下的 $\int e^{-x^2}\,dx$ 没有初等原函数，而它正是钟形曲线归一化常数 $1/\sqrt{2\pi}$ 背后的积分。为了在 :eqref:`eq_mdl-gaussian-integral` 中求出它，我们将进入二维空间并切换到极坐标来补上缺失的因子。

<!--en:ba1369f1-->
## 重积分

<!--en:8734f6e5-->
从这里开始，我们将不加证明地引用两条标准定理，两者均出自 :cite:`Folland.1999`：Fubini 定理与多元变量替换公式。

<!--en:09f7dd6b-->
### 二重积分与 Fubini 定理

<!--en:ee8a7b57-->
由于通向 $\int e^{-x^2}\,dx$ 的道路要经过二维空间，我们先将积分从区间推广到平面区域。考虑正方形 $[-2,2]^2$ 上的二维钟形曲面 $f(x,y)=e^{-x^2-y^2}$，它在底平面上方围成一个体积。我们采用与近似面积相同的方法来近似该体积：用 $\epsilon\times\epsilon$ 的小正方形铺满底面，在每个小正方形上竖起高度为 $f$ 的柱体，再把所有柱体的体积相加（:numref:`fig_mdl-bell-surface`）。对于矩形 $R=[a,b]\times[c,d]$ 上的函数 $f$，当 $\epsilon\to0$ 时这些柱体和的极限称为**二重积分**（double integral）$\iint_R f(x,y)\,dx\,dy$，即曲面下方的有向体积。

<!--en:499ce3ba-->
![正方形 $[-2,2]^2$ 上的钟形曲面 $z=e^{-x^2-y^2}$。用 $\epsilon\times\epsilon$（$\epsilon=0.5$）小正方形铺满底面并在每个格上立起高为 $f$ 的长方体，即可近似曲面下的体积；固定 $x$ 处高亮的一列长方体对应 Fubini 定理中的一次内层求和。](../img/mdl-cal-bell-surface.svg)

<!--en:6d0f838b-->
我们如何用一维工具来计算这样的体积？任何有限和都可以按任意顺序累加。沿 $x$ 方向用 $i$、沿 $y$ 方向用 $j$ 索引网格正方形，我们可以逐列累加长方体（:numref:`fig_mdl-sum-order`）：

<!--en:3a56b328-->
内层和是 $\int_c^d f(a+\epsilon i,y)\,dy$——即曲面在 $x=a+\epsilon i$ 处的截面积（:numref:`fig_mdl-bell-surface` 中高亮的一列）——的左端点近似，而外层和沿 $x$ 方向对该截面积积分。

<!--en:e74d833f-->
![对角点为 $(a,c)$、沿 $x$ 以 $i$ 索引且沿 $y$ 以 $j$ 索引的 $\epsilon\times\epsilon$ 网格求和。(1) 在固定 $i$ 下沿 $j$ 对每列求和。(2) 从左向右汇总各列总和。重排有限和的顺序不改变结果；这一离散事实正是累次积分的基础。](../img/mdl-cal-sum-order.svg)

<!--en:30e9bdcd-->
重排有限网格和是初等事实，但要确保等式在 $\epsilon\to0$ 的极限下依然成立，就需要一条定理与一个条件。**Fubini 定理**指出，若 $f$ 在 $R$ 上**绝对可积**（absolutely integrable），即 $\iint_R|f(x,y)|\,dx\,dy<\infty$，则二重积分等于任意一种次序的累次积分：

<!--en:efd8535c-->
从几何上看，体积可以沿任意方向逐片计算。当 $f\ge0$ 时，同一等式无需任何可积性检验即成立，且允许三边同时等于 $+\infty$（*Tonelli 定理*）。因此概率密度、平方损失及其他非负被积函数无需验证；但对于有正有负的被积函数，必须先验证 $\iint|f|<\infty$。每当我们对联合密度边缘化消去一个变量，或者交换期望与另一个积分的次序时，背后发挥作用的都是 Fubini 定理。

<!--en:aaaf16c2-->
最常见的特例是乘积被积函数 $f(x,y)=g(x)h(y)$。由于 $g(x)$ 关于 $y$ 是常数，它可以直接提到内层积分之外，即 $\int_c^d g(x)h(y)\,dy=g(x)\int_c^d h(y)\,dy$，留下

<!--en:94765d32-->
乘积被积函数可以逐因子分别积分。关键在于二维钟面恰好能如此分解：$e^{-x^2-y^2}=e^{-x^2}e^{-y^2}$，下面我们对高斯积分的计算正建立在这一观察之上。

<!--en:662d6769-->
绝对可积性假设绝非走过场。考虑 $[0,1]^2$ 上的 $f(x,y)=(x^2-y^2)/(x^2+y^2)^2$。简单求导可知 $\partial_y\bigl(y/(x^2+y^2)\bigr)=f(x,y)$，于是求值法则给出当 $x>0$ 时 $\int_0^1 f(x,y)\,dy=\frac1{1+x^2}$，再对 $x$ 积分得 $\int_0^1\frac{dx}{1+x^2}=\arctan 1=\frac\pi4$。然而 $f(x,y)=-f(y,x)$，按相反次序积分却得到 $-\frac\pi4$。两种次序结果矛盾，正是因为 $\iint|f|=\infty$：在原点附近，$|f|$ 按距离平方的倒数增长，其总体积发散。

<!--en:2242680f-->
当区域 $D$ 不是矩形时，$\int_D f(\mathbf x)\,d\mathbf x$ 通过*零延拓*（zero-extension）定义：在 $D$ 外令 $f$ 取 $0$，并在任意包含 $D$ 的矩形上积分。

<!--en:58d9221d-->
### 多元变量替换

<!--en:5ead0ade-->
一维拉伸因子 $du/dx$ 自然地推广到高维，线性映射已经指明了它必然呈现的形式。线性映射将每个面积或体积按其行列式的绝对值缩放（:numref:`sec_mdl-linear-maps`），而行列式的符号只记录定向。例如，映射 $\boldsymbol\phi(u,v)=(au,bv)$（$a,b>0$）的行列式为 $ab$，它将面积为 $\pi$ 的单位圆盘拉伸为椭圆 $x^2/a^2+y^2/b^2\le1$，后者面积因此为 $\pi ab$。

<!--en:5cd0035a-->
在局部，光滑非线性映射看起来像线性映射，其雅可比矩阵充当线性近似；体积缩放因子只是随位置变化。设 $\Omega\subseteq\mathbb{R}^n$ 为开集，且 $\boldsymbol{\phi}:\Omega\to\mathbb{R}^n$ 是到其像上的 **$C^1$-微分同胚**（diffeomorphism）：$\boldsymbol{\phi}$ 连续可微、单射，且其雅可比矩阵 $\mathbf J_{\boldsymbol\phi}$（见 :numref:`sec_mdl-matrix-calculus` 中的偏导数矩阵）在 $\Omega$ 上处处满足 $\det\mathbf J_{\boldsymbol\phi}(\mathbf{x})\neq 0$。单射性防止映射把空间折叠到自身之上，非零行列式防止它把区域压扁到更低维度。在这些条件下，对任意绝对可积的 $f$，有

<!--en:584659ed-->
位于 $\mathbf x$ 处、体积为 $d\mathbf x$ 的无穷小立方体映射为 $\mathbf y=\boldsymbol\phi(\mathbf x)$ 处体积为 $|\det\mathbf J_{\boldsymbol\phi}(\mathbf x)|\,d\mathbf x$ 的无穷小平行多面体，雅可比行列式正是针对这种局部形变对被积函数所做的校正。:numref:`fig_mdl-cov-jacobian` 将一维与二维图景并排展示。

<!--en:6c4f198b-->
![左：一维换元将长度为 $\epsilon$ 的线段缩放 $u'(x)$ 倍。右：在二维中，线性映射 $\boldsymbol\phi$ 将单位正方形映为平行四边形，其面积正是体积因子 $|\det\mathbf J_{\boldsymbol\phi}|$。](../img/mdl-cal-cov-jacobian.svg)

<!--en:df3cacee-->
为什么 :eqref:`eq_mdl-change_var_nd` 带的是绝对值 $|\det\mathbf J_{\boldsymbol\phi}|$ 而非 $\det\mathbf J_{\boldsymbol\phi}$？因为左端是在无定向集合上积分，而非在有序端点之间积分。在一维中，积分限的顺序携带了符号：若 $u$ 递减，:eqref:`eq_mdl-change_var` 中的积分限倒行而 $u'<0$，两个负号相互抵消，我们等价地可以在像区间上带着 $|u'|$ 积分。$\mathbb R^n$ 中的区域没有自然的顺序，因此只有这种无符号形式可以推广。

<!--en:040fad8b-->
当 $f$ 是概率密度时，:eqref:`eq_mdl-change_var_nd` 告诉我们密度在光滑可逆映射下如何变换，这正是归一化流计算其输出密度的方式（:numref:`sec_mdl-joint-distributions`）。

<!--en:b84cc57e-->
### 高斯积分

<!--en:5186e4a4-->
钟形曲线的归一化常数 $1/\sqrt{2\pi}$ 源自一维积分 $\int_{-\infty}^\infty e^{-x^2}\,dx$。这里微积分基本定理给不出闭式解：由于 $e^{-x^2}$ 连续，原函数确实存在，但它是一个本质上全新的函数，无法用初等函数写出。令人惊喜的是，绕道二维空间后，整条实线上的积分仍能以闭式求出。这一论证仅需三步，是本节最优雅的计算。（归一化后的原函数称为**误差函数**（error function）$\operatorname{erf}(x)=\frac2{\sqrt\pi}\int_0^x e^{-t^2}\,dt$，由我们即将证明的结果可知当 $x\to\infty$ 时它趋于 $1$；标准库以 `math.erf` 提供该函数。）

<!--en:33d9b2c8-->
**一、平方与分解**。在正方形 $[-b,b]^2$ 上，乘积法则 :eqref:`eq_mdl-fubini-product` 给出 $\iint_{[-b,b]^2}e^{-x^2-y^2}\,dx\,dy=\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2$。两边同时令 $b\to\infty$，得

<!--en:bc724c0e-->
一维积分的平方恰好就是二维钟面下的体积，而该曲面绕原点旋转对称。

<!--en:fcdfe0e2-->
**二、极坐标**。旋转对称性自然引出极坐标 $\boldsymbol{\phi}(r,\theta)=(r\cos\theta, r\sin\theta)$，它在开集 $\Omega=(0,\infty)\times(0,2\pi)$ 上是单射。其雅可比行列式为

<!--en:e5f62053-->
从几何上看，径向边为 $dr$、弧长为 $r\,d\theta$ 的极坐标微元面积近似为 $r\,dr\,d\theta$（:numref:`fig_mdl-polar-cell`），反映出离原点越远的网格越宽。关键在于，这个因子 $r$ 恰好补上了换元例 $\int_0^1 x\,e^{-x^2}\,dx$ 中原本缺失的因子 $x$。

<!--en:6f513685-->
![带有阴影微元的极坐标网格：径向边为 $dr$、弧边为 $r\,d\theta$，面积近似为 $r\,dr\,d\theta$。切换到极坐标会将被积函数乘以 $|\det\mathbf J_{\boldsymbol\phi}|=r$。](../img/mdl-cal-polar-cell.svg)

<!--en:22ad8e1d-->
**三、积分**。应用 :eqref:`eq_mdl-change_var_nd`，并利用 $r e^{-r^2}$ 的原函数 $-\tfrac12 e^{-r^2}$，我们得到

<!--en:5952535a-->
对 :eqref:`eq_mdl-gauss-square` 取正平方根即得

<!--en:d9296166-->
因此 $e^{-x^2}$ 下方的总面积为 $\sqrt\pi\approx 1.7725$。

<!--en:678379d4-->
三个技术细节使上述论证完全严谨。第一，由于被积函数非负，在不断扩大的正方形上积分与在不断扩大的圆盘上积分收敛于同一极限：每个圆盘都包含在某个正方形内，每个正方形也都包含在某个圆盘内，因此增长区域的形状无关紧要。第二，极坐标映射略去了非负射线 $\theta=0$，其面积为零，对积分没有任何贡献。第三，我们在有界矩形 $(0,b)\times(0,2\pi)$ 上应用变量替换（被积函数在此有界且连续），然后再令 $b\to\infty$。

<!--en:f5bd54cd-->
标准正态分布的归一化常数现在只需一步换元即可得出。在 :eqref:`eq_mdl-change_var` 中令 $z=\sqrt2\,x$，得

<!--en:5177a623-->
将钟形曲线 $e^{-z^2/2}$ 除以 $\sqrt{2\pi}\approx 2.5066$ 把总面积缩放为 $1$，这正是标准正态密度中常数的由来。

<!--en:f6e8e65f-->
让我们用数值方法检验第一步：不断扩大的正方形 $[-b,b]^2$ 真的能穷竭整个平面并收敛到 $\pi$ 吗？下面的代码在 $\epsilon=0.01$ 下计算 $[-b,b]^2$ 上的二维网格和，并与精确正方形体积 $\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2=\pi\operatorname{erf}(b)^2$ 及极限值 $\pi$ 并排展示。

<!--en:a54b9382-->
网格和紧密追踪 $\pi\operatorname{erf}(b)^2$ 并爬升至 $\pi$；到 $b=3$ 时，留在正方形外部的体积仅约 $10^{-4}$。在 $\epsilon=0.01$ 下就达到四位乃至更高小数精度有一个简洁的解释：对于对称区间上的偶函数，左端点法则的一阶偏差 $\tfrac\epsilon2\bigl(f(-b)-f(b)\bigr)$ 恒为零。

<!--en:62dbbb81-->
现在我们也可以计算标准正态概率 $P(-1\le Z\le1)\approx0.68$ 了。代入 $z=\sqrt2\,t$ 将 $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ 下的面积转化为误差函数：

<!--en:90ddfaba-->
开篇关于钟形曲线的两个问题至此全部得到解答，而 $p(0)\approx 0.40$ 却有 $P(Z=0)=0$ 的表面悖论也烟消云散：密度度量的是单位长度上的概率，而单个点只是长度为零的区间。

<!--en:2db71535-->
开篇提出的问题还剩最后一个悬而未决。通过随机采样训练模型需要知道此类面积在密度参数变动时如何变化，为此我们需要对积分求导。

<!--en:30ac03ff-->
## 小结

<!--en:c5d3a035-->
定积分是薄片和的极限，度量曲线下的有向面积。微积分基本定理以求原函数取代了这一极限：由于累积面积函数满足 $F'=f$，任意原函数 $G$ 都给出 $\int_a^b f\,dx=G(b)-G(a)$。分部积分与换元法分别是乘积法则与链式法则的反读。在多维情形中，Fubini 定理将体积积分化为累次一维积分，而变量替换的拉伸因子变为局部体积形变 $|\det\mathbf J_{\boldsymbol\phi}|$；结合极坐标，由此得出 $\int_{-\infty}^\infty e^{-x^2}\,dx=\sqrt\pi$ 与标准正态归一化常数 $\sqrt{2\pi}$。

<!--en:2294243a-->
## 练习

<!--en:70d37b4c-->
1. **作为累积面积的激活函数**。设 $H$ 为单位阶跃函数，当 $t>0$ 时 $H(t)=1$，当 $t\le 0$ 时 $H(t)=0$。设 $\phi(t)=e^{-t^2/2}/\sqrt{2\pi}$ 为标准高斯密度，$\Phi(x)=\int_{-\infty}^x \phi(t)\,dt$ 为其分布函数。
    1. 证明 $\int_{-\infty}^{x} H(t)\,dt=\mathrm{ReLU}(x)$。基本定理 :eqref:`eq_mdl-ftc` 的哪条假设在 $x=0$ 处失效？该积分在该处的单侧导数分别是多少？
    1. 写出 $\Phi(x)=\Phi(0)+\int_0^x \phi(t)\,dt$ 以推出 $\Phi'=\phi$。再作换元 $t=\sqrt2\,s$ 证明 $\Phi(x)=\tfrac12\bigl(1+\operatorname{erf}(x/\sqrt2)\bigr)$。
    1. :numref:`sec_mlp` 中的 GELU 激活函数为 $x\Phi(x)$。推导其导数，找出导数取最大值与最小值的点，并用 `math.erf` 在这些点处求值。GELU 的斜率落在哪个区间内？该区间与 ReLU 的斜率 $0$ 和 $1$ 相比如何？
   :exlabel:`ex_mdl-integral-calculus-activation-areas`

<!--en:06b2d838-->
1. **重尾分布**。尾部指数为 $\alpha>0$ 的*帕累托密度*（Pareto density）在 $x\ge 1$ 时为 $p(x)=\alpha x^{-\alpha-1}$，其余为 $p(x)=0$。*柯西密度*（Cauchy density）在 $\mathbb R$ 上为 $p(x)=\tfrac{1}{\pi(1+x^2)}$。
    1. 证明帕累托密度对所有 $\alpha>0$ 均已归一化。对哪些 $\alpha$，$\mathbb{E}[X]$ 与 $\mathbb{E}[X^2]$ 有限？在有限时计算 $\mathbb{E}[X]$。
    1. 利用 $\tfrac{1}{1+x^2}$ 的原函数 $\arctan x$ 证明柯西密度已归一化。
    1. 证明对柯西密度及任意 $b>0$ 均有 $\int_{-b}^{b} x\,p(x)\,dx=0$。为什么按照 :eqref:`eq_mdl-improper` 之后给出的 $\int_{-\infty}^{\infty}$ 定义，柯西密度依然没有均值？$\int_0^b x\,p(x)\,dx$ 随 $b$ 增长得有多快？
   :exlabel:`ex_mdl-integral-calculus-heavy-tails`

<!--en:2abfc861-->
1. **分部积分求 Gamma 函数**。*Gamma 函数*定义为 $\Gamma(t)=\int_0^\infty u^{t-1}e^{-u}\,du$。当 $t<1$ 时被积函数在 $u=0$ 处无界，$0$ 附近的积分如 :numref:`subsec_mdl-improper-integrals` 那样由极限 $\int_0^1=\lim_{a\to 0^+}\int_a^1$ 定义。
    1. 对哪些 $t$，该积分在 $u=0$ 处收敛？将该条件与 :numref:`subsec_mdl-improper-integrals` 中 $\int_0^1x^{-s}\,dx$ 的判别法对比。
    1. 对一般 $t>0$ 应用分部积分 :eqref:`eq_mdl-parts` 证明 $\Gamma(t+1)=t\,\Gamma(t)$，并推出对任意整数 $n\ge 0$ 有 $\Gamma(n+1)=n!$。论证在何处用到了 $t>0$？利用该结果计算 $u\ge 0$ 上指数密度 $e^{-u}$ 的方差（其均值已在 :numref:`subsec_mdl-integration-by-parts` 算出）。
    1. 作换元 $u=x^2$ 并利用高斯积分 :eqref:`eq_mdl-gaussian-integral` 计算 $\Gamma(\tfrac12)$。
    1. 连续 $d$ 次应用乘积法则 :eqref:`eq_mdl-fubini-product` 得到 $\int_{\mathbb R^d}e^{-\|\mathbf x\|^2}\,d\mathbf x=\pi^{d/2}$。写成极坐标形式，同一积分为 $S_{d-1}\int_0^\infty r^{d-1}e^{-r^2}\,dr$，其中 $S_{d-1}$ 是 $\mathbb R^d$ 中单位球面的表面积。证明径向积分为 $\tfrac12\Gamma(d/2)$，并推出 $S_{d-1}=2\pi^{d/2}/\Gamma(d/2)$。将 $S_{d-1}r^{d-1}$ 在 $r\in[0,1]$ 上积分，证明单位球体积为 $V_d=\pi^{d/2}/\Gamma(d/2+1)$。计算 $d\in\{1,2,3,5,10,20\}$ 时的 $V_d$，并解释为何 $V_d\to0$。在立方体 $[-1,1]^{10}$ 上每轴取三个点的中点网格共有 $3^{10}$ 个点；其中有多大比例落在单位球内部？这对高维网格说明了什么？
   :exlabel:`ex_mdl-integral-calculus-gamma-function`

<!--en:f960e2d3-->
1. **交换积分次序**。Fubini 定理 :eqref:`eq_mdl-fubini` 结合非矩形区域的零延拓，使我们可以自由选择积分次序。
    1. $\int_0^1\bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ 的内层积分没有初等原函数。画出三角形积分区域，交换积分次序，并求其闭式解。
    1. 设 $X\ge 0$ 具有密度 $p$。在 $\mathbb{E}[X]=\int_0^\infty x\,p(x)\,dx$ 中代入 $x=\int_0^x dt$ 并交换两个积分，证明 $\mathbb{E}[X]=\int_0^\infty P(X>t)\,dt$。为什么即便在 $\mathbb{E}[X]=\infty$ 时交换次序依然合法？在 $x\ge 0$ 上的密度 $\lambda e^{-\lambda x}$ 上验证该公式。
   :exlabel:`ex_mdl-integral-calculus-order-of-integration`

<!--en:b46b3b27-->
1. **高斯归一化常数与矩**。正文归一化了标准正态分布，并用钟形权重的 Stein 恒等式（:eqref:`eq_mdl-stein-1d`）计算了其各阶矩。设 $p(x)=\tfrac{1}{\sqrt{2\pi\sigma^2}}\exp\bigl(-\tfrac{(x-\mu)^2}{2\sigma^2}\bigr)$（$\sigma>0$）。
    1. 作换元 $x=\mu+\sigma z$ 并利用 :eqref:`eq_mdl-normal-normalizer` 证明 $p$ 已归一化。密度 $\tfrac{1}{\sqrt\pi}e^{-x^2}$ 对应的 $\mu$ 与 $\sigma^2$ 是多少？
    1. 设 $X$ 具有密度 $p$，$g$ 连续可微且当 $x\to\pm\infty$ 时 $g(x)\,p(x)\to 0$。利用 $p'(x)=-\tfrac{x-\mu}{\sigma^2}\,p(x)$ 与分部积分证明

       $$\mathbb{E}\bigl[(X-\mu)\,g(X)\bigr]=\sigma^2\,\mathbb{E}\bigl[g'(X)\bigr].$$

       推出 $\mathbb{E}[(X-\mu)^2]=\sigma^2$ 与 $\mathbb{E}[(X-\mu)^4]=3\sigma^4$。
    1. 设 $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ 为 $d\times d$ 协方差矩阵，其中 $\mathbf L$ 可逆。在 :eqref:`eq_mdl-change_var_nd` 中作变量替换 $\mathbf x=\mathbf L\mathbf z$ 并利用乘积法则 :eqref:`eq_mdl-fubini-product` 证明

       $$\int_{\mathbb R^d}\exp\bigl(-\tfrac12\mathbf x^\top\boldsymbol\Sigma^{-1}\mathbf x\bigr)\,d\mathbf x=(2\pi)^{d/2}\,(\det\boldsymbol\Sigma)^{1/2}.$$
   :exlabel:`ex_mdl-integral-calculus-gaussian-normalizers`

<!--en:f9848e28-->
[讨论](https://d2l.discourse.group/t/414)

<!--en:ef7207b9-->
[讨论](https://d2l.discourse.group/t/1092)

<!--en:575bcd2a-->
[讨论](https://d2l.discourse.group/t/1093)

<!--en:575bcd2a-2-->
[讨论](https://d2l.discourse.group/t/1093)

<!--en:27621000-->
积分学<br>**黎曼和 · 微积分基本定理 · 反常积分 · 分部积分与换元法 · Fubini 定理 · 雅可比行列式 · 高斯积分**

<!--en:edca331b-->
::: {.slide title="为什么连续概率需要积分"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:48151c5e-->
- **标准正态悖论**：对 $Z \sim \mathcal{N}(0, 1)$，密度高度在 $p(0) \approx 0.40$ 处达到峰值，但单点概率 $P(Z = 0) = 0$；只有区间才承载正面积（$P(-1 \le Z \le 1) = \int_{-1}^1 p(z)\,dz \approx 0.683$）。

<!--en:75e695cd-->
- **两个基础问题**：如何通过原函数计算定积分，以及为何 $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi}$？

<!--en:36944eab-->
::: {.slide title="黎曼和：把面积切成薄矩形"}

<!--en:7bf231b4-->
[定积分]{.kicker}

<!--en:8ff882e6-->
- **$[0, 1]$ 上 $f(x) = x^2$ 的左端点矩形**：将 $[0, 1]$ 划分为 $N$ 片宽为 $\epsilon = 1/N$ 的薄片，得到精确闭式和：
  $$\sum_{i=0}^{N-1} \frac{1}{N}\left(\frac{i}{N}\right)^2 = \frac{1}{3} - \frac{1}{2N} + \frac{1}{6N^2}$$
  其以一阶误差 $\approx \tfrac{1}{2N} = \tfrac{\epsilon}{2}$ 收敛至 $\tfrac{1}{3}$。

<!--en:caa36b8e-->
- **一般黎曼积分**：若当最大片宽 $\|P\| \to 0$ 时，每个带标记的划分和 $\sum_{i=1}^N f(\xi_i)(x_i - x_{i-1})$ 都收敛到同一极限 $\int_a^b f(x)\,dx$，则称有界函数 $f$ 在 $[a, b]$ 上**黎曼可积**。

<!--en:dfb5bd3a-->
::: {.slide title="左端点和的一阶离散误差"}

<!--en:2659a6a2-->
[收敛速率]{.kicker}

<!--en:fcb33cec-->
在贯穿全节的积分 $\int_0^2 \frac{x}{1 + x^2}\,dx = \tfrac{1}{2}\log 5 \approx 0.804719$ 上，将薄片宽度 $\epsilon$ 缩至十分之一，左端点和误差也随之缩至十分之一：

<!--en:f234c9c0-->
**为何误差等于 $\tfrac{\epsilon}{2}(f(a) - f(b)) = -0.2\epsilon$**：将每个左端点矩形上方的高出三角形 $\tfrac{\epsilon^2}{2}f'(x_i)$ 求和，得到 $\tfrac{\epsilon}{2}\int_a^b f'(x)\,dx = \tfrac{\epsilon}{2}(f(b) - f(a))$。

<!--en:3780589b-->
::: {.slide title="积分的有向面积与单调性"}

<!--en:0f14c9c2-->
[积分性质]{.kicker}

<!--en:ee3352e6-->
- **横轴上下的有向面积**：位于横轴下方的区域（$f(\xi_i) < 0$）以负高度进入黎曼和，从总面积中扣除。

<!--en:e11b39e4-->
- **定向积分限**：从右向左积分使薄片宽度变号，因此 $\int_b^a f(x)\,dx = -\int_a^b f(x)\,dx$。

<!--en:ec2341a2-->
- **单调性**：若在 $[a, b]$ 上处处有 $f(x) \le g(x)$，则 $f$ 的每个带标记和均受 $g$ 的对应和所界，因此 $\int_a^b f(x)\,dx \le \int_a^b g(x)\,dx$。

<!--en:c52ad75a-->
::: {.slide title="区间可加性与累积面积函数"}

<!--en:a70c85ab-->
[累积面积]{.kicker}

<!--en:af432810-->
- **子区间可加性**：任何包含 $b \in [a, c]$ 的划分都可拆分为 $[a, b]$ 与 $[b, c]$ 的划分，给出 $\int_a^c f\,dx = \int_a^b f\,dx + \int_b^c f\,dx$。

<!--en:d359362d-->
- **累积面积函数 $F(x)$**：固定基点 $a$ 并将上限 $x$ 视为变量：
  $$F(x) = \int_a^x f(y)\,dy$$

<!--en:64049371-->
- **每个积分都是 $F$ 的差**：由可加性，$[x_1, x_2]$ 上的面积就是 $\int_{x_1}^{x_2} f(x)\,dx = F(x_2) - F(x_1)$。

<!--en:43974c66-->
::: {.slide title="微积分基本定理（FTC）"}

<!--en:9cf82324-->
[面积累积速率]{.kicker}

<!--en:c5b466c7-->
- **定理**（FTC 第 1 部分）：设 $f$ 在 $[a, b]$ 上黎曼可积，定义 $F(x) = \int_a^x f(y)\,dy$。在 $f$ 连续的任意内点 $x \in (a, b)$ 处，$F$ 可微且
  $$\frac{dF}{dx}(x) = f(x)$$

<!--en:cce2750c-->
- **经由单调性与可加性的夹逼证明**：将 $x \mapsto x+\epsilon$（$\epsilon > 0$）增加一条细条 $F(x+\epsilon) - F(x) = \int_x^{x+\epsilon} f(y)\,dy$。令 $m_\epsilon = \inf_{[x, x+\epsilon]} f$ 与 $M_\epsilon = \sup_{[x, x+\epsilon]} f$，单调性将细条夹在两个矩形之间：
  $$m_\epsilon \le \frac{F(x+\epsilon) - F(x)}{\epsilon} \le M_\epsilon$$
  由 $f$ 在 $x$ 处的连续性，当 $\epsilon \to 0$ 时 $m_\epsilon, M_\epsilon \to f(x)$。

<!--en:26aad0cf-->
::: {.slide title="求值法则与原函数陷阱"}

<!--en:08418c91-->
[计算积分]{.kicker}

<!--en:a4e99498-->
- **求值法则**（FTC 第 2 部分）：若 $f$ 在 $[a, b]$ 上连续且对**所有** $x \in [a, b]$ 有 $G'(x) = f(x)$，则 $\int_a^b f(x)\,dx = G(b) - G(a)$。

<!--en:da638df0-->
- **贯穿例**：$\int_0^2 \frac{x}{1+x^2}\,dx = [\tfrac{1}{2}\log(1+x^2)]_0^2 = \tfrac{1}{2}\log 5$。

<!--en:8afaec73-->
- **奇异原函数陷阱**：写作 $\int_{-1}^1 x^{-2}\,dx = [-1/x]_{-1}^1 = -2$ 是错误的，因为 $-1/x$ 在 $x = 0 \in [-1, 1]$ 处发散。

<!--en:fbd21dda-->
::: {.slide title="在 [0, 2] 上验证累积面积函数"}

<!--en:2997b726-->
[数值检验]{.kicker}

<!--en:8f470d3b-->
在整个网格 $[0, 2]$ 上将累积左端点和 $F(x) = \int_0^x \frac{y}{1+y^2}\,dy$ 与 $G(x) - G(0) = \tfrac{1}{2}\log(1+x^2)$ 对比，证实最大偏差位于 $x = 1$（$f(1) = \tfrac{1}{2}$ 达到峰值处）且等于 $\tfrac{\epsilon}{2}f(1) = \tfrac{\epsilon}{4}$：

<!--en:df5925d0-->
::: {.slide title="反常积分与重尾幂律"}

<!--en:7306033f-->
[无界区域与端点发散]{.kicker}

<!--en:5b390940-->
- **幂律收敛阈值**：
  - 无界尾部 $\int_1^\infty x^{-s}\,dx = \frac{1}{s-1}$ 收敛当且仅当 $s > 1$。
  - 端点发散 $\int_0^1 x^{-s}\,dx = \frac{1}{1-s}$ 收敛当且仅当 $s < 1$。

<!--en:103ddd8a-->
- **重尾分布的矩存在性（$p(x) \propto x^{-s}$）**：$s > 1$ 时可归一化，$s > 2$ 时均值有限，$s > 3$ 时方差有限。

<!--en:b3cacb68-->
::: {.slide title="截断误差与离散误差"}

<!--en:524a4b8f-->
[数值求积陷阱]{.kicker}

<!--en:554f5dda-->
在有限网格 $[0, b]$ 上以薄片宽度 $\epsilon = 10^{-3}$ 近似反常积分 $\int_0^\infty e^{-x}\,dx = 1$ 会引入两种独立误差——定义域**截断误差** $e^{-b}$ 与薄片**离散误差** $\tfrac{\epsilon}{2} = 0.0005$：

<!--en:ef5683e2-->
将截断上限 $b$ 从 $1$ 提高到 $20$ 可把截断误差 $e^{-b}$ 压至 $10^{-8}$ 以下，但左端点和却停滞在 $1.000500$：令 $b \to \infty$ 永远不会减小离散偏差 $\tfrac{\epsilon}{2}(f(0) - 0) = 0.0005$。

<!--en:47fefa9b-->
::: {.slide title="分部积分与 Stein 恒等式"}

<!--en:56883621-->
[反读乘积法则]{.kicker}

<!--en:34809084-->
- **分部积分**：$\int_a^b u(x)v'(x)\,dx = [u(x)v(x)]_a^b - \int_a^b u'(x)v(x)\,dx$。

<!--en:35b43f13-->
- **$w(z) = e^{-z^2/2}$（$w' = -zw$）的 Stein 恒等式**：对 $g'(z)w(z)$ 分部积分得到 $Z \sim \mathcal{N}(0, 1)$ 满足 $\mathbb{E}[Z\,g(Z)] = \mathbb{E}[g'(Z)]$，无需原函数即可得出 $\mathbb{E}[Z^2] = 1$ 与 $\mathbb{E}[Z^4] = 3$。

<!--en:404c679e-->
::: {.slide title="一维变量替换（换元法）"}

<!--en:4d85c067-->
[反读链式法则]{.kicker}

<!--en:93faff63-->
- **倒读链式法则**：若 $G' = f$，则 $(G \circ u)'(x) = f(u(x))\,u'(x)$，求值法则由此给出**一维变量替换公式**：
  $$\int_{u(a)}^{u(b)} f(y)\,dy = \int_a^b f(u(x))\,\frac{du}{dx}\,dx$$

<!--en:e4d8fa37-->
- **几何拉伸因子 $du/dx$**：位于 $x$ 处宽为 $\epsilon$ 的薄片映射为 $y = u(x)$ 处宽约 $\Delta y \approx u'(x)\epsilon$、高为 $f(u(x))$ 的像薄片。

<!--en:d3a0c459-->
- **示例**：在 $\int_0^1 x e^{-x^2}\,dx$ 中，令 $y = u(x) = x^2$（$dy = 2x\,dx$）恰好提供导数因子 $u'(x)$，得到 $\tfrac{1}{2}\int_0^1 e^{-y}\,dy = \tfrac{1 - e^{-1}}{2} \approx 0.316$。

<!--en:727073f3-->
::: {.slide title="二重积分与曲面下的体积"}

<!--en:63c272e7-->
[重积分]{.kicker}

<!--en:8a433bfe-->
- **从区间到矩形 $R = [a, b] \times [c, d]$**：用面积为 $\epsilon^2$ 的 $\epsilon \times \epsilon$ 小正方形铺满底面，在每个网格上竖起高为 $f(x_i, y_j)$ 的柱体并令 $\epsilon \to 0$：
  $$\iint_R f(x, y)\,dx\,dy = \lim_{\epsilon \to 0} \sum_{i, j} \epsilon^2 f(x_i, y_j)$$

<!--en:0f081fb1-->
- **有向体积**：正如一维情形，$f(x, y) > 0$ 的区域贡献正体积，$f(x, y) < 0$ 的区域贡献负体积。

<!--en:b1b7e542-->
- **二维高斯钟面**：$[-2, 2]^2$ 上的曲面 $z = e^{-x^2 - y^2}$ 旋转对称，且可分解为 $e^{-x^2}e^{-y^2}$。

<!--en:08014634-->
::: {.slide title="Fubini 定理与乘积积分分解"}

<!--en:a29e0d06-->
[累次积分]{.kicker}

<!--en:e2809f9b-->
- **Fubini 定理**：若 $f$ 在 $R$ 上**绝对可积**（$\iint_R |f| < \infty$），或处处 $f \ge 0$（**Tonelli 定理**），则可按任意次序切片计算二重积分：
  $$\iint_R f(x,y)\,dx\,dy = \int_a^b\!\left(\int_c^d f(x,y)\,dy\right)dx$$

<!--en:c53c604c-->
- **乘积被积函数完全分离**：当 $f(x, y) = g(x)h(y)$ 时，内层因子可直接提出，得 $\iint_R g(x)h(y)\,dx\,dy = \bigl(\int_a^b g\,dx\bigr)\bigl(\int_c^d h\,dy\bigr)$。

<!--en:b9a1eaee-->
- **为何 $\iint |f| < \infty$ 至关重要**：对 $[0,1]^2$ 上的 $f(x,y) = \frac{x^2-y^2}{(x^2+y^2)^2}$，有 $\iint |f| = \infty$，两种积分次序结果相反（$+\frac{\pi}{4}$ 与 $-\frac{\pi}{4}$）。

<!--en:26d649a0-->
::: {.slide title="多元变量替换与雅可比行列式"}

<!--en:665ad500-->
[R^n 中的体积形变]{.kicker}

<!--en:a3a7cdc0-->
- **从一维拉伸 $|u'(x)|$ 到 $n$ 维体积因子 $|\det \mathbf{J}_{\boldsymbol{\phi}}|$**：设 $\boldsymbol{\phi} : \Omega \to \mathbb{R}^n$ 是 $C^1$-微分同胚（连续可微、单射，且在开集 $\Omega$ 上处处 $\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x}) \ne 0$）。

<!--en:d4ebffcd-->
- **变量替换定理**：对任意绝对可积函数 $f$，有
  $$\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_{\Omega} f(\boldsymbol{\phi}(\mathbf{x}))\,\bigl|\det \mathbf{J}_{\boldsymbol{\phi}}\bigr|\,d\mathbf{x}$$

<!--en:b8bcabae-->
- **几何含义**：在局部，$\boldsymbol{\phi}$ 表现得像其雅可比矩阵 $\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})$，将体积为 $d\mathbf{x}$ 的无穷小立方体映射为体积为 $|\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|\,d\mathbf{x}$ 的平行多面体。

<!--en:47376c4d-->
::: {.slide title="归一化流中的密度变换"}

<!--en:4eaa37a6-->
[深度生成模型]{.kicker}

<!--en:7015dbbc-->
- **概率质量守恒（$\mathbf{Y} = \boldsymbol{\phi}(\mathbf{X})$）**：$P(\mathbf{Y} \in \boldsymbol{\phi}(\Omega)) = P(\mathbf{X} \in \Omega)$ 迫使 $p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x}))\,|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})| = p_{\mathbf{X}}(\mathbf{x})$。

<!--en:9f20ada0-->
- **精确对数似然公式**：$\log p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x})) = \log p_{\mathbf{X}}(\mathbf{x}) - \log|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|$。

<!--en:9c46888b-->
- **架构影响**：三角/耦合流层可在 $O(n)$ 而非 $O(n^3)$ 时间内计算 $\log|\det\mathbf{J}_{\boldsymbol{\phi}}|$。

<!--en:513e765a-->
::: {.slide title="用极坐标计算高斯积分"}

<!--en:dfb5f10c-->
[√(2π) 归一化常数]{.kicker}

<!--en:b29c4bfb-->
由于 $e^{-x^2}$ 没有初等原函数，可将 $I = \int_{-\infty}^\infty e^{-x^2}\,dx$ 平方化为二重积分并切换到极坐标 $\boldsymbol{\phi}(r, \theta) = (r\cos\theta, r\sin\theta)$：

<!--en:4676b943-->
- **1. 平方并合并（Fubini）**：$I^2 = \iint_{\mathbb{R}^2} e^{-x^2-y^2}\,dx\,dy$。

<!--en:d53f6f0f-->
- **2. 极坐标雅可比行列式**：径向边为 $dr$、弧长为 $r\,d\theta$ 的极坐标微元体积因子为 $|\det \mathbf{J}_{\boldsymbol{\phi}}(r, \theta)| = r(\cos^2\theta + \sin^2\theta) = r$。

<!--en:42689474-->
- **3. 借助补出的因子 $r$ 完成积分**：
  $$I^2 = \int_0^{2\pi}\!\!\int_0^\infty r e^{-r^2}\,dr\,d\theta = 2\pi \cdot \frac{1}{2} = \pi$$
  取正平方根即得 $I = \sqrt{\pi} \approx 1.7725$。

<!--en:963c915f-->
::: {.slide title="穷竭平面与标准正态概率"}

<!--en:f989df99-->
[代码验证]{.kicker}

<!--en:29733ffb-->
将 $z = \sqrt{2}\,x$（$dz = \sqrt{2}\,dx$）代入 $\int_{-\infty}^\infty e^{-x^2}\,dx = \sqrt{\pi}$ 得到标准正态归一化常数 $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi} \approx 2.5066$，以及 $P(-1 \le Z \le 1) = \operatorname{erf}(1/\sqrt{2}) \approx 0.6827$：

<!--en:c6ff3f56-->
尽管左端点法则通常是 $O(\epsilon)$ 精度，为何在 $[-b, b]^2$ 上取 $\epsilon = 0.01$ 的二维网格和能与 $\pi\operatorname{erf}(b)^2$ 吻合到 6 位数字？对于对称区间 $[-b, b]$ 上的偶被积函数，一阶偏差 $\tfrac{\epsilon}{2}(f(-b) - f(b))$ 恒等抵消为零。

<!--en:a165e868-->
::: {.slide title="概念自测：积分学"}

<!--en:b6d9a92f-->
[复习与练习]{.kicker}

<!--en:f1702164-->
检验对微积分基本定理、变量替换与高斯矩的理解：

<!--en:d7287dae-->
1. **作为积分的 GELU 与 ReLU**：设 $\phi(t) = \frac{1}{\sqrt{2\pi}}e^{-t^2/2}$ 为标准正态密度，$\Phi(x) = \int_{-\infty}^x \phi(t)\,dt$ 为其累积分布函数。利用基本定理与乘积法则，$\mathrm{GELU}$ 激活函数 $\mathrm{GELU}(x) = x\Phi(x)$ 的导数是什么？

<!--en:6cc9f463-->
2. **交换积分次序（Fubini）**：$\int_0^1 \bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ 的内层积分没有初等原函数。在三角形区域 $0 \le y \le x \le 1$ 上交换积分次序并求其闭式解。

<!--en:bec54e73-->
3. **多元高斯归一化常数**：对于 $d$ 维协方差矩阵 $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$（$\det \mathbf{L} > 0$），利用 $\mathbf{x} = \mathbf{L}\mathbf{z}$ 计算 $\int_{\mathbb{R}^d} \exp(-\tfrac{1}{2}\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x})\,d\mathbf{x}$。

<!--en:557b98b6-->
**答案**：

<!--en:8f1e644c-->
1. 由基本定理，$\Phi'(x) = \phi(x)$，因此乘积法则给出 $\mathrm{GELU}'(x) = \Phi(x) + x\phi(x)$。

<!--en:6ef9a3ae-->
2. 三角形 $0 \le y \le x \le 1$ 竖直切片为 $0 \le x \le 1$ 与 $0 \le y \le x$：$\int_0^1 \bigl(\int_0^x e^{-x^2}\,dy\bigr)\,dx = \int_0^1 x e^{-x^2}\,dx = \tfrac{1}{2}(1 - e^{-1})$，内层 $y$ 积分恰好补上了缺失的因子 $x$。

<!--en:292d4801-->
3. 在 $\mathbf{x} = \mathbf{L}\mathbf{z}$ 下，$|\det \mathbf{J}| = |\det \mathbf{L}| = (\det \boldsymbol{\Sigma})^{1/2}$ 且 $\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x} = \|\mathbf{z}\|_2^2$，因此 Fubini 定理将积分分解为 $(\det \boldsymbol{\Sigma})^{1/2}\prod_{i=1}^d \int_{-\infty}^\infty e^{-z_i^2/2}\,dz_i = (2\pi)^{d/2}(\det \boldsymbol{\Sigma})^{1/2}$。

<!--en:89076e84-->
::: {.slide title="小结：积分学工具箱"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:9e71216e-->
| 定理 / 技巧 | 数学公式 | 在概率论与深度学习中的作用 |

<!--en:082cdf91-->
| **定积分与偏差** | $\int_a^b f(x)\,dx = \lim_{\|P\|\to 0}\sum_i f(\xi_i)\Delta x_i$ | 左端点和偏差为 $\tfrac{\epsilon}{2}(f(a)-f(b))$；在对称钟形曲线上消失 |

<!--en:7954d658-->
| **微积分基本定理（FTC）** | $\frac{d}{dx}\int_a^x f(y)\,dy = f(x)$；$\int_a^b f(x)\,dx = G(b)-G(a)$ | 以求原函数取代薄片求和（$[a,b]$ 上 $G'=f$） |

<!--en:ba75b645-->
| **反常幂律判别** | $\int_1^\infty x^{-s}dx = \frac{1}{s-1}$（$s>1$）；$\int_0^1 x^{-s}dx = \frac{1}{1-s}$（$s<1$） | 决定重尾分布何时具有有限均值与方差 |

<!--en:8c9a0c3b-->
| **分部积分与 Stein** | $\int_a^b u v'\,dx = [uv]_a^b - \int_a^b u'v\,dx$；$\mathbb{E}[g'(Z)] = \mathbb{E}[Z g(Z)]$ | 将导数从未知密度转移开（分数匹配、矩计算） |

<!--en:5cb74a5b-->
| **Fubini 定理** | $\iint_R f\,dx\,dy = \int_a^b(\int_c^d f\,dy)dx$（$\iint\|f\|<\infty$ 或 $f\ge 0$） | 边缘化联合密度；分解独立乘积积分 |

<!--en:5083570e-->
| **$n$ 维变量替换** | $\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_\Omega f(\boldsymbol{\phi}(\mathbf{x}))\|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})\|\,d\mathbf{x}$ | 在归一化流中按 $\log\|\det\mathbf{J}_{\boldsymbol{\phi}}\|$ 校正密度 |

<!--en:b34ba343-->
| **高斯积分** | $\int_{-\infty}^\infty e^{-x^2}dx = \sqrt{\pi}$ $\implies$ $\int_{-\infty}^\infty e^{-z^2/2}dz = \sqrt{2\pi}$ | 借二维极坐标（$\|\det\mathbf{J}\| = r$）证明；归一化 $\mathcal{N}(0,1)$ |
