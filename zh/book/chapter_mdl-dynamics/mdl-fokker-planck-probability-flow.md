<!--en:5deb788f-->
# 福克–普朗克方程与概率流

<!--en:723a8449-->
上一节模拟了 Ornstein–Uhlenbeck 过程——随机微分方程 $dX=-X\,dt+\sqrt2\,dW$，它将粒子拉向原点，同时不断用噪声踢动它。每次运行都会画出不同的轨迹，没有任何单条路径能够预测。但仍有某种东西在一次又一次运行中稳定重现：从 $x=2$ 出发释放十万个粒子，观察它们在 $t=0.5$ 时的直方图，每次运行得到的都是同一条钟形曲线，中心在 $1.21$ 附近、标准差在 $0.80$ 附近。单条路径的随机性相互抵消，整团点云的概率密度按确定性规律演化。究竟是哪个方程在推动它？

<!--en:1a69af30-->
Adriaan Fokker 与 Max Planck 为同时受到恒定外力与随机踢动的粒子写下了这一方程 :cite:`Fokker.1914,Planck.1917`，而 Andrey Kolmogorov 证明它支配着一切扩散过程的密度演化 :cite:`Kolmogorov.1931`。该方程包含两项：漂移项搬运密度，噪声项抹平密度。而这种抹平也可以写成输运——一种将概率从高密度处推向低密度处的流。站在密度的层面上看，噪声的作用就像一个确定性速度场。

<!--en:f2ff599e-->
这对生成模型至关重要。扩散模型通过反向运行加噪过程来生成数据。没有任何映射能把一条加噪路径的终点精确送回起点，因为许多起点都会走向同一个终点。但我们知道整团点云的密度是如何演化的，于是就可以构造密度沿相反方向演化的过程。其中一个是常微分方程，只需把噪声替换为向外推开的流即可得到；它的粒子在每个时刻都与随机过程拥有完全相同的直方图。另一个仍是随机过程，能把噪声变成数据。在这两种过程里，漂移项与噪声强度都由我们自由选取；唯有一个量不能自选：在每一点、每一时刻，对数密度上升最快的方向。

<!--en:3fe6f6c5-->
我们将用 Ornstein–Uhlenbeck 过程以及一个上述方向有闭式表达的双峰“数据”密度来检验每一步推导。对真实数据而言，这个方向是未知的——这正是本节留给下一节的问题。即便推导细节日后淡忘，仍有三个核心公式值得牢记：福克–普朗克方程（:eqref:`eq_mdl-dyn-fokker-planck`）、将抹平项转化为输运的恒等式（:eqref:`eq_mdl-dyn-diffusion-as-transport`），以及反向过程族 :eqref:`eq_mdl-dyn-reverse-family`。熟悉散度定理的读者可以跳过 :numref:`sec_mdl-dyn-vector-calculus`，而文末的似然公式与偏差计算也可以留到第二遍阅读。

<!--en:3d4de2cc-->
## 从路径到密度

<!--en:b8bb2d34-->
### 路径与边缘分布

<!--en:6373d13a-->
本节中所有的 SDE 都具有如下形式：

<!--en:43f40f67-->
其中漂移为 $\mathbf{f} : \mathbb{R}^d \times [0, T] \to \mathbb{R}^d$，标量噪声幅度为 $g(t)$，$\mathbf W$ 为 $d$ 维布朗运动，随机起点为 $\mathbf{X}_0 \sim p_0$。在极短步长上，粒子先沿 $\mathbf f\,dt$ 移动，再在每个坐标上受到方差为 $g^2\,dt$ 的独立高斯踢动。

<!--en:8acbd7ce-->
布朗运动的一次实现产生一条路径 $\mathbf{X}_t$，每次运行都不相同。本节的研究对象则是随机变量 $\mathbf{X}_t$ 的概率密度 $p_t(\mathbf{x})$，称为**时间边缘分布**（time-marginal）。它同时对两个随机性来源取了平均——起点 $\mathbf{X}_0$ 的抽样以及沿途的噪声——正是这种平均使它变得完全确定。

<!--en:3aac8262-->
我们的贯穿过程仍是 :numref:`sec_mdl-ornstein-uhlenbeck` 中的 Ornstein–Uhlenbeck（OU）过程 $dX = -\theta X\,dt + g\,dW$。从单点 $X_0 = x_0$ 出发，其边缘分布为高斯转移核，写作

<!--en:6649c4d8-->
本节全程取 $\theta = 1$ 和 $g = \sqrt{2}$，从而方差饱和于 $g^2/(2\theta)=1$，平稳分布律为 $\mathcal{N}(0, 1)$。漂移移动点云中心，噪声展宽点云；福克–普朗克方程将把这两种作用都化为作用在 $p_t$ 上的算子。

<!--en:24fd990a-->
### 模拟边缘分布

<!--en:a2355ded-->
SDE 一节将点云的矩与转移核做了比较；这里我们直接看整张直方图：$100{,}000$ 个粒子从 $x_0 = 2$ 出发，以步长 $\Delta t = 0.002$ 执行欧拉–丸山步（:numref:`sec_mdl-euler-maruyama`），并在 $t=0.1$、$0.5$ 和 $2$ 时刻将点云直方图与精确高斯密度并列绘出。

<!--en:41271ca0-->
在三个时刻，直方图都紧贴曲线。由 :eqref:`eq_mdl-dyn-ou-marginal`，这些曲线的均值为 $2e^{-t}$、标准差为 $\sqrt{1-e^{-2t}}$；它们直接由公式绘出，而非拟合点云所得。在 $t = 2$ 时，均值仍为 $2e^{-2}\approx0.27$，距平稳分布 $\mathcal{N}(0, 1)$ 还有大约四分之一个标准差：忘掉起点需要时间。这只是一次运行，但它所吻合的三条曲线不含任何随机性。再运行一次，每条路径都会不同，却仍会吻合完全相同的三条曲线。现在该找出推动它们的方程了。

<!--en:44670dc0-->
## 福克–普朗克方程

<!--en:04849f06-->
单条路径无法对时间求导，但 $\mathbf X_t$ 的光滑函数在所有路径上的平均值却可以。要把关于平均值的陈述转化为关于密度的陈述，就需要把导数从函数挪到密度上，这要用到 $\mathbb R^d$ 上向量场与标量场的三个基本工具。

<!--en:f6675c26-->
### 散度、拉普拉斯算子与分部积分

<!--en:da7698ce-->
这三者都由 :numref:`sec_mdl-multivariable_calculus` 中的梯度构造而来，而且各自带有我们稍后会反复用到的物理含义。设 $\mathbf{u} : \mathbb{R}^d \to \mathbb{R}^d$ 是光滑向量场（可想象为流体速度），$\psi : \mathbb{R}^d \to \mathbb{R}$ 是光滑标量场。

<!--en:c20c886b-->
**散度**。我们想知道单位时间内有多少流体离开一个小盒子。$\mathbf u$ 的**散度**（divergence）是标量场

<!--en:ff5cd6fa-->
它表示流体离开 $\mathbf{x}$ 附近无穷小盒子的净速率除以盒子体积：在源处为正，在汇处为负。两个平面向量场能说明其范围。扩张场 $\mathbf u=(x_1,x_2)$ 满足 $\nabla\cdot\mathbf u=1+1=2$，因此无论放在哪里，每个面积为 $A$ 的盒子都以 $2A$ 的速率净流出流体。旋转场 $\mathbf u=(-x_2,x_1)$ 满足 $\nabla\cdot\mathbf u=0+0=0$：流体只是打转，没有盒子净增或净减流体。可见散度为零并不意味着向量场为零。:numref:`fig_mdl-dyn-divergence-boxes` 在一个方盒上检验了这两条结论。

<!--en:8596b229-->
![以中心在 $(0.6,0.4)$、边长为 $0.5$ 的方盒为例将散度解读为净流出量。每个绿色箭头是向量场在边中点处的法向分量，指向盒外表示流出、指向盒内表示流入。(a) 对 $\mathbf u=(x_1,x_2)$，流体从左、下两边流入并从右、上两边流出；净流出量超出流入量 $2\times$ 面积。(b) 对旋转场 $\mathbf u=(-x_2,x_1)$，从右、下两边流入的量恰好等于从另两边流出的量。](../img/mdl-dyn-divergence-boxes.svg)

<!--en:9ab22b6a-->
将许多小盒子的净流出相加时，所有内部公共面彼此抵消，只剩下穿过外边界的通量。这就是**散度定理**（divergence theorem）：对具有外单位法向量 $\mathbf{n}$ 的有界区域 $\Omega$，有

<!--en:dc9fdda4-->
区域内的总散度等于穿过边界的净流出量。在一维中，它就是微积分基本定理 $\int_a^b u'(x)\,dx = u(b) - u(a)$。我们直接采用该定理而不作证明，任何多元微积分教材均有详述。

<!--en:9d08c5cb-->
**拉普拉斯算子**。我们需要一种度量，来比较函数在某一点的值与其周围邻域的均值。**拉普拉斯算子**（Laplacian）是梯度的散度（写在函数前面时，$\Delta$ 表示该算子，而非 $\Delta t$ 中的增量）：

<!--en:5ef247a9-->
它比较 $\psi$ 在某一点的取值与它在半径为 $r$ 的小球面上的均值：该球面均值为 $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$（证明见练习 :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`）。在一维中取 $\psi(x)=x^2$，“球面”即两点 $x\pm r$，均值为 $\frac12\big((x-r)^2+(x+r)^2\big)=x^2+r^2$，而 $\frac{r^2}{2}\psi''=r^2$，公式无余项精确成立（在 $x=1$、$r=0.3$ 处均值为 $1.09$）。因此 $\Delta \psi > 0$ 意味着 $\psi$ 低于其邻域均值。拉普拉斯算子为零也不意味着函数为常数：$\psi=x_1^2-x_2^2$ 满足 $\Delta \psi=2-2=0$，它在每个圆周上都等于圆心处的值。

<!--en:d5f8ad32-->
**分部积分**。这是 :numref:`subsec_mdl-integration-by-parts` 中一维规则的 $d$ 维形式，也是将导数从一个因子挪到另一个因子上的工具。若 $\psi$ 和 $\mathbf{u}$ 光滑，且 $\psi\,\mathbf u$ 在无穷远处衰减得足够快（在本节中，要么因为 $\psi$ 在某个有界集外恒为零，要么因为两因子均具高斯尾），则

<!--en:46d98936-->
导数从 $\mathbf u$ 移到了 $\psi$ 上，同时反号。

<!--en:0929cfd6-->
**证明**。由乘积法则有 $\nabla \cdot (\psi \mathbf{u}) = \nabla \psi \cdot \mathbf{u} + \psi\, \nabla \cdot \mathbf{u}$。两边在半径为 $R$ 的球上积分并令 $R \to \infty$。由散度定理，左端是 $\psi\mathbf{u}$ 穿过半径为 $R$ 的球面的通量，在衰减假设下趋于零。$\blacksquare$

<!--en:9df5453d-->
连续应用两次（第一次取 $\mathbf{u} = \nabla p$，第二次交换角色），就能把整个拉普拉斯算子跨过积分号搬过去，且两次负号相互抵消：$\int \psi\, \Delta p = -\int\nabla \psi\cdot\nabla p = \int p\, \Delta \psi$。

<!--en:a6416302-->
### 从伊藤引理到偏微分方程

<!--en:5d25c5a3-->
现在我们推导 $p_t$ 所满足的方程。下文始终假定 $\mathbf f$ 对 $\mathbf x$ 连续可微、对 $t$ 连续，$g$ 连续，$p_t$ 光滑且恒正，且对 $t$ 的求导可移入积分号内。

<!--en:00f83b33-->
核心思路是通过期望来观察点云。如果 $\phi$ 是一个光滑鼓包函数，在某个小盒子上等于 $1$、在稍大一点的盒子外等于 $0$，那么 $\mathbb{E}[\phi(\mathbf{X}_t)]$ 就大致是粒子落在该盒子里的概率。知道所有这类期望如何随时间变化，就唯一决定了密度如何变化。因此，任取一个在某有界集外恒为零的光滑**检验函数**（test function）$\phi : \mathbb{R}^d \to \mathbb{R}$。

<!--en:f991ded3-->
伊藤引理（:numref:`sec_mdl-ito-lemma`）是 SDE 路径的链式法则。对 $d\mathbf X=\mathbf f\,dt+\mathbf G\,d\mathbf W$，由于布朗增量的平方 $(dW)^2$ 是 $dt$ 阶而非可忽略量，它在普通链式法则之外多出二阶项 $\tfrac12\sum_{ij}(\mathbf G\mathbf G^\top)_{ij}\,\partial_i\partial_j\phi$。当 $\mathbf{G} = g(t)\, \mathbf I$ 时，该项就是 $\tfrac12 g^2$ 乘以 $\phi$ 的拉普拉斯算子：

<!--en:5a8063f0-->
函数的变化包含漂移部分（链式法则加上拉普拉斯修正）和噪声部分。现在两边取期望。由于每个布朗增量都独立于增量起点处的被积函数（:numref:`sec_mdl-ito-integral`），$g\nabla\phi$ 的伊藤积分均值为零，噪声部分完全消去：

<!--en:c8811a6f-->
$\phi$ 的平均值以伊藤引理给出之速率的平均值变化。两端都是对边缘密度的积分。将 $\mathbb{E}[\,\cdot\,] = \int (\cdot)\, p_t(\mathbf{x})\, d\mathbf{x}$ 展开，并把 $d/dt$ 移进积分号内：

<!--en:890b0a15-->
右端的导数目前仍作用在 $\phi$ 上；我们用分部积分 :eqref:`eq_mdl-dyn-integration-by-parts` 将它们挪到 $p_t$ 上。因为 $\phi$ 在有界集外恒为零，不会出现边界项，也无需对 $p_t$ 施加衰减条件。漂移项挪一次（取 $\psi=\phi$、$\mathbf u=\mathbf fp_t$），扩散项挪两次（负号抵消）：

<!--en:e9bb5405-->
将两式代回，合并为关于 $\phi$ 的单个积分：

<!--en:bcd9e346-->
这对一切检验函数 $\phi$ 都成立。括号内的函数是连续的，而一个与任意鼓包函数相乘积分均为零的连续函数必定恒为零（否则在它为正之处放一个鼓包就会得到正积分）。因此括号逐点为零，$p_t$ 满足**福克–普朗克方程**（Fokker–Planck equation），也称 *Kolmogorov 前向方程*：

<!--en:438eb6f8-->
第一项是漂移的贡献，第二项是噪声的贡献。对于矩阵噪声 $\mathbf G\,d\mathbf W$，第二项变为 $\tfrac12\sum_{ij}\partial_i\partial_j(a_{ij}p_t)$（其中 $\mathbf a=\mathbf G\mathbf G^\top$）；练习 :exref:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise` 推导了相应的变化。:citet:`Risken.1996` 收录了物理学中该方程的众多变体。

<!--en:b359bd42-->
以上推导只证明了一个方向：SDE 的边缘分布满足该方程。稍后我们需要反方向——从 $p_0$ 出发的解*就是*该边缘分布——这要求方程的解唯一。在温和条件下确实唯一，且我们使用的所有漂移项都满足这些条件：$g>0$，且漂移关于 $\mathbf x$ 对 $t$ 一致利普希茨（即对所有 $t$，其在 $\mathbf x$ 方向的斜率被同一个常数界定）。此时，在给定初值分布的概率密度中，解是唯一的（精确陈述见 :citet:`Bogachev.Krylov.Rockner.ea.2015`）。我们直接引用这一唯一性而不作证明，并在用到之处明确说明。

<!--en:98c1c432-->
### 热方程与方程中的两项

<!--en:4ee8c4fe-->
关掉漂移项，福克–普朗克方程便退化为**热方程**（heat equation）：

<!--en:d1b88882-->
凡是密度低于其邻域均值之处，密度就会上升。在给出一般结论前，先在单点检验它。取 $g=1$、$d=1$ 以及从 $0$ 出发之布朗运动的分布律 $p_t=\mathcal N(0,t)$。由 $p=e^{-x^2/(2t)}/\sqrt{2\pi t}$ 直接求导得 $\partial_tp=p\,\big(\tfrac{x^2}{2t^2}-\tfrac1{2t}\big)$ 与 $\partial_{xx}p=p\,\big(\tfrac{x^2}{t^2}-\tfrac1t\big)$。在 $x=0$、$t=1$ 处，$p=0.399$，$\partial_tp=-0.1995$，而 $\tfrac12\partial_{xx}p=-0.1995$。峰值正如拉普拉斯算子所预测的那样下沉。

<!--en:b30f59aa-->
更一般地，高斯分布 $\mathcal N(\mathbf m,v_t\mathbf I)$ 满足热方程，只要其方差按 $v_t=v_0+g^2t$（常 $g$）或 $v_t=v_0+\int_0^tg(\tau)^2\,d\tau$（时变 $g$）增长。这正是布朗运动的 $\textrm{Var}(W_t)=t$ 规律。仅有噪声的过程就是 :numref:`sec_mdl-why-randomness` 中的*方差爆炸*族，扩散模型配合递增的 $g(t)$ 正是使用它。

<!--en:2959e017-->
现在细看 :eqref:`eq_mdl-dyn-fokker-planck` 的两项。第一项 $-\nabla \cdot (\mathbf{f} p)$ 是*平流*（advection）：凡是漂移把流出小盒子的质量搬得比流入更多的区域，密度就下降。第二项 $\tfrac12 g^2 \Delta p$ 是*扩散*（diffusion）：凡是密度低于邻域均值之处它就抬高密度，高于邻域均值之处它就压低密度。它正是伊藤的 $(dW)^2 = dt$ 修正呈现在密度层面上的模样。

<!--en:8212a5d8-->
### OU 方程的高斯解

<!--en:d37b718d-->
对 OU 过程我们已知闭式解，因此可以在一整族解上检验该方程。在一维中取 $f(x) = -\theta x$，:eqref:`eq_mdl-dyn-fokker-planck` 化为

<!--en:9f2dd602-->
偏微分方程的未知量是整个函数，通常很难手算求得。这里我们很幸运：对高斯分布而言，这个偏微分方程坍缩为两个常微分方程——一个管均值，一个管方差。

<!--en:cf23432a-->
**命题（OU 方程的高斯解）**。*设 $p(x, t) = \mathcal{N}(x; m(t), v(t))$ 为具有可微均值 $m(t)$ 与方差 $v(t) > 0$ 的高斯密度。则 $p$ 满足 OU 福克–普朗克方程当且仅当*

<!--en:4ad842c0-->
**证明**。对高斯分布有 $\partial_x p = -\frac{x - m}{v}\, p$。直接求导将偏微分方程的两端都化为 $p$ 乘以关于 $(x - m)$ 的二次多项式：

<!--en:5e319ad4-->
同时在漂移项中将 $x = (x - m) + m$ 代入，得

<!--en:4996f511-->
函数 $1, (x - m), (x - m)^2$ 线性无关，因此两端对所有 $x$ 相等当且仅当对应系数相等：一次项给出 $\dot{m} = -\theta m$，二次项给出 $\dot{v} = g^2 - 2\theta v$（常数项重复了后者）。$\blacksquare$

<!--en:95cbf5a7-->
均值指数衰减，方差弛豫到 $g^2/(2\theta)$。从 $m(0)=m_0$、$v(0)=v_0$ 求解这两个 ODE 得

<!--en:751a0016-->
对单点起点 $v_0=0$，这在所有 $t>0$ 上正是转移核 :eqref:`eq_mdl-dyn-ou-marginal`，从而证明 :numref:`sec_mdl-ornstein-uhlenbeck` 的转移密度确实满足福克–普朗克方程。

<!--en:2db35c03-->
不动点 $\dot m = \dot v = 0$ 为 $m = 0$、$v = g^2/(2\theta)$：平稳高斯分布正是该偏微分方程的稳态 $\partial_t p = 0$（练习 :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density` 在不假设高斯形式的前提下直接推导出它）。令 $\theta = 0$ 则恢复热方程的 $\dot v = g^2$。

<!--en:28a8b1f4-->
这份幸运既有原因，也有边界。因为漂移是线性的，高斯分布始终保持高斯，前两阶矩自成封闭系统。而对同一练习中的双势阱漂移 $f(x)=x-x^3$，$\mathbb{E}[X^2]$ 的方程包含 $\mathbb{E}[X^4]$，$\mathbb{E}[X^4]$ 的方程又包含 $\mathbb{E}[X^6]$，矩链条永不闭合。

<!--en:2dfe2d3a-->
### 线性性与混合分布

<!--en:c6f01e8a-->
真实数据同样不是高斯分布，因此我们需要一个更具结构、却仍能闭式追踪的密度。在线性漂移下，高斯混合分布正好胜任。我们贯穿后续实验的“数据”密度是

<!--en:c2cc3da6-->
即两个相隔甚远、标准差均为 $0.5$ 的峰。从 $p_0$ 采样相当于先选定一个分量 $\mathcal N(\mu_k,v_k)$，再从中抽一点。由转移核 :eqref:`eq_mdl-dyn-ou-marginal`，$X_t$ 等于 $\alpha_tX_0$ 加上独立的 $\mathcal N(0,\sigma_t^2)$ 变量。因此给定分量后，它是两个独立高斯变量之和，均值为 $\alpha_t\mu_k$、方差为 $\alpha_t^2v_k+\sigma_t^2$；再对分量取平均即得边缘分布——也就是各个演化后分量的混合。取 $\theta=1$、$g=\sqrt2$ 时，它正是 $\mathcal N\big(\pm2e^{-t},\,1-0.75\,e^{-2t}\big)$ 的混合，在任意时刻均有闭式表达。

<!--en:ee4190d7-->
同一事实也可以直接从福克–普朗克方程读出，因为它关于 $p$ 是线性的。因此两个解的混合 $w_1p^{(1)}_t+w_2p^{(2)}_t$ 仍是解，再由 :eqref:`eq_mdl-dyn-fokker-planck` 后陈述的唯一性，它必是混合起点对应的边缘分布。在 OU 过程下，每个高斯分量各自独立遵循矩 ODE :eqref:`eq_mdl-dyn-moment-odes`。

<!--en:884adef6-->
此后每一个实验都会用到这个边缘分布，因此我们将其一次性定义好，连同其累积分布函数与采样器。各参数均保留为显式自变量，便于练习中修改。

<!--en:37e79d75-->
有了闭式表达的代码，我们就能直接把它代回偏微分方程检验。在 $t=0.25$、$1$ 和 $3$ 处，我们在网格上分别计算方程两端：$\partial_t$ 用时间中心差分，$x$ 导数用 `np.gradient`。即使对精确解，有限差分也会留下残差，因此代码单元使用两套网格，第二套比第一套密一倍：这些二阶差分格式的截断误差必须缩小为原来的四分之一。

<!--en:edc9233c-->
在每个时刻，残差都比 $\partial_tp$ 小三到五个数量级（$t=0.25$ 时为 $4\times10^{-6}$ 对比 $0.44$；$t=3$ 时密度几乎不再移动，$10^{-6}$ 对比 $3\times10^{-3}$），而且在三个时刻网格加密一倍都将残差缩小了四倍。剩下的纯粹是截断误差。理论推导并不需要这次计算，但这个代码单元确保了后续所有实验依赖的代码没有笔误。

<!--en:132c8017-->
## 分数函数

<!--en:5e1bb060-->
福克–普朗克方程中的抹平项其实是伪装起来的输运项，而这种输运的速度由一个核心向量场构造：$\log p_t$ 的梯度。恒等式 $\nabla p=p\,\nabla\log p$ 将它引入拉普拉斯算子内部（:numref:`sec_mdl-continuity-equation`）。此后每一项构造都要用到这个向量场，因此我们先以混合分布为主要例子来认识它。

<!--en:1479a3a8-->
### 定义与几何直觉

<!--en:f3caede8-->
问题是：从点 $\mathbf x$ 出发，朝哪个方向移动能最快走向概率更高的区域？概率密度 $p_t$ 的**分数**（score）回答了这个问题：

<!--en:3709530f-->
分数是定义在数据空间上的向量场，始终指向对数密度的上坡方向。这里的梯度是关于输入 $\mathbf{x}$ 的，而非模型参数；:numref:`sec_mdl-fisher-divergence` 引入了这种数据分数，并将其与最大似然中的参数分数作了对比。

<!--en:ca846ffe-->
$\mathbf s_t$ 的长度等于 $\log p_t$ 的增长速率 $\|\nabla p_t\|/p_t$。因此，在密度很小但正在剧烈变化的区域——分布的尾部以及峰与峰之间的山谷——分数很大，而在密度本身很高的峰顶附近反而很小。分数在 $p_t$ 的驻点（峰顶、极小点与鞍点）处为零，而它的导数可以区分这些驻点。

<!--en:25857132-->
先看高斯分布。对 $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf I)$，对数密度为 $-\|\mathbf{x} - \boldsymbol{\mu}\|^2 / (2v) + \textrm{const}$，因此

<!--en:e101fcf5-->
这就是 :numref:`sec_mdl-fisher-divergence` 中的线性弹簧：它把粒子拉向均值，而且方差越小弹簧越硬。取 $\mu=0$、$v=0.25$、$x=1$ 时它等于 $-4$，是单位方差时拉力的四倍。对一般协方差矩阵，这根弹簧是 $-\boldsymbol\Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu})$。:numref:`fig_mdl-dyn-score-field` 展示了二维双峰密度的分数场。

<!--en:106c121a-->
![绘制在密度等值线上的双分量高斯混合分数场 $\mathbf{s}(\mathbf{x})=\nabla\log p(\mathbf{x})$。箭头指向对数密度上坡方向并在驻点处消失；橙色点标出两个峰顶，它们之间的对称点是另一个零点（曲率不同）。箭头长度按真实模长 $\|\nabla p\|/p$ 绘制（在模长无界增长的远尾处截断为 $4$）；在峰顶和鞍点附近箭头很短。](../img/mdl-dyn-score-field.svg)

<!--en:7e1f7b00-->
### 高斯混合分布的分数

<!--en:1b9bcac3-->
我们的数据密度是混合分布，因此需要一个既能求值又便于读懂的分数公式。对权重为 $w_k$、分量为 $N_k(x)=\mathcal{N}(x; \mu_k, v_k)$ 的混合分布 $p(x) = \sum_k w_k\, N_k(x)$，直接对 $\log p$ 求导得

<!--en:21d566ba-->
混合分布的分数是各分量弹簧的加权平均。权重 $r_k(x)$ 是分量 $k$ 的*后验权重*（responsibility），即位于 $x$ 的样本来自该分量的后验概率，与 :numref:`sec_mdl-fisher-divergence` 一致。对两个等权、均值为 $\pm\mu$、公共方差为 $v_0$ 的分量，后验权重化简为 $x$ 的逻辑函数，分数具有闭式表达：

<!--en:d031ed00-->
在每个峰附近 $\tanh \to \pm 1$，分数退化为局部弹簧 $-(x \mp \mu)/v_0$。对我们的贯穿混合分布（$\mu=2$、$v_0=0.25$），它等于 $s_0(x)=8\tanh(8x)-4x$。在 $x = 0$ 处分数为零（第三个驻点），并从零点以如下斜率增长：

<!--en:3abfdc56-->
斜率为正意味着 $x=0$ 是密度的局部极小点，即上坡流 $\dot x=s_0(x)$ 的排斥点。当且仅当 $\mu^2>v_0$ 时该混合分布有两个峰；当 $\mu^2\le v_0$ 时两峰合并为一（练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`）。

<!--en:636765c7-->
代码中我们使用一般公式（:eqref:`eq_mdl-dyn-mixture-score`），并用数值稳定的 softmax 计算后验权重，因为后续实验需要在任意时刻求 $p_t$ 的分数。双曲正切形式、零点位置以及斜率 $60$ 将用来验证代码实现。

<!--en:79b9e352-->
检验全部通过：两个公式吻合到机器精度，零点与斜率也与手算完全一致。图像还直观地展示了分数在何处最大：在两峰之间的山谷里（那里密度几乎为零，但其对数正向两侧峰顶陡峭攀升），以及在分布尾部。

<!--en:c59094b0-->
## 连续性方程与概率流 ODE

<!--en:b301868d-->
福克–普朗克方程描述随机运动的粒子。那么确定性运动的粒子遵循什么规律？事实证明，只要把噪声改写成一种速度，两条规律就会完全重合。

<!--en:5434c366-->
### 概率守恒

<!--en:d5af3bd9-->
先忘掉噪声。假设每个粒子都沿着速度场 $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$ 运动。它们的概率密度 $q_t$ 满足什么偏微分方程？概率既不会被凭空创造也不会被凭空消灭，因此任意固定区域 $\Omega$ 内的概率质量只能通过流过边界而改变。粒子穿过一小片边界的速率等于密度乘以速度。我们把这一通量密度称为**概率流密度**（probability current）$\mathbf j=q\,\mathbf u$：在每一点，它给出单位时间内穿过单位面积的概率量。区域内的质量守恒写作

<!--en:1d6af6d8-->
其中散度定理 :eqref:`eq_mdl-dyn-divergence-theorem` 将边界通量转化为体积分。区域内的质量变化率等于净流出率的相反数。由于 $\Omega$ 任意，被积函数逐点相等，这就得到**连续性方程**（continuity equation）：

<!--en:13d525ca-->
某一点的密度下降速率等于该点概率流密度的散度。在一维中，守恒关系写作 $\partial_t \int_a^b q\,dx = j(a) - j(b)$：从 $a$ 流入的量减去从 $b$ 流出的量。:numref:`fig_mdl-dyn-fokker-planck-flux` 描绘了这一过程。

<!--en:fd321551-->
![作为通量平衡的连续性方程。这里速度为常漂移 $f$，密度记为 $p$：密度 $p(x)$（蓝色）被 $f$ 携带前进，形成概率流密度 $j(x)=f\,p(x)$。在鼓包右侧翼从 $a$ 到 $b$ 的窗口上，内部质量（橙色）以净流入速率 $j(a)-j(b)$ 增长：因为 $a$ 处密度更高，从 $a$ 流入的流密度大于从 $b$ 流出的流密度。](../img/mdl-dyn-fokker-planck-flux.svg)

<!--en:1c5e2f77-->
这一平衡也说明了区域边界上发生的事情。在整个 $\mathbb R^d$ 上，我们假定概率流密度在无穷远处衰减为零。对福克–普朗克方程而言，这意味着 $\mathbf fp_t$ 与 $\nabla p_t$ 衰减为零——即便 OU 漂移线性增长，高斯尾也能保证这一点。将 :eqref:`eq_mdl-dyn-continuity` 在 $\mathbb{R}^d$ 上积分便得 $\frac{d}{dt}\int q_t = 0$：总概率守恒。在有界区域上，*反射*（reflecting）边界施加 $\mathbf j\cdot\mathbf n=0$，因此总质量同样守恒；而*吸收*（absorbing）边界施加 $q=0$，质量可以从边界流出。

<!--en:77fd497c-->
两个一维小例子能直观展示该方程的作用。对于平移 $u=c$，方程为 $\partial_tq+c\,\partial_xq=0$，解为 $q_t(x)=q_0(x-ct)$：密度轮廓保持形状不变地平移。对于收缩 $u=-x$，每个粒子按 $x(t)=x(0)e^{-t}$ 运动，点云按因子 $e^{-t}$ 收缩，而每个区间的质量守恒，因此沿每条轨迹携带的密度上升 $e^{t}$ 倍。

<!--en:3112051c-->
收缩例子提示了运动粒子所见密度的一般法则。用乘积法则展开散度：

<!--en:858624cb-->
连续性方程化为 $\partial_tq+\mathbf u\cdot\nabla q=-q\,\nabla\cdot\mathbf u$。由链式法则，左端正是 $q$ 沿 $\dot{\mathbf x}=\mathbf u$ 的轨迹 $\mathbf x(t)$ 的变化率。两边除以 $q$ 得

<!--en:328ec41f-->
沿轨迹的对数密度下降速率等于局部的体积扩张率。对上面的收缩例子，$\nabla\cdot u=-1$，于是对数密度以速率 $1$ 上升，与刚才的计算一致。$\dot{\mathbf x}=\mathbf u$ 的轨迹称为连续性方程的**特征线**（characteristics）。这一法则正是 :numref:`sec_mdl-continuous-normalizing-flows` 中沿轨迹证明过的瞬时变量替换公式。

<!--en:e3734599-->
### 扩散即输运

<!--en:c3ae7de3-->
福克–普朗克方程（:eqref:`eq_mdl-dyn-fokker-planck`）此时还不是连续性方程：在输运项 $-\nabla \cdot (\mathbf{f} p)$ 旁边，还有一个拉普拉斯项。链式法则能把这个拉普拉斯项变成输运项。这只是一行计算，却是本节影响最深远的一步。凡是 $p > 0$ 之处，

<!--en:24bf620d-->
这正是 $\log p$ 的导数反过来写，因此

<!--en:432932dd-->
扩散项本身就是某个概率流密度的散度，即密度乘以 $+\tfrac12 g^2\nabla\log p$。把它移到连续性方程的左端时会带上一个负号，对应速度 $-\tfrac12 g^2\nabla\log p$。

<!--en:4bc28830-->
**命题（福克–普朗克方程即连续性方程）**。*在一切 $p_t > 0$ 之处，福克–普朗克方程（:eqref:`eq_mdl-dyn-fokker-planck`）等价于*

<!--en:f59a5933-->
**证明**。将 :eqref:`eq_mdl-dyn-diffusion-as-transport` 代入 :eqref:`eq_mdl-dyn-fokker-planck`，合并两个散度项：

<!--en:4e081798-->
在密度的层面上，SDE 搬运概率的方式与每个粒子遵循确定性速度 $\mathbf u_t$ 完全相同：即漂移项加上沿对数密度梯度的下坡推力。对应的概率流密度为

<!--en:a3744fe6-->
热方程展示了这一速度的模样。在一维中取 $\mathbf f=0$、$p_t=\mathcal N(0,v_t)$（$v_t=v_0+g^2t$）。分数为 $-x/v_t$，于是

<!--en:8dcf4565-->
该速度背离中心向外指，与到中心的距离成正比，并随着密度变宽而减弱。ODE $\dot x=g^2x/(2v_t)$ 可分离变量：$\frac{d}{dt}\log x=\frac{g^2}{2v_t}=\frac12\frac{d}{dt}\log v_t$，解得

<!--en:d862a973-->
每个粒子被拉伸相同的倍数，而将高斯分布拉伸 $\sqrt{v_t/v_0}$ 倍恰好得到方差 $v_t$——与布朗运动产生的结果分毫不差。取 $v_0=g=1$、$t=3$ 时，每个粒子到中心的距离翻倍；而从 $x=1$ 出发的布朗粒子则落在 $1$ 加上标准差为 $\sqrt3\approx1.73$ 的随机抽样处。两个过程在每一时刻的直方图都完全一致，但移动单个粒子的方式截然不同（:numref:`fig_mdl-dyn-diffusion-outward-flow`）。

<!--en:b52985ed-->
![从 $p_0=\mathcal N(0,1)$ 出发、作为流求解的热方程 $\partial_tp=\frac12\partial_{xx}p$。(a) $t=0$ 与 $t=3$ 时的密度，横轴上的箭头绘出速度 $u_0(x)=x/2$：背离原点且与距离成正比。位于 $x=1$ 的粒子在 $t=3$ 时移至 $x=2$，其携带的密度减半。(b) 光滑且永不相交的流轨迹 $x(0)\sqrt{1+t}$，与从 $x=1$ 出发的三条布朗路径及其一倍标准差包络 $1\pm\sqrt t$ 对比。](../img/mdl-dyn-diffusion-outward-flow.svg)

<!--en:3f0d4629-->
这一构造也有边界。当 $v_0\to0$ 时，极小时间处的速度为 $g^2x/(2g^2t)=x/(2t)$，在 $t\to0$ 时无界。确定性流只有在起点处向量场发散时才能把点质量摊成高斯分布，因为利普希茨流只能把一个点映到一个点。

<!--en:03838ec2-->
下面的代码单元运行这一例子。从同一批 $20{,}000$ 个 $\mathcal N(0,1)$ 样本出发，它通过加上独立的 $\mathcal N(0,3)$ 增量构造 $t=3$ 的布朗点云，同时用 Heun 法（:numref:`sec_mdl-euler-runge-kutta`）积分 $\dot x=x/(2(1+t))$ 构造流点云，并打印两者的标准差以及流点云与初始样本两倍值之间的最大偏差。

<!--en:2bae5f92-->
两团点云的标准差均为 $2.00$（误差在 $0.01$ 量级的抽样误差内），且流映射与 $x\mapsto2x$ 吻合到 $10^{-5}$ 以下的 Heun 误差。随机踢动与确定性拉伸生成了完全相同的直方图。

<!--en:d7a1b7fe-->
### 概率流 ODE

<!--en:4cdcd580-->
热方程只是其中一个例子。上面的命题表明，同样的构造适用于我们这一类中的所有 SDE：跟随速度 $\mathbf u_t$ 就得到一个常微分方程

<!--en:ab8dde3c-->
即**概率流 ODE**（probability-flow ODE）:cite:`song2021score`。下一个命题是生成模型从本节汲取的两大核心结论之一。

<!--en:bcbf2838-->
**命题（确定性孪生）**。*设 $p_t$ 是 $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$（$\mathbf{X}_0 \sim p_0$）的边缘密度，假定其光滑恒正并满足福克–普朗克方程。设 $\mathbf u_t$ 对 $t$ 连续、对 $\mathbf x$ 连续可微，且关于 $\mathbf x$ 利普希茨连续（利普希茨常数与 $t$ 无关）。设 $\mathbf{x}(t)$ 从 $\mathbf{x}(0) \sim p_0$ 出发求解 :eqref:`eq_mdl-dyn-pf-ode`。则对任意 $t$ 都有 $\mathbf{x}(t) \sim p_t$：该 ODE 与原 SDE 共享所有时间边缘分布。*

<!--en:fa7688b1-->
**证明**。由 :numref:`sec_mdl-ode-existence-uniqueness` 的存在唯一性定理，利普希茨常数与 $t$ 无关的向量场过每一点在前向和后向都恰有一条轨迹，因此其时间-$t$ 映射是 $\mathbb R^d$ 上的双射。记 $q_t$ 为该 ODE 状态的密度。这里没有循环论证：向量场 $\mathbf{u}_t$ 是由 $p$ 而非 $q$ 构造的已知速度场，因此 $q_t$ 满足连续性方程 $\partial_t q + \nabla \cdot (q \mathbf{u}_t)=0$。由前一条命题，$p_t$ 满足完全相同的方程，且两者初值相同（$q_0 = p_0$）。对数密度法则 :eqref:`eq_mdl-dyn-log-density-rule` 的推导只用到了这个偏微分方程，因此沿每条特征线，$\log q_t$ 与 $\log p_t$ 以相同的速率 $-\nabla\cdot\mathbf u_t$ 变化，且起点相等。由于特征线覆盖全空间，因此处处有 $q_t = p_t$。$\blacksquare$

<!--en:52f109a3-->
对于 OU 漂移以及各分量方差为正的高斯或高斯混合分布的分数，对 $[0,T]$ 中的 $t$ 其斜率有界，因此满足利普希茨假设。

<!--en:1dc37f5b-->
边缘分布一致，但路径截然不同。SDE 路径锯齿状抖动并彼此交叉；ODE 轨迹则光滑，且由唯一性保证，两条轨迹永不会在同时刻相交于同一点（:numref:`fig_mdl-dyn-diffusion-outward-flow` 中的图 (b)）。

<!--en:02bb7aee-->
该 ODE 还给出了似然计算公式。令 $q_t=p_t$，沿轨迹从 $0$ 到 $T$ 积分对数密度法则 :eqref:`eq_mdl-dyn-log-density-rule` 得

<!--en:ad9a3717-->
一个数据点的对数密度等于它在时刻 $T$ 的像点的对数密度（此时几乎是高斯分布，易于求值）加上沿途累积的体积扩张量。用学得的分数替换精确分数后，在求解器误差范围内，这就是由该向量场定义的*模型*的对数密度 :cite:`song2021score`。它是汇报扩散模型似然的两个标准指标之一，另一个则是变分下界（:numref:`sec_diffusion-design-space`）。

<!--en:5c5184eb-->
### SDE 与 ODE 边缘分布的对比

<!--en:b1e8732b-->
热流只是对单个高斯分布做拉伸。在混合分布上，上述命题面临更严峻的考验：密度会从双峰演变为单峰，而锯齿状的随机过程与光滑的确定性过程在每一时刻都必须给出相同的边缘分布。我们从同一批 $20{,}000$ 个 $p_0$ 样本出发释放两团粒子：一团用欧拉–丸山步遵循 SDE，另一团用 Heun 步和精确分数遵循概率流 ODE。作为标尺，我们计算每团点云与精确 $p_t$ 累积分布函数之间的单样本 Kolmogorov–Smirnov（KS）距离，即经验 CDF 与精确 CDF 的最大差距。对容量为 $n$ 的精确样本，该距离只有 $5\%$ 的概率超过 $1.36/\sqrt n$。查看输出前，不妨先猜猜哪团点云的 KS 距离在不同时刻之间变化更大。

<!--en:ea80f902-->
在大多数运行中，两团点云在三个时刻都落在 $0.0096$ 阈值带内，距离大约在 $0.003$ 到 $0.01$ 之间。略微超过阈值也不必惊讶：这是 $5\%$ 显著性阈值，精确样本平均每二十次也会越界一次。在 $t=0.25$ 时边缘分布仍为双峰，两张直方图都准确复现了双峰；到 $t=1$ 时已合并为单峰（合并时刻为 $0.78$，见练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`）。

<!--en:a737b9c2-->
现在揭晓猜测。ODE 的 KS 距离在三个时刻完全相同，精确到打印的每一位数字。这是因为将 $p_0$ 映到 $p_t$ 的严格递增映射会原封不动地搬运样本的经验 CDF，所以 ODE 点云保留了初始样本的 KS 距离，仅叠加极小的求解器误差。而 SDE 点云在每一步都被噪声重新洗牌，因此其 KS 距离不断涨落。

<!--en:3a916e91-->
## 时间反演

<!--en:72df63eb-->
前向 SDE 把数据变成噪声，而生成需要把这一过程倒放——从噪声回到数据。这听起来似乎不可能：热方程无法从任意终态密度反向求解，因为平滑过程已经抹去了无可恢复的细节。但我们并不是在反向解热方程。前向边缘分布族 $p_t$ 已经给定，我们只要求一个按逆序造访它们的随机或确定过程（:numref:`fig_mdl-dyn-forward-reverse`）；它的漂移将包含 $\nabla\log p_t$，正是后者携带了被抹去的细节。反向积分的概率流 ODE 就是这样一个过程。对 SDE 而言，答案不那么显而易见：反向过程仍然是一个扩散过程，而且其漂移携带的分数修正量是 ODE 的两倍。

<!--en:5d32bcbb-->
![贯穿混合分布 $p_0=\frac12\mathcal N(-2,0.25)+\frac12\mathcal N(2,0.25)$ 在 $\theta=1$、$g=\sqrt2$ 的 OU 过程下的前向边缘分布，在任意时刻均为精确解。本节的反向过程按从右到左的顺序造访这些相同的边缘分布。$t\approx0.78$ 处的平顶正是两峰合并之处。](../img/mdl-dyn-forward-reverse.svg)

<!--en:422b0f12-->
### 无穷小步长上的贝叶斯法则

<!--en:ce5f1f52-->
为了反转一小步，我们用贝叶斯法则追问粒子来自何方。在短区间 $\tau$ 上，前向步是欧拉–丸山高斯转移（:numref:`sec_mdl-euler-maruyama`）：

<!--en:d5d184dc-->
现在以终点 $\mathbf{x}_{t+\tau} = \mathbf{y}$ 为条件。贝叶斯法则给出可能起点的后验分布——即前向转移核按时刻 $t$ 的边缘分布重新加权：

<!--en:c7687878-->
一个起点是否可能，取决于它能否到达 $\mathbf y$ 以及它原本出现的概率有多大。取对数并将 $\log p_t(\mathbf{x})$ 在终点附近展开：$\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y}) \cdot \nabla \log p_t(\mathbf{y})$。步长 $\mathbf x-\mathbf y$ 的量级为 $\sqrt{\tau}$，因此略去的二次项是 $\tau$ 阶的，只在更高阶影响后验。在同阶精度下，我们也可以在 $\mathbf y$ 而非 $\mathbf x$ 处求值 $\mathbf f$，因为 $\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)$ 为 $\sqrt\tau$ 阶且乘以了 $\tau$。往高斯指数上加一个线性项，只会把均值平移“方差乘以斜率”，而保持方差不变（配方即可看出）。这里的指数是 $-\|\mathbf{x} - (\mathbf{y} - \mathbf{f}(\mathbf y,t)\,\tau)\|^2 / (2 g^2 \tau)$，方差为 $g^2\tau$，斜率为 $\nabla \log p_t(\mathbf{y})$，于是

<!--en:708e3d72-->
一步反向转移是一个具有相同方差 $g^2\tau$ 的高斯踢动，其漂移等于前向漂移减去完整的 $g^2$ 倍分数。边缘分布 $p_t$ 充当先验，把反向步拉向数据原本密度更高的地方。

<!--en:b2871f17-->
### 反向时间 SDE

<!--en:87065731-->
上面的单步计算是启发式的：它只展开到一阶，而且从近似转移核出发。:citet:`Anderson.1982` 证明它对整个连续过程给出的正是精确答案。我们直接陈述其定理而不作证明：扩散过程 $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ 的时间反演是**反向时间 SDE**（reverse-time SDE）：

<!--en:c01c2576-->
从 $t = T$ 反向积分至 $t = 0$。这里的 $\bar{\mathbf{W}}$ 是沿时间反向运行的布朗运动；在数值模拟中，它意味着每走一个反向步就注入一次独立的新高斯增量。从 $\mathbf{X}_T \sim p_T$ 出发，该过程在每个中间时刻都具有边缘分布 $p_t$，并在 $t=0$ 时精确输出数据分布。Anderson 定理刻画了整个反向过程的路径分布；下面我们只证明关于边缘分布的结论，而这正是采样所需要的部分。

<!--en:c3b9e5aa-->
把公式拆成离散步来看，它就是上一小节的计算。从 $t+\tau$ 退回 $t$ 对应 $dt=-\tau$，因此粒子移动 $-[\mathbf f-g^2\nabla\log p_t]\,\tau$ 再加上方差为 $g^2\tau$ 的踢动，正好是高斯分布 :eqref:`eq_mdl-dyn-reverse-step`。正向流逝的时钟更便于计算。在**反向时钟**（reversed clock）$\bar t=T-t$ 中，同一过程是一个普通的 SDE，漂移为 $-\mathbf f+g^2\,\nabla\log p_t$，噪声幅度仍为 $g$：漂移随时间方向反号，而噪声不在乎方向。

<!--en:8bee5a33-->
最简单的情形可以手算检验。取处于平稳态的 OU 过程，$p_t=\mathcal N(0,1)$（对所有 $t$），$\theta=1$、$g=\sqrt2$，分数为 $-x$。概率流速度为 $-x-\tfrac12\cdot2\cdot(-x)=0$：ODE 粒子静止不动，点云保持为 $\mathcal N(0,1)$。在反向时钟中，反向 SDE 的漂移为 $-f+g^2s_t=x-2x=-x$、噪声为 $\sqrt2$，正是同一个 OU 过程。平稳 OU 过程就是它自身的时间反演。

<!--en:7a1b6361-->
如果把 $g^2$ 换成 $\tfrac12g^2$，反向漂移就会变成 $x-x=0$，点云将像纯布朗运动一样不断散开而无法维持平稳。可见反向 SDE 必须带上完整的因子 $g^2$，即 ODE 修正量的两倍。下面的一族采样器将彻底阐明这个二倍因子。

<!--en:23970973-->
**命题（同一族过程，边缘分布不变）**。*在确定性孪生命题的假设下，再设 $\mathbf f$ 关于 $\mathbf x$ 利普希茨连续，记 $p_t$ 为前向 SDE 的边缘密度。对任意 $\lambda \ge 0$，噪声幅度为 $\lambda g$、漂移为*

<!--en:184f6410-->
*的反向时间 SDE 从 $p_T$ 出发时，在所有时刻都具有边缘分布 $p_t$。取 $\lambda = 1$ 即 Anderson 反向 SDE :eqref:`eq_mdl-dyn-reverse-sde`；取 $\lambda = 0$ 即概率流 ODE :eqref:`eq_mdl-dyn-pf-ode`。*

<!--en:c90b185e-->
采样器注入的噪声越大，所需的分数修正就越大。

<!--en:67a709fd-->
**证明**。在反向时钟 $\bar t = T - t$ 中工作，令 $q_{\bar t} = p_{T-\bar t}$ 为倒放的密度演化，于是 $\partial_{\bar t} q = -\partial_t p = \nabla \cdot (\mathbf{f} q) - \tfrac12 g^2 \Delta q$，其中 $\mathbf f$ 和 $g$ 在前向时刻 $T-\bar t$ 求值。反向时钟中的过程 $d\mathbf{Y} = \mathbf{b}'\,d\bar t + \lambda g\, d\mathbf{W}$ 满足自己的福克–普朗克方程 $\partial_{\bar t} q = -\nabla \cdot (q\, \mathbf{b}') + \tfrac{\lambda^2}{2} g^2 \Delta q$。要使二者一致，需要

<!--en:b2df838d-->
其中*两个*拉普拉斯项都用 :eqref:`eq_mdl-dyn-diffusion-as-transport` 转成了输运形式。取 $\mathbf{b}' = -\mathbf{f} + \tfrac{1+\lambda^2}{2} g^2 \nabla \log q$ 即可使上式成立。反向时钟中的漂移 $\mathbf b'$ 对应前向时间中的漂移 $-\mathbf b'$，从而得到 :eqref:`eq_mdl-dyn-reverse-family`。最后一步是从相同的演化方程与相同的初值 $q_0 = p_T$ 推出相同的边缘分布，这需要解的唯一性。当 $\lambda = 0$ 时，这正是确定性孪生中沿特征线的论证；当 $\lambda > 0$ 时，这依赖 :eqref:`eq_mdl-dyn-fokker-planck` 后陈述而未证的唯一性（当 $\mathbf f$ 与 $\mathbf u_t$ 均利普希茨时，$\mathbf b'$ 也利普希茨，因此适用）。$\blacksquare$

<!--en:e2b67213-->
这一证明也解释了二倍因子的由来。带噪声 $\lambda g$ 的反向过程自身也在抹平密度，因此它的漂移必须同时抵消两次抹平：第一个 $\tfrac12 g^2 \nabla \log p_t$ 抵消前向过程的抹平（这也是不注入噪声的概率流 ODE 的全部修正）；额外的 $\tfrac{\lambda^2}2 g^2 \nabla \log p_t$ 则补偿反向过程自身噪声造成的抹平。Anderson 的 $\lambda = 1$ 正好包含这两半。不过，边缘分布并不能唯一决定漂移：任何具有相同边缘分布的其他漂移都与 $\mathbf b'$ 相差一个满足 $\nabla\cdot(q\mathbf w)=0$ 的向量场 $\mathbf w$，练习 :exref:`ex_mdl-fokker-planck-probability-flow-divergence-free` 构造了这样的向量场。

<!--en:83b394fb-->
这种自由度有什么用？噪声能让采样器“遗忘”误差。无论是起点略微偏离 $p_T$，还是前几步积累了误差，ODE 都会把分布误差原封不动地带到 $t=0$，因为它的映射是双射，什么也不会丢掉。而 SDE 的噪声会冲刷掉一部分误差（练习 :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch` 对这两条结论作了精确分析）。代价则是分数项系数更大，而且较长的含噪步长本身也会引入误差。扩散模型采样器正是基于这一权衡选择 $\lambda$（:numref:`sec_diffusion-samplers`）。无论作何选择，采样器需要的都是同一个向量场 $\nabla\log p_t$，因此学得一个分数估计就足以服务整个采样器族。

<!--en:18047dc2-->
:numref:`fig_mdl-dyn-lambda-family` 在贯穿混合分布上展示了三个 $\lambda$ 值。确定性轨迹在 $\bar t\approx2.2$（即前向时刻 $0.78$，边缘分布不再双峰之处）附近分叉奔向两个峰。

<!--en:41ac9ef8-->
![使用贯穿混合分布的精确分数、从 $t=T$ 的相同四个起点出发的反向时间轨迹，漂移为 $\mathbf{f} - \tfrac{1+\lambda^2}{2} g^2 \nabla \log p_t$、噪声为 $\lambda g$。概率流 ODE（$\lambda = 0$）是确定性的；$\lambda = 0.5$ 与 Anderson 反向 SDE（$\lambda = 1$）注入噪声并配备更大的分数修正。右侧 $t=0$ 处各 $20{,}000$ 个粒子的三张直方图均与数据密度 $p_0$ 吻合。](../img/mdl-dyn-lambda-family.svg)

<!--en:c519badb-->
### 反向时间采样

<!--en:94cdf334-->
现在我们用精确分数代替训练好的网络来真正生成数据。在这次实验中，我们刻意把数据设为不对称的：两峰的位置和宽度不变，但五分之四的概率质量放在左边，即 $p_0=0.8\,\mathcal N(-2,0.25)+0.2\,\mathcal N(2,0.25)$。从对称噪声出发的采样器不仅要找对两峰的位置，还必须还原正确的比例——这是一个可能失败的考验。

<!--en:1574b215-->
我们从 $\mathcal{N}(0, 1)$ 抽取 $20{,}000$ 个点作为 $T = 3$ 处 $p_T$ 的替身，并在反向时钟中用欧拉–丸山步将 Anderson 反向 SDE 积分至 $t = 0$。代码单元先测量 $p_T$ 与 $\mathcal N(0,1)$ 之间的差距，再将生成的样本与数据对比：原点左侧的概率质量、两峰的均值与宽度，以及与 $p_0$ 的 KS 距离（并与同容量精确样本的 KS 距离并列）。

<!--en:37c994ca-->
采样器成功复原了数据。两个峰的位置落在 $\pm2$ 约 $0.02$ 以内，宽度接近 $0.5$，而且落在左侧的粒子比例精确到百分之一以内（五分之四）。最值得深究的是最后一个数字。出发时有一半粒子在原点右侧，而且采样器里除了分数之外，没有任何地方提到过混合权重。那么分数究竟把权重藏在了哪里？不在 $t=0$ 附近：那里凡是密度不可忽略之处，:eqref:`eq_mdl-dyn-mixture-score` 中的后验权重非 $0$ 即 $1$，分数只是两根弹簧 $-(x\pm2)/0.25$ 之一，与权重毫无关系——这正是 :numref:`sec_mdl-fisher-divergence` 发现的分数对遥远峰权重的“盲区”。也不在 $t=3$ 处：那里两个分量几乎重合为同一个高斯分布，左分量的后验权重在各处都接近 $0.8$，但两根弹簧本身也几乎重合——对分量均值 $\mp m_t$ 和方差 $v_t$，两根弹簧相差 $2m_t/v_t$，在 $t=3$ 时只有 $0.2$，而 $t=0$ 时是 $16$。以 $0.8$ 和 $0.2$ 对两根几乎相同的弹簧取加权平均，只会带来一股微弱的向左推力，并不能决定粒子归属哪个峰。

<!--en:f53b09bb-->
权重真正起作用是在中间时刻——两峰彼此分离之际。两个分量具有相等后验权重的分界点在 $x^*_t=v_t\ln(0.8/0.2)/(2m_t)$。位于该点左侧的粒子更可能来自左分量，在反向过程中也更可能落回左侧。在 $t=3$ 时，这一分水岭远在 $x^*\approx7$，处于所有粒子的右侧。到 $t=1$ 时它收缩至 $0.85$，因此位于 $x=+0.5$ 的粒子仍更可能被送往左峰。到 $t=0$ 时它落在山谷中的 $0.09$ 处，而此时山谷早已空无一物。高噪声时权重遍布各处却决定不了归属；低噪声时它本可以决定归属，但分界线上已没有粒子。

<!--en:612bbd4c-->
出发分布并不完全精确，但这几乎没有影响。权重不相等时，$p_T$ 并未彻底忘掉数据：它的均值是 $-1.2\,e^{-3}\approx-0.06$，第一行输出显示它与 $\mathcal N(0,1)$ 的最大密度差达 $0.0145$（相对于 $0.40$ 的峰值）。反向 SDE 的噪声冲刷掉了大部分失配：左峰质量仅损失约 $0.002$，小于打印比例的二项抽样噪声 $0.003$。而什么也不遗忘的概率流 ODE，其损失会大出数倍（练习 :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`）。

<!--en:39077580-->
采样器并非精确无误，但 KS 距离一行最多只是给出了微弱暗示。两个距离都在 $0.0096$ 阈值带的量级上。采样器的距离通常略大，大约每六次运行会越过阈值一次，而精确样本每二十次越界一次。单凭一次这个规模的运行，无法将这样的采样器与精确采样区分开。除了起点失配外，还有第二个误差来源——离散化。欧拉–丸山法只有一阶弱收敛（:numref:`sec_mdl-euler-maruyama`），因此输出带有与步长成正比的偏差。偏差藏在峰宽里，但单次运行测不出来：由 $M$ 个样本估计标准差的蒙特卡洛误差为标准差除以 $\sqrt{2M}$，对含 $16{,}000$ 个样本的左峰约 $0.003$，对含 $4{,}000$ 个样本的右峰约 $0.006$。

<!--en:e4f1abe9-->
不用采样也能单独分离出这一偏差。对单个高斯数据 $\mathcal N(2,0.25)$（即单独的右峰），边缘分布是高斯分布 $\mathcal N(m_t,v_t)$，分数为 $-(x-m_t)/v_t$，因此每一步反向更新都关于 $x$ 仿射，采样器状态的均值 $m$ 和方差 $V$ 满足精确递推。记反向漂移斜率为 $\kappa_t=\theta-g^2/v_t$，递推写作 $m\leftarrow m+\Delta t\,(\kappa_tm+g^2m_t/v_t)$ 与 $V\leftarrow(1+\kappa_t\Delta t)^2V+g^2\Delta t$。从精确的 $p_T$ 出发，该递推不含任何其他误差，只有离散化误差。下面的代码单元在 $300$ 到 $2{,}400$ 步的均匀网格上求值，随后用两种方式分配 $1{,}500$ 步：一种均匀分配，另一种把其中 $1{,}000$ 步集中在 $t\le0.5$。

<!--en:b707ca9a-->
在前四组均匀网格上，宽度超出 $0.5$ 的偏差依次为 $0.0096$、$0.0047$、$0.0024$ 和 $0.0012$：步长减半，偏差恰好减半，完全符合一阶偏差规律。在 $600$ 步（也就是前面采样实验所用的网格）上，偏差为 $0.005$。这正好是前面打印峰宽的预期超额量，而它与蒙特卡洛误差同量级：单次采样实验分辨不出它，但精确递推可以。

<!--en:77f9f8fc-->
最后两行回答了步数应该花在哪里。把 $1{,}500$ 步均匀铺开，只消除了 $600$ 步偏差的十分之六。而仅在 $t\le0.5$ 区间将步长加密十倍（总步数同样是 $1{,}500$），却消除了近十分之九的偏差。加密十倍会把加密区间贡献的偏差除以十，因此偏差从 $0.0047$ 骤降至 $0.0006$ 说明：输出偏差几乎全部来自 $t\le0.5$——即反向运行的最后六分之一时段。

<!--en:b0e28ba9-->
这背后有两个因素叠加。其一，反向漂移在那里最为陡峭：$t=0$ 处的斜率为 $\theta-g^2/v_0=1-8=-7$，而在 $t=T$ 附近只有 $-1$，因此每一步的误差都更大。其二，反向运行早期产生的误差会被之后每一步的递推因子 $(1+\kappa_t\Delta t)^2<1$ 不断收缩，而最后几步产生的误差则会原封不动地进入最终输出。对更窄的数据，斜率 $\theta-g^2/v_0$ 会无界增大，步长随之撞上 :numref:`sec_mdl-stiffness-implicit` 中的稳定性上限（这里我们还远未触及它）。练习 :exref:`ex_mdl-fokker-planck-probability-flow-step-placement` 分别测量这两种效应，并寻找最优步长布置。

<!--en:069819aa-->
以上所有实验都建立在我们能手写出精确分数的前提之上。数据只是一个双分量混合，剩下的唯一误差不过是欧拉–丸山偏差以及 $p_T$ 与 $\mathcal N(0,1)$ 的微小差距。真实数据没有这样的公式，直接从福克–普朗克方程求解 $p_t$ 也绝无可能：每个坐标轴取 $100$ 个网格单元，在高维中就有 $100^d$ 个未知数，而 $d$ 是像素总数。分数必须通过学习得到（:numref:`sec_mdl-score-matching-diffusion-flow`）。对图像而言，我们手头只有来自 $p_0$ 的样本，别无他物。

<!--en:30ac03ff-->
## 小结

<!--en:a280bae1-->
SDE $d\mathbf X=\mathbf f\,dt+g\,d\mathbf W$ 的密度遵循福克–普朗克方程 $\partial_tp=-\nabla\cdot(\mathbf fp)+\tfrac12g^2\Delta p$：漂移项输运密度，噪声项抹平密度。由于 $\nabla p=p\nabla\log p$，抹平项本身就是速度为 $-\tfrac12g^2\nabla\log p$ 的输运，因此同一密度也由一个常微分方程推动——即概率流 ODE $\dot{\mathbf x}=\mathbf f-\tfrac12g^2\nabla\log p_t$。该 ODE 在每一时刻都与 SDE 具有相同的边缘分布、光滑且永不相交的轨迹，以及可计算的似然。同一族密度还可以按逆序造访，对应噪声为 $\lambda g$、漂移为 $\mathbf f-\tfrac{1+\lambda^2}2g^2\nabla\log p_t$ 的过程族。其中一半分数修正用于抵消前向抹平，其余部分用于补偿采样器自身注入的噪声，这正是 Anderson 反向 SDE（$\lambda=1$）携带的修正量是 ODE（$\lambda=0$）两倍的原因。我们在福克–普朗克方程解唯一的前提下证明了边缘分布的一致性，并引用了 Anderson 关于整个过程的定理。在精确分数驱动下，反向 SDE 将对称噪声还原成了权重为 $0.8$ 与 $0.2$ 的双峰混合，峰位与比例均准确无误；其中比例是在中等噪声阶段两峰分离时决定的。在所有这些采样器中，唯一的未知量就是分数 $\nabla\log p_t$。

<!--en:2294243a-->
## 练习

<!--en:4f5c5338-->
1. **作为邻域平均的拉普拉斯算子**。如 :numref:`sec_mdl-dyn-vector-calculus` 所述，光滑函数 $\psi$ 在以 $\mathbf{x}$ 为心、半径为 $r$ 的球面上的均值等于 $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$。
    1. 设 $\mathbf{e}$ 在 $\mathbb{R}^d$ 的单位球面上均匀分布。由对称性证明 $\mathbb{E}[e_i] = 0$、$\mathbb{E}[e_i e_j] = \delta_{ij}/d$ 以及 $\mathbb{E}[e_i e_j e_k] = 0$。将这些矩代入 $\psi(\mathbf{x} + r\mathbf{e})$ 的泰勒展开式以证明上述平均公式。为何没有出现 $r^3$ 项？
    1. 在一维中，球面即两点 $x \pm \delta$。证明用中心差分 $(p_{i+1} - 2p_i + p_{i-1})/\delta^2$ 替换 $\partial_{xx} p$ 后，热方程 $\partial_t p = D\,\partial_{xx} p$ 的一步前向欧拉更新将每个新值 $p_i$ 设为 $p_{i-1}$、$p_i$ 和 $p_{i+1}$ 的加权组合，且权重之和为一。求出使三个权重全部非负的最大步长 $\Delta t$。为何此时该迭代绝不会产生新的极大值？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`

<!--en:f1cd7307-->
1. **由弱形式推导矩方程**。演化律 :eqref:`eq_mdl-dyn-expectation-evolution` 是针对在有界集外为零的检验函数推导的。假定它对多项式 $\phi$ 同样成立（本节密度的高斯尾可保证这一点）。
    1. 对一维 OU 过程，分别代入 $\phi(x) = x$ 与 $\phi(x) = x^2$，推导出 $X_t$ 的均值 $m(t)$ 与方差 $v(t)$ 所满足的 ODE。证明无论初始分布 $p_0$ 是否为高斯分布，它们都正是矩 ODE :eqref:`eq_mdl-dyn-moment-odes`。计算时刻 $t$ 双峰混合分布的均值与方差，并与 `mixture_params` 对照检验。
    1. 对 $\mathbb{R}^d$ 中常矩阵 $\mathbf A$ 的线性 SDE $d\mathbf{X} = \mathbf A\mathbf{X}\,dt + g\,d\mathbf{W}$，取 $\phi(\mathbf{x}) = x_i$ 和 $\phi(\mathbf{x}) = x_i x_j$，证明均值与协方差满足 $\dot{\mathbf{m}} = \mathbf A\mathbf{m}$ 和 $\dot{\boldsymbol\Sigma} = \mathbf A\boldsymbol\Sigma + \boldsymbol\Sigma\mathbf A^\top + g^2 \mathbf I$。平稳协方差必须满足哪个矩阵方程？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`

<!--en:aeb683b2-->
1. **由零概率流密度求平稳密度**。
    1. 在 OU 福克–普朗克方程 $0 = \theta\,\partial_x(x p) + \tfrac12 g^2 \partial_{xx} p$ 中令 $\partial_t p = 0$。关于 $x$ 积分一次，由无穷远处的衰减论证积分常数（即概率流密度 :eqref:`eq_mdl-dyn-probability-current` 的相反数）为零。求解所得一阶 ODE，在不预先假定高斯形式的情况下证明 $p_\infty = \mathcal{N}(0, g^2/(2\theta))$。
    1. 对常数 $g$ 和一般漂移 $f(x)$ 重复上述论证，用满足 $f = -U'$ 的势函数 $U$ 表示 $p_\infty$。反之，给定密度 $p \propto e^{-E(x)}$，求出使 $p$ 平稳的漂移，并用 $p$ 的分数表示它。
    1. 将结果应用于 $g = \sqrt{2}$ 的双势阱漂移 $f(x) = x - x^3$，求出 $p_\infty$ 的峰位。对不稳定漂移 $f(x) = \theta x$（$\theta > 0$）会出现什么问题？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-stationary-density`

<!--en:7e2ec036-->
1. **峰合并**。考虑分数为 :eqref:`eq_mdl-dyn-tanh-score` 的对称双分量混合分布。
    1. 从后验权重公式（:eqref:`eq_mdl-dyn-mixture-score`）推导出 :eqref:`eq_mdl-dyn-tanh-score`。
    1. 证明当 $\mu^2 > v_0$ 时分数有三个零点，而当 $\mu^2 \le v_0$ 时只有唯一零点 $x = 0$。判别每个零点是密度的局部极大值还是局部极小值。（提示：$0$ 处的斜率为 $(\mu^2-v_0)/v_0^2$。）
    1. 在 OU 过程下混合分布保持对称，分量均值为 $\pm\mu e^{-\theta t}$，分量方差由 `mixture_params` 给出。针对本节参数 $\mu = 2$、$v_0 = 0.25$、$\theta = 1$ 与 $g = \sqrt{2}$，求出 $p_t$ 不再双峰的时刻 $t^*$。
    1. 时刻 $t^*$ 的变化对于从噪声出发的反向时间采样器意味着什么？（:citet:`Biroli.Bonnaire.deBortoli.ea.2024` 分析了这种对称破缺的高维对应现象，并称之为物种分化（speciation）。）
   :exlabel:`ex_mdl-fokker-planck-probability-flow-mode-merging`

<!--en:710a6b8a-->
1. [code] **状态依赖噪声**。● 对带矩阵噪声的 SDE $d\mathbf X=\mathbf f\,dt+\mathbf G(\mathbf X,t)\,d\mathbf W$，记 $\mathbf a=\mathbf G\mathbf G^\top$。此时伊藤修正为 $\tfrac12\sum_{ij}a_{ij}\,\partial_i\partial_j\phi$，经两次分部积分 $\int p\,a_{ij}\,\partial_i\partial_j\phi=\int\phi\,\partial_i\partial_j(a_{ij}p)$ 得 $\partial_tp=-\nabla\cdot\mathbf j$，其中概率流密度为

   $$
   j_i=f_i\,p-\tfrac12\sum_k\partial_k(a_{ik}\,p)
   $$

   两边除以 $p$ 得概率流速度

   $$
   \mathbf u=\mathbf f-\tfrac12\,\mathbf a\,\nabla\log p-\tfrac12\,\nabla\cdot\mathbf a,
   \qquad(\nabla\cdot\mathbf a)_i=\sum_k\partial_ka_{ik}.
   $$

   常矩阵只是把分数项中的 $g^2$ 替换为 $\mathbf a$；而状态依赖的 $\mathbf a$ 多出了最后一项。现考虑周期边界圆周 $[0, 1)$ 上无漂移、光滑正函数 $g$ 的 SDE $dX = g(X)\,dW$。
    1. 将上述矩阵概率流密度与一般速度特化到该 SDE。证明平稳密度具有常概率流密度，周期性迫使该常数为零，并求出 $p_\infty$。
    1. 若将 :eqref:`eq_mdl-dyn-fokker-planck` 中的常数 $g^2$ 直接换成 $g(x)^2$，会得到偏微分方程 $\partial_t p = \tfrac12 g(x)^2\,\partial_{xx} p$。该方程预测的平稳密度是什么？
    1. 以欧拉–丸山法、$g(x) = 1 + \tfrac12 \sin(2\pi x)$ 与 $\Delta t = 10^{-3}$ 从均匀分布出发模拟 $50{,}000$ 个粒子到 $t = 2$（位置按模 $1$ 卷绕）。将直方图与上述两种预测比较。粒子聚集在何处，为什么？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise`

<!--en:1d1bfa73-->
1. [code] **网格上的福克–普朗克方程**。● 将 $[-6, 6]$ 划分为 $N$ 个宽为 $\delta = 12/N$、中心在 $x_i$ 的网格单元，令 $p_i(t)$ 近似单元 $i$ 内的密度。OU 方程的守恒离散化为每个内部界面 $x_{i+1/2}$ 赋予流密度

   $$j_{i+1/2} = f(x_{i+1/2})\,\frac{p_i + p_{i+1}}{2} - \frac{g^2}{2}\,\frac{p_{i+1} - p_i}{\delta},$$

   令两个外边界的流密度为零，并按 $\dot{p}_i = -(j_{i+1/2} - j_{i-1/2})/\delta$ 演化。这是一个线性系统 $\dot{\mathbf{p}} = \mathbf F\mathbf{p}$。
    1. 证明对任意 $\mathbf{p}$，$\sum_i p_i\,\delta$ 守恒（即散度定理 :eqref:`eq_mdl-dyn-divergence-theorem` 的离散对应），并指出零外边界流密度施加了 :numref:`sec_mdl-continuity-equation` 中的哪种边界条件。
    1. 对 $\theta = 1$、$g = \sqrt{2}$ 与 $\delta = 0.05$ 构造 $\mathbf F$。从网格中心上的双峰混合 `p_t(x, 0.0)` 出发，分别用步长 $\Delta t = 10^{-3}$ 的前向欧拉法与步长 $\Delta t = 10^{-2}$ 的后向欧拉法（每步一次 `np.linalg.solve`）积分至 $t = 0.5$，并与 `p_t(x, 0.5)` 比较。
    1. 从 $10^{-3}$ 起增大前向欧拉步长，找出在运行至 $t = 5$（足以让舍入误差激发的不稳定模态增长）时仍保持稳定的最大步长。通过 :numref:`sec_mdl-stiffness-implicit` 中的界 $\Delta t < 2/\nu$，将该步长与 $\mathbf F$ 的最负特征值 $-\nu$ 联系起来。当 $\delta$ 减半时该上限如何变化？将其与练习 :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`b 中的条件比较。
    1. 在 $d$ 维中每轴取 $100$ 个单元的网格共有 $100^d$ 个未知数。对 $d = 2$ 与 $d = 784$（一张 $28 \times 28$ 图像的像素数）计算该数目。这对扩散模型如何使用福克–普朗克方程意味着什么？

   *改编自 :citet:`Sarkka.Solin.2019`，练习 5.3。*
   :exlabel:`ex_mdl-fokker-planck-probability-flow-grid`

<!--en:f4321fd8-->
1. **无散速度场**。● 设 $\mathbf R$ 为常反对称 $d \times d$ 矩阵。
    1. 证明对一切光滑正密度 $p$，有 $\nabla \cdot (p\,\mathbf R\nabla \log p) = 0$。由此推出对任意 $\beta \in \mathbb{R}$，ODE $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) + \beta \mathbf R \nabla \log p_t(\mathbf{x})$（$\mathbf{u}_t$ 由 :eqref:`eq_mdl-dyn-pf-velocity` 给出）与概率流 ODE 具有相同的边缘分布。
    1. 取二维平稳 OU 过程，对所有 $t$ 均有 $p_t = \mathcal{N}(\mathbf{0}, \frac{g^2}{2\theta} \mathbf I)$ 及 $\mathbf R = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$。证明概率流速度为零，并描述修正后 ODE 的轨迹。
    1. 现将旋转直接放进 SDE 本身：$\mathbb{R}^2$ 中的 $d\mathbf{X} = (-\theta \mathbf I + \beta \mathbf R)\mathbf{X}\,dt + g\,d\mathbf{W}$。利用练习 :exref:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`b 的协方差方程证明对任意 $\beta$，$\frac{g^2}{2\theta} \mathbf I$ 都是平稳协方差，因此该 SDE 与 (b) 具有相同的平稳密度。计算其平稳概率流密度（即该 SDE 的 :eqref:`eq_mdl-dyn-probability-current`）。为何练习 :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density`a 中迫使平稳概率流密度为零的论证在二维中失效了？
    1. 设 $\mathbf{f} = -\nabla U$，从而 $\mathbf{u}_t$ 是梯度场。在所有使 $p_t$ 满足连续性方程（:eqref:`eq_mdl-dyn-continuity`）的速度场 $\mathbf{w}$ 中，证明 $\mathbf{u}_t$ 具有最小的动能 $\mathbb{E}_{p_t}\|\mathbf{w}\|^2$。Benamou–Brenier 提法 :cite:`Benamou.Brenier.2000` 同时在路径 $p_t$ 上最小化同一能量。
   :exlabel:`ex_mdl-fokker-planck-probability-flow-divergence-free`

<!--en:00cec83e-->
1. **精确高斯反向步**。● 设 $p_t = \mathcal{N}(m_t, v_t)$ 为高斯 OU 边缘分布。在步长 $\tau$ 上，由转移核 :eqref:`eq_mdl-dyn-ou-marginal`，精确前向转移为 $X_{t+\tau} \mid X_t = x \sim \mathcal{N}(\alpha_\tau x, \sigma_\tau^2)$，其中 $\alpha_\tau = e^{-\theta\tau}$、$\sigma_\tau^2 = \frac{g^2}{2\theta}(1 - e^{-2\theta\tau})$。
    1. 利用高斯条件分布证明

       $$X_t \mid X_{t+\tau} = y \;\sim\; \mathcal{N}\!\left(\frac{\sigma_\tau^2\, m_t + \alpha_\tau v_t\, y}{v_{t+\tau}},\; \frac{\sigma_\tau^2\, v_t}{v_{t+\tau}}\right).$$

       其中 $v_{t+\tau} = \alpha_\tau^2 v_t + \sigma_\tau^2$ 是时刻 $t + \tau$ 的边缘方差。
    1. 将均值与方差按 $\tau$ 展开到一阶，恢复反向步 :eqref:`eq_mdl-dyn-reverse-step`，包括分数前的完整因子 $g^2$。
   :exlabel:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`

<!--en:6e3a5872-->
1. [code] **步长布置**。● 函数 `em_reverse_width` 对任意时间网格返回反向欧拉–丸山法在数据 $\mathcal N(2, 0.25)$ 上的精确输出宽度。正文比较了两组 $1{,}500$ 步的网格。
    1. 从 $600$ 步均匀网格出发，仅在 $t \le c$（$c \in \{0.1, 0.25, 0.5, 1, 2\}$）上将步长加密十倍。记录步数与宽度超额偏差。加密十倍会把加密段贡献的偏差除以十；借此计算 $t \le c$ 上的步贡献了 $600$ 步总偏差的多大比例。在 $t \le 0.1$ 上增加多少步，就能抵得上正文中额外均匀增加的 $900$ 步？正文指出了这些步占主导的两大原因，请在均匀网格上分别测量它们：对离开 $t \in \{0.1, 0.5, 3\}$ 的那一步，计算从精确 $v_t$ 出发所引入的 $V$ 误差，以及后续各步在到达 $t = 0$ 之前将该误差乘上的收缩因子。
    1. 在 $N = 1{,}500$ 步预算下，尝试幂律网格 $t_i = T\,(i/N)^\rho$（$\rho \in \{1, 1.5, 2, 3, 4, 6\}$）。哪个 $\rho$ 给出最小的超额偏差？为何过大的 $\rho$ 反而变差？
    1. 在平方网格 $\rho = 2$ 上，偏差是否仍关于 $1/N$ 为一阶？用 $N = 750$、$1{,}500$ 与 $3{,}000$ 检验。非均匀网格改变的是收敛阶还是常数？
    1. 对更窄的数据 $v_0 = 0.01$（此时 $t = 0$ 处反向漂移斜率为 $1 - 2/0.01 = -199$）重复 (b)，并将各超额偏差与目标宽度 $0.1$ 比较。最优 $\rho$ 如何移动？这对在某些方向上方差很小的数据有何启示？（:numref:`sec_diffusion-samplers` 用噪声水平上的幂律网格将图像采样器的步数集中在低噪声端。）
   :exlabel:`ex_mdl-fokker-planck-probability-flow-step-placement`

<!--en:fffb6fde-->
1. [extended] **先验失配：ODE 对比 SDE**。●● 采样器从参考分布 $q_T = \mathcal{N}(0, 1)$ 而非精确 $p_T$ 出发。本项目比较反向 SDE 与反向概率流 ODE 如何将这种失配传递到 $t = 0$。使用 :numref:`sec_mdl-time-reversal` 反向采样器中的不等权重 $w=(0.8, 0.2)$，使 $p_T$ 在较小 $T$ 时明显偏离 $q_T$：将 `**uneven` 传给 `p_t`、`score_t`、`mixture_cdf` 和 `sample_p0`，并将 `score=lambda x, t: score_t(x, t, **uneven)` 传给 `pf_velocity`。
    1. 如正文那样运行 Anderson 反向 SDE，并以 Heun 步运行反向概率流 ODE，均从 $q_T$ 出发，取 $T \in \{0.25, 0.5, 1, 2, 3\}$、步长 $\Delta t = 0.005$。记录 $x < 0$ 的样本比例（目标为 $0.8$）。$T = 3$ 时的 SDE 即为正文运行。
    1. Anderson 定理对整个过程成立：从 $X_T = y$ 出发，反向 SDE 生成 $X_0 \sim p(x_0 \mid x_T = y)$。利用这一点将 SDE 的左峰质量预测为 $p_T$ 的后验权重（:eqref:`eq_mdl-dyn-mixture-score`）关于 $y \sim q_T$ 的期望。对 ODE，利用其从 $x_T$ 到 $x_0$ 的映射严格递增且将 $p_T$ 映到 $p_0$，由标准正态 CDF 以及 $p_T$、$p_0$ 的 CDF 预测左峰质量。用数值求积计算两种预测，并与实测值对比。
    1. 记 $q_0$ 为采样器输出的分布律。利用 :numref:`sec_mdl-tv-pinsker` 中的数据处理不等式证明：ODE 输出满足 $D_{\textrm{KL}}(q_0 \| p_0) = D_{\textrm{KL}}(q_T \| p_T)$，而 SDE 输出满足 $D_{\textrm{KL}}(q_0 \| p_0) \le D_{\textrm{KL}}(q_T \| p_T)$。
    1. 对每个 $T$ 用数值求积计算 $D_{\textrm{KL}}(q_T \| p_T)$ 与 SDE 的 $D_{\textrm{KL}}(q_0 \| p_0)$。后验 $p(x_0 \mid x_T = y)$ 是一个双分量高斯混合，其各分量由练习 :exref:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`a 给出，因此 $q_0$ 是关于 $y$ 的一维积分。在 $T = 1$ 时，SDE 将失配缩小了多少倍？
    1. 在 $T = 1$ 处对采样器族 :eqref:`eq_mdl-dyn-reverse-family`（$\lambda \in \{0, 0.5, 1, 2\}$）重复 (a) 的测量。当前向时间范围 $T$ 必须很短时，你会选用哪种采样器？在固定步长下，是什么限制了 $\lambda$ 能取多大？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`

<!--en:2c61b585-->
[讨论](https://d2l.discourse.group/t/36839)

<!--en:1a871a8c-->
福克–普朗克方程、反向 SDE 与概率流<br>**边缘密度 PDE · 分数函数 · 扩散即输运 · 概率流 ODE · Anderson 时间反演**

<!--en:f650b20c-->
::: {.slide title="100,000 条随机路径画出完全相同的直方图"}

<!--en:e02fdbdc-->
[研究动机]{.kicker}

<!--en:bbe0f240-->
在 Ornstein–Uhlenbeck SDE $dX = -X\,dt + \sqrt{2}\,dW$ 下，每条粒子路径都不可预测。然而从 $x_0 = 2$ 释放 $100{,}000$ 个粒子，每次运行都会得到完全相同的钟形直方图 $\mathcal{N}(2e^{-t}, 1 - e^{-2t})$：

<!--en:6d088baf-->
**从随机路径到确定性密度**：究竟是哪个偏微分方程推动了 SDE 点云的边缘密度 $p_t(\mathbf{x})$，我们又该如何让这一密度演化从噪声反向回到数据？

<!--en:574bcf43-->
::: {.slide title="向量微积分：散度、拉普拉斯算子与分部积分"}

<!--en:b6b1294c-->
[数学预备知识]{.kicker}

<!--en:b9624fe0-->
把针对粒子期望的伊藤引理转化为关于 $p_t(\mathbf{x})$ 的偏微分方程，依赖三个多元算子：

<!--en:66198edd-->
- **散度（$\nabla \cdot \mathbf{u} = \sum_{i=1}^d \partial_i u_i$）**：单位体积的净流出率（$\nabla\cdot(x_1, x_2) = 2$；纯旋转 $\nabla\cdot(-x_2, x_1) = 0$）。由**散度定理**，$\int_\Omega \nabla\cdot\mathbf{u}\,d\mathbf{x} = \oint_{\partial\Omega} \mathbf{u}\cdot\mathbf{n}\,dS$。

<!--en:b59cbca8-->
- **拉普拉斯算子（$\Delta \psi = \nabla \cdot \nabla \psi = \sum_{i=1}^d \partial_i^2 \psi$）**：度量 $\psi(\mathbf{x})$ 低于其局部球面均值的程度（$\bar{\psi}_r(\mathbf{x}) - \psi(\mathbf{x}) \approx \frac{r^2}{2d}\Delta\psi(\mathbf{x})$）。

<!--en:56eb066a-->
- **分部积分**：对在无穷远处衰减的场，挪动 $\nabla\cdot$ 反号一次，挪动 $\Delta$ 反号两次：
  $$\int \psi\,(\nabla\cdot\mathbf{u})\,d\mathbf{x} = -\int \nabla\psi \cdot \mathbf{u}\,d\mathbf{x}, \quad \int \psi\,\Delta p\,d\mathbf{x} = \int p\,\Delta\psi\,d\mathbf{x}$$

<!--en:cf59c634-->
::: {.slide title="推导福克–普朗克方程（一）：鼓包期望的演化"}

<!--en:fbb3dd92-->
[弱形式推导]{.kicker}

<!--en:42d389d2-->
锯齿状的 SDE 路径 $\mathbf{X}_t$ 对时间不可微，但任意光滑紧支检验函数（“鼓包”）$\phi: \mathbb{R}^d \to \mathbb{R}$ 的期望 $\mathbb{E}[\phi(\mathbf{X}_t)]$ 对时间可微：

<!--en:c541b8d2-->
1. **应用多维伊藤引理**：沿 $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$，$(dW)^2 = dt$ 修正引入 $\frac{1}{2}g(t)^2\Delta\phi$：
   $$d\phi(\mathbf{X}_t) = \left(\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right)dt + g(t)\,\nabla\phi(\mathbf{X}_t) \cdot d\mathbf{W}_t$$

<!--en:e5d90590-->
2. **对所有路径取期望**：由于伊藤积分均值为零（$\mathbb{E}[\int g\nabla\phi \cdot d\mathbf{W}] = 0$），随机项彻底消失：
   $$\frac{d}{dt}\mathbb{E}\!\left[\phi(\mathbf{X}_t)\right] = \mathbb{E}\!\left[\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right]$$

<!--en:0e60aa0e-->
::: {.slide title="推导福克–普朗克方程（二）：分部积分"}

<!--en:4fd84fb0-->
[密度 PDE]{.kicker}

<!--en:ab315503-->
通过分部积分把导数从检验鼓包 $\phi(\mathbf{x})$ 挪到 $p_t(\mathbf{x})$ 上，即得**福克–普朗克 PDE**：

<!--en:6e5180dc-->
- **两个竞争算子**：一阶**平流** $-\nabla\cdot(\mathbf{f}p_t)$ 沿漂移 $\mathbf{f}$ 输运质量，而二阶**扩散** $\tfrac12 g^2\Delta p_t$ 将峰顶抹平填向谷底。

<!--en:6d56de9e-->
::: {.slide title="平流 vs. 扩散与热方程"}

<!--en:9a713599-->
[物理解读]{.kicker}

<!--en:66024b42-->
$\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ 右端的两个算子以互补的方式重塑概率云：

<!--en:118e9e58-->
- **平流（$-\nabla\cdot(\mathbf{f}p_t)$）**：一阶确定性漂移输运。凡是向量场 $\mathbf{f}$ 搬入小盒子的质量多于搬出之处，密度就增加。

<!--en:fa237b86-->
- **扩散（$\frac{1}{2}g(t)^2\Delta p_t$）**：二阶拉普拉斯平滑，即密度层面上的伊藤 $(dW)^2 = dt$ 修正。它压低峰顶（$\Delta p_t < 0$）并填平谷底（$\Delta p_t > 0$）。

<!--en:bee3c388-->
- **热方程（$\mathbf{f} = \mathbf{0}$）**：关闭漂移后只剩 $\partial_t p_t = \frac{1}{2}g(t)^2\Delta p_t$。任意各向同性高斯分布 $\mathcal{N}(\mathbf{m}, v_t\mathbf{I})$ 在方差线性增长 $v_t = v_0 + \int_0^t g(\tau)^2\,d\tau$ 时满足该方程（在 $x=0, t=1, g=1$ 处，$\partial_t p$ 与 $\frac{1}{2}\partial_{xx}p$ 均等于 $-\frac{1}{2\sqrt{2\pi}} \approx -0.1995$）。

<!--en:74e1d709-->
::: {.slide title="Ornstein–Uhlenbeck 的高斯矩 ODE"}

<!--en:22211144-->
[精确矩闭合]{.kicker}

<!--en:e4dbf22a-->
将高斯试探解 $p(x, t) = \mathcal{N}(x; m(t), v(t))$ 代入一维 OU 福克–普朗克 PDE $\partial_t p = \theta\partial_x(xp) + \tfrac12 g^2\partial_{xx}p$，方程化简为两个标量 ODE：

<!--en:07c60fda-->
- **平稳均衡（$\dot{m} = \dot{v} = 0$）**：在 $m_\infty = 0$ 与 $v_\infty = \frac{g^2}{2\theta}$ 处，向内漂移压缩在各处恰好抵消向外拉普拉斯扩散。

<!--en:bbeed52a-->
::: {.slide title="福克–普朗克的线性性与混合边缘分布"}

<!--en:2ce89724-->
[双峰基准]{.kicker}

<!--en:354e9947-->
由于福克–普朗克 PDE 关于 $p_t$ 线性，任意高斯解的凸混合 $p_0(x) = \sum_k w_k \mathcal{N}(x; \mu_k, v_{0,k})$ 只需对每个分量独立套用矩 ODE 即可演化：

<!--en:2aae11fc-->
将空间网格从 $4{,}001$ 点加密到 $8{,}001$ 点后，中心差分 PDE 残差在每个时刻 $t$ 都缩小了 $4.0\times$，证实了二阶差分格式向零收敛。

<!--en:7eb37a64-->
::: {.slide title="分数函数：指向对数密度的上坡方向"}

<!--en:80f5b137-->
[分数场]{.kicker}

<!--en:fb066839-->
概率密度 $p_t(\mathbf{x})$ 的**分数**（score）是其对数密度关于状态 $\mathbf{x}$ 的梯度：

<!--en:33ece05f-->
- **高斯分数是一根线性弹簧**：对 $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf{I})$，
  $$\nabla_{\mathbf{x}}\log p(\mathbf{x}) = -\frac{\mathbf{x} - \boldsymbol{\mu}}{v}$$
  以刚度 $1/v$ 将粒子拉向均值 $\boldsymbol{\mu}$。

<!--en:7a48d211-->
- **驻点与尾部**：在 $p_t$ 的峰顶、局部极小与鞍点处 $\mathbf{s}_t(\mathbf{x}) = \mathbf{0}$，而在 $\log p_t$ 剧烈变化的低密度谷底与远尾处 $\|\mathbf{s}_t(\mathbf{x})\|$ 最大。

<!--en:1a6a452e-->
::: {.slide title="高斯混合分布的闭式分数"}

<!--en:8449628a-->
[后验加权弹簧]{.kicker}

<!--en:93d47b2a-->
对高斯分量 $N_k(x) = \mathcal{N}(x; \mu_k, v_k)$ 构成的混合分布 $p(x) = \sum_k w_k N_k(x)$，对 $\log p(x)$ 求导可将分数写成各分量弹簧的后验加权平均：

<!--en:30f4e3e3-->
- **对称双峰公式（$w_1 = w_2 = \frac{1}{2}$，$\mu_k = \pm\mu$，$v_k = v_0$）**：后验权重简化为逻辑 Sigmoid，给出双曲正切分数：
  $$s_0(x) = \frac{\mu\tanh(\mu x / v_0) - x}{v_0} = 8\tanh(8x) - 4x \qquad (\mu = 2, v_0 = 0.25)$$

<!--en:ab63569d-->
- **双峰判据**：原点 $x = 0$ 处的斜率为 $s_0'(0) = \frac{\mu^2 - v_0}{v_0^2} = 60 > 0$（只要 $\mu^2 > v_0$ 就是分隔 $\approx \pm 2$ 两峰的密度极小点；当 $\mu_t^2 \le v_t$ 时两峰合并为单峰）。

<!--en:9bb70960-->
::: {.slide title="验证混合分布分数及其山谷几何"}

<!--en:1b718c47-->
[数值验证]{.kicker}

<!--en:fa3b70a1-->
将通用 softmax 后验权重分数 `score_t(x, 0)` 与解析 `tanh` 公式对比，证实二者吻合到机器精度，并凸显了中央山谷中陡峭的恢复力：

<!--en:5a12088d-->
::: {.slide title="概率守恒与连续性方程"}

<!--en:2697c2dd-->
[确定性输运]{.kicker}

<!--en:c8b69982-->
当粒子沿 ODE 速度场 $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$ 确定性运动时，概率质量守恒。单位时间穿过单位面积的通量即**概率流密度** $\mathbf{j}(\mathbf{x}, t) = q_t(\mathbf{x})\mathbf{u}(\mathbf{x}, t)$：

<!--en:a1d92721-->
- **积分质量平衡**：由散度定理，任意区域 $\Omega$ 内概率的变化率等于净边界流出率的相反数：
  $$\frac{d}{dt}\int_\Omega q_t\,d\mathbf{x} = -\oint_{\partial\Omega} \mathbf{j}\cdot\mathbf{n}\,dS = -\int_\Omega \nabla\cdot(q_t\mathbf{u})\,d\mathbf{x}$$

<!--en:cb5f3398-->
- **连续性方程**：逐点守恒要求：
  $$\partial_t q_t + \nabla \cdot (q_t\,\mathbf{u}) = 0$$

<!--en:f70beae0-->
- **沿特征线的对数密度**：展开 $\nabla\cdot(q_t\mathbf{u}) = \mathbf{u}\cdot\nabla q_t + q_t\nabla\cdot\mathbf{u}$ 即可恢复 Liouville 迹法则 $\frac{d}{dt}\log q_t(\mathbf{x}(t)) = -\nabla\cdot\mathbf{u}(\mathbf{x}(t), t)$。

<!--en:0b4439a1-->
::: {.slide title="核心恒等式：将扩散改写为输运"}

<!--en:299904ec-->
[连接 SDE 与 ODE]{.kicker}

<!--en:d0798315-->
利用 $\nabla p_t = p_t\nabla\log p_t$，可将二阶拉普拉斯项 $\tfrac12 g^2\Delta p_t$ 转化为一阶输运散度：

<!--en:5fbb5b45-->
- **概率流速度 $\mathbf{u}_t$**：在边缘密度层面上，随机布朗踢动的作用完全等同于将概率推向下坡的确定性速度 $-\tfrac12 g^2\nabla\log p_t$。

<!--en:90d206d8-->
::: {.slide title="实例：以流的形式求解热方程"}

<!--en:a8607d2b-->
[向外概率流]{.kicker}

<!--en:07448e14-->
考虑从 $p_0 = \mathcal{N}(0, v_0)$ 出发的纯布朗运动（$\mathbf{f} = \mathbf{0}, g = 1$），有 $p_t = \mathcal{N}(0, v_t)$（$v_t = v_0 + t$），分数为 $\nabla\log p_t(x) = -x/v_t$：

<!--en:2665687d-->
- **向外流速度**：
  $$u_t(x) = -\frac{1}{2}g^2\nabla\log p_t(x) = \frac{x}{2v_t} = \frac{x}{2(v_0 + t)}$$

<!--en:00c4231c-->
- **精确 ODE 轨迹**：对 $\dot{x} = \frac{x}{2(v_0 + t)}$ 分离变量，得到光滑且永不相交的射线：
  $$x(t) = x(0)\sqrt{\frac{v_0 + t}{v_0}}$$

<!--en:74eac005-->
- **相同直方图，不同路径**：对 $v_0 = 1$、$t = 3$，ODE 将每个粒子确定地拉伸 $\sqrt{4} = 2\times$，与锯齿布朗路径的 $\mathcal{N}(0, 4)$ 边缘分布完全一致。

<!--en:6bdf1eea-->
::: {.slide title="模拟热流：布朗踢动 vs. Heun ODE"}

<!--en:1b718c47-2-->
[数值验证]{.kicker}

<!--en:4fcb6a25-->
从 $20{,}000$ 个 $z \sim \mathcal{N}(0, 1)$ 抽样出发，加上布朗增量 $\mathcal{N}(0, 3)$ 与用 Heun 法积分 $\dot{x} = \frac{x}{2(1+t)}$ 在 $T = 3$ 时均生成 $\mathcal{N}(0, 2^2)$ 点云：

<!--en:4ba932b1-->
::: {.slide title="概率流 ODE：SDE 的确定性孪生"}

<!--en:44f0b790-->
[概率流 ODE]{.kicker}

<!--en:f9862ba6-->
对任意 SDE $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$，以速度 $\mathbf{u}_t$ 定义的 ODE 给出一个确定性过程，在每个时刻 $t \in [0, T]$ 与原 SDE 共享完全相同的边缘密度 $p_t(\mathbf{x})$：

<!--en:0a70aa1a-->
- **为何边缘分布吻合**：因为 $\mathbf{u}_t$ 满足 $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$，ODE 密度 $q_t$ 与 SDE 密度 $p_t$ 从相同初值 $q_0 = p_0$ 出发遵循同一个连续性方程，从而沿每条特征轨迹 $\log q_t$ 与 $\log p_t$ 以相同速率 $-\nabla\cdot\mathbf{u}_t$ 变化。

<!--en:0cd4e6b1-->
- **精确似然评估**：从 $0$ 到 $T$ 积分 Liouville 迹法则，可将任意基于分数的扩散模型转化为连续归一化流：
  $$\log p_0(\mathbf{x}(0)) = \log p_T(\mathbf{x}(T)) + \int_0^T \nabla \cdot \mathbf{u}_t(\mathbf{x}(t))\,dt$$

<!--en:8bfbe9b3-->
::: {.slide title="在混合分布上比较 SDE 与概率流 ODE 的边缘分布"}

<!--en:e8c39627-->
[双峰演化]{.kicker}

<!--en:119bdd86-->
在双峰混合分布 $p_0 = \frac{1}{2}\mathcal{N}(-2, 0.25) + \frac{1}{2}\mathcal{N}(2, 0.25)$ 上，分别用欧拉–丸山法演化 OU SDE 与用 Heun 法演化概率流 ODE，对比 $20{,}000$ 个粒子的结果：

<!--en:acb3b65f-->
::: {.slide title="在混合分布上比较 SDE 与概率流 ODE 的边缘分布（续）"}

<!--en:e8c39627-2-->
[双峰演化]{.kicker}

<!--en:9bac3446-->
为何 `KS(ODE)` 在每个时刻 $t$ 都完全不变？在一维中，ODE 流映射 $\Phi_t$ 严格递增并将真实 CDF $F_0$ 映到 $F_t$，因此它直接搬运初始样本的经验分位数，不引入任何随机重采样噪声。

<!--en:9efce19b-->
::: {.slide title="时间反演：逆序造访前向边缘分布"}

<!--en:d10dc090-->
[生成反演]{.kicker}

<!--en:438bd955-->
前向 SDE 将数据 $p_0$ 抹平为噪声 $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$（两峰在 $t^* \approx 0.78$ 合并）。我们如何从右向左运行该过程（$t: T \to 0$），从而由噪声生成数据？

<!--en:61e7dca1-->
- **为何这里可以反向运行热流**：从未知轮廓反向求解原始热方程 $\partial_t p = \frac{1}{2}g^2\Delta p$ 是不适定的。但在这里，前向边缘分布族 $p_t$ **已经固定**，其分数 $\nabla\log p_t$ 提供了精确抵消抹平效应的上坡恢复力。

<!--en:611653a0-->
::: {.slide title="单个反向步上的无穷小贝叶斯法则"}

<!--en:307dbea5-->
[推导反向漂移]{.kicker}

<!--en:c3c4c136-->
由贝叶斯法则，$p(\mathbf{x}_t = \mathbf{x} \mid \mathbf{x}_{t+\tau} = \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{x})\,p_t(\mathbf{x})$。展开 $\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y})\cdot\nabla\log p_t(\mathbf{y})$ 并在高斯指数中配方，会将反向均值平移 $+g^2\tau\nabla\log p_t(\mathbf{y})$，从而得到 **Anderson 反向时间 SDE**（$t : T \to 0$）：

<!--en:3b6c243a-->
::: {.slide title="Anderson 反向时间 SDE 与二倍因子"}

<!--en:342b2927-->
[反向时间扩散]{.kicker}

<!--en:b7318c67-->
取连续极限 $\tau \to 0$ 即得 **Anderson 反向时间 SDE**，从 $t = T$ 反向积分至 $t = 0$：

<!--en:375ab9e9-->
- **正向流逝的反向时钟（$\bar{t} = T - t \in [0, T]$）**：沿 $\bar{t}$ 向前推进（$d\bar{t} = -dt > 0$）使确定性漂移反号，而噪声幅度 $g$ 保持不变：
  $$d\mathbf{Y}_{\bar{t}} = \Big[-\mathbf{f}(\mathbf{Y}_{\bar{t}}, T - \bar{t}) + g(T - \bar{t})^2\,\nabla\log p_{T-\bar{t}}(\mathbf{Y}_{\bar{t}})\Big]\,d\bar{t} + g(T - \bar{t})\,d\mathbf{W}_{\bar{t}}$$

<!--en:4f8a437d-->
- **平稳 OU 检验（$p_t \equiv \mathcal{N}(0, 1)$，$f = -x$，$g = \sqrt{2}$，$s_t = -x$）**：
  - **概率流 ODE**：$u_t(x) = f - \frac{1}{2}g^2 s_t = -x - 1(-x) = 0$（粒子静止不动）。
  - **$\bar{t}$ 中的反向 SDE**：漂移为 $-f + g^2 s_t = +x + 2(-x) = -x$，噪声为 $\sqrt{2}$（平稳 OU 过程是自身的时间反演）。若只有 $\frac{1}{2}g^2$，反向漂移将为 $0$，点云会像纯布朗运动一样发散。

<!--en:20c708bf-->
::: {.slide title="共享边缘分布的 λ-反向采样器族"}

<!--en:d97b7a5b-->
[统一 ODE 与 SDE 采样器]{.kicker}

<!--en:751d3f38-->
为何反向 SDE 的分数修正（$g^2\nabla\log p_t$）是概率流 ODE（$\frac{1}{2}g^2\nabla\log p_t$）的**两倍**？二者同属于噪声幅度为 $\lambda g$（$\lambda \ge 0$）的单参数反向过程族：

<!--en:ef5e0dcb-->
- **反向过程族漂移（$t: T \to 0$）**：
  $$\mathbf{b}_\lambda(\mathbf{x}, t) = \mathbf{f}(\mathbf{x}, t) - \frac{1 + \lambda^2}{2}g(t)^2\,\nabla\log p_t(\mathbf{x})$$

<!--en:486ec2b8-->
- **为何需要两半修正**：在反向时钟 $\bar{t} = T - t$ 中，第一半 $+\frac{1}{2}g^2\nabla\log p_t$ 抵消前向福克–普朗克抹平（$\lambda = 0$，即**概率流 ODE**）。注入反向噪声 $\lambda g\,d\mathbf{W}_{\bar{t}}$ 又引入了新的拉普拉斯抹平 $+\frac{\lambda^2}{2}g^2\Delta p_t$，因此需要额外的 $+\frac{\lambda^2}{2}g^2\nabla\log p_t$ 上坡拉力来抵消（$\lambda = 1$，即 **Anderson 反向 SDE**）。

<!--en:ad0689b9-->
::: {.slide title="从对称噪声生成不对称双峰"}

<!--en:4b09b2eb-->
[反向时间采样]{.kicker}

<!--en:3d27183e-->
在 $T = 3$ 处从对称先验噪声 $\mathcal{N}(0, 1)$ 启动 $20{,}000$ 个粒子，并将 Anderson 反向 SDE 积分至 $t = 0$，目标为**不对称**混合分布 $p_0 = 0.8\,\mathcal{N}(-2, 0.25) + 0.2\,\mathcal{N}(2, 0.25)$：

<!--en:537810b7-->
::: {.slide title="从对称噪声生成不对称双峰（续）"}

<!--en:4b09b2eb-2-->
[反向时间采样]{.kicker}

<!--en:300ee2e5-->
- **分数在何时分配 80% / 20% 的峰权重？**
  - **不在 $t = 0$**：在各自峰内 $r_k(x) \in \{0, 1\}$，因此 $s_0(x) \approx -(x \pm 2)/0.25$ 对混合权重 $(0.8, 0.2)$ 完全盲视。
  - **不在 $t = 3$**：两个分量都在 $\mathcal{N}(0, 1)$ 附近重叠，两根弹簧几乎重合。
  - **在中等噪声处（$t \approx 1$）**：等后验权重分水岭 $x_t^* = \frac{v_t}{2m_t}\ln\frac{0.8}{0.2}$ 扫过 $+0.85$，随着两峰分离，将处于 $x \in (0, 0.85)$ 的粒子导入权重更大的左峰。

<!--en:a76fd3fa-->
::: {.slide title="t = 0 附近的离散化偏差与步长布置"}

<!--en:183c9730-->
[求解器步数最关键之处]{.kicker}

<!--en:e061e2ab-->
在单个高斯峰 $\mathcal{N}(2, 0.25)$（$\text{true width} = 0.5$）上追踪反向欧拉–丸山法的精确方差递推，可剥离蒙特卡洛噪声，单独观察离散化偏差：

<!--en:c6a19b9b-->
- **97% 的偏差来自 $t \le 0.5$**：仅在反向运行的最后六分之一区间（$t \in [0, 0.5]$）将步长加密 $10\times$，即可将宽度超额偏差从 $0.0047$ 降至 $0.0006$。

<!--en:c6ac5a24-->
- **两大叠加原因**：(1) 反向漂移斜率 $\kappa_t = \theta - g^2/v_t$ 在 $t = 0$ 处最陡（$1 - 2/0.25 = -7$ 对比 $t = T$ 附近的 $-1$）；(2) 大 $t$ 处的早期误差会被后续每步的收缩因子 $(1 + \kappa_t\Delta t)^2 < 1$ 压小，而 $t = 0$ 附近的误差未经衰减直接进入输出。

<!--en:18ffc04c-->
::: {.slide title="概念检验：福克–普朗克方程、分数与时间反演"}

<!--en:26a317d8-->
[检验理解]{.kicker}

<!--en:46ed138e-->
检验你对密度演化与反向时间过程的理解：

<!--en:281303fa-->
1. **窄高斯分布的分数**：对 $p(x) = \mathcal{N}(x; 3, 0.1^2)$，在 $x = 3.2$ 处的分数 $s(x) = \nabla_x \log p(x)$ 是多少？指向哪个方向？

<!--en:15889d86-->
2. **自定义反向噪声（$\lambda = \sqrt{3}$）**：若 $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ 的反向时间采样器注入幅度为 $\sqrt{3}\,g$ 的噪声，为保持精确边缘分布 $p_t$，它必须使用什么漂移 $\mathbf{b}(\mathbf{x}, t)$？

<!--en:80c65ec3-->
3. **$t = T$ 处的先验失配**：为何在 $T = 3$ 处从 $\mathcal{N}(0, 1)$ 出发时，Anderson 反向 SDE（$\lambda = 1$）比确定性概率流 ODE（$\lambda = 0$）更准确地还原了 $0.8 / 0.2$ 的峰权重？

<!--en:557b98b6-->
**解答**：

<!--en:75eb8786-->
1. $s(x) = -\frac{x - 3}{0.01} = -100(x - 3)$，因此 $s(3.2) = -20$，强烈指向左侧（拉回峰顶 $\mu = 3$）。

<!--en:d7c5fb5b-->
2. 将 $\lambda^2 = 3$ 代入 $\mathbf{b}_\lambda = \mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$，得 $\mathbf{b}_{\sqrt{3}} = \mathbf{f} - 2g^2\nabla\log p_t$。

<!--en:867a3d20-->
3. 在有限时刻 $T = 3$，$p_T$ 仍有均值 $-1.2e^{-3} \approx -0.06 \ne 0$。由于概率流 ODE 是确定性双射，它会把失配起点 $\mathcal{N}(0, 1)$ 的精确 CDF 分位数一路保持到 $t = 0$；而反向 SDE 注入的噪声会混合并冲淡初始先验失配。

<!--en:96152d03-->
::: {.slide title="小结：福克–普朗克方程、概率流与时间反演"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:50c29906-->
| 方程 / 对象 | 数学形式 | 在生成建模中的作用 |

<!--en:95222129-->
| **福克–普朗克 PDE** | $\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ | 描述 SDE 边缘密度 $p_t(\mathbf{x})$ 的确定性演化 |

<!--en:f6c3a5c8-->
| **分数函数** | $\mathbf{s}_t(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_t(\mathbf{x}) = \frac{\nabla p_t(\mathbf{x})}{p_t(\mathbf{x})}$ | 指向对数密度上坡方向；反演所需的唯一未知量 |

<!--en:4f46bbc5-->
| **扩散即输运** | $\frac{1}{2}g^2\Delta p_t = \nabla\cdot\big(p_t \cdot \frac{1}{2}g^2\nabla\log p_t\big)$ | 将拉普拉斯抹平转化为连续性速度 $-\frac{1}{2}g^2\mathbf{s}_t$ |

<!--en:2ab80947-->
| **概率流 ODE** | $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2\nabla\log p_t(\mathbf{x})$ | 共享所有 SDE 边缘分布 $p_t$ 的确定性孪生；支持精确似然评估 |

<!--en:4fc36745-->
| **Anderson 反向 SDE** | $d\mathbf{X} = \big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\nabla\log p_t(\mathbf{X})\big]\,dt + g(t)\,d\bar{\mathbf{W}}$ | 从噪声 $p_T$ 生成数据 $p_0$；完整 $g^2$ 同时抵消前向与反向噪声 |

<!--en:79a6903a-->
| **$\lambda$-采样器族** | 漂移 $\mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$，噪声 $\lambda g$ | 在确定性 ODE（$\lambda=0$）与反向 SDE（$\lambda=1$）之间插值 |
