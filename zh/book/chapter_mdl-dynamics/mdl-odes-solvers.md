<!--en:ac979613-->
# 常微分方程

<!--en:bd4e339e-->
正如章首引言所指出的，一次梯度更新、一个残差块以及扩散采样器的一步推进都有一个共同点：它们都是沿着指示状态变化快慢的箭头迈出的一小步。下一节探讨这些离散步有多准确，而本节追问它们究竟是*什么*的离散步。设想空间中每一点都指定了一个速度——就像天气图上的风场一样——并向其中释放一只气球。它的路径是否唯一确定？从同一地点释放的两只气球会分道扬镳吗？我们能否判断气球一小时前身在何处？它最终又会停在哪里？

<!--en:0ee53314-->
1687 年的牛顿定律正是这类规则：它们规定物体状态如何变化，而不直接说出物体将在何处。这样的规则是否恰好有唯一解，并非理所当然。19 世纪 90 年代由 Picard 与 Lindelöf 证明的定理确保了这一点，它要求速度不能在相邻点之间变化过于剧烈；我们很快就会见到一个看似无害却未能通过这项检验的规则。

<!--en:ae83bcd0-->
深度学习模型离不开这一定理。当神经网络提供速度场、模型输出为运动将输入带往的终点时，唯一性保证了输出是输入的良定义函数，而逆向运行这一运动即可求该函数的逆——这正是生成流所需要的。对于线性规则，我们还能走得更远，直接写出闭式解。其矩阵的特征值决定了运动是衰减、增长还是旋转；状态空间模型的记忆能力（:numref:`sec_ssm`）与训练过程的收敛性都直接写在这些特征值里。

<!--en:e1e96b0c-->
我们从两种可以手算求解的运动起步，证明存在唯一性定理，再彻底求解线性方程。后文的一切都建立在两条结论之上：变化平缓的速度规则通过每一点都有唯一轨迹，而线性规则特征值的实部决定运动是否衰减。最后两小节（关于先增长后衰减的稳定系统以及单摆）初读时可以跳过。

<!--en:599e8650-->
## 向量场与流

<!--en:2f9a9cca-->
### 衰减、旋转与螺旋

<!--en:8b01ff8c-->
最简单的运动是*衰减*（decay）。“以正比于到原点距离的速度朝零移动”这一规则写作方程 $\dot x=-x$，其中顶部的点表示对时间的导数。从 $x(0)=x_0$ 出发的解为

<!--en:a9000deb-->
求导即可验证：$\dot x=-e^{-t}x_0=-x$。每经过一个单位时间，到原点的距离就乘以 $e^{-1}\approx0.37$。

<!--en:667375d6-->
接下来是*旋转*（rotation）。在平面上，令速度等于位置逆时针旋转直角后的向量：

<!--en:f7768700-->
即 $\dot x_1=-x_2$ 与 $\dot x_2=x_1$。由于 $\mathbf x^\top\mathbf K\mathbf x=-x_1x_2+x_2x_1=0$，速度与位置垂直，因此 $\mathbf x$ 的长度永不改变：

<!--en:9ea145aa-->
点在圆周上运动；由于其速率 $\|\mathbf K\mathbf x\|$ 等于半径 $\|\mathbf x\|$，它以每单位时间 1 弧度的角速度转动，转完一圈耗时 $2\pi$。

<!--en:966ce3da-->
将一半的衰减与旋转相加，便得到贯穿本节及接下来两节的算例方程：

<!--en:2ec604b3-->
旋转部分不改变长度，衰减部分则缩短长度：$\tfrac{d}{dt}\|\mathbf x\|^2=2\mathbf x^\top\mathbf A\mathbf x =-\|\mathbf x\|^2$。这又是长度平方所满足的衰减方程，因此 $\|\mathbf x(t)\|^2=e^{-t}\|\mathbf x_0\|^2$，即 $\|\mathbf x(t)\|=e^{-t/2}\|\mathbf x_0\|$。点在以单位角速度旋转的同时以速率 $\tfrac12$ 收缩长度，螺旋状落入原点（:numref:`fig_mdl-dyn-ode-field`）。$\mathbf A$ 的特征值为 $-0.5\pm\mathrm i$：实部 $-\tfrac12$ 决定衰减，虚部 $\pm1$ 决定角速度。这绝非巧合：:numref:`sec_mdl-linear-odes-stability` 将证明，每个此类线性方程都是若干衰减、增长与旋转的叠加，每个特征值对应一项。

<!--en:f91522e7-->
![作为速度场的常微分方程。浅色网格箭头表示向量场 $\mathbf{f}(\mathbf{x})=\mathbf{A}\mathbf{x}$，其中 $\mathbf{A}=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$，特征值为 $-0.5\pm\mathrm{i}$。两条彩色曲线为轨迹：每条轨迹在每一瞬时都顺着局部箭头前进并螺旋收敛到原点——向量场唯一为零的点（不动点）。](../img/mdl-dyn-ode-field.svg)

<!--en:8473b749-->
### 初值问题

<!--en:d8a01198-->
大多数运动规则并非线性的，我们需要一个涵盖所有情形的一般形式。一般问题给定速度规则与起点：

<!--en:2370ac69-->
此处 $\mathbf x(t)\in\mathbb R^d$ 为状态，函数 $\mathbf f:\mathbb R^d\times\mathbb R\to\mathbb R^d$ 称为**向量场**（vector field）：它在每个时刻为空间中每一点附上一支箭头。**轨迹**（trajectory）是一条可微路径，其在每一瞬时的切向量都与当前位置处的箭头一致。

<!--en:bc7cc0b4-->
向量 $\mathbf x_0$ 称为**初值**（initial value），:eqref:`eq_mdl-ode-ivp` 称为**初值问题**（initial-value problem）。当 $\mathbf f$ 不依赖于 $t$ 时，系统称为**自治的**（autonomous）：箭头固定不动，只有状态在移动。衰减、旋转与螺旋分别对应自治场 $\mathbf f(\mathbf x)=-\mathbf x$、$\mathbf K\mathbf x$ 与 $\mathbf A\mathbf x$。天气图则是非自治的，因为气球飞行期间风场自身也在变化。

<!--en:b719a2ba-->
将两边从 $0$ 到 $t$ 积分（:numref:`sec_mdl-integral_calculus`）得到等价的**积分形式**（integral form）：

<!--en:63fe6b33-->
解等于起点加上累积的速度。未知路径同时出现在等式两侧，因此这仍是方程而非闭式公式，但下面的存在性证明正依托于此。

<!--en:35f1e2e1-->
### 存在性与唯一性

<!--en:a76ea117-->
初值问题一定有解且只有唯一解吗？并非总是如此。考虑从 $x_0=0$ 出发的 $\dot x=\sqrt{|x|}$。常值路径 $x\equiv0$ 是它的解；而对任意等待时间 $c\ge0$，

<!--en:278b3773-->
同样是它的解，因为在 $t>c$ 时有 $\dot x_c=(t-c)/2=\sqrt{x_c}$。静止的粒子可以在任意时刻动身离去。无数条解从横轴上呈扇形散开，每个出发时刻对应一条（:numref:`fig_mdl-dyn-uniqueness-fan` 的 (a) 图），下文称这幅图像为*扇形解*（fan）。由这一向量场定义的模型无法为输入指定唯一输出。根源在于 $\sqrt{|x|}$ 的斜率在 $0$ 处无界：微小的位移 $x$ 会产生大得多的速度 $\sqrt{|x|}$。

<!--en:f5768a72-->
![以下定理未能覆盖的两个向量场。(a) 经过 $x(0) = 0$ 的 $\dot{x} = \sqrt{|x|}$ 的解：常值解 $x \equiv 0$ 以及每个出发时刻 $c$ 对应的抛物线解 $x_c(t) = (t-c)^2/4$。$\sqrt{|x|}$ 的斜率在原点无界，不存在常数能界定该处速度的变化快慢（定理的利普希茨条件失效），解不唯一。(b) $\dot x = x^2$ 从 $x_0 = 2$、$1$ 和 $1/2$（圆点）出发的解。此处向量场的斜率在每一点附近有界，但不存在对全体 $x$ 一致成立的常数，每条解 $x_0/(1 - x_0 t)$ 仅存在到时刻 $t = 1/x_0$（虚线），并在该处发散到无穷大。](../img/mdl-dyn-uniqueness-fan.svg)

<!--en:9d595415-->
对于性质良好的向量场，可以通过反复迭代积分形式（:eqref:`eq_mdl-ode-integral-form`）来构造解：先猜测一条路径，沿路径读出向量场规定的速度，从起点积分得到新路径，如此循环。这称为 **Picard 迭代**（Picard iteration）。对 $x_0=1$ 的 $\dot x=x$，从常值路径 $\varphi_0\equiv1$ 出发并令 $\varphi_{k+1}(t)=1+\int_0^t\varphi_k(s)\,ds$：

<!--en:7e12dc24-->
迭代序列收敛到解 $e^t$。此处每次迭代为 $e^t$ 添上一项泰勒展开项；对其他向量场，迭代项形式不同，但只要向量场在点与点之间变化不过于剧烈，序列依然收敛。下面的定理将“过于剧烈”精确化。

<!--en:cb1256c8-->
**定理（Picard–Lindelöf）**。*设 $\mathbf{f}(\mathbf{x}, t)$ 关于 $t$ 连续且关于 $\mathbf{x}$ 全局利普希茨连续：存在常数 $L$ 使得*

<!--en:62a8e952-->
*则对任意 $\mathbf{x}_0$ 与任意 $T>0$，初值问题 :eqref:`eq_mdl-ode-ivp` 在 $[0, T]$ 上恰有唯一解* :cite:`Coddington.Levinson.1955`。

<!--en:46993648-->
正是这一定理使得用向量场定义模型成为可能。常数 $L$ 界定了箭头在空间中变化的最大速率。衰减场满足 $L=1$，线性场 $\mathbf A\mathbf x$ 满足 $L=\|\mathbf A\|$，其中矩阵范数在本节通篇指谱范数——矩阵拉伸向量的最大倍数（:numref:`subsec_mdl-normal-matrices`）。扇形解正是 $0$ 附近不存在此类 $L$ 时的后果。下面的证明表明 Picard 迭代不仅收敛，而且收敛到唯一的解。

<!--en:28dd6e72-->
**证明**。$[0,\delta]$ 上的连续路径 $\boldsymbol\varphi$ 是该问题的解，当且仅当它是 **Picard 算子**的不动点：

<!--en:f0293896-->
换言之，$P$ 就是一轮 Picard 迭代：沿猜测路径读出速度并从起点累加。（解显然满足积分形式；反之，由微积分基本定理，连续不动点必可微，且具有正确的导数与初值。）

<!--en:4055bcbd-->
非平凡的一步是将利普希茨界移入积分内部。对 $[0,\delta]$ 上的两条路径，记 $d(\boldsymbol\varphi,\boldsymbol\psi)=\max_{t\le\delta}\|\boldsymbol\varphi(t)-\boldsymbol\psi(t)\|$。则对 $t\le\delta$ 有

<!--en:d089a3c2-->
取 $\delta=1/(2L)$，每次作用 $P$ 都会将两条候选路径之间的距离减半。

<!--en:9df1fa46-->
从常值路径 $\boldsymbol\varphi_0\equiv\mathbf x_0$ 出发并令 $\boldsymbol\varphi_{k+1}=P\boldsymbol\varphi_k$。相邻两轮迭代的距离至多为 $2^{-k}d(\boldsymbol\varphi_1,\boldsymbol\varphi_0)$，其和如等比级数般收敛。因此迭代序列在距离 $d$ 下——即在 $[0,\delta]$ 上一致地——收敛到某条路径 $\boldsymbol\varphi$。此处我们直接借用分析学的一条结论：连续路径的一致极限仍连续。由于 $d(P\boldsymbol\varphi_k,P\boldsymbol\varphi)\le\tfrac12d(\boldsymbol\varphi_k,\boldsymbol\varphi)\to0$，路径 $P\boldsymbol\varphi_k=\boldsymbol\varphi_{k+1}$ 既收敛到 $P\boldsymbol\varphi$ 也收敛到 $\boldsymbol\varphi$，于是 $\boldsymbol\varphi=P\boldsymbol\varphi$，即极限是解。若有两条解 $\boldsymbol\varphi,\boldsymbol\psi$，则 $d(\boldsymbol\varphi,\boldsymbol\psi)=d(P\boldsymbol\varphi,P\boldsymbol\psi)\le\tfrac12d(\boldsymbol\varphi,\boldsymbol\psi)$，两者必然重合。

<!--en:fc07dcde-->
最后在 $t=\delta$ 处以 $\boldsymbol\varphi(\delta)$ 为新起点重新出发。因为 $L$ 全局一致，步长 $1/(2L)$ 不依赖于解的位置，于是 $\lceil 2LT\rceil$ 段等长区间即可覆盖整个 $[0,T]$，每段上恰有唯一解。$\blacksquare$

<!--en:75ec1886-->
定理同时要求利普希茨界以及该界全局成立，每条要求各自排除一种失效。扇形解展示了缺少利普希茨界的后果；缺少全局界则可能导致解在有限时间内爆破。向量场 $\dot x=x^2$ 光滑且可解析求解：由于 $\tfrac{d}{dt}(-1/x)=\dot x/x^2=1$，量 $-1/x$ 以单位速率增长，即 $-1/x(t)=t-1/x_0$，于是

<!--en:d2b4e5c3-->
从 $x_0>0$ 出发的解在有限时间 $t=1/x_0$ 抵达无穷大（:numref:`fig_mdl-dyn-uniqueness-fan` 的 (b) 图）。证明的最后一步揭示了定理为何未能覆盖它：在区间 $|x|\le\rho$ 上，由 $|x^2-y^2|=|x+y|\,|x-y|$ 可知场的利普希茨常数为 $L=2\rho$。随着解不断增大，重启步长 $1/(2L)=1/(4\rho)$ 不断收缩，无穷多次重启之和可能收敛到有限时间。仅在有界集上满足利普希茨条件的向量场，只能在有限时间内保证解存在。

<!--en:0c163fe6-->
### 流映射

<!--en:7936817d-->
生成模型同时推动整团初始点，因此下面我们固定向量场而改变起点。先看较简单的情形——不随时间变化的向量场，随时间变化的风场留到本小节末尾。对自治的全局利普希茨向量场，记

<!--en:ab63f527-->
表示从 $\mathbf x_0$ 出发的唯一轨迹在时刻 $t$ 的状态。这一**流映射**（flow map）$\Phi_t:\mathbb R^d\to\mathbb R^d$ 将整个空间沿箭头向前推移时间 $t$。

<!--en:1d1c4ba7-->
对衰减方程，流映射为 $\Phi_t(x)=e^{-t}x$。先流动 $s$ 再流动 $t$ 给出 $\Phi_t(\Phi_s(x))=e^{-t}e^{-s}x=e^{-(t+s)}x=\Phi_{t+s}(x)$，而 $\Phi_{-t}(x)=e^{t}x$ 恰好撤销 $\Phi_t$。同一规律对任意自治向量场成立：

<!--en:c7637be7-->
原因在于箭头不随时间变化：路径 $\tau\mapsto\mathbf x(s+\tau)$ 从 $\Phi_s(\mathbf x_0)$ 出发并遵循相同的箭头，由唯一性它就是从该点出发的轨迹。衰减的例子还暗示该规律对负时间同样成立。事实确实如此，因为逆向运行向量场无非是将同一定理应用于另一个向量场。

<!--en:f53277a2-->
**推论（流映射是双射）**。*设 $\mathbf f(\mathbf x)$ 自治且全局利普希茨连续，则 $\Phi_t$ 对任意 $t\in\mathbb R$ 存在，且每个 $\Phi_t$ 都是 $\mathbb R^d$ 上的双射，其逆为 $\Phi_{-t}$。若 $\mathbf f(\mathbf x,t)$ 依赖时间并满足上述定理的假设，则对任意 $T>0$，将时刻 $0$ 的状态映至时刻 $T$ 状态的映射也是 $\mathbb R^d$ 上的双射。*

<!--en:e3cd9d92-->
**证明**。向量场 $\mathbf g(\mathbf y)=-\mathbf f(\mathbf y)$ 具有相同的利普希茨常数 $L$。路径 $\mathbf x(t)$ 在 $[-T,0]$ 上满足 $\dot{\mathbf x}=\mathbf f$ 当且仅当 $\mathbf y(s)=\mathbf x(-s)$ 在 $[0,T]$ 上满足 $\dot{\mathbf y}=\mathbf g$，因为 $\dot{\mathbf y}(s)=-\dot{\mathbf x}(-s)=-\mathbf f(\mathbf y(s))$。对 $\mathbf g$ 应用定理即得从任意起点逆时出发的唯一解，因此 $\Phi_t$ 对所有实数 $t$ 有定义。组合律 :eqref:`eq_mdl-ode-flow-group` 的论证并未用到 $s$ 与 $t$ 的正负号，由此立刻得到 $\Phi_{-t}\circ\Phi_t=\Phi_t\circ\Phi_{-t}=\Phi_0=\mathrm{id}$。

<!--en:94db6126-->
时间反演并不要求箭头静止。对依赖时间的向量场，从时刻 $T$ 倒放影片：路径 $\mathbf x(t)$ 在 $[0,T]$ 上满足 $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ 当且仅当 $\mathbf y(s)=\mathbf x(T-s)$ 满足 $\dot{\mathbf y}=\mathbf g(\mathbf y,s)$，其中 $\mathbf g(\mathbf y,s)=-\mathbf f(\mathbf y,T-s)$。这一 $\mathbf g$ 同样关于时间连续且具有相同的利普希茨常数 $L$，因此由定理从每一点 $\mathbf z$ 恰有一条逆向路径出发。正向读来，它就是时刻 $T$ 抵达 $\mathbf z$ 的唯一轨迹：每个终点状态都来自唯一一个起点。$\blacksquare$

<!--en:c26b9f7b-->
随时间变化的向量场只是失去了上述简化形式的 :eqref:`eq_mdl-ode-flow-group`。正午吹一小时的风与午夜吹一小时的风对应不同映射，因此映射既依赖起点时刻也依赖持续时间。记 $\Phi_{s\to t}(\mathbf x)$ 为时刻 $s$ 位于 $\mathbf x$ 的轨迹在时刻 $t$ 的状态。先从 $s$ 走到 $r$ 再从 $r$ 走到 $t$，与直接从 $s$ 走到 $t$ 相同，理由仍是唯一性：

<!--en:1e330f49-->
三个时刻可以按任意顺序排列，因此 $\Phi_{t\to s}$ 是 $\Phi_{s\to t}$ 的逆。对自治向量场，有 $\Phi_{s\to t}=\Phi_{t-s}$，:eqref:`eq_mdl-ode-two-time-flow` 退化为旧规律。对依赖时间的向量场，我们仍保留 $\Phi_t$ 作为 $\Phi_{0\to t}$ 的简写。这一双时刻组合律绝非形式装饰：:numref:`sec_diffusion-few-step` 中的少步采样器直接训练网络去模仿 $\Phi_{s\to t}$ 本身，其中不少方法正是把这条组合律作为训练信号——网络的两步短跳必须拼出它的一步长跳。

<!--en:d7a7c3a9-->
一条直接推论是，两条不同轨迹绝不可能在同一时刻经过同一点：从交汇点逆时回溯，定理只允许唯一路径。对于利普希茨风场，这回答了开篇的前三个问题：气球的路径唯一确定，同时同地释放的两只气球将结伴同行，而倒放天气图就能查明它们一小时前身在何处。

<!--en:bcd2fcda-->
生成流所需要的正是从噪声到数据的可逆且可计算逆映射的变换，而许多神经网络定义的向量场都符合条件。由线性映射与利普希茨激活函数构建的向量场（如 $\mathbf f(\mathbf x)=\mathbf W_2\tanh(\mathbf W_1\mathbf x+\mathbf b_1)+\mathbf b_2$）全局利普希茨连续，其常数 $L$ 至多为权重范数与激活函数利普希茨常数的乘积（此处为 $\|\mathbf W_2\|\,\|\mathbf W_1\|$）。因此 :numref:`sec_mdl-neural-odes-cnf` 中向量场可依赖时间的模型是适定的，由推论可知它从输入到输出的映射构成双射。

<!--en:446f45d2-->
## 线性常微分方程与稳定性

<!--en:2595a71a-->
开篇的最后一个问题——运动最终停在哪里——对一类系统有完整答案。线性向量场可以闭式求解，而且它们刻画了大多数其他向量场在场值为零的点附近的行为。

<!--en:7281cc67-->
### 矩阵指数

<!--en:345cfc3f-->
标量方程 $\dot x=ax$ 的解为 $x(t)=e^{at}x_0$。对于线性系统

<!--en:ae3221f4-->
我们寻找指数中放入矩阵的同样形式。对任意方阵 $\mathbf C$，用定义 $e^z$ 的幂级数定义**矩阵指数**（matrix exponential）：

<!--en:1b352714-->
该级数对任意矩阵均收敛。先经一个矩阵拉伸再经另一个矩阵拉伸，总拉伸倍数至多为两者之积，即 $\|\mathbf C\mathbf D\|\le\|\mathbf C\|\,\|\mathbf D\|$，因此 $\|\mathbf C^k\| \le \|\mathbf C\|^k$，该级数逐项受收敛的标量级数 $e^{\|\mathbf C\|}$ 控制。

<!--en:43a6e932-->
**命题（矩阵指数求解线性常微分方程）**。*$\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ 是 $\dot{\mathbf{x}} = \mathbf A\mathbf{x}$、$\mathbf{x}(0) = \mathbf{x}_0$ 的唯一解。*

<!--en:ee7a9e8c-->
**证明**。对 $\mathbf C = \mathbf At$ 将级数 :eqref:`eq_mdl-ode-matrix-exp-series` 逐项求导（这是合法的：由相同的控制级数，求导后的级数在任意有界 $t$ 区间上仍一致收敛）：

<!--en:9e9b1908-->
因此 $\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ 满足该 ODE，且在 $t = 0$ 时级数坍缩为 $\mathbf I$，满足 $\mathbf{x}(0) = \mathbf{x}_0$。唯一性由 Picard–Lindelöf 定理保证：向量场 $\mathbf{x} \mapsto \mathbf A\mathbf{x}$ 利普希茨连续，常数为 $L = \|\mathbf A\|$。$\blacksquare$

<!--en:bc952285-->
矩阵幂的无穷级数还不是一眼可读的公式，特征分解将其转化为 $d$ 个标量指数。回想 :numref:`sec_mdl-eigendecompositions`：若 $\mathbf A$ 拥有 $d$ 个线性无关的特征向量 $\mathbf v_j$（满足 $\mathbf A\mathbf v_j=\lambda_j\mathbf v_j$），则令 $\mathbf V=(\mathbf v_1,\ldots,\mathbf v_d)$、$\boldsymbol\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_d)$，有 $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$。

<!--en:e4f797a5-->
幂次随之相消，$(\mathbf At)^k = \mathbf V (\boldsymbol\Lambda t)^k \mathbf V^{-1}$（因为相邻的 $\mathbf V^{-1} \mathbf V$ 逐对抵消），对级数 :eqref:`eq_mdl-ode-matrix-exp-series` 求和即得

<!--en:77e474f4-->
特征值一节曾引用这一公式并将展开留给本节。它表明系统完全解耦：将初值按特征基展开为 $\mathbf{x}_0 = \sum_j c_j \mathbf{v}_j$，则

<!--en:bd858bd3-->
沿每个特征方向，系统都是标量方程 $\dot{x} = \lambda_j x$，彼此独立演化。每一项 $c_je^{\lambda_jt}\mathbf v_j$ 称为系统的一个**模态**（mode）。

<!--en:dbce9cfe-->
对螺旋系统，我们有比一般公式更简便的做法。它的矩阵是一个和 $\mathbf A=-\tfrac12\mathbf I+\mathbf K$，我们希望像实数 $e^{p+q}=e^pe^q$ 那样拆开指数。对矩阵而言，当 $\mathbf P\mathbf Q=\mathbf Q\mathbf P$ 时 $e^{\mathbf P+\mathbf Q}=e^{\mathbf P}e^{\mathbf Q}$ 成立，因为此时 $(\mathbf P+\mathbf Q)^k$ 可像实数一样按二项式定理展开。单位矩阵与任意矩阵可交换，因此 $e^{\mathbf At}=e^{-t/2}e^{\mathbf Kt}$。由于 $\mathbf K^2=-\mathbf I$，$\mathbf K$ 的幂次在 $\mathbf I,\mathbf K,-\mathbf I,-\mathbf K$ 间循环，$e^{\mathbf Kt}$ 的级数拆为偶次项与奇次项，恰好是 $\cos t$ 与 $\sin t$ 的级数：

<!--en:df743f23-->
流按 $e^{-t/2}$ 收缩并旋转 $t$ 弧度，与我们直接从向量场得出的结果完全一致。从 $\mathbf x_0=(2,0)$ 出发，在 $t=2$ 时状态为 $e^{-1}(2\cos2,\,2\sin2)=(-0.306,\,0.669)$，长度为 $2e^{-1}=0.736$。尽管这个 $\mathbf A$ 的特征向量与特征值 $-0.5\pm\mathrm i$ 都是复数，乘积 $\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ 依然是实矩阵。

<!--en:bea92a39-->
需要留心的是：当两个矩阵不可交换时，这一拆分失效。取 $\mathbf P=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ 与 $\mathbf Q=\mathbf P^\top$，两者平方均为零，于是 $e^{\mathbf P}e^{\mathbf Q}=(\mathbf I+\mathbf P)(\mathbf I+\mathbf Q) =\left(\begin{smallmatrix}2&1\\1&1\end{smallmatrix}\right)$，而 $e^{\mathbf P+\mathbf Q}$ 的两条对角元均为 $\cosh1\approx1.54$。

<!--en:0efa22f7-->
还有第三条通往 $e^{\mathbf At}$ 的路径，既无需级数也无需特征向量：当 $n\to\infty$ 时的复利极限 $(\mathbf I+t\mathbf A/n)^n$。每个因子沿向量场推进一小段时间 $t/n$。这一极限收敛有多快？在特征基下该乘积为 $\mathbf V\,\mathrm{diag}\bigl((1+\lambda_jt/n)^n\bigr)\mathbf V^{-1}$，只需考察单个特征值。由 $\log(1+z)=z-z^2/2+\cdots$，有

<!--en:cfd8262b-->
因此每个 $(1+\lambda_jt/n)^n$ 都趋于 $e^{\lambda_jt}$，相对误差约为 $|\lambda_jt|^2/(2n)$。对 $t=2$ 处的螺旋系统，两个特征值的这一比例均为 $2.5/n$，且 $|e^{\lambda t}|=e^{-1}$，预测误差约为 $0.9/n$。下面的代码单元用特征分解计算 $e^{\mathbf At}$，并在三个 $n$ 值下将其与复利近似对比。

<!--en:8fe34dd5-->
状态 $(-0.3062,\,0.6690)$ 与长度 $0.735759$ 与手算完全一致。复利近似按预测速率收敛，丝毫不快：最大元素误差乘以 $n$ 后从 $n=2^{10}$ 到 $n=2^{24}$ 始终停在 $0.90$。这就是带矩阵利率的复利——作为指数的定义很清晰，作为计算方法却很拙劣：经过近 1,700 万次复利计息后，误差仍有 $5\times10^{-8}$。

<!--en:306500e0-->
### 从特征值判断稳定性

<!--en:0aca417e-->
解耦形式让我们一眼就能看出线性系统是否趋于平稳。将每个特征值写作 $\lambda_j = a_j + \mathrm i\, b_j$。由于 $e^{\mathrm i b_jt}=\cos b_jt+\mathrm i\sin b_jt$ 模长为 1，该模态的幅值为 $|e^{\lambda_j t}| = e^{a_j t}$。实部决定增长或衰减，虚部决定旋转。对可对角化矩阵 $\mathbf A$，由此得到如下分类：

<!--en:d3a7b15d-->
* 若对所有 $j$ 均有 $\operatorname{Re}\lambda_j < 0$，则每个模态都衰减，从任意起点出发均有 $\mathbf{x}(t) \to \mathbf{0}$：原点是**渐近稳定的**（asymptotically stable）。衰减速率由最慢的模态 $-\max_j \operatorname{Re}\lambda_j$ 决定。

<!--en:99178dfa-->
* 若存在某个 $j$ 满足 $\operatorname{Re}\lambda_j > 0$，则该模态呈指数增长，凡沿 $\mathbf v_j$ 有分量的起点都会逃逸：原点是**不稳定的**（unstable）。

<!--en:97cb202f-->
* 介于两者之间，满足 $\operatorname{Re}\lambda_j=0$ 的模态既不增长也不衰减，像旋转那样静止或永续绕圈。

<!--en:a85812f1-->
一对共轭复特征值 $a\pm\mathrm ib$ 对应一般速率的螺旋：以角速度 $b$ 旋转，并按 $a$ 的符号衰减或增长。为看清这一点，将 $\lambda=a+\mathrm ib$ 的特征向量写作 $\mathbf v=\mathbf p+\mathrm i\mathbf q$，其中实向量 $\mathbf p,\mathbf q$ 线性无关（因 $b\ne0$）。$\mathbf A\mathbf v=(a+\mathrm ib)\mathbf v$ 的实部与虚部分别为

<!--en:577c02aa-->
因此 $\mathbf A$ 将 $\mathbf p$ 与 $\mathbf q$ 张成的平面映回自身，在基 $(\mathbf q,\mathbf p)$ 下表现为矩阵 $a\mathbf I+b\mathbf K$。前面螺旋的计算随即给出

<!--en:bf71c9cc-->
即乘以 $e^{at}$ 的缩放与转角 $bt$ 的旋转的复合。在离散时间下迭代同一矩阵块的情形见 :numref:`subsec_mdl-complex-rotation`。

<!--en:89cabb74-->
二维情形共有六种相图，:numref:`fig_mdl-dyn-phase-portraits` 各绘一幅。特征值为实数时，原点是**稳定节点**（stable node，两特征值皆负）、**不稳定节点**（unstable node，皆正）或**鞍点**（saddle，一正一负）。特征值为共轭复对时，原点是**稳定螺旋**（stable spiral）、**不稳定螺旋**（unstable spiral），或在实部为零时为**中心**（center）。（零特征值未列入：它会留下一整条静止点组成的直线。）稳定螺旋正是我们的贯穿算例。

<!--en:e6d676d3-->
![六种平面线性系统。上排为实特征值：稳定节点（皆负）、不稳定节点（皆正）与鞍点（异号），虚线标出特征方向，轨迹沿其进入或离开。下排为共轭复对 $a\pm\mathrm{i}b$：稳定螺旋（$a<0$）、不稳定螺旋（$a>0$）与中心（$a=0$，闭合轨道）。](../img/mdl-dyn-phase-portraits.svg)

<!--en:7f1b4832-->
模型训练中最常遇到的是上排。二次损失 $\tfrac12\mathbf x^\top\mathbf H\mathbf x$ 上的连续时间梯度下降对应线性场 $\dot{\mathbf x}=-\mathbf H\mathbf x$，而对称矩阵 $\mathbf H$ 的特征值全为实数，因此这类损失只产生节点与鞍点。旋转需要非梯度向量场，例如极简 GAN 中的两个博弈者，它们围绕均衡点在中心轨道上盘旋（:numref:`sec_gan_convergence`）。

<!--en:cf9a38ab-->
当 $\mathbf A$ 缺乏足够特征向量而不可对角化时，模态会带上多项式因子 $t^ke^{\lambda t}$。它们只改变虚轴上特征值的稳定性判定，练习 :exref:`ex_mdl-odes-solvers-repeated-eigenvalue` 演练了最简情形。

<!--en:abbd8d90-->
### 带输入的线性系统

<!--en:5d616bcb-->
至此系统尚未受到外部推动。读取序列的状态空间模型（:numref:`sec_ssm`）其状态服从带输入 $\mathbf u(t)$ 的线性方程，输入经矩阵 $\mathbf B$ 注入状态：

<!--en:f5cf7235-->
矩阵指数同样能求解该方程，且只需一个观察即可得出解。没有输入时，量 $e^{-\mathbf At}\mathbf x(t)$ 静止在 $\mathbf x_0$——它相当于把状态沿自由运动拉回时刻 $0$。有输入时，它移动的快慢完全取决于输入的推动。事实上，由 $\tfrac{d}{dt}e^{-\mathbf At}=-e^{-\mathbf At}\mathbf A$ 及乘积法则可得 $\tfrac{d}{dt}\bigl(e^{-\mathbf At}\mathbf x\bigr) =e^{-\mathbf At}(\dot{\mathbf x}-\mathbf A\mathbf x) =e^{-\mathbf At}\mathbf B\mathbf u$，右端不再含 $\mathbf x$。从 $0$ 积分到 $t$ 再左乘 $e^{\mathbf At}$，即得

<!--en:31f4da8a-->
这称为**常数变易公式**（variation of constants），意指自由解 $e^{\mathbf At}\mathbf x_0$ 中的常数 $\mathbf x_0$ 允许随时间变化。当前状态等于衰减后的初值加上所有历史输入（每个输入按其到达至今的时间衰减）。

<!--en:cfb77810-->
序列模型每步只接收一个样本，而非连续时刻的输入。将时间切分为长度为 $h$ 的步长，网格时刻为 $t_n=nh$、网格状态为 $\mathbf x_n=\mathbf x(t_n)$，并假设输入在每步内保持恒定：在 $s\in[t_n,t_n+h)$ 上 $\mathbf u(s)=\mathbf u_n$，这称为*零阶保持*（zero-order hold）。将 :eqref:`eq_mdl-ode-variation-of-constants` 应用于从时刻 $t_n$、状态 $\mathbf x_n$ 出发的单步：常数 $\mathbf u_n$ 可移出积分，令 $\tau=t_{n+1}-s$ 后剩下与步数无关的同一矩阵 $\int_0^he^{\mathbf A\tau}d\tau$。网格状态因此严格服从线性递推，没有任何近似：

<!--en:c336ec23-->
其中最后一种形式要求 $\mathbf A$ 可逆。在一维情形下，它们分别为 $\bar a=e^{h\lambda}$ 与 $\bar b=(e^{h\lambda}-1)\,b/\lambda$，正是 :numref:`subsec_zoh` 中状态空间模型所依托的系数（那里步长记作 $\Delta$，状态记作 $h$）。

<!--en:52c33c5b-->
需要牢记的关键事实是：只要 $\operatorname{Re}\lambda<0$，对*任意*步长 $h>0$ 均有 $|e^{h\lambda}|=e^{h\operatorname{Re}\lambda}<1$——只要原方程稳定，精确递推就无条件稳定。不妨对比单次复利因子 $1+h\lambda$（沿向量场直走时间 $h$ 而不回头看）。在 $\dot x=-50x$ 上取 $h=0.05$，精确因子为 $e^{-2.5}=0.08$，而 $1+h\lambda=-1.5$ 不仅翻转状态符号，还将其放大。按这种方式沿场推进正是欧拉法，:numref:`sec_mdl-euler-runge-kutta` 将展示因子 $-1.5$ 对训练过程的破坏。

<!--en:099e5971-->
递推仅在输入步内恒定时才精确，而序列模型读取的是在采样点间不断变化的信号。保持假设带来的误差有多大？下面的代码单元在 $x(0)=1$ 到 $T=2$ 上对 $\dot x=\lambda x+\sin t$ 运行标量递推（每步将输入保持在步首取值），并与闭式解对比；分别测试慢模态 $\lambda=-1$ 与快模态 $\lambda=-50$，并将 $1+h\lambda$ 打印在精确因子 $e^{h\lambda}$ 旁。

<!--en:7c3dea74-->
递推本身不做任何近似，唯一误差来自假定正弦波在每步内静止的保持近似。该误差大致与步长成正比：$\lambda=-1$ 时在 $h=0.5$、$0.1$ 和 $0.02$ 处分别为 $0.068$、$0.0097$ 和 $0.0018$。最值得细看的是 $\lambda=-50$、$h=0.5$ 这一行——步长是状态遗忘时间 $1/|\lambda|$ 的二十五倍，精确因子为 $1.4\times10^{-11}$，误差仅 $0.0016$，而因子 $1+h\lambda=-24$ 早已令状态爆破。:numref:`subsec_zoh` 的模型正建立在这一性质之上：只要衰减率为负，训练选出的任何步长都不会令递推发散。

<!--en:dd19c715-->
### 瞬态增长

<!--en:30c707b9-->
用特征值判定稳定性还需补充一条警示：即便每个模态都衰减、状态最终归零，其长度 $\|\mathbf x(t)\|$ 在途中也未必单调递减。一个上三角矩阵就能展示这一点：

<!--en:9bc15eb9-->
它的特征值为 $-1$ 与 $-2$，均为负。第二行只涉及 $x_2$，因此 $x_2(t)=e^{-2t}$。第一行随之成为带输入的衰减方程 $\dot x_1=-x_1+10e^{-2t}$，由 :eqref:`eq_mdl-ode-variation-of-constants` 得

<!--en:e086a4b3-->
第一坐标从 $0$ 起步并持续上升，直到导数 $10(2e^{-2t}-e^{-t})$ 在 $e^{-t}=\tfrac12$ 处归零。在 $t=\log2\approx0.69$ 处，它达到 $10(\tfrac12-\tfrac14)=2.5$，同时 $x_2=\tfrac14$，于是初始长度为 $1$ 的状态此时长度升至 $\sqrt{2.5^2+0.25^2}\approx2.51$。此后 $x_1$ 才开始衰减，长期表现如较慢模态 $10e^{-t}$（:numref:`fig_mdl-dyn-nonnormal-transient`）。

<!--en:d21267ac-->
![从 $\mathbf x_0=(0,1)$ 出发的上三角系统状态长度 $\|\mathbf x(t)\|$（对数纵轴）。它先在 $t=\log 2$ 处攀升至 $2.51$，随后按 $10e^{-t}$ 衰减。虚线为 $\boldsymbol\Lambda=\mathrm{diag}(-1,-2)$ 的 $\|e^{\boldsymbol\Lambda t}\|_2=e^{-t}$，即同特征值对角矩阵下单位初值在时刻 $t$ 可能达到的最大长度。两条曲线最终斜率相同，而这正是特征值所能决定的全部。](../img/mdl-dyn-nonnormal-transient.svg)

<!--en:c485631a-->
其原因与 :numref:`subsec_mdl-transient-growth` 详细讨论的离散时间情形相同：特征向量 $\mathbf v_1=(1,0)$ 与 $\mathbf v_2=(0.995,\,-0.0995)$ 张成的直线夹角仅 $5.7^\circ$，因此短向量 $\mathbf x_0=10.0\,\mathbf v_1-10.05\,\mathbf v_2$ 是两个长向量之差。两者按不同速率衰减，抵消在两者都消逝之前便被打破。特征值给出的是渐近衰减率，而非瞬态幅度。面对训练曲线时值得记住这一点：最终收敛的动量法训练在最初几步也可能先上升（练习 :exref:`ex_mdl-odes-solvers-transient-growth`）。

<!--en:ae06ad0c-->
### 不动点处的线性化

<!--en:4fd8dcc1-->
极少数非线性向量场有闭式解，但在场值为零的点附近，它们的行为近似于线性场。自治向量场的**不动点**（fixed point）是满足 $\mathbf f(\mathbf x^\star)=\mathbf 0$ 的状态 $\mathbf x^\star$：置于该处的粒子永不移动。对连续可微的 $\mathbf f$ 与微小位移 $\boldsymbol\delta(t)=\mathbf x(t)-\mathbf x^\star$，泰勒定理（:numref:`sec_mdl-multivariable_calculus`）给出

<!--en:a98974d9-->
在不动点附近，向量场就是其雅可比矩阵 $\mathbf J$ 对应的线性场，加上一个比位移衰减更快的余项。我们能忽略这个余项吗？大多数情况下可以。若 $\mathbf J$ 没有实部为零的特征值，则称该不动点为**双曲不动点**（hyperbolic fixed point）。对于双曲不动点，Hartman–Grobman 定理 :cite:`Hartman.1960,Grobman.1959`（此处直接引用不作证明）指出：在 $\mathbf x^\star$ 附近，非线性场的轨迹在相差连续坐标变换的意义下与 $\dot{\boldsymbol\delta}=\mathbf J\boldsymbol\delta$ 相同。因此雅可比矩阵的特征值按前述分类决定了局部稳定性。

<!--en:0dff507b-->
对连续时间梯度下降 $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$，这是用新语言重述的熟悉结论：不动点即损失的临界点，雅可比矩阵即负海森矩阵 $-\mathbf H$。因此各方向曲率为正的极小点是稳定节点，损失的鞍点是流的鞍点。

<!--en:e3d2063f-->
阻尼单摆是我们详细剖析的一个非线性向量场。选取使重力加速度与摆长之比 $g/\ell$ 等于 1 的时间单位，摆角 $\phi$（从最低点起算）满足 $\ddot\phi=-\sin\phi-c\dot\phi$，其中阻尼系数 $c\ge0$。引入角速度 $\omega=\dot\phi$ 将其改写为一阶系统，并附上其雅可比矩阵：

<!--en:24a31142-->
不动点满足 $\omega=0$ 且 $\sin\phi=0$：悬于底部的 $\phi=0$ 与倒立平衡的 $\phi=\pi$。

<!--en:60785559-->
* 在底部，$\mathbf J$ 的特征多项式为 $\lambda^2+c\lambda+1$，当 $c<2$ 时根为 $\lambda=-c/2\pm\mathrm i\sqrt{1-c^2/4}$。在 $c=0.5$ 时根为 $-0.25\pm0.97\,\mathrm i$，是稳定螺旋。这正是释放单摆后的衰减振荡：以约 $2\pi/0.97$ 的周期摆动，同时振幅按 $e^{-t/4}$ 衰减。

<!--en:cc525fe9-->
* 在顶部，特征多项式为 $\lambda^2+c\lambda-1$，根 $(-c\pm\sqrt{c^2+4})/2$ 之积为 $-1$，因此对任意 $c$ 总是一正一负。在 $c=0.5$ 时根为 $0.78$ 与 $-1.28$，是鞍点。只有位于某条特定曲线上的起点会趋近顶部——正如以恰到好处的速度甩起的单摆，最终像竖立在笔尖上的铅笔一样停在顶端。

<!--en:366728f2-->
同样的计算——雅可比矩阵及其特征值——可以给任何光滑场的不动点分类，只有一个例外：当没有正实部特征值但存在落在虚轴上的特征值时，线性化无法判定稳定性。向量场 $\dot x=-x^3$ 与 $\dot x=x^3$ 在原点处的雅可比均为 $0$，前者稳定，解为 $x(t)=x_0/\sqrt{1+2x_0^2t}\to0$；后者则在 $t=1/(2x_0^2)$ 处逃逸至无穷大。

<!--en:c4e36fcf-->
我们之所以能区分这两者，仅因为它们可解。1892 年 Lyapunov 提出无需解出方程就能判定这类情形的思想：寻找一个运动只能使其减小的量。不动点 $\mathbf x^\star$ 的 **Lyapunov 函数**（Lyapunov function）是状态的连续可微函数 $V$，满足 $V(\mathbf x^\star)=0$ 且在附近其他各点 $V(\mathbf x)>0$，同时其值沿任意轨迹不上升：

<!--en:876dacfc-->
中间式子来自链式法则，只需要向量场而无需轨迹。从 $V$ 很小处出发的状态永远到不了 $V$ 更大的地方，因此停留在 $\mathbf x^\star$ 附近：该不动点稳定。若在 $\mathbf x^\star$ 之外不等号严格成立，则附近状态收敛于它。对前述两个三次场取 $V(x)=x^2$，其导数为 $2x\dot x$：在 $\dot x=-x^3$ 下为 $-2x^4$，原点稳定；在 $\dot x=x^3$ 下为 $+2x^4$，$x^2$ 沿每条轨迹增长，原点不稳定。

<!--en:6b03b1f3-->
实际上我们早已用过这一思想。对螺旋系统，长度平方 $V=\|\mathbf x\|^2$ 满足 $\dot V=-V$。对连续时间梯度下降，损失函数减去孤立极小点处的值就是该极小点附近的 Lyapunov 函数，因为 $\tfrac{d}{dt}\mathcal L=\nabla\mathcal L^\top\dot{\mathbf x}=-\|\nabla\mathcal L\|^2$（练习 :exref:`ex_mdl-odes-solvers-gradient-flow-orbits`）。单摆也有机械能 $E=\tfrac12\omega^2+1-\cos\phi$（动能加势能），在底部为零，变化率为

<!--en:7ad57f3f-->
阻尼只会耗散能量。这一结论对任意幅度的摆动都成立，即便远离底部、雅可比矩阵已无能为力。此处不等号不严格，因为每次摆至折返点（$\omega=0$）时能量瞬时静止；证明阻尼单摆最终仍会停下需要再补一步论证，此处从略。雅可比矩阵自带现成套路，而 Lyapunov 函数没有——它需要凭直觉构造，能量或损失通常是最先尝试的候选。

<!--en:2f244db9-->
至此都是公式在完成全部工作。对于由神经网络给出的向量场，根本没有闭式公式，计算机只能一步步推进：读箭头、走一小步、再读箭头。这样的离散步会偏离真实轨迹多远？它们是否会在原方程本来表现良好的地方失效？

<!--en:30ac03ff-->
## 小结

<!--en:6323980f-->
常微分方程在空间每一点指定速度，首要问题是这一规则能否唯一确定运动。当向量场全局利普希茨连续时答案是肯定的：过每一点无论正向还是逆向都恰有一条轨迹，因此流映射构成双射，模型可以由向量场良定义。线性系统由 $e^{\mathbf At}=\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ 求解：特征值实部决定衰减与否，虚部决定旋转。在每步内保持输入恒定会将方程化为精确递推，且只要原方程稳定，该递推在任意步长下都稳定。特征值决定长期衰减速率而非瞬态幅度，并在双曲不动点处通过雅可比矩阵给非线性场分类。在雅可比矩阵无法判定或位移较大之处，Lyapunov 函数（如能量或损失等沿轨迹绝不上升的量）接过重任。但当闭式公式不存在时，以上理论尚不能算出具体轨迹。

<!--en:2294243a-->
## 练习

<!--en:9dc8c524-->
1. **一个指数，两种失效**。考虑 $\alpha>0$ 时的 $\dot x=|x|^\alpha$。
    1. 对 $0<\alpha<1$，求所有满足 $x(0)=0$ 的解，并检验 $\alpha=\tfrac12$ 给出 :numref:`fig_mdl-dyn-uniqueness-fan` 中的扇形解。Picard–Lindelöf 定理的哪条假设失效，在何处失效？
    1. 对 $\alpha=1$ 定理适用。利普希茨常数 $L$ 是多少？从 $x(0)=0$ 出发的解是什么？
    1. 对 $\alpha>1$ 且 $x_0>0$，仿照正文求解 $\dot x=x^2$ 的方式求解该方程（对 $x^{1-\alpha}$ 求导），求出解抵达无穷大的时刻。此刻哪条假设失效？证明从 $x(0)=0$ 出发的解依然唯一。（两条解在短时间内都留在 $|x|\le1$ 内，那里场的利普希茨常数为 $\alpha$；在短区间上应用证明的唯一性步骤，再不断重启。）
    1. 在 $\alpha=\tfrac12$ 情形下逆转时间。方程 $\dot x=-\sqrt x$（$x\ge0$）在合适单位下描述底部有孔的水桶排水时的水位（Torricelli 定律）。证明每条解都在有限时间内到达 $0$ 并停留在那里。一只空水桶无法透露它何时排空：流映射推论的哪条断言在此失效？
   :exlabel:`ex_mdl-odes-solvers-uniqueness-exponent`

<!--en:c275d724-->
1. **轨迹的分离**。考虑形如 $\mathbf{f}(\mathbf{x}) = \mathbf W_2 \tanh(\mathbf W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$ 的向量场，即神经 ODE 所积分的那类向量场（:numref:`sec_mdl-neural-odes-cnf`）。
    1. 证明 $\mathbf{f}$ 在谱范数下利普希茨连续，常数为 $L = \|\mathbf W_2\|\,\|\mathbf W_1\|$。证明用到了 $\tanh$ 的哪条性质？把 $\tanh$ 换成 ReLU 后该界会改变吗？
    1. 设 $\mathbf{x}(t)$ 与 $\mathbf{y}(t)$ 是利普希茨常数为 $L$ 的自治向量场的两条轨迹。对 $\|\mathbf{x}(t) - \mathbf{y}(t)\|^2$ 求导并证明

       $$
       e^{-Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\|
       \le \|\mathbf{x}(t) - \mathbf{y}(t)\|
       \le e^{Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\| .
       $$

       下界对从不同点出发的两条轨迹意味着什么？上下界合在一起对 $\Phi_T$ 及其逆映射的利普希茨常数意味着什么？
   :exlabel:`ex_mdl-odes-solvers-trajectory-separation`

<!--en:7a64e5f0-->
1. **重特征值**。实 $\lambda$ 对应的矩阵 $\mathbf A=\left(\begin{smallmatrix}\lambda&1\\0&\lambda\end{smallmatrix}\right)$ 只有一个特征值且仅有一个特征方向，因此 :eqref:`eq_mdl-ode-matrix-exp-eig` 不适用。
    1. 写作 $\mathbf A=\lambda\mathbf I+\mathbf N$ 并利用 $\mathbf N^2=\mathbf 0$ 证明 $e^{\mathbf At}=e^{\lambda t}\left(\begin{smallmatrix}1&t\\0&1\end{smallmatrix}\right)$。此处为何可以拆分指数？
    1. 从 $\mathbf x_0=(0,1)$ 出发，第一坐标为 $te^{\lambda t}$。对 $\lambda<0$，求其峰值及达到峰值的时刻。对哪个 $\lambda$，因子 $t$ 会改变仅由 $\lambda$ 符号给出的稳定性判定？
    1. 让 :numref:`subsec_mdl-ode-transient-growth` 中矩阵的两个特征值彼此逼近。对 $\left(\begin{smallmatrix}-1&10\\0&-1-\varepsilon\end{smallmatrix}\right)$ 与 $\mathbf x_0=(0,1)$，计算 $x_1(t)$ 及其在 $\varepsilon\to0$ 时的极限。在这一极限下两个特征方向间的夹角发生什么变化？这说明了不可对角化矩阵的什么性质？
   :exlabel:`ex_mdl-odes-solvers-repeated-eigenvalue`

<!--en:6c7425ef-->
1. [code] **零阶保持**。考虑 $\lambda<0$ 的标量方程 $\dot x=\lambda x+b\,u(t)$。（:numref:`sec_ssm` 中关于离散化规则的练习将零阶保持与把该方程化为递推的另外三种方式作比较。）
    1. 将 :eqref:`eq_mdl-ode-zoh` 特化到一维，得到 $\bar a=e^{h\lambda}$ 与 $\bar b=(e^{h\lambda}-1)\,b/\lambda$，并求 $\lambda\to0$ 时 $\bar b$ 的极限。证明对常值输入，递推与原方程收敛到同一个值。
    1. 在变化输入的采样点 $u(t_n)$ 上，递推求解的是由阶梯函数驱动的方程。论证该阶梯函数平均而言相当于把输入延迟了 $h/2$，并由此推出在 $h$ 的一阶精度下时刻 $T$ 的误差大小为 $\tfrac h2\bigl|\int_0^Te^{\lambda(T-s)}\,b\,u'(s)\,ds\bigr|$。对 $\lambda=-1$、$b=1$、$u=\sin$ 与 $T=2$ 计算该值，看看它与 :numref:`subsec_mdl-ode-driven-linear` 代码单元为 $\lambda=-1$ 打印的三个误差有多接近？
    1. 修改该小节的代码单元，改为在每步中点 $u(t_n+h/2)$ 处采样输入。此时 $\lambda=-1$ 的误差随 $h$ 如何下降，原因何在？
   :exlabel:`ex_mdl-odes-solvers-zero-order-hold`

<!--en:af708a52-->
1. [code] **瞬态增长与非正规性**。● 正文展示了一个存在瞬态增长的矩阵。本题考察增长如何依赖于特征向量之间的夹角，并在动量法中再次遇见它。
    1. 对 $\mathbf A_\nu=\left(\begin{smallmatrix}-1&\nu\\0&-2\end{smallmatrix}\right)$ 与 $\mathbf x_0=(0,1)$，证明 $x_1(t)=\nu(e^{-t}-e^{-2t})$，并求 $x_1$ 的峰值及其出现时刻。数值求出使 $\|\mathbf x(t)\|$ 曾超过 $\|\mathbf x_0\|$ 的最小 $\nu$。
    1. 计算 $\mathbf A_\nu$ 两个特征向量之间的夹角作为 $\nu$ 的函数，将 $\mathbf x_0$ 在特征基下展开，并用两个大分量抵消被打破来解释瞬态增长。
    1. 对 $\nu=1,5,10,20$ 数值计算 $\max_t\|e^{\mathbf A_\nu t}\|_2$，并与从 $(0,1)$ 出发轨迹的峰值对比。为何前者绝不可能小于后者？
    1. $\mathcal L(x)=\tfrac\lambda2x^2$ 上的重球动量法对应递推 $x_{k+1}=(1+\beta-\eta\lambda)x_k-\beta x_{k-1}$，:numref:`sec_mdl-euler-runge-kutta` 的练习 :exref:`ex_mdl-odes-solvers-heavy-ball-ode` 将从阻尼振子导出它。该递推是线性映射 $(x_{k+1},x_k)=\mathbf M(x_k,x_{k-1})$，其中 $\mathbf M=\left(\begin{smallmatrix}1+\beta-\eta\lambda&-\beta\\1&0\end{smallmatrix}\right)$。证明 $\mathbf M$ 不是正规矩阵，即 $\mathbf M\mathbf M^\top\ne\mathbf M^\top\mathbf M$（正规矩阵的特征向量正交且无瞬态增长，:numref:`subsec_mdl-transient-growth`）。取 $\beta=0.9$，计算它在 $\eta\lambda=0.1$ 与 $\eta\lambda=3$ 处的特征值，并检验两种情形下特征值的模均为 $\sqrt\beta\approx0.95$。从静止 $x_0=x_{-1}=1$ 运行两者。哪一次运行中 $\|(x_{k+1},x_k)\|$ 先增长后衰减？持续了多少步、峰值多高？第一步损失发生了什么？这对于“把动量法最初几步当作发散”有何启示？
   :exlabel:`ex_mdl-odes-solvers-transient-growth`

<!--en:8c220ea4-->
1. **梯度流不可能绕圈**。设 $\mathcal L$ 二阶连续可微且有下界，考虑梯度流 $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$。
    1. 证明 $\tfrac{d}{dt}\mathcal L(\mathbf x(t))=-\|\nabla\mathcal L(\mathbf x(t))\|^2$。由此推出没有轨迹能回到曾经离开的点，因此梯度流不存在闭合轨道，也不存在中心。
    1. 将该恒等式从 $0$ 积分到 $T$，证明 $\min_{t\le T}\|\nabla\mathcal L(\mathbf x(t))\|^2\le(\mathcal L(\mathbf x_0)-\inf\mathcal L)/T$。该界不需要对损失作哪些假设？
    1. 博弈 $\min_{x_1}\max_{x_2}x_1x_2$ 中，$x_1$ 下降而 $x_2$ 上升以改变 $x_1x_2$，其向量场为 $\dot x_1=-x_2$、$\dot x_2=x_1$，即旋转矩阵 $\mathbf K$。证明该向量场不是任何函数的负梯度（比较 $\partial f_1/\partial x_2$ 与 $\partial f_2/\partial x_1$）。结合 (a)，这揭示了单损失训练与双人对抗训练之间怎样的本质区别？
   :exlabel:`ex_mdl-odes-solvers-gradient-flow-orbits`

<!--en:08d9d6ed-->
1. **线性化的局限**。
    1. 向量场 $\dot x=x^2$ 在原点处的雅可比与正文中两个三次场一样都是 $0$。:numref:`sec_mdl-ode-existence-uniqueness` 的解对任意起点 $x_0$ 均成立。找出状态趋近原点的所有起点。原点是稳定的、不稳定的，还是仅从一侧稳定？Hartman–Grobman 定理对这三个向量场各自说了什么？
    1. 对阻尼单摆，求底部静止点从螺旋变为节点的临界阻尼 $c$。草绘 $c=0.5$、$c=2$ 与 $c=4$ 时底部附近的相图，并描述每种情形下释放单摆后的运动。
    1. 损失 $\mathcal L(w_1,w_2)=\tfrac12(w_1w_2-1)^2$ 对应极简深度线性网络——两个权重之积拟合目标 $1$。写出其梯度流 $\dot{\mathbf w}=-\nabla\mathcal L(\mathbf w)$，找出所有不动点并给原点分类。证明在曲线 $w_1w_2=1$ 的每一点上，雅可比矩阵的特征值均为 $0$ 与 $-(w_1^2+w_2^2)$。为什么一条不动点曲线上的任何点都不可能是双曲的？那个负特征值依然告诉了你什么？
   :exlabel:`ex_mdl-odes-solvers-linearization-limits`

<!--en:da2ea984-->
[讨论](https://d2l.discourse.group/t/36837)

<!--en:e7f22f91-->
常微分方程、相图与流<br>**向量场 · Picard–Lindelöf 唯一性 · 流双射 · 矩阵指数 · 相图**

<!--en:4e05de68-->
::: {.slide title="速度场何时决定唯一运动？"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:654a794b-->
- **全局利普希茨（$\dot{x} = -x, x_0 = 1$）**：在整个 $[0, T]$ 上存在唯一解 $x(t) = e^{-t}$，定义可逆流 $\Phi_t(x_0) = e^{-t}x_0$。

<!--en:1979111b-->
- **非利普希茨（$\dot{x} = \sqrt{|x|}, x_0 = 0$）**：无穷多条解 $x_c(t) = (t-c)^2/4$ 从 $0$ 处分叉，破坏唯一性与可逆性。

<!--en:90374138-->
- **仅局部利普希茨（$\dot{x} = x^2, x_0 > 0$）**：局部唯一，但在有限时间 $t^\star = 1/x_0$ 爆破至 $\infty$。

<!--en:09fd35c3-->
::: {.slide title="基本运动：指数衰减与旋转"}

<!--en:b47479c8-->
[基本构件]{.kicker}

<!--en:b2ec6167-->
- **径向衰减（$\dot{x} = -x$）**：速度朝原点方向且与距离成正比，将长度收缩为 $|x(t)| = e^{-t}|x_0|$。

<!--en:942c478a-->
- **正交旋转（$\dot{\mathbf{x}} = \mathbf{K}\mathbf{x}$，$\mathbf{K} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$）**：因 $\mathbf{x}^\top\mathbf{K}\mathbf{x} = 0$，速度垂直于位置，以单位角速度旋转且保持长度 $\frac{d}{dt}\|\mathbf{x}\|^2 = 0$。

<!--en:c054243a-->
- **合成平面螺旋（$\mathbf{A} = -\tfrac12\mathbf{I} + \mathbf{K}$）**：特征值 $\lambda = -0.5 \pm \mathrm{i}$，按 $e^{-t/2}$ 衰减并以 $1\text{ rad/s}$ 旋转。

<!--en:d33fce0d-->
::: {.slide title="贯穿算例：衰减加旋转构成螺旋"}

<!--en:884f9431-->
[向量场]{.kicker}

<!--en:49299a46-->
将一半衰减率与单位旋转相加，得到贯穿全节的平面系统 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$：

<!--en:da3aab77-->
- **系统矩阵**：$\mathbf{A} = -\tfrac{1}{2}\mathbf{I} + \mathbf{K} = \left(\begin{smallmatrix}-0.5 & -1 \\ 1 & -0.5\end{smallmatrix}\right)$。

<!--en:9e1a3119-->
- **长度演化**：旋转项 $\mathbf{K}$ 保持长度，而 $-\tfrac{1}{2}\mathbf{I}$ 收缩长度：
  $$\frac{d}{dt}\|\mathbf{x}\|^2 = 2\,\mathbf{x}^\top \mathbf{A}\mathbf{x} = -\|\mathbf{x}\|^2$$

<!--en:7fa8a8fd-->
- **螺旋轨迹**：范数按 $\|\mathbf{x}(t)\| = e^{-t/2}\|\mathbf{x}_0\|$ 衰减，同时以 $1$ rad/s 旋转落入不动点 $\mathbf{x}^\star = \mathbf{0}$。

<!--en:baba7de1-->
- **特征值特征**：$\mathbf{A}$ 具有复特征值 $\lambda = -0.5 \pm \mathrm{i}$（实部 $=$ 衰减率 $-\tfrac{1}{2}$，虚部 $=$ 角速度 $\pm 1$）。

<!--en:65c8ab99-->
::: {.slide title="初值问题及其积分形式"}

<!--en:b2ddf5af-->
[形式定义]{.kicker}

<!--en:b21552be-->
一般一阶常微分方程在每个时空点指定速度向量，并配以初始状态：

<!--en:8e5d6e64-->
- **向量场（$\mathbf{f}: \mathbb{R}^d \times \mathbb{R} \to \mathbb{R}^d$）**：为时刻 $t$ 的每个位置 $\mathbf{x}$ 赋予速度箭头 $\mathbf{f}(\mathbf{x}, t)$。当 $\mathbf{f}(\mathbf{x})$ 不依赖 $t$ 时，系统为**自治系统**（箭头静止而粒子运动）。

<!--en:b783c574-->
- **轨迹（$\mathbf{x}(t)$）**：通过 $\mathbf{x}_0$ 的可微曲线，每一瞬时的切向量 $\dot{\mathbf{x}}(t)$ 与局部箭头 $\mathbf{f}(\mathbf{x}(t), t)$ 吻合。

<!--en:fee421ef-->
- **等价积分形式**：由微积分基本定理将两边从 $0$ 积分到 $t$，状态即初值加累积速度：
  $$\mathbf{x}(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\mathbf{x}(s), s)\,ds$$

<!--en:f4144cab-->
::: {.slide title="唯一性何时失效：非利普希茨分叉"}

<!--en:db490683-->
[反例]{.kicker}

<!--en:2d395cab-->
若速度在某点附近变化过于剧烈，单个初值可能派生出无穷多条合法轨迹：

<!--en:2e5e7f0d-->
- **扇形方程**：考虑从静止（$x_0 = 0$）出发的 $\dot{x} = \sqrt{|x|}$。

<!--en:5a1fcc94-->
- **无穷多解**：除 $x(t) \equiv 0$ 外，粒子可在 $0$ 处停留至任意出发时刻 $c \ge 0$ 后沿抛物线离去：
  $$x_c(t) = \begin{cases} 0, & t \le c \\ (t - c)^2 / 4, & t > c \end{cases}$$

<!--en:1693e18f-->
- **根本原因**：当 $x \to 0^+$ 时导数 $\frac{d}{dx}\sqrt{x} = \frac{1}{2\sqrt{x}} \to \infty$，原点附近不存在线性常数 $L$ 满足 $|f(x) - f(0)| \le L|x - 0|$。

<!--en:4f4bfefe-->
::: {.slide title="Picard 迭代：通过积分构造解"}

<!--en:76c65690-->
[构造性存在证明]{.kicker}

<!--en:0417702b-->
**Picard 积分算子** $P$ 将任意连续路径 $\boldsymbol{\varphi}$ 映射为改进后的路径：

<!--en:3501dffe-->
- **不动点等价性**：$\boldsymbol{\varphi} = P\boldsymbol{\varphi}$ 当且仅当 $\boldsymbol{\varphi}$ 是该 ODE 的解。

<!--en:83949e4d-->
- **Banach 压缩**：当 $\mathbf{f}$ 全局 $L$-利普希茨时，取 $\delta = 1/(2L)$ 每步将路径距离减半，$\lceil 2LT \rceil$ 次均匀重启即可覆盖任意时间跨度 $[0, T]$。

<!--en:2cda6d9c-->
::: {.slide title="Picard–Lindelöf 存在唯一性定理"}

<!--en:0fcbf466-->
[核心定理]{.kicker}

<!--en:f041125c-->
向量场变化速率的全局上界使 Picard 算子 $P$ 成为严格压缩映射：

<!--en:e5fa8317-->
**定理（Picard–Lindelöf）**：若 $\mathbf{f}(\mathbf{x}, t)$ 关于 $t$ 连续且关于 $\mathbf{x}$ **全局 $L$-利普希茨**，
$$\|\mathbf{f}(\mathbf{x}, t) - \mathbf{f}(\mathbf{y}, t)\| \le L\,\|\mathbf{x} - \mathbf{y}\| \qquad \text{for all } \mathbf{x}, \mathbf{y} \in \mathbb{R}^d,\; t \in [0, T],$$
则对任意 $\mathbf{x}_0$ 与任意 $T > 0$，$\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$、$\mathbf{x}(0) = \mathbf{x}_0$ 在 $[0, T]$ 上**恰有唯一**解。

<!--en:3667f4ce-->
- **短区间上的压缩性**：以 $d(\boldsymbol{\varphi}, \boldsymbol{\psi}) = \max_{t \le \delta}\|\boldsymbol{\varphi}(t) - \boldsymbol{\psi}(t)\|$ 度量路径距离，将利普希茨常数移入积分得：
  $$d(P\boldsymbol{\varphi}, P\boldsymbol{\psi}) \le \int_0^\delta L\,\|\boldsymbol{\varphi}(s) - \boldsymbol{\psi}(s)\|\,ds \le L\delta\,d(\boldsymbol{\varphi}, \boldsymbol{\psi})$$

<!--en:468633f8-->
- **全局延拓**：取 $\delta = \frac{1}{2L}$ 使每步 Picard 迭代将距离减半，保证 $[0, \delta]$ 上的收敛与唯一性。因 $L$ 全局成立，$\delta$ 与状态无关，$\lceil 2LT \rceil$ 次重启覆盖整个 $[0, T]$。

<!--en:80952ad5-->
::: {.slide title="仅局部利普希茨无全局界：有限时间爆破"}

<!--en:49c0f019-->
[定理的边界]{.kicker}

<!--en:43a03770-->
当 $f(x) = x^2$ 仅*局部*利普希茨（$|x| \le \rho$ 上 $L_\rho = 2\rho$）时，解在有限时间内逃逸至 $+\infty$：

<!--en:036df52c-->
- **定理为何失效**：随着 $x(t)$ 增大，安全 Picard 步长 $\delta_\rho = 1/(2L_\rho) = 1/(4\rho)$ 不断缩小，多次重启的总时间可能有限。它们只能保证局部时间内的解；爆破时刻 $t^\star = 1/x_0$ 可直接由闭式解读出。

<!--en:f72b3a4b-->
::: {.slide title="流映射是空间上的光滑双射"}

<!--en:be301acf-->
[流映射与可逆性]{.kicker}

<!--en:83aadfbc-->
固定全局利普希茨向量场并改变 $\mathbf{x}_0$，即定义**流映射** $\Phi_t(\mathbf{x}_0) = \mathbf{x}(t)$：

<!--en:7c5b9f23-->
- **双射与不相交**：时间反演（$\dot{\mathbf{y}} = -\mathbf{f}(\mathbf{y}, T-s)$）同样全局 $L$-利普希茨，因此不同轨迹在时空中永不相交，$\Phi_T : \mathbb{R}^d \to \mathbb{R}^d$ 是光滑双射。

<!--en:f1777f28-->
::: {.slide title="线性系统与矩阵指数级数"}

<!--en:9b37e004-->
[线性 ODE]{.kicker}

<!--en:68508eaa-->
正如 $\dot{x} = ax$ 的解为 $x(t) = e^{at}x_0$，$d$ 维线性系统 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ 由**矩阵指数**幂级数求解：

<!--en:006ccca1-->
- **处处收敛**：谱范数的次乘性（$\|\mathbf{A}^k\| \le \|\mathbf{A}\|^k$）保证该级数逐项受收敛标量指数 $e^{\|\mathbf{A}\||t|}$ 控制。

<!--en:927b1c1b-->
- **逐项求导**：逐项求导表明 $\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0$ 是唯一的 Picard–Lindelöf 解（$L = \|\mathbf{A}\|_2$）：
  $$\frac{d}{dt}e^{\mathbf{A}t} = \sum_{k=1}^\infty \frac{\mathbf{A}^k t^{k-1}}{(k-1)!} = \mathbf{A}\sum_{j=0}^\infty \frac{(\mathbf{A}t)^j}{j!} = \mathbf{A}e^{\mathbf{A}t}$$

<!--en:367e8dea-->
::: {.slide title="谱解耦为独立特征模态"}

<!--en:54cce930-->
[特征分解]{.kicker}

<!--en:5e432331-->
对角化 $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ 使幂次相消 $(\mathbf{A}t)^k = \mathbf{V}(\boldsymbol{\Lambda}t)^k\mathbf{V}^{-1}$，从而解耦矩阵指数：

<!--en:18568d64-->
- **模态叠加**：将初值展开为 $\mathbf{x}_0 = \sum_{j=1}^d c_j\mathbf{v}_j$，系统解耦为 $d$ 个独立标量指数 $\mathbf{x}(t) = \sum_{j=1}^d c_j e^{\lambda_j t}\mathbf{v}_j$。

<!--en:ecdd5b1d-->
::: {.slide title="平面螺旋的闭式矩阵指数"}

<!--en:0b66c979-->
[可交换矩阵]{.kicker}

<!--en:5529fb2b-->
因 $-\tfrac12\mathbf{I}$ 与 $\mathbf{K}$ 可交换，有 $e^{(-\frac12\mathbf{I} + \mathbf{K})t} = e^{-t/2\mathbf{I}}e^{\mathbf{K}t}$：

<!--en:c79b4d08-->
- **$\mathbf{K}$ 的周期幂次**：由 $\mathbf{K}^2 = -\mathbf{I}$，偶次幂求和得 $\cos t\,\mathbf{I}$，奇次幂求和得 $\sin t\,\mathbf{K}$。

<!--en:9e1dfab1-->
- **不可交换警示**：当 $\mathbf{P}\mathbf{Q} \neq \mathbf{Q}\mathbf{P}$ 时，$e^{\mathbf{P}+\mathbf{Q}} \neq e^{\mathbf{P}}e^{\mathbf{Q}}$。

<!--en:8426aec9-->
::: {.slide title="矩阵复利仅以 O(1/n) 速率收敛"}

<!--en:1b718c47-->
[数值验证]{.kicker}

<!--en:15235b60-->
沿线性场走 $n$ 步长为 $t/n$ 的短步得到复利近似 $(\mathbf{I} + t\mathbf{A}/n)^n \approx e^{\mathbf{A}t}$，每个特征值上的误差由 $\log(1 + z) = z - z^2/2 + \cdots$ 决定：

<!--en:afbe814b-->
::: {.slide title="特征值谱与平面相图"}

<!--en:72437262-->
[稳定性分类]{.kicker}

<!--en:81a2caed-->
将每个特征值写作 $\lambda_j = a_j + \mathrm{i}\,b_j$，模态幅值按 $|e^{\lambda_j t}| = e^{a_j t}$ 缩放并以角速度 $b_j$ 旋转：

<!--en:1043917c-->
- **渐近稳定（$\max_j a_j < 0$）**：所有模态衰减至 $\mathbf{0}$，速率由最慢特征值 $-\max_j \operatorname{Re}\lambda_j$ 决定。

<!--en:57be10ce-->
- **不稳定（$\max_j a_j > 0$）**：任何沿扩张特征向量 $\mathbf{v}_j$ 有分量的初值都呈指数逃逸。

<!--en:53ba49e5-->
- **梯度流与博弈对比**：连续梯度下降 $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ 的海森矩阵 $\mathbf{H}$ 对称，特征值全为实数（只产生节点与鞍点，上排）；GAN 等极小极大博弈具有复特征值，围绕均衡形成中心或螺旋（下排）。

<!--en:a09199eb-->
::: {.slide title="带输入驱动的线性系统与常数变易"}

<!--en:6f1aa65e-->
[状态空间模型]{.kicker}

<!--en:9477a65c-->
在连续时间状态空间模型（SSM）中，外部输入序列 $\mathbf{u}(t)$ 通过输入矩阵 $\mathbf{B}$ 驱动隐状态：

<!--en:98b5fe48-->
- **积分因子（$e^{-\mathbf{A}t}$）**：沿自由运动将状态拉回 $t = 0$，利用乘积法则消去 $\mathbf{A}\mathbf{x}$ 项：
  $$\frac{d}{dt}\left(e^{-\mathbf{A}t}\mathbf{x}(t)\right) = e^{-\mathbf{A}t}\big(\dot{\mathbf{x}}(t) - \mathbf{A}\mathbf{x}(t)\big) = e^{-\mathbf{A}t}\mathbf{B}\mathbf{u}(t)$$

<!--en:7e4e36fb-->
- **常数变易公式**：从 $0$ 积分到 $t$ 并左乘 $e^{\mathbf{A}t}$，将状态表为衰减后的初值加上所有历史输入的卷积：
  $$\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0 + \int_0^t e^{\mathbf{A}(t-s)}\,\mathbf{B}\mathbf{u}(s)\,ds$$

<!--en:80628228-->
::: {.slide title="零阶保持：SSM 的精确离散化"}

<!--en:8b924e9f-->
[精确递推]{.kicker}

<!--en:f4f354e6-->
令输入在每步内保持恒定（在 $[t_n, t_n + h)$ 上 $\mathbf{u}(s) = \mathbf{u}_n$），即得状态空间模型（S4、Mamba）的**精确 ZOH 递推**：

<!--en:6d0092e4-->
- **无条件稳定**：只要 $\operatorname{Re}\lambda < 0$，对*任意*步长 $h > 0$ 均有 $|\bar{a}| = e^{h\operatorname{Re}\lambda} < 1$（在 $\lambda = -50, h = 0.05$ 时，$\bar{a} = e^{-2.5} \approx 0.082$，而欧拉法的 $1 + h\lambda = -1.5$ 发散）。

<!--en:1e1623a0-->
::: {.slide title="在快慢模态上测量零阶保持"}

<!--en:f473cea7-->
[数值实验]{.kicker}

<!--en:7969fa86-->
在步内保持输入恒定、将 $\dot{x} = \lambda x + \sin t$ 积分至 $T = 2$ 时，仅对变化的正弦波产生 $O(h)$ 保持误差，绝不失稳——即便在 $h|\lambda| = 25$ 处也如此：

<!--en:47f3c515-->
在 $\lambda = -50$、$h = 0.5$ 时，步长是弛豫时间 $1/|\lambda|$ 的 $25\times$，ZOH 递推依然稳如磐石（$e^{h\lambda} = 1.4 \times 10^{-11}$，误差 $1.6 \times 10^{-3}$），而 $1 + h\lambda = -24$ 直接爆破。

<!--en:212a1247-->
::: {.slide title="非正规矩阵与衰减前的瞬态增长"}

<!--en:c11ee6eb-->
[瞬态动力学]{.kicker}

<!--en:fa2e9b03-->
当 $\mathbf{A}\mathbf{A}^\top \neq \mathbf{A}^\top\mathbf{A}$ 时，近乎平行的特征向量可在渐近衰减前引发显著的瞬态增长：

<!--en:bc1fe4fc-->
- **$2.5\times$ 范数尖峰**：尽管 $\lambda_1 = -1, \lambda_2 = -2 < 0$，两特征向量夹角仅 $5.7^\circ$，因此 $\|\mathbf{x}(t)\|$ 在 $t = \log 2$ 处先攀升至 $2.51$ 再衰减（解释了动量法早期的损失冲高）。

<!--en:06620a31-->
::: {.slide title="双曲不动点处的局部线性化"}

<!--en:8f51ad16-->
[非线性系统]{.kicker}

<!--en:8e2928ec-->
在不动点 $\mathbf{f}(\mathbf{x}^\star) = \mathbf{0}$ 附近，光滑非线性 ODE 的行为如同其雅可比线性化 $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta}$：

<!--en:4a1c5a2d-->
- **Hartman–Grobman 定理**：若 $\mathbf{x}^\star$ 为**双曲不动点**（对所有 $j$ 有 $\operatorname{Re}\lambda_j \neq 0$），则局部非线性流拓扑共轭于 $\dot{\boldsymbol{\delta}} = \mathbf{J}\boldsymbol{\delta}$。

<!--en:2dec53fc-->
- **阻尼单摆（$\ddot{\phi} + 0.5\dot{\phi} + \sin\phi = 0$）**：底部悬垂点 $(0, 0)$ 的特征值为 $\lambda = -0.25 \pm 0.97\mathrm{i}$（稳定螺旋）；顶部倒立点 $(\pi, 0)$ 的特征值为 $\lambda = +0.78, -1.28$（不稳定鞍点）。

<!--en:2a22073e-->
::: {.slide title="概念检验：唯一性、谱与离散化"}

<!--en:26a317d8-->
[检验理解]{.kicker}

<!--en:807395a5-->
检验你对向量场、矩阵指数与局部稳定性的掌握：

<!--en:9936dd28-->
1. **全局存在唯一性**：标量场 $\dot{x} = \tanh(x)$、$\dot{x} = x^3$ 与 $\dot{x} = |x|^{1/3}$ 中，哪一个能保证从任意起点 $x_0 \in \mathbb{R}$ 出发在 $[0, T]$ 上存在唯一轨迹？

<!--en:4d0972e1-->
2. **梯度流相图**：二次可微损失 $\mathcal{L}$ 上的连续时间梯度下降 $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$ 能否围绕临界点 $\mathbf{x}^\star$ 螺旋运动？

<!--en:c1574285-->
3. **SSM 步长稳定性**：对 $\dot{x} = -100x + u(t)$ 以步长 $h = 0.1$ 离散化，比较精确 ZOH 状态乘子 $\bar{a}$ 与朴素线性乘子 $1 + h\lambda$。

<!--en:557b98b6-->
**解答**：

<!--en:812de3bd-->
1. 只有 $\dot{x} = \tanh(x)$（全局利普希茨，常数 $L = \max \operatorname{sech}^2(x) = 1$）。$x^3$ 对 $x_0 \ne 0$ 在有限时间内爆破，而 $|x|^{1/3}$ 在 $x_0 = 0$ 处违反利普希茨唯一性。

<!--en:6e02cb6f-->
2. **不能**：在任意临界点，$-\nabla\mathcal{L}$ 的雅可比矩阵是负的对称海森矩阵 $-\mathbf{H}(\mathbf{x}^\star)$，其特征值全为实数（$\mathrm{i}b_j = 0$）。梯度流只会形成节点与鞍点，绝不会出现螺旋或中心。

<!--en:484476c9-->
3. 精确 ZOH 给出 $\bar{a} = e^{-10} \approx 4.5 \times 10^{-5}$（稳定收缩），而 $1 + h\lambda = 1 - 10 = -9$ 每步按 $9\times$ 爆破。

<!--en:277fad9d-->
::: {.slide title="小结：常微分方程与流"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:a9beea2b-->
| 概念 | 数学形式 | 深度学习与系统作用 |

<!--en:6e7a2e03-->
| **Picard–Lindelöf 定理** | $\|\mathbf{f}(\mathbf{x},t) - \mathbf{f}(\mathbf{y},t)\| \le L\|\mathbf{x} - \mathbf{y}\|$ | 保证 $[0, T]$ 上轨迹唯一且不相交 |

<!--en:9944859b-->
| **双射流映射** | $\Phi_T(\mathbf{x}_0) = \mathbf{x}(T)$，$\Phi_T^{-1} = \Phi_{-T}$ | 使神经 ODE 与连续归一化流可逆 |

<!--en:3dcc1f3b-->
| **矩阵指数** | $e^{\mathbf{A}t} = \mathbf{V}\mathrm{diag}(e^{\lambda_1 t}, \ldots, e^{\lambda_d t})\mathbf{V}^{-1}$ | 将线性动力学解耦为 $d$ 个独立特征模态 |

<!--en:5638d654-->
| **特征值稳定性** | $\lambda_j = a_j + \mathrm{i}b_j \implies |e^{\lambda_j t}| = e^{a_j t}$ | 实部 $a_j < 0$ 决定衰减速率；虚部 $b_j$ 决定旋转 |

<!--en:3bf046c9-->
| **零阶保持（ZOH）** | $\mathbf{x}_{n+1} = e^{\mathbf{A}h}\mathbf{x}_n + \mathbf{A}^{-1}(e^{\mathbf{A}h}-\mathbf{I})\mathbf{B}\mathbf{u}_n$ | 状态空间模型的精确、无条件稳定递推 |

<!--en:50dcccbc-->
| **雅可比线性化** | $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$ | 分类不动点（如梯度流中的极小点与鞍点） |
