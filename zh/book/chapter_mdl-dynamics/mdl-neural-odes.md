<!--en:3ec0ae36-->
# 神经常微分方程、伴随法与连续流

<!--en:61c098a0-->
残差块向其输入加上一个修正项，欧拉法的一步更新也是如此（:numref:`sec_mdl-euler-runge-kutta`）。如果残差网络（:numref:`sec_resnet`）是某个微分方程的数值解，那么把方程本身当作模型，我们会得到什么，又会付出什么代价？

<!--en:280e6a9e-->
生成建模给出了一个答案。最大似然估计需要模型所生成分布的概率密度。归一化流（normalizing flow）是一种可逆网络，因此该密度可以由变量替换公式求出。但这一公式要求在每个样本处计算网络雅可比矩阵的行列式——对于一张 $32\times32$ 的彩色图像，这是一个 $3072$ 行的矩阵。在连续时间下，行列式变成了迹，而迹只需一次反向传播就能估计。

<!--en:e28a9e26-->
*神经常微分方程*（Neural ODE）:cite:`Chen.Rubanova.Bettencourt.ea.2018` 将方程本身作为模型：即一个微分方程 $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$，其向量场是一个神经网络，而在终端时刻的解就是模型输出。训练它以及计算其密度，最终都归结为在状态方程之外再多积分一个方程。对于训练而言，这是*伴随*（adjoint）方程——最优控制理论在 20 世纪 50 年代发展出它，用于研究轨迹代价如何随控制量变化 :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`。对于密度而言，这是雅可比矩阵之迹的积分。

<!--en:7323cb06-->
与残差堆叠相比，该模型获得了四个好处：可逆映射、不再属于模型本身的步数、无需存储激活值的梯度，以及可计算的密度。但每一个好处都伴随着一个代价，本节将逐一量化这四个代价：直线上的流无法交换两个点的位置，训练得到的向量场会绑定于其求解器，不存状态算出的梯度会发生漂移，而廉价的迹估计存在噪声。

<!--en:039fa3d0-->
我们将通过求解器训练这样一个模型，推导伴随方程，并沿流追踪密度变化。最需要带走的结论是伴随方程和迹法则 :eqref:`eq_mdl-ode-instant-cov`（扩散模型的似然计算正是建立在后者之上）；只关心后者的读者可以直接从 :numref:`sec_mdl-continuous-normalizing-flows` 读起。后续内容不会依赖关于内存与漂移的小节。

<!--en:a4c4b28f-->
下面的代码单元将通过 :numref:`sec_mdl-euler-runge-kutta` 中的欧拉步和 RK4 步进行训练：循环 `solve` 执行 $N$ 步、每步步长为 $T/N$，而负的 $T$ 会反向运行向量场。稍后对伴随法的检验将使用 :numref:`sec_mdl-odes-solvers` 中的螺旋矩阵 $\mathbf A$、起点 $\mathbf{x}_0$ 以及矩阵指数 $e^{\mathbf Cs}=\mathbf Ve^{\boldsymbol\Lambda s}\mathbf V^{-1}$。

<!--en:004b65b2-->
## 神经常微分方程

<!--en:94a4b39f-->
神经常微分方程，就是残差网络的深度化作时间之后的样子。

<!--en:206b61be-->
### 从残差块到连续模型

<!--en:fcc08f69-->
把一个残差块 :cite:`He.Zhang.Ren.ea.2016` 与 ODE $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$ 的一步前向欧拉更新并排放在一起：

<!--en:dc80332b-->
取 $h=1$ 且 $\mathbf{f}(\cdot,t_l)=\mathbf{f}_{\boldsymbol\theta_l}$，两个更新便是同一个公式。因此，各块权重不同的 ResNet 可以看作在各层时刻采样的时变向量场，并以单位步长用欧拉法积分（:numref:`fig_mdl-dyn-resnet-as-euler` 画出了所有块共享同一向量场的情形）。它的时间范围就是网络深度：十个块将向量场积分到时刻 $10$。

<!--en:e3318bb5-->
![左：共享同一向量场的残差块堆叠，每块将学得的分支加到恒等跳跃连接上。右：将相同更新解读为步长 $h=1$ 的前向欧拉步，并与同一向量场的精确流并列对比，可见离散步逐渐偏离精确流。](../img/mdl-dyn-resnet-as-euler.svg)

<!--en:3fa3454f-->
要取连续极限，只需固定时间范围 $T$，对所有时刻保持同一个参数向量 $\boldsymbol\theta$，并让步长趋于零。用层的语言来说，就是网络越来越深，而每一层的修正量越来越小。（向量场仍然可以依赖于 $t$：网络把 $t$ 作为输入，这样单个参数向量就能表示彼此不同的层。）取 $N$ 步，步长为 $h=T/N$，时刻为 $t_n=nh$，

<!--en:8f3c7b5b-->
其收敛性来自 :numref:`sec_mdl-euler-runge-kutta` 中的欧拉误差界：对关于 $\mathbf{x}$ 利普希茨连续的光滑向量场，$N$ 步欧拉迭代结果与精确解的误差在 $O(h)$ 以内。**神经常微分方程**就是这个极限对象：它的输出是 $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ 从 $\mathbf{x}(0)=\mathbf{x}_0$ 出发在终端时刻的解 $\mathbf{x}(T)$。参数定义的是向量场；求解器（欧拉法、RK4、自适应方法）则是事后的选择，它会改变计算出的映射、计算开销和误差，但不会改变模型本身。

<!--en:78e1b1f8-->
精确映射与计算出的映射之间的差别，可能不仅是精度上的，更是性质上的。向量场 $\dot{x}=-x$ 的精确流是 $\Phi_t(x)=e^{-t}x$，对任意 $t$ 都是 $\mathbb{R}$ 上的双射。而步长 $h=1$ 的一步欧拉法算出 $x+1\cdot(-x)=0$，把所有输入都坍缩到了零点。相比之下，只要向量场对 $t$ 连续且对 $\mathbf{x}$ 全局利普希茨，精确映射就一定是双射：从 $\mathbf{x}(T)$ 反向运行向量场同样是一个仅有唯一解的问题，且该解会精确回到起点（:numref:`sec_mdl-ode-existence-uniqueness`）。

<!--en:8d4b2254-->
### 直线上的保序性

<!--en:d41344bf-->
可逆性是收益，但也是约束。神经常微分方程的表达能力至少不弱于它所源自的残差堆叠吗？在实数线上并非如此，一张图就能看出原因。在 $(t,x)$ 平面上，利普希茨向量场的轨迹永不相交。两条要交换 $-1$ 和 $1$ 的轨迹必然会在途中相遇（:numref:`fig_mdl-dyn-flow-order` 中的图 (a)）。

<!--en:1e2e2419-->
![(a) 在直线上，利普希茨向量场的轨迹永不相交（此处为 $\dot x=-x$），因此时间-$T$ 映射保序；虚线所示交换 $-1$ 与 $1$ 的轨迹对需要在同一点经过两个解。(b) 取 $f(x)=-2x$ 的残差步 $x+f(x)$ 在一步内就交换了两点：它是 $hL=2$ 的欧拉步，而非连续流。(c) 增加一个维度即可消除这一障碍：旋转角为 $\pi$ 的流沿互不相交的半圆将 $(x,0)$ 带到 $(-x,0)$（颜色与 (b) 相同）。](../img/mdl-dyn-flow-order.svg)

<!--en:44369b70-->
**命题（$\mathbb{R}$ 上的流保序）**。*设 $f(x,t)$ 对 $t$ 连续且对 $x$ 全局利普希茨，记 $\Phi_t(x)$ 为时刻 $0$ 从 $x$ 出发在时刻 $t$ 的解。则对任意 $T>0$，映射 $\Phi_T$ 严格递增。*

<!--en:5f08ee53-->
**证明**。设 $x<y$，并假设 $\Phi_T(x)\ge\Phi_T(y)$。函数 $g(t)=\Phi_t(y)-\Phi_t(x)$ 连续，且 $g(0)>0$、$g(T)\le0$，由介值定理存在某个 $s\in(0,T]$ 使得 $g(s)=0$：两条轨迹在时刻 $s$ 于某点 $z$ 相遇。现在从 $s$ 反向运行时间。两条反向轨迹 $\tau\mapsto\Phi_{s-\tau}(x)$ 和 $\tau\mapsto\Phi_{s-\tau}(y)$ 都满足同一个初值问题 $\dot{w}=-f(w,s-\tau)$、$w(0)=z$，其向量场仍是利普希茨的。由 Picard–Lindelöf 定理，该问题只有唯一解，因此两条反向轨迹重合；令 $\tau=s$ 即得 $x=y$，矛盾。$\blacksquare$

<!--en:566fb035-->
证明的核心思路只有一个：从相遇时刻起反向应用唯一性定理。由此推论，$\mathbb{R}$ 上没有任何神经常微分方程能实现 $x\mapsto-x$：该映射把 $-1$ 送到 $1$、把 $1$ 送到 $-1$，反转了它们的次序。

<!--en:b5c7fc25-->
取 $f(x)=-2x$ 的残差块 $x+f(x)$ 却能在一步内实现它（:numref:`fig_mdl-dyn-flow-order` 中的图 (b)）。该残差块是 $\dot{x}=-2x$ 取 $h=1$ 的欧拉步，而这个方程的精确流 $e^{-2t}x$ 从不反序。两个结论并不矛盾，因为利普希茨常数为 $L$ 的向量场的一步欧拉更新 $x+hf(x)$ 只有在 $hL<1$ 时才保证递增：对 $x>y$，

<!--en:9e0d45eb-->
当 $hL<1$ 时该式为正。而这里 $hL=2$，因此单步可以反转次序。有限步不是连续流，上述命题对它没有约束。

<!--en:7765bd2c-->
只要多加一个维度，这一障碍就会消失。:numref:`sec_mdl-odes-solvers` 中的旋转场 $\dot{\mathbf{x}}=\mathbf K\mathbf{x}$（其中 $\mathbf K=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$）的流为 $e^{s\mathbf K}=\cos s\,\mathbf{I}+\sin s\,\mathbf K$，它将平面旋转角度 $s$。以 $\pi$ 倍速度运行它，即 $\dot{\mathbf{x}}=\pi \mathbf K\mathbf{x}$，其单位时间映射为

<!--en:ebcc7ca2-->
它沿半圆将 $(x,0)$ 带到 $(-x,0)$，轨迹在平面中彼此错开而不相遇（:numref:`fig_mdl-dyn-flow-order` 中的图 (c)）。这种增加维度的做法称为*增广*（augmentation）:cite:`Dupont.Doucet.Teh.2019`：把输入 $x$ 嵌入为 $(x,0)$，在平面上运行流，再读出第一个坐标。流是对空间的连续重排，而在一条直线上，两个点没有互相错身的空间。

<!--en:e1d42208-->
### 穿透求解器进行训练

<!--en:d63fc094-->
神经常微分方程的前向传播是一个包含 $N$ 个求解器步的循环。训练它的直接方式是*先离散、再微分*（discretize, then differentiate）：把求解器写进计算图，在 $\mathbf{x}_N$ 上计算损失，再通过展开的各步反向传播。若求解器采用欧拉法，这个程序就是一个共享同一组权重的 $N$ 块 ResNet，普通自动微分就能直接训练它。

<!--en:47a782d9-->
我们在一个刻意设计得很简单的任务上测试这一点：将单位圆上的 $64$ 个点映射到以 $(1.5,0)$ 为中心、半轴长为 $1.2$ 和 $0.4$ 的椭圆上的对应点——这不过是一次拉伸加平移。仿射向量场 $\dot{\mathbf{x}}=\mathrm{diag}(\ln1.2,\ln0.4)\,\mathbf{x}+\mathbf{c}$ 在适当选取 $\mathbf{c}$ 时的精确流可以零误差完成该映射，因此我们观察到的任何误差都不是因为不存在精确解。训练出的向量场在高精度积分下是否仍能到达目标，还是仅在使用训练时的十步时才行？前者意味着训练学到了一个流，后者则只学到了一个十步程序。

<!--en:659806cd-->
向量场采用含 $32$ 个 tanh 单元的单隐藏层网络，损失为终点均方误差，使用 Adam（:numref:`sec_mdl-adaptive-stochastic-methods`）做全批量训练，迭代 $0$ 到 $400$ 步，学习率为 $0.05$，最后一百步降至 $0.005$。我们从相同的初始权重出发训练两次：一次穿过步长 $h=0.1$ 的 $N=10$ 步欧拉法，另一次穿过十步 RK4（每步对向量场求值四次）。

<!--en:09607c16-->
固定源圆周 `X0_ring`、目标椭圆 `X1_ring` 与共享初始化 `seed` 后，`train` 对 `solvers` 中的每个求解器，通过反向传播穿过 `solve(step, net, X, 1.0, 10)` 的 10 步来拟合双层 `tanh` 向量场 `net`：

<!--en:8ad0ddf1-->
两个模型的损失都从一的量级降到了 $10^{-5}$ 以下。单看各自训练所用的损失，两个向量场同样出色。

<!--en:11fc4897-->
接下来做两项测试。第一项直指我们的问题：用各自的求解器以 $N=100$ 和 $N=1000$ 步（全程保持 $Nh=1$）积分训练好的向量场。$N$ 越大，计算出的映射就越接近该向量场的精确单位时间流。运行代码单元前，不妨先猜猜这对两个终点误差会有什么影响。第二项测试检验可逆性——我们列表中的第一项收益。将欧拉法训练的向量场先前向走 $N$ 步、再反向走 $N$ 步，测量往返后的落点偏离起点多远。精确流会把每个点送回原处。

<!--en:0f72bf5b-->
先看最后一列的往返误差。它在 $N=10$ 时偏离起点约 $0.055$，$N=100$ 时为 $0.0055$，$N=1000$ 时为 $0.00055$——步数增加十倍，误差缩小十倍。每一对前向与后向欧拉步都会留下 $h^2$ 阶残差，$N$ 对累加起来是 $O(h)$，正好是欧拉法的阶数。反向运行向量场可以抵消精确流，但只有在 $h\to0$ 的极限下才能抵消欧拉程序。当 $hL<1$ 时，欧拉程序确实存在逆映射，因为它的每一步都是双射（练习 :exref:`ex_mdl-odes-solvers-residual-logdet`）。但那个逆映射由隐式步构成，而不是步长为 $-h$ 的显式欧拉步。

<!--en:6114031a-->
再看终点误差。在训练步数下，两个向量场的落点都在目标的千分之几以内。出人意料的是，步长加密反而让欧拉法训练出的向量场变差了：误差*上升*到约 $0.02$ 后不再变化。训练拟合的是那个十步程序。由 $N=1000$ 近似出的该向量场的精确单位时间流落点距目标 $0.02$，不到椭圆长半轴的 $2\%$：该向量场定义的流接近那个十步程序，但并不等同于它。

<!--en:83c02613-->
而 RK4 训练出的向量场在十步、百步和千步下打印出的误差完全相同。对如此光滑的向量场，十步 RK4 就已把精确流算到了所显示的位数，因此拟合该程序就是拟合该流，训练后步数可以自由调整。通过粗糙求解器训练出的向量场是一个离散程序；通过高精度求解器训练出的向量场才是一个流。

<!--en:373f1702-->
然而，这种精度必须在每一次迭代中都付出代价。通过 RK4 训练时，每次迭代要对向量场求值四十次并反向传播穿过全部四十次求值；通过欧拉法训练则是十次。换成一百步欧拉法或二阶求解器只会改变次数，而不会改变本质。另一条路是彻底把求解器移出训练过程：直接回归到闭式已知的目标上，每个样本只需一次向量场求值，从而从一开始拟合的就是真正的流。这正是 :numref:`sec_mdl-score-matching-diffusion-flow` 和 :numref:`sec_mdl-flow-matching-transport` 学习向量场的方式。

<!--en:6a8a6f37-->
## 伴随法

<!--en:2d0e6275-->
刚才的训练给出了十步程序的梯度，而事实证明程序与流是不同的映射。它们的梯度也不同吗？当没有任何有限程序能精确算出这个流时，流的梯度究竟还能不能算出来？

<!--en:b0560b32-->
可以，而且所用的思想早已蕴含在反向模式微分之中。反向模式将损失对某层激活值的导数逐层反向传递；:numref:`subsec_mdl-backpropagation` 称之为节点的伴随量。伴随法（adjoint method）把同一个量沿时间反向传递，只不过每个时刻都对应一个节点 $\mathbf{x}(t)$。其核心对象是*伴随状态*（adjoint state）$\mathbf{a}(t)=\partial\mathcal{L}/\partial\mathbf{x}(t)$，即损失对时刻 $t$ 状态的梯度，而它本身恰好满足一个线性微分方程。

<!--en:ca9aa749-->
### 标量情形

<!--en:9f081418-->
在给出一般陈述之前，我们先完整算透一个所有量都有闭式解的例子。取 $\dot{x}=\theta x$、$x(0)=x_0$，以及终点损失 $\mathcal{L}=\tfrac12x(T)^2$。直接计算可得 $x(T)=e^{\theta T}x_0$，因此 $\partial x(T)/\partial\theta=T\,x(T)$，且

<!--en:58badf27-->
当 $\theta=T=x_0=1$ 时，这等于 $e^2=7.389$。

<!--en:ee57688a-->
伴随法通过另一条路径得到同一个数。时刻 $t$ 对状态施加的微扰 $\delta$ 到时刻 $T$ 会增长为 $e^{\theta(T-t)}\delta$，从而使损失改变 $x(T)\,e^{\theta(T-t)}\delta$，因此 $a(t)=e^{\theta(T-t)}x(T)$。这个伴随量从终值 $a(T)=x(T)$（即损失 $\ell(x)=\tfrac12x^2$ 在 $x(T)$ 处的导数）出发，反向求解 ODE $\dot{a}=-\theta a$。由于 $\partial f/\partial\theta=x$，参数变化 $\delta\theta$ 在每个时刻将速度改变 $x(t)\,\delta\theta$，而伴随量把每次微扰转化为损失的变化。对时间求和得

<!--en:15085c72-->
被积函数是常数：$x$ 向前增长，$a$ 向前看时按相同因子缩小，二者的乘积恒为 $x(T)^2$（:numref:`fig_mdl-dyn-adjoint-timeline`）。梯度就是它下方的面积。

<!--en:655bfd40-->
![$\dot x=\theta x$ 在 $\theta=1$、$x_0=1$、$T=1$ 时的标量伴随量：状态向前增长，伴随量从损失梯度 $a(1)=x(1)$ 出发反向积分，二者乘积为常数；参数梯度即阴影面积 $Tx(T)^2=e^2$。](../img/mdl-dyn-adjoint-timeline.svg)

<!--en:e26f1e92-->
### 伴随方程

<!--en:dfed7c73-->
一般情形保持了标量情形的形态：一个从损失梯度出发反向运行的伴随量，以及一个将伴随量与 $\partial\mathbf{f}/\partial\boldsymbol\theta$ 配对积分得到的参数梯度。

<!--en:baa5bc0e-->
**命题（伴随方程）**。*设 $\mathbf{f}$ 对 $\mathbf{x}$ 和 $\boldsymbol\theta$ 连续可微，设 $\mathbf{x}(t)$ 从固定的 $\mathbf{x}(0)$ 出发在 $[0,T]$ 上求解 $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},\boldsymbol\theta,t)$（即把参数写成自变量的向量场 $\mathbf{f}_{\boldsymbol\theta}$），并设 $\mathcal{L}=\ell(\mathbf{x}(T))$，其中 $\ell$ 可微。则伴随状态满足线性 ODE*

<!--en:edd4527b-->
*从 $T$ 反向积分，且参数梯度为积分*

<!--en:be73ad5f-->
*其中两个偏导数均沿轨迹 $(\mathbf{x}(t),\boldsymbol\theta,t)$ 求值* :cite:`Chen.Rubanova.Bettencourt.ea.2018`。

<!--en:a7705efa-->
**证明（变分法）**。给参数施加无穷小微扰 $\delta\boldsymbol\theta$。由于 $\mathbf{f}$ 是 $C^1$ 的，解关于 $\boldsymbol\theta$ 可微，轨迹的一阶微扰 $\delta\mathbf{x}(t)$ 满足动力学的*线性化*方程（将 ODE 对 $\boldsymbol\theta$ 求导并应用链式法则）：

<!--en:f85d4ed7-->
用反向 ODE :eqref:`eq_mdl-ode-adjoint` 定义 $\mathbf{a}(t)$，并对配对 $\mathbf{a}^\top\delta\mathbf{x}$ 求导：

<!--en:e1f11d93-->
状态耦合项相互抵消——伴随 ODE 正是为了让它们抵消而定义的。在左端点利用 $\delta\mathbf{x}(0)=\mathbf{0}$，从 $0$ 积分到 $T$：

<!--en:261acfaf-->
左端为 $\nabla\ell(\mathbf{x}(T))^\top\delta\mathbf{x}(T)=\delta\mathcal{L}$，即损失的一阶变化；右端关于 $\delta\boldsymbol\theta$ 线性，其系数正是 :eqref:`eq_mdl-ode-adjoint-grad`。剩下的工作是确认 $\mathbf{a}$ 就是伴随状态。令 $\delta\boldsymbol\theta=\mathbf{0}$ 并在时刻 $s$ 注入微扰 $\delta\mathbf{x}(s)$，重复上述论证：配对 $\mathbf{a}^\top\delta\mathbf{x}$ 在 $[s,T]$ 上为常数，因此 $\delta\mathcal{L}=\mathbf{a}(T)^\top\delta\mathbf{x}(T)=\mathbf{a}(s)^\top\delta\mathbf{x}(s)$，可见 :eqref:`eq_mdl-ode-adjoint` 的解正是 $\partial\mathcal{L}/\partial\mathbf{x}(s)$。$\blacksquare$

<!--en:bae1c200-->
这个反向 ODE 关于 $\mathbf{a}$ 是线性的，其系数矩阵为转置雅可比矩阵。它的每一步计算 $\mathbf{a}^\top\partial\mathbf{f}/\partial\mathbf{x}$，即一次向量–雅可比积，代价只是一次穿过 $\mathbf{f}$ 的反向模式遍历（:numref:`sec_mdl-matrix-calculus-autodiff`）。同一次遍历还会顺带返回参数梯度的被积函数 $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$，无论参数有多少个。（ReLU 向量场只是分段 $C^1$ 的，因此该命题不直接覆盖它，尽管自动微分仍能逐段对展开后的求解器求导。tanh 或 GELU 等光滑激活函数则满足命题假设。）

<!--en:5556e8f7-->
### 作为离散伴随的反向传播

<!--en:1b4ded32-->
现在可以把穿过欧拉程序的反向传播与伴随 ODE 逐行并列对照。为使公式简短，设向量场是自治的，并记其雅可比矩阵为 $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$。令 $\mathbf{a}_n=\partial\mathcal{L}/\partial\mathbf{x}_n$，按链式法则对程序 $\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}(\mathbf{x}_n,\boldsymbol\theta)$ 求导。单步更新的雅可比矩阵是 $\mathbf{I}+h\mathbf J(\mathbf{x}_n)$，因此

<!--en:1bcdbd46-->
将其与伴随 ODE :eqref:`eq_mdl-ode-adjoint` 从 $t_{n+1}$ 反向走到 $t_n$ 的一步显式欧拉更新对比：

<!--en:cca13e9b-->
两个更新仅在雅可比矩阵的求值位置上不同：一个在前向步的起点 $\mathbf{x}_n$，另一个在终点 $\mathbf{x}_{n+1}$。:eqref:`eq_mdl-ode-discrete-adjoint` 中的求和则是积分 :eqref:`eq_mdl-ode-adjoint-grad` 的矩形求积法则。可见，穿过求解器的反向传播就是*离散伴随*（discrete adjoint），而把求解器应用于伴随 ODE 则是离散化的*连续伴随*（continuous adjoint）。文献将这两条路线分别称为先离散再优化（discretize-then-optimize，也就是我们前面训练时的“先离散、再微分”）和先优化再离散（optimize-then-discretize）:cite:`Kidger.2022`。前者是离散程序的精确梯度，后者近似连续流的梯度，对欧拉法而言两者在 $h$ 的一阶项上即有差异。这一小节中，最值得记住的正是这句话。

<!--en:e8df48fa-->
标量例子同时展示了这两种梯度。对 $\dot{x}=\theta x$，欧拉程序给出 $x_N=(1+h\theta)^Nx_0$，于是 $\partial x_N/\partial\theta=Nh(1+h\theta)^{N-1}x_0=T\,x_N/(1+h\theta)$，离散伴随得到 $\partial\mathcal{L}/\partial\theta=T\,x_N^2/(1+h\theta)$。取 $\theta=T=x_0=1$，这在 $N=10$ 时为 $6.116$，$N=100$ 时为 $7.244$，$N=1000$ 时为 $7.374$，而精确值为 $e^2=7.389$。差距 $1.27$、$0.145$ 和 $0.0148$ 随 $N$ 每增大十倍而缩小十倍。

<!--en:1a36c9c6-->
:numref:`sec_mdl-odes-solvers` 中的螺旋场 $\dot{\mathbf{x}}=\mathbf A\mathbf{x}$（$\mathbf A=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$）在二维情形下提供了同样的闭式检验。对线性向量场，雅可比矩阵在每一点都是 $\mathbf A$，因此上面展示的两个递推公式完全相同。剩下的就是测量它们与精确流梯度之间的误差——在这里，状态、伴随量以及求和全都是欧拉近似。

<!--en:d975588e-->
取 $\boldsymbol\theta$ 为 $\mathbf A$ 的各元素，损失为 $\mathcal{L}=\tfrac12\|\mathbf{x}(T)\|^2$。轨迹为 $e^{\mathbf At}\mathbf{x}_0$，伴随量为 $\mathbf{a}(t)=e^{\mathbf A^\top(T-t)}\mathbf{x}(T)$（$\dot{\mathbf{a}}=-\mathbf A^\top\mathbf{a}$ 的解），又因 $\partial\mathbf{f}/\partial A_{ij}=x_j\mathbf{e}_i$，梯度 :eqref:`eq_mdl-ode-adjoint-grad` 化为 $\partial\mathcal{L}/\partial \mathbf A=\int_0^T\mathbf{a}(t)\,\mathbf{x}(t)^\top dt$。

<!--en:6bc091a1-->
下面的代码单元在 $T=2$ 下手写了反向扫描 :eqref:`eq_mdl-ode-discrete-adjoint`。其第一行输出在 $N=1000$ 步时将反向扫描与同一程序的中心有限差分对比，这只说明扫描代码没有写错。真正重要的是它与精确流梯度之间的距离。为此，代码单元用矩阵指数算出 $\mathbf{a}$ 和 $\mathbf{x}$，在 $2000$ 个区间上以梯形法则计算连续伴随积分，并与三个步数下的离散伴随对比。

<!--en:5288d26e-->
反向扫描与有限差分吻合到约 $10^{-10}$，这正是有限差分本身的精度。它与精确流梯度的差距从 $2.9\times10^{-2}$ 降到 $2.8\times10^{-3}$，再降到 $2.8\times10^{-4}$——与标量情形一样，$N$ 每增大十倍，差距缩小十倍。

<!--en:96b45bd4-->
### 内存与漂移

<!--en:1ae882e5-->
伴随 ODE 在每一步反向推进时都需要 $\mathbf{x}(t)$，因为雅可比矩阵要在该点求值。提供该状态有两种方法。一种是像反向传播那样存储所有前向状态，内存开销与 $N$ 成正比。另一种是从 $\mathbf{x}(T)$ 出发将 $\dot{\mathbf{x}}=\mathbf{f}$ 与 $\mathbf{a}$ 一起反向重积分，这把内存保持为与 $N$ 无关的常数，代价只是每步多做一次向量场求值。第二种方案听起来好得令人难以置信，而最简单的例子就能说明原因：它会放大误差。

<!--en:3b047a94-->
对 $\dot{x}=-\lambda x$（$\lambda>0$），反向积分求解的是 $\dot{x}=+\lambda x$。因此，存储的 $x(T)$ 中的绝对误差 $\delta$ 传回到 $t=0$ 时会变成 $e^{\lambda T}\delta$。

<!--en:0549bb3b-->
$\delta$ 会有多大？设想一个包含两个模态的状态：一个以速率 $\lambda=50$ 衰减（即 :numref:`sec_mdl-stiffness-implicit` 刚性例子中的快衰减速率），另一个几乎不动。令快模态指向对角方向，使每个坐标分量都含有它的一部分。到时刻 $T$ 时，快模态早已衰减殆尽，存储的坐标量级约为一，而双精度浮点会在约 $10^{-16}$ 处对每个坐标舍入。舍入并不认识模态：一部分舍入误差落在快模态方向上，因此 $\delta\approx10^{-16}$。于是重构出的起点在 $T=0.25$ 时偏差 $2.7\times10^{-11}$，在 $T=0.5$ 时偏差 $7\times10^{-6}$，而在 $T=1$ 时偏差高达 $5\times10^{5}$，比状态本身还大。双精度数大约只有十六位有效数字，而因子 $e^{50}\approx5\times10^{21}$ 比它多出了整整五位。练习 :exref:`ex_mdl-odes-solvers-backward-reconstruction` 测量了这种增长。

<!--en:967a9b07-->
对特征值实部为 $-0.5$ 的螺旋场，在 $T=2$ 上的放大因子不过是 $e$。强收缩的前向流在反向时就是强扩张流，因此反向重积分是用漂移换内存。对于刚性向量场，*检查点*（checkpointing，:numref:`subsec_mdl-checkpointing`）是更稳健的选择。它只在少数检查点保存状态，中间状态则从前一个检查点出发向前重算，从而绝不会逆着流的方向积分。每 $\sqrt N$ 步设一个检查点时，反向扫描只需保存约 $2\sqrt N$ 个状态（对 $N=1000$ 只需 $63$ 个而非 $1000$ 个），代价仅是多做一次前向传播。

<!--en:8359a983-->
这就有了求梯度的三条路线。我们该用哪一条？穿过求解器的反向传播，并在内存紧张时配合检查点：它返回实际运行程序的精确梯度。连续伴随则是这一梯度收敛到的极限，也是用于理论推导的公式。反向重积分状态只是最后的选择，仅适用于非刚性向量场。

<!--en:bf80cdb3-->
## 连续归一化流

<!--en:5216900a-->
神经常微分方程负责搬运样本点。而以最大似然训练的生成模型还必须说明每个输出出现的概率有多大，因此我们现在沿流追踪概率密度的变化。

<!--en:aab8ecf9-->
### 沿流的密度演化

<!--en:d9b3f234-->
将样本推过一个流，就能把它变成生成器：从简单密度 $p_0$ 采样 $\mathbf{x}(0)$ 并积分。用最大似然训练这样的生成器需要输出分布的密度。*归一化流*（normalizing flow）就是以这种方式训练的可逆网络，其密度由 :numref:`sec_mdl-joint-distributions` 中的变量替换公式给出：对雅可比矩阵为 $\mathbf J_{\mathbf{g}}$ 的可逆可微映射 $\mathbf{g}$，

<!--en:781ca0e0-->
对数密度的下降量等于 $\mathbf{g}$ 在 $\mathbf{x}$ 附近拉伸体积之因子的对数。由多层堆叠而成的归一化流对每一层、每个样本都需要计算一个对数行列式。一般行列式需要 $O(d^3)$ 次运算，对 $32\times32$ 彩色图像的 $d=3072$ 约为 $2\times10^{10}$ 次。因此，离散流不得不将其网络层限制为三角雅可比矩阵（其行列式为对角元素之积），或单位阵加低秩雅可比矩阵，例如 $\det(\mathbf{I}+\mathbf{u}\mathbf{v}^\top)=1+\mathbf{v}^\top\mathbf{u}$。这两类行列式的开销均为 $O(d)$。

<!--en:86f7c172-->
在连续时间下，公式大幅简化。先看一维情形。$\mathbb{R}$ 上的向量场 $\dot{x}=\theta x$ 的流为 $\Phi_t(x)=e^{\theta t}x$，它将每个区间拉伸 $e^{\theta t}$ 倍。随之输运的密度要除以这一拉伸因子，因此 $\log p_t(x(t))=\log p_0(x_0)-\theta t$，即 $\tfrac{d}{dt}\log p_t(x(t))=-\theta$。常数 $\theta$ 是该向量场的 $1\times1$ 雅可比矩阵，因此也是它的迹。

<!--en:99fdb001-->
二维情形仍以螺旋场为例。它的流 $e^{\mathbf At}=e^{-t/2}e^{t\mathbf K}$ 是先旋转再以因子 $e^{-t/2}$ 收缩（:numref:`sec_mdl-odes-solvers`）。一个圆盘被映成半径缩小为 $e^{-t/2}$ 倍的圆盘，面积乘以 $e^{-t}$，于是沿每条轨迹的密度上升 $e^{t}$ 倍。这里 $\operatorname{tr}\mathbf A=-1$，可见对数密度的变化率仍是迹的相反数。:numref:`fig_mdl-dyn-divergence-volume` 将它与保面积向量场和扩张面积向量场并列画出：螺旋场在 $t=1.2$ 时的最深色圆盘面积只有最浅色圆盘的 $e^{-1.2}\approx0.30$。

<!--en:d39f283b-->
![由三个线性向量场的精确流输运的样本圆盘，展示 $t=0$、$0.6$ 和 $1.2$ 时刻（颜色越深表示时刻越晚）；虚线为中心轨迹。沿轨迹的密度按因子 $e^{-t\operatorname{tr}\mathbf A}$ 变化：在流收缩处密度上升（左，螺旋场），在保面积鞍点流下即使形状改变密度仍保持不变（中），在流扩张处密度下降（右）。](../img/mdl-dyn-divergence-volume.svg)

<!--en:a7f839ca-->
### 瞬时变量替换

<!--en:70769ca4-->
上面两个例子都是线性的，且对数密度都以迹的相反数为速率变化。一般情形只需用到行列式的一个事实：在极短步长上，流映射接近恒等映射，而接近单位阵的矩阵其行列式由它的迹主导。

<!--en:ecf0cd39-->
**引理**。*对任意方阵 $\mathbf J$，有 $\det(\mathbf{I}+h\mathbf J)=1+h\operatorname{tr}\mathbf J+O(h^2)$。*

<!--en:53f0f366-->
**证明**。置换公式（:numref:`subsec_mdl-determinant-general`）将行列式写成对所有置换的带符号求和，每项从每行每列各取一个元素相乘。除恒等置换外，任意置换至少选取两个非对角元素，每个量级为 $O(h)$，因此贡献为 $O(h^2)$。恒等置换的贡献为 $\prod_i(1+hJ_{ii})=1+h\sum_iJ_{ii}+O(h^2)$。$\blacksquare$

<!--en:3e83488d-->
**命题（瞬时变量替换）**。*设 $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$，其中 $\mathbf{f}$ 对 $(\mathbf{x},t)$ 连续可微且对 $\mathbf{x}$ 全局利普希茨，从而每个流映射 $\Phi_t$ 都是具有 $C^1$ 逆映射的 $C^1$ 双射（$C^1$ 向量场的解关于初值是 $C^1$ 的 :cite:`Hairer.Norsett.Wanner.1993`，其逆映射即反向运行该向量场）。设 $\mathbf{x}(0)\sim p_0$，其中 $p_0$ 为正的可微密度。则 $\mathbf{x}(t)$ 的密度 $p_t$ 存在且为正，并且沿每条轨迹有* :cite:`Chen.Rubanova.Bettencourt.ea.2018`

<!--en:9f2ca7b2-->
**证明**。将 :eqref:`eq_mdl-ode-discrete-cov` 应用于双射 $\Phi_t$ 可知密度存在；由于 $p_0$ 为正且具有可微逆映射的映射其雅可比矩阵非奇异，因此该密度为正。在短区间上，流通过映射 $\Phi_{t\to t+h}(\mathbf{x})=\mathbf{x}+\int_t^{t+h}\mathbf{f}(\mathbf{x}(s),s)\,ds$ 推进。对 $\mathbf{x}$ 求导并利用 $\mathbf J$ 的连续性，其雅可比矩阵为 $\mathbf{I}+h\mathbf J+o(h)$，其中 $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ 在 $(\mathbf{x}(t),t)$ 处求值，$o(h)$ 表示比 $h$ 更快趋于零的项。对这一单步映射应用 :eqref:`eq_mdl-ode-discrete-cov`，并用上述引理展开（引理容许该微扰：将 $h\mathbf J$ 替换为 $h\mathbf J+o(h)$ 只使行列式改变 $o(h)$）。当 $h$ 很小时行列式接近 $1$，因而是正的，可以去掉绝对值：

<!--en:66f6e58c-->
这里用到了 $\log(1+u)=u+O(u^2)$。减去 $\log p_t(\mathbf{x}(t))$，除以 $h$，并令 $h\to0$ 即得证。$\blacksquare$

<!--en:533ac7dd-->
命题的假设看起来比实际更重。它们只要求每个流映射都是光滑双射，而采用 tanh 等光滑利普希茨激活函数的向量场自然满足这一条件。命题的实质内容就是含迹的那一行公式。

<!--en:2ebe0b4b-->
雅可比矩阵的迹即向量场的*散度*（divergence）$\nabla\cdot\mathbf{f}$，表示流扩张体积的局部速率。在向量场将样本推开的地方（$\operatorname{tr}\mathbf J>0$），沿每条轨迹的对数密度下降；在将其压缩的地方，对数密度上升。沿轨迹积分 :eqref:`eq_mdl-ode-instant-cov` 得

<!--en:fb553e40-->
离散流逐层累加的对数行列式，由此变成了迹的积分。通过任意 ODE 求解器联合积分 $(\mathbf{x},\log p)$ 来计算这一积分的模型称为**连续归一化流**（continuous normalizing flow，CNF）:cite:`Chen.Rubanova.Bettencourt.ea.2018`。它对 $\mathbf{f}$ 的网络架构没有任何限制。要计算给定点 $\mathbf{x}(T)$ 的密度，只需从该点反向积分向量场回到 $\mathbf{x}(0)$，沿途累积迹，并在起点读出 $p_0$。扩散模型的似然正是这样计算的（:numref:`sec_diffusion-design-space`）。公式本身并不偏爱哪个时间方向：:numref:`sec_mdl-score-matching-diffusion-flow` 和 :numref:`sec_mdl-flow-matching-transport` 中的生成模型把噪声放在终点时刻、把数据放在 $t=0$，同一公式同样适用。

<!--en:f988200a-->
对线性向量场，迹的积分为 $t\operatorname{tr}\mathbf A$；将 :eqref:`eq_mdl-ode-cnf-likelihood` 与映射 $e^{\mathbf At}$ 上的 :eqref:`eq_mdl-ode-discrete-cov` 对比，便得 $\log\det e^{\mathbf At}=t\operatorname{tr}\mathbf A$。对可对角化矩阵 $\mathbf A=\mathbf V\boldsymbol\Lambda \mathbf V^{-1}$，该恒等式也可以从特征值一行推出：

<!--en:8998433d-->
而上述两个公式的对比则证明它对任意 $\mathbf A$ 都成立。

<!--en:df06a3de-->
本命题逐条追踪单条轨迹。如果针对整个密度整体陈述，同一规律就是流体力学中的连续性方程；:numref:`sec_mdl-fokker-planck-probability-flow` 将它连同噪声引入的项一并推导出来。

<!--en:0ca8b110-->
### 检验迹积分

<!--en:40874600-->
线性向量场对上述命题只是很弱的检验：它的迹是常数，积分不过是 $t\operatorname{tr}\mathbf A$。非线性向量场才是真正的检验，因为它的迹沿路径不断变化。取含 $8$ 个隐藏单元、随机权重的平面向量场 $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)$。它的雅可比矩阵和迹可以显式写出：

<!--en:c12583f6-->
这里利用了迹的循环不变性 $\operatorname{tr}\big(\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1\big)=\operatorname{tr}\big(\mathrm{diag}(\mathbf{s})\,\mathbf W_1\mathbf W_2\big)$。下面的代码单元用 RK4 将 $(\mathbf{x},\int\operatorname{tr}\mathbf J\,dt)$ 积分到 $T=1$ 并保留路径。它打印出沿途遇到的最小与最大迹值，随后将该积分与 $\log|\det D\Phi_T|$ 对比，其中流映射的雅可比矩阵 $D\Phi_T$ 由流映射本身的中心有限差分算得。

<!--en:2b35f98d-->
迹确实在变化：第一行给出了它沿路径覆盖的区间。区间宽度取决于随机抽取的权重，通常在十分之一以上，有时区间还包含零点，意味着流在路径的某一段扩张面积、在另一段压缩面积。然而迹积分与对数行列式仍然吻合到八位有效数字甚至更高——这正是求解器和有限差分本身的精度。命题的成立完全不依赖线性假设。

<!--en:4394988b-->
### Hutchinson 迹估计量

<!--en:baad29a4-->
上面 $\operatorname{tr}\mathbf J$ 的公式利用了单层向量场的结构。对一般神经网络，求迹需要 $\mathbf J$ 的 $d$ 个对角元素，这需要 $d$ 次反向模式遍历（每个坐标一次）。用迹替代 $O(d^3)$ 行列式已经把代价降到了 $d$ 次遍历。而随机投影能进一步把 $d$ 次遍历降为一次，返回一个无偏但带噪声的估计 :cite:`Hutchinson.1989`。

<!--en:a6b9d35a-->
**命题（Hutchinson 估计量）**。*对任意矩阵 $\mathbf M\in\mathbb{R}^{d\times d}$ 以及任意满足 $\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top]=\mathbf{I}$ 的随机向量 $\boldsymbol\epsilon\in\mathbb{R}^d$（例如标准高斯向量或各分量独立等概率取 $\pm1$ 的 Rademacher 向量），有*

<!--en:3074738e-->
**证明**。$\mathbb{E}[\boldsymbol\epsilon^\top \mathbf M\boldsymbol\epsilon]
=\mathbb{E}[\operatorname{tr}(\mathbf M\boldsymbol\epsilon\boldsymbol\epsilon^\top)]
=\operatorname{tr}(\mathbf M\,\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top])
=\operatorname{tr}(\mathbf M)$，这里用到了迹的循环不变性以及允许它与期望交换的线性性。$\blacksquare$

<!--en:1fd7b7eb-->
该估计量仅通过 $\boldsymbol\epsilon^\top \mathbf J$ 访问 $\mathbf J$，也就是一次以 $\boldsymbol\epsilon$ 为种子穿过 $\mathbf{f}$ 的反向模式向量–雅可比积，无需显式构造雅可比矩阵。对单隐藏层向量场，这一乘积可以显式写出：

<!--en:c53f2a8c-->
其计算开销与求值一次 $\mathbf{f}$ 大致相当。CNF 在每次对向量场求值时附带计算一次这样的乘积，因此计算似然的额外代价仅为每次向量场求值多一次反向传播。这正是 :citet:`Grathwohl.Chen.Bettencourt.ea.2018` 命名为 FFJORD 的方法。

<!--en:a2050259-->
命题说明对探针取平均会收敛到精确的迹，但没有说明收敛多快——而对单个探针而言，这才是关键问题。记 $\mathbf S=(\mathbf J+\mathbf J^\top)/2$，单个 Rademacher 探针的方差为 $2\sum_{i\ne j}S_{ij}^2$，单个高斯探针的方差为 $2\sum_{i,j}S_{ij}^2$，后者比前者多出了对角项（练习 :exref:`ex_mdl-odes-solvers-hutchinson-variance`）。迹只看 $\mathbf J$ 的对角线，而 Rademacher 探针的噪声只来自非对角线。

<!--en:5ed4ca9a-->
我们在一个 $d=50$ 维、迹值可预测的向量场上测试该估计量：它由含 $64$ 个 tanh 单元的随机单隐藏层加上指向原点的拉力组成，即 $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)-\mathbf{x}$。其雅可比矩阵为 $\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$，因此拉力向迹贡献 $-50$，随机部分贡献量级为一的数值。拉力还会向每次估计加上 $-\boldsymbol\epsilon^\top\boldsymbol\epsilon$。对 Rademacher 探针，这精确等于 $-50$，所有噪声都来自随机部分。对高斯探针，$\boldsymbol\epsilon^\top\boldsymbol\epsilon$ 本身也是随机的，上述两个方差公式正好给出了这一代价：二者相差对角项 $2\sum_iS_{ii}^2$，而这里每个 $S_{ii}=J_{ii}$ 都接近 $-1$，因此高斯探针的方差应比 Rademacher 探针高出约 $2\cdot50=100$。下面的代码单元对每种探针各抽取 $m=1000$ 个，并用反向模式计算每个 $\boldsymbol\epsilon^\top\mathbf J$。

<!--en:28dcd5a5-->
现在我们在 `x` 处对全部 $m = 1000$ 个 Rademacher 探针（`E`）和高斯探针（`E_gauss`）计算反向模式向量–雅可比积 $\boldsymbol\epsilon_k^\top \mathbf{J}$，并将所得迹估计 $\boldsymbol\epsilon_k^\top \mathbf{J}\boldsymbol\epsilon_k$ 及其单探针标准差与精确迹 `tr_tanh - d` 比较：

<!--en:c4fc66f0-->
两种探针的均值都落在精确迹的几个标准误以内，符合无偏估计的预期。单个 Rademacher 探针的标准差约为 $5$，仅为迹的十分之一：一次反向传播就能把迹定位到百分之十以内，而精确计算需要 $50$ 次。单个高斯探针的标准差约为 $11$，且 $11^2-5^2=96$，接近预测的 $100$。Rademacher 探针绝不会比高斯探针噪声更大，而在这里它安静得多。

<!--en:87424c23-->
这百分之十的相对精度属于这个特定向量场，而不属于估计量本身。如果没有拉力项，每个 Rademacher 估计都会精确平移 $+50$：标准差仍是 $5$，而迹只有一的量级，此时单个探针几乎给不出关于迹的任何有效信息。高维模型更接近哪一种情形，留待练习 :exref:`ex_mdl-odes-solvers-hutchinson-variance` 探讨。

<!--en:f0b08144-->
计算似然不止需要一个迹，还需要沿轨迹的积分 $\int_0^T\operatorname{tr}\mathbf J\,dt$，每一步求解器做一次估计。探针有两种提供方式：整个求解过程固定使用同一个探针，或每一步重新抽取新探针。应该预期什么结果？固定探针把求和 $\sum_nh\,\mathbf J(\mathbf x_n)$ 看作单个矩阵并只估计一次其迹，因此无论 $N$ 多大，其噪声都与单次估计相同。每步刷新探针产生的误差彼此独立，各自乘以权重 $h=1/N$，因此总和的噪声按 $1/\sqrt N$ 下降。下一个代码单元以 $N=10$、$100$ 和 $1000$ 步沿同一向量场追踪一条到 $T=1$ 的欧拉轨迹，用 Rademacher 探针对两种策略各重复 $200$ 次，并直接使用上述显式公式计算 $\boldsymbol\epsilon^\top\mathbf J$。

<!--en:913446d5-->
精确积分再次接近 $-50$，两种策略的均值都在抽样误差范围内与之一致：无论哪种策略，估计都是无偏的。离散程度也与预测完全相符。固定探针在所有 $N$ 下的标准差都在 $5$ 到 $6$ 之间。每步刷新探针在 $N=10$ 时标准差为 $1.5$ 到 $1.8$，在 $N=100$ 时约为 $0.5$ 到 $0.6$，在 $N=1000$ 时略低于 $0.2$：每一行正好等于固定探针值除以 $\sqrt N$。

<!--en:d6fa6158-->
在 $N=1000$ 时，每步刷新探针的噪声只有固定探针的三十分之一，而计算开销相同。那为何还会有人固定探针？因为固定探针能保持求解器面对的是一个常微分方程。固定 $\boldsymbol\epsilon$ 后，估计量 $\boldsymbol\epsilon^\top\mathbf J(\mathbf{x})\boldsymbol\epsilon$ 是状态的确定性函数，于是任意求解器都适用，自适应求解器可以控制误差，伴随方程也能给出梯度。若每次求值都换新探针，方程右端就成了噪声，靠比较两次求值来决定步长的自适应求解器实际上是在比较两次随机抽样。我们的代码单元之所以能用刷新探针，是因为欧拉步长是预先固定的。FFJORD 选择固定探针，并承受由此带来的噪声。

<!--en:9e9bfc2e-->
训练可以容忍这种噪声，因为训练从不需要精确的似然，只需要无偏的似然。该估计以线性方式进入对数似然，因此估计的对数似然及其梯度也都是无偏的，而随机梯度法所要求的仅此而已（:numref:`sec_mdl-stochastic-gradient-methods`）。探针的噪声会在小批量与迭代步之间平均掉，就像小批量本身的噪声一样。单个固定探针无法给出的是单个数据点的精确似然。对数似然差 $5$ 就意味着密度差 $e^5\approx150$ 倍，因此在评估单点似然时，必须对许多探针取平均、在固定步长网格上每步刷新探针，或者直接计算精确的迹。

<!--en:879b4963-->
本节中唯一的噪声来自我们的探针，轨迹本身仍然是确定性的。而扩散模型在每一步都向状态注入新的噪声，按 $\sqrt{h}$ 标度的增量打破了本节所依赖的泰勒展开。积分这样的方程需要一套专门的微积分（:numref:`sec_mdl-sdes`）。

<!--en:30ac03ff-->
## 小结

<!--en:96efdf57-->
残差块就是一步欧拉更新，而固定同一向量场并不断缩小步长便得到神经常微分方程——其精确流可逆，且步数交由求解器决定。两项收益各有边界：在 $\mathbb{R}$ 上连续流必须保序，因此 $x\mapsto-x$ 需要增加第二维；穿过十步欧拉法训练的向量场拟合的是十步程序，而穿过 RK4 训练的向量场才拟合了真正的流，代价是四倍的向量场求值次数。终端状态 $\mathbf{x}(T)$ 上损失的梯度等于 $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$ 沿轨迹的积分，其中伴随状态 $\mathbf{a}$ 从 $\nabla\ell(\mathbf{x}(T))$ 出发反向求解一个线性 ODE；穿过欧拉法的反向传播给出的是离散程序的精确梯度，与该连续梯度相差 $O(h)$。反向重积分状态可节省内存，但会将以速率 $\lambda$ 衰减之模态上的存储误差放大 $e^{\lambda T}$ 倍。沿轨迹有 $\tfrac{d}{dt}\log p_t=-\operatorname{tr}\mathbf J$，用迹替代了离散流所需的行列式。Hutchinson 估计量以每个探针一次向量–雅可比积给出无偏迹估计，其噪声在训练中会被平均掉，但在单点似然评估中不会。

<!--en:2294243a-->
## 练习

<!--en:858e94b6-->
1. [code] **流无法表示什么**。● 利普希茨常数为 $L$ 的向量场的两条轨迹满足 $e^{-Lt}\|\mathbf{x}-\mathbf{y}\|\le\|\Phi_t(\mathbf{x})-\Phi_t(\mathbf{y})\|\le e^{Lt}\|\mathbf{x}-\mathbf{y}\|$（:numref:`sec_mdl-odes-solvers` 中的练习 :exref:`ex_mdl-odes-solvers-trajectory-separation`），而 :numref:`subsec_mdl-flow-order` 证明了 $\mathbb{R}$ 上没有流能反转次序 :cite:`Dupont.Doucet.Teh.2019`。
    1. 设 $d=1$。利用上述下界给出 $\Phi_T$ 严格递增的第二种证明，并证明 $\Phi_T(1)-\Phi_T(-1)\ge2e^{-LT}$。保序与距离下界这两个结论中，哪一个由正文命题直接给出，哪一个需要用到该界？
    1. 正文的训练例子将圆周上相距 $2$ 的两点 $(0,\pm1)$ 映到相距 $0.8$ 的 $(1.5,\pm0.4)$。证明利普希茨常数为 $L$ 的向量场的精确时间-$T$ 流要完成这一映射，必须满足 $LT\ge\ln2.5\approx0.92$；而从 $2$ 拉伸到 $2.4$ 的长轴仅要求 $LT\ge\ln1.2$。由于 $\tanh$ 是 $1$-利普希茨的，单隐藏层 tanh 向量场满足 $L\le\|\mathbf W_2\|_2\|\mathbf W_1\|_2$。对 RK4 训练出的向量场计算该上界并检验不等式。
    1. 通过 $x\mapsto(x,0)$ 将 $\mathbb{R}$ 嵌入 $\mathbb{R}^2$。证明任何单位时间映射对一切 $x$ 都把 $(x,0)$ 送到 $(-x,0)$ 的线性向量场 $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$，都满足 $e^{\mathbf C}=-\mathbf{I}$。*提示：$e^{\mathbf C}$ 的特征值 $-1$ 来自 $\mathbf C$ 满足 $e^{\mu}=-1$ 的特征值 $\mu$，它不是实数。* 找出一个轨迹为椭圆而非圆周的此类向量场。
    1. 修改训练代码单元，用输入输出维度均为 $1$ 的向量场和 $N=10$ 步欧拉法，在 $[-1,1]$ 上 $64$ 个等距点上拟合映射 $x\mapsto-x$。训练出的模型输出什么？为何损失会稳定在一个你在训练前就能预测出的值？改用维度为 $2$ 的向量场、输入 $(x,0)$、仅在第一个坐标上计算损失，重复实验。
    1. 用 $N=1$、$h=1$ 重新训练一维模型，并分别以 $N=1$ 和 $N=100$（$h=0.01$）评估它。将这两个结果与正文命题及条件 $hL<1$ 联系起来。
   :exlabel:`ex_mdl-odes-solvers-flow-expressivity`

<!--en:673b0e48-->
1. **带运行损失的伴随方程**。● 伴随方程（:eqref:`eq_mdl-ode-adjoint`）和 :eqref:`eq_mdl-ode-adjoint-grad` 处理的是终点损失。而像 :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` 的动能正则项 $\int_0^T\|\mathbf{f}(\mathbf{x}(t),\boldsymbol\theta,t)\|^2\,dt$ 会沿轨迹累积代价。设

   $$
   \mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol\theta, t)\,dt .
   $$

    1. 扩展 :eqref:`eq_mdl-ode-adjoint` 的变分证明，证明伴随方程获得一个源项：$\dot{\mathbf{a}} = -(\partial\mathbf{f}/\partial\mathbf{x})^\top\mathbf{a} - \nabla_{\mathbf{x}}\ell$，终值为 $\mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$，且 $\partial\mathcal{L}/\partial\boldsymbol\theta = \int_0^T \big((\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a} + \nabla_{\boldsymbol\theta}\ell\big)\,dt$。
    1. :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` 的替代做法是向状态追加一个满足 $\dot{E} = \ell$、$E(0) = 0$ 的坐标 $E$，并将 $E(T)$ 加入终点损失。对扩展状态 $(\mathbf{x},E)$ 应用 :eqref:`eq_mdl-ode-adjoint`，证明它重现了 (a) 的结果。
    1. 对于动能项 $\ell = \|\mathbf{f}\|^2$，将 $\nabla_{\mathbf{x}}\ell$ 写成向量–雅可比积。此时伴随 ODE 的每一步需要几次穿过 $\mathbf{f}$ 的反向模式遍历？
   :exlabel:`ex_mdl-odes-solvers-running-loss-adjoint`

<!--en:7e8e8432-->
1. [code] **反向重构轨迹**。● 连续伴随法可以通过从 $\mathbf{x}(T)$ 出发将 $\mathbf{x}(t)$ 与 $\mathbf{a}(t)$ 一起反向积分来避免存储前向状态。:numref:`sec_mdl-adjoint-method` 发现，以速率 $\lambda$ 衰减的模态会将存储的 $\mathbf{x}(T)$ 中的误差 $\delta$ 放大为 $e^{\lambda T}\delta$。
    1. 设 $\mathbf R$ 为旋转 $0.6$ 弧度的旋转矩阵，$\mathbf C=\mathbf R\,\mathrm{diag}(-50,-1)\,\mathbf R^\top$。用 $2000$ 步 RK4（`solve` 配合 `rk4_step`）将 $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ 从 $(1,1)$ 积分到时刻 $T$，再从终点以负时间跨度反向积分相同时长。报告 $T=0.25$、$0.5$、$1$ 和 $2$ 时的重构误差，并将其增长与 $e^{50T}\delta$ 对比。哪个 $\delta$ 最吻合？为何它更接近 $10^{-17}$ 而非正文中的 $10^{-16}$？*提示：$\mathbf{x}(T)$ 各坐标的量级有多大？*
    1. 直接改用 $\mathrm{diag}(-50,-1)$ 重复实验。从 $T=0.5$ 起，它重构起点的精度远高于 $\mathbf C$。为什么？
    1. 激活检查点（:numref:`subsec_activation_checkpointing`）保存轨迹每个分段起点的状态。一种混合方案则通过从分段终点的检查点反向积分来重构段内状态。对 (a) 中的矩阵 $\mathbf C$，若 $\delta=10^{-16}$，要使漂移 $e^{50T}\delta$ 保持在 $10^{-8}$ 以下，最长分段时长是多少？
   :exlabel:`ex_mdl-odes-solvers-backward-reconstruction`

<!--en:d7fbb18e-->
1. **残差步的对数行列式**。●● 瞬时变量替换 :eqref:`eq_mdl-ode-instant-cov` 是无穷小步长的极限。有限残差步 $F(\mathbf{x})=\mathbf{x}+\mathbf{g}(\mathbf{x})$ 需要其精确的对数行列式，如 :citet:`Behrmann.Grathwohl.Chen.ea.2019` 的可逆残差网络所示。
    1. 设 $\mathbf{g}$ 的利普希茨常数 $c<1$。对 $d=1$，:numref:`subsec_mdl-flow-order` 中的一行论证（当 $hL<1$ 时欧拉步递增）说明 $F$ 严格递增，从而单射。对一般 $d$，将 $F(\mathbf{x})=\mathbf{y}$ 改写为关于 $\mathbf{x}$ 的不动点方程，并像 Picard–Lindelöf 定理证明中那样使用 Banach 不动点定理，证明 $F$ 是 $\mathbb{R}^d$ 上的双射。不动点迭代收敛得有多快？
    1. 证明 $\|\mathbf J_{\mathbf{g}}\|\le c$（其中 $\mathbf J_{\mathbf{g}}$ 为 $\mathbf{g}$ 的雅可比矩阵），并利用 $\mathbf J_{\mathbf{g}}$ 的特征值证明

       $$
       \log\det(\mathbf{I} + \mathbf J_{\mathbf{g}})
       = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\big(\mathbf J_{\mathbf{g}}^k\big).
       $$

    1. 一步欧拉法对应 $\mathbf{g}=h\mathbf{f}$ 与 $\mathbf J_{\mathbf{g}}=h\mathbf J$。将 $\log\det(\mathbf{I}+h\mathbf J)$ 与 :eqref:`eq_mdl-ode-cnf-likelihood` 每步累积的项 $h\operatorname{tr}\mathbf J$ 比较。每步之差有多大？在 $T/h$ 步上的总差又有多大？
    1. Hutchinson 估计量 :eqref:`eq_mdl-ode-hutchinson` 用 $\boldsymbol{\epsilon}^\top \mathbf J_{\mathbf{g}}^k\boldsymbol{\epsilon}$ 估计 $\operatorname{tr}(\mathbf J_{\mathbf{g}}^k)$。将该级数截断到前 $K$ 项时，每个探针需要多少次向量–雅可比积？
   :exlabel:`ex_mdl-odes-solvers-residual-logdet`

<!--en:ffb74c1c-->
1. [code] **Hutchinson 估计量的方差**。● 估计量 :eqref:`eq_mdl-ode-hutchinson` 用单个探针 $\boldsymbol{\epsilon}$ 的 $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ 估计 $\operatorname{tr}\mathbf M$。令 $\mathbf S=(\mathbf M+\mathbf M^\top)/2$，于是 $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}=\boldsymbol{\epsilon}^\top \mathbf S\boldsymbol{\epsilon}$。
    1. 证明 $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ 的方差对高斯探针为 $2\|\mathbf S\|_F^2$，对 Rademacher 探针为 $2\sum_{i\neq j}S_{ij}^2$。对哪些矩阵，单个 Rademacher 探针即可精确求得迹？
    1. 利用 Hutchinson 实验中的权重和点，显式构造带拉力向量场的雅可比矩阵 $\mathbf J=\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$（大小为 $50\times50$）。计算上述两种方差，并将其平方根与实验打印的两个单探针标准差对比。每种分布各需多少个探针才能使标准误降到 $0.01$？
    1. 在 CNF 中，$\mathbf M$ 是 $d$ 维中的雅可比矩阵 $\partial\mathbf{f}/\partial\mathbf{x}$。假设所有元素量级相近。当对角元素同号时，以及当对角元素符号随机时，单个探针的相对标准误 $\sqrt{\textrm{Var}}/|\operatorname{tr}\mathbf M|$ 各如何随 $d$ 标度？
    1. 训练时，小批量中的 $B$ 个点各自有独立的轨迹与固定探针。平均对数似然的噪声如何依赖 $B$？取多大的 $B$ 才能匹配单点在 $N=100$ 步下使用每步刷新探针时的噪声？
   :exlabel:`ex_mdl-odes-solvers-hutchinson-variance`

<!--en:f0af9483-->
1. [code] **离散伴随与连续伴随**。●● 穿过求解器的反向传播对实际执行的程序求导，而将求解器应用于伴随 ODE :eqref:`eq_mdl-ode-adjoint` 则近似精确流的梯度 :cite:`Kidger.2022`。对雅可比矩阵为 $\mathbf J(\mathbf{x})=\partial\mathbf{f}/\partial\mathbf{x}$、前向状态为 $\mathbf{x}_n$ 的自治向量场，逐步比较这两种递推。
    1. 对前向欧拉法，离散伴随 :eqref:`eq_mdl-ode-discrete-adjoint` 计算 $\mathbf{a}_n=(\mathbf{I}+h\mathbf J(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$，而从 $t_{n+1}$ 反向走到 $t_n$ 的伴随 ODE 显式欧拉步计算 $\mathbf{a}_n=\mathbf{a}_{n+1}+h\mathbf J(\mathbf{x}_{n+1})^\top\mathbf{a}_{n+1}$。对光滑 $\mathbf{f}$ 界定两者之差。对线性向量场两者重合，正文指出此时与精确流梯度的差距就是欧拉法自身的误差。在标量程序 $x_N=(1+h\theta)^Nx_0$ 上使这一说法精确化：证明该递推算出正文得到的梯度 $T\,x_N^2/(1+h\theta)$，并证明它等于 $T\,x(T)^2\big(1-h\theta(1+\theta T)\big)+O(h^2)$。
    1. 对一步 Heun 更新 $\mathbf{x}_{n+1}=\mathbf{x}_n+\tfrac{h}{2}\big[\mathbf{f}(\mathbf{x}_n)+\mathbf{f}(\mathbf{u}_n)\big]$（其中 $\mathbf{u}_n=\mathbf{x}_n+h\mathbf{f}(\mathbf{x}_n)$）求导，得出其离散伴随递推。证明该递推等价于伴随 ODE 从 $t_{n+1}$ 到 $t_n$ 的一步 Heun 更新，只是将 $\mathbf J(\mathbf{x}_{n+1})$ 换成了 $\mathbf J(\mathbf{u}_n)$。两个更新在 $h$ 的几阶上开始出现差异？
    1. 对线性向量场 $\mathbf{f}(\mathbf{x})=\mathbf A\mathbf{x}$，一步 RK4 将状态乘以 $R(h\mathbf A)$，其中 $R(z)=1+z+z^2/2+z^3/6+z^4/24$ 是 RK4 的稳定性函数（:numref:`sec_mdl-euler-runge-kutta`；那里的练习 :exref:`ex_mdl-odes-solvers-rotating-modes` 研究了它在虚轴上的行为）。证明 RK4 的离散伴随正是伴随 ODE 的一步 RK4。
    1. 将 `loss_and_grad_unrolled` 中的欧拉步替换为 RK4 步，并用中心有限差分而非手写反向扫描计算展开损失的梯度。测量 $N=5$、$10$、$20$、$40$ 和 $80$ 步时它与连续伴随梯度 `g_cont` 之间的差距。计算 `g_cont` 的梯形法则只用了 `n_quad = 2000` 个区间，精度仅约 $10^{-7}$，因此请先加密该积分。你测得的斜率是多少？穿过 $p$ 阶求解器算出的梯度继承了几阶精度？
   :exlabel:`ex_mdl-odes-solvers-re-derive-adjoint-equations`

<!--en:cd6fda23-->
1. [code] **Liouville 公式**。●● 瞬时变量替换沿轨迹追踪了密度变化。本练习通过流映射本身的雅可比矩阵 $\mathbf M(t)=D\Phi_t(\mathbf{x}_0)$ 给出第二种证明。
    1. 将 $\tfrac{d}{dt}\Phi_t(\mathbf{x}_0)=\mathbf{f}(\Phi_t(\mathbf{x}_0),t)$ 对 $\mathbf{x}_0$ 求导，得到变分方程 $\dot{\mathbf M}=\mathbf J(\mathbf{x}(t),t)\,\mathbf M$，初值为 $\mathbf M(0)=\mathbf{I}$。
    1. 对可逆矩阵 $\mathbf M(t)$ 证明雅可比公式 $\tfrac{d}{dt}\det \mathbf M=\operatorname{tr}(\mathbf M^{-1}\dot{\mathbf M})\det \mathbf M$。*提示：写出 $\det \mathbf M(t+h)=\det \mathbf M(t)\,\det\big(\mathbf{I}+h\mathbf M^{-1}\dot{\mathbf M}+O(h^2)\big)$ 并应用正文引理。*
    1. 由此推导出 $\log|\det D\Phi_T(\mathbf{x}_0)|=\int_0^T\operatorname{tr}\mathbf J(\mathbf{x}(t),t)\,dt$，并对双射 $\Phi_T$ 应用离散变量替换 :eqref:`eq_mdl-ode-discrete-cov` 以推导 :eqref:`eq_mdl-ode-cnf-likelihood`。对线性向量场，结果即为 :eqref:`eq_mdl-ode-jacobi`。
    1. 在检验迹积分的代码单元中（在 Hutchinson 实验复用权重变量名之前），将 $\dot{\mathbf M}=\mathbf J\mathbf M$ 与 :numref:`sec_mdl-continuous-normalizing-flows` 中的 $8$ 单元 tanh 向量场一起用 RK4 积分，并比较 $\log|\det \mathbf M(1)|$ 与该代码单元打印的迹积分及对数行列式。
   :exlabel:`ex_mdl-neural-odes-liouville`

<!--en:d7268f3f-->
[讨论](https://d2l.discourse.group/t/36868)

<!--en:089815a4-->
神经常微分方程、伴随灵敏度与连续流<br>**连续深度 ResNet · Pontryagin 伴随 ODE · Liouville 迹法则 · Hutchinson FFJORD**

<!--en:7b8ccb28-->
::: {.slide title="为何离散归一化流会撞上 O(d³) 算力墙"}

<!--en:e02fdbdc-->
[研究动机]{.kicker}

<!--en:c0c27b4b-->
通过最大似然训练可逆离散层 $\mathbf{g} : \mathbb{R}^d \to \mathbb{R}^d$ 需要计算雅可比行列式：

<!--en:adfa5c5d-->
- **$O(d^3)$ 行列式瓶颈**：对 $32 \times 32$ RGB 图像（$d = 3072$），$\det\mathbf{J}_{\mathbf{g}}$ 每层耗费约 $\approx 2 \times 10^{10}$ 次浮点运算，迫使架构采用三角或耦合结构限制。

<!--en:110c1108-->
- **连续时间突围**：将离散层替换为 $\dot{\mathbf{x}} = \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}, t)$，把 $\log|\det\mathbf{J}|$ 转化为**迹**的积分 $-\int_0^T \operatorname{tr}(\mathbf{J})\,dt$，仅需 1 次 VJP 即可无偏估计。

<!--en:8aae0207-->
::: {.slide title="残差网络即前向欧拉离散化"}

<!--en:9d2ab3cf-->
[从 ResNet 到 ODE]{.kicker}

<!--en:e1dec338-->
将残差块与 ODE 的前向欧拉步并列，可见 ResNet 是步长为 $h = 1$ 的离散化动力系统：

<!--en:5ab5a57a-->
- **离散残差块（$l = 0, \ldots, L-1$）**：
  $$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}_{\boldsymbol{\theta}_l}(\mathbf{x}_l)$$

<!--en:e82272b9-->
- **前向欧拉步（$t_n = nh$）**：
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n, t_n)$$

<!--en:d697a073-->
- **离散步与连续流的定性鸿沟**：对 $\dot{x} = -x$，精确流 $\Phi_t(x) = e^{-t}x$ 对所有 $t \in \mathbb{R}$ 都是光滑双射，而 $h = 1$ 的单步欧拉法给出 $x \mapsto x - x = 0$，将整个 $\mathbb{R}$ 坍缩到原点。

<!--en:a6b72098-->
::: {.slide title="神经 ODE 极限：四项收益与四个代价"}

<!--en:e87e59a5-->
[连续模型]{.kicker}

<!--en:14312d2d-->
取连续极限 $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ 带来四项理论收益，也伴随着四个实际代价：

<!--en:a30a93f2-->
- **1. 双射流 $\Phi_T$** $\leftrightarrow$ 不相交轨迹保持一维次序。

<!--en:dd33f6ba-->
- **2. 测试时自适应求解器** $\leftrightarrow$ 粗糙欧拉训练拟合的是离散程序。

<!--en:7418d847-->
- **3. $O(1)$ 内存伴随 ODE** $\leftrightarrow$ 反向状态积分以 $e^{\lambda T}$ 放大舍入误差。

<!--en:decef7ec-->
- **4. 迹似然 $-\operatorname{tr}(\mathbf{J})$** $\leftrightarrow$ Hutchinson 探针引入蒙特卡洛方差。

<!--en:1109e72b-->
::: {.slide title="代价 1：直线上的连续流必须保序"}

<!--en:00351b3f-->
[拓扑表达能力]{.kicker}

<!--en:795a5d87-->
由于利普希茨 ODE 的轨迹在时空中不能相交，一维神经 ODE 的表达能力严格弱于单步残差块：

<!--en:c6a0cba0-->
- **$\mathbb{R}$ 上的严格单调性**：若 $x < y$，二者在 $\dot{z} = f(z, t)$ 下的轨迹永不相遇（由从任意交点反向应用 Picard–Lindelöf 唯一性可得），因此对一切 $T > 0$ 有 $\Phi_T(x) < \Phi_T(y)$。

<!--en:9ddf84aa-->
- **为何反射 $x \mapsto -x$ 在一维失效**：交换 $-1$ 与 $+1$ 会反转次序。取 $f(x) = -2x$ 的离散残差步 $x + f(x)$ 能实现 $x \mapsto -x$，因为 $hL = 2 > 1$ 直接跨越了交点。

<!--en:48e010a7-->
- **二维增广解法**：将 $x \mapsto (x, 0) \in \mathbb{R}^2$ 嵌入平面并以 $\dot{\mathbf{x}} = \pi\mathbf{K}\mathbf{x}$ 旋转，得 $\Phi_1 = e^{\pi\mathbf{K}} = -\mathbf{I}$，沿不相交的半圆将 $(x, 0) \to (-x, 0)$。

<!--en:4505c23d-->
::: {.slide title="先离散再优化：穿透求解器训练"}

<!--en:aec61804-->
[训练设置]{.kicker}

<!--en:31dc0fee-->
为将单位圆上的 $64$ 个点映射到中心在 $(1.5, 0)$、半轴为 $(1.2, 0.4)$ 的椭圆，我们通过反向传播直接穿过 **Euler** 或 **RK4** 的 $N = 10$ 步展开（$h = 0.1$）训练一个 32 单元 `tanh` 网络：

<!--en:87472d31-->
按各自训练所用的 10 步目标衡量，两种运行都将终点均方误差从 $O(1)$ 降到了 $10^{-5}$ 以下。

<!--en:365e1832-->
::: {.slide title="代价 2：我们学到的是连续流还是离散程序？"}

<!--en:50dded7f-->
[测试时加密步长]{.kicker}

<!--en:6069aa9b-->
若在测试时加密步数（取 $N = 100$ 和 $N = 1000$，保持 $Nh = 1$）以逼近学得向量场的真实连续时间-1 流，或检验前向-后向往返可逆性，会发生什么？

<!--en:8f14f44b-->
- **欧拉法训出的是 10 步程序**：加密步长反而使欧拉训练的网络*变差*（误差从 $9 \times 10^{-4}$ 跳升至 $2 \times 10^{-2}$），因为其权重在补偿粗糙步长 $h = 0.1$ 的截断误差。

<!--en:801b1b5b-->
- **RK4 训出的是真正的流**：由于 10 步 RK4 已精确到工作精度，其终点误差在所有步数 $N \in \{10, 100, 1000\}$ 下保持同一数值（约 $10^{-3}$）。

<!--en:58243b4e-->
- **离散往返误差**：先跑 $N$ 步前向欧拉再跑 $N$ 步后向欧拉，偏离 $\mathbf{x}_0$ 的误差为 $O(h) = O(1/N)$（$5.5 \times 10^{-2} \to 5.5 \times 10^{-4}$）。

<!--en:0d3a0d4e-->
::: {.slide title="训练连续向量场的三种范式"}

<!--en:1498b5e7-->
[计算权衡]{.kicker}

<!--en:b9133b2a-->
- **展开前向欧拉（$N = 10$）**：开销为 $10$ 次前向 $+ 10$ 次反向求值及 $O(N)$ 内存，但拟合的是粗糙的 10 步离散化（测试时加密 $N$ 反而增大误差）。

<!--en:fbecd518-->
- **展开经典 RK4（$N = 10$）**：开销为 $40$ 次前向 $+ 40$ 次反向求值，在各类测试求解器下都以 $O(h^4)$ 精度匹配真实连续流。

<!--en:3732bd81-->
- **分数匹配与流匹配（§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}）**：直接回归闭式目标，只需 **1 次前向 + 1 次反向求值** 与 $O(1)$ 内存，训练循环中无需 ODE 求解器。

<!--en:1240b7f9-->
::: {.slide title="连续反向传播：伴随状态 a(t)"}

<!--en:7136f201-->
[伴随法]{.kicker}

<!--en:5ef57e8d-->
在离散网络中，反向模式自动微分将灵敏度 $\mathbf{a}_l = \frac{\partial\mathcal{L}}{\partial\mathbf{x}_l}$ 从第 $l+1$ 层反向传回第 $l$ 层。在连续时间下，我们在每个时刻 $t \in [0, T]$ 追踪**伴随状态**：

<!--en:4c731ce5-->
- **标量算例（$\dot{x} = \theta x$，$x(0) = x_0$，$\mathcal{L} = \frac{1}{2}x(T)^2$）**：
  - **直接求导**：由 $x(T) = e^{\theta T}x_0$，得 $\frac{\partial\mathcal{L}}{\partial\theta} = x(T)\frac{\partial x(T)}{\partial\theta} = T\,x(T)^2$（在 $\theta = T = x_0 = 1$ 时为 $= e^2 \approx 7.389$）。
  - **伴随视角**：时刻 $t$ 的状态微扰 $\delta x(t)$ 到时刻 $T$ 会被剩余流放大 $e^{\theta(T-t)}$ 倍，因此 $a(t) = e^{\theta(T-t)}x(T)$，它满足反向 ODE $\dot{a}(t) = -\theta a(t)$。

<!--en:23fef549-->
::: {.slide title="标量伴随几何：常数乘积 a(t)x(t)"}

<!--en:dcd3b746-->
[伴随几何]{.kicker}

<!--en:f47ab2d5-->
参数微扰 $\delta\theta$ 在时刻 $t$ 将速度推动 $\frac{\partial f}{\partial\theta}\delta\theta = x(t)\delta\theta$，而伴随状态 $a(t)$ 将这一推动转化为对最终损失 $\mathcal{L}$ 的影响：

<!--en:e18ecb4d-->
- **前向状态增长**：$x(t) = e^{\theta t}x_0$ 从 $t = 0$ 到 $T$ 指数增长。

<!--en:9ae4bb02-->
- **反向伴随衰减**：$a(t) = e^{\theta(T-t)}x(T)$ 从 $T$ 到 $0$ 反向增长（从左到右看则衰减）。

<!--en:58c0ff51-->
- **乘积中的精确抵消**：
  $$\frac{\partial\mathcal{L}}{\partial\theta} = \int_0^T a(t)\,\frac{\partial f}{\partial\theta}(x(t), \theta)\,dt = \int_0^T x(T)^2\,dt = T\,x(T)^2$$

<!--en:c5422a85-->
::: {.slide title="Pontryagin 连续伴随方程"}

<!--en:d0c01ef8-->
[一般定理]{.kicker}

<!--en:0ba99427-->
对 $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ 及终端损失 $\mathcal{L} = \ell(\mathbf{x}(T))$，伴随状态 $\mathbf{a}(t) = \frac{\partial\mathcal{L}}{\partial\mathbf{x}(t)}$ 与参数梯度从 $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ 出发反向积分求得：

<!--en:64fb8d88-->
- **每步一次 VJP**：两个乘积都是以 $\mathbf{a}(t)$ 为种子的标准反向模式向量–雅可比积，无需显式构造 $d \times d$ 雅可比矩阵。

<!--en:120cf72e-->
::: {.slide title="连续伴随方程的变分证明"}

<!--en:5d5ccc2a-->
[推导过程]{.kicker}

<!--en:ae603824-->
为何反向伴随 ODE 中会出现负号与转置雅可比矩阵 $-(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top$？

<!--en:ab6a3122-->
1. **线性化参数微扰（$\delta\boldsymbol{\theta}$）**：对 $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ 求微分，可得轨迹微扰 $\delta\mathbf{x}(t)$ 从 $\delta\mathbf{x}(0) = \mathbf{0}$ 出发的演化方程：
   $$\delta\dot{\mathbf{x}}(t) = \frac{\partial\mathbf{f}}{\partial\mathbf{x}}\,\delta\mathbf{x}(t) + \frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,\delta\boldsymbol{\theta}$$

<!--en:001f8da6-->
2. **对内积配对 $\mathbf{a}(t)^\top\delta\mathbf{x}(t)$ 求导**：由乘积法则，选取 $\dot{\mathbf{a}} = -(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top\mathbf{a}$ 可使状态耦合项恒等抵消：
   $$\frac{d}{dt}\left(\mathbf{a}^\top\delta\mathbf{x}\right) = \dot{\mathbf{a}}^\top\delta\mathbf{x} + \mathbf{a}^\top\delta\dot{\mathbf{x}} = -\mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta} = \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta}$$

<!--en:642205c9-->
3. **从 $0$ 积分到 $T$**：利用 $\delta\mathbf{x}(0) = \mathbf{0}$ 和 $\mathbf{a}(T)^\top\delta\mathbf{x}(T) = \delta\mathcal{L}$，即得 $\delta\mathcal{L} = \left(\int_0^T \mathbf{a}(t)^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,dt\right)\delta\boldsymbol{\theta}$。

<!--en:dd12bc7a-->
::: {.slide title="先离散再优化 vs. 先优化再离散"}

<!--en:e06cfaa8-->
[离散伴随与连续伴随]{.kicker}

<!--en:d4585228-->
- **先离散再优化（反向传播）**：通过 $\mathbf{a}_n = (\mathbf{I} + h\mathbf{J}(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$ 精确求导 $N$ 步欧拉程序（每 $\sqrt{N}$ 步设一个检查点，仅保留约 $2\sqrt{N}$ 个状态）。

<!--en:3ab86c91-->
- **先优化再离散（连续伴随）**：反向积分 $\dot{\mathbf{a}} = -\mathbf{J}^\top\mathbf{a}$；若不设检查点而反向重积分 $\mathbf{x}(t)$，收缩模态 $\lambda = 50$ 会将 `fp64` 舍入误差放大 $e^{50T} \approx 5 \times 10^{21}$ 倍。

<!--en:42592fb6-->
::: {.slide title="二维情形下离散伴随与连续伴随的度量"}

<!--en:1b718c47-->
[数值验证]{.kicker}

<!--en:07cedd21-->
在平面螺旋场 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ 上，取 $T = 2$ 时的损失 $\mathcal{L} = \frac{1}{2}\|\mathbf{x}(T)\|^2$，连续伴随积分为 $\frac{\partial\mathcal{L}}{\partial\mathbf{A}} = \int_0^T \mathbf{a}(t)\mathbf{x}(t)^\top\,dt$：

<!--en:d7204d29-->
::: {.slide title="代价 3：反向积分以 e^(λT) 放大数值漂移"}

<!--en:0b618086-->
[内存与数值漂移]{.kicker}

<!--en:29a0a0e2-->
反向伴随遍历在计算雅可比矩阵 $\mathbf{J}(\mathbf{x}(t))$ 时需要前向状态 $\mathbf{x}(t)$。如果丢弃前向轨迹并从 $\mathbf{x}(T)$ 出发以 $O(1)$ 内存反向重积分 $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$，会出现什么问题？

<!--en:cd8dfc72-->
- **前向收缩 = 反向爆炸**：稳定的前向模态 $\dot{x} = -\lambda x$（$\lambda > 0$）在从 $T$ 向 $0$ 反向积分时会变成不稳定的反向模态 $\dot{x} = +\lambda x$。

<!--en:91ce63f4-->
- **Float64 舍入误差的灾难性放大**：对刚性模态 $\lambda = 50$，存储的终端状态 $\mathbf{x}(T)$ 中量级为 $\delta \approx 10^{-16}$ 的 `float64` 舍入误差会放大至 $e^{50T}\delta$：
  - 在 $T = 0.25$ 时：漂移为 $e^{12.5} \cdot 10^{-16} \approx 2.7 \times 10^{-11}$。
  - 在 $T = 1.00$ 时：漂移为 $e^{50} \cdot 10^{-16} \approx 5 \times 10^{5}$（彻底摧毁轨迹与梯度）。

<!--en:97aa55fa-->
**系统最佳实践**：采用**先离散再优化**（穿过求解器反向传播）并每 $\sqrt{N}$ 步配合**激活检查点**——对 $N = 1000$ 仅需保存 $2\sqrt{N} \approx 63$ 个状态，且各段均沿时间*前向*重算，绝不逆着稳定方向积分。

<!--en:59a580f8-->
::: {.slide title="Liouville 方程：瞬时变量替换"}

<!--en:f63dcac2-->
[连续归一化流]{.kicker}

<!--en:f51b625b-->
在短步长 $h$ 上，流的雅可比矩阵 $\mathbf{I} + h\mathbf{J} + o(h)$ 满足 $\det(\mathbf{I} + h\mathbf{J}) = 1 + h\operatorname{tr}(\mathbf{J}) + O(h^2)$。令 $h \to 0$ 即得 **Liouville 迹法则**：

<!--en:a28eef25-->
- **消除 $O(d^3)$ 行列式**：只需一阶迹即可沿轨迹积分对数密度。

<!--en:e530ae49-->
::: {.slide title="作为体积收缩与密度变化的散度"}

<!--en:9914b045-->
[几何直觉]{.kicker}

<!--en:fffe81dd-->
从 $0$ 到 $T$ 积分 $-\operatorname{tr}(\mathbf{J})$，用单个路径积分替代了 $O(d^3)$ 逐层对数行列式之和：

<!--en:277c5376-->
- **线性特例（雅可比公式）**：对 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$，有 $\det(e^{\mathbf{A}t}) = e^{t\operatorname{tr}\mathbf{A}}$。在收缩螺旋场上（$\operatorname{tr}\mathbf{A} = -0.5 - 0.5 = -1$），圆盘面积在 $t = 1.2$ 时缩小为 $e^{-1.2} \approx 0.30$，而沿每条轨迹的密度上升为 $e^{+1.2} \approx 3.32$。

<!--en:c98c53ce-->
::: {.slide title="沿非线性流验证迹积分"}

<!--en:1b718c47-2-->
[数值验证]{.kicker}

<!--en:3915a277-->
在非线性 8 单元 `tanh` 向量场 $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1)$ 上，散度 $\operatorname{tr}\mathbf{J}(\mathbf{x})$ 沿轨迹连续变化，但其 RK4 时间积分与有限差分算得的对数行列式 $\log|\det D\Phi_1(\mathbf{x}_0)|$ 仍吻合到 8 位有效数字：

<!--en:178fed37-->
::: {.slide title="Hutchinson 迹估计量与 FFJORD"}

<!--en:892c09d3-->
[随机迹估计]{.kicker}

<!--en:b3110c1f-->
对任意满足 $\mathbb{E}[\boldsymbol{\epsilon}\boldsymbol{\epsilon}^\top] = \mathbf{I}$ 的各向同性探针 $\boldsymbol{\epsilon}$，**Hutchinson 估计量**仅用**一次**反向模式 VJP 即可计算 $\operatorname{tr}(\mathbf{J})$：

<!--en:29a8ec71-->
- **Rademacher（$\epsilon_i \in \{\pm 1\}$）优于高斯**：由于 $\epsilon_i^2 \equiv 1$ 是确定性的，Rademacher 探针具有**零对角方差**（$2\sum_{i \neq j} S_{ij}^2$ 对比高斯的 $2\sum_{i,j} S_{ij}^2$）。

<!--en:e45d9dfc-->
::: {.slide title="d = 50 维下 Rademacher 与高斯探针基准对比"}

<!--en:6326b828-->
[估计量方差]{.kicker}

<!--en:65c12617-->
在 $d = 50$ 维向量场 $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) - \mathbf{x}$ 上，拉力项 $-\mathbf{x}$ 向每个对角元素 $J_{ii}$ 贡献 $-1$（$\operatorname{tr}\mathbf{J} \approx -50$）。由于 Rademacher 探针确定地满足 $\boldsymbol{\epsilon}^\top\boldsymbol{\epsilon} = d = 50$，它避免了高斯探针 $2\sum_i J_{ii}^2 \approx 100$ 的对角方差惩罚：

<!--en:ff1dd51c-->
::: {.slide title="代价 4：路径上的固定探针 vs. 刷新探针"}

<!--en:49ab8b88-->
[FFJORD 设计权衡]{.kicker}

<!--en:126e6c22-->
跨越 $N$ 个求解器步积分 $\int_0^T \boldsymbol{\epsilon}^\top\mathbf{J}(\mathbf{x}(t))\boldsymbol{\epsilon}\,dt$ 时，应当在整个轨迹上固定一个探针 $\boldsymbol{\epsilon}$，还是每步抽取新探针 $\boldsymbol{\epsilon}_n$？

<!--en:94dfc910-->
- **每步刷新探针（$\text{SD} \propto 1/\sqrt{N}$）**：独立步误差相互抵消（标准差从 $N=10$ 时的 $1.7$ 降至 $N=1000$ 时的 $0.17$），但向 ODE 右端注入白噪声，破坏自适应步长控制器。

<!--en:70f3774d-->
- **固定探针（FFJORD 标准）**：固定 $\boldsymbol{\epsilon}$ 使增广 ODE 保持确定且光滑，适配 RK45 与伴随反向传播，而小批量 SGD 会在样本与迭代步之间平均掉 $O(1)$ 的探针方差。

<!--en:30c238e5-->
::: {.slide title="可逆残差块 vs. 连续流"}

<!--en:d2e8dcc7-->
[离散收缩级数]{.kicker}

<!--en:c32ff1ee-->
如果不取 $h \to 0$ 的连续极限，而是保留离散残差步 $F(\mathbf{x}) = \mathbf{x} + \mathbf{g}(\mathbf{x})$，情况如何？

<!--en:8a783be6-->
- **Banach 收缩可逆性（$c < 1$）**：若 $\mathbf{g}$ 的利普希茨常数 $c = \|\mathbf{J}_{\mathbf{g}}\|_2 < 1$（谱规范化），则 $\mathbf{x} = \mathbf{y} - \mathbf{g}(\mathbf{x})$ 为收缩映射，从而 $F$ 是全局双射，其逆可通过不动点迭代以几何速率 $c^k$ 求得。

<!--en:f9e34fbb-->
- **幂级数对数行列式（i-ResNet）**：当 $\|\mathbf{J}_{\mathbf{g}}\|_2 \le c < 1$ 时，按 $\mathbf{J}_{\mathbf{g}}$ 的特征值展开 $\log(1 + \lambda_i)$，可将离散对数行列式写成无穷迹级数：
  $$\log\det(\mathbf{I} + \mathbf{J}_{\mathbf{g}}) = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\!\left(\mathbf{J}_{\mathbf{g}}^k\right)$$

<!--en:87249839-->
- **为何连续流胜出**：离散可逆 ResNet 必须限制 $\|\mathbf{J}_{\mathbf{g}}\|_2 < 1$ 且每层付出 $K$ 次顺序 VJP 来截断幂级数，而连续归一化流**仅需 $k = 1$ 的线性迹项** $h\operatorname{tr}(\mathbf{J})$，且无利普希茨上限约束。

<!--en:a0363035-->
::: {.slide title="带运行代价的伴随方程与动能正则化"}

<!--en:9ec76c86-->
[扩展伴随 ODE]{.kicker}

<!--en:54cd0d73-->
实践中，连续归一化流常在终端损失 $\ell_T(\mathbf{x}(T))$ 之外加入运行积分惩罚 $\mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol{\theta}, t)\,dt$，以鼓励笔直、非刚性的轨迹：

<!--en:e453a38a-->
- **带运行源项的伴随 ODE**：推广变分证明会在反向传播中引入连续源项 $-\nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t)$，沿途注入灵敏度：
  $$\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^{\!\top}\mathbf{a}(t) - \nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t), \qquad \mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$$

<!--en:c16d833e-->
- **动能与雅可比 Frobenius 正则化（RNODE）**：惩罚 $\ell(\mathbf{x}, \boldsymbol{\theta}, t) = \|\mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)\|^2 + \lambda\|\mathbf{J}(\mathbf{x}, t)\|_F^2$ 可避免弯曲、刚性轨迹，使自适应求解器的求值次数减少数个数量级。

<!--en:2bf2e644-->
::: {.slide title="概念检验：表达能力、伴随与密度"}

<!--en:26a317d8-->
[检验理解]{.kicker}

<!--en:5301bcce-->
检验你对神经常微分方程与连续归一化流的理解：

<!--en:acdd2a93-->
1. **一维流障碍**：为何单层残差块 $x \mapsto x - 3x = -2x$ 可以翻转实数线的方向，而 $\mathbb{R}$ 上没有任何利普希茨神经 ODE $\dot{x} = f(x, t)$ 能实现 $(-1, 1) \mapsto (2, -2)$？

<!--en:179fb183-->
2. **检查点 vs. 反向重积分**：在含快衰减模态 $\lambda = 50$、时长 $T = 1$ 的系统上，为何激活检查点保持稳定，而反向状态重积分会丢掉 `float64` 的全部 16 位精度？

<!--en:dbfb637a-->
3. **迹估计量选择**：对于对角雅可比矩阵 $\mathbf{J} = \mathrm{diag}(c_1, \ldots, c_d)$，单个 **Rademacher** Hutchinson 探针 $\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}$ 的方差是多少？

<!--en:557b98b6-->
**解答**：

<!--en:45690742-->
1. 在一维中，$-1$ 与 $+1$ 的连续轨迹若要反序，必在某个中间时刻 $s \in (0, T)$ 相交，违背 Picard–Lindelöf 唯一性定理。而 $hL = 3 > 1$ 的离散步可以直接一步跨越原点。

<!--en:f71290ac-->
2. 检查点在前向遍历时保存状态，且仅沿时间**前向**重算短分段（$e^{-50\Delta t}$ 会收缩误差），从不反向积分，从而避免 $e^{+50T} \approx 5 \times 10^{21}$ 放大舍入误差。

<!--en:18858dd5-->
3. **零**。对对角矩阵，所有 $i \ne j$ 均有 $S_{ij} = 0$，且 $\sum_i \epsilon_i^2 c_i = \sum_i (\pm 1)^2 c_i = \sum_i c_i = \operatorname{tr}(\mathbf{J})$，单个 Rademacher 探针即可精确求得迹。

<!--en:e58b2a6d-->
::: {.slide title="小结：神经常微分方程、伴随法与连续流"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:043dda0e-->
| 组成部分 | 连续方程 | 计算开销与实践权衡 |

<!--en:21023a7a-->
| **神经 ODE 前向映射** | $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ | 双射映射 $\Phi_T$；需高精度求解器（RK4）或直接回归才能学到真正的流 |

<!--en:d446f1bf-->
| **连续伴随 ODE** | $\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^\top\mathbf{a}(t)$，$\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ | 每步 1 次 VJP 反向传播灵敏度；使用前向检查点以避免 $e^{\lambda T}$ 漂移 |

<!--en:d0958aa9-->
| **参数梯度** | $\frac{\partial\mathcal{L}}{\partial\boldsymbol{\theta}} = \int_0^T \left(\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\right)^\top\mathbf{a}(t)\,dt$ | 穿过欧拉法的反向传播对离散程序精确，与精确流梯度相差 $O(h)$ |

<!--en:8d2cec5d-->
| **瞬时对数密度** | $\frac{d}{dt}\log p_t(\mathbf{x}(t)) = -\operatorname{tr}\!\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right) = -\nabla\cdot\mathbf{f}$ | 用一维迹的路径积分替代 $O(d^3)$ 离散雅可比行列式 |

<!--en:f671b1a5-->
| **Hutchinson 迹（FFJORD）** | $\operatorname{tr}(\mathbf{J}) = \mathbb{E}\!\left[\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}\right]$（$\epsilon_i \in \{\pm 1\}$） | 每步 1 次 VJP 得无偏迹估计；Rademacher 探针消除对角方差 |
