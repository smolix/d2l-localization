<!--en:7902ddfd-->
# 延伸阅读

<!--en:e3a1d72f-->
七节内容带我们从单个点的轨迹一路走到了将噪声化作数据的流，途中也掠过了不少未曾驻足的问题。物理系统中的噪声究竟对应哪一种随机积分？当模型本身就是 SDE 时，伴随方程会变成什么样？下面每一则条目都拾起这样一个问题，并指明答案所在。

<!--en:25736441-->
扩散模型的工程实践归属 :numref:`chap_diffusion` 及其延伸阅读（:numref:`sec_diffusion-further-reading`），因此那里讨论过的方法在此只作指引，不再赘述。留在这里的都是数学主题。我们建议优先阅读三条：指数积分器（扩散采样器得以少步采样的原因之一）、Wasserstein 梯度流（阐明扩散密度究竟在沿什么目标下降），以及薛定谔桥（最优配对的随机对应物）。其余条目则按需选读。止步于 :numref:`sec_mdl-flow-matching-transport` 的读者不会遗漏全书后续用到的任何前置知识。

<!--en:86e5b87a-->
## 求解器

<!--en:96f8e5b4-->
### 指数积分器

<!--en:85c914c1-->
带有学得分数之 VP 过程的概率流 ODE（:numref:`sec_mdl-score-based-generative-modeling`）$\dot{\mathbf x}=-\tfrac12\beta\,\mathbf x-\tfrac12\beta\,\mathbf s_{\boldsymbol\theta}(\mathbf x,t)$ 是半线性的：一个闭式已知的线性项加上一个学得的非线性项。龙格–库塔步同时离散化这两部分，因此线性项不仅会增加误差，还会经由 :numref:`sec_mdl-stiffness-implicit` 的稳定性上限限制步长——无论学得部分有多光滑。这是一种浪费，因为线性项本来就可以精确求解。指数积分器（exponential integrator）将学得部分视作受驱线性方程的外部输入（:numref:`subsec_mdl-ode-driven-linear`）：用常数变易公式精确推进线性项，只对学得部分的积分做近似。

<!--en:a0ad20ba-->
如果在一步内把学得部分保持为常数，结果就是那一小节的零阶保持，只不过输入换成了网络输出。若该输出不变，这一步就是精确的；因为它会变化，所以是一阶方法。本章其实已经无意中用过它一次：:numref:`sec_mdl-ddim-guidance` 中除以 $\sqrt{\bar\alpha_t}$ 正是消去了线性项，而 DDIM 在一步跨步内固定了噪声预测。因此 DDIM 正是一阶指数积分器。

<!--en:6ddb12f6-->
这一家族的采样器区别在于步内固定的是哪种输出（分数、噪声预测还是干净点预测）以及采用哪种时间变量。更高阶的方法则用穿过若干个预测值的多项式代替常数。:citet:`Hochbruck.Ostermann.2010` 系统综述了相关理论。建立在其上的扩散采样器包括 DEIS :cite:`Zhang.Chen.2023` 与 DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022`；后者是 :numref:`sec_diffusion-samplers` 中练习 :exref:`ex_samplers-dpm-solver` 的主题，其后续工作列于 :numref:`sec_diffusion-further-reading`。对 SDE 应用同样思想，即得 :numref:`sec_mdl-sdes` 中练习 :exref:`ex_mdl-sdes-exact-vp-discretization` 的指数欧拉–丸山步。

<!--en:c8d19ae2-->
### 几何积分与蛙跳法

<!--en:a097bea8-->
在无摩擦谐振子上，前向欧拉法每步增加能量，后向欧拉法每步损耗能量，因此长时间运行后前者发散飞出、后者停在原点。高阶方法也只是推迟这一现象。*几何积分*（geometric integration）对数值方法提出了不同的要求：无论是否紧贴精确轨迹，都要保持精确流的某种几何结构。*辛*（symplectic）方法（例如辛欧拉法或蛙跳法）像精确流一样保持位置–动量平面上的面积（更高维下即体积）。

<!--en:3c680ab6-->
后向误差分析随之证明：在 $1/h$ 的指数级小误差范围内，这类方法追踪的是一个略微修正之能量函数的精确流。因此，它在真实能量上的误差在极长时间内始终保持有界，而不会随时间范围增长。:numref:`sec_mdl-euler-runge-kutta` 中的练习 :exref:`ex_mdl-odes-solvers-symplectic-euler` 求出了谐振子上辛欧拉法所守恒的修正能量：其等值线是贴近真实圆周的椭圆。梯度下降有完全平行的分析（以损失替代能量），它给损失添加的修正项正是 :citet:`Barrett.Dherin.2021` 的隐式梯度正则化（见同一节的练习 :exref:`ex_mdl-odes-solvers-implicit-gradient-regularization`）。:citet:`Hairer.Lubich.Wanner.2006` 发展了这一理论。

<!--en:88e5e63d-->
蛙跳法也是哈密顿蒙特卡罗（Hamiltonian Monte Carlo）:cite:`Duane.Kennedy.Pendleton.ea.1987,Neal.2011` 内部的积分器。该采样器通过模拟势能等于目标负对数密度的无摩擦粒子来提议远距离转移，再由 Metropolis 规则接受或拒绝（:numref:`sec_mdl-bayes-mcmc`）。之所以能保持高接受率，是因为蛙跳法的能量误差始终有界；又因蛙跳步可逆且保体积，接受规则只需比较两个能量值，无需计算雅可比行列式。

<!--en:77bb31eb-->
## 连续时间模型

<!--en:1902d89b-->
### 具有廉价行列式的流

<!--en:0bb35516-->
离散归一化流对每一层施加结构限制以使雅可比行列式易于计算，:numref:`sec_mdl-continuous-normalizing-flows` 提到了最常见的限制——三角雅可比矩阵——但未说明网络层如何获得它。耦合层（coupling layer）:cite:`dinh2014nice,dinh2017density` 保持一半坐标不变，用这一半坐标的函数去平移和缩放另一半坐标。它的雅可比矩阵是三角阵，且只需一次减法和一次除法即可求逆。单层只改变一半状态，因此需要堆叠多层并在层间轮换两半坐标的角色。

<!--en:dbec08fc-->
可逆残差网络 :cite:`Behrmann.Grathwohl.Chen.ea.2019` 则施加了另一种限制。残差块即一步欧拉更新（:numref:`sec_mdl-neural-odes`），只要残差分支的利普希茨常数小于一，这一步就是可逆的，正如利普希茨向量场的流一样（:numref:`subsec_mdl-ode-flow-map`）。其雅可比矩阵保持一般形状，对数行列式通过 :numref:`sec_mdl-neural-odes-cnf` 中练习 :exref:`ex_mdl-odes-solvers-residual-logdet` 的幂级数估计。:citet:`Papamakarios.Nalisnick.Rezende.ea.2021` 综述了各类归一化流家族及其各自的取舍。

<!--en:7b17430b-->
### 可逆求解器与正则化流

<!--en:c4a80ee0-->
:numref:`sec_mdl-adjoint-method` 中的伴随法通过在反向遍历时重构前向状态来节省内存，而收缩流会放大重构中的舍入误差。重构其实还有第二种误差，甚至不需要收缩就会出现：求解器的一个反向步虽然接近前向步的逆，但并非精确的代数逆。因此反算回来的状态与前向走过的状态并不一致，所得梯度也不是实际运行计算图的精确梯度。可逆求解器（reversible solver）通过设计使每一步都能被精确代数撤销，从而消除了这第二种误差。但舍入误差仍会被放大，因此对刚性向量场而言，检查点依然是更稳妥的选择；:citet:`Kidger.2022` 第 5 章比较了两者。

<!--en:6153f544-->
按似然训练的流没有理由天生易于积分：似然只取决于每个点最终落在哪里，而不管它走了多曲折的路线。为此，:citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` 在训练时惩罚动能 $\int\mathbb{E}\|\mathbf f_{\boldsymbol\theta}\|^2\,dt$。在两个固定端点之间，恒速直线路径具有最小动能，因此该惩罚能把路径拉直，使求解器用极少步数就能走完。流匹配则通过笔直的回归目标以及噪声与数据的配对追求同样的目标（:numref:`sec_mdl-ot-connection`）。

<!--en:b9a0c8c8-->
### 潜在微分方程与受控微分方程

<!--en:2a366507-->
本章的模型将初始状态映射到终态。而像病人医疗记录这样的时间序列是在不规则时刻陆续到达的，模型应当在每次新观测到来时实时吸纳它。潜在 ODE（latent ODE）:cite:`Rubanova.Chen.Duvenaud.2019` 只做到了一半：它把观测编码为单个初始状态，再在任意时刻集合上解码轨迹，因此后续新到达的观测无法改变既有走向。

<!--en:91cbfb6c-->
神经受控微分方程（neural controlled differential equation）:cite:`Kidger.Morrill.Foster.ea.2020` 让每一次观测都能实时发挥作用。它直接用插值后的数据路径 $\mathbf X_t$ 驱动状态：$d\mathbf z=\mathbf f_{\boldsymbol\theta}(\mathbf z)\,d\mathbf X_t$，其中 $\mathbf f_{\boldsymbol\theta}$ 为矩阵值函数。该方程在形式上像以数据路径替代布朗路径的 SDE，但插值路径是光滑的，因此积分是普通积分。它的欧拉步 $\mathbf z_{n+1}=\mathbf z_n+\mathbf f_{\boldsymbol\theta}(\mathbf z_n)(\mathbf X_{n+1}-\mathbf X_n)$ 正是一个读取数据增量的循环神经网络。

<!--en:5a42a7b9-->
### 作为相互作用粒子的 Transformer

<!--en:80d6cc3a-->
残差网络通过欧拉步移动单个状态（:numref:`sec_mdl-neural-odes`）。而 Transformer 同时移动序列中的所有词元，且注意力机制使每个词元的速度取决于其他词元的位置——词元就是彼此相互作用的粒子。:citet:`Geshkovski.Letrouit.Polyanskiy.ea.2023` 在一个理想化模型（其中层规范化把每个词元保持在单位球面上）中研究了这一系统，证明随着深度增加，词元会逐渐聚集成簇。它与本章的唯一区别在于：速度场依赖于它自身所搬运的密度，因此连续性方程关于密度不再是线性的。

<!--en:1842496b-->
## 噪声

<!--en:30de2a42-->
### Wasserstein 梯度流

<!--en:e36d2003-->
梯度流上的点沿损失函数下降（:numref:`sec_mdl-gd-as-solver`）。扩散过程的概率密度同样按福克–普朗克方程确定性地演化，它是否在沿某个目标下降？当漂移是梯度场 $\mathbf f=-\nabla V$ 且 $g$ 为常数时，答案是肯定的：此时密度沿自由能 $\mathcal F(p)=\int Vp\,d\mathbf x+\tfrac{g^2}2\int p\log p\,d\mathbf x$ 下降。第一项是平均势能，当全部质量都聚在 $V$ 的最低点时最小；第二项是负熵，当质量充分摊开时最小。漂移服务于第一项，噪声服务于第二项，两者在正比于 $e^{-2V/g^2}$ 的平稳密度处达成平衡。

<!--en:ae635dea-->
最速下降取决于如何度量距离，而这里两个密度之间的距离必须是度量将一方输运为另一方之代价的 2-Wasserstein 距离。:numref:`sec_mdl-gd-as-solver` 中的后向欧拉步展示了距离如何进入：对凸损失，它最小化 $\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$。JKO 格式 :cite:`Jordan.Kinderlehrer.Otto.1998` 正是将点换成密度、将平方距离换成传输代价的同一步骤：$p_{k+1}=\arg\min_p\,\mathcal F(p)+\tfrac1{2\eta}W_2^2(p,p_k)$。当 $\eta\to0$ 时，其迭代步收敛于福克–普朗克方程的解。

<!--en:b007d2c8-->
最值得记住的特例是朗之万动力学：其漂移为目标分数的一半，噪声满足 $g=1$（:numref:`sec_mdl-langevin-sampling`）。记目标为 $p_\infty$（保留 $p$ 表示粒子云的密度），则 $V=-\tfrac12\log p_\infty$，自由能化为 $\tfrac12D_{\textrm{KL}}(p\,\|\,p_\infty)$。一团朗之万粒子实际上是在用传输距离度量的空间里，对其到目标的 KL 散度做梯度下降。这正是从连续性方程到 Benamou–Brenier :cite:`Benamou.Brenier.2000`，传输思想在本章反复浮现的根本原因。

<!--en:00509409-->
### 物理噪声与 Wong–Zakai 定理

<!--en:ce3236a7-->
:numref:`sec_mdl-ito-integral` 用左端点定义了伊藤积分，并指出定义 Stratonovich 积分的中点法则保留了普通链式法则。究竟哪一种描述物理系统？物理系统中的噪声并不是布朗路径：它具有短记忆和光滑路径，而对光滑路径只有一种积分，即普通积分。:citet:`Wong.Zakai.1965` 证明，当这类光滑噪声路径逼近布朗路径时，普通微分方程的解收敛于 Stratonovich 解。在一维中，$dX=f\,dt+g\,dW$ 的 Stratonovich 解读等价于漂移为 $f+\tfrac12g\,\partial_xg$ 的伊藤方程。

<!--en:c76997b9-->
对于扩散模型的加性噪声，两种解读完全一致；对于乘性噪声两者则不同，而该定理指明了如何抉择。如果方程理想化的是光滑物理噪声，应按 Stratonovich 理解；如果模型构建在离散时间中、系数看不见它所乘的未来增量，则应按伊藤理解——随机梯度下降的每一步就属于后者。

<!--en:5ec6a72e-->
### 作为 SDE 的随机梯度下降

<!--en:980ad8bf-->
梯度下降是梯度流上的前向欧拉法（:numref:`sec_mdl-gd-as-solver`），那么随机梯度下降是谁的离散化？小批量梯度等于全梯度加上噪声，其协方差 $\boldsymbol\Sigma$ 随批量大小 $B$ 按 $1/B$ 缩小。:citet:`Li.Tai.E.2017` 提出如下 SDE：$d\boldsymbol\theta=-\nabla\mathcal L\,dt+\sqrt{\eta}\,\boldsymbol\Sigma^{1/2}d\mathbf W$。对其走一步步长为 $\eta$ 的欧拉–丸山法，噪声系数再乘以一个 $\sqrt\eta$，结果恰好是学习率为 $\eta$ 的一步随机梯度下降。

<!--en:8af7bb48-->
因此学习率出现了两次：既作为步长，又留在噪声幅度里。当 $\boldsymbol\Sigma$ 处处等于单位阵的同一倍数 $c\,\mathbf I$ 时，上述自由能直接适用（$V=\mathcal L$、$g^2=\eta c$），在熵与损失之间权衡。从这个意义上说，学习率扮演着温度的角色。在二次损失上，迭代点稳定于一个 OU 过程的平稳高斯分布（:numref:`sec_mdl-ornstein-uhlenbeck`），其方差随比值 $\eta/B$ 增长。:citet:`Mandt.Hoffman.Blei.2017` 利用这一点把随机梯度下降当作近似后验采样器。该模型依赖小学习率和近似高斯的梯度噪声，而在实践中这两条假设都可能失效。

<!--en:a5f93a21-->
### 神经 SDE

<!--en:e056f93e-->
当学得的模型本身就是带可学习漂移和可学习噪声幅度 $g$ 的 SDE 时，伴随方程会变成什么？它会变成由同一条布朗路径驱动的反向 SDE，而该布朗路径必须存储或由随机种子重新生成 :cite:`Li.Wong.Chen.ea.2020`。损失函数也会随之改变：由于模型输出是随机的，无法拿单个终点去比对单个目标，训练信号必须是整条路径分布之间的散度，或者比较路径分布的判别器 :cite:`Kidger.2022`。

<!--en:b376600f-->
对于具有相同 $g$、漂移分别为 $\mathbf f$ 与 $\mathbf f'$ 的两个过程，Girsanov 定理 :cite:`Oksendal.2003` 以闭式给出了这一路径散度：两者路径分布之间的 KL 散度等于起点分布的 KL 散度加上 $\tfrac12\int\mathbb{E}\|\mathbf f-\mathbf f'\|^2/g^2\,dt$（期望取自第一个过程的路径）。关于 $g$ 相同的条件不能省去：具有不同 $g$ 的两个过程仅凭单条路径的二次变差就能分辨开来（:numref:`sec_mdl-quadratic-variation`），其路径分布之间的 KL 散度为无穷大。

<!--en:68bbb405-->
由 :numref:`subsec_mdl-f-div-data-processing` 中的数据处理不等式，终点分布之间的差异不可能大于路径分布之间的差异。因此，将 Girsanov 公式应用于扩散模型的精确反向漂移与学得反向漂移，就得到了 :numref:`sec_mdl-score-matching-diffusion-flow` 中练习 :exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound` 不用路径测度推导出的似然上界。

<!--en:88b03294-->
## 学得的生成器

<!--en:08b536d0-->
沿着这一方向的后续内容大多已在 :numref:`chap_diffusion` 中讲授。预测目标、损失权重与噪声调度见 :numref:`sec_diffusion-design-space`，那里用对数信噪比（按 :numref:`sec_mdl-ddim-guidance` 的记号为 $-2\log\bar\sigma_t$）统一梳理了各种选择 :cite:`Kingma.Salimans.Poole.ea.2021`；单步或少步生成见 :numref:`sec_diffusion-few-step`。以下四个主题位于两章之外。

<!--en:941c0c9a-->
### 切片分数匹配

<!--en:b796e83f-->
:numref:`sec_mdl-score-matching` 因求迹代价太高而搁置了隐式分数匹配，并提到了一条未走的出路：用 Hutchinson 估计量，每个随机方向只需一次向量–雅可比积。以此估计量训练的方法称为切片分数匹配（sliced score matching）:cite:`Song.Garg.Shi.ea.2019`。它直接学习数据本身的分数，无需挑选噪声水平。但扩散模型用不上这个优点：它本来就需要所有噪声水平上加噪数据的分数，而去噪分数匹配无需算迹就能给出这些分数，这正是去噪分数匹配成为标准的原因。

<!--en:dd71487c-->
### 分数误差与采样误差

<!--en:c5634f2d-->
本章几乎所有采样器都在精确分数上运行，而训练出的分数在任何地方都不精确。它需要准到什么程度？只需平均意义下足够准即可。:citet:`Chen.Chewi.Li.ea.2023` 将数据分布与离散化反向 SDE 输出之间的全变差距离界定为三项之和，而本章已经逐一遇见过它们：第一项是 $p_T$ 与采样器起点高斯分布的距离，按 $e^{-T}$ 衰减；第二项是离散化误差，随维度增大、随步长缩小（:numref:`sec_mdl-time-reversal` 测量了这两项）；第三项则是加噪数据下分数的均方根误差，也就是去噪损失超出下界的部分。该定理说明除此以外别无他项，而且前提极其温和：数据二阶矩有限，且加噪密度的分数利普希茨连续。它并不要求单峰分布，因此覆盖了 :numref:`sec_mdl-langevin-sampling` 中击败朗之万动力学的双峰情形。

<!--en:77190567-->
### 薛定谔桥与熵正则最优传输

<!--en:14cbdb7b-->
1931 年薛定谔提出了一个关于粒子的问题：一团自由扩散的粒子，现在呈现某种形状，稍后却呈现另一种极罕见的形状——它最可能是以什么方式到达那里的？对大量独立粒子而言，观察到整团粒子遵循另一路径分布律的概率呈指数衰减，衰减速率正是该路径分布律相对于自由扩散的 KL 散度。因此答案就是在所有具有给定两端边缘分布的路径分布律中，与自由扩散 KL 散度最小的那个，称为*薛定谔桥*（Schrödinger bridge）。

<!--en:636411c2-->
将薛定谔桥与 :numref:`sec_mdl-ot-connection` 中的小批量配对并列对照：小批量配对在每个批次上求精确指派，训练出的生成器是 ODE；而薛定谔桥用熵正则最优传输方案配对两端（通过 :numref:`subsec_mdl-sinkhorn` 中的 Sinkhorn 迭代求得 :cite:`Cuturi.2013,Peyre.Cuturi.2019`），训练出的生成器是 SDE。当自由扩散的噪声趋于零时，该传输方案趋于最优传输方案。

<!--en:309ef511-->
与扩散模型相比，薛定谔桥是更难的问题。扩散模型固定了前向过程，只学习反向过程，且只是近似抵达先验；而薛定谔桥要在有限时间内精确连接两个给定分布，因此两个方向都必须学习。:citet:`DeBortoli.Thornton.Heng.ea.2021` 交替拟合前向与反向扩散，而交替的第一轮恰好就是训练一个扩散模型。:citet:`Albergo.Boffi.VandenEijnden.2023` 则不解桥问题就同时得到了 ODE 与 SDE 两类生成器：取任意两分布的样本 $\mathbf x_0$、$\mathbf x_1$ 与独立高斯 $\mathbf w$，路径 $a_t\mathbf x_0+b_t\mathbf x_1+c_t\mathbf w$（$c_t$ 在两端为零）的边缘分布可由一个 ODE 或一整族 SDE 生成（见 :numref:`sec_mdl-flow-matching-transport` 中的练习 :exref:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants`）。

<!--en:ea666aec-->
### 直线耦合与最优耦合

<!--en:c1e1db73-->
重流不再改变的配对拥有笔直且不相交的路径，但在一维以上它未必是最优的。:numref:`sec_mdl-ot-connection` 的例子把高斯点云中的每个点与其四分之一圈旋转配对：线段永不相交，代价却是 $4$，而 $W_2^2=0$。这个配对多出来的、最优配对所没有的，是旋转。最优流的速度场必须是梯度场 :cite:`Benamou.Brenier.2000`，而绕原点旋转点云的场不是梯度场。

<!--en:9c6d535b-->
为此，:citet:`Liu.2022` 将速度场限制为梯度 $\nabla\phi_t$，并论证在这种受限重流下保持不变的配对就是最优配对。但该结论所需的条件比其假设的更强：:citet:`Hertrich.Chambolle.Delon.2025` 在输运中的点云于每一时刻都覆盖全空间时证明了这一结论，同时也给出了点云由分离片段构成时的反例。因此这一限制仍未彻底解决 :numref:`sec_mdl-ot-connection` 留下的问题：如何仅靠训练就找到最优配对。

<!--en:77fc72da-->
## 动力学与生成流综合资源

<!--en:d87a6a53-->
在打开下方参考文献前先提醒一句：MIT 讲义与课程、《Flow Matching Guide》以及两篇流匹配论文的时间方向都是从 $0$ 处的噪声走向 $1$ 处的数据，而本章采用相反的方向（:numref:`fig_mdl-dyn-time-conventions`）。

<!--en:cd0bff15-->
**书籍与讲义**

<!--en:89d51682-->
- [Nonlinear Dynamics and Chaos — Steven Strogatz](https://www.stevenstrogatz.com/books/nonlinear-dynamics-and-chaos-with-applications-to-physics-biology-chemistry-and-engineering)：以几何视角引入流、不动点及其稳定性，对应 :numref:`sec_mdl-odes-solvers` 的内容。

<!--en:a70411fb-->
- [On Neural Differential Equations — Patrick Kidger (2022)](https://arxiv.org/abs/2202.02435)：关于神经常微分方程、受控微分方程与随机微分方程的专著，完整展开了 :numref:`sec_mdl-neural-odes-cnf` 的伴随法体系，并就如何在 :numref:`sec_mdl-euler-runge-kutta` 的各类求解器间抉择给出了实用建议。

<!--en:5157c74d-->
- [Applied Stochastic Differential Equations — Särkkä & Solin](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf)：面向应用的伊藤微积分、SDE 与福克–普朗克方程教材，对应 :numref:`sec_mdl-sdes` 与 :numref:`sec_mdl-fokker-planck-probability-flow`；作者提供了完整 PDF。

<!--en:bdd1055b-->
- [Stochastic Differential Equations: An Introduction with Applications — Bernt Øksendal](https://link.springer.com/book/10.1007/978-3-642-14394-6)：关于布朗运动、伊藤积分与解的存在性理论的严谨参考书，支撑 :numref:`sec_mdl-sdes`。

<!--en:cc2b7925-->
- [Numerical Solution of Stochastic Differential Equations — Kloeden & Platen](https://link.springer.com/book/10.1007/978-3-662-12616-5)：关于欧拉–丸山法、Milstein 格式、高阶格式及其强阶与弱阶的权威参考，对应 :numref:`sec_mdl-sdes` 的数值模拟部分。

<!--en:21d945a4-->
- [An Introduction to Flow Matching and Diffusion Models (MIT 6.S184 lecture notes) — Holderrieth & Erives](https://diffusion.csail.mit.edu/docs/lecture-notes.pdf)：自包含讲义，从 SDE 与连续性方程出发推导扩散模型与流匹配，可与 :numref:`sec_mdl-score-matching-diffusion-flow` 和 :numref:`sec_mdl-flow-matching-transport` 配套阅读。

<!--en:e59c5bd6-->
**课程与教程**

<!--en:296e4fea-->
- [MIT 6.S184: Generative AI with Stochastic Differential Equations](https://diffusion.csail.mit.edu/)：从第一性原理构建扩散模型的公开课、幻灯片与实验，沿着 :numref:`sec_mdl-fokker-planck-probability-flow` 至 :numref:`sec_mdl-flow-matching-transport` 的路线展开，采用开放许可。

<!--en:d927865f-->
- [Understanding Diffusion Models: A Unified Perspective — Calvin Luo (2022)](https://arxiv.org/abs/2208.11970)：并列推导扩散模型的变分视角与基于分数的视角，对应 :numref:`sec_mdl-score-matching-diffusion-flow`。

<!--en:594ec7b6-->
- [Flow Matching Guide and Code — Lipman et al. (2024)](https://arxiv.org/abs/2412.06264)：面向 :numref:`sec_mdl-flow-matching-transport` 的流匹配详尽参考指南，配套 PyTorch 库 [`facebookresearch/flow_matching`](https://github.com/facebookresearch/flow_matching)。

<!--en:d63f4e40-->
**奠基性论文**

<!--en:c066a683-->
- [Neural Ordinary Differential Equations — Chen et al. (NeurIPS 2018)](https://arxiv.org/abs/1806.07366)：将网络动力学参数化为 ODE 并用伴随法训练，即 :numref:`sec_mdl-neural-odes-cnf` 的方法。

<!--en:813c7ef8-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Song & Ermon (NeurIPS 2019)](https://arxiv.org/abs/1907.05600)：结合去噪分数匹配与退火朗之万采样的基于分数的生成建模，对应 :numref:`sec_mdl-score-matching-diffusion-flow`。

<!--en:2265ceb8-->
- [Denoising Diffusion Probabilistic Models — Ho, Jain & Abbeel (NeurIPS 2020)](https://arxiv.org/abs/2006.11239)：:numref:`sec_mdl-score-matching-diffusion-flow` 中将其解读为离散化 SDE 的离散时间 DDPM 框架。

<!--en:cdc87fc5-->
- [Score-Based Generative Modeling through SDEs — Song et al. (ICLR 2021)](https://arxiv.org/abs/2011.13456)：将分数匹配与扩散模型统一为前向与反向 SDE，并引入 :numref:`sec_mdl-fokker-planck-probability-flow` 中的概率流 ODE。

<!--en:30f50e8f-->
- [Denoising Diffusion Implicit Models — Song, Meng & Ermon (ICLR 2021)](https://arxiv.org/abs/2010.02502)：:numref:`sec_mdl-score-matching-diffusion-flow` 中的确定性采样器，以更少步数复用已训练的 DDPM。

<!--en:4f139db9-->
- [Flow Matching for Generative Modeling — Lipman et al. (ICLR 2023)](https://arxiv.org/abs/2210.02747)：通过回归条件向量场实现无需模拟的连续流训练，即 :numref:`sec_mdl-flow-matching-transport` 的方法。

<!--en:b2ee27b6-->
- [Flow Straight and Fast: Rectified Flow — Liu, Gong & Liu (ICLR 2023)](https://arxiv.org/abs/2209.03003)：面向少步采样的直线插值路径与重流方法，对应 :numref:`sec_mdl-flow-matching-transport`。

<!--en:959bee44-->
**博客与可视化解读**

<!--en:47132f47-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/)：作者亲笔图解，将分数匹配、朗之万动力学与 :numref:`sec_mdl-score-matching-diffusion-flow` 的 SDE 图景串联起来。

<!--en:15e13d3e-->
- [What are Diffusion Models? — Lilian Weng](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)：涵盖从 DDPM 到分数 SDE 与引导机制的扩散模型综述（更新至 2024 年），对应 :numref:`sec_mdl-score-matching-diffusion-flow`。

<!--en:de445ead-->
- [Perspectives on Diffusion — Sander Dieleman](https://sander.ai/2023/07/20/perspectives.html)：阐明扩散模型如何同时是去噪器、分数估计器、反向 SDE 求解器与流，对应 :numref:`sec_mdl-score-velocity-dictionary` 中的换算词典。

<!--en:b5b5d4a7-->
- [The Annotated Diffusion Model — Hugging Face](https://huggingface.co/blog/annotated-diffusion)：逐行注释的 DDPM PyTorch 实现，将 :numref:`sec_mdl-score-matching-diffusion-flow` 的数学推导与可运行代码直接对应。

<!--en:48a210aa-->
[讨论](https://d2l.discourse.group/t/36870)
