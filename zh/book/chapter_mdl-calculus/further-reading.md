<!--en:7902ddfd-->
# 延伸阅读

<!--en:d2ffd1d7-->
在本章通篇中，我们在干净的假设下证明了主要结论，而深度学习实践经常突破这些假设：ReLU 网络布满尖角，反向模式磁带很容易超出 GPU 内存，而千维积分也不可能放到网格上。下面的简短说明概括了这些假设失效时会发生什么，随后是一份涵盖本章核心内容的精选教材、课程与教程清单。有两个主题直接关系到日常训练，值得优先阅读：解释反向传播在何种意义下穿过尖角依然有效的保守场，以及在长计算中保持内存可控的递归检查点。本书其余部分不依赖于本节。

<!--en:6b973d86-->
## 尖角处的导数

<!--en:aff6a25c-->
### 保守场

<!--en:358b97f6-->
如 :numref:`sec_mdl-single_variable_calculus` 所示，采用标准约定 $\mathrm{ReLU}'(0)=0$ 会引出一个耐人寻味的反常现象：若将恒等函数写作 $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)=x$，反向传播在 $x=0$ 处返回斜率 $0$——这个数既不是真实导数，甚至也不是 $x$ 的有效次梯度。经典次微分无法解释这一行为，因为一旦组成函数不再是凸函数，它们的和法则与链式法则就仅以集合包含的形式成立。为填补这一空白，:citet:`Bolte.Pauwels.2021` 引入了*保守场*（conservative field）——一种按构造即满足链式法则、并在零测集之外处处与普通梯度一致的集值导数推广。在每个尖角处固定任选一个斜率的反向传播，返回的始终是这样一个保守场中的元素。为什么尖角构成的例外集合小到无害？由 Rademacher 定理 :cite:`Rademacher.1919`，$\mathbb R^n$ 上的每个 Lipschitz 函数几乎处处可微，因此 ReLU 网络损失的尖角只占据一个零测集。

<!--en:303b85df-->
同一项工作还解答了一个实际问题：由这些反向传播值驱动的随机梯度下降是否依然收敛？对于由标准神经网络层构成的损失，在迭代点有界以及步长与梯度噪声满足常规条件的假设下，迭代点收敛到保守场包含零的临界点集合。该保证在精确算术下成立，而在有限精度浮点运算中，迭代点确实会落到尖角上。:numref:`sec_mdl-single_variable_calculus` 报告了 :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` 测量并在其 2023 年勘误中修正的三类数值精度下的发生频率，并表明 $\mathrm{ReLU}'(0)$ 的选择最终对训练几乎没有影响。

<!--en:6e481674-->
### 次梯度法

<!--en:862dfc2d-->
光滑优化依赖下降引理，它保证沿负梯度迈出一小步会降低目标值。非光滑函数打破了这一保证：在 $|x|$ 的极小值点处，有效次梯度 $\tfrac12$ 实际上指向上坡，如 :numref:`sec_mdl-single_variable_calculus` 所示。令人赞叹的是，次梯度法依然收敛，因为其分析追踪的是到极小值点的欧氏距离而非目标值本身。采用满足 $\sum_t\eta_t=\infty$ 且 $\sum_t\eta_t^2<\infty$ 的衰减步长时，迄今所见的最佳目标值收敛于最小值。要获得最优收敛速率则需要另一种调度：对于次梯度范数不超过 $G$、起点距极小值点距离为 $R$ 的凸函数，固定步长 $R/(G\sqrt T)$ 能使 $T$ 步迭代中的最优者落入最小值的 $RG/\sqrt T$ 邻域内。当维度超过 $T$ 时，任何仅依赖次梯度的方法都无法将这一速率改进超过常数倍 :cite:`Nesterov.2018`。关于次微分微积分的系统阐述（包括和法则以等式成立的精确条件），请参阅 :citet:`Rockafellar.1970`。

<!--en:44bd0467-->
## 向量与矩阵映射的导数

<!--en:f29c7da0-->
### 向量值映射的中值定理

<!--en:4a2725c0-->
在一维中，:numref:`sec_mdl-single_variable_calculus` 的中值定理保证存在中间点 $\xi$ 使得 $f(b)-f(a)=f'(\xi)(b-a)$。人们很容易以为同样的等式对向量值曲线 $\boldsymbol\gamma:\mathbb R\to\mathbb R^n$ 也成立，但它完全失效。取单位圆 $\boldsymbol\gamma(t)=(\cos t,\sin t)$：在 $t=2\pi$ 转完一圈后，曲线回到起点，因此 $\boldsymbol\gamma(2\pi)-\boldsymbol\gamma(0)=\mathbf 0$，但速度 $\boldsymbol\gamma'(\xi)$ 始终具有单位长度，对任意 $\xi$ 绝不为 $\mathbf 0$。在高维中得以保留的只有*中值不等式*（mean value inequality）$\|\boldsymbol\gamma(b)-\boldsymbol\gamma(a)\|\le\sup_\xi\|\boldsymbol\gamma'(\xi)\|\,|b-a|$（:citet:`Rudin.1976` 定理 5.19）。幸运的是，:numref:`sec_mdl-multivariable_calculus` 中的泰勒界从不需要该定理的向量版本，因为它们将标量值损失限制在一条线段上，在那里普通一元中值定理可直接适用。

<!--en:9d2f8415-->
### 矩阵值映射的雅可比矩阵

<!--en:792c9e0f-->
在 :numref:`sec_mdl-matrix-calculus` 中，我们对标量损失求导，因此每个梯度都方便地与对应的矩阵变量同形。但一旦对矩阵值函数关于矩阵输入求导，完整导数就变成四阶数组。保持代数线性且熟悉的标准做法是用按列堆叠算子 $\operatorname{vec}$ 将两个矩阵展平，把四阶张量转化为普通雅可比矩阵。在这种展平下，矩阵微分 $d\mathbf F=\mathbf A\,d\mathbf X\,\mathbf B$ 变为 $d\operatorname{vec}\mathbf F=(\mathbf B^\top\otimes\mathbf A)\,d\operatorname{vec}\mathbf X$，链式法则直接变成 Kronecker 积的乘法。:citet:`Giles.2008b` 为矩阵乘积、求逆、行列式与标准矩阵分解提供了一份实用的前向与反向求导规则目录。

<!--en:0a27cc09-->
## 自动微分

<!--en:e876fc98-->
### 最优雅可比累积

<!--en:e9f3b586-->
如 :numref:`sec_mdl-matrix-calculus` 所示，仅仅改变雅可比链的相乘顺序，就能使计算代价变化大约相当于层宽的倍数。对于 $K$ 个因子的直链，寻找最廉价的加括号方式是经典的矩阵链乘法问题，动态规划可在 $O(K^3)$ 时间内求解。带有分支与跳跃连接的一般计算图打开了大得多的消元顺序空间：每个中间节点都可以按任意顺序通过将其入边与出边上的偏导数相乘来消去。寻找乘法次数最少的消元顺序已被证明是 NP 完全的 :cite:`Naumann.2008`。因此，深度学习框架并不尝试全局优化消元顺序，而是提供前向模式、反向模式及其组合，把模式选择交给用户。:citet:`Griewank.Walther.2008` 以完全一般性发展了顶点、边与面消元法，并综述了求导编译器使用的启发式算法。

<!--en:a06624e4-->
### 递归检查点

<!--en:094675ad-->
:numref:`sec_mdl-matrix-calculus-autodiff` 中的单级检查点方案将峰值激活内存降至 $T/s+s$ 个存储状态，在最优块大小 $s$ 处达到 $2\sqrt T$，代价仅为一次额外的前向传播 :cite:`Chen.Xu.Zhang.ea.2016`。对于超长序列或展开的迭代求解器，即便 $O(\sqrt T)$ 内存也可能过大。在每个重算片段内部递归地应用同一思想，可将内存一路压低至 $O(\log T)$，同时需要 $O(T\log T)$ 的重算量 :cite:`Griewank.1992`。当每一步代价相同时，Griewank 的二项式检查点调度在任意给定内存预算下都被证明是最优的 :cite:`Griewank.Walther.2008`。在实践中，检查点工具为每个标记块实现单级检查点。

<!--en:17f669c1-->
PyTorch 提供 `torch.utils.checkpoint`。

<!--en:27148441-->
TensorFlow 提供 `tf.recompute_grad`。

<!--en:9ff8db7f-->
JAX 提供 `jax.checkpoint`；嵌套这些块即可手动构建递归调度。

<!--en:ddd1af4b-->
### 泰勒模式

<!--en:73310c4e-->
通过将前向模式自动微分嵌套 $k$ 次来计算 $k$ 阶方向导数是浪费的，因为每次嵌套都会使状态翻倍，每个值要携带 $2^k$ 个分量。*泰勒模式*（Taylor mode）用满足 $\varepsilon^{k+1}=0$ 的截断幂级数 $a_0+a_1\varepsilon+\cdots+a_k\varepsilon^k$ 取代对偶数，从而避免了这种指数爆炸。每条基本运算在单次扫描中传播全部 $k+1$ 个系数：乘法以 $O(k^2)$ 运算对两个系数序列做卷积，而 $\exp$、$\log$ 与 $\sin$ 等超越函数则遵循同样 $O(k^2)$ 代价的递推关系 :cite:`Griewank.Walther.2008`。:numref:`sec_mdl-matrix-calculus-autodiff` 中关于单次前向传播求二阶导数的练习正是 $k=2$ 的情形。

<!--en:1ffe76e6-->
`jax.experimental.jet` 实现了任意阶 $k$ 的泰勒模式。

<!--en:d48bdc26-->
### 前向梯度

<!--en:40b1e987-->
反向模式微分需要存储中间值的磁带，而前向模式避开了磁带，却需要每个输入参数一次扫描。:citet:`Baydin.Pearlmutter.Syme.ea.2022` 通过沿单个随机高斯切向量 $\mathbf v\sim\mathcal N(\mathbf 0,\mathbf I)$ 运行一次前向扫描并取 $(\nabla\ell^\top\mathbf v)\,\mathbf v$ 作为随机梯度估计，同时绕开了这两种开销。由于 $\mathbb{E}[\mathbf v\mathbf v^\top]=\mathbf I$，该估计无偏，对 $n$ 个参数其均方误差为 $(n+1)\|\nabla\ell\|^2$。内存磁带彻底消失，但代价同样尖锐：典型估计误差约为真实梯度范数的 $\sqrt n$ 倍，这在小模型上尚可接受，但在现代神经网络规模下则难以承受。

<!--en:3484711e-->
## 积分

<!--en:76ccb530-->
### Lebesgue 积分

<!--en:3afd9d00-->
黎曼积分将定义域划分为区间，这一策略在剧烈不连续的函数上会失效：如 :numref:`sec_mdl-integral_calculus` 所示，有理数的示性函数的带标记和永不收敛，甚至黎曼可积函数的逐点极限也未必仍为黎曼可积。Lebesgue 的洞见在于切分值域而非定义域：度量使 $f$ 超过每个高度水平的集合大小，再把这些测度相加。零测集（例如有理数集，或极坐标中的射线 $\theta=0$）毫无贡献，因此有理数示性函数的积分干净利落地等于 $0$。:numref:`sec_mdl-integral_calculus` 与 :numref:`sec_mdl-expectation-gradients` 不加证明地引用了该理论的三条主力定理：Fubini–Tonelli 定理、$n$ 维变量替换定理以及无穷区域上的积分号下求导。三者都建立在单调收敛定理与控制收敛定理之上，它们指明了何时可以交换极限与积分：若 $f_k\to f$ 逐点成立且存在单个可积函数 $g$ 满足 $|f_k|\le g$，则 $\int f_k\to\int f$ :cite:`Folland.1999`。

<!--en:aa9afb07-->
### 拟蒙特卡洛方法

<!--en:380436fc-->
在 :numref:`subsec_mdl-monte-carlo` 中，我们比较了误差按 $N^{-2/d}$ 衰减的二阶网格与误差无论维度多高均按 $N^{-1/2}$ 衰减的蒙特卡洛积分。然而纯粹的随机样本不可避免地会留下偶然的聚团与空白。*低差异*（low-discrepancy）点集（如 Sobol 序列、Halton 序列与格点法则）被构造得能更均匀地填满单位立方体，对 Hardy–Krause 意义下的有界变差被积函数达到 $O(N^{-1}(\log N)^d)$ 的误差。仅从最坏情况保证来看，这个界令人警醒：忽略常数，对 $d=2$ 要超过数千个点、对 $d=5$ 要超过 $10^{15}$ 个点，它才低于 $N^{-1/2}$。但在实践中，拟蒙特卡洛方法即使在高维中也常常优于普通蒙特卡洛，通常因为真实被积函数在任意时刻主要只依赖于少数几个有效坐标。由于确定性点集本身不提供误差条，*随机化拟蒙特卡洛*对点集做随机平移或置乱，使独立重复实验能给出无偏方差估计。:citet:`Owen.2013` 在第 15–17 章系统介绍了确定性与随机化两类方法。

<!--en:26a4906a-->
### 超越分数函数与路径法的梯度估计器

<!--en:aca1b809-->
在 :numref:`sec_mdl-expectation-gradients` 中，我们推导了分数函数与路径估计器，并用常数基线降低了分数函数估计器的方差。更精巧的控制变量利用了模型本身的结构：REBAR :cite:`Tucker.Mnih.Maddison.ea.2017` 从分数函数估计器中减去连续松弛的路径梯度，再加回其解析期望，在降低方差的同时保持对离散随机变量的无偏性。连续松弛本身——如 Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` 与直通估计器 :cite:`Bengio.Leonard.Courville.2013`——提供低方差，代价是相对于原离散目标引入偏差。第三种途径*测度值导数*（measure-valued derivative）将概率密度的导数表示为两个密度的缩放之差，并通过从两者中采样来估计梯度。:citet:`Mohamed.Rosca.Figurnov.ea.2020` 在统一框架下整合了这三大家族，并阐明了各自的适用条件。

<!--en:5fd245f8-->
## 书籍、课程与教程

<!--en:f3e47eb0-->
**书籍**

<!--en:68dc8bfa-->
- Deisenroth、Faisal 与 Ong 著 [《机器学习中的数学》（Mathematics for Machine Learning）](https://mml-book.github.io/)：第 5 章（“向量微积分”）涵盖面向机器学习的梯度、雅可比矩阵与链式法则（:numref:`sec_mdl-single_variable_calculus` 与 :numref:`sec_mdl-multivariable_calculus`）。

<!--en:22f58cb0-->
- Gilbert Strang 著 [《微积分》（Calculus）](https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/)（MIT OpenCourseWare）：免费教材，其关于积分、基本定理与重积分的章节可配合 :numref:`sec_mdl-integral_calculus` 阅读。

<!--en:04840500-->
- Petersen 与 Pedersen 著 [《矩阵秘籍》（The Matrix Cookbook）](https://archive.org/details/imm3274)：矩阵求导恒等式参考表，便于核对由微分法推导的结果（:numref:`sec_mdl-matrix-calculus`）。

<!--en:b4291163-->
- Griewank 与 Walther 著 [《导数计算：算法微分的原理与技术》（Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation）](https://epubs.siam.org/doi/book/10.1137/1.9780898717761)，以及 Naumann 著 [《计算机程序求导的艺术》（The Art of Differentiating Computer Programs）](https://epubs.siam.org/doi/book/10.1137/1.9781611972078)：关于前向与反向模式、VJP 与 JVP、检查点及求导编译器的标准专著（:numref:`sec_mdl-matrix-calculus-autodiff`）。

<!--en:6eeb657c-->
**课程与教程**

<!--en:0fa7dd2a-->
- 3Blue1Brown 的 [《微积分的本质》（Essence of Calculus）](https://www.3blue1brown.com/topics/calculus)，以及 MIT OpenCourseWare 上的 [一元微积分（18.01SC）](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/) 与 [多元微积分（18.02SC）](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/)。

<!--en:fc48b701-->
- Edelman 与 Johnson 的 [《面向机器学习及更广领域的矩阵微积分》（18.S096）](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/)（MIT OCW）、Parr 与 Howard 的 [《深度学习所需的矩阵微积分》（The Matrix Calculus You Need For Deep Learning）](https://explained.ai/matrix-calculus/)，以及 Laue、Mitterreiter 与 Giesen 的 [matrixcalculus.org](https://www.matrixcalculus.org/)。

<!--en:8c4697b5-->
- Christopher Olah 的 [《计算图上的微积分：反向传播》（Calculus on Computational Graphs: Backpropagation）](https://colah.github.io/posts/2015-08-Backprop/)、Baydin 等人的 [《机器学习中的自动微分综述》（Automatic Differentiation in Machine Learning: a Survey）](https://www.jmlr.org/papers/volume18/17-468/17-468.pdf)、JAX 文档中的 [《自动微分秘籍》（The Autodiff Cookbook）](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) 与 [Autodidax](https://docs.jax.dev/en/latest/autodidax.html)（:numref:`sec_mdl-matrix-calculus-autodiff`），以及 Mohamed 等人的 [《机器学习中的蒙特卡洛梯度估计》（Monte Carlo Gradient Estimation in Machine Learning）](https://jmlr.org/papers/v21/19-346.html)（涵盖分数函数 REINFORCE 估计器、路径重参数化与基于控制变量的方差缩减，见 :numref:`sec_mdl-expectation-gradients`）。

<!--en:9b6632a7-->
[讨论](https://d2l.discourse.group/t/36858)
