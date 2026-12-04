<!--en:7902ddfd-->
# 延伸阅读

<!--en:45df84d7-->
本节将本章发展的线性代数与数值分析、随机矩阵理论及深度学习应用相连，并附上一份涵盖本章核心内容的精选教材与课程清单。如果你的主要兴趣在深度学习，可以从随机投影、迭代求解器、随机矩阵与可训练深度以及草图方法读起，再直接跳到最后两小节关于低秩注意力与谱范数优化器的内容。本书其余部分不依赖本节内容。

<!--en:699aefbb-->
## 几何与线性映射

<!--en:73d04265-->
### 其他内积：核方法

<!--en:82d3bfd8-->
:numref:`subsec_mdl-nearest-mean` 中的最近均值规则通过一次点积将测试图像与两个类均值比较，这迫使决策边界成为平坦超平面。只要类别呈弯曲状或分裂成多个簇（如区分 T 恤与衬衫时），这种简洁性便会失效。核方法保留完全相同的几何规则，仅替换内积：我们用对应于某个其他（可能无穷维）特征空间中真正内积的相似度函数 $k(\mathbf{x},\mathbf{x}_i)$ 替代 $\mathbf{x}\cdot\mathbf{x}_i$。类均值化作该隐空间中的均值，每个训练样本以权重 $k(\mathbf{x},\mathbf{x}_i)$ 投票，所得边界便可在原始输入空间中自由弯曲。追问哪些训练点真正需要非零权重，便直接通向支持向量机。:citet:`Scholkopf.Smola.2002` 正是以这一分类器开篇，并由此构建了核方法的完整理论。

<!--en:d94e6320-->
### 随机投影

<!--en:ce2bf907-->
在 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中，我们看到高维空间 $\mathbb{R}^d$ 中的随机方向彼此几乎正交。令人惊讶的是，这一几何奇观让我们完全无需查看数据就能压缩数据集的维度。Johnson–Lindenstrauss 引理 :cite:`Johnson.Lindenstrauss.1984` 保证：对任意 $n$ 个点的集合，乘以适当缩放的随机高斯矩阵将其映入量级为 $\varepsilon^{-2}\log n$ 的 $k$ 维空间，能以高概率在 $1\pm\varepsilon$ 因子内保持全部 $\binom{n}{2}$ 对点间距离。与主成分分析（:numref:`subsec_mdl-pca`）不同，随机投影完全不依赖数据，其目标维度 $k$ 甚至不依赖环境维度 $d$。因此当 $d$ 远大于 $\varepsilon^{-2}\log n$ 时，这一技巧收益最大。:citet:`Dasgupta.Gupta.2003` 给出了带显式常数的极简证明，而 :citet:`Vershynin.2018` 则将该引理置于更广泛的随机向量集中理论之中。

<!--en:ae60100d-->
### 大规模求解线性方程组

<!--en:2b99d2ca-->
在 :numref:`subsec_mdl-numerical-issues` 中，我们通过 LU 分解求解线性方程组，并指出大型稀疏矩阵的逆通常是稠密的。尽管存在病态的最坏情况矩阵，为何带部分主元的高斯消元在浮点运算中却如此可靠？:citet:`Trefethen.Bau.1997` 对最坏情况与实际稳定性之间的落差给出了富有启发性的解释，而 :citet:`Higham.2002` 提供了权威的舍入误差分析。

<!--en:aaacf8de-->
在大规模问题中，稀疏求解器从不构造 $\mathbf{A}^{-1}$，甚至常常完全避免构造稠密 LU 因子。稀疏直接法精心重排未知数顺序，使消元引入的新非零元尽可能少。迭代法则更进一步，仅通过矩阵–向量乘积 $\mathbf{A}\mathbf{x}$ 访问矩阵，酷似幂迭代（:numref:`subsec_mdl-power-iteration`）。当 $\mathbf{A}$ 对称正定时，:citet:`Hestenes.Stiefel.1952` 的共轭梯度法在 $k$ 步后可将误差在 $\mathbf{A}$ 诱导的范数下至少缩小为 $2\bigl((\sqrt\kappa-1)/(\sqrt\kappa+1)\bigr)^k$ 倍，其中 $\kappa$ 为 :numref:`subsec_mdl-condition-number` 中的条件数。:citet:`Golub.Van-Loan.1996` 详尽论述了共轭梯度法及其相关方法。

<!--en:e7fb8fcf-->
### 缩并顺序与张量分解

<!--en:f7838f1a-->
:numref:`subsec_mdl-einsum` 中的 `einsum` 记法规定了多个张量缩并的数学结果，却未限定成对缩并的执行顺序。这一选择会带来天壤之别：对 $n\times n$ 矩阵，计算 $(\mathbf{A}\mathbf{B})\mathbf{x}$ 约需 $n^3$ 次乘法，而 $\mathbf{A}(\mathbf{B}\mathbf{x})$ 仅需 $2n^2$ 次。当涉及多个因子时，寻找最省算力的顺序变成对加括号方案的搜索，`np.einsum(..., optimize=True)` 与 `opt_einsum` 包 :cite:`Smith.Gray.2018` 将这一过程自动化。

<!--en:efaab0e0-->
低秩近似的思想也从矩阵延伸到了高阶张量，却伴随发人深省的困难。三阶张量可写为秩 1 外积 $\mathbf{a}_i\otimes\mathbf{b}_i\otimes\mathbf{c}_i$ 之和（CP 分解）、小核心张量沿各模态乘以因子矩阵（Tucker 分解），或一串三阶核心之链（:citet:`Oseledets.2011` 的张量列）。遗憾的是，张量一般不存在像 Eckart–Young 定理那样简洁的结论：确定 CP 秩是 NP 难问题，且给定 CP 秩的最佳近似甚至可能不存在。:citet:`Kolda.Bader.2009` 的综述是 CP 与 Tucker 分解及其算法的标准指南。

<!--en:058d0ee7-->
## 特征值与谱

<!--en:e07275d5-->
### 实践中的特征值计算

<!--en:192071c2-->
五次及以上的一般多项式不存在根式求根公式，因此所有实用特征值求解器都必须迭代。更糟的是，没有任何生产级数值库会构造 :numref:`subsec_mdl-finding-eigenvalues` 中的特征多项式，因为多项式的根可能对系数的微小舍入误差极端敏感。相反，`eig` 先施加正交相似变换将矩阵约化为 Hessenberg 形式（第一条次对角线下方全为零），开销为 $O(n^3)$；随后运行带位移的 QR 算法：分解 $\mathbf{H}-\mu\mathbf{I}=\mathbf{Q}\mathbf{R}$，构造 $\mathbf{R}\mathbf{Q}+\mu\mathbf{I}$ 并重复。每一步都是相似变换，因此特征值永不改变，而次对角元素趋向于零，对角线随之显露出谱（实矩阵的共轭复数对落入 $2\times 2$ 对角块）。对对称矩阵，Hessenberg 形式即三对角形式，`eigh` 利用这一结构获得显著加速。:citet:`Trefethen.Bau.1997` 从子空间上的幂迭代出发清晰导出了 QR 算法，而 :citet:`Golub.Van-Loan.1996` 提供了生产工程细节。

<!--en:60662639-->
### 伪谱与 Kreiss 矩阵定理

<!--en:4f407776-->
在 :numref:`subsec_mdl-pseudospectra` 中，我们看到对非正规矩阵而言，特征值位于单位圆盘内并不能阻止 $\|\mathbf{A}^k\|_2$ 发生剧烈瞬态增长。Kreiss 矩阵定理将伪谱的视觉直觉化为定量界。将 Kreiss 常数定义为 $K(\mathbf{A})=\sup_{|z|>1}(|z|-1)\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2$，该定理从两侧夹逼任意 $n\times n$ 矩阵的最坏幂范数：$K(\mathbf{A})\le\sup_k\|\mathbf{A}^k\|_2\le e\,n\,K(\mathbf{A})$。你可以在 :numref:`sec_mdl-spectra-in-practice` 的一道练习中证明下界；上界则保证伪谱紧贴单位圆盘的矩阵不可能出现无界瞬态增长。:citet:`Trefethen.Embree.2005` 透彻发展了这一理论，包括它在流体力学中的经典应用——即便所有线性化特征值严格稳定，流体仍可能转捩为湍流。

<!--en:9172f9f3-->
### 混合时间与谱间隙

<!--en:5fbf65b9-->
在 :numref:`sec_mdl-eigendecompositions` 的两页面马尔可夫链中，因为第二特征值为 $1/4$，到平稳分布的距离每次点击缩小为原来的 1/4。一般马尔可夫链需要多少步才能混合？对可逆链，设 $\lambda_\star$ 为除 $1$ 外所有特征值的最大模长。到达平稳分布的全变差距离 $\varepsilon$ 以内所需的步数，其上下界均为 $1/(1-\lambda_\star)$ 的常数倍，常数取决于 $\varepsilon$ 与最小平稳概率。对惰性链——即以至少 $1/2$ 的概率停留在当前状态的链——所有特征值非负，因此 $\lambda_\star$ 就是第二特征值 $\lambda_2$。Cheeger 不等式随后从两侧将谱间隙 $1-\lambda_2$ 与链的*电导*（任意子集流出概率流与其平稳质量之比的最小值）联系起来。换言之，你可以直接从图的瓶颈读出收敛速率。:citet:`Levin.Peres.2017` 极其清晰地呈现了这一理论，并涵盖了 :numref:`subsec_mdl-pagerank` 引自 :citet:`Horn.Johnson.2012` 的收敛结果。

<!--en:5b7bc8fd-->
### 随机矩阵与可训练深度

<!--en:8132756a-->
在 :numref:`subsec_mdl-jacobian-products` 中，我们观察到各层雅可比矩阵的谱半径并不能控制长雅可比乘积的行为。那么究竟是什么决定了极深网络能否从初始化开始顺利训练？:citet:`Saxe.McClelland.Ganguli.2014` 精确求解了深层线性网络的学习动力学，表明正交初始权重能使训练时间与深度无关，而缩放高斯权重会导致学习随深度增长而变慢。将分析推广至非线性网络后，:citet:`Pennington.Schoenholz.Ganguli.2017` 利用自由概率论算出了输入–输出雅可比矩阵的完整奇异值分布。他们证明，*动力学等距性*（所有奇异值紧密聚集在 $1$ 附近的状态）可通过正交权重与 $\tanh$ 激活实现，但对 ReLU 无法实现，且处于这一状态的初始化网络在大深度下训练得快得多。

<!--en:71964f0e-->
### 训练后权重的谱

<!--en:529080ae-->
:numref:`subsec_mdl-sample-covariance-mp` 中的 Marchenko–Pastur 定律刻画了纯独立噪声矩阵的奇异值谱，这正是刚初始化的神经网络权重矩阵的样貌。:citet:`Martin.Mahoney.2021` 将训练后神经网络权重的谱与这一随机矩阵基线作比较，观察到训练同时产生了尖锐离群值与厚重的幂律尾部，并将尾部指数解释为隐式自正则化的特征。尽管这种偏离 Marchenko–Pastur 定律的现象在众多架构中一致出现，但在不在测试集上评估的情况下仅凭尾部指数对模型质量排序，仍属于经验相关性而非严格定理。

<!--en:ca1c595c-->
## 超越截断 SVD 的低秩方法

<!--en:74a64460-->
### 矩阵补全与核范数

<!--en:89c3f7a7-->
电影评分矩阵可能仅有百分之几的元素被观测到，而 Eckart–Young 定理（:numref:`subsec_mdl-eckart-young`）要求事先知道整个矩阵。矩阵补全通过如下方式架起桥梁：在匹配所有观测元素的前提下，最小化*核范数* $\|\mathbf{Z}\|_*=\sum_i\sigma_i$——正如 $\ell_1$ 范数充当向量稀疏性的凸替代，核范数充当矩阵秩的凸替代。:citet:`Candes.Recht.2009` 证明，只要底层低秩矩阵的奇异向量均匀散布在各坐标上而非集中在少数尖峰上，该凸优化问题就能以高概率从远少于 $n^2$ 个随机观测元素中精确恢复原矩阵。Soft-Impute :cite:`Mazumder.Hastie.Tibshirani.2010` 通过交替执行填充步与奇异值软阈值化来求解该问题的惩罚形式。

<!--en:b8f801e1-->
### CUR 分解与草图方法

<!--en:a57c7e9f-->
尽管截断 SVD 在近似误差上最优，但它的奇异向量混合了所有行与列，难以解释，而且对 $m\times n$ 矩阵做完整 SVD 需要 $O(mn\min(m,n))$ 次运算。CUR 分解转而用数据矩阵的真实列 $\mathbf{C}$ 与真实行 $\mathbf{R}$ 构造近似，中间由一个小核心矩阵 $\mathbf{U}$ 连接。在 :numref:`subsec_mdl-eckart-young` 中，我们看到单纯挑选范数最大列的朴素策略远逊于截断 SVD。:citet:`Mahoney.Drineas.2009` 给出了改进之道：按*杠杆分数*（各列、各行在主奇异向量上投影的平方长度）抽样行列，就能以高概率落在 Eckart–Young 误差的一个小常数倍以内。

<!--en:b110febd-->
更广泛地，:numref:`subsec_mdl-spectrum-control` 中的随机化值域探测器 :cite:`Halko.Martinsson.Tropp.2011` 属于*草图方法*的一个例子：用瘦随机矩阵乘以大矩阵，再在规模小得多的草图上求解问题。:citet:`Woodruff.2014` 综述了同一思想如何加速最小二乘与回归，从行数远少于原数据集的草图中返回最优解 $1+\varepsilon$ 倍以内的近似解。

<!--en:660c6dd9-->
### 适配器变体

<!--en:7c0a009a-->
LoRA（:numref:`subsec_mdl-low-rank-updates`）将低秩更新 $\mathbf{B}\mathbf{A}$ 初始化为 $\mathbf{B}=\mathbf{0}$ 与随机 $\mathbf{A}$，这意味着最初的梯度步只能透过与预训练权重无关的随机 $k$ 维子空间观察输入。多种变体以简洁方式改进了这一初始化或参数化。PiSSA :cite:`Meng.Wang.Zhang.2024` 将 $\mathbf{B}\mathbf{A}$ 初始化为预训练权重的秩 $k$ 截断 SVD 并冻结残差，使微调从一开始就适配原矩阵的主方向。DoRA :cite:`Liu.Wang.Yin.ea.2024` 将每一权重列分解为标量幅值与单位方向，直接训练幅值，仅对方向施加低秩更新。

<!--en:c20051e6-->
### 注意力中的低秩结构

<!--en:b677cf9a-->
对长度为 $n$ 的词元序列做自注意力会形成 $n\times n$ 的分数矩阵，注意力各章中的多种高效架构用低秩分解取代该矩阵或其键值缓存。线性注意力（:numref:`sec_windowed-linear-attention`）将注意力分数表为特征点积 $\phi(\mathbf{q})\cdot\phi(\mathbf{k})$，把分数矩阵的秩限制在特征维度以内。多头潜在注意力（:numref:`subsec_kv-cache-low-rank`）:cite:`DeepSeek-AI.2024` 通过为每个词元存储单个低维潜在向量（而非为每个头分别存键与值）压缩缓存。Linformer :cite:`Wang.Li.Khabsa.ea.2020` 出发于训练好的注意力矩阵奇异值快速衰减这一经验观察，将键与值沿序列维度投影到固定长度。

<!--en:89b36b62-->
### 其他范数下的最速下降

<!--en:48a7c0f1-->
在 :numref:`subsec_mdl-orthogonalized-updates` 中，我们计算了梯度矩阵的极因子 $\mathbf{U}\mathbf{V}^\top$。几何上，当步长用谱范数而非欧氏范数度量时，该矩阵正是最速下降方向。:citet:`Bernstein.Newhouse.2024` 将这一观察提炼为理解深度学习优化器的统一视角：关闭滑动平均后，Adam 退化为符号下降（$\ell_\infty$ 范数下的最速下降），而 Shampoo 退化为谱范数下的最速下降。从这一观点出发，为每一层选对范数才是核心设计决策，更新规则随之自动确定。基于这一思想构建的谱范数优化器将在 :numref:`sec_muon` 中展开。

<!--en:4bf0c8ae-->
## 教材、课程与讲义

<!--en:f3e47eb0-->
**教材**

<!--en:da56012a-->
- Deisenroth、Faisal 与 Ong 合著的 [Mathematics for Machine Learning](https://mml-book.github.io/)：一部免费教材，其第 2 章（线性代数）、第 3 章（解析几何）与第 4 章（矩阵分解）从机器学习视角覆盖本章内容。

<!--en:b9fd7f74-->
- Boyd 与 Vandenberghe 合著的 [Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares](https://web.stanford.edu/~boyd/vmls/)：配有幻灯片与代码的免费教材，围绕最小二乘与数据展开，与 :numref:`sec_mdl-geometry-linear-algebraic-ops` 和 :numref:`sec_mdl-svd-low-rank` 非常契合。

<!--en:8a9663f0-->
- Gilbert Strang 著 [Introduction to Linear Algebra, 6th ed.](https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html) 与 [Linear Algebra and Learning from Data](https://math.mit.edu/~gs/learningfromdata/)：围绕列视角与四个基本子空间构建的经典导论，以及面向数据分析与优化、以 SVD 为核心的姊妹篇。

<!--en:1bdf237e-->
- Sheldon Axler 著 [Linear Algebra Done Right, 4th ed.](https://linear.axler.net/)：免费的无行列式路线，系统讲授特征值、算子与谱定理（:numref:`sec_mdl-eigendecompositions`）。

<!--en:0fc9888a-->
- Trefethen 与 Bau 合著 [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html)：通俗讲授条件数、稳定性、QR 分解以及 `solve`、`eig` 与 `svd` 背后的浮点算法。

<!--en:6eeb657c-->
**课程与教程**

<!--en:ab5ecc55-->
- Gilbert Strang 主讲的 [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) 与 [MIT 18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/)：附带讲义与习题集的完整公开课。

<!--en:72749a6f-->
- 3Blue1Brown 制作的 [Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) 与 Steve Brunton 主讲的 [Singular Value Decomposition](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv)：关于线性映射、行列式、特征向量与 SVD 的可视化视频课程。

<!--en:f2a84ae3-->
- Kolter 与 Do 编写的 [Linear Algebra Review and Reference](https://cs229.stanford.edu/section/cs229-linalg.pdf)（Stanford CS229）以及 Ström、Åström 与 Akenine-Möller 编写的 [Immersive Linear Algebra](http://immersivemath.com/ila/index.html)。

<!--en:161de105-->
[讨论](https://d2l.discourse.group/t/36856)
