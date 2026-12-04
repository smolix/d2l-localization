<!--en:e1e173bc-->
# 实践中的谱

<!--en:3780cc39-->
在 :numref:`sec_mdl-eigendecompositions` 中，我们处理的矩阵小到可以手算分解，它们的特征值也兑现了每一项承诺：冲浪者的误差在每次点击时都按第二特征值预测的那样缩小为 $1/4$。走出教科书示例，这两种便利都会消失。万维网的链接矩阵有数十亿行，没有人会写出它的特征多项式，也不会计算它的完整特征分解。即使已知特征值，它们能保证的东西也比表面看起来更少。一个两个特征值均为 $0.99$ 的 Jordan 块在衰减之前范数仍会增长到 37（:numref:`subsec_mdl-jordan`），而在循环神经网络中反向传播时，梯度乘上的是五十个*不同*矩阵，而非同一个矩阵的五十次幂。

<!--en:195de91f-->
本节依次讨论这两个问题。第一，对于大到无法分解的矩阵，我们能了解它的特征值的哪些信息？令人意外的是，能了解的相当多：仅凭矩阵元素就能将所有特征值限定在复平面的几个圆盘内，而反复执行矩阵–向量乘法——在大规模下依然廉价的唯一运算——就能找出最大特征值及其特征向量。这正是 PageRank 最初的计算方式。第二，对于有限步迭代或变化矩阵的乘积，特征值遗漏了什么？这里的答案发人深省。特征值支配的是单个矩阵高次幂的长期行为；除此之外，我们需要矩阵范数，并最终需要 :numref:`sec_mdl-svd-low-rank` 中的奇异值。

<!--en:4ef0bfe2-->
下文并非每个主题在深度学习中都同等重要，明确重点大有裨益。有三个思想贯穿全书：幂迭代（:numref:`subsec_mdl-power-iteration`）用于估计网络层的最大拉伸倍数，它是谱规范化（:numref:`subsec_mdl-spectrum-control`）的核心引擎；瞬态增长与雅可比矩阵乘积（:numref:`subsec_mdl-transient-growth`、:numref:`subsec_mdl-jacobian-products`）为 :numref:`sec_bptt` 中的梯度爆炸与梯度消失提供了数学基础；而 :numref:`subsec_mdl-random-matrices` 中的随机矩阵刻画了 :numref:`sec_numerical_stability` 中初始化时的权重矩阵。Gershgorin 定理与 PageRank 是经典亮点，但在深度学习中出现得较少，赶时间的读者可以略读两者；伪谱（:numref:`subsec_mdl-pseudospectra`）是一种专门的诊断工具，初读时同样可以跳过。下文所有数值示例均使用 NumPy。

<!--en:cfbcdcaf-->
## 定位与计算特征值

<!--en:97d3f7a4-->
### Gershgorin 圆盘

<!--en:58f1ed31-->
我们能否在不计算特征值的情况下，大致判断矩阵特征值的位置？对于对角矩阵，特征值就是对角元素。直觉告诉我们，若非对角元素很小，特征值应当停留在这些对角元素附近。下面这一定理将这一直觉精确化，而它的证明只有三行。

<!--en:13b558b5-->
**定理（Gershgorin** :cite:`Gershgorin.1931`）。*设 $\mathbf{A}=(a_{ij})$ 为任意 $n\times n$ 矩阵，对每一行 $i$ 令 $r_i=\sum_{j\neq i}|a_{ij}|$ 为该行所有非对角元素绝对值之和。设 $\mathcal{D}_i$ 为复平面上以 $a_{ii}$ 为圆心、$r_i$ 为半径的闭圆盘。则 $\mathbf{A}$ 的每个特征值都位于并集 $\bigcup_i\mathcal{D}_i$ 中。*

<!--en:f0b641ba-->
**证明**。设 $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ 且 $\mathbf{v}\neq\mathbf 0$，选取 $\mathbf{v}$ 中绝对值最大的分量下标 $i$，使得对所有 $j$ 有 $|v_i|\ge|v_j|$ 且 $v_i\neq0$。写出 $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ 的第 $i$ 行，得

<!--en:49a45144-->
两边同除以 $v_i$ 并取绝对值，利用对所有 $j$ 均有 $|v_j/v_i|\le 1$，得

<!--en:b20da78d-->
这就表明 $\lambda\in\mathcal{D}_i$。$\blacksquare$

<!--en:79e0d74d-->
注意这一证明真正告诉我们的内容：每个特征值都落入其对应特征向量最大分量所在行对应的圆盘内。由于我们事先不知道那一行是哪一行，定理只能保证每个特征值位于全部 $n$ 个圆盘的并集中。为直观起见，考虑如下非对称矩阵

<!--en:871f4793-->
它的三个圆盘的圆心分别为 $4$、$4$ 和 $1$，半径分别为 $1$、$1.5$ 和 $0.5$。以 $4$ 为圆心的两个圆盘彼此重叠（实际上一个完全包含在另一个内部），而以 $1$ 为圆心的圆盘与它们完全分离，因为 $|4-1|=3>1.5+0.5$。实际特征值为 $3.99\pm0.96i$ 与 $1.03$：共轭复数对落在以 $4$ 为圆心的两个圆盘内，实特征值则落在以 $1$ 为圆心的孤立圆盘内。:numref:`fig_mdl-la-gershgorin` 展示了这些圆盘与特征值。

<!--en:70ab8624-->
![正文中 $3\times3$ 矩阵的 Gershgorin 圆盘（圆心为对角元素，半径为各行非对角元素绝对值之和）及其特征值（叉号）。以 4 为圆心的两个重叠圆盘共同包含两个特征值（共轭复数对）；以 1 为圆心的独立圆盘包含第三个特征值。](../img/mdl-la-gershgorin.svg)

<!--en:f5d358d4-->
这种划分——两个特征值落在重叠对中、一个落在孤立圆盘中——并非偶然。*如果 $m$ 个圆盘的并集连通且与其余所有圆盘不相交，那么该并集恰好包含 $m$ 个特征值*（计入重数）。原因在于连续性：当我们将非对角元素从零连续缩放到实际值时，特征值从对角元素出发并连续移动，因此绝不会跨越分离圆盘组之间的空白间隙 :cite:`Horn.Johnson.2012`。下面我们用数值计算验证圆心、半径与特征值。

<!--en:6df61825-->
这里共轭复数对到圆心 $4$ 的距离为 $0.96$，紧贴半径为 $1$ 的内圆盘边界，说明 Gershgorin 界可以非常紧凑。

<!--en:89731b45-->
由此无需任何计算就能得到一个直接推论。若 $\mathbf{A}$ *严格对角占优*且对角元素为正，即对每个 $i$ 都有 $a_{ii}>r_i$，则所有圆盘都严格位于右开半平面。零不可能是特征值，因此 $\mathbf{A}$ 自动可逆。若 $\mathbf{A}$ 同时对称，则其特征值为实数且严格为正，从而它正定。

<!--en:b5c7190c-->
### 幂迭代

<!--en:12cb0c67-->
Gershgorin 圆盘只能粗略定位特征值。如果我们想求一个十亿行矩阵的精确特征值呢？对这样的矩阵做分解根本不现实，但如果它是稀疏的，我们依然可以廉价地将其与向量相乘。如果从一个向量 $\mathbf{v}_0$ 出发，只是反复左乘 $\mathbf{A}$，会发生什么？

<!--en:0fec5fef-->
:numref:`subsec_mdl-diagonalization` 中的幂展开 $\mathbf{A}^k\mathbf{x} = \sum_i c_i\lambda_i^k\mathbf{v}_i$ 给出了答案。设 $\mathbf{A}$ 可对角化，特征向量为 $\mathbf{v}_i$，按特征值模长降序排列，并设最大特征值*严格占优*，即 $|\lambda_1|>|\lambda_2|\ge\cdots\ge|\lambda_n|$。（当 $\mathbf{A}$ 为实矩阵时，严格占优也迫使 $\lambda_1$ 为实数，因为复特征值会与其共轭复数共享同一模长。）将 $\mathbf{v}_0=\sum_i c_i\mathbf{v}_i$ 展开并提取公因子 $\lambda_1^k$，得

<!--en:5a0cda42-->
对所有 $i\ge 2$，比值 $|\lambda_i/\lambda_1|$ 均严格小于 $1$，因此随 $k$ 增大，所有后续项都趋于零。只要 $c_1\neq 0$，括号内便收敛到 $c_1\mathbf{v}_1$。于是 $\mathbf{A}^k\mathbf{v}_0$ 的方向逼近主特征向量 $\mathbf{v}_1$，误差按 $|\lambda_2/\lambda_1|^k$ 衰减，而其长度在每一步缩放的倍数趋近于 $|\lambda_1|$。为防止元素上溢或下溢，我们在每次乘法后都将向量重新归一化为单位长度；这一简单循环就是*幂迭代* :cite:`Golub.Van-Loan.1996`。当 $\mathbf{A}$ 对称时，特征值本身的估计还能更快：当前迭代向量的 Rayleigh 商以平方速率 $|\lambda_2/\lambda_1|^{2k}$ 收敛到 $\lambda_1$。由于对称矩阵的特征向量彼此正交，大小为 $\delta$ 的方向偏差仅使 Rayleigh 商偏移 $O(\delta^2)$（练习 :exref:`ex_mdl-eigendecomposition-power-iteration-rates`）。

<!--en:358f4c83-->
我们在一个具体的 $2\times 2$ 例子里就能看到这两种速率。在 :numref:`sec_linear-algebra` 中，我们计算了 $\mathbf{S}=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 从 $\mathbf{e}_1$ 出发的迭代序列：$(2,1)$、$(5,4)$、$(14,13)$，一般地为 $\bigl((3^k+1)/2,\,(3^k-1)/2\bigr)$。用单位特征向量 $\mathbf{v}_1=(1,1)/\sqrt2$ 与 $\mathbf{v}_2=(1,-1)/\sqrt2$ 表示，有 $\mathbf{e}_1=(\mathbf{v}_1+\mathbf{v}_2)/\sqrt2$，因此

<!--en:89e04bde-->
由于 $|\lambda_2/\lambda_1|=1/3$，方向误差每步缩小为原来的 $3$ 分之一：对 $k=1,2,3$，与 $\mathbf{v}_1$ 夹角的正弦值分别为 $0.316$、$0.110$ 和 $0.037$。与此同时，Rayleigh 商误差每步缩小为原来的 $9$ 分之一：$0.2$、$0.024$ 和 $0.0027$。:numref:`fig_mdl-la-power-iter` 在对数坐标下绘制了两条曲线。

<!--en:d5557aff-->
![对 $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 从 $\mathbf e_1$ 出发执行幂迭代。方向误差每步缩小为原来的 1/3，而特征值估计每步改进 9 倍，这一平方速率源于特征向量的正交性。虚线表示 $3^{-k}$ 与 $2\cdot9^{-k}$。](../img/mdl-la-power-iter.svg)

<!--en:60bc8016-->
幂迭代何时可能失效？:eqref:`eq_mdl-power-iter` 中的两条假设至关重要。第一，初始向量沿 $\mathbf{v}_1$ 方向必须有非零分量（$c_1\neq 0$）；随机选取 $\mathbf{v}_0$ 能以概率 1 保证这一点。第二，最大特征值必须严格占优。若最大模长由一对共轭复特征值共享，迭代向量的主分量便会永无止境地旋转，而不会稳定在某一条直线上。相邻范数之比也随之永久振荡，正如 :numref:`subsec_mdl-complex-rotation` 中的贯穿示例矩阵一样。即便如此，几何平均 $\|\mathbf A^k\mathbf v_0\|^{1/k}$ 仍然会收敛到最大模长。

<!--en:57f7afb6-->
元素严格为正的矩阵完全避免了这一麻烦：正如 :numref:`subsec_mdl-pagerank` 所示，Perron–Frobenius 定理保证了它存在实数、单重且严格占优的特征值。让我们做个实验：对一个元素独立均匀取自 $[0,1]$ 的随机 $5\times 5$ 矩阵，从随机向量出发运行 200 步幂迭代，并将最终的范数比与真实最大特征值模长作比较。

<!--en:aa1feedf-->
每次抽样中，范数比都在所有打印位上与最大特征值模长吻合。为考察这种快速收敛有多常见，我们计算 10,000 个此类正矩阵的间隙比 $|\lambda_2/\lambda_1|$。作为对比，我们也抽取 10,000 个标准高斯元素矩阵（没有正性保证），统计其主特征值构成共轭复数对的频率。

<!--en:28a95d0e-->
对于均匀正元素矩阵，十次抽样中有九次间隙比落在 $0.14$ 到 $0.37$ 之间，因此 200 次迭代就能把方向误差压到远低于浮点精度。相比之下，对于高斯元素矩阵，约十分之四的抽样具有复共轭主特征值对，在这些矩阵上范数比永远不会收敛。

<!--en:cd04626c-->
### PageRank

<!--en:bdcc93ad-->
对于非负元素矩阵，主特征向量往往正是我们关心的对象，而幂迭代正是计算它的方法。为了说明该特征向量何时唯一且性质良好，我们称非负矩阵是*不可约*的，如果在每当 $a_{ij}>0$ 时添加有向边 $j\to i$ 所得到的有向图中，任意节点都能到达其他任意节点。*Perron–Frobenius 定理* :cite:`Horn.Johnson.2012` 保证：任何不可约非负矩阵都存在一个实数正特征值，它等于全部特征值的最大模长，且为单重特征值，其对应的特征向量可以选为所有分量严格为正。如果矩阵的每个元素都严格为正，则该特征值还严格占优，即其余每个特征值的模长都严格更小。

<!--en:e70e0e8c-->
Google 最初的 PageRank 算法 :cite:`Brin.Page.1998` 正是将网页排序转化为这样一个特征向量问题。考虑一个包含三个页面的微型网络，链接为 $1\to2$、$2\to1$ 和 $2\to3$。随机冲浪者按均匀分布随机点击一条出链。页面 $3$ 没有出链，我们通过让冲浪者从页面 $3$ 等概率跳转到任意页面来修补这一死胡同。修补后的转移矩阵 $\mathbf{P}$ 是列随机矩阵，第 $j$ 列保存从页面 $j$ 出发的点击概率：

<!--en:97973814-->
从长远来看，冲浪者在各页面停留的时间比例就是满足 $\mathbf{P}\boldsymbol{\pi}=\boldsymbol{\pi}$ 的平稳分布 $\boldsymbol{\pi}$。我们可以手算求解：第 $1$ 行与第 $3$ 行均给出 $\pi_1=\tfrac12\pi_2+\tfrac13\pi_3=\pi_3$，将 $\pi_1=\pi_3$ 代回第 $1$ 行得 $\pi_2=\tfrac43\pi_3$。将各分量归一化使其之和为 $1$，得 $\boldsymbol{\pi}=(0.3,0.4,0.3)$。页面 $2$ 排名第一，因为页面 $1$ 把全部点击都导给了它，而页面 $2$ 将自己的点击平分给了页面 $1$ 与页面 $3$。$\mathbf{P}$ 的特征值为 $1$、$-\tfrac23$ 和 $0$，因此从任意初始分布出发的幂迭代每步都以速率 $2/3$ 收敛。

<!--en:4dedcb62-->
事实上，*每个*列随机矩阵都以 $1$ 作为最大模长特征值。首先，由于每列元素之和为 $1$，有 $\mathbf{1}^\top\mathbf{P}=\mathbf{1}^\top$，这意味着 $1$ 是 $\mathbf{P}^\top$ 的特征值，因而也是 $\mathbf{P}$ 的特征值（因为 $\det\mathbf{X}^\top=\det\mathbf{X}$，矩阵与其转置共享相同的特征多项式）。其次，对 $\mathbf{P}^\top$（其行即 $\mathbf{P}$ 的列）应用 Gershgorin 定理，可将每个特征值限定在圆心为 $p_{ii}\ge 0$、半径为 $1-p_{ii}$ 的圆盘内；每个这样的圆盘都完全落在单位圆盘内部。

<!--en:5a014a71-->
然而真实万维网比我们的三页面示例复杂得多：它包含链接环以及冲浪者无法逃离的孤立页面群。修补后的矩阵 $\mathbf{P}$ 因而可能不再不可约，或者存在多个模长为 $1$ 的特征值。例如，由四个页面构成的简单环路具有特征值 $\pm 1$ 与 $\pm i$，因此不加阻尼的幂迭代在它上面永远不会稳定（练习 :exref:`ex_mdl-eigendecomposition-pagerank-damping`）。PageRank 通过对*阻尼*矩阵做迭代一次性解决了这两个问题：

<!--en:59a39ac2-->
它描述的冲浪者以 $0.85$ 的概率随机跟随一条链接，以 $0.15$ 的概率等概率瞬移到任意页面。由于 $\mathbf{G}$ 的每个元素都严格为正，Perron–Frobenius 定理自然适用。更妙的是，:citet:`Haveliwala.Kamvar.2003` 证明了 $|\lambda_2(\mathbf{G})|\le\alpha$，因此无论链接图多么错综复杂，幂迭代的误差每步都至少缩小为原来的 $0.85$ 倍。仅凭这一上界就让万维网规模的 PageRank 成为现实：无论图中有多少十亿个页面，五十轮扫描就能将误差压低超过 $3000$ 倍（$0.85^{50}\approx 3\times 10^{-4}$）。

<!--en:3df2dfa3-->
在万维网规模下，$\mathbf{P}$ 按每条链接一个非零元稀疏存储，稠密矩阵 $\mathbf{G}$ 从不显式构造。对任意概率向量 $\mathbf{p}$（满足 $\mathbf{1}^\top\mathbf{p}=1$），只需一次稀疏矩阵–向量乘法再加一个常数偏移，即可计算 $\mathbf{G}\mathbf{p}=\alpha\mathbf{P}\mathbf{p}+(1-\alpha)\tfrac1n\mathbf{1}$。对无出链页面的死胡同修补是一个秩 1 项，也以同样方式处理。

<!--en:e6957210-->
## 迭代与稳定性

<!--en:833db468-->
### 谱半径

<!--en:bb43f978-->
幂迭代突出了一个数：最大特征值模长。这个数称为*谱半径*，记作 $\rho(\mathbf{A})=\max_i|\lambda_i|$，它支配着单个固定矩阵高次幂的长期增长速率。Gelfand 公式将这一点精确化：对任意方阵 $\mathbf{A}$ 和任意矩阵范数，

<!--en:039e84e6-->
这一结论较容易的一半——对所有 $k\ge 1$ 有 $\rho(\mathbf{A})\le\|\mathbf{A}^k\|^{1/k}$——留作练习 :exref:`ex_mdl-eigendecomposition-spectral-radius-norms`。

<!--en:b72bdc5c-->
Gelfand 公式*没有*告诉我们的是任意给定有限步 $k$ 会发生什么，而我们已经见过两个凸显这一缺口的矩阵。错切矩阵 $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 满足 $\rho(\mathbf{T})=1$，但其幂 $\mathbf{T}^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ 无界增长，可见 $\rho\le 1$ 甚至不能保证迭代有界。Jordan 块 $\mathbf{J}_2(0.99)$ 满足 $\rho<1$，最终必然衰减到零，但它的幂在转而下降前范数先攀升到 $37$，可见 $\rho<1$ 并不能排除剧烈的瞬态增长。那么，特征值究竟在何时才能控制*每一步*，而不只是遥远的极限？

<!--en:30ac121b-->
### 正规矩阵

<!--en:709d24c4-->
我们的两个反例——错切矩阵与 Jordan 块——都是亏损矩阵：它们没有足够多的特征向量来构成一组基。让我们直接转向另一个极端，考察允许*标准正交*特征向量基的矩阵。这类矩阵沿彼此垂直的方向独立作用，因此它们的特征值理应在每一步都完整刻画矩阵的行为。

<!--en:f288ab87-->
若实矩阵与其转置可交换，即 $\mathbf{A}^\top\mathbf{A}=\mathbf{A}\mathbf{A}^\top$，则称其为*正规矩阵*（对复矩阵，用共轭转置 $\mathbf{A}^*$ 代替转置，要求 $\mathbf{A}^*\mathbf{A}=\mathbf{A}\mathbf{A}^*$）。对称矩阵、正交矩阵以及 :numref:`subsec_mdl-complex-rotation` 中的旋转–缩放块 $r\mathbf{R}_\theta$ 都是正规矩阵。相比之下，我们的贯穿示例 $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 不是正规矩阵：$\mathbf{A}\mathbf{A}^\top=\left(\begin{smallmatrix}5&5\\5&10\end{smallmatrix}\right)$，而 $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$。正是这种不可交换性导致它的迭代点沿椭圆而非圆周螺旋运动。

<!--en:8c40641f-->
*复谱定理* :cite:`Horn.Johnson.2012` 完整刻画了这一类矩阵：一个矩阵是正规矩阵，当且仅当它在 $\mathbb{C}$ 上拥有标准正交特征基，即 $\mathbf{A}=\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$，其中 $\mathbf{U}$ 为酉矩阵（$\mathbf{U}^*\mathbf{U}=\mathbf{I}$）。其证明沿用 :numref:`subsec_mdl-spectral-theorem` 中实谱定理的同一归纳论证。

<!--en:fc5aaf26-->
为了衡量单步中的最坏放大倍数，我们将 $\mathbf{X}$ 的*谱范数*记为 $\|\mathbf{X}\|_2=\max_{\|\mathbf{x}\|=1}\|\mathbf{X}\mathbf{x}\|$，即 $\mathbf{X}$ 能将向量拉伸的最大倍数。由于酉基变换保持欧氏长度，正规矩阵的任意次幂都满足

<!--en:da05fbcc-->
对于正规矩阵，特征值在每一个步骤 $k$ 上都控制着最坏放大倍数，而不仅仅是渐近行为。

<!--en:f7227730-->
当 $\mathbf{A}$ 可对角化（$\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$）但非正规时，会发生什么？此时特征向量矩阵 $\mathbf{V}$ 不再正交，谱范数的次乘性只能给出上界

<!--en:01376cd7-->
前置因子 $\kappa_2(\mathbf{V})$ 是特征向量矩阵的条件数（:numref:`subsec_mdl-condition-number`）。特征向量正交时它等于 $1$；当两个特征向量指向近乎相同的方向时，它可以任意大。它所允许的瞬态增长有着清晰的几何成因：抵消。当特征向量近乎平行时，一个普通的单位向量只能表示成若干巨大且几乎相互抵消的特征分量之和。随着反复应用 $\mathbf{A}$，这些分量以不同速率衰减，脆弱的抵消逐渐瓦解，迭代向量便在共同的指数衰减最终接管之前大幅膨胀。

<!--en:dd19c715-->
### 瞬态增长

<!--en:ae2ff35d-->
展现这种瞬态增长的最简单矩阵是上三角 $2\times 2$ 矩阵

<!--en:ece013d5-->
它的特征值即对角元素 $0.9$ 与 $0.8$，两者都稳稳落在单位圆内，且因互异，$\mathbf{M}$ 可对角化。我们来手算其特征向量，并将单位向量 $\mathbf{e}_2=(0,1)$ 按它们展开。对 $\lambda=0.9$，$\mathbf{M}-0.9\mathbf{I}$ 的第二行给出 $-0.1v_2=0$，得 $\mathbf{v}_1=(1,0)$。对 $\lambda=0.8$，$\mathbf{M}-0.8\mathbf{I}$ 的第一行给出 $0.1v_1+4v_2=0$，得 $\mathbf{v}_2=(-40,1)$。注意这两个方向何其接近：它们之间的夹角仅为 $\arctan(1/40)\approx 1.4^\circ$。将 $\mathbf{e}_2$ 在这组近乎平行的基下展开得 $\mathbf{e}_2=40\mathbf{v}_1+\mathbf{v}_2$，应用特征向量幂展开（:numref:`subsec_mdl-diagonalization`）得到

<!--en:8a4b4d40-->
在 $k=0$ 时，长度为 $1$ 的向量由两个长度约 $40$ 的特征分量相减构成。两个分量每步都在衰减，但因为 $0.8^k$ 比 $0.9^k$ 下降得更快，它们的抵消瓦解了，合向量反而先增长。第一坐标 $40(0.9^k-0.8^k)$ 在其对 $k$ 的导数为零处达到峰值，即 $(9/8)^k=\ln 0.8/\ln 0.9$，对应 $k\approx 6.4$、高度约 $10.8$。:numref:`fig_mdl-la-transient-cancel` 展示了 $k=0$ 与 $k=6$ 时的两个分量。作为对比，采用单位特征向量的通用上界 :eqref:`eq_mdl-nonnormal-power-bound` 给出 $\kappa_2(\mathbf{V})=80$，预测 $\|\mathbf{M}^6\|_2\le 80\cdot 0.9^6\approx 42.5$。这一上界成立，但相比真实峰值 $10.8$ 保守了四倍。

<!--en:6a84b1a9-->
![$\mathbf M^k\mathbf e_2$ 在衰减前的增长。左：在 $k=0$ 时，单位向量 $\mathbf e_2$ 是两个长度约 40 且几乎相互抵消的特征分量之差。右：六步之后，两个分量分别衰减了 $0.9^6$ 与 $0.8^6$，打破抵消并产生一个长度超过原来十倍的向量。纵轴拉伸了约 30 倍；按真实比例绘制时，$\mathbf v_1$ 与 $\mathbf v_2$ 的夹角仅有 $1.4^\circ$。](../img/mdl-la-transient-cancel.svg)

<!--en:1e27a491-->
让我们用数值计算检验这一结果，并将 $\mathbf{M}$ 与拥有完全相同特征值但是正规矩阵的对角阵 $\boldsymbol{\Lambda}=\operatorname{diag}(0.9,0.8)$ 作比较。

<!--en:aadf0122-->
在单位特征向量下展开，$\mathbf{e}_2$ 的两个系数大小均约 $40$，与 $40\mathbf{v}_1$ 和 $\mathbf{v}_2$ 的长度相符。谱范数 $\|\mathbf{M}^k\|_2$ 在 $k=6$ 处攀升至 $10.8$，而 $\|\boldsymbol{\Lambda}^k\|_2$ 从未超过初值 $1$。尽管两矩阵共享相同的特征值，正规矩阵从第一步起便单调收缩，而非正规矩阵却在衰减前增长了十倍以上。:numref:`fig_mdl-la-transient-growth` 左图在对数坐标下绘制了两条轨迹；越过峰值后，两条曲线最终以相同斜率 $\log 0.9$ 下降，正如 Gelfand 公式所保证的那样。

<!--en:9b516838-->
![左：特征值同为 0.9 与 0.8 时的 $\|\mathbf M^k\|_2$ 与 $\|\boldsymbol\Lambda^k\|_2$；$\mathbf M$ 在 $k=6$ 时攀升至 10.8，随后两条曲线均以斜率 $\log 0.9$ 衰减。右：$\varepsilon=0.05,0.1,0.2,0.4$ 时的 $\varepsilon$-伪谱；在正规矩阵 $\boldsymbol\Lambda$ 周围它们只是半径为 $\varepsilon$ 的圆盘，而在 $\mathbf M$ 周围则远远鼓出单位圆之外。](../img/mdl-la-transient-growth.svg)

<!--en:25473ad4-->
### 伪谱

<!--en:57f5db21-->
本小节介绍的是一种诊断非正规性的工具而非新现象，初读时可以跳过。除瞬态增长外，非正规性的第二个症状是特征值对微小扰动的极端敏感。为将这种敏感性可视化，*$\varepsilon$-伪谱*收集了所有对某个谱范数不超过 $\varepsilon$ 的扰动 $\mathbf{E}$ 成为 $\mathbf{A}+\mathbf{E}$ 特征值的复数。便利的是，同一集合可以直接由*预解式* $(z\mathbf{I}-\mathbf{A})^{-1}$ 计算：

<!--en:dd534921-->
其中在 $\mathbf{A}$ 自身的特征值处，预解式范数取为无穷大。证明这两种刻画等价留作练习 :exref:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`。对于正规矩阵，在 $z$ 处的预解式范数就是 $z$ 到最近特征值距离的倒数，因此 $\Lambda_\varepsilon(\mathbf{A})$ 只是围绕各特征值、半径为 $\varepsilon$ 的圆盘之并。对于像 $\mathbf{M}$ 这样的非正规矩阵，预解式范数可以大得多，我们可以在单位圆上的 $z=1$ 处验证这一点。

<!--en:d13b722a-->
对 $\boldsymbol{\Lambda}$，预解式范数为 $10$，即 $1$ 到特征值 $0.9$ 的距离 $0.1$ 的倒数。而对 $\mathbf{M}$，它跃升至 $200.3$：只需大小约 $1/200.3\approx 0.005$ 的微小扰动，就能把 $\mathbf{M}$ 的一个特征值推上单位圆，而 $\boldsymbol{\Lambda}$ 需要二十倍大的扰动（大小 $0.1$，见 :numref:`fig_mdl-la-transient-growth` 右图）。由于浮点舍入相当于对矩阵元素施加微小扰动，强非正规矩阵的数值计算特征值可能出人意料地不准确。:numref:`sec_mdl-linear-algebra-further-reading` 将借助 Kreiss 矩阵定理进一步探讨这一脉络。

<!--en:430b18b7-->
### 雅可比矩阵的乘积

<!--en:0f25ecc4-->
到目前为止，我们一直是把向量反复乘以*同一个*矩阵。循环神经网络（:numref:`sec_bptt`）连这一前提也打破了。循环层按 $\mathbf{h}_t=\phi(\mathbf{W}\mathbf{h}_{t-1}+\cdots)$ 更新隐状态，虽然每一步使用同一权重矩阵 $\mathbf{W}$，但通过时间反向传播会将梯度乘以一系列逐时间步的雅可比矩阵 $\mathbf{D}_t=\partial\mathbf{h}_t/\partial\mathbf{h}_{t-1}$：

<!--en:374b355b-->
由于非线性函数 $\phi$ 在每个时间步作用于不同的隐状态，雅可比矩阵 $\mathbf{D}_1,\ldots,\mathbf{D}_T$ 互不相同，单矩阵高次幂的理论不再适用。

<!--en:959ff8d5-->
事实上，单个因子的谱半径对它们的乘积毫无提示作用。考虑如下两个 $2\times 2$ 矩阵

<!--en:c04b4aa4-->
$\mathbf{D}_1$ 与 $\mathbf{D}_2$ 都是幂零矩阵，满足 $\rho=0$，因此任一矩阵的二次幂即归零。然而它们的乘积却有 $\rho=4$：$\mathbf{D}_1$ 把第二坐标复制到第一坐标并翻倍，而 $\mathbf{D}_2$ 又将其复制回去并再次翻倍。

<!--en:a8f2515a-->
因此，研究迭代线性映射时，分清三个不同的量非常有益。*谱半径*给出单个固定矩阵高次幂的渐近增长率。*谱范数*为任意变化矩阵的有限乘积提供上界，因为次乘性给出 $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2\le\prod_t\|\mathbf{D}_t\|_2$（在我们的例子中为 $4\le 2\cdot 2$）。最后，*最大 Lyapunov 指数*

<!--en:f2ae87c8-->
衡量变化矩阵长乘积中每步的平均对数增长率。当各因子为独立同分布随机矩阵时，在温和条件下该极限以概率 1 存在 :cite:`Furstenberg.Kesten.1960`。

<!--en:fbe5d67d-->
当梯度反向穿过 $\mu>0$ 的雅可比矩阵序列时，它会指数增长并发生爆炸；当 $\mu<0$ 时，它会指数收缩并发生消失 :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`。请注意，深度学习中的标准对策瞄准的是范数与雅可比矩阵，而非特征值。正交初始化 :cite:`Saxe.McClelland.Ganguli.2014` 选用正交权重矩阵，使线性循环在每一步都保持每个向量的欧氏长度，这是比 $\rho=1$ 强得多的保证。梯度裁剪在反向传播后直接截断梯度范数。LSTM 与 GRU 等门控架构则直接改变雅可比矩阵本身，为特定方向开辟出缩放因子接近 $1$ 的通道（:numref:`subsec_bptt-gradient-pathologies`）。

<!--en:3f1f985e-->
### 初始化时的随机矩阵

<!--en:8c5e8c7e-->
对于刚初始化好的神经网络，其随机权重矩阵的谱半径与谱范数有多大？考虑元素为独立标准高斯随机变量的 $n\times n$ 矩阵 $\mathbf{A}$，称为实 *Ginibre 系综* :cite:`Ginibre.1965`。当 $n\to\infty$ 时，按 $1/\sqrt{n}$ 缩放后的特征值均匀分布在复平面的单位圆盘上。这就是*圆律*，:citet:`Tao.Vu.2010` 对一般独立同分布、均值 $0$ 方差 $1$ 的元素证明了这一结论。圆律告诉我们几乎所有特征值的落点，但单靠它不能排除少数游离的离群点。另一条定理确立了不会有离群点逃出单位圆，从而 $\rho(\mathbf{A})/\sqrt{n}\to 1$ 以概率 1 成立 :cite:`Geman.1986`。

<!--en:7a366850-->
谱范数的表现则截然不同：$\|\mathbf{A}\|_2/\sqrt{n}\to 2$ :cite:`Yin.Bai.Krishnaiah.1988`。这是 Marchenko–Pastur 定律（:numref:`subsec_mdl-sample-covariance-mp`）在纵横比 $c=1$ 时的特例：$\tfrac1n\mathbf{A}^\top\mathbf{A}$ 的最大特征值收敛到上边界 $(1+\sqrt{c})^2=4$，而 $\|\mathbf{A}\|_2^2$ 恰好是该特征值的 $n$ 倍。即便在 $n=1000$ 时，单次随机抽样就已经紧贴这两个渐近极限。

<!--en:aac88fc8-->
在 $n$ 较大时，谱半径落在 $\sqrt{n}$ 的百分之几以内，而最大拉伸倍数紧贴 $2\sqrt{n}$：随机高斯矩阵对某些向量的拉伸是其特征值所暗示的两倍。标准初始化方案将随机权重除以 $\sqrt{\textrm{fan-in}}$ 出于截然不同的原因。当元素方差为 $1/n$ 时，对任意固定向量 $\mathbf{x}$ 都有 $\mathbb{E}\|\mathbf{A}\mathbf{x}\|^2=\|\mathbf{x}\|^2$，即平方长度在平均意义下得以保持。谱半径接近 $1$ 只是一个副作用，正如 :numref:`subsec_mdl-jacobian-products` 所示，它并不能控制不同矩阵的乘积。出人意料的是，采用这一精确缩放的独立矩阵长乘积反而会*压缩*典型向量，给出 $\mu<0$，尽管每个单独因子都在平均意义下保持平方长度。原因在于对数函数的凹性：对单位向量 $\mathbf{x}$，$\log\|\mathbf{A}\mathbf{x}\|^2$ 的期望严格低于 $\|\mathbf{A}\mathbf{x}\|^2$ 期望的对数（即 $\log 1 = 0$），而沿深层乘积累加的正是对数（练习 :exref:`ex_mdl-eigendecomposition-lyapunov-random-products`）。

<!--en:167805fb-->
非正规矩阵 $\mathbf{M}$ 与随机高斯矩阵共同指向同一个结论：特征值几乎无法告诉我们矩阵在有限步内会将向量拉伸多少，而且对长方形矩阵，特征值甚至不存在。为了直接度量任意形状、任意矩阵的拉伸程度，我们接下来转向 :numref:`sec_mdl-svd-low-rank` 的奇异值。

<!--en:30ac03ff-->
## 小结

<!--en:3e86da7d-->
即便不分解矩阵，Gershgorin 圆盘也能直接从矩阵元素定位特征值，而幂迭代以几何速率 $|\lambda_2/\lambda_1|$ 提取主特征对，这正是 PageRank 背后的机制。谱半径 $\rho(\mathbf{A})$ 仅支配单个固定矩阵高次幂的长期速率，除此之外别无保证：非正规矩阵在衰减前可能剧烈增长，而单个因子的特征值也揭示不了变化矩阵乘积的行为。对变化映射的乘积，谱范数界定有限步行为，最大 Lyapunov 指数给出长期平均速率。初始化时的随机 $n\times n$ 高斯矩阵让特征值与拉伸之间的差距变得具体可感：其谱半径接近 $\sqrt{n}$，而谱范数接近 $2\sqrt{n}$。

<!--en:2294243a-->
## 练习

<!--en:360736b9-->
1. **谱半径与范数**。谱半径从下方界定矩阵的每一次幂，而对正规矩阵，它也从上方界定它们。
    1. 证明对任意方阵 $\mathbf{A}$ 和任意 $k\ge1$，均有 $\rho(\mathbf{A})\le\|\mathbf{A}^k\|_2^{1/k}$。
    1. 链式等式（:eqref:`eq_mdl-normal-power-norm`）未经证明便使用了两个事实。证明：对任意酉矩阵 $\mathbf{U}$ 和任意方阵 $\mathbf{X}$，有 $\|\mathbf{U}\mathbf{X}\mathbf{U}^*\|_2=\|\mathbf{X}\|_2$；以及对角矩阵的谱范数等于其对角元素的最大模长。
    1. 证明 :eqref:`eq_mdl-normal-power-norm` 的逆命题不成立：构造一个非正规的 $3\times3$ 矩阵，使其对所有 $k\ge1$ 满足 $\|\mathbf{A}^k\|_2=\rho(\mathbf{A})^k$。
    1. 对任意给定的 $t>0$，构造一个可对角化的 $2\times2$ 矩阵，使其谱半径为 $1/2$ 且 $\|\mathbf{A}\|_2>t$。
   :exlabel:`ex_mdl-eigendecomposition-spectral-radius-norms`

<!--en:97b33b61-->
1. [code] **幂迭代速率**。设 $\mathbf{S}$ 为 :numref:`fig_mdl-la-power-iter` 中的矩阵。
    1. 由 :eqref:`eq_mdl-power-iter`，迭代向量与 $\mathbf{v}_1$ 的偏差按速率 $|\lambda_2/\lambda_1|=1/3$ 衰减。需要多少次迭代才能将其缩小为原来的 $100$ 分之一？
    1. 设 $\mathbf{A}$ 为对称矩阵，$\mathbf{v}_1$ 是对应 $\lambda_1$ 的单位特征向量，且 $\mathbf{x}=\mathbf{v}_1+\delta\mathbf{u}$，其中 $\mathbf{u}$ 是与 $\mathbf{v}_1$ 正交的单位向量。证明 :numref:`subsec_mdl-rayleigh` 中的 Rayleigh 商满足 $R(\mathbf{x})-\lambda_1=O(\delta^2)$，不含 $\delta$ 的一次项。由此可知幂迭代向量的 Rayleigh 商以何种速率逼近 $\lambda_1$？证明中何处用到了 $\mathbf A$ 的对称性？
    1. 对与 $\mathbf S$ 拥有相同特征向量、特征值为 1.1 和 0.9 的矩阵 $\left(\begin{smallmatrix}1&0.1\\0.1&1\end{smallmatrix}\right)$，从随机起点出发重复 :numref:`fig_mdl-la-power-iter` 的实验。在对数坐标下绘制 30 步内与 $\mathbf v_1$ 夹角的正弦值以及 Rayleigh 商误差。预测两条曲线的斜率以及两种误差各自缩小为原来的 1/100 所需的步数，并解释为何该矩阵比 $\mathbf S$ 收敛慢得多。
   :exlabel:`ex_mdl-eigendecomposition-power-iteration-rates`

<!--en:0a32180b-->
1. [code] **伪谱与瞬态增长**。● 设 $\mathbf{M}$ 为非正规矩阵 :eqref:`eq_mdl-nonnormal-example`，$\boldsymbol\Lambda=\operatorname{diag}(0.9,0.8)$ 为具有相同特征值的正规矩阵，如 :numref:`subsec_mdl-transient-growth` 所示。
    1. 证明 :eqref:`eq_mdl-pseudospectrum` 中两个集合相等。先证明 $\|(z\mathbf I-\mathbf A)^{-1}\|_2=1/\sigma_{\min}(z\mathbf I-\mathbf A)$，其中 $\sigma_{\min}(\mathbf X)=\min_{\|\mathbf x\|=1}\|\mathbf X\mathbf x\|$。为证一个方向的包含关系，取满足 $(z\mathbf{I}-\mathbf{A})\mathbf{v}=\sigma\mathbf{u}$ 的单位向量 $\mathbf u$、$\mathbf v$（其中 $\sigma=\sigma_{\min}(z\mathbf I-\mathbf A)$），并证明 $z$ 是 $\mathbf{A}+\sigma\mathbf{u}\mathbf{v}^*$ 的特征值。为证另一方向，将 $(z\mathbf I-\mathbf A)\mathbf x=\mathbf E\mathbf x$ 应用于 $\mathbf A+\mathbf E$ 的特征向量 $\mathbf x$。根据 :numref:`subsec_mdl-pseudospectra` 中打印的预解式范数，多大的扰动会使 $z=1$ 成为扰动后 $\mathbf{M}$ 的特征值？对 $\boldsymbol\Lambda$ 又需要多大扰动？
    1. 假设对所有 $k\ge0$ 有 $\|\mathbf{A}^k\|_2\le K_0$。证明对 $|z|>1$，级数 $\sum_{k\ge0}\mathbf{A}^k/z^{k+1}$ 收敛到 $(z\mathbf{I}-\mathbf{A})^{-1}$，并推出

       $$
       \sup_{k\ge0}\|\mathbf{A}^k\|_2\;\ge\;K(\mathbf{A})=\sup_{|z|>1}\,(|z|-1)\,\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2 .
       $$

       量 $K(\mathbf{A})$ 称为 Kreiss 常数。请用伪谱重新表述这一不等式：若 $\Lambda_\varepsilon(\mathbf{A})$ 包含位于单位圆外距离 $\delta$ 处的点，则 $\mathbf{A}$ 的某次幂至少必须多大？
    1. 在满足 $|z|>1$ 的点 $z$ 网格上数值计算 $K(\mathbf{M})$，并与 :numref:`subsec_mdl-transient-growth` 中打印的最大 $\|\mathbf{M}^k\|_2$ 作比较。手算求出 $K(\boldsymbol\Lambda)$。
   :exlabel:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`

<!--en:3196912e-->
1. [code] **PageRank 中的阻尼**。● 设 $\mathbf{P}$ 为列随机 $n\times n$ 矩阵，$\mathbf{G}=\alpha\mathbf{P}+(1-\alpha)\tfrac1n\mathbf{1}\mathbf{1}^\top$（$0<\alpha<1$）为 :numref:`subsec_mdl-pagerank` 中的阻尼矩阵。
    1. 设 $\mathbf{P}\mathbf{x}=\lambda\mathbf{x}$。证明只要 $\lambda\neq1$ 就有 $\mathbf{1}^\top\mathbf{x}=0$，且只要 $\mathbf{1}^\top\mathbf{x}=0$ 就有 $\mathbf{G}\mathbf{x}=\alpha\lambda\mathbf{x}$。
    1. $\mathbf{P}$ 的特征值 $1$ 可能重根，例如链接分裂为互不连通的孤立群时。你可以直接使用这一事实：每个列随机矩阵 $\mathbf P$ 对特征值 1 都有一个非负特征向量（平稳分布）。证明该特征子空间中满足 $\mathbf{1}^\top\mathbf{x}=0$ 的向量 $\mathbf{x}$ 构成一个维数比原特征子空间小 1 的子空间。由此推出，对可对角化的 $\mathbf{P}$，$\mathbf{G}$ 的特征值为 $1$ 以及 $\alpha\lambda_2(\mathbf{P}),\ldots,\alpha\lambda_n(\mathbf{P})$，从而得到 :citet:`Haveliwala.Kamvar.2003` 的上界 $|\lambda_2(\mathbf{G})|\le\alpha$。
    1. 四个页面连成一个环，$1\to2\to3\to4\to1$。求其链接矩阵 $\mathbf{P}$ 的特征值。为何从页面 $1$ 出发的不加阻尼幂迭代永不收敛？
    1. 取 $\alpha=0.85$ 和 (c) 中的环，从页面 $1$ 出发在 $\mathbf{G}$ 上运行幂迭代，统计直到与平稳分布的 $\ell_1$ 距离小于 $10^{-8}$ 所需的迭代次数，并与 (b) 中的预测 $0.85^k\le10^{-8}$ 比较。
    1. 在 :numref:`subsec_mdl-pagerank` 的三页面示例上数值验证：除特征值 1 外，$\mathbf G$ 的其余特征值均为 $\mathbf P$ 对应特征值的 $\alpha$ 倍，且平稳分布从 $(0.3,0.4,0.3)$ 移动至约 $(0.303,0.394,0.303)$。为何阻尼会使其向均匀分布靠拢？
   :exlabel:`ex_mdl-eigendecomposition-pagerank-damping`

<!--en:693ae722-->
1. [code] **随机乘积的 Lyapunov 指数**。●● 设 $\mathbf{D}_1,\mathbf{D}_2,\ldots$ 为独立的 $n\times n$ 矩阵，其元素独立服从 $\mathcal{N}(0,1/n)$，作为扇入初始化下深层网络雅可比矩阵的线性模型，并设 $\mathbf{x}_0$ 为单位向量。由 :numref:`subsec_mdl-random-matrices`，当 $n$ 较大时每个因子的谱半径都接近 $1$。:numref:`subsec_mdl-jacobian-products` 用最大 Lyapunov 指数概括该乘积的增长：

   $$
   \mu=\lim_{T\to\infty}\frac1T\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|,
   $$

   由 Furstenberg 与 Kesten 定理，该极限以概率 1 存在。
    1. 证明对任意固定 $\mathbf{x}$ 有 $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2=\|\mathbf{x}\|^2$，即该缩放在平均意义下保持平方范数。
    1. 对迭代序列 $\mathbf{x}_t=\mathbf{D}_t\cdots\mathbf{D}_1\mathbf{x}_0$，令 $\mathbf{u}_0=\mathbf{x}_0$、$\mathbf{u}_t=\mathbf{x}_t/\|\mathbf{x}_t\|$。给定 $\mathbf{D}_1,\ldots,\mathbf{D}_{t-1}$，$n\|\mathbf{D}_t\mathbf{u}_{t-1}\|^2$ 服从什么分布？利用该结果将 $\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ 写成独立项之和。利用 $\mathbb{E}\log\chi^2_n=\psi(n/2)+\log2$（其中 $\psi$ 为双伽马函数），推导 :citet:`Cohen.Newman.1984` 的闭式解

       $$
       \mu=\tfrac12\bigl(\psi(n/2)+\log2-\log n\bigr).
       $$

    1. 证明尽管 (a) 成立，对每个 $n$ 仍有 $\mu<0$。利用 $\psi(1/2)=-\gamma_{\textrm{E}}-2\log2$（其中欧拉常数 $\gamma_{\textrm{E}}\approx0.5772$）求 $n=1$ 时 $\mu$ 的闭式值。利用 $\psi(x)=\log x-\tfrac1{2x}+O(x^{-2})$，证明对较大的 $n$ 有 $\mu\approx-1/(2n)$。
    1. 对 $n\in\{1,2,5,50\}$ 模拟 $T=10^4$ 步带重归一化的迭代，将实测指数与 (b) 的结果以及单个因子的谱半径对数、最大奇异值对数作比较。在该初始化下，一个宽度 $50$、深度 $100$ 的线性网络会将典型输入压缩多少倍？这一比较说明了 :numref:`subsec_mdl-jacobian-products` 中三个量的什么特点？
   :exlabel:`ex_mdl-eigendecomposition-lyapunov-random-products`

<!--en:fb71d175-->
[讨论](https://d2l.discourse.group/t/36876)

<!--en:6a644630-->
实践中的谱<br>**Gershgorin 圆盘 · 幂迭代与 PageRank · 非正规瞬态增长 · 雅可比矩阵乘积 · 随机矩阵**

<!--en:363792c5-->
::: {.slide title="十亿行矩阵与具有误导性的特征值"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:02f75663-->
- **规模使 $O(n^3)$ 分解不可行**：在万维网或大语言模型规模下，只有矩阵–向量乘法 $\mathbf{A}\mathbf{v}$ 负担得起。

<!--en:faea6a4b-->
- **有限步瞬态增长**：即使所有 $|\lambda_i| < 1$，非正规矩阵的幂 $\|\mathbf{M}^k\|_2$ 在衰减前也可能膨胀十倍。

<!--en:5518b10c-->
- **随时间变化的 BPTT 雅可比矩阵**：循环反向传播连乘 $T$ 个不同矩阵 $\mathbf{D}_1^\top\cdots\mathbf{D}_T^\top$，单个矩阵的特征值说明不了任何问题。

<!--en:75657658-->
::: {.slide title="Gershgorin 圆盘由矩阵元素界定特征值"}

<!--en:f76e120b-->
[定位特征值]{.kicker}

<!--en:debe8bad-->
- **行和圆盘**：对 $\mathbf{A}$ 的每一行 $i$，定义圆心为 $a_{ii}$、半径为 $r_i = \sum_{j \neq i} |a_{ij}|$ 的圆盘 $\mathcal{D}_i$。

<!--en:3b253ada-->
- **三行证明**：若 $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ 且 $|v_i| = \max_j |v_j| > 0$，则第 $i$ 行给出 $(\lambda - a_{ii})v_i = \sum_{j \neq i} a_{ij}v_j$，于是：
  $$|\lambda - a_{ii}| \le \sum_{j \neq i} |a_{ij}|\,\frac{|v_j|}{|v_i|} \le r_i$$

<!--en:4068d52a-->
- **连通分量与对角占优**：与其他圆盘不相交的 $m$ 个圆盘之并恰好包含 $m$ 个特征值；若对所有 $i$ 有 $a_{ii} > r_i$，则 $0 \notin \bigcup_i \mathcal{D}_i$，因此 $\mathbf{A}$ 可逆（若对称则正定）。

<!--en:6b25c62d-->
::: {.slide title="在 3×3 矩阵上验证 Gershgorin 圆盘"}

<!--en:f76e120b-2-->
[定位特征值]{.kicker}

<!--en:2d7278cd-->
对 $\mathbf{A} = \left(\begin{smallmatrix}4&1&0\\-1&4&0.5\\0.5&0&1\end{smallmatrix}\right)$，围绕 $4$ 的两个重叠圆盘包含共轭复数对 $3.99 \pm 0.96i$，而围绕 $1$ 的孤立圆盘包含 $1.03$：

<!--en:21d294f6-->
**近紧性**：复特征值到圆心 $4$ 的距离为 $0.96$，几乎触及第一个圆盘半径为 $1$ 的边界。

<!--en:94379014-->
::: {.slide title="幂迭代提取主特征对"}

<!--en:69eb0e75-->
[大规模计算特征值]{.kicker}

<!--en:6d55e295-->
- **反复相乘与归一化**：当 $|\lambda_1| > |\lambda_2| \ge \cdots \ge |\lambda_n|$ 且 $\mathbf{v}_0 = \sum_i c_i\mathbf{v}_i$ 满足 $c_1 \neq 0$ 时，提取 $\lambda_1^k$ 得：
  $$\mathbf{A}^k\mathbf{v}_0 = \lambda_1^k\Bigl(c_1\mathbf{v}_1 + \sum_{i \ge 2} c_i\Bigl(\frac{\lambda_i}{\lambda_1}\Bigr)^k \mathbf{v}_i\Bigr)$$

<!--en:905f40ba-->
- **线性方向收敛率（$|\lambda_2/\lambda_1|^k$）**：归一化 $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|$ 使 $\mathbf{v}_k$ 以几何速率 $|\lambda_2/\lambda_1|$ 对齐到 $\mathbf{v}_1$（对 $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 为每步 $1/3$）。

<!--en:9d267347-->
- **平方 Rayleigh 收敛率（$|\lambda_2/\lambda_1|^{2k}$）**：对对称矩阵 $\mathbf{A}$，正交特征向量使 $\delta$ 角度误差仅令 $R(\mathbf{v}_k)$ 偏移 $O(\delta^2)$（对 $\mathbf{S}$ 为每步 $1/9$）。

<!--en:d9168e09-->
::: {.slide title="幂迭代的代码实现及其失效情形"}

<!--en:9a5869a5-->
[幂迭代]{.kicker}

<!--en:0617b8d9-->
在正 $5 \times 5$ 矩阵上，200 步幂迭代即可将 $|\lambda_1|$ 恢复至小数点后 10 位，而主特征值为共轭复数对的矩阵方向永不收敛：

<!--en:2c28ae53-->
**正矩阵与高斯矩阵对比**：在 $10{,}000$ 次随机 $5 \times 5$ 抽样中，均匀正矩阵 $100\%$ 拥有严格占优实特征值（间隙比 $0.14$–$0.37$），而标准高斯矩阵有 $\sim 40\%$ 的概率出现复主特征值对，导致范数比永久振荡。

<!--en:27aac536-->
::: {.slide title="PageRank 与 Perron–Frobenius 定理"}

<!--en:4c92166b-->
[万维网规模特征向量]{.kicker}

<!--en:e579a3e5-->
- **Perron–Frobenius 定理**：任意严格正矩阵都有唯一的、严格占优的实特征值 $\lambda_1 = \rho(\mathbf{A})$，对应一个正特征向量。

<!--en:00a3ec43-->
- **阻尼 Google 矩阵（$\alpha = 0.85$）**：将列随机矩阵 $\mathbf{P}$ 与均匀瞬移混合 $\mathbf{G} = \alpha\mathbf{P} + (1-\alpha)\tfrac{1}{n}\mathbf{1}\mathbf{1}^\top$，消除死胡同与环路，并界定 $|\lambda_2(\mathbf{G})| \le 0.85$。

<!--en:a0b7fd87-->
- **稀疏扫描**：以 $O(\text{edges})$ 开销计算 $\mathbf{G}\mathbf{p} = \alpha\mathbf{P}\mathbf{p} + \tfrac{1-\alpha}{n}\mathbf{1}$。

<!--en:a9f1a7cf-->
::: {.slide title="谱半径仅支配遥远极限"}

<!--en:9248b6ab-->
[迭代与稳定性]{.kicker}

<!--en:4888cdff-->
- **Gelfand 公式**：$\rho(\mathbf{A}) = \max_i |\lambda_i| = \lim_{k\to\infty} \|\mathbf{A}^k\|^{1/k}$ 仅决定 $k \to \infty$ 的渐近速率。

<!--en:235ccd88-->
- **为何 $\rho \le 1$ 在有限 $k$ 下失效**：错切矩阵 $\mathbf{T}$ 满足 $\rho = 1$ 但 $\|\mathbf{T}^k\|_2 \sim k \to \infty$；$\mathbf{J}_2(0.99)$ 满足 $\rho = 0.99 < 1$，却在 $k = 100$ 时攀升至 $37$。

<!--en:614a4031-->
::: {.slide title="正规矩阵与非正规放大"}

<!--en:77049e3b-->
[正规与非正规映射]{.kicker}

<!--en:1f9bb4bd-->
- **正规矩阵（$\mathbf{A}^\top\mathbf{A} = \mathbf{A}\mathbf{A}^\top$）**：酉特征基 $\mathbf{A} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ 保证每一步 $k$ 都有 $\|\mathbf{A}^k\|_2 = \rho(\mathbf{A})^k$。

<!--en:9f12ec49-->
- **非正规上界**：当特征向量不正交时，仅有 $\|\mathbf{A}^k\|_2 \le \kappa_2(\mathbf{V})\rho(\mathbf{A})^k$。

<!--en:35e37ed0-->
- **抵消瓦解**：近乎平行的特征向量（$\kappa_2(\mathbf{V}) \gg 1$）使 $k = 0$ 时相互抵消的巨大分量在有限步 $k$ 解耦放大。

<!--en:6118cb1f-->
::: {.slide title="近乎平行的特征向量引发瞬态增长"}

<!--en:dbba610a-->
[非正规动力学]{.kicker}

<!--en:ee57fef8-->
- **单位圆盘内的互异特征值**：$\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ 的特征值为 $\lambda_1 = 0.9$ 与 $\lambda_2 = 0.8$，特征向量 $\mathbf{v}_1 = (1, 0)$ 与 $\mathbf{v}_2 = (-40, 1)$ 夹角仅 $1.4^\circ$。

<!--en:8e39f269-->
- **抵消瓦解**：将 $\mathbf{e}_2 = (0, 1) = 40\mathbf{v}_1 + \mathbf{v}_2$ 代入幂展开，得：
  $$\mathbf{M}^k\mathbf{e}_2 = \begin{bmatrix}40(0.9^k - 0.8^k) \\ 0.8^k\end{bmatrix}$$

<!--en:47f4a7ef-->
- **在 $k = 6$ 处达到十倍峰值**：由于 $0.8^k$ 比 $0.9^k$ 衰减得更快，两项之差在衰减前先于 $\|\mathbf{M}^6\|_2 \approx 10.8$ 处达到峰值。

<!--en:8a6d6298-->
::: {.slide title="在代码中对比非正规 M 与正规 Λ"}

<!--en:dbba610a-2-->
[非正规动力学]{.kicker}

<!--en:5172015d-->
尽管 $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ 与 $\boldsymbol{\Lambda} = \operatorname{diag}(0.9, 0.8)$ 拥有完全相同的特征值，$\boldsymbol{\Lambda}^k$ 从第 1 步起单调收缩，而 $\mathbf{M}^k$ 先放大十倍：

<!--en:5b4b919d-->
::: {.slide title="伪谱与特征值敏感性"}

<!--en:f3abd0d1-->
[非正规诊断]{.kicker}

<!--en:39d21b5e-->
- **$\varepsilon$-伪谱 $\Lambda_\varepsilon(\mathbf{A})$**：所有存在扰动 $\|\mathbf{E}\|_2 \le \varepsilon$ 使其成为 $\mathbf{A} + \mathbf{E}$ 特征值的复数 $z \in \mathbb{C}$ 构成的集合，等价于预解式范数满足：
  $$\|(z\mathbf{I} - \mathbf{A})^{-1}\|_2 \ge \frac{1}{\varepsilon}$$

<!--en:cb394462-->
- **正规圆盘与非正规外凸**：在 $z = 1$ 处，$\|(\mathbf{I} - \boldsymbol{\Lambda})^{-1}\|_2 = 1/(1 - 0.9) = 10$，而 $\|(\mathbf{I} - \mathbf{M})^{-1}\|_2 = 200.3$：仅需 $\varepsilon \approx 0.005$ 的微小扰动即可将 $\mathbf{M}$ 的特征值推上单位圆。

<!--en:0c305e28-->
::: {.slide title="循环神经网络中变化雅可比矩阵的乘积"}

<!--en:6e8ced2d-->
[通过时间反向传播]{.kicker}

<!--en:c6bc1682-->
- **BPTT 中变化的雅可比矩阵**：反向传播连乘 $T$ 个逐时间步不同的矩阵 $\nabla_{\mathbf{h}_0}\mathcal{L} = \mathbf{D}_1^\top\mathbf{D}_2^\top\cdots\mathbf{D}_T^\top\nabla_{\mathbf{h}_T}\mathcal{L}$。

<!--en:51a52ce8-->
- **零谱半径依然可以爆炸**：幂零矩阵 $\mathbf{D}_1 = \left(\begin{smallmatrix}0&2\\0&0\end{smallmatrix}\right)$ 与 $\mathbf{D}_2 = \left(\begin{smallmatrix}0&0\\2&0\end{smallmatrix}\right)$ 均满足 $\rho = 0$，但 $\mathbf{D}_2\mathbf{D}_1 = \operatorname{diag}(0, 4)$ 满足 $\rho = 4$，并按 $4^{T/2}$ 爆炸。

<!--en:2a03068a-->
::: {.slide title="迭代线性映射的三个量"}

<!--en:b054dd38-->
[稳定性层次]{.kicker}

<!--en:0dd4b945-->
- **谱半径 $\rho(\mathbf{A})$**：*单个固定*矩阵高次幂的 $k \to \infty$ 渐近增长率。

<!--en:f330e47e-->
- **谱范数 $\|\mathbf{A}\|_2 = \sigma_1$**：最坏单步拉伸；界定有限乘积 $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2 \le \prod_t \|\mathbf{D}_t\|_2$。

<!--en:362b268a-->
- **最大 Lyapunov 指数 $\mu$**：变化矩阵序列的长期指数速率 $\lim_{T\to\infty}\frac{1}{T}\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$。

<!--en:5fd65042-->
::: {.slide title="初始化时的随机权重矩阵"}

<!--en:35911c1c-->
[随机矩阵理论]{.kicker}

<!--en:40ce8d1d-->
- **圆律与 $2\times$ 拉伸**：$n \times n$ 高斯矩阵的 $\rho(\mathbf{A}) \approx \sqrt{n}$，但最大拉伸 $\|\mathbf{A}\|_2 \approx 2\sqrt{n}$。

<!--en:bcc5f510-->
- **深层乘积悖论（$\mu < 0$）**：扇入缩放 $\mathcal{N}(0, 1/n)$ 保持 $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2 = \|\mathbf{x}\|^2$，但 $\log$ 的凹性使深层乘积以速率 $\mu \approx -1/(2n)$ 收缩。

<!--en:7f1e7b86-->
::: {.slide title="为何深度学习下一步需要奇异值"}

<!--en:fc9c4e1c-->
[通向 SVD 的桥梁]{.kicker}

<!--en:5718d64b-->
- **特征值无法填补的四个缺口**：长方形层（$m \neq n$）、亏损错切矩阵、非正规瞬态增长，以及随机高斯权重中的 $2\times$ 拉伸差距。

<!--en:1a3806a6-->
- **SVD 解法（§{sec_mdl-svd-low-rank}）**：分离的标准正交输入基（$\mathbf{V}$）与输出基（$\mathbf{U}$）将*任意*矩阵分解为非负拉伸 $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$。

<!--en:c1b2f971-->
::: {.slide title="概念检验：圆盘、幂迭代与稳定性"}

<!--en:26a317d8-->
[检验理解]{.kicker}

<!--en:548ea2c8-->
1. **Gershgorin 可逆性**：不计算行列式，仅用 Gershgorin 圆盘一眼说明为何 $\mathbf{A} = \left(\begin{smallmatrix}5&-1&1\\2&6&-1\\0&1&4\end{smallmatrix}\right)$ 必然可逆。

<!--en:492f2992-->
2. **幂迭代速率**：对于特征值为 $\lambda_1 = 3$ 与 $\lambda_2 = 1$ 的对称矩阵 $\mathbf{S}$，每一步幂迭代会将 Rayleigh 商误差 $3 - R(\mathbf{v}_k)$ 缩小为原来的几分之一？

<!--en:a6dbd879-->
3. **谱半径与范数**：$\rho(\mathbf{A}) \le 1$ 是否保证 $\|\mathbf{A}^k\|_2$ 对所有 $k \ge 1$ 有界？给出一个 $2 \times 2$ 反例。

<!--en:32f0878e-->
**解答**：
**1**. 三行对应的圆盘圆心为 $5, 6, 4$，半径为 $2, 3, 1$；由于每行均有 $a_{ii} > r_i$，所有圆盘都严格位于 $\operatorname{Re}(z) \ge 3 > 0$，因此 $0$ 不可能是特征值，$\mathbf{A}$ 可逆。
**2**. 方向误差每步按 $|\lambda_2/\lambda_1| = 1/3$ 缩小，而 Rayleigh 商误差以平方速率 $(1/3)^2 = 1/9$ 每步缩小。
**3**. 否：亏损错切矩阵 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 满足 $\rho(\mathbf{T}) = 1$，但 $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ 满足 $\|\mathbf{T}^k\|_2 \sim k \to \infty$。

<!--en:00ace665-->
::: {.slide title="小结：实践中的谱"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:e125323f-->
- **定位与提取特征值**：Gershgorin 圆盘以 $O(n^2)$ 界定谱，幂迭代以 $|\lambda_2/\lambda_1|^k$ 收敛，PageRank 阻尼将 $|\lambda_2(\mathbf{G})| \le 0.85$ 封顶。

<!--en:abed2638-->
- **超越特征值的稳定性**：非正规矩阵可增长至 $\kappa_2(\mathbf{V})\rho(\mathbf{A})^k$，变化的 BPTT 雅可比矩阵需要谱范数与门控，高斯矩阵可拉伸 $2\sqrt{n}$ 倍。
