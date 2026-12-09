<!--en:57266ae0-->
# 特征分解

<!--en:f32cc06a-->
在 :numref:`sec_mdl-linear-maps` 中，我们追问了矩阵单次作用于空间时会发生什么。然而，机器学习中的许多计算会反复施加同一个矩阵。拥有相同层的深度线性网络在 50 层后计算 $\mathbf A^{50}\mathbf x$，而在二次目标上运行梯度下降会在每一步把误差乘以同一个固定矩阵。在每种情形下，我们都想知道信号究竟会增长、衰减还是趋于平稳，以及这一过程有多快。把矩阵幂直接乘出来虽能得到数字，却无法解释背后的原因。

<!--en:0639cfe4-->
两个网页之间的随机游走是这一问题的最小缩影。设冲浪者在页面 1 上以各 $1/2$ 的概率留在页面 1 或点击前往页面 2；在页面 2 上以 $3/4$ 的概率停留，以 $1/4$ 的概率返回页面 1。令 $\mathbf p_k$ 记录点击 $k$ 次后位于两页的概率。每次点击都将该向量乘以一个固定矩阵：

<!--en:2c3b1c80-->
其各列记录从每个页面出发的点击概率，因此列和为 1。从页面 1 出发，取 $\mathbf p_0=(1,0)$，最初几次分布依次为 $(0.5,0.5)$、$(0.375,0.625)$、$(0.344,0.656)$ 与 $(0.336,0.664)$。每次点击后变化越来越小，仿佛游走正在收敛至某个固定分布。50 次点击后冲浪者位于何处？分布收敛得有多快？PageRank 对整个万维网提出的正是同一个问题。

<!--en:7d044185-->
关键在于用少数特殊方向——特征向量——的坐标重写初始向量，沿着这些方向矩阵的作用退化为乘以单个数字。在这套坐标下，每个分量各自按标量幂 $\lambda^k$ 独立演化。

<!--en:b70522ee-->
在 :numref:`sec_linear-algebra` 中，我们已经见过作为矩阵仅作拉伸方向的*特征向量*：对称矩阵 $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 将 $(1,1)$ 拉伸 3 倍、将 $(1,-1)$ 拉伸 1 倍，且对任意对称矩阵都有 $\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$。本节将卸下对称性限制：我们学习如何求任意方阵的特征值、辨明何时存在完备特征向量组以及缺失时由何种结构替代，最后证明为何对称性能够带来如此丰厚的额外保证。

<!--en:7eca0eaa-->
三条结论分量最重：$\mathbf A^k\mathbf x$ 的特征向量展开 :eqref:`eq_mdl-eig-power-expansion`、谱定理，以及写作加权平方和的二次型 :eqref:`eq_mdl-quadform`。赶时间的读者可从 :numref:`subsec_mdl-diagonalization` 直接跳至 :numref:`subsec_mdl-spectral-theorem`。我们将两个实践问题留给 :numref:`sec_mdl-spectra-in-practice`：如何在矩阵很大时定位并计算特征值，以及特征值会在何种情形下误导我们。本节全程使用 NumPy 计算，只要实矩阵存在复特征值，其 `eig` 函数便会直接返回复特征值。

<!--en:9e830aa9-->
## 特征值与对角化

<!--en:bbd9d45a-->
### 特征向量与特征值

<!--en:3fb5db39-->
某些输入向量在 $\mathbf P$ 作用下仅发生缩放，仿佛矩阵只是一个数字。将 $\mathbf P$ 作用于 $(1,2)$ 得 $\mathbf P(1,2)=(\tfrac12+\tfrac12,\ \tfrac12+\tfrac32)=(1,2)$，丝毫未变；将 $\mathbf P$ 作用于 $(1,-1)$ 得 $(\tfrac12-\tfrac14,\ \tfrac12-\tfrac34)=\tfrac14(1,-1)$。沿第一个方向 $\mathbf P$ 乘以 $1$，沿第二个方向乘以 $1/4$。

<!--en:7547fdec-->
一般地，称非零向量 $\mathbf v$ 为方阵 $\mathbf A$ 的*特征向量*，称 $\lambda$ 为对应的*特征值*，如果

<!--en:8f490631-->
几何上，$\mathbf A$ 仅将特征向量拉伸 $\lambda$ 倍，在 $\lambda<0$ 时反转其方向。对冲浪者矩阵 $\mathbf P$，特征对 $(\lambda,\mathbf v)$ 为 $(1,(1,2))$ 与 $(\tfrac14,(1,-1))$。我们把零向量排除在特征向量之外，因为它对任意 $\lambda$ 都平凡满足 :eqref:`eq_mdl-eigpair`。不过对固定 $\lambda$，$\mathbf A\mathbf v=\lambda\mathbf v$ 的所有解连同 $\mathbf 0$ 构成一个线性子空间，称为 $\lambda$ 的*特征子空间*。

<!--en:1ad31c5d-->
相反，特征值 $\lambda=0$ 完全合法：它表示存在非零 $\mathbf v$ 使 $\mathbf A\mathbf v=\mathbf 0$，因此方阵奇异当且仅当 $0$ 是它的特征值之一。还要注意，实矩阵未必拥有任何实特征向量：$90^\circ$ 旋转会转动平面上的每个非零方向。它的特征值是复数，我们将在 :numref:`subsec_mdl-complex-rotation` 专门讨论。

<!--en:21f79e0e-->
人们容易把特征向量与可逆 $2\times2$ 矩阵作用在单位圆上所成椭圆的主轴混为一谈。:numref:`fig_mdl-la-eig-ellipse` 阐明了两者的区别。对对称矩阵 $\mathbf S$，特征向量确实落在椭圆主轴上；然而对上三角矩阵 $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$ 却并非如此：它的特征向量是对应 $\lambda=1$ 的 $(1,0)$ 与对应 $\lambda=2$ 的 $(1,1)$，而椭圆主轴指向 $58^\circ$ 与 $-32^\circ$（:numref:`sec_mdl-svd-low-rank` 将展示如何计算它们）。椭圆主轴标示最大与最小拉伸方向，特征向量则标示完全不发生旋转的方向。对对称矩阵，这两组方向永远重合（:numref:`subsec_mdl-spectral-theorem` 的谱定理将加以证明）；对一般矩阵则未必。

<!--en:a18eae54-->
![单位圆（虚线）及其像（蓝色）。左：对对称矩阵 $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$，单位特征向量（绿色）落在椭圆主轴上，它们的像（红色）分别缩放 3 倍与 1 倍（$\lambda=1$ 处两箭头重合）。右：对上三角矩阵 $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$，特征向量 $(1,0)$ 与 $(1,1)$ 并不与椭圆主轴（灰色）对齐。](../img/mdl-la-eig-ellipse.svg)

<!--en:be5929af-->
### 特征多项式

<!--en:a3f12851-->
刚才我们凭观察猜出了 $\mathbf P$ 的特征向量，但这在更大矩阵上行不通。要系统求解任意方阵的特征值，将 :eqref:`eq_mdl-eigpair` 中的 $\lambda\mathbf v$ 移至左侧并提取 $\mathbf v$：

<!--en:187a344a-->
存在非零解 $\mathbf v$ 当且仅当 $\mathbf A-\lambda\mathbf I$ 具有非平凡零空间——即当且仅当它奇异，也就是 $\det(\mathbf A-\lambda\mathbf I)=0$。展开该行列式得到关于 $\lambda$ 的 $n$ 次多项式，称为*特征多项式* $p(\lambda)=\det(\mathbf A-\lambda\mathbf I)$，其根恰好是 $\mathbf A$ 的特征值。求出根 $\lambda$ 后，求解齐次线性方程组 :eqref:`eq_mdl-eigvalue_der` 即可得到对应的特征子空间。

<!--en:7ae7175b-->
对冲浪者矩阵执行这套步骤：

<!--en:4c5c9a7c-->
根为 $1$ 与 $1/4$，与前文看出的两个缩放因子完全吻合。由于 $\mathbf P-\lambda\mathbf I$ 在每个根处都奇异，仅凭一行即可解出特征向量。对 $\lambda=1$，$\mathbf P-\mathbf I$ 第一行给出 $-\tfrac12v_1+\tfrac14v_2=0$，即 $v_2=2v_1$，可取 $\mathbf v=(1,2)$；对 $\lambda=\tfrac14$，$\mathbf P-\tfrac14\mathbf I$ 第一行给出 $\tfrac14v_1+\tfrac14v_2=0$，得 $\mathbf v=(1,-1)$。注意，每个特征向量都只唯一确定到非零标量倍：若 $\mathbf v$ 是特征向量，则对任意 $c\neq0$，$c\mathbf v$ 同样是特征向量，因为 :eqref:`eq_mdl-eigpair` 两端同乘 $c$。

<!--en:73bc5548-->
实践中我们将这些代数交给数值库。NumPy 的 `eig` 返回特征值以及各列为对应特征向量的矩阵；下方末行一次性检验所有特征对是否满足 :eqref:`eq_mdl-eigpair`。

<!--en:df74775f-->
顺序、尺度与符号全由库自行决定：此处 `eig` 返回特征值 $1/4$ 与 $1$，各列是平行于 $(1,-1)$ 与 $(1,2)$ 的单位向量。

<!--en:af6b5808-->
数值库实际上从不构造并求解特征多项式。当 $n\ge5$ 时多项式求根不存在一般根式解，且即便中等规模的 $n$，多项式根对系数的微小舍入误差也极其敏感。相反，`eig` 施加一连串正交基变换，在不改变特征值的前提下逐步将矩阵化为三角形式。三角矩阵直接把特征值亮在对角线上：减去 $\lambda\mathbf I$ 仍保持三角形式，而三角矩阵的行列式正是对角元之积（:numref:`subsec_mdl-determinant-general`）。对于庞大到根本无法分解的矩阵，幂迭代（:numref:`subsec_mdl-power-iteration`）仅凭矩阵–向量乘积即可提取主特征值。

<!--en:29539ed5-->
### 对角化

<!--en:194a2070-->
现在可以回答开篇关于 $\mathbf P^{50}\mathbf p_0$ 的问题了。将 $\mathbf P$ 的两个特征向量排作矩阵 $\mathbf V$ 的各列，并将对应特征值置于对角矩阵 $\boldsymbol\Lambda$ 的对角线上：

<!--en:5af99181-->
把两个特征向量方程 $\mathbf P\mathbf v_i=\lambda_i\mathbf v_i$ 按列并排，便紧凑写作 $\mathbf P\mathbf V=\mathbf V\boldsymbol\Lambda$。由于 $\det\mathbf V=-1-2=-3\neq0$，矩阵 $\mathbf V$ 可逆，且 $\mathbf V^{-1}=\tfrac13\left(\begin{smallmatrix}1&1\\2&-1\end{smallmatrix}\right)$。右乘 $\mathbf V^{-1}$ 得

<!--en:c013e877-->
从右向左分三步阅读这一分解：换入特征向量坐标（$\mathbf V^{-1}$），将每个坐标独立缩放各自特征值倍（$\boldsymbol\Lambda$），再换回原坐标（$\mathbf V$）。凡能写作 $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$（其中 $\mathbf V$ 可逆、$\boldsymbol\Lambda$ 对角）的方阵 $\mathbf A$ 称为*可对角化*的，该分解本身称为*特征分解*。这种分解存在当且仅当 $\mathbf A$ 拥有 $n$ 个线性无关的特征向量以填满 $\mathbf V$ 的各列。

<!--en:9c027785-->
对可对角化矩阵求幂随之变得轻而易举。在 $k$ 个 $\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ 的连乘中，相邻的 $\mathbf V^{-1}\mathbf V$ 两两抵消：

<!--en:f1a41cf9-->
可对角化矩阵的幂由此化归为标量的幂。将 $\mathbf A^k$ 作用于向量 $\mathbf x$，并记 $\mathbf c=\mathbf V^{-1}\mathbf x$ 为 $\mathbf x$ 在特征基下的坐标（即 $\mathbf x=\sum_i c_i\mathbf v_i$），得

<!--en:062341cf-->
每个特征坐标都作为等比数列 $c_i\lambda_i^k$ 独立演化。对从页面 1 出发的冲浪者，$\mathbf c=\mathbf V^{-1}\mathbf p_0=\tfrac13(1,2)=(\tfrac13,\tfrac23)$，由此得到任意点击次数 $k$ 后的闭式分布：

<!--en:15192317-->
这彻底解决了开篇问题。随着 $k$ 增大，第二项趋零，分布逼近 $\boldsymbol\pi=(1/3,2/3)$：从长远看，冲浪者在页面 2 停留的时间是页面 1 的两倍。剩余误差在每项上均为 $\tfrac23\,4^{-k}$，且始终指向特征向量 $(1,-1)$。每次点击将该误差除以 $4$，因此 10 次点击后误差降至 $6\times10^{-7}$，50 次点击后低于 $10^{-30}$。作个检验：取 $k=3$ 得 $(\tfrac13+\tfrac1{96},\ \tfrac23-\tfrac1{96})=(0.34375,0.65625)$，与开头算出的第三次迭代吻合。:numref:`fig_mdl-la-markov-iterates` 展示了几何图景：由于每个 $\mathbf p_k$ 的分量之和为 1，迭代点沿直线 $x+y=1$ 滑向 $\lambda=1$ 特征向量与该直线的交点。

<!--en:2bf48901-->
![冲浪者的分布 $\mathbf p_k$ 沿 $x+y=1$ 滑向 $\boldsymbol\pi=(1/3,2/3)$，即 $\lambda=1$ 的特征向量 $(1,2)$ 与该直线的交点。误差指向 $\lambda=1/4$ 的特征向量 $(1,-1)$，每次点击缩小为原来的 1/4。](../img/mdl-la-markov-iterates.svg)

<!--en:85118567-->
下面验证五十次矩阵乘法与两项特征展开产出相同的 $\mathbf p_{50}$，并检查相邻误差之比。

<!--en:2c5b619d-->
两种计算完全一致，且每组相邻误差之比均为 $0.25$。特征值 $1$ 掌管 $\mathbf p_0$ 中幸存的部分，特征值 $1/4$ 掌管消逝的部分。

<!--en:27981af0-->
同一方法适用于可对角化矩阵的其他函数。当没有零特征值时，$\mathbf A^{-1}=\mathbf V\boldsymbol\Lambda^{-1}\mathbf V^{-1}$：只需对对角线上的每个特征值取倒数。类似地，求解线性微分方程 $\dot{\mathbf x}=\mathbf A\mathbf x$ 的矩阵指数 $e^{\mathbf A t}=\mathbf V e^{\boldsymbol\Lambda t}\mathbf V^{-1}$ 只需对每个特征值取指数；:numref:`sec_mdl-odes-solvers` 对此有详尽展开。

<!--en:c69ce60d-->
**相似性**。特征分解说明 $\mathbf P$ 与 $\boldsymbol\Lambda$ 是同一个线性映射在两组不同基下的表示。一般地，若两个矩阵通过某个可逆矩阵 $\mathbf B$ 满足 $\mathbf A'=\mathbf B\mathbf A\mathbf B^{-1}$，则称它们*相似*。下一命题证实更换基不能改变矩阵的特征值，其证明依赖 :numref:`sec_mdl-linear-maps` 中行列式的可乘性：

<!--en:cb744fdd-->
特别地，由 $\mathbf B\mathbf B^{-1}=\mathbf I$ 可得 $\det(\mathbf B^{-1})=1/\det\mathbf B$。

<!--en:1b5c7c3c-->
**命题**（相似矩阵共享特征多项式）。*对任意方阵 $\mathbf A$ 与任意可逆矩阵 $\mathbf B$，*

<!--en:8d49e44c-->
**证明**。改写 $\lambda\mathbf I=\mathbf B(\lambda\mathbf I)\mathbf B^{-1}$ 并提出 $\mathbf B$ 与 $\mathbf B^{-1}$：$\det(\mathbf B\mathbf A\mathbf B^{-1}-\lambda\mathbf I)
=\det\bigl(\mathbf B(\mathbf A-\lambda\mathbf I)\mathbf B^{-1}\bigr)
=\det\mathbf B\,\det(\mathbf A-\lambda\mathbf I)\,\det\mathbf B^{-1}
=\det(\mathbf A-\lambda\mathbf I)$。$\blacksquare$

<!--en:e4ad40da-->
因此相似矩阵拥有相同的特征值及相同的根重数，任何由特征多项式决定的量都是*相似不变量*。最有用的两个不变量是行列式与迹。对任意可对角化矩阵，

<!--en:a2aa7212-->
于是行列式等于特征值之积：$\mathbf V$ 引入的任何体积畸变都被 $\mathbf V^{-1}$ 撤销，只留下 $\boldsymbol\Lambda$ 的轴向缩放。对于迹，利用其循环不变性（:numref:`subsec_mdl-einsum`）：

<!--en:fd940d24-->
该式对乘积均为方阵的任意 $\mathbf X$ 与 $\mathbf Y$ 成立。取 $\mathbf X=\mathbf V$ 与 $\mathbf Y=\boldsymbol\Lambda\mathbf V^{-1}$ 得

<!--en:743470f9-->
于是迹等于特征值之和。在冲浪者矩阵上一眼便可核验两条恒等式：$\operatorname{tr}\mathbf P=\tfrac12+\tfrac34=\tfrac54=1+\tfrac14$ 且 $\det\mathbf P=\tfrac38-\tfrac18=\tfrac14=1\cdot\tfrac14$。对任意 $2\times2$ 矩阵，这两个数直接通过 $\lambda^2-(\operatorname{tr})\lambda+\det$ 的根确定全部两个特征值。

<!--en:7ffdcb0d-->
事实上，只要在 $\mathbb C$ 上按根重数计入所有特征值，两条恒等式对*任意*方阵（无论是否可对角化）均成立。由*代数基本定理*（此处直接引用），每个 $n$ 次多项式都在 $\mathbb C$ 上完全分解：

<!--en:d37bb527-->
令 $\lambda=0$ 立即得 $\det\mathbf A=\prod_i\lambda_i$。对于迹，比较两端 $\lambda^{n-1}$ 的系数：右端系数为 $(-1)^{n-1}\sum_i\lambda_i$；左端唯有 $\mathbf A-\lambda\mathbf I$ 对角元之积能达到 $n-1$ 次，系数为 $(-1)^{n-1}\sum_i a_{ii}$，从而 $\operatorname{tr}\mathbf A=\sum_i\lambda_i$。由于实矩阵的非实特征值总是成复共轭对出现，和与积均保持为实数。

<!--en:a27d3c47-->
最后，可对角化矩阵的秩等于计入重数的非零特征值个数：乘以可逆矩阵 $\mathbf V$ 与 $\mathbf V^{-1}$ 保持维数不变，因此 $\operatorname{rank}\mathbf A=\operatorname{rank}\boldsymbol\Lambda$。练习 :exref:`ex_mdl-eigendecomposition-rank-zero-eigenvalues` 考察矩阵不可对角化时的情形。

<!--en:446c9fb2-->
### 代数重数与几何重数

<!--en:6bea9831-->
冲浪者矩阵有两个互异特征值，并给出了两个线性无关特征向量。这并非巧合：互异特征值永远产生线性无关的特征向量。

<!--en:eee4e989-->
**命题**（互异特征值给出线性无关特征向量）。*属于互异特征值的特征向量线性无关。特别地，具有 $n$ 个互异特征值的任意 $n\times n$ 矩阵均可对角化。*

<!--en:9d7aed42-->
**证明**。反证法：设属于互异特征值 $\lambda_1,\ldots,\lambda_m$ 的特征向量 $\mathbf{v}_1,\ldots,\mathbf{v}_m$ 线性相关。在所有非平凡线性相关关系中，取非零系数最少的一条 $\sum_{i=1}^{m} c_i\mathbf{v}_i = \mathbf 0$，必要时重标号使 $c_m\neq0$。该关系必含至少两个非零系数，否则仅 $c_m\mathbf{v}_m=\mathbf 0$ 会迫使 $\mathbf{v}_m=\mathbf 0$。现对关系式施加 $\mathbf{A}$，再减去 $\lambda_m$ 倍原关系式：

<!--en:19e8c82c-->
$\mathbf{v}_m$ 项消去，留下一条更短的关系式。然而它仍是非平凡的：因特征值互异，其余每个非零系数 $c_i$（$i<m$）都以 $c_i(\lambda_i-\lambda_m)\neq0$ 存活下来，这与所选关系式的极小性矛盾。当 $\mathbf A$ 有 $n$ 个互异特征值时，这 $n$ 个线性无关特征向量构成 $\mathbb C^n$（当全部特征值为实时构成 $\mathbb R^n$）的一组基，因此 $\mathbf{V}$ 可逆。$\blacksquare$

<!--en:678684c9-->
当特征值重复时，我们必须区分两个计数：$\lambda$ 作为特征多项式之根出现的次数称为其*代数重数* $a(\lambda)$；其特征子空间的维数——即它所贡献的线性无关特征向量个数——称为其*几何重数* $g(\lambda)$。

<!--en:d92953d6-->
**命题**。*对方阵的每个特征值 $\lambda$，均有 $1\le g(\lambda)\le a(\lambda)$。*

<!--en:39d7ac7d-->
**证明**。由于 $\mathbf A-\lambda\mathbf I$ 奇异，其零空间非平凡，因此 $g\ge1$。为证上界，取特征子空间的一组基 $\mathbf v_1,\ldots,\mathbf v_g$，将其扩充为 $\mathbb C^n$ 的基，并排作矩阵 $\mathbf B$ 的各列。$\mathbf A\mathbf B$ 的前 $g$ 列正是 $\lambda\mathbf v_1,\ldots,\lambda\mathbf v_g$，因此在新基下矩阵呈分块上三角形式：

<!--en:e8b175ab-->
由 :eqref:`eq_mdl-similar-charpoly`，该矩阵与 $\mathbf A$ 共享同一特征多项式 $p$。由于 $\lambda$ 此刻表示固定特征值，记多项式变量为 $t$。减去 $t\mathbf I$ 保持分块上三角结构，对角块为 $(\lambda-t)\mathbf I_g$ 与 $\mathbf Y-t\mathbf I$。因为分块上三角矩阵的行列式等于对角块行列式之积（:numref:`subsec_mdl-determinant-general`），有 $p(t)=(\lambda-t)^g\det(\mathbf Y-t\mathbf I)$，于是 $(\lambda-t)^g$ 整除特征多项式，即 $a\ge g$。$\blacksquare$

<!--en:3832abe5-->
特征值贡献的线性无关特征向量绝不会超过其作为根的重数，但可能更少。现为每个特征子空间任选一组基并汇总到一起。这些向量整体线性无关：若它们的某个线性组合为零，按特征值分组，每组要么为零要么是特征向量，由互异特征值命题每组必均为零。因此矩阵至多拥有 $\sum_\lambda g(\lambda)$ 个线性无关特征向量。在 $\mathbb C$ 上，代数重数之和等于 $n$ 且对每个 $\lambda$ 有 $g(\lambda)\le a(\lambda)$，由此得一清晰判据：*$\mathbf A$ 的特征向量张成 $\mathbb C^n$ 当且仅当对每个复特征值 $\lambda$ 均有 $g(\lambda)=a(\lambda)$*。

<!--en:510fa46a-->
要使实矩阵拥有一组*实*特征向量基，还必须所有特征值皆为实数。$90^\circ$ 旋转 $\mathbf R_{90}=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ 说明了这条额外条件的必要性：它的特征值 $\pm i$ 各自满足 $g=a=1$，拥有完备复特征基，却一个实特征向量也没有。

<!--en:8eec5fab-->
当特征值重复时，对角化可能彻底失败。最简单的反例是 :numref:`subsec_mdl-composition` 的*错切*矩阵：

<!--en:414e3129-->
其特征多项式为 $(1-\lambda)^2$，因此 $\lambda=1$ 的代数重数为 $2$。然而 $(\mathbf{T}-\mathbf{I})\mathbf{v}=\mathbf 0$ 化为 $\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf v=\mathbf 0$，迫使 $v_2=0$。特征子空间只是由 $(1,0)$ 张成的直线，几何重数为 $1$。没有特征基，错切不可对角化。凡存在特征值满足 $g(\lambda)<a(\lambda)$ 的矩阵称为*亏损*（defective）矩阵。:numref:`fig_mdl-la-defective-shear` 将这种短缺直观呈现：错切将每条水平线按高度成比例地向右滑动，仅留下水平轴作为唯一保持方向的过原点直线。（相比之下，具有重特征值 $\lambda$ 的可对角化 $2\times2$ 矩阵必为 $\lambda\mathbf I$，它会保持所有方向不变。）

<!--en:abf8defe-->
![亏损错切矩阵在平面上的作用。每条水平线按高度成比例向右滑动，使网格倾斜，而 $x$ 轴（绿色）映回自身：$\mathbf{T}\mathbf{e}_1=\mathbf{e}_1$ 是唯一特征方向，对应 $\lambda=1$。另一基向量获得水平分量 $\mathbf{T}\mathbf{e}_2=(1,1)$，不存在第二个保持方向的方向：几何重数 1 对比代数重数 2。](../img/mdl-la-defective-shear.svg)

<!--en:70272054-->
迭代错切展示了亏损如何改变矩阵幂的行为：$\mathbf T^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$，因此 $\mathbf T^k\mathbf e_2=(k,1)$ 无界增长，尽管唯一特征值是 $1$。任何纯特征展开都无法产生这一线性因子 $k$，下一小节揭示它的来源。

<!--en:1d90e9b8-->
### Jordan 标准形

<!--en:9a1af67d-->
当几何重数不足时，不存在特征基，取而代之的是什么结构？就本书后续内容而言，最重要的一条推论是：亏损特征值会给 $\lambda^k$ 乘上一个关于 $k$ 的多项式。在复数域上，每个方阵都相似于由 *Jordan 块*拼成的分块对角矩阵：

<!--en:3066d4b8-->
它们是主对角线上全为单一特征值 $\lambda$、紧邻主对角线上方的超对角线上全为 $1$ 的 $m\times m$ 分块。这一分解称为 *Jordan 标准形* :cite:`Horn.Johnson.2012`（此处不加证明地引用）。由 :eqref:`eq_mdl-similar-charpoly`，它与原矩阵具有相同特征值。

<!--en:a1e2deb3-->
每个 Jordan 块恰好贡献一个特征向量，即其第一个基向量。因此 $\lambda$ 的几何重数是携带 $\lambda$ 的 Jordan 块个数，代数重数是这些块的尺寸之和。特别地，矩阵可对角化当且仅当每个 Jordan 块尺寸均为 $1\times1$。:eqref:`eq_mdl-defective-shear` 的错切矩阵 $\mathbf T$ 正是单个块 $\mathbf{J}_2(1)$。

<!--en:0f68a56c-->
在反复作用下，Jordan 块所做的不只是单纯缩放。写作 $\mathbf{J}_m(\lambda)=\lambda\mathbf{I}+\mathbf{N}$，其中 $\mathbf{N}$ 仅在紧邻对角线上方为 $1$、其余全为零。几何上，$\mathbf N$ 是移位算子，把每个基向量送往前一个，因此 $\mathbf N^m=\mathbf 0$（某次幂归零的矩阵称为*幂零*矩阵）。由于 $\mathbf{I}$ 与 $\mathbf{N}$ 可交换，可用二项式定理展开其幂。对 $m=2$，前两项之后的每项均含 $\mathbf{N}^2=\mathbf 0$，余下

<!--en:3222bd81-->
从长远看，特征值依然决定增长还是衰减，但如今它乘上了一个关于 $k$ 的多项式（对 $m\times m$ 块为 $m-1$ 次）。当 $|\lambda|=1$（如错切）时，迭代呈线性漂移。当 $|\lambda|$ 略小于 $1$ 时，更出人意料的现象出现了：右上角元素 $k\lambda^{k-1}$ 先上升，在 $k\approx-1/\log|\lambda|$ 附近达到峰值，然后才向零衰减。对 $\lambda=0.99$，峰值落在 $k\approx100$ 附近，数值高达 $100\cdot0.99^{99}\approx37$。下面我们用数值检验这一预测。

<!--en:3cd4939b-->
$\mathbf{J}$ 的每个特征值都是 $0.99$，但幂的范数却在 $k=100$ 处攀升至约 $37$，到 $k=200$ 处仍有 $27$，之后指数因子 $0.99^k$ 才最终占上风。单看特征值不会对这种瞬态增长发出任何预警，我们将在 :numref:`subsec_mdl-transient-growth` 重访这一现象。

<!--en:fc74a323-->
Jordan 块代表实矩阵缺乏实特征基的第一种方式：特征向量根本不够用。第二种方式则性质迥异——实矩阵在某个平面内没有实特征向量，是因为它*旋转*了那个平面。

<!--en:d56e2042-->
### 复特征值

<!--en:61406e46-->
考虑平面上旋转 $\theta$ 角（:numref:`subsec_mdl-orthogonal-matrices`）：

<!--en:2218bb3a-->
只要 $\theta$ 不是 $\pi$ 的整数倍，$\mathbf{R}_\theta$ 就转动每个非零实向量，不留任何实特征向量。其特征多项式 $\lambda^2-2\cos\theta\,\lambda+1$ 具有复共轭根 $\lambda=\cos\theta\pm i\sin\theta=e^{\pm i\theta}$。模长 $|\lambda|=1$ 反映 $\mathbf{R}_\theta$ 保持长度，辐角 $\pm\theta$ 记录旋转角度。

<!--en:12b2c821-->
再看本章的 $2\times2$ 贯穿矩阵，它的元素里看不出任何明显旋转：

<!--en:4c1e32b4-->
其特征多项式为 $\lambda^2-4\lambda+5$，根为 $\lambda=2\pm i=\sqrt5\,e^{\pm i\theta}$，其中 $\theta=\arctan\tfrac12\approx26.6^\circ$。为求 $2+i$ 的特征向量，读出 $\mathbf A-(2+i)\mathbf I$ 第二行得 $-w_1+(1-i)w_2=0$，令 $w_2=1$ 得

<!--en:4709f305-->
旋转藏在哪里？任取具有复特征对 $\mathbf{A}\mathbf{w}=\lambda\mathbf{w}$（$\lambda=a+ib$，$b\neq0$）的实矩阵 $\mathbf{A}$，将特征向量拆为实部与虚部 $\mathbf{w}=\mathbf{u}+i\mathbf{v}$。展开 $\mathbf{A}(\mathbf{u}+i\mathbf{v})=(a+ib)(\mathbf{u}+i\mathbf{v})$ 并令实部与虚部分别相等，得

<!--en:28826672-->
两个像均留在 $\operatorname{span}\{\mathbf{u},\mathbf{v}\}$ 中，因此该子空间在 $\mathbf{A}$ 下不变。而且它是真正的二维平面：若 $\mathbf u$ 与 $\mathbf v$ 线性相关，则它们的张成是映回自身的单条直线（非零，因为 $\mathbf w\neq\mathbf 0$），$\mathbf A$ 在其上必表现为乘以某个实标量 $\mu$，从而迫使 $\mathbf A\mathbf w=\mu\mathbf w$、$\lambda=\mu$ 为实数，与 $b\neq0$ 矛盾。将 $\mathbf{v}$ 与 $\mathbf{u}$ 排作矩阵 $\mathbf{B}=[\mathbf{v}\;\;\mathbf{u}]$ 的各列，两式化为 $\mathbf{A}\mathbf{B}=\mathbf{B}\left(\begin{smallmatrix}a & -b\\ b & \phantom{-}a\end{smallmatrix}\right)$，等价地，

<!--en:d6afe2c1-->
在其不变平面的基 $(\mathbf v,\mathbf u)$ 下，$\mathbf{A}$ 表现为旋转–缩放块 $r\mathbf R_\theta$：按模长 $r$ 缩放并旋转辐角 $\theta$。由于推导仅用到了 $\mathbf A\mathbf w=\lambda\mathbf w$，该分块不依赖 $\mathbf w$ 如何缩放或旋转相位。这一联系反过来同样成立：把 $(x,y)\in\mathbb{R}^2$ 等同于复数 $x+iy$，该分块将 $(x,y)$ 映至 $(ax-by,\,bx+ay)$，恰好就是乘以复数 $a+ib$。

<!--en:292387ad-->
对贯穿矩阵 $\mathbf A$，有 $\mathbf B=\left(\begin{smallmatrix}-1&1\\0&1\end{smallmatrix}\right)$ 与 $\mathbf B^{-1}\mathbf A\mathbf B=\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$，缩放 $\sqrt5$ 倍并旋转 $26.6^\circ$。人们或许会以为每步都将向量拉长 $\sqrt5\approx2.24$ 倍。下面我们从 `eig` 返回的特征向量算出该分块，并追踪迭代 $\mathbf A^k(1,0)$ 的实际长度。

<!--en:4d4942de-->
无论 `eig` 选取哪个特征向量，所得分块都是 $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$。但向量长度并*不是*每步稳定增长 $2.24$ 倍：沿轨迹 $(1,0)\to(1,-1)\to(-1,-4)\to(-9,-11)\to(-31,-24)$，单步范数比在约 $1.4$ 与 $3.5$ 之间摆动。原因在于缩放仅在非标准正交的坐标 $(\mathbf v,\mathbf u)$ 中均匀；回到标准坐标，迭代点沿拉长的椭圆向外螺旋，约每 $2\pi/\theta\approx13.6$ 步转完一圈。只有长期几何平均 $\|\mathbf A^k\mathbf x\|^{1/k}$ 才稳定在 $\sqrt5$（到 $k=20$ 时达 $2.25$）。唯有当矩阵*正规*（:numref:`subsec_mdl-normal-matrices` 将定义这一性质）时，标准坐标下的运动才是刚性旋转加均匀缩放。

<!--en:43b636e4-->
相差一次实基变换，每个实方阵都由我们刚刚揭示的三种基本行为单独或组合构成：沿直线拉伸、在 Jordan 块内错切，以及在平面内旋转并缩放。这一分解称为*实 Jordan 标准形* :cite:`Horn.Johnson.2012`。

<!--en:0c27975a-->
## 对称矩阵与二次型

<!--en:e72e701b-->
### 谱定理

<!--en:17238fe8-->
哪些矩阵保证拥有实的、标准正交的特征基？对称性同时消除了我们刚刚遇到的两重障碍：它既排除了复特征值，也排除了特征向量短缺。:numref:`sec_linear-algebra` 的对称矩阵 $\mathbf S$ 展示了结果：它的单位特征向量 $(1,1)/\sqrt2$ 与 $(1,-1)/\sqrt2$ 彼此垂直，给出

<!--en:f42cda1b-->
由于特征向量矩阵 $\mathbf V$ 是正交矩阵（$\mathbf V^\top\mathbf V=\mathbf I$），其逆就是其转置。谱定理保证这对*每个*实对称矩阵均成立。它是本章的中心定理：正定性、Rayleigh 商以及整个 :numref:`sec_mdl-svd-low-rank` 皆立基其上。

<!--en:87c242cf-->
**定理**（谱定理）。*每个实对称矩阵 $\mathbf{A}$ 均具有实特征值与一组实的标准正交特征向量基。等价地，*

<!--en:aa852b09-->
*其中 $\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$ 为实对角阵，$\mathbf{V}$ 为正交矩阵。*

<!--en:29312ef2-->
我们分三步证明：第一，每个特征值均为实数；第二，不同特征值对应的特征向量正交；第三，完备的标准正交特征基恒存在。对复向量我们使用 Hermitian 内积 $\langle\mathbf x,\mathbf y\rangle=\mathbf x^*\mathbf y$，其中 $\mathbf x^*$ 为共轭转置（在实向量上退化为普通点积）。唯一借用的外部事实是特征多项式至少有一个复根（代数基本定理），确保在 $\mathbb{C}$ 上至少存在一对特征对。（i）与（ii）各只需两行，真正的工作在（iii）。

<!--en:2231843f-->
**第（i）部分的证明：特征值均为实数**。设 $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$（$\mathbf{v}\neq\mathbf 0$），暂允许复元素。因 $\mathbf{A}$ 实对称，有 $\mathbf A^*=\mathbf A^\top=\mathbf A$，于是

<!--en:55fb82c3-->
因 $\mathbf{v}^*\mathbf{v}=\|\mathbf v\|^2>0$，两端同除以它得 $\lambda=\bar\lambda$，即特征值必为实数。随后特征向量也可选取为实的，因为它求解实齐次方程组 $(\mathbf A-\lambda\mathbf I)\mathbf v=\mathbf 0$。$\blacksquare$

<!--en:7a35d955-->
**第（ii）部分的证明：互异特征值的特征向量正交**。设 $\mathbf{A}\mathbf{u}=\lambda\mathbf{u}$、$\mathbf{A}\mathbf{v}=\mu\mathbf{v}$ 且 $\lambda\neq\mu$，由（i）知两者特征值与特征向量均为实的。利用 $\mathbf{A}=\mathbf{A}^\top$ 将 $\mathbf{A}$ 跨内积移至另一侧：

<!--en:ef744ba9-->
于是 $(\lambda-\mu)\langle\mathbf{u},\mathbf{v}\rangle=0$。因 $\lambda\neq\mu$，必有 $\langle\mathbf{u},\mathbf{v}\rangle=0$。$\blacksquare$

<!--en:4ca5174c-->
**第（iii）部分的证明：存在标准正交特征向量基**。对 $n$ 施归纳法；$n=1$ 时结论显然。对 $n>1$，（i）提供一对单位实特征对 $(\lambda_1,\mathbf{v}_1)$（$\|\mathbf{v}_1\|=1$）。考察 $(n-1)$ 维正交补 $U=\mathbf{v}_1^{\perp}$。对称性确保 $\mathbf{A}$ 将 $U$ 映回自身：对任意 $\mathbf{x}\in U$，

<!--en:d5425b69-->
任取 $U$ 的一组标准正交基，排作 $\mathbf Q\in\mathbb R^{n\times(n-1)}$ 的各列。因 $\mathbf A\mathbf Q$ 每列皆在 $U$ 中，可写作 $\mathbf A\mathbf Q=\mathbf Q\mathbf C$，其中 $\mathbf C=\mathbf Q^\top\mathbf A\mathbf Q$ 是 $\mathbf A$ 限制在 $U$ 上的矩阵表示。注意 $\mathbf C$ 对称（$\mathbf C^\top=\mathbf Q^\top\mathbf A^\top\mathbf Q=\mathbf C$）且尺寸为 $(n-1)\times(n-1)$。由归纳假设，存在正交矩阵 $\mathbf V'$ 使 $\mathbf C=\mathbf V'\boldsymbol\Lambda'\mathbf V'^\top$。考察 $\mathbf Q\mathbf V'$ 的各列：它们标准正交，因为 $(\mathbf Q\mathbf V')^\top\mathbf Q\mathbf V'=\mathbf V'^\top\mathbf V'=\mathbf I$；它们位于 $U$ 中，因而正交于 $\mathbf v_1$；它们还是 $\mathbf A$ 的特征向量，因为 $\mathbf A\mathbf Q\mathbf V'=\mathbf Q\mathbf C\mathbf V'=\mathbf Q\mathbf V'\boldsymbol\Lambda'$。将其拼到 $\mathbf v_1$ 之后即得正交矩阵 $\mathbf V=[\mathbf v_1\;\mathbf Q\mathbf V']$，满足 $\mathbf A\mathbf V=\mathbf V\boldsymbol\Lambda$。$\blacksquare$

<!--en:6d6fb659-->
几何上，:eqref:`eq_mdl-spectral` 将任意对称线性映射拆成三个干净动作：先由 $\mathbf V^\top$ 将标准正交特征向量转至坐标轴——一次纯旋转（或加反射，如上文 $\mathbf S$ 的 $\det\mathbf V=-1$）；再由 $\boldsymbol\Lambda$ 将各坐标轴拉伸各自特征值倍；最后由 $\mathbf V$ 转回原位。这把 :numref:`fig_mdl-la-eig-ellipse` 左图对 $\mathbf S$ 展示的现象推广到了全体对称矩阵。

<!--en:ae3d4ae4-->
任意矩阵 $\mathbf A$（矩形或方阵）都生成一个对称矩阵 $\mathbf A^\top\mathbf A$，其二次型 $\mathbf x^\top\mathbf A^\top\mathbf A\mathbf x=\|\mathbf A\mathbf x\|^2$ 永不为负——接下来我们为这一性质命名、检验并加以运用。

<!--en:8a59a4a6-->
### 正定性

<!--en:f45197f6-->
二次型 $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 会不会取负值？这一个问题决定了损失面上的临界点是否为极小值点、矩阵是否为合法协方差，以及最小二乘问题是否有唯一解。称对称矩阵 $\mathbf{A}$ 为*半正定*（PSD），记作 $\mathbf{A}\succeq0$，如果

<!--en:3cbccb37-->
若对所有非零 $\mathbf{x}$ 不等式严格成立，则称其为*正定*（PD），记作 $\mathbf{A}\succ0$。例如 $\mathbf x^\top\mathbf S\mathbf x=2x_1^2+2x_1x_2+2x_2^2=x_1^2+x_2^2+(x_1+x_2)^2$ 在 $\mathbf x\neq\mathbf 0$ 时严格为正，因此 $\mathbf S\succ0$；而 $\left(\begin{smallmatrix}1&0\\0&-1\end{smallmatrix}\right)$ 既非 PD 也非 PSD，因为 $\mathbf e_2$ 给出 $-1$。高维下靠手算配方很快行不通，而特征值对任意对称矩阵都给出了利落的判据。

<!--en:159f020a-->
**命题**（由特征值判定定性）。*对对称矩阵 $\mathbf{A}$，*

<!--en:0dbf8bc1-->
**证明**。由谱定理写作 $\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$，并切换至保持长度的正交特征向量坐标 $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$，得

<!--en:fa60b274-->
在特征向量坐标下，二次型就是以特征值为权重的加权平方和。若所有 $\lambda_i\ge0$，该和显然非负；反之，代入 $\mathbf{x}=\mathbf{v}_j$ 得 $\mathbf y=\mathbf e_j$ 与 $\mathbf{v}_j^\top\mathbf{A}\mathbf{v}_j=\lambda_j$，迫使 $\lambda_j\ge0$。由于 $\mathbf x\neq\mathbf 0$ 时必有 $\mathbf y\neq\mathbf 0$，将不等号改为严格不等号即证正定情形。$\blacksquare$

<!--en:a8965fb8-->
在 $\mathbf S$ 与 $\mathbf x=\mathbf e_1$ 上核验 :eqref:`eq_mdl-quadform`：特征坐标为 $\mathbf y=\mathbf V^\top\mathbf e_1=(1/\sqrt2,1/\sqrt2)$，加权和为 $3\cdot\tfrac12+1\cdot\tfrac12=2$，与 $\mathbf e_1^\top\mathbf S\mathbf e_1=s_{11}$ 吻合。三条推论涵盖了正定性在深度学习中的绝大多数出场：

<!--en:bfdc9812-->
* **正定推出可逆**。若 $\mathbf{A}\succ0$ 且 $\mathbf{A}\mathbf{x}=\mathbf 0$，则 $\mathbf{x}^\top\mathbf{A}\mathbf{x}=0$，迫使 $\mathbf{x}=\mathbf 0$。

<!--en:68167778-->
* **Gram 矩阵与协方差矩阵半正定**。对任意矩阵 $\mathbf{X}$，$\mathbf{x}^\top\mathbf{X}^\top\mathbf{X}\mathbf{x}=\|\mathbf{X}\mathbf{x}\|^2\ge0$，因此 $\mathbf X^\top\mathbf X\succeq0$；它严格正定当且仅当 $\mathbf{X}$ 列满秩（使 $\mathbf{X}\mathbf{x}=\mathbf 0$ 必有 $\mathbf{x}=\mathbf 0$）。中心化数据的样本协方差是 Gram 矩阵除以样本数，因此恒半正定。

<!--en:0919117f-->
* **正定 Hessian 保证严格局部极小值**。设 $f$ 二阶连续可微且 $\nabla f(\mathbf x^*)=\mathbf 0$，其 Hessian $\nabla^2 f(\mathbf x^*)$（二阶偏导数构成的对称矩阵）正定。对任意小步长 $\boldsymbol\delta$，二阶泰勒展开（:numref:`subsec_mdl-second-order-taylor`）为 $f(\mathbf x^*+\boldsymbol\delta)=f(\mathbf x^*)+\tfrac12\boldsymbol\delta^\top\nabla^2 f(\mathbf x^*)\boldsymbol\delta+o(\|\boldsymbol\delta\|^2)$。由 :eqref:`eq_mdl-quadform`，二次项至少为 $\tfrac12\lambda_{\min}\|\boldsymbol\delta\|^2>0$，因此 $\mathbf x^*$ 是严格局部极小值点。注意这是充分而非必要条件：$f(x)=x^4$ 在 $0$ 处有严格极小值，尽管该处二阶导数为 $0$。

<!--en:c565d01d-->
正定性还有一种快速算法检验——*Cholesky 分解*：$\mathbf{A}\succ0$ 当且仅当存在对角元全正的下三角矩阵 $\mathbf{L}$ 使 $\mathbf{A}=\mathbf{L}\mathbf{L}^\top$。其中一个方向立即可见：此类 $\mathbf{L}$ 可逆，因此对所有非零 $\mathbf{x}$ 有 $\mathbf{x}^\top\mathbf{A}\mathbf{x}=\|\mathbf{L}^\top\mathbf{x}\|^2>0$。尝试执行 Cholesky 分解是数值上检验正定性的标准方法，开销远低于求全部特征值。顺带收获是，同一个因子 $\mathbf{L}$ 可将独立标准高斯样本 $\mathbf z$ 变换为协方差为 $\mathbf L\mathbf L^\top=\mathbf A$ 的样本 $\mathbf L\mathbf z$。

<!--en:11c70960-->
几何上，特征值的符号决定了曲面 $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 的形态（:numref:`fig_mdl-la-psd`）：全正时呈碗状，含零特征值时沿对应方向呈平坦槽状，正负混合时呈鞍状。

<!--en:0c0093ad-->
![三个对角矩阵的二次型曲面 $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 形态由特征值符号决定：全 $\lambda_i>0$ 呈碗状（正定），某一 $\lambda_i=0$ 呈槽状（半正定），符号混合呈鞍状（不定）。](../img/mdl-la-psd.svg)

<!--en:25f08722-->
Gram 矩阵的秩条件可直接从特征值看出。下方对比两列线性无关的高瘦矩阵 $\mathbf{X}$（其 $\mathbf X^\top\mathbf X$ 应正定）与第二列为第一列两倍的矩阵（应给出含零特征值的半正定矩阵）。

<!--en:c1ef47ea-->
满秩情形下两个特征值严格为正；相关情形下其一归零——二次型沿 $(2,-1)$ 方向归零，那正是 $\mathbf X$ 映至零的方向。

<!--en:9b214841-->
### Rayleigh 商

<!--en:9880eb1d-->
恒等式（:eqref:`eq_mdl-quadform`）不仅能检验符号，还将最大与最小特征值转化为优化问题的解。对对称矩阵 $\mathbf{A}$，定义 *Rayleigh 商*：

<!--en:e0393cc2-->
它度量单位平方长度上的二次型，每当 $\mathbf{x}$ 为特征向量时，$R(\mathbf{x})$ 等于其对应特征值。本小节全程按带符号大小排列特征值 $\lambda_1\ge\cdots\ge\lambda_n$，而非按模长排列。

<!--en:b3fc5281-->
**命题**（Rayleigh）。*对特征值为 $\lambda_1\ge\cdots\ge\lambda_n$ 的对称矩阵 $\mathbf{A}$，*

<!--en:5bc1af9b-->
*最大值与最小值分别在对应的特征向量处取得。*

<!--en:0b420877-->
**证明**。缩放 $\mathbf{x}$ 不改变 $R(\mathbf{x})$，因此只需考察单位向量。令 $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ 保持范数不变（$\|\mathbf y\|=\|\mathbf x\|=1$），将 :eqref:`eq_mdl-quadform` 化为 $R(\mathbf x)=\sum_i\lambda_i y_i^2$。这是以和为 $1$ 的非负权重 $y_i^2$ 对特征值取的加权平均。任何平均都介于最小与最大值之间，因此 $\lambda_n\le R(\mathbf x)\le\lambda_1$；将全部权重置于单坐标 $\mathbf x=\mathbf v_1$ 或 $\mathbf x=\mathbf v_n$ 处即取到两端极值。$\blacksquare$

<!--en:34f6061a-->
对贯穿对称矩阵 $\mathbf S$，这表明 $R(\mathbf x)$ 取值遍及 $[1,3]$，在 $45^\circ$ 特征向量处达峰、在 $135^\circ$ 特征向量处触底。其余所有方向均按各自特征坐标的平方比例混合特征值 $1$ 与 $3$。

<!--en:9fcb735f-->
在子空间上取极大值还能复原所有中间特征值：*Courant–Fischer 定理*指出 $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$，即跨所有 $j$ 维子空间 $U$ 所能保证的最高 Rayleigh 商下限（练习 :exref:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`d 将引导你完成证明）。

<!--en:77548198-->
极值特征值的两项应用贯穿全书。第一，对任意矩阵 $\mathbf A$，$\mathbf A^\top\mathbf A$ 的最大 Rayleigh 商是 $\max_{\mathbf x\neq\mathbf 0}\|\mathbf A\mathbf x\|^2/\|\mathbf x\|^2$，即 $\mathbf A$ 能将向量拉伸的最大倍数的平方。第二，考虑在 $\mathbf A\succ0$ 的凸二次函数 $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf A\mathbf x$ 上执行梯度下降，更新式为 $\mathbf x\leftarrow(\mathbf I-\eta\mathbf A)\mathbf x$。由 :eqref:`eq_mdl-eig-power-expansion`，每个特征坐标每步乘以 $1-\eta\lambda_i$，因此从任意起点收敛当且仅当对所有 $i$ 有 $|1-\eta\lambda_i|<1$，即 $0<\eta<2/\lambda_{\max}$。最大特征值由此为步长设下上限（它正是 :numref:`sec_mdl-gradient-based-optimization` 中的光滑常数 $L$），而对 $\eta\le1/\lambda_{\max}$，最小特征值决定了最慢收缩率 $1-\eta\lambda_{\min}$。两者之比 $\lambda_{\max}/\lambda_{\min}$ 即 $\mathbf A$ 的条件数，:numref:`subsec_mdl-condition-number` 将其推广至任意矩阵。

<!--en:5f778ebe-->
### 样本协方差与 Marchenko–Pastur 定律

<!--en:1a59b3bd-->
我们在高维数据中寻找结构时，常检视样本协方差矩阵的最大特征值。但要判断哪些特征值才算真正大，必须先有基准线：当数据毫无结构时，特征值长什么样？设从 $d$ 维纯噪声中抽取 $n$ 个样本，各坐标独立、均值 $0$、方差 $1$（真实协方差为 $\mathbf I$），堆叠为 $\mathbf X\in\mathbb R^{n\times d}$ 的各行。样本协方差 $\mathbf C=\tfrac1n\mathbf X^\top\mathbf X$ 的特征值会聚集在 $1$ 附近吗？对任意单位向量 $\mathbf w$，Rayleigh 商 $\mathbf w^\top\mathbf C\mathbf w$ 是数据投影到 $\mathbf w$ 上的样本方差；因此 $\mathbf C$ 的极值特征值正是方差最大与最小方向上的样本方差——恰是主成分分析解读为结构的量（:numref:`subsec_mdl-pca`）。

<!--en:7d4bb3e7-->
出人意料的是，它们并*不*聚集在 $1$ 附近。令 $d,n\to\infty$ 同时保持*纵横比* $c=d/n\le1$ 固定，则 $\mathbf C$ 的特征值直方图收敛至支集在区间

<!--en:76069afe-->
上的确定性密度，称为 *Marchenko–Pastur 谱体*（bulk）:cite:`Marchenko.Pastur.1967`；只要噪声具有有限四阶矩，极值特征值便精确收敛至区间边缘。当 $c>1$ 时，$\mathbf C$ 的秩至多为 $n<d$，因此在谱体之外至少还有 $d-n$ 个恒为零的特征值。即便每维配四个样本（$c=1/4$），纯噪声特征值仍铺满整个 $[0.25,2.25]$：最喧闹随机方向上的样本方差超过真实方差两倍，而最安静方向上仅剩四分之一。在 $n=4000$、$d=1000$ 处，这一渐近极限已惊人准确。下面实测验证。

<!--en:96dd23cd-->
每次运行，最小与最大特征值都落在预测边缘 $0.25$ 与 $2.25$ 附近百分之几以内。落在该谱体内的任何特征值都与纯噪声无异；唯有明显跃出上边缘的特征值才构成真实结构的证据。练习 :exref:`ex_mdl-eigendecomposition-spiked-covariance` 探讨信号必须多强才能让其特征值逃离谱体。

<!--en:293d28b6-->
本节通篇默认了两件事：我们真能算出矩阵的特征值，且这些特征值既能刻画多步后的渐近行为，也能刻画寥寥数步后的短期行为。对大型矩阵与远离对称的矩阵而言，这两条假设都不安全，:numref:`sec_mdl-spectra-in-practice` 将逐一剖析。

<!--en:30ac03ff-->
## 小结

<!--en:fbf997b0-->
在特征向量坐标下，可对角化矩阵表现为一组标量，$\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$，这解释了马尔可夫链、深度线性网络与二次目标梯度下降中的重复矩阵乘法。完备特征基在 $\mathbb C$ 上存在当且仅当每个特征值的几何重数等于代数重数；否则 Jordan 块会引入关于 $k$ 的多项式因子并可能引起瞬态增长，而复共轭特征对对应不变平面内的旋转与缩放。实对称矩阵同时避开这两类陷阱：它们恒有实特征值与标准正交特征基。其二次型化为加权平方和，使特征值符号直接决定正定性，且极值特征值正是 Rayleigh 商的极值。最后，纯噪声样本协方差的特征值铺满 Marchenko–Pastur 区间，因此唯有高出谱体上边缘的特征值才标志着真实结构。

<!--en:2294243a-->
## 练习

<!--en:bd59a684-->
1. **迹、行列式与定性**。恒等式（:eqref:`eq_mdl-det-eig`）与 :eqref:`eq_mdl-tr-eig` 借由和与积唯一确定 $2\times2$ 矩阵的两个特征值。
    1. 不构造特征多项式，仅由迹与行列式求出 $\left(\begin{smallmatrix}4&1\\1&4\end{smallmatrix}\right)$ 的特征值，再求其特征向量。对迹为 $5/4$、行列式为 $1/4$ 的冲浪者矩阵 $\mathbf P$ 重复上述步骤。
    1. 证明 $2\times2$ 对称矩阵正定当且仅当其迹与行列式皆为正。刻画半正定性需要迹与行列式满足什么符号条件？
    1. 矩阵 $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$、$\left(\begin{smallmatrix}1&2\\2&1\end{smallmatrix}\right)$ 与 $\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$ 分别是二次函数 $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 在临界点 $\mathbf{0}$ 处的 Hessian。利用（b）判定每个 $f$ 的原点是严格极小值点、非严格极小值点还是鞍点；对鞍点给出一条使 $f$ 下降的方向。
    1. 证明 $\left(\begin{smallmatrix}a&b\\b&c\end{smallmatrix}\right)$ 的 Cholesky 因子 $\mathbf{L}$ 的对角元为 $\sqrt a$ 与 $\sqrt{(ac-b^2)/a}$。为何存在正对角 Cholesky 因子的条件与（b）中的判据完全一致？
   :exlabel:`ex_mdl-eigendecomposition-trace-determinant`

<!--en:3db8ce94-->
1. **秩与零特征值**。本节表明可对角化矩阵的秩等于计入重数的非零特征值个数。
    1. 求 $\mathbf{N}=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ 的秩与特征值。可对角化矩阵论证中的哪一步对 $\mathbf{N}$ 失效？
    1. 记 $g_0$ 为 $n\times n$ 矩阵 $\mathbf{A}$ 的特征值 $0$ 的几何重数（若 $0$ 不是特征值则 $g_0=0$）。证明对任意方阵均有 $\operatorname{rank}\mathbf{A}=n-g_0$，并推出矩阵的秩至少等于计入代数重数的非零特征值个数，等号成立当且仅当特征值 $0$ 不亏损。
    1. 矩阵的*奇异值*定义为半正定矩阵 $\mathbf A^\top\mathbf A$ 特征值的平方根 $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$。求 $\mathbf{N}$ 以及 :numref:`subsec_mdl-jordan` 中 Jordan 块 $\mathbf{J}_m(0)$ 的奇异值，并比较非零奇异值个数、秩与非零特征值个数。
   :exlabel:`ex_mdl-eigendecomposition-rank-zero-eigenvalues`

<!--en:5aa1e4c1-->
1. **中心化矩阵**。设 $\mathbf{1}\in\mathbb{R}^n$ 为全 1 向量，令 $\mathbf{H}=\mathbf{I}-\tfrac1n\mathbf{1}\mathbf{1}^\top$。
    1. 将 $\mathbf{x}^\top(n\mathbf{I}-\mathbf{1}\mathbf{1}^\top)\mathbf{x}$ 写作差值 $x_i-x_j$ 的平方和，证明 $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ 半正定，再求出 $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ 的全部特征值与特征向量。
    1. 证明 $\mathbf{H}$ 对称且 $\mathbf{H}^2=\mathbf{H}$，并由（a）推出其特征值与秩。
    1. 设 $\mathbf{X}\in\mathbb{R}^{n\times d}$ 的各行为 $n$ 个样本。每行减去样本均值得到 $\mathbf{H}\mathbf{X}$，于是样本协方差为 $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{H}\mathbf{X}$。证明 $\mathbf{C}\succeq0$ 且 $\operatorname{rank}\mathbf{C}\le n-1$。由 $256$ 个样本构成的小批量算出的 $512$ 维嵌入样本协方差至少有多少个零特征值？这对应于 :numref:`subsec_mdl-sample-covariance-mp` 中的 $c=d/n>1$ 情形，它排除了对 $\mathbf{C}$ 执行哪些运算？

   *改编自 Gilbert Strang，[MIT 18.065 Problem Sets](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/cd4c57b7e61b8ca9fdd3511a30aca052_MIT18_065S18PSets.pdf)，第 13 讲习题第 4 题。*
   :exlabel:`ex_mdl-eigendecomposition-centering-matrix`

<!--en:be95b9c1-->
1. [code] **计算特征值的精度**。● `np.linalg.eigvals` 背后的算法是后向稳定的：它返回扰动矩阵 $\mathbf{A}+\mathbf{E}$ 的精确特征值，其中 $\|\mathbf{E}\|_2$ 为 $\epsilon_{\textrm{mach}}\|\mathbf{A}\|_2$ 量级，双精度下 $\epsilon_{\textrm{mach}}\approx2.2\times10^{-16}$ :cite:`Golub.Van-Loan.1996`。微小扰动可能使亏损特征值移动 $\varepsilon$ 的分数次幂。
    1. 设 $\mathbf{e}_1,\ldots,\mathbf{e}_m$ 为标准基向量。证明将 $\varepsilon$ 置于 Jordan 块左下角所得矩阵 $\mathbf{J}_m(\lambda)+\varepsilon\,\mathbf{e}_m\mathbf{e}_1^\top$ 的特征值为 $\lambda+\varepsilon^{1/m}\omega$，其中 $\omega$ 遍取 $m$ 次单位根。
    1. 对 $m=1,\ldots,4$，取高斯矩阵 QR 分解的正交因子 $\mathbf{Q}$ 构造 $\mathbf{Q}\mathbf{J}_m(2)\mathbf{Q}^\top$，记录 $20$ 次随机抽样中计算特征值 $\hat\lambda_i$ 的 $\max_i|\hat\lambda_i-2|$ 中位数，并与 $\epsilon_{\textrm{mach}}^{1/m}$ 对比。对对称矩阵 $\mathbf{Q}(2\mathbf{I})\mathbf{Q}^\top$ 重复上述实验。
    1. 设 $\mathbf{A}$ 与 $\mathbf{E}$ 对称。利用 :numref:`subsec_mdl-rayleigh` 的 Rayleigh 命题证明 $\lambda_{\max}(\mathbf{A}+\mathbf{E})\le\lambda_{\max}(\mathbf{A})+\|\mathbf{E}\|_2$ 且 $\lambda_{\min}(\mathbf{A}+\mathbf{E})\ge\lambda_{\min}(\mathbf{A})-\|\mathbf{E}\|_2$。这如何解释（b）中的对称矩阵结果？
    1. 证明对称矩阵 $\mathbf A$（$\lambda_1\ge\cdots\ge\lambda_n$）的 Courant–Fischer 定理 $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$。证上界时，将 $U$ 与维数为 $n-j+1$ 的 $\operatorname{span}(\mathbf v_j,\ldots,\mathbf v_n)$ 求交，其交至少是一条直线；证下界时取 $U=\operatorname{span}(\mathbf v_1,\ldots,\mathbf v_j)$。由此推出对所有 $j$ 成立的 Weyl 不等式 $|\lambda_j(\mathbf A+\mathbf E)-\lambda_j(\mathbf A)|\le\|\mathbf E\|_2$，将（c）推广至全部特征值。
   :exlabel:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`

<!--en:cb98fd12-->
1. [code] **跃出谱体的尖峰**。● :numref:`subsec_mdl-sample-covariance-mp` 将 Marchenko–Pastur 谱体视作纯噪声特征值的范围。假设数据包含一个真实方向：$n$ 个样本的各坐标为独立高斯变量，除第一坐标方差为 $1+\beta$ 外其余方差均为 $1$。当 $n\to\infty$ 且 $c=d/n$ 固定时，:citet:`Baik.Silverstein.2006` 证明 $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{X}$ 的最大特征值收敛至

   $$
   \lambda_{\max}\to\begin{cases}(1+\sqrt c)^2, & \beta\le\sqrt c,\\
   (1+\beta)\left(1+c/\beta\right), & \beta>\sqrt c.\end{cases}
   $$

    1. 对 $n=2000$、$d=500$，计算 $\beta\in\{0,0.3,0.5,0.7,1,2\}$ 时 $\mathbf{C}$ 的最大特征值（取五次抽样平均），并与理论预测对比。
    1. 固定 $d=500$ 与 $\beta=0.4$。用公式求出最大特征值脱离谱体所需的样本量 $n$ 阈值。接着将样本量依次增至 $n\in\{500,1000,2000,4000,8000\}$，比较最大特征值与谱体边缘、理论预测以及同 $n$ 下 $\beta=0$ 时的最大特征值。为何在 $n=4000$ 处仍难以看出分离？
    1. 若实践者只保留特征值超过谱体边缘的主成分，在 $c=1/4$ 时某方向的方差必须多大才会被保留？要检测出一个方差仅比其余方向高 $10\%$ 的方向，每维需要多少个样本？
   :exlabel:`ex_mdl-eigendecomposition-spiked-covariance`

<!--en:74216e99-->
[讨论](https://d2l.discourse.group/t/411)

<!--en:91071da4-->
[讨论](https://d2l.discourse.group/t/1086)

<!--en:d25e7816-->
[讨论](https://d2l.discourse.group/t/1087)

<!--en:d25e7816-2-->
[讨论](https://d2l.discourse.group/t/1087)

<!--en:0ad021f7-->
特征分解<br>**特征向量 · 对角化与矩阵幂 · 亏损与复谱 · 谱定理 · 二次型**

<!--en:07e092c7-->
::: {.slide title="重复施加矩阵：P⁵⁰ 落向何方？"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:51515f10-->
- **机器学习中的迭代线性映射**：深度线性网络施加 $\mathbf{W}^{50}\mathbf{x}$，二次目标上的梯度下降以 $(\mathbf{I} - \eta\mathbf{H})^k$ 更新误差，马尔可夫链迭代转移矩阵 $\mathbf{p}_{k+1} = \mathbf{P}\mathbf{p}_k$。

<!--en:b931c8b8-->
- **两页随机冲浪者**：从页面 1 出发以各 $1/2$ 概率留在页面 1 或去页面 2；从页面 2 以 $1/4$ 回到 1 或以 $3/4$ 停留：
  $$\mathbf{P} = \begin{bmatrix}1/2 & 1/4 \\ 1/2 & 3/4\end{bmatrix}$$

<!--en:a5bc4ceb-->
- **迅速收敛**：从 $\mathbf{p}_0 = (1, 0)$ 出发，迭代依次为 $(0.5, 0.5)$ $\to$ $(0.375, 0.625)$ $\to$ $(0.344, 0.656)$。特征向量同时解释极限与精确收敛速率。

<!--en:d1b9821f-->
::: {.slide title="特征向量：矩阵仅作拉伸的方向"}

<!--en:55623f5d-->
[核心定义]{.kicker}

<!--en:16d1c86a-->
- **特征对**（$\mathbf{v} \neq \mathbf{0}$）：称非零向量 $\mathbf{v}$ 为 $\mathbf{A}$ 的*特征向量*、$\lambda$ 为*特征值*，若 $\mathbf{A}$ 对 $\mathbf{v}$ 的作用仅为纯标量乘法：
  $$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$$

<!--en:5700a82a-->
- **冲浪者矩阵的特征对**：$\mathbf{P}(1, 2) = 1\cdot(1, 2)$（平稳方向，$\lambda_1 = 1$）与 $\mathbf{P}(1, -1) = \tfrac{1}{4}(1, -1)$（衰减误差方向，$\lambda_2 = 1/4$）。

<!--en:66b1f7ef-->
- **不旋转方向对比最大拉伸轴**：特征向量标示*不发生旋转*的方向；对对称矩阵它们与单位圆像的椭圆主轴对齐，对一般矩阵则未必。

<!--en:fc67d781-->
::: {.slide title="通过 det(A − λI) = 0 求特征值"}

<!--en:a7d96a6e-->
[特征多项式]{.kicker}

<!--en:9220199f-->
- **奇异性条件**：将 $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ 改写为 $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$ 可见，存在非零特征向量 $\mathbf{v}$ 当且仅当 $\mathbf{A} - \lambda\mathbf{I}$ 奇异：
  $$p(\lambda) = \det(\mathbf{A} - \lambda\mathbf{I}) = 0$$

<!--en:9ed3f91b-->
- **$2 \times 2$ 冲浪者算例**：$\det(\mathbf{P} - \lambda\mathbf{I}) = (\tfrac{1}{2}-\lambda)(\tfrac{3}{4}-\lambda) - \tfrac{1}{8} = \lambda^2 - \tfrac{5}{4}\lambda + \tfrac{1}{4} = (\lambda - 1)(\lambda - \tfrac{1}{4})$，根为 $\lambda_1 = 1$ 与 $\lambda_2 = 1/4$。

<!--en:7a873051-->
- **求解特征子空间**：将 $\lambda_1 = 1$ 代入 $(\mathbf{P} - \mathbf{I})\mathbf{v} = \mathbf{0}$ 得 $-\tfrac{1}{2}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_1 = (1, 2)$；代入 $\lambda_2 = 1/4$ 得 $\tfrac{1}{4}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_2 = (1, -1)$。

<!--en:5c8470bc-->
::: {.slide title="数值库在实践中如何计算特征值"}

<!--en:6b28b2b8-->
[数值特征值求解器]{.kicker}

<!--en:dc9d14ac-->
- **绝不直接求解 $p(\lambda) = 0$**：$n \ge 5$ 时无一般根式解，且多项式根对系数舍入极其敏感。

<!--en:827cdce7-->
- **迭代正交相似**（QR / Schur）：求解器通过 $\mathbf{A}_{k+1} = \mathbf{Q}_k^\top\mathbf{A}_k\mathbf{Q}_k$ 在保持特征值不变的同时将非对角元驱向零。

<!--en:b023b24c-->
- **三角读出**：化为上三角后，$\det(\mathbf{U} - \lambda\mathbf{I}) = \prod_i (u_{ii} - \lambda)$ 直接在对角线上展示全部特征值。

<!--en:91f67ff8-->
::: {.slide title="对角化将矩阵幂化为标量幂"}

<!--en:68039e91-->
[对角化]{.kicker}

<!--en:75bae96a-->
- **特征基分解**（$\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$）：将 $n$ 个线性无关特征向量堆叠为 $\mathbf{V}$ 得 $\mathbf{A}\mathbf{V} = \mathbf{V}\boldsymbol{\Lambda}$。

<!--en:b4aabba2-->
- **幂的逐项抵消**：$\mathbf{A}^k = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}$ 中内侧 $\mathbf{V}^{-1}\mathbf{V} = \mathbf{I}$ 抵消，因此 $\mathbf{A}^k\mathbf{x} = \sum_{i=1}^n c_i\lambda_i^k\mathbf{v}_i$（$\mathbf{c} = \mathbf{V}^{-1}\mathbf{x}$）。

<!--en:c67927b8-->
- **冲浪者闭式解**：$\mathbf{p}_k = \tfrac{1}{3}(1, 2) + \tfrac{2}{3}(\tfrac{1}{4})^k(1, -1) \to (1/3, 2/3)$，每次点击误差除以 $4$。

<!--en:dd43fd2c-->
::: {.slide title="验证闭式特征展开"}

<!--en:5efedb90-->
[代码中的对角化]{.kicker}

<!--en:4b09123a-->
五十次矩阵乘法 $\mathbf{P}^{50}\mathbf{p}_0$ 与标量幂公式 $\sum_i c_i \lambda_i^{50}\mathbf{v}_i$ 吻合至机器精度，相邻误差每步除以 $4$：

<!--en:e940118e-->
**一般矩阵函数**：同一特征基构造定义了矩阵逆 $\mathbf{A}^{-1} = \mathbf{V}\boldsymbol{\Lambda}^{-1}\mathbf{V}^{-1}$（所有 $\lambda_i \neq 0$ 时）以及连续时间微分方程 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ 的矩阵指数 $e^{\mathbf{A}t} = \mathbf{V}e^{\boldsymbol{\Lambda}t}\mathbf{V}^{-1}$。

<!--en:e9430aeb-->
::: {.slide title="相似不变量：迹与行列式"}

<!--en:4aaadf4b-->
[相似性与不变量]{.kicker}

<!--en:df7b6c5b-->
- **基无关性**：相似矩阵 $\mathbf{A}' = \mathbf{B}\mathbf{A}\mathbf{B}^{-1}$ 共享完全相同的特征多项式 $\det(\mathbf{A} - \lambda\mathbf{I}) = \prod_{i=1}^n (\lambda_i - \lambda)$。

<!--en:a9366444-->
- **迹与行列式恒等式**：$\operatorname{tr}\mathbf{A} = \sum_{i=1}^n \lambda_i$ 与 $\det\mathbf{A} = \prod_{i=1}^n \lambda_i$ 对任意方阵均成立。

<!--en:4ec40e25-->
- **$2 \times 2$ 捷径**：$p(\lambda) = \lambda^2 - (\operatorname{tr}\mathbf{A})\lambda + \det\mathbf{A} = 0$。

<!--en:57c0eb7c-->
::: {.slide title="互异特征值保证线性无关"}

<!--en:9852fda4-->
[重数与可对角化性]{.kicker}

<!--en:7aac4cfe-->
- **互异特征值 $\implies$ 线性无关特征向量**：通过施加 $\mathbf{A} - \lambda_m\mathbf{I}$ 的极小相关证明表明，$n$ 个互异特征值必可对角化 $\mathbf{A}$。

<!--en:76573358-->
- **重数界**（$1 \le g(\lambda) \le a(\lambda)$）：几何重数 $g(\lambda) = \dim\ker(\mathbf{A} - \lambda\mathbf{I})$ 永不超过根重数 $a(\lambda)$。

<!--en:989bd8ce-->
- **可对角化判据**：$\mathbf{A}$ 在 $\mathbb{C}$ 上可对角化当且仅当对每个特征值 $\lambda$ 有 $g(\lambda) = a(\lambda)$。

<!--en:6da75ed7-->
::: {.slide title="亏损矩阵：错切缺乏特征基"}

<!--en:230650df-->
[当对角化失效时]{.kicker}

<!--en:4f08bac6-->
- **重根**（$\lambda = 1$ 两次）：对水平错切 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$，$\det(\mathbf{T} - \lambda\mathbf{I}) = (1 - \lambda)^2 = 0$，代数重数 $a(1) = 2$。

<!--en:78bf7c71-->
- **单一特征方向**（$g(1) = 1$）：解 $(\mathbf{T} - \mathbf{I})\mathbf{v} = \left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf{v} = \mathbf{0}$ 迫使 $v_2 = 0$，仅剩水平轴 $\operatorname{span}\{(1, 0)\}$。

<!--en:d8a2e493-->
- **幂下的线性漂移**：因 $g(1) < a(1)$，$\mathbf{T}$ 是*亏损*的；尽管 $\lambda = 1$，其幂 $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ 随 $k$ 线性增长。

<!--en:227feb56-->
::: {.slide title="Jordan 块给 λᵏ 乘上关于 k 的多项式"}

<!--en:0f2d91f9-->
[Jordan 标准形]{.kicker}

<!--en:abd93422-->
- **Jordan 块**（$\mathbf{J}_m(\lambda) = \lambda\mathbf{I} + \mathbf{N}$）：幂零移位 $\mathbf{N}^m = \mathbf{0}$ 给出 $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$。

<!--en:cd5fe572-->
- **瞬态放大**：在 $\lambda = 0.99$ 处，$k(0.99)^{k-1}$ 先在 $k = 100$ 攀升至 $37.0$ 再衰减。

<!--en:123cc1fe-->
::: {.slide title="Jordan 块给 λᵏ 乘上关于 k 的多项式（续）"}

<!--en:0f2d91f9-2-->
[Jordan 标准形]{.kicker}

<!--en:b8d52b9d-->
::: {.slide title="复特征值编码旋转加缩放"}

<!--en:7a8e3bc2-->
[实矩阵中的复谱]{.kicker}

<!--en:98e9804b-->
- **实不变平面**：将 $\mathbf{A}(\mathbf{u} + i\mathbf{v}) = (a + ib)(\mathbf{u} + i\mathbf{v})$ 拆为实部与虚部，在基 $\mathbf{B} = [\mathbf{v}\;\;\mathbf{u}]$ 下得 $\mathbf{B}^{-1}\mathbf{A}\mathbf{B} = r\mathbf{R}_\theta$。

<!--en:7ad9bf2b-->
- **模长与辐角**：按 $r = \sqrt{a^2 + b^2}$ 缩放并旋转 $\theta = \arg(a + ib)$。

<!--en:c1f34002-->
- **贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$**：$\lambda = 2 \pm i = \sqrt{5}\,e^{\pm i\,26.6^\circ}$。

<!--en:1da9503e-->
::: {.slide title="贯穿矩阵 A 的椭圆螺旋"}

<!--en:241031c3-->
[代码中的复谱]{.kicker}

<!--en:001bb5f3-->
提取复特征向量的实部与虚部将 $\mathbf{A}$ 化为精确分块 $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$，而在标准坐标下每步范数比并不均匀：

<!--en:a23ab865-->
::: {.slide title="贯穿矩阵 A 的椭圆螺旋（续）"}

<!--en:241031c3-2-->
[代码中的复谱]{.kicker}

<!--en:23094045-->
**为何每步比值在 $1.4$ 与 $3.5$ 间摆动**：旋转–缩放仅在非正交基 $(\mathbf{v}, \mathbf{u})$ 下均匀；在标准坐标中，迭代点沿倾斜椭圆螺旋，其几何平均增长率收敛至 $\sqrt{5} \approx 2.236$。

<!--en:ae095b18-->
::: {.slide title="实方阵的三种基本行为"}

<!--en:52fed4ce-->
[实 Jordan 标准形综合]{.kicker}

<!--en:a5f7d86b-->
- **1. 互异实特征值**：沿实轴的纯指数缩放 $\lambda_i^k$（冲浪者 $\mathbf{P}$、对称矩阵 $\mathbf{S}$）。

<!--en:8d9b3577-->
- **2. 亏损 Jordan 块**：多项式乘指数 $k\lambda^{k-1}$ 的漂移或瞬态增长（错切 $\mathbf{T}$、$\mathbf{J}_2(0.99)$）。

<!--en:366a9ee5-->
- **3. 复共轭特征对**：在二维不变平面内的旋转–缩放 $r^k\mathbf{R}_{k\theta}$（贯穿矩阵 $\mathbf{A}$）。

<!--en:31c29a8e-->
::: {.slide title="实对称矩阵的谱定理"}

<!--en:c572779f-->
[对称矩阵]{.kicker}

<!--en:934f22cc-->
- **谱定理**（$\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$）：实特征值 $\boldsymbol{\Lambda}$ 与标准正交特征向量 $\mathbf{V}^\top\mathbf{V} = \mathbf{I}$。

<!--en:2831ea0a-->
- **第（i）部分——实特征值 $\lambda$**：$\lambda\|\mathbf{v}\|^2 = \mathbf{v}^*\mathbf{A}\mathbf{v} = \bar{\lambda}\|\mathbf{v}\|^2 \implies \lambda \in \mathbb{R}$。

<!--en:c65b9c45-->
- **第（ii）部分——正交特征向量 $\mathbf{v}_i$**：对 $\lambda \neq \mu$，有 $(\lambda - \mu)\mathbf{u}^\top\mathbf{v} = 0 \implies \mathbf{u} \perp \mathbf{v}$。

<!--en:15632d1d-->
::: {.slide title="谱定理的归纳证明与几何意义"}

<!--en:c572779f-2-->
[对称矩阵]{.kicker}

<!--en:061efea5-->
- **第（iii）部分的证明——对正交补归纳**：给定 $\mathbf{A}$ 的单位特征向量 $\mathbf{v}_1$，对称性保持 $(n-1)$ 维子空间 $U = \mathbf{v}_1^\perp$ 不变，因为 $\mathbf{x} \perp \mathbf{v}_1 \implies (\mathbf{A}\mathbf{x})^\top\mathbf{v}_1 = \mathbf{x}^\top(\mathbf{A}\mathbf{v}_1) = \lambda_1(\mathbf{x}^\top\mathbf{v}_1) = 0$。

<!--en:dc98e144-->
- **限制到 $U$**：选取 $U$ 的标准正交基 $\mathbf{Q} \in \mathbb{R}^{n \times (n-1)}$ 得到更小的 $(n-1) \times (n-1)$ 对称矩阵 $\mathbf{C} = \mathbf{Q}^\top\mathbf{A}\mathbf{Q}$，其标准正交特征基补全 $\mathbf{V} = [\mathbf{v}_1\;\;\mathbf{Q}\mathbf{V}']$。

<!--en:3a880094-->
- **旋转–缩放–转回几何**：因 $\mathbf{V}^{-1} = \mathbf{V}^\top$，施加对称矩阵 $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ 只是将标准正交特征轴旋转对齐标准轴（$\mathbf{V}^\top$）、沿各轴拉伸 $\lambda_i$ 倍（$\boldsymbol{\Lambda}$），再旋转回去（$\mathbf{V}$）。

<!--en:de6b2b71-->
- **对称算例 $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$**：单位特征向量 $(1, 1)/\sqrt{2}$（$\lambda_1 = 3$）与 $(1, -1)/\sqrt{2}$（$\lambda_2 = 1$）相互正交，直接与输出椭圆的半轴对齐。

<!--en:328c3b8e-->
::: {.slide title="二次型与正定性"}

<!--en:12555027-->
[二次型]{.kicker}

<!--en:38094e0a-->
- **特征坐标下的平方和**：代入 $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ 与 $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ 可将任意对称二次型解耦：
  $$\mathbf{x}^\top\mathbf{A}\mathbf{x} = \mathbf{y}^\top\boldsymbol{\Lambda}\mathbf{y} = \sum_{i=1}^n \lambda_i\,y_i^2 = \sum_{i=1}^n \lambda_i (\mathbf{v}_i^\top\mathbf{x})^2$$

<!--en:472b6319-->
- **由特征值符号判定定性**：
  - *正定*（$\mathbf{A} \succ 0$，碗状）：$\mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$ 对所有 $\mathbf{x} \neq \mathbf{0} \iff$ 所有 $\lambda_i > 0$。
  - *半正定*（$\mathbf{A} \succeq 0$，槽状）：$\mathbf{x}^\top\mathbf{A}\mathbf{x} \ge 0$ 对所有 $\mathbf{x} \iff$ 所有 $\lambda_i \ge 0$。
  - *不定*（鞍状）：特征值 $\lambda_i$ 正负混合。

<!--en:bb2fce15-->
::: {.slide title="Gram 矩阵、Hessian 与 Cholesky 检验"}

<!--en:1e9896d3-->
[机器学习中的正定性]{.kicker}

<!--en:1337be84-->
- **正定与半正定矩阵在深度学习中的现身处**：
  - *Gram 与协方差矩阵*：对任意 $\mathbf{X}$，$\mathbf{x}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{x} = \|\mathbf{X}\mathbf{x}\|^2 \ge 0$，因此 $\mathbf{X}^\top\mathbf{X} \succeq 0$，且 $\mathbf{X}^\top\mathbf{X} \succ 0 \iff \mathbf{X}$ 列满秩。
  - *严格局部极小值*：在临界点 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ 处，正定 Hessian $\nabla^2 f(\mathbf{x}^\star) \succ 0$ 将二阶泰勒项下界为 $\tfrac{1}{2}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$。
  - *Cholesky 分解*（$\mathbf{A} = \mathbf{L}\mathbf{L}^\top$）：检验是否存在对角元全正的下三角因子 $\mathbf{L}$ 是判定 $\mathbf{A} \succ 0$ 最快的数值方法，且可生成相关高斯样本 $\mathbf{L}\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{A})$。

<!--en:ba99387b-->
::: {.slide title="Rayleigh 商界定二次拉伸"}

<!--en:d2aaf5d0-->
[变分刻画]{.kicker}

<!--en:89916bcc-->
- **特征值的凸平均**：对单位向量 $\mathbf{x}$（$\mathbf{y} = \mathbf{V}^\top\mathbf{x}$），$R(\mathbf{x}) = \frac{\mathbf{x}^\top\mathbf{A}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}} = \sum_{i=1}^n \lambda_i y_i^2 \in [\lambda_{\min}, \lambda_{\max}]$。

<!--en:16caa032-->
- **最大拉伸**：在 $\mathbf{A}^\top\mathbf{A}$ 上，$\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|^2 = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) = \|\mathbf{A}\|_2^2$。

<!--en:5a86c1fe-->
- **梯度下降步长上限**：在 $\tfrac{1}{2}\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上，$|1 - \eta\lambda_i| < 1$ 要求 $0 < \eta < 2/\lambda_{\max}$。

<!--en:8604b65e-->
::: {.slide title="样本协方差噪声：Marchenko–Pastur 定律"}

<!--en:05948379-->
[高维统计]{.kicker}

<!--en:23b0ae88-->
- **Marchenko–Pastur 谱体**：对 $\mathbb{R}^d$ 中的 $n$ 个纯噪声样本（$c = d/n$），$\mathbf{C} = \tfrac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的特征值散布于 $[(1 - \sqrt{c})^2, (1 + \sqrt{c})^2]$（$c = 1/4$ 时为 $[0.25, 2.25]$）。

<!--en:96172acd-->
- **信号检测**：唯有跃出 $(1 + \sqrt{c})^2$ 之上的特征值才反映真实数据结构。

<!--en:ccc614e8-->
::: {.slide title="概念自测：特征值、幂与定性"}

<!--en:26a317d8-->
[概念自测]{.kicker}

<!--en:097cb772-->
1. **由迹与行列式求特征值**：某 $2 \times 2$ 矩阵满足 $\operatorname{tr}\mathbf{A} = 8$ 且 $\det\mathbf{A} = 15$。它的特征值是什么？

<!--en:2ec0b02b-->
2. **检验正定性的两种方式**：不求 $p(\lambda)$ 的根，给出两个独立证明说明 $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 严格正定。

<!--en:0e8baef2-->
3. **$d > n$ 时的秩亏**：若由 $n = 256$ 个中心化嵌入构成的小批量计算 $512 \times 512$ 样本协方差矩阵 $\mathbf{C}$，$\mathbf{C}$ 至少有多少个零特征值？

<!--en:349c6fac-->
**答案**：
**1**. 方程 $\lambda^2 - 8\lambda + 15 = (\lambda - 3)(\lambda - 5) = 0$ 的根，即 $\lambda_1 = 5$ 与 $\lambda_2 = 3$。
**2**. （i）$\operatorname{tr}\mathbf{S} = 4 > 0$ 且 $\det\mathbf{S} = 3 > 0$，因此两个实特征值皆正；（ii）配方得 $\mathbf{x}^\top\mathbf{S}\mathbf{x} = x_1^2 + x_2^2 + (x_1 + x_2)^2 > 0$（对所有 $\mathbf{x} \neq \mathbf{0}$）。
**3**. 将 $256$ 行中心化后秩至多为 $n - 1 = 255$，因此 $\mathbf{C}$ 至少有 $512 - 255 = 257$ 个零特征值，不加正则化无法求逆。

<!--en:b878817b-->
::: {.slide title="小结：特征分解"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:4617f689-->
| 概念 | 数学形式 | 关键性质 / 深度学习作用 |

<!--en:b33c887e-->
| **特征对与特征多项式** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$，$\det(\mathbf{A} - \lambda\mathbf{I}) = 0$ | 按 $\lambda$ 缩放的不变方向；$\operatorname{tr}\mathbf{A} = \sum_i \lambda_i$，$\det\mathbf{A} = \prod_i \lambda_i$ |

<!--en:bbd9fc94-->
| **对角化与矩阵幂** | $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$，$\mathbf{A}^k\mathbf{x} = \sum_i c_i \lambda_i^k \mathbf{v}_i$ | 存在当且仅当对所有 $\lambda$ 有 $g(\lambda) = a(\lambda)$；将 $k$ 步动力学解耦为标量幂 |

<!--en:69f87fcb-->
| **亏损与复谱情形** | $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$，$\lambda = r e^{\pm i\theta}$ | 缺失特征向量导致 $k\lambda^{k-1}$ 瞬态增长；复共轭对在二维平面内旋转缩放 |

<!--en:ce6541e9-->
| **谱定理** | $\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ | 每个实对称矩阵均有实特征值与标准正交特征基（$\mathbf{V}^{-1} = \mathbf{V}^\top$） |

<!--en:4ce070cf-->
| **二次型与 Rayleigh 商** | $\mathbf{x}^\top\mathbf{A}\mathbf{x} = \sum_i \lambda_i y_i^2$，$R(\mathbf{x}) \in [\lambda_{\min}, \lambda_{\max}]$ | $\mathbf{A} \succ 0 \iff$ 全 $\lambda_i > 0$；将梯度下降步长限制在 $\eta < 2/\lambda_{\max}$ |

<!--en:f8d35536-->
| **Marchenko–Pastur 谱体** | $\lambda(\tfrac{1}{n}\mathbf{X}^\top\mathbf{X}) \in [(1-\sqrt{c})^2, (1+\sqrt{c})^2]$ | 纯噪声样本特征值随 $c = d/n$ 展宽；唯有高于 $(1+\sqrt{c})^2$ 的尖峰才是信号 |
