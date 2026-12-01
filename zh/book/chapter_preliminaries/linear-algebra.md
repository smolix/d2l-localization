<!--en:5a7d784a-->
# 线性代数

<!--en:a2ee5897-->
将图像小批量除以 $255$ 只是孤立地缩放每个像素，而预测模型必须把成百上千个输入特征组合起来做出决策。*线性代数*正是描述这类加权组合的数学语言，让我们能够用一条简洁的方程表达整层网络在一个小批量上的前向传播，并提前读出其输出形状与浮点运算开销。

<!--en:461edbe0-->
考虑一个将 $28 \times 28$ 灰度服装图像（:numref:`chap_classification`）分入 $10$ 个类别的线性图像分类器。展平每张照片得到 $28 \times 28 = 784$ 个像素。将一个含 $256$ 张展平图像的小批量按行堆叠为数据矩阵 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$，将 $10$ 个类别各自对应的 $784$ 个权重按列排成矩阵 $\mathbf{W} \in \mathbb{R}^{784 \times 10}$，并将 $10$ 个类别偏置收集到 $\mathbf{b} \in \mathbb{R}^{10}$ 中（共计 $7{,}850$ 个参数），则整个小批量全部 $256 \times 10 = 2{,}560$ 个类别得分可统一表示为

<!--en:81a6ff34-->
其中 $\mathbf{b}$ 通过广播加到每一行上（:numref:`fig_la_matmul`）。

<!--en:937a7676-->
![线性分类器对含 256 张图像和 10 个类别的小批量的得分计算。$\mathbf{X}$ 的第 $i$ 行保存第 $i$ 张图像，$\mathbf{W}$ 的第 $j$ 列保存第 $j$ 类的权重，两者汇合得到得分 $o_{ij}$。](../img/linear-algebra-matmul.svg)

<!--en:d4361331-->
在本节中，我们从标量、向量、矩阵与张量出发，依次经过归约、点积与矩阵乘法，最终推导出 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$，并以*范数*和*特征值*收尾（符号约定汇总于 :numref:`chap_notation`）。

<!--en:2a9f53fc-->
## 标量、向量、矩阵与张量

<!--en:c7b8c99c-->
我们在 :numref:`sec_ndarray` 中已经创建并变形过 $0^\textrm{th}$、$1^\textrm{st}$、$2^\textrm{nd}$ 与 $4^\textrm{th}$ 阶数组；这里我们将每个阶数（代码中的 `ndim`）与其标准数学名称和符号一一对应起来。

<!--en:3899e623-->
### 标量

<!--en:3968eed2-->
单个数字称为*标量*，用普通小写斜体字母（$x, y, z$）表示。写作 $x \in \mathbb{R}$ 表示 $x$ 是一个实数。在代码中，标量是形状为空元组 `()` 的 $0^\textrm{th}$ 阶张量：

<!--en:c5566523-->
### 向量

<!--en:051856e6-->
*向量*是固定长度的标量一维数组（其中的标量称为*元素*或*分量*），用粗体小写字母（$\mathbf{x}, \mathbf{y}, \mathbf{w}$）表示。我们用 $\mathbf{x} \in \mathbb{R}^n$ 表示一个 $n$ 维实向量，默认将其视为*列向量*：

<!--en:51083aca-->
或者行内写作 $\mathbf{x} = (x_1, \ldots, x_n)$。在代码中，向量是 $1^\textrm{st}$ 阶张量：

<!--en:ccce12fe-->
数学记号采用从 1 开始的索引（$x_1, \ldots, x_n$），而 Python 采用从 0 开始的索引，因此第三个分量 $x_3$ 通过 `x[2]` 访问：

<!--en:4a1cb6f9-->
向量的*维度* $n$（即分量个数）可由 Python 内置的 `len(x)` 返回，或作为单元素形状元组 `x.shape` 中的唯一元素给出：

<!--en:4d0ee512-->
为避免在非正式语境中混淆“维度”一词，我们将*阶*（`ndim`）专门用于表示张量的轴数，而将*维度*保留给向量的分量个数。

<!--en:ffb9bb37-->
### 矩阵

<!--en:12b176ce-->
*矩阵*是 $2^\textrm{nd}$ 阶张量，用粗体大写字母（$\mathbf{A}, \mathbf{X}, \mathbf{W}$）表示。写作 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 表示该矩阵有 $m$ 行和 $n$ 列（当 $m = n$ 时称 $\mathbf{A}$ 为*方阵*），第 $i$ 行第 $j$ 列的元素记作 $a_{ij}$：

<!--en:5c7f3f90-->
表格与展平后的小批量矩阵 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 按每行一个样本、每列一个特征来存储。下面我们构造一个 $2 \times 3$ 矩阵 `A`：

<!--en:fd02dfe6-->
交换矩阵的行与列得到其*转置* $\mathbf{A}^\top \in \mathbb{R}^{n \times m}$，满足 $[\mathbf{A}^\top]_{ij} = a_{ji}$，在代码中通过 `.T` 访问：

<!--en:ca183af4-->
在 TensorFlow 中，请使用 `tf.transpose(A)`。

<!--en:1907be66-->
如果方阵满足 $\mathbf{S} = \mathbf{S}^\top$（对所有 $i, j$ 均有 $s_{ij} = s_{ji}$），则称其为*对称矩阵*：

<!--en:643e0fff-->
### 高阶张量

<!--en:0a1e06b5-->
具有三个或更多轴的张量用无衬线大写字母（$\mathsf{X}, \mathsf{Y}, \mathsf{Z}$）表示。下面我们生成一个形状为 $(256, 1, 28, 28)$、元素位于 $[0, 1]$ 的合成四维图像小批量 `images`，并将每张图像展平，构成二维矩阵 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$：

<!--en:0311aff7-->
## 按元素运算与归约

<!--en:0c83abb3-->
### 按元素运算与 Hadamard 积

<!--en:cff3b51a-->
两个形状相同的矩阵 $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{m \times n}$ 的按元素乘积称为它们的 *Hadamard 积* $\mathbf{A} \odot \mathbf{B}$，其元素为 $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$，在代码中用 `*` 计算：

<!--en:73c269a9-->
### 沿轴归约

<!--en:6efc58b8-->
向 `.sum()` 传入 `axis=0` 会沿行求和，生成由各列之和构成的向量（$\sum_{i=1}^m a_{ij}$）；传入 `axis=1` 则沿列求和，生成由各行之和构成的向量（$\sum_{j=1}^n a_{ij}$）；省略 `axis` 则对所有元素求和（:numref:`fig_la_reduce`）：

<!--en:acbfb0a9-->
![对 $2 \times 3$ 矩阵执行归约。沿轴 0 求和每列留下一个和，沿轴 1 求和每行留下一个和；被归约的轴从形状中消失。设置 `keepdims=True` 后，行和保留形状 $(2, 1)$，因此广播会将其拉伸到三列，使除法 `A / sum_A` 将每一行缩放到和为 1。](../img/linear-algebra-reduce-axes.svg)

<!--en:474bb3c2-->
### 为广播保留被归约的轴

<!--en:0e6ab631-->
如果要将 `A`（形状 `(2, 3)`）的每一行除以其行和来规范化，`A.sum(axis=1)`（形状 `(2,)`）无法与 `(2, 3)` 广播，因为末尾维度 $2$ 和 $3$ 冲突。传入 `keepdims=True` 会保留长度为 $1$ 的归约轴，使 `sum_A` 的形状为 `(2, 1)`：

<!--en:8140f768-->
PyTorch 同时接受 `dim`/`keepdim` 以及 NumPy 风格别名 `axis`/`keepdims`。

<!--en:7ffcb41b-->
TensorFlow 张量没有 `.sum` 或 `.mean` 方法：请改用 `tf.reduce_sum(A, axis=1)` 和 `tf.reduce_mean(X, axis=1)`。

<!--en:5519a55b-->
由于 `sum_A` 的形状为 `(2, 1)`，除法 `A / sum_A` 会将每个行和广播到全部三列，使所得 $2 \times 3$ 矩阵的每一行之和都等于 $1$：

<!--en:0e6774b4-->
在 $256 \times 784$ 的小批量 $\mathbf{X}$ 上，减去逐像素列均值（`axis=0`，形状 `(784,)`）可直接广播；而减去逐图像行均值（`axis=1`）则需要设置 `keepdims=True`（形状 `(256, 1)`）：

<!--en:f4df3712-->
注意：如果 $\mathbf{X}$ 恰好是方阵（$784 \times 784$），在 `X - X.mean(axis=1)` 中遗漏 `keepdims=True` 并不会报错，而是静默地从每张图像的第 $j$ 列减去第 $j$ 张图像的均值（见 :exref:`ex_linear-algebra-shape-prediction`）。

<!--en:a7d9b6e0-->
## 乘积

<!--en:e3d2789e-->
### 点积

<!--en:7ffcd610-->
给定两个向量 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$，它们的*点积*（或*内积*）$\mathbf{x}^\top \mathbf{y}$（亦写作 $\langle \mathbf{x}, \mathbf{y} \rangle$）是对应元素乘积之和：

<!--en:d52c7195-->
在代码中，我们直接用框架的 `dot` 函数计算两个一维向量 `x` 和 `y` 的点积：

<!--en:c060483d-->
TensorFlow 使用 `tf.tensordot(x, y, axes=1)` 计算点积。

<!--en:0c4b0fe5-->
等价地，我们也可以先按元素相乘 `x * y`，再用 `sum` 对所得乘积求和（当 $\mathbf{y} = \mathbf{1}$ 时返回 $\sum_i x_i = 0 + 1 + 2 = 3$）：

<!--en:ca72f865-->
### 矩阵–向量积

<!--en:d2aaa11d-->
将 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 按行拆分为 $m$ 个行向量 $\mathbf{a}_1^\top, \ldots, \mathbf{a}_m^\top \in \mathbb{R}^n$，则它与 $\mathbf{x} \in \mathbb{R}^n$ 的*矩阵–向量积* $\mathbf{A}\mathbf{x}$ 是由各行点积构成的 $m$ 维向量（:numref:`fig_la_matvec`）：

<!--en:b9b0d86b-->
![矩阵–向量积 $\mathbf{A}\mathbf{x}$ 对 $\mathbf{A}$ 的每一行计算一次点积，因此 $2\times3$ 矩阵将长度为 3 的向量映射为长度为 2 的向量。第一行给出 $0 \cdot 0 + 1 \cdot 1 + 2 \cdot 2 = 5$。](../img/linear-algebra-matvec.svg)

<!--en:6932d4c5-->
在 Python 中，中缀运算符 `@` 可同时计算矩阵–向量积和矩阵–矩阵乘法：

<!--en:eae97a09-->
在 TensorFlow 中，`@` 要求操作数为二维矩阵，因此矩阵–向量积使用 `tf.linalg.matvec(A, x)`：

<!--en:4376ef49-->
按列来看，$\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j (\mathbf{A}\mathbf{e}_j)$ 是 $\mathbf{A}$ 各列的线性组合，其中 $j^\textrm{th}$ 列 $\mathbf{A}\mathbf{e}_j$ 是 $j^\textrm{th}$ 个标准基向量 $\mathbf{e}_j$ 的像。在 $\mathbb{R}^2$ 中，$2 \times 2$ 矩阵将由 $\mathbf{e}_1, \mathbf{e}_2$ 张成的单位正方形映射到由其各列张成的平行四边形（:numref:`fig_la_maps`）。

<!--en:329f7bbe-->
![$2 \times 2$ 矩阵将单位正方形（虚线）映射到由其列 $\mathbf{A}\mathbf{e}_1$ 与 $\mathbf{A}\mathbf{e}_2$ 张成的平行四边形。从左到右依次为：旋转 $90^\circ$、沿 $\mathbf{e}_1$ 缩放 2 倍并沿 $\mathbf{e}_2$ 缩放 $1/2$，以及错切变换。](../img/mdl-prelim-linear-maps.svg)

<!--en:0ecd0b86-->
### 矩阵–矩阵乘法

<!--en:9c0abb6f-->
给定 $\mathbf{A} \in \mathbb{R}^{m \times k}$ 和 $\mathbf{B} \in \mathbb{R}^{k \times n}$，它们的矩阵乘积 $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$ 的第 $(i, j)$ 个元素等于 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{B}$ 的第 $j$ 列的点积：

<!--en:32fdda9b-->
现在我们就可以在 $256 \times 784$ 的小批量 `X` 上计算 10 类线性分类器 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$，并沿轴 $1$ 通过 `argmax` 选出每张图像得分最高的类别：

<!--en:38effaa7-->
将 $m \times k$ 矩阵与 $k \times n$ 矩阵相乘需要计算 $mn$ 个长度为 $k$ 的点积，开销约为 $\approx 2mkn$ 次浮点运算（对于 `X @ W` 即 $2 \times 256 \times 784 \times 10 \approx 4 \times 10^6$ FLOPs；而对两个 $n \times n$ 矩阵相乘，开销为 $2n^3$ FLOPs，内存元素仅需 $3n^2$；见 :numref:`chap_performance`）。有两个特殊方阵贯穿线性代数：*单位矩阵* $\mathbf{I} \in \mathbb{R}^{n \times n}$（主对角线为 $1$、其余全为 $0$），它使任意向量保持不变（$\mathbf{I}\mathbf{x} = \mathbf{x}$）；以及可逆矩阵 $\mathbf{A}$ 的*逆矩阵* $\mathbf{A}^{-1}$，满足 $\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$（:numref:`subsec_mdl-inverses`）。

<!--en:7e144df5-->
后续模型经常一次性将一整叠矩阵相乘，小批量中的每个样本对应其中一个矩阵。`@` 运算符无需循环即可完成这一操作：作用于多于两轴的张量时，它沿最后两个轴执行矩阵乘法，并在前面的轴上广播（:numref:`subsec_broadcasting`）。在 `@` 不便表达的地方，`einsum` 允许我们逐索引写出 :eqref:`eq_matmul` 中的求和。字符串 `'bil,lj->bij'` 命名了每个因子和结果的轴，未出现在结果中的索引（此处为 `l`）会被求和消去。下面我们将 `A` 的三个倍数堆叠起来，并一次性全部乘以 `B`：

<!--en:de5eb4a1-->
结果包含三个 $2 \times 4$ 乘积矩阵，对应堆叠中的每一个矩阵，且 `einsum` 与 `@` 的每个元素完全一致。

<!--en:5c071cc4-->
## 范数

<!--en:9cdebe33-->
*范数*衡量向量或矩阵的大小，在机器学习中既充当*损失函数*（衡量预测误差 $\hat{\mathbf{y}} - \mathbf{y}$），也充当*正则化惩罚项*（约束权重大小）。

<!--en:5343bea0-->
### 欧几里得长度与夹角

<!--en:b17eba08-->
$\mathbf{x} \in \mathbb{R}^n$ 的 *$\ell_2$ 范数*（或*欧几里得范数*）为

<!--en:fc956649-->
常简写为 $\|\mathbf{x}\|$。对于夹角为 $\theta$ 的两个平面向量 $\mathbf{x}, \mathbf{y}$，将余弦定理 $\|\mathbf{x} - \mathbf{y}\|^2 = \|\mathbf{x}\|^2 + \|\mathbf{y}\|^2 - 2\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ 与双线性展开 $(\mathbf{x} - \mathbf{y})^\top(\mathbf{x} - \mathbf{y}) = \|\mathbf{x}\|^2 - 2\mathbf{x}^\top\mathbf{y} + \|\mathbf{y}\|^2$ 联立即可得到（:numref:`fig_la_dot`）

<!--en:9894b2b0-->
在任意维度 $d$ 中，反向解读 :eqref:`eq_dot_cos` 即可定义两个非零向量之间的*余弦相似度*：

<!--en:a0f8c0a5-->
它仅取决于方向，取值范围从 $+1$（同向）经 $0$（正交）到 $-1$（反向）（:numref:`fig_la_cosine`）。

<!--en:86550ed3-->
![点积 $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ 等于 $\mathbf{x}$ 的长度乘以 $\mathbf{y}$ 在 $\mathbf{x}$ 所在直线上投影的有向长度 $\|\mathbf{y}\|\cos\theta$。](../img/linear-algebra-dot.svg)

<!--en:c8ee7197-->
![夹角为 $\theta$ 的两个单位向量：它们的点积等于 $\cos\theta$，取值从 $1$（同向）经 $0$（垂直）到 $-1$（反向）。](../img/mdl-prelim-cosine.svg)

<!--en:d016a4b3-->
*柯西–施瓦茨不等式*保证了 $|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|\|\mathbf{y}\|$（因此 $\cos\theta \in [-1, 1]$）：对于单位向量 $\mathbf{u} = \mathbf{x}/\|\mathbf{x}\|$ 与 $\mathbf{v} = \mathbf{y}/\|\mathbf{y}\|$，展开 $0 \leq \|\mathbf{u} \mp \mathbf{v}\|^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ 即可得出 $|\mathbf{u}^\top\mathbf{v}| \leq 1$。

<!--en:b97a9d32-->
### $\ell_1$、$\ell_p$ 与 Frobenius 范数

<!--en:9ffe2932-->
*$\ell_1$ 范数*（或*曼哈顿距离*）对各分量的绝对值求和（:numref:`fig_la_norms`）：

<!--en:1f37d52b-->
![$\mathbf{x}$ 的 $\ell_2$ 范数是通往 $\mathbf{x}$ 的直线路径长度；$\ell_1$ 范数是沿网格行进的路径长度。](../img/linear-algebra-norms.svg)

<!--en:626727cd-->
由于 $\ell_2$ 对分量取平方而 $\ell_1$ 不取平方，$\ell_1$ 损失对较大离群误差更稳健，且 $\ell_1$ 权重惩罚会将权重精确压缩至零（稀疏性）。两者同属 *$\ell_p$ 范数*族 $\|\mathbf{x}\|_p = (\sum_{i=1}^n |x_i|^p)^{1/p}$（$p \geq 1$），当 $p \to \infty$ 时退化为 $\|\mathbf{x}\|_\infty = \max_i |x_i|$。任何合法范数都满足：（i）绝对齐次性 $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$；（ii）三角不等式 $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$；（iii）正定性（对 $\mathbf{x} \neq \mathbf{0}$ 有 $\|\mathbf{x}\| > 0$）。

<!--en:2913f1cb-->
对于 $m \times n$ 矩阵 $\mathbf{A}$，*Frobenius 范数*计算其全部 $mn$ 个元素的 $\ell_2$ 范数：

<!--en:3f7ac19a-->
PyTorch 将 `torch.linalg.vector_norm` 与 `torch.linalg.matrix_norm` 区分开来；后者会将三维张量视为一批二维矩阵。

<!--en:6149495a-->
## 特征向量与特征值

<!--en:d5e0b636-->
当一个 50 层网络反复用矩阵乘以输入向量 $\mathbf{x}$ 时，会发生什么？若非零向量 $\mathbf{v} \neq \mathbf{0}$ 乘以 $\mathbf{A} \in \mathbb{R}^{n \times n}$ 后仅被缩放而不发生旋转，则称 $\mathbf{v}$ 是 $\mathbf{A}$ 的*特征向量*，对应的标量 $\lambda$ 为*特征值*：

<!--en:e072f8c3-->
对于对称矩阵 $\mathbf{S} = \left[\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right]$，$(1, 1)$ 是特征值 $\lambda = 3$ 的特征向量，$(-1, 1)$ 是特征值 $\lambda = 1$ 的特征向量（:numref:`fig_la_eigen`）。

<!--en:248b1828-->
![左图：$\mathbf{S}$ 将单位圆（虚线）映射到以其特征向量为主轴的椭圆，分别沿两轴拉伸 $\lambda = 3$ 倍与 $\lambda = 1$ 倍，同时将 $\mathbf{e}_1$ 旋转至 $\mathbf{S}\mathbf{e}_1 = (2, 1)$。右图：当 $k = 0, \ldots, 4$ 时，$\mathbf{S}^k\mathbf{e}_1$ 的方向逐渐逼近最大特征值对应的特征向量 $(1, 1)$。](../img/mdl-prelim-eigen.svg)

<!--en:d62cfc4f-->
我们使用 `linalg.eigh` 计算实对称矩阵的特征值与单位特征向量：

<!--en:ef21e9f5-->
根据*谱定理*（:numref:`sec_mdl-eigendecompositions`），每个 $n \times n$ 实对称矩阵 $\mathbf{A}$ 都有 $n$ 个实特征值以及一组完备的标准正交特征向量基 $\mathbf{v}_1, \ldots, \mathbf{v}_n$。将任意向量展开为 $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$（其中 $c_i = \mathbf{v}_i^\top \mathbf{x}$），可得

<!--en:9921cce4-->
随着 $k$ 增大，$|\lambda_i|$ 最大的那一项占据主导：$\mathbf{A}^k\mathbf{x}$ 会与主特征向量对齐，且每步按 $\max_i |\lambda_i|$ 增长（*幂迭代*）。对对称矩阵而言，这一增长率也正是矩阵能将任意向量拉伸的最大倍数，即其*谱范数* $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|/\|\mathbf{x}\|$。

<!--en:3abbe95e-->
回到我们的 50 层思想实验：对于 $\mathbf{M} = \left[\begin{smallmatrix} 1 & 0.1 \\ 0.1 & 1 \end{smallmatrix}\right]$，其特征值 $\lambda_1 = 1.1$ 与 $\lambda_2 = 0.9$ 与 $1$ 仅相差 $10\%$，但将它的两个单位特征向量连乘 $\mathbf{M}$ 共 $50$ 次后，第一个会被放大到 $1.1^{50} \approx 117.4$，第二个则会衰减到 $0.9^{50} \approx 0.0052$：

<!--en:dd011050-->
神经网络的权重矩阵既不对称，大多也并非方阵。此时特征值还能告诉我们矩阵会将向量拉伸多远吗？不能。矩阵 $\mathbf{A} = \left[\begin{smallmatrix} 0 & 2 \\ 0 & 0 \end{smallmatrix}\right]$ 的两个特征值都是 $0$，且 $\mathbf{A}^2 = \mathbf{0}$，然而 $\mathbf{A}$ 将 $\mathbf{e}_2$ 映射到 $2\mathbf{e}_1$，长度翻了一倍。由于 $\|\mathbf{A}\mathbf{x}\|_2^2 = \mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$，拉伸幅度由对称矩阵 $\mathbf{A}^\top\mathbf{A}$ 决定。其特征值的平方根 $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ 称为 $\mathbf{A}$ 的*奇异值*，且对任何矩阵（无论是否方阵）均存在。下面我们分别计算 $\mathbf{S}$ 和 $\mathbf{A}$ 的奇异值：

<!--en:01e9fe22-->
对于对称矩阵 $\mathbf{S}$，奇异值为 $3$ 和 $1$（在舍入误差范围内），恰好等于其特征值的绝对值：对对称矩阵而言，这两个概念一致。对于 $\mathbf{A}$，奇异值为 $2$ 和 $0$，$\mathbf{A}^\top\mathbf{A}$ 的特征值按升序返回同样的两个数。最大奇异值就是任意矩阵的谱范数。非零奇异值的个数是矩阵的*秩*，即乘法后得以保留的线性无关方向数——对 $\mathbf{A}$ 而言为 1。这两条结论均源于奇异值分解（:numref:`sec_mdl-svd-low-rank`）。

<!--en:4f7d783d-->
除非每一层的权重矩阵都能在平均意义下将向量长度保持在 $1$ 附近，否则激活值和梯度就会随网络深度呈指数级*爆炸*或*消失*（:numref:`sec_numerical_stability`）。

<!--en:30ac03ff-->
## 小结

<!--en:2339a129-->
线性代数以极为紧凑的形式表达整个小批量的模型计算：将 $256$ 张展平图像堆叠为 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$，即可通过 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ 一次算出全部 $2{,}560$ 个类别得分。归约沿指定轴聚合数据（`keepdims=True` 将被归约轴保留为长度 $1$ 以便广播）。点积 $\mathbf{x}^\top\mathbf{y} = \sum_i x_i y_i$ 构筑了矩阵–向量积 $\mathbf{A}\mathbf{x}$ 和矩阵–矩阵乘法 $\mathbf{A}\mathbf{B}$（开销 $\approx 2mkn$ FLOPs）。范数（$\ell_2$、$\ell_1$、$\ell_p$、Frobenius 范数与谱范数）度量向量和矩阵的大小，规范化点积给出余弦相似度 $\cos\theta = \mathbf{x}^\top\mathbf{y}/(\|\mathbf{x}\|\|\mathbf{y}\|)$，而特征向量（$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$）解释了为何重复矩阵乘法会按 $\lambda^k$ 缩放分量。对于非对称矩阵，拉伸幅度由奇异值衡量，其中最大奇异值即为谱范数。

<!--en:2294243a-->
## 练习

<!--en:e403b4d6-->
1. **转置与矩阵乘积**。证明以下代数恒等式：
    1. 证明矩阵乘积的转置会反转因子顺序：只要 $\mathbf{A}\mathbf{B}$ 有定义，就有 $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$。（利用 :eqref:`eq_matmul` 写出等式两边的第 $(i, j)$ 个元素。）
    1. 证明对*任意*长方矩阵 $\mathbf{X} \in \mathbb{R}^{m \times n}$，乘积 $\mathbf{X}\mathbf{X}^\top$ 恒为对称方阵（$\mathbf{X}^\top\mathbf{X}$ 亦然）。对于我们 $256 \times 784$ 的图像小批量 $\mathbf{X}$，$\mathbf{X}\mathbf{X}^\top$ 的形状是什么？其第 $(i, j)$ 个元素衡量什么？

<!--en:6a7bcb2e-->
2. [code] **预测归约与广播形状**。先不运行代码，针对形状为 $(256, 1, 28, 28)$ 的 `images` 与形状为 $(256, 784)$ 的 `X`，预测以下每个表达式的形状（或报错），再用代码验证：
    1. `len(images)` 返回什么？`images.sum(axis=(2, 3))` 在 `keepdims=False` 与 `keepdims=True` 下的形状分别是什么？哪一个可以直接通过广播去除 `images`，而 `images / images.sum(axis=(2, 3), keepdims=True)` 计算的是什么？
    1. 在 $256 \times 784$ 矩阵 `X` 上计算 `X - X.mean(axis=1)` 会发生什么？`keepdims=True` 如何修复这一问题？
    1. 现在假设小批量恰好包含 $n = 784$ 张图像，使 `X` 成为 $784 \times 784$ 的方阵。说明 `X - X.mean(axis=1)` 会在*不抛出任何错误*的情况下运行。用 `X` 的元素写出 `X - X.mean(axis=1)` 的第 $(i, j)$ 个元素实际计算的内容，并解释为何方阵上的静默广播缺陷远比形状报错危险。
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:16b2fba5-->
2. [code] **预测归约与广播形状**。先不运行代码，针对形状为 $(256, 1, 28, 28)$（转换为 `float32`）的 `images` 与形状为 $(256, 784)$ 的 `X`，预测以下每个表达式的形状（或报错），再用代码验证：
    1. `len(images)` 返回什么？`tf.reduce_sum(images, axis=(2, 3))` 在 `keepdims=False` 与 `keepdims=True` 下的形状分别是什么？哪一个可以直接通过广播去除 `images`，而 `images / tf.reduce_sum(images, axis=(2, 3), keepdims=True)` 计算的是什么？
    1. 在 $256 \times 784$ 矩阵 `X` 上计算 `X - tf.reduce_mean(X, axis=1)` 会发生什么？`keepdims=True` 如何修复这一问题？
    1. 现在假设小批量恰好包含 $n = 784$ 张图像，使 `X` 成为 $784 \times 784$ 的方阵。说明 `X - tf.reduce_mean(X, axis=1)` 会在*不抛出任何错误*的情况下运行。用 `X` 的元素写出 `X - tf.reduce_mean(X, axis=1)` 的第 $(i, j)$ 个元素实际计算的内容，并解释为何方阵上的静默广播缺陷远比形状报错危险。
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:ea2255e8-->
3. **一组向量彼此间可以有多钝角**？以下问题探讨 $k$ 个向量之间所有两两点积能同时负到什么程度。
    1. 平面上的三个向量 $\mathbf{u}, \mathbf{v}, \mathbf{w} \in \mathbb{R}^2$ 能否同时满足 $\mathbf{u}^\top\mathbf{v} < 0$、$\mathbf{v}^\top\mathbf{w} < 0$ 且 $\mathbf{u}^\top\mathbf{w} < 0$？给出一个具体数值例子，或证明不存在这样的向量。
    1. 假设 $k \geq 2$ 个单位向量 $\mathbf{u}_1, \ldots, \mathbf{u}_k \in \mathbb{R}^d$（$d \geq k - 1$）对称排布，使得任意两个不同向量的点积都严格相等，即对所有 $i \neq j$ 有 $\mathbf{u}_i^\top\mathbf{u}_j = c$。通过展开 $0 \leq \|\mathbf{u}_1 + \cdots + \mathbf{u}_k\|_2^2$，证明 $c \geq -\frac{1}{k - 1}$。对于 10 类分类器中的 $10$ 个单位长度类别模板，当这 $10$ 个模板两两夹角相等时，这一界对它们的两两余弦相似度意味着什么？

    *改编自 MIT 18.06，[Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf)，第 1.2 节，第 28 题。*

<!--en:24c49717-->
1. [code] **跨多个参数张量的范数**。本节介绍的向量范数函数同样可以应用于高阶张量。
    1. 用默认参数在形状为 $(2, 3, 4)$ 的三维张量上计算向量范数，用文字说明它计算的数学公式，并通过手工平方、求和再开方验证结果。
    1. 深度神经网络将可学习参数分散存储在多个阶数和形状各异的权重与偏置张量列表中。在监控训练或执行梯度裁剪（:numref:`sec_rnn-scratch`）时，我们常需要把所有参数连结成一个巨型向量后的单一全局 $\ell_2$ 范数。在不展平也不连结张量的前提下，用各个张量自身的范数写出这一全局 $\ell_2$ 范数，并在形状分别为 $(3, 4)$、$(4,)$ 与 $(2, 3, 5)$ 的三个张量上用代码验证你的公式。

<!--en:d06354fd-->
1. **矩阵乘法的结合律与计算开销**。虽然矩阵乘法满足结合律，即数学上 $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$，但对一串矩阵乘积加括号的顺序可能使计算开销相差数个数量级。给定 $\mathbf{A} \in \mathbb{R}^{1000 \times 50000}$、$\mathbf{B} \in \mathbb{R}^{50000 \times 20}$ 与 $\mathbf{C} \in \mathbb{R}^{20 \times 10000}$，分别计算 $(\mathbf{A}\mathbf{B})\mathbf{C}$ 与 $\mathbf{A}(\mathbf{B}\mathbf{C})$ 两种求值顺序下的总 FLOP 次数以及中间乘积矩阵的元素个数。这两种顺序在算术工作量和中间内存上分别相差多少倍？

<!--en:561876fb-->
1. [code] **无循环计算两两欧几里得距离矩阵**。● 给定两组各含 $50$ 个 $\mathbb{R}^8$ 向量的集合，按行堆叠为 $\mathbf{X} \in \mathbb{R}^{50 \times 8}$ 与 $\mathbf{Y} \in \mathbb{R}^{50 \times 8}$，不使用 Python 循环计算 $50 \times 50$ 的平方欧几里得距离矩阵 $\mathbf{D}$，其中 $D_{ij} = \|\mathbf{x}_i - \mathbf{y}_j\|_2^2$：
    1. 第一种方法使用三维广播计算 $\mathbf{D}$：将 $\mathbf{X}$ 变形为 $(50, 1, 8)$、$\mathbf{Y}$ 变形为 $(1, 50, 8)$，相减、平方并沿最后一个轴求和。第二种方法使用二次展开式计算 $\mathbf{D}$： $\|\mathbf{x}_i - \mathbf{y}_j\|_2^2 = \|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$，只需行范数归约、二维广播和单次矩阵乘法 $\mathbf{X}\mathbf{Y}^\top$。验证两种结果在浮点精度内一致。
    1. 当 $\mathbf{X}$ 和 $\mathbf{Y}$ 各包含 $10{,}000$ 个 $\mathbb{R}^{128}$ 中的向量时，三维广播法与矩阵乘法相比各自需要分配多少个中间浮点数？在大规模场景下应选用哪种方法？
    1. 解释为何当 $\mathbf{x}_i = \mathbf{y}_j$ 时，$\|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$ 的浮点舍入偶尔会产生微小负数（如 $-10^{-7}$），并展示如何在开方前对输出进行截断。

    *改编自 Stanford CS231n，[Assignment 1](https://cs231n.github.io/assignments2026/assignment1/)（$k$ 近邻距离），以及 fast.ai，[Deep Learning from the Foundations](https://github.com/fastai/course-v3/blob/master/files/dl-2019/notes/notes-2-8.md)，第 8 课。*

<!--en:ffed3a72-->
1. [code] **幂迭代与收敛速率**。● 在 $3 \times 3$ 对称矩阵

   $$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 0 & 4 \\ 3 & 4 & 5 \end{bmatrix}.$$

   上实现规范化幂迭代：从随机单位向量 $\mathbf{v}_0$ 出发，反复更新 $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|_2$。
    1. 记录连续迭代向量间绝对余弦相似度 $|\mathbf{v}_k^\top \mathbf{v}_{k-1}|$ 首次超过 $0.999$ 时的迭代次数 $k$。将收敛后的向量 $\mathbf{v}_k$ 与 `eigh(A)` 返回的主特征向量对比，并解释为何两者可能相差一个整体符号 $\pm 1$。
    1. 在每一步测量 $\mathbf{v}_k$ 与真实主特征向量 $\mathbf{u}_{\max}$ 夹角的正弦值 $\sin\theta_k = \sqrt{1 - (\mathbf{v}_k^\top \mathbf{u}_{\max})^2}$，并计算单步收缩比 $\sin\theta_{k+1} / \sin\theta_k$。利用 :eqref:`eq_matrix_power` 将这一渐近比值表示为 $\mathbf{A}$ 特征值的函数，并据此解释为何幂迭代仅需寥寥几步就收敛了。
    1. 现在在平移矩阵 $\mathbf{B} = \mathbf{A} - 9\mathbf{I}$ 上运行幂迭代。此时幂迭代会收敛到 $\mathbf{A}$ 的哪一个特征值和特征向量？连续迭代向量 $\mathbf{v}_k$ 与 $\mathbf{v}_{k+1}$ 的符号会发生什么变化，为什么？

    *改编自 MIT 18.06，[Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf)，第 2.1 节，第 29–30 题。*

<!--en:1743a7e9-->
[讨论](https://d2l.discourse.group/t/30)

<!--en:d3a8635e-->
[讨论](https://d2l.discourse.group/t/31)

<!--en:a8812ecb-->
[讨论](https://d2l.discourse.group/t/196)

<!--en:cf6c98e6-->
[讨论](https://d2l.discourse.group/t/17968)

<!--en:375e7c9a-->
线性代数：深度学习的计算引擎<br>**张量与对称性 · 沿轴归约 · 投影与矩阵乘法 · 范数 · 谱动力学**

<!--en:e3ca9289-->
::: {.slide title="为何线性代数驱动深度学习"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:17e9bb10-->
- **交替线性与非线性映射**：每个全连接层、卷积层和注意力层都在**线性变换**（$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$）与**非线性激活**之间交替。

<!--en:4d810f12-->
- **从单个向量到硬件批量**：将 $256$ 张展平的 Fashion-MNIST 图像堆叠成 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$、将 $10$ 个类别模板排成 $\mathbf{W} \in \mathbb{R}^{784 \times 10}$，即可在 GPU Tensor Core 上以**单次矩阵乘法**完成 $256$ 次评估。

<!--en:3eae8dd3-->
- **可预测的形状与开销**：输出形状 $(256, 10)$ 与计算量（$2 \times 256 \times 784 \times 10 \approx 4.0 \times 10^6\text{ FLOPs}$）在执行前即可精确预知。

<!--en:5ee600cb-->
::: {.slide title="标量、向量，以及维度与张量阶数的区别"}

<!--en:b47479c8-->
[基础构件]{.kicker}

<!--en:3cca4604-->
- **标量（$x \in \mathbb{R}$）**：形状为空元组 `()` 的 $0^\textrm{th}$ 阶张量（例如损失 $\mathcal{L}$ 或学习率 $\eta$）。

<!--en:a2ecb13e-->
- **向量（$\mathbf{x} \in \mathbb{R}^d$）**：形状为 `(d,)` 的 $1^\textrm{st}$ 阶张量，在数学上默认视为列向量 $\mathbf{x} = [x_1, \ldots, x_d]^\top$。

<!--en:e6868c4a-->
- **术语陷阱**：向量的**维度** $d$ 是它沿轴 0 的长度（`len(x)`），而张量的**阶（秩）**是它的轴数（`ndim`）。一个 $784$ 维向量是 $1^\textrm{st}$ 阶张量。

<!--en:b2da0c9f-->
::: {.slide title="矩阵、转置与对称性"}

<!--en:a1481f02-->
[二维表示]{.kicker}

<!--en:1815c456-->
- **设计矩阵（$\mathbf{X} \in \mathbb{R}^{n \times d}$）**：每行 $i$ 存储一个样本，每列 $j$ 存储一个特征。

<!--en:889ecfb2-->
- **转置（$[\mathbf{A}^\top]_{ij} = a_{ji}$）**：沿主对角线翻转元素，将形状从 $(m, n) \to (n, m)$。

<!--en:daf1a779-->
- **对称矩阵（$\mathbf{S} = \mathbf{S}^\top$）**：例如协方差矩阵 $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 与海森矩阵 $\nabla^2 \mathcal{L}$。

<!--en:36dfe6ca-->
::: {.slide title="高阶张量与按元素（Hadamard）运算"}

<!--en:8b9aed76-->
[张量与 Hadamard 积]{.kicker}

<!--en:52cb22fd-->
- **高阶张量**：三维词元序列 `(B, T, d)` 与四维图像 `(256, 1, 28, 28)` 可通过 `reshape(256, -1)` 展开为二维矩阵。

<!--en:d579cab2-->
- **Hadamard 积（$\mathbf{A} \odot \mathbf{B}$，`A * B`）**：将对应元素相乘 $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$，广泛用于门控机制（LSTM、SwiGLU），与矩阵乘法 `A @ B` 不同。

<!--en:57b5e3d0-->
::: {.slide title="沿轴归约：消去维度"}

<!--en:412006fb-->
[归约]{.kicker}

<!--en:5350aca3-->
- 归约运算（`.sum()`、`.mean()`）沿选定轴聚合元素并**从形状中移除该轴**：
  - **全部轴（`A.sum()`）**：将 `(2, 3) -> ()` 折叠为标量。
  - **沿行方向（`axis=0`）**：$c_j = \sum_{i=1}^m a_{ij}$，得到形状为 **`(3,)`** 的各列之和。
  - **沿列方向（`axis=1`）**：$r_i = \sum_{j=1}^n a_{ij}$，得到形状为 **`(2,)`** 的各行之和。

<!--en:4d4b8410-->
::: {.slide title="非降维求和（keepdims=True）与广播规范化"}

<!--en:de5a2274-->
[归约 + 广播]{.kicker}

<!--en:a3d926ef-->
- **为何 `A / A.sum(axis=1)` 会失败**：`(2, 3)` 除以 `(2,)` 右对齐为 `(2, 3)` 与 `(1, 2)`，末尾维度 $3 \neq 2$ 冲突。

<!--en:89e78bf5-->
- **`keepdims=True` 保留长度 1（`(2, 1)`）**：此时 `A / sum_A` 跨列广播，使每行之和为 $1$（**softmax**、**注意力**）。

<!--en:92140e49-->
- **中心化 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$**：逐像素均值（`axis=0`，`(784,)`）可直接广播；逐图像均值（`axis=1`，`(256, 1)`）需要 `keepdims=True`（**层规范化**）。

<!--en:4a076fd7-->
::: {.slide title="点积：加权和与几何投影"}

<!--en:fc1c769f-->
[内积]{.kicker}

<!--en:7f04b0d4-->
- 给定 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$，它们的**点积**（内积）是对对应坐标乘积求和：
  $$\mathbf{x}^\top \mathbf{y} = \langle \mathbf{x}, \mathbf{y} \rangle = \sum_{i=1}^{d} x_i y_i = \|\mathbf{x}\|_2 \|\mathbf{y}\|_2 \cos\theta$$

<!--en:57eda7b1-->
- **在深度学习中的作用**：单个神经元的预激活值 $\mathbf{w}^\top \mathbf{x} + b$ 即带偏置的点积；当 $w_i \geq 0$ 且 $\sum_i w_i = 1$ 时，$\mathbf{w}^\top \mathbf{x}$ 计算凸加权平均。

<!--en:a866b490-->
::: {.slide title="余弦相似度与柯西–施瓦茨不等式"}

<!--en:3dda3eba-->
[高维空间中的夹角]{.kicker}

<!--en:5e1a83b4-->
- 除以欧几里得长度即可在任意维度 $d$ 中定义**余弦相似度**：
  $$\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} \in [-1, 1]$$

<!--en:3a97012c-->
- **尺度不变性**：缩放亮度或嵌入幅度（`2 * x`）不会改变 $\cos\theta$，使其成为词元、图像和检索嵌入的主力相似度指标。

<!--en:2e7af27c-->
- **柯西–施瓦茨不等式（$|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|_2\|\mathbf{y}\|_2$）**：对单位向量 $\mathbf{u}, \mathbf{v}$ 展开 $0 \leq \|\mathbf{u} \mp \mathbf{v}\|_2^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ 即可直接得出。

<!--en:5361ae52-->
::: {.slide title="矩阵–向量积：特征空间上的线性映射"}

<!--en:43ed7a0c-->
[矩阵–向量积]{.kicker}

<!--en:d0b78abd-->
- 矩阵 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 定义了线性映射 $\mathbb{R}^n \to \mathbb{R}^m$，有两种互补视角：
  1. **按行视角（$m$ 个并行点积）**：$[\mathbf{A}\mathbf{x}]_i = \mathbf{a}_i^\top \mathbf{x}$ 将输入 $\mathbf{x}$ 投影到 $\mathbf{A}$ 的 $m$ 个行模板上。
  2. **按列视角（基的线性组合）**：$\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_{:,j}$ 以 $\mathbf{x}$ 的各坐标为权重对 $\mathbf{A}$ 的列做线性组合。

<!--en:c18351a7-->
::: {.slide title="几何视角：矩阵如何变换空间"}

<!--en:34234143-->
[线性几何]{.kicker}

<!--en:f40b1d19-->
- 由于 $\mathbf{A}\mathbf{e}_j$ 取出 $\mathbf{A}$ 的 $j^\textrm{th}$ 列，各列直接展示了标准基向量 $\mathbf{e}_1, \mathbf{e}_2$ 的去向：
  - **旋转、沿轴缩放与错切**将虚线单位正方形变形为由 $\mathbf{A}\mathbf{e}_1$ 和 $\mathbf{A}\mathbf{e}_2$ 张成的平行四边形。
  - 跨越神经网络各层，每个权重矩阵 $\mathbf{W}$ 对特征空间进行旋转、拉伸与投影，使纠缠在一起的类别变得线性可分。

<!--en:5a5f4987-->
::: {.slide title="矩阵–矩阵乘法：批量执行线性层"}

<!--en:ec5e4916-->
[矩阵–矩阵乘法]{.kicker}

<!--en:44e5aac2-->
- 对于 $\mathbf{A} \in \mathbb{R}^{m \times k}$ 与 $\mathbf{B} \in \mathbb{R}^{k \times n}$，$\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$（`A @ B`）计算 $mn$ 个长度为 $k$ 的点积：
  $$c_{ij} = \mathbf{a}_i^\top \mathbf{b}_{:,j} = \sum_{l=1}^{k} a_{il}\, b_{lj}$$

<!--en:14b7fe90-->
- **形状规则**：$(m, k) \times (k, n) \to (m, n)$，内维 $k$ 必须匹配并在收缩中消去。

<!--en:a67cd923-->
- **批量运行 10 类分类器（$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$）**：`(256, 784) @ (784, 10) + (10,) -> (256, 10)` 一次性算出全部 $2{,}560$ 个 logit；沿轴 1 取 `argmax` 即可预测每张图像的类别：

<!--en:0bdf452c-->
::: {.slide title="矩阵乘法的计算复杂度与算术强度"}

<!--en:e7fe691c-->
[系统与 FLOPs]{.kicker}

<!--en:311c2dee-->
- **FLOP 计数**：$(m, k) \times (k, n)$ 相乘需计算 $mn$ 个长度为 $k$ 的点积，开销为 **$\approx 2mkn\text{ FLOPs}$**。

<!--en:8d62184e-->
- **$O(n^2)$ 字节对比 $O(n^3)$ FLOPs**：按元素运算（$0.33\text{ FLOP/el}$）与单向量矩阵–向量积（$2\text{ FLOP/el}$）受限于 HBM 带宽而算力闲置。

<!--en:652c5047-->
- **为何要批处理**：将向量打包为矩阵 $\mathbf{X}\mathbf{W}$ 可将算术强度提升至 $O(n)$（在 $n=4096$ 时达到 $2{,}730\text{ FLOP/el}$），充分打满 GPU Tensor Core。

<!--en:8631da31-->
::: {.slide title="概念检验：预测归约、广播与矩阵乘法形状"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:2d84dbac-->
给定形状为 `(256, 784)` 的展平小批量 `X` 和按行存储、形状为 `(10, 784)` 的权重矩阵 `W_T`：

<!--en:5fc52908-->
1. 为何 `X @ W_T` 会失败？应使用什么表达式计算 `(256, 10)` 的 logit 矩阵？

<!--en:0788f94f-->
2. `X.sum(axis=0)` 与 `X.sum(axis=1, keepdims=True)` 的形状分别是什么？

<!--en:304dc4e8-->
3. 假设某个小批量恰好包含 $n = 784$ 张图像，使 `X` 成为 `(784, 784)` 方阵。若*不带* `keepdims=True` 直接计算 `X - X.mean(axis=1)`，会发生什么？

<!--en:557b98b6-->
**答案**：

<!--en:1039b8e9-->
1. 内维 $784 \neq 10$ 不匹配；通过 **`X @ W_T.T`** 转置即可对齐为 `(256, 784) @ (784, 10) -> (256, 10)`。

<!--en:e627917e-->
2. `X.sum(axis=0)` 的形状为 **`(784,)`**（逐像素总和）；`X.sum(axis=1, keepdims=True)` 的形状为 **`(256, 1)`**（逐图像总和）。

<!--en:4c5a1955-->
3. **静默广播缺陷**：`X.mean(axis=1)` 形状为 `(784,)`，右对齐为 `(1, 784)`，会在不报错的情况下从*每张图像的第 $j$ 个像素中减去第 $j$ 张图像的均值*。

<!--en:7d06e264-->
::: {.slide title="向量与矩阵范数：衡量大小"}

<!--en:b39d105e-->
[范数]{.kicker}

<!--en:a19b37a7-->
- 每个范数 $\|\cdot\|$ 都满足 $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$、$\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$，且对 $\mathbf{x} \neq \mathbf{0}$ 有 $\|\mathbf{x}\| > 0$：
  - **欧几里得范数（$\ell_2$）**：$\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}$（对于 $(3, -4)$，$\|\mathbf{x}\|_2 = 5$）。
  - **曼哈顿范数（$\ell_1$）**：$\|\mathbf{x}\|_1 = \sum_i |x_i|$（对于 $(3, -4)$，$\|\mathbf{x}\|_1 = 7$）。
  - **$\ell_p$ 与 Frobenius 范数**：$\|\mathbf{x}\|_p = (\sum_i |x_i|^p)^{1/p}$，$\|\mathbf{A}\|_\textrm{F} = \sqrt{\sum_{i,j} a_{ij}^2}$。

<!--en:e2f67264-->
::: {.slide title="为何范数选择至关重要：离群点、权重衰减与稀疏性"}

<!--en:e6689021-->
[机器学习中的范数]{.kicker}

<!--en:25657f5a-->
- **离群点（$\ell_2^2$ 对比 $\ell_1$ 损失）**：在 $\mathbf{r} = (1, -1, 1, -1, 10)$ 上，单个离群点 $10$ 占据了 $\|\mathbf{r}\|_2^2$ 的 **$96\%$**（斜率 $2r$），而在 $\|\mathbf{r}\|_1$ 中仅占 **$71\%$**（有界斜率 $\pm 1$）。

<!--en:f2189057-->
- **权重衰减（$\frac{\lambda}{2}\|\mathbf{W}\|_\textrm{F}^2$）**：光滑的 $\ell_2$ 球面将权重平滑地收缩趋向零。

<!--en:130d50e6-->
- **稀疏性（$\lambda\|\mathbf{w}\|_1$）**：$\ell_1$ 菱形在坐标轴上的尖角会将无关权重驱动至**精确为零**。

<!--en:a04776c7-->
::: {.slide title="特征分解：不变方向与谱定理"}

<!--en:54cce930-->
[特征分解]{.kicker}

<!--en:1465fe79-->
- 若非零向量 $\mathbf{v}$ 满足 $\mathbf{A}\mathbf{v} = \lambda \mathbf{v} \Longrightarrow \mathbf{A}^k \mathbf{v} = \lambda^k \mathbf{v}$，则称它是 $\mathbf{A} \in \mathbb{R}^{n \times n}$ 的**特征向量**，$\lambda$ 为**特征值**。

<!--en:d2bdf815-->
- **谱定理**：每个实对称矩阵 $\mathbf{S} = \mathbf{S}^\top$ 都拥有 $n$ 个**实特征值**与一组**标准正交特征基**（`linalg.eigh`）。

<!--en:8efc277b-->
::: {.slide title="幂迭代与谱范数"}

<!--en:bfa75699-->
[重复矩阵乘法]{.kicker}

<!--en:5ef7357f-->
- 将任意输入 $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ 在标准正交特征基中展开，即可看清重复矩阵乘法的演化规律：
  $$\mathbf{A}^k \mathbf{x} = \sum_{i=1}^n c_i \lambda_i^k \mathbf{v}_i$$

<!--en:4bc6f80d-->
- **幂迭代**：随着 $k$ 增大，$|\lambda_i|$ 最大的项占据主导，使 $\mathbf{A}^k\mathbf{x}$ 趋向主特征向量，且每步范数按 $\max_i |\lambda_i|$ 伸缩。

<!--en:345f04ce-->
- 对对称矩阵 $\mathbf{A}$ 而言，$\max_i |\lambda_i|$ 等于**谱范数** $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$（最大拉伸因子）。

<!--en:ca91fb4d-->
::: {.slide title="深度网络中的谱动力学：信号爆炸与消失"}

<!--en:e4de5c27-->
[为何初始化与规范化至关重要]{.kicker}

<!--en:e5f6e025-->
- 跨越 $L = 50$ 层后，哪怕特征值仅偏离 $10\%$（$\lambda_1 = 1.1$、$\lambda_2 = 0.9$），也会爆炸至 $1.1^{50} \approx \mathbf{117.4\times}$ 或衰减至 $0.9^{50} \approx \mathbf{0.0052\times}$。

<!--en:4e5674a7-->
- 让每一层的拉伸因子（即奇异值）保持在 $1$ 附近，正是 **Xavier/He 初始化**、**残差连接**和**层规范化**的设计初衷。

<!--en:dc9c827f-->
::: {.slide title="小结：线性代数运算、形状与作用"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:78c9afef-->
| 运算 | 形式 | 形状规则 | FLOPs | 在深度学习中的作用 |

<!--en:34b7c196-->
| **Hadamard 积** | $\mathbf{A} \odot \mathbf{B}$（`A * B`） | $(m, n) \to (m, n)$ | $mn$ | LSTM、SwiGLU 门控与掩码 |

<!--en:df28d43e-->
| **沿轴归约** | `sum(axis=1, keepdims=True)` | $(m, n) \to (m, 1)$ | $mn$ | Softmax 规范化、层规范化 |

<!--en:27eb2724-->
| **点积与余弦** | $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|_2\|\mathbf{y}\|_2\cos\theta$ | $(d,), (d,) \to ()$ | $2d$ | 神经元 logit、查询–键相似度 |

<!--en:b49749e0-->
| **矩阵–向量积** | $\mathbf{A}\mathbf{x}$（`A @ x`） | $(m, n) \times (n,) \to (m,)$ | $2mn$ | 单样本线性映射 |

<!--en:20ce1c9b-->
| **矩阵–矩阵乘法** | $\mathbf{C} = \mathbf{X}\mathbf{W}$（`X @ W`） | $(n, k) \times (k, m) \to (n, m)$ | $2nkm$ | 批量全连接层与注意力层 |

<!--en:2b77318a-->
| **范数（$\ell_2, \ell_1, \textrm{F}$）** | $\|\mathbf{x}\|_2, \|\mathbf{x}\|_1, \|\mathbf{W}\|_\textrm{F}$ | 任意张量 $\to ()$ | $2N$ | MSE/MAE 损失、权重衰减、梯度裁剪 |

<!--en:555bc743-->
| **特征分解** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v} \Rightarrow \mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}$ | $(n, n) \to (\lambda_i, \mathbf{v}_i)$ | $O(n^3)$ | 信号爆炸/消失、曲率分析 |
