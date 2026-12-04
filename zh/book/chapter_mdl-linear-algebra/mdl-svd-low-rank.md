<!--en:7def598f-->
# 奇异值分解与低秩近似

<!--en:215fd002-->
在 :numref:`sec_mdl-eigendecompositions` 中，我们看到特征分解如何用矩阵仅仅拉伸的方向来刻画方阵，从而把矩阵的幂转化为简单数字的幂。然而，深度学习中的大多数矩阵并非如此。权重矩阵将一种宽度的输入映射到另一种宽度的输出，数据矩阵每行对应一个样本、每列对应一个特征。它们既不会反复作用到自身的输出上，也不必是方阵。即使矩阵*是*方阵，特征值仍可能让我们失望。错切矩阵 $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 是*亏损*的，在平面需要两个方向的地方仅有一个特征向量方向；而在 :numref:`sec_mdl-spectra-in-practice` 中，我们见过一个矩阵，尽管它的两个特征值都小于 1，它的六次幂仍能把向量拉伸十倍。我们需要一种对*任意*矩阵都存在、能直接度量拉伸倍数，并告诉我们最少需要多少个数就能良好近似一个大矩阵的分解。

<!--en:20b036c5-->
一张具体的照片能让最后这项要求变得一目了然。一张 $400\times500$ 像素的猫灰度图不过是一个包含 200,000 个数的矩阵。像任何矩阵一样，它可以写成若干秩 1 成分之和，每个成分都由单列与单行的外积构成。令人惊叹的是，只需精心挑选二十个成分（18,020 个数，即原数据的 9%），就能以仅 8% 的相对误差重建这张照片（:numref:`fig_mdl-la-eckart-young`）。究竟是哪二十个成分做到了这一点？还有没有其他二十个成分能做得更好？同样的问题遍布深度学习：它告诉我们大模型的微调适配器需要多少参数，以及数据集中哪些方向真正值得保留。

<!--en:ed208837-->
核心思想是不再要求同一组基同时服务于输入和输出。如果我们允许输入空间使用一组标准正交基、输出空间使用另一组标准正交基，那么*每个*矩阵都化简为一列相互独立的非负拉伸倍数 $\sigma_1\ge\sigma_2\ge\cdots\ge0$。仅从这一列数，我们就能读出矩阵的秩、最佳低秩近似、主成分分析、最小二乘解，以及线性方程组对测量误差的敏感程度。回想 :numref:`sec_linear-algebra` 引入了两种度量矩阵大小的方式：Frobenius 范数 $\|\mathbf{A}\|_F$（所有元素平方和的平方根）与谱范数 $\|\mathbf{A}\|_2$（$\mathbf{A}$ 拉伸单位向量的最大倍数）。在本节中，两者都将化作奇异值 $\sigma_i$ 的简单函数。

<!--en:e200037c-->
下文以两条核心定理为支柱：任意矩阵奇异值分解的存在性，以及保证截断该分解可得到每一秩下最佳近似的 Eckart–Young 定理。由此出发，伪逆与条件数只需几行便水到渠成。最后一小节将这些工具与现代深度学习相连，初读时可以跳过。下文所有数值实验均使用 NumPy；除非另有说明，全文均以 $\mathbf{T}$ 表示错切矩阵，以 $\mathbf{A}$ 表示一般矩阵。

<!--en:606d4afb-->
## 奇异值分解

<!--en:77b308ce-->
### 分解及其几何意义

<!--en:cbeef8ae-->
在 :numref:`sec_linear-algebra` 中，我们看到对称矩阵 $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 将单位圆映射为椭圆，其半轴沿特征向量 $(1,1)$ 与 $(-1,1)$ 方向，半轴长分别为 3 与 1。令人称奇的是，*非对称*矩阵同样将单位圆映射为椭圆（若矩阵奇异，则压扁为一条线段），我们很快就会证明这一点。区别在于，映射到椭圆轴上的正交输入方向不再是椭圆轴本身；相反，输入空间与输出空间各有一套标准正交标架，奇异值分解正是同时给出这两套标架。

<!--en:58ba3010-->
**定理（奇异值分解）**。*任意实 $m\times n$ 矩阵 $\mathbf{A}$ 都可写作*

<!--en:065d86f6-->
*其中 $\mathbf{U}\in\mathbb{R}^{m\times m}$ 与 $\mathbf{V}\in\mathbb{R}^{n\times n}$ 为正交矩阵（$\mathbf{U}^\top\mathbf{U}=\mathbf{I}$，$\mathbf{V}^\top\mathbf{V}=\mathbf{I}$），而 $\boldsymbol{\Sigma}\in\mathbb{R}^{m\times n}$ 除主对角线上的非负元素 $\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_{\min(m,n)}\ge0$ 外其余元素皆为零*。$\mathbf{V}$ 的各列 $\mathbf{v}_i$ 称为*右奇异向量*，$\mathbf{U}$ 的各列 $\mathbf{u}_i$ 称为*左奇异向量*，对角元素 $\sigma_i$ 称为*奇异值*。

<!--en:5901abc9-->
从几何上看，*任意*矩阵——无论形状如何——都只是一次正交变换、接一次对角拉伸、再接第二次正交变换。写出 $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$ 并读出第 $i$ 列，即可清晰看到它在每个方向上的作用：

<!--en:c94a78ec-->
每个输入方向 $\mathbf{v}_i$ 被映射到对应的输出方向 $\mathbf{u}_i$ 并拉伸 $\sigma_i$ 倍；当 $n>m$ 时，多余的输入方向 $\mathbf{v}_{m+1},\ldots,\mathbf{v}_n$ 被压缩为零。从右向左读 :eqref:`eq_mdl-svd`，将 $\mathbf{A}$ 应用于向量 $\mathbf{x}$ 分三步展开：

<!--en:63fa7c68-->
1. $\mathbf{V}^\top$ 旋转输入，使每个右奇异向量 $\mathbf{v}_i$ 对齐坐标轴 $\mathbf{e}_i$；

<!--en:5db33b8b-->
2. $\boldsymbol{\Sigma}$ 将第 $i$ 根坐标轴拉伸 $\sigma_i$ 倍，并在 $m\ne n$ 时补零坐标或丢弃多余坐标以匹配输出维度；

<!--en:82aeabb5-->
3. $\mathbf{U}$ 旋转拉伸后的坐标轴，使第 $i$ 根轴指向 $\mathbf{u}_i$。

<!--en:5d3fac5f-->
这里的“旋转”是对正交映射的便捷简称，其中也可能包含反射。

<!--en:ab918194-->
:numref:`fig_mdl-la-svd-action` 展示了错切矩阵 $\mathbf{T}$ 的这三个阶段。它的奇异值为 $\sigma_1=1.618$ 与 $\sigma_2=0.618$；第一右奇异向量 $\mathbf{v}_1$ 指向 $x$ 轴上方 $58.3^\circ$，而其像方向 $\mathbf{u}_1$ 指向 $31.7^\circ$。由于输入与输出标架不同，$\mathbf{U}\ne\mathbf{V}$。我们将在 :numref:`subsec_mdl-svd-via-ata` 中推导这些精确数值。

<!--en:a0bb0486-->
![错切矩阵 $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 作用于单位圆，从左至右读取：$\mathbf{V}^\top$ 旋转 $-58.3^\circ$，$\boldsymbol{\Sigma}$ 沿 $x$ 轴拉伸 $\varphi=1.618$ 倍、沿 $y$ 轴拉伸 $1/\varphi=0.618$ 倍，$\mathbf{U}$ 旋转 $31.7^\circ$。输入标架 $\{\mathbf{v}_i\}$ 与输出标架 $\{\mathbf{u}_i\}$ 不同。](../img/mdl-la-svd-action.svg)

<!--en:23e082e8-->
在 $n$ 维空间中，同样的三个阶段将单位球面变形为半轴为向量 $\sigma_i\mathbf{u}_i$ 的椭球。若只有 $r<n$ 个输入方向具有正奇异值，其余 $n-r$ 个方向便坍缩为零，其像是位于 $\mathbf{u}_1,\ldots,\mathbf{u}_r$ 张成空间内的扁平 $r$ 维椭球。

<!--en:7671f562-->
**紧凑形式与瘦形式**。设 $r$ 为正奇异值的个数（在 :numref:`subsec_mdl-svd-subspaces` 中我们将验证 $r$ 恰好等于 $\mathbf{A}$ 的秩）。$\boldsymbol{\Sigma}$ 中超出前 $r$ 行和列的所有元素均为零，因此与之配对的奇异向量对乘积毫无贡献。去掉这些零元素即得*紧凑 SVD*：$\mathbf{A}=\mathbf{U}_r\boldsymbol{\Sigma}_r\mathbf{V}_r^\top$，其中 $\mathbf{U}_r\in\mathbb{R}^{m\times r}$ 与 $\mathbf{V}_r\in\mathbb{R}^{n\times r}$ 保存前 $r$ 个奇异向量，$\boldsymbol{\Sigma}_r=\operatorname{diag}(\sigma_1,\ldots,\sigma_r)$。介于完整形式与紧凑形式之间的是*瘦 SVD*，即数值库按需返回的默认约简形式：它在 $\mathbf{U}$ 与 $\mathbf{V}$ 中保留 $\min(m,n)$ 列，并在 $r<\min(m,n)$ 时仍记录零奇异值。对秩为 2 的 $3\times2$ 矩阵，完整因子的形状为 $3\times3$、$3\times2$ 和 $2\times2$，而瘦因子的形状为 $3\times2$、$2\times2$ 和 $2\times2$（此处因矩阵列满秩，瘦形式与紧凑 SVD 一致）。只要矩阵非方阵，完整形式与瘦形式便不同；只要矩阵亏秩，瘦形式与紧凑形式便不同。:numref:`fig_mdl-la-svd-forms` 绘制了一个秩为 3 的 $6\times4$ 矩阵，此时三种形式各不相同。

<!--en:3e459e71-->
![秩为 $r$ 的 $m\times n$ 矩阵各 SVD 因子的形状，按 $m=6$、$n=4$、$r=3$ 的比例绘制：(a) 完整形式，(b) 瘦形式，(c) 紧凑形式，以及 (d) $r$ 个秩 1 项的并矢和。$\boldsymbol{\Sigma}$ 对角线上的实心方格为正奇异值，虚线方格为零奇异值。$\mathbf{U}$ 与 $\mathbf{V}^\top$ 的虚线部分只与 $\boldsymbol{\Sigma}$ 中的零相乘，因此更小的形式可以省去其中一部分而不改变乘积。](../img/mdl-la-svd-forms.svg)

<!--en:d0680536-->
**并矢和**。将紧凑 SVD 按列乘行展开，便把 $\mathbf{A}$ 写作秩 1 矩阵（常称*并矢*）的加权和：

<!--en:2ecf1d3f-->
每一项 $\mathbf{u}_i\mathbf{v}_i^\top$ 都是输出方向与输入方向的外积，由其奇异值加权，且各项已按权重从大到小排好序。对错切矩阵，有 $\mathbf{T}=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top+\varphi^{-1}\,\mathbf{u}_2\mathbf{v}_2^\top$，将其拆分为权重 $1.618$ 与权重 $0.618$ 的两块。只保留最重的若干项，正是 :numref:`subsec_mdl-eckart-young` 中低秩近似的思想。

<!--en:6c4b9b93-->
### 存在性

<!--en:4670fa6f-->
$\sigma_i$、$\mathbf{v}_i$ 与 $\mathbf{u}_i$ 从何而来，输出方向又为何恰好标准正交？:numref:`subsec_mdl-spectral-theorem` 的谱定理保证每个对称矩阵都有实特征值与标准正交特征基。我们可以将其应用于 *Gram 矩阵* $\mathbf{A}^\top\mathbf{A}$——即 $\mathbf{A}$ 各列之间点积构成的 $n\times n$ 矩阵。它既对称又半正定（:numref:`subsec_mdl-psd`），因为对任意向量 $\mathbf{x}$ 都有 $\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\|\mathbf{A}\mathbf{x}\|^2\ge0$。

<!--en:7a0e69fe-->
**:eqref:`eq_mdl-svd` 的证明（存在性）**。由谱定理，$\mathbf{A}^\top\mathbf{A}$ 拥有标准正交特征向量基 $\mathbf{v}_1,\ldots,\mathbf{v}_n$，对应特征值 $\lambda_1\ge\cdots\ge\lambda_n$。每个特征值都非负，因为 $\lambda_i=\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_i=\|\mathbf{A}\mathbf{v}_i\|^2$。定义

<!--en:41a4e115-->
因此奇异值是 Gram 矩阵特征值的平方根，$r$ 为其中正特征值的个数。对每个 $i\le r$，令 $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$。最关键的一步检验是这些推前得到的向量自动标准正交，这直接源于 $\mathbf{v}_j$ 是 $\mathbf{A}^\top\mathbf{A}$ 的特征向量且 $\mathbf{v}_i$ 标准正交：

<!--en:0ec35a98-->
由此，输入标架的标准正交性经由 $\mathbf{A}^\top\mathbf{A}$ 直接传递到了输出标架。接着核对维度。由于这 $r$ 个标准正交向量 $\mathbf{u}_1,\ldots,\mathbf{u}_r$ 位于 $\mathbb{R}^m$ 中，有 $r\le m$；又因特征值总数为 $n$，有 $r\le n$；因此 $r\le\min(m,n)$，且对所有 $i>r$ 有 $\lambda_i=0$。将 $\mathbf{u}_1,\ldots,\mathbf{u}_r$ 扩充为 $\mathbb{R}^m$ 的一组标准正交基 $\mathbf{u}_1,\ldots,\mathbf{u}_m$（例如对任意扩充施行 Gram–Schmidt 正交化）。对 $r<i\le n$，$\|\mathbf{A}\mathbf{v}_i\|^2=\lambda_i=0$，因此 $\mathbf{A}\mathbf{v}_i=\mathbf{0}$。逐列比较 $\mathbf{A}\mathbf{V}$ 与 $\mathbf{U}\boldsymbol{\Sigma}$：对 $i\le\min(m,n)$，$\mathbf{U}\boldsymbol{\Sigma}$ 的第 $i$ 列为 $\sigma_i\mathbf{u}_i$（当 $i>r$ 时为零），而对 $i>m$（此时 $\boldsymbol{\Sigma}$ 无对角元）为 $\mathbf{0}$。无论哪种情形，$\mathbf{A}\mathbf{V}$ 的第 $i$ 列都与 $\mathbf{U}\boldsymbol{\Sigma}$ 的第 $i$ 列一致。因此 $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$，右乘 $\mathbf{V}^\top=\mathbf{V}^{-1}$ 即得 $\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$。$\blacksquare$

<!--en:9d92fdeb-->
这个证明本身就是一套计算配方：将对称矩阵 $\mathbf{A}^\top\mathbf{A}$ 对角化，对特征值开方得到奇异值，再把特征向量经 $\mathbf{A}$ 映射过去即得左奇异向量。

<!--en:44f04639-->
让我们手算一遍错切矩阵，看清每一步操作。对 $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$，其 Gram 矩阵为 $\mathbf{T}^\top\mathbf{T}=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$。它的迹为 3、行列式为 1，因此特征多项式为 $\lambda^2-3\lambda+1$，特征值为 $(3\pm\sqrt5)/2$。引入满足 $\varphi^2=\varphi+1$ 的黄金比例 $\varphi=(1+\sqrt5)/2$，这两个特征值优雅地化简为 $\varphi^2$ 与 $\varphi^{-2}$。因此奇异值为 $\sigma_1=\varphi\approx1.618$ 与 $\sigma_2=1/\varphi\approx0.618$，二者之积为 $1=|\det\mathbf{T}|$。

<!--en:d8f7618b-->
现在求奇异向量。对第一右奇异向量 $(x,y)$，$(\mathbf{T}^\top\mathbf{T}-\varphi^2\mathbf{I})(x,y)=\mathbf{0}$ 的第一行给出 $(1-\varphi^2)x+y=0$；利用 $\varphi^2-1=\varphi$ 得 $y=\varphi x$，因此 $\mathbf{v}_1\propto(1,\varphi)$。施以 $\mathbf{T}$ 得 $\mathbf{T}(1,\varphi)=(1+\varphi,\varphi)=\varphi\,(\varphi,1)$，因此 $\mathbf{u}_1\propto(\varphi,1)$。两者的长度均为 $\sqrt{1+\varphi^2}=\sqrt{\varphi+2}$，从而 $\mathbf{v}_1\approx(0.526,0.851)$（倾角 $\arctan\varphi=58.3^\circ$），$\mathbf{u}_1\approx(0.851,0.526)$（倾角 $31.7^\circ$）。由正交性即得第二对奇异向量：$\mathbf{v}_2=(-\varphi,1)/\sqrt{\varphi+2}$ 与 $\mathbf{u}_2=(-1,\varphi)/\sqrt{\varphi+2}$，且因 $(1-\varphi)\varphi=-1$，确实满足 $\mathbf{T}\mathbf{v}_2=(1-\varphi,1)/\sqrt{\varphi+2}=\varphi^{-1}\mathbf{u}_2$。$\mathbf{V}$ 与 $\mathbf{U}$ 都是旋转矩阵 $\mathbf{R}_\theta=\left(\begin{smallmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{smallmatrix}\right)$，于是错切矩阵分解为

<!--en:47393a35-->
几何上，错切先将平面旋转 $-58.3^\circ$，再沿 $x$ 轴拉伸 $1.618$ 倍、沿 $y$ 轴拉伸 $0.618$ 倍，最后仅转回 $31.7^\circ$。两角之和为 $90^\circ$，因为 $\mathbf{u}_1$ 只是把 $\mathbf{v}_1$ 的两个坐标互换，这反映了交换矩阵 $\mathbf{J}=\left(\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right)$ 下的对称性 $\mathbf{T}^\top=\mathbf{J}\mathbf{T}\mathbf{J}$。

<!--en:36678fdf-->
NumPy 的 `np.linalg.svd` 是否与我们的手算结果一致？由于奇异向量仅在符号意义下唯一（:numref:`subsec_mdl-svd-uniqueness`），下面的代码单元将错切矩阵存为 `A`，并先固定符号使 $\mathbf{u}_1$ 位于第一象限且 $\mathbf{U}$ 为纯旋转矩阵。

<!--en:1e2c6b65-->
完全吻合：数值库返回的正是 $\varphi$、$1/\varphi$ 以及 :eqref:`eq_mdl-shear-svd` 中的两个旋转矩阵。

<!--en:88c7593a-->
同样的构造对长方形矩阵原封不动地适用。考虑行分别为 $(3,1)$、$(1,3)$ 和 $(0,2)$ 的 $3\times2$ 矩阵。它的 Gram 矩阵为 $\left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$，特征值为 $12\pm\sqrt{40}$。下一个代码单元直接执行证明中的三步（求 $\mathbf{A}^\top\mathbf{A}$ 的特征向量、开方，以及 $\mathbf{u}_i=\mathbf{A}\mathbf{v}_i/\sigma_i$），并与 `np.linalg.svd` 的结果对比。

<!--en:7c62d6a9-->
两条路径都得到 $\sigma_1=\sqrt{12+\sqrt{40}}\approx4.281$ 与 $\sigma_2=\sqrt{12-\sqrt{40}}\approx2.382$。正如证明所保证的那样，推前得到的向量 $\mathbf{u}_i$ 自动标准正交，且 $\mathbf{U}$ 与 $\mathbf{V}$ 在符号意义下均与库输出一致。

<!--en:a244dc02-->
### 唯一性与最大拉伸

<!--en:a52a07e5-->
矩阵的 SVD 唯一吗？奇异*值*总是唯一的，因为它们是 $\mathbf{A}^\top\mathbf{A}$ 特征值的平方根，而它完全由 $\mathbf{A}$ 决定。相比之下，奇异*向量*存在三种自由度：

<!--en:ceb306e0-->
* 对单重（无重复）的 $\sigma_i>0$，唯一的选择是同时翻转符号 $(\mathbf{u}_i,\mathbf{v}_i)\to(-\mathbf{u}_i,-\mathbf{v}_i)$。两个向量必须一起翻转，因为只翻一边会破坏 $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$。

<!--en:9390dce3-->
* 对下标集合为 $\mathcal{I}$ 的重奇异值 $\sigma>0$，各列 $\mathbf{V}_{\mathcal I}$ 可用任意同尺寸正交矩阵 $\mathbf{Q}$ 旋转为 $\mathbf{V}_{\mathcal I}\mathbf{Q}$，只要 $\mathbf{U}_{\mathcal I}$ 也用*同一个* $\mathbf{Q}$ 旋转以保持 $\mathbf{U}_{\mathcal I}=\mathbf{A}\mathbf{V}_{\mathcal I}/\sigma$。

<!--en:e4ef4b12-->
* 对 $\sigma=0$，零空间向量 $\mathbf{v}_{r+1},\ldots,\mathbf{v}_n$ 与左零空间向量 $\mathbf{u}_{r+1},\ldots,\mathbf{u}_m$ 可以彼此完全独立地旋转，因为它们不出现在并矢和 :eqref:`eq_mdl-svd-dyadic` 中。

<!--en:c52651fe-->
这种自由度解释了为什么两个数值库——甚至同一个库在两台不同机器上——可能返回符号相反的奇异向量，也解释了为什么我们的代码单元在打印向量前都会先固定符号约定。

<!--en:96cb4a17-->
除了分解 $\mathbf{A}$ 之外，最大奇异值还有直接的几何含义：它是 $\mathbf{A}$ 拉伸任意单位向量的最大倍数，

<!--en:544416cb-->
这直接源于 :numref:`subsec_mdl-rayleigh` 中的 Rayleigh 命题：在所有单位向量 $\mathbf{x}$ 上，对称矩阵 $\mathbf{S}$ 的二次型 $\mathbf{x}^\top\mathbf{S}\mathbf{x}$ 在主特征向量处取最大值，且最大值等于主特征值。取 $\mathbf{S}=\mathbf{A}^\top\mathbf{A}$，可见 $\|\mathbf{A}\mathbf{x}\|^2=\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$ 在 $\mathbf{x}=\mathbf{v}_1$ 处取得最大值 $\lambda_1=\sigma_1^2$。因此 $\sigma_1$ 恰好就是 :numref:`sec_linear-algebra` 中的谱范数 $\|\mathbf{A}\|_2$：对错切矩阵，没有任何单位向量被拉伸超过 $\varphi=1.618$ 倍，而 $\mathbf{v}_1$ 恰好达到这一拉伸。排除先前的右奇异向量后，其余奇异值求解的是同一个最大化问题，这一过程称为*降阶*（deflation）：$\sigma_k=\max\{\|\mathbf{A}\mathbf{x}\| : \|\mathbf{x}\|=1,\ \mathbf{x}\perp\mathbf{v}_1,\ldots,\mathbf{v}_{k-1}\}$。事实上，练习 :exref:`ex_mdl-svd-low-rank-norms-singular-values`a 反过来利用这一逻辑，仅凭最大拉伸而不借助谱定理便构造出了整个 SVD。

<!--en:f6f86406-->
### 奇异值与特征值

<!--en:4d90fcfb-->
奇异值与特征值有何关联？将 :eqref:`eq_mdl-svd` 代入两个 Gram 矩阵，并利用 $\mathbf{U}^\top\mathbf{U}=\mathbf{I}$ 与 $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$，得

<!--en:d41030c0-->
两个式子都是对称特征分解：右奇异向量是 $\mathbf{A}^\top\mathbf{A}$ 的特征向量，左奇异向量是 $\mathbf{A}\mathbf{A}^\top$ 的特征向量，而平方 $\sigma_i^2$ 是两个 Gram 矩阵共享的非零特征值。当 $\mathbf{A}$ 为对称半正定矩阵时，其 SVD 与特征分解完全重合，且 $\mathbf{U}=\mathbf{V}$。

<!--en:e2f37a27-->
但对其他任意矩阵，两种分解并不相同，把奇异值等同于特征值模长是一个常见误区。以本章贯穿示例矩阵 $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 为例，其特征值为 $2\pm i$，模长均为 $\sqrt5\approx2.236$（:numref:`sec_mdl-eigendecompositions`）。而其 Gram 矩阵 $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ 的迹为 15、行列式为 25，给出 $\sigma_{1,2}^2=(15\pm5\sqrt5)/2$，从而 $\sigma_{1,2}=(5\pm\sqrt5)/2\approx3.618,\,1.382$，与 $2.236$ 相去甚远。不过，对每个方阵，有一条简洁恒等式把这两组数联系在一起：

<!--en:ed9397d1-->
第一个等号成立是因为正交矩阵的行列式为 $\pm1$，第二个等号成立是因为行列式等于所有特征值之积。对具有公共模长 $|\lambda|$ 的共轭特征值对的 $2\times2$ 矩阵，这迫使 $|\lambda|=\sqrt{\sigma_1\sigma_2}$；此处确实有 $\sqrt{3.618\cdot1.382}=\sqrt5$。该恒等式也重现了 :numref:`sec_mdl-linear-maps` 中行列式的体积解释：旋转保持面积，因此对角拉伸 $\boldsymbol{\Sigma}$ 承担了全部面积变化，我们的贯穿矩阵将单位正方形映射到面积为 $3.618\cdot1.382=5$ 的平行四边形。

<!--en:94ab5a4e-->
**实践中的 SVD 计算**。虽然存在性证明从 $\mathbf{A}^\top\mathbf{A}$ 构造了 SVD，但数值库从不显式形成这一乘积。形成 $\mathbf{A}^\top\mathbf{A}$ 会使条件数平方（:numref:`subsec_mdl-condition-number`），在浮点运算中可能直接淹没较小的奇异值。相反，数值库直接对 $\mathbf{A}$ 施加正交变换将其约化为双对角形式（Golub–Kahan 双对角化），再对该双对角矩阵对角化 :cite:`Golub.Van-Loan.1996`。

<!--en:a148c0ea-->
### 四个基本子空间

<!--en:739aeb42-->
$\mathbf{A}$ 将哪些输入压缩为零，又能到达哪些输出？在 :numref:`sec_mdl-linear-maps` 中，我们把这两个集合命名为零空间与列空间，并将秩定义为线性无关列的个数。由于 $\mathbf{U}$ 与 $\mathbf{V}$ 可逆，乘以它们不改变任何维数，因此 $\operatorname{rank}\mathbf{A}=\operatorname{rank}\boldsymbol{\Sigma}$，即非零对角元素的个数：

<!--en:37dfcf75-->
换言之，秩统计的是未被压扁而存活下来的方向数。配合舍入容差（见下文），统计奇异值是确定秩在数值上最可靠的方法。它比高斯消元开销更高，但稳定性远胜后者：任何扰动 $\mathbf{E}$（例如浮点舍入误差）对单个奇异值的偏移都不超过 $\|\mathbf{E}\|_2$（:numref:`subsec_mdl-eckart-young` 中的 Weyl 不等式）。因此大奇异值与极小奇异值之间的清晰间隙是值得信赖的。

<!--en:8c328207-->
更妙的是，在下标 $r$ 处切分奇异向量，即可直接由并矢和 :eqref:`eq_mdl-svd-dyadic` 给出 $\mathbf{A}$ 全部四个基本子空间的显式标准正交基：

<!--en:b076611e-->
* $\mathbf{A}$ 的**列空间**（值域）为 $\operatorname{span}\{\mathbf{u}_1,\ldots,\mathbf{u}_r\}$，因为每个输出 $\mathbf{A}\mathbf{x}=\sum_{i\le r}\sigma_i(\mathbf{v}_i^\top\mathbf{x})\mathbf{u}_i$ 都是这些向量的线性组合，且每个基向量都能通过 $\mathbf{u}_i=\mathbf{A}(\mathbf{v}_i/\sigma_i)$ 达到。

<!--en:0e5550ad-->
* $\mathbf{A}$ 的**零空间**为 $\operatorname{span}\{\mathbf{v}_{r+1},\ldots,\mathbf{v}_n\}$，因为由同一公式，$\mathbf{A}\mathbf{x}=\mathbf{0}$ 成立当且仅当对每个 $i\le r$ 有 $\mathbf{v}_i^\top\mathbf{x}=0$（$\mathbf{u}_i$ 线性无关且 $\sigma_i$ 为正），即 $\mathbf{x}$ 与 $\mathbf{v}_1,\ldots,\mathbf{v}_r$ 正交。

<!--en:fa36ab35-->
* **行空间**（$\mathbf{A}^\top$ 的列空间）为 $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_r\}$，**左零空间**（$\mathbf{A}^\top$ 的零空间）为 $\operatorname{span}\{\mathbf{u}_{r+1},\ldots,\mathbf{u}_m\}$，只需将上述两条论证应用于 $\mathbf{A}^\top=\mathbf{V}\boldsymbol{\Sigma}^\top\mathbf{U}^\top$（它只是互换了 $\mathbf{u}_i$ 与 $\mathbf{v}_i$ 的角色）。

<!--en:d299833e-->
这为任意线性映射勾勒出一幅极其清澈的图景。输入空间分裂为两个正交部分：$r$ 维行空间与 $(n-r)$ 维零空间。同样，输出空间分裂为 $r$ 维列空间与 $(m-r)$ 维左零空间。在行空间上，$\mathbf{A}$ 将每个 $\mathbf{v}_i$ 映到 $\sigma_i\mathbf{u}_i$，构成到列空间的一一双射；而零空间中的一切都被映到零。

<!--en:cfd22fc9-->
为在最简单的非平凡例子上直观看到这一点，考虑 :numref:`sec_mdl-linear-maps` 中的奇异矩阵 $\mathbf{B}=\left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$。其 Gram 矩阵 $\left(\begin{smallmatrix}20&10\\10&5\end{smallmatrix}\right)$ 的特征值为 25 与 0，因此 $\sigma_1=5$、$\sigma_2=0$、$r=1$。四个子空间分别是由以下向量张成的直线：

<!--en:32931c56-->
这里列空间是沿 $\mathbf{u}_1$ 的直线 $y=2x$，左零空间是沿 $\mathbf{u}_2$ 的垂直直线。在输入平面上，零空间是沿 $(1,-2)$ 的直线，垂直于张成行空间的行向量 $(2,1)$。:numref:`fig_mdl-la-svd-subspaces` 展示了一般几何图景；正如我们在 :numref:`subsec_mdl-pseudoinverse` 中将看到的，伪逆不过是将行空间到列空间的这一双射反向运行。

<!--en:5f330662-->
![四个基本子空间。$\mathbf{A}$ 通过 $\mathbf{v}_i\mapsto\sigma_i\mathbf{u}_i$ 将行空间 $\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_r\}$ 一一映射到列空间 $\operatorname{span}\{\mathbf{u}_1,\dots,\mathbf{u}_r\}$，并将零空间映射到零。伪逆 $\mathbf{A}^{+}$（虚线）反向运行该映射 $\sigma_i\mathbf{u}_i\mapsto\mathbf{v}_i$，并将左零空间映射到零。](../img/mdl-la-svd-subspaces.svg)

<!--en:4cc5fccf-->
**数值秩**。在浮点运算中，数学上亏秩的矩阵并不能指望其奇异值严格等于零；舍入误差通常会留下量级为 $\epsilon_{\text{mach}}\sigma_1$ 的微小值。因此实践中需要用阈值判定秩。NumPy 的 `np.linalg.matrix_rank` 统计大于 $\sigma_1\max(m,n)\,\epsilon_{\text{mach}}$ 的奇异值个数，这一容差随最大奇异值与矩阵尺寸自然缩放。让我们看看一个秩为 2 的 $4\times4$ 矩阵的“零”奇异值实际上长什么样。

<!--en:f4dd954c-->
有两个奇异值为 1 量级，其余两个则是纯舍入噪声：$10^{-15}$ 或更小，远低于容差。舍入偶尔可能让其中一个恰好为零，但极少让两个同时为零。因此数精确零会错报秩，而阈值法则准确恢复了真实秩 2。

<!--en:0074b762-->
## 低秩近似

<!--en:a314113a-->
### 最佳低秩近似

<!--en:d86b51f8-->
现在我们可以回到本节开头的猫照片：应当保留哪二十个秩 1 成分？并矢和 :eqref:`eq_mdl-svd-dyadic` 已经将 $\mathbf{A}$ 的各个成分按权重从大到小排好序，最自然的候选便是保留前 $k$ 项。这就得到*截断 SVD*：

<!--en:aa89522a-->
矩阵 $\mathbf{A}_k$ 的秩至多为 $k$，存储它只需 $k$ 个奇异值、$k$ 个长度为 $m$ 的列向量和 $k$ 个长度为 $n$ 的列向量，共计 $k(m+n+1)$ 个数，而非 $mn$ 个。对我们那张 $400\times500$ 的照片取 $k=20$，只需 200,000 个数中的 18,020 个。随即浮现两个问题：近似误差有多大？是否存在某个更巧妙的秩 $k$ 矩阵能做得更好？

<!--en:93f91be8-->
**用奇异值表示矩阵范数**。为度量近似误差，我们需要矩阵范数。:numref:`sec_linear-algebra` 中的 Frobenius 范数 $\|\mathbf{A}\|_F^2=\sum_{ij}a_{ij}^2$ 对 $\mathbf{A}$ 各列的平方长度求和，而这些平方长度正是 $\mathbf{A}^\top\mathbf{A}$ 的对角元素；因此 $\|\mathbf{A}\|_F^2=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$。代入 SVD 并利用迹的循环不变性（:numref:`sec_mdl-linear-maps`）把 $\mathbf{V}$ 移到另一侧，可得

<!--en:66067072-->
可见 Frobenius 范数就是奇异值平方和的平方根，由此立即可知在任意一侧乘以正交矩阵都不会改变它。对错切矩阵，有 $1+1+0+1=3=\varphi^2+\varphi^{-2}$。与此同时，由 :eqref:`eq_mdl-sigma1-variational`，谱范数就是最大奇异值 $\|\mathbf{A}\|_2=\sigma_1$。

<!--en:c18b13f4-->
既然两种范数都用奇异值表示出来了，我们便可陈述线性代数的核心近似定理。

<!--en:93d32511-->
**定理（Eckart–Young–Mirsky）**。*令 $i>r$ 时 $\sigma_i=0$。对任意 $k\ge0$，秩不超过 $k$ 的矩阵所能达到的最小谱范数误差为*

<!--en:2208ecb1-->
*而最小平方 Frobenius 误差为 $\min_{\operatorname{rank}\mathbf{B}\le k}\|\mathbf{A}-\mathbf{B}\|_F^2=\sum_{i>k}\sigma_i^2$。两个最小值均在截断 SVD $\mathbf{B}=\mathbf{A}_k$ 处取得。*

<!--en:d4bf4831-->
简言之，无论在哪种范数下，没有任何秩 $k$ 矩阵能胜过截断 SVD：最佳秩 $k$ 近似的误差在谱范数下等于被丢弃的第一个奇异值，在 Frobenius 范数下等于所有被丢弃奇异值的总能量。Eckart 与 Young 证明了 Frobenius 情形 :cite:`Eckart.Young.1936`，Mirsky 随后将其推广到所有在左右正交乘法下不变的范数 :cite:`Mirsky.1960`。我们先证谱范数界；Frobenius 界随后只需借助同一论证直接产出的一个额外工具——Weyl 不等式——便水到渠成。

<!--en:fcfbd92f-->
在写一般证明之前，先想象 $n=3$ 且 $k=1$。任意秩 1 矩阵 $\mathbf{B}$ 都将整张输入平面压扁为零，而 $\mathbf{A}$ 的前两个右奇异向量张成另一张平面。在 $\mathbb{R}^3$ 中，过原点的两张平面至少交于一条直线。沿这条直线，$\mathbf{B}$ 输出为零，而 $\mathbf{A}$ 将每个向量至少拉伸 $\sigma_2$ 倍，因此 $\mathbf{A}-\mathbf{B}$ 必将某个单位向量至少拉伸 $\sigma_2$ 倍（:numref:`fig_mdl-la-svd-dimension-count`）。下面的证明只是把这一维数计数推广到 $n$ 维。

<!--en:c04b9e2f-->
![$n=3$、$k=1$ 时 Eckart–Young 定理背后的维数计数：平面 $\ker\mathbf{B}$ 与前两个右奇异向量张成的平面必交于一条直线。在该直线上 $\mathbf{B}$ 为零，而 $\mathbf{A}$ 仍至少拉伸 $\sigma_2$ 倍。](../img/mdl-la-svd-dimension-count.svg)

<!--en:900e34e7-->
**证明（谱范数）**。*首先，截断达到 $\sigma_{k+1}$*。残差 $\mathbf{A}-\mathbf{A}_k=\sum_{i>k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ 本身已是紧凑 SVD 形式，最大奇异值为 $\sigma_{k+1}$，因此由 :eqref:`eq_mdl-sigma1-variational` 有 $\|\mathbf{A}-\mathbf{A}_k\|_2=\sigma_{k+1}$。同样，由 :eqref:`eq_mdl-frobenius-singular` 有 $\|\mathbf{A}-\mathbf{A}_k\|_F^2=\sum_{i>k}\sigma_i^2$。

<!--en:7357527d-->
*其次，没有秩不超过 $k$ 的矩阵能做得更好*。若 $k\ge r$，误差为零，无需证明；故设 $k<r$ 且 $\operatorname{rank}\mathbf{B}\le k$。由秩–零度定理（:numref:`sec_mdl-linear-maps`），零空间 $\mathcal{K}=\ker\mathbf{B}$ 的维数至少为 $n-k$。同时，前 $k+1$ 个右奇异向量的张成 $\mathcal{V}=\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_{k+1}\}$ 维数为 $k+1$。由于这两维数之和大于 $n$，两个子空间必共享一个非零向量：

<!--en:adafd794-->
其中等号为两个子空间的维数公式，不等号利用了 $\dim(\mathcal{K}+\mathcal{V})\le n$。（为验证维数公式，将 $\mathcal{K}\cap\mathcal{V}$ 的一组基分别扩充为 $\mathcal{K}$ 的基与 $\mathcal{V}$ 的基；合并后的向量线性无关、张成 $\mathcal{K}+\mathcal{V}$，且个数为 $\dim\mathcal{K}+\dim\mathcal{V}-\dim(\mathcal{K}\cap\mathcal{V})$。）任取单位向量 $\mathbf{x}\in\mathcal{K}\cap\mathcal{V}$，将其展开为 $\mathbf{x}=\sum_{i\le k+1}c_i\mathbf{v}_i$（$\sum_i c_i^2=1$）。此时 $\mathbf{B}\mathbf{x}=\mathbf{0}$，再利用 $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ 与 $\mathbf{u}_i$ 的标准正交性，得

<!--en:45c3494d-->
因此 $\|\mathbf{A}-\mathbf{B}\|_2\ge\|(\mathbf{A}-\mathbf{B})\mathbf{x}\|=\|\mathbf{A}\mathbf{x}\|\ge\sigma_{k+1}$。$\blacksquare$

<!--en:f49f1112-->
其中的几何道理值得用一句话重申：任何秩 $k$ 竞争矩阵 $\mathbf{B}$ 必然会湮灭前 $k+1$ 个右奇异向量张成空间中的至少一个方向，而 $\mathbf{A}$ 会把该空间中的每个方向都至少拉伸 $\sigma_{k+1}$ 倍。对 $k=1$ 时的错切矩阵 $\mathbf{T}$，截断 $\mathbf{T}_1=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}\varphi&\varphi^2\\1&\varphi\end{smallmatrix}\right)\approx\left(\begin{smallmatrix}0.724&1.171\\0.447&0.724\end{smallmatrix}\right)$ 在两种范数下的误差均为 $1/\varphi=0.618$（残差秩为 1，因此其谱范数与 Frobenius 范数相等），且没有秩 1 矩阵能更接近。

<!--en:6c64e862-->
为了补全 Frobenius 范数下的定理，我们先从刚证完的谱范数界中收获一条一般扰动不等式。

<!--en:0f64085d-->
**引理（奇异值的 Weyl 不等式）**。*对任意两个同形状矩阵 $\mathbf{X},\mathbf{Y}$ 及满足 $i+j-1\le\min(m,n)$ 的下标 $i,j\ge1$，有*

<!--en:f2c571f5-->
**证明**。设 $\mathbf{X}_{i-1}$ 与 $\mathbf{Y}_{j-1}$ 为截断 SVD :eqref:`eq_mdl-truncated-svd`（其中 $\mathbf{X}_0=\mathbf{0}$）。它们的和 $\mathbf{X}_{i-1}+\mathbf{Y}_{j-1}$ 秩至多为 $i+j-2$，因此对 $\mathbf{X}+\mathbf{Y}$ 取 $k=i+j-2$ 应用谱范数下界，得 $\sigma_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\|\mathbf{X}+\mathbf{Y}-\mathbf{X}_{i-1}-\mathbf{Y}_{j-1}\|_2$。由三角不等式与 Eckart–Young 的可达性部分，右边至多为 $\|\mathbf{X}-\mathbf{X}_{i-1}\|_2+\|\mathbf{Y}-\mathbf{Y}_{j-1}\|_2=\sigma_i(\mathbf{X})+\sigma_j(\mathbf{Y})$。$\blacksquare$

<!--en:b4337401-->
换言之，给 $\mathbf{X}$ 加上 $\mathbf{Y}$ 至多把第 $(i+j-1)$ 个奇异值抬高到比 $\mathbf{X}$ 的第 $i$ 个奇异值多 $\sigma_j(\mathbf{Y})$。取 $j=1$ 并双向应用该不等式，可知用 $\mathbf{Y}$ 扰动矩阵时，任何奇异值的移动都不超过 $\|\mathbf{Y}\|_2$ :cite:`Horn.Johnson.2012`；练习 :exref:`ex_mdl-svd-low-rank-weyl-perturbation` 展开了具体细节。

<!--en:d75344c7-->
**证明（Frobenius 范数）**。取 $\mathbf{X}=\mathbf{A}-\mathbf{B}$、$\mathbf{Y}=\mathbf{B}$ 及 $j=k+1$ 应用 Weyl 引理。由于 $\operatorname{rank}\mathbf{B}\le k$，有 $\sigma_{k+1}(\mathbf{B})=0$，于是对任意 $i\ge1$ 得 $\sigma_{k+i}(\mathbf{A})\le\sigma_i(\mathbf{A}-\mathbf{B})$。两边平方并对 $i$ 求和，再应用 :eqref:`eq_mdl-frobenius-singular`，得

<!--en:5abcff95-->
而截断 $\mathbf{A}_k$ 恰好达到该下界。$\blacksquare$

<!--en:1cadbd57-->
**极小解的唯一性**。两种范数之间存在一处微妙差异。在谱范数下，只要 $k\ge1$ 且 $\sigma_{k+1}>0$，最佳秩 $k$ 近似就绝不唯一：对 $\mathbf{A}=\operatorname{diag}(3,2,1)$ 与 $k=1$，所有满足 $|t|\le1$ 的矩阵 $\mathbf{B}=\operatorname{diag}(3+t,0,0)$ 都给出 $\|\mathbf{A}-\mathbf{B}\|_2=\max(|t|,2,1)=2=\sigma_2$。相反，在 Frobenius 范数下，只要 $\sigma_k>\sigma_{k+1}$ 或 $\sigma_{k+1}=0$（此时 $\mathbf{A}_k=\mathbf{A}$），$\mathbf{A}_k$ 就是*唯一*极小解 :cite:`Golub.Van-Loan.1996`。这种唯一性也是下文主成分分析采用 Frobenius 范数建模的原因之一。

<!--en:c4480424-->
现在让我们在 $400\times500$ 的猫照片上检验这一定理。Eckart–Young 将每次截断的谱误差锁定为 $\sigma_{k+1}$，但它并未告诉我们真实图像的奇异值衰减有多快，也没说自然的秩 $k$ 竞争方法表现会差多少。下面的代码单元载入 `img/cat1.jpg`，使用红、绿、蓝的标准亮度权重将其转为灰度图，并用 `np.einsum` 构造截断（它把输入相乘并对箭头后省略的所有下标求和；由于 `Vt` 的第 $i$ 行是 $\mathbf{v}_i^\top$，`'i,mi,in->mn'` 计算的正是并矢和）。

<!--en:ae5b5bb0-->
正如定理所保证的，每个秩下的谱误差都等于 $\sigma_{k+1}$，而秩 20 仅用 9% 的存储量便达到 8% 的相对误差。在 :numref:`fig_mdl-la-eckart-young` 中，猫在秩 1 时是一团明亮的模糊影像，在秩 5 时已可辨认出伸着四只爪子的轮廓，到秩 20 时则清晰呈现出一只仰卧的猫。左图揭示了为何寥寥几项就已足够：在前一百个下标范围内，奇异值大致按幂律衰减 $\sigma_i\propto i^{-1.1}$。

<!--en:af0703e5-->
![$400\times500$ 照片上的 Eckart–Young 定理。左：奇异值大致按幂律下降（双对数坐标；阴影带标出秩 20 面板中保留的二十项）。右：各截断 $\mathbf{A}_k$ 及其相对 Frobenius 误差与所存原始数值比例 $k(m+n+1)/mn$。](../img/mdl-la-eckart-young.svg)

<!--en:b59687a6-->
**能量比**。Frobenius 误差公式为选择 $k$ 提供了实用准则。秩 $k$ 截断保留的总平方“能量” $\sum_i\sigma_i^2$ 占比为

<!--en:89a75956-->
这意味着相对 Frobenius 误差等于 1 减去能量比的平方根。因此，保留 95% 的能量对应 $\sqrt{0.05}\approx22\%$ 的相对误差，而保留 99% 则将误差压低至 10%。不过解读这一比值时必须小心。在这张照片上，仅 $\sigma_1^2$ 就占了 89% 的能量，因为常数图像秩为 1（所有行相同），而照片的平均亮度很高，第一个并矢主要捕捉的就是这一均值。秩 4 便已保留 95% 的能量（相对误差 21%），但一旦减去平均像素值，达到 95% 就需要秩 8 而非 4（我们将在 :numref:`subsec_mdl-spectrum-control` 中验证）。务必检查 $\sigma_1$ 是否被非零均值主导，或像主成分分析那样先减去均值。

<!--en:36b18338-->
为观察 Eckart–Young 相比朴素秩 20 方案节省了多少误差，代码单元最后几行选出照片中范数最大的 20 个真实列，并将每一列投影到它们的张成空间（这也是 CUR 分解的思想，即用矩阵自身行列的子集来近似矩阵）。它的相对误差为 0.31，几乎是截断 SVD 的 0.08 的四倍。

<!--en:d2716bb4-->
**截断即去噪**。压缩并非截断 SVD 的唯一用途，去噪是另一大用途。设观测到的 $m\times n$ 矩阵（$m\le n$）由低秩信号加随机噪声组成，即 $\mathbf{A}=\mathbf{B}+\mathbf{N}$，其中 $\mathbf{N}$ 的元素独立、均值零、标准差为 $\sigma_{\text{noise}}$。将 :numref:`subsec_mdl-sample-covariance-mp` 的 Marchenko–Pastur 定律应用于 $\mathbf{N}\mathbf{N}^\top/n$，大型噪声矩阵的奇异值集中在区间 $[(\sqrt n-\sqrt m)\sigma_{\text{noise}},(\sqrt n+\sqrt m)\sigma_{\text{noise}}]$ 内。奇异值显著高出上边界的信号成分会清晰地从噪声谱体中脱颖而出，而较弱的成分则会淹没其中。对噪声水平已知的方阵，Gavish 与 Donoho 证明渐近最优硬阈值为 $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}\approx2.309\sqrt n\,\sigma_{\text{noise}}$，略高于噪声边界 $2\sqrt n\,\sigma_{\text{noise}}$ :cite:`Gavish.Donoho.2014`。练习 :exref:`ex_mdl-svd-low-rank-optimal-hard-threshold` 推导了常数 $4/\sqrt3$。

<!--en:d5af3c15-->
### 主成分分析

<!--en:713127de-->
假设给定一个数据集，其样本构成矩阵 $\mathbf{X}\in\mathbb{R}^{n\times d}$ 的各行，共 $n$ 个数据点、$d$ 个特征。数据的绝大部分变化往往集中在寥寥几个方向上。自然浮现两个问题：哪个单位方向捕获的数据方差最大？哪个 $k$ 维仿射子空间能以最小平方误差近似这些点？令人惊喜的是，两个问题的答案完全相同，正是中心化数据的截断 SVD。

<!--en:b9629589-->
**中心化**。先固定任意一个带有正交投影阵 $\mathbf{P}$ 的 $k$ 维子空间，问哪一个偏移 $\mathbf{c}$ 使总平方重建误差 $\sum_i\|(\mathbf{I}-\mathbf{P})(\mathbf{x}_i-\mathbf{c})\|^2$ 最小。该目标是关于 $\mathbf{c}$ 的凸二次函数，其梯度 $-2(\mathbf{I}-\mathbf{P})\sum_i(\mathbf{x}_i-\mathbf{c})$ 在样本均值 $\mathbf{c}=\bar{\mathbf{x}}$ 处为零，且与 $\mathbf{P}$ 无关。因此最佳仿射子空间总是经过样本均值，我们便先对数据做*中心化*：$\tilde{\mathbf{X}}=\mathbf{X}-\mathbf{1}\bar{\mathbf{x}}^\top$。其经验协方差是对称半正定矩阵 $\mathbf{C}=\tfrac1n\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$。（改用无偏因子 $\tfrac1{n-1}$ 只是将所有特征值同比例缩放，既不改变主方向，也不改变它们解释的方差比例。）

<!--en:8c725c8f-->
**命题（基于 Rayleigh 商的 PCA）**。*在所有单位向量 $\mathbf{w}$ 中，投影方差 $\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$ 由 $\mathbf{C}$ 的主特征向量——即 $\tilde{\mathbf{X}}$ 的第一右奇异向量 $\mathbf{v}_1$——最大化，最大方差为 $\sigma_1^2/n$。*

<!--en:bb618499-->
**证明**。将中心化数据点投影到 $\mathbf{w}$ 上得到标量坐标 $\tilde{\mathbf{x}}^\top\mathbf{w}$，其经验方差为 $\tfrac1n\sum_i(\tilde{\mathbf{x}}_i^\top\mathbf{w})^2=\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$。由 :numref:`subsec_mdl-rayleigh` 中的 Rayleigh 命题，该二次型在 $\mathbf{C}$ 的主特征向量处取最大值 $\lambda_1(\mathbf{C})$。由 :eqref:`eq_mdl-svd-gram`，$\mathbf{C}=\tfrac1n\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$，因此 $\mathbf{C}$ 的特征向量就是 $\tilde{\mathbf{X}}$ 的右奇异向量 $\mathbf{v}_i$，特征值为 $\sigma_i^2/n$。$\blacksquare$

<!--en:f94c8024-->
在与 $\mathbf{v}_1$ 正交的所有单位向量中，方差由 $\mathbf{v}_2$ 最大化；如此归纳下去便得到前 $k$ 个*主方向* $\mathbf{v}_1,\ldots,\mathbf{v}_k$，第 $i$ 个主成分解释的方差为 $\sigma_i^2/n$。再检查重建误差：将每个中心化点投影到 $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_k\}$ 等价于用 $\mathbf{V}_k\mathbf{V}_k^\top$ 右乘 $\tilde{\mathbf{X}}$。由于 $\mathbf{V}^\top\mathbf{V}_k$ 选出单位矩阵的前 $k$ 列，有

<!--en:e55917e2-->
因此，投影到前 $k$ 个主方向上与对中心化数据取秩 $k$ 截断 SVD 完全等价。由 Frobenius 范数下的 Eckart–Young 定理，没有任何其他投影——事实上没有任何其他秩 $k$ 矩阵——能以更小的平方误差重建中心化数据点。被丢弃的方差 $\sum_{i>k}\sigma_i^2/n$ 等于均方重建误差，而解释方差比正是 $\tilde{\mathbf{X}}$ 的能量比 :eqref:`eq_mdl-energy-ratio`。

<!--en:ace4706c-->
:numref:`fig_mdl-la-pca` 展示了一团 300 个点的点云，沿旋转了 $\pi/5=36^\circ$ 的两轴标准差分别为 3 和 0.8，图中同时画出了两条主轴。在总体中，第一方向占据 $9/9.64\approx93.4\%$ 的方差并与长轴对齐。下面的代码单元检验 300 个点的有限样本能在多大精度上恢复这些数值。

<!--en:45926ed7-->
![中心位于 $(1,0.6)$、沿旋转 $36^\circ$ 坐标轴标准差为 3 与 0.8 的 300 点点云，以及从均值出发绘制的两条主轴，各长两倍标准差 $2\sigma_i/\sqrt{n}$。第一主轴指向方差最大的方向。](../img/mdl-la-pca.svg)

<!--en:eb56a887-->
在多次随机抽样中，第一主方向大约解释 91% 至 95% 的方差，且方向落在真实长轴的几度以内。然而，如果我们忘记对数据中心化，一旦均值偏移量超过点云的散布尺度，第一奇异向量就会转向点云的均值方向；此时它刻画的是点云*在哪里*，而非它*如何变化*。练习 :exref:`ex_mdl-svd-low-rank-centering-pca` 定量分析了这一效应。

<!--en:cb16e640-->
## 用 SVD 求解线性方程组

<!--en:a8b1ed70-->
### 伪逆与最小二乘

<!--en:4e9c3e4a-->
方程个数多于未知数的线性方程组 $\mathbf{A}\mathbf{x}=\mathbf{b}$ 通常没有精确解，而方程个数少于未知数的则有无穷多解。在这两种情况下，我们都寻找 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中引入的最小二乘解（这里用 $\mathbf{b}$ 代替 $\mathbf{y}$ 表示目标向量），

<!--en:95b8d1f1-->
且每当有多个 $\mathbf{x}$ 达到相同的最小残差时，我们选择范数最小的那个。

<!--en:5f298f1e-->
先看最简单的欠定示例：两个未知数的单个方程 $x_1+x_2=2$。它的解构成整条直线，直线上各点残差均为零。我们应当选取直线上的哪一点？此处 $\mathbf{A}=(1\;\;1)$，它有一个非零奇异值 $\sigma_1=\sqrt2$，右奇异向量为 $\mathbf{v}_1=(1,1)/\sqrt2$，左奇异向量为 $u_1=1$。该方程将 $\mathbf{x}$ 沿 $\mathbf{v}_1$ 方向的坐标固定为 $\sqrt2$，而沿零空间方向 $\mathbf{v}_2=(1,-1)/\sqrt2$ 的坐标完全不影响残差。将这一自由坐标置零即得 $(1,1)$——原点到该直线的垂足，范数为 $\sqrt2$；其余任意解 $(1+t,1-t)$ 的平方范数 $2+2t^2$ 都严格更大（:numref:`fig_mdl-la-min-norm`）。

<!--en:b8a0c51e-->
![一个方程、两个未知数的最小二乘。直线上的每一点都满足 $x_1+x_2=2$；伪逆返回离原点最近的一点，即垂足。](../img/mdl-la-min-norm.svg)

<!--en:1f796974-->
一般规则只需将每个非零奇异值取倒数，并将正交因子转置。$\mathbf{A}$ 的 *Moore–Penrose 伪逆*定义为

<!--en:63f78361-->
其中 $\boldsymbol{\Sigma}^{+}$ 的形状为 $n\times m$，即 $\boldsymbol{\Sigma}$ 的转置形状。几何上，$\mathbf{A}^{+}$ 逆转所有可以逆转的拉伸，并将左零空间映到零。对错切矩阵，$\mathbf{T}^{+}=\mathbf{T}^{-1}=\left(\begin{smallmatrix}1&-1\\0&1\end{smallmatrix}\right)$；对 $\mathbf{A}=(1\;\;1)$，$\mathbf{A}^{+}=\mathbf{v}_1\sigma_1^{-1}u_1=(\tfrac12,\tfrac12)^\top$，因此 $\mathbf{A}^{+}\cdot2=(1,1)$。

<!--en:81e3b766-->
**命题（最小范数最小二乘解）**。*在所有使 $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|$ 最小的向量中，范数最小者唯一，即 $\hat{\mathbf{x}}=\mathbf{A}^{+}\mathbf{b}$。*

<!--en:e0de77af-->
**证明**。做奇异基下的变量替换 $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ 与 $\mathbf{c}=\mathbf{U}^\top\mathbf{b}$。由于 $\mathbf{U}$ 正交，它保持欧氏范数，于是

<!--en:0e7f86a1-->
旋转到奇异基下使方程组解耦为彼此独立的标量方程。令 $i\le r$ 时 $y_i=c_i/\sigma_i$，即可逐项最小化第一个求和。第二个求和是固定常数，即 $\mathbf{b}$ 落在列空间之外的分量，任何 $\mathbf{x}$ 都无法减小它。与此同时，$i>r$ 的坐标 $y_i$ 根本不进入残差，又因 $\|\mathbf{x}\|=\|\mathbf{y}\|$，将它们置零即得唯一的最小范数极小解。这一选择正是 $\mathbf{y}=\boldsymbol{\Sigma}^{+}\mathbf{c}$，换回原坐标即 $\hat{\mathbf{x}}=\mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top\mathbf{b}=\mathbf{A}^{+}\mathbf{b}$。$\blacksquare$

<!--en:35587565-->
在奇异基下，最小化残差与最小化范数分别掌管完全不相交的坐标（$i\le r$ 与 $i>r$），因此两个目标同时达成。当 $\mathbf{A}$ 为可逆方阵时，每个 $\sigma_i$ 均为正，且 $\mathbf{A}^{+}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top=\mathbf{A}^{-1}$。不过同一公式也暴露了最小二乘的主要隐患：除以极小的 $\sigma_i$ 会把 $\mathbf{b}$ 中沿 $\mathbf{u}_i$ 方向的任何噪声放大 $1/\sigma_i$ 倍。

<!--en:a18ef6a0-->
有两种标准对策可以驯服这些不稳定方向。*岭回归*最小化 $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2+\lambda\|\mathbf{x}\|^2$（$\lambda>0$），给出 $\mathbf{x}_\lambda=(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b}$。*截断伪逆* $\mathbf{x}_k$ 则仅保留 $\mathbf{A}^{+}\mathbf{b}$ 中的前 $k$ 个奇异项。代入 SVD 并注意到 $\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I}=\mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}+\lambda\mathbf{I})\mathbf{V}^\top$，两个解都呈现透明的滤波形式：

<!--en:3b731726-->
两者都以未正则化的伪逆项 $\mathbf{u}_i^\top\mathbf{b}/\sigma_i$ 为起点。岭回归用平滑滤波因子 $\sigma_i^2/(\sigma_i^2+\lambda)$ 缩放第 $i$ 个分量——当 $\sigma_i^2\gg\lambda$ 时接近 1，当 $\sigma_i^2\ll\lambda$ 时趋近 0；截断法则施加非 1 即 0 的陡峭阶跃函数。对 $\lambda=1$，奇异值 $3$、$1$ 与 $0.3$ 获得的滤波因子分别为 $0.9$、$0.5$ 和 $0.083$。对于用平方损失训练的线性模型，权重衰减（:numref:`sec_weight_decay`）正是岭回归，而这些滤波因子精确展示了它抑制了哪些方向。

<!--en:52285a07-->
**正规方程**。经典教科书求解最小二乘的路径是解正规方程 $\mathbf{A}^\top\mathbf{A}\mathbf{x}=\mathbf{A}^\top\mathbf{b}$。对任意 $\mathbf{A}$，其解正是最小二乘极小解（因为 $\mathbf{A}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})=\mathbf{0}$ 表明残差与列空间正交），且当 $\mathbf{A}$ 列满秩时解唯一。然而在数值计算中，构造 $\mathbf{A}^\top\mathbf{A}$ 是糟糕的做法，因为它会使条件数平方（:numref:`subsec_mdl-condition-number`）。因此现代数值库改用 SVD 或 QR 分解求解最小二乘问题。

<!--en:e3b138d3-->
让我们在一个超定方程组和一个欠定方程组上测试伪逆。前者用直线 $b\approx x_1+x_2 t$ 拟合 $t=1,2,3,4$ 处的四个观测值 $\mathbf{b}=(6,5,7,10)$；后者则是我们的单个方程 $x_1+x_2=2$。

<!--en:b54fea9d-->
伪逆与 `np.linalg.lstsq` 对拟合直线 $3.5+1.4t$（残差 $\sqrt{4.2}\approx2.049$）结果一致；对单个方程，伪逆返回的正是垂足 $(1,1)$。

<!--en:57bea96c-->
### 条件数

<!--en:c66e5bf6-->
在实践中，线性方程组的元素来自带噪测量或有限精度舍入。在信赖计算出的解之前，我们需要知道数据的微小变动能把答案改变多少。一个简单的 $2\times2$ 方程组便足以展示放大效应可以何等剧烈。考虑 $\mathbf{K}\mathbf{x}=\mathbf{b}$，其中 $\mathbf{K}=\left(\begin{smallmatrix}1&1\\1&1.0001\end{smallmatrix}\right)$、$\mathbf{b}=(2,2.0001)$，其精确解为 $\mathbf{x}=(1,1)$。现在仅将 $b_2$ 轻推 $10^{-4}$ 至 $2.0002$：解立刻跳到 $(0,2)$。数据中约 $10^5$ 分之三的扰动彻底改写了答案。$\mathbf{K}$ 的奇异值（约 $2.00005$ 与 $5\times10^{-5}$）道出了原因。

<!--en:086baca6-->
秩为 $r$ 的矩阵 $\mathbf{A}$ 的*条件数*定义为最大与最小非零奇异值之比：

<!--en:7179f882-->
几何上，$\kappa(\mathbf{A})$ 度量 $\mathbf{A}$ 在不同方向上拉伸的不均匀程度：对 $\mathbf{K}$ 它约 $4\times10^4$，而对错切矩阵仅 $\varphi^2\approx2.618$。当 $\mathbf{A}$ 对称正定时，其奇异值与特征值重合，于是 $\kappa=\lambda_{\max}/\lambda_{\min}$，重现了 :numref:`subsec_mdl-rayleigh` 中二次碗的条件数。下一命题表明，$\kappa(\mathbf{A})$ 正是线性求解中相对误差的精确最坏放大倍数。

<!--en:eccb035e-->
**命题（误差放大）**。*设 $\mathbf{A}$ 为可逆方阵，$\mathbf{A}\mathbf{x}=\mathbf{b}$ 且 $\mathbf{b}\ne\mathbf{0}$，扰动 $\delta\mathbf{b}$ 使解偏移至 $\mathbf{x}+\delta\mathbf{x}$。则*

<!--en:1622e42d-->
*且对任意 $\mathbf{A}$，均存在使等号成立的 $\mathbf{b}$ 与 $\delta\mathbf{b}$。*

<!--en:798f848f-->
**证明**。由 $\mathbf{A}\,\delta\mathbf{x}=\delta\mathbf{b}$ 得 $\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}$。$\mathbf{A}^{-1}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top$ 的最大奇异值为 $1/\sigma_n$，因此由 :eqref:`eq_mdl-sigma1-variational` 得 $\|\delta\mathbf{x}\|\le\sigma_n^{-1}\|\delta\mathbf{b}\|$。同样，由 $\mathbf{b}=\mathbf{A}\mathbf{x}$ 得 $\|\mathbf{b}\|\le\sigma_1\|\mathbf{x}\|$。合并两式即得

<!--en:37472fe0-->
当 $\mathbf{b}=\mathbf{u}_1$（使单位右端项对应的 $\mathbf{x}=\sigma_1^{-1}\mathbf{v}_1$ 尽可能短）且 $\delta\mathbf{b}=\varepsilon\mathbf{u}_n$（使大小为 $\varepsilon$ 的扰动对应的 $\delta\mathbf{x}=\varepsilon\sigma_n^{-1}\mathbf{v}_n$ 尽可能长）时，两处不等式同时取等。$\blacksquare$

<!--en:d0aa2913-->
因此数据的相对误差至多被放大 $\kappa$ 倍。若 $\kappa=10^4$，$\mathbf{b}$ 中 $10^{-8}$ 的相对误差就可能在 $\mathbf{x}$ 中膨胀到 $10^{-4}$，损失四位有效数字。在我们的 $2\times2$ 例子中，$\mathbf{b}$ 的相对变化为 $10^{-4}/\|\mathbf{b}\|\approx3.5\times10^{-5}$，上界允许 $\mathbf{x}$ 发生 $1.41$ 的相对变化，而实际变化为 $1.0$。扰动 $(0,10^{-4})$ 把 $1/\sqrt2$ 的长度放在了放大最剧烈的方向 $\mathbf{u}_2\approx(1,-1)/\sqrt2$ 上，而 $\mathbf{b}$ 几乎正对 $\mathbf{u}_1$。

<!--en:e21deea8-->
在理想极端，正交矩阵的所有奇异值均为 1，因此 $\kappa=1$：旋转与反射绝不放大误差。这正是使用正交因子 $\mathbf{U}$ 和 $\mathbf{V}$ 计算在数值上安全的原因，也是正交初始化的权重矩阵能够保持每个输入向量范数的原因。在相反的极端，构造 Gram 矩阵会使条件数平方：

<!--en:37296b6e-->
因为 :eqref:`eq_mdl-svd-gram` 正是 $\mathbf{A}^\top\mathbf{A}$ 的 SVD，其奇异值为 $\sigma_i^2$（对任意形状、任意秩的矩阵 $\mathbf{A}$ 皆然）。对错切矩阵，$\kappa$ 从 $\varphi^2\approx2.62$ 跃升至 $\varphi^4\approx6.85$。下面的代码单元验证了我们的 $2\times2$ 示例，并比较了上述直线拟合矩阵的 $\kappa(\mathbf{A})$ 与 $\kappa(\mathbf{A}^\top\mathbf{A})$。

<!--en:7cd5297c-->
输出印证了手算结果：解从 $(1,1)$ 跳到 $(0,2)$，且 $\kappa(\mathbf{K})\approx40{,}002$。即便对不起眼的 $4\times2$ 直线拟合矩阵，$\kappa=7.47$，构造正规方程就已经把条件数推高至 $\kappa^2=55.8$。

<!--en:482971da-->
**条件数与碗的形状**。大条件数在优化中也会直接体现为狭长的等值面。对列满秩的最小二乘目标 $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$，其 Hessian 矩阵为 $\mathbf{H}=\mathbf{A}^\top\mathbf{A}$，等值面是沿 $\mathbf{v}_i$ 方向半轴与 $1/\sigma_i$ 成正比的椭球。因此等值线的轴比为 $\kappa(\mathbf{A})$，而 Hessian 矩阵本身的条件数为 $\kappa(\mathbf{A})^2$。在如此狭窄的山谷中，梯度下降会在陡峭的谷壁间来回之字形震荡，沿谷底推进缓慢（:numref:`fig_mdl-la-condition`），其由 $\kappa(\mathbf{H})$ 支配的收敛率将在 :numref:`sec_mdl-gradient-based-optimization` 中推导。

<!--en:4ca3db05-->
![良态二次碗（$\kappa(\mathbf{H})=1.3$，等值线近乎圆形，路径几乎笔直）与病态二次碗（$\kappa(\mathbf{H})=18$，在狭长山谷中呈之字形轨迹）上的梯度下降。子图标题给出 Hessian 矩阵的条件数 $\kappa(\mathbf{H})$；等值线的拉伸倍数为其平方根，在第二张图中约为 $4.2$ 倍。](../img/mdl-la-condition.svg)

<!--en:9fe4db5b-->
## 深度学习中的 SVD

<!--en:cd0c9c2a-->
现代大模型训练中反复出现的三个问题都直接归结为权重矩阵的奇异值：微调适配器需要多少参数，如何构造平等对待权重空间各方向的更新，以及单个网络层最多能把输入拉伸多少。

<!--en:ee942c44-->
### 低秩更新

<!--en:c3626c51-->
在微调期间更新大型预训练模型的每一个参数，无论显存还是计算都代价高昂。LoRA :cite:`Hu.Shen.Wallis.ea.2021` 通过冻结每个预训练权重矩阵 $\mathbf{W}\in\mathbb{R}^{m\times n}$、仅学习一个秩 $k$ 修正项 $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$ 来规避这一开销，其中 $\mathbf{B}\in\mathbb{R}^{m\times k}$、$\mathbf{A}\in\mathbb{R}^{k\times n}$（这里 $\mathbf{A}$ 沿用原论文记号表示 $k\times n$ 下投影矩阵，而非前几小节中的一般矩阵）。该适配器使用 $k(m+n)$ 个可训练参数而非 $mn$ 个。对 $4096\times4096$ 层取 $k=8$，参数量从 $16{,}777{,}216$ 骤降至 $8\cdot8192=65{,}536$，仅占 0.39%。如 :numref:`fig_mdl-la-lora` 所示，冻结权重与低秩旁路并行作用于同一输入并将输出相加。

<!--en:f61d605c-->
![单层 LoRA 架构。预训练权重 $\mathbf{W}$（当 $m=n=4096$ 时共 $mn = 16.8$M 参数）保持冻结；并行旁路先用 $\mathbf{A}$ 将输入压缩至 $k=8$ 维，再用 $\mathbf{B}$ 扩回，因此仅训练 $k(m+n) \approx 65.5$K 参数（约 $0.39\%$）。两分支输出相加：$\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$。训练完成后可将 $\mathbf{B}\mathbf{A}$ 合并入 $\mathbf{W}$，部署零额外开销。](../img/mdl-la-lora.svg)

<!--en:dcbb3191-->
Eckart–Young 定理在这里告诉了我们什么，又*没有*告诉我们什么？如果全量微调产生的更新具有奇异值 $\sigma_1\ge\sigma_2\ge\cdots$，那么 Eckart–Young 保证没有任何秩 $k$ 适配器能在谱范数下比 $\sigma_{k+1}$ 更逼近这一特定更新，或在 Frobenius 范数下比 $(\sum_{i>k}\sigma_i^2)^{1/2}$ 更逼近。但它并*没有*规定梯度下降实际会学到哪一个适配器。只要*存在某个*低秩更新能达到低损失——哪怕它不是全量微调更新的最佳秩 $k$ 近似——LoRA 就能成功。许多下游任务确实存在这类低秩解，这正是 LoRA 背后的经验发现。练习 :exref:`ex_mdl-svd-low-rank-weyl-perturbation` 界定了秩 $k$ 适配器最多能对 $\mathbf{W}$ 的奇异值造成多大扰动。

<!--en:5b3d41ca-->
### 正交化更新

<!--en:035c65b5-->
Muon 优化器 :cite:`Jordan.Jin.Boza.ea.2024` 并非沿原始动量矩阵 $\mathbf{M}$ 更新权重矩阵，而是沿 $\mathbf{M}$ 的*极因子*更新——即保留 $\mathbf{M}$ 的奇异向量、同时把所有非零奇异值置为 1 的矩阵。:numref:`sec_muon` 阐述了该优化器的动机与完整推导；这里我们提供它所依赖的两个线性代数工具：什么是极因子，以及如何仅用矩阵乘法计算它。

<!--en:72c06407-->
**极分解**。对方阵 $\mathbf{A}$，在 SVD 中插入 $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$，可将其拆为一个正交因子与一个对称拉伸之积：

<!--en:2fea36e8-->
这里 $\mathbf{Q}=\mathbf{U}\mathbf{V}^\top$ 为正交矩阵（两个正交矩阵之积），$\mathbf{P}=\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top$ 为特征值为 $\sigma_i$ 的对称半正定矩阵。于是每个方阵都分解为一次对称拉伸接一次正交映射，正是复数极坐标形式 $z=e^{i\theta}|z|$ 的矩阵类比。注意 $\mathbf{Q}$ 未必是纯旋转：当 $\mathbf{A}$ 可逆时，$\det\mathbf{Q}=\operatorname{sign}\det\mathbf{A}$，因此只要 $\det\mathbf{A}<0$，$\mathbf{Q}$ 就包含一次反射。对错切矩阵 $\mathbf{T}$，:eqref:`eq_mdl-shear-svd` 给出 $\mathbf{Q}=\mathbf{R}_{31.7^\circ}\mathbf{R}_{58.3^\circ}^\top=\mathbf{R}_{-26.6^\circ}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\-1&2\end{smallmatrix}\right)$（因为 $\tan26.6^\circ=\tfrac12$）以及 $\mathbf{P}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\1&3\end{smallmatrix}\right)$。验算乘积可得 $\mathbf{Q}\mathbf{P}=\tfrac15\left(\begin{smallmatrix}5&5\\0&5\end{smallmatrix}\right)=\mathbf{T}$ 且 $\mathbf{P}^2=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)=\mathbf{T}^\top\mathbf{T}$。

<!--en:fadf1e59-->
对具有瘦 SVD $\mathbf{M}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 的长方形矩阵 $\mathbf{M}$，极因子依然是 $\mathbf{U}\mathbf{V}^\top$：它共享 $\mathbf{M}$ 的奇异向量且所有奇异值均为 1，因此其各列（当 $m\ge n$ 时）或各行（当 $m\le n$ 时）标准正交。当 $\mathbf{M}$ 亏秩（$r<\min(m,n)$）时，极因子不唯一，自然的典范选择是来自紧凑 SVD 的 $\mathbf{U}_r\mathbf{V}_r^\top$。练习 :exref:`ex_mdl-svd-low-rank-polar-procrustes` 证明了对方阵而言，$\mathbf{U}\mathbf{V}^\top$ 也是 Frobenius 范数下离 $\mathbf{A}$ 最近的正交矩阵。

<!--en:5b1191e1-->
**矩阵的奇多项式**。在每一步训练中对每个权重矩阵做完整 SVD 慢得难以承受。幸运的是，仅用矩阵乘法，我们就能在不触动奇异向量的前提下变换奇异值。

<!--en:1356a816-->
**命题（奇多项式作用于奇异值）**。*设 $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 为瘦 SVD，$p(\sigma)=\sum_j c_j\sigma^{2j+1}$ 为奇多项式。则*

<!--en:7310fd38-->
**证明**。由于 $\mathbf{X}^\top\mathbf{X}=\mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^\top$，取幂得 $(\mathbf{X}^\top\mathbf{X})^j=\mathbf{V}\boldsymbol{\Sigma}^{2j}\mathbf{V}^\top$，左乘 $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 得 $\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j=\mathbf{U}\boldsymbol{\Sigma}^{2j+1}\mathbf{V}^\top$。对 $j$ 求和即证。$\blacksquare$

<!--en:9301d807-->
因此任意奇矩阵多项式都保持 $\mathbf{U}$ 与 $\mathbf{V}$ 不变，同时把标量函数 $p$ 独立作用于每个奇异值。为了得到极因子 $\mathbf{U}\mathbf{V}^\top$，我们只需找到一个反复迭代即可将每个正奇异值推向 1 的奇多项式 $p$。

<!--en:daa8383c-->
**Newton–Schulz 迭代**。经典的 *Newton–Schulz 迭代* $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$ 对每个奇异值施加三次多项式 $p(\sigma)=\tfrac12(3\sigma-\sigma^3)$。其不动点为 $0$ 与 $\pm1$。在 $(0,1]$ 上，$p$ 将每个值向上推且绝不超过 1，因为 $p(\sigma)-\sigma=\tfrac12\sigma(1-\sigma^2)\ge0$ 且 $p$ 在 $p(1)=1$ 处取最大值。事实上，$p$ 将整个区间 $(0,\sqrt3)$ 映入 $(0,1]$，因此落在这个 1 的*直接吸引域*内的任意初值都会收敛到 1，而更大的初值则可能行为失控（练习 :exref:`ex_mdl-svd-low-rank-newton-schulz-basin`）。按 $\mathbf{X}_0=\mathbf{M}/\|\mathbf{M}\|_F$ 缩放初始矩阵可保证所有奇异值均从 $(0,1]$ 内出发，因为 $\|\mathbf{M}\|_F\ge\sigma_1(\mathbf{M})$。任何零奇异值保持为零（因为 $p(0)=0$），因此亏秩的 $\mathbf{M}$ 会利落地收敛到 $\mathbf{U}_r\mathbf{V}_r^\top$。

<!--en:9fbfab92-->
这需要多少次迭代？在 0 附近，$p(\sigma)\approx\tfrac32\sigma$，因此小奇异值 $s$ 每步按 $3/2$ 倍增长，约需 $\log_{3/2}(1/s)$ 步到达 1 量级。在 1 附近展开得 $p(1-e)=1-\tfrac32e^2+\tfrac12e^3$：误差每步大致平方，只需再经约四步即可从 1 量级缩至 $10^{-6}$。把两个阶段拼起来，总步数大约为 $\log_{3/2}(1/s_{\min})+4$，由最小归一化奇异值 $s_{\min}=\sigma_{\min}(\mathbf{M})/\|\mathbf{M}\|_F$ 主导。我们在一个充当动量的随机 $6\times4$ 矩阵上检验这一粗略估计。

<!--en:099bde0f-->
实际步数与预测相差不超过一步，迭代结果与完整 SVD 算出的精确极因子误差在 $10^{-5}$ 以内。由于不同随机抽样的 $s_{\min}$ 各异，步数也会随之变化；接近亏秩的 $\mathbf{M}$ 需要更多步。在实践中，Muon 用经过调优的五次多项式取代三次多项式，以换取更快的速度而非严格收敛到 1（:numref:`subsec_muon-newton-schulz`）。

<!--en:e28da1fa-->
### 度量与控制谱

<!--en:09391158-->
我们的第三个问题问的是线性层最多能把输入拉伸多少，最大奇异值直接给出了答案。更广泛地说，完整奇异值谱告诉我们一个矩阵是否真正接近低秩。因此现代训练方案无需付出完整 SVD 的代价，就能界定、检视并近似奇异值。

<!--en:87012e6f-->
**谱规范化**。由 :eqref:`eq_mdl-sigma1-variational`，线性层 $\mathbf{x}\mapsto\mathbf{W}\mathbf{x}$ 满足 $\|\mathbf{W}\mathbf{x}-\mathbf{W}\mathbf{x}'\|\le\sigma_1\|\mathbf{x}-\mathbf{x}'\|$，当 $\mathbf{x}-\mathbf{x}'$ 与 $\mathbf{v}_1$ 对齐时取等。界定映射放大输入差异倍数的最小常数称为其 *Lipschitz 常数*，因此这里 Lipschitz 常数正是 $\sigma_1=\|\mathbf{W}\|_2$。将 $\mathbf{W}$ 除以 $\sigma_1$ 可把该层的拉伸封顶在 1，这一技术能稳定 GAN 判别器的训练 :cite:`Miyato.Kataoka.Koyama.ea.2018`。实践中不必做完整 SVD，而是通过对 $\mathbf{W}^\top\mathbf{W}$ 执行幂迭代来估计 $\sigma_1$（:numref:`subsec_mdl-power-iteration`）：交替执行 $\mathbf{u}\leftarrow\mathbf{W}\mathbf{v}$ 与 $\mathbf{v}\leftarrow\mathbf{W}^\top\mathbf{u}$ 并在每半步归一化，合起来相当于乘一次 $\mathbf{W}^\top\mathbf{W}$，以 $\|\mathbf{W}\mathbf{v}\|$ 作为 $\sigma_1$ 的估计。每轮将 $\mathbf{v}$ 拉近 $\mathbf{v}_1$，误差大致按 $(\sigma_2/\sigma_1)^2$ 缩小。:citet:`Miyato.Kataoka.Koyama.ea.2018` 通过实验发现，沿用上一步的向量做热启动时，每训练步只做一轮就足够了。（对卷积层，将卷积核重塑为二维矩阵可近似卷积的谱范数，尽管并非精确值。）

<!--en:c7346e11-->
**度量谱衰减**。前面 0.39% 的 LoRA 数字假定了秩 8 足够。一个矩阵是否真正接近低秩完全取决于其奇异值衰减有多快，因此截断前应先测量。下面的代码单元对比了两个 $400\times500$ 矩阵：毫无结构的随机高斯矩阵，以及减去平均像素值后的猫照片。

<!--en:894bccc4-->
对比十分鲜明。高斯矩阵的奇异值散布在 :numref:`subsec_mdl-eckart-young` 的 Marchenko–Pastur 区间 $[\sqrt n-\sqrt m,\sqrt n+\sqrt m]\approx[2.4,42.4]$ 内，毫无陡降：要保留 95% 的能量，在 400 的最大秩中大约需要秩 270，此时低秩适配器反而比原矩阵使用*更多*参数。相比之下，中心化后的照片在秩 8 就达到 95% 能量，对应参数量不到 4% 的适配器。这两个矩阵都不是训练好的神经网络权重，因此它们只展示了两种极端；对 LoRA 而言，真正关键的是特定任务的权重更新矩阵，其谱必须实测而非假定。

<!--en:7bff6add-->
**随机化 SVD**。当矩阵大到无法直接分解时，*随机化 SVD* :cite:`Halko.Martinsson.Tropp.2011` 仅需少量与 $\mathbf{A}$ 的矩阵–向量乘积就能算出精确的秩 $k$ 近似。其核心部件是*值域探测器*：用列数略多于 $k$ 的随机高斯矩阵 $\boldsymbol{\Omega}$ 右乘 $\mathbf{A}$，将 $\mathbf{A}\boldsymbol{\Omega}$ 的各列标准正交化为 $\mathbf{Q}$，再对小得多的矩阵 $\mathbf{Q}^\top\mathbf{A}$ 做 SVD。只要奇异值在衰减，主奇异方向就会主导 $\mathbf{A}$ 各列的每一次随机线性组合，因此 $\mathbf{Q}$ 会以高概率捕获它们。练习 :exref:`ex_mdl-svd-low-rank-randomized-range-finder` 实现了这一算法及面向慢衰减谱的幂迭代精化，而 :numref:`sec_mdl-linear-algebra-further-reading` 将其置于更广泛的随机草图语境中。

<!--en:023afb51-->
最后，请牢记 SVD 的三个局限。第一，完整 SVD 的计算量高达 $O(mn\min(m,n))$（单个 $4096\times4096$ 权重矩阵约需 $4096^3\approx7\times10^{10}$ 次运算），因此 Newton–Schulz 和随机化值域探测器等实用算法完全依赖矩阵乘法。第二，低秩是数据的属性而非免费保证，高斯矩阵刚才已经证明了这一点。第三，SVD 只捕获*线性*结构：平面上落在圆周上的点构成秩 2 数据矩阵，尽管圆周本质上是一维的。理解弯曲函数与非线性结构需要导数，这正是我们下一章要转向的主题。

<!--en:30ac03ff-->
## 小结

<!--en:4eca3bac-->
任意实矩阵 $\mathbf{A}$——无论形状如何——都存在一组标准正交输入基 $\{\mathbf{v}_i\}$ 与一组标准正交输出基 $\{\mathbf{u}_i\}$，在二者之间它的作用化为简单的非负拉伸序列 $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$（$\sigma_1\ge\sigma_2\ge\cdots\ge0$）。该分解通过对 Gram 矩阵 $\mathbf{A}^\top\mathbf{A}$ 应用谱定理得到，满足 $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$。

<!--en:4d7b1626-->
从这一有序奇异值列表中，五个核心量随之而出：秩（正 $\sigma_i$ 的个数）、谱范数与 Frobenius 范数（$\|\mathbf{A}\|_2=\sigma_1$ 与 $\|\mathbf{A}\|_F^2=\sum_i\sigma_i^2$）、由截断 SVD $\mathbf{A}_k$ 给出的最优秩 $k$ 近似（Eckart–Young 定理，作用于中心化数据即为主成分分析）、返回最小范数最小二乘解的 Moore–Penrose 伪逆 $\mathbf{A}^{+}$，以及界定相对误差放大倍数的条件数 $\kappa=\sigma_1/\sigma_r$。在深度学习中，同一奇异值谱决定了低秩微调适配器的规模，定义了 Muon 所用的极因子，并给出了谱规范化所控制的 Lipschitz 常数。

<!--en:2294243a-->
## 练习

<!--en:632be335-->
1. **范数与最大拉伸**。正文通过谱定理导出了 :eqref:`eq_mdl-sigma1-variational`。仅凭最大拉伸本身也能构造出 SVD。
    1. 设 $\sigma_1=\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|$，假设 $\sigma_1>0$，不借助谱定理构造 SVD。(i) 证明最大值在某个单位向量 $\mathbf{v}_1$ 处取得，并令 $\mathbf{u}_1=\mathbf{A}\mathbf{v}_1/\sigma_1$。(ii) 对满足 $\mathbf{w}\perp\mathbf{v}_1$ 的单位向量，函数 $t\mapsto\|\mathbf{A}(\mathbf{v}_1+t\mathbf{w})\|^2/(1+t^2)$ 在 $t=0$ 处取最大值，因此其在该处导数为零；由此推出 $\mathbf{u}_1^\top\mathbf{A}\mathbf{w}=0$，即 $\mathbf{A}$ 将 $\mathbf{v}_1^\perp$ 映入 $\mathbf{u}_1^\perp$。(iii) 对 $\mathbf{A}$ 在 $\mathbf{v}_1^\perp$ 上的限制递归进行。单位球面的紧性在何处发挥了作用？
    1. 证明 $\|\mathbf{A}\|_2 \le \|\mathbf{A}\|_F \le \sqrt{r}\,\|\mathbf{A}\|_2$，其中 $r = \operatorname{rank}\mathbf{A}$。哪些矩阵在两侧分别取等？
    1. 比值 $\|\mathbf{A}\|_F^2/\|\mathbf{A}\|_2^2$ 称为 $\mathbf{A}$ 的*稳定秩*；由 (b) 可知它介于 1 与 $\operatorname{rank}\mathbf{A}$ 之间。对衰减谱 $\sigma_i=e^{-i/12}$（$i=0,\ldots,255$，几何级数）求其闭式值，并证明保留该谱 95% 能量需要秩 18。再由 $\|\mathbf{G}\|_F^2\approx mn$ 与 $\sigma_1\approx\sqrt m+\sqrt n$ 估计 :numref:`subsec_mdl-spectrum-control` 中 $400\times500$ 高斯矩阵的稳定秩，并与保留其 95% 能量所需的约 270 秩作比较。为何稳定秩可能远小于秩？
   :exlabel:`ex_mdl-svd-low-rank-norms-singular-values`

<!--en:acf48602-->
1. **Weyl 扰动界**。一个更新 $\boldsymbol{\Delta}$（例如秩 $k$ LoRA 更新 $\mathbf{B}\mathbf{A}$，沿用原论文记号）会改变权重矩阵 $\mathbf{W}$ 的奇异值。:numref:`subsec_mdl-eckart-young` 中证明的 Weyl 不等式（:eqref:`eq_mdl-weyl-singular`）限制了它们的移动幅度。
    1. 在 :eqref:`eq_mdl-weyl-singular` 中令 $j = 1$ 并双向应用不等式，推导对任意 $i$ 有 $|\sigma_i(\mathbf{W}+\boldsymbol{\Delta})-\sigma_i(\mathbf{W})|\le\sigma_1(\boldsymbol{\Delta})$。
    1. 取 $\mathbf{W} = \operatorname{diag}(1, 2)$ 与 $\boldsymbol{\Delta} = 0.1\,\mathbf{1}\mathbf{1}^\top$。计算 $\mathbf{W}+\boldsymbol{\Delta}$ 的奇异值，并将每次变化与 $\sigma_1(\boldsymbol{\Delta})$ 作比较。
    1. 现在设 $\operatorname{rank}\boldsymbol{\Delta}\le k$。:numref:`subsec_mdl-eckart-young` 的 Frobenius 证明将 :eqref:`eq_mdl-weyl-singular` 取 $j = k+1$ 应用于秩不超过 $k$ 的矩阵。对 $\boldsymbol{\Delta}$ 施加同样步骤，得到交错不等式 $\sigma_{i+k}(\mathbf{W})\le\sigma_i(\mathbf{W}+\boldsymbol{\Delta})$ 与 $\sigma_{i+k}(\mathbf{W}+\boldsymbol{\Delta})\le\sigma_i(\mathbf{W})$。利用它们证明 $\mathbf{W}+\boldsymbol{\Delta}$ 与 $\mathbf{W}$ 的秩相差至多 $k$，且无论 $\sigma_1(\boldsymbol{\Delta})$ 多大，$\mathbf{W}+\boldsymbol{\Delta}$ 中超过 $\sigma_1(\mathbf{W})$ 的奇异值至多有 $k$ 个。为何 (a) 中的界无法得出这些结论？
   :exlabel:`ex_mdl-svd-low-rank-weyl-perturbation`

<!--en:e054d0e4-->
1. [code] **PCA 中的中心化与 Fashion-MNIST**。设 $\mathbf{X}\in\mathbb{R}^{n\times d}$ 的各行为数据点，均值行为 $\bar{\mathbf{x}}$，协方差为 $\mathbf{C}$，如 :numref:`subsec_mdl-pca` 的主成分分析所示。
    1. 证明 $\tfrac1n\mathbf{X}^\top\mathbf{X} = \mathbf{C}+\bar{\mathbf{x}}\bar{\mathbf{x}}^\top$。
    1. 生成与 :numref:`subsec_mdl-pca` 相同的点云（300 个点，沿旋转 $\pi/5$ 的坐标轴标准差为 3 和 0.8），并将每个点平移 $c\,(1,-1)/\sqrt2$，其中 $c\in\{0, 1, 3, 10, 30\}$。对每个 $c$，计算*未中心化*数据的第一右奇异向量、它与主轴 $(\cos\frac\pi5, \sin\frac\pi5)$ 的夹角，以及比值 $\sigma_1^2/\sum_i\sigma_i^2$。
    1. 利用 (a)，由 $\mathbf{C}$ 的特征值预测第一奇异向量从主轴转向均值时的偏移量。
    1. 再次利用 (a) 近似大 $c$ 时的比值 $\sigma_1^2/\sum_i\sigma_i^2$，并求 $c\to\infty$ 时的极限。在 $c = 10$ 处该比值接近中心化后的解释方差比；这一吻合反映的是数据本身还是所选的偏移量？
    1. 如 :numref:`sec_mdl-geometry-linear-algebraic-ops` 那样，通过 `d2l.FashionMNIST` 载入 Fashion-MNIST 测试集中的 T 恤与长裤图像，展平为长度 784 的向量，中心化后计算前两个右奇异向量。在前两个主成分平面上绘制这两类样本。这两个方向保留了多大比例的方差？计算 $\mathbf{v}_1$ 与类均值差 $\bar{\mathbf{x}}_{\text{trouser}}-\bar{\mathbf{x}}_{\text{t-shirt}}$ 的夹角，解释为何两方向相近但并不相等。最后，用前 5、20 和 50 个主成分重建一件 T 恤并报告各自的相对误差。
   :exlabel:`ex_mdl-svd-low-rank-centering-pca`

<!--en:81a78a47-->
1. [code] **无岭极限与梯度下降**。过参数化线性模型的参数多于方程数，因此最小二乘有无穷多极小解。(a) 对任意形状与秩均成立；(b) 与 (c) 使用 $m < n$ 的 $\mathbf{A}\in\mathbb{R}^{m\times n}$。
    1. 利用滤波形式（:eqref:`eq_mdl-ridge-filter`）证明对任意形状与秩的矩阵 $\mathbf{A}$，当 $\lambda\to0^{+}$ 时 $(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\to\mathbf{A}^{+}$。为何当 $m<n$ 时 $(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$ 不存在？
    1. 步长为 $0 < \eta < 2/\sigma_1^2$ 的梯度下降在 $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$ 上的更新为 $\mathbf{x}_{t+1} = \mathbf{x}_t-\eta\,\mathbf{A}^\top(\mathbf{A}\mathbf{x}_t-\mathbf{b})$。证明 $\mathbf{x}_t-\mathbf{x}_0$ 始终留在 $\mathbf{A}$ 的行空间中，且 $\mathbf{x}_t$ 收敛到 $\mathbf{A}^{+}\mathbf{b}+(\mathbf{I}-\mathbf{A}^{+}\mathbf{A})\mathbf{x}_0$。初始化 $\mathbf{x}_0 = \mathbf{0}$ 选出了哪一个解？
    1. 对 $20\times50$ 高斯矩阵 $\mathbf{A}$ 与高斯向量 $\mathbf{b}$ 检验 (a) 与 (b)：分别从 $\mathbf{x}_0 = \mathbf{0}$ 与随机 $\mathbf{x}_0$ 出发运行梯度下降，并将两个极限及其范数与 $\mathbf{A}^{+}\mathbf{b}$ 作比较。
   :exlabel:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`

<!--en:e3255a09-->
1. [code] **Newton–Schulz 吸引域**。:numref:`subsec_mdl-orthogonalized-updates` 中的 Newton–Schulz 迭代 $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$ 从 $\mathbf{X} = \mathbf{M}/\|\mathbf{M}\|_F$ 出发。
    1. 设 $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 为瘦 SVD。不借助 :eqref:`eq_mdl-odd-polynomial` 直接证明一步迭代产生 $\mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$，其中 $p(\sigma) = \tfrac12(3\sigma-\sigma^3)$ 作用于每个对角元素。
    1. 证明 $(0,\sqrt3)$ 是 1 的直接吸引域：$p$ 将其映入 $(0, 1]$，且对每个 $\sigma_0\in(0,\sqrt3)$ 迭代 $p(p(\cdots p(\sigma_0)))$ 收敛到 1。展示某些大于 $\sqrt3$ 的初值也能到达 1（试 $2.15$），而另一些则不能（试 2）。将 $p(1-e)$ 按 $e$ 的幂展开。一旦距 1 很近，该距离收缩得有多快？
    1. 对 $6\times4$ 高斯矩阵 $\mathbf{M}$，分别从 $c = \|\mathbf{M}\|_F$ 与 $c = \sigma_1(\mathbf{M})$ 的 $\mathbf{M}/c$ 出发，统计达到 $\|\mathbf{X}-\mathbf{U}\mathbf{V}^\top\|_F < 10^{-6}$ 所需的步数，并与 $\log_{3/2}(1/s_{\min})+4$（$s_{\min}$ 为缩放后的最小奇异值）作比较。尽管 $\sigma_1(\mathbf{M})$ 能省一步，为何 Muon 仍除以 $\|\mathbf{M}\|_F$？
    1. 分别从 $c = \sigma_1(\mathbf{M})/2$ 与 $c = \sigma_1(\mathbf{M})/2.5$ 的 $\mathbf{M}/c$ 出发运行迭代。两种情况下各收敛到什么？用 (b) 中的多项式 $p$ 解释这两种结果。
   :exlabel:`ex_mdl-svd-low-rank-newton-schulz-basin`

<!--en:62944835-->
1. [code] **极因子与 Procrustes 问题**。● 极分解 :eqref:`eq_mdl-polar` 将方阵写作 $\mathbf{A} = \mathbf{Q}\mathbf{P}$，其中 $\mathbf{Q}$ 正交、$\mathbf{P}$ 对称半正定。
    1. 证明 $\mathbf{P} = (\mathbf{A}^\top\mathbf{A})^{1/2}$ 由 $\mathbf{A}$ 唯一确定，且当 $\mathbf{A}$ 可逆时 $\mathbf{Q}$ 也由 $\mathbf{A}$ 唯一确定。给出 $\operatorname{diag}(1, 0)$ 的两个不同极分解。
    1. 证明 $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$ 是 Frobenius 范数下离 $\mathbf{A}$ 最近的正交矩阵。将问题化归为在正交矩阵 $\mathbf{R}$ 上最大化 $\operatorname{tr}(\mathbf{R}^\top\mathbf{A})$。
    1. 两个相差一次旋转的嵌入空间可以通过配对点 $\mathbf{X},\mathbf{Y}\in\mathbb{R}^{d\times N}$ 对齐，方法是在正交矩阵 $\mathbf{R}$ 上最小化 $\|\mathbf{R}\mathbf{X}-\mathbf{Y}\|_F$。利用 (b) 证明极小解为 $\mathbf{Y}\mathbf{X}^\top$ 的极因子。取 $d = 50$、$N = 1000$、随机正交矩阵 $\mathbf{R}$（高斯矩阵 QR 分解的 $\mathbf{Q}$ 因子）、高斯矩阵 $\mathbf{X}$ 以及 $\mathbf{Y} = \mathbf{R}\mathbf{X}+\mathbf{E}$（其中 $\mathbf{E}$ 的元素独立同分布服从 $\mathcal{N}(0, s^2)$，$s\in\{0, 0.1, 1, 3\}$）进行测试。比较该估计与无约束最小二乘估计 $\mathbf{Y}\mathbf{X}^{+}$ 的 $\|\hat{\mathbf{R}}-\mathbf{R}\|_F/\sqrt d$。
   :exlabel:`ex_mdl-svd-low-rank-polar-procrustes`

<!--en:e4bbc2a2-->
1. [code] **随机化值域探测器**。● :numref:`subsec_mdl-spectrum-control` 中的随机化 SVD 用高斯矩阵 $\boldsymbol\Omega\in\mathbb{R}^{n\times(k+p)}$ 右乘 $\mathbf{A}$，将 $\mathbf{Y} = \mathbf{A}\boldsymbol\Omega$ 标准正交化为 $\mathbf{Q}$，再将 $\mathbf{Q}^\top\mathbf{A}$ 的 SVD 截断至秩 $k$。
    1. 实现该算法。用随机标准正交矩阵 $\mathbf{U}$ 与 $\mathbf{V}$ 构造 $\mathbf{A}\in\mathbb{R}^{1000\times500}$ 为 $\mathbf{U}\operatorname{diag}(\sigma_1,\ldots,\sigma_{500})\mathbf{V}^\top$，分别采用快衰减谱 $\sigma_i = e^{-i/5}$ 与慢衰减谱 $\sigma_i = 1/i$。对 $k = 20$ 及 $p\in\{0, 5, 10\}$，将秩 $k$ 结果的谱范数误差除以 :eqref:`eq_mdl-eckart-young` 的最小值 $\sigma_{k+1}$，并对 10 次 $\boldsymbol\Omega$ 抽样取平均。为何仅靠过采样对一种谱足够，对另一种却不够？
    1. 将 $\mathbf{Y}$ 替换为 $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}\boldsymbol\Omega$（$q\in\{1, 2\}$）。两种谱的比值如何变化？用 $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}$ 的奇异值解释 $q$ 的作用。每种变体各需多少次与 $\mathbf{A}$ 或 $\mathbf{A}^\top$ 的乘法？
   :exlabel:`ex_mdl-svd-low-rank-randomized-range-finder`

<!--en:0cd07d81-->
1. [code] **最优硬阈值**。●● :citet:`Gavish.Donoho.2014` 的阈值 $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$ 源于单个信号成分的行为。设 $\mathbf{A} = \theta\,\mathbf{u}\mathbf{v}^\top+\mathbf{N}$ 为 $n\times n$ 矩阵，其中 $\mathbf{u},\mathbf{v}$ 为单位向量，$\theta > 0$，$\mathbf{N}$ 的元素独立同分布服从 $\mathcal{N}(0, \sigma_{\text{noise}}^2)$。记 $x = \theta/(\sqrt n\,\sigma_{\text{noise}})$，设 $(\sigma_1, \hat{\mathbf{u}}, \hat{\mathbf{v}})$ 为 $\mathbf{A}$ 的主奇异三元组，选取成对符号使 $\mathbf{u}^\top\hat{\mathbf{u}}\ge0$。当 $n\to\infty$ 时，:citet:`Benaych-Georges.Nadakuditi.2012` 证明：当 $x\le1$ 时 $\sigma_1$ 趋于谱体边界 $2\sqrt n\,\sigma_{\text{noise}}$ 且奇异向量与 $\mathbf{u}$、$\mathbf{v}$ 正交；而当 $x > 1$ 时

   $$\frac{\sigma_1}{\sqrt n\,\sigma_{\text{noise}}}\to x+\frac1x,\qquad
   (\mathbf{u}^\top\hat{\mathbf{u}})^2\to1-\frac1{x^2},\qquad
   (\mathbf{v}^\top\hat{\mathbf{v}})^2\to1-\frac1{x^2}.$$

   $x = 1$ 处的相变正是 :numref:`sec_mdl-eigendecompositions` 中练习 :exref:`ex_mdl-eigendecomposition-spiked-covariance` 在 $\beta = \sqrt c$ 处特征值相变的奇异值对应版本。

    1. 信号 $\theta\,\mathbf{u}\mathbf{v}^\top$ 的两个估计是秩 1 截断 $\sigma_1\hat{\mathbf{u}}\hat{\mathbf{v}}^\top$ 与零矩阵。用 $\theta$、$\sigma_1$、$\mathbf{u}^\top\hat{\mathbf{u}}$ 和 $\mathbf{v}^\top\hat{\mathbf{v}}$ 写出两者的平方 Frobenius 误差。
    1. 利用上述极限证明截断具有更小渐近误差当且仅当 $x > \sqrt3$，且 $x = \sqrt3$ 处的奇异值为 $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$。哪些信号强度会产生高于噪声边界但仍应丢弃的奇异值？
    1. 取 $n = 500$、$\sigma_{\text{noise}} = 1/\sqrt n$ 以及 $x\in\{0.5, 1.2, 1.5, \sqrt3, 2, 3\}$（各抽样 10 次）检验 (a) 与 (b)：比较 $\sigma_1$、余弦平方及两种误差与它们的极限。
   :exlabel:`ex_mdl-svd-low-rank-optimal-hard-threshold`

<!--en:a4371b20-->
[讨论](https://d2l.discourse.group/t/36826)

<!--en:534fc39e-->
奇异值分解与低秩近似<br>**两组标准正交基 · 四个子空间 · Eckart–Young 与 PCA · 伪逆与条件数 · LoRA 与 Muon**

<!--en:6349d81d-->
::: {.slide title="为何深度学习仅靠一组基不够"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:c1455a7b-->
- **长方形层与数据表**：权重矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 与数据表 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 都不是方阵，特征值根本不存在。

<!--en:6cda47d3-->
- **两组标准正交基（$\mathbf{V}$ 与 $\mathbf{U}$）**：将输入基 $\mathbf{V}$ 与输出基 $\mathbf{U}$ 配对，使*每个*矩阵都化为非负拉伸 $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$。

<!--en:e9c0303f-->
- **低秩压缩**：对 $400 \times 500$ 的猫照片仅保留 $k = 20$ 个秩 1 成分，只需 $9\%$ 存储即可达到 $8\%$ 相对误差。

<!--en:5b7ae00f-->
::: {.slide title="SVD：旋转、沿轴拉伸、再旋转"}

<!--en:c638361f-->
[分解]{.kicker}

<!--en:5c02b670-->
- **定理（$\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$）**：每个实 $m \times n$ 矩阵都可分解为正交矩阵 $\mathbf{U} \in \mathbb{R}^{m \times m}$（左奇异向量 $\mathbf{u}_i$）、对角阵 $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$（满足 $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$）以及正交矩阵 $\mathbf{V} \in \mathbb{R}^{n \times n}$（右奇异向量 $\mathbf{v}_i$）。

<!--en:ef55f139-->
- **逐方向作用（$\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$）**：从右向左读 $\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{x}$，先将输入标架 $\{\mathbf{v}_i\}$ 旋转至坐标轴（$\mathbf{V}^\top$），再将第 $i$ 轴拉伸 $\sigma_i$ 倍（$\boldsymbol{\Sigma}$），最后旋转至输出标架 $\{\mathbf{u}_i\}$（$\mathbf{U}$）。

<!--en:2721299c-->
::: {.slide title="SVD 的完整、瘦、紧凑与并矢形式"}

<!--en:c5c8a7c2-->
[SVD 表示]{.kicker}

<!--en:0279e1f4-->
- **完整 SVD 与瘦 SVD**：完整 SVD 保留方阵正交因子 $\mathbf{U}_{m\times m}, \mathbf{V}_{n\times n}$；瘦 SVD 保留 $p = \min(m, n)$ 列（`full_matrices=False`）。

<!--en:a8c3cac7-->
- **紧凑 SVD（$r = \operatorname{rank}\mathbf{A}$）**：仅保留正拉伸 $\sigma_1 \ge \cdots \ge \sigma_r > 0$。

<!--en:fb35f186-->
- **并矢和**：$\mathbf{A} = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ 将秩 1 外积按权重从大到小排序。

<!--en:33106fe2-->
::: {.slide title="存在性证明：对 AᵀA 应用谱定理"}

<!--en:04d85825-->
[SVD 为何恒存在]{.kicker}

<!--en:1fbc43da-->
- **1. 对角化半正定 Gram 矩阵 $\mathbf{A}^\top\mathbf{A}$**：标准正交特征向量 $\mathbf{v}_1, \ldots, \mathbf{v}_n$ 具有特征值 $\lambda_1 \ge \cdots \ge \lambda_n \ge 0$。

<!--en:0a5b5b14-->
- **2. 推前映射（$\sigma_i = \sqrt{\lambda_i}$）**：对 $i \le r$ 令 $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$；对 $i > r$，$\|\mathbf{A}\mathbf{v}_i\|^2 = 0 \implies \mathbf{A}\mathbf{v}_i = \mathbf{0}$。

<!--en:3ebde1a3-->
- **3. 自动标准正交**：$\mathbf{u}_i^\top\mathbf{u}_j = \frac{\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_j}{\sigma_i\sigma_j} = \delta_{ij}$。

<!--en:ac5ce1c0-->
::: {.slide title="手算示例：亏损错切矩阵 T 的 SVD"}

<!--en:3edeee5b-->
[手算与数值 SVD]{.kicker}

<!--en:1d57f2ef-->
- **黄金比例拉伸**：对 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$，$\mathbf{T}^\top\mathbf{T} = \left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$ 有 $\operatorname{tr} = 3, \det = 1$，特征值 $\lambda = (3 \pm \sqrt{5})/2 = \varphi^2, \varphi^{-2}$（其中 $\varphi = (1+\sqrt{5})/2 \approx 1.618$），因此 $\sigma_1 = \varphi \approx 1.618$、$\sigma_2 = 1/\varphi \approx 0.618$。

<!--en:ae7a0261-->
- **输入与输出角度**：求解 $(\mathbf{T}^\top\mathbf{T} - \varphi^2\mathbf{I})\mathbf{v}_1 = \mathbf{0}$ 得 $\mathbf{v}_1 \propto (1, \varphi)$（$58.3^\circ$）与 $\mathbf{u}_1 = \mathbf{T}\mathbf{v}_1/\varphi \propto (\varphi, 1)$（$31.7^\circ$），因此 $\mathbf{T} = \mathbf{R}_{31.7^\circ}\operatorname{diag}(\varphi, 1/\varphi)\mathbf{R}_{58.3^\circ}^\top$：

<!--en:23abfc76-->
::: {.slide title="手算示例：亏损错切矩阵 T 的 SVD（续）"}

<!--en:3edeee5b-2-->
[手算与数值 SVD]{.kicker}

<!--en:5f55c37e-->
::: {.slide title="在代码中由 AᵀA 构造长方形矩阵的 SVD"}

<!--en:3edeee5b-3-->
[手算与数值 SVD]{.kicker}

<!--en:d138db82-->
在 $3 \times 2$ 矩阵（$\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$，$\lambda = 12 \pm \sqrt{40}$）上执行证明配方，可在联合符号翻转 $(\mathbf{u}_i, \mathbf{v}_i) \mapsto (-\mathbf{u}_i, -\mathbf{v}_i)$ 意义下复现 `np.linalg.svd`：

<!--en:43def4c0-->
**为何数值库使用 Golub–Kahan 双对角化**：虽然 $\mathbf{A}^\top\mathbf{A}$ 证明了存在性，但在浮点下显式构造 $\mathbf{A}^\top\mathbf{A}$ 会使条件数平方为 $\kappa(\mathbf{A})^2$ 并淹没小奇异值。生产级 SVD 求解器直接对 $\mathbf{A}$ 施加正交变换。

<!--en:6786d638-->
::: {.slide title="最大拉伸、范数与特征值联系"}

<!--en:1d0451bf-->
[奇异值与特征值]{.kicker}

<!--en:895624a0-->
- **由奇异值表示的范数**：$\|\mathbf{A}\|_2 = \max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\| = \sigma_1$（在 $\mathbf{v}_1$ 处取到），且 $\|\mathbf{A}\|_F^2 = \sum_{i=1}^r \sigma_i^2$。

<!--en:87b68b3b-->
- **奇异值 $\neq$ 特征值模长**：贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 的 $|\lambda_{1,2}| = \sqrt{5} \approx 2.236$，而 $\sigma_1 \approx 3.618, \sigma_2 \approx 1.382$。

<!--en:8800d6ef-->
- **体积恒等式**：$|\det\mathbf{A}| = \prod_i \sigma_i = \prod_i |\lambda_i| = 5$。

<!--en:e5633e34-->
::: {.slide title="由 SVD 读出四个基本子空间"}

<!--en:8d124865-->
[子空间几何]{.kicker}

<!--en:e24b019b-->
- **精确秩（$r = \#\{\sigma_i > 0\}$）**：正交矩阵保持维数，因此 $\operatorname{rank}\mathbf{A} = \operatorname{rank}\boldsymbol{\Sigma} = r$。

<!--en:65b49f33-->
- **四个子空间的标准正交基**：
  - *行空间* $\operatorname{col}(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_r\} \subseteq \mathbb{R}^n$
  - *零空间* $\ker(\mathbf{A}) = \operatorname{span}\{\mathbf{v}_{r+1}, \ldots, \mathbf{v}_n\} \subseteq \mathbb{R}^n$
  - *列空间* $\operatorname{col}(\mathbf{A}) = \operatorname{span}\{\mathbf{u}_1, \ldots, \mathbf{u}_r\} \subseteq \mathbb{R}^m$
  - *左零空间* $\ker(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{u}_{r+1}, \ldots, \mathbf{u}_m\} \subseteq \mathbb{R}^m$

<!--en:bcdaf05a-->
- **行空间上的双射**：$\mathbf{A}$ 将 $\mathbf{v}_i \mapsto \sigma_i\mathbf{u}_i$（$i \le r$）一一映射，并将 $\ker\mathbf{A}$ 压扁为零。

<!--en:ab12972a-->
::: {.slide title="数值秩与浮点阈值"}

<!--en:af221f3a-->
[实践中的子空间几何]{.kicker}

<!--en:32f43893-->
- **精确零不可靠**：舍入误差最多使奇异值偏移 $\|\mathbf{E}\|_2 \sim \epsilon_{\text{mach}}\sigma_1$（Weyl 不等式），因此数学上的零通常表现为量级 $10^{-15}\sigma_1$ 的微小数值，偶尔才恰好为 $0$。

<!--en:bafa107f-->
- **标准秩容差**：`np.linalg.matrix_rank` 统计超过 $\text{tol} = \sigma_1 \max(m, n)\,\epsilon_{\text{mach}}$ 的奇异值：

<!--en:0de1e335-->
::: {.slide title="截断 SVD 与 Eckart–Young 定理"}

<!--en:b543f5a2-->
[最佳低秩近似]{.kicker}

<!--en:ffd7cb7c-->
- **秩 $k$ 截断 SVD**：$\mathbf{A}_k = \sum_{i=1}^k \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ 仅存 $k(m + n + 1)$ 个数，而非 $mn$ 个。

<!--en:2abd922f-->
- **Eckart–Young–Mirsky 定理**：$\mathbf{A}_k$ 在谱范数（$\sigma_{k+1}$）与 Frobenius 范数（$\sqrt{\sum_{i>k}\sigma_i^2}$）下同时最小化所有 $\operatorname{rank}\mathbf{B} \le k$ 上的 $\|\mathbf{A} - \mathbf{B}\|$。

<!--en:ff4cebcb-->
- **唯一性**：只要 $\sigma_k > \sigma_{k+1}$，Frobenius 范数下的极小解唯一。

<!--en:08e958b3-->
::: {.slide title="用子空间相交证明 Eckart–Young 定理"}

<!--en:446a2f57-->
[Eckart–Young 证明]{.kicker}

<!--en:1c08f8b4-->
- **维数计数（$\dim\mathcal{K} + \dim\mathcal{V} > n$）**：任意满足 $\operatorname{rank}\mathbf{B} \le k$ 的竞争矩阵 $\mathbf{B}$ 的零空间 $\mathcal{K} = \ker\mathbf{B}$ 维数至少为 $n - k$，而 $\mathcal{V} = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_{k+1}\}$ 的维数为 $k + 1$。

<!--en:8aa8500f-->
- **非平凡交集**：由于 $(n - k) + (k + 1) = n + 1 > n$，$\mathcal{K} \cap \mathcal{V}$ 中必含单位向量 $\mathbf{x} = \sum_{i=1}^{k+1} c_i\mathbf{v}_i$（$\sum c_i^2 = 1$）满足 $\mathbf{B}\mathbf{x} = \mathbf{0}$。

<!--en:af7cdcdc-->
- **下界**：在该 $\mathbf{x}$ 上，$\mathbf{A}$ 至少拉伸 $\sigma_{k+1}$ 倍：
  $$\|\mathbf{A} - \mathbf{B}\|_2^2 \ge \|\mathbf{A}\mathbf{x}\|^2 = \sum_{i=1}^{k+1} c_i^2\sigma_i^2 \ge \sigma_{k+1}^2$$

<!--en:d2fe36ab-->
::: {.slide title="Weyl 不等式与 Frobenius 范数证明"}

<!--en:bbe6e269-->
[扰动与 Frobenius 界]{.kicker}

<!--en:c675117a-->
- **Weyl 引理**：将 $\mathbf{X} + \mathbf{Y}$ 与秩不超过 $(i+j-2)$ 的截断 $\mathbf{X}_{i-1} + \mathbf{Y}_{j-1}$ 比较，得 $\sigma_{i+j-1}(\mathbf{X} + \mathbf{Y}) \le \sigma_i(\mathbf{X}) + \sigma_j(\mathbf{Y})$。

<!--en:301f86d1-->
- **1-Lipschitz 稳定性（$j = 1$）**：$|\sigma_i(\mathbf{A} + \mathbf{E}) - \sigma_i(\mathbf{A})| \le \|\mathbf{E}\|_2$。

<!--en:b02dc226-->
- **Frobenius 证明（$j = k + 1$）**：$\sigma_i(\mathbf{A} - \mathbf{B}) \ge \sigma_{k+i}(\mathbf{A}) \implies \|\mathbf{A} - \mathbf{B}\|_F^2 \ge \sum_{i>k}\sigma_i^2$。

<!--en:8325b921-->
::: {.slide title="400×500 照片上的 Eckart–Young 定理"}

<!--en:f4d7a406-->
[低秩压缩]{.kicker}

<!--en:0401e6b4-->
- **幂律衰减（$\sigma_i \propto i^{-1.1}$）**：自然图像的奇异值快速衰减，仅用 $k = 20$ 个并矢即可保留 $99.4\%$ 的 Frobenius 能量（$8\%$ 相对误差），参数仅占 $9\%$，误差比投影到 20 个最大图像列（$31\%$ 误差）低近 $4\times$。

<!--en:ee83e44a-->
::: {.slide title="能量比、中心化与 SVD 去噪"}

<!--en:ac2363f5-->
[选择秩 k]{.kicker}

<!--en:fc7bc863-->
- **Frobenius 能量比**：秩 $k$ 保留的总平方能量占比直接决定相对 Frobenius 误差：
  $$\text{Energy}(k) = \frac{\sum_{i \le k} \sigma_i^2}{\sum_{i=1}^r \sigma_i^2} = 1 - \frac{\|\mathbf{A} - \mathbf{A}_k\|_F^2}{\|\mathbf{A}\|_F^2}$$

<!--en:6bc9b36e-->
- **均值主导与 Gavish–Donoho 去噪**：在未中心化的照片上，仅因平均亮度，$\sigma_1^2$ 就占去 $89\%$ 的能量；在加性噪声 $\mathbf{A} = \mathbf{B} + \mathbf{N}$（$\sigma_{\text{noise}}$）下，最优硬阈值丢弃低于 $\tfrac{4}{\sqrt{3}}\sqrt{n}\,\sigma_{\text{noise}} \approx 2.309\sqrt{n}\,\sigma_{\text{noise}}$ 的奇异值。

<!--en:e8285937-->
::: {.slide title="能量比、中心化与 SVD 去噪（续）"}

<!--en:ac2363f5-2-->
[选择秩 k]{.kicker}

<!--en:12883fff-->
::: {.slide title="基于中心化 SVD 的主成分分析"}

<!--en:01a7963e-->
[降维]{.kicker}

<!--en:71672a77-->
- **先中心化（$\tilde{\mathbf{X}} = \mathbf{X} - \mathbf{1}\bar{\mathbf{x}}^\top$）**：最优 $k$ 维仿射超平面总过样本均值 $\bar{\mathbf{x}}$，协方差为 $\mathbf{C} = \tfrac{1}{n}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} = \tfrac{1}{n}\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$。

<!--en:870e8729-->
- **最大方差 = 最小误差**：由 Rayleigh 与 Eckart–Young 定理，$\tilde{\mathbf{X}}$ 的主右奇异向量 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ 同时最大化投影方差（$\sigma_i^2/n$）并最小化重建误差：
  $$\tilde{\mathbf{X}}\mathbf{V}_k\mathbf{V}_k^\top = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^\top = \tilde{\mathbf{X}}_k$$

<!--en:1ea42704-->
::: {.slide title="代码中的 PCA 方差与重建误差"}

<!--en:653250e1-->
[实践中的 PCA]{.kicker}

<!--en:e8327347-->
在旋转 $36^\circ$、总体标准差为 $3.0$ 与 $0.8$ 的 300 点点云上，中心化数据的 SVD 恢复了主轴，且秩 1 均方误差与 $\sigma_2^2/n$ 吻合：

<!--en:e463bb22-->
**忘记中心化会怎样**？若不减去 `X.mean(0)`，$\mathbf{v}_1$ 会从原点指向点云质心 $\bar{\mathbf{x}}$，而非沿散布最宽的轴线。

<!--en:aa02b9ce-->
::: {.slide title="Moore–Penrose 伪逆 A⁺"}

<!--en:c3ab6d89-->
[求解线性方程组]{.kicker}

<!--en:6941a537-->
- **对非零拉伸求逆**：对任意 $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \in \mathbb{R}^{m \times n}$，*Moore–Penrose 伪逆* $\mathbf{A}^+ \in \mathbb{R}^{n \times m}$ 定义为：
  $$\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$$
  其中当 $\sigma_i > 0$ 时 $\boldsymbol{\Sigma}^+_{ii} = 1/\sigma_i$，否则为 $0$。

<!--en:584dadfc-->
- **最小范数最小二乘解（$\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$）**：在奇异坐标 $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ 与 $\mathbf{c} = \mathbf{U}^\top\mathbf{b}$ 下，$\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 = \sum_{i \le r}(\sigma_i y_i - c_i)^2 + \sum_{i > r} c_i^2$。

<!--en:5a3a695e-->
- **职责分离**：令 $y_i = c_i/\sigma_i$（$i \le r$）最小化残差，令零空间坐标 $y_i = 0$（$i > r$）最小化 $\|\mathbf{x}\| = \|\mathbf{y}\|$。

<!--en:b89786e5-->
::: {.slide title="作为谱滤波器的岭回归"}

<!--en:e5951b8f-->
[正则化最小二乘]{.kicker}

<!--en:88887837-->
- **小奇异值为何危险**：在 $\mathbf{A}^+\mathbf{b} = \sum_{i \le r} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\mathbf{v}_i$ 中，除以极小的 $\sigma_i$ 会将沿 $\mathbf{u}_i$ 方向的测量噪声放大 $1/\sigma_i$ 倍。

<!--en:dce07e2d-->
- **岭回归与截断 SVD 滤波因子**：岭回归 $\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 + \lambda\|\mathbf{x}\|^2$（权重衰减）平滑衰减 $\sigma_i^2 \ll \lambda$ 的方向，而非生硬截断：
  $$\mathbf{x}_\lambda = (\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b} = \sum_{i=1}^r \underbrace{\frac{\sigma_i^2}{\sigma_i^2 + \lambda}}_{\text{ridge filter}} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i$$

<!--en:476fa6b8-->
::: {.slide title="作为谱滤波器的岭回归（续）"}

<!--en:e5951b8f-2-->
[正则化最小二乘]{.kicker}

<!--en:dd6280ee-->
::: {.slide title="条件数 κ(A) = σ₁ / σᵣ"}

<!--en:7fee687a-->
[敏感性与条件数]{.kicker}

<!--en:951dbff6-->
- **极值拉伸之比**：$\kappa(\mathbf{A}) = \sigma_1/\sigma_r \ge 1$（正交矩阵 $\mathbf{Q}$ 有 $\kappa = 1$；奇异矩阵有 $\kappa = \infty$）。

<!--en:8952f9ff-->
- **相对误差放大**：用 $\delta\mathbf{b}$ 扰动 $\mathbf{A}\mathbf{x} = \mathbf{b}$，解的相对误差至多放大 $\kappa(\mathbf{A})$ 倍：$\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa(\mathbf{A})\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$。

<!--en:334a9eb7-->
- **Gram 平方效应**：$\kappa(\mathbf{A}^\top\mathbf{A}) = (\sigma_1/\sigma_r)^2 = \kappa(\mathbf{A})^2$。

<!--en:532e26c1-->
::: {.slide title="条件数放大与狭长山谷"}

<!--en:8ac50f08-->
[代码与优化中的条件数]{.kicker}

<!--en:1a3f826c-->
- **梯度下降中的之字形震荡**：在 $\tfrac{1}{2}\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2$ 上，等值面轴比为 $\kappa(\mathbf{A})$，而 Hessian 矩阵 $\mathbf{H} = \mathbf{A}^\top\mathbf{A}$ 的条件数为 $\kappa(\mathbf{A})^2$，导致梯度下降在陡峭谷壁间来回反弹。

<!--en:1a4f4500-->
::: {.slide title="LoRA：预训练权重的低秩适配"}

<!--en:c282af95-->
[现代深度学习中的 SVD]{.kicker}

<!--en:66c5e62b-->
- **并行秩 $k$ 旁路**：LoRA 冻结预训练权重 $\mathbf{W} \in \mathbb{R}^{m \times n}$，仅学习秩 $k$ 更新 $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$（$\mathbf{B} \in \mathbb{R}^{m \times k}$，$\mathbf{A} \in \mathbb{R}^{k \times n}$）：
  $$\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$$

<!--en:d88c4699-->
- **$256\times$ 参数压缩**：对 $4096 \times 4096$ Transformer 层（$16.8\text{M}$ 权重），秩 $k = 8$ 仅训练 $k(m+n) = 65{,}536$ 个参数（$0.39\%$），合并回 $\mathbf{W}$ 后零推理开销。

<!--en:e7632779-->
- **Eckart–Young 说明了什么**：任意全量更新 $\Delta\mathbf{W}_{\text{full}}$ 都可由秩 $k$ 适配器在 $\sigma_{k+1}(\Delta\mathbf{W}_{\text{full}})$ 内逼近；LoRA 奏效是因为*存在某个*低秩更新能达到低损失，这是经验发现而非 Eckart–Young 的推论。

<!--en:bb7116ae-->
::: {.slide title="极分解与 Muon 的 Newton–Schulz 循环"}

<!--en:3404bb3f-->
[正交化矩阵更新]{.kicker}

<!--en:848c8ee2-->
- **极因子（$\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$）**：最近的正交矩阵（$\sigma_i \to 1$），Muon 借此以单位尺度更新所有活跃方向。

<!--en:16ebe4d9-->
- **纯矩阵乘法 Newton–Schulz 循环**：从 $\mathbf{M}/\|\mathbf{M}\|_F$ 出发迭代 $\mathbf{X}_{t+1} = \tfrac{1}{2}(3\mathbf{X}_t - \mathbf{X}_t\mathbf{X}_t^\top\mathbf{X}_t)$，等价于对奇异值施加 $p(\sigma) = \tfrac{1}{2}(3\sigma - \sigma^3) \to 1$。

<!--en:01874494-->
::: {.slide title="极分解与 Muon 的 Newton–Schulz 循环（续）"}

<!--en:3404bb3f-2-->
[正交化矩阵更新]{.kicker}

<!--en:caa05cc5-->
::: {.slide title="谱规范化与度量衰减"}

<!--en:12a018c4-->
[控制与审视谱]{.kicker}

<!--en:4324e5b6-->
- **经由 $\sigma_1 = \|\mathbf{W}\|_2$ 控制 Lipschitz 常数**：由于 $\|\mathbf{W}\mathbf{x} - \mathbf{W}\mathbf{x}'\| \le \sigma_1\|\mathbf{x} - \mathbf{x}'\|$，谱规范化将 $\mathbf{W}$ 除以 $\sigma_1$ 的估计值，该估计通过每步更新执行 1 轮交替幂迭代（$\mathbf{u} \leftarrow \mathbf{W}\mathbf{v}$，$\mathbf{v} \leftarrow \mathbf{W}^\top\mathbf{u}$）持续追踪。

<!--en:0cf125e8-->
- **低秩必须实测而非假定**：对比 $400 \times 500$ 高斯噪声矩阵与中心化猫照片，可见低秩压缩依赖于谱衰减：

<!--en:77589ef0-->
::: {.slide title="概念检验：SVD、Eckart–Young 与条件数"}

<!--en:26a317d8-->
[检验理解]{.kicker}

<!--en:f2fddd7e-->
1. **奇异值与特征值**：对特征值为 $2 \pm i$（$|\lambda| = \sqrt{5}$）的矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$，其奇异值等于 $\sqrt{5}$ 吗？$\sigma_1, \sigma_2$ 与 $\det\mathbf{A} = 5$ 有何关系？

<!--en:e4ee50ac-->
2. **错切矩阵的条件数**：错切矩阵 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 的奇异值为 $\sigma_1 = \varphi$ 与 $\sigma_2 = 1/\varphi$（$\varphi \approx 1.618$）。$\kappa(\mathbf{T})$ 与 $\kappa(\mathbf{T}^\top\mathbf{T})$ 分别是多少？

<!--en:56eaab30-->
3. **欠定伪逆**：对单个方程 $x_1 + x_2 = 2$，伪逆返回什么解 $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$？为什么？

<!--en:51647851-->
**解答**：
**1**. 否：$\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ 的特征值为 $\sigma_{1,2}^2 = (15 \pm 5\sqrt{5})/2$，得 $\sigma_1 \approx 3.618$ 与 $\sigma_2 \approx 1.382$；二者之积 $\sigma_1\sigma_2 = 5 = |\det\mathbf{A}| = |\lambda_1\lambda_2|$。
**2**. $\kappa(\mathbf{T}) = \sigma_1/\sigma_2 = \varphi / (1/\varphi) = \varphi^2 \approx 2.618$，构造 Gram 矩阵使其平方，得 $\kappa(\mathbf{T}^\top\mathbf{T}) = \varphi^4 \approx 6.854$。
**3**. $\hat{\mathbf{x}} = (1, 1)$，即直线 $x_1 + x_2 = 2$ 上离原点唯一的最近点（沿零空间向量 $(1, -1)$ 的分量为零）。

<!--en:bdfd89ce-->
::: {.slide title="小结：奇异值分解"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:90899ac6-->
| 概念 / 工具 | 数学表达式 | 核心性质与深度学习作用 |

<!--en:7e10e6bb-->
| **SVD 与并矢和** | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ | 对任意 $m \times n$ 矩阵存在；$\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$ 且 $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ |

<!--en:a31b6905-->
| **四基本子空间与范数** | $r = \#\{\sigma_i > 0\}$，$\|\mathbf{A}\|_2 = \sigma_1$，$\|\mathbf{A}\|_F^2 = \sum \sigma_i^2$ | $\mathbf{v}_{1..r}$ 张成行空间，$\mathbf{v}_{r+1..n}$ 零空间，$\mathbf{u}_{1..r}$ 列空间，$\mathbf{u}_{r+1..m}$ 左零空间 |

<!--en:6dcfc3e0-->
| **Eckart–Young 与 PCA** | $\|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}$，$\|\mathbf{A} - \mathbf{A}_k\|_F^2 = \sum_{i>k} \sigma_i^2$ | 截断 SVD $\mathbf{A}_k$ 为最优秩 $k$ 近似；作用于中心化数据 $\tilde{\mathbf{X}}_k$ 即得 PCA |

<!--en:46013541-->
| **伪逆与岭回归** | $\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$，滤波 $\frac{\sigma_i^2}{\sigma_i^2 + \lambda}$ | $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ 为最小范数最小二乘解；岭回归抑制小 $\sigma_i$ 噪声 |

<!--en:507f86d3-->
| **条件数 $\kappa(\mathbf{A})$** | $\kappa(\mathbf{A}) = \sigma_1/\sigma_r$，$\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$ | 界定误差放大与山谷狭长程度；$\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ |

<!--en:a15e9770-->
| **LoRA、Muon 与 Lipschitz** | $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$，$\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$，$\mathbf{W}/\sigma_1$ | LoRA 压缩适配器；Newton–Schulz 为 Muon 计算 $\mathbf{U}\mathbf{V}^\top$；$\sigma_1$ 界定层拉伸 |
