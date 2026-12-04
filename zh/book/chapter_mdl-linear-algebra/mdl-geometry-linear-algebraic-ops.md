<!--en:9c9d630d-->
# 向量、夹角与投影

<!--en:5bc50d68-->
在基础篇各章中，我们将每个输入都表示为向量：图像化为一列像素值，词元化为一个嵌入。归根结底，机器学习模型在这些向量上执行三种几何操作。它们*比较*向量，例如度量两个嵌入是否相似；它们*拟合*向量，例如寻找最匹配目标的特征组合；它们*分离*向量，例如分类器判定输入落在边界哪一侧。在二维平面上，每种操作都对应着熟悉的长度、夹角与影子图景。然而真实输入栖身于无人能画出的数百乃至数千维空间。这些几何图景在那里还有意义吗？

<!--en:7ee4d288-->
区分 T 恤与长裤提供了一个具体检验。每张 $28 \times 28$ Fashion-MNIST 图像（:numref:`sec_fashion_mnist`）是 $784$ 个像素强度组成的列表，因而是 $\mathbb{R}^{784}$ 中的一个点。考虑所能想到的最简规则：算出平均 T 恤与平均长裤，再把每张新图像归给距离更近的那个均值。在平面上，“更近”一眼便知；在 $\mathbb{R}^{784}$ 中，它化作每张图像只需一次点积的计算。在这两类的 $2{,}000$ 张测试图像上，这条规则的准确率高达约 $92\%$。如此朴素的规则竟能奏效，说明两团点云相距甚远，距离等几何概念即便在肉眼看不见的高维空间中依然意义十足。

<!--en:cbcdeee9-->
将平面几何带入任意维度的正是点积。长度是点积的平方根，一个向量在另一个向量上的影子是点积之比，两向量之间的夹角则由它们直接定义。我们将分三步展开这套几何。首先考察一对向量：向直线投影、两向量夹角，以及 Cauchy–Schwarz 不等式——:numref:`sec_linear-algebra` 曾用代数方法证明过它，本节将从直角三角形重新证明。其次引入全章赖以展开的子空间语言（张成、线性无关、基与维数），将最小二乘求解为投影，并以 QR 分解作为计算工具。第三步将这些思想带入高维图像，追问 $\mathbb{R}^d$ 中无关向量有多相似，并将线性分类器解读为超平面。

<!--en:0182e39c-->
三条结论尤为突出：投影的残差正交于所投影的直线或子空间，这正是投影成为最近点的原因；Cauchy–Schwarz 不等式确保夹角在任意维度下都有良好定义；$\mathbb{R}^d$ 中随机方向间余弦的典型尺度为 $1/\sqrt{d}$。除加载数据集外，本节所有代码均为纯 NumPy，在各框架下运行方式完全一致。

<!--en:43823348-->
## 向量及其几何意义

<!--en:d7802703-->
### 点与方向

<!--en:cb61033d-->
我们可以用两种互补的方式想象一个向量。看作*点*时，$\mathbf{v} = (3, 2)$ 标出*原点*向右 $3$ 单位、向上 $2$ 单位的位置。这一视角将整个数据集化作一团点云，使区分 T 恤与长裤等分类任务变成将两团点云分开的几何问题。看作*方向*（或位移）时，同一个向量指示我们向右走 $3$ 步、向上走 $2$ 步。由于位移可以从任意位置出发，:numref:`fig_mdl-la-vectors` 中所有平行箭头表示的都是同一个向量。

<!--en:95cb6fca-->
![解读向量的两种方式：左图看作坐标为 $(x, y)$ 的*点*；右图看作可从任意处出发的*方向*箭头，图中所有箭头均表示同一个向量 $(3, 2)$。](../img/mdl-la-vectors.svg)

<!--en:6427ec43-->
方向视角让向量加法一目了然：先沿第一个箭头走，再从其箭头尖端沿第二个箭头走，如 :numref:`fig_mdl-la-vector-add` 所示。

<!--en:32984767-->
![首尾相接的向量加法：先沿第一支箭头行进，再从其终点沿第二支箭头行进。](../img/mdl-la-vector-add.svg)

<!--en:5e069ed1-->
减法同理。因为 $\mathbf{u} = \mathbf{v} + (\mathbf{u}-\mathbf{v})$，差 $\mathbf{u}-\mathbf{v}$ 就是把我们从点 $\mathbf{v}$ 带到点 $\mathbf{u}$ 的位移箭头。

<!--en:63536ed4-->
本节其余全部内容都生长自同一种运算——:numref:`sec_linear-algebra` 引入的*点积*。给定两个向量 $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$，点积将对应分量相乘再求和：

<!--en:d4c9e49e-->
由于点积对称，$\mathbf{u}^\top\mathbf{v} = \mathbf{v}^\top\mathbf{u}$，我们常将其写作 $\mathbf{u}\cdot\mathbf{v}$：把两者想象成箭头时用点号，嵌入矩阵表达式时用转置。对 $\mathbf{u} = (1, 3)$ 与 $\mathbf{v} = (2, 1)$，有 $\mathbf{u}\cdot\mathbf{v} = 2 + 3 = 5$，且 $\mathbf{u}$ 的长度平方为 $\mathbf{u}\cdot\mathbf{u} = 1 + 9 = 10$。

<!--en:4f07e707-->
### 向直线投影

<!--en:fb98743b-->
向量 $\mathbf{v}$ 有多少成分沿着另一个向量 $\mathbf{w}$？等价地，哪个标量倍数 $t\mathbf{w}$ 离 $\mathbf{v}$ 最近？这是线性代数中最简单的拟合问题：我们用单一方向近似 $\mathbf{v}$，并寻找最佳系数 $t$。

<!--en:7fb2c9c3-->
不妨在 $\mathbf{v} = (1, 3)$ 与 $\mathbf{w} = (2, 1)$ 上试几个 $t$ 值。当 $t = 1$ 时，误差 $\mathbf{v} - t\mathbf{w} = (-1, 2)$ 的长度平方为 $5$。当 $t = 0.5$ 时，误差为 $(0, 2.5)$，长度平方为 $6.25$；当 $t = 1.5$ 时，误差为 $(-2, 1.5)$，长度平方同样为 $6.25$。最小值落在 $t = 1$ 处，给出最近点 $(2, 1)$。我们称剩余误差为*残差*。此处残差为 $\mathbf{r} = (-1, 2)$，注意它与 $\mathbf{w}$ 的点积：$\mathbf{r}\cdot\mathbf{w} = -2 + 2 = 0$。最短误差与直线成直角。更妙的是，长度平方满足直角三角形关系：$\|\mathbf{v}\|^2 = 10$，最近点长度平方为 $5$，残差长度平方为 $5$，恰好 $10 = 5 + 5$。

<!--en:78ef8837-->
这一规律在任意维度下均成立。

<!--en:f11f6e46-->
**命题（正交投影）**。*设 $\mathbf{w} \neq \mathbf{0}$。离 $\mathbf{v}$ 最近的 $\mathbf{w}$ 的倍数是*

<!--en:b4cb8a0e-->
*且残差 $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v}$ 满足 $\mathbf{r}\cdot\mathbf{w} = 0$。*

<!--en:7392742b-->
**证明**。将误差平方视作 $t$ 的函数并求最小。展开 $\mathbf{v} - t\mathbf{w}$ 与自身的点积，得到关于 $t$ 的二次函数：

<!--en:ad464355-->
由于首项系数 $\|\mathbf{w}\|^2$ 为正，$q(t)$ 在导数 $q'(t) = 2\|\mathbf{w}\|^2 t - 2\,\mathbf{v}\cdot\mathbf{w}$ 为零处取得唯一最小值，即 $t^\star = (\mathbf{v}\cdot\mathbf{w}) / (\mathbf{w}\cdot\mathbf{w})$。代入 $t^\star$ 即得 :eqref:`eq_mdl-projection`。检验残差可得 $\mathbf{r}\cdot\mathbf{w} = \mathbf{v}\cdot\mathbf{w} - t^\star\,\mathbf{w}\cdot\mathbf{w} = 0$。$\blacksquare$

<!--en:64f6be81-->
在我们的算例中，$q(t) = 5t^2 - 10t + 10$，在 $t^\star = 5/5 = 1$ 处取得最小值 $5$，印证了试算结果。我们称 $\operatorname{proj}_{\mathbf{w}}\mathbf{v}$ 为 $\mathbf{v}$ 在 $\mathbf{w}$ 上的*投影*或*影子*。投影捕获 $\mathbf{v}$ 与 $\mathbf{w}$ 对齐的部分，残差捕获与之垂直的部分。注意为何要求 $\mathbf{w} \neq \mathbf{0}$：零向量不定义任何方向，取 $\mathbf{w} = \mathbf{0}$ 会导致除以零。

<!--en:3c8c7e7e-->
正是这一直角让长度平方得以干净相加。每当 $\mathbf{a}\cdot\mathbf{b} = 0$ 时，称两个向量 $\mathbf{a}$ 与 $\mathbf{b}$ *正交*。展开两者之和的长度平方即得*勾股定理*（Pythagoras 定理）：

<!--en:17fcc80b-->
在任意维度下，正交分量的长度平方直接相加而无交叉项。将其应用于分解 $\mathbf{v} = \operatorname{proj}_{\mathbf{w}}\mathbf{v} + \mathbf{r}$，即得 $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$，对应于算例中的 $10 = 5 + 5$。

<!--en:6bd8ab0a-->
我们还需要影子的长度以及标示它与 $\mathbf{w}$ 同向还是反向的符号。将系数 $t^\star$ 乘以 $\|\mathbf{w}\|$ 即得这一*有向长度*：

<!--en:e2b6348d-->
在算例中它等于 $5/\sqrt{5} = \sqrt{5}$，即 $(2, 1)$ 的长度。这一有向长度将在本节末尾再度出现，成为点到超平面的有向距离。:numref:`fig_mdl-la-projection` 完整展示了这套几何关系。

<!--en:68c6ab69-->
![（a）$\mathbf{v}=(1, 3)$ 在 $\mathbf{w}=(2, 1)$ 上的投影（影子）为 $(2, 1)$；残差 $(-1, 2)$ 与 $\mathbf{w}$ 垂直，因此 $\|\mathbf{v}\|^2 = 10 = 5 + 5$。（b）Cauchy–Schwarz 取等情形：$\mathbf{v}$ 与 $\mathbf{w}$ 共线，残差为零。](../img/mdl-la-projection.svg)

<!--en:5157fe18-->
### Cauchy–Schwarz 不等式与夹角

<!--en:5034ed7d-->
在 $784$ 维空间里没有量角器。“两张图像之间的夹角”还能有意义吗？出人意料的是，答案来自一个简单得多的问题：向量的影子有可能比向量本身更长吗？:numref:`fig_mdl-la-projection` 的（a）图说不可能，因为影子是以 $\mathbf{v}$ 为斜边的直角三角形的一条直角边。勾股定理把这幅图化作适用于任意维度的证明。

<!--en:20fd32c9-->
**命题（Cauchy–Schwarz 不等式）**。*对任意向量 $\mathbf{v}, \mathbf{w}$，*

<!--en:c2873e0f-->
*等号成立当且仅当 $\mathbf{v}$ 与 $\mathbf{w}$ 共线（其一为另一者的标量倍）。*

<!--en:9c1f295e-->
**证明**。若 $\mathbf{w} = \mathbf{0}$，两端均为零且两向量共线。否则将 $\mathbf{v}$ 拆为在 $\mathbf{w}$ 上的投影与正交残差 $\mathbf{r}$。由勾股定理 :eqref:`eq_mdl-pythagoras`，

<!--en:cd096625-->
两端同乘 $\|\mathbf{w}\|^2$ 并开平方即得不等式。等号成立当且仅当 $\mathbf{r} = \mathbf{0}$，即 $\mathbf{v} = t^\star\mathbf{w}$。反之，若 $\mathbf{v} = t\mathbf{w}$，则 $|\mathbf{v}\cdot\mathbf{w}| = |t|\,\|\mathbf{w}\|^2 = \|\mathbf{v}\|\,\|\mathbf{w}\|$。$\blacksquare$

<!--en:fa7a1120-->
通俗地说，向量的影子绝不会比向量本身长，仅当残差一无所剩时二者才等长。:numref:`sec_linear-algebra` 曾用代数方法证明 Cauchy–Schwarz 不等式，而此处它直接从 :numref:`fig_mdl-la-projection` 的（a）图流露而出，（b）图则展示了取等情形。

<!--en:ad1703e5-->
现在我们可以在任意维度下定义夹角了。在平面中，余弦定理给出 $\mathbf{v}\cdot\mathbf{w} = \|\mathbf{v}\|\|\mathbf{w}\|\cos\theta$（:numref:`sec_linear-algebra`）。在 $\mathbb{R}^d$ 中没有实体三角形可供测量，因此我们将这条恒等式转化为定义。对非零向量 $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$，它们之间的*夹角*定义为

<!--en:6d39c8db-->
由于 $\arccos$ 仅在 $[-1, 1]$ 上有定义，该公式唯有当比值落在该区间内时才有意义，而 Cauchy–Schwarz 不等式保证它恒落其中。于是夹角在任意维度下都有良好定义，平面点积公式也随即在所有维度成立：

<!--en:e027dd9b-->
Cauchy–Schwarz 的两种取等情形分别对应 $\theta = 0$（两向量同向）与 $\theta = \pi$（两向量反向）。

<!--en:fd46839c-->
一个自然的问题是：这一代数定义是否与量角器实际测出的夹角一致？完全一致。任意两个向量都落在同一个平面内（若共线则落在同一直线上），而在该平面内普通平面几何照常适用。投影为该平面提供了直角坐标系：令 $\mathbf{q}_1 = \mathbf{w}/\|\mathbf{w}\|$，并在 $\mathbf{r} \neq \mathbf{0}$ 时令 $\mathbf{q}_2 = \mathbf{r}/\|\mathbf{r}\|$。这两个向量具有单位长度且相互正交，因此它们线性组合的点积与 $\mathbb{R}^2$ 中的点积完全一致。在此坐标系下，$\mathbf{w} = (\|\mathbf{w}\|, 0)$ 而 $\mathbf{v} = (\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|,\ \|\mathbf{r}\|)$。量角器在这两支平面箭头间测得的夹角余弦正是 $(\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|)/\|\mathbf{v}\|$，与 :eqref:`eq_mdl-angle_formula` 丝毫不差。对算例中的 $\mathbf{v} = (1, 3)$ 与 $\mathbf{w} = (2, 1)$，有 $\cos\theta = 5/(\sqrt{10}\sqrt{5}) = 1/\sqrt{2}$，即 $\theta = 45^\circ$。

<!--en:c37d00ee-->
对非零向量，正交意味着 $\theta = \pi/2$。通过 $\mathbf{v}\cdot\mathbf{w} = 0$ 定义正交还有一个小便利：它一并囊括了零向量——尽管零向量没有定义夹角，但它与任何向量正交。

<!--en:5ee71a04-->
把 :eqref:`eq_mdl-angle_formula` 写成代码只需两行，不过有一处实用防线值得留意。我们在算例向量对以及一对刻意构造的棘手共线向量 $\mathbf{v} = (10^8 + 1, 3, 7)$ 与 $3\mathbf{v}$（真实余弦为 $1$、真实夹角为 $0$）上测试它。对共线对，我们还打印原始余弦减 $1$ 的值以及未截断时的 `arccos` 结果。

<!--en:3f9251d9-->
第一个输出是 $0.785 = \pi/4$，与算例的 $45^\circ$ 吻合。其余三个数值说明了为何 `np.clip` 不可或缺。在精确算术中，Cauchy–Schwarz 保证比值留在 $[-1, 1]$ 内；在浮点算术中，舍入误差可能将其推出边界一个末位单位：此处共线对得出 $1 + 2.2 \times 10^{-16}$，导致 `np.arccos` 返回 `nan`。将其截断至 $[-1, 1]$ 便恢复了正确答案 $0$。

<!--en:7e89e81d-->
Cauchy–Schwarz 还表明，两向量之和的长度绝不超过各自长度之和。展开 $\|\mathbf{v} + \mathbf{w}\|^2$ 并借助 :eqref:`eq_mdl-cauchy-schwarz` 将交叉项 $2\,\mathbf{v}\cdot\mathbf{w}$ 放缩为 $2\,\|\mathbf{v}\|\|\mathbf{w}\|$，即得*三角不等式* $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$，与 :numref:`sec_linear-algebra` 一致。

<!--en:1b1046c8-->
## 子空间与最小二乘

<!--en:d3495f0e-->
### 张成、基与子空间

<!--en:419d5f9e-->
假设我们在 $t = 0, 1, 2$ 处对某个物理量测量三次，希望用一条直线 $C + Dt$ 最佳拟合这些数据。将测量值堆叠为向量 $\mathbf{y} \in \mathbb{R}^3$，将时刻收集为 $\mathbf{t} = (0, 1, 2)$，并记 $\mathbf{1} = (1, 1, 1)$。在这三个时刻对直线求值得到向量 $C\mathbf{1} + D\mathbf{t}$。因此寻找最佳拟合直线，就是寻找形如 $C\mathbf{1} + D\mathbf{t}$ 且离 $\mathbf{y}$ 最近的向量。当 $C$ 与 $D$ 遍取全体实数时，这些候选向量扫出 $\mathbb{R}^3$ 中一个过原点的平面。向直线投影处理了单个方向；要处理平面及其高维推广，我们需要一小套标准术语。已熟悉张成、基与子空间的读者可直接跳至下一小节，继续完成直线拟合。

<!--en:bef40482-->
加权和 $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ 称为 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ 的*线性组合*。所有此类组合构成的集合称为它们的*张成*（span）：

<!--en:a9e21417-->
在 $\mathbb{R}^2$ 中（:numref:`fig_mdl-la-span`），单个非零向量的张成是沿其方向过原点的直线，而不在同一过原点直线上的两个向量则张成整个平面。在直线拟合问题中，所有候选拟合构成的集合正是 $\operatorname{span}(\mathbf{1}, \mathbf{t})$。

<!--en:e12cb16d-->
![左：单个非零向量 $\mathbf{v}$ 的张成是其所有标量倍构成的集合，形成过原点的直线，即一维子空间。右：不在同一过原点直线上的两个向量张成整个平面；虚线平行四边形将 $\mathbf{x}$ 分解为 $2\mathbf{u} + \mathbf{w}$，由于 $\mathbf{u}$ 与 $\mathbf{w}$ 线性无关，坐标唯一。](../img/mdl-la-span.svg)

<!--en:b5eefee7-->
注意张成对加法与数乘总是封闭的：两个线性组合相加或乘以实数，所得仍是线性组合。任何具备这两条封闭性质的非空向量集合称为*子空间*。每个子空间必包含零向量 $\mathbf{0}$（将任意元素乘以 $0$ 即可），因此不过原点的直线或平面不是子空间。在 $\mathbb{R}^2$ 中，子空间只有原点本身、过原点的直线以及 $\mathbb{R}^2$ 自身；在 $\mathbb{R}^3$ 中，过原点的平面也加入其中。

<!--en:db1a9cbc-->
张成子空间的向量列表可能包含冗余：只要某个向量已落在其余向量的张成中，就可以将其去掉而不缩小张成。当不存在此类冗余——即线性组合 $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ 等于 $\mathbf{0}$ 的唯一方式是每个 $a_i = 0$ 的平凡组合——时，称这组向量*线性无关*。我们的向量 $\mathbf{1}$ 与 $\mathbf{t}$ 线性无关：$a_1\mathbf{1} + a_2\mathbf{t} = (a_1,\, a_1 + a_2,\, a_1 + 2a_2)$ 仅在 $a_1 = a_2 = 0$ 时为零。

<!--en:67c38f91-->
子空间的*基*（basis）是张成该子空间的线性无关向量列表。熟悉的 $\mathbf{e}_1 = (1, 0)$ 与 $\mathbf{e}_2 = (0, 1)$ 构成 $\mathbb{R}^2$ 的*标准基*，但 :numref:`fig_mdl-la-span` 中倾斜的一对向量同样是合格的基。线性代数的一条基本定理（此处不加证明地引用）指出，同一子空间的任意两组基包含相同数量的向量；这一共同数量称为子空间的*维数*。这赋予了“$d$ 维空间”中 $d$ 以确切含义：$\mathbb{R}^d$ 的维数是 $d$，因为 $\mathbf{e}_1, \ldots, \mathbf{e}_d$ 是它的一组基。同样，我们的候选拟合直线构成 $\mathbb{R}^3$ 的一个二维子空间。

<!--en:317ca8f8-->
正是线性无关赋予了子空间中每个点唯一的坐标。若 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ 是子空间 $S$ 的一组基，则每个 $\mathbf{x} \in S$ 都只能以唯一方式写成 $\mathbf{x} = a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$。由于基张成 $S$，至少存在一种表示；若存在系数分别为 $a_i$ 与 $b_i$ 的两种表示，相减得 $\sum_i (a_i - b_i)\,\mathbf{v}_i = \mathbf{0}$，而线性无关迫使每个 $i$ 均有 $a_i = b_i$。

<!--en:ad2b1e90-->
一旦选定基，$k$ 维子空间就与 $\mathbb{R}^k$ 毫无二致：每个点都由其系数元组 $(a_1, \ldots, a_k)$ 唯一命名。在直线拟合中，这些坐标正是截距 $C$ 与斜率 $D$。

<!--en:629b53ef-->
### 向子空间投影

<!--en:381ab7b6-->
回到直线拟合，取具体测量值 $\mathbf{y} = (6, 0, 0)$。我们需要在平面 $\operatorname{span}(\mathbf{1}, \mathbf{t})$ 中寻找离 $\mathbf{y}$ 最近的点 $C\mathbf{1} + D\mathbf{t}$。向单条直线投影时，最近点留下的残差与该直线正交；向平面投影时，残差应与整个平面正交，从而同时与 $\mathbf{1}$ 和 $\mathbf{t}$ 正交（片刻后即加证明）。令这两个点积为零，得到两个未知数的两个线性方程：

<!--en:223d0bdd-->
用第二式减第一式得 $2D = -6$，于是 $D = -3$、$C = 5$。最佳拟合直线为 $5 - 3t$。它在 $t = 0, 1, 2$ 处的预测值为 $(5, 2, -1)$，留下残差 $\mathbf{r} = \mathbf{y} - (5, 2, -1) = (1, -2, 1)$。两项正交检验均成立：$\mathbf{r}\cdot\mathbf{1} = 1 - 2 + 1 = 0$ 且 $\mathbf{r}\cdot\mathbf{t} = 0 - 2 + 2 = 0$。勾股定理再次干净地拆分了 $\mathbf{y}$ 的长度平方：$36 = 30 + 6$。作为对比，仅将 $\mathbf{y}$ 向 $\mathbf{1}$ 投影给出常数拟合 $\mathbf{y}\cdot\mathbf{1}/\mathbf{1}\cdot\mathbf{1} = 2$（样本均值），其残差 $(4, -2, -2)$ 的长度平方为 $24$；允许沿 $\mathbf{t}$ 引入斜率后，平方误差从 $24$ 降至 $6$。:numref:`fig_mdl-la-least-squares` 在 $\mathbb{R}^3$ 中展示了这一投影。

<!--en:5881c1fd-->
![作为投影的最小二乘：测量值 $\mathbf{y}=(6, 0, 0)$ 位于候选直线平面 $C\mathbf{1}+D\mathbf{t}$ 之外；平面内最近点为 $(5, 2, -1)$（直线 $5-3t$），残差 $(1, -2, 1)$ 同时垂直于 $\mathbf{1}$ 与 $\mathbf{t}$。](../img/mdl-la-least-squares.svg)

<!--en:806b6db2-->
为简洁地陈述与证明一般结论，最好选取一组两两正交且具有单位长度的基。若子空间 $S \subseteq \mathbb{R}^n$ 的基 $\mathbf{q}_1, \ldots, \mathbf{q}_k$ 满足每个向量 $\|\mathbf{q}_i\| = 1$ 且不同向量 $\mathbf{q}_i\cdot\mathbf{q}_j = 0$，则称其为*标准正交基*。任何有限张成列表都存在这样的基：:numref:`subsec_mdl-gram-schmidt` 仅用向直线投影便构造出它。将这些基向量排作 $n \times k$ 矩阵 $\mathbf{Q}$ 的各列，标准正交性即化为紧凑形式 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$，因为 $\mathbf{Q}^\top\mathbf{Q}$ 的 $(i, j)$ 项正是 $\mathbf{q}_i\cdot\mathbf{q}_j$。全章中，我们专以字母 $\mathbf{Q}$ 表示列标准正交的矩阵。下面这条命题是全章最常调用的核心基石。

<!--en:1065ae07-->
**命题（向子空间投影）**。*设 $\mathbf{Q}$ 具有张成 $S$ 的标准正交列，并令 $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$。则对任意 $\mathbf{x} \in \mathbb{R}^n$：*
（i）*$\mathbf{P}\mathbf{x} \in S$，且残差 $\mathbf{x} - \mathbf{P}\mathbf{x}$ 与 $S$ 中每个向量正交；*
（ii）*$\mathbf{P}\mathbf{x}$ 是 $S$ 中离 $\mathbf{x}$ 唯一的最近点；*
（iii）*$\mathbf{P}^2 = \mathbf{P}$ 且 $\mathbf{P}^\top = \mathbf{P}$。*

<!--en:ac543032-->
**证明**。对（i），$\mathbf{P}\mathbf{x} = \mathbf{Q}(\mathbf{Q}^\top\mathbf{x})$ 是 $\mathbf{Q}$ 各列的线性组合，因此落在 $S$ 中。用 $\mathbf{Q}^\top$ 左乘残差得

<!--en:0d321c20-->
于是残差与每列 $\mathbf{q}_i$ 正交，从而与它们的任意线性组合正交。对（ii），任取 $\mathbf{s} \in S$ 并写作 $\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{P}\mathbf{x}) + (\mathbf{P}\mathbf{x} - \mathbf{s})$。由于 $\mathbf{P}\mathbf{x} - \mathbf{s}$ 在 $S$ 中而 $\mathbf{x} - \mathbf{P}\mathbf{x}$ 正交于 $S$，由勾股定理 :eqref:`eq_mdl-pythagoras` 得

<!--en:70de726d-->
等号仅在 $\mathbf{s} = \mathbf{P}\mathbf{x}$ 时成立。对（iii），$\mathbf{P}^2 = \mathbf{Q}(\mathbf{Q}^\top\mathbf{Q})\mathbf{Q}^\top = \mathbf{Q}\mathbf{Q}^\top = \mathbf{P}$，且 $\mathbf{P}^\top = (\mathbf{Q}^\top)^\top\mathbf{Q}^\top = \mathbf{P}$。$\blacksquare$

<!--en:bbf24b27-->
反之，（i）中的正交条件唯一确定了最近点。若某个 $\mathbf{s} \in S$ 留下的残差 $\mathbf{x} - \mathbf{s}$ 正交于 $S$，则差 $\mathbf{P}\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{s}) - (\mathbf{x} - \mathbf{P}\mathbf{x})$ 既在 $S$ 中又正交于 $S$，从而与自身正交，迫使 $\mathbf{s} = \mathbf{P}\mathbf{x}$。这正是直线拟合中求解两条正交方程必定给出最近点的原因。

<!--en:6b0a66d2-->
性质（iii）的两半各有清晰的几何含义。恒等式 $\mathbf{P}^2 = \mathbf{P}$ 表示再投影一次不会产生任何变化，因为首次投影已落在 $S$ 内。对称性 $\mathbf{P}^\top = \mathbf{P}$ 则是投影成为*正交*投影的关键。满足 $\mathbf{P}^2 = \mathbf{P}$ 却不对称的矩阵是*斜投影*算子：它沿倾斜方向将向量映入其列空间，通常错过最近点（练习 :exref:`ex_mdl-geometry-linear-algebraic-ops-projectors`）。在一维情形 $k = 1$ 下，取单个单位列 $\mathbf{q} = \mathbf{w}/\|\mathbf{w}\|$，矩阵 $\mathbf{P} = \mathbf{q}\mathbf{q}^\top$ 即直接退化为前文的直线投影 :eqref:`eq_mdl-projection`。

<!--en:b116e9c4-->
直线拟合是*最小二乘*（线性回归的核心优化问题）的一个特例。设 $\mathbf{A}$ 为数据矩阵，行对应样本、列对应特征，并设 $\mathbf{y}$ 为目标向量。最小二乘寻求使平方误差最小的系数向量 $\mathbf{x}$：

<!--en:2ea316d1-->
当 $\mathbf{x}$ 遍取所有系数向量时，$\mathbf{A}\mathbf{x}$ 扫出 $\mathbf{A}$ 各列的张成，称为其*列空间* $\operatorname{col}(\mathbf{A})$。因此最小二乘寻求的是 $\operatorname{col}(\mathbf{A})$ 中离 $\mathbf{y}$ 最近的点。由投影命题，该点正是使残差 $\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}$ 正交于 $\mathbf{A}$ 每一列的点。将这一正交条件写作 $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0}$，即得*正规方程*：

<!--en:24a0a268-->
这正是我们手解的 $2 \times 2$ 方程组的矩阵形式：对直线拟合，$\mathbf{A} = [\mathbf{1}\ \mathbf{t}]$ 给出 $\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}3&3\\3&5\end{smallmatrix}\right)$ 与 $\mathbf{A}^\top\mathbf{y} = (6, 0)$。只要 $\mathbf{A}$ 的各列线性无关，$\mathbf{A}^\top\mathbf{A}$ 就可逆，最优系数 $\hat{\mathbf{x}}$ 唯一。即便各列线性相关，拟合向量 $\mathbf{A}\hat{\mathbf{x}}$ 依然唯一——它仍是 $\operatorname{col}(\mathbf{A})$ 中的最近点——只是可能有多个系数向量 $\hat{\mathbf{x}}$ 给出它。

<!--en:e863250c-->
于是代码中有两条路径可算出拟合 $5 - 3t$：直接求解正规方程，或利用 $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ 投影。为获取 $\mathbf{Q}$，我们调用 `np.linalg.qr`，它为列线性无关的矩阵构造列空间的一组标准正交基（下一小节我们将亲手构造）。

<!--en:9b7ccddf-->
两条路径均复现了手算结果：系数 $C = 5$ 与 $D = -3$、投影值 $(5, 2, -1)$ 以及残差 $(1, -2, 1)$。第二行的两个检验范数在浮点舍入误差内归零，证实了 $\mathbf{P}^2 = \mathbf{P}$ 与 $\mathbf{Q}^\top\mathbf{r} = \mathbf{0}$。

<!--en:f30c7218-->
在这样微小而良态的问题上，两种方法完全一致。然而当 $\mathbf{A}$ 的各列近乎线性相关时，构造 $\mathbf{A}^\top\mathbf{A}$ 会将问题的条件数——对舍入误差的敏感度——平方放大（如 :numref:`subsec_mdl-condition-number` 所示）。因此，生产级最小二乘求解器避开正规方程，转而借助列空间的标准正交基求解。

<!--en:1e921c1c-->
### Gram–Schmidt 与 QR 分解

<!--en:96f1ccae-->
究竟如何构造标准正交基？靠反复投影。给定两个线性无关向量，保留第一个的方向，从第二个中减去它在第一个上的影子。由投影命题，余下的部分必与第一个向量正交。

<!--en:792335e2-->
让我们在 $\mathbf{a}_1 = (3, 4)$ 与 $\mathbf{a}_2 = (1, 0)$ 上演练一遍。将 $\mathbf{a}_1$ 归一化得 $\mathbf{q}_1 = \mathbf{a}_1/5 = (0.6, 0.8)$。$\mathbf{a}_2$ 在 $\mathbf{q}_1$ 上的影子为 $(\mathbf{q}_1\cdot\mathbf{a}_2)\,\mathbf{q}_1 = 0.6\,(0.6, 0.8) = (0.36, 0.48)$。减去它剩下 $(1, 0) - (0.36, 0.48) = (0.64, -0.48)$，长度为 $0.8$ 且确实与 $\mathbf{q}_1$ 正交（$0.384 - 0.384 = 0$）。归一化余量得 $\mathbf{q}_2 = (0.8, -0.6)$。反向读出每一步，便将每个原向量用新的标准正交基表示出来：

<!--en:c1400eeb-->
写成矩阵形式即 $\mathbf{A} = \mathbf{Q}\mathbf{R}$，其中 $\mathbf{A} = [\mathbf{a}_1\ \mathbf{a}_2]$、$\mathbf{Q} = [\mathbf{q}_1\ \mathbf{q}_2]$，而 $\mathbf{R} = \left(\begin{smallmatrix}5&0.6\\0&0.8\end{smallmatrix}\right)$ 汇集了点积 $\mathbf{q}_i\cdot\mathbf{a}_j$。注意 $\mathbf{R}$ 为何是上三角矩阵：按构造，每个 $\mathbf{a}_j$ 仅依赖于 $\mathbf{q}_1, \ldots, \mathbf{q}_j$。

<!--en:bf691021-->
将此思想推广至任意线性无关列表 $\mathbf{a}_1, \ldots, \mathbf{a}_k$ 即得 *Gram–Schmidt 过程*。按顺序处理各向量：对每个 $\mathbf{a}_j$，减去它在已构造单位向量 $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ 上的投影 :eqref:`eq_mdl-projection`，再将余量归一化得到 $\mathbf{q}_j$。结果同时给出 $\operatorname{span}(\mathbf{a}_1, \ldots, \mathbf{a}_k)$ 的一组标准正交基以及 *QR 分解* $\mathbf{A} = \mathbf{Q}\mathbf{R}$，其中 $\mathbf{Q}$ 列标准正交、$\mathbf{R}$ 为对角元全正的上三角矩阵。线性无关对分解至关重要，因为若某向量已落在先前向量的张成中，余量为零，无法归一化。若只需张成的标准正交基，跳过余量为零的向量继续即可。因此任意有限张成列表都存在标准正交基，印证了前文的存在性论断。

<!--en:9979f561-->
数值库采用另一类基于反射的算法计算 QR 分解，在浮点算术中表现稳健得多。其输出与 Gram–Schmidt 仅相差符号：同时将 $\mathbf{Q}$ 的某一列与 $\mathbf{R}$ 的对应行取反，乘积 $\mathbf{Q}\mathbf{R}$ 保持不变。当 $\mathbf{A}$ 列线性无关时，这些符号翻转是唯一的非唯一性。下面将两步 Gram–Schmidt 计算与 `np.linalg.qr` 对比，验证所得各列相差至多一个符号。

<!--en:78f737a8-->
Gram–Schmidt 产出 $(0.6, 0.8)$ 与 $(0.8, -0.6)$，而 `np.linalg.qr` 返回两列的相反数及 $\mathbf{R}$ 的对角元 $-5$ 与 $-0.8$：同一组基，且相差符号与手算点积 $5$、$0.6$、$0.8$ 完全一致。在浮点计算中，执行减法的顺序同样重要。面对近乎线性相关的列，上述称为*经典* Gram–Schmidt 的写法会逐渐丧失正交性（练习 :exref:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`）。

<!--en:fb799edf-->
## 高维空间中的相似性

<!--en:3e11721f-->
至此每条结论都附有 $\mathbb{R}^2$ 或 $\mathbb{R}^3$ 中的图像。现在我们步入无法作画的高维空间，追问两张真实图像究竟有多相似，以及纯粹出于偶然，两个无关向量之间应有多高的相似度。我们通过 `d2l.FashionMNIST` 将 Fashion-MNIST 数据集（:numref:`sec_fashion_mnist`）加载为 NumPy 数组，把每张图像展平为缩放到 $[0, 1]$ 的 $784$ 像素行向量。

<!--en:9a18cdc3-->
这 $70{,}000$ 张图像如今各是 $\mathbb{R}^{784}$ 中的一个点。

<!--en:cdacda60-->
### 余弦相似度

<!--en:baaf30d4-->
:eqref:`eq_mdl-angle_formula` 内部的比值即*余弦相似度*（:numref:`sec_linear-algebra`）：

<!--en:dd159002-->
余弦相似度只比较方向而忽略长度：一张图像及其亮度调暗至 $10\%$ 的副本在欧氏距离上相距甚远，但它们的余弦相似度仍为 $1$。

<!--en:f92b2d05-->
这种尺度不变性使余弦相似度成为嵌入近邻检索与 SimCLR 等对比学习目标 :cite:`Chen.Kornblith.Norouzi.ea.2020` 的标准度量——后者对齐同一图像两个视角所生成嵌入的方向。原始 Transformer 的注意力层则做出了不同选择：它采用除以 $1/\sqrt{d}$ 的*未归一化*点积（原因片刻即推导），从而让向量长度依然携带信息。许多后续模型先对查询与键归一化（:numref:`subsec_qk-norm`），使打分再度化为缩放余弦。

<!--en:1aa17ceb-->
### 随机方向的近正交性

<!--en:301e8003-->
假设任取两张无关图像或两个无关嵌入。单凭随机巧合，它们之间的余弦相似度大致多大？没有基准线，就无法判断观测到的余弦是否真的算大。最干净的基准是在单位球面上均匀随机抽取的方向，不偏向空间的任何区域。

<!--en:3b1a9ff9-->
**命题（近正交性）**。*固定单位向量 $\mathbf{u} \in \mathbb{R}^d$，并令 $\mathbf{v}$ 从 $\mathbb{R}^d$ 的单位球面上均匀随机抽取。则 $\cos\theta = \mathbf{u}\cdot\mathbf{v}$ 满足*

<!--en:fe1ec783-->
**证明**。由于球面均匀分布具有旋转不变性，可旋转坐标系使 $\mathbf{u} = \mathbf{e}_1$，于是 $\cos\theta = v_1$。该分布同样在符号反转 $\mathbf{v} \mapsto -\mathbf{v}$ 下不变，因此 $\mathbb{E}[v_1] = 0$。由对称性，每个坐标具有相同的二阶矩 $\mathbb{E}[v_i^2]$。因为 $\sum_{i=1}^d v_i^2 = \|\mathbf{v}\|^2 = 1$，取期望得 $d\,\mathbb{E}[v_1^2] = \mathbb{E}\bigl[\sum_{i=1}^d v_i^2\bigr] = 1$，从而 $\textrm{Var}(\cos\theta) = \mathbb{E}[v_1^2] = 1/d$。尾部界直接由 Chebyshev 不等式 $\Pr(|X - \mathbb{E}[X]| \ge \varepsilon) \le \textrm{Var}(X)/\varepsilon^2$（:numref:`sec_prob`）给出。$\blacksquare$

<!--en:caf824ff-->
因此两个随机方向间的典型余弦量级为 $1/\sqrt{d}$。在 $d = 784$ 维下，标准差为 $1/28 \approx 0.036$，意味着图像空间中任意两个随机方向几乎总在正交附近几度以内。Chebyshev 不等式将看到 $|\cos\theta| \ge 0.1$ 的概率界定为不超过 $1/(784 \cdot 0.01) \approx 0.13$，而真实概率低于 $0.01$。Chebyshev 界偏松，因为它只用到了方差；更紧的指数界见 :numref:`sec_mdl-concentration-generalization`。

<!--en:9f0ccbbb-->
低维空间则截然不同（:numref:`fig_mdl-la-cosine-highd`）。在平面（$d = 2$）中，固定方向与随机方向的夹角在 $[0, \pi]$ 上均匀分布，因此落在正交 $0.1$ 弧度内与落在共线 $0.1$ 弧度内的概率一样大（各约 $6\%$）。然而*余弦*却堆积在 $\pm 1$ 附近，因为 $\cos\theta$ 在 $\theta = 0$ 与 $\theta = \pi$ 处趋于平缓：$|\cos\theta| > 0.9$ 的概率高达约 $0.29$，而 $|\cos\theta| < 0.1$ 的概率仅为 $0.06$。在 $d = 3$ 维中，余弦在 $[-1, 1]$ 上均匀分布——这是阿基米德早已熟知的经典结论。从 $d = 4$ 起密度在 $0$ 处出现峰值；到 $d = 10$ 形成宽度 $1/\sqrt{10} \approx 0.32$ 的钟形；到 $d = 1000$ 则收窄为宽度约 $0.03$ 的尖峰。

<!--en:bacff0e4-->
![维度 $d = 2$、$10$ 与 $1000$ 下独立随机单位向量间余弦的直方图。在 $d = 2$ 处，尽管夹角均匀分布，余弦仍堆积在 $\pm 1$ 附近；到 $d = 10$ 在 $0$ 附近形成钟形；到 $d = 1000$ 集中为宽度 $\approx 1/\sqrt{d}$ 的窄尖峰，与命题吻合。](../img/mdl-la-cosine-highd.svg)

<!--en:3d0eff3b-->
我们在 $d = 784$ 下通过模拟检验这一各向同性基准。由于标准高斯向量的分布具有旋转不变性，将其归一化即得均匀随机单位向量。在同一单元中，我们还估计片刻后注意力所需的方差：$64$ 维独立标准正态向量的点积 $\mathbf{q}\cdot\mathbf{k}$ 的方差。

<!--en:d5b6876d-->
经验标准差与 $1/\sqrt{784} \approx 0.036$ 吻合，而未归一化点积的方差接近维度 $64$。

<!--en:a55c9d3d-->
不过真实数据很少呈各向同性。两张无关的 Fashion-MNIST 图像表现得像近正交向量吗？我们随机抽取 $5{,}000$ 对测试图像并测量它们的余弦——先在原始像素上，再在减去训练平均图像之后。

<!--en:bdc7c618-->
相去甚远。原始图像的平均余弦约为 $0.6$、标准差约 $0.18$，远非 $0 \pm 0.036$。原因很简单：像素强度非负，因此每张图像都落在 $\mathbb{R}^{784}$ 的同一个正卦限中，不可能出现负点积。减去均值图像虽将余弦中心拉回 $0$，但其标准差约 $0.34$，仍是各向同性基准的近十倍。按前述命题，$0.34$ 的散布对应着仅八九维空间中的随机方向（$1/0.34^2$ 介于 $8$ 与 $9$ 之间）。单从余弦来看，中心化后的图像更像是栖身于不到十维（而非 $784$ 维）的点云——这正是 :numref:`sec_mdl-svd-low-rank` 将要研究的低秩结构的早期缩影。在实践中，这意味着一个余弦只有高出*同一*数据集无关样本对的散布范围才算大；训练嵌入模型的作用正是把相关样本对推升至该背景之上。

<!--en:c078f0e2-->
### 注意力分数的尺度

<!--en:aa1c0d22-->
点积注意力（:numref:`sec_attention-scoring-functions`）以 $\mathbf{q}\cdot\mathbf{k}_j/\sqrt{d}$ 为查询 $\mathbf{q} \in \mathbb{R}^d$ 与键 $\mathbf{k}_1, \mathbf{k}_2, \ldots$ 打分，再将分数送入 softmax :cite:`Vaswani.Shazeer.Parmar.ea.2017`。一段简短的方差计算即可说明 $\sqrt{d}$ 的由来。设 $\mathbf{q}$ 与 $\mathbf{k}$ 的全部 $2d$ 个分量相互独立，均值为 $0$、方差为 $1$。则每个乘积 $q_i k_i$ 均值为 $0$、方差为 $\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1$，且不同项互不相关，因为对 $i \neq j$ 有 $\mathbb{E}[(q_i k_i)(q_j k_j)] = \mathbb{E}[q_i]\,\mathbb{E}[k_i]\,\mathbb{E}[q_j]\,\mathbb{E}[k_j] = 0$。于是这 $d$ 项的方差直接相加：

<!--en:b15a3f27-->
因此原始点积的标准差为 $\sqrt{d}$，随注意力头维度增长；除以 $\sqrt{d}$ 便恢复单位方差。没有这一缩放，softmax 会饱和为近独热权重。当 $d = 64$ 时，原始分数标准差为 $8$，相差 $8$ 的两个分数得到的 softmax 权重高达 $0.9997$ 与 $0.0003$；除以 $\sqrt{d} = 8$ 后，权重回归健康的 $0.73$ 与 $0.27$。几何给出了完全相同的缩放：每个向量长度约 $\sqrt{d}$，而无关方向间余弦约 $1/\sqrt{d}$，因此点积的典型量级为 $\sqrt{d}\cdot\sqrt{d}\cdot (1/\sqrt{d}) = \sqrt{d}$。

<!--en:4e03ff86-->
不过，当无关键数量庞大时，近正交性并不意味着它们无害。尽管单个无关余弦的尺度是 $1/\sqrt{d}$，但 $n$ 个独立键中的*最大*余弦在一阶上按 $\sqrt{2\ln n / d}$ 增长。在大型检索索引中，这种最坏背景匹配比 $1/\sqrt{d}$ 大出数倍，因此相关键必须跨过更高的门槛——这正是训练所要达成的目标（练习 :exref:`ex_mdl-geometry-linear-algebraic-ops-random-cosines` 为这一效应给出了具体数字）。

<!--en:f9f996c7-->
## 超平面与决策边界

<!--en:09326fa0-->
线性分类器对输入 $\mathbf{x}$ 提出两个几何问题：它落在决策边界的哪一侧，以及它离该边界有多远？本节全程将边界写作 $\mathbf{w}\cdot\mathbf{x} + b = 0$。

<!--en:267a7007-->
### 超平面与有向距离

<!--en:ded15950-->
在平面中，该方程定义一条直线，一个小算例即可看清 $\mathbf{w}$ 与 $b$ 的作用。取 $\mathbf{w} = (2, 1)$、$b = -1$。满足 $2x + y - 1 = 0$ 的点构成直线 $y = 1 - 2x$。直线上的每个点 $\mathbf{x}$ 都满足 $\mathbf{w}\cdot\mathbf{x} = -b$，因此它在 $\mathbf{w}$ 上的影子具有相同的有向长度 :eqref:`eq_mdl-signed-length`：

<!--en:de579ee2-->
几何上，该直线与 $\mathbf{w}$ 垂直，并在有向位置 $-b/\|\mathbf{w}\|$ 处穿过它，距原点 $|b|/\|\mathbf{w}\| = 1/\sqrt{5} \approx 0.45$。

<!--en:5b710d5e-->
高维空间中一切照旧。$\mathbb{R}^d$ 中的*超平面*是集合 $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$（$\mathbf{w} \neq \mathbf{0}$）；我们称 $\mathbf{w}$ 为其*法向量*，$b$ 为其*偏置*。它只是维数为 $d - 1$ 的子空间 $\mathbf{w}\cdot\mathbf{x} = 0$（:numref:`subsec_mdl-rank`）平移后的副本：在 $\mathbb{R}^2$ 中是一条直线，在 $\mathbb{R}^3$ 中是一个平面，在图像空间中则是 $783$ 维的平坦薄片。超平面将 $\mathbb{R}^d$ 划分为两个*半空间*：$\mathbf{w}\cdot\mathbf{x} + b > 0$ 与 $\mathbf{w}\cdot\mathbf{x} + b < 0$。调整 $b$ 会让超平面沿 $\mathbf{w}$ 平行移动而不发生倾斜。

<!--en:b183d8d7-->
任意点 $\mathbf{x}$ 离该超平面有多远？任取超平面上一点 $\mathbf{x}_0$，满足 $\mathbf{w}\cdot\mathbf{x}_0 = -b$。$\mathbf{x}$ 到超平面的距离就是位移 $\mathbf{x} - \mathbf{x}_0$ 在法向量 $\mathbf{w}$ 上影子的有向长度，由此给出*有向距离*：

<!--en:6df46c96-->
注意 $\mathbf{x}_0$ 彻底消去：有向距离仅依赖 $\mathbf{x}$、$\mathbf{w}$ 与 $b$。它在 $\mathbf{w}$ 指向的一侧为正，在另一侧为负，在超平面本身上为零。在我们的平面算例中，原点位于有向距离 $-1/\sqrt{5}$ 处，而点 $(1, 1)$ 的得分为 $\mathbf{w}\cdot\mathbf{x} + b = 2$，位于正侧有向距离 $+2/\sqrt{5} \approx 0.89$ 处；直线上离它最近的点是 $(1, 1) - (2/5)(2, 1) = (0.2, 0.6)$。点 $(0, 1)$ 得分为 $0$，正好落在直线上（:numref:`fig_mdl-la-hyperplane`）。

<!--en:9318899b-->
![法向量为 $\mathbf{w}$ 的超平面 $\mathbf{w}\cdot\mathbf{x}+b=0$。左：当 $\mathbf{w}=(2, 1)$、$b=-1$ 时，超平面是距原点 $1/\sqrt{5}$ 的直线 $2x+y=1$；点 $(1, 1)$ 位于 $\mathbf{w}$ 所指一侧有向距离 $2/\sqrt{5}$ 处，阴影半平面为 $\mathbf{w}\cdot\mathbf{x}+b>0$。右：三维空间中同一方程定义一个平面。](../img/mdl-la-hyperplane.svg)

<!--en:07751cce-->
对于带标签样本 $(\mathbf{x}, y)$（$y \in \{-1, +1\}$），我们还关心它是否落在*正确*一侧。将有向距离乘以标签即得*间隔*（margin）$y\,(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$：分类正确时为正，且点越深入所属半空间，间隔越大。对任意 $c > 0$，将 $(\mathbf{w}, b) \to (c\mathbf{w}, cb)$ 重缩放既不改变超平面也不改变间隔，却会把原始得分 $\mathbf{w}\cdot\mathbf{x} + b$ 乘以 $c$。因此任何最大化原始得分的学习目标都必须约束 $\mathbf{w}$ 的尺度。

<!--en:18cd2177-->
### 最近均值分类器

<!--en:894b69eb-->
应该选哪一个超平面来分隔两类？最简单的规则根本无需迭代训练：将 $\mathbf{x}$ 归给均值更近的那一类。妙的是，这条规则本身就是一个超平面。记两类均值为 $\bar{\mathbf{x}}_0$ 与 $\bar{\mathbf{x}}_1$。展开两个平方距离，二次项 $\|\mathbf{x}\|^2$ 在两边抵消：

<!--en:9317fa38-->
利用恒等式 $\|\mathbf{a}\|^2 - \|\mathbf{c}\|^2 = (\mathbf{a} - \mathbf{c})\cdot(\mathbf{a} + \mathbf{c})$，最后一个不等式化为 $\mathbf{w}\cdot\mathbf{x} + b > 0$，其中

<!--en:3f565447-->
可见“最近均值”正是垂直平分超平面：法向量从一个均值指向另一个均值，且正好穿过两者的中点。无需手工调节阈值，且该规则对像素的统一缩放保持不变：将每个像素乘以 $c > 0$ 会把 $\mathbf{w} \to c\mathbf{w}$ 与 $b \to c^2 b$，将所有得分乘以 $c^2$ 而不改变任何预测（练习 :exref:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid` 将这一不变性推广到旋转与平移，并构造出*会*改变预测的逐像素缩放）。

<!--en:bed05b0b-->
在 T 恤与长裤上检验这一分类器之前，我们先查看两类均值图像并计算它们之间的夹角。

<!--en:caaa38a9-->
两幅均值图像虽模糊却一眼可辨。它们之间仅相隔约 $33^\circ$（余弦 $0.84$），远非正交，因为两种服饰都占据画框中央的明亮区域。看到两类均值夹角如此接近或许令人悲观，但最近均值分类器并不要求均值正交，它只依赖二者的*差*。下面我们在全部 $2{,}000$ 张 T 恤与长裤测试图像上评估它。

<!--en:25abcf77-->
该规则将约 $92\%$ 的测试图像分类正确，$2{,}000$ 张中仅有 $169$ 张落在了错误一侧。我们所做的全部工作不过是对每类求平均，再检查每张测试图像落在单个超平面的哪一侧。

<!--en:302a4735-->
为弄清剩余误差从何而来，我们将每张测试图像压缩为单个数字——它到边界的有向距离 :eqref:`eq_mdl-signed-distance`——并为两类分别绘制直方图。

<!--en:ede3ffaa-->
两类形成清晰分离的双峰，仅在尾部越过边界。T 恤在 $-4$ 附近形成宽峰，长裤在 $+4$ 附近形成更尖的峰并拖出一条伸向零的长尾。平均而言，每类都位于各自训练均值的有向距离 $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$ 附近。下面计算每类沿 $\mathbf{w}$ 的标准差，并统计落在错误一侧的样本数，以量化这幅图景。

<!--en:f7018da8-->
沿 $\mathbf{w}$ 方向，T 恤的标准差约 $2.4$、长裤约 $1.7$，误分类 $101$ 件 T 恤与 $68$ 条长裤。由于每类中心距边界不足两个标准差，百分之几的错误率完全在意料之中。注意中点规则的固有局限：它只看两个类均值，无从顾及两团点云的大小或形状。当把它用于外观相近得多的困难类别对（如 T 恤对衬衫，或套头衫对外套）时，会发生什么？

<!--en:12d45569-->
准确率骤降：T 恤对衬衫跌至约 $79\%$，套头衫对外套跌至约 $72\%$。其余各列解释了原因。每个训练均值距边界 $\|\mathbf{w}\|/2$，而真正决定重叠程度的是以每类沿 $\mathbf{w}$ 标准差为单位计量的这一距离。对 T 恤与长裤，该间距为 $1.4$ 至 $1.9$ 个标准差；对两个困难类别对，它收缩至区区 $0.6$ 至 $1.0$ 个标准差，因此置于中点的边界直接切穿了两类主体。解法是将 $\mathbf{w}$ 倾斜以避开类内方差极大的方向——这正是 Fisher 线性判别式的思想（练习 :exref:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`）。Softmax 回归更进一步，直接从数据中同时学习倾斜方向与偏置；而深度网络则变换输入本身，将其映入单超平面近乎可分的表示空间。

<!--en:9e773092-->
### 作为堆叠超平面的网络层

<!--en:dba2c88b-->
线性神经网络层并行执行许多超平面检验。矩阵–向量乘积 $\mathbf{A}\mathbf{x}$ 的第 $i$ 项是 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{x}$ 的点积，即相对法向量 $\mathbf{a}_i$ 的得分 $\mathbf{a}_i\cdot\mathbf{x}$，加上偏置向量后每一项都成为超平面得分。例如，:numref:`sec_softmax` 在 Fashion-MNIST 上的十分类 softmax 层存储了十个法向量 $\mathbf{w}_1, \ldots, \mathbf{w}_{10}$ 与十个偏置。由于它预测得分最高的类别，分隔类别 $i$ 与类别 $j$ 的决策边界正是两者得分打平的超平面 $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$。

<!--en:f52205a0-->
以本章贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 与输入 $\mathbf{x} = (2, -1)$ 为例。第一行给出 $1\cdot 2 + 2\cdot(-1) = 0$，说明 $\mathbf{x}$ 正好落在法向量为 $(1, 2)$ 的过原点超平面上；第二行给出 $-2 - 3 = -5$，将 $\mathbf{x}$ 置于法向量为 $(-1, 3)$ 的超平面负侧有向距离 $-5/\sqrt{10} \approx -1.58$ 处。把两个结果堆叠起来即得 $\mathbf{A}\mathbf{x} = (0, -5)$。

<!--en:18123cee-->
逐行解读 $\mathbf{A}\mathbf{x}$ 揭示出线性层是一叠超平面检验，却留下了两个核心问题尚未回答：变换将哪些输入折叠为零，以及它的作用何时可以逆转？在 :numref:`sec_mdl-linear-maps` 中，逐列解读同一个乘积将同时回答这两个问题。

<!--en:30ac03ff-->
## 小结

<!--en:95f216a3-->
点积用完全相同的公式将长度、夹角与投影从平面延拓至任意维度。向直线或子空间投影产生唯一的最近点，其特征是残差与目标空间正交；由这一条几何事实直接导出 Cauchy–Schwarz 不等式（使高维夹角有良好定义）以及最小二乘的正规方程。Gram–Schmidt 过程将任意张成列表转化为标准正交基，给出 QR 分解中的 $\mathbf{Q}$ 因子。尽管 $\mathbb{R}^d$ 中的随机方向近乎正交、典型余弦量级为 $1/\sqrt{d}$，真实图像数据集却远非各向同性，因此观测到的余弦只有对照同一分布中的无关样本对才有意义。最后，最近均值分类器定义了一个平分两类均值的超平面：它在 T 恤对长裤上达到约 $92\%$ 准确率，但在外观相近的类别对上跌至 $72\%$–$79\%$，因为在那些情形下类内沿边界法向的散布至关重要。

<!--en:2294243a-->
## 练习

<!--en:2f3f25a5-->
1. [code] **随机向量间的余弦**。
    1. 通过归一化标准高斯向量，在 $d = 10{,}000$ 维空间中抽取 $1{,}000$ 对独立随机单位向量并计算每对的余弦。将经验标准差与近正交命题预测的 $1/\sqrt{d} = 0.01$ 对比，并报告观测到的最大 $|\cos\theta|$。
    1. 某检索系统将一个查询与 $n$ 个键对比，返回余弦最大的键。将查询与键建模为 $d = 256$ 维中的独立随机单位向量。计算 $n = 10$、$10^3$ 与 $10^5$ 时这 $n$ 个余弦的最大值，并与 $n$ 个方差为 $1/d$ 的独立高斯抽样最大值的一阶估计 $\sqrt{2\ln n / d}$ 对比。在 $10^5$ 个键中，一个无关键作为最匹配项能达到多大的余弦？判定两个嵌入相关的阈值应如何随 $n$ 与 $d$ 缩放？
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-random-cosines`

<!--en:ea01aada-->
1. **最近均值与不变性**。最近均值规则在 $\mathbf{w}\cdot\mathbf{x} + b > 0$ 时将 $\mathbf{x}$ 归为类别 $1$，其中 $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ 且 $b = -\mathbf{w}\cdot\tfrac12(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$。
    1. 设每张训练与测试图像均经历同一变换 $\mathbf{x} \mapsto c\mathbf{Q}\mathbf{x} + \mathbf{z}$（其中 $c > 0$，$\mathbf{Q}$ 为满足 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ 的方阵，$\mathbf{z}$ 为固定向量），并重新计算类均值与 $b$。证明不会有任何预测改变，并将其与正文讨论的缩放 $\mathbf{w} \to c\mathbf{w}$、$b \to c^2 b$ 联系起来。
    1. 将每个像素标准化为单位方差相当于用正对角矩阵 $\mathbf{D}$ 将 $\mathbf{x}$ 替换为 $\mathbf{D}\mathbf{x}$。在 $\mathbb{R}^2$ 中构造两个类均值与一个测试点，使其预测类别在这样的 $\mathbf{D}$ 下发生翻转。
    1. 在 $q$ 类最近均值规则下，证明归入类别 $i$ 的区域是 $q - 1$ 个半空间 $(\bar{\mathbf{x}}_i - \bar{\mathbf{x}}_j)\cdot\mathbf{x} + b_{ij} > 0$（$j \neq i$）的交集，并求出 $b_{ij}$。将其与 softmax 层的两两边界 $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ 对比：选取怎样的权重与偏置可使 softmax 层复现最近均值分类器？
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid`

<!--en:21bae1e5-->
1. **正交投影算子与斜投影算子**。
    1. 设 $\mathbf{P}$ 满足 $\mathbf{P}^2 = \mathbf{P}$ 且 $\mathbf{P}^\top = \mathbf{P}$。证明对每个 $\mathbf{x}$，$\mathbf{P}\mathbf{x}$ 落在 $\mathbf{P}$ 的列空间中且 $\mathbf{x} - \mathbf{P}\mathbf{x}$ 与该列空间正交。不借助标准正交基，直接用勾股定理推出 $\mathbf{P}\mathbf{x}$ 是列空间中的最近点。
    1. 矩阵 $\mathbf{P}_{\mathrm{o}} = \left(\begin{smallmatrix}1&1\\0&0\end{smallmatrix}\right)$ 满足 $\mathbf{P}_{\mathrm{o}}^2 = \mathbf{P}_{\mathrm{o}}$ 但不对称。对 $\mathbf{x} = (1, 1)$，计算 $\mathbf{P}_{\mathrm{o}}\mathbf{x}$ 以及 $\mathbf{x}$ 在同一列空间（第一坐标轴）上的正交投影，并分别求它们到 $\mathbf{x}$ 的距离。$\mathbf{P}_{\mathrm{o}}$ 是沿着哪个方向投影点的？
    1. 证明任意满足 $\mathbf{P}^2 = \mathbf{P}$ 的矩阵 $\mathbf{P}$ 都将每个 $\mathbf{x}$ 分解为 $\mathbf{P}\mathbf{x} + (\mathbf{x} - \mathbf{P}\mathbf{x})$，其中第一项在 $\mathbf{P}$ 的列空间中，第二项在其零空间 $\{\mathbf{z} : \mathbf{P}\mathbf{z} = \mathbf{0}\}$ 中。证明这两个子空间正交当且仅当 $\mathbf{P}^\top = \mathbf{P}$。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-projectors`

<!--en:eef7d563-->
1. [code] **倾斜决策边界**。● 均值差法向量 $\boldsymbol{\Delta} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ 忽略了每类图像围绕自身均值的散布情况。令 $\mathbf{C}$ 为训练集上两个类内协方差矩阵的均值。Fisher 线性判别式 :cite:`Fisher.1936` 选择最大化

   $$
   J(\mathbf{w}) = \frac{(\mathbf{w}\cdot\boldsymbol{\Delta})^2}{\mathbf{w}^\top\mathbf{C}\mathbf{w}},
   $$

   的法向量 $\mathbf{w}$，即投影后类均值间距平方除以投影的类内方差。当 $\mathbf{C}$ 正定（对所有 $\mathbf{v} \neq \mathbf{0}$ 有 $\mathbf{v}^\top\mathbf{C}\mathbf{v} > 0$）时，逆矩阵 $\mathbf{C}^{-1}$ 存在且极大值点为 $\mathbf{w} \propto \mathbf{C}^{-1}\boldsymbol{\Delta}$。（本题用到 :numref:`subsec_mdl-inverses` 的矩阵逆、:numref:`subsec_mdl-psd` 的正定性以及 :numref:`subsec_mdl-condition-number` 的条件数。）
    1. 证明对任意 $c \neq 0$ 有 $J(c\mathbf{w}) = J(\mathbf{w})$。当 $\mathbf{C} = s^2\mathbf{I}$ 时，利用 Cauchy–Schwarz 不等式证明 $\boldsymbol{\Delta}$ 最大化 $J$。
    1. 使用正文中 T 恤与长裤的数组 `X0` 与 `X1`，计算 $\mathbf{C}$ 并记平均像素方差 $\bar s^2 = \operatorname{tr}(\mathbf{C})/784$。对这些图像，由于部分边界像素几乎恒定，$\mathbf{C}$ 的条件数高达约 $10^9$。对 $\gamma \in \{10^{-4}, 10^{-2}, 1, 10^{2}, 10^{4}\}$，构造正则化法向量 $\mathbf{w}_\gamma = (\mathbf{C} + \gamma\bar s^2\mathbf{I})^{-1}\boldsymbol{\Delta}$，将边界置于两均值中点，并评估训练与测试准确率。接着每类留出 $1{,}000$ 张训练图像，在剩余图像上重算 $\mathbf{C}$ 与类均值，按留出集验证准确率选定 $\gamma$，并用该 $\mathbf{w}_\gamma$ 重绘有向距离直方图。
    1. 为何当 $\gamma \to \infty$ 时 $\mathbf{w}_\gamma$ 与 $\boldsymbol{\Delta}$ 对齐？为何要以 $\bar s^2$ 缩放正则项，而不是加上 $\mathbf{I}$ 的固定倍数？
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`

<!--en:a770551a-->
1. [code] **浮点算术中的 Gram–Schmidt**。● Gram–Schmidt 过程可按两种代数等价的顺序执行。经典 Gram–Schmidt（CGS）如双向量算例那样归一化 $\mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\,\mathbf{q}_i$ 得到 $\mathbf{q}_j$。改进 Gram–Schmidt（MGS）初始化 $\mathbf{v} = \mathbf{a}_j$，对 $i = 1, \ldots, j-1$ 依次更新 $\mathbf{v} \leftarrow \mathbf{v} - (\mathbf{q}_i\cdot\mathbf{v})\,\mathbf{q}_i$，最后归一化 $\mathbf{v}$。
    1. 证明在精确算术下 CGS 与 MGS 产出完全相同的向量。
    1. 实现两种算法并在 $n = 4, 6, 8, 10, 12$ 的 Hilbert 矩阵 $\mathbf{H}_n$（元素为 $1/(i + j - 1)$，各列近乎线性相关）上运行。绘出 CGS、MGS 与 `np.linalg.qr` 的 Frobenius 范数 $\|\mathbf{Q}^\top\mathbf{Q} - \mathbf{I}\|_F$ 随 $n$ 变化的曲线。以 $\|\mathbf{P}^2 - \mathbf{P}\|_F$ 度量，每种方法在多大的 $n$ 处使 $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ 不再表现为投影算子？
    1. 对每一列连续执行两次 CGS 减法步骤，将第二次作用在第一次留下的向量上。所得各列与单次 CGS 以及 MGS 相比有多接近标准正交？比较进入第一次与进入第二次时沿 $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ 分量的大小，解释这一改进。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`

<!--en:582ab067-->
1. [extended] **装填近正交方向**。●● 尽管 $\mathbb{R}^d$ 至多容纳 $d$ 个两两正交的方向，它却能装下数量庞大得多、两两余弦保持很小的方向。:citet:`Elhage.Hume.Olsson.ea.2022` 借助这一几何现象解释宽度为 $d$ 的网络层如何以近正交方向在*叠加态*（superposition）中表示超过 $d$ 个特征。这些特征是*稀疏*的：每个特征仅在一小部分输入上激活，因此每次只需读出少数几个。设 $\mathbf{u}_1, \ldots, \mathbf{u}_n$ 为 $\mathbb{R}^d$ 中的单位向量，堆叠为 $\mathbf{U} \in \mathbb{R}^{n \times d}$ 的各行，并记 $\mu = \max_{i \neq j}|\mathbf{u}_i\cdot\mathbf{u}_j|$ 为最坏的两两干扰。
    1. 按坐标展开 $\sum_{i,j}(\mathbf{u}_i\cdot\mathbf{u}_j)^2$ 并证明它等于 $\sum_{k,l}\bigl(\sum_i u_{ik}u_{il}\bigr)^2$，即 $d \times d$ 矩阵 $\mathbf{U}^\top\mathbf{U}$ 各元素平方和。仅保留其 $d$ 个对角项，结合 $\sum_{k=1}^d a_k^2 \ge \bigl(\sum_k a_k\bigr)^2/d$ 形式的 Cauchy–Schwarz 不等式以及 $\sum_k (\mathbf{U}^\top\mathbf{U})_{kk} = n$ 给出下界；再将原和上界为 $n + n(n-1)\mu^2$，推导 *Welch 界* :cite:`Welch.1974`：

       $$
       \mu^2 \ge \frac{n - d}{d\,(n - 1)}.
       $$

       计算 $d = 32$ 且 $n = 64$ 与 $n = 512$ 时的该界。
    1. 对所有向量对使用联合界可知，独立随机方向在 $n$ 达 $e^{d\varepsilon^2/4}$ 量级时仍能保持 $\mu \le \varepsilon$（:numref:`sec_mdl-concentration-generalization`）。对 $d = 32$ 与 $n \in \{64, 128, 256, 512\}$，计算随机单位向量的 $\mu$ 并与 Welch 界对比。
    1. 直接通过优化压低 $\mu$：对偶次幂（如 $p = 10$）沿 $\mathbf{U}$ 执行梯度步最小化 $\sum_{i \neq j}(\mathbf{u}_i\cdot\mathbf{u}_j)^{p}$，每步后重新归一化每一行。对 $d \in \{16, 32, 48, 64\}$ 与 $n \in \{d, 2d, 4d, 8d, 16d\}$，绘制随机向量、优化向量与 Welch 界的 $\mu$ 随 $n$ 变化的曲线。
    1. 利用这些曲线估计每个 $d$ 下优化方向能维持 $\mu \le 0.2$ 的最大 $n$。该容量随 $d$ 的增长与随机方向速率 $e^{d\varepsilon^2/4}$ 相比如何？如果某些特征比其他特征更重要，或许多特征同时激活，你的结论会如何改变？
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-packing-directions`

<!--en:95b92a21-->
[讨论](https://d2l.discourse.group/t/410)

<!--en:c42dea04-->
[讨论](https://d2l.discourse.group/t/1084)

<!--en:b4721c01-->
[讨论](https://d2l.discourse.group/t/1085)

<!--en:b4721c01-2-->
[讨论](https://d2l.discourse.group/t/1085)

<!--en:15467fc6-->
向量、夹角与投影<br>**点积 · 正交影子 · Cauchy–Schwarz · 子空间与 QR · 高维余弦 · 超平面**

<!--en:a9c1ec6a-->
::: {.slide title="一次点积正确分类 92% 的测试图像"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:47056570-->
- **机器学习中的三种几何操作**：模型*比较*表示（相似度）、*拟合*目标（最小二乘投影）并*分离*类别（超平面边界）。

<!--en:fa0bc20e-->
- **$\mathbb{R}^{784}$ 中的具体检验**：每张 $28 \times 28$ Fashion-MNIST 图像都是无法画出的 $784$ 维空间中的一个点。

<!--en:415ac22a-->
- **最简分类器**：分别求全部训练 T 恤与训练长裤的均值，再把每张测试图像归给更近的均值——该规则化归为单次点积，即达 **$92\%$ 测试准确率**。

<!--en:cd796efe-->
::: {.slide title="作为点与作为位移的向量"}

<!--en:bbf06bea-->
[向量几何]{.kicker}

<!--en:4b544592-->
- **点视角**：向量 $\mathbf{v} = (3, 2)$ 标出相对原点 $\mathbf{0}$ 的固定坐标位置，将含 $n$ 个样本的数据集化作 $\mathbb{R}^d$ 中由 $n$ 个点组成的点云。

<!--en:c0b51f40-->
- **方向视角**：同一向量表示可从任意处出发的位移（右移 $3$ 步、上移 $2$ 步）；所有等长平行的箭头都表示同一个向量。

<!--en:ec195854-->
- **点积引擎**：$\mathbb{R}^d$ 中一切几何量皆衍生自这一对称运算（$|\mathbf{u}| = \sqrt{\mathbf{u}\cdot\mathbf{u}}$）：
  $$\mathbf{u}^\top\mathbf{v} = \mathbf{u}\cdot\mathbf{v} = \sum_{i=1}^d u_i v_i$$

<!--en:6a5e329f-->
::: {.slide title="首尾相接的加法与相对位移"}

<!--en:bbf06bea-2-->
[向量几何]{.kicker}

<!--en:721efa3d-->
- **向量加法（$\mathbf{u} + \mathbf{v}$）**：在位移视角下，两向量相加即先沿箭头 $\mathbf{u}$ 行进，再从其终点沿箭头 $\mathbf{v}$ 行进。

<!--en:8ee882f2-->
- **向量减法（$\mathbf{u} - \mathbf{v}$）**：由 $\mathbf{u} = \mathbf{v} + (\mathbf{u} - \mathbf{v})$，差 $\mathbf{u} - \mathbf{v}$ 正是将点 $\mathbf{v}$ 带往点 $\mathbf{u}$ 的位移箭头。

<!--en:be628cf2-->
- **欧氏距离**：两数据点 $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ 之间的距离即其差箭头的长度 $\|\mathbf{u} - \mathbf{v}\| = \sqrt{(\mathbf{u} - \mathbf{v})\cdot(\mathbf{u} - \mathbf{v})}$。

<!--en:99d89c25-->
::: {.slide title="向直线投影：最近的标量倍"}

<!--en:0b4c6a7e-->
[正交投影]{.kicker}

<!--en:51eb74eb-->
- **一维拟合问题**：给定 $\mathbf{v} = (1, 3)$ 与方向 $\mathbf{w} = (2, 1)$，哪个标量倍 $t\mathbf{w}$ 离 $\mathbf{v}$ 最近？

<!--en:7481d346-->
- **二次误差曲线**：展开误差平方得到关于 $t$ 的凸抛物线：
  $$q(t) = \|\mathbf{v} - t\mathbf{w}\|^2 = \|\mathbf{w}\|^2 t^2 - 2(\mathbf{v}\cdot\mathbf{w})t + \|\mathbf{v}\|^2$$

<!--en:eb149cb2-->
- **唯一极小值（$q'(t^\star) = 0$）**：令 $2\|\mathbf{w}\|^2 t - 2(\mathbf{v}\cdot\mathbf{w}) = 0$ 得 $t^\star = (\mathbf{v}\cdot\mathbf{w})/(\mathbf{w}\cdot\mathbf{w})$。对算例，$t^\star = 5/5 = 1$，影子为 $(2, 1)$，残差为 $\mathbf{r} = (-1, 2)$。

<!--en:aa1da602-->
::: {.slide title="任意维度下的正交性与勾股定理"}

<!--en:0b4c6a7e-2-->
[正交投影]{.kicker}

<!--en:32adf452-->
- **正交投影公式**：离 $\mathbf{v}$ 最近的 $\mathbf{w} \neq \mathbf{0}$ 的倍数为 $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$，留下残差 $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$。

<!--en:75c44c55-->
- **勾股定理（$\mathbf{a}\cdot\mathbf{b} = 0$）**：交叉项消去，因此 $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$（$10 = 5 + 5$）。

<!--en:dd179828-->
- **有向影子长度**：将 $t^\star$ 乘以 $\|\mathbf{w}\|$ 得 $(\mathbf{v}\cdot\mathbf{w})/\|\mathbf{w}\|$。

<!--en:e74383dd-->
::: {.slide title="由直角三角形推导 Cauchy–Schwarz 不等式"}

<!--en:3dda3eba-->
[高维夹角]{.kicker}

<!--en:735768a9-->
- **Cauchy–Schwarz 不等式**：对所有 $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$，有 $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\,\|\mathbf{w}\|$，等号成立当且仅当 $\mathbf{v}$ 与 $\mathbf{w}$ 共线。

<!--en:c9875454-->
- **一行证明**：在勾股定理中舍去 $\|\mathbf{r}\|^2 \ge 0$ 即得 $\|\mathbf{v}\|^2 \ge \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 = (\mathbf{v}\cdot\mathbf{w})^2/\|\mathbf{w}\|^2$。

<!--en:56b84b5e-->
- **三角不等式**：放缩 $2\mathbf{v}\cdot\mathbf{w} \le 2\|\mathbf{v}\|\|\mathbf{w}\|$ 即证 $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$。

<!--en:0ad26fec-->
::: {.slide title="定义夹角并防范浮点舍入"}

<!--en:3dda3eba-2-->
[高维夹角]{.kicker}

<!--en:b9cf4381-->
- **高维夹角**：Cauchy–Schwarz 保证余弦比值落在 $[-1, 1]$ 内，从而定义 $\theta = \arccos\!\left(\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}\right) \in [0, \pi]$。

<!--en:468639e4-->
- **浮点防线**：共线向量可能舍入到 $1 + 2.2\times 10^{-16}$；务必用 `np.clip(cos, -1, 1)` 截断比值。

<!--en:964e9d13-->
::: {.slide title="张成、线性无关、基与维数"}

<!--en:7ad73785-->
[子空间]{.kicker}

<!--en:9fdf5347-->
- **张成与子空间**：所有线性组合构成的集合 $\operatorname{span}(\mathbf{v}_1, \ldots, \mathbf{v}_k) = \{\sum_{i=1}^k a_i \mathbf{v}_i\}$ 对加法与数乘封闭，构成过原点 $\mathbf{0}$ 的*子空间*。

<!--en:0d82d0cf-->
- **线性无关**：当不存在冗余向量——即仅 $a_1 = \cdots = a_k = 0$ 使 $\sum_i a_i \mathbf{v}_i = \mathbf{0}$——时，称 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ 线性无关。

<!--en:72814f4c-->
- **基与唯一坐标**：子空间 $S$ 的基是线性无关的张成集；其向量个数为*维数* $\dim S$，且每个 $\mathbf{x} \in S$ 具有唯一坐标 $(a_1, \ldots, a_k)$。

<!--en:6a09de9d-->
::: {.slide title="拟合直线即向平面投影"}

<!--en:9d5ad7d6-->
[最小二乘]{.kicker}

<!--en:acc27e82-->
- **$\mathbb{R}^3$ 中的候选子空间**：在时刻 $\mathbf{t} = (0, 1, 2)$ 用 $C + Dt$ 拟合 $\mathbf{y} = (6, 0, 0)$，即在二维平面 $S = \operatorname{span}(\mathbf{1}, \mathbf{t})$ 中寻找离它最近的 $C\mathbf{1} + D\mathbf{t}$。

<!--en:a3266051-->
- **正交方程**：残差 $\mathbf{r} = \mathbf{y} - C\mathbf{1} - D\mathbf{t}$ 必垂直于整个平面 $S$，从而垂直于两个基向量（$\mathbf{1}\cdot\mathbf{r} = 6 - 3C - 3D = 0$ 与 $\mathbf{t}\cdot\mathbf{r} = -3C - 5D = 0$）：
  $$3C + 3D = 6 \implies C = 5, \; D = -3$$

<!--en:331334c2-->
- **解与误差拆分**：最佳直线 $5 - 3t$ 给出预测向量 $(5, 2, -1)$ 与残差 $\mathbf{r} = (1, -2, 1)$，满足 $\|\mathbf{y}\|^2 = 36 = 30 + 6$。

<!--en:a60abbaa-->
::: {.slide title="子空间投影矩阵 P = QQᵀ"}

<!--en:9d5ad7d6-2-->
[最小二乘]{.kicker}

<!--en:37ced6b3-->
- **标准正交基矩阵 $\mathbf{Q} \in \mathbb{R}^{n \times k}$**：各列 $\mathbf{q}_1, \ldots, \mathbf{q}_k$ 张成 $S$ 且满足 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$。

<!--en:642e838f-->
- **唯一最近点**：$\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ 向 $S$ 投影且 $\mathbf{x} - \mathbf{P}\mathbf{x} \perp S$，最小化 $\|\mathbf{x} - \mathbf{s}\|^2 = \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2 + \|\mathbf{P}\mathbf{x} - \mathbf{s}\|^2$。

<!--en:cac1d6b3-->
- **投影算子代数**：幂等（$\mathbf{P}^2 = \mathbf{P}$）且对称（$\mathbf{P}^\top = \mathbf{P}$）。

<!--en:e0ac8e4d-->
::: {.slide title="正规方程对比标准正交投影"}

<!--en:9d5ad7d6-3-->
[最小二乘]{.kicker}

<!--en:7568ce8f-->
- **正规方程**：$\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0} \implies \mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$。

<!--en:8bc4ca03-->
- **为何求解器偏好 QR**：构造 $\mathbf{A}^\top\mathbf{A}$ 会将 $\kappa(\mathbf{A})$ 平方，而 $\mathbf{A} = \mathbf{Q}\mathbf{R}$ 保持原有条件数。

<!--en:ff4ca9b1-->
::: {.slide title="Gram–Schmidt 与 QR 分解"}

<!--en:3c63ed48-->
[标准正交化]{.kicker}

<!--en:7a6282f0-->
- **顺序投影**：减去在 $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ 上的投影再归一化：$\mathbf{v}_j = \mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\mathbf{q}_i$，$\mathbf{q}_j = \mathbf{v}_j/\|\mathbf{v}_j\|$。

<!--en:daa4d4fb-->
- **$2 \times 2$ 算例**：$\mathbf{a}_1 = (3, 4) \implies \mathbf{q}_1 = (0.6, 0.8)$；$\mathbf{a}_2 = (1, 0) \implies \mathbf{v}_2 = (0.64, -0.48) \implies \mathbf{q}_2 = (0.8, -0.6)$。

<!--en:6da00f6f-->
- **上三角 $\mathbf{A} = \mathbf{Q}\mathbf{R}$**：反向读出各步即得 $r_{ij} = \mathbf{q}_i\cdot\mathbf{a}_j$（$i \le j$）。

<!--en:286e457d-->
::: {.slide title="手算 Gram–Schmidt 对比 Householder QR"}

<!--en:3c63ed48-2-->
[标准正交化]{.kicker}

<!--en:7b10f373-->
将两步 Gram–Schmidt 正交化与 `np.linalg.qr` 对比，证实两者相差至多列符号翻转构造出相同的标准正交基：

<!--en:b997392c-->
**浮点中的反射**：数值库采用 Householder 反射而非经典 Gram–Schmidt 减法计算 $\mathbf{A} = \mathbf{Q}\mathbf{R}$，即便各列近乎共线也能保持机器精度正交性。

<!--en:dad93edf-->
::: {.slide title="高维空间中的余弦相似度"}

<!--en:2c8c006e-->
[高维几何]{.kicker}

<!--en:fcad341a-->
- **尺度不变的方向度量**：余弦相似度 $\cos\theta = (\mathbf{v}\cdot\mathbf{w})/(\|\mathbf{v}\|\|\mathbf{w}\|) \in [-1, 1]$ 纯粹度量方向对齐度。

<!--en:58e0fc94-->
- **亮度不变性**：将图像调暗至 $10\%$ 会改变欧氏距离，却保持 $\cos\theta = 1$。

<!--en:bbc6f58c-->
- **检索对比注意力**：对比学习（SimCLR、CLIP）对向量归一化，而注意力采用 $\mathbf{q}\cdot\mathbf{k}/\sqrt{d}$。

<!--en:f448c7b3-->
::: {.slide title="ℝᵈ 中的随机方向近乎正交"}

<!--en:b61e1bca-->
[测度集中]{.kicker}

<!--en:4ad33aaa-->
- **各向同性基准**：固定单位向量 $\mathbf{u} \in \mathbb{R}^d$，在单位球面均匀抽取 $\mathbf{v}$。由旋转不变性可取 $\mathbf{u} = \mathbf{e}_1$，使 $\cos\theta = v_1$。

<!--en:6c0b2989-->
- **均值与方差**：符号对称性给出 $\mathbb{E}[\cos\theta] = \mathbb{E}[v_1] = 0$，坐标对称性结合 $\sum_{i=1}^d v_i^2 = 1$ 迫使 $d\,\mathbb{E}[v_1^2] = 1$：
  $$\operatorname{Var}(\cos\theta) = \mathbb{E}[v_1^2] = \frac{1}{d}$$

<!--en:f6f01709-->
- **集中尖峰**：典型随机余弦按 $1/\sqrt{d}$ 缩放（$\mathbb{R}^{784}$ 中 $\approx 0.036$），收窄为 $0$（$90^\circ$）附近的尖峰。

<!--en:da8845d5-->
::: {.slide title="模拟随机余弦对比真实图像余弦"}

<!--en:b61e1bca-2-->
[测度集中]{.kicker}

<!--en:9e0232b9-->
归一化标准高斯向量证实了 $1/\sqrt{784} \approx 0.036$ 的散布，而真实 Fashion-MNIST 测试图像的表现却大相径庭：

<!--en:0b9f0e27-->
::: {.slide title="模拟随机余弦对比真实图像余弦（续）"}

<!--en:b61e1bca-3-->
[测度集中]{.kicker}

<!--en:afc91a62-->
::: {.slide title="为何真实数据偏离各向同性基准"}

<!--en:dd90cc28-->
[数据几何]{.kicker}

<!--en:e90f7b36-->
- **正卦限偏移（$\approx 0.60 \pm 0.18$）**：$[0, 1]^{784}$ 中的原始像素全部落在非负卦限，点积永不为负。

<!--en:ec842e69-->
- **中心化后的低有效维度（$\approx 0.00 \pm 0.34$）**：减去均值图像将余弦拉回 $0$，但 $0.34$ 的散布对应 $d_{\text{eff}} = 1/0.34^2 \approx 8.6$ 维。

<!--en:d4d1d8aa-->
- **检索基准准则**：始终对照*同一*数据分布中的随机样本对来评判余弦大小。

<!--en:7afc305b-->
::: {.slide title="为何点积注意力要除以 √d"}

<!--en:ab6d2e14-->
[Transformer 几何]{.kicker}

<!--en:eab1533c-->
- **方差增长（$\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = d$）**：对独立单位方差分量，$d$ 个互不相关乘积 $q_i k_i$ 累加出标准差 $\sqrt{d}$。

<!--en:1120da0b-->
- **防止 Softmax 饱和**：在 $d = 64$ 处原始得分 $\sigma = 8$，使 $1\sigma$ 差距化为 $(0.9997, 0.0003)$；除以 $\sqrt{d} = 8$ 恢复为 $(0.73, 0.27)$。

<!--en:6e319573-->
- **跨 $n$ 个键的检索门槛**：$n$ 个随机键中的最大背景余弦按 $\sqrt{2\ln n / d}$ 增长。

<!--en:eb0e7757-->
::: {.slide title="超平面与到边界的有向距离"}

<!--en:a376ac07-->
[线性决策边界]{.kicker}

<!--en:2e7febb2-->
- **超平面方程**：$\mathbb{R}^d$ 中法向量 $\mathbf{w} \neq \mathbf{0}$、偏置 $b$ 的 $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$ 是将空间分为两个半空间（$\gtrless 0$）的 $(d-1)$ 维平坦薄片。

<!--en:c2267dda-->
- **有向距离公式**：任取超平面上一点 $\mathbf{x}_0$（$\mathbf{w}\cdot\mathbf{x}_0 = -b$），将 $\mathbf{x} - \mathbf{x}_0$ 投影到 $\mathbf{w}$ 上即得：
  $$\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}_0)}{\|\mathbf{w}\|} = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$$

<!--en:09a59ef3-->
- **几何间隔**：对标签 $y \in \{-1, +1\}$，间隔 $y(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$ 在分类正确时为正，且在 $(\mathbf{w}, b) \mapsto (c\mathbf{w}, cb)$ 下尺度不变。

<!--en:82739b85-->
::: {.slide title="最近均值分类就是一个超平面"}

<!--en:61e48d66-->
[线性分类器]{.kicker}

<!--en:8dbf045f-->
- **二次项抵消**：在 $\|\mathbf{x} - \bar{\mathbf{x}}_1\|^2 < \|\mathbf{x} - \bar{\mathbf{x}}_0\|^2$ 中，$\|\mathbf{x}\|^2$ 在两端抵消。

<!--en:5eb1a43a-->
- **垂直平分面**：法向量 $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ 与中点偏置 $b = -\mathbf{w}\cdot\tfrac{1}{2}(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$ 在 T 恤对长裤上即达 $92\%$ 准确率。

<!--en:5470f574-->
::: {.slide title="有向距离直方图与类别重叠"}

<!--en:445e312d-->
[误差分析]{.kicker}

<!--en:c26972f0-->
- **沿 $\mathbf{w}$ 的一维投影**：将全部 $2{,}000$ 张测试图像投影到法向量 $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ 上，把每张 $784$ 像素图像压缩为到边界的有向距离 $(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$。

<!--en:981006e8-->
- **类均值位于 $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$（峰值在 $\mp 4$ 附近）**：T 恤在负侧形成宽峰（$\sigma \approx 2.4$），长裤在正侧形成更尖的峰（$\sigma \approx 1.7$）。

<!--en:5ac9a725-->
- **尾部重叠（$169$ 处错误）**：由于边界距两类中心仅 $1.4\sigma$ 至 $1.9\sigma$，尾部越过零点（误分 $101$ 件 T 恤与 $68$ 条长裤）。

<!--en:2e2673f0-->
::: {.slide title="为何最近均值在高方差类别对上失效"}

<!--en:fecb6f23-->
[分类器局限]{.kicker}

<!--en:6621ae01-->
- **信噪散布比**：中点规则只看两类质心 $\bar{\mathbf{x}}_0, \bar{\mathbf{x}}_1$，忽略了每团点云沿 $\mathbf{w}$ 的散布宽度：

<!--en:36b1ca05-->
- **从 $92\%$ 跌至 $72\%$**：在视觉相近的服饰（T 恤对衬衫、套头衫对外套）上，半间距 $\|\mathbf{w}\|/2$ 缩至 $0.6\sigma$–$1.0\sigma$，直接切穿两团点云。

<!--en:f189fd46-->
- **作为堆叠超平面的网络层**：线性层 $\mathbf{A}\mathbf{x} + \mathbf{b}$ 并行计算 $m$ 个超平面得分（每行一个），而 Fisher 判别式、softmax 回归或深度表示通过学习将法向量偏离高方差方向。

<!--en:7ed1e7fb-->
::: {.slide title="概念检验：投影、余弦与超平面"}

<!--en:26a317d8-->
[检验理解]{.kicker}

<!--en:6bb59b70-->
1. **投影与勾股定理**：将 $\mathbf{v} = (3, 2)$ 投影到 $\mathbf{w} = (2, 1)$ 上，求残差 $\mathbf{r}$ 并验证 $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$。

<!--en:327acaa2-->
2. **注意力缩放**：在维度 $d = 100$、查询与键分量为单位方差的 Transformer 注意力头中，缩放前原始点积 $\mathbf{q}\cdot\mathbf{k}$ 的标准差是多少？

<!--en:fc0cdb87-->
3. **超平面行视角**：对 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 与 $\mathbf{x} = (2, -1)$，$\mathbf{x}$ 到 $\mathbf{A}$ 两行定义的过原点超平面的有向距离分别是多少？

<!--en:c334d885-->
**解答**：
**1.** $t^\star = \frac{8}{5} = 1.6$，因此 $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = (3.2, 1.6)$、$\mathbf{r} = (-0.2, 0.4)$，满足 $\mathbf{r}\cdot\mathbf{w} = 0$ 且 $13 = 12.8 + 0.2$。
**2.** $\operatorname{Std}(\mathbf{q}\cdot\mathbf{k}) = \sqrt{d} = 10$，这正是注意力将得分除以 $\sqrt{100} = 10$ 的原因。
**3.** 第 1 行给出 $\mathbf{a}_1\cdot\mathbf{x} = 0$（正好落在超平面 1 上）；第 2 行给出 $\mathbf{a}_2\cdot\mathbf{x} = -5$，因此有向距离为 $-5/\sqrt{10} \approx -1.58$。

<!--en:a1a0ae70-->
::: {.slide title="小结：向量、夹角与投影"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:f51ab8b6-->
| 概念 | 数学公式 | 关键性质 / 深度学习作用 |

<!--en:c3d67178-->
| **直线投影** | $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$ | 残差 $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$；勾股定理 $\|\mathbf{v}\|^2 = \|\operatorname{proj}\|^2 + \|\mathbf{r}\|^2$ |

<!--en:f162a735-->
| **Cauchy–Schwarz 与夹角** | $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\|\mathbf{w}\|$，$\cos\theta = \frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}$ | 保证任意维度下余弦在 $[-1, 1]$ 内；浮点算术中需截断至 $[-1, 1]$ |

<!--en:8937a78b-->
| **子空间投影算子** | $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$（$\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$） | $S$ 中唯一最近点；幂等（$\mathbf{P}^2 = \mathbf{P}$）且对称（$\mathbf{P}^\top = \mathbf{P}$） |

<!--en:e358e2c3-->
| **最小二乘与 QR** | $\mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$，$\mathbf{A} = \mathbf{Q}\mathbf{R}$ | Gram–Schmidt / Householder QR 避免正规方程平方 $\kappa(\mathbf{A})$ |

<!--en:70268dc5-->
| **$\mathbb{R}^d$ 中的随机余弦** | $\mathbb{E}[\cos\theta] = 0$，$\operatorname{Var}(\cos\theta) = 1/d$ | 随机方向距正交在 $\pm 1/\sqrt{d}$ 内；注意力按 $1/\sqrt{d}$ 缩放 |

<!--en:fc4fcee6-->
| **超平面与最近均值** | $\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$，$\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ | 垂直平分面在 T 恤对长裤上达 $92\%$；线性层堆叠 $m$ 个超平面 |
