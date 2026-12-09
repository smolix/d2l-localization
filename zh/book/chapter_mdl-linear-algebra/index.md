<!--en:5a7d784a-->
# 线性代数

<!--en:0c6eb0f1-->
本书中的每一个神经网络都是由矩阵乘积搭建起来的：线性层将输入乘以权重矩阵，注意力将查询乘以键，循环网络在每一步将隐藏状态乘以同一个矩阵。在 :numref:`sec_linear-algebra` 中，我们计算了这些乘积，却尚未追问矩阵究竟对它所作用的向量*做了什么*。这一选读章将直面这一几何问题，并附上完整证明；正文没有任何内容依赖于它，但看清矩阵乘积背后的几何意义，会彻底改变你阅读全书几乎所有模型的方式。

<!--en:11da4ad8-->
设想将一张 784 像素的 Fashion-MNIST 图像映射为 256 维特征。两张图像有多相似？这一层丢弃了多少信息？若将同一个线性映射连续作用五十次会发生什么？由于我们无法在 784 维空间里作画，答案只能来自将平面几何延拓至任意维度的代数工具。

<!--en:cde83739-->
一旦沿着恰当的方向审视，复杂的矩阵便会豁然通透。大约在 1810 年，Gauss 利用最小二乘法从多于未知数的观测中拟合了智神星的轨道——这正是本章第一节求解、最后一节重访的问题。在标准正交坐标轴下，长度与夹角归结为点积；沿着特征向量，方阵将每个方向仅作单标量缩放；而在一对奇异基下，*任意*矩阵都可分解为彼此独立的拉伸。这些思想解释了为何注意力要将分数除以 $\sqrt{d}$（:numref:`sec_attention-scoring-functions`）、循环梯度何时会爆炸（:numref:`sec_bptt`），以及低秩适配器能够表示什么。

<!--en:f7f9125b-->
本章分两个阶段展开。第一阶段考察矩阵的单次作用：:numref:`sec_mdl-geometry-linear-algebraic-ops` 将长度、夹角与正交投影（给出子空间中最近点）推广至高维，而 :numref:`sec_mdl-linear-maps` 追踪哪些方向会坍缩为零以及映射何时可逆。第二阶段则为矩阵量身挑选坐标系：特征向量与对称矩阵的谱定理（:numref:`sec_mdl-eigendecompositions`）、仅凭特征值会错过的非正规行为（:numref:`sec_mdl-spectra-in-practice`），以及适用于任意形状的奇异向量与最优低秩截断（:numref:`sec_mdl-svd-low-rank`）。两个小型矩阵将贯穿全章提醒我们保持严谨：具有复特征值的 $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$，以及特征向量无法张成整个平面的错切矩阵 $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$。

<!--en:3796f690-->
初读时，不妨略读 $n$ 维行列式以及 :numref:`sec_mdl-spectra-in-practice` 中关于 Gershgorin 圆盘、PageRank 与伪谱的讨论。数值特征值求解器与线性方程组求解器汇总于 :numref:`sec_mdl-linear-algebra-further-reading`。

<!--en:21595c10-->
线性代数：几何、谱与低秩结构<br>**投影 · 线性映射 · 特征分解 · 谱稳定性 · 奇异值分解**

<!--en:8e674e67-->
::: {.slide title="为何深度学习需要几何线性代数"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:499aa373-->
- **超越机械相乘**：从几何视角审视 $\mathbf{X}\mathbf{W}$，可看清网络层在 $\mathbb{R}^d$ 中保留、折叠或放大了哪些方向。

<!--en:fe24de8c-->
- **高维直觉**：点积将长度、夹角与正交影子延拓至 784 像素图像或 4096 维嵌入空间。

<!--en:b186d65d-->
- **选取自然坐标轴**：沿着标准正交子空间基、特征向量或奇异向量，矩阵的作用一目了然。

<!--en:e9eba208-->
::: {.slide title="两阶段路线图：从单次映射到自然坐标轴"}

<!--en:ddfd1d8f-->
[本章结构]{.kicker}

<!--en:a8f4aa03-->
- **第 1 阶段：标准坐标**（§§{sec_mdl-geometry-linear-algebraic-ops}–§{num:sec_mdl-linear-maps}）：度量相似性、向子空间投影（$\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$、$\mathbf{A} = \mathbf{Q}\mathbf{R}$），并追踪保留维度与坍缩维度（$\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$、$\det\mathbf{A}$）。

<!--en:39983e36-->
- **第 2 阶段：矩阵定制坐标**（§§{sec_mdl-eigendecompositions}–§{num:sec_mdl-svd-low-rank}）：对角化重复方阵映射（$\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$）、分析幂迭代与非正规增长，并借 SVD 分解任意 $m \times n$ 矩阵（$\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$）。

<!--en:632b51b4-->
::: {.slide title="第 §{num:chap_mdl-linear-algebra} 章的三大里程碑定理"}

<!--en:2c5478a1-->
[核心理论]{.kicker}

<!--en:af4f3570-->
- **1. 正交投影**（$\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$）：子空间 $S$ 中的最近点留下满足 $\mathbf{y} - \mathbf{P}\mathbf{y} \perp S$ 的残差，将最小二乘化作直角三角形。

<!--en:5fa31978-->
- **2. 谱定理**（$\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$）：任意实对称矩阵都拥有实特征值与一组标准正交特征基。

<!--en:824da38e-->
- **3. Eckart–Young–Mirsky 定理**（$\mathbf{A}_k$）：在秩 $k$ 处截断 SVD 给出谱范数与 Frobenius 范数下的最优秩 $k$ 近似。

<!--en:f71b0cda-->
::: {.slide title="贯穿矩阵与实证基准"}

<!--en:05adf916-->
[教学主线]{.kicker}

<!--en:3662cffc-->
- **具体 $2 \times 2$ 测试矩阵**：贯穿矩阵 $\mathbf{A}$（复特征值 $\lambda = 2 \pm i$，$\det = 5$）、亏损错切矩阵 $\mathbf{T}$（$g = 1 < a = 2$，线性漂移）以及秩 1 奇异矩阵 $\mathbf{B}$。

<!--en:14c9a2bf-->
- **真实高维数据**：$\mathbb{R}^{784}$ 中的 Fashion-MNIST（$92\%$ 最近均值超平面；非各向同性余弦）以及 $400 \times 500$ 猫咪照片（秩 20 SVD 仅占 $9\%$ 存储、误差 $8\%$）。

<!--en:15d021a2-->
::: {.slide title="本章阅读指南"}

<!--en:123f19cf-->
[学习指南]{.kicker}

<!--en:8bad973b-->
- **初读重点**：聚焦正交投影与 $1/\sqrt{d}$ 注意力缩放（§{sec_mdl-geometry-linear-algebraic-ops}）、列空间/零空间与秩–零度定理（§{sec_mdl-linear-maps}）、谱定理与正定性（§{sec_mdl-eigendecompositions}）、幂迭代与瞬态增长（§{sec_mdl-spectra-in-practice}），以及完整的 SVD / LoRA / 条件数流程（§{sec_mdl-svd-low-rank}）。

<!--en:17f74952-->
- **初读可略读内容**：公理化 $n$ 维置换行列式（§{sec_mdl-linear-maps}）、Gershgorin 圆盘、PageRank 与 $\varepsilon$-伪谱（§{sec_mdl-spectra-in-practice}）均可跳过而不失主线。

<!--en:fc711756-->
- **实空间对比复空间**：全章均在实向量空间 $\mathbb{R}^d$ 中工作，仅当旋转或 $\mathbf{A}$ 等实矩阵必然出现复特征值时才引入复数 $\mathbb{C}$。

<!--en:67b05a19-->
- **数值思维**：每节都将精确理论与浮点现实并置——为何将余弦截断到 $[-1, 1]$、为何用 QR/SVD 取代正规方程、为何调用 `solve` 而非 `inv`，以及如何对微小奇异值设阈值。

<!--en:43c83f81-->
**下一节**（§{sec_mdl-geometry-linear-algebraic-ops} 向量、夹角与投影）：点积如何将平面中的长度、夹角、正交影子与分离超平面延拓至 784 维空间。
