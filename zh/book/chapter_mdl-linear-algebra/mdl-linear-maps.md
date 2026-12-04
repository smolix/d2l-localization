<!--en:ec9b42f4-->
# 作为线性映射的矩阵

<!--en:8d05172a-->
在 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中，我们逐行解读矩阵–向量乘积 $\mathbf{A}\mathbf{x}$：第 $i$ 项是第 $i$ 行与 $\mathbf{x}$ 的点积，即一次超平面检验。行视角告诉我们矩阵为单个输入向量算出了什么，却掩盖了矩阵对整个输入空间的整体作用。特别是，它没有告诉我们该映射究竟保留了信息还是丢弃了信息，以及其效果能否被撤销。

<!--en:7ea5b28d-->
只要神经网络的某一层比输入更窄，这一问题便立刻浮现。将 Fashion-MNIST 图像的 784 个像素映射到 256 维隐藏特征的全连接层，本质上是一个 $256 \times 784$ 矩阵。由于输出包含的数值少于输入，它必然折叠空间：按片刻后将精确化的计数，至少有 $784 - 256 = 528$ 个独立的输入方向被送往零，因此不同的图像甚至在见到任何非线性之前就可能产出完全相同的特征。

<!--en:bc99ff47-->
即便是方阵也可能丢失信息。考察本章的贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$：它将 $(2, -1)$ 送往 $(0, -5)$，而存在另一个矩阵能把 $(0, -5)$ 原路送回 $(2, -1)$；事实上，第二个矩阵对每个输入都能撤销 $\mathbf{A}$，因此 $\mathbf{A}$ 毫无信息损失。对比之下，$\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$ 将 $(1, 1)$ 与 $(0, 3)$ 都送往 $(3, 6)$。仅凭输出 $(3, 6)$，我们无从分辨它来自哪个输入，因此没有任何矩阵能逆转 $\mathbf{B}$。

<!--en:bdcd5eb9-->
线性映射能否撤销，决定了网络层是否丢弃信息、线性方程组是否有唯一解，以及概率密度在变量替换下如何重缩放（:numref:`subsec_mdl-change-of-variables`）。为干净地回答这一问题，我们从行视角转向列视角。矩阵的第 $j$ 列正是它将第 $j$ 条坐标轴送往的位置，仅凭这些像就唯一确定了整个映射。清点线性无关列的数量告诉我们有多少输入维度得以幸存，而度量变换后单位超立方体的有向体积则给出一个检测是否损失维度的单数值。我们先在每条论断皆有图景的二维空间中展开这两种思想，再推广至 $n$ 维。

<!--en:7ed4149e-->
三条结论统领本节：幸存维度与坍缩维度之间的守恒关系、方阵可逆的充要条件，以及两个映射复合时体积缩放的法则。行列式的一般 $n$ 维构造（:numref:`subsec_mdl-determinant-general`）技术性最强，初读时可略读。

<!--en:0aa5f6f0-->
## 线性映射

<!--en:d7834f5d-->
### 作为坐标轴之像的各列

<!--en:2c4655a8-->
矩阵作用在无穷多个输入向量上，却只存为一张有限数表。区区四个数如何能固定平面上每个向量的输出？取元素为 $p, q, r, s$ 的 $2 \times 2$ 矩阵 $\mathbf{A}$ 并将其作用于 $\mathbf{x} = (x, y)$。归并乘以 $x$ 与乘以 $y$ 的项，得

<!--en:4c9c261d-->
于是 $\mathbf{A}\mathbf{x}$ 只是以 $\mathbf{x}$ 的坐标为权重对 $\mathbf{A}$ 两列的加权和。由于 $\mathbf{A}\mathbf{e}_1 = (p, r)$ 且 $\mathbf{A}\mathbf{e}_2 = (q, s)$，各列正是标准基向量 $\mathbf{e}_1 = (1, 0)$ 与 $\mathbf{e}_2 = (0, 1)$ 的像。一旦知道两条坐标轴落在何处，平面上其余每个向量的像便完全确定。

<!--en:9a5dd830-->
对贯穿矩阵（$p = 1$、$q = 2$、$r = -1$、$s = 3$），两条轴分别映为 $\mathbf{A}\mathbf{e}_1 = (1, -1)$ 与 $\mathbf{A}\mathbf{e}_2 = (2, 3)$。因输入 $\mathbf{v} = (2, -1)$ 即 $2\mathbf{e}_1 - \mathbf{e}_2$，其像正是两列的同一线性组合：

<!--en:de1ab8bb-->
逐行验算印证结果：$(1, 2)\cdot(2, -1) = 0$ 且 $(-1, 3)\cdot(2, -1) = -5$。两种视角算出同一乘积，但列视角让我们一眼看清 $\mathbf{A}$ 对整个平面的作用。:numref:`fig_mdl-la-linear-map` 展示了这一几何图景：由 $\mathbf{e}_1$ 与 $\mathbf{e}_2$ 张成的单位正方形被映为两列张成的平行四边形，网格点 $\mathbf{v}$ 落在变换后网格的对应点 $\mathbf{A}\mathbf{v}$ 上。

<!--en:b98fd90b-->
![贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$ 在平面上的作用。（a）输入网格、阴影单位正方形、基向量与输入 $\mathbf{v} = (2, -1)$。（b）它的像：$\mathbf{e}_1$ 映至 $(1, -1)$，$\mathbf{e}_2$ 映至 $(2, 3)$，$\mathbf{v}$ 映至 $(0, -5)$。直线仍为直线，原点保持不动，等距点依然等距。阴影正方形映为阴影平行四边形，其面积引出行列式。（b）图按（a）图的三分之一比例绘制。](../img/mdl-la-linear-map.svg)

<!--en:77bad75b-->
同样的列图景适用于任意维度。$m \times n$ 矩阵将 $\mathbb{R}^n$ 中的向量映入 $\mathbb{R}^m$，且具有*线性*性：

<!--en:9256b810-->
换言之，加权和的像等于像的同一加权和。将任意输入写作 $\mathbf{x} = \sum_j x_j \mathbf{e}_j$ 得 $\mathbf{A}\mathbf{x} = \sum_j x_j\,\mathbf{A}\mathbf{e}_j$，其中乘以 $\mathbf{e}_j$ 恰挑出第 $j$ 列。反之，任何满足此线性规则的映射 $f : \mathbb{R}^n \to \mathbb{R}^m$ 皆可写为第 $j$ 列是 $f(\mathbf{e}_j)$ 的矩阵，因为 $f(\mathbf{x}) = f(\sum_j x_j\mathbf{e}_j) = \sum_j x_j f(\mathbf{e}_j)$。因此，从 $\mathbb{R}^n$ 到 $\mathbb{R}^m$ 的线性映射与 $m \times n$ 矩阵是同一对象的两种表述。

<!--en:9027c71d-->
同样是线性性让 :numref:`fig_mdl-la-linear-map` 中的网格变换后仍是网格。每条直线 $\mathbf{p} + t\mathbf{u}$ 映为 $\mathbf{A}\mathbf{p} + t\,\mathbf{A}\mathbf{u}$，依然是直线（若 $\mathbf{A}\mathbf{u} = \mathbf{0}$ 则退化为单点），且原点永不移动：$\mathbf{A}\mathbf{0} = \mathbf{0}$。

<!--en:07b295aa-->
这一切并不要求矩阵为方阵。$2 \times 3$ 矩阵将 $\mathbb{R}^3$ 映入其三列在 $\mathbb{R}^2$ 中的张成，只要至少两列线性无关便填满整个输出平面。反过来，$3 \times 2$ 矩阵将平面映入 $\mathbb{R}^3$，其输出视两列关系构成过原点的平面、直线或仅原点。神经网络中的每个全连接层都是此类矩形线性映射，随后再接偏置平移与非线性函数。

<!--en:29ed95bc-->
为建立直观感受，:numref:`fig_mdl-la-map-gallery` 通过对单位正方形的作用展示了六个 $2 \times 2$ 矩阵。逆时针 $90^\circ$ 旋转将 $\mathbf{e}_1$ 映至 $\mathbf{e}_2$、$\mathbf{e}_2$ 映至 $-\mathbf{e}_1$，因此两列为 $(0, 1)$ 与 $(-1, 0)$。水平错切保持 $\mathbf{e}_1$ 不动、将 $\mathbf{e}_2$ 倾斜至 $(1, 1)$，把每条水平线按高度成比例地横向滑动。最后两幅图则有本质不同：它们损失了一个维度，将整个正方形乃至整个平面压扁到一条直线上。

<!--en:670bef09-->
![$2 \times 2$ 矩阵变换单位正方形（虚线）的六种方式。每幅图中，箭头示出两列，即 $\mathbf{e}_1$（蓝）与 $\mathbf{e}_2$（橙）的像，阴影区域为正方形的像。（e）与（f）两图将平面折叠到一条直线上；（f）中两列均为 $(1, 1)$。](../img/mdl-la-map-gallery.svg)

<!--en:66696db6-->
一种常见操作明显缺席了这组图集：$\mathbf{c} \neq \mathbf{0}$ 的平移 $\mathbf{x} \mapsto \mathbf{x} + \mathbf{c}$。由于它移动了原点，它不是线性的。神经网络中的仿射层 $\mathbf{W}\mathbf{x} + \mathbf{b}$ 因此是一个线性映射加一次平移。

<!--en:1ff253c3-->
### 复合

<!--en:e33bdbbe-->
若两个线性层首尾相连、中间不加非线性，它们会合并为单个线性映射。哪个矩阵代表这一组合映射？我们在 :numref:`fig_mdl-la-map-gallery` 的两个具体映射——$90^\circ$ 旋转 $\mathbf{R}_{90}$ 与错切 $\mathbf{T}$（因它倾斜纵轴而得名）——上检验：

<!--en:8c001347-->
这两个矩阵将在全章反复现身。我们追踪两种顺序下标准基向量的去向。若先错切，则 $\mathbf{e}_1$ 留在 $(1, 0)$，旋转再将其送往 $(0, 1)$；同时 $\mathbf{e}_2$ 错切至 $(1, 1)$ 再旋转至 $(-1, 1)$。因此“先错切、后旋转”的两列为 $(0, 1)$ 与 $(-1, 1)$。反过来，先旋转把 $\mathbf{e}_1$ 送往 $(0, 1)$，错切再将其移至 $(1, 1)$；把 $\mathbf{e}_2$ 送往 $(-1, 0)$，错切保持其不变。于是两种复合分别为

<!--en:f81e810c-->
两者并非同一个映射，:numref:`fig_mdl-la-composition` 一目了然。

<!--en:f255d43c-->
![复合顺序至关重要。（a）先施错切 $\mathbf{T}$（点线轮廓）再施旋转 $\mathbf{R}_{90}$ 得到 $\mathbf{R}_{90}\mathbf{T}$。（b）先施旋转（点线轮廓）再施错切得到 $\mathbf{T}\mathbf{R}_{90}$。标注示出 $\mathbf{e}_1$（蓝）与 $\mathbf{e}_2$（橙）的最终像。矩阵乘积始终从右向左读。](../img/mdl-la-composition.svg)

<!--en:55b4de63-->
矩阵乘法正是计算此类复合的代数规则。对任意维度匹配的两矩阵 $\mathbf{A}$ 与 $\mathbf{B}$，先将 $\mathbf{B}$ 作用于 $\mathbf{v}$，再将 $\mathbf{A}$ 作用于结果，查看第 $i$ 项：

<!--en:5d2f384c-->
依次施加两个映射等同于施加单个矩阵 $\mathbf{A}\mathbf{B}$，其 $(i, k)$ 项是 $\mathbf{A}$ 第 $i$ 行与 $\mathbf{B}$ 第 $k$ 列的点积。注意顺序：乘积 $\mathbf{A}\mathbf{B}$ 意为“先施 $\mathbf{B}$，再施 $\mathbf{A}$”，如同函数复合 $f(g(x))$ 从右向左读。在 :eqref:`eq_mdl-composition` 中取 $\mathbf{v} = \mathbf{e}_j$ 还给出一条实用的列规则：$\mathbf{A}\mathbf{B}$ 的第 $j$ 列即 $\mathbf{A}\mathbf{b}_j$，也就是 $\mathbf{B}$ 的第 $j$ 列在 $\mathbf{A}$ 下的像。研究行列式时我们将倚重这一事实。

<!--en:e63e4e3e-->
将乘法视作复合解释了它看似古怪的定义。行乘列公式绝非人为约定，它正是复合两个线性映射的自然结果。这也让其代数性质水到渠成。矩阵乘法满足结合律 $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$，因为函数复合满足结合律：两端都是先施 $\mathbf{C}$、再施 $\mathbf{B}$、最后施 $\mathbf{A}$。它一般不满足交换律，因为按相反顺序执行两个几何操作通常产生不同结果。在 NumPy 中，矩阵乘法用 `@` 运算符。下面验证它复现了旋转与错切的两种复合（下文存为 `R90` 与 `S`）。

<!--en:38117d12-->
当然，某些矩阵对确实可交换。平面上的两次旋转可交换，因为无论先后，旋转 $\phi$ 与旋转 $\psi$ 合成的都是旋转 $\phi + \psi$。两个对角矩阵也可交换，因为各自独立缩放坐标轴。练习 :exref:`ex_mdl-linear-maps-commute-rotation` 刻画了所有与 $\mathbf{R}_{90}$ 可交换的 $2 \times 2$ 矩阵。

<!--en:3972634c-->
### 正交矩阵

<!--en:de43d63c-->
有些线性映射刚性地移动空间，不改变任何长度与任何夹角。哪些矩阵具备此性质？考虑平面上逆时针旋转 $\phi$ 角。它将 $\mathbf{e}_1$ 映至 $(\cos\phi, \sin\phi)$、将 $\mathbf{e}_2$ 映至 $(-\sin\phi, \cos\phi)$，因此矩阵为

<!--en:298911c8-->
其各列具单位长度 $\sqrt{\cos^2\phi + \sin^2\phi} = 1$ 且点积为零 $-\cos\phi\sin\phi + \sin\phi\cos\phi = 0$。它们标准正交——在 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中写作 $\mathbf{R}_\phi^\top\mathbf{R}_\phi = \mathbf{I}$。取 $\phi = 90^\circ$ 恢复 $\mathbf{R}_{90}$，它将 $(3, 2)$ 送往 $(-2, 3)$，两者长度均为 $\sqrt{13}$。关于 $x$ 轴的反射 $\operatorname{diag}(1, -1)$ 同样具有标准正交列。

<!--en:9bea61dc-->
在任意维度下，若方阵 $\mathbf{Q}$ 的各列标准正交，即满足

<!--en:479c4f8d-->
则称其为*正交矩阵*。该定义有两处细节值得留意。第一，各列仅两两垂直还不够：$\operatorname{diag}(1, 10)$ 的两列垂直但长度分别为 $1$ 与 $10$，它会把 $(1, 1)$ 与 $(1, -1)$ 之间的 $90^\circ$ 弯折成 $\arccos(-99/101) \approx 169^\circ$（练习 :exref:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`）。第二，“正交矩阵”专指方阵。具 $k < n$ 个标准正交列的高瘦 $n \times k$ 矩阵虽保持长度，但它把 $\mathbb{R}^k$ 嵌入更大的空间 $\mathbb{R}^n$，因此不存在双侧逆（:numref:`subsec_mdl-inverses`）。

<!--en:9cf2615b-->
正交映射保持所有点积：

<!--en:cb5fdbe3-->
取 $\mathbf{y} = \mathbf{x}$ 得 $\|\mathbf{Q}\mathbf{x}\| = \|\mathbf{x}\|$，长度不变；又因夹角仅依赖点积与长度，夹角同样不变。若用同一正交矩阵旋转一整组嵌入向量，所有两两余弦相似度丝毫不变。

<!--en:b044b8c2-->
定义式 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ 表示在 $\mathbf{Q}$ *之后*施加 $\mathbf{Q}^\top$ 可撤销它。对方阵 $\mathbf{Q}$ 而言，在 $\mathbf{Q}$ *之前*施加 $\mathbf{Q}^\top$ 同样能撤销它，即 $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$，意味着 $\mathbf{Q}$ 的各行也标准正交且 $\mathbf{Q}^{-1} = \mathbf{Q}^\top$。这并非单凭定义便显而易见，而是源于 :numref:`subsec_mdl-inverses` 将证明的方阵一般定理。

<!--en:95304685-->
在二维空间中，旋转与反射是仅有的正交矩阵。第一列必为单位向量 $(\cos\phi, \sin\phi)$，与它垂直的单位向量仅剩两个可供第二列选取：$\pm(-\sin\phi, \cos\phi)$。取正号得旋转 $\mathbf{R}_\phi$；取负号得 $\mathbf{R}_\phi\operatorname{diag}(1, -1)$，即先关于 $x$ 轴反射再旋转，其本身也是关于某条过原点直线的反射。稍后，行列式的符号将一眼区分旋转与反射（:numref:`subsec_mdl-multiplicativity`）。

<!--en:41701e97-->
### 张量与爱因斯坦求和

<!--en:e42e6072-->
在 Transformer 中，自注意力跨批次中每条序列与每个注意力头，将每个查询与每个键两两比较。以 $b$ 标示批次、$h$ 标示头、$i$ 标示查询位置、$t$ 标示键位置、$j$ 标示头内特征维度，注意力得分为

<!--en:7728644c-->
其中 $q_{bhij}$ 与 $k_{bhtj}$ 是四轴查询与键张量的元素（:numref:`sec_ndarray`）。每个得分都是沿特征轴 $j$ 的点积，对另外四个索引的全部组合求值。标准矩阵记号难以简洁表达这种四索引缩并；称其为“对最后两轴转置后的批量矩阵乘法”掩盖了究竟在沿哪条轴求和。

<!--en:245002e0-->
退后一步会发现，迄今遇见的每一种乘积都遵循完全相同的模式。点积、矩阵–向量乘积、矩阵乘积以及方阵的*迹* $\operatorname{tr}(\mathbf{A})$（对角元素之和）均可写作

<!--en:6ab0e659-->
迹在此首次登场，并将在 :numref:`sec_mdl-eigendecompositions` 作为矩阵特征值之和再次出现。这四个公式都是将元素相乘并对出现两次的索引求和。*爱因斯坦记号*将此模式定为约定：省去求和号，自动对每个重复出现的索引求和。按此规则，$\mathbf{v}\cdot\mathbf{w} = v_i w_i$ 且 $(\mathbf{A}\mathbf{B})_{ik} = a_{ij}b_{jk}$。

<!--en:35c936fa-->
注意力得分暴露了经典约定的不足：批次与头索引 $b$ 与 $h$ 在两因子中均出现，我们却希望保留它们而非求和消去。数值库在 `einsum` 中通过显式列出保留索引解决此问题：传入列明输入索引、箭头 `->` 与输出索引的字符串，任何未出现在右端的索引都会被求和。下面我们用此法写出四种基本乘积，并在贯穿矩阵上核验。

<!--en:5dac6180-->
每个输出都与前文手算吻合，包括 $\operatorname{tr}\mathbf{A} = 1 + 3 = 4$。注意力得分用同一记号也只需一行。下方我们用 `einsum` 计算它们，验证它与转置键的批量矩阵乘法一致，并统计总乘加次数。

<!--en:7d187bba-->
输出形状为 $(2, 3, 4, 5)$，每条序列每个头一张 $4 \times 5$ 得分表。两种写法完全一致，整次缩并消耗 $2 \cdot 3 \cdot 4 \cdot 5 \cdot 8 = 960$ 次乘加，恰好是五个索引长度之积。

<!--en:1e54b0a7-->
除代码外，索引记号还能给出轻巧的一行证明。对任意 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 与 $\mathbf{B} \in \mathbb{R}^{n \times m}$，$\mathbf{A}\mathbf{B}$ 与 $\mathbf{B}\mathbf{A}$ 均为方阵，其迹满足

<!--en:bd2c4877-->
中间一步只是交换两个标量而索引原封不动。令人意外的是，乘积的迹不依赖两因子的顺序，即便 $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$ 乃至两乘积尺寸不同亦然。一条直接推论将在特征值一节派上大用场：若 $\mathbf{V}$ 存在逆 $\mathbf{V}^{-1}$（:numref:`subsec_mdl-inverses`），则 $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \operatorname{tr}(\mathbf{A}\mathbf{V}^{-1}\mathbf{V}) = \operatorname{tr}(\mathbf{A})$。由于 $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ 只是在不同坐标系下写出的同一线性映射 $\mathbf{A}$，迹是映射的内在性质而非所选坐标系的产物。行列式也将共享这一不变性（:numref:`subsec_mdl-multiplicativity`）。

<!--en:33c60a7f-->
附带一条实践提醒：当 `einsum` 表达式组合三个及以上张量时，字符串只规定了数学结果而未规定两两缩并的先后顺序，而该顺序可能极大影响速度。对 $n \times n$ 矩阵，计算 $(\mathbf{A}\mathbf{B})\mathbf{v}$ 约需 $n^3$ 次乘加，而计算 $\mathbf{A}(\mathbf{B}\mathbf{v})$ 仅需 $2n^2$ 次。

<!--en:b62cae67-->
## 秩与可逆性

<!--en:81442481-->
### 列空间与零空间

<!--en:6520a88f-->
矩阵究竟能产出哪些输出，又会抹去哪些输入？为同时看清这两点，考察我们的奇异算例

<!--en:8ddfbd47-->
它的两列是 $\mathbf{b}_1 = (2, 4)$ 与 $\mathbf{b}_2 = (1, 2)$，其中一列恰是另一列的两倍：$\mathbf{b}_1 = 2\mathbf{b}_2$。由于 $\mathbf{B}$ 的每个输出都是两列的加权和，所有输出全部坍缩为 $\mathbf{b}_2$ 的标量倍：

<!--en:dfd3a224-->
因此 $\mathbf{B}$ 把整个二维平面送到了过 $(1, 2)$ 的单条直线 $y = 2x$ 上。不同输入不可避免地在这条直线上发生碰撞：$(1, 1)$ 与 $(0, 3)$ 都落在了 $(3, 6)$。由线性性，它们的差 $(1, -2)$ 必映至输出之差，即 $\mathbf{B}(1, -2) = \mathbf{0}$。行视角提供了第二种理解方式：$\mathbf{B}$ 的两行 $(2, 1)$ 与 $(4, 2)$ 都与 $(1, -2)$ 垂直，因此两次超平面检验都返回零。:numref:`fig_mdl-la-null-collapse` 并排展示了这两条直线。

<!--en:cffb5146-->
![矩阵 $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$ 将平面折叠。（a）在输入平面中，过 $(1, -2)$ 的虚线零空间垂直于行方向 $(2, 1)$；图中标出三个输入：$\mathbf{x}_1 = (1, 1)$、$\mathbf{x}_2 = (0, 3)$ 以及落在零空间直线上的 $\mathbf{x}_3 = (1, -2)$。（b）在输出平面（同比例）中，每个输出都落在列空间——由 $\mathbf{b}_1$ 与 $\mathbf{b}_2$ 张成的直线 $y = 2x$ 上；$\mathbf{x}_1$ 与 $\mathbf{x}_2$ 均映至 $(3, 6)$，而 $\mathbf{x}_3$ 坍缩至原点。由于不同输入共享同一个像，不可能存在逆矩阵。](../img/mdl-la-null-collapse.svg)

<!--en:b18cd841-->
这个例子展示了伴随每个 $m \times n$ 矩阵 $\mathbf{A}$ 的两个基本子空间。*列空间*记作 $\operatorname{col}\mathbf{A}$，是 $\mathbf{A}$ 各列的张成。由于 $\mathbf{A}\mathbf{x}$ 是以 $x_1, \ldots, x_n$ 为权重的各列线性组合，列空间正是所有可达输出的集合。*零空间*（又称*核*，记作 $\ker\mathbf{A}$）是 $\mathbf{A}$ 送往零的所有输入组成的集合：

<!--en:8e1d0ad9-->
它是 $\mathbb{R}^n$ 的子空间：若 $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y} = \mathbf{0}$，则 $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} + \beta\mathbf{A}\mathbf{y} = \mathbf{0}$。对 $\mathbf{B}$ 而言，列空间是输出平面上的直线 $y = 2x$，零空间是输入平面上过 $(1, -2)$ 的直线。（两者恰巧都落在 $\mathbb{R}^2$ 中只是因为 $\mathbf{B}$ 是方阵；一般而言，$\ker\mathbf{A} \subseteq \mathbb{R}^n$ 而 $\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$。）

<!--en:b1f0e692-->
三条一般事实直接从该算例推广而出：

<!--en:66a70d10-->
1. *零空间由与每一行都垂直的所有输入组成*。在行视角下，$(\mathbf{A}\mathbf{x})_i$ 是第 $i$ 行与 $\mathbf{x}$ 的点积，因此 $\mathbf{A}\mathbf{x}$ 全部分量为零当且仅当 $\mathbf{x}$ 正交于每一行。

<!--en:1dd63d5f-->
2. *各列线性相关当且仅当零空间包含非零向量*。各列 $\mathbf{a}_j$ 之间的非平凡线性关系 $\sum_j x_j\mathbf{a}_j = \mathbf{0}$ 说的正是对某个非零向量 $\mathbf{x}$ 有 $\mathbf{A}\mathbf{x} = \mathbf{0}$，反向阅读即得逆命题。对 $\mathbf{B}$，关系 $\mathbf{b}_1 - 2\mathbf{b}_2 = \mathbf{0}$ 给出零向量 $(1, -2)$。

<!--en:26344982-->
3. *两个输入产出相同输出当且仅当它们相差一个零空间向量*。确实，$\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y}$ 等价于 $\mathbf{A}(\mathbf{x} - \mathbf{y}) = \mathbf{0}$。$\mathbf{B}$ 映至 $(3, 6)$ 的所有输入构成平移后的直线 $(1, 1) + t(1, -2)$，在 $t = -1$ 处经过 $(0, 3)$。只要 $\ker\mathbf{A}$ 包含非零向量，不同输入便会碰撞，不可能存在逆矩阵。

<!--en:95d5b50a-->
### 秩

<!--en:d2570392-->
有多少输入维度能在线性映射中幸存？矩阵的*秩*（rank）是其列空间的维数，等价地，即线性无关列的最大数目：

<!--en:af8230d1-->
矩阵 $\mathbf{B}$ 的秩为 $1$：它的两列线性相关且均非零。再看一个更丰富的 $4 \times 5$ 矩阵

<!--en:83f02ff8-->
其秩为 $2$：前两列线性无关，但全部 $\binom{5}{3} = 10$ 组三列子集无一例外都线性相关。

<!--en:6ba10b7a-->
妙的是，经映射幸存的维数与被压扁为零的维数之和，永远等于输入空间的维数。

<!--en:dba456de-->
**命题（秩–零度定理）**。*对 $m \times n$ 矩阵 $\mathbf{A}$，*

<!--en:8a3871ca-->
**证明**。取 $\ker\mathbf{A}$ 的一组基 $\mathbf{w}_1, \ldots, \mathbf{w}_k$，并将其扩充为 $\mathbb{R}^n$ 的一组基 $\mathbf{w}_1, \ldots, \mathbf{w}_k, \mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$。（任意线性无关组皆可扩充为基，且同一子空间所有基长度相等，此处直接引用这些标准事实。）像向量 $\mathbf{A}\mathbf{u}_1, \ldots, \mathbf{A}\mathbf{u}_{n-k}$ 张成 $\operatorname{col}\mathbf{A}$，因为任意输入 $\mathbf{x} \in \mathbb{R}^n$ 都是整组基的线性组合，而各 $\mathbf{w}_j$ 在 $\mathbf{A}$ 下归零。它们同样线性无关：若 $\sum_i c_i \mathbf{A}\mathbf{u}_i = \mathbf{0}$，则 $\sum_i c_i \mathbf{u}_i$ 落在 $\ker\mathbf{A}$ 中，因而可写成 $\mathbf{w}_1, \ldots, \mathbf{w}_k$ 的线性组合；在同一组基内部，这唯有当每个 $c_i = 0$ 时才可能发生。因此 $\operatorname{col}\mathbf{A}$ 的维数为 $n - k$。$\blacksquare$

<!--en:62aaeace-->
:numref:`fig_mdl-la-rank-nullity` 展示了证明中构造的这组基。其 $n$ 个向量中每一个要么在 $\mathbf{A}$ 下归零，要么为列空间贡献一个维度，绝无二者兼得者。

<!--en:b3dd1291-->
![秩–零度定理证明中所构造的基。$k$ 个向量 $\mathbf{w}_1, \ldots, \mathbf{w}_k$ 张成 $\ker\mathbf{A}$ 并被送往 $\mathbf{0}$；$n-k$ 个向量 $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ 将其补全为 $\mathbb{R}^n$ 的基，它们的像构成 $\operatorname{col}\mathbf{A}$ 的基。](../img/mdl-la-rank-nullity.svg)

<!--en:dbe21616-->
在我们的算例上检验这一维度守恒。对 $\mathbf{B}$ 有 $1 + 1 = 2$。对开篇的 $256 \times 784$ Fashion-MNIST 网络层，秩不可能超过 $256$ 个输出坐标，因此零空间维数至少为 $784 - 256 = 528$。对 $\mathbf{C}$，零空间维数必为 $5 - 2 = 3$，意味着任意三个线性无关的零向量即构成 $\ker\mathbf{C}$ 的基。下面我们验证 $(3, -1, 3, 0, 0)$、$(1, 0, 0, 1, 0)$ 与 $(0, 0, 1, 0, 1)$ 在 $\mathbf{C}$ 下均映至零，并检验以它们为列的矩阵 `Z` 的秩。

<!--en:fd672a89-->
$\mathbf{B}$ 与 $\mathbf{C}$ 的秩分别为 $1$ 与 $2$，$|\mathbf{C}\mathbf{Z}|$ 的最大元素为零，且 `Z` 的三列秩为 $3$，证实了 $2 + 3 = 5$。

<!--en:f24b82e8-->
若按行而非按列审视矩阵呢？*行秩*（线性无关行的最大数目）记录了矩阵执行多少次独立的超平面检验。在 $\mathbf{C}$ 中，第 3 行等于第 1 行加第 2 行，第 4 行等于第 1 行减第 2 行，因此行秩为 $2$，与列秩相等。这种一致放诸四海而皆准。

<!--en:4459dcaf-->
**命题（行秩等于列秩）**。*对任意矩阵 $\mathbf{A}$，线性无关行的最大数目等于线性无关列的最大数目。*

<!--en:bb6e9dc3-->
**证明**。令 $r = \operatorname{rank}\mathbf{A}$，将 $\operatorname{col}\mathbf{A}$ 的一组基排作 $m \times r$ 矩阵 $\mathbf{G}$ 的各列。由于 $\mathbf{A}$ 的每一列都是 $\mathbf{G}$ 各列的线性组合，将表示 $\mathbf{A}$ 第 $j$ 列的系数存入 $r \times n$ 矩阵 $\mathbf{H}$ 的第 $j$ 列，即得分解

<!--en:06c0e30f-->
现在按行阅读同一乘积。$\mathbf{A}$ 的第 $i$ 行是 $\sum_k g_{ik}\,(\textrm{row } k \textrm{ of } \mathbf{H})$，因此 $\mathbf{A}$ 的每一行都落在 $\mathbf{H}$ 这 $r$ 行的张成之中。于是 $\mathbf{A}$ 的行秩至多为 $r$。对列即 $\mathbf{A}$ 之行的 $\mathbf{A}^\top$ 重复该论证，得列秩至多为行秩，因此二者必相等。$\blacksquare$

<!--en:a38c1a44-->
分解 $\mathbf{A} = \mathbf{G}\mathbf{H}$ 不仅是证明技巧。它揭示出任意秩 $r$ 矩阵都让输入穿过宽度为 $r$ 的瓶颈：$\mathbf{H}$ 将 $\mathbf{x} \in \mathbb{R}^n$ 压缩为 $r$ 个数，$\mathbf{G}$ 再将这 $r$ 个数扩展回 $\mathbb{R}^m$。当 $r$ 远小于 $m$ 与 $n$ 时，存储 $\mathbf{G}$ 与 $\mathbf{H}$ 仅需 $r(m + n)$ 个参数而非 $mn$ 个——这正是 :numref:`subsec_mdl-low-rank-updates` 中低秩更新的核心思想。

<!--en:1e9b5d6d-->
实践中，逐一检验列子集来求秩会耗时指数级时间。手算常用高斯消元（本章不展开）；而 `np.linalg.matrix_rank` 等数值库改为统计超过某一小容差的*奇异值*（:numref:`sec_mdl-svd-low-rank`）个数。引入容差不可避免，因为秩不是矩阵元素的连续函数：微小扰动即可让矩阵从秩亏跳变为满秩（:numref:`subsec_mdl-det-limits`）。

<!--en:ac9be38f-->
### 逆矩阵

<!--en:4a94a451-->
给定输出 $\mathbf{A}\mathbf{x}$，何时能可靠地复原输入 $\mathbf{x}$？方阵 $\mathbf{A}$ 的*逆矩阵*是能从两侧撤销 $\mathbf{A}$ 的矩阵 $\mathbf{A}^{-1}$：

<!--en:15deea9f-->
从而对每个输入 $\mathbf{x}$ 均有 $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$。对满足 $ps - qr \neq 0$、元素为 $p, q, r, s$ 的 $2 \times 2$ 矩阵，有显式公式：

<!--en:cd540cf2-->
随手一乘即可验证：将 $\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right)$ 从任一侧乘以 $\mathbf{A}$ 均得 $(ps - qr)\,\mathbf{I}$，除以 $ps - qr$ 即剩 $\mathbf{I}$。条件 $ps - qr \neq 0$ 不可省略：若 $ps - qr = 0$，该乘积为零矩阵；两边同乘假设存在的逆 $\mathbf{A}^{-1}$ 将迫使 $\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right) = \mathbf{0}$，从而 $\mathbf{A} = \mathbf{0}$，显然无逆。我们将在 :numref:`subsec_mdl-parallelogram-area` 以有向面积的身份重逢 $ps - qr$。对贯穿矩阵，$ps - qr = 3 + 2 = 5$，因此

<!--en:dae5ae27-->
果然，$\mathbf{A}^{-1}$ 原路逆转了 :numref:`subsec_mdl-column-view` 的算例。

<!--en:6affe084-->
只要逆矩阵存在，它就唯一。不仅如此，同一矩阵的任意左逆与任意右逆必重合：若 $\mathbf{L}\mathbf{A} = \mathbf{I}$ 且 $\mathbf{A}\mathbf{X} = \mathbf{I}$，则由结合律，

<!--en:5f4903b1-->
一般而言逆矩阵何时存在？对方阵，答案只需零空间与秩–零度定理，而本章其余部分对它的倚重超过本节其他任何结论。

<!--en:4dbfadfc-->
**命题（可逆矩阵）**。*对 $n \times n$ 矩阵 $\mathbf{A}$，以下各条等价：*
（i）*$\mathbf{A}$ 可逆；*
（ii）*$\mathbf{A}$ 的各列线性无关；*
（iii）*$\ker\mathbf{A} = \{\mathbf{0}\}$；*
（iv）*$\operatorname{rank}\mathbf{A} = n$。*

<!--en:080621ee-->
**证明**。（ii）与（iii）由 :numref:`subsec_mdl-column-null-space` 的事实 2 等价，（iii）与（iv）由秩–零度定理等价。若 $\mathbf{A}$ 可逆且 $\mathbf{A}\mathbf{x} = \mathbf{0}$，左乘 $\mathbf{A}^{-1}$ 得 $\mathbf{x} = \mathbf{A}^{-1}\mathbf{A}\mathbf{x} = \mathbf{0}$，因此（i）推出（iii）。

<!--en:57fd92da-->
反之需要更多工作，因为我们必须真正构造出逆矩阵。由（iv），列空间是 $\mathbb{R}^n$ 的 $n$ 维子空间，必等于整个 $\mathbb{R}^n$：否则把其外任一向量加入 $\operatorname{col}\mathbf{A}$ 的基就会在 $\mathbb{R}^n$ 中产生 $n + 1$ 个线性无关向量，这不可能。于是 $\mathbb{R}^n$ 中每个目标向量都可达。由（iii）与事实 3，不存在两个输入映至同一输出。因此我们可以将矩阵 $\mathbf{X}$ 的第 $j$ 列定义为 $\mathbf{A}\mathbf{x} = \mathbf{e}_j$ 的唯一解。按构造有 $\mathbf{A}\mathbf{X} = \mathbf{I}$。为证 $\mathbf{X}$ 在左侧也成立，任取 $\mathbf{x} \in \mathbb{R}^n$：由于 $\mathbf{A}(\mathbf{X}\mathbf{A}\mathbf{x}) = (\mathbf{A}\mathbf{X})\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x}$ 且不同输入不碰撞，必有 $\mathbf{X}\mathbf{A}\mathbf{x} = \mathbf{x}$。因此 $\mathbf{X}\mathbf{A} = \mathbf{I}$ 同样成立，即 $\mathbf{X} = \mathbf{A}^{-1}$。$\blacksquare$

<!--en:1a3131cd-->
这立刻解决了 :numref:`subsec_mdl-orthogonal-matrices` 留下的悬念。对满足 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ 的正交方阵 $\mathbf{Q}$，若 $\mathbf{Q}\mathbf{c} = \mathbf{0}$，则 $\mathbf{c} = \mathbf{Q}^\top\mathbf{Q}\mathbf{c} = \mathbf{0}$，即 $\ker\mathbf{Q} = \{\mathbf{0}\}$。由上述命题，$\mathbf{Q}$ 可逆，其左逆 $\mathbf{Q}^\top$ 必等于 $\mathbf{Q}^{-1}$，从而 $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$。

<!--en:80f54214-->
没有逆矩阵的方阵称为*奇异*（singular）矩阵；$\mathbf{B}$ 是我们的标准反例。矩形矩阵根本不存在双侧逆。$m \times n$ 矩阵的秩至多为 $\min(m, n)$：当 $m > n$ 时，列空间维数至多为 $n < m$，映射不是*满射*（onto），$\mathbb{R}^m$ 中某些目标永不可达；当 $n > m$ 时，秩–零度定理迫使零空间维数至少为 $n - m > 0$，映射不是*单射*（one-to-one），不同输入必然碰撞。反向运行映射需要同时具备这两个性质，而上述命题的美妙之处在于：对方阵而言，具备其一即自动保证另一条。

<!--en:80ba2e75-->
### 实践中的线性方程组求解

<!--en:93ac79a0-->
矩阵逆在代数与证明中不可或缺，但在数值计算中我们几乎从不显式构造它。需要求解 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 时，应调用 `np.linalg.solve(A, b)` 而非 `np.linalg.inv(A) @ b`。

<!--en:afc834f5-->
主要原因有二：速度与精度。第一，`solve` 将 $\mathbf{A}$ 一次分解为三角矩阵（*LU 分解*，约需 $n^3/3$ 次乘加）再解两个快速的三角方程组；而显式求 $\mathbf{A}^{-1}$ 在尚未乘以 $\mathbf{b}$ 之前便已耗费约 $n^3$ 次乘加，计算量是前三倍。第二，`solve` 具有*后向稳定性*：它算出的解是某个微小扰动方程组的精确解，该扰动方程组的元素与 $\mathbf{A}$、$\mathbf{b}$ 仅差浮点舍入量级。因此，其残差 $\|\mathbf{A}\mathbf{x} - \mathbf{b}\|$ 保持在机器精度乘以 $\|\mathbf{A}\|\,\|\mathbf{x}\|$ 的量级（采用 :numref:`subsec_lin-algebra-norms` 的谱范数）。而计算 `inv(A) @ b` 并无此类保证，其残差可能被放大至多*条件数* $\kappa(\mathbf{A})$ 倍——条件数衡量 $\mathbf{A}$ 距奇异有多近（:numref:`subsec_mdl-condition-number`）。

<!--en:e22b1ab1-->
矩阵距奇异有多近是问题自身的属性，与算法无关。在双精度（约十六位十进制有效数字）下，两种方法在解 $\mathbf{x}$ 中都可能损失至多约 $\log_{10}\kappa(\mathbf{A})$ 位精度。这是最坏情况上界而非针对任意单个右端项的精确预测，下面看一个臭名昭著的例子离该上界有多近。元素为 $h_{ij} = 1/(i + j - 1)$ 的 *Hilbert 矩阵*是经典的近奇异测试矩阵。我们对 $10 \times 10$ Hilbert 矩阵 $\mathbf{H}$ 取 $\mathbf{x}_{\textrm{true}} = \mathbf{1}$、构造 $\mathbf{b} = \mathbf{H}\mathbf{1}$，再分别用两种方式尝试复原 $\mathbf{x}$。

<!--en:38fe2c05-->
条件数高达 $\kappa(\mathbf{H}) \approx 1.6 \cdot 10^{13}$，警示我们可能损失多达十三位精度。如期所示，`solve` 将残差维持在机器精度附近，而 `inv` 的残差大了约十一个数量级，与因子 $\kappa$ 一致。不过请注意，微小残差并不保证解本身精确：两条路径都在十六位中损失了十二位以上，逼近最坏情况上界，且 `inv` 依然差出一个多数量级。

<!--en:54f467c6-->
稀疏矩阵提供了永不求逆的第三条决定性理由。一个百万乘百万、仅含五百万个非零元的矩阵可以轻松放进内存，而它的逆矩阵通常是完全稠密的，需要约 $10^{12}$ 个元素。

<!--en:9bb07281-->
## 行列式

<!--en:5ebbc395-->
### 平行四边形的面积

<!--en:f15aecbb-->
矩阵将面积缩放了多少倍？回看 :numref:`fig_mdl-la-linear-map`：贯穿矩阵 $\mathbf{A}$ 将单位正方形（边为 $\mathbf{e}_1$ 与 $\mathbf{e}_2$，面积 $1$）送往边为 $\mathbf{a}_1 = (1, -1)$ 与 $\mathbf{a}_2 = (2, 3)$、顶点为 $(0, 0)$、$(1, -1)$、$(3, 2)$ 与 $(2, 3)$ 的平行四边形。该平行四边形严丝合缝地嵌在面积为 $12$ 的包围盒 $[0, 3] \times [-1, 3]$ 内。盒内空余部分由四个直角三角形组成，直角边分别为 $1$ 与 $1$、$2$ 与 $3$、$1$ 与 $1$、$2$ 与 $3$，面积之和为 $\tfrac12 + 3 + \tfrac12 + 3 = 7$。相减余下面积 $12 - 7 = 5$（:numref:`fig_mdl-la-parallelogram-area`（a）图）。矩阵 $\mathbf{A}$ 将单位正方形的面积放大了 $5$ 倍。

<!--en:129271ae-->
![单位正方形在 $\mathbf{A}$ 下的像面积为 $5$。（a）包围盒法：面积为 $12$ 的矩形 $[0, 3] \times [-1, 3]$ 减去总面积为 $7$ 的四个直角三角形。（b）底乘高法：底边 $\mathbf{a}_1 = (1, -1)$ 长 $\sqrt{2}$，与之垂直的单位法向量为 $\mathbf{n} = (1, 1)/\sqrt{2}$，$\mathbf{a}_2 = (2, 3)$ 相对底边的高度为 $\mathbf{a}_2\cdot\mathbf{n} = 5/\sqrt{2}$。](../img/mdl-la-parallelogram-area.svg)

<!--en:c6b28fb4-->
裁剪三角形只适用于这一张图，换一种顶点排布就得重画新图；底乘高则一举涵盖所有情形。设平行四边形的两条边为 $\mathbf{u} = (p, r)$ 与 $\mathbf{w} = (q, s)$，即一般 $2 \times 2$ 矩阵的两列。底边长度为 $\|\mathbf{u}\|$。将 $\mathbf{u}$ 逆时针旋转 $90^\circ$ 得 $\mathbf{R}_{90}\mathbf{u} = (-r, p)$，于是

<!--en:a641a54d-->
是垂直于底边的单位向量。由 :numref:`sec_mdl-geometry-linear-algebraic-ops`，$\mathbf{w}$ 沿单位向量 $\mathbf{n}$ 的有向分量正是点积 $\mathbf{w}\cdot\mathbf{n}$。几何上，这就是平行四边形相对底边的有向高：当 $\mathbf{w}$ 位于 $\mathbf{u}$ 逆时针一侧时为正，位于顺时针一侧时为负。底乘有向高得

<!--en:1922899e-->
巧的是，长度 $\|\mathbf{u}\|$ 恰好抵消，留下关于四个矩阵元素的简洁多项式，无需分符号讨论。对贯穿矩阵，$\|\mathbf{u}\| = \sqrt{2}$、$\mathbf{n} = (1, 1)/\sqrt{2}$ 且 $\mathbf{w}\cdot\mathbf{n} = 5/\sqrt{2}$，给出有向面积 $5$（（b）图），符号为正因为 $\mathbf{a}_2$ 位于 $\mathbf{a}_1$ 的逆时针方向。

<!--en:de3a2cca-->
我们将 $2 \times 2$ 矩阵的*行列式*（determinant）定义为单位正方形之像的这一有向面积：

<!--en:0d456609-->
其绝对值 $|\det\mathbf{A}|$ 是映射缩放面积的倍数，其符号记录 $\mathbf{e}_1$ 与 $\mathbf{e}_2$ 的像是否保持了逆时针定向。对 $\mathbf{A}$ 有 $1 \cdot 3 - 2 \cdot (-1) = 5$。交换 $\mathbf{A}$ 的两列得到 $\left(\begin{smallmatrix}2 & 1\\ 3 & -1\end{smallmatrix}\right)$，它张成完全相同的平行四边形但两条边顺序相反，行列式随之变号为 $-2 - 3 = -5$。对奇异矩阵 $\mathbf{B}$ 有 $2 \cdot 2 - 1 \cdot 4 = 0$：单位正方形被压扁到从 $\mathbf{0}$ 到 $(3, 6)$ 的线段上，面积为零。

<!--en:848ef966-->
:numref:`fig_mdl-la-determinant` 对比了全部三种情形：正行列式保持定向，负行列式反转定向，零行列式压扁正方形。

<!--en:4a9f4d35-->
![三个 $2 \times 2$ 算例下作为有向面积的行列式。单位正方形（虚线）映为两列张成的区域。（a）$\mathbf{A}$，行列式为 $5$：两列保持逆时针顺序（弧形箭头）。（b）交换两列后的 $\mathbf{A}$，行列式为 $-5$：同一平行四边形但定向反转。（c）$\mathbf{B}$，行列式为 $0$：正方形坍缩到直线 $y = 2x$ 上的一条线段。（c）图按（a）与（b）图的一半比例绘制。](../img/mdl-la-determinant.svg)

<!--en:17e36f2d-->
底乘高解决了平面情形。迈向 $n$ 维，我们需要 $n$ 维平行多面体的有向体积。

<!--en:19deaac8-->
### 一般行列式

<!--en:50bf9252-->
如何定义 $\mathbb{R}^n$ 中由 $n$ 列张成的盒子的有向体积？与其靠切分高维几何体来算体积，我们走一条更干净的路：写下任何有向体积必满足的三条几何公理，让它们唯一决定公式。视作 $n \times n$ 矩阵各列 $\mathbf{a}_1, \ldots, \mathbf{a}_n$ 的函数，行列式满足：

<!--en:01dbaee4-->
1. **多重线性**：固定其余各列时，关于每一列分别线性。（将盒子一条边拉长某倍数，体积同倍放大；将一条边拆作两向量之和，体积随之拆分。）

<!--en:e03a4d28-->
2. **交替性**：只要有两列相同即等于零。（两条边重合时，盒子坍缩为低维薄片，体积为零。）

<!--en:956b805b-->
3. **归一化**：$\det \mathbf{I} = 1$。（单位立方体体积为 $1$。）

<!--en:b6e0b864-->
不妨检验 $2 \times 2$ 公式 $ps - qr$ 是否满足全部三条：它关于 $(p, r)$ 与 $(q, s)$ 分别线性，在 $(p, r) = (q, s)$ 时归零，且在 $\mathbf{I}$ 上取 $1$。仅凭这三条公理立刻推出两条强有力的推论：列交换法则，以及证明至多存在一个函数满足全部三条的显式公式。

<!--en:e81896dc-->
第一，**交换任意两列反转行列式的符号**。把 $\mathbf{u} + \mathbf{w}$ 放进两列的位置并按多重线性展开：

<!--en:fb1d0fad-->
左端、第一项与最后一项都含有两列相同，由交替性全部归零，剩下的正是

<!--en:1985a9c6-->
交换盒子的两条边会反转其定向，正如 :numref:`fig_mdl-la-determinant` 的（b）图所示。

<!--en:d0745cfc-->
第二，这三条性质完全唯一地确定了公式。将每列在标准基下展开为 $\mathbf{a}_j = \sum_i a_{ij}\,\mathbf{e}_i$ 并逐列应用多重线性，就把 $\det\mathbf{A}$ 化为大量形如 $a_{i_1 1} a_{i_2 2} \cdots a_{i_n n}\, \det(\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n})$ 的项之和，每列 $j$ 任选一个行号 $i_j$。只要有两个所选行号相等，该项即由交替性归零。当全部 $n$ 个行号两两不同时，列表 $\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n}$ 只是 $\mathbf{I}$ 各列的一个重排，经反复交换列即可将 $\det(\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n})$ 归约为 $\pm 1$。

<!--en:5410d3d0-->
在 $2 \times 2$ 情形下，两列为 $\mathbf{a}_1 = p\,\mathbf{e}_1 + r\,\mathbf{e}_2$ 与 $\mathbf{a}_2 = q\,\mathbf{e}_1 + s\,\mathbf{e}_2$，展开共四项，其中两项含重复基向量而消去，余下

<!--en:6c7fa41c-->
正好复现了手推的有向面积。一般地，$\det\mathbf{A}$ 是对“每行每列恰取一个元素”的所有选法的带符号求和。记 $\sigma(j)$ 为第 $j$ 列所选的行号，即得*置换公式*：

<!--en:b9681263-->
其中 $\sigma$ 遍取 $\{1, \ldots, n\}$ 的全部 $n!$ 个置换，而 $\operatorname{sgn}(\sigma) = \det(\mathbf{e}_{\sigma(1)}, \ldots, \mathbf{e}_{\sigma(n)})$ 在 $\sigma$ 需偶数次交换时取 $+1$、需奇数次交换时取 $-1$。既然满足三条公理的任意函数都必等于该式，行列式至多存在一个。

<!--en:51ea03c0-->
此处不完整证明存在性。其中的微妙之处在于 $\operatorname{sgn}(\sigma)$ 良定义（没有任何置换能同时由偶数次与奇数次交换构造），我们直接引用 :cite:`Horn.Johnson.2012` 中的这一标准事实。有了奇偶性之后，该公式满足全部三条公理：每项含每列恰一个元素（多重线性），对 $\mathbf{I}$ 仅有恒等置换存活（归一化），而交替性同样由奇偶性论证推出（此处从略）。

<!--en:2a8a6a19-->
注意归一化仅在推导最末尾才派上用场。这一观察给我们一件下一小节将用到的利器：若 $f$ 是各列的*任意*多重线性交替函数，同样的交换法则与展开完全适用，使每个因子 $f(\mathbf{e}_{\sigma(1)}, \ldots, \mathbf{e}_{\sigma(n)})$ 化为 $\operatorname{sgn}(\sigma)\,f(\mathbf{I})$。由此可得

<!--en:4377af8b-->
简言之，各列的任意多重线性交替函数都只是行列式的标量倍。

<!--en:17f8019e-->
小规模手算时，将 :eqref:`eq_mdl-det-permutation` 各项按第 $1$ 列所选行号分组，即得*代数余子式展开*：每个元素 $a_{i1}$ 乘以删去第 $i$ 行与第 $1$ 列所得 $(n-1) \times (n-1)$ 子矩阵的行列式，再乘以交替符号 $(-1)^{i+1}$。对 $3 \times 3$ 矩阵

<!--en:651fa5cf-->
沿第一列展开给出

<!--en:4d867e72-->
于是 $\mathbf{M}$ 将 $\mathbb{R}^3$ 中的单位立方体映为体积为 $8$ 的平行六面体。

<!--en:438e7575-->
对三角矩阵，行列式急剧化简：它就是对角元素之积。在所有行列式计算法则中，这是最值得牢记的一条。设 $\mathbf{U}$ 为上三角矩阵，即只要 $i > j$ 便有 $u_{ij} = 0$。在置换公式中，非零项必须在每列各选一个元素且所在行号互异。第 $1$ 列唯一的非零元在第 $1$ 行；第 $2$ 列中第 $1$ 行已被占而第 $3, \ldots, n$ 行全为零，迫使选取第 $2$ 行。依此沿各列推进，唯有对角置换存活且需零次交换，于是

<!--en:bffb2d81-->
从第 $n$ 列倒推同样涵盖下三角矩阵。更妙的是，它可推广至分块矩阵。考虑*分块上三角*矩阵 $\left(\begin{smallmatrix}\mathbf{D}_1 & *\\ \mathbf{0} & \mathbf{D}_2\end{smallmatrix}\right)$，其中两个方阵对角块 $\mathbf{D}_1$ 与 $\mathbf{D}_2$ 本身无需为三角矩阵。任何非零置换项在 $\mathbf{D}_1$ 的各列中都只能从 $\mathbf{D}_1$ 的各行选元素，因为其下方全为零；这用尽了 $\mathbf{D}_1$ 的全部行，迫使剩余各列只能从 $\mathbf{D}_2$ 的各行选取，非对角块 $*$ 根本不参与。每个存活置换都拆成两个块上的独立置换，符号相乘，求和干净分解为：

<!--en:3f8d92cb-->
:numref:`fig_mdl-la-triangular-det` 标出了两种情形下真正参与计算的元素。

<!--en:b0f5f31c-->
![进入行列式计算的元素。（a）在上三角矩阵中，对角线以下的零元素排除了除对角置换外的所有置换，因此行列式是对角元之积。（b）在分块上三角矩阵中，零块将每个存活置换限制在对角块 $\mathbf{D}_1$ 与 $\mathbf{D}_2$ 内，标为 $*$ 的元素永不进入。](../img/mdl-la-triangular-det.svg)

<!--en:fb686b2e-->
这两条规则在现代机器学习中举足轻重，绝不止于手算。归一化流通过可逆神经网络变换简单随机变量，每步都必须计算网络雅可比矩阵的对数行列式，因为变量替换需要将概率密度除以局部体积缩放因子（:numref:`subsec_mdl-change-of-variables`）。因此归一化流刻意将每层设计为具有三角或分块三角雅可比矩阵：对数行列式于是化为 $n$ 个标量对数之和，避开了一般矩阵约 $n^3/3$ 次乘加的开销。

<!--en:35df33fe-->
另一条实用对称性是转置不改变行列式：$\det\mathbf{A}^\top = \det\mathbf{A}$。在 $\mathbf{A}^\top$ 的置换公式中，各项为 $\operatorname{sgn}(\sigma)\prod_j a_{j\sigma(j)}$。令 $j = \sigma^{-1}(i)$ 将连乘改写为 $\prod_i a_{\sigma^{-1}(i)\, i}$，正是 $\mathbf{A}$ 对应于逆置换 $\sigma^{-1}$ 的项。由于撤销一串交换所需的交换次数与原交换次数完全相同，有 $\operatorname{sgn}(\sigma^{-1}) = \operatorname{sgn}(\sigma)$。两处求和包含完全相同的项，这意味着关于行列式各列的每一条性质对各行同样成立。

<!--en:d9c2034b-->
由于包含 $n!$ 项，置换公式纯粹是理论工具，除极小矩阵外绝不用于数值计算。数值库通过将矩阵分解为三角因子（如 `solve` 那样）并累乘其对角元（同时依行交换次数调整符号）来计算行列式，开销约 $n^3/3$ 次乘加。

<!--en:7bcbc3b1-->
### 可乘性

<!--en:baa6705a-->
若 $\mathbf{B}$ 将面积缩放 $\det\mathbf{B}$ 倍、$\mathbf{A}$ 再缩放 $\det\mathbf{A}$ 倍，那么先施 $\mathbf{B}$ 再施 $\mathbf{A}$ 理应将面积缩放二者之积。先核验两个算例。对贯穿矩阵，$\mathbf{A}^2 = \left(\begin{smallmatrix}-1 & 8\\ -4 & 7\end{smallmatrix}\right)$，有 $\det\mathbf{A}^2 = -7 + 32 = 25 = 5^2$。对 :numref:`subsec_mdl-composition` 的复合，$\det(\mathbf{R}_{90}\mathbf{T}) = 0 \cdot 1 - (-1) \cdot 1 = 1$，与 $\det\mathbf{R}_{90} \cdot \det\mathbf{T} = 1 \cdot 1$ 吻合。

<!--en:b1af69b0-->
一幅简单的铺砖图景解释了为何该性质普遍成立。用细密的小正方形网格铺满平面上任意区域。由于线性映射在全空间均匀作用，它把每个小正方形都映为面积是原正方形 $|\det\mathbf{A}|$ 倍的平行四边形，因此线性映射将*任意*形状的面积缩放 $|\det\mathbf{A}|$ 倍。将 $\mathbf{B}$ 作用于面积为 $V$ 的区域得面积 $|\det\mathbf{B}|\,V$，再施 $\mathbf{A}$ 缩放为 $|\det\mathbf{A}|\,|\det\mathbf{B}|\,V$。既然复合 $\mathbf{A}\mathbf{B}$ 本身是单个线性映射，其缩放因子必等于此乘积。借助 :numref:`subsec_mdl-determinant-general` 的刻画，我们可将这一直觉化作连符号一并处理的三行证明。

<!--en:d7840a6a-->
**命题（行列式的可乘性）**。*对同尺寸方阵 $\mathbf{A}$ 与 $\mathbf{B}$，*

<!--en:4f47ae0f-->
**证明**。固定 $\mathbf{A}$，将 $D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ 视作 $\mathbf{B}$ 各列的函数。由 :numref:`subsec_mdl-composition`，$\mathbf{A}\mathbf{B}$ 的第 $j$ 列为 $\mathbf{A}\mathbf{b}_j$。因 $\mathbf{A}$ 线性且 $\det$ 多重线性，$D$ 关于 $\mathbf{B}$ 的各列多重线性。若 $\mathbf{B}$ 有两列重合，则 $\mathbf{A}\mathbf{B}$ 的对应两列亦重合，于是 $D(\mathbf{B}) = 0$，$D$ 具交替性。各列的任意多重线性交替函数都是行列式的标量倍（:numref:`subsec_mdl-determinant-general`），因此

<!--en:1260df23-->
:eqref:`eq_mdl-det-multiplicative` 的四条推论将在本章其余部分反复出现：

<!--en:7f4c4709-->
1. *即便矩阵不可交换，行列式仍可交换*。因行列式是普通标量，$\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\,\det\mathbf{B} = \det\mathbf{B}\,\det\mathbf{A} = \det(\mathbf{B}\mathbf{A})$。对旋转与错切，$\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$，但两个乘积的行列式均为 $1$。

<!--en:9a085680-->
2. *相似不变性*。对任意可逆矩阵 $\mathbf{V}$，对因子 $\mathbf{V}\mathbf{A}$ 与 $\mathbf{V}^{-1}$ 应用推论 1 得 $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \det(\mathbf{V}^{-1}\mathbf{V}\mathbf{A}) = \det\mathbf{A}$。矩阵 $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ 只是把映射 $\mathbf{A}$ 写在以 $\mathbf{V}^{-1}$ 各列为坐标轴的坐标系中，更换坐标系不能改变体积缩放因子。

<!--en:b785ed27-->
3. *逆矩阵*。若 $\mathbf{A}$ 可逆，取 $\mathbf{B} = \mathbf{A}^{-1}$ 得 $\det\mathbf{A}\,\det\mathbf{A}^{-1} = \det\mathbf{I} = 1$。因此每个可逆矩阵必满足 $\det\mathbf{A} \neq 0$ 且 $\det\mathbf{A}^{-1} = 1/\det\mathbf{A}$（对贯穿矩阵为 $1/5 = 0.2$）。

<!--en:e90cc334-->
4. *正交矩阵*。将可乘性与 $\det\mathbf{Q}^\top = \det\mathbf{Q}$ 结合应用于 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$，得

   $$
   \det(\mathbf{Q})^2 = \det(\mathbf{Q}^\top)\det(\mathbf{Q})
    = \det(\mathbf{Q}^\top\mathbf{Q}) = \det(\mathbf{I}) = 1,
   $$

   于是 $\det\mathbf{Q} = \pm 1$。刚体运动绝不改变体积，而符号区分平面上保持定向的旋转（$\det = +1$）与反转定向的反射（$\det = -1$）（:numref:`subsec_mdl-orthogonal-matrices`）。

<!--en:12aa97d1-->
### 可逆性与行列式

<!--en:d5dc1dea-->
行列式为 :numref:`subsec_mdl-inverses` 的可逆性定理补上了第五条等价条件，也是唯一由单个数值表达的条件。二维情形一目了然：有向面积 $ps - qr$ 为零当且仅当两列落在同一过原点直线上（或其中一列为 $\mathbf{0}$），即当且仅当两列线性相关。任意维度均同理。

<!--en:e980c79b-->
**命题（可逆性与行列式）**。*$n \times n$ 矩阵 $\mathbf{A}$ 可逆当且仅当 $\det\mathbf{A} \neq 0$。等价地，$\det\mathbf{A} = 0$ 当且仅当 $\mathbf{A}$ 的各列线性相关。*

<!--en:b77b5779-->
**证明**。若 $\mathbf{A}$ 可逆，由可乘性推论 3 有 $\det\mathbf{A}\,\det\mathbf{A}^{-1} = 1$，因此 $\det\mathbf{A} \neq 0$。反之，设 $\mathbf{A}$ 不可逆。由 :numref:`subsec_mdl-inverses` 中的命题，其各列线性相关，从而某一列是其余列的线性组合：$\mathbf{a}_j = \sum_{i \neq j} c_i\mathbf{a}_i$。按多重线性展开第 $j$ 列得 $\det\mathbf{A} = \sum_{i \neq j} c_i\det(\ldots, \mathbf{a}_i, \ldots)$，其中 $\mathbf{a}_i$ 同时出现在第 $i$ 列与第 $j$ 列。每一项都含两列相同，由交替性全部归零。$\blacksquare$

<!--en:b934f937-->
对贯穿矩阵，$\det\mathbf{A} = 5 \neq 0$ 证实其可逆；对 $\mathbf{B}$，$\det\mathbf{B} = 0$ 确认其奇异。不过务必牢记该定理*并未*承诺什么：非零行列式仅在数学上保证 $\mathbf{A}^{-1}$ 存在，并不保证它在数值上安全可算（:numref:`subsec_mdl-det-limits`）。

<!--en:66d12e21-->
### 分块矩阵与低秩更新

<!--en:b05022a0-->
我们常常已经知道矩阵某一部分的逆——要么是其中一个子块，要么是微小改动前的原矩阵。能否加以复用？答案来自把消元一步从标量搬到分块上。将方阵 $\mathbf{M}$ 拆为四块 $\mathbf{M}_{11}$、$\mathbf{M}_{12}$、$\mathbf{M}_{21}$ 与 $\mathbf{M}_{22}$，其中 $\mathbf{M}_{11}$ 为可逆方阵。从第二行块减去 $\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$ 倍第一行块可消去左下块，对列执行同样操作可消去右上块。写成乘积形式即

<!--en:bdd5a9e5-->
将三个因子乘开即可验证。矩阵 $\mathbf{S}$ 称为 $\mathbf{M}_{11}$ 的 *Schur 补*（Schur complement）：它是在消去第一块之后 $\mathbf{M}_{22}$ 剩下的部分。对以 $1 \times 1$ 分块的贯穿矩阵，$\mathbf{S} = 3 - (-1) \cdot 1^{-1} \cdot 2 = 5$。

<!--en:8ef1edc6-->
外侧两个因子都是对角元全为 1 的三角矩阵，因此行列式均为 $1$。由可乘性与分块规则即得 $\det\mathbf{M} = \det\mathbf{M}_{11}\,\det\mathbf{S}$（算例中为 $1 \cdot 5$），且 $\mathbf{M}$ 可逆当且仅当 $\mathbf{S}$ 可逆。外侧因子的逆只需将其非对角块取反，按逆序求三个因子的逆即得

<!--en:a6773a5a-->
$\mathbf{M}^{-1}$ 的右下块就是 $\mathbf{S}^{-1}$，左上块为 $\mathbf{M}_{11}^{-1} + \mathbf{M}_{11}^{-1}\mathbf{M}_{12}\mathbf{S}^{-1}\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$。不过并无规定必须从左上角入手：若先消去 $\mathbf{M}_{22}$，两块角色互换，$\mathbf{M}^{-1}$ 的左上块便化作另一 Schur 补 $\mathbf{M}_{11} - \mathbf{M}_{12}\mathbf{M}_{22}^{-1}\mathbf{M}_{21}$ 的逆。该矩阵将在 :numref:`subsec_mdl-mvn-conditioning` 作为高斯分布的条件协方差再度现身。

<!--en:6a979864-->
左上块的两种表达式必相等，而这出人意料地好用。假设已知 $n \times n$ 矩阵 $\mathbf{A}$ 的逆 $\mathbf{A}^{-1}$，随后 $\mathbf{A}$ 加上一个秩 $k$ 矩阵，写作 $\mathbf{U}\mathbf{W}^\top$（$\mathbf{U}, \mathbf{W} \in \mathbb{R}^{n \times k}$）。取分块 $\mathbf{M}_{11} = \mathbf{A}$、$\mathbf{M}_{12} = -\mathbf{U}$、$\mathbf{M}_{21} = \mathbf{W}^\top$ 与 $\mathbf{M}_{22} = \mathbf{I}_k$。则一个 Schur 补为 $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$，另一个为 $k \times k$ 矩阵 $\mathbf{I}_k + \mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U}$。令两个左上块相等即得 *Woodbury 恒等式*：

<!--en:adcadb91-->
对矩阵施加秩 $k$ 改动，其逆的改动秩也至多为 $k$，且求该改动只需一次 $k \times k$ 求逆。手握 $\mathbf{A}^{-1}$ 时，更新开销为 $n^2k$ 量级乘加，远低于重新求逆的 $n^3$；当 $\mathbf{A}$ 为对角矩阵时，求解 $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$ 的方程组仅需 $nk^2$ 量级。两种消元还给出 $\det\mathbf{M}$ 的两种表达，从而 $\det(\mathbf{A} + \mathbf{U}\mathbf{W}^\top) = \det\mathbf{A}\,\det(\mathbf{I}_k + \mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})$。当 $k = 1$ 时内层求逆退化为除法，该恒等式称为 *Sherman–Morrison 公式*：

<!--en:303f7d9e-->
这正是最小二乘拟合能够逐个吸收或剔除样本的原因：每个样本给 $\mathbf{X}^\top\mathbf{X}$ 带来一个秩 1 项。练习 :exref:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update` 将行列式与逆同时应用于归一化流。

<!--en:0d8038f6-->
### 行列式的局限

<!--en:2e9891f6-->
知道 $\det\mathbf{A} \neq 0$ 说明矩阵可逆，却丝毫未透露它离折叠空间有多*近*，或沿哪些方向折叠。两个截然相反的极端例子直指要害。第一，缩放单位阵 $0.1\,\mathbf{I}_{400}$ 良态到极致，其逆就是 $10\,\mathbf{I}_{400}$，但它的行列式 $10^{-400}$ 小到在双精度浮点最小正数之下发生下溢。第二，极端错切 $\left(\begin{smallmatrix}1 & 10^8\\ 0 & 1\end{smallmatrix}\right)$ 的行列式为 $1$，却只需把左下角元素改动区区 $10^{-8}$ 就会变为奇异（练习 :exref:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`）。

<!--en:ee7d19fe-->
下面我们计算两者的行列式（对前者用 `slogdet` 安全获取符号与对数幅值）以及错切矩阵的奇异值。运行单元前不妨先猜猜：NumPy 会报告*未改动*错切矩阵的秩是多少？

<!--en:7f5e9e4c-->
如期所示，`det` 在 $0.1\,\mathbf{I}_{400}$ 上下溢为 `0.0`，而 `slogdet` 轻松算出 $400 \ln 0.1 \approx -921.03$。未改动错切的行列式为 $1$，扰动错切在舍入误差内行列式为 $0$，然而 `matrix_rank` 对*两者*都报告秩为 $1$。精确算术下未改动错切的秩为 $2$，但它的两个奇异值约为 $10^8$ 与 $10^{-8}$。NumPy 将低于“最大奇异值乘以矩阵尺寸乘以机器精度”（此处为 $10^8 \cdot 2 \cdot 2.2 \cdot 10^{-16} \approx 4 \cdot 10^{-8}$）的奇异值视作零。即便错切矩阵的元素精确存储，涉及 $10^8$ 量级数值的浮点运算也会引入 $10^{-8}$ 量级的舍入误差，因此在数值上该错切与奇异矩阵无法区分。

<!--en:9b1a240e-->
单个数值根本无法刻画矩阵沿不同方向如何拉伸与压缩空间。要看清这些方向，我们需要特征值与奇异值。对贯穿矩阵 $\mathbf{A}$，特征值为 $2 \pm i$，乘积为 $5 = \det\mathbf{A}$（:numref:`sec_mdl-eigendecompositions`）；奇异值约为 $3.618$ 与 $1.382$，乘积为 $5 = |\det\mathbf{A}|$（:numref:`sec_mdl-svd-low-rank`）。事实上，对任意方阵，行列式等于全体特征值（计入重数与复共轭对）之积，而 $|\det\mathbf{A}|$ 等于全体奇异值之积。真正衡量矩阵距折叠空间有多近的是最大奇异值与最小奇异值之*比*而非行列式，而寻找这些方向因子正是我们的下一项任务。

<!--en:30ac03ff-->
## 小结

<!--en:fe527adf-->
矩阵是由其各列完全决定的线性映射，各列记录标准坐标轴的落点，而矩阵乘法正是从右向左读的线性映射复合。爱因斯坦记号与 `einsum` 用同一套索引规则统一了点积、矩阵乘法、迹以及 Transformer 注意力等多轴张量缩并。

<!--en:65a75cea-->
每个 $m \times n$ 矩阵都定义了一个可达输出的列空间与一个被送往零的零空间，二者由秩–零度定理 $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ 相连：$256 \times 784$ 的网络层必然抹去至少 $528$ 个输入维度。对方阵而言，各列线性无关、零空间平凡、满秩、行列式非零与存在逆矩阵五者等价。行列式衡量映射缩放体积的有向倍数，在复合下满足可乘性，且对任意三角矩阵等于对角元之积。一步分块消元导出 Schur 补，它给出了分块矩阵的行列式与逆，并通过 Woodbury 恒等式给出矩阵经低秩改动后的逆。然而，非零行列式虽保证逆矩阵存在，却无法告诉我们矩阵离奇异有多近——这一问题直接引出特征值与奇异值。

<!--en:2294243a-->
## 练习

<!--en:ef3b01db-->
1. **保持夹角的映射**。用同一正交矩阵旋转所有嵌入向量不改变任何余弦相似度。本题找出具备该性质的全部线性映射。
    1. 求方阵 $\mathbf{A}$ 各列满足何种条件时 $\mathbf{A}\mathbf{e}_1$ 与 $\mathbf{A}\mathbf{e}_2$ 正交。证明 $\mathbf{A} = \operatorname{diag}(1, 10)$ 满足该条件，却改变了 $(1, 1)$ 与 $(1, -1)$ 的夹角。
    1. 设可逆矩阵 $\mathbf{A}$ 保持任意一对非零向量的夹角。将其应用于 $i \neq j$ 时的向量对 $\mathbf{e}_i, \mathbf{e}_j$ 与 $\mathbf{e}_i + \mathbf{e}_j, \mathbf{e}_i - \mathbf{e}_j$，证明存在 $c > 0$ 使 $\mathbf{A}^\top\mathbf{A} = c^2\mathbf{I}$，从而 $\mathbf{A} = c\mathbf{Q}$（$\mathbf{Q}$ 正交）。反之，证明任意此类矩阵均保持所有余弦相似度。
    1. 改设对任意 $\mathbf{x}$ 有 $\|\mathbf{A}\mathbf{x}\| = \|\mathbf{x}\|$。展开 $\|\mathbf{x} + \mathbf{y}\|^2$ 与 $\|\mathbf{x} - \mathbf{y}\|^2$ 证明 $\mathbf{A}$ 保持所有点积，并推出 $\mathbf{A}$ 正交。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`

<!--en:a04e760e-->
1. **乘积的秩**。线性自编码器将 $d$ 维输入送过宽度 $k < d$ 的隐藏层：$\mathbf{x} \mapsto \mathbf{W}_2\mathbf{W}_1\mathbf{x}$，其中 $\mathbf{W}_1 \in \mathbb{R}^{k \times d}$、$\mathbf{W}_2 \in \mathbb{R}^{d \times k}$。
    1. 设 $\mathbf{A}$ 为 $m \times n$ 矩阵、$\mathbf{B}$ 为 $n \times p$ 矩阵。证明 $\mathbf{A}\mathbf{B}$ 的列空间包含于 $\mathbf{A}$ 的列空间，且 $\mathbf{B}$ 的零空间包含于 $\mathbf{A}\mathbf{B}$ 的零空间。由第一条事实以及第二条结合秩–零度定理，证明 $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le \min(\operatorname{rank}\mathbf{A}, \operatorname{rank}\mathbf{B})$。
    1. 推出 $\mathbf{W}_2\mathbf{W}_1$ 的秩至多为 $k$。其零空间的最小可能维数是多少？该自编码器能够精确重建每个输入的最大子空间维数是多少？
    1. 构造一个秩为二的 $2 \times 3$ 矩阵与一个秩为二的 $3 \times 2$ 矩阵，使它们的 $2 \times 2$ 乘积秩为一。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-rank-of-product`

<!--en:7cb82b50-->
1. **与旋转可交换的矩阵**。矩阵乘积一般不可交换。本题找出 $\mathbf{R}_{90}$ 的所有例外。
    1. 求出满足 $\mathbf{X}\mathbf{R}_{90} = \mathbf{R}_{90}\mathbf{X}$ 的全部 $2 \times 2$ 矩阵 $\mathbf{X}$，证明它们形如 $\left(\begin{smallmatrix}p & -q\\ q & p\end{smallmatrix}\right) = p\mathbf{I} + q\mathbf{R}_{90}$。
    1. 利用 $\mathbf{R}_{90}^2 = -\mathbf{I}$，证明 $(p\mathbf{I} + q\mathbf{R}_{90})(r\mathbf{I} + s\mathbf{R}_{90}) = (pr - qs)\,\mathbf{I} + (ps + qr)\,\mathbf{R}_{90}$，可见这些矩阵按复数 $p + qi$ 的规则相乘。
    1. 对 $(p, q) \neq (0, 0)$，证明 $p\mathbf{I} + q\mathbf{R}_{90} = \sqrt{p^2 + q^2}\,\mathbf{R}_\phi$，其中 $\phi$ 满足 $(\cos\phi, \sin\phi) = (p, q)/\sqrt{p^2 + q^2}$，即一次缩放旋转。计算其行列式，并推出除非 $p = q = 0$ 否则它均可逆。
    1. 贯穿矩阵 $\mathbf{A}$ 与 $\mathbf{R}_{90}$ 是否可交换？计算两个乘积。
   :exlabel:`ex_mdl-linear-maps-commute-rotation`

<!--en:05419465-->
1. **Householder 反射**。设 $\mathbf{u}$ 为 $\mathbb{R}^n$ 中的单位向量，令 $\mathbf{H} = \mathbf{I} - 2\mathbf{u}\mathbf{u}^\top$。
    1. 证明 $\mathbf{H}$ 对称且正交，满足 $\mathbf{H}\mathbf{u} = -\mathbf{u}$，且对所有与 $\mathbf{u}$ 垂直的 $\mathbf{x}$ 有 $\mathbf{H}\mathbf{x} = \mathbf{x}$，因此 $\mathbf{H}$ 是关于法向量为 $\mathbf{u}$ 的超平面的反射。
    1. 写作 $\mathbf{H} = \mathbf{I} - 2\mathbf{P}$（其中 $\mathbf{P} = \mathbf{u}\mathbf{u}^\top$），并结合 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中向 $\mathbf{u}$ 的投影解释该公式：$\mathbf{x} - 2\mathbf{P}\mathbf{x}$ 对 $\mathbf{x}$ 沿 $\mathbf{u}$ 的分量做了什么？
    1. 证明 $\det\mathbf{H} = -1$。将 $\mathbf{u}$ 扩充为标准正交基，排作正交矩阵 $\mathbf{Q} = [\mathbf{u}\ \mathbf{q}_2 \cdots \mathbf{q}_n]$ 的各列，计算 $\mathbf{Q}^\top\mathbf{H}\mathbf{Q}$ 并利用可乘性。
    1. 求将 $(3, 4)$ 反射至 $(5, 0)$ 的单位向量 $\mathbf{u}$（提示：$\mathbf{u}$ 平行于 $(3, 4) - (5, 0)$），写出 $\mathbf{H}$ 并检验 $\det\mathbf{H} = -1$。数值库正是通过逐列施加此类反射将矩阵分解为正交因子与三角因子的。
   :exlabel:`ex_mdl-linear-maps-householder`

<!--en:c1a671fe-->
1. [code] **行列式与近奇异性**。方阵可逆当且仅当其行列式非零。行列式的大小在多大程度上衡量矩阵距奇异的远近？
    1. 利用多重线性证明对 $n \times n$ 矩阵 $\mathbf{A}$ 与标量 $c$ 有 $\det(c\mathbf{A}) = c^n\det\mathbf{A}$，并在代码中对 :eqref:`eq_mdl-det-3x3` 的矩阵 $\mathbf{M}$ 取 $c = 2$ 加以验证。
    1. 对 $n = 20$、$100$ 与 $1000$，抽取主对角线及其下方元素为独立标准高斯变量的 $n \times n$ 下三角矩阵。将 `np.linalg.slogdet` 返回的对数与对角元绝对值对数之和（按三角规则在舍入误差内精确）对比。从多大的 $n$ 起两者开始分歧，在 $n = 1000$ 处相差多少？对 $n = 20$ 与 $n = 100$ 计算 `np.linalg.cond` 并解释失效原因。（该例程并不知道矩阵是三角阵，而是像一般矩阵一样带行交换地分解它。）
    1. 正文指出，将左下角元素改动 $10^{-8}$ 即可使错切 $\left(\begin{smallmatrix}1 & 10^8\\ 0 & 1\end{smallmatrix}\right)$ 变为奇异。加以验证，并证明任意单个元素的更小改动都无法使其奇异。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`

<!--en:054f5081-->
1. **秩 1 更新的行列式**。● *平面流*（planar flow）:cite:`rezende2015variational` 通过 $f(\mathbf{z}) = \mathbf{z} + \mathbf{u}\,h(\mathbf{w}\cdot\mathbf{z} + b)$ 变换 $\mathbf{z} \in \mathbb{R}^d$，其中 $\mathbf{u}, \mathbf{w}$ 为向量、$b$ 为标量、$h$ 为标量非线性函数。计算 $f(\mathbf{z})$ 的密度需要雅可比矩阵 $\mathbf{I} + h'(\mathbf{w}\cdot\mathbf{z} + b)\,\mathbf{u}\mathbf{w}^\top$ 的行列式。
    1. 利用多重线性与交替性证明对 $n \ge 2$ 的 $n \times n$ 矩阵有 $\det(\mathbf{u}\mathbf{w}^\top) = 0$。
    1. 验证以下两个分解：
       $$\begin{aligned}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{w}^\top & 1\end{bmatrix} &= \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1 + \mathbf{w}\cdot\mathbf{u}\end{bmatrix} \\ &= \begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} + \mathbf{u}\mathbf{w}^\top & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}.\end{aligned}$$
       用置换公式（:eqref:`eq_mdl-det-permutation`）证明末列为 $\mathbf{e}_{n+1}$ 的矩阵行列式等于其左上 $n \times n$ 子块的行列式。由 :eqref:`eq_mdl-det-multiplicative` 与三角规则推出 $\det(\mathbf{I} + \mathbf{u}\mathbf{w}^\top) = 1 + \mathbf{w}\cdot\mathbf{u}$。
    1. 写出平面流雅可比行列式绝对值的对数，并将其计算开销与一般 $d \times d$ 行列式对比。对 $h = \tanh$，$\mathbf{u}\cdot\mathbf{w}$ 取何值可使雅可比矩阵在任意 $\mathbf{z}$ 处均可逆？
    1. 用 Sherman–Morrison 公式（:eqref:`eq_mdl-sherman-morrison`）写出雅可比矩阵 $\mathbf{I} + c\,\mathbf{u}\mathbf{w}^\top$（其中 $c = h'(\mathbf{w}\cdot\mathbf{z} + b)$）的逆。检验该公式恰在行列式为零的同一批 $c$ 值处失效，并统计将该逆作用于向量所需的乘加次数。逆雅可比本身并不能反演 $f$：证明从 $f(\mathbf{z})$ 复原 $\mathbf{z}$ 归结为求解关于 $\mathbf{w}\cdot\mathbf{z}$ 的单个标量方程。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update`

<!--en:55a1533f-->
1. [code] **用于注意力的爱因斯坦求和**。设查询、键与值张量的形状分别为 $(n_b, n_h, n_q, d_h)$、$(n_b, n_h, n_k, d_h)$ 与 $(n_b, n_h, n_k, d_h)$。
    1. 写出得分 $s_{bhit} = \sum_j q_{bhij}k_{bhtj}$ 以及值加权和 $o_{bhij} = \sum_t p_{bhit}\,v_{bhtj}$（其中 $p_{bhit}$ 为注意力权重）的 `einsum` 字符串，并与结合 `swapaxes` 的 `@` 运算对比验证。
    1. 将每次缩并的乘加次数写成各维大小的乘积。将其与对每个查询施加一次 $d_h \times d_h$ 线性映射的乘加次数对比，求出使注意力得分开销更高的键数量 $n_k$ 阈值。
    1. 对随机 $3 \times 5$ 矩阵分别用一条 `einsum` 写出 $\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$、$\operatorname{tr}(\mathbf{A}\mathbf{A}^\top)$ 与 $\sum_{ij} a_{ij}^2$，并验证三者相等。这两个等式中哪一个是 :eqref:`eq_mdl-trace-cyclic` 的特例，另一个又为何成立？
   :exlabel:`ex_mdl-linear-maps-einsum-attention`

<!--en:883f609c-->
[讨论](https://d2l.discourse.group/t/36855)

<!--en:3a462572-->
作为线性映射的矩阵<br>**列几何 · 复合与 einsum · 秩–零度定理 · 可逆性 · 行列式与体积缩放**

<!--en:2ccd0091-->
::: {.slide title="线性层何时销毁信息？"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:a4515305-->
- **从行到列**：按行读 $\mathbf{A}\mathbf{x}$ 看到 $m$ 次超平面检验，按列读则看到输入坐标轴落在何处。

<!--en:7dd06f83-->
- **维度瓶颈**：$256 \times 784$ 的 Fashion-MNIST 层输出少于输入，至少将 $784 - 256 = 528$ 个方向折叠为零。

<!--en:f88f65a6-->
- **可逆对比奇异**：贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 可逆，而 $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ 将 $(1, 1)$ 与 $(0, 3)$ 合并至 $(3, 6)$。

<!--en:7a50eed7-->
::: {.slide title="各列即坐标轴的像"}

<!--en:7378b465-->
[列几何]{.kicker}

<!--en:c95d81c5-->
- **对基向量的作用**：将 $\mathbf{x} = x\mathbf{e}_1 + y\mathbf{e}_2$ 代入可见 $\mathbf{A}\mathbf{x}$ 是 $\mathbf{A}$ 各列的加权组合：
  $$\mathbf{A}\mathbf{x} = x\,\mathbf{A}\mathbf{e}_1 + y\,\mathbf{A}\mathbf{e}_2$$

<!--en:5c606fcd-->
- **贯穿矩阵 $\mathbf{A}$**：第 1 列为 $\mathbf{A}\mathbf{e}_1 = (1, -1)$、第 2 列为 $\mathbf{A}\mathbf{e}_2 = (2, 3)$，因此 $\mathbf{v} = (2, -1)$ 映至 $2(1, -1) - (2, 3) = (0, -5)$。

<!--en:f7483625-->
- **保持网格**：因 $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} + \beta\mathbf{A}\mathbf{y}$，直线仍为直线、原点不动（$\mathbf{A}\mathbf{0} = \mathbf{0}$），单位正方形映为平行四边形。

<!--en:6856f3c0-->
::: {.slide title="作用在单位正方形上的六种几何变换"}

<!--en:0dc7da6f-->
[线性映射图集]{.kicker}

<!--en:0e50d297-->
- **满秩对比秩亏映射**：缩放、旋转 $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$、错切 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 与反射将单位正方形映为二维平行四边形，而投影（e）与线性相关列（f）将整个平面压扁到一维直线上。

<!--en:cde0f5df-->
- **仿射层（$\mathbf{W}\mathbf{x} + \mathbf{b}$）**：非零偏置平移移动原点（$\mathbf{0} \mapsto \mathbf{b}$），使仿射层成为线性映射加一次平移。

<!--en:92d5d6a9-->
::: {.slide title="矩阵乘法即映射复合"}

<!--en:bfe139b3-->
[复合]{.kicker}

<!--en:997c5c2b-->
- **从右向左复合**：对 $\mathbf{v}$ 先施 $\mathbf{B}$ 再施 $\mathbf{A}$ 等同于施加乘积 $\mathbf{A}\mathbf{B}$，其第 $j$ 列为 $\mathbf{A}\mathbf{b}_j$：
  $$\bigl(\mathbf{A}(\mathbf{B}\mathbf{v})\bigr)_i = \sum_k \Bigl(\sum_j a_{ij} b_{jk}\Bigr) v_k = \bigl((\mathbf{A}\mathbf{B})\mathbf{v}\bigr)_i$$

<!--en:1c505a47-->
- **顺序至关重要（$\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$）**：先错切再旋转将 $\mathbf{e}_1 \mapsto (0, 1)$，而先旋转再错切将 $\mathbf{e}_1 \mapsto (1, 1)$。

<!--en:3dc4cd27-->
- **结合律**：由于函数复合满足结合律，$(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ 自动成立。

<!--en:de1a609b-->
::: {.slide title="正交矩阵保持长度与夹角"}

<!--en:06b2e4b5-->
[刚体运动]{.kicker}

<!--en:a4cbebd2-->
- **标准正交列（$\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$）**：方阵 $\mathbf{Q}$ 保持点积 $(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y}) = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\mathbf{y} = \mathbf{x}\cdot\mathbf{y}$、长度与夹角。

<!--en:a02cd1ee-->
- **双侧逆（$\mathbf{Q}^{-1} = \mathbf{Q}^\top$）**：在 $\mathbb{R}^2$ 中，仅有旋转 $\mathbf{R}_\phi$ 与反射是正交矩阵。

<!--en:d8d9bdc3-->
- **等长不可或缺**：$\operatorname{diag}(1, 10)$ 两列垂直，却将 $90^\circ$ 弯折为 $169^\circ$。

<!--en:ce3a1bc9-->
::: {.slide title="爱因斯坦求和统一张量缩并"}

<!--en:a85bae55-->
[索引记号]{.kicker}

<!--en:c58ab825-->
- **统一所有乘积的一条规则**：元素相乘，并对 `->` 后省略的索引求和。

<!--en:ceabed54-->
- **迹的循环不变性**：$\operatorname{tr}(\mathbf{A}\mathbf{B}) = \sum_{i,j} a_{ij}b_{ji} = \operatorname{tr}(\mathbf{B}\mathbf{A})$，因此 $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \operatorname{tr}(\mathbf{A})$。

<!--en:303d5503-->
::: {.slide title="用 einsum 实现多头注意力缩并"}

<!--en:1a9930ea-->
[实践中的索引记号]{.kicker}

<!--en:5bfc4938-->
- **显式区分保留轴与求和轴**：`'bhij,bhtj->bhit'` 保留批次 $b$、头 $h$、查询 $i$、键 $t$，并对特征宽度 $j$ 求和。

<!--en:a865184c-->
- **缩并顺序陷阱**：计算 $\mathbf{A}(\mathbf{B}\mathbf{v})$ 仅需 $2n^2$ 次运算，而 $(\mathbf{A}\mathbf{B})\mathbf{v}$ 需 $n^3$ 次。

<!--en:9fa0b371-->
::: {.slide title="矩阵的列空间与零空间"}

<!--en:43a8f470-->
[基本子空间]{.kicker}

<!--en:5dac562f-->
- **列空间（$\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$）**：$\mathbf{A}$ 各列的张成，即全部可达输出的集合 $\{\mathbf{A}\mathbf{x} : \mathbf{x} \in \mathbb{R}^n\}$。

<!--en:fffa38c6-->
- **零空间 / 核（$\ker\mathbf{A} \subseteq \mathbb{R}^n$）**：被压扁为零的输入子空间 $\{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}$，由与 $\mathbf{A}$ 每一行都正交的所有向量组成。

<!--en:9562901d-->
- **奇异算例 $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$**：因 $\mathbf{b}_1 = 2\mathbf{b}_2$，$\operatorname{col}\mathbf{B}$ 为直线 $y = 2x$，$\ker\mathbf{B}$ 为过 $(1, -2)$ 的直线：输入 $(1, 1)$ 与 $(0, 3)$ 相差 $(1, -2)$ 并在 $(3, 6)$ 处碰撞。

<!--en:4f686ff0-->
::: {.slide title="秩–零度定理：维度守恒"}

<!--en:dcd9166e-->
[秩与维数]{.kicker}

<!--en:510fc8af-->
- **维度守恒**：对任意 $\mathbf{A} \in \mathbb{R}^{m \times n}$，$\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$。

<!--en:0daece81-->
- **基扩充证明**：将 $\ker\mathbf{A}$ 的基 $\mathbf{w}_1, \ldots, \mathbf{w}_k$ 扩充上 $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$，得到线性无关且张成 $\operatorname{col}\mathbf{A}$ 的像 $\mathbf{A}\mathbf{u}_i$。

<!--en:0fe5068b-->
- **瓶颈层**：$256 \times 784$ 层满足 $\operatorname{rank}\mathbf{A} \le 256$，迫使 $\dim\ker\mathbf{A} \ge 528$。

<!--en:feed87e7-->
::: {.slide title="行秩等于列秩与瓶颈分解"}

<!--en:68730bc0-->
[秩与瓶颈]{.kicker}

<!--en:666c3ae6-->
- **秩 $r$ 分解（$\mathbf{A} = \mathbf{G}\mathbf{H}$）**：$\mathbf{G} \in \mathbb{R}^{m \times r}$ 存放列空间基，$\mathbf{H} \in \mathbb{R}^{r \times n}$ 存放行空间基系数，直接证明行秩等于列秩。

<!--en:da617ab1-->
- **低秩存储**：$\mathbf{G}\mathbf{H}$ 仅存 $r(m+n)$ 个数而非 $mn$ 个。

<!--en:a677fb01-->
::: {.slide title="矩阵逆与 2×2 显式公式"}

<!--en:f61c5022-->
[可逆性]{.kicker}

<!--en:2a2425ac-->
- **双侧逆（$\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$）**：通过 $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$ 唯一复原输入。

<!--en:3803a2fc-->
- **显式 $2 \times 2$ 规则**：当 $ps - qr \neq 0$ 时，$\mathbf{A}^{-1} = \frac{1}{ps - qr}\left(\begin{smallmatrix}s & -q \\ -r & p\end{smallmatrix}\right)$。

<!--en:2273acbd-->
- **贯穿矩阵 $\mathbf{A}$**：$ps - qr = 5$ 给出 $\mathbf{A}^{-1} = \frac{1}{5}\left(\begin{smallmatrix}3&-2\\1&1\end{smallmatrix}\right)$，将 $(0, -5) \mapsto (2, -1)$。

<!--en:c0c943b4-->
::: {.slide title="方阵映射的可逆矩阵定理"}

<!--en:f61c5022-2-->
[可逆性]{.kicker}

<!--en:67096cfd-->
对 $n \times n$ 方阵 $\mathbf{A}$，单射与满射至 $\mathbb{R}^n$ 彼此等价，将各子空间条件串联起来：

<!--en:41657c37-->
**命题（可逆矩阵）**。对 $n \times n$ 矩阵 $\mathbf{A}$，以下等价：（i）$\mathbf{A}$ 可逆；（ii）$\mathbf{A}$ 的各列线性无关；（iii）$\ker\mathbf{A} = \{\mathbf{0}\}$；（iv）$\operatorname{rank}\mathbf{A} = n$。

<!--en:b4af9dcc-->
- **逐列构造 $\mathbf{A}^{-1}$**：当 $\operatorname{rank}\mathbf{A} = n$ 时，$\operatorname{col}\mathbf{A} = \mathbb{R}^n$ 且 $\ker\mathbf{A} = \{\mathbf{0}\}$，因此每条轴的 $\mathbf{A}\mathbf{x} = \mathbf{e}_j$ 存在唯一解 $\mathbf{x}_j$；拼装 $\mathbf{X} = [\mathbf{x}_1 \cdots \mathbf{x}_n]$ 即得 $\mathbf{A}\mathbf{X} = \mathbf{I}$ 与 $\mathbf{X}\mathbf{A} = \mathbf{I}$。

<!--en:75e16ae6-->
- **为何矩形矩阵没有双侧逆**：若 $m > n$（高瘦），$\operatorname{rank}\mathbf{A} \le n < m$，映射永不满射；若 $n > m$（宽扁），$\dim\ker\mathbf{A} \ge n - m > 0$，不同输入必碰撞。

<!--en:f6ba87ed-->
::: {.slide title="数值铁律：解线性方程组，不要显式求逆"}

<!--en:23e7d6f0-->
[数值线性代数]{.kicker}

<!--en:6014bc63-->
- **速度与后向稳定性**：`np.linalg.solve(A, b)` 通过 LU 分解 $\mathbf{A}$ 并在 $\sim n^3/3$ 次运算内保证机器精度残差 $\|\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}\|$，而 `np.linalg.inv(A) @ b` 耗费 $\sim n^3$ 次运算并将残差放大至多 $\kappa(\mathbf{A})$ 倍：

<!--en:bf2bbb4a-->
**条件数对比稳定性**：在病态 $10 \times 10$ Hilbert 矩阵（$\kappa \approx 1.6 \times 10^{13}$）上，`solve` 取得 $10^{-16}$ 残差而 `inv` 留下 $10^{-5}$ 残差——且对稀疏矩阵，`inv` 会把内存填满稠密元素，彻底摧毁稀疏性。

<!--en:ba3adce1-->
::: {.slide title="作为平行四边形有向面积的 2×2 行列式"}

<!--en:a2f35155-->
[行列式]{.kicker}

<!--en:f86ef4d2-->
- **底乘有向高**：对两列 $\mathbf{u} = (p, r)$ 与 $\mathbf{w} = (q, s)$，将 $\mathbf{u}$ 逆时针旋转 $+90^\circ$ 得单位法向量 $\mathbf{n} = (-r, p)/\|\mathbf{u}\|$。

<!--en:4928f5e1-->
- **长度干净消去**：将 $\mathbf{w}$ 投影到 $\mathbf{n}$ 上得有向高，于是面积为：
  $$\det\begin{bmatrix}p & q \\ r & s\end{bmatrix} = \|\mathbf{u}\|(\mathbf{w}\cdot\mathbf{n}) = ps - qr$$

<!--en:1410ea70-->
- **贯穿矩阵（$\det\mathbf{A} = 5$）**：包围盒面积 $12$ 减去四个外围直角三角形面积 $7$ 等于 $5$，与 $1(3) - 2(-1) = 5$ 吻合。

<!--en:d63303c8-->
::: {.slide title="定向符号与体积坍缩"}

<!--en:fd5c72fe-->
[几何情形]{.kicker}

<!--en:5e7fd4a8-->
- **三种几何情形**：$|\det\mathbf{A}|$ 是面积缩放因子：$\det > 0$ 保持逆时针定向（a），$\det < 0$ 在列交换时反转定向（b），$\det = 0$ 将正方形压扁为零面积线段（c）。

<!--en:fd5eae36-->
::: {.slide title="三条公理唯一确定 n 维行列式"}

<!--en:ca855df1-->
[一般行列式]{.kicker}

<!--en:db49ba99-->
- **1. 对每一列多重线性**：缩放或相加第 $j$ 列，有向体积随之缩放或相加。

<!--en:8598049d-->
- **2. 交替性（等列时 $\det = 0$）**：重合的列压扁盒子；交换任意两列反转符号。

<!--en:b22da505-->
- **3. 归一化（$\det\mathbf{I} = 1$）**：唯一确定 $n!$ 项置换求和 $\det\mathbf{A} = \sum_\sigma \operatorname{sgn}(\sigma)\prod_j a_{\sigma(j)j}$。

<!--en:da3abd08-->
::: {.slide title="三角矩阵、分块规则与余子式"}

<!--en:7b3213d5-->
[计算行列式]{.kicker}

<!--en:21a305e5-->
- **三角捷径**：仅有 $\sigma(j) = j$ 避开零元素，因此 $\det\mathbf{U} = \prod_i u_{ii}$，且 $\det\left(\begin{smallmatrix}\mathbf{D}_1 & * \\ \mathbf{0} & \mathbf{D}_2\end{smallmatrix}\right) = \det\mathbf{D}_1\det\mathbf{D}_2$。

<!--en:41328772-->
- **转置对称性**：$\det\mathbf{A}^\top = \det\mathbf{A}$。

<!--en:70de0145-->
- **归一化流**：三角雅可比矩阵把 $\log|\det\mathbf{J}| = \sum_i \log|J_{ii}|$ 从 $O(d^3)$ 化为 $O(d)$ 求和。

<!--en:3f46eb86-->
::: {.slide title="可乘性：复合下的体积缩放"}

<!--en:17bc2979-->
[可乘性]{.kicker}

<!--en:b86c4527-->
- **可乘性（$\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$）**：$D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ 关于 $\mathbf{B}$ 的各列多重线性且交替，因此 $D(\mathbf{B}) = D(\mathbf{I})\det\mathbf{B}$。

<!--en:453372a8-->
- **关键推论**：标量交换性 $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{B}\mathbf{A})$、相似不变性 $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \det\mathbf{A}$、$\det(\mathbf{A}^{-1}) = 1/\det\mathbf{A}$ 以及 $\det\mathbf{Q} = \pm 1$。

<!--en:c27bee65-->
::: {.slide title="可逆性判据：det A ≠ 0"}

<!--en:49dee9dc-->
[可逆性与体积]{.kicker}

<!--en:2639c398-->
**命题（由行列式判别可逆性）**。$n \times n$ 矩阵 $\mathbf{A}$ 可逆当且仅当 $\det\mathbf{A} \neq 0$。等价地，$\det\mathbf{A} = 0$ 当且仅当 $\mathbf{A}$ 的各列线性相关。

<!--en:70050730-->
- **证明（双向）**：
  - 若 $\mathbf{A}$ 可逆，则 $\det(\mathbf{A})\det(\mathbf{A}^{-1}) = \det\mathbf{I} = 1$，不可能有 $\det\mathbf{A} = 0$。
  - 若 $\mathbf{A}$ 不可逆，则某一列是其余列的线性组合 $\mathbf{a}_j = \sum_{i \neq j} c_i \mathbf{a}_i$；按多重线性展开第 $j$ 列，所得每项行列式都含两列相同的 $\mathbf{a}_i$，因而全部为零。

<!--en:74baa303-->
- **$n \times n$ 矩阵的五条等价刻画**：可逆 $\iff$ 各列线性无关 $\iff$ $\ker\mathbf{A} = \{\mathbf{0}\}$ $\iff$ $\operatorname{rank}\mathbf{A} = n$ $\iff$ $\det\mathbf{A} \neq 0$。

<!--en:3db4b4b5-->
::: {.slide title="为何行列式大小不能衡量条件数"}

<!--en:a6dc8563-->
[数值陷阱]{.kicker}

<!--en:4503e8cf-->
- **两种相反的失效模式**：极小的行列式未必意味着矩阵接近奇异，而 $\det = 1$ 也未必意味着矩阵良态：

<!--en:53e7fd3c-->
- **下溢对比病态**：$0.1\,\mathbf{I}_{400}$ 完美良态（$\kappa = 1$，逆为 $10\,\mathbf{I}_{400}$），`det` 却下溢为 `0.0`（$10^{-400}$，需用 `slogdet`）；而极端错切 $\left(\begin{smallmatrix}1&10^8\\0&1\end{smallmatrix}\right)$ 的 $\det = 1$，奇异值却是 $10^8$ 与 $10^{-8}$，距奇异仅 $10^{-8}$。

<!--en:281d13cb-->
::: {.slide title="预告：特征值对比奇异值"}

<!--en:84a4f31e-->
[展望后文]{.kicker}

<!--en:bd5b86d1-->
- **为何单个标量远远不够**：行列式把全部 $n$ 个维度的方向拉伸乘成一个积，掩盖了矩阵是均匀拉伸各轴，还是压扁一轴同时拉爆另一轴。

<!--en:6919740e-->
- **贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$**：
  - 特征值为 $\lambda_{1,2} = 2 \pm i$，乘积为 $(2+i)(2-i) = 5 = \det\mathbf{A}$（§{sec_mdl-eigendecompositions}）。
  - 奇异值为 $\sigma_1 \approx 3.618$ 与 $\sigma_2 \approx 1.382$，乘积为 $3.618 \times 1.382 = 5 = |\det\mathbf{A}|$（§{sec_mdl-svd-low-rank}）。

<!--en:d5ad3b48-->
- **距奇异的真正尺度**：比值 $\kappa(\mathbf{A}) = \sigma_1/\sigma_n$ 而非 $\det\mathbf{A}$，才是衡量矩阵距折叠空间远近的标尺。

<!--en:bb2516b3-->
::: {.slide title="概念检验：线性映射、秩与行列式"}

<!--en:26a317d8-->
[检验理解]{.kicker}

<!--en:104562fe-->
1. **交换性检验**：$\mathbf{D} = \operatorname{diag}(2, 1)$ 与 $90^\circ$ 旋转 $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ 是否可交换？在 $\mathbf{e}_1 = (1, 0)$ 上检验两种乘积。

<!--en:1dff751f-->
2. **秩–零度定理应用**：对 $\mathbf{M} = \left(\begin{smallmatrix}1&1\\2&2\end{smallmatrix}\right)$，它的列空间、零空间的一组基向量、秩以及行列式分别是什么？

<!--en:099cff9e-->
3. **自编码器瓶颈**：线性自编码器 $\mathbf{W}_2\mathbf{W}_1$ 执行映射 $\mathbb{R}^{100} \to \mathbb{R}^{16} \to \mathbb{R}^{100}$。$\ker(\mathbf{W}_2\mathbf{W}_1)$ 的最小可能维数是多少？

<!--en:7cbf5152-->
**解答**：
**1.** 不可交换：$\mathbf{R}_{90}\mathbf{D}\mathbf{e}_1 = \mathbf{R}_{90}(2, 0) = (0, 2)$，而 $\mathbf{D}\mathbf{R}_{90}\mathbf{e}_1 = \mathbf{D}(0, 1) = (0, 1)$。
**2.** 两列均为 $(1, 2)$，因此 $\operatorname{col}\mathbf{M}$ 为直线 $y = 2x$，$\ker\mathbf{M} = \operatorname{span}\{(1, -1)\}$，$\operatorname{rank}\mathbf{M} = 1$，$\det\mathbf{M} = 2 - 2 = 0$。
**3.** 中间空间维数为 $16$，因此 $\operatorname{rank}(\mathbf{W}_2\mathbf{W}_1) \le 16$，$\dim\ker(\mathbf{W}_2\mathbf{W}_1) \ge 100 - 16 = 84$。

<!--en:1d9ec1c6-->
::: {.slide title="小结：作为线性映射的矩阵"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:af6f9890-->
| 概念 | 数学规则 | 几何含义与深度学习作用 |

<!--en:629cc03b-->
| **列视角** | $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_j$，$\mathbf{a}_j = \mathbf{A}\mathbf{e}_j$ | 各列即坐标轴的像；唯一确定对整个输入网格的作用 |

<!--en:8bfd1242-->
| **复合与 `einsum`** | $(\mathbf{A}\mathbf{B})_{ik} = \sum_j a_{ij}b_{jk}$ | 先施 $\mathbf{B}$ 再施 $\mathbf{A}$；`einsum` 将缩并推广至四维注意力张量 |

<!--en:2e0f8046-->
| **正交矩阵** | $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I} \iff \mathbf{Q}^{-1} = \mathbf{Q}^\top$ | 保持点积、欧氏范数与夹角的刚体旋转/反射 |

<!--en:b3423e44-->
| **秩–零度定理** | $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ | 幸存维数（$\operatorname{col}\mathbf{A}$）加抹去维数（$\ker\mathbf{A}$）等于输入宽度 $n$ |

<!--en:43c9ccb4-->
| **可逆性与 `solve`** | $\ker\mathbf{A} = \{\mathbf{0}\} \iff \operatorname{rank}\mathbf{A} = n \iff \det\mathbf{A} \neq 0$ | 方阵映射兼具单射与满射；务必用 `solve(A, b)`（$n^3/3$），勿用 `inv(A)` |

<!--en:291b4b39-->
| **行列式体积** | $\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$，$\det\mathbf{U} = \prod_i u_{ii}$ | 有向体积缩放因子；三角雅可比使归一化流具备 $O(n)$ 的 `slogdet` |
