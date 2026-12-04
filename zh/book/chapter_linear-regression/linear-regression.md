<!--en:a44c40a3-->
# 线性回归

<!--en:1fb08372-->
假设你想根据房屋面积和房龄估算一套房屋的售价。与将输入归入离散类别的分类任务不同，*回归*预测的是连续数值量。寻找将定量输入映射到数值输出的规则已有长达两个世纪的显赫历史：1805 年，阿德里安-马里·勒让德（Adrien-Marie Legendre）发表了*最小二乘法*，用于从含噪天文观测中确定彗星轨道 :cite:`Legendre.1805`；四年后，卡尔·弗里德里希·高斯（Carl Friedrich Gauss）追问何种测量误差分布会使最小二乘拟合成为最可能的结果，从而将最小二乘法奠基于概率论之上，并导出了高斯分布 :cite:`Gauss.1809`（事实上，他早在 1801 年就已用该方法重新定位了隐没在太阳强光后的新发现矮行星谷神星）。

<!--en:efe96852-->
如今，回归广泛应用于从临床风险评分、需求预测到目标检测器的边界框预测头等各种任务。更妙的是，预测值为输入仿射组合的*线性回归*，在一个简单到可以完全手工分析的框架下引入了深度学习的几乎所有核心概念。从计算图视角看，线性回归就是一个单个人工神经元：仅有一个输出单元的*全连接层*。本节将建立模型与平方损失，分别通过正规方程解析求解和通过*小批量随机梯度下降*（深度学习的主力优化器）迭代求解，对比向量化数组运算与 Python 循环的基准性能，并将损失函数与不同噪声分布下的最大似然估计联系起来。

<!--en:12b218dc-->
## 模型与损失

<!--en:2d4aff8a-->
### 特征与标签

<!--en:aa614115-->
为了根据面积（平方米）和房龄（年）估算房价，我们收集包含历史成交记录的*训练数据集*。记录中的每一套房屋称为一个*样本*（或*数据点*、*实例*）。我们要预测的量（此处为价格）称为*标签*（或*目标*），而用来预测的可测量属性（面积和房龄）称为*特征*（或*协变量*）。

<!--en:09a4dd4d-->
假设数据集包含 $n$ 个样本。我们用 $i \in \{1, \ldots, n\}$ 对其编号，记 $\mathbf{x}^{(i)} = (x_1^{(i)}, x_2^{(i)})^\top \in \mathbb{R}^2$ 为 $i^{\textrm{th}}$ 套房屋的特征向量，$y^{(i)} \in \mathbb{R}$ 为其观测售价。更一般地，当每个样本由 $d$ 个特征描述时，$\mathbf{x}^{(i)} \in \mathbb{R}^d$，整个数据集由样本对 $\{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$ 组成。

<!--en:80932ea8-->
### 线性模型

<!--en:c7eea090-->
每一种监督学习方法都始于一个*模型类*：将特征映射到预测值的参数化函数族。线性假设认为，目标可以近似表示为特征的加权和加上一个偏移量：

<!--en:868111f1-->
这里 $w_{\textrm{area}}$ 和 $w_{\textrm{age}}$ 是*权重*，$b$ 是*偏置*（也称*偏移量*或*截距*）。每个权重设定了对应特征的边际影响——在房龄固定时，面积每增加一平方米预测房价变化多少——而偏置 $b$ 则锚定了所有特征均为零时的预测值。即使现实中没有面积为零的房屋，保留 $b$ 仍然至关重要：若缺少它，拟合平面将被迫经过原点，严重限制模型所能表达的函数。严格来说，:eqref:`eq_price-area` 是特征的*仿射*函数（线性变换加上常数平移），但机器学习界普遍将其统称为线性模型。

<!--en:a2a0b3c9-->
当有 $d$ 个特征时，模型的预测值 $\hat{y}$（尖帽符号用于区分估计值与观测标签 $y$）可写为

<!--en:0c9479d2-->
其中 $\mathbf{w} = (w_1, \ldots, w_d)^\top \in \mathbb{R}^d$ 将所有权重归集为单个列向量。每当我们需要一次性在全部 $n$ 个样本上评估模型时，就将特征向量 $\mathbf{x}^{(i)}$ 按行堆叠为*设计矩阵* $\mathbf{X} \in \mathbb{R}^{n \times d}$，并将预测值 $\hat{y}^{(i)}$ 排成列向量 $\hat{\mathbf{y}} \in \mathbb{R}^n$：

<!--en:4a372166-->
其中标量偏置 $b$ 通过广播加到 $\mathbf{X}\mathbf{w}$ 的每个分量上（:numref:`subsec_broadcasting`）。:numref:`fig_linreg_design_matrix` 展示了涉及的形状。寻找最优线性预测器的问题由此归结为寻找参数 $(\mathbf{w}, b) \in \mathbb{R}^d \times \mathbb{R}$，使 $\hat{\mathbf{y}}$ 尽可能贴近观测标签 $\mathbf{y} = (y^{(1)}, \ldots, y^{(n)})^\top$。即便特征与标签之间的真实关系只是近似线性，且混杂了未观测因素和测量噪声，线性模型也常常能提供一个快速、可解释且出人意料地具有竞争力的基线。

<!--en:e6dfb56a-->
![$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ 中的形状示意（以 $n = 6$ 个样本、$d = 3$ 个特征为例）。$\mathbf{X}$ 的每一行是一个样本，生成 $\hat{\mathbf{y}}$ 的一个元素（阴影部分）；$\mathbf{w}$ 为每列保存一个权重，标量 $b$ 则广播到全部 $n$ 个元素。](../img/mdl-linreg-design-matrix.svg)

<!--en:99405d98-->
### 平方损失

<!--en:6bbf30e3-->
在搜索最优参数之前，我们需要一个定量指标来衡量任意候选参数 $(\mathbf{w}, b)$ 偏离观测标签的程度。*损失函数*为预测值 $\hat{y}$ 与真实值 $y$ 之间的差距赋予非负惩罚，且当两者一致时为零。回归任务的标准选择是*平方误差*：

<!--en:84734df4-->
系数 $\frac{1}{2}$ 纯属代数上的便利：它恰好抵消对平方项求导时落下的系数 $2$，而不改变最小值的位置。由于差值 $\hat{y}^{(i)} - y^{(i)}$ 经过了平方，幅度相同的高估和低估受到对称惩罚，而较大偏差受到的惩罚远重于较小偏差：预测偏离 $3$ 所受的损失是偏离 $1$ 时的九倍。从几何上看（:numref:`fig_fit_linreg`），每个残差 $\hat{y}^{(i)} - y^{(i)}$ 是数据点到回归直线的垂直距离，而 $2\,l^{(i)}$ 就是以该垂直线段为边长所作正方形的面积。

<!--en:be0f99a5-->
![通过最小化垂直残差平方和来拟合直线。](../img/fit-linreg.svg)

<!--en:1f3914e9-->
为了在整个包含 $n$ 个样本的训练集上为 $(\mathbf{w}, b)$ 打分，我们对单样本损失取平均，得到经验*损失*（又称*代价*或*目标*）：

<!--en:972a26e2-->
除以 $n$ 使目标函数保持在单样本量级上，这样将数据集规模翻倍不会令损失或梯度的数值大小翻倍。训练模型意味着求解优化问题

<!--en:08c6aeae-->
由于误差经过平方，偏离 $10$ 的预测所受惩罚是偏离 $1$ 时的百倍，因此单个损坏标签就可能主导整个拟合。为了看清其严重程度，我们在直线 $y = 2x$ 上放置二十个点，把其中一个标签篡改为 $y^{(6)} = 10{,}000$（如同录入数据时手误），然后用两种方式拟合过原点的直线 $\hat{y} = wx$：第一种是闭式平方损失极小化器 $w = \sum_i x^{(i)} y^{(i)} / \sum_i (x^{(i)})^2$，第二种是在候选斜率的精细网格上最小化*平均绝对误差* $\frac{1}{n}\sum_i |w x^{(i)} - y^{(i)}|$：

<!--en:5520ff09-->
二十个点中仅仅一个损坏点，就把平方损失的斜率从 $2.00$ 一路拽到了 $22.88$，而绝对误差的斜率依然稳如泰山地停在 $2.00$。在平方损失下，一个近 $10{,}000$ 的误差压倒了其余十九个干净点的合力；而在绝对误差下，它的拉力只随误差线性增长，十九个干净点轻松以多胜少。究竟哪一种性质更可取，取决于我们预期标签中存在何种噪声——我们将在 :numref:`subsec_normal_distribution_and_squared_loss` 从第一性原理回答这一问题。

<!--en:c632279b-->
## 最小化损失

<!--en:d165ae79-->
当有 $d$ 个特征和 $n$ 个样本时，我们如何求得 $(\mathbf{w}^*, b^*)$？线性回归是机器学习中极少数同时拥有精确闭式公式和可扩展迭代优化器的模型之一。对比这两者，就能明白为何深度学习几乎一边倒地青睐迭代梯度方法。

<!--en:e0f552db-->
### 正规方程

<!--en:336a4300-->
首先，我们可以通过向设计矩阵连结一列全 $1$ 常数，将标量偏置 $b$ 吸收进权重向量：每个输入变为 $(\mathbf{x}^{(i)}, 1)^\top \in \mathbb{R}^{d+1}$，参数向量变为 $(\mathbf{w}, b)^\top \in \mathbb{R}^{d+1}$（或者等价地，用样本均值分别中心化 $\mathbf{X}$ 和 $\mathbf{y}$；见练习 :exref:`ex_linear-regression-centering`）。用这一增广记号书写 $\mathbf{X}$ 和 $\mathbf{w}$，损失函数简洁地写作

<!--en:767b83e5-->
只要 $\mathbf{X}^\top\mathbf{X}$ 可逆（当且仅当 $\mathbf{X}$ 的各列线性无关时成立，这要求 $n \geq d$），我们无需任何求导，仅凭纯代数配方就能找到它的全局最小值。定义 $\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$，满足 $\mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}} = \mathbf{X}^\top\mathbf{y}$。在范数内部同时加上和减去 $\mathbf{X}\hat{\mathbf{w}}$ 并展开平方，得到

<!--en:3ea1556e-->
观察末尾的交叉项：

<!--en:9d1e0b82-->
它对*每一个* $\mathbf{w}$ 都恒等于零。剩下的只是两个非负平方范数之和。第一项 $\|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\|_2^2$ 完全不依赖 $\mathbf{w}$；第二项 $\|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2$ 当且仅当 $\mathbf{w} = \hat{\mathbf{w}}$ 时为零（因为 $\mathbf{X}$ 列满秩）。因此 $\hat{\mathbf{w}}$ 是唯一的全局极小值点。我们也可以通过微积分令梯度 $\nabla_{\mathbf{w}} L(\mathbf{w}) = -\frac{1}{n}\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w})$ 为零得到同一方程，即经典的*正规方程*：

<!--en:c69aa201-->
当 $\mathbf{X}$ 的各列线性相关时（例如存在冗余特征或 $d > n$），$\mathbf{X}^\top\mathbf{X}$ 奇异：最小二乘极小值点依然存在，但有无穷多个权重向量达到相同的最小损失（见练习 :exref:`ex_linear-regression-singular-design-matrix`）。

<!--en:9b7f0e80-->
在代码中，你几乎永远不应该显式构造 $(\mathbf{X}^\top\mathbf{X})^{-1}$；专用的最小二乘求解器（`lstsq`）采用 QR 或 SVD 分解，在相近开销下数值稳定性高得多。下面我们在 :numref:`sec_calculus` 的三点直线模型上验证正规方程：输入为 $0, 1, 2$、标签为 $1, 1, 0$、增广行为 $(1, \textrm{input})$，从而 $\hat{\mathbf{w}} = (w_1, w_2)^\top = (7/6, -1/2)^\top$ 中截距在前、斜率在后。我们同时检验残差向量 $\mathbf{r} = \mathbf{X}\hat{\mathbf{w}} - \mathbf{y} = (1/6, -1/3, 1/6)^\top$ 在 `float32` 精度内满足 $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$：

<!--en:0e7c244a-->
### 作为投影的最小二乘

<!--en:73ad7360-->
为何这组方程被称为*正规*（*法向*）方程？交叉项消失后的恒等关系 :eqref:`eq_linreg-pythagoras` 字面上就是 $\mathbb{R}^n$ 中的勾股定理（:numref:`fig_linreg_projection`）。当 $\mathbf{w}$ 遍历 $\mathbb{R}^d$ 时，所有可能的预测向量 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ 扫过 $\mathbb{R}^n$ 中的一个 $d$ 维子空间——即 $\mathbf{X}$ 的列空间（张成空间）。通常观测标签向量 $\mathbf{y} \in \mathbb{R}^n$ 并不落在该子空间内，因为 $d$ 个特征列的任意线性组合都无法精确复现全部 $n$ 个含噪观测。

<!--en:86d49cf6-->
![$\mathbb{R}^n$ 中作为正交投影的最小二乘。$\mathbf{X}$ 的列空间包含所有预测向量 $\mathbf{X}\mathbf{w}$；距 $\mathbf{y}$ 最近的点是正交投影 $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$，其残差 $\mathbf{y} - \hat{\mathbf{y}}$ 垂直（法向）于 $\mathbf{X}$ 的每一列。](../img/mdl-linreg-projection.svg)

<!--en:d6457e04-->
最小化 $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2$ 意味着在 $\mathbf{X}$ 的列空间中寻找与 $\mathbf{y}$ 欧几里得距离最近的点 $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$。由初等几何可知，平坦子空间中距给定点最近的点正是 $\mathbf{y}$ 到该子空间的*正交投影*：唯一使其差向量 $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ 垂直（*法向*）于 $\mathbf{X}$ 每一列的点。要求 $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ 与 $\mathbf{X}$ 的所有列正交，写作 $\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) = \mathbf{0}$，这正是正规方程。

<!--en:f52725f6-->
### 小批量随机梯度下降

<!--en:0732eeac-->
既然线性回归有单行解析解，为何不就此止步？两大障碍使闭式解在现代深度学习中行不通：

<!--en:dc824a33-->
1. **计算规模扩展性**：构造 $\mathbf{X}^\top\mathbf{X} \in \mathbb{R}^{d \times d}$ 需要 $O(nd^2)$ 次运算，求解 $d \times d$ 线性方程组需要 $O(d^3)$ 次运算。当数据集有数百万样本、模型有数百万乃至数十亿参数时，存储或求逆一个 $d \times d$ 矩阵根本无从谈起。

<!--en:8908cc97-->
2. **非线性**：一旦将平方损失替换为其他目标函数（如 :numref:`chap_classification` 中的交叉熵）或堆叠非线性隐藏层（:numref:`chap_perceptrons`），闭式解便彻底不复存在。

<!--en:e7daf21a-->
因此，我们几乎总是使用*梯度下降*及其随机变体迭代训练深度学习模型。回想 :numref:`sec_calculus`，梯度 $\nabla L(\mathbf{w}, b)$ 指向损失最速上升的方向。朝*相反*方向迈步即可降低损失，但计算全量梯度 $\nabla L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^n \nabla l^{(i)}(\mathbf{w}, b)$ 仅仅为了更新一步参数就必须遍历全部 $n$ 个训练样本。当 $n = 10^7$ 时，全批量梯度下降慢如蜗牛且在统计上极其浪费，因为随机抽取 100 个样本算出的平均梯度就已经是 1,000 万个样本平均梯度的可用估计——估计精度取决于抽样大小，而非所抽取自的数据集总规模。

<!--en:78262fff-->
*小批量随机梯度下降*（小批量 SGD）正是利用了这种统计冗余。在每一步 $t$，我们随机抽取一个包含 $|\mathcal{B}|$ 个样本的小规模*小批量* $\mathcal{B}_t \subset \{1, \ldots, n\}$，仅在 $\mathcal{B}_t$ 上对损失梯度取平均，并以正的*学习率*（步长）$\eta > 0$ 更新参数：

<!--en:b6a9571e-->
由于 $\mathcal{B}_t$ 是从训练集中均匀采样的，小批量梯度是真实全批量梯度的*无偏估计量*，其标准误按 $1/\sqrt{|\mathcal{B}|}$ 衰减。对于采用平方损失 :eqref:`eq_mse` 的线性回归，对 $l^{(i)} = \frac{1}{2}(\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)})^2$ 显式求导即可得到更新规则

<!--en:c4521f1e-->
仔细看每一项的作用：标量 $\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)}$ 是样本 $i$ 上的有符号预测误差。如果模型预测偏高（$\hat{y}^{(i)} > y^{(i)}$），更新步会从 $\mathbf{w}$ 中减去 $\mathbf{x}^{(i)}$ 的某一倍数并将 $b$ 向下微调，把下一次预测拉近 $y^{(i)}$。同时注意一个概念区分：$\mathbf{w}$ 和 $b$ 是由优化算法学得的*模型参数*，而小批量大小 $|\mathcal{B}|$ 与学习率 $\eta$ 则是训练开始前设定的*超参数*（在留出验证集上调节，详见 :numref:`sec_generalization_basics`）。

<!--en:8d67b747-->
### 梯度噪声与学习率

<!--en:949f19e0-->
小批量 SGD 的优化轨迹与全批量梯度下降有何不同？考察经验损失 $L(\mathbf{w})$ 围绕最小二乘解 $\hat{\mathbf{w}}$ 的等值线（:numref:`fig_linreg_gd_sgd`）。全批量梯度下降每步在全部 $n$ 个样本上计算 $L$ 的梯度，只要 $\eta$ 不至于大到过冲发散，就会沿着椭圆等值线平稳步入最小值点 $\hat{\mathbf{w}}$。

<!--en:3dcf5ae0-->
小批量 SGD 走的则是另一条路。即便到达全局最小值 $\hat{\mathbf{w}}$（此时全部 $n$ 个样本的平均梯度为零），单个含噪样本仍然具有非零残差 $\hat{y}^{(i)} - y^{(i)} \neq 0$。随机小批量 $\mathcal{B}_t$ 的逐样本梯度几乎不可能恰好相互抵消为零。因此，在恒定学习率 $\eta$ 下，小批量 SGD 会迅速下降到 $\hat{\mathbf{w}}$ 附近的小邻域，随后在一个围绕 $\hat{\mathbf{w}}$ 的*噪声球*内永续波动，该噪声球的平方半径正比于 $\eta / |\mathcal{B}|$。

<!--en:2656cc7a-->
![全批量梯度下降（黑色）每步遍历全部 $n$ 个样本，沿 $L$ 的梯度平稳走向最小值 $\hat{\mathbf{w}}$。小批量 SGD（彩色）利用含噪梯度估计每遍执行 $n/|\mathcal{B}|$ 次廉价更新，迅速落入 $\hat{\mathbf{w}}$ 附近的小噪声球；将学习率缩小为四分之一（右图）会收缩该噪声球。](../img/mdl-linreg-gd-sgd.svg)

<!--en:d36fbf7d-->
将 $\eta$ 减半或将 $|\mathcal{B}|$ 翻倍都会收缩这一终态噪声球，而在训练过程中让 $\eta \to 0$ 衰减则能使迭代点最终落定于 $\hat{\mathbf{w}}$（:numref:`chap_optimization`）。不过在实践中，把训练损失优化到小数点后十位几乎没有意义：我们的终极目标是在*未见*数据上取得低误差，而且 $\hat{\mathbf{w}}$ 本身与真实总体参数之间就存在 $1/\sqrt{n}$ 量级的统计估计误差，因此落在该统计不确定性范围内的微小优化抖动对泛化毫无损益。

<!--en:8723eb32-->
### 向量化加速

<!--en:98621d3d-->
在实现小批量更新 :eqref:`eq_linreg_batch_update` 时，绝不要在 Python 中逐个遍历 $i \in \mathcal{B}_t$ 的样本。相反，我们应当*向量化*计算，将整个小批量的前向传播与梯度更新步表达为数组和矩阵运算，交由在 SIMD 向量单元或 GPU 核心上并行执行的 C++/CUDA 库完成。

<!--en:f02b9c5e-->
为了亲眼见证差距，我们来做一次基准测试，用权重 $\mathbf{w} = (2, -3.4)^\top$ 和偏置 $b = 4.2$ 预测 $n = 1{,}000$ 个样本的标签：先在 Python `for` 循环中每次预测一个样本，再用单次矩阵乘法 `X @ w + b` 一次性预测全部 $1{,}000$ 个样本：

<!--en:8ba88358-->
我们的计时辅助函数 `seconds` 会先执行一次预热调用（以吸收一次性初始化与 JIT 编译开销），并在停止计时前调用 `wait`，因为 GPU 与加速器框架以异步方式派发运算，硬件仍在计算时控制权可能已返回 Python。

<!--en:30075075-->
尽管两种路径执行了完全相同的算术运算，用单次向量化调用算出全部 $1{,}000$ 个预测值要快上数百倍。循环在每个样本上都要支付 Python 解释器开销与内核启动延迟，而矩阵乘法只支付一次开销，便将整个批量交给单一编译好的线性代数例程。贯穿全书，在小批量上做向量化——将 $n$ 个内积 $\mathbf{w}^\top\mathbf{x}^{(i)}$ 化为一次矩阵–向量积 $\mathbf{X}\mathbf{w}$——是编写高效深度学习代码最重要的习惯。

<!--en:928a6b07-->
## 平方损失与高斯噪声

<!--en:5060e633-->
到目前为止，我们从几何直观与求导便利的角度引入了平方误差损失 $\frac{1}{2}(\hat{y} - y)^2$。现在让我们追问高斯提出过的更深层问题：*对数据做出怎样的概率假设，才能使最小化平方误差成为统计意义上的最优选择？*

<!--en:72bae4b6-->
### 正态分布

<!--en:e56cf8da-->
回顾均值为 $\mu$、方差为 $\sigma^2$（标准差为 $\sigma$）的正态分布（高斯分布），其概率密度为

<!--en:2630cf8a-->
这一密度呈现以 $\mu$ 为中心的对称钟形曲线，宽度由标准差 $\sigma$ 决定（约 68% 的概率落在均值两侧 $\sigma$ 范围内，约 95% 落在 $2\sigma$ 范围内）。由于*平方*偏差 $(x - \mu)^2$ 出现在负指数中，极端偏离的概率微乎其微：偏离均值 $5\sigma$ 处的密度仅为峰值的 $e^{-12.5} \approx 4 \times 10^{-6}$。我们用 $\epsilon \sim \mathcal{N}(\mu, \sigma^2)$ 表示服从正态分布的随机变量。由于大量微小独立扰动之和趋近于正态分布（:numref:`subsec_mdl-gaussian-clt`），高斯分布自然成为性质良好的测量噪声的默认模型。

<!--en:0bcbd8c4-->
形式化地，带加性高斯噪声的线性回归假定每个观测标签等于线性信号加上一个独立的正态噪声项：

<!--en:2fefe4bb-->
在此模型下，条件均值 $\mathbb{E}[y \mid \mathbf{x}]$ 恰好就是 $\mathbf{w}^\top \mathbf{x} + b$（与 :numref:`subsec_linear_model` 一致），且在每个输入 $\mathbf{x}$ 处，标签均以相同的噪声尺度 $\sigma$ 对称散落在直线周围（:numref:`fig_linreg_gaussian_noise`）。

<!--en:2201da38-->
![高斯噪声模型。对每个输入 $x$，标签 $y$ 都从以直线 $wx + b$ 为中心、宽度处处相同的正态密度 $p(y \mid x)$ 中采样。](../img/mdl-linreg-gaussian-noise.svg)

<!--en:73a5f16e-->
### 最大似然

<!--en:bde000ad-->
在这一加性高斯噪声模型下，给定特征 $\mathbf{x}$，观测标签 $y$ 的条件分布是均值为 $\mathbf{w}^\top\mathbf{x} + b$、方差为 $\sigma^2$ 的正态分布：

<!--en:9e960224-->
依据*最大似然*原则，我们应当选择 $(\mathbf{w}, b)$ 来最大化在给定 $\{\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}\}$ 时观测到整个数据集 $\{y^{(1)}, \ldots, y^{(n)}\}$ 的条件概率密度。假定各样本独立抽样，数据集的似然分解为乘积 $\prod_{i=1}^n P(y^{(i)} \mid \mathbf{x}^{(i)})$。最大化一个正乘积等价于最小化其负对数，即*负对数似然*：

<!--en:075e341c-->
仔细看等号右侧的两项。第一项 $\frac{n}{2}\log(2\pi\sigma^2)$ 完全不依赖 $\mathbf{w}$ 或 $b$；第二项恰好是 $\frac{n}{\sigma^2} L(\mathbf{w}, b)$，即我们的均方误差损失乘以正常数 $n/\sigma^2$。因此，在独立同方差高斯噪声下，无论 $\sigma^2$ 取何值，最小化平方误差损失都精确给出 $(\mathbf{w}, b)$ 的*最大似然估计量*。

<!--en:994708f3-->
### 根据噪声模型选择损失函数

<!--en:d0a5fce2-->
当噪声*并非*高斯分布时，平方损失会学到什么？答案根本无需依赖似然。固定一个输入 $\mathbf{x}$，考虑哪一个单一数值 $c$ 使期望平方误差 $\mathbb{E}[(y - c)^2 \mid \mathbf{x}]$ 最小。令导数 $2(c - \mathbb{E}[y \mid \mathbf{x}])$ 为零即可得到条件均值 $c = \mathbb{E}[y \mid \mathbf{x}]$，这对任意具有有限方差的噪声分布都成立。而使期望绝对误差 $\mathbb{E}[|y - c| \mid \mathbf{x}]$ 最小的则是条件*中位数*。若将其倾斜，使每单位低估代价为 $q$、每单位高估代价为 $1 - q$，则极小值点变为 $q$-分位数；常常需要预测 90% 需求水平而非均值的预测从业者称其为*弹球损失*。:numref:`subsec_linear-regression-loss-function` 中那个被篡改的标签正体现了这一差异：均值会被一个极大值拖着跑，而中位数则无动于衷。因此，无论真实噪声究竟是什么，选择损失函数本质上就是在选择模型要预测 $y$ 的哪一个统计量。

<!--en:5c0b6ed5-->
最大似然这一联系进一步提供了一套系统化方法，让我们在高斯噪声*并非*现实恰当模型时能够按原则设计损失函数（:numref:`fig_linreg-loss-menu`）：

<!--en:0f1fd16e-->
| 输出类型 | 噪声模型 | 损失函数（负对数似然） | 所预测的统计量 |

<!--en:63c4f684-->
| 实数值，性质良好的噪声 | 高斯分布 | 平方误差（本节） | $y$ 的均值 |

<!--en:bb73e177-->
| 实数值，含离群点或重尾 | 拉普拉斯分布 | 绝对误差（练习 :exref:`ex_linear-regression-laplace-noise`） | $y$ 的中位数 |

<!--en:58dcb058-->
| 正数，乘性波动（如价格） | $\log y$ 上的高斯分布 | $\log y$ 上的平方误差（练习 :exref:`ex_linear-regression-beyond-gaussian-noise`） | $\log y$ 的均值 |

<!--en:8dde0231-->
| 计数（销量、到达人数） | 泊松分布 | $\nu(\mathbf{x}) - y \log \nu(\mathbf{x})$（练习 :exref:`ex_linear-regression-counting-apples`） | $y$ 的均值 |

<!--en:0c768553-->
- **重尾离群点（拉普拉斯噪声 $\rightarrow$ $\ell_1$ 损失）**：若偶发的损坏测量产生极端离群点，$(\hat{y} - y)^2$ 的二次增长会让单个坏点把拟合直线大幅拉偏。改用具有更重指数尾部的拉普拉斯分布 $p(\epsilon) = \frac{1}{2\tau}\exp(-|\epsilon|/\tau)$ 对噪声建模，负对数似然便化为*绝对误差*（$\ell_1$）损失 $|\hat{y} - y|$（见练习 :exref:`ex_linear-regression-laplace-noise`），无论离群点偏离多远，其梯度大小恒为 $\pm 1$。

<!--en:e2e5578b-->
- **兼顾平滑极小值与离群点稳健性（Huber 损失）**：由于 $|\hat{y} - y|$ 在零点处有尖角，导数在 $-1$ 与 $+1$ 之间跳变，从业者常使用 *Huber 损失*，将小残差（$|\hat{y} - y| \leq \delta$）处的二次碗与大残差（$|\hat{y} - y| > \delta$）处的线性斜坡拼接在一起。

<!--en:dc8379fd-->
- **计数数据（泊松噪声）**：当目标 $y \in \{0, 1, 2, \ldots\}$ 为离散计数（如每日到店顾客数）时，泊松似然导出其专属的凸负对数似然（见练习 :exref:`ex_linear-regression-counting-apples`）。

<!--en:76fe0f6d-->
![三种回归损失函数（右图）以及前两者在最大似然下对应的噪声密度 $p(\epsilon) \propto \exp(-l(\epsilon))$（左图）：平方误差（高斯分布）与绝对误差（拉普拉斯分布），以及介于两者之间的 Huber 损失。对数坐标插图展示了更重的拉普拉斯尾部。](../img/mdl-linreg-loss-menu.svg)

<!--en:f32be0ae-->
## 作为神经网络的线性回归

<!--en:795cd6b5-->
为了将线性回归与后续章节的深度架构联系起来，我们可以将其画成单层神经网络（:numref:`fig_single_neuron`）。图中输入特征 $x_1, \ldots, x_d$ 作为*输入层*的节点，各自通过突触权重 $w_1, \ldots, w_d$ 连接到*输出层*的单个计算单元 $o_1$；该单元对加权输入求和、加上偏置 $b$ 并输出 $\hat{y} = o_1$。

<!--en:886e9ec2-->
![线性回归是一个单层神经网络（单个人工神经元）。](../img/singleneuron.svg)

<!--en:a61d2166-->
按照惯例，我们只计算包含可调参数的层，因此线性回归是*单层*网络。由于每个输入特征都连接到输出节点，这一层称为*全连接层*（或*稠密层*）。大脑皮层中的单个神经元同样整合来自树突上数千个突触的加权信号，这一类比启发了 McCulloch 和 Pitts 等早期先驱 :cite:`McCulloch.Pitts.1943`；不过本书的重点始终是将这类网络层组合成深度网络的数学原理与工程实践。

<!--en:30ac03ff-->
## 小结

<!--en:e0306239-->
线性回归通过特征的仿射组合 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ 预测连续目标，并以均方误差 $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ 度量拟合误差。从几何上看，闭式正规方程 $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ 将 $\mathbf{y}$ 正交投影到 $\mathbf{X}$ 的列空间，但构造并求解该 $d \times d$ 方程组需要 $O(nd^2 + d^3)$ 次运算，且无法推广到非线性网络。小批量随机梯度下降则改用向量化矩阵运算在小型随机批量 $\mathcal{B}_t$ 上更新参数，以每步 $O(|\mathcal{B}|d)$ 的计算量迅速下降到最优点附近的一个小噪声球内。从统计上看，最小化平方误差等价于加性高斯噪声下的最大似然估计；将高斯模型替换为重尾或离散分布，即可导出绝对误差和泊松负对数似然等替代损失函数。

<!--en:2294243a-->
## 练习

<!--en:f495c64b-->
1. **截距与中心化**。为每个输入附加常数特征 $1$，可以将仿射模型 $\mathbf{w}^\top \mathbf{x} + b$ 转化为关于 $(\mathbf{x}, 1)$ 的线性模型。对数据进行中心化则以另一种方式消去偏置。令 $\bar{\mathbf{x}}$ 和 $\bar{y}$ 分别为训练集上特征与标签的平均值。
    1. 证明平方损失的每一个极小值点 $(\hat{\mathbf{w}}, \hat{b})$ 都满足 $\hat{b} = \bar{y} - \hat{\mathbf{w}}^\top \bar{\mathbf{x}}$，并由此得出带偏置的最小二乘拟合其误差 $\hat{y}^{(i)} - y^{(i)}$ 之和为零。
    1. 证明 $\hat{\mathbf{w}}$ 正是对中心化数据 $(\mathbf{x}^{(i)} - \bar{\mathbf{x}},\, y^{(i)} - \bar{y})$ 所作的无偏置最小二乘拟合。
   :exlabel:`ex_linear-regression-centering`

<!--en:9959b933-->
1. **拉普拉斯噪声**。假设加性噪声 $\epsilon$ 服从尺度为 $1$ 的拉普拉斯分布（见 :numref:`sec_mdl-distributions`），即 $p(\epsilon) = \frac{1}{2} \exp(-|\epsilon|)$。
    1. 写出该模型下数据的负对数似然 $-\log p(\mathbf y \mid \mathbf X)$。
    1. 判断是否存在闭式解。
    1. 参照 :eqref:`eq_linreg_batch_update` 的形式写出该损失下 $(\mathbf{w}, b)$ 的小批量随机梯度下降更新公式：在 $|\cdot|$ 不可导的零点处取 $0$，其余位置取斜率 $\operatorname{sign}(\cdot) = \pm 1$（这种替代量称为*次梯度*）。比较在此损失与平方损失下，每个样本的贡献大小如何依赖于其误差。
    1. [code] 将该更新公式应用于 :numref:`subsec_linear-regression-loss-function` 中含损坏标签的数据，拟合过原点的直线：每步使用完整数据集，学习率取 0.002，从 $w = 0$ 出发迭代 2,000 步。绝对误差的精确极小值点为 $w = 2$。迭代最终停在何处？解释为何迭代没有落定在极小值点，并提出修复方案。
   :exlabel:`ex_linear-regression-laplace-noise`

<!--en:d43e1c94-->
1. **超越高斯噪声**。假设你使用回归来估算房价或股票价格。
    1. 直接将价格建模为 $y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$，其中 $\epsilon \sim \mathcal{N}(0, \sigma^2)$，取 $\sigma = 100{,}000$ 美元。对于预测价格为 $50{,}000$ 美元的房屋，计算该模型赋予负价格的概率。解释为何不存在单一的 $\sigma$ 能同时适用于这套房屋和预测价格为 $5{,}000{,}000$ 美元的房屋。
    1. 现在改为对价格的对数做回归：$\log \textrm{price} = \mathbf{w}^\top \mathbf{x} + b + \epsilon$，此时 $\epsilon \sim \mathcal{N}(0, \sigma^2)$ 作用于对数尺度。计算价格的条件均值与标准差，并证明两者之比与 $\mathbf{x}$ 无关。判断 $\exp(\mathbf{w}^\top \mathbf{x} + b)$ 是否是价格的无偏预测。同样的建模选择也构成了期权定价的 Black–Scholes 模型的基础 :cite:`Black.Scholes.1973`。
   :exlabel:`ex_linear-regression-beyond-gaussian-noise`

<!--en:dcaedd89-->
1. **苹果销量计数**。假设我们希望用回归预测杂货店售出的苹果*数量*。
    1. 指出对这类目标使用高斯加性噪声模型存在的问题。
    1. [泊松分布](https://en.wikipedia.org/wiki/Poisson_distribution)用于对计数建模，其形式为 $p(k \mid \nu) = \nu^k e^{-\nu}/k!$，其中 $\nu > 0$ 为速率，$k \in \{0, 1, 2, \ldots\}$ 为观测计数。证明 $\mathbb{E}[k] = \nu$。
    1. 推导速率 $\nu(\mathbf{x})$ 依赖于特征时计数 $k$ 的负对数似然（舍去与参数无关的项），并与 :numref:`subsec_linreg-loss-menu` 中的表格核对。
    1. 比较参数化方式 $\nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ 与 $\log \nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$。分别判断两者是否对所有输入和参数都保证 $\nu(\mathbf{x}) > 0$，并说明这对第（c）部分损失函数的影响。写出第二种参数化下该损失关于 $(\mathbf{w}, b)$ 的表达式。
   :exlabel:`ex_linear-regression-counting-apples`

<!--en:6eb7459c-->
1. [code] **噪声球的尺寸**。生成 $n = 1{,}000$ 个包含两个服从 $\mathcal{N}(0, 1)$ 特征的样本，标签为 $y = \mathbf{x}^\top \mathbf{w}^* + \epsilon$（其中 $\mathbf{w}^* = (2, -3.4)$、$\epsilon \sim \mathcal{N}(0, 1)$），并用 `lstsq` 求出最小二乘解 $\hat{\mathbf{w}}$。
    1. 从 $\hat{\mathbf{w}}$ 出发，使用小批量大小 10、学习率 $\eta = 0.1$ 运行 20,000 步无偏置小批量 SGD，估计迭代点到 $\hat{\mathbf{w}}$ 的均方距离 $\mathbb{E}\|\mathbf{w} - \hat{\mathbf{w}}\|^2$。
    1. 对 $\eta \in \{0.05, 0.025\}$ 以及小批量大小 20 和 40 重复上述实验，验证均方距离大致正比于 $\eta / |\mathcal{B}|$。
    1. 为何该距离不依赖于 $\hat{\mathbf{w}}$ 离 $\mathbf{w}^*$ 有多远？如果标签完全没有噪声，结果会如何改变？

<!--en:fbf14b38-->
1. **奇异设计矩阵**。● 列满秩保证了最小二乘极小值点的唯一性。现改为假设 $\mathbf{X}^\top \mathbf{X}$ 奇异。
    1. 证明 $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2$ 的极小值点依然存在，并刻画所有极小值点的集合。
    1. 写出奇异值分解 $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$，其中 $\mathbf{U}$ 和 $\mathbf{V}$ 为正交矩阵，$\boldsymbol{\Sigma}$ 为含非负奇异值的长方对角矩阵。摩尔-彭罗斯伪逆定义为

       $$\mathbf{X}^{\dagger} = \mathbf{V}\boldsymbol{\Sigma}^{\dagger}\mathbf{U}^\top,$$

       其中 $\boldsymbol{\Sigma}^{\dagger}$ 将 $\boldsymbol{\Sigma}$ 转置并对其非零元素取倒数。证明 $\mathbf{X}^{\dagger}\mathbf{y}$ 是第（a）部分集合中范数最小的极小值点。
    1. 从 $\mathbf{w} = \mathbf{0}$ 出发，梯度下降会收敛到哪一个极小值点？说明小批量随机梯度下降的答案是否会改变。
   :exlabel:`ex_linear-regression-singular-design-matrix`

<!--en:d3b799d2-->
[讨论](https://d2l.discourse.group/t/40)

<!--en:d23194e9-->
[讨论](https://d2l.discourse.group/t/258)

<!--en:6b5d1ed8-->
[讨论](https://d2l.discourse.group/t/259)

<!--en:6a82bf78-->
[讨论](https://d2l.discourse.group/t/17973)

<!--en:c362f1f2-->
线性回归：理论、几何与随机优化<br>
**仿射模型 · 平方损失 · 正规方程 · 正交投影 · 小批量 SGD · 高斯最大似然估计**

<!--en:a4930c50-->
::: {.slide title="根据特征预测连续数值"}

<!--en:c6ba802c-->
[动机与问题形式化]{.kicker}

<!--en:6a260407-->
回归根据观测到的协变量预测连续数值目标：

<!--en:9c582b5e-->
- **具体任务**：根据包含 $n$ 条历史成交记录的训练集 $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$，估算一套房屋（面积 $150\text{ m}^2$、房龄 $20\text{ years}$）的售价 $y \in \mathbb{R}$。

<!--en:1c298496-->
- **特征与标签**：每个样本 $i$ 由特征向量 $\mathbf{x}^{(i)} = (x_1^{(i)}, \ldots, x_d^{(i)})^\top \in \mathbb{R}^d$ 和观测标量目标 $y^{(i)} \in \mathbb{R}$ 描述。

<!--en:74986b90-->
- **核心假设**：平均而言，目标随特征的仿射组合变化，并叠加未建模的测量噪声。

<!--en:b375a749-->
用平面拟合历史成交记录，即可得到一套闭式定价规则，立即泛化到任意未见房屋 $\mathbf{x}$。

<!--en:1eb82e9e-->
::: {.slide title="仿射模型：权重与偏置"}

<!--en:9a30ca2b-->
[模型类]{.kicker}

<!--en:20d43693-->
- **边际斜率（$\mathbf{w} \in \mathbb{R}^d$）**：取 $w_{\textrm{area}} = 3{,}000\text{ \$/m}^2$ 与 $w_{\textrm{age}} = -1{,}000\text{ \$/yr}$，面积每多一平方米加价 $\$3{,}000$，房龄每多一年减价 $\$1{,}000$。

<!--en:b367a0e9-->
- **截距 / 偏置（$b \in \mathbb{R}$）**：取 $b = \$50{,}000$ 时，我们这套 $150\text{ m}^2$、房龄 $20$ 年的房屋定价为 $\$480{,}000$；保留 $b$ 使拟合超平面不必受限于原点 $\mathbf{x} = \mathbf{0}$。

<!--en:3ad7d4ac-->
::: {.slide title="用设计矩阵在数据集上向量化"}

<!--en:a276c29b-->
[矩阵形式]{.kicker}

<!--en:f6d5945c-->
- **形状对齐**：设计矩阵 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 乘以列向量 $\mathbf{w} \in \mathbb{R}^{d \times 1}$ 得到形状为 $(n, 1)$ 的 $\mathbf{X}\mathbf{w}$，再通过广播将 $b$ 加到全部 $n$ 行上。

<!--en:835ae5b7-->
- **吸收偏置**：连结一列全 1 向量构成 $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$，即可将仿射映射化简为单次矩阵乘法 $\tilde{\mathbf{X}}\tilde{\mathbf{w}}$。

<!--en:1f79084f-->
::: {.slide title="平方误差损失函数"}

<!--en:39883335-->
[度量拟合误差]{.kicker}

<!--en:6fec90e6-->
我们对训练集上所有垂直残差平方的一半取平均，以量化预测值 $\hat{y}^{(i)}$ 与观测目标 $y^{(i)}$ 的贴合程度：

<!--en:9373ca6a-->
- **残差（$r^{(i)} = \hat{y}^{(i)} - y^{(i)}$）**：直线上预测点与观测数据点之间的有向垂直差距。

<!--en:33aba9b8-->
- **为何乘以系数 $1/2$**：纯属代数便利——恰好抵消求导时落下的系数 $2$，不改变 $\operatorname{argmin}_{\mathbf{w}, b} L(\mathbf{w}, b)$。

<!--en:9c1433cd-->
- **为何除以 $n$**：按样本量规范化使损失及梯度的数值大小在数据集规模变化时保持不变。

<!--en:07265484-->
::: {.slide title="陷阱：平方损失对离群点的敏感性"}

<!--en:d1e48a27-->
[统计失效模式]{.kicker}

<!--en:5d02493e-->
- **二次拉力对比单位投票**：篡改单个标签为 $10{,}000$ 会把最小二乘斜率从 $2.00$ 拉偏至 $22.88$，而平均绝对误差（$\frac{1}{n}\sum_i |\hat{y}^{(i)} - y^{(i)}|$）将每个离群点的次梯度限制在 $\pm 1$ 以内，稳稳守住 $w = 2.00$。

<!--en:426b58f6-->
::: {.slide title="闭式解：正规方程"}

<!--en:22c3b826-->
[解析优化]{.kicker}

<!--en:dd62b50a-->
在增广记号 $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$ 下，经验损失是一个凸二次碗函数 $L(\tilde{\mathbf{w}}) = \frac{1}{2n}\|\tilde{\mathbf{X}}\tilde{\mathbf{w}} - \mathbf{y}\|_2^2$：

<!--en:73692f61-->
- **勾股分解**：对任意候选 $\tilde{\mathbf{w}}$，围绕解 $\hat{\tilde{\mathbf{w}}}$ 展开 $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ 得到 $\|\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}\|_2^2 + \|\tilde{\mathbf{X}}(\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}})\|_2^2$，因为交叉项 $(\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}})^\top\tilde{\mathbf{X}}$ 恒为零。

<!--en:97280049-->
- **唯一性条件**：当 $\tilde{\mathbf{X}}$ 的 $d + 1$ 列线性无关（要求 $n \geq d + 1$）时，格拉姆矩阵 $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ 严格正定，解 $\hat{\tilde{\mathbf{w}}} = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}$ 唯一。

<!--en:e1970266-->
- **共线性（$d > n$ 或重复特征）**：当 $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ 奇异时，有无穷多个权重向量达到完全相同的最小损失；`lstsq` 通过 QR 或 SVD 返回最小范数解 $\tilde{\mathbf{X}}^\dagger \mathbf{y}$。

<!--en:dd979125-->
::: {.slide title="实例演示与矩阵求逆的数值陷阱"}

<!--en:caa0b322-->
[代码中的正规方程]{.kicker}

<!--en:1e14db6d-->
- **为何绝不显式计算 `inv(X.T @ X)`**：相乘构造 $\mathbf{X}^\top\mathbf{X}$ 会使条件数平方（$\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$）；专用求解器（`lstsq`）直接通过 QR 或 SVD 分解 $\mathbf{X}$，开销为 $O(nd^2)$ 次浮点运算。

<!--en:b703ae1b-->
::: {.slide title="几何视角：作为正交投影的最小二乘"}

<!--en:8117e0d0-->
[为何称为“正规”方程]{.kicker}

<!--en:edbc804a-->
在观测空间 $\mathbb{R}^n$ 中，变化 $\tilde{\mathbf{w}} \in \mathbb{R}^{d+1}$ 扫出一个 $(d+1)$ 维平坦子空间——即列空间 $\operatorname{col}(\tilde{\mathbf{X}})$：

<!--en:2e76abe9-->
- **子空间中最近的点**：含噪向量 $\mathbf{y} \in \mathbb{R}^n$ 几乎从不落在 $\operatorname{col}(\tilde{\mathbf{X}})$ 中；最小化 $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ 找到最近点 $\hat{\mathbf{y}} = \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}$。

<!--en:29dceb9a-->
- **残差的正交性**：从 $\mathbf{y}$ 到子空间的最短线段垂直（*法向*）于该子空间，因此 $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$ 满足：
  $$\tilde{\mathbf{X}}^\top \mathbf{r} = \mathbf{0}$$

<!--en:fa193c3d-->
- **零和残差**：由于偏置列 $\mathbf{1}$ 位于 $\operatorname{col}(\tilde{\mathbf{X}})$ 中，带截距的每一次最小二乘拟合都满足 $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$。

<!--en:1037f102-->
::: {.slide title="为何深度学习改用小批量 SGD"}

<!--en:433872aa-->
[从闭式解到迭代优化]{.kicker}

<!--en:92d06aa5-->
- **参数量的立方开销（$O(nd^2 + d^3)$）**：当 $d = 10^8$ 个参数时，仅存储 $d \times d$ 格拉姆矩阵就需要 $40\text{ petabytes}$ 内存。

<!--en:74092151-->
- **数据集冗余（$n \gg |\mathcal{B}|$）**：全批量 GD 移动一步前需读完所有 $n = 10^7$ 个样本，而随机抽取 $|\mathcal{B}| = 64$ 个样本就已指向几乎相同的下降方向。

<!--en:75bff399-->
- **无解析解的深度模型**：交叉熵与非线性隐藏层根本不存在闭式正规方程。

<!--en:ec5f0e38-->
::: {.slide title="小批量随机梯度下降机制"}

<!--en:f067ead7-->
[主力更新规则]{.kicker}

<!--en:e9cb879b-->
- **误差驱动修正**：每个样本 $i \in \mathcal{B}_t$ 按与其残差 $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$ 成比例的幅度沿 $-\mathbf{x}^{(i)}$ 拉动 $\mathbf{w}$。

<!--en:92995534-->
- **无偏估计量**：均匀采样保证 $\mathbb{E}[\nabla L_{\mathcal{B}_t}] = \nabla L$ 且标准误 $\propto 1/\sqrt{|\mathcal{B}|}$；$(\mathbf{w}, b)$ 是学得的*参数*，而 $(\eta, |\mathcal{B}|)$ 是*超参数*。

<!--en:aca87dd4-->
::: {.slide title="梯度噪声球与学习率缩放"}

<!--en:ae9d4454-->
[随机动力学]{.kicker}

<!--en:a0b4445f-->
即便在全批量梯度 $\nabla L(\hat{\mathbf{w}}) = \mathbf{0}$ 的精确经验极小值点 $\hat{\mathbf{w}}$ 处，单个含噪样本的残差依然非零（$r^{(i)} \neq 0$）：

<!--en:36fdc64a-->
- **全批量 GD（黑色）**：每步在全部 $n$ 个样本上算精确梯度，沿椭圆等值线平稳进入 $\hat{\mathbf{w}}$。

<!--en:bb83bc42-->
- **小批量 SGD（彩色）**：每轮以 $n / |\mathcal{B}|$ 次廉价步迅速下降，随后在围绕 $\hat{\mathbf{w}}$ 的终态**噪声球**内持续波动：
  $$\mathbb{E}\bigl[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2\bigr] \propto \frac{\eta\,\sigma^2}{|\mathcal{B}|}$$

<!--en:2f1571a1-->
- **控制半径**：将 $\eta$ 缩至四分之一（右图）或将 $|\mathcal{B}|$ 增至四倍可使噪声球半径减半；令 $\eta_t \to 0$ 衰减即可收敛到 $\hat{\mathbf{w}}$。

<!--en:93fa4585-->
::: {.slide title="向量化：Python 循环对比矩阵内核"}

<!--en:4a0103de-->
[系统性能]{.kicker}

<!--en:8e9180bf-->
- **消除派发开销**：Python 循环支付 1,000 次解释器与内核启动延迟，而 `X @ w + b` 仅启动一次编译好的 BLAS/GPU 内核（计时时记得同步异步 GPU 流）。

<!--en:66f50582-->
::: {.slide title="概率基础：高斯噪声模型"}

<!--en:e113601a-->
[为何选用平方误差？]{.kicker}

<!--en:51d21ae0-->
1809 年，高斯追问：何种测量误差 $\epsilon$ 的概率分布会使最小二乘成为最可能的参数估计？

<!--en:4d9e2c78-->
- **加性高斯噪声（$y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$，其中 $\epsilon \sim \mathcal{N}(0, \sigma^2)$）**：
  $$p(y \mid \mathbf{x}; \mathbf{w}, b) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Bigl(-\frac{(y - \mathbf{w}^\top \mathbf{x} - b)^2}{2\sigma^2}\Bigr)$$

<!--en:4425bea4-->
- **同方差正态分布散射**：每个条件密度 $p(y \mid \mathbf{x})$ 都是以回归直线 $\mathbf{w}^\top\mathbf{x} + b$ 为中心、标准差恒为 $\sigma$ 的高斯钟形曲线。

<!--en:4f363537-->
- **轻二次尾部**：由于 $(y - \hat{y})^2$ 位于 $\exp(-\cdot / 2\sigma^2)$ 内部，$5\sigma$ 残差处的密度仅为峰值的 $e^{-12.5} \approx 4 \times 10^{-6}$。

<!--en:0c9d61a6-->
::: {.slide title="高斯最大似然导出最小二乘"}

<!--en:7467c2a2-->
[统计推导]{.kicker}

<!--en:73e52668-->
对于 $n$ 个独立观测 $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$，条件数据集似然分解为 $\prod_{i=1}^n p(y^{(i)} \mid \mathbf{x}^{(i)}; \mathbf{w}, b)$。最大化似然等价于最小化负对数似然（NLL）：

<!--en:707bbd16-->
- **对 $\sigma^2$ 不变**：第一项 $\frac{n}{2}\log(2\pi\sigma^2)$ 是与 $(\mathbf{w}, b)$ 无关的常数。

<!--en:7b598a7e-->
- **精确等价**：第二项正是 $\frac{n}{\sigma^2} L(\mathbf{w}, b)$，即我们的经验平方误差损失乘以正常数 $n / \sigma^2$。

<!--en:6c234556-->
**最大似然损失法则**：在加性同方差高斯噪声下，无论噪声方差 $\sigma^2$ 取何值，最小化平方误差损失都精确给出最大似然估计量 $(\hat{\mathbf{w}}_{\textrm{MLE}}, \hat{b}_{\textrm{MLE}})$。

<!--en:c5f5b271-->
::: {.slide title="从其他噪声分布设计损失函数"}

<!--en:dc6329d9-->
[超越高斯噪声]{.kicker}

<!--en:efe7a1c2-->
替换高斯噪声密度 $p(\epsilon) \propto \exp(-l(\epsilon))$，即可通过 $-\log p(y \mid \mathbf{x})$ 系统地推导出稳健及领域专用的回归损失：

<!--en:c7196f25-->
- **拉普拉斯噪声 $\to$ $\ell_1$ 绝对误差**：重指数尾部 $p(\epsilon) = \frac{1}{2\tau}e^{-|\epsilon|/\tau}$ 导出 $l(\hat{y}, y) = |\hat{y} - y|$，其次梯度 $\operatorname{sign}(\hat{y} - y) \in \{\pm 1\}$ 限制了任意离群点的拉力。

<!--en:33325d51-->
- **Huber 损失（平滑 + 稳健）**：将小残差（$|r| \leq \delta$）处的二次碗 $\frac{1}{2}r^2$ 与大残差（$|r| > \delta$）处的线性斜坡 $\delta(|r| - \delta/2)$ 平滑拼接。

<!--en:094347f1-->
- **泊松计数（$y \in \{0, 1, \ldots\}$）**：对速率建模 $\log \nu(\mathbf{x}) = \mathbf{w}^\top\mathbf{x} + b$ 导出凸负对数似然 $l = \nu(\mathbf{x}) - y\log\nu(\mathbf{x})$。

<!--en:b0e2814e-->
::: {.slide title="作为单层神经网络的线性回归"}

<!--en:5491dcb0-->
[通往深度学习的桥梁]{.kicker}

<!--en:993159c2-->
用神经网络的语言来说，线性回归就是一个单个人工神经元——具有 $d$ 个输入和 $1$ 个线性输出单元的**全连接（稠密）层**：

<!--en:503cf8b6-->
- **输入层（$x_1, \ldots, x_d$）**：保存 $d$ 个原始特征坐标（因不含可调参数，不计入网络层数）。

<!--en:4931dcb8-->
- **突触权重与输出（$o_1$）**：每个输入节点 $x_j$ 以权重 $w_j$ 连接到输出节点 $o_1$，计算 $o_1 = \sum_{j=1}^d w_j x_j + b$。

<!--en:b263a641-->
- **为何后续要堆叠多层**：不含非线性激活时，多层仿射层复合会坍缩为单个仿射变换；在多层感知机一章插入按元素激活函数后，模型便获得了通用逼近能力。

<!--en:bae3fa0a-->
::: {.slide title="概念检验：正交性、噪声球与似然"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:bc0b0d8f-->
在查看解答前，先从第一性原理推演以下三个问题：

<!--en:28805c1b-->
1. **零和残差**：为何*每一次*带偏置 $b$ 的最小二乘拟合，其残差 $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$ 都满足 $\sum_{i=1}^n r^{(i)} = 0$？

<!--en:bc66f459-->
2. **批量大小与噪声球**：在固定学习率 $\eta$ 下，如果将小批量大小从 $|\mathcal{B}| = 32$ 增至 $|\mathcal{B}| = 128$，稳态平方距离 $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2]$ 会如何变化？需要多大的学习率才能恢复原来的噪声球？

<!--en:179659b0-->
3. **离群点似然比**：在单位尺度噪声下，残差 $\epsilon = 10$ 相比 $\epsilon = 1$ 的似然在 $\mathcal{N}(0, 1)$ 与拉普拉斯分布 $p(\epsilon) = \frac{1}{2}e^{-|\epsilon|}$ 下分别低多少倍？

<!--en:557b98b6-->
**答案**：

<!--en:e4ed34ca-->
1. 增广设计矩阵 $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$ 包含全 1 列 $\mathbf{1}$，因此正规方程 $\tilde{\mathbf{X}}^\top\mathbf{r} = \mathbf{0}$ 强制要求 $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$。

<!--en:dbbab666-->
2. 由于 $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2] \propto \eta / |\mathcal{B}|$，将 $|\mathcal{B}|$ 扩大为 $4\times$ 会使平方距离缩小为原来的四分之一（球半径减半）；将学习率线性放大至 $4\eta$ 即可恢复原有比值 $\eta / |\mathcal{B}|$。

<!--en:a007591a-->
3. 高斯比值：$e^{-(10^2 - 1^2)/2} = e^{-49.5} \approx 3 \times 10^{-22}$（几乎不可能发生，迫使直线大幅倾斜）。拉普拉斯比值：$e^{-(10 - 1)} = e^{-9} \approx 1.2 \times 10^{-4}$（虽罕见但仍可能发生，因此斜率会忽略该离群点）。

<!--en:ba43a2dd-->
::: {.slide title="小结与核心要点"}

<!--en:d018528e-->
[小结]{.kicker}

<!--en:d8eae15c-->
| 概念 | 数学形式 | 计算开销 / 扩展性 | 作用与实践要点 |

<!--en:be3ea6ce-->
| **仿射模型** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b = \tilde{\mathbf{X}}\tilde{\mathbf{w}}$ | 每遍完整数据集 $O(nd)$ flops | 单个全连接层；偏置 $b$ 使超平面不受限于原点 |

<!--en:efb15270-->
| **平方误差损失** | $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ | 对残差的 $O(n)$ 归约 | $\mathcal{N}(0, \sigma^2)$ 噪声下的精确 MLE；对重尾离群点敏感 |

<!--en:1d045464-->
| **正规方程** | $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}} = \tilde{\mathbf{X}}^\top\mathbf{y}$ | 通过 QR/SVD（`lstsq`）耗时 $O(nd^2 + d^3)$ | $\mathbf{y}$ 在 $\operatorname{col}(\tilde{\mathbf{X}})$ 上的正交投影；大 $d$ 下不可行 |

<!--en:f3d0a309-->
| **小批量 SGD** | $\tilde{\mathbf{w}} \leftarrow \tilde{\mathbf{w}} - \frac{\eta}{|\mathcal{B}|}\tilde{\mathbf{X}}_{\mathcal{B}}^\top(\tilde{\mathbf{X}}_{\mathcal{B}}\tilde{\mathbf{w}} - \mathbf{y}_{\mathcal{B}})$ | 每步 $O(|\mathcal{B}|d)$ flops，与 $n$ 无关 | 方差 $\propto 1/|\mathcal{B}|$ 的无偏梯度；收敛至半径 $\propto \eta/|\mathcal{B}|$ 的噪声球 |

<!--en:8d329c26-->
| **稳健替代损失** | $\ell_1$：$\|\hat{\mathbf{y}} - \mathbf{y}\|_1 / n$；Huber $l_\delta$ | 每次次梯度步 $O(|\mathcal{B}|d)$ | 源于拉普拉斯 MLE；将每个离群点的梯度贡献限制在 $\pm 1$ |
