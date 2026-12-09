<!--en:dfe88535-->
# 反向传播

<!--en:93f840b7-->
在 :numref:`sec_mlp-implementation` 中，我们训练了 Fashion-MNIST MLP 的全部 $203{,}530$ 个参数，而没有手写哪怕一个导数：自动微分替我们算出了所有梯度。在 :numref:`sec_autograd` 中，我们看到了一般原理——反向模式自动微分将前向传播记录为计算图，并从标量损失出发沿链式法则反向遍历。

<!--en:3c8bfbcf-->
本节针对多层感知机打开这个黑箱。整个 MLP 只需**三条局部矩阵微积分规则**：矩阵乘法、广播偏置加法和按元素激活。逐一梳理这三条规则，就能回答三个关键工程问题：

<!--en:6130e6f7-->
1. 单次反向传播如何以不超过单次前向传播约 $2\times$ 的算术成本，算出数十万个偏导数？

<!--en:68bc102c-->
2. 为什么训练比推理消耗多得多的 GPU 显存，且该显存随小批量大小 $n$ 和深度 $K$ 线性增长？

<!--en:6ee47c78-->
3. 死 ReLU 单元以及梯度消失与梯度爆炸是如何从反向递推机制中产生的？

<!--en:7c4f2d09-->
## 计算图

<!--en:f5edf441-->
### 小型计算图

<!--en:113b7acd-->
为了以最简形式回顾反向模式微分，考虑三标量表达式 $e = (a + b)\,c$ 在 $a = 2, b = 1, c = -3$ 处的计算（:numref:`fig_mdl-mlp-backprop-small`）。*前向传播*（从左到右）算出 $u = a + b = 3$ 与 $e = u\,c = -9$。*反向传播*（从右到左）置初始导数 $\partial e / \partial e = 1$，并对每个节点应用一次局部求导：

<!--en:02aae982-->
- 在乘法节点 $e = u\,c$ 处：$\partial e / \partial u = c = -3$，$\partial e / \partial c = u = 3$。

<!--en:34bcecc4-->
- 在加法节点 $u = a + b$ 处：$\partial u / \partial a = \partial u / \partial b = 1$，因此 $\partial e / \partial a = \partial e / \partial b = -3$。

<!--en:d9319349-->
![$e = (a + b)\,c$ 在 $a = 2, b = 1, c = -3$ 处的计算图，展示前向值（黑色）与反向模式导数 $\partial e / \partial (\cdot)$（红色）。](../img/mdl-mlp-backprop-small.svg)

<!--en:dc037565-->
这里已经能看出两条通用规则：(i) 加法节点将传入梯度原封不动地复制到每个加数，而乘法节点将传入梯度乘以*另一个*因子（因此前向传播必须缓存 $u$ 和 $c$）；(ii) 反向传播按*逆拓扑顺序*（reverse topological order）遍历计算图。

<!--en:2abc79ed-->
### MLP 的计算图

<!--en:f1ab404a-->
下面考察单隐藏层 MLP（:numref:`fig_forward`）在小批量 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 上的计算，参数为 $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$、$\mathbf{b}^{(1)} \in \mathbb{R}^h$、$\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$、$\mathbf{b}^{(2)} \in \mathbb{R}^q$，并带 $\ell_2$ 权重衰减惩罚项 $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$：

<!--en:0d0c3a5d-->
其中 $L$ 是小批量上的平均交叉熵损失，$\|\mathbf{W}\|_{\textrm{F}}^2 = \sum_{r,j} w_{rj}^2$ 是 Frobenius 范数的平方。

<!--en:d0836c3f-->
![带权重衰减的单隐藏层 MLP 前向传播计算图（$d = 784, h = 256, q = 10$）。参数节点以阴影标出；每个权重矩阵同时输入到对应的仿射层和正则化惩罚项 $s$。](../img/mdl-mlp-forward-graph.svg)

<!--en:17b008a9-->
## MLP 的反向传播

<!--en:798c3056-->
### 矩阵的局部规则

<!--en:0f7bdb09-->
对任意矩阵 $\mathbf{A}$，我们用 $\partial J / \partial \mathbf{A}$ 表示与 $\mathbf{A}$ *形状完全相同*的偏导数矩阵 $(\partial J / \partial a_{ij})$。三条局部向量–雅可比规则（:numref:`subsec_mdl-layer-vjp`）足以处理 MLP 的每一层：

<!--en:7fd937bb-->
1. **矩阵乘法**（$\mathbf{A} = \mathbf{X}\mathbf{W}$，其中 $\mathbf{X} \in \mathbb{R}^{n \times d}, \mathbf{W} \in \mathbb{R}^{d \times h}$）：给定上游梯度 $\mathbf{G} = \partial J / \partial \mathbf{A} \in \mathbb{R}^{n \times h}$，由于 $a_{ij} = \sum_r x_{ir} w_{rj}$，链式法则给出 $\partial J / \partial w_{rj} = \sum_i x_{ir} g_{ij}$ 与 $\partial J / \partial x_{ir} = \sum_j g_{ij} w_{rj}$，写成矩阵形式即
   $$
   \frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top \mathbf{G}, \qquad
   \frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\,\mathbf{W}^\top.
   $$
   :eqlabel:`eq_backprop-matmul`
   注意形状正好严丝合缝：$\mathbf{X}^\top\mathbf{G}$ 为 $(d \times n)(n \times h) = d \times h$（与 $\mathbf{W}$ 匹配），$\mathbf{G}\mathbf{W}^\top$ 为 $(n \times h)(h \times d) = n \times d$（与 $\mathbf{X}$ 匹配）。与标量乘法一样，计算 $\partial J / \partial \mathbf{W}$ 需要缓存的前向输入 $\mathbf{X}$，而计算 $\partial J / \partial \mathbf{X}$ 则通过 $\mathbf{W}^\top$ 将误差信号反向传回。

<!--en:786b77d2-->
2. **广播偏置加法**（$\mathbf{Z} = \mathbf{A} + \mathbf{b}$，其中 $\mathbf{b} \in \mathbb{R}^h$）：因为 $b_j$ 加到第 $j$ 列的每一行 $i$ 上，所以 $\partial J / \partial \mathbf{A} = \mathbf{G}$ 原样透传，而 $\partial J / \partial \mathbf{b} = \mathbf{G}^\top\mathbf{1}_n$ 对 $\mathbf{G}$ 沿 $n$ 个样本（行）求和。

<!--en:32d98056-->
3. **按元素激活**（$\mathbf{H} = \phi(\mathbf{Z})$）：因为 $h_{ij} = \phi(z_{ij})$ 仅取决于元素 $(i, j)$，上游梯度按元素与局部激活斜率做 Hadamard 积（$\odot$）：
   $$\frac{\partial J}{\partial \mathbf{Z}} = \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z}).$$

<!--en:e2e02f72-->
### 反向传播过程

<!--en:a55b8c8b-->
从 $\partial J / \partial \mathbf{O} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$（:numref:`subsec_softmax_and_derivatives`，其中 $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{O})$，$\mathbf{Y} \in \{0, 1\}^{n \times q}$ 为独热标签矩阵）以及 $\partial s / \partial \mathbf{W}^{(k)} = \lambda \mathbf{W}^{(k)}$ 出发，按逆拓扑顺序从输出到输入依次套用上述三条规则，即得完整的 MLP 反向传播公式：

<!--en:aa31ea54-->
对于一般的 $K$ 层 MLP（$\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}, \mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$），每一层 $k = K-1, \ldots, 1$ 都执行完全相同的两步模块：

<!--en:7bf4dd3f-->
### 手算示例

<!--en:b248a355-->
下面在一个微型网络（$n = 1, d = h = 2, q = 1$，ReLU 激活、零偏置、$\lambda = 0$、平方损失 $L = \frac{1}{2}(o - y)^2$）上手工推演 :eqref:`eq_backprop-mlp`：

<!--en:46a61340-->
前向传播（:numref:`fig_mdl-mlp-backprop-graph`）中，$\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} = \begin{bmatrix} -1 & 2 \end{bmatrix}$，$\mathbf{H} = \mathrm{ReLU}(\mathbf{Z}) = \begin{bmatrix} 0 & 2 \end{bmatrix}$（单元 1 未激活），$o = \mathbf{H}\mathbf{W}^{(2)} = -2$，$L = \frac{1}{2}(-2)^2 = 2$。反向传播中，$\partial L / \partial o = o - y = -2$，且

<!--en:e83fafed-->
注意 $\partial L / \partial \mathbf{W}^{(1)}$ 的整个第一列全为零：由于 $z_1 = -1 < 0$，$\phi'(z_1) = 0$ 截断了上游梯度 $\partial L / \partial h_1 = -4$，使其无法到达连向单元 1 的任何权重。

<!--en:2fd42c2f-->
![手算示例 :eqref:`eq_backprop-example` 的前向值（黑色）与反向梯度（红色）。由于 $z_1 = -1 < 0$，ReLU 门控将 $\partial L / \partial z_1$ 以及 $\partial L / \partial \mathbf{W}^{(1)}$ 的第一列清零。](../img/mdl-mlp-backprop-graph.svg)

<!--en:4f5d3d74-->
### 在小批量上验证反向传播

<!--en:70adbda6-->
我们在 `mlp_backward` 中实现 :eqref:`eq_backprop-mlp`，并在随机 $256 \times 784$ 小批量（$h = 256, q = 10, \lambda = 10^{-3}$）上以 64 位浮点数与各框架的自动微分核对：

<!--en:118d7b60-->
下面生成一个含 256 个样本的随机小批量，维度和初始化与 :numref:`sec_mlp-implementation` 完全一致并加上 $\lambda = 10^{-3}$，将 `mlp_backward` 与各框架内置的自动微分对比。遵循梯度检验的最佳实践，我们在 64 位浮点数下运行（约 $10^{-16}$ 的舍入下限足以清晰捕获哪怕微小的代数错误），并报告每个参数张量的最大相对差异。

<!--en:b1140cd7-->
所有参数梯度都与自动微分在 $10^{-15}$ 相对误差以内吻合，仅相差双精度机器精度 $2.2 \times 10^{-16}$ 的几倍。

<!--en:08580c55-->
## 显存与计算量

<!--en:7fa4ab64-->
### 缓存激活值与参数显存

<!--en:9269bfbf-->
观察 :eqref:`eq_backprop-mlp` 可知，反向传播计算 $\partial J / \partial \mathbf{W}^{(2)}$ 和 $\partial J / \partial \mathbf{W}^{(1)}$ 时，前向传播必须保留 $\mathbf{X}$、$\mathbf{H}$（对 ReLU 而言还编码了掩码 $\mathbf{Z} > 0$）以及 $\hat{\mathbf{Y}}$。在 Fashion-MNIST MLP（$d = 784, h = 256, q = 10$）且小批量大小 $n = 256$ 时，这些缓存张量共占用

<!--en:266b7ecd-->
这已经超过了 $203{,}530$ 个参数（$\approx 0.8\textrm{ MB}$）。在 $K$ 层网络中，激活显存随批量大小 $n$ 和深度 $K$ *两者*线性增长，而推理在算出下一层后即可立刻丢弃当前层的激活值。

<!--en:bb419b69-->
### 算术成本

<!--en:45c6d9f1-->
前向传播中，每个样本执行 $d h + h q = 784 \times 256 + 256 \times 10 = 203{,}264$ 次乘加。反向传播中，每个内部矩阵乘法 $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ 都会派生出*两次*同等规模的反向矩阵乘法（$\mathbf{H}^{(k-1)\top}\mathbf{G}$ 求权重梯度，$\mathbf{G}\mathbf{W}^{(k)\top}$ 求下层激活梯度），而第一层只需 $\mathbf{X}^\top\mathbf{G}_Z$（无需计算 $\partial J / \partial \mathbf{X}$）。因此，这个两层 MLP 的反向传播耗时 $d h + 2 h q = 205{,}824$ 次乘加，与前向传播相近：第一层承担了几乎全部计算，且只需一次反向乘积。在深层网络中，几乎每一层都是内部层，反向传播的算术成本为前向传播的 $\sim 2\times$，完整训练一步约为前向推理的 $3\times$。无论哪种情况，求出全部 $203{,}530$ 个导数只需多花一两次前向传播的开销，而单侧有限差分每多算一次前向传播只能求出*单个*标量参数的导数。

<!--en:30ac03ff-->
## 小结

<!--en:c3f7335d-->
多层感知机的反向传播归结为按逆拓扑顺序依次应用的三条局部矩阵规则：矩阵乘法 $\mathbf{A} = \mathbf{X}\mathbf{W}$ 对应 $\partial J / \partial \mathbf{W} = \mathbf{X}^\top\mathbf{G}$ 与 $\partial J / \partial \mathbf{X} = \mathbf{G}\mathbf{W}^\top$，广播偏置对应按行求和 $\mathbf{G}^\top\mathbf{1}$，激活函数对应按元素门控 $\mathbf{G} \odot \phi'(\mathbf{Z})$；当参数同时通向数据损失和权重衰减时，将传入梯度相加。由于 $\mathbf{X}^\top\mathbf{G}$ 依赖各层前向输入，训练须在前向扫描中缓存中间激活值，占用随批量大小和深度线性增长的 $O(nKh)$ 显存。作为回报，单次反向扫描即可在不超过单次前向传播约两倍浮点运算量的代价下算出全部参数梯度。

<!--en:2294243a-->
## 练习

<!--en:449eeca1-->
1. **层的雅可比矩阵**。标量 $J$ 关于 $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ 的梯度与 $\mathbf{W}^{(2)}$ 形状相同，而矩阵 $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} \in \mathbb{R}^{n \times q}$ 关于 $\mathbf{W}^{(2)}$ 的导数是更大的对象，对四个下标的每一种组合都有一个元素 $\partial o_{ij} / \partial w_{rt}$。
    1. $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ 共有多少个元素？其中最多有多少个非零？
    1. 计算链式法则 $\partial J / \partial w_{rt} = \sum_{i, j} (\partial J / \partial o_{ij})(\partial o_{ij} / \partial w_{rt})$，还原出 $\mathbf{H}^\top \partial J / \partial \mathbf{O}$。
    1. 对于 :numref:`sec_mlp-implementation` 中 $n = 256$ 的 MLP，32 位浮点存储 $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ 需要多少显存？说明反向传播为何从不显式构造它。

<!--en:808a22a0-->
1. **更深网络的显存占用**。考虑含 $d$ 个输入、$q$ 个输出和 $K$ 层的 MLP，其中 $K - 1$ 个隐藏层是宽度为 $h$ 的 ReLU 层，以含 $n$ 个样本的小批量训练。
    1. 根据正文中 $K$ 层网络的反向步骤，列出反向传播读取的所有数值并统计数量，同时统计参数总数。
    1. 预测阶段在下一层用完某值后即可立即丢弃它。统计预测在任意时刻最多同时保留多少个数值。
    1. 设 $d = 784$、$h = 256$、$q = 10$，分别求 $K = 2$ 和 $K = 11$ 时使缓存数值数量超过参数总数的最小批量大小。

<!--en:1db58f6f-->
1. [code] **梯度检验**。在自动微分出现之前，手写反向传播通常用有限差分来验证。
    1. 选取 $\mathbf{W}^{(1)}$ 中的一个元素 $w$，分别在 32 位和 64 位浮点数下，对 $\epsilon = 10^{-1}, 10^{-2}, \ldots, 10^{-7}$ 比较 `mlp_backward` 给出的梯度与中心差分 $\bigl(J(w + \epsilon) - J(w - \epsilon)\bigr) / (2\epsilon)$，在对数坐标上绘制相对误差随 $\epsilon$ 的变化曲线。
    1. 解释曲线形状：哪类误差随 $\epsilon$ 减小、哪类增大？在两种精度下它们分别在何处达到平衡？
    1. 当某个预激活值落在零点 $\epsilon$ 邻域内时，即便梯度完全正确，检查也可能失败。解释原因并给出避免方法。

<!--en:5fc8b664-->
1. **正向模式**。反向传播在输出端置 $\partial J / \partial J = 1$ 并反向扫描计算图；正向模式微分则在某个选定标量参数 $w$ 处置 $\partial w / \partial w = 1$ 并前向扫描，每个节点根据输入的导数计算自身对 $w$ 的导数。
    1. 用正向模式重新计算 :eqref:`eq_backprop-example` 中网络的 $\partial L / \partial \mathbf{W}^{(1)}$，对 $\mathbf{W}^{(1)}$ 的每个元素各扫描一次。
    1. 求出该网络全部六个权重梯度，两种模式各需多少次扫描？哪些乘积在正向模式的每次扫描中都重复计算，而反向模式只需算一次？

    *改编自 Simon Prince，[Understanding Deep Learning](https://udlbook.github.io/udlbook/)，习题 7.12 和 7.13。*

<!--en:346234ed-->
1. [extended] **自动微分引擎**。● 构建一个微型自动微分引擎，并用它重新计算 :eqref:`eq_backprop-example` 中网络的梯度。
    1. 编写标量类 `Value`，为每个结果记录其输入与产生它的运算（即计算图），支持 `+`、`*` 和 `relu`。（提示：实现 `__add__` 和 `__mul__`，使两者都返回一个持有父节点引用及单步梯度传播函数的新 `Value`。）
    1. 实现 `backward()`：对计算图做拓扑排序，将输出梯度设为 $1$，再逆序访问节点，让每个节点把梯度传回父节点。务必保证多次用到同一个值时梯度是*累加*（`+=` 而非 `=`）的。
    1. 用所实现的引擎重新计算 :numref:`fig_mdl-mlp-backprop-small` 的计算图以及手算示例 :eqref:`eq_backprop-example`（将矩阵乘法展开为标量运算），并与本节推导的梯度核对。
    1. 考虑如下链式计算：标量输入 $x$ 产生 $v_i = f_i(x)$（$i = 1, 2, 3$），中间值 $m = v_1 + v_2 + v_3$，输出 $p_j = g_j(m)$（$j = 1, 2, 3$），损失 $L = p_1 + p_2 + p_3$。记 $\alpha_i = f_i'(x)$ 和 $\beta_j = g_j'(m)$。按路径求和的链式法则需枚举从 $x$ 到 $L$ 的 $3 \times 3 = 9$ 条路径，每条贡献乘积 $\alpha_i \beta_j$。证明该引擎通过在 $m$ 处累加一次梯度，改为计算 $(\alpha_1 + \alpha_2 + \alpha_3)(\beta_1 + \beta_2 + \beta_3)$，并解释这种共享如何使深层网络的反向传播保持可行。

    *改编自 Andrej Karpathy，[micrograd](https://github.com/karpathy/micrograd)，`micrograd/engine.py`。*
   :exlabel:`ex_backprop-autograd-engine`

<!--en:d24f2249-->
[讨论](https://d2l.discourse.group/t/102)

<!--en:cefa09b6-->
MLP 中的反向传播与计算图<br>**反向模式 DAG · 局部矩阵规则 · 5 行 MLP 反向传播 · 激活显存与浮点运算成本**

<!--en:ffe91e05-->
::: {.slide title="为何一次反向传播能算全 203,530 个梯度"}

<!--en:00b9344a-->
[打开黑箱]{.kicker}

<!--en:150ba285-->
- **有限差分对比反向模式**：逐一扰动标量权重 $w \pm \epsilon$ 每步需 $203{,}530$ 次前向传播；反向模式微分以**至多 $\sim 2\times$ 单次前向浮点运算量**算出*全部*参数梯度。

<!--en:7dad2e69-->
- **共享中间层误差**：反向传播自顶向下将每层上游敏感度 $\partial J / \partial \mathbf{Z}^{(k)}$ 仅算*一次*，再用单次矩阵乘法读出 $\partial J / \partial \mathbf{W}^{(k)}$。

<!--en:dae56e1b-->
- **训练的显存代价**：构造 $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$ 需在 $O(nKh)$ GPU 显存中缓存各隐藏层前向激活值。

<!--en:80281870-->
::: {.slide title="三节点计算图：前向与反向"}

<!--en:c166b87e-->
[计算图 · 标量剖析]{.kicker}

<!--en:f8e88bd0-->
以最简形式观察反向模式微分，追踪 $e = (a + b)\,c$ 在 $a = 2, b = 1, c = -3$ 处的值：

<!--en:1c1dfb36-->
- **前向传播（从左到右）**：计算并缓存中间值：$u = a + b = 3$，随后 $e = u\,c = -9$。

<!--en:7d09f9a6-->
- **反向传播（从右到左）**：置 $\partial e / \partial e = 1$，按逆拓扑顺序对各节点应用局部导数：
  - **乘法节点**（$e = u\,c$）：乘以*另一个*缓存输入：$\partial e / \partial u = c = -3$，$\partial e / \partial c = u = 3$。
  - **加法节点**（$u = a + b$）：将传入梯度原样分给两支：$\partial e / \partial a = \partial e / \partial b = -3$。

<!--en:31d7c373-->
::: {.slide title="正则化 MLP 的计算图"}

<!--en:c632b454-->
[计算图 · 矩阵 DAG]{.kicker}

<!--en:eadc9beb-->
对小批量 $\mathbf{X} \in \mathbb{R}^{n \times d}$，带 $\ell_2$ 权重衰减 $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$ 的单隐藏层 MLP 构成有向无环图：

<!--en:5a589966-->
- **前向传播链**：$\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ $\to$ $\mathbf{H} = \phi(\mathbf{Z})$ $\to$ $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$：
  $$J = L(\mathbf{O}, \mathbf{Y}) + s$$

<!--en:885d08d9-->
- **分支参数节点（阴影）**：每个权重矩阵 $\mathbf{W}^{(k)}$ 同时输入*两个*子节点——仿射层与 Frobenius 惩罚项 $s$。

<!--en:a7ab9a20-->
- **分支处的多元链式法则**：当节点通向多条下游路径时，其反向梯度是所有出边返回梯度的**总和**（`+=`）。

<!--en:fb6750af-->
::: {.slide title="局部规则 1：矩阵乘法 A = XW"}

<!--en:304ee12b-->
[局部矩阵微积分]{.kicker}

<!--en:0c4a8f41-->
- **坐标展开**：元素 $w_{rj}$ 影响第 $j$ 列所有样本 $i$（$\sum_i x_{ir} g_{ij}$），元素 $x_{ir}$ 影响第 $i$ 行所有输出单元 $j$（$\sum_j g_{ij} w_{rj}$）。

<!--en:8f36b97e-->
- **形状锁定核查**：$\mathbf{X}^\top\mathbf{G}$ 是将 $(n \times d)$ 与 $(n \times h)$ 乘出 $(d \times h)$ 的*唯一*方式，需要缓存前向输入 $\mathbf{X}$。

<!--en:00b8514b-->
::: {.slide title="局部规则 2 与 3：广播偏置与激活"}

<!--en:304ee12b-2-->
[局部矩阵微积分]{.kicker}

<!--en:e634be2f-->
- **广播偏置**（$\mathbf{Z} = \mathbf{A} + \mathbf{b}$）：将 $\mathbf{G}$ 原样传给 $\mathbf{A}$，并沿批量轴求和（`G.sum(axis=0)`）。

<!--en:93d29a19-->
- **按元素激活**（$\mathbf{H} = \phi(\mathbf{Z})$）：用局部斜率 $\phi'(z_{ij})$ 按元素门控上游梯度（Hadamard 积 $\odot$）。

<!--en:b68ad3e4-->
::: {.slide title="MLP 完整的五行反向传播"}

<!--en:f7d3012f-->
[组装反向扫描]{.kicker}

<!--en:f545a8c8-->
- **自顶向下信用分配**：在 softmax logit 处起算 $\mathbf{G}_{\mathbf{O}} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$，读出 $\nabla\mathbf{W}^{(2)} = \mathbf{H}^\top\mathbf{G}_{\mathbf{O}} + \lambda\mathbf{W}^{(2)}$。

<!--en:08e384b5-->
- **隐藏误差路由**：将 $\mathbf{G}_{\mathbf{O}}\mathbf{W}^{(2)\top}$ 投回隐藏单元，乘以 $\odot\,\phi'(\mathbf{Z})$，算出 $\nabla\mathbf{W}^{(1)} = \mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} + \lambda\mathbf{W}^{(1)}$。

<!--en:21e3f219-->
::: {.slide title="推广到 K 层：反向递推"}

<!--en:66910ece-->
[深层 MLP 递推]{.kicker}

<!--en:ae9382f3-->
- **两步层模块**：各隐藏层 $k = K - 1, \ldots, 1$ 经 $\mathbf{W}^{(k+1)\top}$ 投回上游误差，乘以 $\odot\,\phi'(\mathbf{Z}^{(k)})$，再读出 $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$。

<!--en:2140e1df-->
- **跨层连乘链**：反复乘以 $\mathbf{W}^{(k)\top}$ 与 $\phi'(\mathbf{Z}^{(k)})$ 解释了深层网络中梯度消失或爆炸的成因。

<!--en:0fe6ad9f-->
::: {.slide title="数值手算示例：前向与反向"}

<!--en:0a27393b-->
[手算示例 · 数值]{.kicker}

<!--en:f5c368f1-->
- **设置**（$2 \to 2 \to 1$ ReLU）：$\mathbf{X} = [1, 2]$，$\mathbf{W}^{(1)} = \begin{bmatrix} 1 & 0 \\ -1 & 1 \end{bmatrix}$，$\mathbf{W}^{(2)} = [2, -1]^\top$，$y = 0$，$L = \frac{1}{2}(o - y)^2$。

<!--en:de1aec6c-->
- **前向**：$\mathbf{Z} = [-1, 2] \to \mathbf{H} = [0, 2] \to o = -2 \to L = 2$。

<!--en:ad645a55-->
- **反向**：$\partial L/\partial o = -2 \implies \nabla\mathbf{H} = [-4, 2] \implies \nabla\mathbf{Z} = [-4, 2] \odot [0, 1] = [0, 2]$，将 $\nabla\mathbf{W}^{(1)}$ 第 1 列清零。

<!--en:a3be2b57-->
::: {.slide title="在反向计算图中观察死 ReLU 门控"}

<!--en:b9fee103-->
[手算示例 · 计算图]{.kicker}

<!--en:d8c8e724-->
对照计算图上的前向值（黑）与反向导数（红），可直观看出**死 ReLU 单元**如何冻结学习：

<!--en:b0688692-->
- **输入列清零**：尽管单元 1 的上游敏感度 $\partial L / \partial h_1 = -4$ 很大，负预激活值 $z_1 = -1 < 0$ 使 ReLU 斜率 $\phi'(z_1) = 0$。

<!--en:63815ea4-->
- **全数据集失活则永久停滞**：门控 $\partial L / \partial z_1 = 0$ 清零 $\partial L / \partial \mathbf{W}^{(1)}$ 第一列（$\begin{bmatrix} 0 & 0 \end{bmatrix}^\top$），$\mathbf{W}^{(1)}$ 第 1 列永不更新。

<!--en:550d1a10-->
::: {.slide title="用代码实现五行反向传播"}

<!--en:871c4e3e-->
[用自动微分验证反向传播]{.kicker}

<!--en:7cd802aa-->
将五条矩阵方程直接译为 `mlp_backward(X, Y, W1, b1, W2, b2, lambd)`：

<!--en:ade79fab-->
对 ReLU 而言，仅存储 $\mathbf{H}$（或 $\mathbf{Z}$）即可在 `G_Z = (G_O @ W2.T) * (Z > 0)` 中算出二值掩码 `(Z > 0)`。

<!--en:5d96c8cb-->
::: {.slide title="Float64 梯度检验：与自动微分吻合至 10⁻¹⁵"}

<!--en:871c4e3e-2-->
[用自动微分验证反向传播]{.kicker}

<!--en:25b33e0d-->
在随机 $256 \times 784$ 小批量上以 64 位浮点（`float64`，机器精度 $\approx 2.2 \times 10^{-16}$）运行 `mlp_backward` 与框架 `autograd`，两者相对误差在 $10^{-15}$ 以内：

<!--en:14347382-->
::: {.slide title="为何训练比推理更耗显存"}

<!--en:24f0683f-->
[系统成本 · 激活显存]{.kicker}

<!--en:cb40bdc7-->
- **推理**（$O(nh)$ 显存）：下一层算完即覆写当前层激活缓冲区。

<!--en:b197aa82-->
- **训练**（$O(nKh)$ 显存）：须缓存 $\mathbf{X}$（$0.80\textrm{ MB}$）、$\mathbf{H}$（$0.26\textrm{ MB}$）与 $\hat{\mathbf{Y}}$（$0.01\textrm{ MB}$），直至反向传播算出 $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$。

<!--en:27d97f97-->
- **批量缩放**：即便在单隐藏层 MLP 且 $n = 256$ 时，缓存激活值（$1.08\textrm{ MB}$）也超过模型参数（$0.81\textrm{ MB}$）。

<!--en:c5d73f20-->
::: {.slide title="算术成本：深层网络反向为何约为前向的 ~2×"}

<!--en:1848d3ca-->
[系统成本 · 浮点运算量]{.kicker}

<!--en:58a4b519-->
- **前向传播**（$203{,}264$ 次乘加 / 图像）：每层算一次矩阵乘法（$\mathbf{X}\mathbf{W}^{(1)}$ 与 $\mathbf{H}\mathbf{W}^{(2)}$）。

<!--en:92762c7a-->
- **反向传播**（$205{,}824$ 次乘加 / 图像）：每个内部前向矩阵乘 $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ 产生**两次**等量反向矩阵乘（$\mathbf{H}^{(k-1)\top}\mathbf{G}$ 与 $\mathbf{G}\mathbf{W}^{(k)\top}$）。

<!--en:799c3afa-->
- **3× 经验法则**：2 层 MLP 中反向 ≈ 前向（首层无需 $\partial J/\partial \mathbf{X}$）；深层堆叠几乎全为内部层，反向为前向的 $\approx 2\times$，完整训练步为推理的 $\approx 3\times$。

<!--en:043907fd-->
::: {.slide title="反向模式对比正向模式与有限差分"}

<!--en:9420b48e-->
[系统成本 · 算法对比]{.kicker}

<!--en:54396114-->
面对标量损失 $J: \mathbb{R}^P \to \mathbb{R}$（$P = 203{,}530$），深度学习为何依赖反向模式反向传播，而非正向模式微分或数值有限差分？

<!--en:01373feb-->
| 微分方法 | 单次扫描所算内容 | 求 $\nabla J \in \mathbb{R}^P$ 所需扫描数 | 激活显存 | 每步总浮点运算量（$P = 203{,}530$） |

<!--en:e3dcea2a-->
| **有限差分** $\frac{J(w+\epsilon)-J(w-\epsilon)}{2\epsilon}$ | $1$ 个标量方向导数 | $P$（中心差分 $2P$） | $O(nh)$（无缓存） | $\sim 203{,}530 \times$ 前向（$\sim 4 \times 10^{10}$） |

<!--en:c19f1d9c-->
| **正向模式**（置 $\dot{w}_i = 1$） | 单个权重的切向量 $\partial (\cdot) / \partial w_i$ | $P$ 次前向扫描 | $O(nh)$（无缓存） | $\sim 203{,}530 \times$ 前向 |

<!--en:ef868ba6-->
| **反向模式**（置 $\bar{J} = 1$） | **全部**权重的伴随梯度 $\partial J / \partial (\cdot)$ | **$1$ 次反向扫描** | **$O(nKh)$ 缓存** | **$\sim 3 \times$ 前向**（$\sim 6 \times 10^5$） |

<!--en:f75f89af-->
多输入标量输出（$P \gg 1$）时反向模式仅需 $O(1)$ 次扫描；仅当输出远多于输入（$q \gg P$）时正向模式更优。

<!--en:b73cda75-->
::: {.slide title="概念自测：形状、显存缩放与雅可比矩阵"}

<!--en:ffcb46a8-->
[自测]{.kicker}

<!--en:4281f3c3-->
检验对反向传播机制与系统缩放的掌握：

<!--en:3b454001-->
1. **外积求和**：在批量大小 $n = 256$ 的 Fashion-MNIST 多层感知机中，$\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}}$ 形状为 $(784, 256) \times (256, 256) = (784, 256)$。写成对样本 $i = 1, \ldots, 256$ 的求和，每个样本贡献哪个秩 1 矩阵？

<!--en:16d46932-->
2. **10 层激活显存**：将 MLP 加深到 $10$ 个宽度 $256$ 的隐藏层（$n = 256$），每小批量训练须缓存多少 MB 的 `float32` 激活值？与参数显存相比如何？

<!--en:e6a84cac-->
3. **为何不构造完整雅可比矩阵**？若显式物化形状为 $(n, q, h, q) = (256, 10, 256, 10)$ 的完整四维张量 $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$，需占多少 `float32` 显存？

<!--en:557b98b6-->
**答案**：

<!--en:53e1aa1d-->
1. **外积之和**：$\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} = \sum_{i=1}^{256} \mathbf{x}_i \mathbf{g}_{\mathbf{z}, i}^\top$，其中 $\mathbf{x}_i \in \mathbb{R}^{784}$ 是样本 $i$ 的输入，$\mathbf{g}_{\mathbf{z}, i} \in \mathbb{R}^{256}$ 是其预激活梯度。

<!--en:f3de1c92-->
2. **10 层显存**：$\mathbf{X}$（$200{,}704$）+ $10 \times \mathbf{H}^{(k)}$（$10 \times 65{,}536$）+ $\hat{\mathbf{Y}}$（$2{,}560$）$= 858{,}624$ 个浮点数 $\approx 3.43\textrm{ MB}$（超过 $795{,}658$ 参数的 $\approx 3.18\textrm{ MB}$）。

<!--en:d32644ad-->
3. **完整雅可比爆炸**：仅小输出层就占 $256 \times 10 \times 256 \times 10 \times 4\textrm{ B} \approx 26.2\textrm{ MB}$。向量雅可比积直接将 $\mathbf{H}^\top\mathbf{G}_{\mathbf{O}}$ 缩并为 $256 \times 10$（$10\textrm{ KB}$）。

<!--en:d95790c1-->
::: {.slide title="小结：多层感知机中的反向传播"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:5df37c66-->
| 前向运算 | 缓存张量 | 反向参数梯度 | 反向输入梯度 | 浮点运算 / 显存缩放 |

<!--en:80ccfd86-->
| **线性** $\mathbf{A} = \mathbf{X}\mathbf{W}$ | $\mathbf{X} \in \mathbb{R}^{n \times d}$，$\mathbf{W} \in \mathbb{R}^{d \times h}$ | $\frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top\mathbf{G}$ | $\frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\mathbf{W}^\top$ | $2 \times n d h$ 次反向乘加 |

<!--en:04c254f1-->
| **广播偏置** $\mathbf{Z} = \mathbf{A} + \mathbf{b}$ | 无 | $\frac{\partial J}{\partial \mathbf{b}} = \mathbf{G}^\top\mathbf{1}_n$（按行求和） | $\frac{\partial J}{\partial \mathbf{A}} = \mathbf{G}$ | $O(nh)$ 求和；无额外缓存 |

<!--en:6abceaea-->
| **激活** $\mathbf{H} = \phi(\mathbf{Z})$ | $\mathbf{Z}$（ReLU 可存 $\mathbf{H}$） | 无 | $\frac{\partial J}{\partial \mathbf{Z}} = \mathbf{G} \odot \phi'(\mathbf{Z})$ | $O(nh)$ 按元素；$\phi' = 0$ 时失活 |

<!--en:05c831e6-->
| **权重衰减** $s = \frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$ | $\mathbf{W}$ | 向 $\frac{\partial J}{\partial \mathbf{W}}$ 加 $+\lambda\mathbf{W}$ | — | DAG 分支累加传入梯度 |

<!--en:382af61b-->
| **完整 $K$ 层 MLP 扫描** | $\mathbf{X}, \mathbf{H}^{(1 \dots K-1)}, \hat{\mathbf{Y}}$ | 1 次反向算全 $\mathbf{W}^{(k)}, \mathbf{b}^{(k)}$ | 传播 $\mathbf{G}\mathbf{W}^{(k)\top} \odot \phi'$ | $\sim 2\times$ 前向浮点运算；$O(nKh)$ 显存 |
