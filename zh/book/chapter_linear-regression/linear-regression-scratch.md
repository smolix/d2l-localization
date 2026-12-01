<!--en:bf55a7a0-->
# 线性回归的从零开始实现

<!--en:6c096796-->
掌握了线性回归的理论（:numref:`sec_linear_regression`），又有了真实值参数已知的合成数据集（:numref:`sec_synthetic-regression-data`），现在我们把这两部分落到代码上。本节我们仅依靠基本张量运算和自动微分，从零开始实现训练流程的每个组件：参数初始化、线性前向传播、平方损失、自动微分、小批量迭代器和 SGD 更新循环。手动编写每一步可以揭开底层机制，看清梯度如何流动，以及学习率等超参数如何影响收敛。理清每个环节后，:numref:`sec_oo-design` 会把这些组件整理成可复用的类（`Module`、`DataModule` 和 `Trainer`），而 :numref:`sec_linear_concise` 则会借助框架内置的层、损失函数和优化器，用短短几行代码重新实现同一个模型。

<!--en:1396cf9a-->
## 模型、损失与梯度

<!--en:ddf0cb95-->
我们先生成 $2{,}000$ 个合成样本（$1{,}000$ 个用于训练，$1{,}000$ 个用于验证），真实参数为 $\mathbf{w}^* = (2, -3.4)^\top$、$b^* = 4.2$，噪声为 $\sigma = 0.01$：

<!--en:4eeafb8a-->
### 参数

<!--en:0c91ca15-->
该模型包含权重向量 $\mathbf{w} \in \mathbb{R}^2$ 和标量偏置 $b \in \mathbb{R}$。我们从 $\mathcal{N}(0, 0.01^2)$ 中采样较小的随机数来初始化权重，并将偏置设为 $0$（对线性回归而言，全零初始化同样有效，见 :exref:`ex_linear-regression-scratch-initialization`；但从 :numref:`chap_perceptrons` 开始堆叠隐藏层后，用随机权重打破对称性就必不可少了）。

<!--en:18f3ed98-->
我们为两个张量都设置 `requires_grad=True`，让 PyTorch 的自动微分引擎记录涉及它们的所有运算。

<!--en:b9d0e3cc-->
我们对两个参数调用 `attach_grad()`，分配梯度缓冲区并指示 MXNet 在 `autograd.record()` 作用域内追踪运算。

<!--en:e4c67612-->
我们用 `tf.Variable` 包装两个张量，TensorFlow 的 `GradientTape` 会自动监视它们。

<!--en:4e829160-->
JAX 数组是不可变的值；`jax.grad` 直接对纯函数的参数求导，无需修改数组上的标志位。

<!--en:9a7f0043-->
### 前向传播

<!--en:ac1c3252-->
给定小批量设计矩阵 $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$、参数 $\mathbf{w} \in \mathbb{R}^{d \times 1}$ 和标量偏置 $b$，线性预测 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ 只是一次矩阵–向量乘法加上广播加法：

<!--en:762f27d1-->
### 损失函数

<!--en:348530b5-->
接下来实现均方误差 $L(\mathbf{w}, b) = \frac{1}{2|\mathcal{B}|}\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$。我们将 `y` 变形为列向量 `(-1, 1)` 以对齐 `y_hat`：如果一个张量的形状是 `(n, 1)`，另一个是 `(n,)`，相减时会静默广播成 `(n, n)` 矩阵，算出所有两两差值。这个缺陷之所以隐蔽，是因为训练不会报错。所有 $n^2$ 个平方差的均值在每个预测都等于标签均值时取最小值，于是 SGD 会把 $\mathbf{w}$ 推向 $\mathbf{0}$、把 $b$ 推向 $\bar{y}$，损失也会平滑地降到标签方差的一半（对当前数据约为 $\frac{1}{2}(2^2 + 3.4^2) \approx 7.8$）。因此，单凭损失曲线下降，远不足以证明代码正确。本节稍后会把损失与理论目标值对比，并把学到的参数与真实值对比。

<!--en:699278a4-->
### 梯度

<!--en:7ced92d2-->
在把求导完全交给自动微分之前，先在一个含 32 个样本的小批量上验证：自动微分算出的梯度与我们在 :numref:`subsec_linear-regression-minibatch-sgd` 中手推的公式一致：

<!--en:a0c1cb57-->
下面切出前 32 个训练样本 `(Xb, yb)`，将解析梯度与自动微分的结果对比：

<!--en:be03f928-->
按元素的最大差异为零（或至多 $\sim 10^{-7}$，即 `float32` 舍入精度），说明自动微分算出的正是预期的小批量梯度。此后，我们就交给框架自动对前向传播和损失求导。

<!--en:d5d9a066-->
## 从零开始训练

<!--en:0a21023b-->
### 参数更新

<!--en:03d148cf-->
每一步，我们都沿梯度的反方向更新参数，即 $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta\,(\nabla_{\mathbf{w}} L, \nabla_b L)$，同时注意不要把参数更新本身记录进计算图。

<!--en:5573628b-->
### 小批量

<!--en:6b6d15f0-->
为了以大小为 $|\mathcal{B}|$ 的随机小批量遍历数据集，生成器 `minibatches` 在每轮开始时重新生成索引 $0, \ldots, n - 1$ 的随机排列，并依次产出大小为 `batch_size` 的切片（见 :exref:`ex_linear-regression-scratch-why-reshuffle`）：

<!--en:d3378927-->
训练样本共 $1{,}000$ 个，设 `batch_size=32`，一轮会产出 $\lceil 1000 / 32 \rceil = 32$ 个小批量：其中 $31$ 个是含 $32$ 个样本的完整批量，最后一个余数批量含 $8$ 个样本。下面遍历一次生成器，并看看不小心对*同一个*生成器遍历第二次会发生什么。

<!--en:99101c97-->
每次产出的 `(Xb, yb)` 形状分别为 `(32, 2)` 和 `(32, 1)`。第一遍（即一*轮*，epoch）如期产出全部 $32$ 个小批量，而第二遍什么也没产出。Python 生成器只能使用一次，耗尽后会静默结束，因此训练循环必须在每轮开始时重新调用 `minibatches(...)`。

<!--en:b53114de-->
### 训练循环

<!--en:002ca26c-->
现在我们在 `train(lr, num_epochs, batch_size)` 中组装完整的训练循环。每轮遍历 `minibatches(X, y, batch_size)`，计算小批量损失，对 `w` 和 `b` 求导，再执行一次 SGD 更新：

<!--en:ce25bb1f-->
循环末尾会清零每个梯度，因为 PyTorch 默认将新梯度累加到已有梯度上，而非直接覆盖（:numref:`sec_autograd`）。

<!--en:23eb57f1-->
核心训练循环不过十来行代码，而这同样的四个步骤（前向传播 $\rightarrow$ 计算损失 $\rightarrow$ 反向传播 $\rightarrow$ 参数更新，如 :numref:`fig_linreg_sgd_cycle` 所示）将贯穿本书余下所有深度网络的训练。

<!--en:eea94d0a-->
![小批量 SGD 的单步更新。前向传播计算一个小批量的预测值，损失将其归约为单个标量，反向传播对该标量关于参数求导，更新步骤沿梯度反方向移动参数，随后进入下一个小批量的循环。](../img/mdl-linreg-sgd-cycle.svg)

<!--en:c9217201-->
## 检查实现

<!--en:c974d439-->
### 期望损失

<!--en:8504ecd2-->
训练成功时，损失应当降到多低？即使在真实参数 $(\mathbf{w}^*, b^*)$ 处，残差也等于高斯噪声 $\hat{y}^{(i)} - y^{(i)} = -\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$，因此期望损失就是*不可约噪声下界*（irreducible noise floor）：

<!--en:bac96f95-->
相比之下，初始化时（$\mathbf{w} \approx \mathbf{0}, b = 0$）残差为 $-y = -(\mathbf{x}^\top\mathbf{w}^* + b^* + \epsilon)$，其均值为 $-b^* = -4.2$，方差为 $\|\mathbf{w}^*\|_2^2 + \sigma^2 = 2^2 + (-3.4)^2 + 0.01^2 = 15.5601$。由此可得期望初始损失为

<!--en:151e1dda-->
因此，训练过程中损失预计会骤降五个数量级，从约 $16.6$ 降至噪声下界 $0.00005$。

<!--en:6b0922c6-->
同样的计算还能预测损失下降得有*多快*。对任意参数，残差为 $r = \mathbf{x}^\top(\mathbf{w} - \mathbf{w}^*) + (b - b^*) - \epsilon$。由于两个特征是相互独立的标准正态变量，且噪声与两者独立，所有交叉项的期望均为零，于是有

<!--en:7de38882-->
这个期望损失关于 $(\mathbf{w}, b)$ 的梯度恰好是*参数误差*（parameter error）$(\mathbf{w} - \mathbf{w}^*, b - b^*)$。因此，步长为 $\eta$ 的一次梯度更新会将参数误差收缩为原来的 $1 - \eta$，将超出下界的*超额损失*（excess loss）收缩为原来的 $(1 - \eta)^2$。小批量梯度只在平均意义下等于期望梯度，所以这里给出的是近似轨迹而非精确恒等式。取 $\eta = 0.03$ 时，一轮包含 $32$ 次小批量更新，超额损失大约缩小到原来的 $1 / (1 - 0.03)^{64} \approx 7$ 分之一（即每轮下降约 7 倍）。

<!--en:cd477beb-->
### 运行训练

<!--en:b042a525-->
我们以学习率 $\eta = 0.03$、小批量大小 $|\mathcal{B}| = 32$ 运行 `train` 共 10 轮，并在对数坐标下绘制每轮结束后的验证损失：

<!--en:4c17ff8c-->
果然，验证损失沿一条直线骤降，每轮大约下降 $7\times$，到第 7 或第 8 轮左右便在理论下界 $5 \times 10^{-5}$ 附近趋于平缓。下面把前七轮的实测超额损失与解析预测逐轮对比。

<!--en:079d514b-->
实测超额损失与预测值在前几轮紧密贴合，随后逐渐拉开，到第 7 轮时至多相差 3 到 4 倍。为什么会出现这点偏离？理想预测假设样本协方差矩阵 $\mathbf{H} = \frac{1}{n}\sum_i \tilde{\mathbf{x}}^{(i)}(\tilde{\mathbf{x}}^{(i)})^\top$（见 :exref:`ex_linear-regression-scratch-stability`）精确等于单位矩阵。在 $1{,}000$ 个样本的有限集合上，它的特征值落在 $1$ 上下约 $10\%$ 的范围内；经过多轮累积，这些微小偏差不断放大，使实际运行轨迹略微领先或落后于理想预测。无论衰减速率还是噪声下界，都与理论吻合。

<!--en:4312a4f3-->
### 恢复的参数

<!--en:f9d55cac-->
由于数据集是合成的，我们还可以把学到的 $(\mathbf{w}, b)$ 直接与真实值 $\mathbf{w}^* = (2, -3.4)^\top$ 和 $b^* = 4.2$ 对比：

<!--en:6ec9bfe6-->
权重和偏置的误差都在千分之一以内，与我们在 :numref:`sec_synthetic-regression-data` 中用最小二乘法求解器得到的统计估计下界 $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ 一致。

<!--en:f319e23f-->
### 学习率

<!--en:0236cbb5-->
如果学习率选得不好会怎样？我们用完全相同的 10 轮循环，在跨越三个数量级的四个学习率 $\eta \in \{0.003, 0.03, 0.3, 3\}$ 上分别运行，并打印每次的最终验证损失（见 :exref:`ex_linear-regression-scratch-stability`）：

<!--en:1ad5d5bb-->
结果与理论全面吻合。$\eta = 0.003$ 时，每步误差仅收缩为原来的 $0.997$，训练十轮后损失仍在 $2$ 到 $3$ 之间（恰在 $16.6 \times 0.997^{640} \approx 2.4$ 附近）。$\eta = 0.3$ 时，模型在第一轮内就直降到噪声下界。而 $\eta = 3$ 时，每次更新大致让误差翻倍并正负交替，很快上溢为 `nan`。需要注意，稳定上限 $2$ 取决于*数据尺度*，并非 SGD 的普适常数：它源于特征具有单位方差。若把某个特征放大 $s > 1$ 倍，损失沿该权重方向的曲率会增大为原来的 $s^2$ 倍，最大稳定学习率则缩小到约 $2 / s^2$——这正是训练前需要标准化输入特征的重要实践原因（:numref:`sec_pandas`）。

<!--en:d1b55dc8-->
接下来，:numref:`sec_oo-design` 会把刚才搭建的训练流程封装为可复用的面向对象类（`Module`、`DataModule` 和 `Trainer`），而 :numref:`sec_linear_concise` 则展示如何将手写的张量、损失和更新器替换为现成的框架组件。

<!--en:30ac03ff-->
## 小结

<!--en:b48c5d36-->
一个完整的训练循环只需要四个原语：带参数的前向传播 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$、标量损失 $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$、反向模式自动微分，以及在梯度记录之外执行的小批量 SGD 更新。单凭损失曲线下降无法证明代码无误（静默的形状不匹配同样能让损失降到标签方差的一半），因此我们在合成数据上做了定量验证：验证损失每轮按预测速率 $(1 - \eta)^{64}$ 指数衰减至噪声下界 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$，学得参数与 $(\mathbf{w}^*, b^*)$ 的偏差在 $O(\sigma/\sqrt{n})$ 以内。在不同学习率下，步长过小会收敛极慢，适中的步长能迅速到达噪声下界，而超过 $2/\mu_{\max}$ 的步长则会冲过二次碗面并导致发散。

<!--en:2294243a-->
## 练习

<!--en:b8f90efc-->
1. [code] **极端初始化**。`init_params` 以标准差 `sigma=0.01` 采样权重。预测当权重初始化为严格全零以及当 `sigma=1000` 时，训练能否到达噪声下界。利用 :eqref:`eq_linreg-scratch-expected-loss` 估算学习率为 0.03 时第二种情况需要多训练多少轮，然后验证你的估算。
   :exlabel:`ex_linear-regression-scratch-initialization`

<!--en:96f68e6e-->
2. [code] **二阶导数**。手算小批量损失关于 $\boldsymbol{\theta} = (\mathbf{w}, b)$ 的 $3 \times 3$ 海森矩阵，并说明它依赖哪些量。接着针对合成数据中的一个固定小批量，分别在初始化时和训练完成后，用 `torch.func.hessian`（:numref:`sec_autograd`）通过自动微分计算该海森矩阵。将两次结果与你的公式以及 :eqref:`eq_linreg-scratch-expected-loss` 的曲率对比。

<!--en:dc815248-->
2. [code] **二阶导数**。手算小批量损失关于 $\boldsymbol{\theta} = (\mathbf{w}, b)$ 的 $3 \times 3$ 海森矩阵，并说明它依赖哪些量。接着针对合成数据中的一个固定小批量，分别在初始化时和训练完成后，用 `jax.hessian`（或 `jax.jacrev(jax.grad(...))`，:numref:`sec_autograd`）通过自动微分计算该海森矩阵。将两次结果与你的公式以及 :eqref:`eq_linreg-scratch-expected-loss` 的曲率对比。

<!--en:aeb9463d-->
2. [code] **二阶导数**。手算小批量损失关于 $\boldsymbol{\theta} = (\mathbf{w}, b)$ 的 $3 \times 3$ 海森矩阵，并说明它依赖哪些量。接着针对合成数据中的一个固定小批量，分别在初始化时和训练完成后，在外层 `tf.GradientTape` 中记录梯度并调用 `jacobian`（:numref:`sec_autograd`），通过自动微分计算该海森矩阵。将两次结果与你的公式以及 :eqref:`eq_linreg-scratch-expected-loss` 的曲率对比。

<!--en:fefd91d7-->
2. [code] **二阶导数**。手算小批量损失关于 $\boldsymbol{\theta} = (\mathbf{w}, b)$ 的 $3 \times 3$ 海森矩阵，并说明它依赖哪些量。由于 MXNet 的 `autograd` 支持一阶反向模式微分（:numref:`sec_autograd`），针对合成数据中的一个固定小批量，分别在初始化时和训练完成后，利用自动微分梯度的中心差分 $(\nabla L(\boldsymbol{\theta} + h\mathbf{e}_j) - \nabla L(\boldsymbol{\theta} - h\mathbf{e}_j)) / (2h)$ 拼出海森矩阵的三列。将两次结果与你的公式以及 :eqref:`eq_linreg-scratch-expected-loss` 的曲率对比。

<!--en:14ab5122-->
1. [code] **稳定性与小批量大小**。● 期望损失预测，沿其梯度更新时在 $\eta > 2$ 会发散。设 $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$ 为末尾附加了偏置项 $1$ 的输入。
    1. 对全批量梯度下降，证明每一步都将参数与最小二乘法解之差左乘矩阵 $\mathbf{I} - \eta \mathbf{H}$，其中 $\mathbf{H}$ 是 $\tilde{\mathbf{x}}\tilde{\mathbf{x}}^\top$ 在训练集上的均值。计算 $\mathbf{H}$ 的特征值，并预测最大稳定学习率。
    1. 分别使用 1,000、32 和 1 个样本的小批量训练，使每次运行的更新步数相同（例如 320 步）。对每种小批量大小，在你自选的网格中找出能使最终训练损失低于 $10^{-3}$ 的最大学习率。
    1. 证明单样本更新会将参数误差沿 $\tilde{\mathbf{x}}$ 方向的分量乘以 $1 - \eta \|\tilde{\mathbf{x}}\|^2$，并利用 $\mathbb{E}\|\tilde{\mathbf{x}}\|^2 = 3$ 解释你在单样本小批量上测得的上限。
   :exlabel:`ex_linear-regression-scratch-stability`

<!--en:74705400-->
1. **为何要重新洗牌**。`minibatches` 每轮都会重新抽取随机顺序。说明这样做保持了小批量梯度的什么性质。接着构造一种训练集的固定顺序（例如按标签排序），使不洗牌的小批量 SGD 表现出不同行为，并描述 $(\mathbf{w}, b)$ 在单轮内及跨轮次的轨迹。
   :exlabel:`ex_linear-regression-scratch-why-reshuffle`

<!--en:7ff3e9e9-->
1. [code] **鲁棒损失**。● 将 `squared_loss` 替换为平均绝对误差 `d2l.reduce_mean(d2l.abs(y_hat - d2l.reshape(y, (-1, 1))))`。
    1. 在合成数据上训练，比较所恢复的参数和损失曲线与平方损失的结果。
    1. 将一个训练标签设为 $y^{(5)} = 10{,}000$（即 :numref:`subsec_linear-regression-loss-function` 中使用的损坏样本），分别用两种损失训练。记录每次小批量更新后的 $b$，绘制两条运行轨迹随迭代步数的变化曲线，并解释平方损失曲线的形态，包括是什么决定了它的最终取值。
    1. 在损坏数据上，将损失替换为 Huber 损失的小批量均值

        $$l_\delta(y, y') = \begin{cases}\frac{1}{2}(y-y')^2 & \textrm{ if } |y-y'| \leq \delta \\ \delta \left(|y-y'| - \frac{\delta}{2}\right) & \textrm{ otherwise,}\end{cases}$$

        其二次部分与本节的平方损失一致。对 $\delta \in \{1, 10, 10^2, 10^3, 10^4\}$ 分别训练，并在双对数坐标下绘制学得偏置与真实生成偏置 $b^* = 4.2$ 的距离 $|\hat{b} - b^*|$ 随 $\delta$ 变化的曲线。从 $l_\delta$ 关于 $y'$ 的导数出发解释曲线形状，并将结果与 :numref:`fig_linreg-loss-menu` 中的惩罚曲线联系起来。
   :exlabel:`ex_linear-regression-scratch-robust-losses`

<!--en:b47a84f9-->
[讨论](https://d2l.discourse.group/t/42)

<!--en:a5e79d23-->
[讨论](https://d2l.discourse.group/t/43)

<!--en:e66727b4-->
[讨论](https://d2l.discourse.group/t/201)

<!--en:fa843179-->
[讨论](https://d2l.discourse.group/t/17976)

NOTES
- 96f68e6e, dc815248, aeb9463d, fefd91d7: reordered math tokens for Chinese modifier order; used 海森矩阵 per zh/style.md §5.3 Tier 1.
- 7ff3e9e9: reordered math tokens for Chinese modifier order.

<!--en:87b5f1cc-->
线性回归的从零开始实现<br>
**张量参数 · 广播防护 · 自动微分验证 · 小批量 SGD 循环 · 收敛下界**

<!--en:147014b3-->
::: {.slide title="损失曲线下降不能证明实现正确"}

<!--en:49269ae8-->
[系统调试陷阱]{.kicker}

<!--en:a3e84709-->
- **静默广播缺陷**：形状为 `(32, 1)` 的 `y_hat` 减去 `(32,)` 的一维标签 `y`，会广播成含全部 $1{,}024$ 个两两差值的 `(32, 32)` 矩阵。

<!--en:f92390c6-->
- **具有欺骗性的损失曲线**：最小化 $32 \times 32$ 均值会把预测拉向 $\bar{y}$，损失平滑下降，但 $\mathbf{w} \to \mathbf{0}$ 而非 $\mathbf{w}^* = (2, -3.4)^\top$。

<!--en:53c48109-->
- **双重验证**：同时检查验证损失下界（$\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$）与参数恢复精度（$\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$）。

<!--en:8eb89377-->
::: {.slide title="带梯度追踪的参数初始化"}

<!--en:019b723c-->
[从零开始配置]{.kicker}

<!--en:5ace2010-->
- **梯度追踪**：按框架要求创建参数，以便对损失关于参数求导。

<!--en:d824ed01-->
::: {.slide title="前向传播与平方损失中的防御性变形"}

<!--en:ec3910ed-->
[模型与损失原语]{.kicker}

<!--en:9af2bf17-->
- **防御性形状对齐**：`squared_loss` 相减前先调用 `d2l.reshape(y, (-1, 1))`，确保得到按元素的 `(32, 1)` 残差向量。

<!--en:05ff6b5e-->
::: {.slide title="用解析梯度验证自动微分"}

<!--en:f07244df-->
[梯度检查]{.kicker}

<!--en:7754519d-->
- **精确吻合**：将反向模式 `autograd` 与 $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top\mathbf{r}$ 及 $\partial_b L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{1}^\top\mathbf{r}$ 对比，差异在 `float32` 机器精度（$\sim 10^{-7}$）内。

<!--en:4ab5cc17-->
::: {.slide title="为何 SGD 每轮必须重新洗牌"}

<!--en:695c58aa-->
[随机采样不变性]{.kicker}

<!--en:35b439d3-->
- **无偏性依赖随机采样**：均匀采样的小批量满足 $\mathbb{E}[\nabla L_{\mathcal{B}}] = \nabla L$，批量均值 $\bar{y}_{\mathcal{B}} \approx 4.2 \pm 0.7$ 推动 $b$ 稳步上升至 $b^* = 4.2$。

<!--en:4a84ee4c-->
- **排序数据的病态行为**：若样本按标签排序，第 1 批全是最小的 32 个负标签（$\bar{y}_{\mathcal{B}} \approx -4.6$），反而把 $b$ 向下推*离* $4.2$，导致参数每轮剧烈周期性震荡。

<!--en:a158ab12-->
::: {.slide title="小批量生成器与单次遍历耗尽"}

<!--en:85923e2b-->
[数据迭代陷阱]{.kicker}

<!--en:5f2da984-->
- **单次生成器耗尽**：Python 生成器遍历一遍即耗尽，第二次 `for` 循环产出 $0$ 个批量；需在每轮内重新调用 `minibatches(...)`。

<!--en:ef71ecd5-->
::: {.slide title="四步更新与十余行训练循环"}

<!--en:d811697c-->
[完整从零开始循环]{.kicker}

<!--en:e2ea1656-->
- **自动微分保护**：参数更新在梯度记录之外执行，每步仅使用当前小批量的梯度。

<!--en:55e6850d-->
::: {.slide title="运行代码前预测收敛速度"}

<!--en:2139f508-->
[损失曲线的定量理论]{.kicker}

<!--en:6764b800-->
- **初始超额损失**：从 $(\mathbf{0}, 0)$ 附近出发，初始损失为 $\frac{1}{2}(2^2 + (-3.4)^2 + 4.2^2) \approx 16.6$，高于下界 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ 逾 $5$ 个数量级。

<!--en:ea4970a5-->
- **每轮收缩率（$\eta = 0.03$，共 $32$ 步）**：每步将参数误差乘以 $(1 - \eta) = 0.97$、超额损失乘以 $0.97^2$，故每轮收缩为 $0.97^{64} \approx 1/7$（**每轮降 $7\times$**）。

<!--en:a7de162c-->
::: {.slide title="训练实测：指数衰减至噪声下界"}

<!--en:63718f6d-->
[实验验证]{.kicker}

<!--en:b6bfb9ed-->
运行 `train(lr=0.03)` 共 10 轮，验证了每轮 $7\times$ 的指数斜率及理论噪声下界平台：

<!--en:8e013550-->
在对数坐标图上，指数收敛 $(1 - \eta)^{64k}$ 在前 7 轮呈下降直线，直至超额损失低于不可约噪声下界 $\sigma^2/2 = 5 \times 10^{-5}$。

<!--en:2846cf2d-->
::: {.slide title="验证参数恢复至 (2, −3.4) 与 4.2"}

<!--en:086ee197-->
[参数精度检查]{.kicker}

<!--en:84b2d4bf-->
- **统计误差与数值误差**：学得权重与 $(\mathbf{w}^*, b^*)$ 的偏差在 $\sim \sigma / \sqrt{n} \approx 3.2 \times 10^{-4}$ 以内。

<!--en:b6701c45-->
- **为何单看损失察觉不到 $10^{-3}$ 级漂移**：$5 \times 10^{-4}$ 的参数偏差仅使验证损失上升 $\sim 4 \times 10^{-7}$（不到 $5 \times 10^{-5}$ 噪声下界的 $<1\%$）。

<!--en:828fab7c-->
::: {.slide title="学习率稳定性：缓行与发散"}

<!--en:3881afee-->
[步长边界]{.kicker}

<!--en:b2122e15-->
- **稳定边界（$0 < \eta < 2/\mu_{\max}$）**：$\eta = 0.003$ 收敛缓慢（损失 $\approx 2$～$3$）；$\eta \in \{0.03, 0.3\}$ 抵达 $5 \times 10^{-5}$ 下界；$\eta = 3 > 2$ 每步将误差乘以 $1 - 3 = -2$，迅速上溢为 `nan`。

<!--en:bcbe2478-->
::: {.slide title="概念自测：梯度、损失缩放与稳定性" only="pytorch"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:29e819e3-->
通过以下三个场景检验对训练循环机制的理解：

<!--en:5e4cecdf-->
1. **遗漏 `zero_grad()`**：若在训练循环中省略 `param.grad.zero_()`，第 $t$ 步会从 `param` 减去什么向量？迭代点在二次碗面上会如何运动？

<!--en:eed58c33-->
2. **求和损失与平均损失**：假设损失函数对大小为 $|\mathcal{B}| = 32$ 的小批量计算*总和* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$，未除以 $2|\mathcal{B}|$。取多大 $\eta$ 才能复现从零实现在 $\eta_{\textrm{scratch}} = 0.03$ 时的更新步？

<!--en:ce98df1a-->
3. **特征缩放与稳定性**：若将特征 $x_1$ 乘以 $10$（使其方差从 $1$ 变为 $100$），最大稳定学习率 $\eta_{\max}$ 会如何变化？

<!--en:557b98b6-->
**答案**：

<!--en:9f78f5fc-->
1. 未清零时，第 $t$ 步减去 $\eta \sum_{s=1}^t \mathbf{g}_s$（历次梯度的累计和），相当于无衰减动量法，会冲过极小值并持续振荡而不收敛。

<!--en:7e0d5430-->
2. 求和损失是从零实现损失的 $2|\mathcal{B}| = 64$ 倍，梯度也是 $64\mathbf{g}$；须将学习率除以 $64$，即 $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$。

<!--en:0e672b88-->
3. 将 $x_1$ 放大 $10$ 倍会使海森矩阵 $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的最大特征值增大为原来的 $10^2 = 100$ 倍，稳定上限 $\eta_{\max} = 2 / \mu_{\max}$ 随之缩小 $100\times$（从 $\approx 2$ 降至 $\approx 0.02$）。

<!--en:c669f7b8-->
::: {.slide title="概念自测：梯度、损失缩放与稳定性" except="pytorch"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:96ed735b-->
通过以下两个场景检验对训练循环机制的理解：

<!--en:7dea0389-->
1. **求和损失与平均损失**：假设损失函数对大小为 $|\mathcal{B}| = 32$ 的小批量计算*总和* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$，未除以 $2|\mathcal{B}|$。取多大 $\eta$ 才能复现从零实现在 $\eta_{\textrm{scratch}} = 0.03$ 时的更新步？

<!--en:db60e24c-->
2. **特征缩放与稳定性**：若将特征 $x_1$ 乘以 $10$（使其方差从 $1$ 变为 $100$），最大稳定学习率 $\eta_{\max}$ 会如何变化？

<!--en:557b98b6-2-->
**答案**：

<!--en:d54fb870-->
1. 求和损失是从零实现损失的 $2|\mathcal{B}| = 64$ 倍，梯度也是 $64\mathbf{g}$；须将学习率除以 $64$，即 $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$。

<!--en:0154e750-->
2. 将 $x_1$ 放大 $10$ 倍会使海森矩阵 $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的最大特征值增大为原来的 $10^2 = 100$ 倍，稳定上限 $\eta_{\max} = 2 / \mu_{\max}$ 随之缩小 $100\times$（从 $\approx 2$ 降至 $\approx 0.02$）。

<!--en:ba43a2dd-->
::: {.slide title="小结与核心要点"}

<!--en:d018528e-->
[小结]{.kicker}

<!--en:737a3372-->
| 训练阶段 | 数学运算 | 系统 / 实现防护 | 定量检查（$\sigma = 0.01, n = 1000$） |

<!--en:215f3976-->
| **1. 前向与损失** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$，$L_{\mathcal{B}} = \frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | 将 `y` 变形为 `(-1, 1)`，防止 `(B,) - (B, 1) -> (B, B)` 广播 | 初始损失 $\mathbb{E}[L(\mathbf{0}, 0)] \approx 16.6$ |

<!--en:eda190b3-->
| **2. 反向传播** | $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top(\hat{\mathbf{y}} - \mathbf{y})$ | 在 1 个批量上用解析公式验证 `autograd` | 最大差异 $\lesssim 10^{-7}$（`float32` 机器精度） |

<!--en:617925ae-->
| **3. SGD 更新** | $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$ | 在自动微分记录外更新；仅用当前梯度 | $0 < \eta < 2/\mu_{\max}$ 稳定；$\eta=0.03$ 每轮降 $7\times$ |

<!--en:72b424e3-->
| **4. 每轮洗牌** | $\{0, \ldots, n-1\}$ 的均匀排列 | 每轮重建生成器，防止第 1 轮后耗尽 | 损失在 $\sigma^2/2 = 5 \times 10^{-5}$ 处趋平；$\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$ |

<!--en:c7efc539-->
**下节预告（面向对象设计与简洁实现）**：先将这一裸循环封装为可复用的 `Module`、`DataModule` 和 `Trainer` 类（`LinearRegressionScratch`），再替换为高层框架的层、MSE 损失和优化器（`LinearRegression`）。

NOTES
- a3e84709, ea4970a5, eed58c33, 7dea0389: reordered inline code/math tokens for natural Chinese modifier-before-noun phrasing.
- 0e672b88, 0154e750: used 海森矩阵 per zh/style.md §5.3 Tier 1.
