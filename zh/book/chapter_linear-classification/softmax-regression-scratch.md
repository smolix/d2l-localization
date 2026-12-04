<!--en:38c9d41c-->
# softmax 回归的实现

<!--en:263d3f8d-->
正如我们在 :numref:`chap_regression` 中分别用从零开始和简洁实现两种方式构建线性回归一样，下面我们也在 Fashion-MNIST 上用这两种方式实现 softmax 回归。我们先从原始张量出发，实现按行 softmax、向量化交叉熵损失、`SoftmaxRegressionScratch` 的参数（$\mathbf{W} \in \mathbb{R}^{784 \times 10}, \mathbf{b} \in \mathbb{R}^{10}$）以及可复用的 `Classifier(d2l.Module)` 基类，将其训练至约 $83\%$ 的验证准确率，并通过 $10 \times 10$ 混淆矩阵和 $28 \times 28$ 权重模板检验线性模型学到了什么。随后在 :numref:`sec_softmax_concise` 中，我们用内置线性层和直接基于原始 logit（对数几率，即未规范化的预测分数）计算的平移 *log-sum-exp* 交叉熵损失替换手动张量与概率截断，一举消除浮点上溢和下溢。

<!--en:bbc94b68-->
## softmax 运算

<!--en:a55f96a7-->
### 按行归一化

<!--en:22fbe1e5-->
对于包含 $n$ 个样本的小批量，logit 构成一个 $n \times q$ 矩阵 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$（:numref:`subsec_softmax_vectorization`）。softmax 对每一行独立归一化：

<!--en:02183d31-->
在代码中，我们对 `O` 按元素求指数，沿列方向（`axis=1`）求和并设置 `keepdims=True` 以保持行和的形状为 `(n, 1)`，最后通过广播相除：

<!--en:5578b840-->
下面用两行输入对 `softmax` 做合理性检查：一行是 :numref:`sec_softmax` 中猫/鸡/狗的 logit $(1.0, 2.2, 0.3)$，另一行是三个相同的零。

<!--en:2156f2af-->
### 上溢问题

<!--en:eefbb4e0-->
为什么绝不能把这三行 `softmax` 公式直接部署到生产环境？因为在 32 位浮点数（`float32`）中，最大可表示数约为 $3.4 \times 10^{38}$，只要 $o > 88.7$，$\exp(o)$ 就会上溢为 `inf`。把 logit $(1000, 0, 0)$ 传入 `softmax`，$\infty / \infty$ 会算出 `NaN`，尽管在机器精度内真实的概率分布就是 $(1, 0, 0)$。

<!--en:ce8434c9-->
正如我们在 :numref:`sec_softmax` 中证明的，将一行中所有 logit 同时平移相同常数不会改变 softmax 的结果。在求指数前先减去该行最大值 $o_{\max} = \max_k o_k$，就能确保每个指数 $o_j - o_{\max}$ 都满足 $\leq 0$（且最大者为 $0$），从而杜绝上溢。每个框架的内置 softmax 都在内部执行了这一平移：

<!--en:6114b4ad-->
在下面的 Fashion-MNIST 从零实现训练中，像素值位于 $[0, 1]$ 且权重较小，`softmax` 不会发生上溢；不过仅靠平移仍无法防止极负的 logit 发生*下溢*（underflow，在 float32 中 $\exp(-200) = 0.0$，进而使 $\log 0$ 变成 $-\infty$）。在后面的 :numref:`sec_softmax_concise` 中，我们将通过对数空间融合 softmax 与对数运算，彻底消除这两种数值隐患。

<!--en:0860e30f-->
## 损失与准确率

<!--en:1fa8011d-->
### logit 的两种用途

<!--en:72aa17fc-->
梯度下降优化的是光滑的交叉熵损失，而人们评判分类器看的是*准确率*（accuracy），即最高分类别与真实标签 $y^{(i)}$ 一致的样本比例：

<!--en:c09debcf-->
这两个指标都源自同一个 logit 向量（:numref:`fig_mdl-clf-loss-accuracy`），验证时同时跟踪两者至关重要：如果模型在少数错误样本上变得过度自信，即使验证准确率仍在上升，验证交叉熵损失也可能回升。

<!--en:0a1e3bf9-->
![训练分支（上）将 logit 经由 softmax 映射到光滑的交叉熵损失；评估分支（下）将 $\operatorname{argmax}_j o_j$ 与标签 $y$ 比较以计算离散准确率。](../img/mdl-clf-loss-accuracy.svg)

<!--en:396262d2-->
### `Classifier` 类

<!--en:be52e686-->
我们将这种双指标验证逻辑封装到 `Classifier(d2l.Module)` 中，作为本书所有分类模型的基类；首先定义 `validation_step`，使其在每个验证小批量上同时返回 `'loss'` 和 `'acc'`：

<!--en:43e91e35-->
接下来，为 `Classifier` 添加 `accuracy(self, Y_hat, Y, averaged=True)`：它将 `Y_hat` 展平为每行对应一个样本的各类分数，沿 `axis=1` 用 `argmax` 找出预测类别索引，转换为 `Y.dtype`，最后返回均值或逐样本的 float32 相等掩码 `preds == Y`：

<!--en:a6334316-->
最后，我们将学习率为 `self.lr` 的普通小批量 SGD 设为 `d2l.Module` 的默认 `configure_optimizers` 方法，使每个分类器开箱即可继承一个可用的优化器：

<!--en:12b218dc-->
## 模型与损失函数

<!--en:c720f4d1-->
### 参数与前向传播

<!--en:d97dc202-->
将每张 $28 \times 28$ 的 Fashion-MNIST 图像展平，可得到 $d = 784$ 个输入特征，对应 $q = 10$ 个类别，因此 `SoftmaxRegressionScratch` 分配权重 $\mathbf{W} \in \mathbb{R}^{784 \times 10}$（按 $\mathcal{N}(0, 0.01^2)$ 初始化）和偏置 $\mathbf{b} \in \mathbb{R}^{10}$（初始化为 $0$），共计 $7{,}850$ 个参数。这里有一个快速的合理性检查：接近零的初始权重会产生接近零的 logit，因此未训练模型的初始预测接近均匀分布（$\hat{y}_j \approx 0.1$），初始交叉熵损失约为 $-\log(0.1) = \log 10 \approx 2.30$：

<!--en:b15da458-->
在 `forward(self, X)` 中，我们用 `d2l.reshape(X, (-1, self.num_inputs))` 将小批量中的每张图像展平为长度为 `self.num_inputs`（$784$）的行向量，再将仿射 logit $\mathbf{X}\mathbf{W} + \mathbf{b}$ 传入 `softmax`：

<!--en:1b7fdcec-->
### 交叉熵损失

<!--en:85097c8c-->
回想 :numref:`subsec_softmax-regression-loss-func` 中的定义 $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y$。我们不必显式构造独热矩阵再做内积，而是通过一次向量化索引直接取出第 $i$ 行中真实类别的概率 $\hat{y}^{(i)}_{y^{(i)}}$：

<!--en:a7aa456e-->
TensorFlow 使用 `tf.gather(y_hat, y, batch_dims=1)` 来提取这些元素。

<!--en:04c0a6ba-->
上述索引为第一个样本取出 0.1，为第二个样本取出 0.5。将其封装为 `cross_entropy` 后，我们对小批量内的负对数取平均。注意，在取对数之前有一个防御性的下界截断 $10^{-12}$：它能防止下溢为零的概率变成 $-\infty$，将单样本损失上限控制在 $27.6$，但一旦触发截断，梯度也会随之归零。本节稍后（:numref:`sec_softmax_concise`）将用直接基于 logit 计算的融合损失取代这一权宜之计。

<!--en:7f00ae20-->
这给出 $-\log 0.1 \approx 2.30$ 与 $-\log 0.5 \approx 0.69$ 的均值，约 1.50。下面将其挂载为模型的 `loss` 方法：

<!--en:e1f67b84-->
## 训练与评估

<!--en:cd477beb-->
### 运行训练

<!--en:d339a89c-->
下面以小批量大小 $256$、学习率 $\eta = 0.1$ 在 Fashion-MNIST 上训练 `SoftmaxRegressionScratch` 共 $10$ 轮：

<!--en:a99437e8-->
为了随时在整个数据集划分上评估已训练模型，我们给 `d2l.Trainer` 添加一个 `evaluate(self, model, data, train=False)` 辅助方法，将 `self.val_dataloader` 绑定到验证或训练加载器并调用 `self.validate()`：

<!--en:aa8e4c77-->
在全部 10,000 张验证图像上求平均后，这些指标与 `trainer.history['val_loss'][-1]` 和 `trainer.history['val_acc'][-1]` 中记录的最终结果一致。

<!--en:8220a90c-->
这个分类器在约 $83\%$ 的验证图像上预测正确；传入 `train=True` 则用完全相同的权重在全部 $60{,}000$ 张训练图像上评估：

<!--en:4e93e02e-->
训练 10 轮后，验证准确率稳定在 $83\%$ 左右（不同随机种子间波动 $\pm 1\%$），训练准确率约为 $84\%$。仅有 $1\%$ 的微小泛化差距反映了线性分类器容量的局限：$7{,}850$ 个参数无法死记硬背 $60{,}000$ 张图像（:numref:`chap_classification_generalization`）。

<!--en:0aa5c03e-->
### 误分类图像

<!--en:214bf662-->
为了看清模型*如何*出错，我们取出第一个包含 $256$ 张图像的验证小批量并统计预测错误的样本数：

<!--en:9a1203fc-->
下面展示前八张误分类图像，在上方标出真实标签与模型预测（`true → pred`）：

<!--en:5d960914-->
### 混淆矩阵

<!--en:1db75c21-->
为了汇总全部 $10{,}000$ 张验证图像上的错误模式，我们统计 $10 \times 10$ 的*混淆矩阵*（confusion matrix）$\mathbf{N} \in \mathbb{R}^{q \times q}$，其中行对应预测类别 $\hat{c}^{(m)} = \operatorname{argmax}_j o^{(m)}_j$，列对应真实类别 $y^{(m)}$：

<!--en:509f2b17-->
（将真实类别放在列、预测类别放在行，便于在 :numref:`sec_environment-and-distribution-shift` 研究标签偏移时，将按列归一化的条件概率简洁地写成矩阵乘法 $\boldsymbol{\mu} = \mathbf{C}\mathbf{p}$。）用独热矩阵 $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times q}$ 表示小批量的预测类别和真实类别，每个小批量只需一次矩阵乘法 $\mathbf{P}^\top\mathbf{Y}$，即可累加全部 $100$ 个计数：

<!--en:5771443b-->
全部 10,000 张验证图像都已计入。由于原始计数受类别频率影响，我们将 $\mathbf{N}$ 的每一列除以其列和，得到 $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$，即条件概率 $P(\hat{c} = i \mid y = j)$ 的经验估计。每一列展示真实类别 $j$ 的样本落入了哪些预测类别，而对角线给出各类别的识别率。下面通过 `d2l.show_heatmaps` 将 $\mathbf{C}$ 绘制为热力图。

<!--en:21aabb93-->
同时打印出最大的五个非对角元素，突出最常见的混淆：

<!--en:c5b79671-->
混淆矩阵印证了我们在 :numref:`sec_fashion_mnist` 中通过目视检查作出的预判：裤子、包和鞋类的识别率达到 $\sim 90\%$ 及以上，而最大的五个非对角混淆全部发生在外观相近的四种上装（T 恤、套衫、外套和衬衫）之间，其中衬衫的识别率只有一半左右甚至更低，因为它的轮廓恰好介于另外三种上装之间。

<!--en:69a4e73d-->
### 学到的权重模板

<!--en:8aad19ed-->
由于每个 logit $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ 都是展平图像 $\mathbf{x}$ 与 $\mathbf{W}$ 第 $j$ 列的内积，将每条 784 维的列向量 $\mathbf{w}_j$ 重新塑形为 $28 \times 28$，即可把整个分类器看作十张可视化*模板*（template，红色为正权重，蓝色为负权重）：

<!--en:dc7bfec3-->
每张模板都呈现出对应服饰依稀可辨的轮廓：裤腿之间有一道蓝色负权重槽，用于惩罚连衣裙；四种上装的躯干形状极为相似，差异主要集中在领口和袖口周围。由于线性层对每个类别只能做一次固定的全局点积，领口或纽扣这类细微局部特征难以抵消整体轮廓的重叠；要突破 $\sim 83\%$ 的瓶颈，就需要引入非线性隐藏层（:numref:`chap_perceptrons`）和空间卷积（:numref:`chap_cnn`）。

<!--en:d52bb9d8-->
## 简洁实现

<!--en:7116af25-->
下面看看深度学习框架如何简化 softmax 回归，同时彻底根除朴素 `softmax` 与截断版 `cross_entropy` 的上溢和下溢隐患。

<!--en:bd68577a-->
### 定义模型

<!--en:4f999f64-->
在 `SoftmaxRegression(d2l.Classifier)` 中，一个展平层加一个具有 $10$ 个输出的内置全连接层即可计算 logit $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$（权重按 $\mathcal{N}(0, 0.01^2)$ 初始化、偏置初始化为零，以与从零实现的基线对齐）。关键在于，**`forward` 直接返回原始 logit $\mathbf{O}$，不施加 softmax**：

<!--en:6e3ed5e8-->
### 数值稳定的交叉熵损失

<!--en:cf70f535-->
为什么 `SoftmaxRegression.forward` 停在 logit 而不直接返回概率？回想在 `float32` 中先算 $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$ 再算 $-\log \hat{y}_y$ 的双重浮点隐患：

<!--en:3063a6b6-->
1. **上溢**：当 $o > 88.7$ 时，$\exp(o)$ 会上溢为 `inf`。从每个 logit 中减去 $o_{\max} = \max_k o_k$ 可以解决上溢，因为平移后的每个指数 $o_k - o_{\max}$ 都满足 $\leq 0$。

<!--en:313d4476-->
2. **下溢**：即使减去 $o_{\max}$，只要某个类别的 logit 比 $o_{\max}$ 低 $104$ 以上（例如 $\mathbf{o} = (0, -200, 0)$ 中的第二类，在代码中标签为 1），$\exp(o_y - o_{\max})$ 在 float32 中仍会下溢为精确的 `0.0`。随后计算 $\log(0.0)$ 会得到 `-inf`（或者在从零实现的 `1e-12` 截断下将损失封顶在 $27.6$ 并**令梯度归零**，导致模型无法从过度自信的严重错误中学习）。

<!--en:1dbe5d34-->
要同时避免上溢和下溢，关键在于*根本不显式计算中间概率*。通过 *LogSumExp 技巧*在代数上将对数与平移后的 softmax 合并，除法就转化为减法：

<!--en:01c1bb48-->
由于每个平移后的指数 $o_k - o_{\max}$ 都满足 $\leq 0$ 且至少有一项等于 $0$，对数内的求和落在 $[1, q]$ 内，其对数落在 $[0, \log q]$ 内。这样既不会上溢，也不会出现 $\log 0$，自动微分可精确给出有限梯度 $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$。

<!--en:30b339cb-->
每个框架都内置了这种融合的 log-sum-exp 交叉熵。我们只需在 `d2l.Classifier.loss` 上定义一次，本书后续所有分类器即可直接继承：

<!--en:bb9ae1d6-->
在极端 logit `O = [[1000.0, 0.0, 0.0], [1000.0, 0.0, 0.0]]` 和真实标签 `y = [0, 1]` 上测试 `SoftmaxRegression.loss`，可以看到融合 LogSumExp 实现精确返回逐样本损失 `[0., 1000.]`，没有任何上溢或下溢：

<!--en:10ed2efe-->
（注意一个常见陷阱：由于 `Classifier.loss` 期望接收原始 logit 并在内部计算 log-softmax，如果在 `forward` 末尾误加了 softmax，就会施加*两次* softmax，使训练损失被困在一个正下界之上；见下文练习 :exref:`ex_softmax-double-softmax`。）

<!--en:70d292d9-->
### 训练

<!--en:bb20c1d8-->
用 `d2l.Trainer` 训练 `SoftmaxRegression` 只需四行代码，即可在稳健的数值稳定性下复现约 $\sim 83\%$ 的验证准确率：

<!--en:30ac03ff-->
## 小结

<!--en:76b3a150-->
从零实现 softmax 回归引入了可复用的 `Classifier` 基类，在训练时优化光滑交叉熵、验证时评估离散 $\operatorname{argmax}$ 准确率，十轮即可在 Fashion-MNIST 上达到约 $83\%$ 的验证准确率。通过累加独热乘积 $\mathbf{P}^\top\mathbf{Y}$ 构造的 $10 \times 10$ 混淆矩阵表明，线性模型的错误集中在四种上装之间，它们学到的 $28 \times 28$ 权重模板高度重叠。由于分开计算 `softmax` 和 `log` 会对大正 logit 上溢、对大负 logit 下溢至 $\log 0$，简洁实现让 `forward` 直接返回原始 logit，并计算平移后的 log-sum-exp 交叉熵 $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$，从而在任意 logit 量级下保证有限的损失值与完整的梯度。

<!--en:2294243a-->
## 练习

<!--en:324d790f-->
1. [code] **基于独热标签的交叉熵**。本节的 `cross_entropy` 通过索引选出真实类别的概率。严格按定义 $-\sum_j y_j \log \hat{y}_j$ 实现另一个版本：先将 `y` 转为独热矩阵，再按行求内积。
    1. 将其设为 `SoftmaxRegressionScratch` 的 `loss`，确认训练结果不变。
    1. 在 $256$ 行、$q \in \{10, 10^3, 10^5\}$ 列的随机概率矩阵上分别计时两个版本，并说明各自申请的内存如何随 $q$ 增长。
    1. 举出一个内积形式适用、但索引形式不适用的场景。

<!--en:ea83e057-->
1. **大词表问题**。设 softmax 回归根据维度为 $d = 1024$ 的特征向量预测下一个词，词表大小为 $V = 10^6$，每个小批量包含 $n = 256$ 个样本。列出 `forward` 和 `cross_entropy` 中开销随 $V$ 增长的运算。计算矩阵乘法的乘加次数、`W` 的 float32 内存占用以及 $n \times V$ 概率矩阵的 float32 内存占用，并将各项数值与本节的 Fashion-MNIST 模型对比。

<!--en:58054d8a-->
1. [code] **模板与类别均值**。模板是小批量 SGD 从所见像素中学出的结果。
    1. 将 `std=0` 重新训练 `SoftmaxRegressionScratch`，使所有权重从 0 开始、每个类别的初始 logit 相同。解释为什么训练依然有效，并将准确率与模板和正文结果比较。
    1. 证明从零权重出发走一步 SGD 后，$\mathbf{W}$ 的第 $j$ 列与首个小批量上的 $\sum_i \big(y^{(i)}_j - \tfrac{1}{10}\big)\, \mathbf{x}^{(i)}$ 成正比，即类别 $j$ 所有图像之和减去全部图像之和的十分之一。
    1. 计算训练集上每个类别的均值图像，通过目视和像素相关性将其与该类学到的模板对比。两者在哪些区域一致，模板又在哪些地方偏离均值？解释为什么仅仅照搬类别均值的模板会更严重地混淆各类上装。

<!--en:ab0c8640-->
1. [code] **双重 softmax**。本节的 `loss` 期望接收 logit。假设模型的 `forward` 误在末尾加了 softmax，损失函数就会收到概率向量 $\mathbf{p}$ 而非 logit，进而计算 $-\log \mathrm{softmax}(\mathbf{p})_y$。
    1. 在所有概率向量 $\mathbf{p}$ 和标签 $y$ 上，求该损失能取到的最小值（表示为类别数 $q$ 的函数），并计算 $q = 10$ 时的数值。
    1. 使用本节前面从零定义的 `softmax`（它不在 `d2l` 包中），继承 `SoftmaxRegression` 并让 `forward` 对 logit 施加该 `softmax`。使用 `lr=0.1`、`d2l.FashionMNIST(batch_size=256)` 和 `d2l.Trainer(max_epochs=10)` 训练它，将其训练损失和验证准确率与 `SoftmaxRegression` 比较，并将最终训练损失与上一小问求得的下界联系起来。
   :exlabel:`ex_softmax-double-softmax`

<!--en:13ec7d45-->
1. [code] **数值稳定的 softplus**。对于 logit 为 $(x, 0)$ 的二分类问题，损失的第一项为 $\log(1 + e^x)$，即 $x$ 的 *softplus*。
    1. 在 $[-5, 5]$ 上绘制 $\log(1 + e^x)$ 与 $\max(x, 0)$。证明前者比后者至多多出 $\log 2$（在 $x = 0$ 处取等），并用一句话解释为什么 log-sum-exp 称为光滑最大值。
    1. 证明 $\log(1 + e^x) = \max(x, 0) + \log(1 + e^{-|x|})$。
    1. 在单精度下，对 $x \in \{-100, -20, -5, 0, 5, 20, 100\}$ 分别计算朴素表达式 `log(1 + exp(x))`、改写后的表达式以及用 `log1p` 替换 `log(1 + ...)` 后的改写表达式。将各结果与双精度参考值比较，报告每个版本在何处发生上溢、在何处完全丧失相对精度。
    1. 用自动微分计算朴素表达式在 $x = -20$ 处的导数。解释为什么表达式的函数值不准确而导数却很准确，以及这对训练和报告高置信度样本损失的启示。

<!--en:8da8096a-->
1. [code] **梯度依然存活**。对于 logit $(0, -200, 0)$ 与真实标签 1，类别 1 的平移 softmax 概率在 float32 中下溢为 $0$，导致截断版从零损失 `cross_entropy(softmax(O - O_max), y)` 触发 `1e-12` 下限，对 logit 的梯度归零。将相同的 logit 和标签传给 `SoftmaxRegression` 的融合 `loss`，用自动微分求其对 logit 的梯度。将结果与 :numref:`sec_softmax` 中的 $\hat{\mathbf{y}} - \mathbf{y}$ 比较，解释为什么融合损失能推动类别 1 的 logit 更新，而截断版从零损失不能。

<!--en:9877c042-->
1. **数值格式**。半精度格式用 16 位存储一个数：FP16 有 5 位指数和 10 位尾数，BFLOAT16 有 8 位指数和 7 位尾数，FP32 有 8 位指数和 23 位尾数。分别求出每种格式下使 $\exp(o)$ 不发生上溢的最大 logit $o$。然后解释为什么 logit 达到 20 的网络可以用 BFLOAT16 训练，却不能直接用 FP16 训练（除非在 FP32 中计算 softmax）。最后考虑在 FP16 下累加 :eqref:`eq_softmax-concise-lse-loss` 中 $q = 10^5$ 个类别的平移求和（每项至多为 1）：当累计和超过 2,048 时会出现什么问题，这与 10 位尾数有什么关系？

<!--en:ab8a3a37-->
[讨论](https://d2l.discourse.group/t/52)

<!--en:f5f4e50e-->
[讨论](https://d2l.discourse.group/t/53)

<!--en:98b2688b-->
[讨论](https://d2l.discourse.group/t/260)

<!--en:c431dd80-->
[讨论](https://d2l.discourse.group/t/17983)

<!--en:cc4cdb12-->
softmax 回归的实现：从零开始到 LogSumExp<br>**按行 softmax · float32 上溢与下溢 · `Classifier` 基类 · 混淆矩阵 · 权重模板 · 融合 LogSumExp 损失**

<!--en:9dcd72b1-->
::: {.slide title="朴素 softmax 与交叉熵为何在 float32 中失效"}

<!--en:b1a22a93-->
[数值与系统动机]{.kicker}

<!--en:39b1f531-->
在 Fashion-MNIST 上构建 softmax 回归（$d = 784$，$q = 10$，$7{,}850$ 个参数）需要立即解决两个问题：

<!--en:70c80e09-->
- **float32 上溢与下溢**：超过 $\exp(88.7) \approx 3.4 \times 10^{38}$ 时 `float32` 上溢为 `inf`（$\infty / \infty = \texttt{NaN}$）；低于 $\exp(-104)$ 时下溢为 $0.0$（$-\log 0 = +\infty$）。

<!--en:359bbba0-->
- **双指标模型抽象**：分类器反向传播时优化光滑交叉熵，验证时在可变大小的小批量上统计离散 $\operatorname{argmax}$ 准确率。

<!--en:3233af30-->
::: {.slide title="基于广播的按行 softmax"}

<!--en:c4146cde-->
[从零实现 softmax]{.kicker}

<!--en:482d3673-->
给定小批量 logit $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$，softmax 对每行独立归一化：

<!--en:84cf35a8-->
- **保留归约轴**（`keepdims=True`）：维持 `(n, 1)` 形状，使除法能将每行之和广播到全部 $q$ 列。

<!--en:74590981-->
::: {.slide title="用测试 logit 验证按行 softmax"}

<!--en:a7f9a231-->
[合理性检查]{.kicker}

<!--en:6b6684c4-->
用 §{sec_softmax} 的猫/鸡/狗 logit $(1.0, 2.2, 0.3)$ 及一行全零测试 `softmax`，可验证按行归一化：

<!--en:d5a1f466-->
- **预期输出**：第一行复现 $(0.21, 0.69, 0.10)$，第二行得均匀分布 $(1/3, 1/3, 1/3)$，各行之和均为 $1.0$。

<!--en:a3293581-->
::: {.slide title="减去行最大值防止上溢"}

<!--en:eda64bb1-->
[上溢防护]{.kicker}

<!--en:7429e605-->
减去行最大值 $o_{\max} = \max_k o_k$ 可确保每个平移后 logit 满足 $o_j - o_{\max} \le 0$（最大值为 $0$）：

<!--en:f013f89e-->
- **仅靠平移不足以保证损失稳定**：减去 $o_{\max}$ 消除了 `exp` 上溢，但当 $o_y - o_{\max} < -104$ 时 $\exp(o_y - o_{\max})$ 仍会下溢为 $0.0$，导致 $-\log \hat{y}_y = +\infty$。

<!--en:dbc6b1c7-->
::: {.slide title="同一 logit 向量的两条分支：损失与准确率"}

<!--en:23393bdc-->
[训练与评估指标]{.kicker}

<!--en:5e2cafd2-->
训练和评估使用完全相同的 logit 矩阵 $\mathbf{O} \in \mathbb{R}^{n \times q}$，但走不同分支：

<!--en:5aec2d08-->
- **训练分支**（上）：将 logit 经 softmax 计算光滑可微的交叉熵损失 $l(\mathbf{y}, \hat{\mathbf{y}})$。

<!--en:28dc4eb9-->
- **评估分支**（下）：直接取 $\operatorname{argmax}_j o_j$ 计算离散**准确率**：
  $$\mathrm{accuracy} = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\!\Big(\operatorname*{argmax}_j o^{(i)}_j = y^{(i)}\Big)$$

<!--en:e04b0cb6-->
- **为何同时跟踪两者？** 若模型在少数困难验证样本上过度自信，验证准确率仍在提升时验证损失可能已经上升。

<!--en:7787bcde-->
::: {.slide title="Classifier 基类与向量化准确率"}

<!--en:87f9e309-->
[可复用的面向对象抽象]{.kicker}

<!--en:90d6a99f-->
将双指标验证封装进 `Classifier(d2l.Module)`，作为本书所有分类网络的基类：

<!--en:e291e856-->
- **类型安全比较**：`accuracy` 将批量轴展平为 `(-1, q)`，把 `argmax(axis=1)` 转为 `Y.dtype`，再对指示张量求均值。

<!--en:04438baf-->
::: {.slide title="Module 上的默认小批量 SGD 优化器"}

<!--en:455c6b5d-->
[优化器配置]{.kicker}

<!--en:f0d3ca40-->
几乎所有基线模型都以学习率 `self.lr` 使用小批量随机梯度下降训练，因此直接为 `d2l.Module` 添加默认 `configure_optimizers` 方法：

<!--en:ac38f672-->
- **自动发现参数**：框架优化器自动收集模型中所有已注册的可学习参数。

<!--en:45abb3b5-->
::: {.slide title="注册从零实现的参数与前向传播"}

<!--en:03e89cbc-->
[7,850 个可学习参数]{.kicker}

<!--en:a4372d3e-->
展平 $28 \times 28$ Fashion-MNIST 图像得 $d = 784$ 维特征，对应 $q = 10$ 个服饰类别（$\mathbf{W} \in \mathbb{R}^{784 \times 10}$ 采自 $\mathcal{N}(0, 0.01^2)$，$\mathbf{b} = \mathbf{0} \in \mathbb{R}^{10}$）：

<!--en:e7d3b354-->
::: {.slide title="参数形状与初始损失检查"}

<!--en:03e89cbc-2-->
[7,850 个可学习参数]{.kicker}

<!--en:a31b3273-->
- **参数量**：$784 \times 10$ 个权重加 $10$ 个偏置，共 $7{,}850$ 个可学习参数。

<!--en:e7d97693-->
- **初始损失合理性检查**：$\mathbf{W} \approx \mathbf{0}$ 时 $\hat{y}_j \approx 0.1$，初始交叉熵接近 $-\log(0.1) = \log 10 \approx 2.30\text{ nats}$。

<!--en:76e49703-->
::: {.slide title="基于整数索引的向量化交叉熵"}

<!--en:2d6dbcc5-->
[O(n) 索引与 O(nq) 独热乘积]{.kicker}

<!--en:83076378-->
无需 $n \times q$ 独热矩阵，一次 $O(n)$ 整数索引即可取出每行的 $\hat{Y}_{i, y_i}$：

<!--en:e79e8936-->
::: {.slide title="索引提取与独热乘积，以及截断盲区"}

<!--en:2d6dbcc5-2-->
[O(n) 索引与 O(nq) 独热乘积]{.kicker}

<!--en:6b840ec3-->
- **线性开销**：索引仅访问 $n$ 个元素，而独热乘积要乘遍全部 $nq$ 个元素（其中绝大多数为零）。

<!--en:bc400a05-->
- **为何 `1e-12` 截断只是权宜之计**：只要触发 $\max(\hat{y}_y, 10^{-12})$，导数即为**零**，最严重的错误反而失去梯度。

<!--en:9a1a67b2-->
::: {.slide title="从零开始训练 softmax 回归"}

<!--en:f3f57318-->
[10 轮小批量 SGD]{.kicker}

<!--en:6f53a8f1-->
以小批量大小 $n = 256$、学习率 $\eta = 0.1$ 在 Fashion-MNIST 上训练 `SoftmaxRegressionScratch` 共 $10$ 轮：

<!--en:c3d95f43-->
- **快速收敛**：首轮验证准确率即超 $75\%$，第 $10$ 轮稳定在 $83\%$ 左右；验证交叉熵损失从 $\approx 2.30$ 降至 $\approx 0.50$（训练损失降至 $\approx 0.46$）。

<!--en:199f3c27-->
- **全划分评估**：在全部 $10{,}000$ 张验证图和 $60{,}000$ 张训练图上评估，泛化差距仅 $\sim 1\%$：

<!--en:d04d36ab-->
::: {.slide title="检查单个误分类服饰"}

<!--en:637372a8-->
[定性误差分析]{.kicker}

<!--en:76a05556-->
在首个 $256$ 张验证小批量中，约有 $35$ 到 $40$ 件服饰被误分。绘制前八个错误样本（`true → predicted`）可看到清晰的视觉规律：

<!--en:10c68a4f-->
- **轮廓混淆**：几乎所有错误都在全局轮廓相近的两种上装（衬衫、套衫、外套、T 恤）或两种鞋类之间互混。

<!--en:060a03f8-->
::: {.slide title="累加 10 × 10 混淆矩阵"}

<!--en:01e1b510-->
[定量误差分解]{.kicker}

<!--en:856e7760-->
用独热矩阵 $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times 10}$ 通过 $\mathbf{N} \mathrel{+}= \mathbf{P}^\top\mathbf{Y}$ 累加所有预测：

<!--en:97ef660b-->
- **列表示真实类别**：按列归一化得到 $C_{ij} = P(\hat{c} = i \mid y = j)$。

<!--en:8aaea7bf-->
::: {.slide title="可视化按列归一化的混淆矩阵"}

<!--en:f2094fcd-->
[线性模型的瓶颈所在]{.kicker}

<!--en:d93253ab-->
将 $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$ 绘成 $10 \times 10$ 热力图，直观展示每个真实服饰类别的去向：

<!--en:6136ada9-->
- **高准确率类别**（$\ge 90\%$）：裤子（`1`）、包（`8`）、凉鞋（`5`）、运动鞋（`7`）和短靴（`9`）轮廓鲜明，对角格明亮。

<!--en:23041e01-->
- **上装瓶颈**：前五大非对角混淆全集中在 **T 恤、套衫、外套和衬衫**（`0`、`2`、`4`、`6`）之间。

<!--en:49eb8999-->
- **衬衫识别率仅约一半或更低**：其方正躯干与另外三种上装高度重叠。

<!--en:a60ea772-->
::: {.slide title="将学到的 W 各列可视化为模板"}

<!--en:221e8fef-->
[线性分类器学到了什么]{.kicker}

<!--en:4595b023-->
由于 $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ 是图像 $\mathbf{x}$ 与 $\mathbf{W}$ 第 $j$ 列的内积，将 784 维列向量 $\mathbf{w}_j$ 重塑为 $28 \times 28$ 即得十张空间**模板**（红 $> 0$，蓝 $< 0$）：

<!--en:57df574b-->
**全局模板匹配**：裤腿间的蓝色负权重槽可惩罚连衣裙，而四种上装的红色躯干团块几乎一致。由于线性层对每类仅做*一次全局点积*，局部领口或纽扣细节难以克服整体轮廓重叠。

<!--en:d92976b8-->
::: {.slide title="简洁模型：返回原始 logit"}

<!--en:3dfbbc6e-->
[简洁框架实现]{.kicker}

<!--en:853462e7-->
在 `SoftmaxRegression(d2l.Classifier)` 中，一个展平层和单个内置线性层取代了手动参数管理：

<!--en:0e575c7a-->
::: {.slide title="为什么 forward 停在 logit"}

<!--en:3dfbbc6e-2-->
[简洁框架实现]{.kicker}

<!--en:0d245fc2-->
- **关键约定——`forward` 返回原始 logit $\mathbf{O}$**：`Classifier.accuracy`（$\operatorname{argmax}_j O_{ij}$）和融合交叉熵都直接接收未规范化 logit；若在 `forward` 中加 softmax，会施加**两次** softmax。

<!--en:6991c6d2-->
::: {.slide title="LogSumExp 技巧：融合 softmax 与对数"}

<!--en:5060ac47-->
[同时消除上溢与下溢]{.kicker}

<!--en:f90b62be-->
在对数空间代数融合 $\mathrm{softmax}(\mathbf{o})_y$ 与 $-\log(\cdot)$，并减去 $o_{\max} = \max_k o_k$：

<!--en:d622d255-->
- **杜绝上溢**：每个 $o_k - o_{\max} \le 0$，因此 $\exp(o_k - o_{\max}) \in (0, 1]$。

<!--en:88730011-->
- **杜绝 $\log(0)$ 下溢**：在 $k = \operatorname{argmax} o_k$ 处 $\exp(0) = 1$，将和限定在 $[1, q]$、对数限定在 $[0, \log q]$，且梯度精确为 $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$。

<!--en:5df1dacc-->
::: {.slide title="为 Classifier 安装融合交叉熵"}

<!--en:ea226035-->
[框架 logit 损失]{.kicker}

<!--en:720ee151-->
我们将框架的融合 LogSumExp 交叉熵安装到 `d2l.Classifier.loss`，并在极端 logit $(1000, 0, 0)$ 上测试：

<!--en:d08f62de-->
::: {.slide title="Fashion-MNIST 上的简洁实现训练"}

<!--en:fa641af1-->
[端到端验证]{.kicker}

<!--en:6e151cf8-->
用 `d2l.Trainer` 训练 `SoftmaxRegression` 仅需四行代码，即可在任意 logit 量级下稳定复现 $\sim 83\%$ 验证准确率：

<!--en:dd51eff9-->
- **相同的数学轨迹**：权重按 $\mathcal{N}(0, 0.01^2)$、偏置按 $0$ 初始化，简洁模型与 `SoftmaxRegressionScratch` 遵循完全一致的优化动力学。

<!--en:86e02b8b-->
- **第 §{num:chap_perceptrons}–§{num:chap_rnn} 章的基础**：将 `self.net` 中的单层线性网络替换为多层感知机或卷积网络时，无需修改 `Classifier`、`loss` 或 `Trainer`。

<!--en:736e8bb6-->
::: {.slide title="概念自测：下溢、双重 softmax 与规模扩展"}

<!--en:26a317d8-->
[概念自测]{.kicker}

<!--en:b57533e0-->
检验你对数值稳定性与实现陷阱的理解：

<!--en:6c7c51ec-->
1. **极端负 logit**：在 `float32` 中，未平移的从零实现 `softmax` 对 $\mathbf{o} = (-1000, -1000, -1000)$ 返回什么？平移公式又返回什么？

<!--en:fd9b1fd9-->
2. **双重 softmax 缺陷**：若开发者误在 `forward` 末尾加了 `softmax` 再传入框架交叉熵损失，对 $q = 10$ 个类别，即使模型预测出确定性独热向量 $\mathbf{p} = (1, 0, \ldots, 0)$，损失最低能降到多少？

<!--en:bb7ab0bf-->
3. **词表规模扩展**：在隐藏层大小 $d = 1024$、批量大小 $n = 256$、词表 $q = 10^6$ 个词元的语言模型中，输出权重矩阵 $\mathbf{W} \in \mathbb{R}^{d \times q}$ 和 logit 矩阵 $\mathbf{O} \in \mathbb{R}^{n \times q}$ 各占多少 `float32` 显存？

<!--en:4520b9d0-->
**答案**：**(1)** 未平移时三项均有 $\exp(-1000) = 0.0$，得 $0.0 / 0.0 = \texttt{NaN}$；减去 $o_{\max} = -1000$ 得 $\mathrm{softmax}(0, 0, 0) = (1/3, 1/3, 1/3)$。**(2)** 将 $\mathbf{p} = (1, 0, \ldots, 0)$ 代入 $-\log\mathrm{softmax}(\mathbf{p})_1$ 得 $-\log(e^1 / (e^1 + 9e^0)) = \log(e + 9) - 1 \approx 1.46\text{ nats}$，训练损失无法低于 $1.46$。**(3)** $\mathbf{W}$ 占 $1024 \times 10^6 \times 4\text{ B} \approx 4.10\text{ GB}$，单批 logit $\mathbf{O}$ 占 $256 \times 10^6 \times 4\text{ B} \approx 1.02\text{ GB}$。

<!--en:22841c4a-->
::: {.slide title="小结：从零实现与简洁实现对比"}

<!--en:27de615d-->
[本节小结]{.kicker}

<!--en:2b5426fe-->
| 组件 | 从零实现 | 简洁框架实现 |

<!--en:9a3d2473-->
| **参数** | 手动定义 $\mathbf{W} \in \mathbb{R}^{784\times 10},\; \mathbf{b} \in \mathbb{R}^{10}$（$7{,}850$ 参数） | 含 $10$ 个输出的内置线性层 |

<!--en:1539197a-->
| **前向输出** | 概率矩阵 $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{X}\mathbf{W}+\mathbf{b})$ | 原始 logit 矩阵 $\mathbf{O} = \mathbf{X}\mathbf{W}+\mathbf{b}$（无 softmax） |

<!--en:bcf416da-->
| **交叉熵损失** | $-\log \max(\hat{Y}_{i, y_i}, 10^{-12})$（截断索引） | 融合 LogSumExp：$o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$ |

<!--en:6ab12091-->
| **数值稳定性** | $o > 88.7$ 上溢；下溢截断令梯度归零 | 免受上溢与下溢影响；精确梯度 $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$ |

<!--en:ad434712-->
| **`Classifier` 基类** | 记录验证 `'loss'` 与 `'acc'`；默认 SGD 优化器 | 全书所有分类器原样继承 |

<!--en:cfa7ed9a-->
| **诊断**（$83\%$ 验证） | $10\times 10$ 混淆矩阵 $\mathbf{N} = \sum \mathbf{P}^\top\mathbf{Y}$ 与 $28\times 28$ 模板 | 混淆集中在轮廓重叠的 $4$ 种上装之间 |
