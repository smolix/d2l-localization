<!--en:135a254d-->
# softmax 回归

<!--en:b3568888-->
回归适用于回答“*多少*？”或“*几个*？”这类问题。但许多监督学习问题问的却是“*属于哪一类*？”：垃圾邮件过滤器将邮件分为两类，临床辅助工具在候选诊断中做出选择，而语言模型则从数万词表中预测下一个词元。

<!--en:d5763599-->
假设一家在线零售商要把商品照片分入十个服饰类别：T 恤、裤子、套衫、连衣裙、外套、凉鞋、衬衫、运动鞋、包和短靴。为什么不能把这些类别编号为 $1$ 到 $10$ 并直接套用线性回归？因为无序类别的整数编号只是任意名称，并非数值量：预测值 $5.5$ 会把一张照片放在外套和凉鞋的正中间，而且平方误差对把 T 恤（$1$）误判为短靴（$10$）的惩罚，会是误判为裤子（$2$）的 $81$ 倍。此外，即便最终只需要*硬分配*（hard assignment，只选一个类别），我们也几乎总是希望模型输出*软分配*（soft assignment，为每个候选类别给出校准后的概率），以便下游决策权衡置信度与误判代价。

<!--en:398e0bfc-->
*softmax 回归*（softmax regression，又称*多项逻辑回归*，multinomial logistic regression）干净利落地解决了这两个问题：它为每个类别计算一个仿射分数，再通过 softmax 算子将这些分数映射为合法的概率分布。沿用 :numref:`sec_linear_regression` 的最大似然思路，最小化观测类别的负对数似然即得到*交叉熵损失*（cross-entropy loss）。

<!--en:91e0cf09-->
## 模型

<!--en:6a6c23aa-->
### 类别标签

<!--en:cd94455b-->
先从一个具体的 $2 \times 2$ 灰度图像分类问题入手，它包含四个标量像素特征 $x_1, x_2, x_3, x_4$ 和三个类别：猫（$1$）、鸡（$2$）和狗（$3$）。一般地，当共有 $q$ 个类别时，样本的标签是一个整数 $y \in \{1, \ldots, q\}$。

<!--en:5d33f1c5-->
为了表示无序类别而不强加虚假的数值顺序，统计学家使用*独热编码*（one-hot encoding）：一个向量 $\mathbf{y} \in \{0, 1\}^q$，仅在真实类别对应的分量上取 $1$（$y_y = 1$），其余分量均为 $0$。在三分类示例中，猫对应 $(1, 0, 0)$，鸡对应 $(0, 1, 0)$，狗对应 $(0, 0, 1)$。此时任意两个不同类别之间的欧氏距离都相等，均为 $\sqrt{2}$，而且 $\mathbf{y}$ 本身就是一个合法的概率分布——将全部概率质量集中在真实类别上的退化分布——可以直接与模型预测的概率分布 $\hat{\mathbf{y}}$ 比较。（公式中使用从 $1$ 开始的类别索引 $y$ 和独热向量 $\mathbf{y}$；Python 代码中则直接存储从 $0$ 开始的整数索引。）

<!--en:b17f8902-->
### 线性分数

<!--en:9ef9269c-->
为了同时为全部 $q$ 个类别打分，softmax 回归为每个类别 $j \in \{1, \ldots, q\}$ 分配各自的输入特征仿射函数。记 $w_{kj}$ 为连接特征 $k$ 与类别 $j$ 的权重，$b_j$ 为类别 $j$ 的偏置，我们的 $2 \times 2$ 图像分类器计算三个未规范化的分数（*logit*，对数几率，即未规范化的预测分数）：

<!--en:4f63acd4-->
从神经网络的视角看（:numref:`fig_softmaxreg`），softmax 回归是一个具有 $d$ 个输入和 $q$ 个输出单元的单层全连接网络（共 $d \cdot q$ 个权重和 $q$ 个偏置）。

<!--en:027d9525-->
![作为单层全连接神经网络的 softmax 回归。每个输入 $x_k$ 通过权重 $w_{kj}$ 连接到每个输出 logit $o_j$。](../img/softmaxreg.svg)

<!--en:c266ab95-->
将权重整理为矩阵 $\mathbf{W} \in \mathbb{R}^{d \times q}$（每行对应一个特征，每列 $\mathbf{w}_j \in \mathbb{R}^d$ 对应一个类别），偏置整理为 $\mathbf{b} \in \mathbb{R}^q$，输入 $\mathbf{x} \in \mathbb{R}^d$ 对应的 logit 向量可紧凑地写作

<!--en:15a1670a-->
其中 $o_j = \mathbf{w}_j^\top \mathbf{x} + b_j$。对于 :numref:`sec_fashion_mnist` 中要分类的 $28 \times 28$ Fashion-MNIST 服饰图像，$d = 784$ 且 $q = 10$，共有 $7{,}840$ 个权重和 $10$ 个偏置。

<!--en:d9d9a684-->
### softmax 运算

<!--en:ea21d0bc-->
假设线性层对猫、鸡和狗输出的 logit 为 $\mathbf{o} = (1.0, 2.2, 0.3)$。鸡的分数最高，但原始 logit 并不是概率：它们的和为 $3.5$ 而非 $1$，且仿射分数既可能为负也可能大于 $1$。为了把任意实向量 $\mathbf{o} \in \mathbb{R}^q$ 转换为合法的概率分布 $\hat{\mathbf{y}}$（$q$ 个和为 $1$ 的正数），同时保持分数的排序不变，*softmax* 函数对每个 logit 取指数再除以它们的总和：

<!--en:7b347046-->
对 $\mathbf{o} = (1.0, 2.2, 0.3)$，取指数得 $(2.72, 9.03, 1.35)$，总和为 $13.09$，从而 $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$：鸡的预测概率为 $69\%$。由于 $\exp$ 严格单调递增，softmax 保持 logit 的大小顺序不变，因此最可能的类别始终是 logit 最大的类别：

<!--en:80340f80-->
推理阶段，如果只需要排名第一的预测类别，完全可以跳过指数运算，直接取 $\operatorname{argmax}_j o_j$。

<!--en:f3bed626-->
为什么选用指数函数而非其他正值递增函数？因为指数函数把加法变成乘法，从而赋予 softmax 三条基础性质：

<!--en:b6f95ccb-->
1. **平移不变性（只有 logit 之差起作用）**：给 $\mathbf{o}$ 的每个元素加上任意标量常数 $c$，会使 :eqref:`eq_softmax_y_and_o` 的分子和分母同时乘以 $\exp(c)$，概率保持不变：$\mathrm{softmax}(\mathbf{o} + c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$。等价地，任意两个 logit 之差等于对应预测概率的对数几率比：
   $$o_i - o_j = \log \frac{\hat{y}_i}{\hat{y}_j}.$$
   在上面的例子中，$o_2 - o_1 = 1.2$，因此鸡的概率是猫的 $e^{1.2} \approx 3.3$ 倍（$0.69 / 0.21$）。平移不变性还提供了一项关键的数值保护（:numref:`sec_softmax_scratch`）：取指数前先减去 $o_{\max} = \max_k o_k$，既不改变结果，又能防止浮点数上溢。

<!--en:929d9656-->
2. **$q = 2$ 时退化为逻辑回归**：当只有两类时，概率仅取决于单一差值 $o = o_1 - o_2$：
   $$\hat{y}_1 = \frac{\exp(o_1)}{\exp(o_1) + \exp(o_2)} = \frac{1}{1 + \exp(-o)} = \sigma(o),$$
   :eqlabel:`eq_softmax_to_sigmoid`
   其中 $\sigma(o)$ 是*逻辑 sigmoid*（logistic sigmoid）函数。因此二元 softmax 回归与经典的*逻辑回归*（logistic regression）完全等价，而 $o = \log(\hat{y}_1 / \hat{y}_2)$ 正是对数几率（log-odds）——这也是 *logit* 一词的历史由来。

<!--en:6a5d56b2-->
3. **最大似然下的简洁梯度**：正如下文所示，softmax 中的指数与似然中的对数相抵消，使损失梯度化简为残差 $\hat{\mathbf{y}} - \mathbf{y}$。

<!--en:5573628b-->
### 小批量向量化

<!--en:1b95bf4d-->
为了对含 $n$ 个样本、$d$ 个特征的小批量做向量化计算，我们将输入堆叠为 $\mathbf{X} \in \mathbb{R}^{n \times d}$，权重整理为 $\mathbf{W} \in \mathbb{R}^{d \times q}$，偏置整理为 $\mathbf{b} \in \mathbb{R}^{1 \times q}$：

<!--en:ddba6205-->
其中 $\mathbf{b}$ 沿 $\mathbf{O} \in \mathbb{R}^{n \times q}$ 的 $n$ 行广播，$\mathrm{softmax}$ *按行*施加（对 $\mathbf{O}$ 取指数，并将每行除以其各自的行和）。

<!--en:0b8f65ec-->
### 决策区域

<!--en:a53de328-->
由于 softmax 保持仿射 logit $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ 的排序不变，softmax 回归将输入空间 $\mathbb{R}^d$ 划分为平直边界面围成的凸多面体（:numref:`fig_mdl-clf-decision-regions`）。类别 $j$ 在所有满足 $o_j \geq o_k$（对所有 $k \neq j$）的区域胜出，这恰好是 $q - 1$ 个半空间 $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \geq 0$ 的交集；相邻类别沿其两个 logit 相等的超平面相接。与线性回归一样，类别之间的边界始终是*平直*超平面；要刻画弯曲或非凸的决策区域，则需要隐藏层（:numref:`chap_perceptrons`）。

<!--en:c4d2f670-->
![softmax 回归在 $\mathbb{R}^2$ 中的决策区域。左：三分类时，平面被划分为三个凸区域，沿成对 logit 相等的直线相接。右：二分类时，等概率线 $\hat{y}_1 = \sigma(o)$ 是垂直于 $\mathbf{w}_1 - \mathbf{w}_2$ 的平行直线，决策边界位于 $\hat{y}_1 = 1/2$。](../img/mdl-clf-decision-regions.svg)

<!--en:35de5731-->
注意这里的核心结构假设：每个样本从*无序*集合中*恰好属于一个*类别。当同一输入可以同时带有多个标签时（*多标签分类*，multi-label classification），应为每个标签使用独立的二元 sigmoid，而非彼此竞争的 softmax :cite:`Tsoumakas.Katakis.2007`；当类别具有自然排序时（*序数回归*，ordinal regression），则可采用专门的阈值模型利用这种顺序 :cite:`Moon.Smola.Chang.ea.2010`。

<!--en:f85d63ca-->
## 交叉熵损失

<!--en:73a5f16e-->
### 最大似然

<!--en:bec5e510-->
如何度量预测概率分布 $\hat{\mathbf{y}}$ 与观测标签 $y$ 之间的差异？遵循 :numref:`sec_linear_regression` 的最大似然原则，我们将 $\hat{y}_j = P(y = j \mid \mathbf{x})$ 解释为类别 $j$ 的条件概率。借助独热向量 $\mathbf{y} \in \{0, 1\}^q$，赋予观测类别 $y$ 的概率可写作

<!--en:b1575305-->
在 $n$ 个独立训练样本上，负对数似然是各样本损失之和：

<!--en:dc041fe5-->
这一目标函数就是*交叉熵损失*。注意它的性质：

<!--en:c4f1123c-->
- 由于 $\hat{y}_y \in (0, 1)$，恒有 $l(\mathbf{y}, \hat{\mathbf{y}}) > 0$。当 $\hat{y}_y \to 1$ 时它趋近 $0$，当 $\hat{y}_y \to 0$ 时发散至 $+\infty$（严厉惩罚高置信度的误判）。

<!--en:57d1ba10-->
- 对于 logit 为 $(1.0, 2.2, 0.3)$、概率为 $(0.21, 0.69, 0.10)$ 的图像，若真实标签是鸡（$y = 2$），损失为 $-\log 0.69 \approx 0.37$ 奈特；若图像实际是狗（$y = 3$），损失跃升至六倍，达到 $-\log 0.10 \approx 2.30$ 奈特。

<!--en:699278a4-->
### 梯度

<!--en:1502b2dc-->
我们来对交叉熵损失关于 logit $\mathbf{o}$ 求导。将 :eqref:`eq_softmax_y_and_o` 代入 :eqref:`eq_l_cross_entropy` 并利用 $\sum_{j=1}^q y_j = 1$，即可直接用 $\mathbf{o}$ 表示损失：

<!--en:7e4d9d6c-->
第一项 $\log \sum_{k=1}^q \exp(o_k)$ 是 *log-sum-exp* 函数——它是 $\max_k o_k$ 的光滑凸上界，超出 $\max_k o_k$ 至多 $\log q$（见练习 :exref:`ex_softmax-regression-realsoftmax`）。对 $o_j$ 求导可得

<!--en:416e2b45-->
正如平方损失下的线性回归，**关于自然参数 $\mathbf{o}$ 的梯度就是预测减去观测，即 $\hat{\mathbf{y}} - \mathbf{y}$**（这是指数族广义线性模型的普遍性质，见 :numref:`subsec_mdl-glm`）。对于鸡的图像（$\mathbf{y} = (0, 1, 0)$），$\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$：一步梯度下降会抬高鸡的 logit，同时严格按各竞争类别误占的概率质量压低猫和狗的 logit。通过 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ 应用链式法则，关于 $\mathbf{W}$ 的小批量梯度为 $\frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}} - \mathbf{Y})$，且损失关于 $(\mathbf{W}, \mathbf{b})$ 全局*凸*（其关于 $\mathbf{o}$ 的海森矩阵恰好是按 $\hat{\mathbf{y}}$ 采样类别的协方差矩阵，见练习 :exref:`ex_softmax-regression-hessian`）。

<!--en:b7ba2bb7-->
| | 线性回归 | softmax 回归 |

<!--en:cff595fd-->
| **目标** | 连续值 $y \in \mathbb{R}$ | 类别 $y \in \{1, \ldots, q\}$，独热向量 $\mathbf{y}$ |

<!--en:7393411a-->
| **预测** | $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ | $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{W}^\top \mathbf{x} + \mathbf{b})$ |

<!--en:43f0cefc-->
| **概率模型** | 高斯分布 $\mathcal{N}(\hat{y}, \sigma^2)$ | 类别分布 $\mathrm{Cat}(\hat{\mathbf{y}})$ |

<!--en:8b4b51c2-->
| **损失（负对数似然）** | $\frac{1}{2}(\hat{y} - y)^2$ | $-\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$ |

<!--en:18bf6173-->
| **梯度** | $\hat{y} - y$（关于 $\hat{y}$） | $\hat{\mathbf{y}} - \mathbf{y}$（关于 $\mathbf{o}$） |

<!--en:f00586c1-->
### 熵与交叉熵

<!--en:d6790b02-->
*交叉熵*一词源于 Claude Shannon 的信息论（:numref:`sec_mdl-information_theory`）。当概率为 $p$ 的结果发生时，Shannon 将其*惊异*（surprisal，即信息量）定义为 $-\log p$（用自然对数时单位为*奈特*，用 $\log_2$ 时单位为*比特*，其中 $1\textrm{ nat} = 1/\log 2 \approx 1.44\textrm{ bits}$）。对于 $q$ 个类别上的真实分布 $\mathbf{p} = (p_1, \ldots, p_q)$，期望惊异即为其*熵*（entropy）：

<!--en:a40ac07f-->
其取值范围为 $0$（某一结果必然发生）到 $\log q$（全部 $q$ 个结果等概率发生）。如果观察者改用针对模型分布 $\hat{\mathbf{p}}$ 优化的编码来编码来自 $\mathbf{p}$ 的结果，平均码长（即期望惊异）便是*交叉熵*（cross-entropy）：

<!--en:b3653eaa-->
由 *Gibbs 不等式*（Gibbs' inequality），$H(\mathbf{p}, \hat{\mathbf{p}}) \geq H(\mathbf{p})$，当且仅当 $\hat{\mathbf{p}} = \mathbf{p}$ 时取等号（两者之差为 Kullback–Leibler 散度 $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = H(\mathbf{p}, \hat{\mathbf{p}}) - H(\mathbf{p}) \geq 0$）。将 $H(\mathbf{p}, \hat{\mathbf{p}})$ 与 :eqref:`eq_l_cross_entropy` 对比可见，单样本损失 $l(\mathbf{y}, \hat{\mathbf{y}}) = H(\mathbf{y}, \hat{\mathbf{y}})$ 正是经验标签分布 $\mathbf{y}$ 与预测分布 $\hat{\mathbf{y}}$ 之间的交叉熵。更妙的是，当输入本身存在歧义时——例如一张模糊照片有 $60\%$ 可能是衬衫、$40\%$ 可能是 T 恤——Gibbs 不等式保证了：当且仅当模型报告真实的校准概率 $(0.6, 0.4)$ 而非盲目自信的猜测时，期望交叉熵损失才唯一达到最小。

<!--en:59a25acf-->
## 准确率与置信度

<!--en:0fc2b5f0-->
### 错误率

<!--en:a41b981a-->
尽管我们用*准确率*（accuracy，或*错误率* $= 1 - \textrm{accuracy}$）评估分类器，却无法直接对 0–1 错误求导来训练。定义一个样本的*间隔*（margin）为真实类别的 logit 减去最高的竞争类别 logit：

<!--en:4897186e-->
分类器预测错误（$m < 0$）还是正确（$m > 0$）取决于关于 $m$ 的不连续阶跃函数（:numref:`fig_mdl-clf-margin-losses`），其导数在处处存在的位置均为零，导致梯度下降得不到任何学习信号。交叉熵用光滑、严格递减的凸替代损失（$q = 2$ 时为 $\log(1 + e^{-m})$）取代了平坦阶跃，它在除以 $\log 2$ 以比特度量时构成 0–1 错误的上界，并为每个样本提供非零梯度。

<!--en:80eca7e9-->
![0–1 分类错误与二分类交叉熵损失（单位为比特，$\log_2(1 + e^{-m})$）随间隔 $m = o_y - \max_{j \neq y} o_j$ 的变化。](../img/mdl-clf-margin-losses.svg)

<!--en:0ae5391e-->
### 校准与温度

<!--en:10acf908-->
注意 :numref:`fig_mdl-clf-margin-losses` 中光滑曲线的一个后果：即使在 $m > 0$ 且分类决策已经正确之后，交叉熵仍会继续下降。如果训练数据集*线性可分*（linearly separable），即存在 $(\mathbf{W}, \mathbf{b})$ 将每个训练样本都正确分类（对所有 $i$ 有 $m^{(i)} > 0$），那么把 $(\mathbf{W}, \mathbf{b})$ 乘以任意缩放因子 $c > 1$ 都会使每个间隔放大 $c$ 倍，让训练损失无界地趋近于零（见练习 :exref:`ex_softmax-regression-separable`），在不移动决策边界的情况下把所有预测概率推向 $0$ 和 $1$。

<!--en:6c19b57a-->
更一般地，在施加 softmax 之前，将所有 logit 除以正的*温度*（temperature）$T > 0$，

<!--en:26c6de6a-->
会在 $T \to 0$ 时使分布尖锐化并趋近独热 argmax，在 $T \to \infty$ 时使其平坦化并趋近均匀分布 $(1/q, \ldots, 1/q)$（:numref:`fig_mdl-clf-temperature`），同时不改变 logit 的排序（因而不改变分类器准确率）。训练好的模型所预测的概率是否与真实经验准确率一致（即*校准*，calibration），是一个需要在留出数据上检验的经验问题，我们将在 :numref:`sec_classification` 中展开测试。

<!--en:fca0e31e-->
![logit $\mathbf{o} = (1.0, 2.2, 0.3)$ 在三个温度下的 softmax 概率：$T = 0.25$（尖锐）、$T = 1$（标准 softmax）和 $T = 4$（近乎均匀）。](../img/mdl-clf-temperature.svg)

<!--en:30ac03ff-->
## 小结

<!--en:3462b89d-->
softmax 回归为每个类别计算一个仿射 logit $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$，并将其归一化为概率 $\hat{y}_j = \exp(o_j)/\sum_k \exp(o_k)$，从而预测无序离散类别，将输入空间划分为由超平面界定的凸多面体决策区域。由于 softmax 算子仅取决于成对 logit 之差 $o_i - o_j = \log(\hat{y}_i/\hat{y}_j)$，它对 $\mathbf{o}$ 的统一平移保持不变，并在 $q = 2$ 时退化为二元逻辑回归。最大化独热目标 $\mathbf{y}$ 的类别似然得到凸的交叉熵损失 $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$，它是 0–1 分类错误的光滑上界，其关于 logit 的梯度化简为残差 $\hat{\mathbf{y}} - \mathbf{y}$。将 logit 除以温度 $T > 0$ 可在确定性 argmax 与均匀分布之间调节预测置信度，且不改变类别排序或准确率。

<!--en:2294243a-->
## 练习

<!--en:82caaca3-->
1. **softmax 与 sigmoid**。由 :eqref:`eq_softmax_to_sigmoid` 可知，逻辑回归就是去掉一个冗余 logit 的二分类 softmax 回归。一位同事交给你一个已拟合的逻辑回归模型 $P(y = 1 \mid x) = \sigma(\hat\beta_0 + \hat\beta_1 x)$，其中 $\hat\beta_0 = 2$ 且 $\hat\beta_1 = -1$。
    1. 刻画所有对任意 $x$ 都与该逻辑回归模型预测一致的二分类 softmax 系数 $(w_1, b_1)$ 和 $(w_2, b_2)$，并指出满足 $o_2 \equiv 0$ 的那一组。
    1. 证明在二分类 softmax 模型的交叉熵损失上执行梯度下降永远不会改变 $w_1 + w_2$ 或 $b_1 + b_2$。假设梯度下降在同事的训练数据上从 $w_1 = w_2 = b_1 = b_2 = 0$ 出发，收敛到复现该逻辑回归模型的系数，求出它最终到达的那一组系数。

    *改编自 James、Witten、Hastie 和 Tibshirani，[An Introduction to Statistical Learning](https://www.statlearning.com/)，Exercise 4.12。*

<!--en:727f8afa-->
1. **softmax 的海森矩阵**。如 :numref:`subsec_softmax_and_derivatives` 所示，将交叉熵损失写作关于 logit 的函数 $l(\mathbf{y}, \mathbf{o}) = g(\mathbf{o}) - \mathbf{y}^\top \mathbf{o}$，其中 $g(\mathbf{o}) = \log \sum_k \exp(o_k)$。
    1. 计算海森矩阵 $\partial^2_{\mathbf{o}}\, l(\mathbf{y}, \mathbf{o})$，并证明它不依赖于 $\mathbf{y}$。
    1. 设 $\mathbf{e}_Y$ 是按 $\mathrm{softmax}(\mathbf{o})$ 采样的类别 $Y$ 对应的独热向量。计算 $\mathbf{e}_Y$ 的协方差矩阵，并证明它等于上一步求得的海森矩阵。
    1. 由此得出结论：$g$ 是凸函数，且交叉熵损失关于 logit 是凸函数。
   :exlabel:`ex_softmax-regression-hessian`

<!--en:9bc244ce-->
1. **Bradley–Terry 模型**。[Bradley–Terry 模型](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model) :cite:`Bradley.Terry.1952` 用逻辑模型刻画偏好。用户在苹果和橙子之间做选择时，选中每项的概率由两个分数 $o_{\textrm{apple}}$ 和 $o_{\textrm{orange}}$ 的 softmax 给出。现在加入一个“两者都不选”的默认选项，其分数固定为 $o_{\textrm{none}} = 0$。
    1. 分别在不含默认选项和含默认选项的情况下，判断给 $o_{\textrm{apple}}$ 和 $o_{\textrm{orange}}$ 加上同一常数是否会改变选择概率，并得出每种模型中观测选择能够确定哪些分数。
    1. 比较不含默认选项与含默认选项时的比值 $P(\textrm{apple}) / P(\textrm{orange})$。描述一种真实用户不会保持该比值不变的选择场景。

<!--en:7e67f4b0-->
1. **log-sum-exp 函数**。函数 $\mathrm{lse}(a, b) = \log(\exp(a) + \exp(b))$ 是 :numref:`subsec_softmax_and_derivatives` 中二元情形的 log-sum-exp，其梯度就是 $(a, b)$ 的 softmax。
    1. 证明
       $$\max(a, b) < \mathrm{lse}(a, b) \leq \max(a, b) + \log 2,$$
       且右侧等号当且仅当 $a = b$ 时成立，并证明它与 $\max(a, b)$ 的差距可以任意小。提示：不失一般性设 $b = 0$ 且 $a \geq 0$。
    1. 证明对任意 $\lambda > 0$ 有
       $$\max(a, b) < \lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \leq \max(a, b) + \lambda^{-1} \log 2,$$
       并由此推知当 $\lambda \to \infty$ 时 $\lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \to \max(a, b)$。
    1. 构造类似的光滑最小值函数。
    1. 将定义和两个界推广到 $q$ 个数，证明与 $\max_i a_i$ 的差距至多为 $\log q$。
   :exlabel:`ex_softmax-regression-realsoftmax`

<!--en:d05ef142-->
1. **温度**。设 $P = \mathrm{softmax}(\mathbf{o})$，温度为 $T$ 时的分布为 $\mathrm{softmax}(\mathbf{o}/T)$。假设再取另一个分布 $Q$，满足 $Q(i) \propto P(i)^\alpha$（$\alpha > 0$）。
    1. 温度加倍对应怎样的 $\alpha$？温度减半又对应怎样的取值？
    1. 假设 $q$ 个 logit 中恰好有 $s$ 个达到最大值。求 $T \to 0$ 时 $\mathrm{softmax}(\mathbf{o}/T)$ 的极限。
    1. 设 $\bar{o} = \frac{1}{q}\sum_j o_j$ 为平均 logit。证明当 $T$ 较大时有
       $$\mathrm{softmax}(\mathbf{o}/T)_i = \frac{1}{q} + \frac{o_i - \bar{o}}{qT} + O(T^{-2}).$$
    1. 温度缩放在固定分类器 logit 的前提下，通过最小化留出集上的交叉熵来拟合单个 $T$。证明该交叉熵是关于 $\beta = 1/T$ 的凸函数，从而该拟合是一个一维凸优化问题。提示：利用练习 :exref:`ex_softmax-regression-hessian` 中 $g$ 的凸性。
   :exlabel:`ex_softmax-regression-temperature`

<!--en:16f1b8ea-->
1. **线性可分数据**。● 假设某组参数 $(\mathbf{W}, \mathbf{b})$ 将每个训练样本都无平局地正确分类：对每个样本，真实类别的 logit 严格大于其余所有 logit。考虑缩放参数 $(c\mathbf{W}, c\mathbf{b})$（$c > 0$）。
    1. 证明每个训练样本的交叉熵损失随 $c$ 增大而严格递减，并在 $c \to \infty$ 时趋于 $0$。
    1. 由此得出结论：训练损失没有极小点，且任何使训练损失趋于 $0$ 的参数序列范数都无界。
    1. 在训练损失中加入 :numref:`sec_weight_decay` 的权重衰减惩罚（同时作用于权重和偏置）$\frac{\lambda}{2}(\|\mathbf{W}\|^2 + \|\mathbf{b}\|^2)$（$\lambda > 0$）。证明带惩罚损失存在极小点。
   :exlabel:`ex_softmax-regression-separable`

<!--en:8b1b1974-->
1. **概率上的平方误差**。除了交叉熵，也可以用平方损失 $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|^2$ 将预测概率拟合到独热标签。
    1. 证明 softmax 的导数为 $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}(j = k) - \hat{y}_j)$，并据此计算平方损失关于 logit 的梯度。
    1. 对二分类情形，将两种损失都写作间隔 $m$ 的函数，并求它们关于 $m$ 的导数。证明当 $m \to -\infty$（即高置信度误判）时，平方损失的导数趋于 0，而交叉熵的导数趋于 $-1$。
    1. 解释这一差异对训练初期做出高置信度错误预测的模型意味着什么。

<!--en:737c4e99-->
1. [code] **Gumbel-max 技巧**。● 假设标签按如下方式生成：给每个 logit 加上独立噪声，并报告扰动后分数最大的类别 $y = \operatorname*{argmax}_i \, (o_i + \gamma_i)$。高斯噪声对应 probit 模型，其类别概率没有闭式解；而另一种噪声分布能精确复现 softmax 概率。设 $\gamma_1, \ldots, \gamma_q$ 独立同分布地抽自标准 [Gumbel 分布](https://en.wikipedia.org/wiki/Gumbel_distribution)，其累积分布函数为 $P(\gamma \leq z) = \exp(-\exp(-z))$。
    1. 证明 $P(o_k + \gamma_k \leq z) = \exp(-\exp(o_k)\exp(-z))$。
    1. 证明 $P\left(\operatorname{argmax}_i \, (o_i + \gamma_i) = k\right) = \mathrm{softmax}(\mathbf{o})_k$。提示：对 $o_k + \gamma_k$ 的取值取条件，并做换元 $u = \exp(-z)$。
    1. 由此推知，缩放噪声 $\gamma_i \mapsto T\gamma_i$ 即等价于从 $\mathrm{softmax}(\mathbf{o}/T)$ 采样。
    1. 数值验证你的结论：对 $\mathbf{o} = (1.0, 2.2, 0.3)$ 和 $T \in \{0.25, 1, 4\}$，抽取 $10^5$ 个 $\operatorname{argmax}_i (o_i + T\gamma_i)$ 样本，确认标签频率在蒙特卡罗误差范围内与 $\mathrm{softmax}(\mathbf{o}/T)$ 一致。
   :exlabel:`ex_softmax-regression-gumbel-max-trick`

<!--en:50084103-->
[讨论](https://d2l.discourse.group/t/46)

<!--en:36f0b13e-->
softmax 回归：用于类别概率的线性模型<br>**独热编码 · 仿射 logit · softmax · 平移不变性 · 交叉熵 · $\hat{\mathbf{y}} - \mathbf{y}$ 梯度 · 温度**

<!--en:51e06648-->
::: {.slide title="标量回归为何不适用于无序类别"}

<!--en:d152545d-->
[动机与失效模式]{.kicker}

<!--en:030ddbb0-->
用连续标量回归将服饰照片分为 $q = 10$ 个无序类别会立刻失效：

<!--en:1e6a103a-->
- **任意度量顺序**：预测 $\hat{y} = 5.5$ 将照片置于外套（$5$）与凉鞋（$6$）正中，强加了虚假数值顺序。

<!--en:1f91e0b4-->
- **扭曲的平方误差惩罚**：在 $\frac{1}{2}(\hat{y} - y)^2$ 下，把 T 恤（$1$）误判为短靴（$10$）的代价是误判为裤子（$2$）的 $(10 - 1)^2 = 81\times$。

<!--en:f8880c0c-->
- **需要校准的概率分布**：下游决策需要覆盖全部 $q$ 个候选类别的完整概率向量 $\hat{\mathbf{y}} \in \Delta^q$。

<!--en:cf1d8eda-->
::: {.slide title="独热编码将类别表示为概率分布"}

<!--en:6aeaf080-->
[目标表示]{.kicker}

<!--en:7633bef6-->
考虑含四个像素特征 $(x_1, x_2, x_3, x_4)$、$q = 3$ 类（猫 $1$、鸡 $2$、狗 $3$）的 $2 \times 2$ 灰度图像：

<!--en:8ff99205-->
- **独热标签向量**：将类别 $y \in \{1, \ldots, q\}$ 编码为 $\mathbf{y} \in \{0, 1\}^q$（$y_y = 1$，其余为 $0$）：猫 $(1, 0, 0)$、鸡 $(0, 1, 0)$、狗 $(0, 0, 1)$。

<!--en:4014c6b7-->
- **对称单纯形顶点**：任意两不同类别的欧氏距离均为 $\|\mathbf{e}_i - \mathbf{e}_j\|_2 = \sqrt{2}$，消除人为顺序。

<!--en:4dc9e57d-->
- **存储约定**：公式用独热向量 $\mathbf{y} \in \{0, 1\}^q$；代码以 $O(1)$ 空间存整数索引 $y \in \{0, \ldots, q-1\}$。

<!--en:28932788-->
::: {.slide title="每个候选类别对应一个仿射分数（logit）"}

<!--en:21279914-->
[线性层]{.kicker}

<!--en:d750184d-->
softmax 回归为每个类别 $j \in \{1, \ldots, q\}$ 分配独立的权重向量 $\mathbf{w}_j \in \mathbb{R}^d$ 与偏置 $b_j \in \mathbb{R}$：

<!--en:a0a2f725-->
- **未规范化类别分数（logit）**：对输入 $\mathbf{x} \in \mathbb{R}^d$，类别 $j$ 得到仿射分数 $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$。

<!--en:db0b14f8-->
- **矩阵形式**：将各列 $\mathbf{w}_j$ 堆叠为 $\mathbf{W} \in \mathbb{R}^{d \times q}$、偏置为 $\mathbf{b} \in \mathbb{R}^q$，得：
  $$\mathbf{o} = \mathbf{W}^\top \mathbf{x} + \mathbf{b}$$

<!--en:45cff44f-->
- **参数量**：$2\times 2$ 图像（$d=4, q=3$）有 $4\times 3 + 3 = 15$ 个参数；$28\times 28$ Fashion-MNIST 图像（$d=784, q=10$）有 $7{,}840 + 10 = 7{,}850$ 个参数。

<!--en:051da6b3-->
::: {.slide title="softmax 算子将 logit 映射为概率"}

<!--en:2c199c46-->
[概率归一化]{.kicker}

<!--en:3cedb8df-->
**softmax** 算子对每个 logit 取指数再除以其配分和：

<!--en:0b0aa5ec-->
- **数值示例**：logit $\mathbf{o} = (1.0, 2.2, 0.3)$ 取指数得 $(2.72, 9.03, 1.35)$（和 $13.09$），给出 $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$。

<!--en:16ee7dbc-->
- **合法单纯形与保序性**：每个 $\hat{y}_j \in (0, 1)$，$\sum_j \hat{y}_j = 1$，且 $\operatorname{argmax}_j \hat{y}_j = \operatorname{argmax}_j o_j$。

<!--en:e1392bd8-->
::: {.slide title="平移不变性与对数几率比"}

<!--en:c0b4c506-->
[softmax 的结构性质]{.kicker}

<!--en:172408ed-->
指数将加法平移转化为可约去的公因子：

<!--en:0af42c52-->
- **logit 之差即对数几率**：$o_i - o_j = \log(\hat{y}_i / \hat{y}_j)$，因此鸡（$2.2$）与猫（$1.0$）的概率比为 $e^{1.2} \approx 3.3\times$。

<!--en:830d2ff2-->
- **上溢保护**：减去 $c = \max_k o_k$ 使所有指数 $\le 0$，防止 `float32` 上溢（$o > 88.7$）。

<!--en:fc9c5e25-->
::: {.slide title="二分类 softmax 退化为逻辑回归"}

<!--en:59cb1be9-->
[与二元分类的联系]{.kicker}

<!--en:295d155f-->
当 $q = 2$ 时，平移不变性意味着两个概率仅取决于标量差 $o = o_1 - o_2$：

<!--en:4cd53c4e-->
- **等价于逻辑 sigmoid**：此处 $\sigma(o) = (1 + e^{-o})^{-1}$ 且 $\hat{y}_2 = 1 - \hat{y}_1 = \sigma(-o)$。

<!--en:5e011d26-->
- **冗余参数化**：参数 $(\mathbf{w}_1, b_1), (\mathbf{w}_2, b_2)$ 合并为单个差向量 $(\mathbf{w}_1 - \mathbf{w}_2, b_1 - b_2)$，对数几率为 $o = \log(\hat{y}_1 / \hat{y}_2)$。

<!--en:b9f2713f-->
::: {.slide title="小批量上的 softmax 向量化"}

<!--en:aea699a2-->
[批量矩阵形式]{.kicker}

<!--en:05d61d2a-->
代码中通过单次 GEMM 加按行 softmax 处理含 $n$ 个样本、$d$ 个特征的小批量：

<!--en:3db3eec2-->
- **张量形状**：$\mathbf{X} \in \mathbb{R}^{n \times d}$ 乘以 $\mathbf{W} \in \mathbb{R}^{d \times q}$ 再加上广播的 $\mathbf{b} \in \mathbb{R}^{1 \times q}$ 得到 $\mathbf{O} \in \mathbb{R}^{n \times q}$。

<!--en:40a5e5f4-->
- **按行归一化**：每行 $i$ 除以其配分和 $\sum_{k=1}^q \exp(O_{ik})$（`axis=1, keepdims=True`）。

<!--en:eca08435-->
::: {.slide title="softmax 决策区域的几何"}

<!--en:a376ac07-->
[线性决策边界]{.kicker}

<!--en:2387ae60-->
softmax 保持 logit 排序，因此类别 $j$ 在所有 $k \neq j$ 满足 $o_j \ge o_k$ 处胜出：

<!--en:9a9bdfdf-->
- **半空间交集**：$o_j \ge o_k$ 展开为 $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \ge 0$，各决策区域均为 $q - 1$ 个半空间相交构成的平直**凸多面体**。

<!--en:fec20a2a-->
- **成对超平面边界**：相邻类别 $j$ 与 $k$ 沿 logit 相等的平直超平面（$o_j = o_k$）相接。

<!--en:cf1fd0c7-->
- **适用假设**：竞争型 softmax 假设类别*互斥且无序*（多标签任务为各标签用独立二元 sigmoid）。

<!--en:215f86e4-->
::: {.slide title="最大似然导出交叉熵损失"}

<!--en:8661b186-->
[损失的概率推导]{.kicker}

<!--en:979f3d60-->
在 $\hat{y}_j = P(y = j \mid \mathbf{x})$ 下观测到真实类别 $y$（独热向量 $\mathbf{y} \in \{0, 1\}^q$）的负对数似然即为**交叉熵损失**：

<!--en:f5b7b7f0-->
- **边界行为**：$\hat{y}_y \to 1$ 时 $l \to 0$，$\hat{y}_y \to 0$ 时发散至 $+\infty$，严厉惩罚自信误判。

<!--en:e0363296-->
- **$(0.21, 0.69, 0.10)$ 数值示例**：真实为鸡（$y = 2$）损失 $-\log 0.69 \approx 0.37\text{ nats}$；真实为狗（$y = 3$）跃升六倍至 $-\log 0.10 \approx 2.30\text{ nats}$。

<!--en:53e48b49-->
::: {.slide title="平方误差为何不适用于 softmax 概率"}

<!--en:cf6aff1d-->
[优化陷阱：严重误判时的梯度消失]{.kicker}

<!--en:c06df28a-->
在 softmax 输出上最小化平方误差 $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ 会在自信误判处停滞：

<!--en:430d20bf-->
- **softmax 雅可比矩阵饱和**：由于 $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}_{j=k} - \hat{y}_j)$ 含因子 $\hat{y}_k$，当 $\hat{y}_y \to 0$ 时 logit 导数趋零。

<!--en:0fe7cb75-->
- **交叉熵中对数消去指数**：二分类间隔 $m = o_y - o_{\text{other}} \ll 0$ 时，平方损失梯度 $-2\sigma(m)(1-\sigma(m))^2 \to 0$，而交叉熵梯度 $-(1-\sigma(m)) \to -1$ 仍提供完整恢复力。

<!--en:80ede376-->
::: {.slide title="log-sum-exp 形式与残差梯度"}

<!--en:b583b4e5-->
[精确梯度推导]{.kicker}

<!--en:e005eb53-->
通过 **log-sum-exp** 函数直接用 logit $\mathbf{o}$ 表示交叉熵：

<!--en:7c84373d-->
对 $o_j$ 求导即得精确残差向量：

<!--en:9da05788-->
- **预测减观测**：当 $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$ 且真实为鸡 $\mathbf{y} = (0, 1, 0)$ 时，$\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$ 抬高鸡并按比例压低竞争类别。

<!--en:6e109b2e-->
::: {.slide title="权重梯度与全局凸性"}

<!--en:65b1925a-->
[对参数的链式法则]{.kicker}

<!--en:d907fa48-->
通过 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ 反向传播得到小批量参数梯度：

<!--en:690f32bf-->
- **模板微调**：对单样本 $\mathbf{x}$，$-\nabla_{\mathbf{w}_j} l = (y_j - \hat{y}_j)\mathbf{x}$ 将真实类模板 $\mathbf{w}_y$ 拉近 $\mathbf{x}$，将竞争模板 $\mathbf{w}_{j \neq y}$ 推远。

<!--en:6533be40-->
- **全局凸性**：logit 海森矩阵 $\nabla^2_{\mathbf{o}}\, l = \mathrm{diag}(\hat{\mathbf{y}}) - \hat{\mathbf{y}}\hat{\mathbf{y}}^\top \succeq \mathbf{0}$ 是类别协方差矩阵，因此 $L(\mathbf{W}, \mathbf{b})$ 全局凸。

<!--en:07b3daa1-->
::: {.slide title="信息论视角：惊异、熵与 KL 散度"}

<!--en:aada7e2a-->
[为何称为交叉熵]{.kicker}

<!--en:88616b71-->
在 Shannon 信息论中，概率为 $p$ 的事件携带**惊异** $-\log p$：

<!--en:fa1a23c8-->
- **分解为熵加 KL 散度**：
  $$H(\mathbf{p}, \hat{\mathbf{p}}) = -\sum_{j=1}^q p_j \log \hat{p}_j = H(\mathbf{p}) + D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}})$$

<!--en:6f00544a-->
- **Gibbs 不等式**（$D_{\mathrm{KL}} \ge 0$）：因 $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = 0 \iff \hat{\mathbf{p}} = \mathbf{p}$，仅当预测概率匹配真实条件分布 $\hat{\mathbf{p}} = \mathbf{p}$ 时，期望交叉熵唯一最小（恰当评分规则）。

<!--en:6dd172eb-->
::: {.slide title="作为 0–1 错误光滑替代的交叉熵"}

<!--en:4912f6ba-->
[准确率与可微训练]{.kicker}

<!--en:72cb2216-->
定义样本的分类**间隔**为真实类 logit 减最高竞争 logit，$m = o_y - \max_{j \neq y} o_j$：

<!--en:31c11dd5-->
- **0–1 错误不可微**：$m < 0$ 时误判，$m > 0$ 时正确。该阶跃函数导数处处为 $0$，不提供梯度信号。

<!--en:011d2bcb-->
- **凸上界**：以比特计的二分类交叉熵 $\log_2(1 + e^{-m})$ 是 $0\text{--}1$ 错误的光滑严格递减凸上界。

<!--en:950c63bb-->
- **误判下界**：每个误判样本（$m \le 0$）至少产生 $\log 2 \approx 0.693\text{ nats}$（$1\text{ bit}$）交叉熵损失。

<!--en:e9b79c77-->
::: {.slide title="可分数据、无界权重与温度"}

<!--en:e803cd61-->
[置信度与决策边界]{.kicker}

<!--en:00b8df06-->
交叉熵在 $m > 0$ 时仍持续下降，即使全部决策已正确，最小化它仍会把预测概率推向 $0$ 和 $1$：

<!--en:48caf8af-->
- **线性可分数据上的权重失控**：若 $(\mathbf{W}, \mathbf{b})$ 将全部训练点分类正确（$m^{(i)} > 0$），令 $c \to \infty$ 缩放 $(c\mathbf{W}, c\mathbf{b})$ 可使损失无界趋于 $0$ 且不改变边界；权重衰减（$\frac{\lambda}{2}\|\mathbf{W}\|_F^2$）恢复有限极小点。

<!--en:2ab1d826-->
- **温度缩放**：softmax 前将 logit 除以 $T > 0$：
  $$\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T)$$
  $T \to 0$ 趋向 argmax，$T \to \infty$ 趋向 $(1/q, \ldots, 1/q)$，不改变 $\operatorname{argmax}_j o_j$ 或准确率。

<!--en:a7ef2c68-->
::: {.slide title="概念自测：softmax 不变性与交叉熵"}

<!--en:26a317d8-->
[概念自测]{.kicker}

<!--en:289f582b-->
根据 softmax 与交叉熵的性质解答以下三题：

<!--en:f8c9cf28-->
1. **平移不变性**：已知因 $e^2 \approx 7.39$ 有 $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$，求 $\mathrm{softmax}(102, 100, 100)$，以及类别 $1$ 的概率是类别 $2$ 的多少倍？

<!--en:99d4cc00-->
2. **诚实校准**（Gibbs 不等式）：对于 $60\%$ 为衬衫、$40\%$ 为 T 恤的模糊图像，哪种常值预测的期望交叉熵更低：$(0.6, 0.4)$ 还是 $(0.9, 0.1)$？

<!--en:bd9181db-->
3. **替代损失误判界**：若分类器在 $60{,}000$ 张训练图像上的平均交叉熵损失为 $0.10\text{ nats}$，它至多误判多少张训练图像？

<!--en:19bc6c25-->
**答案**：**(1)** 每个 logit 减去 $100$ 得 $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$，比值为 $e^{102-100} = e^2 \approx 7.39$。**(2)** $(0.6, 0.4)$ 给出 $H(\mathbf{p}) = -0.6\log 0.6 - 0.4\log 0.4 \approx 0.67\text{ nats}$，优于 $(0.9, 0.1)$ 的 $-0.6\log 0.9 - 0.4\log 0.1 \approx 0.98\text{ nats}$。**(3)** 总损失为 $60{,}000 \times 0.10 = 6{,}000\text{ nats}$，每次误判（$m \le 0$）至少消耗 $\log 2 \approx 0.693\text{ nats}$，因此至多 $6{,}000 / 0.693 \approx 8{,}656$ 次错误（$14.4\%$）。

<!--en:a25aa511-->
::: {.slide title="小结：softmax 回归核心要点"}

<!--en:27de615d-->
[本节小结]{.kicker}

<!--en:4a627f54-->
| 概念 | 数学形式 | 核心性质 / 实际作用 |

<!--en:3096746b-->
| **独热目标** | $\mathbf{y} \in \{0, 1\}^q,\; y_y = 1,\; \sum_j y_j = 1$ | 任意两类间距均为 $\sqrt{2}$；合法类别分布 |

<!--en:e01156b6-->
| **批量仿射 logit** | $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$ | $d \cdot q + q$ 个参数（Fashion-MNIST 上为 $7{,}850$）；边界为平直超平面 |

<!--en:d4656ee0-->
| **softmax 算子** | $\hat{y}_j = \exp(o_j) / \sum_{k=1}^q \exp(o_k)$ | 保序（$\operatorname{argmax} \hat{y}_j = \operatorname{argmax} o_j$）；平移不变（$\mathrm{softmax}(\mathbf{o}+c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$） |

<!--en:7550af2d-->
| **对数几率与 $q=2$ 极限** | $o_i - o_j = \log(\hat{y}_i / \hat{y}_j),\; \hat{y}_1 = \sigma(o_1 - o_2)$ | logit 之差即对数几率；二分类 softmax 等价于二元逻辑回归 |

<!--en:65d6bb54-->
| **交叉熵损失** | $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$ | 负对数似然；关于 $(\mathbf{W}, \mathbf{b})$ 凸；$0\text{--}1$ 错误上界（误判 $\ge \log 2$） |

<!--en:299a326f-->
| **logit 与权重梯度** | $\nabla_{\mathbf{o}} l = \hat{\mathbf{y}} - \mathbf{y},\; \nabla_{\mathbf{W}} L = \frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}}-\mathbf{Y})$ | 预测减目标；自信误判时梯度不消失（区别于平方误差） |

<!--en:76b48bf1-->
| **温度缩放** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T),\; T > 0$ | 调节置信度（$T \to 0$ 为 argmax，$T \to \infty$ 为均匀分布），不改变类别预测 |
