<!--en:768360f4-->
# 线性分类

<!--en:0bb62bb9-->
在 :numref:`chap_regression` 中，我们的目标是预测连续量，例如房屋售价。但许多任务要求预测的是离散类别：网店目录中的一张照片拍的是衬衫、外套或凉鞋，绝不可能是某种商品的“5.5”。如果只是把类别编号为 1 到 10 再套用线性回归，效果会非常糟糕——这会强行施加人为的顺序（仿佛套头衫正好介于裤子和连衣裙之间），同时也让模型无法表达经过校准的不确定性（“最可能是衬衫，也可能是套头衫”）。

<!--en:586df2de-->
令人欣慰的是，回归训练的几乎整套基础设施——小批量数据加载器、矢量化前向传播、自动微分和小批量 SGD——都可以直接沿用到*分类*（classification）任务中。需要改变的只有三个要素：用*独热向量*（one-hot vector）表示无序类别；为每个类别计算一个线性分数（*logit*，对数几率，即未规范化的预测分数）并通过 *softmax* 函数将其归一化为概率分布；用*交叉熵损失*（cross-entropy loss）取代平方误差（它由类别标签模型下的最大似然导出，正如平方误差源于高斯噪声）。本书中几乎所有神经分类器，一直到大语言模型，都以这个 softmax 层收尾，并在这一损失下训练。

<!--en:c5bbaa25-->
我们首先形式化定义 softmax 回归和交叉熵损失，推导其残差梯度 $\hat{\mathbf{y}} - \mathbf{y}$，并将其与 Shannon 的信息论联系起来（:numref:`sec_softmax`）。接着构建可复用的 `FashionMNIST` 图像流水线（:numref:`sec_fashion_mnist`），并给出 softmax 回归的从零开始实现与简洁实现（:numref:`sec_softmax_scratch`），利用混淆矩阵和学得的 $28 \times 28$ 模板诊断错误，同时借助融合的 log-sum-exp 损失解决浮点数上溢与下溢问题。

<!--en:3a0e3086-->
分类与回归差异最显著之处在于*评估*与*部署*，这也是本章后半部分的主题。当正例稀少或各类错误代价不等时，原始准确率会产生误导，由此引出精确率、召回率、代价敏感阈值以及校准诊断（:numref:`sec_classification`）。即使类别均衡，有限测试集也存在统计误差棒，反复复用测试集会不断削弱其效力，从而引出霍夫丁界、自适应过拟合与 Vapnik–Chervonenkis（VC）理论（:numref:`chap_classification_generalization`）。最后，:numref:`sec_environment-and-distribution-shift` 探讨部署数据偏离训练分布时的后果，并介绍基于重要性加权的协变量偏移校正、基于混淆矩阵的标签偏移估计，以及抵御失控反馈循环的方法。

<!--en:53a3d02e-->
用于分类的线性神经网络：从 logit 到可信决策<br>**独热标签 · softmax · 交叉熵 · Fashion-MNIST · 校准 · 泛化 · 分布偏移**

<!--en:f8833c6b-->
::: {.slide title="分类为何需要专属损失与诊断工具"}

<!--en:1f3b154f-->
[核心挑战]{.kicker}

<!--en:6846f0a9-->
预测无序离散类别（$y \in \{1, \ldots, q\}$）与连续回归在三个根本方面不同：

<!--en:a88f331f-->
- **任意整数编码扭曲几何**：将十类服饰编为 $1$ 到 $10$ 时，平方损失对 T 恤（$1$）$\to$ 短靴（$10$）的惩罚是 T 恤（$1$）$\to$ 裤子（$2$）的 $81\times$。

<!--en:8b78f045-->
- **原始准确率掩盖非对称失效**：在 $1\%$ 患病率下，永远预测*健康*可得 $99\%$ 准确率，却检出 $0\%$ 患者。

<!--en:3f28b9a2-->
- **测试集仅代表自身分布**：源域准确率 $85\%$ 的线性模型在部署偏移下可能跌至 $\sim 50\%$。

<!--en:5ab41206-->
::: {.slide title="从回归到分类：改变了什么"}

<!--en:a1c79e72-->
[建模方案]{.kicker}

<!--en:416c0c4a-->
回归训练流水线（小批量加载器、矢量化 GEMM、自动微分与 SGD）直接沿用，仅做三处针对性升级：

<!--en:b8e2a924-->
- **独热目标与多 logit 输出头**：用独热向量 $\mathbf{y} \in \{0, 1\}^q$ 和 $q$ 个仿射 logit $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$（经 $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$ 归一化）取代标量 $y \in \mathbb{R}$ 与 $\hat{y}$。

<!--en:e3dd7b1d-->
- **交叉熵似然损失**：用类别负对数似然 $l(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$ 取代高斯平方误差。

<!--en:92befe33-->
- **相同的残差梯度形式**：logit 梯度化简为 $\nabla_{\mathbf{o}}\, l = \hat{\mathbf{y}} - \mathbf{y}$（预测减目标）。

<!--en:5ae0c3fe-->
::: {.slide title="第 §{num:chap_classification} 章架构与路线图"}

<!--en:99e0030a-->
[本章路线图]{.kicker}

<!--en:7e143e5a-->
全章六节从数学建模与基准数据逐步推进至代码实现、决策指标、统计保证与部署鲁棒性：

<!--en:c8693da4-->
- **模型与流水线**（§{sec_softmax}–§{sec_softmax_scratch}）：softmax 概率、交叉熵损失、Fashion-MNIST `DataModule`（$60\text{k} + 10\text{k}$ 件服饰）、`Classifier` 基类、$10\times 10$ 混淆矩阵与融合 LogSumExp 损失。

<!--en:7f5ddf9f-->
- **决策、界与偏移**（§{sec_classification}–§{sec_environment-and-distribution-shift}）：精确率/召回率、贝叶斯代价阈值、ECE 校准、测试集误差棒（$\le 0.5/\sqrt{n}$）、自适应过拟合、VC 维以及协变量/标签偏移校正。

<!--en:268ead54-->
::: {.slide title="贯通全章的实证基准"}

<!--en:4ed205ed-->
[实证锚点]{.kicker}

<!--en:f91443c1-->
本章每个概念都锚定在具体数值与可复现实验上：

<!--en:58cb1508-->
- **核心模型**（§{sec_softmax}–§{sec_softmax_scratch}）：$2\times 2$ 示例 logit $(1.0, 2.2, 0.3) \to (0.21, 0.69, 0.10)$（$0.37\text{ nats}$）；$7{,}850$ 参数的 Fashion-MNIST 分类器 $10$ 轮达 $\sim 83\%$ 验证准确率。

<!--en:a0955624-->
- **审计与偏移**（§{sec_classification}–§{sec_environment-and-distribution-shift}）：$1\%$ 患病率筛查（$90\%$ 召回率 $\to 15.4\%$ 精确率，$100:1$ 代价下 $\tau^* \approx 1\%$）；$n=10\text{k}$ 时正态 $\pm 0.7\%$ 对比霍夫丁 $\pm 1.4\%$ 半径；重要性加权（$\sim 55\% \to 95\%$）与 $\mathbf{C}^{-1}\boldsymbol{\mu}$ 标签偏移恢复。

<!--en:55017918-->
::: {.slide title="概念自测与本章学习指南"}

<!--en:7a972241-->
[自我评估]{.kicker}

<!--en:73302fd2-->
在进入 §{sec_softmax} 之前，用三个引出本章主题的基础问题检验直觉：

<!--en:0b028eac-->
1. **输出维度**：为何在 $28 \times 28$ 图像上做 10 分类线性分类器需要 $7{,}850$ 个参数，而不是线性回归的 $785$ 个？

<!--en:9c4d1a39-->
2. **数值范围**：在单精度浮点数（`float32`）中，尽管数学比值为 $1$，为何计算 $\exp(1000) / (\exp(1000) + \exp(0) + \exp(0))$ 会返回 `NaN`？

<!--en:4deeeb78-->
3. **评估精度**：若两个模型在 $10{,}000$ 张图像的测试集上准确率约 $83\%$ 且相差 $0.3$ 个百分点，该差距在统计上能与抽样噪声区分开吗？

<!--en:c5f3f3eb-->
**答案**：**(1)** $q = 10$ 个类别各自都需要独立的 $784$ 像素权重向量 $\mathbf{w}_j$ 与偏置 $b_j$ 来为第 $j$ 类打分（$784 \times 10 + 10 = 7{,}850$）。**(2)** `float32` 在 $\exp(88.7) \approx 3.4 \times 10^{38}$ 附近上溢为 `inf`，使比值变为 $\infty / \infty = \texttt{NaN}$；先减去 $\max_k o_k = 1000$ 可使所有指数 $\le 0$。**(3)** 不能：当 $\epsilon = 0.17$、$n = 10{,}000$ 时，单个模型的标准误为 $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.38$ 个百分点（$95\%$ 置信半径为 $\pm 0.74$ 个百分点）。
