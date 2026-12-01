<!--en:216c2dac-->
# 线性回归的简洁实现

<!--en:3cb13709-->
在 :numref:`sec_linear_scratch` 中，我们用原始张量构建了线性回归的每个部件：参数分配、仿射前向传播、平方损失、反向模式微分、小批量生成器和 SGD 更新步。在 :numref:`sec_oo-design` 中，我们将这些组件整理成可复用的基类（`d2l.Module`、`d2l.DataModule` 和 `d2l.Trainer`），并验证了通过 `trainer.fit(model, data)` 训练 `LinearRegressionScratch` 能够复现基准结果。

<!--en:491c2121-->
对只有 3 个参数的线性模型来说，手写并测试原始参数张量和更新规则轻而易举；但像 ResNet-50（:numref:`sec_resnet`）或 GPT（:numref:`sec_gpt`）这样的现代架构跨数十层管理数百万乃至数十亿个参数，并用带状态的自适应优化器训练。因此，PyTorch :cite:`Paszke.Gross.Massa.ea.2019`、JAX :cite:`Frostig.Johnson.Leary.2018`（搭配 Flax 和 Optax）、TensorFlow :cite:`Abadi.Barham.Chen.ea.2016` 和 MXNet :cite:`Chen.Li.Li.ea.2015` 等深度学习框架都开箱即用地提供了针对硬件调优的层、经数值验证的损失原语和标准优化器。本节我们把这些高层构件接入 `d2l.Module` 和 `d2l.Trainer`，看看线性回归可以写得多简洁。

<!--en:4d13c0fd-->
## 全连接层

<!--en:64f7f409-->
在简洁实现中，子类 `LinearRegression(d2l.Module)` 封装了一个输出单元数为 1 的内置全连接层，权重从 $\mathcal{N}(0, 0.01^2)$ 初始化，偏置初始化为零。

<!--en:a8c98ebc-->
PyTorch 的 `nn.LazyLinear(1)` 在构造时只需指定输出维度，会在首次前向传播时自动推断输入特征数 $d$。

<!--en:e7a2cb3c-->
Gluon 的 `nn.Dense(1)` 同样在第一个小批量通过时延迟推断输入维度。

<!--en:39b2baee-->
Keras 的 `layers.Dense(1)` 也会在首次调用时延迟推断输入宽度。

<!--en:510d8f4e-->
Flax NNX 层在构造时即刻分配参数，因此 `nnx.Linear` 需要同时传入输入维度（`num_inputs`，这里设为 `2`）和输出维度（`1`）。

<!--en:0877220c-->
注意，`LinearRegression` 甚至无需定义 `forward`：它直接继承 :numref:`sec_oo-design` 中的 `Module.forward`，后者会自动调用 `self.net(X)`。

<!--en:6f5e4337-->
## 损失函数

<!--en:94bd9db2-->
我们不再手写 $(\hat{y} - y)^2 / 2$，而是将 `loss` 交给框架内置的均方误差原语。标准均方误差省去了从零实现中的 $\frac{1}{2}$ 系数，因此损失值是从零实现的两倍，最终趋平于 $\sigma^2 = 10^{-4}$ 而非 $\sigma^2 / 2$。

<!--en:0d66f2a1-->
MXNet 的 `gluon.loss.L2Loss` 本身已包含 $\frac{1}{2}$ 系数，因此我们将其乘以 $2$ 以匹配标准均方误差。

<!--en:8aa0af9a-->
## 优化器

<!--en:73e27925-->
类似地，`configure_optimizers` 返回框架内置的小批量 SGD 优化器，并绑定模块已注册的参数与学习率 `self.lr`：

<!--en:ae027837-->
## 使用框架组件训练

<!--en:a5c1ad1c-->
定义好 `LinearRegression` 后，训练只需实例化数据模块、模型（学习率设为 $\eta = 0.015$，是从零实现中 $\eta = 0.03$ 的一半，以抵消翻倍的 MSE 梯度）以及 `d2l.Trainer(max_epochs=10)`，然后调用 `trainer.fit(model, data)`：

<!--en:0e49b824-->
最终验证损失落在理论噪声下界 $\sigma^2 = 10^{-4}$ 上下约 $3\%$ 范围内，与从零实现一致。下面添加一个辅助方法 `get_w_b`，从框架层中取出学得的权重张量和偏置，并与 $(\mathbf{w}^*, b^*)$ 对比：

<!--en:89073002-->
$\hat{\mathbf{w}}$ 和 $\hat{b}$ 的误差同样保持在千分之一左右，与从零实现的结果吻合——无论层由谁编写，主要的误差来源（$1{,}000$ 个样本上的标签噪声及 $10$ 轮后的残余距离）完全相同。

<!--en:632d52e1-->
过去三节的所有检验都依赖已知真实值参数，这在真实数据集上是无法奢望的；在 :numref:`sec_generalization_basics` 中，我们将讨论如何仅凭留出数据评估模型。

<!--en:30ac03ff-->
## 小结

<!--en:5350d0e0-->
借助高层框架 API，线性回归精简为 `d2l.Module` 子类中的单个全连接层，`loss` 委托给内置均方误差，`configure_optimizers` 委托给内置 SGD。由于标准均方误差省略了从零实现目标中的 $\frac{1}{2}$ 因子，损失（趋平于 $\sigma^2 = 10^{-4}$）及其梯度均翻倍，因此将学习率减半至 $\eta = 0.015$ 即可复现从零实现的参数更新。因为 `LinearRegression` 遵循 `d2l.Module` 约定，`d2l.Trainer` 无需对数据管道或训练循环做任何修改就能完成拟合。

<!--en:2294243a-->
## 练习

<!--en:762c1537-->
1. [code] **无偏置的全连接层**。用不含偏置的层构建 `LinearRegression`（每个框架的全连接层都提供关闭偏置的参数），并按本节方式训练。
    1. 训练前，利用 :numref:`sec_linear_scratch` 中的期望平方误差公式（注意均方误差中的 $2$ 倍因子），预测验证损失最终趋平的数值，然后验证你的预测。
    1. 预测权重会收敛到何处，以及它们最终距离 $\mathbf{w}^*$ 有多远。由于特征均值为零，缺失的偏置对权重的作用相当于标准差为 $b^* = 4.2$ 的标签噪声，它会同时进入 :numref:`subsec_synthetic-regression-data-recovery` 的估计误差和 :numref:`sec_linear_regression` 中小批量 SGD 的噪声球。将你的预测与训练后权重的误差对比。
   :exlabel:`ex_linear-regression-concise-no-bias`

<!--en:ca87da4a-->
1. [code] **多输出回归**。将 `LinearRegression` 中层的输出宽度从 1 改为 2。构造 `data` 后，在 `data.y` 上追加第二列标签 $y_2 = \mathbf{x}^\top \mathbf{w}_2^* + b_2^* + \epsilon_2$，用自选的生成参数与同等大小的噪声从 `data.X` 计算得到。
    1. 证明对两个输出求和的平方损失可以拆分为两个相互独立的线性回归（每个输出一个），由此说明一个输出学得的参数不依赖另一个输出的标签。
    1. 框架损失会对小批量 $\mathcal{B}$ 的 $|\mathcal{B}| \times 2$ 误差矩阵的所有元素取平均，而不仅仅是按样本平均。说明每个输出的参数梯度相对于单输出模型缩小了多少倍，以及取多大学习率才能复现单输出训练过程。从相同的初始参数出发、在相同的小批量序列上训练两个模型以验证结论。

<!--en:7929096a-->
1. [code] **特征尺度与步长**。构造 `data` 后将 `data.X` 的第一列乘以 100，保持 `data.y` 不变，使该特征对应的真实生成权重变为 $0.02$。回想 :exref:`ex_linear-regression-scratch-stability` 的结论：一旦 $\eta$ 超过 $2/\mu_{\max}$（其中 $\mu_{\max}$ 是损失海森矩阵 $\mathbf{H}$ 的最大特征值），梯度下降就会发散。
    1. 计算 `LinearRegression.loss` 的 $\mathbf{H}$，并估算缩放前后的特征值。
    1. 预测缩放前后训练不发散的最大学习率，并在这两个临界值附近训练以验证预测。
    1. 在略低于新上限的学习率下，预测第二个权重需要多少次更新才能将其误差缩小到原来的 1/100，并将预测与实测对比。接着按 :numref:`sec_pandas` 的方法标准化缩放后的特征，验证 `lr=0.015` 重新恢复有效。

<!--en:532140ec-->
1. [code] **优化误差与估计误差**。● 在 `SyntheticRegressionData` 上令 `num_train` 依次取 $5, 50, 500, 5{,}000$ 且 `batch_size=min(32, num_train)`，用 `lr=0.015` 和 `max_epochs=10` 训练 `LinearRegression`。对每次运行，比较训练后权重与真实生成权重 $\mathbf{w}^*$（保存在 `data.w` 中）的距离 $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_2$，以及同一训练数据上最小二乘法解（按 :numref:`subsec_synthetic-regression-data-recovery` 计算）的对应距离。
    1. 统计每次运行的参数更新次数，并解释各个 `num_train` 下两种误差之比。
    1. 找出 `num_train=5` 时需要训练多少轮，误差才能降到最小二乘法误差的两倍以内。

<!--en:0b6a5df3-->
[讨论](https://d2l.discourse.group/t/44)

<!--en:7b39ab9d-->
[讨论](https://d2l.discourse.group/t/45)

<!--en:08464b8d-->
[讨论](https://d2l.discourse.group/t/204)

<!--en:f95ef81b-->
[讨论](https://d2l.discourse.group/t/17977)

<!--en:cbdf3032-->
线性回归的简洁实现<br>
**框架层 · 延迟形状推断 · MSE 损失缩放 · 内置优化器 · Trainer 复用**

<!--en:94d766df-->
::: {.slide title="为何从手写代码转向简洁框架 API？"}

<!--en:7b7950ad-->
[迈向深度网络]{.kicker}

<!--en:63979fb0-->
- **硬件调优的层**：用框架内置单个全连接层替代手动分配 `w, b` 与 `matmul(X, w) + b`。

<!--en:58ce7236-->
- **经验证的损失与优化器**：用框架内置 MSE 与 `SGD` 替代手写 `squared_loss` 和参数更新循环。

<!--en:ec52a503-->
- **Trainer 零改动**：直接复用面向对象设计一节的 `SyntheticRegressionData` 和 `d2l.Trainer`。

<!--en:e139fa15-->
::: {.slide title="简洁模型：单个全连接层" except="jax"}

<!--en:352e813a-->
[框架层 API]{.kicker}

<!--en:eb94e965-->
- **继承 `forward` 与延迟形状推断**：`d2l.Module.forward(X)` 直接调用 `self.net(X)`；框架全连接层在首个小批量上自动推断输入维度 $d = 2$。

<!--en:8eac08be-->
::: {.slide title="简洁模型：单个全连接层" only="jax"}

<!--en:352e813a-2-->
[框架层 API]{.kicker}

<!--en:ea7a10ee-->
- **继承 `forward` 与即时形状分配**：`d2l.Module.forward(X)` 直接调用 `self.net(X)`；`nnx.Linear` 构造时即分配参数，需显式传入输入维度 $d = 2$。

<!--en:1b8d75bb-->
::: {.slide title="参数初始化：小高斯权重与零偏置" only="pytorch"}

<!--en:eb1bfb15-->
[权重与偏置初始化]{.kicker}

<!--en:ba3aa3e2-->
- **延迟层（`LazyLinear`）**：先用虚拟调用 `model(data.X[:1])` 确定形状，再对权重调用 `normal_(0, 0.01)`、对偏置调用 `zeros_`。

<!--en:e2c9a444-->
::: {.slide title="参数初始化：小高斯权重与零偏置" only="tensorflow"}

<!--en:eb1bfb15-2-->
[权重与偏置初始化]{.kicker}

<!--en:003ab0e4-->
- **延迟初始化器（`Dense`）**：构造时传入 `RandomNormal(stddev=0.01)`；权重在首个小批量上实例化，偏置从零开始。

<!--en:3c42279e-->
::: {.slide title="参数初始化：小高斯权重与零偏置" only="mxnet"}

<!--en:eb1bfb15-3-->
[权重与偏置初始化]{.kicker}

<!--en:f11542b9-->
- **延迟初始化器（`Dense`）**：构造时传入 `init.Normal(0.01)`；权重在首个小批量上实例化，偏置从零开始。

<!--en:58574123-->
::: {.slide title="参数初始化：小高斯权重与零偏置" only="jax"}

<!--en:eb1bfb15-4-->
[权重与偏置初始化]{.kicker}

<!--en:b35203da-->
- **即时层（`nnx.Linear`）**：构造时即按 `num_inputs=2`、`kernel_init=normal(0.01)` 和 `rngs` 分配数组，偏置从零开始。

<!--en:3ea06a6a-->
::: {.slide title="框架 MSE 损失与学习率减半"}

<!--en:1f879c30-->
[损失缩放与超参数耦合]{.kicker}

<!--en:131b0402-->
- **为何将 $\eta$ 从 $0.03$ 减半至 $0.015$**：标准框架 MSE 省去了 $\frac{1}{2}$ 因子，使损失值（下界 $\sigma^2 = 10^{-4}$）和梯度（$2\mathbf{g}$）均翻倍；将 $\eta = 0.015$ 减半后，$-\eta(2\mathbf{g}) = -0.03\mathbf{g}$ 与从零实现步长完全一致。

<!--en:bae01c36-->
::: {.slide title="配置框架内置优化器"}

<!--en:291636bc-->
[优化器抽象]{.kicker}

<!--en:02937ffb-->
- **自动发现参数**：框架遍历模块树自动收集所有已注册参数，优化器无需手写张量列表。

<!--en:aa09aa3b-->
::: {.slide title="使用框架组件训练与参数恢复"}

<!--en:ad59a9d8-->
[端到端简洁执行]{.kicker}

<!--en:1ec8b0dd-->
用 `d2l.Trainer(max_epochs=10)` 拟合 `LinearRegression(lr=0.015)`，复现了每轮 $7\times$ 的收敛速率及约 $10^{-3}$ 以内的参数恢复精度：

<!--en:32f65357-->
- **下界 $\sigma^2 = 10^{-4}$**：因框架 MSE 省去了 $\frac{1}{2}$ 因子，损失收敛于 $\sigma^2 = 10^{-4}$（其平方根 $\sqrt{10^{-4}} = 0.01 = \sigma$ 即标签量纲下的均方根预测误差）。

<!--en:e16d0b29-->
::: {.slide title="提取并验证学得的层参数"}

<!--en:7d61e8cc-->
[检查框架层权重]{.kicker}

<!--en:5f696322-->
- **吻合真实值**：权重与偏置均在数倍 $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ 内匹配 $(\mathbf{w}^*, b^*)$。

<!--en:482f8a71-->
::: {.slide title="三层抽象：从零函数 → 面向对象 → 简洁实现"}

<!--en:8ec5c9f8-->
[本章的教学递进]{.kicker}

<!--en:431354f0-->
- **裸函数实现**：原始张量 `w, b`、手写 `linreg` 与 `squared_loss`、手动反向传播与单次 `minibatches` 生成器。

<!--en:34d4069e-->
- **面向对象从零实现（`LinearRegressionScratch`）**：将原始张量与自定义 `SGD(lr=0.03)` 封装进 `d2l.Module`，由 `SyntheticRegressionData` 和 `d2l.Trainer` 训练。

<!--en:8e0b237b-->
- **简洁实现（`LinearRegression`）**：换用框架全连接层、内置 MSE 与内置 `SGD(lr=0.015)`，原封不动复用 `DataModule` 和 `Trainer`。

<!--en:f0188e78-->
::: {.slide title="概念自测：损失缩放、无偏置与多输出"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:8a6cd163-->
通过以下三个问题检验对框架层与损失约定的理解：

<!--en:8873dcbc-->
1. **为何简洁实现的损失平台高一倍**：在完全相同的合成生成器上，为何简洁实现趋平于 $10^{-4}$，而从零实现趋平于 $5 \times 10^{-5}$？

<!--en:3086bcab-->
2. **省略偏置（`bias=False`）**：在当前数据集（$b^* = 4.2$，零均值特征 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$）上关闭 `LinearRegression` 的偏置，验证 MSE 会趋平于多少？

<!--en:4fd74cfa-->
3. **双输出 MSE 缩放**：若 `LinearRegression` 预测 $2$ 个而非 $1$ 个输出，框架 MSE 会对残差矩阵的全部 $2|\mathcal{B}|$ 个元素求均值。这对各输出参数的梯度与等效学习率有何影响？

<!--en:557b98b6-->
**答案**：

<!--en:468759fe-->
1. 框架 MSE 计算 $\frac{1}{|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$，不含 $\frac{1}{2}$ 因子，故在真实参数处期望为 $\mathbb{E}[\epsilon^2] = \sigma^2 = (0.01)^2 = 10^{-4}$，而非 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$。

<!--en:11312eaf-->
2. 由于 $\mathbb{E}[\mathbf{x}] = \mathbf{0}$，权重仍收敛于 $\mathbf{w}^* = (2, -3.4)^\top$ 附近，未建模的截距 $b^* = 4.2$ 留在每个残差中，将 MSE 下界抬升至 $(b^*)^2 + \sigma^2 = 4.2^2 + 10^{-4} \approx 17.64$。

<!--en:83067e78-->
3. 除以 $2|\mathcal{B}|$ 而非 $|\mathcal{B}|$ 会使每个输出的参数梯度减半，因此将学习率翻倍至 $\eta = 0.03$ 可恢复单输出步长。

<!--en:ba43a2dd-->
::: {.slide title="小结与核心要点"}

<!--en:d018528e-->
[小结]{.kicker}

<!--en:f6e8f2c0-->
| 组件 | 从零实现 | 简洁框架实现 | 核心不变量 / 要点 |

<!--en:a6b92315-->
| **模型与参数** | `LinearRegressionScratch`（`self.w`、`self.b`） | `LinearRegression`（框架全连接层） | 继承 `Module.forward(X) -> self.net(X)` |

<!--en:ddcf88cc-->
| **损失函数** | $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | 内置 MSE | 省去 $1/2 \implies$ 损失与梯度均放大 $2\times$ |

<!--en:8b6518eb-->
| **优化器与步长** | 自定义 `SGD`（$\eta = 0.03$） | 内置 `SGD`（$\eta = 0.015$） | $\eta$ 减半即可保持相同的参数更新 $-\eta\nabla L$ |

<!--en:91431fa0-->
| **噪声下界与参数恢复** | 下界 $\sigma^2/2 = 5 \times 10^{-5}$ | 下界 $\sigma^2 = 10^{-4}$（$\sqrt{\text{MSE}} = \sigma = 0.01$） | 均在 $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ 内恢复 $(\mathbf{w}^*, b^*)$ |

NOTES
- ca87da4a, 532140ec: reordered math tokens for natural Chinese modifier-before-noun phrasing.
- 7929096a: used 海森矩阵 per zh/style.md §5.3 Tier 1; converted "a factor of 100" to "原来的 1/100" to avoid "缩小 100 倍".
