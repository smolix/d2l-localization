<!--en:b3547dfe-->
# 实用函数与类

<!--en:716ee7e7-->
本节汇总本书使用的实用函数与类的具体实现。凡是标有 `#@save` 的代码单元都会被复制到 `d2l` 包中，使全书任意章节都能以 `d2l.plot`、`d2l.set_figsize` 等形式直接调用。

<!--en:d31c7403-->
## 超参数实用工具

<!--en:2152a294-->
## 进度展示与绘图

<!--en:b4b4870b-->
本书大多数曲线图都由 `d2l.plot` 绘制，用于在同一坐标系中画出一条或多条曲线。第一个代码单元负责设置图像格式与尺寸（`use_svg_display`、`set_figsize`）以及坐标轴标签、范围与刻度（`set_axes`）。在对数坐标轴上，`set_log_ticks` 以统一格式标注所有主刻度。

<!--en:eecf68ce-->
`plot` 的大部分代码用于将不同形式的输入规范化为曲线列表。

<!--en:99808721-->
:numref:`sec_oo-design` 中的 `ProgressBoard` 在调用线程上绘图。`show` 将全部曲线渲染为新图，并在 notebook 输出中替换同一画板的上一帧。在无头模式构建全书时，仅最后一次调用会实际渲染，因此执行后的 notebook 每个画板只保留一张成图。损失曲线画在左轴，准确率画在右侧第二纵轴上；此时图例会自动移至图上方，以免遮挡任一组曲线。验证集数据点以及仅含单点的曲线都会以圆点标出，确保只跑一轮时依然清晰可见。

<!--en:f857136c-->
`show_trace_2d` 在目标函数 `f` 的等高线图上绘制二维更新规则的迭代轨迹（由 :numref:`sec_gd` 的 `d2l.train_2d` 返回）。视窗覆盖起点 $(-5, -2)$ 与原点处的最小值，并随轨迹自动扩展。除非轨迹沿某一坐标轴发散，两轴始终共享同一比例尺。

<!--en:5d93bf09-->
`plot_intervals` 绘制带区间的估计值，例如带自助法误差棒的准确率。`series` 将标签映射到三条与 `x` 等长的序列：估计值以及区间的下界与上界；`nan` 会略过对应点。在 `kind='errorbar'` 模式下，每个估计值显示为带误差棒的标记，且同个 `x` 处的多条序列并排错开以免互相遮挡；在 `kind='band'` 模式下，每条序列显示为折线配半透明阴影带。`x` 可以存放数值或类别名。`reference` 绘制水平虚线（如随机基线或零线），`xscale` 接受 `'linear'`、`'log'` 或 `'log2'`。第 $i$ 条序列使用颜色 `Ci`，函数返回坐标轴对象以便调用方叠加配套曲线。`marks` 用于向各序列叠加额外数据点（例如第二个估计量）：它将名称映射到 matplotlib 格式（如 `'--'`、`'D'`）以及各序列标签对应的点集 `(xs, ys)`，按对应序列的颜色绘制并在图例中以黑色列出一次。

<!--en:8c7c700c-->
## 强化学习实用工具

<!--en:699fc9ea-->
`run_seeds` 按每个随机种子运行一次训练生成器，并将产出的曲线堆叠为形状 (seed, step, ...) 的单个数组，作为 `plot_curves` 的标准输入。离策略智能体每回合汇报一次，不同种子完成的回合数各不相同；`on_grid` 将这类按回合记录的数据插值到统一的环境步网格上，使其同样能够堆叠绘图。

<!--en:896c846c-->
强化学习智能体的 JAX 实现每次只对单个状态采取动作，而在长度逐批变化的批量上执行更新。编译代码以网络结构、输入形状与优化器为键，因此我们用三个辅助工具将编译次数压到最低。`forward_np` 为每种网络结构只编译一次前向传播，每次调用读取网络当前参数，避免优化器更新触发重编译。`_pad` 与 `_bucket` 将批量填充到下一个 2 的幂（至少 64 行），使同一份编译更新可跨不同批量长度复用；`padded` 将同一批量的多个数组一起填充，并附带标记真实行的掩码，使更新在求均值时排除填充行。`shared_adam` 为每个学习率维护一个共享的 `optax.adam`，使相同学习率的智能体复用编译后的更新；`plain_sgd` 对部分实验用于替代 Adam 的朴素 SGD 做同样处理。

<!--en:5c6c9a8f-->
## 用于图像评分的特征网络

<!--en:614c641d-->
生成模型章节借助一个小型 CIFAR-10 分类器的特征为生成图像打分（:numref:`sec_dcgan`）。`load_cifar10_arrays` 返回缩放到 $[-1, 1]$ 的 CIFAR-10 训练集、测试集图像及其标签。`FeatureCNN` 是一个包含三个卷积块的分类器（每块含批量规范化、ReLU 与 $2 \times 2$ 最大汇聚），后接全局平均汇聚与线性输出头；其 `features` 方法返回汇聚后的特征，`resolution` 参数设定输入先缩放到的目标尺寸（缩小时自动做低通滤波）。`train_feature_cnn` 在随机水平翻转与可选随机平移增强下，使用 Adam 配合单周期学习率调度对其进行训练。

<!--en:65ea0bc6-->
## 训练实用工具

<!--en:5cefc575-->
以下旧版辅助函数为保持向后兼容而保留：

<!--en:6d02b03e-->
`show_heatmaps` 将矩阵绘制为彩色网格，每个矩阵占一个子图。其参数形状为（子图行数、子图列数、高度、宽度）。默认情况下所有子图共享同一色标与颜色条；`cbar='each'` 为每个子图配备独立色标与颜色条，`cbar=False` 则不画颜色条。刻度标注整数行列索引，`xticklabels` 与 `yticklabels` 可为其命名（例如按词元）。它用于展示 :numref:`sec_softmax_scratch` 的混淆矩阵以及 :numref:`chap_attention` 的注意力权重。

<!--en:8ef60936-->
## 序列与注意力实用工具

<!--en:d129838e-->
### 小词表的嵌入梯度

<!--en:1ef3045b-->
嵌入查表的梯度会把每个位置的梯度累加到对应词元的那一行，而 XLA 通过原子操作完成这些累加。在文本小批量中，成千上万个位置对应少数高频词元（例如空格或字母 `e` 的字节）。它们对同一行的累加彼此排队等待，在 GPU 上求和耗时可能比随机词元慢几十倍。对于词表不超过 1,024 个词元的情形，`Embed` 将同一求和改写为词元独热行与梯度的一次矩阵乘法；在其他方面它与 `nnx.Embed` 完全一致，本书的 JAX 模型均用它作为词元嵌入表。

<!--en:d06b6a5e-->
## 框架覆盖说明

<!--en:f2d42956-->
本节中的旧版辅助函数（`train_ch6`、`train_seq2seq`、`predict_seq2seq`、`MaskedSoftmaxCELoss`）仅为与原版 D2L 实现保持兼容而保留——它们早于本版引入的统一 `d2l.Trainer` 类，因此不提供 JAX 版本。如果你正在阅读 JAX 标签页，对应章节均端到端使用 `d2l.Trainer.fit(model, data)`，相应的逐批量逻辑实现在 `Trainer.fit_epoch` 及配套的 `@d2l.add_to_class` 扩展中。`evaluate_accuracy` 在全部四个框架中均有提供：PyTorch 与 JAX 在 :numref:`sec_test_models` 中定义了 `evaluate_accuracy(model, batches)`，而 MXNet 与 TensorFlow 标签页则保留上文的旧版 `evaluate_accuracy(net, data_iter)`。

<!--en:756f8ff0-->
[讨论](https://d2l.discourse.group/t/36849)

<!--en:7d8a4697-->
实用函数与类：`d2l` 包的内部机制<br>**HyperParameters · plot 与 ProgressBoard · 不确定性阴影带 · 强化学习多种子聚合与 JAX JIT 分桶 · FeatureCNN · custom_vjp Embed**

<!--en:ac41e0bf-->
::: {.slide title="为何存在 d2l 库以及它如何构建"}

<!--en:e02fdbdc-->
[研究动机]{.kicker}

<!--en:ec2b78d6-->
- **零黑箱魔法**：`d2l` 中的每个辅助组件（`plot`、`ProgressBoard`、`Trainer`、`FeatureCNN`、`Embed`）都定义在标有 `#@save` 的可执行 notebook 单元中。

<!--en:12f8cbb3-->
- **自动提取（`make lib`）**：直接从章节源文件生成 `d2l/torch.py`、`d2l/jax.py`、`d2l/tensorflow.py` 与 `d2l/mxnet.py`。

<!--en:b8f09b09-->
- **活跃工具 vs. 旧版辅助**：§{sec_utils} 汇总核心 PyTorch/JAX 绘图、强化学习与视觉工具，并保留旧版 MXNet/TF 训练循环（`train_ch6`）。

<!--en:5b76091b-->
::: {.slide title="自动构造函数自省：HyperParameters"}

<!--en:c834f204-->
[基类机制]{.kicker}

<!--en:ba9c4cc4-->
每个 `d2l.Module`、`d2l.DataModule` 与 `d2l.Trainer` 都继承自 `d2l.HyperParameters`，使子类无需重复编写 `self.x = x` 样板代码即可绑定构造参数：

<!--en:82a4415a-->
- **栈帧自省（`inspect.currentframe().f_back`）**：
  - 通过 `inspect.getargvalues(frame)` 读取调用方 `__init__` 的局部变量字典。
  - 过滤掉 `'self'`、以 `'_'` 开头的私有名称以及 `ignore` 中列出的名称。
  - 将清洗后的字典存入 `self.hparams`，并用 `setattr(self, k, v)` 将每个键绑定为实例属性。

<!--en:229da384-->
::: {.slide title="出版级绘图：d2l.plot 与对数坐标轴格式化"}

<!--en:d365bbe0-->
[可视化原语]{.kicker}

<!--en:e38d1696-->
- **灵活的曲线规范化（`d2l.plot`）**：将共享 `X` 广播到多条 `Y` 曲线，在 `Y is None` 时自动推断索引横轴，并为 5 条及以上曲线在 `C0`–`C9` 间自动扩展默认线型。

<!--en:8da75a69-->
- **窄范围对数刻度（`set_log_ticks`）**：每当 $\text{hi} < 100 \cdot \text{lo}$ 时在每个数量级放置 **$1, 2, 5$** 主刻度，防止窄对数轴退化成孤零零一个刻度标签。

<!--en:5a8c1cba-->
::: {.slide title="实时流式曲线：ProgressBoard.show 与 _plot"}

<!--en:df56dac6-->
[训练遥测]{.kicker}

<!--en:f7e294a5-->
- **双轴损失与准确率（`_plot`）**：将损失画在左轴（`ax`），将所有以 `'acc'` 结尾的序列画在右侧次轴（`ax.twinx()`）并配顶部共享图例。

<!--en:b2003c72-->
- **单点标记与构建闸门（`show`）**：对单点或 `val_*` 序列绘制 `marker='o'`，并在 `D2L_NB_CAPTURE=1` 时跳过中间重绘，确保全书构建只保存最终成图。

<!--en:1143ae47-->
::: {.slide title="二维优化轨迹与图像/热图网格" only="pytorch,jax"}

<!--en:e3a4d4a8-->
[空间可视化]{.kicker}

<!--en:2f14ccf6-->
- **`show_trace_2d(f, results)`**：在自动扩展的 $100 \times 100$ 等高线网格上以等比例纵横比（`set_aspect('equal')`）求值 `f`，确保梯度在视觉上与等值线正交。

<!--en:f7f0b5bd-->
- **`show_images` 与 `show_heatmaps`**：经 `d2l.numpy` 转换张量，并将 4D 热图网格 `(rows, cols, H, W)` 锁定到**共享 `Normalize(min, max)` 色标**与单一颜色条（`cbar=True`）。

<!--en:c6e3e1d3-->
::: {.slide title="统计不确定性绘图：plot_intervals" only="pytorch"}

<!--en:23d58a44-->
[置信棒与阴影带]{.kicker}

<!--en:77b9e6e4-->
- **包含校验与双模式（`kind`）**：断言 $\text{lo} \le \text{mean} \le \text{hi}$；绘制半透明 `fill_between` 包络带（`kind='band'`）或在线性/对数空间水平错开的误差棒（`kind='errorbar'`）。

<!--en:c44b361c-->
- **基线与辅助估计量**：支持虚线 `reference` 参照线、自动旋转的类别横轴标签以及次级 `marks` 叠加层。

<!--en:1b576db0-->
::: {.slide title="强化学习可视化与多种子聚合" only="pytorch,jax"}

<!--en:53350ec9-->
[强化学习章节工具]{.kicker}

<!--en:f17039da-->
- **多种子流水线（`run_seeds` $\to$ `on_grid` $\to$ `plot_curves`）**：执行 $K$ 组种子运行，将变长回合插值到统一环境步网格并做因果平滑，绘出**种子中位数**及 **IQR（25–75%）**或 **min–max** 带。

<!--en:6dab85d5-->
- **分布与网格世界**：`plot_hist` 叠加回报直方图，`show_grid` 渲染 $V(s)$ 热图与贪婪策略 $\pi(s)$ 动作箭头。

<!--en:160241a2-->
::: {.slide title="在 JAX 强化学习中避免 XLA 重编译风暴" only="jax"}

<!--en:9626b84e-->
[JAX JIT 工程]{.kicker}

<!--en:2b0f28ac-->
- **零重编译 NumPy 推理（`forward_np`）**：将 `nnx.Module` 一次性拆分为 `(graph, tree)`，每步直接读取实时 `get_raw_value()` 叶节点。

<!--en:393009bd-->
- **2 的幂次批量分桶（`_bucket`、`padded`）**：将变长回合批量零填充到 $\{64, 128, 256, 512, 1024\}$ 并配二值 float32 `mask`，**至多 5 个 XLA 核函数**即可服务全部长度 $1\dots 1{,}024$。

<!--en:0280ddcc-->
::: {.slide title="FeatureCNN：CIFAR-10 上的感知图像评分" only="pytorch,jax"}

<!--en:c4160b29-->
[生成模型评估]{.kicker}

<!--en:870baa3f-->
- **经校验的 GPU 数据集（`load_cifar10_arrays`）**：校验 SHA-1 摘要、将像素缩放到 $[-1, 1]$，并按框架原生图像布局直接将 CIFAR-10 放入 GPU。

<!--en:331fb100-->
- **128 维感知特征（`FeatureCNN`）**：将输入缩放至 $32 \times 32$，经过 3 个 Conv-BN-ReLU-MaxPool 块（$[32, 64, 128]$），在隔离局部随机流下用单周期 Adam 训练 15 轮。

<!--en:f3935fd8-->
::: {.slide title="面向小词表的自定义 VJP 嵌入梯度" only="jax"}

<!--en:7b6efe39-->
[GPU 核函数争用修复]{.kicker}

<!--en:2b8f960b-->
- **原子 scatter-add 瓶颈**：在字节/字符模型（$V \le 1{,}024$）中，数千个 `' '` 或 `'e'` 词元在 `backward()` 期间原子争用同一嵌入行，使梯度慢 $10\text{--}50\times$。

<!--en:02a0f8cf-->
- **独热 GEMM 自定义 VJP（`d2l.Embed`）**：当 $V \le 1{,}024$ 时以并行稠密张量核收缩（`einsum`）取代原子 scatter-add；$V > 1{,}024$ 时退回标准 `nnx.Embed`。

<!--en:243bd110-->
::: {.slide title="数据缓存、序列掩码与旧版兼容"}

<!--en:d4ed1d1e-->
[I/O 与框架覆盖]{.kicker}

<!--en:bd9e0394-->
- **原子 SHA-1 数据集缓存（`download_extract`）**：流式下载到 `tempfile.mkstemp`，按 1 MB 分块对照 `DATA_HUB` 校验 SHA-1，经 `os.replace` 原子切换并写入 `.extracted` 标记。

<!--en:9a0bc8f2-->
- **掩码与旧版循环**：`sequence_mask` 与 `MaskedSoftmaxCELoss` 将填充词元清零，旧版辅助函数（`train_ch6`、`train_seq2seq`）则维持早期 MXNet/TF 标签页的兼容。

<!--en:5e0c30b8-->
::: {.slide title="概念检验：d2l 实用工具内部机制" only="jax"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:c15f1f46-->
检验你对 `d2l` 内部系统与数值技巧的理解：

<!--en:0c2f1323-->
1. 在 `d2l.ProgressBoard.show()` 中，为何该方法要检查 `os.environ.get('D2L_NB_CAPTURE') == '1'` 并在 `final=False` 时跳过渲染？

<!--en:7a4580ad-->
2. 在 JAX 强化学习中，智能体对长度分别为 $n = 19$、$n = 47$ 与 $n = 58$ 的三个连续回合批量调用 `d2l.padded(states, actions, rewards)`。一共会产生几种不同的填充数组形状？为何必须把返回的 `mask` 传入损失函数？

<!--en:d0f6a0a6-->
3. 为什么当词表大小超过 $1{,}024$ 时，`d2l.Embed` 会从独热矩阵乘法切回标准的 scatter-add `nnx.Embed`？

<!--en:034be31e-->
::: {.slide title="概念检验：d2l 实用工具内部机制（续）" only="jax"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:557b98b6-->
**解答**：

<!--en:80b52324-->
1. 交互式运行 notebook 时，`show(final=False)` 每隔若干小批量刷新一次实时 SVG 图像。而在全书自动构建期间（`D2L_NB_CAPTURE=1`），跳过中间重绘既避免了每轮调用数百次 matplotlib，也保证保存的 notebook 输出每个画板只留**一张干净的最终成图**。

<!--en:b4e1bc19-->
2. **仅 1 种形状（`size = 64`）**。因为 `_bucket(n) = 1 << max(6, (n - 1).bit_length())` 将所有 $n \in [1, 64]$ 向上取整为 $64$，XLA **只编译一次**更新步。二值 `mask`（真实行 $0 \dots n-1$ 为 1，填充行 $n \dots 63$ 为 0）确保零填充哑行不会污染批量均值或 TD 损失。

<!--en:3fc327ed-->
3. 显式物化形状为 `(B, T, V)` 的独热张量 $\mathbf{O}$ 消耗 $O(BTV)$ 显存与 $O(BTVd)$ FLOPs：在 $V = 256\text{--}1024$（原子争用最严重处）开销很低，但在 $V = 32{,}000\text{--}128{,}000$（且词元频率分布更分散）时则代价过高。

<!--en:6d3f6571-->
::: {.slide title="概念检验：d2l 实用工具内部机制" except="jax"}

<!--en:929b7671-3-->
[检验理解]{.kicker}

<!--en:c15f1f46-2-->
检验你对 `d2l` 内部系统与数值技巧的理解：

<!--en:ea8bb0fd-->
在 `d2l.ProgressBoard.show()` 中，为何该方法要检查 `os.environ.get('D2L_NB_CAPTURE') == '1'` 并在 `final=False` 时跳过渲染？

<!--en:b09bdd3e-->
**解答**：交互式运行 notebook 时，`show(final=False)` 每隔若干小批量刷新一次实时 SVG 图像。而在全书自动构建期间（`D2L_NB_CAPTURE=1`），跳过中间重绘既避免了每轮调用数百次 matplotlib，也保证保存的 notebook 输出每个画板只留**一张干净的最终成图**。

<!--en:9bf3fd5a-->
::: {.slide title="小结：第 §{num:sec_utils} 节的核心实用工具"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:14d9315f-->
| 类别 | 关键符号（`d2l.*`） | 核心工程机制 |

<!--en:292e2397-->
| **自省机制** | `HyperParameters.save_hyperparameters` | 检查调用方栈帧 `f_back`，将 `__init__` 参数绑定到 `self.hparams` |

<!--en:e830811c-->
| **绘图与坐标轴** | `plot`、`set_axes`、`set_log_ticks`、`ProgressBoard` | SVG 输出、窄数量级 $1,2,5$ 对数刻度、损失/准确率双轴布局、构建期帧闸门 |

<!--en:e3cb32ee-->
| **空间与区间** | `show_trace_2d`、`show_images`、`show_heatmaps`、`plot_intervals` | 共享热图色标、自适应等高线网格、线性/对数空间并排误差棒与阴影带 |

<!--en:7c6a2c5d-->
| **强化学习与 JAX JIT** | `run_seeds`、`on_grid`、`plot_curves`、`show_grid`、`forward_np`、`padded` | 多种子中位数/IQR 带、网格世界策略箭头、面向 XLA 复用的 2 的幂次批量分桶 |

<!--en:c6bbed7a-->
| **视觉与 NLP** | `FeatureCNN`、`Embed`、`sequence_mask`、`download_extract` | CIFAR-10 感知特征、`@jax.custom_vjp` 独热嵌入反向传播、原子 SHA-1 缓存 |
