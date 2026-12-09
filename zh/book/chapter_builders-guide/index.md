<!--en:f5b9081b-->
# 深度学习计算

<!--en:d5436961-->
到目前为止，我们一直依赖深度学习框架在幕后管理模型构造、参数、初始化和设备执行。从教科书原型迈向生产级系统，就必须打开这个黑盒。使用 Adam 以 32 位浮点数训练 80 亿参数的语言模型，在存储任何单个激活值之前，仅参数、梯度和优化器状态就需要 128 GB 显存；而且训练横跨数千块 GPU，每隔几小时就可能因硬件故障而中断。在这种规模下，理解框架如何表示、初始化、计算和持久化模型至关重要。

<!--en:6ddf6de1-->
本章的所有内容都建立在一个核心数据结构之上：神经网络是一棵*模块树*，其叶节点保存着模型的*状态*（包括可训练参数和固定缓冲区），每个状态都通过从根节点出发的路径寻址。本章前半部分构建这一结构抽象，并展示框架操作如何遍历它。我们从模块层次结构、容器注册、残差跳跃连接、延迟形状推断以及配置驱动的构建器入手（:numref:`sec_model_construction`），随后打开状态树，区分可训练参数与不可训练缓冲区，推导出 fp32 Adam 训练每参数 16 字节的显存下限，学习在不分配存储空间的情况下统计参数量，以及共享或冻结权重（:numref:`sec_parameters`）。接下来，我们从逐层方差规则拓展到整棵模块树与残差初始化，说明为何未缩放的残差分支会将激活方差放大为 $(1 + g^2)^N$，以及 $1/\sqrt{N}$ 缩放或零初始化输出投影如何稳定深层堆叠（:numref:`sec_init_param`）；随后通过无状态层、带参数层（`RMSNorm`）、固定缓冲区层（`RandomFeatures`）以及基于直通估计器的自定义反向传播规则来扩展框架（:numref:`sec_custom_layer`）。

<!--en:9959aaf9-->
本章后半部分从模型结构转向数值表示、持久化、硬件执行与诊断。我们对比 fp32、fp16 和 bf16，解释为何 16 位权重会将微小更新舍入为零，以及混合精度训练如何将 fp32 主权重与 16 位计算和 fp16 损失缩放结合起来（:numref:`sec_numerics`）。接着，我们对比不安全的 `pickle` 归档文件与不含可执行代码的 `safetensors` 文件，构建能够逐位精确恢复的原子化五部分训练检查点，并在加载预训练骨干网络时审查缺失键或多余键（:numref:`sec_read_write`）。最后，我们将张量和模型放置到 GPU 上，精确测量异步命令队列的耗时，剖析 GPU 显存以及 $O(\sqrt{K})$ 激活检查点（:numref:`sec_use_gpu`），并将伪随机种子控制、GPU 确定性与非侵入式前向和反向钩子结合起来（:numref:`sec_repro`）。

<!--en:5dd576ec-->
## 资源与延伸阅读 {.unnumbered}

<!--en:a64691d2-->
以下资源与本章各节配套，每项均标明了对应的章节。除特别说明外，所有资源均可免费在线获取。

<!--en:f3e47eb0-->
**书籍**

<!--en:d3974bde-->
- [Deep Learning with PyTorch (Stevens, Antiga & Viehmann)](https://web.archive.org/web/20211012030609/https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf)：PyTorch 团队提供的免费 PDF（存档副本）；第 1 部分涵盖了张量、存储、自动微分和 `nn.Module`，深度与 :numref:`sec_model_construction` 和 :numref:`sec_parameters` 相当。

<!--en:d790fd9e-->
- [Machine Learning Systems (Vijay Janapa Reddi)](https://mlsysbook.ai/)：免费在线阅读；从系统视角拓展本章主题，涵盖框架、数据流水线、训练基础设施与高效部署（:numref:`sec_use_gpu`、:numref:`sec_repro`）。

<!--en:51311a3d-->
**课程与视频讲座**

<!--en:c7ced7f4-->
- [CMU 10-414/714: Deep Learning Systems (Chen & Kolter)](https://dlsyscourse.org/)：免费课程与作业，学生将从零构建名为“needle”的微型框架，实现自动微分、模块、初始化和 GPU 支持（:numref:`sec_model_construction`、:numref:`sec_init_param`、:numref:`sec_use_gpu`）。

<!--en:7dee2f99-->
- [Neural Networks: Zero to Hero (Andrej Karpathy)](https://karpathy.ai/zero-to-hero.html)：免费系列视频，使用纯 Python 从零构建自动微分、模块与训练循环（:numref:`sec_model_construction`、:numref:`sec_custom_layer`）。

<!--en:b066c45d-->
- [fast.ai Part 2: Deep Learning Foundations (Howard et al.)](https://course.fast.ai/Lessons/part2.html)：免费课程，从张量运算开始自底向上重建训练框架，涵盖模块、初始化与混合精度（:numref:`sec_model_construction`、:numref:`sec_init_param`、:numref:`sec_numerics`）。

<!--en:b24c3731-->
**教程、笔记与交互式资料**

<!--en:84cbfaef-->
- [PyTorch internals (Edward Yang)](http://blog.ezyang.com/2019/05/pytorch-internals/)：深入导览 PyTorch 内部的张量、步幅、分发机制与自动微分，比 :numref:`sec_model_construction` 更底层。

<!--en:565210e5-->
- [JAX: The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html)：围绕纯函数、显式 PRNG 密钥与 JIT 约束，以实用避坑清单的形式提炼 JAX 背后的函数式设计（:numref:`sec_parameters`、:numref:`sec_repro`）。

<!--en:599e8531-->
- [Train With Mixed Precision (NVIDIA)](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html)：厂商编写的 fp16/bf16 算术与损失缩放指南，:numref:`sec_numerics` 正是对此的提炼。

<!--en:57c07d87-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (David Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html)：:numref:`sec_numerics` 中所有舍入与上溢问题背后的经典参考资料。

<!--en:3dcc9c62-->
- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html)：从第一性原理剖析计算、内存带宽与框架开销（:numref:`sec_use_gpu`）。

<!--en:d8f41a16-->
- [safetensors (Hugging Face)](https://huggingface.co/docs/safetensors/index)：加载时不执行代码的权重共享格式，以及它取代基于 pickle 检查点的原因（:numref:`sec_read_write`）。

<!--en:00a668af-->
- [Reproducibility (PyTorch notes)](https://pytorch.org/docs/stable/notes/randomness.html)：确定性开关、性能代价及其局限性，补充 :numref:`sec_repro` 的内容。

<!--en:d63f4e40-->
**奠基论文**

<!--en:6dad5c08-->
- [Automatic Differentiation in Machine Learning: a Survey (Baydin, Pearlmutter, Radul & Siskind, 2018, *JMLR*)](https://jmlr.org/papers/v18/17-468.html)：前向模式与反向模式自动微分的权威综述，是 :numref:`sec_custom_layer` 中所有自定义梯度背后的核心算法。

<!--en:f8791fdd-->
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740)：:numref:`sec_numerics` 中 fp16、主权重与损失缩放方案的源头论文。

<!--en:303a71d3-->
- [PyTorch: An Imperative Style, High-Performance Deep Learning Library (Paszke et al., 2019)](https://arxiv.org/abs/1912.01703)：阐述 :numref:`sec_model_construction` 与 :numref:`sec_use_gpu` 命令式风格背后的设计原理（即刻执行、自动微分与缓存分配器）。

<!--en:8c19e674-->
深度学习计算：从原型代码到生产级系统<br>**模块树 · 参数状态 · 初始化 · 自定义层 · 数值格式 · 检查点 · GPU · 可复现性**

<!--en:7ca5d243-->
::: {.slide title="从 4 数组 MLP 到 8B 基础模型"}

<!--en:961550ab-->
[系统挑战]{.kicker}

<!--en:f970f620-->
- **显存容量**（`128 GB` 下限）：以 `bfloat16` 存储 8B 权重仅需 `16 GB`，但以 `float32` 用 Adam 训练，计算任何激活值前仅参数、梯度与优化器矩就需要 `128 GB`。

<!--en:c3e2c46f-->
- **数值稳定性与精度**：未缩放残差分支在 32 个块后将激活方差放大 $2^{32}$ 倍，而 16 位权重会悄悄把微小更新舍入为零。

<!--en:075308b7-->
- **容错、安全与异步 GPU**：原子检查点（`96 GB`）、`safetensors` 对比 `pickle` 远程代码执行、同步 GPU 计时与非侵入式层钩子。

<!--en:798ec937-->
::: {.slide title="统一抽象：模型即模块树"}

<!--en:fc6976eb-->
[核心心智模型]{.kicker}

<!--en:127806f1-->
- **结构化路径寻址**：每个参数与不可训练缓冲区均由根模块出发的路径唯一标识（如块 1、层 0、权重）。

<!--en:c82ab8fd-->
- **统一树遍历**：优化器配置、初始化、`safetensors` 序列化、数据类型转换、GPU 放置与钩子均递归遍历已注册子模块。

<!--en:d30ce925-->
- **静默注册不变量**：存放在模块注册表之外的普通 Python 属性或列表中的层与张量，对优化器、检查点和 GPU 均不可见。

<!--en:347e847f-->
::: {.slide title="第 §{num:chap_computation} 章路线图：架构、状态与执行"}

<!--en:8b8a96b7-->
[架构与系统路线图]{.kicker}

<!--en:e20c1d9c-->
- **模型结构与状态**（§§{sec_model_construction}–§{num:sec_custom_layer}）：模块树与 `__setattr__` 注册、$16\text{ B/param}$ `fp32` Adam 下限、权重绑定、$(1+g^2)^N$ 残差方差缩放（$g = 1/\sqrt{N}$）、`RMSNorm`、固定缓冲区与直通估计器。

<!--en:392bb4e2-->
- **精度、I/O 与硬件**（§§{sec_numerics}–§{num:sec_repro}）：`fp32` 主权重配 `bf16`/`fp16` 计算、零拷贝 `safetensors` 与五部分原子检查点、异步 GPU 队列、$O(\sqrt{K})$ 激活检查点、PRNG 种子与前/反向钩子。

<!--en:5b6075a6-->
::: {.slide title="贯穿本章的具体量化基准"}

<!--en:418d9f93-->
[定量锚点]{.kicker}

<!--en:84dc51a2-->
- **参数与显存规模**（§§{sec_model_construction}–§{num:sec_parameters}，§{sec_numerics}）：4 块玩具残差 MLP（$729{,}866$ 参数）对比 Llama 3 8B（$291$ 个张量，`16 GB` `bf16` 推理，`128 GB` `fp32` Adam 训练下限）。

<!--en:18c93e45-->
- **信号稳定性与 I/O**（§{sec_init_param}，§{sec_read_write}）：$g = 1/\sqrt{N}$ 将 32 块标准差增长压至 $\sqrt{e} \approx 1.65\times$（未缩放达 $65{,}536\times$）；五部分 `96 GB` 检查点可逐位恢复。

<!--en:7b14e43e-->
- **激活显存**（§{sec_use_gpu}）：将 $K = 16$ 个块按 $s = \sqrt{K} = 4$ 分段，单步峰值显存从 $1.1\text{ GiB} \to 0.45\text{ GiB}$。

<!--en:15d021a2-->
::: {.slide title="本章阅读指南"}

<!--en:72fdbd10-->
[学习与工程指南]{.kicker}

<!--en:5ba38583-->
每节均结合可运行的多框架代码与防止训练静默失败的系统诊断方法：

<!--en:93729ff5-->
- **核心阅读路径**：先读 **§{sec_model_construction}–§{sec_init_param}** 掌握模块注册、参数/缓冲区核算与残差方差缩放，再读 **§{sec_numerics}–§{sec_use_gpu}** 掌握混合精度、安全检查点与 GPU 显存管理。

<!--en:39e92d3c-->
- **框架特定惯用法**：留意所用框架如何处理列表容器、延迟形状、PRNG 状态与计算图编译。

<!--en:4b6f6be4-->
- **立即养成的诊断习惯**：启动任务前核算参数与激活字节数，用单次前向传播验证初始激活标准差，加载外部权重时审查缺失键与多余键。
