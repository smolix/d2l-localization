<!--en:89775820-->
# 计算性能

<!--en:549c6289-->
到目前为止，我们训练每个模型的方式都是写好网络、启动训练循环、然后等待，把单步耗时与显存占用视为理所当然。但当一次运行需要数天、模型塞不进单卡，或加上第二块 GPU 反而让训练变慢时，这种做法就不再行得通。考虑将 :numref:`sec_gpt` 中的 GPT 宽度翻倍以给 GPU 喂入更多工作量。用单步训练的算术运算量除以 GPU 峰值算力，即可得到单步可能达到的最短时间，但实测耗时往往要长出数倍。其余时间都去哪儿了？

<!--en:9065c484-->
早在深度学习兴起之前，计算机体系结构研究者就遇到过这一问题。到 20 世纪 90 年代，处理器的速度已远远甩开内存，导致许多程序把大部分时间花在等待数据上。2009 年，Williams、Waterman 与 Patterson 在 *Roofline 模型* :cite:`Williams.Waterman.Patterson.2009` 中总结了这一后果：程序的运行速度既不会超过算术单元的上限，也不会超过内存向其输送所需字节的速度。由 Python 驱动的 GPU 还引入了第三道限制——主机发起每次运算的开销。三者中究竟哪一道拖慢了单步执行，决定了哪种改动才能带来加速。这一视角解释了前文各章中的诸多选择，例如较大的小批量与 16 位浮点数（:numref:`sec_numerics`），并给出了一套系统方法：统计单步的算术量与字节数、预测耗时、实测耗时，并解释两者之间的差异。

<!--en:c6fc2e2b-->
全章的基础建立在 :numref:`sec_perf_model` 之上，该节引入*算术强度*（每次运算移动每字节所执行的浮点运算数）并将上述方法付诸实践。硬件一节（:numref:`sec_hardware`）阐明峰值算力与带宽的来源。编译（:numref:`sec_compilation`）与 :numref:`sec_memory_precision` 中的显存技术是大多数从业者每天都会用到的单卡工具。随后三节引入多块 GPU：先从第一性原理（:numref:`sec_multi_gpu`）与工程实践（:numref:`sec_multi_gpu_concise`）剖析数据并行，再将权重、梯度与优化器状态分片到多卡之上（:numref:`sec_sharding`），使超出单卡容量的模型得以训练。最后的案例研究（:numref:`sec_fast_transformer`）回到前述 GPT，在单卡与四卡上逐毫秒核算出单步耗时的去向。

<!--en:db7377ea-->
本章假设你已掌握 GPU 代码计时与峰值显存读取（:numref:`sec_use_gpu`），熟悉 bf16 与 tf32（:numref:`sec_numerics`），并了解 GPT 及其键值缓存（:numref:`sec_gpt`、:numref:`sec_kv-cache`）。所有测量均来自同一台配备四块 RTX 4090、运行 PyTorch 2.11 与 JAX 0.12 的主机。在你的机器上，具体耗时会有不同；但 FLOPs 与字节数的统计不变，将它们转化为预测耗时的方法也不变。

<!--en:d3fc9c8f-->
计算性能：Roofline 模型、硬件、编译器与多 GPU 扩展<br>**算术强度 · Roofline 与调度下界 · 显存与精度 · 算子融合与 CUDA 图 · 集合通信与 FSDP**

<!--en:9cfc653f-->
::: {.slide title="制约训练耗时与容量的四大瓶颈"}

<!--en:acc8203e-->
[核心问题]{.kicker}

<!--en:83f99cd3-->
- **算力（$P$）对比带宽（$\beta$）**：大规模 $8192^2$ `bf16` GEMM 可将 Tensor Core 打满至接近 $165\text{ TFLOP/s}$，而按元素加法（$I = 0.25$）则卡在 $0.25\text{ TFLOP/s}$。

<!--en:c1bba8c6-->
- **主机调度（$h$）**：从 Python 即时启动内核每次运算耗费 $10\text{--}100\,\mu\text{s}$，使 GPU 在微秒级调用之间陷入空闲。

<!--en:98072254-->
- **显存容量（$C$）**：采用 `fp32` Adam 的 1B GPT 尚未存放单个词元的激活值，就已消耗 $24\text{ GiB}$ 显卡中的 $16N \approx 15.1\text{ GiB}$。

<!--en:d4347d14-->
::: {.slide title="三下界时间模型与 Roofline 屋脊拐点"}

<!--en:fdea0be7-->
[统一分析模型]{.kicker}

<!--en:37d5a07f-->
- **算术强度（$I = \textrm{FLOPs}/\textrm{bytes}$）**：统计在片外 DRAM 与片上寄存器/SRAM 之间每移动 1 字节所执行的浮点运算次数。

<!--en:f13f4db5-->
- **屋脊拐点（$I^* = P/\beta$）**：带宽屋顶 $I\beta$ 与算力屋顶 $P$ 的交点（RTX 4090 上 `bf16` 为 $I^* \approx 164\text{ FLOP/B}$；H100 上为 $\sim 295$）。

<!--en:81da9a50-->
- **多 GPU 扩展**：分布到 $k$ 块 GPU 会引入集合通信延迟与传输时间 $\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$。

<!--en:f822e7b2-->
::: {.slide title="刻画基准主机的五个硬件常数" only="pytorch"}

<!--en:58ad8689-->
[参考机器]{.kicker}

<!--en:64333825-->
- **算力与带宽（$P, \beta, I^*$）**：四块 $24\text{ GiB}$ RTX 4090 提供 $P = 165.2\text{ TFLOP/s}$（`bf16`）与 $\beta = 1.01\text{ TB/s}$ DRAM 带宽（$I^* \approx 164\text{ FLOP/B}$）。

<!--en:aa13136d-->
- **主机启动（$h$）**：单算子调度耗时 $\sim 13\,\mu\text{s}$。

<!--en:c64da95f-->
- **卡间互联（$\beta_{\textrm{link}}$）**：经主机中转的 PCIe 4.0 全归约总线带宽为 $\sim 2.4\text{ GB/s}$（$0.42\text{ ns/B}$）。

<!--en:07e28794-->
::: {.slide title="刻画基准主机的五个硬件常数" only="jax"}

<!--en:58ad8689-2-->
[参考机器]{.kicker}

<!--en:64333825-2-->
- **算力与带宽（$P, \beta, I^*$）**：四块 $24\text{ GiB}$ RTX 4090 提供 $P = 165.2\text{ TFLOP/s}$（`bf16`）与 $\beta = 1.01\text{ TB/s}$ DRAM 带宽（$I^* \approx 164\text{ FLOP/B}$）。

<!--en:8931d8c6-->
- **主机启动（$h$）**：未 JIT 编译的单算子调度耗时 $50\text{--}100\,\mu\text{s}$。

<!--en:c64da95f-2-->
- **卡间互联（$\beta_{\textrm{link}}$）**：经主机中转的 PCIe 4.0 全归约总线带宽为 $\sim 2.4\text{ GB/s}$（$0.42\text{ ns/B}$）。

<!--en:84b25b7f-->
::: {.slide title="第 §{num:chap_performance} 章的架构路线图"}

<!--en:ddfd1d8f-->
[章节结构]{.kicker}

<!--en:044ce76f-->
- **§{sec_perf_model}–§{num:sec_hardware} Roofline 与硬件**：算术强度、同步计时、存储层次、SM、Tensor Core 以及 $20\text{ ms}$ 扫描不变量。

<!--en:c521751c-->
- **§{sec_compilation}–§{num:sec_memory_precision} 编译器与显存**：符号追踪、算子融合（$9\times$）、CUDA 图、$16N$ Adam 状态、`bf16`、重计算与梯度累积。

<!--en:cfd0074a-->
- **§{sec_multi_gpu}–§{num:sec_fast_transformer} 多 GPU 与案例研究**：环形全归约、DDP 分桶、ZeRO/FSDP 分片，以及逐步实现 $6\times$ 的 GPT 加速。

<!--en:83b000ef-->
::: {.slide title="如何学习本章"}

<!--en:123f19cf-->
[学习指南]{.kicker}

<!--en:e740867f-->
- **先预测，再测量**：在运行任何基准单元格之前，先写下 FLOPs、移动字节数以及预测下界 $\max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$。当实测结果与纸面估算不符时，差异往往暴露了未计入的访存传输、隐藏的主机同步屏障或 SM 争用。

<!--en:51ab4ecd-->
- **先验证数值等价性**：悄悄改变梯度、批量规范化统计量或因果掩码的优化是缺陷，而非加速。每一节都将计时基准与单步梯度校验（`allclose`）及端到端验证损失闸门配对。

<!--en:6ba34608-->
**下一节（§{sec_perf_model} 性能模型）**：定义算术强度、构建 Roofline 上界、避开异步计时陷阱，并剖析完整的 MLP 训练步。
