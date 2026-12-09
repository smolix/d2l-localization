<!--en:7902ddfd-->
# 延伸阅读

<!--en:cfd5025b-->
本章各节为每项思想挑选了一个代表：一条带单一显存带宽的 Roofline、一块 GPU 及其互联、每个框架一款编译器、三种单卡省显存方法、一种集合通信算法、一种跨 GPU 划分模型状态的方式，以及一台机器上加速后的 Transformer。两本开放获取书籍是全章的天然伴侣：[How to Scale Your Model](https://jax-ml.github.io/scaling-book/)（Austin 等，2025）系统推导了 TPU 与 GPU 上的 Roofline、分片记号与集合通信开销；[The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（Hugging Face，2025）结合实证测量综述了显存预算、数据并行、ZeRO 与多节点并行。若想快速入门 :numref:`sec_perf_model` 中的三种性能区间，可参阅 Horace He 的文章 :cite:`He.2022`。

<!--en:300df661-->
## 测量与建模

<!--en:f256a612-->
### 更精细的性能模型

<!--en:896b73c9-->
:numref:`sec_perf_model` 中的 Roofline :cite:`Williams.Waterman.Patterson.2009` 在两个方向上都有偏差。部分内核会跑在带宽屋顶之上，因为能装入 72 MB 二级缓存或共享内存的张量到达速度高于 $\beta$。缓存感知 Roofline :cite:`Ilic.Pratas.Sousa.2014` 为存储层次的每一级绘制一条带宽屋顶，:citet:`Yang.Wang.Farrell.ea.2020` 则从硬件计数器读取各层级字节数以刻画深度学习内核。另一些内核落在屋顶之下，因为它们在途的字节数太少（利特尔法则，:numref:`subsec_hw-gpu`）。:citet:`Volkov.2016` 证明单个线程内的独立指令可以替代额外线程束，并指出早期 GPU 性能模型因误用利特尔法则而将吞吐量误估高达 1.7 倍。

<!--en:12f50225-->
### 设备计时器与系统性能剖析器

<!--en:977e410a-->
`d2l.Benchmark`（:numref:`sec_perf_model`）在读表前排空队列，这会拖慢真实训练循环。CUDA 事件（`torch.cuda.Event`）无需排空即可在 GPU 流上打时间戳，不过其间隔包含 GPU 等待主机的空隙。:numref:`subsec_perf-profiler` 的剖析器为单个进程区分忙碌与空闲时间，并导出供 Perfetto 查看的轨迹。NVIDIA 的 Nsight Systems 将所有进程上的操作系统线程、内存拷贝与 NCCL 调用置于同一条时间线上，而 Nsight Compute 则对照两条屋顶剖析单个内核。

<!--en:e288fbfc-->
### 输入流水线

<!--en:e06cf234-->
训练图像或音频模型的读者往往在遭遇 Python 开销之前先遇到饥饿的数据加载器：GPU 停下来等待 CPU 解码并增广下一个小批量。当主机的空闲核心数不足以喂饱 GPU 时（:numref:`subsec_hw-cpu`），可以将解码移至 GPU（例如借助 NVIDIA DALI）。:citet:`Mohan.Phanishayee.Raniwala.ea.2021` 分析了各类训练作业中的数据停顿，并通过训练感知缓存与跨超参数扫描共享预处理消除了大部分停顿时间。

<!--en:62ae0657-->
### 利用率与达到目标损失的耗时

<!--en:f311bb68-->
案例研究末尾的内核拆解（:numref:`subsec_ft-account`）最早由 :citet:`Ivanov.Dryden.Ben-Nun.ea.2021` 针对 BERT 开展，他们通过融合矩阵乘之间的访存受限内核将编码器层加速了 $1.3\times$。案例研究中的 `MFU` 列是大规模训练报告的标准指标 :cite:`chowdhery2022palm`。*硬件 FLOPs 利用率*（HFU）还将重计算的 FLOPs 计入其中，因此在启用激活检查点时会高于 MFU :cite:`Korthikanti.Casper.Lym.ea.2022`；只有 MFU 能公平对比不同系统，因为它只统计模型本身所需的工作量。

<!--en:7ebe969a-->
以词元/秒计量的吞吐量会奖励任何缩短单步耗时的改动，哪怕该改动需要更多步数才能收敛。因此，modded-nanoGPT 竞速榜 :cite:`Jordan.2024` 改按在八块 GPU 上将 GPT 训练至固定验证损失的挂钟时间排名，将编译内核、低精度格式与 Muon 优化器（:numref:`sec_muon`）结合在一起。

<!--en:a2dc8fea-->
## 硬件与数值格式

<!--en:a8b82c6f-->
### 其他加速器

<!--en:7cc73e82-->
Roofline 分析原封不动地适用于 :numref:`tab_gpu_specs` 之外的加速器。AMD 的 Instinct MI355X、Google 的 TPU7x、Intel 的 Gaudi 3 以及 AWS 的 Trainium2 均将堆叠 HBM 与矩阵单元配对。它们的 bf16 屋脊拐点介于约 230 FLOP/字节（Trainium2）至超过 450（Gaudi 3）之间，是我们 RTX 4090 上 164 FLOP/字节的 $1.4\times$ 到 $3\times$，使算子融合与窄格式显得更加重要。

<!--en:11d5e0c1-->
### 统一内存

<!--en:261372a5-->
只要权重装得下，单流解码的速度上限就是内存带宽除以权重字节数（:numref:`subsec_hw-two-workloads`）。Apple 的 M3 Ultra 以 819 GB/s 的带宽在 CPU 与 GPU 之间共享高达 512 GB 内存。8 位量化后的 70B 模型（约 70 GB）装不进 24 GB 显卡，而在 M3 Ultra 上，带宽上界允许每秒生成十余个词元。这类统一内存机器以较低的算力屋顶换取超大内存容量，适合单流推理而非训练。

<!--en:12a312f2-->
### 块缩放格式详解

<!--en:9ca89418-->
:numref:`subsec_hw-gpu` 中的块缩放因子会引入少许比特开销。在 OCP 微缩放格式 :cite:`Rouhani.Zhao.More.ea.2023` 中，32 个数值共享一个 8 位 2 的幂缩放因子，平均每个数值增加 0.25 比特。NVIDIA 的 NVFP4 让 16 个数值共享一个 fp8 缩放因子（每值 0.5 比特），外加每张量一个 fp32 缩放因子，使每块的最大值可以精准映射到 6 附近（fp4 范围的顶端），而非仅精确到 2 倍以内。无论哪种方案，一个 4 位权重或激活值的实际开销至多为 4.5 比特。

<!--en:4234eebd-->
## 编译器与内核

<!--en:4246a638-->
### 编写融合内核

<!--en:342bd9f6-->
:numref:`sec_compilation` 中的编译器能够融合按元素链与归约（PyTorch 2 见 :cite:`Ansel.Yang.He.ea.2024`），但无法自动发现如 FlashAttention 这类分块算法重写。Triton :cite:`Tillet.Kung.Cox.2019`（以及 JAX 的 Pallas）以张量分块作为编程单元：作者指定分块方式与片上缓冲，而编译器负责管理线程、向量指令与共享内存。FlashAttention-2 :cite:`Dao.2024` 跨查询分块并行，FlashAttention-3 :cite:`Shah.Bikshandi.Zhang.ea.2024` 则在 Hopper GPU 上将数据搬运与 Tensor Core 乘加及指数运算重叠，并加入了 fp8 支持。

<!--en:090623ed-->
### 大规模编译耗时

<!--en:d17843bc-->
编译小型训练步（:numref:`subsec_comp-wholestep`）只需几秒，而编译大模型则可能按进程和形状耗费数分钟。区域编译对重复模块（如 Transformer 层）只编译一次并复用于所有副本（`torch.compiler.nested_compile_region`），持久化缓存则跨进程共享编译产物（`torch.compiler.save_cache_artifacts`、`jax_compilation_cache_dir`）。自动调优（PyTorch 中的 `mode='max-autotune'`；XLA 内置支持）在编译期对多种矩阵乘分块方案做基准测试，以更长的初始编译时间换取更快的单步执行（:numref:`subsec_comp-wholestep`）。

<!--en:6f6ab4d5-->
### 训练中的内核重放

<!--en:578fa2da-->
录制的 CUDA 图会固定张量形状与内存地址（:numref:`subsec_comp-overhead`）。`mode='reduce-overhead'` 背后的 CUDA 图树在共享内存池中为每种形状各录制一次前向与反向传播。跨步保留的张量（例如待记录的损失）若未克隆会在下次重放时被覆写；当运行时无法自动检测步边界时，可用 `torch.compiler.cudagraph_mark_step_begin` 显式标记。

<!--en:f418163a-->
### 导出与早期计算图设计

<!--en:5ae5488c-->
捕获的计算图也能脱离 Python 运行：`torch.export` 严格捕获不含图断点的完整图，而经 JIT 编译的 JAX 函数可降级为 StableHLO，部署到移动端、网页与服务运行时。Theano :cite:`Bergstra.Breuleux.Bastien.ea.2010` 与 TensorFlow 1 :cite:`Abadi.Barham.Chen.ea.2016` 等早期框架要求用户显式构造静态符号图；追踪编译器则直接从普通即时执行代码中恢复相同的全程序计算图 :cite:`Frostig.Johnson.Leary.2018`。

<!--en:243c0297-->
## 显存

<!--en:ea815006-->
### 更小的优化器状态

<!--en:5899876d-->
Adam 的两个矩估计占据了 :numref:`subsec_mp-anatomy` 中每参数 16 字节里的 8 字节。除了将它们跨 GPU 分片（:numref:`sec_sharding`）之外，8 位 Adam :cite:`Dettmers.Lewis.Shleifer.ea.2022` 逐块将两个矩量化为每参数 2 字节而不损准确率，而 Adafactor :cite:`Shazeer.Stern.2018` 则省去一阶矩并将二阶矩分解为行和与列和。

<!--en:ed1ab25e-->
### 卸载至主机内存与磁盘

<!--en:11df9f73-->
主机 DRAM 比 GPU 显存大一个数量级且便宜得多。ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` 将 fp32 主权重与 Adam 矩保存在主机内存中并在 CPU 上执行优化器更新，GPU 上仅保留 16 位权重与梯度；ZeRO-Infinity :cite:`Rajbhandari.Ruwase.Rasley.ea.2021` 进一步将卸载扩展至 NVMe 固态硬盘。

<!--en:f5658cf5-->
### 选择重计算内容

<!--en:33201ec9-->
仅保存模块输入（:numref:`subsec_mp-checkpointing`，:cite:`Chen.Xu.Zhang.ea.2016`）只是权衡曲线上的一个点。二项式检查点 :cite:`Griewank.Walther.2008` 在链式结构上针对固定保存状态数最小化重计算量，而 Checkmate :cite:`Jain.Jain.Nrusimha.ea.2020` 通过整数线性规划求解一般计算图。现代编译器也能自动执行选择性重计算（PyTorch 中 AOTAutograd 的最小割划分器），或依据显式策略（JAX 中的 `jax.checkpoint_policies`）决定。

<!--en:3062a30b-->
### 碎片化与预分配

<!--en:ef607908-->
当张量形状跨步变化时，PyTorch 的缓存分配器可能把空闲显存割裂为不连续碎片（“已保留但未分配”）；设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 允许内存段原地扩展。在 JAX 中，默认分配器启动时即预分配 75% 的 GPU 显存（`XLA_PYTHON_CLIENT_PREALLOCATE=false` 可关闭预分配，`XLA_PYTHON_CLIENT_ALLOCATOR=vmm` 则启用 CUDA 虚拟内存管理）。

<!--en:afbbe1cd-->
## 通信与扩展

<!--en:850e4cd9-->
### 环形之外的集合通信算法

<!--en:7e0cc107-->
环形全归约（:numref:`subsec_mg-ring`）最小化了总传输字节数，但需要 $2(k-1)$ 次顺序跳步。树形算法将跳步数缩减为 $\log_2 k$，而 NCCL 将两棵互补二叉树配对，使每台设备在一棵树中作叶节点、在另一棵树中作内部节点。当 $k$ 为 2 的幂时，递归折半与倍增算法能在 $2\log_2 k$ 步内达到环形的字节传输量 :cite:`Thakur.Rabenseifner.Gropp.2005`。

<!--en:5f7128b4-->
### 参数服务器与异步更新

<!--en:20c318c1-->
在集合通信库成为标准之前，分布式训练在参数服务器上汇聚梯度 :cite:`Dean.Corrado.Monga.ea.2012,Li.Andersen.Park.ea.2014`，支持异步更新与局部 SGD :cite:`Stich.2019`。由于陈旧梯度会改变优化动力学，同步全归约/ZeRO（:cite:`Li.Zhao.Varma.ea.2020,Rajbhandari.Rasley.Ruwase.ea.2020`）已成为稠密模型的标准，而参数服务器在超大规模稀疏推荐嵌入表上依然常见（:numref:`chap_recsys`）。

<!--en:8defd137-->
### 并行接口与走出单机

<!--en:186506b2-->
PyTorch 在设备网格上通过可组合 API 暴露每种并行策略（`DistributedDataParallel`、`fully_shard`、`torch.distributed.tensor.parallel`、`torch.distributed.pipelining`），而 JAX 则通过在命名网格上声明数组布局并交由 GSPMD / Shardy 编译来统一表达所有并行方式 :cite:`Xu.Lee.Chen.ea.2021`。多节点张量并行、流水线并行与专家并行[（:numref:`chap_lm_parallelism`）]{.content-visible when-profile="staging"} :cite:`shoeybi2019megatron,Narayanan.Shoeybi.Casper.ea.2021,Lepikhin.Lee.Xu.ea.2021`、fp8 训练[（:numref:`sec_lm_low_precision`）]{.content-visible when-profile="staging"} :cite:`Micikevicius.Stosic.Burgess.ea.2022,Liu.Feng.Xue.ea.2024`、连续批处理与 PagedAttention[（:numref:`chap_lm_serving`）]{.content-visible when-profile="staging"} :cite:`Yu.Jeong.Kim.ea.2022,Kwon.Li.Zhuang.ea.2023` 以及权重量化[（:numref:`chap_lm_compression`）]{.content-visible when-profile="staging"}[是正在编写中的语言模型篇的主题]{.content-hidden when-profile="staging"}[将在语言模型篇中展开]{.content-visible when-profile="staging"}。

<!--en:191246a0-->
[讨论](https://d2l.discourse.group/t/36854)
