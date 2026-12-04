<!--en:412e09c0-->
# 数据并行实践

<!--en:0ee7f281-->
在 :numref:`sec_multi_gpu` 中，我们手写的数据并行循环在两块 GPU 上把 LeNet 拖慢了，原因有二：单个 Python 线程按顺序向两块 GPU 派发内核，且全归约要等到整个反向传播结束才开始，尽管最后几层的梯度早已就绪。

<!--en:b84b4541-->
生产级数据并行工具消除了这两个瓶颈：它们要么为每块 GPU 运行一个独立主机进程，要么将单个分片程序编译到所有 GPU 上；同时把梯度归组为*桶*（bucket），反向传播期间每个桶一填满就立即启动全归约。为了测试梯度交换究竟能在多大程度上隐藏在反向计算背后，我们从 LeNet 转向 $64 \times 64$ Fashion-MNIST 图像上的 ResNet-18（每张图像 2.2G 次乘加运算，相对其 45 MB 梯度每字节约 300 次训练 FLOP，每个 256 张图像的单步可让一块 RTX 4090 忙碌 ~100 ms）。我们通过单步校验验证并行单步的计算结果，并在一、二、四块 GPU 上测量弱扩展与强扩展，与我们的代价模型对照。

<!--en:607aceb6-->
## 生产级数据并行

<!--en:c7dc4357-->
### 执行模型

<!--en:ea6097a1-->
所有现代框架都采用两种*单程序多数据*（SPMD）设计之一来驱动 $k$ 块 GPU：

<!--en:88ca6568-->
1. **多进程（$k$ 份副本 + 集合通信库）**：启动器开启 $k$ 个独立的 Python 进程——每块 GPU 一个，各自拥有 $\{0, \ldots, k-1\}$ 中的进程编号（*rank*）以及独立的 CPU 线程——并通过 NCCL 同步梯度。每个进程内部可以运行任意 Python 代码。

<!--en:491cd6bd-->
2. **编译器自动切分的单程序**：用户编写单设备单步代码，并在设备网格上标注输入的分片方式；编译器自动切分计算并插入、调度集合通信操作 :cite:`Xu.Lee.Chen.ea.2021`。

<!--en:ced4e3e3-->
PyTorch 采用多进程设计：`torchrun` 启动 $k$ 个进程，由 `DistributedDataParallel`（DDP）包装模型。由于笔记本本身是单进程，我们的辅助函数 `torchrun` 会把自包含脚本写入临时文件，运行 `torchrun --standalone --nproc-per-node=k`，再解析每个 rank 的 JSON 输出。

<!--en:db9b0d11-->
JAX 采用编译器切分设计：`nnx.jit` 编译单设备训练步，将复制的参数（`P()`）与按批量分片的输入（`P('data')`）放在一起时，Shardy/GSPMD 切分器会自动插入梯度全归约。

<!--en:f7aad6d2-->
### 将通信与反向传播重叠

<!--en:d27667dd-->
生产框架按层的逆序（即反向传播生成梯度的顺序）将梯度打包成数十兆字节大小的*桶*，并在每个桶的最后一个梯度就绪时立即发起异步全归约 :cite:`Li.Zhao.Varma.ea.2020`（:numref:`fig_ddp_overlap`）。

<!--en:363b5d96-->
![上：全归约等待整个反向传播结束。下：梯度被分组成桶，反向传播一生成某个桶，它的全归约就立即启动。只有最后一个桶在反向传播结束后运行，而前面的桶也只有在每次全归约于反向传播仍在运行时完成才能被隐藏。](../img/mdl-perf-ddp-overlap.svg)

<!--en:05f02a8e-->
桶大小在单次调用延迟 $\alpha$ 与重叠程度之间权衡：桶太小会多次支付 $\alpha$，而单个巨型桶则要等到反向传播完全结束才能启动。在理想的*桶模型*重叠假设下——假设 GPU 间链路足够快，能在下一个桶填满前完成当前桶，且通信不会拖慢并发的反向内核——除最后一个桶之外，所有桶都被隐藏在反向传播背后。

<!--en:7d28b52b-->
DDP 在 1 MiB 处封口第一个桶，后续桶在 25 MiB（`bucket_cap_mb`）处封口。对于 ResNet-18 的 45 MB 梯度，DDP 形成三个桶，大小分别约为 9、26 和 9 MB（最后的 9 MB 桶装的是最靠前、最后才算完的层）。

<!--en:3af6d37e-->
XLA 将梯度全归约合并至 30 MiB 阈值（`--xla_gpu_all_reduce_combine_threshold_bytes`），把 ResNet-18 的 45 MB 梯度打包为两对异步的 `all-reduce-start` / `all-reduce-done`，与反向计算并发调度。

<!--en:c6d66c16-->
### 训练步

<!--en:98c1ff7a-->
我们定义 :numref:`sec_resnet` 中的小图像 ResNet-18（为 :numref:`chap_cv` 使用 `#@save` 保存），并统计其梯度字节数 $S$（fp32 下为 45 MB）：

<!--en:c4b82ea0-->
接下来，我们加载 Fashion-MNIST，并计算 ResNet-18 的参数量 `num_params` 与 fp32 梯度体积 `S`：

<!--en:3b6eb283-->
我们还计算 DDP 在发起全归约之前按逆序打包出的 1 MiB 与 25 MiB 梯度桶 `buckets`。

<!--en:2a8c1699-->
现在定义 $64 \times 64$ Fashion-MNIST 图像上的数据并行训练步：

<!--en:bbdb1767-->
`TRAIN_DDP` 用 `DDP` 包装 `resnet18`，并在各进程间给 `train_step` 计时（支持可选的 `model.no_sync()` 与内核剖析）。

<!--en:45b09c1b-->
`setup` 在 `'data'` 网格上复制模型和数据集，`train_step` 在分片的小批量索引 `idx` 上运行经 JIT 编译的 SGD 更新。

<!--en:6b9ff784-->
### 单步校验

<!--en:9588c6d3-->
与 LeNet 不同，ResNet-18 包含批量规范化（:numref:`sec_batch_norm`），它用小批量均值和方差对每个通道做规范化。当一个 256 样本的小批量被切分到两块 GPU 上时，每块 GPU 是用各自 128 样本分片的本地统计量做规范化（与单 GPU 上累积两个 128 样本微批量等价），还是跨卡同步全局 256 样本的统计量？让我们把双 GPU 更新与这两种单 GPU 参考结果分别对照。

<!--en:3f4081f7-->
默认情况下，PyTorch DDP 使用每卡各自的分片统计量做规范化——与两半累积的结果吻合至 ~$10^{-7}$，而与整批统计量相差百分之几（转换为 `nn.SyncBatchNorm` 可以同步全局统计量，但代价是增加额外集合通信；见练习 :exref:`ex_mgp-syncbn`）。

<!--en:e698ab3f-->
由于批量轴在 `Auto` 模式下沿 `'data'` 网格轴分片，XLA 切分器会在整个小批量上全局计算批量规范化的均值与方差——与单 GPU 的 256 样本单步吻合，并在两个大梯度缓冲区之外插入用于逐通道批量规范化统计量的小型全归约：

<!--en:18691108-->
在多 GPU 网格上编译 `train_step` 并调用 `allreduce_megabytes`，可以看到两个大梯度全归约（`big`，最后一个缓冲区记为 `last_bucket`）以及若干逐通道批量规范化的小全归约：

<!--en:f42cdf9b-->
## 四块 GPU 上的扩展性

<!--en:273845bf-->
现在我们在 $k \in \{1, 2, 4\}$ 块 GPU 上测量弱扩展（每 GPU 256 样本）和强扩展（全局 512 样本）。

<!--en:f437de37-->
首先，我们通过 NCCL 在裸 256 MB 全归约上测量 $\beta_\textrm{link}$，并对比弱扩展下暴露通信时间 $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ 的两种预测：

<!--en:e9dfabbd-->
1. **无重叠**：整个 $S = 45$ MB 的环形全归约全部暴露（$\frac{2(k-1)}{k} S \beta_\textrm{link}$）。

<!--en:0fb0c95f-->
2. **完全分桶重叠**：只有最后一个桶/缓冲区（$last\_bucket$）在反向传播结束后暴露出来。

<!--en:bf36961e-->
调用 `allreduce_beta()` 得到实测链路代价 `beta_link`，据此计算 $k \in \{2, 4\}$ 块 GPU 在无重叠（$2(k-1)S\beta_\textrm{link}/k$）与完全重叠（`last_bucket`）两种模型下的 `exposed[k]`：

<!--en:b6403425-->
接着我们在 $k \in \{1, 2, 4\}$ 块 GPU 上以每 GPU 256 样本做弱扩展基准测试（`step_time(k, 256)`），并将实测吞吐量、扩展效率及暴露开销 `weak[k] - weak[1]` 与两种预测对比：

<!--en:fabf84c6-->
在 ~2.4 GB/s 总线带宽下，45 MB 的无重叠全归约在两块 GPU 上耗时 ~18 ms，在四块 GPU 上耗时 ~28 ms。在我们的弱扩展实测中，四块 GPU 达到了单块 GPU 吞吐量的 $3.1\text{--}3.3\times$（扩展效率 77–83%）——与*无重叠*预测高度吻合，远低于理想完全重叠桶模型的预期。

<!--en:8c2f51ca-->
在强扩展下（固定全局批量 512 个样本，因此 $k$ 块 GPU 每块只处理 $512/k$ 个样本，而通信量保持不变），$k = 4$ 时的效率进一步下降：

<!--en:b5d509d0-->
### 桶模型的隐含假设

<!--en:4ca093b8-->
为什么重叠隐藏的通信时间如此之少？桶模型暗含三条假设：（1）每个桶的全归约在反向传播期间启动；（2）NCCL 以其裸基准速率运行；（3）NCCL 与反向计算内核并发运行时不会拖慢后者。我们在三种配置下剖析 GPU 0——1 块 GPU、2 块 GPU 不通信、2 块 GPU 开启通信——来逐一检验这三条假设：

<!--en:beb7c03b-->
在每 GPU $b = 256$ 个样本下，对这三种配置（单 GPU、双 GPU 无梯度同步、双 GPU 开启全归约）运行 `profile_step`，即可把挂钟单步时间拆分为设备计算时间与 NCCL 内核时间：

<!--en:6292a865-->
双 GPU 不通信时的单步速度与单 GPU 完全相同，而且 NCCL 内核运行时间为 20–22 ms（与 18 ms 的裸基准相符）。真正失效的是第三条假设：**当 NCCL 与反向传播并发运行时，计算内核本身变慢了 8–13 ms**。在不支持点对点访问的 GPU 上，NCCL 使用自身的 GPU SM 内核经由主机内存复制数据，这些内核会占用本可用于反向传播的流式多处理器与显存带宽。

<!--en:44901085-->
NCCL 2.28–2.30 中存在一个未写入文档的标志（`NCCL_SHM_USE_CUDA_MEMCPY=1`），在裸微基准中可以将这些经主机内存的复制卸载到 GPU 的 DMA 复制引擎：

<!--en:deda2485-->
然而当全归约与反向计算重叠时，同一个标志会导致 DDP 死锁。

<!--en:e5ef6ff2-->
在通过 NVLink 互联的数据中心 GPU 上（单向 450–900 GB/s，见 :numref:`subsec_hw-interconnects`），ResNet-18 的 45 MB 全归约耗时远低于一毫秒，几乎呈线性扩展。不过，即便扩展近乎理想，数据并行仍然在每张卡上复制全部 $16N$ 字节的参数与优化器状态；:numref:`sec_sharding` 将把这部分状态跨 GPU 分片。

<!--en:30ac03ff-->
## 小结

<!--en:36948aa3-->
生产级数据并行要么通过 NCCL 同步的 $k$ 个独立进程驱动 $k$ 块 GPU，要么通过单个编译器切分的程序驱动，并将梯度分组为 25–30 MiB 的桶以使全归约与反向传播重叠。与单 GPU 参考对照的单步校验能揭示批量规范化究竟使用的是分片本地统计量，还是经额外集合通信得到的全局统计量。在我们的四块 RTX 4090（以 2.4 GB/s 总线带宽经主机内存通信）上，弱扩展下四块 GPU 可提供单卡 $3.1\text{--}3.3\times$ 的吞吐量，而内核剖析表明，主机中转 NCCL 内核引发的 SM 争用吞噬了通信与反向计算重叠所省下的大部分时间。

<!--en:2294243a-->
## 练习

<!--en:7e19e56e-->
1. [code] **切分数据**。在 `TRAIN_DDP` 中，进程 rank $r$ 在第 $s$ 步从共享随机排列中取出起始位置为 $(sk + r)b$ 的切片。
    1. 从该偏移中移除 `rank`，使每个进程拿到相同的 $b$ 个样本。预测 $k = 2$ 时 `step_time` 与平均梯度的表现，并通过在每个 rank 上打印小批量校验和加以验证。
    1. 恢复偏移，但给每个 rank 分配不同的随机种子。小批量切分的哪项性质会因此丧失？
    1. 设计一个轻量级运行时断言，在第一步就能捕获各 rank 数据分片相同的错误。

<!--en:3de9337c-->
1. [code] **切分数据**。在 `minibatches` 中，索引使用 `P('data')` 放置。
    1. 改用 `P()` 放置索引，使每块 GPU 都收到全部索引。预测编译后的 `train_step` 包含哪些集合通信，以及 `step_time(2, 256)` 与 `step_time(1, 256)` 相比如何，然后检验这两点。
    1. 恢复 `P('data')`，并在 `train_step` 内将 `X[idx]` 约束为 `NamedSharding(mesh, P(None, 'data'))`，从而沿图像高度跨 GPU 切分。对于 $3 \times 3$ 卷积，相邻 GPU 必须交换哪些边界值？编译后的 HLO 中会出现哪种集合通信？

<!--en:77f4c861-->
2. **弱扩展外推**。假设 $k$ 块 GPU 上一步的耗时等于单 GPU 时间 $t_1$ 加上与环形流量 $2(k-1)S/k$ 成正比的暴露通信时间。
    1. 用单个常数表示弱扩展效率 $E(k) = t_1 / t_{\textrm{step}}(k)$，根据实测 $E(2)$ 校准该常数，并将其对 $E(4)$ 的预测与 :numref:`subsec_mgp-scaling` 中的实测值作比较。
    1. 若每块 GPU 对 $a$ 个 256 样本微批量做梯度累积（仅在最后一个微批量通信），求能将 $E(4)$ 提升至 95% 的最小 $a$，并说明全局批量大小如何变化。

<!--en:553c3576-->
3. [code] **桶大小**。● 对分桶重叠（:numref:`fig_ddp_overlap`）建模：假设耗时 $t_b$ 的反向传播在时刻 $i\,t_b/n$（$i = 1, \ldots, n$）依次释放 $n$ 个等大的桶，每个桶的全归约串行耗时 $\alpha + \tau/n$，其中 $\tau = S\,\beta_\textrm{link}$。
    1. 证明反向传播结束后暴露在外的通信时间为
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       并分别求 $\tau < t_b$ 与 $\tau > t_b$ 时的最优 $n$。
    1. 在 $k = 2$ 时将 `DDP` 中的 `bucket_cap_mb` 从 1 MB 扫描到 100 MB，并将实测暴露通信时间与模型预测作比较。
   :exlabel:`ex_mgp-buckets`

<!--en:bf6b432e-->
4. [code] **同步批量规范化**。● :numref:`subsec_mgp-production` 的单步校验表明，DDP 默认使用本地统计量对各分片做规范化。
    1. 在用 `DDP` 包装之前，用 `nn.SyncBatchNorm.convert_sync_batchnorm` 转换 `CHECK_DDP` 中的 `model` 并重做校验。此时它与哪一种单 GPU 参考吻合？
    1. 统计 `SyncBatchNorm` 每步新增的集合通信次数，测量 $k = 2$ 与 $k = 4$ 时的 `step_time`，并解释为何其耗时超过其字节量乘以 $\beta_\textrm{link}$。
   :exlabel:`ex_mgp-syncbn`

<!--en:8e21cfd8-->
3. [code] **桶大小**。● 对分桶重叠（:numref:`fig_ddp_overlap`）建模：假设耗时 $t_b$ 的反向传播在时刻 $i\,t_b/n$（$i = 1, \ldots, n$）依次释放 $n$ 个等大的桶，每个桶的全归约串行耗时 $\alpha + \tau/n$，其中 $\tau = S\,\beta_\textrm{link}$。
    1. 证明反向传播结束后暴露在外的通信时间为
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       并分别求 $\tau < t_b$ 与 $\tau > t_b$ 时的最优 $n$。
    1. 在独立进程中将 `--xla_gpu_all_reduce_combine_threshold_bytes` 从 1 MB 扫描到 100 MB，统计所得梯度全归约次数，并将实测暴露通信时间与模型预测作比较。
   :exlabel:`ex_mgp-buckets`

<!--en:20d756af-->
4. [code] **批量规范化统计量**。● 在带有 `Auto` 网格轴的 `nnx.jit` 下，批量规范化会跨所有 GPU 计算全局统计量。
    1. 根据 `resnet18` 中 `BatchNorm` 层的数量以及前向与反向传播，解释 `allreduce_megabytes(compiled)` 中的 74 次小全归约。
    1. 在编译前调用 `model.eval()`，使 `BatchNorm` 改用滑动平均而非批量统计量，验证这些小全归约随之消失，并测量它们在 $k = 1, 2, 4$ 时耗费多少单步时间。
   :exlabel:`ex_mgp-syncbn`

<!--en:423a7b67-->
[讨论](https://d2l.discourse.group/t/36792)

<!--en:3f48dac5-->
分布式数据并行（DDP）实践：分桶与重叠<br>**多进程与编译器 SPMD · 梯度分桶 · 反向重叠 · BatchNorm 语义 · 扩展性与 SM 争用**

<!--en:c39f4f82-->
::: {.slide title="从玩具模型 LeNet 到计算密集型 ResNet-18" only="pytorch"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:26271afe-->
- **为何 LeNet 在 §{sec_multi_gpu} 中受阻**：单个 Python 线程按顺序向两块 GPU 派发任务（$k \cdot h_{\textrm{step}}$），且全归约要等 `backward()` 结束才启动。

<!--en:766d3bf2-->
- **生产级 DDP 方案**：通过 `torchrun` 为**每块 GPU 启动 1 个进程**，并在 `backward()` *期间*发起分桶全归约。

<!--en:6fb6c76f-->
- **ResNet-18 基准（$64 \times 64$，$b=256$）**：拥有 $11.2\text{M}$ 参数（$S = 45\text{ MB}$），每步让单块 RTX 4090 忙碌 $\sim 100\text{ ms/step}$，足以检验真实的通信重叠效果。

<!--en:baf56e1b-->
::: {.slide title="从玩具模型 LeNet 到计算密集型 ResNet-18" only="jax"}

<!--en:e02fdbdc-2-->
[动机]{.kicker}

<!--en:26271afe-2-->
- **为何 LeNet 在 §{sec_multi_gpu} 中受阻**：单个 Python 线程按顺序向两块 GPU 派发任务（$k \cdot h_{\textrm{step}}$），且全归约要等 `backward()` 结束才启动。

<!--en:01ea7f28-->
- **编译式数据并行方案**：通过 `jax.jit` 编译 **1 个多 GPU 程序**，由 XLA 插入的全归约在反向传播*期间*运行。

<!--en:6fb6c76f-2-->
- **ResNet-18 基准（$64 \times 64$，$b=256$）**：拥有 $11.2\text{M}$ 参数（$S = 45\text{ MB}$），每步让单块 RTX 4090 忙碌 $\sim 100\text{ ms/step}$，足以检验真实的通信重叠效果。

<!--en:b26faf98-->
::: {.slide title="多进程 SPMD：每块 GPU 一个 Python 进程" only="pytorch"}

<!--en:728ab2d9-->
[执行模型]{.kicker}

<!--en:e8d87c33-->
- **多进程 SPMD（`torchrun` + `DDP`）**：启动 $k$ 个独立 Python 进程（每块 GPU 1 个）；自动微分钩子在 `backward()` 期间触发异步 NCCL 分桶全归约。

<!--en:39fdb034-->
::: {.slide title="编译器切分 SPMD：单个程序驱动 k 块 GPU" only="jax"}

<!--en:728ab2d9-2-->
[执行模型]{.kicker}

<!--en:104e3863-->
- **编译器切分 SPMD（`jax.jit` + `Mesh`）**：单个进程追踪带有 `NamedSharding` 标注的单设备函数；XLA（GSPMD/Shardy）在 HLO 中自动插入并重叠 NCCL 集合通信。

<!--en:d99e3656-->
::: {.slide title="生产级 DDP 如何修复手写循环的缺陷" only="pytorch"}

<!--en:88567b84-->
[PyTorch DDP]{.kicker}

<!--en:12285187-->
- **并行主机派发（$1 \cdot h_{\textrm{step}}$）**：$k$ 个 `torchrun` 进程各自并行驱动对应 GPU，消除了 $k \cdot h_{\textrm{step}}$ 单线程瓶颈。

<!--en:5ef8f6b9-->
- **环形/树形 NCCL 集合通信**：用带宽最优的 $\frac{2(k-1)}{k}S$ NCCL 集合通信取代 $O(kS)$ 中心瓶颈的星形收集/散播。

<!--en:24610f06-->
- **流水线式反向钩子**：在前序层仍在反向传播时，就对 $25\text{ MiB}$ 逆序梯度桶发起异步全归约。

<!--en:227417f6-->
::: {.slide title="编译器切分如何自动化数据并行" only="jax"}

<!--en:d7ab51d6-->
[JAX 分片 JIT]{.kicker}

<!--en:f007d007-->
- **单设备用户代码**：只需编写标准的 `train_step(model, opt, X, y, idx)`，无需手动调用 `shard_map`、`ravel_pytree` 或 `lax.psum`。

<!--en:02f501bb-->
- **自动合成集合通信**：将权重标为复制（`P()`）、批量索引标为分片（`P('data')`），XLA 便会自动插入梯度全归约。

<!--en:24644b2a-->
- **30 MiB 异步合并**：XLA 将全归约合并至 $30\text{ MiB}$，并在 `all-reduce-start` 与 `all-reduce-done` 之间调度反向计算。

<!--en:51ec55b7-->
::: {.slide title="使用 torchrun 与 DDP 实现每 GPU 一进程" only="pytorch"}

<!--en:923104f1-->
[多进程工作流]{.kicker}

<!--en:dd16d8cb-->
`torchrun --standalone --nproc-per-node=k` 启动 $k$ 个进程；每个进程通过 `LOCAL_RANK` 绑定到指定 GPU，并用 `DDP` 包装模型：

<!--en:43426f53-->
DDP 在构造时从 rank $0$ 广播初始参数与缓冲区，并为每个参数注册自动微分钩子，以便在 `backward()` 期间触发分桶 NCCL 全归约。

<!--en:627c56f7-->
::: {.slide title="使用 NamedSharding 进行声明式网格放置" only="jax"}

<!--en:081419f0-->
[网格分片工作流]{.kicker}

<!--en:966ce62e-->
在 JAX 中，我们像写单 GPU 代码一样编写 `train_step`，再在 `Auto` 网格上复制模型（`P()`）并分片小批量索引（`P('data')`）：

<!--en:ae45aa85-->
因为 `model` 是复制的（`P()`）而 `idx` 是分片的（`P('data')`），对 `'data'` 上的平均损失求微分为保持更新后的参数仍处于复制状态，会自动触发沿 `'data'` 的全归约。

<!--en:fe5a93a6-->
::: {.slide title="将分桶全归约与反向传播重叠"}

<!--en:be09af21-->
[通信重叠]{.kicker}

<!--en:6fbdd9fc-->
- **逆序生成梯度**：反向传播从最终输出层一路倒推回第一输入层计算梯度。

<!--en:49953467-->
- **流水线化通信与计算**：按参数逆序将梯度打包为 $25\text{--}30\text{ MiB}$ 的**桶**，使每个桶的全归约都能在独立通信流上运行，而前序层同时继续反向传播。

<!--en:5efbf928-->
::: {.slide title="桶大小权衡与理想桶模型"}

<!--en:e65677b7-->
[桶模型]{.kicker}

<!--en:d9fba47b-->
- **极小桶（$c \gg 1$）对比单个巨型桶（$c = 1$）**：极小桶要支付数十次延迟 $c\alpha$；单个巨型桶则必须等到整个反向传播结束才能开始。

<!--en:1253f937-->
- **25–30 MiB 最佳区间**：在理想重叠下（高速链路、无 SM 争用），除最后一个桶 $S_{\textrm{last}}$ 外的全部桶都会隐藏在反向传播背后。

<!--en:0ca0117e-->
::: {.slide title="PyTorch DDP 中的逆序分桶（1 与 25 MiB）" only="pytorch"}

<!--en:976c295c-->
[DDP 分桶]{.kicker}

<!--en:1a6f49c1-->
PyTorch DDP 在 $1\text{ MiB}$ 处封口第一个桶（让通信几乎立刻开始），后续桶按 `bucket_cap_mb = 25`（$25\text{ MiB} = 26.2\text{ MB}$）封口：

<!--en:d6d59017-->
- **ResNet-18 分桶布局（总计 $S = 44.7\text{ MB}$）**：遍历 `reversed(list(net.parameters()))` 得到三个桶，大小分别为 **$9.5\text{ MB}$、$26.5\text{ MB}$ 和 $8.7\text{ MB}$**（单个 $9.4\text{ MB}$ 的后段 `Conv2d` 权重张量本身就超过了首个 $1\text{ MiB}$ 上限）。

<!--en:713a9638-->
- **理想重叠预测**：若前两个桶（$9.5$ 与 $26.5\text{ MB}$）在反向传播期间完成，则只有最后的 **$S_{\textrm{last}} = 8.7\text{ MB}$** 桶（存放最早、最后算完的层）暴露在外，暴露通信量缩减 **$5\times$**。

<!--en:d6ce97df-->
::: {.slide title="XLA 中的异步全归约合并（30 MiB）" only="jax"}

<!--en:d3936478-->
[XLA 集合通信合并]{.kicker}

<!--en:22148851-->
在 JAX 中，XLA 的 `all-reduce-combiner` 遍将梯度全归约合并至 $30\text{ MiB}$ 阈值（`--xla_gpu_all_reduce_combine_threshold_bytes`）：

<!--en:5c9d7cd5-->
- **ResNet-18 缓冲区布局（总计 $S = 44.7\text{ MB}$）**：XLA 将参数梯度打包为两对异步 `all-reduce-start` / `all-reduce-done`，大小分别为 **$25.8\text{ MB}$** 与 **$18.9\text{ MB}$**，并在 `start` 与 `done` 之间调度反向卷积。

<!--en:3db25691-->
- **理想重叠预测**：若首个 $25.8\text{ MB}$ 缓冲区在前序层反向传播期间完成，则反向计算结束后仅剩 **$S_{\textrm{last}} = 18.9\text{ MB}$** 暴露在外。

<!--en:95737bc5-->
::: {.slide title="单步校验：PyTorch DDP 中的分片本地 BatchNorm" only="pytorch"}

<!--en:f43a71ed-->
[BatchNorm 语义]{.kicker}

<!--en:59d1fba6-->
与 LeNet 不同，ResNet-18 含有 `BatchNorm2d` 层。将 $256$ 张图像上的一步 2 GPU DDP 与（a）单 GPU 一次处理全部 $256$ 张图像、（b）单 GPU 累积两半 $128$ 张图像作比较，就能看出 `BatchNorm2d` 究竟算了什么：

<!--en:2ee742e6-->
- **默认采用本地分片统计量**：PyTorch DDP 用各自 $128$ 张图像分片的**本地均值与方差**做规范化，与两半累积吻合至 $10^{-7}$，而与全局 256 图像 BatchNorm 存在 $\sim 6\%$ 的更新差异。

<!--en:fda4ab83-->
::: {.slide title="单步校验：JAX Auto 网格下的全局 BatchNorm" only="jax"}

<!--en:f43a71ed-2-->
[BatchNorm 语义]{.kicker}

<!--en:fdb3a971-->
将 $256$ 张图像上的一步 2 GPU `nnx.jit` 与（a）单 GPU 一次处理全部 $256$ 张图像、（b）单 GPU 累积两半 $128$ 张图像作比较，就能看出 BatchNorm 使用了哪种统计量：

<!--en:fcdbcc9f-->
- **`Auto` 分片采用全局批量统计量**：由于批量维度在 `AxisType.Auto` 模式下沿 `'data'` 分片，XLA 会跨**所有 GPU 全局**切分 BatchNorm 的均值与方差归约，与单 GPU 256 图像更新高度吻合（$\sim 10^{-5}$，而与两半独立累积相差 $1.7 \times 10^{-2}$）。

<!--en:8271517a-->
::: {.slide title="本地 BatchNorm 与 SyncBatchNorm 的权衡" only="pytorch"}

<!--en:6e5c7db9-->
[同步统计量]{.kicker}

<!--en:42b5f2ad-->
按分片计算 BatchNorm 何时要紧，同步它又要付出什么代价？

<!--en:75a578c3-->
- **何时本地 BatchNorm 效果良好**：当每 GPU 分片大小 $b = B/k$ 较大（每 GPU $b \ge 32\text{--}64$ 张图像）时，分片均值与方差的方差较低，且避免了前向传播中的通信屏障。

<!--en:c08b1a43-->
- **何时需要 `nn.SyncBatchNorm`**：在目标检测或语义分割中，每 GPU 批量极小（每 GPU $b = 1\text{--}4$ 张高分辨率图像），本地统计量噪声过大；`nn.SyncBatchNorm.convert_sync_batchnorm(model)` 会在前向与反向传播的**每一个 BatchNorm 层**插入全归约（增加数十个受延迟 $\alpha$ 支配的同步点）。

<!--en:4ce2697d-->
::: {.slide title="检查编译后 HLO 中生成的集合通信" only="jax"}

<!--en:8b56306d-->
[编译器集合通信]{.kicker}

<!--en:60128aae-->
用 `allreduce_megabytes` 解析编译后的 HLO 文本（`compiled.as_text()`），可以同时确认两个合并梯度缓冲区与全局 BatchNorm 归约：

<!--en:fa62ed27-->
- **两个大缓冲区 + 74 次微小调用**：两个大全归约（$25.8\text{ MB}$ 与 $18.9\text{ MB}$）承载全部 $44.7\text{ MB}$ 参数梯度；$74$ 次小全归约（共 $0.10\text{ MB}$）在前向与反向传播中同步全部 20 个 BatchNorm 层的逐通道均值、方差与激活梯度。

<!--en:535d16b0-->
::: {.slide title="分布式训练中的静默数据分片错误"}

<!--en:aa8e1c30-->
[实践陷阱]{.kicker}

<!--en:155555e4-->
- **错误 1（各 rank 拿到相同分片）**：切片偏移中漏掉 `rank`（或用 `P()` 放置索引）会让全部 $k$ 块 GPU 在完全相同的 $b$ 个样本上计算，白白浪费 $k-1$ 块 GPU。

<!--en:877cda21-->
- **错误 2（各 rank 各自未设共享种子洗牌）**：独立的随机排列会在各 rank 间*有放回*地采样样本，而不是互不重叠地划分整个轮次。

<!--en:1c7303e5-->
- **第 1 步防线**：共享轮次随机种子，并断言各 rank 间小批量校验和互不相同。

<!--en:f9b47f8f-->
::: {.slide title="界定暴露通信时间：无重叠对比桶模型"}

<!--en:f71d221d-->
[理论预测]{.kicker}

<!--en:ac235475-->
我们先在裸 $256\text{ MB}$ NCCL 全归约上测量 $\beta_{\textrm{link}}$（总线带宽 $\sim 2.4\text{ GB/s}$，即 $\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$），再计算弱扩展下暴露通信时间 $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ 的两个理论界：

<!--en:d5005e2e-->
- **两个明确预测**：无重叠时，暴露通信应为 **$\sim 18\text{ ms}$**（$k=2$）和 **$\sim 28\text{ ms}$**（$k=4$）；理想桶重叠下，仅最后一个桶/缓冲区暴露（$k=2$ 时 **$4\text{--}8\text{ ms}$**，$k=4$ 时 **$5\text{--}12\text{ ms}$**）。

<!--en:ff262940-->
::: {.slide title="四块 GPU 上的弱扩展：3.1–3.3× 吞吐量"}

<!--en:71a06e07-->
[实测弱扩展]{.kicker}

<!--en:0b28927f-->
在 $k \in \{1, 2, 4\}$ 块 GPU 上固定每 GPU 批量大小为 $b = 256$ 张图像，测量弱扩展吞吐量与暴露通信时间 $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$：

<!--en:1a5b0948-->
四块 GPU 取得 **$3.1\text{--}3.3\times$ 单 GPU 吞吐量**（扩展效率 $77\text{--}83\%$），实测暴露通信时间符合**无重叠预测**（$k=2$ 时 $\sim 18\text{ ms}$，$k=4$ 时 $\sim 28\text{ ms}$），而非理想桶模型。

<!--en:c8950dcf-->
::: {.slide title="四块 GPU 上的强扩展：计算占比缩水"}

<!--en:e9389891-->
[实测强扩展]{.kicker}

<!--en:d16540a6-->
固定全局批量 $B = 512$（每 GPU $b = 512/k$）、$k \in \{1, 2, 4\}$ 下的强扩展：

<!--en:d325cd8d-->
- **为何 $k = 4$ 时强扩展掉得更快**：$k = 4$ 时每块 GPU 仅处理 $128$ 张图像（本地反向计算时间较 $b = 256$ 减半），而 $45\text{ MB}$ 梯度全归约流量 $\frac{2(k-1)}{k}S = 1.5\,S$ 丝毫未减。

<!--en:b794134a-->
::: {.slide title="为何重叠隐藏如此之少？剖析 GPU 0"}

<!--en:c7cfc960-->
[检验桶模型假设]{.kicker}

<!--en:a25d5f46-->
为弄清为何即便桶在 `backward()` 期间就已启动，暴露通信仍与无重叠公式吻合，我们在三种运行中剖析 GPU 0：（1）1 块 GPU，（2）2 块 GPU 不通信（`no_sync` / `shard_map`），以及（3）2 块 GPU 完整通信：

<!--en:b7bbd273-->
**桶模型的第 3 条假设失效**：虽然 NCCL 通信内核在时间上确实与反向传播重叠，但**与 NCCL 并行运行的反向计算内核变慢了 $8\text{--}13\text{ ms}$**，吞噬了重叠省下的大部分时间。

<!--en:a6a406dd-->
::: {.slide title="主机中转 NCCL 复制内核引发的 SM 争用" only="pytorch"}

<!--en:f08d41f0-->
[传输瓶颈]{.kicker}

<!--en:338f8c3e-->
为何在我们的工作站上运行 NCCL 全归约会拖慢并发的卷积内核？

<!--en:2927e363-->
- **无点对点（P2P）时 NCCL 如何搬运数据**：由于消费级 RTX 4090 缺乏 NVLink 与 PCIe P2P，NCCL 通过运行**专用 GPU SM 内核**经共享主机内存（`SHM`）中转每个数据块，在 PCIe 上读写并在 SM 上求和。

<!--en:b29c6dd8-->
- **资源争用**：这些 NCCL SM 内核会与反向卷积和 GEMM 内核直接争夺**流式多处理器**与 **DRAM 显存带宽**。

<!--en:5f0a1604-->
用 `NCCL_SHM_USE_CUDA_MEMCPY=1` 将主机中转复制卸载到 DMA 复制引擎，虽能把裸全归约带宽提升 $4\text{--}5\times$，但与反向计算重叠时会令 PyTorch DDP 死锁；传输标志务必在实际训练循环中验证。

<!--en:ca762d90-->
::: {.slide title="主机中转 NCCL 复制内核引发的 SM 争用" only="jax"}

<!--en:f08d41f0-2-->
[传输瓶颈]{.kicker}

<!--en:338f8c3e-2-->
为何在我们的工作站上运行 NCCL 全归约会拖慢并发的卷积内核？

<!--en:2927e363-2-->
- **无点对点（P2P）时 NCCL 如何搬运数据**：由于消费级 RTX 4090 缺乏 NVLink 与 PCIe P2P，NCCL 通过运行**专用 GPU SM 内核**经共享主机内存（`SHM`）中转每个数据块，在 PCIe 上读写并在 SM 上求和。

<!--en:b29c6dd8-2-->
- **资源争用**：这些 NCCL SM 内核会与反向卷积和 GEMM 内核直接争夺**流式多处理器**与 **DRAM 显存带宽**。

<!--en:75df2a19-->
用 `NCCL_SHM_USE_CUDA_MEMCPY=1` 将主机中转复制卸载到 DMA 复制引擎，虽能把裸全归约带宽提升 $4\text{--}5\times$，但裸微基准无法说明重叠训练循环的表现；传输标志务必在实际训练循环中验证。

<!--en:f2f2fd7e-->
::: {.slide title="PCIe 主机中转与 NVLink 互联对比"}

<!--en:0c8a12a8-->
[互联影响]{.kicker}

<!--en:b31cad40-->
- **消费级 PCIe 4.0 经主机内存（$\sim 2.4\text{ GB/s}$ 总线）**：$k=4$ 时 $45\text{ MB}$ 全归约耗时 $\sim 28\text{ ms}$ 且争用 SM，弱扩展效率为 $77\text{--}83\%$（$3.1\text{--}3.3\times$）。

<!--en:9e6c2e94-->
- **数据中心 NVLink 4/5（$450\text{--}900\text{ GB/s}$）**：同样的 $45\text{ MB}$ 全归约经由专用互联引擎在 $< 0.2\text{ ms}$ 内完成，扩展效率 $>99\%$（$\approx 4.0\times$）。

<!--en:7a261daa-->
- **下一堵墙**：即便在 NVLink 上，DDP 仍在每块 GPU 上复制全部 $16N$ 字节状态（§{sec_sharding}）。

<!--en:94b9cc06-->
::: {.slide title="概念检验：分桶、BatchNorm 与扩展性" only="pytorch"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:1ee91468-->
用三个诊断问题检验你对生产级数据并行的掌握：

<!--en:7284b3af-->
1. DDP 按什么参数顺序将梯度打包进桶？为什么按前向层顺序（$1, 2, \ldots, L$）打包会破坏通信重叠？

<!--en:4b6706f7-->
2. 在我们的四块 RTX 4090 上，每 GPU $b = 256$ 张图像时的弱扩展效率为 $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$（$t_1 \approx 100\text{ ms}$ 计算 + $28\text{ ms}$ 暴露全归约）。如果在运行全归约之前，每块 GPU 先累积 $a = 5$ 个 $256$ 张图像的微批量梯度（前 $4$ 个微批量使用 `model.no_sync()`），弱扩展效率 $E(4)$ 会变为多少？

<!--en:df806d12-->
3. 在含 `BatchNorm` 的网络上运行单步校验，对比 2 GPU 训练与 1 GPU 训练时，默认 `DDP` 与哪一种单 GPU 参考一致？

<!--en:557b98b6-->
**解答**：

<!--en:71f82d96-->
1. **逆序参数顺序（$L, L-1, \ldots, 1$）**：因为 `backward()` 从第 $L$ 层倒推回第 $1$ 层产生梯度。包含第 $1$ 层的前向顺序桶必须等到 `backward()` 彻底结束才能启动。

<!--en:518d6017-->
2. **$\mathbf{E(4) \approx 95\%}$**：本地计算增长 $5\times$ 至 $5 \times 100 = 500\text{ ms}$，而单次全归约仍为 $28\text{ ms}$，于是 $E(4) = \frac{500}{500 + 28} \approx 94.7\%$（代价是全局批量扩大 $5\times$ 至 $B = 5 \times 4 \times 256 = 5{,}120$）。

<!--en:eaf3cd9c-->
3. **`DDP`** 默认使用每分片本地统计量（与**单 GPU 累积两半 $B/2$** 一致）。

<!--en:2de9da18-->
::: {.slide title="概念检验：分桶、BatchNorm 与扩展性" only="jax"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:1ee91468-2-->
用三个诊断问题检验你对生产级数据并行的掌握：

<!--en:e624febf-->
1. 梯度应当按什么参数顺序打包进桶？为什么按前向层顺序（$1, 2, \ldots, L$）打包会破坏通信重叠？

<!--en:a1825221-->
2. 在我们的四块 RTX 4090 上，每 GPU $b = 256$ 张图像时的弱扩展效率为 $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$（$t_1 \approx 100\text{ ms}$ 计算 + $28\text{ ms}$ 暴露全归约）。如果在运行全归约之前，每块 GPU 先累积 $a = 5$ 个 $256$ 张图像的微批量梯度，弱扩展效率 $E(4)$ 会变为多少？

<!--en:d91f24c3-->
3. 在含 `BatchNorm` 的网络上运行单步校验，对比 2 GPU 训练与 1 GPU 训练时，`Auto` 分片与哪一种单 GPU 参考一致？

<!--en:557b98b6-2-->
**解答**：

<!--en:71f82d96-2-->
1. **逆序参数顺序（$L, L-1, \ldots, 1$）**：因为 `backward()` 从第 $L$ 层倒推回第 $1$ 层产生梯度。包含第 $1$ 层的前向顺序桶必须等到 `backward()` 彻底结束才能启动。

<!--en:518d6017-2-->
2. **$\mathbf{E(4) \approx 95\%}$**：本地计算增长 $5\times$ 至 $5 \times 100 = 500\text{ ms}$，而单次全归约仍为 $28\text{ ms}$，于是 $E(4) = \frac{500}{500 + 28} \approx 94.7\%$（代价是全局批量扩大 $5\times$ 至 $B = 5 \times 4 \times 256 = 5{,}120$）。

<!--en:a2264ab8-->
3. **`Auto` 分片**会为 BatchNorm 统计量插入跨 GPU 归约（与**单 GPU 完整批量 $B$** 一致）。

<!--en:41573c56-->
::: {.slide title="小结：生产级数据并行与通信重叠" only="pytorch"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:245fd9ed-->
- **SPMD 执行**：`torchrun` + `DDP`（$k$ 个进程）消除单线程 $k \cdot h_{\textrm{step}}$ 瓶颈。

<!--en:6de04781-->
- **逆序分桶**：按逆序将梯度打包成 $25\text{--}30\text{ MiB}$ 的桶，使 NCCL 全归约与反向传播流水线化执行。

<!--en:8854fcb2-->
- **验证与争用**：务必运行单步校验（捕获 BatchNorm 与分片错误），并在主机中转的 PCIe 链路上剖析 SM 争用。

<!--en:d278285f-->
::: {.slide title="小结：生产级数据并行与通信重叠" only="jax"}

<!--en:c5a222f8-2-->
[核心要点]{.kicker}

<!--en:92c2b61f-->
- **SPMD 执行**：`jax.jit` + `NamedSharding`（1 个编译程序）消除单线程 $k \cdot h_{\textrm{step}}$ 瓶颈。

<!--en:6de04781-2-->
- **逆序分桶**：按逆序将梯度打包成 $25\text{--}30\text{ MiB}$ 的桶，使 NCCL 全归约与反向传播流水线化执行。

<!--en:8854fcb2-2-->
- **验证与争用**：务必运行单步校验（捕获 BatchNorm 与分片错误），并在主机中转的 PCIe 链路上剖析 SM 争用。
