<!--en:bd41d179-->
# 对训练状态进行分片

<!--en:4cf89bb8-->
在 :numref:`sec_memory_precision` 中我们看到，以 fp32 使用 Adam 训练时，每个参数需要存储 16 字节——权重、梯度以及 Adam 的两个矩估计各占 4 字节。对于我们的 18 块、10 亿参数 GPT，这部分固定状态在读入哪怕一个词元之前就已占满 24 GiB 显卡中的 15.1 GiB，而数据并行（:numref:`sec_multi_gpu`、:numref:`sec_multi_gpu_concise`）会在每块 GPU 上复制全部 16 字节。如果我们将 GPT 的深度翻倍到 36 块（19.2 亿参数，28.6 GiB 状态），那么四块 24 GiB GPU 上的数据并行和单块 GPU 一样无力训练它。

<!--en:f94066ad-->
$k$ 块 GPU 能否训练单张卡都装不下的模型？答案是肯定的，因为 GPU 只有在计算某个块的前向或反向传播时才需要该块的完整权重，而且它从头到尾都不需要完整梯度或完整优化器状态。因此，$k$ 块 GPU 可以各自只存储权重、梯度和优化器矩估计的 $1/k$，在每个块运行前按需全收集该块的权重，并在产生梯度后立即对该块梯度执行归约散播。

<!--en:8cc4f943-->
我们先在仅跟踪形状的 meta 设备上验证：36 块 GPT 的 $16N$ 字节训练状态确实超过了单块 RTX 4090 的 24 GiB 容量：

<!--en:4617892b-->
## 划分优化器状态、梯度与权重

<!--en:b6eaf86a-->
在标准数据并行中，全部 $k$ 块 GPU 都持有完全相同的 Adam 矩估计副本，并执行完全相同的优化器更新。*零冗余优化器*（*Zero Redundancy Optimizer*，*ZeRO*）系列方法 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` 分三个递进阶段消除这种冗余（:numref:`tab_mgp-zero`）：

<!--en:c943fe60-->
* **ZeRO 第 1 阶段**仅划分优化器状态：每块 GPU 只保存 $1/k$ 参数的 Adam 双矩估计（每参数 $8 + 8/k$ 字节）。它不再执行全归约（$=\text{reduce-scatter} + \text{all-gather}$，见 :numref:`subsec_mg-ring`），而是先对梯度执行归约散播，使每块 GPU 收到其负责的 $1/k$ 分片的求和梯度，更新自己的参数，再对更新后的权重执行全收集——移动的字节数与数据并行完全相同。

<!--en:2371aa8f-->
* **ZeRO 第 2 阶段**进一步划分梯度（每参数 $4 + 12/k$ 字节）：反向传播期间，每当一个梯度桶填满，就立即执行归约散播并释放非本卡拥有的 $1 - 1/k$ 梯度分片，同样不比数据并行多传输任何字节。

<!--en:146dff2a-->
* **ZeRO 第 3 阶段**，即*完全分片数据并行*（Fully Sharded Data Parallelism，FSDP）:cite:`Zhao.Gu.Varma.ea.2023`，连权重也一并分片（每参数 $16/k$ 字节）。在某个块执行前向或反向传播之前，通过全收集拼出它的完整权重；该块一结束，立即释放非本卡拥有的权重分片，并对该块的梯度执行归约散播（:numref:`fig_fsdp_lifecycle`）。

<!--en:d07e7ede-->
:在 $k$ 块 GPU 上使用 fp32 Adam 时，反向传播结束时每块 GPU 的训练状态占用，以及 36 块、19.2 亿参数 GPT 在 $k = 2$ 时的数值。

<!--en:f160e345-->
| 每块 GPU 持有 | 权重 | 梯度 | Adam 状态 | 每参数字节数 | GPT，$k = 2$ |

<!--en:4978c5e7-->
| 数据并行 | 全部 | 全部 | 全部 | 16 | 28.6 GiB |

<!--en:6fb3025f-->
| ZeRO 第 1 阶段 | 全部 | 全部 | $1/k$ | $8 + 8/k$ | 21.4 GiB |

<!--en:654ca3e8-->
| ZeRO 第 2 阶段 | 全部 | $1/k$ | $1/k$ | $4 + 12/k$ | 17.9 GiB |

<!--en:6891dea4-->
| ZeRO 第 3 阶段（FSDP） | $1/k$ | $1/k$ | $1/k$ | $16/k$ | 14.3 GiB |

<!--en:b6fcf1f3-->
![FSDP 下单块 GPU 上一个块权重的生命周期。在两次使用之间，该块处于分片状态，每块 GPU 仅持有其 $1/k$；其余块则始终保持分片。一次全收集为前向传播组装出完整块，随后将其释放。第二次全收集为反向传播组装出该块，随后再次释放，而一次归约散播让每块 GPU 留下属于自己的那份梯度。](../img/mdl-perf-fsdp-lifecycle.svg)

<!--en:da477b88-->
由于 FSDP 每步要对 $S = 4N$ 字节执行两次全收集（前向与反向）和一次归约散播——共三个集合通信阶段，而环形全归约只有两个——它的通信量是**数据并行的 $1.5\times$**。:numref:`tab_collectives` 总结了并行训练中最核心的四种集合通信操作，:numref:`fig_collectives` 展示了每种操作在两块 GPU 之间搬运的数据。

<!--en:51637ac0-->
![四种集合通信在两块 GPU 之间搬运数据前后的对照。GPU 0 初始持有块 $a_0, a_1$，GPU 1 持有 $b_0, b_1$；对于全收集，GPU $g$ 初始仅持有自己的分片即块 $g$。原始块为蓝色，求和结果为绿色。](../img/mdl-perf-collectives.svg)

<!--en:48924402-->
:数据并行与分片训练背后的集合通信操作。

<!--en:cf05ac75-->
| 集合通信 | 每块 GPU 最终获得 | 出现场景 |

<!--en:e0ced2ce-->
| 全归约（allreduce） | 完整总和 | 数据并行中的梯度 |

<!--en:3aa03358-->
| 归约散播（reduce-scatter） | 总和的一个 $1/k$ 分片 | ZeRO 与 FSDP 中的梯度 |

<!--en:3fbf4ab3-->
| 全收集（all-gather） | 拼接后的全部分片 | ZeRO 与 FSDP 中的权重 |

<!--en:d1e3cb62-->
| 全对全通信（all-to-all） | 来自每块 GPU 的不同切片 | 混合专家中的词元路由（:numref:`sec_moe`） |

<!--en:8c105a55-->
## 显存与通信

<!--en:4706d640-->
让我们预测 36 块 GPT 在 $k = 2$ 块 GPU 上采用 FSDP 时的峰值显存与单步时间，设置每块 GPU 2 条 1,024 词元序列并开启逐块激活检查点（:numref:`subsec_mp-checkpointing`）。

<!--en:3b593ca0-->
* **显存**：分片训练状态每块 GPU 占 $16N/2 = 14.3$ GiB。检查点激活值约占 1 MiB/词元（2,048 个词元约 2 GiB），再加上一到两个当前正处于全收集状态的块（每个约 0.2 GB），每块 GPU 的峰值显存至多约 **17 GiB**——稳稳低于 24 GiB。

<!--en:fa979f07-->
* **通信**：三个集合通信阶段各由每块 GPU 发送 $(k-1)S/k$ 字节，总通信时间为

  $$
  t_\textrm{comm} = \frac{3(k-1)}{k}\,S\,\beta_\textrm{link}.
  $$
  :eqlabel:`eq_fsdp_comm`

  注意 FSDP 的关键扩展性质：**增加 GPU 会将每块 GPU 的状态显存除以 $k$，但每块 GPU 每步发送的字节数却从 $1.5S$（$k = 2$ 时）增长并趋近于 $3S$（$k$ 很大时）**。只有让每块 GPU 处理更多词元，或换用更快的互联，才能降低通信在单步中的占比。

<!--en:c38baa04-->
我们先在 $k = 2$ 块 GPU 上测量 256 MiB 全收集的 $\beta_\textrm{link}$：

<!--en:e71ed503-->
利用实测的 $\beta_\textrm{link}$ 和 RTX 4090 的 82.6 TFLOP/s tf32 峰值（`peak_flops`），我们可以算出每 GPU 状态显存（$16N/k$）、通信时间（$3(k-1)S\beta_\textrm{link}/k$）以及带检查点的计算时间（$8NbT/P$）的纸面预测：

<!--en:d8e4559b-->
在经主机内存约 2.2 GB/s 的总线带宽下，每步搬运 $1.5S = 11.5$ GB 耗时约 5 s，而 2,048 个词元的算术计算只需约 0.4 s。由于 0.4 s 的计算掩盖不了 5 s 的通信，单步耗时应当在 5 s 左右。

<!--en:ccdcccea-->
## 双 GPU 分片训练

<!--en:33e0eb2b-->
现在我们在两块 GPU 上运行分片的 36 块 GPT 训练步，并在构造模型时确保没有任何一块 GPU 曾一次性物化过完整的 28.6 GiB 状态。

<!--en:104ab75c-->
在 PyTorch 中，我们在 `'meta'` 设备上构造模型，使用 `torch.distributed.fsdp` 中的 `fully_shard` 包装每个带检查点的块以及顶层模型，通过 `model.to_empty(device=device)` 仅物化当前 rank 的分片，然后原地初始化。

<!--en:982e1a82-->
接着我们用 `d2l.torchrun` 在 $k$ 个进程上启动 `TRAIN_FSDP`，并从 rank 0 收集峰值已分配显存（`peak_bytes`）、单步耗时（`times`）以及 NCCL 通信时间（`comm`）：

<!--en:b010f490-->
在 JAX 中，`fsdp_sharding` 将每个参数张量沿其首个能被 $k$ 整除的轴分片（`P('data')`），而 `create` 应用这一分片约束，使每块 GPU 只初始化属于自己的 `model` 与 `opt` 分片：

<!--en:f2a1ce6c-->
接下来，我们用 `nnx.remat` 包装每个块以开启激活检查点，在 `loss_fn` 中约束每个块的激活输出保持按批量分片（`data`），从而让 XLA 自动生成 FSDP 的全收集与归约散播，并在 `train_step` 中捐赠 `model` 与 `opt`，使更新后的状态原地覆盖旧分片：

<!--en:abe6c0d1-->
在运行训练步之前，我们在形状为 $(kb, T)$ 的批量分片词元批次 `X` 上编译 `train_step`，并查询 `compiled.memory_analysis()` 来检查被捐赠状态与临时缓冲区的每 GPU 占用：

<!--en:e7939c2f-->
为验证 XLA 生成了预期的 FSDP 集合通信，`collective_megabytes` 解析编译后的 HLO 文本，并统计每块 GPU 上各类集合通信操作的结果字节数：

<!--en:273274b6-->
统计 `compiled` 中的集合通信证实，`all-gather`（每步两次）和 `reduce-scatter`（每步一次）移动的字节量与预测一致：

<!--en:166f61d5-->
现在我们预热 `train_step`，计时三次重复，并对单步进行剖析，记录 NCCL 通信时间（`comm`）与峰值设备显存（`peak_bytes`）：

<!--en:1148a2a5-->
最后，我们报告实测的每 GPU 峰值显存、中位单步耗时，以及 GPU 0 在 NCCL 通信内核中花费的时间：

<!--en:a083b8f3-->
两块 GPU 都以每卡约 16 GiB 的峰值显存容纳了 36 块模型（低于我们的 17 GiB 上界），每步耗时约 5.5 s，其中 GPU 0 有超过 90% 的时间花在 NCCL 通信内核里——与我们 5 s 的纸面预测相差不到六分之一。在 NVLink 5（单向 900 GB/s）上，同样的 11.5 GB 集合通信只需约 13 ms，不到 0.4 s 计算时间的三十分之一。

<!--en:57aba994-->
这一对比也指明了*何时*应该分片：如果模型的训练状态连同合理的微批量可以放进单块 GPU（例如我们的 18 块 GPT），那么使用数据并行配合梯度累积（每个全局步仅通信一次）会比经 PCIe 运行 FSDP（每个微批量都要重新收集两次权重）快得多。

<!--en:30ac03ff-->
## 小结

<!--en:d634531c-->
数据并行在每块 GPU 上复制全部 $16N$ 字节的 fp32 Adam 状态。ZeRO 将这部分状态跨 $k$ 块 GPU 划分：第 1 阶段分片优化器矩估计（每参数 $8 + 8/k$ 字节），第 2 阶段同时分片梯度（每参数 $4 + 12/k$ 字节），两者每步移动的字节数都与环形全归约完全相同，为 $2(k-1)S/k$。第 3 阶段（FSDP）连权重也一并分片（每参数 $16/k$ 字节），在前向与反向传播时分别全收集每个块的权重并对梯度做归约散播，通信量是数据并行的 $1.5\times$（每 GPU $3(k-1)S/k$ 字节）。分片让两块 24 GiB GPU 得以训练 36 块 GPT，尽管它的 28.6 GiB 状态单独放在哪张卡上都装不下。

<!--en:2294243a-->
## 练习

<!--en:93e21771-->
1. **分片的代价**。● 以 $S = 4N$（一套完整 fp32 权重或梯度的字节数）为单位，统计每块 GPU 每步的通信量。
    1. ZeRO 第 3 阶段的一种变体将每个全收集来的块留在显存中，从前向传播一直保留到反向传播结束。这种做法省去了哪一次集合通信？又放弃了 :numref:`tab_mgp-zero` 中多少显存节省？
    1. 混合精度 FSDP 在每块 GPU 上保留 fp32 主权重与 Adam 分片，但以 bf16 全收集权重并以 bf16 归约散播梯度。将其每步传输的字节数与 fp32 数据并行比较，并将其每参数显存占用与 :numref:`tab_mgp-zero` 的最后一行比较。
    1. 对于 $k = 2$ 块 GPU、实测 $\beta_\textrm{link}$ 下的 36 块 GPT，每步每块 GPU 需要多少词元，才能使带检查点的计算时间（83 TFLOP/s 下 $8N$ FLOPs/词元）追平通信时间 :eqref:`eq_fsdp_comm`？这些激活值放得进显卡吗？为什么当 FSDP 在每个微批量都重新收集权重时，梯度累积帮不上忙？

<!--en:1f9dc34e-->
2. [extended] **分片优化器状态**。● 从 :numref:`sec_multi_gpu_concise` 中的 `TRAIN_DDP` 和 `torch.optim.Adam` 出发，手动实现 ZeRO 第 1 阶段 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020`。
    1. 将参数张量跨各 rank 划分，使每个 rank 大约拥有 $1/k$ 的参数并仅对其拥有的张量运行 Adam，随后用 `dist.broadcast` 从所属 rank 广播每个更新后的张量。验证若干步后参数与完整 DDP Adam 一致，并与 `torch.distributed.optim.ZeroRedundancyOptimizer` 作比较。
    1. 测量 $k = 2$ 和 $k = 4$ 时开启与关闭分片的已分配显存和峰值显存，并比较 DDP 全归约加所属 rank 广播的总发送字节数与第 1 阶段的归约散播加全收集。

<!--en:d13a5945-->
3. [code] **张量并行与数据并行对比**。● 考虑 $k$ 台设备上的 MLP 块 $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$，其中 $\mathbf{X} \in \mathbb{R}^{n \times d}$、$\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$、$\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$。张量并行（:numref:`fig_splitting`，:cite:`shoeybi2019megatron`）按列切分 $\mathbf{W}_1$，按行切分 $\mathbf{W}_2$。
    1. 证明每台设备无需通信即可算出一个局部的 $n \times d$ 输出，且将 $k$ 份局部输出求和即得 $\mathbf{Y}$。前向传播需要哪种集合通信？反向传播求 $\nabla_{\mathbf{X}}$ 又需要哪种集合通信？
    1. 比较张量并行与数据并行下每台设备每步发送的数值个数，并求出张量并行发送数据更少的词元数上界 $n$。为何张量并行仍然局限于高速节点内 NVLink 域？
    1. 在一维 `DeviceMesh` 上结合 `ColwiseParallel()` 与 `RowwiseParallel()` 使用 `parallelize_module`，并用 `CommDebugMode` 统计前向与反向集合通信次数。
   :exlabel:`ex_mgp-tensor`

<!--en:8f3c0a63-->
2. [extended] **分片优化器状态**。● 从 :numref:`sec_multi_gpu_concise` 中的 `train_step` 和 `optax.adam` 出发，声明式实现 ZeRO 第 1 阶段 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020`。保持模型参数复制（`P()`），并用 `fsdp_sharding` 放置 `nnx.state(opt)` 的叶节点。
    1. 如有需要，通过 `jax.sharding.reshard` 确保参数在 `train_step` 结束时保持复制状态，并验证多步参数更新与复制版 Adam 一致。
    1. 用 `collective_megabytes` 检查编译后的单步，并将 $k = 2$ 和 $k = 4$ 时的集合通信及活跃/峰值显存与 :numref:`tab_mgp-zero` 作对比。

<!--en:7d3b57ef-->
3. [code] **张量并行与数据并行对比**。● 考虑 $k$ 台设备上的 MLP 块 $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$，其中 $\mathbf{X} \in \mathbb{R}^{n \times d}$、$\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$、$\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$。张量并行（:numref:`fig_splitting`，:cite:`shoeybi2019megatron`）按列切分 $\mathbf{W}_1$（`P(None, 'data')`），按行切分 $\mathbf{W}_2$（`P('data', None)`）。
    1. 证明每台设备无需通信即可算出一个局部的 $n \times d$ 输出，且将 $k$ 份局部输出求和即得 $\mathbf{Y}$。前向传播需要哪种集合通信？反向传播求 $\nabla_{\mathbf{X}}$ 又需要哪种集合通信？
    1. 比较张量并行与数据并行下每台设备每步发送的数值个数，并求出张量并行发送数据更少的词元数上界 $n$。为何张量并行仍然局限于高速节点内 NVLink 域？
    1. 在 `Auto` 网格上将 $\mathbf{W}_1$ 放为 `P(None, 'data')`、$\mathbf{W}_2$ 放为 `P('data', None)`、$\mathbf{X}$ 设为复制，对前向与反向传播做 JIT 编译，并检查生成的集合通信。
   :exlabel:`ex_mgp-tensor`

<!--en:f98d8942-->
4. **预取下一个块**。在 FSDP 的前向传播中，设单个块的全收集时间为 $g$，计算时间为 $c$。无重叠时，$L$ 个块耗时 $L(g + c)$；预取会在第 $l$ 块计算的同时发起第 $l + 1$ 块的全收集。
    1. 证明预取将前向传播时间缩减为 $g + (L-1)\max(g, c) + c$，并解释为何任何调度都不可能快于 $L\max(g, c)$。
    1. 对 36 块 GPT 的单个块（$50$M 参数，每 GPU 2,048 词元，83 TFLOP/s），分别在我们的 PCIe 链路与 NVLink 5（900 GB/s）上求 $g$ 与 $c$，并说明预取在两种互联上各自能省下多少时间。

<!--en:3ee51ae5-->
[讨论](https://d2l.discourse.group/t/36886)

<!--en:214c5972-->
ZeRO 与完全分片数据并行（FSDP）<br>**16N 状态瓶颈 · ZeRO 第 1–3 阶段 · 全收集与归约散播 · FSDP 生命周期 · 通信与显存权衡**

<!--en:39dbafcc-->
::: {.slide title="当 16N 参数状态本身就超出单卡显存时"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:974ac1de-->
将我们的 10 亿参数 GPT 从 $18$ 块翻倍到 $36$ 块（宽度 $d = 2048$）会得到一个 $1.92\text{B}$ 参数模型，其 `float32` Adam 状态（$16N$ 字节）已放不进 $24\text{ GiB}$ 的 RTX 4090：

<!--en:842c633b-->
- **为何数据并行无能为力**：标准 DDP 会在每块 GPU 上复制全部 $16\text{ B/param}$（$28.6\text{ GiB}$），因此四张 $24\text{ GiB}$ 显卡和单卡一样，还没处理第一个词元就会显存溢出。

<!--en:05f1f61d-->
::: {.slide title="为何在 k 块 GPU 上复制状态存在冗余"}

<!--en:5e1073f6-->
[核心洞见]{.kicker}

<!--en:9cd5c2c2-->
- **权重（$\mathbf{W}_\ell$，$4\text{ B/param}$）**：仅在第 $\ell$ 块执行前向或反向传播时才需要。

<!--en:e8f295e3-->
- **梯度（$\nabla\mathbf{W}_\ell$，$4\text{ B/param}$）**：仅从第 $\ell$ 块反向传播结束持续到优化器更新之前才需要。

<!--en:534d7df8-->
- **Adam 矩估计（$\mathbf{m}, \mathbf{v}$，$8\text{ B/param}$）**：**仅在单步末尾的逐元素 Adam 更新中**被访问——$k$ 块 GPU 各自只需拥有并更新 $1/k$ 的参数。

<!--en:5d82e95a-->
::: {.slide title="ZeRO 的三个阶段：各阶段单卡显存对比"}

<!--en:8c793f18-->
[ZeRO 分类]{.kicker}

<!--en:fc8e69f6-->
- **ZeRO-1（$8 + 8/k\text{ B/param}$）**：跨 $k$ 块 GPU 分片 Adam 矩估计 $\mathbf{m}, \mathbf{v}$（我们的 $1.92\text{B}$ GPT 在 $k=2$ 时为 $21.4\text{ GiB}$）。

<!--en:2f13cd68-->
- **ZeRO-2（$4 + 12/k\text{ B/param}$）**：同时分片矩估计与梯度（$k=2$ 时为 $17.9\text{ GiB}$），通信量与 DDP 同为 $2\,\frac{k-1}{k}S$。

<!--en:cf1ff427-->
- **ZeRO-3 / FSDP（$16/k\text{ B/param}$）**：将权重、梯度与矩估计全部分片（$k=2$ 时为 $14.3\text{ GiB}$，留出 $\sim 10\text{ GiB}$ 给激活值）。

<!--en:40665bcf-->
::: {.slide title="分片训练背后的集合通信原语"}

<!--en:67dff45d-->
[集合通信操作]{.kicker}

<!--en:66919a60-->
- **环形全归约 = 归约散播 + 全收集**：将一次 $\frac{2(k-1)}{k}S$ 求和拆分为两个各传输 $\frac{k-1}{k}S$ 字节的半集合操作。

<!--en:cdd8936a-->
- **归约散播（$\text{Full } S \to \text{Summed } S/k$）**：跨 GPU 对梯度求和，并将第 $j$ 个分片送达其所属的 GPU $j$。

<!--en:0cf1cef3-->
- **全收集（$\text{Shard } S/k \to \text{Full } S$）**：在某层运行前即时重建完整权重，或在分片优化器更新后拼回完整权重。

<!--en:218963e7-->
::: {.slide title="ZeRO 第 1 阶段：零额外通信分片优化器矩估计"}

<!--en:f2456114-->
[ZeRO 第 1 阶段]{.kicker}

<!--en:ae23fc50-->
- **把 Adam 插在全归约的两半之间**：（1）归约散播梯度（$\frac{k-1}{k}S$），（2）用本卡拥有的 $1/k$ Adam 矩估计更新本卡拥有的 $1/k$ 权重，（3）全收集更新后的权重（$\frac{k-1}{k}S$）。

<!--en:cea32378-->
- **零额外通信字节**：每块 GPU 总流量仍为 $\frac{2(k-1)}{k}S$，与标准 DDP 相同，同时将 Adam 状态显存缩减 $k\times$。

<!--en:f2093eb9-->
::: {.slide title="ZeRO 第 2 阶段：流式归约散播梯度"}

<!--en:8d7acada-->
[ZeRO 第 2 阶段]{.kicker}

<!--en:6c2247a7-->
既然每块 GPU 只更新 $1/k$ 的参数，何必把全部 $4N$ 字节的梯度留到反向传播结束？**ZeRO 第 2 阶段**将梯度释放融入反向传播：

<!--en:f90afe4c-->
- **`backward()` 期间分桶归约散播**：反向传播一算完某个块或桶的梯度，各 GPU 立即对该桶发起**归约散播**。

<!--en:9c3b5f14-->
- **即时释放非自有分片**：每块 GPU 只保留属于自己的那份求和后的 $1/k$ 梯度切片，并在下一个反向块运行前立刻释放其余 $(k-1)/k$ 梯度切片。

<!--en:27e2a04b-->
- **通信量与 DDP 相同**：纵观整个反向传播及步末权重全收集，每块 GPU 仍共传输 $\frac{2(k-1)}{k}S$ 字节，却从未同时物化过完整的 $4N$ 梯度张量。

<!--en:f3e5680d-->
::: {.slide title="ZeRO 第 3 阶段（FSDP）：块权重的收集与释放"}

<!--en:939754cb-->
[完全分片数据并行]{.kicker}

<!--en:8f34fb2e-->
- **对权重分片（总状态 $16N/k$）**：在两次使用之间，每块 GPU 只存储每个块权重的 $1/k$。

<!--en:ecf1f68b-->
- **逐块生命周期**：在第 $\ell$ 块运行**前向传播**前，一次**全收集**将其完整权重拼装到临时缓冲区，第 $\ell$ 块一结束便立即释放。**反向传播**时，第二次**全收集**重新拼装第 $\ell$ 块的权重，随后对第 $\ell$ 块的梯度执行**归约散播**并立刻释放权重。

<!--en:f3069360-->
::: {.slide title="FSDP 通信代价：数据并行通信量的 1.5×"}

<!--en:cd44412f-->
[通信模型]{.kicker}

<!--en:84b3ef16-->
- **DDP 流量的 $1.5\times$**：因为 FSDP 在前向传播后释放了收集来的权重，反向传播时必须多做一次全收集（$3$ 个集合阶段对比 $2$ 个）。

<!--en:bd6d5aef-->
- **随 $k$ 增大的扩展规律**：增加 GPU 会降低稳态显存（$16N/k \downarrow$），但每块 GPU 的通信量会从 $1.5\,S$（$k=2$）攀升并趋近于 $3S$（$k \to \infty$）。

<!--en:d3dd03aa-->
::: {.slide title="在两块 RTX 4090 上测量全收集带宽"}

<!--en:37794ebb-->
[链路校准]{.kicker}

<!--en:60816398-->
在 $k = 2$ 块 GPU 上运行 36 块 GPT 之前，我们先在两块 RTX 4090 上用 $256\text{ MiB}$ 全收集校准 $\beta_{\textrm{link}}$：

<!--en:af7e39d8-->
- **一致的主机中转链路速率**：每块 GPU 发送 $256\text{ MiB}$ 输出的 $(k-1)/k = 1/2$（$128\text{ MiB}$），总线带宽为 $\sim 2.2\text{--}2.3\text{ GB/s}$（$\beta_{\textrm{link}} \approx 0.43\text{--}0.45\text{ ns/B}$），与 §{sec_multi_gpu_concise} 中的裸全归约链路速率一致。

<!--en:378ce7de-->
::: {.slide title="预测 1.9B GPT 的显存、通信与计算"}

<!--en:649eb15a-->
[单步预测]{.kicker}

<!--en:d0078a9c-->
现在我们预测 36 块、$1.92\text{B}$ 参数 GPT（$S = 4N = 7.7\text{ GB}$）在 $k = 2$ 块 GPU 上的一步 FSDP 的峰值显存、通信时间与计算时间（每 GPU $b = 2$ 条长度 $T = 1{,}024$ 的序列，开启逐块激活检查点）：

<!--en:ffae7134-->
- **显存预测（$\le 17\text{ GiB} < 24\text{ GiB}$）**：分片状态 $16N/2 = 14.3\text{ GiB}$ + 检查点激活值（$\sim 1\text{ MiB/token} \times 2{,}048 \approx 2\text{ GiB}$）+ 1–2 个活跃的全收集块（$\sim 0.4\text{ GiB}$）$\approx 16.7\text{ GiB}$。

<!--en:061ae86e-->
- **时间预测（$\sim 5\text{ s}$ 通信对比 $0.4\text{ s}$ 计算）**：$k = 2$ 时，每块 GPU 经 $2.2\text{ GB/s}$ PCIe 链路传输 $1.5\,S = 11.5\text{ GB}$（$\sim 5.0\text{ s}$），远超 $0.4\text{ s}$ 的 `tf32` 算术计算（带检查点为 $8N$ FLOPs/词元）。

<!--en:297a373a-->
::: {.slide title="PyTorch 中的 meta 设备初始化与 fully_shard" only="pytorch"}

<!--en:98bce545-->
[PyTorch 中的 FSDP]{.kicker}

<!--en:43f4b79d-->
为避免启动时在任何单块 GPU 上分配完整的 $28.6\text{ GiB}$ 状态，我们在零显存的 `'meta'` 设备上构造模型，用 `fully_shard` 对每个块分片，再通过 `to_empty` 仅物化本地分片：

<!--en:9a4fa79a-->
- **为何逐块包装 `fully_shard`**：在块边界包装可确保每次只全收集一个 $50\text{M}$ 参数的块（$\sim 200\text{ MB}$），而非整个 $1.92\text{B}$ 参数模型。

<!--en:a01b2fe4-->
::: {.slide title="避免多进程 FSDP 启动时的主机内存溢出" only="pytorch"}

<!--en:081c51a0-->
[初始化规范]{.kicker}

<!--en:e6288fc8-->
当 `torchrun` 在单台主机上启动 $k$ 个工作进程时，朴素的模型初始化甚至会在 FSDP 开始前就撑爆主机内存或 GPU 显存：

<!--en:d6b2012a-->
- **陷阱 1——在 `fully_shard` 前于 GPU 上物化**：在调用 `fully_shard` 之前执行 `d2l.GPT(**config).to(device)` 会在单卡上分配 $4N = 7.7\text{ GB}$；对于更大模型（$7\text{B+}$），这会立即触发 CUDA OOM。

<!--en:25bbfbd2-->
- **陷阱 2——主机内存中同时出现 $k$ 份副本**：若全部 $k = 8$ 个进程同时在 CPU 内存中构造并初始化一个 $30\text{ GB}$ 模型，就会消耗 $8 \times 30 = 240\text{ GB}$ 主机内存。

<!--en:9474ff4b-->
- **生产级模式**：在 `torch.device('meta')` 上构造 $\to$ 逐块应用 `fully_shard` $\to$ 用 `model.to_empty(device=device)` 分配本地 $1/k$ GPU 存储 $\to$ 直接向分片的 `DTensor` 中初始化或流式加载检查点。

<!--en:bdf836d1-->
::: {.slide title="JAX 中的声明式参数与激活分片" only="jax"}

<!--en:4307d10f-->
[JAX 中的 FSDP]{.kicker}

<!--en:9256a6b5-->
在 JAX 中，FSDP 无需手写任何全收集或归约散播代码：我们沿首个能被 $k$ 整除的轴分片每个参数张量（`fsdp_sharding`），并约束每个块的激活输出保持按批量分片（`P('data')`）：

<!--en:d7362e20-->
- 由于块权重在 `'data'` 上分片，块激活值*也*在 `'data'` 上分片，XLA 会自动在矩阵乘法前生成块权重的全收集，并在反向传播中生成权重梯度的归约散播。

<!--en:b42d90d7-->
- **精确的流量吻合**：按 HLO 结果大小计（$k=2$ 时为发送字节数的 $2 \times$），全收集产出 $2S \approx 15.0\text{ GB}$（发送 $S = 7.5\text{ GB}$），归约散播产出 $S/2 \approx 3.8\text{ GB}$（发送 $3.8\text{ GB}$），合计 $11.3\text{ GB} \approx 1.5\,S$。

<!--en:c803ae9c-->
::: {.slide title="检查 XLA 的单卡显存规划与缓冲区捐赠" only="jax"}

<!--en:6be3765f-->
[编译器显存规划]{.kicker}

<!--en:4b51524b-->
在运行哪怕一步之前先查询 `compiled.memory_analysis()`，即可确认 XLA 的静态显存规划稳稳落在每 GPU $24\text{ GiB}$ 以内：

<!--en:30c55f2f-->
- **缓冲区捐赠（`donate_argnums=(0, 1)`）**：将旧的分片权重与 Adam 矩估计缓冲区（$10.7\text{ GiB} = 12N/2$）标记为可原地复用给更新后的状态；若不做缓冲区捐赠，优化器更新期间同时保留新旧两份状态会需要 $2 \times 10.7 = 21.4\text{ GiB}$ 并触发 OOM。

<!--en:f7c44630-->
::: {.slide title="实测 FSDP 单步：16 GiB 峰值，90% 为通信"}

<!--en:dbb2c465-->
[实验验证]{.kicker}

<!--en:c62bb76c-->
在两块 $24\text{ GiB}$ RTX 4090 上运行 36 块、$1.92\text{B}$ 参数 GPT 单步，同时验证了我们的显存与耗时预测：

<!--en:02b7140a-->
- **显存游刃有余**：每块 GPU 峰值显存为 **$\sim 16\text{ GiB}$**（低于 $17\text{ GiB}$ 上界），成功训练单卡无法容纳的 $28.6\text{ GiB}$ 状态模型。

<!--en:8f6ea900-->
- **PCIe 上通信占主导**：每步耗时 **$\sim 5.5\text{ s}$**，其中 GPU 0 有超过 **$90\%$ 的时间（$\sim 5.0\text{ s}$）耗在 NCCL 通信内核中**，算术计算仅占 $\sim 0.4\text{ s}$。

<!--en:b31c925b-->
::: {.slide title="主机中转 PCIe 与 NVLink 5 互联下的 FSDP 对比"}

<!--en:1c7e2089-->
[互联敏感度]{.kicker}

<!--en:92c65c19-->
- **主机中转 PCIe 4.0（$\sim 2.2\text{ GB/s}$）**：搬运 $1.5\,S = 11.5\text{ GB}$ 耗时 $\sim 5.0\text{ s}$，对比 $0.40\text{ s}$ 计算，单步深度受限于链路（计算占比 $\sim 7\%$）。

<!--en:580b942d-->
- **NVLink 4/5（$450\text{--}900\text{ GB/s}$）**：同样的 $11.5\text{ GB}$ 在 $13\text{--}26\text{ ms}$ 内即可完成，低于这些 GPU 的整步计算时间（B200/H100 `bf16` 峰值下为 $14\text{--}32\text{ ms}$）。

<!--en:5f61af62-->
- **块预取**：当 $g \le c$ 时，将第 $\ell+1$ 块的全收集与第 $\ell$ 块的计算重叠可完全隐藏通信。

<!--en:bd7a3f83-->
::: {.slide title="何时选择分片，何时选择复制加梯度累积"}

<!--en:69e9d074-->
[决策指南]{.kicker}

<!--en:4c286512-->
- **当 $16N$ 放得下时（如 $24\text{ GiB}$ 上的 1B GPT）**：选用 **DDP + 梯度累积**——各 GPU 在全部 $m$ 个微批量结束后**每个全局步仅通信一次**。

<!--en:9c457b05-->
- **为何 FSDP 在 PCIe 梯度累积下吃亏**：FSDP 在每个块结束后都释放权重，被迫在**每一个微批量都重新全收集两次权重**（多出 $2m\times$ PCIe 流量）。

<!--en:a9e82535-->
- **逐级升级阶梯**：仅当显存需求迫使时，才按 DDP $\to$ ZeRO-1/2 $\to$ ZeRO-3（FSDP）逐级升级。

<!--en:82d02841-->
::: {.slide title="概念检验：ZeRO 显存、FSDP 流量与互联"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:dedd14db-->
分析三个分片场景（$S = 4N$ 表示一套完整 `float32` 权重或梯度的字节数）：

<!--en:f15dc987-->
1. $N = 4 \times 10^9$ 个参数（$16N = 64\text{ GB}$ 的 `float32` Adam 状态）放在 $k = 4$ 块 GPU 上：反向传播结束后，在 **DDP**、**ZeRO-1**、**ZeRO-2** 和 **ZeRO-3（FSDP）** 下，每块 GPU 各自持有多少 GB 状态？

<!--en:f7419112-->
2. 混合精度 FSDP 保留 `float32` 分片，但以 `bfloat16`（$2\text{ B}$）全收集权重并归约散播梯度。与 `float32` DDP 相比，它每步每块 GPU 传输多少字节？

<!--en:a2522324-->
3. 当 FSDP 从 $k = 2$ 块 GPU 扩展到 $k = 64$ 块 GPU 时，每块 GPU 的状态显存变化几倍？每步每块 GPU 的通信量又变化几倍？

<!--en:557b98b6-->
**解答**：

<!--en:3da1bef2-->
1. **DDP（$16N$）**：$\mathbf{64\text{ GB}}$；**ZeRO-1（$(8 + 8/k)N = 10N$）**：$\mathbf{40\text{ GB}}$；**ZeRO-2（$(4 + 12/k)N = 7N$）**：$\mathbf{28\text{ GB}}$；**ZeRO-3 / FSDP（$16N/k = 4N$）**：每块 GPU $\mathbf{16\text{ GB}}$。

<!--en:c582273f-->
2. **流量低于 `float32` DDP**：将集合通信数据类型减半为 `bfloat16` 会把 $S_{\textrm{comm}}$ 从 $4N \to 2N = S/2$，因此 FSDP 的 3 个阶段共传输 $\frac{3(k-1)}{k} \frac{S}{2} = \mathbf{1.5\,\frac{k-1}{k}S}$ 字节（比 `float32` DDP 的 $\frac{2(k-1)}{k}S$ 反而*少* $25\%$）。

<!--en:89b4cc07-->
3. **显存下降 $32\times$**（$16N/2 \to 16N/64$），而**每块 GPU 通信量增长接近 $2\times$**（从 $k=2$ 时的 $3(1/2)S = 1.5\,S$ 增至 $k=64$ 时的 $3(63/64)S \approx 2.95\,S$）。

<!--en:9a53155d-->
::: {.slide title="小结：ZeRO 第 1–3 阶段与 FSDP 权衡"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:d851a9dd-->
| 策略 | 跨 $k$ 块 GPU 分片的对象 | 每参数显存（`fp32` Adam） | 每步集合通信 | 每 GPU 发送字节数（$S = 4N$） |

<!--en:2e6299c4-->
| **标准 DDP** | 仅小批量 | $16\text{ B}$ | 1 次全归约 | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:7123e5aa-->
| **ZeRO 第 1 阶段** | 优化器矩估计（$\mathbf{m}, \mathbf{v}$） | $8 + \frac{8}{k}\text{ B}$ | 1 次归约散播 + 1 次全收集 | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:62977595-->
| **ZeRO 第 2 阶段** | 矩估计 + 梯度（$\nabla \mathbf{W}$） | $4 + \frac{12}{k}\text{ B}$ | 分桶归约散播 + 1 次全收集 | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:4432a1a5-->
| **ZeRO 第 3 阶段（FSDP）** | 矩估计 + 梯度 + 权重（$\mathbf{W}$） | **$\frac{16}{k}\text{ B}$** | 2 次全收集 + 1 次归约散播 | **$\frac{3(k-1)}{k}S < 3S$** |

<!--en:7014f3c6-->
| **`bf16` 通信 FSDP** | 全部状态（`fp32` 主分片） | $\frac{16}{k}\text{ B}$（+ 当前活跃块） | 2 次 `bf16` 全收集 + 1 次 `bf16` 归约散播 | $\frac{1.5(k-1)}{k}S < 1.5S$ |
