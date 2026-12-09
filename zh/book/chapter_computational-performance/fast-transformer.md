<!--en:919572c4-->
# 案例研究：优化 Transformer

<!--en:10bac504-->
本章此前各节分别孤立出训练步缓慢的某一个成因以及消除它的改动：主机派发开销、小内核引发的访存流量、过宽的数值格式以及单 GPU 边界。真实的训练步往往同时受多个瓶颈拖累，消除其中一个又会把瓶颈转移到其余环节。这里我们像工程实践者一样拿起一个具体模型，追问它的训练步究竟能加快多少——以及各项改动应按何种顺序施加。

<!--en:5f655c8f-->
研究对象是 :numref:`sec_gpt` 中的 GPT，但将其宽度翻倍至 512（1,900 万参数）。在 64 个长度为 128 字节的窗口（$8{,}192$ 个词元）上执行一步训练，大约执行 $6 \times 1.9 \times 10^{7} \times 8{,}192 \approx 9 \times 10^{11}$ 次 FLOP：前向传播每参数每词元 2 次，反向传播 4 次。在 RTX 4090（bf16 下 $165\text{ TFLOP/s}$）上，这些算术运算只需不到 $6\text{ ms}$。而使用 AdamW 的普通 fp32 单步耗时约 $25\text{ ms}$。在这 $19\text{ ms}$ 差距中，仅张量数值格式就占去约 $6\text{ ms}$（tf32 Tensor Core 速率为 bf16 的一半，需要 $11\text{ ms}$）；剩余约 $13\text{ ms}$ 则是 Tensor Core 低于峰值运行或干脆空闲的时间。

<!--en:372e98c0-->
我们遵循 :numref:`sec_perf_model` 的方法：先计数、再预测、再测量、最后解释偏差。每次改动前，上一步的剖析结果界定了本次改动最多能带来多少收益；改动后，我们将实测值与预测对照。每项改动都在前序改动的基础上累积测量。本节最后会检验最快的单步是否仍能正常训练模型，并核算剩余时间都花在了哪里。

<!--en:b189bb62-->
## 实验设置

<!--en:e48e6dae-->
本节的每项改动都以同一套度量标准评判，因此模型、数据与吞吐量基准全程保持固定。

<!--en:7cd743b6-->
### 模型与数据

<!--en:22c84e42-->
我们训练 `d2l.GPT`（:numref:`sec_gpt`）：6 个前置规范化块，每块 8 个注意力头，采用旋转位置编码、RMSNorm、SwiGLU，以及与输出层共享权重的输入嵌入。数据是从 256 字节词表的 WikiText-103 中按随机偏移抽取的 128 字节窗口（`d2l.WikiText103`，见 :numref:`sec_test_models`）。

<!--en:b619a793-->
我们将宽度从 256 翻倍到 512，使矩阵乘法稳稳落在计算受限区间（:numref:`sec_perf_model`）。一个 $n \times d$ 激活矩阵乘以 $d \times d'$ 权重矩阵执行 $2ndd'$ 次 FLOP，移动 $b(nd + dd' + nd')$ 字节（每元素 $b$ 字节）。当词元数 $n = 8{,}192$、宽度 $d = 512$ 时，块内投影的算术强度在 tf32（$b = 4$）下达到 $125\text{--}185\text{ FLOP/byte}$，在 bf16（$b = 2$）下达到 $250\text{--}370\text{ FLOP/byte}$，均远高于 RTX 4090 的屋脊拐点（tf32 为 $82\text{ FLOP/byte}$，bf16 为 $164\text{ FLOP/byte}$）。因此，更快的数值格式能直接缩短这些乘法的耗时。而在宽度 256 时，它们恰好跨在屋脊拐点附近（练习 :exref:`ex_ft-width`）。

<!--en:88dd9141-->
270 MB 的训练语料可以作为平坦字节数组直接放进 GPU 显存。下一个代码块将其放入 GPU，定义 `windows` 直接在设备上采样小批量以避免主机传输，并构建模型。

<!--en:d3da2a04-->
按每参数 16 字节（权重、梯度与两个 Adam 矩估计）计算，1,900 万参数的训练状态仅占 $0.3\text{ GiB}$，既不需要梯度累积，也不需要分片（:numref:`sec_memory_precision`、:numref:`sec_sharding`）。将语料留在 GPU 上还能把训练步与输入流水线隔离开来（:numref:`sec_hardware`）。

<!--en:48bb432b-->
### 吞吐量测量

<!--en:f2f7d6b5-->
我们以每秒词元数衡量端到端训练吞吐量，涵盖小批量采样、前向与反向传播以及优化器更新：

<!--en:dc883e31-->
| 设置 | 取值 |

<!--en:8ce23b56-->
| 硬件 | 4 块 RTX 4090 中的 1 块（数据并行时用 2 块和 4 块） |

<!--en:23c950f8-->
| 模型 | `d2l.GPT`：6 块，宽度 512，8 头，字节词表，上下文长度 128 |

<!--en:286470b8-->
| 数据 | 每步在 GPU 上随机抽取的 WikiText-103 128 字节窗口 |

<!--en:cb5dd6bc-->
| 优化器 | AdamW（$\text{lr} = 10^{-3}$，权重衰减 $0.01$） |

<!--en:c1181ceb-->
| 精度 | 引入 bf16 前采用 fp32 配合 tf32 矩阵乘法 |

<!--en:db43d119-->
| 计时 | `d2l.Benchmark`：20 步预热，随后在设备同步间测量 3 个各 50 步的窗口 |

<!--en:563919d3-->
| 结果 | 3 个窗口的中位词元/秒、相对上一保留配置的加速比，以及相对窗口极差 |

<!--en:ba0fd0f2-->
`tokens_per_second` 通过 `d2l.Benchmark`（:numref:`sec_perf_model`）执行上述规则。`record` 记录每项结果，并打印其相对上一保留配置的加速比以及三个测量窗口间的相对波动（$\text{range} / \text{median}$）。传入 `kept=False` 的配置会作为分支保存，后续配置不会建立在其上。

<!--en:0edb1c45-->
包含大量主机工作的单步对后台主机活动很敏感，其窗口波动比编译后或图捕获后的单步更宽。由于不同日期的主机负载变化大于单次运行中相邻窗口的起伏，我们将加速比读至小数点后一位，且只有在剖析结果有明确预测时才采信几个百分点的小幅提升。

<!--en:64e136d2-->
## 单 GPU 优化

<!--en:ac4893f1-->
我们首先在单块 GPU 上从 :numref:`sec_gpt` 的基线实现出发，每次施加一项改动来优化训练步。

<!--en:004cc0c6-->
### 基线

<!--en:e2521df9-->
基线即 :numref:`sec_gpt` 中配合 AdamW 的标准训练步：前向传播、交叉熵损失、反向传播与参数更新。

<!--en:0cb5b086-->
该单步以即时模式运行：Python 与自动微分逐一派发每个前向和反向操作的内核启动，而 AdamW（`fused=True`）则用少数几个融合内核更新所有参数与矩估计。`make_step` 封装训练步，其 `forward` 与 `bf16` 参数用于支持后续小节的改动。

<!--en:ca239df1-->
`train_step` 与 `d2l.train_steps`（:numref:`sec_test_models`）一样用 `nnx.jit` 编译。它接收模型与优化器作为参数，并根据 fp32 logit 计算交叉熵损失。

<!--en:add6011f-->
不出所料，由于每步存在主机开销，基线的窗口波动大约是后续配置的十倍。为了看清单步时间花在哪里，`profile` 用 `d2l.kernel_times` 记录五步，借助 `d2l.show_profile`（:numref:`subsec_perf-profiler`）展示拆解结果（总设备内核时间对比挂钟单步时间、矩阵乘法含融合注意力内核的占比以及最耗时内核），并保存该剖析结果供最终核算。

<!--en:e7b580e3-->
设备几乎在整个单步期间都在运行内核，其中矩阵乘法占去大约三分之二的时间。由于主机基本跟得上节奏，单步的瓶颈在设备端工作。

<!--en:4ee7e692-->
矩阵乘法之外剩余的三分之一时间零散分布在众多短内核上（SwiGLU、旋转位置编码、残差相加与 RMSNorm），每个内核都要读写设备显存，因而受限于显存带宽（:numref:`subsec_comp-fusion`）。

<!--en:4ffed5a8-->
由于 `nnx.jit` 编译了整个单步，XLA 已经把按元素操作融合进了周围的内核中。矩阵乘法之外那三分之一的设备时间花在这些融合内核上，它们依然受限于所搬运的字节数。

<!--en:6e21ac95-->
### 主机开销与小内核

<!--en:64ec4c6f-->
有两种手段针对矩阵乘法之外的时间，而剖析结果界定了它们各自的收益上限。这个上界即*阿姆达尔定律* :cite:`Amdahl.1967`：如果某项改动将占单步比例 $f$ 的部分提速 $s$ 倍，整步加速比为 $1/(1 - f + f/s)$，无论 $s$ 多大都无法超过 $1/(1 - f)$。套用到这两种手段上：

<!--en:e9d55357-->
1. *降低主机开销*针对设备等待主机的空闲缝隙（:numref:`sec_perf_model`）；其加速比受限于单步中的空闲比例。

<!--en:b48edb4d-->
2. *内核融合*将一连串访存带宽受限的按元素内核合并，使中间数组留在片上；其加速比受限于非矩阵乘法的设备时间。

<!--en:50679eec-->
当前基线处于第二种情形：GPU 仅在单步的几个百分点里空闲，而非矩阵乘法内核在 $24.5\text{ ms}$ 的设备时间中占去 $8.8\text{ ms}$。即便编译能彻底消除所有非矩阵乘法内核与空闲缝隙，单步也顶多缩减到矩阵乘法的 $15.6\text{ ms}$——至多 $1.6\times$ 加速。`torch.compile`（:numref:`sec_compilation`）在前向与反向传播中融合按元素操作，同时保留矩阵乘法和融合优化器更新不变。传入 `mode='reduce-overhead'` 与 `dynamic=False` 还会捕获静态形状的 CUDA 图（:numref:`subsec_comp-overhead`），既消除了眼前这几个百分点由主机引起的空闲时间，也防止后续设备执行缩短后主机派发反客为主成为瓶颈。我们先验证编译后的模型与即时模式的 logit 一致。

<!--en:95653a90-->
该训练步已被 XLA 融合，且 GPU 等待主机的时间仅占单步的 2%，因此眼下减少主机工作最多只能带来 2% 的收益。我们依然要去掉它，因为这是一笔固定的每步开销，等后续优化缩短设备执行后就会浮出水面。每次调用时，`nnx.jit` 都要遍历 Python 模型与优化器对象以提取并更新其中的数组。下面我们在空操作函数上基准测试这种遍历开销，对比普通 `nnx.jit`、`nnx.jit(..., graph=False)`（树模式）和 `nnx.jit_partial(..., graph=False)`（一次性绑定模型与优化器状态，使每步只传入小批量）。

<!--en:efbe0e70-->
编译后的 logit 在四位有效数字内吻合（细微差异源于融合内核中重排后的 fp32 舍入被 tf32 矩阵乘法放大）。吞吐量提升超过 10%，稳稳落在 $1.6\times$ 上界之内。

<!--en:ef5be11b-->
经由 `nnx.jit` 的空操作调用竟耗费近 $9\text{ ms}$ 的主机时间，超过单步设备时间的三分之一。这笔开销只有在主机跑在设备前面时才会被隐藏；切到树遍历就能去掉其中大部分，而用 `nnx.jit_partial` 绑定后几乎能消除剩余的全部开销。接下来我们验证 `nnx.jit_partial` 与 `nnx.jit` 产生完全相同的损失和权重更新。

<!--en:806378e2-->
更新后的权重完全吻合，吞吐量提升约 1%，符合 2% 上界和基线噪声波动范围。

<!--en:31c0eecb-->
第二次剖析展示了单步的变化：

<!--en:a3c71f7b-->
设备几乎在整个单步期间保持忙碌，矩阵乘法如今占到设备时间的三分之二乃至更高。

<!--en:9b24db13-->
每步设备时间从 $24.5\text{ ms}$ 降至 $22.3\text{ ms}$，内核间缝隙消失：Inductor 融合从非矩阵乘法时间中削去 $2.2\text{ ms}$（四分之一），而 CUDA 图重放填平了约 $1\text{ ms}$ 的主机启动缝隙。

<!--en:87e85438-->
设备内核时间未变，因为 `nnx.jit_partial` 只降低了主机侧的派发开销。

<!--en:71b3041c-->
### 降低精度

<!--en:7b0effe6-->
如今 GPU 全程忙碌且矩阵乘法主导设备时间，下一步自然是加速矩阵乘法。从 tf32 切换到 bf16 会将 RTX 4090 Tensor Core 峰值吞吐量翻倍至 $165\text{ TFLOP/s}$，并把 bf16 激活值的显存占用减半（:numref:`sec_memory_precision`）。若矩阵乘法占单步比例 $f \in [2/3, 0.7]$ 且只有它速度翻倍，单步耗时将缩至原来的 $1 - f/2$——大约 $1.5\times$ 加速（若非矩阵乘法内核搬运的字节数也减半，则加速比会向 $2\times$ 靠近）。

<!--en:42c8a73f-->
我们沿用 :numref:`subsec_mp-mixed` 的混合精度方案：矩阵乘法（含注意力）与中间按元素操作以 bf16 运行，而主权重、梯度、Adam 矩估计、规范化、损失与残差流保留在 fp32（让残差流留在 fp32 可防止小幅块更新在 bf16 的 8 位有效数字中被舍入抹掉）。由于 bf16 的指数范围与 fp32 一致，无需损失缩放。计时前，我们先验证 bf16 前向传播的 logit 与 fp32 在 bf16 精度（~1%）内一致。

<!--en:257a48f7-->
`torch.autocast` 按算子施加混合精度（:numref:`sec_numerics`），将矩阵乘法与注意力输入转为 bf16，同时让嵌入、规范化、残差流和损失 softmax 留在 fp32。

<!--en:15fe7903-->
`d2l.to_bf16`（:numref:`subsec_mp-mixed`）在线性层上设置 `dtype=jnp.bfloat16`，而让 `param_dtype` 与其余各层（嵌入、规范化以及共享权重的输出投影）保留在 fp32。

<!--en:b3a4b55f-->
bf16 logit 与 fp32 在 1% 以内吻合。

<!--en:30c686b4-->
吞吐量提升约 $1.75\times$——超过了仅把 71% 矩阵乘法占比减半所预测的 $1.55\times$，因为 bf16 GEMM 的利用率高于 tf32，且中间融合内核搬运的是 2 字节 bf16 激活值而非 4 字节浮点数。注意 `F.scaled_dot_product_attention` 从基线起就已经在使用融合的 FlashAttention 内核。

<!--en:1e5b2b97-->
吞吐量提升 $1.45\times$，略低于仅把 65% 矩阵乘法占比减半所预测的 $1.48\times$，说明非矩阵乘法内核并未提速。罪魁祸首之一是注意力：默认情况下 `jax.nn.dot_product_attention` 使用 XLA 的实现，会在设备显存中物化完整的注意力矩阵（:numref:`sec_attention-at-scale`）。现在激活值已是 16 位精度，我们可以切换到 cuDNN 的融合 FlashAttention 内核（`implementation='cudnn'`），把注意力分数留在片上。

<!--en:999eb9ad-->
我们用相同参数转为 bf16 后从 `FusedGPT` 实例化 `model16`，验证其 logit 仍与 fp32 参考 `high` 在 1% 内一致，并对训练步做基准测试：

<!--en:a19098d0-->
切换到 cuDNN 融合注意力在保持 1% logit 吻合的前提下，又将吞吐量提高了三分之一，使 bf16 加融合注意力的综合加速比接近 $2\times$。

<!--en:6b78e7c5-->
### 增大小批量

<!--en:ec0b5f63-->
增大小批量可将每步固定开销摊薄到更多词元上。由于设备已经在整个单步中满载，只有随参数量而非词元数缩放的设备工作才能摊薄：

<!--en:a2b4f68a-->
- AdamW 读取权重、梯度与两个矩估计，并写回权重与两个矩估计（fp32 下 $28\text{ bytes/param}$）。

<!--en:811c3291-->
- 混合精度在前向传播中将 fp32 主权重转为 bf16，在反向传播中将 bf16 权重梯度转回 fp32（$12\text{ bytes/param}$）。

<!--en:0daa2ff8-->
两者合计搬运 $40\text{ bytes/param}$，即 $0.76\text{ GB/step}$。按 $1.0\text{ TB/s}$ 显存带宽计，这项固定工作耗时约 $0.75\text{ ms}$——大约是批量大小 64 时 $12\text{--}13\text{ ms}$ bf16 单步的 $1/16$。将小批量放大 $8\times$，从 64 增至 512 个窗口（$65{,}536$ 个词元），可摊薄这项固定开销的 $7/8$，预测吞吐量提升约 5%。

<!--en:e03485ba-->
即便单 GPU 收益不大，这一步也值得做，因为只有当单卡步时远长于梯度全归约时，数据并行才能良好扩展（:numref:`subsec_ft-dp`）。但需注意，一旦批量超过临界批量大小，更大批量会降低样本效率（:numref:`sec_batch_size`、练习 :exref:`ex_ft-target`）。由于激活显存随批量大小线性增长，我们还记录了权重与优化器状态之外的峰值显存（:numref:`subsec_mp-measuring`）。

<!--en:a236c7f5-->
在批量大小 512 下，激活显存约占 GPU $24\text{ GiB}$ 的三分之一，吞吐量提高数个百分点（练习 :exref:`ex_ft-fixed` 跨不同批量大小分离了每步固定开销与每词元开销）。第三次剖析给出了批量大小 512 下的耗时拆解：

<!--en:08549914-->
设备在整个单步中始终满载：矩阵乘法（含融合注意力）占不到 60% 的时间，其余时间花在 RMSNorm、SwiGLU、旋转位置编码以及 fp32/bf16 类型转换等融合的访存带宽受限内核上。

<!--en:d3e5e3e9-->
### 激活检查点

<!--en:388405c0-->
激活检查点（:numref:`subsec_mp-checkpointing`）在前向传播时只保留每个块的输入，并在反向传播时重算其内部激活值，以此节省显存。由于批量大小 512 仅用掉三分之一 GPU 显存，此处并不需要检查点，开启它只会拖慢单步。我们可以用两种方式预测减速幅度：

<!--en:3a5cc03e-->
1. *按 FLOP 计数*：重算前向传播将每词元的块算术量从 $6$ 提高到 $8\text{ FLOPs/param}$，预测保留无检查点吞吐量的 $6/8 = 0.75$。

<!--en:aafccd39-->
2. *按前向传播计时*：下面我们在批量大小 512 下测量独立前向传播时间 $t_{\text{fwd}}$，并计算 $1 / (1 + t_{\text{fwd}} / t_{\text{step}})$。

<!--en:37418439-->
在批量大小 512 下比较 `t_forward` 与完整单步耗时 `t_step`，即可预测每个块的前向传播都重算一次后保留的吞吐量比例 `1 / (1 + t_forward / t_step)`：

<!--en:280ca79a-->
两种估计彼此一致：前向传播约占单步的三分之一，因此重算一次应能保留至少四分之三的吞吐量（实际略高，因为嵌入与输出投影不做检查点）。下面我们用 `Checkpointed` 包装每个块，验证 logit 一致，并同时测量吞吐量（`kept=False`）与激活显存。

<!--en:218b5197-->
`Checkpointed` 调用 `torch.utils.checkpoint.checkpoint`。

<!--en:62cdf357-->
`Checkpointed` 调用 `nnx.remat`。

<!--en:de8f8c35-->
激活检查点将激活显存削减约三分之二，同时保留的吞吐量高于独立前向传播计时所做的预测。

<!--en:e5cedc44-->
吞吐量降至 $0.85\times$（高于 $0.77\times$ 下界）。正如内核拆分所示，重算块矩阵乘法增加了 $14\text{ ms}$（接近包含输出投影在内的全部前向乘法耗时 $17\text{ ms}$），而重算非矩阵乘法内核却只增加了 $3\text{ ms}$ 而非 $13\text{ ms}$：Inductor 将重算的按元素操作直接融合进了消费它们的反向内核中，使它们的重算几乎不产生额外访存流量。

<!--en:89a12121-->
吞吐量降至 $0.79\times$（高于 $0.76\times$ 下界），因为 XLA 同样将重算的按元素工作融合进了反向传播（练习 :exref:`ex_ft-remat`）。

<!--en:42d40006-->
当模型或批量大小否则会超出设备显存时，激活检查点不可或缺；但这里显存充裕，因此在后续配置中我们不启用它。

<!--en:51b150e0-->
## 数据并行

<!--en:2a9c3ff4-->
我们最快的单 GPU 单步仍让机器里其余三块 RTX 4090 闲置。在多块 GPU 上运行之前，我们先用 :numref:`subsec_mg-accounting` 的代价模型预测数据并行的加速比。

<!--en:88d16aaa-->
### 预测加速比

<!--en:bde51d0f-->
在数据并行（:numref:`sec_multi_gpu`）中，$k$ 块 GPU 各自持有一份模型副本，在自己的小批量上计算梯度，并通过分成 $c$ 个桶、总大小为 $S$ 字节的全归约对梯度求和：

<!--en:aed69938-->
在我们这台不支持点对点访问的 PCIe 机器上，GPU 传输经由主机内存中转，总线带宽大约为 $2.4\text{ GB/s}$（:numref:`sec_multi_gpu_concise`），即 $\beta_{\textrm{link}} \approx 0.42\text{ ns/byte}$。在弱扩展下（固定每 GPU 批量大小），每桶延迟 $c\,\alpha$ 不到一毫秒，相对数十毫秒的单步时间可以忽略，于是无重叠时的单步时间简化为：

<!--en:55ffa62c-->
对应吞吐量倍数为 $k\, t_{\textrm{step}}(1) / (t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k))$。仅当 $t_{\textrm{allreduce}}(2) < t_{\textrm{step}}(1)$ 时，增加第二块 GPU 才能提升吞吐量。

<!--en:1ec601a0-->
对于 1,900 万参数的 GPT，fp32 梯度占 $S = 76\text{ MB}$，由此得到两块 GPU 上 $t_{\textrm{allreduce}}(2) \approx S\beta_{\textrm{link}} \approx 31\text{ ms}$，四块 GPU 上 $t_{\textrm{allreduce}}(4) \approx 1.5\,S\beta_{\textrm{link}} \approx 47\text{ ms}$：

<!--en:213a189d-->
- *每 GPU 批量 64 的编译版 fp32*（$t_{\textrm{step}}(1) \approx 22\text{ ms}$）：全归约比单步本身还长。:eqref:`eq_ft-dp` 预测 2 块 GPU 上反而*变慢*（$\sim 0.85\times$），4 块 GPU 也只有 $\sim 1.3\times$。

<!--en:6a721c0d-->
- *每 GPU 批量 512 的编译版 bf16*（$t_{\textrm{step}}(1) \approx 90\text{--}100\text{ ms}$）：单步远长于全归约，预测 2 块 GPU 达 $\sim 1.5\times$，4 块 GPU 达 $2.6\text{--}2.7\times$。

<!--en:fce541e2-->
因为框架会将梯度全归约桶与反向传播重叠（:numref:`fig_ddp_overlap`），:eqref:`eq_ft-dp` 通常是加速比的下界，高出该下界的余量衡量了有多少通信隐藏在反向计算背后。不过这并非绝对保证：NCCL 的复制内核会与反向传播争用同一块 GPU（:numref:`subsec_mgp-scaling`），而这种争用可能吃掉这部分余量。

<!--en:6d8d56d0-->
### 实测加速比

<!--en:c0f81e82-->
`data_parallel(k, bf16, batch_size)` 在 $k$ 块 GPU 上测量训练吞吐量，同时在同一组 GPU 上测量 $76\text{ MB}$ 梯度缓冲区的独立全归约时间。

<!--en:602ec740-->
`DistributedDataParallel` 通过 `d2l.torchrun` 为每块 GPU 运行一个进程（:numref:`sec_multi_gpu_concise`），将分桶全归约与反向传播重叠。它在编译时不启用 CUDA 图（设备执行足够长，足以掩盖主机派发），并在相同条件下基准测试 $k = 1$。

<!--en:e596b4bf-->
JAX 从单个进程驱动全部 $k$ 块 GPU（:numref:`sec_multi_gpu_concise`），在 `Auto` 网格上复制模型、优化器与语料，同时将每个 $k \times \text{batch\_size}$ 小批量沿 `'data'` 分片。XLA 自动插入梯度全归约，并通过首单元格启用的延迟隐藏调度器将其与反向传播重叠。

<!--en:be9d7406-->
现在我们对短的 fp32 单步（`batch_size=64`）和长的 bf16 单步（`batch_size=512`）在 $k \in \{1, 2, 4\}$ 块 GPU 上运行 `data_parallel`，将无重叠预测 :eqref:`eq_ft-dp` 与实测加速比作对照：

<!--en:63110679-->
独立全归约在 2 块 GPU 上耗时 $31\text{ ms}$，在 4 块 GPU 上耗时 $48\text{ ms}$，与链路速率估计的误差在一毫秒以内。两条方向相反的预测双双应验：在批量 64 下，2 块 GPU 慢于 1 块 GPU，4 块 GPU 增益不足 $1.5\times$；而在 bf16 批量 512 下，4 块 GPU 达到单 GPU 吞吐量的大约 $3\times$（本节所有单项改动中最大的加速），且通信重叠将实测加速比推高到了无重叠下界 :eqref:`eq_ft-dp` 之上。（在单向 $900\text{ GB/s}$ 的 NVLink 机器上，$76\text{ MB}$ 全归约耗时不到一毫秒，即便批量 64 也能近乎线性扩展。）

<!--en:003645d0-->
## 结果

<!--en:252c39a3-->
下面我们并排汇总全部单 GPU 优化，验证最终单步仍能正常训练模型，并核算剩余时间的去向。

<!--en:2027c912-->
### 累积对比

<!--en:3e1a2793-->
下表按顺序汇总了各单 GPU 配置。每行的 `step` 比值相对上一行测得，`total` 为相对基线的累积加速比，而激活检查点作为未保留分支列在分隔线下方。`TFLOP/s` 按每参数每词元 $6\text{ FLOPs}$ 将吞吐量换算为算术速率，`MFU` 则除以 RTX 4090 的 $165.2\text{ TFLOP/s}$ bf16 峰值（*模型浮点运算利用率*，model FLOPs utilization，:citet:`chowdhery2022palm`；练习 :exref:`ex_ft-mfu` 补充了注意力分数的 FLOPs）。

<!--en:45c016b6-->
累积来看，单 GPU 优化将训练吞吐量翻了一番，达到 RTX 4090 bf16 峰值的约 50%。几乎全部收益都来自加速矩阵乘法（bf16）与减少其周围的访存流量（内核融合），而消除主机开销与增大小批量各自贡献了几个百分点，与剖析预测完全吻合。

<!--en:2913e8a1-->
注意，每项加速比既取决于它在优化序列中的位置（练习 :exref:`ex_ft-order`），也取决于硬件配比：在更快的 GPU 上（或更小的模型上），设备执行更短，消除主机派发的影响会大得多。

<!--en:e4b7c04f-->
### 训练校验

<!--en:9b5dbffe-->
如果某项优化悄悄破坏了训练，再高的吞吐量也毫无意义。我们用两个初始化完全相同的模型（一个使用基线单步，另一个使用最终编译版 bf16 单步）在完全相同的 200 个 512 窗口小批量（$\sim 13\text{M}$ 词元）上训练以验证正确性，并采用 50 步线性学习率预热以防止 AdamW 后期损失尖峰（:numref:`sec_gpt`）。我们检查两个模型在最后 20 步平均损失以及验证损失（`d2l.lm_perplexity`，见 :numref:`sec_test_models`）上的差异均不超过 $0.15\text{ nats/byte}$，且两者均优于 :numref:`sec_gpt` 中 $2.45\text{ nats/byte}$ 的二元语法基线。

<!--en:f5256a3c-->
下面我们对比第 1、50、100 和 200 步的训练损失轨迹，以及最后 20 步均值（`late`）与验证对数困惑度（`validation`），断言两次运行均优于 $2.45\text{ nats/byte}$ 的二元语法阈值且彼此相差不超过 $0.15\text{ nats/byte}$：

<!--en:93c33b05-->
两条曲线都从 $\log 256 \approx 5.55$ 起步，在全部 200 步中紧密贴合，最终达到几乎相同的验证损失且远低于二元语法阈值。但注意，批量大小 512 下的 200 步（$13\text{M}$ 词元）结束时的损失高于 :numref:`sec_gpt` 中批量大小 64 下 1,000 步余弦衰减（$8\text{M}$ 词元）的损失：原始词元吞吐量并不等同于达到目标损失所需的时间（练习 :exref:`ex_ft-target`）。

<!--en:cc8329d4-->
### 最终单步的时间核算

<!--en:0ea6bf23-->
最后，`account` 将基线与最终剖析结果归一化为每 $8{,}192$ 个词元的毫秒数，将总挂钟时间与理想峰值算术时间、实际矩阵乘法内核时间以及非矩阵乘法内核时间逐项对照。

<!--en:4eba1428-->
每 $8{,}192$ 个词元，最终单步约有 $7\text{ ms}$ 花在矩阵乘法上（达到 $5.7\text{ ms}$ bf16 理想峰值的 80% 以上），另有 $5\text{ ms}$ 花在其间的访存带宽受限内核上——这是一个典型的 Roofline 分裂格局，其中张量缩并完成了超过 99% 的 FLOP，却只占约 60% 的时间 :cite:`Ivanov.Dryden.Ben-Nun.ea.2021`。由于单靠更快的算术（如 fp8）或单靠消除非矩阵乘法访存流量都无法把按 $7\text{ ms}$ 与 $5\text{ ms}$ 切分的单步再减半，想要再获 $2\times$ 加速，两者缺一不可。

<!--en:30ac03ff-->
## 小结

<!--en:95040ba4-->
内核剖析能够在施加优化前定位训练步的瓶颈并界定每项候选优化的收益上界：减少主机派发最多省去设备空闲时间，内核融合最多省去非矩阵乘法设备时间，而当矩阵乘法占单步比例 $f$ 时，将 Tensor Core 精度吞吐量翻倍带来的加速比介于 $1/(1 - f/2)$ 与 $2$ 之间。由于消除一个瓶颈会改变单步其余部分的占比，各项优化都必须验证数值等价性并累积测量。在单块 RTX 4090 上，1,900 万参数的 GPT 单步速度翻倍，达到 45–50% MFU，几乎全部归功于 bf16 矩阵乘法与内核融合，使最终单步在接近峰值的矩阵缩并与访存带宽受限内核之间大致呈 60/40 分裂。最后，数据并行代价模型 $t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k)$ 同时准确预测了短 fp32 单步在两块 GPU 上的变慢（$22\text{ ms}$ 单步对比 $31\text{ ms}$ PCIe 全归约），以及批量 512 bf16 单步在四块 GPU 上大约 $3\times$ 的加速（$90\text{--}100\text{ ms}$ 单步对比 $48\text{ ms}$ 全归约）。

<!--en:2294243a-->
## 练习

<!--en:94c0ab12-->
1. [code] **模型浮点运算利用率**。:numref:`subsec_ft-subject` 中的 GPT 共有 $L = 6$ 个宽度 $d = 512$ 的块，上下文长度为 $T = 128$。忽略 SwiGLU 取整差异，每个块在矩阵乘法中持有 $12d^2$ 个权重，训练大约每权重每词元消耗 $6\text{ FLOPs}$。
    1. 注意力分数乘积 $\mathbf{Q}\mathbf{K}^\top$ 与值聚合是无权重的矩阵乘法。计算它们每词元每块的训练 FLOP（将反向传播取为前向传播的两倍，并计入被掩码的条目）。证明它们与权重 FLOP 之比为 $T/(6d)$，并计算 $T = 128$ 与 $T = 1{,}024$ 时的比值。
    1. 在计入注意力 FLOP 的情况下，重新计算累积表中的 `TFLOP/s` 与 `MFU` 列，同时计算各配置占其自身数值格式峰值（bf16 为 $165\text{ TFLOP/s}$，tf32 为 $83\text{ TFLOP/s}$）的比例。
    1. 举出 :numref:`subsec_ft-rungs` 中理论模型 FLOP 与硬件实际执行 FLOP 不一致的两个配置或内核，并说明各自偏差的方向。
   :exlabel:`ex_ft-mfu`

<!--en:060568ca-->
1. [code] **单步的固定开销**。将批量大小为 $B$ 个窗口时的 bf16 单步时间建模为 $t(B) = a + bB$，其中 $a$ 为每步固定开销，$b$ 为每窗口开销。
    1. 测量 $B = 32, 64, 128, 256, 512$ 时的单步时间，用最小二乘法拟合 $a$ 与 $b$，并报告 $a$ 在 $B = 64$ 单步中的占比。
    1. 正文估计 AdamW 更新与 fp32/bf16 权重转换耗时 $\sim 0.75\text{ ms/step}$。这能解释 $a$ 的多大比例？找出其他与 $B$ 无关的工作，并与 $B = 32$ 时的剖析结果核对。
    1. 用你的线性拟合预测 $B = 1{,}024$ 与 $B = 2{,}048$ 时的吞吐量，检查它们是否放得进 $24\text{ GiB}$ GPU 显存，并实测能放得下的配置。
   :exlabel:`ex_ft-fixed`

<!--en:04793dfa-->
1. [code] **重算的代价**。:numref:`subsec_ft-rungs` 中的激活检查点同时跑赢了 FLOP 计数估计与独立前向传播计时估计。
    1. 用 `d2l.kernel_times` 分别剖析独立前向传播与带检查点的单步。将检查点新增的内核与独立前向内核逐一对照：哪些原样重现，哪些融合进了反向内核？
    1. 单独计时六个块的前向传播（不含嵌入层与输出层），并重新计算吞吐量下界。
    1. 仅每隔一个块启用检查点：运行前先根据测量结果预测吞吐量与显存，再实测并比较。
   :exlabel:`ex_ft-remat`

<!--en:83fc8f10-->
1. [code] **因果性闸门**。假设一个有缺陷的注意力内核悄悄忽略了因果掩码。
    1. 解释为何如果基线和待测学习器都使用了这一有缺陷的内核，:numref:`subsec_ft-waterfall` 中的训练损失、验证窗口损失以及 $2.45\text{ nats/byte}$ 二元语法阈值全都无法揪出这一缺陷。
    1. 编写一项测试：扰动小批量中每条序列的最后一个输入词元，并验证所有更早位置的 logit 在数值容差内保持不变。在 `learner` 以及一个去掉因果掩码的副本上运行该测试。

<!--en:e4357aea-->
1. **吞吐量与达到目标的时间**。:numref:`sec_batch_size` 的模型估计，以批量大小 $b$ 训练达到目标损失需要 $E(b) = E_{\min}(1 + b / b_{\textrm{noise}})$ 个训练样本，其中 $b_{\textrm{noise}}$ 为梯度噪声尺度。
    1. 设 $\rho > 1$ 为批量 512 相对批量 64 的吞吐量比值。证明批量 512 用更少挂钟时间达到目标损失，当且仅当
       $$b_{\textrm{noise}} > \frac{512 - 64\rho}{\rho - 1},$$
       并对 $\rho = 1.2$、$\rho = 1.7$ 以及 :numref:`subsec_ft-waterfall` 中实测的 $\rho$ 求出该阈值。
    1. 按是否改变 $E(b)$、词元吞吐量或同时改变两者，对 :numref:`subsec_ft-rungs` 中的每项改动、弱扩展数据并行以及改用 Muon（:numref:`sec_muon`）逐一归类。
   :exlabel:`ex_ft-target`

<!--en:e2ef6486-->
1. [code] **宽度 256**。当 `num_hiddens=256` 时，`d2l.GPT` 与 :numref:`sec_gpt` 中训练的架构完全一致。
    1. 对于 $8{,}192 \times 256$ 乘以 $256 \times 256$ 的输出投影 $\mathbf{W}_o$，分别计算 4 字节 tf32 与 2 字节 bf16 下的算术强度，将两者标在 RTX 4090 Roofline 图（:numref:`fig_roofline`）上，并预测该乘法的 bf16 加速比。
    1. 在 `num_hiddens=256` 下运行基线及 :numref:`subsec_ft-rungs` 的前两项优化，用 `profile` 与 `account` 剖析，并将实测矩阵乘法加速比与你的 Roofline 预测作对比。
   :exlabel:`ex_ft-width`

<!--en:dcf15536-->
1. [code] **改动的顺序**。累积表中的每项加速比都取决于其之前已施加的优化。
    1. 利用基线剖析和 :numref:`subsec_ft-precision` 中的上界，预测将 bf16 直接施加在未编译基线上的加速比。
    1. 实测该加速比，并与你的预测及累积表中的 `+ bf16` 行作对比。接着在 bf16 之上施加编译（表中的第二行），并借助内核剖析解释两个比值为何发生变化。
   :exlabel:`ex_ft-order`

<!--en:3fecd44e-->
[讨论](https://d2l.discourse.group/t/36793)

<!--en:6367036c-->
案例研究：一步步加速 Transformer<br>**剖析驱动的阿姆达尔上界 · 融合与 CUDA 图 · bf16 与 FlashAttention · 批量大小 · 多 GPU 扩展 · MFU**

<!--en:4942df79-->
::: {.slide title="一个 GPT 单步只需 6 ms 算术却耗时 25 ms"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:d8e61ac9-->
- **硬件速度上限（$5.7\text{ ms}$）**：6 块、宽度 512 的 GPT（$N = 19\text{M}$，$n = 8{,}192$ 词元）每步执行 $6Nn \approx 0.93\text{ TFLOP}$，在 $165.2\text{ TFLOP/s}$（`bf16`）下仅需 $5.7\text{ ms}$。

<!--en:5f6a1f28-->
- **实测 `fp32` 基线（$\sim 25\text{ ms}$）**：比 `bf16` 计算下限慢 $> 4\times$（MFU 仅 $\sim 23\%$）。

<!--en:f5812e3c-->
- **拆解这 $19\text{ ms}$ 差距**：约 $6\text{ ms}$ 来自 `tf32` 与 `bf16` Tensor Core 速率之差；其余 $\sim 13\text{ ms}$ 来自未融合的带宽受限内核与派发缝隙。

<!--en:83e754d7-->
::: {.slide title="选择模型宽度 512：把矩阵乘法推过 I*"}

<!--en:b5d4a230-->
[Roofline 定位]{.kicker}

<!--en:dc7dce8d-->
- **跨过屋脊拐点**：在 $d = 512$、$n = 8{,}192$ 词元下，块内投影的算术强度在 `tf32` 达 $I = 125\text{--}185\text{ FLOP/B}$（$> I^* = 82$），在 `bf16` 达 $250\text{--}370\text{ FLOP/B}$（$> I^* = 164$）。

<!--en:9f2dd1c3-->
- **为何宽度 512 很关键**：正因每个 GEMM 都稳坐计算屋顶之上，将 Tensor Core 峰值 $P$ 从 `tf32` 翻倍至 `bf16` 才能把 GEMM 耗时直接减半。

<!--en:7326e33b-->
::: {.slide title="端到端实验设置与计时协议"}

<!--en:8bf89114-->
[基准规范]{.kicker}

<!--en:f8177a47-->
为了在同一标尺下评判每项优化，本基准测试在所有阶梯间保持模型、数据流水线和计时协议完全不变：

<!--en:9e4b131a-->
- **零主机传输噪声**：全部 $270\text{ MB}$ WikiText-103 字节语料常驻 GPU 显存；每步直接在设备上随机抽取 $128$ 字节窗口。

<!--en:8680a8c1-->
- **紧凑的参数状态**：按 $16\text{ B/param}$ 计，$19\text{M}$ 参数的 AdamW 状态仅占 $0.3\text{ GiB}$，无需梯度累积或 FSDP 分片。

<!--en:d5793cd5-->
- **同步多窗口测量（`tokens_per_second`）**：先预热 $20$ 步，再在设备同步屏障间计时 $3$ 个各 $50$ 步的窗口，报告中位 $\text{tokens/s}$、增量加速比与窗口极差（$\textrm{range}/\textrm{median}$）。

<!--en:685a067c-->
- **计时前的正确性闸门**：每一阶梯在进入基准前都断言数值一致（logit 或权重更新满足 `allclose`）。

<!--en:146c8788-->
::: {.slide title="用上一步剖析界定下一步加速比"}

<!--en:82dd7802-->
[预测方法]{.kicker}

<!--en:bbba3651-->
- **主机派发与融合上界**：消除空闲启动缝隙的加速比上限为 $t_{\textrm{step}}/t_{\textrm{busy}}$，融合非矩阵乘法内核（$t_{\textrm{other}}$）的加速比上限为 $t_{\textrm{step}}/t_{\textrm{products}}$。

<!--en:81b2f320-->
- **精度（`tf32` $\to$ `bf16`）**：当 GEMM 占单步比例 $f$ 时，将 GEMM 速率翻倍带来 $\ge \frac{1}{1 - f/2}$ 加速（若激活流量同步减半则趋近 $2.0\times$）。

<!--en:28ab3e72-->
- **批量大小与重算**：将 $B \to 8B$ 仅摊薄固定的 $40\text{ B/param}$ 工作（$\le 1.05\times$），而重算增加 $+2N\text{ FLOPs/tok}$（$\ge 0.75\times$）。

<!--en:fc6fa6e9-->
::: {.slide title="第 0 阶（基线）：剖析即时模式 fp32 单步" only="pytorch"}

<!--en:0605a104-->
[基线剖析]{.kicker}

<!--en:dda1a5a5-->
在批量大小 $64$（每步 $8{,}192$ 词元）下剖析即时模式 `float32` 基线（`tf32` 矩阵乘、融合 AdamW），定位这 $\sim 25\text{ ms}$ 的去向：

<!--en:7fb32258-->
- **诊断**：GPU 在这 $25\text{ ms}$ 单步中几乎 $100\%$ 忙碌（并非开销受限），其中矩阵乘法占 $\sim 64\%$（$15.6\text{ ms}$），带宽受限的短按元素/规范化内核占其余 $\sim 36\%$（$8.8\text{ ms}$）。

<!--en:a4a97a53-->
- **编译的阿姆达尔上界**：即便融合与 CUDA 图彻底消除了*所有*非矩阵乘法内核和启动缝隙，单步也至多从 $25\text{ ms} \to 15.6\text{ ms}$（**$\le 1.6\times$ 加速**）。

<!--en:a3489b5a-->
::: {.slide title="第 0 阶（基线）：剖析 JIT 编译 fp32 单步" only="jax"}

<!--en:0605a104-2-->
[基线剖析]{.kicker}

<!--en:91fc2468-->
在 JAX 中，基线 `train_step` 已由 `nnx.jit` 编译，因此 XLA 已经融合了按元素操作链：

<!--en:7e984dcb-->
- **诊断**：GPU 在这 $\sim 24\text{ ms}$ 单步中忙碌 $98\%$，其中矩阵乘法占 $\sim 65\%$，XLA 融合内核（及未融合的 XLA 注意力）占 $\sim 35\%$。

<!--en:53786ec2-->
- **消除主机开销的阿姆达尔上界**：由于设备眼下等待主机的时间仅占 $2\%$，减少 Python 派发工作在这一阶**最多带来 $2\%$ 收益**，但先去掉它能避免后续设备时间缩短后主机派发成为瓶颈。

<!--en:bab59cb4-->
::: {.slide title="第 1 阶：Inductor 融合与 CUDA 图重放" only="pytorch"}

<!--en:30e3014a-->
[编译与重放]{.kicker}

<!--en:c5f8198c-->
用 `torch.compile(model, dynamic=False, mode='reduce-overhead')` 编译模型，将 Inductor 算子融合与静态形状 CUDA 图重放结合起来：

<!--en:b54fa128-->
- **结果（$1.16\times$ 加速）**：logit 吻合至 $1.5 \times 10^{-5}$；融合从非矩阵乘法内核中削去 $2.2\text{ ms}$（$24.5 \to 22.3\text{ ms}$），CUDA 图填平 $\sim 1\text{ ms}$ 的内核间启动缝隙。

<!--en:10160fb3-->
::: {.slide title="第 1 阶：用 jit_partial 消除 PyTree 遍历" only="jax"}

<!--en:3110f490-->
[消除主机派发]{.kicker}

<!--en:6cffac25-->
对通过 `nnx.jit` 的空操作计时发现，遍历 Python `nnx.Module` 与 `nnx.Optimizer` 引用图每步要花掉近 **$9\text{ ms}$ CPU 时间**——只是因为 GPU 单步长达 $24\text{ ms}$ 才得以掩盖：

<!--en:768fbf32-->
- **`nnx.jit_partial(..., graph=False)`**：以树模式一次性绑定模型与优化器状态，使每步仅传入小批量 `(X, Y)`，将主机派发从 $\sim 9\text{ ms}$ 降至 $0.23\text{ ms}$（眼下提升 $\sim 1\%$ 吞吐量，并为后续各阶扫清 $9\text{ ms}$ 主机下限）。

<!--en:356278b0-->
::: {.slide title="第 1 阶后的剖析：矩阵乘法占三分之二"}

<!--en:9dbfbf5d-->
[第二次剖析]{.kicker}

<!--en:9360717d-->
第 1 阶后的剖析显示 GPU 在 $99\text{--}100\%$ 的时间内忙碌，矩阵乘法占去设备时间的 $f \approx 65\text{--}71\%$：

<!--en:cc2e20e9-->
- **预测第 2 阶（`bfloat16` 混合精度）**：将 Tensor Core GEMM 从 `tf32`（$82.6\text{ TFLOP/s}$）切换到 `bfloat16`（$165.2\text{ TFLOP/s}$）可使矩阵乘法时间减半。

<!--en:6ef42472-->
- **理论上下界**：如果*只有*矩阵乘法（$f \approx 0.68$）提速一倍，加速比为 $\frac{1}{1 - f/2} \approx \mathbf{1.52\times}$；如果非矩阵乘法内核也因搬运 2 字节激活值而使访存量减半，加速比将逼近 **$2.0\times$**。

<!--en:150996e3-->
::: {.slide title="第 2 阶：混合精度 bf16 使单步提速 1.75×" only="pytorch"}

<!--en:cdef7d8b-->
[降低精度]{.kicker}

<!--en:33aebc4e-->
启用 `torch.autocast('cuda', torch.bfloat16)`，让线性层与融合 FlashAttention（`F.scaled_dot_product_attention`）以 `bfloat16` 运行，同时将主权重、规范化、残差流与损失留在 `float32`：

<!--en:191eb09d-->
- **为何 $1.74\times$ 稳落 $[1.55\times, 2.0\times]$ 区间**：logit 误差在 $0.2\%$ 内（$< 1\%$ 闸门）。实测加速高于纯矩阵乘法上界 $1.55\times$，因为 `bfloat16` GEMM 的 Tensor Core 效率高于 `tf32`，且中间融合内核搬运 2 字节 `bfloat16` 张量而非 4 字节 `float32` 张量。

<!--en:ef455a2d-->
::: {.slide title="为何 bf16 超过了纯矩阵乘法的阿姆达尔上界" only="pytorch"}

<!--en:1b42d278-->
[精度与带宽]{.kicker}

<!--en:b257f906-->
拆解 `torch.autocast('cuda', torch.bfloat16)` 带来的 $1.75\times$ 加速，可以看出降精度如何同时加快 Roofline 的两个区间：

<!--en:f8ce5e5f-->
- **计算受限内核（GEMM 与 FlashAttention）**：Tensor Core 峰值吞吐量从 $82.6 \to 165.2\text{ TFLOP/s}$ 翻倍，更小的 16 位操作数也减轻了寄存器压力与共享内存体冲突。

<!--en:98cdb17f-->
- **带宽受限内核（SwiGLU、旋转位置编码、视图操作）**：激活元素大小从 $4\text{ B} \to 2\text{ B}$ 减半，使线性投影之间每个中间张量的 DRAM 读写流量减半。

<!--en:31c9f879-->
- **留在 `float32` 的部分（使其未达完整的 $2.0\times$）**：为保证数值稳定性，主权重、梯度、AdamW 矩估计（$28\text{ B/param}$）、RMSNorm 归约、残差流相加与交叉熵对数概率仍保持 32 位。

<!--en:b5d11595-->
::: {.slide title="第 2a 阶：bf16 混合精度使矩阵乘法快 1.45×" only="jax"}

<!--en:cdef7d8b-2-->
[降低精度]{.kicker}

<!--en:d3d90e17-->
应用 `d2l.to_bf16` 为所有线性投影设置 `dtype=jnp.bfloat16`，同时让主参数、规范化、嵌入和残差流留在 `float32`：

<!--en:cac5dbca-->
- **为何仅 `bf16` 只有 $1.45\times$（与 $1.48\times$ 纯矩阵乘法上界吻合）**：默认 `jax.nn.dot_product_attention` 使用 XLA 实现，会在 DRAM 中物化完整的 $T \times T$ 注意力矩阵。

<!--en:0815153d-->
::: {.slide title="第 2b 阶：cuDNN 融合 FlashAttention 再增 1.35×" only="jax"}

<!--en:a672c839-->
[片上注意力]{.kicker}

<!--en:6cf45914-->
如今 Q、K、V 已是 16 位 `bfloat16`，可将 `jax.nn.dot_product_attention` 切换到 cuDNN 的融合 FlashAttention 内核（`implementation='cudnn'`），在片上 SRAM 中分块计算注意力，不再把 $T \times T$ 分数矩阵写回 DRAM：

<!--en:d7abde49-->
- **`bf16` + FlashAttention 综合收益（$\approx 1.96\times$）**：消除片外注意力矩阵流量使单步再提速 **$1.35\times$**，精度与注意力两项累积加速接近 $2\times$。

<!--en:25a9ab6c-->
::: {.slide title="第 3 阶：将小批量扩大到 512 个窗口"}

<!--en:05d74ae3-->
[摊薄固定工作]{.kicker}

<!--en:baa2b45f-->
由于 GPU 已 $100\%$ 忙碌，将批量从 $64 \to 512$ 个窗口放大 $8\times$（每步 $65{,}536$ 词元）只能摊薄随参数量 $N = 19\text{M}$ 而非词元数 $n$ 缩放的设备工作：

<!--en:b31a5396-->
- **每步固定访存流量（$40\text{ B/param} = 0.76\text{ GB}$）**：融合 AdamW 读写 $28\text{ B/param}$（`fp32` 权重、梯度、两矩估计），混合精度在 `fp32` 与 `bf16` 间转换权重/梯度（$12\text{ B/param}$），在 $1\text{ TB/s}$ 带宽下耗时 $\sim 0.75\text{ ms}$（占批量 64 时 $12.5\text{ ms}$ 单步的 $\sim 6\%$）。

<!--en:9f9bf690-->
- **预测（$\le 5\%$ 收益）**：摊薄 $0.75\text{ ms}$ 的 $7/8$ 预计带来几个百分点的吞吐量提升，同时把单步拉长到 $\sim 95\text{ ms}$，为多 GPU 全归约扩展铺路。

<!--en:9c4a6f4d-->
::: {.slide title="批量 512 剖析：60% 矩阵乘法，40% 访存流量"}

<!--en:8f9e500b-->
[第三次剖析]{.kicker}

<!--en:d35547f2-->
在批量大小 $512$ 下，激活显存消耗 $\sim 8\text{ GiB}$（$24\text{ GiB}$ GPU 仍空余三分之二），剖析揭示了最终单 GPU 配置的耗时平衡：

<!--en:13bde0bc-->
- **时间去向**：GPU 在 $\sim 91\text{--}100\text{ ms}$ 单步中 $100\%$ 忙碌；矩阵乘法与融合注意力占 **$\sim 57\text{--}60\%$**，而融合带宽受限内核（RMSNorm、SwiGLU、RoPE 以及 `fp32`/`bf16` 类型转换）占其余 **$\sim 40\%$**。

<!--en:eb46cc5a-->
::: {.slide title="分支测试：预测激活检查点的代价"}

<!--en:af7c9de0-->
[检查点预测]{.kicker}

<!--en:747a1da8-->
尽管批量大小 $512$ 轻松放进 $24\text{ GiB}$，开启逐块激活检查点（`kept=False` 分支）会发生什么？可用两种方式界定吞吐量保留比例：

<!--en:bb2f7699-->
1. **按 FLOP 计数**：反向传播时重算每个块的前向传播会使块算术量从 $6N \to 8N\text{ FLOPs/token}$，预测保留 $6/8 = \mathbf{0.75\times}$ 吞吐量。

<!--en:1ec3079a-->
2. **按独立前向传播时间（$t_{\textrm{fwd}}$）**：单独测量前向时间预测保留 $\frac{1}{1 + t_{\textrm{fwd}} / t_{\textrm{step}}} \approx \mathbf{0.76\text{--}0.77\times}$ 吞吐量。

<!--en:5ddd43a2-->
::: {.slide title="实测检查点：融合重算跑赢理论下限"}

<!--en:4e066523-->
[检查点实测]{.kicker}

<!--en:a8256335-->
用 `Checkpointed` 包装全部 6 个 Transformer 块可将激活显存削减三分之二（$7\text{--}9\text{ GiB} \to 2.6\text{--}3.2\text{ GiB}$），同时保留 **$0.79\text{--}0.85\times$** 吞吐量——同时优于 $0.75\times$ 的 FLOP 下界与 $0.77\times$ 的前向计时下界：

<!--en:8560b614-->
- **为何重算比独立前向传播开销更低**：尽管块矩阵乘法必须完整重做（$+14\text{ ms}$），编译器会把重算的按元素内核（SwiGLU、RoPE、规范化）直接融合进消费它们的反向内核，省去了它们单独运行时 $13\text{ ms}$ DRAM 流量中的绝大部分。

<!--en:9f9d86d2-->
::: {.slide title="单 GPU 累积瀑布表：~2× 加速，45–50% MFU"}

<!--en:432b13ec-->
[单 GPU 结果]{.kicker}

<!--en:9b18928c-->
将所有单 GPU 阶梯并排汇总，把词元吞吐量换算为实测 `TFLOP/s`（$6N\text{ FLOPs/token}$）和**模型浮点运算利用率**（$\textrm{MFU} = \textrm{achieved FLOP/s} / 165.2\text{ TFLOP/s}$）：

<!--en:3188afaf-->
- **核心结论**：单 GPU 累积优化使**吞吐量翻倍（$\sim 2.0\text{--}2.1\times$）**，在 RTX 4090 上达到 **$\sim 45\text{--}50\%$ MFU**——几乎完全由 `bfloat16` Tensor Core 与算子/注意力融合驱动。

<!--en:cc46e389-->
::: {.slide title="由单步时间与链路时间预测多 GPU 扩展"}

<!--en:d023c261-->
[数据并行代价模型]{.kicker}

<!--en:fd3e0741-->
- **固定的 $76\text{ MB}$ 全归约代价**：经主机中转 PCIe（$\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$），同步 $19\text{M}$ 个 `fp32` 梯度耗时 $31\text{ ms}$（$k=2$）和 $47\text{ ms}$（$k=4$）。

<!--en:06b282ed-->
- **两条相反预测**：批量 $64$ 时（$t_{\textrm{step}}(1) \approx 22\text{ ms} < 31\text{ ms}$），$k=2$ **反而变慢**（$\sim 0.85\times$）；批量 $512$ 时（$t_{\textrm{step}}(1) \approx 95\text{ ms}$），$k=4$ 达到 **$\approx 2.6\text{--}2.7\times$**。

<!--en:13e31eb0-->
::: {.slide title="实测扩展：批量 64 吃亏，批量 512 达 3×"}

<!--en:f5d70ecf-->
[多 GPU 实测]{.kicker}

<!--en:de0b14f3-->
在 $k = 1, 2, 4$ 块 GPU 上运行生产级数据并行，检验两条方向相反的预测：

<!--en:c787a631-->
**两条预测全部应验**：独立 $76\text{ MB}$ 全归约实测为 $31\text{ ms}$（$k=2$）和 $48\text{ ms}$（$k=4$）。批量 $64$ 下，增加第二块 GPU 拖慢训练（$\sim 0.85\text{--}0.95\times$）；`bfloat16` 批量 $512$ 下，$4$ 块 GPU 达到 **$\sim 2.9\text{--}3.2\times$ 单 GPU 吞吐量**（$\sim 1.9\text{--}2.3\text{M tokens/s}$，即相对单 GPU 基线达 **$6\text{--}7\times$**），反向分桶重叠贡献了高出无重叠下界的余量。

<!--en:31f4b0f0-->
::: {.slide title="端到端训练闸门：匹配基线收敛曲线"}

<!--en:1b718c47-->
[数值验证]{.kicker}

<!--en:b3724792-->
快 $2\times$ 的单 GPU 单步只有学到与 `float32` 基线相同的表示才有效。取两个初始化完全相同的模型（一个跑 `baseline`，一个跑 `final`，即 `bf16` 下的 `+ batch 512`），在完全相同的 $200$ 个 $512$ 窗口小批量上训练（$\sim 13\text{M}$ 词元，配合 50 步线性学习率预热）：

<!--en:cc303f68-->
- **通过闸门**：两条曲线均从 $\ln 256 \approx 5.55$ 出发，在全部 $200$ 步中相差不到 $0.05\text{ nats/byte}$，并达到相同的验证损失（$1.5\text{--}1.6$，远低于 $2.45$ 二元语法阈值）。

<!--en:f8e15f48-->
::: {.slide title="吞吐量与达到目标损失所需时间"}

<!--en:0724e344-->
[优化警示]{.kicker}

<!--en:1b2049e1-->
- **临界批量大小（$b_{\textrm{noise}}$）**：以批量大小 $b$ 训练达到目标验证损失共需 $E(b) = E_{\min}(1 + b/b_{\textrm{noise}})$ 个词元。

<!--en:5c9e839a-->
- **超过 $b_{\textrm{noise}}$ 后边际收益递减**：当 $b \gg b_{\textrm{noise}}$ 时，更干净的梯度估计每步带来的参数进展几乎与小批量相同，因而需要更多总词元。

<!--en:439dbb09-->
- **系统法则**：保持批量不变的提速（`compile`、`bf16`、FlashAttention、强扩展 DP）总能缩短达到目标损失的时间；增大批量的改动只有在 $b \lesssim b_{\textrm{noise}}$ 时才有益。

<!--en:996ef7e6-->
::: {.slide title="最终单步的毫秒级核算"}

<!--en:3f4b8d66-->
[最终核算]{.kicker}

<!--en:3d782c87-->
将内核剖析归一化为每 $8{,}192$ 词元的毫秒数，把基线与最终单步的每一毫秒都与理想 Tensor Core 峰值时间（`bf16` 为 $5.7\text{ ms}$，`tf32` 为 $11.3\text{ ms}$）逐一对照：

<!--en:b86ac196-->
- **为何最终单步运行在 $\sim 45\text{--}50\%$ MFU（$11.4\text{--}12.5\text{ ms}$ 对比理想 $5.7\text{ ms}$）**：
  - **矩阵乘法（$\sim 7\text{ ms}$）**：完成 $> 99\%$ 的全部算术运算，达到 **$5.7\text{ ms}$ 硬件峰值的 $> 80\%$**。
  - **带宽受限内核（$\sim 5\text{ ms}$）**：规范化、SwiGLU、RoPE、类型转换与 AdamW 只做 $< 1\%$ 的 FLOP，却为经由 DRAM 搬运字节吃掉**单步时间的 $\sim 40\%$**。

<!--en:a2c01b60-->
::: {.slide title="概念自测：阿姆达尔上界、扩展性与下一步"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:fca6ba74-->
根据最终的毫秒核算（每 $8{,}192$ 词元：接近 `bf16` 峰值的矩阵乘法 $7\text{ ms}$ + 带宽受限非矩阵乘法内核 $5\text{ ms}$ $= 12\text{ ms}$），回答三个问题：

<!--en:79c0bc38-->
1. 假设将矩阵乘法从 `bfloat16`（$165\text{ TFLOP/s}$）切到 `fp8`（$330\text{ TFLOP/s}$），把矩阵乘法时间从 $7\text{ ms} \to 3.5\text{ ms}$ 减半，而保持 $5\text{ ms}$ 非矩阵乘法内核不变。整步加速比是多少？

<!--en:1e38a92b-->
2. 反过来，假设手写超大融合内核彻底消除了*全部* $5\text{ ms}$ 的非矩阵乘法访存流量，而 `bfloat16` 矩阵乘法仍为 $7\text{ ms}$。整步加速比是多少？

<!--en:3beb5653-->
3. 要再获得一个 **$2\times$ 单 GPU 加速**（$12\text{ ms} \to 6\text{ ms}$），需要做到什么？

<!--en:557b98b6-->
**解答**：

<!--en:8315a2cc-->
1. **仅用 `fp8` 矩阵乘法**：单步时间从 $12\text{ ms} \to 3.5 + 5.0 = 8.5\text{ ms}$，加速比仅为 **$12 / 8.5 \approx 1.41\times$**（远低于 $2\times$）。

<!--en:2c0988c6-->
2. **仅消除全部非矩阵乘法内核**：单步时间从 $12\text{ ms} \to 7.0\text{ ms}$，加速比仅为 **$12 / 7.0 \approx 1.71\times$**（同样低于 $2\times$）。

<!--en:ef94fe5f-->
3. **两者必须同时实现**：因为 $12\text{ ms}$ 单步由 $58\%$ 计算受限（$7\text{ ms}$）与 $42\%$ 带宽受限（$5\text{ ms}$）组成，要减半到 $6\text{ ms}$ 必须**同时**加快 `fp8` 矩阵乘法（$7 \to 3.5\text{ ms}$）**并**收窄/融合激活访存流量（$5 \to 2.5\text{ ms}$）。

<!--en:b533abd1-->
::: {.slide title="小结：循序渐进优化 Transformer" only="pytorch"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:4490ca8b-->
| 优化阶梯 | 针对的瓶颈 | 阿姆达尔预测 | 实测收益 | 累积加速比 / MFU |

<!--en:ae2491a1-->
| **0. 基线（`fp32`/`tf32`）** | 参考（$26\text{ ms}$ / $8192$ 词元） | — | $1.00\times$ | $1.00\times$（$\sim 22\%$ MFU） |

<!--en:cc89345a-->
| **1. `torch.compile`** | 非矩阵乘法流量与主机派发 | $\le 1.6\times$ | $1.16\times$ | $1.16\times$（$\sim 25\%$ MFU） |

<!--en:b0f8332c-->
| **2. `bf16`（FlashAttention 已开启）** | Tensor Core GEMM | $1.5\text{--}2.0\times$ | $1.74\times$ | $\approx 2.0\times$（$\sim 44\%$ MFU） |

<!--en:e2f24d11-->
| **3. 批量 $64 \to 512$** | 固定 $40\text{ B/param}$ 单步工作（$0.75\text{ ms}$） | $\approx 1.05\times$ | $1.02\times$ | **$\approx 2.1\times$（$\sim 45\%$ MFU）** |

<!--en:79ab3dbb-->
| **分支：激活检查点** | 激活显存（$8.6 \to 3.2\text{ GiB}$） | $\ge 0.77\times$ | $0.85\times$ | 节省显存（未保留） |

<!--en:d097122b-->
| **4. 4 GPU 数据并行** | 单 GPU 上限（$48\text{ ms}$ 全归约） | $\approx 2.7\times$（批量 512） | 相对 1 GPU **$\approx 2.9\times$** | **相对 1 GPU 基线 $\approx 6\times$** |

<!--en:d26f54f7-->
::: {.slide title="小结：循序渐进优化 Transformer" only="jax"}

<!--en:c5a222f8-2-->
[核心要点]{.kicker}

<!--en:4490ca8b-2-->
| 优化阶梯 | 针对的瓶颈 | 阿姆达尔预测 | 实测收益 | 累积加速比 / MFU |

<!--en:6ff94da4-->
| **0. 基线（`fp32`/`tf32`）** | 参考（$24\text{ ms}$ / $8192$ 词元） | — | $1.00\times$ | $1.00\times$（$\sim 23\%$ MFU） |

<!--en:b76bb8c8-->
| **1. `jit_partial`** | 主机派发 | $1.02\times$ | $1.01\times$ | $1.01\times$（$\sim 24\%$ MFU） |

<!--en:df8dda23-->
| **2. `bf16` + 融合注意力** | Tensor Core GEMM 与 $T \times T$ 注意力 | $1.5\text{--}2.0\times$ | 先 $1.45\times$，后 $1.35\times$ | $\approx 2.0\times$（$\sim 47\%$ MFU） |

<!--en:6c871822-->
| **3. 批量 $64 \to 512$** | 固定 $40\text{ B/param}$ 单步工作（$0.75\text{ ms}$） | $\approx 1.05\times$ | $1.06\times$ | **$\approx 2.1\times$（$\sim 50\%$ MFU）** |

<!--en:634cb76f-->
| **分支：激活检查点** | 激活显存（$7.4 \to 2.6\text{ GiB}$） | $\ge 0.76\times$ | $0.79\times$ | 节省显存（未保留） |

<!--en:37d80bd8-->
| **4. 4 GPU 数据并行** | 单 GPU 上限（$48\text{ ms}$ 全归约） | $\approx 2.6\times$（批量 512） | 相对 1 GPU **$\approx 3.2\times$** | **相对 1 GPU 基线 $\approx 7\times$** |
