<!--en:4ebbe344-->
# KV 缓存与缓存缩减

<!--en:a53c9ef7-->
仔细观察 `GPT.generate`（:numref:`subsec_gpt-sampling`）在解码第 $t$ 步所做的工作：为了采样词元 $t+1$，它对整个长度为 $t$ 的前缀 $x_{1:t}$ 运行一次完整的前向传播，只读取最后一个 logit 向量 $\mathbf{z}_t \in \mathbb{R}^V$，追加 $x_{t+1}$，然后在第 $t+1$ 步把 $x_{1:t+1}$ 再次送入全部 $L$ 个块。由于因果注意力是下三角的，每一层位置 $s \le t$ 的表示只依赖于词元 $1, \dots, s$，因此在第 $t$ 步重新计算位置 $1, \dots, t-1$ 的键和值，只是把第 $t-1$ 步算过的张量原封不动地再算一遍。生成 $T$ 个词元的过程中，这种冗余重算让 $O(T^2)$ 个词元通过权重矩阵，而原本只需 $T$ 个。

<!--en:c3194b5d-->
将过去的键和值保存在**键值缓存**（KV 缓存，:numref:`fig_kv-cache`）中即可消除这一冗余：在第 $t$ 步，每一层只将单个新词元 $x_t$ 投影为 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$，将 $(\mathbf{k}_t, \mathbf{v}_t)$ 写入预分配缓冲区的第 $t$ 个槽位，并用 $\mathbf{q}_t$ 对缓存的前缀 $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ 计算注意力。

<!--en:1062e509-->
然而，消除冗余浮点运算却暴露出另一重硬件瓶颈：**显存容量与访存带宽**。在单词元解码期间，每生成一个词元都必须将模型权重和整个 KV 缓存从 GPU 显存（HBM）流式读出，才能完成寥寥几次矩阵–向量乘法。在长上下文或大批量下，KV 缓存会膨胀至数十 GB，封顶解码吞吐量。本节前半部分构建带缓存的前向传播，并在硬件 Roofline 模型上分析**预填充**、**解码**与**批处理**。后半部分（:numref:`sec_kv-cache-reduction`）则沿三个维度压缩 KV 缓存：头数（**GQA/MQA**）、通道宽度（**低秩键值投影**）以及序列长度（**带注意力汇点的滑动窗口**）。

<!--en:f6154d1c-->
## 从重算到缓存

<!--en:27b3595e-->
![位置 $t$ 处的一步解码。朴素生成会重算前缀的每一个键、值和分数行，随后却只使用最后一行。使用 KV 缓存后，过去的键和值直接从显存读取，该步只需计算单个新的键、值和分数行。](../img/mdl-transformers-kv-cache.svg)

<!--en:91a2b96a-->
### 带缓存的前向传播

<!--en:f1eb1560-->
为什么我们在每个块中缓存键和值 $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$，而不是查询 $\mathbf{Q}_{1:t}$ 或残差状态 $\mathbf{H}_{1:t}$？在因果掩码下，查询 $\mathbf{q}_s$（$s < t$）仅在输出词元 $s+1$ 时用到，此后绝不再被引用。并且，缓存*经 RoPE 旋转后*的键 $\mathbf{k}_s$ 和值 $\mathbf{v}_s$（各自形状为 $(B, H_{\textrm{kv}}, 1, d_h)$），意味着过去的词元再也不需要经 $\mathbf{W}_k, \mathbf{W}_v$ 重新投影或经 RoPE 重新旋转。

<!--en:d56be464-->
`init_cache` 为 $L$ 个块中的每一个预分配清零的键和值缓冲区 `ks, vs`，形状为 $(B, H_{\textrm{kv}}, T_{\max}, d_h)$。:numref:`fig_mdl-transformers-kv-buffer` 展示了生成过程中的这样一个缓冲区：位置 $t$ 之前的槽位已填满，当前步写入槽位 $t$，其余槽位仍为零并被掩码隐藏。

<!--en:a47f30bc-->
![位置 $t$ 这一步中某个块的缓存缓冲区（单个序列、单个键值头）。槽位 $0, \dots, t-1$ 保存先前步骤的键和值。当前步将 $\mathbf{k}_t$ 和 $\mathbf{v}_t$ 写入槽位 $t$。$t$ 之后的槽位仍为零且被掩码屏蔽，因此查询 $t$ 仅关注槽位 $0, \dots, t$。](../img/mdl-transformers-kv-buffer.svg)

<!--en:718cb812-->
`forward_cached(model, X, ks, vs, t)` 处理从位置偏移 `t` 开始、包含 $n$ 个新词元的切片 `X`（向 RoPE 传入 `offset=t`，或索引 `pos_emb[t:t+n]`），将其键和值写入 `[:, :, t:t+n, :]`，并对 `[:, :, :t+n, :]` 计算注意力：

<!--en:b5e297bb-->
借助 `forward_cached`，`generate_cached` 将生成拆为两个阶段：（1）**预填充**，通过一次并行调用处理长度为 $T_p$ 的整个提示（`t = 0, n = T_p`）；（2）**解码**，每步处理一个新采样的词元（在偏移 `t = T_p, T_p+1, ...` 处取 `n = 1`）：

<!--en:3cc1ed95-->
### 检验精确等价性

<!--en:55fda0b8-->
在为 `generate_cached` 计时之前，我们先验证：预填充提示后再逐词元推进缓存，对于 `pos='rope'` 和 `pos='learned'` 两种位置编码，所得 logit 与一次性在整个序列上运行 `model(X)` **完全相同**（误差在浮点舍入 $\sim 10^{-6}$ 以内）：

<!--en:a5cbd2bb-->
现在我们分别在旋转位置嵌入（`pos='rope'`）和学习绝对位置嵌入（`pos='learned'`）下实例化 3 块 `GPT`，一次性预填充 $48$ 词元序列的前 $16$ 个词元，再逐个推进剩余 $32$ 个位置，并测量与完整无缓存前向传播 `model(x)` 之间的最大绝对差异：

<!--en:5be1fa40-->
### 测量从二次到线性的加速

<!--en:ec74c8d8-->
在 12 层 GPT-2 规模的模型（$d = 768, H = 12, L = 12$）上，将无缓存前向传播处理 $n$ 个词元的挂钟时间（`time_forward`，朴素解码在*每一步*都要重复它）与上下文长度 $n$ 处单步带缓存解码的时间（`time_decode`）对比，就能看出为何长上下文生成必须使用缓存：

<!--en:5833f957-->
接下来，我们使用 `d2l.Benchmark` 定义两个计时辅助函数：`time_forward(model, n)` 测量编译后对 $n$ 个词元运行完整前缀前向传播的时间，而 `time_decode(model, batch_size, n)` 计算从上下文长度 $n$ 开始连续 $32$ 次单词元带缓存解码步骤的平均挂钟延迟：

<!--en:e5763145-->
将上下文长度 $n$ 按 2 的幂从 $256$ 扫描至 $4{,}032$ 个词元，对比每次无缓存步骤的线性增长与带缓存解码步骤近乎平坦的延迟：

<!--en:4b5ab363-->
在双对数坐标上绘制两条单词元延迟曲线可以看到，朴素步骤的开销随上下文长度 $n$ 成正比增长，而带缓存步骤几乎保持平坦（新查询仍需与全部 $n$ 个缓存键计算分数，但该项常数很小）：

<!--en:dfc965db-->
在 $3{,}584$ 词元提示之后端到端生成 $256$ 个新词元时，用 `model.generate_cached` 替换 `model.generate` 可带来超过一个数量级的挂钟加速：

<!--en:cd91e1c8-->
## 显存容量与硬件 Roofline

<!--en:5f90fd33-->
对于包含 $L$ 个块、批量大小 $B$、序列长度 $n$、$H_{\textrm{kv}}$ 个宽度为 $d_h$ 的键值头、每个数值占 $b$ 字节（FP32 为 $b = 4$，BF16/FP16 为 $2$，FP8 为 $1$）的模型，每个块需存储两个形状为 $(B, H_{\textrm{kv}}, n, d_h)$ 的张量（$\mathbf{K}$ 和 $\mathbf{V}$）。因此 KV 缓存的总占用为

<!--en:f6881c86-->
在 $n = 4{,}096$ 个词元处对 124M 参数的 FP32 模型调用 `kv_cache_bytes`，确认已分配的缓存缓冲区与 :eqref:`eq_kv-cache-bytes` 一致（$288\textrm{ MiB}$），并且已经超过模型权重 $471\textrm{ MiB}$ 占用的一半：

<!--en:a97d9621-->
### Roofline 上的预填充与解码

<!--en:a6320d44-->
为什么一次 2,048 词元的预填充耗时与大约十五步单词元解码处于同一数量级？**Roofline 模型**（:numref:`fig_kv-cache-roofline`）通过**算术强度**（在 HBM 与计算单元之间每传输一字节所执行的浮点运算次数）解释了这一差异：

<!--en:765b16fe-->
- **预填充（并行处理 $n = 2048$ 个词元，计算受限）**：每个权重矩阵 $\mathbf{W}$ 只需从 HBM 读取一次，便与 $B n$ 个词元向量相乘（在 $b_w N_{\textrm{params}}$ 字节的权重上执行 $2 B n N_{\textrm{params}}$ 次浮点运算），算术强度达 $\sim 2 B n / b_w \gg 80\textrm{ FLOPs/byte}$——远高于 GPU 的屋脊拐点，足以打满 Tensor Core（张量核心）。

<!--en:40694422-->
- **单流解码（每步 $B = 1, n = 1$ 个词元，访存带宽受限）**：每步仅执行 $2 N_{\textrm{params}}$ 次矩阵–向量浮点运算，却必须从 HBM 流式读取**全部** $b_w N_{\textrm{params}}$ 字节权重以及 $M_{\textrm{KV}}(n, 1)$ 字节缓存，算术强度 $\le 2 / b_w \approx 0.5\textrm{ FLOPs/byte}$（FP32 下；BF16 下为 $1.0\textrm{ FLOP/byte}$）——比算力屋顶低 $100\times$ 以上。

<!--en:4c39b888-->
![RTX 4090 的 fp32 Roofline。可达吞吐量是算力屋顶（约 83 TFLOP/s）与算术强度乘以显存带宽（约 1 TB/s）两者中的较小值；二者相交于约 82 FLOPs/byte 的屋脊拐点。GPT-2 规模模型在 2,048 词元上下文下的单步解码仅执行 0.38 FLOPs/byte，远远落在带宽斜坡下方；而 2,048 词元的预填充仅计权重与缓存就达到约 780，稳居算力屋顶之下。](../img/mdl-transformers-roofline.svg)

<!--en:dcb9f087-->
将实测词元吞吐量与算术强度对照 $1\textrm{ TB/s}$ 的 HBM 带宽预算，可以清楚看到为何单流解码贴近访存带宽上限，而 $2{,}048$ 词元预填充的吞吐量高出 $100\times$ 以上：

<!--en:c463d52e-->
### 批处理解码

<!--en:684fbc1b-->
由于单流解码步（$B = 1$）的时间主要花在从 HBM 流式读取模型权重字节 $M_{\textrm{weights}} = b_w N_{\textrm{params}}$ 上，同时解码 $B$ 条序列可以将每次权重读取复用到全部 $B$ 个词元上，同时读取 $B$ 份各自的 KV 缓存（$B \, M_{\textrm{KV}}(n, 1)$ 字节）。在 HBM 访存带宽为 $\mathcal{B}_{\textrm{HBM}}$（字节/秒）时，访存带宽受限的解码吞吐量（词元/秒）为

<!--en:d03e0ba6-->
在小批量大小下（$B \, M_{\textrm{KV}} \ll M_{\textrm{weights}}$），吞吐量几乎随 $B$ 线性增长（“免费批处理”）；随着 $B$ 或 $n$ 增大（$B \, M_{\textrm{KV}} \gg M_{\textrm{weights}}$），KV 缓存读取主导 HBM 流量，吞吐量在 **KV 带宽上限** $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$ 处趋于饱和：

<!--en:26ac2e35-->
## 缩减 KV 缓存

<!--en:aee8b43c-->
由于显存容量（:eqref:`eq_kv-cache-bytes`）与大批量解码吞吐量上限（:eqref:`eq_kv-cache-batch-throughput`）均由单序列缓存大小 $M_{\textrm{KV}}(n, 1) = 2 b L n H_{\textrm{kv}} d_h$ 决定，现代 Transformer 架构沿三条正交轴压缩乘积 $n \cdot H_{\textrm{kv}} \cdot d_h$：

<!--en:e2d3d42e-->
1. **更少的键值头（$H_{\textrm{kv}} < H$）**：分组查询注意力（GQA） :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` 与多查询注意力（MQA） :cite:`Shazeer.2019` 让每 $G = H / H_{\textrm{kv}}$ 个查询头共享一个键值头（:numref:`fig_gqa`）。

<!--en:7db8b26d-->
2. **更窄的单词元表示（$2 H_{\textrm{kv}} d_h \to r$）**：低秩键值投影与多头潜在注意力（MLA） :cite:`Liu.Feng.Xue.ea.2024` 将所有头的键和值压缩为一个低维潜在向量（:numref:`subsec_kv-cache-low-rank`）。

<!--en:16b2dd8a-->
3. **更短的缓存上下文（$n \to w + s$）**：滑动窗口注意力驱逐早于窗口 $w$ 的词元，同时保留 $s \ge 1$ 个初始**注意力汇点**词元 :cite:`Xiao.Tian.Chen.ea.2024`，以保持 softmax 分母稳定（:numref:`subsec_kv-cache-sinks`）。

<!--en:42bbda8c-->
![查询头及其读取的键值头。多头注意力为每个查询头配备独立的键值头；分组查询注意力为每组查询头共享一个键值头；多查询注意力让所有查询头共享单个键值头。缓存大小随键值头数量线性缩放。](../img/mdl-transformers-gqa.svg)

<!--en:3ba8b913-->
### 轴 1：分组查询注意力与检查点增量训练

<!--en:098f4fcb-->
`CausalAttention` 类（:numref:`sec_gpt`）已经支持 `num_kv_heads`：设置 $H_{\textrm{kv}} = H / G$ 会缩小 $\mathbf{W}_{qkv}$ 并将 $M_{\textrm{KV}}$ 按因子 $G = H / H_{\textrm{kv}}$ 压缩。此外，:citet:`Ainslie.Lee-Thorp.Jong.ea.2023` 表明，通过对每组 $G$ 个键和值投影头做**均值汇聚**（`pool_heads`），再以原训练预算的一小部分（$\sim 5\text{--}10\%$）**增量训练**（uptraining），即可将已有的多头检查点（$H_{\textrm{kv}} = H$）转换为 GQA 或 MQA 模型。

<!--en:e5952525-->
我们将从零训练 1,000 步、$H_{\textrm{kv}} \in \{8, 2\}$ 的 6 块字节级 `GPT`（$H = 8$）（以及仅从零训练 50 步的 $H_{\textrm{kv}} = 2$ 模型），与把已训练的 $H_{\textrm{kv}} = 8$ 检查点通过均值汇聚或仅保留每组首个头转换为 $H_{\textrm{kv}} = 2$ 的结果对比，在两次运行中分别考察零样本（0 步）以及 50 步和 100 步（$10\%$）增量训练后的表现：

<!--en:d61a3099-->
现在我们在 `WikiText103` 上以 $H_{\textrm{kv}} \in \{8, 2\}$ 训练 6 块字节级 `GPT`，并在 $0$、$50$ 和 $100$ 步增量训练下评估采用 `'mean'` 与 `'first'` 两种头汇聚方式的 `pool_heads`：

<!--en:8a3f1ad0-->
让 4 个查询头共享一组键值（$H_{\textrm{kv}} = 2$，KV 缓存压缩 $4\times$）在从零训练时几乎没有可测量的质量损失（1.34--1.35 对比 1.34 奈特/字节）。头汇聚初始损失接近 2.8 奈特/字节，而仅需 100 步增量训练即可使均值汇聚模型恢复至约 1.47，回升了约 90% 的差距；相比之下，从零训练 50 步只能达到约 2.7，而仅保留每组首个头在增量训练后也落后于均值汇聚。

<!--en:5303cab8-->
### 轴 2：低秩键值投影

<!--en:34edc0b3-->
除了减少头数 $H_{\textrm{kv}}$，我们能否将第 $i$ 层每个词元连结后的 $2 d$ 维键值向量 $[\mathbf{k}_t; \mathbf{v}_t] \in \mathbb{R}^{2d}$ 压缩到一个秩为 $r$ 的子空间（$r \ll 2d$）？我们直接在预训练的 **GPT-2 Small**（`124M`，其中 $d = 768$，$2d = 1536$）上取《时光机器》中 $T = 1024$ 个词元的段落测试：

<!--en:b25809ca-->
为了在不重写 `GPT` 的前提下拦截并变换每一层的键和值，我们定义 `forward_blocks(model, X, attn_fn)`，将第 $i$ 块的注意力委托给回调函数 `attn_fn(q, k, v, i)`，并验证标准因果注意力与 `gpt2(x)` 吻合至 $10^{-5}$ 以内，同时建立位置 $512 \dots 1023$ 上的基线 `tail_loss`：

<!--en:4138db14-->
利用书中接下来的 1,024 个词元（`calib`）为每一层连结后的键值行拟合经验 PCA/SVD 基 $\mathbf{U}_i \in \mathbb{R}^{2d \times r}$（`fit_bases`），并将待评估段落 `x` 的键和值投影到前 $r \in \{512, 256, 128\}$ 个主方向（`projected`），从而度量即便不重新训练，GPT-2 的 KV 缓存也具备多高的可压缩性：

<!--en:5e43661f-->
由于每个块都用一个矩阵加一个偏置从同一个 $d$ 维输入计算其 $2d$ 个键和值，它们必然落在一个仅 $d = 768$ 维的仿射子空间中，这正是输出里“of 768”的由来。即便是事后线性投影，也能将 GPT-2 的 KV 向量压缩 $6\times$（从 $2d = 1536$ 压到 $r = 256$）而几乎没有可测量的退化（3.61 对比 3.58 奈特），而 $r = 128$ 则会增加超过半个奈特的损失；若像 DeepSeek-V2/V3 的**多头潜在注意力**（MLA） :cite:`Liu.Feng.Xue.ea.2024` 那样端到端训练低秩瓶颈，单个 512 维潜在向量即可替代所有头的键和值，压缩率达 $>16\times$。

<!--en:69f7ea47-->
### 轴 3：滑动窗口与注意力汇点

<!--en:215527fd-->
第三条轴将缓存中保存的序列长度 $n$ 限制为最近 $w$ 个词元的滚动窗口（:numref:`sec_windowed-linear-attention`）。然而，如果直接对 1,024 词元段落上的预训练 GPT-2 施加纯滑动窗口（$w = 256$），尾部词元（$t \ge 512$）的交叉熵会从 $\sim 3.6$ 奈特飙升至 $8$ 奈特以上。

<!--en:b58bef88-->
为了查明原因，`sink_mass` 测量 GPT-2 全部 12 层中，位置 $t \ge 64$ 的查询分配给**词元 0**（序列最开头的第一个词元）的平均注意力概率：

<!--en:9cb64c07-->
在 GPT-2 的中层和高层，无论位置 0 上是什么词，查询都会把 **30% 到近 60% 的全部注意力权重**放在词元 0 上。由于 softmax 概率之和必须为 $1$，当没有匹配的局部词元时，注意力头就会把最早的词元——唯一对*所有*因果查询都可见的位置——当作默认的**注意力汇点** :cite:`Xiao.Tian.Chen.ea.2024`。一旦纯滑动窗口滑过位置 0（$t \ge w$），将词元 0 从 softmax 分母中移除会迫使那 $30\text{--}60\%$ 的概率质量倾泻到剩余窗口词元上，从而搅乱残差流。

<!--en:b46ea181-->
只需在缓存最前端固定保留 $s \in \{1, 4\}$ 个初始汇点词元，与最近 $w = 256$ 个词元并存（总共缓存 $w + s$ 个词元），就能让 GPT-2 的验证损失几乎完全恢复到全上下文基线：

<!--en:4304831a-->
## 缓存缩减方法对比

<!--en:434460fc-->
: 沿 $M_{\textrm{KV}} = 2 b B L n H_{\textrm{kv}} d_h$ 三个因子的 KV 缓存缩减机制总结。

<!--en:7fa37808-->
| 方法 | 缩减的因子 | 单序列存储数值量 | 是否需要训练？ |

<!--en:726b8869-->
| **共享 KV 头（GQA、MQA）** :cite:`Shazeer.2019,Ainslie.Lee-Thorp.Jong.ea.2023` | 头数 $H_{\textrm{kv}} < H$ | $2 L n H_{\textrm{kv}} d_h$ | 是：从零训练或增量训练（$\sim 5\text{--}10\%$） |

<!--en:68887846-->
| **低秩潜在表示（MLA）** :cite:`Liu.Feng.Xue.ea.2024` | 宽度 $2 H_{\textrm{kv}} d_h \to r$ | $\approx L n r$（加少量旋转键） | MLA 需训练；事后 SVD 基可达 $\sim 6\times$ |

<!--en:54c1e51d-->
| **带汇点的滑动窗口** :cite:`Xiao.Tian.Chen.ea.2024` | 长度 $n \to w + s$ | $2 L (w + s) H_{\textrm{kv}} d_h$ | $s \ge 1$ 时可在预训练模型上零样本生效 |

<!--en:30ac03ff-->
## 小结

<!--en:6614a6e0-->
**KV 缓存**保存过去词元经 RoPE 旋转后的键和值，使每一步解码只需投影单个新词元（`n = 1`），从而将生成 $T$ 个词元的投影工作量从 $O(T^2)$ 次词元评估降至 $O(T)$ 次（注意力打分从 $O(T^3)$ 降至 $O(T^2)$），同时产生完全一致的 logit。在硬件 Roofline 模型（:numref:`fig_kv-cache-roofline`）上，推理服务分为计算受限的**预填充**（以高算术强度并行处理 $n = T_p$ 个提示词元）和访存带宽受限的**解码**（以低算术强度每步处理 $n = 1$ 个词元）。**批处理解码**将权重读取摊薄到 $B$ 条并发序列上（:eqref:`eq_kv-cache-batch-throughput`），使吞吐量随 $B$ 线性扩展，直至 KV 缓存流量占据主导并在 $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$ 处饱和。为了同时提升显存容量与大批量吞吐量，现代架构沿三条正交轴压缩 $M_{\textrm{KV}} = 2 b L n H_{\textrm{kv}} d_h$（:eqref:`eq_kv-cache-bytes`，:numref:`tab_kv-cache-reduction`）：头数（**GQA/MQA**）、通道宽度（**低秩 KV / MLA**）以及序列长度（**带注意力汇点的滑动窗口**）。

<!--en:2294243a-->
## 练习

<!--en:3ef60c5b-->
1. **70B 模型的缓存显存与批量上限**。Llama 3.1 70B 有 $L = 80$ 层、隐藏大小 $d = 8192$、$H = 64$ 个查询头（$d_h = 128$）和 $H_{\textrm{kv}} = 8$ 个键值头，以 BF16（$b = 2$ 字节）存储。
   1. 利用 :eqref:`eq_kv-cache-bytes` 计算单条序列在满上下文长度 $n = 131{,}072$（$128\textrm{K}$）下的 KV 缓存大小 $M_{\textrm{KV}}(n, 1)$，并与标准 MHA（$H_{\textrm{kv}} = 64$）下的缓存开销比较。
   2. 在一台拥有 $8 \times 80 = 640\textrm{ GB}$ 总 HBM 的 8-GPU 节点上（其中 $140\textrm{ GB}$ 存放 BF16 模型权重），剩余的 $500\textrm{ GB}$ 在 GQA（$H_{\textrm{kv}} = 8$）与 MHA（$H_{\textrm{kv}} = 64$）下分别最多能容纳多少条 $128\textrm{K}$ 词元序列（最大批量大小 $B$）？
   :exlabel:`ex_kv-cache-70b`

<!--en:b7661909-->
2. **批处理解码吞吐量与 KV 带宽上限**。在总 HBM 带宽 $\mathcal{B}_{\textrm{HBM}} = 24\textrm{ TB/s}$、$M_{\textrm{weights}} = 140\textrm{ GB}$ 的系统上，以 $n = 32{,}768$ 的上下文长度部署练习 :exref:`ex_kv-cache-70b` 中的 70B 模型。
   1. 分别针对 GQA（$H_{\textrm{kv}} = 8$）和 MHA（$H_{\textrm{kv}} = 64$），在批量大小 $B \in \{1, 8, 32, 128, 512\}$ 下计算带宽上界 :eqref:`eq_kv-cache-batch-throughput`。
   2. 两种配置分别在多大批量大小 $B_{1/2}$ 处达到其渐近上限 $\lim_{B \to \infty} \textrm{Throughput}(B, n) = \mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$ 的一半？
   :exlabel:`ex_kv-cache-70b-batch`

<!--en:6df49ae2-->
3. **跨 $K$ 条续写的前缀共享**。假设一个批量中的 $K = 16$ 条序列共享长度为 $n_{\textrm{shared}} = 4096$ 词元的公共系统提示，且各自已生成 $n_{\textrm{unique}} = 256$ 个独立词元。当共享前缀的 KV 缓存每步只需为全部 $K$ 条序列存储并读取**一次**时，修改 :eqref:`eq_kv-cache-batch-throughput` 的分母，并计算 70B GQA 模型在 $K = 16$ 时的吞吐量加速比。
   :exlabel:`ex_kv-cache-shared-reads`

<!--en:84ebd5d7-->
4. **INT8 / FP8 KV 缓存量化**。在 `forward_blocks` 中使用对称逐词元 8 比特整数量化存储 GPT-2 的缓存键和值：对每个词元向量 $\mathbf{u} \in \mathbb{R}^d$，计算缩放因子 $s = \max_j |u_j| / 127$，量化为 $\tilde{\mathbf{u}} = s \cdot \textrm{round}(\mathbf{u} / s)$，并在注意力中使用 $\tilde{\mathbf{u}}$。测量将键和值量化至 8 比特（比 FP32 缓存小 $4\times$，比 BF16 小 $2\times$）对比 4 比特（`max / 7`，分别小 $8\times$ / $4\times$）时，`x` 上 `tail_loss` 的变化。
   :exlabel:`ex_kv-cache-quantization`

<!--en:0bdb69b2-->
5. **注意力汇点与虚拟汇点 logit（$\textrm{softmax}_1$）**。:citet:`Xiao.Tian.Chen.ea.2024` 与 gpt-oss（:numref:`tab_modern-recipe`）指出，注意力头需要注意力汇点是因为标准 softmax 强制注意力权重之和为 $1$。
   1. 将 `forward_blocks` 中的 softmax 替换为 $\textrm{softmax}_1(\mathbf{s})_j = \frac{e^{s_j}}{e^{b} + \sum_{m} e^{s_m}}$（在分母中加入非词元汇点 logit $b = 5.0$，但不添加任何值向量）。
   2. 在 $b = 5.0$ 下评估 GPT-2 上的纯滑动窗口（$w = 256, s = 0$ 个保留汇点词元）。虚拟分母 logit 消除了多少 $s = 0$ 时的损失尖峰？
   :exlabel:`ex_kv-cache-sink-logit`

<!--en:08408049-->
6. **将低秩键值重构吸收到 $\mathbf{W}_q$ 与 $\mathbf{W}_o$ 中**。假设第 $\ell$ 层将每个词元 $j$ 压缩为单个潜在向量 $\mathbf{c}_j \in \mathbb{R}^r$（$r \ll d_h H$），再通过 $\mathbf{k}_{j,m} = \mathbf{c}_j \mathbf{B}_{k,m}$ 和 $\mathbf{v}_{j,m} = \mathbf{c}_j \mathbf{B}_{v,m}$（$\mathbf{B}_{k,m}, \mathbf{B}_{v,m} \in \mathbb{R}^{r \times d_h}$）重构头 $m$ 的键和值。
   1. 证明 $\mathbf{q}_{t,m}\mathbf{k}_{j,m}^\top = (\mathbf{x}_t \mathbf{W}_{q,m} \mathbf{B}_{k,m}^\top)\mathbf{c}_j^\top$ 且 $\bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{v}_{j,m}\bigr)\mathbf{W}_{o,m} = \bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{c}_j\bigr)(\mathbf{B}_{v,m}\mathbf{W}_{o,m})$。
   2. 解释为什么在解码期间将 $\mathbf{B}_{k,m}^\top$ 吸收到 $\mathbf{W}_{q,m}$、将 $\mathbf{B}_{v,m}$ 吸收到 $\mathbf{W}_{o,m}$ 可以完全避免在 HBM 中物化完整的键 $\mathbf{k}_{j,m}$ 或值 $\mathbf{v}_{j,m}$，并说明为什么 DeepSeek-V2/V3 对单独的窄解耦键 $\mathbf{k}_j^{\textrm{RoPE}}$ 施加 RoPE，而不是旋转 $\mathbf{c}_j \mathbf{B}_{k,m}$。
   :exlabel:`ex_kv-cache-absorbed`

<!--en:a3c66b42-->
7. **实现固定大小的流式环形缓冲区缓存**。编写 `init_cache` 与 `forward_cached` 的 `StreamingCache` 变体，使每层只预分配 $s + w$ 个词元槽位（在槽位 $0 \dots s-1$ 保留前 $s = 4$ 个汇点位置，对 $t \ge s$ 在环形缓冲区中覆盖槽位 $s + ((t - s) \bmod w)$），并验证它能以恒定 $O(s + w)$ 的缓存显存生成 2,048 个词元。`gpt2` 只有 1,024 个学习位置，因此可以改用带旋转位置编码的模型（`pos='rope'`，其位置索引可无限增长），或者按照 :citet:`Xiao.Tian.Chen.ea.2024` 的做法，为 `gpt2` 的每个词元赋予其所在缓存槽位的位置。
   :exlabel:`ex_kv-cache-streaming`

<!--en:9f984824-->
[讨论](https://d2l.discourse.group/t/36776)

<!--en:003eaccb-->
KV 缓存、硬件 Roofline 与缓存缩减<br>**KV 缓存 · 预填充对比解码 · 算术强度 · 批处理吞吐量 · GQA 与增量训练 · 低秩 MLA · 注意力汇点**

<!--en:e58995e3-->
::: {.slide title="朴素生成执行了 250× 冗余计算"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:b40bd735-->
- **朴素 `GPT.generate`（$O(T^2)$ 工作量）**：每生成一个词元都重跑完整前缀 $3{,}584, 3{,}585, \dots, 3{,}839$（共 $950{,}144$ 次词元评估）。

<!--en:8f8de9a3-->
- **为何过去的重算是冗余的**：在因果掩码下，当词元 $t$ 到来时，位置 $s < t$ 处的 $(\mathbf{k}_s, \mathbf{v}_s)$ 绝不会改变。

<!--en:8f1123af-->
- **带缓存生成（$O(T)$ 工作量）**：提示只处理一次，每个新词元也只处理一次（共 $3{,}840$ 次评估——**工作量压缩 $250\times$**）。

<!--en:0e978d61-->
::: {.slide title="因果性冻结了过去的键和值"}

<!--en:e49b26ee-->
[缓存原理]{.kicker}

<!--en:af8f48dd-->
- **每个块该缓存什么**：查询 $\mathbf{q}_s$（$s < t$）仅在输出词元 $s+1$ 时使用，之后不再需要。未来步骤只读取经 RoPE 旋转后的键 $\mathbf{K}_{1:t}$ 和值 $\mathbf{V}_{1:t}$。

<!--en:845101a4-->
- **阶段 1——预填充（$n = T_p$ 个词元）**：通过一次并行前向传播处理整个提示（`offset = 0`），填满缓存槽位 $0, \dots, T_p - 1$。

<!--en:5dce16dd-->
- **阶段 2——解码（每步 $n = 1$ 个词元）**：仅将最新词元 $x_t$ 投影为 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$，写入槽位 $t$，并用 $\mathbf{q}_t$ 关注缓存的 $(\mathbf{K}_{0:t}, \mathbf{V}_{0:t})$。

<!--en:d9855c47-->
::: {.slide title="预分配静态缓冲区与位置偏移"}

<!--en:a67ece75-->
[缓冲区架构]{.kicker}

<!--en:5675e9a5-->
- **固定形状缓冲区分配（`init_cache`）**：在生成开始前为每个块预分配形状为 $(B, H_{\text{kv}}, T_{\max}, d_h)$ 的清零张量 `ks[i], vs[i]`。

<!--en:6a6ecab7-->
- **位置偏移 `t` 与布尔掩码**：在偏移 $t$ 处旋转查询/键，并掩蔽未写入的槽位 $> t$（`arange(T_max) <= pos[:, None]`），保持张量形状静态，使编译器只需编译解码步骤**一次**。

<!--en:796ed340-->
::: {.slide title="带缓存步骤：写一个槽位，读整个前缀" only="pytorch"}

<!--en:ce0f4436-->
[实现]{.kicker}

<!--en:d1dc40ac-->
在 `forward_cached` 内，每个前置规范化块仅投影新词元 `X`，将 `k, v` 原地写入 `pos = t + arange(T)`，并对缓冲区计算注意力：

<!--en:5c86a123-->
用 `torch._dynamo.mark_static_address(u)` 标记缓存张量后，开启 `triton.cudagraphs=True` 的 `torch.compile` 便能以近乎零 Python 调度开销重放整个解码步骤。

<!--en:cfef7cd4-->
::: {.slide title="带缓存步骤：写一个槽位，读整个前缀" only="jax"}

<!--en:ce0f4436-2-->
[实现]{.kicker}

<!--en:7b6f6602-->
在 `forward_cached` 内，每个前置规范化块仅投影新词元 `X`，更新 `ks[i], vs[i]` 的切片 `(0, t, 0, 0)`，并对缓冲区计算注意力：

<!--en:311d0222-->
为包裹 `jax.lax.fori_loop` 的 `@jax.jit` 传入 `donate_argnames=('ks', 'vs')`，可让 XLA 原地修改传入的 KV 缓存缓冲区而无需分配副本。

<!--en:05debd3e-->
::: {.slide title="验证精确的 Logit 等价性"}

<!--en:8cd49386-->
[正确性验证]{.kicker}

<!--en:f630b905-->
KV 缓存**不是近似**：预填充 $16$ 个词元再逐一推进 $32$ 个词元，所得 **logit 完全相同**于对全部 $48$ 个词元做一次无缓存前向传播（误差仅浮点舍入 $\sim 10^{-6}$），无论旋转位置编码还是学习位置编码均如此：

<!--en:bd7b7215-->
::: {.slide title="实测加速：4,000 词元处提速超过 20×"}

<!--en:974e8e9e-->
[挂钟基准]{.kicker}

<!--en:e58adc22-->
- **朴素单步时间随上下文 $n$ 线性增长**：在 124M 参数模型上重算整个前缀在 $n = 4{,}032$ 处达到 $33\text{--}53\text{ ms/token}$，生成 256 词元续写需超过 $8\text{ seconds}$。

<!--en:1fa95fb7-->
- **带缓存单步时间保持平坦（$\sim 1\text{ ms/token}$）**：在整个 $4{,}096$ 词元范围内，投影单个词元仅需 $0.8\text{--}1.3\text{ ms}$。

<!--en:ae501d39-->
::: {.slide title="KV 缓存显存占用公式"}

<!--en:55c7ed9c-->
[显存核算]{.kicker}

<!--en:10482bf3-->
- 跨 $L$ 个块、批量大小 $B$、长度 $n$、$H_{\text{kv}}$ 个宽度为 $d_h$ 的头、每元素 $b$ 字节同时存储 $\mathbf{K}$ 和 $\mathbf{V}$ 需要：
  $$M_{\mathrm{KV}}(n, B) = 2 \, b \, B \, L \, n \, H_{\mathrm{kv}} \, d_h \;\;\text{bytes}$$

<!--en:c93815c9-->
- 在 GPT-2 Small（FP32，$72\text{ KiB/token}$）中，$n = 4{,}096$ 在 $B = 1$ 时占 $288\text{ MiB}$，在 **$B = 16$ 时占 $4.5\text{ GiB}$**（权重的 $10\times$）。

<!--en:2c081b7b-->
::: {.slide title="为何单词元解码受访存带宽限制"}

<!--en:463ae47f-->
[带宽下限]{.kicker}

<!--en:e7761e84-->
- **计算对比显存传输**：在 GPT-2 Small（$B = 1$）上，$2N \approx 2.5 \times 10^8\text{ FLOPs}$ 在 $83\text{ TFLOP/s}$ 下仅需 $0.003\text{ ms}$，但通过 $1\text{ TB/s}$ HBM 流式读取 $498\text{ MB}$ FP32 权重设下了 **$0.50\text{ ms/token}$** 的硬性传输下限。

<!--en:6de07444-->
- **实测延迟（$0.8\text{--}1.3\text{ ms/token}$）**：处于权重流式传输下限的约 $1.6\text{--}2.6\times$ 以内（计入长上下文缓存字节后更接近）。

<!--en:efcc2cae-->
::: {.slide title="硬件 Roofline 上的预填充与解码"}

<!--en:eacee862-->
[Roofline 模型]{.kicker}

<!--en:ef22d533-->
- **算术强度（$I = \text{FLOPs} / \text{Bytes}$）**：峰值算力（$83\text{ TFLOP/s}$）与 HBM 显存带宽（$1\text{ TB/s}$）之比定义了 $I^* \approx 82\text{ FLOPs/byte}$ 处的硬件**屋脊拐点**。

<!--en:09c131c4-->
- **解码（$n = 1, B = 1$）**：执行 $2N$ 次浮点运算的同时读取 $4N + M_{\text{KV}}$ 字节（上下文 $2{,}048$ 处 $I \approx 0.38\text{ FLOPs/byte}$）——低于屋脊拐点 $200\times$（**访存带宽受限**）。

<!--en:e0900634-->
- **预填充（并行处理 $n = 2{,}048$）**：将每次权重读取复用于 $2{,}048$ 个词元（$I \approx 780\text{ FLOPs/byte}$）——远高于屋脊拐点（**计算受限**）。

<!--en:e0184ea1-->
::: {.slide title="测量预填充与解码吞吐量"}

<!--en:d66f3092-->
[Roofline 验证]{.kicker}

<!--en:a1ad9234-->
- 将 2,048 词元预填充与上下文 $2{,}048$ 处的单词元解码步骤做基准对比，证实了两种服务状态之间 $100\times$ 的差距：

<!--en:0939a94e-->
- **TTFT** 由计算受限的预填充主导，而 **ITL** 由访存带宽受限的解码主导。

<!--en:674445eb-->
::: {.slide title="批处理解码与 KV 带宽上限"}

<!--en:e5656e41-->
[摊薄权重读取]{.kicker}

<!--en:d490a647-->
同时解码 $B$ 条序列时，每步只需为全部 $B$ 个词元读取**一次**模型权重 $M_{\text{weights}}$，但仍需读取 $B$ 份各自的 KV 缓存（$B \cdot M_{\text{KV}}(n, 1)$ 字节）：

<!--en:c8d0e459-->
- **小批量区间（$B \, M_{\text{KV}} \ll M_{\text{weights}}$）**：权重读取主导 HBM 流量，总吞吐量几乎随 $B$ 线性扩展（“免费批处理”）。

<!--en:868a4297-->
- **半饱和批量大小（$B_{1/2} = M_{\text{weights}} / M_{\text{KV}}(n, 1)$）**：总 KV 缓存字节数等于模型权重字节数时的批量大小（$n = 128$ 时 $B_{1/2} \approx 53$，而 $n = 1{,}024$ 时 $B_{1/2} \approx 6.6$）。

<!--en:e12c7117-->
::: {.slide title="实测解码吞吐量随批量大小的变化"}

<!--en:e5656e41-2-->
[摊薄权重读取]{.kicker}

<!--en:aa7aa3d9-->
::: {.slide title="缩减 KV 缓存的三条正交轴"}

<!--en:4a87d871-->
[缓存压缩概览]{.kicker}

<!--en:cba7b250-->
- 由于显存容量与大批量吞吐量上限 $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n, 1)$ 均与 $M_{\text{KV}}(n, 1) = 2 b L n H_{\text{kv}} d_h$ 成反比，现代 LLM 压缩全部三个因子：
  1. **头数（$H_{\text{kv}}$）**：GQA 与 MQA（$4\text{--}8\times$）。
  2. **特征宽度（$2 H_{\text{kv}} d_h$）**：低秩 SVD / MLA（$6\text{--}16\times$）。
  3. **序列长度（$n$）**：滑动窗口 $w$ + $s$ 个汇点。

<!--en:e87cb65e-->
::: {.slide title="轴 1：分组查询注意力（GQA）与多查询注意力"}

<!--en:7f410f60-->
[共享键值头]{.kicker}

<!--en:7c95c119-->
- **多头注意力（MHA，$H_{\text{kv}} = H$）**：每个查询头拥有独立的键头和值头。

<!--en:c768d884-->
- **多查询注意力（MQA，$H_{\text{kv}} = 1$，Shazeer，2019）**：全部 $H$ 个查询头共享单个键头和值头，缓存压缩 $H\times$。

<!--en:0cfd992d-->
- **分组查询注意力（GQA，$1 < H_{\text{kv}} < H$，Ainslie 等，2023）**：将 $H$ 个查询头划分为 $H_{\text{kv}}$ 组、每组 $G = H / H_{\text{kv}}$ 个，缓存压缩 $G\times$ 同时保持 MHA 质量（Llama 3 与 Qwen3 采用）。

<!--en:e1735094-->
::: {.slide title="通过 GQA 增量训练转换 MHA 检查点"}

<!--en:933f125e-->
[检查点增量训练]{.kicker}

<!--en:dc081b09-->
能否不从零重训，就把已训练好的多头检查点（$H_{\text{kv}} = H$）转换为 GQA 模型（$H_{\text{kv}} = H/G$）？

<!--en:cffe9aaf-->
- **从零训练**：GQA（$H_{\text{kv}} = 2$，缓存小 $4\times$）与 MHA（$H_{\text{kv}} = 8$）同为 **$1.34\text{ nats/byte}$**。

<!--en:9c3e11f6-->
- **均值汇聚 + $5\text{--}10\%$ 增量训练**：零样本转换起点接近 $2.8\text{ nats}$，但仅 $100$ 步（$10\%$）增量训练即可恢复至 **$1.47\text{--}1.48\text{ nats}$**——远胜于仅保留首头（`first`）或从零训练 50 步（$2.7\text{ nats}$）。

<!--en:a28cf49e-->
::: {.slide title="轴 2：低秩 KV 子空间与潜在注意力（MLA）"}

<!--en:24d8b5d1-->
[低秩 KV 压缩]{.kicker}

<!--en:daa261e7-->
- **事后 SVD 投影（$6\times$）**：将 GPT-2 的 $1{,}536$ 维 $[\mathbf{k}_t; \mathbf{v}_t]$ 投影至前 $r = 256$ 个奇异向量，几乎保持困惑度不变（$37$ 对比 $36$）。

<!--en:5f36d824-->
- **多头潜在注意力（MLA，DeepSeek-V2/V3）**：缓存共享潜在向量 $\mathbf{c}_t \in \mathbb{R}^{r}$（$r = 512$），并在解码时将升维投影吸收进 $\mathbf{W}_q$ 和 $\mathbf{W}_o$。

<!--en:d090ebf8-->
::: {.slide title="轴 3：缺少注意力汇点时滑动窗口会失效"}

<!--en:b249eb03-->
[注意力汇点现象]{.kicker}

<!--en:6a3f98f2-->
- 在预训练 GPT-2 上，纯滑动窗口（$w = 256, s = 0$）会使尾部困惑度从 **$36$ 飙升至 $\approx 3{,}840$**。

<!--en:7f9ea3c9-->
- **原因**：由于 softmax 权重必须求和为 $1$，空闲的注意力头会将 $30\%\text{--}57\%$ 的权重放在**词元 0** 上。一旦 $t \ge w$ 驱逐了词元 0，残差流便被搅乱。

<!--en:f8b4fed1-->
::: {.slide title="用汇点词元恢复滑动窗口困惑度"}

<!--en:c1175535-->
[StreamingLLM 与汇点]{.kicker}

<!--en:835ccf30-->
在 $w = 256$ 个滚动窗口槽位旁，于缓存槽位 $0 \dots s-1$ 永久保留 $s \in \{1, 4\}$ 个初始**注意力汇点**词元（共缓存 $w + s$ 个词元，Xiao 等，2024），即可零样本修复坍缩：

<!--en:722b1ecc-->
仅保留单个汇点词元（$s = 1$）就能让困惑度从 $\approx 3{,}840$ 回落至 $47$（$s = 4$ 达到 $43$，全 $1{,}024$ 词元注意力为 $36$）。现代架构（如 `gpt-oss`）更进一步，在 softmax 分母中为每个注意力头配备可学习的虚拟汇点偏置。

<!--en:89811416-->
::: {.slide title="概念自测：Roofline 与 KV 缓存估算"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:c216c9f9-->
完成以下三道推理服务计算：

<!--en:34afe91d-->
1. **70B GQA 缓存占用**：Llama 3.1 70B 有 $L = 80$ 层、$H = 64$ 个查询头、$H_{\text{kv}} = 8$ 个宽度 $d_h = 128$ 的 KV 头，权重（$140\text{ GB}$）与缓存（$b = 2\text{ B}$）均用 BF16。其 KV 缓存每词元占多少 KB？单条序列的缓存分别在多大上下文长度 $n$ 时等于 $140\text{ GB}$ 权重（GQA 对比 MHA）？

<!--en:5b77ce44-->
2. **半饱和批量大小**：对于 FP32 的 GPT-2 Small（$M_{\text{weights}} \approx 498\text{ MB}$，$72\text{ KiB/token}$），在上下文 $n = 4{,}096$ 处，批量大小 $B_{1/2}$ 为多少时 KV 缓存流量等于权重流量？在 $1\text{ TB/s}$ 带宽下渐近解码吞吐量上限是多少？

<!--en:579607ca-->
3. **窗口 + 汇点显存**：在 GPT-2 Small（FP32）上生成 $100{,}000$ 个词元时，窗口 $w = 256$、$s = 4$ 个汇点的流式缓存占用多少显存？

<!--en:46176696-->
::: {.slide title="概念自测：Roofline 与 KV 缓存估算（答案）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:557b98b6-->
**答案**：

<!--en:e81fb346-->
1. GQA 下为 **$2 \times 2 \times 80 \times 8 \times 128 = 327{,}680\text{ B} = 320\text{ KiB/token}$**（比 MHA 的 $2.5\text{ MiB/token}$ 小 $8\times$）。单条序列在 GQA 下于 **$n \approx 427\text{K}$ 词元**处追平 $140\text{ GB}$ 权重，而 MHA 下仅 **$53\text{K}$ 词元**。

<!--en:841e163f-->
2. 在 $n = 4{,}096$ 处单份缓存为 $302\text{ MB}$，因此 **$B_{1/2} = 498 / 302 \approx 1.6$ 条序列**；任意批量大小下吞吐量均无法超过 $10^{12} / (3.02 \times 10^8) \approx \mathbf{3{,}310\text{ tokens/s}}$。

<!--en:86430f96-->
3. 任意序列长度下均恒为 **$(256 + 4) \times 72\text{ KiB} = 18.3\text{ MiB}$**（而无窗口 $100\text{K}$ 缓存需 $6.9\text{ GiB}$）。

<!--en:8ae0b12a-->
::: {.slide title="小结：服务状态与 KV 缓存压缩"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:043ae25d-->
| 概念 / 方法 | 数学关系 / 规则 | 系统与架构要点 |

<!--en:c5e28c2c-->
| **带缓存解码** | 缓存旋转后 $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$，按 $n = 1$ 推进 | 将生成 $T$ 词元的权重浮点运算从 $O(T^2)$ 降至 $O(T)$，logit 完全一致 |

<!--en:e033a9e7-->
| **KV 缓存占用** | $M_{\text{KV}}(n, B) = 2 b B L n H_{\text{kv}} d_h$ | 随批量 $B$ 与上下文 $n$ 线性增长（GPT-2 在 $n = 4096$ 处为 $288\text{ MiB}$） |

<!--en:87d891f9-->
| **预填充对比解码** | $I_{\text{prefill}} \approx \frac{2Bn}{b_w} \gg I^*$；$I_{\text{decode}} \le \frac{2}{b_w} \ll I^*$ | 预填充**计算受限**（$>10^5\text{ tok/s}$）；解码**访存带宽受限**（$\sim 10^3\text{ tok/s}$） |

<!--en:8574c720-->
| **批处理解码** | $\text{Throughput}(B,n) \le \frac{B \mathcal{B}_{\text{HBM}}}{M_{\text{weights}} + B M_{\text{KV}}(n,1)}$ | $B \ll B_{1/2}$ 时线性加速；在 $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n,1)$ 处饱和 |

<!--en:755966f5-->
| **GQA / MQA** | 每 $G = H / H_{\text{kv}}$ 个查询头共享 1 个 KV 头 | 缓存压缩 $G\times$；MHA 检查点可经均值汇聚 + $5\text{--}10\%$ 增量训练转换 |

<!--en:f4776996-->
| **低秩 / MLA 与汇点** | 秩 $r$ 潜在向量 $\mathbf{c}_t \in \mathbb{R}^r$；窗口 $w + s$ 汇点 | 宽度压缩 $6\text{--}16\times$；$s \ge 1$ 个汇点词元防止滑动窗口 softmax 坍缩 |
