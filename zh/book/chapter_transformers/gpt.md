<!--en:e6e75e3c-->
# 仅解码器语言模型（GPT）

<!--en:944e72b3-->
单个 `TransformerBlock`（:numref:`sec_transformer-block`）将一串 $d$ 维词元表示映射为相同形状 $(B, T, d)$ 的序列。要把一叠因果 Transformer 块变成自回归的**生成式预训练 Transformer**（GPT） :cite:`Radford.Narasimhan.Salimans.ea.2018,Radford.Wu.Child.ea.2019,brown2020language`，我们在 $L$ 个块的首尾各加一层边界层（:numref:`fig_gpt-stack`）：

<!--en:262e4135-->
1. **输入嵌入**：词元嵌入表 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 将离散词元编号 $x_1, \dots, x_T \in \{0, \dots, V-1\}$ 映射为 $\mathbb{R}^d$ 中的向量（当注意力内部未使用旋转位置编码时，还可加上学习得到的绝对位置嵌入 $\mathbf{P} \in \mathbb{R}^{T_{\max} \times d}$）。

<!--en:d5a9b5f5-->
2. **最终规范化与语言建模头**：经过 $L$ 层因果 `TransformerBlock` 后，一层最终规范化稳定残差流 $\mathbf{H}^{(L)}$，再由线性头将每个位置 $t$ 投影为下一词元 logit（对数几率，即未规范化的预测分数）$\mathbf{Z} = \textrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$，并将输出投影权重与输入嵌入表 $\mathbf{E}$ **绑定** :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`。

<!--en:81ff1f71-->
## 从模块到语言模型

<!--en:fd61d568-->
![自底向上的 GPT 结构。表 $\mathbf{E}$ 将词元编号嵌入残差流；$L$ 层因果 `TransformerBlock` 从残差流读取并写回；最终规范化与转置表 $\mathbf{E}^\top$ 将每个位置的向量转为词表上的 logit。图中展示的现代配置在每个注意力层内通过 RoPE 旋转查询和键；而 GPT-2 是在最底层一次性加上学习得到的位置向量。](../img/mdl-transformers-gpt-stack.svg)

<!--en:b237ddab-->
在每个块内部，`CausalAttention` 融合了查询、键和值的投影，支持**分组查询注意力**（`num_kv_heads` $\le$ `num_heads`，:numref:`sec_multihead-attention`），可选通过 **RoPE** 旋转查询和键（`rope=True`，:numref:`sec_positional-information`），并施加因果掩码使位置 $t$ 仅关注位置 $s \le t$：

<!--en:e7d6e73a-->
`GPT` 类堆叠 `num_blks` 个可配置的 `TransformerBlock` 模块（默认 `norm='rms'`、`act='swiglu'`、`pos='rope'`、`pre_norm=True`，同时也支持 GPT-2 的 `norm='layer'`、`act='gelu'`、`pos='learned'`、`bias=True`），并将输出投影绑定到词元嵌入表 `token_emb`：

<!--en:84d78175-->
遵循 GPT-2 :cite:`Radford.Wu.Child.ea.2019` 和 :numref:`subsec_signal-propagation`，`init_weights` 从 $\mathcal{N}(0, 0.02^2)$ 中采样线性层与嵌入权重，同时将每个块中两个残差输出投影（`attention.W_o` 和 `ffn.W_2`）按 $1 / \sqrt{2L}$ 缩放：

<!--en:fb50dd93-->
## 在 WikiText-103 上训练字节级 GPT

<!--en:9cc86c11-->
为了使从零开始的实验完全自洽且不受分词器伪影影响，我们直接在 **WikiText-103** :cite:`Merity.Xiong.Bradbury.ea.2016` 的原始 UTF-8 字节（$V = 256$）上训练，使用 $B = 64$ 个长度为 $T = 128$ 字节的窗口组成小批量（每步 $8{,}192$ 个词元）：

<!--en:814b7e8f-->
我们还定义了一个便捷构造函数 `gpt(...)`，用于构建全新初始化、可直接训练的 `GPT`：

<!--en:866ed5c7-->
`gpt` 将模型移至 GPU，用 `torch.compile` 编译，并允许 fp32 矩阵乘法使用 tf32 Tensor Core（张量核心）。

<!--en:5817e1c3-->
`gpt` 为每个模型从 `d2l.get_key()` 抽取全新的随机权重。

<!--en:733fa8be-->
### 自回归目标

<!--en:95a106fa-->
给定输入窗口 $\mathbf{x} = (x_1, \dots, x_T)$ 和移位后的目标窗口 $\mathbf{y} = (x_2, \dots, x_{T+1})$，因果掩码保证输出 logit $\mathbf{z}_t \in \mathbb{R}^V$ 的第 $t$ 行仅依赖于 $(x_1, \dots, x_t)$。训练并行地最小化所有 $T$ 个位置的平均交叉熵损失：

<!--en:c6c365dc-->
在初始化阶段、尚未开始学习时，模型对每个字节赋予近似均匀的概率 $1/V$，因此初始交叉熵损失接近 $\ln V = \ln 256 \approx 5.55$ 奈特/字节。我们首先查看一对移位后的输入–目标窗口 `(X[0], Y[0])` 以及一个 $5 \times 5$ 下三角因果掩码：

<!--en:9498ccb7-->
在一个验证小批量上评估刚刚初始化的 6 块 `GPT`（$\approx 4.79\textrm{M}$ 个参数），可以确认其未训练时的交叉熵接近 $\ln 256 \approx 5.55$ 奈特/字节：

<!--en:ce741cf0-->
### 训练配方（`LMOptimizer`）

<!--en:e2373fd9-->
现代大语言模型预训练将 **AdamW**（:numref:`sec_adam`，默认使用标准动量参数 $\beta_1 = 0.9, \beta_2 = 0.999$，或在大批量训练中用 $\beta_2 = 0.95$）与**选择性权重衰减**（仅对二维线性投影矩阵施加权重衰减 $\lambda = 0.1$，豁免嵌入、偏置和一维规范化缩放参数）、**线性预热加余弦学习率衰减**（:numref:`sec_scheduler`）以及**全局梯度范数裁剪**（$\|\nabla \mathcal{L}\|_2 \le 1.0$）结合在一起：

<!--en:eaaa29d2-->
将 6 块字节级 `GPT`（$d = 256, H = 8, L = 6$，$\approx 4.8\textrm{M}$ 个参数）训练 1,000 步（$\approx 8.2\textrm{M}$ 字节），即可使验证交叉熵远低于英文维基百科文本的经验一元熵（$3.17$ 奈特/字节）和经验二元熵（$2.45$ 奈特/字节）：

<!--en:43e6d2c9-->
作为参考，我们直接从训练语料的前 $10\textrm{M}$ 字节计算经验一元和二元字节熵，以验证 6 块 Transformer 超越局部字符统计的程度：

<!--en:37066329-->
## 对照实验

<!--en:4f14bb99-->
### 多次运行的波动与 FFN 激活函数（`SwiGLU` 对比 `GELU`）

<!--en:f68c6a84-->
为了把真正的架构改进与随机种子噪声区分开来，我们用三个独立随机种子训练默认的 `SwiGLU` 模型，并用三个种子训练参数量匹配的 `GELU` 模型（`act='gelu'`）：

<!--en:34a102dc-->
不同随机种子之间的波动仅有 $\sim 0.01$ 奈特/字节，而 `SwiGLU` 在相同参数量与浮点运算预算下稳定领先 `GELU` $\sim 0.06$ 奈特/字节。

<!--en:1f5e6636-->
借助 `train_lm`，我们还可以检验 :numref:`sec_transformer-block` 中的另一项设计选择——规范化的放置位置。在初始化阶段，:numref:`subsec_signal-propagation` 在 `init_weights` 使用的 $0.02$ 权重尺度下并未发现后置规范化有什么问题：词元保持分离，查询梯度也得以保留。但后置规范化在*训练*中是否同样表现良好则是另一回事。我们用后置规范化块（`pre_norm=False`）对同一模型训练三次：分别使用 500 步预热、主运行的 100 步预热以及无预热。三次运行的峰值学习率均与主运行相同：

<!--en:538ce59d-->
答案取决于预热步数。在能让前置规范化模型训练至约 $1.34$ 奈特/字节的 100 步预热下，后置规范化模型最终停留在 $3.17$，无预热的运行也是如此。这个数字我们前面见过：它正是上面计算的经验一元熵，说明这两个模型只学到了每个字节出现的频率，而完全没有学到前面字节的信息。原因在于早期更新过大。当学习率在几步内升至峰值时，注意力和 FFN 子层的输出远大于它们所要加回的规范化残差流。经过规范化后，每个词元最终都得到几乎相同的向量，而从每个位置都相同的向量出发只能预测字节频率。原本可以把词元重新拉开的梯度会随着词元离散度一起缩小（:numref:`subsec_signal-propagation`），因此训练无法恢复。

<!--en:eae6523d-->
在 500 步预热下，子层输出始终小于残差流，后置规范化模型得以训练至约 $1.38$ 奈特/字节，略逊于前置规范化模型。可见，对前置规范化足够的预热步数对后置规范化并不够。至于临界点在哪里则难以界定：边界并不清晰，在中间长度的预热下，有些运行能够正常训练，另一些则会坍缩。这正是 :citet:`xiong2020layer` 针对原始 Transformer 报告的现象：后置规范化需要较长的预热，而前置规范化无需预热即可训练，且收敛更快。

<!--en:64302a93-->
### 与参数量匹配的循环基线对比

<!--en:b3e05a88-->
在**相同参数量**（$d_{\textrm{rnn}} = 1920$，$\approx 4.7\textrm{M}$ 个参数）和相同训练步数下，6 块 `GPT` 与循环语言模型（`d2l.RNNLM`，:numref:`sec_rnn-scratch`）相比表现如何？我们在 $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ 上扫描 RNN 的学习率，并比较验证损失随窗口位置 $t \in \{0, \dots, 127\}$ 的变化（`loss_by_position`）：

<!--en:ce65c29b-->
现在我们在每个候选峰值学习率 $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ 下训练两个 `RNNLM` 随机种子，并在窗口位置 $t \in \{0, 1, 4, 16, 64, 127\}$ 上比较最佳循环模型与 `GPT`：

<!--en:ff339a19-->
在位置 $t = 0$（仅有一个字节上下文可用）处，`GPT` 与 `RNNLM` 的损失几乎相同。随着可用前缀上下文增多（$t \to 127$），Transformer 的验证损失下降得比 RNN 更陡峭，因为自注意力只需 $O(1)$ 跳即可读取任意先前字节，而不必将历史压缩到 $t$ 步顺序循环之中。

<!--en:dd17b6a9-->
## 从模型采样

<!--en:0adf0f45-->
自回归生成（`GPT.generate`）每次追加一个词元：每一步将当前前缀输入模型，用**温度** $\tau > 0$ 缩放最后一个位置的 logit $\mathbf{z}_t$，可选地将除 **top-$k$** 最高值以外的所有 logit 掩蔽为 $-\infty$ :cite:`Fan.Lewis.Dauphin.2018`，再从 $\textrm{softmax}(\mathbf{z}_t / \tau)$ 中采样下一个词元（贪婪解码即 $\tau \to 0$ 的极限，对应 `top_k=1`）：

<!--en:1411ac05-->
在三种 `(temperature, top_k)` 设置下从 `'The history of the '` 采样 120 字节的续写，可以看到更低的温度与 top-$k$ 过滤如何在多样性与局部连贯性之间权衡：

<!--en:55654c67-->
## 加载预训练 GPT-2（`124M`）

<!--en:f0f02b4c-->
由于 `GPT` 类支持 `norm='layer'`、`act='gelu'`、`pos='learned'` 和 `bias=True`，它可以直接实例化 OpenAI 拥有 124M 参数的 **GPT-2 Small** 架构（$V = 50{,}257, d = 768, H = 12, L = 12, T_{\max} = 1024$），并加载官方的 `model.safetensors` 权重与字节级 BPE 分词器（`gpt2_tokenizer`）：

<!--en:7b9fd19b-->
: OpenAI GPT-2 `safetensors` 检查点键名与 `GPT` 模块属性之间的映射（`Conv1D` 权重形状为 `(in, out)`）。

<!--en:c5fb60ea-->
| 检查点张量 | `GPT` 属性 | 说明 |

<!--en:1ca501b3-->
| `wte.weight` | `token_emb` | 与输出头共享（`V x d`） |

<!--en:eb6ceffb-->
| `wpe.weight` | `pos_emb` | 1,024 个学习得到的位置向量 |

<!--en:313df5ab-->
| `h.i.ln_1`, `h.i.ln_2` | `blks[i].norm1`, `blks[i].norm2` | 注意力前与 FFN 前的 LayerNorm |

<!--en:e3970ec6-->
| `h.i.attn.c_attn` | `blks[i].attention.W_qkv` | 融合 QKV（`Conv1D`） |

<!--en:69291e63-->
| `h.i.attn.c_proj` | `blks[i].attention.W_o` | 输出投影（`Conv1D`） |

<!--en:003065c0-->
| `h.i.mlp.c_fc`, `h.i.mlp.c_proj` | `blks[i].ffn.W_1`, `blks[i].ffn.W_2` | 两层 GELU MLP（`Conv1D`） |

<!--en:98bf1e30-->
| `ln_f` | `norm` | 输出头之前的最终 LayerNorm |

<!--en:4824c297-->
`nn.Linear` 按 `(out, in)` 存储权重，因此 `load_gpt2` 会对每个 `Conv1D` 权重做转置。

<!--en:8859f6c7-->
`nnx.Linear` 的核形状为 `(in, out)`，与 `Conv1D` 布局一致，因此 `load_gpt2` 直接原样复制权重。

<!--en:b438f4fa-->
我们通过计算加载后的检查点在《时光机器》开篇段落上的交叉熵（$\approx 3.9$ 奈特/词元，即困惑度 $\approx 49$）并生成续写来验证权重加载是否正确：

<!--en:1c822607-->
确认预训练权重无误后，我们可以用贪婪解码（`top_k=1`）提示 `gpt2.generate` 生成确定性续写：

<!--en:b394b9f9-->
切换为随机 top-$k$ 采样（`temperature=0.8, top_k=50`）生成 40 个子词词元，即可得到流畅多样的续写：

<!--en:02e337a2-->
## 现代配方

<!--en:2b297386-->
将 2019 年的 `load_gpt2()` 配置与默认 `GPT` 对比，可以清晰看到定义现代开源权重仅解码器语言模型的四项核心升级（:numref:`tab_modern-recipe`）：

<!--en:1a5e47de-->
1. **规范化**：使用无偏置的前置规范化 `RMSNorm`（:numref:`subsec_rmsnorm`）替代 `LayerNorm`，并常搭配逐头 **QK-Norm**（:numref:`subsec_qk-norm`）或子层输出规范化（OLMo 2、Gemma 3）。

<!--en:db5a8885-->
2. **位置**：在每个注意力层内部使用**旋转位置编码**（RoPE）（:numref:`sec_positional-information`），而非固定的学习位置表 `wpe`。

<!--en:14c0d153-->
3. **前馈网络**：使用无偏置的门控 **`SwiGLU`**（或 `GeGLU`），而非两层 `GELU` MLP。

<!--en:13a78e81-->
4. **推理缓存与容量扩展**：使用**分组查询注意力**（GQA）、**滑动窗口注意力**或**低秩潜在压缩**（MLA）压缩 KV 缓存（:numref:`sec_kv-cache`），并使用**混合专家**（MoE）层（:numref:`sec_moe`）在不增加单词元浮点运算量的前提下扩展总参数量。

<!--en:6e007488-->
: 2023–2025 年间七个开源权重模型家族的架构配置（据各自技术报告）。注意力与缓存见 :numref:`sec_kv-cache-reduction`，规范化见 :numref:`sec_transformer-block`，位置见 :numref:`sec_positional-information`，混合专家见 :numref:`sec_moe`。

<!--en:ccbb7ecb-->
| 模型 | 注意力与缓存 | 规范化 | 位置 | FFN | 稠密或 MoE |

<!--en:bd862735-->
| Mistral 7B (2023) :cite:`Jiang.Sablayrolles.Mensch.ea.2023` | GQA $32{:}8$；滑动窗口 4096 | 前置 RMSNorm | RoPE，基频 $10^4$ | SwiGLU | 稠密 |

<!--en:da1f1d7c-->
| Llama 3 (2024) | GQA $32{:}8$ (8B)、$64{:}8$ (70B)、$128{:}8$ (405B) | 前置 RMSNorm | RoPE，基频 $5 \times 10^5$ | SwiGLU | 稠密 |

<!--en:dcc4d5fa-->
| Qwen3 (2025) :cite:`Yang.Li.Yang.ea.2025` | GQA：稠密 $64{:}8$ (32B)，MoE $64{:}4$ (235B-A22B) | 前置 RMSNorm；QK-norm | RoPE，基频 $10^6$；YaRN | SwiGLU | 稠密，及 MoE：128 专家，激活 8 个 |

<!--en:b5734b4e-->
| OLMo 2/3 (2024/25) :cite:`OLMo.2025,OLMo3.2025` | MHA (7B)、GQA (32B)；OLMo 3：每 4 层中 3 层窗口 4096 | 子层输出 RMSNorm；QK-norm | RoPE | SwiGLU | 稠密 |

<!--en:b51c73e1-->
| DeepSeek-V3 (2024) :cite:`Liu.Feng.Xue.ea.2024` | MLA：KV 压缩至 512 维潜在向量 | 前置 RMSNorm | 解耦 RoPE（64 维共享键） | SwiGLU | MoE：256 专家 + 1 共享，激活 8 个 |

<!--en:d498fb36-->
| Gemma 3 (2025) :cite:`Gemma.Team.2025` | GQA；局部与全局比 $5{:}1$，窗口 1024 | 前置与后置 RMSNorm；QK-norm | RoPE，全局基频 $10^6$，局部 $10^4$ | GeGLU | 稠密 |

<!--en:d9ddcc60-->
| gpt-oss (2025) :cite:`OpenAI.2025` | GQA $64{:}8$；交替层窗口 128；可学习汇点 | 前置 RMSNorm | RoPE；YaRN | 截断 SwiGLU | MoE：128 或 32 专家，激活 4 个 |

<!--en:30ac03ff-->
## 小结

<!--en:db030636-->
**仅解码器 GPT** 将 $L$ 层因果 `TransformerBlock` 置于词元嵌入表 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 与最终规范化加权重绑定输出投影 $\mathbf{E}^\top$ 之间，在单次并行前向传播中同时预测全部 $T$ 个序列位置的下一词元 logit（:eqref:`eq_gpt-loss`）。使用 **AdamW**（仅对二维矩阵选择性施加权重衰减）、线性预热、余弦衰减与梯度裁剪（`LMOptimizer`）训练，可在 1,000 步内将 4.8M 参数的字节级 `GPT` 压至远低于英文文本二元熵的水平。在参数量与计算量匹配的对照实验中，`SwiGLU` 以约 $0.06$ 奈特/字节的优势胜过 `GELU`（而种子波动仅 $0.01$ 奈特），且 `GPT` 在更深的上下文位置 $t$ 上相对匹配的 `RNNLM` 持续扩大优势。当代开源权重 LLM（:numref:`tab_modern-recipe`）均共享这一前置 `RMSNorm` + `RoPE` + `SwiGLU`/`GeGLU` 配方，主要差异在于如何压缩 KV 缓存（:numref:`sec_kv-cache`）以及是否用混合专家替换稠密 FFN（:numref:`sec_moe`）。

<!--en:2294243a-->
## 练习

<!--en:57d0fb9f-->
1. **训练配方（`LMOptimizer`）消融实验**。`LMOptimizer` 结合了四个要素：选择性权重衰减（仅对二维权重矩阵施加 $\lambda = 0.1$）、线性预热（100 步）、余弦衰减以及全局梯度裁剪（$\|\nabla \mathcal{L}\|_2 \le 1.0$）。将 6 块字节级 `GPT` 训练 1,000 步，每次禁用其中一个要素：（a）对*所有*参数（包括嵌入与 RMSNorm 增益）施加权重衰减，（b）无预热（`warmup=0`），（c）恒定学习率（全程 `lr=2e-3`），以及（d）无梯度裁剪。哪一项改动对验证损失伤害最大？
   :exlabel:`ex_gpt-recipe`

<!--en:15ac0867-->
2. **审计 GPT-2 检查点张量映射**。GPT-2 的 `model.safetensors` 文件包含 148 个权重/偏置张量（另有 12 个遗留因果掩码缓冲区 `h.i.attn.bias`）。编写一段简短检查，验证 `d2l.num_params(gpt2)` 等于文件中 148 个参数张量的总元素数（$124{,}439{,}808$），并从所用框架的线性层权重布局出发，解释加载时是否必须对 `c_attn.weight` 做转置。
   :exlabel:`ex_gpt-checkpoint-mismatches`

<!--en:99c816e7-->
3. **零层绑定嵌入基线（$L = 0$）**。考虑 `num_blks=0` 的 `GPT`：输入词元 $x_t$ 经嵌入得到 $\mathbf{e}_{x_t}$，经 `RMSNorm` 规范化后与 $\mathbf{E}^\top$ 点积得到 logit $\mathbf{z}_t \propto \mathbf{e}_{x_t} \mathbf{E}^\top$。
   1. 0 块模型能表示哪一类统计语言模型（$n$-gram 阶数）？
   2. 若 $\mathbf{E}$ 的所有行具有相同范数，为何绑定输入与输出嵌入（$\mathbf{W}_{\textrm{LM}} = \mathbf{E}^\top$）会迫使对称矩阵 $\mathbf{E}\mathbf{E}^\top$ 将最大对角元素赋予 $x_{t+1} = x_t$？解绑嵌入或加入 1 个块如何打破这种对称性？
   :exlabel:`ex_gpt-tied-head`

<!--en:eafdc1b3-->
4. **跨分词器比较每字节比特数（字节级 GPT 对比 BPE GPT-2）**。字节级模型以奈特/字节报告交叉熵，而 GPT-2 以奈特/子词词元报告交叉熵。
   1. 证明：对于任意一段包含 $N_B$ 个 UTF-8 字节、经 `enc.encode` 分词为 $N_T$ 个子词词元的文本，若子词模型的平均单词元负对数似然为 $\mathcal{L}_{\textrm{tok}}$（单位为奈特/词元），则其精确的**每字节比特数**（bpb）为 $\textrm{bpb} = \frac{N_T \, \mathcal{L}_{\textrm{tok}}}{N_B \ln 2}$。
   2. 在 WikiText-103 验证集的前 10,000 个字节上，以每字节比特数为指标评估 4.8M 参数的字节级 `model` 与 124M 参数的预训练 `gpt2`。
   :exlabel:`ex_gpt-bits-per-byte`

<!--en:25995c8e-->
5. **Top-$p$（核）采样**。为 `GPT.generate` 增加可选参数 `top_p`（$0 < p < 1$） :cite:`Holtzman.Buys.Du.ea.2020`，将经温度缩放后的概率按降序排列，并将累积概率超过 $p$ 的最小前缀之外的词元掩蔽掉。针对提示 `"Alan Turing theorized that computers would"`，比较 `gpt2` 在 `top_p=0.9, temperature=0.8` 与未过滤的 `temperature=1.2` 下的续写结果。

<!--en:637cae41-->
6. **QK-Norm 对学习率稳定性的影响**。在峰值学习率 $\eta \in \{2\times 10^{-3}, 6\times 10^{-3}, 1.5\times 10^{-2}\}$ 下，分别用标准 `CausalAttention` 以及在 `CausalAttention.qkv` 内对 `q` 和 `k` 施加 `RMSNorm(d_h)` 的变体（:numref:`subsec_qk-norm`）训练 6 块字节级 `GPT`。QK-Norm 如何改变最大稳定学习率？
   :exlabel:`ex_gpt-qk-norm-sensitivity`

<!--en:02c69a8b-->
[讨论](https://d2l.discourse.group/t/36775)

<!--en:a300e618-->
仅解码器语言模型（GPT）<br>**因果堆叠与绑定嵌入 · 字节级预训练 · SwiGLU 与 RNN 基线 · 采样 · 加载 GPT-2 · 现代配方**

<!--en:d95e6fda-->
::: {.slide title="一个长度为 T 的窗口可训练 T 个预测问题"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:c814502d-->
- 自回归语言模型通过链式法则分解序列概率：$P(x_{1:T+1}) = \prod_{t=1}^T P(x_{t+1} \mid x_{1:t})$。

<!--en:8899f996-->
- **并行强制教学**：**仅解码器 GPT** 不必为长度 $1, \dots, T$ 的前缀分别运行 $T$ 次前向传播，而是在因果掩码下通过**单次并行前向传播**为所有 $T$ 个前缀预测打分。

<!--en:74e8b455-->
::: {.slide title="GPT 架构：嵌入、因果堆叠与绑定输出头"}

<!--en:c12b0ef7-->
[架构概览]{.kicker}

<!--en:aa875cfc-->
- **输入嵌入（$\mathbf{E} \in \mathbb{R}^{V \times d}$）**：将离散词元编号 $x_1, \dots, x_T$ 映射为 $\mathbb{R}^{B \times T \times d}$ 中的初始残差流向量。

<!--en:2505e568-->
- **因果 Transformer 堆叠（$L$ 个块）**：每个 `TransformerBlock` 对残差流依次施加因果自注意力与逐位置 FFN。

<!--en:29167e93-->
- **最终规范化与权重绑定输出头（$\mathbf{E}^\top$）**：将规范化后的残差流向量投影为词表 logit $\mathbf{Z} = \mathrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$，复用 $\mathbf{E}$ 可节省 $V d$ 个参数（在 GPT-2 Small 中为 $38.6\text{M}$）。

<!--en:f6e0f154-->
::: {.slide title="带 RoPE 与 GQA 的融合因果自注意力"}

<!--en:d731f9ec-->
[因果注意力]{.kicker}

<!--en:50e1ad04-->
- **融合 QKV 投影**：将 $\mathbf{X}$ 乘以单个矩阵 $\mathbf{W}_{qkv} \in \mathbb{R}^{d \times (d + 2 H_{\text{kv}} d_h)}$，再拆分为 $H$ 个查询头与 $H_{\text{kv}} \le H$ 个键值头。

<!--en:87cd8898-->
- **RoPE + 因果掩码（`is_causal=True`）**：按位置角度旋转查询与键，并将 $s > t$ 掩蔽为 $-\infty$，使得 $\partial \mathbf{z}_t / \partial \mathbf{x}_s = \mathbf{0}$。

<!--en:05975dd2-->
::: {.slide title="位置信息：学习表对比 RoPE"}

<!--en:caa96def-->
[位置编码]{.kicker}

<!--en:55e78ab5-->
- **`pos='learned'`（GPT-2，2019）**：在堆叠最底层一次性加上 `pos_emb`（$T_{\max} \times d$）查表行 $\mathbf{p}_t \in \mathbb{R}^d$；硬上限为 $T_{\max} = 1{,}024$。

<!--en:c7ff61d5-->
- **`pos='rope'`（默认 / Llama / Qwen）**：使用预计算的 `d2l.rope_tables(T, head_width)` 在*每个*注意力层内旋转 $(\mathbf{q}_t, \mathbf{k}_s)$，得到可扩展至 $32\text{K}$–$1\text{M}$ 词元的相对位置分数。

<!--en:832273c2-->
::: {.slide title="十行代码实现完整的 GPT 前向传播" only="pytorch"}

<!--en:cb6399b9-->
[前向实现]{.kicker}

<!--en:3194b30b-->
给定形状为 `(batch, T)` 的词元编号 `X`，`GPT.forward` 同时返回每个位置形状为 `(batch, T, V)` 的下一词元 logit：

<!--en:d104e599-->
将输出投影绑定到 `self.token_emb.weight`，意味着罕见词元无论出现在输入前缀中，还是作为 softmax 分母中的对比项，都能获得梯度更新。

<!--en:98568517-->
::: {.slide title="十行代码实现完整的 GPT 前向传播" only="jax"}

<!--en:cb6399b9-2-->
[前向实现]{.kicker}

<!--en:4f084454-->
给定形状为 `(batch, T)` 的词元编号 `X`，`GPT.__call__` 同时返回每个位置形状为 `(batch, T, V)` 的下一词元 logit：

<!--en:4b3ce629-->
通过 `self.token_emb.attend` 绑定输出投影，意味着罕见词元无论出现在输入前缀中，还是作为 softmax 分母中的对比项，都能获得梯度更新。

<!--en:1dd498d7-->
::: {.slide title="按深度缩放的权重初始化（1/√(2L)）"}

<!--en:1580e77b-->
[初始化]{.kicker}

<!--en:ddce39a5-->
- `init_weights` 从 $\mathcal{N}(0, 0.02^2)$ 采样嵌入与投影权重，并将两个残差写回矩阵（`W_o`、`W_2`）按 $1/\sqrt{2L}$ 缩放。

<!--en:54bfb32a-->
- 共有 $2L$ 个子层向前置规范化残差流写回，这种缩放使初始残差流方差从第 1 块起就保持在嵌入方差附近。

<!--en:63091fa0-->
::: {.slide title="自回归交叉熵目标"}

<!--en:f6f8a32f-->
[训练目标]{.kicker}

<!--en:b5d924cb-->
给定输入窗口 $\mathbf{x} = (x_1, \dots, x_T)$ 和移位目标 $\mathbf{y} = (x_2, \dots, x_{T+1})$，训练最小化全部 $B \times T$ 个位置上的平均负对数似然：

<!--en:d40cd8f4-->
::: {.slide title="WikiText-103 字节级语言建模"}

<!--en:327a54bd-->
[语料与初始化检验]{.kicker}

<!--en:5174a181-->
在 **WikiText-103** 的 $270\text{M}$ 原始 UTF-8 字节上训练 6 块字节级 `GPT`（$V = 256, d = 256, H = 8, L = 6, T = 128$，$4.79\text{M}$ 参数）：

<!--en:279360d5-->
**训练前合理性检验**：在第 $0$ 步，随机 logit 给每个字节赋予近似均匀的概率 $1/256$，因此初始损失（$5.5\text{--}5.7\text{ nats/byte}$）接近 $\ln 256 \approx 5.55\text{ nats/byte}$。

<!--en:6116d67d-->
::: {.slide title="现代预训练优化器（LMOptimizer）"}

<!--en:821003f6-->
[优化配方]{.kicker}

<!--en:63fe4672-->
- `LMOptimizer` 结合了 AdamW（$\eta_{\max} = 2 \times 10^{-3}$）、线性预热 + 余弦衰减以及全局梯度裁剪（$\le 1.0$）：
  $$\eta_t = \eta_{\max} \cdot \frac{1}{2}\Bigl(1 + \cos\bigl(\pi \tfrac{t - t_w}{S - t_w}\bigr)\Bigr)$$

<!--en:f55885ee-->
- **选择性权重衰减（仅对二维矩阵施加 $\lambda = 0.1$）**：豁免嵌入（`*emb*`）、一维 `RMSNorm` 增益与偏置。

<!--en:f9117ee3-->
::: {.slide title="训练曲线与经验熵标尺"}

<!--en:cba18bb6-->
[训练结果]{.kicker}

<!--en:995f03af-->
- **快速收敛**：在 $1{,}000$ 步（$8.2\text{M}$ 字节，语料的 $\sim 3\%$）内，验证交叉熵从 $\approx 5.6$ 降至 **$1.34\text{ nats/byte}$**（$\approx 1.93\text{ bits/byte}$）。

<!--en:40c26715-->
- **同一批字节上的计数基准**：
  - 均匀猜测（$\ln 256$）：**$5.55\text{ nats/byte}$**
  - 经验一元频率：**$3.17\text{ nats/byte}$**
  - 经验二元转移：**$2.45\text{ nats/byte}$**

<!--en:fc6f082c-->
::: {.slide title="训练曲线与经验熵标尺（续）"}

<!--en:cba18bb6-2-->
[训练结果]{.kicker}

<!--en:c9c6f0e7-->
一元与二元标尺直接通过对前 $10\text{M}$ 训练字节计数得到：

<!--en:02569252-->
::: {.slide title="对照消融：种子波动对比 SwiGLU 增益"}

<!--en:29a2cbee-->
[实验严谨性]{.kicker}

<!--en:7f34a42f-->
为区分真正的架构改进与随机初始化噪声，分别用三个独立随机种子训练 `act='swiglu'` 与参数量匹配的 `act='gelu'`：

<!--en:3accbf68-->
- **高度可重复性**：三个随机种子之间的验证损失差异**小于 $0.01\text{ nats/byte}$**。

<!--en:9c1c50a4-->
- **`SwiGLU` 优势显著**：在相同参数量（$4.79\text{M}$）和单步耗时下，`SwiGLU` 领先 `GELU` **$\sim 0.06\text{ nats/byte}$**（$> 5\times$ 种子波动）。

<!--en:314fd56a-->
- **后置规范化对照**：使用相同 100 步预热或无预热的 `pre_norm=False` 块最终停在一元熵 **$3.17\text{ nats/byte}$**——子层输出压过规范化残差流，所有词元收敛到相同向量且无法恢复。改用 500 步预热后，后置规范化可训练至约 $1.38$，略逊于前置规范化（$1.34$）。

<!--en:cab31162-->
::: {.slide title="与参数量匹配的循环模型对比"}

<!--en:05a118e8-->
[Transformer 对比 RNNLM]{.kicker}

<!--en:d5a89296-->
在三个学习率下训练参数量匹配的 `d2l.RNNLM`（$d_{\text{rnn}} = 1{,}920$，$4.74\text{M}$ 参数），观察窗口位置 $t \in \{0, 1, 4, 16, 64, 127\}$ 处的验证损失：

<!--en:2416d618-->
**为何差距随上下文位置 $t$ 拉大**：在 $t = 0$（1 字节上下文）处，两个模型均约为 $2.5\text{ nats}$（二元下界为 $2.45$）。到 $t = 16 \dots 127$ 时，RNN 停在约 $1.4\text{ nats}$，因为历史必须挤过 $t$ 步顺序 $\tanh$ 变换；而 `GPT` 以 $O(1)$ 跳直接关注任意先前字节，达到约 $1.3\text{ nats}$。

<!--en:690e79ce-->
::: {.slide title="自回归解码：温度与 Top-k"}

<!--en:80006646-->
[采样机制]{.kicker}

<!--en:4a09287d-->
- 每一步解码中，`GPT.generate` 用**温度 $\tau > 0$** 缩放 logit $\mathbf{z}_t \in \mathbb{R}^V$，并截断至 **top-$k$** 候选：
  $$p_v = \frac{\exp(z_{t,v} / \tau)}{\sum_{u \in \mathcal{V}_k} \exp(z_{t,u} / \tau)}$$

<!--en:c56ebfd4-->
::: {.slide title="自回归解码：温度与 Top-k（续）"}

<!--en:80006646-2-->
[采样机制]{.kicker}

<!--en:6e268d0e-->
$\tau = 0.7, k = 8$ 将概率质量集中在通顺的英文单词上，而 $\tau = 2.0$ 则趋向平坦乱码：

<!--en:64c4534e-->
::: {.slide title="加载预训练 OpenAI GPT-2 Small（124M）"}

<!--en:532c94b7-->
[检查点加载]{.kicker}

<!--en:96082955-->
- 将 GPT-2 的 2019 年配置（`norm='layer'`、`act='gelu'`、`pos='learned'`、`bias=True`）传入 `d2l.GPT`，即可精确实例化 **GPT-2 Small** 架构：

<!--en:a2d4aab0-->
::: {.slide title="陷阱：在 PyTorch 中转置 Conv1D 权重" only="pytorch"}

<!--en:704e16fe-->
[权重布局陷阱]{.kicker}

<!--en:3c51e097-->
OpenAI 最初的 TensorFlow GPT-2 代码使用 `Conv1D` 层，按 `(in_features, out_features)` 存储权重矩阵，而 PyTorch 的 `nn.Linear` 按 `(out_features, in_features)` 存储：

<!--en:99cc9585-->
**静默错误隐患**：因为 `c_proj` 是形状为 `(768, 768)` 的方阵，漏写 `.T` 也能通过所有形状断言——只有用真实文本做困惑度检验才能发现矩阵被转置。

<!--en:4b5b80fb-->
::: {.slide title="在 JAX 中匹配 Conv1D 与 nnx.Linear 布局" only="jax"}

<!--en:704e16fe-2-->
[权重布局陷阱]{.kicker}

<!--en:0f5cbe6e-->
OpenAI 最初的 TensorFlow GPT-2 代码使用 `Conv1D` 层，按 `(in_features, out_features)` 存储权重矩阵——这正是 Flax `nnx.Linear` 的核布局：

<!--en:bc0819c5-->
**静默错误隐患**：弄混框架按 `(in, out)` 还是 `(out, in)` 存储线性权重，会悄无声息地打乱 `c_proj` `(768, 768)` 这类方阵投影而不报形状错误——务必用留出文本的困惑度验证加载的检查点。

<!--en:6ee29397-->
::: {.slide title="用困惑度与生成文本验证加载的 GPT-2 Small"}

<!--en:23e12e5c-->
[检查点验证]{.kicker}

<!--en:ed3b2023-->
在《时光机器》上评估加载的 `124.4M` 参数 `gpt2` 模型，单词元交叉熵为 $3.89\text{ nats}$（困惑度 $e^{3.89} \approx 49$，而均匀猜测为 $50{,}257$），且贪婪与采样续写均连贯通顺：

<!--en:520559a1-->
::: {.slide title="GPT-2 Small 的贪婪与采样续写"}

<!--en:23e12e5c-2-->
[检查点验证]{.kicker}

<!--en:0a8c9a1a-->
::: {.slide title="现代开源权重 LLM 的架构配方"}

<!--en:3ec0f888-->
[前沿对比]{.kicker}

<!--en:7901b569-->
- 2023–2025 年间各大开源权重仅解码器模型家族均共享默认 `GPT` 骨干（`RMSNorm`、`RoPE`、`SwiGLU`）。

<!--en:2320b78c-->
- **两条前沿分化轴**：
  1. **KV 缓存压缩（§{sec_kv-cache}）**：GQA（$32{:}8$ 或 $64{:}8$）、$5{:}1$ 局部/全局窗口（Gemma 3）或低秩 MLA（DeepSeek-V3）。
  2. **FFN 稀疏性（§{sec_moe}）**：稠密 `SwiGLU` 对比细粒度 MoE（$128$–$256$ 个专家）。

<!--en:fa3aece6-->
::: {.slide title="概念自测：参数量、困惑度与对称性"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:4ef5ca81-->
用三道具体计算检验理解：

<!--en:63d671b9-->
1. **估算 GPT-2 Medium 参数量**：GPT-2 Medium 有 $L = 24$ 个块、宽度 $d = 1024$、词表 $V = 50{,}257$、$T_{\max} = 1024$ 个学习位置以及权重绑定输出头。估算其总参数量。

<!--en:eaf8bb5f-->
2. **作为有效分支因子的困惑度**：字节级 GPT 达到 $1.35\text{ nats/byte}$，而 GPT-2 Small 在《时光机器》上达到 $3.89\text{ nats/token}$。这两种损失分别对应多少个等概率选项？

<!--en:845adf55-->
3. **零层权重绑定陷阱**：若 `num_blks=0` 且 $\mathbf{E}$ 的所有行均为单位范数，在 $\mathbf{z}_t = \mathbf{e}_{x_t}\mathbf{E}^\top$ 中，哪个下一词元 $x_{t+1}$ 总是获得最高 logit？

<!--en:557b98b6-->
**答案**：

<!--en:41a969fa-->
1. **$\approx 355\text{M}$ 参数**：块内 $24 \times 12(1024)^2 \approx 302.0\text{M}$ $+ 50{,}257 \times 1024 \approx 51.5\text{M}$（`token_emb`）$+ 1.0\text{M}$（`pos_emb`）。

<!--en:6f4822f9-->
2. 字节模型为 $256$ 个字节中的 **$e^{1.35} \approx 3.9$ 个字节**；GPT-2 为 $50{,}257$ 个子词中的 **$e^{3.89} \approx 49$ 个子词词元**。

<!--en:c7bc7e4a-->
3. **$x_{t+1} = x_t$（重复当前词元）**：对称格拉姆矩阵 $\mathbf{E}\mathbf{E}^\top$ 在对角线 $j = i$ 处取得 $\mathbf{e}_i^\top \mathbf{e}_j$ 的最大值。注意力和 FFN 打破了这一对称性。

<!--en:8312f4f3-->
::: {.slide title="小结：构建与训练仅解码器 GPT"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:a933f8f2-->
- **因果堆叠与绑定输出头**：融合 $\mathbf{W}_{qkv}$、RoPE、下三角掩码与共享 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 在单次前向传播中训练全部 $T$ 个前缀预测。

<!--en:5bf8b1b5-->
- **`1/√(2L)` 初始化与 `LMOptimizer`**：仅对二维矩阵施加权重衰减的 AdamW 配合预热 + 余弦衰减，在 $1{,}000$ 步内达到 $1.34\text{ nats/byte}$。

<!--en:9c33501a-->
- **对照基线与 GPT-2 加载**：`SwiGLU` 领先 `GELU` $0.06\text{ nats}$；可直接加载官方 `124M` GPT-2。
