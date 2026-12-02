<!--en:837bd13b-->
# 注意力

<!--en:86a1bc05-->
:numref:`chap_rnn` 中的循环模型一次读取一个词元，并将迄今所见的一切压缩进固定大小的隐藏状态。如果长文档末尾的某次预测依赖第一段中的细节，循环网络必须在远未得知该细节是否有用之前，就将其写入隐藏状态。与其把历史压缩进单个向量，网络能否在每个位置都保留一份表征，只在当前预测需要时按需检索？

<!--en:07ae40d2-->
*注意力*正是为此而生。每次查找时，代表当前位置需求的*查询*向量与每个候选位置的*键*向量计算得分；softmax 将这些得分转化为非负且和为一的权重，层则输出这些位置所存*值*向量的加权平均。由于加权平均光滑可微，梯度下降能够端到端训练生成查询、键和值的线性投影。并行执行多路此类查找即构成*多头注意力*。注意力最初面向神经机器翻译提出，使解码器能够直接查阅每个源词 :cite:`Bahdanau.Cho.Bengio.2014`，随后成为 Transformer 中唯一的位置混合操作 :cite:`Vaswani.Shazeer.Parmar.ea.2017`。

<!--en:ffdd19f3-->
以全成对查找取代循环引入了三项新挑战：

<!--en:1cf1e970-->
1. **顺序盲性**：加权和对输入置换不变，因此必须显式注入位置信息。

<!--en:b0f30b52-->
2. **二次方缩放**：对 $n$ 个词元两两打分需要 $O(n^2)$ 运算与内存，这催生了 IO 感知精确核函数与亚二次方近似。

<!--en:4e253e03-->
3. **机制可解释性**：注意力权重显示头*读向何处*，却未说明它跨层计算了*何种函数*。

<!--en:4bce203b-->
前三节构建这一层：可微键值查找（:numref:`sec_queries-keys-values`）、缩放点积打分与布尔掩码（:numref:`sec_attention-scoring-functions`），以及多头自注意力（:numref:`sec_multihead-attention`）。:numref:`sec_positional-information` 通过绝对位置编码、旋转位置嵌入（RoPE）与相对位置编码（ALiBi）解决序列顺序问题。随后两节探讨计算规模：:numref:`sec_attention-at-scale` 推导避免物化 $n \times n$ 得分矩阵的分块在线 softmax 核函数（FlashAttention），:numref:`sec_windowed-linear-attention` 考察滑动窗口与线性注意力变体。最后，:numref:`sec_what-attention-computes` 通过残差流、QK/OV 分解与两层归纳头剖析训练后的注意力电路，:numref:`sec_attention-further-reading` 综述相关扩展与原始文献。

<!--en:41cabfbb-->
希望直奔 :numref:`chap_transformers` 的读者只需阅读前四节以及 :numref:`sec_what-attention-computes` 开头的残差流表述；计算成本相关小节可与 :numref:`sec_kv-cache` 及 :numref:`chap_modern_rnn` 结合阅读。

<!--en:bb504911-->
注意力机制：可微的内容检索<br>**查询、键与值 · 缩放点积 · 多头与 GQA · RoPE 与 ALiBi · FlashAttention · 线性注意力 · 电路**

<!--en:359d614e-->
::: {.slide title="从固定状态瓶颈到直接查找"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:451a4c71-->
- **循环瓶颈**：宽度 $d = 768$（GPT-2 small）的模型读取 $n = 1{,}024$ 个词元时，需将 $1{,}024 \times 768 \approx 786{,}000$ 个历史数值压入 $768$ 个浮点数，并经由 $O(n)$ 步梯度链传播。

<!--en:4aaa32a2-->
- **基于内容的检索**：在每个位置保留一份表征，按需检索相关上下文。

<!--en:68e80f47-->
- **可微软查找**：用所存值的 softmax 加权平均取代不连续的数据库匹配，可通过反向传播端到端训练。

<!--en:91807bca-->
::: {.slide title="核心原语：查询、键与值"}

<!--en:053f73b8-->
[核心机制]{.kicker}

<!--en:8abcaa58-->
- **三种不同角色**：每次查找将**查询** $\mathbf{q} \in \mathbb{R}^d$（当前位置所需）与 $m$ 个**键** $\mathbf{k}_i \in \mathbb{R}^d$（各候选位置所提供）逐一比较。

<!--en:79df554e-->
- **凸值混合**：兼容性得分 $a(\mathbf{q}, \mathbf{k}_i)$ 经 softmax 转为非负且和为 $1$ 的权重 $\alpha_i$：
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$$

<!--en:92664e51-->
- **并行多头**：单次查找构成一个注意力**头**；并排运行 $H$ 个头使词元可同时检索多个论元。

<!--en:058f7782-->
![软查找将查询与各键打分并返回值的凸组合。](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}

<!--en:04721d10-->
::: {.slide title="全成对查找带来的三项挑战"}

<!--en:a83731ae-->
[架构权衡]{.kicker}

<!--en:1763c6c1-->
- **1. 顺序盲性**：加权和 $\sum_i \alpha_i \mathbf{v}_i$ 具有置换不变性而忽略词序，需要绝对位置表、**RoPE** 或 **ALiBi**（**§{sec_positional-information}**）。

<!--en:d74f2d0e-->
- **2. 二次方开销**：对 $n$ 个词元两两打分耗费 $\Theta(n^2 d)$ 浮点运算与 $O(n^2)$ 朴素显存（$n=128\text{K}$ 时达 $64\text{ GiB}$），催生 **FlashAttention**（**§{sec_attention-at-scale}**）、局部窗口与**线性注意力**（**§{sec_windowed-linear-attention}**）。

<!--en:022fa63b-->
- **3. 机制不透明性**：注意力权重仅揭示头*看向何处*，而非它通过 **QK/OV 电路**在残差流上计算了*何种函数*（**§{sec_what-attention-computes}**）。

<!--en:0ff6467b-->
::: {.slide title="第 §{num:chap_attention} 章架构与路线图"}

<!--en:99e0030a-->
[本章路线图]{.kicker}

<!--en:c19c3523-->
- **第 1 部分：构建层（§§{sec_queries-keys-values}–§{num:sec_multihead-attention}）**：软键值查找、Nadaraya–Watson 核汇聚、$1/\sqrt{d}$ 缩放点积打分、布尔掩码代数，以及多头与分组查询注意力。

<!--en:6adc4d8f-->
- **第 2 部分：序列顺序（§{sec_positional-information}）**：置换等变性、正弦旋转、**RoPE**、**ALiBi** 与零样本上下文扩展。

<!--en:7bce3df4-->
- **第 3 与第 4 部分：规模与电路（§§{sec_attention-at-scale}–§{num:sec_what-attention-computes}）**：分块在线 softmax（**FlashAttention**）、滑动窗口、线性注意力循环与两层**归纳头**。

<!--en:72b72fbb-->
::: {.slide title="贯穿基准与学习指南"}

<!--en:05adf916-->
[教学主线]{.kicker}

<!--en:5bb5449d-->
每节都在可执行基准上检验论断，并在参考 GPT-2 small 头（$d = 768, H = 12, d_h = 64$）上精确统计浮点运算与字节数：

<!--en:d79273b6-->
| 小节 | 可执行基准 / 模型 | 核心定量结论 |

<!--en:ba5609c8-->
| **§{sec_queries-keys-values}–§{num:sec_attention-scoring-functions}** | Nadaraya–Watson 一维回归；`ToyAligner` 置换任务 | 带宽 $\sigma$ 与 $1/\sqrt{d}$ 充当 softmax 温度，防止梯度饱和 |

<!--en:2e74e22e-->
| **§{sec_multihead-attention}** | “*Alice gave Bob the book*”；高斯**双复制**任务 | 单头相对均方误差 $\ge 1/2$；同等 $4d^2$ 参数下双头达 $\sim 10^{-7}$ |

<!--en:d443cbff-->
| **§{sec_positional-information}** | WikiText-103 字节上的 `TinyCharLM`（$n = 128$ $\to$ $512$） | RoPE 取得最低域内困惑度（$7.3$）；慢频对插值修复 $4\times$ 上下文 |

<!--en:446d11f9-->
| **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** | 分块在线 softmax；高达 $n = 32\text{K}$ 的融合 Flash/FlexAttention | 在线 softmax 将显存从 $O(n^2)$ 降至 $O(n)$；窗口 $w = 128$ 提速 $> 30\times$ |

<!--en:e6b7ec00-->
| **§{sec_what-attention-computes}** | 变周期重复随机模式上的 `TinyCharLM` | 两块学会上下文归纳（$\sim 90\%$ 准确率）；单块停滞在 $\sim 10\%$ |

<!--en:fd9600fe-->
**直通第 §{num:chap_transformers} 章（Transformer）捷径**：阅读 **§{sec_queries-keys-values}–§{num:sec_positional-information}** 及 **§{sec_what-attention-computes}** 的残差流开头；将 **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** 与 KV 缓存及现代循环神经网络对照研读。
