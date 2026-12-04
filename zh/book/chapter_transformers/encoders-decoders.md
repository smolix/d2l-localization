<!--en:d7b95771-->
# 编码器、解码器与交叉注意力

<!--en:f37e8b4d-->
到目前为止，我们构建的每一个 Transformer 堆叠都是**因果解码器**（:numref:`sec_gpt`）：下三角掩码将词元 $i$ 限制为只能关注前缀位置 $j \le i$，从而把一次前向传播转化为 $T$ 个并行的下一词元预测。在逐词元生成时，因果掩码必不可少，因为推理阶段尚未生成未来的词元。然而，当*整个*输入序列已经就绪——例如对文档做检索嵌入、词元分类、为翻译编码源句子，或者编码图像块网格（:numref:`sec_vision-transformer`）——禁止位置 $i$ 读取位置 $j > i$ 会平白丢弃一半周围上下文。

<!--en:6c96e267-->
根据计算开始时哪些词元可用，以及输入和输出是否属于同一序列，同一个 `TransformerBlock`（:numref:`sec_transformer-block`）支持三种经典连线方式（:numref:`fig_three-wirings`）：

<!--en:bff9b4da-->
1. **仅编码器（双向自注意力）**：每个词元关注所有词元（`is_causal=False`），在单次前向传播中计算完整输入序列的上下文感知表示（BERT :cite:`Devlin.Chang.Lee.ea.2018`、RoBERTa :cite:`Liu.Ott.Goyal.ea.2019`、ViT :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`）。

<!--en:cf4590ca-->
2. **仅解码器（因果自注意力）**：每个词元只关注自身及更早位置（`is_causal=True`），在单一均质堆叠中同时完成提示读取与自回归生成（GPT、Llama 3、Qwen3）。

<!--en:5eacca8b-->
3. **编码器-解码器（双向编码器 + 带交叉注意力的因果解码器）**：双向编码器将源序列 $\mathbf{X}_{\textrm{src}}$ 映射为上下文表示 $\mathbf{H}_{\textrm{enc}}$，因果解码器则逐词元生成目标序列 $\mathbf{Y}_{\textrm{tgt}}$，同时通过**交叉注意力**查询 $\mathbf{H}_{\textrm{enc}}$（2017 年原始 Transformer :cite:`Vaswani.Shazeer.Parmar.ea.2017`、T5 :cite:`raffel2020exploring`、Whisper :cite:`radford2023whisper`）。

<!--en:222e20ca-->
## 编码器、解码器与编码器-解码器架构

<!--en:62475b2c-->
![三种连线方式及其注意力模式（查询位置向下，键位置向右；填充格表示该查询可以关注该键）。仅编码器：每个词元关注每个词元。仅解码器：每个词元只关注自身及过去。编码器-解码器：源序列内部双向自注意，而每个目标词元通过交叉注意力（浅色格）关注完整源序列，并对自身过去施加因果注意力。第三幅图隐去了一个结构事实：源行与目标行属于两个独立堆叠，且每个解码器块都读取最后一个编码器块的输出。](../img/mdl-transformers-three-wirings.svg)

<!--en:7f349cdc-->
## 双向上下文与掩蔽词元预测

<!--en:523f954c-->
### 双向编码器

<!--en:07f8da1a-->
从 `d2l.TransformerBlock` 中移除因果掩码，即可将因果堆叠变为**双向 Transformer 编码器**（`TransformerEncoder`），将一批输入词元编号（及可选的填充掩码）映射为形状 $(B, n, d)$ 的上下文表示：

<!--en:9ad2ca11-->
### 掩蔽语言模型（MLM）目标

<!--en:949e9a85-->
为什么双向堆叠不能用 :numref:`sec_gpt` 中的下一词元预测目标来训练？位置 $t$ 的目标是词元 $x_{t+1}$，而该词元正是位置 $t+1$ 处的输入。若没有掩码，单层块就足以让位置 $t$ 关注位置 $t+1$ 并直接读出自己的目标（:numref:`fig_mdl-transformers-leakage`），使下一词元预测退化为平凡的复制操作。

<!--en:c1768a8b-->
![单块中的下一词元预测。无掩码时，位置 3 会关注包括自身目标 $x_4$ 在内的所有输入；加上因果掩码后，它只读取位置 1 至 3。](../img/mdl-transformers-leakage.svg)

<!--en:4d28580d-->
**BERT** :cite:`Devlin.Chang.Lee.ea.2018` 提出的**掩蔽语言模型**（MLM）用完形填空任务替代下一词元预测：随机选取位置子集 $M \subset \{1, \dots, n\}$（通常为 $p = 15\%$ 的词元），在受损输入 $\tilde{\mathbf{x}}$ 中将每个 $x_i$（$i \in M$）替换为专用的 `<mask>` 词元编号，并*仅在被掩蔽的位置* $i \in M$ 上最小化重构原始词元的交叉熵：

<!--en:d0503cbc-->
我们在与 :numref:`sec_gpt` 完全相同的 WikiText-103 字节流上训练一个 4 块字节级 `MaskedLM`（$d = 128, H = 4, L = 4$），将词元编号 `MASK = len(data.vocab)`（$256$）保留给 `<mask>`：

<!--en:d6e9ceb4-->
### 随可用上下文变化的损失

<!--en:df35f2b8-->
在 :numref:`subsec_gpt-rnn-baseline` 中，因果语言模型的逐位置验证损失从左（$t = 0$，1 字节上下文）到右（$t = T - 1$，完整前缀上下文）单调下降。当我们在每个窗口位置 $t \in \{0, \dots, n-1\}$ 上评估双向 `MaskedLM` 的重构损失时，`loss_by_position` 呈什么形状？

<!--en:45be31d4-->
双向编码器走出一条对称的**浴盆（U 形）曲线**：每个内部位置同时享有左右两侧上下文（约 1.5–1.6 奈特/字节），只有在上下文一侧被窗口边界截断的两个边缘（$t \approx 0$ 和 $t \approx n-1$，约 2.4 奈特/字节）处损失才上升。在带掩码的句子上评估 `model`，可以看到右侧上下文如何消除缺失内部字节的歧义：

<!--en:6be38e71-->
## 编码器-解码器中的交叉注意力

<!--en:dcb7753f-->
### 已知对齐的序列到序列任务

<!--en:2fed3239-->
为了在一个干净的序列到序列对齐问题上研究**编码器-解码器**（:numref:`fig_three-wirings` 右图），我们在包含 $V = 16$ 个字母（`a`--`p`）、长度为 $T = 12$ 的字符串反转任务上进行训练：给定源字符串 $\mathbf{x} = (x_1, \dots, x_T)$，解码器接收 $\textrm{dec\_in} = (\texttt{<bos>}, x_T, x_{T-1}, \dots, x_2)$ 并预测反转后的字符串 $\mathbf{y} = (x_T, x_{T-1}, \dots, x_1)$：

<!--en:f7ac59b4-->
### 解码器块与 `EncoderDecoder`

<!--en:d933bcc4-->
`DecoderBlock` 在因果自注意力与 SwiGLU FFN 之间插入一个**交叉注意力**子层（`d2l.MultiHeadAttention`）。在交叉注意力中，**查询来自解码器**（$\mathbf{Q} = \textrm{Norm}(\mathbf{Y})\mathbf{W}_q \in \mathbb{R}^{B \times T_{\textrm{dec}} \times d}$），而**键和值来自编码器顶层**（$\mathbf{K} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_k \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$，$\mathbf{V} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_v \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$）。由于完整的编码源序列 $\mathbf{H}_{\textrm{enc}}$ 在解码开始前就已就绪，交叉注意力**不使用因果掩码**：

<!--en:6f59ba51-->
`EncoderDecoder` 将一个 `TransformerEncoder` 与一叠 `DecoderBlock` 层以及线性输出头配对。注意 `decode(dec_in, enc)` 接收预计算好的编码器输出 `enc`，因此在自回归生成期间，编码器对源序列**只运行一次**，而 `decode` 逐步生成目标词元：

<!--en:8c8eda23-->
### 训练与自回归解码

<!--en:bc142ac2-->
在每批 128 个随机字符串上训练 `EncoderDecoder` 300 步并运行贪婪自回归解码（`reverse`），即可实现近乎完美的整串精确反转：

<!--en:baf87237-->
推理时，`reverse(model, src)` 对源序列编码一次，然后从 `<bos>` 起每步贪婪解码一个目标词元，在 $1{,}000$ 个留出随机字符串上取得近乎完美的整串精确匹配：

<!--en:46139c86-->
### 解读交叉注意力对齐

<!--en:2d8e016e-->
在字符串反转任务中，目标步 $t$ 输出的是源词元 $T - 1 - t$。那么交叉注意力权重矩阵是否必须集中在反对角线 $(t, T - 1 - t)$ 上？让我们将已训练的 1 编码器块 + 1 解码器块 `EncoderDecoder`（`with` 编码器自注意力）与另一个编码器不含任何块、仅含嵌入层的相同模型（`without`，此时编码器位置 $j$ 只能携带源词元 $j$ 的信息）进行对比：

<!--en:194e930b-->
分别以六个独立随机种子运行 `with` 和 `without` 编码器自注意力的模型，并绘制每组中与反对角线对齐程度最低的交叉注意力热力图，对比直接按位置查表与多层路由的区别：

<!--en:2537faaf-->
当编码器没有自注意力（`without`）时，交叉注意力*必须*直接看向反对角线 $(t, T - 1 - t)$ 以取回源词元 $T - 1 - t$。而当编码器包含双向自注意力（`with`）时，编码器各层在交叉注意力读取 $\mathbf{H}_{\textrm{enc}}$ 之前就已经能跨位置路由或重组源信息——这正是一个经典警示 :cite:`Jain.Wallace.2019`：多层网络中的原始注意力权重反映的是层间路由，而非直接的词元到词元归因图。

<!--en:3877c146-->
## 作为接口的交叉注意力：固定大小的潜在瓶颈

<!--en:a503eba4-->
由于交叉注意力只要求查询 $\mathbf{Q} \in \mathbb{R}^{B \times M \times d}$ 与键值 $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{B \times N \times d}$ 共享特征宽度 $d$，它能够将内部处理长度 $M$ 与原始输入长度 $N$ 解耦（:numref:`fig_latent-bottleneck`）。

<!--en:ba788cf6-->
![输入长度为 $N$、包含 $M$ 个可学习潜在向量、宽度为 $d$、含 $L$ 个潜在块的潜在瓶颈。每个潜在向量都读取所有输入（阴影带）；图中完整画出了其中一个潜在向量的读取路径。一次交叉注意力读取的混合开销为 $O(MNd)$；随后每个潜在自注意力层的混合开销为 $O(M^2d)$，整叠合计 $O(LM^2d)$。这些项固定了批量大小、头数和宽度，并省略了投影与 FFN。](../img/mdl-transformers-latent-bottleneck.svg)

<!--en:4a3c302e-->
在 **Perceiver** :cite:`Jaegle.Gimeno.Brock.ea.2021`（以及多模态视觉-语言重采样器 :cite:`alayrac2022flamingo`）中，一组 $M \ll N$ 个可学习潜在查询向量 $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ 以 $O(M N d)$ 次运算对 $N$ 词元输入 $\mathbf{X} \in \mathbb{R}^{B \times N \times d}$ 做交叉注意力，随后由 $L$ 个自注意力块以 $O(L M^2 d)$（而非 $O(L N^2 d)$）次运算处理长度为 $M$ 的紧凑潜在数组：

<!--en:8f2fe29d-->
## 在三种连线方式之间做出选择

<!--en:6c2d164e-->
* **仅编码器**（`is_causal=False`）在单次传播中为每个词元提供完整的双向上下文，因此成为稠密文本嵌入、重排、词元分类以及非自回归视觉骨干（:numref:`sec_vision-transformer`）的标准架构。

<!--en:0c7e1bbf-->
* **仅解码器**（`is_causal=True`）通过下一词元预测对 $100\%$ 的序列词元进行训练（相比 MLM 的 $15\%$），并在单一统一的参数堆叠与 KV 缓存（:numref:`sec_kv-cache`）中同时处理提示与生成续写，因此成为通用语言模型的主导架构。

<!--en:b699e535-->
* **编码器-解码器**（带交叉注意力）在输入与输出具有不同模态或长度时大放异彩——例如 Whisper :cite:`radford2023whisper` 中的语音频谱图转文本，或通过固定大小潜在交叉注意力接口（:numref:`fig_latent-bottleneck`）压缩高分辨率视觉/传感器数组。

<!--en:30ac03ff-->
## 小结

<!--en:aca49938-->
同一个 `TransformerBlock` 可以连线为**双向编码器**（`is_causal=False`）、**因果解码器**（`is_causal=True`）或**带交叉注意力的编码器-解码器**（:numref:`fig_three-wirings`）。由于无掩码自注意力会让每个位置在下一词元预测下直接读取自身目标，双向编码器改用**掩蔽语言模型（MLM）**（:eqref:`eq_mlm`）训练，在窗口上产生对称的 U 形 `loss_by_position` 曲线。在**编码器-解码器**中，每个 `DecoderBlock` 将因果目标自注意力与**交叉注意力**（解码器查询关注编码器键和值）及逐位置 FFN 交替排布，使编码器对源序列只运行一次，而解码器自回归逐步生成。更一般地，配备 $M \ll N$ 个可学习查询向量的交叉注意力（`PerceiverEncoder`）可在 $O(M N d + L M^2 d)$ 时间内将 $N$ 词元输入压缩为 $M$ 词元潜在瓶颈（:numref:`fig_latent-bottleneck`）。

<!--en:2294243a-->
## 练习

<!--en:2415ae1a-->
1. **BERT 的 80 / 10 / 10 掩蔽配方**。`mask_tokens` 将每个选中位置（$15\%$ 的字节）全部替换为 `<mask>`。由于 `<mask>` 在微调或推理时从不出现，:citet:`Devlin.Chang.Lee.ea.2018` 对选中词元以 $80\%$ 概率替换为 `<mask>`、$10\%$ 概率替换为均匀随机词表词元、$10\%$ 概率保持原词元不变。在 `mask_tokens` 中实现这一 80 / 10 / 10 规则，并解释为什么保留 $10\%$ 不变和 $10\%$ 随机替换能迫使编码器在*未掩蔽*词元与 `<mask>` 词元上同样维护准确表示。
   :exlabel:`ex_encdec-masking-recipe`

<!--en:bf5e822e-->
2. **不等长序列到序列批量上的填充掩码**。当一个批量包含长度为 $(s_1, \dots, s_B) \le S$ 的变长源字符串与长度为 $(t_1, \dots, t_B) \le T_{\textrm{dec}}$ 的目标字符串时，需要三个布尔掩码：（a）$(B, 1, S, S)$ 编码器填充掩码，（b）$(B, 1, T_{\textrm{dec}}, T_{\textrm{dec}})$ 解码器因果 + 填充掩码，以及（c）$(B, 1, T_{\textrm{dec}}, S)$ 矩形交叉注意力源填充掩码。编写辅助函数 `make_seq2seq_masks(src_len, tgt_len, S, T_dec)` 构造这三个掩码，并验证在 `EncoderDecoder` 中向 `src` 追加填充词元不会改变非填充解码器对数几率。
   :exlabel:`ex_encdec-padding`

<!--en:546c2212-->
3. **改变 MLM 掩蔽比例 $p$**。在掩蔽比例 $p \in \{0.05, 0.15, 0.30, 0.50\}$ 下将 `MaskedLM` 训练 2,000 步，并在同一个 $p = 0.15$ 的验证集 `masked.val_dataloader()` 上评估全部四个模型。$p$ 如何在每批监督梯度信号的数量与每个掩码周围可用未受损上下文的多少之间权衡？

<!--en:694750dc-->
4. **因果与双向模型中时间的正向与反向**。因果语言模型按从左到右（$x_1 \to x_n$）处理文本。反转 `WikiText103` 中的每个字节窗口，使因果模型按从右到左（$x_n \to x_1$）预测，训练 1,000 步，并将其平均每字节验证损失和 `loss_by_position` 曲线与从左到右因果模型及双向 `MaskedLM` 对比。为什么总联合对数似然 $\sum_{t=1}^n \log P(x_t \mid \textrm{past})$ 在理论上对时间反转不变？双向模型相对于两个单向模型的优势又来自何处？
   :exlabel:`ex_encdec-times-arrow`

<!--en:3b90a346-->
5. **基于内容寻址对比基于位置寻址的交叉注意力对齐**。在我们的字符串反转实验中，随机字符串中的字母可以重复，因此需要位置信息来区分重复字母。修改 `sample_batch`，使每个长度为 12 的字符串都是 12 个*互异*字母的随机排列，并在移除编码器前向传播中的位置项后训练 `EncoderDecoder`。为什么即使全部 12 个字母互异，无位置嵌入的 1 层编码器在字符串反转上仍然失败，而排序任务（按字母表顺序 `a..p` 输出输入字母）在没有任何编码器位置嵌入的情况下却能成功？
   :exlabel:`ex_encdec-depth-heads`

<!--en:a50359ab-->
6. **用 Perceiver IO 完成序列到序列反转**。Perceiver IO :cite:`Jaegle.Borgeaud.Alayrac.ea.2022` 将 `PerceiverEncoder`（$M$ 个可学习潜在查询关注 $N$ 词元输入）与一个交叉注意力**解码器**配对，其中 $N_{\textrm{out}}$ 个目标位置嵌入 $\mathbf{Q}_{\textrm{out}} \in \mathbb{R}^{N_{\textrm{out}} \times d}$ 对 $M$ 个潜在向量 $\mathbf{Z}^{(L)} \in \mathbb{R}^{B \times M \times d}$ 做交叉注意力。构建一个 `PerceiverAutoencoder`，将 12 字母字符串编码为 $M \in \{2, 4, 8, 12\}$ 个潜在向量（$d = 128$），并在单次并行交叉注意力读出中解码出反转字符串。反转准确率如何随瓶颈大小 $M$ 变化？
   :exlabel:`ex_encdec-perceiver-reversal`

<!--en:34839f7f-->
[讨论](https://d2l.discourse.group/t/36777)

<!--en:6048b93f-->
双向编码器、编码器-解码器与交叉注意力<br>**三种块连线 · 掩蔽语言模型 · 序列到序列交叉注意力 · Perceiver 潜在瓶颈**

<!--en:8cdd20b6-->
::: {.slide title="为何在已知完整输入时因果掩码会造成损失"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:4999b5af-->
- **完形消歧**：在 `Homarus gammarus, known as _he European lobster` 中，左侧前缀 `known as ` 允许数百种补全，而右侧上下文 `he European` 几乎唯一锁定缺失字节为 `t`（$96\text{--}97\%$ 概率）。

<!--en:37481860-->
- **双侧上下文增益**：在 WikiText-103 字节窗口上，重构被掩蔽字节的损失从单侧窗口边界处的 **$\sim 2.4\text{ nats}$** 降至双侧内部的 **$\approx 1.55\text{ nats}$**。

<!--en:9dbc3829-->
::: {.slide title="同一种 Transformer 块，三种经典连线"}

<!--en:161e9166-->
[架构分类]{.kicker}

<!--en:e2a20ee6-->
- **1. 仅编码器（`is_causal=False`）**：每个词元在单次双向传播中跨全部 $L$ 层关注所有词元（BERT、RoBERTa、ViT）。

<!--en:38126379-->
- **2. 仅解码器（`is_causal=True`）**：每个词元只关注 $j \le i$，在单一均质堆叠中完成提示读取与生成（GPT、Llama 3、Qwen3）。

<!--en:afac055b-->
- **3. 编码器-解码器**：双向编码器将源映射为 $\mathbf{X}_{\text{src}} \to \mathbf{H}_{\text{enc}}$，因果解码器通过**交叉注意力**读取 $\mathbf{H}_{\text{enc}}$ 并生成 $\mathbf{Y}_{\text{tgt}}$（2017 Transformer、T5、Whisper）。

<!--en:e4c10e20-->
::: {.slide title="去掉因果掩码即得双向编码器" only="pytorch"}

<!--en:0cc5f3e5-->
[编码器实现]{.kicker}

<!--en:5f2336b2-->
从 `d2l.TransformerBlock` 中去掉三角掩码即可把因果堆叠变为 `TransformerEncoder`，将 $(B, n)$ 批词元编号映射为 $\mathbb{R}^{B \times n \times d}$ 中的双向上下文表示：

<!--en:97508c8c-->
每个输出向量 $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ 从位置 $i$ 的视角汇总整个序列；跨位置汇聚（均值汇聚或读取索引 0）即可为每篇文档生成单一固定宽度嵌入。

<!--en:0f63717e-->
::: {.slide title="去掉因果掩码即得双向编码器" only="jax"}

<!--en:0cc5f3e5-2-->
[编码器实现]{.kicker}

<!--en:5f2336b2-2-->
从 `d2l.TransformerBlock` 中去掉三角掩码即可把因果堆叠变为 `TransformerEncoder`，将 $(B, n)$ 批词元编号映射为 $\mathbb{R}^{B \times n \times d}$ 中的双向上下文表示：

<!--en:97508c8c-2-->
每个输出向量 $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ 从位置 $i$ 的视角汇总整个序列；跨位置汇聚（均值汇聚或读取索引 0）即可为每篇文档生成单一固定宽度嵌入。

<!--en:caa34b13-->
::: {.slide title="陷阱：为何编码器不能用下一词元损失训练"}

<!--en:121d0f94-->
[信息泄漏隐患]{.kicker}

<!--en:1c3bfe33-->
- **第 1 层直接泄漏**：查询 $t$ 直接关注键 $t+1$，将目标嵌入 $\mathbf{e}_{x_{t+1}}$ 复制到 $\mathbf{h}_t^{(1)}$。

<!--en:d918912f-->
- **第 2 层多跳泄漏**：即便屏蔽 $(t, t+1)$，第 2 层的查询 $t$ 也会关注位置 $t+2$（或 $t-1$），而它们在第 1 层已经读到了 $x_{t+1}$。

<!--en:ba91b82b-->
- **准则**：所有目标词元 $x_i$（$i \in \mathcal{M}$）必须在进入第 1 层前于输入中替换为 `<mask>`。

<!--en:938f758a-->
::: {.slide title="掩蔽语言模型（MLM）"}

<!--en:270c247e-->
[双向预训练]{.kicker}

<!--en:ad1ada60-->
**BERT**（Devlin 等，2018）提出的**掩蔽语言模型**以概率 $p = 0.15$ 随机采样位置子集 $\mathcal{M} \subset \{1, \dots, n\}$，在 $\tilde{\mathbf{x}}$ 中将每个 $x_i$（$i \in \mathcal{M}$）替换为专用 `<mask>` 词元编号，并*仅*在被掩蔽子集 $\mathcal{M}$ 上计算交叉熵：

<!--en:89fea7c4-->
- **标签掩码（`-100`）**：未被掩蔽的位置（$i \notin \mathcal{M}$，占 $85\%$ 词元）赋予目标标签 `-100`，使其提供上下文而不在损失中引入平凡复制项。

<!--en:8d8f3462-->
- **样本效率权衡**：每个训练窗口仅监督 $15\%$ 的词元（$64$ 字节中约 $10$ 字节），而因果 GPT 监督 $100\%$ 的词元。

<!--en:ac3a6af9-->
::: {.slide title="跨窗口位置的 U 形损失曲线"}

<!--en:68ad9631-->
[双侧上下文的价值]{.kicker}

<!--en:0eebc105-->
在窗口位置 $t \in \{0, \dots, 63\}$ 上评估已训练的 4 块字节级 `MaskedLM`，所得曲线与因果模型的单调下降曲线形成鲜明对比：

<!--en:0b203097-->
- **对称浴盆（U 形）轮廓**：内部位置（$t \in [16, 47]$）享有左右双侧上下文，平均损失平坦保持在 **$\approx 1.55\text{ nats/byte}$**（精确字节准确率 $\approx 53\%$）。

<!--en:f174e77c-->
- **$t = 0$ 与 $t = 63$ 处的边缘惩罚**：在一侧上下文被截断的两个窗口边界处，损失跳升至 **$2.36\text{--}2.44\text{ nats/byte}$**——量化了拥有第二侧上下文带来的 $\sim 0.85\text{-nat}$ 优势。

<!--en:3426b424-->
::: {.slide title="右侧上下文如何消除空缺歧义"}

<!--en:4c18e4bc-->
[定性探查]{.kicker}

<!--en:c0941cc5-->
- 逐一掩蔽 `'Homarus gammarus , known as the European lobster'` 中的单个字节，可以看到双向注意力如何融合左右拼写约束：

<!--en:44b657f1-->
- 在位置 28（`known as _he European`），编码器对 `'t'` 给出 $96\text{--}97\%$ 的概率；在位置 22（`kno_n as`），对 `'w'` 给出 $47\text{--}66\%$ 的概率。

<!--en:2fbf75f5-->
::: {.slide title="右侧上下文如何消除空缺歧义（续）"}

<!--en:4c18e4bc-2-->
[定性探查]{.kicker}

<!--en:e74d86d3-->
探针每次掩蔽一个字节，并打印编码器的前三个最高概率猜测：

<!--en:d1b9c804-->
::: {.slide title="序列到序列对齐：字符串反转"}

<!--en:c119ee6c-->
[编码器-解码器基准]{.kicker}

<!--en:943ce95e-->
- **强制教学解码器输入（`dec_in`）**：在前端加上 `<bos>`（`id = 16`）并将反转目标右移一位：`dec_in` $= (\texttt{<bos>}, x_T, \dots, x_2)$ 预测 `tgt` $= (x_T, \dots, x_1)$。

<!--en:b08140a8-->
- **精确真实对齐**：要输出目标位置 $t$，解码器必须沿**反对角线** $(t, T - 1 - t)$ 取回位置 $T - 1 - t$ 处的源词元（即 $x_{T - t}$）。

<!--en:a3291564-->
::: {.slide title="序列到序列对齐：字符串反转（续）"}

<!--en:c119ee6c-2-->
[编码器-解码器基准]{.kicker}

<!--en:954cf6d9-->
采样一个批量会构造源序列、其反转作为目标以及移位后的解码器输入：

<!--en:7733238a-->
::: {.slide title="解码器块：加入交叉注意力子层"}

<!--en:f48e9797-->
[解码器块剖析]{.kicker}

<!--en:3d11f1ea-->
- 给定编码源 $\mathbf{H}_{\text{enc}} \in \mathbb{R}^{B \times T_{\text{src}} \times d}$，每个 `DecoderBlock` 在目标流 $\mathbf{X} \in \mathbb{R}^{B \times T_{\text{dec}} \times d}$ 上包含**三个**前置规范化残差子层：
  $$\mathbf{U} = \mathbf{X} + \mathrm{SelfAttn}_{\mathrm{causal}}(\mathrm{Norm}_1(\mathbf{X}))$$
  $$\mathbf{V} = \mathbf{U} + \mathrm{CrossAttn}(\mathrm{Norm}_2(\mathbf{U}), \mathbf{H}_{\mathrm{enc}}, \mathbf{H}_{\mathrm{enc}})$$
  $$\mathbf{Y} = \mathbf{V} + \mathrm{FFN}(\mathrm{Norm}_3(\mathbf{V}))$$

<!--en:d1eac44d-->
::: {.slide title="用代码实现 DecoderBlock" only="pytorch"}

<!--en:ce0f4436-->
[实现]{.kicker}

<!--en:89cbcf40-->
注意 `self_attention` 对目标前缀施加因果掩码，而 `cross_attention` 关注整个编码源 `enc`（仅使用可选的源填充 `cross_mask`）：

<!--en:801e2e2d-->
在自回归推理期间，`enc = self.encoder(src)` 及其交叉注意力键值投影仅依赖于源序列，因此**每个提示只需计算一次**并缓存（为简洁起见，我们的 `reverse` 每步会重算投影，仅编码器只运行一次）。

<!--en:cbcbbb49-->
::: {.slide title="用代码实现 DecoderBlock" only="jax"}

<!--en:ce0f4436-2-->
[实现]{.kicker}

<!--en:89cbcf40-2-->
注意 `self_attention` 对目标前缀施加因果掩码，而 `cross_attention` 关注整个编码源 `enc`（仅使用可选的源填充 `cross_mask`）：

<!--en:801e2e2d-2-->
在自回归推理期间，`enc = self.encoder(src)` 及其交叉注意力键值投影仅依赖于源序列，因此**每个提示只需计算一次**并缓存（为简洁起见，我们的 `reverse` 每步会重算投影，仅编码器只运行一次）。

<!--en:c4cc0fbc-->
::: {.slide title="字符串反转上的训练与贪婪解码"}

<!--en:7c2cac5e-->
[端到端序列到序列]{.kicker}

<!--en:01bb59df-->
在每批 $128$ 个全新随机字符串上训练 1 块 `EncoderDecoder`，交叉熵在 $300$ 步内从 $\ln 16 \approx 2.77\text{ nats}$ 降至 $0.002\text{ nats}$，在 $1{,}000$ 个未见测试字符串上达到 $100\%$ 整串精确匹配：

<!--en:0b5b3852-->
::: {.slide title="跨三个注意力层组合掩码"}

<!--en:1c82926c-->
[掩码规则]{.kicker}

<!--en:ba807f98-->
- **1. 编码器自注意力 $(S \times S)$**：源填充掩码（$j < s_b$）。

<!--en:ca4a7f7f-->
- **2. 解码器自注意力 $(T_{\text{dec}} \times T_{\text{dec}})$**：因果下三角 $\land$ 目标填充掩码。

<!--en:88ab4966-->
- **3. 交叉注意力 $(T_{\text{dec}} \times S)$**：**仅**源填充掩码——切勿对交叉注意力施加因果掩码，因为目标词元 $t = 0$ 必须立即读取源词元 $S - 1$。

<!--en:47901212-->
::: {.slide title="陷阱：交叉注意力权重代表归因吗？"}

<!--en:9b60c60d-->
[可解释性陷阱]{.kicker}

<!--en:1168a659-->
- **无编码器自注意力（`without`，右热力图）**：编码器槽位 $j$ 仅包含词元 $x_j$，因此交叉注意力被迫落在精确反对角线 $(t, T-1-t)$ 上（$100\%$ 的行）。

<!--en:8289abf2-->
- **有编码器自注意力（`with`，左热力图）**：两个模型都达到 $99.9\text{--}100\%$ 的反转准确率，但交叉注意力与反对角线对齐的行可低至 $15\%\text{--}17\%$，因为编码器自注意力层已能跨位置置换或折叠词元信息。

<!--en:8baa5017-->
::: {.slide title="作为固定大小潜在瓶颈的交叉注意力"}

<!--en:05922e76-->
[Perceiver 架构]{.kicker}

<!--en:44e68c32-->
- **将计算量与输入长度 $N$ 解耦**：在 `CrossAttn` 中，输出序列长度等于**查询数 $M$**，而非**键值数 $N$**。

<!--en:15e90338-->
- **Perceiver（Jaegle 等，2021）**：用 $M \ll N$ 个可学习潜在查询向量 $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ 以 **$O(M N d)$** 时间对 $N$ 词元输入做交叉注意力，随后在短潜在数组上运行 $L$ 个自注意力块（时间 **$O(L M^2 d)$**），消除了 $O(L N^2 d)$ 瓶颈。

<!--en:ffd2b380-->
::: {.slide title="十行代码实现 PerceiverEncoder" only="pytorch"}

<!--en:cdeef85c-->
[潜在瓶颈代码]{.kicker}

<!--en:c99ec4e2-->
::: {.slide title="十行代码实现 PerceiverEncoder" only="jax"}

<!--en:cdeef85c-2-->
[潜在瓶颈代码]{.kicker}

<!--en:9290867c-->
::: {.slide title="现代系统中三种连线方式的选择"}

<!--en:79da16e4-->
[架构选型指南]{.kicker}

<!--en:1208c7fa-->
- **仅编码器**：单次并行传播获取完整双侧上下文（嵌入、重排器、ViT）。

<!--en:57efd542-->
- **仅解码器**：单次传播对 $100\%$ 词元计分，统一堆叠与 KV 缓存（通用 LLM、代码、对话）。

<!--en:7a411dc2-->
- **编码器-解码器**：对长源信号编码一次，再通过交叉注意力解码紧凑目标（Whisper 语音转文本、Perceiver 重采样器）。

<!--en:089fe715-->
::: {.slide title="概念检验：掩码、复杂度与连线选择"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:6d48d68f-->
思考以下三道架构问题：

<!--en:64f43024-->
1. **Perceiver 分数对数量**：假设一段音频或图像数组有 $N = 8{,}192$ 个词元，`PerceiverEncoder` 使用 $M = 64$ 个可学习潜在向量与 $L = 6$ 个潜在自注意力块。比较 Perceiver 与 6 层全自注意力编码器的每头注意力分数对数量。

<!--en:2c2052fc-->
2. **交叉注意力缓存**：从长度为 $T_{\text{src}} = 1{,}000$ 的编码源序列自回归解码 $T_{\text{dec}} = 100$ 个目标词元时，交叉注意力的键和值投影 $\mathbf{H}_{\text{enc}}\mathbf{W}_k, \mathbf{H}_{\text{enc}}\mathbf{W}_v$ 需要计算几次？

<!--en:8ef5f784-->
3. **架构选择**：你需要将 $50\text{ million}$ 条商品描述嵌入为 $768$ 维向量用于最近邻检索。应选择哪种连线方式？为什么？

<!--en:557b98b6-->
**答案**：

<!--en:2fc3049d-->
1. **全编码器**：$6 \times 8192^2 \approx \mathbf{4.03 \times 10^8}$ 分数对/头。**Perceiver**：$64 \times 8192 + 6 \times 64^2 = 524{,}288 + 24{,}576 \approx \mathbf{5.49 \times 10^5}$ 分数对/头（**减少 $734\times$**）。

<!--en:8dadebd0-->
2. 若在编码器结束后立即缓存，则只需计算**一次**，因为生成目标词元时 $\mathbf{H}_{\text{enc}}$ 不会变化（像 `reverse` 这样的朴素循环则会每步重算）。

<!--en:cad42121-->
3. **仅编码器**：每个词元都能利用完整的双向上下文，且每条描述只需单次并行前向传播即可完成嵌入，无需自回归解码循环。

<!--en:80e112eb-->
::: {.slide title="小结：编码器、解码器与交叉注意力"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:d63ef6ea-->
- **双向编码器 + MLM**：无掩码自注意力读取完整左右上下文；将 $15\%$ 词元替换为 `<mask>` 以防目标泄漏。

<!--en:5ec3ebfa-->
- **交叉注意力**：连接独立的源堆叠与目标堆叠（$\mathbf{Q}$ 来自目标，$\mathbf{K}, \mathbf{V}$ 来自 $\mathbf{H}_{\text{enc}}$）。

<!--en:7a591657-->
- **Perceiver 潜在瓶颈**：$M \ll N$ 个可学习查询将注意力开销从 $O(L N^2 d)$ 降至 $O(M N d + L M^2 d)$。
