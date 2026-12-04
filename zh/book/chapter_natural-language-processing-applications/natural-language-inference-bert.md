<!--en:19f7e0e7-->
# 自然语言推断：微调 BERT

<!--en:6d65ba27-->
在本章的前面几节中，我们已经为 SNLI 数据集（:numref:`sec_natural-language-inference-and-dataset`）上的自然语言推断任务设计了一个基于注意力的结构（:numref:`sec_natural-language-inference-attention`）。现在，我们通过微调 BERT 来重新审视这项任务。正如在 :numref:`sec_finetuning-bert` 中讨论的那样，自然语言推断是一个序列级别的文本对分类问题，而微调 BERT 只需要一个额外的基于多层感知机的架构，如 :numref:`fig_nlp-map-nli-bert` 中所示。

<!--en:97685ea2-->
![将预训练 BERT 提供给基于多层感知机的自然语言推断架构](../img/nlp-map-nli-bert.svg)

<!--en:16e5c713-->
本节将下载一个预训练好的小版本的 BERT，然后对其进行微调，以便在 SNLI 数据集上进行自然语言推断。

<!--en:de28565f-->
## 加载预训练 BERT

<!--en:26ab05de-->
我们已经在 :numref:`sec_bert-dataset` 和 :numref:`sec_bert-pretraining` 中的 WikiText-2 数据集上预训练 BERT（注意，原始的 BERT 模型是在更大的语料库上预训练的）。正如在 :numref:`sec_bert-pretraining` 中所讨论的，原始的 BERT 模型有数以亿计的参数。在下面，我们提供了两个版本的预训练的 BERT：“bert.base”与原始的 BERT 基础模型一样大，需要大量的计算资源才能进行微调，而“bert.small”是一个小版本，以便于演示。

<!--en:02d5fdb9-->
两个预训练 BERT 模型均包含一个定义词表的“vocab.json”文件和一个存放预训练参数的“pretrained.params”文件。下面实现 `load_pretrained_model` 函数加载预训练 BERT 参数。

<!--en:be753388-->
为了便于在大多数机器上演示，我们将在本节中加载和微调经过预训练 BERT 的小版本（“bert.small”）。在练习中，我们将展示如何微调大得多的“bert.base”以显著提高测试精度。

<!--en:6eed3726-->
## 微调 BERT 的数据集

<!--en:bfc90c67-->
对于 SNLI 数据集的下游任务自然语言推断，我们定义了一个定制的数据集类 `SNLIBERTDataset`。在每个样本中，前提和假设形成一对文本序列，并被打包成一个 BERT 输入序列，如 :numref:`fig_bert-two-seqs` 所示。回想 :numref:`subsec_bert_input_rep`，片段索引用于区分 BERT 输入序列中的前提和假设。利用预定义的 BERT 输入序列的最大长度（`max_len`），持续移除输入文本对中较长文本的最后一个标记，直到满足 `max_len`。为了加速生成用于微调 BERT 的 SNLI 数据集，我们使用 4 个工作进程并行生成训练或测试样本。

<!--en:ce388fb3-->
下载完 SNLI 数据集后，通过实例化 `SNLIBERTDataset` 类生成训练样本与测试样本，并在自然语言推断的训练和测试过程中按小批量读取。

<!--en:bc61b1e2-->
## 微调 BERT

<!--en:a90c5fbe-->
如 :numref:`fig_bert-two-seqs` 所示，针对自然语言推断微调 BERT 只需额外接入一个由两层全连接层组成的多层感知机（见下方 `BERTClassifier` 类中的 `self.hidden` 与 `self.output`——在 TensorFlow 标签页中命名为 `self.output_layer` 以免与 Keras 预留属性 `output` 冲突）。该多层感知机将同时编码了前提与假设信息的特殊词元“&lt;cls&gt;”的 BERT 表示映射为自然语言推断的三个输出：蕴涵、矛盾和中性。

<!--en:57a1dfcf-->
在下面的代码中，我们将预训练 BERT 模型 `bert` 传入面向下游任务的 `BERTClassifier` 实例 `net`。按照 BERT 微调的常规做法，只有额外多层感知机输出层（`net.output`，在 TensorFlow 标签页中为 `net.output_layer`）的参数从零开始学习，而预训练 BERT 编码器（`net.encoder`）及额外多层感知机隐藏层（`net.hidden`）的全部参数均在已有权重基础上微调。

<!--en:3be1c253-->
回顾 :numref:`sec_bert`：`MaskLM` 类和 `NextSentencePred` 类各自使用的多层感知机都含有可学习参数，它们属于预训练 BERT 模型 `bert` 参数的一部分，从而也包含在 `net` 的参数集合中。然而这两组参数仅在预训练阶段用于计算掩蔽语言模型损失和下一句预测损失，与下游微调任务无关；因此在微调 BERT 时，`MaskLM` 和 `NextSentencePred` 内多层感知机的参数不会得到更新，其梯度会保持陈旧（stale）状态。

<!--en:74bcfc45-->
为允许存在陈旧梯度的参数，我们在 `d2l.train_batch_ch13` 的 `step` 调用中设置了 `ignore_stale_grad=True`，并用该函数在 SNLI 训练集（`train_iter`）和测试集（`test_iter`）上训练和评估模型 `net`。受限于演示算力，此处的训练与测试准确率仍有进一步提升空间，相关探索留作课后练习。

<!--en:30ac03ff-->
## 小结

<!--en:0e11a2d6-->
* 我们可以针对下游应用对预训练的 BERT 模型进行微调，例如在 SNLI 数据集上进行自然语言推断。

<!--en:c9a20c4e-->
* 在微调过程中，BERT 模型成为下游应用模型的一部分。仅与预训练损失相关的参数在微调期间不会更新。

<!--en:2294243a-->
## 练习

<!--en:b21cbbe7-->
1. 将 BERT 编码器 `bert.encoder` 的参数量写成词表大小 $V$、隐藏维度 $h$、前馈网络宽度 $f$、编码器块数 $L$ 以及最大序列长度 $T$（`max_len`）的函数：依次计入词元嵌入、片段嵌入、位置嵌入，以及每个编码器块中带偏置的四个注意力投影层、两个层规范化层和逐位前馈网络。取 $V$ 等于 `len(vocab)` 对 `bert.small` 计算该公式，并与编码器各参数张量元素个数之和对比；分别对 `bert.small` 以及同词表下 $h = 768$、$f = 3072$、$L = 12$ 的模型计算词元嵌入占编码器总参数量的比例。

<!--en:880c837a-->
1. 如果计算资源允许，尝试微调一个规模与原始 BERT base 相当的更大预训练 BERT 模型：将 `load_pretrained_model` 中的参数“bert.small”替换为“bert.base”，并将 `num_hiddens=256`、`ffn_num_hiddens=512`、`num_heads=4` 和 `num_blks=2` 分别增至 768、3072、12 和 12。通过增加微调轮数（并适当调优其他超参数），能否获得高于 0.86 的测试准确率？

<!--en:6056404c-->
1. 如何根据一对序列的长度比值截断它们？将此对截断方法与 `SNLIBERTDataset` 类中使用的方法进行比较。它们的利弊是什么？

<!--en:23d67db3-->
1. 统计 `train_set` 中 `valid_lens` 的分布，汇报当 `max_len = 128` 时一个小批量中填充词元位置的占比，以及改取 `max_len = 64` 时会被额外截断的训练句对数量。假设注意力打分与加权求和的开销关于序列长度呈二次增长，而线性投影与逐位前馈网络的开销关于序列长度呈线性增长，先预测将 `max_len` 减半可为单个编码器块带来的加速比，再实测两种设置下每秒处理的样本数，并解释为什么对任何未被截断的句对而言，将 `max_len` 减半完全不会改变其预测结果。

<!--en:63ffc5d5-->
1. 在仅包含假设句的输入上微调 `BERTClassifier`：修改 `SNLIBERTDataset`，使每条输入仅由“&lt;cls&gt;”、假设句词元与“&lt;sep&gt;”组成，并保持本节超参数不变。将其测试准确率与 1/3 的均匀随机猜测准确率以及同时读取两句话的完整模型准确率并列汇报，说明这一结果对于“能否直接把完整模型准确率解读为跨句逻辑推断能力”有何启示。

<!--en:6e244282-->
[讨论](https://d2l.discourse.group/t/397)

<!--en:5b317990-->
[讨论](https://d2l.discourse.group/t/1526)

<!--en:5b317990-2-->
[讨论](https://d2l.discourse.group/t/1526)

<!--en:5b317990-3-->
[讨论](https://d2l.discourse.group/t/1526)

<!--en:3d4f5684-->
::: {.slide title="使用 BERT 进行自然语言推断"}

<!--en:581c8ee4-->
预训练 BERT 开箱即可在 NLI 上逼近前沿水平，核心做法极为简洁：输入 `<cls> premise <sep> hypothesis <sep>`，并在 `<cls>` 词元表示上接一个三分类头。

<!--en:48f7e4a3-->
这正是 BERT 具里程碑意义的缩影：任意句对分类任务都简化为在预训练编码器之上编写寥寥数行微调代码。

<!--en:d602c25b-->
::: {.slide title="总体流程"}

<!--en:430ad320-->
![BERT 编码器 + 建立在 `<cls>` 上的轻量 MLP 分类头。](../img/nlp-map-nli-bert.svg){width=82%}

<!--en:c01c4150-->
::: {.slide title="环境准备"}

<!--en:bba19c18-->
::: {.slide title="加载预训练 BERT"}

<!--en:f8255a44-->
加载小型预训练 BERT（既可以是上一章自行预训练的模型，也可以是下载的检查点）。各框架底层的权重转换细节属于工程适配，这里聚焦核心加载步骤：

<!--en:ddcf252b-->
- 注册检查点下载地址与校验和；

<!--en:a0b2933c-->
- 加载词表；

<!--en:f4b118ff-->
- 实例化相同配置的 BERT 架构；

<!--en:b390af18-->
- 将预训练权重载入编码器。

<!--en:c3c39f7f-->
::: {.slide title="实例化预训练 BERT"}

<!--en:66b0843a-->
加载好的编码器返回每个词元的上下文表示与 `<cls>` 聚合表示；微调直接复用该主干，仅需附加一个小型任务头。

<!--en:106bf81c-->
::: {.slide title="句对编码"}

<!--en:797bcd71-->
将每对（前提，假设）编码为标准 BERT 输入格式：`<cls> + premise + <sep> + hypothesis + <sep>`，并用片段 ID 区分前后两句：

<!--en:7efb0bc5-->
::: {.slide title="分类预测头"}

<!--en:98b1fe37-->
作用在 `<cls>` 表示上的小型 MLP——输出 3 类（蕴涵、矛盾、中性），编码器权重随下游损失端到端联合微调：

<!--en:49a9ce65-->
::: {.slide title="微调"}

<!--en:f354aa33-->
标准交叉熵 + 小学习率 Adam（此处取 $10^{-4}$）。模型已具备通用语言知识，只需寥寥数轮即可适配具体任务；由于分类头容易过拟合 SNLI 的标注捷径，应以验证集准确率为核心监控指标：

<!--en:973ac61d-->
::: {.slide title="小结"}

<!--en:c77f736f-->
- 句对分类 = 编码 `<cls> A <sep> B <sep>`，并对 `<cls>` 表示做分类。

<!--en:d683717e-->
- 同一范式通用于自然语言推断、释义识别、语义相似度等众多任务。

<!--en:94c81d59-->
- 典型微调超参数：批量大小 32、学习率约 2e-5、训练 2–4 轮，快速经济且易于复现。

<!--en:fef878df-->
- 终结了 2018 年之前针对单一任务定制繁复架构的时代：预训练编码器微调成为统一标准。
