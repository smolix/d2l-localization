<!--en:325423f8-->
# Transformer

<!--en:e785897f-->
:numref:`chap_attention` 构建了多头注意力层、位置编码以及可扩展至长上下文的注意力变体。然而，仅靠注意力本身还只是一个词元混合算子：缺少逐词元非线性变换、残差连接与规范化，单纯堆叠注意力层无法得到可训练的深度网络。本章将注意力组装为完整的 **Transformer** 架构 :cite:`Vaswani.Shazeer.Parmar.ea.2017`，并研究其训练、推理服务与缩放定律。

<!--en:2bb20a08-->
我们从零开始构建并训练因果堆叠。:numref:`sec_transformer-block` 在前置规范化残差流（`RMSNorm` 与 `SwiGLU`）内将多头注意力与逐位置前馈网络配对，阐明为何残差投影缩放（$1/\sqrt{2L}$）与查询–键规范化能跨深度保持信号范数与注意力 logit 有界。:numref:`sec_gpt` 将这些因果块堆叠在词元嵌入与权重绑定语言建模头之间，在 WikiText-103 上训练字节级 GPT 并与参数匹配的循环基线对比，加载预训练 GPT-2 权重（`124M`）检验温度与 top-$k$ 采样，并提炼现代开源权重 LLM 共享的架构方案（:numref:`sec_modern-recipe`）。由于朴素自回归生成每一步都要重算整个前缀，:numref:`sec_kv-cache` 引入键值缓存，在硬件 Roofline 模型上对比计算受限的预填充与访存带宽受限的解码，并沿头数（分组查询与多查询注意力）、通道宽度（低秩键值投影）与序列长度（带注意力汇点的滑动窗口）压缩缓存。

<!--en:77ccb35a-->
并非所有任务都是因果文本生成。:numref:`sec_transformer` 将因果解码器与经掩蔽语言模型训练的双向编码器 :cite:`Devlin.Chang.Lee.ea.2018` 以及通过交叉注意力耦合的序列到序列编码器-解码器（含固定大小潜在瓶颈 :cite:`Jaegle.Gimeno.Brock.ea.2021`）对比。随后，:numref:`sec_vision-transformer` 将不重叠像素图像块投影为词元嵌入，把双向编码器直接应用于图像 :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`，并与参数匹配的 ResNet 对比学得的二维位置结构和数据效率。

<!--en:fe1fa0b4-->
最后，我们转向缩放与条件计算。:numref:`sec_scaling-laws` 统计参数量（$N \approx 12 L d^2$）与训练浮点运算（$C \approx 6 N D$），训练 15 个模型组成的网格，利用已发表的 Chinchilla 幂律拟合 :cite:`kaplan2020scaling,hoffmann2022training` 绘制 IsoFLOP 曲线与算力最优切分，并解释为何全生命周期推理成本推动现代预训练转向远远超出 Chinchilla 词元/参数比的小模型。:numref:`sec_moe` 用一组路由专家替代稠密前馈网络，将存储参数容量与每词元浮点运算解耦 :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017,fedus2022switch`，对比辅助损失负载均衡与无损失路由器偏置控制 :cite:`Wang.Gao.Zeng.ea.2024`；:numref:`sec_transformers-further-reading` 则综述规范化位置、潜在注意力与投机解码等前沿扩展。

<!--en:e6c857bf-->
Transformer：从单个块到前沿架构<br>**残差流 · 前置规范化与 SwiGLU · GPT · KV 缓存与 Roofline · 编码器与 ViT · 缩放定律 · 混合专家**

<!--en:296b0aa1-->
::: {.slide title="为何仅靠注意力还不够"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:8fb6c38e-->
- **缺少逐词元非线性**：没有逐位置前馈网络，堆叠的注意力层无法在每个词元向量内合成层次化非线性特征。

<!--en:5b46cad7-->
- **深度失稳与带宽墙**：深层堆叠需要前置规范化残差流，而自回归生成每步都要从 HBM 流式读取全部 $12 L d^2$ 块权重与 KV 缓存。

<!--en:4068a1dd-->
::: {.slide title="第 §{num:chap_transformers} 章的四大架构支柱"}

<!--en:c7d201c1-->
[架构路线图]{.kicker}

<!--en:253ff008-->
- **1. 构建与训练（§§{sec_transformer-block}–§{num:sec_gpt}）**：前置规范化、`RMSNorm`、`QK-Norm`、$1/\sqrt{2L}$ 缩放、`SwiGLU` 与仅解码器 GPT 预训练。

<!--en:af465b30-->
- **2. 服务与压缩（§{sec_kv-cache}）**：KV 缓存、Roofline 分析、GQA、低秩 MLA 与注意力汇点。

<!--en:a69656bd-->
- **3. 重构与缩放（§§{sec_transformer}–§{num:sec_moe}）**：编码器、交叉注意力、ViT 图像块、Chinchilla 缩放定律与稀疏混合专家（MoE）。

<!--en:bf119ab2-->
::: {.slide title="贯穿第 §{num:chap_transformers} 章的单卡具体基准"}

<!--en:ff9e6bb1-->
[贯穿示例]{.kicker}

<!--en:b30403f7-->
- 本章每项架构机制都在单张 GPU 上几分钟即可训练或剖析的可复现模型上验证：

<!--en:f8ebc089-->
- **端到端验证**：从 32 层初始化审计与字节级 WikiText-103 预训练，到 RTX 4090 Roofline 剖析、15 模型缩放网格与 8 专家 MoE 路由。

<!--en:9913bfa1-->
::: {.slide title="从 2017 年 Transformer 到现代方案"}

<!--en:688e3215-->
[现代方案]{.kicker}

<!--en:aeced3fa-->
- 本章所有模型都是同一个参数化构造函数的实例，其默认配置与前沿开源权重 LLM 一致（`RMSNorm`、`RoPE`、`SwiGLU`、GQA/MLA、MoE）。

<!--en:b3f79a21-->
- **下一节（§{sec_transformer-block} Transformer 块）**：前置规范化位置、`RMSNorm`、`QK-Norm` 与 `SwiGLU` 如何防止词元坍缩并跨深度保持梯度稳定。
