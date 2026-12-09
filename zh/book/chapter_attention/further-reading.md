<!--en:7902ddfd-->
# 延伸阅读

<!--en:7ca3a29b-->
前面各节为注意力层的每个组件建立了一种代表性设计：softmax 查找（:numref:`sec_queries-keys-values`）、缩放点积评分与掩码（:numref:`sec_attention-scoring-functions`）、多头与分组查询自注意力（:numref:`sec_multihead-attention`）、位置编码（:numref:`sec_positional-information`）、分块在线 softmax（:numref:`sec_attention-at-scale`）、滑动窗口与线性注意力（:numref:`sec_windowed-linear-attention`），以及机制回路（:numref:`sec_what-attention-computes`）。本节综述密切相关的变体、现代开源权重模型中的架构精进与原始文献。

<!--en:f9243964-->
## 查找及其规范化

<!--en:eacf96f0-->
### 作为联想记忆的注意力

<!--en:7ac2ec98-->
:citet:`Ramsauer.Schafl.Lehner.ea.2021` 将 softmax 注意力与经典联想记忆联系起来，证明一步 softmax 注意力对应连续*现代 Hopfield 网络*的一次更新，其存储模式正是键/值各行。逆温度（核回归中的 $1/\sigma^2$、点积注意力中的 $1/\sqrt{d}$）决定不动点是单个存储模式（高逆温度）还是多个模式的亚稳态平均（低逆温度）。借由这一视角，他们观察到 BERT 等预训练编码器的浅层主要工作在宽平均区间，而深层则工作在锐检索区间。自适应核带宽 :cite:`Silverman86` 对应依赖查询或头的 softmax 温度。

<!--en:43012c03-->
### 单调对齐

<!--en:f1a68df5-->
在 :citet:`Bahdanau.Cho.Bengio.2014` 为机器翻译提出无约束的基于内容对齐之前一年，:citet:`Graves.2013` 就为手写体合成引入了可微*单调*基于位置的注意力机制，用一组均值位置随每一笔画单调前进的高斯窗口混合来参数化注意力——这一归纳偏置适合语音与手写体（:cite:`rabiner1993fundamentals`），但对翻译中的词序倒置过于受限（:numref:`subsec_learned-alignment`）。

<!--en:eeca9527-->
### 无需和为一的权重

<!--en:2a2284eb-->
由于 softmax 每一行之和必须为一，没有相关键的查询往往会把概率质量倾倒在起始词元上——即 :numref:`subsec_cross-attention-alignment` 与 :numref:`sec_what-attention-computes` 中的*注意力汇点*（另见 :numref:`subsec_kv-cache-sinks`）。:citet:`Sun.Chen.Kolter.ea.2024` 将注意力汇点与残差流中充当隐式偏置项的超大离群激活联系起来，而 :citet:`Barbero.Arroyo.Gu.ea.2025` 则论证注意力汇点通过提供空操作目标，防止深层长上下文 Transformer 发生表示坍缩。

<!--en:ce9a76df-->
近年多项设计放宽了和为一约束，使注意力头无需借用输入词元汇即可空转：

<!--en:09c2859d-->
* **Sigmoid 注意力** :cite:`Ramapuram.Danieli.Dhekane.ea.2025` 用平移 $-\log n$ 的按元素 logistic sigmoid 取代逐行 softmax，将权重初始化在 $1/(n + 1)$ 附近。

<!--en:749a28e7-->
* **门控注意力** :cite:`Qiu.Wang.Zheng.ea.2025`（用于 Qwen3-Next :cite:`Qwen.Team.2025`）将每个头的 softmax 输出乘以依赖输入的 sigmoid 门控。

<!--en:20df9920-->
* **可学习汇点 logit**（用于 `gpt-oss` :cite:`OpenAI.2025`）在 softmax 分母中追加一个不关联值向量的可训练虚拟键得分。

<!--en:8a6f1e90-->
* **差分注意力** :cite:`Ye.Dong.Xia.ea.2025` 在每个头内将两个 softmax 分布相减，以抵消无关键上的共模背景权重。

<!--en:c599fa90-->
## 自注意力与多头

<!--en:56792267-->
### 起源与头冗余

<!--en:98988fa9-->
自注意力脱胎于*内部注意力*循环网络 :cite:`Cheng.Dong.Lapata.2016`、面向自然语言推断的无循环可分解注意力 :cite:`Parikh.Tackstrom.Das.ea.2016` 以及带多样性惩罚的多行句子嵌入 :cite:`Lin.Feng.Santos.ea.2017`，随后由 :citet:`Vaswani.Shazeer.Parmar.ea.2017` 在 Transformer 中统一为带投影的多头自注意力。

<!--en:c8e64bf8-->
尽管多头对于突破单混合瓶颈不可或缺（:numref:`subsec_one-mixture-bottleneck`），训练好的模型在测试时往往存在显著的头冗余：:citet:`Michel.Levy.Neubig.2019` 与 :citet:`Voita.Talbot.Moiseev.ea.2019` 表明，BERT 与神经机器翻译模型中的大量头可在事后剪枝而几乎不损性能，留下的核心主要是位置头、句法头与罕见词头。现代架构则在训练前便通过分组查询注意力实现参数与缓存效率（:numref:`subsec_kv-head-sharing`、:numref:`sec_kv-cache-reduction`）。

<!--en:d5ac1b26-->
## 位置信息

<!--en:1d6cd3d9-->
### 学得的相对位置

<!--en:b7c78f35-->
在 RoPE 之前，相对偏移通过可训练的逐偏移键嵌入 :cite:`shaw2018self`、Music Transformer 中的偏斜索引相对 logit :cite:`huang2018music`，或 T5 中的对数距离分桶标量偏置 :cite:`raffel2020exploring` 注入。ALiBi 用固定线性斜率取代了学得的分桶，而 RoPE 则经由无参数坐标旋转实现了严格仅依赖偏移的得分函数。

<!--en:fe39c899-->
### 训练模型中的 RoPE

<!--en:ac7d606f-->
开源权重模型逐步调高 RoPE 基频 $b$ 以支持更长上下文：从 Llama 2 的 $b = 10^4$ 升至 Llama 2 Long :cite:`Xiong.Liu.Molybog.ea.2024` 与 Llama 3 :cite:`Grattafiori.Dubey.Jauhri.ea.2024` 的 $5 \times 10^5$，再到 Gemma 3 :cite:`Gemma.Team.2025` 全局层的 $10^6$。增大 $b$ 会把更多坐标对移入波长超过训练窗口的慢频区间（:numref:`subsec_pos-context-extension`）。:citet:`Barbero.Vitvitskyi.Perivolaropoulos.ea.2025` 表明，训练好的模型将高频 RoPE 对用于位置头（如前词元头），将低频对用作近似位置不变的语义通道——由此催生了 *p-RoPE*，它直接将最低频率归零，避免语义通道在极长距离下漂移。在 YaRN :cite:`Peng.Quesnelle.Fan.ea.2024` 之外的训练后上下文扩展中，*LongRoPE* :cite:`Ding.Zhang.Zhang.ea.2024` 在逐维重缩放因子上执行进化搜索，将上下文窗口扩展至 2M 词元。

<!--en:7bbb09f7-->
### 长度泛化与长上下文利用

<!--en:ad37b40d-->
:citet:`Chi.Fan.Rudnicky.ea.2023` 分析了 ALiBi 的有效感受野，印证了我们在 :numref:`subsec_pos-experiment` 中的发现：平稳的困惑度外推反映的是局部窗口效应而非长程检索。针对无位置编码的因果模型（NoPE，:cite:`Haviv.Ram.Press.ea.2022`），:citet:`Wang.Ji.Wu.ea.2024` 证明注意力熵随序列长度增长，并可通过逐头温度缩放抵消——这一机制在 Llama 4 :cite:`Meta.2025` 的 NoPE 全局层推理阶段得到了采用。最后，长文档上的低总体困惑度并不保证整个窗口内的有效检索：:citet:`Liu.Lin.Hewitt.ea.2024` 揭示了“*迷失在中间*”现象，即当相关事实出现在长上下文中部而非首尾附近时，准确率会显著下降[（见 :numref:`sec_lm_long_context`）]{.content-visible when-profile="staging"}。

<!--en:a4651e26-->
## 计算成本

<!--en:b1ef82f1-->
### 早期线性复杂度近似

<!--en:8871cfcf-->
在 FlashAttention 之前，众多架构尝试近似 $n \times n$ 注意力矩阵：*Performer* :cite:`Choromanski.Likhosherstov.Dohan.ea.2021` 使用正交正随机特征近似指数核；*Linformer* :cite:`Wang.Li.Khabsa.ea.2020` 施加低秩序列投影；*Reformer* :cite:`Kitaev.Kaiser.Levskaya.2020` 采用局部敏感哈希；*Longformer* :cite:`beltagy2020longformer` 与 *Sparse Transformer* :cite:`child2019generating` 则将局部窗口与跨步或全局词元结合（综述见 :citet:`Tay.Dehghani.Bahri.ea.2020`）。

<!--en:d25e4a5d-->
### 发布模型中的窗口与内容自适应稀疏性

<!--en:b8f5bee0-->
尽管 Mistral 7B :cite:`Jiang.Sablayrolles.Mensch.ea.2023` 在每一层都启用了滑动窗口（后来在 :cite:`Mistral.AI.2023` 中弃用），后续架构普遍将局部窗口与周期性全局层交错排布：Gemma 2 :cite:`Gemma.Team.2024` 为 1:1，Gemma 3 为 5:1（$w = 1{,}024$，:cite:`Gemma.Team.2025`），`gpt-oss` :cite:`OpenAI.2025` 为 1:1 且 $w = 128$，Llama 4 :cite:`Meta.2025` 则将分块局部层与 NoPE 全局层配对。

<!--en:baf89503-->
在固定位置窗口之外，硬件对齐的*基于内容的稀疏注意力*已成为长上下文训练与解码的新兴方案[（:numref:`sec_lm_sparse_attention`）]{.content-visible when-profile="staging"}，包括*原生稀疏注意力*（NSA，:cite:`Yuan.Gao.Dai.ea.2025`）、*块注意力混合*（MoBA，:cite:`Lu.Jiang.Liu.ea.2025`）以及 *DeepSeek Sparse Attention* :cite:`Liu.Mei.Lin.ea.2025`。

<!--en:97c18b6a-->
### FlashAttention-2、FlashAttention-3 与 FlexAttention

<!--en:ab2274d2-->
继 FlashAttention :cite:`Dao.Fu.Ermon.ea.2022` 之后，*FlashAttention-2* :cite:`Dao.2024` 沿查询序列维度并行化，并将规范化推迟至键循环末尾。在 Hopper GPU 上，*FlashAttention-3* :cite:`Shah.Bikshandi.Zhang.ea.2024` 将异步 Tensor Core 矩阵乘法与线程束特化（warp-specialized）的 softmax 指数运算重叠执行，并通过非相干正交预旋转支持 FP8。*FlexAttention* :cite:`Dong.Feng.Guessous.ea.2025` 将任意得分修改闭包与块掩码编译为融合 Triton 内核，而并行 KV 缓存解码内核[（:numref:`sec_lm_decode_kernels`）]{.content-visible when-profile="staging"}则沿键轴切分，再经由在线 softmax 归约部分 $(m_B, s_B, \mathbf{o}_B)$ 状态。

<!--en:9352878e-->
### 门控循环与混合架构

<!--en:aa39988b-->
现代线性注意力后继者通过 :numref:`chap_modern_rnn` 讲授的两项升级扩充记忆容量：(1) 依赖数据的遗忘门（*门控线性注意力*，:cite:`Yang.Wang.Shen.ea.2024`，:numref:`sec_matrix-state`）；(2) 纠错型 delta 更新（*DeltaNet*，:cite:`Schlag.Irie.Schmidhuber.2021,Yang.Wang.Zhang.ea.2024`，以及 *Gated DeltaNet*，:cite:`Yang.Kautz.Hatamizadeh.2024`，:numref:`sec_deltanet`）。生产架构将这些循环层与周期性全 softmax 注意力层（通常每 4 到 8 层配置 1 层）结合，以保留精确的联想回忆能力 :cite:`Qwen.Team.2025,Kimi.Team.2025b,MiniMax.2025`（:numref:`sec_hybrids`）。

<!--en:8aefd574-->
## 大模型中的回路

<!--en:8e9f08c5-->
### 激活修补、叠加与解释

<!--en:cc29e811-->
为了超越置零/均值消融（:numref:`subsec_head-ablation`），*激活修补*将干净运行中的激活替换进受损运行以分离因果通路 :cite:`Meng.Bau.Andonian.ea.2022,Wang.Variengien.Conmy.ea.2023`，并可通过 ACDC :cite:`Conmy.MavorParker.Lynch.ea.2023` 或一阶*归因修补*实现自动化 :cite:`Nanda.2023,Kramar.Lieberum.Shah.ea.2024,Zhang.Nanda.2024,Heimersheim.Nanda.2024`。当特征数量超过残差流维度时（*叠加*，:cite:`Elhage.Hume.Olsson.ea.2022`），*稀疏自编码器*与归因图将多义方向解耦为单义特征[（:numref:`sec_lm_interpretability`）]{.content-visible when-profile="staging"} :cite:`Bricken.Templeton.Batson.ea.2023,Cunningham.Ewart.Riggs.ea.2024,Ameisen.Lindsey.Pearce.ea.2025`。这些干预工具也化解了 :citet:`Jain.Wallace.2019` 与 :citet:`Wiegreffe.Pinter.2019` 之间关于注意力权重是否构成忠实解释的经典争论。

<!--en:04fc81e2-->
### 作为算法的上下文学习

<!--en:6777c59d-->
除了归纳头复制机制 :cite:`Olsson.Elhage.Nanda.ea.2022`，在上下文回归族上训练的 Transformer 还能直接在前向传播中实现梯度下降、岭回归与最小二乘求解器 :cite:`Garg.Tsipras.Liang.ea.2022,Oswald.Niklasson.Randazzo.ea.2023,Akyurek.Schuurmans.Andreas.ea.2023`，不过通用文本预训练究竟在多大程度上诱发隐式梯度下降仍有争议 :cite:`Shen.Mishra.Khashabi.2024`。

<!--en:60b0333c-->
## 推荐资源

<!--en:e8dd6d7a-->
* **可视化入门**：3Blue1Brown，[*Attention in Transformers, Step-by-Step*](https://www.3blue1brown.com/lessons/attention)（2024）；Jay Alammar，[*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/)（2018）；Peter Bloem，[*Transformers from Scratch*](https://peterbloem.nl/blog/transformers)（2019）；Lilian Weng，[*The Transformer Family Version 2.0*](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/)（2023）。

<!--en:429e8694-->
* **奠基与回路专著**：Elhage 等，[*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html)（2021）；Olsson 等，[*In-Context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)（2022）；Weiss、Goldberg 与 Yahav，[*Thinking Like Transformers*](https://arxiv.org/abs/2106.06981)（2021）以及 Sasha Rush 的配套项目 [*Transformer Puzzles*](https://github.com/srush/Transformer-Puzzles)。

<!--en:8beae255-->
[讨论](https://d2l.discourse.group/t/36852)
