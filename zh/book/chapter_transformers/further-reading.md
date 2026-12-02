<!--en:7902ddfd-->
# 延伸阅读

<!--en:66927834-->
本章构建的各类架构共享一套核心设计：前置规范化残差流（:numref:`sec_transformer-block`）、因果或双向多头注意力（:numref:`sec_gpt`、:numref:`sec_transformer`）、沿头数、词元或通道压缩的键值缓存（:numref:`sec_kv-cache`），以及按稠密方式（:numref:`sec_scaling-laws`）或稀疏专家路由（:numref:`sec_moe`）缩放的前馈层。本节综述在此基础上衍生的重要架构变体与研究方向。

<!--en:caa58cfa-->
## 规范化位置与残差流变体

<!--en:85ee2203-->
前置规范化（每个子层前的 `RMSNorm`）已成为多数现代 Transformer 的默认选择，因为它保留了从输出直通第一层的无衰减恒等路径（:numref:`sec_transformer-block`）。然而，在极深模型或漫长的 FP16/BF16 训练运行中，未经规范化的残差流可能随深度累积巨大的激活范数，同时注意力得分幅值可能向上漂移直至 softmax 饱和。两类改进针对这一问题（:numref:`fig_norm-taxonomy`）：

<!--en:70d88e79-->
![在子层 $f$ 周围放置规范化的四种方式：后置规范化（post-LN）直接规范化残差流本身；前置规范化（pre-LN）仅规范化子层输入；子层后规范化（OLMo 2）仅在加回残差流前规范化子层输出；夹心规范化（Peri-LN / Sandwich-LN，Gemma 3）同时规范化子层输入与子层输出。](../img/mdl-transformers-norm-taxonomy.svg)

<!--en:ee13b226-->
- **子层输出规范化（Sandwich-LN / Peri-LN）与后置规范化变体**。同时规范化每个子层的输入与输出（$x + \operatorname{Norm}(f(\operatorname{Norm}(x)))$）在保持恒等跳跃连接完好的同时约束了每次残差更新的幅值，CogView :cite:`Ding.Yang.Hong.ea.2021` 与 Gemma 2/3 :cite:`Gemma.Team.2024,Gemma.Team.2025` 均采用这一模式。OLMo 2 :cite:`OLMo.2025` 则将 RMSNorm 移至每个子层输出（$x + \operatorname{Norm}(f(x))$）并搭配 QK-Norm，既约束了残差流增长，又不让恒等路径经过加法后的规范化门控。

<!--en:98fd5eb8-->
- **查询-键规范化（QK-Norm）**。在计算 $QK^\top / \sqrt{d_h}$ 之前对每个头的查询与键施加 RMSNorm（:numref:`subsec_qk-norm`），可借由柯西-施瓦茨不等式在残差流任意增长下始终界定 softmax 前对数几率 :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`。这已是 ViT-22B、Gemma 3、Qwen3 与 OLMo 2 的标准配置。

<!--en:e0c720ff-->
- **深度缩放后置规范化与软封顶对数几率**。DeepNorm :cite:`Wang.Ma.Dong.ea.2024` 保留后置规范化块，但以显式依赖深度的常数增强跳跃路径 $\operatorname{Norm}(\alpha x + f(x))$（$\alpha = (2L)^{1/4}$），同时按 $\beta = (8L)^{-1/4}$ 缩小分支权重的初始化。两者共同使每次更新相对于残差流足够小，从而将后置规范化 Transformer 稳定扩展至 1,000 层。另一种做法是 Gemma 2 采用的光滑 tanh 软封顶（$c \tanh(z / c)$）约束注意力与最终对数几率，不过在更新的模型中 QK-Norm 已基本取代注意力对数几率软封顶。

<!--en:9ff7da3e-->
## 前馈网络与激活函数

<!--en:d954cc7d-->
原始 Transformer 采用中间宽度为 $d_{\textrm{ff}} = 4d$ 的双矩阵 ReLU 前馈网络 :cite:`Vaswani.Shazeer.Parmar.ea.2017`。GPT-2 与 BERT 将 ReLU 替换为 GELU :cite:`Hendrycks.Gimpel.2016`。继 :citet:`Shazeer.2020` 之后，几乎所有现代语言模型都采用门控线性单元 :cite:`Dauphin.Fan.Auli.ea.2017`——**SwiGLU**（SiLU 门）或 **GeGLU**（GELU 门）——并将中间宽度 $d_{\textrm{ff}} \approx \frac{8}{3}d$ 取整至硬件友好的 128 或 256 的倍数，使三个投影矩阵（$W_{\textrm{gate}}, W_{\textrm{up}}, W_{\textrm{down}}$）恰好匹配无门控 $4d$ 前馈网络的 $8d^2$ 参数与浮点运算预算（:numref:`sec_transformer-block`）。在超大宽度下，**并行 Transformer 块**（PaLM :cite:`chowdhery2022palm`、ViT-22B :cite:`Dehghani.Djolonga.Mustafa.ea.2023`）从同一规范化输入并行计算注意力与前馈网络（$x + \operatorname{Attn}(\operatorname{Norm}(x)) + \operatorname{FFN}(\operatorname{Norm}(x))$），使注意力与前馈网络的输入投影可融合为单次大矩阵乘法。

<!--en:0ca03e62-->
## 长上下文推理与缓存压缩

<!--en:f2465935-->
由于解码受限于内存带宽（:numref:`subsec_kv-cache-prefill-decode`），削减键值缓存流量是高效推理服务的核心：

<!--en:bfef77ed-->
- **分组查询与多头潜在注意力**。多查询注意力（MQA）:cite:`Shazeer.2019` 与分组查询注意力（GQA）:cite:`Ainslie.Lee-Thorp.Jong.ea.2023` 在查询头组间共享键与值头（:numref:`sec_kv-cache-reduction`）。由 DeepSeek-V2 :cite:`DeepSeek-AI.2024` 提出并在 DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` 中延续的**多头潜在注意力（MLA）**推广了低秩 KV 压缩（:numref:`subsec_kv-cache-low-rank`）：将键与值联合投影进单个缓存于显存的低维潜在向量 $c_t^{\textrm{KV}} \in \mathbb{R}^{d_c}$（$d_c \ll H d_h$），同时配以解耦的低维 RoPE 键向量，使旋转位置嵌入在解码期间仍能与权重吸收兼容。

<!--en:0dafd3cd-->
- **滑动窗口、注意力汇点与混合堆叠**。在滚动的近期词元窗口旁保留初始提示词元（**StreamingLLM** :cite:`Xiao.Tian.Chen.ea.2024`，:numref:`subsec_kv-cache-sinks`）可在流式推理中维持生成质量，因为 softmax 分母会将多余概率质量吸收到初始“汇”词元上。多项近期架构将局部滑动窗口注意力层与全局因果注意力层交错（Gemma 3 为 5 层局部配 1 层全局，gpt-oss 交替排布），或将注意力层与线性时间状态空间/循环层交错（:numref:`chap_modern_rnn`）。

<!--en:776959da-->
- **推测解码**。由于并行验证 $m$ 个候选词元的内存带宽开销几乎与解码单个词元相同（:numref:`subsec_kv-cache-prefill-decode`），**推测解码** :cite:`Leviathan.Kalman.Matias.2023,Chen.Borgeaud.Irving.ea.2023` 用一个快速的草稿模型（或附着于目标模型的额外多词元预测头）提议 $m$ 个词元，再通过保持精确目标分布的拒绝采样规则在目标模型单次前向传播中完成验证。

<!--en:777177e0-->
## 编码器、交叉注意力与视觉主干

<!--en:cdf6bdea-->
- **双向编码器与检索**。尽管因果解码器主导开放式生成，双向编码器（:numref:`sec_transformer`）仍是稠密文本嵌入、重排与词元级分类的主力。RoBERTa :cite:`Liu.Ott.Goyal.ea.2019` 与 DeBERTa :cite:`He.Liu.Gao.ea.2021` 改进了 BERT 的掩蔽语言模型预训练方案，而 ModernBERT :cite:`Warner.Chaffin.Clavie.ea.2024` 则把现代前置规范化、RoPE、SwiGLU 与无填充 FlashAttention 技术栈引入双向编码器。

<!--en:b9998588-->
- **视觉 Transformer 与层次化混合架构**。在中等数据规模上有效训练 ViT 依赖强数据增强与正则化（DeiT :cite:`touvron2021training`）、自监督掩蔽图像块预测（MAE :cite:`he2022masked`）或自蒸馏（DINOv2 :cite:`Oquab.Darcet.Moutakanni.ea.2024`）以及二维旋转位置嵌入。针对需要多尺度特征图的稠密预测任务（检测、分割），Swin Transformer :cite:`liu2021swin` 在层次化金字塔上将自注意力限制在移位局部二维窗口内，而 ConvNeXt :cite:`liu2022convnet` 则将 Transformer 块的设计选择反哺回纯深度可分离卷积网络。

<!--en:66531f99-->
## 缩放律与混合专家设计

<!--en:cfbf9027-->
- **算力最优对比推理感知缩放**。:citet:`kaplan2020scaling` 率先确立了语言模型交叉熵损失随模型大小 $N$、数据集大小 $D$ 与算力 $C$ 的幂律缩放关系。:citet:`hoffmann2022training`（Chinchilla）借由 IsoFLOP 曲线表明，在固定预训练算力下，当 $N$ 与 $D$ 等比例增长（$D \approx 20 N$）时训练损失最小。现代开源权重模型（如在 15T 词元上训练的 Llama 3 8B 或 Qwen3）则刻意将较小模型远超 Chinchilla 比例过度训练（:numref:`sec_scaling-laws`），以将训练算力摊销到整个生命周期推理成本之中 :cite:`Sardana.Portes.Doubov.ea.2024`。

<!--en:bca33215-->
- **稀疏混合专家**。在 Top-$K$ 噪声门控 :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`、GShard :cite:`Lepikhin.Lee.Xu.ea.2021` 与 Switch Transformer :cite:`fedus2022switch` 之上，现代 MoE 模型的差异主要体现在粒度（:numref:`sec_moe`）：Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` 将每个词元路由至 8 个全宽专家中的 2 个，而 Qwen3 :cite:`Yang.Li.Yang.ea.2025` 与 DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` 则从逾百个窄专家中挑选 8 个。DeepSeek-V3 还加入了常驻激活的共享专家 :cite:`Dai.Deng.Zhao.ea.2024`，并主要借助动态逐专家路由器偏置实现负载均衡 :cite:`Wang.Gao.Zeng.ea.2024`，仅保留极小的辅助惩罚项。稠密检查点也可通过**稀疏升级（sparse upcycling）**:cite:`Komatsuzaki.Puigcerver.Lee-Thorp.ea.2023` 转化为 MoE 模型：先用训练好的稠密前馈网络初始化每个专家，再继续预训练。

<!--en:1a8fd496-->
[讨论](https://d2l.discourse.group/t/36853)
