<!--en:b8374a83-->
# 硬件

<!--en:6865db47-->
大多数读者都是手头有什么 GPU 就用什么来运行本书的 notebook：笔记本电脑、托管 notebook 或租来的显卡。迟早有一天你会问：要不要自己买一台机器？买哪一台？假设你想在自己的文档上微调一个 80 亿参数的语言模型。一张规格表上列着几十个数字，而看起来最快的那块显卡，未必连把你的模型跑起来都做得到。

<!--en:0521de38-->
几乎每一项这类决策都由三个物理量决定：显存容量、显存带宽与计算吞吐量。:numref:`sec_hardware` 解释了它们如何塑造机器的性能表现；本节则回答“该买什么”。核心方法是找出限制你工作负载的瓶颈量，然后针对性地多买它。下文的机器型号与价格是截至 2026 年 11 月的快照，日后会变，但方法论不会变。

<!--en:a13c92f0-->
**容量决定了任务能不能跑起来**。训练需要在显存中同时保留权重、梯度与优化器状态，总大小是模型本身的数倍——在分布式数据并行（DDP）下复制到每块 GPU 上，或在完全分片数据并行（FSDP）与零冗余优化器（ZeRO）下分片到多块 GPU 上（详见 :numref:`sec_training_systems`）。装不下的模型根本跑不起来，显卡算力再高也无济于事。**带宽决定了模型生成文本有多快**。每生成一个新词元，模型都需要从显存读取该词元用到的全部权重，再加上注意力机制为所有先前词元保存的键值（KV）缓存（:numref:`sec_kv-cache`，服务规模下的讨论见 :numref:`sec_model_serving`）。因此

<!--en:c85d2288-->
一旦这个 8B 模型微调完成并将权重量化到 4 位，短上下文下每生成一个词元大约读取 4.5 GB，因此带宽为 900 GB/s 的显卡每秒最多生成约 200 个词元。而处理提示词（*预填充*，prefill）与训练会同时处理大量词元并复用每次读取的权重，因此转而受计算吞吐量限制。不同机器在这三个维度上往往相差一个数量级，且常常此消彼长，因此“最好的机器”完全取决于你的工作负载。

<!--en:561b64dc-->
## 工作负载需求

<!--en:74734a5c-->
选购硬件应当从工作负载出发，而不是从显卡参数出发。对于训练，首要问题是峰值显存（:numref:`fig_tools_memory_fit`）能否装得下：

<!--en:d4d68ab5-->
![峰值训练显存示意图，大致按使用 Adam 以 BF16 训练 7B 模型的比例绘制：梯度、优化器状态与激活值叠加在参数之上，总和必须留有余量地装入加速器显存。](../img/tools-memory-fit.svg)

<!--en:efd6cea3-->
对 7B 模型做全量微调大约需要 86 GiB，超出了任何消费级显卡的容量。QLoRA :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` 冻结基础权重并以 4 位存储，只在旁边训练小型适配器矩阵，从而将同一任务的训练状态从 78 GiB 骤降至约 4 GiB，使部分 7B 适配器微调能够装进 16 GB 显卡。对于推理，我们将解码带宽上界应用到本节的每一台机器上：

<!--en:4dc23cbd-->
实际速度取决于具体内核实现，但这一上界往往能准确预测机器之间的排序。DGX Spark 与 Strix Halo 主机带宽几乎相同，解码速率也相近（:numref:`subsec_hardware-buyers-unified`），尽管 Spark 价格大约贵一倍且算力强得多。

<!--en:2df7f230-->
![独立 GPU 将适中容量与极高带宽配对，统一内存机器则将这种权衡倒置。租用的数据中心 GPU（H100）高居带宽轴顶端；清单上没有任何机器能到达容量与带宽双高的右上角。](../img/tools-hardware-menu.svg)

<!--en:ec19b250-->
:numref:`fig_tools_hardware_menu` 将代表性机器标注在这两个坐标轴上。它们分化为两大阵营：快但容量小的独立 GPU，以及容量大但速度慢的统一内存系统。工作站级的 RTX PRO 6000 以高昂的价格架起了两者之间的桥梁。

<!--en:61b85b73-->
## 用于训练的独立 GPU

<!--en:54a89667-->
对于许多训练与微调工作负载，独立的 NVIDIA GPU 兼具高显存带宽与广泛的软件生态支持，涵盖本书全部框架、FlashAttention、量化内核以及与云端租用机器一致的 CUDA 技术栈。

<!--en:dbe0cef6-->
### RTX 5070 Ti 与二手 RTX 3090

<!--en:af18ceb5-->
对于第一台训练机器，显存容量划定了底线。RTX 5070 Ti（16 GB GDDR7，带宽 896 GB/s，功耗 300 W）首发建议价 \$749，截至 2026 年 11 月实际售价约 \$1,100–1,300。16 GB 足以运行本书每一份单 GPU notebook（最大峰值接近 13 GiB），并能容纳 7–8B 模型的 QLoRA 微调；而 12 GB 显卡则会把更多配置挡在门外。内存价格同样影响整机预算：64 GB DDR5 约需 \$1,000–1,200，几乎与显卡同价。二手 RTX 3090（24 GB，带宽 936 GB/s，约 \$1,250–1,450）拥有更大显存和相近带宽，但功耗高达 350 W、缺少 FP8 与 FP4 Tensor Core（张量计算单元）、没有保修，而且二手价在 2026 年一路上涨。

<!--en:59ecdec3-->
### RTX 5090 工作站

<!--en:234f8576-->
当 16 GB 或 24 GB 不够用时，台式机的下一档是 32 GB。RTX 5090（32 GB GDDR7，带宽 1.79 TB/s，功耗 575 W）首发标价 \$1,999，但截至 2026 年 11 月因供货紧张，全新市场价约 \$6,000–8,000。它是最快的消费级显卡：带宽约为 H100 的一半，具备 FP8 与 FP4 Tensor Core 张量单元，显存足以支持约 2B 参数的全量微调与约 30B 参数的 QLoRA 微调。NVIDIA 为其指定了 1000 W 整机电源，机箱必须能排走 575 W 热量，墙插回路也需承载整机功耗。一台均衡配置的工作站（:numref:`fig_tools_workstation`）搭配 16 核 CPU、64–128 GB 内存与高速 NVMe 存储，整机大约 \$8,500–12,500。

<!--en:540e2451-->
![均衡的工作站能持续喂饱 GPU、存储数据与检查点，并在满载下维持稳定的供电与散热。](../img/tools-workstation.svg)

<!--en:eccc9f6b-->
消费级多 GPU 主机通常用两到四块二手 3090 拼出更大的总显存。数据并行可以通过 PCIe 运行，但消费级主板往往只有一条全速插槽，因此装机者通常改用拥有丰富 PCIe 通道的 Threadripper 或 EPYC 平台，且双电源屡见不鲜。自 3090 之后消费级显卡已不再配备 NVLink，通信密集型的张量并行扩展效果很差。动手采购之前，不妨先短租一台多 GPU 节点（:numref:`sec_cloud_instances`）验证互联带宽是否会成为你工作负载的瓶颈。

<!--en:2fa5a551-->
## 用于推理的统一内存机器

<!--en:fce9a3be-->
![独立 GPU 需要在系统内存与显存之间复制数据；统一内存系统共享同一地址空间，但容量与带宽仍是彼此独立的约束。](../img/tools-memory-path.svg)

<!--en:19b5f8b7-->
第二类机器回答的是另一个问题：不是你能训多快，而是你在家里能*跑*多大的模型。这类系统让 GPU 直接访问一大块 LPDDR5X——笔记本电脑与手机所用的内存——以 GDDR7 或 HBM 几分之一的带宽换取巨大的容量（:numref:`fig_tools_memory_path`）。解码带宽上界准确预测了这一权衡：大模型装得下，但解码较慢。混合专家（MoE）模型对每个词元只激活少数几个专家网络，因此只需读取激活参数，解码速度远高于同等总参数量的稠密模型。

<!--en:a22622f7-->
: 用于本地推理的统一内存机器（截至 2026 年 11 月）

<!--en:ea79714a-->
| 机器 | 内存 | 带宽 | ≈ 价格 | 备注 |

<!--en:f6e4ab01-->
| AMD Strix Halo 迷你主机（Ryzen AI Max+ 395） | 128 GB | 256 GB/s | \$3,400–4,400 | Framework、GMKtec、Minisforum、Beelink 等品牌；Linux 下支持 ROCm 或 Vulkan |

<!--en:9908d388-->
| NVIDIA DGX Spark（GB10） | 64 或 128 GB | 273 GB/s | \$5,000（64 GB，OEM 合作伙伴）、\$6,950（128 GB） | 原生 CUDA 的 Blackwell 架构；预填充强劲；最多四台可通过 ConnectX-7 互联成集群 |

<!--en:b1f0ea9e-->
| Mac Studio M5 Max | 最高 128 GB | 614 GB/s | \$2,500 起 | MLX 生态；基础款为 36 GB、460 GB/s |

<!--en:59009e0d-->
| Mac Studio M5 Ultra | 96–512 GB | 1.2 TB/s | \$5,500 起 | 同类产品中最高内存容量与最高带宽 |

<!--en:d759fe36-->
| MacBook Pro M5 Max | 最高 128 GB | 614 GB/s | \$3,600 起 | 笔记本形态的 M5 Max；基础款为 36 GB、460 GB/s |

<!--en:3d4ba3ed-->
社区实测结果大致遵循带宽排序。MoE 模型 gpt-oss-120b 总参数 117B，但每个词元只激活约 5B 参数；在 llama.cpp 基准测试中，它在 DGX Spark 上每秒生成约 60 个词元，在 Strix Halo 上约 50 个词元，而 M5 Ultra 的评测者使用 Ollama 与 MLX 报告了约 115–120 词元/秒。相比之下，4 位的 70B 稠密模型每词元约读取 40 GB，仅带宽上界就将其锁死在 Spark 与 Strix Halo 上的 7 词元/秒以下，以及 M5 Ultra 上的 30 词元/秒以下。机器之间在预填充阶段的差距更大：在相同的 llama.cpp 基准中，Spark 的 Tensor Core 张量单元处理 2,048 词元提示词的速度约为 Strix Halo 的两倍半。软件栈同样关键（Spark 上是 CUDA，Strix Halo 上是 ROCm 或 Vulkan，Apple 机器上是 MLX），因此务必实测你自己关心的模型。

<!--en:bcf8a85c-->
## 工作站 GPU

<!--en:784737af-->
既要大容量又要高带宽的买家（例如想在家里微调 70B 模型），就需要进入工作站级市场。RTX PRO 6000 Blackwell 在与 5090 相同的 1.79 TB/s 带宽下装入了 96 GB GDDR7。它于 2025 年以 \$8,565 发布，截至 2026 年 11 月 NVIDIA 官方商店标价 \$16,000。同显存的 300 W Max-Q 版本允许四块显卡装进同一机箱：两块合计 192 GB，足以运行未量化的 70B 推理与 70B LoRA 微调；四块合计 384 GB，足以以 4 位运行数千亿参数的 MoE 模型。工作站显卡在 Ampere 架构之后取消了 NVLink，卡间流量经由 PCIe 5.0 传输，单向约 64 GB/s，比单卡自身显存慢了近三十倍。数据并行与流水线并行能容忍这一带宽，而张量并行则会明显变慢。

<!--en:5a61beab-->
面对这样的预算，务必与替代方案比价。四块显卡的 \$64,000 按算力市场 \$2/小时的价格（:numref:`tab_cloud_prices`）可以租到约 32,000 个 H100 小时。买断硬件的盈亏平衡点在于需要运行多少有效小时才能让租金追上购置价：

<!--en:b6d80708-->
按每天 8 个有效小时计算，5,250 小时大约需要 1.8 年，而家里的机器往往比主人以为的闲置得更久。电费、残值以及两台机器的速度差都会改变这个数字（练习 :exref:`ex_hardware-break-even`）。天平另一端则是数据隐私、无需排队，以及随时拆装折腾自有硬件的价值。

<!--en:bfd3061c-->
## 获取最新数据的信息源

<!--en:58cb0dc5-->
上述价格会不断变化，新出现的实测数字也仍需交叉核验。装机建议与市场实价可查阅 [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)（硬件汇总帖）与 [Level1Techs 论坛](https://forum.level1techs.com/)（多卡装机日志、Strix Halo 实测）；Strix Halo 主机、DGX Spark 与二手服务器评测可看 [ServeTheHome](https://www.servethehome.com/)；跨机器可比数据则看 [llama.cpp discussions](https://github.com/ggml-org/llama.cpp/discussions) 中的基准测试帖，它们在大量机器上对同一批模型文件运行 `llama-bench`。Tim Dettmers 的[选卡指南](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/)最后更新于 2023 年，如今价值在于基于工作负载的选型方法而非具体型号推荐。搜索 GPU 问题时，大量结果是机器生成的页面，引用着估算甚至捏造的跑分。只应信赖官方数据手册、署名评测者，以及能通过解码带宽上界检验的数字。

<!--en:30ac03ff-->
## 小结

<!--en:52a27664-->
选购硬件应从起决定作用的物理约束出发：显存容量决定任务能否运行，显存带宽决定自回归解码速度（可在两倍误差内预测生成速率），计算吞吐量决定训练与提示词预填充速度。截至 2026 年 11 月，16 GB 的 RTX 5070 Ti（约 \$1,100–1,300）适合作为入门独立训练卡，32 GB 的 RTX 5090（约 \$6,000–8,000）支撑起高端桌面工作站但对供电与散热要求苛刻，二手 RTX 3090 则以保修和新张量格式换取 24 GB 容量。统一内存系统（Strix Halo、DGX Spark 与 Apple Silicon）将这种权衡倒置，以较低带宽换取大容量，使稀疏混合专家模型格外亮眼，而提示词预填充则拉开了同带宽机器的差距。96 GB 的 RTX PRO 6000 这类工作站显卡以五位数价格兼顾两端，出手前务必与等值云端租赁时长对比。依赖的每一项价格都要标注日期，并用官方数据手册与一线社区基准核验实测数据，远离机器拼凑的搜索页面。

<!--en:2294243a-->
## 练习

<!--en:efe6896b-->
1. [code] **训练显存**。`training_memory_gib` 按每个参数 2 字节权重、2 字节梯度和 8 字节优化器状态计费，并加上固定额度的激活值与工作区。
    1. 按 :citet:`Rajbhandari.Rasley.Ruwase.ea.2020` 的计算，使用 Adam 的混合精度训练每个参数保留 16 字节。`training_memory_gib` 的默认参数漏掉了哪个张量？补上它后，7B 模型的估算结果如何变化？在两种口径下，分别求出全量微调能装入 16、24、32 与 96 GB 显卡（按 GB ≈ GiB 计）的最大模型规模。
    1. LoRA :cite:`Hu.Shen.Wallis.ea.2021` 冻结预训练权重，仅在旁边训练小型适配器矩阵；QLoRA :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` 还把冻结权重以 4 位存储，外加每参数 0.127 位的量化常数。为 `training_memory_gib` 增加一个可训练参数占比参数：冻结参数只计其存储字节数，可训练参数照旧计入权重、梯度与优化器状态。对 1% 可训练参数的 8B 模型（采用默认激活值与工作区项），分别评估冻结 bf16 权重的 LoRA 与 QLoRA。哪一种微调能装进 16 GB 显卡？在能装下的那一种里，哪一项占比最大？
    1. 激活值项并非固定常数，它随每步词元数增长。启用逐块激活检查点（:numref:`subsec_mp-checkpointing`）后，模型只需保留每个块的输入（每词元 $d$ 个 bf16 值），外加重算单个块时的激活值（本题忽略后者）。赋予上一小问的 QLoRA 微调 Llama 3.1 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` 的结构：32 个宽度为 $d = 4096$ 的块、词表大小 128,256。16 GB 显卡留给激活值的显存能容纳多少每步词元？
    1. 输出层还需为损失计算保留每个词元对应每个词表项的一个 bf16 logit。把 logit 也算进去后，每步还能容纳多少词元？比较每词元的 logit 字节数与块输入字节数。
   :exlabel:`ex_hardware-training-memory`

<!--en:d7cc792f-->
1. **上下文长度与解码**。每一步解码既要读取权重，也要读取所有先前词元的 KV 缓存，因此定义 `bandwidth_gbs` 的代码给 4 位 8B 模型按每词元 `active_gb = 4.5` GB 计费。具有 $L$ 层、每层 $H_\textrm{kv}$ 个维度为 $d_h$ 之键值头的模型，每个上下文词元存储 $2 L H_\textrm{kv} d_h$ 个数值（每层每个头各一个键和一个值，见 :numref:`sec_kv-cache`）。Llama 3.1 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` 有 32 层、8 个维度为 128 的键值头，并以 bf16 保存缓存。
    1. 计算每词元的缓存字节数。`active_gb` 中 0.5 GB 的缓存流量对应多长的上下文？
    1. 分别计算 RTX 5070 Ti 与 M5 Ultra 在 4K、32K 与 128K 词元上下文下的解码速率上界，并给出缓存在每词元读取字节中所占的比例。在其中哪些上下文长度下，权重与缓存仍能一起装入 16 GB 显卡？
    1. 将权重从 bf16 量化到 4 位使其字节数减为四分之一。这在 4K 词元与 128K 词元下分别把解码上界提高了多少倍？对以长上下文为主的买家，这说明了什么？
   :exlabel:`ex_hardware-context-decode`

<!--en:e7e0de89-->
1. **混合专家解码**。混合专家（MoE）模型存储许多专家网络，但每个词元只运行其中少数几个，因此一步解码只需读取*激活*参数。考虑一个 30B-A3B 模型（总计 300 亿参数，每词元激活 30 亿）与一个 30B 稠密模型，两者均采用 4 位权重，忽略 KV 缓存。
    1. 用 :eqref:`eq_hardware-buyers-decode` 估算这两个模型在 :numref:`tab_unified_memory` 中每台机器上的解码速率上界。哪些机器对两个模型都能超过 20 词元/秒（交互使用的常见门槛）？
    1. 4 位 3B 稠密模型每词元读取的字节数与上述 MoE 相同。与 3B 稠密模型相比，MoE 额外向买家索取了什么？`bandwidth_gbs` 中哪些显卡能跑起这个 MoE？
    1. gpt-oss-120b 的模型卡 :cite:`OpenAI.2025` 列出：36 个 MoE 层的专家含 114.71B 参数，注意力含 0.96B 参数，未共享权重的嵌入矩阵与输出矩阵大小相等、共含 1.16B 参数。每层有 128 个专家，每个词元使用其中 4 个。专家以 MXFP4（每参数 4.25 位）存储，其余权重均为 bf16。已知嵌入查表只读取单行，计算一步解码读取的字节数。估算 DGX Spark 与 Strix Halo 上的解码上界，并与 :numref:`subsec_hardware-buyers-unified` 报告的 llama.cpp 速率对比。
    1. DGX Spark 的实测速率超过了你的上界。其背后的 llama.cpp 模型文件为 116.83B 参数只占用了 59.02 GiB。这一体积说明专家以外的权重采用了何种格式？重新计算每步解码字节数，以及两台机器实测速率各自达到了上界的几成。DGX Spark 与 Strix Halo 的对比说明了“用带宽预测解码速度”的什么特性？
   :exlabel:`ex_hardware-moe-decode`

<!--en:6ec7db4d-->
1. [code] **计入运行成本的盈亏平衡**。计算盈亏平衡的代码用 `purchase` 除以 `rental_per_productive_hour`（即自有机器在一有效小时内所完成工作对应的云端租金）。
    1. 自有机器在每个有效小时还会耗电，且日后可以转手。设购置价为 $C$、残值为 $R$、满载墙插功耗为 $p$、电价为每度电 $e$、每有效小时租金为 $r$，写出盈亏平衡条件并解出有效小时数 $H$。
    1. 对 :numref:`subsec_hardware-buyers-training` 中的 RTX 5070 Ti 台式机（\$3,000，三年后残值 \$800，墙插功耗 450 W）对比 :numref:`tab_cloud_prices` 中 \$0.35/小时的算力市场 RTX 4090（电价 \$0.20/kWh），计算 $H$。假设 5070 Ti 每小时完成 4090 工作量的 70%。按每天 8 个有效小时计算，$H$ 折合多少年？
    1. 正文代码把 5090 主机与 H100 档租金对比时，把两台机器的一小时算作了相同工作量。利用 :numref:`tab_gpu_specs` 估算在计算受限的训练与带宽受限的解码中，H100 每小时多完成多少倍工作。使用 :numref:`subsec_hardware-buyers-training` 中 5090 整机价格区间的中点、不计残值、墙插功耗 900 W，重新计算两种工作负载的 $H$。
   :exlabel:`ex_hardware-break-even`

<!--en:f9e8b1f3-->
1. **预填充对比解码**。● 一个请求先处理提示词（预填充），再逐词元生成回答（解码）。:numref:`subsec_hardware-buyers-unified` 报告 gpt-oss-120b 在 DGX Spark 上解码约 60 词元/秒，在 Strix Halo 上约 50 词元/秒。假设预填充速率在 DGX Spark 上为 2,400 提示词元/秒，在 Strix Halo 上为 1,000 提示词元/秒，且每次回答均为 500 词元。
    1. 分别计算两台机器在 500 词元提示词的对话请求与 30,000 词元提示词的编程智能体请求上的首词元时间与总耗时。对每种请求，DGX Spark 各快了多少倍？128 GB Spark 价格约为 Strix Halo 主机的两倍（:numref:`tab_unified_memory`），哪种工作负载更容易证明这一差价物有所值？
    1. 对 gpt-oss-120b 的 5.13B 激活参数 :cite:`OpenAI.2025` 按每激活参数每词元 2 次浮点运算计（忽略注意力分数的 FLOPs），将两个预填充速率换算为持续 FLOP/s。
    1. 按 512 词元分块处理提示词的预填充，每块只需读取一次该块内任意词元用到的权重。假设每个词元在每层从 128 个专家中独立均匀随机抽取 4 个。一个分块在一层平均会读取多少个不同的专家？用练习 :exref:`ex_hardware-moe-decode`c 的核算方法计算一个分块读取的字节数，并用各自带宽界定两台机器的预填充速率。哪台机器在 512 词元分块下能够达到前述假定的预填充速率？这对 DGX Spark 实测所用的分块大小意味着什么？
    1. 分块增至 2,048 词元时，DGX Spark 预填充的带宽上界如何变化？为何与激活参数量相同的稠密模型相比，MoE 模型需要更长的分块才能让预填充进入计算受限区？

<!--en:128d9e88-->
1. [extended] **校准解码上界**。●● 小结指出 :eqref:`eq_hardware-buyers-decode` 能在两倍误差内预测生成速度。在你手头可用的硬件上检验这一说法，并用校准模型取代纯上界（笔记本电脑 CPU 即可，因为 llama.cpp 支持 CPU 运行）。
    1. 测量你的机器在大块流式拷贝下的持续带宽，并与官方数据手册标称带宽对比。
    1. 用 llama.cpp 的 `llama-bench` 测量至少六种跨越模型规模与权重格式的配置（例如 1B、3B、8B 稠密模型的 4 位与 8 位版本，加上一个 MoE 模型）的解码速率。由参数量与格式算出每种配置每词元读取的字节数，并将实测速率与理论带宽上界绘在同一张图上。
    1. 拟合模型 $1/\textrm{rate} = t_0 + \textrm{bytes}/(\eta \beta)$（其中 $\beta$ 为第 (a) 问测得的带宽），估计解码实际利用的带宽比例 $\eta$ 以及每词元固定开销 $t_0$。哪些配置偏离拟合最远，为什么？
    1. 预测一种未参与拟合的配置以及一种 16K 词元上下文配置（加上练习 :exref:`ex_hardware-context-decode` 的缓存字节数）的解码速率，实测两者，并将你的预测误差与小结中的“两倍以内”以及 :numref:`subsec_hardware-buyers-current` 信息源中对你同款硬件的公开实测值对比。

<!--en:7c8acad0-->
[讨论](https://d2l.discourse.group/t/36844)

<!--en:8b88de19-->
硬件：显存容量、带宽上界、统一内存与总拥有成本<br>**训练显存预算 · 解码带宽上界 · 独立 GDDR7 GPU · 统一 LPDDR5X · MoE 算术 · 租买盈亏平衡**

<!--en:0d20903d-->
::: {.slide title="决定每项硬件采购的三个物理量"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:3ed8c491-->
- **1. 显存容量**（GB / GiB）：决定**任务能不能跑起来**——若 $16N$ 训练状态或推理权重 + KV 缓存超出内存/显存，FLOP/s 毫无意义。

<!--en:7af44f31-->
- **2. 显存带宽**（GB/s 或 TB/s）：决定**模型生成词元有多快**（$\text{tok/s} \lesssim \beta / B_{\text{active}}$）。

<!--en:697327ff-->
- **3. 计算吞吐量**（TFLOP/s）：决定**训练与提示词预填充速度**，因为权重会在数百个词元间重复复用。

<!--en:73de1c3a-->
::: {.slide title="训练中的显存容量约束"}

<!--en:2167a76e-->
[容量预算]{.kicker}

<!--en:d8aa6b42-->
为何训练或全量微调所需显存是加载同一模型做推理的 $4\times\text{--}8\times$？

<!--en:7c43d2bf-->
- **混合精度 Adam 状态**（$16\text{ B/param}$）：
  - BF16 参数（$2\text{ B}$）+ BF16 梯度（$2\text{ B}$）。
  - FP32 主权重（$4\text{ B}$）+ 两个 FP32 Adam 矩 $m, v$（$8\text{ B}$）。
  - 即便不保留独立主权重副本（$12\text{ B/param}$），仅状态就已是 BF16 模型体积的 $6\times$。

<!--en:0b2a764d-->
- **激活值与工作区**：为反向传播保留的前向激活值（随批量 $\times$ 序列长度增长）加上 cuBLAS/cuDNN 临时工作区，还会再叠加数 GiB。

<!--en:c34d77f9-->
::: {.slide title="按模型规模估算峰值训练显存"}

<!--en:7c223d15-->
[全量微调对比 QLoRA]{.kicker}

<!--en:c7d52f78-->
该容量估算函数汇总了参数状态（不含主权重为 $12\text{ B/param}$，含主权重为 $16\text{ B/param}$）以及激活值与工作区开销：

<!--en:8264dac2-->
- **7B 全量微调**（$\approx 86\text{--}112\text{ GiB}$）：超出所有消费级台式机 GPU（$16\text{--}32\text{ GB}$）。

<!--en:2c439d6f-->
- **QLoRA 如何把 7B–8B 装进 16 GB 显卡**：
  - 将基础权重冻结并以 4 位 NormalFloat 存储（8B 占 $\sim 0.52\text{ B/param} \approx 4\text{ GiB}$）。
  - 仅在 $\sim 1\%$ 参数上训练低秩适配器（$\approx 0.08\text{B} \times 12\text{ B} \approx 1\text{ GiB}$），留出 $\sim 11\text{ GiB}$ 给激活值与 logit。

<!--en:c9d41ea0-->
::: {.slide title="自回归解码的带宽上界"}

<!--en:f7af5858-->
[推理 Roofline]{.kicker}

<!--en:4beaeab1-->
- **算例**（4 位 8B 稠密模型）：每词元流式读取 $B_w = 4.0\text{ GB}$ 权重加 $B_{\text{kv}} \approx 0.5\text{ GB}$ 的 4K BF16 KV 缓存（共 $4.5\text{ GB/token}$）。

<!--en:8eac1c58-->
- **为何计算单元处于空闲**：在 $4.5\text{ GB}$ 访存上执行 $16\text{ GFLOPs}$，算术强度仅为 $I \approx 3.5\text{ FLOP/B}$——比 GPU 屋脊拐点低 $40\times\text{--}85\times$。

<!--en:11107663-->
::: {.slide title="按解码带宽上界给硬件排序"}

<!--en:4364a2e8-->
[带宽排序]{.kicker}

<!--en:76672644-->
对消费级独显、统一内存主机与数据中心 H100 应用 $\beta / (4.5\text{ GB})$，可在两倍误差内预测生成速度：

<!--en:d14e3189-->
- **带宽划定天花板**：
  - H100 SXM（$3{,}350\text{ GB/s}$）解码上界为 $\le 744\text{ tok/s}$。
  - RTX 5090 或 PRO 6000（$1{,}792\text{ GB/s}$）可达 $\le 398\text{ tok/s}$。
  - DGX Spark（$273\text{ GB/s}$）与 Strix Halo（$256\text{ GB/s}$）均封顶在 $\le 57\text{--}61\text{ tok/s}$ 附近，尽管 Spark 贵一倍且算力强得多。

<!--en:efe33c47-->
::: {.slide title="长上下文如何把瓶颈转移到 KV 缓存"}

<!--en:1053cc5f-->
[长上下文算术]{.kicker}

<!--en:17d55b40-->
- **Llama 3.1 8B**（$128\text{ KiB/token}$）：KV 缓存从 $4\text{K}$ 时的 $0.5\text{ GB}$（占流量 $11\%$）涨到 $32\text{K}$ 时的 $4.0\text{ GB}$（$50\%$），再到 **$128\text{K}$ 时的 $16.0\text{ GB}$**（占流量 $80\%$，撑爆 16 GB 显卡）。

<!--en:87c1bf1a-->
- **仅量化权重的收益递减**：4 位权重在 $4\text{K}$ 上下文将解码加速 $3.6\times$，但在 $128\text{K}$ 时若不同时量化 KV 缓存，仅能加速 $1.6\times$。

<!--en:e850e799-->
::: {.slide title="本地硬件的两大阵营"}

<!--en:acf23fe9-->
[硬件版图]{.kicker}

<!--en:90a6d62c-->
把机器画在**显存容量**（横轴）与**显存带宽**（纵轴）平面上，呈现出鲜明的架构分野：

<!--en:e2215859-->
- **消费级独立 GPU**（左上角）：超高带宽 GDDR6X/GDDR7（$896\text{--}1792\text{ GB/s}$）搭配适中容量（$16\text{--}32\text{ GB}$），适合训练与中小模型。

<!--en:5af0f79e-->
- **统一内存系统**（右下角）：超大 LPDDR5X 容量（$64\text{--}512\text{ GB}$）搭配较低带宽（$256\text{--}1200\text{ GB/s}$），适合在本地以较慢速率运行超大模型。

<!--en:a688785d-->
- **工作站与数据中心卡**（带宽轴顶端）：RTX PRO 6000（$96\text{ GB}$、$1.79\text{ TB/s}$）与租用 H100（$80\text{ GB}$、$3.35\text{ TB/s}$）在中等容量下速度最快，但售价五位数；没有任何机器触及右上角。

<!--en:fd446b99-->
::: {.slide title="入门级独立训练 GPU：5070 Ti 与二手 3090"}

<!--en:4823fc5d-->
[16 GB 至 24 GB 台式机显卡]{.kicker}

<!--en:a7389bae-->
- **全新 RTX 5070 Ti**（16 GB GDDR7，$896\text{ GB/s}$）：可运行所有单卡 D2L notebook（$< 13\text{ GiB}$）、7B–8B QLoRA，具备原生 Blackwell **FP8/FP4** Tensor Core、功耗 $300\text{ W}$ 且享零售保修。

<!--en:1c8e3ef7-->
- **二手 RTX 3090**（24 GB GDDR6X，$936\text{ GB/s}$）：在相近市价（$\sim\$1{,}250\text{--}1{,}450$）下，用新款 FP8/FP4 支持与保修换取 **$+8\text{ GB}$ 额外显存**。

<!--en:8dc096e7-->
::: {.slide title="高端桌面训练：RTX 5090 工作站"}

<!--en:189c7d54-->
[均衡系统设计]{.kicker}

<!--en:f5392d9f-->
升级至 **32 GB GDDR7、$1.79\text{ TB/s}$**（RTX 5090，2026 年 11 月市价 $\approx \$6{,}000\text{--}8{,}000$）可支持最高 $\sim 2\text{B}$ 参数全量微调与最高 $\sim 30\text{B}$ 的 QLoRA：

<!--en:2f2789f5-->
- **散热与供电包络**：单显卡功耗即达 **$575\text{ W}$**；NVIDIA 指定 **$1000\text{ W}$** 电源、高风道机箱以及足够承载整机的墙插回路。

<!--en:410119ce-->
- **喂饱 GPU**（整机 $\approx \$8{,}500\text{--}12{,}500$）：搭配 16 核 CPU、$64\text{--}128\text{ GB}$ DDR5 内存与高速 PCIe Gen4/5 NVMe SSD，防止数据加载与保存检查点拖慢计算。

<!--en:6704ccdd-->
- **消费级多卡局限**：自 3090 以后消费级显卡均无 NVLink，普通桌面主板不换 Threadripper/EPYC 平台也很难提供多条全速 x16 PCIe 通道。

<!--en:b8f5cfba-->
::: {.slide title="统一内存架构：容量优先于带宽"}

<!--en:b2910723-->
[本地大模型推理]{.kicker}

<!--en:01d75594-->
一台迷你主机或 Mac Studio 如何跑起连 RTX 5090 都装不下的 70B 或 120B 语言模型？

<!--en:1819b934-->
- **消除 PCIe 复制瓶颈**：独立 GPU 必须在主机 DDR5 与一小块焊死在显卡上的 GDDR7 显存之间经 PCIe 来回搬运张量。

<!--en:24113e35-->
- **共享 LPDDR5X 内存池**：统一内存系统让 CPU 与 GPU 核心直接连接同一大片宽总线 LPDDR5X（$64\text{--}512\text{ GB}$）。

<!--en:f705c159-->
- **物理权衡**：以 RTX 5090 显存带宽的 $15\%\text{--}65\%$，换取比台式机 GPU 高 $4\times\text{--}16\times$ 的内存容量。

<!--en:45184d67-->
::: {.slide title="统一内存系统对比（2026 年 11 月）"}

<!--en:50b6ea44-->
[统一内存清单]{.kicker}

<!--en:59b11367-->
- **$256\text{--}273\text{ GB/s}$ 档位**（128 GB）：AMD Strix Halo（$\sim\$3.4\text{K--}4.4\text{K}$）是门槛最低的 128 GB 主机，而 NVIDIA DGX Spark（$\$5\text{K--}7\text{K}$）提供原生 CUDA 与 $2.4\times$ 更快的提示词预填充。

<!--en:86065120-->
- **$614\text{--}1{,}200\text{ GB/s}$ 档位**（Apple Silicon）：Mac Studio / MacBook Pro M5 Max（$128\text{ GB}$、$614\text{ GB/s}$）与 M5 Ultra（最高 $512\text{ GB}$、$1.2\text{ TB/s}$）将统一内存解码带宽翻倍乃至翻两番。

<!--en:b990f493-->
::: {.slide title="为何混合专家（MoE）在统一内存上大放异彩"}

<!--en:5e8101e3-->
[稠密解码对比稀疏解码]{.kicker}

<!--en:1318e589-->
- **稠密 70B**（4 位，每词元读取 $\sim 40\text{ GB}$）：能装进 128 GB 统一内存，但每词元搬运 $40\text{ GB}$ 使其在 Strix Halo / Spark（$256\text{--}273\text{ GB/s}$）上缓慢爬行于 $< 7\text{ tok/s}$。

<!--en:1a0f7bca-->
- **MoE `gpt-oss-120b`**（总计 117B，每词元激活 5.1B）：需要 $\sim 59\text{ GiB}$ 容量存放全部专家，但每词元仅读取 **$\sim 3\text{--}3.5\text{ GB/token}$**——在 Strix/Spark 上解码达 **$50\text{--}60\text{ tok/s}$**，在 M5 Ultra 上达 **$115\text{--}120\text{ tok/s}$**。

<!--en:aaa00cd1-->
::: {.slide title="预填充算力拉开同带宽机器的差距"}

<!--en:7e7ae4eb-->
[提示词处理与解码]{.kicker}

<!--en:bedef404-->
- **短对话**（500 词元提示词 + 500 词元回复）：解码带宽占主导，DGX Spark（$273\text{ GB/s}$）与 Strix Halo（$256\text{ GB/s}$）耗时相近（$8.5\text{ s}$ 对比 $10.5\text{ s}$）。

<!--en:076e1300-->
- **30,000 词元编程智能体提示词**：预填充受计算限制；Spark 的 Blackwell Tensor Core 以 $2{,}400\text{ tok/s}$ 对比 $1{,}000\text{ tok/s}$ 预填充，将首词元时间从 **$30.0\text{ s} \to 12.5\text{ s}$**（快 $2.4\times$）。

<!--en:71468c60-->
::: {.slide title="工作站 GPU 与租买盈亏平衡"}

<!--en:ffcf5006-->
[总拥有成本]{.kicker}

<!--en:db9875b4-->
**RTX PRO 6000 Blackwell** 以 **$1.79\text{ TB/s}$** 带宽配备 **96 GB GDDR7**（$\$16{,}000$，2026 年 11 月）；四块 300 W Max-Q 卡可花费 $\$64{,}000$ 在单机箱内凑出 $384\text{ GB}$，经 $64\text{ GB/s}$ PCIe 5.0 互联。何时买断胜过租用？

<!--en:b7e20bcd-->
- **简单盈亏平衡**：将 $\$10{,}500$ 的 RTX 5090 工作站除以 $\$2.00/\text{hr}$ 的算力市场 H100 单价，得 **$5{,}250$ 有效小时**（按每天 $8\text{ hr/day}$ 全年无休算 $\approx 1.8\text{ years}$）。

<!--en:7c4810de-->
- **计入电费、残值与相对速度 $s$ 的完整 TCO 盈亏平衡**：
  $$H = \frac{C_{\text{buy}} - R_{\text{resale}}}{s \cdot r_{\text{cloud}} - p_{\text{kW}} \cdot e_{\text{kWh}}}$$
  计入 H100 每小时完成约 $1.9\times$（带宽受限解码）到 $4.7\times$（计算受限训练）的工作量以及 $0.9\text{ kW} \times \$0.20/\text{kWh}$ 电费后，按 $8\text{ hr/day}$ 算盈亏平衡推迟至**约 4 年**（解码）或**约 15 年**（训练）。为隐私、即用与硬件折腾而买；为突发规模而租。

<!--en:761c46b2-->
::: {.slide title="核验基准测试并过滤机器生成噪声"}

<!--en:1b250133-->
[证据纪律]{.kicker}

<!--en:6e8addc1-->
- **物理合理性检验**：任何声称 $900\text{ GB/s}$ 显卡能以 $45\text{ tok/s}$ 解码稠密 $35\text{ GB}$ 模型（$1{,}575\text{ GB/s} > 900\text{ GB/s}$）的博客都违背了带宽上界。

<!--en:af83594b-->
- **校准仿射模型与一手信源**：从标准化的 `llama-bench` 讨论帖、ServeTheHome/Level1Techs 评测与 `r/LocalLLaMA` 日志中拟合每词元开销 $t_0$ 与总线利用率 $\eta \in [0.6, 0.85]$。

<!--en:5ea85b37-->
::: {.slide title="概念自测：硬件容量规划与 Roofline 上界"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:a1144914-->
完成以下三道硬件容量估算题：

<!--en:ad4fd1ba-->
1. 欲在 **16 GB RTX 5070 Ti** 上用 LoRA（$1\%$ 可训练参数、$6\text{ GiB}$ 激活值、$2\text{ GiB}$ 工作区）微调 Llama 3.1 8B。标准 LoRA（冻结 BF16 基础权重）装得下吗，还是必须用 QLoRA（冻结 4 位基础权重）？

<!--en:6b048553-->
2. 比较一个 30B 稠密模型与一个 **30B-A3B MoE** 模型（总参数 $30\text{B}$，每词元激活 $3\text{B}$），两者均量化到 4 位（$0.5\text{ B/param}$）。忽略 KV 缓存，在 Mac Studio M5 Max（$614\text{ GB/s}$）上两者的解码带宽上界各是多少？

<!--en:825e5e16-->
3. 既然 30B-A3B MoE 模型每词元只读取 $1.5\text{ GB}$ 权重，为何它仍然无法在 16 GB RTX 5070 Ti 上运行？

<!--en:98b6bc76-->
::: {.slide title="概念自测：硬件容量规划与 Roofline 上界（续）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:557b98b6-->
**答案**：

<!--en:b3c730e5-->
1. **标准 BF16 LoRA 装不下**：仅冻结 BF16 权重就占 $8\text{B} \times 2\text{ B} \approx 14.9\text{ GiB}$，加上 $1\text{ GiB}$ 适配器状态 $+ 8\text{ GiB}$ 激活值/工作区 $\approx 23.9\text{ GiB} > 16\text{ GB}$。**QLoRA 轻松装下**：4 位基础权重 $\approx 3.9\text{ GiB} + 0.9\text{ GiB}$ 适配器 $+ 8\text{ GiB} \approx 12.8\text{ GiB} < 16\text{ GB}$。

<!--en:abdc26da-->
2. **稠密 30B** 读取 $15\text{ GB/tok}$ $\implies$ $614 / 15 \approx \mathbf{41\text{ tok/s}}$。**30B-A3B MoE** 读取 $1.5\text{ GB/tok}$ $\implies$ $614 / 1.5 \approx \mathbf{409\text{ tok/s}}$（快 $10\times$）。

<!--en:9896874a-->
3. **容量与带宽**：全部 $30\text{B}$ 参数（$\approx 15\text{ GB}$ 加上 KV 缓存与运行时缓冲区 $> 16\text{ GB}$）必须常驻显存，因为下一个词元可能路由到任意专家。

<!--en:798707f1-->
::: {.slide title="小结：工作负载驱动的硬件选型"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:fcfb914c-->
| 工作负载特征 | 决定性物理约束 | 推荐硬件类别（2026 年 11 月） |

<!--en:84b18e79-->
| **D2L notebook 与 7B–8B QLoRA** | $\ge 16\text{ GB}$ 显存 + CUDA 软件栈 | **RTX 5070 Ti**（16 GB）或**二手 RTX 3090**（24 GB） |

<!--en:debe0365-->
| **桌面训练与 30B QLoRA** | $32\text{ GB}$ 显存 + 高 GDDR7 带宽（$1.79\text{ TB/s}$） | **RTX 5090 工作站**（$1000\text{ W}$ 电源，64–128 GB 内存） |

<!--en:13b6df5b-->
| **本地 70B–120B MoE 推理**（对话） | 低购置价下的 $64\text{--}128\text{ GB}$ 容量 | **AMD Strix Halo**（128 GB）或 **Mac Studio M5 Max** |

<!--en:2d99ba16-->
| **本地 70B–120B MoE + 长提示词智能体** | $128\text{ GB+}$ 容量 + 快速预填充 / 更高带宽 | **NVIDIA DGX Spark**（128 GB）或 **Mac Studio M5 Ultra**（最高 512 GB） |

<!--en:e5621b75-->
| **本地 70B LoRA / 未量化 70B** | 全速 $1.79\text{ TB/s}$ 带宽下的 $96\text{--}384\text{ GB}$ | **1–4$\times$ RTX PRO 6000**（96 GB）（出手前先与租用 H100 小时数比价） |

<!--en:2d28f0ee-->
| **多 GPU 张量并行训练** | 高速 GPU 间互联（$450+\text{ GB/s}$） | **租用 NVLink 云节点**（消费级/工作站卡仅用 $64\text{ GB/s}$ PCIe） |
