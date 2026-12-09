<!--en:8fb4d2dc-->
# 深度学习工具

<!--en:52543bfb-->
大多数读者最初都是在笔记本电脑或浏览器标签页里运行本书代码：打开一个 notebook，运行代码单元，改一下学习率，再重新运行。迟早有一天，东西会装不下了——模型需要的内存超过了笔记本电脑的容量，一次训练要跑上一整周，或者为周末项目下载的开放语言模型每秒只能吐出三个词。这些问题表面上看像是在问“该选哪款产品”，但拨开表象，反复出现的始终是那几个核心问题：任务能否装入内存？是什么限制了它的速度？完成一次结果需要多少成本？

<!--en:35dc7d83-->
具体产品每隔几个月就会更迭，但答案背后的几条规律却历久弥新。内存决定了任务根本能不能跑起来，因此在提速之前要先确认它装得下。语言模型生成文本时，每生成一个新词元都要从显存里读取一遍用到的全部权重，因此显存带宽决定了生成速度。每小时租金最便宜的机器未必带来最便宜的实验——如果它跑得更慢，或者任务半途失败，总成本反而更高，因此我们比较的是“完成一次结果”的总成本。此外，凡是无法根据记录重新跑出的结果，既无法核验也无法在其上继续迭代，因此可复现性从第一个代码单元起就应当融入工作流。在 :numref:`chap_performance` 中，程序的瓶颈归结为算术计算、显存带宽或调度开销；本章的这些原则正是把同一套性能模型应用到运行、租用、采购与部署的决策之中。

<!--en:f8af5c3c-->
本章从单个交互式 notebook 出发，一路推进到多机训练与生产级服务。我们首先聚焦日常代码的运行环境：如何管理 Jupyter 内核状态与本地 `uv` 环境，使结果不依赖于隐蔽的执行历史（:numref:`sec_interactive_development`）；如何在 Colab 和 Kaggle 上零本地安装运行 notebook（:numref:`sec_hosted_notebooks`）；以及如何按“完成一次结果的总成本”给租用的云端加速器定价（:numref:`sec_cloud_instances`）。接着，我们转向硬件与外部产物：如何根据显存容量、带宽与算力上界选购硬件（:numref:`sec_hardware_buyers`），以及如何从公共中心发现、评估、锁定版本并审查预训练模型与数据集的许可证（:numref:`sec_software_ecosystem`）。最后，我们跨越单机与个人局限：在多块加速器上切分训练任务（:numref:`sec_training_systems`），在延迟目标约束下为并发用户提供模型服务（:numref:`sec_model_serving`），并剖析本书自身如何从单一来源的 Markdown 文件构建与维护（:numref:`sec_developers_guide`）。

<!--en:7da7f1cb-->
价格、产品名称、配额与库版本变化迅速。文中引用这些数据时均注明了日期，使用前请再次核对。

<!--en:604fe18a-->
自动生成的实用工具与 `d2l` API 文档作为可检索的 HTML 参考页面保留，不属于教学主线或 PDF 版本的一部分。

<!--en:5dd576ec-->
## 资源与延伸阅读 {.unnumbered}

<!--en:71077584-->
以下资源与本章各节配套，涵盖从单机开发到大规模训练与服务的全过程，均可在线免费获取。

<!--en:1a925603-->
**系统与扩展**

<!--en:3474c6d3-->
- [How to Scale Your Model — Austin et al., Google DeepMind (2025)](https://jax-ml.github.io/scaling-book/)：一部教你在实测之前先预测性能的在线教材，涵盖 Roofline 模型、TPU 与 GPU 架构剖析、各类并行策略及带具体数字的推理算术，对应 :numref:`sec_hardware_buyers`、:numref:`sec_training_systems` 与 :numref:`sec_model_serving`。

<!--en:783b25e3-->
- [The Ultra-Scale Playbook — Hugging Face (2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：基于多达 512 块 GPU 上逾 4,000 次实测运行编写的 GPU 集群训练指南，以详尽的显存预算与并行权衡拓展了 :numref:`sec_training_systems`。

<!--en:1cb373fe-->
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/)：YouTube 课程视频与 GitHub 编程作业，从分词一直做到分布式训练与推理，端到端构建语言模型，可作为 :numref:`sec_training_systems` 与 :numref:`sec_model_serving` 的配套课程。

<!--en:98115f0f-->
- [GPU MODE lectures](https://github.com/gpu-mode/lectures)：从 CUDA 基础一路讲到 FlashAttention 与量化的视频、幻灯片与 notebook，适合想亲手编写内核以逼近 :numref:`sec_hardware_buyers` 所估算硬件极限的读者。

<!--en:38908ea7-->
**性能思维**

<!--en:a4fc976e-->
- [Making Deep Learning Go Brrrr From First Principles — Horace He (2022)](https://horace.io/brrr_intro.html)：一篇将程序耗时拆解为计算、显存带宽与调度开销的短文，正是 :numref:`sec_hardware_buyers` 背后的分析框架。

<!--en:46a39da1-->
- [Transformer Inference Arithmetic — kipply (2022)](https://kipp.ly/p/transformer-inference-arithmetic)：手算推导 KV 缓存大小与解码带宽瓶颈，构成 :numref:`sec_hardware_buyers` 与 :numref:`sec_model_serving` 中估算的基础。

<!--en:c18a5abb-->
- [Accelerating Generative AI with PyTorch II: GPT, Fast — PyTorch team (2023)](https://pytorch.org/blog/accelerating-generative-ai-2/)：附带 [gpt-fast](https://github.com/meta-pytorch/gpt-fast) 代码，用不到 1,000 行 PyTorch 代码结合编译、量化、投机解码与张量并行，一步步实现近 10× 推理加速。

<!--en:e6855df9-->
- [Which GPU for Deep Learning? — Tim Dettmers (2023)](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/)：最后更新于 2023 年 1 月，具体硬件示例已显陈旧，但从工作负载出发选购 GPU 的方法论与 :numref:`sec_hardware_buyers` 相得益彰。

<!--en:5d8b025f-->
**综述文献**

<!--en:5f8b0eff-->
- [A Survey on Efficient Inference for Large Language Models — Zhou et al. (2024)](https://arxiv.org/abs/2404.14294)：从数据、模型与系统三个层面梳理推理优化技术，并附有代表性方法的对比实验，可作为 :numref:`sec_model_serving` 的背景资料。

<!--en:774f6e59-->
- [A Survey on Large Language Model Acceleration Based on KV Cache Management — Li et al. (2024)](https://arxiv.org/abs/2412.19442)：系统介绍 :numref:`sec_model_serving` 所引入的 KV 缓存存储、压缩与淘汰方法，并附精选论文清单。

<!--en:eeeb051a-->
**保持前沿同步**

<!--en:bd3915f4-->
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) 与 [llama.cpp discussions](https://github.com/ggml-org/llama.cpp/discussions)：发布报告、量化结果、硬件实测与复现尝试的活跃社区；:numref:`sec_software_ecosystem` 介绍了如何权衡这类信息源。

<!--en:0b9f61a6-->
- [Pro Git — Chacon and Straub](https://git-scm.com/book/en/v2)：免费在线书籍，其中第 1–3 章与第 6 章涵盖了 :numref:`sec_developers_guide` 所假定的 Git 与拉取请求工作流。

<!--en:e76fff19-->
深度学习工具：从本地 Notebook 到分布式集群与模型服务<br>**可复现内核 · 托管运行时 · 云端经济学 · 硬件 Roofline · 开放权重产物 · 分布式训练 · 推理引擎**

<!--en:c169e67c-->
::: {.slide title="每项工具选型背后的四个系统问题"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:6a02baab-->
- **1. 能否装入显存？** 训练需在显存中保存参数、梯度、优化器矩（$16N$）与激活值；显存溢出（OOM）会在 FLOP/s 发挥作用前就中止运行。

<!--en:d07db932-->
- **2. 什么限制了吞吐量？** 训练与提示词预填充受计算限制，而批量大小为 1 的自回归解码受显存带宽限制。

<!--en:63b97272-->
- **3. 成本与可复现性**：优化完成一次结果的总成本（含配置、数据传出与抢占式实例恢复），并从第一个代码单元起锁定环境与 SHA。

<!--en:517c847d-->
::: {.slide title="系统容量规划的三条第一性原理公式"}

<!--en:b2d9898b-->
[定量法则]{.kicker}

<!--en:7fd2b1d8-->
- **训练状态与计算量**（§{sec_hosted_notebooks}、§{sec_hardware_buyers}、§{sec_training_systems}）：混合精度 Adam 占用 $16\text{ B/param}$，在 $N$ 个参数与 $D$ 个词元上消耗 $C \approx 6ND\text{ FLOPs}$。

<!--en:50b9507a-->
- **解码与检查点间隔**（§{sec_hosted_notebooks}–§{num:sec_model_serving}）：批量大小为 1 的解码以带宽 $\beta$ 流式读取 $B_w + B_{\text{kv}}$，Young 定律每隔 $\tau^* = \sqrt{2\delta M}$ 保存一次检查点。

<!--en:d694597f-->
::: {.slide title="第 §{num:chap_appendix_tools} 章路线图：从笔记本电脑到生产环境"}

<!--en:00be04d1-->
[本章架构]{.kicker}

<!--en:ad3d532b-->
- **§{sec_interactive_development}–§{num:sec_cloud_instances} Notebook、托管虚拟机与云计算**：内核状态纪律、`uv` 锁文件、Colab/Kaggle 持久化以及按完成结果计价的云端成本。

<!--en:46b2f579-->
- **§{sec_hardware_buyers}–§{num:sec_software_ecosystem} 硬件与生态**：容量与带宽 Roofline、面向 MoE 的统一内存、Arena Elo 分辨率以及 `safetensors`/SHA 锁定。

<!--en:931e7f99-->
- **§{sec_training_systems}–§{num:sec_utils} 扩展、服务与 D2L 内部机制**：DDP/FSDP2、3D 并行、连续批处理、PagedAttention 以及 D2L 单源构建系统。

<!--en:8142e7ce-->
::: {.slide title="贯穿全章的实操基准算例"}

<!--en:05adf916-->
[教学主线]{.kicker}

<!--en:06cebc8a-->
- **可复现环境与经济学**（§{sec_interactive_development}–§{num:sec_cloud_instances}）：`uv pip sync`、环境指纹以及覆盖 4090 / A100 / H100 且计入工程师时间的云端成本模型。

<!--en:f26e36ed-->
- **容量估算与核验**（§{sec_hardware_buyers}–§{num:sec_software_ecosystem}）：7B 训练状态（全量 $78\text{ GiB}$ 对比 QLoRA $\sim 4\text{ GiB}$）、解码带宽上界、Bradley-Terry 标准误（$347/\sqrt{v}$）与冻结清单。

<!--en:e6bc6299-->
- **分布式训练、服务与构建**（§{sec_training_systems}–§{num:sec_developers_guide}）：8 卡 FSDP2（$22\text{ GiB}$ 对比 DDP $95\text{ GiB}$）、连续批处理模拟器与前缀输出哈希。

<!--en:5ec7fbd8-->
::: {.slide title="如何研读本章并紧跟前沿"}

<!--en:123f19cf-->
[学习指南]{.kicker}

<!--en:33b7fe08-->
- **立即上手**（§{sec_interactive_development}–§{num:sec_hosted_notebooks}）：从这里开始，用 `uv` 在本地或借助 Colab 与 Kaggle 运行本书 notebook，避免临时会话丢失工作成果。

<!--en:50ebd20b-->
- **基础设施决策**（§{sec_cloud_instances}–§{num:sec_software_ecosystem}）：在租用云端 GPU、组装工作站或采用 Hugging Face 开放权重检查点之前先读这几节。

<!--en:ecb18b1a-->
- **扩展与贡献**（§{sec_training_systems}–§{num:sec_utils}）：将 §{sec_training_systems}–§{num:sec_model_serving} 与第 §{num:chap_performance} 章（*计算性能*）配合学习多 GPU 训练与大语言模型服务；读 §{sec_developers_guide} 参与 D2L 贡献，读 §{sec_utils} 查阅 `d2l` 实用工具。

<!--en:c10e68dc-->
- **配套参考**：结合 DeepMind 的《How to Scale Your Model》、Hugging Face 的《Ultra-Scale Playbook》与 Stanford CS336 一起阅读。

<!--en:05480b67-->
**下一节**（§{sec_interactive_development} Notebook）：Jupyter 内核的执行模型如何运作、隐蔽状态为何会破坏可复现性，以及如何用 `uv` 配置确定性的本地环境。
