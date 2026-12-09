<!--en:8265ce9c-->
# 生态系统

<!--en:e4002bc3-->
本书中的大多数模型都是从零开始在 Fashion-MNIST 或《时光机器》上训练的，以便让每一步都清晰可见。但真实项目极少如此起步，它们往往站在他人的成果之上：一个预训练检查点、一份公开数据集，或随论文发布的代码。假设你想构建一个为小公司分拣客服工单的模型，在 Hugging Face Hub 上搜索文本分类器会返回超过十万个候选模型，每个都有下载量，许多还附带模型卡与基准分数。你该先试哪一个？它报告的分数在你的工单上还成立吗？明年你加载的模型，还会是今天评测的那个版本吗？

<!--en:8afbf452-->
这些问题关乎证据与身份标识，而非训练本身。回答它们意味着像软件工程师对待依赖包那样对待外部产物：去社区维护的源头寻找，依据自有任务上的实测而非仅凭榜单排名做判断，并记录所使用的确切版本与许可证。缺少这些记录，结果便无法复现；而且在加载外部检查点之前也应先核查其文件格式。本节紧接硬件章节之后，因为模型选型与机器选型彼此制约。我们先看去哪里寻找模型、数据集与论文，再看如何解读基准与排行榜、有哪些值得关注的信息源，最后介绍如何锁定版本、核查安全性与审查下载产物的许可证。

<!--en:ab206d43-->
## 模型、数据与论文的来源

<!--en:768d2c33-->
### 模型

<!--en:fe38dc73-->
截至 2026 年 11 月，[Hugging Face Hub](https://huggingface.co/models) 收录了超过三百万个公开模型。每个模型都托管在 Git 仓库中，附带模型卡，并与本书使用的各类库集成。热度并不等于适用，因此应按任务检索、查看更新时间与下载量，并阅读模型卡。以下平台可作为 Hub 的补充：

<!--en:b11284eb-->
* [ModelScope](https://modelscope.cn/)（阿里巴巴的模型中心）承载了中文开放模型生态的很大一部分，截至 2026 年 11 月托管了超过 280,000 个模型。

<!--en:50c40048-->
* [Kaggle Models](https://www.kaggle.com/models) 收录了精选权重，直接融入 Kaggle 的竞赛与 notebook 生态（:numref:`sec_hosted_notebooks`）。

<!--en:30e9ead0-->
* [Ollama 模型库](https://ollama.com/library) 提供精简的精选模型清单，专门面向本地推理运行时打包（:numref:`sec_model_serving`）。

<!--en:d3a7b0b8-->
* [`timm`](https://huggingface.co/timm) 汇聚了丰富的视觉骨干网络，而 [Civitai](https://civitai.com/) 托管社区图像生成检查点与 LoRA 适配器。

<!--en:0194f28a-->
### 数据集

<!--en:a63e5321-->
[Hugging Face Datasets](https://huggingface.co/datasets)（截至 2026 年 11 月收录逾一百万份公开数据集）与 [Kaggle](https://www.kaggle.com/datasets) 覆盖了绝大多数监督学习需求。对于预训练规模的文本语料，谱系从原始的 [Common Crawl](https://commoncrawl.org/) 一路演进到各类过滤衍生集：[FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) 在 2024 年发布时包含 15 万亿词元，后续版本加入新抓取后超过 18.5 万亿词元；多语言版 FineWeb2 则将同一清洗流水线扩展到逾 1,000 种语言。FineWeb 如今已成为预训练常用的开放基准，扮演着 2019 年随 T5 发布的 C4 当年所扮演的角色。对于图像–文本对，[DataComp](https://www.datacomp.ai/) 提供了 LAION 之外的替代方案，强调可控的数据集构建与评估。较早期或体量极为庞大的语料有时只能通过 [Academic Torrents](https://academictorrents.com/) 获取。无论来自何处，数据集与模型一样都有版本、许可证与已知失效模式，采用前务必阅读文档。

<!--en:8e2f2fc8-->
### 论文与代码

<!--en:e2a51fef-->
新成果通常最先出现在 [arXiv](https://arxiv.org/list/cs.LG/recent)。[Hugging Face Papers](https://huggingface.co/papers) 维护每日精选首页并将论文链接到对应代码；当多年来承担论文–代码–基准索引角色的 Papers with Code 于 2025 年 7 月关闭后，Hugging Face Papers 接棒了这一功能（原网址现已重定向至此，历史数据以冻结[归档](https://github.com/paperswithcode/paperswithcode-data)形式留存）。这一变故提醒我们不要让项目强依赖单一外部索引。[Semantic Scholar](https://www.semanticscholar.org/) 与 [alphaXiv](https://www.alphaxiv.org/) 有助于检索与讨论。开源代码通常托管在 GitHub 上，那里的 issue 历史、近期提交记录与社区复现报告都是论文之外的重要证据。

<!--en:6e3024d2-->
## 基准测试与排行榜

<!--en:91ca44af-->
排行榜按某一项指标给模型排序，而你的项目需要的是在另一项指标——自有任务——上表现出色的模型。静态基准还会随时间老化：模型会刷到饱和，或者考题会泄漏进训练数据。两次退役事件印证了这两点：曾在逾万个开放模型上跑固定基准的 Open LLM Leaderboard 在 2024 年因基准饱和更换题库，并于 2025 年退役；2026 年 2 月，OpenAI 宣布停止汇报面向编程智能体的真实 GitHub 问题集 SWE-bench Verified，理由是数据污染以及部分测试会错误拒绝正确补丁，并改推更难的 [SWE-bench Pro](https://labs.scale.com/leaderboard/swe_bench_pro)。因此模型选型应当综合多类证据：

<!--en:d3bacae0-->
* [Arena](https://arena.ai/)（原 LMArena 与 Chatbot Arena）通过盲测成对人类偏好给模型排名。它度量的是网站用户的平均偏好，未必等同于目标任务的真实需求。

<!--en:42dca9b9-->
* [LiveBench](https://livebench.ai/) 通过定期发布新题并保留最新题库来抑制污染。

<!--en:d1744061-->
* 能力专项基准（如面向编程智能体的 [SWE-bench](https://www.swebench.com/)）遵循“每项能力配一套基准”的格局；数学、长上下文与安全性各有专门基准。

<!--en:9c20ed5c-->
* [Artificial Analysis](https://artificialanalysis.ai/) 跨模型与服务商综合测量质量、价格与延迟。

<!--en:6a48e4e7-->
* [OpenRouter 排行榜](https://openrouter.ai/rankings) 按客户实际发送的词元量排序，这是一种显示偏好，当它与质量榜单出现分歧时尤其富有启发性。

<!--en:84a5c2af-->
筛出候选短名单后，务必从目标任务构造一份小型评测集并逐一实测。在目标任务上，榜单上紧挨着的两个模型往往拉开远大于榜单分差的差距，甚至排序颠倒。全书一贯强调的评测纪律（留出数据、有意义的基线、错误分析）不仅适用于*训练*模型，同样适用于*挑选*模型。

<!--en:461bb693-->
## 信息源

<!--en:6ec61dba-->
新模型、新论文与新工具每天都在涌现，没人能读完所有公告。维护一小套有意识筛选的信息源，远比被永不停歇的信息流淹没更容易判断质量。截至 2026 年 11 月，一套切实可行的组合如下：

<!--en:c6cd78cc-->
* [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)：聚焦开放权重发布、量化方案、硬件实测与复现尝试的社区。

<!--en:66bd6769-->
* Hugging Face Papers 的每日精选，替代每天涌入数百篇论文的原始 arXiv 列表。

<!--en:288c3869-->
* 一份行业通讯，例如 Andrew Ng 的 [*The Batch*](https://www.deeplearning.ai/the-batch/)、Jack Clark 的 [*Import AI*](https://importai.substack.com/)，或 Sebastian Raschka 的 [*Ahead of AI*](https://magazine.sebastianraschka.com/)。

<!--en:8772f5e3-->
* 系统方向关注 [GPU MODE](https://github.com/gpu-mode/lectures) 课程与社区，开放研究方向关注 [EleutherAI 社区](https://www.eleuther.ai/community)。

<!--en:2dce62e7-->
社交媒体是各实验室宣布新成果的地方——用它来发现线索，但在引用时要回到论文或模型卡本身。本章导言（:numref:`chap_appendix_tools`）列出了系统性的长篇参考资料。

<!--en:c3787fe1-->
## 管理外部产物

<!--en:42c34af9-->
### 锁定修订版

<!--en:5dde2c97-->
模型远不止是权重文件。分词器、预处理流程、配置、许可证与修订版共同决定了结果能否复现（:numref:`fig_tools_model_artifact`）。

<!--en:a375b7c0-->
![可复用的模型产物将配置、权重、预处理、文档与不可变修订版整合在一起。](../img/tools-ecosystem-artifact.svg)

<!--en:45b964ab-->
Hub 仓库本质上是 Git 仓库，只要作者推送新提交，`main` 分支就会移动。为了确保明天加载到的还是同一批文件，请下载指定的提交：

<!--en:8b3d1c8c-->
一份简洁的清单就能显式记录模型身份。在生产环境中，还应补上文件哈希、库版本与评测记录：

<!--en:72f399f3-->
同样的版本锁定规则也适用于*衍生*产物。缺少基座模型修订版的 LoRA 适配器是不完整的，而量化转换产物（GGUF 或 AWQ，见 :numref:`sec_model_serving`）属于新产物，必须核验其相对于源模型的数值保真度。`Artifact` 中的 `parent` 字段正是用来记录衍生产物的来源。

<!--en:3800e5b4-->
### 安全性与许可证

<!--en:0adddbdb-->
下载的模型是你软件供应链的一环，面临与任何第三方库相同的安全与许可问题：

<!--en:cdae7bcc-->
* 优先选用 **safetensors**，这种容器只存放张量数据。早期的 pickle 格式检查点在加载时可能触发未预期的代码运行；Hub 会扫描这类文件中的已知风险模式，但这只能降低风险而无法彻底消除。

<!--en:99d287cc-->
* `trust_remote_code=True` 会在你的机器上运行来自仓库的 Python 代码。务必先阅读并锁定该代码，仅在架构确实需要时才启用该选项。

<!--en:22d9c135-->
* “开放”涵盖范围极广的许可证：宽松的 Apache 或 MIT 权重、附带商业门槛的可接受使用协议、仅限研究用途的发布，以及需要按账户签署条款的受限模型。务必记录所锁定修订版对应的许可证，因为仓库可能在不同修订版之间更改许可证。

<!--en:79328723-->
* Hub 客户端会缓存下载的每个文件，`~/.cache/huggingface` 动辄占用数十乃至数百 GB。`hf cache ls` 可列出缓存，`hf cache rm` 删除指定仓库或修订版，`hf cache prune` 清理不再被任何分支或标签指向的修订版以及未完成的下载。

<!--en:cdabafa9-->
养成这些习惯后，在中心找到的模型就成了可论证、可复现、可审计的依赖项。但它们并不能回答模型在你的任务上是否够好——唯有在你自己的数据上做评测才能给出答案，下面的练习将说明需要多大的评测集才能区分两个模型。

<!--en:30ac03ff-->
## 小结

<!--en:74114123-->
预训练模型、数据集与论文主要分布在 Hugging Face Hub 及其补充平台和 arXiv 上。偏好排名、抗污染基准、专项能力基准以及价格与延迟数据各自度量不同侧面，且基准会随模型饱和或记忆而退役，因此没有任何单一榜单能一锤定音。模型选型必须建立在自有任务构建的小型评测集与误差棒之上。每个外部产物都是供应链依赖：锁定其修订版、优先使用 safetensors、审阅远程代码，并记录其许可证与父产物来源。

<!--en:2294243a-->
## 练习

<!--en:e809b666-->
1. **Arena 上的分差**。Arena（原 LMArena）用 :numref:`sec_regularized` 的 Bradley–Terry 模型拟合两两投票 :cite:`Chiang.Zheng.Sheng.ea.2024`，并按 Elo 标度报告分数。忽略平局时，模型 A 击败模型 B 的概率为
   $$P(A \succ B) = \frac{1}{1 + 10^{-(R_A - R_B)/400}},$$
   其中 $R_A$ 与 $R_B$ 为报告分数。
    1. 计算分差 $R_A - R_B$ 为 10、20、50 与 100 分时的胜率。
    1. 在 $R_A = R_B$ 附近对 $P(A \succ B)$ 做线性化，证明由实力相近两模型间的 $v$ 次独立投票估计出的分差 $R_A - R_B$，其标准误约为 $347/\sqrt{v}$ 分。需要多少次投票，20 分的差距才能偏离零达到两倍标准误？
    1. 模型 A 在全部投票中领先模型 B 20 分。但在与你任务相似的 10% 提示词投票上，B 赢了 60%。A 在其余投票上的胜率是多少？这一结果对在 A 与 B 之间做选择有何启示？
   :exlabel:`ex_software-ecosystem-rating-gaps`

<!--en:9ecaecba-->
1. **修订版究竟锁定了什么**。一个 Hugging Face 仓库可以通过 `main` 分支、标签（如 `v1.0`）、拉取请求引用（如 `refs/pr/3`）或 40 位提交哈希来寻址。
    1. 这些标识符中哪些永远指向同一批文件，哪些明天可能指向不同文件？谁有权移动它们？数据集仓库采用相同寻址方式，`HuggingFaceFW/fineweb` 将每个历史版本保留在同名分支（如 `v1.3.0`）中。训练清单应当记录该数据集的哪个标识符？
    1. 某仓库已锁定提交中的 `config.json` 包含 `auto_map` 条目 `"AutoModelForCausalLM": "other-org/shared-code--modeling.MyModel"`。启用 `trust_remote_code=True` 时，`transformers` 会从 `other-org/shared-code` 仓库导入 `modeling.py`。阅读 `transformers/dynamic_module_utils.py` 中的 `get_class_from_dynamic_module`：若你只传入当前仓库的提交 `revision`，实际运行的会是 `modeling.py` 的哪个修订版？清单因此还必须记录什么？
    1. 即使涉及的所有仓库都锁定到了具体提交，列举三个位于仓库之外、仍会改变加载模型输出的因素。

<!--en:da79bc8c-->
1. [code] **加载时运行的代码**。Python 的 `pickle` 在重建对象时，会调用对象 `__reduce__` 方法返回的可调用对象及其参数。
    1. 编写一个类，使其 `__reduce__` 返回 `(print, ("code ran during load",))`。将其实例连同一个张量放入字典并用 `torch.save` 保存，随后用 `torch.load` 加载两次：一次用默认参数，一次用 `weights_only=False`。两次各发生什么？在同时包含 `model.safetensors`、`tf_model.h5` 与 `flax_model.msgpack` 的 `openai-community/gpt2` 仓库中，哪一个文件是由同一套反序列化机制读取的？
    1. 即使设为 `weights_only=True`，`torch.load` 仍会解释 pickle 操作码流，只是仅放行白名单内的类与函数。在 PyTorch 2.5.1 及更早版本中这一限制曾存在绕过问题（CVE-2025-32434）。为何 safetensors 加载器不需要这样的白名单？从不受信任的仓库加载 safetensors 模型时，仍然存在哪些风险？

<!--en:9800612e-->
1. [extended] **面向具体任务的模型选型**。● 挑选一个你熟悉的任务，例如回答本领域的支持问题，或从日常文档中抽取字段。
    1. 结合 Arena 或 LiveBench、一项对应你任务能力的专项基准以及 Artificial Analysis，筛出三个候选模型。各榜单在哪些地方排序不一致？结合各榜单实际度量的内容解释每一处分歧。
    1. 从你的任务构造一份评测集。根据 :numref:`subsec_mdl-paired-comparisons` 的配对比较标准误分析，按足以改变你决策的最小准确率差确定样本量。同时加入一个随机基线与一个简单启发式基线（如最高频答案或关键词匹配）。
    1. 在评测集上运行候选模型与基线。报告每个模型的得分及其标准误，以及每对模型之差及其配对标准误。哪些差异达到了统计分辨？你的排序与公开榜单一致吗？

    *改编自 Chip Huyen，《[Machine Learning Systems Design](https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html)》“Model selection”一节。*
   :exlabel:`ex_software-ecosystem-pick-task-you-care`

<!--en:994bc08b-->
1. [code] **从零实现张量容器**。● 一个 safetensors 文件由 8 字节无符号小端整数 $N$、$N$ 字节 UTF-8 JSON 头部以及字节缓冲区三部分组成。头部将每个张量名称映射到其 `dtype`（如 `"F32"` 或 `"I64"`）、`shape` 以及相对于缓冲区起点的字节位置对 `data_offsets`（`[begin, end)`）；可选键 `__metadata__` 将字符串映射到字符串。张量按小端字节序与行主序存储。
    1. 仅使用 `json`、`struct` 与 `numpy`，为 NumPy 数组字典编写 `save_tensors(path, tensors, metadata)` 与 `load_tensors(path)`，验证读写回环能精确复原数组。若已安装 `safetensors` 包，同时验证 `safetensors.numpy.load_file` 能读取你生成的文件。
    1. 为 `load_tensors` 增加一个参数，通过 `np.memmap` 按名称加载单个张量而不读取缓冲区的其余部分。
    1. 使用两次 HTTP Range 请求，仅读取 `openai-community/gpt2` 在修订版 `607a30d783dfa663caf39e06633721c8d4cfcd7e` 下 `model.safetensors` 的头部，并根据形状汇总存储的数值总数。为什么总数超过了 GPT-2 small 的 1.24 亿参数？
    1. 列出加载器在信任未知来源头部前必须执行的校验项。针对每一项校验构造一个畸形文件，并确认你的加载器全部予以拒绝。

<!--en:22e59a86-->
[讨论](https://d2l.discourse.group/t/36845)

<!--en:76552394-->
生态系统：预训练模型、数据集、排行榜与供应链安全<br>**模型中心 · FineWeb 与 DataComp · 基准污染 · Arena Elo · 提交锁定 · safetensors 与 pickle · 许可证**

<!--en:5722cf67-->
::: {.slide title="外部产物即供应链依赖"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:14a8fba9-->
- **1. 发现与领域选型**：从逾 300 万公开检查点中筛选短名单，并核验榜单分数在自有领域数据上是否依然成立。

<!--en:fccf1f95-->
- **2. 逐位身份与可复现性**：锁定权重、配置与分词器对应的精确 40 位 Git 提交 SHA，确保六个月后运行结果分毫不差。

<!--en:e243832e-->
- **3. 安全与法律合规**：使用 `safetensors` 避免 pickle 反序列化安全风险，并在部署前核查该提交对应的许可证条款。

<!--en:4a283476-->
::: {.slide title="社区托管模型与权重的平台"}

<!--en:a1e47a6f-->
[模型仓库]{.kicker}

<!--en:66042de8-->
- **基础与全球中心**：Hugging Face Hub（$3\text{M+}$ 基于 Git 的仓库，配 `safetensors` 与模型卡）与 ModelScope（$280\text{K+}$ 模型）。

<!--en:ba0384eb-->
- **托管与本地推理目录**：Kaggle Models 无需下载即可直接挂载至 `/kaggle/input`，而 Ollama 将量化 GGUF 权重与对话模板打包交付。

<!--en:42d5fa29-->
- **垂直领域集合**：`timm` 标准化 PyTorch 视觉骨干网络，Civitai 托管扩散模型适配器。

<!--en:5011ce52-->
::: {.slide title="开放数据集与网页级预训练谱系"}

<!--en:0cfcd846-->
[数据仓库]{.kicker}

<!--en:97d1ae16-->
- **网页级文本预训练谱系**：原始 Common Crawl WARC 归档 $\to$ 过滤版 **C4**（T5，2019）$\to$ **FineWeb**（$15\text{T}\to 18.5\text{T+}$ 去重词元）与 **FineWeb2**（$1{,}000+$ 语言）。

<!--en:325f6874-->
- **监督与多模态语料**：HF/Kaggle Datasets 提供 Arrow 流式读取，**DataComp** 构建可审计的图像–文本对，Academic Torrents 分发数 TB 级归档。

<!--en:a8bd8adf-->
::: {.slide title="追踪论文、代码与复现"}

<!--en:dc34dc41-->
[研究发现]{.kicker}

<!--en:f5cd3ea0-->
- **主要发现渠道**：**arXiv**（`cs.LG`、`cs.CL`、`cs.CV`）、**Hugging Face Papers**（直接关联预印本、权重、数据集与 GitHub 代码）以及 **Semantic Scholar / alphaXiv**。

<!--en:77cfe49d-->
- **Papers with Code 的教训**（2025 年 7 月关闭）：中心化基准索引可能随时下线——切勿让构建或评测流水线依赖单一外部网站持续在线。

<!--en:e37abf3d-->
::: {.slide title="为何静态排行榜会老化与饱和"}

<!--en:594ccb1e-->
[基准衰减]{.kicker}

<!--en:70a153c2-->
- **三种衰减机制**（古德哈特定律）：网页抓取导致的测试集污染、在数千个检查点融合上的选择过拟合，以及有缺陷单元测试上的天花板饱和。

<!--en:c6e0f98e-->
- **标志性退役**：静态 **Open LLM Leaderboard** 因任务饱和于 2025 年退役，**SWE-bench Verified** 被抗污染的 **SWE-bench Pro** 取代（2026 年 2 月）。

<!--en:25e20a8e-->
::: {.slide title="五类互补的模型证据"}

<!--en:0db7f655-->
[评估候选模型]{.kicker}

<!--en:4a924f3b-->
- **人类偏好与动态测试**：**Arena**（`arena.ai`）度量盲测成对人类偏好（Elo），而 **LiveBench** 轮换保留客观题以对抗污染。

<!--en:1bd88520-->
- **能力、经济学与用量**：结合专项能力套件（SWE-bench Pro）、**Artificial Analysis**（质量对比 tok/s 与 $\$/\text{M}$ 词元）以及 **OpenRouter** 生产词元用量。

<!--en:7d746d8f-->
::: {.slide title="成对 Arena 评分的统计分辨率"}

<!--en:562533ca-->
[Bradley-Terry Elo 数学]{.kicker}

<!--en:4e0e18dd-->
- **样本量要求**：$+20$ 的 Elo 差距（$52.9\%$ 胜率）需要 **$v \ge (347/10)^2 \approx 1{,}204$ 次直接对决投票**才能刚刚达到 $2\,\text{SE}$。

<!--en:0d249d00-->
- **领域混合逆转**：在全局领先 $+20$ Elo 的模型，在匹配目标领域任务的 $10\%$ 提示词上仍可能输掉 **$40\%\text{--}60\%$**。

<!--en:5c9dca94-->
::: {.slide title="面向具体任务的评测纪律"}

<!--en:0275ea91-->
[为自有领域选型]{.kicker}

<!--en:142e625a-->
- **1. 筛选 3–4 个候选**：按许可证、参数量与显存/延迟上限过滤公开榜单。

<!--en:9ec971e6-->
- **2. 确定配对领域评测集规模**：抽样真实业务输入，按配对标准误 $\text{SE} = \sqrt{(p_{10} + p_{01})/n}$ 确定 $n$，并纳入平凡基线与快速启发式基线。

<!--en:5e6e3436-->
- **3. 审查分歧样本对**：上线前逐条审计模型 A $\neq$ 模型 B 的样例。

<!--en:68c1aca9-->
::: {.slide title="可复现模型产物的解剖"}

<!--en:e92caa5b-->
[产物身份]{.kicker}

<!--en:178563f0-->
一个“模型”绝不只是一个权重张量文件——要复现其预测，必须在不可变修订版上同时锁定五个耦合组件：

<!--en:490035e7-->
- **1. 配置文件**（`config.json`、`generation_config.json`）：架构超参数、RoPE 缩放以及默认采样/停止词元。

<!--en:33d6d0b8-->
- **2. 权重**（`*.safetensors`）：精确数值数据类型或量化格式下的张量参数。

<!--en:da602b6f-->
- **3. 预处理与分词器**（`tokenizer.json`、对话模板）：词表合并规则、特殊词元 ID 以及系统/用户角色格式。

<!--en:e544f7a4-->
- **4. 文档与许可证**（`README.md`、`LICENSE`）：该修订版下的预期用途、评测结果与法律条款。

<!--en:ab1c100a-->
- **5. 不可变修订版**（40 位 Git SHA）：将上述四个组件冻结在同一时间点。

<!--en:08d7f53a-->
::: {.slide title="锁定不可变修订版与记录清单" layout="tight"}

<!--en:f61edcd4-->
[依赖锁定]{.kicker}

<!--en:23dce963-->
Hub 仓库都是 Git 仓库：`main` 分支、版本标签（`v1.0`）或拉取请求引用（`refs/pr/3`）明天都可能被仓库所有者移动或强制推送覆盖。

<!--en:6f9f2502-->
- **锁定 40 位提交 SHA**：

<!--en:918d9582-->
- **用 `parent` 追踪谱系**：缺少基座模型精确 `parent` 提交 SHA 的 LoRA 适配器或量化 GGUF/AWQ 导出是不完整的。

<!--en:9c7befea-->
::: {.slide title="锁定不可变修订版与记录清单（代码）" layout="tight"}

<!--en:f61edcd4-2-->
[依赖锁定]{.kicker}

<!--en:f80d8a47-->
::: {.slide title="检查点安全：Pickle 风险与 Safetensors"}

<!--en:ad78bed4-->
[安全反序列化]{.kicker}

<!--en:10ed3fea-->
- **为何早期 `pickle` 检查点（`.bin` / `.pt`）存在风险**：`pickle` 是一套栈虚拟机，其 `__reduce__` 操作码会在加载时调用任意 Python 可调用对象（例如 `torch.load(..., weights_only=False)`）；即便是 `weights_only=True` 的白名单也曾被绕过（**CVE-2025-32434**）。

<!--en:46655f28-->
- **为何 `safetensors` 从构造上即安全**：仅存储 8 字节头部长度、纯 UTF-8 JSON 头部（`dtype`、`shape`、`[begin, end)` 偏移）与平坦张量字节——零可执行操作码，且支持瞬时零拷贝 `mmap`。

<!--en:d67db5d6-->
::: {.slide title="审计远程代码、许可证与本地缓存膨胀"}

<!--en:16511db8-->
[供应链运维]{.kicker}

<!--en:226c3219-->
- **1. `trust_remote_code=True` 与 `auto_map`**：会运行仓库内的 `.py` 文件；若 `config.json` 引用了外部代码仓库，必须同时锁定**两者**的提交 SHA。

<!--en:61463762-->
- **2. 锁定 SHA 对应的许可证**：区分 Apache-2.0/MIT 与自定义可接受使用条款（如 MAU 上限）或非商业 CC-BY-NC 权重。

<!--en:bd5b8c10-->
- **3. 缓存磁盘卫生**：用 `hf cache ls`、`hf cache rm` 与 `hf cache prune` 检视并清理 `~/.cache/huggingface` 中的过期大文件。

<!--en:d116609d-->
::: {.slide title="打造高信噪比的信息食谱"}

<!--en:36b7e254-->
[保持前沿同步]{.kicker}

<!--en:17dcb972-->
面对每天数百篇预印本与模型上传，用一小套可核验的一手信源取代漫无目的刷社交媒体：

<!--en:8f84d772-->
- **每日与每周研究精选**：
  - **Hugging Face Papers**：每日社区精选预印本，直接关联代码与权重。
  - **一份技术通讯**：例如 Sebastian Raschka 的 *Ahead of AI*、Jack Clark 的 *Import AI* 或 Andrew Ng 的 *The Batch*。

<!--en:6a63e0dc-->
- **系统、内核与实验验证**：
  - **`r/LocalLLaMA` 与 `llama.cpp` 讨论区**：真实量化测试、吞吐量实测与复现报告。
  - **GPU MODE 与 EleutherAI**：深入的内核课程、分布式训练复盘与开放预训练研究。

<!--en:43c8a806-->
- **引用准则**：用公告发现线索，但始终核验并引用一手论文、数据手册或模型卡。

<!--en:c041d63c-->
::: {.slide title="概念自测：排行榜、版本锁定与安全"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:e05a9405-->
用以下三个问题检验供应链与评测判断力：

<!--en:d9f19391-->
1. 两个模型在 Arena 排行榜上经过 $v = 400$ 次直接对决投票后相差 $15$ Elo 分。这一差距具有统计显著性吗？

<!--en:b7e96963-->
2. 流水线中的每个仓库都锁定到了 40 位提交 SHA 并加载 `model.safetensors`。列举三个位于 Hub 仓库*之外*、仍会导致跨机器输出变化的因素。

<!--en:19f62a62-->
3. 检查 `openai-community/gpt2`（GPT-2 small，$124\text{M}$ 参数）的 `safetensors` 头部并汇总所有张量形状，得到 $\sim 137\text{M}$ 个数值。为何文件头部总数超过 $124\text{M}$？

<!--en:557b98b6-->
**答案**：

<!--en:5f20bca3-->
1. **不显著**。在 $v = 400$ 次投票下，标准误为 $\text{SE} \approx 347 / \sqrt{400} = 17.35$ Elo 分。$15$ 分差距不到 $1\,\text{SE}$（完全落在抽样噪声内）。

<!--en:8e32f93a-->
2. (i) **推理引擎/内核版本与硬件浮点结合律**（CUDA/cuBLAS/vLLM 版本、GPU 架构、批量大小改变归约顺序）；(ii) **系统提示词/对话模板封装或运行时时钟/工具输出**；(iii) **未设种子或硬件相关的随机数采样**（`temperature > 0`）。

<!--en:18602965-->
3. 文件还保存了非参数缓冲区：12 层中每层形状为 $1 \times 1 \times 1024 \times 1024$ 的因果注意力掩码 `attn.bias`（$12 \times 1024^2 \approx 12.6\text{M}$ 个值），加上 124.4M 参数正好等于头部总数。

<!--en:72fb60e6-->
::: {.slide title="小结：驾驭开源生态系统"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:997bdde2-->
| 生态层级 | 常见失效模式 | 工程最佳实践 |

<!--en:dacb4f13-->
| **模型与数据集发现** | 只按总下载量或社交媒体热度挑选 | 按任务、许可证、更新时效与架构匹配度筛选；阅读模型卡与数据集卡 |

<!--en:c705f39c-->
| **排行榜解读** | 把单一静态榜单当作绝对真理 | 交叉印证 Arena、LiveBench、能力专项套件、Artificial Analysis 与 OpenRouter 用量 |

<!--en:3565369e-->
| **模型选型** | 不经领域测试直接上线榜单冠军 | 按配对标准误确定规模构建任务专属评测集，并与简单基线对比 |

<!--en:185c98b6-->
| **版本可复现性** | 加载 `revision="main"` 或浮动版本标签 | 锁定不可变的 40 位 Git 提交 SHA，并在冻结清单中记录 `parent` 谱系 |

<!--en:b316cb0c-->
| **检查点安全** | 加载不受信任的 pickle `.bin`/`.pt` 文件或未经审阅的远程代码 | 要求使用 `safetensors`，审阅并锁定所有引用仓库中的 `trust_remote_code=True` 模块 |

<!--en:aca7f132-->
| **许可与磁盘卫生** | 误以为“开放权重”等于 Apache-2.0；任由缓存大文件塞满磁盘 | 记录精确锁定提交的许可证，并用 `hf cache prune` 清理 `~/.cache/huggingface` |
