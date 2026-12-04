<!--en:6e00f32f-->
# Colab 与 Kaggle

<!--en:eab65bb5-->
上一节在你的本地机器上配置了本书的 notebook。但许多读者手头并没有合适的机器：没有 GPU 的笔记本电脑、禁止安装软件的学校机房电脑，或者一台平板电脑。[Google Colab](https://colab.research.google.com/) 与 [Kaggle](https://www.kaggle.com/code) 正是面向这些读者。两者都会在浏览器中打开一份运行于临时借用虚拟机上的 notebook，预装了 Python 与主流框架，并在配额范围内于有空闲资源时提供免费 GPU。

<!--en:cd3448aa-->
借来的机器会带来本地机器不会遇到的问题：明天哪些东西还在？假设你安装了一个包，下载了 Fashion-MNIST，并训练了一个小时分类器。平台在你连接时创建这台虚拟机，而在会话结束、空闲超时或达到配额上限时将其销毁。第二天早上，notebook 本身以及你显式存到持久存储里的文件都还在；而安装的包、下载的数据集以及写到本地磁盘上的检查点全都消失了。

<!--en:df108e15-->
解决办法是把运行时视作可随时替换的消耗品。只要 notebook 记录了重建环境所需的步骤，并显式保存必须留下的产物，它就能在 Colab、Kaggle 与本地内核上同等运行，即便平台更新了底层软件镜像也无妨。下面我们介绍本书的启动按钮如何对接这两个平台、两个平台的差异，以及如何编写能扛过机器重建的环境配置单元。

<!--en:5f7e7c77-->
![托管运行时是临时的；只有显式保存之后，notebook、数据与检查点才会持久化。](../img/tools-hosted-lifecycle.svg)

<!--en:70177e12-->
:numref:`fig_tools_hosted_lifecycle` 展示了这一生命周期。运行时可能因闲置而停止、触及会话时长上限，或在下次打开时换上新的软件镜像。只要 notebook 记录了重建运行时所需的全部信息，重跑一次配置单元的代价微乎其微，而本书的 notebook 正是按这一原则编写的。

<!--en:59e06a93-->
## 启动本书的 Notebook

<!--en:d359e4ab-->
本书每一个包含代码的页面都提供一个 **Run notebook** 控件，内含三项操作：**Colab**、**Kaggle** 与 **Download**。该控件跟随当前激活的框架标签页，提供对应标签页的 PyTorch、TensorFlow 或 JAX 版本 notebook。若某个标签页没有托管 notebook（例如 MXNet），控件会显示 *Notebook unavailable*。不使用深度学习框架的页面则只提供单一的 NumPy 版本 notebook。这些 notebook 存放在公开 GitHub 分支的稳定路径上，并记录了构建它们所对应的源码修订版。凡是导入 `d2l` 的 notebook 都会在开头附带一个自动生成的配置单元：对兼容的预装包直接保留，对不兼容的包安装本书测试通过的版本，并从 GitHub 下载对应修订版的 `d2l` 辅助模块。

<!--en:f4d0ecee-->
![源页面、生成的 notebook 分支与平台启动是三个独立阶段，彼此之间保持稳定的页面到 notebook 映射。](../img/tools-notebook-pipeline.svg)

<!--en:4214432d-->
两种启动方式会将你的工作保存在不同的位置：

<!--en:4dd002f9-->
* **Colab 打开的是指向 GitHub 的链接**。网址形如 `colab.research.google.com/github/<org>/<repo>/blob/<branch>/<path>.ipynb`，Colab 每次打开都会直接从 GitHub 拉取该 notebook。你看到的永远是当前已发布的版本，但你的修改不会写回 GitHub。要保留改动，请使用 **File → Save a copy in Drive**，或下载 `.ipynb` 文件。

<!--en:6be96a56-->
* **Kaggle 导入一份独立副本**。本书将 notebook 的原始网址传给 Kaggle 导入器（`kaggle.com/kernels/welcome?src=...`），后者会在你的 Kaggle 账户下新建一份私有 notebook，因此使用前需要登录账户。你的副本与本书相互独立：本书更新时它不会跟着变，而你在 Kaggle 上保存版本即可保留自己的改动。

<!--en:1f667ff8-->
在这两种方式下，启动链接指向的都是公开路径上可读的 notebook，你可以在运行前先检查其内容。遇到互联网上任何“Open in Colab”徽章时也应如此：先核实来源仓库并通读配置单元，再决定是否运行。

<!--en:823b811b-->
## Colab

<!--en:7d6f27f1-->
### 免费层级资源

<!--en:6c892c0d-->
Colab 免费层级提供 GPU 与 TPU，但其 [FAQ](https://research.google.com/colaboratory/faq.html) 既不保证具体硬件型号，也不保证固定配额：截至 2026 年 11 月，文档明确声明加速器类型随时间变化且用量限制会动态波动。单次 notebook 运行时长上限为 12 小时（取决于资源余量与你的使用情况），闲置运行时会自动超时断开。免费用户最常分到的是配备 16 GB 显存的 T4，但这并非服务承诺。

<!--en:5cb02741-->
菜单里显示的是你*申请*的配置，而不是实际*分到*的配置，因此我们用代码检查运行时：

<!--en:e87e1244-->
该单元通过 Colab 启动时预加载的 `google.colab` 模块识别 Colab，通过工作目录识别 Kaggle。至于加速器，PyTorch 可查询 `torch.cuda.is_available()` 与 `torch.cuda.get_device_properties(0)`，TensorFlow 查询 `tf.config.list_physical_devices("GPU")`，JAX 查询 `jax.devices()`。不过，即便检测到了加速器，也并不保证你的工作负载装得进它的显存。

<!--en:c365252c-->
在免费层级之外，Colab 通过 Pay As You Go 以及 Pro 和 Pro+ 订阅出售*计算单元*（compute units）。账户余额可以提升获得加速器的机会，但同样不保证特定型号。单价与消耗速率会随时调整，估算费用前请先查看购买页面。

<!--en:581c7d5d-->
### 运行时版本与命令行

<!--en:c21c85e7-->
Colab 会定期更新软件镜像，有时会导致上个月还能运行的 notebook 出现兼容问题。自 2025 年 9 月起，用户可在 **Runtime → Change runtime type** 中为 notebook 选定带日期的*运行时版本*。截至 2026 年 11 月，旧版本自发布起保留一年，连接旧版本需耗时两到三分钟。官方建议日常任务采用最新运行时搭配固定版本的依赖库，而多人共享的课程材料等 notebook 则固定运行时版本。

<!--en:6dc18545-->
2026 年 6 月面向 Linux 与 macOS 发布的 [Colab CLI](https://github.com/googlecolab/google-colab-cli) 允许从终端或编程智能体驱动同样的运行时：`colab new` 分配运行时，`colab exec` 在其上运行脚本或 notebook，`colab stop` 释放资源。

<!--en:aa40fa12-->
### 保存工作成果

<!--en:6d02b4cc-->
Colab 将成果保存在 Google Drive 中。**Save a copy in Drive** 用于保存 notebook，挂载 Drive（`drive.mount`）则是跨会话保留数据集与检查点的常规做法。从 GitHub 打开的 notebook 永远不会自动写回。Colab 还可以连接到*本地运行时*，此时浏览器页面控制的是你本机上的 Jupyter 服务器。这会改变安全边界：notebook 将在本地 Jupyter 进程上下文中运行，且 Drive 挂载不再可用，因此只应连接你完全信任的 notebook。

<!--en:5d7dc26f-->
## Kaggle

<!--en:6e2e675e-->
### 输入、输出与版本

<!--en:0b6ef719-->
Kaggle 围绕数据集与竞赛构建，其 notebook 也承袭了这一设计。三类目录定义了 Kaggle notebook 处理文件的方式：

<!--en:8c9991fd-->
* `/kaggle/input/` 存放挂载的数据集、模型以及其他 notebook 的输出，以**只读**且版本化的方式挂载。挂载的数据集无需在 notebook 内重新下载。

<!--en:9151f4c8-->
* `/kaggle/working/` 是你的可写输出目录，截至 2026 年 11 月提供 20 GB 空间。其中的内容仅随 notebook 的*已保存版本*持久化。

<!--en:a9283fc2-->
* 其他所有路径都是临时空间，会随会话结束而消失。

<!--en:e23621f2-->
第二个核心特性是版本管理。**Save & Run All** 会在全新会话中自上而下执行整个 notebook，并将结果连同输入、代码、输出和日志保存为一个不可变版本。这正是把 :numref:`sec_interactive_development` 中“重启并全部运行”的习惯直接内建到了平台里。

<!--en:45cd8e7d-->
### 配额与硬件

<!--en:2d2f0dd9-->
截至 2026 年 11 月，每个账户每周可获得 30 小时 GPU 配额（资源充裕时有时更多），可选单块 P100 或两块 T4 GPU，另配独立的每周 TPU 配额。单次会话在 CPU 或 GPU 上最长运行 12 小时，在 TPU 上最长 9 小时。notebook 界面会显示你账户当前的配额数值，规划训练前请先查看。Kaggle 在启用加速器或联网功能前可能要求进行手机号验证。

<!--en:4a8e21c3-->
是否允许联网是按单个 notebook 设置的，且在部分竞赛中会被禁用，因此规范的 notebook 应将数据作为输入挂载，而不是在运行中途联网下载。[Kaggle CLI](https://github.com/Kaggle/kaggle-cli) 支持从终端推送、运行和拉取 notebook 与数据集。请将其令牌存放在平台的密钥管理服务中，切勿写进代码单元。

<!--en:8dd89d9f-->
## 可移植的 Notebook

<!--en:f902eb4f-->
### 选择平台

<!--en:07f573ad-->
两个平台都能运行本书的 notebook。它们的主要差别在于文件与结果的存放位置，以及配额的可预测性，如 :numref:`tab_hosted_notebook_tradeoffs` 所汇总。

<!--en:fb2f00a4-->
:托管 notebook 平台权衡对比（截至 2026 年 11 月）

<!--en:7bcb76ac-->
| 需求 | Colab | Kaggle |

<!--en:311b5e65-->
| 直接打开 GitHub 上的 notebook | 支持，每次打开实时拉取 | 导入后创建你自己的副本 |

<!--en:2fad06ea-->
| 免费 GPU | 通常为 T4；配额不公开 | P100 或 2×T4；公开 30 小时/周 |

<!--en:64755f83-->
| 可预测的配额 | 否 | 是 |

<!--en:22d2a67f-->
| 持久化文件 | Google Drive | 版本化数据集与输出 |

<!--en:c196088c-->
| 可复现运行 | 手动重启并全部运行；可锁定运行时版本 | Save & Run All 不可变版本 |

<!--en:aef964cf-->
| 竞赛工作流 | 需外部对接 | 原生支持 |

<!--en:3ba62188-->
| 付费升级 | 计算单元（Pay As You Go、Pro、Pro+） | 公开配额内无需付费 |

<!--en:a8882872-->
若只想运行本书某一节，从 GitHub 直接在 Colab 打开是最短路径。若要围绕某个数据集开展希望分享或复现的实验，Kaggle 的版本化输入与输出更为契合。

<!--en:eb270f59-->
### 环境配置单元

<!--en:368b59fb-->
由于运行时随时可能被替换，notebook 必须自带环境配置。一个好的配置单元应当简短、幂等且显式：锁定版本号，仅安装缺失的包，且不包含任何密钥。

<!--en:15461d5b-->
避免在 notebook 顶部无条件运行 `pip install --upgrade ...`。这会破坏平台已经测试过的环境、拖慢每次启动，并导致昨天能跑通的 notebook 今天解析出不同版本的包。应当改为按固定版本安装确实缺失的包。由于底层软件镜像可能在 notebook 未改动的情况下更新，打印一份简短的环境指纹有助于解读结果并让缺陷报告真正有用：

<!--en:a4385794-->
### 路径与密钥

<!--en:537dadf4-->
可移植的 notebook 还应避免硬编码特定平台的路径。用一个简短的适配器自动选择工作目录，其余文件操作交给 `pathlib`：

<!--en:c293e7fc-->
两个平台都为 API 令牌提供了密钥管理器，notebook 应当从中读取令牌。切勿打印令牌、将其留在输出中，或随已保存副本一起提交。公开的 notebook 是一份可执行出版物，其输出同样是发布内容的一部分。

<!--en:37364118-->
这些习惯能让 notebook 独立于具体运行机器，但无法延长单次会话时长，也不能保证分到加速器。若需要长时间运行与有保障的硬件，:numref:`sec_cloud_instances` 介绍了如何租用完全由你掌控的机器。

<!--en:30ac03ff-->
## 小结

<!--en:dbb4a686-->
Colab 与 Kaggle 提供免费的临时 notebook 运行时以及有限的 GPU 与 TPU 使用权，但硬件可用性从不保证，务必在代码中核验。本书的两个启动按钮对工作成果的存储方式截然不同：Colab 打开指向 GitHub 的实时链接，除非你复制到 Drive 否则不会保存修改；Kaggle 则在你的账户下导入一份独立快照。Colab 的免费限额随需求波动，支持通过付费计算单元提升优先级以及锁定带日期的运行时版本来冻结容器镜像；Kaggle 则公布每周配额，并将每次 Save & Run All 执行记录为不可变版本。由于任何托管机器都可能在空闲超时或触及会话上限时消失，编写幂等配置单元、显式向持久存储保存检查点，以及将凭据保存在平台的密钥管理器中，才能让 notebook 跨平台且历久可移植。

<!--en:2294243a-->
## 练习

<!--en:7a49166d-->
1. **配置单元审计**。通过某个“Open in Colab”徽章打开的 notebook 开头有一个四行配置单元：依次执行 `!pip install git+https://github.com/someone/helpers`、`!curl -fsSL https://example.org/setup.sh | bash`、`from google.colab import drive`，最后执行 `drive.mount("/content/drive")`。
    1. 逐行说明它会执行哪些代码，或让你哪些数据对 notebook 可读。其中哪些代码在你运行该单元之前是可以预先审阅的？
    1. 改写前两行，使它们执行的代码在你阅读的那一刻就被完全固定。
    1. 现在你将同一个 notebook 连接到本地运行时，使浏览器控制你本机上的 Jupyter 服务器。哪一行的安全后果变化最大，为什么？

<!--en:7a50909d-->
1. [code] **安装后重启**。在托管 notebook 或全新本地虚拟环境的 Jupyter 内核中运行以下实验。先确认 `"tabulate" in sys.modules` 为 `False`。安装轻量级包 `tabulate` 的 0.8.10 版本并导入它。在同一内核会话的后续代码单元中，不重启内核而直接安装 0.9.0 版本。
    1. 第二次安装后分别打印 `tabulate.__version__` 与 `importlib.metadata.version("tabulate")`。为何这两个值不同？哪一个反映的是实际正在运行的代码？
    1. 本节计算 `missing` 的代码单元依赖 `importlib.util.find_spec`。为何这种检查会漏掉你刚才观察到的版本不一致？
    1. 编写函数 `ensure(dist, module, version)`，仅在已安装发行版版本号不匹配时才安装 `dist==version`，并返回内核是否因 `module` 在安装前已被导入而必须重启。在配置单元中连续调用它两次，确认第二次调用不会执行任何安装。
   :exlabel:`ex_hosted-notebooks-restart-after-install`

<!--en:9b6d9414-->
1. [code] **扩展环境指纹**。构建 `fingerprint` 的代码单元记录了 Python 版本、NumPy 版本与机器架构。
    1. 该单元还应记录本书用到的所有已安装深度学习框架的版本。为何在此单元里逐一导入所有框架来查询版本不是好办法？
    1. 扩展该单元，加入这些框架版本、`nvidia-smi` 报告的每块可见 NVIDIA GPU 的名称与显存，以及平台自身以 `COLAB_` 或 `KAGGLE_` 开头的环境变量。该单元必须在纯 CPU 运行时上正常运行，且必须从包元数据读取框架版本；当某个框架已被导入时，同时记录其 `__version__`（练习 :exref:`ex_hosted-notebooks-restart-after-install` 说明了为何两者可能不同）。在任一平台上运行该单元：记录的哪些变量能揭示平台更换了软件镜像？
    1. 一份首行单元运行 `pip install --upgrade transformers` 的 notebook 周一还能跑通，周五却在 `transformers` 内部报导入错误。在第一种假设情境中，周五的指纹显示平台镜像与 NumPy 版本与周一相同，而 `transformers` 从 4.56.1 升到了 4.57.0；在第二种情境中，平台镜像变了，NumPy 从 2.0.2 升到了 2.3.1，而 `transformers` 仍停在 4.56.1。每种情境分别是哪项变更导致了故障？分别应对 notebook 做何种修改以防复发？
   :exlabel:`ex_hosted-notebooks-fingerprint-extension`

<!--en:4c633ee7-->
1. [code] **持久路径与临时路径**。设置 `work` 的代码单元在 Kaggle 上选择 `/kaggle/working`，在 Colab 上选择 `/content`，在其他地方选择当前目录。
    1. 在这三种运行时中，写入 `work` 的检查点在哪几种上能熬过会话结束，分别以何种形式存留？
    1. 将该单元替换为函数 `locations(root)`，返回含三个条目的字典：`inputs`（只读输入目录）、`durable`（跨会话保留检查点的目录）和 `scratch`（可能随会话消失的临时空间）。参数 `root` 表示文件系统根目录：托管 notebook 调用 `locations(Path("/"))`，函数测试 `root / "kaggle" / "working"` 而非硬编码 `/kaggle/working`。对运行时不存在的位置（如 Colab 上的输入目录）返回 `None`。在 Colab 上，仅当 Google Drive 挂载在 `/content/drive` 时才存在持久目录；否则返回 `None`，使检查点保存器能够拒绝写入会随会话消失的目录。
    1. 在本机用四个临时目录作为 `root` 测试该函数：一个包含 `kaggle/input` 与 `kaggle/working`，一个仅包含 `content`，一个包含 `content/drive`，以及一个空目录。
   :exlabel:`ex_hosted-notebooks-durable-paths`

<!--en:4a55d993-->
1. **在免费配额上预训练**。● BERT-base 约有 1.1 亿参数。:citet:`Devlin.Chang.Lee.ea.2018` 以 256 条序列的批量预训练了 1,000,000 步，其中 90% 的步使用 128 词元序列，其余使用 512 词元序列。NVIDIA 标称 T4 的 FP16 峰值算力为 65 TFLOP/s。假设单块 T4 在训练中能持续达到该峰值的 30%。
    1. 在 $D$ 个词元上训练含 $N$ 个参数的模型大约消耗 $C \approx 6ND$ 次浮点运算：前向传播每个参数每个词元两次，反向传播四次（:numref:`sec_scaling-laws`）。按此估算 BERT-base 的训练计算量：需要多少 T4 小时？折合多少次 12 小时会话，以及多少周的 30 小时每周配额？
    1. $6ND$ 漏算了 BERT 预训练中的哪些开销，又多算了哪些？考虑两种序列长度下的注意力分数（:numref:`sec_scaling-laws` 给出了修正项）、仅在 15% 位置做预测的掩码语言模型输出头，以及嵌入表。逐项说明修正它们会使估算上升还是下降，幅度大致多少？
    1. :citet:`hoffmann2022training` 发现计算最优配置约为每个参数配 20 个训练词元。按这一比例，单次 12 小时 T4 会话能训练多大参数规模的模型与多少词元？将 BERT-base 的每参数词元数与之对比。

<!--en:74ddeed9-->
1. [code] **检查点间隔**。●● 将托管会话的中断（例如空闲断连与机器回收）建模为平均间隔为 $M$ 的泊松过程。训练每计算 $\tau$ 秒写一次检查点，写入耗时 $\delta$ 秒。每次中断后，重连并恢复最新检查点耗时 $R$ 秒，且自上次检查点以来的计算全部丢失。中断也可能在恢复期间发生。
    1. 设 $\delta \ll \tau \ll M$。证明在一阶近似下，用于保存检查点与因中断损失的计算在总墙钟时间中所占的期望比例在

       $$\tau^* = \sqrt{2 \delta M},$$

       处取得最小，这正是 :citet:`Young.1974` 的间隔公式。
    1. 证明完成一个区段（$\tau$ 秒计算加一次检查点写入）所需的期望墙钟时间为

       $$\mathbb{E}[T] = M e^{R/M} \left(e^{(\tau + \delta)/M} - 1\right).$$

       针对 $\delta/M \in \{0.01, 0.05, 0.1, 0.25, 0.5\}$ 数值最小化 $\mathbb{E}[T]/\tau$。$\tau^*$ 与精确最优点相差多少？在 $\tau^*$ 处的期望墙钟时间又比最小值高出多少？解释为何这两种偏差的幅度相差如此悬殊。
    1. 编写该过程的蒙特卡洛模拟，并在一组 $\delta/M$ 与 $R/M$ 设定下检验 $\mathbb{E}[T]$ 的公式。
    1. Kaggle 会话在固定的 12 小时上限处结束，而非随机时刻。当已知中断时刻时，检查点计划应如何调整？若同时存在随机空闲断连，上述分析的哪一部分仍然适用？
   :exlabel:`ex_hosted-notebooks-checkpoint-interval`

<!--en:44e5ebc0-->
[讨论](https://d2l.discourse.group/t/36842)

<!--en:eb6f40db-->
Colab 与 Kaggle：临时托管运行时、配额与可移植配置<br>**临时虚拟机 · GitHub 启动流水线 · Colab 计算单元 · Kaggle 版本化 I/O · 幂等配置 · Young 检查点定律**

<!--en:272dbfa2-->
::: {.slide title="借来的机器与临时运行时问题"}

<!--en:e02fdbdc-->
[研究动机]{.kicker}

<!--en:7f71e984-->
- **零安装浏览器 GPU**：Colab 与 Kaggle 借出预配置容器与免费 GPU，非常适合在任意笔记本电脑上运行 notebook。

<!--en:463aa3fd-->
- **超时后消失的内容**：空闲超时或 12 小时会话上限会**销毁虚拟机**，清空本地临时盘（`/content`）、已安装的包与内核内存。

<!--en:74bbc5d0-->
- **工程对策**：把每台托管虚拟机都视作一次性资源——在第 1 个单元重建环境，并将检查点直接写入持久存储。

<!--en:78e86430-->
::: {.slide title="托管运行时的生命周期"}

<!--en:8bcf8712-->
[心智模型]{.kicker}

<!--en:cb6e190b-->
可移植的托管工作流在会话的每个阶段都将临时执行状态与持久存储清晰分离：

<!--en:9c6649c7-->
- **1. 分配与重建**：新虚拟机从平台当前容器镜像启动；幂等配置单元只锁定并安装缺失的包。

<!--en:69cf6d67-->
- **2. 在临时盘上计算**：高速本地 SSD（`/content` 或临时目录）在训练期间存放中间文件。

<!--en:dff2ddb7-->
- **3. 显式持久化**：检查点、指标与编辑后的 notebook 必须在空闲超时或抢占回收虚拟机*之前*同步到持久存储。

<!--en:3b51e3e8-->
::: {.slide title="D2L 的“Run Notebook”启动流水线如何运作"}

<!--en:b90f7152-->
[书籍基础设施]{.kicker}

<!--en:490bbe0d-->
D2L 每个含代码的页面都提供与当前框架标签页同步的 **Run notebook** 菜单（**Colab**、**Kaggle**、**Download**）：

<!--en:39a158ef-->
- **自动生成的 `notebooks` 分支**：构建系统发布自包含的 `.ipynb` 文件，内置生成的配置单元以核验框架版本并下载匹配的 `d2l` 辅助模块。

<!--en:c21665aa-->
- **Colab 打开实时 GitHub 指针**：每次打开都从 GitHub 拉取当前发布版本——除非选择 **File $\to$ Save a copy in Drive**，否则修改**不会**写回。

<!--en:994e7dbf-->
- **Kaggle 导入独立副本**：在你的 Kaggle 账户下创建私有快照，并随你保存的版本持久化。

<!--en:fe065575-->
::: {.slide title="运行任何托管徽章前的安全审计"}

<!--en:7d3bd5b8-->
[供应链安全]{.kicker}

<!--en:123d0fc7-->
- **点击运行前先审计配置单元**：未锁定版本的 `pip install git+https://...` 或 `curl ... | bash` 会运行外部脚本，而 `drive.mount` 会开放 Google Drive 的读写访问。

<!--en:4c193d8e-->
- **锁定不可变提交 SHA**：将浮动分支链接替换为 40 位 Git 提交哈希，并在运行前核查脚本。

<!--en:85a51d4b-->
- **切勿将不受信任的 notebook 连接到本地运行时**：本地运行时模式会在个人电脑的本地进程环境中运行代码。

<!--en:2282e6ec-->
::: {.slide title="Google Colab：动态配额与计算单元"}

<!--en:497b9cc2-->
[Colab 平台]{.kicker}

<!--en:1b1d4e1c-->
- **免费层级（2026 年 11 月）**：通常分配 NVIDIA **T4（16 GB 显存）**，单次会话最长 12 小时且空闲断连较为激进；具体可用性随需求波动。

<!--en:7c631544-->
- **付费层级（Pay As You Go、Pro、Pro+）**：出售**计算单元**以优先获取 L4 或 A100 GPU 及后台执行能力，但分配仍属尽力而为。

<!--en:12722816-->
::: {.slide title="用代码核验实际分配的运行时资源"}

<!--en:4d016801-->
[运行时检查]{.kicker}

<!--en:23b64bd5-->
notebook 菜单显示的只是你*申请*的加速器而非调度器实际*分配*的硬件，因此务必用程序核验环境：

<!--en:8ee75cf1-->
- **检测托管平台**：
  - Colab 在内核启动时会预加载 `"google.colab" in sys.modules`。
  - Kaggle 将 `/kaggle/working` 挂载为可写输出目录。

<!--en:4d4652a4-->
- **核验加速器**：在启动训练前调用 `torch.cuda.get_device_properties(0)`、`tf.config.list_physical_devices("GPU")` 或 `jax.devices()` 确认设备型号与总显存。

<!--en:f93a9a9b-->
::: {.slide title="锁定 Colab 运行时版本与 Colab CLI"}

<!--en:58a833e1-->
[镜像稳定性与自动化]{.kicker}

<!--en:ff00f8eb-->
- **带日期的运行时版本**：在 **Runtime $\to$ Change runtime type** 中锁定带日期的容器镜像，可将 Python/CUDA/库版本冻结一年——非常适合课程作业。

<!--en:bb884fea-->
- **终端自动化（Colab CLI）**：`colab new`、`colab exec` 与 `colab stop` 让本地脚本与编程智能体无需打开浏览器标签页即可驱动托管 GPU。

<!--en:0d2dda41-->
::: {.slide title="Kaggle Notebook：目录语义与版本控制"}

<!--en:975867cc-->
[Kaggle 平台]{.kicker}

<!--en:3bbccae8-->
- **三个文件系统区域**：只读的 `/kaggle/input/` 即时挂载数据集与模型；`/kaggle/working/`（20 GB）随保存版本持久化；其余路径均为临时存储。

<!--en:5712e71b-->
- **不可变批处理运行（`Save & Run All`）**：在全新的后台容器中自上而下重放整个 notebook，并快照保存代码、日志与 `/kaggle/working/` 输出。

<!--en:226fb1cd-->
::: {.slide title="Kaggle 配额与免费层级预训练算术"}

<!--en:8a03f687-->
[配额估算]{.kicker}

<!--en:0179c457-->
- **为何完整预训练超出免费层级**：按 T4 峰值 $65\text{ TFLOP/s}$ 的 $30\%$（$19.5\text{ TFLOP/s}$）计算，BERT-base 需要 $\sim 400\text{ T4 hours}$——超过 **33 次 12 小时会话**，或逾 13 周的 Kaggle 每周 30 小时配额。

<!--en:787a777a-->
- **单次 12 小时 T4 会话（$8.4 \times 10^{17}\text{ FLOPs}$）能装下什么**：全部 D2L 章节 notebook、7B–8B 的 QLoRA 微调，或从头训练 $\sim 85\text{M}$ 参数的模型。

<!--en:7134f784-->
::: {.slide title="Colab vs. Kaggle：并列权衡对比"}

<!--en:95e075b0-->
[平台选型]{.kicker}

<!--en:f334ce9a-->
- **Google Colab**：直接打开 GitHub 实时指针（需 **Save a copy in Drive** 才能保留修改），通过 `drive.mount` 持久化文件，并出售计算单元以获取 L4/A100。

<!--en:48fdfb5c-->
- **Kaggle Notebook**：导入独立副本，公布 **30 小时/周** 配额（$1\times\text{P100}$ 或 $2\times\text{T4}$），在 `/kaggle/input` 挂载版本化数据集，并捕获不可变的 **Save & Run All** 版本。

<!--en:b2cc6a12-->
::: {.slide title="编写幂等的环境配置单元"}

<!--en:47c90781-->
[可移植 Notebook]{.kicker}

<!--en:42f3e196-->
由于托管虚拟机随时可被替换，notebook 必须自带配置，同时不破坏平台已预测试好的环境：

<!--en:094d6163-->
- **安装前先检查**：用 `importlib.util.find_spec`（或 `importlib.metadata.version`）仅按**固定版本**安装缺失的包。

<!--en:c20bddd4-->
- **切勿无条件运行 `pip install --upgrade`**：它会覆盖平台测试好的轮子包、拖慢启动，并让周五的运行解析出与周一不同的依赖。

<!--en:3ad5aafa-->
- **升级已导入的包后必须重启**：若模块已在 `sys.modules` 中，`pip install` 只会更新磁盘元数据（`importlib.metadata.version`），而实时内核在重启之前仍会继续运行内存里的旧代码（`module.__version__`）。

<!--en:9776b334-->
::: {.slide title="记录环境指纹"}

<!--en:60ad5100-->
[诊断镜像漂移]{.kicker}

<!--en:5ee5af83-->
当上周还能跑通的 notebook 在托管运行时上突然失败时，记录下来的环境指纹能够区分是代码错误还是平台镜像更新：

<!--en:cc3cd267-->
- **输出日志应记录的内容**：
  - Python 版本、CPU/机器架构及核心库版本（`numpy`、各框架元数据版本）。
  - 分配到的 GPU 型号与显存（`nvidia-smi`）以及平台镜像变量（`COLAB_*`、`KAGGLE_*`）。

<!--en:c11ca6a7-->
- **不导入即可查询元数据**：读取 `importlib.metadata.version("torch")` 可记录已安装框架版本，而无需付出导入未用后端带来的数秒开销或 GPU 初始化副作用。

<!--en:fd24ea34-->
::: {.slide title="可移植路径、密钥与最优检查点间隔"}

<!--en:15560f06-->
[持久化与安全]{.kicker}

<!--en:bae53399-->
- **路径适配器与密钥**：自动将输出路由到 `/kaggle/working`、`/content/drive` 或 `Path.cwd()`，并将 API 令牌保存在平台密钥库中。

<!--en:cf7ab39f-->
- **Young 检查点定律（$\tau^* = \sqrt{2\delta M}$）**：若保存一次需 $\delta = 30\text{ s}$、平均每 $M = 3\text{ h}$ 断连一次，则应每隔 $\tau^* \approx 13.4\text{ min}$ 保存一次检查点。

<!--en:3b6b8e04-->
::: {.slide title="概念检验：临时运行时与可移植性"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:cc705585-->
在三个常见托管 notebook 场景中检验你的直觉：

<!--en:348705b4-->
1. 你通过本书的启动按钮在 Colab 中打开一份 D2L notebook，花了两小时做完练习，然后关掉了浏览器标签页。你的修改现在在哪里？

<!--en:652606f7-->
2. 在 Colab 上，你没有挂载 Google Drive，而是每 15 分钟将模型检查点保存到 `/content/checkpoints/`。会话触及 12 小时上限后，哪些检查点保留了下来？

<!--en:e3fe0977-->
3. 在已经运行过 `import transformers` 的内核中，某个单元执行了 `!pip install transformers==4.57.0`。为什么 `transformers.__version__` 仍然打印 `4.56.1`？

<!--en:557b98b6-->
**解答**：

<!--en:6d49edc6-->
1. **哪儿也没有——全丢了**。Colab 打开的是指向 GitHub 的只读指针。要保留修改，必须在会话过期前显式执行 **File $\to$ Save a copy in Drive** 或下载 `.ipynb`。

<!--en:7e4b77df-->
2. **一个都没留下来**。`/content` 是随容器一起删除的临时虚拟机磁盘。在 Colab 上，检查点保存器在启动长任务前应先核验 `/content/drive` 是否已挂载（或同步到外部存储）。

<!--en:dea726bb-->
3. Python 会将已导入模块缓存在 `sys.modules` 中；修改磁盘上 `site-packages` 里的文件并不会重载已驻留在内核内存中的对象。更改包版本后必须重启内核。

<!--en:673b7436-->
::: {.slide title="小结：可移植托管 Notebook 工程实践"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:16df24f6-->
- **保存修改与核验硬件**：从 GitHub 打开 Colab notebook 后立即保存到 Drive，并在代码中核验实际分配的 GPU 属性。

<!--en:101fef21-->
- **幂等配置与漂移日志**：安装固定版本包前先检查 `find_spec`（若已导入则重启内核），并输出 JSON 格式的环境指纹。

<!--en:bfe798b4-->
- **持久检查点与密钥**：按间隔 $\tau^* = \sqrt{2\delta M}$ 将检查点写入已挂载的 Drive 或 `/kaggle/working`，并将 API 密钥保存在平台密钥库中。
