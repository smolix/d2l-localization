<!--en:5079c8f0-->
# 贡献者指南

<!--en:0353d411-->
读到这里，你已经运行过本书的许多 notebook，或许也发现过某句令人费解的话、公式里写反的下标，或是在新版库下报错的代码单元。一处修正应当同步出现在该文本或代码出现的所有地方：网站页面、PDF、每个框架的 notebook，以及引用同一代码单元的幻灯片。一行修改如何触达所有这些产物，我们又如何确认它没有破坏任何东西？

<!--en:43ed6569-->
本书像开源软件一样维护。每一页都源自版本控制下的单一 Markdown 文件，构建系统由此派生出其余全部产物；当修改涉及的 notebook 全部顺利执行且网站渲染通过时，这项改动便可供审阅。下文介绍构建系统、提交改动的 Git 工作流、编程智能体的可选用法，以及每项改动必须通过的检查。任何包含可执行文档的机器学习仓库都会面对同样的问题。

<!--en:17cc5f72-->
## 构建系统

<!--en:cce63472-->
### 单一来源，多种产物

<!--en:10692b44-->
每一节都保存在单个 Markdown 文件中；本节即 `chapter_appendix-tools-for-deep-learning/developers-guide.md`。构建系统从这些源文件派生出其余全部产物：

<!--en:0f3d901b-->
这一设计带来三条实际后果：

<!--en:331e41ed-->
* **切勿编辑生成文件**。对 `.qmd` 或 `.ipynb` 的修改会在下一次构建时被覆盖销毁。务必编辑 `.md` 源文件再重新生成。

<!--en:1d67e654-->
* **多框架标签页共处同一文件**。标有 `%%tab pytorch` 的代码块仅出现在 PyTorch 视图中；未标标签的 Python 代码块会出现在该文件生成的每一份 notebook 中。源文件会为至少含有一个对应标签块的每个框架各生成一份 notebook；不含任何标签块的文件则仅生成 PyTorch notebook。因此单个源文件最多派生出四份必须全部可执行的 notebook。基础篇、图像模型篇、深度学习数学篇与深度学习工具篇的章节包含全部四个框架；进阶篇包含 PyTorch 与 JAX（其中 :numref:`chap_reinforcement_learning` 为 PyTorch）；语言模型篇包含 PyTorch。

<!--en:acc22337-->
* **代码单元身份稳定**。每个 Python 代码块都携带永久 ID（由 `tools/add_cell_ids.py` 分配），使幻灯片、执行输出与各框架视图在重命名或移动段落后仍能准确指向对应单元。

<!--en:623cbf02-->
源文件采用 Markdown 而非 notebook，是出于版本控制的考量。`.ipynb` 文件是混杂了代码、输出、执行计数与编辑器元数据的 JSON，改一个词再重跑就会变动成百上千行；而 Markdown 差异对比只显示真正改动过的文字与代码。执行输出单独存放，仅当产生它们的代码、所调用的库代码或框架版本发生变化时才重新捕获。

<!--en:b0b597d1-->
全书反复导入的 `d2l` 库也以同样方式生成。`make lib` 将所有标记 `#@save` 的代码块提取到各框架模块 `d2l/torch.py`、`d2l/tensorflow.py`、`d2l/jax.py` 与 `d2l/mxnet.py` 中。在讲授某个函数的地方做出的修复，重新构建后便会自动传递到后续所有章节，这也是这些文件顶部标明“请勿直接编辑”的原因。:numref:`sec_hosted_notebooks` 的 Colab 与 Kaggle notebook 同样由源文件自动生成到一个独立的 `notebooks` 分支，从不手动修改。

<!--en:0548b902-->
### 仓库目录结构

<!--en:6e9cc751-->
仓库顶层存放源文件、构建入口以及说明文档：

<!--en:a4a45156-->
全新克隆后，运行 `./bootstrap.sh` 会安装 Git LFS（用于存储已提交输出中的图像）、拉取这些图像，并创建包含 Quarto 的 `.venv-build` 环境。此后，在没有 GPU 的笔记本电脑上运行 `make html` 就能直接利用已提交输出渲染整个网站；执行 notebook 则是独立步骤。Makefile 要求 GNU Make 4.3 或更高版本，在 macOS 上需额外安装（例如通过 MacPorts 安装 `gmake`）。`make help` 会列出全部构建目标，`docs/build-system.md` 对此有详尽说明。

<!--en:e0cc17a7-->
## Git 基础

<!--en:b236ea35-->
对本书的每一项改动都作为 Git 提交存在于你自己仓库副本的分支上。如果你已经日常使用 Git，可以直接跳过。首先制作副本：在[仓库页面](https://github.com/smolix/d2l-neu)点击 **Fork**，然后克隆你的分叉并新建分支：

<!--en:3ba5a521-->
编辑 `.md` 源文件，然后记录并推送改动：

<!--en:85f8e70e-->
GitHub 会提示发起一个*拉取请求*（pull request）：即提议合并你的分支，并附带供维护者审阅和评论的差异对比（[`gh` 命令行工具](https://cli.github.com/)也可用 `gh pr create` 完成相同操作）。小而聚焦的拉取请求比横跨多个章节的大改动更容易审阅。

<!--en:0c45ff19-->
## 编程智能体

<!--en:16e4fa6a-->
编程智能体是能够阅读仓库、编辑文件并运行命令的语言模型。它擅长边界明确的任务：查找函数定义位置、将机械性修改同步到各框架变体，或运行检查并解读报错。是否使用完全可选，其改动也必须接受与人类贡献者同等的审阅。本仓库的三项特性使这种协作切实可行：

<!--en:26578e40-->
* **构建规则文档完备**。`CLAUDE.md` 与 `docs/` 明确告诉智能体如何重新生成、执行与渲染各类产物，同样也服务于人类贡献者。

<!--en:edfc3c28-->
* **验证过程可执行**。当涉及的 notebook 在每个框架下都能自上而下顺利运行、已提交输出审计通过且页面正常渲染时，修改才算成立。智能体可以自行循环执行编辑、重生、运行与排查失败，但贡献者必须亲自审阅最终差异与各项检查的实证结果。

<!--en:e2dcd934-->
* **繁琐部分高度机械化**。保持多框架实现同步、核对每处 `:numref:` 引用是否有效以及重新生成图表，都是适合智能体执行、人类审阅的跨文件任务。

<!--en:20b47049-->
一条有效的指令应当明确改动内容与验证方式，例如：“动量法一节的等高线图坐标轴标反了；修正源文件并重跑受影响的 notebook。”审阅时要警惕两种失效模式：一是像新手一样直接修改生成文件（除非文档明令禁止，而我们的文档确实禁止）；二是被要求让失败检查通过时，智能体可能选择弱化检查或简化代码而非修复根因——结果 notebook 虽然跑通了，却不再讲授正确的内容。

<!--en:c46fde9e-->
## 提交改动

<!--en:c529b02d-->
贡献的体量从单行勘误到新增代码不等，所需检查也随之递进。单行勘误甚至无需本地克隆：在 GitHub 上打开源文件并点击编辑（铅笔）按钮，GitHub 会自动引导你在浏览器中完成分叉、提交与发起拉取请求。

<!--en:9c99139a-->
对于代码与实质内容修改，请克隆、切分支并编辑 `.md` 源文件。先用 `tools/lint_source.py` 检查编辑的文件——它能捕获未配对的标签页或幻灯片标记、重复的单元 ID 以及无法挂载的公式标签；加上 `--corpus` 还会核验每处交叉引用是否指向真实存在的标签。随后重新执行所有受影响的 notebook、将输出捕获到已提交存储中，并渲染网站：

<!--en:da142d4a-->
如果你修改了带有 `#@save` 的代码，务必在执行任何 notebook 之前先运行 `make lib` 重建库。其他章节中调用了该符号的 notebook 也会随之过期，`make audit-outputs` 会将它们全部列出。没有 GPU 的笔记本电脑无法重跑 GPU notebook；遇到这类情况 `make html` 会发出警告而非中止构建，你只需在拉取请求中注明哪些 notebook 仍需在 GPU 上补跑。新增正文遵循 `docs/writing-guide.md`，新增代码遵循 `docs/code-guide.md`。

<!--en:b2c56cd5-->
如果你更习惯编辑 notebook 而非原始 Markdown，`.vscode-extension/` 中的 VS Code 扩展（构建与安装方法见其 README）会以预选好的正确内核打开当前章节生成的 notebook，支持实时切换框架视图、预览幻灯片，以及一条命令完成重跑与输出捕获。它在 notebook 中所做的修改会直接写回 Markdown 源文件，因此绝不会变成孤立的生成文件改动。运行 `make kernels` 即可注册它所需的 Jupyter 内核。

<!--en:41d3348a-->
无论采用哪条路径，一项改动在满足以下两条时即告就绪：它在所涉及的每个框架下都能从全新状态干净执行，且被修改的是源文件而非任何生成文件。

<!--en:30ac03ff-->
## 小结

<!--en:8828a6c8-->
每节一份的单一 Markdown 源文件生成网站、PDF、各框架 notebook、幻灯片与 `d2l` 包，而执行输出独立纳入版本控制，生成文件从不手改。用纯 Markdown 维护正文与代码带来干净的行级 Git 差异，使一部超过 600 份 notebook 的教材依然易于审阅与维护。每次贡献都遵循同一闭环：分叉仓库、新建聚焦分支、编辑 `.md` 源文件，经 lint 检查、重跑受影响 notebook、捕获输出并渲染验证后发起小型拉取请求。由于构建规则有据可查且验证过程可执行，编程智能体能承担大量机械性的跨框架同步工作，而人类贡献者负责审阅并对最终改动把关。

<!--en:2294243a-->
## 练习

<!--en:aef59e43-->
1. **框架标签页**。某源文件按顺序恰好包含五个代码块：(1) 标有 `%%tab pytorch` 的块，运行 `import torch` 与 `x = torch.arange(6.0)`；(2) 标有 `%%tab jax` 的块，运行 `import jax.numpy as jnp` 与 `x = jnp.arange(6.0)`；(3) 无标签块 `y = x * 2`；(4) 标有 `%%tab pytorch` 的块 `x[0] = 10.0`；(5) 无标签块 `print(y.sum(), x.sum())`。
    1. 构建系统会从该文件生成哪些 notebook？每份包含哪些代码块？各自打印什么？
    1. 一位贡献者删掉了代码块 (4) 的标签，让所有框架都运行它。哪份 notebook 会失败，报什么错？请用带标签的代码块替换 (4)，使两份 notebook 打印相同的值。
    1. 你在生成的 PyTorch notebook 中修改了代码块 (3)，VS Code 扩展把修改写回了源文件。这项修改影响了哪些 notebook，提交前你必须重跑哪些？
   :exlabel:`ex_developers-guide-framework-tabs`

<!--en:80709989-->
1. **过期输出**。已提交存储将 notebook 的输出保存在 `outputs/<fw>/<chapter>/<stem>.json` 中，按产生输出的单元 ID 归档。每条输出都附带一份指纹：该单元及此前所有代码单元的代码哈希（每行先去除行尾空白）。整份 notebook 还记录不含本地构建后缀的已安装框架版本（如 `torch==2.11.0`，而非 `torch==2.11.0+cu128`），以及本节代码提及的每个 `d2l.X` 符号及其传递依赖的库代码块哈希。只要上述任一值与当前源码及环境不再匹配，该输出即视为过期。`make html` 渲染前运行的 `tools/audit_outputs.py` 会对过期图像发出警告，对过期文本输出则中止构建（除非该 notebook 需要的 GPU 数超过本机拥有数）。
    1. 某节有十个代码单元，每个框架变体都调用了 `d2l.Trainer`。以下每项改动分别会使哪些框架中的哪些输出过期：(i) 修正某段正文中的错别字；(ii) 修正第三个无标签代码单元注释中的错别字；(iii) 删除每行末尾多余空格；(iv) 对调第五与第六个代码单元；(v) 在另一节的无标签 `#@save` 单元中修改了 `Trainer` 某方法的文档字符串；(vi) 将 PyTorch 从 2.11.0 升级到 2.12.0；(vii) 在 macOS 上用 CPU 版 PyTorch 2.11.0 替换 Linux 上的 CUDA 版 2.11.0？
    1. (a) 中哪些过期标记标出了其实不可能变化的输出？(vii) 又放过了哪种真实的潜在输出变化？为何构建规则同时接受这两类误差？
    1. 为什么构建系统不会在一次新运行打印出与已存输出不同的内容时才宣布输出过期？
   :exlabel:`ex_developers-guide-stale-outputs`

<!--en:24a21b14-->
1. [code] **重复定义**。`make lib` 按全书顺序收集所有章节的 `#@save` 代码块。当多个块定义同名函数或方法时，库中只保留其一。方法 `Trainer.prepare_batch` 先在 :numref:`sec_oo-design` 的无标签单元 `#linear-regression-scratch-training-1`（所有框架共享）中定义，随后又在 :numref:`sec_use_gpu` 的各框架变体单元 `#gpus-devices-memory-the-trainer-now-with-devices-1` 中以支持设备的形式重新定义。
    1. 在无标签定义以及支持设备的 PyTorch 变体函数体内各加一行注释，运行 `make lib`，在 `d2l/torch.py` 中搜索这两行注释。哪一行留了下来，这揭示了什么规则？
    1. 当 :numref:`sec_oo-design` 的 PyTorch notebook 启动时，`d2l.Trainer.prepare_batch` 持有的是哪一版定义？当它的 `#linear-regression-scratch-training-1` 单元运行之后又变成哪一版？
    1. 为什么构建系统保留最后一个定义而不是第一个？
    1. 一位贡献者修改了支持设备的 PyTorch `prepare_batch`，顺带把每个批量转为 16 位浮点数。按全书顺序，哪些章节的 PyTorch notebook 可能打印出不同结果：:numref:`sec_use_gpu` 之前的、之后的，还是两者皆有？
   :exlabel:`ex_developers-guide-duplicate-definitions`

<!--en:08633609-->
1. [extended] **数据流过期判定**。●● 练习 :exref:`ex_developers-guide-stale-outputs` 的指纹会把从首个被编辑单元起的所有后续单元一律标为过期；而数据流规则只标记直接或间接读取了被编辑单元所绑定变量名的单元。:numref:`sec_interactive_development` 的练习 :exref:`ex_interactive-development-use-before-define` 中的检测器已经提取了每个单元绑定与读取的变量名。
    1. 用 `make notebooks-pytorch` 生成全部 PyTorch notebook，为每个代码单元提取绑定与读取的变量名。针对每个单单元编辑，计算数据流规则标为过期的单元，以及重算它们所必须运行的单元（包含过期单元依赖的所有前置单元）。按章报告两种规则下被标为过期的平均单元比例以及必须运行的平均单元比例。
    1. 在全书中找出这样一些单元：编辑它虽未绑定后续单元读取的变量名，却会改变后续输出（例如通过随机数生成器状态）。本书 notebook 还使用了哪些同类隐蔽通道？
    1. :citet:`Macke.Gong.Lee.ea.2021` 改在 notebook 运行时记录依赖而非静态读取源码。运行时追踪器能观测到 (b) 中的哪些通道，哪些对它仍然不可见？
    1. 你会用自己的数据流规则取代构建系统的前缀规则吗？结合 (a) 的节省幅度与 (b) 的失效案例给出理由。
   :exlabel:`ex_developers-guide-dataflow-staleness`

<!--en:86ef2f57-->
1. [code] **含噪二分定位**。●● `git bisect` 通过二分查找定位引入缺陷的提交：检出已知正常与已知故障提交正中间的提交，并用测试将区间减半。而训练模型的测试带有噪声。假设某 notebook 的检查“验证准确率不低于 0.9”在首个故障提交 $k$ 之前的每次提交上以概率 $p = 0.9$ 通过，在 $k$ 及之后每次提交上以概率 $q = 0.3$ 通过，且各次运行相互独立。已知提交 0 正常、提交 64 故障，$k$ 在 $\{1, \ldots, 64\}$ 上均匀分布。
    1. 若每次测试只运行一遍，`git bisect` 准确找出 $k$ 的概率是多少？
    1. 每次测试重复 $m$ 遍，通过次数达到某阈值即判为正常。求使找错提交的概率不超过 5% 的最小 $m$ 及对应阈值，并计算整个查找所需的总运行次数。
    1. 概率二分算法维护故障位置的后验分布，在中位数处测试，并在每次运行后用贝叶斯法则更新后验 :cite:`Frazier.Henderson.Waeber.2019`。以 $k$ 的后验以及 $p$ 与 $q$ 给出的似然模拟该算法，直至后验将至少 0.95 的概率集中在单个提交上。为何在离散提交集合上总选严格中位数可能导致停滞？调整测试提交的选择策略修复该问题，并与 (b) 比较平均运行次数和错误率。
    1. 将单次运行视作从 $\{\text{good}, \text{bad}\}$ 到 $\{\text{pass}, \text{fail}\}$ 的信道，计算其信道容量 $C = \max_{p(x)} I(X; Y)$（所有输入分布下的最大互信息，见 :numref:`sec_mdl-mutual-information`）。即使自适应选择测试点，每次运行至多揭示关于 $k$ 的 $C$ 比特信息。由 Fano 不等式，误差概率 $P_e = P(\hat k \neq k)$ 的估计量 $\hat k$ 满足 $H_b(P_e) + P_e \log_2 63 \geq H(k \mid \text{runs})$（$H_b$ 为二元熵）。据此给出任何以至少 0.95 概率找对 $k$ 之策略的平均运行次数下界，并比较 (c) 距该下界有多近。
   :exlabel:`ex_developers-guide-noisy-bisection`

<!--en:67664e51-->
[讨论](https://d2l.discourse.group/t/36848)

<!--en:2c42fbb5-->
贡献者指南：单源 Markdown 构建、多框架标签页与 Git 工作流<br>**Markdown 单一事实源 · 多框架标签页 · #@save 库生成 · 输出指纹 · 代码检查与审计 · Git PR 工作流**

<!--en:37930bc9-->
::: {.slide title="为何 D2L 以 Markdown 作为单一事实源"}

<!--en:e02fdbdc-->
[研究动机]{.kicker}

<!--en:b25ba9e7-->
- **为何原始 `.ipynb` 在 Git 中表现糟糕**：嵌套 JSON 混杂正文、代码、base64 PNG 与执行计数器——改一个词再跑一遍就会变动 500+ 行，合并冲突不断。

<!--en:6a5825f5-->
- **单源 Markdown（`chapter_*/*.md`）**：纯人类可读 Markdown 提供单行级 Git 差异，执行输出则独立存放在 `outputs/<fw>/*.json`。

<!--en:8dac19b8-->
::: {.slide title="一个源文件，五种派生产物"}

<!--en:a0f7545a-->
[构建流水线]{.kicker}

<!--en:9b35ef98-->
- **黄金法则**：**只**编辑 `chapter_*/*.md`（切勿手改 `_notebooks/`、`*.qmd`、`_slides/` 或 `d2l/*.py`）。

<!--en:2619982e-->
- **确定性扇出**：构建系统自动连结 `outputs/<fw>/*.json`，派生出 HTML 网站、PDF、各框架 `.ipynb` notebook、Reveal.js 幻灯片与 `d2l` 包。

<!--en:d760e7a8-->
::: {.slide title="多框架标签页与 Notebook 生成"}

<!--en:90e563c5-->
[跨框架一致性]{.kicker}

<!--en:7de9ba80-->
- **带标签（`%%tab <fw>`）vs. 无标签单元**：带标签单元仅进入指定框架；**无标签** Python 单元由该文件生成的**每个**框架 notebook 共享并执行。

<!--en:a9c32fdd-->
- **共享单元纪律**：修改无标签单元后，必须为该文件包含的所有框架重新执行并捕获输出（进阶章为 `pytorch` 与 `jax`）。

<!--en:de0b50db-->
::: {.slide title="永久单元 ID 与 #@save 库提取流水线"}

<!--en:84b00c37-->
[代码身份与复用]{.kicker}

<!--en:ff9ba578-->
- **永久单元 ID（`#sec-slug-k`）**：由 `tools/add_cell_ids.py` 分配，在正文编辑与移动时稳定索引 `outputs/<fw>/` 中的输出与幻灯片引用（`@cell-id`）。

<!--en:b2c2d310-->
- **`#@save` 库提取器（`make lib`）**：按全书顺序扫描章节写入 `d2l/*.py`，遵循**最后定义覆盖**规则（如 §{sec_use_gpu} 的 GPU `Trainer` 在 `d2l` 中覆盖 §{sec_oo-design} 的 CPU `Trainer`，而 §{sec_oo-design} 自身运行其 notebook 内的定义）。

<!--en:7dc0a9c6-->
::: {.slide title="仓库结构与全新克隆初始化"}

<!--en:ab28e5ea-->
[开发者配置]{.kicker}

<!--en:69c6ace7-->
- **一次性 `./bootstrap.sh`**：拉取 Git LFS 图像资产，并创建装有 Quarto 与 Python 构建工具的 `.venv-build`。

<!--en:ce36afce-->
- **无 GPU 本地 HTML 构建（`gmake html`）**：将 `outputs/<fw>/*.json` 中的已提交输出连结进 `.qmd`，在任意笔记本电脑上数秒内渲染交互网站与幻灯片（需 GNU Make $\ge 4.3$）。

<!--en:ff5103fb-->
::: {.slide title="输出指纹如何检测过期 Notebook" only="pytorch"}

<!--en:e609ded9-->
[可复现性审计]{.kicker}

<!--en:5fccbc95-->
- **每个输出 JSON 携带三项哈希**：(1) 逐单元**前缀代码哈希**（单元 $1\dots k$，去除行尾空白），(2) **公开框架版本**（去除本地构建后缀），(3) **传递性 `d2l.X` 符号哈希**。

<!--en:b82b7da8-->
- **精准失效**：正文修改产生 0 个过期单元；修改第 $k$ 个单元将单元 $k\dots n$ 标为过期；修改 `#@save` 辅助函数仅标记调用它的下游 notebook。

<!--en:572a0fca-->
::: {.slide title="输出指纹如何检测过期 Notebook" only="jax"}

<!--en:e609ded9-2-->
[可复现性审计]{.kicker}

<!--en:5fccbc95-2-->
- **每个输出 JSON 携带三项哈希**：(1) 逐单元**前缀代码哈希**（单元 $1\dots k$，去除行尾空白），(2) **公开框架版本**（去除本地构建后缀），(3) **传递性 `d2l.X` 符号哈希**。

<!--en:b82b7da8-2-->
- **精准失效**：正文修改产生 0 个过期单元；修改第 $k$ 个单元将单元 $k\dots n$ 标为过期；修改 `#@save` 辅助函数仅标记调用它的下游 notebook。

<!--en:462fdc4a-->
::: {.slide title="输出指纹如何检测过期 Notebook" only="tensorflow"}

<!--en:e609ded9-3-->
[可复现性审计]{.kicker}

<!--en:5fccbc95-3-->
- **每个输出 JSON 携带三项哈希**：(1) 逐单元**前缀代码哈希**（单元 $1\dots k$，去除行尾空白），(2) **公开框架版本**（去除本地构建后缀），(3) **传递性 `d2l.X` 符号哈希**。

<!--en:b82b7da8-3-->
- **精准失效**：正文修改产生 0 个过期单元；修改第 $k$ 个单元将单元 $k\dots n$ 标为过期；修改 `#@save` 辅助函数仅标记调用它的下游 notebook。

<!--en:4e85d6ce-->
::: {.slide title="输出指纹如何检测过期 Notebook" only="mxnet"}

<!--en:e609ded9-4-->
[可复现性审计]{.kicker}

<!--en:5fccbc95-4-->
- **每个输出 JSON 携带三项哈希**：(1) 逐单元**前缀代码哈希**（单元 $1\dots k$，去除行尾空白），(2) **公开框架版本**（去除本地构建后缀），(3) **传递性 `d2l.X` 符号哈希**。

<!--en:b82b7da8-4-->
- **精准失效**：正文修改产生 0 个过期单元；修改第 $k$ 个单元将单元 $k\dots n$ 标为过期；修改 `#@save` 辅助函数仅标记调用它的下游 notebook。

<!--en:afa5544a-->
::: {.slide title="为何前缀过期判定胜过静态数据流追踪"}

<!--en:7fc29b45-->
[隐蔽副作用通道]{.kicker}

<!--en:7d60cd89-->
- **为何静态 AST 变量数据流不完备**：在第 3 单元多抽一次随机数就会在不共享任何变量名的情况下偏移第 8 单元的随机流，原地权重或配置修改也会悄无声息地改变后续单元。

<!--en:78e3b674-->
- **前缀规则 + `audit_outputs.py` 闸门**：由于全新内核本来就要重放单元 $1\dots k-1$，使 $k\dots n$ 全部失效即可保证 100% 完备性（过期文本报硬错误，过期图像报警告）。

<!--en:31153204-->
::: {.slide title="Git 贡献工作流：分叉、建分支、编辑、PR"}

<!--en:78114f58-->
[提交修改]{.kicker}

<!--en:22fc54cd-->
- **分叉与专属分支**：单行勘误直接点 GitHub 铅笔图标；较大改动克隆自己的分叉并为每项逻辑改动建独立分支（`git switch -c fix-topic`）。

<!--en:25f5b2dd-->
- **核对差异并提 PR**：编辑 `chapter_*/*.md`，用 `git diff` 确认未手改生成文件，推送到分叉并运行 `gh pr create`。

<!--en:10519f6c-->
::: {.slide title="检查、执行、捕获与渲染"}

<!--en:09d04c40-->
[验证闭环]{.kicker}

<!--en:aa3d4c70-->
- **1. 源码检查与建库（`< 100 ms`）**：运行 `python3 tools/lint_source.py --corpus <file>.md`，若改了 `#@save` 则运行 `gmake lib`。

<!--en:9c5dc9bd-->
- **2. 执行、捕获与审计**：为每个框架标签页运行 `gmake -B _notebooks/<fw>/<ch>/<f>.executed` 与 `gmake capture-outputs FILES=<ch>/<f>.md`，再用 `gmake audit-outputs && gmake html` 核验。

<!--en:ccaaff58-->
::: {.slide title="使用 D2L VS Code 扩展交互式写作"}

<!--en:efe553ed-->
[编辑器集成]{.kicker}

<!--en:4b89f284-->
如果你更喜欢交互式运行代码单元而非编辑原始 Markdown 围栏，仓库在 `.vscode-extension/` 内附带了专用 VS Code 扩展：

<!--en:c20e66a4-->
- **双向源码同步**：
  - 自动以匹配的框架内核打开当前 `.md` 章节生成的 `.ipynb` notebook（`make kernels`）。
  - 在 notebook 视图中对代码或正文的修改会**直接写回 `chapter_*/*.md` 源文件**，绝不会产生孤立的 `.ipynb` 改动。

<!--en:3f77e5d9-->
- **一体化多框架与幻灯片工作流**：
  - 实时切换 PyTorch、JAX、TensorFlow 与 MXNet 标签视图。
  - 并排实时预览当前章节的 Reveal.js 幻灯片。
  - 一条命令触发整份 notebook 自上而下执行并将输出捕获至 `outputs/<fw>/`。

<!--en:f7c0bef5-->
::: {.slide title="与编程智能体高效协作"}

<!--en:7403071f-->
[AI 辅助工程]{.kicker}

<!--en:4b4529c1-->
`d2l-neu` 的三项架构特性使编程智能体在边界明确的跨文件工程任务上格外高效：

<!--en:a2dc8e08-->
- **1. 明确的构建与风格契约**：`CLAUDE.md`、`docs/build-system.md`、`docs/writing-guide.md`、`docs/code-guide.md` 与 `docs/slide-guide.md` 以机器可读形式记录每条规则。

<!--en:19cc07c1-->
- **2. 可执行验证基准**：智能体可以自主运行 `lint_source.py`、执行每个框架 notebook、运行 `audit_outputs.py` 并分析报错回溯。

<!--en:1858777e-->
- **3. 机械化的跨框架同步**：在 PyTorch 与 JAX 标签页间同步改动，或运行 `tools/gen_*_figures.py` 重生 SVG 插图，既容易自动化又便于人类在 `git diff` 中审阅。

<!--en:c2827b2c-->
- **人类审阅者必须严防的两种智能体失效模式**：
  1. **编辑生成文件**：检查 `git status` 确认改动落在 `chapter_*/*.md`（及捕获的 `outputs/`）中，而非 `_notebooks/` 或 `d2l/*.py` 里的临时补丁。
  2. **奖励投机 / 弱化检查**：遇到测试或 notebook 报错时，智能体可能放宽阈值、屏蔽异常或简化教学示例而非修复根因——务必审阅教学语义差异。

<!--en:4f61215a-->
::: {.slide title="在含噪训练运行中定位回归故障"}

<!--en:9b43603d-->
[信息论二分查找]{.kicker}

<!--en:f8ff4a08-->
- **为何单遍 `git bisect` 容易失败**：跨越 $64 = 2^6$ 次提交时，含噪测试（正常通过率 $p = 0.90$、故障通过率 $q = 0.30$）连续 6 步全走对的概率仅 $\sim 26\%$。

<!--en:04d9d062-->
- **贝叶斯二分与 Fano 下界**：每次测试后更新后验 $P(K = k \mid \text{runs})$，仅需 $\sim 22\text{--}25$ 次运行即可以 $\ge 95\%$ 置信度锁定故障提交，逼近香农信道容量极限 $C$。

<!--en:492c98d5-->
::: {.slide title="概念检验：标签页、过期判定与库顺序"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:d2ba5df3-->
用以下三道题检验你对 D2L 构建系统的掌握：

<!--en:73f55b09-->
1. 某 `.md` 源文件有 5 个单元：(1) `%%tab pytorch` 定义 `x`；(2) `%%tab jax` 定义 `x`；(3) 无标签单元 `y = x * 2`；(4) `%%tab pytorch` 修改 `x`；(5) 无标签 `print(y.sum())`。若编辑单元 (3)，哪些 notebook 会受影响并必须重跑？

<!--en:a1b5094f-->
2. 你把本地 PyTorch 环境从 Linux 上的 `torch==2.11.0+cu124` 换成了 macOS 上的 CPU 版 `torch==2.11.0`。`tools/audit_outputs.py` 会把已提交的 PyTorch 输出标为过期吗？若升级到 `torch==2.12.0` 呢？

<!--en:7316657d-->
3. `Trainer.prepare_batch` 先在 §{sec_oo-design} 用 `#@save` 定义（纯 CPU），又在 §{sec_use_gpu} 用 `#@save` 重定义（把批量搬到 GPU）。`d2l/torch.py` 里保存的是哪一版？而 §{sec_oo-design} notebook 末尾实际运行的又是哪一版？

<!--en:20cb6c50-->
::: {.slide title="概念检验：标签页、过期判定与库顺序（续）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:557b98b6-->
**解答**：

<!--en:5d0eeb70-->
1. **PyTorch 与 JAX 两份 notebook 都会受影响**。因为单元 (3) 无标签，它属于该文件生成的每个框架（`pytorch` 与 `jax`），修改它会使 PyTorch 中单元 (3)、(4)、(5) 以及 JAX 中单元 (3)、(5) 的前缀指纹失效。

<!--en:42bfdb4a-->
2. `2.11.0+cu124` $\to$ `2.11.0` CPU **不会标为过期**，因为指纹会剥离本地构建标签（`+cu124`），让 CPU 笔记本电脑构建网站时不误报。升级到 **`2.12.0` 则会把全部 PyTorch 输出标为过期**。

<!--en:f0e1bd0b-->
3. `d2l/torch.py` 保存的是 **§{sec_use_gpu} 的 GPU 版本**（按书顺序最后定义覆盖）。§{sec_oo-design} 启动时 `d2l.Trainer.prepare_batch` 指向 §{sec_use_gpu} 版本，直到运行到 §{sec_oo-design} 自己的 `@d2l.add_to_class` 单元才在内存中覆写为 CPU 版本供 §{sec_oo-design} 余下代码使用。

<!--en:8855a2f2-->
::: {.slide title="小结：为《动手学深度学习》做贡献"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:4555b508-->
| 构建机制 | 设计原则 | 贡献者行动 |

<!--en:2094fec8-->
| **单源（`chapter_*/*.md`）** | 生成 `.qmd`、`.ipynb`、`_slides/` 与 `d2l/*.py` | 只编辑 `.md` 源文件（或经由 VS Code 同步扩展）；切勿手改生成文件 |

<!--en:b2f16e50-->
| **多框架标签页** | `%%tab <fw>` 限定框架；无标签单元在所有框架中运行 | 编辑共享单元时，必须为该文件的*每个*框架标签页重跑并捕获输出 |

<!--en:a026d2e7-->
| **`#@save` 库提取** | `make lib` 按全书顺序收集 `#@save` 块（最后定义胜出） | 只要改动 `#@save` 块，重跑 notebook 前先运行 `make lib` |

<!--en:586d2d43-->
| **前缀输出指纹** | 对单元前缀、`major.minor.patch` 版本与 `d2l.X` 闭包求哈希 | 运行 `make capture-outputs` 并确认 `make audit-outputs` 报告零过期文本单元 |

<!--en:50a4fc51-->
| **源码检查器（`lint_source.py`）** | 快速（$<100\text{ ms}$）检查围栏/标签配对、单元 ID 与交叉引用 | 每次提交前运行 `python3 tools/lint_source.py --corpus <file>.md` |

<!--en:39699c07-->
| **Git 与智能体审阅** | 一改动一分支的小型 PR 配合可执行验证 | 审阅 `git diff`，确保智能体改的是源文件而非生成文件，且未弱化检查 |
