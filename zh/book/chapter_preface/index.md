<!--en:3c0e38c7-->
# 前言

<!--en:468f88d3-->
## 第二版前言

<!--en:4cd42ef5-->
回首望去，第一版仿佛写于另一个世界。那时，文字、插图和代码全靠手工完成，合著者一丝不苟地执行风格规范，而新增一个框架更是离不开专家的巧手——彼时由 Anirudh Dagar 负责 PyTorch 和 JAX，Yuan Tang 负责 TensorFlow。随着全书篇幅突破 1,000 页，并吸引了数百条 GitHub issue、PR 和 Discourse 评论，让一切保持最新成了一项全职工作。于是，当所有作者陆续奔赴不同岗位后，这本书便静静搁置了五年。书中的许多核心理念——例如易于上手的代码、以例施教以及基于笔记本的呈现形式——经受住了时间的考验，如今看来依然和 2020 年一样鲜活。大约一半的内容历久弥新，而另一半则已被更激动人心的新问题、新技术与新应用所取代。至于代码，除了 D2L 库的设计形式之外，留存下来的寥寥无几，因为这几年硬件及相关软件工具链都取得了突飞猛进的发展。

<!--en:5da87d86-->
2026 年发生的两件事促使我重新拾起这个项目，看看能否把 D2L 彻底“翻新”。首先，一家希腊出版社联系我，询问是否同意将本书翻译并在希腊出版印刷。这让我意识到，即便在最后一次更新五年之后，这本书依然有足够价值，仍有人愿意真正重印新版。其次，正如大家在智能体式 AI（agentic AI）浪潮中所看到的，Anthropic、OpenAI 和 Google 的工具让过去难以承担的大规模更新与修复变得前所未有地容易。借助它们，我得以将代码全面升级到现代框架，合并积压的 GitHub issue 与 PR，逐一审阅 Discourse 讨论帖中的错误报告和评论，并系统检查和修正代码、行文、实验与数学公式的一致性。出版技术栈也随之全面现代化：本书现已改用 [Quarto](https://quarto.org) 和 [uv](https://docs.astral.sh/uv/)，讨论区则托管在 [Discourse](https://d2l.discourse.group) 官方服务器上。借助智能体，我还确保所有框架在同一问题上的表现基本一致——不再出现因 JIT 编译使用不当、初始化差异、优化调度不同或依赖“魔法”随机种子而导致的性能退化。这在过去是想都不敢想的奢侈条件，但我相信它显著提升了教学质量，因为全书处处都在示范各个框架的最佳实践。

<!--en:5e8f780f-->
伴随这些基础设施升级，本书的内容也经历了大幅演进。由于 PDF 篇幅已超过 3,000 页，全书早已超出单卷容载，现已按模块化分册重新组织。[基础篇](../chapter_basics/index.qmd)系统构建深度学习的核心根基，旨在作为入门课程的自包含配套教材。[进阶篇](../chapter_advanced/index.qmd)带你走近多个方向的当前前沿，包括[优化算法](../chapter_optimization/index.qmd)、[状态空间模型](../chapter_recurrent-modern/index.qmd)、[Transformer](../chapter_transformers/index.qmd)、[强化学习](../chapter_reinforcement-learning/index.qmd)、[生成对抗网络](../chapter_generative-adversarial-networks/index.qmd)和[扩散模型](../chapter_diffusion-models/index.qmd)，但不会在单一方向上过度展开——鉴于每个领域都在经历信息爆炸，面面俱到地深挖已不现实。[深度学习数学基础](../chapter_mathematics-for-deep-learning/index.qmd)篇幅大幅扩充，深入覆盖了[扩散与流模型](../chapter_mdl-dynamics/index.qmd)、[信息论](../chapter_mdl-information-theory/index.qmd)与[优化理论](../chapter_mdl-optimization/index.qmd)。它非常适合作为该领域数学入门课的教材，也能补齐阅读论文（以及本书部分章节）时常被默认已知的数学背景。在此衷心感谢 Rasool Fakoor 撰写了强化学习与扩散模型章节。

<!--en:2921bcf7-->
前面仍有大量工作等待完成。[语言模型](../chapter_language-models/index.qmd)部分尚未成稿；本书也尚未涵盖现代计算机视觉（图像模型部分目前沿用自第一版）、图形学、音频、语音或半监督学习，对智能体也未作系统阐述。只要假以时日、投入充足的词元并加以用心编校，后者（智能体）将协助我完成前者（这本书）。这也将有助于本书在新的科学发现与新技术涌现时持续保持更新。

<!--en:12544c61-->
*Alex Smola，2026 年 11 月*

<!--en:f8105d57-->
## 第一版前言

<!--en:d55e23c5-->
就在几年前，各大科技公司和创业企业中还没有成群结队的深度学习科学家在研发智能产品与服务。当我们初入这一领域时，机器学习还远未登上每日报纸的头条。我们的父母根本不知道机器学习是什么，更不明白我们为何放弃医学或法律而投身于此。那时，机器学习还是一门探索前沿的纯学术学科，其工业价值局限于语音识别和计算机视觉等少数实际应用。而且，其中许多应用极度依赖领域知识，以至于常被视作完全独立的学科，机器学习只是其中的一小块拼图。彼时，神经网络——也就是本书聚焦的深度学习方法的前身——普遍被视作过时的技术。

<!--en:477fd141-->
然而短短几年间，深度学习便令世界刮目相看，推动了计算机视觉、自然语言处理、自动语音识别、强化学习以及生物医学信息学等众多领域的迅猛发展。更令人欣喜的是，深度学习在诸多实际任务上的成功，反过来也催生了机器学习理论与统计学的新进展。凭借这些突破，我们如今已经能够打造自主程度空前的自动驾驶汽车（尽管仍不及某些公司宣称的那样高度自主）、能够通过追问澄清来调试代码的对话系统，以及在围棋等棋类游戏中击败世界顶尖人类棋手的软件智能体——这一成就曾被认为还要几十年才能实现。如今，这些工具正对产业与社会产生日益深远的影响，改变着电影制作和疾病诊断的方式，并在基础科学中发挥着越来越重要的作用——从天体物理学、气候建模、天气预报一路延伸至生物医学。

<!--en:7fd586dc-->
*Aston Zhang、Zach Lipton、Mu Li、Alex Smola，2021 年*

<!--en:c9dfe567-->
## 关于本书

<!--en:6e4bdc5c-->
本书旨在将*概念*、*背景*与*代码*融于一处，让深度学习变得平易近人。

<!--en:bc1c9331-->
### 融合代码、数学与 HTML 的单一媒介

<!--en:67f95cfd-->
任何计算技术要想充分发挥影响力，都必须易于理解、文档完备，并拥有成熟且维护良好的工具支持。核心思想应当清晰提炼，尽量缩短新从业者的上手时间；成熟的软件库应当自动化常见任务；示例代码应当便于从业者根据自身需求修改、应用和扩展标准模型。

<!--en:d078b25b-->
动态网页应用便是一个贴切的类比。尽管亚马逊等公司在 20 世纪 90 年代就已经开发出成功的数据库驱动网页应用，但直到随后十年间功能强大、文档完善的 Web 框架纷纷涌现，这项技术赋能富有创造力的创业者的巨大潜力才真正得以释放。

<!--en:765e3149-->
要释放深度学习的潜力面临着独特挑战，因为几乎每一个具体应用都融合了多个学科。应用深度学习需要同时理解：（i）将问题转化为特定形式的动机；（ii）给定模型的数学表达；（iii）将模型拟合到数据的优化算法；（iv）用于判断模型何时能泛化到未见数据的统计原理，以及检验模型是否真正实现泛化的实用方法；（v）高效训练模型所需的工程技巧，包括规避数值计算陷阱并充分压榨现有硬件性能。要在同一本书中同时教授提出问题的批判性思维、解决问题的数学方法以及实现方案的软件工具，是一项极具挑战的任务。本书的目标正是提供这样一份一体化资源，帮助有志投身深度学习的读者快速成长。

<!--en:d3a46cea-->
当我们启动这个写作项目时，还没有哪份资源能够同时做到：（i）持续保持更新；（ii）以足够的技术深度覆盖现代机器学习的广度；（iii）将教材应有的严谨阐述与实战教程应有的简洁可运行代码有机交织。虽然博客和 GitHub 仓库里散落着大量代码示例，展示如何使用某个深度学习框架（例如在 TensorFlow 中做基本矩阵运算）或实现特定架构（如 LeNet、AlexNet 或 ResNet），但这些示例通常只展示*如何*实现某种方法，却略去了*为何*做出这些算法设计选择。发表在 [Distill](http://distill.pub) 或个人博客上的交互式文章虽然以可视化方式探讨了若干专题，但往往只涵盖孤立的细分角落，且常常缺少配套代码。与此同时，已出版的深度学习教材——例如全面梳理深度学习基础的 :citet:`Goodfellow.Bengio.Courville.2016`——并未将数学描述与可运行实现衔接起来，读者往往不知如何跨越从理论到代码的鸿沟。此外，还有太多学习资源被锁在商业课程平台的付费墙之后。

<!--en:77f09e2d-->
因此，我们立志打造这样一份学习资源：（i）面向所有人免费开放；（ii）具备足够的技术深度，可作为迈向应用机器学习科学家的跳板；（iii）包含可运行代码，向读者演示*如何*在实践中解决问题；（iv）支持由我们及广大社区快速迭代更新；（v）配套一个[讨论论坛](https://d2l.discourse.group/c/5)，供大家就技术细节和开放性问题互动交流。

<!--en:2fdf61b3-->
这些目标之间常常彼此冲突：公式、定理和参考文献最适合用 LaTeX 撰写与排版；代码最自然地以 Python 表达；而网页则原生依托 HTML 和 JavaScript。更进一步，我们希望同一份内容既能作为可执行笔记本运行，又能呈现为纸质书、可下载的 PDF 以及交互式网站。由于当时没有任何现有出版流程能同时满足这些需求，我们自行搭建了一套工作流（见 :numref:`sec_how_to_contribute`）。我们选择用 GitHub 托管源码并协调社区贡献；用 Markdown 作为融合正文、公式与代码的单一源格式，并据此自动生成 Jupyter Notebook；用 Quarto 作为渲染引擎；用 Discourse 作为讨论平台。尽管没有哪套系统十全十美，这些选择在相互掣肘的需求之间取得了行之有效的平衡。我们相信，《动手学深度学习》是第一部采用这种一体化工作流出版的著作。

<!--en:27b0d331-->
### 在实践中学习

<!--en:cdf06e42-->
许多教材按严格顺序依次铺陈概念，讲透一个主题再进入下一个。例如，:citet:`Bishop.2006` 的经典教材对每个主题的阐述都极为透彻，以至于仅仅读到线性回归一章就需要投入可观的精力。专家们固然欣赏其详尽与严谨，但这种编排方式限制了它作为初学者入门教材的可读性。

<!--en:6dc8f980-->
在本书中，我们对大多数概念采用*按需讲授*的策略。换言之，每当完成一个具体、实际的目标需要某个新思想时，你就会恰逢其时地接触到它。虽然我们用简短的开篇章节介绍了线性代数与概率等必要预备知识——并提供了详尽的数学附录供深入研读——但我们希望你在钻研更抽象的理论之前，先亲身体验训练出第一个可运行模型的成就感。

<!--en:2c6f7130-->
除了少数快速梳理基础数学背景的预备知识笔记本外，后续每一章都会结合真实数据集上的自包含可运行示例，引入分量适中的新概念。这种做法在内容组织上带来了一定挑战：有些模型在逻辑上或许适合合并到同一份笔记本里，而另一些思想则最适合通过依次运行多个模型来体会。即便如此，坚持*一个可运行示例对应一份笔记本*的原则具有显著的实用优势：你可以直接基于我们的代码启动自己的研究或工程项目——只需复制一份笔记本，立刻开始修改即可。

<!--en:9e130586-->
贯穿全书，我们按需将可运行代码与理论背景交织呈现。总体而言，我们倾向于先将工具交到你手中，待你亲眼见到它的实际效果后再补全更深层的原理。例如，在深入分析*随机梯度下降*为何如此有效之前，我们就先用它来训练早期模型。这种编排让从业者能够迅速获得解决问题的工具，代价只是需要你在学习途中暂时信任我们的几处教学安排。

<!--en:9087e740-->
我们也从零开始讲授深度学习的核心概念，经常揭开现代深度学习框架平时对用户隐藏的底层细节。这一点在基础章节尤为突出——我们希望你透彻理解层、损失函数和优化器内部发生的每一个步骤。在这些地方，我们通常会并列给出两种实现：一种仅依赖基本张量运算和自动微分的从零实现，另一种则是调用深度学习框架高层 API 的简洁实现。一旦从底层讲清了某个组件的工作原理，后续章节就会直接使用框架的高层实现。

<!--en:02bb71cd-->
### 内容与结构

<!--en:c15a8c5a-->
本书开篇包含三个简短的导论章节：:numref:`chap_installation` 介绍如何配置代码运行环境，:numref:`chap_notation` 汇总全书的数学符号约定，:numref:`chap_introduction` 概览深度学习的整体图景。全书其余内容划分为七大部分，其中两大核心部分——基础篇与进阶篇——的章节脉络如 :numref:`fig_book_org` 所示。

<!--en:eb0b5fab-->
![本书结构。从一章指向另一章的箭头表示后一章建立在前一章的基础之上；从基础篇指向进阶篇的箭头表示进阶篇的每一章都以基础篇为基础。图中未列出语言模型、图像模型和历史归档部分。](../img/front-book-org.svg)

<!--en:579bc886-->
![全书结构图。从一章指向另一章的箭头表示后者建立在前者之上；从基础篇指向进阶篇的箭头表示进阶篇的每一章都建立在基础篇之上。图中未展示语言模型、图像模型与历史归档三部分。](../img/front-book-org-staging.svg)

<!--en:8d86b3f8-->
* **基础篇**。
在 :numref:`chap_preliminaries` 中，我们带你快速掌握动手学习深度学习的实用预备知识：用张量存储和操纵数据、自动计算导数，以及对概率和不确定性推理。接着，:numref:`chap_regression` 与 :numref:`chap_classification` 将线性模型拟合到数据，并引入本书几乎所有方法的三个基本要素：参数化模型、衡量误差的损失函数以及降低该损失的优化算法。:numref:`chap_perceptrons` 通过添加隐藏层构建深度网络，并探讨为何参数如此庞大的模型仍能泛化到新数据。随后，:numref:`chap_computation` 转向深度学习软件的内部机制：如何由可复用模块组装模型、初始化参数、保存模型并在 GPU 上加速计算。本部分的最后三章将领域结构直接融入网络架构：:numref:`chap_cnn` 和 :numref:`chap_modern_cnn` 中的卷积神经网络（CNN）利用图像的空间对称性，而 :numref:`chap_rnn` 中的循环序列模型则捕捉文本与时间序列的顺序结构。前五章建议按顺序阅读；此后，关于图像和序列的章节可以各自独立学习。

<!--en:bd4cacde-->
* **进阶篇**。
这部分在基础篇的根基之上，展开当今前沿所使用的架构与训练方法。各章可按多种顺序阅读，:numref:`fig_book_org` 中的箭头标明了章节间的依赖关系。基础篇大多将优化器、学习率调度和批量大小当作实用经验来使用，而 :numref:`chap_optimization` 则深入剖析它们为何有效，以及随着模型规模扩大应如何调整。:numref:`chap_attention` 引入*注意力*机制，使序列中的每个位置都能直接从任意其他位置检索信息；:numref:`chap_transformers` 将这些层堆叠为驱动现代大语言模型的 Transformer 架构。:numref:`chap_modern_rnn` 借助状态空间模型重新审视循环机制——它在保持固定大小状态的同时，仍能对序列中的所有位置并行训练。:numref:`chap_performance` 以 Transformer 为贯穿示例，探究制约单 GPU 及多 GPU 训练步速度的瓶颈。:numref:`chap_reinforcement_learning` 与 :numref:`chap_deep_rl` 从监督学习转向通过与环境交互、依据奖励学习的智能体，先从规模小到可以精确求解的表格型问题入手，再借助神经网络扩展到大规模问题。最后，:numref:`chap_gans` 与 :numref:`chap_diffusion` 聚焦生成建模：分别通过生成器与判别器之间的极小极大博弈，以及学习迭代逆转加噪破坏过程来合成新数据。

<!--en:75dc5fa1-->
* **语言模型与图像模型**。[正在编写中的语言模型部分将把进阶篇的方法延伸至现代大语言模型；在新章节成稿前，该部分暂收录第一版的两章自然语言处理内容：预训练词嵌入与 BERT（:numref:`chap_nlp_pretrain`），以及将其应用于情感分析与自然语言推断（:numref:`chap_nlp_app`）。]{.content-hidden when-profile="staging"}[正在编写中的语言模型部分将进阶篇的方法延伸至现代大语言模型：编码器、嵌入与检索（:numref:`chap_lm_encoders`）、预训练（:numref:`chap_lm_pretraining`）、微调（:numref:`chap_lm_finetuning`）、基于偏好与可验证奖励的对齐（:numref:`chap_lm_rl`）、智能体（:numref:`chap_lm_agents`）以及高效推理服务（:numref:`chap_lm_serving`）。]{.content-visible when-profile="staging"}图像模型部分（:numref:`chap_cv`）涵盖目标检测、语义分割和神经风格迁移，目前沿用自第一版，计划在后续全面重写。

<!--en:2f126fdd-->
* **深度学习数学基础**。
本附录系统构建正文所依赖的数学基础。正文各章通常在给出数学结论的同时侧重直观解释，而完整的证明、推导和深入背景则指向这里。:numref:`chap_mdl-linear-algebra` 涵盖几何投影、特征分解与奇异值分解；:numref:`chap_mdl-calculus` 展开多变量导数、梯度以及自动微分的机制；:numref:`chap_mdl-optimization` 为 :numref:`chap_optimization` 中观察到的经验现象提供理论保证（例如为何曲率会对学习率施加约束上界）；:numref:`chap_mdl-probability-statistics` 涵盖统计估计、贝叶斯推断和泛化界；:numref:`chap_mdl-information-theory` 阐明交叉熵的度量含义，以及如何通过散度和最优传输比较概率分布；:numref:`chap_mdl-dynamics` 则系统推导扩散与流生成模型背后的微分方程与随机过程。对某个主题已经熟悉的读者可以跳过相应章节或仅作速查参考；对其他读者而言，本附录本身就是一部自包含的入门教材。

<!--en:344d1818-->
* **深度学习工具**。
:numref:`chap_appendix_tools` 介绍实用的工程工作流：在本地或托管云环境中运行本书的笔记本、选购和配置 GPU 硬件、扩展分布式训练、在生产环境中部署模型以及为本书贡献内容，同时提供 `d2l` 库的 API 参考（:numref:`sec_d2l`）。

<!--en:3c985ab8-->
* **历史归档**。
最后一部分保留了第一版中在第二版不再主动扩充的章节，涵盖高斯过程、超参数优化与推荐系统（从 :numref:`chap_gp` 到 :numref:`chap_recsys`）。

<!--en:96104f9f-->
### 代码

<!--en:b3a3b264-->
本书绝大多数章节都配有可执行代码。我们相信，深度学习中的许多核心直觉最适合通过动手实验来培养：对代码做细微改动，观察结果如何随之变化。理想情况下，一套包罗万象的数学理论应当能提前告诉我们每一处架构或超参数调整会带来何种表现。但在实践中，深度学习从业者往往必须走在形式化理论的前面。尽管进展迅速，许多技术之所以有效的完备理论解释仍未尘埃落定：刻画高度非线性网络所需的数学颇具挑战，泛化往往取决于难以简单形式化的真实数据统计结构，而针对现代架构的系统性理论研究也仍在追赶经验发现的步伐。随着深度学习理论日趋成熟，我们期待在未来的版本中融入更深入的形式化洞见。

<!--en:c86f10a2-->
本书的代码最多提供四种深度学习框架的实现，分别置于独立的交互式标签页中。基础篇与深度学习数学基础附录提供 PyTorch、JAX、TensorFlow 和 MXNet 实现，进阶篇提供 PyTorch 和 JAX 实现。:numref:`chap_installation` 将帮助你选择框架并配置运行环境。每份笔记本都以一个共享的标准导入单元开头，详情见 :numref:`sec_preamble`。为了保持正文紧凑，我们只在那里完整展示一次该前置单元，让后续各节直接切入主题相关的代码。

<!--en:bb3d4b26-->
为避免在各章之间重复编写样板代码，我们将可复用的函数和类汇集到轻量级的 `d2l` 库中。全书中带有 `#@save` 标记的代码块（如辅助函数、基类或标准导入）会在正文中定义并讲解一次，同时自动保存到 `d2l` 包中，以便后续章节直接通过 `d2l` 调用。这些函数与类的完整清单见 :numref:`sec_d2l`。`d2l` 库与框架无关的核心部分只需以下标准 Python 导入：

<!--en:4b9cff6b-->
你正在阅读的是本书的 MXNet 版本。基础篇与深度学习数学基础附录均提供 MXNet 实现；从 :numref:`chap_optimization` 开始的进阶篇提供 PyTorch 和 JAX 实现，阅读进阶章节时可以切换到这两个标签页中的任意一个。我们使用 :numref:`chap_installation` 环境配置中锁定的 MXNet 2.0 构建版本运行 MXNet 代码；如果遇到版本不兼容问题，可改用该锁定环境。`d2l` 库的 MXNet 后端额外添加以下导入：

<!--en:d3fadea1-->
你正在阅读的是本书的 PyTorch 版本，它覆盖全书每一章的实现。我们使用 :numref:`chap_installation` 环境配置中锁定的 PyTorch 版本运行代码。由于深度学习框架迭代迅速，若在使用更新版本时遇到任何不兼容问题，建议改用该锁定环境。`d2l` 库的 PyTorch 后端额外添加以下导入：

<!--en:6a407cc8-->
你正在阅读的是本书的 TensorFlow 版本。基础篇与深度学习数学基础附录均提供 TensorFlow 实现；从 :numref:`chap_optimization` 开始的进阶篇提供 PyTorch 和 JAX 实现，阅读进阶章节时可以切换到这两个标签页中的任意一个。我们使用 :numref:`chap_installation` 环境配置中锁定的 TensorFlow 版本运行代码；由于深度学习框架迭代迅速，若在使用更新版本时遇到任何不兼容问题，建议改用该锁定环境。`d2l` 库的 TensorFlow 后端额外添加以下导入：

<!--en:25e699d6-->
你正在阅读的是本书的 JAX 版本，提供基础篇、进阶篇和深度学习数学基础附录的实现。JAX 通过变换纯数值 Python 函数来工作——自动完成微分、编译与向量化。全书中，我们使用 Flax 的 `nnx` 模块定义神经网络模型，并使用 Optax 提供的优化器训练模型。我们使用 :numref:`chap_installation` 环境配置中锁定的 JAX 生态版本运行代码；由于这些库迭代迅速，若在使用更新版本时遇到任何不兼容问题，建议改用该锁定环境。`d2l` 库的 JAX 后端额外添加以下导入：

<!--en:3b7e757c-->
### 目标读者

<!--en:3d43c720-->
本书面向希望扎实动手掌握现代深度学习的本科生、研究生、软件工程师和研究人员。由于我们从零开始推导每一个概念，读者无需具备深度学习或机器学习背景。深入讲解深度学习方法需要一定的数学与编程基础，但我们只假定读者具备基本的线性代数、微积分、概率论和 Python 知识。如果你想复习这些数学预备知识——或者更深入地探索背后的理论——[深度学习数学基础](../chapter_mathematics-for-deep-learning/index.qmd)附录几乎涵盖了本书用到的全部数学内容。在正文各章中，我们始终将清晰的直觉与核心思想置于形式化数学一般性之上。

<!--en:ab2899ee-->
如果你想进一步夯实数学基础，我们诚挚推荐几部经典著作：:citet:`Bollobas.1999` 的 *Linear Analysis* 深入讲解了线性代数与泛函分析；*All of Statistics* :cite:`Wasserman.2013` 简明清晰地介绍了统计推断；Joe Blitzstein 关于概率论的[教材](https://www.amazon.com/Introduction-Probability-Chapman-Statistical-Science/dp/1138369918)与[课程](https://projects.iq.harvard.edu/stat110/home)同样是教学佳作。最后，如果你是 Python 新手，建议在动手运行代码之前先学习一份交互式 [Python 教程](http://learnpython.org/)。

<!--en:334b5836-->
### 笔记本、网站、GitHub 与论坛

<!--en:1cb5fffd-->
本书所有可执行笔记本均可从 [D2L.ai 网站](https://d2l.ai)和我们的 [GitHub 仓库](https://github.com/smolix/d2l-neu)下载。我们还维护着活跃的社区讨论论坛 [d2l.discourse.group](https://d2l.discourse.group/c/5)；阅读任何一节时若有疑问，都可以在笔记本底部找到指向对应讨论帖的直达链接。

<!--en:37aeb2c1-->
## 致谢

<!--en:2ea4ef65-->
我们衷心感谢为英文版和中文版作出贡献的数百位社区成员，他们帮助改进了内容并提供了宝贵反馈。本书最初以 MXNet 作为主要框架实现；我们感谢 Anirudh Dagar 和 Yuan Tang 分别将早期 MXNet 代码的主体部分适配为 PyTorch 和 TensorFlow 实现。自 2021 年 7 月起，我们以 PyTorch 为主要框架，使用 PyTorch、MXNet 和 TensorFlow 重新设计并实现了本书。我们感谢 Anirudh Dagar 将近期 PyTorch 代码的主体部分适配为 JAX 实现；感谢来自百度的 Gaosheng Wu、Liujun Hu、Ge Zhang 和 Jiehang Xie 在中文版中将近期 PyTorch 代码的主体部分适配为飞桨（PaddlePaddle）实现；感谢 Shuai Zhang 将出版社的 LaTeX 样式集成到 PDF 构建流程中。

<!--en:5a5a5764-->
在 GitHub 上，我们感谢每一位为第一版作出贡献、让本书惠及所有读者的贡献者。他们的 GitHub ID 或姓名如下（排名不分先后）：alxnorden, avinashingit, bowen0701, brettkoonce, Chaitanya Prakash Bapat, cryptonaut, Davide Fiocco, edgarroman, gkutiel, John Mitro, Liang Pu, Rahul Agarwal, Mohamed Ali Jamaoui, Michael (Stu) Stewart, Mike Müller, NRauschmayr, Prakhar Srivastav, sad-, sfermigier, Sheng Zha, sundeepteki, topecongiro, tpdi, vermicelli, Vishaal Kapoor, Vishwesh Ravi Shrimali, YaYaB, Yuhong Chen, Evgeniy Smirnov, lgov, Simon Corston-Oliver, Igor Dzreyev, Ha Nguyen, pmuens, Andrei Lukovenko, senorcinco, vfdev-5, dsweet, Mohammad Mahdi Rahimi, Abhishek Gupta, uwsd, DomKM, Lisa Oakley, Bowen Li, Aarush Ahuja, Prasanth Buddareddygari, brianhendee, mani2106, mtn, lkevinzc, caojilin, Lakshya, Fiete Lüer, Surbhi Vijayvargeeya, Muhyun Kim, dennismalmgren, adursun, Anirudh Dagar, liqingnz, Pedro Larroy, lgov, ati-ozgur, Jun Wu, Matthias Blume, Lin Yuan, geogunow, Josh Gardner, Maximilian Böther, Rakib Islam, Leonard Lausen, Abhinav Upadhyay, rongruosong, Steve Sedlmeyer, Ruslan Baratov, Rafael Schlatter, liusy182, Giannis Pappas, ati-ozgur, qbaza, dchoi77, Adam Gerson, Phuc Le, Mark Atwood, christabella, vn09, Haibin Lin, jjangga0214, RichyChen, noelo, hansent, Giel Dops, dvincent1337, WhiteD3vil, Peter Kulits, codypenta, joseppinilla, ahmaurya, karolszk, heytitle, Peter Goetz, rigtorp, Tiep Vu, sfilip, mlxd, Kale-ab Tessera, Sanjar Adilov, MatteoFerrara, hsneto, Katarzyna Biesialska, Gregory Bruss, Duy–Thanh Doan, paulaurel, graytowne, Duc Pham, sl7423, Jaedong Hwang, Yida Wang, cys4, clhm, Jean Kaddour, austinmw, trebeljahr, tbaums, Cuong V. Nguyen, pavelkomarov, vzlamal, NotAnotherSystem, J-Arun-Mani, jancio, eldarkurtic, the-great-shazbot, doctorcolossus, gducharme, cclauss, Daniel-Mietchen, hoonose, biagiom, abhinavsp0730, jonathanhrandall, ysraell, Nodar Okroshiashvili, UgurKap, Jiyang Kang, StevenJokes, Tomer Kaftan, liweiwp, netyster, ypandya, NishantTharani, heiligerl, SportsTHU, Hoa Nguyen, manuel-arno-korfmann-webentwicklung, aterzis-personal, nxby, Xiaoting He, Josiah Yoder, mathresearch, mzz2017, jroberayalas, iluu, ghejc, BSharmi, vkramdev, simonwardjones, LakshKD, TalNeoran, djliden, Nikhil95, Oren Barkan, guoweis, haozhu233, pratikhack, Yue Ying, tayfununal, steinsag, charleybeller, Andrew Lumsdaine, Jiekui Zhang, Deepak Pathak, Florian Donhauser, Tim Gates, Adriaan Tijsseling, Ron Medina, Gaurav Saha, Murat Semerci, Lei Mao, Levi McClenny, Joshua Broyde, jake221, jonbally, zyhazwraith, Brian Pulfer, Nick Tomasino, Lefan Zhang, Hongshen Yang, Vinney Cavallo, yuntai, Yuanxiang Zhu, amarazov, pasricha, Ben Greenawald, Shivam Upadhyay, Quanshangze Du, Biswajit Sahoo, Parthe Pandit, Ishan Kumar, HomunculusK, Lane Schwartz, varadgunjal, Jason Wiener, Armin Gholampoor, Shreshtha13, eigen-arnav, Hyeonggyu Kim, EmilyOng, Bálint Mucsányi, Chase DuBois, Juntian Tao, Wenxiang Xu, Lifu Huang, filevich, quake2005, nils-werner, Yiming Li, Marsel Khisamutdinov, Francesco "Fuma" Fumagalli, Peilin Sun, Vincent Gurgul, qingfengtommy, Janmey Shukla, Mo Shan, Kaan Sancak, regob, AlexSauer, Gopalakrishna Ramachandra, Tobias Uelwer, Chao Wang, Tian Cao, Nicolas Corthorn, akash5474, kxxt, zxydi1992, Jacob Britton, Shuangchi He, zhmou, krahets, Jie-Han Chen, Atishay Garg, Marcel Flygare, adtygan, Nik Vaessen, bolded, Louis Schlessinger, Balaji Varatharajan, atgctg, Kaixin Li, Victor Barbaros, Riccardo Musto, Elizabeth Ho, azimjonn, Guilherme Miotto, Alessandro Finamore, Joji Joseph, Anthony Biel, Zeming Zhao, shjustinbaek, gab-chen, nantekoto, Yutaro Nishiyama, Oren Amsalem, Tian-MaoMao, Amin Allahyar, Gijs van Tulder, Mikhail Berkov, iamorphen, Matthew Caseres, Andrew Walsh, pggPL, RohanKarthikeyan, Ryan Choi 以及 Likun Lei。

<!--en:0bec82b4-->
我们感谢亚马逊云科技（Amazon Web Services），特别是 Wen-Ming Ye、George Karypis、Swami Sivasubramanian、Peter DeSantis、Adam Selipsky 和 Andrew Jassy 在本书写作期间给予的慷慨支持。没有充足的时间、资源，与同事的交流以及持续的鼓励，这本书就不可能问世。在本书筹备出版的过程中，剑桥大学出版社提供了卓越的支持；我们衷心感谢策划编辑 David Tranah 的协助与专业精神。

<!--en:dc84a00f-->
### 第二版贡献者

<!--en:3945e89f-->
我们同样感谢过去四年来在 GitHub 和讨论论坛上报告勘误、提出数学与教学澄清建议、修复失效链接和代码缺陷或提交 pull request 的众多社区成员，包括 Abhishek Gupta (\@abhishek-gupta2707), Akshaya Bali (\@akshayabali), Alankrit (\@alankrit02), Alexhead (\@Alexhead), Amirhossein (\@amirhosein-mesbah), Andrey (\@v4lproik), Andrii Oriekhov (\@andriyor), Ankit Kumar Singh (\@ankitkumarsingh19091995), Ashwinpathak20 (\@ashwinpathak20), Avinash (\@avinashscs), Baptiste (\@baptiste-pasquier), Basti564 (\@Basti564), Berke (\@berkeoral), Bhavesh Laddagiri (\@bhaveshladdagiri), Bjoernenz (\@bjoernenz), Brian Bartoldson (\@bartoldson), Catalin (\@catalin-sipos), Chaitanya (\@chaitanyab2001), Cuong V. Nguyen (\@ncv), Daniel (\@dakenf), Daniel (\@dani2442), Danishjeet Singh (\@danishjeet), dark_master (\@Dark_Master), Dd3607 (\@Dd3607), Denis Kazakov (\@Denis-Kazakov), Dilip (\@DilipSCU), doc_karl (\@Doc_Karl), DomonkosNagy (\@DomonkosNagy), Dongryeol Lee (\@dongryeol-lee), Dr.rer.nat (\@Dr.rer.nat), Duc (\@nguyenduc1102), Ebad Sayed (\@ebadsayed), Elvis (\@elvisesp), Emmett (\@emmett9001), EnesBerkSak (\@EnesBerkSak), Eurus (\@Eurus-Holmes), Evan (\@evanmiller), Evgenii (\@kaiser179), Fardin (\@fardinabbasi), Fenilgandhi (\@fenilgandhi), Fredrick (\@FriskyFred), Fzyzcjy (\@fzyzcjy), Georgy (\@goshik92), Glenn (\@glennmatlin), GoodMan (\@GoodMan666), Hannes (\@hannesdornbusch), Haocong Wang (\@HaocongWang), HappyB1rd (\@HappyB1rd), Harsh (\@Harsh8604), HenryJia (\@HenryJia), Himanshu (\@himanshurawlani), HyeongjinKim (\@HyeongjinKim), Inaki (\@InakiLPP), James (\@james-Howard), Jayanth (\@jayanthjayanth), Jcbl1 (\@jcbl1), Jiawei He (\@h-jiawei), Jinyang (\@jinyangyuan), Joe (\@joekakone), Jon (\@jontonsoup4), Jonathan (\@JonathanRayner), Juanlu (\@Juanlu001), Juha (\@kamiju), kishan_kc (\@Kishan_KC), L. Jia (\@L.Jia), Legin (\@Legin2022), Lieven (\@lievengovaerts), Lin (\@Lin13579), Lockon (\@Lockon007), Lorenzoh (\@lorenzoh), Luohao (\@luohao-brian), Mahmood (\@mahmood-taghavi), Manimaran (\@Manimaran-T), Marc (\@MarcBresson), Mark (\@Mark1001), Martin (\@mjirik), Matthieu (\@matthieubulte), Mhamed (\@mhamedbenhadj), Michael (\@michael-fonder), Mieszko (\@Mieszko4), Minato (\@Minato-namikaze), Moises (\@moises-b2), MrDiver (\@MrDiver), Noam (\@noamgot), Notplus (\@notplus), OvO (\@OvO), Pan (\@pan-x-c), Phumtawan (\@Phumtawan), Piotrek (\@piotrek-k), prajwal_pitlehra (\@Prajwal_Pitlehra), Qaq (\@qaq), Ranis (\@ranisalt), Robert (\@robert-abc), Saketh (\@sakethram), Sam (\@SamFancher), Satvik (\@Satvik-Garg), Sepehr (\@sepehr-gh), Sepehr (\@sepehrnoey), Shichao (\@shichaoy), Shiva (\@shiva-sankaran), Smsxgz (\@smsxgz), Sravan (\@sravan-s), Stest2012 (\@stest2012), Tirth (\@Tirth27), Tushar (\@tusharmaurya), Verify (\@verify-code), Victor (\@victor-iyi), Wj (\@wj-Mcat), Xinyu (\@xinyu-dev) 以及 Yibo (\@yibotongxue)。

<!--en:dcd4d01d-->
我们同样感谢以下读者在论坛和代码仓库中的积极参与、反馈与技术讨论：

<!--en:51702d68-->
Amritansh (\@Amritansh), Angad (\@Angad_Sandhu), anh_tuan_bui (\@Anh_Tuan_Bui), arijit_das (\@Arijit_Das), Artyom (\@artyompal), carlos_arriaga (\@Carlos_Arriaga), Daniel, David (\@d_c), Fan (\@Fan_Gu), Hanker (\@Hanker), Igor (\@igormorgado), Jeet (\@Jeet), Jonathan (\@jonathan-code-r), mahmoud_taha (\@Mahmoud_Taha), Marios (\@marios_g), Mark (\@Mark_Hall), max_ah (\@Max_Ah), Maxe (\@Maxe), Mugen (\@Mugen), Nishant (\@Nishant_Thakur), Porter (\@Porter), Raj (\@Raj), Rling (\@Rling) 以及 Sansui (\@Sansui)。

<!--en:dda32b61-->
[讨论](https://d2l.discourse.group/t/18)

<!--en:db81ad28-->
[讨论](https://d2l.discourse.group/t/20)

<!--en:dedd2dcd-->
[讨论](https://d2l.discourse.group/t/186)

<!--en:ef35fe23-->
[讨论](https://d2l.discourse.group/t/17963)

<!--en:473ac740-->
::: {.slide title="D2L 代码基础"}

<!--en:e6227312-->
D2L 笔记本使用来自 `d2l` 包的共享导入和辅助函数。带有 `#@save` 标记的代码块会被导出到该包中，以便后续笔记本聚焦于模型本身，而无需重复编写环境配置代码。该库的头部仅包含导入语句，并将对应模块绑定到名称 `d2l`：

<!--en:2cd285c2-->
::: {.slide title="特定框架的导入"}

<!--en:c01956d1-->
每个后端标签页都会导入全书使用的张量库、神经网络层、数据变换与工具函数。公共的 `d2l` 命名空间保持统一，而底层实现随所选标签页切换。

<!--en:6a7286e9-->
::: {.slide title="如何阅读后续笔记本"}

<!--en:7b48f6d3-->
- `#@save` 表示该代码将被纳入可复用的 `d2l` 库中。

<!--en:761e50f3-->
- `#@tab` 标记面向 MXNet、PyTorch、TensorFlow 或 JAX 的特定后端代码。

<!--en:1af7d3e0-->
- 其余各章重点讲解算法；本前言则说明这些共享名称与导入语句的来源。
