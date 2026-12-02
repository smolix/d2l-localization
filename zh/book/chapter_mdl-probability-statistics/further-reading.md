<!--en:7902ddfd-->
# 延伸阅读

<!--en:0f8c5028-->
本节末尾的书单汇集了配合本章学习的教材与课程。在此之前，我们先看看本章略去的内容。按照本章的顺序，每条短文都从我们讲过的方法的一项局限出发，说明文献如何突破这一局限。其中两项思想——保形预测（conformal prediction）与置信序列（confidence sequences）——在实践中立即可用，能在真实实验纷繁复杂的条件下修补 :numref:`sec_mdl-statistics` 中的区间与检验。其余内容（如 VC 维）主要具有理论价值，而有些议题（如梯度噪声是否真正服从重尾分布）目前仍在热烈争论之中。本书后续内容不依赖本节，因此可将它视作进一步探索的路线图。

<!--en:4e312377-->
## 概率模型

<!--en:f70877d7-->
我们从分布论的三项延伸开始：一类游走于离散与连续之间的微妙分布、方差无穷大时均值的极限定律，以及选项相似时 softmax 的一个经典怪癖。

<!--en:3f2eee7e-->
### 既无原子也无密度的分布

<!--en:e9632933-->
在 :numref:`sec_mdl-random_variables` 中，我们指出具有密度的随机变量没有点质量（原子），并把每个分布视为离散分布、有密度的连续分布或两者的混合。令人惊讶的是，逆命题并不成立：没有原子并不足以保证存在密度。为了看清原因，在 $[0, 1]$ 中用 $3$ 进制构造一个随机数，只使用数字 $0$ 和 $2$，每一位独立地用均匀硬币选取。它的累积分布函数处处连续，因此没有任何单个点携有正概率，然而它的全部质量都落在总长度为零的 Cantor 集上。没有任何密度函数能在长度为零的集合上积分为 $1$。

<!--en:b67974c8-->
*Lebesgue 分解*完善了这一分类：实直线上的每个概率分布都是离散部分、有密度部分与*奇异连续*部分（如 Cantor 分布）的混合。存在密度恰好等价于关于长度*绝对连续*，此时 Radon–Nikodym 定理给出了相应的密度。:citet:`Billingsley.1995` 在这种测度论基础上系统构建了概率论；在那里，期望统一为关于分布的单次积分，而本章中的求和与积分只是其中的两种特例。

<!--en:b9156b2b-->
### 重尾与稳定律

<!--en:995d4630-->
正如 :numref:`sec_mdl-random_variables` 指出，独立 Cauchy 抽样的均值仍服从完全相同的 Cauchy 分布，而练习 :exref:`ex_mdl-random-variables-heavy-tail-averages` 表明，幂律尾部变量的均值收敛速度远慢于熟悉的 $1/\sqrt{n}$ 速率。既然它们不趋近于高斯分布，那会收敛到什么？当尾部 $P(|X| > x)$ 按 $x^{-\alpha}$（$0 < \alpha < 2$）衰减时，方差无穷大，经适当中心化并按 $n^{1/\alpha}$（而非 $\sqrt{n}$）缩放的和会收敛到 *$\alpha$-稳定律*（alpha-stable law）。Cauchy 分布是 $\alpha = 1$ 的对称稳定律，而高斯分布处于边界 $\alpha = 2$。:citet:`Gnedenko.Kolmogorov.1954` 建立了这些极限定律的经典理论。

<!--en:4875a291-->
在深度学习中，重尾现象在两个方向引起了关注：一是小批量梯度噪声，:citet:`Simsekli.Sagun.Gurbuzbalaban.2019` 将其建模为 $\alpha$-稳定分布；二是训练后权重矩阵的特征值谱 :cite:`Martin.Mahoney.2021`。不过应当保持一分审慎：这类实证主张都依赖对尾部指数 $\alpha$ 的估计，而观测尾部延伸到多远会极大地改变估计结果。

<!--en:e9f6ae4a-->
### 选择模型与无关选项

<!--en:2709f438-->
在 :numref:`subsec_mdl-softmax-origins` 中，我们通过在每个选项得分上叠加独立 Gumbel 噪声导出了 softmax。这种独立性的一个后果是：任意两个选项之间的几率比 $p_i / p_j = e^{z_i - z_j}$ 完全无视菜单上的其他所有选项。一旦两个选项近乎重复，这条性质就会失效。设想一位通勤者在开车与坐红公交之间五五开。如果城市增开一趟完全相同的蓝公交，通勤者理应仍有一半时间开车，把剩下的一半平分给两趟公交。然而在 softmax 下，三个选项都会分得 $\tfrac{1}{3}$ 的概率。

<!--en:c3d6b8c6-->
允许相似选项的噪声相互关联（如嵌套 logit 模型或带相关高斯噪声的 probit 模型），可以把开车的概率维持在 $\tfrac{1}{2}$ 附近，代价是失去闭式选择概率。:citet:`McFadden.1974` 从 Gumbel 噪声导出了 logit 模型，并将这一限制——即 Luce 的*无关选项独立性*（independence of irrelevant alternatives）——指明为其核心建模局限。

<!--en:89afc9a1-->
## 估计与检验

<!--en:e1cc6019-->
:numref:`sec_mdl-statistics` 中的置信区间与假设检验依赖三项便利假设：高斯近似、已知误差模型，或在看到数据前就固定样本量。下面三个专题分别展示放弃其中一根拐杖后会发生什么。

<!--en:5d8f1379-->
### 更优的自助法区间

<!--en:0649f53c-->
:numref:`sec_mdl-statistics` 中简单的百分位自助法会继承重采样估计中的任何偏差或偏度，因此在小样本或偏态统计量上，其实际覆盖率可能明显低于标称水平。两种改进弥补了大部分差距：*学生化*（studentized）自助法重采样的是自归一化枢轴量 $(\hat\theta^* - \hat\theta)/\widehat{\textrm{se}}^*$ 而非 $\hat\theta^*$ 本身；而 *BCa*（偏差校正与加速，bias-corrected and accelerated）区间则移动百分位截断点，同时校正偏差以及标准误随 $\theta$ 变化的方式。对于单侧区间，两种改进都将覆盖误差从 $1/\sqrt{n}$ 量级缩小到了 $1/n$ 量级 :cite:`Hall.1992`。在数千个测试样本上报告准确率时很少需要它们，但在小评估集或错误率比值上它们立竿见影。:citet:`DiCiccio.Efron.1996` 对这些方法给出了清晰综述。

<!--en:21c854e6-->
### 保形预测

<!--en:3d46456b-->
训练好的神经网络给出的是点预测，除非我们愿意假设参数化误差模型，否则它并不附带具有覆盖保证的预测区间。*划分保形预测*（split conformal prediction）彻底绕开了建模假设。利用 $n$ 个留出校准点，我们为模型在每个点上的偏离程度打分（例如残差 $|y - f(\mathbf{x})|$）。对新输入，我们返回所有得分不超过第 $\lceil(n+1)(1-\alpha)\rceil$ 小校准得分的标签。

<!--en:ad73e69b-->
只要校准点与测试点可交换，所得预测集就对*任何*模型和*任何*数据分布以至少 $1 - \alpha$ 的概率包含真实标签。其证明运用了与置换检验相同的对称性：在可交换性下，测试得分在全部 $n + 1$ 个得分中的秩服从均匀分布。实践中有一条前提需要注意：该保证是在输入上取平均（边缘）成立，而非对每个具体输入条件成立。:citet:`Vovk.Gammerman.Shafer.2022` 系统发展了完整理论，而 :citet:`Angelopoulos.Bates.2023` 提供了附带分类与回归代码的通俗教程。

<!--en:69bbbe7a-->
### 置信序列

<!--en:4a8e3d01-->
:numref:`sec_mdl-statistics` 中的 $z$ 检验假设你在看到任何结果之前就已定好样本量 $n$。倘若改为每来一批数据就偷看一眼、一见 $p < 0.05$ 就停手，只要观察得足够久，误报就几乎必然发生。练习 :exref:`ex_mdl-statistics-peeking` 构造了一个无论偷看多少次都保持有效的高斯混合鞅检验。*置信序列*将这一思想推进到完整区间，使其在任意样本量 $n$ 下同时成立，且适用于任意有界或次高斯数据而非单一参数模型。换取这份自由的代价是区间变宽，但对最紧致的边界而言，额外宽度增长得极其缓慢，仅如 $\sqrt{\log\log n}$。:citet:`Howard.Ramdas.McAuliffe.ea.2021` 借助非负上鞅构造了这类序列，而 :citet:`Johari.Koomen.Pekelis.ea.2017` 描述了始终有效的 $p$ 值如何在商业 A/B 测试平台中落地。

<!--en:1ba803d4-->
## 后验计算

<!--en:c000dade-->
在 :numref:`sec_mdl-bayesian-computation` 中，我们用单条马尔可夫链（随机游走 Metropolis 算法）处理了一个双参数后验。真实的贝叶斯模型拥有成千上万乃至数百万参数，这需要更敏锐的采样器和可扩展的近似方法。

<!--en:33fc1c76-->
### Gibbs 采样与 Hamiltonian 蒙特卡洛

<!--en:4fe7ca5e-->
随机游走 Metropolis（:numref:`sec_mdl-bayes-mcmc`）需要在每个方向上调节提议尺度，并靠微小的扩散步缓慢前行。当后验维度很高或高度相关时，链会把大部分时间浪费在原地来回徘徊上。*Gibbs 采样*每次按精确条件分布更新一个坐标，因此每一步都被接受，免去了调节提议的麻烦；代价是这些条件分布必须易于采样，且坐标间的强相关性仍会拖慢它 :cite:`Geman.Geman.1984`。

<!--en:ee0fee8d-->
*Hamiltonian 蒙特卡洛*（HMC）采用了更具物理色彩的思路：将 $-\log\tilde{p}$ 视作势能，注入随机动量，并利用梯度模拟多步轨迹。由于动力学几乎守恒能量，单次提议就能跨越后验滑行很远且仍以高概率被接受。:citet:`Neal.2011` 对该方法及其调参给出了透彻介绍，而 :citet:`Hoffman.Gelman.2014` 借助无掉头采样器（No-U-Turn Sampler，NUTS）自动化了轨迹长度选择，使其成为 Stan 背后的默认引擎。

<!--en:87c7a178-->
### 神经网络的后验

<!--en:9d5b75e9-->
:numref:`sec_mdl-bayesian-computation` 中的每一种算法在每一步都要在整个数据集上计算完整对数联合密度，而 Laplace 近似还需要存储并求逆 $d \times d$ 的 Hessian 矩阵。对于拥有数百万参数和数百万训练样本的神经网络，这两者都不可行。*随机梯度 Langevin 动力学*（SGLD）改造了练习 :exref:`ex_mdl-bayesian-computation-mala` 中的未调整 Langevin 更新，代入小批量梯度与衰减步长，以放弃 Metropolis 接受检验换取与普通 SGD 相同的单步开销 :cite:`Welling.Teh.2011`。Laplace 近似则以另一种方式扩展规模，只保留曲率中最具信息量的片段：每层一个 Kronecker 分解块，或者仅仅最后一层 Hessian 矩阵。:citet:`Daxberger.Kristiadi.Immer.ea.2021` 表明，这些轻量级近似往往只需极小比例的计算量，就能媲美昂贵得多的贝叶斯方法。

<!--en:2323a87b-->
## 集中性与学习理论

<!--en:ea66818a-->
下面前两个主题将 :numref:`sec_mdl-concentration-generalization` 与 :numref:`sec_mdl-generalization-bounds` 的工具推广到简单均值和 Rademacher 复杂度之外。后两个主题则直面理论小节结尾留下的谜题：如何为算法实际找到的特定解——而非潜伏在假设类中的最坏函数——证明泛化保证。

<!--en:e0b68a2d-->
### 有界差分与 Lipschitz 函数

<!--en:f1d9fa26-->
:numref:`sec_mdl-concentration-generalization` 中的 Chernoff 方法依赖于独立项之和。许多我们关心的量（例如整个模型类上真实风险与经验风险的最大差距）依赖于独立输入，却并非简单求和。*McDiarmid 不等式*将 Hoeffding 界推广到这类函数：把“每项落在长度为 $c_i$ 的区间内”替换为“仅改变第 $i$ 个输入最多使函数变动 $c_i$”，同样的尾部界 $e^{-2t^2/\sum_i c_i^2}$ 依然成立，其证明是用鞅替代矩母函数的乘积。

<!--en:616e9323-->
高斯向量享有更简洁的性质：对任意维度 $d$ 的标准高斯向量，每个 $L$-Lipschitz 函数 $f$ 都满足 $P(|f - \mathbb{E}f| \ge t) \le 2e^{-t^2/(2L^2)}$。因为欧几里得范数是 $1$-Lipschitz 的，所以无论 $d$ 增长到多大，它围绕薄球壳的波动都保持在 $1$ 的量级。:citet:`Boucheron.Lugosi.Massart.2013` 对这两条结果及其背后工具给出了全面阐述。

<!--en:9780de59-->
### VC 维与覆盖数

<!--en:30ae3ef8-->
在 :numref:`sec_mdl-generalization-bounds` 中，我们通过 Rademacher 复杂度控制无穷假设类。经典替代方案是计算函数类在有限点集上能产生多少种不同标注。假设二元分类器族无法实现任意 $d+1$ 个点的全部 $2^{d+1}$ 种标注（例如 $\mathbb{R}^m$ 中的线性半空间有 $d = m + 1$）。Sauer 引理保证该类在任意 $n \ge d$ 个点上至多产生 $(en/d)^d$ 种标注，再对这些标注套用并集界便得到 $\sqrt{d \log n / n}$ 量级的泛化差距——这正是 :citet:`Vapnik.Chervonenkis.1971` 的著名论证。对于实值函数类，则改为在每个分辨率 $\epsilon$ 下用有限个代表覆盖函数类；一种称为*链化*（chaining）的技术跨尺度求和，还能削去多余的 $\log n$ 因子 :cite:`Vershynin.2018`。

<!--en:5a925ffc-->
### PAC-Bayes 界

<!--en:f21e276c-->
:numref:`sec_mdl-generalization-bounds` 中的每条界都防范着看到数据前固定的假设类中最坏的那个函数。*PAC-Bayes* 界转换了视角：它评估看到数据*之后*选出的函数上后验分布 $Q$，并以事先固定的先验 $P$ 作为参照。此时类复杂度项被替换为根号下的 $D_{\textrm{KL}}(Q\|P)/n$ :cite:`McAllester.1999`。即便完整假设类庞大无比，只要后验紧贴先验，付出的复杂度惩罚依然很小。基于这一思想，:citet:`Dziugaite.Roy.2017` 围绕 SGD 找到的权重优化了一个高斯后验，为参数量远超训练样本数的随机网络在二分类 MNIST 任务上给出了非空洞的泛化界。

<!--en:ac75992d-->
### 算法稳定性

<!--en:418d2157-->
随机标签实验（:numref:`subsec_random_labels`）清楚表明，神经网络*能够*表示的函数类远远大于 SGD 在真实数据上实际访问的子集。*算法稳定性*界定的是学习算法本身而非假设类。如果替换任意单个训练样本最多使学得模型在任意测试点上的损失改变 $\beta$，那么期望泛化差距也在 $\beta$ 量级，而 McDiarmid 不等式能将该期望界提升为高概率界 :cite:`Bousquet.Elisseeff.2002`。对于光滑的 Lipschitz 凸损失，SGD 的稳定性参数 $\beta$ 正比于其步长总和除以 $n$，从而在训练步数更少或步长更小时给出更紧的保证 :cite:`Hardt.Recht.Singer.2016`。

<!--en:c6669a52-->
## 基于计数的分类器

<!--en:73a72916-->
最后我们给出 :numref:`sec_mdl-naive_bayes` 的两项延续：当单一温度不足以修复失准概率时的校准方法，以及利用生成式分类器从未标注数据中学习——这是纯判别式拟合无法直接做到的。

<!--en:2a6d198f-->
### 超越单温度的校准

<!--en:32a74feb-->
当分类器得分在相差一个乘法缩放因子的意义下准确时，温度缩放（练习 :exref:`ex_mdl-naive-bayes-temperature-scaling`）非常有效。若失真更复杂，则需要更丰富的映射。*Platt 缩放*在将二分类得分映射到概率的逻辑曲线中同时拟合斜率与截距 :cite:`Platt.1999`，而保序回归（isotonic regression）则拟合任意单调不减函数；:citet:`Zadrozny.Elkan.2002` 将保序回归用于校准朴素贝叶斯及其他分类器。其中的权衡并不陌生：越灵活的校准器越需要更多留出数据以避免过拟合，而对现代深度网络而言，单一温度往往同样有效 :cite:`Guo.Pleiss.Sun.Weinberger.2017`。

<!--en:894a7b15-->
### 半监督朴素贝叶斯

<!--en:a0547d40-->
在许多现实问题中，带标签样本昂贵，而无标签输入唾手可得。由于朴素贝叶斯对每个类别如何生成特征建模，将无标签样本缺失的类别视为隐变量，就能自然地把它纳入似然之中。:numref:`sec_mdl-latent-em-elbo` 中的 EM 算法随后在两步之间交替：为无标签样本计算类别后验，再用这些后验作为分数标签更新词频或像素计数。:citet:`Nigam.McCallum.Thrun.ea.2000` 在仅有寥寥几篇标注文档的文本分类任务中展示了显著的准确率提升，同时也提醒：当生成模型对数据拟合不佳时，无标签数据反而可能帮倒忙。

<!--en:35e6f3e0-->
## 概率与统计综合参考资料

<!--en:f3e47eb0-->
**书籍**

<!--en:ea6b0504-->
- [Introduction to Probability — Blitzstein & Hwang](https://probabilitybook.net/)：引人入胜的概率论入门读物，涵盖 :numref:`sec_mdl-random_variables` 与 :numref:`sec_mdl-distributions` 中的随机变量、期望、条件分布与常见分布；配套哈佛大学 Stat 110 课程，提供免费 PDF。

<!--en:9d567148-->
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/)：第 6 章自洽地回顾了概率与分布，包含 :numref:`sec_mdl-exponential-family` 中的指数族。

<!--en:17001375-->
- [All of Statistics — Wasserman](https://www.stat.cmu.edu/~larry/all-of-statistics/)：面向计算机科学家的简明统计教材，涵盖估计、检验、置信区间与自助法，对应 :numref:`sec_mdl-statistics` 与 :numref:`sec_mdl-maximum_likelihood`；配套页面提供勘误、代码与数据集。

<!--en:44e50319-->
- [Computer Age Statistical Inference — Efron & Hastie](https://hastie.su.domains/CASI/)：探讨自助法、大规模假设检验以及频率学派与贝叶斯推断之间的关系，可作为 :numref:`sec_mdl-statistics` 的补充。

<!--en:88cd4628-->
- [Pattern Recognition and Machine Learning — Bishop](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/)：涵盖指数族、混合模型与 EM 算法（:numref:`sec_mdl-latent-em-elbo`），以及 :numref:`sec_mdl-bayesian-computation` 中的 Laplace 与变分近似；微软研究院提供免费 PDF。

<!--en:6e73de1a-->
- [Probabilistic Machine Learning: An Introduction — Murphy](https://probml.github.io/pml-book/book1.html)：从概率论与决策论角度展开机器学习，包含 MAP 估计（:numref:`sec_mdl-maximum_likelihood`）与生成式分类器（:numref:`sec_mdl-naive_bayes`），提供免费书稿与可运行笔记本。

<!--en:e2cdd7ce-->
- [Information Theory, Inference, and Learning Algorithms — MacKay](https://www.inference.org.uk/itila/book.html)：将统计推断与信息论融为一体；其中关于 Laplace 方法、蒙特卡洛 方法与变分推断的章节与 :numref:`sec_mdl-bayesian-computation` 相呼应。

<!--en:f053e7e6-->
- [Bayesian Data Analysis — Gelman et al.](https://sites.stat.columbia.edu/gelman/book/)：系统讲授先验、后验、马尔可夫链 蒙特卡洛 及其诊断，以及实用贝叶斯工作流，对应 :numref:`sec_mdl-bayesian-computation`；第 3 版提供免费 PDF。

<!--en:69719ecd-->
- [High-Dimensional Probability — Vershynin](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html)：深入展开集中不等式、次高斯变量与高维几何，延伸了 :numref:`sec_mdl-concentration-generalization` 的内容。

<!--en:62bd0c45-->
- [Understanding Machine Learning: From Theory to Algorithms — Shalev-Shwartz & Ben-David](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/)：系统推导一致收敛、Rademacher 复杂度与间隔界，对应 :numref:`sec_mdl-generalization-bounds`；作者提供免费 PDF。

<!--en:51311a3d-->
**课程与视频讲座**

<!--en:92bc4104-->
- [Statistics 110: Probability — Harvard (Blitzstein)](https://stat110.hsites.harvard.edu/)：提供配套视频讲座、习题集以及 250 余道附解答的练习题，对应 :numref:`sec_mdl-random_variables` 与 :numref:`sec_mdl-distributions`。

<!--en:7a737a10-->
- [Stat 110 lecture videos — YouTube](https://stat110.hsites.harvard.edu/youtube)：包含关于概率、分布与条件分布的完整视频讲座系列。

<!--en:613e8301-->
**教程与讲义**

<!--en:ea2da4c6-->
- [Probability Theory Review — Stanford CS229 (Maleki & Do)](https://cs229.stanford.edu/section/cs229-prob.pdf)：面向机器学习回顾随机变量、期望、方差、高斯分布与多元概率，可作为 :numref:`sec_mdl-random_variables` 的简明伴读材料。

<!--en:30918443-->
[讨论](https://d2l.discourse.group/t/36864)
