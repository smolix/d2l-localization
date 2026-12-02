<!--en:42325983-->
# 概率与统计学习

<!--en:cb182177-->
在全书正文中，我们用平方误差训练回归模型、用交叉熵训练分类器（:numref:`sec_linear_regression`、:numref:`sec_softmax`），在有限测试集上报告准确率，并通过比较验证分数挑选模型（:numref:`sec_generalization_basics`）。这些步骤中的每一步，本质上都是从有限样本中做出推断。试想一枚硬币在 $13$ 次抛掷中出现 $9$ 次正面：它的经验偏置是 $9/13 \approx 0.69$，但一枚均匀硬币出现至少九次正面的概率仍超过八分之一。测试集上的准确率无非就是对每个测试样本抛一次这样的硬币；本章将建立相应的数学理论，说明有限样本在何时能够支撑可靠的结论，又在何时会误导我们。

<!--en:529dfcd4-->
理清样本不确定性依赖四个截然不同的概念：*分布*描述结果如何变化；*估计量*将样本映射为一个数值，它在假想重复抽样下的离散程度不同于以眼前单个样本为条件的*后验*；而*泛化界*则用来认证有限样本上的低误差何时能够保证新数据上的低误差。

<!--en:1003eeff-->
我们依次展开这四个概念。首先，我们建立连续密度（:numref:`sec_mdl-random_variables`）、联合分布与 Jacobian 变换（:numref:`sec_mdl-joint-distributions`）、常见命名分布（:numref:`sec_mdl-distributions`），以及它们在指数族中的统一框架（:numref:`sec_mdl-exponential-family`）——这一框架解释了为何线性回归、逻辑回归和 softmax 回归都共享“预测减观测”的梯度形式。接着，:numref:`sec_mdl-statistics` 发展误差棒、假设检验、置信区间与自助法，而 :numref:`sec_mdl-maximum_likelihood` 从最大似然推导出我们的训练损失，并将参数方差与 Fisher 曲率联系起来。隐变量引出了证据下界与期望最大化算法（:numref:`sec_mdl-latent-em-elbo`），随后 :numref:`sec_mdl-bayesian-computation` 介绍当后验没有闭式解时的 Laplace 近似、蒙特卡洛方法、马尔可夫链蒙特卡洛与变分近似。最后，:numref:`sec_mdl-concentration-generalization` 证明有限样本尾部界与高维球壳集中现象，:numref:`sec_mdl-generalization-bounds` 将其推广到模型选择之后的一致收敛（:numref:`chap_classification_generalization`），而 :numref:`sec_mdl-naive_bayes` 则将分布、平滑与校准付诸图像分类实践。

<!--en:97b2c763-->
熟悉 :numref:`sec_prob` 的读者可以略读开头关于矩的代数运算，而 :numref:`sec_mdl-bayesian-computation` 与 :numref:`sec_mdl-naive_bayes` 在初次阅读时也可以跳过，不会影响后续依赖。完整的熵与散度理论将在 :numref:`chap_mdl-information-theory` 中继续展开，而测度论、时间序列和非参数扩展的综述则见 :numref:`sec_mdl-probability-statistics-further-reading`。

<!--en:cc62f985-->
概率与统计学习：不确定性下的推断基础<br>**密度与 Jacobian · 指数族 · 估计与检验 · MLE 与 ELBO · 贝叶斯计算 · 集中不等式与泛化**

<!--en:08c18ba1-->
::: {.slide title="为何深度学习需要统计学基础"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:8d7c7f89-->
- **贯穿全章的硬币例子（$13$ 次抛掷 $9$ 次正面）**：$\hat{\theta} = 9/13 \approx 0.692$，但均匀硬币（$\theta = 0.5$）出现 $\ge 9$ 次正面的概率高达 $13.3\%$——这与有限留出测试集上的准确率如出一辙。

<!--en:94bc2259-->
- **正向推理与逆向推理**：*概率论*（§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}）从已知模型映射到结果频率；*统计学*（§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation}）从有限数据反推估计量、误差棒与后验分布。

<!--en:f4b9d48f-->
- **选择后保证（§{sec_mdl-concentration-generalization}–§{num:sec_mdl-generalization-bounds}）**：在多轮验证中挑选最优模型本质上是变相的多重检验，需要一致收敛界来提供保证。

<!--en:2246f51c-->
::: {.slide title="概率学习的四大支柱"}

<!--en:00be04d1-->
[章节结构]{.kicker}

<!--en:499c9244-->
- **1. 分布与统一形式（§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}）**：密度、Jacobian、命名分布，以及指数族 $h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})}$。

<!--en:ab9f460e-->
- **2. 估计、检验与似然（§{sec_mdl-statistics}–§{num:sec_mdl-maximum_likelihood}）**：偏差–方差权衡、$p$ 值、置信区间、作为 KL 投影的 MLE，以及 Fisher 信息。

<!--en:f71e27f4-->
- **3. 隐变量模型与后验（§{sec_mdl-latent-em-elbo}–§{num:sec_mdl-bayesian-computation}）**：边缘似然 $\log p(\mathbf{x})$、Jensen 不等式、ELBO、EM、Laplace 近似、VI 与 MCMC。

<!--en:374da574-->
- **4. 集中不等式与泛化（§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes}）**：Chernoff/Hoeffding 界、高 $d$ 维球壳几何、Rademacher 复杂度与朴素贝叶斯。

<!--en:4311b0a9-->
::: {.slide title="路线图：从分布到后验（§{sec_mdl-random_variables}–§{num:sec_mdl-bayesian-computation}）"}

<!--en:d623abd2-->
[分节指南（上）]{.kicker}

<!--en:e65eaf49-->
- **§{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions}（连续微积分）**：$F'(x) = p(x)$、逆变换采样 $X = F^{-1}(U)$、全方差公式（Eve 法则）与 Jacobian 体积缩放 $|\det J_g|^{-1}$。

<!--en:3b5ddc86-->
- **§{sec_mdl-distributions}–§{num:sec_mdl-exponential-family}（分布目录与指数族）**：二项到 Poisson 极限与 CLT、基于 Schur 补的高斯条件分布、累积量导数 $\nabla A = \mathbb{E}[T]$ 与共轭更新。

<!--en:baaec0ef-->
- **§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation}（推断与隐变量）**：$\mathrm{MSE} = \mathrm{Bias}^2 + \mathrm{Var}$、配对检验、自助法、Fisher 曲率 $nI(\theta)$、基于 ELBO 的 EM，以及 MCMC/VI 后验近似。

<!--en:a3fcca6b-->
::: {.slide title="路线图：保证与综合实践（§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes}）"}

<!--en:1bfcc6b1-->
[分节指南（下）]{.kicker}

<!--en:f75f0a61-->
- **§{sec_mdl-concentration-generalization} 集中不等式**：借助 Chernoff/Hoeffding 将 Chebyshev 的 $1/(n\varepsilon^2)$ 界升级为指数衰减 $\exp(-2n\varepsilon^2)$，并证明高 $d$ 维高斯分布为何集中在半径为 $\sqrt{d}$ 的薄球壳上。

<!--en:0a4c09c1-->
- **§{sec_mdl-generalization-bounds} 泛化界**：利用并集界、Rademacher 复杂度与良性过拟合，界定模型搜索下的最坏情况泛化误差 $\sup_{h \in \mathcal{H}} |R(h) - \hat{R}_n(h)|$。

<!--en:72e02ec4-->
- **§{sec_mdl-naive_bayes} 朴素贝叶斯分类器**：将类别/Bernoulli 似然与 Laplace 加一平滑结合，构建端到端的生成式图像分类器。

<!--en:c8eafc5f-->
::: {.slide title="如何阅读第 §{num:chap_mdl-probability-statistics} 章"}

<!--en:123f19cf-->
[学习指南]{.kicker}

<!--en:988773de-->
- **核心理论主干**：按顺序阅读 **§{sec_mdl-random_variables}–§{num:sec_mdl-maximum_likelihood}**，理解连续密度与指数族如何统一正文中的所有监督学习损失函数和统计误差棒。

<!--en:6ec8a3b2-->
- **快速通道**：如果你已经熟悉 §{sec_prob}（离散概率基础），可以略读 §{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions} 中的基础矩代数，重点关注逆变换采样、Eve 法则、Jacobian 行列式和高斯条件分布。

<!--en:9024af89-->
- **模块化进阶主题**：**§{sec_mdl-bayesian-computation}（贝叶斯计算）** 与 **§{sec_mdl-naive_bayes}（朴素贝叶斯）** 相互独立，初读时可跳过而不影响后续内容。

<!--en:d64cd66b-->
- **与其他数学章节的联系**：线性代数谱与正定性来自 **第 §{num:chap_mdl-linear-algebra} 章**，多元 Jacobian 与凸性来自 **第 §{num:chap_mdl-calculus}–§{num:chap_mdl-optimization} 章**，完整的熵与 KL 理论则在 **第 §{num:chap_mdl-information-theory} 章** 继续展开。

<!--en:c9e005f9-->
**下一节（§{sec_mdl-random_variables} 随机变量）**：为何连续结果的单点概率为零，密度与 CDF 如何通过 $F'(x) = p(x)$ 联系起来，以及重尾分布为何会破坏样本均值。
