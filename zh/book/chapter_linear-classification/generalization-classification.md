<!--en:fed8961a-->
# 分类中的泛化

<!--en:903e50a8-->
我们的 Fashion-MNIST 分类器在 $10{,}000$ 张验证图像上取得了约 $83\%$ 的准确率。这个数字在多大程度上能保证模型在未来服饰上的表现？横亘在前的有两个根本障碍：

<!--en:1f7578d1-->
1. **有限样本不确定性与测试集复用**：哪怕是全新的 $n = 10{,}000$ 张测试图像，也只是有限随机样本；更糟的是，在实际开发中我们会在比较模型和调节超参数时反复查阅同一份评估划分。

<!--en:7875c791-->
2. **死记硬背与真正学习**：在每张训练图像各不相同的高维空间里，查表记忆器能取得 $100\%$ 的训练准确率，却对每张新图像随机乱猜。为什么*线性*分类器的低训练误差能保证低总体误差，而记忆器的零训练误差什么也保证不了？

<!--en:81b11a8a-->
:numref:`sec_generalization_basics` 针对回归定性地介绍了过拟合与验证集划分，本节则针对分类定量地刻画泛化：我们为大小为 $n$ 的测试集推导精确与渐近置信区间，量化测试集复用下的选择偏差与自适应过拟合如何虚高分数，并引入统计学习理论中的 *Vapnik–Chervonenkis（VC）维*（VC dimension）与*一致收敛*（uniform convergence）。

<!--en:a222c2a2-->
## 测试集

<!--en:d30250f2-->
### 经验误差与总体误差

<!--en:9610918a-->
在从总体分布 $P(X, Y)$ 中独立同分布地抽取独立测试集 $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$ *之前*，先固定单个分类器 $f$。它在 $\mathcal{D}$ 上的*经验误差*（empirical error）与真实*总体误差*（population error）分别为

<!--en:b4bbb134-->
由于 $f$ 事先固定，每个错误指示变量 $\mathbf{1}(f(\mathbf{x}^{(i)}) \neq y^{(i)})$ 都是独立的 $\mathrm{Bernoulli}(\epsilon(f))$ 伯努利试验，均值为 $\epsilon(f)$，方差为 $\epsilon(f)(1 - \epsilon(f)) \leq 1/4$。因此，测试误差 $\epsilon_{\mathcal{D}}(f)$ 是无偏估计量（$\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$），其标准误为

<!--en:7c00662d-->
对于 Fashion-MNIST 分类器（$\epsilon(f) \approx 0.17$）在 $n = 10{,}000$ 张测试图像上的结果，标准误为 $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.0038$（$0.38$ 个百分点）。注意这一 $1/\sqrt{n}$ 缩放定律：要将测量不确定度减半，所需的测试样本量是原来的*四倍*。

<!--en:160e6ce3-->
### 置信区间与霍夫丁不等式

<!--en:1e53d7f2-->
要将标准误转化为 $95\%$ 置信区间 $\epsilon_{\mathcal{D}}(f) \pm r$，我们有两种工具：

<!--en:a91d8c3b-->
1. **渐近正态区间（中心极限定理）**：当 $n$ 较大时，$\epsilon_{\mathcal{D}}(f)$ 近似服从正态分布，以约 $\approx 0.95$ 的概率落在 $\epsilon(f)$ 的 $1.96$ 个标准误之内：
   $$P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \leq 1.96\sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}}\right) \approx 0.95.$$
   在 $\epsilon \approx 0.17$、$n = 10{,}000$ 时，$95\%$ 正态区间半径为 $1.96 \times 0.0038 \approx 0.007$（$\pm 0.7$ 个百分点）；在最坏情况（$\epsilon = 1/2$）下，要保证 $95\%$ 区间半径 $\leq 0.01$，需要 $n \geq (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ 个样本。这正好解释了为什么 MNIST、Fashion-MNIST 和 CIFAR-10 都采用 $10{,}000$ 个测试样本：它们能把准确率锁定在约 1 个百分点之内。

<!--en:2a25c91b-->
2. **有限样本霍夫丁区间**：当 $\epsilon(f)$ 非常接近 $0$ 时，小测试集可能恰好观测不到任何错误，导致代入式正态区间半径坍缩为 $0$，从而严重欠覆盖。*霍夫丁不等式*（Hoeffding's inequality）:cite:`Hoeffding.1963` 仅利用每次误差落在 $[0, 1]$ 这一事实，给出对任意 $n$ 和任意分布都成立的精确界（见 :numref:`sec_mdl-concentration-generalization`）：
   $$
   P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \geq t\right) \leq 2\exp\left(-2nt^2\right).
   $$
   :eqlabel:`eq_generalization-classification-hoeffding`
   令右边等于 $\delta = 0.05$，得到 $95\%$ 霍夫丁半径 $r = \sqrt{\log(2/\delta)/(2n)}$（要满足 $r \leq 0.01$ 需要 $n \geq \log(40)/(2 \times 0.01^2) \approx 18{,}445$ 个样本，约为正态近似所需样本量的两倍：两者都假设最坏情况方差 $1/4$，但霍夫丁的指数尾界对任意 $n$ 都成立，因此比精确正态分位数更松）。

<!--en:24b3b403-->
下面我们对两个分类器（一个 $\epsilon = 0.17$，另一个 $\epsilon = 0.01$）在大小 $n \in [100, 10{,}000]$ 上各模拟 $10{,}000$ 个独立测试集，并绘制两种 $95\%$ 置信区间的经验覆盖率：

<!--en:67475f41-->
当 $\epsilon = 0.17$ 时，代入式正态区间在每个 $n$ 上都保持接近 $95\%$ 的覆盖率；当 $\epsilon = 0.01$ 且 $n$ 较小时，一旦出现零错误测试集，正态区间的覆盖率就会跌至 $\sim 63\%$，而保守的霍夫丁区间处处超过 $95\%$。

<!--en:1494224d-->
## 测试集复用

<!--en:dfe8084b-->
### 从多个分类器中择优

<!--en:ac3fb4b5-->
如果在*同一个*测试集 $\mathcal{D}$ 上评估 $k$ 个固定的候选分类器 $f_1, \ldots, f_k$ 并报告优胜者，会发生什么？即使所有 $k$ 个候选都在抽取 $\mathcal{D}$ 之前就已固定，挑出最高分依然相当于挑拣在 $\mathcal{D}$ 上运气最好的那个模型。将*并集界*（union bound，即 $k$ 个坏事件中至少发生一个的概率至多等于各自概率之和）应用于 :eqref:`eq_generalization-classification-hoeffding`，可得

<!--en:16125953-->
令右边等于 $\delta$ 可见，要使全部 $k$ 个模型同时达到 $1 - \delta$ 置信水平，置信半径会展宽到 $\sqrt{\log(2k/\delta)/(2n)}$。注意这种 $\sqrt{\log k}$ 增长相对温和：比较 $k = 1{,}000$ 个固定模型只会按对数因子扩大半径。但即便如此，在 $n = 1{,}000$ 个抛硬币测试标签上用 $k = 10{,}000$ 个纯随机抛硬币猜测器（每一个的真实准确率都是 $0.50$）打分时，运气最好的那个猜测器的测试准确率仍会沿 $0.5 + \sqrt{\log(k)/(2n)}$ 稳步攀升至 $\sim 0.56$：

<!--en:80071a3e-->
### 自适应过拟合

<!--en:cd305990-->
当新候选模型根据先前测试分数*自适应地*选出时，选择偏差会变得危险得多 :cite:`Dwork.Feldman.Hardt.ea.2015`。一旦测试集反馈参与指导模型设计，分类器就不再独立于 $\mathcal{D}$，并集界 :eqref:`eq_generalization-classification-union` 彻底失效。仿照 :citet:`Blum.Hardt.2015`，我们仅取上面前 $1{,}000$ 个随机抛硬币猜测器，挑出在测试集上恰好高于 $0.50$ 的那些，并对每个测试样本取它们的多数投票，看看会发生什么：

<!--en:b29a84a8-->
从未见过任何单个测试标签，仅凭 $1{,}000$ 次标量准确率查询，纯抛硬币猜测器的多数投票就将测试准确率拉升到 $\sim 70\%$，而在任何新数据上的总体准确率依然只有 $50\%$。（事实上，$O(n)$ 次查询就能重构出全部测试标签；见练习 :exref:`ex_generalization-classification-leaking-test-set`。）正因如此，超参数调优和架构探索必须在验证集上进行（见练习 :exref:`ex_generalization-classification-validation-split`），把测试集留给一次性的最终评估。

<!--en:a894358c-->
十年的反复复用对标准基准造成了多大破坏？当 :citet:`Recht.Roelofs.Schmidt.ea.2019` 为 CIFAR-10 和 ImageNet 收集全新测试集时，准确率下降了 $3$ 到 $15$ 个百分点，但各模型的排序几乎没有变化。上述最坏情形虽然可能发生，日常模型开发对这些测试集的过拟合程度远低于理论上限；准确率下降本身更应归因于数据分布的细微变化，这正是 :numref:`sec_environment-and-distribution-shift` 的主题。

<!--en:ac5d0d9e-->
## 统计学习理论

<!--en:f8c39c74-->
### 一致收敛

<!--en:10f0f195-->
我们如何在*先验上*保证：在大小为 $n$ 的训练集 $\mathcal{S}$ 上从假设类 $\mathcal{F}$ 中最小化训练误差 $\epsilon_{\mathcal{S}}(f)$ 选出的分类器 $f_{\mathcal{S}}$ 能够泛化到总体？由于学习器是在查看 $\mathcal{S}$ 之后才选定 $f_{\mathcal{S}} \in \mathcal{F}$ 的，我们需要训练误差*同时对所有 $f \in \mathcal{F}$* 都接近总体误差（即*一致收敛*）。若 $\mathcal{F}$ 有限（$|\mathcal{F}| < \infty$），对 $\mathcal{S}$ 上全部 $k = |\mathcal{F}|$ 个假设应用并集界 :eqref:`eq_generalization-classification-union`，即可得至少以 $1 - \delta$ 的概率满足

<!--en:6fc7ac3c-->
### VC 维与 VC 界

<!--en:c98e15eb-->
对于连续参数族，例如 $\mathbb{R}^d$ 上的线性半空间 $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$，有 $|\mathcal{F}| = \infty$，从而 :eqref:`eq_generalization-classification-finite` 退化为平庸界。但 :citet:`Vapnik.Chervonenkis.1971` 指出，在任意 $n$ 个有限点上，只要两个分类器给出完全相同的二元 $\pm 1$ 标注，它们在 $\mathcal{S}$ 上就无法区分。如果 $\mathcal{F}$ 中的函数能够实现 $m$ 个点的全部 $2^m$ 种二元标注，我们就称 $\mathcal{F}$ *打散*（shatter）这 $m$ 个点。*Vapnik–Chervonenkis（VC）维* $v = \mathrm{VC}(\mathcal{F})$ 定义为 $\mathcal{F}$ 能够打散的最大点集大小：

<!--en:05281bbc-->
- **平面（$\mathbb{R}^2$）中直线的 VC 维为 $3$**（:numref:`fig_mdl-clf-shattering`）：任意三个不共线的点都可用直线以全部 $2^3 = 8$ 种方式打散，而 $\mathbb{R}^2$ 中没有任何四个点能被打散（分开凸四边形的对角顶点需要穿过对角线，而包含三角形三个顶点的半平面必然包含三角形内部的任意一点）。

<!--en:1e20371c-->
- **$\mathbb{R}^d$ 中线性半空间的 VC 维为 $d + 1$**（见练习 :exref:`ex_generalization-classification-linear-vc`）：它们可以打散原点与 $d$ 个标准基向量，而由 Radon 定理，$\mathbb{R}^d$ 中任意 $d + 2$ 个点都无法被打散。

<!--en:92f4365d-->
- **无约束查表记忆器的 $v = \infty$**：它们能打散任意有限个互异点组成的集合。

<!--en:0afc182b-->
![$\mathbb{R}^2$ 中的直线可打散三个不共线点（左，全部 $2^3 = 8$ 种标注），但无法打散任意四个点（中与右）。](../img/mdl-clf-shattering.svg)

<!--en:28f11a0e-->
由 *Sauer 引理*（Sauer's lemma），一旦 $n \geq v$，VC 维为 $v$ 的假设类在 $n$ 个点上能诱导出的不同标注数仅按多项式增长——至多为 $(en/v)^v$ 而非 $2^n$。在这些标注上使用对称化并集界（:numref:`sec_mdl-generalization-bounds`），就得到 *VC 界*（VC bound）：存在绝对常数 $c$，对训练抽样 $\mathcal{S}$ 至少以 $1 - \delta$ 的概率满足

<!--en:f34cb051-->
这一定理解答了开篇的概念困惑：因为 $\mathbb{R}^d$ 中的线性分类器具有有限 VC 维 $v = d + 1$，当 $n \gg d$ 时压低训练误差即可对*任意*分布 $P$ 保证较低的总体误差；而 VC 维无穷大的记忆器没有任何此类保证。与此同时，由于最坏情况一致收敛界即使面对对抗分布也必须成立，:eqref:`eq_generalization-classification-vc` 在自然图像上数值偏松（对单个一对多半空间，乘以常数 $c$ 之前就有 $\sqrt{785 / 60{,}000} \approx 0.11$，十个类别合起来的容量更大，而 Fashion-MNIST 上实测训练–测试差距只有 $0.01$），对能够记住随机标签的过参数化深度神经网络更会退化为平庸界（$v \geq n$）:cite:`zhang2021understanding`。我们将在 :numref:`sec_generalization_deep` 回到这一难题，同时继续依靠留出测试集做精确的经验测量。

<!--en:30ac03ff-->
## 小结

<!--en:21da077a-->
在未动过的 $n$ 个测试样本上，固定分类器的经验误差 $\epsilon_{\mathcal{D}}(f)$ 的标准误为 $\sqrt{\epsilon(1-\epsilon)/n} \leq 0.5/\sqrt{n}$，因此在 $95\%$ 置信度下将准确率锁定在 1 个百分点内，正态近似需约 $10{,}000$ 个测试样本，霍夫丁有限样本界需约 $18{,}500$ 个。复用同一测试集从 $k$ 个固定模型中择优只会使不确定度按 $\sqrt{\log(2k/\delta)/(2n)}$ 缓慢展宽，而受历史测试分数指导的自适应设计用少得多的查询就能过拟合测试集。为了仅凭训练误差界定泛化，统计学习理论用 VC 维 $v$（假设类能打散的最大点集大小，对 $\mathbb{R}^d$ 中线性半空间有 $v = d + 1$）衡量假设类容量，得出一致的 $O(\sqrt{v/n})$ 泛化界，解释了为何线性模型无法死记大数据集，但对过参数化深度网络仍为平庸界。

<!--en:2294243a-->
## 练习

<!--en:81b67333-->
1. **两个模型，一个测试集**。一篇论文报告模型 A 和模型 B 在 10,000 张图像的测试集上分别达到 91.2% 和 91.6% 的准确率。
    1. 计算两个准确率各自的标准误以及正态近似的 95% 区间半径。如果这两个模型是在两个同样大小的独立测试集上评估的，这 0.4 个百分点的差距有意义吗？
    1. 实际上两个模型是在同一批 10,000 张图像上评估的。解释为什么问题现在转为考察两个模型预测不一致的那些图像，并说明如果论文报告了每张测试图像上哪些模型答对，你会如何做出判断。
    1. 需要多大的测试集，才能使两个独立评估模型之间 0.4 个百分点的差距超出半径范围？

<!--en:92a83d64-->
1. **测试集上零错误**。一个分类器在包含 $n$ 个样本的测试集上没有犯任何错误。
    1. 写出用 $\epsilon_\mathcal{D}(f)$ 替代 $\epsilon(f)$ 的正态近似给出的区间，以及霍夫丁区间。
    1. 证明总体误差为 $\epsilon$ 的分类器在 $n$ 个独立测试样本上零错误的概率为 $(1 - \epsilon)^n \leq e^{-n\epsilon}$。由此推知，若 $\epsilon \geq 3/n$，出现零错误测试集的概率低于 0.05（即“三倍法则”）。
    1. 对 $n = 100$ 和 $n = 10{,}000$ 比较 $3/n$ 与霍夫丁半径，并解释两者差异。

<!--en:004bc261-->
1. **泄露测试集**。他人持有包含 $n$ 个二元标签样本的测试集 $\mathcal{D}$，并且只公开输入。你可以提交任意模型 $f$（不限制模型类），但只会收到它的测试误差 $\epsilon_\mathcal{D}(f)$。
    1. 给出一种恢复全部测试标签的策略（从而无论总体误差如何都能得到测试误差为 $0$ 的模型），并统计所需的提交次数。
    1. 每次返回的 $\epsilon_\mathcal{D}(f)$ 只能取 $n+1$ 个值之一。据此给出任何策略区分全部 $2^n$ 种标注所需提交次数的下界。
   :exlabel:`ex_generalization-classification-leaking-test-set`

<!--en:a64688b0-->
1. [code] **为 Fashion-MNIST 划分验证集**。本章此前在 10,000 张测试图像上选择模型。改从 60,000 张训练图像中留出 10,000 张作为验证集，在其余 50,000 张上训练 softmax 回归。
    1. 按验证集准确率从 $\{0.01, 0.03, 0.1, 0.3, 1\}$ 中选择学习率。
    1. 在测试图像上一次性评估所选模型，并比较其测试准确率与验证准确率。两者的差是否在 10,000 个样本对应的 95% 区间半径之内？
    1. 解释为什么选定模型后只测一次的测试准确率是该模型的无偏估计，而最佳验证准确率不是。
   :exlabel:`ex_generalization-classification-validation-split`

<!--en:e5b9e697-->
1. **线性分类器的 VC 维**。● 考虑 $\mathbb{R}^d$ 上的线性分类器 $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top \mathbf{x} + b)$。
    1. 证明它们能打散 $d+1$ 个点 $\mathbf{0}, \mathbf{e}_1, \ldots, \mathbf{e}_d$。给定任意标签 $y_0, y_1, \ldots, y_d \in \{\pm 1\}$，构造产生这些标签的 $b$ 和 $\mathbf{w}$。提示：$f(\mathbf{0})$ 仅取决于 $b$，可先选定 $b$。
    1. 设 $\mathbf{x}_1, \ldots, \mathbf{x}_{d+2} \in \mathbb{R}^d$。证明在每个 $\mathbf{x}_i$ 末尾附加 1 得到的 $d + 2$ 个向量 $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$ 线性相关，因而存在不全为零的 $a_i$ 使得 $\sum_i a_i [\mathbf{x}_i, 1] = \mathbf{0}$。记 $I$ 为满足 $a_i > 0$ 的下标集，$J$ 为满足 $a_i < 0$ 的下标集。证明两者均非空，且不存在任何线性分类器能将 $I$ 中的点标为 $+1$、将 $J$ 中的点标为 $-1$。提示：用两种方式计算 $\sum_i a_i (\mathbf{w}^\top \mathbf{x}_i + b)$。
    1. 由此得出结论：VC 维为 $d + 1$，并证明 $\{\mathbf{x}_i : i \in I\}$ 与 $\{\mathbf{x}_j : j \in J\}$ 的凸包相交。
   :exlabel:`ex_generalization-classification-linear-vc`

<!--en:c95a590c-->
1. **多项式的 VC 维**。设 $p$ 是 $x \in \mathbb{R}$ 上次数至多为五的多项式，分类器类 $f(x) = \operatorname{sign}(p(x))$ 的 VC 维是多少？当 $\mathbf{x} \in \mathbb{R}^d$ 时又是多少？提示：这类分类器本质上是 $\mathbf{x}$ 的各单项式上的线性分类器。再说明 VC 界对 Fashion-MNIST 上五次多项式分类器的训练误差做出了怎样的预测，以及为何没有人去训练它。

<!--en:a5698e8c-->
[讨论](https://d2l.discourse.group/t/6829)

<!--en:f9b96ebe-->
分类中的泛化：误差棒、测试集复用与 VC 理论<br>**经验误差与总体误差 · 中心极限定理与霍夫丁区间 · 并集界 · 自适应过拟合 · 打散与 VC 维**

<!--en:f58e5766-->
::: {.slide title="实测准确率与真实准确率之间的两大障碍"}

<!--en:cf19954c-->
[为何泛化需要定量理论]{.kicker}

<!--en:855e2278-->
Fashion-MNIST 分类器在 $10{,}000$ 张验证图上得 $\sim 83\%$、在 $60{,}000$ 张训练图上得 $\sim 84\%$。这两个数字对未来服饰有多可信？

<!--en:526f9544-->
- **有限样本不确定性与测试集复用**：即使未动过的 $n = 10{,}000$ 测试集也有统计误差棒，反复查询选模型更会侵蚀保证。

<!--en:c9bc5577-->
- **死记硬背与学习**：查表记忆器训练准确率 $100\%$（误差 $0\%$），新图上却随机乱猜。为何低训练误差能保证*线性*模型，却保证不了记忆器？

<!--en:139e5e2a-->
::: {.slide title="固定分类器的经验误差与总体误差"}

<!--en:41523816-->
[作为二项均值的测试误差]{.kicker}

<!--en:4b317773-->
在独立同分布抽取测试集 $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim P(X, Y)$ **之前**固定单个分类器 $f$：

<!--en:b8b8637e-->
- **无偏伯努利均值**：每个指示变量是独立 $\mathrm{Bernoulli}(\epsilon(f))$ 试验，$\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$，标准误为：
  $$\mathrm{SE}\big(\epsilon_{\mathcal{D}}(f)\big) = \sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}} \le \frac{0.5}{\sqrt{n}}$$

<!--en:f2557567-->
- **基准**（$\epsilon \approx 0.17, n = 10\text{k}$）：$\mathrm{SE} \approx 0.38\%$；将标准误减半需 $4\times$ 测试数据。

<!--en:86d1d0d4-->
::: {.slide title="由中心极限定理得渐近 95% 置信区间"}

<!--en:63957883-->
[n = 10,000 个测试样本的测量精度]{.kicker}

<!--en:d2ce999e-->
由中心极限定理，$\epsilon_{\mathcal{D}}(f)$ 以约 $\approx 0.95$ 概率落在 $\epsilon(f)$ 的 $1.96$ 个标准误内：

<!--en:a729746a-->
- **Fashion-MNIST 半径**（$\epsilon = 0.17, n = 10\text{k}$）：$r_{\text{normal}} = 1.96 \times 0.0038 \approx \pm 0.7\%$。

<!--en:952fbd7f-->
- **理解 $n = 10{,}000$**：最坏情况（$\epsilon = 1/2$）下半径 $\le \pm 1\%$ 需 $n \ge (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ 张测试图，因此 MNIST、Fashion-MNIST、CIFAR-10 的 $10{,}000$ 张测试集将准确率锁定在约 1 个百分点内。

<!--en:6a035b84-->
::: {.slide title="通过霍夫丁不等式获得有限样本保证"}

<!--en:65acd850-->
[免分布集中不等式]{.kicker}

<!--en:b0400748-->
小测试集上 $\epsilon_{\mathcal{D}}(f) = 0$ 时，代入式正态半径坍缩为 $0$。**霍夫丁不等式**对任意 $n$ 和 $\epsilon(f) \in [0, 1]$ 给出精确有限样本界：

<!--en:18299ba2-->
- **精确 $(1 - \delta)$ 置信半径**：
  $$r_{\text{Hoeffding}} = \sqrt{\frac{\log(2/\delta)}{2n}}$$

<!--en:fe60825b-->
- **有限样本保证的代价**：$95\%$ 置信（$\delta = 0.05$）且 $r \le 0.01$ 时，霍夫丁需 $n \ge 18{,}445$（正态样本量 $9{,}604$ 的 $\approx 2\times$；两者均取方差 $1/4$，但指数尾界比正态分位数更松）。

<!--en:0ba3bbef-->
::: {.slide title="经验覆盖率：正态区间与霍夫丁区间"}

<!--en:85cf3902-->
[不同测试集规模的蒙特卡罗模拟]{.kicker}

<!--en:9aa86c3a-->
对 $\epsilon = 0.17$ 和 $\epsilon = 0.01$ 在各规模 $n \in [100, 10{,}000]$ 模拟 $10{,}000$ 个独立测试集，比较实际 $95\%$ 区间覆盖率：

<!--en:40aea809-->
- **中等误差**（$\epsilon = 0.17$，蓝）：代入式正态区间（实线）在各 $n$ 上接近 $95\%$，霍夫丁（虚线）偏保守（超过 $99.9\%$）。

<!--en:9af34a50-->
- **近零误差**（$\epsilon = 0.01$，橙）：$n \le 200$ 时，$\sim 13\%\text{--}37\%$ 的测试集零错误（$\epsilon_{\mathcal{D}} = 0$），正态区间覆盖率跌至 $\sim 63\%$。

<!--en:52ec2579-->
- **霍夫丁处处成立**：始终高于 $0.95$ 虚线。

<!--en:8c575b0b-->
::: {.slide title="比较 k 个固定分类器：并集界"}

<!--en:0f8b499a-->
[共享测试集上的选择偏差]{.kicker}

<!--en:1db6ed10-->
在*同一*测试集 $\mathcal{D}$ 上评估 $k$ 个固定模型 $f_1, \ldots, f_k$，失效概率至多乘以 $k$（Boole **并集界**）：

<!--en:f3ceab64-->
令右边等于 $\delta$ 得同时置信半径：

<!--en:5c827fce-->
- **温和的 $\sqrt{\log k}$ 增长**：$n = 10{,}000, \delta = 0.05$ 时，半径从 $1.36\%$（$k = 1$）缓增至 $2.30\%$（$k = 10^3$）和 $2.96\%$（$k = 10^6$）。

<!--en:22651b46-->
::: {.slide title="选择偏差如何虚高 k 个抛硬币器的最佳成绩"}

<!--en:ad84eaa1-->
[挑拣运气最好的模型]{.kicker}

<!--en:14cadb7c-->
即使 $k$ 个模型在查看 $\mathcal{D}$ 前均已固定，报告 $\max_{1 \le j \le k} \text{acc}_{\mathcal{D}}(f_j)$ 仍是挑拣最幸运的一次：

<!--en:00596e8b-->
- **实验**（$n = 1{,}000$ 标签，$k = 10{,}000$ 随机猜测器）：每个分类器独立抛均匀硬币（真实准确率 $= 0.50$）。

<!--en:097e731a-->
- **对数虚高**：前 $k$ 个随机猜测器的最高测试分沿 $0.5 + \sqrt{\frac{\log k}{2n}}$ 稳步爬升，$k = 10{,}000$ 时达 **$\approx 0.56$**，却毫无真实信号。

<!--en:2cfadfe8-->
::: {.slide title="自适应过拟合打破并集界"}

<!--en:d3c98ad0-->
[用历史测试分指导新模型时]{.kicker}

<!--en:288dfc5c-->
当工程师用测试集反馈指导下一个模型设计（*自适应复用*）时，过拟合会打破 $\sqrt{\log k}$ 界：

<!--en:5c87aca6-->
- **$1{,}000$ 次查询从 $50\%$ 飙至 $\sim 70\%$**：对测试分 $> 0.50$ 的抛硬币器做多数投票，测试准确率达 **$\sim 70\%$**，新数据上仍为 $50\%$。

<!--en:e683c45c-->
- **三分集纪律**：在 `train` 上训练，在 `val` 上选择，仅触碰 `test` **一次**。

<!--en:31371f15-->
::: {.slide title="假设类上的一致收敛"}

<!--en:4f546895-->
[统计学习理论]{.kicker}

<!--en:d1b8d511-->
因训练所得 $f_{\mathcal{S}} \in \mathcal{F}$ 依赖训练集 $\mathcal{S}$，保证 $\epsilon(f_{\mathcal{S}})$ 需同时界定*所有* $f \in \mathcal{F}$ 的最坏差距（**一致收敛**）：

<!--en:2534a8c8-->
- **有限假设类**（$|\mathcal{F}| < \infty$）：对 $k = |\mathcal{F}|$ 用并集界，以 $\ge 1 - \delta$ 概率对所有 $f \in \mathcal{F}$ 有：
  $$\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + \sqrt{\frac{\log(2|\mathcal{F}|/\delta)}{2n}}$$

<!--en:411af2f0-->
::: {.slide title="从无限函数类到有限标注"}

<!--en:c0868215-->
[为何记忆器失效而线性模型能泛化]{.kicker}

<!--en:f0fc2a88-->
若 $|\mathcal{F}| = \infty$（如 $\mathbb{R}^d$ 上的连续线性半空间 $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$）怎么办？

<!--en:e164f8eb-->
- **$n$ 个点上的有限二分**：在任意 $n$ 个点 $\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}$ 上，至多有 $2^n$ 种二元 $\pm 1$ 标注（Vapnik & Chervonenkis, 1971）。

<!--en:769d64d2-->
- **打散与 VC 维**：若 $\mathcal{F}$ 能实现 $m$ 个点的全部 $2^m$ 种二元标注，则称其**打散**这 $m$ 个点；**VC 维** $v = \mathrm{VC}(\mathcal{F})$ 是 $\mathcal{F}$ 能打散的最大点数（无约束记忆器 $v = \infty$）。

<!--en:9d0a6625-->
::: {.slide title="平面上的打散：直线的 VC 维为 3"}

<!--en:0899425e-->
[VC 维的几何直觉]{.kicker}

<!--en:efcd8496-->
考虑 $\mathbb{R}^2$ 中的有向线性半平面 $f(\mathbf{x}) = \operatorname{sign}(w_1 x_1 + w_2 x_2 + b)$：

<!--en:96638d54-->
- **$\mathrm{VC} \ge 3$（左）**：$\mathbb{R}^2$ 中任意 $3$ 个不共线点都可用直线以全部 $2^3 = 8$ 种方式划分。

<!--en:96f2fe70-->
- **$\mathrm{VC} < 4$（中与右）**：$\mathbb{R}^2$ 中*没有任何* $4$ 点集能被打散。若 $4$ 点构成凸四边形（中），直线无法分离对角顶点（`+` 与 `-`）；若一点在另三点三角形内（右），含三顶点的半平面必含内点。因此 $\mathrm{VC} = 3$。

<!--en:3e944268-->
::: {.slide title="d 维空间线性分类器的 VC 维"}

<!--en:0e00b297-->
[超越盲目数参数量的容量度量]{.kicker}

<!--en:8dab4b63-->
在 $\mathbb{R}^d$ 中，线性半空间 $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ 的精确 VC 维为：

<!--en:27298152-->
- **下界**（$v \ge d + 1$）：原点 $\mathbf{0}$ 与 $d$ 个标准基向量 $\mathbf{e}_1, \ldots, \mathbf{e}_d$ 可被独立打散。

<!--en:f6458173-->
- **上界**（$v \le d + 1$，Radon 定理）：任意 $d + 2$ 个增广点 $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$ 线性相关，可分为两个凸包相交的子集，无法被超平面分离。

<!--en:60dfb2eb-->
- **VC 维 $\neq$ 参数量**：$f_\omega(x) = \operatorname{sign}(\sin(\omega x))$ 只有 $1$ 个参数，却有 $v = \infty$。

<!--en:40cd4c21-->
::: {.slide title="Sauer 引理与 VC 泛化界"}

<!--en:5b4a6d22-->
[二分数的多项式增长]{.kicker}

<!--en:88c0594a-->
为什么有限 VC 维 $v < \infty$ 能保证一致收敛？

<!--en:a0bc6be6-->
- **Sauer–Shelah 引理**：对 $n \ge v$，$\mathcal{F}$ 在*任意* $n$ 个点上诱导的不同二元标注数至多为 $\sum_{i=0}^v \binom{n}{i} \le (en/v)^v = O(n^v)$，而非 $2^n$。

<!--en:e05cb2f2-->
- **VC 泛化界**：以 $\ge 1 - \delta$ 概率，同时对**每个** $f \in \mathcal{F}$ 有：
  $$\epsilon(f) \;\le\; \epsilon_{\mathcal{S}}(f) + c\sqrt{\frac{v + \log(1/\delta)}{n}}$$

<!--en:0123cd33-->
::: {.slide title="VC 理论在深度学习中的优势与局限"}

<!--en:0d5e7de8-->
[免分布松界与留出集评估]{.kicker}

<!--en:4466992c-->
VC 界对 Fashion-MNIST 和深度网络分别说明了什么？

<!--en:0b9cc0d1-->
- **为何线性模型无法死记硬背**（$n \gg d$）：对单个半空间（$d = 784, v = 785, n = 60{,}000$），$\sqrt{v/n} \approx 0.114$ 在常数 $c$ 内对*任意*分布界定差距（实测差距更小，仅 $\sim 0.01$）。

<!--en:f1d76ac9-->
- **对深度网络退化为平庸界**：过参数化网络可拟合 $n$ 点的随机标签（$v \ge n, \sqrt{v/n} \ge 1$），因此深度学习的精确保证来自**训练后**未动过的留出测试集（$n = 10{,}000$ 时为 $\pm 0.7\%$）。

<!--en:9b37182e-->
::: {.slide title="概念自测：样本量、零误差与 VC 理论"}

<!--en:26a317d8-->
[概念自测]{.kicker}

<!--en:b86a3cbe-->
通过以下三题检验对测试集统计与 VC 理论的掌握：

<!--en:f5a9eb3d-->
1. **缩小置信半径**：在最坏情况（$\epsilon = 1/2$）下，正态近似与霍夫丁不等式分别需要多少测试样本 $n$，才能保证 $95\%$ 置信半径至多为 $\pm 0.5$ 个百分点（$t = 0.005$）？

<!--en:2c94a961-->
2. **零测试错误的“三倍法则”（练习 2）**：若分类器在 $n = 100$ 个测试样本上犯 **$0$ 次错误**，为何代入式正态区间 $0 \pm 0$ 具有误导性？总体误差 $\epsilon$ 满足什么条件时有 $(1 - \epsilon)^n \le e^{-n\epsilon} \le 0.05$？

<!--en:26cba7c6-->
3. **二次决策边界**：平面 $\mathbb{R}^2$ 上二次分类器 $f(\mathbf{x}) = \operatorname{sign}(w_0 + w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_1 x_2 + w_5 x_2^2)$ 的 VC 维是多少？

<!--en:dedf2694-->
**答案**：**(1)** 半径从 $0.01$ 减半至 $0.005$ 使 $n$ 乘以 $4$：正态近似需 $(1.96 \times 0.5 / 0.005)^2 = 38{,}416$ 个样本；霍夫丁需 $\log(40)/(2 \times 0.005^2) \approx 73{,}778$。**(2)** 观测到 $0$ 次错误时代入方差为零；解 $e^{-n\epsilon} \le 0.05$ $\iff$ $\epsilon \ge \frac{\log 20}{n} \approx \frac{3}{n}$ 得 **$[0,\; 3/n]$ 三倍法则**（$n = 100$ 时为 $[0, 3\%]$，比霍夫丁的 $O(1/\sqrt{n})$ 界 $\approx 13.6\%$ 更紧）。**(3)** 它是 $5$ 维增广特征映射 $\phi(x_1, x_2) = (x_1, x_2, x_1^2, x_1 x_2, x_2^2)$ 加偏置 $w_0$ 上的线性半空间，因此 $\mathrm{VC} = 5 + 1 = 6$。

<!--en:f546fe7a-->
::: {.slide title="小结：分类中的泛化保证"}

<!--en:27de615d-->
[本节小结]{.kicker}

<!--en:5db3ac71-->
| 情形 / 设定 | 误差界 / 半径（$95\%$ 置信度，$\delta = 0.05$） | 缩放定律与实践启示 |

<!--en:6139ddee-->
| **单个固定模型（正态 CLT）** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le 1.96\sqrt{\epsilon(1-\epsilon)/n} \le 0.98/\sqrt{n}$ | Fashion-MNIST 上 $\pm 0.7\%$（$n = 10\text{k}$）；最坏 $\pm 1\%$ 需 $n \ge 9{,}604$ |

<!--en:fdcdeefb-->
| **单个固定模型（霍夫丁）** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le \sqrt{\log(2/\delta)/(2n)}$ | 对所有 $n, \epsilon \in [0, 1]$ 精确；$\pm 1\%$ 需 $n \ge 18{,}445$（正态 $n$ 的 $\approx 2\times$） |

<!--en:0df281e3-->
| **$k$ 个固定模型取优（并集界）** | $\max_{1\le j\le k}\big|\epsilon_{\mathcal{D}}(f_j) - \epsilon(f_j)\big| \le \sqrt{\log(2k/\delta)/(2n)}$ | 仅按 $\sqrt{\log k}$ 缓增；$10\text{k}$ 个均匀抛硬币器最佳达 $\approx 0.56$ |

<!--en:a82b325a-->
| **自适应测试集复用** | 打破并集界（$O(n)$ 次查询即可过拟合） | $1\text{k}$ 个筛选猜测器多数投票达 $\sim 0.70$；仅在验证集调参 |

<!--en:45886bd1-->
| **有限假设类 $\mathcal{F}$** | $\sup_{f\in\mathcal{F}}\big|\epsilon_{\mathcal{S}}(f) - \epsilon(f)\big| \le \sqrt{\log(2|\mathcal{F}|/\delta)/(2n)}$ | 对所有 $f \in \mathcal{F}$（含训练所得 $f_{\mathcal{S}}$）一致收敛 |

<!--en:9308bae3-->
| **VC 维 $v = \mathrm{VC}(\mathcal{F})$** | $\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + c\sqrt{(v + \log(1/\delta))/n}$ | $\mathbb{R}^d$ 线性分类器 $v = d + 1$；记忆器 $v = \infty$；深度网络为平庸界 |
