<!--en:c8fb8f93-->
# 贝叶斯计算

<!--en:dd8b4548-->
在本书“基础”部分中，我们一直把每个模型训练到单个参数向量——要么通过最大似然，要么加上正则化项求后验峰值处的最大后验（MAP）估计。在 :numref:`sec_mdl-maximum_likelihood` 中我们更进一步，为该估计加上了误差棒。即便如此，我们的预测仍然只来自那一个参数向量，尽管还有许多其他参数向量几乎同样出色地解释了训练数据。这些合情合理的模型之间分歧有多大，当它们分歧时我们又该如何预测？

<!--en:a5eeb3dc-->
来看一个具体例子：对输入落在 $0$ 与 $4$ 之间的二十个带标签点拟合带截距与斜率的 逻辑回归。在远离训练数据的测试输入 $-3$ 处，拟合出的 MAP 直线赋予标签 $1$ 约千分之四的概率。然而，其他几乎同样贴合这二十个点的参数向量在该处的预测却相差好几个数量级。如果我们按每个向量在给定数据下的合理程度加权平均它们的预测，所得概率几乎大了五倍。而在训练数据内部的输入 $2$ 处，单向量预测与加权平均预测相差不到 $0.01$。对于欺诈警报或医疗诊断这类罕见事件，预测概率相差五倍足以改变我们做出的决策。

<!--en:f8a496ba-->
这一加权平均正是贝叶斯预测，而计算它的问题与 贝叶斯法则本身一样古老。后验分布需要除以证据——一个遍及所有参数向量、极少有闭式解的积分。1774 年，Laplace 绕开积分，用匹配比例后验峰值的高斯分布替代它。1953 年，Metropolis 及其同事展示了如何让随机游走按比例访问未知归一化常数分布的各个状态 :cite:`Metropolis.Rosenbluth.Rosenbluth.ea.1953`。到了 1990 年代，研究者还将积分问题转化为优化问题。一条统一技巧贯穿所有这些方法：我们可以对仅知到归一化常数的分布求平均，因为每种方法都只依赖密度之比，未知常数在比值中自动消去。

<!--en:dc8db4dd-->
本节依次提出四个问题来展开四种方法。第一，能否用匹配峰值的高斯分布近似后验？第二，能否从更简单的分布抽样并校正每次抽样？第三，能否让随机游走按后验质量比例在各区域停留？第四，能否优化一个简单分布使其尽可能逼近后验？前三种方法依次弥补前一种的局限，而第四种用优化取代采样。低维后验是展示“仅知到常数之分布”的最清晰舞台，而这些思想将在全书反复重现；:numref:`sec_mdl-bayes-decision-map` 梳理了各自回归之处。四种方法共同瞄准的目标，是新输入 $\mathbf x_\star$ 处标签 $y_\star$ 的**后验预测**分布：

<!--en:56d3a49b-->
它按给定数据 $\mathcal D$ 下的后验密度加权，平均了每个参数向量的预测。

<!--en:50b3a1d0-->
## 贝叶斯 逻辑回归的后验

<!--en:3c881b17-->
要公平比较各种近似方法，我们需要一个没有闭式解、但仍能对照精确答案检验的后验。回想若后验与先验同属一族（正如硬币上的 Beta 先验在任意次抛掷后仍是 Beta，:numref:`sec_mdl-exponential-family`），就称该先验与似然*共轭*。高斯先验与 logistic 似然不共轭：我们可以在任意参数向量处计算未归一化后验，却无法解析积分。不过因为贯穿算例只有两个参数，精细的二维网格依然能提供精确基准，用来评判每一种近似。

<!--en:f4e69488-->
### 模型及其未归一化后验

<!--en:ec26581d-->
在一维 逻辑回归中，每个二元标签 $y_i\in\{0,1\}$ 的概率由输入 $x_i$ 的线性函数决定：

<!--en:782f71ac-->
其中 $\mathbf z_i=(1,x_i)^\top$。预测概率在线性函数过零处（$x=-\theta_0/\theta_1$）穿过 $\tfrac12$，而斜率 $\theta_1$ 控制曲线在该处上升的陡峭程度。我们在截距与斜率上施加独立的高斯先验 $\theta_j\sim\mathcal N(0,\tau^2)$，先验标准差为 $\tau$。由 贝叶斯法则，后验正比于 $n$ 个标签的似然乘以先验：

<!--en:29d185d3-->
方括号中的乘积是似然，指数因子是先验。缺失的归一化常数是**证据** $p(\mathcal D)=\int p(\mathcal D,\boldsymbol\theta)\,d\boldsymbol\theta$，这是一个遍及所有参数向量、没有闭式解的积分。我们将右端记为 $\widetilde p(\boldsymbol\theta)=p(\mathcal D,\boldsymbol\theta)$，即*未归一化后验*，于是归一化后验就是 $\widetilde p/p(\mathcal D)$。

<!--en:40dd6cec-->
对于贯穿数据集，我们在 $[0,4]$ 上均匀抽取 $n=20$ 个输入，并用真实参数向量 $\boldsymbol\theta^\star=(-3,1.5)$ 生成标签——其概率曲线在 $x=2$ 处穿过 $\tfrac12$，从 $x=0$ 处的 $\operatorname{sigmoid}(-3)\approx0.05$ 上升到 $x=4$ 处的 $\operatorname{sigmoid}(3)\approx0.95$。我们将先验方差设为 $\tau^2=4$。二十个数据点让后验保持足够宽广，使本节的每种近似效应都清晰凸显。我们不每次重抽数据集，而是固定一份代表性的二十点样本（从 1,500 份模拟数据集中按后文测量的后验汇总选出最具代表性的一份），以便引用具体的基准数字。但我们运行的每个采样器仍使用新鲜随机数，因此采样器结果按典型范围报告。代码中 `log_joint` 计算 $\log\widetilde p$，并用 `logaddexp(0, z)` 计算 $\log(1+e^z)$ 以防大 logit 溢出。

<!--en:2f12e9a6-->
### 梯度与 Hessian

<!--en:6d4ca8a0-->
下文的几种方法都依赖 $\log\widetilde p$ 的斜率与曲率，值得先一次性推导出。对每项对数似然 $y_i\,\mathbf z_i^\top\boldsymbol\theta-\log(1+e^{\mathbf z_i^\top\boldsymbol\theta})$ 求导得 $(y_i-p_i)\,\mathbf z_i$（其中 $p_i=\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)$），而高斯先验贡献 $-\boldsymbol\theta/\tau^2$。将输入行向量 $\mathbf z_i^\top$ 堆叠为 $n\times2$ 矩阵 $\mathbf Z$，得梯度 $\nabla\log\widetilde p(\boldsymbol\theta)=\mathbf Z^\top(\mathbf y-\mathbf p)-\boldsymbol\theta/\tau^2$。其几何意义一目了然：每个训练点沿 $\mathbf z_i$ 按预测残差 $y_i-p_i$ 成比例地轻推 $\boldsymbol\theta$，而先验把参数温和地拉回原点。再求一次导即得负 Hessian：

<!--en:cffc8b91-->
此处数据项是输入的加权 Gram 矩阵。由于每个权重 $p_i(1-p_i)\le\tfrac14$ 在 $p_i=\tfrac12$ 处达到峰值，模型最不确定的点贡献最大的曲率。加上先验项 $\tau^{-2}\mathbf I$ 将每个特征值至少抬升 $\tau^{-2}$，因此 $\mathbf H(\boldsymbol\theta)$ 处处严格正定。于是对数后验严格凹且存在唯一极大值。即便训练数据线性可分，该极大值仍保持有限，因为对数似然永不为正，而二次先验惩罚在每个方向上都无界下降。

<!--en:8c12720e-->
只有两个参数时，手写这些导数毫不费力；对更大的模型，只需实现 $\log\widetilde p$ 并交由自动微分提供梯度与 Hessian。

<!--en:da52d37e-->
注意，本节的每一种方法都仅通过 $\widetilde p$（其函数值、梯度或 Hessian）访问后验。

<!--en:7d140906-->
### 后验众数与 Laplace 近似

<!--en:26e0f3c2-->
第一种也是最廉价的近似，直接建立在我们已经会跑的优化之上。后验峰值即 MAP 估计（:numref:`sec_mdl-maximum_likelihood` 中的带惩罚拟合），Newton 法 $\boldsymbol\theta\leftarrow\boldsymbol\theta+\mathbf H(\boldsymbol\theta)^{-1}\nabla\log\widetilde p(\boldsymbol\theta)$ 只需寥寥数步就能抵达。再多算一次 Hessian，就把这个点估计变成了一个高斯分布。

<!--en:39b55646-->
具体地，我们在众数 $\boldsymbol\theta_{\mathrm{MAP}}$ 处拟合一个高斯分布。记 $\mathbf H=\mathbf H(\boldsymbol\theta_{\mathrm{MAP}})$，在 $\boldsymbol\theta_{\mathrm{MAP}}$ 附近将 $\log\widetilde p$ 展开到二阶得

<!--en:7036c38f-->
因为众数处梯度为零，上式没有一次项。除去加性常数，右端正是均值 $\boldsymbol\theta_{\mathrm{MAP}}$、协方差 $\mathbf H^{-1}$ 的高斯对数密度。两边取指数即得 **Laplace 近似**：

<!--en:3b37f64c-->
要使该近似良定义，$\log\widetilde p$ 必须在内部众数处二阶可微且负 Hessian $\mathbf H$ 正定——这两条在此均满足。直观上，尖锐峰值曲率大，因而产出方差小的窄高斯分布。该高斯分布仅匹配后验峰值的位置与局部曲率，其余一概不管。

<!--en:faa0870f-->
一个一维例子让这种特性立竿见影。考虑偏态后验 $\mathrm{Gamma}(4,1)$，其在 $\theta>0$ 上的未归一化密度为 $\theta^3e^{-\theta}$。其对数密度 $3\log\theta-\theta$ 的导数为 $3/\theta-1$，在众数 $\theta=3$ 处为零，且该处负二阶导数为 $3/\theta^2=\tfrac13$。因此 Laplace 近似为 $\mathcal N(3,3)$，标准差 $\sqrt{3}\approx1.73$。由于精确后验的均值是 $4$、方差是 $4$，该高斯分布偏左、偏窄，甚至把 $\Phi(-\sqrt3)\approx4.2\%$ 的质量放到了真实密度为零的 $\theta=0$ 左侧（:numref:`fig_mdl-prob-bayes-laplace`）。

<!--en:a1d53f64-->
将同一计算套用于均匀先验下 9 正 4 反的硬币，恰好还原出 :numref:`subsec_mdl-coin-error-bar` 中的最大似然估计 $9/13$ 及其标准误 $0.128$。事实上，在平坦先验下，Laplace 近似就是 MLE 配上其渐近误差棒（练习 :exref:`ex_mdl-bayesian-computation-laplace-parameterization`）。

<!--en:414bf299-->
![偏态一维后验（众数为 3 的 Gamma(4,1) 密度）的 Laplace 近似。左图：对数密度的二次拟合仅匹配众数处的函数值、斜率与曲率。右图：取指数后，Laplace 高斯 $\mathcal{N}(3,3)$ 匹配了峰值却忽略了偏斜，把 4.2% 的质量（橙色阴影）漏到了后验为零的支撑边界 $\theta=0$ 之外，同时低估了右尾；真实均值为 4。](../img/mdl-prob-bayes-laplace.svg)

<!--en:1adf7a25-->
注意未知证据从未进入计算：$\log p(\mathcal D)$ 在 $\log p(\boldsymbol\theta\mid\mathcal D)$ 中是加性常数，求导即消去。更妙的是，对 :eqref:`eq_mdl-bayes-laplace-taylor` 右端取指数再积分，在 $d$ 维中甚至能给出证据本身的估计：$p(\mathcal D)\approx\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})(2\pi)^{d/2}\det(\mathbf H)^{-1/2}$（练习 :exref:`ex_mdl-bayesian-computation-evidence`）。

<!--en:7f32260d-->
由于 Laplace 近似只利用单个峰值处的局部导数，它对偏斜、重尾、参数边界及额外众数视而不见，且以众数而非均值为中心。扩展性也是难题：对含 $d$ 个参数的神经网络，$\mathbf H$ 有 $d^2$ 个元素，因此实际应用通常只保留对角线或仅限于最后一层。

<!--en:a706f670-->
代码中，从原点出发的十步 Newton 迭代定位众数，一次矩阵求逆即得 Laplace 协方差。

<!--en:0e9551ad-->
后验众数位于 $(-2.14,\,1.12)$，是一条比生成参数 $(-3,1.5)$ 更平缓的直线。Laplace 标准差在截距上为 $1.00$、在斜率上为 $0.46$，使真值在两个坐标上都落在距众数不到一个标准差之处。另请注意强烈的负相关 $-0.86$：要穿过同一团点，更陡的直线必须从更低的截距起步。

<!--en:7dc2464a-->
### 网格基准

<!--en:615237fb-->
为了看清 Laplace 近似究竟有多准，我们需要精确后验作为基准。由于只有两个参数，我们可以在精细的 $m\times m$ 网格上计算 $\log\widetilde p$，减去最大值以保数值稳定，取指数并归一化权重使其总和为一。在 $d$ 维空间中，这样的格点需要 $m^d$ 次求值，因此网格积分纯粹是低维参考。即便在二维中我们也必须知道方框放在哪里：我们以 $\boldsymbol\theta_{\mathrm{MAP}}$ 为中心、沿每个方向延伸七个 Laplace 标准差，框外仅剩可忽略的尾部。

<!--en:55ca50c1-->
网格暴露了 Laplace 漏掉的偏斜。斜率的后验均值 $1.24$ 高出 MAP 估计 $1.12$ 达四分之一个后验标准差，而截距的均值 $-2.35$ 低于其 MAP 五分之一个标准差。Laplace 标准差偏窄 $4$ 到 $5\%$，相关系数则在两位有效数字上吻合。这些宽度误差尚算温和；更有影响的差异在于后验向更陡直线方向偏斜，导致均值与众数并不重合。

<!--en:30e37a9b-->
### 代入预测与后验预测

<!--en:b1e61987-->
现在我们可以直接回答开篇问题。*代入*预测 $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$ 仅依赖众数，而后验预测 :eqref:`eq_mdl-bayes-predictive` 按后验权重在网格上对 $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)$ 求平均。下面在分别位于训练数据下方、内部和上方的三个测试输入 $x_\star\in\{-3,2,7\}$ 上比较两种预测，同时给出合理参数向量下中间 90% 预测值的区间。

<!--en:93c6f9b2-->
在训练范围内部的 $x_\star=2$ 处，两种预测（$0.524$ 与 $0.529$）相差不到 $0.01$，合理参数向量的预测跨度温和（$0.32$ 到 $0.74$）。而在远离数据的 $x_\star=-3$ 处，中间 90% 的合理预测横跨三个多数量级（从 $4\times10^{-5}$ 到 $0.09$），后验预测（$0.019$）是代入值（$0.0041$）的 $4.6$ 倍。在 $x_\star=7$ 处，标签 $0$ 的概率出现同样的放大（$0.017$ 对比 $0.003$）。由于如此接近 $0$ 或 $1$ 的概率在对数几率尺度 $\log\frac{P}{1-P}$ 上最易对比，我们在更宽范围内绘制两条曲线，并在底部标出训练输入。

<!--en:f40090dd-->
在对数几率尺度上，代入预测就是直线 $\theta_0+\theta_1x$。在 $[0,4]$ 内，后验预测紧贴该直线；在训练数据之外，它向零弯折回来。两种相互竞争的效应造就了这一差距：首先，后验均值的斜率比 MAP 估计更陡，把极端预测推向*远离* $\tfrac12$ 的方向；其次，在分散的 logit 上对 sigmoid 求平均把预测拉向*靠近* $\tfrac12$——远离数据时，斜率较缓的合理参数向量给出比典型向量大得多的概率，从而主宰了平均值。

<!--en:aac97208-->
究竟哪一种效应胜出，又胜出多少？一个快速估算就能衡量平均效应的量级。在概率很小之处，$\operatorname{sigmoid}(a)\approx e^a$，因此预测概率大致等于 logit $a=\mathbf z_\star^\top\boldsymbol\theta$ 上 $e^a$ 的后验平均。如果 $a$ 服从均值 $\mu$、方差 $s^2$ 的高斯分布，其矩母函数给出 $\mathbb{E}[e^a]=e^{\mu+s^2/2}$，把对数概率在均值 logit 对应值之上抬高 $s^2/2$。在 $x_\star=-3$ 处，网格给出 $s^2/2=2.87$，据此预测放大倍数为 $e^{2.87}\approx18$。但实际倍数是 $4.6$，在对数尺度上只升高了 $1.51$。那少了的 $1.36$ 奈特去了哪里？上面代码的最后两行一步步从代入预测走到后验预测：

<!--en:1d525b78-->
| $x_\star=-3$ 处的步骤 | 对数概率 | 变化 |

<!--en:cf528004-->
| 代入：众数处的 logit | $-5.49$ | |

<!--en:5be0ec2c-->
| logit 的后验均值 | $-6.06$ | $-0.57$ |

<!--en:26d899a2-->
| 如同高斯 logit 加上 $s^2/2$ | $-3.19$ | $+2.87$ |

<!--en:333e3ef5-->
| 按 logit 真实分布对 $e^a$ 求平均 | $-3.66$ | $-0.47$ |

<!--en:bbc246f9-->
| 用 $\operatorname{sigmoid}(a)$ 替代 $e^a$ 求平均：后验预测 | $-3.98$ | $-0.32$ |

<!--en:2fcbe33e-->
三项向下修正完整解释了 $2.87$ 与 $1.51$ 之间的差额。首先，$s^2/2$ 的抬升是从均值 logit 而非代入 logit 起算，更陡的后验均值起点低了 $0.57$；其次，logit 是偏态而非高斯的——它朝极负值拖着长尾、朝零方向的尾部较短，而 $e^a$ 的平均几乎全部质量都来自后者，再削去 $0.47$；最后，主宰平均的那些向量在 $x_\star=-3$ 处的概率已不再微小，sigmoid 弯在 $e^a$ 下方，减去了最后的 $0.32$。合计 $2.87-0.57-0.47-0.32=1.51$。

<!--en:cb044fdc-->
因此高斯估算是指南而非精确法则：它抓准了方向、粗略量级以及对 $x_\star$ 的渐近依赖。具体来说，logit 方差 $\textrm{Var}(\theta_0)+2x_\star\textrm{Cov}(\theta_0,\theta_1)+x_\star^2\textrm{Var}(\theta_1)$ 随距数据的距离呈二次增长，而均值偏移仅呈线性增长。远离训练输入时，方差项必然胜出；而在数据内部，两种效应都微不足道（练习 :exref:`ex_mdl-bayesian-computation-moderated-predictions`）。

<!--en:1013a8a4-->
注意，更大的预测概率并不一定更接近数据生成的真值。真实直线在 $x_\star=-3$ 处给出 $\operatorname{sigmoid}(-3-1.5\cdot3)=\operatorname{sigmoid}(-7.5)\approx0.0006$，同时低于代入预测与后验预测，因为二十个点钉不死斜率且先验将其向零收缩。这一真实概率确实安稳落在 90% 后验区间内，符合典型数据集的预期。后验预测并不宣称知道真实参数，而是给出在与先验及二十个观测相容的所有参数向量上平均后的精确 $y_\star=1$ 概率。本节其余部分将探讨当参数空间大到无法铺网格时如何计算这类平均。

<!--en:92689905-->
## 拒绝采样与重要性采样

<!--en:3279fdef-->
Laplace 近似很快，但它以众数为中心且忽略了偏斜。如果我们能直接从精确后验中抽样，样本的经验平均就能干净地估计任意后验期望，自动捕捉偏斜与尾部。本节的两种方法仅借助比值 $\widetilde p/q$，就能把来自易于处理的*提议*分布 $q$ 的抽样转化为后验的精确抽样或加权抽样。

<!--en:3095c9b8-->
### 拒绝采样

<!--en:f8945dc5-->
最简单的精确采样器从 $q$ 中抽取候选样本，保留一部分、丢弃其余部分。选取易于采样与求值的提议分布 $q$ 以及常数 $M$，使对每个 $\boldsymbol\theta$ 都有 $Mq(\boldsymbol\theta)\ge\widetilde p(\boldsymbol\theta)$，在未归一化后验上方形成包络。对每次抽样 $\boldsymbol\theta\sim q$，我们以如下概率保留它：

<!--en:df2d12f8-->
从几何上看，接受概率等于候选点处目标高度与包络高度之比。每个被接受的样本都是来自 $p(\boldsymbol\theta\mid\mathcal D)$ 的精确抽样，总体接受率为 $p(\mathcal D)/M$。验证只需两行：提议落在 $\boldsymbol\theta$ 附近微小区域 $d\boldsymbol\theta$ 内的概率为 $q(\boldsymbol\theta)\,d\boldsymbol\theta$，被接受的概率为 $a(\boldsymbol\theta)$，因此落在该处且被保留的联合概率为 $\widetilde p(\boldsymbol\theta)\,d\boldsymbol\theta/M$。对所有 $\boldsymbol\theta$ 积分得边缘接受概率 $\int\widetilde p/M=p(\mathcal D)/M$，用联合密度除以该边缘概率即得被保留样本的条件密度 $\widetilde p(\boldsymbol\theta)/p(\mathcal D)=p(\boldsymbol\theta\mid\mathcal D)$。

<!--en:267bcbee-->
关键在于，未知证据只出现在接受率中，从不出现在接受或拒绝的判定规则里。如果选用先验作为提议 $q$，则 $\widetilde p/q$ 就是似然，而 $M$ 是其最大值：从先验抽取参数向量，按其似然与最大似然之比决定是否保留。

<!--en:27b1ee9c-->
为了看清数据累积时拒绝采样退化得多快，考虑均匀先验下 9 正 4 反的硬币。似然 $\theta^9(1-\theta)^4$ 在 $\theta=9/13$ 处达到峰值 $M=(9/13)^9(4/13)^4\approx3.3\times10^{-4}$，而证据为 $p(\mathcal D)=\int_0^1\theta^9(1-\theta)^4\,d\theta=9!\,4!/14!\approx1.0\times10^{-4}$，给出接受率 $0.305$。数据量放大十倍（90 正 40 反），接受率降至 $0.10$；放大百倍，跌至 $0.03$。因为后验宽度按 $1/\sqrt n$ 收缩而先验保持不变，接受率在一维中按 $1/\sqrt n$ 衰减，在 $d$ 维中按 $n^{-d/2}$ 衰减。从均匀先验抽取 100,000 次的快速模拟证实了这一计算。

<!--en:fe49fcb2-->
两大障碍限制了拒绝采样的实用性。第一，我们必须知道合法的上界 $M$，而在简单模型之外这极难获得；第二，即便每个参数分摊的观测数固定，接受率也至少随维度 $d$ 呈指数级衰减。

<!--en:2dbf84a4-->
### 重要性权重

<!--en:46c8db7a-->
拒绝采样扔掉了自己生成的大多数样本。与其用比值 $w=\widetilde p/q$ 抛硬币丢弃候选点，不如保留每一次抽样并赋予权重 $w$。为看清原理，将任意后验期望写成两个积分之比，并在分子分母内同乘同除 $q$：

<!--en:dd7c4a0b-->
分母 $\mathbb{E}_q[w]$ 等于未知证据 $p(\mathcal D)=\int\widetilde p$，我们无需显式计算它，因为同一个归一化常数同时缩放分子与分母。用抽样 $\boldsymbol\theta_1,\ldots,\boldsymbol\theta_N\sim q$ 的样本均值替代两个期望，便得**自归一化重要性采样** $\sum_sw_sh(\boldsymbol\theta_s)/\sum_sw_s$。由大数定律，该比值在 $N\to\infty$ 时收敛于精确后验期望，不过在有限 $N$ 下因是两个随机均值之比而略带小偏差。由于许多似然项相乘很快在浮点下下溢，我们总是先计算对数权重并减去最大对数权重再取指数，就像 log-sum-exp 技巧一样。当 $q$ 为先验时，重要性权重退化为似然：每个先验抽样都按它解释观测数据的好坏加权。

<!--en:cd1210d6-->
### 有效样本量

<!--en:b1c35442-->
保留每个样本并不意味着每个样本贡献相等。在一组加权样本中，如果单个样本独占几乎全部权重，无论 $N$ 多大，它实际上只顶得上一个样本。为量化这一点，我们用归一化权重 $\bar w_s=w_s/\sum_rw_r$ 定义**有效样本量**（ESS）：

<!--en:fb7dab73-->
当所有权重相等（$\bar w_s=1/N$）时，$N_{\mathrm{eff}}=N$；当单个样本拿走全部权重时，$N_{\mathrm{eff}}=1$。粗略地说，ESS 估计这组加权样本折合多少个来自精确后验的独立抽样。不过我们很快就会看到，它依然可能在两方面误导人。

<!--en:3e1b4251-->
**命题**。当 $N\to\infty$ 时，

<!--en:ac0a96ed-->
其中 $p$ 为归一化后验。对同一提议 $q$，这一极限效率永不低于拒绝采样的接受率 $p(\mathcal D)/M$。

<!--en:0a0c04d1-->
**证明**。将 :eqref:`eq_mdl-bayes-is-ess` 的分子分母同除以 $N^2$ 得 $N_{\mathrm{eff}}/N=(\frac1N\sum_sw_s)^2/(\frac1N\sum_sw_s^2)$，对两个均值应用大数定律。代入 $w=p(\mathcal D)\,p/q$ 得 $\mathbb{E}_q[w^2]=p(\mathcal D)^2\int p^2/q$ 与 $\mathbb{E}_q[w]=p(\mathcal D)$，即得 $\chi^2$ 散度表达式。最后，因 $w\le M$，有 $\mathbb{E}_q[w^2]\le M\,\mathbb{E}_q[w]$，因此该极限至少为 $\mathbb{E}_q[w]/M=p(\mathcal D)/M$。$\blacksquare$

<!--en:837ca066-->
因此，ESS 是度量 $q$ 贴合 $p$ 程度的经验指标。在大 $N$ 极限下，重要性采样保留的有效抽样至少不低于拒绝采样接受的数目，还省去了寻找包络上界 $M$ 的麻烦。回到采用均匀先验提议的硬币，$\mathbb{E}_q[w^2]=\int_0^1\theta^{18}(1-\theta)^8\,d\theta$ 给出极限 ESS 比例 $0.42$，高于拒绝采样的接受率 $0.305$。我们可以直接复用拒绝采样代码单元里的同一批抽样，只需重新加权而非丢弃其中三分之二。

<!--en:e11f396c-->
极限公式还暴露了尺度不当的提议分布会多么剧烈地崩溃。对标准差为 $s_p$ 的一维高斯目标与中心对齐、标准差为 $s_q=rs_p$ 的高斯提议，极限 ESS 比例为 $\sqrt{2r^2-1}/r^2$（练习 :exref:`ex_mdl-bayesian-computation-weight-ess`）。该曲线在 $r=0.8$ 处等于 $0.83$，在 $r=1$ 处达到峰值 $1$，并平缓降至 $r=2$ 处的 $0.66$ 和 $r=3$ 处的 $0.46$；然而一旦 $r\le1/\sqrt2$，它骤然坍缩为零，因为 $\mathbb{E}_q[w^2]=\infty$。过窄的提议比过宽的提议失效得惨烈得多。

<!--en:8647e334-->
两条条件保证了重要性恒等式（:eqref:`eq_mdl-bayes-importance`）成立：凡 $\widetilde p(\boldsymbol\theta)>0$ 处均有 $q(\boldsymbol\theta)>0$，且 $\mathbb{E}_q|wh|<\infty$。要让中心极限定理（以及 $O(1/\sqrt N)$ 误差棒）成立，还需额外满足 $\mathbb{E}_q[w^2]$ 与 $\mathbb{E}_q[w^2h^2]$ 有限。即便这些条件全部满足，有限样本 ESS 依然可能危险地过于乐观，如 :numref:`fig_mdl-prob-bayes-importance` 所示。

<!--en:351a090f-->
![用两种不同提议分布对双峰目标做重要性采样；竖线显示 24 次抽样的归一化权重。左图：窄提议从未访问右侧众数，因此其权重看似近乎均匀（24 个中 ESS 达 23），尽管其估计错得离谱。右图：宽提议覆盖两个众数，权重均匀度略差（ESS 为 17），但估计准确得多。ESS 度量的是权重不均程度，而非提议是否找全了所有后验质量。](../img/mdl-prob-bayes-importance.svg)

<!--en:0936512a-->
### 逻辑回归后验的提议分布

<!--en:2fec1000-->
我们该如何为 逻辑回归后验选择提议分布？下面比较两个高斯提议——抽样 20,000 次的先验与抽样 5,000 次的 Laplace 近似——记录 ESS 占抽样数的比例、最大归一化权重，以及估计后验均值相对网格基准的误差（以后验标准差为单位）。

<!--en:44f1d12f-->
以先验作提议的 ESS 仅占抽样数的约 4%，因为大多数先验样本都落在似然可忽略的区域。用 Laplace 高斯瞄准后验后，ESS 飙升：通常 80% 到 90% 的抽样都是有效的，不过偶尔某次运行会骤降许多。两种提议通常都能将后验均值估计在网格基准的百分之几个后验标准差内，极少偏差超过 $0.15$。

<!--en:0b19c230-->
然而，Laplace 提议暗藏着一个普通 ESS 输出绝不会暴露的微妙缺陷。远离原点时，后验的尾部由先验主宰：沿任意射线 $\boldsymbol\theta=t\mathbf v$，对数似然至多随 $t$ 线性衰减（练习 :exref:`ex_mdl-bayesian-computation-posterior-tails`），而对数先验按 $-t^2/(2\tau^2)$ 二次衰减。因此，对高斯提议 $\mathcal N(\mathbf m,\mathbf S)$，只要 $\mathbf S$ 的任意特征值低于 $\tau^2/2=2$，积分 $\mathbb{E}_q[w^2]=\int\widetilde p^2/q$ 就会发散。此处 Laplace 协方差的两个特征值（约 $1.17$ 与 $0.05$）都远低于 $2$，因此重要性权重在*每个*方向上都具有无穷方差，而不仅仅沿某一条窄轴。

<!--en:d406ff38-->
为何我们的 5,000 次抽样运行看起来如此健康？因为权重暴涨的区域位于许多倍 Laplace 标准差之外，大多数 5,000 次抽样根本撞不进去。但在百分之一的运行中，单个遥远抽样会吞噬总权重的巨大份额，令 ESS 断崖式暴跌。单次运行无法暴露这种不稳定性，唯有重复运行或尾部分析才能揭露它。两种简单修复可恢复有限权重方差：将高斯换为更重尾的 Student-$t$ 提议（练习 :exref:`ex_mdl-bayesian-computation-posterior-tails`），或使用*防御性混合*提议，例如 $q=0.9\,\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},\mathbf H^{-1})+0.1\,\text{prior}$。由于混合密度永远不低于先验密度的十分之一，每个权重都被限制在十倍似然以内，永不超过 $1$。

<!--en:5b7007f1-->
重要性采样自动消去了未知证据，但它仍要求单个全局提议 $q$ 覆盖整个后验。在高维空间中，没有任何简单全局分布能做到这一点。

<!--en:7b8ebcaf-->
## 马尔可夫链蒙特卡洛

<!--en:c12186a0-->
与其寻找一个罩住整个后验的全局提议，不如通过局部移动探索参数空间：设计一条随机游走，使其在每个区域停留的时间与该区域的后验质量成正比。这样的游走就是*马尔可夫链*：它的下一个状态仅通过*转移规则* $T(\boldsymbol\theta'\mid\boldsymbol\theta)$（从 $\boldsymbol\theta$ 移到 $\boldsymbol\theta'$ 的概率）依赖于当前状态。如果从 $\pi$ 抽取当前状态后，下一个状态依然服从 $\pi$，就称分布 $\pi$ 对该链是*平稳的*：

<!--en:dbc86a4f-->
连续参数下求和改为积分。我们的目标是构造一条简单的转移规则，使其平稳分布恰好是后验。

<!--en:0c305597-->
### Metropolis 法则

<!--en:124a16e9-->
Metropolis 算法由任意对称提议 $g(\boldsymbol\theta'\mid\boldsymbol\theta)=g(\boldsymbol\theta\mid\boldsymbol\theta')$（例如局部高斯步 $\boldsymbol\theta'=\boldsymbol\theta+\mathbf L\boldsymbol\epsilon$）构造这样一条链。从当前状态 $\boldsymbol\theta$ 出发，提议候选点 $\boldsymbol\theta'\sim g(\cdot\mid\boldsymbol\theta)$。若候选点的后验密度不低于当前点，即 $\widetilde p(\boldsymbol\theta')\ge\widetilde p(\boldsymbol\theta)$，就总是移到 $\boldsymbol\theta'$；若向下坡移动，则以概率 $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$ 接受，否则留在 $\boldsymbol\theta$。至关重要的一点是：被拒绝的提议会重复当前状态，且这次重复算作链中的下一个状态（:numref:`fig_mdl-prob-bayes-metropolis`）。

<!--en:2429edc3-->
![后验等高线上的 Metropolis 随机游走。从起点方框出发，每一步提议局部移动：上坡移动总是接受（路径），下坡移动按概率接受，被拒绝的提议（叉号）让链在原地多停一步。长期来看，在任意区域停留的时间比例与其后验质量相匹配。](../img/mdl-prob-bayes-metropolis.svg)

<!--en:13fe41c9-->
Hastings :cite:`Hastings.1970` 将该法则推广到非对称提议：在密度比上乘以修正因子 $g(\boldsymbol\theta\mid\boldsymbol\theta')/g(\boldsymbol\theta'\mid\boldsymbol\theta)$，以补偿提议的方向偏置。此时候选点的接受概率为

<!--en:667a55e3-->
移向提议极少访问的状态更容易被接受，而当 $g$ 对称时修正因子等于 $1$。未知证据再一次在 $\widetilde p$ 的比值中消去。

<!--en:ccde05db-->
最小的一条链就能说明为何必须计入拒绝。考虑目标分布为 $\pi=(\tfrac14,\tfrac34)$ 的两状态系统，以及总是建议*另一个*状态的对称提议。从状态 $1$ 出发，目标比值为 $3$，因此链总是跳到状态 $2$；从状态 $2$ 出发，比值为 $\tfrac13$，因此以概率 $\tfrac13$ 跳到状态 $1$，以概率 $\tfrac23$ 留在状态 $2$。以行表示当前状态写出转移矩阵，即可直接检验平稳性：

<!--en:c4b83b45-->
如果我们丢弃拒绝而只记录接受的移动，序列就会简单交替为 $2, 1, 2, 1$，给出 $(\tfrac12,\tfrac12)$ 而非 $(\tfrac14,\tfrac34)$。正是拒绝后对状态 $2$ 的重复访问赋予了状态 $2$ 应有的权重（:numref:`fig_mdl-prob-bayes-two-state`）。

<!--en:bf95b399-->
![目标为 $\pi=(1/4,3/4)$ 的两状态 Metropolis 链。从状态 1 流向状态 2 的概率通量为 $\frac14\cdot1$，回流通量为 $\frac34\cdot\frac13$，两者均等于 $1/4$，因此占据比例 $(1/4,3/4)$ 在每一步都得以保持。自环代表状态 2 上被拒绝的移动；若只记录接受的移动，结果将变成 $(1/2,1/2)$。](../img/mdl-prob-bayes-two-state.svg)

<!--en:73c56569-->
### 细致平衡与平稳性

<!--en:0b78695d-->
:numref:`fig_mdl-prob-bayes-two-state` 捕捉了 Metropolis–Hastings 的核心机制：在一步之内，从状态 $1$ 流向状态 $2$ 的概率质量等于流回的概率质量，因此两个状态既不增也不减。当这种成对平衡对每一对状态都成立时，目标分布必然平稳。如果本节你只记住一条理论结论，请记住这一条。

<!--en:973278d7-->
**命题**。若转移规则满足*细致平衡*，

<!--en:7acaadf4-->
则 $\pi$ 是该链的平稳分布。此外，Metropolis–Hastings 链对 $\pi\propto\widetilde p$ 满足细致平衡。

<!--en:961c1997-->
**证明**。对 :eqref:`eq_mdl-bayes-detailed-balance` 两边关于 $\boldsymbol\theta$ 求和，左端即 :eqref:`eq_mdl-bayes-stationary` 左端，而右端因从 $\boldsymbol\theta'$ 出发的转移概率总和为 $1$ 而化简为 $\pi(\boldsymbol\theta')\sum_{\boldsymbol\theta}T(\boldsymbol\theta\mid\boldsymbol\theta')=\pi(\boldsymbol\theta')$。对于第二个结论，$\boldsymbol\theta'=\boldsymbol\theta$ 时细致平衡自动成立；当 $\boldsymbol\theta'\ne\boldsymbol\theta$ 时，移动发生当且仅当 $\boldsymbol\theta'$ 被提议并被接受，因此

<!--en:46fba1f1-->
它在 $\boldsymbol\theta$ 与 $\boldsymbol\theta'$ 之间显然对称。由于 $\pi$ 的归一化常数在 $\alpha$ 中消去，我们可以直接用 $\widetilde p$ 替代 $\pi$。$\blacksquare$

<!--en:efd6d385-->
关键的代数步骤是把 $\pi g$ 放进最小值内部，对称性立即可见。在连续状态空间上，被拒绝移动对应的点质量需要略多一点小心处理（练习 :exref:`ex_mdl-bayesian-computation-mh-acceptance`）。

<!--en:17537c07-->
单靠平稳性不足以保证链从任意起点收敛到 $\pi$：链还必须能够到达每个具有正后验质量的区域，且不能在区域间做确定性周期循环。在这两条温和条件下，链长期在任意区域停留的时间比例收敛于其后验概率。

<!--en:d23f8352-->
实现 Metropolis 只需寥寥数行。下面我们用 Laplace 协方差的 Cholesky 因子 $\mathbf L\mathbf L^\top=\mathbf H^{-1}$ 来塑造高斯提议的形状。

<!--en:3f21c814-->
我们从比 Laplace 高斯分散两倍的过分散起点 $\boldsymbol\theta_{\mathrm{MAP}}+2\mathbf L\boldsymbol\epsilon$ 启动四条独立链，每条跑 12,000 步，提议步长为 $1.1\,\mathbf L\boldsymbol\epsilon$。由于早期状态仍记得各自起点，在计算平均值前我们丢弃每条链的前 2,000 次迭代（*预热*期）。

<!--en:6caf92ff-->
每条链上大约一半的提议被接受。请记住，决定平稳分布的是 Metropolis 接受法则而非高斯提议，因此形状不佳的提议只会拖慢链的速度，而不会引入偏差。

<!--en:b096b003-->
### 马尔可夫链混合的诊断

<!--en:c308e2ac-->
与独立样本不同，马尔可夫链中的连续状态相互关联，且每条链都从我们初始化的位置起步。在信任链上算出的任何平均值之前，我们必须提出三个诊断问题，并用具体指标逐一作答。

<!--en:fda0e09e-->
*各条链是否已忘记各自起点并收敛到同一分布*？直观上，每条链的轨迹图能暴露卡滞或漂移，而 $\widehat R$ 量化链间分歧。给定多条长度均为 $N$ 的链，记 $W$ 为平均链内方差，$B$ 为链均值方差的 $N$ 倍，则

<!--en:69baab83-->
分子估计总体后验方差，在各链仍彼此分离时往往高估它；而 $W$ 在每条链只探索了后验一角时低估它。因此 $\widehat R$ 比较两个方差估计，并随各链充分混合而趋近于 $1$。实践中我们计算**分裂 $\widehat R$**——先把每条链拆成前后两半，使哪怕单条漂移的链也会被识别为两条分歧的链。保持在 $1$ 附近 $0.01$ 以内是信任输出的必要条件，但绝非充分条件：如果所有链都漏掉了同一个遥远众数，它们依然会彼此高度一致。

<!--en:6f702770-->
*这些相关状态究竟值多少个独立抽样*？记 $\rho_k$ 为相隔 $k$ 步状态之间的自相关系数。积分自相关时间 $\kappa=1+2\sum_{k\ge1}\rho_k$ 统计多少步链转移承载与单个独立抽样相同的信息量。相应地，$c$ 条长度为 $N$ 的链给出的有效样本量为 $N_{\mathrm{eff}}=cN/\kappa$，与重要性采样中的含义与符号一致。

<!--en:a3055de2-->
序列相关最简单的模型是一阶自回归过程 AR(1)：$x_t=\phi x_{t-1}+\varepsilon_t$（$\varepsilon_t$ 为独立噪声，$|\phi|<1$），每一步链保留前一步值的比例 $\phi$。其滞后 $k$ 自相关为 $\rho_k=\phi^k$，给出

<!--en:528dfd5e-->
当 $\phi=0.9$ 时 $\kappa=19$，意味着 10,000 个状态只值约 530 个独立抽样；当 $\phi=0.99$ 时 $\kappa=199$，仅剩约 50 个独立抽样。

<!--en:e8f26ee2-->
由于极大滞后处的自相关估计被噪声主导，我们的实现将其成对归组为 $\rho_{2k}+\rho_{2k+1}$，并在首个负对处截断求和。生产级推断软件会进一步细化这两种诊断，采用秩归一化 $\widehat R$ 并分别计算分布主体与尾部的有效样本量。

<!--en:96064404-->
*估计出的后验均值有多准确*？由马尔可夫链中心极限定理，估计后验均值的**蒙特卡洛标准误**（MCSE）等于后验标准差除以 $\sqrt{N_{\mathrm{eff}}}$。

<!--en:e6ba25a8-->
下面检验这些诊断指标。如果误差棒校准良好，四条链算出的 MCMC 均值应落在精确网格均值约一个 MCSE 之内。我们同时检查斜率实测自相关时间 $\kappa$ 与在一阶自相关 $\rho_1$ 处计算的 AR(1) 公式有多接近。

<!--en:caddfb1c-->
绘制斜率在预热后前 600 步的轨迹图，完成整套诊断检查。

<!--en:f9785364-->
诊断结果非常干净：分裂 $\widehat R$ 落在 $1$ 的 $0.01$ 以内，四条轨迹紧密交织。ESS 约为保留的 40,000 个状态的十分之一，对应 $\kappa\approx10$，与由一阶自相关 $\rho_1\approx0.8$ 给出的 AR(1) 预测完全一致。最令人放心的是，MCMC 均值与精确网格均值之差大约为一个 MCSE，证实我们的不确定性估计确实匹配真实估计误差。

<!--en:6954678e-->
### 提议尺度与混合失败

<!--en:9760e788-->
接受率是 Metropolis 运行中最容易打印的数字，但单靠它几乎说明不了什么。下面将提议尺度从 $1.1$ 分别改为 $0.05$ 与 $10$ 重跑四条链。看数字之前，先猜猜两个极端里哪一个产出的有效抽样更少。

<!--en:29da28e0-->
步长极小时（尺度 $0.05$），约 97% 的提议被接受，但因为每步几乎纹丝不动，$\widehat R$ 远超 $1.01$，40,000 次迭代仅换来区区几十个有效抽样。步长极大时（尺度 $10$），只有约 2% 的提议被接受，链长期卡在原地重复状态，但好歹还能产出几百个有效抽样。最优步长稳妥地落在这两个极端之间（练习 :exref:`ex_mdl-bayesian-computation-proposal-scale`）。更根本地，盲目随机游走只能靠运气往高密度处走，而由 $\log\widetilde p$ 梯度引导的提议则会主动朝高处漂移。这类梯度引导移动源自 Langevin 动力学（:numref:`sec_mdl-langevin-sampling`），其带 Metropolis 校正的版本将在练习 :exref:`ex_mdl-bayesian-computation-mala` 中展开。

<!--en:90c551e8-->
## 变分推断

<!--en:c92e716d-->
采样方法对每个后验期望都得重新估计，且始终带有蒙特卡洛噪声。*变分推断*走了一条截然不同的道路：把积分转化为优化。我们先选定一族由变分参数 $\psi$ 索引、易于处理的分布 $q_\psi$，优化 $\psi$ 使 $q_\psi$ 尽可能逼近后验，随后在 $q_\psi$ 下闭式或通过快速独立抽样计算各种期望。

<!--en:64feb52c-->
### 证据下界

<!--en:daa3fcfc-->
为了优化 $q_\psi$，我们需要一个无需未知归一化常数 $p(\mathcal D)$ 就能度量与后验接近程度的目标函数。好在我们在 :numref:`sec_mdl-latent-em-elbo` 已经推导出这样的目标：隐变量上的近似分布 $q$ 给出了对数证据的一条下界，其间隙恰好是 KL 散度。把参数向量 $\boldsymbol\theta$ 当作隐变量、数据集 $\mathcal D$ 当作观测，立得完全相同的恒等式：

<!--en:b34126f5-->
由于 KL 散度恒非负，$\mathcal L(\psi)$ 就是 $q_\psi$ 的**证据下界**（ELBO）：

<!--en:0bd810cb-->
因为 :eqref:`eq_mdl-bayes-elbo-gap` 右端两项之和等于固定常数 $\log p(\mathcal D)$，$\mathcal L(\psi)$ 每增加一单位，$D_{\textrm{KL}}(q_\psi\,\|\,p(\cdot\mid\mathcal D))$ 就精确减少一单位。因此关于 $\psi$ 最大化 ELBO 等价于最小化 KL 散度，而未知证据作为加性常数自动消去。期望内部的每一项都能逐点求值，而期望本身可用来自 $q_\psi$ 的抽样轻松估计。

<!--en:ecfac8d0-->
### KL 散度的方向

<!--en:4f863e79-->
留意 :eqref:`eq_mdl-bayes-elbo-gap` 中两个参数的顺序：变分推断最小化的是把 $q$ 放在第一位的*反向* KL 散度 $D_{\textrm{KL}}(q\|p)=\int q\log(q/p)$。由于只要 $q>0$ 而 $p\approx0$ 被积函数就会暴涨，反向 KL 会严厉惩罚 $q$ 在后验几乎为零处放置质量。结果 $q$ 会从低密度区域回缩，倾向于锁定单一众数：反向 KL 是*寻峰的*（mode-seeking）。相反，*前向*散度 $D_{\textrm{KL}}(p\|q)=\int p\log(p/q)$ 惩罚 $p>0$ 而 $q\approx0$ 的区域，迫使 $q$ 舒展开来覆盖后验的全部质量：前向 KL 是*覆盖质量的*（mass-covering）。对高斯族而言，最小化前向 KL 只是匹配后验精确的均值与协方差，但计算它需要难处理的后验 $p$ 下的期望，而反向 KL 只需 $q$ 下的期望。:numref:`fig_mdl-prob-bayes-kl-modes` 在双峰目标上对比了这两种行为。

<!--en:c14a657c-->
![KL 散度的方向决定了过于简单的近似会如何失效。在双峰目标上，变分推断找到的反向 KL 高斯锁定单一众数并低估不确定性，而前向 KL 高斯覆盖两个众数并把峰值放在两者间的低密度山谷中。](../img/mdl-prob-bayes-kl-modes.svg)

<!--en:7c40c745-->
### 平均场高斯拟合

<!--en:67e31f22-->
最简单的变分族是把各参数建模为相互独立的*平均场*高斯分布 $q=\mathcal N(\mathbf m,\operatorname{diag}(\mathbf s^2))$。为求 ELBO 关于 $\mathbf m$ 与 $\log\mathbf s$ 的梯度，我们将一次抽样重参数化为 $\boldsymbol\theta=\mathbf m+\mathbf s\odot\boldsymbol\epsilon$，其中 $\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I)$。因为噪声分布不依赖于变分参数，我们可以把梯度移入期望内部（:numref:`subsec_mdl-stochastic-gradient-estimators`）。熵 $-\mathbb{E}_q[\log q]$ 除去加性常数等于 $\sum_j\log s_j$，由此给出无偏梯度公式：

<!--en:382bc2fe-->
其中 $\mathbf 1$ 来自熵 $\sum_j\log s_j$ 关于 $\log\mathbf s$ 的导数。第一个梯度平均而言把均值推向高处；第二个梯度扩张 $q$，直到熵的外推力与后验的向下曲率达成平衡。在 logistic 后验上运行优化器之前，我们可以先精确求解高斯目标情形，预言接下来会发生什么。

<!--en:14adc6fc-->
**命题**。对精度矩阵为 $\boldsymbol\Lambda$ 的高斯目标 $p=\mathcal N(\boldsymbol\mu,\boldsymbol\Lambda^{-1})$，最小化 $D_{\textrm{KL}}(q\|p)$ 的平均场高斯具有均值 $\boldsymbol\mu$ 与方差 $s_j^2=1/\Lambda_{jj}$——即目标的*条件*方差。在相关系数为 $\rho$ 的二维情形下，每个 $s_j$ 都是真实边缘标准差的 $\sqrt{1-\rho^2}$ 倍。

<!--en:8f33faeb-->
**证明**。略去与 $q$ 无关的常数，$D_{\textrm{KL}}(q\|p)=-\sum_j\log s_j+\tfrac12\mathbb{E}_q[(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Lambda(\boldsymbol\theta-\boldsymbol\mu)]$。因为在 $q$ 下各坐标相互独立（均值 $m_j$、方差 $s_j^2$），波动中的所有交叉项期望均为零，留下 $\sum_j\Lambda_{jj}s_j^2+(\mathbf m-\boldsymbol\mu)^\top\boldsymbol\Lambda(\mathbf m-\boldsymbol\mu)$。由于 $\boldsymbol\Lambda$ 正定，关于 $\mathbf m$ 的二次型在 $\mathbf m=\boldsymbol\mu$ 处取极小值；令关于 $s_j$ 的导数为零（$-1/s_j+\Lambda_{jj}s_j=0$）得 $s_j^2=1/\Lambda_{jj}$。当 $d=2$ 时，求 $2\times2$ 协方差矩阵之逆得 $1/\Lambda_{jj}=\sigma_j^2(1-\rho^2)$，其中 $\sigma_j$ 为边缘标准差。$\blacksquare$

<!--en:863a0819-->
对角高斯无法旋转主轴去对齐相关的后验，而在反向 KL 下溢出到低密度角落会招致高昂惩罚，因此它收缩到穿过后验的条件切片宽度，而非完整边缘宽度（:numref:`fig_mdl-prob-bayes-mean-field`）。注意，这种收缩专门源于“因式分解族 + 反向 KL”的组合：用完全相同的 ELBO 目标对高斯目标拟合全协方差高斯可以零误差还原它。在我们的 逻辑回归算例中，$\rho=-0.86$，因此命题预测平均场标准差大约只有真实边缘标准差的 $\sqrt{1-0.86^2}=0.51$ 倍——几乎窄了一半。

<!--en:6e36d1c7-->
![对标准差为 $(1,0.5)$、相关系数为 $\rho=-0.85$ 的相关高斯后验拟合的对角高斯，以 2 倍标准差椭圆绘出。因为因式分解族无法倾斜，反向 KL（橙色）收缩到条件宽度，即边缘标准差的 $\sqrt{1-\rho^2}\approx0.53$ 倍；前向 KL（绿色）保留边缘宽度，但溢出到了低密度区域。](../img/mdl-prob-bayes-mean-field.svg)

<!--en:dc890e46-->
下面通过数值实验检验这一预测。我们从 Laplace 近似起步，用 :eqref:`eq_mdl-bayes-vi-gradients` 运行 3,000 步随机梯度上升，每步采用 256 个重参数化抽样，学习率按 $1/\sqrt t$ 衰减。对最后 1,000 步迭代取平均以平滑优化噪声，再将拟合出的标准差与由网格相关系数 $\rho$ 给出的命题预测直接对比。

<!--en:d364ff39-->
平均场均值落在网格均值约十分之一个后验标准差之内，而其标准差则收缩到了真实宽度的一半左右，与解析预测（$0.54$ 与 $0.25$）吻合至 $2\%$ 以内。优化器已干净收敛，剩余差异完全来自过于受限的变分族。更丰富的分布族（如全协方差高斯、混合分布或归一化流）以更高的计算代价弥合这一差距。请牢记，ELBO 收敛只证实了优化已在*所选分布族内部*完成，单靠它绝不能保证该分布族真正贴合后验。

<!--en:d6c685d9-->
## 方法比较

<!--en:b6570dc9-->
现在，我们对完全相同的后验有了四种不同的近似。下面用一张图将它们在斜率 $\theta_1$ 的边缘密度上并排对比：精确网格曲线、Laplace 与平均场高斯分布，以及 Metropolis 样本直方图。

<!--en:9720b015-->
Metropolis 直方图忠实地追踪了精确后验，包括其偏度。Laplace 曲线以众数为中心，位于真实均值左侧，且略显偏窄。平均场高斯分布的宽度大约只有精确边缘分布的一半，而且按构造给出的相关性为零，而真实值为 $\rho=-0.86$。

<!--en:6d216921-->
| 方法 | 表示形式 | 主要诊断指标 | 典型失效模式 |

<!--en:7df88fb5-->
| 网格 | 格点上的加权点 | 网格边缘的概率质量 | $d$ 维下的代价为 $m^d$ |

<!--en:0a3449ff-->
| Laplace | 众数处的单个高斯分布 | 与样本对比 | 偏度、尾部、边界、其他众数 |

<!--en:ae394a3e-->
| 拒绝采样 | 独立精确抽样 | 接受率 | 接受率按 $n^{-d/2}$ 下降；需要上界 $M$ |

<!--en:608328f8-->
| 重要性采样 | 独立加权抽样 | 权重 ESS、最大权重、重复运行 | 提议尾部过轻或位置偏移 |

<!--en:4bcf8211-->
| MCMC | 相关的后验抽样 | 轨迹图、分裂 $\widehat R$、ESS、MCSE | 混合缓慢、未访问的众数 |

<!--en:d64da247-->
| 变分推断 | 分布族中的优化成员 | 与样本对比 | 分布族过窄；分解形式 $q$ 过于自信 |

<!--en:9ca29cf6-->
在实践中应选用哪种方法？如果只有寥寥几个参数，就用网格法。对于光滑的单峰后验，Laplace 近似能给出快速的初步结果和优良的起始提议。当期望计算需要可靠的误差棒时，应使用配合三项诊断指标的 MCMC。当后验近似必须嵌入更大的优化循环中时，变分推断表现出色，但要记住分解族会低估不确定性。由于两种高斯近似都不具备自洽的精度检查机制，只要条件允许，都应借助采样器加以验证。

<!--en:0793fe94-->
关于可扩展性，我们应当实事求是：这四种方法都无法直接干净地扩展到大型神经网络的完整参数后验。随着维度升高，重要性权重会坍缩，随机游走 MCMC 每获得一次独立抽样所需的步数会不断攀升，完整 Hessian 矩阵有 $d^2$ 个元素，而平均场 $q$ 会按前文推导的相关系数因子低估不确定性。更棘手的是，神经网络的架构对称性会为隐藏单元的每一种排列和符号翻转复制出相同的后验众数（练习 :exref:`ex_mdl-bayesian-computation-two-modes`）。

<!--en:2a594ba3-->
对于大型网络，回答本节开篇问题的最常用方案比这四种方法都要简单：从不同的随机初始化出发多次训练同一网络，并对预测概率取平均。这种*深度集成*（deep ensemble）:cite:`Lakshminarayanan.Pritzel.Blundell.2017` 是后验预测 :eqref:`eq_mdl-bayes-predictive` 的粗略 蒙特卡洛 估计，用若干独立训练的网络充当后验抽样。每次运行都会落入不同的众数，因此取平均能够覆盖多个众数，这是单一 Laplace 或平均场拟合所做不到的。在各成员意见分歧的地方（通常远离训练数据），平均预测的置信度会随之降低。然而，这些成员并非真正的后验样本，也没有任何保证说明应当给它们赋予相等的权重。它们的误差同样存在相关性，因此增加成员数量的收益存在上限：若成员间两两相关性为 $\rho$，平均结果的方差永远不会低于单个成员方差的 $\rho$ 倍（:numref:`sec_mdl-joint-distributions` 中的练习 :exref:`ex_mdl-random-variables-using-textrmvar-x-y`）。

<!--en:b69318d0-->
尽管如此，每当分布仅在相差一个归一化常数的意义下已知时，本节的核心思想仍会反复出现在深度学习中。证据下界用于训练变分自编码器 :cite:`Kingma.Welling.2014`（:numref:`sec_diffusion-latent`，其中编码器网络输出 $q$）以及离散扩散模型（:numref:`sec_diffusion-discrete`）。重要性权重与有效样本量使策略梯度方法能够复用历史轨迹（:numref:`sec_ppo`）。而去掉接受–拒绝步骤的梯度引导提议，则演变为驱动基于得分的生成模型的 Langevin 采样器（:numref:`sec_diffusion-denoising`）。最后，每种采样方法返回的都是有限次抽样的经验均值；下一节将探讨当抽样相互独立时，这类有限样本均值会以多高的紧密程度集中在期望附近。

<!--en:30ac03ff-->
## 小结

<!--en:8a485d4e-->
将模型训练到单个参数向量，相当于把这个点估计当成确切已知的真值。在远离训练数据的区域，合理的参数向量之间可能相差数个数量级，而在后验预测中对它们取平均，可能会把稀有事件的概率改变好几倍。计算这种平均需要对仅知其未归一化形式的后验求积分。本节介绍的四种方法都通过仅使用归一化常数会相互抵消的比值或差值来绕过这一未知常数：众数处的局部曲率（Laplace）、密度比 $\widetilde p/q$（拒绝采样与重要性采样）、接受率 $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$（Metropolis–Hastings），以及与反向 KL 散度仅差一个常数的优化目标（变分推断）。采样器自带诊断指标（重要性采样的权重 ESS，以及 MCMC 的分裂 $\widehat R$、自相关时间 $\kappa$ 和 MCSE），而高斯近似则必须通过样本加以检验。尽管完整贝叶斯推断对大型神经网络而言仍然难以处理，每当面对未归一化分布时，证据下界、重要性权重和 Langevin 动力学仍将在全书中反复出现。

<!--en:2294243a-->
## 练习

<!--en:5840c830-->
1. **Metropolis–Hastings 接受概率**。接受概率 :eqref:`eq_mdl-bayes-mh` 能将任意提议转化为以该后验为目标分布的马尔可夫链。
    1. 在连续状态空间上，转移核包含密度部分 $g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')$ 以及当前状态 $\boldsymbol\theta$ 处的原子（质量为 $r(\boldsymbol\theta)=1-\int g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')\,d\boldsymbol\theta'$，即拒绝概率）。请考虑该原子项，证明后验分布是平稳分布。*提示*：该原子项对一步之后在 $\boldsymbol\theta'$ 处的密度贡献为 $\pi(\boldsymbol\theta')r(\boldsymbol\theta')$。
    1. 独立采样器无论当前状态如何都提出 $\boldsymbol\theta'\sim q$。证明其接受概率为 $\min(1,w(\boldsymbol\theta')/w(\boldsymbol\theta))$，其中 $w$ 是 :eqref:`eq_mdl-bayes-importance` 中的重要性权重。当马尔可夫链到达一个权重远大于典型提议权重的状态后，会发生什么？
    1. Barker 规则以概率 $\widetilde p(\boldsymbol\theta')/(\widetilde p(\boldsymbol\theta)+\widetilde p(\boldsymbol\theta'))$ 接受对称提议。证明它满足细致平衡条件。写出它在正文二状态链上的转移矩阵，并证明 Metropolis 链从两个状态出发的移动频率都更高。对于二状态链，状态任意函数的自相关函数为 $\rho_k=\lambda^k$，其中 $\lambda$ 是转移矩阵的第二特征值。分别计算两种规则下的 $\lambda$ 和 $\kappa=(1+\lambda)/(1-\lambda)$。在相同步数下，哪一种给出的 蒙特卡洛 误差更小？*提示*：Barker 规则的非对角元素为 $3/4$ 和 $1/4$，而 Metropolis 规则为 $1$ 和 $1/3$。
   :exlabel:`ex_mdl-bayesian-computation-mh-acceptance`

<!--en:dbfc9132-->
1. [code] **提议尺度**。函数 `run_chains` 将 `laplace_cov` 的 Cholesky 因子乘以一个尺度因子（正文中取 $1.1$）。
    1. 在 $\{0.05,0.2,0.5,1.1,1.7,2.4,3,10\}$ 上扫描该尺度，保持每条链 12,000 步及相同的预热期。对每个取值，记录接受率、分裂 $\widehat R$，以及 `chain_ess` 的最小 ESS 除以四条链总共 $48{,}000$ 次对数联合密度求值的比值。绘制每次求值的 ESS 随接受率变化的曲线。在哪个接受率区间内，每次求值的 ESS 保持在最大值的二分之一以内？
    1. 对于 $d$ 维标准高斯目标分布与提议 $\mathcal N(\boldsymbol\theta,(\ell^2/d)\mathbf I)$，:citet:`Roberts.Gelman.Gilks.1997` 证明当 $d\to\infty$ 时，效率在 $\ell\approx2.38$ 处达到最大，此时接受率约为 $0.234$。逻辑回归后验接近其 Laplace 近似，因此 Cholesky 因子使其近似标准化。这一结论对 $d=2$ 建议多大的尺度？你扫描得到的最优尺度及其接受率与之相比如何？
    1. 正文中的哪些诊断指标会标记尺度为 $0.05$ 的运行？接受率是其中之一吗？该次运行得到的后验均值与网格均值相差多少（以自身的 MCSE 为单位）？
   :exlabel:`ex_mdl-bayesian-computation-proposal-scale`

<!--en:b3a197bb-->
1. **Laplace 近似与参数化**。一枚硬币抛出了 9 次正面和 4 次反面。在均匀先验下，正面概率 $\theta$ 的后验分布为 $\mathrm{Beta}(10,5)$，均值为 $2/3$，标准差为 $0.118$，中心 $95\%$ 区间为 $[0.419,0.872]$。
    1. 正文中在参数 $\theta$ 下计算的 Laplace 近似 :eqref:`eq_mdl-bayes-laplace` 均值为 $9/13$，标准差为 $0.128$。请给出其中心 $95\%$ 区间，以及它落在 $[0,1]$ 之外的概率。
    1. 在对数几率 $\eta=\log(\theta/(1-\theta))$ 下，由于 Jacobian 行列式 $d\theta/d\eta=\theta(1-\theta)$ 为正反两面各增加了一次计数，后验密度正比于 $\operatorname{sigmoid}(\eta)^{10}(1-\operatorname{sigmoid}(\eta))^5$。证明其众数为 $\eta=\log2$，计算该处对数密度的曲率，并将该 Laplace 近似的中心 $95\%$ 区间映射回 $\theta$。
    1. 这两种近似中哪一种更接近精确后验？为什么 Laplace 近似依赖于参数化方式，而诸如 $\theta>1/2$ 这类事件的精确后验概率却不依赖？
   :exlabel:`ex_mdl-bayesian-computation-laplace-parameterization`

<!--en:66c19aae-->
1. [code] **缓和预测**。● 在 Laplace 近似 :eqref:`eq_mdl-bayes-laplace` 下，测试输入 $\mathbf z_\star=(1,x_\star)^\top$ 处的对数几率 $a=\mathbf z_\star^\top\boldsymbol\theta$ 服从高斯分布，均值为 $\mu_a=\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}}$，方差为 $s_a^2=\mathbf z_\star^\top\mathbf H^{-1}\mathbf z_\star$。借助 probit 近似 $\operatorname{sigmoid}(a)\approx\Phi(\lambda a)$（其中 $\lambda^2=\pi/8$，$\Phi$ 为标准正态 CDF），预测积分 :eqref:`eq_mdl-bayes-predictive` 可以写成闭式解 :cite:`MacKay.1992`。
    1. 证明对 $a\sim\mathcal N(\mu_a,s_a^2)$，有 $\mathbb{E}[\Phi(\lambda a)]=\Phi\bigl(\lambda\mu_a/\sqrt{1+\lambda^2s_a^2}\bigr)$。*提示*：将 $\Phi(\lambda a)$ 写成 $P(U\le\lambda a)$，其中 $U$ 是独立的标准正态变量。由此推出缓和预测 $\operatorname{sigmoid}\bigl(\mu_a/\sqrt{1+\pi s_a^2/8}\bigr)$ 介于 $\operatorname{sigmoid}(\mu_a)$ 与 $1/2$ 之间。
    1. 使用 `theta_map` 和 `laplace_cov` 计算 $x_\star\in\{-3,2,7\}$ 处的缓和预测，并与程序打印出的代入值和后验预测值比较。
    1. 在相同输入处计算三个量：代入预测 $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$、后验均值处的预测 $\operatorname{sigmoid}(\mathbf z_\star^\top\mathbb{E}[\boldsymbol\theta\mid\mathcal D])$，以及后验预测 $\mathbb{E}[\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)\mid\mathcal D]$。从众数到均值、从均值到平均这两步中，哪一步将预测推离 $1/2$，哪一步将其拉向该值？为什么两步在 $x_\star=2$ 处都很小，而在 $x_\star=-3$ 或 $x_\star=7$ 处却不小？这对使用 Laplace 近似来缓和过度自信预测意味着什么？
   :exlabel:`ex_mdl-bayesian-computation-moderated-predictions`

<!--en:c3417d5d-->
1. [code] **预测权重 ESS**。● 根据正文的命题，随着抽样数 $N$ 增大，$N_{\mathrm{eff}}/N$ 趋近于 $(\mathbb{E}_q[w])^2/\mathbb{E}_q[w^2]$。
    1. 设一维归一化目标分布为 $\mathcal N(\mu,s_p^2)$，提议分布为 $\mathcal N(\nu,s_q^2)$，并记 $r=s_q/s_p$。证明当 $s_q^2>s_p^2/2$ 时，

       $$\frac{\mathbb{E}_q[w^2]}{(\mathbb{E}_q[w])^2}=\frac{r^2}{\sqrt{2r^2-1}}\exp\!\left(\frac{(\mu-\nu)^2}{2s_q^2-s_p^2}\right),$$

       而当 $s_q^2\le s_p^2/2$ 时该比值为无穷大。当 $\mu=\nu$ 时，哪个 $r$ 使该比值最小？
    1. 用具有网格均值和标准差的独立高斯分布近似后验（忽略相关性），使比值按坐标分解。预测 20,000 次先验提议抽样的 ESS，并与打印值比较。对 $\tau=0.5$ 和 $\tau=10$ 的先验提议重复这一过程：在模型代码单元中将 `prior_var` $=\tau^2$，重新运行至重要性采样单元，对比预测值与实测值。公式中的哪一因子导致过窄的先验成为糟糕的提议，哪一因子又导致过宽的先验成为糟糕的提议？
    1. 在同一近似下，对于你的运行结果，提议 $\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},0.3\,\mathbf I)$ 在哪些坐标上具有无穷大的权重方差？以 5,000 次抽样运行十次，记录 ESS、最大归一化权重和估计的后验均值。为什么单次运行得出看似合理的估计值，并不能证明提议是合适的？
    1. 从先验进行拒绝采样时，以概率 $L(\boldsymbol\theta)/\max L$ 保留抽样，其中 $L$ 是似然函数，$\max L$ 是其在最大似然估计处的取值（对线性可分数据，为其上确界 1）。分别在你的数据集和样本量扩大十倍的数据集上测量接受率。从后验体积的角度解释接受率随 $n$ 的衰减，并将其与同一先验下重要性采样的 ESS 比例相比较。
   :exlabel:`ex_mdl-bayesian-computation-weight-ess`

<!--en:36facba3-->
1. [code] **估计证据**。● 设 $q$ 为归一化提议，令 $w=p(\mathcal D,\boldsymbol\theta)/q(\boldsymbol\theta)$，并对独立抽样 $\boldsymbol\theta_s\sim q$ 定义 $\hat Z_N=\frac1N\sum_{s=1}^Nw(\boldsymbol\theta_s)$。
    1. 证明 $\hat Z_N$ 是 $p(\mathcal D)$ 的无偏估计，且 $\mathbb{E}[\log\hat Z_N]\le\log p(\mathcal D)$。证明 $\mathbb{E}[\log\hat Z_1]$ 正是 $q$ 的 ELBO :eqref:`eq_mdl-bayes-vi-elbo`，且 $\mathbb{E}[\log\hat Z_N]$ 随 $N$ 单调不减 :cite:`Burda.Grosse.Salakhutdinov.2016`。
    1. 函数 `log_joint` 省略了二维先验的归一化常数 $-\log(2\pi\tau^2)$。补上该常数，并用三种方式计算 $\log p(\mathcal D)$：将网格上的密度求和并乘以网格单元面积、用 5,000 次 Laplace 提议抽样计算 $\hat Z_N$，以及用 Laplace 证据公式 $\log\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})+\log2\pi-\tfrac12\log\det\mathbf H$。Laplace 对 $p(\mathcal D)$ 的估计会偏低几个百分点（在 $\log p(\mathcal D)$ 上约低 $0.04$）。网格单元中看到的哪一后验特征解释了这一符号方向？
    1. 分别用 $10^5$ 次抽样估计 Laplace 近似与平均场拟合的 ELBO，并报告各自估计的 MCSE。由 :eqref:`eq_mdl-bayes-elbo-gap`，$\log p(\mathcal D)$ 与 $q$ 的 ELBO 之差等于 $D_{\textrm{KL}}(q\|p(\cdot\mid\mathcal D))$。按这一散度比较两个高斯近似。
   :exlabel:`ex_mdl-bayesian-computation-evidence`

<!--en:7397c8b0-->
1. [code] **双峰后验**。● 按 $y_i\sim\mathcal N(\theta^2,1)$（真值 $\theta=1$）抽取 50 个观测值，对 $\theta$ 施加先验 $\mathcal N(0,4)$。似然函数仅通过 $\theta^2$ 依赖 $\theta$，正如同 $\tanh$ 隐藏单元的输入权重、偏置和输出权重同时翻转符号时神经网络损失不变一样。因此后验在 $\theta\mapsto-\theta$ 下是对称的。
    1. 在一维网格上计算后验分布。报告 $\mathbb{E}[\theta\mid\mathcal D]$、$\mathbb{E}[\theta^2\mid\mathcal D]$，以及 $\theta=0$ 处后验密度与众数处后验密度的比值。
    1. 证明最小化前向散度 $D_{\textrm{KL}}(p\|q)$ 的高斯分布与 $p$ 具有相同的均值和方差。对于当前后验，该高斯分布把众数放在何处？该点在 $p$ 下有多合理？
    1. 拟合三种局部近似：正众数处的 Laplace 近似、从 $m=0.5$ 出发通过变分单元 ELBO 上升拟合的一维高斯分布，以及从 $\theta\in\{0.5,1,1.5,2\}$ 出发、提议标准差为 $0.2$ 的四条 Metropolis 链。随后改从 $\theta\in\{-2,-0.5,0.5,2\}$ 重新运行这四条链。哪些方法只报告了单个众数？对于每次运行，哪些诊断指标（链的分裂 $\widehat R$ 与 ESS，变分拟合的 ELBO）暴露了这一问题？
    1. 单峰近似仍然能正确估计哪些后验期望？具有 $h$ 个 $\tanh$ 隐藏单元的网络对每个单元都有本题的符号翻转对称性，此外还有隐藏单元的 $h!$ 种排列（练习 :exref:`ex_mdl-maximum-likelihood-relu-symmetries`）。在各向同性高斯先验下，其后验中一个众数有多少个等价副本？这对用本节任一方法近似神经网络后验有何启示？
   :exlabel:`ex_mdl-bayesian-computation-two-modes`

<!--en:c17f3a86-->
1. [code] **逻辑回归后验的尾部**。●● 重要性采样的中心极限定理要求权重具有有限二阶矩。重要性单元中的 Laplace 提议通常能达到很高的 ESS。全题中，设后验 :eqref:`eq_mdl-bayes-logistic-posterior` 中的先验方差为 $\tau^2=$ `prior_var` $=4$。
    1. 固定单位向量 $\mathbf v$，令 $\boldsymbol\theta=t\mathbf v$。证明当 $t\to\infty$ 时，:eqref:`eq_mdl-bayes-logistic-posterior` 中的对数似然等于 $-c(\mathbf v)t+O(1)$，其中 $c(\mathbf v)$ 是所有满足 $y_i=1$ 且 $\mathbf z_i^\top\mathbf v<0$，或 $y_i=0$ 且 $\mathbf z_i^\top\mathbf v>0$ 的观测上 $|\mathbf z_i^\top\mathbf v|$ 之和。对于哪些数据集，对任意 $\mathbf v$ 都有 $c(\mathbf v)>0$？
    1. 由此推出：当高斯提议 $\mathcal N(\mathbf m,\mathbf S)$ 的矩阵 $\mathbf S$ 存在小于 $\tau^2/2$ 的特征值时，$\mathbb{E}_q[w^2]=\infty$；而当 $\mathbf S$ 的所有特征值都大于 $\tau^2/2$ 时，$\mathbb{E}_q[w^2]<\infty$。重要性单元中的两个提议哪一个具有有限方差的权重？将此结论与把后验近似为高斯分布时练习 :exref:`ex_mdl-bayesian-computation-weight-ess`a 公式对 Laplace 提议给出的结论作比较。
    1. 沿 `laplace_cov` 的每个特征向量在两个方向上，找出从 $\boldsymbol\theta_{\mathrm{MAP}}$ 出发使 $\widetilde p^2/q$ 超过其在 $\boldsymbol\theta_{\mathrm{MAP}}$ 处取值所需的马氏距离。单次 Laplace 提议抽样落到那么远的概率有多大？请据此调和你刚才的结论与程序打印出的 ESS。
    1. :citet:`Geweke.1989` 在后验众数处用多元 Student-$t$ 近似构造重要性密度。使用自由度为 $3$、位置为 $\boldsymbol\theta_{\mathrm{MAP}}$、尺度矩阵为 `laplace_cov` 的 Student-$t$ 提议，证明其权重方差有限。在 20 次运行中，将它与 Laplace 提议在 ESS 和尾部概率 $P(\theta_1>\bar\theta_1+3s_1\mid\mathcal D)$ 的估计上进行比较（其中 $\bar\theta_1$ 和 $s_1$ 是斜率的网格均值和标准差；参考真值可在加宽一倍的网格上计算）。也请尝试正文中的防御性混合提议，并解释为什么其权重是有界的。
   :exlabel:`ex_mdl-bayesian-computation-posterior-tails`

<!--en:fcb38077-->
1. [code] **Langevin 提议**。●● Metropolis 调整的 Langevin 算法（MALA）提出 $\boldsymbol\theta'=\boldsymbol\theta+\tfrac{\epsilon^2}{2}\mathbf C\nabla\log\widetilde p(\boldsymbol\theta)+\epsilon\,\mathbf C^{1/2}\boldsymbol\xi$，其中 $\boldsymbol\xi\sim\mathcal N(\mathbf 0,\mathbf I)$，$\mathbf C$ 为预条件矩阵；取 $\mathbf C$ 为 Laplace 协方差 $\mathbf H^{-1}$，$\mathbf C^{1/2}$ 为其 Cholesky 因子。
    1. 写出提议密度 $g(\boldsymbol\theta'\mid\boldsymbol\theta)$ 以及接受规则 :eqref:`eq_mdl-bayes-mh` 中的 Hastings 因子。为什么该提议是不对称的？
    1. 利用 `grad_log_joint` 实现该采样器，并对 $\epsilon\in\{0.5,1,1.5\}$ 运行四条链。报告接受率、分裂 $\widehat R$ 和每次梯度求值的 ESS，并与随机游走每次对数联合密度求值的 ESS 比较。
    1. 去掉接受步骤后，该链即成为未调整的 Langevin 算法。在 $\epsilon=1$ 下运行它，并将其均值和标准差与网格结果对比。在离散化偏差与 蒙特卡洛 误差这两种误差中，Metropolis 步骤消除的是哪一种？
   :exlabel:`ex_mdl-bayesian-computation-mala`

<!--en:948b0387-->
[讨论](https://d2l.discourse.group/t/36833)

<!--en:814a7aa8-->
贝叶斯计算：Laplace 近似、重要性采样、MCMC 与变分推断<br>**后验预测 · Laplace 近似 · 重要性采样与 ESS · Metropolis–Hastings · 混合诊断 · 变分推断**

<!--en:97f05614-->
::: {.slide title="为何点估计在远离训练数据时失效"}

<!--en:25d9aa8a-->
[动机与核心问题]{.kicker}

<!--en:62ca0561-->
- **$n = 20$ 个点（$x_i \in [0, 4]$）上的一维 逻辑回归**：在训练范围内的 $x_\star = 2$ 处，MAP 代入预测（$0.524$）与后验平均（$0.529$）相差不到 $0.01$。

<!--en:977be4ff-->
- **数据之外相差数个数量级**：在 $x_\star = -3$ 处，合理参数向量的预测从 $4 \times 10^{-5}$ 横跨至 $0.09$。

<!--en:53f39350-->
- **罕见事件五倍偏移**：后验预测平均为 $0.019$——比 MAP 代入值（$0.0041$）高约 **$4.6\times$**，在数据外将对数几率曲线拉回零附近。

<!--en:22c18a96-->
::: {.slide title="后验预测与未归一化目标"}

<!--en:e8756717-->
[积分难题]{.kicker}

<!--en:251fba46-->
- **未归一化联合密度**：在贝叶斯 逻辑回归中，$\widetilde{p}(\boldsymbol{\theta}) = p(\mathcal{D} \mid \boldsymbol{\theta})p(\boldsymbol{\theta})$ 及其导数 $\nabla \log \widetilde{p}, \mathbf{H}(\boldsymbol{\theta})$ 可在 $O(n)$ 时间内求值。

<!--en:bd975028-->
- **$p(\mathcal{D})$ 如何消去**：因证据 $p(\mathcal{D}) = \int \widetilde{p}(\boldsymbol{\theta})\,d\boldsymbol{\theta}$ 不可解析求解，Laplace、重要性采样、MCMC 与 VI 全都只使用 $p(\mathcal{D})$ 自动约去的比值或差值。

<!--en:cd58bbd6-->
::: {.slide title="对数后验的斜率与曲率"}

<!--en:5d6bf713-->
[梯度与负 Hessian]{.kicker}

<!--en:d1c04b43-->
对 $\log \widetilde{p}(\boldsymbol{\theta})$ 关于 $\boldsymbol{\theta}$ 求导给出优化、Laplace 近似及梯度引导采样器所需的梯度与负 Hessian 矩阵：

<!--en:7ef297a2-->
- **残差驱动梯度**：每个观测 $i$ 沿 $\mathbf{z}_i$ 按预测误差 $y_i - p_i$ 成比例拉动 $\boldsymbol{\theta}$，而先验把 $\boldsymbol{\theta}$ 径向拉向原点。

<!--en:9a7d3ff3-->
- **不确定性加权曲率**：因 $p_i(1-p_i) \le 1/4$ 在 $p_i = 1/2$ 处取峰值，决策边界附近的样本对 $\mathbf{H}(\boldsymbol{\theta})$ 贡献最大曲率。

<!--en:78511512-->
- **严格对数凹性**：先验加上 $\tau^{-2}\mathbf{I}$，把 $\mathbf{H}(\boldsymbol{\theta})$ 的每个特征值至少抬到 $\tau^{-2} > 0$，因此即使在线性可分数据上，后验也具有唯一有限全局众数 $\boldsymbol{\theta}_{\mathrm{MAP}}$。

<!--en:1e3faa7b-->
::: {.slide title="Laplace 近似：众数处的高斯分布"}

<!--en:026901f8-->
[方法 1：局部二次拟合]{.kicker}

<!--en:f7086e65-->
- **在 $\boldsymbol{\theta}_{\mathrm{MAP}}$ 处二阶 Taylor 展开**：因 $\nabla \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) = \mathbf{0}$，记 $\mathbf{H} = \mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})$ 展开得：
  $$\log \widetilde{p}(\boldsymbol{\theta}) \approx \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) - \frac{1}{2}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})^\top \mathbf{H}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})$$

<!--en:b74c2367-->
- **取指数得高斯分布**：$p(\boldsymbol{\theta} \mid \mathcal{D}) \approx \mathcal{N}\bigl(\boldsymbol{\theta}_{\mathrm{MAP}},\, \mathbf{H}^{-1}\bigr)$。

<!--en:e2f8c750-->
- **对偏斜与边界视而不见**：在 $\mathrm{Gamma}(4,1) \propto \theta^3 e^{-\theta}$（$\theta > 0$）上，Laplace 在众数 $\theta = 3$ 处拟合 $\mathcal{N}(3, 3)$，错过真均值 $4$ 且把 $4.2\%$ 质量漏到 $\theta = 0$ 以下。

<!--en:3aeb3658-->
::: {.slide title="用 Newton 法计算 Laplace 近似"}

<!--en:e94df919-->
[代码求众数与曲率]{.kicker}

<!--en:7c718fac-->
从原点出发迭代十步 Newton 法 $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \mathbf{H}(\boldsymbol{\theta})^{-1}\nabla \log \widetilde{p}(\boldsymbol{\theta})$ 定位 $\boldsymbol{\theta}_{\mathrm{MAP}}$，一次矩阵求逆 $\mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})^{-1}$ 给出协方差：

<!--en:5b033b47-->
- **向原点收缩**：相比真实生成参数 $\boldsymbol{\theta}^\star = (-3.0, 1.5)$，先验把拟合众数 $\boldsymbol{\theta}_{\mathrm{MAP}} = (-2.14, 1.12)$ 拉向零。

<!--en:cad30328-->
- **强负相关（$\rho = -0.86$）**：由于全部训练输入 $x_i \in [0, 4]$ 为正，增大斜率 $\theta_1$ 必须降低截距 $\theta_0$，才能使决策边界 $-\theta_0/\theta_1 \approx 2$ 留在数据云内部。

<!--en:75d1c848-->
::: {.slide title="精确网格基准：偏斜令均值偏离众数"}

<!--en:42213f8e-->
[低维真值参考]{.kicker}

<!--en:c3981d84-->
当 $d = 2$ 时，在覆盖 $\boldsymbol{\theta}_{\mathrm{MAP}} \pm 7$ 倍 Laplace 标准差的 $241 \times 241$ 格点上计算 $\widetilde{p}(\boldsymbol{\theta})$ 可得精确基准：

<!--en:9cbe6d37-->
- **偏斜分离均值与众数**：一旦远离边界的点都以接近 $0$ 或 $1$ 的概率被分类，更陡的斜率依然合理，因此后验偏向更大斜率：真实均值斜率（$1.24$）比 MAP 斜率（$1.12$）高 $+0.25$ 个标准差。

<!--en:a9c6f4d2-->
- **维度灾难**：每轴 $m$ 个点的格点需要 $m^d$ 次求值（$2\text{D}$ 中 $241^2 \approx 5.8 \times 10^4$，而 $100\text{D}$ 中达 $241^{100} \approx 10^{238}$），网格积分仅能作为低维参照。

<!--en:74ceb86c-->
::: {.slide title="代入外推与后验预测外推对比"}

<!--en:e35d94ad-->
[预测缓和效应]{.kicker}

<!--en:7a59b12a-->
在 $x_\star \in \{-3, 2, 7\}$ 上比较 MAP 代入值 $\operatorname{sigmoid}(\mathbf{z}_\star^\top \boldsymbol{\theta}_{\mathrm{MAP}})$ 与精确网格后验预测，揭示参数不确定性如何缓和极端预测：

<!--en:a90ce13e-->
- **为何不确定性把预测拉向 $1/2$**：对负 logit $a = \mathbf{z}_\star^\top \boldsymbol{\theta} \ll 0$，$\operatorname{sigmoid}(a) \approx e^a$ 严格凸。由 Jensen 不等式 $\mathbb{E}[e^a] > e^{\mathbb{E}[a]}$：斜率较缓的模型在 $x_\star = -3$ 处给出大得多的概率，从而主宰后验平均。

<!--en:7ce15002-->
::: {.slide title="拆解 x = -3 处 1.51 奈特的预测偏移"}

<!--en:db89576e-->
[剖析对数概率]{.kicker}

<!--en:5591c3d6-->
- **二次方差抬升（$+2.87$ 奈特）**：高斯 logit $a \sim \mathcal{N}(\mu, s^2)$ 满足 $\log \mathbb{E}[e^a] = \mu + s^2/2$，将对数概率从 $-6.06$ 抬至 $-3.19$。

<!--en:893b8e82-->
- **三项反向修正（合计 $-1.36$ 奈特）**：众数到均值的偏斜（$-0.57$）、较短的上尾（$-0.47$）以及 sigmoid 饱和 $\operatorname{sigmoid}(a) < e^a$（$-0.32$），共同得出净 $+1.51$ 奈特（$4.6\times$）的抬升。

<!--en:3dd40e9e-->
::: {.slide title="拒绝采样与维度坍缩"}

<!--en:a3b4dd2b-->
[方法 2A：包络接受]{.kicker}

<!--en:8022ba7c-->
给定易处理的提议 $q(\boldsymbol{\theta})$ 与处处满足 $M q(\boldsymbol{\theta}) \ge \widetilde{p}(\boldsymbol{\theta})$ 的上包络常数 $M$，**拒绝采样**以概率 $a(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{M q(\boldsymbol{\theta})}$ 接受每次抽样 $\boldsymbol{\theta} \sim q$：

<!--en:7b4b33a5-->
- **无需知晓 $p(\mathcal{D})$ 的精确性**：被接受的样本精确服从 $\widetilde{p}(\boldsymbol{\theta})/p(\mathcal{D}) = p(\boldsymbol{\theta} \mid \mathcal{D})$，而未知证据仅决定边缘接受率 $\int \frac{\widetilde{p}(\boldsymbol{\theta})}{M}\,d\boldsymbol{\theta} = \frac{p(\mathcal{D})}{M}$。

<!--en:cdd573bd-->
- **随维度 $d$ 指数级坍缩**：因后验围绕 $\boldsymbol{\theta}^\star$ 沿全部 $d$ 个坐标各以 $n^{-1/2}$ 收缩，其相对先验的体积按 $n^{-d/2}$ 缩小（$9\text{H}, 4\text{T}$ 为 $30.5\%$ $\to$ $90\text{H}, 40\text{T}$ 为 $10\%$ $\to$ $900\text{H}, 400\text{T}$ 为 $3\%$）。

<!--en:e028ef08-->
::: {.slide title="自归一化重要性采样"}

<!--en:f0912c34-->
[方法 2B：为全部抽样重新加权]{.kicker}

<!--en:5e6ce204-->
**重要性采样**不丢弃任何提议，而是保留每次抽样 $\boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_N \sim q$ 并按未归一化比值 $w(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{q(\boldsymbol{\theta})}$ 加权：

<!--en:3c3fd87d-->
其中 $\bar{w}_s = \frac{w_s}{\sum_{r=1}^N w_r}$ 为自归一化权重（经 log-sum-exp 稳定计算），且 $\mathbb{E}_q[w] = p(\mathcal{D})$ 在比值中消去：

<!--en:da80690f-->
::: {.slide title="有效样本量与卡方散度"}

<!--en:a19461e1-->
[诊断权重退化]{.kicker}

<!--en:af76ffe2-->
- **有效样本量（ESS）**：当单个样本独占几乎全部权重时，$N$ 个加权样本只顶一个。ESS 通过归一化权重 $\bar{w}_s$ 量化这一效应：
  $$N_{\mathrm{eff}} = \frac{1}{\sum_{s=1}^N \bar{w}_s^2}$$

<!--en:e9f691e7-->
- **大样本极限**：当 $N \to \infty$ 时，$\frac{N_{\mathrm{eff}}}{N} \to \frac{(\mathbb{E}_q[w])^2}{\mathbb{E}_q[w^2]} = \frac{1}{1 + \chi^2(p \,\|\, q)} \ge \frac{p(\mathcal{D})}{M}$，永远胜过拒绝采样（硬币上 $42.0\%$ 对比 $30.5\%$）。

<!--en:cb2c40e0-->
- **未见质量隐患**：经验 ESS 只度量观测样本间的权重不均，无法判断 $q$ 是否覆盖了 $p$ 的所有众数。

<!--en:a37cafea-->
::: {.slide title="陷阱：轻尾与无穷权重方差"}

<!--en:c609fb25-->
[逻辑回归上的提议尾部]{.kicker}

<!--en:caac2a71-->
在 logistic 后验上对比宽广的高斯先验（$N = 20{,}000$）与瞄准后验的 Laplace 高斯（$N = 5{,}000$），暴露出一条关键尾部隐患：

<!--en:6175c610-->
- **为何 Laplace 提议的权重方差无穷大（$\mathbb{E}_q[w^2] = \infty$）**：沿任意射线 $\boldsymbol{\theta} = t\mathbf{v}$，logistic 对数似然仅随 $t$ 线性衰减，因此后验尾部呈带*先验*方差 $\tau^2 = 4$ 的高斯衰减。结果只要提议协方差 $\mathbf{S}$ 的最小特征值满足 $\lambda_{\min}(\mathbf{S}) \le \tau^2/2 = 2$，就有 $\int (\widetilde{p}^2 / q)\,d\boldsymbol{\theta} = \infty$。

<!--en:5e3560f9-->
- **防御性修复**：Laplace 的两个特征值（$1.17$ 与 $0.05$）均低于 $2$，会在重复运行中偶发灾难性 ESS 坍塌。改用更重尾的 **Student-$t$ 提议**或**防御性混合** $q = 0.9\,\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1}) + 0.1\,\text{prior}$ 可保证权重有界 $w \le 10$。

<!--en:0068e53c-->
::: {.slide title="马尔可夫链蒙特卡洛与 Metropolis 法则"}

<!--en:c229cc50-->
[方法 3：局部随机游走]{.kicker}

<!--en:dcfb7a04-->
- **平稳马尔可夫链**：MCMC 不依赖单个全局提议 $q$，而是构造使后验保持不变的转移核 $T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})$：$\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$。

<!--en:a5f7adb9-->
- **Metropolis–Hastings 接受概率**：从状态 $\boldsymbol{\theta}$ 提议 $\boldsymbol{\theta}' \sim g(\cdot \mid \boldsymbol{\theta})$，并以如下概率接受：
  $$\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\!\left(1,\, \frac{\widetilde{p}(\boldsymbol{\theta}')\,g(\boldsymbol{\theta} \mid \boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})\,g(\boldsymbol{\theta}' \mid \boldsymbol{\theta})}\right)$$

<!--en:f10761b5-->
- **证据在比值中消去**：对对称提议 $g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}) = g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$，上坡移动（$\widetilde{p}' \ge \widetilde{p}$）总是接受，下坡移动以概率 $\widetilde{p}'/\widetilde{p}$ 接受。

<!--en:a8090c4d-->
::: {.slide title="为何被拒绝的提议必须重复当前状态"}

<!--en:35279e42-->
[两状态 Metropolis 算例]{.kicker}

<!--en:a61d3d6e-->
- **目标 $\pi = (1/4, 3/4)$ 配交换提议**：当提议总是建议*另一个*状态时，$1 \to 2$ 为上坡（$\widetilde{p}_2/\widetilde{p}_1 = 3 \implies \alpha = 1$），而 $2 \to 1$ 为下坡（$\alpha = 1/3$）。

<!--en:b3238733-->
- **平稳性检验**：转移矩阵 $\mathbf{T} = \begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix}$ 保持 $\pi$ 不变：
  $$\bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)\begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix} = \bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)$$

<!--en:fc257f5c-->
- **为何重复至关重要**：自环 $T_{22} = 2/3$ 记录了状态 $2$ 上被拒绝的移动。若丢弃拒绝，序列只会交替 $2, 1, 2, 1$ 并收敛到 $(1/2, 1/2)$。

<!--en:b95ceddc-->
::: {.slide title="细致平衡保证后验平稳性"}

<!--en:06ec9fa2-->
[MCMC 基本定理]{.kicker}

<!--en:07795ef0-->
- **Metropolis–Hastings 下的对称通量**：对 $\boldsymbol{\theta}' \ne \boldsymbol{\theta}$，$\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\bigl\{\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}),\, \pi(\boldsymbol{\theta}')g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\bigr\}$。

<!--en:116f41e8-->
- **细致平衡 $\implies$ 平稳性**：两边对 $\boldsymbol{\theta}$ 积分即得 $\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$。

<!--en:46959de6-->
::: {.slide title="用 NumPy 实现预条件 Metropolis"}

<!--en:8c47a1bc-->
[Cholesky 缩放随机游走]{.kicker}

<!--en:cf3d44b6-->
用 Laplace 协方差的 Cholesky 因子 $\mathbf{L}\mathbf{L}^\top = \mathbf{H}^{-1}$ 塑造局部高斯提议 $\boldsymbol{\theta}' = \boldsymbol{\theta} + s\mathbf{L}\boldsymbol{\epsilon}$，使随机游走与后验的 $-0.86$ 相关性对齐：

<!--en:38f91ca2-->
从过分散起点 $\boldsymbol{\theta}_{\mathrm{MAP}} + 2\mathbf{L}\boldsymbol{\epsilon}$ 启动 $4$ 条链，尺度取 $s = 1.1$ 并丢弃 $2{,}000$ 步预热，接受率约为 $50\%$：

<!--en:94435a23-->
::: {.slide title="MCMC 混合与精度的三项诊断"}

<!--en:3df29087-->
[分裂 R-Hat、自相关时间与 MCSE]{.kicker}

<!--en:7062ad56-->
由于马尔可夫链状态存在序列相关且起点偏离平衡态，每次 MCMC 运行都需要三项定量检查：

<!--en:da5e69cc-->
- **1. 分裂 $\widehat{R}$（潜在尺度缩减因子）**：将 $c$ 条长为 $N$ 的链各拆为两半得 $2c$ 条长为 $N/2$ 的半链，比较链间方差 $B$ 与平均链内方差 $W$：
  $$\widehat{R} = \sqrt{\frac{\frac{N-1}{N}W + \frac{1}{N}B}{W}} \qquad (\text{require } \widehat{R} < 1.01)$$

<!--en:ff766be4-->
- **2. 积分自相关时间 $\kappa$ 与 $N_{\mathrm{eff}}$**：以滞后 $k$ 自相关 $\rho_k$ 定义 $\kappa = 1 + 2\sum_{k \ge 1} \rho_k$，统计多少相关步折合一次独立抽样，得 $N_{\mathrm{eff}} = \frac{cN}{\kappa}$。对 AR(1) 链 $x_t = \phi x_{t-1} + \varepsilon_t$，$\rho_k = \phi^k \implies \kappa = \frac{1+\phi}{1-\phi}$（$\phi = 0.9 \implies \kappa = 19$；$\phi = 0.99 \implies \kappa = 199$）。

<!--en:4cbf736e-->
- **3. 蒙特卡洛标准误（MCSE）**：由马尔可夫链中心极限定理，链均值的标准误为 $\mathrm{MCSE} = \frac{\hat{\sigma}_{\mathrm{post}}}{\sqrt{N_{\mathrm{eff}}}}$。

<!--en:c9233858-->
::: {.slide title="在 逻辑回归后验上验证 MCMC 收敛"}

<!--en:961ad551-->
[诊断与轨迹图实战]{.kicker}

<!--en:8723366f-->
- **健康混合**：分裂 $\widehat{R} \le 1.002$，且 $4$ 条链在轨迹图中紧密交织。

<!--en:b8e5d5fc-->
- **校准良好的不确定性**：$\rho_1 \approx 0.80$ 对应 $\kappa \approx 10$（$40{,}000$ 步中 $N_{\mathrm{eff}} \approx 4{,}000$），MCMC 均值落在精确网格均值 $\sim 1\ \mathrm{MCSE}$ 以内。

<!--en:d8b5a917-->
::: {.slide title="恰到好处的提议尺度与梯度引导"}

<!--en:42d26c77-->
[步长权衡]{.kicker}

<!--en:e1137f85-->
为何单看接受率永不足以认证收敛？在极端提议尺度 $s = 0.05$ 与 $s = 10$ 下重跑 $4$ 条链，暴露出两种失效模式：

<!--en:048c27f1-->
- **步长过小（$s = 0.05$，接受率 $97\%$）**：几乎每步都被接受，但随机游走扩散极慢，导致 $\widehat{R} > 1.04$ 且 $40{,}000$ 步仅产出 $\sim 40$ 个有效抽样。

<!--en:0070a280-->
- **步长过大（$s = 10$，接受率 $2\%$）**：提议几乎总跳进低密度尾部而被拒绝，使链连续几十步停留在同一状态。

<!--en:90fa679c-->
- **高维缩放与 Langevin 动力学**：随机游走 Metropolis 需要 $O(1/d)$ 的提议方差（目标接受率 $23.4\%$），而 **Langevin 提议** $\boldsymbol{\theta}' = \boldsymbol{\theta} + \frac{\epsilon^2}{2}\mathbf{C}\nabla\log\widetilde{p}(\boldsymbol{\theta}) + \epsilon\mathbf{C}^{1/2}\boldsymbol{\xi}$ 借助梯度漂移主动上坡。

<!--en:23b839cc-->
::: {.slide title="变分推断：借优化完成积分"}

<!--en:166a35ac-->
[方法 4：参数化 ELBO 最大化]{.kicker}

<!--en:540c1792-->
**变分推断**（VI）不抽取相关样本，而是选定易处理的密度族 $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ 并优化 $\boldsymbol{\psi}$ 以最小化到后验的 KL 散度。将 $\boldsymbol{\theta}$ 视为 §{sec_mdl-latent-em-elbo} ELBO 恒等式中的隐变量，得：

<!--en:ff6de8bc-->
- **未知证据消去**：因 $\log p(\mathcal{D})$ 不依赖 $\boldsymbol{\psi}$，可计算的 ELBO $\mathcal{L}(\boldsymbol{\psi})$ 每提升 $1$ 奈特，就使 $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\cdot \mid \mathcal{D}))$ 精确下降 $1$ 奈特。

<!--en:6652d74c-->
- **重参数化梯度**：写 $\boldsymbol{\theta} = \mathbf{m} + \mathbf{s} \odot \boldsymbol{\epsilon}$（$\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$）把 $\boldsymbol{\psi} = (\mathbf{m}, \log\mathbf{s})$ 移进 $\log \widetilde{p}$ 内部，给出低方差无偏随机梯度 $\nabla_{\mathbf{m}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p}]$ 与 $\nabla_{\log\mathbf{s}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p} \odot \mathbf{s} \odot \boldsymbol{\epsilon}] + \mathbf{1}$。

<!--en:f9404cd1-->
::: {.slide title="反向 KL（寻峰）与前向 KL 对比"}

<!--en:5ee82e8f-->
[KL 散度的不对称性]{.kicker}

<!--en:e3ada351-->
- **反向 KL（$D_{\mathrm{KL}}(q \,\|\, p) = \int q \log\frac{q}{p}$，VI 所用）**：凡 $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx 0$ 且 $q(\boldsymbol{\theta}) > 0$ 处均发散至 $+\infty$。这种**迫零**（寻峰）惩罚迫使 $q$ 锁定单一众数并低估支撑宽度。

<!--en:3615bacf-->
- **前向 KL（$D_{\mathrm{KL}}(p \,\|\, q) = \int p \log\frac{p}{q}$）**：凡 $p > 0$ 且 $q \approx 0$ 处发散。这种**覆盖质量**惩罚迫使 $q$ 跨越所有众数（把峰值放在空谷中），且需要计算难处理的 $p$ 下期望。

<!--en:038c5e34-->
::: {.slide title="为何平均场 VI 会低估后验不确定性"}

<!--en:577f4f42-->
[条件方差与边缘方差对比]{.kicker}

<!--en:7cecf3a6-->
- **相关高斯上的平均场定理**：当 $p = \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Lambda}^{-1})$ 具有精度矩阵 $\boldsymbol{\Lambda}$ 与相关性 $\rho$ 时，在因式分解高斯 $q = \mathcal{N}(\mathbf{m}, \operatorname{diag}(\mathbf{s}^2))$ 上最小化 $D_{\mathrm{KL}}(q \,\|\, p)$ 得 $\mathbf{m} = \boldsymbol{\mu}$ 且：
  $$s_j^2 = \frac{1}{\Lambda_{jj}} = \sigma_j^2(1 - \rho^2)$$

<!--en:28f54ae1-->
- **切片宽度与投影宽度**：因轴对齐椭圆无法倾斜，反向 KL 将每个 $s_j$ 收缩 $\sqrt{1 - \rho^2}$ 倍（$\rho = -0.86$ 时为 $0.51\times$）以避开低密度角落：

<!--en:69546134-->
::: {.slide title="在斜率边缘分布上比较各类近似"}

<!--en:ffafbd96-->
[并排对比]{.kicker}

<!--en:28a3740b-->
- **Metropolis（直方图）**：忠实还原精确网格边缘分布，包括右偏形态与真实宽度。

<!--en:2cfd0af2-->
- **Laplace（橙色）**：中心位于 MAP 众数（$1.12$），处于后验均值（$1.24$）左侧，且偏窄 $4\%$。

<!--en:6c1b5082-->
- **平均场 VI（绿色）**：准确捕捉后验均值（$1.22$），但将真实边缘宽度收缩了一半（$s_1 = 0.25$ 对比 $0.48$），并假设 $\rho = 0$。

<!--en:d2a43501-->
::: {.slide title="概念检验：贝叶斯计算"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:1359b166-->
1. **自相关与有效样本量**：一条预热后长度为 $N = 19{,}000$ 步的 MCMC 链表现得像滞后 1 阶自相关为 $\phi = 0.90$ 的 AR(1) 过程。它的积分自相关时间 $\kappa$ 是多少？这条链相当于多少个独立样本？

<!--en:d6f28c6e-->
2. **诊断 $97\%$ 的接受率**：为什么接受率为 $97\%$ 的 Metropolis 随机游走几乎肯定未能充分探索后验？哪些诊断指标会暴露这一失效？

<!--en:b5c9e527-->
3. **平均场方差收缩**：一个 $2\text{D}$ 高斯后验的边缘标准差为 $(\sigma_1, \sigma_2) = (2.0, 1.0)$，相关性为 $\rho = -0.80$。平均场变分推断最终会收敛到怎样的标准差 $(s_1, s_2)$？

<!--en:557b98b6-->
**解答**：

<!--en:5fc2f7e8-->
1. $\kappa = \frac{1 + \phi}{1 - \phi} = \frac{1.90}{0.10} = 19$，因此 $N_{\mathrm{eff}} = \frac{19{,}000}{19} = 1{,}000$ 个独立样本（将 蒙特卡洛 标准误缩减 $\sqrt{1000} \approx 31.6$ 倍，而非 $\sqrt{19000} \approx 137.8$ 倍）。

<!--en:c947eb0e-->
2. $97\%$ 的接受率意味着提议步长极小（$s \ll 1$），链只能以扩散方式缓慢蠕动；**分裂 $\widehat{R} \gg 1.01$** 和极小的 **$N_{\mathrm{eff}}$** 会立刻暴露这种缓慢混合。

<!--en:14803730-->
3. 由 $s_j = \sigma_j\sqrt{1 - \rho^2}$ 及 $\sqrt{1 - (-0.80)^2} = \sqrt{0.36} = 0.60$，平均场 VI 收敛到 $(s_1, s_2) = (1.20, 0.60)$——将边缘不确定性低估了 $40\%$。

<!--en:9e36a305-->
::: {.slide title="小结：贝叶斯计算方法"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:bbc2f3a5-->
| 方法 | 后验表示形式 | 归一化常数 $p(\mathcal{D})$ 如何抵消 | 主要诊断指标 | 典型失效模式 |

<!--en:4222d812-->
| **Laplace 近似** | 众数处的 $\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1})$ | 加性常数 $\log p(\mathcal{D})$ 在 $\nabla, \nabla^2$ 中消去 | 与 MCMC 样本对比 | 遗漏偏度、重尾、边界、多峰性 |

<!--en:bb29db69-->
| **拒绝采样** | 独立精确抽样 | 仅出现在接受率 $p(\mathcal{D})/M$ 中 | 经验接受率 | 接受率按 $n^{-d/2}$ 坍缩；需全局上界 $M$ |

<!--en:ca3ca017-->
| **重要性采样** | 加权抽样 $(\boldsymbol{\theta}_s, \bar{w}_s)$ | 在自归一化比值 $\frac{\sum w_s h_s}{\sum w_s}$ 中抵消 | 权重 ESS $1/\sum \bar{w}_s^2$ 与最大权重 | 若 $q$ 尾部轻于 $p$，权重方差无穷大 |

<!--en:3f9cbf21-->
| **Metropolis–Hastings** | 相关的马尔可夫链状态 | 在接受率 $\frac{\widetilde{p}(\boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})}$ 中抵消 | 分裂 $\widehat{R} < 1.01$、ESS $cN/\kappa$、MCSE | 高 $d$ 维随机游走混合慢；受困于单峰 |

<!--en:11f74953-->
| **变分推断** | 优化后的参数族 $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ | 将 ELBO $\mathcal{L}(\boldsymbol{\psi})$ 平移固定常数 | 与 MCMC / 留出集 NLL 对比 | 寻峰的反向 KL；平均场将标准差收缩 $\sqrt{1-\rho^2}$ 倍 |
