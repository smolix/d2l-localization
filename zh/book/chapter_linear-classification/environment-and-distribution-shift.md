<!--en:83fb8e63-->
# 环境与分布偏移

<!--en:54e53241-->
:numref:`chap_classification_generalization` 中的每一条保证都建立在一个隐含前提之上：部署数据与训练集、测试集来自完全相同的分布。现实世界不断打破这一假设。扫描仪和相机会升级换代，季节性流感一夜之间就会改变患病率，地方俚语也在持续演变；更糟的是，部署模型*本身*就可能促使人群改变行为。假设银行从历史记录中发现穿牛津鞋的贷款申请人比穿运动鞋的更常按时还款，于是部署了一个“批准牛津鞋、拒绝运动鞋”的分类器；不出几周，所有申请人都会穿着牛津鞋上门，而实际的违约率纹丝不动——这正是 *Goodhart 定律*（Goodhart's law）的经典案例：当一个统计相关指标成为决策目标时，它就不再是有效的相关指标。

<!--en:ef31390f-->
本节研究如何检测并校正*源分布*（source distribution）$p_S(\mathbf{x}, y)$（拥有带标签的训练数据）与*目标分布*（target distribution）$p_T(\mathbf{x}, y)$（仅观测到无标签的部署输入 $\mathbf{x}$）之间的分布偏移。我们按联合分布中保持不变的因子梳理三种经典的被动偏移类型，推导并实现*重要性加权协变量偏移校正*与*混淆矩阵标签偏移校正*，最后讨论概念偏移与反馈循环。

<!--en:97a1eb6d-->
## 分布偏移的类型

<!--en:5723e1f6-->
如果没有*某种*连接 $p_S(\mathbf{x}, y)$ 与 $p_T(\mathbf{x}, y)$ 的结构假设，适应无标签目标域在数学上是不可能的：如果 $p_T(\mathbf{x}) = p_S(\mathbf{x})$ 保持不变，而猫和狗的标签在一夜之间悄然互换（$p_T(y = \textrm{cat} \mid \mathbf{x}) = p_S(y = \textrm{dog} \mid \mathbf{x})$），任何只看无标签目标图像的算法都不可能察觉这种互换。

<!--en:0a5eae36-->
每个联合分布都可以按两种方式分解：

<!--en:de79d1b2-->
固定其中一个条件因子、令边缘分布发生漂移，就定义了三种经典的分布偏移情形（:numref:`fig_mdl-clf-shift-types`）：

<!--en:47945c8c-->
| 偏移类型 | 变化量 | 不变量 | 自然因果场景 |

<!--en:969d4dfb-->
| **协变量偏移** | $p(\mathbf{x})$ | $p(y \mid \mathbf{x})$ | 特征 $\mathbf{x}$ 导致标签 $y$ |

<!--en:a0c7d4b4-->
| **标签偏移** | $p(y)$ | $p(\mathbf{x} \mid y)$ | 标签 $y$ 导致特征 $\mathbf{x}$ |

<!--en:beed80f0-->
| **概念偏移** | $p(y \mid \mathbf{x})$ | 通常为 $p(\mathbf{x})$ | 标签定义随时间或空间漂移 |

<!--en:a10b7c61-->
![一维输入 $x$ 与二分类下的三种分布偏移情形（上：源分布 $p_S$；下：目标分布 $p_T$；虚线：最优决策边界）。协变量偏移移动 $p(x)$，但保持 $p(y \mid x)$ 和真实边界不变；标签偏移改变类别先验 $p(y)$ 而保持 $p(x \mid y)$ 不变（使贝叶斯边界向较罕见类别移动）；概念偏移直接改变 $p(y \mid x)$。](../img/mdl-clf-shift-types.svg)

<!--en:02b268f9-->
### 协变量偏移、标签偏移与概念偏移

<!--en:14b9ab62-->
1. **协变量偏移**（$p(y \mid \mathbf{x})$ 不变）：当 $\mathbf{x}$ 导致 $y$ 时自然出现。假设我们在真实照片（:numref:`fig_cat-dog-train`）上训练猫狗分类器，再部署到卡通图像（:numref:`fig_cat-dog-test`）上。卡通猫依然是猫（$p(y \mid \mathbf{x})$ 未变），但边缘输入分布 $p(\mathbf{x})$ 已移入像素空间的新区域。尽管真实的贝叶斯边界没有移动，在源照片上拟合的误设定或容量受限模型会把准确率集中在 $p_S(\mathbf{x})$ 稠密的区域，而在 $p_T(\mathbf{x})$ 所在区域严重失灵。

<!--en:883103e9-->
2. **标签偏移**（$p(\mathbf{x} \mid y)$ 不变）：当 $y$ 导致 $\mathbf{x}$ 时自然出现。例如疾病导致症状，流感爆发期间流感的患病率 $p(y)$ 激增，但流感患者的症状分布 $p(\mathbf{x} \mid y)$ 保持不变。由贝叶斯定理，$p(y \mid \mathbf{x}) \propto p(\mathbf{x} \mid y)\,p(y)$，因此类别先验的变化会移动最优决策边界。校正标签偏移只需估计 $q$ 个类别先验比值，而无须估计高维输入 $\mathbf{x}$ 上的密度比。

<!--en:d27cd01c-->
3. **概念偏移**（$p(y \mid \mathbf{x})$ 变化）：标签本身的含义随地域或时间改变，例如美国各县对碳酸软饮料的不同叫法（:numref:`fig_popvssoda`）、不断修订的诊断标准或季节性购物意图。

<!--en:9dd3d137-->
![猫狗分类的源训练图像：真实照片（插图来源：Lafeez Hossain / 500px / Getty Images；ilkermetinkursova / iStock / Getty Images Plus；GlobalP / iStock / Getty Images Plus；Musthafa Aboobakuru / 500px / Getty Images）。](../img/cat-dog-train.png)

<!--en:8426f49e-->
![猫狗分类的目标部署图像：卡通画（插图来源：SIBAS_minich / iStock / Getty Images Plus；Ghrzuzudu / iStock / Getty Images Plus；id-work / DigitalVision Vectors / Getty Images；Yime / iStock / Getty Images Plus）。](../img/cat-dog-test.png)

<!--en:77daf79b-->
![地域概念偏移：美国各县对含糖碳酸饮料最常用的称呼（“pop”“soda”或“coke”）（CC-BY：Alan McConchie，PopVsSoda.com）。](../img/popvssoda.png)

<!--en:8bbdf031-->
## 协变量偏移校正

<!--en:2dbf84a4-->
### 重要性权重

<!--en:7dbd49dc-->
部署时我们希望最小化*目标风险*（target risk）$R_T[f] = \mathbb{E}_{(\mathbf{x}, y) \sim p_T}[l(f(\mathbf{x}), y)]$。在协变量偏移（$p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$）下，只要源分布的支集覆盖目标分布（凡 $p_T(\mathbf{x}) > 0$ 处均有 $p_S(\mathbf{x}) > 0$），通过同时乘除以 $p_S(\mathbf{x})$ 即可将目标风险改写为*源分布*上的期望 :cite:`Shimodaira.2000`：

<!--en:7e4604f3-->
其中 $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ 为输入 $\mathbf{x}$ 的*重要性权重*（importance weight）。在 $n$ 个带标签源样本上近似 :eqref:`eq_covariate-shift-identity`，就得到*加权经验风险最小化*（weighted empirical risk minimization）：

<!--en:6c77d41e-->
注意为什么*支集重叠*（support overlap，凡 $p_T(\mathbf{x}) > 0$ 处均有 $p_S(\mathbf{x}) > 0$）不可或缺：如果一家医疗初创公司从老年患者采集患病血样，而健康对照组全部采自 20 岁的大学生，任何重加权都无法在 $p_S(\mathbf{x}) = 0$ 的区域凭空造出老年健康对照样本。即便支集重叠，右尾的极端比值（:numref:`fig_mdl-clf-density-ratio`）也可能导致极少数样本主导求和，使*有效样本量*（effective sample size）$n_{\textrm{eff}} = (\sum_i \beta_i)^2 / \sum_i \beta_i^2$ 骤降；将权重截断到上限 $\min(\beta_i, c)$ 可以用微小偏差换取大得多的 $n_{\textrm{eff}}$。

<!--en:9794efd0-->
![源密度 $p_S = \mathcal{N}(0, 1)$ 与偏移后的目标密度 $p_T = \mathcal{N}(2, 1)$（上），以及对应的对数坐标重要性权重 $\beta(x_1) = p_T(x_1)/p_S(x_1) = e^{2x_1 - 2}$ 与截断阈值 $c = 5$（下）。](../img/mdl-clf-density-ratio.svg)

<!--en:6d35b765-->
### 用域分类器估计权重

<!--en:35625807-->
如何在不分别估计高维密度 $p_S$ 和 $p_T$ 的情况下估计 $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$？将 $n$ 个源输入（赋予域标签 $z = 0$）与 $m$ 个无标签目标输入（赋予域标签 $z = 1$）合并，训练一个二元逻辑回归*域分类器*（domain classifier）$P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$，其 logit 为 $h(\mathbf{x})$。由贝叶斯定理，

<!--en:c38897ee-->
省去常数因子 $n/m$（它只缩放目标函数而不改变极小点），只需用 $\beta_i = \exp(h(\mathbf{x}^{(i)}))$（或 $\min(\exp(h(\mathbf{x}^{(i)})), c)$）对每个源样本加权即可。

<!--en:d96af1fd-->
域分类器还有第二个用途：判断是否存在需要校正的偏移。如果 $p_T(\mathbf{x}) = p_S(\mathbf{x})$，源输入与目标输入无法区分，域分类器在未用于训练的合并输入上准确率停留在随机猜测水平（$n = m$ 时为 $1/2$）。因此，准确率明显高于随机水平就是输入发生偏移的证据；这一检验称为*分类器双样本检验*（classifier two-sample test）:cite:`Lopez-Paz.Oquab.2017`。标签偏移的检测代价更低：在无标签目标输入上运行已部署分类器，比较各类别的预测频率与源验证集上的对应频率即可。上线系统应当同时监控这两项指标，因为偏移必须先被发现才能校正。

<!--en:d6423074-->
### 二维示例

<!--en:75ff9b02-->
下面看一个二维问题，观察域分类器重加权如何挽救线性分类器：设 $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$，$p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$，真实标签为 $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$。由于真实的抛物线边界向上弯曲，在 $(0, 0)$ 附近最优的直线边界几乎是水平的，到了 $(2, 0)$ 附近就会彻底失效。我们生成 $n = 1{,}000$ 个源样本点和 $1{,}000$ 个目标样本点，拟合逻辑回归域分类器 $h(\mathbf{x})$ 以估计 $\beta_i = \exp(h(\mathbf{x}^{(i)}))$，并比较无权重、重要性加权以及截断权重（$c = 5$）的逻辑回归：

<!--en:acd3485d-->
我们唯一用到的学习组件是用梯度下降训练的加权逻辑回归。由 :numref:`subsec_softmax_and_derivatives` 可知，交叉熵关于 logit 的梯度就是残差 $\sigma(\mathbf{w}^\top \mathbf{x} + b) - y$，因此给样本 $i$ 加权 $\beta_i$ 只需将其残差乘以 $\beta_i$。

<!--en:0bc3bb7a-->
首先，我们将 `X_src`（域标签 $z = 0$）和 `X_tgt`（$z = 1$）合并，用 `fit_logreg` 训练域分类器 `(w_h, b_h)`，把学到的 logit $h(\mathbf{x})$ 与解析高斯对数密度比 $2x_1 - 2$ 对比，并检查所得的源重要性权重 `beta` 及其有效样本量 `ess`。最后几行重新抽取新的源输入和目标输入，测量域分类器区分两者的准确率：

<!--en:48c2ce96-->
在新输入上，域分类器区分源与目标的准确率约为 $0.84$，远高于随机猜测的 $0.50$，可见这种偏移很容易检测。这里没有分类器能做得更好：两个高斯分布仅在 $x_1$ 的均值上不同，最优判别规则是 $x_1 > 1$，其正确概率为 $\Phi(1) \approx 0.84$，其中 $\Phi$ 为标准正态分布函数。

<!--en:5a179b8b-->
接下来，我们在带标签源数据 `(X_src, y_src)` 上分别采用三种加权方案（无权重 `'unweighted'`、原始重要性权重 `'weighted'`，以及在 $5$ 处截断的权重 `'clipped'`）调用 `fit_logreg` 训练，并在 `X_tgt` 和 `X_src` 上评估各分类器的准确率：

<!--en:4fdaaa71-->
为了直观展示重加权为何效果如此显著，我们绘制目标与源点云（将每个源样本点的面积按 `beta` 缩放），同时画出真实抛物线 $x_2 = \frac{1}{2}x_1^2 - 1$ 以及 `'unweighted'` 和 `'weighted'` 的线性决策边界：

<!--en:4f073357-->
结果一目了然：在偏移后的目标点云上，无权重训练的准确率只有 $\sim 50\%$–$60\%$（甚至不如永远猜多数类的 $\sim 70\%$），而重要性重加权在*零*目标标签的情况下，把线性决策边界倾斜贴合到抛物线右支上，将目标准确率提升到 $\sim 95\%$。

<!--en:e87f632d-->
不过，不能由此断言协变量偏移下就一定应该重加权。这里重加权奏效是因为直线无法拟合抛物线：模型存在误设定，必须在何处保持准确之间做取舍。如果模型足够灵活、在源分布有数据的地方都能拟合好 $p(y \mid \mathbf{x})$，那么加权与无权重目标具有相同的极小点，重加权不会带来增益 :cite:`Shimodaira.2000`。深度网络正接近这种情形：一旦训练到很低的训练损失，重要性权重的作用就会消退 :cite:`Byrd.Lipton.2019`；在真实世界偏移基准 WILDS 上，专门针对分布偏移设计的方法也很少超过普通的经验风险最小化 :cite:`Koh.Sagawa.Marklund.ea.2021`。实践中应对协变量偏移的主要手段还是在更广泛的数据上训练，并用少量带标签目标样本做微调。

<!--en:7021f174-->
## 标签偏移校正

<!--en:019d54c4-->
在标签偏移（$p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$ 而类别比例 $p_T(y) \neq p_S(y)$ 发生变化）下，同样的重要性加权恒等关系给类别 $y$ 的每个源样本赋予类别先验比值 $\beta(y) = p_T(y) / p_S(y)$。由于 $p_S(y)$ 可由训练标签直接获知，唯一的挑战在于仅凭*无标签*目标数据估计目标类别比例 $\mathbf{p}_T \in \mathbb{R}^q$。

<!--en:b0619740-->
### 通过混淆矩阵估计目标比例

<!--en:4b05189b-->
设 $\mathbf{C} \in \mathbb{R}^{q \times q}$ 为 :numref:`sec_softmax_scratch` 中源分类器的列归一化混淆矩阵，其元素 $C_{ij} = P_S(\hat{c} = i \mid y = j)$ 在带标签源验证集上估计得到。因为 $\hat{c}$ 仅是 $\mathbf{x}$ 的函数，且在标签偏移下 $p(\mathbf{x} \mid y)$ 不变，所以 $P_T(\hat{c} = i \mid y = j) = C_{ij}$ 在目标域同样成立。由全概率公式，无标签目标输入上各类别预测频率组成的向量 $\boldsymbol{\mu} \in \mathbb{R}^q$ 满足 :cite:`Saerens.Latinne.Decaestecker.2002,Lipton.Wang.Smola.2018`

<!--en:46921c63-->
只要 $\mathbf{C}$ 可逆（只要分类器在每个类别上的正确率都超过一半，即 $C_{jj} > 1/2$ 即可保证；见练习 :exref:`ex_environment-and-distribution-shift-label-shift-system`），求解这个 $q \times q$ 线性方程组 $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ 就能在不需要任何目标标签的情况下恢复未知的目标类别比例。此外，如果源分类器输出的概率近似源后验分布 $p_S(y \mid \mathbf{x})$（这一要求比 :numref:`sec_classification` 中的最高类别校准更强），则根据贝叶斯定理，无需重新训练，只需给每个类别的 logit 加上对数先验偏移 $\log(\hat{p}_T(y) / p_S(y))$，即可立即将其预测适配到目标域。

<!--en:26d47f84-->
下面在 Fashion-MNIST 上检验混淆矩阵求逆与贝叶斯 logit 调整。我们先在均衡训练集上训练 `d2l.SoftmaxRegression`，并收集验证集上的 logit `O`、标签 `y` 与预测类别 `pred = O.argmax(axis=1)`：

<!--en:6604117c-->
接下来，将 $10{,}000$ 个验证样本随机划分为包含 $5{,}000$ 张图像的源验证集 `src`（用于估计列归一化的 $10 \times 10$ 混淆矩阵 `C`）和目标池 `pool`；再从目标池抽取一个偏斜目标集 `tgt`，其中 $50\%$ 的服饰是衬衫（$400$ 件衬衫，其余每类各 $45$ 件），然后根据无标签目标预测频率 `mu` 求解 `p_hat = np.linalg.solve(C, mu)`：

<!--en:3840b3cf-->
最后，我们将对数先验偏移 `log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)` 加到目标 logit `O[tgt]` 上以适配估计出的目标分布，并对比调整前后的目标准确率：

<!--en:189e12b9-->
尽管原始分类器只在 $\sim 20\%$–$40\%$ 的目标图像上预测为“衬衫”（其余溢出到外观相近的上衣类别），$\mathbf{C}^{-1}\boldsymbol{\mu}$ 仍能解开这种混淆，恢复出接近真实值 $0.50$ 的衬衫比例（通常偏差在百分之几以内，偶尔接近十分之一）；而将 $\log(\hat{\mathbf{p}}_T / 0.1)$ 加到 logit 上后，零目标标签、零梯度步就能将目标准确率提高约 5～15 个百分点。

<!--en:2bef31d8-->
## 概念偏移与反馈

<!--en:d7ef2ea8-->
当*概念偏移*改变了 $p(y \mid \mathbf{x})$ 本身时，历史标签已经过时，对旧数据做任何重要性重加权都无法学到新的标注规则；持续在少量新标注样本上监控并定期微调或重新训练至关重要。

<!--en:a75b302b-->
当模型的预测触发*重塑未来训练数据的动作*——即*施为预测*（performative prediction）与*反馈循环*（feedback loop）——时，更需格外谨慎。在预测性警务（:numref:`fig_mdl-clf-feedback-loop`）中，向预测犯罪率高的社区增派巡逻会导致当地记录下更多案件；将这些带偏差的逮捕记录反馈回下一轮训练，就会在失控循环中不断强化原有预测。打破或审计这类循环需要随机探索或独立数据采集，这已从被动监督学习跨入*强化学习*（:numref:`chap_reinforcement_learning`）。

<!--en:d7b0ea77-->
![预测性警务中的失控反馈循环：模型预测引导巡逻部署，巡逻覆盖决定在何处观测到案件，记录下的案件又成为下一轮训练数据集。](../img/mdl-clf-feedback-loop.svg)

<!--en:30ac03ff-->
## 小结

<!--en:40d9f9d1-->
如果没有连接源分布 $p_S(\mathbf{x}, y)$ 与目标分布 $p_T(\mathbf{x}, y)$ 的结构不变性——无论是协变量偏移（$p(y \mid \mathbf{x})$ 不变而 $p(\mathbf{x})$ 漂移）、标签偏移（$p(\mathbf{x} \mid y)$ 不变而 $p(y)$ 漂移）还是概念偏移（$p(y \mid \mathbf{x})$ 漂移）——就无法适应无标签的部署环境。在支集重叠的协变量偏移下，用区分源输入与无标签目标输入的逻辑回归域分类器估计权重 $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x}) \propto \exp(h(\mathbf{x}))$ 并对源损失加权，可使误设定模型与目标风险对齐。在标签偏移下，通过 $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ 对源混淆矩阵求逆可从无标签目标预测恢复目标类别比例，并给校准后的 logit 直接加上 $\log(\hat{\mathbf{p}}_T/\mathbf{p}_S)$ 完成适配。当概念偏移或决策驱动的反馈循环改变环境本身时，被动重加权不再足够，上线系统需要新鲜的目标标签和独立探索。

<!--en:2294243a-->
## 练习

<!--en:efe39533-->
1. **支集缺失**。设输入区域 $\mathcal{A}$ 上满足 $p_S(\mathbf{x}) = 0$，且该区域在目标分布下的概率为 $\pi > 0$，而在其余各处 $p_S(\mathbf{x}) > 0$。在 $\mathcal{A}$ 外定义 $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x})$。
    1. 证明加权源风险 $\mathbb{E}_{(\mathbf{x}, y) \sim p_S}[\beta(\mathbf{x})\, l(f(\mathbf{x}), y)]$ 等于扣除 $\mathcal{A}$ 的贡献后的目标风险，并将缺失项写作 $\pi$ 乘以一个条件期望。
    1. 解释为什么对源样本做任何加权都无法恢复该缺失项。构造两个在 $\mathcal{A}$ 外完全一致、加权源风险相同但目标风险不同的模型。

<!--en:56d1269d-->
1. [code] **重加权失效之时**。:numref:`subsec_covariate-shift-correction` 的代码（`fit_logreg`、`X_src`、`X_tgt`、`label`）将目标均值置于 $(2, 0)$。保持 $n = 1000$ 和标注规则不变，将目标均值在 $(s, 0)$（$s \in \{0, 0.5, 1, 2, 3, 4, 6\}$）上扫描。
    1. 对每个 $s$，报告域分类器 $h$ 在留出合并数据上的准确率，并从偏移可检测性的角度解释它随 $s$ 的增长。
    1. 对每个 $s$，记录无权重、加权、截断（$c = 5$）模型以及永远预测最常见目标类别的目标准确率。解释为什么在 $s$ 较大时仅凭目标准确率无法说明重加权是否奏效。
   :exlabel:`ex_environment-and-distribution-shift-when-reweighting-fails`

<!--en:0c928452-->
1. **标签偏移方程组**。设 $\mathbf{C}$ 为 :eqref:`eq_label-shift-system` 中的列归一化混淆矩阵。
    1. 证明只要对每个类别 $j$ 都有 $C_{jj} > \frac{1}{2}$，$\mathbf{C}$ 就可逆。提示：假设存在 $\mathbf{v} \neq \mathbf{0}$ 使得 $\mathbf{v}^\top \mathbf{C} = \mathbf{0}$，考察 $|v_j|$ 最大的那一列 $j$，并利用每列元素之和为 1。
    1. 举一个使 $\mathbf{C}$ 奇异的分类器例子，并说明此时 $\boldsymbol{\mu}$ 仍能揭示关于 $\mathbf{p}_T$ 的哪些信息。
    1. 对二分类情形，证明正类预测比例 $\mu_1$ 中出现误差 $\delta$ 会使估计的正类比例变化 $\delta/(C_{11} - C_{10})$。利用 $m$ 个目标输入上比例估计的标准误 $\sqrt{\mu_1 (1 - \mu_1)/m}$，求出筛查例子中要使患病比例估计的标准误达到 0.01 需要多少目标输入。再对同一人群上较弱的检测（$C_{11} = 0.6$ 且 $C_{10} = 0.4$）重复计算。
   :exlabel:`ex_environment-and-distribution-shift-label-shift-system`

<!--en:1b4b48e6-->
1. [code] **学到的权重与真实权重**。● 沿用练习 :exref:`ex_environment-and-distribution-shift-when-reweighting-fails` 中对目标均值 $(s, 0)$ 的扫描。
    1. 推导真实对数密度比 $\log(p_T(\mathbf{x})/p_S(\mathbf{x}))$ 关于 $s$ 的表达式，并在每个 $s$ 上与学到的 $h$ 比较。解释为什么当 $s$ 较大时，域分类器能达到很高准确率，而 $h$ 却远离真实对数密度比。
    1. 证明在源分布下真实权重满足 $\mathbb{E}[\beta(\mathbf{x})] = 1$ 和 $\mathbb{E}[\beta(\mathbf{x})^2] = e^{s^2}$，因此 $n$ 较大时其有效样本量约为 $n e^{-s^2}$。对 $n = 1000$ 和 $s = 1, 2, 3$ 计算该值。
    1. 对每个 $s$，在实际源样本上计算真实权重和学到权重的有效样本量。解释为什么在 $s = 2$ 时样本估计值通常远大于 $1000\, e^{-4} \approx 18$，以及这对仅凭样本判断重加权拟合的可靠性意味着什么。在 $c = 5$ 处截断能弥补样本量不足吗？
   :exlabel:`ex_environment-and-distribution-shift-learned-true-weights`

<!--en:1ddf9dad-->
1. **从无标签数据辨别偏移假设**。● 在二元源域中，$p_S(y = 1) = p_S(y = 0) = \frac{1}{2}$，标量输入满足 $x \mid y = 1 \sim \mathcal{N}(1, 1)$ 和 $x \mid y = 0 \sim \mathcal{N}(-1, 1)$，从而 $p_S(y = 1 \mid x) = 1/(1 + \exp(-2x))$。无标签目标输入服从混合分布

   $$p_T(x) = 0.8\, \mathcal{N}(x; 1, 1) + 0.2\, \mathcal{N}(x; -1, 1).$$

    1. 假设为标签偏移。给出 $p_T(y = 1)$ 以及贝叶斯最优目标分类器关于 $x$ 的阈值。
    1. 改设在相同 $p_T(x)$ 下为协变量偏移。数值计算 $p_T(y = 1)$ 并给出贝叶斯最优阈值。
    1. 结合你的结果解释，为什么无标签目标样本的任何统计量都无法判断本节的哪一种校正适用。

<!--en:df536fb8-->
[讨论](https://d2l.discourse.group/t/105)

<!--en:2b5f0b30-->
环境与分布偏移：协变量、标签与概念偏移<br>**联合分布分解 · 协变量偏移 · 密度比重要性加权 · 域分类器 · 标签偏移求逆 · 反馈循环**

<!--en:2dfa0987-->
::: {.slide title="高测试准确率在部署中崩塌之时"}

<!--en:94f4a38d-->
[部署鸿沟]{.kicker}

<!--en:a0f00715-->
§{chap_classification_generalization} 中的统计保证均假定部署数据与训练、测试集同分布 $p_S(\mathbf{x}, y)$。实践中部署分布 $p_T(\mathbf{x}, y)$ 不断漂移：

<!--en:a0c9122d-->
- **被动与主动偏移**：相机与医院扫描仪升级（照片 $\to$ 卡通）、季节性疫情改变患病率，且决策规则会引发策略性适应（*Goodhart 定律*：按牛津鞋批贷只让人换鞋，不降违约率）。

<!--en:cb8fed40-->
::: {.slide title="为何无标签适应需要不变性假设"}

<!--en:09e25449-->
[无假设迁移的不可能性]{.kicker}

<!--en:d69db0cf-->
部署时，我们拥有带标签**源**样本 $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim p_S(\mathbf{x}, y)$ 与**无标签目标**输入 $\{\tilde{\mathbf{x}}^{(j)}\}_{j=1}^m \sim p_T(\mathbf{x})$：

<!--en:7899ced6-->
- **对抗标签翻转反例**：设 $p_T(\mathbf{x}) = p_S(\mathbf{x})$，而条件标签一夜之间悄然互换（$p_T(y = \text{cat} \mid \mathbf{x}) = p_S(y = \text{dog} \mid \mathbf{x})$）。

<!--en:3d84c082-->
- **无标签输入的不可辨识性**：因 $p_T(\mathbf{x}) = p_S(\mathbf{x})$，仅凭无标签目标输入无法察觉互换（$100\%$ 源准确率 $\to 0\%$ 目标准确率）。

<!--en:e43a2351-->
::: {.slide title="两种分解定义三种偏移类型"}

<!--en:7405723d-->
[分布偏移的分类]{.kicker}

<!--en:6a97d696-->
每个联合分布 $p(\mathbf{x}, y)$ 可沿两个因果方向分解：

<!--en:a3d5fbba-->
- **协变量偏移**（$\mathbf{x} \to y$）：$p(\mathbf{x})$ 漂移而 $p(y \mid \mathbf{x})$ 不变（如照片 $\to$ 卡通）。

<!--en:9bb1fb78-->
- **标签偏移**（$y \to \mathbf{x}$）：$p(y)$ 漂移而 $p(\mathbf{x} \mid y)$ 不变（如冬季流感激增）。

<!--en:9cd2161c-->
- **概念偏移**：条件规则 $p(y \mid \mathbf{x})$ 本身随地域或时间漂移（“soda”与“pop”）。

<!--en:bc394a6a-->
::: {.slide title="三种偏移类型的几何对比"}

<!--en:08a4baa3-->
[一维输入密度与贝叶斯最优边界]{.kicker}

<!--en:909db329-->
源分布（上）与目标分布（下）联合密度 $p(x, y)$；虚线为贝叶斯最优边界：

<!--en:96f65616-->
- **协变量偏移（左）**：$p(x)$ 右移，而 $p(y \mid x)$ 与贝叶斯边界不变；但误设定模型在 $p_S(x)$ 稠密处拟合后，可能在 $p_T(x)$ 处失效。

<!--en:c3af0068-->
- **标签偏移（中）与概念偏移（右）**：$p(y)$ 变化经 $p(y \mid x) \propto p(x \mid y)p(y)$ 使边界移向罕见类；概念偏移直接改变 $p(y \mid x)$。

<!--en:b12f28a4-->
::: {.slide title="协变量偏移与标签偏移详解"}

<!--en:4f8a2437-->
[为何误设定模型需要重加权]{.kicker}

<!--en:28d2d95a-->
- **协变量偏移**（$p(y \mid \mathbf{x})$ 固定）：若 $\mathcal{F}$ 包含真实 $p(y \mid \mathbf{x})$，无限源数据拟合处处最优；受限模型（直线拟合曲线）则会牺牲 $p_S(\mathbf{x})$ 稀疏处的准确率。

<!--en:62049350-->
- **标签偏移**（$p(\mathbf{x} \mid y)$ 固定）：适应仅需 **$q$ 个类别比例** $p_T(y)$，无须估计 $\mathbb{R}^d$ 上的密度比。

<!--en:ff172ae8-->
::: {.slide title="概念偏移：当标注规则本身移动"}

<!--en:cb46dc40-->
[地域与时间漂移]{.kicker}

<!--en:2a51ddf3-->
- **标签语义漂移**：概念偏移中条件分布 $p(y \mid \mathbf{x})$ 本身改变——相同的饮料描述在美国中西部叫 `"pop"`，东北部叫 `"soda"`，南部叫 `"coke"`。

<!--en:6453997c-->
- **为何无标签输入无法修复概念偏移**：$p(y \mid \mathbf{x})$ 漂移而 $p(\mathbf{x})$ 不变时，旧标签已过时，需持续采集少量新目标标签并微调或重训。

<!--en:8a275c23-->
::: {.slide title="协变量偏移下的重要性加权"}

<!--en:a81010f9-->
[使源训练与目标风险对齐]{.kicker}

<!--en:ef9f61c4-->
协变量偏移（$p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$）且支集重叠（$p_T(\mathbf{x}) > 0$ 处 $p_S(\mathbf{x}) > 0$）时，目标风险可改写为 $p_S$ 上的加权期望（Shimodaira, 2000）：

<!--en:c25c175a-->
- **加权经验风险最小化**：在 $n$ 个带标签源样本上最小化 $\frac{1}{n}\sum_{i=1}^n \beta_i\,l(f(\mathbf{x}^{(i)}), y^{(i)})$。

<!--en:792928be-->
::: {.slide title="支集重叠、右尾爆炸与权重截断"}

<!--en:f868944a-->
[方差与有效样本量]{.kicker}

<!--en:8cbc7d28-->
重要性加权面临两大统计风险：

<!--en:6fff7f6c-->
- **支集缺失**（$p_T(\mathbf{x}) > 0$ 处 $p_S(\mathbf{x}) = 0$）：若源对照组全为 20 岁而目标患者为 70 岁，$\beta(\mathbf{x})$ 无定义，重加权无法凭空造出 70 岁数据。

<!--en:3471f16d-->
- **权重爆炸与有效样本量**（$n_{\text{eff}}$）：$p_S = \mathcal{N}(0,1)$、$p_T = \mathcal{N}(2,1)$ 时，$\beta(x_1) = e^{2x_1 - 2}$ 在 $x_1 = 3$ 处达 $55$，导致：
  $$n_{\mathrm{eff}} = \frac{\big(\sum_{i=1}^n \beta_i\big)^2}{\sum_{i=1}^n \beta_i^2} \ll n$$

<!--en:e438db2a-->
- **权重截断**：截断 $\tilde{\beta}_i = \min(\beta_i, c)$（如 $c = 5$），以微小偏差换取方差大幅降低。

<!--en:136979a0-->
::: {.slide title="用域分类器估计密度比"}

<!--en:93c25ad8-->
[避免高维密度估计]{.kicker}

<!--en:b5d2e64d-->
不必在 $\mathbb{R}^d$ 分别估计 $p_S(\mathbf{x})$ 与 $p_T(\mathbf{x})$：合并 $n$ 个源输入（$z = 0$）与 $m$ 个无标签目标输入（$z = 1$），训练逻辑回归**域分类器** $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$：

<!--en:28df1aa0-->
- **直接密度比公式**：$\beta(\mathbf{x}) = \frac{n}{m}\exp(h(\mathbf{x})) \propto \exp(h(\mathbf{x}))$，**无需任何目标标签**。

<!--en:e65227a4-->
::: {.slide title="二维协变量偏移基准：设定"}

<!--en:a50ab8b3-->
[偏移高斯分布下的抛物线真实边界]{.kicker}

<!--en:b65ccb42-->
设 $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$，$p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$，真实不变规则为 $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$：

<!--en:573e3f4a-->
::: {.slide title="训练域分类器与计算重要性权重"}

<!--en:a50ab8b3-2-->
[偏移高斯分布下的抛物线真实边界]{.kicker}

<!--en:748d079d-->
合并 `X_src`（$z = 0$）与 `X_tgt`（$z = 1$），估计对数密度比 $h(\mathbf{x})$、源权重 $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ 及其有效样本量：

<!--en:729b2237-->
::: {.slide title="域分类器恢复对数密度比"}

<!--en:a50ab8b3-3-->
[偏移高斯分布下的抛物线真实边界]{.kicker}

<!--en:3bca8e64-->
- **对数比与截断**：学到的 $h(\mathbf{x}) \approx 2x_1 - 2$ 吻合 $\log(p_T/p_S)$，截断 $\beta_i \le 5$ 将 $n_{\mathrm{eff}}$ 提至 $\sim 200$。

<!--en:a8f9c840-->
- **检测到偏移**：留出域准确率 $\approx 0.84$ 达到贝叶斯上限 $\Phi(1) \approx 0.84$（随机为 $0.50$）。

<!--en:fd881cc7-->
::: {.slide title="重要性加权逻辑回归"}

<!--en:871ff5c1-->
[无权重、重要性加权与截断 ERM 对比]{.kicker}

<!--en:71c34a45-->
在 `fit_logreg` 中用 $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ 对每个源样本的梯度残差加权：

<!--en:8501e968-->
::: {.slide title="加权逻辑回归提升目标准确率"}

<!--en:871ff5c1-2-->
[无权重、重要性加权与截断 ERM 对比]{.kicker}

<!--en:7de4b298-->
无需任何目标标签，重加权将目标准确率从 $\sim 50\%$–$60\%$ 提升至 $\sim 95\%$：

<!--en:5beb1ee8-->
::: {.slide title="重要性权重如何倾斜线性决策边界"}

<!--en:cf7f8ecb-->
[协变量偏移校正的几何效果]{.kicker}

<!--en:5a38eb1c-->
绘制源点云（圆面积 $\propto \beta_i$）、偏移目标点云（橙）与拟合直线边界，可见准确率跃升 $35$ 至 $45$ 个百分点的原因：

<!--en:884d1431-->
- **无权重直线边界（绿）**：在 $(0, 0)$ 附近以近水平线（$x_2 \approx -0.6$）拟合抛物线底部，在 $(2, 0)$ 附近误判近半目标点。

<!--en:7b67bb2b-->
- **重要性加权边界（红）**：压低 $x_1 \le 0$ 权重、突出右尾源点（$x_1 > 1$），使直线倾斜贴合目标数据所在的抛物线右支。

<!--en:4968e2d5-->
::: {.slide title="通过混淆矩阵校正标签偏移"}

<!--en:3ff023dc-->
[黑箱偏移估计（BBSE / Saerens 等）]{.kicker}

<!--en:1a9a84b4-->
在**标签偏移**（$p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$，$p_T(y) \neq p_S(y)$）下，如何仅从**无标签**目标输入估计未知目标先验 $\mathbf{p}_T \in \mathbb{R}^q$？

<!--en:dc78cf53-->
- **列归一化混淆矩阵 $\mathbf{C}$ 的不变性**：因 $p(\mathbf{x} \mid y)$ 不变，$C_{ij} = P(\hat{c}(\mathbf{x}) = i \mid y = j)$ 在源域与目标域相同。

<!--en:c8fb6fcf-->
- **目标预测 $\boldsymbol{\mu}$ 的全概率公式**：
  $$\mu_i = P_T(\hat{c}(\mathbf{x}) = i) = \sum_{j=1}^q C_{ij}\,p_T(y = j) \iff \mathbf{C}\,\mathbf{p}_T = \boldsymbol{\mu}$$

<!--en:3576789e-->
::: {.slide title="求逆 C 恢复目标类别比例"}

<!--en:15753c27-->
[临床算例与可逆条件]{.kicker}

<!--en:45e63f26-->
只要 $\mathbf{C}$ 可逆（每类召回率 $C_{jj} > 1/2$ 即可保证），求解 $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ 即可在零目标标签下恢复目标类别先验：

<!--en:d0321a42-->
- **临床算例**（$90\%$ 灵敏度、$5\%$ FPR）：冬季诊所阳性标记率 $\mu_2 = 13.5\%$ 时：
  $$0.05(1 - p) + 0.90p = 0.135 \implies 0.85p = 0.085 \implies p = 0.10$$
  从 $4.5\%$ 误报与 $1\%$ 漏检中解出 $10\%$ 真实流感患病率。

<!--en:3eae04ad-->
::: {.slide title="在 Fashion-MNIST 上解开标签偏移"}

<!--en:e1e70e85-->
[50% 衬衫激增与即时贝叶斯 logit 调整]{.kicker}

<!--en:02f1364c-->
在 $5{,}000$ 张均衡验证图上估计 $\mathbf{C}$，并在**衬衫从 $10\%$ 激增至 $50\%$** 的无标签目标集上测试：

<!--en:e65a3660-->
::: {.slide title="即时贝叶斯 logit 调整"}

<!--en:e1e70e85-2-->
[50% 衬衫激增与即时贝叶斯 logit 调整]{.kicker}

<!--en:33175287-->
- **即时贝叶斯 logit 调整**：给各类 logit 加上 $\log\frac{\hat{p}_T(y)}{p_S(y)}$，零梯度步即可将目标准确率提升 $\sim 5\text{--}15$ 个百分点。

<!--en:b7e348e3-->
- **无需重训**：源权重保持不变，仅移动类别先验。

<!--en:a11dc798-->
::: {.slide title="概念偏移与施为反馈循环"}

<!--en:a3c2dd61-->
[当模型重塑自身所处的环境]{.kicker}

<!--en:fc31d780-->
在部署的社会技术系统中，预测不只是观察世界，还会触发改变未来数据分布的**动作**（*施为预测*）：

<!--en:a471d16c-->
- **预测性警务的失控反馈循环**：社区 $A$ 预测犯罪率高促使增派巡逻至 $A$；巡逻增多在 $A$ 记录更多轻罪而社区 $B$ 无人巡逻；用记录逮捕数据重训强化初始偏差。

<!--en:66418113-->
- **打破反馈循环**：被动重要性重加权无法修复受模型自身决策删失的数据；审计需随机探索（赌博机 / 强化学习）或独立结果测量。

<!--en:231ae278-->
::: {.slide title="概念自测：诊断与修复分布偏移"}

<!--en:26a317d8-->
[概念自测]{.kicker}

<!--en:bd9216d9-->
检验你对分布偏移诊断与数学原理的掌握：

<!--en:f09d1907-->
1. **判别偏移类型**：判断下列场景属于*协变量偏移*、*标签偏移*还是*概念偏移*：*(a)* 高速收费摄像头升级为更高对比度；*(b)* 夏季热浪使网店凉鞋订单占比增至三倍；*(c)* 精神医学手册修订某种疾病的诊断标准。

<!--en:1189f46d-->
2. **重要性权重比**：在 $\beta(\mathbf{x}) = \exp(2x_1 - 2)$ 的二维高斯示例中，$(3, 0)$ 处源点的权重是 $(1, 0)$ 处源点的多少倍？偏移距离 $s = 2$（$\mathbb{E}_S[\beta^2] = e^{s^2}$）时，大 $n$ 理论有效样本量 $n_{\text{eff}} / n = 1 / \mathbb{E}_S[\beta^2]$ 为多少？

<!--en:5e562342-->
3. **无因果知识时的不可辨识性（练习 5）**：若无标签目标输入 $x$ 向正方向偏移，仅对无标签目标输入做任何统计检验，能否区分发生的是*协变量偏移*还是*标签偏移*？

<!--en:667fad3d-->
**答案**：**(1)** *(a)* 协变量偏移（$p(\mathbf{x})$ 变化，车辆身份 $p(y\mid\mathbf{x})$ 不变）；*(b)* 标签偏移（$p(y)$ 变化，商品照片 $p(\mathbf{x}\mid y)$ 不变）；*(c)* 概念偏移（$p(y\mid\mathbf{x})$ 变化）。**(2)** $\beta(3,0) = e^4 \approx 54.6$ 对 $\beta(1,0) = e^0 = 1$（权重为其 $54.6\times$）；理论上 $n_{\mathrm{eff}} \approx n e^{-s^2} = 1000 e^{-4} \approx 18.3$ 个有效样本。**(3)** 不能：完全相同的目标边缘分布 $p_T(x)$ 既可能来自 $p(y\mid x)$ 固定而 $p_T(x)$ 偏移（最优阈值不变），也可能来自 $p(x\mid y)$ 固定而 $p_T(y=1)$ 上升（最优阈值移动）。选择正确校正需要领域因果知识。

<!--en:4da51157-->
::: {.slide title="小结：分布偏移类型与校正方法"}

<!--en:27de615d-->
[本节小结]{.kicker}

<!--en:1787017a-->
| 偏移类型 | 不变因子 | 校正算法 | 关键前提与陷阱 |

<!--en:13851209-->
| **协变量偏移** | $p(y \mid \mathbf{x})$ 固定（$p(\mathbf{x})$ 偏移） | 用逻辑回归域分类器求 $\beta(\mathbf{x}) = \frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} \propto \exp(h(\mathbf{x}))$ 做加权 ERM | 需支集重叠（$p_T > 0$ 处 $p_S > 0$）；截断 $\min(\beta_i, c)$ 保 $n_{\mathrm{eff}}$ |

<!--en:699ea068-->
| **标签偏移** | $p(\mathbf{x} \mid y)$ 固定（$p(y)$ 偏移） | 解 $\mathbf{C}\,\hat{\mathbf{p}}_T = \boldsymbol{\mu}$ 得目标先验；按 $\hat{p}_T(y)/p_S(y)$ 加权或给 logit 加 $+\log\frac{\hat{p}_T(y)}{p_S(y)}$ | 需源混淆矩阵 $\mathbf{C}$ 可逆（每类召回率 $C_{jj} > 1/2$ 可保证） |

<!--en:f2083461-->
| **概念偏移** | 均不固定（$p(y \mid \mathbf{x})$ 漂移） | 在新标注目标数据上持续监控并定期微调 / 重训 | $p(\mathbf{x})$ 不变时无标签目标输入无法检测概念偏移 |

<!--en:e8a7654e-->
| **反馈循环** | 施为性：模型动作改变 $p_T(\mathbf{x}, y)$ | 采集不受模型决策过滤的独立留出数据；使用随机探索 | 在模型删失日志上重训会形成自我强化的失控循环 |
