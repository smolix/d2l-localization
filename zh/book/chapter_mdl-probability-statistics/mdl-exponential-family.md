<!--en:8bc79012-->
# 指数族

<!--en:2b826c43-->
线性回归、逻辑回归与 softmax 回归各自最小化不同的损失函数。然而当我们对这些损失关于模型权重求导时，三者竟然给出完全相同的训练法则：输入乘以预测与观测之差。每当三条看似彼此独立的推导汇合到同一个公式，背后往往潜藏着同一种结构。:numref:`sec_mdl-distributions` 的分布目录也唤起同样的怀疑——在那里，每种分布的均值和方差似乎都需要各自巧妙的代数技巧。

<!--en:87ff74cf-->
想想贯穿本章的那枚硬币：在 13 次抛掷中出现 9 次正面。对其偏置的自然估计是 $9/13\approx0.69$。如果我们用只带偏置项的 逻辑回归模型去拟合这 13 次抛掷，它却绕了个弯才到达 $9/13$：最后一层先算出对数几率 $\log(9/4)\approx0.81$，再用 sigmoid 把它映射回 $9/13$。为何要绕道对数几率，而不直接操作概率本身？

<!--en:eabb1d2a-->
一个概念就能同时解开这两个谜团。分布目录中几乎每一种分布都可以写成同一个规范形式，其中参数只通过少数几个数据统计量的线性组合的指数进入表达式。具备这种结构的分布构成*指数族*，而对硬币而言，坐落在指数里的参数恰恰就是对数几率。令人赞叹的是，仅凭这一形式就能推导出四条核心性质：均值与方差只是单个函数的前两阶导数；最大似然成为凸优化问题，其梯度永远是“预测减观测”；为类别标签建模时 softmax 会自动浮现；同形式的先验只需通过计数相加即可完成更新。

<!--en:07fb0f7f-->
对深度学习而言，第二条性质是核心结论，而第一条性质正是证明它的钥匙（:numref:`subsec_mdl-moment-matching` 与 :numref:`subsec_mdl-glm`）。两者合在一起告诉我们该为新的标签类型（例如计数）配什么损失函数，以及最大似然拟合何时会根本没有有限解（例如硬币每次抛掷都落正面）。本节有两部分在初读时可以跳过：解释指数形式来源的最大熵推导（:numref:`subsec_mdl-max-entropy-derivation`），以及从带噪选择和统计物理出发推导 softmax 的另外两种途径。

<!--en:c1b046d8-->
## 一种形式统摄众多分布

<!--en:2db131ca-->
让我们从目录中最简单的分布——单次抛硬币——起步，对它稍作改写，直到对数几率单独显露出来。这点简单的代数变形就会揭示一般形式必然长什么样。

<!--en:3b52c6d0-->
### 指数形式的 Bernoulli 分布

<!--en:b576acb9-->
偏置为 $p$ 的硬币以概率 $p$ 落正面（$x=1$），以概率 $1-p$ 落反面（$x=0$）。上一节我们把两种情形写进同一式子 $p^x(1-p)^{1-x}$。为了看清结果 $x$ 与参数 $p$ 如何相互作用，先取对数并把含 $x$ 的项归并到一起：

<!--en:b91082d3-->
注意两个角色分离得多么利落：结果仅通过 $x$ 乘以对数几率 $\log\frac{p}{1-p}$ 进入，而第二项只依赖于 $p$。给对数几率起个名字 $\eta=\log\frac{p}{1-p}$，再把第二项改写成 $\eta$ 的函数。解出 $p$ 得 $p=e^\eta/(1+e^\eta)$，于是 $1-p=1/(1+e^\eta)$ 且 $\log(1-p)=-\log(1+e^\eta)$。两边取指数得

<!--en:1ef41930-->
硬币的概率现在成了 $x$ 的线性函数的指数，减去一个完全不依赖 $x$ 的项。第二项无非就是归一化项：两个未归一化权重为 $e^{0}=1$ 与 $e^\eta$，它们的和为 $1+e^\eta$。

<!--en:f9561e8e-->
这个表达式里的三个构件将在本节反复登场。*统计量* $T(x)=x$ 是结果中起作用的部分；*自然参数* $\eta$ 与之相乘，对 Bernoulli 分布来说即对数几率，又称 *logit*；最后的*对数配分函数* $A(\eta)=\log(1+e^\eta)$ 是归一化常数的对数，你也许认出它就是 *softplus*。把刚才的代换反过来读：

<!--en:0cc4b161-->
因此，逻辑回归中的 sigmoid 无非是把硬币的自然参数映射回均值的函数，根本无需人为发明。

<!--en:4e89b38b-->
对于贯穿本章的硬币算例，经验偏置 $9/13$ 对应的自然参数为

<!--en:42a0731c-->
而 sigmoid 立刻把它映射回去：$\operatorname{sigmoid}(\log\frac94)=\frac{9/4}{1+9/4}=\frac{9}{13}$。我们很快就会看到，为何 $\hat\eta$ 是对数几率的最大似然值，以及损失在 $\hat\eta$ 附近的曲率如何刻画这一估计的不确定性。

<!--en:536cf90c-->
### 定义与成员

<!--en:86e7a195-->
刚才对 Bernoulli 的改写包含三个活动部件：数据的统计量、与之相乘的参数以及归一化项。将其推广到同时包含多个统计量，并允许为每个结果赋予一个固定的、与参数无关的权重，便得到一个覆盖目录中绝大多数分布的统一模板。

<!--en:18de9a23-->
若一族分布的概率质量函数或概率密度函数可以写成

<!--en:df4eb014-->
则称它为*指数族*。在这一形式下，数据与参数仅通过内积 $\boldsymbol\eta^\top T(\mathbf x)$ 发生交互。*基础测度* $h(\mathbf x)\ge0$ 独立于参数地为每个结果赋予固定权重，而 $h>0$ 的区域定义了分布的支撑集。*自然参数* $\boldsymbol\eta\in\mathbb R^d$ 是可调参数，*充分统计量* $T(\mathbf x)\in\mathbb R^d$ 是与之相乘的数据特征。*对数配分函数*是归一化常数的对数：

<!--en:f677e5c1-->
连续密度取积分，离散 $\mathbf x$ 取求和。通俗地说，$A$ 就是使 :eqref:`eq_mdl-exp_family` 积分或求和为一的常数，而合法的自然参数集合则是使 $A(\boldsymbol\eta)$ 有限的那些参数。Bernoulli 分布是 $h(x)=1$、$T(x)=x$、$A(\eta)=\log(1+e^\eta)$ 的特例。

<!--en:47709c82-->
为何称特征 $T(\mathbf x)$ 是*充分的*？因为它们囊括了数据能够告诉我们的关于 $\boldsymbol\eta$ 的全部信息。对 $n$ 个独立观测，联合似然可因式分解为

<!--en:9bd2ca60-->
参数只通过总和 $\sum_i T(\mathbf x_i)$ 接触数据。任何两个具有相同总和的数据集所产生的似然之间仅相差一个与 $\boldsymbol\eta$ 无关的常数因子，因此给出完全相同的参数估计。对硬币来说，这一总和就是正面总次数。13 次抛掷的任意排列在每种偏置下概率都相同，所以一旦知道出现了 9 次正面，正面出现的顺序便不再提供关于硬币的任何额外信息。

<!--en:146d02a0-->
将各部分与 :eqref:`eq_mdl-exp_family` 对号入座，就能迅速识别出指数族的其他成员。对速率为 $\lambda$ 的 Poisson 分布，$k$ 次事件的概率为 $\frac{\lambda^k e^{-\lambda}}{k!}=\frac{1}{k!}\exp(k\log\lambda-\lambda)$，一眼读出 $h(k)=1/k!$、$T(k)=k$、$\eta=\log\lambda$ 以及 $A(\eta)=e^\eta=\lambda$。均值与方差均未知的高斯分布需要两个统计量。展开其指数中的平方并按 $x$ 与 $x^2$ 归类，得

<!--en:ff94da24-->
因此 $T(x)=(x,x^2)^\top$ 且 $h(x)=1/\sqrt{2\pi}$。注意第二个自然参数必须严格为负：当 $\eta_2<0$ 时，因子 $e^{\eta_2 x^2}$ 提供高斯分布的快速尾部衰减，而当 $\eta_2\ge0$ 时，定义 $A$ 的归一化积分会发散。:numref:`tab_mdl-exp-family-members` 汇总了这些以及另外几种常见成员。

<!--en:cfaffde1-->
:指数族成员。每行的概率或密度均为 $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$；二项分布要求试验次数 $n$ 固定，Laplace 分布要求位置参数 $\mu$ 固定。

<!--en:a55d4b51-->
| 分布 | $h(\mathbf x)$ | $T(\mathbf x)$ | $\boldsymbol\eta$ | $A(\boldsymbol\eta)$ |

<!--en:8db143d3-->
| Bernoulli($p$) | $1$ | $x$ | $\log\frac{p}{1-p}$ | $\log(1+e^\eta)$ |

<!--en:dc56212e-->
| Binomial($n,p$) | $\binom nx$ | $x$ | $\log\frac{p}{1-p}$ | $n\log(1+e^\eta)$ |

<!--en:21b7fc9d-->
| Poisson($\lambda$) | $1/k!$ | $k$ | $\log\lambda$ | $e^\eta$ |

<!--en:8c9ad817-->
| 类别分布（独热 $\mathbf y$） | $1$ | $\mathbf y$ | logit $\mathbf z$ | $\log\sum_k e^{z_k}$ |

<!--en:bbbfc8e0-->
| Exponential($\lambda$) | $x\ge0$ 时为 $1$ | $x$ | $-\lambda$ | $-\log(-\eta)$ |

<!--en:0ee9af8a-->
| Laplace($\mu,b$) | $1$ | $\lvert x-\mu\rvert$ | $-1/b$ | $\log(-2/\eta)$ |

<!--en:9ec2eb22-->
类别分布这一行用 logit 表达类别概率，由此导出 softmax，我们将在 :numref:`subsec_mdl-softmax-origins` 探讨它的来源。还有两个高维成员：多元高斯分布，其充分统计量为 $\mathbf x$ 与 $\mathbf x\mathbf x^\top$，自然参数为 $\boldsymbol\Sigma^{-1}\boldsymbol\mu$ 与 $-\frac12\boldsymbol\Sigma^{-1}$；以及抽样次数固定的多项分布。请记住，$h$、$\boldsymbol\eta$ 与 $T$ 之间的拆分并非唯一。后文会用到的一个冗余出现在类别分布这一行：由于独热向量的 $K$ 个分量之和恒为一，$K$ 个 logit 中有一个是冗余的（:numref:`subsec_mdl-moment-matching`）。

<!--en:28675ccd-->
### 指数族之外的分布

<!--en:a3f2c92c-->
并非所有分布都能纳入 :eqref:`eq_mdl-exp_family`，而两个经典例外分别出于截然不同、极具启发性的原因。

<!--en:3051d62e-->
首先看均匀分布 $U(0,\theta)$，它在 $[0,\theta]$ 上密度为 $1/\theta$，其余处为零。这里支撑集本身随参数 $\theta$ 移动。相反，由于指数因子永不为零，每个指数族都有固定的支撑集（即 $h>0$ 的集合）。移动支撑集会从根本上改变估计方式。假设我们观测到三个样本：$0.1$、$0.2$ 和 $0.9$。当 $\theta\ge0.9$ 时似然为 $\theta^{-3}$，当 $\theta<0.9$ 时为 $0$（更小的 $\theta$ 根本不可能生成 $0.9$），因此最大似然估计是样本最大值 $\hat\theta=\max_i x_i=0.9$。

<!--en:01d0b203-->
在指数族内部，我们很快会证明最大似然总是令充分统计量的模型均值等于其样本均值。如果把这套做法照搬到这里，令均值 $\theta/2$ 等于 $\bar x=0.4$ 会得出 $\theta=0.8$——在此参数下已观测到的 $0.9$ 根本不可能出现。由于均匀分布的似然通过样本最大值而非总和依赖于数据，本节的机制不再适用。:numref:`sec_mdl-maximum_likelihood` 中的练习 :exref:`ex_mdl-maximum-likelihood-moving-support` 将比较这两个估计量随样本量增长的行为。

<!--en:5d7dce8a-->
重尾分布落出指数族则出于第二个原因。*Student-$t$* 分布来自精度 $1/\sigma^2$ 本身随机的高斯分布；对该精度求平均会把快速衰减的 $e^{-x^2}$ 尾部替换为多项式尾部（练习 :exref:`ex_mdl-distributions-student-t` 推导了其密度）。在单位尺度与 $\nu$ 个自由度下，$n$ 个观测的似然是因子 $\bigl(1+(x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$ 的乘积，无法压缩为数据的任何固定数量的总和。事实上，Pitman、Koopman 与 Darmois 的经典定理指出：在具有固定支撑集的正则分布族中，只有指数族才拥有固定维度的充分统计量 :cite:`Darmois.1935,Koopman.1936,Pitman.1936`。

<!--en:4faaf7be-->
由此带来的实际后果是：下文将证明对每个指数族都成立的负对数似然凸性，在指数族之外可能会破裂。对 Student-$t$ 分布，当数据分成两个相距较远的簇时，位置参数 $\mu$ 的负对数似然会在每个簇附近各自出现一个局部极小值。

<!--en:d5404ca4-->
## 最大熵

<!--en:af6bb889-->
到目前为止，指数形式只是通过改写常见分布才浮现出来的。一个更深层的问题是：这种形式最初从何而来？假设关于某个随机量，我们所知道的全部信息只是它若干个统计量的平均值。我们应当选择哪一个分布？令人惊叹的是，在这些平均值之外不作任何额外假设的分布，永远是指数族的成员。

<!--en:7663b62d-->
### 熵与偏心骰子

<!--en:a73fb297-->
要让“在平均值之外不作任何额外假设”精确化，我们需要一种度量分布有多分散、多不武断的标尺。对有限集合上的分布 $p=(p_1,\dots,p_K)$，其*熵*定义为

<!--en:1e129d82-->
以奈特为单位，并约定 $0\log0=0$。每一项都用概率为结果 $k$ 的惊奇度 $-\log p_k$ 加权，因此熵就是平均惊奇度。均匀六面骰子给每个面赋予 $\log6$ 的惊奇度，熵为 $\log6\approx1.79$ 奈特。永远掷出六点的骰子毫无惊奇可言，熵为 $0$。在 $K$ 种结果的所有分布中，均匀分布取得可能的最大熵 $\log K$——我们马上就会证明这一点。

<!--en:e3ee0141-->
E. T. Jaynes 用一个具体谜题提出了这个问题 :cite:`Jaynes.1957`。假设有人告诉你一颗六面骰子的平均点数是 $4.5$ 而不是 $3.5$，除此之外再无其他信息。$\{1,\dots,6\}$ 上有许多分布的均值都是 $4.5$。把 $1/2$ 的概率放在 $3$、$1/2$ 放在 $6$ 是其中之一，但它大胆断言 $1$、$2$、$4$ 和 $5$ 绝不会出现，这在已知信息中毫无根据；它的熵只有 $\log2\approx0.69$。

<!--en:5f173b7d-->
Jaynes 的*最大熵原理*在所有符合已知均值的分布中，挑选熵最大的那一个——也就是与已知信息相容的最不武断的选择。先公布答案再给出证明：唯一的最大化者是均匀分布的*指数倾斜*：

<!--en:115b6a04-->
其中调节 $\eta$ 使均值恰好等于 $4.5$。集中在 3 和 6 上的分布为了凑出该均值，在均匀骰子的 $1.79$ 奈特中牺牲了 $\log6-\log2\approx1.10$ 奈特。运行下面代码之前，不妨暂停猜一下指数倾斜需要放弃多少熵。因为倾斜分布的均值随 $\eta$ 单调递增，简单的二分法就能找到精确的 $\eta$ 值。

<!--en:9396c2f1-->
所得分布在六个面上呈几何级数变化：每个面的概率都是前一个面的 $e^{0.371}\approx1.45$ 倍。它的熵为 $1.61$ 奈特，相比均匀骰子仅放弃了 $0.18$ 奈特；而令 $\eta=0$ 即还原均匀骰子。:numref:`fig_mdl-prob-maxent-die` 对比了三种不同目标均值对应的指数倾斜分布。

<!--en:729f115b-->
![平均点数分别固定为 $3.5$、$4.5$ 与 $5.5$（黑色三角形）时的骰子最大熵分布。每一种都是均匀分布的指数倾斜 $p_k\propto e^{\eta k}$；随着目标均值升高，倾斜参数 $\eta$ 增大而熵 $H$ 下降。](../img/mdl-prob-maxent-die.svg)

<!--en:6460058c-->
注意这种倾斜已经具备指数族形式（:eqref:`eq_mdl-exp_family`），其中六个面上 $h\equiv1$，统计量 $T(k)=k$，自然参数为 $\eta$。固定统计量的均值并最大化熵，直接把我们引向了该统计量倍数的指数。这绝非骰子独有的巧合。

<!--en:b412bcee-->
### 最大熵命题

<!--en:3b915aec-->
要陈述一般定理，需要对熵作一个小推广，因为某些结果空间自带天然的基准权重。对分布 $q$ 与基础测度 $h$，*相对于 $h$ 的熵*定义为

<!--en:8b1b8fd5-->
离散结果取求和，连续密度则以积分替代。令 $h\equiv1$ 即还原前面定义的普通熵。

<!--en:cd9c22a7-->
证明将任意候选分布 $q$ 直接与指数族的一个成员 $p$ 比较。给定同一空间上的两个分布 $p$ 与 $q$（满足凡 $q(\mathbf x)>0$ 处均有 $p(\mathbf x)>0$），$q$ 相对于 $p$ 的 *Kullback–Leibler 散度*为 $D_{\textrm{KL}}(q\|p)=\sum q\log(q/p)$（对满足 $q>0$ 的结果求和，连续密度则取对应积分）:cite:`Cover.Thomas.1999`。:numref:`sec_mdl-information_theory` 将深入研究熵与这一散度。这里我们只需一条用单根切线就能证明的初等事实：由于对数函数是凹函数，对任意 $u>0$ 均有 $\log u\le u-1$，且等号仅在 $u=1$ 处成立（:numref:`fig_mdl-prob-gibbs-tangent`）。

<!--en:5256800a-->
![切线界 $\log u\le u-1$。凹的对数曲线（蓝色）对所有 $u>0$ 均位于其在 $u=1$ 处的切线（橙色）下方，且仅在该点相切。](../img/mdl-prob-gibbs-tangent.svg)

<!--en:d3831096-->
**引理（Gibbs 不等式）**。*Kullback–Leibler 散度永不为负，*

<!--en:3ad9ecc7-->
*且等号成立当且仅当 $q=p$。*

<!--en:006d5240-->
**证明**。令 $u=p(\mathbf x)/q(\mathbf x)$ 应用切线界 $\log u \le u-1$，并对所有满足 $q(\mathbf x)>0$ 的结果求和：

<!--en:1831a734-->
第一个不等式取等要求在所有 $q>0$ 处均有 $p=q$。这迫使 $\sum_{q>0}p=1$，使 $p$ 在 $q$ 的支撑集外不再留有任何概率质量，从而处处 $p=q$。$\blacksquare$

<!--en:3094e2ff-->
**命题（最大熵）**。*设 $p(\mathbf x)=h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$ 是某个指数族的成员，设 $q$ 是任意分布（连续情形下具有密度），它在 $h$ 为零处也为零、具有有限均值统计量 $\mathbb{E}_q[T(\mathbf x)]$，并在该均值上与 $p$ 匹配：$\mathbb{E}_q[T(\mathbf x)]=\mathbb{E}_p[T(\mathbf x)]$。则 $H_h[q]\le H_h[p]$，且等号成立当且仅当 $q=p$。*

<!--en:34e90e8d-->
**证明**。在 $H_h[q]$ 的对数中插入 $p$ 进行拆分：$\log\frac qh=\log\frac qp+\log\frac ph$。第一项由 Gibbs 不等式给出 $-D_{\textrm{KL}}(q\|p)\le0$（因为凡 $h>0$ 处均有 $p>0$，该引理适用）。第二项关于充分统计量是线性的，$\log\frac ph=\boldsymbol\eta^\top T-A(\boldsymbol\eta)$，因此 $q$ 只通过其对 $T$ 的均值进入：

<!--en:f1011b40-->
中间的等号使用了均值约束，最后的等号则是将 $q$ 换为 $p$ 重复同样计算。合并两项得 $H_h[q]=H_h[p]-D_{\textrm{KL}}(q\|p)\le H_h[p]$，且仅当 $q=p$ 时取等。$\blacksquare$

<!--en:998eab3a-->
关键一步在于第二步：因为 $\log(p/h)$ 关于 $T$ 线性，交叉项仅通过被约束固定的 $\mathbb{E}_q[T]$ 依赖于 $q$。简而言之，*只要指数族中有某个成员满足均值约束，它就是所有满足这些约束的分布中熵唯一的全局最大化者*。奇妙的是，这一证明完全不需要 Lagrange 乘子，而且直接认证了全局极大值，而不仅仅是驻点。

<!--en:f0f1a02a-->
对偏心骰子而言，$\eta\approx0.371$ 的倾斜分布属于 $h\equiv1$、$T(k)=k$ 的指数族且均值为 $4.5$，因此是唯一的最大化者。三个熟悉的分布立刻作为推论得出：

<!--en:3798277c-->
* *无约束*（$T\equiv0$）：任意 $q$ 都可行，只要 $h$ 的求和有限，最大化者即为 $p\propto h$。在有限集合上取 $h\equiv1$，这就是熵为 $\log K$ 的均匀分布；均匀骰子即 $K=6$ 的情形。

<!--en:374039aa-->
* *$\mathbb R$ 上的均值与方差*：取 $T(x)=(x,x^2)$ 与常数 $h$，最大化者是高斯分布。因为常数 $h$ 只给 $H_h$ 加上一个固定偏移，高斯分布在所有给定均值与方差的密度中拥有最大熵。

<!--en:cedb4cf7-->
* *计数 $\{0,1,2,\dots\}$ 上的均值*（$T(k)=k$）：取 $h(k)=1/k!$ 使均值为 $m$ 的 $H_h$ 最大化者成为速率 $\lambda=m$ 的 Poisson 分布；而取 $h\equiv1$ 则得到 $r=m/(1+m)$ 的几何分布 $p_k=(1-r)r^k$。基础测度决定了哪一种分布会浮现，练习 :exref:`ex_mdl-distributions-max-entropy-integers` 将对此展开探讨。

<!--en:4477359b-->
切勿漏掉“族中存在满足约束的成员”这一前提。假设我们在整条实轴 $\mathbb R$ 上取 $h\equiv1$ 且只固定均值 $m$。候选密度 $e^{\eta x}$ 对任何 $\eta$ 在 $\mathbb R$ 上都不可积，因此不存在这样的成员；实际上最大熵分布根本不存在：高斯分布 $\mathcal N(m,s^2)$ 的均值恒为 $m$，而其熵 $\frac12\log(2\pi e s^2)$ 随 $s\to\infty$ 无界增长。

<!--en:a2e4d3cd-->
## 对数配分函数

<!--en:6a878855-->
在 :numref:`sec_mdl-distributions` 的分布目录中，每种均值和方差似乎都需要各自的技巧：Bernoulli 用 $X^2=X$，二项分布用独立抛掷之和，Poisson 用级数平移指标，高斯分布用分部积分。而在指数族内部，所有这些计算都坍缩为同一种运算：对对数配分函数 $A$ 求导。一阶导数给出均值，二阶导数给出方差，而且同一个函数还主宰着最大似然。

<!--en:b49a1e74-->
### 矩性质

<!--en:2e519c27-->
回想 $A(\boldsymbol\eta)$ 是指数项 $\exp(\boldsymbol\eta^\top T(\mathbf x))$ 的积分或求和之对数。对这样的对数求导，会把因子 $T(\mathbf x)$ 拉下来并以 $\mathbf x$ 的概率加权，得到的正是 $T$ 的期望。

<!--en:7bd98881-->
**命题（充分统计量的均值）**。*对指数族分布 :eqref:`eq_mdl-exp_family`，有*

<!--en:d509ff8f-->
**证明**。在 :eqref:`eq_mdl-log_partition` 的积分号下求导。在使 $A(\boldsymbol\eta)<\infty$ 的自然参数集合内部，求导与积分的交换是合法的 :cite:`Folland.1999`；由 Hölder 不等式该集合为凸集，后文均取 $\boldsymbol\eta$ 在其内部。记 $Z(\boldsymbol\eta)=e^{A(\boldsymbol\eta)}=\int h(\mathbf x)e^{\boldsymbol\eta^\top T(\mathbf x)}d\mathbf x$，链式法则给出 $\nabla A = (\nabla Z)/Z$，其中

<!--en:88381bad-->
除以 $Z=e^{A}$ 会把因子 $e^{-A}$ 带进积分号内，恰好补全密度 :eqref:`eq_mdl-exp_family`：

<!--en:86caf876-->
在同样的交换条件下对 $\nabla A=(\nabla Z)/Z$ 再求一次导，便得到充分统计量的协方差矩阵：

<!--en:7d832733-->
简而言之，$A$ 的斜率是 $T$ 的均值，曲率是 $T$ 的协方差。由于每个协方差矩阵都是半正定的（对所有 $\mathbf v$ 有 $\mathbf v^\top\textrm{Cov}(T)\mathbf v=\textrm{Var}(\mathbf v^\top T)\ge0$；:numref:`subsec_mdl-psd`），对数配分函数 $A$ 永远是凸函数。

<!--en:81ac625a-->
用两个熟悉的例子验算一下。对硬币，$A(\eta)=\log(1+e^\eta)$ 给出 $A'(\eta)=\operatorname{sigmoid}(\eta)=p$（Bernoulli 均值）以及 $A''(\eta)=\operatorname{sigmoid}(\eta)\bigl(1-\operatorname{sigmoid}(\eta)\bigr)=p(1-p)$（方差）。在 $\hat\eta=\log\frac94$ 处，两者分别为 $9/13\approx0.692$ 和 $\frac{9}{13}\cdot\frac{4}{13}=\frac{36}{169}\approx0.213$。对 Poisson 分布，$A(\eta)=e^\eta$ 是自身的导数，因此在 $\lambda=4$（$\eta=\log4$）处 $A'$ 与 $A''$ 都等于 $4$。既然矩只是导数，自动微分可以直接为代码中写出的任意 $A$ 计算各阶矩。我们来验证这两个例子。

<!--en:1682f1da-->
两个导数与解析均值和方差在打印的四位有效数字上完全一致。注意，在分布目录里需要幂级数推导的 Poisson 均值等于方差这一著名性质，如今浓缩为一行：对 $A(\eta)=e^\eta$ 有 $A=A'=A''$。

<!--en:3d6bc368-->
### 作为矩匹配的最大似然

<!--en:ef636d4f-->
矩性质将最大似然化为一条格外简洁的期望条件：拟合出的模型必须复现充分统计量的样本均值。给定独立观测 $\mathbf x_1,\dots,\mathbf x_n$，对 :eqref:`eq_mdl-exp_family` 的乘积似然取负对数得

<!--en:bc1d398e-->
此处数据仅通过总和 $\sum_{i=1}^n T(\mathbf x_i)$ 进入。由于 $A$ 是凸函数而第二项关于 $\boldsymbol\eta$ 线性，负对数似然关于 $\boldsymbol\eta$ 是凸的。令其梯度为零并应用矩性质 :eqref:`eq_mdl-exp_family_moment`，得

<!--en:a9492f94-->
因此，最大似然令模型下充分统计量的期望等于观测到的样本均值，这一原则称为*矩匹配*。并且由于目标是凸的，该方程的任何解都自动是全局极小点。

<!--en:e8072e76-->
来看看这在 13 次抛掷 9 次正面的硬币上给出什么。其负对数似然为 $13A(\eta)-9\eta=13\log(1+e^\eta)-9\eta$。导数 $13\operatorname{sigmoid}(\eta)-9$ 恰好在 $\operatorname{sigmoid}(\hat\eta)=9/13$ 处为零，得 $\hat\eta=\log\frac94\approx0.811$。在此极小点处，损失等于

<!--en:80f9bd29-->
它恰好是偏置为 $9/13$ 的硬币的熵（$-\frac9{13}\log\frac9{13}-\frac4{13}\log\frac4{13}\approx0.617$）的 13 倍。在最优点处，单次抛掷的平均损失等于拟合硬币的熵。

<!--en:87945294-->
这一恒等式对每个满足 $h\equiv1$ 的指数族都成立：在 $\hat{\boldsymbol\eta}$ 处的平均负对数似然是 $A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\bar T$，而拟合分布的熵是 $A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\nabla A(\hat{\boldsymbol\eta})$。因为 $\nabla A(\hat{\boldsymbol\eta})=\bar T$，两个数值重合。

<!--en:f459688d-->
损失在极小点处的二阶导数为 $13A''(\hat\eta)=13\cdot\frac{36}{169}=\frac{36}{13}\approx2.77$。曲率大意味着损失在离开 $\hat\eta$ 时陡峭攀升，将对数几率钉得很死。13 次抛掷留下的松动余地依然不小：从 $\hat\eta\approx0.81$ 偏离 $1/\sqrt{2.77}\approx0.60$ 只会让损失上升约半奈特。:numref:`sec_mdl-maximum_likelihood` 将把这一曲率识别为 Fisher 信息并转化为误差棒。:numref:`fig_mdl-prob-log-partition` 同时展示了 $A$ 在 $\hat\eta$ 处的切线以及负对数似然的形状。

<!--en:1b322e5c-->
![左图：Bernoulli 对数配分函数 $A(\eta)=\log(1+e^\eta)$ 及其渐近线与在 $\hat\eta=\log(9/4)$ 处的切线，该切线斜率为均值 $9/13$。右图：13 次抛掷中 $x=9$ 次正面对应的负对数似然 $13A(\eta)-x\eta$（极小点在 $\hat\eta$），以及 $x=13$ 次正面对应的曲线（对所有 $\eta$ 递减，没有有限极小点）。](../img/mdl-prob-log-partition.svg)

<!--en:d41a3653-->
这里有一条重要警示：矩匹配方程 $\nabla A(\hat{\boldsymbol\eta})=\bar T$ 只有在 $\bar T$ 是族中某个成员确实能取到的均值时才有解。对 Bernoulli 硬币，实数 $\eta$ 下可达到的均值 $\operatorname{sigmoid}(\eta)$ 是开区间 $(0,1)$。如果 13 次抛掷全部正面朝上，则 $\bar T=1$ 落在边界上，无法达到。此时负对数似然变为 $13A(\eta)-13\eta=13\log(1+e^{-\eta})$，对所有 $\eta$ 单调递减：$\eta=0$ 时为 $9.01$，$\eta=5$ 时为 $0.087$，$\eta=10$ 时为 $0.0006$。它趋近于 $0$ 却永不到达，因此不存在有限极小点；随着 $\hat\eta\to\infty$，拟合概率趋向 $1$。

<!--en:109e606c-->
每当训练集中存在一个超平面将两类线性可分时，逻辑回归就会撞上同一堵墙：随着权重不断放大，损失持续下降，将权重推向无穷大。为参数加入先验（本节末尾引入）或使用权重衰减可以恢复有限最优解；:numref:`sec_mdl-maximum_likelihood` 中的练习 :exref:`ex_mdl-maximum-likelihood-small-samples-boundary` 将展开细节。

<!--en:73696a36-->
当极小点确实存在时，只要负对数似然严格凸，它就唯一。这在 $\textrm{Cov}(T)$ 正定时成立，意味着充分统计量的任何非平凡线性组合在支撑集上都不是常数；这样的参数化称为*极小参数化*。用全部 $K$ 个 logit 参数化的类别分布并非极小参数化：独热向量的 $K$ 个分量之和恒为一，因此给所有 logit 同加一个常数不会改变任何概率。结果，其负对数似然沿方向 $\mathbf 1$ 是平坦的，极小点构成一条直线而非单个点。深度学习库依然保留全部 $K$ 个 logit，并利用这一平移不变性在取指数前减去最大 logit 以保障数值稳定（:numref:`sec_softmax_concise`）。

<!--en:88369871-->
### 广义线性模型

<!--en:ea490941-->
监督学习模型根据输入 $\mathbf x$ 预测标签 $y$ 上的条件分布。*广义线性模型*从某个指数族 :eqref:`eq_mdl-exp_family` 中选取该分布，并让输入通过线性映射 $\mathbf W^\top\mathbf x$ 进入（将偏置项并入常数特征）。最简洁的选择是直接将该线性映射设为自然参数 $\boldsymbol\eta = \mathbf W^\top\mathbf x$，这种配对称为*规范链接*。记 $\boldsymbol\mu(\mathbf x) = \nabla A(\boldsymbol\eta) = \mathbb{E}[T(y)\mid\mathbf x]$ 为模型预测的充分统计量均值，则单个样本的负对数似然为 $A(\boldsymbol\eta) - \boldsymbol\eta^\top T(y) - \log h(y)$。由矩性质 :eqref:`eq_mdl-exp_family_moment`，它关于 $\boldsymbol\eta$ 的梯度就是 $\boldsymbol\mu(\mathbf x) - T(y)$。通过 $\boldsymbol\eta = \mathbf W^\top\mathbf x$ 应用链式法则立刻给出

<!--en:e085ef9d-->
无论属于哪个指数族，梯度永远是输入乘以预测误差——预测均值减去观测统计量。手握矩性质，本节开篇的谜团两行便迎刃而解。此外，由于该损失是凸函数 $A$ 与 $\mathbf W$ 的线性函数的复合再加上线性项，它关于 $\mathbf W$ 是凸的。注意这种简洁梯度专属于规范链接：:numref:`subsec_mdl-softmax-origins` 中的 probit 模型把同样的线性得分送入高斯 CDF，其梯度就会多出一个随预测变化的额外因子。只需更换指数族，便得出四种常见模型：

<!--en:8675ed42-->
| 标签 $y$ | 分布族 | $T(y)$ | 均值 $\boldsymbol\mu(\mathbf x)$ | 模型 |

<!--en:7c7f0de8-->
| 实数 | 高斯（方差 1） | $y$ | $\eta$ | 线性回归 |

<!--en:01e50342-->
| 是或否 | Bernoulli | $y \in \{0, 1\}$ | $\operatorname{sigmoid}(\eta)$ | 逻辑回归 |

<!--en:a24cb1ac-->
| $K$ 个类别之一 | 类别分布 | 独热 $\mathbf y$ | $\mathrm{softmax}(\boldsymbol\eta)$ | softmax 回归 |

<!--en:a99e5965-->
| 计数 | Poisson | $y$ | $e^{\eta}$ | Poisson 回归 |

<!--en:6e359d6e-->
用一个不太常见的标签来看看这条法则：考虑针对计数数据的 Poisson 模型。如果模型对某个输入预测均值 $e^\eta=3$ 而观测计数为 $y=5$，那么损失关于 $\eta$ 的梯度为 $3-5=-2$。因此一步梯度下降会增大 $\eta$，将预测均值朝 $5$ 推高。

<!--en:03db5103-->
在第一行中，把高斯方差固定为 $1$ 会将二次项 $e^{-y^2/2}$ 归入基础测度 $h(y)$，因此负对数似然与 :numref:`sec_linear_regression` 中的平方损失仅相差一个加性常数。深度神经网络原封不动地保留了这最后一层（映射到自然参数的线性层，后接该族的负对数似然），只是把原始输入 $\mathbf x$ 换成了学习到的表示。尽管整体损失关于网络权重不再是凸的，它在输出层关于自然参数的梯度依然保持为“预测减观测”:cite:`Bishop.2006`。

<!--en:33ee911f-->
## Softmax 的起源

<!--en:5b50a897-->
全书正文中，分类器都使用 *softmax* 将 $K$ 维 logit 向量 $\mathbf z$ 转化为类别概率：

<!--en:5393518e-->
我们刚才已看到该映射从指数族表中的类别分布一行自然浮现。它具备显而易见的优良性质：每个概率都随自身 logit 增大而增大，且所有概率均为正且总和为一。不过许多其他映射同样具备这些性质，例如对 $\log(1+e^{z_k})$ 而非 $e^{z_k}$ 做归一化，也能得到保持 logit 排序的正概率。令 softmax 脱颖而出的是 logit 之差即对数几率：$z_i-z_j=\log(p_i/p_j)$。令人惊奇的是，来自三个不同领域的三条独立论证竟然全部汇合到这一完全相同的公式：带噪人类选择模型、统计物理中的 Boltzmann 分布，以及指数族。第三条最短，也是本节其余部分唯一依赖的一条。

<!--en:a1f7832c-->
### 带噪选择与 Gumbel 噪声

<!--en:a7bad269-->
第一条论证刻画离散标签最初是如何生成的。想象一位决策者（例如挑选商品的顾客或标注图像的标注员），他为每个选项 $k$ 赋予一个潜在得分 $z_k$，但偶尔会出差错。刻画带噪选择的自然方式是在每个得分上加入独立随机噪声 $\epsilon_k$，再选出扰动后得分最高的选项：

<!--en:2e74d1c1-->
在该模型下，类别 $k$ 的概率就是选项 $k$ 赢得这场带噪角逐的概率，因此其公式由噪声分布决定。大多数人最先想到的是高斯噪声。当只有两个选项且 $\epsilon_k\sim\mathcal N(0,s^2)$ 时，选项 1 胜出当且仅当 $\epsilon_2-\epsilon_1<z_1-z_2$。由于差值 $\epsilon_2-\epsilon_1$ 本身服从方差为 $2s^2$ 的高斯分布，胜出概率为

<!--en:adcf4f10-->
其中 $\Phi$ 表示标准高斯 CDF（$\phi$ 表示其密度）。这就是 *probit* 模型：选择概率只依赖于以噪声尺度衡量的得分差。

<!--en:27834be4-->
遗憾的是，只要选项超过两个，probit 模型就失去了闭式解。选项 $k$ 击败全部 $K-1$ 个对手的概率变成 $K-1$ 个高斯 CDF 乘积的积分，没有初等公式，在每一步训练中对每个样本都必须连同其梯度一起数值积分。

<!--en:55934ac7-->
将高斯噪声换成 Gumbel 噪声可以彻底消除这一积分。标准 *Gumbel* 分布的 CDF 为 $G(x)=\exp(-e^{-x})$。它在极值理论中自然出现，是从指数衰减尾部（如高斯或指数分布）独立抽取大量样本后，经适当平移和缩放的最大值的极限分布 :cite:`Gumbel.1954`；:citet:`McFadden.1974` 将其引入经济学选择建模。

<!--en:cabb008d-->
**命题（Gumbel 噪声给出 softmax）**。*若 $\epsilon_1,\dots,\epsilon_K$ 为独立标准 Gumbel 随机变量，则带噪 argmax 服从 softmax 分布：*

<!--en:a2153339-->
**证明**。令 $S=\sum_j e^{z_j}$。每个扰动得分 $z_j+\epsilon_j$ 的 CDF 为 $G(t-z_j)=\exp(-e^{z_j}e^{-t})$。在选项 $k$ 取得得分 $t=z_k+\epsilon_k$ 的条件下，独立性意味着其余 $K-1$ 个选项全部低于 $t$ 的概率为 $\prod_{j\ne k}\exp(-e^{z_j}e^{-t})=\exp\bigl(-(S-e^{z_k})e^{-t}\bigr)$。乘以 $t=z_k+\epsilon_k$ 的密度 $e^{z_k}e^{-t}\exp(-e^{z_k}e^{-t})$，对 $t$ 积分并作代换 $v=e^{-t}$，得

<!--en:b1ca4a39-->
计算之所以顺利闭合，是因为多个 Gumbel CDF 的乘积仍是 Gumbel CDF。在全部 $K$ 个选项上，最高得分满足 $P\bigl(\max_j(z_j+\epsilon_j)\le t\bigr)=\exp(-Se^{-t})=G(t-\log S)$，这意味着胜出得分无非是平移了 log-sum-exp $\log\sum_j e^{z_j}$ 的标准 Gumbel 变量。从这个视角看，log-sum-exp 充当 logit 的平滑最大值，而它的梯度——softmax——给出每个选项取得最大值的概率。练习 :exref:`ex_mdl-distributions-exponential-races` 用相互竞争的指数等待时间提供了同一恒等式的第二种证明。

<!--en:892b68b7-->
反过来读，该命题本身还是一个采样算法：要从 $\mathrm{softmax}(\mathbf z)$ 中抽取一个类别，只需给每个 logit 加上独立标准 Gumbel 噪声并取 argmax。这就是广泛使用的 *Gumbel-max 技巧*。

<!--en:9a99b6f2-->
在 :numref:`subsec_mdl-softmax-origins` 的剩余部分，我们沿用正文约定，用 $T$ 表示温度而非充分统计量。因为对任意 $T>0$ 都有 $\operatorname{argmax}_k(z_k+T\epsilon_k)=\operatorname{argmax}_k(z_k/T+\epsilon_k)$，将 Gumbel 噪声缩放 $T$ 倍即等价于从 $\mathrm{softmax}(\mathbf z/T)$ 中采样：噪声越大的决策对应越高的温度。让我们在四个 logit 上以 $T=1$ 与 $T=2$ 分别抽取 $10^5$ 次选择，直接检验 Gumbel-max 技巧的经验胜率是否与精确 softmax 概率一致。

<!--en:25c0fed9-->
经验频率与 $\mathrm{softmax}(\mathbf z/T)$ 的吻合度在千分之几以内，正好处于 $10^5$ 次抽样的蒙特卡洛噪声下限。将噪声尺度加倍与将 logit 减半对胜率的平坦化效果完全一致。

<!--en:2962e934-->
当只有两个选项时，两个独立标准 Gumbel 随机变量之差服从 CDF 为 $\operatorname{sigmoid}(x)=1/(1+e^{-x})$ 的 logistic 分布，因此这一 *logit* 模型给出 $P(y=1)=\operatorname{sigmoid}(z_1-z_2)$。由于 sigmoid 紧贴缩放后的高斯 CDF（对所有 $x$ 有 $|\operatorname{sigmoid}(1.7x)-\Phi(x)|<0.01$），拟合出的 probit 模型与 logit 模型在普通样本上给出几乎相同的概率。两者的分歧出现在尾部：对一个高置信度错标异常值，logit 损失仅随得分差线性增长，而 probit 损失呈二次增长，使异常值对 probit 拟合的拉扯力度大得多（练习 :exref:`ex_mdl-distributions-probit-logit`）。

<!--en:73c2844b-->
### 温度与 Boltzmann 分布

<!--en:59ec1010-->
第二条论证来自统计物理，完全相同的指数律主宰着能量状态。处于温度 $T$ 热平衡态的物理系统（例如气体中的分子）占据能量为 $E_k$ 的状态 $k$ 的概率为

<!--en:5852bb1f-->
其中 $k_{\mathrm B}$ 是 Boltzmann 常数。能量越低的状态概率越高，而温度 $T$ 控制概率向低能态集中的尖锐程度。Boltzmann 为气体分子发现了这一分布，:citet:`Gibbs.1902` 则在其上建立了统计力学。若以能量单位度量温度（令 $k_{\mathrm B}=1$）并将能量等同于负 logit（$E_k=-z_k$），Boltzmann 定律就化为 $\mathrm{softmax}(\mathbf z/T)$。在这种语言中，logit 就是负能量，而最可能的类别就是能量最低的状态。

<!--en:e52f6dd0-->
我们的最大熵命题无需借助物理学就能导出同一公式。物理学家固定平均能量而不作其他假设；在分类问题中，对应的约束是固定平均 logit $\sum_k p_k z_k$。把 $K$ 个类别看作 $h\equiv1$ 的结果，并将 logit $z_k$ 视为统计量。在 $K$ 个类别上达到给定平均 logit（严格介于 $\mathbf z$ 的最小值与最大值之间）的所有分布中，最大熵分布为 $p_k\propto e^{\eta z_k}$。只要目标均值高于 logit 的无权平均，就有 $\eta>0$，令 $T=1/\eta$ 即还原 $\mathrm{softmax}(\mathbf z/T)$。随着温度 $T$ 从 $\infty$ 冷却至 $0$，平均 logit 从 logit 的算术平均平滑上升到其最大值。在模拟所用的 logit $\mathbf z=(2,1,0.1,-1)$ 上，标准 softmax（$T=1$）达到的平均 logit 为 $1.49$，位于无权平均 $0.525$ 与最大值 $2$ 之间。

<!--en:2eb0108f-->
### 作为指数族的类别分布

<!--en:8b88ca6f-->
第三条论证正是我们在本节前半部分已经揭开的结论。将类别标签编码为独热向量 $\mathbf y$，类别分布可写为 $P(\mathbf y)=\exp\bigl(\mathbf z^\top\mathbf y-A(\mathbf z)\bigr)$，其对数配分函数为 $A(\mathbf z)=\log\sum_k e^{z_k}$，是一个以 logit 为自然参数的指数族。由矩性质，其均值为 $\nabla A(\mathbf z)=\mathrm{softmax}(\mathbf z)=\mathbb{E}[\mathbf y]$。它的负对数似然关于 $\mathbf z$ 自动为凸，且由 :eqref:`eq_mdl-glm-gradient`，其梯度直接就是 $\mathrm{softmax}(\mathbf z)-\mathbf y$。

<!--en:85ae35e7-->
三条论证殊途同归，但各自照亮了 softmax 的不同侧面：带噪选择送来精确采样器，Boltzmann 分布阐明温度缩放，指数族则提供了凸损失与不费吹灰之力的梯度。

<!--en:878705db-->
## 共轭先验

<!--en:7099f5dc-->
最大似然把 13 次抛掷中的 9 次正面压缩成了单个数字 $9/13$。单靠一个点估计无法告诉我们该对它抱有多大信心：13 次中 9 次正面与 1300 次中 900 次正面给出完全相同的比值。把我们的认识表示为硬币偏置上的一个概率分布，就能直接刻画这种不确定性；更理想的是，每当迎来一次新抛掷，它应当只需一次简单更新就能吸收新证据，而不必从头重算。

<!--en:2451d40c-->
从这里开始，我们把偏置本身视作未知随机量并记作 $\theta$，与后几节的记号保持一致。在见到数据之前关于 $\theta$ 的分布称为*先验*。贝叶斯法则将先验乘以似然再做归一化，$p(\theta\mid x)\propto p(\theta)\,P(x\mid\theta)$，得到*后验*。若后验与先验属于完全相同的分布族，使得观测数据仅仅更新其参数，就称该先验与该似然*共轭*。

<!--en:f8b6497e-->
### 硬币上的 Beta 先验

<!--en:9fe2b8c2-->
硬币偏置上的先验必须是支撑在 $[0,1]$ 上的密度。视作 $\theta$ 的函数时，$n$ 次抛掷中出现 $x$ 次正面的似然为 $\theta^x(1-\theta)^{n-x}$，因此具有相同代数形式的先验只需通过指数相加就能与之合并。它的归一化常数用到 :numref:`sec_mdl-distributions` 中的 Gamma 函数 $\Gamma(z)=\int_0^\infty t^{z-1}e^{-t}\,dt$，该函数借由 $\Gamma(z+1)=z\,\Gamma(z)$ 与 $\Gamma(n+1)=n!$ 推广了阶乘。参数为 $a,b>0$ 的 *Beta* 分布具有如下密度：

<!--en:633edf0f-->
其中归一化常数 $B(a,b)=\int_0^1\theta^{a-1}(1-\theta)^{b-1}d\theta$ 等于 $\Gamma(a)\Gamma(b)/\Gamma(a+b)$。由该归一化常数可毫不费力地算出均值，因为给密度乘以 $\theta$ 只是把 $a$ 加一：

<!--en:0c227b31-->
其中利用 $\Gamma(a+1)=a\,\Gamma(a)$ 与 $\Gamma(a+b+1)=(a+b)\Gamma(a+b)$ 约去了 Gamma 因子。将同一技巧应用两次即可求得方差；记均值为 $m=a/(a+b)$，有

<!--en:73a35dad-->
$a+b$ 越大，密度就越紧密地聚集在均值周围；而 $a=b=1$ 给出 $[0,1]$ 上的平坦均匀密度。

<!--en:828727da-->
现在假设我们在 $n$ 次抛掷中观测到 $x$ 次正面。将先验与似然相乘，指数直接相加：

<!--en:9d60fd08-->
归一化后，它依然是 Beta 密度，只是参数加上了观测计数：

<!--en:800066a4-->
这一更新具有清晰的*伪计数*解释：$a$ 与 $b$ 充当先验的正面和反面计数，见到 $x$ 次正面和 $n-x$ 次反面后只需把它们累加进账即可。后验均值

<!--en:c43bdeb0-->
就是计入这些伪计数后的正面比例。它介于先验均值 $a/(a+b)$ 与最大似然估计 $x/n$ 之间，并随 $n$ 增大而收敛到 $x/n$。

<!--en:6718f61f-->
需要注意一个微妙差别：先验“抵得上多少次抛掷”取决于你计算的是哪个汇总量。当两个后验参数都大于 $1$ 时，后验众数为 $(a+x-1)/(a+b+n-2)$，因此先验对众数贡献了 $a-1$ 次正面与 $b-1$ 次反面。为了彻底理清这一约定：*$a$ 与 $b$ 是后验均值的伪计数，而 $a-1$ 与 $b-1$ 是后验众数的伪计数*。在均匀先验 $\mathrm{Beta}(1,1)$ 下，后验均值包含一次想象的正面和一次想象的反面，而后验众数则不含任何伪计数。

<!--en:0e08e91e-->
带着均匀先验回到本章的硬币：13 次抛掷中的 9 次正面把 $\mathrm{Beta}(1,1)$ 更新为 $\mathrm{Beta}(10,5)$。其后验均值为 $10/15=2/3$，这就是经典的 *Laplace 继承法则* $(x+1)/(n+2)$ :cite:`Laplace.1814`。其众数 $9/13$ 与最大似然估计重合，标准差为 $\sqrt{(2/3)(1/3)/16}\approx0.118$。

<!--en:4eab466e-->
如果我们改为见到 130 次抛掷中的 90 次正面，后验会收紧为 $\mathrm{Beta}(91,41)$，均值为 $0.689$，标准差为 $0.040$。收集十倍的抛掷次数使标准差缩小了 $2.9\approx\sqrt{133/16}$ 倍：后验不确定性以 $1/\sqrt n$ 的速率收窄，这正是我们在 :numref:`sec_mdl-statistics` 中将为标准误看到的同一标度律。

<!--en:d17a6c8c-->
对于下一次抛掷落正面的概率，我们应当赋予多少？给定 $\theta$ 时该概率为 $\theta$；按后验信念求平均得 $P(\text{heads}\mid x)=\int_0^1\theta\,p(\theta\mid x)\,d\theta=\mathbb{E}[\theta\mid x]$。对我们的硬币，这一预测概率是 $2/3$：Laplace 法则直接给出了下一次出现正面的概率。

<!--en:9b62746d-->
共轭性免去了计算 贝叶斯法则中归一化积分的麻烦。如果先验不共轭怎么办？在一维情形下，只需在 $\theta$ 的细网格上计算先验与似然的乘积并对总和归一化即可。考虑放在自然参数上的高斯先验 $\eta\sim\mathcal N(0,1)$——:numref:`sec_mdl-bayesian-computation` 将对 逻辑回归权重施加同类先验。它表达了“硬币大概率接近均匀”的信念，且与 Bernoulli 似然不共轭：由变量替换，它在 $\theta$ 上的密度为 $\phi(\eta)/\bigl(\theta(1-\theta)\bigr)$（其中 $\phi$ 为标准高斯密度），并非 Beta 密度。让我们在同一网格上计算两种先验下的后验并比较其汇总统计量。

<!--en:4c3d0be0-->
在均匀先验下，网格精确复现了 $\mathrm{Beta}(10,5)$ 的矩：均值 $0.667$、标准差 $0.118$、众数 $9/13\approx0.692$。在对数几率上放置高斯先验把后验拉向均匀硬币，将均值降至 $0.644$、众数降至 $0.665$，标准差略降至 $0.111$。网格处理非共轭先验和共轭先验一样轻松，但这仅仅因为 $\theta$ 是标量；:numref:`sec_mdl-bayesian-computation` 将发展可扩展到高维参数向量的方法。:numref:`fig_mdl-prob-beta-posterior` 可视化了随着抛掷累积 Beta 后验如何不断变尖。

<!--en:cddbce70-->
![硬币偏置 $\theta$ 的贝叶斯更新。左图：平坦的 $\mathrm{Beta}(1,1)$ 先验。中图：真实偏置为 $\theta^\ast=0.7$（虚线）的硬币在 13 次抛掷出现 9 次正面后的 $\mathrm{Beta}(10,5)$ 后验，均值 $2/3$、标准差 $0.12$。右图：130 次抛掷后的 $\mathrm{Beta}(91,41)$ 后验，标准差 $0.04$。每次更新都将观测到的正面与反面次数加到伪计数上，后验宽度按 $1/\sqrt{n}$ 收缩。](../img/mdl-prob-beta-posterior.svg)

<!--en:3809838a-->
### 每个指数族都拥有共轭先验

<!--en:82c4ff89-->
乍看之下，Beta 更新仿佛是走运的代数巧合。事实上，这是指数族的普遍性质：每一个指数族都允许共轭先验，而更新它永远只是把充分统计量相加。

<!--en:5e3c2112-->
**命题（共轭先验）**。*考虑似然 :eqref:`eq_mdl-exp_family` 以及施加在其自然参数上的先验*

<!--en:1dd6cab9-->
*其中 $\boldsymbol\nu\in\mathbb R^d$ 与 $\kappa\in\mathbb R$ 的选取保证该密度可归一化。在 $n$ 个独立观测 $\mathbf x_1,\dots,\mathbf x_n$ 之后，后验保持完全相同的形式，只需将 $\boldsymbol\nu$ 更新为 $\boldsymbol\nu+\sum_i T(\mathbf x_i)$、将 $\kappa$ 更新为 $\kappa+n$。*

<!--en:8873285a-->
**证明**。略去不依赖 $\boldsymbol\eta$ 的因子，似然贡献 $\exp\bigl(\boldsymbol\eta^\top\sum_i T(\mathbf x_i)-nA(\boldsymbol\eta)\bigr)$。将其与先验相乘，一行即可合并指数：

<!--en:0c68e38d-->
将该乘积归一化即得后验，因此后验属于同一分布族，更新后的参数为 $\boldsymbol\nu+\sum_i T(\mathbf x_i)$ 与 $\kappa+n$。$\blacksquare$

<!--en:7092ed76-->
先验参数 $\boldsymbol\nu$ 与 $\kappa$ 称为*超参数*，表现得就像*伪数据*：$\boldsymbol\nu$ 充当先验的充分统计量总和，$\kappa$ 充当先验样本量 :cite:`Bishop.2006`。对 Bernoulli 硬币，该先验是按 logit $\eta=\log\frac{\theta}{1-\theta}$ 写出的；从 $\eta$ 到 $\theta$ 作变量替换会将其变为 $\mathrm{Beta}(\nu,\kappa-\nu)$，而一般更新 $\nu\to\nu+x$、$\kappa\to\kappa+n$ 正好复现了 Beta 更新 $a\to a+x$、$b\to b+n-x$。练习 :exref:`ex_mdl-distributions-conjugate-recipe` 完整推导了包括 Jacobian 在内的这一变量替换。

<!--en:043d51e3-->
### Gamma–Poisson 与 Dirichlet–多项共轭对

<!--en:7b679fb7-->
另外两对广泛使用的共轭先验遵循完全相同的模式，一对用于事件速率，一对用于词或类别的概率向量。视作速率 $\lambda$ 的函数时，$n$ 个 Poisson 计数 $x_1,\dots,x_n$ 的似然正比于 $\lambda^{\sum_i x_i}e^{-n\lambda}$。匹配的共轭先验是形状为 $a>0$、速率为 $b>0$ 的 *Gamma* 分布，其在 $\lambda>0$ 上的密度为 $\mathrm{Gamma}(\lambda\mid a,b)=\frac{b^a}{\Gamma(a)}\lambda^{a-1}e^{-b\lambda}$（均值 $a/b$）。将先验与似然相乘得到后验 $\mathrm{Gamma}\bigl(a+\sum_i x_i,\ b+n\bigr)$，因此先验编码了分布在 $b$ 个想象时间段内的 $a$ 次想象事件。练习 :exref:`ex_mdl-distributions-conjugate-recipe` 直接从上述一般命题导出了这一共轭对。

<!--en:ef9a8d64-->
要把 Beta 先验从两种结果推广到 $K$ 个类别，我们使用 *Dirichlet* 分布——定义在满足 $p_k\ge0$ 且 $\sum_k p_k=1$ 的概率向量 $\mathbf p$ 上的密度。在集中度参数 $a_k>0$ 下，其密度为

<!--en:fa121c8f-->
其均值为 $\mathbb{E}[p_k]=a_k/\sum_j a_j$，并在 $K=2$ 时退化为 Beta 分布。观测到类别计数 $x_1,\dots,x_K$ 给出正比于 $\prod_k p_k^{x_k}$ 的似然，因此后验为 $\mathrm{Dir}(\mathbf a+\mathbf x)$：每个类别的观测计数直接加到其伪计数上。

<!--en:6281e28b-->
为了看清这在实践中的意义，假设一个三词词表观测到计数 $(3,0,1)$。最大似然估计 $(0.75,0,0.25)$ 会给未见的第二个词赋予零概率，使得未来任何包含该词的文档看起来都概率为零。在 $\mathbf p$ 上放置均匀先验 $\mathrm{Dir}(1,1,1)$ 会得到后验 $\mathrm{Dir}(4,1,2)$，其均值为 $(4/7,1/7,2/7)\approx(0.571,0.143,0.286)$。在归一化前给每个计数加一的做法称为*加一平滑*，本质上就是该 Dirichlet 先验下的后验均值；:numref:`sec_mdl-naive_bayes` 中的朴素贝叶斯分类器用到了其中的二分类情形。

<!--en:a3d30cc9-->
闭式后验是例外而非常态：在共轭对之外，贝叶斯推断需要数值近似（:numref:`sec_mdl-bayesian-computation`）。但在进入那一主题之前，我们还需要回答一个关于点估计的更基本问题：从 13 次抛掷中我们得到了不带误差棒的单个数字 $9/13$——$9/13$ 距离真实偏置可能有多远，而且 13 次中 11 次正面的硬币与 9 次正面的硬币真的有差别吗？:numref:`sec_mdl-statistics` 将解答这些问题。

<!--en:30ac03ff-->
## 小结

<!--en:9552448f-->
目录中几乎每一种分布都共享指数族形式 $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$，其中数据与参数仅通过内积 $\boldsymbol\eta^\top T(\mathbf x)$ 交互，而在固定统计量均值下最大化熵恰好产生这一形式。对对数配分函数 $A$ 求导可直接生成各阶矩：$\nabla A$ 是 $T$ 的均值，$\nabla^2 A$ 是其协方差，由此立即证明 $A$ 为凸函数。因此，最大似然是一个凸优化问题，它将模型下充分统计量的期望与样本均值对齐，且只要该样本均值可达就存在有限解。把指数族与其规范链接配对便得到广义线性模型，其梯度恒为“输入乘以预测减观测”，统一了线性、logistic、softmax 与 Poisson 回归，同时也解释了为何 probit 等非规范链接表现不同。Softmax 作为类别分布族的均值映射浮现（同时也可从 Gumbel 噪声与 Boltzmann 分布导出）。最后，每个指数族都允许一个仅需累加充分统计量即可更新的共轭先验；对硬币而言，$\mathrm{Beta}(a,b)$ 为后验均值贡献 $a$ 与 $b$ 个伪计数，为后验众数贡献 $a-1$ 与 $b-1$ 个伪计数。

<!--en:2294243a-->
## 练习

<!--en:a1640575-->
1. **指数竞速**。设 $X_1,\dots,X_m$ 相互独立且 $X_i\sim\mathrm{Exp}(\lambda_i)$，例如 $m$ 条独立事件流中下一次事件的等待时间。
    1. 证明 $\min_i X_i\sim\mathrm{Exp}\bigl(\sum_i\lambda_i\bigr)$。
    1. 证明第 $j$ 条事件流率先触发的概率为 $P\bigl(X_j=\min_i X_i\bigr)=\lambda_j/\sum_i\lambda_i$。
    1. 设 $V_1,\dots,V_K$ 为独立 $\mathrm{Exp}(1)$ 变量，$\mathbf z\in\mathbb R^K$ 为 logit 向量。利用 (b) 证明 $\operatorname{argmax}_k\,(z_k-\log V_k)$ 按 softmax 概率 :eqref:`eq_mdl-exp_family_softmax` 分布。由于 $-\log V_k$ 服从标准 Gumbel 分布，这是 Gumbel 噪声导出 softmax 的第二种证明。
   :exlabel:`ex_mdl-distributions-exponential-races`

<!--en:7dcf7bc5-->
1. **整数上的最大熵**。考虑 $\{0,1,2,\dots\}$ 上具有固定均值 $m>0$ 的分布 $(p_0,p_1,p_2,\dots)$。
    1. 在约束 $\sum_k p_k=1$ 与 $\sum_k k\,p_k=m$ 下，使用 Lagrange 乘子法（:numref:`subsec_mdl-lagrange-multipliers`）最大化 Shannon 熵 $H[p]=-\sum_k p_k\log p_k$。证明驻点是几何分布 $p_k=(1-r)\,r^k$，并用 $m$ 表示 $r$。
    1. 对相对于 $h(k)=1/k!$ 的熵 $H_h[p]=-\sum_k p_k\log\bigl(p_k/h(k)\bigr)$ 重复上述推导，证明驻点是 $\mathrm{Poisson}(m)$。
    1. 在 $m=4$ 处数值计算两种分布的 Shannon 熵。哪一个更大，为何必然如此？比较两种分布下的 $P(X\ge15)$。基础测度的选择编码了对大计数的何种假设？
    1. Lagrange 函数的驻点未必是极大值点。将 (a) 与 (b) 中的两种分布分别表示为均值为 $m$ 的指数族成员，用最大熵命题证明它们确为全局最大化者。
   :exlabel:`ex_mdl-distributions-max-entropy-integers`

<!--en:e793a596-->
1. **从对数配分函数求矩**。矩性质 :eqref:`eq_mdl-exp_family_moment` 及其二阶形式 $\nabla^2A=\textrm{Cov}(T)$ 将矩计算转化为求导。
    1. 对 Poisson 分布，$A(\eta)=e^\eta$。从 $A$ 推导其均值与方差。函数 $A$ 的哪条性质使两者相等？
    1. 对高斯分布，自然参数为 $\eta_1=\mu/\sigma^2$ 与 $\eta_2=-1/(2\sigma^2)$。证明 $A=-\eta_1^2/(4\eta_2)-\frac12\log(-2\eta_2)$，并对其求导还原 $\mathbb{E}[x]$、$\mathbb{E}[x^2]$、$\textrm{Var}(x)$ 与 $\textrm{Cov}(x,x^2)$。
    1. 位置 $\mu$ 固定、尺度为 $b$ 的 Laplace 分布具有充分统计量 $T(x)=|x-\mu|$。将其写成 :eqref:`eq_mdl-exp_family` 的形式，并用 $A$ 计算 $\mathbb{E}\,|x-\mu|$ 与 $\textrm{Var}|x-\mu|$。将结果与 Laplace 方差 $2b^2$ 核对。
    1. 对 $n$ 个高斯观测，写出两条矩匹配方程 $\nabla A(\hat{\boldsymbol\eta})=\bar T$，并解出 $\hat\mu$ 与 $\hat\sigma^2$。当 $n=1$ 时会发生什么？将你的答案与“$\bar T$ 必须是可达均值”这一条件联系起来。
   :exlabel:`ex_mdl-distributions-log-partition-moments`

<!--en:b67b2ede-->
1. [code] **Probit 与 logit**。对得分差为 $m=z_1-z_2$ 的二分类问题，logit 模型给出 $P(y=1)=\operatorname{sigmoid}(m)$，噪声尺度为 $s$ 的 probit 模型给出 $P(y=1)=\Phi\bigl(m/(\sqrt2\,s)\bigr)$。
    1. 证明两个独立标准 Gumbel 变量之差的 CDF 为 $\operatorname{sigmoid}(x)$。标准 Gumbel 分布的方差为 $\pi^2/6$。求使 CDF 为 $\operatorname{sigmoid}(cx)$ 的分布与标准高斯一样具有方差 1 的尺度 $c$。
    1. 数值求解最小化 $\max_x|\operatorname{sigmoid}(cx)-\Phi(x)|$ 的尺度 $c$ 以及该最大值。为什么这一尺度小于 (a) 中的尺度？
    1. 设一个第 2 类样本位于决策边界错误的一侧，满足 $m>0$。证明它在 logit 模型下的负对数似然 $-\log\operatorname{sigmoid}(-m)$ 介于 $m$ 与 $m+e^{-m}$ 之间，且关于 $m$ 的导数小于 1。利用 $x>0$ 时的界 $\frac{x}{1+x^2}\,\phi(x)\le1-\Phi(x)\le\frac{\phi(x)}{x}$，证明它在 probit 模型下的负对数似然 $-\log\Phi\bigl(-m/(\sqrt2\,s)\bigr)$ 按 $m^2/(4s^2)$ 增长，且其导数随 $m$ 线性增长。
    1. 抽取 100 个第 1 类输入 $x\sim\mathcal N(1,1)$ 与 100 个第 2 类输入 $x\sim\mathcal N(-1,1)$，令 $m=wx+b$。在两个模型下均用最大似然拟合 $(w,b)$。接着在 $x=6$ 处加入三个标记为第 2 类的样本并重新拟合。对每个模型计算加入错标样本后的斜率 $w$ 与加入前斜率之比，并用 (c) 解释两者的差异。请使用 `scipy.special.log_ndtr` 等数值稳定的函数计算 $\log\Phi$。
   :exlabel:`ex_mdl-distributions-probit-logit`

<!--en:51ae1622-->
1. **极小类别分布族**。● 将类别结果编码为独热向量 $\mathbf x\in\{0,1\}^K$，类别概率为 $\mathbf p=\mathrm{softmax}(\mathbf z)$，写成 $T(\mathbf x)=\mathbf x$、自然参数 $\mathbf z$、$A(\mathbf z)=\log\sum_ke^{z_k}$ 的指数族。
    1. 计算 $\nabla^2 A(\mathbf z)$，证明它等于独热向量 $\mathbf x$ 的协方差 $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$（每个独热向量满足 $\mathbf x\mathbf x^\top=\operatorname{diag}(\mathbf x)$）。证明 $\nabla^2A(\mathbf z)\,\mathbf 1=\mathbf 0$，且数据集负对数似然的梯度在每个 $\mathbf z$ 处都与 $\mathbf 1$ 正交。假设所有类别都在数据中出现，从起点 $\mathbf z_0$ 出发对 logit 运行小步长梯度下降。梯度下降永远不会改变 $\mathbf z$ 的哪一个函数？它因此会收敛到哪一个极小点？
    1. 固定 $z_K=0$。这给出了 $\boldsymbol\eta=(z_1,\dots,z_{K-1})$ 与 $T(\mathbf x)=(x_1,\dots,x_{K-1})$ 的极小表示。证明只要每个 $p_k>0$，$\nabla^2A(\boldsymbol\eta)$ 就正定。给定各类别计数 $n_1,\dots,n_K$，求解矩匹配条件 $\nabla A(\hat{\boldsymbol\eta})=\bar T$ 得到最大似然解 $\hat{\boldsymbol\eta}$。如果某个类别有 $n_k=0$ 会怎样？
   :exlabel:`ex_mdl-distributions-minimal-categorical`

<!--en:194c095c-->
1. [code] **Poisson 回归**。● 针对计数的广义线性模型令 Poisson 分布的自然参数为特征的仿射函数：$y_i\mid\mathbf x_i\sim\mathrm{Poisson}(e^{\eta_i})$，其中 $\eta_i=\mathbf w^\top\mathbf x_i+b$。
    1. 利用负对数似然 :eqref:`eq_mdl-exp_family_nll` 写出关于 $(\mathbf w,b)$ 的损失函数，计算其梯度与 Hessian，并证明损失是凸的。零梯度条件对拟合均值 $\hat m_i=e^{\hat\eta_i}$ 施加了哪些方程？
    1. 生成 $n=1000$ 个样本，满足 $\mathbf x_i\sim\mathcal N(\mathbf 0,\mathbf I_2)$、$\mathbf w=(-0.3,1.0)$、$b=0.5$。从零出发，用 Newton 法（对损失 $L$ 反复迭代 $\mathbf u\leftarrow\mathbf u-\bigl(\nabla^2L(\mathbf u)\bigr)^{-1}\nabla L(\mathbf u)$）拟合 $\mathbf u=(\mathbf w,b)$，并在解处验证 (a) 中的方程。
    1. 将每个速率乘以独立的、均值为 $1$ 的 $g_i\sim\mathrm{Gamma}(1,1)$，使计数过度离散而条件均值仍保持为 $e^{\eta_i}$。在 $200$ 份带乘子数据集与 $200$ 份不带乘子数据集上分别拟合 Poisson 模型，比较跨数据集参数估计的均值与标准差，并用 (a) 中的方程解释均值的表现。
   :exlabel:`ex_mdl-distributions-poisson-regression`

<!--en:a682c82f-->
1. **从自然参数构造共轭先验**。● 对标量自然参数 $\eta$，共轭先验 :eqref:`eq_mdl-exp_family_conjugate` 写作 $p(\eta)\propto\exp\bigl(\nu\,\eta-\kappa\,A(\eta)\bigr)$，$n$ 个观测按 $\nu\to\nu+\sum_i T(x_i)$ 与 $\kappa\to\kappa+n$ 更新它。
    1. 对 Poisson 分布，$\eta=\log\lambda$ 且 $A(\eta)=e^\eta$。从 $\eta$ 到 $\lambda$ 作变量替换（包含 Jacobian），证明 $\lambda$ 上的先验是 Gamma 分布。指明其形状与速率参数，并验证上述更新复现了 :numref:`subsec_mdl-other-conjugate-pairs` 中的 Gamma 后验。
    1. 对 Bernoulli 分布，$\eta=\log\frac{\theta}{1-\theta}$ 且 $A(\eta)=\log(1+e^\eta)$。证明 $\theta$ 上的先验是 $\mathrm{Beta}(\nu,\kappa-\nu)$，并找出使其可归一化的 $(\nu,\kappa)$ 取值范围。
    1. 取 logit 上的平坦先验 $\nu=\kappa=0$。它在 $\theta$ 上诱导出什么密度，该密度是否可归一化？在 $n$ 次抛掷出现 $x$ 次正面后，后验何时可归一化，其均值是多少？将其与 $\theta$ 上均匀先验 $\mathrm{Beta}(1,1)$ 下的后验 :eqref:`eq_mdl-beta_posterior` 均值对比。这一对比说明“平坦先验”这一说法存在什么问题？
   :exlabel:`ex_mdl-distributions-conjugate-recipe`

<!--en:2a77e68d-->
[讨论](https://d2l.discourse.group/t/36862)

<!--en:c3ce7f3d-->
指数族：充分统计量、累积量、最大熵与共轭性<br>**规范形式 $h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ · 最大熵 · $\nabla A = \mathbb{E}[T]$ 与 $\nabla^2 A = \mathrm{Cov}(T)$ · GLM · softmax 起源 · 共轭先验**

<!--en:75ed21f2-->
::: {.slide title="四种回归，四种损失，同一个梯度"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:07628c5b-->
- **一条普适训练法则**：线性回归、逻辑回归、softmax 回归与 Poisson 回归共享完全相同的梯度公式，因为它们的目标分布都属于**指数族**。

<!--en:0a86fbf5-->
- **规范形式的四大红利**：累积量导数（$\nabla A = \mathbb{E}[T]$，$\nabla^2 A = \mathrm{Cov}(T)$）、凸矩匹配 MLE、最大熵，以及加性共轭先验。

<!--en:e5f2fc89-->
::: {.slide title="将 Bernoulli 改写为指数形式"}

<!--en:734253f8-->
[对数几率与 softplus 如何自然浮现]{.kicker}

<!--en:803e3459-->
- **自然参数（logit）**：$\eta = \log\frac{p}{1-p} \in \mathbb{R}$，由 logistic sigmoid $p = \mathrm{sigmoid}(\eta) = (1 + e^{-\eta})^{-1}$ 求逆还原。

<!--en:4d7d6788-->
- **对数配分函数（softplus）**：$A(\eta) = -\log(1-p) = \log(1 + e^\eta)$ 归一化 $P(X = x) = \exp(\eta x - A(\eta))$。

<!--en:c7a6e133-->
::: {.slide title="规范指数族"}

<!--en:a89b98d4-->
[一般定义与充分统计量]{.kicker}

<!--en:63a52229-->
- **四个构件**：与参数无关的基础测度 $h(\mathbf{x}) \ge 0$、充分统计量 $T(\mathbf{x}) \in \mathbb{R}^d$、自然参数 $\boldsymbol{\eta} \in \mathbb{R}^d$，以及对数配分归一化项 $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$。

<!--en:36fd2bb8-->
- **为何 $T(\mathbf{x})$ 是充分的**：在 $n$ 次独立同分布抽样中，$\boldsymbol{\eta}$ 仅通过固定维度的总和 $\sum_{i=1}^n T(\mathbf{x}_i)$ 与数据集交互。

<!--en:b9c0432b-->
::: {.slide title="指数族成员目录"}

<!--en:fed34223-->
[统一离散分布与连续分布]{.kicker}

<!--en:cf9c1f3a-->
下表每行均写作 $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$：

<!--en:44cc99cc-->
| 分布 | 基础测度 $h(\mathbf{x})$ | 充分统计量 $T(\mathbf{x})$ | 自然参数 $\boldsymbol{\eta}$ | 对数配分函数 $A(\boldsymbol{\eta})$ |

<!--en:6e12c38f-->
| **$\mathrm{Binomial}(n, p)$**（$n$ 固定） | $\binom{n}{x}$ | $x \in \{0, \dots, n\}$ | $\log\frac{p}{1-p}$ | $n\log(1 + e^\eta)$ |

<!--en:d6b14db7-->
| **$\mathrm{Categorical}(\mathbf{p})$** | $1$ | 独热 $\mathbf{y} \in \{0, 1\}^K$ | logit $\mathbf{z} \in \mathbb{R}^K$ | $\log \sum_{k=1}^K e^{z_k}$ |

<!--en:2ae19f18-->
| **$\mathrm{Laplace}(\mu, b)$**（$\mu$ 固定） | $1$ | $\|x - \mu\|$ | $-1/b < 0$ | $\log(-2/\eta)$ |

<!--en:5bf456a9-->
::: {.slide title="哪些分布位于指数族之外？"}

<!--en:dbc1f862-->
[移动支撑集与重尾非凸性]{.kicker}

<!--en:de238aa4-->
- **移动支撑集（$\mathrm{Unif}(0, \theta)$）**：因为支撑集 $[0, \theta]$ 依赖于 $\theta$，MLE 是样本极值 $\hat{\theta}_{\mathrm{MLE}} = \max_i x_i$ 而非矩匹配均值。

<!--en:bdb460e7-->
- **代数重尾（Student-$t_\nu(\mu)$）**：乘积 $\prod_{i=1}^n \bigl(1 + (x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$ 不存在固定维度的充分统计量（Pitman–Koopman–Darmois 定理），导致其 NLL **非凸**且存在多个局部极小值。

<!--en:aaa0ffca-->
::: {.slide title="Jaynes 的偏心骰子与最大熵"}

<!--en:656a1723-->
[指数形式的由来]{.kicker}

<!--en:8c2e5588-->
- **Shannon 熵**以奈特为单位度量平均惊奇度：
  $$H[p] = -\sum_{k=1}^K p_k \log p_k \quad (\text{fair die: } H = \log 6 \approx 1.792)$$

<!--en:aab796fa-->
- **Jaynes 的谜题**：六面骰子的平均点数为 $\mathbb{E}[k] = 4.5$ 而非 $3.5$。把各 $1/2$ 的质量放在 $\{3, 6\}$ 上虽能凑出均值 $4.5$，却武断宣称 $\{1, 2, 4, 5\}$ 不可能出现（$H = \log 2 \approx 0.693$）。

<!--en:eb855354-->
- **最大熵原理**：在满足 $\mathbb{E}[k] = 4.5$ 的所有分布中，最不作额外假设的是**指数倾斜**分布：
  $$p_k = \frac{e^{\eta k}}{\sum_{j=1}^6 e^{\eta j}}, \quad \eta \approx 0.371 \quad (H \approx 1.614)$$

<!--en:97aff252-->
::: {.slide title="用二分法求最大熵倾斜参数"}

<!--en:5edd62b5-->
[均值统计量的单调性]{.kicker}

<!--en:bbd439f7-->
平均点数 $\sum_k k\,p_k(\eta)$ 随 $\eta$ 严格递增（导数为 $\mathrm{Var}_\eta(k) > 0$），因此 50 步二分法即可求得 $\eta \approx 0.371$：

<!--en:a21bdc60-->
**最小的熵牺牲**：指数倾斜仅放弃 $\log 6 - 1.614 \approx 0.18\text{ nats}$ 的熵就把均值从 $3.5$ 移到 $4.5$，而 $\{3, 6\}$ 上的两点分布则损失了 $1.10\text{ nats}$。

<!--en:ff20300f-->
::: {.slide title="Gibbs 不等式：KL 散度非负"}

<!--en:95148b1d-->
[一根切线证明全局最优性]{.kicker}

<!--en:ad550695-->
- **切线证明（$\log u \le u - 1$）**：代入 $u = p(\mathbf{x})/q(\mathbf{x})$ 得 $-D_{\mathrm{KL}}(q \| p) \le \sum_{q>0} q(\mathbf{x})\bigl(\frac{p(\mathbf{x})}{q(\mathbf{x})} - 1\bigr) = \sum_{q>0} p(\mathbf{x}) - 1 \le 0$。

<!--en:fe5c60d1-->
- **唯一性**：$\log u = u - 1$ 仅在 $u = 1$ 处取等，迫使处处 $p(\mathbf{x}) = q(\mathbf{x})$。

<!--en:1d938266-->
::: {.slide title="最大熵定理及其推论"}

<!--en:0a73a7e9-->
[为何每个矩约束最大熵分布都属于指数族]{.kicker}

<!--en:b1997ea0-->
定义相对于基础测度 $h(\mathbf{x})$ 的熵为 $H_h[q] = -\sum_{\mathbf{x}} q(\mathbf{x})\log\frac{q(\mathbf{x})}{h(\mathbf{x})}$。

<!--en:12a9ed25-->
**命题（最大熵）**：设 $p(\mathbf{x}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$，$q$ 为*任意*匹配其统计量均值的分布（$\mathbb{E}_q[T(\mathbf{x})] = \mathbb{E}_p[T(\mathbf{x})]$）。则：

<!--en:fda14fd8-->
- **两行证明**：拆分 $\log\frac{q}{h} = \log\frac{q}{p} + \log\frac{p}{h}$。第一项求和为 $-D_{\mathrm{KL}}(q \| p) \le 0$。因 $\log\frac{p}{h} = \boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})$ 关于 $T$ 线性，第二项仅通过被约束的均值依赖 $q$：$-\boldsymbol{\eta}^\top\mathbb{E}_q[T] + A(\boldsymbol{\eta}) = -\boldsymbol{\eta}^\top\mathbb{E}_p[T] + A(\boldsymbol{\eta}) = H_h[p]$。$\blacksquare$

<!--en:c635a798-->
- **著名推论**：
  - **无约束（$K$ 个结果上 $T \equiv 0$，$h \equiv 1$）**：均匀分布（$H = \log K$）。
  - **$\mathbb{R}$ 上固定均值 $\mu$ 与方差 $\sigma^2$（$T(x) = (x, x^2)$，$h \equiv 1$）**：高斯分布 $\mathcal{N}(\mu, \sigma^2)$。
  - **$\{0, 1, 2, \dots\}$ 上固定均值 $m$（$T(k) = k$）**：$h(k) = 1/k!$ 时为 $\mathrm{Poisson}(m)$，$h(k) = 1$ 时为 $\mathrm{Geometric}$。

<!--en:4e96a6de-->
::: {.slide title="矩性质：A(η) 的导数"}

<!--en:41fb24d5-->
[累积量生成与凸性]{.kicker}

<!--en:c1912d00-->
- **求导生成矩**：对 $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$ 求一阶导得 $T(\mathbf{x})$ 的均值；求二阶导得其协方差矩阵。

<!--en:c930c4ce-->
- **普遍凸性**：因每个协方差矩阵都半正定，$A(\boldsymbol{\eta})$ 与负对数似然关于 $\boldsymbol{\eta}$ **永远是凸的**。

<!--en:3b5cd594-->
::: {.slide title="借由自动微分计算矩"}

<!--en:53c763aa-->
[解析与自动微分验证]{.kicker}

<!--en:cd4e1500-->
- **Bernoulli（$A(\eta) = \log(1 + e^\eta)$）**：$A'(\eta) = \mathrm{sigmoid}(\eta) = p$，$A''(\eta) = \mathrm{sigmoid}(\eta)(1 - \mathrm{sigmoid}(\eta)) = p(1 - p)$。

<!--en:77a2b94a-->
- **Poisson（$A(\eta) = e^\eta$，$\eta = \log\lambda$）**：因 $e^\eta$ 是自身的导数，$A'(\eta) = A''(\eta) = e^\eta = \lambda$，一行解释了为何 Poisson 的均值等于方差。

<!--en:1e4d1412-->
::: {.slide title="借由自动微分计算矩（续）"}

<!--en:53c763aa-2-->
[解析与自动微分验证]{.kicker}

<!--en:61ce9ed5-->
::: {.slide title="作为凸矩匹配的最大似然"}

<!--en:27e361ad-->
[对数似然的全局优化]{.kicker}

<!--en:db81be44-->
- 对 $n$ 个独立同分布观测 $\mathbf{x}_1, \dots, \mathbf{x}_n$，负对数似然（NLL）关于 $\boldsymbol{\eta}$ 是凸的：
  $$\mathcal{L}(\boldsymbol{\eta}) = n\,A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top \sum_{i=1}^n T(\mathbf{x}_i) - \sum_{i=1}^n \log h(\mathbf{x}_i)$$

<!--en:c7596c75-->
- **矩匹配最优条件（$\nabla_{\boldsymbol{\eta}} \mathcal{L} = \mathbf{0}$）**：
  $$\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T} = \frac{1}{n}\sum_{i=1}^n T(\mathbf{x}_i)$$

<!--en:05776037-->
- **硬币（$9/13$ 次正面）**：$\mathrm{sigmoid}(\hat{\eta}) = \frac{9}{13} \implies \hat{\eta} = \log\frac{9}{4} \approx 0.811$。在 $\hat{\eta}$ 处，平均 NLL 等于拟合硬币的熵（$0.617\text{ nats/flip}$）。

<!--en:01bf27d6-->
::: {.slide title="边界发散与冗余 Logit"}

<!--en:51edc476-->
[当矩匹配没有有限解或唯一解]{.kicker}

<!--en:9b86decc-->
- **不可达的边界均值（$13/13$ 次正面）**：因 $\mathrm{sigmoid}(\eta) \in (0, 1)$ 是开区间，$\bar{T} = 1$ 无有限解（$\hat{\eta} \to +\infty$，正如无权重衰减的线性可分 逻辑回归）。

<!--en:cd60726f-->
- **非极小 softmax logit**：因独热坐标之和为 $\mathbf{1}^\top \mathbf{y} = 1$，平移 $\mathbf{z} \to \mathbf{z} + c\mathbf{1}$ 不改变概率——`logsumexp`（$c = \max_k z_k$）正是借此防止溢出。

<!--en:a9728f43-->
::: {.slide title="广义线性模型与规范链接"}

<!--en:62f2d42e-->
[为何每个标准损失的梯度都是输入 × (预测 − 目标)]{.kicker}

<!--en:f87ef7f3-->
- **规范链接（$\boldsymbol{\eta} = \mathbf{W}^\top\mathbf{x}$）**：经由 $\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \boldsymbol{\mu}(\mathbf{x})$ 的链式法则对每个指数族损失都给出“输入乘以预测误差”。

<!--en:7c5982ff-->
- **四种 GLM 输出头**：恒等映射 $\eta$（线性回归）、$\mathrm{sigmoid}(\eta)$（logistic）、$\mathrm{softmax}(\boldsymbol{\eta})$（多分类）与 $e^\eta$（Poisson 计数回归）。

<!--en:a589a4e3-->
::: {.slide title="Softmax 的起源：带噪效用与 Gumbel-Max"}

<!--en:5ecb751d-->
[离散选择理论与精确类别采样]{.kicker}

<!--en:c0eb245f-->
假设决策者挑选加噪得分最高的类别 $y = \operatorname{argmax}_{k \in \{1,\dots,K\}}(z_k + \epsilon_k)$：

<!--en:6ea75f09-->
- **为何高斯噪声（$\epsilon_k \sim \mathcal{N}(0, s^2)$）在 $K > 2$ 时受阻**：**probit** 模型 $P(y=1) = \Phi\!\left(\frac{z_1 - z_2}{\sqrt{2}s}\right)$ 一旦 $K \ge 3$ 就需要无闭式解的 $(K-1)$ 维数值积分。

<!--en:76138d81-->
- **命题（Gumbel 噪声导出 Softmax）**：若 $\epsilon_1, \dots, \epsilon_K$ 为独立同分布标准 **Gumbel** 变量（CDF $G(t) = \exp(-e^{-t})$），则 $z_j + \epsilon_j$ 的 CDF 为 $\exp(-e^{z_j}e^{-t})$。令 $S = \sum_{j=1}^K e^{z_j}$、$v = e^{-t}$，对胜出得分 $t = z_k + \epsilon_k$ 积分可解析闭合：
  $$P\Bigl(\operatorname*{argmax}_j (z_j + \epsilon_j) = k\Bigr) = \int_{-\infty}^{\infty} e^{z_k}e^{-t}\exp(-Se^{-t})\,dt = e^{z_k}\int_0^{\infty} e^{-Sv}\,dv = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}$$

<!--en:1c51e145-->
- **作为平滑最大值的 log-sum-exp**：胜出得分本身满足 $\max_j(z_j + \epsilon_j) \sim \mathrm{Gumbel}(\log \sum_j e^{z_j})$，其关于 $\mathbf{z}$ 的梯度正是 softmax 向量。

<!--en:8e1ea261-->
::: {.slide title="Gumbel-Max 技巧与温度缩放"}

<!--en:57e1ad1c-->
[Softmax 的三种汇合视角]{.kicker}

<!--en:269a405a-->
- **1. Gumbel-Max 采样器**：因 $\operatorname{argmax}_k(z_k + T\epsilon_k) = \operatorname{argmax}_k(z_k/T + \epsilon_k)$，加入尺度为 $T > 0$ 的 Gumbel 噪声再取 argmax 即可从 $\mathrm{softmax}(\mathbf{z}/T)$ 精确采样。

<!--en:7e204b39-->
- **2. 统计物理（Boltzmann 定律）**：在温度 $T$ 与状态能量 $E_k = -z_k$ 下，热平衡分配 $p_k \propto e^{-E_k/T} = e^{z_k/T}$（也是固定期望 logit $\sum_k p_k z_k$ 下的最大熵分布）。

<!--en:9a5c56e1-->
- **3. Probit 与 logit 尾部**：尽管 $|\mathrm{sigmoid}(1.7x) - \Phi(x)| < 0.01$，但在错标异常值（$m \gg 0$）上 logit 损失线性增长（$\sim m$），而 probit 损失二次增长（$\sim m^2/4s^2$）。

<!--en:12909654-->
::: {.slide title="Gumbel-Max 技巧与温度缩放（续）"}

<!--en:57e1ad1c-2-->
[Softmax 的三种汇合视角]{.kicker}

<!--en:8d5ec2cc-->
在 $\mathbf{z} = (2, 1, 0.1, -1)$ 上以 $T = 1$ 与 $T = 2$ 各做 $10^5$ 次试验验证 Gumbel-max 采样器：

<!--en:2e0f165e-->
::: {.slide title="贝叶斯更新与 Beta 共轭先验"}

<!--en:b1539098-->
[从点估计走向后验分布]{.kicker}

<!--en:17bd9033-->
- **加性伪计数**：先验参数 $(a, b)$ 扮演虚拟的正面与反面次数，直接加到观测计数 $(x, n-x)$ 上。

<!--en:8399a6e0-->
- **均值与众数**：后验均值 $\frac{a+x}{a+b+n}$ 使用伪计数 $(a, b)$（在 $\mathrm{Beta}(1,1)$ 下给出 Laplace 法则 $\frac{x+1}{n+2} = \frac{2}{3}$），而众数 $\frac{a+x-1}{a+b+n-2}$ 使用 $(a-1, b-1)$。

<!--en:c0f2cdd9-->
::: {.slide title="后验收缩与非共轭网格先验"}

<!--en:fdd53a3b-->
[解析 Beta 更新与一维数值积分对比]{.kicker}

<!--en:d506b15b-->
- **按 $1/\sqrt{n}$ 速率收缩**：从 $\mathrm{Beta}(1, 1)$ 出发，$9/13$ 次正面给出 $\mathrm{Beta}(10, 5)$（$\mathrm{sd} \approx 0.118$）；$90/130$ 次正面给出 $\mathrm{Beta}(91, 41)$（$\mathrm{sd} \approx 0.040$，缩小 $\sqrt{133/16} \approx 2.9\times$）。

<!--en:4d084765-->
- **非共轭先验（对数几率上 $\eta \sim \mathcal{N}(0, 1)$）**：经变量替换，$p(\theta) = \frac{\phi(\eta)}{\theta(1-\theta)}$ 不是 Beta 密度，但在一维下细网格可直接归一化 $p(\theta)P(x\mid\theta)$：

<!--en:7801c83b-->
::: {.slide title="普适共轭性与 Dirichlet 平滑"}

<!--en:2fbb70db-->
[一般指数族先验]{.kicker}

<!--en:988f871a-->
**命题（普适共轭先验）**：每个指数族似然 $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ 都允许一个以伪统计量总和 $\boldsymbol{\nu} \in \mathbb{R}^d$ 与伪样本量 $\kappa > 0$ 参数化的共轭先验：

<!--en:8906cc36-->
| 共轭对 | 先验密度 | 观测数据（$n$ 次抽样） | 后验更新 | 机器学习实际应用 |

<!--en:7f97e97a-->
| **Beta–二项** | $\mathrm{Beta}(\theta \mid a, b)$ | $x$ 次正面，$n - x$ 次反面 | $\mathrm{Beta}(a + x,\ b + n - x)$ | 二分类准确率与 A/B 点击率 |

<!--en:fcf0ad5f-->
| **Gamma–Poisson** | $\mathrm{Gamma}(\lambda \mid a, b)$ | 总计数 $\sum_{i=1}^n x_i$ | $\mathrm{Gamma}(a + \sum_i x_i,\ b + n)$ | 到达率估计（$b$ 个窗口内 $a$ 次事件） |

<!--en:3aae0783-->
| **Dirichlet–多项** | $\mathrm{Dir}(\mathbf{p} \mid \mathbf{a}) \propto \prod_{k=1}^K p_k^{a_k - 1}$ | 类别计数向量 $\mathbf{x}$ | $\mathrm{Dir}(\mathbf{a} + \mathbf{x})$ | **加一平滑**：计数 $(3,0,1)$ 配 $\mathrm{Dir}(\mathbf{1}) \to$ 均值 $(4/7, 1/7, 2/7) \ne 0$ |

<!--en:19d0e625-->
::: {.slide title="概念检验：累积量、GLM 与共轭性"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:cad67d0d-->
用三道题检验你对指数族的掌握：

<!--en:f7aba96d-->
1. **从对数配分函数求矩**：指数分布 $\mathrm{Exp}(\lambda)$ 具有 $T(x) = x$、自然参数 $\eta = -\lambda < 0$ 以及 $A(\eta) = -\log(-\eta)$。计算 $A'(\eta)$ 与 $A''(\eta)$ 以还原 $\mathbb{E}[X]$ 与 $\mathrm{Var}(X)$。

<!--en:dc5fd1c0-->
2. **Poisson GLM 梯度步**：规范链接 Poisson 回归模型（$\hat{\lambda} = e^\eta$，$\eta = \mathbf{w}^\top\mathbf{x}$）对输入 $\mathbf{x}$ 预测 $\hat{\lambda} = 3$，并观测到计数 $y = 5$。NLL 关于 $\eta$ 与 $\mathbf{w}$ 的梯度各是多少？

<!--en:834924b9-->
3. **Dirichlet 加一平滑**：一个 4 词词表的观测计数为 $\mathbf{x} = (5, 0, 1, 0)$（$n = 6$）。MLE 概率向量与均匀先验 $\mathrm{Dir}(1, 1, 1, 1)$ 下的后验均值分别是什么？

<!--en:557b98b6-->
**解答**：

<!--en:a54dffd4-->
1. $A'(\eta) = -\frac{1}{\eta} = \mathbf{\frac{1}{\lambda} = \mathbb{E}[X]}$，$A''(\eta) = \frac{1}{\eta^2} = \mathbf{\frac{1}{\lambda^2} = \mathrm{Var}(X)}$。

<!--en:3dcfc7a4-->
2. 由 $\nabla_\eta \mathcal{L} = \mu - T(y)$，关于 $\eta$ 的梯度为 **$3 - 5 = -2$**，关于 $\mathbf{w}$ 的梯度为 **$-2\mathbf{x}$**（因此梯度下降会增大 $\eta$ 并将 $\hat{\lambda}$ 推向 $5$）。

<!--en:a3bdbeb2-->
3. $\hat{\mathbf{p}}_{\mathrm{MLE}} = (5/6, 0, 1/6, 0)$ 给未见词赋予零概率。$\mathrm{Dir}(1,1,1,1)$ 的后验是 $\mathrm{Dir}(6, 1, 2, 1)$，其后验均值为 **$(0.6, 0.1, 0.2, 0.1)$**。

<!--en:4f655948-->
::: {.slide title="小结：指数族"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:0b8311d5-->
| 核心性质 | 数学陈述 | 硬币 / 基准算例 | 深度学习意义 |

<!--en:8b294cd7-->
| **规范形式** | $p(\mathbf{x}\mid\boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ | Bernoulli：$\eta = \log\frac{p}{1-p}$，$A(\eta) = \log(1+e^\eta)$ | 统一 Bernoulli、类别、高斯与 Poisson |

<!--en:316cb7d6-->
| **充分统计量** | $\prod_{i=1}^n p(\mathbf{x}_i\mid\boldsymbol{\eta}) \propto \exp(\boldsymbol{\eta}^\top \sum_i T(\mathbf{x}_i) - nA(\boldsymbol{\eta}))$ | 正面总数 $\sum_i x_i = 9$ 包含全部信息 | 将任意数据集压缩为固定维度总和 |

<!--en:695d4855-->
| **最大熵** | 当 $\mathbb{E}_q[T]=\mathbb{E}_p[T]$ 时 $H_h[q] = H_h[p] - D_{\mathrm{KL}}(q \| p) \le H_h[p]$ | 偏心骰子（$\mathbb{E}=4.5$）：倾斜 $p_k \propto e^{0.371k}$ | 解释高斯、Poisson 与 Boltzmann 的由来 |

<!--en:388932f6-->
| **累积量导数** | $\nabla A(\boldsymbol{\eta}) = \mathbb{E}[T(\mathbf{x})]$；$\nabla^2 A(\boldsymbol{\eta}) = \mathrm{Cov}(T(\mathbf{x})) \succeq \mathbf{0}$ | Poisson $A(\eta) = e^\eta \implies \text{mean} = \text{var} = \lambda$ | 证明 $A(\boldsymbol{\eta})$ 与 NLL 全局凸 |

<!--en:ad1b747e-->
| **矩匹配与 GLM** | $\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T}$；$\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{x}(\boldsymbol{\mu}(\mathbf{x}) - T(y))^\top$ | $\mathrm{sigmoid}(\hat{\eta}) = 9/13$；$\bar{T} \in \{0, 1\}$ 时发散 | 跨损失函数的统一输出层梯度 |

<!--en:6e7283ad-->
| **Softmax 与共轭性** | $\operatorname{argmax}_k(z_k + T\epsilon_k) \sim \mathrm{softmax}(\mathbf{z}/T)$；$\boldsymbol{\nu} \to \boldsymbol{\nu}+\sum_i T_i$ | $\mathrm{Beta}(1,1) \to \mathrm{Beta}(10,5)$，均值 $2/3$ | Gumbel-max 采样、温度与 Laplace 平滑 |
