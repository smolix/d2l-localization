<!--en:3644fdb1-->
# 最大似然

<!--en:e92cc6a3-->
假设我们把一枚硬币抛掷十三次，看到九次正面和四次反面。任何人都会把正面概率估计为 $9/13\approx 0.69$。但紧接着就会冒出两个自然的问题：为什么偏偏是这个数，我们又该对它抱有多大信任？这枚硬币有没有可能依然是均匀的？

<!--en:c68c9c18-->
一条原则就能同时回答这两个问题：选择使观测数据出现概率最大的参数。这就是*最大似然*原则，它是本书中几乎所有训练损失的基石。对硬币而言，它返回 $9/13$；对神经网络而言，它把关于目标噪声的假设转化为我们要最小化的损失——前几章因为“好用”而采用的平方误差与交叉熵，全都源自于此。令人惊叹的是，同一个损失函数还能告诉我们数据把参数钉得有多死。损失在极小点附近弯曲得越剧烈，误差棒就越小；对我们的硬币而言，这一曲率将告诉我们十三次抛掷是否足以排除均匀硬币的可能。

<!--en:cc540d0a-->
先前，:numref:`sec_mdl-statistics` 度量了样本均值、样本比例等闭式估计量的误差。而在本节，估计量由一个优化问题定义，其误差棒直接出自损失函数本身。我们首先展示前几章的标准损失如何从最大似然导出，再转向本节的核心：最大似然估计有多准确？其中的核心结论——随着样本增大，估计误差趋近于高斯分布，且方差由损失的曲率决定——最值得牢记。最后，连续看到三次正面将揭示数据稀缺时会出什么问题，以及见到数据前持有的先验信念如何转化为正则化项。每次观测中部分变量被隐藏的模型将在 :numref:`sec_mdl-latent-em-elbo` 中继续展开。

<!--en:41bbec26-->
## 最大似然原则

<!--en:00296956-->
概率模型为它可能生成的每一份数据集赋予一个概率。一旦数据到手，我们就把视角翻转过来：固定已观测的数据，追问在每组候选参数下它们出现的可能性有多大。

<!--en:08a25fd0-->
记 $\boldsymbol{\theta}$ 为模型参数，$X$ 为观测数据集。**似然**是视作参数函数的观测数据概率（连续情形下为密度）$P(X\mid\boldsymbol{\theta})$。**最大似然估计**（MLE）是使该函数达到最大值的参数取值：

<!--en:87107ceb-->
在所有候选参数中，MLE 是令我们实际观测到的结果最可能出现的那一组。注意这一规则把 $\boldsymbol{\theta}$ 视为未知常数而非随机变量：它只给数据集分配概率，从不给参数值分配概率。这一区分将在 :numref:`subsec_mdl-map` 引入先验时变得举足轻重。

<!--en:9de53f69-->
### 硬币

<!--en:72271f94-->
一枚有偏硬币是我们能够把这一原则贯彻到底的最简模型。它的唯一参数是正面概率 $\theta$。在 :numref:`sec_mdl-distributions` 中我们称它为 $p$；现在它是待估计的未知量，我们改记为 $\theta$。由于各次抛掷相互独立，概率直接相乘，因此包含 $n_H$ 次正面与 $n_T$ 次反面的特定序列的概率为

<!--en:b9162c58-->
视作 $\theta$ 的函数，这一表达式就是似然。对于我们十三次抛掷的序列 HHHTHTTHHHHHT（$n_H=9$ 次正面，$n_T=4$ 次反面），它等于 $\theta^9(1-\theta)^4$。均匀硬币赋予该序列的概率为 $2^{-13}\approx 1.2\times10^{-4}$，而 $\theta=9/13$ 的硬币赋予它 $3.3\times10^{-4}$，高出约 $2.7$ 倍。

<!--en:e8a8035e-->
为了寻找极大值，我们先取对数。因为对数函数严格递增，它不改变极大值的位置，同时把乘积化为极易求导的求和。令导数为零得

<!--en:f845be7a-->
端点 $\theta=0$ 与 $\theta=1$ 对任何同时包含正反面的序列都赋予零概率，因此极大值必位于开区间 $(0,1)$ 内部，这一驻点确为全局极大值点。对一般似然 :eqref:`eq_mdl-coin-like` 重复同一计算得

<!--en:99261961-->
硬币偏置的 MLE 正是观测到的正面频率，与直觉严丝合缝。不过请细看那个导数：把每次抛掷编码为 $x\in\{0,1\}$（正面为 $x=1$，反面为 $x=0$），导数就是每次抛掷贡献一项的总和 $x/\theta-(1-x)/(1-\theta)$。每一项都是单个观测对数概率的梯度，当我们稍后度量 $\hat\theta$ 的精度时，它将站到舞台中央。

<!--en:cc6aa2b7-->
现在假设同样的频率来自十倍的抛掷次数——$130$ 次中 $90$ 次正面。点估计不会变，因为它只取决于比值；改变的是数据把它凸显出来的尖锐程度。下面我们绘制两条似然曲线，各自除以自身最大值以便共用同一纵轴。

<!--en:725f24b2-->
两条曲线都在 $9/13\approx 0.69$ 处达到峰值，但第二条窄了大约三倍。本节稍后将把这个峰的宽度转化为精确的误差棒。

<!--en:621112da-->
### 负对数似然

<!--en:90c51331-->
硬币给了我们闭式答案，而拥有数百万参数的模型没有闭式解，必须用数值方法优化；在浮点运算中，原始似然根本无法使用。对 $n$ 个独立数据点，它是 $n$ 个概率的乘积：

<!--en:c899d086-->
每个因子都落在 $[0,1]$ 内。十亿个接近 $1/2$ 的因子相乘约为 $(1/2)^{10^9}$，远在算出梯度之前就会在任何浮点格式下下溢为零。

<!--en:2f3b9197-->
取对数把乘积变成稳妥落在表示范围内的求和：

<!--en:422baa99-->
因此最大化似然等价于最大化*对数似然* $\log P(X\mid\boldsymbol{\theta})$。由于优化程序习惯最小化损失而非最大化目标，我们翻转符号，定义**负对数似然**（NLL）：

<!--en:bd443aad-->
NLL 是每个观测一项的总和，度量模型在每个数据点上的惊奇度。对硬币它写作 $\ell(\theta) = -\big(n_H\log\theta + n_T\log(1-\theta)\big)$，我们完全可以像没有闭式解一样用梯度下降去最小化它。下面我们在近九百万次抛掷上运行梯度下降，并将结果与 $n_H/(n_H+n_T)$ 对比。

<!--en:f3aa628c-->
梯度下降收敛到 $0.9713$，在打印出的所有位数上都与观测频率一致。学习率 $10^{-9}$ 看起来极小，但这正是对损失求和逼出来的：在近九百万次抛掷上求和的损失梯度带有因子 $n$，因此最大稳定步长按比例缩小（:numref:`subsec_mdl-quadratic-model`）。这正是全书小批量损失都对样本取平均而非求和的原因。

<!--en:12d31a22-->
取对数还赋予了梯度简洁的可加形式：

<!--en:1514f5ea-->
每个样本贡献独立的一项；而直接对似然用乘积法则会产生 $n$ 个各含 $n-1$ 个因子的乘积。因此，随机小批量样本能给出 $\nabla\ell$ 的无偏估计，这正是随机梯度下降得以成立的根本原因。

<!--en:9dab9615-->
## 作为负对数似然的损失函数

<!--en:c6d5823b-->
对硬币而言，我们直接从概率模型导出了 NLL。相比之下，在前面的章节中，我们直接写下了平方误差和交叉熵等训练损失，并因为它们好用而采用它们。事实证明，大多数这类标准损失都是乔装改扮的负对数似然——这意味着选择损失函数就等同于为数据选择概率模型。

<!--en:c902b856-->
### 交叉熵与熵下限

<!--en:0b93d8d9-->
分类器的训练损失是一个平均 NLL，其训练曲线常常在某个正值处趋于平缓，而不会降到零。为了理解这个值代表什么以及它最低能降到多少，我们把平均 NLL 改写为按不同结果而非按单个样本的求和。设 $\hat p_{\textrm{data}}$ 为样本的*经验分布*：在 $n$ 个观测中出现 $n_x$ 次的结果 $x$ 获得概率 $\hat p_{\textrm{data}}(x) = n_x/n$，即其观测频率。对我们的硬币序列，$\hat p_{\textrm{data}}(\textrm{H}) = 9/13$、$\hat p_{\textrm{data}}(\textrm{T}) = 4/13$。

<!--en:aae716fc-->
现在我们将按数据点的求和重新归组为按*不同结果*的求和，把所有满足 $x_i = x$ 的观测合并在一起。在硬币上，九次正面合并为九份 $\log p_{\boldsymbol{\theta}}(\textrm{H})$，因此正面以权重 $9/13$、反面以权重 $4/13$ 进入平均值。一般地，

<!--en:5b13c9f0-->
右端是从经验分布到模型的*交叉熵* $\textrm{CE}(p,q)=-\sum_x p(x)\log q(x)$。由于乘以正常数 $1/n$ 不改变极小点，离散结果上的最大似然等价于最小化交叉熵。一行归组就解释了为何分类损失得此名号。

<!--en:c1ecf05e-->
这一交叉熵最低能降到多少？它干净地拆分为由数据固定的一部分与由模型控制的一部分。回想 :numref:`subsec_mdl-max-entropy-derivation`，有限集上分布 $p$ 的熵为 $H(p) = -\sum_x p(x)\log p(x)$，即平均惊奇度；Kullback–Leibler（KL）散度 $D_{\textrm{KL}}(p\,\|\,q) = \sum_x p(x)\log\frac{p(x)}{q(x)}$ 度量在 $p$ 成立时改用 $q$ 所带来的平均额外惊奇度（:numref:`sec_mdl-information_theory` 将全面展开两者）。全文统一采用自然对数，因此三者均以*奈特*为单位。加减 $\sum_x p(x)\log p(x)$ 得

<!--en:cb90934e-->
注意熵只依赖于 $p$，唯有 KL 散度依赖于模型 $q$。由 Gibbs 不等式（:numref:`subsec_mdl-max-entropy-derivation`），KL 散度永不为负，且仅在 $q=p$ 时为零。

<!--en:1f720c5e-->
令 $p=\hat p_{\textrm{data}}$、$q=p_{\boldsymbol{\theta}}$ 可见，训练损失永远不可能跌破观测频率的熵，并且只有在模型族能精确复现这些频率时才能触及该下限。训练所能减小的全部内容，只是从经验频率到模型的 KL 散度。对我们的硬币，下限是 $H(9/13) = -\tfrac{9}{13}\log\tfrac{9}{13}-\tfrac{4}{13}\log\tfrac{4}{13} = 0.617$ 奈特。均匀硬币模型的交叉熵为 $\log 2 = 0.693$ 奈特，留下 $0.076$ 奈特的 KL 间隙；$\theta=0.9$ 的模型则留下 $0.164$ 奈特的间隙。:numref:`fig_mdl-mle-kl` 绘制了整条曲线。

<!--en:6969a66f-->
![硬币数据（$9$ 次正面、$4$ 次反面）的单次抛掷交叉熵随模型偏置 $\theta$ 的变化。损失永不低于观测频率的熵 $0.617$ 奈特（虚线），在 MLE $9/13$ 处触底，而在任何其他 $\theta$ 处超出下限的部分正是从数据频率到模型的 KL 散度（橙色）：$\theta=1/2$ 处为 $0.076$ 奈特，$\theta=0.9$ 处为 $0.164$ 奈特。](../img/mdl-prob-mle-kl.svg)

<!--en:1fcb2650-->
同一恒等式适用于分类器。分类器对 $p_{\boldsymbol{\theta}}(y\mid\mathbf x)$ 建模，其平均 NLL 在训练集上平均 $-\log p_{\boldsymbol{\theta}}(y_i\mid\mathbf x_i)$。按输入对样本归组，便在每个不同输入处还原出交叉熵分解，由该输入处的经验标签频率扮演 $\hat p_{\textrm{data}}$（练习 :exref:`ex_mdl-maximum-likelihood-cross-entropy-floor`）。对独热标签与 softmax 输出，这一平均 NLL 正是 :numref:`sec_softmax` 中的 softmax 交叉熵损失。在典型数据集中，每个训练输入只出现一次，因此每个输入处的经验标签分布都是独热的，无论标签噪声有多大，训练损失的下限都是零。从业者遇到的不可约下限出现在留出数据上，那里的期望损失无法低于给定输入时标签的条件熵（:numref:`subsec_mdl-irreducible-loss`）。

<!--en:60cc2b99-->
语言模型就是标签集极其庞大的同一种分类器：输入是截至目前的文本，标签是下一个词元，训练最小化逐词元平均 NLL。它通常通过其指数——*困惑度*（:numref:`subsec_perplexity`）——来报告，即产生相同平均惊奇度所需的等可能词元数。这里的留出下限远大于零：大多数句子都有许多合理的续写方式，因此下一个词元的条件熵很大，无论模型多庞大，都不可能把留出损失压到它以下。

<!--en:b83d2ebc-->
### 密度

<!--en:238fc373-->
对连续数据，定义似然需要多走一步。观测到任意单个精确实数的概率均为零，若按字面理解，似然对所有 $\boldsymbol{\theta}$ 都是 $0$，根本无法区分不同参数设置。相反，我们只要求每个观测在微小容差 $\epsilon$ 内匹配，随后会看到 $\epsilon$ 会自动从优化中消去。

<!--en:d5142451-->
对具有密度 $p(x\mid\boldsymbol{\theta})$ 的独立同分布观测 $x_1,\ldots,x_n$，每个 $X_i$ 都落入以 $x_i$ 为中心、宽为 $\epsilon$ 的区间内的概率，在 $\epsilon$ 的一阶近似下为

<!--en:674e2ec1-->
取负对数得

<!--en:7ccc9105-->
容差 $\epsilon$ 仅通过加性常数 $-n\log\epsilon$ 进入，不依赖于 $\boldsymbol{\theta}$。要求四位精度还是四百位精度只会平移这个常数而不移动极小点，因此我们将其略去，与离散情形一样直接最小化 $-\sum_i \log p(x_i\mid\boldsymbol{\theta})$。请记住密度值本身不是概率：只有乘积 $\epsilon\, p(x_i\mid\boldsymbol{\theta})$ 近似概率，因此 $p$ 带有 $x$ 的倒数量纲，且可以超过 $1$。

<!--en:f9e9c160-->
交叉熵恒等式的总体形式可直接推广到连续数据。样本上的平均负对数密度仍是我们的目标，它在真实数据生成密度 $p_\star$ 下的期望为

<!--en:dd145cb3-->
推导完全相同，只需将求和替换为积分。由于*微分熵* $h(p_\star)$ 不依赖于 $\boldsymbol{\theta}$，总体层面上的最大似然依然等价于最小化 KL 散度。离散情形中的有限样本恒等式在连续情形下没有对应物，因为 $n$ 个互异实数的经验分布不是密度。

<!--en:665fce96-->
### 高斯噪声与平方误差

<!--en:8e29cb4f-->
只要为目标中的噪声指定一个模型，标准回归损失就会立刻从同一原则导出。:numref:`subsec_normal_distribution_and_squared_loss` 曾为线性回归推导出这一联系，而该推导中没有任何一步依赖模型是线性的。假设每个目标等于模型预测加上*固定*方差的高斯噪声，$y_i \sim \mathcal{N}(\hat y_i, \sigma^2)$，其中 $\hat y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i)$。将高斯密度 $(2\pi\sigma^2)^{-1/2}\exp\!\big(-(y-\hat y)^2/(2\sigma^2)\big)$ 的负对数在 $n$ 个独立样本上求和，得

<!--en:e23d34d0-->
由于方差 $\sigma^2$ 固定，第二项关于 $\boldsymbol{\theta}$ 为常数，且前面的因子 $1/(2\sigma^2)$ 为正常数。因此最小化该 NLL 等价于最小化 $\sum_i (y_i-\hat y_i)^2$：平方误差回归正是在高斯残差假设下的最大似然。同一套路把许多常见损失（包括下表列出的四种）都与条件分布 $p(y\mid\mathbf x)$ 的 NLL 联系起来：每一行都只需对分布取负对数并略去与 $\boldsymbol{\theta}$ 无关的常数。

<!--en:6c9dfe37-->
| 噪声模型 $p(y\mid\mathbf x)$ | 负对数似然 $-\log p(y\mid\mathbf x)$ | 深度学习损失 |

<!--en:e8053d92-->
| 高斯（固定方差 $\sigma^2$） | $\tfrac{1}{2\sigma^2}(y-\hat y)^2 + \textrm{const}$ | 均方误差（MSE） |

<!--en:7165db82-->
| Bernoulli | $-\,y\log\hat p - (1-y)\log(1-\hat p)$ | 二元交叉熵（BCE） |

<!--en:3b1b3acf-->
| 类别分布（独热 $y$） | $-\sum_k y_k \log \hat p_k$ | softmax 交叉熵 |

<!--en:a5eb476b-->
| Laplace（固定尺度 $s$） | $\tfrac{1}{s}\lvert y-\hat y\rvert + \textrm{const}$ | 平均绝对误差（MAE） |

<!--en:1f419ee2-->
对所有这些损失，选择损失函数就是在选择噪声模型。不过并非所有有用的损失都源于此：支持向量机的合页损失不存在与模型输出无关的归一化常数，因此即便允许相差一个加性常数，它也不是任何条件分布的 NLL（练习 :exref:`ex_mdl-maximum-likelihood-losses-not-likelihoods`）。

<!--en:94c9ee22-->
一旦数据混入异常值，噪声模型的选择立刻显现威力。假设我们用单个常数 $c$ 拟合五个传感器读数 $\{1,2,3,4,100\}$，其中最后一个来自故障传感器。在高斯噪声下，我们最小化 $\tfrac12\sum_i(y_i-c)^2$，其导数 $-\sum_i(y_i-c)$ 在样本均值 $c=22$ 处为零。在 Laplace 噪声下，我们最小化 $\sum_i\lvert y_i-c\rvert$，这是一组 V 形曲线之和，在 $c$ 处的斜率等于小于 $c$ 的读数个数减去大于它的读数个数；该斜率在中位数左侧为负、右侧为正，因此极小点落在中位数 $c=3$。如果第五个读数是 $5$，两种噪声模型都会返回 $3$。正如 :numref:`fig_mdl-mle-gauss-laplace` 所示，故障读数把高斯拟合一路拖到了 $22$，却对 Laplace 拟合纹丝不动。

<!--en:e811a738-->
![用单个常数 $c$ 拟合读数 $1, 2, 3, 4, 100$。(a) 单样本负对数似然随残差的变化：高斯噪声呈二次曲线，Laplace 噪声呈 V 形。(b) 平方损失之和是一条抛物线，其极小点（均值 $22$）被异常值大幅拉偏。(c) 绝对损失之和在每个读数（黑色刻度）处都有折点，并在中位数 $3$ 处取到极小值；无论多远，每个点对 $c$ 都只施加单位斜率的拉力。](../img/mdl-prob-mle-gauss-laplace.svg)

<!--en:1d135791-->
## 最大似然估计的精度

<!--en:85d0ff97-->
现在我们可以回到开篇问题：我们对 $9/13$ 应当有多大把握？对于样本比例，:numref:`sec_mdl-statistics` 给出了标准误 $\sqrt{\hat\theta(1-\hat\theta)/n}$，用以估计 $\hat\theta$ 在重复样本间的标准差。然而在一般模型中，MLE 并不是简单的样本均值，我们需要一种直接从损失函数读出误差棒的通用方法。两个构件即可胜任：我们在硬币上见过的单样本梯度，以及 NLL 的曲率。

<!--en:c3704833-->
### 得分函数与 Fisher 信息

<!--en:17c5aa23-->
单个观测的**得分**（score）是其对数概率关于参数的梯度：

<!--en:8a3dd1d6-->
这将硬币的单次抛掷梯度推广到任意概率模型，而方程 $\sum_i s(x_i;\hat{\boldsymbol{\theta}}) = \mathbf 0$ 正是定位 MLE 的一阶最优性条件。

<!--en:007dc6c1-->
得分函数有一条非凡性质：在真实参数处，它的期望为零。为了看清原因，在积分号下对归一化条件 $\int p(x\mid\boldsymbol{\theta})\,dx = 1$ 求导：

<!--en:2943a4e2-->
其中第三个等号使用了对数导数恒等式 $\nabla_{\boldsymbol{\theta}}\, p = p\,\nabla_{\boldsymbol{\theta}} \log p = p\,s$。换言之，按模型生成的数据取平均时，对数似然的梯度在生成数据的真实参数处为零。由于得分均值为零，其协方差矩阵等于其二阶矩；这一协方差矩阵即 **Fisher 信息** :cite:`Fisher.1925`：

<!--en:9e397d6f-->
中间等号反映了零均值性质，而最后一个等号是*信息恒等式*：得分的方差等于 NLL 的期望曲率。只需对 $\mathbb{E}_{\boldsymbol{\theta}}[s]=\mathbf 0$ 再次在积分号下求导即可证得——乘积法则将导数拆成两项：

<!--en:f4f453b5-->
在第二个积分中代入 $\nabla_{\boldsymbol{\theta}}\, p = p\,s$，它化为 $\mathbb{E}_{\boldsymbol{\theta}}[\,s\,s^\top]$，留下

<!--en:fe6e04fd-->
移项即得 :eqref:`eq_mdl-fisher` 的最后一个等号。直观上，陡峭弯曲的 NLL 把参数钉得很紧，而平坦的 NLL 则让参数游移不定；Fisher 信息衡量的正是按模型生成数据取平均后单个观测 NLL 的曲率。

<!--en:f0f4b148-->
上面两段推导都不动声色地把求导移进了积分号内。下文结论依赖一组简短的*正则性条件*，在此一次性列出：

<!--en:8a183e75-->
- 密度关于 $\boldsymbol{\theta}$ 二阶连续可微；

<!--en:83e9392f-->
- 其支撑集（满足 $p(x\mid\boldsymbol{\theta})>0$ 的 $x$ 的集合）不依赖于 $\boldsymbol{\theta}$；

<!--en:969da502-->
- 求导与积分可交换（:numref:`sec_mdl-expectation-gradients` 中的工具），这保证上述两段推导中的第二个等号成立，而移动支撑集恰恰会破坏这一步；

<!--en:92987ba2-->
- 真实参数位于参数空间内部；

<!--en:2aede1c9-->
- Fisher 信息有限且非奇异。

<!--en:a26379ff-->
练习 :exref:`ex_mdl-maximum-likelihood-relu-symmetries` 与 :exref:`ex_mdl-maximum-likelihood-moving-support` 将具体展示当 Fisher 信息奇异或支撑集随参数移动时会发生何种破裂。

<!--en:c9a42c40-->
让我们在三个逐步丰富的模型上计算 $I(\theta)$。首先对硬币，单次抛掷 $x\in\{0,1\}$ 的对数似然为 $\log p(x\mid\theta) = x\log\theta + (1-x)\log(1-\theta)$，因此其得分与二阶导数为

<!--en:f2ddbe7f-->
代入 $\mathbb{E}[x]=\theta$ 并取 $-\mathbb{E}[\,\cdot\,]$，得单次抛掷的 Fisher 信息及其逆除以 $n$：

<!--en:09263b4b-->
注意单次抛掷的信息在 $\theta = 1/2$ 处最小：均匀硬币最难钉死，因为每次抛掷携带的关于偏置的信息最少。

<!--en:672e7d8f-->
接下来用一个双参数模型演示矩阵形式。对均值为 $\mu$、标准差为 $\sigma$ 的高斯分布，单观测 NLL 除去常数为 $\log\sigma + (x-\mu)^2/(2\sigma^2)$。它关于 $\mu$ 的二阶导数为 $1/\sigma^2$，关于 $\sigma$ 的二阶导数为 $-1/\sigma^2+3(x-\mu)^2/\sigma^4$（期望为 $2/\sigma^2$），而混合偏导 $2(x-\mu)/\sigma^3$ 的期望为零，因此非对角元素为零，得 $I(\mu,\sigma)=\operatorname{diag}(1/\sigma^2,\,2/\sigma^2)$。NLL 沿 $\sigma$ 方向的弯曲程度是沿 $\mu$ 方向的两倍，意味着数据把尺度钉得比均值更紧。:numref:`fig_mdl-prob-mle-fisher` 展示了 $30$ 次抽样下的这一碗状曲面。

<!--en:e968da41-->
![来自 $\mathcal{N}(1, 1.5^2)$ 的 $n=30$ 次抽样下高斯参数 $(\mu,\sigma)$ 的负对数似然，圆点标出 MLE。虚线椭圆展示 $I(\hat\mu,\hat\sigma)^{-1}/n$：它紧贴最内层等高线（此处 NLL 高出最小值二分之一），且沿 $\mu$ 方向比沿 $\sigma$ 方向更宽。](../img/mdl-prob-mle-fisher.svg)

<!--en:0d3907fc-->
对硬币和高斯分布，MLE 都是样本均值，不用 Fisher 信息也能算出其离散度。而一个 MLE 不是平均值的模型才能彰显该理论的威力。*Cauchy 位置模型*的密度为

<!--en:941293b1-->
一条以 $\theta$ 为中心的对称钟形曲线，其尾部厚重到如 :numref:`sec_mdl-random_variables` 所见连均值都不存在。记 $u = x-\theta$，得分为 $s = 2u/(1+u^2)$，其导数为 $\partial_\theta s = -2(1-u^2)/(1+u^2)^2$。作三角代换 $u=\tan\varphi$ 可一眼求出 Fisher 信息：由于 $d\varphi = du/(1+u^2)$，标准 Cauchy 变量对应的角度 $\varphi$ 在 $(-\pi/2,\pi/2)$ 上均匀分布，且

<!--en:740bd074-->
因此每个 Cauchy 观测携带关于中心的半个单位信息，与方差 $\sigma^2=2$ 的高斯观测相同。另请注意，得分的绝对值永不超过 $1$，且对远处点衰减为零——这正是极端异常值几乎撼动不了 MLE 的原因。

<!--en:a4df8732-->
即使没有闭式技巧，自动微分也能直接计算 $I$ 的两种形式。下面代码在 $\theta^\star=0$ 处抽取 $10{,}000$ 个 Cauchy 观测，打印平均得分、得分方差以及负平均曲率。由均匀角度表示，这三个估计的蒙特卡洛标准误分别约为 $0.007$、$0.004$ 和 $0.008$。

<!--en:7aad83b8-->
MXNet 的自动微分无法对该得分再次求导，因此代码单元以 $\theta\pm10^{-3}$ 处两个自动微分得分的中心差分来计算曲率。

<!--en:e8ddb529-->
`torch.func.grad` 对单观测对数密度求导，`vmap` 将其映射到全部 $10{,}000$ 个观测；连续应用两次 `grad` 即得曲率。

<!--en:da2443cf-->
每个观测各自持有一份 $\theta$ 副本，因此总对数密度关于该向量的梯度即逐样本得分向量；第二个梯度带对得分再次求导。

<!--en:732cb94b-->
`jax.grad` 对单观测对数密度求导，`vmap` 将其映射到全部 $10{,}000$ 个观测；连续应用两次 `grad` 即得曲率。

<!--en:c431135e-->
三个样本估计值均落在理论值 $0$、$0.5$、$0.5$ 的两三个标准误之内。

<!--en:e527287c-->
### 硬币的误差棒

<!--en:05279c70-->
Fisher 信息送来了我们在本节开头追问的 $9/13$ 误差棒。下一小节我们将证明，在大 $n$ 下 MLE 的方差近似为 $1/\big(nI(\theta)\big)$。暂且借用这一结果立即应用：对硬币，由 :eqref:`eq_mdl-coin-fisher` 有 $1/(nI)=\theta(1-\theta)/n$，将 $\hat\theta$ 代入未知 $\theta$ 得估计标准误

<!--en:549ebac3-->
于是 $\hat\theta = 0.69 \pm 0.13$。近似 $95\%$ 置信区间 $\hat\theta\pm1.96\,\widehat{\textrm{se}}=[0.44,\,0.94]$ 轻松包含 $1/2$，因此十三次抛掷无法把这枚硬币与均匀硬币区分开。若想在 $95\%$ 置信度下把 $\theta$ 钉在 $\pm0.05$ 内，大约需要 $1.96^2\,\hat\theta(1-\hat\theta)/0.05^2 = 1.96^2\cdot 0.213/0.05^2\approx 330$ 次抛掷。

<!--en:d1204c35-->
关键在于，完全相同的数字可以直接从损失本身读出。硬币 NLL 在 $\hat\theta$ 处的二阶导数为

<!--en:b1166d15-->
而 $1/\sqrt{61.0} = 0.128$。对硬币而言，这种吻合是精确的：因 $n_H=n\hat\theta$ 且 $n_T=n(1-\hat\theta)$，观测曲率恰好等于 $n/\big(\hat\theta(1-\hat\theta)\big) = nI(\hat\theta)$。对满足正则性条件的任意模型，在大 $n$ 下同样近似成立。拟合模型之后，我们可以计算 NLL 在极小点处的曲率（其 Hessian），取其平方根的倒数作为误差棒；对参数向量，各个分量的误差棒则是逆 Hessian 对角元素的平方根。深度神经网络违反了这些正则性条件，:numref:`subsec_mdl-mle-limits` 将说明这套做法在其中还有多少得以保留。曲率也解释了本节开头的似然图：数据量增至十倍使曲率放大十倍，从而将峰值宽度收窄 $\sqrt{10}\approx 3.2$ 倍。

<!--en:2e0c278a-->
### 一致性与渐近正态性

<!--en:4c58fd2b-->
为何 MLE 的方差近似为 $1/(nI)$？要回答这一问题，我们首先需要确信 MLE 确实朝正确值前进，其次要刻画它围绕目标的波动形态。前面几节的三个工具即可胜任：来自 :numref:`sec_mdl-statistics` 的一致性（$\hat{\boldsymbol{\theta}}\xrightarrow{P}\boldsymbol{\theta}^\star$）与弱大数定律，以及来自 :numref:`sec_mdl-distributions` 的中心极限定理——$n$ 个独立同分布、零均值、方差为 $v$ 的项之和除以 $\sqrt n$，依分布收敛（$\xrightarrow{d}$）于 $\mathcal N(0,v)$。

<!--en:98d30528-->
:numref:`subsec_mdl-nll-crossentropy` 中的交叉熵恒等式解释了为何 MLE 逼近真实参数。设数据抽自真实参数为 $\boldsymbol{\theta}^\star$ 的模型。由于平均 NLL 是独立同分布项的均值，大数定律意味着它收敛于总体 NLL：

<!--en:cdb956b6-->
连续密度下由微分熵 $h$ 替代 $H$（:numref:`subsec_mdl-mle-densities`）。由 Gibbs 不等式（:numref:`subsec_mdl-max-entropy-derivation`），该目标在 KL 散度为零处（即 $\boldsymbol{\theta}=\boldsymbol{\theta}^\star$）取得极小值。只要模型是**可识别的**（即不同参数向量总定义不同分布），这一极小点就唯一。神经网络是不可识别的：置换某一层的隐藏单元并同步置换其入边与出边权重会改变参数向量，却不改变所计算的函数。对这类模型，一致性是关于拟合分布（或产生该分布的参数等价类）的陈述，而非关于单个参数向量的陈述。

<!--en:e038f6fc-->
我们不加证明地陈述一致性保证 :cite:`Wasserman.2013`。当满足四个条件时 MLE 一致：数据独立同分布于 $p_{\boldsymbol{\theta}^\star}$；模型可识别；总体极小点充分分离，使远离 $\boldsymbol{\theta}^\star$ 的 $\boldsymbol{\theta}$ 无法任意逼近最优值（在紧参数集配连续目标下，唯一性即足够）；以及平均 NLL 关于 $\boldsymbol{\theta}$ 一致收敛于总体 NLL。一致收敛是容易被忽略的微妙要求：大数定律只保证在每个固定 $\boldsymbol{\theta}$ 处逐点收敛，而单靠逐点收敛并不足以迫使极小点收敛。当然，对硬币根本不需要定理：由大数定律直接有 $\hat\theta = n_H/n\to\theta^\star$。

<!--en:1c4a0656-->
一致性告诉我们 $\hat{\boldsymbol{\theta}}$ 的落点；为了得到误差棒，我们还需要它围绕 $\boldsymbol{\theta}^\star$ 波动的幅度与形状。对标量参数 $\theta$，推导只需简短三步，核心巧思是对一阶最优性条件而非 NLL 本身作 Taylor 展开。记总得分为 $S_n(\theta)=\sum_i s(x_i;\theta)$。

<!--en:e173c53d-->
**I.** 按定义，MLE 满足 $S_n(\hat\theta)=0$。在 $\theta^\star$ 附近对 $S_n(\hat\theta)$ 作一阶展开得

<!--en:02743cae-->
**II.** 解出估计误差并乘以 $\sqrt n$，将其写成两个平均值之比：

<!--en:74f6a75c-->
**III.** 分子是 $n$ 个独立同分布得分（各自均值为零、方差为 $I(\theta^\star)$）之和除以 $\sqrt n$，由中心极限定理依分布收敛于 $\mathcal N\big(0, I(\theta^\star)\big)$。分母是 $n$ 个独立同分布项 $-\partial_\theta s(x_i;\theta^\star)$ 的平均，由信息恒等式其期望为 $I(\theta^\star)$，因此由大数定律收敛于 $I(\theta^\star)$。方差为 $I$ 的高斯变量除以常数 $I$，得到方差为 $I/I^2=1/I$ 的高斯变量。

<!--en:194d1a4d-->
注意 Fisher 信息的两种形式在此严丝合缝地汇合：分子用到得分的方差，分母用到期望曲率；信息恒等式使两者等于同一个数 $I$，这正是最终公式如此简洁的原因。向量情形以完全相同的矩阵代数展开，给出协方差 $I^{-1}II^{-1}=I^{-1}$。严格证明还需界定 Taylor 余项，这正是下面命题中可积曲率界的作用。

<!--en:89a847ed-->
**命题（渐近正态性）**。*在正则性条件、上述一致性条件，以及对 $\boldsymbol{\theta}^\star$ 附近所有 $\boldsymbol{\theta}$ 均存在满足 $\mathbb{E}_{\boldsymbol{\theta}^\star}[M(x)]<\infty$ 的界 $\lVert\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta})\rVert\le M(x)$ 下，有*

<!--en:29e86e25-->
:cite:`Wasserman.2013`。我们不展开上述三步之外的细节证明，但这是本节最核心的结论：误差棒、MLE 的有效性以及理论边界都建立在其上。通俗地说，MLE 的估计误差近似服从高斯分布，以 $1/\sqrt n$ 的速率收缩，协方差由逆 Fisher 信息给出。在有限 $n$ 下我们使用近似 $\textrm{Cov}(\hat{\boldsymbol{\theta}})\approx I(\boldsymbol{\theta}^\star)^{-1}/n$，正是前面应用到硬币的误差棒。特别地，把误差棒减半需要四倍数据。当模型设定失配时，$I$ 的方差形式与曲率形式不再一致，协方差变为 :numref:`subsec_mdl-mle-limits` 中的“三明治”公式。

<!--en:dea29a37-->
为了在非平凡场景下检验渐近正态性，我们需要一个 MLE 不是样本均值的模型，Cauchy 位置模型恰逢其会。它的似然方程 $\sum_i 2u_i/(1+u_i^2)=0$ 没有闭式解，因此我们用 **Fisher 得分法**数值求解——即用期望曲率 $nI=n/2$ 替代观测曲率的 Newton 法：

<!--en:114265e4-->
用 $nI$ 替代观测曲率不止是图方便：期望曲率恒为正，而 Cauchy NLL 的观测曲率在远离极小点时会变负，导致普通 Newton 步往山坡上走。我们从已经接近解的样本中位数出发，在 $\theta^\star=0$ 处对 $4{,}000$ 份 $n=100$ 的数据集各迭代十步得分法。若渐近近似在 $n=100$ 时已足够精确，$\sqrt n\,\hat\theta$ 的直方图应与 $\mathcal N(0, 1/I)=\mathcal N(0,2)$ 吻合。

<!--en:d9e232f8-->
直方图在中心、宽度与高度上都紧贴预测曲线。跨运行看，$\sqrt n\,\hat\theta$ 的标准差落在约 $1.40$ 到 $1.47$ 之间，接近渐近极限 $\sqrt2\approx 1.41$；在 $n=100$ 时方差仍略高于极限值几个百分点。

<!--en:b312e6ed-->
### Cramér–Rao 下界

<!--en:97cd0695-->
$1/(nI)$ 的方差算不算好，还是更聪明的估计量能击败它？事实证明，Fisher 信息同时设定了一道硬底线，任何平均正确的估计量都无法突破。回想 :numref:`sec_mdl-statistics`，若对每个 $\theta$ 均有 $\mathbb{E}_\theta[\tilde\theta]=\theta$，则称估计量 $\tilde\theta$ *无偏*。

<!--en:c89ef2c6-->
**命题（Cramér–Rao 下界）**。*在正则性条件下，基于 $n$ 个独立同分布观测的标量参数的任意无偏估计量 $\tilde\theta$ 均满足*

<!--en:ba5ad86f-->
:cite:`Cramer.1946,Radhakrishna-Rao.1945`。换言之，没有任何无偏估计量能比似然曲率所允许的更精确。证明只需三行，唯一巧思是把估计量与得分求协方差。

<!--en:80c84bc8-->
**证明**。设 $S_n=\partial_\theta\log P(X\mid\theta)$ 为整个数据集的得分（$n$ 个独立单样本得分之和），其均值为零、方差为 $nI(\theta)$。无偏性写作 $\int\tilde\theta(X)\,P(X\mid\theta)\,dX=\theta$。两边在积分号下求导并代入 $\partial_\theta P = P\,S_n$，得

<!--en:ae413624-->
其中最后一个等号用到 $\mathbb{E}[S_n]=0$。对协方差应用 Cauchy–Schwarz 不等式得 $1\le\textrm{Var}(\tilde\theta)\textrm{Var}(S_n)=\textrm{Var}(\tilde\theta)\,nI(\theta)$。$\blacksquare$

<!--en:ea09bd10-->
无偏性通过左端的“$1$”进入证明，而固定支撑集在积分号下求导时发挥作用；练习 :exref:`ex_mdl-maximum-likelihood-moving-support` 给出了当支撑集随 $\theta$ 移动时突破该下界的无偏估计量。对向量参数，该下界按半正定序推广为 $\textrm{Cov}(\tilde{\boldsymbol{\theta}}) \succeq I(\boldsymbol{\theta})^{-1}/n$。

<!--en:f529d604-->
MLE 的极限方差 :eqref:`eq_mdl-asymptotic-normality` 恰好贴合这一底线，使 MLE 具有*渐近有效性*：在大样本极限下，没有任何无偏估计量能达到更小的方差。对硬币而言，该底线在每个有限 $n$ 上而非仅在极限中就已取到，因为 $n_H/n$ 是方差为 $\theta(1-\theta)/n = 1/(nI)$ 的无偏样本均值。但一般而言，MLE 只在 $n\to\infty$ 时才触及底线；在有限 $n$ 时它可能有偏，此时该下界不适用于它，正如下文高斯方差的情形。

<!--en:aaf76e30-->
渐近有效性在实践中究竟有多大份量？在 Cauchy 位置模型上，样本中位数是自然对手，样本均值则是朴素对手；由对称性，MLE 与中位数均无偏。$n$ 倍方差的 Cramér–Rao 底线为 $1/I=2$，而中位数的渐近理论预测 $\pi^2/4\approx 2.47$。看下面输出前，不妨先猜猜样本均值会怎样。代码单元复用了刚才的 $4{,}000$ 份数据集。

<!--en:ae7d8aa4-->
MLE 落在约 $1.9$ 到 $2.2$ 之间，紧贴底线 $2$，而中位数落在 $2.5$ 附近——MLE 用少约 $20\%$ 的观测就能达到同等误差棒。与此同时，样本均值呈现出巨大方差且在每次运行间剧烈跳动：$n$ 个独立 Cauchy 变量的平均值仍是 Cauchy，求平均毫无帮助。

<!--en:865e4dff-->
### 理论的边界

<!--en:5fa48a4b-->
上述保证建立在所述正则性条件与 $n\to\infty$ 极限之上。下面前四种情形各自打破了一条条件，将在练习中展开；第五种情形——模型设定失配——则是每位深度学习从业者身处的常态，我们在此重点剖析。

<!--en:bf3ab6c1-->
- *有限样本偏差*。高斯方差的 MLE 将残差平方和除以 $n$，平均低估 $\sigma^2$ 达因子 $(n-1)/n$（:numref:`sec_mdl-statistics`）。MLE 是在极限下最优，而非在每个 $n$ 上无偏。

<!--en:484090d7-->
- *边界*。当真实参数靠近取值边缘（例如偏置为 $0.95$ 的硬币）时，高斯近似需要多得多的数据才能准确：起决定作用的是罕见结果的期望次数，而非单独的 $n$。在边界本身上，MLE 甚至可能不存在（练习 :exref:`ex_mdl-maximum-likelihood-small-samples-boundary`）。

<!--en:5f8cb019-->
- *随参数移动的支撑集*。对 $[0,\theta]$ 上的均匀分布，MLE 为 $\max_i x_i$。其误差按 $1/n$ 而非 $1/\sqrt n$ 收缩，且无偏重标度版本能突破 Cramér–Rao 下界（练习 :exref:`ex_mdl-maximum-likelihood-moving-support`）。

<!--en:40f2c419-->
- *奇异信息矩阵*。ReLU 网络的缩放对称性使 Fisher 矩阵 $I$ 存在零特征向量，因此 $I^{-1}$ 不存在（练习 :exref:`ex_mdl-maximum-likelihood-relu-symmetries`）。

<!--en:f8a74e93-->
*模型设定失配*。当模型族中没有任何成员 $p_{\boldsymbol{\theta}}$ 匹配真实数据生成分布时，MLE 收敛到最小化与真分布之间 KL 散度的参数 :cite:`White.1982`。在该极限处期望得分依然为零，但得分的方差 $B$ 与 NLL 的期望曲率 $A$ 不再相等。推导第三步此时给出的方差是 $B/A^2$ 而非 $1/I$，矩阵形式即*三明治*协方差 $\mathbf A^{-1}\mathbf B\mathbf A^{-1}$（练习 :exref:`ex_mdl-maximum-likelihood-sandwich`）。例如，用速率为 $\lambda$ 的 Poisson 模型去拟合均值为 $m$、方差为 $m+m^2/\alpha$ 的过度离散计数：由于 Poisson MLE 是样本均值，它仍能恢复 $m$，真实方差为 $(m+m^2/\alpha)/n$；然而 Poisson 模型的 Fisher 信息 $I=1/\lambda$ 预测方差为 $m/n$，低估了 $1+m/\alpha$ 倍（当 $m=4$、$\alpha=2$ 时低估 $3$ 倍）。

<!--en:c9fa697c-->
深度神经网络既存在模型设定失配又不可识别，因此我们不能直接为单个权重贴上经典误差棒。该理论仍然支撑的是关于拟合预测分布的陈述，因为参数对称性不改变预测分布。Fisher 矩阵本身将在后文再度登场两次：一是作为参数族中邻近分布间 KL 散度的局部曲率（Hessian）（:numref:`sec_mdl-divergences-distances`），二是作为自然梯度优化所使用的预条件子（:numref:`sec_mdl-adaptive-stochastic-methods`）。

<!--en:faa31af0-->
## MAP 估计与正则化

<!--en:5097e874-->
十三次抛掷给出了合情合理的估计，而三次抛掷就可能彻底击垮最大似然。假设三次抛掷全为 HHH。MLE 为 $\hat\theta=3/3=1$，赋予反面零概率，于是往后见到的第一次反面就会招致无穷大的 NLL。任何基于计数的分类器只要遇到训练时从未见过的特征–类别组合，都会面临完全相同的病态。任何摸过硬币的人都不会相信三次正面就证明反面绝无可能。我们需要一种有原则的方法，在看到任何数据之前就表达“硬币极少完全一边倒”这一认识。

<!--en:6115d930-->
参数上的概率分布正好刻画这种先验知识。最大似然没有给它留位置，因为它只给数据集分配概率。引入**先验** $p(\boldsymbol{\theta})$ 后，贝叶斯法则把先验与似然结合，产出给定观测数据下的参数分布：

<!--en:3699ef1e-->
左端是**后验**，代表看到数据后更新的信念；分母是**证据**，即在所有参数值上平均的数据边缘概率，关键在于它不依赖于 $\boldsymbol{\theta}$。**最大后验**（MAP）估计是后验的众数（峰值）。由于证据关于 $\boldsymbol{\theta}$ 为常数，最大化后验并取负对数得

<!--en:9ad20b90-->
因此，MAP 估计最小化熟悉的 NLL 加上一个加性惩罚项——负对数先验。赋予极端参数值低概率的先验会对它们施加惩罚，恰好扮演正则化项的角色。对 HHH，相当于加入一次想象正面和一次想象反面的先验（下文 $\mathrm{Beta}(2,2)$ 先验）给出 $\hat\theta_{\textrm{MAP}}=(3+1)/(3+2)=4/5$。随后的反面只需付出 $-\log(1/5)=1.6$ 奈特的有限惊奇度，而非无穷大。

<!--en:2f0247a8-->
### 高斯先验与权重衰减

<!--en:6cc7c691-->
深度学习中的标准正则化手段——权重衰减——正是高斯先验的 MAP 惩罚。这针对的是 $L_2$ 惩罚形式的权重衰减；与 Adam 配合使用的解耦变体（:numref:`sec_adamw`）不再严格等同于 MAP 惩罚。:numref:`sec_weight_decay` 为线性回归推导过这一对应，这里我们用本节记号将其表述为适用于任意高斯目标噪声模型。假设各参数先验地较小且相互独立，$\theta_j \sim \mathcal{N}(0,\tau^2)$，其中 $\tau$ 反映我们预期的典型量级。先验密度正比于 $\exp\!\big(-\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)\big)$，因此其负对数除去常数为 $\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)$。与高斯 NLL :eqref:`eq_mdl-gaussian-nll` 合并，MAP 目标 :eqref:`eq_mdl-map` 化为

<!--en:b9013ff1-->
两边同乘正常数 $\sigma^2/n$ 不改变极小点，恰好还原 :numref:`sec_weight_decay` 的权重衰减目标：

<!--en:7828932e-->
像本书通常所做的那样不惩罚偏置 $b$，对应于给 $b$ 赋予平坦先验。注意平均损失中的惩罚权重 $\lambda$ 按 $1/n$ 缩小：先验在数据稀缺时作用最大，随样本增长逐渐淡出。:numref:`subsec_mdl-weight-decay-duality` 将同一惩罚等价解释为对权重范数的约束。

<!--en:08ed1622-->
把高斯先验换成尺度为 $s$ 的 *Laplace* 先验 $p(\boldsymbol{\theta})\propto e^{-\lVert\boldsymbol{\theta}\rVert_1/s}$，便产生 $L_1$ 惩罚 $\lVert\boldsymbol{\theta}\rVert_1/s$，其在零点处的尖折鼓励精确的零值，从而得到稀疏参数向量。:numref:`fig_mdl-prob-map-prior` 在一维中展示了这场拔河：NLL 把估计拉向 MLE，负对数先验把它拉向先验均值，而 MAP 估计停在两者之间。

<!--en:0a294a35-->
![最大后验在数据与先验之间取得平衡。负对数似然（蓝色）在 MLE 处取极小值；加上以先验均值为中心的高斯先验的负对数（橙色虚线）得到 MAP 目标（绿色），将极小点从 MLE 拉向先验均值。更紧的先验（更小的 $\tau$）拉力更强；而当 $\tau\to\infty$ 时先验趋平，MAP 退化为 MLE。](../img/mdl-prob-map-prior.svg)

<!--en:11276f71-->
同一张图让两种极限一目了然：当先验趋于平坦（$\tau\to\infty$ 或 $s\to\infty$）时惩罚消失；当样本量 $n$ 增大时，NLL 按 $n$ 成比例加深而先验保持不变。在任一极限下，MAP 都收敛回 MLE。

<!--en:4deca5c6-->
### Beta 先验与伪计数

<!--en:9dfaa1a8-->
对硬币而言，参数 $\theta$ 落在 $[0,1]$ 上，Beta 族是最自然的先验。参数 $a,b>0$ 的 $\mathrm{Beta}(a,b)$ 先验密度正比于 $\theta^{a-1}(1-\theta)^{b-1}$。乘以硬币似然 :eqref:`eq_mdl-coin-like` 只需把观测计数加到指数上，因此后验仍留在 Beta 族中，即 :numref:`sec_mdl-exponential-family` 中的共轭更新：

<!--en:c4ec064a-->
该后验的函数形式完全等同于 $n_H+a-1$ 次正面与 $n_T+b-1$ 次反面的硬币似然。只要两个指数均为正，最大化它就与求硬币 MLE 完全相同——“正面指数除以总指数”：

<!--en:652cccfe-->
因此对后验众数而言，先验相当于在计算经验频率之前往样本里追加 $a-1$ 次想象正面与 $b-1$ 次想象反面。这与 :numref:`sec_mdl-exponential-family` 中的约定一致：$a$ 与 $b$ 是后验均值的*伪计数*，而 $a-1$ 与 $b-1$ 是后验众数的伪计数。$\mathrm{Beta}(2,2)$ 先验为众数各添一次正反面，将 $9/13\approx 0.692$ 拉到 $(9+1)/(13+2) = 2/3$，将 HHH 拉到 $4/5$；而强先验 $\mathrm{Beta}(30,30)$ 会把 MAP 估计牢牢锚定在 $1/2$ 附近，直到观测抛掷数压倒其 $58$ 次想象抛掷。

<!--en:371e2b3f-->
这两种汇总在一个经典公式里交汇。在平坦先验 $\mathrm{Beta}(1,1)$ 下，后验均值是 Laplace 继承法则 $(n_H+1)/(n+2)$ :cite:`Laplace.1814`，在基于计数的分类器中广为人知为加一平滑。同样的比值也是 $\mathrm{Beta}(2,2)$ 下的 MAP 估计，而平坦先验 $\mathrm{Beta}(1,1)$ 下的 MAP 只是返回原始 MLE。因此，加一平滑是平坦先验下的后验均值，而非平坦先验下的 MAP 估计。

<!--en:02094966-->
### 后验众数与后验分布

<!--en:78e21cf6-->
后验众数有一个微妙的弱点：它依赖于模型的参数化方式。在非线性变量替换下，概率密度会乘上一个 Jacobian 因子，尽管所有区域的概率完全不变，峰值位置却会发生偏移。$\mathrm{Beta}(1,1)$ 先验在 $\theta$ 上是平坦的，但同样的信念改用对数几率 $\eta=\log\frac{\theta}{1-\theta}$ 表示时却不再平坦，在 $\eta$ 上求 MAP 估计得到的是 $10/15$ 而非 $9/13$（练习 :exref:`ex_mdl-maximum-likelihood-map-log-odds`）。似然没有 Jacobian，因为它的值是直接附着在参数空间各点上的数据概率。因此，MLE 具有**等变性**：若 $\hat\theta$ 是 $\theta$ 的 MLE，则对任意一一变换 $g$，$g(\hat\theta)$ 都是 $g(\theta)$ 的 MLE :cite:`Wasserman.2013`。例如，硬币对数几率的 MLE 就是 $\log\frac{9/13}{4/13}=\log\frac94$。这正是最大似然不带先验定义、而非定义为“平坦先验下的 MAP”的原因——后者的答案只要换一种参数写法就会改变。等变性自身也有权衡：正如同一练习所示，没有任何估计量能在所有重参数化下同时既等变又无偏。

<!--en:271a8c86-->
更深层的局限在于，MAP 与 MLE 一样，把我们的全部认识坍缩成了单个参数向量。完整后验 $p(\boldsymbol{\theta}\mid X)$ 刻画了看到数据之后参数仍残留多少不确定性。通过对这种不确定性求平均来做预测 $\int p(x\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}\mid X)\,d\boldsymbol{\theta}$ 计入了参数不确定性，而直接代入众数则将其抛弃。由于这类积分极少有闭式解，如何近似它们便是 :numref:`sec_mdl-bayesian-computation` 的主题。

<!--en:039d9c59-->
不过眼下先有一道更直接的障碍。本节所有内容都假定每个观测的概率可以直接写成参数的函数。当每个数据点来自若干隐藏来源之一、而我们并未观测到具体是哪一个时，该概率就变成对隐藏可能性的求和，而和的对数不再能干净拆分成简单项。:numref:`sec_mdl-latent-em-elbo` 将展示此时应当改而优化什么。

<!--en:30ac03ff-->
## 小结

<!--en:72ca6440-->
最大似然挑选令观测数据出现概率最大的参数；在实践中，这意味着最小化负对数似然（即逐样本惊奇度之和）。大多数标准训练损失都通过选定噪声模型而由此产生：高斯噪声导出平方误差，Laplace 噪声导出绝对误差，离散结果导出交叉熵（其中平均损失永不低于经验频率的熵）。同一个损失函数的曲率还量化了精度：在正则性条件下，MLE 的误差近似服从方差为 $1/(nI)$ 的高斯分布，其中 Fisher 信息 $I$ 既是得分的方差又是 NLL 的期望曲率，恰好触及无偏估计量的 Cramér–Rao 下界。当模型设定失配或不可识别时，这些经典保证便会失效，而深度神经网络恰好两者皆犯。最后，引入先验使 MAP 估计成为“NLL 加正则化项”：高斯先验导出权重衰减，Beta 先验加入伪计数，但 MAP 估计仍将后验坍缩为了单个点。

<!--en:2294243a-->
## 练习

<!--en:7607c3bb-->
1. **交叉熵下限**。由 :numref:`subsec_mdl-nll-crossentropy`，离散结果的平均 NLL 等于 $H(\hat p_{\textrm{data}})+D_{\textrm{KL}}(\hat p_{\textrm{data}}\,\|\,p_{\boldsymbol{\theta}})$，因此无法低于经验熵。
    1. 以奈特为单位计算 $9$ 次正面、$4$ 次反面的硬币序列的这一熵下限，以及均匀硬币模型 $\theta=1/2$ 的 KL 间隙。
    1. 某分类器对 $p(y\mid\mathbf x)$ 建模，且能为每个不同输入分别表示标签上的任意分布。证明它在训练集上能达到的最小平均 NLL 是经验条件熵 $\sum_{\mathbf x}\hat p_{\textrm{data}}(\mathbf x)\,H\big(\hat p_{\textrm{data}}(\cdot\mid\mathbf x)\big)$。对一个二分类任务计算该值：其中 $100$ 个不同输入各自出现 $10$ 次，且恰好有一次带有错误标签。
    1. 现在假设每个训练输入只出现一次，如同典型图像数据集。此时 (b) 中的下限是多少？为何接近零的训练损失完全不能反映标签噪声有多大？我们能够测量的哪一个量以总体条件熵 $H(Y\mid X)$ 为下限？
   :exlabel:`ex_mdl-maximum-likelihood-cross-entropy-floor`

<!--en:d1599121-->
1. **学习噪声方差**。高斯 NLL :eqref:`eq_mdl-gaussian-nll` 将方差 $\sigma^2$ 固定。这里同时学习方差。
    1. 将单个共享 $\sigma^2$ 与 $\boldsymbol{\theta}$ 一并作为参数。固定 $\boldsymbol{\theta}$ 对 $\sigma^2$ 最小化 NLL，证明剩余目标等于 $\tfrac n2\log\big(\tfrac1n\sum_i(y_i-\hat y_i)^2\big)$ 加一个常数。关于 $\boldsymbol{\theta}$ 的极小点是否仍是最小二乘拟合？
    1. 某网络为每个输入同时输出均值 $\hat y(\mathbf x)$ 与方差 $\hat\sigma^2(\mathbf x)>0$。除去加性常数，它在训练集上的 NLL 为

       $$\sum_{i=1}^n\Big[\frac{(y_i-\hat y(\mathbf x_i))^2}{2\hat\sigma^2(\mathbf x_i)}+\frac12\log\hat\sigma^2(\mathbf x_i)\Big].$$

       证明只要网络能精确拟合单个训练点并不断缩小其方差，该目标就没有下界。:numref:`sec_mdl-latent-em-elbo` 中高斯混合似然的哪一条性质出于同一原因？
    1. 计算第 $i$ 个样本项关于 $\hat y(\mathbf x_i)$ 的梯度。假设预测方差追踪残差平方，即 $\hat\sigma^2(\mathbf x_i)\approx r_i^2$（$r_i=y_i-\hat y(\mathbf x_i)$）。此时梯度大小如何依赖于 $|r_i|$，与平方误差相比如何？这种加权会对当前拟合较差区域内的均值拟合产生什么影响 :cite:`Seitzer.Tavakoli.Antic.ea.2022`？
   :exlabel:`ex_mdl-maximum-likelihood-learned-noise-variance`

<!--en:d5526387-->
1. **非似然的损失函数**。设 $\phi(y,o)$ 为标签 $y$ 与模型输出 $o$ 的损失，记 $Z(o)=\sum_y e^{-\phi(y,o)}$。若 $Z(o)$ 不依赖于 $o$，则 $e^{-\phi(y,o)}/Z$ 是给定 $o$ 时 $y$ 的条件分布，其 NLL 等于 $\phi$ 加常数，因此最小化 $\phi$ 即最大似然。
    1. 对标签 $y\in\{-1,+1\}$，证明 logistic 损失 $\phi(y,o)=\log(1+e^{-yo})$ 满足 $Z(o)=1$，并指出模型赋予 $y=+1$ 的概率。
    1. 分别对 $|o|\le1$ 与 $|o|>1$ 计算支持向量机合页损失 $\phi(y,o)=\max(0,1-yo)$ 的 $Z(o)$。由此证明合页损失即便相差常数也不是任何 $y$ 给定 $o$ 条件分布的 NLL。必须在合页损失上加上哪一项才能得到 $e^{-\phi(y,o)}/Z(o)$ 的 NLL，该项在 $|o|$ 增大时如何表现？
    1. 对实数目标 $y$ 与预测 $\hat y$，取任意满足 $\int e^{-\rho(r)}\,dr<\infty$ 的残差损失 $\phi(y,\hat y)=\rho(y-\hat y)$（例如 Huber 损失）。证明 $Z(\hat y)=\int e^{-\rho(y-\hat y)}\,dy$ 不依赖于 $\hat y$。为何本题的条件对此类回归损失自动成立，而对分类损失却极具限制性？
   :exlabel:`ex_mdl-maximum-likelihood-losses-not-likelihoods`

<!--en:d6d0aec3-->
1. [code] **边界：线性可分数据与罕见结果**。当最优参数落在取值范围边缘时，最大似然会出现异常。
    1. 两个带标签点——$x=-1$（$y=0$）与 $x=+1$（$y=1$）——用无偏置 逻辑回归 $P(y=1\mid x)=\operatorname{sigmoid}(wx)$ 拟合。证明 NLL 为 $2\log(1+e^{-w})$，它对所有 $w$ 递减并趋于 $0$，且无有限 $w$ 能取到该下确界。正文中的哪一段硬币序列有同样的问题，而 $w\to\infty$ 对新点 $x=0.1$ 会给出什么预测？
    1. 加入先验 $w\sim\mathcal N(0,\tau^2)$。证明 MAP 估计满足 $2\operatorname{sigmoid}(-w)=w/\tau^2$，并在 $\tau=1$ 处数值求解。推广之：对任意线性可分数据集，logistic NLL 的下确界为 $0$ 且无极小点，而高斯先验会恢复有限 MAP 估计。
    1. 对硬币而言，$\hat\theta=n_H/n$ 的偏度为 $(1-2\theta)/\sqrt{n\theta(1-\theta)}$。在 $n=400$ 处分别计算 $\theta=0.7$ 与 $\theta=0.95$ 的偏度，并求出 $\theta=0.95$ 达到 $\theta=0.7$ 在 $n=400$ 处偏度所需的 $n$。当 $\theta$ 接近 $1$ 时，用反面的期望次数 $n(1-\theta)$ 表示偏度。为何决定高斯极限准确与否的是这一计数而非单独的 $n$？
    1. 模拟 $20{,}000$ 份 $n=400$ 次抛掷的数据集（`rng.binomial(n, theta, 20000) / n`），分别对 $\theta=0.7$ 与 $\theta=0.95$ 绘制 $\sqrt n(\hat\theta-\theta)$ 的直方图并与 $\mathcal N\big(0,\theta(1-\theta)\big)$ 对比。描述 $\theta=0.95$ 的直方图如何偏离理论曲线。
   :exlabel:`ex_mdl-maximum-likelihood-small-samples-boundary`

<!--en:01364979-->
1. **对数几率下的 MAP**。用对数几率 $\eta=\log\frac{\theta}{1-\theta}$ 参数化硬币，使得 $\theta=\operatorname{sigmoid}(\eta)$ 且 $\frac{d\theta}{d\eta}=\theta(1-\theta)$。保持 $\theta$ 上的均匀先验 $\mathrm{Beta}(1,1)$ 以及 $9$ 次正面、$4$ 次反面的序列。
    1. 利用 :numref:`sec_mdl-joint-distributions` 的密度变量替换公式 $p_\eta(\eta)=p_\theta(\theta)\,\lvert d\theta/d\eta\rvert$，求这一信念所蕴含的 $\eta$ 先验密度。证明它是 logistic 密度 $e^{-\eta}/(1+e^{-\eta})^2$（即均匀变量 $U$ 经 $\log\frac{U}{1-U}$ 变换后的分布），并不用计算、仅凭逆变换采样解释这一结果。
    1. 求 $\eta$ 的 MAP 估计并映射回 $\theta$。将其与 $\theta$ 参数化下的 MAP 估计、:numref:`subsec_mdl-map-vs-posterior` 中的 MLE $\log\frac94$ 以及 Laplace 继承法则对比。
    1. 对一般先验 $\mathrm{Beta}(a,b)$ 与计数 $n_H,n_T$ 重复 (b)。对数几率下的 MAP 估计复现了 $\theta$ 后验的哪一个汇总量？
    1. MLE 具有等变性，因此 $\theta^2$ 的 MLE 为 $\hat\theta^2$。证明其偏差为 $\mathbb{E}[\hat\theta^2]-\theta^2=\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$，并在 $\theta=9/13$、$n=13$ 处计算该值。由此得出结论：没有任何估计量能在所有光滑一一重参数化下同时既等变又无偏。
   :exlabel:`ex_mdl-maximum-likelihood-map-log-odds`

<!--en:444bc986-->
1. **ReLU 网络的对称性**。● 考虑标量输入 $x$、参数 $\boldsymbol{\theta}=(a_1,w_1,\ldots,a_h,w_h)$ 的网络 $f_{\boldsymbol{\theta}}(x)=\sum_{j=1}^h a_j\,\mathrm{ReLU}(w_jx)$，以及固定 $\sigma^2$ 的回归模型 $y\sim\mathcal N(f_{\boldsymbol{\theta}}(x),\sigma^2)$。可识别性的定义见 :numref:`subsec_mdl-mle-estimator-theory`。
    1. 证明对任意 $c>0$，将 $(a_j,w_j)$ 替换为 $(c\,a_j,\,w_j/c)$ 保持 $f_{\boldsymbol{\theta}}$ 不变。当没有两个隐藏单元重合时，置换隐藏单元会产生多少个计算同一函数的不同参数向量？
    1. 从 :eqref:`eq_mdl-fisher` 证明该模型的 Fisher 信息为 $I(\boldsymbol{\theta})=\mathbb{E}_x\big[\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)\,\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)^\top\big]/\sigma^2$。在 $c=1$ 处对 (a) 中的缩放关于 $c$ 求导，找出满足 $I(\boldsymbol{\theta})\mathbf v=\mathbf 0$ 的非零向量 $\mathbf v$。:eqref:`eq_mdl-asymptotic-normality` 背后的哪条假设失效了？
    1. 均方误差 $\tfrac1n\sum_i(y_i-f_{\boldsymbol{\theta}}(x_i))^2$ 关于 $a_j$ 的 Hessian 对角元素为 $\tfrac2n\sum_i\mathrm{ReLU}(w_jx_i)^2$。该元素在 (a) 的缩放下如何变化？计算关于 $w_j$ 的 Hessian 对角元素，解释为何对 ReLU 单元（远离折点 $w_jx_i=0$ 时）其中不含残差项，并说明它在缩放下如何变化。这对基于 Hessian 特征值来度量极小点平坦程度的指标意味着什么 :cite:`Dinh.Pascanu.Bengio.ea.2017`？
   :exlabel:`ex_mdl-maximum-likelihood-relu-symmetries`

<!--en:4923ca9c-->
1. **移动支撑集**。● 设 $x_1,\ldots,x_n$ 独立且在 $[0,\theta]$ 上均匀分布，$\theta>0$ 未知。该模型违反了 :numref:`subsec_mdl-mle-estimator-theory` 中的一条正则性条件。
    1. 写出关于 $\theta$ 的似然函数，证明 MLE 为 $\hat\theta=\max_i x_i$。为何令导数为零找不到它？
    1. 证明对 $0\le t\le n\theta$ 有 $P\big(n(\theta-\hat\theta)>t\big)=\big(1-\tfrac{t}{n\theta}\big)^n$，并求 $n\to\infty$ 时的极限。误差随 $n$ 以何速率收缩，极限分布是高斯分布吗？
    1. 在支撑集内，得分为 $s(x;\theta)=-1/\theta$。计算 $\mathbb{E}_\theta[s]$。推导零均值得分的哪一步失效了（对照 :numref:`sec_mdl-expectation-gradients` 中的练习 :exref:`ex_mdl-integral-calculus-moving-support`）？
    1. 无偏估计量 $\tfrac{n+1}{n}\hat\theta$ 的方差为 $\theta^2/(n(n+2))$。将其与 :eqref:`eq_mdl-cramer-rao` 形式上给出的下限 $1/(n\,\mathbb{E}_\theta[s^2])$ 对比。Cramér–Rao 下界证明中的哪一步在这里失效了？
   :exlabel:`ex_mdl-maximum-likelihood-moving-support`

<!--en:f136f1ae-->
1. [extended] **模型设定失配与三明治协方差**。●● 本题在 Fisher 信息的两种形式不再相等时完成渐近正态性的启发式推导。当模型族中没有任何成员是真实数据生成规律时，MLE 收敛到最小化总体 KL 散度的伪真参数 $\boldsymbol{\theta}^\dagger$（:numref:`subsec_mdl-mle-limits`），其离散度不再是 $I^{-1}/n$ :cite:`White.1982`。记 $\mathbf A=-\mathbb{E}\big[\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta}^\dagger)\big]$ 与 $\mathbf B=\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\,s(x;\boldsymbol{\theta}^\dagger)^\top\big]$，期望均取自真实数据生成规律。
    1. 在 $\boldsymbol{\theta}^\dagger$ 附近将一阶条件 $\sum_i s(x_i;\hat{\boldsymbol{\theta}})=\mathbf 0$ 展开至一阶，并对 $\tfrac{1}{\sqrt n}\sum_i s(x_i;\boldsymbol{\theta}^\dagger)$ 应用中心极限定理，论证

       $$\sqrt n\,\big(\hat{\boldsymbol{\theta}}-\boldsymbol{\theta}^\dagger\big)\xrightarrow{d}\mathcal N\big(\mathbf 0,\ \mathbf A^{-1}\mathbf B\mathbf A^{-1}\big).$$

       为何尽管模型设定错误，仍有 $\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\big]=\mathbf 0$？证明当模型正确时该协方差退化为 :eqref:`eq_mdl-asymptotic-normality` 中的形式。
    1. 用速率为 $\lambda$ 的 Poisson 模型拟合均值为 $m$、形状参数为 $\alpha$（方差为 $m+m^2/\alpha$）的负二项分布计数。求 $\hat\lambda$、$\lambda^\dagger$、$\mathbf A$ 与 $\mathbf B$。逆 Fisher 信息将 $\hat\lambda$ 的方差低估了多少倍？
    1. 用 Newton 法拟合单特征 Poisson 回归 $\log\lambda(x)=w_0+w_1x$，对该模型迭代式为 $\mathbf w\leftarrow\mathbf w+(\mathbf Z^\top\operatorname{diag}(\lambda_i)\mathbf Z)^{-1}\mathbf Z^\top(\mathbf y-\boldsymbol\lambda)$（$\mathbf Z$ 的各行为 $(1, x_i)$，$\lambda_i=\lambda(x_i)$）。此时单个观测为二元组 $(x_i,y_i)$，$\log p(y_i\mid x_i,\mathbf w)$ 取代 $\mathbf A$ 与 $\mathbf B$ 中的 $\log p(x\mid\boldsymbol{\theta})$，两者均在拟合值 $\hat{\mathbf w}$ 处用样本均值估计。生成 $2{,}000$ 份 $n=500$ 的数据集：$x\sim\mathcal N(0,1)$、$\mathbf w=(1,0.5)$，并以 $\alpha=2$ 生成负二项计数（先从形状 $\alpha$、均值 $\lambda(x)$ 的 Gamma 分布抽取速率，再以该速率抽取 Poisson 计数）。比较 $\hat w_1$ 的三种标准误：逆 Fisher 信息、三明治公式以及跨数据集 $\hat w_1$ 的标准差。前两者标称 $95\%$ 置信区间覆盖 $w_1=0.5$ 的比例各是多少？用 $\alpha=10^6$ 重复实验。
    1. :numref:`sec_mdl-exponential-family` 的练习 :exref:`ex_mdl-distributions-poisson-regression`c 表明，当计数过度离散时 Poisson 拟合仍能恢复 $\mathbf w$。模型的哪一部分出错才会使 $\mathbf w^\dagger$ 偏离 $\mathbf w$？在那种情形下，(c) 中的三明治区间覆盖的是哪一个参数？
   :exlabel:`ex_mdl-maximum-likelihood-sandwich`

<!--en:229f8652-->
[讨论](https://d2l.discourse.group/t/416)

<!--en:2b46c1c0-->
[讨论](https://d2l.discourse.group/t/1096)

<!--en:8f59a3a0-->
[讨论](https://d2l.discourse.group/t/1097)

<!--en:8f59a3a0-2-->
[讨论](https://d2l.discourse.group/t/1097)

<!--en:3d2f153d-->
最大似然、Fisher 信息与 MAP 估计<br>**似然与 NLL · KL 下限 · 噪声模型 · 得分函数与 Fisher 信息 · Cramér–Rao 下界 · MAP 与先验**

<!--en:819eec5a-->
::: {.slide title="十三次抛掷九次正面：为何是 9/13？"}

<!--en:25d9aa8a-->
[动机与核心问题]{.kicker}

<!--en:dd32f200-->
- **哪条原则唯独挑出了 $\hat{\theta} = 9/13 \approx 0.692$？** 为何经验频率是正确的估计量，同一原则又如何为 $10^9$ 参数的网络定义损失函数？

<!--en:d46913ac-->
- **$13$ 次抛掷把 $\theta$ 钉得有多紧？** 曲率 $1/\sqrt{nI(\hat{\theta})} \approx 0.128$ 给出 $95\%$ 区间 $[0.44, 0.94]$，仍覆盖均匀硬币（$\theta = 0.5$）。

<!--en:a4f1dd57-->
- **如果 $3$ 次抛掷全出 $\mathrm{HHH}$ 怎么办？** 先验（MAP）对小样本正则化，避免断言反面永不出现（$\hat{\theta} = 1$）。

<!--en:76db6728-->
::: {.slide title="最大似然原则"}

<!--en:08cb5ebf-->
[似然函数]{.kicker}

<!--en:6a2951d3-->
- **概率与似然的区别**：固定 $\boldsymbol{\theta}$ 而变动 $X$ 得到数据集上的归一化分布；固定观测 $X$ 而变动 $\boldsymbol{\theta}$ 得到**似然**（关于 $\boldsymbol{\theta}$ 并不积分为 $1$）。

<!--en:514f665e-->
- **频率派视角**：$\boldsymbol{\theta}$ 是固定的未知常数，MLE 选出令已观测数据集 $X$ 最可能出现的参数向量。

<!--en:62572eb6-->
::: {.slide title="算例：硬币似然"}

<!--en:b7088e6c-->
[Bernoulli 最大似然]{.kicker}

<!--en:8ba05e61-->
- **独立抛掷概率相乘**：$n_H$ 次正面与 $n_T$ 次反面的似然为 $P(X \mid \theta) = \theta^{n_H}(1-\theta)^{n_T}$。

<!--en:26625088-->
- **取对数保持峰值位置**：对 $\log P(X \mid \theta) = n_H \log \theta + n_T \log(1-\theta)$ 求导得：
  $$\frac{n_H}{\theta} - \frac{n_T}{1-\theta} = 0 \implies \hat{\theta} = \frac{n_H}{n_H + n_T}$$

<!--en:2ea82a51-->
- **样本量使曲率更尖锐**：从 $9/13$ 扩增到 $90/130$，峰值仍停在 $\hat{\theta} = 9/13 \approx 0.69$，但似然曲线收窄了 $\sqrt{10} \approx 3.2\times$。

<!--en:c0ee66eb-->
::: {.slide title="浮点下溢与负对数似然"}

<!--en:78345ec6-->
[数值稳定性]{.kicker}

<!--en:73d58e61-->
- **乘积下溢**：将 $10^9$ 个接近 $1/2$ 的因子相乘在 `float32` 与 `float64` 中都会变成 $(1/2)^{10^9} = \texttt{0.0}$，彻底摧毁梯度信号。

<!--en:e3b71d02-->
- **可加 NLL 与 SGD**：取 $-\log$ 把乘积转为良态求和，其梯度解耦为无偏小批量均值。

<!--en:1593669b-->
::: {.slide title="用梯度下降最小化 NLL"}

<!--en:7233da4b-->
[数值优化]{.kicker}

<!--en:adf19569-->
即便存在闭式解，我们也可以在 $n_H = 8{,}675{,}309$ 次正面、$n_T = 256{,}245$ 次反面上数值最小化硬币 NLL $\ell(\theta) = -\bigl(n_H \log \theta + n_T \log(1-\theta)\bigr)$：

<!--en:d9b90987-->
**系统陷阱（求和损失与平均损失）**：由于 $\ell(\theta)$ 在 $n \approx 8.9 \times 10^6$ 次抛掷上*求和*，其梯度带有因子 $n$，迫使学习率小到 `lr = 1e-9`。除以 $n$ 转为最小化*平均* NLL $\frac{1}{n}\ell(\boldsymbol{\theta})$ 可使稳定步长与批量或数据集大小无关。

<!--en:27157b8f-->
::: {.slide title="交叉熵与经验熵下限"}

<!--en:aeb9f79b-->
[信息论视角]{.kicker}

<!--en:062b578f-->
- **为何训练曲线在零以上趋平**：经验熵 $H(\hat{p}_{\mathrm{data}})$ 由数据固定（$9/13$ 次正面为 $0.617$ 奈特）。

<!--en:410a2cc3-->
- **作为前向 KL 投影的 MLE**：最小化平均 NLL 等价于在模型族允许范围内将 $D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}}) \ge 0$ 压向零。

<!--en:07c976a5-->
::: {.slide title="作为前向 KL 散度最小化的 MLE"}

<!--en:3f7996e5-->
[交叉熵的几何]{.kicker}

<!--en:a63971ae-->
- **不可约数据下限**：对 $9$ 次正面与 $4$ 次反面，经验熵下限为 $H(9/13) = 0.617$ 奈特，仅在 $\hat{\theta} = 9/13$ 处触底。

<!--en:6b2fa11d-->
- **参数失配的 KL 惩罚**：均匀硬币（$\theta = 0.5$）招致 $\log 2 = 0.693$ 奈特（$0.076$ 奈特的 KL 散度）；$\theta = 0.9$ 招致 $0.164$ 奈特的 KL 间隙。

<!--en:61b705b3-->
- **分类训练下限与测试下限**：当每个训练输入 $\mathbf{x}_i$ 唯一时，其经验标签分布是独热的（$H = 0$），因此过参数化网络可将训练 NLL 压至 $0$，而留出测试 NLL 仍被 $H(Y \mid X)$ 托底。

<!--en:3992e64f-->
::: {.slide title="连续数据与微分熵"}

<!--en:c401684a-->
[连续似然]{.kicker}

<!--en:6d4e4879-->
对抽自密度 $p(x \mid \boldsymbol{\theta})$ 的连续观测 $x_1, \dots, x_n$，击中任意精确实数的概率为零。我们改而要求每个观测在微小容差 $\epsilon > 0$ 内匹配：

<!--en:7808da11-->
- **精度容差消去**：加性常数 $-n\log\epsilon$ 不依赖 $\boldsymbol{\theta}$，因此最小化负对数密度 $-\sum_i \log p(x_i \mid \boldsymbol{\theta})$ 与 $\epsilon$ 无关。

<!--en:7096be43-->
- **密度可超过 $1$（且 NLL 可为负）**：因只有 $\epsilon\,p(x \mid \boldsymbol{\theta})$ 是无量纲概率，方差极小（$\sigma^2 \ll 1$）的尖窄密度满足 $p(x \mid \boldsymbol{\theta}) > 1$ 且 $\log p > 0$。

<!--en:f6a9b791-->
- **总体 KL 目标**：在真实密度 $p_\star$ 的总体层面上，$\mathbb{E}_{x \sim p_\star}[-\log p(x \mid \boldsymbol{\theta})] = h(p_\star) + D_{\mathrm{KL}}(p_\star \,\|\, p_{\boldsymbol{\theta}})$，其中 $h(p_\star) = -\int p_\star(x)\log p_\star(x)\,dx$ 为微分熵。

<!--en:4f0f1566-->
::: {.slide title="噪声模型决定训练损失"}

<!--en:584eb32f-->
[概率损失函数]{.kicker}

<!--en:7b9f58ee-->
假设目标满足 $y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i) + \varepsilon_i$（高斯噪声 $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$），得 $-\log \prod_i \mathcal{N}(y_i; \hat{y}_i, \sigma^2) = \frac{1}{2\sigma^2}\sum_i (y_i - \hat{y}_i)^2 + \frac{n}{2}\log(2\pi\sigma^2)$。每种标准训练损失都对应一个条件噪声分布 $p(y \mid \mathbf{x})$：

<!--en:c3c72eab-->
| 噪声模型 $p(y \mid \mathbf{x})$ | 单样本 NLL $-\log p(y \mid \mathbf{x})$ | 深度学习损失 |

<!--en:2ba27c3f-->
| **高斯**（固定 $\sigma^2$） | $\tfrac{1}{2\sigma^2}(y - \hat{y})^2 + \tfrac{1}{2}\log(2\pi\sigma^2)$ | 均方误差（MSE） |

<!--en:c77be15a-->
| **Bernoulli**（$y \in \{0, 1\}$） | $-y\log \hat{p} - (1-y)\log(1-\hat{p})$ | 二元交叉熵（BCE） |

<!--en:530135ec-->
| **类别分布**（独热 $\mathbf{y}$） | $-\sum_{k=1}^K y_k \log \hat{p}_k$ | Softmax 交叉熵 |

<!--en:3c9cda8a-->
| **Laplace**（固定尺度 $s$） | $\tfrac{1}{s}\lvert y - \hat{y}\rvert + \log(2s)$ | 平均绝对误差（MAE / $L_1$） |

<!--en:fdd22e54-->
并非每个损失都是负对数似然：SVM 合页损失 $\max(0, 1 - y\hat{y})$ 不存在与模型输出 $\hat{y}$ 无关的有限归一化常数 $Z(\hat{y}) = \sum_{y \in \{\pm 1\}} e^{-\phi(y,\hat{y})}$。

<!--en:01416f6e-->
::: {.slide title="异常值下的高斯噪声与 Laplace 噪声"}

<!--en:8e715395-->
[稳健性与尾部行为]{.kicker}

<!--en:a63edbfa-->
- **传感器读数 $\{1, 2, 3, 4, 100\}$**：假设第五个读数是受损异常值，我们要拟合单个常数 $c$。

<!--en:fa00789e-->
- **高斯 NLL（二次）**：最小化 $\frac{1}{2}\sum_i (y_i - c)^2$ 令 $\sum_i (c - y_i) = 0$，由于梯度随残差线性增长，估计被拉到**样本均值** $c = 22$。

<!--en:dbc12220-->
- **Laplace NLL（分段线性）**：最小化 $\sum_i \lvert y_i - c\rvert$ 赋予每个点无关距离的单位斜率 $\pm 1$，将估计稳稳锚定在**样本中位数** $c = 3$。

<!--en:95f926bf-->
::: {.slide title="得分函数的期望为零"}

<!--en:1bcd4dc3-->
[一阶最优性]{.kicker}

<!--en:95b15fd5-->
- **一阶最优性**：MLE $\hat{\boldsymbol{\theta}}$ 求解 $\sum_{i=1}^n s(x_i; \hat{\boldsymbol{\theta}}) = \mathbf{0}$。

<!--en:764abaa9-->
- **为何在 $\boldsymbol{\theta}^\star$ 处平均得分为零**：利用 $\nabla_{\boldsymbol{\theta}} p = p\,\nabla_{\boldsymbol{\theta}} \log p$，在积分号下对 $\int p(x \mid \boldsymbol{\theta})\,dx = 1$ 求导得 $\mathbb{E}_{\boldsymbol{\theta}}[s(x; \boldsymbol{\theta})] = \nabla_{\boldsymbol{\theta}} 1 = \mathbf{0}$。

<!--en:7cbc2e5d-->
::: {.slide title="Fisher 信息与曲率恒等式"}

<!--en:5dac73e9-->
[二阶几何]{.kicker}

<!--en:e49f0bf3-->
- **信息恒等式**：用乘积法则对 $\int s(x;\boldsymbol{\theta})p(x\mid\boldsymbol{\theta})\,dx = \mathbf{0}$ 再求一次导，证明 $\mathbb{E}[\nabla^2 \log p] + \mathbb{E}[s\,s^\top] = \mathbf{0}$。

<!--en:35dbd72d-->
- **对偶性**：Fisher 信息同时等于**单样本梯度的方差**以及 **NLL 的期望曲率（Hessian）**。

<!--en:ec050c55-->
::: {.slide title="三个模型的 Fisher 信息"}

<!--en:2988cf19-->
[具体 Fisher 矩阵]{.kicker}

<!--en:493ea609-->
- **Bernoulli 硬币**：$s(x;\theta) = \frac{x}{\theta} - \frac{1-x}{1-\theta}$，$-s'(x;\theta) = \frac{x}{\theta^2} + \frac{1-x}{(1-\theta)^2}$，代入 $\mathbb{E}[x] = \theta$ 取期望得：
  $$I(\theta) = \frac{1}{\theta(1-\theta)}$$

<!--en:22f3b576-->
- **高斯 $\mathcal{N}(\mu, \sigma^2)$**：$I(\mu, \sigma) = \operatorname{diag}\bigl(\frac{1}{\sigma^2},\, \frac{2}{\sigma^2}\bigr)$，NLL 沿 $\sigma$ 方向的弯曲程度是沿 $\mu$ 方向的两倍。

<!--en:5bef0488-->
- **Cauchy 位置参数**：对 $p(x\mid\theta) = \frac{1}{\pi(1+(x-\theta)^2)}$，令 $x-\theta = \tan\varphi$ 得 $s = \sin 2\varphi$ 且 $I(\theta) = \mathbb{E}[\sin^2 2\varphi] = \frac{1}{2}$。

<!--en:e7a80930-->
::: {.slide title="借由自动微分验证信息恒等式"}

<!--en:641f1d8b-->
[自动微分]{.kicker}

<!--en:fa75d2ec-->
当闭式积分繁琐时，对得分及其导数做逐样本自动微分可在 $\theta^\star = 0$ 的 $10{,}000$ 个 Cauchy 样本上直接验证 Fisher 信息的两种形式：

<!--en:baef6490-->
尽管 Cauchy 分布的尾部厚重到均值和方差都不存在，其得分 $s(x;\theta) = \frac{2(x-\theta)}{1+(x-\theta)^2}$ 有界于 $[-1, 1]$，给出有限 Fisher 信息 $I = 0.5$ 并自动压低极端异常值的权重。

<!--en:f1768641-->
::: {.slide title="从 NLL 曲率读出误差棒"}

<!--en:1b605a05-->
[实用不确定性]{.kicker}

<!--en:7d5641f9-->
- **观测曲率法则**：在 $\hat{\theta} = 9/13$ 处，$\ell''(\hat{\theta}) = 61.0 \implies \widehat{\mathrm{se}} = 1/\sqrt{61.0} = 0.128$。

<!--en:c9bd95c6-->
- **不能排除均匀硬币**：$95\%$ 置信区间 $[0.44, 0.94]$ 包含 $\theta = 0.5$；将半宽压至 $\pm 0.05$ 需要 $n \approx 330$ 次抛掷。

<!--en:0de79a1e-->
::: {.slide title="最大似然估计量的一致性"}

<!--en:82b1d939-->
[大样本收敛]{.kicker}

<!--en:50bedfea-->
在分析围绕 $\boldsymbol{\theta}^\star$ 的波动之前，需先确认当 $n \to \infty$ 时 $\hat{\boldsymbol{\theta}}_n \xrightarrow{P} \boldsymbol{\theta}^\star$。由大数定律，经验平均 NLL 收敛于总体交叉熵：

<!--en:5c798d68-->
- **一致性的四个条件**：(1) 数据独立同分布于 $p_{\boldsymbol{\theta}^\star}$，(2) **可识别性**（$p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}^\star} \implies \boldsymbol{\theta} = \boldsymbol{\theta}^\star$），(3) 总体极小点充分分离，以及 (4) $\frac{1}{n}\ell(\boldsymbol{\theta})$ 关于 $\boldsymbol{\theta}$ **一致收敛**。

<!--en:c2688de7-->
- **为何逐点收敛不够**：大数定律仅在每个固定 $\boldsymbol{\theta}$ 处成立，要保证随机曲线的*极小点*收敛到极限曲线的极小点，需要一致收敛。

<!--en:5d79dd2f-->
- **深度网络的不可识别性**：置换隐藏单元或缩放 ReLU 层会改变 $\boldsymbol{\theta}$，却不改变预测分布 $p_{\boldsymbol{\theta}}(y \mid \mathbf{x})$。

<!--en:05a3ec98-->
::: {.slide title="MLE 的渐近正态性"}

<!--en:817b730c-->
[三步推导]{.kicker}

<!--en:70781d40-->
- **1. 在 $\boldsymbol{\theta}^\star$ 处线性化得分**：$0 = S_n(\hat{\theta}) \approx S_n(\theta^\star) + S_n'(\theta^\star)(\hat{\theta} - \theta^\star)$。

<!--en:b26529b7-->
- **2. CLT 除以 LLN**：由 CLT，$S_n(\theta^\star)/\sqrt{n} \xrightarrow{d} \mathcal{N}(0, I(\theta^\star))$；由 LLN，$-S_n'(\theta^\star)/n \xrightarrow{P} I(\theta^\star)$，得方差 $I / I^2 = 1/I$。

<!--en:e22043fe-->
::: {.slide title="Cauchy 位置模型上的 Fisher 得分法"}

<!--en:63718f6d-->
[经验验证]{.kicker}

<!--en:031c5195-->
- **为何普通 Newton 法在 Cauchy 上失效**：远离极小点时，Cauchy 的观测二阶导数 $\frac{2(1-u^2)}{(1+u^2)^2}$ 在 $\lvert u\rvert > 1$ 时变负，把 Newton 步推向山坡上方。

<!--en:ad5f0517-->
- **Fisher 得分法**：用期望曲率 $nI = n/2 > 0$ 替代观测曲率，得到稳定更新 $\theta \leftarrow \theta + \frac{2}{n}S_n(\theta)$。

<!--en:42dc726c-->
- **$n = 100$ 处高度吻合**：在 $4{,}000$ 份数据集上，$\sqrt{n}(\hat{\theta} - \theta^\star)$ 的直方图紧贴 $\mathcal{N}(0, 1/I) = \mathcal{N}(0, 2)$（各次运行 $\mathrm{sd} \approx 1.40$–$1.47$，对比极限 $\sqrt{2} \approx 1.41$）。

<!--en:a07ce1bd-->
::: {.slide title="Cramér–Rao 下界与有效性"}

<!--en:f9549d60-->
[MLE 的最优性]{.kicker}

<!--en:f1aa0b99-->
是否有无偏估计量（对所有 $\theta$ 满足 $\mathbb{E}_\theta[\tilde{\theta}] = \theta$）能取得小于 $\frac{1}{nI(\theta)}$ 的方差？在积分号下对 $\int \tilde{\theta}(X)\,P(X \mid \theta)\,dX = \theta$ 求导并代入 $\partial_\theta P = P\,S_n$，得：

<!--en:62f80413-->
两边平方即证 **Cramér–Rao 下界** $\operatorname{Var}(\tilde{\theta}) \ge \frac{1}{nI(\theta)}$，表明 MLE 具有**渐近有效性**。在 $4{,}000$ 份数据集上比较三种 Cauchy 位置估计量证实了这一差距：

<!--en:6cd224c6-->
::: {.slide title="经典 MLE 理论何时失效"}

<!--en:9424be2e-->
[统计陷阱与模型失配]{.kicker}

<!--en:f9943472-->
渐近正态性与 Cramér–Rao 下界背后的每条正则性条件在真实工作流中都可能破裂：

<!--en:4efaa4d9-->
- **有限样本偏差与边界**：高斯方差 MLE 除以 $n$（$\mathbb{E}[\hat{\sigma}^2] = \frac{n-1}{n}\sigma^2$）；在线性可分 逻辑回归或 $\mathrm{HHH}$ 抛掷上，NLL 下确界落在 $\pm\infty$ 或边界处。

<!--en:adc36530-->
- **依赖参数的支撑集**：对 $\mathrm{Uniform}(0, \theta)$，$\hat{\theta} = \max_i x_i$ 以 $1/n$ 而非 $1/\sqrt{n}$ 收敛，且 $\frac{n+1}{n}\hat{\theta}$ 方差为 $O(1/n^2)$，突破形式上的 Cramér–Rao 公式（因移动边界 $x = \theta$ 破坏了积分号下求导）。

<!--en:8a4aa2f4-->
- **ReLU 网络中的奇异 Fisher 矩阵**：缩放 $(a_j, w_j) \mapsto (c a_j, w_j/c)$ 保持 $a_j \mathrm{ReLU}(w_j x)$ 不变，在 $I(\boldsymbol{\theta})$ 中制造零特征值，使 $I(\boldsymbol{\theta})^{-1}$ 不存在。

<!--en:eb28f169-->
- **模型设定失配与三明治协方差**：当真实分布 $p_\star \notin \{p_{\boldsymbol{\theta}}\}$ 时，MLE 收敛到 KL 投影 $\boldsymbol{\theta}^\dagger$，但得分方差 $\mathbf{B} = \mathbb{E}[s\,s^\top]$ 不再等于期望曲率 $\mathbf{A} = -\mathbb{E}[\nabla^2 \log p]$，导出 **Huber–White 三明治协方差** $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\dagger) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1})$。

<!--en:411ad2b6-->
::: {.slide title="小样本病态与 MAP 估计"}

<!--en:ce677c5b-->
[作为正则化项的先验]{.kicker}

<!--en:25920106-->
- **MLE 的零计数坍塌**：在 $3$ 次正面（$\mathrm{HHH}$）上，$\hat{\theta}_{\mathrm{MLE}} = 3/3 = 1$，给未来首次出现的反面赋予无穷大 NLL（$-\log 0 = \infty$）。

<!--en:772c6878-->
- **MAP 正则化**：$\mathrm{Beta}(2,2)$ 先验加入 $1$ 次虚拟正面和 $1$ 次虚拟反面，把 $\hat{\theta}_{\mathrm{MAP}}$ 拉回 $4/5 = 0.80$（未来反面仅代价 $1.61$ 奈特）。

<!--en:d94b19cb-->
::: {.slide title="高斯先验与 Laplace 先验导出 L2 与 L1 惩罚"}

<!--en:0be53040-->
[权重衰减与稀疏性]{.kicker}

<!--en:083e7f88-->
- **高斯先验 $\to$ $L_2$ 权重衰减**：各向同性先验 $\theta_j \sim \mathcal{N}(0, \tau^2)$ 贡献 $-\log p(\boldsymbol{\theta}) = \frac{1}{2\tau^2}\|\boldsymbol{\theta}\|_2^2 + \mathrm{const}$。结合高斯目标噪声 $\mathcal{N}(\hat{y}_i, \sigma^2)$ 并乘以 $\sigma^2 / n$：
  $$\frac{1}{n}\sum_{i=1}^n \frac{1}{2}(y_i - \hat{y}_i)^2 + \frac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2, \quad \lambda = \frac{\sigma^2}{n\tau^2}$$

<!--en:3fd7ff2f-->
- **Laplace 先验 $\to$ $L_1$ 稀疏性**：$p(\boldsymbol{\theta}) \propto e^{-\|\boldsymbol{\theta}\|_1 / s}$ 贡献 $\frac{1}{s}\|\boldsymbol{\theta}\|_1$，其在 $0$ 处的尖折促使小权重精确归零。

<!--en:ed0b06e8-->
- **渐近淡出**：当 $n \to \infty$ 或 $\tau \to \infty$ 时，$\lambda \to 0$，MAP 收敛回 MLE。

<!--en:d960c3de-->
::: {.slide title="Beta 先验、伪计数与重参数化"}

<!--en:3f4ee11a-->
[共轭先验与等变性]{.kicker}

<!--en:d4ff8d2c-->
将硬币似然 $\theta^{n_H}(1-\theta)^{n_T}$ 乘以共轭 $\mathrm{Beta}(a,b)$ 先验 $\propto \theta^{a-1}(1-\theta)^{b-1}$，得 $\mathrm{Beta}(n_H + a,\, n_T + b)$ 后验 $\propto \theta^{n_H+a-1}(1-\theta)^{n_T+b-1}$：

<!--en:4ea2cc29-->
- **加一平滑是后验均值**：在平坦先验 $\mathrm{Beta}(1,1)$ 下，后验均值是 Laplace 继承法则 $\frac{n_H+1}{n+2}$，而平坦先验的 MAP 估计只是原始 MLE $\frac{n_H}{n}$（需要 $\mathrm{Beta}(2,2)$ 才能让 MAP 等于 $\frac{n_H+1}{n+2}$）。

<!--en:51a8ff31-->
- **MAP 在重参数化下不具不变性**：在变量替换 $\eta = g(\theta)$ 下，后验密度会乘上 Jacobian 因子 $\lvert d\theta / d\eta\rvert$。$\theta$ 上的平坦 $\mathrm{Beta}(1,1)$ 先验在对数几率 $\eta = \log\frac{\theta}{1-\theta}$ 中变成 logistic 密度 $e^{-\eta}/(1+e^{-\eta})^2$，把 $9/13$ 的 MAP 估计移至 $10/15 = 2/3$。

<!--en:422904c8-->
- **MLE 具有等变性**：因为似然不含 Jacobian 因子，$g(\theta)$ 的 MLE 永远等于 $g(\hat{\theta}_{\mathrm{MLE}})$。

<!--en:219d94cd-->
::: {.slide title="概念检验：最大似然、Fisher 信息与 MAP"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:a02997fc-->
1. **由 Fisher 曲率估算样本量**：一枚硬币在 $13$ 次抛掷中出现 $9$ 次正面（$\hat{\theta} \approx 0.69$）。需要多少次抛掷才能把 $95\%$ 置信区间 $\hat{\theta} \pm 1.96/\sqrt{nI(\hat{\theta})}$ 的半宽缩至 $\pm 0.05$？

<!--en:4bfd5378-->
2. **$\mathrm{HHH}$ 后的三种估计**：$3$ 次抛掷中出现 $3$ 次正面时，MLE、$\mathrm{Beta}(2,2)$ 下的 MAP 估计，以及 $\mathrm{Beta}(1,1)$ 下的后验均值各是多少？

<!--en:8cc4f300-->
3. **失配的 Fisher 信息**：假设我们用 Poisson 模型（$\operatorname{Var}(X) = \lambda$）去拟合真实均值为 $m = 4$、方差为 $m + m^2/\alpha = 12$（$\alpha = 2$）的过度离散计数。$(nI)^{-1}$ 将 $\operatorname{Var}(\hat{\lambda}_{\mathrm{MLE}})$ 低估了多少倍？

<!--en:557b98b6-->
**解答**：

<!--en:a0a2d9b2-->
1. 令 $1.96\sqrt{0.69(0.31)/n} = 0.05$ 得 $n = \frac{1.96^2 \cdot 0.2139}{0.05^2} \approx 329$ 次抛掷——把误差棒缩小 $5\times$ 大约需要 $25\times$ 数据。

<!--en:e6e2f15a-->
2. $\hat{\theta}_{\mathrm{MLE}} = 1$；$\hat{\theta}_{\mathrm{MAP}} = \frac{3+2-1}{3+2+2-2} = \frac{4}{5}$；$\mathbb{E}[\theta \mid X] = \frac{3+1}{3+1+1} = \frac{4}{5}$（Laplace 继承法则）。

<!--en:d96ad901-->
3. Poisson MLE 为 $\bar{X}$，真实方差为 $12/n$，而 Poisson Fisher 信息 $I = 1/\lambda$ 预测 $4/n$——将真实方差低估了 $1 + m/\alpha = 3$ 倍（可由三明治方差 $B/A^2$ 修正）。

<!--en:1d771dd2-->
::: {.slide title="小结：最大似然、Fisher 信息与 MAP"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:f932efc8-->
| 概念 | 数学形式 | 统计学与深度学习作用 |

<!--en:a9205731-->
| **负对数似然** | $\ell(\boldsymbol{\theta}) = -\sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta})$ | 防止下溢；把乘积转为可加小批量损失 |

<!--en:9993fdb3-->
| **熵–KL 分解** | $\frac{1}{n}\ell(\boldsymbol{\theta}) = H(\hat{p}_{\mathrm{data}}) + D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}})$ | MLE 在数据熵下限之上最小化前向 KL 散度 |

<!--en:94f674c7-->
| **噪声 $\to$ 训练损失** | $\mathcal{N}(\hat{y}, \sigma^2) \to \mathrm{MSE}$；$\mathrm{Laplace}(\hat{y}, s) \to \mathrm{MAE}$ | 损失函数的选择编码了对目标残差尾部的假设 |

<!--en:700ebf4b-->
| **得分与 Fisher 信息** | $I(\boldsymbol{\theta}) = \operatorname{Var}[s] = -\mathbb{E}[\nabla^2 \log p(x \mid \boldsymbol{\theta})]$ | 将梯度波动与损失碗的期望曲率联系起来 |

<!--en:dc4aaa96-->
| **渐近正态性与 CRLB** | $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star) \xrightarrow{d} \mathcal{N}\bigl(\mathbf{0}, I(\boldsymbol{\theta}^\star)^{-1}\bigr)$ | MLE 在 $n \to \infty$ 时达到 Cramér–Rao 方差下界 |

<!--en:21953d12-->
| **MAP 估计** | $\operatorname{argmin}_{\boldsymbol{\theta}} [\ell(\boldsymbol{\theta}) - \log p(\boldsymbol{\theta})]$ | 高斯先验导出 $L_2$ 权重衰减（$\lambda = \frac{\sigma^2}{n\tau^2}$）；Beta 加入伪计数 |
