<!--en:347eb5bd-->
# 概率分布

<!--en:9c57a222-->
在 :numref:`sec_mdl-random_variables` 与 :numref:`sec_mdl-joint-distributions` 中，我们为随机量建立了一套通用语言：概率质量函数、概率密度、期望与方差。深度学习中的每一个预测模型都在说这门语言，无论它是否明言。二分类器输出单个数值，即标签为 1 的概率；语言模型为词表中的每个词元输出一个概率，且总和为一；回归网络预测一个实数，并通过最小化平方误差来训练。在每种情形下，模型都隐含地为标签选定了一种概率分布，而这一选择恰好锁定了它所最小化的损失函数。这些分布都是谁，它们从何而来，又该如何计算它们的均值与方差？

<!--en:24211856-->
令人惊讶的是，单次抛硬币几乎就能带我们走完整个答案。假设一枚硬币在 13 次抛掷中出现 9 次正面。如果硬币是均匀的，这一结果有多罕见？回答这个问题需要重复抛掷中正面次数的分布，而它恰好与决定分类器在测试集上答对多少样本的分布完全相同。我们很快就会看到，出现 9 次正面的概率约为 9%。

<!--en:c4e90364-->
本节的核心思想是：寥寥几种基本分布全都生长自那一次抛硬币。在固定次数抛掷中数正面次数，得到二项分布；取极多次各自极少出现正面的抛掷，引出 Poisson 分布，而等待下一次罕见事件的时间给出指数分布；把许多普通抛掷加起来再重新缩放，就得到高斯分布。正因为每种分布都由更简单的构件搭成，它的均值和方差都直接出自其构造，每一次只需一段简短而富有启发的推导。

<!--en:2ce2354e-->
选对分布绝不仅仅是记号问题。例如，一个方差过小的计数模型会让据此算出的每根误差棒都虚窄得具有欺骗性。本节有三个结论的影响远远超出本节本身：Poisson 极限及其等待时间、中心极限定理，以及高斯向量的条件化公式。相比之下，离散均匀分布、Gamma 分布与 Laplace 分布可在初读时略读。

<!--en:da4f12a7-->
:numref:`fig_mdl-prob-family-tree` 勾勒了本节将要学习的各种分布如何彼此构造而来。

<!--en:3f030837-->
![本节中的每一种分布都生长自单次抛硬币。实线箭头构造新分布（通过求和、等待时间、随机符号、坐标向量或等概率），虚线箭头则在试验次数或点数增大时取极限。Poisson 分布与指数分布刻画的是同一条事件流，前者按时间窗计数，后者度量到达间隔。](../img/mdl-prob-family-tree.svg)

<!--en:3ff3f687-->
## 离散分布

<!--en:c3ea68ea-->
离散随机变量在可数集合（例如 $\{0,1\}$ 或 $\{0,1,2,\dots\}$）中取值。它的分布由满足 $\sum_k P(X=k)=1$ 的概率质量函数（PMF）$P(X=k)\ge0$ 指定。其均值为 $\mathbb{E}[X]=\sum_k k\,P(X=k)$，方差为 $\textrm{Var}(X)=\mathbb{E}[X^2]-\mathbb{E}[X]^2$。:numref:`fig_mdl-prob-discrete-pmfs` 预览了本部分将遇到的离散分布，并以我们的贯穿算例呈现。

<!--en:9b48a888-->
![贯穿算例上的四种概率质量函数。Bernoulli$(9/13)$：与观测到的正面频率相匹配的硬币单次抛掷。Binomial$(13,\frac{1}{2})$：13 次均匀抛掷中的正面次数，橙色竖线高亮标出 $P(X=9)=715/8192\approx0.087$。Poisson$(4)$：平均速率为每分钟四次的服务器请求数。由 logit $(2, 1, 0.1, -1)$ 产生的四分类类别分布，并与均匀概率 $1/4$ 对比。二项分布与 Poisson 分布在均值附近（$6.5$ 与 $4$）达到峰值并共用同一纵轴尺度；结果数较少的两幅图共用另一纵轴尺度。](../img/mdl-prob-discrete-pmfs.svg)

<!--en:0c1a3cab-->
### Bernoulli 分布

<!--en:ed5d7b19-->
最简单的随机量只有两种结果：硬币落地为正面或反面，用户点击或忽略广告，分类器答对或答错一个样本。单个数字就能完整描述这一试验：我们标记为 $1$ 的结果出现的概率 $p$。

<!--en:c658080b-->
*Bernoulli* 随机变量 $X\sim\mathrm{Bernoulli}(p)$ 以概率 $p$ 取值 $1$，以概率 $1-p$ 取值 $0$，其中 $0\le p\le1$。两种情形可以优雅地合并为单一公式：

<!--en:7ae0cbce-->
这里的指数起开关作用：当 $x=1$ 时公式退化为 $p$，当 $x=0$ 时退化为 $1-p$。

<!--en:26c8eb14-->
各阶矩极易计算（如 :numref:`sec_prob` 所示）。均值就是 $\mathbb{E}[X]=1\cdot p + 0\cdot(1-p)=p$。由于 $X$ 只取 $0$ 和 $1$，有 $X^2=X$，因此 $\mathbb{E}[X^2]=p$。于是方差为 $\textrm{Var}(X)=p-p^2=p(1-p)$，即两种结果概率之积。当结果确定时（$p=0$ 或 $p=1$）方差为零，而在均匀硬币（$p=\tfrac12$）处达到最大值 $\tfrac14$。

<!--en:ea17f015-->
在深度学习中，二分类器输出对标签 $y$ 等于 $1$ 的概率估计 $\hat p$。由 :eqref:`eq_mdl-bernoulli_pmf`，它赋予观测标签的负对数概率为 $-\log P(y)=-y\log\hat p-(1-y)\log(1-\hat p)$，这正是*二元交叉熵*损失。因此，用二元交叉熵训练分类器等价于为每个标签拟合一个 Bernoulli 分布。

<!--en:4ae3db6c-->
后文会出现两枚不同的硬币，值得把它们区分清楚。开篇问题问的是均匀硬币 $p=\tfrac12$；相比之下，与我们观测数据相匹配的硬币具有 $p=9/13\approx0.69$，单次抛掷的方差为 $\tfrac{9}{13}\cdot\tfrac{4}{13}\approx0.21$。

<!--en:1a7a39c2-->
### 二项分布

<!--en:203c61d6-->
回到开篇谜题，我们想知道 13 次均匀抛掷中正面次数的分布，尤其是恰好看到 9 次正面的可能性有多大。

<!--en:328d2b8d-->
先从最简单的非平凡情形——两次抛掷——入手。四种可能结果为 TT、HT、TH 与 HH，给出

<!--en:deeb9016-->
$P(X=1)$ 中的因子 $2$ 统计了“一正一反”的两种排列方式，由二项式展开，三个概率之和为 $(p+1-p)^2=1$。

<!--en:6f945cdb-->
一般而言，$n$ 次抛掷中的正面次数是 $n$ 个示性变量（每次抛掷一个）之和。如果抛掷 $X_1,\dots,X_n$ 相互独立且各自服从同一 $p$ 的 $\mathrm{Bernoulli}(p)$，它们的和就服从*二项分布*：

<!--en:cf7207ee-->
从 $n$ 次抛掷中选出哪 $k$ 次出现正面共有 $\binom nk$ 种方式，由独立性，每种具体排列的概率均为 $p^k(1-p)^{n-k}$。将排列数乘以单种排列的概率，即得二项 PMF：

<!--en:f6b93e74-->
当 $n=2$ 时，上式还原了前面的三个概率。对于我们的均匀硬币，13 次抛掷出现 9 次正面共有 $\binom{13}{9}=715$ 种不同排列，每种概率均为 $2^{-13}=1/8192$，因此

<!--en:4b907eb7-->
出现 9 次*或更多*正面的概率为 $(715+286+78+13+1)/8192$，等于 $1093/8192\approx0.133$。$13.3\%$ 的尾部概率是否足以让人怀疑硬币不均匀，这是一个统计学问题，我们暂且搁置。

<!--en:c6670502-->
**均值与方差**。直接从 PMF 计算 $\sum_k k\,P(X=k)$ 会十分繁琐。相反，求和表示 :eqref:`eq_mdl-binomial_sum` 一行就能给出两个矩。因为期望对任意一组随机变量（无论是否独立）都具有线性性，

<!--en:fac42b00-->
至于方差，回想 :numref:`sec_mdl-joint-distributions` 中独立变量协方差为零，因此*独立*变量之和的方差等于各自方差之和：

<!--en:13817f08-->
于是 $n$ 次独立抛掷的均值是单次抛掷的 $n$ 倍，方差也是单次抛掷的 $n$ 倍。对 13 次均匀抛掷，均值为 $6.5$，方差为 $3.25$，标准差为 $\sqrt{3.25}\approx1.80$。看到 9 次正面意味着我们位于均值上方 $(9-6.5)/1.80\approx1.4$ 个标准差处。

<!--en:ecfa16d2-->
注意这两个矩公式依赖的前提并不相同，这一区别很容易被忽略。均值 $np$ 即使在各次抛掷相互依赖时依然成立，且若第 $i$ 次抛掷有各自的概率 $p_i$，均值只是变成 $\sum_i p_i$。而方差公式却关键地依赖独立性。如果这 13 次“抛掷”实际上是把一次均匀抛掷复制了 13 份，$X$ 就只会取 $0$ 或 $13$，其方差将为 $13^2\cdot\tfrac14=42.25$，比 $np(1-p)$ 大了十三倍。

<!--en:69f88e04-->
**相邻比值**。直接按 :eqref:`eq_mdl-binomial_pmf` 求值会涉及阶乘，当 $n$ 较大时很快就会溢出。好在通过考察相邻概率的比值，所有阶乘都会消去，从而无需任何阶乘就能算出完整 PMF：

<!--en:c71fa8df-->
这一比值有直接的组合意义。从一组 $k$ 次正面出发，可以从剩余 $n-k$ 次反面中任选一次翻成正面；由此得到的每组 $k+1$ 次正面都会被到达 $k+1$ 次，而因子 $p/(1-p)$ 则把一次反面的概率换成了正面的概率。从 $P(X=0)=(1-p)^n$ 出发反复乘以该比值，即可生成整个 PMF。此外，当 $k+1<(n+1)p$ 时比值大于 $1$，此后小于 $1$，证明二项 PMF 平滑上升到均值附近的单一峰值后再回落。

<!--en:f6012660-->
这一递推只需三行 Python。我们把它封装成可复用函数，因为下文还会把 Poisson 极限和高斯钟形曲线都拿来与它对比。

<!--en:96648dab-->
不出所料，比值递推精确复现了 $715/8192\approx0.0873$ 以及尾部概率 $0.1334$。

<!--en:151ade6a-->
### Poisson 分布

<!--en:86ed125c-->
现实中许多计数并没有天然的上限 $n$。假设一台网络服务器平均每分钟收到 $\lambda=4$ 个请求，对可能到达的请求总数并无固定上限。一整分钟完全寂静无声，或突然涌入 10 个以上请求的概率有多大？

<!--en:aea28694-->
为了与抛硬币工具箱衔接，不妨把一分钟切分成 $n$ 个极短的子区间。模型做两条简化假设：每个子区间都短到不会有两个请求同时落入同一切片，且各切片相当于到达概率均为 $4/n$ 的独立试验。在这些假设下，一分钟内的总请求数服从 $\mathrm{Binomial}(n,4/n)$。对每个 $n$，其均值恒为 $n\cdot\tfrac4n=4$，方差 $4(1-\tfrac4n)$ 稳步逼近 $4$。寂静一分钟的概率为 $(1-\tfrac4n)^n$，在 $n=20$ 时为 $0.0115$，$n=100$ 时为 $0.0169$，$n=1000$ 时为 $0.0182$，收敛到 $e^{-4}\approx0.0183$。切片越细，概率越趋于稳定，指向一个简洁的极限分布。

<!--en:74adbe0e-->
**极限推导**。固定计数 $k$，考察 $n\to\infty$ 时的 $\mathrm{Binomial}(n,\lambda/n)$。改写二项 PMF 可露出四个因子，其中三个有初等极限：

<!--en:2231b7a7-->
第一个因子是 $k$ 个各自趋于 $1$ 的分式之积；第三个是定义指数函数的经典极限 $(1-\lambda/n)^n\to e^{-\lambda}$；最后一个因 $k$ 固定而趋于 $1$。只要成功概率序列 $p_n$ 满足 $np_n\to\lambda$，由于 $(1-p_n)^n\to e^{-\lambda}$ 依然成立，同样论证完全适用。这一结果称为*罕见事件定律*，留存的因子给出速率为 $\lambda>0$ 的 *Poisson* PMF：

<!--en:c042841d-->
记作 $X\sim\mathrm{Poisson}(\lambda)$。每当一个计数源于大量彼此独立、各自极不可能发生、但期望总数固定为 $\lambda$ 的机会时，Poisson 分布就会出现。由 Taylor 级数 $\sum_{k\ge0}\lambda^k/k!=e^{\lambda}$，其概率之和立刻等于一。

<!--en:6e361b0a-->
**均值与方差**。两个矩都可以直接从 PMF 读出。在 $\mathbb{E}[X]$ 的求和中，$k=0$ 项为零，因子 $k$ 与 $k!$ 约去，再令指标平移 $j=k-1$ 便剩下 Poisson 变量的总概率：

<!--en:41a10812-->
对 $k(k-1)$ 施以完全相同的技巧得 $\mathbb{E}[X(X-1)]=\lambda^2$，由此立即得方差：

<!--en:fb21a712-->
Poisson 分布的标志性特征是均值等于方差。对我们的网络服务器，$P(X=0)=e^{-4}\approx0.018$，$P(X=4)=\tfrac{4^4}{4!}e^{-4}\approx0.195$，$P(X\ge10)\approx0.008$：大约每小时出现一次寂静分钟，大约每两小时出现一次十个以上请求的突发。均值等于方差也是一把锋利的诊断标尺。如果观测多分钟请求数所得的方差是均值的数倍，说明至少有一条建模假设已经破裂（也许流量在一小时内有起伏，或者请求会触发级联后续请求），此时 Poisson 模型给出的误差棒将危险地偏窄。标准补救办法是让 Poisson 速率本身也成为随机变量，练习 :exref:`ex_mdl-distributions-gamma-poisson-mixture` 将探讨这一做法。

<!--en:4798a581-->
**Poisson 过程**。把上述切片图像以单位时间速率 $\lambda$ 铺展到整条时间轴上，就得到连续时间中事件到达的模型。任意长度为 $t$ 的时间窗包含 $nt$ 个切片，因此其事件数服从 $\mathrm{Binomial}(nt,\lambda/n)$，极限为 $\mathrm{Poisson}(\lambda t)$。互不重叠的时间窗取自不相交的切片，因而它们的计数相互独立。这条连续时间事件流就是速率为 $\lambda$ 的 *Poisson 过程*。在下一部分我们会看到，其相邻事件之间的等待时间服从指数分布。

<!--en:c30b6d84-->
与二项分布一样，Poisson PMF 也满足简单的相邻比值 $P(X=k+1)/P(X=k)=\lambda/(k+1)$。下面我们用它计算服务器概率，并与 $100{,}000$ 分钟的模拟结果核对各阶矩。

<!--en:17082123-->
模拟计数的均值与方差果然都落在 $4$ 附近。

<!--en:a2115e8a-->
**二项到 Poisson 的极限**。$\mathrm{Binomial}(n,4/n)$ 收敛到 $\mathrm{Poisson}(4)$ 有多快？我们叠加两者的 PMF，并用*总变差距离* $\tfrac12\sum_k|P_{\mathrm{Bin}}(k)-P_{\mathrm{Poi}}(k)|$ 度量差异——它等于两个分布赋予任意事件的最大概率之差。

<!--en:05ec967c-->
在 $n=5$ 时，二项分布无法超过五个请求，且峰值明显过高。到了 $n=100$，两条 PMF 在视觉上已难以分辨。总变差距离从 $n=20$ 时的 $0.056$ 降至 $n=100$ 时的 $0.010$，再到 $n=1000$ 时的 $0.001$，大致按 $1/n$ 比例缩小。

<!--en:eac65fb9-->
### 类别分布与多项分布

<!--en:9d7d123a-->
$K$ 类分类器或从词表中预测下一个词元的语言模型，需要在超过两种结果之间做选择。类别分布无非是一枚 $K$ 面硬币。

<!--en:b7e518eb-->
*类别*随机变量在 $\{1,\dots,K\}$ 中取值，其概率由满足 $p_k\ge0$ 与 $\sum_k p_k=1$ 的向量 $\mathbf p=(p_1,\dots,p_K)$ 指定：

<!--en:d36501a7-->
当 $K=2$ 时，它退化为 Bernoulli 分布。在神经网络中，我们很少直接预测概率；相反，网络输出称为 *logit* 的无约束实数得分 $z_1,\dots,z_K$，再通过 *softmax* 函数将其转化为类别分布：

<!--en:4eca3589-->
取指数保证每个分量严格为正，除以总和保证各项之和为一。例如，logit $\mathbf z=(2,1,0.1,-1)$ 给出 $\mathbf p\approx(0.638,0.235,0.095,0.032)$。将真实类别写成独热向量 $\mathbf y$，模型赋予观测标签的负对数概率为 $-\log p_y=-\sum_k y_k\log p_k$，正是 :numref:`subsec_softmax-regression-loss-func` 中的 *softmax 交叉熵*损失。正如二元交叉熵拟合 Bernoulli 分布一样，softmax 交叉熵为每个标签拟合一个类别分布。

<!--en:ce7e4082-->
**离散均匀分布**。最简单的类别分布赋予每个结果相同的概率。在 $\{1,\dots,n\}$ 上取 $p_k=1/n$，即为*离散均匀分布* $\mathrm{Unif}\{1,\dots,n\}$：一枚均匀骰子，或均匀随机抽取的索引。由标准求和公式 $\sum_{i=1}^n i=\tfrac{n(n+1)}2$ 与 $\sum_{i=1}^n i^2=\tfrac{n(n+1)(2n+1)}6$，可得其均值与方差：

<!--en:bbd3a0a9-->
均值恰好落在中点，而方差按 $n^2$ 增长，因为取值横跨长度为 $n-1$ 的范围。对均匀六面骰子，均值为 $3.5$，方差为 $35/12\approx2.92$。

<!--en:cbd92dc5-->
**多项分布**。正如重复 $n$ 次 Bernoulli 试验得到二项分布，从类别分布独立抽取 $n$ 个样本并统计各类别出现的次数，便得到*多项分布*。满足 $\sum_k x_k=n$ 的计数向量 $\mathbf x=(x_1,\dots,x_K)$ 的 PMF 为

<!--en:c66d664d-->
与二项分布相同，开头的多项式系数统计了产生计数 $\mathbf x$ 的 $n$ 次抽样的排列数，后面的连乘给出单种排列的概率。当 $K=2$ 时，该系数退化为 $\binom{n}{x_1}$，还原二项分布（$13!/(9!\,4!)=715$）。单独考察任意一个类别 $k$，每次抽样要么落入类别 $k$ 要么不落入，因此 $x_k\sim\mathrm{Binomial}(n,p_k)$，均值 $\mathbb{E}[x_k]=np_k$，方差 $\textrm{Var}(x_k)=np_k(1-p_k)$。联合考察所有类别时，计数向量的均值为 $n\mathbf p$，协方差矩阵为 $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$（练习 :exref:`ex_mdl-distributions-multinomial-covariance` 给出推导）。注意所有非对角元素均为负：因为总抽样次数 $n$ 固定，某个类别的计数增多必然以其他类别减少为代价。当 $n=1$ 时，计数向量就是单次类别抽样的独热编码。

<!--en:f155a755-->
下面为示例 logit 计算 softmax 概率，并从所得类别分布中抽取 $10{,}000$ 个样本来检验经验频率。

<!--en:e54bf8b7-->
经验频率与 $\mathbf p$ 的偏差在一个百分点以内。

<!--en:3369f693-->
## 连续分布

<!--en:6b46beb6-->
连续随机变量由满足 $\int p(x)\,dx=1$ 的概率密度函数 $p(x)\ge0$ 刻画。概率是密度曲线下的面积，期望和方差是积分，如 :numref:`sec_mdl-random_variables` 所述。我们从指数分布开始，因为 Poisson 过程已经将它送到了我们手里。

<!--en:339bd65f-->
### 指数分布

<!--en:bddaf459-->
回到我们的网络服务器。Poisson 分布告诉我们一分钟内到达多少请求；而配置超时阈值的工程师会对同一条流量提出一个紧密相关的问题：还要等多久才会收到下一个请求？

<!--en:141a480d-->
奇妙的是，两个问题共享同一个答案。等待下一个请求超过一分钟，与那一分钟内观测到零个请求完全是同一个事件，因此 $P(\text{wait}>1)=P(N=0)=e^{-4}\approx0.018$，正是我们刚刚算过的 Poisson 概率。:numref:`fig_mdl-prob-poisson-timeline` 展示了这两种分布如何从不同角度刻画同一条事件流。

<!--en:d04011d2-->
![以平均每分钟四次的速率到达的一条请求流，从两种视角观察。(a) 三分钟内的事件时刻：三个单位时间窗分别包含 $N = 4$、$2$、$5$ 个请求，而 $T_1$、$T_2$、$T_3$ 为前三个等待时间。(b) 一分钟内的请求数服从 Poisson$(4)$，寂静一分钟的概率为 $e^{-4}\approx0.018$。(c) 等待超过 $t$ 分钟的概率为 $e^{-4t}$，在对数坐标轴上是一条直线；等待超过一分钟与看到寂静一分钟是同一事件。](../img/mdl-prob-poisson-timeline.svg)

<!--en:7944805a-->
完全相同的推理适用于任意时长 $t\ge0$。在速率为 $\lambda$ 的 Poisson 过程中，从时刻 $0$ 到第一个事件到达的等待时间 $T$ 超过 $t$，当且仅当区间 $[0,t]$ 内包含零个事件。由于 $[0,t]$ 内的计数服从 $\mathrm{Poisson}(\lambda t)$，于是有

<!--en:8d6f9c1f-->
因此 CDF 为 $F(t)=1-e^{-\lambda t}$，对其求导即得速率为 $\lambda>0$ 的*指数分布*密度：

<!--en:38bd3834-->
换言之，该密度衡量的就是空窗口概率衰减的速率。由于任意事件到达之后 Poisson 过程的后续切片都是全新的独立试验，每次事件之后的等待时间都服从相同分布：相邻到达之间的间隔是相互独立的 $\mathrm{Exp}(\lambda)$ 随机变量。

<!--en:7aca24db-->
**均值与方差**。两次简单的分部积分即可得出各阶矩。利用 $\int_0^\infty u\,e^{-u}\,du=[-ue^{-u}]_0^\infty+\int_0^\infty e^{-u}\,du=1$ 与 $\int_0^\infty u^2e^{-u}\,du=[-u^2e^{-u}]_0^\infty+2\int_0^\infty u\,e^{-u}\,du=2$，作代换 $u=\lambda t$ 得

<!--en:633c9d9a-->
正如直觉所料，到达速率越高，等待时间越短。在每分钟四次请求的速率下，平均等待时间为 $\tfrac14$ 分钟，即 15 秒。中位数 $m$ 满足 $F(m)=\tfrac12$，解得 $m=\log2/\lambda\approx10.4$ 秒：尽管均值是 15 秒，却有一半的等待短于约 10 秒。因为密度在 $t=0$ 处达到峰值并拖着一条长长的右尾，均值被拉得远高于中位数。

<!--en:d12c6d2a-->
**无记忆性**。假设你已经苦等了 $s$ 分钟仍未见请求到来。那么你至少还要再等 $t$ 分钟的概率是多少？

<!--en:aa7da7dc-->
已经等待的时间丝毫不透露剩余等待时间的任何信息。在 $(0,\infty)$ 上的所有连续分布中，指数分布是唯一具有这种*无记忆*性质的分布，练习 :exref:`ex_mdl-distributions-memoryless-converse` 将给出证明。无记忆性也划定了该模型的适用边界：灯丝随使用不断老化的灯泡用得越久，在下一小时烧断的可能性越高，因此它的寿命不服从指数分布。

<!--en:fe468cfb-->
**Gamma 分布**。如果我们问第 $k$ 个请求到达所需的时间 $T_k$ 呢？因为 $T_k$ 是 $k$ 个独立指数等待时间之和，期望的线性性与独立性立刻给出其均值 $k/\lambda$ 与方差 $k/\lambda^2$。它的密度同样直接出自 Poisson 过程：第 $k$ 次到达发生在时刻 $t$ 之后，当且仅当 $[0,t]$ 内至多发生 $k-1$ 次事件，因此

<!--en:f9766818-->
对第 $j$ 项关于 $t$ 求导，乘积法则给出 $-\lambda e^{-\lambda t}\frac{(\lambda t)^j}{j!}+\lambda e^{-\lambda t}\frac{(\lambda t)^{j-1}}{(j-1)!}$。注意后半部分恰好抵消前一项的前半部分。整个求和发生裂项相消，只剩下最后一项（$j=k-1$）的前半部分：

<!--en:0826f835-->
当 $k=1$ 时，上式还原指数密度。为了把这一分布族推广到非整数 $k$，我们用 $z>0$ 上的 *Gamma 函数* $\Gamma(z)=\int_0^\infty u^{z-1}e^{-u}\,du$ 取代 $(k-1)!$。分部积分表明 $\Gamma(z+1)=z\,\Gamma(z)$，又因为 $\Gamma(1)=1$，对任意非负整数 $n$ 都有 $\Gamma(n+1)=n!$。这就定义了形状参数为 $\alpha>0$、速率参数为 $\beta>0$ 的 *Gamma 分布*：

<!--en:e67e4696-->
作代换 $u=\beta t$ 可将 $p(t)$ 的积分化为 $\Gamma(\alpha)/\Gamma(\alpha)=1$，同一代换给出 $\mathbb{E}[T]=\Gamma(\alpha+1)/(\beta\,\Gamma(\alpha))=\alpha/\beta$ 与 $\textrm{Var}(T)=\alpha/\beta^2$。当 $\alpha=k$、$\beta=\lambda$ 时，它们与第 $k$ 次等待时间的矩完全吻合。对我们的网络服务器，第 4 个请求平均在 $1$ 分钟后到达、标准差为 $0.5$ 分钟，且 $P(T_4>1)=P(N(1)\le3)\approx0.43$：尽管平均值是四个请求，仍有 43% 的分钟内到达的请求少于四个。

<!--en:03edf881-->
**采样**。回想 :numref:`sec_mdl-random_variables` 中的逆变换法：对任意具有可逆 CDF $F$ 的连续分布，只需计算 $X=F^{-1}(U)$ 即可将均匀抽样 $U$ 转化为目标分布的样本。对指数分布，$F^{-1}(q)=-\log(1-q)/\lambda$，因此 $T=-\log(1-U)/\lambda$。虽然 $1-U$ 与 $U$ 同分布，但在实践中写成 $1-U$ 至关重要：随机数生成器返回 $[0,1)$ 中的值，可能出现 $U=0$，导致 $-\log U$ 溢出为无穷大。

<!--en:e6984394-->
如果 Poisson 过程与指数分布之间的联系天衣无缝，我们应当能反向运行这一构造：生成独立的指数间隔，累加为到达时刻，并还原出每分钟的 Poisson 计数。下面以速率 $4$ 生成 $60{,}000$ 个间隔并检验前 $10{,}000$ 分钟。

<!--en:996cf679-->
模拟计数的均值与方差确实都接近 $4$。寂静分钟的比例与超过一分钟的等待比例都紧贴 $e^{-4}$，而请求数至多为三个的分钟比例也吻合 Gamma 预测 $P(T_4>1)\approx0.43$。生成指数间隔确实重现了 Poisson 计数。

<!--en:e561bed1-->
### 均匀分布

<!--en:6293004f-->
本节中的每一个采样器都始于同一种原材料：在 $[0,1)$ 上均匀随机抽取的一个数。将该分布推广到任意有限区间，就是连续均匀分布。

<!--en:33e14e21-->
区间 $[a,b]$（$a<b$）上的*均匀分布* $U(a,b)$ 具有常值密度，其高度由积分为一的条件唯一确定：

<!--en:caa618a5-->
长度相等的每个子区间获得相同的概率，即子区间长度除以 $b-a$。两个矩都可直接积分求出。求方差时，把区间平移到中点对称的 $-c$ 与 $c$ 之间（其中 $c=\tfrac{b-a}2$）会更简洁：

<!--en:c84e2989-->
特别地，$U(0,1)$ 的均值为 $\tfrac12$、方差为 $\tfrac1{12}$，而 $U(-\sqrt3,\sqrt3)$ 的方差为 $(2\sqrt3)^2/12=1$。注意这一公式正是离散均匀分布的连续极限：间距为 $h$ 的 $n$ 个等可能点方差为 $h^2(n^2-1)/12$，当这些点以 $nh=b-a$ 填满 $[a,b]$ 时，方差收敛到 $(b-a)^2/12$。通过逆变换，$U(0,1)$ 可以重塑为任意连续分布，正如我们刚刚对指数分布所做的那样。从形状上看，均匀分布密度平坦、边缘锐利、毫无尾部，看起来与高斯分布截然不同——这使它成为下文观察中心极限定理将均匀变量之和塑造成钟形曲线的理想试金石。

<!--en:a7504b76-->
### 高斯分布

<!--en:3cc7b822-->
我们的相邻比值能把任意二项概率算到极高精度，却没有告诉我们分布整体长什么样。它在峰值附近的形状是否存在简洁的闭式表达式？令人赞叹的是，不仅存在，而且其中只出现硬币的均值与方差。这就引出了概率论与机器学习中最重要的分布。

<!--en:9cbe033c-->
**均值附近的对数比值**。记 $q=1-p$，用计数距均值的偏移 $x$ 来度量位置，即 $k=np+x$。代入二项分布的相邻比值得

<!--en:ccc7fa91-->
当 $x$ 处于标准差 $\sqrt{npq}$ 量级且 $n$ 较大时，$x/(nq)$ 与 $(x+1)/(np)$ 都很小。取对数并应用线性近似 $\log(1+\epsilon)\approx\epsilon$，得

<!--en:573db108-->
其中利用 $\frac1{nq}+\frac1{np}=\frac{p+q}{npq}=\frac{1}{npq}$ 合并了分式。在主阶上，从 $\log P(X=k)$ 到 $\log P(X=k+1)$ 的每一步增量都随距均值的距离 $x$ 线性变化，斜率为 $-1/(npq)$。什么样的函数每步增量呈线性变化？抛物线。事实上，每前进一步时，抛物线 $-x^2/(2npq)$ 的变化量为

<!--en:1dcb8fb5-->
当 $x$ 增加 $1$ 时，这与 $\log P$ 的步进增量完全吻合，至多相差一个微小常数 $(p-q)/(2npq)$——对均匀硬币该常数为零，一般情形下在峰值附近 $\sqrt{npq}$ 步内也仅累积到 $O(1/\sqrt n)$。由此得出

<!--en:5c45b19f-->
其中 $C$ 为常数，对均值附近若干标准差内的每个计数 $k=np+x$ 均成立，无论 $np$ 是否为整数（在 13 次抛掷中 $np=6.5$）。两边取指数可见，二项分布在峰值附近呈钟形曲线 $e^{C}e^{-x^2/(2npq)}$，以均值为中心，宽度由标准差 $\sqrt{npq}$ 决定。由于我们非正式地略去了高阶余项，这里只是一个推导草图而非严格证明；严格版本即*de Moivre–Laplace 定理*，也是中心极限定理最早的形式。

<!--en:9ec62950-->
**归一化常数**。为了确定常数 $C$，我们利用概率总和为一的条件。由于整数计数间距为 $1$，钟形曲线在所有 $k$ 上的求和可由积分 $e^C\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx$ 精确近似。一切于是归结为计算 $I=\int_{-\infty}^\infty e^{-x^2/2}\,dx$。乍看之下这个积分毫无头绪，因为 $e^{-x^2/2}$ 没有初等原函数。经典技巧是转而计算 $I^2$：将其写成平面上的二重积分，再换到极坐标 $x=r\cos\theta$、$y=r\sin\theta$（面积微元 $dx\,dy=r\,dr\,d\theta$），被积函数立刻变得初等：

<!--en:2e3a9f10-->
因此 $I=\sqrt{2\pi}$。极坐标 Jacobian 送来的额外因子 $r$ 让 $r\,e^{-r^2/2}$ 拥有了初等原函数 $-e^{-r^2/2}$，这正是单独的 $e^{-x^2/2}$ 所缺少的。再作变量替换 $x=\sqrt{npq}\,u$ 得 $\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx=\sqrt{2\pi npq}$，从而确定 $e^C=1/\sqrt{2\pi npq}$，留下

<!--en:54780370-->
拿我们的 13 次均匀抛掷检验一下：这里 $npq=3.25$，$k=9$ 对应 $x=2.5$，钟形公式给出 $e^{-2.5^2/6.5}/\sqrt{2\pi\cdot3.25}\approx0.0846$，即便在如此小的 $n$ 下，也惊人地接近精确值 $0.0873$。下面我们测量钟形近似随 $n$ 增大变精确的速度。

<!--en:115dce97-->
在 $n=13$、$k=9$ 处，钟形近似仅偏低约 3%，而峰值处的相对误差从 $n=13$ 时的 $1.7\%$ 降至 $n=100$ 时的 $0.25\%$ 和 $n=1000$ 时的 $0.03\%$，大致按 $1/n$ 缩小。

<!--en:495b5557-->
**标准高斯分布**。抛物线指数提示了一种自然的重标度。标准化计数 $Y^{(n)}=(X-np)/\sqrt{npq}$ 对每个 $n$ 都具有均值 $0$ 和方差 $1$，其可能取值的间距为 $1/\sqrt{npq}$。在这些单位下，钟形近似在 $y=(k-np)/\sqrt{npq}$ 处写作 $P(X=k)\approx\phi(y)/\sqrt{npq}$：一条平滑密度 $\phi(y)$ 乘以网格间距，其中

<!--en:bc197bfd-->
这就是*标准高斯分布* $\mathcal N(0,1)$ 的密度，即标准化二项分布的极限分布。因 $I=\sqrt{2\pi}$，它积分为一；由关于原点的对称性，其均值为 $0$。对于方差，取 $u=x$、$dv=x\,e^{-x^2/2}\,dx$ 作分部积分得

<!--en:c94327ba-->
因此标准高斯分布的方差为 $1$。将 $Y$ 平移 $\mu$ 并缩放 $\sigma>0$ 得 $X=\mu+\sigma Y$。由 :numref:`sec_mdl-joint-distributions` 的变量替换公式，其密度为 $\phi((x-\mu)/\sigma)/\sigma$，由此定义一般的*高斯*（或正态）分布：

<!--en:0b1941d5-->
因为 $X=\mu+\sigma Y$，其均值为 $\mu$、方差为 $\sigma^2$：两个参数直接就是前两阶矩，其中 $\sigma$ 控制钟形曲线的宽度。

<!--en:d5dab0ec-->
**中心极限定理**。回顾刚才的推导，关于抛硬币本身的细节几乎没有进入最终形状，留下的只有均值和方差。事实上，一般定理也不需要任何其他条件。设 $X_1,X_2,\dots$ 为独立同分布随机变量，具有均值 $\mu$ 与有限方差 $0<\sigma^2<\infty$，令 $S_n=\sum_{i=1}^n X_i$。则对任意实数 $y$，

<!--en:38d99fba-->
换言之，*任意*具有有限方差的分布的大量独立副本，其标准化和都收敛到标准高斯分布。对 Bernoulli 加项，这就是 de Moivre–Laplace 定理；一般证明可参见 :cite:`Wasserman.2013`。极限中唯独保留了各个加项的均值与方差，这正是为何由众多微小独立效应叠加而成的量（如传感器噪声或测量误差）总是如此可靠地呈现高斯形态。

<!--en:f342f020-->
**均匀变量之和**。亲眼观看中心极限定理发挥作用更加震撼。我们从完全平坦、边缘锐利、毫无尾部的 $U(0,1)$ 出发，将 $n$ 个独立抽样相加，按均值 $n/2$ 与标准差 $\sqrt{n/12}$ 标准化，再把所得直方图与 $\phi$ 对比。

<!--en:c7f9cecc-->
$n=1$ 时呈现均匀分布的平坦平台，$n=2$ 时变成尖锐三角形；到 $n=8$ 时直方图已紧贴高斯钟形曲线，而到 $n=32$ 时两条曲线在绘图分辨率下已难分彼此。

<!--en:90e00c2f-->
不过，方差有限的假设绝不能去掉。正如我们在 :numref:`sec_mdl-random_variables` 所见，无论平均多少个 Cauchy 抽样，其均值都不会稳定下来；而 $n$ 个标准高斯变量的均值服从 $\mathcal N(0,1/n)$，紧密集中在零附近。

<!--en:1d98deb6-->
**高斯噪声与平方误差**。当回归网络预测 $\hat y$ 并将观测标签建模为 $y\sim\mathcal N(\hat y,\sigma^2)$ 时，它赋予 $y$ 的负对数概率为 $-\log p(y)=(y-\hat y)^2/(2\sigma^2)+\tfrac12\log(2\pi\sigma^2)$。除去一个正缩放因子和一个加性常数，这正是平方误差损失（:numref:`subsec_normal_distribution_and_squared_loss`）。

<!--en:6c4a1f43-->
### Laplace 分布

<!--en:84a4d796-->
由于平方误差呈二次增长，大小为 $10$ 的残差受到的惩罚是大小为 $1$ 的残差的一百倍，导致寥寥几个异常值就能把拟合拉偏很远。只呈线性增长的损失——绝对误差——对应一种尾部更厚的噪声分布（:numref:`subsec_linreg-loss-menu`）。

<!--en:ec329098-->
为了构造它，取满足 $P(S=1)=P(S=-1)=\tfrac12$ 的均匀随机符号 $S$，再取与之独立的均值 $b>0$（速率 $1/b$）的指数变量 $E$，令 $X=\mu+SE$。当 $S=1$ 时，$X$ 位于 $\mu$ 上方且 $X-\mu=E$，因此对 $x>\mu$ 密度为 $\tfrac12\cdot\tfrac1b e^{-(x-\mu)/b}$。由对称性，$\mu$ 下方的表达式相同，只需将 $x-\mu$ 换为 $|x-\mu|$。这就得到 *Laplace 分布*：

<!--en:740a4a1a-->
分布的左右两半各承载一个指数分布的一半质量。该密度在 $\mu$ 处对称且形成尖峰，并在两侧按指数规律衰减。

<!--en:ccc86d24-->
**均值与方差**。两个矩都直接出自 $X=\mu+SE$。由独立性，$\mathbb{E}[SE]=\mathbb{E}[S]\,\mathbb{E}[E]=0$，因此 $\mathbb{E}[X]=\mu$。又因恒有 $S^2=1$，方差就是速率 $\lambda=1/b$ 的指数变量的二阶矩 $2/\lambda^2$：

<!--en:80fc47d2-->
**Laplace 噪声与绝对误差**。如果回归网络将标签建模为 $y\sim\mathrm{Laplace}(\hat y,b)$，其负对数概率为 $-\log p(y)=|y-\hat y|/b+\log 2b$，除去缩放与常数即为绝对误差。若将其用作模型权重的先验，Laplace 密度会产生 LASSO 的 $\ell_1$ 惩罚项 $\|\mathbf w\|_1$ :cite:`Tibshirani.1996`。此外，当为数据 $x_1,\dots,x_m$ 拟合位置参数 $\mu$ 时，最大化 Laplace 概率等价于最小化 $\sum_i|x_i-\mu|$，其极小值在样本中位数处取到。单个受损数据点可以把样本均值拖到任意远，却至多让中位数移动一个秩次。

<!--en:7a17b1b5-->
**尾部**。:numref:`fig_mdl-prob-continuous-pdfs` 对比了缩放到相同方差的均匀分布、高斯分布与 Laplace 分布密度。在匹配方差 $\sigma^2=2b^2$ 下，Laplace 变量落在距中心三倍标准差之外的概率为 $P(|X-\mu|>3\sigma)=e^{-3\sigma/b}=e^{-3\sqrt2}\approx0.014$，而高斯分布为 $0.0027$：前者尾部质量约为后者的五倍。

<!--en:129b7ccf-->
![三种单位方差的密度：$[-\sqrt{3},\sqrt{3}]$ 上的均匀分布、标准高斯分布以及 $b=1/\sqrt{2}$ 的 Laplace 分布。(a) 线性坐标下的密度。(b) 对数坐标下的同一组密度：高斯为抛物线，Laplace 为两条直线，均匀分布为终止于 $\pm\sqrt{3}$ 的平坦平台。在三倍标准差之外，Laplace 承载的尾部概率约为高斯的五倍。](../img/mdl-prob-continuous-pdfs.svg)

<!--en:708bcbc5-->
让我们按构造方式（随机符号乘以指数变量）直接采样 Laplace 分布，并统计样本超过三倍标准差的频率来验证这一尾部对比。

<!--en:09370717-->
两者的样本方差都恰好落在 $2$ 附近，而超过三倍标准差的比例分别接近 $0.014$ 与 $0.003$。

<!--en:bfa39425-->
## 多元高斯分布

<!--en:33e12480-->
深度学习中的随机量很少是标量：图像噪声、生成模型中的隐表示，以及一整批输入上的预测，都是各坐标相互作用的向量。多元高斯分布是唯一一种在几乎所有我们关心的运算下都保持解析可解的相关向量分布。作为贯穿算例，考虑两个方差均为 $2$、协方差为 $1$ 的坐标：

<!--en:b03c987a-->
### 等高线与特征向量

<!--en:8bfba234-->
$\mathbb R^d$ 上的*多元高斯分布* $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ 由均值向量 $\boldsymbol\mu$ 与对称正定协方差矩阵 $\boldsymbol\Sigma$ 参数化，其密度为

<!--en:407dc20e-->
其中 $|\boldsymbol\Sigma|$ 表示 $\boldsymbol\Sigma$ 的行列式。当 $d=1$ 时，上式退化为 :eqref:`eq_mdl-gaussian_pdf`。由于 $\mathbf x$ 仅通过指数中的二次型进入密度，密度在该二次型取常数的水平集上保持恒定。这些等高线具有怎样的几何形状？

<!--en:38b5c1ec-->
**手算贯穿算例**。取 $\boldsymbol\mu=\mathbf 0$，将坐标轴旋转 $45^\circ$ 得到和坐标与差坐标 $u=(x_1+x_2)/\sqrt2$ 与 $w=(x_1-x_2)/\sqrt2$。它们的方差与协方差可直接从 $\boldsymbol\Sigma$ 的元素算出：

<!--en:0f5e8c9f-->
在旋转后的坐标中，协方差矩阵是对角的。新的坐标轴正是 $\boldsymbol\Sigma$ 的特征向量 $\mathbf v_1=(1,1)/\sqrt2$ 与 $\mathbf v_2=(1,-1)/\sqrt2$，对应特征值 $\gamma_1=3$ 与 $\gamma_2=1$（确实，$\boldsymbol\Sigma\mathbf v_1=(3,3)/\sqrt2=3\mathbf v_1$）。

<!--en:be61d7e7-->
**一般情形**。由谱定理，每个对称矩阵都存在一组标准正交特征向量基，$\boldsymbol\Sigma=\mathbf V\operatorname{diag}(\gamma_1,\dots,\gamma_d)\mathbf V^\top$（满足 $\mathbf V^\top\mathbf V=\mathbf I$），而正定性保证每个特征值均满足 $\gamma_i>0$。转换到特征坐标 $\mathbf u=\mathbf V^\top(\mathbf x-\boldsymbol\mu)$ 后，二次型化为简单的加权平方和：

<!--en:1b62ed1d-->
该平方和等于 $r^2$ 的水平集是一个与特征向量 $\mathbf v_i$ 对齐的椭球，半轴长为 $r\sqrt{\gamma_i}$。因此，任意多元高斯分布的等高线都是以 $\boldsymbol\Sigma$ 的特征向量为主轴、按标准差 $\sqrt{\gamma_i}$ 比例拉伸的椭球。对我们的贯穿算例，它们是倾斜 $45^\circ$、轴长比为 $\sqrt3:1$ 的椭圆（:numref:`fig_mdl-prob-mvn-contours` 左图）。又因 $|\boldsymbol\Sigma|=\prod_i\gamma_i$，密度在 $\mathbf u$ 中也分裂为 $d$ 个一维高斯密度之积：沿特征向量方向，各坐标相互独立且方差为 $\gamma_i$。在特例 $\boldsymbol\Sigma=\sigma^2\mathbf I$ 下，等高线为球面，原始坐标本身就相互独立。

<!--en:a32775dc-->
![协方差矩阵 $\boldsymbol{\Sigma}$ 的两行分别为 $(2, 1)$ 与 $(1, 2)$ 的贯穿二元高斯算例。(a) 400 个样本及指数二次型等于 $1$、$4$、$9$ 的三条密度等高线。椭圆主轴沿 $\boldsymbol{\Sigma}$ 的特征向量方向，半轴长与 $\sqrt{\gamma_1} = \sqrt{3}$ 和 $\sqrt{\gamma_2} = 1$ 成正比；箭头 $\mathbf{v}_1$ 与 $\mathbf{v}_2$ 指向中间等高线。(b) 观测到 $x_2 = 2$ 沿虚线切开密度，给出 $x_1$ 的条件密度 $\mathcal{N}(1, \frac{3}{2})$。在所有切片上，条件均值均落在直线 $x_1 = x_2/2$ 上，而条件方差恒定为 $3/2$。](../img/mdl-prob-mvn-contours.svg)

<!--en:42d5e5ab-->
有一条警示值得提前标出。在高维空间中，“钟形集中在均值附近”的低维直觉会产生误导：$\mathbb R^d$ 中的标准高斯向量范数几乎总是接近 $\sqrt d$，且两个独立抽样近乎正交。我们将在 :numref:`sec_mdl-concentration-generalization` 中证明这两条结论。

<!--en:1913697b-->
### 线性映射与采样

<!--en:8502b00e-->
在实践中，我们经常通过混合坐标或投影到子空间，从已有高斯向量构造新的高斯向量。两者都是线性映射，而高斯分布如此便利的关键原因之一，正是线性映射保持高斯性。我们先对可逆方阵证明这一点——采样只需要用到这一情况；长方形投影将在下一小节证明“高斯向量的任意子向量仍是高斯”后顺势得出。

<!--en:6e87cd8e-->
**命题（可逆线性映射）**。设 $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ 在 $\mathbb R^d$ 中，$\mathbf A$ 为可逆 $d\times d$ 矩阵，$\mathbf b\in\mathbb R^d$。则

<!--en:b647e172-->
**证明**。由期望线性性，所述均值和协方差对任意具有有限二阶矩的分布都成立：$\mathbb{E}[(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)^\top]$ 等于 $\mathbf A\,\mathbb{E}[(\mathbf x-\boldsymbol\mu)(\mathbf x-\boldsymbol\mu)^\top]\,\mathbf A^\top =\mathbf A\boldsymbol\Sigma\mathbf A^\top$。只需再验证变换后的密度仍为高斯即可。由 :numref:`sec_mdl-joint-distributions` 的变量替换公式，$\mathbf y=\mathbf A\mathbf x+\mathbf b$ 的密度为 $p_{\mathbf y}(\mathbf y)=p_{\mathbf x}(\mathbf A^{-1}(\mathbf y-\mathbf b))/|\det\mathbf A|$。令 $\mathbf c=\mathbf y-\mathbf A\boldsymbol\mu-\mathbf b$，指数可改写为 $-\tfrac12\mathbf c^\top\mathbf A^{-\top}\boldsymbol\Sigma^{-1}\mathbf A^{-1}\mathbf c =-\tfrac12\mathbf c^\top(\mathbf A\boldsymbol\Sigma\mathbf A^\top)^{-1}\mathbf c$，而归一化因子满足 $|\det\mathbf A|\,|\boldsymbol\Sigma|^{1/2}=|\mathbf A\boldsymbol\Sigma\mathbf A^\top|^{1/2}$。因此 $p_{\mathbf y}$ 正是具有所述均值与协方差的高斯密度。$\blacksquare$

<!--en:15c0f788-->
此处可逆性不可或缺。若 $\mathbf A=\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$，两个输出坐标永远相等，且 $\mathbf A\boldsymbol\Sigma\mathbf A^\top=\left(\begin{smallmatrix}6&6\\6&6\end{smallmatrix}\right)$ 是奇异的。所得随机向量完全落在直线 $y_1=y_2$ 上，在平面上不存在二维密度。

<!--en:886ec9f6-->
**通过矩阵因子采样**。当随机数生成器只能产生独立标准正态变量时，如何从 $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ 中采样？将 $d$ 个独立抽样堆叠成 $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$，其联合密度是 $d$ 份 $\phi$ 的乘积。对任意满足 $\mathbf L\mathbf L^\top=\boldsymbol\Sigma$ 的方阵 $\mathbf L$，由于 $\boldsymbol\Sigma$ 正定，$\mathbf L$ 必然可逆，而上述命题保证 $\mathbf x=\boldsymbol\mu+\mathbf L\mathbf z$ 服从均值为 $\boldsymbol\mu$、协方差为 $\mathbf L\,\mathbf I\,\mathbf L^\top=\boldsymbol\Sigma$ 的高斯分布。

<!--en:5a35df12-->
简言之，乘以一个矩阵因子就把独立噪声变成了相关噪声。由于对固定抽样 $\mathbf z$，$\mathbf x$ 是关于 $\boldsymbol\mu$ 和 $\mathbf L$ 的光滑可微函数，同一构造也正是让变分自编码器得以穿过随机层反向传播的*重参数化技巧*（:numref:`subsec_mdl-stochastic-gradient-estimators`）。计算最快的因子是 *Cholesky 因子*：每个对称正定矩阵都有唯一分解 $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$，其中 $\mathbf L$ 是对角元素为正的下三角矩阵。对我们的贯穿算例，按元素比对 $\mathbf L\mathbf L^\top$ 与 $\boldsymbol\Sigma$ 得 $L_{11}=\sqrt2$，接着 $L_{21}=\Sigma_{21}/L_{11}=1/\sqrt2$，最后 $L_{22}=\sqrt{\Sigma_{22}-L_{21}^2}=\sqrt{3/2}$；确实，$L_{21}^2+L_{22}^2=\tfrac12+\tfrac32=2$。

<!--en:dd2f97a5-->
任何其他平方根因子同样可行，例如特征因子 $\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\dots,\sqrt{\gamma_d})$。正如练习 :exref:`ex_mdl-distributions-two-factors` 所示，同一个 $\boldsymbol\Sigma$ 的任意两个因子之间只差一个正交矩阵。实践中不同库的采样器实现各有偏好：许多库采用 Cholesky 因子，而 NumPy 的 `multivariate_normal` 默认采用由奇异值分解得到的因子。

<!--en:a358c28c-->
与其调用库函数，不如亲手实现 Cholesky 采样步骤以看清机制，并核对样本协方差及其特征值。

<!--en:d232ac58-->
Cholesky 因子与我们的手算结果一致，经验协方差与 $\boldsymbol\Sigma$ 的偏差在约 $0.01$ 以内，其特征值也紧贴 $1$ 与 $3$。

<!--en:7ebbadcc-->
### 条件化

<!--en:b71a714d-->
我们常常观测到高斯向量的部分坐标，并希望推断其余坐标。在贯穿算例中，若观测到 $x_2=2$，$x_1$ 应当落在哪里？将向量分块为 $\mathbf x=(\mathbf x_1,\mathbf x_2)$，并相应分块其均值与协方差：

<!--en:3cb47ec4-->
高斯条件化背后的技巧几何直观且干净利落：从 $\mathbf x_1$ 中减去基于 $\mathbf x_2$ 对 $\mathbf x_1$ 的线性预测，剩下的残差不携带关于 $\mathbf x_2$ 的任何信息。

<!--en:3d445012-->
**命题（残差与边缘分布）**。令 $\mathbf B=\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}$。则残差 $\mathbf r=\mathbf x_1-\mathbf B\mathbf x_2$ 独立于 $\mathbf x_2$，且第二块的边缘分布为 $\mathbf x_2\sim\mathcal N(\boldsymbol\mu_2,\boldsymbol\Sigma_{22})$。

<!--en:ff0701ca-->
**证明**。因为 $\boldsymbol\Sigma_{22}$ 是正定矩阵的主对角块，它必然正定从而可逆。按构造，残差与 $\mathbf x_2$ 不相关：$\textrm{Cov}(\mathbf r,\mathbf x_2)=\boldsymbol\Sigma_{12}-\mathbf B\boldsymbol\Sigma_{22}=\mathbf 0$。线性映射 $\mathbf x\mapsto(\mathbf r,\mathbf x_2)$ 对应行列式为 $1$ 的分块方阵 $\left(\begin{smallmatrix}\mathbf I&-\mathbf B\\\mathbf 0&\mathbf I\end{smallmatrix}\right)$，因此由可逆线性映射命题，$(\mathbf r,\mathbf x_2)$ 联合服从高斯分布。由于其非对角协方差块为零（$\textrm{Cov}(\mathbf r,\mathbf x_2)=\mathbf 0$），其协方差矩阵为分块对角阵。相应地，逆协方差矩阵也是分块对角阵，指数中的二次型干净地拆成 $\mathbf r$ 的函数与 $\mathbf x_2$ 的函数之和，行列式分解为两块行列式之积。因此联合密度分解为关于 $\mathbf r$ 的高斯密度与关于 $\mathbf x_2$ 的高斯密度之积：两块相互独立，且 $\mathbf x_2$ 的均值为 $\boldsymbol\mu_2$、协方差为 $\boldsymbol\Sigma_{22}$。$\blacksquare$

<!--en:076fa17e-->
整个证明的关键在于选取 $\mathbf B$ 使残差与 $\mathbf x_2$ 不相关。作为附带收获，第二个结论证明了高斯向量的任意边缘子向量本身仍是高斯分布（对第一块只需交换两块顺序，这也是可逆线性映射）。这立刻解决了前面暂缓的长方形线性映射问题。

<!--en:03dcaa03-->
**推论（宽矩阵）**。若 $\mathbf A$ 是满行秩的 $m\times d$ 矩阵（$m\le d$）且 $\mathbf b\in\mathbb R^m$，则 $\mathbf A\mathbf x+\mathbf b\sim\mathcal N(\mathbf A\boldsymbol\mu+\mathbf b,\mathbf A\boldsymbol\Sigma\mathbf A^\top)$。确实，我们可以为 $\mathbf A$ 增补 $d-m$ 行构成可逆的 $d\times d$ 矩阵；$\mathbf x$ 在其下的像服从高斯分布，而 $\mathbf A\mathbf x+\mathbf b$ 正是该像的第一块。

<!--en:3707674d-->
现在对 $\mathbf x_2$ 做条件化就水到渠成了。因为 $\mathbf x_1=\mathbf r+\mathbf B\mathbf x_2$ 且 $\mathbf r$ 独立于 $\mathbf x_2$，固定 $\mathbf x_2$ 只是把高斯变量 $\mathbf r$ 平移了已知向量 $\mathbf B\mathbf x_2$。残差的均值为 $\boldsymbol\mu_1-\mathbf B\boldsymbol\mu_2$，协方差为 $\boldsymbol\Sigma_{11}-\mathbf B\boldsymbol\Sigma_{21}-\boldsymbol\Sigma_{12}\mathbf B^\top+\mathbf B\boldsymbol\Sigma_{22}\mathbf B^\top$，即 $\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$，因此 $\mathbf x_1\mid\mathbf x_2$ 服从高斯分布，参数为

<!--en:d0445f9f-->
:eqref:`eq_mdl-mvn_conditional` 有两个鲜明特征：条件均值是观测块 $\mathbf x_2$ 的仿射函数，而条件协方差完全不依赖于观测值本身。在贯穿算例中，$\mathbf B=\tfrac12$，因此观测到 $x_2=2$ 给出条件均值 $\tfrac12\cdot2=1$ 和条件方差 $2-1\cdot\tfrac12\cdot1=\tfrac32$。于是 $x_1\mid x_2=2\sim\mathcal N(1,\tfrac32)$，与 :numref:`fig_mdl-prob-mvn-contours`（右图）中 $x_2=2$ 处的水平切片完全吻合。

<!--en:9e0349ad-->
注意 $\mathbf B$ 正是用 $\mathbf x_2$ 预测 $\mathbf x_1$ 的线性回归矩阵：减去它乘以 $\mathbf x_2$ 后残差与其零相关。在多元高斯分布中，条件期望*就是*直接从协方差矩阵读出的线性回归。与此同时，条件协方差（在线性代数中称为 $\boldsymbol\Sigma_{22}$ 的 *Schur 补*，:numref:`subsec_mdl-block-matrices`）永不超过 $\boldsymbol\Sigma_{11}$，因为减去的项 $\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$ 是半正定的。观测到 $x_2$ 将我们对 $x_1$ 的不确定性从方差 $2$ 缩小到了 $\tfrac32$。当 $\mathbf x_2$ 表示未知函数的已观测值而 $\mathbf x_1$ 表示新测试输入处的函数值时，这一公式就变成了高斯过程回归（:numref:`chap_gp`）。

<!--en:84a0008c-->
细心的读者或许会提出异议：零协方差一般并不能推出独立性。确实如此，我们的证明依赖了更强的条件——$(\mathbf r,\mathbf x_2)$ *联合*服从高斯分布。没有联合高斯性，结论就会失效。例如，设 $Z\sim\mathcal N(0,1)$，$S$ 为独立的均匀随机符号，则 $SZ$ 的边缘分布也是 $\mathcal N(0,1)$ 且满足 $\textrm{Cov}(SZ,Z)=\mathbb{E}[S]\,\mathbb{E}[Z^2]=0$，但 $|SZ|=|Z|$，两变量强相关。

<!--en:11eb9907-->
我们还可以直接在 Cholesky 样本上检验高斯条件化，完全不用矩阵公式：只需保留 $x_2$ 落在 $2$ 上下 $0.05$ 内的样本，考察其 $x_1$ 的分布，并检查残差 $r=x_1-\tfrac12x_2$。

<!--en:a57c03c8-->
如预测所示，残差与 $x_2$ 的协方差接近 $0$，方差接近 $\tfrac32$。大约有四千个样本落入切片，其 $x_1$ 的均值接近 $1$、方差接近 $\tfrac32$，与 $\mathcal N(1,\tfrac32)$ 吻合。

<!--en:e7515d36-->
还有两个自然的问题留待解答。第一，我们遇到的几乎所有分布都共享同一个代数模板，:numref:`sec_mdl-exponential-family` 将利用这一模板统一它们的损失、梯度与共轭更新。第二，开篇算出的 $715/8192$ 假定了硬币是均匀的；如何从 13 次抛掷中推断未知偏置并量化不确定性，将是 :numref:`sec_mdl-statistics` 的主题。

<!--en:30ac03ff-->
## 小结

<!--en:ddb20b16-->
下表按出场顺序汇总了本节介绍的分布。在类别分布与多项分布两行中，每次抽样均以独热向量表示，与交叉熵损失编码类别标签的方式一致。

<!--en:e75a183b-->
| 分布 | PMF 或 PDF | 均值 | 方差 | 模型假设 |

<!--en:6fb87587-->
| $\mathrm{Bernoulli}(p)$ | $p^x(1-p)^{1-x}$ | $p$ | $p(1-p)$ | 单次是/否结果 |

<!--en:7a7423dc-->
| $\mathrm{Binomial}(n,p)$ | $\binom nk p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | 固定 $n$ 次独立试验，同一 $p$ |

<!--en:c7062a16-->
| $\mathrm{Poisson}(\lambda)$ | $\lambda^k e^{-\lambda}/k!$ | $\lambda$ | $\lambda$ | 大量独立罕见机会；均值等于方差 |

<!--en:1ab0176b-->
| $\mathrm{Categorical}(\mathbf p)$ | $p_k$ | $\mathbf p$ | $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ | $K$ 种结果之一 |

<!--en:908eb515-->
| $\mathrm{Multinomial}(n,\mathbf p)$ | :eqref:`eq_mdl-multinomial_pmf` | $n\mathbf p$ | $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$ | 固定 $n$ 次独立抽样 |

<!--en:32999ceb-->
| $\mathrm{Unif}\{1,\dots,n\}$ | $1/n$ | $(n+1)/2$ | $(n^2-1)/12$ | 各取值等可能 |

<!--en:75b73820-->
| $\mathrm{Exp}(\lambda)$ | $\lambda e^{-\lambda t}$，$t\ge0$ | $1/\lambda$ | $1/\lambda^2$ | 恒定事件速率（无老化） |

<!--en:31131b41-->
| $\mathrm{Gamma}(\alpha,\beta)$ | $\beta^\alpha t^{\alpha-1}e^{-\beta t}/\Gamma(\alpha)$ | $\alpha/\beta$ | $\alpha/\beta^2$ | 第 $\alpha$ 次事件到达时间（整数 $\alpha$） |

<!--en:0f1b0873-->
| $U(a,b)$ | $[a,b]$ 上 $1/(b-a)$ | $(a+b)/2$ | $(b-a)^2/12$ | 等长区间等可能 |

<!--en:46d836a1-->
| $\mathcal N(\mu,\sigma^2)$ | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | 大量微小独立有限方差效应之和 |

<!--en:bb63a554-->
| $\mathrm{Laplace}(\mu,b)$ | $\frac{1}{2b}e^{-\lvert x-\mu\rvert/b}$ | $\mu$ | $2b^2$ | 对称、指数衰减尾部 |

<!--en:b3814baf-->
| $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ | :eqref:`eq_mdl-mvn_pdf` | $\boldsymbol\mu$ | $\boldsymbol\Sigma$ | 联合高斯坐标 |

<!--en:02c88fab-->
其他几种重要分布出现在本章各处：Cauchy 分布见 :numref:`sec_mdl-random_variables`，对数正态分布见 :numref:`sec_mdl-joint-distributions`，Beta 分布与 Dirichlet 分布见 :numref:`sec_mdl-exponential-family`，而负二项分布、几何分布与 Student-$t$ 分布分别见练习 :exref:`ex_mdl-distributions-gamma-poisson-mixture`、:exref:`ex_mdl-distributions-memoryless-converse` 与 :exref:`ex_mdl-distributions-student-t`。

<!--en:a38d50f7-->
一个紧凑的分布家族就能为绝大多数机器学习系统的标签与噪声建模，而每种分布的负对数概率都会导出一种标准训练损失。它们全都可以从单次抛硬币出发，通过求和、取极限、等待时间、随机符号或相关向量构造出来；这些构造仅用寥寥数行便给出了各自的均值、方差与采样算法。中心极限定理解释了为何每当大量微小独立的有限方差效应叠加时，高斯分布总会浮现。最后，多元高斯分布在线性变换与条件化下均保持封闭，其中一块对另一块的条件化直接归约为线性回归。

<!--en:2294243a-->
## 练习

<!--en:8c32e9de-->
1. **Gamma–Poisson 混合**。设 Poisson 速率本身是随机的，$\lambda\sim\mathrm{Gamma}(\alpha,\beta)$，密度由 :eqref:`eq_mdl-gamma_pdf` 给出，且 $X\mid\lambda\sim\mathrm{Poisson}(\lambda)$。
    1. 利用全期望公式 $\mathbb{E}[X]=\mathbb{E}\bigl[\mathbb{E}[X\mid\lambda]\bigr]$ 与全方差公式

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\lambda)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\lambda]\bigr)
       $$

       计算 $\mathbb{E}[X]$ 与 $\textrm{Var}(X)$。用均值 $m=\alpha/\beta$ 与形状参数 $\alpha$ 表示方差。在 $\alpha$ 与 $\beta$ 的何种极限下 Poisson 分布重新出现？
    1. 借助 Gamma 分布的归一化常数对 $\lambda$ 积分消去，证明 $X$ 具有*负二项* PMF：

       $$P(X=k)=\frac{\Gamma(k+\alpha)}{k!\,\Gamma(\alpha)}\Bigl(\frac{\beta}{1+\beta}\Bigr)^{\alpha}\Bigl(\frac{1}{1+\beta}\Bigr)^{k},\qquad k=0,1,2,\dots,$$

    1. 某计数数据集的样本均值为 $2$、样本方差为 $6$。选择 $\alpha$ 与 $\beta$ 使模型同时匹配两者。得到的是哪种命名分布？
   :exlabel:`ex_mdl-distributions-gamma-poisson-mixture`

<!--en:d754c2e4-->
1. **无记忆性的逆命题**。● 指数分布具有无记忆性。本题证明其逆命题。
    1. 设 $X>0$ 为连续随机变量，其生存函数 $G(t)=P(X>t)$ 对所有 $s,t\ge0$ 满足 $G(s+t)=G(s)\,G(t)$。证明存在某个 $\lambda>0$ 使 $G(t)=e^{-\lambda t}$。从 $G(1)$ 出发，将公式推广到有理数 $t$，再利用 $G$ 的非增性。为何 $G(1)$ 既不能为 $0$ 也不能为 $1$？
    1. 设 $X$ 取值于 $\{1,2,\dots\}$，且对所有非负整数 $s,t\ge0$ 满足 $P(X>s+t\mid X>s)=P(X>t)$。证明 $X$ 服从几何分布，即存在 $p\in(0,1]$ 使 $P(X>t)=(1-p)^t$。
   :exlabel:`ex_mdl-distributions-memoryless-converse`

<!--en:df3f37e2-->
1. [extended] **词频的突发性**。●● :citet:`Church.Gale.1995` 发现，文本中的词频在不同文档间的波动大于 Poisson 模型所允许的范围，而负二项等 Poisson 混合模型拟合得更好。请在《时光机器》（:numref:`sec_text-sequence`）上小规模复现这一发现。用 `d2l.download(d2l.DATA_URL + 'timemachine.txt')` 下载文本，像 `d2l.TimeMachine._preprocess` 那样只保留字母并切分成词，再把词序列切成每段 $L=500$ 个词的连续块，作为“文档”。
    1. 对单词“the”、“and”、“of”、“time”、“traveller”、“weena”与“morlocks”，分别统计其在每个块中的出现次数，并计算计数的样本方差与样本均值之比。Poisson 模型预测该比值是多少？哪些词偏离最远？
    1. 用最大似然分别对每个词的计数拟合 Poisson 模型与负二项模型（练习 :exref:`ex_mdl-distributions-gamma-poisson-mixture`b），并比较最大化后的对数似然。用均值 $m$ 与形状 $\alpha$ 参数化负二项分布：最大似然 $m$ 就是样本均值，因此只有 $\alpha$ 需要一维搜索（例如在对数网格上搜索）。
    1. 对每个词，比较不含该词的块比例以及经验*适应度* $P(X\ge2\mid X\ge1)$ 与两个拟合模型的预测值。适应度衡量的是什么？为何 Poisson 模型会低估像“traveller”这样的名称词的适应度？
    1. 对块长 $L\in\{100,250,500,2000\}$ 重复 (a)。假设某词在一个块中的速率等于 $L$ 乘以从固定形状参数的 Gamma 分布中抽取的逐词速率。用练习 :exref:`ex_mdl-distributions-gamma-poisson-mixture`a 预测方差均值比如何随 $L$ 增长，并将预测与实测结果对比。
   :exlabel:`ex_mdl-distributions-word-burstiness`

<!--en:b7d74877-->
1. **作为 Gamma 尺度混合的 Student-$t$ 分布**。● 精度（方差倒数）本身随机的高斯分布具有比任何高斯分布都更厚的尾部，结果即为 Student-$t$ 分布，:numref:`sec_mdl-statistics` 用它处理小样本均值。设 $\tau\sim\mathrm{Gamma}(\nu/2,\nu/2)$，密度由 :eqref:`eq_mdl-gamma_pdf` 给出（对某个 $\nu>0$，形状与速率均为 $\nu/2$），且 $X\mid\tau\sim\mathcal N(\mu,1/\tau)$。
    1. 对 $\tau$ 积分消去，证明 $X$ 具有密度

       $$p(x)=\frac{\Gamma\bigl(\frac{\nu+1}{2}\bigr)}{\sqrt{\pi\nu}\,\Gamma\bigl(\frac{\nu}{2}\bigr)}\Bigl(1+\frac{(x-\mu)^2}{\nu}\Bigr)^{-(\nu+1)/2},$$

       即自由度为 $\nu$ 的 *Student-$t$ 分布*。*提示*：对 $a,c>0$ 有 $\int_0^\infty\tau^{a-1}e^{-c\tau}\,d\tau=\Gamma(a)/c^a$。
    1. 证明 $p(x)$ 按 $|x|^{-(\nu+1)}$ 衰减，从而 $\mathbb{E}|X-\mu|^k$ 仅当 $k<\nu$ 时有限。$\nu=1$ 对应 :numref:`sec_mdl-random_variables` 中的哪种分布？
    1. 利用全方差公式

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\tau)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\tau]\bigr).
       $$

       证明当 $\nu>2$ 时 $\textrm{Var}(X)=\nu/(\nu-2)$。
    1. [code] 按混合构造（先抽 $\tau$ 再抽 $X$）在 $\nu=3$、$\mu=0$ 下抽取 $10^5$ 个样本，将 $|X|>3$ 的比例与高斯的 $0.0027$ 对比。再抽取 $10^4$ 个由 20 个样本组成的样本均值，将其标准差与 $\sqrt{3/20}$ 对比。
   :exlabel:`ex_mdl-distributions-student-t`

<!--en:7be2d800-->
1. **同一协方差的两个因子**。● 设 $\boldsymbol\Sigma=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$。
    1. 手算 Cholesky 因子 $\mathbf L$，并用正文求出的特征向量与特征值计算特征因子 $\mathbf M=\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\sqrt{\gamma_2})$。验证 $\mathbf L\mathbf L^\top=\mathbf M\mathbf M^\top=\boldsymbol\Sigma$。
    1. 证明满足 $\mathbf M_1\mathbf M_1^\top=\mathbf M_2\mathbf M_2^\top$ 的任意两个可逆因子满足 $\mathbf M_2=\mathbf M_1\mathbf Q$，其中 $\mathbf Q$ 为正交矩阵（*提示*：令 $\mathbf Q=\mathbf M_1^{-1}\mathbf M_2$）。对 $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)$，$\mathbf Q\mathbf z$ 服从什么分布？由此得出 $\boldsymbol\mu+\mathbf M_1\mathbf z$ 与 $\boldsymbol\mu+\mathbf M_2\mathbf z$ 同分布。
    1. *白化*。证明当 $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ 时，$\mathbf z=\mathbf L^{-1}(\mathbf x-\boldsymbol\mu)$ 的协方差为 $\mathbf I$。解释为何一旦求得 $\mathbf L$，对单个 $\mathbf x$ 计算 $\mathbf z$ 只需约 $d^2$ 次运算，而计算 $\mathbf L$ 需要约 $d^3/3$ 次运算。
    1. [code] 分别用两个因子采样 $10{,}000$ 个点，打印两者的经验协方差，用三角线性方程组求解对 Cholesky 样本做白化，并打印结果的协方差。
   :exlabel:`ex_mdl-distributions-two-factors`

<!--en:a7502904-->
1. **叠加、稀疏化与到达次序**。● 请求从两个独立源到达服务器，分别是速率为 $\lambda_1$ 与 $\lambda_2$ 的 Poisson 过程。
    1. 证明合并后的事件流是速率为 $\lambda_1+\lambda_2$ 的 Poisson 过程。可用切片图像，或用二项式定理证明独立的 $\mathrm{Poisson}(\lambda_1)$ 与 $\mathrm{Poisson}(\lambda_2)$ 计数之和服从 $\mathrm{Poisson}(\lambda_1+\lambda_2)$。
    1. 速率为 $\lambda$ 的过程中的每个请求以概率 $q$ 独立记录日志。证明被记录的请求构成速率为 $q\lambda$ 的 Poisson 过程：以请求总数为条件，对 Poisson 上的二项分布求和。若每分钟 $\lambda=4$ 且 $q=\tfrac14$，一分钟内没有任何日志记录的概率是多少？
    1. 已知 $[0,t]$ 内恰好落入 $n$ 个事件，证明它们的到达时刻与 $n$ 个独立 $U(0,t)$ 抽样排序后的分布相同。利用切片图像：每个切片容纳事件的概率相等。
    1. [code] 用指数间隔模拟 $1{,}000$ 分钟的速率 $4$ 过程，以 $q=\tfrac14$ 进行稀疏化，检验稀疏化后每分钟计数的均值与方差接近 $1$。收集恰好包含三个事件的分钟内各事件在分钟内的位置，检验其直方图平坦。
   :exlabel:`ex_mdl-distributions-poisson-process`

<!--en:d9980e62-->
1. **多项分布的协方差**。● 将多项计数向量写成 $\mathbf x=\sum_{i=1}^n\mathbf e_{Y_i}$，即 $n$ 个独立独热向量之和，其中 $P(Y_i=k)=p_k$。
    1. 证明 $\mathbb{E}[\mathbf e_Y]=\mathbf p$ 与 $\textrm{Cov}(\mathbf e_Y)=\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$，从而 $\mathbb{E}[\mathbf x]=n\mathbf p$ 且 $\textrm{Cov}(\mathbf x)=n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$。由此读出 $\textrm{Var}(x_k)=np_k(1-p_k)$，以及 $j\ne k$ 时 $\textrm{Cov}(x_j,x_k)=-np_jp_k$。为什么所有非对角协方差都为负？
    1. 证明 $\textrm{Cov}(\mathbf x)\mathbf 1=\mathbf 0$，并用约束 $\sum_kx_k=n$ 解释这一事实。
    1. 掷 12 次均匀骰子，计算 $\textrm{Var}(x_k)$、$\textrm{Cov}(x_j,x_k)$ 以及任意两个计数之间的相关系数。
    1. 将其余 $K-1$ 个类别合并为一类，证明单独的 $x_k$ 服从 $\mathrm{Binomial}(n,p_k)$。
   :exlabel:`ex_mdl-distributions-multinomial-covariance`

<!--en:8086baee-->
[讨论](https://d2l.discourse.group/t/417)

<!--en:b338af67-->
[讨论](https://d2l.discourse.group/t/1098)

<!--en:be82cb5b-->
[讨论](https://d2l.discourse.group/t/1099)

<!--en:be82cb5b-2-->
[讨论](https://d2l.discourse.group/t/1099)

<!--en:2f695721-->
常见概率分布：从单次抛硬币到多元高斯分布<br>**Bernoulli 与二项 · Poisson 与指数 · 类别与 softmax · 高斯与 CLT · Laplace · 多元高斯与条件化**

<!--en:9b8b90e5-->
::: {.slide title="每个训练损失背后都是一种概率分布"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:be0e89da-->
- **损失 = 负对数似然**：每个预测网络都隐含地为目标选定了分布 $p(y \mid \hat{y})$，并最小化 $-\log p(y \mid \hat{y})$。

<!--en:a8f5d9d7-->
- **四组经典对应**：Bernoulli $\to$ 二元交叉熵；类别分布 $\to$ 多类交叉熵；高斯 $\to$ 平方误差（$L_2$）；Laplace $\to$ 绝对误差（$L_1$）。

<!--en:a83a377c-->
- **超越点预测**：若方差设定失准（例如用 Poisson 建模突发计数），置信区间会危险地过度自信。

<!--en:9ffb2dc0-->
::: {.slide title="一次抛硬币衍生出整棵分布家族树"}

<!--en:fd45406e-->
[生成谱系]{.kicker}

<!--en:a7d556f8-->
- 本节的每一种分布都由单次 $\mathrm{Bernoulli}(p)$ 抛硬币构造而来：
  - **$n$ 次抛掷的有限和**：$\mathrm{Binomial}(n, p)$。
  - **罕见事件极限（$n \to \infty, np \to \lambda$）**：$\mathrm{Poisson}(\lambda)$。
  - **Poisson 流中的等待时间**：$\mathrm{Exp}(\lambda)$（第 $1$ 次到达）与 $\mathrm{Gamma}(k, \lambda)$（第 $k$ 次到达）。
  - **随机符号 $\times$ 指数分布**：$\mathrm{Laplace}(\mu, b)$。
  - **标准化和（$n \to \infty$）**：$\mathcal{N}(\mu, \sigma^2)$（CLT）与相关向量 $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$。

<!--en:cba8f502-->
::: {.slide title="贯穿算例上的四种离散分布"}

<!--en:b03fd427-->
[离散概率质量函数]{.kicker}

<!--en:1a809f7e-->
- 离散 PMF 为可数结果分配质量 $P(X = k) \ge 0$，满足 $\sum_k P(X = k) = 1$：
  1. **$\mathrm{Bernoulli}(9/13)$**：匹配经验正面频率的单次抛掷（$0.692$ 对比 $0.308$）。
  2. **$\mathrm{Binomial}(13, 1/2)$**：$13$ 次均匀抛掷的正面次数，在 $6$ 与 $7$ 处达到峰值（$\mu = 6.5$）。
  3. **$\mathrm{Poisson}(4)$**：速率 $\lambda = 4$ 下每分钟服务器请求数，支撑在无界集 $\{0, 1, 2, \dots\}$ 上。
  4. **$\mathrm{Categorical}(\mathbf{p})$**：由 logit $\mathbf{z} = (2, 1, 0.1, -1)$ 经 softmax 得到的四类分布。

<!--en:cae9762b-->
::: {.slide title="Bernoulli 分布：单次二元试验"}

<!--en:de672da8-->
[单个 0/1 结果]{.kicker}

<!--en:8c815701-->
- **借由 $X^2 = X$ 求矩**：$\mathbb{E}[X] = p$ 且 $\mathrm{Var}(X) = \mathbb{E}[X^2] - p^2 = p(1 - p)$。

<!--en:a3f3d9ce-->
- **方差抛物线**：$\mathrm{Var}(X) = p(1-p)$ 在 $p \in \{0, 1\}$ 处为零，在均匀硬币（$p = 1/2$）处达到峰值 **$1/4 = 0.25$**，而在 $p = 9/13$ 处为 $0.213$。

<!--en:2abed7fc-->
::: {.slide title="二项分布：统计 n 次抛掷中的正面次数"}

<!--en:bfc2813e-->
[独立 Bernoulli 试验之和]{.kicker}

<!--en:6c7af69d-->
- **组合结构**：$k$ 次正面与 $n-k$ 次反面共有 $\binom{n}{k}$ 种不同排列，每种概率均为 $p^k(1-p)^{n-k}$。

<!--en:10f63352-->
- **由 $X = \sum_{i=1}^n X_i$ 求矩**：$\mathbb{E}[X] = np$，且由独立性有 $\mathrm{Var}(X) = np(1 - p)$（若全部 $13$ 次抛掷只是复制同一次均匀抛掷，方差将暴增 $13\times$，从 $3.25$ 升至 $42.25$）。

<!--en:ea1cb172-->
::: {.slide title="借由相邻比值实现无阶乘二项计算"}

<!--en:bca767b1-->
[数值稳定性与单峰性]{.kicker}

<!--en:ff27ced0-->
直接计算 $n!$ 在 $n > 170$ 时会溢出 64 位浮点数；取相邻概率的比值可消去全部阶乘：

<!--en:f88bc5b9-->
- **组合含义与峰值**：从 $k$ 次正面出发，可将 $n - k$ 次反面中的任意一次翻为正面，每种结果有 $k + 1$ 种到达方式；比值大于 $1$ 当且仅当 $k + 1 < (n + 1)p$，证明二项分布上升到 $np$ 附近的单一峰值。

<!--en:5b7de97d-->
::: {.slide title="借由相邻比值实现无阶乘二项计算（续）"}

<!--en:bca767b1-2-->
[数值稳定性与单峰性]{.kicker}

<!--en:11435805-->
::: {.slide title="罕见事件定律：从二项分布到 Poisson 分布"}

<!--en:3d389bf4-->
[连续时间中的无界计数]{.kicker}

<!--en:695c476e-->
- **切分连续时间**：将一分钟切为 $n$ 个到达概率为 $p_n = \lambda/n$ 的微小时隙；当 $n \to \infty$ 时，$(1 - \lambda/n)^n \to e^{-\lambda}$ 且 $\binom{n}{k}n^{-k} \to 1/k!$。

<!--en:8b94319b-->
- **均值等于方差**：对 $X \sim \mathrm{Poisson}(\lambda)$，有 $\mathbb{E}[X] = \mathrm{Var}(X) = \lambda$。

<!--en:cb872ee5-->
::: {.slide title="收敛到 Poisson 极限与过度离散"}

<!--en:557274fa-->
[近似速率与建模诊断]{.kicker}

<!--en:c4d45977-->
- **收敛速率**：总变差距离 $\frac{1}{2}\sum_k |P_{\mathrm{Bin}}(k) - P_{\mathrm{Poi}}(k)|$ 按 $O(1/n)$ 缩小（$n=20$ 时 $0.056$ $\to$ $n=100$ 时 $0.010$ $\to$ $n=1000$ 时 $0.001$）。

<!--en:781a7b13-->
- **$\lambda = 4\text{ req/min}$ 下的服务器流量**：
  - 寂静分钟：$P(X = 0) = e^{-4} \approx 0.0183$。
  - 峰值计数：$P(X = 4) = \frac{4^4}{4!}e^{-4} \approx 0.195$。
  - 突发（$\ge 10$）：$P(X \ge 10) \approx 0.008$。

<!--en:45b7e73b-->
- **过度离散诊断**：若经验计数方差远大于均值（$\mathrm{Var} \gg \mathbb{E}$），说明到达率存在波动或聚集（应改用 Gamma–Poisson / 负二项混合模型）。

<!--en:3e8061e0-->
::: {.slide title="类别分布、Softmax 与多项分布"}

<!--en:3b9f66dc-->
[多类标签与词元计数]{.kicker}

<!--en:475605e7-->
$K$ 类分类器或语言模型将 Bernoulli 硬币推广到 $K$ 种结果：

<!--en:a13991bc-->
- **类别分布与 Softmax（$n = 1$ 次抽样）**：将无约束 logit $\mathbf{z} \in \mathbb{R}^K$ 映射为概率 $P(X = k) = p_k$：
  $$p_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad -\log P(\mathbf{y}) = -\sum_{k=1}^K y_k \log p_k$$

<!--en:7b1f2f5f-->
- **离散均匀分布（$\mathrm{Unif}\{1, \dots, n\}$）**：$p_k = 1/n$ 的均值为 $\frac{n+1}{2}$，方差为 $\frac{n^2 - 1}{12}$（骰子为 $3.5$ 与 $\frac{35}{12}$）。

<!--en:9ac16832-->
- **多项分布（$n$ 次独立抽样）**：满足 $\sum_k x_k = n$ 的计数向量 $\mathbf{x} = (x_1, \dots, x_K)$ 的 PMF 为 $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$，均值为 $n\mathbf{p}$，协方差为 $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$（非对角元素 $-np_j p_k < 0$）。

<!--en:b6cea9aa-->
在 logit $\mathbf{z} = (2, 1, 0.1, -1)$ 上计算 softmax，并用 $10{,}000$ 次抽样核对经验频率：

<!--en:fa812af6-->
::: {.slide title="Poisson 过程与指数等待时间"}

<!--en:750d1371-->
[窗口内计数与到达间隔对比]{.kicker}

<!--en:a9f0bcf8-->
- 在速率为 $\lambda$ 的连续时间 **Poisson 过程**中，任意长度为 $t$ 的窗口内计数满足 $N(t) \sim \mathrm{Poisson}(\lambda t)$。

<!--en:5d6b5cb8-->
- **基本对偶性**：首次请求前的等待时间 $T$ 超过 $t$ *当且仅当* $[0, t]$ 内零请求到达：
  $$P(T > t) = P\bigl(N(t) = 0\bigr) = e^{-\lambda t}, \quad t \ge 0$$

<!--en:bfa4e218-->
- 对 $F(t) = 1 - e^{-\lambda t}$ 求导即得**指数分布** $T \sim \mathrm{Exp}(\lambda)$：
  $$p(t) = \lambda e^{-\lambda t} \quad (t \ge 0), \qquad \mathbb{E}[T] = \frac{1}{\lambda}, \qquad \mathrm{Var}(T) = \frac{1}{\lambda^2}$$

<!--en:d5e3c356-->
- 当 $\lambda = 4\text{/min}$ 时：平均等待 $15\text{ s}$，而中位等待时间 $F^{-1}(0.5) = \frac{\log 2}{\lambda}$ 为 $10.4\text{ s}$。

<!--en:1ac8de18-->
::: {.slide title="无记忆性、Gamma 等待时间与采样"}

<!--en:cf2d394f-->
[连续时间事件流验证]{.kicker}

<!--en:456df775-->
- **无记忆性**：已等待的时间 $s$ 不提供关于剩余等待时间 $t$ 的任何信息：
  $$P(T > s + t \mid T > s) = \frac{P(T > s + t)}{P(T > s)} = \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}} = e^{-\lambda t} = P(T > t)$$

<!--en:16ff41d5-->
- **第 $k$ 次到达时间（$T_k \sim \mathrm{Gamma}(k, \lambda)$）**：因 $T_k > t \iff N(t) \le k - 1$，对 $\sum_{j=0}^{k-1} e^{-\lambda t}\frac{(\lambda t)^j}{j!}$ 求导并裂项相消得 **Gamma 密度** $p(t) = \frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$，均值 $\frac{\alpha}{\beta}$，方差 $\frac{\alpha}{\beta^2}$。

<!--en:b7421a70-->
- **逆变换采样（$T = -\log(1 - U)/\lambda$）**：对 $U \in [0, 1)$ 写作 $1 - U$ 可防止出现 $-\log(0) = \infty$：

<!--en:19f004aa-->
::: {.slide title="连续均匀分布"}

<!--en:27d66424-->
[常值密度与矩]{.kicker}

<!--en:25a1fdc5-->
- **中心化求方差**：将 $[a, b]$ 平移到 $[-c, c]$（$c = (b-a)/2$）得 $\mathrm{Var}(X) = \int_{-c}^c \frac{y^2}{2c}\,dy = \frac{c^2}{3} = \frac{(b-a)^2}{12}$。

<!--en:45814418-->
- **关键基准**：$U(0, 1)$ 的方差为 $1/12$；$U(-\sqrt{3}, \sqrt{3})$ 的均值为 $0$、单位方差为 $1$。

<!--en:29240674-->
::: {.slide title="从二项比值到高斯抛物线"}

<!--en:6de538bf-->
[de Moivre–Laplace 推导]{.kicker}

<!--en:74154de4-->
$\mathrm{Binomial}(n, p)$ 在均值 $np$ 附近呈什么形状？令 $q = 1 - p$，用距均值的偏移 $x$ 表示计数 $k = np + x$，并对相邻比值取对数、应用 $\log(1 + \epsilon) \approx \epsilon$：

<!--en:35623e71-->
- **线性斜率 $\implies$ 抛物线对数概率**：因 $x$ 每增加一单位使 $\log P$ 变化 $-\frac{x}{npq}$，累加步长即积分为抛物线 $\log P(X = np + x) \approx C - \frac{x^2}{2npq}$，即 $P(X = np + x) \approx \frac{1}{\sqrt{2\pi npq}}e^{-x^2/(2npq)}$：

<!--en:a23c295f-->
::: {.slide title="高斯归一化常数、矩与平方损失"}

<!--en:3f337f25-->
[极坐标积分技巧]{.kicker}

<!--en:8e47c401-->
为归一化标准高斯密度 $\phi(y) = \frac{1}{\sqrt{2\pi}}e^{-y^2/2}$，我们将 $I = \int_{-\infty}^\infty e^{-x^2/2}\,dx$ 平方化为二重积分，再换到极坐标 $(x, y) = (r\cos\theta, r\sin\theta)$（$dx\,dy = r\,dr\,d\theta$）：

<!--en:44758ccc-->
- **分部积分证单位方差（$u = x, dv = xe^{-x^2/2}dx$）**：
  $$\int_{-\infty}^{\infty} x^2 \phi(x)\,dx = \frac{1}{\sqrt{2\pi}}\left(\bigl[-xe^{-x^2/2}\bigr]_{-\infty}^{\infty} + \int_{-\infty}^{\infty} e^{-x^2/2}\,dx\right) = 0 + 1 = 1$$

<!--en:35df7c38-->
- **一般高斯 $X = \mu + \sigma Y \sim \mathcal{N}(\mu, \sigma^2)$**：变量替换得 $p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$，其负对数似然 $-\log p(y \mid \hat{y}) = \frac{(y - \hat{y})^2}{2\sigma^2} + \frac{1}{2}\log(2\pi\sigma^2)$ 正是**平方误差损失**。

<!--en:2b65336f-->
::: {.slide title="中心极限定理实战"}

<!--en:bc50bf4c-->
[标准化和的普适收敛]{.kicker}

<!--en:fe29a608-->
- **中心极限定理（CLT）**：对*任意*具有均值 $\mu$ 与有限方差 $0 < \sigma^2 < \infty$ 的独立同分布序列 $X_1, X_2, \dots$，标准化和 $S_n = \sum_{i=1}^n X_i$ 依分布收敛于 $\mathcal{N}(0, 1)$：
  $$\lim_{n \to \infty} P\!\left(\frac{S_n - n\mu}{\sigma\sqrt{n}} \le y\right) = \Phi(y) = \int_{-\infty}^y \phi(u)\,du$$

<!--en:cd32a8f3-->
- **目睹均匀分布变为高斯分布**：单个 $U(0, 1)$（$n=1$）是平坦矩形；$n=2$ 为三角形；到 $n=8$ 和 $n=32$ 时，标准化和在视觉上已与 $\phi(y)$ 难分彼此。

<!--en:5fb95017-->
- **为何方差有限不可或缺**：Cauchy 抽样（$\sigma^2 = \infty$）在求平均下永不收敛。

<!--en:8d930244-->
::: {.slide title="Laplace 分布、L1 损失与重尾"}

<!--en:c946b0c7-->
[随机符号乘以指数变量]{.kicker}

<!--en:4cce817e-->
- **构造**：将独立的均匀随机符号 $S \in \{\pm 1\}$ 乘以指数变量 $E \sim \mathrm{Exp}(1/b)$ 再平移 $\mu$，得 $X = \mu + SE \sim \mathrm{Laplace}(\mu, b)$：
  $$p(x) = \frac{1}{2b}\exp\!\left(-\frac{|x - \mu|}{b}\right)$$

<!--en:ec09f75f-->
- **由 $X = \mu + SE$ 求矩**：因 $S^2 = 1$ 且 $\mathbb{E}[S] = 0$，有 $\mathbb{E}[X] = \mu$、$\mathrm{Var}(X) = \mathbb{E}[E^2] = 2b^2$。

<!--en:f5c419c5-->
- **在深度学习中的作用**：
  - 负对数密度即 **$L_1$ / MAE 损失** $|y - \hat{y}|/b$（由对异常值稳健的样本中位数最小化）。
  - 作为权重先验，给出 **LASSO $\ell_1$ 正则化** $\|\mathbf{w}\|_1$。

<!--en:9c7f896b-->
::: {.slide title="模拟对比 Laplace 与高斯的尾部质量"}

<!--en:a7c77eb4-->
[3σ 之外高出五倍的概率质量]{.kicker}

<!--en:bfbc0379-->
在匹配方差 $\sigma^2 = 2b^2$ 下，Laplace 尾部按 $e^{-|x|/\sigma \cdot \sqrt{2}}$ 而非 $e^{-x^2/(2\sigma^2)}$ 衰减，使 $3\sigma$ 之外的概率达到 $P(|X - \mu| > 3\sigma) = e^{-3\sqrt{2}} \approx 1.43\%$，对比高斯的 $0.27\%$（厚重 $5.3\times$）：

<!--en:9164cba8-->
**为何平方损失对异常值敏感**：对一个 $10\sigma$ 异常值，高斯 NLL 施加 $\frac{1}{2}(10)^2 = 50$ 的惩罚，而 Laplace NLL 仅施加 $10\sqrt{2} \approx 14.1$ 且梯度恒有界 $\pm 1/b$。

<!--en:44c3b3bf-->
::: {.slide title="多元高斯分布与特征椭球"}

<!--en:ecbd6f93-->
[相关随机向量的几何]{.kicker}

<!--en:be38eb99-->
- $\mathbb{R}^d$ 中具有对称正定协方差 $\boldsymbol{\Sigma} \succ \mathbf{0}$ 的向量 $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ 的密度为：
  $$p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)$$

<!--en:b106d2f5-->
- **谱对角化**：写出 $\boldsymbol{\Sigma} = \mathbf{V}\mathrm{diag}(\gamma_1, \dots, \gamma_d)\mathbf{V}^\top$ 并旋转到 $\mathbf{u} = \mathbf{V}^\top(\mathbf{x} - \boldsymbol{\mu})$，可将指数解耦为独立的一维高斯：
  $$(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu}) = \sum_{i=1}^d \frac{u_i^2}{\gamma_i}$$

<!--en:32141a56-->
- **贯穿算例 $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$**：特征向量 $\mathbf{v}_{1,2} = \frac{1}{\sqrt{2}}(1, \pm 1)^\top$ 对应特征值 $\gamma_1 = 3, \gamma_2 = 1$（倾角 $45^\circ$、半轴比 $\propto \sqrt{3} : 1$ 的椭圆）。

<!--en:a6967033-->
::: {.slide title="线性映射与 Cholesky 重参数化"}

<!--en:35e909a0-->
[仿射封闭性与相关向量采样]{.kicker}

<!--en:8194fac0-->
**命题（仿射封闭性）**：若 $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ 在 $\mathbb{R}^d$ 中且 $\mathbf{A} \in \mathbb{R}^{m \times d}$ 满行秩（$m \le d$），则

<!--en:b9c84239-->
- **借助 Cholesky 分解（$\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$）采样**：抽取标准正态噪声 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ 并令 $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$，其中 $\mathbf{L}$ 为下三角矩阵（$\mathbf{L}\mathbf{I}\mathbf{L}^\top = \boldsymbol{\Sigma}$）。对 $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$，$\mathbf{L} = \begin{pmatrix}\sqrt{2} & 0 \\ 1/\sqrt{2} & \sqrt{3/2}\end{pmatrix}$。

<!--en:b91e9ff2-->
- **VAE 重参数化技巧**：因为对固定 $\mathbf{z}$，$\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$ 关于 $\boldsymbol{\mu}$ 与 $\mathbf{L}$ 可微，梯度可以干净地穿过随机高斯层反向传播。

<!--en:5ee5b552-->
::: {.slide title="高斯条件化即线性回归"}

<!--en:119817a3-->
[正交残差技巧与 Schur 补]{.kicker}

<!--en:c90005d8-->
将 $\mathbf{x} = (\mathbf{x}_1, \mathbf{x}_2)$ 按均值 $(\boldsymbol{\mu}_1, \boldsymbol{\mu}_2)$ 与分块协方差 $\boldsymbol{\Sigma} = \begin{pmatrix}\boldsymbol{\Sigma}_{11} & \boldsymbol{\Sigma}_{12} \\ \boldsymbol{\Sigma}_{21} & \boldsymbol{\Sigma}_{22}\end{pmatrix}$ 分块。取回归矩阵 $\mathbf{B} = \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}$ 使残差 $\mathbf{r} = \mathbf{x}_1 - \mathbf{B}\mathbf{x}_2$ 与 $\mathbf{x}_2$ 不相关：

<!--en:c7847108-->
- 因 $\mathbf{x}_1 = \mathbf{r} + \mathbf{B}\mathbf{x}_2$ 且 $\mathbf{r} \perp \mathbf{x}_2$，以 $\mathbf{x}_2$ 为条件只是把 $\mathbf{r}$ 平移 $\mathbf{B}\mathbf{x}_2$，得 $\mathbf{x}_1 \mid \mathbf{x}_2 \sim \mathcal{N}(\boldsymbol{\mu}_{1\mid 2}, \boldsymbol{\Sigma}_{1\mid 2})$：
  $$\boldsymbol{\mu}_{1\mid 2} = \boldsymbol{\mu}_1 + \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2), \qquad \boldsymbol{\Sigma}_{1\mid 2} = \boldsymbol{\Sigma}_{11} - \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}\boldsymbol{\Sigma}_{21}$$

<!--en:672eaee2-->
- **贯穿算例（$x_2 = 2$，$B = 1/2$）**：$x_1 \mid x_2 = 2 \sim \mathcal{N}\!\left(0 + \frac{1}{2}(2),\ 2 - \frac{1^2}{2}\right) = \mathcal{N}\!\left(1,\ \frac{3}{2}\right)$：

<!--en:2af70ca3-->
::: {.slide title="概念检验：Poisson 等待时间、CLT 与条件化"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:10d327ba-->
用三道分布目录中的计算检验直觉：

<!--en:7d8a7109-->
1. **Poisson 计数与指数等待时间**：请求以每分钟 $\lambda = 4$ 的 Poisson 速率到达。寂静一分钟（$0$ 个请求）的概率是多少？等待下一个请求超过 $30$ 秒（$t = 0.5\text{ min}$）的概率是多少？

<!--en:77c42351-->
2. **二元高斯条件化**：设 $(X_1, X_2)$ 联合服从均值为 $\mathbf{0}$ 的高斯分布，单位方差 $\Sigma_{11} = \Sigma_{22} = 1$，相关系数 $\rho \in (-1, 1)$。条件分布 $X_1 \mid X_2 = x_2$ 是什么？

<!--en:cb72c487-->
3. **为何联合高斯性重要**：若 $Z \sim \mathcal{N}(0, 1)$ 且 $S \in \{\pm 1\}$ 为均匀随机符号，$Z$ 与 $Y = SZ$ 的边缘分布都是 $\mathcal{N}(0, 1)$ 且 $\mathrm{Cov}(Y, Z) = 0$。为什么 $Y \mid Z = 2$ 不服从 $\mathcal{N}(0, 1)$？

<!--en:557b98b6-->
**解答**：

<!--en:276a51a7-->
1. $P(N(1) = 0) = \mathbf{e^{-4} \approx 0.0183}$。等待超过 $t = 0.5\text{ min}$ 即事件 $N(0.5) = 0$，概率为 $e^{-4(0.5)} = \mathbf{e^{-2} \approx 0.1353}$。

<!--en:396a46e8-->
2. 此处 $B = \Sigma_{12}\Sigma_{22}^{-1} = \rho$，因此 **$X_1 \mid X_2 = x_2 \sim \mathcal{N}(\rho x_2,\ 1 - \rho^2)$**。注意条件方差 $1 - \rho^2$ 完全不依赖观测值 $x_2$。

<!--en:2ab5d2ab-->
3. $(Y, Z)$ **并非联合高斯**（全部质量落在两条直线 $y = \pm z$ 上）。给定 $Z = 2$ 时，$Y$ 只能以各 $1/2$ 的概率取 $+2$ 或 $-2$。

<!--en:67b33aaf-->
::: {.slide title="小结：离散概率分布"}

<!--en:ef6e3502-->
[核心要点（上）]{.kicker}

<!--en:943ea4fc-->
| 分布 | PMF $P(X = k)$ | 均值 $\mathbb{E}[X]$ | 方差 $\mathrm{Var}(X)$ | 深度学习与建模作用 |

<!--en:b9c61cb7-->
| **$\mathrm{Bernoulli}(p)$** | $p^x(1-p)^{1-x}$，$x \in \{0,1\}$ | $p$ | $p(1-p)$ | 二分类与二元交叉熵 |

<!--en:48830141-->
| **$\mathrm{Binomial}(n, p)$** | $\binom{n}{k}p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | $n$ 样本测试集上的正确预测数 |

<!--en:336d67b6-->
| **$\mathrm{Poisson}(\lambda)$** | $\lambda^k e^{-\lambda}/k!$，$k \ge 0$ | $\lambda$ | $\lambda$ | 罕见事件到达计数与计数回归 |

<!--en:fd11187a-->
| **$\mathrm{Categorical}(\mathbf{p})$** | $p_k = e^{z_k}/\sum_j e^{z_j}$ | $\mathbf{p}$（独热） | $\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ | 多分类 softmax 与 LLM 词元预测 |

<!--en:6ef7d960-->
| **$\mathrm{Multinomial}(n, \mathbf{p})$** | $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$ | $n\mathbf{p}$ | $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$ | 词袋直方图与类别计数统计 |

<!--en:6786601f-->
| **$\mathrm{Unif}\{1, \dots, n\}$** | $1/n$ | $\frac{n+1}{2}$ | $\frac{n^2 - 1}{12}$ | 随机小批量索引与打乱 |

<!--en:57f100db-->
::: {.slide title="小结：连续概率分布"}

<!--en:5327d7c2-->
[核心要点（下）]{.kicker}

<!--en:3025ad6c-->
| 分布 | 密度 $p(x)$ | 均值 $\mathbb{E}[X]$ | 方差 $\mathrm{Var}(X)$ | 深度学习与建模作用 |

<!--en:2e59a659-->
| **$\mathrm{Exp}(\lambda)$** | $\lambda e^{-\lambda t}$（$t \ge 0$） | $1/\lambda$ | $1/\lambda^2$ | 无记忆的到达间隔等待时间 |

<!--en:812c730e-->
| **$\mathrm{Gamma}(\alpha, \beta)$** | $\frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$（$t > 0$） | $\alpha/\beta$ | $\alpha/\beta^2$ | $\alpha$ 次等待之和；速率的共轭先验 |

<!--en:3a1d254b-->
| **$\mathrm{Unif}(a, b)$** | $[a, b]$ 上 $\frac{1}{b-a}$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ | 逆变换采样的基础随机数源 |

<!--en:64f79db8-->
| **$\mathcal{N}(\mu, \sigma^2)$** | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | CLT 极限、平方误差损失与权重初始化 |

<!--en:b5df4e2b-->
| **$\mathrm{Laplace}(\mu, b)$** | $\frac{1}{2b}e^{-\|x-\mu\|/b}$ | $\mu$ | $2b^2$ | 稳健 $L_1$ / MAE 损失与 LASSO $\ell_1$ 稀疏性 |

<!--en:b93e8bfa-->
| **$\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$** | $(2\pi)^{-d/2}\|\boldsymbol{\Sigma}\|^{-1/2}e^{-\frac{1}{2}\|\mathbf{x}-\boldsymbol{\mu}\|_{\boldsymbol{\Sigma}^{-1}}^2}$ | $\boldsymbol{\mu}$ | $\boldsymbol{\Sigma}$ | VAE Cholesky 重参数化与 GP 条件化 |
