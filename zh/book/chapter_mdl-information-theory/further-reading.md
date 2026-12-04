<!--en:7902ddfd-->
# 延伸阅读

<!--en:cb8b64be-->
本章正文聚焦于能够清晰证明并在小例子上检验的结论。下面每篇短注都从对应小节停步之处接续，涵盖未纳入主线的相邻主题。若时间有限，建议先读日常实践中最常直接遇到的三个主题：模型校准、缩放定律中的不可约损失常数，以及互信息估计量的偏差–方差权衡。返还比特编码也值得一读，只因这个技巧实在太过巧妙。信道容量与信息几何可以稍后再看，本书后续内容均不依赖本页。

<!--en:198fec87-->
## 熵与损失

<!--en:50387741-->
### 训练后的校准

<!--en:b874e174-->
原则上，最小化总体对数损失能够还原真实的条件类别概率（:numref:`subsec_mdl-irreducible-loss`），而真实条件概率天然是校准的。然而，训练好的神经网络很少停在那个最优点上。正如 :citet:`Guo.Pleiss.Sun.Weinberger.2017` 著名地观察到的，现代网络往往偏向同一方向犯错：过度自信。独热训练标签是罪魁祸首之一——因为它们奖励把获胜类别的对数几率推得比其余类别无限高（:numref:`sec_mdl-information_theory`），一旦网络完美分类训练集，继续降低损失的唯一办法就是把对数几率越拉越远。在训练后期，同一批作者观察到留出对数损失开始反弹，尽管留出分类错误率保持平稳：网络正在对其概率估计而非分类决策过拟合。温度缩放（:numref:`sec_classification`）只需在留出验证集上拟合单个标量就能修复大部分问题——它正是蒸馏中所用的同一温度参数，在这里被用来软化过度自信的预测。

<!--en:231481ef-->
这类事后重校准最多能走多远？记 $\bar{\mathbf{p}}(\mathbf{q})$ 为模型输出概率向量 $\mathbf{q}$ 的所有输入上的实际经验类别频率。既然任何交叉熵都分解为熵加 KL 散度，在每个预测向量 $\mathbf{q}$ 处条件地应用这一恒等式，即可把留出对数损失拆为两项：

<!--en:9284eb3f-->
第一项以奈特为单位度量失准程度：它为零当且仅当事件实际发生的频率与模型预测概率宣称的一致。第二项则是即便已知模型预测后关于真实标签仍剩余的不确定性。对预测概率作任何事后重映射都能把第一项推向零，但永远无法降低第二项。温度缩放只是这类重映射的一个单参数族，简洁优雅，不过单个标量无法修好在部分类别过度自信、在另一些类别信心不足的模型。更一般地，每一种恰当评分规则都容许类似的“散度项 + 熵项”分解 :cite:`Gneiting.Raftery.2007`。

<!--en:e798f114-->
### 相对于参考测度的熵

<!--en:dd615881-->
在 :numref:`subsec_mdl-differential-entropy` 中我们见过微分熵的一个尴尬怪癖：把单位从米换成厘米会把它抬高 $\ln 100$。相比之下，KL 散度纹丝不动，因为比值里的两个密度按同一因子缩放。我们可以将熵对照某个参考密度 $m$ 来度量，定义 $-\int p \log(p/m)\,dx = -D_{\textrm{KL}}(p\|m)$，从而赋予熵同样的坐标不变性。普通微分熵 $h$ 只是随手选取的单位下 $m = 1$ 的特例。由于每米为 1 的均匀密度与每厘米为 1 的均匀密度并非同一测度，那 $\ln 100$ 的平移其实是一次隐藏的参考测度变更。:citet:`Jaynes.1968` 将这一相对形式推导为网格不断加密时离散熵的极限；有了它，最大熵原理呈现出自然表述：“在约束允许的范围内，尽可能贴近参考测度。”在相差一个负号的意义下，变分自编码器中的 KL 惩罚（:numref:`subsec_mdl-variational-bottleneck`）正是以先验充当 $m$ 的此类熵，这正是它在潜在空间光滑重参数化下保持不变的原因。

<!--en:0b7a4e8f-->
## 编码与压缩

<!--en:ee8c3a56-->
### 无模型压缩

<!--en:ca28237f-->
:numref:`sec_mdl-coding-compression` 中的每种压缩器都依赖显式概率模型预测下一个符号。Lempel–Ziv 家族彻底抛弃了这一要求：LZ77 :cite:`Ziv.Lempel.1977` 用指向先前出现位置的短指针替换重复子串，而 LZ78 :cite:`Ziv.Lempel.1978` 在扫描文件时动态构建短语词典。令人惊叹的是，两种算法都是*通用的*（universal）：对任意平稳遍历信源（粗略而言，单条长样本就能揭示其长期统计特性的信源），尽管事先未告知任何信源信息，它们的平均码长随文件增长都趋近于真实熵率。但在实践中，收敛到该极限的速度较慢。在《时光机器》上，`zlib`（将 LZ77 与 Huffman 编码结合）消耗每字符 $2.84$ 比特，而 :numref:`subsec_mdl-lm-compressor` 中根据前三个字符预测当前字符的简单计数模型就已降到 $2.55$。

<!--en:7e225c8f-->
### 返还比特编码

<!--en:1bdf9c43-->
像变分自编码器这样的隐变量模型不能直接驱动 :numref:`subsec_mdl-arithmetic-coding` 的算术编码器。编码器需要精确的边缘概率 $p(x)$，而模型只给出由近似后验 $q(z \mid x)$ 构造的 $\log p(x)$ 下界 ELBO（:numref:`sec_mdl-latent-em-elbo`）。出人意料的是，借助一条精妙的对偶性，这一下界依然对应一个可达到的文件长度：解码一条压缩比特流在数学上等价于采样。如果你把随机比特喂给为 $q(z \mid x)$ 设计的解码器，它会消耗大约 $\log_2 1/q(z \mid x)$ 比特并输出一个采自 $q$ 的潜变量样本 $z$。

<!--en:aedd0e83-->
*返还比特编码*（bits-back coding）将这一观察变成实用方案。假设发送方已有一份存有先前数据点的压缩文件；因为良好的压缩消除了冗余，该文件末尾的比特看起来与随机抛硬币无异。要编码新数据点 $x$，发送方先从文件末尾借出 $\log_2 1/q(z \mid x)$ 比特，用 $q(z \mid x)$“解码”它们得到一个潜变量 $z$；随后用 $p(x \mid z)$ 编码 $x$、用先验 $p(z)$ 编码 $z$，将两者追加到文件末尾。解包 $x$ 时，接收方逆序操作：先从先验解码 $z$，再从 $p(x \mid z)$ 解码 $x$，最后用 $q(z \mid x)$ *重新编码* $z$，把借出的比特原封不动放回原处。总体来看，文件增长了 $\log_2 1/p(x \mid z) + \log_2 1/p(z)$ 比特、缩短了 $\log_2 1/q(z \mid x)$ 比特，因此在 $q$ 下的期望净增长恰好是负 ELBO。由于接收方必须按后进先出顺序撤销发送方的操作，底层编码器必须像栈一样工作。返还比特论证本身可追溯至 :citet:`Wallace.1990` 与 :citet:`Hinton.Van-Camp.1993`，:citet:`Frey.Hinton.1997` 在表现如队列的传统算术编码之上构建了第一个可运行编码器。非对称数字系统（asymmetric numeral systems）:cite:`Duda.2013` 天然基于栈，:citet:`Townsend.Bird.Barber.2019` 借此演示了用小型变分自编码器以紧贴负 ELBO 的码率压缩 MNIST。

<!--en:71f3fe1f-->
### 超越两段式编码的描述长度

<!--en:90b82ad3-->
:numref:`subsec_mdl-mdl` 中的两段式编码以选定精度显式编码模型参数，使总描述长度对参数空间的离散化粒度敏感。*顺序编码*（prequential code）根本不发送任何参数，而是用此前见过的点拟合出的模型来编码下一个数据点——正如 :numref:`subsec_mdl-lm-compressor` 中的自适应计数模型——从而把学习模型的代价直接吸收进数据码长。:citet:`Blier.Ollivier.2018` 用顺序编码压缩深度神经网络的训练标签，得到了远短于两段式编码或变分编码（对网络权重应用返还比特编码）的码长；按这种方式衡量，哪怕严重过参数化的网络也能压缩其标签。:citet:`Grunwald.2007` 系统发展了顺序编码与归一化最大似然（相对于事后选出的类内最优模型最小化最坏情况遗憾的编码）。将这一压缩视角推向理论极致便通向 Kolmogorov 复杂度——输出该数据的最短计算机程序的长度——它统一了所有这些思想，只是以不可计算而闻名 :cite:`Li.Vitanyi.2019`。

<!--en:aa0d5d2d-->
### 缩放定律中的常数项

<!--en:8c0f0f75-->
在 :numref:`sec_scaling-laws` 中，跨多个规模的语言模型留出损失被建模为一个常数 $E$ 加上两项幂律，一项随参数量衰减，另一项随训练词元数衰减 :cite:`hoffmann2022training`。人们很容易把 $E$ 读作自然文本的真实熵，而在最理想情形下 $E$ 确实对应每词元熵率（:numref:`subsec_mdl-entropy-rate`），即任何期望损失都无法跌破的下界。但实践中 $E$ 只是从远高于它的各损失值外推拟合出的回归常数，并非对熵率的直接测量。:citet:`kaplan2020scaling` 的早期工作拟合类似缩放曲线时甚至未加常数项——这种近似在规模足够大时必然失效，因为损失无法跌破熵下界。同样要记住 $E$ 是按词元度量的：不同分词器下拟合出的常数必须先换算为每字节比特数（:numref:`subsec_bits-per-byte`）才能直接比较。

<!--en:91d5bbee-->
## 比较分布

<!--en:41aa6e51-->
### Rényi 散度与隐私

<!--en:e2855dc6-->
反复运行一个随机化算法时，它会泄露多少关于单条训练记录的信息？差分隐私将这种泄露形式化为算法在仅相差这一条记录的两个数据集上输出分布之间的散度。由于差分隐私 SGD 在每一步梯度更新中注入噪声并迭代数千次，我们需要一种在独立步骤间干净组合的散度。$\alpha$ 阶 Rényi 散度 :cite:`Renyi.1961`

<!--en:09037f16-->
正好具备这一性质。注意对数位于求和*外部*，而 f-散度把凸函数施加在求和内部。因为求和在独立坐标上可分解，对数便将乘积转化为和，因此 $D_\alpha$ 在独立步骤上干净可加——与 KL 散度一样，而不同于 $\chi^2$ 散度或全变差距离。Rényi 差分隐私 :cite:`Mironov.2017` 为单步加噪更新界定 $D_\alpha$，再将该界累加到整个训练过程。虽然 KL 散度同样跨步可加，但它只在平均意义下控制对数密度比 $\log(p(x)/q(x))$。由于 $D_\alpha$ 随 $\alpha$ 单调递增，从 $\alpha \to 1$ 时的 KL 散度平滑插值到 $\alpha \to \infty$ 时的最坏情况对数比，选取更大的阶数 $\alpha$ 同时也能防范罕见的高泄露输出。:citet:`Van-Erven.Harremoes.2014` 系统整理了这些极限与不等式，而 :numref:`sec_mdl-divergences-distances` 的练习 :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d 将 $D_\alpha$ 与 $\alpha$-散度联系起来。

<!--en:61740827-->
### 信息几何

<!--en:ca692b58-->
在 :numref:`sec_mdl-divergences-distances` 中，简短的 泰勒展开表明 $q_{\boldsymbol\theta + \mathbf{h}}$ 与 $q_{\boldsymbol\theta}$ 之间的任意光滑 f-散度在二阶上都退化为 Fisher 信息矩阵的二次型 $\tfrac12 f''(1)\, \mathbf{h}^\top \mathbf{I}(\boldsymbol\theta)\, \mathbf{h}$。这乍看像代数巧合，但 Chentsov 定理表明它绝不可能是其他结果。正定二次型为每个无穷小步长 $\mathbf{h}$ 赋予长度，将分布空间化为黎曼流形（度量局部步长，而 :numref:`sec_mdl-what-is-a-divergence` 中的度量刻画两个分布间的全局距离）。对有限集上的分布，Chentsov 证明在相差正常数倍的意义下，Fisher 信息是*唯一*在用充分统计量替代原始数据时保持不变的黎曼度量 :cite:`Cencov.1982`。每一种 f-散度都共享这种不变性：既然无需知道 $\boldsymbol\theta$ 即可从充分统计量重采样出数据，:numref:`subsec_mdl-f-div-data-processing` 的数据处理不等式在两个方向上同时适用，迫使等号成立。因此，任何光滑 f-散度的局部二次近似都必须是 Fisher 信息的倍数。沿着以这种几何度量步长的梯度方向更新即得自然梯度——K-FAC 用每层一个 Kronecker 积加以近似（:numref:`subsec_mdl-preconditioning-ladder`），而 :numref:`sec_ppo` 的 KL 信赖域在二阶上正是这一度量下的球。:citet:`Amari.2016` 全面发展了这一几何视角，展示了如何将最大似然与 EM 算法的两步（:numref:`sec_mdl-latent-em-elbo`）理解为正交投影。

<!--en:e66547a1-->
### Sinkhorn 散度与切片 Wasserstein

<!--en:ae9603d6-->
把最优传输距离转化为高维小批量上的实用损失会遭遇两道障碍：计算代价与统计偏差。熵正则化（:numref:`subsec_mdl-sinkhorn`）解决了计算问题，却引入了微妙偏差：一个分布到自身的正则化传输代价严格非零，因此最小化它的模型往往会收缩到比数据更窄的分布。:numref:`sec_mdl-test-functions-transport` 练习 :exref:`ex_mdl-divergences-distances-sinkhorn-divergences` 中的 Sinkhorn 散度通过减去两个自传输代价的平均修复了这一点。在这道练习之外，还有一条使其成为可靠训练目标的定理：在有界域上，以欧氏距离或其平方为底层代价，Sinkhorn 散度非负、为零当且仅当两个分布一致，且收敛到零当且仅当模型依分布收敛于数据 :cite:`Feydy.Sejourne.Vialard.ea.2019`。

<!--en:04881087-->
*切片*（sliced）Wasserstein 距离走了截然不同的路线。若将两组高维样本投影到一条一维直线上，最优传输就退化为简单排序投影值（:numref:`sec_mdl-optimal-transport`）。对许多随机方向上的这一维代价取平均即得切片 Wasserstein 距离 :cite:`Bonneel.Rabin.Peyre.ea.2015`。在高维中的隐情在于，随机方向极少对准两个分布真正存在差异的子空间。为绕开这一点，:citet:`Deshpande.Zhang.Schwing.2018` 训练判别器提取有区分力的特征，并在学得的特征空间而非原始像素上计算切片 Wasserstein 距离。

<!--en:1f2dd48b-->
### Wasserstein GAN 中的 Lipschitz 评判器

<!--en:295af25a-->
:numref:`sec_mdl-optimal-transport` 中的 Kantorovich–Rubinstein 对偶在 1-Lipschitz 函数上优化，而普通神经网络并非天然满足这一约束。:numref:`sec_gan_objectives` 对比了施加该约束的三种主要方法（权重裁剪、谱规范化与梯度惩罚），:numref:`sec_gan_convergence` 则深入剖析了梯度惩罚。特别是，:citet:`Gulrajani.Ahmed.Arjovsky.ea.2017` 的惩罚项在真实样本与生成样本间随机插值的点上将评判器的梯度范数拉向 1，这反映了最优评判器沿连接匹配点的传输射线具有单位斜率的几何事实（:numref:`sec_mdl-test-functions-transport` 练习 :exref:`ex_mdl-test-functions-transport-optimal-critics`d）。

<!--en:7f1cebf5-->
### Stein 变分梯度下降

<!--en:bb75a17e-->
从仅通过分数 $s_Q$ 获知的分布 $Q$ 中采样，通常需要运行漫长的随机游走（:numref:`sec_mdl-scores`）。在 :numref:`sec_mdl-ksd` 中我们看到，核化 Stein 差异衡量样本分布 $P$ 离此类模型 $Q$ 有多远。Stein 变分梯度下降 :cite:`Liu.Wang.2016` 将这一差异转化为确定性算法，主动把一组粒子搬运向 $Q$。从分布为 $P$ 的任意初始点云出发，每个粒子 $y$ 沿如下速度场迈出小步：

<!--en:c2cab908-->
期望内部的两项扮演互补角色。第一项是 $y$ 附近分数的核加权平均，引导粒子爬坡走向更高概率密度区域；第二项是把 $y$ 推离邻居的排斥力，接管了 朗之万动力学中随机噪声的作用——没有它，所有粒子都会坍缩到同一个众数上。当归一化到 :numref:`sec_mdl-ksd` 中再生核希尔伯特空间的单位球上时，这一速度场正是 $D_{\textrm{KL}}(P\|Q)$ 的最速下降方向，以 $\|v\| = \mathrm{KSD}(P, Q)$ 的速率降低 KL 散度。令人惊叹的是，同一个 Stein 算子既充当拟合优度检验，又充当粒子传输规则。尽管粒子仍需迈出许多小步，但更新是确定性的且粒子协同散开，使该方法非常适合仅用几十个粒子近似后验——例如原论文中小型神经网络的权重。

<!--en:0e8ee723-->
## 互信息

<!--en:c8b9966a-->
### 逼近信道容量的编码

<!--en:5b7fc8fe-->
香农信道编码定理（:numref:`subsec_mdl-channel-capacity`）保证，在任何低于信道容量的速率下都能实现可靠通信，但其证明依赖随机码本，译码耗时呈指数级增长。从这一存在性定理走向实际硬件历经数十年。低密度奇偶校验（LDPC）码通过在稀疏因子图上传递消息实现高效译码，在实践中已非常接近信道容量 :cite:`Richardson.Urbanke.2008`。极化码（polar code）:cite:`Arikan.2009` 更进一步：它是首个经严格证明可在对称二元输入信道上达到信道容量的显式码族，对于码长 $n$，编码和译码都只需 $O(n \log n)$ 次运算。现代 5G 无线标准同时采用了这两类编码。

<!--en:4cf7227a-->
### 学习型有损压缩

<!--en:3a5bd207-->
在 :numref:`subsec_mdl-rate-distortion` 中，我们推导了高斯信源的精确率失真曲线。对于自然照片，率失真函数没有闭式解，因此任何学习型图像编解码器都只是位于这一未知前沿之上的实用工作点。:citet:`Balle.Laparra.Simoncelli.2017` 联合训练三个组件：编码器、解码器以及在量化潜在表示上定义学习概率分布的*熵模型*（entropy model）。由于取整几乎处处梯度为零，他们在训练时用加性均匀噪声替代量化。优化目标为最小化 $R + \lambda D$，其中码率 $R$ 是潜在表示在该熵模型下的算术编码长度（:numref:`sec_mdl-coding-compression`），$D$ 是解码图像的重构失真；改变 $\lambda$ 会选出斜率为 $-\lambda$ 的点，从而描出编解码器的率失真曲线。在后续工作中，:citet:`Balle.Minnen.Singh.ea.2018` 让熵模型以第二个更小的潜在变量——*超先验*（hyperprior）——为条件，捕捉图像复杂度的空间变化，在同等视觉质量下大幅降低了码率。

<!--en:4071a501-->
## 估计互信息

<!--en:9164835c-->
### 上界

<!--en:d22a5b6d-->
:numref:`sec_mdl-mi-estimation` 中推导的所有变分估计量都是互信息的*下界*。当你希望最大化共享信息时，下界很有用，但它无法保证学到的表示对本应舍弃的敏感或受保护属性只保留了*很少*的信息。要得到真正的上界，必须能访问条件密度 $p(z \mid x)$，随机编码器恰好能提供这一点。变分信息瓶颈（:numref:`subsec_mdl-variational-bottleneck`）就是这样一种上界，它使用固定的边缘近似 $r(z)$。对比对数比上界（CLUB）:cite:`Cheng.Hao.Dai.ea.2020` 则完全省去了 $r(z)$：它对小批量中配对样本的 $\log p(z \mid x)$ 取平均，再减去错配样本的平均值。当 $p(z \mid x)$ 是真实的编码器密度时，CLUB 在期望意义下构成上界。然而，对于表示与受保护属性之间，并不存在解析条件密度，只能用神经网络去拟合。此时上界成立的前提是：拟合出的条件分布在 KL 散度意义下比边缘分布乘积更接近真实联合分布——而没有一开始缺失的真实密度，这一条件本身也无法验证。

<!--en:5c8575b1-->
### 变分界的偏差与方差

<!--en:c8d02af2-->
即便给定精确的最优评判器，变分界仍面临尖锐的权衡：NWJ 在平均意义下无偏但方差很高，而 InfoNCE 方差低却存在 $\log N$ 的上限（:numref:`subsec_mdl-exact-critics`）。:citet:`Poole.Oord.Alemi.ea.2019` 引入单个混合参数在两个界之间平滑插值，让使用者可以在这一权衡上自由调节。更棘手的是，:citet:`Song.Ermon.2020b` 证明，方差爆炸是本质现象而非某一目标函数的缺陷：无论对 NWJ 界还是 Donsker–Varadhan 界，即便评判器精确无误，估计量方差也会随真实互信息呈指数级增长。他们提出的改进方法是对评判器的密度比进行裁剪，以引入偏差为代价来压低方差。简言之，现有补救措施都只是在方差与偏差之间转移误差，而无法将其消除。

<!--en:6ab2338b-->
由于真实数据的互信息真值几乎不可知，同一批作者提出了无需已知答案的自洽性合理性检查：可靠的估计量在给其中一个变量连结该变量的确定性函数时应保持不变，在将单个样本对 $(X, Y)$ 替换为两份独立副本时应翻倍。在图像数据集上，他们评估的标准估计量都未能通过这些基本检验。作为实用的经验法则，遇到若干奈特的互信息估计值时，务必先与批量大小的对数作比较，并仅在确认估计量在自己的数据上通过上述自洽性检查后再予以信任。

<!--en:161096d4-->
### 带噪网络与信息瓶颈视角

<!--en:9cf578d6-->
:numref:`subsec_mdl-compression-debate` 中的压缩之争源于 :citet:`Tishby.Zaslavsky.2015` 的提议：将神经网络各层绘制在信息瓶颈前沿（:numref:`sec_mdl-information-bottleneck`）上，该前沿刻画给定 $I(X; Z)$ 时可达的最大 $I(Y; Z)$。但正如我们在该节所见，这一想法存在数学障碍：对于接收连续输入的确定性网络，$I(X; Z)$ 在形式上是无穷大的，根本不存在有限的压缩曲线可供追踪。:citet:`Goldfeld.Berg.Greenewald.ea.2019` 通过向隐藏激活值注入微量高斯噪声使问题变得适定，从而让 $I(X; Z)$ 变为有限值。在这一带噪模型下，$I(X; Z)$ 在训练过程中确实会下降，作者指出这种下降源于几何聚类——同类的隐藏表示逐渐向彼此靠拢。他们认为，早期在确定性网络上用分箱法估计互信息时，真正捕捉到的正是这种聚类现象。

<!--en:e8db4f80-->
## 信息论综合学习资源

<!--en:f3e47eb0-->
**教材与专著**

<!--en:5d2dbe48-->
- [Elements of Information Theory — Cover & Thomas](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X)：经典研究生教材，从第一性原理出发系统推导熵、KL 散度（书中称为相对熵）、互信息及其链式法则，并涵盖信源编码、信道容量与率失真理论，与 :numref:`sec_mdl-information_theory`、:numref:`sec_mdl-coding-compression` 和 :numref:`sec_mdl-mutual-information` 配套。

<!--en:1c9c53df-->
- [Information Theory, Inference, and Learning Algorithms — David MacKay](https://www.inference.org.uk/mackay/itila/)：可在线免费获取，全书将信息论与机器学习融会贯通，其中关于符号编码与流编码（包括算术编码）的章节与 :numref:`sec_mdl-coding-compression` 配套。

<!--en:1fa9ddc6-->
- [Information Theory: From Coding to Learning — Polyanskiy & Wu](https://www.cambridge.org/9781108832908)：面向统计与机器学习的现代研究生教材，书中对 f-散度、变分表示和数据处理不等式的论述与 :numref:`sec_mdl-divergences-distances` 和 :numref:`sec_mdl-mutual-information` 配套；本书脱胎于可免费获取的 [MIT 6.441 讲义](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/)。

<!--en:4940a6ad-->
- [Computational Optimal Transport — Peyré & Cuturi](https://optimaltransport.github.io/book/)：面向数据科学介绍 Wasserstein 距离、熵正则化与 Sinkhorn 迭代，与 :numref:`sec_mdl-test-functions-transport` 的最优传输部分配套；全文也可以在 [arXiv](https://arxiv.org/abs/1803.00567) 获取。

<!--en:ae356d1b-->
- [The Minimum Description Length Principle — Peter Grünwald](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/)：通过两段码和通用码将统计学习发展为数据压缩理论，拓展了 :numref:`subsec_mdl-mdl` 的内容；核心思想也总结在一份[免费教程](https://arxiv.org/abs/math/0406077)中。

<!--en:b4a79945-->
**课程、教程与软件**

<!--en:912d6a39-->
- [Stanford EE376A Information Theory — Tsachy Weissman](https://web.stanford.edu/class/ee376a/)：通俗易懂的课程，附带公开的学生整理[讲义](https://web.stanford.edu/class/ee376a/files/scribes/lecture_notes.pdf)，涵盖熵、前缀码与典型集，与 :numref:`sec_mdl-information_theory` 和 :numref:`sec_mdl-coding-compression` 配套。

<!--en:268070ac-->
- [Visual Information Theory — Christopher Olah](https://colah.github.io/posts/2015-09-Visual-Information/)：直观的可视化入门文章，从码长逐步构建出熵、交叉熵和互信息，与 :numref:`sec_mdl-information_theory`、:numref:`sec_mdl-coding-compression` 和 :numref:`sec_mdl-mutual-information` 配套。

<!--en:ce625855-->
- [From GAN to WGAN — Lilian Weng](https://lilianweng.github.io/posts/2017-08-20-gan/)：清晰对比生成模型中的 KL、Jensen–Shannon 与 Wasserstein 损失，与 :numref:`sec_mdl-divergences-distances` 和 :numref:`sec_mdl-test-functions-transport` 相互呼应。

<!--en:bc259aa4-->
- [POT: Python Optimal Transport — Flamary et al.](https://pythonot.github.io/)：开源 Python 库，提供精确最优传输和熵正则化 Sinkhorn 迭代求解器，方便在你自己的数据集上计算 :numref:`sec_mdl-optimal-transport` 中的各类距离。

<!--en:13e6eab6-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/)：通俗教程，先解释分数函数为何能避开归一化常数以及分数匹配如何将其拟合到数据（涵盖 :numref:`sec_mdl-scores`），再进一步介绍采样与扩散模型。

<!--en:d63f4e40-->
**奠基性论文**

<!--en:ab57dafd-->
- [Language Modeling Is Compression — Delétang et al.](https://arxiv.org/abs/2309.10668)：将算术编码器与语言模型的下一词元概率相结合，正是 :numref:`subsec_mdl-lm-compressor` 演示的核心思想。

<!--en:6a1067d6-->
- [f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization — Nowozin et al.](https://arxiv.org/abs/1606.00709)：证明任意 f-散度均可通过其 Fenchel 共轭下界导出对抗训练目标，即 :numref:`sec_mdl-f-gan-dual` 的推导。

<!--en:ebed8555-->
- [A Kernel Two-Sample Test — Gretton et al.](https://jmlr.org/papers/v13/gretton12a.html)：提出最大均值差异及其无偏两样本估计量和相应假设检验，对应 :numref:`sec_mdl-ipm-mmd`。

<!--en:ac6b4748-->
- [Wasserstein GAN — Arjovsky et al.](https://arxiv.org/abs/1701.07875)：用 Wasserstein-1 距离替代 Jensen–Shannon 散度，使支撑集不重叠时梯度依然有效，与 :numref:`sec_mdl-optimal-transport` 配套。

<!--en:d6f3fa17-->
- [Estimation of Non-Normalized Statistical Models by Score Matching — Aapo Hyvärinen](https://jmlr.org/papers/v6/hyvarinen05a.html)：通过匹配模型与数据的对数密度梯度、再用分部积分消去未知数据分数来拟合未归一化模型，正是 :numref:`sec_mdl-scores` 的两个关键步骤。

<!--en:58989f40-->
- [A Kernelized Stein Discrepancy for Goodness-of-fit Tests — Liu, Lee & Jordan](https://proceedings.mlr.press/v48/liub16.html)：利用成对核函数求值检验样本是否来自仅知分数的模型，对应 :numref:`sec_mdl-ksd`。

<!--en:9c21094d-->
- [The Information Bottleneck Method — Tishby, Pereira & Bialek](https://arxiv.org/abs/physics/0004057)：提出压缩 $X$ 同时保留关于 $Y$ 的信息的问题框架，即 :numref:`sec_mdl-information-bottleneck` 的研究内容。

<!--en:a3fdafab-->
- [Estimating Mutual Information — Kraskov, Stögbauer & Grassberger](https://arxiv.org/abs/cond-mat/0305641)：利用最近邻距离估计连续变量的互信息，即 :numref:`subsec_mdl-ksg` 中的估计量，scikit-learn 的 [`mutual_info_regression`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html) 正基于此实现。

<!--en:9fed735f-->
- [On Variational Bounds of Mutual Information — Poole et al.](https://arxiv.org/abs/1905.06922)：在统一框架下整合 Barber–Agakov、Donsker–Varadhan、NWJ 与 InfoNCE 界并分析其偏差–方差权衡，与 :numref:`sec_mdl-mi-variational-bounds` 配套。

<!--en:e06d1664-->
- [Representation Learning with Contrastive Predictive Coding — van den Oord et al.](https://arxiv.org/abs/1807.03748)：提出作为互信息下界的 InfoNCE 损失用于自监督表示学习，对应 :numref:`sec_mdl-infonce`。

<!--en:e67f7d89-->
[讨论](https://d2l.discourse.group/t/36867)
