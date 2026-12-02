<!--en:cf1ba284-->
# 检验函数与最优传输

<!--en:ba6476bb-->
样本偏离数据的模型从 f-散度中学不到任何东西：在互不相交的支撑集上，该家族的每个成员都退化为常数（:numref:`sec_mdl-f-divergences`），而常数的梯度为零。这一诊断来自一个极端例子——两个点质量。真实分布通常具有展宽：两个高斯分布处处重叠，因为它们的尾部永不归零。一点点重叠能把梯度救回来吗？此外，f-散度还给我们留下了实践负担：因为它们依赖原始样本并不提供的密度比 $p/q$，我们不得不专门训练一个评判器网络来估计散度（:numref:`sec_mdl-f-gan-dual`）。我们能否仅凭样本、完全不需要评判器就比较两个分布？

<!--en:72dc0f38-->
为了用数字回答第一个问题，设数据分布为 $P = \mathcal{N}(0, 1)$，模型为 $Q = \mathcal{N}(d, 1)$——同一条钟形曲线平移 $d$ 个标准差，其中 $d$ 是模型的唯一参数。下面在导入所需库之后，我们在这对分布上计算 :numref:`tab_mdl-point-mass-table` 中的五种比较度量及其关于 $d$ 的斜率（即模型在训练中收到的梯度）。代码所用的公式在上一节与本节推导；眼下只需关注打印出的数字，下文我们将称其为开篇表格。

<!--en:5c8f20c6-->
当两个高斯分布相距半个标准差时，五条斜率都落在 $0.1$ 到 $1$ 之间，因此任一目标都能有效训练模型。然而到了 $d = 8$，Jensen–Shannon 散度已在 $0.693$ 处饱和，全变差已在 $1.000$ 处饱和（正是我们在不相交点质量上见过的常数 $\log 2$ 与 $1$），两者的斜率都跌到了约 $10^{-4}$。重叠的尾部没能拯救它们。KL 散度仍有等于 $d$ 本身的健康斜率，但这仅仅因为高斯模型给每个数据点赋予了正密度；样本落在低维曲面上的隐式生成器根本没有这种密度。于是只剩下在点质量上仍保留信息的两种距离：$\textrm{MMD}^2$ 起初增长，但到 $d = 8$ 时停滞于 $1.155$，斜率低于 $10^{-4}$；唯有 $W_1$ 始终保持线性，在任意间距下都等于 $d$ 且斜率恒为 $1$。

<!--en:2ac64249-->
MMD 与 $W_1$ 都不依赖密度比 $p/q$。相反，MMD 比较 $P$ 与 $Q$ 对一类函数*取平均*的方式：平均值可以直接从样本估计，而函数类的选择决定了两个分布相距多远时仍能产出有效信号。$W_1$ 则源自一个几何问题：要把一个分布重塑为另一个分布，概率质量必须搬运多远？令人意外的是，它同样等价于平均值的比较。本节其余部分围绕两条结果展开：在一组固定特征上，平均值比较有闭式解，无需训练辅助网络；与此同时，搬运质量的最小代价等于斜率不超过 1 的函数上的最大平均值差距，这正是 Wasserstein GAN（:numref:`sec_gan_objectives`）背后的对偶性。通篇用 $P$ 表示数据、$Q$ 表示模型，并在实轴上使用具体算例。

<!--en:acd77795-->
## 积分概率度量与 MMD

<!--en:c14a36c7-->
### 检验函数类

<!--en:58935604-->
全变差是真正的度量，但在开篇表格中依然趋平。它的变分形式既解释了原因，也指出了修补之道：全变差是 $P$ 与 $Q$ 在任意事件 $A$ 的概率上的最大分歧（:numref:`sec_mdl-tv-pinsker`），即 $\textrm{TV}(P, Q) = \sup_A |P(A) - Q(A)|$。因为事件概率不过是其示性函数的期望，全变差就是在一类函数上取两个平均值之差的上确界。没有任何理由强迫我们把自己局限于示性函数。给定任意一类*检验函数*（test function）$g$ 的集合 $\mathcal{G}$，**积分概率度量**（integral probability metric，IPM）:cite:`Muller.1997` 定义为

<!--en:9e6ee49b-->
把 $\mathcal{G}$ 想象成一组审计员，每人给空间中的点打分；IPM 报告的是任意一位审计员所能揭露的最大平均分差距。我们考虑的每个函数类都是对称的（只要 $g$ 属于 $\mathcal{G}$，$-g$ 也属于它），因此该差距总是非负且关于 $P$ 与 $Q$ 对称。IPM 是否如“度量”一词所承诺的那样仅在 $P = Q$ 时为零，取决于 $\mathcal{G}$ 是否丰富到足以区分任意两个不同分布。:numref:`sec_mdl-f-gan-dual` 中的评判器扮演了类似的审计角色，但有一个关键差异：在变分界 $D_f(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ 中，凸共轭 $f^*$ 自动制约着无约束评判器 $T$；而在 IPM 中，$g$ 直接在 $P$ 与 $Q$ 下取平均，除了隶属于 $\mathcal{G}$ 之外没有任何东西约束 $g$。因此一切都取决于选对函数类。

<!--en:7f5ae241-->
三类函数在此占据核心位置：

<!--en:71e2bcd7-->
- 满足 $|g| \leq \tfrac{1}{2}$ 的有界函数还原出全变差。示性函数减去 $\tfrac{1}{2}$ 满足该界，常数在平均值之差中抵消，而 $g = \tfrac{1}{2}\,\textrm{sign}(p - q)$ 达到上确界。

<!--en:47ad212c-->
- 在一组固定特征上呈线性的函数给出**最大均值差异**（maximum mean discrepancy，MMD）:cite:`Gretton.Borgwardt.Rasch.ea.2012`，我们接下来立即构造它。

<!--en:7458ca3c-->
- 斜率不超过 1 的函数给出 Wasserstein 距离，详见 :numref:`sec_mdl-optimal-transport`。

<!--en:0a9528e8-->
为什么不每次都干脆选尽可能大的函数类 $\mathcal{G}$？有用的函数类必须满足两条相互竞争的要求，把 $\mathcal{G}$ 设得太大就会破坏第一条。第一，样本平均必须紧跟真实期望。虽然样本让我们无需密度比就能直接估计期望，但过于丰富的审计团总能在有限样本之间挑出虚假差距。例如，从*同一个*连续分布独立抽取的两组 $1{,}000$ 个点几乎必然没有任何重合点。第一组样本的示性函数在第一组上平均为 $1$、在第二组上平均为 $0$，因此无论 $P$ 与 $Q$ 是否完全相同，经验全变差都是 $1$。为了避免这一点，$\mathcal{G}$ 必须足够小或足够光滑，以排除这类尖刺函数。

<!--en:3042f47c-->
第二，随着 $P$ 与 $Q$ 越离越远，差距应当持续增长，这要求 $\mathcal{G}$ 包含随距离增长的函数。全变差一个也没有：因为它的检验函数被 $\tfrac{1}{2}$ 界定，差距永不超过 $1$。最大分歧出现在事件 $\{p > q\}$ 上，对开篇表格中的两个高斯分布而言即半直线 $x < d/2$。计算该半直线在两个高斯下的概率得 $\textrm{TV} = \Phi(d/2) - \Phi(-d/2) = 2\Phi(d/2) - 1$，其中 $\Phi$ 是标准正态累积分布函数（CDF）。该值在 $d = 4$ 时就达到 $0.954$，在 $d = 8$ 时距 $1$ 已不到 $10^{-4}$。一旦阶跃函数几乎彻底隔开两条钟形曲线，再把它们推得更远几乎不会改变得分。全变差在两条要求上双双失利，接下来我们将用这两条标准检视另外两类函数。

<!--en:ea07253b-->
### 均值特征与核函数

<!--en:de983e31-->
让我们从头搭建更好的函数类，从最小的审计团出发，每一步都在同一对分布——均值相同而方差不同的 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(0, 4)$——上接受检验。

<!--en:a723c7ac-->
先从最简单的选择开始：线性检验函数 $g(x) = w\, x$（$|w| \leq 1$）。此处 $\mathbb{E}_P g - \mathbb{E}_Q g = w\,(\mathbb{E}_P X - \mathbb{E}_Q X)$，对 $|w| \leq 1$ 取上确界得 $|\mathbb{E}_P X - \mathbb{E}_Q X|$，即两个均值之间的距离。这个审计团对方差视而不见，在我们的测试对上报告 $0$。

<!--en:611c687f-->
为了既看位置又看展宽，加入第二个特征。定义特征映射 $\boldsymbol{\varphi}(x) = (x, x^2)$ 并取线性组合 $g(x) = \mathbf{w}^\top \boldsymbol{\varphi}(x)$（$\|\mathbf{w}\| \leq 1$）。记 $\mathbf{m}_P = \mathbb{E}_P[\boldsymbol{\varphi}(x)]$ 为 $P$ 的*均值特征*（类似地记 $\mathbf{m}_Q$ 为 $Q$ 的均值特征），则平均值差距为 $\mathbb{E}_P g - \mathbb{E}_Q g = \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q)$。由 柯西–施瓦茨不等式，线性函数在单位球上的最大值正是其系数向量的欧氏范数：

<!--en:d370aecb-->
因此 MMD 就是 $P$ 与 $Q$ 的均值特征向量之间的距离，上确界彻底消失了。在我们的测试对上，均值特征分别为 $\mathbf{m}_P = (0, 1)$ 与 $\mathbf{m}_Q = (0, 4)$，得 $\textrm{MMD}^2 = 0^2 + 3^2 = 9$：该比较度量如今能同时察觉均值与二阶矩的差异。

<!--en:f7bcd665-->
接下来展开平方范数。由于两个期望的乘积等于独立抽样乘积的期望，对独立的 $x, x' \sim P$ 可写作 $\|\mathbf{m}_P\|^2 = \mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$。对独立的 $y, y' \sim Q$ 以及交叉项如法炮制，得 $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 = \mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle + \mathbb{E}\langle\boldsymbol{\varphi}(y), \boldsymbol{\varphi}(y')\rangle - 2\,\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(y)\rangle$。注意特征 $\boldsymbol{\varphi}(x)$ 从未单独出现，出现的只有它们的内积。定义**核函数**（kernel）$k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$，即得

<!--en:e9f8e003-->
该表达式有直接的几何解读：前两项度量 $P$ *内部*与 $Q$ *内部*的平均相似度，第三项度量两者*之间*的相似度。当来自 $P$ 与 $Q$ 的样本交错混杂时，组内与组间相似度相当，三项相互抵消；当它们分离成明显簇团时，组内项占主导。我们的第一步对应*线性核* $k(x, x') = x x'$，第二步对应*二次核* $k(x, x') = x x' + x^2 x'^2$。

<!--en:abaae335-->
即便二次核仍有盲区：任何均值与方差相同的两个分布距离皆为零。不断加入 $x^3$、$x^4$ 永无止境。因此决定性的一步是直接选取核函数作为相似度度量，而根本不必列出有限特征表。*RBF 核* $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ 把间距大致在*长度尺度*（length scale）$\ell$ 以内的两点视作相似。尽管我们直接选定了它，它依然是特征的内积：将其分解为 $e^{-x^2/(2\ell^2)}\, e^{-x'^2/(2\ell^2)}\, e^{x x'/\ell^2}$ 并将最后一项按幂级数展开，可见它是无穷多个特征 $\varphi_j(x) = x^j e^{-x^2/(2\ell^2)} / (\ell^j \sqrt{j!})$（$j = 0, 1, 2, \ldots$）上的内积，即权重迅速衰减的各阶阻尼单项式。我们的审计团如今包含无穷多位审计员，但计算其裁决仍只需 :eqref:`eq_mdl-mmd2` 中的三个平均。在 $\mathbb{R}^n$ 中，只需把 $(x - x')^2$ 换成 $\|x - x'\|^2$，其余一切不变。

<!--en:fdf78b6e-->
采用该核后不再存在盲区：$\textrm{MMD}(P, Q) = 0$ 当且仅当 $P = Q$ :cite:`Gretton.Borgwardt.Rasch.ea.2012`，使 RBF-MMD 成为真正的度量。具备这一性质的核称为*特征核*（characteristic kernel）；线性核与二次核皆非特征核。

<!--en:97a5dc91-->
对高斯分布，我们可以闭式算出 RBF 期望。若 $Z \sim \mathcal{N}(\mu, s^2)$，标准高斯积分给出

<!--en:c42c8d9d-->
由于两个独立高斯变量之差仍服从方差相加的高斯分布，我们可以直接读出 :eqref:`eq_mdl-mmd2` 的全部三项。在测试对 $\mathcal{N}(0, 1)$ 与 $\mathcal{N}(0, 4)$（$\ell = 1$）上，差值 $x - x'$、$y - y'$ 与 $x - y$ 均值为零、方差分别为 $2$、$8$ 和 $5$，得 $\textrm{MMD}^2 = 3^{-1/2} + 9^{-1/2} - 2 \cdot 6^{-1/2} \approx 0.094$。对开篇表格中的两个平移高斯，同一积分给出 $\tfrac{2}{\sqrt{3}}\big(1 - e^{-d^2/6}\big)$（练习 :exref:`ex_mdl-divergences-distances-q-mathcaln-delta`a）。对 :numref:`tab_mdl-point-mass-table` 中的点质量，甚至无需取平均，:eqref:`eq_mdl-mmd2` 立刻给出 $1 + 1 - 2k(0, d) = 2 - 2e^{-d^2/2}$，与该表第四行完全吻合。在两种情形下，只有交叉项依赖于 $d$，且一旦 $d$ 超过几个长度尺度便迅速衰减。因此差距趋平，未能满足第二条要求：RBF 审计员虽然光滑，却很近视。

<!--en:0ee0f0d4-->
### 从样本估计

<!--en:4a747d74-->
核函数大放异彩之处在于第一条要求：从样本中可靠估计。给定来自 $P$ 与 $Q$ 的有限样本，:eqref:`eq_mdl-mmd2` 中的每个期望都变成点对上的平均。为获得无偏估计量 :cite:`Gretton.Borgwardt.Rasch.ea.2012`，我们剔除点与自身配对的对角项，否则组内平均会被向上偏置。下面我们在来自 $\mathcal{N}(0, 1)$ 的 $N = 1{,}000$ 个样本与来自 $\mathcal{N}(0, 4)$ 的 $1{,}000$ 个样本上，用线性核、二次核和 RBF 核评估这一估计量（它们的总体值刚算过，分别为 $0$、$9$ 和 $0.094$）。对 RBF 核，我们还测试另两组样本对：来自 $\mathcal{N}(0, 1)$ 的第二组独立样本（总体值 $0$），以及来自 $\mathcal{N}(0.5, 1)$ 的平移样本（开篇表格中总体值 $0.047$）。目标是观察样本估计紧跟总体值的程度。

<!--en:bcfb3752-->
线性核返回接近零的数，因为两个均值相同。具体来说，它的无偏估计等于两个样本均值之差的平方减去该差值方差的估计（大约 $(1 + 4)/1{,}000 = 0.005$）；因此它很少低于 $-0.005$，而约有二十分之一的运行会超过 $+0.015$。二次核落在 $9$ 附近、上下浮动约 $3$，因为四次方放大了采样噪声。在 RBF 核下，方差变化对的估计约为 $0.094 \pm 0.03$，均值平移对约为 $0.047 \pm 0.02$，采样误差占信号的相当比例。然而在采自*同一个* $\mathcal{N}(0, 1)$ 分布的两组独立样本之间，RBF 估计惊人地紧致，始终停在零附近千分之几以内（偶尔略微跌破零），因为三个平均中的一阶采样误差相互抵消。在全变差对同分布两组样本报出 $1$ 的虚假差距之处，RBF 核完全看不到任何差距。

<!--en:ba61cbad-->
简而言之，RBF 估计量在度量非零差距时误差相对较大，但在 $P = Q$ 时精度非凡。这使它成为强大的*双样本检验*（two-sample test）：每组只需 $1{,}000$ 个点，哪怕仅有百分之几的 RBF $\textrm{MMD}^2$ 也是两个分布不同的有力证据，且完全无需训练评判器或计算任何密度。

<!--en:f9a67e01-->
### 见证函数

<!--en:df6f7e84-->
既然 IPM 定义为上确界，自然会问：究竟是哪一个检验函数达到了最大差距？对 MMD 而言，:eqref:`eq_mdl-mmd-features` 中的上确界由 $\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$ 达到。对应的检验函数称为**见证函数**（witness），即 $g^\star(x) \propto \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}(x)\rangle = \mathbb{E}_P[k(x, X)] - \mathbb{E}_Q[k(x, Y)]$，同样只需计算核函数。对于平移高斯 $\mathcal{N}(0, 1)$ 与 $\mathcal{N}(0.5, 1)$，两条密度关于 $x = 0.25$ 呈镜像对称，因此总体见证函数恰好在 $0.25$ 处变号。下面我们根据样本在网格上估计见证函数，并将其与两条密度并排绘制。我们还打印未缩放见证函数 $g = \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}\rangle$ 对应的 $\mathbb{E}_P g - \mathbb{E}_Q g$，它等于 $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 = \textrm{MMD}^2$（此处计入了自配对项）。

<!--en:fe350ea2-->
不出所料，见证函数在 $P$ 密度更高的区域为正、在 $Q$ 密度更高的区域为负，在 $x = 0.25$ 附近过零（每组 $1{,}000$ 个点时，过零点在不同运行间会浮动零点一到零点二）。打印的差距与上一单元的无偏估计相差不到 $0.001$，微小差异来自自配对项。

<!--en:02706763-->
见证函数图像的两端尾部揭示了比过零点更重要的事实。为了缩小差距 $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$，生成模型必须把每个样本沿 $g$ 向上坡推，因此见证函数在模型样本处的斜率就是该样本收到的梯度信号。在两条钟形曲线之间，见证函数陡峭，提供了拉向数据的强劲引力。但到了尾部几个长度尺度之外，见证函数就铺平为零，让任何远离数据的模型样本几乎收不到梯度。这正是从单个样本的视角看到的开篇表格中的 $\textrm{MMD}^2$ 列。

<!--en:62baba5f-->
因此，固定核 MMD 在实践中扮演两个不同角色：非参数双样本检验，以及避开对抗优化的生成模型训练目标 :cite:`Li.Swersky.Zemel.2015`。例如，用于评估图像生成器的核 Inception 距离（:numref:`sec_dcgan`）无非是将无偏 MMD 估计量配合三次核应用于深度图像特征。谨慎选择长度尺度 $\ell$ 至关重要：在 $\ell = 1$ 时，$d = 8$ 处的斜率坍缩到了 $7 \times 10^{-5}$（练习 :exref:`ex_mdl-divergences-distances-q-mathcaln-delta`b 探讨更大的尺度）。实践中常将 $\ell$ 设为样本两两距离的中位数，或将多个长度尺度的 RBF 核相加——这正是 :numref:`sec_gan_objectives` 用 MMD 训练 GAN *生成器*时采用的策略。

<!--en:6da0e5db-->
## 最优传输与 Wasserstein 距离

<!--en:df8d0bff-->
开篇表格中有一列从未趋平：$W_1$ 始终保持恒定斜率 $1$，因为它融入了底层空间的几何——f-散度完全忽视这种几何，而固定核只能局部感知它。在 $W_1$ 下，点质量 $\delta_{0.01}$ 离 $\delta_0$ 很近，纯粹因为它的质量只需搬运 $0.01$ 的距离。这一思想可追溯至 1781 年，当时 Gaspard Monge 探讨如何以最少总功将一堆土搬入等体积的土坑中。这一最小功自然成为衡量两个分布相距多远的尺度。

<!--en:62e979c0-->
### 传输计划

<!--en:e63a891a-->
考虑支撑在实轴上六个点 $0, 1, \ldots, 5$ 上的两个离散分布，其中 $P$ 偏左集中、$Q$ 偏右集中，如 :numref:`fig_mdl-ot-transport-plan` 左上图所示。要将 $P$ 重塑为 $Q$，必须指定从每个源点 $x$ 搬运多少质量到每个目标点 $y$。这样的*传输计划*（transport plan）是 $(x, y)$ 对上的联合分布 $\gamma$，其边缘分布分别为 $P$ 与 $Q$：离开每个 $x$ 的总质量等于 $P(x)$，抵达每个 $y$ 的总质量等于 $Q(y)$。在概率论中，传输计划也称为 $P$ 与 $Q$ 的*耦合*（coupling）。**Wasserstein-1 距离**（又称推土机距离，earth mover's distance）是所有有效计划上的最小期望搬运距离。记 $\Pi(P, Q)$ 为 $\mathbb{R}^n$ 上具有有限一阶矩的 $P$ 与 $Q$ 的全体耦合之集：

<!--en:7ac359f7-->
下标 $1$ 指距离的一次方；我们很快会遇到平方距离版本 $W_2$。在两个点质量 $\delta_0$ 与 $\delta_d$ 之间只有唯一一种可行计划——把全部质量从 $0$ 搬到 $d$——因此 $W_1(\delta_0, \delta_d) = |d|$，在 $d \neq 0$ 处梯度为 $\pm 1$。对开篇表格中的两个平移高斯，把每个点平移 $d$ 构成一个代价为 $d$ 的有效计划，而任何计划都不可能更优，因为对任意耦合 $\gamma$ 都有 $\mathbb{E}_\gamma|x - y| \geq |\mathbb{E}_\gamma[x - y]| = d$。两种情形下，$W_1$ 都还原出了间距 $d$ 本身，提供了 f-散度所欠缺的清晰梯度信号。

<!--en:ea3eaca1-->
![实轴上的传输。左上：六点上两个分布之间的传输计划；每条色带把质量从 $P$ 的一点（上）搬到 $Q$ 的一点（下），宽度正比于搬运质量。左下：$P$ 与 $Q$ 的 CDF；两者之间的阴影面积为 $1.7$。右：对相距 $d$ 的两个点质量，Jensen–Shannon 散度（奈特）平坦停留在 $\log 2$，而 $W_1$（以 $x$ 的单位计）随 $d$ 线性增长。](../img/mdl-it-ot-transport-plan.svg)

<!--en:56cebc27-->
### Kantorovich–Rubinstein 对偶

<!--en:b28f6b41-->
作为计算配方，:eqref:`eq_mdl-w1-primal` 看起来令人生畏：它要在联合分布 $\gamma$ 上求极小，仅凭样本连参数化都很棘手。然而在有限点集上，它是一个再熟悉不过的优化问题——线性规划。未知量是计划矩阵的各项，而传输代价与边缘约束关于这些项都是线性的。每个线性规划都有一个在约束乘子上求极大的*对偶*问题（:numref:`subsec_mdl-dual-problem`）。对最优传输而言，对偶问题将联合分布上的搜索替换为单个函数上的最大化，正是这一改写让 $W_1$ 在深度学习中变得切实可用。

<!--en:48bd65fc-->
**命题（Kantorovich–Rubinstein 对偶）**。 *对 $\mathbb{R}^n$ 上具有有限一阶矩的分布 $P$ 与 $Q$，有*

<!--en:fdaf3b32-->
*其中上确界遍及所有 1-Lipschitz 函数 $g$，即对所有 $x, y$ 满足 $|g(x) - g(y)| \leq \|x - y\|$。*

<!--en:55b965d2-->
耦合上的下确界化作了单个检验函数上的上确界：$W_1$ 正是斜率不超过 $1$ 的函数类上的 IPM :eqref:`eq_mdl-ipm-def`，也就是前面预告的第三类函数。1-Lipschitz 审计员无法产生剧烈跳变，因此不能像示性函数那样死记单个样本点；同时，不同于有界函数或 RBF 核，它可以无界增长，满足了第二条要求。例如在开篇表格的两个平移高斯上，$g(x) = -x$ 是 1-Lipschitz 函数，在 $P$ 下期望为 $0$、在 $Q$ 下期望为 $-d$，恰好达到差距 $d = W_1(P, Q)$。更妙的是，无论模型样本离数据多远，其梯度处处指向数据且幅值恒为 $1$。

<!--en:b4d4c1bf-->
因为神经网络可以逼近这样的检验函数，**WGAN** :cite:`Arjovsky.Chintala.Bottou.2017` 直接训练对偶目标 :eqref:`eq_mdl-kr-dual`，用近似受限于 1-Lipschitz 的神经评判器充当 $g$。:numref:`sec_gan_objectives` 将这一目标与其他对抗损失对比，并训练由梯度惩罚将斜率拉向 1 的此类评判器。:numref:`sec_gan_convergence` 说明了为何后来的配方改将惩罚中心设在零：偏爱单位斜率的惩罚会在生成器已经匹配数据时继续推动它，而以零为中心的惩罚仅使评判器梯度在样本处保持较小，并不施加 Lipschitz 约束。请记住，当评判器只是近似 Lipschitz 且受限于神经架构时，它报告的得分已不再是精确的 $W_1$。

<!--en:676af8d2-->
### 实轴上的传输

<!--en:8e8faf6f-->
我们在维数为 1 时证明 Kantorovich–Rubinstein 对偶，这一论证顺便给出完全无需优化的闭式公式；高维证明见 :citet:`Peyre.Cuturi.2019`。直觉上只需数清有多少质量穿过实轴上的每个点 $t \in \mathbb{R}$。在 $t$ 左侧（含 $t$），$P$ 持有质量 $F_P(t)$，$Q$ 持有质量 $F_Q(t)$，因此任何有效传输计划都必须把至少 $|F_P(t) - F_Q(t)|$ 的质量搬过 $t$。此外，从 $x$ 搬到 $y$ 的一份质量会穿过 $x$ 与 $y$ 之间的每一个 $t$，因此它的搬运距离 $|x - y|$ 等于所穿过点构成区间的长度。对所有质量求和，总传输代价就是穿过 $t$ 的总质量对 $t$ 的积分。

<!--en:02e24dd9-->
**命题（实轴上的 $W_1$）**。 *对 $\mathbb{R}$ 上具有累积分布函数 $F_P$、$F_Q$ 与有限一阶矩的分布 $P$ 和 $Q$，有*

<!--en:fbeadf87-->
*从而 Kantorovich–Rubinstein 对偶在实轴上成立。*

<!--en:e6036242-->
**证明**。 *步骤 1：任何计划的代价都不低于 CDF 之间的面积。* 对 $(X, Y) \sim \gamma$，写作 $|X - Y| = \int \mathbf{1}(t \textrm{ lies between } X \textrm{ and } Y)\, dt$。因为被积函数非负，可以交换期望与积分：

<!--en:7addd8a0-->
关键一步是化简最后一个积分内的差值。加上再减去 $\gamma(X \leq t, Y \leq t)$ 得 $\gamma(X \leq t < Y) - \gamma(Y \leq t < X) = \gamma(X \leq t) - \gamma(Y \leq t) = F_P(t) - F_Q(t)$，因为 $\gamma$ 的边缘分布为 $P$ 与 $Q$。因此任何传输计划的代价至少为 $\int |F_P - F_Q|$。

<!--en:7ed0c138-->
*步骤 2：存在一个计划达到该下界。* 直接匹配分位数：把 $P$ 最低的十分之一送往 $Q$ 最低的十分之一，沿实轴依次推进。形式地，令 $U$ 在 $(0, 1)$ 上均匀分布，置 $X = F_P^{-1}(U)$、$Y = F_Q^{-1}(U)$，其中分位数函数 $F^{-1}(\lambda) = \inf\{x : F(x) \geq \lambda\}$（$\lambda \in (0, 1)$）满足 $F^{-1}(\lambda) \leq t$ 当且仅当 $\lambda \leq F(t)$。这定义了一个有效耦合，因为 $\Pr(X \leq t) = \Pr(U \leq F_P(t)) = F_P(t)$，$Y$ 同理。我们称它为*单调计划*（monotone plan），因为 $X$ 与 $Y$ 同向递增。在此耦合下，$\gamma(X \leq t < Y) = \Pr\big(F_Q(t) < U \leq F_P(t)\big)$ 且 $\gamma(Y \leq t < X) = \Pr\big(F_P(t) < U \leq F_Q(t)\big)$。在每个 $t$ 处，这两个概率至少有一个为零，意味着单调计划绝不会在同一点处双向搬运质量。因此步骤 1 中的不等号取等，最小传输代价等于 CDF 之间的面积。

<!--en:3f1db409-->
*步骤 3：任何 1-Lipschitz 检验函数都不超过任何计划的代价。* 这条*弱对偶*论证在任意维度都成立。对任意 1-Lipschitz 函数 $g$ 与任意耦合 $\gamma$，逐点有 $g(x) - g(y) \leq \|x - y\|$；在 $\gamma$ 下取期望立刻得 $\mathbb{E}_P[g] - \mathbb{E}_Q[g] \leq \mathbb{E}_\gamma\|x - y\|$（对照 :numref:`subsec_mdl-dual-problem` 中的弱对偶）。

<!--en:6d8fa4e2-->
*步骤 4：存在一个 1-Lipschitz 检验函数达到该面积。* 只需考虑形如 $g(x) = g(0) + \int_0^x g'(t)\, dt$ 且 $|g'| \leq 1$ 的函数：每个这样的 $g$ 都是 1-Lipschitz 的，而步骤 3 已经界定了其他所有函数。常数 $g(0)$ 在 $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ 中抵消。改写 $\int_0^X g'(t)\,dt = \int_0^{\infty} g'(t)\, \mathbf{1}(X > t)\, dt - \int_{-\infty}^0 g'(t)\, \mathbf{1}(X \leq t)\, dt$，并交换期望与积分（鉴于有限一阶矩，由 :numref:`sec_mdl-integral_calculus` 的 Fubini 定理保证合法），即得

<!--en:f843a4f9-->
取 $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ 将右端化为 $\int |F_P(t) - F_Q(t)|\, dt$。综合四步，1-Lipschitz 函数上的上确界至少等于该面积（步骤 4）且至多等于最小计划代价（步骤 3），而最小计划代价恰好等于该面积（步骤 1 与步骤 2）。$\blacksquare$

<!--en:482e27b2-->
因此，在实轴上 $W_1$ 不过是两条 CDF 之间的面积，对两组等大样本则退化为排序后对应值绝对差的均值（练习 :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`a）。一个完整的线性规划竟坍缩得如此利落，令人赞叹。我们在 :numref:`fig_mdl-ot-transport-plan` 的六点算例上验证这一坍缩。在相邻原子间的五个区间上，CDF 差距分别为 $0.25$、$0.35$、$0.5$、$0.35$ 和 $0.25$，总和为 $1.7$，即图中的阴影面积。下面的代码用三种方式计算 $W_1$：累加五个 CDF 差距；求解行和为 $p$、列和为 $q$ 的 $6 \times 6$ 传输矩阵上的 $36$ 变量线性规划；以及构造步骤 2 的单调计划（每条路径承载对应分位数区间的重叠量）并计算其代价。最后检查线性规划是否返回了单调计划。

<!--en:3c91e9d7-->
三种方法都一致给出 $W_1 = 1.7$：累加五个 CDF 差距与求解 $36$ 变量线性规划答案分毫不差。不过最后一行藏着一个小意外：线性规划并未返回单调计划，而是找到了另一个代价完全相同、同样向左搬运零质量的计划。

<!--en:cd005b0d-->
因此这里的 $W_1$ 最优计划并不唯一，原因显而易见。因为处处有 $F_P \geq F_Q$，根本没有任何质量需要向左移动。对*任意*严格向右搬运质量（$y \geq x$）的计划，都有 $|x - y| = y - x$，因此无论路径如何交叉，其总代价都等于两个均值之差 $3.35 - 1.65 = 1.7$。图中画出的单调计划只是众多同样最优的计划之一。

<!--en:8efc7206-->
本书其他地方出现的两种工具把绝对距离换成了它的平方：用于评估图像生成器的 Fréchet Inception 距离（:numref:`sec_dcgan`），以及流匹配中的小批量最优传输——通过最小化平方距离将噪声与数据配对（:numref:`sec_mdl-flow-matching-transport`）。**Wasserstein-2 距离**先对平方距离取平均再开平方：$W_2(P, Q) = \big(\inf_{\gamma} \mathbb{E}_\gamma \|x - y\|^2\big)^{1/2}$。在平方代价下，交叉两条传输色带的代价永远严格高于解开交叉，因此在实轴上单调计划成为*唯一*最优点（练习 :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d）。在均值为 $\mu_1, \mu_2$、标准差为 $\sigma_1, \sigma_2$ 的两个一维高斯之间，它干净地化简为 $W_2^2 = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$（练习 :exref:`ex_mdl-test-functions-transport-w2-gaussians`a）。Fréchet Inception 距离正是该公式的多元版本，应用于拟合到图像特征的高斯分布，以协方差矩阵替代方差。

<!--en:9b825899-->
### 熵正则化与 Sinkhorn 迭代

<!--en:d4fd933b-->
初读时可跳过本小节。超越一维后，一般不存在闭式 CDF 公式，且两侧各有 $N$ 个点的线性规划包含 $N^2$ 个变量。使最优传输变得快速且可微的标准方法是**熵正则化**（entropic regularization）:cite:`Cuturi.2013`：给定代价矩阵 $\mathbf{C}$ 与正则化强度 $\varepsilon > 0$，我们在传输代价 $\sum_{ij} \gamma_{ij} C_{ij}$ 上加上 $\varepsilon \sum_{ij} \gamma_{ij} (\log \gamma_{ij} - 1)$。由于任何有效计划满足 $\sum_{ij}\gamma_{ij} = 1$，这一附加项等于 $-\varepsilon$ 乘以 $\gamma$ 的熵加一个常数，它抑制计划将全部质量集中在少数尖锐路径上。正是熵正则化把最优传输变成了深度学习中实用的损失函数，使生成模型能够直接基于正则化传输代价进行训练 :cite:`Genevay.Peyre.Cuturi.2018`。

<!--en:f28246a0-->
令人惊喜的是，正则化问题几乎可以闭式求解。构造 拉格朗日函数（:numref:`subsec_mdl-dual-problem`），为每个行和约束 $\sum_j \gamma_{ij} = p_i$ 引入乘子 $\xi_i$，为每个列和约束 $\sum_i \gamma_{ij} = q_j$ 引入乘子 $\zeta_j$，令关于 $\gamma_{ij}$ 的导数为零得 $C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$，即 $\gamma_{ij} = e^{-(C_{ij} - \xi_i - \zeta_j)/\varepsilon}$。每条路径承载的质量随其代价 $C_{ij}$ 超出 $\xi_i + \zeta_j$ 的幅度（以 $\varepsilon$ 为单位）呈指数衰减。写成矩阵形式为

<!--en:4fe4f3a8-->
其中 $\mathbf{a} = e^{\boldsymbol{\xi}/\varepsilon}$ 与 $\mathbf{b} = e^{\boldsymbol{\zeta}/\varepsilon}$ 是正缩放向量。正则化计划无非是将 *Gibbs 核* $\mathbf{K}$（一个正权重矩阵，与 MMD 的核函数无关）逐行逐列重新缩放。剩下的唯一未知量是 $\mathbf{a}$ 与 $\mathbf{b}$，而每组边缘约束各自确定其中一个：固定 $\mathbf{b}$ 时，逐元素置 $\mathbf{a} = \mathbf{p} / (\mathbf{K}\mathbf{b})$ 可满足行和 $\mathbf{p}$；固定 $\mathbf{a}$ 时，置 $\mathbf{b} = \mathbf{q} / (\mathbf{K}^\top \mathbf{a})$ 可满足列和 $\mathbf{q}$。

<!--en:9149ad5e-->
**Sinkhorn 迭代**交替执行这两步更新——先更新 $\mathbf{b}$ 再更新 $\mathbf{a}$——直到两个边缘分布都匹配。更新 $\mathbf{a}$ 后行和精确满足，因此当列和与 $\mathbf{q}$ 的误差在 $10^{-9}$ 以内时即可停止。每步只需两次矩阵向量乘积，使算法在 GPU 上极快且易于反向传播求导。下文我们报告*熵代价*（entropic cost），即正则化计划的传输代价 $\sum_{ij} (\gamma_\varepsilon)_{ij} C_{ij}$（不含熵惩罚项）。当 $\varepsilon \to 0$ 时，该代价趋近于精确的未正则化最优值，但收敛速度急剧变慢 :cite:`Peyre.Cuturi.2019` 且 $\mathbf{K}$ 的元素可能下溢；因此生产级实现都在对数空间中操作 $\log \mathbf{a}$ 与 $\log \mathbf{b}$（练习 :exref:`ex_mdl-divergences-distances-sinkhorn-divergences`b）。

<!--en:cbf52298-->
为了看清 $\varepsilon$ 需要多小、以及过小的 $\varepsilon$ 代价有多高，我们将 Sinkhorn 应用于带平方代价 $C_{ij} = (x_i - x_j)^2$ 的六点算例；此时 :numref:`fig_mdl-ot-transport-plan` 的单调计划是唯一最优点，其十条活跃路径的代价为 $W_2^2 = 3.5$。下面的代码单元用线性规划验证这一最优值，并在三个 $\varepsilon$ 值下运行 Sinkhorn，报告迭代次数、熵代价以及承载质量超过 $10^{-3}$ 的路径数。

<!--en:94d64b0f-->
线性规划证实 $W_2^2 = 3.5$。在 $\varepsilon = 2$ 时，正则化计划把每个源点的质量涂抹到许多目标点上（$36$ 条路径中有 $25$ 条超过 $10^{-3}$），将代价推高到 $4.06$。在 $\varepsilon = 0.5$ 时，计划收紧到 $14$ 条活跃路径，代价为 $3.57$。到了 $\varepsilon = 0.1$，只剩下单调计划的十条路径，代价达到 $3.50002$，距精确最优点不到 $2 \times 10^{-5}$。在热力图中，一条模糊色带锐化成清晰的阶梯。$\varepsilon$ 的自然尺度是竞争路径之间的代价差，在此网格上为 $1$ 的量级；将 $\varepsilon$ 设为该尺度的十分之一即可准确还原最优点。

<!--en:5fddf6d5-->
迭代次数揭示了其中的代价：Sinkhorn 在 $\varepsilon = 2$ 时需要约 $50$ 次迭代，在 $\varepsilon = 0.5$ 时需要约 $190$ 次，但在 $\varepsilon = 0.1$ 时却需要大约 $150{,}000$ 次。把 $\varepsilon$ 缩小五倍，计算量却暴增了 $800$ 倍以上。只有当你能接受模糊的传输计划时，Sinkhorn 迭代才是快速的（练习 :exref:`ex_mdl-test-functions-transport-sinkhorn-iterations`b 将定量追踪这一增长）。

<!--en:29740e0e-->
## 固定核与训练评判器

<!--en:e1d1b7f4-->
MMD 与 $W_1$ 恰好各占了两条要求的一半。固定核定义了一个小而光滑的函数类：MMD 化简为三个样本平均，其在 $N$ 个点上的估计误差在*任意*维度下都以 $O(N^{-1/2})$ 衰减 :cite:`Gretton.Borgwardt.Rasch.ea.2012`。可惜核函数并未就此逃脱维度灾难——误差速率与维度无关，但信号本身的大小却与维度有关：在固定核下，两个给定分布之间的总体 MMD 通常随维度升高而萎缩 :cite:`Ramdas.Reddi.Poczos.ea.2015`，这正是核 Inception 距离与 MMD 损失在学得的特征而非原始像素上计算的原因。固定核在超出几个长度尺度后也会对数据视而不见。相比之下，1-Lipschitz 函数在任意间距上都提供稳健梯度，这正是远离数据的模型所需要的。然而，尽管它们不能像示性函数那样跳变，高维空间中全体 1-Lipschitz 函数构成的类依然极其庞大：在维度 $n > 2$ 时，两组样本的经验 $W_1$ 误差仅以 $O(N^{-1/n})$ 衰减 :cite:`Weed.Bach.2019`。在 $100$ 维空间中，要将该估计误差减半需要 $2^{100}$ 倍的数据。没有人会这样直接从高维样本估计 $W_1$；相反，WGAN 评判器在规模小得多的神经网络类上搜索，而 Sinkhorn 迭代则处理规模较小的离散匹配问题。

<!--en:1ef58726-->
核方法与对抗评判器都以从模型采样作为起点。对某些生成模型而言，采样本身就是瓶颈，而 :numref:`sec_mdl-scores` 将探讨如何在根本不从模型采样的情况下比较两个分布。

<!--en:30ac03ff-->
## 小结

<!--en:60807c25-->
重叠的尾部救不了 f-散度：当两个单位高斯分布相距八个标准差时，Jensen–Shannon 散度与全变差的斜率都跌到了 $10^{-4}$ 附近。积分概率度量通过比较 $P$ 与 $Q$ 对一类检验函数取平均的结果绕开了密度比，而函数类的选择同时决定了样本效率与度量的几何视野。在固定特征上呈线性的检验函数导出 MMD，即均值特征向量之间的距离：它无需训练评判器即可写成三个核平均的闭式解，且无论维度多高都以 $O(N^{-1/2})$ 速率估计，尽管 MMD 本身往往随维度升高而萎缩，且 RBF 核在几个长度尺度之外会陷入盲视。斜率不超过 1 的函数导出 $W_1$，即把 $P$ 搬运成 $Q$ 的最小“质量乘距离”代价，它在任意间距上都保持斜率 1 并支撑着 Wasserstein GAN 评判器。在一维情形下，$W_1$ 坍缩为两条 CDF 之间的面积；在高维情形下，它需要训练评判器，或在小规模离散问题上借助带熵正则化的 Sinkhorn 迭代求解。

<!--en:2294243a-->
## 练习

<!--en:f1169e0a-->
1. [code] **闭式 MMD**。 对长度尺度为 $\ell$ 的 RBF 核以及 $P = \mathcal{N}(0, 1)$、$Q = \mathcal{N}(d, 1)$，利用高斯积分 :eqref:`eq_mdl-rbf-gaussian-integral`。
    1. 证明 $\textrm{MMD}^2 = \frac{2\ell}{\sqrt{\ell^2 + 2}} \big(1 - e^{-d^2/(2(\ell^2 + 2))}\big)$，并检验 $\ell = 1$ 给出开篇表格的 $\textrm{MMD}^2$ 列。对小平移 $d$，哪个长度尺度使 $\textrm{MMD}^2$ 最大？当 $\ell \to 0$ 和 $\ell \to \infty$ 时分别会发生什么？
    1. 计算 $d = 8$ 处 $\ell = 1$、$4$ 和 $16$ 时关于 $d$ 的斜率。这三个数值对于从远离数据处启动训练的模型选择长度尺度有何启示？
   :exlabel:`ex_mdl-divergences-distances-q-mathcaln-delta`

<!--en:4ee24eea-->
1. [code] **一维最优传输**。 ● 在实轴上，$W_1$ 是两条 CDF 之间的面积 :eqref:`eq_mdl-w1-cdf`。
    1. 对规模相同的两组样本 $x_1, \ldots, x_N$ 与 $y_1, \ldots, y_N$ 的经验分布，利用证明中的单调计划证明 $W_1 = \tfrac{1}{N} \sum_i |x_{(i)} - y_{(i)}|$，即排序后数值绝对差的均值。在两组大小为 $7$ 的随机样本上，将它与六点算例的线性规划结果核对。
    1. 计算 MMD 实验中 `x_p` 与 `y_shift` 以及 `x_p` 与 `y_same` 之间的排序样本 $W_1$。随后对 $N \in \{10^2, 10^3, 10^4\}$，在来自 $\mathcal{N}(0, 1)$ 的 $20$ 对大小为 $N$ 的独立样本上对其取平均，找出其衰减速率。该估计永不为负；为什么这排除了它在 $P = Q$ 时的无偏性？
    1. 将 `q_w` 改为 $(0.40, 0.05, 0.05, 0.10, 0.10, 0.30)$ 使两条 CDF 相交，并重新运行计算 $W_1$ 的代码单元。仿照证明步骤 4，构造满足 $g(0) = 0$ 且在相邻原子间斜率为 $\textrm{sign}\big(F_Q(t) - F_P(t)\big)$ 的检验函数 $g$，检验 $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ 等于线性规划的值。对线性规划解 `plan_lp` 中每条承载正质量的路径 $(i, j)$，比较 $g(x_i) - g(x_j)$ 与 $|x_i - x_j|$。为什么对任意最优计划与任意最优检验函数，两者在每条此类路径上都必须相等？
    1. *平方代价下的唯一性。* 设某计划将质量从 $x$ 搬到 $y'$、从 $x'$ 搬到 $y$，其中 $x < x'$ 且 $y < y'$，两条色带相交。证明在平方代价下，改为将相同质量从 $x$ 搬到 $y$、从 $x'$ 搬到 $y'$ 每单位质量可节省 $2(x' - x)(y' - y)$，从而单调计划是唯一最优的。当四段搬运全向右进行时，在代价 $|x - y|$ 下同一交换能节省多少？在六点算例线性规划返回的计划 `plan_lp` 中找出两条相交色带并验证你的结论。
   :exlabel:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`

<!--en:fbd0a3ed-->
1. **实轴上的最优评判器**。 :eqref:`eq_mdl-w1-cdf` 证明的步骤 4 表明斜率为 $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ 的检验函数达到 $W_1$。
    1. 对 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(d, 1)$（$d > 0$），证明处处 $F_P > F_Q$，从而步骤 4 返回正文凭直觉找到的评判器 $g(x) = -x$。
    1. 对 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(0, 4)$，证明两条 CDF 仅在 $0$ 处相交，$g(x) = -|x|$ 最优，且 $W_1 = \sqrt{2/\pi} \approx 0.80$。（对 $X \sim \mathcal{N}(0, \sigma^2)$ 有 $\mathbb{E}|X| = \sigma\sqrt{2/\pi}$。）线性核在这一分布对上报告 $0$；该评判器朝什么方向推动 $Q$ 的样本？
    1. 设 $P = \tfrac12 \delta_0 + \tfrac12 \delta_3$ 与 $Q = \tfrac12 \delta_1 + \tfrac12 \delta_3$。求 $W_1(P, Q)$，并刻画步骤 4 形式的全部最优评判器。随后在一般情形下证明，此类评判器最优当且仅当在几乎每个满足 $F_P(t) \neq F_Q(t)$ 的 $t$（即质量必须穿过的点）处有 $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$，而在其余各处斜率自由。
    1. WGAN 评判器训练时常在数据与生成样本之间的点 $x$ 上对 $(|g'(x)| - 1)^2$ 施加惩罚 :cite:`Gulrajani.Ahmed.Arjovsky.ea.2017`。用 (c) 解释这一选择。当 $P = Q$ 时哪些评判器是最优的？该惩罚偏爱其中哪一些？:numref:`sec_gan_convergence` 展示了这对训练的后果。
   :exlabel:`ex_mdl-test-functions-transport-optimal-critics`

<!--en:c17f05cf-->
1. [code] **高斯间的 $W_2$ 与 Fréchet 距离**。 在实轴上，单调计划 $X = F_P^{-1}(U)$、$Y = F_Q^{-1}(U)$ 在平方代价下最优。
    1. 证明对 $P = \mathcal{N}(\mu_1, \sigma_1^2)$ 与 $Q = \mathcal{N}(\mu_2, \sigma_2^2)$，单调计划为 $Y = \mu_2 + (\sigma_2/\sigma_1)(X - \mu_1)$，并由此推出 $W_2^2(P, Q) = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$。用同一计划还原等方差情形下的 $W_1 = |\mu_1 - \mu_2|$，即开篇表格的 $W_1$ 列。
    1. 设两个标准差均为 $\sigma$、均值相距 $d$。则对任意 $\sigma$ 有 $W_2^2 = d^2$，而两高斯间的 KL 散度为 $d^2/(2\sigma^2)$。当 $\sigma \to 0$（高斯退化为 :numref:`tab_mdl-point-mass-table` 中的点质量）时，两者分别报告什么？
    1. 在 $\mathbb{R}^n$ 中，$\mathcal{N}(\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_1)$ 与 $\mathcal{N}(\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_2)$ 之间的平方 $W_2$ 是平方 *Fréchet 距离* $\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|^2 + \textrm{tr}\big(\boldsymbol{\Sigma}_1 + \boldsymbol{\Sigma}_2 - 2\,(\boldsymbol{\Sigma}_1^{1/2} \boldsymbol{\Sigma}_2 \boldsymbol{\Sigma}_1^{1/2})^{1/2}\big)$ :cite:`Dowson.Landau.1982`。检验它在 $n = 1$ 时退化为 (a)，在对角协方差矩阵情形下退化为各坐标上 (a) 之和。直接证明对角情形：平方代价是各坐标之和，因此没有计划比逐坐标最优值之和更低，而各坐标的单调计划合在一起恰好达到该下界。
    1. Fréchet Inception 距离对两个特征分布各自拟合一个高斯并报告两拟合之间的平方 Fréchet 距离。设 $P$ 为混合分布 $0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$，$Q = \mathcal{N}(-0.8, 3.72)$（两者均值与方差相同）。两拟合之间的 Fréchet 距离是多少？从各自 $10^5$ 个排序样本估计 $W_2^2(P, Q)$（应得约 $0.63$）。Fréchet 距离为零能保证什么、不能保证什么？
   :exlabel:`ex_mdl-test-functions-transport-w2-gaussians`

<!--en:f58c2eb6-->
1. [code] **熵正则化传输与 Sinkhorn 散度**。 ●● 用到独立计划的散度来正则化六点算例的传输线性规划：

   $$
   \textrm{OT}_\varepsilon(P, Q) = \min_{\gamma}\, \sum_{i, j} \gamma_{ij} C_{ij}
   + \varepsilon\, D_{\textrm{KL}}\big(\gamma \,\|\, p\, q^\top\big),
   $$

   其中 $\gamma$ 遍历行和为 $p$、列和为 $q$ 的所有计划。
    1. 证明对每个此类计划有 $D_{\textrm{KL}}(\gamma \,\|\, p\, q^\top) = -H(\gamma) + H(P) + H(Q)$（$H$ 表示熵），因此 `sinkhorn` 返回的正是其极小点。证明当 $\varepsilon \to \infty$ 时 $\textrm{OT}_\varepsilon(P, Q) \to \sum_{i, j} p_i q_j C_{ij}$，且除非 $P$ 是点质量，对一切 $\varepsilon > 0$ 有 $\textrm{OT}_\varepsilon(P, P) > 0$。取 $C_{ij} = |x_i - x_j|$，证明使极限 $\sum_{i, j} p_i q_j C_{ij}$ 最小的原子分布 $P$ 将全部质量放在 $Q$ 的中位数上（对 `q_w` 即原子 $3$ 和 $4$）。用大 $\varepsilon$ 的 $\textrm{OT}_\varepsilon$ 训练的模型会学到什么？
    1. Sinkhorn 散度 $S_\varepsilon(P, Q) = \textrm{OT}_\varepsilon(P, Q) - \tfrac{1}{2} \textrm{OT}_\varepsilon(P, P) - \tfrac{1}{2} \textrm{OT}_\varepsilon(Q, Q)$ 消除了这一偏差 :cite:`Genevay.Peyre.Cuturi.2018,Feydy.Sejourne.Vialard.ea.2019`。在绝对代价 `C` 下，对 `p_w` 与 `q_w` 在 $\varepsilon \in \{10^{-3}, 10^{-2}, \ldots, 10^3\}$ 处计算 $S_\varepsilon(P, Q)$。在 $\varepsilon = 10^{-3}$ 处 $\mathbf{K}$ 的元素会下溢，因此改用 `scipy.special.logsumexp` 在 $\log \mathbf{a}$ 与 $\log \mathbf{b}$ 上执行 Sinkhorn 更新。检验当 $\varepsilon \to 0$ 时 $S_\varepsilon$ 趋于 $W_1$，当 $\varepsilon \to \infty$ 时趋于 $\tfrac{1}{2} \mathcal{E}(P, Q)$，其中 $\mathcal{E}(P, Q) = 2\mathbb{E}|X - Y| - \mathbb{E}|X - X'| - \mathbb{E}|Y - Y'|$ 是能量距离 :cite:`Szekely.Rizzo.2013`（即将 :eqref:`eq_mdl-mmd2` 中的核换为 $-|x - y|$）。从 (a) 推导第二个极限。
   :exlabel:`ex_mdl-divergences-distances-sinkhorn-divergences`

<!--en:5c27582e-->
1. [code] **小 $\varepsilon$ 下的 Sinkhorn 迭代**。 ● 使用六点算例的 `sinkhorn`、`p_w` 与 `q_w`。
    1. *提前停止。* 用平方代价 `C2` 在 $\varepsilon = 0.1$ 且 `max_iters=5000` 下调用 `sinkhorn`，使循环在列和收敛前终止。它返回的代价低于最优值 $3.5$。打印返回矩阵的列和减去 `q_w`。哪些目标点收到的质量过少？为什么这会压低代价？为什么没有任何行和为 `p_w`、列和为 `q_w` 的矩阵代价能低于 $3.5$？
    1. *迭代次数。* 统计 `sinkhorn` 在 `C2` 上对 $\varepsilon \in \{2, 1, 0.5, 0.3, 0.2, 0.15, 0.1\}$ 所需的迭代次数，并画出次数的对数随 $1/\varepsilon$ 的变化图。小 $\varepsilon$ 处的点呈现怎样的增长规律？它预测 $\varepsilon = 0.05$ 需要多少次迭代？
    1. *并列最优解。* 在绝对代价 `C` 下，每个只向右搬运质量的计划对 `p_w` 与 `q_w` 都是最优的。在 $\varepsilon = 0.1$ 与 $0.02$ 下用 `C` 运行 `sinkhorn`。有多少条路径承载正质量？证明极限计划具有形式：对 $j \geq i$ 为 $\gamma_{ij} = a_i b_j$，其余为 $0$。在计划上正则化项等于 $-\varepsilon$ 乘以熵加常数，据此解释为何该极限是所有最优计划中熵最大的一个。
   :exlabel:`ex_mdl-test-functions-transport-sinkhorn-iterations`

<!--en:2270e891-->
[讨论](https://d2l.discourse.group/t/36895)

<!--en:be67b4bd-->
检验函数与最优传输<br>**积分概率度量 · 核 MMD · 见证函数 · Wasserstein-1 · Kantorovich–Rubinstein · Sinkhorn**

<!--en:fca0bbb8-->
::: {.slide title="尾部重叠能拯救密度比损失吗？"}

<!--en:ca82c91d-->
[动机：平移高斯诊断]{.kicker}

<!--en:1e24d024-->
比较相距 $d = 8$ 个标准差的重叠平移高斯 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(d, 1)$：

<!--en:15d54190-->
- **光滑尾部救不了 JS、TV 或局部 MMD**：到 $d = 8$ 时，$\textrm{JS} \approx \log 2$ 与 $\textrm{TV} \approx 1$ 均已饱和，将 $\partial\textrm{JS}/\partial d$、$\partial\textrm{TV}/\partial d$ 与 $\partial\textrm{MMD}^2/\partial d$（$\ell = 1$）压垮至 $\sim 10^{-4}$。

<!--en:f37a2010-->
- **Wasserstein-1（$W_1$）始终稳健**：无需显式模型密度 $q(x)$，在任意间距 $d$ 下均保持单位斜率 $\partial W_1/\partial d = 1.00$。

<!--en:7cc6d33f-->
::: {.slide title="评估间距 d 处的度量值与梯度"}

<!--en:decb28dc-->
[平移高斯上的五种比较]{.kicker}

<!--en:d095fa0e-->
计算全部五种比较度量及其关于 $d$ 的中心差分导数，可见有界密度比与局部核多快就会对远处数据失去视野：

<!--en:3fd810ca-->
::: {.slide title="积分概率度量：审计员小组"}

<!--en:f49c1bcf-->
[统一检验函数比较]{.kicker}

<!--en:54c2f5b1-->
**积分概率度量（IPM）**在一类对称检验函数（“审计员”）$g$ 的集合 $\mathcal{G}$ 上比较 $P$ 与 $Q$：

<!--en:8aa71ed8-->
- **$\mathcal{G}$ 的三种选择**：有界 $|g| \le \tfrac12$ 给出 **TV**；RKHS 单位球 $\|\mathbf{w}\|_2 \le 1$ 给出 **MMD**（闭式解）；1-Lipschitz 函数 $\textrm{Lip}_1$ 给出 **Wasserstein $W_1$**（WGAN）。

<!--en:fea7bb8d-->
::: {.slide title="对检验函数类 G 的两条竞争要求"}

<!--en:2fb74b4b-->
[样本效率对远视梯度]{.kicker}

<!--en:4800670c-->
- **失效 1（$\mathcal{G}$ 过于丰富 / 尖刺）**：对 $|g(x)| \le \tfrac12$，从 $\mathcal{N}(0, 1)$ 独立抽取的两组 $N$ 点样本几乎必然无公共点，于是 $g(x) = \mathbf{1}_{x \in \{X_i\}} - \tfrac12$ 在 $P = Q$ 时仍给出经验 $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.00$。

<!--en:fc941298-->
- **失效 2（$\mathcal{G}$ 高度有界）**：任何满足 $|g(x)| \le M$ 的函数类都将差距封顶在 $2M$，在远处众数上饱和且梯度为零。

<!--en:e2ae02c7-->
- **1-Lipschitz 破解之道**：有界斜率 $|\nabla g| \le 1$ 既防止记忆样本，又能随距离 $d$ 线性增长。

<!--en:201f6d01-->
::: {.slide title="从线性与二次特征到均值映射"}

<!--en:311653e3-->
[构造最大均值差异]{.kicker}

<!--en:688c35cf-->
给定特征映射 $\boldsymbol{\varphi}(x)$ 与均值嵌入 $\mathbf{m}_P = \mathbb{E}_{x \sim P}[\boldsymbol{\varphi}(x)]$，柯西–施瓦茨 解析求解 $\|\mathbf{w}\|_2 \le 1$ 上的上确界：

<!--en:ad70793a-->
- **特征丰富度**：线性 $\varphi(x) = x$ 在 $\mathcal{N}(0,1)$ 对 $\mathcal{N}(0,4)$ 上对方差盲视，而 $\boldsymbol{\varphi}(x) = (x, x^2)$ 可区分两者（$\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = 3$），特征核 RBF 则嵌入全部各阶矩 $j = 0, \ldots, \infty$。

<!--en:8764f183-->
::: {.slide title="核技巧消去上确界"}

<!--en:45044519-->
[闭式成对期望]{.kicker}

<!--en:06acf4a4-->
借助 $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ 展开 $\|\mathbf{m}_P - \mathbf{m}_Q\|_2^2$ 得三项成对核期望：

<!--en:51730f41-->
- **无需训练评判器**：组内相似度减去两倍组间相似度，对特征核而言当且仅当 $P = Q$ 时抵消为 $0$。

<!--en:f9e0cfdc-->
::: {.slide title="特征核与闭式 RBF MMD"}

<!--en:f95f4d1b-->
[无穷维特征空间]{.kicker}

<!--en:7fe823e5-->
任何有限多项式核（如 $k(x, x') = xx' + x^2 x'^2$）都对高阶矩盲视。选取带长度尺度 $\ell > 0$ 的 **RBF（高斯）核** $k(x, x') = \exp\!\big(-\frac{\|x - x'\|^2}{2\ell^2}\big)$ 可同时比较所有阶矩：

<!--en:4e145042-->
- **无穷特征展开**：分解 $e^{-(x-x')^2/(2\ell^2)} = e^{-x^2/(2\ell^2)}e^{-x'^2/(2\ell^2)}\sum_{j=0}^\infty \frac{(xx'/\ell^2)^j}{j!}$ 揭示了无穷多个阻尼单项式特征 $\varphi_j(x) = \frac{x^j}{\ell^j\sqrt{j!}}e^{-x^2/(2\ell^2)}$ 上的内积。

<!--en:8a11cc3e-->
- **特征核性质**：因为这些特征区分一切分布，$\textrm{MMD}(P, Q) = 0 \iff P = Q$，使 RBF-MMD 成为概率分布上的真正度量（Gretton et al., 2012）。

<!--en:a6da5bbc-->
- **高斯上的闭式解（$\ell = 1$）**：利用 $Z \sim \mathcal{N}(\mu, s^2)$ 时 $\mathbb{E}[e^{-Z^2/(2\ell^2)}] = (1 + s^2/\ell^2)^{-1/2}e^{-\mu^2/(2(\ell^2+s^2))}$：
  - 在 $\mathcal{N}(0, 1)$ 对 $\mathcal{N}(0, 4)$ 上，$x - x' \sim \mathcal{N}(0, 2)$、$y - y' \sim \mathcal{N}(0, 8)$、$x - y \sim \mathcal{N}(0, 5)$，得 $\textrm{MMD}^2 = \frac{1}{\sqrt{3}} + \frac{1}{\sqrt{9}} - \frac{2}{\sqrt{6}} \approx 0.0942$。
  - 在平移高斯 $\mathcal{N}(0, 1)$ 对 $\mathcal{N}(d, 1)$ 上，$\textrm{MMD}^2 = \frac{2}{\sqrt{3}}(1 - e^{-d^2/6})$，当 $d \gg \ell$ 时饱和。

<!--en:82330c4f-->
::: {.slide title="基于样本的无偏 U-统计量估计"}

<!--en:4b32e6e7-->
[无需评判器的双样本检验]{.kicker}

<!--en:55ce74ed-->
给定有限样本 $\{x_i\}_{i=1}^n \sim P$ 与 $\{y_j\}_{j=1}^m \sim Q$，剔除对角自配对项（$i = j$，否则会使组内相似度向上偏置 $k(x_i, x_i)/n = 1/n$）即得无偏 U-统计量估计：

<!--en:4bf38f5e-->
::: {.slide title="见证函数与尾部梯度消失"}

<!--en:d7eb4770-->
[为何固定带宽 MMD 较为近视]{.kicker}

<!--en:6ce68d3e-->
哪一个检验函数 $g^\star \in \mathcal{G}$ 在 $\textrm{MMD}(P, Q)$ 中达到最大差距？

<!--en:575e5de5-->
- **闭式见证函数**：由 柯西–施瓦茨 有 $\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$，因此最优审计员（**见证函数**）为：
  $$g^\star(x) \propto \mathbb{E}_{X \sim P}[k(x, X)] - \mathbb{E}_{Y \sim Q}[k(x, Y)]$$

<!--en:2d769f81-->
- **符号穿越**：在 $P$ 占优处为正、在 $Q$ 占优处为负（对 $\mathcal{N}(0, 1)$ 与 $\mathcal{N}(0.5, 1)$ 在 $x = 0.25$ 处穿过 $0$）。

<!--en:8f0d9442-->
- **尾部梯度消失**：生成器沿 $\nabla g^\star(y)$ 将样本向上坡推，但在尾部几个长度尺度 $\ell$ 之外，$g^\star(x)$ 铺平为 $0$。

<!--en:7edcacb1-->
::: {.slide title="最优传输与 Wasserstein-1 距离"}

<!--en:c4c11ecd-->
[搬运概率质量]{.kicker}

<!--en:95ddc565-->
要在*任意*间距 $d$ 下保持稳健梯度，必须引入空间的底层距离 $\|x - y\|$。**传输计划**（或*耦合*）$\gamma \in \Pi(P, Q)$ 是边缘分布分别为 $P$ 与 $Q$ 的 $(x, y)$ 联合分布：

<!--en:87de636d-->
- **物理含义（Monge, 1781）**：$\gamma(x, y)$ 指定从源头 $x$ 运往土坑 $y$ 的土方量；$W_1(P, Q)$ 是将 $P$ 重塑为 $Q$ 所需的最小总**质量 $\times$ 距离**功。

<!--en:ada6153d-->
- **在任意间距 $d$ 下精确还原距离**：
  - **不相交点质量（$\delta_0$ 对 $\delta_d$）**：唯一耦合将全部质量放在 $(0, d)$，得 $W_1(\delta_0, \delta_d) = |d|$，梯度为 $\pm 1$。
  - **平移高斯（$\mathcal{N}(0, 1)$ 对 $\mathcal{N}(d, 1)$）**：平移 $y = x + d$ 代价为 $d$，且由 Jensen 不等式 $\mathbb{E}_\gamma|x - y| \ge |\mathbb{E}_P[X] - \mathbb{E}_Q[Y]| = |d|$，因此对所有 $d > 0$ 有 $W_1 = |d|$ 且斜率恒为 $1$。

<!--en:f7f276e8-->
::: {.slide title="可视化传输计划与一维 CDF 面积"}

<!--en:70c5b66c-->
[Monge–Kantorovich 几何]{.kicker}

<!--en:80e7dc69-->
在实轴上，将原子 $\{0, 1, 2, 3, 4, 5\}$ 上偏左的分布 $P$ 重塑为偏右的分布 $Q$，需将质量搬过各区间，竖直差距 $|F_P(t) - F_Q(t)|$ 之和等于 $W_1 = 1.7$：

<!--en:b1d55e7c-->
::: {.slide title="Kantorovich–Rubinstein 对偶：1-Lipschitz 评判器"}

<!--en:80bb47a7-->
[从原线性规划到对偶 IPM]{.kicker}

<!--en:dec3ead4-->
线性规划强对偶将原最优传输在耦合 $\gamma \in \Pi(P, Q)$ 上的下确界转化为 **1-Lipschitz 评判器**上的对偶 IPM 上确界：

<!--en:eaabee37-->
- **一行弱对偶**：因对 $\|g\|_{\textrm{Lip}} \le 1$ 逐点有 $g(x) - g(y) \le \|x - y\|$，取 $\mathbb{E}_\gamma$ 即得 $\mathbb{E}_P[g] - \mathbb{E}_Q[g] \le \mathbb{E}_\gamma[\|x - y\|]$。

<!--en:1b677f5b-->
::: {.slide title="精确一维最优传输：CDF 之间的面积"}

<!--en:cf399190-->
[实轴上的四步证明]{.kicker}

<!--en:905d3628-->
在一维情形下，Kantorovich–Rubinstein 对偶与原最优传输双双坍缩为累积分布函数 $F_P(t) = \Pr(X \le t)$ 与 $F_Q(t) = \Pr(Y \le t)$ 之间的面积：

<!--en:097ceeb6-->
- **步骤 1（任意计划的下界）**：写作 $|X - Y| = \int \mathbf{1}(t \text{ between } X \text{ and } Y)\,dt$ 并取 $\mathbb{E}_\gamma$，可见穿过 $t$ 的净质量至少为 $|\gamma(X \le t < Y) - \gamma(Y \le t < X)| = |F_P(t) - F_Q(t)|$。

<!--en:82c6ada4-->
- **步骤 2（单调分位数耦合达到该面积）**：令 $U \sim \mathrm{Unif}(0, 1)$ 并配对分位数 $X = F_P^{-1}(U)$、$Y = F_Q^{-1}(U)$。因 $X$ 与 $Y$ 绝不在任何 $t$ 处反向搬运质量，其代价恰好等于 $\int |F_P(t) - F_Q(t)|\,dt$。

<!--en:472e7d9a-->
- **步骤 3 与 4（最优 1-Lipschitz 对偶评判器）**：由 Fubini 定理，$\mathbb{E}_P[g] - \mathbb{E}_Q[g] = \int_{-\infty}^\infty g'(t)(F_Q(t) - F_P(t))\,dt$，在斜率 $g'(t) = \textrm{sign}(F_Q(t) - F_P(t)) \in \{\pm 1\}$ 处达到 $\int |F_P(t) - F_Q(t)|\,dt$。$\blacksquare$

<!--en:fd129a4b-->
::: {.slide title="验证一维传输：CDF 面积对 36 变量线性规划"}

<!--en:e0b5c40b-->
[六点算例]{.kicker}

<!--en:63f816d6-->
在 6 点基准上，累加五个 CDF 差距（$0.25 + 0.35 + 0.50 + 0.35 + 0.25 = 1.7$）、求解 36 变量线性规划，以及计算单调分位数耦合均返回 $W_1 = 1.7000$：

<!--en:3d182dad-->
::: {.slide title="平方代价 W₂ 与 Fréchet Inception 距离"}

<!--en:75397cce-->
[严格凸性与高斯闭式解]{.kicker}

<!--en:3d3fb126-->
将 $|x - y|$ 替换为平方距离 $\|x - y\|^2$ 定义了 **Wasserstein-2（$W_2$）**：

<!--en:f60054eb-->
- **严格一维解交叉**：对 $x < x'$ 且 $y < y'$，解开交叉节省 $2(x' - x)(y' - y) > 0$，使单调分位数耦合严格唯一。

<!--en:61f99f2c-->
- **Fréchet Inception 距离（FID）**：多元高斯 $W_2^2$ 在特征空间中评估图像生成器。

<!--en:d85e368b-->
::: {.slide title="熵正则化与 Gibbs 核"}

<!--en:6a6e33c0-->
[快速可微传输]{.kicker}

<!--en:e49297bd-->
在维度 $n \ge 2$ 时，不存在一维 CDF 公式，且求解 $N^2$ 变量线性规划耗时 $\mathcal{O}(N^3 \log N)$。**熵正则化最优传输**（Cuturi, 2013）加入强度为 $\varepsilon > 0$ 的熵惩罚以鼓励光滑计划：

<!--en:e2711366-->
- **拉格朗日对角缩放解**：为行和 $\sum_j \gamma_{ij} = p_i$ 与列和 $\sum_i \gamma_{ij} = q_j$ 引入乘子 $\xi_i$ 和 $\zeta_j$，令 $\frac{\partial \mathcal{L}}{\partial \gamma_{ij}} = C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$ 得：
  $$\gamma_{ij} = e^{\xi_i/\varepsilon} e^{-C_{ij}/\varepsilon} e^{\zeta_j/\varepsilon} \iff \boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\,\mathbf{K}\,\textrm{diag}(\mathbf{b}), \qquad K_{ij} = e^{-C_{ij}/\varepsilon}$$

<!--en:f571ab7c-->
- 最优正则化耦合只是将逐元素 **Gibbs 核** $\mathbf{K} = e^{-\mathbf{C}/\varepsilon}$ 按正行、列向量 $\mathbf{a}, \mathbf{b} > \mathbf{0}$ 缩放。

<!--en:6c6b1d37-->
::: {.slide title="Sinkhorn 矩阵缩放与 ε 权衡"}

<!--en:598903a0-->
[交替边缘投影]{.kicker}

<!--en:4e8d1f1f-->
为了对 $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\mathbf{K}\textrm{diag}(\mathbf{b})$ 施加 $\boldsymbol{\gamma}_\varepsilon^\top\mathbf{1} = \mathbf{q}$ 与 $\boldsymbol{\gamma}_\varepsilon\mathbf{1} = \mathbf{p}$，**Sinkhorn–Knopp** 交替执行两次 $\mathcal{O}(N^2)$ 矩阵向量除法：

<!--en:f6de1946-->
- **GPU 上可微**：梯度直接反向传播穿过展开的 Sinkhorn 步骤。

<!--en:069fc4fc-->
- **$\varepsilon$ 权衡**：大 $\varepsilon$ 收敛快但模糊 $\boldsymbol{\gamma}_\varepsilon$；小 $\varepsilon \to 0$ 还原精确线性规划，但步数暴涨（从 $\varepsilon = 0.5$ 到 $0.1$ 增长超 $800\times$）。

<!--en:a74f6faa-->
::: {.slide title="6 点网格上随 ε 变化的 Sinkhorn 收敛"}

<!--en:45dde93b-->
[清晰度对迭代预算]{.kicker}

<!--en:944cae14-->
在平方代价 $C_{ij} = (x_i - x_j)^2$（$10$ 条单调路径上 $W_2^2 = 3.50000$）下，将 $\varepsilon$ 从 $2.0$ 降至 $0.1$ 把热力图锐化成精确阶梯，同时将迭代次数从 $50$ 推升至 $\sim 150{,}000$：

<!--en:71d18e80-->
::: {.slide title="固定核与评判器：维度灾难"}

<!--en:495176f8-->
[统计与计算权衡]{.kicker}

<!--en:aa94fd64-->
- **固定核 MMD**：闭式 $\mathcal{O}(N^2)$ U-统计量，在任意维度 $n$ 下具有**与维度无关的样本误差 $\mathcal{O}(N^{-1/2})$**，但当 $d \gg \ell$ 时尾部梯度消失。

<!--en:c345af60-->
- **Wasserstein-1（$W_1$）**：在所有距离 $d$ 上保持单位梯度，但样本间经验 $W_1$ 在 $n > 2$ 时遭遇**维度灾难 $\mathcal{O}(N^{-1/n})$**（因此 WGAN 需要限制在神经评判器类内）。

<!--en:4d28ff36-->
::: {.slide title="概念检验：经验 TV、一维 W₁ 与评判器"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:143d94c2-->
检验你对 IPM 与最优传输的理解：

<!--en:3c981388-->
1. **经验全变差的失效**：从 $\mathcal{N}(0, 1)$ 独立抽取两组各 $N = 1{,}000$ 个点的样本。两个经验分布 $\hat{P}_N$ 与 $\hat{Q}_N$ 之间的精确全变差距离是多少？无偏 RBF-$\textrm{MMD}^2$ 估计量又会报告多少？

<!--en:e65f8acc-->
2. **缩放下的一维 Wasserstein 与 TV**：对支撑在原子 $\{0, 1, 2\}$ 上的 $P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$，计算 $\textrm{TV}(P, Q)$ 与 $W_1(P, Q)$。若将原子拉伸到 $\{0, 2, 4\}$，两者分别会怎样？

<!--en:e0d01c7c-->
3. **方差偏移的最优评判器**：对 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(0, 4)$，一维单调耦合映射 $X \mapsto Y = 2X$。利用该耦合计算 $W_1(P, Q)$ 并指出最优 1-Lipschitz 评判器 $g^\star(x)$。

<!--en:7d39c680-->
::: {.slide title="概念检验：经验 TV、一维 W₁ 与评判器（续）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:557b98b6-->
**解答**：

<!--en:a4ccc99b-->
1. **经验 TV**：因为连续抽样几乎必然没有公共点，第一组样本的示性函数给出 $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.0$，而无偏 RBF-$\textrm{MMD}^2$ 抵消了一阶噪声，报告 $\approx 0.000 \pm 0.002$。

<!--en:3b021fee-->
2. **3 原子上的一维 $W_1$**：$\textrm{TV} = 0.4$。CDF 分别为 $F_P = (0.6, 0.9, 1.0)$ 与 $F_Q = (0.2, 0.7, 1.0)$，单位区间上的差距为 $|F_P - F_Q| = (0.4, 0.2)$，因此 $W_1 = 0.4(1) + 0.2(1) = 0.6$。将原子拉伸到 $\{0, 2, 4\}$ 使区间宽度加倍（$\Delta x = 2$），使 $W_1 \to 1.2$ 翻倍，而 $\textrm{TV} = 0.4$ 保持不变。

<!--en:5f61d7a1-->
3. **高斯方差偏移**：在 $Y = 2X$ 下，$|X - Y| = |X|$，因此 $W_1 = \mathbb{E}_{X \sim \mathcal{N}(0,1)}[|X|] = \sqrt{2/\pi} \approx 0.798$。因 $t < 0$ 时 $F_P(t) < F_Q(t)$、$t > 0$ 时 $F_P(t) > F_Q(t)$，最优评判器斜率为 $g'(t) = -\textrm{sign}(t)$，得 $g^\star(x) = -|x|$（将过宽的样本向内拉）。

<!--en:156441ab-->
::: {.slide title="小结：积分概率度量与最优传输"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:94793579-->
| 方法 / 距离 | 数学定义 | 样本复杂度 / 计算 | 几何视野与深度学习作用 |

<!--en:aa94c719-->
| **IPM 模板** | $\sup_{g \in \mathcal{G}}(\mathbb{E}_P[g] - \mathbb{E}_Q[g])$ | 由审计函数类 $\mathcal{G}$ 的丰富度决定 | 统一 TV（$|g|\le 1/2$）、MMD（RKHS 球）与 $W_1$（$\textrm{Lip}_1$） |

<!--en:8360916c-->
| **核 MMD** | $\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = (\mathbb{E}[k_{PP} + k_{QQ} - 2k_{PQ}])^{1/2}$ | 任意维度 $n$ 下均为 $\mathcal{O}(N^{-1/2})$；闭式 U-统计量 | RBF 核为特征核；适合双样本检验，$d \gg \ell$ 时趋平 |

<!--en:2c5aefee-->
| **Wasserstein-1（$W_1$）** | $\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\| = \sup_{\|g\|_{\textrm{Lip}}\le 1}(\mathbb{E}_P g - \mathbb{E}_Q g)$ | 一维：$\int |F_P - F_Q|\,dt$；$n$ 维经验速率 $\mathcal{O}(N^{-1/n})$ | 任意间距 $d$ 下保持恒定单位斜率；WGAN 的理论基石 |

<!--en:1defb0bb-->
| **Wasserstein-2（$W_2$）** | $(\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\|^2)^{1/2}$ | 一维下单调计划唯一；高斯有闭式 Fréchet 距离 | 惩罚交叉路径；支撑 FID 评估与流匹配最优传输 |

<!--en:f5f6e816-->
| **Sinkhorn 熵正则化 OT** | $\min_{\gamma \in \Pi(\mathbf{p},\mathbf{q})} \langle \boldsymbol{\gamma}, \mathbf{C} \rangle + \varepsilon \langle \boldsymbol{\gamma}, \log \boldsymbol{\gamma} - \mathbf{1} \rangle$ | $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})e^{-\mathbf{C}/\varepsilon}\textrm{diag}(\mathbf{b})$；每步 $\mathcal{O}(N^2)$ | 快速且 GPU 可微的传输；以模糊度（$\varepsilon$）换取迭代次数 |
