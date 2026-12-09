<!--en:168ab129-->
# 符号

<!--en:dbaf2a9a-->
在一部横跨线性代数、微积分、概率论、优化与现代神经网络架构的著作中，清晰一致的符号体系能让数学思想与代码之间的对应一目了然。全书遵循统一的排版层级：小写斜体字母（$x$）表示标量，粗体小写字母（$\mathbf{x}$）表示向量，粗体大写字母（$\mathbf{X}$）表示矩阵，无衬线大写字母（$\mathsf{X}$）表示高阶张量，花体字母（$\mathcal{X}$）表示集合，大写斜体字母（$X$）表示随机变量。

<!--en:3a7674bd-->
在下面的参考列表中，以“某……”表述的条目表示通用的排版约定（例如，“$x$：某标量”意味着小写斜体字母通常表示标量），而直接写明具体名称的条目则表示具有特定固定含义的符号，例如“$\mathbb{R}$：实数集”。

<!--en:38fc2576-->
由于字母表有限，少数常用字母在不同子领域中承担了不止一种含义。在每一种情况下，符号的语法形式与上下文都能明确消歧：例如，sigmoid 函数 $\sigma(\cdot)$ 带有括号参数，标准差 $\sigma_X$ 带有随机变量下标，奇异值 $\sigma_i(\mathbf{X})$ 带有索引并作用于矩阵，而扩散模型的噪声调度 $\sigma_t$ 则以时间 $t$ 为下标。下文对可能产生歧义的符号均作了明确说明。引入较多领域专用符号的章节也会在开篇附有专门的符号表，包括优化（:numref:`tab_mdl-opt-notation`）、信息论（:numref:`tab_mdl-it-notation`）、动力学（:numref:`tab_mdl-dyn-notation`）、强化学习（:numref:`tab_rl_notation`）、生成对抗网络（:numref:`tab_gan_notation`）以及扩散模型（:numref:`tab_diffusion-notation`）。本章最后几节汇总了若干进阶主题的核心符号。

<!--en:b543a219-->
## 数值对象

<!--en:1553b069-->
* $x$：某标量

<!--en:6f7adca9-->
* $\mathbf{x}$：某向量（默认为列向量）

<!--en:9039f3bc-->
* $(x_1, \ldots, x_n)$：行内书写的、元素为 $x_1, \ldots, x_n$ 的列向量；正文中矩阵的某一行也采用相同写法，如“行 $(0, 1, 2)$ 和 $(3, 4, 5)$”

<!--en:c4155746-->
* $\mathbf{X}$：某矩阵

<!--en:5382b6c0-->
* $\mathsf{X}$：多于两个轴的某张量

<!--en:a6b889b3-->
* $\mathbf{I}$：维度由上下文确定的单位矩阵（主对角线元素为 $1$、其余位置均为 $0$ 的方阵）

<!--en:8a2976ff-->
* $\mathbf{0}$、$\mathbf{1}$：维度由上下文确定的全零向量与全一向量

<!--en:e6f5ea3a-->
* $x_i$：向量 $\mathbf{x}$ 的 $i^\textrm{th}$ 个元素

<!--en:fba12516-->
* $x_{ij}$、$[\mathbf{X}]_{i,j}$：矩阵 $\mathbf{X}$ 第 $i$ 行第 $j$ 列的元素

<!--en:fcd1b3c7-->
## 集合论

<!--en:66d52d87-->
* $\mathcal{X}$：某集合

<!--en:53f0b6d2-->
* $\mathbb{R}$：实数集

<!--en:0bb19b3c-->
* $\mathbb{R}^n$：$n$ 维实向量集合

<!--en:a77cb2f0-->
* $\mathbb{R}^{a\times b}$：$a$ 行 $b$ 列实矩阵集合

<!--en:2af64644-->
* $|\mathcal{X}|$：集合 $\mathcal{X}$ 的基数（元素个数）

<!--en:add2aa69-->
* $\mathcal{A}\cup\mathcal{B}$：集合 $\mathcal{A}$ 与 $\mathcal{B}$ 的并集

<!--en:288bba92-->
* $\mathcal{A}\cap\mathcal{B}$：集合 $\mathcal{A}$ 与 $\mathcal{B}$ 的交集

<!--en:b3f689c6-->
* $\mathcal{A}\setminus\mathcal{B}$：集合差（属于 $\mathcal{A}$ 但不属于 $\mathcal{B}$ 的元素）

<!--en:c7827ae0-->
## 函数与运算符

<!--en:fb5d3c14-->
* $f(\cdot)$：某函数

<!--en:e82af5d0-->
* $\log(\cdot)$：自然对数（以 $e$ 为底）

<!--en:d1fa7655-->
* $\log_2(\cdot)$：以 $2$ 为底的对数

<!--en:102e2f62-->
* $\exp(\cdot)$：指数函数

<!--en:75fcc17d-->
* $\sigma(\cdot)$：logistic sigmoid 函数，$\sigma(x) = 1/(1 + e^{-x})$

<!--en:3108b61c-->
* $\mathrm{softmax}(\mathbf{o})$：softmax 向量，其各元素为 $\exp(o_i) / \sum_j \exp(o_j)$

<!--en:5be09752-->
* $\mathbf{1}(\cdot)$：指示函数，当布尔参数为真时等于 $1$，否则为 $0$（通过带有参数来与全一向量 $\mathbf{1}$ 区分）

<!--en:734d3617-->
* $\operatorname{argmax}_x f(x)$、$\operatorname{argmin}_x f(x)$：使 $f(x)$ 取得最大值或最小值的 $x$

<!--en:83e60b16-->
* $\sum$：对一组元素求和

<!--en:06207a7e-->
* $\prod$：对一组元素求积

<!--en:dcdf5e98-->
* $O(\cdot)$：相差常数因子以内的渐近上界，如 $O(n^2)$ 次运算的开销

<!--en:6fe9b800-->
* $\propto$：正比于（两边相差一个与所关注变量无关的常数因子）

<!--en:1a4dc64e-->
* $\stackrel{\textrm{def}}{=}$：按定义等于（用于定义左侧符号）

<!--en:24e95e8f-->
## 线性代数

<!--en:2b69e940-->
* $(\cdot)^\top$：向量或矩阵的转置

<!--en:8e257c98-->
* $\mathbf{X}^{-1}$：方阵 $\mathbf{X}$ 的逆矩阵

<!--en:f758a663-->
* $\mathbf{X}^{+}$：矩阵 $\mathbf{X}$ 的Moore–Penrose 伪逆

<!--en:8069dc7a-->
* $\langle \mathbf{x}, \mathbf{y} \rangle$：向量 $\mathbf{x}$ 与 $\mathbf{y}$ 的内积（点积），也写作 $\mathbf{x}^\top \mathbf{y}$

<!--en:cc0f7397-->
* $\odot$：Hadamard（按元素）积

<!--en:2e0e7e5c-->
* $[\cdot, \cdot]$：向量或矩阵的连结

<!--en:f5af0971-->
* $\|\cdot\|_p$：$\ell_p$ 向量范数

<!--en:b1629f49-->
* $\|\cdot\|$：欧几里得（$\ell_2$）范数

<!--en:b6102a93-->
* $\|\mathbf{X}\|_2$：矩阵 $\mathbf{X}$ 的谱范数（算子范数），等于其最大奇异值

<!--en:59374292-->
* $\|\mathbf{X}\|_F$：矩阵 $\mathbf{X}$ 的 Frobenius 范数，等于其所有元素的 $\ell_2$ 范数

<!--en:c08cca10-->
* $\|\mathbf{X}\|_*$：矩阵 $\mathbf{X}$ 的核范数（迹范数），等于其所有奇异值之和

<!--en:83a161a4-->
* $\operatorname{diag}(\mathbf{x})$：主对角线元素为向量 $\mathbf{x}$ 各分量的对角矩阵

<!--en:67f2c341-->
* $\operatorname{rank}\mathbf{X}$、$\operatorname{tr}\mathbf{X}$、$\det\mathbf{X}$：矩阵 $\mathbf{X}$ 的秩、迹和行列式

<!--en:02170e28-->
* $\lambda_i$、$\lambda_{\max}(\mathbf{X})$：方阵的某特征值，以及对称矩阵 $\mathbf{X}$ 的最大特征值

<!--en:e198b385-->
* $\sigma_i(\mathbf{X})$：矩阵 $\mathbf{X}$ 的 $i^\textrm{th}$ 大奇异值（不要与 sigmoid 函数 $\sigma(\cdot)$ 混淆）

<!--en:26003fb6-->
* $\kappa(\mathbf{X})$：矩阵 $\mathbf{X}$ 的条件数，等于其最大非零奇异值与最小非零奇异值之比

<!--en:6381befc-->
* $\rho(\mathbf{X})$：方阵 $\mathbf{X}$ 的谱半径，等于其所有特征值中最大的绝对值（模）（不要与下方的相关系数 $\rho(X, Y)$ 混淆）

<!--en:c322f183-->
* $\mathbf{X}\succeq 0$、$\mathbf{X}\succ 0$：对称矩阵 $\mathbf{X}$ 为半正定矩阵（$\mathbf{X}\succeq 0$）或正定矩阵（$\mathbf{X}\succ 0$）

<!--en:60cfb36d-->
## 微积分

<!--en:bdb91049-->
* $\frac{dy}{dx}$、$f'(x)$：$y$ 关于 $x$ 的导数，以及 $f$ 在 $x$ 处的导数

<!--en:f952525c-->
* $\frac{\partial y}{\partial x}$：$y$ 关于 $x$ 的偏导数

<!--en:dcee0dfb-->
* $\nabla_{\mathbf{x}} y$：标量 $y$ 关于向量 $\mathbf{x}$ 的梯度

<!--en:33e03308-->
* $\mathbf{J}$、$\frac{\partial \mathbf{f}}{\partial \mathbf{x}}$：向量值函数 $\mathbf{f}$ 关于 $\mathbf{x}$ 的雅可比矩阵

<!--en:fb49d508-->
* $\nabla^2 f$：$f$ 的海森矩阵，包含其所有二阶偏导数

<!--en:36e0899e-->
* $\nabla \cdot \mathbf{f}$、$\Delta f$：向量场 $\mathbf{f}$ 的散度，以及标量函数 $f$ 的拉普拉斯算子

<!--en:8785498d-->
* $\int_a^b f(x) \,dx$：$f$ 关于 $x$ 从 $a$ 到 $b$ 的定积分

<!--en:7704e7ef-->
* $\int f(x) \,dx$：$f$ 关于 $x$ 的不定积分（原函数）

<!--en:41832806-->
## 概率论与信息论

<!--en:f4e1706c-->
* $X$：某随机变量

<!--en:ff5c8c1d-->
* $P$：某概率分布

<!--en:7c064ec6-->
* $X \sim P$：随机变量 $X$ 服从分布 $P$

<!--en:23431f0e-->
* $P(X=x)$：随机变量 $X$ 取值 $x$ 这一事件所对应的概率

<!--en:3e1deb21-->
* $P(X \mid Y)$：给定 $Y$ 时 $X$ 的条件概率分布

<!--en:e56da4d5-->
* $p(\cdot)$：与分布 $P$ 关联的概率密度函数（PDF）或概率质量函数（PMF）

<!--en:c24c492c-->
* $\mathbb{E}[X]$：随机变量 $X$ 的期望

<!--en:ea850fe5-->
* $\mathbb{E}_{x \sim P}[f(x)]$：$x$ 从分布 $P$ 中采样时 $f(x)$ 的期望

<!--en:cf0c9ffa-->
* $X \perp Y$：随机变量 $X$ 与 $Y$ 统计独立

<!--en:a55dcb48-->
* $X \perp Y \mid Z$：给定 $Z$ 时随机变量 $X$ 与 $Y$ 条件独立

<!--en:3fcde23b-->
* $\sigma$、$\sigma_X$：一般意义下的某标准差，以及具体随机变量 $X$ 的标准差

<!--en:ffbcd637-->
* $\textrm{Var}(X)$：随机变量 $X$ 的方差，等于 $\sigma^2_X$

<!--en:b0dc3197-->
* $\textrm{Cov}(X, Y)$：随机变量 $X$ 与 $Y$ 的协方差

<!--en:c0c96095-->
* $\boldsymbol{\Sigma}$：某协方差矩阵

<!--en:5956b357-->
* $\rho(X, Y)$：$X$ 与 $Y$ 之间的Pearson 相关系数，等于 $\frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$

<!--en:c7936b1c-->
* $\mathcal{N}(\mu, \sigma^2)$：均值为 $\mu$、方差为 $\sigma^2$ 的一元高斯（正态）分布；$\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ 表示其多元形式

<!--en:72798c23-->
* $H(X)$、$h(X)$：离散随机变量 $X$ 的香农熵，以及连续随机变量 $X$ 的微分熵

<!--en:b99715fd-->
* $I(X; Y)$：随机变量 $X$ 与 $Y$ 之间的互信息

<!--en:0509fe36-->
* $D_{\textrm{KL}}(P\|Q)$：从分布 $P$ 到分布 $Q$ 的Kullback–Leibler（KL）散度（相对熵）

<!--en:1927e1b8-->
## 数据、模型与训练

<!--en:a07a11bd-->
* $n$：数据集中的样本数量

<!--en:03fa9b0e-->
* $d$：输入特征的数量（单个样本的维度）

<!--en:16ce3abd-->
* $\mathbf{x}^{(i)}$、$y^{(i)}$：$i^\textrm{th}$ 个样本的特征向量和目标标签

<!--en:0107d01d-->
* $\mathcal{D}$：某数据集，例如 $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$

<!--en:75138db0-->
* $\mathbf{X} \in \mathbb{R}^{n \times d}$：某设计矩阵或小批量矩阵，每行对应一个样本

<!--en:7a656ac6-->
* $\mathcal{B}$：包含 $|\mathcal{B}|$ 个样本的小批量

<!--en:c096f8d5-->
* $\hat{y}$：模型对目标 $y$ 的预测值

<!--en:63bf8d44-->
* $\mathbf{w}$、$b$：线性模型的权重向量和标量偏置

<!--en:288190d2-->
* $\mathbf{W}^{(\ell)}$、$\mathbf{b}^{(\ell)}$：第 $\ell$ 层的权重矩阵和偏置向量，例如 $\mathbf{W}^{(1)}$

<!--en:18bbe889-->
* $\theta$、$\boldsymbol{\theta}$：模型的参数（汇总为单个向量时写作粗体 $\boldsymbol{\theta}$）

<!--en:e3d2f287-->
* $l$、$\ell$：单个样本的损失函数

<!--en:c50e10e7-->
* $L$：在整个数据集或一个小批量上取平均的经验损失

<!--en:bcd6dd8e-->
* $\eta$：基于梯度的优化器的学习率（步长）

<!--en:08a8c7c8-->
* $\lambda$：$\ell_2$ 权重衰减惩罚项 $\frac{\lambda}{2}\|\mathbf{w}\|^2$ 的正则化强度

<!--en:77407414-->
* $t$、$T$：离散或连续时间步 $t$，以及序列的总长度 $T$

<!--en:6bdec9b0-->
* $\mathbf{x}_t$、$\mathbf{h}_t$：时间步 $t$ 处的输入和隐状态

<!--en:8eac3302-->
## 注意力机制与 Transformer

<!--en:f1492a82-->
这些符号在 :numref:`chap_attention` 中引入，并贯穿 :numref:`chap_transformers` 及其后续章节。

<!--en:e1817408-->
* $\mathbf{q}$、$\mathbf{k}_i$、$\mathbf{v}_i$：查询向量，以及第 $i$ 项对应的键向量和值向量（:numref:`sec_queries-keys-values`）

<!--en:0dc2f7fe-->
* $a(\mathbf{q}, \mathbf{k})$：某注意力评分函数，例如缩放点积注意力中的 $\mathbf{q}^\top \mathbf{k} / \sqrt{d}$

<!--en:80c27aca-->
* $\alpha(\mathbf{q}, \mathbf{k}_i)$：分配给第 $i$ 个键的注意力权重，通过对所有键的评分应用 softmax 函数得到

<!--en:53bf7480-->
* $\mathbf{Q}$、$\mathbf{K}$、$\mathbf{V}$：分别由 $n$ 个查询、$m$ 个键和 $m$ 个值按行堆叠而成的矩阵，缩放点积注意力将其映射为 $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$（:numref:`sec_attention-scoring-functions`）

<!--en:f54ed6a4-->
* $d$、$d_v$：查询与键的维度（宽度）$d$，以及值的维度 $d_v$

<!--en:3c50e9f1-->
* $H$、$d_h$：注意力头的数量和每个头的维度，$d_h = d/H$（:numref:`sec_multihead-attention`）

<!--en:c58b3d4a-->
## 状态空间模型

<!--en:a2a7e4cc-->
这些符号在 :numref:`chap_modern_rnn` 中引入。

<!--en:5c0964d0-->
* $\mathbf{A}$、$\mathbf{B}$、$\mathbf{C}$、$D$：状态空间模型的状态转移矩阵、输入投影、输出读出和直通（跳跃）项（:numref:`subsec_state-space`）

<!--en:b0759425-->
* $N$：每个通道的潜在状态维度

<!--en:403dc13d-->
* $\lambda_n$：对角状态矩阵的 $n^\textrm{th}$ 个对角元素（衰减率），其对应的状态分量每步按 $e^{\Delta \lambda_n}$ 衰减

<!--en:e3625723-->
* $\Delta$、$\Delta_t$：离散化步长（:numref:`subsec_zoh`），以及 Mamba 中依赖输入的（选择性）对应量（:numref:`sec_mamba`）

<!--en:c55e8f68-->
* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$：矩阵值循环状态，通过外积 $\mathbf{v}_t \mathbf{k}_t^\top$ 更新，并用查询 $\mathbf{q}_t$ 读取（:numref:`sec_matrix-state`）；此处将键维度写作 $d_k$，与值维度 $d_v$ 并列

<!--en:34b5c20e-->
* $\beta_t$：delta 更新规则的写入强度（学习率）（:numref:`sec_deltanet`）

<!--en:cbe6efec-->
## 强化学习

<!--en:c96e7fff-->
这些符号贯穿 :numref:`chap_reinforcement_learning` 与 :numref:`chap_deep_rl`；:numref:`tab_rl_notation` 提供了完整清单以及各符号的定义小节。

<!--en:599d1165-->
* $\mathcal{S}$、$\mathcal{A}$：状态空间与动作空间

<!--en:001349d1-->
* $s_t$、$a_t$、$r_t$：时间步 $t$ 处的状态、动作与标量奖励

<!--en:44054002-->
* $P(s' \mid s, a)$：马尔可夫转移核，给出在状态 $s$ 下执行动作 $a$ 后转移到状态 $s'$ 的概率

<!--en:06cd841a-->
* $r(s, a)$：在状态 $s$ 下执行动作 $a$ 所获得的期望即时奖励

<!--en:279ca80d-->
* $\gamma$：折扣因子，$\gamma \in [0, 1)$

<!--en:21544d8c-->
* $\tau$、$R(\tau)$：一条轨迹 $(s_0, a_0, r_0, s_1, \ldots)$ 及其折扣回报 $R(\tau) = \sum_t \gamma^t r_t$

<!--en:ac408b2c-->
* $\pi(a \mid s)$：随机策略，给出在状态 $s$ 下选择动作 $a$ 的概率；对于确定性策略，$\pi(s)$ 表示所选动作

<!--en:5f6b338a-->
* $\pi_\theta$、$J(\theta)$：以 $\theta$ 为参数的参数化策略，及其期望折扣回报

<!--en:2e31653a-->
* $V^\pi(s)$、$Q^\pi(s, a)$：策略 $\pi$ 下的状态价值函数与动作价值函数（分别表示从状态 $s$ 出发的期望回报，以及在状态 $s$ 执行动作 $a$ 后的期望回报）

<!--en:a7e33bab-->
* $V^*$、$Q^*$：最优状态价值函数与最优动作价值函数

<!--en:32e96a75-->
* $A^\pi(s, a)$：优势函数，$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$

<!--en:dc80fa03-->
* $\delta_t$：第 $t$ 步的时序差分（TD）误差

<!--en:c3a2bb6c-->
* $\epsilon$：$\epsilon$-贪心动作选择中的探索概率

<!--en:f351aaeb-->
## 生成对抗网络

<!--en:f1166b6a-->
这些符号属于 :numref:`chap_gans`；:numref:`tab_gan_notation` 列出了全部符号及其定义小节和文献中的常见替代写法。

<!--en:4bbfd87f-->
* $p$、$q$、$m$：真实数据密度、生成器的模型密度，以及两者的等权混合分布 $m = \tfrac12(p + q)$

<!--en:823ac510-->
* $x \sim p$、$x' \sim q$：从数据分布中采样的真实样本，以及从生成器中采样的合成样本

<!--en:4d71ce16-->
* $y$：样本的二元来源标签（真实数据为 $y = 1$，生成样本为 $y = 0$）

<!--en:e87417c0-->
* $z$、$G$：潜在噪声变量与生成器网络，生成样本 $x' = G(z)$

<!--en:36103bee-->
* $D$：评判器（或判别器）输出的真实度 logit，使得 $\sigma(D(x))$ 表示样本 $x$ 为真实的估计概率

<!--en:08d42f7f-->
* $V$：极小极大对数损失博弈的价值函数

<!--en:e8ec8891-->
* $\rho = p/q$、$\lambda = \log \rho$：似然比（密度比）与对数密度比

<!--en:20f2df45-->
* $\eta = p/(p + q)$：样本为真实的贝叶斯最优类别后验概率（注意，在 :numref:`chap_gans` 中，优化器步长写作 $h$ 而非 $\eta$）

<!--en:180c1813-->
* $f$、$D_f$：某散度函数及其 $f$-散度

<!--en:2d61659e-->
* $\Phi$、$d_{\mathrm{Rp}}$：配对（相对论）目标函数及其在最优评判器处的取值

<!--en:f0ad3ecb-->
* $\gamma$、$R_1$、$R_2$：梯度惩罚权重，以及分别在真实数据（$R_1$）和生成样本（$R_2$）上计算的零中心梯度惩罚

<!--en:29b79ea9-->
* $c$：某条件变量，例如类别标签或文本提示

<!--en:f23c6307-->
## 扩散模型

<!--en:03ec2647-->
这些符号属于 :numref:`chap_diffusion`，并与 :numref:`chap_mdl-dynamics`（:numref:`tab_mdl-dyn-notation`）的约定一致。全书采用单一统一的时间方向：干净数据位于 $t = 0$，纯噪声位于 $t = 1$，生成采样器从 $t = 1$ 反向积分至 $t = 0$。（注意，部分流匹配论文采用相反约定，见 :numref:`sec_diffusion-gaussian-paths`。）该章在 :numref:`tab_diffusion-notation` 中汇总了其全部符号以及相关论文中常见的替代记号。

<!--en:4467f835-->
* $\mathbf{x}_0$、$\boldsymbol{\epsilon}$：干净数据点与独立的标准高斯噪声向量，$\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$

<!--en:e2a8f576-->
* $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$：沿高斯概率路径在时间 $t \in [0, 1]$ 处的含噪状态

<!--en:cafaa6cb-->
* $\alpha_t$、$\sigma_t$：沿该路径的信号调度系数与噪声调度系数（不同于学习率或数据的标准差）

<!--en:65ffe1b2-->
* $\bar\alpha_t = \alpha_t^2$、$\beta(t)$：方差保持路径的平方信号系数及其速率（:numref:`sec_diffusion-gaussian-paths`）

<!--en:fe3627af-->
* $k$、$T$、$\beta_k$：DDPM 马尔可夫链的某一步、总步数以及第 $k$ 步加入的方差（:numref:`sec_diffusion-gaussian-paths`）

<!--en:1806198a-->
* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$：对数信噪比（log-SNR），从干净数据（$t=0$）处的 $+\infty$ 单调递减至纯噪声（$t=1$）处的 $-\infty$

<!--en:83b101f7-->
* $p_t$、$\nabla \log p_t$：时间 $t$ 处 $\mathbf{x}_t$ 的边缘密度及其分数函数

<!--en:871a4b2a-->
* $\hat{\mathbf{x}}_0$、$\hat{\boldsymbol{\epsilon}}$：去噪网络预测的后验期望 $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 与 $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$

<!--en:3d2c85b6-->
* $\mathbf{u}_t$、$\mathbf{u}_{\boldsymbol{\theta}}$、$\hat{\mathbf{u}}$：沿路径输运样本的概率流速度场、以 $\boldsymbol{\theta}$ 为参数并训练用于近似该速度场的神经网络，以及该网络预测的速度

<!--en:1a3753de-->
* $\bar{\mathbf{x}} = \mathbf{x}_t / \alpha_t$、$\bar\sigma = \sigma_t / \alpha_t$：坐标变换，在此坐标下每条高斯路径均可写作 $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma \boldsymbol{\epsilon}$，采样器也在此坐标中推进步长（:numref:`sec_diffusion-integration`）；此处的横线表示除以 $\alpha_t$，而非 $\bar\alpha_t = \alpha_t^2$ 中的平方含义

<!--en:90803d42-->
* $\mathbf{v} = \alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0$：$\mathbf{v}$-预测中的目标向量（:numref:`sec_diffusion-gaussian-paths`）

<!--en:ee4944bd-->
* $\tilde{\mathbf{u}}$：无分类器引导的速度场（:numref:`subsec_diffusion-images-guided`）

<!--en:853446e5-->
* $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$、$\mathbf{u}_{\textrm{ref}}$：时间 $t$ 与 $s$ 之间的平均速度，以及用于少步蒸馏损失中的参考速度（教师模型的预测 $\hat{\mathbf{u}}$ 或条件速度 $\boldsymbol{\epsilon} - \mathbf{x}_0$）（:numref:`sec_diffusion-few-step`）

<!--en:0c6982e3-->
* $c$、$\gamma$：某条件信号与引导尺度（:numref:`subsec_diffusion-images-guided`）

<!--en:75498650-->
[讨论](https://d2l.discourse.group/t/25)
