<!--en:846cfc4f-->
# 似然、加权与设计空间

<!--en:1251f191-->
在前面各节中，我们通过噪声或速度目标上的无权重平方误差训练扩散与流匹配模型，并按生成样本评估其质量。与 :numref:`chap_gans` 的对抗模型不同，扩散模型还为数据点赋予概率密度：:citet:`sohl2015deep` 与 :citet:`ho2020denoising` 证明，逆向马尔可夫链定义了一个潜在变量模型，其证据下界（ELBO）可分解为跨噪声水平的加权噪声预测回归之和；而概率流 ODE 则通过瞬时变量替换公式给出精确对数似然 :cite:`song2021score`。

<!--en:f1341191-->
此外，:citet:`Kingma.Salimans.Poole.ea.2021` 与 :citet:`Kingma.Gao.2023` 表明，若用对数信噪比 $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ 表述，所有标准扩散与流匹配目标都归结为同一个以函数 $w(\lambda)$ 加权的噪声预测误差积分。除损失加权外，:citet:`Karras.Aittala.Aila.ea.2022`（EDM）还将输入/输出预条件与训练噪声水平分布识别为独立的设计轴。本节推导离散与连续 ELBO，在三峰混合分布上对比精确流似然与变分界，借助隐含的对数信噪比权重 $w(\lambda)$ 统一文献中的各类目标，并在 Fashion-MNIST 上执行受控单因素消融实验。

<!--en:f4fd67ad-->
## 似然界

<!--en:a0d2ecd0-->
我们先将 :numref:`sec_diffusion-gaussian-paths` 的马尔可夫链写作生成模型并界定其似然；噪声回归随之水到渠成。

<!--en:d5fa52ba-->
### 作为潜在变量模型的马尔可夫链

<!--en:ed2f0518-->
前向链的第 $k$ 步收缩当前点并加噪，$\mathbf{x}_k = \sqrt{1 - \beta_k}\, \mathbf{x}_{k-1} + \sqrt{\beta_k}\, \boldsymbol\epsilon_k$，各步合成单次高斯抽样 $\mathbf{x}_k = \alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon$，其中 $\alpha_k^2 = \prod_{j \le k}(1 - \beta_j)$ 且 $\sigma_k^2 = 1 - \alpha_k^2$——正是时刻 $t_k = k/T$ 处的 VP 路径。记该前向链的分布为 $q$。生成模型通过可学习的高斯转移步逆向运行它：

<!--en:6ea44d1c-->
其中 $p(\mathbf{x}_T) = \mathcal{N}(\mathbf{0}, \mathbf{I})$，均值 $\boldsymbol\mu_{\boldsymbol\theta}$ 由网络计算，方差 $\nu_k$ 固定（$\sigma_k$ 仍表示路径的噪声尺度）。

<!--en:dfe8309f-->
$\mathbf{x}_0$ 的密度是将该联合分布对潜在变量 $\mathbf{x}_{1:T}$ 积分的结果——遍及 $T$ 份数据空间的积分无法直接计算。潜在变量上的任意分布 $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)$ 都可将其转化为期望 $p_{\boldsymbol\theta}(\mathbf{x}_0) = \mathbb{E}_{q}\big[p_{\boldsymbol\theta}(\mathbf{x}_{0:T}) / q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big]$；由于对数是凹函数，平均值的对数不小于对数的平均值（Jensen 不等式）。对负对数似然而言，这给出了上界：

<!--en:c5e598b9-->
这正是变分推断中的*证据下界*（ELBO，:numref:`sec_mdl-latent-em-elbo`）取反后的形式。在多数潜在变量模型中必须学习 $q$ 使其逼近真实后验；而此处前向链直接提供了它，无需学习其任何部分。不等式中的松弛间隙为 $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$，因此当给定 $\mathbf{x}_0$ 时学得的逆向链恰好原路回溯前向链，该界取紧。在数据上取平均后，该界至少等于交叉熵 $\mathbb{E}_{p}[-\log p_{\boldsymbol\theta}(\mathbf{x}_0)] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$，因此漏掉某个模式的模型会在该模式的每个点上付出代价。

<!--en:db15ae47-->
为比较两条链，我们代入各自的因子分解（上述 $p_{\boldsymbol\theta}$ 连乘式与 $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) = \prod_k q(\mathbf{x}_k \mid \mathbf{x}_{k-1})$），从而将上界拆分为每步一项：

<!--en:3e30ae1d-->
第 $k$ 项尚不能直接视作散度，因为学习步从 $\mathbf{x}_k$ 走向 $\mathbf{x}_{k-1}$，而前向步方向相反。贝叶斯法则将前向步翻转过来：由马尔可夫性，额外以 $\mathbf{x}_0$ 为条件不改变前向步，于是

<!--en:9e32b743-->
对 $k \ge 2$ 代入后，边缘分布之比逐项消去，$\prod_{k=2}^{T} q(\mathbf{x}_{k-1} \mid \mathbf{x}_0) / q(\mathbf{x}_k \mid \mathbf{x}_0) = q(\mathbf{x}_1 \mid \mathbf{x}_0) / q(\mathbf{x}_T \mid \mathbf{x}_0)$，其分子恰与 $k = 1$ 处剩余的前向步抵消。其余每个对数在期望下都是一个散度：

<!--en:f21b9390-->
*先验项* $L_T$ 检验前向链终点是否贴合采样器出发的高斯分布，*去噪项* $L_{k-1}$ 将每个学习步与*前向后验*（已知干净点时第 $k$ 步的逆转）比较，*重建项* $L_0$ 为最后一步打分。以 $\mathbf{x}_0$ 为条件使前向后验可直接计算：作为关于 $\mathbf{x}_{k-1}$ 的两个高斯（前向步与 $q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$）之积，它服从高斯分布（练习 :exref:`ex_design-space-forward-posterior` 完成了配方推导）：

<!--en:8a58f511-->
其均值是干净点与加噪点各自对 $\mathbf{x}_{k-1}$ 预测位置的加权平均，其方差低于前向步方差 $\beta_k$：两端已知，中间位置被牢牢钉住。

<!--en:c88c9d42-->
先验项与去噪项均在比较两个高斯分布，可用同一公式求值。对 $d$ 维各向同性高斯分布，

<!--en:22acdd36-->
这是 :numref:`subsec_gan_fit` 公式的特例。第一部分惩罚方差偏差，第二部分以第二个方差为单位惩罚均值偏差。

<!--en:583b8091-->
各项量级如何？最简单的情形可以手算。取一维标准正态数据 $\mathcal{N}(0, 1)$、步数 $T = 2$、$\beta_1 = \beta_2 = \tfrac12$（从而 $\alpha_1^2 = \tfrac12$ 且 $\alpha_2^2 = \tfrac14$）以及最优可学均值。先验项比较链终点 $\mathcal{N}(\alpha_2 x_0, \tfrac34)$ 与 $\mathcal{N}(0, 1)$，等于 $x_0^2/8 + 0.019$（平均 $0.144$）：两大步留下了不少 $x_0$ 信息。第二步的前向后验均值为 $\tfrac{\sqrt 2}{3}(x_0 + x_2)$、方差为 $\tilde\beta_2 = \tfrac13$，而最优学习步以基于 $x_2$ 的最佳估计取代均值中的 $x_0$（仍留有 $\tfrac34$ 的方差不确定性）。若取 $\nu_k = \beta_k$（前向步自身方差），期望上界为

<!--en:38306be6-->
这正是 $\mathcal{N}(0, 1)$ 的真实负对数似然：对高斯数据与该组方差，仅两步便使上界精确取等。重建项最易验证：给定 $x_1$ 时，干净点仍留有方差 $\tfrac12$（恰等于 $\nu_1$）的不确定性，因此 $L_0 = \tfrac12 \log(2\pi \cdot \tfrac12) + \tfrac12 = 1.072$。若改取 $\nu_2 = \tilde\beta_2$，则 $L_1$ 增至 $0.25$、总上界升至 $1.466$。背后原因值得铭记：前向后验知晓 $x_0$，因此方差较小；从 $x_2$ 出发的学习步不知晓它，其方差还必须包容这部分不确定性。到 $T = 1000$ 时，先验项近乎为零、每步都很小，训练信号主要由去噪项承载。

<!--en:a64206d7-->
### 从似然界到加权回归

<!--en:6fe9c849-->
每个去噪项比较的两个高斯分布方差均不依赖网络，因此由 :eqref:`eq_diffusion-gauss-kl`，只有均值之差涉及 $\boldsymbol\theta$：

<!--en:f9421773-->
当 $\nu_k = \tilde\beta_k$ 时常数项消失：每一步都要求网络预测前向后验的均值。

<!--en:87610964-->
网络不必直接输出该均值。将 $\mathbf{x}_0 = (\mathbf{x}_k - \sigma_k \boldsymbol\epsilon)/\alpha_k$ 代入 :eqref:`eq_diffusion-posterior` 并利用 $\sigma_k^2 = \beta_k + (1 - \beta_k)\sigma_{k-1}^2$，$\mathbf{x}_k$ 的系数合并为 $1/\sqrt{1 - \beta_k}$，均值化为

<!--en:09f5e99e-->
对接收 $\mathbf{x}_k$ 与 $k$ 的网络而言，除 $\boldsymbol\epsilon$ 外其余量皆已知，因此我们让它预测噪声并按同样方式构造均值：

<!--en:f6c18877-->
两个均值之差恰好是噪声误差的常数倍：

<!--en:773c3093-->
上界的每一项正是 :numref:`sec_diffusion-gaussian-paths` 在某一噪声水平上的噪声回归，只是附带了一个权重（对 $\nu_k = \tilde\beta_k$ 等于 $\beta_k / (2(1 - \beta_k)\sigma_{k-1}^2)$）。在第 $k$ 步中，信噪比 $\alpha_k^2/\sigma_k^2$ 缩小为原来的 $\sigma_k^2 / ((1 - \beta_k)\sigma_{k-1}^2) = 1 + \beta_k/((1 - \beta_k)\sigma_{k-1}^2)$ 分之一，因此用 $\lambda_k = \log(\alpha_k^2/\sigma_k^2)$ 表示，该权重为

<!--en:72a3a39d-->
上界按每一步降低的对数信噪比幅度为其赋权。下方代码单元沿本节 VP 链（$T = 1000$）打印两种权重，并与对数信噪比步长的一半并列。

<!--en:70dfbb6d-->
在步长较小处，$\nu_k = \tilde\beta_k$ 的权重等于对数信噪比步长的一半，而 $\nu_k = \beta_k$ 的权重仅在最初几步与之不同。两者都在对数信噪比骤降的首批步骤处最大：将打印的半步长翻倍，在 $k = 2$ 处为 $0.78$，在 $k = 10$ 处为 $0.157$。任何等时间步网格都无法回避这一点：即便 $\beta$ 为常数，第 $k$ 步也会使对数信噪比至少下降 $\log(k/(k-1))$（$k = 2$ 时为 $\log 2 \approx 0.69$，$k = 10$ 时为 $\log(10/9) \approx 0.105$）；而本节 $\beta$ 沿链递增，首批步骤降幅更大。越过前几十步后，两个权重均保持在 $0.01$ 附近或以下。:numref:`sec_diffusion-gaussian-paths` 的简单损失

<!--en:886be93e-->
（$k$ 在 $\{1, \ldots, T\}$ 上均匀采样）将所有权重设为 1，因此相对于变分界大幅淡化了低噪声步骤。然而 :citet:`ho2020denoising` 发现它反而产出更好的样本：那些低噪声步骤承载着图像的极细微细节（:numref:`subsec_diffusion-design-space-scales`），似然对其全额计分，而人眼几乎察觉不到。

<!--en:e9ed5cb8-->
随着步长趋零，加权和化为关于对数信噪比的积分：

<!--en:e2b46504-->
其中 $\mathbf{x}_\lambda$ 是路径上对数信噪比为 $\lambda$ 的点 :cite:`Kingma.Salimans.Poole.ea.2021`，积分从最小噪声水平 $\lambda_{\max}$ 到路径终点 $\lambda_{\min}$。简言之，连续变分界等于以权重 1 对噪声误差关于对数信噪比积分，再加上两端项。该极限要求步长在 $\lambda$ 上足够细，而离散链网格在数据端不满足此条件：无论 $T$ 多大，从第 1 步到第 2 步对数信噪比都会下降超过 $\log 2$，因此离散链上界在该处偏松（练习 :exref:`ex_design-space-weights-of-the-bound`）。

<!--en:12482cc8-->
### 混合分布上的似然实测

<!--en:63ba440e-->
有两个数值可度量训练网络的似然：变分界 :eqref:`eq_diffusion-elbo-continuous` 对应随机逆过程，而 :numref:`sec_diffusion-integration` 的概率流 ODE 是噪声到数据的确定性映射，其密度由变量替换给出。对精确向量场两者一致，对训练网络则未必。我们沿用 :numref:`sec_diffusion-gaussian-paths` 的混合分布方案，在 VP 路径上训练一个噪声预测器共 $20{,}000$ 步。

<!--en:225f161a-->
沿 $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 的轨迹，对数密度以 $-\nabla \cdot \mathbf{u}_t$ 的速率变化：流场将点推散之处，密度随之变稀。这就是 :numref:`sec_mdl-continuous-normalizing-flows` 的瞬时变量替换公式。从接近数据的微小时间 $t_{\min}$ 积分至标准高斯分布所在的 $t = 1$，即得

<!--en:d39b2bd2-->
`pf_nll` 在向数据端（场变化最快处）加密的 100 步上同步积分点坐标与累积散度。它采用经典的四阶 Runge–Kutta 法（:numref:`sec_mdl-euler-runge-kutta`），即 :numref:`sec_diffusion-samplers` 中 Heun 法的同族方法，每步求值四次。速度经 :numref:`sec_diffusion-gaussian-paths` 的换算由噪声预测得到；散度是 $2 \times 2$ 雅可比矩阵之迹，每坐标需计算一个前向模式导数——在 $d$ 维空间中每次求值需计算 $d$ 个导数，因此图像需要更廉价的估计（练习 :exref:`ex_design-space-hutchinson`）。我们从噪声约为信号 $1\%$ 的 $t_{\min} = 0.001$ 出发，以混合分布的精确噪声预测为参照。

<!--en:3835c530-->
现在我们从 `mix` 抽取 20,000 个测试点，在前 4,000 个点上分别用精确噪声预测器 `eps_exact` 与训练网络 `ema` 运行 `pf_nll`，将二者的概率流负对数似然与真实值 `-mix.log_prob(test)` 对比：

<!--en:735e69e5-->
精确场的概率流将真实的每点 2.5 奈特复现至约四位小数，验证了积分器的精度。训练网络的负对数似然距它仅千分之几奈特（配对差标准误约千分之一）。网络不仅学会了如何采样，而且真正学到了概率密度。

<!--en:57f2db83-->
变分界还需要两端项。先验项约为 $\tfrac12 \alpha_1^2 \|\mathbf{x}_0\|^2 \approx 2 \cdot 10^{-4}$ 奈特。末步输出围绕 $\hat{\mathbf{x}}_0$、方差为最小噪声水平 $e^{-\lambda_{\max}} = \sigma^2/\alpha^2$ 的高斯分布；由于 $\mathbf{x}_0 - \hat{\mathbf{x}}_0 = (\sigma/\alpha)(\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)$，有

<!--en:6354cc87-->
在代码打印前我们即可预估拆分结果。在二维空间、噪声水平 $0.01$ 下，第一部分约为 $-7.3$ 奈特（极窄高斯的对数归一化项）；第二部分约为 $1$（网络无法区分如此微小的噪声与数据自身变动，其期望平方误差的一半），因此 $L_0 \approx -6.3$。若总上界接近 2.5 奈特，积分项本身必约为 $2.5 + 6.3 \approx 8.8$ 奈特。两部分单独都不是似然，唯有二者之和才界定似然。

<!--en:647d8fe1-->
`bound` 通过均匀分层的 $\lambda$ 蒙特卡洛估计该积分。将上界定准到 $0.01$ 奈特需要数百万次网络求值；而当两个预测器共享相同的点、噪声水平与噪声时，大部分蒙特卡洛噪声相互抵消（:numref:`subsec_mdl-paired-comparisons`），比较二者之差所需求值少得多。因此 `bound` 在共享抽样上同时评估一组预测器。

<!--en:872fd08e-->
代码单元证实了预估：积分项约 8.75 奈特，两端项约 $-6.3$ 奈特。对精确场而言，在全部 20,000 个测试点上逐点配对计算的上界减真实负对数似然在 $0.015$ 标准误内为零，表明在最优预测器下连续上界在此精度内无松弛间隙。训练网络的上界比精确场高约千分之五奈特（配对差分辨至万分之五）。两种度量一致表明：在该混合分布上，该网络距最大似然仅千分之五奈特。

<!--en:54f9595e-->
### 简单损失对比变分界

<!--en:2d5f8698-->
上述结果尚未回答开篇之问。当容量充裕时，覆盖所有噪声水平的任意正权重都具有同一极小值点（精确噪声预测），因此任何权重都会如此接近。只有当网络容量不足以处处精确时，权重才起作用——它决定把误差分配到何处。因此我们分别在全宽度与 32 隐藏单元下，各用两个随机种子，以简单损失与变分界自身权重（均匀 $\lambda$，由 `bound_loss` 通过 `time_at` 采样）训练噪声预测器。为控制开销，八个模型各训练 10,000 步（上述模型预算的一半）。运行前不妨先预测：全宽度下两种权重应几乎一致；32 单元下，按变分界加权的模型理应取得更低的变分界（因为那正是其训练目标）。而简单损失把少得多的抽样放在近乎干净的点上，把更多抽样放在每条样本与流轨迹都要穿过的加噪水平上，因此在那里或许表现更好。

<!--en:fcf88413-->
每个模型从三方面打分：测试点上相对精确场的变分界配对差、概率流似然配对差，以及用共享噪声由祖先链生成样本在真实密度下的得分。对样本我们报告真实密度下的平均负对数似然与离群点（距每个模式均超三倍标准差的点）比例；真实数据本身得分约 2.47 奈特、离群约 1%。

<!--en:928b5178-->
全宽度下权重影响甚微：四个模型在两项指标上距精确场均在百分之二奈特以内，样本也难分伯仲，离群比例贴近真实数据。不过各自已在自身指标上略占先机——变分界上领先千分之一至千分之五奈特，流似然上领先千分之五至百分之一奈特。到 32 单元时分化扩大并波及样本：变分界加权模型取得更低的变分界（低百分之一至百分之二奈特）；而并非似然界的简单损失反而给出了更好的流似然（负对数似然低百分之一至百分之二）与更好的样本（样本负对数似然低百分之二至百分之六，离群点更少——约 1.5% 至 1.8% 对比 2.0% 至 2.3%）。在此混合分布上，按变分界训练并未给小网络带来最佳似然。原因正如预期——抽样落点不同：在 $[-10.05, 9.12]$ 上均匀采 $\lambda$ 把约 $7/19$（超过三分之一）的抽样放在点已近乎干净的 $\lambda = 2$ 以上，而在 VP 路径上均匀采 $t$ 仅放约十分之一在那里。

<!--en:b7e9512b-->
因此开篇问题的答案是否定的，但附带限定：简单损失不是似然界，而是换了权重的似然界被积函数。容量充裕时权重对任一似然的影响至多约百分之一奈特；容量受限时，它则在更紧的变分界与更好的流似然及样本质量之间权衡取舍。

<!--en:b77ff78d-->
## 作为加权的目标函数

<!--en:9e8895f3-->
变分界对每单位对数信噪比赋予相同权重，简单损失对链的每一步赋予相同权重，流匹配则在另一条路径上回归速度。换到同一个自变量下，它们只是同一个目标函数的三种加权。

<!--en:16a96aed-->
### 对数信噪比形式

<!--en:bb35f8a3-->
上述每个损失函数都抽取时间 $t$、构造 $\mathbf{x}_t$，再计算某个目标的平方误差。固定 $\mathbf{x}_t$ 时，每个目标都是噪声预测的仿射函数且标量斜率仅依赖 $t$，因此每个平方误差都可写成 $c(t)\, \|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$（因子 $c(t)$ 由目标与路径决定）。将积分变量从 $t$ 换为 $\lambda$，即得 :citet:`Kingma.Gao.2023` 的统一形式：

<!--en:73d84973-->
其中 $p(t)$ 为训练时间的采样密度。于是，一个损失完全由单个函数刻画——它在每个对数信噪比处对噪声误差赋予多大权重。变分界 :eqref:`eq_diffusion-elbo-continuous` 正是权重 $w \equiv 1$。

<!--en:448409c4-->
积分内部的期望不依赖路径：在相同 $\lambda$ 处，两条路径相差一个已知标量因子便持有完全相同的加噪点（:numref:`sec_diffusion-gaussian-paths`），因此网络面对的是同一个预测问题。调度仅通过权重函数以及端点 $\lambda_{\min}$ 与 $\lambda_{\max}$ 进入 $\mathcal{L}_w$；对变分界而言，端点相同的任意调度给出完全相同的损失 :cite:`Kingma.Salimans.Poole.ea.2021`。

<!--en:ada8b379-->
作为最简算例，考察线性路径上均匀 $t$ 的噪声损失（$c = p = 1$）。此时 $\sigma_t/\alpha_t = t/(1 - t) = e^{-\lambda/2}$，因此 $t = 1/(1 + e^{\lambda/2})$ 且 $|dt/d\lambda| = \tfrac18 \operatorname{sech}^2(\lambda/4)$。权重 $w(\lambda) = \tfrac14 \operatorname{sech}^2(\lambda/4)$ 是以信号与噪声等强的 $\lambda = 0$ 为中心的钟形峰，向两侧按 $e^{-|\lambda|/2}$ 衰减。

<!--en:d1c27fb2-->
### 文献目标的隐含权重

<!--en:fc11ddbc-->
其余目标需要两项换算。在 VP 路径上，:citet:`Salimans.Ho.2022` 的 $\mathbf{v}$-目标满足 $\hat{\mathbf{v}} - \mathbf{v} = (\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)/\alpha_t$，因此 $c = 1/\alpha_t^2 = 1 + e^{-\lambda}$。线性路径上的速度满足相同关系，且 $1/\alpha_t = 1 + e^{-\lambda/2}$。在均匀 $t$ 下，这给出下表所示权重（各相差常数因子；推导见练习 :exref:`ex_design-space-implied-weighting`）。自行抽取噪声水平的 EDM 行用到数据尺度 $\sigma_{\mathrm{data}}$，下文随 EDM 一并定义。

<!--en:da256756-->
| 目标 | 路径与噪声水平 | $w(\lambda)$ |

<!--en:c3891fb2-->
| 变分界（ELBO） | 任意路径 | $1$ |

<!--en:b4980c9a-->
| 噪声，DDPM | VP，线性 $\beta$，$t$ 均匀 | $\lvert dt/d\lambda\rvert$ |

<!--en:578f4130-->
| 噪声 | 线性，$t$ 均匀 | $\operatorname{sech}^2(\lambda/4)$，$\lambda = 0$ 处的钟形峰 |

<!--en:710fa150-->
| 噪声 | 余弦，$t$ 均匀 | $\operatorname{sech}(\lambda/2)$ |

<!--en:6028811a-->
| $\mathbf{v}$ | 余弦，$t$ 均匀 | $e^{-\lambda/2}$ |

<!--en:878d5ddc-->
| 速度（流匹配） | 线性，$t$ 均匀 | $e^{-\lambda/2}$ |

<!--en:8974faf6-->
| EDM | $\log(\sigma_t/\alpha_t) \sim \mathcal{N}(-1.2, 1.2^2)$ | $\mathcal{N}(\lambda; 2.4, 2.4^2)\,(e^{-\lambda} + \sigma_{\mathrm{data}}^2)$ |

<!--en:fec6f9e5-->
这类代数推导容易差一个常数因子，不妨让计算机核验其中两行以及 DDPM 权重的峰值。`weighting` 无需手推代数即可计算均匀 $t$ 下的 $w(\lambda)$：因子 $c(t)$ 是固定 $\mathbf{x}_t$ 时目标关于预测噪声斜率的平方（由 `x0_eps` 与 `target` 给出），$d\lambda/dt$ 则如 `rates` 一般通过前向模式微分求得。

<!--en:6469e729-->
速度权重在每位打印数字上都精确等于 $e^{-\lambda/2}$，而 $\mathbf{v}$ 权重从 $\lambda = -8$ 到 $4$ 均为同一曲线的 $0.64$ 倍。噪声端处的该常数 $0.642$ 正是 $2 \cdot 1.008/\pi$：本节余弦路径采用 :citet:`Nichol.Dhariwal.2021` 的形式 $\alpha_t \propto \cos\big(\tfrac{\pi}{2}(t + 0.008)/1.008\big)$，带 $0.008$ 微小偏移并重缩放使其从 1 起步，因此其角度推进略慢于 $\cos\frac{\pi t}{2}$。该偏移仅在点近乎干净处显现，使比值在 $\lambda = 6$ 处降至 $0.62$、在 $\lambda = 8$ 处降至 $0.53$。除一个常数因子及极干净端外，余弦路径上的 $\mathbf{v}$-预测与线性路径上的流匹配是同一个目标 :cite:`Gao.Hoogeboom.Heek.ea.2024`。VP 路径上的噪声损失在 $\lambda = -0.9$ 处达峰，略偏于信号与噪声等强点的噪声一侧。:numref:`sec_diffusion-gaussian-paths` 的速度模型与噪声模型差异在于加权而非所学对象（:numref:`fig_diffusion-weightings`）。

<!--en:dd2a113f-->
![将扩散目标表示为对数信噪比 $\lambda$ 上噪声误差的加权。（a）对数坐标下的 $w(\lambda)$：变分界平坦，线性 $\beta$ VP 路径上的噪声损失在 $\lambda \approx -1$ 附近达峰，$\mathbf{v}$-预测与流匹配共享曲线 $e^{-\lambda/2}$，EDM 权重（取论文值 $\sigma_{\mathrm{data}} = 0.5$）呈钟形峰。（b）三条路径上均匀 $t$ 对应的 $\lambda$ 密度，以及线性路径上 :citet:`Esser.Kulal.Blattmann.ea.2024` logit 正态时间对应的密度。](../img/mdl-diffusion-weightings.svg)

<!--en:846b6517-->
这些权重中哪些构成似然界？出人意料的是不止一种。在某水平 $\mu$ 以下取 1、以上取 0 的阶梯权重，正是加噪至对数信噪比 $\mu$ 的数据的变分界 :eqref:`eq_diffusion-elbo-continuous`：此类数据从 $\mu$ 处踏上路径，因此其变分界仅余 $\mu$ 以下的水平。任何关于 $\lambda$ 单调递减的权重都是这类阶梯函数的正混合，因此此类 $\mathcal{L}_w$ 是经随机水平高斯噪声增强后数据的变分界 :cite:`Kingma.Gao.2023`。对 $w = e^{-\lambda/2}$，混合密度 $-w'(\mu) = \tfrac12 e^{-\mu/2}$ 向低对数信噪比增长，说明 $\mathbf{v}$-预测与流匹配本质上是对施加了随机（多为较重）噪声的数据做似然训练——它们着力训练重噪声下仍幸存的粗结构，而对主导传统似然的极细微细节赋予很少权重。DDPM 的噪声损失与 EDM 的权重均呈单峰，都不属于这类似然界。

<!--en:08a7608c-->
### 作为重要性采样的时间分布

<!--en:30949ba4-->
训练时间仅通过乘积 $w(\lambda) = 2c\, p\, |dt/d\lambda|$ 进入 :eqref:`eq_diffusion-weighted-loss`。原则上，训练时间密度与权重是两个独立选择：只要 $\lambda$ 抽自覆盖整个区间的任意密度 $p(\lambda)$，便有

<!--en:d596c229-->
这正是 :numref:`sec_mdl-bayes-importance` 的重要性采样恒等式，因此 $p(\lambda)$ 只改变估计方差。不过这一选择依然关键：线性 $\beta$ VP 路径上的均匀 $t$ 将近一半抽样耗在 $\lambda = -3$ 以下（:numref:`fig_diffusion-weightings` 的（b）图），那里的变分界被积函数很小——$\mathbf{x}_t$ 几乎就是噪声本身，预测噪声轻而易举。:citet:`Nichol.Dhariwal.2021` 正是为此转向余弦路径；为估计变分界本身，他们还按重要性抽取步骤（练习 :exref:`ex_design-space-weights-of-the-bound`）。

<!--en:f4a1e89d-->
实践中几乎没人除以 $p(\lambda)$，因此时间分布实质上是换了外衣的权重。常用之一是 :citet:`Esser.Kulal.Blattmann.ea.2024` 的*logit 正态*（对数几率正态，logit-normal）分布 $t = 1/(1 + e^{-(m + s n)})$（$n \sim \mathcal{N}(0, 1)$）：中心 $m$ 沿路径平移时间，宽度 $s$ 控制集中程度，$m = 0$ 将其集中在 $t = \tfrac12$ 附近。不除以密度直接使用 $m = 0$，相当于把损失权重乘上一个以路径中段为中心的钟形峰。

<!--en:d6330026-->
## 设计空间

<!--en:a22fd4be-->
每篇扩散论文都会选定一条路径、一个目标、一种加权、一套训练噪声水平、一个网络与一种采样器。:citet:`Karras.Aittala.Aila.ea.2022` 将这些选择解耦，并表明其中大多数可独立设定，从而使我们得以逐一对比。

<!--en:4347bbe1-->
其中一项选择——回归目标——在上一部分似乎消失了，因为每个目标都化归为同一噪声误差的某种加权。加权视角只说明损失的极小值点是哪个函数，却未说明有限网络输出该函数有多难，或将一种输出换算为另一种时误差会放大多少。因此权重相同的两个损失仍可能训出不同的网络（练习 :exref:`ex_design-space-implied-weighting` 的最后一部分检验了这一差异），要求网络输出什么依然至关重要。

<!--en:9e162eeb-->
### EDM 的设计表

<!--en:0417e37d-->
按 Karras 等人（称自身方法为 EDM）的列划分，:numref:`tab_diffusion_models` 中的三个模型与 EDM 本身整理如下：

<!--en:6f21075b-->
| 方法 | 训练：路径、噪声水平、加权 | 网络输出 | 采样器 |

<!--en:fae3b5a9-->
| DDPM | VP，线性 $\beta$，$t$ 均匀，简单损失 | 噪声 | 祖先链，1,000 步 |

<!--en:94398cef-->
| NCSN | $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$，$\sigma$ 几何阶梯，权重 $\sigma^2$ | 分数 | 退火 Langevin 动力学 |

<!--en:f2a6dd45-->
| 流匹配 | 线性，$t$ 均匀 | 速度 | Euler 或自适应 ODE 求解器 |

<!--en:f6561eeb-->
| EDM | $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$，权重 $1/c_{\mathrm{out}}^2$ | 经预条件的干净图像 | $\rho = 7$ 网格上的 Heun |

<!--en:b9134297-->
NCSN :cite:`song2019generative`（:numref:`sec_mdl-score-based-generative-modeling`）从不缩放数据（$\alpha = 1$），即*方差爆炸*视角。EDM 如 `ode_sample` 一般，在每条路径上都工作于该坐标系 $\bar{\mathbf{x}} = \mathbf{x}/\alpha$ 与噪声水平 $\bar\sigma = \sigma/\alpha$ 中。

<!--en:6837bc90-->
EDM 新增的一列是参数化方式：网络输出什么，以及如何缩放其输入与输出。两项考量决定了它。第一项是尺度：网络 $F$ 跨所有噪声水平共享权重，因此应在每个水平上接收单位方差输入并产出单位方差输出。对零均值、标准差 $\sigma_{\mathrm{data}}$ 的数据，去噪器写作

<!--en:18a3f227-->
并在 $\|D - \mathbf{x}_0\|^2$ 上以权重 $1/c_{\mathrm{out}}^2$ 训练，使 $F$ 的训练目标同样具有单位方差（系数推导见练习 :exref:`ex_design-space-edm-preconditioning`）。在低噪声处去噪器直接透传输入（$c_{\mathrm{skip}} \to 1$，$c_{\mathrm{out}} \to 0$），$F$ 只做微小修正；在高噪声处输出为 $F$ 的猜测缩放到数据尺度（$c_{\mathrm{skip}} \to 0$，$c_{\mathrm{out}} \to \sigma_{\mathrm{data}}$）。对非零均值数据，只需把 $\sigma_{\mathrm{data}}$ 换作均方根，推导依然成立（其中所有方差相应变为关于零的二阶矩）。Karras 等人对自然图像取 $\sigma_{\mathrm{data}} = 0.5$；下文我们在自身数据上实测该值。

<!--en:57e688b3-->
尺度论证也揭示了裸噪声预测器的症结：它需除以信号系数才能还原干净图像，$\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$，而在 VP 路径上 $\alpha_1 \approx 0.007$，在纯噪声附近该除法会把噪声误差放大约 150 倍。但噪声损失在那里靠简单复制输入就已近乎归零，毫无动力把误差压低到除法所需的 1/150 以下。EDM 则从不除以小数。

<!--en:7e510ca4-->
第二项考量是有限网络的表达能力。图像落在维度远低于像素数的集合附近，而噪声填满所有维度。在高噪声处，网络必须从微弱信号中生成整张图像，输出干净图像更容易，此时恰好 $c_{\mathrm{skip}} \to 0$ 且 $F$ 预测缩放后的干净图像；在低噪声处，$F$ 预测噪声的倍数，即对输入的小幅修正。:citet:`Li.He.2026` 将这一论点推向极致：处理大像素图像块的 Transformer 预测噪声或速度时会失败，改预测干净图像则能正常工作。

<!--en:95b3ab72-->
`EDM` 在路径坐标下用该预条件封装网络 $F(\mathbf{x}, t)$（$c_{\mathrm{in}} \bar{\mathbf{x}} = \mathbf{x}/n$，其中 $n^2 = \sigma^2 + \alpha^2 \sigma_{\mathrm{data}}^2$，即便在 $\alpha = 0$ 处也有限）并预测干净图像；`edm_loss` 抽取对数正态噪声水平并施加权重。Karras 等人还将噪声水平以 $\tfrac14 \log \bar\sigma$ 形式喂给网络；本节 `EDM` 如本章其余模型一样传入路径时间 $t$，从而使下文对比只改变输出参数化。

<!--en:57930892-->
### 噪声水平与图像尺度

<!--en:ca5a8afc-->
一定水平的噪声究竟抹掉了图像中的什么？在正交二维傅里叶变换下，标准差为 $\sigma$ 的白噪声在所有频率上具有平坦功率 $\sigma^2$，而图像的功率集中在低频；一旦噪声功率超过图像功率，该频率即被淹没。下方单元绘制测试图像在半径 $r$ 周/图圆环上的平均功率，并与三个噪声水平对比。

<!--en:c802195a-->
图像功率从 1 周/图到 14 周/图下降了三个数量级。$\sigma = 0.1$ 的噪声全程低于图像功率；$\sigma = 0.3$ 掩盖了约 9 周/图及以上的频环；$\sigma = 1$ 则从约 4 周/图起全部掩盖。因此加噪本质上是一个截止频率随 $\sigma$ 增大而下降的低通滤波器，采样则自粗到细展开：高噪声步敲定服饰剪影，末段步雕琢表面纹理 :cite:`Dieleman.2024`。

<!--en:6a735f81-->
同一视角解释了为何调度依赖分辨率。在 $56 \times 56$ 图像上施加相同的逐像素噪声，对每个 $2 \times 2$ 块取平均可还原 $28 \times 28$ 图像，而四个独立噪声的平均方差降为 $\sigma^2/4$：对粗结构而言信噪比提升了四倍，因此在低分辨率上调好的调度放到高分辨率上显得过于容易。:citet:`Hoogeboom.Heek.Salimans.2023` 据此将 $\lambda_t$ 向下平移像素数之比的对数（练习 :exref:`ex_design-space-resolution-schedule`、:numref:`fig_diffusion-schedules`）。

<!--en:d362d8b2-->
![对数信噪比时钟上的噪声调度：线性 $\beta$ VP、余弦与线性路径的 $\lambda_t$ 随 $t$ 变化，以及边长放大四倍时平移后的余弦路径（$\lambda_t - \log 16$）。VP 路径终止于 $\lambda \approx -10$，其余终止于 $-\infty$。阴影带标出在 Fashion-MNIST 上噪声掩盖 6 周/图以上高频的对数信噪比区间。](../img/mdl-diffusion-schedules.svg)

<!--en:34ace9e9-->
块平均也会放大调度终点残留的任何信号。本节 VP 路径终止于 $\lambda \approx -10$，全部 784 个像素均值的信噪比至多为 $784\, e^{-10} \approx 0.04$，弱到无法读取。而 Stable Diffusion 的调度在每通道 $64 \times 64$ 的潜在图上止步于对数信噪比约 $-5$，单通道均值的信噪比高达 $4096\, e^{-5} \approx 28$。模型学会了依赖残存亮度，但采样器却从零均值噪声出发，导致它无法生成极亮或极暗的图像 :cite:`Lin.Liu.Li.ea.2024`。

<!--en:54be2b45-->
### 单因素对比

<!--en:7bc87fae-->
现在我们在图像上逐一检验各项设计选择。基线采用 :numref:`sec_diffusion-images` 的方案（线性路径速度目标、均匀 $t$），其余每行仅改动一项：

<!--en:5021597c-->
| 实验行 | 相对基线的改动 |

<!--en:3f5d6a23-->
| `t logit-normal` | logit 正态时间，$m = 0$，$s = 1$，即 :citet:`Esser.Kulal.Blattmann.ea.2024` 的选择 |

<!--en:b7266e7d-->
| `t logit-normal, m = -0.5` | 同上，但中心移至更靠近数据的 $t \approx 0.38$ |

<!--en:84eb6986-->
| `cosine path, v` | 余弦路径上的 $\mathbf{v}$，按权重表等价于基线目标 |

<!--en:4d3eb97f-->
| `t at EDM's levels` | EDM 的对数正态噪声水平，作为下一行的对照 |

<!--en:2f9bbdbc-->
| `EDM, clean image` | EDM 预条件干净图像，配其自身噪声水平与权重 |

<!--en:e48d361a-->
每个模型均为无条件 64 通道 `d2l.UNet`，训练 5,000 步（:numref:`sec_diffusion-images` 预算的三分之一），各跑两个随机种子；最难分辨差异的基线、对照组与 EDM 各跑四个种子。所有模型从相同的 5,000 张噪声图像用 Heun 法采样，并对 5,000 张测试图像计算 Fréchet 距离（FD）。采样器带来公平性问题：EDM 原论文在其 $\rho = 7$ 网格上采样，但对均匀时间训练的模型，:numref:`sec_diffusion-samplers` 发现该网格在此预算下并不优于线性网格；不过它或许仍适合按 EDM 水平训练的模型，对照组正可检验这一点。单凭一条网格可能偏袒某一方案，因此每个模型都在两条网格上采样——EDM 网格（49 次求值）与线性网格（48 次求值）。代码单元先测量像素统计量（用于 EDM 的 $\sigma_{\mathrm{data}}$）以及 :numref:`subsec_diffusion-fd-reference` 的下限（两组真实图像间的 FD）。

<!--en:ad2a398a-->
Fashion-MNIST 大多为黑色背景：像素均值 $-0.43$、均方根 $0.83$，远高于论文的 $0.5$，因此代码将实测值传给 `EDM`。两组 5,000 张真实图像互相比对得分略低于 $0.2$。

<!--en:558a9e89-->
`logit_normal_loss` 是将均匀时间换作 logit 正态时间的 `regression_loss`。在线性路径上 $\bar\sigma = t/(1 - t)$，因此 $\log \bar\sigma = m + s n$：取 $m = -1.2$、$s = 1.2$ 即让速度模型在 EDM 的对数正态水平上训练，同名实验行与 EDM 的区别仅在于参数化与权重。它同样是一个 logit 正态分布，只是中心比 $m = -0.5$ 行更靠近数据端（$t \approx 0.23$）。

<!--en:000ebe4f-->
循环依次训练每种方案，在两条网格上从相同噪声采样，并为每行与每条网格打印跨种子平均 FD（括号内为各单独种子 FD）。运行前已可预判一条结果：余弦路径上的 $\mathbf{v}$-损失只是换了坐标的基线目标，表现不应逊于基线。

<!--en:ec06881c-->
在 5,000 次更新（:numref:`sec_diffusion-latent` 潜在扩散 20,000 步预算的四分之一）处，该表跨多个种子与两条采样网格度量了训练早期的样本质量：

<!--en:f77f3b0c-->
1. **采样网格敏感性**：线性路径上训练的每个速度模型（包括按 EDM 噪声水平训练的对照组）在线性网格上的 FD 均比 EDM 网格低 $0.3$–$1.3$，而经预条件的 EDM 模型对网格选择不敏感。单靠在 EDM 水平上训练并不会令 EDM 网格更优。

<!--en:3b9a57ca-->
2. **训练噪声水平分布**：将 logit 正态训练时间居中于 $m = 0$（$t = 0.5$）相对均匀 $t$ 使 FD 在 EDM 网格上恶化 $1.1$–$1.3$（在线性网格上恶化 $0.5$–$0.75$）。将 logit 正态中心移向数据端（$m = -0.5$，$t \approx 0.38$）或采用 EDM 水平（$m = -1.2$，$t \approx 0.23$）即可消除该缺陷。

<!--en:d393d409-->
3. **目标与预条件**：在线性网格上，基线速度方案、余弦路径 $\mathbf{v}$-预测与 EDM 跨种子的 FD 区间相互重叠。

<!--en:720c53b4-->
按表格顺序每行一种方案，第一个种子在 EDM 网格上从相同十张噪声图像生成的样本如下：

<!--en:3dfb4f58-->
在大多数列中，全部六种方案从同一张噪声画出了同一件服饰，仅细节略有差异；只有少数列更换了服饰品类。各种方案学到了几乎相同的噪声到图像映射——正如同一个后验均值在不同加权下应有的表现。

<!--en:380c91a7-->
逐噪声水平的测试损失定位了居中 logit 正态模型的短板。下方单元在相同的 2,000 张测试图像与噪声上，于若干单一噪声水平评估该模型与基线。

<!--en:a380813f-->
在它大部分训练时间集中的 $t = \tfrac12$ 处，logit 正态模型略优于基线（损失 127 对比 131）；但在 $t = 0.01$ 处它差得多（约 670 至 700 对比 420 至 440）。它在 $t = 0.03$ 以下抽取的训练时间不到三千分之一（均匀时间则占百分之三），而每个采样器的最后几步都要依靠这些水平雕琢精细细节。Esser 等人为尺寸大得多的图像潜在空间选定了该中心；按上述尺度论证，$28 \times 28$ 图像在更低噪声处确立结构，平移后的实验行正把训练水平移到了那里。

<!--en:87a4e31b-->
### 选择方案

<!--en:00eb6a2c-->
针对新模型，上述分析凝练出三条设计准则：

<!--en:4754eb46-->
1. **在抵达纯噪声的路径上选择良态目标**（$\alpha_1 = 0$）：线性路径速度预测、余弦路径 $\mathbf{v}$-预测与 EDM 预条件在 $[0, 1]$ 两端均保持良好尺度，而裸噪声预测在高噪声处还原 $\hat{\mathbf{x}}_0$ 时需除以 $\alpha_t \to 0$。

<!--en:60be8586-->
2. **将训练噪声水平配置在空间结构成型处**：对 $28 \times 28$ 图像，均匀 $t$ 或向低噪声平移的 logit 正态分布（$m < 0$）优于居中于 $t = 0.5$ 的 logit 正态分布；当图像边长放大 $r$ 倍时，将对数信噪比向下平移 $\log r^2$（:numref:`subsec_diffusion-design-space-scales`）。

<!--en:c79081ca-->
3. **为样本而非为变分界选择损失权重**：权重 $w(\lambda) \equiv 1$ 训练的是似然界，把大量精力耗在低噪声精细细节上。压低高对数信噪比权重的方案——如 $w(\lambda) = e^{-\lambda/2}$（流匹配与 $\mathbf{v}$-预测）——才是在实践中产出优质图像样本的方案 :cite:`Kingma.Gao.2023`。在本节混合分布上，变分界权重甚至未给小网络带来最佳流似然。

<!--en:4b2b8d49-->
本章默认方案——线性路径上均匀 $t$ 的速度回归，配合线性网格积分——无需额外超参数即满足全部三条准则。在 :numref:`sec_diffusion-latent` 中，我们将考察如何将扩散移入学习的潜在空间，以避免把网络求值耗在高频像素细节上。

<!--en:30ac03ff-->
## 小结

<!--en:711539b9-->
逆转前向加噪链定义了一个潜在变量模型，其负对数似然被 ELBO 界定——即以每步对数信噪比降幅一半 $\tfrac12(\lambda_{k-1} - \lambda_k)$ 加权的噪声预测误差之和，连续时间极限为 $\frac12 \int \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\, d\lambda$。更一般地，所有标准扩散与流匹配目标均可在对数信噪比坐标下写作 $\mathcal{L}_w = \frac12 \int w(\lambda)\, \mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\, d\lambda$，其中单调递减的权重 $w(\lambda)$ 对应噪声增强数据上的似然界；特别地，线性路径上的流匹配与余弦路径上的 $\mathbf{v}$-预测共享 $w(\lambda) \propto e^{-\lambda/2}$。在三峰混合分布上，训练好的网络在连续 ELBO 与概率流 ODE 变量替换公式下均在 $0.005$ 奈特以内匹配精确先知的负对数似然；而在容量受限时，$w(\lambda) \equiv 1$ 给出更紧的 ELBO，无权重噪声回归则给出更好的流似然与更少的离群样本。最后，EDM 预条件跨噪声水平将网络输入、跳跃连接与目标缩放至单位方差；且因白噪声对自然图像起低通滤波作用，图像分辨率扩大 $r$ 倍时需将对数信噪比调度下移 $2 \log r$。

<!--en:2294243a-->
## 练习

<!--en:ea86337d-->
1. [code] **变分界的权重**。● 记 $\omega_k$ 为 :eqref:`eq_diffusion-lt-eps` 中的权重。
    1. 计算 VP 链每一步 $k = 2, \ldots, 1000$ 在 $\nu_k = \beta_k$ 与 $\nu_k = \tilde\beta_k$ 下的 $\omega_k$，并在对数坐标轴上绘出两条曲线。对每种选择，前 $k \le 20$ 步在 $\sum_k \omega_k$ 中占多大比例？简单损失在那里投放了多大比例？
    1. 用精确噪声预测器、$\nu_k = \tilde\beta_k$ 以及第 1 步噪声水平处的正文重建项，在混合分布上计算离散链上界 :eqref:`eq_diffusion-elbo-terms`。将其与真实负对数似然及正文的连续上界对比。参照正文的两步算例，你预期哪些步骤贡献了大部分超额量，为什么？
    1. 离散链上界的小批量估计均匀抽取 $k$。:citet:`Nichol.Dhariwal.2021` 改为以正比于逐样本 $L_{k-1}$ 均方根的概率 $p_k$ 抽取 $k$，再将抽得项除以 $p_k$。为何这能降低估计方差？在混合分布上，此类采样器最常抽取哪些步骤？
   :exlabel:`ex_design-space-weights-of-the-bound`

<!--en:2c7944c6-->
1. **隐含权重**。利用 :eqref:`eq_diffusion-weighted-loss`。
    1. 证明线性路径上均匀 $t$ 的速度损失满足 $w(\lambda) \propto e^{-\lambda/2}$，且余弦路径 $\alpha_t = \cos\frac{\pi t}{2}$、$\sigma_t = \sin\frac{\pi t}{2}$ 上的 $\mathbf{v}$-损失具有相同权重。
    1. 证明余弦路径上均匀 $t$ 的噪声损失满足 $w(\lambda) \propto \operatorname{sech}(\lambda/2)$，并计算线性 $\beta$ VP 路径 `vp` 上噪声损失与 $\mathbf{v}$-损失的 $w$。
    1. 这些权重中哪些关于 $\lambda$ 单调？在同一 VP 路径上，噪声损失相对 $\mathbf{v}$-损失压低了哪些噪声水平的权重，在最后一步压低了多少倍？
    1. （代码。）由（a）可知，余弦路径的 $\mathbf{v}$-损失与线性路径的速度损失是同一目标，但正文对比实验却用它们训出了两个不同网络。用 `make_pred` 将两者输出换算为相同 $\lambda$ 处的噪声预测，并仿照对比实验的最后一个单元在若干单一噪声水平上评估两者的首个种子模型。它们在哪些水平上存在差异？两条路径以不同尺度向网络输入同一个点：在 $t = 1/2$ 处各路径输入具有什么尺度，这一差异如何解释你观察到的现象？
   :exlabel:`ex_design-space-implied-weighting`

<!--en:4a91eff7-->
1. [code] **高维似然**。● 在 $d$ 维空间中，`pf_nll` 的精确散度每次求值需计算 $d$ 个前向模式导数。用 :numref:`sec_mdl-neural-odes-cnf` 的 Hutchinson 迹估计 $\mathbf{r}^\top (\partial \mathbf{u}/\partial \mathbf{x})\, \mathbf{r}$（每步一个 Rademacher 向量 $\mathbf{r}$，仅需计算一个导数）替换它 :cite:`Grathwohl.Chen.Bettencourt.ea.2018`。
    1. 证明所得 $\log p$ 估计无偏。单次探测的方差已在 :numref:`sec_mdl-neural-odes-cnf` 练习 :exref:`ex_mdl-odes-solvers-hutchinson-variance` 第一部分推导；在混合分布上度量每点估计的标准差，并与训练网络和精确场之间千分之几奈特的差距对比。要分辨这一差距，需要每步多少次探测或多少个测试点？
    1. 对 100 张测试图像的每个像素加上一个灰度级宽度 $2/255$ 的均匀噪声后，将该估计用于对比实验的基线模型（线性路径速度）。以每维比特数 $\big(-\log p(\mathbf{x})/d + \log 127.5\big)/\log 2$（即 8 位图像的每像素比特数）报告结果。在 256 个灰度级上均匀分布的密度恰好得 8 比特；正常工作的模型得分远低于此（几比特或更少），接近或超过 8 的数值通常意味着漏掉 $\log 127.5$ 或符号出错。训练 15,000 步会带来何种变化？
   :exlabel:`ex_design-space-hutchinson`

<!--en:063a1299-->
1. **分辨率与调度**。对每像素单位方差的数据记 $\mathrm{SNR}_t = \alpha_t^2/\sigma_t^2$。
    1. 证明将数据乘以常数 $\kappa$ 会在每个 $t$ 处将 $\mathbf{x}_t$ 中的信号与噪声方差之比乘以 $\kappa^2$。
    1. 将每张图像按每个像素重复为 $r \times r$ 块的方式上采样至 $28 r \times 28 r$ 像素，并用同一调度加噪。证明对加噪图像按块取平均还原出的原图具有信噪比 $r^2\, \mathrm{SNR}_t$。
    1. 对 $r = 32$（$896 \times 896$ 图像），计算 `vp` 的 $r^2\, \mathrm{SNR}_1$，并找出 $28 \times 28$ 路径上具有相同比值的时刻。这一结果对用该调度训练、采样器却从纯噪声出发的 $896 \times 896$ 模型意味着什么？
    1. 对 $\lambda_t$ 施加何种平移可使块平均后的大图经历与 $28 \times 28$ 模型相同的信噪比？与 :citet:`Hoogeboom.Heek.Salimans.2023` 的平移作对比。
    1. （代码。）通过复制像素将 Fashion-MNIST 上采样至 $56 \times 56$，分别在线性路径与 $\lambda_t$ 平移 $-\log 4$ 的路径上各用两个随机种子训练对比实验的基线方案。平移带来的收益是否如（d）预期那样超过种子间波动？
   :exlabel:`ex_design-space-resolution-schedule`

<!--en:23666b3c-->
1. **前向后验**。推导 :eqref:`eq_diffusion-posterior`。
    1. 将

       $$q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) \propto q(\mathbf{x}_k \mid \mathbf{x}_{k-1})\, q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$$

       写成关于 $\mathbf{x}_{k-1}$ 的两个高斯分布之积，将二者精度相加，并按精度比例合并均值。
    1. 证明 $\tilde\beta_k \le \beta_k$，且仅当 $\sigma_{k-1}^2 = 1$ 时取等。在链的何处 $\tilde\beta_k$ 远小于 $\beta_k$？
    1. 在正文的两步算例中，设数据服从 $\mathcal{N}(0, a^2)$。证明最小化变分界的方差 $\nu_2$ 为 $\mathrm{Var}(x_1 \mid x_2)$，它在 $a \to 0$ 时等于 $\tilde\beta_2$、在 $a = 1$ 时等于 $\beta_2$，恰好是 :citet:`ho2020denoising` 的两种选择。
   :exlabel:`ex_design-space-forward-posterior`

<!--en:fbc3f79d-->
1. **EDM 的预条件**。● 设 $\mathbf{x}_0$ 零均值、每坐标方差 $\sigma_{\mathrm{data}}^2$，且与噪声独立。
    1. 选取 $c_{\mathrm{in}}$ 使 $F$ 的输入 $c_{\mathrm{in}}(\mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon)$ 具有单位方差。将 $F$ 的训练目标写作 $(\mathbf{x}_0 - c_{\mathrm{skip}}\, \bar{\mathbf{x}})/c_{\mathrm{out}}$，选取 $c_{\mathrm{skip}}$ 最小化其方差，再选取 $c_{\mathrm{out}}$ 使该方差为 1，并与 :eqref:`eq_diffusion-edm-precond` 核对。对非零均值数据用二阶矩代替方差重复推导，证明 $\sigma_{\mathrm{data}}$ 变为均方根。
    1. 证明损失 $\|D - \mathbf{x}_0\|^2 / c_{\mathrm{out}}^2$ 等于 $\|F - \textrm{target}\|^2$，且改写为噪声损失时等于噪声误差乘以 $(e^{-\lambda} + \sigma_{\mathrm{data}}^2)/\sigma_{\mathrm{data}}^2$。
    1. 在 $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$ 下，证明 EDM 的权重为 $w(\lambda) \propto \mathcal{N}(\lambda; 2.4, 2.4^2)\, (e^{-\lambda} + \sigma_{\mathrm{data}}^2)$。其峰值位于何处？:citet:`Kingma.Gao.2023` 通过在峰值以下的所有 $\lambda$ 处保持峰值使之单调。由正文定理，这一改动将 EDM 的目标变成了什么？
   :exlabel:`ex_design-space-edm-preconditioning`

<!--en:c9739d21-->
[讨论](https://d2l.discourse.group/t/36891)

<!--en:0d841739-->
似然、加权与扩散设计空间<br>**变分界（ELBO） · 对数信噪比权重 w(λ) · 概率流 ODE 似然 · EDM 预条件 · 分辨率缩放**

<!--en:4281c7c2-->
::: {.slide title="噪声回归如何与最大似然建立联系？"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:a61dd408-->
- **1. 变分界（ELBO）**：Sohl-Dickstein 等（2015）与 Ho 等（2020）证明逆向链是一个潜在变量模型，其负对数似然被加权噪声预测误差界定。

<!--en:c4e1be51-->
- **2. 概率流 ODE 似然**：Song 等（2021）沿确定性 ODE 轨迹积分 $-\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$，得到精确对数密度 $\log p_{\boldsymbol\theta}(\mathbf{x}_0)$。

<!--en:092fc48b-->
- **3. 对数信噪比权重 $w(\lambda)$**：Kingma 与 Gao（2023）证明所有扩散与流目标皆归结为 $\frac{1}{2}\int w(\lambda)\,\mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\,d\lambda$。

<!--en:c410087f-->
::: {.slide title="作为潜在变量模型的逆向链（ELBO）"}

<!--en:37bbea7c-->
[负对数似然的变分上界]{.kicker}

<!--en:309c4dd4-->
- **精确 Jensen 间隙**：上界松弛量为 $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$，当逆向链匹配真实反向时间后验时归零。

<!--en:a95eaeed-->
- **模式遗漏惩罚**：在 $p(\mathbf{x}_0)$ 上取平均得 $\mathbb{E}_p[L(\mathbf{x}_0)] \ge H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$，对任何漏掉的模式施以重罚。

<!--en:7e0bcafe-->
::: {.slide title="将 ELBO 逐项消去为各步 KL 散度"}

<!--en:f7e11043-->
[先验项、去噪项与重建项]{.kicker}

<!--en:2fc0c7b3-->
- **贝叶斯连乘消去**：用贝叶斯法则改写 $q(\mathbf{x}_k \mid \mathbf{x}_{k-1}, \mathbf{x}_0)$，使 $k = 2, \ldots, T$ 的中间边缘分布彼此抵消。

<!--en:2f71a1eb-->
- **可算的高斯后验**：同时以两端 $(\mathbf{x}_0, \mathbf{x}_k)$ 为条件，使 $q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) = \mathcal{N}(\tilde{\boldsymbol\mu}_k, \tilde\beta_k\mathbf{I})$ 为精确高斯，方差 $\tilde\beta_k = \beta_k\sigma_{k-1}^2/\sigma_k^2 < \beta_k$。

<!--en:1a7300f4-->
::: {.slide title="算例：N(0, 1) 数据上的精确两步 ELBO"}

<!--en:348c8689-->
[手算验证每一项]{.kicker}

<!--en:83f3a18f-->
考察 $1\text{D}$ 标准正态数据 $x_0 \sim \mathcal{N}(0, 1)$、$T = 2$ 链（$\beta_1 = \beta_2 = \frac{1}{2}$，$\alpha_1^2 = \frac{1}{2}, \alpha_2^2 = \frac{1}{4}$）、最优后验均值预测器与逆向方差 $\nu_k = \beta_k$：

<!--en:003b251a-->
- **两步即精确**：即便步长高达 $\beta_k = 0.5$，三项之和也精确等于 $\mathcal{N}(0, 1)$ 的微分熵 $\frac{1}{2}\log(2\pi e) \approx 1.419$ 奈特。

<!--en:1442141e-->
- **为何此处 $\nu_2 = \beta_2 = \frac{1}{2}$ 胜过 $\nu_2 = \tilde\beta_2 = \frac{1}{3}$**：前向后验 $q(x_1 \mid x_2, x_0)$ 知晓 $x_0$（条件方差 $\tilde\beta_2 = \frac{1}{3}$），而逆向步 $p_{\boldsymbol\theta}(x_1 \mid x_2)$ *不知晓* $x_0$——设 $\nu_2 = \tilde\beta_2$ 低估了真实逆向方差，将上界抬高至 $1.466$ 奈特。

<!--en:58db2a50-->
::: {.slide title="从高斯 KL 到对数信噪比加权回归"}

<!--en:30ed93cd-->
[推导连续时间 ELBO 积分]{.kicker}

<!--en:16fe3620-->
- **ELBO 权重是对数信噪比降幅的一半**：对 $\nu_k = \tilde\beta_k$，每步的高斯 KL 权重化简为 $\frac{1}{2}(e^{\lambda_{k-1} - \lambda_k} - 1) \approx \frac{1}{2}(\lambda_{k-1} - \lambda_k)$。

<!--en:aceb3a82-->
- **连续时间极限（$T \to \infty$；Kingma 等，2021）**：关于 $\Delta\lambda_k$ 的黎曼和收敛为调度无关的积分，权重恒为 $w(\lambda) \equiv 1$。

<!--en:141494df-->
::: {.slide title="考察 VP 链上的离散 ELBO 权重"}

<!--en:40785f49-->
[为何 DDPM 舍弃了变分权重]{.kicker}

<!--en:f730876f-->
在 $T = 1{,}000$ 的 VP 链上评估 $\nu_k = \beta_k$ 与 $\nu_k = \tilde\beta_k$ 的离散 ELBO 权重 $\omega_k$ 及 $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$，可见权重极端偏向 $k \to 0$：

<!--en:03fe670d-->
- **干净数据附近的巨大权重尖峰（$k \le 10$）**：由于 $\sigma_k^2$ 从近零起步，对数信噪比在 $k = 2$ 处骤降 $\approx 0.78$、在 $k = 10$ 处降 $\approx 0.16$，而 $k \ge 100$ 处仅约 $0.01$–$0.02$。

<!--en:a030dcb4-->
- **为何 $L_{\textrm{simple}}$ 将所有权重设为 $1$**：真实 ELBO 将约五分之一的权重压在 1,000 步的前 20 步（$k \le 20$，约为均匀权重份额的十倍），而这些步骤只是人眼不可察的低噪声像素微扰；均匀步权把模型容量集中在决定全局图像结构的中等噪声水平上。

<!--en:6a08f491-->
::: {.slide title="精确流似然对比连续 ELBO"}

<!--en:4dcc0c27-->
[对照 2.47 奈特真值度量学得密度]{.kicker}

<!--en:11f9d680-->
沿概率流 ODE $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 的任意轨迹，对数密度按瞬时变量替换公式 $d\log p_t(\mathbf{x}_t)/dt = -\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$ 演化：

<!--en:c6e4ee17-->
**距最大似然仅 $0.005$ 奈特以内**：以 100 步 RK4 积分 `pf_nll` 并估计分层连续 ELBO `bound`，证实训练好的 MLP 与精确解析混合场吻合在 **$0.002$–$0.005$ 奈特**以内。

<!--en:7bfce0e4-->
::: {.slide title="容量瓶颈：ELBO 加权对比简单损失"}

<!--en:5809455f-->
[损失加权何时起作用？]{.kicker}

<!--en:7c226828-->
容量充裕（`width = 256`）时，任何正权重都收敛至精确先知。当容量受限（`width = 32`）时，权重决定近似误差流向何处：

<!--en:eeed3623-->
- **在 `width = 32` 处，各权重在自身目标上胜出**：均匀 $\lambda$（`bound`）因将 $>35\%$ 的训练抽样放在 $\lambda > 2$（近乎干净的数据）处，取得低 $0.01$–$0.02$ 奈特的 ELBO。

<!--en:f59480e4-->
- **简单损失在流似然与样本上胜出**：均匀 $t$（`simple`）将 $90\%$ 的抽样放在加噪输运区（$\lambda < 2$），给出更优的精确 ODE 似然（`flow - exact`）与更少的离群样本（$1.6\%$ 对比 $2.2\%$）。

<!--en:5a8d2c84-->
::: {.slide title="借对数信噪比权重 w(λ) 统一所有目标"}

<!--en:1ce34103-->
[规范积分形式（Kingma 与 Gao，2023）]{.kicker}

<!--en:8b74b111-->
- **连续 ELBO（$w(\lambda) = 1$）**：跨所有尺度平坦；训练干净数据上的似然界。

<!--en:153bde80-->
- **流匹配与余弦 $\mathbf{v}$-预测（$w(\lambda) = e^{-\lambda/2}$）**：单调递减；等价于加噪增强数据上的 ELBO。

<!--en:e22abeaf-->
- **DDPM 简单损失、线性噪声与 EDM**：钟形单峰权重，聚焦感知中段信噪比结构（并非似然界）。

<!--en:cbff5474-->
::: {.slide title="验证流匹配与 v-预测的等价性"}

<!--en:ab304e64-->
[w(λ) 的自动微分校验]{.kicker}

<!--en:7aeff404-->
通过前向模式自动微分数值计算 $w(\lambda) = 2\,c(t)\,|dt/d\lambda|$，证实线性路径速度回归与余弦路径 $\mathbf{v}$-预测共享完全相同的 $e^{-\lambda/2}$ 权重：

<!--en:53294845-->
::: {.slide title="为何单调权重构成似然界"}

<!--en:207e7df2-->
[噪声增强数据解释与时间采样]{.kicker}

<!--en:676be692-->
- **阶梯函数基**：阶梯权重 $w_\mu(\lambda) = \mathbf{1}\{\lambda \le \mu\}$ 是预先加噪至对数信噪比 $\mu$ 的数据的精确连续 ELBO。

<!--en:848fb639-->
- **单调递减 $w(\lambda)$ = 变分界的混合（Kingma 与 Gao，2023）**：任意 $w'(\lambda) \le 0$ 均可分解为 $\int w_\mu(\lambda)\,(-w'(\mu))\,d\mu$，即噪声增强数据上 ELBO 的平均。

<!--en:5db3897b-->
- **作为乘子的时间采样 $p(t)$**：按 $\operatorname{logit}(t) \sim \mathcal{N}(m, s^2)$ 采样会将 $w(\lambda)$ 乘上一个在 $\lambda$ 上以 $\lambda = -2m$ 为中心的钟形曲线（在线性路径上 $\lambda = -2\operatorname{logit} t$）。

<!--en:363d7217-->
::: {.slide title="EDM 设计空间与网络预条件"}

<!--en:f0925f8f-->
[单位方差输入、跳跃连接与目标]{.kicker}

<!--en:33213342-->
- **精确单位方差归一化（Karras 等，2022）**：令 $n = \sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}$，取 $c_{\mathrm{in}} = 1/n$、$c_{\mathrm{skip}} = \sigma_{\mathrm{data}}^2/n^2$ 与 $c_{\mathrm{out}} = \bar\sigma\sigma_{\mathrm{data}}/n$，使网络输入与训练目标在整个 $\bar\sigma \in [0.002, 80]$ 上均为单位方差。

<!--en:b8dce2d1-->
- **自适应目标插值**：平滑地将 $F_{\boldsymbol\theta}$ 从高噪声处预测干净数据 $\mathbf{x}_0/\sigma_{\mathrm{data}}$ 过渡到低噪声处预测 $-\boldsymbol\epsilon$。

<!--en:854aede5-->
::: {.slide title="实现 EDM 预条件与对数正态损失"}

<!--en:2b9c6183-->
[将任意路径封装到单位方差坐标]{.kicker}

<!--en:457d9dc1-->
在路径坐标 $\mathbf{x} = \alpha\mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 中，归一化分母 $n = \sqrt{\sigma^2 + (\alpha\sigma_{\mathrm{data}})^2}$ 即便在 $\alpha_1 = 0$ 时也严格为正：

<!--en:4914589b-->
::: {.slide title="实现 EDM 预条件与对数正态损失（续）"}

<!--en:2b9c6183-2-->
[将任意路径封装到单位方差坐标]{.kicker}

<!--en:c0bc0f44-->
`edm_loss` 抽取对数正态噪声水平 $\bar\sigma$，并对每个平方误差赋予权重 $1/c_{\mathrm{out}}^2$：

<!--en:10fe255f-->
::: {.slide title="为何白噪声充当空间低通滤波器" layout="tight"}

<!--en:3d6f8902-->
[自然图像的傅里叶功率谱]{.kicker}

<!--en:b01a6590-->
在正交二维傅里叶变换（`fft2`）下，各向同性高斯噪声 $\sigma\boldsymbol\epsilon$ 在所有空间频率 $k$ 上拥有平坦期望功率 $\sigma^2$，而自然与服饰图像遵循陡峭的幂律衰减：

<!--en:c71aef0c-->
- **三个数量级的谱衰减**：在 Fashion-MNIST 上从 $k = 1$ 到 $14$ 周/图，信号功率衰减 $1{,}000\times$。

<!--en:fb35c2a7-->
- **依赖频率的信噪比截止**：
  - 在 $\sigma = 1.0$ 处，噪声淹没所有 $k \ge 4$ 周/图的频率（仅剩粗略全局剪影）。
  - 在 $\sigma = 0.3$ 处，$k \ge 9$ 周/图的频率被掩盖。
  - 在 $\sigma = 0.1$ 处，信号在全部 $14$ 个频环上均占主导。

<!--en:3cfe02bc-->
::: {.slide title="分辨率缩放与调度端点泄漏"}

<!--en:ed51feab-->
[高分辨率下将对数信噪比平移 2 log r]{.kicker}

<!--en:a53030b6-->
由于相邻像素高度相关，将图像分辨率从 $H \times W$ 提升至 $(rH) \times (rW)$ 会根本改变粗空间结构的有效信噪比：

<!--en:d9fba5dd-->
- **块平均信噪比提升（$r^2\times$）**：对 $r \times r$ 像素块取平均保留粗信号，同时将独立逐像素噪声方差除以 $r^2$，使粗尺度对数信噪比上移 $+2\log r$。

<!--en:ef44c4c5-->
- **分辨率调度平移（Hoogeboom 等，2023）**：为让粗结构在相同时刻 $t$ 成型，需将调度下移 $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$（例如边长 $4\times$ 时平移 $-\log 16 \approx -2.77$）。

<!--en:8f952d7a-->
- **端点亮度泄漏（Lin 等，2024）**：在 $64 \times 64$ 网格上将调度止于 $\lambda_1 = -5$ 会留下通道均值 $\mathrm{SNR} = 4096\,e^{-5} \approx 28$，使零均值噪声起点无法生成极暗或极亮图像。

<!--en:9f4ddae2-->
::: {.slide title="Fashion-MNIST 上的受控单因素消融"}

<!--en:f0fca970-->
[检验时间分布、目标与网格]{.kicker}

<!--en:cf2c37dc-->
从基线方案（线性路径速度、$t \sim U(0, 1)$、64 通道 U-Net、$5{,}000$ 次更新）出发，每行变动单个设计轴（跑 2～4 个训练种子），并在 EDM（$\rho = 7$）与线性两条网格上评估 5,000 样本 Heun FD：

<!--en:380353a1-->
::: {.slide title="诊断 logit 正态时间的低噪声饥饿"}

<!--en:eff9785e-->
[为何居中 logit 正态时间损害 28×28 服饰]{.kicker}

<!--en:63d18fa7-->
为何将 logit 正态训练时间居中于 $m = 0$（$t = 0.5$）会使 FD 恶化 $+0.5$ 至 $+1.3$，而将中心移至 $m = -0.5$（$t \approx 0.38$）或 EDM 的 $m = -1.2$（$t \approx 0.23$）即可恢复最佳质量？

<!--en:72f1b51a-->
- **精细细节区饥饿（$t \le 0.03$）**：标准 logit 正态（$m = 0, s = 1$）在 $t = 0.03$ 以下仅投放 $< 1/3000$ 的训练抽样（均匀 $t$ 为 $3\%$），使 $t = 0.01$ 处的测试速度损失从 **$430$ 飙升至 $690$**。

<!--en:9bc31ffb-->
- **分辨率依赖性**：大型 $512^2$ 潜在模型因高分辨率抬升了粗尺度信噪比而适合 $m = 0$；小型 $28 \times 28$ 图像在更低噪声处成型（$m < 0$）。

<!--en:2d7a029d-->
::: {.slide title="选择扩散方案：三条设计准则"}

<!--en:3feb0d15-->
[综合实证与理论发现]{.kicker}

<!--en:f0b78cbc-->
在新领域或新分辨率上配置扩散或流匹配方案时，三条准则统领设计空间：

<!--en:4a5788e4-->
1. **在抵达纯噪声（$\alpha_1 = 0$）的路径上选择良态目标**：线性路径速度预测、余弦路径 $\mathbf{v}$-预测与 EDM 预条件在 $[0, 1]$ 两端均保持良好尺度，同时避免 $\alpha_1 \to 0$ 除零爆炸与亮度泄漏（$\lambda_1 > -\infty$）。

<!--en:eec46856-->
2. **将训练噪声水平配置在空间结构成型处**：小型 $28 \times 28$ 图像适用均匀 $t$ 或向低噪声平移的 logit 正态分布（$m < 0$）；边长缩放 $r$ 倍时，将对数信噪比调度下移 $2\log r$。

<!--en:53295774-->
3. **为样本而非为变分界选择损失权重 $w(\lambda)$**：平坦 $w(\lambda) \equiv 1$（`bound`）训练似然界；压低高对数信噪比权重的方案如 $w(\lambda) = e^{-\lambda/2}$（流匹配或 $\mathbf{v}$-预测）在实践中产出更优样本（Kingma 与 Gao，2023）。在混合分布上，变分界权重甚至未给小网络带来最佳流似然。

<!--en:6cb6e02d-->
::: {.slide title="概念自测：ELBO 拆分、权重与分辨率"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:d4ef7bc2-->
自测对扩散似然界与设计空间的掌握：

<!--en:235bd789-->
1. **为何连续空间中 $L_0$ 可为负**：对二维数据（$d = 2$），在最小噪声比 $e^{-\lambda_{\max}} = \sigma_{\min}^2/\alpha_{\min}^2 = 10^{-4}$ 且不可约噪声误差 $\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 \approx 2$ 处，重建项 $L_0 = \frac{d}{2}\log(2\pi e^{-\lambda_{\max}}) + \frac{1}{2}\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2$ 是多少？

<!--en:dae5616d-->
2. **识别有效的似然界**：在线性路径配 $t \sim U(0, 1)$ 下，噪声损失对应 $w(\lambda) \propto \operatorname{sech}^2(\lambda/4)$，而速度损失对应 $w(\lambda) \propto e^{-\lambda/2}$。哪一个是噪声增强数据上的有效似然界，为什么？

<!--en:557b98b6-->
**答案**：

<!--en:f58a381b-->
1. $L_0 = \log(2\pi \times 10^{-4}) + \frac{1}{2}(2) \approx -7.37 + 1.00 = \mathbf{-6.37\text{ nats}}$（微分对数密度项）。加上实测的对数信噪比积分（$\approx +8.75$ 奈特；在代码实际 $e^{-\lambda_{\max}} \approx 1.1 \times 10^{-4}$ 下两端项为 $\approx -6.3$ 奈特），总上界为 $\approx \mathbf{+2.47\text{ nats}}$。

<!--en:cf754d6a-->
2. **速度损失（$w(\lambda) \propto e^{-\lambda/2}$）**：因 $e^{-\lambda/2}$ 关于 $\lambda$ **单调递减**，它是噪声增强数据上阶梯函数 ELBO 的正混合；而 $\operatorname{sech}^2(\lambda/4)$ 在 $\lambda = 0$ 处达峰。

<!--en:bddada72-->
::: {.slide title="概念自测：ELBO 拆分、权重与分辨率（续）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:052be68a-->
3. **跨分辨率平移调度**：若对数信噪比调度 $\lambda_t$ 已针对 $28 \times 28$ 图像调优，在 $56 \times 56$ 图像与 $112 \times 112$ 图像上应将 $\lambda_t$ 平移多少个对数信噪比单位？

<!--en:23db34b8-->
**答案**：

<!--en:d4c14d15-->
3. 向下平移 $\log(r^2) = 2\log r$：对 $56 \times 56$（$r = 2$）平移 **$-\log 4 \approx -1.39$**；对 $112 \times 112$（$r = 4$）平移 **$-\log 16 \approx -2.77$**。

<!--en:47e475e6-->
::: {.slide title="小结：似然、加权与设计空间"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:62f50a9a-->
| 设计轴 | 数学表述 | 关键理论 / 实证结论 | 实践设计准则 |

<!--en:b8b5e132-->
| **离散与连续 ELBO** | $\frac{1}{2}\int_{\lambda_{\min}}^{\lambda_{\max}} \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\,d\lambda + L_T + L_0$ | 每步权重为 $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$；$w(\lambda) \equiv 1$ | 二维混合分布上与精确 NLL 吻合在 $0.005$ 奈特内 |

<!--en:2d53b279-->
| **概率流 ODE NLL** | $\log p_1(\mathbf{x}_1) + \int_{t_{\min}}^1 \nabla \cdot \mathbf{u}_t(\mathbf{x}_t)\,dt$ | 经雅可比迹（$\text{RK4}$）求精确对数密度 | 高 $d$ 空间使用 Hutchinson 迹估计 $\mathbf{r}^\top(\nabla\mathbf{u}_t)\mathbf{r}$ |

<!--en:51878abe-->
| **规范 $w(\lambda)$ 加权** | $w(\lambda) = 2\,c(t)\,p(t)\,|dt/d\lambda|$ | 流匹配与余弦 $\mathbf{v}$ 共享 $w(\lambda) \propto e^{-\lambda/2}$ | 单调递减 $w(\lambda)$ 有利于感知样本 FD |

<!--en:77c44d3d-->
| **EDM 预条件** | $c_{\mathrm{skip}}\bar{\mathbf{x}} + c_{\mathrm{out}}F_{\boldsymbol\theta}(c_{\mathrm{in}}\bar{\mathbf{x}}; \bar\sigma)$ | 跨 $\bar\sigma$ 将输入与目标方差归一化为 $1$ | 实测数据集均方根 $\sigma_{\mathrm{data}}$（Fashion-MNIST 为 $0.83$） |

<!--en:4771741c-->
| **分辨率调度平移** | $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$ | $r \times r$ 汇聚将粗尺度 SNR 提升 $r^2$ 倍 | 分辨率升高时将训练噪声水平向高噪声平移 |
