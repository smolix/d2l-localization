<!--en:158dbceb-->
# 采样器、反演与编辑

<!--en:acaeef46-->
扩散采样器每走一步都要评估一次分数或速度网络，因此生成一张图像的计算成本随步数线性增长。在 :numref:`sec_diffusion-images` 中，概率流 ODE 的 50 步 Euler 更新以二十分之一的开销逼近了千步祖先链的 Fréchet 距离（FD）。由于 :numref:`sec_diffusion-gaussian-paths` 的训练回归仅依赖单个时刻 $t$ 处 $\mathbf{x}_t$ 的边缘分布而非多步联合分布，单个训练好的网络能够支撑一整族连续的随机与确定性逆向过程 :cite:`Song.Meng.Ermon.2020`。

<!--en:78243f30-->
本节推导*去噪扩散隐式模型*（DDIM）家族，证明其确定性成员（$\eta = 0$）与 $(\bar{\mathbf{x}}, \bar\sigma)$ 坐标下概率流 ODE 的 Euler 法完全重合，并跨步数预算与时间网格比较一阶（Euler/DDIM）、二阶（Heun）与多步（Adams–Bashforth / DPM-Solver++）求解器。最后，我们利用确定性 ODE 的可逆性，无需重新训练即可实现图像到噪声的反演、潜在空间插值、部分加噪编辑与零样本图像修复。

<!--en:ca9307f2-->
## 确定性与随机采样器

<!--en:1b424c95-->
:numref:`sec_diffusion-integration` 中的两种采样器——祖先链与 Euler 法——尽管一个每步加入新噪声而另一个不加，但读取网络的方式完全相同。在高斯路径的点 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ 处，网络给出干净点的估计 $\hat{\mathbf{x}}_0$ 与噪声的估计 $\hat{\boldsymbol\epsilon}$，二者互相决定：

<!--en:c68879b7-->
无论网络训练时预测的是哪种目标，:numref:`sec_diffusion-integration` 的 `d2l.make_pred` 都会将其封装为在任意噪声水平返回该数对的函数 `pred(x, alpha, sigma)`，本节的所有采样器只读取这一接口。

<!--en:215a7914-->
### DDIM 家族与 Euler 法

<!--en:e9438683-->
取时刻 $t$ 与更早的时刻 $s < t$。从 $t$ 到 $s$ 的一步采样只需把服从 $\mathbf{x}_t$ 分布的点变成服从 $\mathbf{x}_s$ 分布的点；回归目标除此之外不施加任何约束。写出 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，在 $0$ 与 $\sigma_s$ 之间任选一个噪声尺度 $\tilde\sigma$，并令

<!--en:7072320c-->
其中 $\boldsymbol\xi$ 与 $\boldsymbol\epsilon$ 独立。两项噪声方差之和恰好为 $\sigma_s^2$，因此给定 $\mathbf{x}_0$ 时对任意 $\tilde\sigma$ 均有正确的 $\mathbf{x}_s$ 分布；又因 $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t \mathbf{x}_0) / \sigma_t$，每个 $\tilde\sigma$ 都定义了从 $\mathbf{x}_t$ 到 $\mathbf{x}_s$ 的一步转移。采样器用网络估计取代 $\mathbf{x}_0$ 与 $\boldsymbol\epsilon$：

<!--en:2b3153c0-->
该步将预测的干净点连同预测噪声移至水平 $s$，并把其中一部分噪声替换为新鲜噪声。:citet:`Song.Meng.Ermon.2020` 用强度参数 $\eta \geq 0$ 度量新鲜噪声占比：

<!--en:ffb608c3-->
其中 $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s < 1$，$\mathrm{SNR} = \alpha^2 / \sigma^2$。当 $\eta = 1$ 时，$\tilde\sigma^2$ 正是 :numref:`sec_diffusion-gaussian-paths` 加噪链下给定 $\mathbf{x}_t$ 与 $\mathbf{x}_0$ 时 $\mathbf{x}_s$ 的方差（练习 :exref:`ex_samplers-forward-step`），此时该步以估计值代替真值从该链的后验采样。当 $\eta = 0$ 时不加入任何新鲜噪声，步骤完全确定。这就是*去噪扩散隐式模型*（DDIM）——称为“隐式”，是因为它通过噪声到数据的映射而非密度链定义样本。

<!--en:0b73c700-->
`ddim_sample` 在 `path.grid` 网格上搭配任意预测器 `pred(x, alpha, sigma) -> (x0, eps)` 运行 DDIM 家族，并可在 `t_end`（默认为数据端）处暂停，以便外层循环在各噪声水平之间对样本施加操作。

<!--en:461df87b-->
迈一大步确定性步长会带来多大误差？考虑本身就是标准高斯分布的数据，沿保方差路径运行。此时 $\mathbf{x}_t$ 在每个时刻都是标准高斯分布，精确采样器不应移动任何点。精确估计为 $\hat{\mathbf{x}}_0 = \alpha_t \mathbf{x}_t$ 与 $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x}_t$，而从 $t = 1$ 到 $t = 0$ 的一步确定性大步返回 $\hat{\mathbf{x}}_0 = \alpha_1 \mathbf{x}_1$：由于 $\alpha_1 \approx 0.0066$，整个点云几乎坍缩到了均值上。原因在于单步在整个跨度内把噪声估计固定为常数，而沿精确轨迹它在不断变化。

<!--en:27c57093-->
当 $\eta = 0$ 时，该步写作 $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$，正是 :numref:`sec_diffusion-integration` 中 `ode_sample` 执行的更新。在那里推导的坐标 $\bar{\mathbf{x}} = \mathbf{x} / \alpha_t$ 与 $\bar\sigma_t = \sigma_t / \alpha_t$ 下，它写作

<!--en:bc0b235f-->
这正是概率流 ODE $d\bar{\mathbf{x}} / d\bar\sigma = \hat{\boldsymbol\epsilon}$ 的一步 Euler 更新，而上文的比值 $\kappa$ 恰好就是 $\bar\sigma_s / \bar\sigma_t$。因此，在每条高斯路径上 DDIM 都是 Euler 法；在相同噪声水平上，$\eta = 0$ 时的 `ddim_sample` 与 `ode_sample` 是在两套坐标系下计算同一个函数。:numref:`sec_mdl-ddim-guidance` 证明了这一等价性及两个极端情形：单点数据在任意步长下均无误差积分（因为 $\hat{\boldsymbol\epsilon}$ 沿每条轨迹恒定），而高斯数据每迈一步都会收缩（:numref:`fig_mdl-dyn-ddim-strides`）。

<!--en:548b0480-->
### 新鲜噪声与大步长

<!--en:840ca763-->
既然同一个网络支持任意 $\eta$，究竟该选多大的噪声强度？令 $f = \tilde\sigma^2 / \sigma_s^2$，则更新式（:eqref:`eq_diffusion-ddim-step`）写作

<!--en:7cb0f626-->
家族中每个成员将干净估计放置到水平 $s$ 的方式完全相同，只是随行噪声方差中有比例 $f$ 换成了新鲜噪声。在细网格上，即便 $\eta = 1$，$f$ 也很小；在十步粗网格上，$\eta = 1$ 采样器每步都会换掉大部分噪声。

<!--en:b0ca4de4-->
支持引入新鲜噪声的理由很充分。:numref:`sec_diffusion-integration` 的祖先步在一阶上拆为一步保持当前分布 $p_t$ 不变并将离群点拉回的 Langevin 步，加上一步概率流 ODE 的 Euler 步；任何注入噪声且保持边缘分布的逆过程皆可如此拆分（:numref:`sec_mdl-time-reversal`）。因此随机采样器不断把状态拉向模型分布，前一步的误差可能在下一步被部分遗忘；而确定性采样器会把每一步的误差一路带到终点。

<!--en:fa20a712-->
反对它的理由同样充分。Langevin 拉回效应仅针对小步长成立。跨大步长时，精确逆向转移远非高斯分布（:numref:`sec_diffusion-integration` 的练习 :exref:`ex_gaussian-paths-gaussian-reversal`），大步长随机更新自身会引入新的误差。因此确定性采样器理应在小预算下胜出；一旦步长足够小，随机采样器能否反超，我们将在 :numref:`subsec_diffusion-samplers-quality` 的图像实验中实测。:numref:`fig_diffusion-two-samplers` 在混合分布上展示了该家族的两端。

<!--en:3536d68d-->
![精确预测器在三峰混合分布上保方差路径 200 步的 DDIM 家族两端，从 $t = 1$ 的三个起点（圆圈）走到 $t = 0$（叉号）；灰色为训练数据。（a）$\eta = 0$ 时每个起点沿光滑曲线落入某个模式。（b）$\eta = 1$ 时路径呈锯齿状，且此处三个起点中有两个落入了与（a）不同的模式；噪声主导的前半段路径以浅色绘制。两者在 $t = 0$ 处产出相同的分布。](../img/mdl-diffusion-two-samplers.svg)

<!--en:bff31552-->
有两种随机采样器必须区分开。祖先链加入的是前向步方差 $\sigma_t^2 - (\alpha_t / \alpha_s)^2 \sigma_s^2$，而 $\eta = 1$ 加入的是后验方差，比前者小一个因子 $\sigma_s^2 / \sigma_t^2$；两者移动到相同的均值。因此祖先链并非 DDIM 家族成员：它保留的噪声与新增的噪声方差之和超过了 $\sigma_s^2$。究竟哪个方差正确？一般而言两者皆非。当数据是单点时后验方差精确（此时 $\mathbf{x}_t$ 对 $\mathbf{x}_0$ 不留任何疑义），当数据是保方差路径上的标准高斯时前向步方差精确。对每坐标方差小于 1（比噪声窄）的数据，最优高斯方差介于两者之间；对更宽的数据，它甚至可超过前向步方差（练习 :exref:`ex_samplers-optimal-variance`）。在千步网格上，除最后几步（此时两个方差都极小）外，该因子接近 1，因此选择无关紧要；但在五十步上差异显著。

<!--en:4539a4a9-->
## 更少的步数

<!--en:4970bfe2-->
一阶方法的误差与步长成正比，因此跳过步数会以可预测的方式损失精度。我们先在能够精确计算误差的问题上度量这一损失，再考察更高阶方法与更合理的步长排布能挽回多少。预先提醒一句：我们在图像上测得的具体数值属于这个小型模型，不会照搬到下一个模型；但找到它们的实验流程是通用的。

<!--en:e0621817-->
### 在贯穿示例上跳步

<!--en:724835e1-->
回到 :numref:`sec_diffusion-denoising` 的三峰混合分布 `mix`，我们在每个噪声水平都能精确计算其后验均值以及精确数对 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$；`pred_exact` 将该数对封装为采样器接口。我们抽取 20,000 个起点与同等数量的数据点，并打印数据的*散布度*（点到最近模式中心的平均平方距离，:numref:`sec_diffusion-denoising`）。每个模式每坐标方差为 $0.25$，因此散布度略低于 $0.5$。

<!--en:5d8e08cc-->
使用精确预测器时，同一出发点的十步样本与千步样本之间的任何差异都是步长离散化误差，对一阶方法而言步数翻倍则误差应减半。我们在保方差网格上以 5 至 1,000 步运行 DDIM，打印到千步样本的平均距离与散布度；在 $\eta = 0$ 的散布度旁并列打印相同起点下 $\eta = 1$ 与祖先链的散布度。

<!--en:11c8d4a0-->
正如预测，步数每翻一倍，距离就减半：在模式间距约 5 个单位的尺度上，5 步时约 0.4，10 步时 0.2，50 步时 0.04。误差还带有方向性：10 步时确定性样本的散布度约 0.38（真实数据为 0.47 至 0.48），左图中的点云肉眼可见地比背景真实数据更紧凑。单步在跨度内将噪声估计固定为起点值，这对高斯数据总是过度去噪（练习 :exref:`ex_samplers-gaussian-data`）；而一旦噪声小到足以分辨各模式，混合分布的每个模式都表现得像每坐标方差 $0.25$ 的高斯数据。

<!--en:01a4c406-->
随机采样器则在两个方向上偏离。在 10 步时，$\eta = 1$ 将模式进一步收窄至散布度约 0.32，而祖先链则将其撑宽至约 0.52（超过真实数据）。初看令人意外：加入噪声的 $\eta = 1$ 反而比不加噪声的 $\eta = 0$ 更窄。家族中每个成员都将相同的总方差预算 $\sigma_s^2$ 分配给保留噪声与新鲜噪声。对高斯数据，干净估计与噪声估计均为 $\mathbf{x}_t$ 的正倍数，因此保留噪声与干净估计同向对齐，通过交叉项增大散布；新鲜噪声与两者独立，只贡献自身方差。在粗网格上像 $\eta = 1$ 那样把预算从保留噪声挪给新鲜噪声，反而会收窄样本（练习 :exref:`ex_samplers-gaussian-data` 给出了证明）。祖先链保留的噪声与 $\eta = 1$ 相同，却加入了超出预算的新鲜噪声，多出的方差适合与噪声等宽的数据，而非比噪声窄的模式。在细网格上，三种采样器均收敛至真实数据的散布度。能朝两个方向偏离的统计量无法按大小给采样器排序，因此在图像上我们采用对双向误差均有惩罚的分数。

<!--en:0d6b50b6-->
### 二阶方法与步长网格

<!--en:cf3519d3-->
Euler 法在一步之内保持斜率恒定，因此全程误差仅与步长成正比。Heun 法（:numref:`sec_mdl-euler-runge-kutta`）先以 Euler 步作为试探步，在试探点再次求斜率，再用首尾两斜率的平均值推进：

<!--en:aba03f99-->
其误差随步长平方下降，代价是每步两次求值。对标准高斯数据，噪声估计为 $\hat{\boldsymbol\epsilon} = \bar\sigma \bar{\mathbf{x}} / (1 + \bar\sigma^2)$，精确概率流将 $\bar{\mathbf{x}}$ 乘以 $\sqrt{(1 + \bar\sigma_s^2) / (1 + \bar\sigma_t^2)}$。从 $\bar\sigma_t = 1$ 到 $\bar\sigma_s = 0.5$，精确因子为 $0.791$，Euler 步给出 $0.75$，Heun 步给出 $0.80$——误差分别为 $0.041$ 与 $0.009$，两倍求值换来约四分之一的误差。有两个特殊步骤无法求第二斜率：在 $\bar\sigma = 0$ 处已无噪声可估，而从 $\bar\sigma = \infty$ 出发的步长无限长、只能写成 $\hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$ 的形式。因此到达 $\bar\sigma = 0$ 的最后一步与从 $\bar\sigma = \infty$ 出发的第一步均采用 Euler 步，`heun_sample` 在 $n$ 步上花费 $2n - 1$ 次求值（在线性路径纯噪声起点下为 $2n - 2$ 次）。

<!--en:c31e1113-->
第二次求值是否划算取决于步长排布。在带精确场的一维混合分布上，均匀网格的 Heun 法在约四十次求值以下输给 Euler 法；但在向数据端加密的网格上它在所有预算下都胜出，而同样的加密却令 Euler 法的误差翻倍以上（:numref:`sec_mdl-sampling-learned-dynamics`）。:citet:`Karras.Aittala.Aila.ea.2022` 将早期采样器捆绑在一起的两个选择——方法阶数与步长排布——解耦开来，并通过令 $\bar\sigma^{1/\rho}$ 均匀分布来向数据端加密步长：

<!--en:7a98d71a-->
随后再走最后一步抵达 $\bar\sigma = 0$；对 $[-1, 1]$ 中的图像，取 $\bar\sigma_{\max} = 80$、$\bar\sigma_{\min} = 0.002$ 与 $\rho = 7$。网格是采样器自身的选择，独立于训练路径，因为 `make_pred` 会把任意噪声水平换算到网络自身的时间。`edm_grid` 返回这些水平，`heun_sample` 可沿任意水平列表运行 Heun 步。下面我们打印三种选择的十步网格：保方差路径的时间均匀网格、线性路径的时间均匀网格，以及 Karras 等人的网格——按其论文 *Elucidating the Design Space of Diffusion-Based Generative Models* 称为 EDM 网格。

<!--en:7c7180ce-->
按时间均匀的网格在 $\bar\sigma$ 上截然不同。保方差网格把十步中的四步花在 $152$ 到 $6.1$ 之间，最后从 $0.34$ 一步抵达数据；线性网格从无穷大一步跨越 $9$ 以上的所有区间，并在 $4$ 到 $0.11$ 之间安排了七步；EDM 网格从 $80$ 起步，同样在 $4$ 以上花掉四步，并把最后三级密布在 $0.12$ 以下。哪种分配最适合某个模型无法单凭水平表看出，下文将在图像上实测。

<!--en:298b0b39-->
### 指数积分器与多步求解器

<!--en:536b5947-->
Heun 法为达到二阶精度每步需要两次求值。一条更省算力的路线正是我们一直在走的坐标系。在 $\mathbf{x}$ 坐标中，概率流 ODE 包含一项关于 $\mathbf{x}$ 线性、与网络无关的部分：例如在保方差路径上，无论分数为何，漂移项都会以速率 $\tfrac12\beta(t)$（$\beta(t)$ 为噪声调度速率）收缩 $\mathbf{x}$。该线性部分的精确解是指数衰减（此处即因子 $\alpha_t$），除以 $\alpha_t$ 便将其消去；剩下的 $d\bar{\mathbf{x}} / d\bar\sigma = \hat{\boldsymbol\epsilon}$ 只包含网络。精确积分线性部分、仅近似网络项，这正是*指数积分器*的核心思想 :cite:`Zhang.Chen.2023,Lu.Zhou.Bao.ea.2022`。在步内保持 $\hat{\boldsymbol\epsilon}$ 恒定的 DDIM 是它的一阶成员，因此让 DDIM 看起来像 Euler 法的坐标变换本身就是这类求解器的精髓。高阶成员的区别仅在于如何让 $\hat{\boldsymbol\epsilon}$ 在步内变化：DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022` 在 $\log \bar\sigma$ 的步中点处做第二次求值（练习 :exref:`ex_samplers-dpm-solver`）。

<!--en:779a3e66-->
这第二次求值其实可以省去。上一步已经在刚离开的噪声水平处算过 $\hat{\boldsymbol\epsilon}$，*多步*方法直接复用它：由最近两次估计将 $\hat{\boldsymbol\epsilon}$ 线性外推至当前步的中点。记当前步长为 $\Delta = \bar\sigma_s - \bar\sigma_t$、上一步长为 $\Delta'$，起点估计分别为 $\hat{\boldsymbol\epsilon}_t$ 与 $\hat{\boldsymbol\epsilon}'$，则二阶 Adams–Bashforth 步写作

<!--en:cbc435ea-->
当噪声估计在相邻两步间不变时，该式退化为 DDIM；否则校正项以每步单次求值的开销追踪其变化。第一步没有前序估计，因此采用 Euler 步；从 $\bar\sigma = \infty$ 出发后的下一步因 $\Delta'$ 无穷大同样采用 Euler 步。DPM-Solver++(2M) :cite:`Lu.Zhou.Bao.ea.2025` 将同一思想用于干净图像估计并在 $\log \bar\sigma$ 中外推，它及其近亲是十至二十五次求值预算下的常规首选。`multistep_sample` 沿任意水平列表执行上述步骤。

<!--en:e2465226-->
### 图像上质量与求值次数的权衡

<!--en:f5619541-->
在图像上，向量场是学习得到的。我们用线性路径的速度目标训练 :numref:`sec_diffusion-images` 的类别条件 U-Net（约 120 万参数）共一万次更新，在单张 GPU 上只需几分钟。十分之一的标签替换为空标签，采样使用权重的滑动平均。本节其余实验共用这一网络。无引导采样器（下文 $\gamma = 1$）以均等频率请求每个类别（第 $i$ 个样本请求类别 $i$ mod 10），带引导采样器（$\gamma > 1$）同时评估空标签，反演与编辑则各自使用图像真实标签。

<!--en:604989db-->
我们在 `d2l.FeatureCNN` 特征空间中用 1,000 张样本相对 1,000 张测试图像的 Fréchet 距离（FD）打分（:numref:`sec_diffusion-images`）。在此样本量下，两组真实图像互相比对已得分略低于 1，且每次重新抽样波动 0.15 至 0.2（:numref:`subsec_diffusion-fd-reference`）。因此每项测量均在三组 1,000 张噪声图像上重复（所有采样器共享同一批噪声以实现配对比较），并报告均值加减半极差；下限行将测试图像与另三组真实图像对比。落在半极差以内的差异不视为显著差异。`fd_runs` 还接受引导强度 $\gamma$（下一小节使用，$\gamma = 1$ 表示普通条件场）。

<!--en:2e1878d0-->
参考下限约 0.9。第一张表在时间均匀的保方差路径上回答了前文遗留的问题，此时 $\eta = 0$ 的 DDIM 即上方打印的第一张网格上的 Euler 法。若新鲜噪声真能纠正确定性采样器一路累积的误差，随着步长缩短，$\eta = 1$ 与祖先链应逐步追近并在千步之前反超 $\eta = 0$。

<!--en:fe584eee-->
它们确实追近了，但从未反超。直至两百步，$\eta = 0$ 在每个预算上的得分都比 $\eta = 1$ 低三分之一到近一半，远远超出半极差；到千步时三者落入彼此约 0.2 以内，介于约 1.3 与 1.5 之间。在这个模型上，新鲜噪声从未奏效：没有任何预算下随机采样器能以超出半极差的优势击败 $\eta = 0$，到千步时祖先链也只是打平。直至一百步，祖先链输得最惨——五十步时得分约 8 至 11，还不如十步 DDIM（略高于 5）。它的前向步方差适合与噪声等宽的数据，而服饰在低噪声下已几乎定型，多余方差化作噪点；下一小节末尾的图像行清晰呈现了这一现象。DDIM 自身在百步之后仅变动约十分之一，五十步时便以二十分之一的求值次数落到千步链的约三分之一差距内——这正是 :citet:`Song.Meng.Ermon.2020` 的核心发现。

<!--en:2c9aa0fb-->
关于新鲜噪声的这一结论只适用于当前模型，不应外推到大型模型。在 $64 \times 64$ ImageNet 上，:citet:`Karras.Aittala.Aila.ea.2022` 发现在每步 Heun 之前注入经过调节的少量噪声优于确定性采样器；:citet:`song2021score` 的预测–校正采样器在求解器步间插入 Langevin 步以达同一目的；Restart 采样 :cite:`Xu.Deng.Cheng.ea.2023` 则在大预算下获益最多。背后机制仍是前文所述的 Langevin 拉回效应：处理复杂数据的大型模型会产生可被后续噪声修正的误差，在步数充足时，校正收益压过新增噪声带来的方差。

<!--en:687bfc98-->
第二张表按网络求值次数而非步数统计，因为求值次数才决定生成开销。它在三条网格（线性网格、$\rho = 7$ 的 Karras 等人 EDM 网格，以及把步长从数据端移向高噪声端的 $\rho = 3$ EDM 网格）上以约 10 至 100 次求值运行 Euler 法、Heun 法与多步采样器。Heun 法步数约为一半，且在有限起点水平的 EDM 网格上比预算少一次求值。

<!--en:91c99e59-->
两张表如何衔接？下方曲线将第一张表的采样器与线性网格上的三种求解器画在同一条网络求值次数横轴上。

<!--en:a1410a17-->
二阶方法率先抵达模型的渐近 FD 平台（$\approx 1.1$–$1.3$，高出有限样本下限约 $0.3$）：线性网格上的 Heun 法仅用 20 次函数求值即达 $\approx 1.2$–$1.3$，二阶多步求解器到 50 次抵达，而 Euler 法需要 50 至 100 次。

<!--en:29e9efbe-->
步长排布与求解器阶数同等重要。在 10 次求值处，Euler 法在线性网格得分 $\approx 3.2$、在 VP 网格 $\approx 5$、在 EDM（$\rho = 7$）网格 $\approx 6.5$；Heun 法在线性网格得分 $\approx 1.6$，在 EDM 网格却高达 $12$–$15$。将 $\rho$ 降至 $3$（把步长从数据端移向高噪声端）进一步恶化了 10 次与 20 次求值的表现。在 $\bar\sigma \approx 4$ 以上（像素标准差 $\approx 0.7$ 的数倍），加噪图像近乎纯高斯噪声且轨迹几乎笔直；线性网格两步跨过 $\bar\sigma > 4$（$\infty \to 9 \to 4$），而十步 EDM 网格在那里耗费了四步，留给服饰结构成型的中间区间的步数过少。

<!--en:c41b2359-->
### 积分误差、引导与采样器选择

<!--en:55bf586a-->
至此仅凭 FD 评判采样器，而 FD 评估的是样本集合的分布，并不反映单个样本距同一噪声图像精确积分终点的距离。为看清 FD 之外求解器损失了什么，我们用 200 次求值的 Heun 法积分每张噪声图像作为参照，并度量各求解器相对它的逐像素均方根距离。

<!--en:b4bcbdb1-->
我们在两个向量场上重复这一测量，因为引导改变了被积分的场。无分类器引导（:numref:`subsec_diffusion-images-guided`）从无标签预测向有标签预测外推，$\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$，其中 $\gamma = 1$ 即条件场，且每次引导求值消耗两次网络前向传播。越过两项基准外推的场沿轨迹理应变化更剧烈，因此我们预期在 $\gamma = 2$ 下每个求解器都需要更多求值才能跟上。

<!--en:6d2cdeba-->
两项指标给出不同排序，而这一分歧揭示了 FD 的特性。在无引导的十次求值处，Heun 样本距参照比 Euler 更远（距离 0.12 至 0.13 对比约 0.1），FD 却只有 Euler 的一半（约 1.6 对比约 3.2）。FD 衡量的是样本分布而非单张误差：求解器可以为某张噪声画出另一件服饰，却依然产出逼真的样本集。

<!--en:d80aa3e6-->
如期所示，引导使场更难追踪。在 $\gamma = 2$ 处，参照本身得分约 2.1 至 2.3，因为引导以逼真度换取类别一致性。到二十次求值时，所有求解器仍高出参照 0.4 至 1；到五十次时，多步采样器已进入参照区间或边缘，Heun 法仍高出 0.15 至 0.2，Euler 法约高出 0.3。逐像素距离仅部分印证了这一预测：在二十次求值处，Heun 相对参照的距离比无引导时大三分之一到一半，而 Euler 与多步采样器仅变动六分之一以下，且在十次与二十次求值处多步采样器最接近参照。由此可见，在引导下只有多步采样器在五十次求值（一百次网络前向传播）内触及平台；Heun 与 Euler 需要更多次，表中尚未触底。

<!--en:4d59de78-->
积分误差也肉眼可见。下方展示了四种采样器从完全相同的八张噪声图像与标签生成的八张服饰：50 步祖先链、10 步与 50 步 DDIM，以及线性网格上 20 次求值的 Heun 法。

<!--en:b293731e-->
三行确定性采样器逐列一一对应，因为确定性采样器都在近似同一个噪声到图像的映射；10 步抹平了 50 步与 Heun 法共同保留的印花与边缘细节。祖先链那一行则布满颗粒，背景与面料均现噪点——第一张表中的超额方差在此一览无余。

<!--en:5bfc1105-->
那么，面对一个尚未测量的模型，应当如何选择采样器？固定一批噪声图像与一项指标，从模型自身训练路径的网格上的确定性求解器起步，不断将求值次数翻倍，直至分数变动小于运行间波动范围。剩余差距属于模型本身，采样器能做的极致就是不再额外引入误差。在这个模型上，该流程在曲线走平处停止——Heun 法约二十次求值，且新鲜噪声毫无帮助。在引导下它停得更晚——多步采样器约五十次求值，凭借每步单次求值与最小积分误差成为更优默认项。借用论文中的网格前同样应通过这一检验。到十次求值时没有任何求解器触及平台，要在一两步内抵达平台需要另一类模型（:numref:`sec_diffusion-few-step`）。

<!--en:93fd633d-->
## 反演与编辑

<!--en:c51fb937-->
确定性采样器积分的是微分方程，而微分方程可以双向运行。反向运行它就能为每张图像求得一张噪声图——它的*编码*（code），采样器由此可复现原图。编码支持图像间插值；同一个采样器若从部分加噪图像出发或在每步施加像素约束，还能完成图像编辑与修复，全程无需重新训练。

<!--en:5a1fee50-->
### 潜在编码

<!--en:676102e7-->
`ddim_invert` 向上运行确定性采样器，从 $t = 0$ 处的图像走向噪声。每一步按如下 Euler 步从水平 $t$ 走到下一水平 $t' > t$：

<!--en:79434d1b-->
其中噪声估计在低端求值——那是编码器唯一掌握的点。第一步位于预测器无定义的 $\bar\sigma = 0$ 处，改用下一级的噪声水平读取图像。

<!--en:0c6b723d-->
解码器则使用高端求值的 $\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_{t'}, \bar\sigma_{t'})$ 退回。两次估计相差 $\hat{\boldsymbol\epsilon}$ 在步内的变化量，因此即便使用精确向量场，往返重建也不精确，其误差应像任何一阶误差一样随步长缩小。往返过程双向运行的是同一个场，因此无论该场是否准确，往返误差度量的都是该场上的步长误差。不过学得的场沿轨迹可能比精确场变化得更剧烈，那样往返收敛就会更慢。我们在线性路径上以 10 至 200 步对 100 张测试图像（各带真实标签）编码再解码，并用精确场让 20,000 个混合分布点经历同样往返。

<!--en:871a1a0f-->
两组往返均不精确，且误差都稳步下降：从 10 步到 100 步，两者的均方根误差均缩小约六倍（不及理想一阶误差的十倍），而从 50 步起图像误差的下降速度至少与混合分布相当。可见学得的场沿轨迹并不比精确场更粗糙，余下的是步长误差。在 50 步时，在 $-1$ 到 $1$ 的像素尺度上误差为每像素 0.05 至 0.06，第三行已贴近原图；在 10 步时误差约 0.19，第二行丢失了末件衬衫格纹等细节。

<!--en:38a37ed3-->
编码本身则不那么令人满意。它们的标准差在 10 步时约 0.7，到 200 步时仍低于 0.9——能复现图像的编码比采样器设计所用的标准噪声更窄。因此反演编码并非标准高斯噪声的典型抽样，在编码间插值或在其附近采样新编码时务必留意。

<!--en:65e47e36-->
借助编码编辑真实照片还会遇到第二个独立难题。反演沿一个场的轨迹前进，而引导采样器积分的是另一个场，因此从反演编码出发做引导采样会偏离原轨迹，不再复现原图。空文本反演（null-text inversion）:cite:`Mokady.Hertz.Aberman.ea.2023` 通过在每步优化空标签嵌入直至引导采样器从该编码复现原图来修复这一问题。

<!--en:7c9f7278-->
由于采样器是编码的连续函数，我们可以通过在两张图像的编码之间插值实现图像过渡。直线插值是糟糕的路径：两个等范数 $r$、夹角 $\omega$ 的编码中点范数为 $r \cos(\omega/2)$，当编码像独立噪声图那样近乎正交时范数缩小约 $\sqrt{2}$ 倍，而解码器从未从如此短的编码启动过。球面插值改沿两个编码之间的大圆弧移动：

<!--en:52a5422e-->
从而全程保持端点的范数。我们在两张测试短靴图像的 50 步编码之间解码八个插值点；整行属于同一类别，使解码器可使用单个标签。

<!--en:875825fc-->
形状从一只短靴渐变为另一只，但中间帧更像两只靴子的叠加，而非第三只新靴子。球面插值保证了编码范数正确，却并无任何机制迫使解码器把两只靴子之间的编码映射到第三只靴子。

<!--en:e3c292ab-->
### 通过部分加噪编辑

<!--en:9490ddbf-->
反演寻找精确复现图像的噪声；编辑想要的恰恰相反——一个忘掉输入细节、保留整体布局的起点。:citet:`Meng.He.Song.ea.2022` 因此直接用新噪声将草图或粗糙拼贴等粗略输入 $\mathbf{y}$ 加噪至中间时刻 $t_0$（$\mathbf{x}_{t_0} = \alpha_{t_0} \mathbf{y} + \sigma_{t_0} \boldsymbol\epsilon$），再从 $t_0$ 反向积分回数据。噪声掩盖掉真实图像没有的粗糙细节，采样器以逼真细节取而代之，而粗略布局得以保留。时刻 $t_0$ 控制输入忠实度与逼真度之间的平衡。这种平衡究竟能有多好？

<!--en:86d978e1-->
我们以十张类别平均图像（不像任何真实服饰的模糊剪影）作为粗略输入，每张加噪一百次至 $t_0 \in \{0.3, 0.5, 0.7, 1\}$，再在对应类别标签下用 25 步 DDIM 反向积分。我们打印到输入的逐像素平方距离（忠实度）以及 1,000 张输出的 FD（逼真度）；$t_0 = 0$ 行即输入本身。

<!--en:c3e8b8ef-->
输入本身的 FD 高达 85 至 87；随着 $t_0$ 增大，到输入的距离增大而 FD 下降。在 $t_0 = 0.3$ 处，输出比均值图清晰些但显斑驳，FD 约 30（相当于十步祖先链，远逊于任何确定性采样器）。在 $0.5$ 处，它们像带着怪异纹理的服饰（FD 11 至 12）。直到 $0.7$ 处，FD 降至约 4，才接近十步确定性采样器的水平，而此时输入仅剩轮廓与姿态。到 $t_0 = 1$ 时输入完全消失，每个输出都是该类的新样本（FD 低于 2）；由于两行共享同一批噪声图像，$0.7$ 与 $1$ 两行常常非常相像。对于类别均值这样粗糙的输入，只有当 $t_0$ 大到几乎抹去输入时才能获得逼真度。

<!--en:d8ef96b5-->
### 图像修复

<!--en:6eeabbd8-->
假设我们已知图像的一部分（例如上半部分），希望模型补全其余部分。记 $\mathbf{m}$ 为在已知像素处取 1 的掩码，$\mathbf{y}$ 为其像素值。在每个噪声水平，我们都知道 $\mathbf{x}_s$ 中已知像素应有的样子：$\alpha_s \mathbf{y}$ 加上尺度为 $\sigma_s$ 的噪声。替换修复（replacement inpainting）:cite:`song2021score,Lugmayr.Danelljan.Romero.ea.2022` 因此照常执行每一步采样，再在新水平上用 $\mathbf{y}$ 的一份新加噪副本覆写已知像素：

<!--en:cfa8c511-->
替换只是一种近似。每步把所有像素都当作自由变量移动，再把已知像素覆写为完全不顾先前移动轨迹的噪声。未知像素只能通过网络下一次观察加噪图像来获知已知区域，因此采样器并未严格从给定已知像素的条件分布抽样。`inpaint` 每次推进单步采样，为每步覆写留出空档。

<!--en:15bf8d07-->
我们保留八张测试图像的上半部分，并在各自类别标签下用不同噪声为每张图像生成三种补全。各行依次展示已知上半部、三种补全结果与原图。

<!--en:a08b45c5-->
大多数补全都能将已知上半部延续为该类的合理服饰，且同一图像的三种补全各具差异。近似误差在接缝处显露无遗：多幅补全（衬衫尤为明显）的下半部呈现出与上半部不同的纹理或明暗（练习 :exref:`ex_samplers-repaint` 度量并修复了这一问题）。

<!--en:89226247-->
本节所有采样器积分的都是同一个训练好的向量场，区别仅在积分方式。向量场本身我们一直当作既定前提：它来自我们在选定目标上优化的无权重平方误差。下一节将追问为何这一损失合适，以及目标、路径与权重的选择究竟会改变什么。

<!--en:30ac03ff-->
## 小结

<!--en:6469307d-->
由于训练仅依赖每个时刻 $t$ 处 $\mathbf{x}_t$ 的边缘分布，单个训练好的网络即可支撑由随机强度 $\eta \ge 0$ 参数化的整个 DDIM 采样器家族。在 $\eta = 0$ 处，DDIM 是确定性的，与重缩放坐标 $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha_t, \sigma_t/\alpha_t)$ 下概率流 ODE $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ 的 Euler 法完全重合。在本节 Fashion-MNIST 模型上，确定性 ODE 求解器在中低预算下持续优于随机采样器（$\eta = 1$ 与祖先链）：线性网格上的二阶 Heun 法约 20 次求值即达模型 FD 平台，而每步仅需一次求值的二阶 Adams–Bashforth 多步求解器在 50 次求值内触及引导平台。反向运行确定性 ODE（`ddim_invert`）可将任意图像映射为潜在噪声编码，从而无需重新训练即支持球面潜在空间插值、部分加噪图像编辑与替换图像修复。

<!--en:2294243a-->
## 练习

<!--en:9856a47d-->
1. **前向步与马尔可夫成员**。● 给定 $\mathbf{x}_0$，用同一个 $\boldsymbol\epsilon$ 抽取 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，并按 :eqref:`eq_diffusion-ddim-family` 抽取 $\mathbf{x}_s$。
    1. 通过对联合高斯分布求条件分布，计算给定 $\mathbf{x}_s$ 与 $\mathbf{x}_0$ 时 $\mathbf{x}_t$ 的均值与协方差。
    1. 证明除非 $\tilde\sigma$ 取 $\eta = 1$ 处的值，否则该均值依赖 $\mathbf{x}_0$；而取该值时条件分布恰好化为 :numref:`sec_diffusion-gaussian-paths` 加噪链的前向步 $\mathbf{x}_t = (\alpha_t / \alpha_s) \mathbf{x}_s + \sqrt{\sigma_t^2 - (\alpha_t / \alpha_s)^2 \sigma_s^2}\, \boldsymbol\nu$，从而说明该链是家族中唯一前向过程为马尔可夫的成员。
    1. 证明每步取 $\tilde\sigma = 0$ 时，前向过程为所有时刻共享同一个 $\boldsymbol\epsilon$ 的 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$。为何回归目标无法区分这些前向过程？
   :exlabel:`ex_samplers-forward-step`

<!--en:3dd5c07c-->
1. **高斯数据**。设一维数据服从 $\mathcal{N}(0, v)$。
    1. 在坐标 $(\bar x, \bar\sigma)$ 中，证明精确噪声估计为 $\hat\epsilon = \bar\sigma \bar x / (v + \bar\sigma^2)$，从 $\bar\sigma$ 到 $\bar\sigma'$ 的一步确定性步长将 $\bar x$ 乘以 $(v + \bar\sigma \bar\sigma') / (v + \bar\sigma^2)$，而精确概率流将其乘以 $\sqrt{(v + \bar\sigma'^2) / (v + \bar\sigma^2)}$。
    1. 证明单步因子永不超过精确因子，且仅在 $\bar\sigma' = \bar\sigma$ 时取等。这对于任意网格上高斯数据的确定性样本方差意味着什么？
    1. 现取家族 :eqref:`eq_diffusion-ddim-step` 中任意 $0 \leq \eta \leq 1$ 的成员并假设估计精确。将从 $x_t \sim \mathcal{N}(0, \alpha_t^2 v + \sigma_t^2)$ 迈一步后 $x_s$ 的方差写成 $c = \sqrt{\sigma_s^2 - \tilde\sigma^2}$ 的函数，并用 Cauchy–Schwarz 不等式证明它始终低于精确值 $\alpha_s^2 v + \sigma_s^2$ 且随 $\eta$ 增大而下降。这解释了本节打印的哪几组散布度？
    1. 取 $v = 0.25$（`mix` 单个模式每坐标的方差）。计算从 $x_1 \sim \mathcal{N}(0, 1)$ 出发在 200、50、20、10 与 5 步保方差网格上确定性样本的标准差 $s$。将二维点云的散布度 $2s^2$ 与真实数据的 $0.5$ 以及本节打印的散布度作对比。单个高斯模式预测的收缩量与混合分布相比是相等、更多还是更少？
   :exlabel:`ex_samplers-gaussian-data`

<!--en:934801a8-->
1. [extended] **对数信噪比中的二阶采样器**。●● DPM-Solver-2 :cite:`Lu.Zhou.Bao.ea.2022` 用两次求值完成从 $\bar\sigma$ 到 $\bar\sigma'$ 的一步更新，第二次求值位于 $\log \bar\sigma$ 的中点 $\bar\sigma_m = \sqrt{\bar\sigma \bar\sigma'}$：$\bar{\mathbf{x}}_m = \bar{\mathbf{x}} + (\bar\sigma_m - \bar\sigma)\, \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$，随后 $\bar{\mathbf{x}}' = \bar{\mathbf{x}} + (\bar\sigma' - \bar\sigma)\, \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_m, \bar\sigma_m)$。
    1. 令 $h = \log(\bar\sigma / \bar\sigma')$。将步内 $\bar{\mathbf{x}}$ 的精确变化写成沿轨迹对 $\hat{\boldsymbol\epsilon}$ 的积分，并证明该更新的局部误差为 $O(\bar\sigma h^3)$ 而 Euler 步为 $O(\bar\sigma h^2)$。假设 $\hat{\boldsymbol\epsilon}$ 沿轨迹是 $\log \bar\sigma$ 的光滑函数，且关于 $\mathbf{x} = \bar{\mathbf{x}} / \sqrt{1 + \bar\sigma^2}$ 满足 Lipschitz 条件（从而在大 $\bar\sigma$ 处关于 $\bar{\mathbf{x}}$ 的 Lipschitz 常数为 $1/\bar\sigma$ 量级）。
    1. 按接口 `pred(x, alpha, sigma)` 实现该更新（取 $\alpha = 1 / \sqrt{1 + \bar\sigma^2}$ 与 $\sigma = \bar\sigma \alpha$），到达 $\bar\sigma = 0$ 的最后一步用 Euler 法。在约 11、21 与 51 次求值处将其与 `ode_sample`、`heun_sample` 及 `multistep_sample` 对比：在混合分布上用 `pred_exact` 度量到千步参照的距离，在图像上度量 FD。
    1. 在 80 与 0.002 之间按 $\log \bar\sigma$ 均匀排布水平重复上述实验。在每个预算下，哪种方法与网格的组合最佳？
   :exlabel:`ex_samplers-dpm-solver`

<!--en:512c2a12-->
1. **最优逆向方差**。● 从 $t$ 到 $s$ 的一步随机更新移动到后验均值 $\alpha_s \hat{\mathbf{x}}_0 + \sigma_s \kappa \hat{\boldsymbol\epsilon}$，并加入每坐标方差为 $v$ 的高斯噪声。:citet:`ho2020denoising` 尝试了前向步方差与后验方差；:citet:`Bao.Li.Zhu.ea.2022` 求出了适用于任意数据的最优 $v$。假设估计精确，并记 $\bar e_t = \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 / d$ 为 $d$ 维空间中时刻 $t$ 精确噪声估计的每坐标误差。
    1. :numref:`sec_diffusion-integration` 的练习 :exref:`ex_gaussian-paths-gaussian-reversal`a 表明，真实逆向转移 $q(\mathbf{x}_s \mid \mathbf{x}_t)$ 的协方差为 $\tau^2 \mathbf{I} + c^2 \textrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)$，其中 $c$ 是 $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 均值中 $\mathbf{x}_0$ 的系数。将该均值写作 $\alpha_s \mathbf{x}_0 + \sigma_s \kappa \boldsymbol\epsilon$（其中 $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t \mathbf{x}_0)/\sigma_t$），由此得出 $\tau^2 = \tilde\sigma^2$（后验方差）与 $c = k = \alpha_s - \sigma_s \kappa\, \alpha_t / \sigma_t$。真实逆向转移的均值是什么？
    1. 证明最小化从 $q(\mathbf{x}_s \mid \mathbf{x}_t)$ 到该高斯步期望 KL 散度的 $v$ 为 $v^\star = \tilde\sigma^2 + k^2 \bar\sigma_t^2 \bar e_t$，且 $\bar e_t = 1 - \sigma_t^2\, \mathbb{E}\|\nabla \log p_t(\mathbf{x}_t)\|^2 / d$，从而 $v^\star$ 仅由分数决定。
    1. 证明当数据为单点时 $v^\star$ 等于后验方差，当数据为保方差路径上的标准高斯时它等于前向步方差。
    1. （选做，代码。）在 50 步保方差网格上用 `pred_exact` 估计混合分布的 $\bar e_t$，并比较采用三种方差的随机步在 20,000 个样本上的散布度。
   :exlabel:`ex_samplers-optimal-variance`

<!--en:cbf31aa2-->
1. [code] **带协调的图像修复**。● `inpaint` 的补全结果可能在边界处与已知半幅不衔接。
    1. 度量接缝：计算补全图像第 13 行与第 14 行的平均绝对差，并与真实测试图像的同一数值作对比。
    1. RePaint :cite:`Lugmayr.Danelljan.Romero.ea.2022` 让上下两半充分交换信息：每执行完一步从 $t$ 到 $s$ 的更新后，用前向步重新加噪回 $t$ 并重复该步，每个水平重复 $r$ 次。在 50 个水平上实现 $r \in \{1, 5, 10\}$ 并重新度量接缝。每次重复带来多少额外开销？
    1. 对每个 $r$ 为同一张测试图像生成五种补全。它们的多样性如何？
   :exlabel:`ex_samplers-repaint`

<!--en:ec7506f3-->
1. [code] **跨类别编辑**。使用本节的类别条件模型，并以 `d2l.make_pred(d2l.cfg(ema, c, gamma), lin, 'velocity')` 引导，其中 `c` 保存每张图像的标签。
    1. 将 100 张长裤测试图像加噪至 $t_0 \in \{0.3, 0.5, 0.7, 0.9\}$，并在 $\gamma = 1$ 与 $\gamma = 2$ 下朝连衣裙标签用 25 步 DDIM 反向积分。参照编辑代码单元，报告 `cnn` 判为连衣裙的输出比例以及到输入的逐像素平方距离。
    1. 从纯噪声出发，先以长裤标签与 $\gamma = 1$ 从 $t = 1$ 采样至 $t^*$，再以连衣裙标签与（a）中的两个引导强度采至 $t = 0$（`ddim_sample` 接受 `t_start` 与 `t_end`），其中 $t^* \in \{0.3, 0.5, 0.7, 0.9\}$。将判为连衣裙的比例随 $t^*$ 的曲线与（a）中随 $t_0$ 的曲线并列绘出，并与 :numref:`sec_diffusion-integration` 练习 :exref:`ex_gaussian-paths-commitment-time` 中混合分布的定型时间对比。
    1. 证明在精确网络下，相同 $\gamma$ 与 $t_0 = t^*$ 处的两个实验产出同分布的输出。两条曲线之间残留了哪些差异，它们从何而来？

    *（a）改编自 Berkeley CS180/280A [Project 5A](https://cal-cs180.github.io/fa25/hw/proj5/parta.html)（2025 秋）第 1.7.3 节*。
   :exlabel:`ex_samplers-class-edit`

<!--en:98daaf49-->
[讨论](https://d2l.discourse.group/t/36890)

<!--en:98ceeff4-->
快速扩散采样器、反演与编辑<br>**DDIM 家族（η） · Heun 与多步 ODE 求解器 · 步长网格配置 · ODE 反演与球面插值 · 部分加噪编辑 · 图像修复**

<!--en:83d68880-->
::: {.slide title="为何单个训练好的网络能支撑多种采样器"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:ee74887b-->
- **训练仅依赖单时刻边缘分布 $p_t(\mathbf{x}_t)$**：回归损失从不依赖两个噪声水平 $s < t$ 之间的联合转移 $q(\mathbf{x}_s, \mathbf{x}_t \mid \mathbf{x}_0)$。

<!--en:4a488913-->
- **非马尔可夫逆向家族（Song、Meng 与 Ermon，2020）**：任意保持边缘分布 $\mathcal{N}(\alpha_s\mathbf{x}_0, \sigma_s^2\mathbf{I})$ 的 $t \to s$ 转移都与训练好的预测器 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 相容。

<!--en:bd3829ad-->
- **快速采样的三大杠杆**：随机性 $\eta$、高阶 ODE 求解器（Heun / 多步法）以及步长网格配置（$\bar\sigma_i$）。

<!--en:927163f2-->
::: {.slide title="DDIM 家族：拆分噪声预算"}

<!--en:b72e0277-->
[保边缘逆向步]{.kicker}

<!--en:b973674d-->
- **对所有 $\tilde\sigma \in [0, \sigma_s]$ 保持边缘分布**：给定 $\mathbf{x}_0$ 时，正交的保留噪声项与新鲜噪声项方差之和为 $(\sigma_s^2 - \tilde\sigma^2) + \tilde\sigma^2 = \sigma_s^2$。

<!--en:d9e6501c-->
- **DDIM 随机性参数 $\eta \ge 0$**：借助 $\kappa = \bar\sigma_s/\bar\sigma_t < 1$ 相对前向后验标准差缩放 $\tilde\sigma$。

<!--en:e231c8f4-->
::: {.slide title="对比 DDIM（η = 0, 1）与祖先链"}

<!--en:7b41db4e-->
[确定性 ODE 对比随机链]{.kicker}

<!--en:0891a3fa-->
取 $\eta = 0$、$\eta = 1$ 或使用 Ho 等人的祖先方差，由完全相同的网络预测 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 定义出三种截然不同的逆向过程：

<!--en:23630098-->
- **$\eta = 0$（确定性 DDIM = Euler ODE）**：$\tilde\sigma = 0$，于是 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$，即 $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}$——$d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ 的精确 Euler 步。

<!--en:90054787-->
- **$\eta = 1$（后验方差 DDIM）**：$\tilde\sigma^2 = \sigma_s^2(1 - \kappa^2)$ 为 $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 的精确条件方差（单点数据时精确）。

<!--en:e45ea57b-->
- **祖先链**：采用更大的前向步方差 $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$（VP 路径上 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 数据时精确）。

<!--en:06b4d705-->
::: {.slide title="二维混合分布上的一阶步长误差" layout="tight"}

<!--en:b3f03045-->
[跨步数预算的精确预测器]{.kicker}

<!--en:3d5ba352-->
用精确混合预测器 `pred_exact` 从 $20{,}000$ 个起点在 $N \in \{5, 10, 20, 50, 200, 1000\}$ 步上运行 DDIM（$\eta = 0, 1$）与祖先链，隔离纯离散化误差：

<!--en:a7467eb7-->
- **$O(1/N)$ 一阶收敛**：$\eta = 0$ 样本到千步轨迹的平均 $L_2$ 距离随 $N$ 翻倍而减半（$5$ 步时 $0.40$ $\to$ $10$ 步时 $0.21$ $\to$ $50$ 步时 $0.04$）。

<!--en:e13a16b0-->
- **粗步长下的系统性模式收缩**：在 $N = 10$ 步处，确定性 DDIM（$\eta = 0$）将类内散布收缩至 **$0.38$**（真实数据为 $0.48$），因为在整步内固定 $\hat{\boldsymbol\epsilon}$ 会过度去噪。

<!--en:a93e9303-->
::: {.slide title="二维混合分布上的一阶步长误差（续）" layout="tight"}

<!--en:b3f03045-2-->
[跨步数预算的精确预测器]{.kicker}

<!--en:f0d504a6-->
- **为何 $\eta = 1$ 收缩更甚（$0.32$）**：用正交新鲜噪声 $\boldsymbol\xi$ 替换相关的保留噪声 $\hat{\boldsymbol\epsilon}$ 消除了与 $\hat{\mathbf{x}}_0$ 的正交叉项，而祖先链则将散布过度撑大至 **$0.52$**。

<!--en:03f24b62-->
::: {.slide title="二阶积分：Heun 预测–校正法"}

<!--en:b7783c2c-->
[将离散化误差从 O(h) 降至 O(h²)]{.kicker}

<!--en:540d9aaa-->
- **梯形斜率平均**：先迈一步 Euler 试探步到 $\bar{\mathbf{x}}'$，再平均起点与终点斜率（$2$ NFE/步），将局部误差从 $O(\Delta^2)$ 降至 $O(\Delta^3)$。

<!--en:c81a22c5-->
- **$\mathcal{N}(\mathbf{0}, \mathbf{I})$ 上的定量检验（$\bar\sigma: 1 \to 0.5$）**：精确因子 $0.7906$；Euler 给出 $0.7500$（误差 $-0.0406$），而 Heun 给出 $0.8000$（误差 $+0.0094$，缩小 $4.3\times$）。

<!--en:df160eb3-->
::: {.slide title="指数积分器与多步求解器"}

<!--en:9d90d635-->
[每步单次求值实现二阶精度]{.kicker}

<!--en:f3b32664-->
- **指数积分器坐标（$\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$）**：解析积分线性漂移，留下纯由神经网络驱动的 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$。

<!--en:fa9977c7-->
- **二阶 Adams–Bashforth（`multistep_sample` / DPM-Solver++）**：复用上一步 $\Delta'$ 缓存的斜率 $\hat{\boldsymbol\epsilon}'$ 线性外推至中点，仅需**每步 1 NFE**。

<!--en:7d1a2af9-->
::: {.slide title="步长网格配置：线性、VP 与 EDM 网格对比"}

<!--en:e636bdeb-->
[求解器应把求值次数花在哪里？]{.kicker}

<!--en:d014ea05-->
Karras 等（2022）将**采样步长网格** $\{\bar\sigma_0, \ldots, \bar\sigma_N\}$ 与训练调度解耦，提出按 $\bar\sigma^{1/\rho}$ 均匀排布的多项式 **EDM 网格**（$\bar\sigma_{\max} = 80, \bar\sigma_{\min} = 0.002, \rho = 7$）：

<!--en:221b167d-->
- **$\bar\sigma = \sigma/\alpha$ 分配对比**：在 10 步预算下，VP 与 EDM 网格把 $4$ 步耗在极高噪声区（$\bar\sigma > 4$，图像近乎纯高斯噪声且轨迹笔直），而线性网格一步跨过 $\infty \to 9 \to 4$，将 **$10$ 步中的 $7$ 步配置在关键结构成型带 $\bar\sigma \in [0.11, 4.0]$**。

<!--en:479480f9-->
::: {.slide title="服饰图像上确定性与随机采样器对比"}

<!--en:f61326be-->
[跨步数的实证基准]{.kicker}

<!--en:3a9c6776-->
在训练好的类别条件 Fashion-MNIST U-Net 上，在三组配对噪声抽样上评估 1,000 样本 FD（均值 $\pm$ 半极差；真实对真实下限约 $0.9$，半极差 $0.15$–$0.2$）：

<!--en:de1648c2-->
- **确定性 DDIM（$\eta = 0$）在 $\le 200$ 步的所有预算下全面领先**：在 $10$–$200$ 步内 FD 比 $\eta = 1$ 低三分之一到近一半，且 $50$ 步（$\approx 1.7$–$1.8$）即逼近 $1{,}000$ 步平台（$\approx 1.3$）。

<!--en:9ec3b90f-->
- **为何祖先链在 $\le 100$ 步失效**：其前向步方差 $\sigma_t^2(1 - \kappa^2)$ 在粗网格上对图像注入了过多噪声，在 $50$ 步处得分 $\mathrm{FD} \approx 8$–$11$（差于约 $5.4$ 的 10 步 DDIM），直至 $1{,}000$ 步才追平 $\eta = 0$。

<!--en:b62e53aa-->
::: {.slide title="等求值次数下求解器阶数对比步长网格"}

<!--en:46fccc65-->
[基准评测 Euler、Heun 与多步求解器]{.kicker}

<!--en:6c65ad2f-->
在三条网格上按相等的**网络函数求值次数**（NFE）比较 Euler、Heun（$2$ NFE/步）与二阶 Adams–Bashforth 多步法（$1$ NFE/步），可见网格排布与求解器阶数强烈耦合：

<!--en:287de2eb-->
::: {.slide title="FD 收敛曲线对比网络求值次数"}

<!--en:fbaeacd5-->
[触及模型的渐近平台]{.kicker}

<!--en:cd0329d5-->
在对数–对数坐标上绘出 FD 随总网络求值次数的变化，直观展示各求解器触及模型渐近质量上限（$\mathrm{FD} \approx 1.15$–$1.30$）的速度：

<!--en:0e455f05-->
- **二阶 Heun 仅需 20 次求值**：在线性网格上，Heun 仅用 $20$ 次求值（$11$ 步）即达 $\mathrm{FD} \approx 1.2$–$1.3$，以 **$1/50\text{th}$ 的算力**匹敌 $1{,}000$ 步祖先链。

<!--en:0f6bc60d-->
- **多步法需 50 次，Euler 需 50 至 100 次**：在线性网格上，多步求解器在 $50$ 次求值时抵达 $\approx 1.2$–$1.3$，而 Euler 此时仍在 $\approx 1.4$–$1.5$。

<!--en:c9a3263b-->
- **为何 EDM 网格在此处 $10$–$20$ NFE 落后**：把 $40\%$ 的步数耗在 $\bar\sigma > 4$ 挤压了 $28 \times 28$ 服饰成型的中间区间。

<!--en:b6849935-->
::: {.slide title="引导（γ = 1, 2）下的轨迹误差对比 FD"}

<!--en:a684a361-->
[对照 200-NFE 参照比较各求解器]{.kicker}

<!--en:d5c4a253-->
更低的 FD 是否总意味着更小的单图 ODE 积分误差？在 $\gamma = 1$（无引导条件场）与 $\gamma = 2$（CFG）下同时测量 FD 与相对 200-NFE Heun 参照的逐像素 RMS 距离：

<!--en:f9e1a285-->
- **分布 FD 对比逐点轨迹精度**：在 $10$ NFE（$\gamma = 1$）处，Heun 的逐点 RMS 误差*大于* Euler（$0.12$–$0.13$ 对比约 $0.1$），FD 却**只有一半**（约 $1.6$ 对比约 $3.2$）：Euler 把图像拉向均值而变模糊，Heun 则画出锐利服饰但略微偏离精确轨迹。

<!--en:66920238-->
- **引导下（$\gamma = 2$）多步法胜出**：外推 $(1-\gamma)\mathbf{u}_\varnothing + \gamma\mathbf{u}_c$ 令 ODE 变刚性；二阶多步法既取得最低 RMS 轨迹误差，又在 $50$ 次求值内触及 $\gamma = 2$ 的 FD 平台。

<!--en:fead584f-->
::: {.slide title="共享噪声下的采样器伪影可视化"}

<!--en:36b77850-->
[确定性收敛对比祖先链噪点]{.kicker}

<!--en:6b03ffdb-->
用四种采样器从完全相同的初始噪声 $\mathbf{z}$ 与类别标签生成八件服饰，让定量表格一目了然：

<!--en:4c0fab78-->
- **第 1 行（祖先链，50 步）**：超额前向步方差在背景与面料上留下明显的椒盐噪点。

<!--en:07fdb450-->
- **第 2 行（DDIM，10 步）**：抹平了精细印花与衣领边缘。

<!--en:83d39a60-->
- **第 3 与第 4 行（DDIM 50 步对比 Heun 20 NFE）**：姿态、明暗与锐利细节逐列吻合，证实二者收敛至同一确定性 ODE 映射。

<!--en:56d0473d-->
::: {.slide title="选择采样器的实用规程"}

<!--en:ddfced43-->
[如何为新模型调优采样]{.kicker}

<!--en:1e410eda-->
由于最佳步数取决于图像分辨率、训练调度与引导强度 $\gamma$，部署新模型时可遵循配对翻倍规程：

<!--en:88b1ce0e-->
1. **固定配对噪声种子与校准指标**：抽取固定验证噪声张量 $\mathbf{Z}$（$n \ge 1{,}000$），并对照同规模 $n$ 的真实对真实下限度量 FD。

<!--en:c9793c4d-->
2. **从原生训练网格上的确定性求解器起步**：在训练路径网格上使用二阶 Heun（$\gamma = 1$）或二阶多步 / DPM-Solver++(2M)（引导生成 $\gamma > 1$）。

<!--en:d0b27102-->
3. **成倍增加 NFE 直至 FD 变动小于运行间波动**：一旦求值次数翻倍（$10 \to 20 \to 50 \to 100$）对 FD 的改动小于多种子波动范围，离散化误差便可忽略——剩余与真实下限的差距属于模型容量或训练误差。

<!--en:3b9842a6-->
::: {.slide title="确定性 ODE 反演：图像到潜在编码"}

<!--en:95218bad-->
[正向运行概率流 ODE]{.kicker}

<!--en:2b3bfc29-->
由于概率流 ODE 确定且可逆，从 $t = 0$ 向上至 $1$ 运行 Euler 步（`ddim_invert`）即可将任意真实图像 $\mathbf{x}_0$ 编码为潜在噪声编码 $\mathbf{z} = \mathbf{x}_1$：

<!--en:35d96e43-->
::: {.slide title="剖析往返反演误差与编码范数"}

<!--en:27f9d156-->
[为何反演编码比 N(0, I) 更窄]{.kicker}

<!--en:b6a4250b-->
- **局部斜率失配**：前向 Euler（$t \to t'$）在低端 $t$ 评估 $\hat{\boldsymbol\epsilon}$，而逆向 Euler（$t' \to t$）在高端 $t'$ 评估 $\hat{\boldsymbol\epsilon}$。

<!--en:b4cb1a1f-->
- **离散化误差而非场粗糙度**：随着步数从 $10 \to 50 \to 200$ 增长，U-Net 与精确二维真值先知的往返 MSE 均骤降超 $100\times$（$\approx 0.035 \to \approx 0.003 \to 0.0002$）。

<!--en:54f5ad84-->
- **编码范数收缩（`std` $\approx 0.7$–$0.85 < 1$）**：前向 Euler 在弯曲路径上对方差放大不足。

<!--en:05f31c43-->
::: {.slide title="潜在空间球面插值（Slerp）"}

<!--en:919a23ac-->
[在两张真实图像之间平滑过渡]{.kicker}

<!--en:c3acfe97-->
为何不能在两个反演噪声编码 $\mathbf{z}_0, \mathbf{z}_1 \in \mathbb{R}^{784}$ 之间直接线性插值（$(1 - u)\mathbf{z}_0 + u\mathbf{z}_1$）？

<!--en:50f414de-->
- **高维范数坍缩隐患**：$d = 784$ 维中的两个独立高斯向量几乎正交（$\omega \approx \pi/2$）、范数 $r \approx \sqrt{d}$。它们的线性中点 $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ 范数仅为 $r / \sqrt{2} \approx 0.71\,r$，完全落在去噪器训练所见的 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 球壳之外。

<!--en:583f37ca-->
- **球面线性插值（Slerp）**：沿连接 $\mathbf{z}_0$ 与 $\mathbf{z}_1$（夹角 $\cos\omega = \frac{\mathbf{z}_0^\top \mathbf{z}_1}{\|\mathbf{z}_0\|\|\mathbf{z}_1\|}$）的等半径 $r$ 大圆弧旋转：
  $$\mathbf{z}_u = \frac{\sin\big((1 - u)\omega\big)\,\mathbf{z}_0 + \sin(u\omega)\,\mathbf{z}_1}{\sin\omega}, \qquad u \in [0, 1]$$

<!--en:a65a007d-->
::: {.slide title="部分加噪编辑（SDEdit）" layout="tight"}

<!--en:817483fd-->
[以输入忠实度换取样本逼真度]{.kicker}

<!--en:b5bc8d8d-->
给定粗略手绘或模糊合成图 $\mathbf{y}$（此处为 10 张模糊类均值剪影，$\mathrm{FD} \approx 87$），**SDEdit**（Meng 等，2022）将 $\mathbf{y}$ 加噪至中间时刻 $t_0 \in (0, 1]$ 并从 $t_0$ 反向积分至 $0$：

<!--en:cc6d139e-->
- **小 $t_0 = 0.3$（高忠实度、低逼真度）**：到输入的像素 MSE 很小（$\approx 0.02$），但噪声太弱无法抹去不自然模糊（$\mathrm{FD} \approx 30$）。

<!--en:e0d7ade2-->
- **平衡点 $t_0 = 0.7$**：噪声抹去高频模糊，而 $\alpha_{0.7} = 0.3$ 保留粗略姿态与剪影，合成出锐利纹理（$\mathrm{FD} \approx 4$）。

<!--en:6a14dc9b-->
- **全噪声 $t_0 = 1.0$**：彻底忘掉 $\mathbf{y}$（$\mathrm{FD}$ 低于 $2$）。

<!--en:cf2dca5a-->
::: {.slide title="部分加噪编辑（SDEdit）（续）"}

<!--en:817483fd-2-->
[以输入忠实度换取样本逼真度]{.kicker}

<!--en:7e58945b-->
随着 $t_0$ 增大，到输入 $\mathbf{y}$ 的距离上升而 FD 下降：

<!--en:53c32f85-->
::: {.slide title="零样本替换图像修复"}

<!--en:96b81cd3-->
[以部分像素观测为条件]{.kicker}

<!--en:0a69ec22-->
给定二值掩码 $\mathbf{m} \in \{0, 1\}^{28 \times 28}$ 上的已知像素 $\mathbf{y}$（此处为图像上半部），**替换修复**（Song 等，2021）执行标准 DDIM 步，并在每个水平 $s$ 用 $\mathbf{y}$ 的新加噪副本覆写掩码区：

<!--en:45c76bff-->
- **无需重新训练**：不同初始噪声抽样自然产出多样的下半部补全。

<!--en:42d2eda1-->
- **边界接缝局限**：由于自由更新步与覆写分离，第 14 行接缝处可能出现纹理不连贯（可由 RePaint 的往返重采样步骤修复；Lugmayr 等，2022）。

<!--en:567c26bf-->
::: {.slide title="概念自测：DDIM、Heun 与 Slerp 几何"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:6b539ce5-->
自测对快速扩散求解器与确定性反演的理解：

<!--en:8ef7ae23-->
1. **$\eta = 1$ 处的噪声替换比例**：在 10 步 VP 网格上，第一步从 $\bar\sigma_t = 152$ 降至 $\bar\sigma_s = 59$。由于 $\mathrm{SNR} = 1/\bar\sigma^2$，当 $\eta = 1$ 时水平 $s$ 处有多大比例 $f = 1 - \mathrm{SNR}_t/\mathrm{SNR}_s$ 的噪声方差被新鲜噪声 $\boldsymbol\xi$ 替换？

<!--en:5ccbe724-->
2. **为何祖先采样在 50 步产生噪点**：为何 50 步祖先链产出颗粒感图像（$\mathrm{FD} \approx 8$–$11$）而 50 步 DDIM（$\eta = 0$）却很清晰（$\mathrm{FD} \approx 1.7$–$1.8$），尽管两者在 $1{,}000$ 步打平？

<!--en:7b1b1db8-->
3. **DDIM 往返反演何时精确**？在精确速度先知下，对何种数据分布 `ddim_sample(ddim_invert(x0))` 仅需 $1$ 步就精确无误？为何两编码 $\mathbf{z}_0, \mathbf{z}_1$ 间的线性插值会失效？

<!--en:557b98b6-->
**答案**：

<!--en:bf7b2738-->
1. $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s = (\bar\sigma_s / \bar\sigma_t)^2 = (59 / 152)^2 \approx 0.151$，因此有 $f = 1 - \kappa^2 \approx \mathbf{84.9\%}$ 的噪声方差被新鲜噪声替换。

<!--en:e459bb30-->
2. 祖先链注入前向步方差 $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$。在 50 步网格的低噪声区，$\sigma_t^2/\sigma_s^2 \gg 1$，在服饰几乎定型时注入过量噪声；到 $1{,}000$ 步时 $\sigma_t^2/\sigma_s^2 \approx 1$。

<!--en:b916dd2e-->
3. 当 $\hat{\boldsymbol\epsilon}$ 沿轨迹恒定（单点数据）时，1 步反演即精确。对两个范数为 $r$ 的正交编码，线性中点 $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ 范数收缩为 $r/\sqrt{2} \approx 0.71r$，落出单位高斯球壳之外。

<!--en:077f6107-->
::: {.slide title="小结：快速采样器、反演与编辑"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:2749fff8-->
| 方法 / 工具 | $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha, \sigma/\alpha)$ 中的更新式 | 阶数与每步开销 | 关键实证结果与作用 |

<!--en:3b9db009-->
| **DDIM（$\eta = 0$）** | $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}_t$ | 一阶（$O(h)$），1 NFE | 概率流 ODE 精确 Euler 步；需 $50$–$100$ NFE 达平台 |

<!--en:b2f79ceb-->
| **随机 DDIM（$\eta > 0$）** | $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\hat{\boldsymbol\epsilon} + \tilde\sigma\boldsymbol\xi$ | 一阶 SDE，1 NFE | $\eta = 1$ 用后验方差；$\le 200$ 步落后于 $\eta = 0$ |

<!--en:dd654f99-->
| **Heun 法** | 起点与试探点斜率平均 | 二阶（$O(h^2)$），2 NFE | 线性网格上仅 **$20$ NFE** 即达渐近 FD 平台 |

<!--en:ab614edd-->
| **多步法（AB2 / DPM++）** | $\bar{\mathbf{x}}_t + \Delta\big(\hat{\boldsymbol\epsilon}_t + \frac{\Delta}{2\Delta'}(\hat{\boldsymbol\epsilon}_t - \hat{\boldsymbol\epsilon}')\big)$ | 二阶（$O(h^2)$），1 NFE | 复用上步斜率；CFG（$\gamma = 2$）下最优求解器 |

<!--en:8689de0c-->
| **DDIM 反演与 Slerp** | 正向 Euler $t: 0 \to 1$；大圆弧插值 | $O(h)$ 往返误差 | 将真实图像编码为噪声码 $\mathbf{z}$ 并保持 $\|\mathbf{z}\|$ |

<!--en:4258547b-->
| **SDEdit 与图像修复** | 从 $t_0 \in (0, 1)$ 启动或覆写掩码 $\mathbf{m}$ | 零样本（无需重训） | $t_0$ 权衡忠实度与逼真度；掩码覆写补全缺失区 |
