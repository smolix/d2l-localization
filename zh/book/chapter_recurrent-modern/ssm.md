<!--en:e79c11de-->
# 状态空间模型

<!--en:2ee9485f-->
一段记忆应当持续多久？句子的主语只管几个词，段落的主题管几百个词，小说里的人物身份则贯穿整本书。原则上，:numref:`sec_linear-recurrence` 中的 minGRU 可以学会其中任何一种时间尺度，但它的门起始于 $\sigma(0) = 1/2$ 附近（半衰期仅一步）。要把一个符号保持 1,000 步需要接近 $0.999$ 的衰减（半衰期 693 步），而穿过初始衰减 $1/2$ 反向传播 1,000 步的梯度会缩减 $2^{-1000}$ 倍，在单精度下直接下溢为零。均匀门初始化也无法从一开始就为各通道配备多样的多时间尺度库。

<!--en:74f4035f-->
连续时间动力系统为多时间尺度衰减提供了自然的参数化。*状态空间模型*（SSM）将每个通道的记忆视作一组具有不同衰减率的连续时间线性微分方程，并以离散步长 $\Delta$ 采样。对系统离散化得到一个线性循环，其每步衰减由状态速率与通道步长之积决定——使我们得以在训练开始前初始化宽广的半衰期谱、一次性赋予每个通道 $N$ 种时间尺度，并将时不变动力学通过 FFT 作为因果卷积并行求值。下面我们推导精确的零阶保持离散化，实现 :citet:`Gu.Gupta.Goel.Re.2022` 的对角 S4D 层，并在 1,000 步延迟回忆上检验多时间尺度初始化是否为长程记忆的关键。

<!--en:3e48283b-->
## 从连续时间到循环

<!--en:527c09ea-->
### 连续时间动力学

<!--en:e642048b-->
从一个在输入信号 $x(t)$ 驱动下以速率 $\lambda$ 衰减的标量状态 $h(t)$ 开始：

<!--en:6c79490d-->
当 $x(t) = 0$ 时，解为 $h(t) = e^{\lambda t} h(0)$。稳定性要求 $\lambda < 0$，使 $h(t)$ 按指数衰减（$\lambda = -1$ 时，经过一单位连续时间剩余比例 $e^{-1} \approx 0.37$），而 $\lambda > 0$ 则无界增长。关键在于，$\lambda$ 是*单位时间*的衰减率，而非每词元步的衰减率。

<!--en:99e10c8a-->
*状态空间模型*（SSM）将 :eqref:`eq_ssm_scalar` 推广到由标量输入 $x(t)$ 驱动并投影为标量输出 $y(t)$ 的 $N$ 维状态向量 $\mathbf{h}(t) \in \mathbb{R}^N$：

<!--en:f3fe1487-->
其中 $\mathbf{B} \in \mathbb{R}^N$ 将输入投影进状态，*状态矩阵* $\mathbf{A} \in \mathbb{R}^{N \times N}$ 演化状态，$\mathbf{C} \in \mathbb{R}^{1 \times N}$ 读出状态，$D \in \mathbb{R}$ 为直接跳跃连接。

<!--en:2ff4dddd-->
我们限制 $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$ 为对角矩阵，从而将 :eqref:`eq_ssm_cont` 化简为 $N$ 个各自以速率 $\lambda_1, \ldots, \lambda_N$ 演化并由 $\mathbf{C}$ 线性组合的独立 :eqref:`eq_ssm_scalar` 副本。稠密 $\mathbf{A}$ 每步耗费 $O(N^2)$、每次结合扫描合并耗费 $O(N^3)$，而对角 $\mathbf{A}$ 仅需 $O(N)$ 次标量运算。在复数域上几乎每个矩阵都可对角化，且 $\mathbf{B}, \mathbf{C}$ 可吸收特征向量基变换，因此对角结构几乎不损失表达力 :cite:`Gu.Gupta.Goel.Re.2022`。采用*实*速率 $\lambda_n < 0$ 舍弃了振荡模态（$\lambda = -\alpha + i\omega$，见练习），以换取纯实数算术。

<!--en:53018e88-->
SSM 层通过对 $d$ 维输入序列的每个坐标（*通道*）独立运行一个这样的 $N$ 状态系统，得到总共 $d \times N$ 个数的层状态——比宽度为 $d$ 的 minGRU 大 $N$ 倍。

<!--en:4dd71554-->
### 离散化

<!--en:964492d5-->
为了将 :eqref:`eq_ssm_cont` 应用于离散词元序列，我们以步长 $\Delta$ 采样系统，使第 $t$ 步对应连续时间 $t\Delta$。假设输入在区间 $((t-1)\Delta, t\Delta]$ 上恒定为 $x_t$（*零阶保持*，即 ZOH 假设），便可对 :eqref:`eq_ssm_scalar` 精确积分。因为 $\frac{\textrm{d}}{\textrm{d}t}(h + x_t/\lambda) = \lambda(h + x_t/\lambda)$，平移后的状态 $h + x_t/\lambda$ 在一步内衰减 $e^{\Delta\lambda}$ 倍：$h_t + x_t/\lambda = e^{\Delta\lambda}(h_{t-1} + x_t/\lambda)$。整理即得精确的离散线性循环：

<!--en:7e0658bd-->
当 $\lambda = -1$ 时，$\bar{b} = 1 - \bar{a}$，于是 :eqref:`eq_zoh` 成为凸组合 $h_t = \bar{a}\, h_{t-1} + (1 - \bar{a})\, x_t$，与极简 GRU 更新（:numref:`subsec_mingru`）完全一致，其中 $\bar{a} = e^{-\Delta}$ 充当更新门。步长 $\Delta$ 直接控制记忆长度：在 $\lambda = -1$ 下，$\Delta = 0.01$ 给出 $\bar{a} = 0.990$（半衰期 69 步），$\Delta = 0.1$ 给出 $\bar{a} = 0.905$（半衰期 7 步），$\Delta = 1$ 给出 $\bar{a} = 0.37$。

<!--en:3b561892-->
将 $\lambda = -e^\theta < 0$ 且 $\Delta > 0$ 参数化即可保证 $\bar{a} = e^{\Delta\lambda} \in (0, 1)$，与 sigmoid 门一样。新意在于半衰期 $\ln 2 / (\Delta|\lambda|)$ 的因式分解结构（:numref:`fig_ssm_discretization`）：$N$ 个速率 $\lambda_1, \ldots, \lambda_N$ 将同一通道的各个状态铺展到不同相对时间尺度上，而单个通道步长 $\Delta$ 则统一拉伸或压缩全部 $N$ 个时间尺度。

<!--en:ef08f5bb-->
![零阶保持将实速率 $\lambda < 0$ 转为每步衰减 $\bar{a} = e^{-\Delta|\lambda|}$，仅取决于乘积 $\Delta|\lambda|$。标签给出以步为单位的半衰期 $\ln 2 / (\Delta|\lambda|)$。阴影带为 S4D 初始化覆盖的范围，其中 $\Delta$ 介于 0.001 与 0.1 之间，$|\lambda|$ 介于 1 与 16 之间。](../img/mdl-modernrnn-discretization.svg)

<!--en:a8e4daf6-->
对对角矩阵 $\mathbf{A}$，ZOH 逐元素生效：$\bar{a}_n = e^{\Delta \lambda_n}$ 且 $\bar{b}_n = (e^{\Delta \lambda_n} - 1) b_n / \lambda_n$（通过 `expm1` 计算以避免 $\Delta\lambda_n$ 很小时的灾难性相消；稠密矩阵指数 $\bar{\mathbf{A}} = e^{\Delta\mathbf{A}}$ 见 :numref:`subsec_mdl-ode-driven-linear`）。

<!--en:775ff312-->
实值 S4D 将速率初始化为 $\lambda_n = -n$（$n = 1, \ldots, N$，即 HiPPO 勒让德投影矩阵的对角元 :cite:`Gu.Dao.Ermon.ea.2020`），并从 $[0.001, 0.1]$ 对数均匀抽取每个通道的步长 $\Delta$。取 $N = 16$ 时，初始半衰期从不足半步（$\Delta = 0.1, \lambda = -16$）跨越至 693 步（$\Delta = 0.001, \lambda = -1$），在走第一步梯度更新之前就覆盖了 :numref:`fig_ssm_discretization` 的阴影带。

<!--en:cce5006f-->
### 卷积形式

<!--en:b85c3a7c-->
当 $\bar{a}_n$、$\bar{b}_n$ 与 $\mathbf{C}$ 不随词元位置 $t$ 变化时，系统为*线性时不变*（LTI）。从 $\mathbf{h}_0 = \mathbf{0}$ 展开 :eqref:`eq_zoh` 可见，状态 $n$ 累积 $\sum_{k \ge 0} \bar{a}_n^k \bar{b}_n x_{t-k}$，而读出 $\mathbf{C}$ 将这 $N$ 个状态求和为单次*因果卷积*：

<!--en:119e6caa-->
每个通道的冲激响应 $\mathbf{K} = (K_0, K_1, \ldots)$ 都是 $N$ 个衰减指数的线性组合。因此时不变 SSM 具备三种等价视角（:numref:`fig_ssm_views`）：

<!--en:bed05dd0-->
1. **连续时间常微分方程**，参数指定速率与步长；

<!--en:1fc07a07-->
2. **离散循环**，用于自回归生成，每词元 $O(1)$ 时间与状态；

<!--en:51f52739-->
3. **因果卷积**，通过快速傅里叶变换（FFT）以 $O(T \log T)$ 工作量跨全部 $T$ 个训练位置并行求值。S4 :cite:`Gu.Goel.Re.2022` 正是凭借这一卷积视角攻克了 16,384 步的 Path-X 基准。注意卷积视角要求动力学时不变，而 :numref:`sec_linear-recurrence` 的并行扫描即便在衰减随词元变化时依然适用。

<!--en:615bdadf-->
![同一个状态空间模型的三种形式。左：连续时间状态响应输入脉冲。中：离散化系统为线性循环，每词元一步。右：展开后同一系统为因果卷积，其卷积核即对单个脉冲的响应。](../img/mdl-modernrnn-ssm-views.svg)

<!--en:fce48777-->
### 时间尺度与学得的卷积核

<!--en:f87a2adf-->
多状态对角 SSM 相比把 minGRU 初始门偏置设成匹配 S4D 衰减，究竟多出了什么？首先，每通道的单个步长 $\Delta$ 能统一缩放全部 $N$ 个时间尺度，:numref:`sec_mamba` 将让它依赖输入。其次，通过读出 $\mathbf{C}$ 组合 $N$ 个状态使每个通道能塑造出由 $N$ 个指数之和构成的卷积核 $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$，而非单一单调衰减。

<!--en:cb864c26-->
$N$ 个实指数能多接近地逼近非单调延迟核？假设某通道需要读取 20 步之前的输入：要么是尖锐脉冲（$K_{20} = 1$，其余为零），要么是滞后 20 附近的平滑高斯峰。单状态（$N = 1$）总是在滞后 $0$ 处取峰值。下面我们在 S4D 速率 $\lambda_n = -n$ 与固定 $\Delta = 0.05$ 下，用最小二乘拟合 $N \in \{1, 4, 16\}$ 个状态的读出权重 $\mathbf{c}$，并检验相对残差 $\|\mathbf{K} - \textrm{target}\| / \|\textrm{target}\|$ 与所需读出权重幅值 $|\mathbf{c}|_\infty$。

<!--en:6c5e8e17-->
$N = 1$ 时卷积核在滞后 0 处达峰，两个目标均失配。$N = 16$ 时峰值移至滞后 20，将平滑高斯峰拟合到 0.03 相对误差，但尖锐脉冲仍拟合不佳（误差 0.89）。然而看看 `|c|`：用实指数实现这一拟合需要量级约 $10^{11}$、正负交替且近乎相消的读出权重，因为实指数 $e^{-n\Delta k}$ 作为基严重病态。从量级为 1 的权重出发的梯度下降无法达到如此相消，因此实值 SSM 卷积核仍是时间窗口上的宽泛平均（而复振荡速率 $\lambda = -\alpha + i\omega$ 提供类傅里叶正交基；见练习 3）。

<!--en:8b3a515e-->
## 对角状态空间层

<!--en:8533ca20-->
### S4D 层

<!--en:68f9d1f9-->
`S4D` 层为其 $d$ 个通道各自维护 $N$ 个实状态。它以 `log_neg_rate` 参数化速率 $\lambda_n = -e^{\theta_n} < 0$、以 `log_dt` 参数化步长，固定 $\mathbf{B} = \mathbf{1}$（因只有乘积 $b_n c_n$ 进入 :eqref:`eq_ssm_kernel` 且 $\mathbf{C}$ 可学习），并在 `discretize` 中通过 :eqref:`eq_zoh` 计算 $(\bar{\mathbf{a}}, \bar{\mathbf{b}})$。

<!--en:25cd3c62-->
训练期间，前向传播为每个通道构造长度为 $T$ 的卷积核 :eqref:`eq_ssm_kernel`，并通过补零至长度 $2T$ 的 FFT 执行因果卷积（防止循环卷绕）。

<!--en:e7479483-->
自回归生成期间，`step` 以 $O(dN)$ 时间和恒定内存将 $d \times N$ 循环状态推进一步。

<!--en:457429a8-->
让我们验证 FFT 卷积、并行 `linear_scan` 与顺序 `step` 求值在单精度浮点容差内完全一致。

<!--en:452fa502-->
三种视角在 $\sim 10^{-7}$ 内吻合。注意对于 LTI 层，FFT 卷积避免了跨批量物化四维中间状态张量 $(B, T, d, N)$，只需构造 $(d, N, T)$ 的核幂次张量。

<!--en:9ba405fa-->
### 长程回忆

<!--en:f96efe62-->
为了检验初始时间尺度是否支配长程记忆，我们回到 :numref:`sec_lstm` 的延迟回忆基准，测试 $T = 100$ 与 $T = 1{,}000$ 步的延迟，并使用相同的空白填充词元（`blank_fillers=True`），使任务纯粹检验保持时长而非基于内容的过滤（:numref:`sec_mamba`）。

<!--en:574f60f4-->
我们对比将层类型与初始时间尺度两两交叉的四组配置（:numref:`fig_ssm-recall-design`）：

<!--en:d46724b2-->
1. **默认 `minGRU`**，门起始于 $1/2$ 附近；

<!--en:f95d7602-->
2. **默认 `S4D`**（$d = 64, N = 16$，$\Delta \in [0.001, 0.1]$，半衰期最长 693 步）；

<!--en:7a3b1b74-->
3. **`S4D, short timescales`**，以 $\Delta \in [0.1, 1.0]$ 初始化，使初始半衰期均不超过 7 步；

<!--en:eecfeee3-->
4. **`minGRU, S4D timescales`**，通过 `init_timescales` 初始化更新门偏置使 $\sigma(b) = e^{-\Delta}$、$\Delta \in [0.001, 0.1]$（$b = -\log(e^\Delta - 1)$），匹配每个 S4D 通道最慢的状态。

<!--en:5fe7d3d1-->
![长程回忆实验的四组配置：两种层（minGRU 与 S4D），各自搭配短与长初始时间尺度。每个单元格标出初始化时的最长半衰期，以及经过 1,000 步延迟后该最慢状态仍保留的存储值比例。若时间尺度决定成败，则两列不同；若层类型决定成败，则两行不同。](../img/mdl-modernrnn-recall-grid.svg)

<!--en:0ccbeca0-->
我们用 `d2l.train_delayed_recall` 为每个模型训练两个随机种子（1,500 步 Adam，学习率 $3 \times 10^{-3}$），并打印两种 S4D 变体训练后的最长半衰期 $\ln 2 / \min_{d,n}(\Delta|\lambda_n|)$。

<!--en:c35c7df7-->
结果完全跟随初始时间尺度而非层类型：在 $T = 1{,}000$ 时，`S4D` 与 `minGRU, S4D timescales` 在所有运行上均达 100% 准确率，而默认 `minGRU` 与 `S4D, short timescales` 停留在随机水平（$0.12$）。注意为何 `S4D, short timescales` 在 $T = 100$ 仍能成功：尽管其最长初始半衰期只有 7 步，跨越 99 步的衰减为 $e^{-0.1 \times 99} \approx 5 \times 10^{-5}$，仍高于 float32 精度，足以向 Adam 提供梯度信号将最长半衰期拉长至 100–200 步。但跨越 999 步时，$e^{-100} \approx 10^{-44}$ 彻底低于机器精度，最长半衰期便冻结在 7 步附近。

<!--en:d5817aad-->
然而时不变动力学存在根本盲区：无论滞后 $k$ 处的词元是关键符号还是无用填充，它都获得完全相同的权重 $K_k$。在 :numref:`sec_mamba` 中，我们将让每个词元自行选择步长 $\Delta_t$，把 S4D 的多时间尺度状态库与输入相关选择性结合起来。

<!--en:30ac03ff-->
## 小结

<!--en:d59e130a-->
在步长 $\Delta$ 下用零阶保持离散化速率为 $\lambda_n < 0$ 的连续时间对角状态空间模型 $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$，得到衰减为 $\bar{a}_n = e^{\Delta\lambda_n}$、半衰期为 $\ln 2 / (\Delta|\lambda_n|)$ 的线性循环。令 $\lambda_n = -n$ 并从 $[0.001, 0.1]$ 对数均匀抽取 $\Delta$，即可为 `S4D` 的每个通道配备 $N$ 个半衰期从不足 1 步到近 700 步的指数衰减状态。由于参数时不变，`S4D` 既可在推理时作为 $O(1)$ 状态循环运行，也可在训练时借 FFT 作为因果卷积求值。在 1,000 步延迟回忆上，以长程时间尺度衰减起步（无论放在 `S4D` 中还是迁移到 `minGRU` 门偏置中）是促成学习的决定性因素，但固定动力学仍无法选择性地忽略无关输入。

<!--en:2294243a-->
## 练习

<!--en:92b9e130-->
1. [code] **离散化规则**。零阶保持只是将 :eqref:`eq_ssm_scalar` 转化为循环的若干方法之一。前向欧拉法取 $\bar{a} = 1 + \Delta\lambda$，后向欧拉法取 $\bar{a} = 1/(1 - \Delta\lambda)$，双线性法取 $\bar{a} = (1 + \Delta\lambda/2)/(1 - \Delta\lambda/2)$（:numref:`sec_mdl-stiffness-implicit` 将两种欧拉法作为微分方程求解器加以研究）。
    1. 对每种规则，求出使所有 $\lambda < 0$ 均满足 $|\bar{a}| < 1$ 的步长 $\Delta$ 范围。哪种规则可能让稳定的连续系统变得不稳定？
    1. 证明 $\lambda = -1$ 时的后向欧拉法给出更新 $h_t = z h_{t-1} + (1 - z) x_t$，其中 $z = \sigma(-\log\Delta)$——正是以负对数步长为更新门预激活值的 GRU 混合。
    1. 在 $\lambda = -1$ 与 $\Delta \in \{0.1, 1, 3\}$ 下模拟每种规则对单位阶跃输入的响应，并与精确解 $1 - e^{-t}$ 对比。

<!--en:215647ef-->
1. [code] **延迟与卷积核**。使用 `fit_kernel` 研究 $N$ 个实指数能表示哪些记忆。
    1. 用 $N = 16$ 个状态与 $\Delta = 0.05$ 拟合滞后 5、20 与 50 处的单位脉冲。误差如何随延迟变化？将答案与最慢、最快状态的半衰期联系起来。
    1. 在步长 $\Delta$ 介于 0.01 与 0.2 之间拟合滞后 20 的脉冲。哪个 $\Delta$ 拟合最好？这对训练好的 S4D 应如何为需要特定记忆长度的通道设置步长有何启示？
    1. 改用从零出发的梯度下降（Adam，数千步）而非最小二乘拟合 $\mathbf{c}$。对高斯峰与脉冲，能多接近最小二乘误差？最小二乘拟合的权重大小预示了什么？

<!--en:f62ddc7b-->
1. [code] **复速率**。具有复速率 $\lambda = -\alpha + i\omega$（$\alpha > 0$）的状态在衰减的同时旋转。
    1. 证明零阶保持给出 $\bar{a} = e^{-\alpha\Delta} e^{i\omega\Delta}$，且一对共轭速率、输入权重与读出权重的状态贡献实核 $K_k = r\, e^{-\alpha\Delta k} \cos(\omega\Delta k + \varphi)$（其中 $r \ge 0$ 且 $\varphi$ 为相移）。这样一对状态有多少个实参数？一对实状态又有多少个？
    1. 这样的共轭对能表示哪些实速率无法表示的卷积核？想想以固定周期重复的输入。
    1. 修改 `fit_kernel` 使用复速率 $\lambda_m = -1/2 + i\pi m$（$m = 0, \ldots, N-1$，即 :citet:`Gu.Gupta.Goel.Re.2022` 的 S4D-Lin 初始化）并拟合核的实部。对滞后 20 的脉冲，比较其误差与权重大小与实速率拟合的差异，并解释原因。

<!--en:f23f14ba-->
1. [code] **借助 FFT 做卷积**。`S4D` 的前向传播在 FFT 前将序列与卷积核补零至长度 $2T$。
    1. 去掉补零使 FFT 长度为 $T$，并将输出与 `step` 对比。哪些输出错了？多加进了什么项？
    1. 能给出精确因果卷积的最短补零长度是多少？为何实现中常将其向上取整到 2 的幂？

<!--en:bb1cffb5-->
[讨论](https://d2l.discourse.group/t/36781)

<!--en:7e974109-->
结构化状态空间模型（S4D）<br>**连续时间动力学 · 零阶保持离散化 · ODE-循环-卷积三位一体 · 多时间尺度初始化**

<!--en:7707b282-->
::: {.slide title="为何多时间尺度记忆需要结构化衰减"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:c5811638-->
- **跨越三个数量级**：语言涵盖 10 词元句法、200 词元段落主题与 1,000+ 词元实体持久性。

<!--en:a8b45d49-->
- **零偏置下溢**：始于 $\sigma(0) = 0.5$ 的门在 `float32` 中将 1,000 步信号衰减为 $2^{-1000} = 0$。

<!--en:2b72389f-->
- **结构化状态库**：连续时间 SSM 为每通道配备 $N$ 个衰减率 $\lambda_n = -n$，由对数均匀步长 $\Delta$ 统一缩放。

<!--en:18322994-->
::: {.slide title="连续时间线性状态空间模型（ODE 视角）"}

<!--en:921fe6a0-->
[连续时间动力学]{.kicker}

<!--en:99303edb-->
- **指数稳定性**：负实部 $\textrm{Re}(\lambda_n) < 0$ 确保齐次解 $e^{\lambda_n t}$ 平滑衰减而不爆炸。

<!--en:a4bb8231-->
- **四个算子**：写入向量 $\mathbf{B}$、状态演化矩阵 $\mathbf{A} \in \mathbb{C}^{N \times N}$、读出 $\mathbf{C}$ 与跳跃连接 $D$。

<!--en:6b9a2f12-->
::: {.slide title="对角状态矩阵：每通道 N 个漏积分器"}

<!--en:c7674127-->
[对角结构]{.kicker}

<!--en:2bdd717c-->
- **解耦 $O(N)$ 状态库**：对角 $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$ 将 $O(N^2)$ 矩阵 ODE 化为每通道 $N$ 个并行标量漏积分器（总状态 $d \times N$）。

<!--en:3eecd81a-->
- **实对角对比复对角**：实速率 $\lambda_n = -e^{\theta_n}$ 给出平滑衰减窗口；复速率加入振荡。

<!--en:6d2b3497-->
::: {.slide title="通过零阶保持（ZOH）精确离散化"}

<!--en:9fe1a3e7-->
[从连续到离散]{.kicker}

<!--en:18a871ee-->
- **零阶保持**：在 $((t-1)\Delta, t\Delta]$ 上保持 $x(\tau) \equiv x_t$ 恒定，可闭式积分线性 ODE。

<!--en:dfa42e42-->
- **数值稳定性**：用 `expm1(dt * rate) / rate` 计算 $\bar{b}$，避免 $\Delta|\lambda| \ll 1$ 时的相消误差。

<!--en:d66403c7-->
::: {.slide title="步长 Δ 充当时间尺度伸缩门"}

<!--en:ab5225f7-->
[步长对比更新门]{.kicker}

<!--en:6daaceda-->
- **精确凸混合（$\lambda = -1$）**：离散化 ZOH 与保留门为 $\bar{a} = e^{-\Delta}$ 的 GRU/`minGRU` 更新完全一致。

<!--en:5fbf05a1-->
- **反比时间尺度法则**：将 $\Delta$ 从 $1.0$ 缩至 $0.001$，离散记忆半衰期从 $0.7$ 步拉伸至 $693$ 步。

<!--en:ec27d088-->
::: {.slide title="因式分解半衰期与 S4D 初始化谱带"}

<!--en:0fbf111a-->
[多时间尺度初始化]{.kicker}

<!--en:974aec87-->
- **因式分解半衰期**：在 $\lambda_n < 0$ 与通道步长 $\Delta_c > 0$ 下，状态 $(c, n)$ 的半衰期为：
  $$\tau_{1/2}(c, n) = \frac{\ln 2}{\Delta_c\, |\lambda_n|}$$

<!--en:881bea9d-->
- **实 S4D 初始化**：令 $\lambda_n = -n$（$n = 1, \ldots, 16$，HiPPO 勒让德矩阵对角元，Gu 等，2020），并从 $[0.001, 0.1]$ 对数均匀抽取 $\Delta_c$。

<!--en:46988ad1-->
- **第 0 步即具完整谱带**：初始半衰期从 $\ln 2 / (0.1 \times 16) = \mathbf{0.43\text{ steps}}$ 跨越至 $\ln 2 / (0.001 \times 1) = \mathbf{693\text{ steps}}$。

<!--en:ad169f10-->
::: {.slide title="时不变 SSM 的卷积视角"}

<!--en:78aa2b6e-->
[LTI 对偶性]{.kicker}

<!--en:affc721a-->
- **冲激滤波器**：当 $(\bar{a}_n, \bar{b}_n, c_n)$ 时不变时，展开循环即得长度 $T$ 的因果滤波器 $\mathbf{K}$。

<!--en:c821ec5e-->
- **$O(T \log T)$ FFT 训练**：将 $\mathbf{X}$ 与 $\mathbf{K}$ 补零至长度 $2T$，经 `rfft` / `irfft` 并行求得全部 $T$ 个输出。

<!--en:a616463a-->
::: {.slide title="同一系统，三种视角：ODE、循环与卷积"}

<!--en:44822927-->
[SSM 三位一体]{.kicker}

<!--en:3511b1ee-->
| 表示形式 | 数学形式 | 深度学习中的核心角色 |

<!--en:411a20aa-->
| **1. 连续时间 ODE** | $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ | 有理有据的多时间尺度初始化（$\lambda_n, \Delta$）与分辨率不变性 |

<!--en:07755cb0-->
| **2. 离散循环** | $\mathbf{h}_t = \bar{\mathbf{a}} \odot \mathbf{h}_{t-1} + \bar{\mathbf{b}} x_t$ | 高速 $O(1)$ 状态、$O(dN)$ 工作量的自回归词元生成（`step`） |

<!--en:b43be6a6-->
| **3. 因果卷积** | $y = \mathbf{K} * x + D x$ | 借补零长度 $2T$ FFT 实现 $O(Td\log T)$ 并行 LTI 训练 |

<!--en:15d1b09d-->
::: {.slide title="N 个实指数能逼近什么、不能逼近什么"}

<!--en:3f6a346f-->
[核表达力与条件数]{.kicker}

<!--en:baa5f505-->
$N$ 个单调实指数之和 $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$（$\lambda_n = -n, \Delta = 0.05$）能否在滞后 $k = 20$ 处达峰以读取过去词元？我们用最小二乘拟合 $\mathbf{c} \in \mathbb{R}^N$ 去逼近滞后 20 的尖锐**脉冲**和平滑**高斯峰**：

<!--en:45106644-->
**注意 `bump |c|`（$\mathbf{8 \times 10^{10}}$）**：虽然 $N = 16$ 个实指数在最小二乘下拟合了滞后 20 的高斯峰（误差 $0.03$），但这需要量级 $\sim 10^{11}$、正负交替并在 $10$ 位小数上相互抵消的读出权重。

<!--en:43f24a52-->
::: {.slide title="陷阱：实指数基的病态性"}

<!--en:482d49ef-->
[为何实 SSM 只做窗口平均]{.kicker}

<!--en:7a421645-->
- **范德蒙病态性**：实模态 $e^{-n\Delta k}$ 单调衰减；要在 $k^*=20$ 处构造延迟峰，须以 $\|\mathbf{c}\|_\infty \sim 10^{11}$ 抵消近乎共线的曲线。

<!--en:24d6c5c2-->
- **共轭复速率（`S4D-Lin`）**：引入虚部 $\lambda_m = -1/2 \pm i\pi m$ 产生正交阻尼余弦 $e^{-\Delta k/2}\cos(\omega_m \Delta k)$，以 $O(1)$ 权重即可拟合延迟脉冲。

<!--en:e3432875-->
::: {.slide title="实现 S4D：离散化、FFT 与单步推演"}

<!--en:4b336367-->
[S4D 代码架构]{.kicker}

<!--en:1745f88b-->
`S4D` 以 `log_neg_rate`（$\lambda_n = -e^{\theta_n} < 0$）与 `log_dt`（$\Delta = e^\phi > 0$）参数化，固定 $\mathbf{B} = \mathbf{1}$（因只有 $b_n c_n$ 进入 $K_k$），并同时支持 FFT 训练与 $O(1)$ 状态生成：

<!--en:24c722e9-->
- **LTI 训练时的内存优势**：FFT 路径每批仅构造一次 $(d, N, T)$ 幂次张量，而不必跨序列物化四维 $(B, T, d, N)$ 状态。

<!--en:1e976f6f-->
::: {.slide title="卷积、扫描与单步推演的数值等价性"}

<!--en:76eb996f-->
[S4D 层验证]{.kicker}

<!--en:15c10c38-->
我们的 `S4D` 模块存储 `log_neg_rate`（$\lambda_n = -e^{\theta_n} < 0$）、`log_dt`（$\Delta = e^{\phi} > 0$）、读出 `C` 与跳跃 `D`（固定 $\mathbf{B} = \mathbf{1}$，因仅 $b_n c_n$ 进入 $K_k$）。在 $T = 50$ 上对比 FFT `forward`、`linear_scan` 与逐词元 `step`：

<!--en:7342022b-->
三种求值算法在 `float32` 舍入误差（$\sim 10^{-7}$）内计算完全相同的数学函数。

<!--en:15881a62-->
::: {.slide title="在回忆任务上分离时间尺度与架构"}

<!--en:5fc3bff8-->
[对照消融设计]{.kicker}

<!--en:04ba46d0-->
- **2×2 实验矩阵**：在延迟回忆（$T \in \{100, 1{,}000\}$）上将架构（$N=1$ 的 `minGRU` 对比 $N=16$ 的 `S4D`）与初始半衰期谱（$\le 7$ 步对比 $693$ 步）交叉对照。

<!--en:bda7ebd7-->
- **将 S4D 时间尺度迁移到门控**：令 $b_c = -\log(e^{\Delta_c} - 1)$ 使 `minGRU` 的初始门 $\sigma(b_c) = e^{-\Delta_c}$ 对齐 S4D 的对数均匀视界。

<!--en:27b81d22-->
::: {.slide title="1,000 步延迟回忆：初始时间尺度决定胜负"}

<!--en:935fbeb2-->
[长程回忆结果]{.kicker}

<!--en:1b486384-->
$T = 100$ 与 $T = 1{,}000$ 下两个随机种子的测试准确率（随机 $= 0.125$）及训练后最长半衰期（$\ln 2 / \min(\Delta|\lambda_n|)$）：

<!--en:7ec9d66c-->
**对照组位置互换**：在 $T = 1{,}000$ 处，采用 S4D 时间尺度初始化的 `minGRU` 取得 **$1.00$ 准确率**，而短时间尺度初始化（$\le 7$ 步）的 `S4D` 跌回 **$0.12$（随机）**。

<!--en:a5233211-->
::: {.slide title="为何 7 步初始半衰期在 100 步成功、在 1000 步失败"}

<!--en:48906f30-->
[浮点梯度视界]{.kicker}

<!--en:56026645-->
细看输出表底部几行（`slowest half-life after training`）：

<!--en:f90ef5bc-->
- **$T = 100$ 处（`S4D, short timescales` 成功）**：最慢初始速率 $\Delta|\lambda_1| = 0.1$，跨越 $99$ 个填充步的初始信号衰减为 $e^{-0.1 \times 99} = e^{-9.9} \approx \mathbf{5 \times 10^{-5}}$。由于 $5 \times 10^{-5}$ 远高于 `float32` 精度（$\sim 10^{-7}$），Adam 收到非零梯度，将最长半衰期从 **$7$ 步拉长至约 $100$–$200$ 步**。

<!--en:20ffc36d-->
- **$T = 1{,}000$ 处（`S4D, short timescales` 冻结）**：跨越 $999$ 步的初始衰减为 $e^{-0.1 \times 999} \approx \mathbf{4 \times 10^{-44}}$——在 `float32` 梯度累积中彻底下溢，最长半衰期停滞在 **$7$ 步**。

<!--en:f270d9d8-->
::: {.slide title="LTI 模型的盲区：内容盲"}

<!--en:3ad8870e-->
[从 LTI 到选择性]{.kicker}

<!--en:2a010b17-->
为何我们在 $1{,}000$ 步 S4D 回忆测试中使用*相同的空白填充*（`blank_fillers=True`）？

<!--en:1d3ffda7-->
- **固定滞后权重**：在时不变卷积 $y_t = \sum_{k=0}^{t-1} K_k x_{t-k} + D x_t$ 中，权重 $K_k$ **仅取决于距离 $k$**，从不看词元 $x_{t-k}$ 本身。

<!--en:1fa20c86-->
- **无法忽略噪声填充或变长滞后**：若显著词元随机散落在多变填充词元之间，任何固定滤波器 $K_k$ 都只能以固定权重混入目标与噪声。

<!--en:45663d15-->
**下一节（§{sec_mamba} 选择性状态空间模型）**：让步长 $\boldsymbol{\Delta}_t$、写入向量 $\mathbf{B}_t$ 与读出向量 $\mathbf{C}_t$ 成为输入词元 $\mathbf{x}_t$ 的函数——将 S4D 的多时间尺度状态库与 `minGRU` 的内容门控合二为一。

<!--en:c0622270-->
::: {.slide title="概念检验：ZOH 离散化与 FFT 补零"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:a3845fe0-->
用以下三道问题检验对连续时间状态空间模型的掌握：

<!--en:a5c7c573-->
1. 对于速率为 $\lambda = -2$ 的连续时间状态，零阶保持下取多大步长 $\Delta$ 才能得到 $500$ 个词元步的离散半衰期？

<!--en:7a7bd16f-->
2. 为什么 `S4D.forward` 在调用 `rfft` 与 `irfft` 前要将输入序列 $\mathbf{X}$ 与卷积核 $\mathbf{K}$ 都从长度 $T$ 补零至长度 $2T$？

<!--en:f044c02b-->
3. 如何将 S4D 的初始衰减谱 $\bar{a} = e^{-\Delta}$（$\Delta \in [0.001, 0.1]$）迁移到标准 sigmoid 门 $\sigma(b)$ 的更新门偏置 $b$？

<!--en:557b98b6-->
**解答**：

<!--en:975df078-->
2. DFT 频域相乘计算的是周期为 $N_{\text{FFT}}$ 的**循环卷积**；若不补零至至少 $2T - 1$（取整为 $2T$），$t \approx T$ 处的末尾词元会卷绕回去污染 $t \approx 0$ 处的早期输出（破坏因果性）。

<!--en:a66f8a13-->
3. 求解 $\sigma(b) = 1/(1 + e^{-b}) = e^{-\Delta} \implies e^{-b} = e^\Delta - 1 \implies \mathbf{b = -\log(e^\Delta - 1)}$（通过 `-log(expm1(dt))` 计算）。

<!--en:835f3573-->
::: {.slide title="小结：结构化状态空间模型（S4D）"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:3d797bd1-->
| 概念 / 组件 | 数学形式 | 实践与系统角色 |

<!--en:52257ad4-->
| **对角 ODE 库** | $h_n'(t) = \lambda_n h_n(t) + x(t)$，$\lambda_n = -e^{\theta_n} < 0$ | 每通道 $N$ 个独立速率；$O(dN)$ 状态与每步工作量 |

<!--en:bf8440a8-->
| **零阶保持（ZOH）** | $\bar{a}_n = e^{\Delta \lambda_n}$，$\bar{b}_n = (e^{\Delta \lambda_n} - 1)/\lambda_n$ | 步长 $\Delta$ 上分段常值输入的精确离散循环 |

<!--en:e71670cb-->
| **因式分解半衰期** | $\tau_{1/2} = \ln 2 / (\Delta|\lambda_n|)$ | 速率 $\lambda_n = -n$ 分隔状态；$\Delta \in [10^{-3}, 10^{-1}]$ 将半衰期扩展至 $693$ 步 |

<!--en:3370971e-->
| **卷积对偶性** | $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$，$y = \mathbf{K} * x + D x$ | 补零长度 $2T$ FFT 以 $O(Td\log T)$ 完成 LTI 训练前向 |

<!--en:2cfab0d0-->
| **实速率对比复速率** | $\lambda_n \in \mathbb{R}_-$ 对比 $\lambda_n = -\alpha + i\omega$ | 实速率形成平滑窗口平均；复速率可拟合尖锐延迟脉冲 |

<!--en:6c4ee562-->
| **LTI 局限性** | 固定滞后权重 $K_k$ 与 $x_{t-k}$ 无关 | 解决 $1{,}000$ 步固定滞后回忆，但目标位置变化时失效（§{sec_mamba}） |
