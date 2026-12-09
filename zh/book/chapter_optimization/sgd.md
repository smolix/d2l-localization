<!--en:8fd1c5f0-->
# 随机梯度下降与小批量梯度下降

<!--en:f655d9b5-->
在 :numref:`sec_gd` 中，每次参数更新都使用目标函数的精确梯度，这就要求每步都在整个训练集上求一次损失。在深度学习中，全批量梯度下降的计算代价高到无法承受：在 ImageNet 的 $1.28$M（128 万）张图像上以大小 $256$ 的小批量训练 ResNet-50 共 $90$ 轮需要 $450{,}000$ 次更新 :cite:`Goyal.Dollar.Girshick.ea.2017`，而 $450{,}000$ 次全批量步骤则需要遍历整个数据集 $450{,}000$ 遍——计算量高达 $5{,}000$ 倍。

<!--en:446ef162-->
取而代之，**随机梯度下降**（SGD）从随机抽取的单个样本或包含 $b$ 个样本的**小批量**估计梯度（:numref:`subsec_linear-regression-minibatch-sgd`）。该估计无偏，且方差按 $1/b$ 下降，但采样噪声从根本上改变了优化后期的行为：采用恒定学习率 $\eta$ 时，迭代点不会收敛到单个极小值点，而是在稳态**噪声球**内持续波动。

<!--en:a96a3133-->
本节将梯度噪声与曲率不均结合起来考察。借助 :numref:`sec_optimization-intro` 的二维山谷，我们推导恒定步长 SGD 沿每个曲率方向的稳态方差，在真实回归数据集上检验由此得出的超额损失预测，剖析无放回采样与硬件并行如何影响小批量选择，并引出学习率衰减（:numref:`sec_scheduler`）与动量法（:numref:`sec_momentum`）。

<!--en:726e1d90-->
## 随机梯度下降

<!--en:09ceefe5-->
### 采样梯度与山谷

<!--en:70986b6a-->
对于 $n$ 个训练样本上的经验风险 $f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n f_i(\mathbf{x})$，精确梯度是逐样本梯度的平均：

<!--en:8670e650-->
单样本 SGD 每步均匀随机抽取一个索引 $i \in \{1, \ldots, n\}$ 并更新

<!--en:6acd284e-->
由于 $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$，随机梯度可分解为 $\nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x}) + \boldsymbol{\xi}$，其中梯度噪声 $\boldsymbol{\xi}$ 均值为零。

<!--en:baf9cd19-->
为观察 $\boldsymbol{\xi}$ 与曲率的相互作用，先定义 `sgd_2d`，向梯度的两个坐标分别加入独立、零均值、单位方差的高斯噪声：

<!--en:48ddbe2b-->
随后在山谷 $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$（:numref:`sec_optimization-intro`）上从 $(-5, -2)$ 出发，以 $\eta = 0.1$ 运行 $300$ 步 `sgd_2d`：

<!--en:445a78a4-->
前 $\sim 100$ 步中，确定性梯度占主导，迭代点趋近原点。一旦靠近原点，$\|\nabla f(\mathbf{x})\|$ 变小而噪声幅值不变，将迭代点困在一团沿平缓轴 $x_1$ 拉长的点云中。

<!--en:1f96e2a1-->
### 噪声球

<!--en:53bc1bf4-->
我们可以解析求出这团点云的尺寸。沿曲率为 $\lambda > 0$ 的特征向量，在方差为 $\sigma^2$ 的独立零均值梯度噪声 $\xi_t$ 下，单步 SGD 按如下递推演化：

<!--en:270b04d1-->
两边平方并取期望（利用 $\mathbb{E}[x_t \xi_t] = 0$），得到二阶矩递推

<!--en:1bbcbfde-->
对任意稳定步长 $0 < \eta < 2/\lambda$，均值 $\mathbb{E}[x_t]$ 衰减至零，二阶矩收敛到确定性收缩与噪声注入相平衡的稳态方差 $\mathbb{E}[x_\infty^2] = (1 - \eta\lambda)^2 \mathbb{E}[x_\infty^2] + \eta^2 \sigma^2$：

<!--en:c8f86ee2-->
:eqref:`eq_sgd-noise-ball` 刻画了**噪声球**（完整有限时间轨迹见 :numref:`subsec_mdl-stochastic-gradients`）：

<!--en:d5b94bb6-->
1. **稳定性上限不变**：当 $\eta \to 2/\lambda$ 时，分母 $(2 - \eta\lambda) \to 0$，方差发散。

<!--en:130b7049-->
2. **反比于曲率缩放**：稳态方差与曲率 $\lambda$ 成反比。在 $\eta = 0.1$、$\sigma^2 = 1$ 的山谷上，平缓坐标 $x_1$ 的稳态方差为 $0.1 / (0.2 \times 1.98) \approx 0.2525$（$\text{std} \approx 0.50$），而陡峭坐标 $x_2$ 仅为 $0.1 / (4 \times 1.6) \approx 0.0156$（$\text{std} \approx 0.125$）。平缓方向遭受双重打击：瞬态阶段收敛缓慢，稳态阶段又大幅波动。

<!--en:fc91a634-->
3. **随步长线性缩放**：当 $\eta\lambda \ll 1$ 时，将学习率 $\eta$ 减半会把每个方向的稳态方差都减半，模拟 $10{,}000$ 条独立轨迹证实了这一点：

<!--en:0affc5da-->
### 衰减学习率

<!--en:0ee29bdd-->
恒定步长 SGD 面临根本权衡：更小的学习率 $\eta$ 按 $\propto \eta$ 缩小噪声球，却因降低单步收缩率 $\eta\lambda$ 而拖慢初期收敛。要消除噪声下限，必须随时间衰减学习率 $\eta_t$。:citet:`Robbins.Monro.1951` 证明，对于梯度方差有界的光滑强凸目标，只要步长满足

<!--en:8f847d8f-->
SGD 就能收敛到精确极小值点。第一条保证累积步长预算无穷大，使迭代点能从任意初始化抵达最优点；第二条保证累积注入的噪声方差 $\propto \sum_t \eta_t^2$ 有限。形如 $\eta_t = c / (t + t_0)$（$c > 1/(2\lambda_{\min})$）的多项式调度同时满足两条条件，以 $\mathbb{E}[\|\mathbf{x}_t - \mathbf{x}^\star\|^2] = O(1/t)$ 的速率降低期望平方误差（:numref:`subsec_mdl-step-size-decay`；练习 :exref:`ex_sgd-one-over-t`）。在固定 $T$ 步训练预算下，深度学习实践用余弦、线性或预热–稳定–衰减调度替代渐近 $1/t$ 调度（:numref:`sec_scheduler`）。

<!--en:a300530f-->
## 小批量

<!--en:1232eb14-->
### 梯度方差与批量大小

<!--en:d3b8bee2-->
小批量 SGD 不再使用单个样本，而是在包含 $b$ 个样本的随机子集 $\mathcal{B}_t$ 上平均梯度：

<!--en:179c1b29-->
记 $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ 为逐样本梯度协方差矩阵，其迹 $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$ 为总逐样本梯度方差。对有放回独立抽取的 $b$ 个样本，求平均会将协方差除以 $b$：

<!--en:cddb18dc-->
将 $\sigma^2 \leftarrow \sigma^2 / b$ 代入 :eqref:`eq_sgd-noise-ball`，即得曲率 $\lambda$ 方向上的小批量稳态方差：

<!--en:7feea5a7-->
在小步长区间 $\eta\lambda \ll 1$ 内，学习率与批量大小仅通过比值 **$\eta / b$** 控制稳态噪声球：将批量大小 $b$ 翻倍对噪声下限的效果等同于将学习率 $\eta$ 减半。

<!--en:480d07a3-->
### 数据上的超额损失

<!--en:b3dd1a58-->
噪声球内的波动会将训练损失抬高到极小值 $f(\mathbf{x}^\star)$ 以上多少？沿海森矩阵 $\mathbf{H}$ 的第 $k$ 个特征向量（特征值 $\lambda_k$、逐样本梯度方差 $\sigma_k^2$），方差为 $v_k \approx \frac{\eta \sigma_k^2}{2 \lambda_k b}$ 的稳态位移对期望二次损失贡献 $\frac{1}{2}\lambda_k v_k$：

<!--en:6c3053f2-->
注意曲率 $\lambda_k$ 恰好抵消：平缓方向的波动半径更大（$\propto 1/\lambda_k$），但沿平缓方向的单位位移引起的损失增幅更小（$\propto \lambda_k$）。跨全部 $d$ 个正交特征向量求和（$\sum_{k=1}^d \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$），即得稳态**超额损失**：

<!--en:9671d8be-->
我们在 NASA 翼型自噪声回归数据集上检验 :eqref:`eq_sgd-excess-loss`（$n = 1{,}500$ 条风洞测量记录，含 $5$ 个标准化特征与 $1$ 个标准化声压目标）：

<!--en:ff97bc25-->
对于带平方损失的线性回归（将偏置表示为常数特征上的第 $6$ 个权重），我们计算精确海森矩阵 $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$、解析极小值 $\mathbf{w}^\star$、最大曲率 $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$，以及逐样本梯度方差 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$：

<!--en:db43ec2e-->
为了对照该预测测量实证超额损失，`sgd_runs` 模拟 `num_runs=400` 条向量化的有放回小批量 SGD 轨迹，`excess_loss` 则计算 $\frac{1}{2}(\mathbf{w} - \mathbf{w}^\star)^\top \mathbf{H} (\mathbf{w} - \mathbf{w}^\star)$：

<!--en:e0c003da-->
从 $\mathbf{w}^\star$ 出发，取批量大小 $b = 10$，我们在 $\eta \in \{0.05, 0.025\}$ 下对第三轮（$150$ 步）的 `excess_loss` 取平均，并与 $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$ 对比：

<!--en:836db8ca-->
在 $b = 10$ 处，实测超额损失（$\eta = 0.05$ 时约 $0.004$，$\eta = 0.025$ 时约 $0.002$）与预测值 $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$ 高度吻合。注意在**插值区间**会发生什么——当模型容量足以精确拟合每个训练样本，使得所有 $i$ 都满足 $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ 时，$\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$，噪声球随迭代点逼近 $\mathbf{x}^\star$ 而消失，恒定步长 SGD 以几何速率收敛到精确极小值。训练多轮的过参数化分类器趋近这种插值区间，而在海量语料上单遍训练的大语言模型则始终停留在 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ 的噪声受限区间。

<!--en:197bb3a8-->
### 无放回采样

<!--en:48966da6-->
实践中，数据加载器并不有放回地独立采样小批量，而是在每轮开始时随机打乱数据集并切分为互不相交、大小为 $b$ 的小批量。从大小为 $n$ 的有限总体中无放回采样 $b$ 个不同样本，会在逐样本梯度误差之间引入负相关性（因为 $\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$），将小批量梯度方差 :eqref:`eq_sgd-variance` 乘以有限总体校正因子（练习 :exref:`ex_sgd-finite-population`）：

<!--en:d40c0ffd-->
当 $b \ll n$（如从 $1{,}500$ 中抽 $10$ 个）时，该因子近乎为 1（$0.994$）；当 $b = n$ 时方差归零，恰好回到全批量梯度下降。跨完整一轮来看，随机重排还迫使该轮 $n/b$ 步的小批量梯度误差在一阶上相互抵消，因此在小学习率下带来比有放回采样更低的稳态误差 :cite:`Mishchenko.Khaled.Richtarik.2020`。

<!--en:beedd71c-->
### 批量大小与硬件吞吐量

<!--en:9ac2de5a-->
当 $\eta\lambda \ll 1$ 且保持 $\eta / b$ 恒定时，大小为 $b$ 的小批量上学习率为 $\eta$ 的单步更新按 $(1 - \eta\lambda)$ 收缩期望误差，并落入与 $b$ 次学习率为 $\eta / b$ 的单样本步骤相同的噪声球，因为 $(1 - \eta\lambda / b)^b \approx 1 - \eta\lambda$。单纯按逐样本梯度求值次数计，在这一线性区间内增大 $b$ 既不加快也不放慢学习。

<!--en:d3283d1c-->
令小批量不可或缺的是**硬件摊销**。每次参数更新都要付出与 $b$ 无关的固定 Python 调度与内核启动开销，而向量处理器（CPU 与 GPU）只需从内存读取一次模型权重，即可并行评估 $b$ 个样本（:numref:`chap_performance`）。为了在翼型数据集上同时评测每轮挂钟时间以及损失随已处理样本数的变化，`train_sgd` 从 $\mathbf{w} = \mathbf{0}$ 起在线性回归上运行小批量 SGD，并在每次更新后返回全量损失以及每轮耗时（秒）：

<!--en:6ab9e743-->
下面在固定比值 $\eta / b = 0.005$ 下对 $b \in \{1, 10, 100\}$ 运行 `train_sgd`，并同场对比全批量梯度下降（$b = 1{,}500$，$\eta = 0.9 < 2/L \approx 0.95$）：

<!--en:70bea9ba-->
以已处理总样本数（$b \times \text{updates}$）为横轴绘制训练损失，即可叠加比较四种批量大小的样本效率：

<!--en:3d53bde8-->
$b = 100$ 的单次更新与 $b = 1$ 的挂钟耗时大致相当，使 $b = 100$ 每轮快了近 $50\text{--}100\times$，而按已处理样本数计的损失曲线几乎重合。同时注意线性缩放 $\eta \propto b$ 在何处失效：维持 $\eta / b = 0.005$ 在 $b = 100$ 时将学习率推高至 $\eta = 0.5$，此时 $\eta L = 0.5 \times 2.10 = 1.05$ 相对 $2$ 已不再微小（放大了 :eqref:`eq_sgd-noise-ball` 中的分母项 $(2 - \eta\lambda)^{-1}$），且超过 $b \approx 190$ 便会突破稳定性上限 $\eta < 2/L \approx 0.95$。我们将在 :numref:`sec_batch_size` 系统分析这一临界批量大小转折。

<!--en:30ac03ff-->
## 小结

<!--en:73a77c60-->
小批量 SGD 用 $b$ 个样本估计梯度，将采样方差降至 $\operatorname{tr}(\boldsymbol{\Sigma})/b$（无放回采样时再乘以 $(n-b)/(n-1)$），同时将单步调度与内存带宽开销摊销到整个小批量上。在恒定学习率 $\eta$ 下，迭代点收敛到稳态**噪声球**，沿曲率 $\lambda$ 的坐标方差为 $\frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$，在最平缓方向上最宽。将所有模态的二次损失贡献相加会消去 $\lambda$，留下期望稳态**超额损失** $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$，它仅当模型在最优点处精确插值每个训练样本时才消失。只要 $\eta L \ll 1$，每样本瞬态进展与稳态噪声下限都仅通过比值 $\eta/b$ 依赖于 $\eta$ 与 $b$，直到按 $\eta \propto b$ 增大 $b$ 逼近确定性曲率上限 $\eta < 2/L$。

<!--en:2294243a-->
## 练习

<!--en:62bf73a2-->
1. **将噪声视作随机数据集**。证明在 $f(\mathbf{x}) = 0.1 x_1^2 + 2x_2^2$ 上加单位方差高斯梯度噪声的 `sgd_2d` 等价于在 $f(\mathbf{x}, \mathbf{w}) = 0.1 (x_1 - w_1)^2 + 2 (x_2 - w_2)^2$（$\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{C})$）上的单样本 SGD，并求出协方差矩阵 $\mathbf{C}$。
   :exlabel:`ex_sgd-noise-dataset`

<!--en:7a1d1555-->
1. [code] **$1/t$ 调度的常数**。● 考虑曲率为 $\lambda$ 的一维二次函数，在方差为 $\sigma^2$ 的梯度噪声与学习率 $\eta_t = c / (t + t_0)$ 下：
   :exlabel:`ex_sgd-one-over-t`
    1. 写出 $e_t = \mathbb{E}[x_t^2]$ 的精确递推式，并代入渐近假设 $e_t \approx A/t$，证明当 $c > 1/(2\lambda)$ 时 $A = c^2 \sigma^2 / (2 c \lambda - 1)$。哪个 $c$ 值使 $A$ 最小？
    1. 在 $\lambda = 0.2, \sigma = 1$ 上从 $e_0 = 25$、$t_0 = 20$ 出发，对 $c \in \{1, 2.5, 5, 10\}$ 迭代确定性递推 $e_t$ 至 $t = 10^6$，在双对数坐标轴上绘制 $t\,e_t$ 随 $t$ 的变化，并解释为何不存在单个 $c$ 能同时对 $\lambda_1 = 0.2$ 与 $\lambda_2 = 4$ 最优。

<!--en:f290484c-->
1. [code] **有限总体因子与随机重排**。
    1. 记 $\mathbf{e}_i = \nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})$。利用 $\sum_{i=1}^n \mathbf{e}_i = \mathbf{0}$，证明 $\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\operatorname{tr}\boldsymbol{\Sigma}/(n - 1)$ 并推导 :eqref:`eq_sgd-finite-population`。在翼型数据集的逐样本梯度 `G` 上，对 $b \in \{10, 100, 500, 1000\}$ 分别做有放回与无放回抽样以数值验证该公式。
       :exlabel:`ex_sgd-finite-population`
    1. 从练习 :exref:`ex_sgd-noise-dataset` 的分布中抽取 $n = 100$ 个向量 $\mathbf{w}_i$，在 $\eta \in \{0.1, 0.01\}$ 下对比有放回采样与每轮随机重排的 20 轮 SGD 轨迹。
       :exlabel:`ex_sgd-reshuffling`

<!--en:2ed4333a-->
1. [code] **训练过程中的梯度方差**。●
   :exlabel:`ex_sgd-variance-training`
    1. 在翼型线性模型上，对比 $\mathbf{w} = \mathbf{0}$ 与 $\mathbf{w} = \mathbf{w}^\star$ 处的 $\operatorname{tr}\boldsymbol{\Sigma}$。
    1. 在翼型数据上训练一个两层 ReLU MLP（$64$ 个隐藏单元）共 $10$ 轮（$b = 10, \eta = 0.05$），对比初始化时与训练后的 $\operatorname{tr}\boldsymbol{\Sigma}$（按 `W1`、`b1`、`W2`、`b2` 拆分）。

<!--en:9477e62a-->
1. [code] **批量大小与学习率缩放**。● 在翼型线性回归模型上固定 $b = 10$ 处的 $\eta = 0.05$，分别在线性缩放（$\eta \propto b$）与平方根缩放（$\eta \propto \sqrt{b}$）下测试 $b \in \{1, 10, 100, 1500\}$。利用 $L = 2.10$ 解释哪些配置发散，并用 :eqref:`eq_sgd-noise-ball` 跨 `H` 的全部 $6$ 个特征向量计算精确稳态超额损失，说明为何 $b = 100, \eta = 0.5$ 的下限略高于 $b = 10, \eta = 0.05$。
   :exlabel:`ex_sgd-batch-lr`

<!--en:4f71e3ad-->
[讨论](https://d2l.discourse.group/t/497)

<!--en:57b439c6-->
[讨论](https://d2l.discourse.group/t/1067)

<!--en:b0d9b1a2-->
随机梯度下降与小批量梯度下降<br>**采样梯度 · 稳态噪声球 · Robbins–Monro 衰减 · 小批量方差 · 超额损失 · 硬件吞吐量**

<!--en:f7d80d4e-->
::: {.slide title="为何全批量梯度下降代价高到无法承受"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:ecfa25ed-->
- **全批量开销爆炸**：在 ImageNet（$n = 1.28\text{M}$）上做 $450{,}000$ 次全批量更新 $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$ 需要遍历整个数据集 $450{,}000$ 遍（比 $b = 256$ 跑 $90$ 轮多 $5{,}000\times$ 计算量）。

<!--en:62baf0b6-->
- **小批量效率（$b = 256$）**：每步仅花 $1/5{,}000$ 代价即可估计下降方向。

<!--en:bb8d9199-->
- **根本权衡**：采样 $b \ll n$ 个样本会注入**梯度噪声**，将恒定步长迭代点困在稳态噪声球中。

<!--en:4d9a9224-->
::: {.slide title="无偏采样梯度与噪声分解"}

<!--en:46ec1b9c-->
[随机梯度]{.kicker}

<!--en:b20edfdf-->
- **无偏估计量**：按 $i \sim \text{Uniform}\{1, \ldots, n\}$ 抽样给出 $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$。

<!--en:4961d2a9-->
- **信号加噪声分解**：
  $$\nabla f_i(\mathbf{x}_t) = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t, \qquad \mathbb{E}[\boldsymbol{\xi}_t \mid \mathbf{x}_t] = \mathbf{0}$$

<!--en:36725e0a-->
- **$\mathbf{x}^\star$ 处噪声不消失**：即便 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$，只要样本间存在分歧，单样本梯度 $\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$ 仍会不断把恒定步长迭代点踢离 $\mathbf{x}^\star$。

<!--en:9e8359a3-->
::: {.slide title="山谷上的 SGD：从瞬态下降进入噪声点云"}

<!--en:b6f5ea38-->
[山谷模拟]{.kicker}

<!--en:d2043201-->
- 在山谷 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$（$\lambda_1 = 0.2, \lambda_2 = 4.0$）上加入独立单位方差高斯噪声 $\xi_1, \xi_2 \sim \mathcal{N}(0, 1)$，以 $\eta = 0.1$ 运行 $300$ 步呈现两个阶段：
  1. **瞬态阶段（第 1–100 步）**：确定性梯度 $\|\nabla f(\mathbf{x})\|$ 压倒 $\boldsymbol{\xi}$，将迭代点从 $(-5, -2)$ 推向 $(0, 0)$。
  2. **稳态阶段（第 100 步起）**：靠近原点后 $\|\nabla f(\mathbf{x})\|$ 缩至噪声量级，迭代点被困在沿平缓轴 $x_1$ 拉长的点云中。

<!--en:267e1984-->
::: {.slide title="推导噪声球的稳态方差"}

<!--en:d187213b-->
[二阶矩递推]{.kicker}

<!--en:8dfc6501-->
- **一维含噪演化（$x_{t+1} = (1 - \eta\lambda)x_t - \eta\xi_t$）**：平方取期望（$\mathbb{E}[x_t\xi_t] = 0$）将确定性收缩与噪声注入分离：
  $$\mathbb{E}\big[x_{t+1}^2\big] = (1 - \eta\lambda)^2\,\mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2$$

<!--en:d0335cd1-->
- **稳态平衡（$0 < \eta < 2/\lambda$）**：令 $\mathbb{E}[x_{t+1}^2] = \mathbb{E}[x_t^2] = \mathbb{E}[x_\infty^2]$ 得**噪声球**：
  $$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\,\sigma^2}{\lambda\,(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$

<!--en:0f26254b-->
::: {.slide title="支配稳态噪声球的三条定律"}

<!--en:f3086122-->
[几何诠释]{.kicker}

<!--en:ebec19d4-->
- **1. 稳定性上限不变**：当 $\eta \to 2/\lambda$ 时 $(2 - \eta\lambda) \to 0$；方差在确定性极限处爆炸（山谷上为 $\eta < 0.5$）。

<!--en:df1a209b-->
- **2. 反比于曲率缩放（$\propto 1/\lambda$）**：平缓方向既瞬态衰减慢（$\eta\lambda$），稳态波动又宽（沿 $\lambda_1 = 0.2$ 的方差是 $\lambda_2 = 4.0$ 的 $16\times$）。

<!--en:48aa7909-->
- **3. 线性 $\eta/b$ 缩放**：当 $\eta\lambda \ll 1$ 时稳态方差按 $\frac{\eta\sigma^2}{2\lambda b}$ 缩放；将 $\eta$ 减半或 $b$ 翻倍都会把噪声球减半。

<!--en:bfa50525-->
::: {.slide title="10,000 次模拟证实噪声球公式"}

<!--en:63718f6d-->
[实验验证]{.kicker}

<!--en:2c6eef42-->
- 在山谷（$\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$）上以 $\eta = 0.1$ 和 $\eta = 0.05$ 模拟 $10{,}000$ 条独立 SGD 轨迹共 $2{,}000$ 步：
  - $\eta = 0.1$：实测方差与 $\frac{\eta}{\lambda(2-\eta\lambda)} = (0.2525, 0.0156)$ 吻合在 $1\%$ 以内。
  - $\eta = 0.05$：平缓方差减半至 $0.1256$，陡峭方差降幅略超一半（$0.0156 \to 0.0069$），因为 $2 - \eta\lambda_2$ 从 $1.6 \to 1.8$。

<!--en:b85b14de-->
::: {.slide title="消除噪声下限：Robbins–Monro 条件"}

<!--en:1ce1ae4f-->
[衰减步长]{.kicker}

<!--en:ca14110b-->
- 噪声下精确收敛 $\mathbf{x}_t \to \mathbf{x}^\star$ 的 **Robbins–Monro 条件（1951）**：
  $$\sum_{t=1}^{\infty} \eta_t = \infty \qquad \text{and} \qquad \sum_{t=1}^{\infty} \eta_t^2 < \infty$$

<!--en:95f182c6-->
- **无穷行进预算（$\sum \eta_t = \infty$）**：能从任意初始化抵达 $\mathbf{x}^\star$（几何衰减 $\eta_0\gamma^t$ 违背此条，会过早冻结）。

<!--en:fc1a40a4-->
- **有限累积噪声（$\sum \eta_t^2 < \infty$）**：将尾部方差压至零（$\eta_t = \frac{c}{t+t_0}$ 满足此条并达 $O(1/t)$ 均方误差衰减）。

<!--en:f20670c4-->
::: {.slide title="小批量平均与 1/b 方差缩减律"}

<!--en:9c96161c-->
[小批量 SGD]{.kicker}

<!--en:198e994a-->
小批量 SGD 在第 $t$ 步抽取的 $b$ 个样本 $\mathcal{B}_t$ 上平均梯度：

<!--en:147ba75f-->
- **逐样本梯度协方差**：记 $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$，总方差为 $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$。

<!--en:9688de18-->
- **方差按 $1/b$ 缩放**：对 $b$ 次有放回独立抽样，协方差除以 $b$：
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}_t)}{b}$$

<!--en:d8e155e8-->
- **$\eta / b$ 噪声球不变性**：将 $\sigma^2 \leftarrow \sigma^2 / b$ 代入噪声球，在 $\eta\lambda \ll 1$ 时得 $\mathbb{E}[x_\infty^2] \approx \frac{\eta}{b}\cdot\frac{\sigma^2}{2\lambda}$：**将 $b$ 翻倍与将 $\eta$ 减半产生完全相同的稳态噪声球**。

<!--en:87dbd50d-->
::: {.slide title="稳态超额损失：为何曲率恰好抵消"}

<!--en:423e5cf1-->
[训练停滞之处]{.kicker}

<!--en:7f25f273-->
- **坐标方差对比损失曲率**：沿特征向量 $k$（曲率 $\lambda_k$、噪声方差 $\sigma_k^2$），稳态参数方差为 $v_k \approx \frac{\eta\sigma_k^2}{2\lambda_k b}$。

<!--en:50224b03-->
- **$\lambda_k$ 精确抵消**：在二次损失中乘以 $\frac{1}{2}\lambda_k$ 在每个模态上都消去 $\lambda_k$：$\frac{1}{2}\lambda_k v_k = \frac{\eta\sigma_k^2}{4b}$。

<!--en:015bf6a1-->
- **与曲率无关的总超额损失**：对全部 $d$ 个模态求和（$\sum_k \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$）得：
  $$\mathbb{E}\big[f(\mathbf{x}_\infty)\big] - f(\mathbf{x}^\star) \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$$

<!--en:ffc1f205-->
::: {.slide title="在 NASA 翼型数据集上检验超额损失"}

<!--en:c4757c7b-->
[精确数据测量]{.kicker}

<!--en:c6d27dc6-->
- 在标准化 NASA 翼型自噪声数据集（$n = 1{,}500$ 条风洞样本，$5$ 个特征 $+ 1$ 个偏置 $= 6$ 个权重）上，带平方损失的线性回归拥有精确解析海森矩阵与极小值 $\mathbf{w}^\star$：
  $$\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$$

<!--en:df5be1be-->
- 最大特征值为 $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$，在 $\mathbf{w}^\star$ 处计算全部 $1{,}500$ 个逐样本梯度 $\mathbf{g}_i = (\mathbf{x}_i^\top\mathbf{w}^\star - y_i)\mathbf{x}_i$ 得 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$。

<!--en:4d263c37-->
::: {.slide title="实测超额损失与数据上的 η tr Σ / (4b) 吻合"}

<!--en:1915288f-->
[理论对比实验]{.kicker}

<!--en:42cb59b7-->
- 在批量大小 $b = 10$、$\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) = 3.24$ 下，公式预测：
  - $\eta = 0.05$ 时：高出 $f(\mathbf{w}^\star) \approx 0.242$ 约 $\frac{0.05 \times 3.24}{4 \times 10} \approx 0.0041$。
  - $\eta = 0.025$ 时：$\frac{0.025 \times 3.24}{4 \times 10} \approx 0.0020$。

<!--en:6ae7b80d-->
- 对 $400$ 次独立小批量 SGD 运行在第三轮上取平均，实测与预测吻合在 $2 \times 10^{-4}$ 以内。

<!--en:c57986b6-->
::: {.slide title="插值区间对比噪声受限区间"}

<!--en:e1123082-->
[噪声球何时消失？]{.kicker}

<!--en:85d7b249-->
超额损失公式 $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ 揭示了截然不同的两种训练区间，取决于样本在 $\mathbf{x}^\star$ 处是否一致：

<!--en:bf8da6ba-->
| 训练区间 | $\mathbf{x}^\star$ 处的逐样本梯度 | 噪声迹 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | 恒定步长 SGD 表现 | 深度学习示例 |

<!--en:6dc0a6f1-->
| **欠参数化 / 含噪标签区间** | 样本存在分歧（$\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$，仅 $\frac{1}{n}\sum_i \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$） | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ | 停滞在超额损失 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$；**必须衰减学习率 $\eta_t \to 0$** | 翼型回归；海量语料上的单遍 LLM 预训练 |

<!--en:e7b9fa1b-->
| **插值区间** | 模型精确拟合每个训练样本（所有 $i$ 均有 $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$） | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ | 噪声球随 $\mathbf{x}_t \to \mathbf{x}^\star$ 自动收缩；**几何速率收敛** | 多轮训练至零损失的过参数化分类器 |

<!--en:a7f174fd-->
::: {.slide title="无放回采样与随机重排"}

<!--en:dfb30e84-->
[实用数据加载器]{.kicker}

<!--en:ac1fa555-->
实际数据加载器并不有放回抽取小批量，而是每轮随机置换 $n$ 个样本并切分为互不相交的 $b$ 样本小批量：

<!--en:e094aaa5-->
- **有限总体方差校正**：由于 $n$ 个逐样本梯度误差之和为零（$\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$），同一小批量内不同样本间存在微弱负相关（$\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\frac{\operatorname{tr}\boldsymbol{\Sigma}}{n-1}$），方差缩放为：
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\cdot\frac{n - b}{n - 1}$$

<!--en:db5bdb52-->
- **极限校验**：$b = 10, n = 1{,}500$ 时因子为 $0.994 \approx 1$；$b = n$ 时方差归零（$0$），与全批量梯度下降一致。

<!--en:107558b7-->
- **整轮抵消**：跨越完整一轮的 $n/b$ 步，随机重排迫使一阶梯度误差在整轮上抵消为零，在小 $\eta$ 下进一步缩小稳态噪声球（Mishchenko 等，2020）。

<!--en:d3382b4a-->
::: {.slide title="硬件摊销：100 个样本与 1 个样本耗时相近"}

<!--en:c3911eda-->
[吞吐量基准]{.kicker}

<!--en:90a213a1-->
- 每次优化器更新都要付出与 $b$ 无关的固定 Python 调度、自动微分图构建、内核启动开销及权重访存。

<!--en:af3a9895-->
- 在固定 $\eta / b = 0.005$ 的 $1{,}500$ 样本翼型数据集上：
  - $b = 1$（$1{,}500$ 次更新/轮）与 $b = 100$（$15$ 次更新/轮）*每次更新*都约耗时 1 毫秒，使 $b = 100$ **每轮快 $50\text{--}100\times$**。

<!--en:7298dff2-->
::: {.slide title="样本效率与线性缩放 η ∝ b 的失效点"}

<!--en:f1f4a44f-->
[每样本进展]{.kicker}

<!--en:ac28137c-->
- **为何小批量曲线重合**：在固定 $\eta / b = 0.005$ 且 $\eta\lambda \ll 1$ 时，$b$ 次步长 $\eta/b$ 的更新收缩 $(1 - \eta\lambda/b)^b \approx 1 - \eta\lambda$，按已处理样本计与一次步长 $\eta$ 的更新等价。

<!--en:bc88d1be-->
- **逼近曲率上限 $2/L$ 时的失效**：
  - 在 $b = 100$ 处，$\eta = 0.5$ 使 $\eta L = 0.5 \times 2.10 = 1.05$，放大噪声球分母 $(2 - \eta L)^{-1}$，令末轮损失略升（$0.248$ 对比 $0.246$）。
  - 超过 $b_{\max} = \frac{2/L}{0.005} \approx 190$ 后，线性缩放违背 $\eta < 2/L \approx 0.95$ 而发散。

<!--en:de4be7ab-->
::: {.slide title="概念自测：噪声球、超额损失与批量大小"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:fdbfa154-->
计算以下各小批量 SGD 场景的结果：

<!--en:31577dd3-->
1. **批量大小翻四倍**：在小步长区间（$\eta\lambda \ll 1$）内，若保持 $\eta$ 不变而将批量大小从 $b = 16$ 增至 $b = 64$，稳态超额损失变化多少倍？若同时将 $\eta$ 放大 $4\times$ 呢？

<!--en:f0898de7-->
2. **各向异性噪声球对比各向同性超额损失**：在梯度噪声方差相等（$\sigma_1^2 = \sigma_2^2 = 1$）的山谷（$\lambda_1 = 0.2, \lambda_2 = 4.0$）上，小 $\eta$ 时稳态坐标方差之比 $\mathbb{E}[x_{\infty,1}^2] / \mathbb{E}[x_{\infty,2}^2]$ 是多少？两者对超额损失的贡献之比又是多少？

<!--en:9fba46c1-->
3. **线性缩放上限**：若损失曲面的最大曲率为 $L = 5.0$，你在 $b = 8$ 处调出 $\eta = 0.02$（$\eta/b = 0.0025$），线性缩放 $\eta = 0.0025\,b$ 在哪个批量大小 $b$ 处触及确定性稳定性极限 $2/L$？

<!--en:7715016c-->
::: {.slide title="概念自测：噪声球、超额损失与批量大小（答案）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:557b98b6-->
**答案**：

<!--en:3122394b-->
1. 保持 $\eta$ 不变会将超额损失 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ 缩小 **$4\times$**；同时将 $\eta$ 放大 $4\times$ 会维持 $\eta / b$ 不变，超额损失**保持不变**（但达到下限所需的更新次数减少 $4\times$）。

<!--en:e619d524-->
2. 坐标方差按 $1/\lambda$ 缩放，因此沿 $x_1$ 的 $\mathbb{E}[x_{\infty,1}^2]/\mathbb{E}[x_{\infty,2}^2] \approx 4.0 / 0.2 =$ **$20\times$ 更宽**；在超额损失 $\frac{1}{2}\lambda_k \mathbb{E}[x_{\infty,k}^2] \approx \frac{\eta\sigma_k^2}{4b}$ 中 $\lambda_k$ 抵消，两轴贡献**完全相等（$1:1$）**。

<!--en:4cecfc85-->
3. 稳定性极限为 $2/L = 2/5.0 = 0.4$，线性缩放在 **$b = 0.4 / 0.0025 = 160$ 个样本**处触及该极限。

<!--en:faf2dff9-->
::: {.slide title="小结：随机梯度下降与小批量梯度下降"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:65666ad7-->
| 量 / 定律 | 数学公式 | 缩放依赖 | 实践启示 |

<!--en:c779ed4a-->
| **小批量梯度方差** | $\mathbb{E}\|\mathbf{g}_t - \nabla f\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\frac{n-b}{n-1}$ | 方差 $\propto 1/b$；标准差 $\propto 1/\sqrt{b}$ | $100\times$ 更大批量将梯度误差标准差缩小 $10\times$ |

<!--en:190a72fa-->
| **稳态噪声球** | $\mathbb{E}[x_\infty^2] = \frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$ | 随比值 $\eta/b$ 线性缩放，与曲率 $\lambda$ 成反比 | 平缓方向的参数波动半径最宽 |

<!--en:4f616e47-->
| **稳态超额损失** | $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ | 曲率 $\lambda_k$ 抵消；正比于 $\eta/b$ 与 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | 插值模型中消失（$\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)=0$）；否则须衰减学习率 |

<!--en:fb727913-->
| **Robbins–Monro 条件** | $\sum_t \eta_t = \infty,\; \sum_t \eta_t^2 < \infty$ | $\eta_t = c/(t+t_0)$ 给出 $\mathbb{E}\|\mathbf{x}_t - \mathbf{x}^\star\|^2 = O(1/t)$ | 无穷行进预算加有限累积噪声方差 |

<!--en:1bb7e23e-->
| **线性缩放区间** | 当 $\eta L \ll 2$ 时 $\eta(b) \propto b$ | 固定 $\eta/b$ 时每样本进展与噪声下限均相同 | 在并行硬件上摊销单步开销直至 $b_{\text{crit}}$（§{sec_batch_size}） |
