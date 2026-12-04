<!--en:a8637903-->
# Adam 与 AdamW

<!--en:ef5fe0e6-->
在 :numref:`sec_test_models` 中，朴素小批量 SGD 在 `TinyLM` 上需要 $\eta = 0.5$ 的学习率才能达到约 $2.1$ 奈特/字节的损失。而采用 $\eta = 3 \times 10^{-3}$——名义学习率小了一百多倍——的 Adam 在同样的 $2{,}000$ 步内就能达到 $1.59$ 奈特/字节，下文将直接实测。为何名义学习率小百倍的优化器反而训练更快，又为何它成为 Transformer 的通用默认选择？

<!--en:894e3ede-->
动量法（:numref:`sec_momentum`）沿时间平均梯度，却仍对每个参数施加单一标量步长。然而在深度网络尤其是 Transformer 中，嵌入表、注意力投影、MLP 层与规范化参数之间的梯度幅值相差数个数量级。**Adam**（*自适应矩估计*，:citet:`Kingma.Ba.2014`）将动量法与经由 **AdaGrad** :cite:`Duchi.Hazan.Singer.2011` 和 **RMSProp** :cite:`Tieleman.Hinton.2012` 发展而来的逐坐标均方根（RMS）梯度预条件子相结合。将每个坐标的更新除以自身历史梯度尺度，使学习率 $\eta$ 成为参数空间中的直接步长，而非原始梯度的乘子。

<!--en:8315c05e-->
然而，正是这种逐坐标除法破坏了标准 $\ell_2$ 正则化：在损失中加入 $\frac{\lambda}{2}\|\mathbf{x}\|^2$ 会使每个权重的衰减速率被其梯度尺度的倒数重缩放。:citet:`Loshchilov.Hutter.2019` 通过将权重衰减与自适应预条件子解耦解决了这一问题，提出了 **AdamW**。本节追踪从 AdaGrad、RMSProp 到 Adam 的演进，测量坐标梯度尺度并在 `TinyLM` 上对比 Adam 与带动量的 SGD，推导 AdamW 及其权重衰减时间尺度 $\tau = 1/(\eta\lambda)$ 与平衡范数，最后详述哪些参数组必须豁免权重衰减。

<!--en:8056206f-->
## 逐坐标自适应学习率

<!--en:a42d48be-->
### AdaGrad 与 RMSProp

<!--en:1ba631ca-->
在特征稀疏或异构的模型中（例如高频词元每个小批量都出现、低频词元偶尔才出现的词元嵌入表），单一全局学习率无法兼顾所有坐标。**AdaGrad** :cite:`Duchi.Hazan.Singer.2011` 按元素累积梯度平方和 $\mathbf{s}_t$，并将每个坐标的步长按 $\sqrt{\mathbf{s}_t + \epsilon}$ 的倒数缩放：

<!--en:f0633bad-->
其中 $\mathbf{s}_0 = \mathbf{0}$，$\epsilon > 0$ 防止除零。在轴对齐山谷上，按各自梯度幅值缩放每个坐标会自动抵消方向曲率差异，相当于 :numref:`subsec_gd-preconditioning` 中对角预条件子的纯梯度近似（:numref:`subsec_mdl-per-coordinate`）。

<!--en:0a169e47-->
由于 $\mathbf{s}_t$ 无界单调累积梯度平方，在持续随机梯度下 AdaGrad 的有效步长按 $O(t^{-1/2})$ 衰减，最终在非凸深度网络上停滞不前。**RMSProp** :cite:`Tieleman.Hinton.2012` 用跨 $\sim 1/(1-\beta_2)$ 步窗口的梯度平方指数移动平均（EMA）$\mathbf{v}_t$ 替代累积和：

<!--en:7ba73e1a-->
（*注：沿用优化领域惯例，此处 $\mathbf{v}_t$ 表示二阶矩梯度平方平均，而非 :numref:`sec_momentum` 中的速度向量*。）通过遗忘陈旧梯度，RMSProp 即使在适中学习率 $\eta = 0.4$ 下也能维持不消失的步长：

<!--en:7913f864-->
注意 :eqref:`eq_rmsprop` 的两条性质：

<!--en:246c077e-->
1. **无偏差校正时的初期步长放大**：由于 $\mathbf{v}_0 = \mathbf{0}$，第一步有 $\mathbf{v}_1 = (1 - \beta_2)\mathbf{g}_1^2$，在 $\beta_2 = 0.9$ 时产生 $\eta/\sqrt{1-\beta_2} \approx 3.16\,\eta$ 的过大初始跳跃（$\beta_2 = 0.999$ 时更达 $31.6\,\eta$）。

<!--en:a4103cec-->
2. **规范化步长**：只要某坐标梯度幅值大致稳定，便有 $\sqrt{v_t} \approx |g_t|$，无论 $|g_t|$ 变得多小，更新幅值都约为 $\approx \eta$。因此，在极小值附近，恒定学习率的自适应方法会在 $O(\eta)$ 邻域内振荡，直到由调度衰减 $\eta$（:numref:`sec_scheduler`）。

<!--en:7d762b3b-->
### Adam 与偏差校正

<!--en:d91eeacc-->
**Adam** :cite:`Kingma.Ba.2014` 将一阶矩的 EMA（动量 $\mathbf{m}_t$）与非中心二阶矩的 EMA（$\mathbf{v}_t$）相结合，并对两个估计量施加精确**偏差校正**。从 $\mathbf{v}_0 = \mathbf{0}$ 展开 $\mathbf{v}_t = (1-\beta_2)\sum_{s=1}^t \beta_2^{t-s}\mathbf{g}_s^2$ 可见，权重之和为 $1 - \beta_2^t$ 而非 $1$。分别除以 $1 - \beta_1^t$ 与 $1 - \beta_2^t$ 即得无偏矩估计量 $\hat{\mathbf{m}}_t$ 与 $\hat{\mathbf{v}}_t$：

<!--en:7a1252af-->
参数更新将偏差校正后的一阶矩除以坐标 RMS 尺度 $\sqrt{\hat{\mathbf{v}}_t}$：

<!--en:5c2b5f66-->
标准默认值为 $\beta_1 = 0.9$、$\beta_2 = 0.999$（大语言模型训练中常取 $\beta_2 = 0.95$ :cite:`brown2020language`）以及 $\epsilon = 10^{-8}$。在 $t = 1$ 处，$\hat{\mathbf{m}}_1 = \mathbf{g}_1$ 且 $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$，因此第一步恰好为 $-\eta\,\operatorname{sign}(\mathbf{g}_1)$。

<!--en:e2a17231-->
更一般地，将目标函数的任意坐标乘以正常数 $c > 0$ 会把 $\hat{m}_{t,i}$ 与 $\sqrt{\hat{v}_{t,i}}$ 同时乘以 $c$，两者的比值保持不变（$\epsilon \to 0$ 时）。由此，**在 Adam 下，$\eta$ 直接指定了参数空间中的坐标步长**：梯度符号一致的坐标每步移动 $\approx \eta$，而由零均值噪声主导的坐标每步移动 $\approx \eta\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23\,\eta$。

<!--en:bf6d195e-->
从零实现 Adam 需要为每个参数张量维护步数计数器 $t$ 与两个缓冲区 $(\mathbf{m}, \mathbf{v})$：

<!--en:bf97666a-->
## 语言模型上的 Adam

<!--en:0b5e2a05-->
### `TinyLM` 上的梯度尺度及与 SGD 的对比

<!--en:55d22636-->
为何逐坐标缩放对 Transformer 如此关键？为测量 `TinyLM`（:numref:`subsec_tinylm`）各层的梯度尺度，先加载 `WikiText103` 数据集（$b = 64$，窗口长度 $64$）：

<!--en:cf723051-->
接着定义 `gradients(model, data)` 计算每个参数张量跨 $10$ 个小批量的均方根（RMS）梯度，定义 `snapshot(model)` 克隆参数值，并实例化一个配 Adam（$\eta = 3 \times 10^{-3}$）的初始 `TinyLM`：

<!--en:a9ff1c09-->
通过 `rms_by_kind` 将张量归入 $8$ 类功能参数组，我们比较它们在第 $0$ 步与第 $500$ 步的 RMS 梯度幅值以及规范化 Adam 步长 $\|\Delta\mathbf{x}\|_{\text{RMS}} / \eta$：

<!--en:4bbed372-->
原始梯度幅值在初始化时横跨 **$40\times$ 范围**（从词元嵌入的 $\sim 2 \times 10^{-4}$ 到偏置的 $\sim 7 \times 10^{-3}$），在第 $500$ 步仍横跨 **$15\times$ 范围**。在 SGD 下，单一标量学习率让梯度最大的参数组（偏置、LayerNorm、输出头）移动速度比嵌入快 $15\text{--}40\times$；在 Adam 下，全部八个参数组的规范化步长被收束在区区 $2\times$ 的窄带内（$0.1\eta\text{--}0.3\eta$，接近纯噪声比值 $\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23$）。

<!--en:9fc21fb7-->
由于 `TinyLM` 的梯度尺度在 $10^{-4}\text{--}10^{-2}$ 之间且 Adam 的 EMA 包含 $(1-\beta_1) = 0.1$，$\eta \sim 3 \times 10^{-3}$ 的 Adam 产生的参数步幅与 $\eta \sim 0.3$、动量 $0.9$ 的 SGD 相当。为跨 $3$ 个共享种子对比两种优化器，先定义模型与优化器闭包 `make_lm`、`make_sgd` 与 `make_adam`：

<!--en:b105798f-->
随后对每个种子从相同初始权重出发，在 $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ 上扫描带动量的 SGD，在 $\eta \in \{3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}\}$ 上扫描 Adam：

<!--en:60a250e9-->
汇总两种优化器各自最佳学习率（`best_rate`）的表现，我们对比可用学习率范围（落在最优值 $0.15$ 奈特以内）、达到 $1.8$ 奈特所需步数、最大单步损失尖峰以及平滑损失轨迹：

<!--en:7102bfae-->
在 `TinyLM` 上，Adam 仅用带动量 SGD 近一半的步数就达到 $1.8$ 奈特目标损失（$650\text{--}800$ 对比 $1{,}100\text{--}1{,}500$），最终损失更低，拥有 $10\times$ 宽的可用学习率窗口（$10^{-3}$ 到 $10^{-2}$），且因规范化更新长度受 $\eta$ 封顶，即便在 $\eta = 3 \times 10^{-2}$ 下也保持有限。反观 SGD 的最佳学习率 $\eta = 0.3$ 距发散仅一步之遥：其最坏单步损失尖峰是 Adam 的数倍，而在 $\eta = 0.5$ 下多数运行发散至 `inf`。在采用子词词表的更大 Transformer 上，块级海森异质性 :cite:`Zhang.Chen.Ding.ea.2024` 与重尾词元频次 :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024` 会令这一差距进一步拉大。

<!--en:333a8557-->
在本次运行中，一次尖峰将某个 SGD 种子击退太远，以致它始终未能达到 $1.8$。

<!--en:f11b62d5-->
### $\epsilon$ 的作用与二阶矩估计的局限

<!--en:6dbe2a5b-->
在 :eqref:`eq_adam-update` 中，$\epsilon$ 将最大有效坐标学习率封顶在 $\eta / \epsilon$；当 $\epsilon \gg \sqrt{\hat{v}_{t,i}}$ 时，Adam 退化为步长 $(1-\beta_1)\eta/\epsilon$ 的带动量 SGD。另一方面，若 $\beta_2$ 过小，短记忆的二阶矩估计可能给频繁出现的小梯度赋予比偶发大反向梯度更高的权重——:citet:`Reddi.Kale.Kumar.2019` 正是利用这一现象构造了合成周期凸反例（$+4, -1, -1$），令小 $\beta_2$ 的 Adam 无法收敛（:numref:`subsec_mdl-adam-counterexample`；练习 :exref:`ex_adam-two-repairs-variance-estimate`）。实践中，保持 $\beta_2 \in [0.95, 0.999]$ 即可避免这一病态，无需借助单调滑动最大值（AMSGrad）。

<!--en:faf73fbb-->
## 解耦权重衰减（AdamW）

<!--en:7b574ad8-->
### 耦合 $\ell_2$ 正则化对比解耦权重衰减

<!--en:6529a6bf-->
在朴素 SGD（:numref:`sec_weight_decay`）下，向目标函数添加 $\ell_2$ 惩罚 $\frac{\lambda}{2}\|\mathbf{x}\|^2$ 会在梯度中加上 $\lambda\mathbf{x}_t$，这在数学上完全等价于每步之前将权重收缩 $(1 - \eta\lambda)$ 倍：

<!--en:52fe8f24-->
然而，当把带惩罚的梯度 $\mathbf{g}_t + \lambda\mathbf{x}_t$ 送入 Adam 时，惩罚项会被坐标预条件子 $\sqrt{\hat{v}_{t,i}} + \epsilon$ 相除：

<!--en:35729dec-->
在耦合 $\ell_2$ 正则化下，损失梯度小的权重承受比大梯度权重猛烈高达 $10^3\times$ 的衰减——或者当 $\lambda|x_{t,i}|$ 压过损失梯度时，Adam 将惩罚项除以自身幅值，以每步 $\eta$ 的速度将权重拉向零，直到 $\lambda|x| \sim |g_{\text{loss}}|$。

<!--en:0d7dd9bb-->
:citet:`Loshchilov.Hutter.2019` 提出了 **AdamW**，将权重衰减与自适应梯度步彻底解耦：

<!--en:3744beaf-->
其中 $\hat{\mathbf{m}}_t$ 与 $\hat{\mathbf{v}}_t$ 仅由数据损失梯度 $\mathbf{g}_t$ 计算。

<!--en:1d103323-->
为了在 `TinyLM` 上对比无衰减、耦合 `Adam + l2` 与解耦 `AdamW`，我们先定义 `matrix_rms` 测量二维非嵌入权重矩阵的按元素 RMS，并定义 `train_tracked` 记录逐步骤损失及每 $250$ 步的矩阵 RMS：

<!--en:7b802673-->
从共享种子出发，在 $\eta = 3 \times 10^{-3}$ 与 $\lambda = 0.1$ 下将三种配置各运行 $1{,}000$ 步，耦合 $\ell_2$ 惩罚与解耦权重衰减之间的悬殊差异立现：

<!--en:8f23c06c-->
$\lambda = 0.1$ 的耦合 `Adam + l2` 将隐藏权重矩阵从初始 RMS $0.045$ 压垮至 $< 0.003$，摧毁了网络表征，使其停滞在约一元字节频次熵（$\sim 3.2$ 奈特/字节）。解耦 `AdamW` 则与无正则化基线一样顺畅训练，同时约束了权重增长。

<!--en:c41f0208-->
### 衰减时间尺度与平衡范数

<!--en:3d808424-->
记 $\mathbf{u}_t = \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ 为 Adam 的规范化更新方向，将 :eqref:`eq_adamw` 展开 $t$ 步得

<!--en:b2eb197f-->
可见，AdamW 将参数 $\mathbf{x}_t$ 表示为过去更新的指数加权移动平均，衰减因子为 $1 - \eta\lambda \approx e^{-\eta\lambda}$，特征**衰减时间尺度**为

<!--en:b9b66ece-->
步 :cite:`Wang.Aitchison.2025`。在 $\eta = 3 \times 10^{-3}$ 与 $\lambda = 0.1$ 下，衰减时间尺度为 $\tau = 1 / 0.0003 \approx 3{,}333$ 步。在长达 $T$ 步的运行中，权重衰减跨越 $T / \tau = T\eta\lambda$ 个时间尺度起作用。

<!--en:6c1dcbd9-->
当运行步数超过 $\tau = 1/(\eta\lambda)$ 时，初始权重逐渐衰减殆尽，每个坐标 $x_{t,i}$ 达到随机**平衡范数**：单步收缩 $\eta\lambda x_{t,i}$ 与规范化更新注入 $-\eta n_{t,i}$（其中 $n_{t,i} = g_{t,i}/\sqrt{\hat{v}_{t,i}}$ 具有单位均方 $\sigma^2 \approx 1$）相平衡。按与 SGD 噪声球（:numref:`sec_sgd`）完全相同的方差递推（以 $\lambda_{\text{decay}}$ 替换曲率）：

<!--en:fc419ecd-->
将均方根权重幅值稳定在 $\text{RMS}(\mathbf{x}_\infty) \propto \sqrt{\eta / (2\lambda)}$ 会把规范化权重矩阵的**相对角更新速率**稳定在 $\eta / \text{RMS}(\mathbf{x}_\infty) \propto \sqrt{2\eta\lambda}$（*旋转平衡*，:citet:`Kosson.Messmer.Jaggi.2024`），防止无正则化权重按 $\sqrt{t}$ 随机游走式无控增长——否则在漫长预训练中有效角步长会按 $1/\sqrt{t}$ 不断衰减 :cite:`DAngelo.Andriushchenko.Varre.ea.2024`。扫描 $\eta$ 时，固定单步收缩 $s = \eta\lambda$（从而固定时间尺度 $\tau = 1/s$）即可将学习率搜索与衰减时间尺度解耦 :cite:`Loshchilov.Hutter.2019,Wang.Aitchison.2025,Bergsma.Dey.Gosal.ea.2025b`。

<!--en:04ee3719-->
### 豁免权重衰减的参数与优化器状态显存

<!--en:6842756a-->
标准 Transformer 训练方案对权重矩阵施加解耦权重衰减，同时豁免偏置与规范化参数。OLMo 2 还额外豁免了嵌入表，我们也采纳这一做法。于是衰减**仅施加于二维内部投影矩阵**（占 `TinyLM` 的 $90\%$），以下两类参数组则予豁免（$\lambda = 0$）：

<!--en:834db49d-->
1. **一维偏置以及 LayerNorm/RMSNorm 的增益与平移向量**：规范化尺度始于 $1$ 附近并直接控制特征方差；将其向零衰减会扭曲层激活，而非调节角更新速度。

<!--en:9fba5b40-->
2. **词元与位置嵌入表（OLMo 2 豁免）**：词元嵌入行仅在该词元落入小批量时才收到梯度，而解耦衰减每步都会收缩每一行，压垮低频词元表征并抬高下游 LayerNorm 梯度 :cite:`OLMo.2025`。

<!--en:ef05da27-->
### 优化器状态显存

<!--en:22924577-->
最后，为每个参数维护两个缓冲区 $(\mathbf{m}_t, \mathbf{v}_t)$ 使静态参数显存占用翻倍。在 32 位浮点数（每标量 $4$ 字节）下，每个可训练参数需要 **$16$ 字节**设备显存：参数 $\mathbf{x}$ 占 $4$ 字节、梯度 $\mathbf{g}$ 占 $4$ 字节、AdamW 状态 $(\mathbf{m}, \mathbf{v})$ 占 $8$ 字节（:numref:`sec_memory_precision`）。对于 $10^9$ 参数的模型，仅优化器状态在存储任何激活之前就消耗 $8\text{ GB}$。冻结参数（将其移出优化器）或量化/分解 $(\mathbf{m}, \mathbf{v})$ 可直接消除或压缩这笔每参数 $8$ 字节的开销。

<!--en:d7363093-->
尽管 AdamW 独立规范化每个权重元素，二维权重矩阵实际上是作用于激活向量的线性算子。:numref:`sec_muon` 将追问：如果将每个二维权重矩阵的更新作为一个整体算子而非按元素地规范化，能否做得更好？

<!--en:30ac03ff-->
## 小结

<!--en:45a7a112-->
**AdaGrad** 按累积梯度平方和的平方根倒数缩放每个坐标，**RMSProp** 用遗忘指数移动平均 $\mathbf{v}_t$ 取代无界累积和，**Adam** 则进一步结合一阶矩动量 $\mathbf{m}_t$ 与偏差校正 $1 - \beta_1^t$、$1 - \beta_2^t$。将 $\hat{\mathbf{m}}_t$ 除以 $\sqrt{\hat{\mathbf{v}}_t}$ 使 Adam 对梯度的对角重缩放保持不变，将 $\eta$ 变为参数空间中的直接坐标步长，均衡了原始梯度相差 $15\text{--}40\times$ 的 Transformer 参数组之间的更新幅值。**AdamW** 将权重衰减 $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t}+\epsilon)$ 与自适应预条件子解耦，确立了统一的衰减时间尺度 $\tau = 1/(\eta\lambda)$、正比于 $\sqrt{\eta/(2\lambda)}$ 的平衡权重 RMS，以及正比于 $\sqrt{2\eta\lambda}$ 的稳态相对角步长。标准训练方案仅对二维权重矩阵施加衰减，豁免一维偏置与规范化参数（并沿用 OLMo 2 豁免嵌入表）；在 `float32` 下，$(\mathbf{m}_t, \mathbf{v}_t)$ 占每可训练参数 $16$ 字节中的 $8$ 字节。

<!--en:2294243a-->
## 练习

<!--en:8a807910-->
1. [code] **坐标旋转对比对角尺度不变性**。
    1. 在 `d2l.f_valley` 上用 `adam_2d` 验证：Adam 对目标函数乘以 $c > 0$（$c \gg \epsilon$）以及将 $\lambda_2$ 从 $4$ 改为 $400$ 保持不变。
    1. 通过 $f(\mathbf{x}) = 0.05(x_1 + x_2)^2 + (x_1 - x_2)^2$ 将山谷旋转 $45^\circ$。在未旋转与旋转后的山谷（及 $\lambda_2 = 400$ 情形）上以 $\eta = 0.4$ 运行 `adagrad_2d`、`rmsprop_2d` 与 `adam_2d` 各 $2{,}000$ 步，解释为何将特征基旋离坐标轴会令对角预条件子重新陷入病态条件。
   :exlabel:`ex_adam-rotation`

<!--en:5dab189c-->
1. [code] **恒定步长极限环与 AMSGrad**。●
    1. 证明若一维坐标在 Adam 下于 $f(x) = \frac{\lambda}{2}x^2$ 上按 $x_t = (-1)^t a$ 交替振荡，其振幅为 $a = \frac{1-\beta_1}{1+\beta_1}\frac{\eta}{2}$，与 $\lambda$ 无关。
    1. 在 `f_valley` 上运行 `adam_2d` 共 $20{,}000$ 步，解释为何在 $\hat{v}_t$ 仍记得初始梯度期间迭代点能逼近原点至 $10^{-40}$ 以内，而一旦 $\hat{v}_t$ 衰减至动量稳定性阈值以下就被弹出。验证用 $\max_{s \le t} \hat{v}_s$ 替换 $\hat{v}_t$（AMSGrad）可防止弹出。
   :exlabel:`ex_adam-constant-rate`

<!--en:661a48c7-->
1. [extended] **高频与低频词元及分组学习率**。
    1. 仿照 :citet:`Kunstner.Yadav.Milligan.ea.2024`，将 `WikiText103` 的 $256$ 个字节值划分为高频（$\ge 0.1\%$）与低频（$< 0.1\%$）词元，在调优后的带动量 SGD、Adam 以及带动量符号下降（$\eta\,\operatorname{sign}(\mathbf{m}_t)$）下比较两组词元的验证损失。
       :exlabel:`ex_adam-frequent-and-rare-tokens`
    1. 在带动量 SGD 下为 `TinyLM` 的三类参数组（嵌入、二维矩阵、一维向量）分配各自独立的学习率，测量组级缩放与坐标级缩放分别弥合了多少 SGD–Adam 差距。
       :exlabel:`ex_adam-per-group-learning-rates`

<!--en:0765ea34-->
1. [code] **对抗性周期梯度与二阶矩修复**。在 $x \in [-1, 1]$ 上的 3 周期序列 $f_t(x) = 4x$（$t \equiv 1 \pmod 3$）及 $f_t(x) = -x$（其余步）:cite:`Reddi.Kale.Kumar.2019` 上，以 $\beta_1 = 0, \beta_2 = 1/17, \eta_t = 0.5/\sqrt{t}$ 运行 Adam，并与 AMSGrad 及 Yogi :cite:`Zaheer.Reddi.Sachan.ea.2018` 对比。
   :exlabel:`ex_adam-two-repairs-variance-estimate`

<!--en:dc804bc8-->
1. **AdamW 的两种极限与旋转平衡**。
   :exlabel:`ex_adamw-two-limits`
    1. 对 $x_{t+1} = (1 - \eta\lambda)x_t - \eta n_t$，推导 $n_t = -1$ 恒定时的确定性平衡 $|x_\infty| = 1/\lambda$、$n_t$ 独立同分布且 $\mathbb{E}[n_t]=0, \mathbb{E}[n_t^2]=1$ 时的零均值噪声平衡 $\mathbb{E}[x_\infty^2] \approx \eta/(2\lambda)$，以及 $n_t = \bar{n} + \xi_t$ 时的混合平衡 $\mathbb{E}[x_\infty^2] \approx \bar{n}^2/\lambda^2 + \eta/(2\lambda)$。
    1. 在 $\mathbb{R}^{1000}$ 中模拟 $\mathbf{u}_t \perp \mathbf{x}_t$ 时的 $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\mathbf{u}_t$ :cite:`Kosson.Messmer.Jaggi.2024`，验证平衡 RMS 吻合 $\sqrt{\eta/(2\lambda)}$ 且单步旋转角吻合 $\sqrt{2\eta\lambda}$。

<!--en:6ca9574e-->
1. [code] **联合 $(\eta, \lambda)$ 搜索与参数组豁免**。●
    1. 在 `d2l.TimeMachine` 的 $8{,}000$ 个重叠窗口上训练 `TinyLM` 共 $800$ 步，扫描 $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ 与 $\lambda$ 网格，比较按 $\lambda$ 参数化与按单步收缩 $s = \eta\lambda$ 参数化的效果。
       :exlabel:`ex_adamw-joint-search`
    1. 在 `WikiText103` 上取 $\lambda \in \{0.5, 1.0\}$，对比对全部参数施加衰减与仅对二维权重矩阵施加衰减（:numref:`subsec_adamw-what-not-to-decay`）的验证困惑度，并辨别豁免嵌入与豁免一维向量哪一项贡献了大部分收益。
       :exlabel:`ex_adamw-exemptions`

<!--en:0b71c54f-->
[讨论](https://d2l.discourse.group/t/1078)

<!--en:d5ba59f0-->
[讨论](https://d2l.discourse.group/t/1079)

<!--en:2ecbc1b4-->
自适应学习率方法：AdaGrad、RMSProp、Adam 与 AdamW<br>**逐坐标 RMS 缩放 · 偏差校正 · 步长不变性 · 解耦权重衰减 · 时间尺度与平衡范数**

<!--en:97a0d94f-->
::: {.slide title="为何 Transformer 需要逐坐标学习率"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:08656d77-->
- **跨层 40× 梯度悬殊**：在 Transformer 中，词元嵌入、注意力投影、MLP 层与 LayerNorm 参数的原始梯度幅值相差 $15\text{--}40\times$——任何标量 SGD 步长都会饿死嵌入层。

<!--en:93b5e1ac-->
- **自适应 RMS 预处理**：将每个坐标的更新除以历史 RMS 梯度尺度，使 $\eta$ 成为**参数空间中的直接坐标步长**（$\eta^\star \approx 3 \times 10^{-3}$，SGD 为 $0.5$），并要求**解耦权重衰减**（AdamW）。

<!--en:3b357688-->
::: {.slide title="AdaGrad：累积梯度平方预处理"}

<!--en:a292733c-->
[逐坐标缩放]{.kicker}

<!--en:b6dc4e9f-->
**AdaGrad**（Duchi 等，2011）从 $\mathbf{s}_0 = \mathbf{0}$ 起按元素累积梯度平方和 $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2$，并按 $\sqrt{\mathbf{s}_t + \epsilon}$ 的倒数缩放每个坐标：

<!--en:765af9e7-->
- **低频对比高频特征**：更新稀疏的坐标（如低频词元嵌入）保持较小的分母 $\sqrt{s_{t,i}}$，每当特征出现时都能迈出充足步长。

<!--en:78de294a-->
- **自动轴对齐预处理**：由于 $|g_i| = \lambda_i |x_i|$ 正比于曲率，除以 $\sqrt{s_{t,i}}$ 自动抵消山谷上 $x_1$ 与 $x_2$ 之间 $\kappa = 20$ 的差异。

<!--en:876d2768-->
::: {.slide title="RMSProp：梯度平方的遗忘移动平均"}

<!--en:dd0f2e3d-->
[遗忘陈旧梯度]{.kicker}

<!--en:0e4e33d1-->
- **为何 AdaGrad 在深度网络上停滞**：由于 $\mathbf{s}_t = \sum_{s=1}^t \mathbf{g}_s^2$ 无界单调增长（$\mathbf{s}_t \propto t$），AdaGrad 的有效步长按 $O(t^{-1/2})$ 衰减，过早中断学习。

<!--en:147142ef-->
- **RMSProp**（Tieleman 与 Hinton，2012）用记忆窗口 $\tau_2 = \frac{1}{1-\beta_2}$ 步上的指数移动平均（EMA）替代累积和：
  $$\mathbf{v}_t = \beta_2\,\mathbf{v}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t^2$$

<!--en:b6acf52a-->
- 通过遗忘陈旧梯度（$\beta_2 = 0.9 \implies 10$ 步窗口），RMSProp 维持不消失的步长，并在 $\eta = 0.4$ 下于山谷上迅速收敛。

<!--en:06425692-->
::: {.slide title="未校正 RMS 规范化的两大后果"}

<!--en:e6a92478-->
[初期跳跃与后期振荡]{.kicker}

<!--en:88ac056d-->
- **1. 冷启动步长放大**：从 $\mathbf{v}_0 = \mathbf{0}$ 起步，第 1 步给出 $\mathbf{v}_1 = (1-\beta_2)\mathbf{g}_1^2$，造成过大跳跃 $|\Delta x_{1,i}| = \frac{\eta}{\sqrt{1-\beta_2}}$（$\beta_2=0.9$ 时为 $3.16\,\eta$；$\beta_2=0.999$ 时高达 **$31.6\,\eta$**）。

<!--en:cca5b714-->
- **2. 后期步长不消失**：在 $|g_t|$ 局部稳定的极小值附近，$\sqrt{v_t} \approx |g_t|$，更新变为固定长度 $\eta$ 的 $-\eta\,\operatorname{sign}(g_t)$，在 $\pm\eta/2$ 内跳动直至 $\eta_t \to 0$（§{sec_scheduler}）。

<!--en:24d3e5ec-->
::: {.slide title="Adam：带偏差校正的一阶与二阶矩"}

<!--en:f96f640d-->
[自适应矩估计]{.kicker}

<!--en:c1f6dae8-->
- **双移动平均（$\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$）**：
  $$\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$$

<!--en:4943e33f-->
- **偏差校正更新**：
  $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$$

<!--en:229f5793-->
- 除以 $1 - \beta^t$ 在每一步 $t \ge 1$ 规范化几何权重（默认：$\beta_1 = 0.9, \beta_2 \in \{0.95, 0.999\}, \epsilon = 10^{-8}$）。

<!--en:d42b4cf0-->
::: {.slide title="尺度不变性：η 是直接坐标步长"}

<!--en:ec0cc5fe-->
[Adam 的几何]{.kicker}

<!--en:5d1ad436-->
- **精确的第 1 步幅值**：在 $t = 1$ 处，$\hat{\mathbf{m}}_1 = \mathbf{g}_1$ 且 $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$，因此对 $\sqrt{\hat{v}_{1,i}} \gg \epsilon$ 有：
  $$\Delta x_{1,i} = -\eta\,\frac{g_{1,i}}{|g_{1,i}|} = -\eta\,\operatorname{sign}(g_{1,i})$$
  每个坐标在第 1 步精确移动 **$\pm\eta$**（山谷上沿 $45^\circ$ 对角线）。

<!--en:e58d319f-->
- **对角尺度不变性**：将损失乘以 $c > 0$ 或缩放坐标 $i$ 会令 $g_{t,i} \to c\,g_{t,i}$、$\hat{m}_{t,i} \to c\,\hat{m}_{t,i}$ 与 $\sqrt{\hat{v}_{t,i}} \to c\sqrt{\hat{v}_{t,i}}$，比值中 $c$ 恰好抵消。

<!--en:1dadfca4-->
- **步长界**：持久梯度每步 $\approx \eta$；零均值噪声每步 $\approx \eta\sqrt{\frac{1-\beta_1}{1+\beta_1}} \approx 0.23\,\eta$。

<!--en:f8055ce6-->
::: {.slide title="从零实现 Adam"}

<!--en:a4fbb6b9-->
[代码实现]{.kicker}

<!--en:ff77a51e-->
每个可训练参数张量保留一个步数计数器 $t$ 以及两个同形状缓冲区 $(\mathbf{m}, \mathbf{v})$：

<!--en:645d6589-->
::: {.slide title="40× 梯度悬殊对比 2× Adam 步长差距"}

<!--en:b4ea92bb-->
[TinyLM 中的梯度尺度]{.kicker}

<!--en:d0ff0f1d-->
- 跨 $10$ 个小批量测量 `TinyLM` 全部 $8$ 类功能参数组的 RMS 梯度幅值，揭示了标量学习率 SGD 为何吃力：
  - **第 0 步**：原始梯度 RMS 横跨 **$40\times$ 范围**（从 `token_emb` 的 $2 \times 10^{-4}$ 到 `biases` 的 $7 \times 10^{-3}$）。
  - **第 500 步**：梯度 RMS 仍横跨 **$15\times$ 范围**。

<!--en:7d8bb88a-->
- **Adam 的均衡效应**：除以 $\sqrt{\hat{\mathbf{v}}_t}$ 将全部 $8$ 个组的实际 RMS 参数更新 $\|\Delta\mathbf{x}\|_{\text{RMS}}/\eta$ 压缩至紧凑的 **$2\times$ 窄带（$0.12\text{--}0.28\,\eta$）**。

<!--en:500c43fe-->
::: {.slide title="学习率扫描：Adam 对比带动量的 SGD" layout="tall-output"}

<!--en:529d752a-->
[3 种子网格对比]{.kicker}

<!--en:2cf95604-->
- 在 `TinyLM` 上跨 $3$ 个种子（$2{,}000$ 步）扫描带动量 SGD（$\beta = 0.9$，$\eta \in \{0.1, 0.3, 0.5, 1.0\}$）与 Adam（$\eta \in \{3{\times}10^{-4}, 10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}\}$）：
  - **名义尺度平移 100×**：SGD 最佳学习率为 $\eta = 0.3$，Adam 为 $\eta = 3 \times 10^{-3}$（$\approx 0.1 \times \frac{0.3}{\text{scale}}$）。
  - **高学习率下平缓退化**：SGD 在 $\eta = 0.5$（不到最优点 $2\times$）多发散至 `inf`，而 Adam 因步长受 $\eta$ 封顶，即便在 $\eta = 3 \times 10^{-2}$（最优点 $10\times$）仍保持有限。

<!--en:4c7a976b-->
::: {.slide title="Adam 仅用 SGD 一半步数即达目标损失"}

<!--en:511a36d4-->
[速度、范围与稳定性]{.kicker}

<!--en:9a0443fd-->
- 对比各优化器在最佳学习率下的 $3$ 次运行，Adam 在 `TinyLM` 上展现三项决定性优势：
  1. **收敛速度**：抵达 $1.8$ 奈特仅需 **$650\text{--}775$ 步**，而带动量 SGD 需 $1{,}125\text{--}1{,}550+$ 步。
  2. **可用学习率窗口（$+0.15$ 奈特内）**：**$10\times$ 跨度**（$10^{-3}$ 到 $10^{-2}$），而 SGD 仅有一两个网格点（$0.1$–$0.3$）。
  3. **尖峰韧性**：Adam 每次运行的最大单步损失上升均稳定在约 $0.2$ 奈特，而 SGD 高达 $1\text{--}1.7$ 奈特。

<!--en:9003682e-->
::: {.slide title="符号下降、ε 的作用与小 β₂ 病态"}

<!--en:6b3e6a18-->
[机制与边界情形]{.kicker}

<!--en:2bef4448-->
- **Adam 视作平滑符号下降**：取 $\beta_1 = \beta_2 = 0, \epsilon = 0$ 得 $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\operatorname{sign}(\mathbf{g}_t)$；加入动量即可在 Transformer 上追平 Adam 相对 SGD 的领先优势（Kunstner 等，2023）。

<!--en:2a04100f-->
- **$\epsilon$ 充当最大学习率上限**：$\frac{\eta}{\sqrt{\hat{v}_{t,i}} + \epsilon} \le \frac{\eta}{\epsilon}$；当 $\epsilon \gg \sqrt{\hat{v}_{t,i}}$ 时，Adam 退化为步长 $(1-\beta_1)\eta/\epsilon$ 的带动量 SGD。

<!--en:99be6189-->
- **为何 $\beta_2$ 不可过小（Reddi 等，2018）**：短记忆 $\beta_2$ 让偶发大梯度抬高 $\sqrt{v_t}$，而频繁反向小梯度走得更远；保持 $\beta_2 \in [0.95, 0.999]$ 可防此病态。

<!--en:7907a72e-->
::: {.slide title="为何标准 ℓ₂ 正则化在 Adam 下失效"}

<!--en:03107fc6-->
[耦合对比解耦衰减]{.kicker}

<!--en:c893ee44-->
- **Adam 内的耦合 $\ell_2$ 惩罚（$\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{x}_t$）**：衰减惩罚会被每个坐标的预条件子相除：
  $$\Delta x_{t,i}^{\text{decay}} = -\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; x_{t,i}$$

<!--en:fa580a0d-->
- **病态后果**：损失梯度小的权重承受比活跃权重严苛高达 $10^3\times$ 的衰减——或者惩罚项被自身规范化，以每步 $\eta$ 的速度将 $x_{t,i} \to 0$ 彻底压垮。

<!--en:6271520a-->
::: {.slide title="AdamW：将权重衰减与预条件子解耦"}

<!--en:f660ab7a-->
[Loshchilov 与 Hutter（2019）]{.kicker}

<!--en:9cc0fb60-->
**AdamW** 仅用数据损失梯度 $\mathbf{g}_t$ 计算 $\hat{\mathbf{m}}_t$ 与 $\hat{\mathbf{v}}_t$，并将统一乘法收缩 $(1 - \eta\lambda)$ 直接施加在权重上：

<!--en:cc222010-->
::: {.slide title="耦合 ℓ₂ 压垮权重矩阵，AdamW 正常训练"}

<!--en:009ce442-->
[λ = 0.1 下的 1,000 步对比]{.kicker}

<!--en:7dc766a7-->
- 从相同初始权重出发（初始矩阵 RMS $= 0.0447$），在 $\eta = 3 \times 10^{-3}$、$\lambda = 0.1$ 下训练 `TinyLM` 共 $1{,}000$ 步：
  - **无衰减（$\lambda = 0$）**：最终损失 **$\approx 1.74$ 奈特**；矩阵 RMS 增至 $0.108\text{--}0.110$。
  - **解耦 `AdamW`（$\lambda = 0.1$）**：最终损失 **$1.72\text{--}1.74$ 奈特**；矩阵 RMS 约束在 $0.097\text{--}0.100$。
  - **耦合 `Adam + ℓ2`（$\lambda = 0.1$）**：将矩阵 RMS 压低 $16\times$ 至 **$0.0027\text{--}0.0028$**，抹平内部表征，使模型停滞在 **$3.15\text{--}3.16$ 奈特**（一元字节频次熵 $3.18$）。

<!--en:0c147f33-->
::: {.slide title="展开 AdamW：衰减时间尺度 τ = 1/(ηλ)"}

<!--en:fee52234-->
[作为更新 EMA 的权重]{.kicker}

<!--en:868cda0b-->
- **规范化更新 $\mathbf{u}_s = \frac{\hat{\mathbf{m}}_s}{\sqrt{\hat{\mathbf{v}}_s}+\epsilon}$ 的展开 EMA（Wang 与 Aitchison，2025）**：
  $$\mathbf{x}_t = (1 - \eta\lambda)^t\,\mathbf{x}_0 - \eta\sum_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\,\mathbf{u}_s$$

<!--en:6e56b88b-->
- **权重衰减时间尺度**：$\tau = \frac{1}{\eta\lambda}$ 步（$\eta = 3 \times 10^{-3}, \lambda = 0.1$ 时为 $3{,}333$ 步）。

<!--en:57162f92-->
- **超参数解耦**：扫描 $\eta$ 时保持单步收缩 $s = \eta\lambda = 1/\tau$ 固定（$\lambda = s/\eta$）。

<!--en:97489e78-->
::: {.slide title="平衡权重范数与旋转平衡"}

<!--en:0c89e46d-->
[稳态权重动力学]{.kicker}

<!--en:05498d7d-->
- **随机范数平衡（$t \gtrsim 2\tau$）**：衰减 $(1-\eta\lambda)x_t$ 与单位 RMS 步长 $-\eta n_t$ 相平衡给出：
  $$\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}}$$

<!--en:6f0e8879-->
- **为何 $\lambda = 0$ 拖慢角学习**：无衰减时 $\text{RMS}(\mathbf{x}_t) \propto \eta\sqrt{t}$ 呈随机游走增长，使尺度不变 LayerNorm 子层的相对角步长按 $1/\sqrt{t}$ 缩水。

<!--en:1bac190d-->
- **旋转平衡（Kosson 等，2024）**：AdamW 下 $\frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ 在各层保持恒定。

<!--en:b124f4ce-->
::: {.slide title="豁免权重衰减的参数与状态显存"}

<!--en:e0039170-->
[参数分组与 16 字节占用]{.kicker}

<!--en:a1eb5ac6-->
- **仅衰减二维内部投影矩阵（占 `TinyLM` 的 $90\%$）**：第一项豁免为行业标准，第二项沿用 OLMo 2。
  - **豁免一维偏置与 LayerNorm 缩放/平移（$\lambda = 0$）**：LayerNorm 增益在 $1.0$ 附近直接控制特征方差，衰减它们会扭曲激活。
  - **豁免词元与位置嵌入（$\lambda = 0$）**：低频词元行仅被抽中时才有梯度，每步衰减会压垮低频嵌入并抬高下游 LayerNorm 梯度（OLMo 2，2025）。

<!--en:9a600dad-->
- **`float32` 下每参数 16 字节**：权重（$4\text{ B}$）$+$ 梯度（$4\text{ B}$）$+$ AdamW 状态 $\mathbf{m}, \mathbf{v}$（$8\text{ B}$）$= 16\text{ B}$（$1\text{B}$ 参数模型仅优化器状态即占 $8\text{ GB}$）。

<!--en:c011b1f1-->
::: {.slide title="概念自测：偏差校正、时间尺度与显存"}

<!--en:929b7671-->
[概念自测]{.kicker}

<!--en:4ef5ca81-->
通过三道具体计算检验理解：

<!--en:bf140907-->
1. **缺少偏差校正**：若在 $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 10^{-3}$ 下运行*无*偏差校正的 Adam，第 $t = 1$ 步的参数更新幅值 $|\Delta x_{1,i}|$ 相比校正后 Adam 是多少？

<!--en:090372a6-->
2. **时间尺度与相对步长不变性**：某运行采用 $\eta = 3 \times 10^{-3}$、$\lambda = 0.5$ 的 AdamW。若将学习率减半至 $\eta = 1.5 \times 10^{-3}$ 并将权重衰减翻倍至 $\lambda = 1.0$，衰减时间尺度 $\tau$、平衡权重 RMS 与相对角步长 $\eta / \text{RMS}$ 各自如何变化？

<!--en:14df45e0-->
3. **显存核算**：用 AdamW 训练一个 $7$B 参数的 Transformer，主权重、梯度与 $(\mathbf{m}, \mathbf{v})$ 均存为 `float32`。不含激活，这些静态缓冲区共占多少 GB？

<!--en:557b98b6-->
**答案**：

<!--en:977d5435-->
1. 无偏差校正时，$|\Delta x_{1,i}| = \eta\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} = \eta\frac{0.1}{\sqrt{0.001}} \approx$ **$3.16\,\eta = 3.16 \times 10^{-3}$**（比校正后 Adam 的精确步长 $\eta = 10^{-3}$ 大 $3.16\times$）。

<!--en:692bef24-->
2. 由于 $\eta\lambda = 1.5 \times 10^{-3}$ 不变，**时间尺度 $\tau = \frac{1}{\eta\lambda} \approx 667$ 步**与**相对角步长 $\sqrt{2\eta\lambda} \approx 0.055$** 均**保持不变**，而平衡范数 $\sqrt{\eta/(2\lambda)}$ **减半**（尺度不变的 LayerNorm 子层对此无感）。

<!--en:a16c6e5f-->
3. 按每参数 $16\text{ bytes/parameter}$ 计，静态显存为 $7 \times 10^9 \times 16\text{ B} =$ **$112\text{ GB}$**，其中 **$56\text{ GB}$**（$50\%$）是 AdamW 状态 $(\mathbf{m}, \mathbf{v})$。

<!--en:08a2fded-->
::: {.slide title="小结：自适应坐标方法与 AdamW"}

<!--en:c5a222f8-->
[本节要点]{.kicker}

<!--en:4d246ed8-->
| 优化器 / 概念 | 数学更新 / 不变量 | 显存与时间尺度 | 深度学习中的作用 |

<!--en:4cda9446-->
| **AdaGrad** | $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,\; \Delta\mathbf{x}_t = -\frac{\eta}{\sqrt{\mathbf{s}_t+\epsilon}}\odot\mathbf{g}_t$ | $1$ 缓冲区（$4\text{ B}$/参数）；步长按 $O(t^{-1/2})$ 衰减 | 稀疏凸特征；在深度非凸网络上停滞 |

<!--en:94c79ca8-->
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | $1$ 缓冲区；尺度窗口 $\tau_2 = \frac{1}{1-\beta_2}$ | 自适应步长不消失；缺少动量与偏差校正 |

<!--en:4d3c4bd8-->
| **Adam** | $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t},\; \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t},\; \Delta\mathbf{x}_t = -\eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | $2$ 缓冲区（$8\text{ B}$/参数）；$\tau_1 = 10, \tau_2 = 1{,}000$ | 对角重缩放不变；均衡 $40\times$ 层间梯度跨度 |

<!--en:38b6f7c4-->
| **AdamW** | $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | 衰减时间尺度 $\tau = \frac{1}{\eta\lambda}$ | 绕过 $\sqrt{\hat{v}_t}$ 缩放；仅衰减二维权重矩阵 |

<!--en:b1d54e68-->
| **平衡范数** | $\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}},\quad \frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ | 经 $\sim 2\tau = \frac{2}{\eta\lambda}$ 步稳定 | 防止 $\sqrt{t}$ 权重增长与 $1/\sqrt{t}$ 有效学习率衰减 |
