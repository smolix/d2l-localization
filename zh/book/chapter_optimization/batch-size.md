<!--en:cadd2e6d-->
# 批量大小

<!--en:2bacf06e-->
实践中，小批量大小 $b$ 往往只是选来填满加速器显存，随后便不再触碰。然而一旦将训练扩展到多块 GPU，或在挂钟训练时间与总计算 FLOPs 之间权衡，我们立刻面对一个根本问题：若将小批量大小 $b$ 翻倍（使每步并行计算量翻倍），训练能否在减半的步数内达到目标损失？

<!--en:169b74b1-->
在 :numref:`sec_sgd` 中我们看到，含 $b$ 个样本的小批量将梯度采样方差降至 $\operatorname{tr}(\boldsymbol{\Sigma})/b$。这蕴含着两个截然不同的区间：

<!--en:62d29a2a-->
1. **小批量（噪声主导）区间**：当采样噪声大于真实梯度时，将 $b$ 翻倍使噪声方差减半，从而允许更大学习率，把所需步数 $S(b)$ 减半而保持已处理总样本数 $E(b) = b\,S(b)$ 恒定（*完美线性缩放*）。

<!--en:1c4d282c-->
2. **大批量（曲率主导）区间**：一旦 $b$ 大到使小批量梯度已逼近真实全批量梯度，继续增大 $b$ 对 $S(b)$ 的缩减收益递减，同时却按线性成倍推高数据与算力开销 $E(b)$。

<!--en:754e990d-->
:citet:`McCandlish.Kaplan.Amodei.ea.2018` 表明，这两个区间的转折发生在**临界批量大小** $b_{\text{crit}}$，它可由**梯度噪声尺度** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ 预测。本节构建 $b_{\text{noise}}$ 的双批量估计量，推导步数–数据权衡前沿以及 SGD（$\eta \propto b$）与 Adam（$\eta \propto \sqrt{b}$）的学习率缩放规则，并在 `TinyLM` 与 `FashionCNN` 上检验两项预测。

<!--en:0bfe3da5-->
## 梯度噪声尺度

<!--en:dd283bf6-->
### 信号、噪声与双批量估计量

<!--en:a7bb4e29-->
记 $\nabla f(\mathbf{x})$ 为精确全量梯度，$\hat{\mathbf{g}}_b$ 为 $b$ 个独立样本平均所得的小批量梯度，逐样本梯度协方差为 $\boldsymbol{\Sigma}$。由于 $\mathbb{E}[\hat{\mathbf{g}}_b] = \nabla f$ 且 $\mathbb{E}[\|\hat{\mathbf{g}}_b - \nabla f\|^2] = \operatorname{tr}(\boldsymbol{\Sigma})/b$，小批量梯度平方范数的期望分解为信号功率 $\|\nabla f\|^2$ 与噪声功率 $\operatorname{tr}(\boldsymbol{\Sigma})/b$ 之和：

<!--en:d8fc180b-->
信号功率与噪声功率恰好相等之处定义为**简单梯度噪声尺度** :cite:`McCandlish.Kaplan.Amodei.ea.2018`：

<!--en:c165652c-->
我们无需遍历整个数据集即可估计 $\operatorname{tr}\boldsymbol{\Sigma}$ 与 $\|\nabla f\|^2$：只需在两个批量大小 $b_{\text{s}} < b_{\text{l}}$ 处测量平均梯度平方范数 $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$，再求解二元线性方程组 :eqref:`eq_sqnorm-bias`：

<!--en:829be3bc-->
先将 WikiText-103 与 Fashion-MNIST 加载到加速器上，并定义随机小批量采样器 `sample_fashion(b)` 与 `sample_lm(b)`：

<!--en:395800a5-->
利用这些采样器，我们在 `d2l` 中保存交叉熵辅助函数 `ce_loss`、全参数平方梯度范数 `grad_sq_norm` 以及双批量估计量 `noise_scale`：

<!--en:4249b65b-->
现在在 `TinyLM`（$b_{\text{s}} = 8, b_{\text{l}} = 256$）的初始化处以及经 $500$ 步 Adam（$\eta = 3 \times 10^{-3}$）后分别计算 `noise_scale`：

<!--en:1fd356fa-->
图像卷积网络的噪声尺度是否以同样方式增长？我们在 `FashionCNN` 上以默认 $b_{\text{s}} = 16$ 与 $b_{\text{l}} = 2{,}048$ 张图像重复测量，分别取初始化时及经 $200$ 步 Adam（$\eta = 0.004$，即下文扫描在 $b = 256$ 处使用的学习率）后：

<!--en:9c4ab989-->
在 `TinyLM` 初始化处，每个窗口都需要相同的粗粒度一元频次调整，因此信号 $\|\nabla f\|^2$ 极大，$b_{\text{noise}} \approx 2$ 条序列。一旦常见字节统计被学到（到第 $500$ 步），$\|\nabla f\|^2$ 下降而序列间方差 $\operatorname{tr}\boldsymbol{\Sigma}$ 持续存在，使 $b_{\text{noise}}$ 暴增十倍以上至 $\sim 50\text{--}150$ 条序列。

<!--en:47ce57dd-->
`FashionCNN` 的表现截然不同。其十个类别均衡分布，未训练网络找不到所有图像一致同意的调整方向，因此从第一步起噪声尺度就在 $100$ 张图像量级。经历 $200$ 步后，估计值随运行不同向任一方向变动不足两倍，始终停留在 $100$ 张图像量级。

<!--en:5183c8d4-->
## 批量大小、步数效率与学习率缩放

<!--en:33ca62ec-->
### 最优步长与效率前沿

<!--en:c4201e54-->
对 $L$-光滑下降上界 $f(\mathbf{x} - \eta\hat{\mathbf{g}}_b) - f(\mathbf{x}) \le -\eta\nabla f^\top \hat{\mathbf{g}}_b + \frac{L}{2}\eta^2\|\hat{\mathbf{g}}_b\|^2$ 取期望并代入 :eqref:`eq_sqnorm-bias` 得

<!--en:9dfd9547-->
对右侧关于 $\eta$ 最小化，给出最优步长 $\eta_{\text{opt}}(b)$ 与单步保证降幅：

<!--en:2485581c-->
*（用局部海森矩阵 $\mathbf{H}$ 替换标量光滑上界 $L\mathbf{I}$ 会导出完全相同的表达式，只是替换为曲率加权噪声尺度 $\operatorname{tr}(\mathbf{H}\boldsymbol{\Sigma}) / (\nabla f^\top\mathbf{H}\nabla f)$ :cite:`McCandlish.Kaplan.Amodei.ea.2018`，而 :eqref:`eq_noise-scale` 中的 $b_{\text{noise}}$ 是它的无海森代理。）*

<!--en:b16a653f-->
由于批量大小为 $b$ 的每一步取得精确全批量步进展的 $(1 + b_{\text{noise}}/b)^{-1}$，达到需要 $S_{\min}$ 次全批量步的目标损失总共需要 $S(b)$ 步与 $E(b) = b\,S(b)$ 个训练样本：

<!--en:9f953a45-->
其中 $E_{\min} = b_{\text{noise}} S_{\min}$ 是在小批量极限 $b \ll b_{\text{noise}}$ 下达到的最小数据预算。在**临界批量大小** $b_{\text{crit}} = b_{\text{noise}}$ 处，步数与样本数恰好均为各自理论最小值的两倍（$S = 2S_{\min}, E = 2E_{\min}$），标出帕累托前沿 $((E/E_{\min} - 1)(S/S_{\min} - 1) = 1$）的拐点。

<!--en:f2fe8d67-->
### 线性对比平方根学习率缩放

<!--en:dcf4be1b-->
在噪声主导区间（$b_0, b \ll b_{\text{noise}}$）将批量大小从 $b_0$ 增至 $b$ 时，学习率 $\eta$ 应如何缩放？

<!--en:2d22cced-->
* **SGD 与动量法（线性缩放）**：由 :eqref:`eq_best-step`，当 $b \ll b_{\text{noise}}$ 时 $\eta_{\text{opt}}(b) \approx \frac{b}{L b_{\text{noise}}} \propto b$。等价地，批量大小 $b_0$ 上步长 $\eta_0$ 的 $k$ 步与批量大小 $k b_0$ 上步长 $k\eta_0$ 的一步匹配，同时保持稳态噪声下限 $\propto \eta / b$ 不变 :cite:`Goyal.Dollar.Girshick.ea.2017,Smith.Kindermans.Ying.ea.2018`。

<!--en:720c7ef6-->
* **Adam 与 AdamW（平方根缩放）**：在噪声主导区间，若某坐标梯度均值为 $\bar{g}$、标准差为 $\sigma / \sqrt{b}$，Adam 会用其 RMS 尺度 $\sqrt{\hat{v}_t} \approx \sigma / \sqrt{b}$ 规范化梯度，得到单步漂移 $-\eta(\sqrt{b}/\sigma)\bar{g}$ 与步幅噪声 $-\eta z$（$z \sim \mathcal{N}(0, 1)$）。由于分母 $\sigma/\sqrt{b}$ 已自带因子 $\sqrt{b/b_0}$，用单个大步匹配 $k = b/b_0$ 个小步的漂移与累积方差要求将 $\eta$ 乘以 $\sqrt{b/b_0}$ :cite:`Malladi.Lyu.Panigrahi.ea.2022`：

<!--en:8470d842-->
一旦 $b$ 超过 $b_{\text{crit}}$，梯度噪声不再主导分母，最优学习率在确定性曲率极限处饱和，不再随 $b$ 继续增长 :cite:`Shallue.Lee.Antognini.ea.2019`。

<!--en:62c64e47-->
## 实验验证：达标步数与缩放规则

<!--en:9e42aae0-->
为了测量达到固定留出损失目标所需的步数 $S(b)$，先定义 `eval_loss` 以 $4{,}096$ 样本为块在验证张量上计算 `ce_loss`：

<!--en:85cfdc94-->
终止封装 `train_to_target` 在 `d2l.train_steps` 内每隔 `eval_every` 步检查 `eval_loss`，返回达到 `target` 时的步数（若耗尽 `max_steps` 则返回 `inf`）：

<!--en:e0019e25-->
先在 `TinyLM`（目标验证损失 $1.9$ 奈特/字节）上从共享初始化出发跨 $b \in \{4, 16, 64, 256\}$ 条序列运行 `train_to_target`，按 $\eta = 0.003\sqrt{b / 64}$ 缩放 Adam 学习率：

<!--en:6937fccb-->
再在 `FashionCNN`（目标损失 $0.35$）上跨 $b \in \{8, 32, 128, 512, 2048\}$ 张图像重复达标步数扫描，在 $b = 512$ 以下按 $\eta = 0.004\sqrt{\min(b, 512)/256}$ 缩放：

<!--en:ab6caecc-->
由于 $S(b) = S_{\min}(1 + b_{\text{crit}}/b)$ 关于 $1/b$ 线性，`fit_steps` 通过加权最小二乘为两个模型提取渐近步数下限 $S_{\min}$ 与实证临界批量大小 $b_{\text{crit}}$：

<!--en:e9818edb-->
将每次运行的样本数 $E(b) = b\,S(b)$ 按 $E_{\min} = b_{\text{crit}} S_{\min}$ 规范化、步数按 $S_{\min}$ 规范化，把两个模型叠加绘制在普适帕累托前沿 :eqref:`eq_steps-examples` 上：

<!--en:f7017527-->
两种架构都落在普适曲线 $(E/E_{\min} - 1)(S/S_{\min} - 1) = 1$ 附近（靠近 $E = E_{\min}$ 的点位于曲线陡壁上，实测步数的微小误差就会让它大幅上下移动），拟合出的临界批量大小对 `TinyLM` 为 $b_{\text{crit}} \sim 100$ 条序列，对 `FashionCNN` 为 $b_{\text{crit}} \sim 200\text{--}400$ 张图像。在 `TinyLM` 上，拟合值与前文测得略低于 $100$ 条序列的双批量估计 $b_{\text{noise}}$ 相符；在 `FashionCNN` 上，拟合值则是约 $100$ 张图像估计值的二至四倍。简单噪声尺度忽略了曲率，因此给出的是 $b_{\text{crit}}$ 的数量级而非精确值。

<!--en:dbd79c7e-->
最后，我们在固定 $12{,}800$ 张图像（$1/5$ 轮）的数据预算下，在 `FashionCNN` 上直接检验线性（$\eta \propto b$）对比平方根（$\eta \propto \sqrt{b}$）学习率缩放规则 :eqref:`eq_lr-rules`。辅助函数 `final_loss_at` 在批量大小 `b` 下运行 `d2l.lr_sweep` 共 `num_examples // b` 步，返回每次运行最后四分之一阶段的均值损失：

<!--en:898e4ff2-->
在带动量（$\beta = 0.9$）的 SGD 下，跨 `sgd_lrs` 将批量大小从 $b = 8$ 放大 $8\times$ 至 $b = 64$，使最优学习率向右平移 $4\text{--}8\times$（$b = 64$ 时最终损失在 $\eta = 0.05$ 与 $0.1$ 之间几乎平齐）：

<!--en:cf749ca5-->
相比之下，在 Adam 下跨 `adam_lrs` 将批量大小从 $b = 2$ 放大 $64\times$ 至 $b = 128$，最优学习率仅右移 $4\text{--}8\times$（$2$ 到 $3$ 个 $2\times$ 网格步），吻合 $\sqrt{64} = 8\times$ 而非 $64\times$：

<!--en:439f8d23-->
### 选取批量大小的实用步骤

<!--en:de13f5a4-->
1. **先喂饱硬件算力**：至少增大 $b$ 直至单步执行时间开始随 $b$ 线性增长（:numref:`sec_sgd`）。

<!--en:23ea1577-->
2. **预热后估计 $b_{\text{noise}}$**：在初始损失骤降之后（例如训练几百步后）测量 `noise_scale`，因为 $b_{\text{noise}}$ 在初始化处可能极小，随后在训练中增长 $1\text{--}2$ 个数量级，正如 `TinyLM` 所见（这正是 GPT-3 :cite:`brown2020language` 等大规模预训练采用批量大小预热攀升的动因）。

<!--en:e9f0228a-->
3. **相对 $b_{\text{crit}} \approx b_{\text{noise}}$ 定位 $b$**：当算力/数据是瓶颈时，选 $b \lesssim 0.3\,b_{\text{crit}}$；当跨并行加速器的挂钟时间是瓶颈时，选 $b \approx b_{\text{crit}}$（此处 $S = 2S_{\min}$ 且 $E = 2E_{\min}$），避免 $b \gg b_{\text{crit}}$。

<!--en:01eccfbd-->
4. **按 :eqref:`eq_lr-rules` 缩放 $\eta$**：在 $b_{\text{crit}}$ 以下，SGD/动量法按 $\eta \propto b$ 缩放，AdamW 按 $\eta \propto \sqrt{b}$ 缩放，并配合线性预热（:numref:`subsec_scheduler-warmup`）。

<!--en:30ac03ff-->
## 小结

<!--en:3bc7148b-->
**梯度噪声尺度** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ 标定了采样噪声功率等于信号功率的批量大小，无需遍历全量数据集，仅凭两个批量大小 $b_{\text{s}} < b_{\text{l}}$ 处的平方梯度范数即可在线估计（:eqref:`eq_sqnorm-bias`）。在调优学习率下，达到目标损失所需的步数 $S(b)$ 与样本数 $E(b) = b\,S(b)$ 围绕拐点 $b_{\text{crit}} \approx b_{\text{noise}}$ 遵循双曲权衡 $S(b)/S_{\min} = 1 + b_{\text{crit}}/b$ 与 $E(b)/E_{\min} = 1 + b/b_{\text{crit}}$，将数据高效的小批量区间（$b \ll b_{\text{crit}}$）与步数饱和的大批量区间（$b \gg b_{\text{crit}}$）分隔开来。在 $b_{\text{crit}}$ 以下，最优学习率对 SGD 与动量法按线性缩放（$\eta \propto b$），对 Adam 与 AdamW 按平方根缩放（$\eta \propto \sqrt{b}$），一旦 $b$ 越过 $b_{\text{crit}}$ 便趋于平缓。

<!--en:2294243a-->
## 练习

<!--en:788c2e66-->
1. **学习率不变时增大批量大小**。利用 :eqref:`eq_noisy-step` 与 :eqref:`eq_best-step` 证明：若将 $\eta$ 固定在 $\eta_0 = \eta_{\text{opt}}(b_0)$ 而把批量大小增至 $b > b_0$，单步保证降幅仅提高 $2 - (1 + b_{\text{noise}}/b)/(1 + b_{\text{noise}}/b_0) < 2$ 倍，即便 $b \to \infty$ 也绝不会超过两倍。
   :exlabel:`ex_batch-size-fixed-rate`

<!--en:6bb1aa02-->
1. **时间最优对比算力最优批量大小**。若批量大小 $b$ 的单步挂钟耗时为 $t(b) = t_0(1 + b/b_{\text{sat}})$，利用 :eqref:`eq_steps-examples` 推导最小化总挂钟时间 $T(b) = t(b)S(b)$ 的批量大小 $b^\star$，并计算其数据额外开销 $E(b^\star)/E_{\min}$。
   :exlabel:`ex_batch-size-time-optimal-compute-optimal`

<!--en:6b6b083c-->
1. [code] **信号与噪声随训练的演化**。修改 `noise_scale` 使其分别返回 $\operatorname{tr}\boldsymbol{\Sigma}$、$\|\nabla f\|^2$ 及其比值 $b_{\text{noise}}$，在 `TinyLM` 的第 $0, 25, 50, 100, 200, 500, 1000, 2000, 3000$ 步追踪三者，验证 $b_{\text{noise}}$ 的 $100\times$ 增长主要由信号 $\|\nabla f\|^2$ 下降而非 $\operatorname{tr}\boldsymbol{\Sigma}$ 上升驱动。
   :exlabel:`ex_batch-size-noise-scale-over-training`

<!--en:718b1d9a-->
1. [code] **越过临界批量大小继续缩放**。将 :numref:`subsec_batch-size-steps` 的 `TinyLM` 达标步数扫描扩展至 $b = 1{,}024$，对比继续按平方根规则 $\eta \propto \sqrt{b}$ 缩放与将 $\eta$ 封顶于 $b = 256$ 处的取值，解释为何越过 $b_{\text{crit}}$ 后继续放大 $\eta$ 会损害收敛。
   :exlabel:`ex_batch-size-past-elbow`

<!--en:27eaf5d4-->
[讨论](https://d2l.discourse.group/t/36765)

<!--en:d8dc56bb-->
批量大小、梯度噪声尺度与临界批量大小<br>**信号对比噪声功率 · 双批量估计量 · 步数–样本帕累托前沿 · 临界批量大小 · 线性与 √b 学习率规则**

<!--en:b719757b-->
::: {.slide title="何时将批量大小翻倍能让步数减半？"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:ad38c601-->
- **小批量（$b: 4 \to 16$，$4\times$）**：噪声主导；求平均削减采样方差 $\operatorname{tr}(\boldsymbol{\Sigma})/b$，在几乎恒定的数据开销（$\approx 1.1\text{--}1.3\times E(4)$）下将步数减少 **$\approx 3\times$**。

<!--en:43fbae7a-->
- **大批量（$b: 64 \to 256$，$4\times$）**：曲率主导；小批量梯度已逼近 $\nabla f$，仅减少 **$\approx 2\times$** 步数，却使数据与 FLOP 开销翻倍。

<!--en:96eb71f5-->
- **拐点（$b_{\text{crit}} \approx b_{\text{noise}}$）**：由梯度噪声尺度 $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ 主导（McCandlish 等，2018）。

<!--en:263794ad-->
::: {.slide title="信号功率、噪声功率与梯度噪声尺度"}

<!--en:797916de-->
[小批量的信噪比]{.kicker}

<!--en:4195f4ab-->
- **期望平方范数分解**：
  $$\mathbb{E}\big[\|\hat{\mathbf{g}}_b\|^2\big] = \underbrace{\|\nabla f\|^2}_{\text{Signal power}} + \underbrace{\frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}}_{\text{Noise power}}$$

<!--en:fe05393a-->
- **简单梯度噪声尺度**：噪声功率等于信号功率时的批量大小：
  $$b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$$

<!--en:743d8572-->
- 当 $b \ll b_{\text{noise}}$ 时，$\hat{\mathbf{g}}_b$ 主要是采样噪声；当 $b \gg b_{\text{noise}}$ 时，$\hat{\mathbf{g}}_b \approx \nabla f$。

<!--en:07aa677e-->
::: {.slide title="无需遍历全量数据的双批量 b_noise 估计量"}

<!--en:027e1295-->
[在线噪声尺度估计]{.kicker}

<!--en:19b86129-->
- 直接计算 $\|\nabla f\|^2$ 需要完整遍历一次数据集。

<!--en:754f274c-->
- 取而代之，在两个小批量大小 $b_{\text{s}} < b_{\text{l}}$ 处测量平均平方梯度范数 $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$，求解 $2 \times 2$ 线性方程组 $N_b = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$：
  $$\operatorname{tr}\boldsymbol{\Sigma} \approx \frac{N_{b_{\text{s}}} - N_{b_{\text{l}}}}{1/b_{\text{s}} - 1/b_{\text{l}}}$$

<!--en:add7615f-->
- 进而信号范数为 $\|\nabla f\|^2 \approx \frac{b_{\text{l}} N_{b_{\text{l}}} - b_{\text{s}} N_{b_{\text{s}}}}{b_{\text{l}} - b_{\text{s}}}$。例如若 $N_{16} = 0.50$ 且 $N_{2048} = 0.103$，则 $\operatorname{tr}\boldsymbol{\Sigma} \approx 6.4$、$\|\nabla f\|^2 \approx 0.10$、$b_{\text{noise}} \approx 64$。

<!--en:713ef73f-->
::: {.slide title="TinyLM 训练过程中 b_noise 如何增长"}

<!--en:1494161b-->
[噪声尺度的动态演化]{.kicker}

<!--en:cb84686c-->
- 在 `TinyLM`（$b_{\text{s}} = 8, b_{\text{l}} = 256$ 条序列）经 $500$ 步 Adam（$\eta = 3 \times 10^{-3}$）前后测量 `noise_scale`：
  - **初始化处（第 0 步）**：$b_{\text{noise}} \approx 2$ 条序列。由于每个未训练窗口都需要相同的全局字节频次调整，相干信号 $\|\nabla f\|^2$ 极大。
  - **第 500 步后**：随着 $\|\nabla f\|^2$ 下降而序列间分歧 $\operatorname{tr}\boldsymbol{\Sigma}$ 持续存在，$b_{\text{noise}}$ 暴增 **$>30\times$ 至 $\sim 50\text{--}150$ 条序列**。

<!--en:aa9de17e-->
::: {.slide title="噪声下的最优步长与单步进展"}

<!--en:8d7a0212-->
[含噪下降上界]{.kicker}

<!--en:0088a06a-->
- **含噪 $L$-光滑下降上界**：
  $$\mathbb{E}[f(\mathbf{x} - \eta\hat{\mathbf{g}}_b)] - f(\mathbf{x}) \le -\eta\|\nabla f\|^2 + \frac{L}{2}\eta^2\|\nabla f\|^2\Big(1 + \frac{b_{\text{noise}}}{b}\Big)$$

<!--en:622e330d-->
- **最优步长与单步降幅**：
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)}, \quad \Delta f_{\text{opt}}(b) = \frac{\|\nabla f\|^2}{2L\,(1 + b_{\text{noise}}/b)}$$

<!--en:f02ba678-->
- 在 $b = b_{\text{noise}}$ 处，$\eta_{\text{opt}}$ 与 $\Delta f_{\text{opt}}$ 均恰好等于全批量（$b \to \infty$）值的**一半**。

<!--en:f3a41488-->
::: {.slide title="步数–数据帕累托前沿与临界批量大小"}

<!--en:7bcf4b44-->
[普适权衡定律]{.kicker}

<!--en:b548adb0-->
- **步数 $S(b)$ 对比样本数 $E(b) = b\,S(b)$（$E_{\min} = b_{\text{crit}}S_{\min}$）**：
  $$\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}, \qquad \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$$

<!--en:b8c8314d-->
- **小批量（$b = 0.1\,b_{\text{crit}}$）**：$11\,S_{\min}$ 步，仅耗 $1.10\,E_{\min}$ 数据。

<!--en:4d16c020-->
- **临界拐点（$b = b_{\text{crit}}$）**：均衡点 **$2\,S_{\min}$ 步与 $2\,E_{\min}$ 数据**。

<!--en:13532b42-->
- **过大批量（$b = 10\,b_{\text{crit}}$）**：比 $b_{\text{crit}}$ 省 $<50\%$ 步数，数据账单却暴涨 $5.5\times$（$11\,E_{\min}$）。

<!--en:cfd6e915-->
::: {.slide title="为何 SGD 在 b_crit 以下采用线性缩放（η ∝ b）"}

<!--en:7a9e2359-->
[非规范化优化器的线性缩放规则]{.kicker}

<!--en:59405d5a-->
- **小批量极限（$b \ll b_{\text{noise}}$）**：
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)} \approx \frac{b}{L\,b_{\text{noise}}} \implies \eta(b) = \frac{b}{b_0}\eta_0$$

<!--en:31a689fa-->
- **轨迹与噪声下限等价（Goyal 等，2017）**：$(\eta_0, b_0)$ 下的 $k = b/b_0$ 个小步等价于 $(k\eta_0, kb_0)$ 下的一个大步，同时保持 $\eta/b$（及超额损失 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$）恒定。

<!--en:f36d7d5d-->
- **超过 $b_{\text{crit}}$ 后饱和**：对 $b \gg b_{\text{crit}}$，$\eta_{\text{opt}} \to 1/L$；越过 $b_{\text{crit}}$ 继续线性缩放会突破 $\eta < 2/L$。

<!--en:75643f1f-->
::: {.slide title="为何 Adam 在 b_crit 以下采用平方根缩放（η ∝ √b）"}

<!--en:03b6e839-->
[自适应优化器的平方根缩放规则]{.kicker}

<!--en:d2a0edf1-->
为何 **Adam / AdamW** 在噪声主导区间需要**平方根缩放** $\eta(b) = \sqrt{b/b_0}\,\eta_0$ 而非线性缩放（Malladi 等，2022）？

<!--en:253ba539-->
- 考虑某坐标的小批量梯度：真实均值 $\bar{g}$、采样噪声 $z\,\frac{\sigma}{\sqrt{b}}$（$z \sim \mathcal{N}(0, 1)$），且 $\frac{\sigma}{\sqrt{b}} \gg |\bar{g}|$。

<!--en:d16b6c14-->
- **Adam 的分母已随 $\sqrt{b}$ 缩放**：由于 $\sqrt{\hat{v}_t} \approx \sqrt{\bar{g}^2 + \sigma^2/b} \approx \frac{\sigma}{\sqrt{b}}$，除以 $\sqrt{\hat{v}_t}$ 已自动将信号漂移放大 $\sqrt{b}$ 倍：
  $$\Delta x_t \approx -\eta\,\frac{\bar{g} + z\,\sigma/\sqrt{b}}{\sigma/\sqrt{b}} = \underbrace{-\eta\,\frac{\sqrt{b}}{\sigma}\,\bar{g}}_{\text{Deterministic drift}} \;-\; \underbrace{\eta\,z}_{\text{Unit-variance step noise}}$$

<!--en:d180120e-->
- **用 $1$ 个大步匹配 $k = b/b_0$ 个小步**：$(\eta_0, b_0)$ 下 $k$ 个小步的累积漂移为 $k \cdot \eta_0\frac{\sqrt{b_0}}{\sigma}\bar{g}$，累积噪声方差为 $k\,\eta_0^2$。批量大小 $b = k b_0$ 的单步同时匹配**累积漂移与累积方差**当且仅当：
  $$\eta(b) = \sqrt{k}\,\eta_0 = \sqrt{\frac{b}{b_0}}\;\eta_0$$

<!--en:5ffde008-->
::: {.slide title="TinyLM 上的实证达标步数缩放"}

<!--en:ea2b44d4-->
[语言模型扫描]{.kicker}

<!--en:5814ab3c-->
- 用 Adam（$\eta = 0.003\sqrt{b/64}$）跨 $b \in \{4, 16, 64, 256\}$ 条序列训练 `TinyLM` 至留出验证损失 $1.9$ 奈特：
  - **$b = 4 \to 16$（$4\times$）**：步数下降约 **$3\times$**（$\approx 4{,}000 \to 1{,}200$），紧贴完美缩放虚线（$S \propto 1/b$）。
  - **$b = 64 \to 256$（$4\times$）**：随着 $b$ 越过 $b_{\text{crit}} \sim 100$，步数仅下降约 **$2\times$**（$\approx 430 \to 215$），已处理总序列数翻倍（$\approx 27{,}000 \to 55{,}000$）。

<!--en:0946aceb-->
::: {.slide title="FashionCNN 上的实证达标步数缩放"}

<!--en:e864ea36-->
[图像分类器扫描]{.kicker}

<!--en:2a3e27f0-->
- 用 Adam 跨 $b \in \{8, 32, 128, 512, 2048\}$ 张图像训练 `FashionCNN` 至损失 $0.35$：
  - **$b = 8 \to 32 \to 128$**：步数近乎线性缩减（从 $2{,}300\text{--}3{,}000$ 步降至约 $700$ 再降至约 $240$），总样本开销缓慢上升（$\sim 19{,}000\text{--}32{,}000$ 张图像）。
  - **$b = 512 \to 2{,}048$（$4\times$）**：仅省约三分之一（$\approx 120 \to 80$）步数，数据账单却几乎增至三倍，达 $163{,}840$ 张图像。

<!--en:252d2a8d-->
::: {.slide title="按 1/b 最小二乘拟合 S_min 与 b_crit"}

<!--en:cafa72dc-->
[提取临界批量大小]{.kicker}

<!--en:353e1abf-->
- 由于 $S(b) = S_{\min}\!\left(1 + \frac{b_{\text{crit}}}{b}\right) = S_{\min} + (S_{\min}b_{\text{crit}})\frac{1}{b}$ 关于 $1/b$ 线性，加权线性回归可直接从步数提取两条渐近线：
  - **截距**：最小全批量步数下限 $S_{\min}$。
  - **斜率 / 截距**：实证临界批量大小 $b_{\text{crit}}$。

<!--en:af54f005-->
- 拟合值（`TinyLM` 约 $b_{\text{crit}} \sim 80\text{--}110$ 条序列、`FashionCNN` 约 $b_{\text{crit}} \sim 200\text{--}350$ 张图像）与双批量梯度噪声估计量 $b_{\text{noise}}$ 处于同一数量级。

<!--en:8f8f847c-->
::: {.slide title="坍缩至普适规范化帕累托曲线"}

<!--en:0bdf4442-->
[步数对比样本前沿]{.kicker}

<!--en:6714c7de-->
- 在 $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}$ 与 $\frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$（$E_{\min} = b_{\text{crit}}S_{\min}$）间消去 $b / b_{\text{crit}}$，得与架构无关的双曲线：
  $$\left(\frac{E}{E_{\min}} - 1\right)\left(\frac{S}{S_{\min}} - 1\right) = 1$$

<!--en:242f807a-->
- 用各自拟合的 $(S_{\min}, E_{\min})$ 重缩放 `TinyLM` 与 `FashionCNN`，两个模型重合到同一条曲线上：
  - **左上支（$b \ll b_{\text{crit}}$）**：数据高效（$E \approx E_{\min}$），串行步数多。
  - **拐点（$b = b_{\text{crit}}$）**：$(2E_{\min}, 2S_{\min})$。
  - **右下支（$b \gg b_{\text{crit}}$）**：步数饱和（$S \approx S_{\min}$），数据开销暴涨。

<!--en:2f9104b8-->
::: {.slide title="验证 SGD 的线性缩放规则（η ∝ b）"}

<!--en:e4d53194-->
[FashionCNN 上的带动量 SGD]{.kicker}

<!--en:dd7a785c-->
- 在固定 $E = 12{,}800$ 张图像（$1/5$ 轮）数据预算下，于 $b = 8$（$1{,}600$ 步）与 $b = 64$（$200$ 步）处跨 $2$ 倍步进学习率网格扫描带动量 SGD（$\beta = 0.9$）：
  - 将批量大小放大 **$8\times$（$8 \to 64$）**，U 形损失曲线及其最优学习率向右平移 **$4\text{--}8\times$**（$0.0125 \to 0.05\text{--}0.10$）。
  - 迁至 $b = 64$ 时若将 $\eta$ 留在 $0.0125$ 不缩放，会令 $200$ 步运行预算严重不足。

<!--en:4739626c-->
::: {.slide title="验证 Adam 的平方根规则（η ∝ √b）"}

<!--en:83198386-->
[FashionCNN 上跨 64× 批量增长的 Adam]{.kicker}

<!--en:362b9bed-->
- 在同样 $12{,}800$ 图像预算下，于 $13$ 点 $2$ 倍步进网格上将 Adam 的批量大小放大 **$64\times$（$b = 2 \to 128$）**：
  - **不缩放（$1\times$）**：$b = 128$ 处 $\eta$ 小了 $4\text{--}8\times$，损失差约 $0.1$ 奈特。
  - **平方根规则（$\sqrt{64} = 8\times = 2^3$，右移 $+3$ 格）**：恰好落在实证最优点（$\eta = 0.0064$）或其一格之内。
  - **线性规则（$64\times = 2^6$，右移 $+6$ 格）**：越冲撞上不稳定右壁：三者中损失最差，在此速率或再高一格处损失停在 $\log 10 \approx 2.3$，网络毫无学习。

<!--en:c8d6d134-->
::: {.slide title="动态批量攀升与实用选择方案"}

<!--en:f3151170-->
[工程手册]{.kicker}

<!--en:edf89931-->
- **为何训练中逐步攀升 $b$**？由于 $b_{\text{noise}}$ 从第 0 步到训练中期可增长 $10\text{--}100\times$，前沿训练运行会动态攀升 $b$（如 Llama 3：$4\text{M} \to 16\text{M}$ 词元）。

<!--en:0ab6a809-->
- **四步选择规程**：
  1. 设 $b \ge b_{\text{sat}}$ 填满 GPU Tensor Core 张量算力。
  2. 在第 $300\text{--}500$ 步测量预热后的 $b_{\text{noise}}$。
  3. 算力受限选 $b \lesssim 0.3\,b_{\text{crit}}$，挂钟受限选 $b \approx b_{\text{crit}}$。
  4. 配合线性预热，按 $\eta \propto b$（SGD）或 $\eta \propto \sqrt{b}$（AdamW）缩放学习率。

<!--en:7427cffb-->
::: {.slide title="概念自测：双批量估计量与缩放规则"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:c6382487-->
为以下各批量大小场景求出定量预测：

<!--en:644e8189-->
1. **双批量估计量**：在第 $500$ 步，于 $b_{\text{s}} = 10$ 与 $b_{\text{l}} = 100$ 处测得平均平方梯度范数 $N_{10} = 1.0$ 与 $N_{100} = 0.19$。$\operatorname{tr}\boldsymbol{\Sigma}$、$\|\nabla f\|^2$ 与 $b_{\text{noise}}$ 分别是多少？

<!--en:ce4492b4-->
2. **在 $b_{\text{crit}}$ 附近增加 GPU**：`TinyLM` 在 $b = 64$、$\eta = 3 \times 10^{-3}$ 下用 AdamW 训练，已知 $b_{\text{crit}} = 100$。若跨两块 GPU 将批量大小翻倍至 $b = 128$，平方根规则推荐多大学习率？步数 $S(b)$ 缩小多少倍？总数据量 $E(b)$ 增加多少倍？

<!--en:3e4d835d-->
3. **为何大 $b$ 必须预热**：若训练中期 $b_{\text{crit}} = 256$，为何不能在第 $t = 1$ 步就不加预热地直接施加放大 $\sqrt{256/16} = 4\times$ 的学习率？

<!--en:557b98b6-->
**答案**：

<!--en:1fcd5d43-->
1. $\operatorname{tr}\boldsymbol{\Sigma} = \frac{1.0 - 0.19}{1/10 - 1/100} = \frac{0.81}{0.09} =$ **$9.0$**；$\|\nabla f\|^2 = 0.19 - \frac{9.0}{100} =$ **$0.10$**；**$b_{\text{noise}} = \frac{9.0}{0.10} = 90$**。

<!--en:1f81038b-->
2. 平方根缩放给出 **$\eta = \sqrt{2} \times 3 \times 10^{-3} \approx 4.24 \times 10^{-3}$**。步数缩小 $\frac{1 + 100/64}{1 + 100/128} = \frac{2.5625}{1.78125} \approx$ **$1.44\times$**（跨 2 块 GPU 耗时为原挂钟时间的 $69\%$），同时总处理数据量增至 $\frac{1 + 128/100}{1 + 64/100} = \frac{2.28}{1.64} \approx$ **$1.39\times$（$+39\%$ 数据）**。

<!--en:b41602a6-->
3. 在第 $t = 0$ 步，$b_{\text{noise}}(0) \approx 2 \ll 256$，因此 $b = 256$ 初期深处曲率主导区间（$b \gg b_{\text{noise}}(0)$），放大 $4\times$ 的学习率会突破初始稳定性上限。

<!--en:c660a564-->
::: {.slide title="小结：梯度噪声尺度与临界批量大小"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:70ad3065-->
| 量 / 定律 | 数学公式 | 区间 / 缩放表现 | 实践启示 |

<!--en:0802a335-->
| **小批量平方范数** | $\mathbb{E}\|\hat{\mathbf{g}}_b\|^2 = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$ | 信号功率 $+\; 1/b$ 噪声功率 | 仅凭两个批量大小 $b_{\text{s}} < b_{\text{l}}$ 即可估计 $\operatorname{tr}\boldsymbol{\Sigma}$ 与 $\|\nabla f\|^2$ |

<!--en:69e5acbb-->
| **梯度噪声尺度** | $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$ | 随 $\|\nabla f\|^2$ 下降在训练中可增 $10\text{--}100\times$ | 临界批量大小 $b_{\text{crit}}$ 的无海森预测器 |

<!--en:0110c915-->
| **步数–数据帕累托曲线** | $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b},\; \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ | 普适双曲线 $(E/E_{\min}-1)(S/S_{\min}-1) = 1$ | $b = b_{\text{crit}}$ 处 $S = 2S_{\min}$ 且 $E = 2E_{\min}$；超过 $b_{\text{crit}}$ 后收益递减 |

<!--en:ed60f0a8-->
| **SGD 学习率缩放** | $\eta(b) = \frac{b}{b_0}\,\eta_0$（$b \ll b_{\text{crit}}$） | 在 $b_{\text{crit}}$ 前线性增长，随后在 $1/L$ 处饱和 | 恒定噪声下限 $\eta/b$ 下用 $1$ 大步匹配 $k$ 小步 |

<!--en:9dab49bd-->
| **AdamW 学习率缩放** | $\eta(b) = \sqrt{\frac{b}{b_0}}\,\eta_0$（$b \ll b_{\text{crit}}$） | 平方根增长，因 $\sqrt{\hat{v}_t} \approx \sigma/\sqrt{b}$ 已自带 $\sqrt{b}$ | 配合线性预热（或批量大小攀升）应对极小的初始 $b_{\text{noise}}(0)$ |
