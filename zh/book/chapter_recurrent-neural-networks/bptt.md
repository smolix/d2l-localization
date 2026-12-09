<!--en:7c88427c-->
# 通过时间反向传播

<!--en:b330af27-->
我们在 :numref:`sec_rnn-scratch` 中的 RNN 语言模型实验留下了两项醒目的实证发现：缺少梯度裁剪时，大多数训练运行都会失稳；启用裁剪后，训练收敛稳健，但学得的模型仅利用了 32 词元上下文窗口中的最后几个词元。这两种现象共享完全相同的数学根源。由于循环网络在每个时间步都施加同一个权重矩阵，沿序列反向传播的任意梯度在每一步都会乘以一个状态雅可比矩阵。跨越许多时间步后，这些因子像复利一样连乘累积，使梯度按几何级数放大或缩小。

<!--en:fd67a699-->
哪怕是最简单的标量递推 $h_t = w_\textrm{h} h_{t-1} + x_t$ 也能说清其中缘由：展开可得 $h_t = \sum_{s \leq t} w_\textrm{h}^{t-s} x_s$，于是 $\partial h_t / \partial h_{t-k} = w_\textrm{h}^k$。跨越 40 步时，$w_\textrm{h} = 0.9$ 会把梯度压到 $0.9^{40} \approx 0.015$，而 $w_\textrm{h} = 1.1$ 会将其放大到 $1.1^{40} \approx 45$。梯度爆炸会立刻破坏优化稳定性，迫使我们裁剪更新步；梯度消失则更隐蔽却更具破坏性，它不断衰减来自遥远词元的误差信号，使模型无从学习长程依赖。

<!--en:0e1ad48c-->
计算 RNN 的梯度并不需要新的微分算法：只需将循环沿时间展开为权重共享的深层前馈网络，再应用标准反向传播（:numref:`sec_backprop`）——这一过程称为*通过时间反向传播*（BPTT）:cite:`Werbos.1990`。下文直接以矩阵形式推导反向递推，在 :numref:`sec_rnn-scratch` 训练好的 RNN 内实测梯度究竟能传多远，并探讨截断通过时间反向传播。

<!--en:599549e0-->
## 梯度消失与梯度爆炸

<!--en:aad65e67-->
考虑沿 $T$ 个时间步展开、共享循环参数且平均序列损失为 $L = \frac{1}{T}\sum_{t=1}^T l(\mathbf{y}_t, \mathbf{o}_t)$ 的 RNN。反向传播处理权重共享的方式，是将同一权重矩阵在所有时间步收到的局部梯度贡献相加。为了清晰看透反向传播的结构，我们取 :numref:`sec_rnn` 中的 RNN，暂时省略偏置与 $\tanh$ 非线性（稍后立刻恢复 $\tanh$）。对含 $b$ 条序列、单步输入 $\mathbf{X}_t \in \mathbb{R}^{b\times d}$ 的小批量，线性 RNN 计算

<!--en:c8d44cc2-->
其中 $\mathbf{W}_\textrm{xh}\in\mathbb{R}^{d\times h}$、$\mathbf{W}_\textrm{hh}\in\mathbb{R}^{h\times h}$、$\mathbf{W}_\textrm{hq}\in\mathbb{R}^{h\times q}$。:numref:`fig_rnn_bptt` 描绘了该网络展开三个时间步的计算图，灰色为前向传播，红色为反向传播。

<!--en:cc9edc8c-->
![沿三个时间步展开的线性 RNN 前向传播（灰）与反向传播（红）。除最后一步外，到达每个隐藏状态的梯度都是两条红箭头之和：一条来自自身输出（经 $\mathbf{W}_\textrm{hq}^\top$），另一条来自下一状态（经 $\mathbf{W}_\textrm{hh}^\top$）。](../img/mdl-rnn-bptt.svg)

<!--en:483c38e1-->
记 $\mathbf{G}_t = \partial L/\partial \mathbf{H}_t$ 为总损失关于 $\mathbf{H}_t$ 的梯度。由于 $\mathbf{H}_t$ 同时流入当前输出 $\mathbf{O}_t$ 与下一隐藏状态 $\mathbf{H}_{t+1}$，且穿过右乘操作的反向传播会乘以转置权重矩阵（:numref:`sec_backprop`），$\mathbf{G}_t$ 满足反向递推

<!--en:73cf4fb4-->
对应于 :numref:`fig_rnn_bptt` 中指向每个隐藏状态的两条红色箭头。将 :eqref:`eq_bptt_partial_L_ht_recur` 从 $\mathbf{G}_T$ 一路向后展开至 $\mathbf{G}_t$，即得

<!--en:8dd8a3d1-->
由此可见，未来第 $j$ 步的损失通过 $\mathbf{W}_\textrm{hh}^\top$ 的 $k^\textrm{th}$ 次幂传回 $k = j - t$ 步之前的状态（对一般非线性转移 $\mathbf{H}_t = g(\mathbf{H}_{t-1}, \mathbf{X}_t, \mathbf{W}_\textrm{hh})$，该矩阵幂替换为 $j - t$ 个中间状态雅可比矩阵的乘积 $\prod_{i=t+1}^j \partial \mathbf{H}_i / \partial \mathbf{H}_{i-1}$）。一旦单趟反向扫描算出 $\mathbf{G}_1, \ldots, \mathbf{G}_T$，参数梯度只需对每步的一个外积求和：

<!--en:d041f7cf-->
正如 :numref:`subsec_lin-alg-eigenvalues` 与 :numref:`sec_numerical_stability` 所示，矩阵取 $k^\textrm{th}$ 次幂会将每个特征向量缩放 $\lambda^k$ 倍。记 $\rho$ 为 $\mathbf{W}_\textrm{hh}$ 的*谱半径*（最大 $|\lambda|$），$(\mathbf{W}_\textrm{hh}^\top)^k$ 的范数渐近按 $\rho^k$ 缩放：当 $\rho < 1$ 时，远步贡献呈指数消失；当 $\rho > 1$ 时，则呈指数爆炸。恢复 $\tanh$ 激活后，每步反向梯度在乘以 $\mathbf{W}_\textrm{hh}^\top$ 前还要按元素乘以局部导数 $1 - \mathbf{H}_t^2 \in (0, 1]$。由于 $1 - h^2 \leq 1$，$\tanh$ 绝不会放大梯度，且每当隐藏单元在 $\pm 1$ 附近饱和时就会强力把梯度拉向消失；不过，当 $\mathbf{W}_\textrm{hh}$ 很大且激活停留在零附近时，梯度仍可能爆炸。

<!--en:7c396b80-->
下面实测 :numref:`sec_rnn-scratch` 训练好的语言模型内部究竟发生了什么。先加载 32 词元窗口的 `TimeMachine` 数据集。

<!--en:5361699a-->
接着实例化从零实现的循环语言模型 `RNNLMScratch`，嵌入维度 $d = 512$、隐藏维度 $h = 128$ 并启用暂退法。

<!--en:d30b4af5-->
以学习率 `lr=4` 与全局梯度裁剪 `gradient_clip_val=1` 训练 `model` 10 轮。

<!--en:a1dd3f4d-->
为了在更长视界上探测梯度流动，我们随机抽取 256 段长度为 $L = 64$（训练窗口的两倍）的验证片段 `seqs` 及其后续目标词元 `targets`。

<!--en:5ad30106-->
现在在 `seqs` 上运行 `model.rnn` 前向传播，收集全部 64 步的隐藏状态 `H`、末步的 `logits` 以及权重矩阵 `W_hh` 和 `W_hq`。

<!--en:a90e6313-->
从末步损失梯度 $\partial L_L / \partial \mathbf{O}_L = \textrm{softmax}(\mathbf{O}_L) - \mathbf{Y}_L$ 出发，按 $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_\textrm{hh}^\top$ 沿时间反向递推，并绘制相对梯度范数 $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ 的几何平均随滞后 $k$ 的变化曲线。

<!--en:ba77ea2b-->
尽管训练好的 $\mathbf{W}_\textrm{hh}$ 谱半径接近 $1.8$（在纯线性递推中早已爆炸），实际梯度却迅速消失：大约 8 步内就跌破初始范数的 1%，跨越 32 个词元后缩至十亿分之几。每回传一步仅保留略超一半的梯度范数（滞后 8 处打印值对应 $0.008^{1/8} \approx 0.55$），与谱半径乘以平均 $\tanh$ 导数的粗略估计 $1.8 \times 0.27 \approx 0.5$ 十分接近。这一衰减与 :numref:`sec_rnn-scratch` 中逐位置验证损失在两三个上下文词元后走平的现象一致，但并不足以证明梯度消失是唯一原因：在滞后 2 和 4 处梯度仍保留约三分之一与十分之一的幅值（SGD 日常就能穿透这种衰减），且 :numref:`sec_rnn-scratch` 的 Kneser–Ney 计数根本不用梯度却在相同上下文长度处饱和。不过，这种衰减确实排除了模型从更远处词元学习的可能——无论数据中蕴含多少长程信息。

<!--en:60d339e6-->
### 应对梯度爆炸与梯度消失

<!--en:0742aa08-->
梯度爆炸与梯度消失需要截然不同的对策。梯度爆炸威胁在单次过大更新中毁掉参数，因此全局梯度裁剪（:numref:`sec_rnn`）提供了简洁护栏——但将整个梯度和 :eqref:`eq_bptt_partial_L_ht` 乘以同一标量绝不会改变远滞后与近滞后的*相对*权重。克服梯度消失必须改造递推本身，使状态雅可比沿记忆方向保持接近单位阵：要么采用*门控*循环单元（如 LSTM 与 GRU），以可学习门控维护加性记忆通道；要么采用*结构化线性递推*与状态空间模型，去掉状态非线性并将特征值约束在单位圆附近。这两大架构家族将在 :numref:`chap_modern_rnn` 中展开。

<!--en:412f1bb0-->
## 截断通过时间反向传播

<!--en:7d0508f3-->
在含 $T$ 个词元的完整语料上计算 :eqref:`eq_bptt_partial_L_ht_recur`，需要在内存中保留全部 $T$ 个前向隐藏状态，并为单次参数更新遍历全部 $T$ 步。*截断通过时间反向传播*将长序列流切分为固定长度 $T_0$ 的片段，并在每个片段边界中止反向传播，从而限制单次更新的显存与计算开销（:numref:`fig_truncated_bptt`）。

<!--en:172987d3-->
![词元序列上的完整与截断通过时间反向传播。两者执行相同的前向传播（灰）。完整反向传播沿整条序列回传梯度（红）。截断版本将序列切为四词元片段，并在边界分离状态：状态数值传入下一片段，但梯度不再跨界回传。](../img/mdl-rnn-truncated-bptt.svg)

<!--en:e641541f-->
无论每个窗口重置 $\mathbf{H}_0 = \mathbf{0}$（如 :numref:`sec_rnn-scratch`），还是将前一片段的末态从计算图中*分离*（detach）后向后传递（如 :numref:`fig_truncated_bptt`），梯度都绝不跨越片段边界，强行施加了至多 $T_0$ 步的硬学习视界 :cite:`Jaeger.2002`。然而在朴素 RNN 中，梯度消失大约在 8 步后就已掐断反向信号——远在 32 词元窗口内部——因此单纯拉长窗口无法拓展模型的有效记忆。

<!--en:30ac03ff-->
## 小结

<!--en:2a0b99a0-->
通过时间反向传播对展开的 RNN 施加标准反向传播，按 :eqref:`eq_bptt_partial_L_ht_recur` 逆向传递损失灵敏度，并跨时间步累加参数梯度（:eqref:`eq_bptt_param_grads`）。由于回传 $k$ 步的梯度连乘 $k$ 个状态雅可比——在线性 RNN 中简化为 $(\mathbf{W}_\textrm{hh}^\top)^k \sim \rho^k$——梯度在 $\rho > 1$ 时爆炸、在 $\rho < 1$ 时消失。引入 $\tanh$ 后每步再乘以 $1 - \mathbf{H}_t^2 \in (0, 1]$，致使我们训练好的 RNN 尽管 $\rho \approx 1.8$，梯度仍在约 8 步内跌破 1%。梯度裁剪遏制爆炸尖峰，截断 BPTT 限制单次更新的显存与计算，而要让梯度跨越长视界存活，必须借助 :numref:`chap_modern_rnn` 中的架构革新。

<!--en:2294243a-->
## 练习

<!--en:2e4e3622-->
1. **手工推导反向传播**。`RNNScratch`（:numref:`sec_rnn-scratch`）的一步计算为
   $$\mathbf{H}_t = \tanh(\mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}} + \mathbf{b}_\textrm{h}).$$
   设 $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ 为来自后续步骤及当前步 $t$ 输出的梯度。
    1. 将该步对 $\partial L / \partial \mathbf{W}_{\textrm{xh}}$、$\partial L / \partial \mathbf{W}_{\textrm{hh}}$、$\partial L / \partial \mathbf{b}_\textrm{h}$ 和 $\partial L / \partial \mathbf{H}_{t-1}$ 的贡献表示为 $\mathbf{G}_t$、$\mathbf{X}_t$、$\mathbf{H}_t$、$\mathbf{H}_{t-1}$ 与 $\mathbf{W}_{\textrm{hh}}$ 的函数。
    1. 将第 $t-1$ 步的输出贡献与对 $\partial L / \partial \mathbf{H}_{t-1}$ 的贡献相加，即得 $\mathbf{G}_{t-1}$ 的递推式。证明去掉 $\tanh$ 与偏置后该式退化为 :eqref:`eq_bptt_partial_L_ht_recur`，并指出 $\tanh$ 在每步引入的因子。同时说明参数梯度如何跨窗口的全部 $T$ 步累加，并与 :eqref:`eq_bptt_param_grads` 对比。

    *改编自 CMU 11-785，[Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf)。*
   :exlabel:`ex_bptt-backward-pass-hand`

<!--en:d6b83c5d-->
1. **幂迭代与方向对齐**。设 $\mathbf{M} \in \mathbb{R}^{h \times h}$ 为对称矩阵，特征值 $\lambda_i$ 与特征向量 $\mathbf{v}_i$（$i = 1, \ldots, h$）按 $|\lambda_i| \geq |\lambda_{i+1}|$ 排序。
    1. 证明 $\mathbf{M}^k$ 具有相同特征向量且特征值为 $\lambda_i^k$。
    1. 证明对元素独立服从标准正态分布的随机向量 $\mathbf{x} \in \mathbb{R}^h$，随着 $k$ 增大，$\mathbf{M}^k \mathbf{x}$ 逐渐与 $\mathbf{v}_1$ 对齐。写出所需的特征值条件，并说明对齐在何种意义下成立。
    1. 除范数变化之外，这对 RNN 的梯度 :eqref:`eq_bptt_partial_L_ht` 意味着什么？

<!--en:1eb79e18-->
1. [code] **代码实现反向传播**。● 按 :numref:`sec_rnn-scratch` 在 `d2l.TimeMachine` 上训练 `d2l.RNNLMScratch`。利用练习 :exref:`ex_bptt-backward-pass-hand` 的单步梯度与递推公式，仅用张量运算实现其 `RNNScratch` 单元跨完整窗口的反向传播，起点为损失关于 logit 的梯度（:numref:`subsec_softmax_and_derivatives`）。在一个训练小批量上运行，并将算得的 `W_xh`、`W_hh` 与 `b_h` 梯度与自动微分结果对比。

    *改编自 CMU 11-785，[Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf)。*

<!--en:657be6de-->
1. [code] **非线性雅可比**。● 抽取一个随机对称 $100 \times 100$ 矩阵，将其重缩放至谱半径 $\rho \in \{0.9, 1.0, 1.1\}$，在对数纵轴上绘制其 $k^\textrm{th}$ 次幂范数 $\|\mathbf{J}^k\|$ 随 $k$ 的变化：如特征值所预测，呈现三条直线。随后离开对称线性情形。
    1. 将对称矩阵换为按各谱半径缩放的一般非对称 $\mathbf{W}_\textrm{hh}$，绘制 $\|\mathbf{J}^k\|$ 随 $k$ 的变化。报告 $\rho = 0.9$ 时 $\|\mathbf{J}^k\|$ 的最大值及其出现的滞后位置。解释为何比值 $\|\mathbf{J}^k\| / \rho^k$ 可以大于 1，以及为何它随 $k$ 增大仍保持有界（随机矩阵以概率 1 可对角化）。
    1. 回到对称 $\mathbf{W}_\textrm{hh}$，对单条序列（$\mathbf{H}_t \in \mathbb{R}^{1 \times h}$，输入 $\mathbf{X}_t$ 各元素独立采自 $\mathcal{N}(0, s^2)$）运行 $\tanh$ RNN：
       $$\mathbf{H}_t = \tanh(\mathbf{H}_{t-1}\mathbf{W}_\textrm{hh} + \mathbf{X}_t), \qquad \mathbf{H}_0 = \mathbf{0},$$
       分别在 $s = 0.1$ 与 $s = 1$ 下绘制沿轨迹的雅可比乘积 $\partial \mathbf{H}_j / \partial \mathbf{H}_{j-1}$ 的范数。非线性与输入尺度如何改变范数增长，为什么？
    1. 解释为何 $\mathbf{W}_\textrm{hh}$ 的最大奇异值小于 1 是乘积收缩的充分条件，而最大奇异值大于 1 是乘积增长的必要非充分条件 :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`。将该论证与你在 $\rho = 0.9$ 和 $\rho = 1.1$ 下的 $\tanh$ 曲线联系起来。

<!--en:28c06f49-->
1. [code] **窗口长度与记忆视界**。● 在 :numref:`subsec_bptt_analysis` 的模型中，末步损失的梯度在约 8 步内跌破初始大小的 1%，远落在 32 词元训练窗口之内。
    1. 运行任何代码之前先预测：若以 `num_steps=128` 重新训练模型，该视界会移动吗？依据 :eqref:`eq_bptt_partial_L_ht` 中的状态雅可比乘积给出论证。
    1. 将 `num_steps` 设为 128 重新训练，在 256 个验证词元的片段上测量梯度随滞后的变化，并与你的预测对照。
    1. 对重训后的模型重复 :numref:`sec_rnn-scratch` 中的逐位置损失测量。验证损失如今在第 3 个上下文词元之后是否继续改善？

<!--en:a44b5276-->
[讨论](https://d2l.discourse.group/t/334)

<!--en:e035fd62-->
通过时间反向传播<br>**展开计算图 · 雅可比连乘 · 矩阵幂与谱半径 · 梯度消失与梯度爆炸 · 截断 BPTT**

<!--en:15559302-->
::: {.slide title="两个实证谜团背后同一数学根源"}

<!--en:cb967ea7-->
[动机与标量直觉]{.kicker}

<!--en:4523d2e4-->
- **跨时间复利连乘**：在一维线性递推 $h_t = w_{\textrm{h}} h_{t-1} + x_t$ 中，跨滞后 $k$ 的灵敏度按 $w_{\textrm{h}}^k$ 几何缩放。

<!--en:9e2d85dd-->
- **40 步刀锋边界**：$w_{\textrm{h}} = 0.9$ 时回传 40 步的梯度缩至 $0.9^{40} \approx 0.015$（**消失**）；$w_{\textrm{h}} = 1.1$ 时胀至 $1.1^{40} \approx 45.3$（**爆炸**）。

<!--en:3e74c16d-->
- **通过时间反向传播（BPTT）**：将递推沿 $T$ 步展开并施加反向模式自动微分，以矩阵形式统一解释两种现象。

<!--en:4ea3f0f1-->
::: {.slide title="将递推展开为共享权重计算图"}

<!--en:51621992-->
[计算图结构]{.kicker}

<!--en:8c779f72-->
- **跨深度权重绑定**：沿 $T$ 步展开得到深度 $T$ 的网络，$w_{\textrm{h}}$ 在每个时间步 $t \in \{1, \ldots, T\}$ 共享。

<!--en:2ef4b4e3-->
- **权重共享下的全导数**：由多元链式法则，$w_{\textrm{h}}$ 累积全部 $T$ 步局部梯度路径之**和**。

<!--en:cf96696c-->
- **递归灵敏度**：微调 $w_{\textrm{h}}$ 既在当前步 $t$ 直接改变 $h_t = g(h_{t-1}, x_t, w_{\textrm{h}})$，又经由 $h_{t-1}$ 间接影响它。

<!--en:a2ad175a-->
::: {.slide title="跨时间链式法则：前向灵敏度递推"}

<!--en:fb14519d-->
[雅可比乘积展开]{.kicker}

<!--en:786394d0-->
- **一阶灵敏度递推**：应用链式法则得 $\frac{\partial h_t}{\partial w_{\textrm{h}}} = u_t + c_t \frac{\partial h_{t-1}}{\partial w_{\textrm{h}}}$，其中即时效应 $u_t = \partial g_t / \partial w_{\textrm{h}}$，单步雅可比 $c_t = \partial g_t / \partial h_{t-1}$。

<!--en:a795fbbb-->
- **为何反向模式 BPTT 胜出**：为每对 $(i, t)$ 单独计算 $\prod_{j=i+1}^t c_j$ 需 $O(T^2)$ 次雅可比乘法；反向模式自动微分在单趟 $O(T)$ 扫描中将求和逆向因式分解。

<!--en:feea68f2-->
::: {.slide title="展开线性 RNN 中的前向与反向流"}

<!--en:59e69589-->
[矩阵 BPTT 设定]{.kicker}

<!--en:1732734a-->
为看清反向扫描的精确矩阵结构，考虑输入 $\mathbf{X}_t \in \mathbb{R}^{b \times d}$、状态 $\mathbf{H}_t \in \mathbb{R}^{b \times h}$、输出 $\mathbf{O}_t \in \mathbb{R}^{b \times q}$ 的小批量线性 RNN（$\phi = \textrm{id}$，零偏置）：

<!--en:cad8d85e-->
- **前向方程（灰箭头）**：
  $$\mathbf{H}_t = \mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$$
  $$\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}}$$

<!--en:c94ed2a5-->
- **每个隐藏状态有两条出边**：在展开图中，每个状态 $\mathbf{H}_t$（$t < T$）流入两个下游节点：当前输出 $\mathbf{O}_t$（经 $\mathbf{W}_{\textrm{hq}}$）与下一状态 $\mathbf{H}_{t+1}$（经 $\mathbf{W}_{\textrm{hh}}$）。

<!--en:27d22530-->
- **反向流（红箭头）**：按反向模式微分，伴随梯度 $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ 等于指向节点 $\mathbf{H}_t$ 的两条红箭头之和。

<!--en:1765444d-->
::: {.slide title="隐藏状态梯度的反向递推"}

<!--en:a925d76d-->
[反向动态规划]{.kicker}

<!--en:d60d608c-->
- **汇入 $\mathbf{H}_t$ 的两条路径**：由于 $\mathbf{H}_t$ 同时流入 $\mathbf{O}_t$ 和 $\mathbf{H}_{t+1}$，其伴随梯度 $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t \in \mathbb{R}^{b \times h}$ 累加局部输出灵敏度与回传的未来伴随梯度（$\mathbf{G}_{T+1} = \mathbf{0}$）。

<!--en:bb10d0ce-->
- **单趟 $O(T)$ 反向扫描**：从 $t = T$ 倒推至 $1$，每步只需一次 $(b \times h) \times (h \times h)$ 乘以 $\mathbf{W}_{\textrm{hh}}^\top$ 的矩阵乘法。

<!--en:3cc52e3f-->
::: {.slide title="展开 G_t：跨时间滞后的矩阵幂"}

<!--en:1c69ce36-->
[显式矩阵幂展开]{.kicker}

<!--en:ba8f388f-->
- **滞后 $k$ 算子**：第 $j$ 步的损失信号穿过 $k^\textrm{th}$ 次矩阵幂 $(\mathbf{W}_{\textrm{hh}}^\top)^k$（$k = j - t$）到达 $\mathbf{H}_t$。

<!--en:e8de1fc6-->
- **外积累积**：算出 $\mathbf{G}_{1:T}$ 后，权重梯度只需对每步一个外积求和。

<!--en:1ca26e94-->
::: {.slide title="谱半径主导矩阵幂的增长"}

<!--en:6de34a91-->
[特征值与奇异值分析]{.kicker}

<!--en:4c93226c-->
- **渐近指数缩放（$\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho^k$）**：记 $\rho = \max_i |\lambda_i(\mathbf{W}_{\textrm{hh}})|$ 为**谱半径**，对 $\mathbf{W}_{\textrm{hh}}^\top$ 取 $k^\textrm{th}$ 次幂会将每个特征向量缩放 $\lambda_i^k$：
  - **消失（$\rho < 1$）**：$\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \to 0$ 呈指数衰减。
  - **爆炸（$\rho > 1$）**：主特征空间按 $\rho^k \to \infty$ 增长。
  - **临界边界（$\rho = 1$）**：唯有 $|\lambda_i| = 1$ 能在长视界上保持范数。

<!--en:d26f64dd-->
- **非正规矩阵的瞬态增长**：若非对称 $\mathbf{W}_{\textrm{hh}}$ 满足 $\sigma_{\max}(\mathbf{W}_{\textrm{hh}}) > 1 > \rho$，范数可能在短滞后先隆起再按 $\rho^k$ 衰减。

<!--en:446273d8-->
::: {.slide title="tanh 非线性如何改写线性 BPTT"}

<!--en:ebd463cf-->
[非线性状态雅可比]{.kicker}

<!--en:249fccea-->
- **严格局部收缩**：由于 $H_{t,i} \in (-1, 1)$，$\tanh'(z) = 1 - \mathbf{H}_t^2$ 的每个元素都落在 $(0, 1]$ 内，绝不放大梯度。

<!--en:e6891d48-->
- **饱和加速消失**：每当隐藏单元在 $\pm 1$ 附近饱和，$1 - H_{t,i}^2 \approx 0$ 直接掐断反向梯度流。

<!--en:ec353276-->
- **有效单步乘子**：即便 $\rho(\mathbf{W}_{\textrm{hh}}) > 1$，净单步因子 $\overline{(1 - H^2)} \cdot \rho(\mathbf{W}_{\textrm{hh}})$ 仍可能远小于 $1$。

<!--en:200ac4fa-->
::: {.slide title="设计梯度视界实验（L = 64）"}

<!--en:ff4f0b47-->
[在已训练 RNN 上的实证探测]{.kicker}

<!--en:250e4d3a-->
为实测 §{sec_rnn} 训练好的语言模型（$d = 512, h = 128$、暂退法 $0.5$、裁剪阈值 $\theta = 1$）内部梯度能传多远，在 256 段长度 $L = 64$ 词元的验证片段上运行前向传播：

<!--en:627e7c1f-->
- **分离滞后 $k$ 灵敏度**：仅取末位 $t = L$ 的交叉熵损失，按 $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ 将 $\mathbf{G}_t$ 反向传播 64 步，不叠加中间输出损失。

<!--en:7ca5c6b8-->
::: {.slide title="已训练 RNN 内部的实测梯度衰减"}

<!--en:84c7aa8a-->
[实证探测结果]{.kicker}

<!--en:2f5122d5-->
绘制相对梯度范数的几何平均 $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ 随滞后 $k \in \{0, \ldots, 63\}$ 的变化，解释了 §{sec_rnn} 中的短视界：

<!--en:ae347504-->
- **大权重，快消失**：尽管 $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$，$\tanh$ 饱和把平均导数压低至 $\overline{1 - H^2} \approx 0.27$。

<!--en:9551ad91-->
- **每步 $\approx 0.55\times$**：梯度每步几乎减半（$1.80 \times 0.27 \approx 0.49$），**到滞后 $k = 8$ 即跌破 $1\%$**，到滞后 32 缩至 $\sim 10^{-9}$。

<!--en:8d6f10ae-->
- **短有效记忆**：滞后 2–4 尚保留 $10\text{--}35\%$ 信号（Kneser–Ney 也在此处饱和）；超过滞后 8 后几乎无梯度传回 $\mathbf{W}_{\textrm{hh}}$。

<!--en:7e351ec2-->
::: {.slide title="为何梯度裁剪能治爆炸，却治不了消失"}

<!--en:0b812df0-->
[两类梯度病态的不对称性]{.kicker}

<!--en:e9eb2e91-->
- **裁剪解决什么（爆炸尖峰）**：当未饱和轨迹引发 $\|\mathbf{g}\| \gg \theta$ 时，乘以 $\theta/\|\mathbf{g}\|$ 将步长封顶于 $\eta\theta$，防止参数发散。

<!--en:3b61fa10-->
- **裁剪解决不了什么（消失比值）**：把整个梯度和 $\mathbf{g}$ 乘以同一标量会等比例缩放滞后 $0$ 与滞后 $20$ 的项——短程与长程信号之间 $1 : 10^{-6}$ 的悬殊比例纹丝不动。

<!--en:3bf611a7-->
::: {.slide title="架构解药：门控与线性递推"}

<!--en:2e595180-->
[状态空间模型章节预告]{.kicker}

<!--en:5bd64a85-->
克服梯度消失需要重新设计循环状态转移 $g$，使单步雅可比 $\mathbf{J}_t = \partial \mathbf{H}_t / \partial \mathbf{H}_{t-1}$ 沿记忆方向的特征值接近 $1$：

<!--en:d4306b64-->
| 架构家族 | 核心状态转移机制 | 为何状态雅可比贴近单位阵（$\mathbf{J}_t \approx \mathbf{I}$） |

<!--en:4308db6a-->
| **朴素 $\tanh$ RNN（§{sec_rnn}）** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | 单元饱和时 $\mathbf{J}_t = \textrm{diag}(1 - \mathbf{H}_t^2)\mathbf{W}_{\textrm{hh}}^\top$ 每步按 $\sim 0.5\times$ 收缩 |

<!--en:2e2b0097-->
| **门控 RNN（LSTM、GRU——门控循环网络节）** | 带可学习 sigmoid 门 $\mathbf{F}_t \in (0, 1)^h$ 的加性细胞状态 $\mathbf{C}_t = \mathbf{F}_t \odot \mathbf{C}_{t-1} + \mathbf{I}_t \odot \tilde{\mathbf{C}}_t$ | 当遗忘门 $\mathbf{F}_t \approx \mathbf{1}$ 时，$\partial \mathbf{C}_t / \partial \mathbf{C}_{t-1} = \textrm{diag}(\mathbf{F}_t) \approx \mathbf{I}$，形成无衰减梯度高速路 |

<!--en:566c7afb-->
| **结构化状态空间模型（SSM / 线性 RNN——线性递推与状态空间模型节）** | 线性状态递推 $\mathbf{h}_t = \mathbf{A}\mathbf{h}_{t-1} + \mathbf{B}\mathbf{x}_t$ 配非线性读出层 | 彻底移除循环 $\tanh$ 饱和，并将 $\mathbf{A}$ 的特征值约束在单位圆盘附近（$|\lambda_i| \le 1$） |

<!--en:6830b809-->
::: {.slide title="全序列 BPTT 的显存与计算代价"}

<!--en:1076c29f-->
[长序列流上的系统瓶颈]{.kicker}

<!--en:e83275d1-->
- **激活显存随 $T$ 线性增长（$O(Tbh)$）**：第 $t$ 步反向计算同时需要 $\mathbf{H}_t$（用于 $1 - \mathbf{H}_t^2$）与 $\mathbf{H}_{t-1}$（用于 $\mathbf{H}_{t-1}^\top \mathbf{G}_t$），反向自动微分必须在显存中保留全部 $T$ 个状态直至反向扫描结束。

<!--en:29396e09-->
- **更新延迟按 $O(T)$ 缩放**：在《时光机器》（$T = 65{,}741$ 词元）上运行全序列 BPTT，仅做**一次权重更新**就要跑 $65{,}741$ 步前向与 $65{,}741$ 步反向。

<!--en:4801353c-->
::: {.slide title="截断 BPTT：在片段边界分离状态"}

<!--en:60f8f826-->
[约束单次更新的显存与计算量]{.kicker}

<!--en:957d7954-->
**截断通过时间反向传播**（TBPTT）将长序列切分为固定长度 $T_0$ 的片段（如 $T_0 = 32$ 词元），并在每个片段边界中止反向传播：

<!--en:d7729d4b-->
- **前向状态延续，反向梯度截断**：流式处理连续片段时，将末态 $\mathbf{H}_{T_0}$ 从自动微分计算图中**分离**（阻断梯度）后传入下一片段作为初态。

<!--en:81dfcba7-->
- **$O(T_0 bh)$ 显存与高频更新**：每次更新后自动微分立刻释放当前片段计算图，将显存封顶于 $T_0$ 个状态。

<!--en:dda28e5c-->
::: {.slide title="截断视界的统计权衡"}

<!--en:2f19acaa-->
[截断付出的代价]{.kicker}

<!--en:3e5ef95a-->
将反向传播截断至长度 $T_0$ 的窗口，是用长程梯度信用分配换取有界显存与并行小批量打乱：

<!--en:c7e246ec-->
- **$T_0$ 步硬信用分配视界**：在长度 $T_0 = 32$ 的片段内，位置 $j \in \{1, \ldots, 32\}$ 的损失在片内回传 $j - 1$ 步（最多 $31$ 步，平均 $15.5$ 步），且**绝不跨分离边界向前一片段传递梯度**。

<!--en:8fb22010-->
- **零状态窗口对比分离流式处理**：§{sec_rnn} 中 `d2l.TimeMachine` 采样从 $\mathbf{H}_0 = \mathbf{0}$ 起步的打乱 32 词元窗口以保证 SGD 小批量独立同分布；有状态流式处理跨片段延续 $\mathbf{H}_{T_0}$ 提供前向语境，但在 $T_0$ 处同样阻断梯度。

<!--en:9a9cb213-->
- **哪个视界先卡脖子**？在朴素 $\tanh$ RNN 中，梯度到滞后 $k = 8 \ll T_0 = 32$ 时早已跌破 $1\%$——因此真正起限制作用的是单元雅可比衰减，而非 32 词元窗口。

<!--en:ed072157-->
::: {.slide title="概念自测：BPTT 雅可比、裁剪与状态分离"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:de28a550-->
检验对矩阵幂、计算图分离与梯度视界的理解：

<!--en:83dedc98-->
1. **32 词元窗口内的灵敏度**：在 $T_0 = 32$ 词元窗口的线性 RNN 中，末步 $t = 32$ 的损失与初始状态 $\mathbf{H}_1$ 之间相隔多少个单步雅可比？$\rho(\mathbf{W}_{\textrm{hh}}) = 0.9$ 与 $\rho(\mathbf{W}_{\textrm{hh}}) = 1.1$ 时，灵敏度各自缩放多少倍？

<!--en:6e08b242-->
2. **遗漏分离状态的缺陷**：设你在 GPU 上跨 1,000 个连续 32 词元片段训练 RNN，将片段 $s$ 的 `state` 传入片段 $s+1$，却忘记在每个片段末尾分离 `state`（阻断梯度）。随着 $s = 1, 2, 3, \ldots$，GPU 显存与反向耗时将发生什么？

<!--en:41775312-->
3. **拓宽朴素 RNN 的窗口**：若用 `num_steps = 128` 而非 `num_steps = 32` 重新训练 §{sec_rnn} 中的朴素 $\tanh$ RNN，其逐位置验证损失曲线在第 3 个词元之后会继续改善吗？为什么？

<!--en:c48c9bf0-->
::: {.slide title="概念自测：BPTT 雅可比、裁剪与状态分离（答案）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:557b98b6-->
**答案**：

<!--en:85faa7e0-->
1. **$31$ 个雅可比**：$\rho = 0.9$ 时 $0.9^{31} \approx 0.038$（损失 $96\%$）；$\rho = 1.1$ 时 $1.1^{31} \approx 19.2$。$\rho$ 围绕 $1.0$ 偏移 $\pm 10\%$，32 步梯度范数就相差 **$500\times$**。

<!--en:c0b51654-->
2. **计算图无界膨胀（OOM）**：缺少分离时，片段 $s$ 始终连着先前全部片段 $1, \ldots, s-1$ 的计算图，反向耗时与 GPU 显存每步按 $O(s \cdot T_0)$ 线性增长，直至反向传播显存溢出。

<!--en:8593d284-->
3. **不会**：实测每步 $\approx 0.55$ 的衰减在 8 步内就把梯度压到 $1\%$ 以下（与窗口长度无关），将 $T_0$ 从 $32 \to 128$ 不会带来任何可用的长程梯度信号。

<!--en:e91860ab-->
::: {.slide title="小结：通过时间反向传播（BPTT）"}

<!--en:408fcbdb-->
[本节要点]{.kicker}

<!--en:45722085-->
| 概念 / 机制 | 数学表达 | 缩放 / 渐近性质 | 实践后果 |

<!--en:7a492e95-->
| **线性反向递推** | $\mathbf{G}_t = \nabla_{\mathbf{O}_t} L\,\mathbf{W}_{\textrm{hq}}^\top + \mathbf{G}_{t+1}\mathbf{W}_{\textrm{hh}}^\top$ | $O(T)$ 反向扫描（每步 $1$ 次 GEMM） | 展开计算图上的精确反向自动微分 |

<!--en:411a1b53-->
| **展开滞后 $k$ 表达式** | $\mathbf{G}_t = \sum_{j=t}^T \nabla_{\mathbf{O}_j} L\,\mathbf{W}_{\textrm{hq}}^\top (\mathbf{W}_{\textrm{hh}}^\top)^{j-t}$ | $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho(\mathbf{W}_{\textrm{hh}})^k$ | $\rho < 1 \implies$ 消失；$\rho > 1 \implies$ 爆炸 |

<!--en:629e20c2-->
| **非线性 $\tanh$ BPTT** | $\mathbf{G}_{t-1} = \nabla_{\mathbf{O}_{t-1}} L\,\mathbf{W}_{\textrm{hq}}^\top + (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ | 实测每步衰减 $\approx 0.55$（粗估 $\overline{(1 - H^2)}\,\rho \approx 0.49$） | 尽管 $\rho \approx 1.8$，梯度范数仍在 $\sim 8$ 步内跌破 $1\%$ |

<!--en:d8f2b09c-->
| **共享参数梯度** | $\nabla_{\mathbf{W}_{\textrm{hh}}} L = \sum_{t=1}^T \mathbf{H}_{t-1}^\top \mathbf{G}_t$，$\nabla_{\mathbf{W}_{\textrm{xh}}} L = \sum_{t=1}^T \mathbf{X}_t^\top \mathbf{G}_t$ | $T$ 个外积之和；须缓存 $\mathbf{H}_{1:T}$ | 梯度消失时由小滞后项（$j - t \le 3$）主导 |

<!--en:a5323c02-->
| **全局梯度裁剪** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | 对整个梯度和 $\mathbf{g}$ 施加统一标量因子 | 抑制爆炸更新尖峰；无法改变近远滞后比值 |

<!--en:4adf1b16-->
| **截断 BPTT（`detach`）** | 在长度 $T_0$ 的片段边界阻断梯度 | 将单次更新显存封顶于 $O(T_0 bh)$ | 信用分配视界封顶 $k < T_0$；长流训练必备 |
