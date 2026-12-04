<!--en:6a1d8dc7-->
# 门控循环网络

<!--en:9be19792-->
:numref:`sec_rnn-scratch` 中的朴素循环网络能生成可辨认的单词和标点，但超过几个词后语法就会瓦解。想象在“*the keys to the cabinet in the hall*”之后预测动词：选择“*are*”而非“*is*”需要记住 30 个字符之前的“*keys*”是复数。由于朴素 RNN 每一步都通过同一个循环矩阵与 $\tanh$ 非线性覆写整个状态，前向信号与反向梯度在几十步内都会迅速衰减。循环网络怎样才能将读过的内容保持数百步之久？

<!--en:627e119b-->
二十世纪九十年代末提出的方案是让网络逐单元、逐步地通过*门*来决定保留多大比例的状态：门是根据当前输入与先前状态算出的取值在 $(0, 1)$ 内的向量。门值保持在 $1$ 附近的单元几乎原封不动地将存储内容与反向梯度传过当前步。下面我们构建两种经典门控架构——长短期记忆网络（LSTM）与门控循环单元（GRU），并在合成延迟回忆任务以及 :numref:`chap_transformers` 的字节级 WikiText-103 基准上评估它们。虽然门控解决了长程保持问题，但门对先前状态的依赖仍迫使训练逐步顺序执行；:numref:`sec_linear-recurrence` 将消除这一瓶颈。

<!--en:7ccd7d65-->
本章的公式均采用列向量描述单条序列，而代码则以行向量处理序列小批量。

<!--en:b19401fc-->
## 门控机制

<!--en:609da68f-->
### 梯度消失

<!--en:3c9e608e-->
回顾 :numref:`subsec_bptt_analysis` 中梯度如何穿过隐藏状态为 $\mathbf{h}_t \in \mathbb{R}^d$ 的朴素 RNN：

<!--en:eb3d6908-->
施加于 $\mathbf{h}_{t-k}$ 的扰动到达 $\mathbf{h}_t$ 时，会乘上一连串 $k$ 个单步雅可比矩阵 $\mathbf{J}_s = \textrm{diag}(1 - \mathbf{h}_s^2)\,\mathbf{W}_\textrm{hh}$：

<!--en:4eb7b466-->
对于单个标量单元，每个因子都是幅值不超过 $|w|$ 的 $w(1 - h_s^2)$。当 $|w| < 1$ 时，乘积至少以 $|w|^k$ 的速度收缩（在 $w = 0.9$ 时，30 步后缩至约 $4\%$，100 步后 $\le 0.003\%$）。

<!--en:71d5728c-->
对于矩阵 $\mathbf{W}_\textrm{hh}$，若其最大奇异值小于 $1$，则每个因子都会收缩任意向量，乘积必然趋零。跨越多步时，矩阵幂按 $\rho^k$ 缩放，其中*谱半径* $\rho$（最大特征值模长）满足 $\rho \le \|\mathbf{W}_\textrm{hh}\|_2$。如果 $\rho \approx 1$ 且状态保持较小使 $\tanh$ 近乎线性，沿主特征向量方向的分量就能存活许多步——这是我们在下文实验中将观察到的临界状态。远离 $\rho \approx 1$ 时，梯度要么爆炸（梯度裁剪可加以封顶），要么消失（事后重缩放无力挽回）。

<!--en:f1168068-->
### 加法记忆

<!--en:a28f9280-->
雅可比矩阵为单位阵的最简循环是纯累加和 $c_t = c_{t-1} + x_t$，在任意滞后 $k$ 处均有 $\partial c_t / \partial c_{t-k} = 1$。然而无权重累加永不遗忘：所有过去输入都以相等权重叠加，且状态方差随序列长度增长。

<!--en:e095d906-->
### 作为学习衰减的门

<!--en:a7a5ccc1-->
为了保留相关输入同时丢弃无关内容，我们让网络在每一步选择一个保留比例 $f_t \in (0, 1)$ 与一个乘在候选新内容 $\tilde{c}_t$ 上的输入比例 $i_t \in (0, 1)$：

<!--en:d2da23ff-->
沿直接记忆路径，$k$ 步导数是各步保留比例之积：$\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s$。在恒定保留比例 $f$ 下，存储值按 $f^k$ 衰减，*半衰期*为 $\ln 2 / \ln(1/f)$ 步：$f = 0.9$ 时约 7 步，$f = 0.99$ 时约 69 步，$f = 0.999$ 时约 693 步。令 $f_t \to 1$ 可无限期保持数值及其梯度；令 $f_t \to 0$ 则一步清空记忆元。

<!--en:54b03ac8-->
在宽度为 $d$ 的层中，记忆变为向量 $\mathbf{c}_t \in \mathbb{R}^d$，并伴随对外暴露的隐藏状态 $\mathbf{h}_t \in \mathbb{R}^d$。每个*门*通过读取当前输入 $\mathbf{x}_t$ 与先前输出 $\mathbf{h}_{t-1}$ 的 sigmoid 层算出 $(0, 1)^d$ 中的向量：

<!--en:06da2577-->
朴素 RNN 每步都将整个状态乘以稠密矩阵 $\mathbf{W}_\textrm{hh}$ 并施加 $\tanh$，而门控记忆则按各自学得的因子 $f_{t,j} \in (0, 1)$ 按元素相乘更新每个坐标。因为 $f_{t,j} \le 1$，沿直接记忆路径的梯度不会爆炸；而将 $f_{t,j}$ 保持在 $1$ 附近则能防止梯度消失。

<!--en:dba65260-->
还有两个实践细节。首先，当 $f_t \approx 1$ 时，反复写入仍可能使存储值 $c_t$ 增大，因此 LSTM 在将 $\mathbf{c}_t$ 读出到 $\mathbf{h}_t$ 时施加一次 $\tanh$。其次，在零偏置初始化下，sigmoid 门起始于 $\sigma(0) = 1/2$ 附近（半衰期仅一步），因此门控网络虽能表示长记忆，默认情况下却并非从长记忆起步。

<!--en:0deed749-->
## 长短期记忆网络

<!--en:bb7e7fd6-->
### 记忆元

<!--en:ad235184-->
:citet:`Hochreiter.Schmidhuber.1997` 提出并由 :citet:`Gers.Schmidhuber.Cummins.2000` 增补遗忘门的*长短期记忆网络*（LSTM）围绕 :eqref:`eq_lstm-gated-sum` 构建循环层。它维护两个宽度为 $d$ 的向量：纯粹通过按元素门控与加法演化的内部*记忆元* $\mathbf{c}_t$，以及向后续层和下一步的门提供 $\mathbf{c}_t$ 的门控压缩视图的对外*隐藏状态* $\mathbf{h}_t$。

<!--en:f0a5121d-->
三个 sigmoid 门——*输入门* $\mathbf{i}_t$、*遗忘门* $\mathbf{f}_t$ 与*输出门* $\mathbf{o}_t$——控制对记忆元的访问：

<!--en:999ac456-->
第四个带 $\tanh$ 激活的投影提出候选*输入节点* $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc} \mathbf{x}_t + \mathbf{W}_\textrm{hc} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{c})$。随后记忆元与隐藏状态通过按元素乘法（$\odot$）更新：

<!--en:3702a3c0-->
将 $\mathbf{c}_t$ 与 $\mathbf{h}_t$ 分离使单元能够在需要前静默保存信息：例如当 $c_{t-1} = 0.8$、$f_t = 0.95$、$i_t = 0.1$、$\tilde{c}_t = -0.5$、$o_t = 0.2$ 时，记忆元保持在 $c_t = 0.71$，对外仅暴露 $h_t = 0.2\tanh(0.71) = 0.12$（:numref:`fig_lstm_cell`）。

<!--en:625da204-->
![LSTM 记忆元。先前输出 $\mathbf{h}_{t-1}$ 与输入 $\mathbf{x}_t$ 送入四个层：三个 sigmoid 门与一个 $\tanh$ 输入节点。记忆元 $\mathbf{c}_t$ 经遗忘门缩放后按加法更新，输出门控制网络其余部分看到的内容。](../img/mdl-modernrnn-lstm-cell.svg)

<!--en:4d172920-->
将门视为固定时，直接记忆元到记忆元的雅可比矩阵 $\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1}$ 就是 $\textrm{diag}(\mathbf{f}_t)$（:numref:`fig_lstm_cell` 顶部轨道）。完整导数还包含经由 $\mathbf{h}_{t-1}$ 与各门的间接项，但只要 $\mathbf{f}_t$ 保持在 $1$ 附近，记忆元轨道就提供了一条无衰减的高速通道。

<!--en:869d223f-->
### 实现

<!--en:4ca59599-->
由于 $\mathbf{i}_t$、$\mathbf{f}_t$、$\tilde{\mathbf{c}}_t$ 与 $\mathbf{o}_t$ 都读取 $(\mathbf{x}_t, \mathbf{h}_{t-1})$，我们将它们的权重堆叠为两个矩阵 $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ 与 $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$，对每个输入执行一次矩阵乘法后再拆分为四块。

<!--en:a75d2644-->
为了验证 `LSTMScratch` 与框架内置 LSTM 层计算完全相同的循环，我们将库层权重复制到我们的类中，并在随机批量上比较输出。

<!--en:3ac15281-->
库层为融合实现的 `nn.LSTM`。

<!--en:3797f97c-->
库层为 `nnx.LSTMCell`。

<!--en:43ceb982-->
两者输出在 float32 舍入误差（$\sim 10^{-7}$）内完全一致，因此后续实验直接使用更快的融合库层。

<!--en:dbaace24-->
## 门控循环单元

<!--en:a636cbdc-->
门控层真的需要两个状态向量和三个门吗？:citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` 提出的*门控循环单元*（GRU）将记忆元与隐藏状态合并为单一向量 $\mathbf{h}_t$，仅由两个门（*重置门* $\mathbf{r}_t$ 与*更新门* $\mathbf{z}_t$）控制，并在许多序列任务上与 LSTM 旗鼓相当 :cite:`Chung.Gulcehre.Cho.ea.2014`：

<!--en:dbe59dd3-->
重置门过滤有多少 $\mathbf{h}_{t-1}$ 进入提议的*候选状态*：

<!--en:2cd76dc6-->
随后更新门 $\mathbf{z}_t$ 在旧状态与候选状态之间做凸插值：

<!--en:db300ba9-->
:eqref:`gru_H` 正是将遗忘门与输入门耦合（$f_t = z_t, i_t = 1 - z_t$）后的门控求和 :eqref:`eq_lstm-gated-sum`。由于每个坐标都是 $[-1, 1]$ 内两个数的凸组合，$\mathbf{h}_t$ 无需额外输出 $\tanh$ 即可保持在 $[-1, 1]$ 内（:numref:`fig_gru_cell`），且 GRU 层只需 $6d^2$ 个循环/输入权重（对比 LSTM 的 $8d^2$）。（融合库 GRU 在乘以 $\mathbf{W}_\textrm{hh}$ *之后*才施加 $\mathbf{r}_t$，以便将所有循环矩阵乘法合批为一次调用；见练习。）

<!--en:fc2f9dbe-->
![GRU 单元。重置门在候选状态 $\tilde{\mathbf{h}}_t$ 内部过滤先前状态；更新门将旧状态与候选状态混合。](../img/mdl-modernrnn-gru-cell.svg)

<!--en:7e09b2af-->
## 训练门控网络

<!--en:ed16f781-->
### 延迟回忆

<!--en:3854aee8-->
门控方程*允许*持续数百步的记忆，但梯度下降真的能找到它们吗？我们在合成*延迟回忆*任务上直接检验保持能力：序列以 8 个目标符号（0–7）之一开头，后接 $T - 1$ 个从另外 8 个符号（8–15）中随机抽取的填充词元，模型须在第 $T$ 步分类出起始符号（随机猜测准确率为 $1/8 = 0.125$）。

<!--en:670e68f9-->
我们的评估模型（`RecallModel`）将词元嵌入 32 维，经过单层宽度 64 的循环层，并在最后一步施加线性分类器。贯穿本章，我们对所有线性层、卷积层与循环权重矩阵统一使用 LeCun 正态初始化（方差 $1 / n_\textrm{in}$）与零偏置（:numref:`sec_numerical_stability`）。

<!--en:e19f0d4a-->
`init_lecun` 对线性、卷积和循环模块统一施加 LeCun 正态权重与零偏置，`Recurrent` 封装 PyTorch 循环模块使其仅返回输出序列张量。

<!--en:bd91aa99-->
Flax 线性层与循环输入投影默认即为 LeCun 正态，而循环核默认为正交矩阵；我们传入 `recurrent_kernel_init` 使其同样采用 LeCun 正态。

<!--en:e7e1a643-->
我们对比三对共六种循环配置：

<!--en:c7260d18-->
1. **朴素 RNN**：一个采用 LeCun 正态循环权重（$\sigma = 1/\sqrt{64} = 1/8$），另一个对照采用 $[-1/8, 1/8]$ 上的均匀权重（方差为 LeCun 正态的 $1/3$）。

<!--en:529aca41-->
2. **默认 LSTM 与 GRU**：零门偏置，所有门起始于 $\sigma(0) = 1/2$ 附近（半衰期 1 步）。

<!--en:517ea473-->
3. **保持门 LSTM 与 GRU（`init_keep_gate`）**：将 LSTM 遗忘门偏置与 GRU 更新门偏置初始化为 $+5$（$\sigma(5) = 0.993$，半衰期 $\approx 100$ 步），并将 LSTM 输入门偏置设为 $-5$（$\sigma(-5) = 1 - \sigma(5) = 0.007$）。配对 $b_\textrm{i} = -b_\textrm{f}$ 将长填充序列下 LSTM 记忆元幅值界定在 $\sigma(-5)/(1 - \sigma(5)) = 1$ 以内，避免输出 $\tanh$ 饱和，这与 GRU 内置的 $1 - \mathbf{z}_t$ 耦合相呼应（见 :citet:`Jozefowicz.Zaremba.Sutskever.2015` 以及 :citet:`Tallec.Ollivier.2018` 的*时间初始化*）。

<!--en:244c051e-->
均匀分布对照匹配 PyTorch 默认的 `nn.RNN` 初始化。

<!--en:4c82f655-->
看看简单算术对默认零偏置门控网络的预测：当所有门从 $1/2$ 起步时，第 $1$ 步与第 $T$ 步之间的直接路径在两个方向上都会衰减 $2^{-(T-1)}$ 倍——在 $T = 20$ 时约 $10^{-6}$（在 float32 中尚可分辨），到 $T = 50$ 时则跌至 $10^{-15}$。第 $T$ 步的状态将该符号的贡献加到近期步骤的 $O(1)$ 贡献之上，因此低于 float32 $\sim 10^{-7}$ 相对精度的部分在读出前就被舍入抹去，传回符号嵌入的梯度同样微弱。于是我们预期默认 LSTM/GRU 在 $T = 20$ 时成功、到 $T = 50$ 时失败，而保持门变体应在直至 $T = 200$ 的所有延迟上全部成功。

<!--en:3b8b6a72-->
我们保存训练辅助函数 `train_queries`、`query_accuracy` 与 `train_delayed_recall`，供本章所有合成回忆任务复用。

<!--en:2690f6f9-->
训练之前，我们先检查两种 $64 \times 64$ 朴素 RNN 初始化的谱半径与最大奇异值：

<!--en:26989872-->
LeCun 正态矩阵的谱半径为 $1.02$（恰好位于 $\rho \approx 1$ 临界线，状态较小时主特征模态既不消失也不爆炸），而默认尺度均匀矩阵的谱半径仅为 $0.62$（每步将状态收缩 $\sim 0.6$ 倍）。现在我们在延迟 $T \in \{20, 50, 100, 200\}$ 上对全部六种模型各训练两个随机种子。

<!--en:110da650-->
结果证实了对 GRU 以及所有 $T \ge 50$ 延迟的分析，并修正了对 LSTM 的预测：

<!--en:b5692cd5-->
- **默认对比保持门 LSTM 与 GRU**：零门偏置下，GRU 在 $T = 20$ 时成功，而两种单元在 $T \ge 50$ 时均坍缩至随机猜测（$0.12$）。然而默认 LSTM 在算术预测应能成功的 $T = 20$ 处就已经不稳定。前述估算只计入了遗忘门；虽未单独剥离原因，但很可能是 LSTM 的符号还必须经由半开的输入门进入记忆元，再经由半开的输出门和 $\tanh$ 离开，使 $T = 20$ 落在了训练可恢复的边缘。改用 `init_keep_gate` 后，两者在直至 $T = 200$ 的每次运行与每个延迟上均达到 $1.00$ 准确率。

<!--en:eb3c656b-->
- **临界对比收缩朴素 RNN**：由于 LeCun 正态 RNN 起始谱半径 $\rho \approx 1$，部分随机种子出人意料地将符号保持得很远（甚至到 $T = 100$），但跨种子极不稳定；而 $\rho \approx 0.62$ 的默认尺度 RNN 在 $T = 50$ 以内时灵时不灵，从 $T = 100$ 起所有种子均失败。配合良好偏置初始化的门控将碰运气的谱保持转化为可靠的逐单元记忆控制。

<!--en:7c259aa7-->
### 文本上的门控网络

<!--en:2975b648-->
在 :numref:`subsec_gpt-rnn-baseline` 中，单层宽朴素 RNN 在最初几个字节上下文之后便落后于多块 GPT 且再未追上。为了在平等起点上比较序列混合器，避免将循环机制与残差深度及逐位置 MLP 混为一谈，我们将本章的每一种混合器放入同一个前置规范化残差骨干（`SeqLM`）中，与 :numref:`sec_transformer-block` 保持一致：词元嵌入、一叠各自先执行 `H = H + mixer(norm(H))` 再执行两层 GELU MLP `H = H + mlp(H)` 的块，以及最终层规范化与线性输出头（:numref:`fig_seqlm_backbone`）。

<!--en:5d939266-->
![共享骨干 `SeqLM`。每个块依次将混合器的输出和 MLP 的输出加回残差流，两者各自前接层规范化。本章不同模型之间唯有混合器发生变化；语言模型均堆叠 $L = 4$ 个块。](../img/mdl-modernrnn-seqlm-backbone.svg)

<!--en:5155b5ae-->
我们在 `SeqLM` 内的注意力基线是 `AttentionMixer`，它封装了带 RoPE 的因果多头注意力（:numref:`sec_gpt`、:numref:`sec_positional-information`）、LeCun 正态初始化，以及作用于 $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ 的可选深度可分离因果卷积（稍后用于 :numref:`sec_hybrids`）。

<!--en:5b9d52b2-->
我们还保存三个贯穿本章的评估辅助函数。首先，`loss_by_position` 计算上下文窗口每个位置上以奈特为单位的平均验证交叉熵：

<!--en:cf6ffb78-->
接着，`train_text` 用 AdamW 训练模型 1,000 步（100 步预热至 $2 \times 10^{-3}$ 后余弦衰减），`text_table` 为每种配置运行两个随机种子，报告参数量、整体与分位置区间（`0-15`、`16-63`、`64-127`）的验证损失以及每步毫秒数：

<!--en:8d04044e-->
现在我们在字节级 WikiText-103（`d2l.WikiText103`，窗口 128 字节，批量大小 64）上对循环与注意力混合器做基准测试：

<!--en:60d57e3b-->
每个 `text_model` 在宽度 $d = 256$ 下堆叠 4 个残差块，对比朴素 `RNN`、`LSTM`、`GRU` 与 8 头因果 `attention`，外加一个展宽至 $d = 302$ 以匹配 GRU 堆叠参数量（$3.81\textrm{M}$ 参数）的朴素 RNN：

<!--en:c908f717-->
调用 `text_table` 对每组配置各训练两次并打印并排对照表：

<!--en:a8188d4f-->
表中有三点发现尤为突出：

<!--en:42e577bd-->
1. **残差堆叠 + 门控**：仅将 4 层窄 $\tanh$ RNN 放入前置规范化残差 + MLP 骨干中即可达到 $\sim 1.35$ 奈特/字节——已经追平 :numref:`sec_gpt` 中的 6 块 SwiGLU GPT。用 LSTM 或 GRU 替换朴素 RNN 混合器可将验证损失进一步压低 $0.05$ 奈特/字节（至 $\sim 1.30$），而把朴素 RNN 展宽至与 GRU 同等参数量（`RNN, d=302`）只能缩小不到三分之一的差距（约 $1.33$）。

<!--en:888f5c11-->
2. **短上下文利用**：在这个 1,000 步、128 字节的区间内，所有模型的损失都从 `0-15` 到 `16-63` 区间急剧下降，超过第 16 字节后变化不足 $0.005$。此时门控赢得领先靠的是更有效地管理短程字节上下文，而非携带 100 步记忆；注意力堆叠（约 $1.38$）在这一较小训练预算下早在前 16 个字节就落后于循环混合器。

<!--en:c62c5daf-->
3. **单步开销**：即便采用融合库循环，LSTM 与 GRU 的每步训练耗时仍比朴素 RNN 长 $1.4\times$–$3\times$。原因在于每步内部的计算量：朴素 RNN 只算一次门/矩阵乘积，而它们要算三或四次；并非因为顺序求值本身，因为朴素 RNN 同样要等待上一步的隐藏状态 $\mathbf{h}_{t-1}$。在 128 步长度下这种顺序依赖尚未成为主导开销，因此本表无法体现。:numref:`subsec_linear-recurrence-cost` 的长度扫描会将其单独剥离出来：在那里 GRU 的单步耗时在 512 到 16,384 词元之间暴增十五倍以上。

<!--en:30ac03ff-->
## 小结

<!--en:293efa7e-->
在朴素循环网络中，信号与梯度穿过由单一共享矩阵 $\mathbf{W}_\textrm{hh}$ 主导的单步雅可比乘积，只有在其谱半径接近 $1$ 时才能在长视界上存活。门控循环网络引入了由可学习 sigmoid 门控制的按元素加法记忆路径 $c_t = f_t c_{t-1} + i_t \tilde{c}_t$。LSTM 将内部记忆元 $\mathbf{c}_t$（由输入门、遗忘门与输出门把守）与对外暴露的状态 $\mathbf{h}_t$ 分离开来，而 GRU 耦合了遗忘门与输入门（$1 - \mathbf{z}_t$），并在单一状态向量上通过重置门 $\mathbf{r}_t$ 过滤循环状态。在合成延迟回忆任务中，将遗忘/更新门初始化在 $1$ 附近（`init_keep_gate`）起决定性作用，将 $T \ge 50$ 处的随机准确率转变为 $T = 200$ 处的 $100\%$ 回忆。在残差骨干（`SeqLM`）内的字节级 WikiText-103 上，LSTM 与 GRU 混合器比等宽及参数量匹配的朴素 RNN 均领先 $0.03$–$0.05$ 奈特/字节，但门内部对 $\mathbf{h}_{t-1}$ 的依赖在训练期间仍然迫使网络执行 $T$ 个顺序步。

<!--en:2294243a-->
## 练习

<!--en:ba88212b-->
1. **保持一个数值**。假设第 $s$ 步的字符决定了远在之后的第 $t$ 步的预测，且由单个 LSTM 单元将其从 $s$ 传递至 $t$。
    1. 说明该单元在 :eqref:`lstm_gates` 中的各个门在第 $s$ 步、严格介于 $s$ 与 $t$ 之间的步骤以及第 $t$ 步应取何值。然后对 :eqref:`gru_H` 中 GRU 单元的更新门做同样说明。
    1. sigmoid 门永远无法精确达到 1。假设遗忘门的预激活值保持常数 $b$，因此每步取值均为 $\sigma(b)$。存储值沿直接路径跨越 $k$ 步后还剩多大比例？要让 90% 的数值存活 1,000 步，$b$ 至少须多大？
    1. 证明当权重为零时，遗忘门偏置取 $\log(T - 1)$ 会给出 $1 - 1/T$ 的初始遗忘门，因此在 $T$ 较大时存储值跨越 $T$ 步约衰减 $e$ 倍。:citet:`Tallec.Ollivier.2018` 的*时间初始化*将每个单元的遗忘门偏置采样为 $\log u$（$u$ 在 $[1, T_\textrm{max} - 1]$ 上均匀分布），并令 $\mathbf{b}_\textrm{i} = -\mathbf{b}_\textrm{f}$。证明在权重为零时这使 $\mathbf{f}_t + \mathbf{i}_t = 1$，并将所得记忆元更新与 :eqref:`gru_H` 对比。

<!--en:36eb5965-->
1. **输出压缩**。输入节点 $\tilde{\mathbf{c}}_t$ 已经过 $\tanh$ 压缩，但 :eqref:`lstm_update` 在输出门之前仍再次对 $\mathbf{c}_t$ 施加 $\tanh$。
    1. 从 $\mathbf{c}_0 = \mathbf{0}$ 出发，证明 $\mathbf{c}_t$ 的每个元素幅值均小于 $t$。进一步证明，若每个遗忘门值至多为 $f_\textrm{max} < 1$ 且每个输入门值至多为 $i_\textrm{max}$，则无论 $t$ 多大，每个元素的幅值始终小于 $i_\textrm{max} / (1 - f_\textrm{max})$。
    1. 假设输出改为 $\mathbf{h}_t = \mathbf{o}_t \odot \mathbf{c}_t$。经过多步累积后，下一步的门预激活值会发生什么？这对穿过各门的梯度又会造成什么影响？

<!--en:cca46e2b-->
1. **重置在前还是在后**。深度学习框架的融合 GRU 层在循环矩阵乘法之后才施加重置门。除偏置项位置外，它们计算候选状态
   $$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_\textrm{xh} \mathbf{x}_t + \mathbf{r}_t \odot (\mathbf{W}_\textrm{hh} \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h})$$
   以替代 :eqref:`gru_tilde_H`。
    1. 证明两种候选形式对任意 $\mathbf{r}_t$ 与 $\mathbf{h}_{t-1}$ 均相等，当且仅当 $\mathbf{W}_\textrm{hh}$ 为对角矩阵。对于一般的 $\mathbf{W}_\textrm{hh}$，哪些重置门取值仍能使两者相等？
    1. 所有步骤的输入乘积 $\mathbf{W}_{\textrm{x}\cdot} \mathbf{x}_t$ 可在循环开始前合并为一次大矩阵乘法。在两种候选形式下，每一步必须依次执行几次涉及先前状态的矩阵乘法？为什么融合 GRU 核采用上述形式？

<!--en:fc179a87-->
4. [code] **从零实现 GRU**。修改 `LSTMScratch` 编写类 `GRUScratch`：按照 :eqref:`gru_gates` 与 :eqref:`gru_tilde_H` 设置三个头、采用更新公式（:eqref:`gru_H`），且状态仅包含 $\mathbf{h}_t$。
    1. 像我们对 LSTM 所做的那样，将库 GRU 层的权重复制到你的类中并比较输出。两者不会一致。利用上一题的结论修改你的类中的一行代码使其一致。（另外将 `bias_hh_l0` 的最后三分之一——即候选状态的循环偏置——作为独立向量留在重置门内，或在复制前将其清零。）
    1. 通过固定 $\mathbf{r}_t = \mathbf{1}$ 移除重置门，在另一个层中通过固定 $\mathbf{z}_t = \mathbf{0}$ 移除更新门。训练前根据 :eqref:`gru_H` 预测哪种移除对延迟回忆的伤害更大，然后运行 :numref:`subsec_delayed-recall` 的实验检验你的预测。

<!--en:e6ee5b3c-->
4. [code] **从零实现 GRU**。修改 `LSTMScratch` 编写类 `GRUScratch`：按照 :eqref:`gru_gates` 与 :eqref:`gru_tilde_H` 设置三个头、采用更新公式（:eqref:`gru_H`），且状态仅包含 $\mathbf{h}_t$。
    1. 像我们对 LSTM 所做的那样，将库 GRU 层的权重复制到你的类中并比较输出。两者不会一致。利用上一题的结论修改你的类中的一行代码使其一致。
    1. 通过固定 $\mathbf{r}_t = \mathbf{1}$ 移除重置门，在另一个层中通过固定 $\mathbf{z}_t = \mathbf{0}$ 移除更新门。训练前根据 :eqref:`gru_H` 预测哪种移除对延迟回忆的伤害更大，然后运行 :numref:`subsec_delayed-recall` 的实验检验你的预测。

<!--en:f4fc336c-->
5. [code] **记忆元的其他路径**。● 考虑具有单个输入与单个隐藏单元的 LSTM，使得 :eqref:`lstm_gates` 与 :eqref:`lstm_update` 中的所有量均为标量，并记 $w_\textrm{hf}$、$w_\textrm{hi}$ 与 $w_\textrm{hc}$ 为遗忘门、输入门与输入节点的循环权重。
    1. 输出门 $o_{t-1}$ 依赖于 $h_{t-2}$ 而不依赖于 $c_{t-1}$。利用 $h_{t-1} = o_{t-1} \tanh(c_{t-1})$ 推导全导数 $\textrm{d}c_t / \textrm{d}c_{t-1}$，将其写作直接路径值 $f_t$ 加上修正项，并将修正项分解为来自第 $t$ 步的因子与导数 $\textrm{d}h_{t-1} / \textrm{d}c_{t-1}$ 之积。
    1. 门、$\tilde{c}_t$ 与 $c_{t-1}$ 取哪些值时修正项为零？当记忆元正在存储某个值时，网络可通过门控设置其中哪些条件？
    1. 在 LSTM 能够成功的延迟上训练延迟回忆。对一条测试序列，通过自动微分计算损失关于每个 $k$ 的记忆元 $\mathbf{c}_{T-k}$ 的梯度范数，并与仅由直接路径传递的梯度（将 $\mathbf{c}_T$ 处梯度按元素乘以最后 $k$ 步遗忘门值之积）对比。两条曲线在何处分岔？哪条更大？

<!--en:7e0201f4-->
1. [code] **双向泄漏**。● 循环层也可以反向读取序列。*双向*网络 :cite:`Schuster.Paliwal.1997` 从最后一步到第一步运行第二个层，并将两者的输出连结，使每个位置的表示依赖于整个序列。只要完整输入已知（如句子词性标注或为翻译编码源句），这都很有帮助。但语言模型则是另一回事。
    1. 通过在反转序列上运行第二个 LSTM、反转其输出，并与前向 LSTM 输出连结并投影回宽度 $d$，构建一个双向混合器。用该混合器替代 :numref:`subsec_deep-rnn` 中的 LSTM，以 `train_text` 训练 `SeqLM`，并将其验证损失与前向模型对比。解释这一数值：反向层在位置 $t$ 读取了哪个输入？在后续字节尚未存在的生成阶段，该模型能做什么？
    1. 无泄漏的双向字节 $x_t$ 预测器将第 $t-1$ 步后的前向状态与第 $t+1$ 步后的反向状态结合，从而对给定窗口中其余所有字节时 $x_t$ 的概率建模。用一个包含两个二元词元的序列说明，这些条件概率对 $t$ 的乘积在所有序列上的和未必等于 1。这对使用该乘积为整条序列打分或报告困惑度意味着什么？

<!--en:922f4127-->
[讨论](https://d2l.discourse.group/t/1057)

<!--en:9ae4b930-->
[讨论](https://d2l.discourse.group/t/18016)

<!--en:ebf0985c-->
门控循环网络：LSTM 与 GRU<br>**梯度消失 · sigmoid 衰减门 · 记忆元 · 门偏置初始化 · 残差序列混合器**

<!--en:108647b1-->
::: {.slide title="为何朴素 RNN 会丢失长程语法上下文"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:7103ba49-->
- **全状态覆写**：每一步都将 $\mathbf{h}_{t-1}$ 乘以 $\mathbf{W}_\textrm{hh}$ 并经 $\tanh$ 压缩。

<!--en:3bb174bc-->
- **几何级信号衰减**：在 $w = 0.9$ 处，扰动跨越 $30$ 步缩至 $0.9^{30} \approx 4\%$，跨越 $100$ 步缩至 $0.9^{100} \approx 0.003\%$。

<!--en:8520e448-->
::: {.slide title="雅可比乘积与谱半径临界线"}

<!--en:3f6eb9b2-->
[梯度消失与爆炸]{.kicker}

<!--en:a4717ead-->
- **收缩区间对比扩张区间**：因 $|1 - h_s^2| \le 1$，矩阵幂按 $\rho^k$ 缩放（$\rho = \max_i |\lambda_i(\mathbf{W}_\textrm{hh})|$）——$\rho < 1$ 时消失，$\rho > 1$ 时爆炸。

<!--en:0a9d68d6-->
- **失效的不对称性**：梯度裁剪能压住爆炸，却无法挽回下溢的长滞后梯度。

<!--en:0cfd9f2e-->
::: {.slide title="从无界累加和到可学习衰减门"}

<!--en:1eb1f3ff-->
[门控原理]{.kicker}

<!--en:49379e14-->
- **按元素梯度高速通道**：沿直接记忆轨道，$\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s \le 1$，不含 $\mathbf{W}_\textrm{hh}$ 矩阵连乘。

<!--en:9ff7eb72-->
- **可调记忆视界**：保持 $f_t \approx 0.99$–$0.999$ 可将记忆半衰期从 $1$ 步拉长至 $69$–$693$ 步。

<!--en:62e78e80-->
::: {.slide title="长短期记忆网络（LSTM）架构"}

<!--en:3c66796d-->
[LSTM 机制]{.kicker}

<!--en:fdb4f04c-->
LSTM（Hochreiter 与 Schmidhuber，1997；Gers 等，2000）维护内部**记忆元** $\mathbf{c}_t \in \mathbb{R}^d$ 与对外**隐藏状态** $\mathbf{h}_t \in \mathbb{R}^d$：

<!--en:4af7bd2e-->
- **三个取值在 $(0, 1)^d$ 的 sigmoid 门**：输入门 $\mathbf{i}_t$、遗忘门 $\mathbf{f}_t$ 与输出门 $\mathbf{o}_t$ 均计算 $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$。

<!--en:a58daf49-->
- **候选输入节点**：$\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc}\mathbf{x}_t + \mathbf{W}_\textrm{hc}\mathbf{h}_{t-1} + \mathbf{b}_\textrm{c}) \in (-1, 1)^d$。

<!--en:05d8fa3b-->
- **加法记忆元更新与门控读出**：
  $$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$
  对外状态为 $\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$。

<!--en:7633d7f4-->
::: {.slide title="解耦内部存储与对外输出"}

<!--en:e37170a7-->
[静默保持与梯度高速通道]{.kicker}

<!--en:fded6141-->
- **按需静默保存**：保持 $f_t = 0.95, i_t = 0.1$ 可维持 $c_t = 0.71$，同时关闭输出门（$o_t = 0.2$）屏蔽下游层（$h_t = 0.12$）。

<!--en:50056636-->
- **约束记忆元幅值**：读出时的 $\tanh(\mathbf{c}_t)$ 压缩保证即使反复写入令 $|c_t| > 1$，仍保持 $\mathbf{h}_t \in (-1, 1)^d$。

<!--en:fb0eeaa3-->
- **直接记忆元雅可比**：沿顶部记忆元轨道，$\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1} = \textrm{diag}(\mathbf{f}_t)$。

<!--en:ed1edc1f-->
::: {.slide title="融合四门矩阵投影与验证" only="pytorch"}

<!--en:61aefc63-->
[LSTM 实现]{.kicker}

<!--en:f933c041-->
由于 $\mathbf{i}_t$、$\mathbf{f}_t$、$\tilde{\mathbf{c}}_t$ 与 $\mathbf{o}_t$ 均读取 $(\mathbf{x}_t, \mathbf{h}_{t-1})$，将其权重堆叠为 $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ 与 $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$ 可在每步以一次批量矩阵乘法算出全部四个预激活值：

<!--en:adcf8cc0-->
从零实现的循环与融合 `nn.LSTM` 在 `float32` 舍入误差（$\sim 10^{-7}$）内吻合，因此训练直接使用融合库核。

<!--en:2ef06a9a-->
::: {.slide title="融合四门矩阵投影与验证" only="jax"}

<!--en:61aefc63-2-->
[LSTM 实现]{.kicker}

<!--en:f933c041-2-->
由于 $\mathbf{i}_t$、$\mathbf{f}_t$、$\tilde{\mathbf{c}}_t$ 与 $\mathbf{o}_t$ 均读取 $(\mathbf{x}_t, \mathbf{h}_{t-1})$，将其权重堆叠为 $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ 与 $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$ 可在每步以一次批量矩阵乘法算出全部四个预激活值：

<!--en:0b6a34a6-->
从零实现的循环与 `nnx.LSTMCell` 在 `float32` 舍入误差（$\sim 10^{-7}$）内吻合，因此训练直接使用融合库核。

<!--en:7a6217cd-->
::: {.slide title="门控循环单元（GRU）：耦合重置与更新"}

<!--en:72ee2d92-->
[GRU 架构]{.kicker}

<!--en:9987a487-->
GRU（Cho 等，2014）将记忆元与隐藏状态合并为由两个门控制的单一向量 $\mathbf{h}_t \in \mathbb{R}^d$：

<!--en:9a4bdf79-->
- **重置门 $\mathbf{r}_t$ 与更新门 $\mathbf{z}_t$**：均由 $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$ 计算。

<!--en:981a5fec-->
- **经重置门过滤的候选状态**：$\mathbf{r}_t$ 控制多少先前状态进入非线性候选：
  $$\tilde{\mathbf{h}}_t = \tanh\big(\mathbf{W}_\textrm{xh}\mathbf{x}_t + \mathbf{W}_\textrm{hh}(\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h}\big)$$

<!--en:0c562117-->
- **凸插值（$i_t = 1 - f_t$）**：
  $$\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$$

<!--en:dbe0dff9-->
::: {.slide title="LSTM 对比 GRU：结构与系统权衡"}

<!--en:61810873-->
[架构对比]{.kicker}

<!--en:1c126ac6-->
- **状态与门数量**：LSTM 携带两个向量 $(\mathbf{c}_t, \mathbf{h}_t)$ 并由 3 个独立门控制（$8d^2$ 参数）；GRU 携带单一向量 $\mathbf{h}_t$ 与 2 个门（$6d^2$ 参数，少 $25\%$）。

<!--en:ebb04294-->
- **有界机制**：LSTM 通过读出 $\tanh(\mathbf{c}_t)$ 约束 $\mathbf{h}_t$，而 GRU 的凸混合 $\mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$ 自动保持 $\mathbf{h}_t \in [-1, 1]^d$。

<!--en:cb528d8a-->
::: {.slide title="合成压力测试：延迟回忆基准"}

<!--en:5e7332f1-->
[实验设置]{.kicker}

<!--en:2f678452-->
门控方程能够*表示*长记忆，但梯度下降真的能发现它吗？我们用合成**延迟回忆**测试保持能力：

<!--en:56caead4-->
- **任务结构**：第 $1$ 步呈现选自 $\{0, \ldots, 7\}$ 的目标符号，后接 $T - 1$ 个选自 $\{8, \ldots, 15\}$ 的随机填充词元。第 $T$ 步网络须分类出起始符号（随机准确率 $= 1/8 = 0.125$）。

<!--en:44e65bed-->
- **架构（`RecallModel`）**：词元嵌入（$d_\textrm{in} = 32$）$\to$ 单层循环层（$d = 64$，LeCun 正态权重）$\to$ 第 $T$ 步线性分类器，Adam（$\text{lr} = 3 \times 10^{-3}$，批量大小 $128$）训练 $1{,}500$ 步。

<!--en:e28e7fc3-->
::: {.slide title="陷阱：零偏置门从 1 步记忆起步"}

<!--en:4f4ec00e-->
[初始化隐患]{.kicker}

<!--en:60de47a1-->
- **单步初始半衰期**：$\mathbf{b}_\textrm{f} = \mathbf{0}$ 时门始于 $\sigma(0) = 1/2$，从第 $T$ 步到第 $1$ 步的直接梯度衰减 $2^{-(T-1)}$ 倍。

<!--en:44b8bb72-->
- **$T \ge 50$ 处的下溢墙**：$T=20$ 时 $2^{-19} \approx 1.9 \times 10^{-6}$ 在 `float32` 中尚可存活，但 $T=50$ 时 $2^{-49} \approx 1.8 \times 10^{-15}$ 叠加到近期步骤的 $O(1)$ 贡献上便被舍入抹去。

<!--en:7b1b562c-->
::: {.slide title="保持门初始化与记忆元幅值约束"}

<!--en:e33612ff-->
[时间与保持门偏置]{.kicker}

<!--en:7c18aee3-->
- **100 步初始视界**：设 $b_\textrm{f} = +5$ 使门始于 $\sigma(5) \approx 0.9933$（$\tau_{1/2} \approx 103$ 步），跨越 $50$ 步仍保留 $0.9933^{50} \approx 71\%$ 的梯度。

<!--en:d27dfe23-->
- **配对输入偏置（$b_\textrm{i} = -5$）**：若保留 $b_\textrm{i} = 0$，LSTM 记忆元可涨至 $|c_t| \le 0.5 / 0.0067 \approx 75$；设 $b_\textrm{i} = -b_\textrm{f} = -5$ 耦合 $i_t = 1 - f_t$，确保 $|c_t| \le 1$。

<!--en:a4fea71a-->
::: {.slide title="朴素 RNN 初始化：临界对比收缩"}

<!--en:fa72b027-->
[谱半径分析]{.kicker}

<!--en:ea14933f-->
训练前，我们同样对比 $64 \times 64$ 朴素 RNN 循环矩阵 $\mathbf{W}_\textrm{hh}$ 的两种初始化：

<!--en:2432fe21-->
- **LeCun 正态（$\mathcal{N}(0, 1/64)$）**：由随机矩阵圆律，特征值填满单位圆盘（$\rho \approx 1.02$），尽管最大奇异值达 $\approx 2.0$。沿主特征模态的小状态既不消失也不爆炸。

<!--en:445b54d6-->
- **默认均匀（$\mathcal{U}[-1/8, 1/8]$）**：方差仅为 LeCun 正态的 $1/3$，谱半径 $\rho \approx 0.62$，每步按 $\sim 0.6^k$ 收缩信号。

<!--en:2ea6e4f5-->
::: {.slide title="跨 20 至 200 时间步的延迟回忆结果"}

<!--en:dfdf448d-->
[实证结果]{.kicker}

<!--en:f3e35938-->
延迟 $T \in \{20, 50, 100, 200\}$ 上两个随机种子的准确率（随机 $= 0.125$）：

<!--en:7646dc3b-->
将遗忘/更新门偏置初始化为 $+5$（`keep gate`），即可把 $T \ge 50$ 处的彻底失败（$0.12$）逆转为直至 $T = 200$ 每个种子均 $1.00$ 的准确率。

<!--en:b248e9d2-->
::: {.slide title="为何门初始化决定了长程回忆"}

<!--en:c77cc3d1-->
[解读回忆扫描]{.kicker}

<!--en:6fada77c-->
对比延迟回忆表中的三对模型，可将架构与初始化分离开来：

<!--en:f02ff73c-->
- **零偏置 LSTM 与 GRU**：GRU 攻克了 $T = 20$（$1.00$），LSTM 在此处已不稳定（$0.2$–$1.00$）；两者在 $T \in \{50, 100, 200\}$ 均跌至随机水平（$0.12$–$0.14$），因为 $2^{-49}$ 的贡献在 `float32` 中被舍入抹去。

<!--en:8b469768-->
- **保持门 LSTM 与 GRU**：架构与参数量完全相同，仅因起始于 $\sigma(5) = 0.993$，从 $T = 20$ 到 $T = 200$ **每次运行均达 $1.00$ 准确率**。

<!--en:29f7f6f1-->
- **临界对比收缩朴素 RNN**：$\rho \approx 1.02$ 的 LeCun RNN 偶尔能把符号带到 $T = 100$（跨种子方差极大），而 $\rho \approx 0.62$ 的均匀 RNN 在 $T = 50$ 内便时灵时不灵，$T = 100$ 起彻底失败。

<!--en:143507d0-->
只要初始偏置保持梯度视界畅通，门控就能以**逐单元可学习衰减**取代脆弱的整矩阵特征值调校。

<!--en:671fc43b-->
::: {.slide title="借助共享残差堆叠进行公平语言基准测试"}

<!--en:7a563f94-->
[SeqLM 骨干]{.kicker}

<!--en:16332701-->
- **受控架构**：字节嵌入 $\to$ $4$ 个前置规范化残差块（$d = 256$，$4d$ GELU MLP）$\to$ LayerNorm + 输出头，在 128 字节 WikiText-103 窗口上训练。

<!--en:c0c2dc4d-->
- **隔离混合器**：跨越 §§{sec_lstm}–§{num:sec_hybrids} 仅改变 `mixer(·)`。

<!--en:99503069-->
::: {.slide title="字节级 WikiText-103：混合器正面交锋"}

<!--en:a94e4287-->
[语言建模基准]{.kicker}

<!--en:71a0f821-->
每种配置运行两次，报告参数量、整体验证损失（奈特/字节）、按窗口位置区间的损失（`0-15`、`16-63`、`64-127`）以及每步训练耗时：

<!--en:376d2625-->
::: {.slide title="剖析 WikiText-103 结果与单步延迟"}

<!--en:8d68a0f4-->
[质量对比单步开销]{.kicker}

<!--en:5b9a50d9-->
WikiText-103 基准揭示了三条系统与建模启示：

<!--en:554bcf87-->
1. **残差堆叠弥合了朴素 RNN 差距**：仅将 $4$ 层窄 $\tanh$ RNN 放入 `SeqLM` 就达到 $\sim 1.35$ 奈特/字节——追平第 §{num:chap_transformers} 章的 6 块 SwiGLU GPT，并在此 $1{,}000$ 步预算下胜过 4 块 GELU `attention` 堆叠（$1.38$）。

<!--en:2fbf567c-->
2. **门控胜过单纯扩参**：用 `LSTM` 或 `GRU` 替换朴素 RNN 可将损失再降 $0.05$ 奈特/字节至 $\sim 1.30$，而把朴素 RNN 展宽至与 GRU 相同的 $3.81\text{M}$ 参数（`RNN, d=302`）只能弥补不到三分之一的差距（$\sim 1.33$）。

<!--en:f849879b-->
3. **单步开销**：`LSTM` 与 `GRU` 的**每步耗时比朴素 RNN 长 $1.4\times$–$3\times$**，因为每步要算三或四次门乘积而非一次。三者都要等待 $\mathbf{h}_{t-1}$；§{sec_linear-recurrence} 的长度扫描会单独量化这一顺序开销。

<!--en:7f673778-->
::: {.slide title="概念检验：门半衰期与饱和界"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:38a668a3-->
推演以下三道设计题：

<!--en:a945c0d7-->
1. 若 LSTM 遗忘门保持在 $f_t = 0.99$，其记忆半衰期是多少步？跨越 $k = 100$ 步后直接记忆元梯度还能保留多少比例？

<!--en:34910dc4-->
2. 为何 `init_keep_gate` 在设 $b_\textrm{f} = +5$ 的同时还把 LSTM 输入门偏置设为 $b_\textrm{i} = -5$，而 GRU 只需设 $b_\textrm{z} = +5$？

<!--en:0aa2aab7-->
3. 为何梯度裁剪能稳定谱半径 $\rho = 1.3$ 的 RNN，却救不了 $100$ 步延迟回忆上的零偏置 LSTM？

<!--en:557b98b6-->
**解答**：

<!--en:7b6e0fba-->
1. 半衰期 $\tau_{1/2} = \ln 2 / \ln(1/0.99) \approx \mathbf{69\text{ steps}}$；经过 $100$ 步后，直接梯度保留 $0.99^{100} \approx \mathbf{36.6\%}$。

<!--en:16a6fdb9-->
2. GRU 自动将输入权重耦合为 $1 - z_t = 1 - \sigma(5) = \sigma(-5)$；而在 LSTM 中，若留 $b_\textrm{i} = 0$（$i_t = 0.5$），记忆元状态可涨至 $0.5 / (1 - 0.9933) \approx 75$，导致 $\tanh(c_t)$ 饱和。

<!--en:b02d74d4-->
3. 裁剪能向下缩放过大的梯度，而 $2^{-99} \approx 1.6 \times 10^{-30}$ 与近期梯度相加时在 `float32` 中直接下溢为零，彻底丢失方向信息。

<!--en:850eef61-->
::: {.slide title="小结：朴素与门控循环架构对比"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:d9461fc0-->
| 架构 / 配置 | 直接记忆路径 | 循环参数（$d_\textrm{in}=d$） | $T=200$ 回忆准确率 | WikiText-103（奈特/字节） | 训练深度 |

<!--en:05f7c249-->
| **朴素 RNN（均匀尺度）** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$，$\rho \approx 0.62$ | $2d^2$ | $0.12$（随机） | — | $T$ 顺序步 |

<!--en:448fd2e5-->
| **朴素 RNN（LeCun 正态）** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$，$\rho \approx 1.02$ | $2d^2$ | $0.12$–$0.24$（$T=100$ 可达 $1.00$） | $1.346$–$1.349$（$d=302$ 为 $1.332$–$1.337$） | $T$ 顺序步 |

<!--en:9bf0431c-->
| **LSTM（零门偏置）** | $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$，$f_0 = 0.5$ | $8d^2$ | $0.12$（$T \ge 50$ 随机） | **$1.292$–$1.296$** | $T$ 顺序步 |

<!--en:10618da9-->
| **GRU（零门偏置）** | $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1-\mathbf{z}_t)\odot \tilde{\mathbf{h}}_t$ | $6d^2$ | $0.12$–$0.13$（$T \ge 50$ 随机） | **$1.297$–$1.300$** | $T$ 顺序步 |

<!--en:47cfde43-->
| **LSTM / GRU（保持门 $+5$）** | 初始门 $\sigma(5) = 0.993$（$\tau_{1/2} \approx 103$） | $8d^2$ / $6d^2$ | **$1.00$**（所有种子） | — | $T$ 顺序步 |
