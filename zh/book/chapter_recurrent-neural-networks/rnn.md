<!--en:2e3dfeff-->
# 循环神经网络

<!--en:9010c297-->
:numref:`sec_language-model` 中基于计数的语言模型仅依据紧邻前驱的短窗口预测下一个词元。三元语法模型只看前两个词元；文档中更早的任何内容对预测都毫无影响。单纯拓宽窗口很快就会撞墙：跨越 20 个 BPE 词元的计数表需要追踪 $1024^{20} \approx 10^{60}$ 种上下文，即便是读取 $m$ 个连结词元嵌入的固定窗口神经网络 :cite:`Bengio.Ducharme.Vincent.ea.2003`，对 $m + 1$ 步之前的词元依然盲视，且参数量随 $m$ 线性膨胀。

<!--en:c144152d-->
在 :numref:`sec_sequence` 中，我们引入了一条截然不同的思路：*隐变量*自回归模型，它将全部历史压缩进固定尺寸的*隐藏状态*向量 $\mathbf{h}_{t-1}$，再由该摘要预测下一个词元：

<!--en:41496a8b-->
在这一递推下，无论前缀多长，每步计算开销始终恒定。*循环神经网络*（RNN）用跨所有时间步共享权重的神经网络层来参数化转移函数 $g$ :cite:`elman1990finding`。（注意，跨时间步传递的*隐藏状态*不同于单步内夹在输入输出之间的前馈*隐藏层*。）本节形式化 RNN 语言模型、核算其参数量与计算量，并在《时光机器》上分别从零开始和借助高层框架层实现它。

<!--en:f018dd4c-->
## 带隐藏状态的循环神经网络

<!--en:12c00de7-->
理解 RNN 最轻松的方式是从单隐藏层多层感知机（:numref:`sec_mlp`）出发，加上一条循环连接。给定含 $b$ 个样本、每样本 $d$ 个特征的小批量 $\mathbf{X} \in \mathbb{R}^{b \times d}$（本章用 $b$ 表示批量大小，因为 $n$ 用于表示 $n$ 元语法阶数），带激活函数 $\phi$ 的普通隐藏层计算

<!--en:cf3f1e54-->
其中 $\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$、$\mathbf{b}_\textrm{h} \in \mathbb{R}^{1 \times h}$，随后经输出投影 $\mathbf{O} = \mathbf{H} \mathbf{W}_{\textrm{hq}} + \mathbf{b}_\textrm{q}$ 映射为 $q$ 个 logit（logit，即未规范化的预测分数）。

<!--en:84910a69-->
现在设我们收到按时间步 $t$ 索引的小批量输入序列 $\mathbf{X}_t \in \mathbb{R}^{b \times d}$。为了让隐藏表示记住先前步骤，我们通过循环权重矩阵 $\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$ 将上一时间步的隐藏状态 $\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ 送回该层：

<!--en:fffc2b34-->
由于完全相同的五个参数张量（循环层的 $\mathbf{W}_{\textrm{xh}}$、$\mathbf{W}_{\textrm{hh}}$、$\mathbf{b}_\textrm{h}$ 与输出层的 $\mathbf{W}_{\textrm{hq}}$、$\mathbf{b}_\textrm{q}$）在每一步重复使用（从 $\mathbf{H}_0 = \mathbf{0}$ 起步），参数量完全独立于序列长度（:numref:`fig_rnn`）。按时间展开来看，运行 $T$ 步的 RNN 就是一个所有层共享相同权重的 $T$ 层前馈网络。

<!--en:f8fdb8bc-->
![带隐藏状态的 RNN 沿三个相邻时间步展开。每一步复用相同权重。](../img/mdl-rnn-unfolded.svg)

<!--en:fbe99ae0-->
注意 :eqref:`rnn_h_with_state` 中的两个矩阵乘法等价于横向连结输入与纵向堆叠权重的单次乘积：

<!--en:cc9a3656-->
然而各框架仍将两项乘积分开保留，因为在训练期间全部输入 $\mathbf{X}_1, \ldots, \mathbf{X}_T$ 预先已知，可以把全部 $T$ 步的 $\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ 批量提到顺序时间循环之外一次算完（练习 :exref:`ex_rnn-input-product`）。

<!--en:6077e457-->
此外，循环状态能够解决*任何*固定窗口模型都无力完成的任务，例如在每一步报告比特流中 1 的累计个数是偶数还是奇数（奇偶校验）：翻转任意固定窗口 $m$ 之前的某一位就会逆转真实奇偶性，而最近 $m$ 位丝毫不变；反观仅含两个单元的循环状态，能在任意长度上精确追踪奇偶性。

<!--en:b147e31d-->
### 每步恒定内存

<!--en:429d7ff0-->
由于计算 $\mathbf{H}_t$ 仅需 $\mathbf{H}_{t-1}$ 和 $\mathbf{X}_t$，无论序列多长，每步的内存与计算量都保持恒定：采用 $h = 128$ 个 `float32` 隐藏单元时，不管模型读了十个词元还是一百万个词元，一条序列的状态仅占 512 字节。这种恒定占用同时也构成了固有的*有损*瓶颈——从前缀记住的每一个细节都必须挤过这 512 字节；相比之下，*注意力*（:numref:`chap_attention`）保留每个历史词元的表示，代价是开销随序列长度增长。

<!--en:4279b8d5-->
### RNN 语言模型与教师强制

<!--en:3389c387-->
RNN 语言模型每步读入一个词元编号，并在全部 $q = |\mathcal{V}|$ 个词表条目上预测下一个词元的分布（:numref:`fig_rnn_train`）。第 $t$ 步时，小批量中的 $b$ 个词元编号在可学习的嵌入表 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 中查表取出对应行，构成 $\mathbf{X}_t \in \mathbb{R}^{b \times d}$（在数学上等价于将 $b \times |\mathcal{V}|$ 独热矩阵乘以 $\mathbf{E}$，却无需构造或乘以任何零元素）。循环层更新 $\mathbf{H}_t$，而 $\textrm{softmax}(\mathbf{O}_t)$ 定义了链式法则分解 $P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$ 中的 $P(x_{t+1} \mid x_{\leq t})$（:numref:`sec_language-model`）。

<!--en:b0e9b03b-->
![在《时光机器》BPE 词元上以教师强制训练的 RNN 语言模型。目标序列为输入向右平移一个词元，因此每步都在训练预测下一个词元。](../img/mdl-rnn-lm-shift.svg)

<!--en:203596c9-->
参数量与 FLOPs 分布在哪里？对于 $|\mathcal{V}| = 1{,}027$ 的 BPE 词表（1,024 个 BPE 词元加三个特殊词元）、嵌入宽度 $d = 64$ 与隐藏大小 $h = 128$：

<!--en:807410e2-->
| 组件 | 形状 | 参数量 |

<!--en:9e14a303-->
| 嵌入表 $\mathbf{E}$ | $1{,}027 \times 64$ | 65,728 |

<!--en:d1984a18-->
| 输入权重 $\mathbf{W}_\textrm{xh}$ | $64 \times 128$ | 8,192 |

<!--en:85ba896f-->
| 循环权重 $\mathbf{W}_\textrm{hh}$ | $128 \times 128$ | 16,384 |

<!--en:2d30135b-->
| 隐藏偏置 $\mathbf{b}_\textrm{h}$ | $128$ | 128 |

<!--en:ce6928fb-->
| 输出权重 $\mathbf{W}_\textrm{hq}$ | $128 \times 1{,}027$ | 131,456 |

<!--en:6f1afec4-->
| 输出偏置 $\mathbf{b}_\textrm{q}$ | $1{,}027$ | 1,027 |

<!--en:d15b68cc-->
| 总计 | | 222,915 |

<!--en:0b77848c-->
循环层仅占 24,704 个参数（模型的 11%）与每词元 $24{,}576$ 次乘加，而与词表等大的嵌入层和输出层占据了 89% 的参数，仅输出投影就消耗每词元 $128 \cdot 1{,}027 = 131{,}456$ 次乘加。

<!--en:7d5acca7-->
训练期间，无论模型上一步预测了什么，当前步的输入始终是语料中的*真实*词元——这种训练方式称为*教师强制*（teacher forcing）。由于窗口内所有真实输入预先已知，整个窗口的交叉熵损失（即困惑度的对数）可在单次前向传播中求得。然而在生成阶段，每步采样或贪心选出的词元都会回馈作为下一步输入，使推演暴露在自身误差之下，正如 :numref:`sec_sequence` 中的多步正弦波预测。

<!--en:6e98ae08-->
## 从零开始实现 RNN 语言模型

<!--en:8dfc2025-->
现在我们从零实现该语言模型的三个组件（循环单元、嵌入查表与输出层）。

<!--en:a5af1e41-->
### 循环单元

<!--en:d8506adb-->
`RNNScratch` 类存放 :eqref:`rnn_h_with_state` 在 $\phi = \tanh$ 下的参数。我们从 $\mathcal{N}(0, \sigma^2)$（$\sigma = 0.01$）采样 $\mathbf{W}_{\textrm{xh}}$ 和 $\mathbf{W}_{\textrm{hh}}$，并将 $\mathbf{b}_\textrm{h}$ 初始化为零。在此尺度下，$\mathbf{W}_{\textrm{hh}}$ 的谱半径约为 $\sigma\sqrt{h} \approx 0.11$，未训练的单元会迅速衰减历史状态，交由训练过程按需生长循环权重。

<!--en:cc37ae95-->
每个权重都获得各自的初始化器实例。未设种子的 Keras 初始化器每次调用都会返回相同数值，共享同一初始化器会使 $\mathbf{W}_{\textrm{hh}}$ 的前几行成为 $\mathbf{W}_{\textrm{xh}}$ 的副本。

<!--en:5dff0e62-->
前向传播沿形状为（`num_steps`、`batch_size`、`num_inputs`）的 `inputs` 首轴（时间轴）循环：若未传入初始状态则置零初始化，最后返回各时间步隐藏状态的列表以及最终状态。

<!--en:243cb09c-->
MXNet 版本在此处以及下文的语言模型中通过 `data()` 读取参数值。

<!--en:e8fdd30b-->
编译训练步骤时，Python 循环会为每个时间步展开一份单元副本，因此编译时间随步数增长。本节末尾的简洁实现改用 `nnx.RNN`，它在 `jax.lax.scan` 下运行循环单元，只需编译一次。

<!--en:90fb5dcf-->
为验证循环单元的张量维度，先在形状为 `(num_steps, batch_size, num_inputs)` 的虚拟小批量 `X` 上运行 `RNNScratch` 前向传播。

<!--en:0690ee4a-->
下面定义 `check_shape` 辅助函数（供后续各章复用），确认堆叠 `outputs` 得到 `(num_steps, batch_size, num_hiddens)` 且 `state` 形状为 `(batch_size, num_hiddens)`。

<!--en:6cc5196a-->
### 嵌入层与输出层

<!--en:4bf033dd-->
`RNNLMScratch` 用嵌入表 `E` 和输出投影（`W_hq`、`b_q`）包裹循环单元 `rnn`，并支持在嵌入与隐藏状态上施加可选暂退法。嵌入行按 $\mathcal{N}(0, 1)$ 初始化（匹配单位尺度的独热输入），输出权重则取 $\sigma = 0.01$ 与零偏置，使未训练模型输出近零 logit，初始困惑度接近 $|\mathcal{V}|$。继承 `d2l.Classifier` 自动获得平均交叉熵损失，重写 `validation_step` 直接记录该损失，取指数即得验证困惑度。

<!--en:3dc8aab1-->
由于数据加载器产出形状为（`batch_size`、`num_steps`）的小批量，`embedding` 在索引 `E` 前先转置词元编号，返回以时间轴为首轴的（`num_steps`、`batch_size`、`num_inputs`）张量。

<!--en:53e82fb3-->
`output_layer` 将各时间步状态堆叠为形状（`batch_size`、`num_steps`、`num_hiddens`），并用单次批量矩阵乘法施加共享输出投影；`forward` 则依次串联嵌入查表、暂退法、循环单元与输出投影。

<!--en:5a7fd894-->
向 `RNNLMScratch` 送入形状为 `(batch_size, num_steps)` 的虚拟词元索引小批量，确认返回的 logit 张量 `outputs` 形状为 `(batch_size, num_steps, vocab_size)`。

<!--en:603cdb6a-->
## 梯度裁剪

<!--en:22d48032-->
由于展开的 RNN 跨越 $T$ 步反复乘以同一转移雅可比矩阵，梯度可能随 $T$ 呈指数缩小或放大（:numref:`sec_bptt`）。突如其来的梯度尖峰会将参数推出 $\eta\|\mathbf{g}\|$ 的欧氏距离，冲出一阶泰勒近似成立的局部邻域，一步毁掉数十次更新的成果。与其全盘缩小 $\eta$，*梯度裁剪*（gradient clipping）将跨所有模型参数联合计算的全局梯度范数封顶在阈值 $\theta$，即把 $\mathbf{g}$ 投影到半径为 $\theta$ 的球面上：

<!--en:39f3c49c-->
长度超过 $\theta$ 的梯度按原方向缩回长度 $\theta$，较短的梯度则保持不动（:numref:`fig_grad-clipping`）。

<!--en:4b7d5c77-->
![将梯度裁剪视作向半径为 $\theta$ 的球面投影。过长梯度 $\mathbf{g}$ 沿自身方向缩回长度 $\theta$，而球内梯度 $\mathbf{g}'$ 保持不变。](../img/mdl-rnn-grad-clipping.svg)

<!--en:456e09f6-->
只要 `gradient_clip_val` 为正，`d2l.Trainer`（:numref:`sec_oo-design`）就会在反向传播之后、优化器步之前执行 :eqref:`eq_grad_clipping`。

<!--en:3b9ad0e3-->
下方方法原地重缩放每个参数的梯度。

<!--en:e02a2032-->
下方方法返回（可能经重缩放的）梯度，由编译后的训练步骤交给优化器。

<!--en:d1945d90-->
JAX 训练器在编译后的训练步骤内用 optax 变换更新参数，因此裁剪也放在其中：`prepare_optimizer` 将 `clip_gradients` 转为 optax 变换并串联在模型优化器之前。

<!--en:e1f67b84-->
## 训练与评估

<!--en:cfd7668e-->
`d2l.TimeMachine`（:numref:`sec_language-model`）将小说编码为 65,741 个 BPE 词元，并产出长度 $T = 32$ 的重叠窗口小批量——50,000 个用于训练、5,000 个用于验证，中间隔开 32 个窗口以防任何验证词元落入训练目标。由于每个窗口均从 $\mathbf{H}_0 = \mathbf{0}$ 起步，反向传播被*截断*在 32 步内（:numref:`sec_bptt`）。

<!--en:f721ac6e-->
### 朴素模型与裁剪的作用

<!--en:c57174fa-->
先实例化 222,915 参数的基线模型（$d = 64$、$h = 128$、无暂退法），采用学习率 $\eta = 4$ 的 SGD。

<!--en:ee526c68-->
训练开始前，我们将随机初始嵌入矩阵 `model.E` 的 NumPy 副本快照存入 `E_init`，以便测量 SGD 将它移动了多远。

<!--en:5d567f25-->
接着评估未训练模型的初始验证困惑度 `ppl_init`，再在 `gradient_clip_val=1` 的梯度裁剪下训练 `model` 10 轮。

<!--en:949ad032-->
对最终验证交叉熵损失 `trainer.history['val_loss'][-1]` 取指数，即得训练后基线的验证困惑度 `ppl_plain`。

<!--en:24a5e874-->
初始验证困惑度接近 $|\mathcal{V}| = 1{,}027$；经过 10 轮后，带裁剪模型达到约 85 至 100 的验证困惑度，尽管第 1 轮期间损失常会跃升至远高于初始值（与此同时，随着 222,915 个参数开始过拟合 50,000 个训练词元，训练困惑度跌至不足验证困惑度的一半）。

<!--en:ec1de8a8-->
为了看清为何在 $\eta = 4$ 下梯度裁剪不可或缺，我们定义辅助函数 `unclipped_model()`，构造架构与学习率完全相同的全新基线实例。

<!--en:f550ae6b-->
下面在无梯度裁剪下训练三个独立且不固定种子的实例，将每次运行逐轮的验证困惑度记入 `ppl_runs`，并报告其峰值与终值。

<!--en:f22ae1c6-->
在对数纵轴上将 `ppl_runs` 中三条无裁剪轨迹与带裁剪基线 `ppl_clipped` 同图绘制，不稳定性一目了然。

<!--en:0a3bc933-->
缺少裁剪时，梯度尖峰令验证困惑度剧烈跳动，有时远超 1,027 的未训练基线，多数运行最终困惑度超过裁剪模型的两倍。将裁剪后的验证困惑度换算为每字节比特数（:numref:`subsec_bits-per-byte`），只需用 $\log_2 \textrm{ppl}$ 除以每 BPE 词元平均 UTF-8 字节数（$\approx 2.8$）：

<!--en:f07d3772-->
### SGD 下的嵌入更新与带暂退法的更宽模型

<!--en:a1eb4ecc-->
检视 $\mathbf{E}$ 每一行在 10 轮 SGD 中移动了多远，会暴露第二个瓶颈。先将训练后的嵌入表提取为 NumPy 数组 `E_final`。

<!--en:1fa5b557-->
计算 `E_final` 与 `E_init` 跨词表所有行的相对欧氏位移 `change`，可见每个词元向量移动得微乎其微。

<!--en:4e7ea808-->
由于第 $i$ 行仅从词元 $i$ 出现的位置获得梯度，而损失对一个小批量全部 $1{,}024 \times 32 = 32{,}768$ 个词元取平均，低频和中频词元在统一 SGD 学习率下分得的梯度微乎其微，使 $\mathbf{E}$ 几乎纹丝不动。尽管 Adam 等自适应优化器（:numref:`sec_adam`）能按坐标重缩放步长从而大幅推动嵌入更新（文末练习将探讨），我们在 SGD 内部也能直接缓解：把嵌入宽度从 $d = 64$ 拓宽至 $d = 512$，为稠密更新的输入矩阵 $\mathbf{W}_{\textrm{xh}}$ 提供丰富得多的随机特征基，同时加入暂退法（嵌入 0.1、隐藏状态 0.5）抑制过拟合。

<!--en:46865f07-->
沿用相同的学习率 `lr=4` 与裁剪阈值 `gradient_clip_val=1`，将这个更宽的正则化模型训练 10 轮。

<!--en:58e26265-->
由最终验证损失同时算出验证困惑度 `ppl_scratch` 及对应的每字节比特数压缩率。

<!--en:dc7aad2b-->
验证困惑度从 85–100 降至约 60，每字节比特数也从 2.3–2.4 降至约 2.1。

<!--en:62e01890-->
### 与 Kneser–Ney 对比及有效上下文视界

<!--en:a77bfe1a-->
2.1 每字节比特数与插值 Kneser–Ney 平滑（:numref:`subsec_kneser-ney`）相比如何？:numref:`sec_language-model` 中 Kneser–Ney 三元语法达到的 $1.9$ 每字节比特数不能直接作标尺：那个数字测自剥离标点并转为小写的文本，而本节建模的是保留大小写、标点与换行的原始小说。因此我们在完全相同的 50,000 个 BPE 训练词元上拟合 Kneser–Ney $n$ 元语法（$n = 2, 3, 4$），并在 `val[32:]` 上评估——每个词元都作为其 32 词元验证窗口的最后一个目标被打分。

<!--en:dff26740-->
为了在完全相同的留出词元 `val[32:]` 上为训练好的 RNN 打分，我们选取末尾目标恰好覆盖 `val[32:]` 的验证窗口切片 `[start:stop]`。

<!--en:576dfbc0-->
在评估模式下以 1,024 窗口为批量将 `model` 跑过 `data.X[start:stop]`，收集覆盖全部 32 个窗口步的逐位置目标对数概率矩阵 `logp`。

<!--en:dedd5c8c-->
RNN 与三元语法的平均分几乎持平。它们的预测也相同吗？`logp` 的最后一列与 `lp_kn` 为完全相同的词元 `val[32:]` 打分，便于逐词元对比。我们同时评估两者的等权混合 $0.5\, P_\textrm{RNN} + 0.5\, P_\textrm{KN}$——将神经语言模型与计数语言模型结合的经典做法 :cite:`Mikolov.Kombrink.Burget.ea.2011`。

<!--en:5cbd35b8-->
两模型均值打平，逐词元却并非如此：约一半词元上 RNN 赋的概率更高，另一半则由三元语法胜出；而混合模型比三元语法再降约 0.06 每字节比特数，双双超越两个成员。

<!--en:7b751c7f-->
混合模型唯有在成员意见分歧处才能获益，可见两个模型从文本中学到了部分互补的知识。这反而让打平显得更耐人寻味：为何读入 32 词元历史的循环网络，最终和只回看两个词元的 Kneser–Ney 三元语法一样落在 $\approx 2.1$ 每字节比特数？为了查明训练好的 RNN 究竟用到了多长上下文，我们在窗口的每个位置 $1, \ldots, 32$ 上绘制其平均验证每字节比特数，并与 Kneser–Ney 三元基线对照。

<!--en:4c72dc90-->
诊断曲线揭开了打平之谜。几乎全部收益都来自第 2 个上下文词元，它将损失降低约 0.15（从约 2.3 降至约 2.14 每字节比特数）。第 3 个词元再贡献一两个百分点，而从位置 4 到位置 32 曲线完全走平。尽管前向传播中隐藏状态*可以*依赖全部 32 个词元，训练出的模型实际上只利用了最近两三个词元。

<!--en:d949a1e6-->
为何如此之短？一种解释是优化：教导单元利用远距离词元的梯度在回传途中每步衰减，我们在 :numref:`sec_bptt` 中会直接测量。另一种解释是数据：50,000 个训练词元里，超过两三个位置之前能提供可学信号的信息本来就寥寥无几。上方打印的 Kneser–Ney 结果佐证了第二种解释：它们纯靠计数拟合、不存在梯度消失，却在完全相同的位置饱和——三元比二元改善 0.15 每字节比特数，而四元比三元仅改善 0.01。本实验无法把两种解释剥离开来；干净的检验需要一种梯度能跨长滞后存活的模型在相同词元上训练，这正是 :numref:`chap_modern_rnn` 要构建的模型。

<!--en:6aa8a5c8-->
## 文本生成

<!--en:b410e663-->
训练完成后，语言模型通过 `predict` 自回归地生成文本：先在用户提供的前缀词元上预热隐藏状态，再生成 `num_tokens` 个续写词元，把每步选中的词元回馈作为下一步输入（当 `temperature=0.0` 时取贪心 argmax，否则从温度缩放后的 softmax 中采样；见 :numref:`sec_decoding`）。

<!--en:d510cc22-->
下面用贪心解码（`temperature=0.0`）测试 `model.predict`，以 `'The Time Traveller'` 为提示生成 50 个词元的续写。

<!--en:d85ce0df-->
由于贪心解码是确定性的，一旦隐藏状态再次落入近期出现过的短语附近，就会陷入无限循环——我们将在 :numref:`sec_decoding` 深入剖析并解决这一失效模式。

<!--en:d52bb9d8-->
## 简洁实现

<!--en:682f888a-->
框架内置的循环层将循环步与时间循环融合进了高度优化的底层内核。下面的 `RNN` 模块与 `RNNScratch` 保持相同的接口和初始化，而 `RNNLM` 继承 `RNNLMScratch` 并替换为内置嵌入层与线性层。

<!--en:609d0f40-->
Gluon 的循环层保留两个偏置向量，分别用于输入项与循环项。二者之和扮演 $\mathbf{b}_\textrm{h}$ 的角色，且初值均为零。Gluon 默认激活函数为 ReLU，因此这里显式指定 tanh。

<!--en:ad602df2-->
`nn.RNN` 保留两个偏置向量，分别用于输入项与循环项。二者之和扮演 $\mathbf{b}_\textrm{h}$ 的角色，且初值均为零。

<!--en:db30b25a-->
`SimpleRNN` 接收批量优先输入，因此 `forward` 在输入输出两端做转置。与 `RNNScratch` 一样，每个权重各自获得独立的初始化器实例。

<!--en:33109d39-->
Flax NNX 提供 `SimpleCell` 作为朴素循环单元。它接收单个时间步与显式隐藏状态，由 `nnx.RNN` 沿输入序列扫描执行。该单元仅输入投影带偏置、循环投影无偏置，因此与 `RNNScratch` 一样仅有一个偏置向量。

<!--en:2a748ce1-->
`nn.Embedding` 默认按 $\mathcal{N}(0, 1)$ 采样各行；`nn.Linear` 的权重则显式设定。

<!--en:0cf1b81e-->
为验证高层实现，我们使用相同超参数（$d = 512$、$h = 128$ 及暂退法）实例化 `RNN` 和 `RNNLM`。

<!--en:814872c1-->
现在在 `gradient_clip_val=1` 下训练 `RNNLM` 10 轮，融合循环内核仅用从零实现的一小部分挂钟时间即可跑完。

<!--en:c5c17e00-->
最后输出简洁模型的验证困惑度 `ppl_concise`，以及从 `'The Time Traveller'` 出发的 30 词元贪心续写。

<!--en:30ac03ff-->
## 小结

<!--en:3a785703-->
循环神经网络利用跨所有时间步共享的权重，根据当前输入与上一状态更新固定尺寸的隐藏状态，以将历史压缩进有损状态向量为代价，换取每步恒定的内存与计算开销。RNN 语言模型串联嵌入表、$\tanh$ 循环单元和词表规模的输出投影（占本节基线参数的 89%），通过教师强制训练以最小化逐词元交叉熵。全局梯度裁剪（:eqref:`eq_grad_clipping`）防止高学习率下梯度爆炸尖峰将训练带偏。在《时光机器》上，更宽的嵌入配合暂退法让 SGD 训练的 RNN 达到 $\approx 2.1$ 每字节比特数，追平插值 Kneser–Ney 三元语法：训练出的朴素 RNN 实际只利用了最近两三个词元的上下文。:numref:`sec_bptt` 将测量其梯度究竟能回传多远。

<!--en:2294243a-->
## 练习

<!--en:fe189bae-->
1. **分离输入乘积**。设 :eqref:`rnn_h_with_state` 中的输入与状态为 $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ 和 $\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$。
    1. 训练期间，一个窗口的全部输入 $\mathbf{X}_1, \ldots, \mathbf{X}_T$ 在计算第一时间步之前就已全部已知。$\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ 与 $\mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}}$ 两项乘积中，哪一项可以通过单次矩阵乘法一次算完全部 $T$ 步？两个因子的形状各是多少？哪一项必须留在跨时间步的顺序循环内部，为什么？
    1. 将留在循环内部的每步工作量与连结形式 $[\mathbf{X}_t, \mathbf{H}_{t-1}]$ 的每步工作量对比。在生成阶段，第 $t$ 步的输入是第 $t-1$ 步生成的词元。分离形式的优势在生成阶段还能保持吗？
   :exlabel:`ex_rnn-input-product`

<!--en:f74cda98-->
1. **暴露偏差**。教师强制（:numref:`subsec_teacher-forcing`）在每个训练步都以真实前缀为条件，而生成阶段每步都以模型自身先前输出为条件。由此产生的失配称为*暴露偏差*（exposure bias）:cite:`Ranzato.Chopra.Auli.ea.2016`。
    1. 设生成过程从模型的下一词元分布采样每个词元，且每当前缀正确时，模型给正确下一词元分配的概率为 $1 - \epsilon$。连续生成 $T$ 个词元零出错的概率是多少？代入 $\epsilon = 0.01$ 与 $T = 100$ 求值。
    1. *计划采样*（scheduled sampling）:cite:`Bengio.Vinyals.Jaitly.ea.2015` 在训练期间让模型接触自身输出：每步以一定概率将上一步预测采样的词元而非真实词元作为输入。这放弃了 :numref:`subsec_teacher-forcing` 所依赖的教师强制的哪条性质？这会如何改变一个训练窗口的计算方式？

<!--en:33a7f09f-->
1. **循环内部的固定窗口**。神经 $n$ 元语法读取最近 $m$ 个输入嵌入的固定窗口。在 :eqref:`rnn_h_with_state` 中取 $\phi$ 为恒等映射、$\mathbf{b}_\textrm{h} = \mathbf{0}$，并设状态维度为 $h = md$。
    1. 选取 $\mathbf{W}_{\textrm{xh}}$ 与 $\mathbf{W}_{\textrm{hh}}$，使得从 $\mathbf{H}_0 = \mathbf{0}$ 起步，对所有 $t \geq m$ 状态恰好等于连结 $\mathbf{H}_t = [\mathbf{X}_t, \mathbf{X}_{t-1}, \ldots, \mathbf{X}_{t-m+1}]$。
    1. 证明 $\mathbf{W}_{\textrm{hh}}^m = \mathbf{0}$，并解释为何这意味着超过 $m$ 步之前的输入对 $\mathbf{H}_t$ 毫无影响。
    1. 取 $d = 256$、$m = 20$ 时，上述构造需要多少个状态单元？解释状态仅有 256 个单元的 RNN 必须怎么做才能替代直接存储整段窗口。

<!--en:39513a7a-->
1. [code] **嵌入查表与矩阵乘法**。设 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 为嵌入表，$\mathbf{x}$ 存放含 $b$ 个词元的小批量词元编号。
    1. 分别通过按 $\mathbf{x}$ 索引 $\mathbf{E}$ 的行，以及将 $\mathbf{x}$ 的 $b \times |\mathcal{V}|$ 独热矩阵乘以 $\mathbf{E}$ 计算输入，验证两者一致。取 $d = b = 256$，在 $|\mathcal{V}| \in \{10^3, 10^4, 10^5\}$ 上分别计时，说明两者的运行时间如何随 $|\mathcal{V}|$ 增长。
    1. 用自动微分求所选行全部元素之和关于 $\mathbf{E}$ 的梯度。哪些行的梯度非零？当某词元在小批量中多次出现时，对应行里存放的是什么？对 $|\mathcal{V}| = 10^4$ 且均匀随机抽取 $b = 256$ 个编号的情形，估计收到非零梯度的行占比。

<!--en:4d502de9-->
1. **超越任意窗口的奇偶校验**。● 设 $x_1, x_2, \ldots$ 为比特序列，第 $t$ 步的期望输出为 $x_1 + \cdots + x_t$ 的奇偶性。
    1. 证明无论有限窗口 $m$ 多大，仅读取最近 $m$ 个输入的任何模型都无法在长度大于 $m$ 的序列每一步上给出正确输出。
    1. 设 $\phi$ 为阈值激活函数。构造一个形如 :eqref:`rnn_h_with_state`、含两个隐藏单元的 RNN，使其在任意序列长度的每一步输出都等于奇偶性。给出权重，并证明单个隐藏单元不足以完成任务。
    1. 为了保证后续所有步骤输出正确，隐藏状态至少必须保留关于 $x_1, \ldots, x_t$ 的多少比特信息？将此与 :numref:`subsec_rnn-constant-memory` 中“状态是有损固定尺寸摘要”的描述联系起来。

<!--en:b449ffe5-->
1. [code] **梯度裁剪消融实验**。只要 `gradient_clip_val` 为正，`d2l.Trainer` 就会施加投影 :eqref:`eq_grad_clipping`。
    1. 记录并绘制第 1 轮每次更新前未裁剪梯度的范数。裁剪触发有多频繁，集中在何时？
    1. 本节多数无裁剪运行在 `lr=4` 时剧烈跳动。不断将学习率减半，直到连续三次无裁剪运行训练时验证困惑度不再跳峰。它们训练 10 轮后的验证困惑度与 `lr=4` 的裁剪运行相比如何？由此可见梯度裁剪带来了什么？
    1. 将 `RNNScratch` 中的 $\tanh$ 替换为 ReLU，分别在有无裁剪下重新训练。此时还需要裁剪吗？从隐藏状态的值域出发解释其与 $\tanh$ 单元的差异。

<!--en:cc145ae6-->
1. [code] **可用历史长度**。每个训练窗口都从零状态起步，因此模型从未受过利用超过 `num_steps` 个上下文词元的训练，而按位置统计的损失表明它实际利用的还要少得多。相比之下，`predict` 会把状态跨整个前缀与每个生成词元一路传递下去。用两种方式在 512 个连续验证词元上评估训练好的模型：像训练时一样每 32 个词元重置状态为零，以及跨全部 512 个词元持续传递状态。比较两者的平均交叉熵。持续传递状态是帮了忙、帮了倒忙还是毫无差别？这一结果说明了模型在超出训练视界后所处的状态有何特点？

<!--en:afee1e6d-->
1. [code] **Adam 优化器**。改用 :numref:`sec_adam` 的 Adam 优化器而非 SGD 训练更宽嵌入的模型：继承 `RNNLMScratch`，重写 `configure_optimizers` 返回学习率为 0.003 的 Adam，保持裁剪阈值为 1。
    1. 取 `emb_dropout=0.2`，像上文对比那样为词元 `val[32:]` 打分，并将每字节比特数与 SGD 模型、Kneser–Ney 三元和四元语法，以及 $\lambda = 0.5$ 下 RNN 与三元语法的混合模型对比。
    1. 分别取 `emb_dropout=0.1` 和 0.2，记录每轮结束后的验证损失。验证损失在第几轮最低，之后发生了什么？
    1. 重新测量训练期间嵌入行移动了多远。为什么 Adam 比 SGD 推动得更远？

<!--en:03c85530-->
1. [code] **词表大小与每字节比特数**。● 在 `d2l.TimeMachine` 中分别取 `vocab_size` 为 512、1,024、2,048 和 4,096，重新训练更宽嵌入的模型。由于窗口总数随词表大小变化，按比例划分：先构建一次数据集读出 `n = len(data.X)`，再以 `num_train=int(0.8 * n)` 和 `num_val=n - int(0.8 * n)` 重新构建。（若在构建后修改 `data.num_train`，会跳过将验证词元隔离出训练目标的步骤。）这样每个模型都在几乎相同的文本区间上训练和验证。它们的逐词元困惑度不可比，因此按每字节比特数比较。
    1. 哪个词表大小给出最低的每字节比特数？
    1. 嵌入表参数量、输出层参数量以及语料词元长度各自如何随词表大小变化？哪项效应最能解释你测得的趋势？

<!--en:3b35e499-->
1. [code] **跨书泛化**。● 继承 `d2l.TimeMachine` 并重写 `_download`，返回 H. G. Wells 的另一部小说，例如《世界大战》（*The War of the Worlds*，古腾堡计划电子书 36 号），在其上训练词元化器与模型。
    1. 用新小说的词元化器同时编码两段文本，分别在新小说的留出文本与《时光机器》上评估模型，报告两者的困惑度与每字节比特数。
    1. 记 $s = \log_2(\textrm{ppl})$ 为逐词元惊奇度，$b$ 为评估文本的每词元字节数，则每字节比特数为 $s / b$。《时光机器》（TM）与新小说留出文本（own）的每字节比特数之比可分解为
       $$\frac{s_\textrm{TM}}{s_\textrm{own}} \cdot \frac{b_\textrm{own}}{b_\textrm{TM}}.$$
       第一个因子反映模型预测能力，第二个因子反映词元化器压缩率。分别测量这两个因子，哪一个偏离 1 更远？

<!--en:f1f28c08-->
[讨论](https://d2l.discourse.group/t/336)

<!--en:f55f9823-->
[讨论](https://d2l.discourse.group/t/486)

<!--en:a25c74e6-->
[讨论](https://d2l.discourse.group/t/1052)

<!--en:63d2c5d7-->
[讨论](https://d2l.discourse.group/t/18014)

<!--en:6096a66f-->
循环神经网络<br>**隐藏状态递推 · 权重共享 · 恒定内存 · 教师强制 · 梯度裁剪 · Kneser–Ney 对比 · 框架 API**

<!--en:c90cea75-->
::: {.slide title="为何固定窗口神经模型会撞上视界高墙"}

<!--en:726403da-->
[动机与隐变量自回归状态]{.kicker}

<!--en:9ad13ba0-->
- **参数线性增长与硬截断**：连结 $m$ 个宽度 $d$ 的嵌入每增加一阶滞后就多出 $d \times h$ 个权重（$d=64, h=128$ 时 $+8{,}192$），却对词元 $t - m - 1$ 依然盲视。

<!--en:a79209c3-->
- **共享权重循环状态**：**RNN** 将前缀压缩进固定尺寸向量 $\mathbf{h}_t \in \mathbb{R}^h$，每步用共享权重更新——在任意长度 $T$ 下保持参数量与每步计算量为 $O(1)$。

<!--en:1a8e05db-->
::: {.slide title="从 MLP 隐藏层走向循环状态"}

<!--en:bac143a7-->
[循环层形式化]{.kicker}

<!--en:6cfe2fa3-->
- **小批量记号**：批量大小 $b$、嵌入宽度 $d$、隐藏状态维度 $h$、词表大小 $q = |\mathcal{V}|$、非线性函数 $\phi = \tanh$。

<!--en:53298d65-->
- **五个共享参数张量**：$(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}}, \mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ 从 $\mathbf{H}_0 = \mathbf{0}$ 起在每个时间步重复使用。

<!--en:c1c8cb39-->
::: {.slide title="沿时间展开共享权重的 RNN"}

<!--en:73cb4c60-->
[时间展开与状态持久性]{.kicker}

<!--en:6b010e92-->
沿 $T$ 个时间步展开，RNN 就是一个每层共享完全相同权重 $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}})$ 的 $T$ 层深前馈网络：

<!--en:4cdc5a39-->
- **一维标量脉冲追踪**：考虑 $h_t = \tanh(x_t + 0.5\,h_{t-1})$，初值 $h_0 = 0$，输入脉冲 $(x_1, x_2, x_3) = (1, 0, 0)$：
  - $t = 1$：$h_1 = \tanh(1 + 0) = 0.76$
  - $t = 2$：$h_2 = \tanh(0 + 0.5 \times 0.76) = 0.36$
  - $t = 3$：$h_3 = \tanh(0 + 0.5 \times 0.36) = 0.18$

<!--en:ab60d366-->
- **循环记忆持续**：即便输入回到 $0$，初始脉冲仍随时间延续，衰减速率由 $\mathbf{W}_{\textrm{hh}}$ 控制。

<!--en:49847cd2-->
::: {.slide title="连结输入对比批量化输入投影"}

<!--en:951915fb-->
[线性代数与系统优化]{.kicker}

<!--en:63e0fdcd-->
- **为何分开保留两项乘积**：教师强制训练期间，窗口内全部 $T$ 个输入 $\mathbf{X}_1, \ldots, \mathbf{X}_T$ 预先已知。

<!--en:9f36cd84-->
- **将 $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$ 提出循环外**：框架把全部 $T$ 步输入投影合并为单次 $(Tb \times d) \times (d \times h)$ GPU 矩阵乘法，跨 $t$ 的顺序循环体内只留 $\mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$。

<!--en:d3a520fb-->
::: {.slide title="表达能力与 512 字节状态瓶颈"}

<!--en:777f701a-->
[理论能力与系统瓶颈]{.kicker}

<!--en:9f931c92-->
用递归隐藏状态取代有限窗口，带来了**无界视界**与**有限状态带宽**之间的根本权衡：

<!--en:3843e6a1-->
- **任何有限窗口 $m$ 都无解的任务（奇偶校验）**：要求模型每步 $t$ 输出比特累计和 $x_1 + \cdots + x_t$ 的奇偶性。翻转 $x_{t-m}$ 会改变第 $t$ 步真实奇偶性，却不改动最近 $m$ 位 $(x_{t-m+1}, \ldots, x_t)$，因此*每个* $m$ 窗口模型在 $T > m$ 时都会失效。2 单元阈值 RNN 却能对任意 $T$ 求解。

<!--en:3e085b58-->
- **恒定 512 字节内存占用**：由于 $\mathbf{H}_t$ 仅依赖 $(\mathbf{H}_{t-1}, \mathbf{X}_t)$，推理时更早激活可直接丢弃。$h = 128$ 个 `float32` 单元时，无论前缀是 10 词元还是 $10^6$ 词元，整条序列状态仅占 **$128 \times 4 = 512$ 字节**。

<!--en:a36e095e-->
- **有损压缩瓶颈**：从整个过去记住的每个细节都必须挤过这 512 字节——写入新信息不可避免地覆盖旧状态维度（不同于注意力随 $O(T)$ 增长的 KV 缓存）。

<!--en:932be8f3-->
::: {.slide title="RNN 语言模型架构与教师强制"}

<!--en:0f5dca6b-->
[端到端语言模型流水线]{.kicker}

<!--en:46e1b6a8-->
RNN 语言模型将循环单元夹在输入嵌入表 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 与词表规模输出层 $(\mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ 之间：

<!--en:7b93c8b3-->
- **逐步前向流水线**：
  1. **嵌入查表**：词元编号 $\mathbf{x}_t \in \{0, \ldots, |\mathcal{V}|-1\}^b$ 选取对应行 $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] \in \mathbb{R}^{b \times d}$（以 $O(1)$ 等价实现独热乘法 $\textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$，无需乘零）。
  2. **循环状态更新**：$\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}) \in \mathbb{R}^{b \times h}$。
  3. **下一词元分布**：$\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}) \in \mathbb{R}^{b \times |\mathcal{V}|}$。

<!--en:517d60a2-->
- **教师强制**：训练期间，第 $t$ 步始终送入语料中的**真实词元** $x_t$，使窗口内全部 $T$ 个交叉熵损失可在单次前向中求得。

<!--en:31bbf4e0-->
::: {.slide title="参数量与 FLOPs 究竟落在哪里？"}

<!--en:e96758c3-->
[参数量与计算量核算]{.kicker}

<!--en:19362e71-->
- **基线模型（$|\mathcal{V}| = 1{,}027, d = 64, h = 128$）**：共 $222{,}915$ 个参数，每词元 $156{,}032$ 次乘加（MAC）。

<!--en:6698858e-->
- **循环单元极小（占 $11.1\%$ 参数）**：$\mathbf{W}_{\textrm{xh}}$（$8{,}192$）与 $\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}$（$16{,}512$）合计仅 $24{,}704$ 个参数，占计算量的 $15.8\%$。

<!--en:7e7dfc01-->
- **词表层占主导（占 $88.9\%$ 参数）**：嵌入表 $\mathbf{E}$（$65{,}728$ 参数，$O(1)$ 查表）与输出投影 $\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$（$132{,}483$ 参数，占 $84.2\%$ FLOPs）主导了整体预算。

<!--en:ffed11ca-->
::: {.slide title="从零实现循环单元"}

<!--en:c8bf2621-->
[从零实现]{.kicker}

<!--en:9115e713-->
`RNNScratch` 以 $\sigma = 0.01$ 按 $\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}} \sim \mathcal{N}(0, \sigma^2)$ 初始化（初始谱半径 $\rho(\mathbf{W}_{\textrm{hh}}) \approx \sigma\sqrt{h} \approx 0.11$，确保初始平稳衰减），并沿形状 `(num_steps, batch_size, num_inputs)` 的 `inputs` 时间首轴循环：

<!--en:70f8ce36-->
::: {.slide title="从零实现循环单元（续）"}

<!--en:c8bf2621-2-->
[从零实现]{.kicker}

<!--en:e10119c5-->
::: {.slide title="嵌入查表与批量化输出投影"}

<!--en:e1ca47f7-->
[从零语言模型封装]{.kicker}

<!--en:d7067204-->
`RNNLMScratch` 先把批量优先的形状为 `(b, T)` 的词元编号 `X`转置为时间优先 `(T, b)` 再索引 `self.E`（$\mathcal{N}(0, 1)$），运行 `self.rnn`，再用单次批量矩阵乘法将堆叠隐藏状态 `(b, T, h)` 投影为 logit `(b, T, |V|)`：

<!--en:21d77543-->
::: {.slide title="嵌入查表与批量化输出投影（续）"}

<!--en:e1ca47f7-2-->
[从零语言模型封装]{.kicker}

<!--en:c9f625f4-->
**初始困惑度合理性校验**：由于 $\mathbf{W}_{\textrm{hq}} \sim \mathcal{N}(0, 0.01^2)$ 且 $\mathbf{b}_{\textrm{q}} = \mathbf{0}$，未训练模型输出近零 logit，产生均匀概率 $1/|\mathcal{V}|$、交叉熵 $\approx \log(1{,}027) = 6.93$ 奈特，以及初始困惑度 $\approx 1{,}027$。

<!--en:0b186194-->
::: {.slide title="全局梯度范数裁剪稳定更新"}

<!--en:757b4dd3-->
[优化安全护栏]{.kicker}

<!--en:2d773ca4-->
- **径向球面投影**：在不扭曲更新方向的前提下将全局欧氏梯度范数 $\|\mathbf{g}\|$ 封顶在 $\theta$，防止偶发雅可比尖峰把权重甩出损失盆地。

<!--en:5aa28271-->
::: {.slide title="带裁剪训练朴素 RNN 基线"}

<!--en:8bdc3a27-->
[基线训练与每字节比特数评估]{.kicker}

<!--en:1acf68fb-->
在 $50{,}000$ 个 32 词元重叠窗口（`batch_size = 1024`）上，用 $\eta = 4$、全局梯度裁剪 $\theta = 1$ 的 SGD 将 222,915 参数基线（$d = 64, h = 128$，无暂退法）训练 10 轮：

<!--en:0f733eff-->
- **截断窗口状态**：每个 32 词元窗口都以 $\mathbf{H}_0 = \mathbf{0}$ 初始化，将反向传播截断在 32 步内。

<!--en:16056a85-->
- **收敛表现**：经历颠簸的第 1 轮后，验证困惑度从 $1{,}027$ 降至约 $85$–$100$；困惑度 $95$ 对应 $\log_2(95) / 2.78 \approx 2.36$ 每字节比特数（随着 223k 参数过拟合 50k 词元，训练损失下降更快）。

<!--en:dd764c09-->
::: {.slide title="消融实验：缺少裁剪时的灾难性失稳"}

<!--en:041e3e39-->
[为何梯度裁剪不可或缺]{.kicker}

<!--en:fcd810ea-->
为了分离梯度裁剪的作用，在 $\eta = 4$ 下不加裁剪地训练三个完全相同模型的全新实例，将其验证困惑度轨迹与裁剪基线同图对比：

<!--en:7da81cf4-->
- **剧烈尖峰**：缺少 $\theta = 1$ 裁剪时，梯度爆炸步将参数甩出盆地，部分运行中验证困惑度飙升至远超 $1{,}027$ 的未训练水平。

<!--en:da3e44c7-->
- **终点收敛不可靠**：$\eta = 4$ 下多数无裁剪运行最终困惑度高于裁剪模型的两倍。

<!--en:0d4aa0ef-->
::: {.slide title="为何稀疏嵌入行在 SGD 下几乎纹丝不动"}

<!--en:d4759d1a-->
[诊断 SGD 嵌入瓶颈]{.kicker}

<!--en:03bb7cbf-->
测量 10 轮 SGD 后 $\mathbf{E}$ 全部 1,027 行的相对欧氏位移 $\|\mathbf{E}_{i,\textrm{final}} - \mathbf{E}_{i,\textrm{init}}\| / \|\mathbf{E}_{i,\textrm{init}}\|$，揭示了一个醒目的优化瓶颈：

<!--en:988550c2-->
- **稀疏与稠密梯度累积对比**：稠密权重 $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{W}_{\textrm{hq}})$ 累积一个小批量全部 $b \times T = 1{,}024 \times 32 = 32{,}768$ 个词元位置的梯度，而嵌入行 $\mathbf{E}_i$ *仅*从词元 $i$ 出现的寥寥几处接收梯度。

<!--en:2d97b70a-->
- **为何统一步长 SGD 卡住 $\mathbf{E}$**：除以 $32{,}768$ 使低中频词元行更新微弱（10 轮平均仅移动初始长度的约 $4\%$），$\mathbf{E}$ 几乎沦为冻结随机投影（Adam 等自适应优化器按坐标方差重缩放，可迅速推动 $\mathbf{E}$）。

<!--en:f86eaf3c-->
- **SGD 缓解之道**：将随机嵌入基从 $d = 64 \to 512$ 拓宽，为 $\mathbf{W}_{\textrm{xh}}$ 提供 $8\times$ 更丰富的特征，并加入暂退法（`emb_dropout = 0.1`、`dropout = 0.5`）抑制过拟合。

<!--en:fdbb9a50-->
::: {.slide title="更宽嵌入 + 暂退法达到约 2.1 每字节比特数"}

<!--en:7263ceb7-->
[正则化更宽模型]{.kicker}

<!--en:56062106-->
在完全相同的 SGD 调度（$\eta = 4, \theta = 1$，10 轮）下训练 $d = 512$、$h = 128$、`emb_dropout = 0.1`、`dropout = 0.5` 的 `RNNLMScratch`（$740{,}355$ 参数），将验证困惑度削减三分之一：

<!--en:8b74c607-->
- **有效抑制过拟合**：不同于无正则化的 $d = 64$ 基线，暂退法让训练与验证曲线紧贴：10 轮后两者损失仅差约 $0.3$ 奈特，而非约 $1$ 奈特。

<!--en:6a0ce83a-->
- **验证集提升**：验证困惑度从 $85\text{--}100$ 降至 $\sim 60$，每字节比特数从 $2.3\text{--}2.4$ 降至 $\mathbf{\approx 2.1\text{ bpb}}$。

<!--en:f5b49679-->
::: {.slide title="将 RNN 与 Kneser–Ney n 元语法正面对比"}

<!--en:eb709ea0-->
[神经模型对比经典计数基线]{.kicker}

<!--en:7cd6c4d9-->
训练好的 RNN（$\approx 2.1$ bpb）与在完全相同 50,000 个 BPE 词元上训练、于 `val[32:]` 评估的插值 Kneser–Ney $n$ 元语法（$n = 2, 3, 4$）相比如何？

<!--en:9bbd125c-->
- **在 $\approx 2.1$ bpb 几乎打平**：32 词元窗口的 RNN 与仅回看 2 或 3 个词元的 Kneser–Ney 三元语法（$2.09$ bpb）和四元语法（$2.08$ bpb）并驾齐驱。

<!--en:869ade2a-->
- **误差互补（Mikolov 等，2011）**：即便整体 bpb 几乎相等，RNN（连续语义表示）与 Kneser–Ney（精确词汇特异计数）在 $\approx 50\%$ 的验证词元上互有胜负；$50/50$ 混合 $0.5\,P_{\textrm{RNN}} + 0.5\,P_{\textrm{KN}}$ 比单独三元语法再省 $\approx 0.06$ bpb。

<!--en:3429193f-->
::: {.slide title="诊断 RNN 的有效上下文视界"}

<!--en:73a61aa9-->
[为何 RNN 与三元语法打平]{.kicker}

<!--en:e5c35f8b-->
为查明读入 32 词元历史的循环网络为何未能甩开三元语法，分别在窗口的每个位置 $k \in \{1, \ldots, 32\}$ 绘制验证每字节比特数（位置 $k$ 以 $k$ 个上下文词元为条件）：

<!--en:583234c1-->
- **从 $k = 1 \to 2$ 骤降，随后走平**：验证损失从 1 词元上下文的 $\approx 2.3$ bpb 降至 2 词元的 $\approx 2.14$ bpb，第 3 词元再降 $0.01$–$0.02$，随后**从位置 4 到位置 32 稳定走平在 $\approx 2.12$ bpb**。

<!--en:f6962e48-->
- **两大候选原因（此处尚未分离）**：*优化*——梯度每回传一步都在衰减（§{sec_bptt}）；*数据*——不使用梯度的 Kneser–Ney 计数也在同一位置饱和（$n = 2, 3, 4$ 分别为 $2.24 \to 2.09 \to 2.08$ bpb），说明 50,000 词元中更长程的信号本就有限。

<!--en:16b90f70-->
::: {.slide title="自回归文本生成与贪心循环"}

<!--en:7ef1b2c5-->
[推理与推演行为]{.kicker}

<!--en:fda9e23c-->
`predict` 方法先运行**前缀预热循环**逐个送入用户提示词元以构建 $\mathbf{H}_t$，再运行**自回归生成循环**将每步选中的新词元回馈作为下一步输入：

<!--en:59633459-->
::: {.slide title="自回归文本生成与贪心循环（续）"}

<!--en:7ef1b2c5-2-->
[推理与推演行为]{.kicker}

<!--en:ed338989-->
**为何贪心解码（`temperature=0.0`）会陷入循环**：由于循环更新与 $\operatorname*{argmax}_i o_i$ 都是确定性函数，一旦隐藏状态 $\mathbf{H}_t$ 重访先前某短语附近的状态，轨迹就会锁死在无限周期循环中（§{sec_decoding}）。

<!--en:1bfd8d04-->
::: {.slide title="借助框架 RNN 内核的简洁实现"}

<!--en:c8e3e606-->
[高层框架 API]{.kicker}

<!--en:951e58f9-->
框架内置循环神经网络层以融合内核取代手写 Python `for X in inputs:` 循环：

<!--en:aca3e9b6-->
::: {.slide title="借助框架 RNN 内核的简洁实现（续）"}

<!--en:c8e3e606-2-->
[高层框架 API]{.kicker}

<!--en:6239515a-->
`RNNLM` 换上内置嵌入层与全连接层：

<!--en:734a4434-->
::: {.slide title="验证简洁版 RNNLM 的训练与困惑度"}

<!--en:748522a6-->
[等价性与加速]{.kicker}

<!--en:c98e6cbc-->
保持权重初始化一致（循环单元与输出权重取 $\mathcal{N}(0, 0.01^2)$、嵌入取 $\mathcal{N}(0, 1)$），仅用 Python 循环的一小部分运行时间即可复现验证困惑度（$\sim 60$）以及循环贪心推演：

<!--en:371888f4-->
::: {.slide title="概念自测：张量形状、缩放与上下文视界"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:4c864519-->
检验对 RNN 参数缩放、批量化投影与模型集成的掌握：

<!--en:c7ca82ea-->
1. **隐藏状态维度翻倍（$h: 128 \to 256$）**：保持 $d = 64$ 与 $|\mathcal{V}| = 1{,}027$ 不变，将 $h$ 从 $128$ 翻倍至 $256$，(a) $\mathbf{E}$、(b) $\mathbf{W}_{\textrm{xh}}$ 和 $\mathbf{W}_{\textrm{hq}}$，以及 (c) $\mathbf{W}_{\textrm{hh}}$ 的参数量分别按什么精确倍数（$1\times, 2\times, 4\times$）缩放？

<!--en:c37d0441-->
2. **训练与推理时的批量化输入投影**：在 $T = 32$ 步窗口的教师强制训练中，可以在时间循环之前用单次矩阵乘法算完全部 32 步的 $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$。为何这一优化*不*适用于 32 步自回归文本生成？

<!--en:197be394-->
3. **为何 50/50 概率混合能约束惊奇度**：设在词元 $A$ 上 $P_{\textrm{RNN}}(A) = 0.50$、$P_{\textrm{KN}}(A) = 0.02$，在词元 $B$ 上 $P_{\textrm{RNN}}(B) = 0.02$、$P_{\textrm{KN}}(B) = 0.50$。比较两个独立模型与线性混合 $P_{\textrm{mix}} = \frac{1}{2}P_{\textrm{RNN}} + \frac{1}{2}P_{\textrm{KN}}$ 的总惊奇度比特数 $-\log_2 P(A) - \log_2 P(B)$。

<!--en:3e03515d-->
::: {.slide title="概念自测：张量形状、缩放与上下文视界（答案）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:557b98b6-->
**答案**：

<!--en:5d07996c-->
1. **(a) $1\times$**（$\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 与 $h$ 无关）；**(b) $2\times$**（$\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ 与 $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$ 随 $h$ 线性缩放）；**(c) $4\times$**（$\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$ 随 $h^2$ 平方缩放：$16{,}384 \to 65{,}536$）。

<!--en:41ccc705-->
2. **顺序因果依赖**：生成期间，必须等第 $t$ 步算完 $\mathbf{H}_t$、投影 $\mathbf{O}_t$ 并采样出 $x_{t+1}$，才能知道下一步的输入词元 $x_{t+1}$。

<!--en:201bf774-->
3. **独立模型**：各自耗费 $-\log_2(0.50) - \log_2(0.02) \approx 1.00 + 5.64 = 6.64\text{ bits}$。**混合模型**：$P_{\textrm{mix}}(A) = P_{\textrm{mix}}(B) = 0.26$，仅耗 $2 \times (-\log_2 0.26) \approx 3.89\text{ bits}$（节省 $2.75$ 比特，因为 $\frac{1}{2}(p+q) \ge \frac{1}{2}\max(p,q)$ 至多比更优专家多花 $1$ 比特）。

<!--en:a7226355-->
::: {.slide title="小结：RNN 语言模型一览"}

<!--en:408fcbdb-->
[本节要点]{.kicker}

<!--en:85e4e35f-->
| 组件 / 机制 | 数学形式 | 张量形状（$b, T, d, h, \lvert\mathcal{V}\rvert$） | 核心系统与统计洞见 |

<!--en:6420688d-->
| **嵌入查表** | $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] = \textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$ | $\mathbf{E}: (\lvert\mathcal{V}\rvert, d)$，$\mathbf{X}: (T, b, d)$ | $O(1)$ 按行索引；SGD 下稀疏梯度令低频行更新缓慢 |

<!--en:a53d8398-->
| **循环状态更新** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{W}_{\textrm{xh}}: (d, h)$，$\mathbf{W}_{\textrm{hh}}: (h, h)$，$\mathbf{H}_t: (b, h)$ | 仅占基线参数 $11\%$；任意长度 $T$ 下每序列仅占 $512$ 字节状态 |

<!--en:d2353111-->
| **输出投影** | $\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$，$\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{O}_t)$ | $\mathbf{W}_{\textrm{hq}}: (h, \lvert\mathcal{V}\rvert)$，$\mathbf{O}: (b, T, \lvert\mathcal{V}\rvert)$ | 占基线参数 $59\%$ 与每词元乘加 $84\%$，随 $\lvert\mathcal{V}\rvert$ 缩放 |

<!--en:fc9ff7c6-->
| **全局梯度裁剪** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | 跨全部 $\Theta$ 的全局范数 $\|\mathbf{g}\|$ | 防止爆炸雅可比尖峰在 $\eta = 4$ 下毁掉权重 |

<!--en:89b1cd36-->
| **有效上下文视界** | 窗口位置 $k \in \{1, \ldots, 32\}$ 处的损失 | $k \ge 4$ 起走平于 $\approx 2.12$ bpb | 朴素 $\tanh$ RNN 与 Kneser–Ney 三元打平：仅利用最近 2–3 个词元（梯度衰减、数据受限或两者兼有） |
