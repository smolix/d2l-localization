<!--en:619d9ce6-->
# 数值稳定性与模型初始化

<!--en:6b4ccaff-->
在 :numref:`sec_mlp-implementation` 中，用 $\mathcal{N}(0, 0.01^2)$ 权重初始化单隐藏层 MLP 虽然使第一轮进展缓慢，但网络随后恢复并达到了 $87\%$ 的准确率。如果沿用同样的 $\mathcal{N}(0, 0.01^2)$ 初始化堆叠*十个*宽度为 $256$ 的隐藏层，会发生什么？十轮过后，损失仍纹丝不动地停在 $\log 10 \approx 2.30$，准确率停在 $10\%$ 的随机猜测水平。反之，若用 $\mathcal{N}(0, 1)$ 初始化权重，激活值和梯度会大得惊人，单次 SGD 更新就会把权重推向极远，使下一次前向传播上溢为 `inf` 和 `NaN`。

<!--en:638f0ea2-->
如 :numref:`sec_backprop` 所示，在 $K$ 层网络中，前向激活值和反向梯度都要穿过 $K$ 个权重与斜率矩阵的连乘。除非每层都能保持信号方差、使乘性因子接近 $1$，否则信号要么按指数*消失*到零，要么按指数*爆炸*到无穷大。本节量化逐层方差传播，推导 *Xavier* 与 *He* 初始化，在 Fashion-MNIST 的 10 层 MLP 上验证它们，并证明为什么初始权重必须*随机*以打破隐藏单元之间的置换对称性。

<!--en:599549e0-->
## 梯度消失与梯度爆炸

<!--en:c29aeb4a-->
### 跨层连乘

<!--en:8a30052a-->
在宽度为 $h$、隐藏层为 $\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}$ 与 $\mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$ 的 $K$ 层 MLP 中，:numref:`sec_backprop` 给出的反向递推按下式将激活梯度向下传递一层：

<!--en:b878e592-->
将 :eqref:`eq_grad-step` 从顶层隐藏层 $K - 1$ 展开到第 $k$ 层，即可把第 $k$ 层的梯度写成 $K - 1 - k$ 个矩阵–斜率因子的连乘：

<!--en:cdfd896b-->
考虑单个样本经过宽度为 $h$ 的一层，其上游梯度行为 $\mathbf{g}'$、下游梯度行为 $\mathbf{g}$，权重 $w_{ij}$ 独立同分布且均值为 $0$、方差为 $\tau^2$。在初始化时将权重、斜率和上游梯度近似视为相互独立，则每个分量 $g_i = \sum_{j=1}^h w_{ij}\,\phi'(z_j)\,g'_j$ 的均方期望为

<!--en:d2d46673-->
经过 $t$ 层后，梯度的均方值会乘以 $\big(h\,\tau^2\,\mathbb{E}[\phi'(z)^2]\big)^t$。对对称分布的预激活值与 ReLU，有一半时间 $\phi'(z) \in \{0, 1\}$ 取 $1$，因此 $\mathbb{E}[\phi'(z)^2] = 1/2$，每层倍率为 $\frac{1}{2}h\tau^2$。在宽度 $h = 256$ 时：

<!--en:f73d5832-->
- 取 $\tau = 0.01$：倍率为 $256 \times 10^{-4} / 2 = 0.0128$，经过 $9$ 跳后梯度均方值衰减为原来的 $0.0128^9 \approx 10^{-17}$（**梯度消失**）。

<!--en:3e2701a1-->
- 取 $\tau = 1$：倍率为 $256 \times 1 / 2 = 128$，经过 $9$ 跳后梯度均方值膨胀为原来的 $128^9 \approx 10^{19}$（**梯度爆炸**）。

<!--en:e8d8a418-->
- 采用 sigmoid 激活函数（$\sigma'(z) \leq 1/4$，因此 $\mathbb{E}[\sigma'(z)^2] \leq 1/16$）：即便 $h\tau^2 = 1$，每层也会将梯度均方值至少压缩到原来的 $16$ 分之一 :cite:`bengio1994learning`。

<!--en:ca9168f5-->
下面用 `moments` 在初始化时的 10 层、宽度 256 网络上直接验证这三项预测：

<!--en:137fee9b-->
我们对比三种配置：$\tau = 0.01$ 的 ReLU（与 :numref:`sec_mlp-implementation` 相同）、$\tau = 1$ 的 ReLU，以及 $\tau^2 = 1/256$ 的 sigmoid（此时 $h\tau^2 = 1$，从而单独分离出激活函数的衰减效应）。

<!--en:f8e3de8f-->
在对数纵轴上，三条曲线都是直线，其斜率与解析倍率 :eqref:`eq_grad-factor` 吻合（第 1 层分别为 $10^{-17}$、$10^{19}$ 和 $5 \times 10^{-12}$）。

<!--en:0e079cbe-->
## 参数初始化

<!--en:5c833bd7-->
### Xavier 初始化

<!--en:77cbf842-->
如何选择初始权重方差 $\tau^2$，使每层倍率都等于 $1$？考虑含 $n_{\textrm{in}}$ 个输入（层的*扇入*，fan-in）和 $n_{\textrm{out}}$ 个输出（*扇出*，fan-out）的线性层 $o_j = \sum_{i=1}^{n_{\textrm{in}}} x_i w_{ij}$，其中权重 $w_{ij}$ 独立同分布且均值为 $0$、方差为 $\tau^2$，输入 $x_i$ 不相关且均值为 $0$、方差为 $\gamma^2$。在前向传播中，$\mathbb{E}[o_j] = 0$，且

<!--en:e5af2726-->
跨层保持前向方差需要 $n_{\textrm{in}}\tau^2 = 1$；由单位斜率下的 :eqref:`eq_grad-factor`，保持反向梯度方差需要 $n_{\textrm{out}}\tau^2 = 1$。当 $n_{\textrm{in}} \neq n_{\textrm{out}}$ 时，*Xavier 初始化*（又称 *Glorot 初始化* :cite:`Glorot.Bengio.2010`）取两者的平均：

<!--en:ef2affa7-->
即从 $\mathcal{N}\!\left(0, \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}\right)$ 或方差匹配的均匀分布 $U\!\left(-\sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}},\, \sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}}\right)$ 中采样权重。Xavier 初始化是线性层以及零中心单位斜率激活函数（如 $\tanh$）的标准选择。

<!--en:f236de38-->
### He 初始化

<!--en:14da1bfc-->
对于 ReLU 层，将对称零均值预激活值 $z$ 的负半轴置零会使其均方值减半：$\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$。只要权重零均值且独立，即便输入 $x_i = \mathrm{ReLU}(z_i)$ 的均值为正，$\mathbb{E}[o_j^2] = n_{\textrm{in}}\tau^2\,\mathbb{E}[x_i^2]$ 依然成立，因此激活均方值 $v^{(k)} = \mathbb{E}[(h_i^{(k)})^2]$ 经过一层 ReLU 后按如下方式演化：

<!--en:bd4df883-->
因此，要使 $v^{(k)} = v^{(k-1)}$ 随深度保持不变，必须将方差加倍：

<!--en:edd302ce-->
这就是 *He 初始化*（又称 *Kaiming 初始化* :cite:`He.Zhang.Ren.ea.2015`），是 ReLU 网络的默认方案（注意，除非显式指定 He 初始化，否则框架标准线性层往往默认使用 $1/(3n_{\textrm{in}})$、$1/n_{\textrm{in}}$ 或 Xavier）。

<!--en:982ea333-->
### 跨深度的激活值、梯度与训练

<!--en:9c31edf9-->
我们先在 10 层合成 ReLU 探针 `moments(*relu, ...)` 上对比 $\mathcal{N}(0, 0.01^2)$、Xavier（$\tau^2 = 1/256$）和 He（$\tau^2 = 2/256$）：

<!--en:17810156-->
可以看到，$\mathcal{N}(0, 0.01^2)$ 把第 10 层激活值压扁到 $\sim 10^{-19}$，Xavier 在每个 ReLU 层都将激活均方值减半（第 10 层降至 $\sim 2^{-10} \approx 10^{-3}$），而 He 初始化将激活值与梯度都稳定在 $O(1)$ 附近。为了观察这种方差传播如何支配真实训练，下面定义一个含 10 个隐藏层的 ReLU 分类器 `DeepMLP`，按规则 `std(n_in, n_out)` 为每层设置权重标准差：

<!--en:679f4878-->
三次运行共享完全相同的架构和超参数，仅改变 `std(n_in, n_out)`。下面对比它们的训练曲线和最终验证准确率。

<!--en:afdfdcfb-->
10 轮训练曲线与上述方差分析高度吻合：

<!--en:2eb8e19b-->
- 在 $\mathcal{N}(0, 0.01^2)$ 下，第 10 层激活值（$\sim 10^{-19}$）与第 1 层梯度（$\sim 10^{-17}$）完全消失，训练损失停在 $\log 10 \approx 2.30$，验证准确率停在 $10\%$。

<!--en:d6e96f7a-->
- 在 Xavier 下，每个 ReLU 层损失因子 $2$，使信号衰减为原来的 $2^{-10} \approx 10^{-3}$，导致第 1 轮起步偏慢，随后才恢复到 $80\%$ 以上的准确率。

<!--en:77545992-->
- 在 He 初始化下，全部 10 层的激活值与梯度都保持在 $1$ 的量级，训练损失从第 1 轮起即顺畅下降。

<!--en:54c68d86-->
不过，初始化并非深度的全部答案。方差论证仅描述第 $0$ 步的网络：一旦 SGD 移动了权重，就没有什么能保证 :eqref:`eq_grad-factor` 中的每层倍率仍接近 $1$。因此，数十乃至数百层的网络依赖贯穿整个训练过程的机制：规范化层（:numref:`sec_batch_norm`）在每一步重新缩放激活值，残差连接（:numref:`sec_resnet`）为信号和梯度提供绕过各层的通道，梯度裁剪（:numref:`sec_rnn`）则限制偶发的梯度爆炸。好的初始化让训练顺利起步，而这些机制在之后持续维系信号尺度。

<!--en:e65a6e87-->
## 隐藏单元间的对称性

<!--en:44ae8e55-->
为什么初始权重必须*随机*，而不能把 $\mathbf{W}^{(1)}$ 的每个元素都设为确定性常数 $c = \sqrt{2 / n_{\textrm{in}}}$？因为同一层中的隐藏单元具有置换对称性：若 $\mathbf{W}^{(1)}$ 的所有列初始相同（且 $\mathbf{W}^{(2)}$ 的所有行初始相同），每个隐藏单元就会算出相同的前向激活值、收到相同的反向梯度，并在每次 SGD 更新中迈出完全相同的步子，使含 256 个单元的隐藏层永久退化为单个有效神经元。下面在 16 单元层上验证：常数 He 尺度权重会产生完全相同的梯度列（单元间差异为 `0.00`），而随机 He 尺度权重则让每个单元获得不同的梯度方向：

<!--en:30ac03ff-->
## 小结

<!--en:a3dd97c5-->
在宽度为 $h$、初始权重方差为 $\tau^2$ 的 $K$ 层 MLP 中，每一层大约将激活值和梯度的均方值乘以 $h\tau^2\,\mathbb{E}[\phi'(z)^2]$；除非该因子接近 $1$，否则信号会随深度指数级消失或爆炸。Xavier 初始化令 $\tau^2 = 2/(n_{\textrm{in}} + n_{\textrm{out}})$ 以平衡线性层和 $\tanh$ 层的前向与反向方差；He 初始化将方差加倍至 $\tau^2 = 2/n_{\textrm{in}}$ 以抵消 ReLU 将负半轴置零的影响，使深层 ReLU 堆叠从第 1 轮起就能顺畅训练。由于同层隐藏单元具有置换对称性，权重还必须独立随机采样而不能设为常数，否则所有单元在整个训练期间都会收到相同的梯度与更新。在第 $0$ 步之后，更深的架构会将方差保持初始化与规范化层和残差连接配合使用，在权重演化过程中持续维持信号尺度。

<!--en:2294243a-->
## 练习

<!--en:48c5c491-->
1. **谱范数上界**。对单个样本（写成列向量），:eqref:`eq_grad-step` 将第 $k$ 层上方的梯度 $\mathbf{g}'$ 乘以矩阵 $\mathbf{M}^{(k)} = \mathbf{W}^{(k)} \operatorname{diag}\bigl(\phi'(\mathbf{z}^{(k)})\bigr)$，其中 $\operatorname{diag}(\cdot)$ 将向量元素置于零矩阵的对角线上，因此 :eqref:`eq_grad-product` 中的梯度等于 $K - 1 - k$ 个这类矩阵连乘再乘以顶层梯度。谱范数（最大奇异值）满足次乘性：$\|\mathbf{A}\mathbf{B}\|_2 \le \|\mathbf{A}\|_2 \|\mathbf{B}\|_2$。
    1. 根据定义 $\|\mathbf{A}\|_2 = \max_{\mathbf{x} \neq 0} \|\mathbf{A}\mathbf{x}\| / \|\mathbf{x}\|$ 证明次乘性。
    1. 用各因子的范数 $\|\mathbf{M}^{(k)}\|_2$ 给出梯度范数的上界。这些范数满足什么条件时，该上界不会随深度呈几何级数增长？
    1. 该不等式只是上界。解释为何上一问的条件能排除梯度爆炸却无法排除梯度消失，并给出两个等号成立的 $2 \times 2$ 矩阵，使其乘积的谱范数严格小于 1。

<!--en:4e3099cf-->
1. **其他对称性**。置换隐藏单元并非唯一不改变 MLP 函数的参数变换。考虑单隐藏层 MLP，其中隐藏单元 $j$ 的输入权重为 $\mathbf{w}_j$、偏置为 $b_j$、输出权重为 $\mathbf{v}_j$。
    1. 证明对 $\alpha > 0$ 有 $\textrm{ReLU}(\alpha z) = \alpha\, \textrm{ReLU}(z)$，并据此说明将 $(\mathbf{w}_j, b_j, \mathbf{v}_j)$ 替换为 $(\alpha \mathbf{w}_j, \alpha b_j, \mathbf{v}_j / \alpha)$ 不改变 ReLU 网络的函数。
    1. 找出一种单个隐藏单元的参数变换，使 $\tanh$ 网络的函数保持不变。
    1. 相同的隐藏单元是置换变换的不动点，从该不动点出发的梯度下降会一直停留在那里。找出在上一问变换下保持不变的单元参数，并证明若将 $\tanh$ 网络的所有权重和偏置初始化为零，梯度下降在每一步都只会更新输出偏置。

    *改编自 Simon Prince，[Understanding Deep Learning](https://udlbook.github.io/udlbook/)，习题 3.5、4.3 和 7.15。*

<!--en:baee39dd-->
1. **扇入缩放与平均扇入扇出缩放**。仿照 :citet:`He.Zhang.Ren.ea.2015`，考虑 $K$ 层线性网络，其中第 $k$ 层将 $n_{k-1}$ 个输入映射到 $n_k$ 个输出，权重方差为 $\tau_k^2$。由 :numref:`subsec_xavier` 的计算可知，第 $k$ 层将前向信号方差乘以 $n_{k-1}\tau_k^2$，将反向信号方差乘以 $n_k\tau_k^2$。
    1. 在每层令 $\tau_k^2 = 1/n_{k-1}$。证明前向方差保持不变，且在任意深度下反向方差的总变化因子均为 $n_K / n_0$。
    1. 令各层宽度交替为 $100, 400, 100, 400, \ldots$，且每层使用 Xavier 初始化。计算一对 $100 \to 400 \to 100$ 层将前向方差乘以的因子，以及经过 50 对后的总因子。
    1. 两条规则中，哪一条能对任意宽度序列都将前向与反向方差保持在初始值的与深度无关的常数倍以内？

<!--en:6086de9e-->
1. **ReLU 下的方差**。● :numref:`subsec_he_init` 中的推导追踪均方值 $\mathbb{E}[\textrm{ReLU}(z)^2]$ 而非方差，因为下一层的预激活值 $o = \sum_i x_i w_i$（输入 $x_i = \textrm{ReLU}(z_i)$，权重独立且零均值）无论 $x_i$ 的均值为何，均满足 $\textrm{Var}[o] = n_\textrm{in}\tau^2 \mathbb{E}[x_i^2]$。
    1. 对 $z \sim \mathcal{N}(0, \nu^2)$，计算 $\mathbb{E}[\textrm{ReLU}(z)]$ 和 $\textrm{Var}[\textrm{ReLU}(z)]$，并证明其方差等于 $\left(\tfrac{1}{2} - \tfrac{1}{2\pi}\right)\nu^2$ 而非 $\tfrac{1}{2}\nu^2$。
    1. 一种容易诱人误用的捷径是在 Xavier 推导中用 $\textrm{Var}[x_i]$ 代替 $\mathbb{E}[x_i^2]$。证明该捷径会给出 $\tau^2 = 2 / \bigl(n_\textrm{in}(1 - 1/\pi)\bigr)$ 而非 $2/n_\textrm{in}$，并计算按此初始化的每层 ReLU 实际将均方值乘以的因子以及 50 层的总因子。

<!--en:88cff96b-->
1. [code] **tanh 网络**。● 将 :numref:`subsec_variance_propagation` 中的 ReLU 换成 $\tanh$，使用 Xavier 初始化和 50 层网络重复测量。此时每层将输入均方值 $m$ 映射到 $m' = \mathbb{E}[\tanh(z)^2]$，其中 $z$ 近似服从 $\mathcal{N}(0, m)$。
    1. 利用小 $z$ 时的近似 $\tanh(z)^2 \approx z^2 - \tfrac{2}{3}z^4$ 证明 $m' \approx m - 2m^2$。经过多层后，均方值是保持恒定、呈几何衰减，还是衰减得更慢？证明当 $k$ 较大时第 $k$ 层的均方值约为 $1/(2k)$。
    1. 在对数坐标上绘制实测均方值随层数的变化以验证该预测。梯度又会如何变化？

<!--en:8491e425-->
[讨论](https://d2l.discourse.group/t/103)

<!--en:8a1e9085-->
[讨论](https://d2l.discourse.group/t/104)

<!--en:343f3bc1-->
[讨论](https://d2l.discourse.group/t/235)

<!--en:cf9d931e-->
[讨论](https://d2l.discourse.group/t/17986)

<!--en:1e42f171-->
数值稳定性与方差保持初始化<br>**消失与爆炸连乘 · 逐层方差缩放 · Xavier 与 He 初始化 · 打破对称性**

<!--en:36794125-->
::: {.slide title="10 层 MLP 为何在 N(0, 0.01²) 或 N(0, 1) 下失效"}

<!--en:c58ff381-->
[深度瓶颈]{.kicker}

<!--en:34852d63-->
- **过小**（$\mathcal{N}(0, 0.01^2)$）：宽 $h = 256$ 下经过 $9$ 跳，梯度均方值缩至 $10^{-17}$，损失卡在 $\log 10 \approx 2.30$（$10\%$ 随机猜测）。

<!--en:7f9873eb-->
- **过大**（$\mathcal{N}(0, 1)$）：经过 $9$ 跳，梯度均方值爆至 $10^{19}$；更深堆叠在第 $1$ 步就超过 `float32` 上限 $3.4 \times 10^{38}$ 上溢为 `inf`/`NaN`。

<!--en:6afdc5ed-->
- **方差保持原则**：从第 $0$ 步起，前向激活值与反向梯度在每层都须保持 $O(1)$ 方差。

<!--en:63fbf695-->
::: {.slide title="反向梯度是各层矩阵的连乘"}

<!--en:afa11a40-->
[消失与爆炸连乘]{.kicker}

<!--en:28b55daf-->
- **跨层矩阵连乘**：从第 $K-1$ 层展开至第 $k$ 层，连乘 $t = K - 1 - k$ 个矩阵–斜率算子 $\odot\,\phi'(\mathbf{Z}^{(l)})\mathbf{W}^{(l)\top}$。

<!--en:94c763b1-->
- **指数敏感性**：即便每层仅偏离 $10\%$，累积 $50$ 层后也变为 $0.9^{50} \approx 0.005$（消失）或 $1.1^{50} \approx 117$（爆炸）。

<!--en:0a6509db-->
::: {.slide title="逐层梯度方差倍率：hτ²𝔼[φ′(z)²]"}

<!--en:e56c9270-->
[解析方差缩放]{.kicker}

<!--en:7fd2d082-->
- **ReLU**（$\mathbb{E}[\phi'(z)^2] = 1/2$）：$h = 256$ 时，$\tau = 0.01$ 每层乘 $0.0128\times$（$9$ 跳后 $10^{-17}$），$\tau = 1$ 每层乘 $128\times$（$9$ 跳后 $10^{19}$）。

<!--en:220b0a96-->
- **sigmoid**（$\mathbb{E}[\sigma'(z)^2] \le 1/16$）：即便 $h\tau^2 = 1$，每层方差仍至少有 $16\times$ 收缩（$9$ 跳后 $\le 1.5 \times 10^{-11}$）。

<!--en:c5fffff4-->
::: {.slide title="10 层网络上的实证验证"}

<!--en:94c7300a-->
[测量梯度消失与爆炸]{.kicker}

<!--en:af5e246f-->
- **设置**：三种初始化配置下，10 层、宽 256 网络在初始化时的激活与梯度均方值。

<!--en:4a136dca-->
- **对数轴上的直线**：每层将均方值乘以恒定因子，在半对数图上呈直线。

<!--en:f3871358-->
- **第 1 层预测与实测**：
  - ReLU，$\tau = 0.01$：$\sim 10^{-17}$（消失）
  - ReLU，$\tau = 1$：$\sim 10^{19}$（爆炸）
  - sigmoid，$\tau = 1/16$：$\sim 5 \times 10^{-12}$

<!--en:edaf5129-->
::: {.slide title="为何缩放权重后 sigmoid 仍会梯度消失"}

<!--en:9c46fa1f-->
[消失与爆炸机制]{.kicker}

<!--en:81af88af-->
- **sigmoid 的两难**：因 $\sigma'(z) \le 1/4$，令 $h\tau^2 = 1$ 会使每层梯度方差除以 $\ge 16$；放大权重（$h\tau^2 \ge 16$）又将预激活值 $z$ 推入饱和尾部（$|z| \gg 3$），使 $\sigma'(z) \to 0$ 更快。

<!--en:5ba738db-->
- **梯度爆炸破坏步长条件**：当第 1 层梯度是第 10 层的 $10^9\times$ 时，任何单一学习率 $\eta$ 都无法同时训练两层。

<!--en:0cc72979-->
::: {.slide title="前向与反向方差平衡：Xavier 初始化"}

<!--en:76c01ec8-->
[Xavier（Glorot）初始化]{.kicker}

<!--en:2aecfc5e-->
- **双重保持准则**：保持前向方差需 $n_{\textrm{in}}\tau^2 = 1$，保持反向梯度方差需 $n_{\textrm{out}}\tau^2 = 1$。

<!--en:2cbfd82c-->
- **Xavier 折中**（Glorot & Bengio, 2010）：取扇入与扇出的均值 $\frac{1}{2}(n_{\textrm{in}} + n_{\textrm{out}})\tau^2 = 1 \implies \tau^2 = \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$。

<!--en:ef375c98-->
::: {.slide title="面向 ReLU 网络的 He（Kaiming）初始化"}

<!--en:c732d6f8-->
[He 初始化]{.kicker}

<!--en:75161159-->
- **ReLU 使二阶矩减半**：将对称零均值预激活值 $z$ 的负半轴置零，得 $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$。

<!--en:c6f37b02-->
- **He / Kaiming 规则**（He et al., 2015）：将权重方差加倍至 $\tau^2 = 2 / n_{\textrm{in}}$，使 $\frac{1}{2}n_{\textrm{in}}\tau^2 = 1$ 在任意深度 ReLU 堆叠上成立。

<!--en:822722b9-->
::: {.slide title="10 层 ReLU 实测激活方差"}

<!--en:df02c2d8-->
[深度下的 Xavier 与 He 对比]{.kicker}

<!--en:607b82f1-->
- **设置**：三种初始化下的 10 层宽 $h = 256$ ReLU 网络；Xavier 与 He 每层相差 2 倍。

<!--en:178ca3f1-->
- **$\mathcal{N}(0, 0.01^2)$**：第 10 层坍缩至 $\sim 10^{-19}$。

<!--en:3c42d7f9-->
- **Xavier**（$\tau^2 = 1/h$）：每层 ReLU 乘以 $1/2$，10 层衰减至 $2^{-10} \approx 10^{-3}$。

<!--en:998fed5d-->
- **He**（$\tau^2 = 2/h$）：全部 10 层中，激活均方值与反向梯度均方值均稳定在 $1$ 附近（约 $2$ 倍以内）。

<!--en:b2b0a80f-->
::: {.slide title="构建参数化的 10 层 DeepMLP"}

<!--en:58b892f1-->
[深层网络构建]{.kicker}

<!--en:396523d9-->
为检验初始权重尺度如何决定可训练性，`DeepMLP(std, lr, depth=10, width=256)` 堆叠 $10$ 个隐藏 ReLU 层（$784 \to 256 \times 10 \to 10$），并按 `std(n_in, n_out)` 初始化每层权重标准差：

<!--en:0c33c1bf-->
::: {.slide title="在 Fashion-MNIST 上训练 10 层 MLP"}

<!--en:e1f62e58-->
[对真实训练的影响]{.kicker}

<!--en:ff060616-->
- **设置**：10 隐藏层 ReLU `DeepMLP`（$784 \to 256 \times 10 \to 10$），在 Fashion-MNIST 上以 $\eta = 0.05$ 训练 10 轮。

<!--en:a37fd9a7-->
- **$\mathcal{N}(0, 0.01^2)$**：完全无法训练，损失停在 $\log 10 \approx 2.30$（准确率 $10\%$）。

<!--en:e075bf74-->
- **Xavier**：因 $2^{-10}$ 信号衰减导致第 1 轮偏慢，随后恢复到 $80\%$ 以上准确率。

<!--en:da1becf4-->
- **He 初始化**：第 1 轮起训练损失即迅速下降，顺利达到 $85$–$87\%$ 验证准确率。

<!--en:9cec53a9-->
::: {.slide title="注意：框架默认初始化通常不是 He" only="pytorch"}

<!--en:81d0cf5f-->
[框架默认初始化陷阱]{.kicker}

<!--en:0b5ea8d0-->
框架标准线性层并*不*默认采用 He 初始化；在深层纯 ReLU 堆叠中沿用默认值会导致信号逐层衰减：

<!--en:70fe5b9b-->
| 框架层 | 内置默认分布 | 权重方差 $\tau^2$ | ReLU 倍率 $\frac{1}{2}h\tau^2$（$h = 256$） |

<!--en:d41ca2ae-->
| **PyTorch** `nn.Linear` | $U(-1/\sqrt{n_{\textrm{in}}}, 1/\sqrt{n_{\textrm{in}}})$ | $\frac{1}{3 n_{\textrm{in}}}$ | 每层 $\frac{1}{6} \approx 0.167$ |

<!--en:a176ba22-->
| **显式 He 正态** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **每层 $1.000$** |

<!--en:af974185-->
::: {.slide title="注意：框架默认初始化通常不是 He" only="tensorflow"}

<!--en:81d0cf5f-2-->
[框架默认初始化陷阱]{.kicker}

<!--en:0b5ea8d0-2-->
框架标准线性层并*不*默认采用 He 初始化；在深层纯 ReLU 堆叠中沿用默认值会导致信号逐层衰减：

<!--en:70fe5b9b-2-->
| 框架层 | 内置默认分布 | 权重方差 $\tau^2$ | ReLU 倍率 $\frac{1}{2}h\tau^2$（$h = 256$） |

<!--en:99c8d8d8-->
| **TensorFlow** `Dense` | Glorot 均匀分布（$n_{\textrm{in}} = n_{\textrm{out}} = h$） | $\frac{1}{n_{\textrm{in}}}$ | 每层 $\frac{1}{2} = 0.500$ |

<!--en:a176ba22-2-->
| **显式 He 正态** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **每层 $1.000$** |

<!--en:d45ea19f-->
::: {.slide title="注意：框架默认初始化通常不是 He" only="jax"}

<!--en:81d0cf5f-3-->
[框架默认初始化陷阱]{.kicker}

<!--en:0b5ea8d0-3-->
框架标准线性层并*不*默认采用 He 初始化；在深层纯 ReLU 堆叠中沿用默认值会导致信号逐层衰减：

<!--en:70fe5b9b-3-->
| 框架层 | 内置默认分布 | 权重方差 $\tau^2$ | ReLU 倍率 $\frac{1}{2}h\tau^2$（$h = 256$） |

<!--en:395606e2-->
| **JAX / Flax** `nnx.Linear` | LeCun 正态分布 $\mathcal{N}(0, 1/n_{\textrm{in}})$ | $\frac{1}{n_{\textrm{in}}}$ | 每层 $\frac{1}{2} = 0.500$ |

<!--en:a176ba22-3-->
| **显式 He 正态** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **每层 $1.000$** |

<!--en:7188d439-->
::: {.slide title="注意：框架默认初始化通常不是 He" only="mxnet"}

<!--en:81d0cf5f-4-->
[框架默认初始化陷阱]{.kicker}

<!--en:0b5ea8d0-4-->
框架标准线性层并*不*默认采用 He 初始化；在深层纯 ReLU 堆叠中沿用默认值会导致信号逐层衰减：

<!--en:70fe5b9b-4-->
| 框架层 | 内置默认分布 | 权重方差 $\tau^2$ | ReLU 倍率 $\frac{1}{2}h\tau^2$（$h = 256$） |

<!--en:5f412ff8-->
| **MXNet** `nn.Dense` | 均匀分布 $U(-0.07, 0.07)$ | $\frac{0.07^2}{3} \approx 0.00163$ | 每层 $\approx 0.209$ |

<!--en:a176ba22-4-->
| **显式 He 正态** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **每层 $1.000$** |

<!--en:51a32fc7-->
::: {.slide title="打破对称性：权重为何不能设为常数"}

<!--en:2eb43f08-->
[置换对称性]{.kicker}

<!--en:68a045b5-->
为何不能把 $\mathbf{W}^{(1)}$ 的每个元素都确定性地设为常数 $c = \sqrt{2/n_{\textrm{in}}}$（它恰好满足 He 均方值 $c^2 = 2/n_{\textrm{in}}$）？

<!--en:05f80feb-->
- **置换不变性**：同时置换 $\mathbf{W}^{(1)}$ 的列与 $\mathbf{W}^{(2)}$ 对应的行，MLP 的输出保持不变。

<!--en:cdd4e784-->
- **SGD 的确定性不动点**：若 $\mathbf{W}^{(1)}$ 各列初始均为 $c$ 且 $\mathbf{W}^{(2)}$ 各行初始均为 $c_{\textrm{out}}$，所有隐藏单元收到完全相同的梯度（上图差异 `0.00`）并永久保持一致，宽度 $h$ 退化为 $1$ 个有效单元。

<!--en:e0e6ac62-->
::: {.slide title="单靠初始化在训练中无法解决的问题"}

<!--en:62517a61-->
[初始化的局限]{.kicker}

<!--en:afea9464-->
- **第 1 步后的相关性漂移**：$\mathrm{Var}[o_j] = n_{\textrm{in}}\tau^2\gamma^2$ 假设第 $0$ 步权重与输入独立；SGD 更新 $\mathbf{W}^{(k)}$ 后，层增益可能偏离 $1$。

<!--en:5864a9b8-->
- **ReLU 重缩放对称性**：因 $\alpha > 0$ 时 $\mathrm{ReLU}(\alpha z) = \alpha\,\mathrm{ReLU}(z)$，输入权重乘 $\alpha$、输出权重乘 $1/\alpha$ 不改变函数却扭曲梯度范数。

<!--en:720b02ec-->
- **深层架构稳定机制**（$K \ge 50$）：将 He/Xavier 初始化与 **BatchNorm / LayerNorm** 以及**残差跳跃连接**结合。

<!--en:d3f14a32-->
::: {.slide title="概念自测：初始化尺度与对称性"}

<!--en:ffcb46a8-->
[自测]{.kicker}

<!--en:603c9650-->
检验对方差传播与打破对称性的理解：

<!--en:8f97d295-->
1. **He 尺度计算**：对于 Fashion-MNIST ReLU MLP 的第一层（$n_{\textrm{in}} = 784 \to n_{\textrm{out}} = 256$），Xavier 与 He 各自给出的权重标准差 $\tau$ 是多少？

<!--en:0979bfea-->
2. **Leaky ReLU 初始化**：设隐藏层采用 Leaky ReLU $\phi(z) = \max(z, \alpha z)$（$\alpha = 0.1$）。对对称零均值 $z$，$\mathbb{E}[\phi'(z)^2]$ 是多少？保持均方值不变的权重方差 $\tau^2$ 是多少？

<!--en:b0dab5ba-->
3. **偏置打破对称性**：若所有权重初始化为零（$\mathbf{W}^{(1)} = \mathbf{0}, \mathbf{W}^{(2)} = \mathbf{0}$），仅将 $\mathbf{b}^{(1)}$ 初始化为互不相同的随机数，能否在第 1 步打破隐藏单元对称性？

<!--en:557b98b6-->
**答案**：

<!--en:9e4a8204-->
1. **第一层 $\tau$**：Xavier 得 $\tau = \sqrt{2/(784 + 256)} = \sqrt{2/1040} \approx 0.0439$；He 得 $\tau = \sqrt{2/784} = 1/19.8 \approx 0.0505$（为 $0.01$ 的 $5\times$）。

<!--en:5ea0a7f4-->
2. **Leaky ReLU**：$z > 0$ 时 $\phi'(z)^2 = 1$（概率 $1/2$），$z < 0$ 时为 $\alpha^2$（概率 $1/2$），因此 $\mathbb{E}[\phi'(z)^2] = \frac{1 + \alpha^2}{2}$，$\tau^2 = \frac{2}{(1 + \alpha^2)n_{\textrm{in}}}$。

<!--en:3e6d2b8c-->
3. **零权重**：若 $\mathbf{W}^{(2)} = \mathbf{0}$，则 $\partial L / \partial \mathbf{H} = (\partial L / \partial \mathbf{O})\mathbf{W}^{(2)\top} = \mathbf{0}$，无论 $\mathbf{b}^{(1)}$ 为何，第 1 步*所有*隐藏单元均有 $\partial L / \partial \mathbf{W}^{(1)} = \mathbf{0}$。随机权重不可或缺。

<!--en:236a66ff-->
::: {.slide title="小结：数值稳定性与模型初始化"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:07434fe5-->
| 初始化 / 机制 | 权重方差 $\tau^2$ | 每层倍率（$\text{ReLU}$） | 10 层信号缩放 | 深度学习作用与表现 |

<!--en:13dee1ec-->
| **小固定方差** $\mathcal{N}(0, 0.01^2)$ | $10^{-4}$ | $\frac{1}{2}h(10^{-4}) = 0.0128$ | $\sim 10^{-17}$（消失） | 冻结浅层；10 层 MLP 卡在 $\log 10$ |

<!--en:ecd409c2-->
| **大固定方差** $\mathcal{N}(0, 1)$ | $1$ | $\frac{1}{2}h(1) = 128$ | $\sim 10^{19}$（爆炸） | `float32` 上溢为 `inf`/`NaN` 或使 SGD 失稳 |

<!--en:a5df54e8-->
| **sigmoid**（$\sigma(z)$） | $1/n_{\textrm{in}}$ | $\mathbb{E}[\sigma'(z)^2] \le 1/16$ | $\le 16^{-9} \approx 10^{-11}$ | 斜率 $\le 1/4$ 加尾部饱和导致梯度消失 |

<!--en:334271e3-->
| **Xavier / Glorot** | $\frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$ | ReLU 为 $\frac{1}{2}$；$\tanh$ 为 $1$ | ReLU 下 $2^{-10} \approx 10^{-3}$ | 线性、$\tanh$ 与注意力投影层的标准选择 |

<!--en:f10688e3-->
| **He / Kaiming** | $\frac{2}{n_{\textrm{in}}}$ | $\frac{1}{2}n_{\textrm{in}}\bigl(\frac{2}{n_{\textrm{in}}}\bigr) = 1$ | 各层均为 $\approx 1.0$ | ReLU/GELU 网络标准选择；深层立即开始收敛 |

<!--en:9e2c6d60-->
| **常数权重**（$w_{ij} = c$） | $c^2 = 2/n_{\textrm{in}}$ | 保持范数，秩为 $1$ | 所有列相同 | 无法打破置换对称性；$h$ 个单元等效为 $1$ 个 |
