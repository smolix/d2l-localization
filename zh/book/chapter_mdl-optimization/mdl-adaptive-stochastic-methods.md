<!--en:f28333bc-->
# 自适应方法

<!--en:b4d32036-->
本书中的 Transformer 与大多数大型神经网络一样，都是用 Adam 或其变体 AdamW（:numref:`sec_adamw`）而非普通随机梯度下降训练出来的。首要原因在于步长。:numref:`sec_mdl-stochastic-gradient-methods` 中的方法对所有坐标施加同一个步长，仅随时间调整它。然而现代网络拥有 $10^7$ 至 $10^{11}$ 个参数，各方向曲率相差好几个数量级且事先未知。当所有坐标共享一个步长时，最陡方向锁死了步长，平缓方向几乎纹丝不动。本节追问：优化器如何仅凭梯度就为每个坐标选出各自独立的步长——以及这一策略会在何处失效。

<!--en:6cd120e1-->
贯穿本章的示例足以说明其中利害。考虑从 $(1, 1)$ 出发的窄谷 $f(\mathbf{x}) = \tfrac12\bigl(x_1^2 + 1000\, x_2^2\bigr)$。采用最优单一固定步长 $\eta = 2/1001$ 的梯度下降需要 6,160 步才能把 $f$ 压到 $10^{-8}$ 以下，因为小到足以让 $x_2$ 稳定的步长对 $x_1$ 而言只有理想步长的千分之一。:numref:`sec_mdl-gradient-based-optimization` 中的重球动量将上一步的一定比例加到新步上，把步数压缩到 296 步。（这两个步数略低于该节所引的 $6{,}908$ 步与 $315$ 步，因为那一节按到最小值点的距离停止，而本节按 $f$ 的函数值停止。）若优化器纯粹从已观测到的梯度中为每个坐标估计独立步长，只需几十步即可完成。更惊人的是这一步数不依赖什么：即便把山谷再压窄一百倍，迭代次数也只增加六步。

<!--en:3879fea3-->
这类吸睛的数字很容易跑出来，也很容易被误读，因此本节用相当篇幅确保比较的公平性：我们让重球动量运行在理论最优配置上，给 Adam 提供简单的步长网格扫描，还将山谷旋转 $45^\circ$。在这一更公平的检验下，Adam 的优势看起来与初看数字时的印象大相径庭。

<!--en:bf050975-->
背后的机制十分简单：像 AdaGrad、RMSProp 和 Adam 那样，将每个坐标的步长除以该坐标历史梯度的均方根。我们首先证明这种归一化让 Adam 对各坐标的尺度完全盲视，随后顺着这一对称性追到它失效的边界：旋转山谷、周期性凸损失序列、权重衰减、训练最初几步以及线性层的矩阵结构。本节分量最重的是两条结论：尺度不变性命题与 AdamW 的不动点分析；AdaGrad 的遗憾界以及末尾的结构化预条件子初读时可略过。贯穿本节，$t$ 标记优化器步数，$h_i$ 表示第 $i$ 个坐标的曲率，$\lambda$ 为权重衰减系数。

<!--en:b8cb0084-->
## 逐坐标步长

<!--en:048b9652-->
### 对角二次函数

<!--en:9f17ce41-->
梯度下降在二次函数上需要正比于条件数 $\kappa = h_{\max}/h_{\min}$ 的步数，因为它的单一固定步长必须低于 $2/h_{\max}$（:numref:`sec_mdl-gradient-based-optimization`）。最容易看清补救办法的场景是二元对角二次函数：

<!--en:40c33980-->
由于每个偏导数只依赖自身坐标，没有任何理由强迫两个坐标共享同一个步长。为每个坐标配备独立步长 $\eta_i$ 后，$x_i$ 更新为 $x_i - \eta_i h_i x_i = (1 - \eta_i h_i)\, x_i$，取 $\eta_i = 1/h_i$ 即可一步把每个坐标送回零点。对 $h = (1, 1000)$，理想步长为 $1$ 与 $10^{-3}$。这就是对角 Hessian 上的牛顿法，条件数从迭代次数中彻底消失。

<!--en:9c090f49-->
然而在这套理想方案与实用优化器之间横亘着两道障碍：曲率 $h_i$ 未知且在训练中不断变化，观测到的梯度又是含噪的小批量估计。因此我们只能仅凭梯度推断各坐标的步长，用梯度幅值作为代理。在对角二次函数上，梯度分量 $g_i = h_i x_i$ 的幅值为 $h_i |x_i|$。当各坐标量级相近时，梯度大的坐标曲率也大，除以梯度幅值就相当于除以曲率。但当各坐标本身尺度悬殊时，$g_i/|g_i|$ 仍具单位幅值：归一化只是将每步移动距离固定为 $\eta$，而非走真正的牛顿步 $x_i$。

<!--en:6bfb8f01-->
### AdaGrad

<!--en:e90d9fc2-->
曲率悬殊只是为每个坐标分配独立步长的原因之一；第二个独立原因是各坐标被更新的频率大不相同。像 $\eta/\sqrt{t}$ 这样的全局递减步长——在线与非光滑凸优化中的经典选择——对所有坐标一视同仁。假设坐标 1 每一步都收到 $\pm 1$ 的梯度，而坐标 2 每隔 $10^4$ 步才收到一次（正如词袋模型中罕见词对应的权重）。到了 $t = 10^4$，全局调度把两个坐标的步长都压到了 $\eta/100$，使得关于罕见坐标的唯一一条证据只能推动它走 $\eta$ 的百分之一。相反，若每个坐标各自累加历史梯度平方，累计和分别为 $10^4$ 与 $1$，用它们的平方根去除 $\eta$ 会给高频坐标分配 $\eta/100$，同时让罕见坐标保留完整的 $\eta$。

<!--en:521c1141-->
这就是 **AdaGrad** :cite:`Duchi.Hazan.Singer.2011`。记 $\mathbf{g}_t \odot \mathbf{g}_t$ 为梯度分量的按元素平方向量（下文简记为 $\mathbf{g}_t^2$），向量的开方与除法同样按元素执行。AdaGrad 维护梯度平方的累计和 $\mathbf{s}_t$，并用其平方根缩放步长：

<!--en:04ee4944-->
从 $\mathbf{s}_0 = \mathbf{0}$ 出发，其中小常数 $\epsilon$ 防止除以零（正文 :numref:`sec_adam` 将 $\epsilon$ 放在根号内，此处不产生定性差异）。现在每个坐标的步长都按自身梯度历史衰减，而非按全局步数衰减。

<!--en:a5e0521d-->
*度量视角*。最速下降取决于如何衡量步长长度。在正定矩阵 $\mathbf{P}$ 诱导的加权范数 $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$ 下，最速下降方向是 $-\mathbf{P}^{-1}\nabla f$（:numref:`sec_mdl-gradient-based-optimization` 的练习 :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`）。AdaGrad 正是对角度量 $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$ 下的最速下降：沿坐标 $i$ 移动的惩罚正比于该坐标历史梯度很大的累积证据 $\sqrt{\sum_{\tau \le t} g_{\tau,i}^2}$。像 $\mathbf{P}_t$ 这样在迈步前重新缩放梯度的矩阵称为**预条件子**。牛顿法使用真实曲率 $\mathrm{diag}(h_i)$，AdaGrad 则以梯度历史代之（练习 :exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`）。

<!--en:4309c785-->
*遗憾视角*。AdaGrad 最初为**在线凸优化**设计：凸损失 $f_1, f_2, \ldots$ 逐个到来，学习器必须在看到 $f_t$ 之前选定 $\mathbf{x}_t$。$T$ 轮的表现由**遗憾** $\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$ 衡量，即相对于事后最优固定点的累积超额损失。当平均遗憾（遗憾除以 $T$）趋于零时，称算法在该框架下可学习。

<!--en:69eba129-->
在欧几里得直径为 $D_2$、梯度满足 $\|\mathbf{g}_t\| \le G$ 的凸集上，调好全局步长的在线梯度下降的遗憾为 $D_2 G \sqrt{T}$ 量级（练习 :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd` 证明）。相比之下，AdaGrad 达到的遗憾量级为 :cite:`Duchi.Hazan.Singer.2011`

<!--en:500e447f-->
其中 $D_\infty$ 是该集合在 $\ell_\infty$ 范数下的直径。$d$ 个坐标各自只为自己的梯度历史买单，而无需承担全体坐标中的最坏梯度范数。

<!--en:d259a5e5-->
在方盒 $[-1, 1]^d$ 上，有 $D_2 = \sqrt{d}\, D_\infty$。当梯度质量集中在少数坐标上时，AdaGrad 上界相对在线梯度下降的缩减因子最高可达 $\sqrt{d}$；当梯度质量均匀分布于各坐标时，两界一致。对于以概率 $p_i$ 命中坐标 $i$ 的独热梯度，两界之比的期望至多为 $\sum_i \sqrt{p_i}/\sqrt{d}$（练习 :exref:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`）。在均匀 $p_i$ 下，即便每个单步梯度都极度稀疏，该比值仍为 $1.00$；而在 $d = 10^4$、服从指数为 $1$ 的齐普夫定律的词频分布下，比值降至 $0.63$。因此 AdaGrad 的优势源于梯度质量在特定坐标上的*集中度*，而非稀疏性本身。

<!--en:150aae49-->
:eqref:`eq_mdl-opt-adagrad` 中的平方根并非随意选取：它恰好是遗憾证明中平衡两项抗衡项的精确指数（练习 :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`c）。

<!--en:3820097b-->
然而一旦离开在线凸优化，无界累加就变成了 AdaGrad 最大的短板。在方差为 $\sigma^2$ 的持久梯度噪声下，累计和按 $s_{t,i} \approx \sigma^2 t$ 增长，等效步长随之按 $\eta/(\sigma\sqrt{t})$ 萎缩。AdaGrad 因此内置了一条绑定步数而非优化进展的衰减调度。这种 $1/\sqrt{t}$ 速率对凸遗憾是最优的，但在漫长的非凸训练中，无论损失是否仍在改善，步长都会无情衰减，等到优化器进入后期平台时几乎已无步可走。

<!--en:edc5ebc3-->
### RMSProp

<!--en:5ed10ad8-->
**RMSProp** :cite:`Tieleman.Hinton.2012` 用指数滑动平均取代全历史累计和，使尺度估计始终对近期梯度保持敏感，从而修复了这一衰减缺陷：

<!--en:b940d53b-->
展开递推可知，$\mathbf{v}_t$ 赋予 $k$ 步前梯度平方的权重为 $(1 - \beta_2)\beta_2^k$，因此旧梯度的权重每隔约 $\log 2/(1 - \beta_2)$ 步减半——在 RMSProp 常用的 $\beta_2 = 0.9$ 下约每 7 步减半，在 $\beta_2 = 0.999$ 下约每 693 步减半。步长不再因构造本身而消失。代价是任何单次大梯度也会在同样的时间尺度上被遗忘——下文我们将用一个反例直击这一弱点。

<!--en:2f22123d-->
### Adam 及其偏差校正

<!--en:7c73fcf4-->
**Adam** :cite:`Kingma.Ba.2014` 将 RMSProp 的二阶矩估计与梯度本身的指数滑动平均结合起来，并对两者的零初始化做偏差校正。沿用 :numref:`sec_adam` 的记号，其更新为

<!--en:533062a7-->
初始 $\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$，标准默认值为 $\beta_1 = 0.9$、$\beta_2 = 0.999$ 与 $\epsilon = 10^{-8}$。一阶矩 $\mathbf{m}_t$ 即 :numref:`subsec_mdl-momentum-acceleration` 中的重球速度乘以 $1 - \beta_1$，将累计和变为加权平均，从而平滑掉普通 RMSProp 直接承受的小批量噪声。

<!--en:37466fe4-->
除以 $1 - \beta_2^t$ 用于补偿从 $\mathbf{v}_0 = \mathbf{0}$ 起步的偏差。展开递推得 $\mathbf{v}_t = (1 - \beta_2) \sum_{\tau \le t} \beta_2^{\,t-\tau}\, \mathbf{g}_\tau^2$。若梯度平方尺度平稳，即对所有 $\tau$ 均有 $\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$，则等比级数求和给出

<!--en:7dfcc360-->
由此在平稳条件下 $\hat{\mathbf{v}}_t$ 在每一步 $t$ 都是 $\overline{\mathbf{g}^2}$ 的无偏估计；用 $\beta_1$ 做同样计算可知 $\hat{\mathbf{m}}_t$ 是平均梯度的无偏估计。

<!--en:7e2584b3-->
若省去这一修正，初始化亏损既庞大又持久：在默认 $\beta_2 = 0.999$ 下，$\mathbf{v}_{10}$ 只捕获了稳态目标的约 $1\%$，即便到了 $t = 1000$ 也仅达到 $63\%$（:numref:`sec_adam`）。更惊人的是误差随时间的演化：同时去掉两项偏差校正会把更新 $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ 错误放大 $(1 - \beta_1^t)/\sqrt{1 - \beta_2^t}$ 倍——$t = 1$ 时起点为 $3.16$，随后竟然在 $t = 12$ 时飙升至峰值 $6.6$。因为一阶矩平均大约十步就填满，而二阶矩平均却需要约一千步。:numref:`fig_mdl-opt-bias-correction` 绘出了初始化亏损及由此引发的步长膨胀。

<!--en:fcba4800-->
![Adam 中的偏差校正。左：从零起步时，滑动平均 $\mathbf{v}_t$ 仅捕获梯度平方尺度的 $1-\beta_2^t$（$\beta_2=0.999$ 时在 $t=1000$ 处为 $63\%$）；除以 $1-\beta_2^t$ 在每一步恢复完整尺度。右：去掉偏差校正后，更新 $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ 被放大 $(1-\beta_1^t)/\sqrt{1-\beta_2^t}$ 倍，从 $t=1$ 的 $3.16$ 起步，因分子十步填满而分母需千步而在 $t=12$ 达到峰值 $6.6$，直到 $1/(1-\beta_2)$ 时间尺度后才回落至 $1$。未修正的 Adam 因此恰恰在预条件子依托样本最少时迈出最大步子。](../img/mdl-opt-bias-correction.svg)

<!--en:c1db5e82-->
即便 $\hat{\mathbf{v}}_t$ 无偏，步长本身也并非无偏。因为 Adam 除以的是 $\sqrt{\hat{\mathbf{v}}_t}$ 而非 $\hat{\mathbf{v}}_t$，平方根的凹性会使分母向下偏置：由 Jensen 不等式，除非 $\hat{v}_t$ 为常数，总有 $\mathbb{E}\sqrt{\hat{v}_t} < \sqrt{\mathbb{E}[\hat{v}_t]}$。第一步是极端情形：在 $t = 1$ 时，$\hat{m}_1 = g_1$ 且 $\sqrt{\hat{v}_1} = |g_1|$，因此比值为 $\mathrm{sign}(g_1)$，无论梯度多大，每个坐标都迈出完整幅值 $\eta$ 的一步，而非尺度为 $\sigma$ 的梯度所对应的 $\eta\,|g_1|/\sigma$。我们将在 :numref:`subsec_mdl-schedules-warmup` 中考察这一效应有多重要。

<!--en:b651f2b7-->
### 尺度不变性

<!--en:a4db9f9c-->
在开篇示例中，$h_2 = 1000\, h_1$，但 Adam 横穿狭谷时却仿佛这一千倍悬殊根本不存在。背后的原因在于更新规则的一条精确对称性，也是本节的核心结论。

<!--en:cc559ffa-->
**命题**（Adam 忽略各坐标的尺度）。*设 $\epsilon = 0$，$\mathbf{C} = \mathrm{diag}(c_1, \ldots, c_d)$ 且每个 $c_i > 0$。假设两个问题的梯度在每一点 $\mathbf{x}$ 均满足 $\nabla \tilde{f}(\mathbf{x}) = \mathbf{C}\, \nabla f(\mathbf{x})$。则只要更新均有定义，采用相同 $\beta_1$、$\beta_2$、步长调度和起点的 Adam 在两个问题上产生完全相同的迭代点列。*

<!--en:2fc71354-->
换句话说，第二个问题就是将第一个问题第 $i$ 个坐标的梯度乘以正常数 $c_i$。我们用波浪号标记第二个问题中的各量。

<!--en:e02a93e7-->
**证明**。对 $t$ 归纳。假设直到 $\mathbf{x}_t$ 迭代点均一致，则对所有 $\tau \le t$ 有 $\tilde{\mathbf{g}}_\tau = \mathbf{C}\mathbf{g}_\tau$。由于 $\mathbf{m}$ 与 $\mathbf{v}$ 的递推分别关于 $\mathbf{g}_\tau$ 和 $\mathbf{g}_\tau^2$ 线性，得 $\tilde{m}_{t,i} = c_i m_{t,i}$ 与 $\tilde{v}_{t,i} = c_i^2 v_{t,i}$。两问题的偏差校正分母是相同的标量，因此第二个问题修正后的比值恰好等于原比值 $\hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$： $c_i \hat{m}_{t,i}/(c_i \sqrt{\hat{v}_{t,i}}) = \hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$。更新步因而完全重合，因此 $\tilde{\mathbf{x}}_{t+1} = \mathbf{x}_{t+1}$。$\blacksquare$

<!--en:8b8b3462-->
在对角二次函数上，$\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$ 不过是圆碗 $\tfrac12\|\mathbf{x}\|^2$ 的梯度乘以 $\mathbf{C} = \mathrm{diag}(h)$。因此，Adam 在 $1000{:}1$ 狭谷上走的每一步轨迹，都与它在圆碗上走出的轨迹丝毫不差——而在圆碗上，初值相等的两个坐标永远保持相等。每个坐标都遵循 $\tfrac12 x^2$ 上的同一一维迭代：

<!--en:b56dc9eb-->
其中 $\hat{v}_t$ 是过去平方 $x_\tau^2$（$\tau \le t$）的平均。因为早期迭代点更大，从第二步起 $\sqrt{\hat{v}_t}$ 就大于 $|x_t|$，于是每步移动量小于 $\eta$，并按因子 $1 - \eta/\sqrt{\hat{v}_t}$ 几何收缩。当 $\eta = 0.1$ 时，随着 $\hat{v}_t$ 追上不断缩小的迭代点，该因子从 $t = 1$ 时的 $0.9$ 收紧至 $t = 48$ 时的 $0.67$。迭代点本身完全独立于 $h_2/h_1$；唯有停止准则依赖曲率比，因为 $f(\mathbf{x}_t) = \tfrac12(h_1 + h_2)\, x_t^2$ 用曲率对共同的迭代点做了加权。因此把山谷大幅压窄只会多出寥寥几步几何收缩，绝不会乘上因子 $\kappa$。

<!--en:1e4bfbe8-->
步数*真正*依赖的，是以 $\eta$ 为单位衡量的初始距离，因为无论曲率多大，前期每一步在每个坐标上的长度都大致为 $\eta$。下一小节的实验将直接检验这两项预测。

<!--en:b77b3ded-->
简而言之，Adam 用每个坐标自身的梯度大小来度量该坐标，从而让逐坐标缩放彻底隐形。三条边界限定了这一不变性：第一，一旦某坐标的梯度缩至 $\epsilon$ 量级，$\epsilon > 0$ 就会打破对称性；第二，命题对混合坐标的基变换只字未提，下文我们将在旋转狭谷上检验这一点；第三，Adam 一般并非符号下降，其更新仅在三种特例下退化为**符号步** $\eta\,\mathrm{sign}(\mathbf{g}_t)$——在 $t = 1$ 时；当 $\beta_1 = \beta_2 = 0$ 时（练习 :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d）；以及当 $\beta_1 = 0$ 且每个坐标的梯度幅值在 $\hat{\mathbf{v}}$ 的记忆窗口内保持恒定时。

<!--en:599b401d-->
## 坐标缩放及其局限

<!--en:19e92af2-->
### 对齐狭谷与旋转狭谷

<!--en:5b375ea8-->
梯度下降的 6,160 步中，仅靠逐坐标缩放能砍掉多少？当狭谷旋转后，这份优势还能保住吗？为了将逐坐标缩放与动量剥离，我们比较四种方法：最优单一固定步长的梯度下降；最优步长与动量的重球动量；只做缩放的 $\beta_1 = 0$ Adam；以及带默认动量 $\beta_1 = 0.9$ 的 Adam。为将问题旋转角度 $\theta$，我们用 $\mathbf{A}_\theta = \mathbf{R}_\theta\, \mathrm{diag}(h)\, \mathbf{R}_\theta^\top$ 替换 $\mathrm{diag}(h)$（$\mathbf{R}_\theta$ 为 $2 \times 2$ 旋转矩阵），并同步旋转起点 $\mathbf{x}_0 = \mathbf{R}_\theta (1, 1)^\top$，使初始点沿两个曲率轴的分量保持不变。当 $\theta = \pi/4$ 时，有 $\mathbf{A} = \left(\begin{smallmatrix}500.5 & -499.5\\ -499.5 & 500.5\end{smallmatrix}\right)$。下面的代码定义了狭谷、统计达到目标容差步数的循环以及三种优化器更新。

<!--en:4908b919-->
在看步数之前，先注意每种方法拿到了多少信息。梯度下降与重球动量运行在理论最优配置上，由真实曲率 $1$ 和 $1000$ 闭式算出——这是极慷慨的让步，实践中没人知道神经网络的极端曲率。Adam 没有闭式调参公式，于是我们按实践者的做法给它一组对数等距的七点步长网格（从 $0.002$ 到 $2$，相邻约差三倍），每行取最优值。网格刻意跳过了 $\eta = 1$：因为 Adam 第一步在每个坐标上的长度都是 $\eta$（:numref:`subsec_mdl-schedules-warmup`），从 $(1, 1)$ 配 $\eta = 1$ 会一步直落原点，那只是起点的巧合，不能公平衡量优化器速度。

<!--en:3e6314ec-->
先看对齐狭谷。仅靠逐坐标缩放（$\beta_1 = 0$）在其最佳步长下只需 22 步，对比梯度下降的 6,160 步与重球动量的 296 步——一无所知的优化器，比手握两个真实曲率的重球动量快了十三倍。这一行还揭示了调 Adam 步长究竟在调什么：迭代步数大致按 $1/\eta$ 缩放，因为前期步长约为 $\eta$，总步数主要反映以步长为单位衡量的初始距离。但在最大的两个步长下，纯缩放永不收敛：迭代点冲过最小值，陷入每个坐标在 $+\eta/2$ 与 $-\eta/2$ 之间来回反弹的循环。Adam 等于用另一个未知量——以 $\eta$ 计的到最小值距离——替换了未知曲率。

<!--en:65d8a2e1-->
加上 Adam 默认动量（$\beta_1 = 0.9$）后，在 $0.02$ 到 $2$ 的整整一百倍步长范围内，步数全都落在 165 到 205 步之间。两大特征跃然纸上。第一是鲁棒性：$\eta$ 变化百倍仅令步数变动四分之一，且刚才无动量时永不收敛的两个大步长现在干脆收敛，因为动量平均阻尼了交替变号。重球动量毫无这种余量：其最优步长紧贴稳定上限 $(2 + 2\beta)/\lambda_{\max}$ 的 $0.1\%$ 以内（:numref:`sec_mdl-gradient-based-optimization` 的练习 :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`a），它的 296 步成绩建立在几乎精确知晓最大曲率的前提下。第二是鲁棒性的代价：动量让 Adam 比纯缩放慢了大约七倍。根源在于 :numref:`subsec_mdl-momentum-acceleration` 的 $\sqrt\beta$ 收缩极限：动量为 $\beta$ 的迭代对任何具复根的模态最多每步收缩 $\sqrt\beta$，再快不得。经逐坐标缩放后，两个坐标等效运行在条件数为 1 的圆碗上，最优动量本应是零。取 $\beta_1 = 0.9$ 时每步收缩因子为 $\sqrt{0.9} \approx 0.95$，预测约需 230 步达到容差，与实测步数吻合。在病态狭谷上加速进展的动量，在圆碗上反而成了刹车，而 Adam 默认无条件开启它。

<!--en:7bd57a4e-->
现在转向旋转狭谷。梯度下降与重球动量的步数丝毫未变，因为它们的更新旋转不变，随问题一并旋转。Adam 却不然：纯缩放在网格上每一个步长都无法达到容差。带动量的 Adam 虽然能够收敛，但只在网格高端才行：最佳成绩是 $\eta = 2$ 时的 559 步，几乎是重球动量 296 步的两倍；而在最小步长下需要 12,862 步——是普通梯度下降的两倍。步长鲁棒性也荡然无存，网格两端步数相差超过二十倍。

<!--en:6ef861f0-->
因此公平的结论一分为二：当坐标轴与主曲率方向对齐时，逐坐标缩放以更少的先验知识将一个数量级地击败完美调参的重球动量；当狭谷旋转时，对角缩放的好处荡然无存，残存的收敛全靠动量撑着，而调好参数的重球动量做这件事快上一倍。下面我们更细致地解剖这两半。

<!--en:acd76d3c-->
在对齐狭谷上，尺度不变性命题预测两个坐标走完全相同的迭代点，而陡峭坐标分得的等效步长仅为平缓坐标的千分之一。下面打印纯缩放 Adam（$\epsilon = 0$、$\eta = 0.1$）的迭代点与等效步长 $\eta/\sqrt{\hat{\mathbf{v}}_t}$；最后两行通过将曲率比横跨五个数量级变化、并将起点移远一百倍，直接检验究竟什么支配迭代步数。

<!--en:99fcdd29-->
从第一步起，等效步长就严格呈 $1000{:}1$ 之比——仅凭梯度幅值便恢复出真实曲率比，从未构造过 Hessian。两个坐标全程在浮点精度内完全一致，平缓坐标的等效步长随着 $\hat{v}_t$ 适应缩小的梯度从 $0.1$ 增至 $0.33$。将曲率比从 $1$ 提高到 $10^3$ 再提高到 $10^5$，步数仅从 40 增至 48 再增至 54：条件数恶化十万倍只多花了十四步。然而把起点移远一百倍，步数立刻飙升至 4,145。迭代步数衡量的是以 $\eta$ 计的初始距离，几乎感觉不到曲率的存在。

<!--en:41e7682b-->
为何旋转 $45^\circ$ 如此致命？旋转后的矩阵对角元素均接近 $500$，其陡峭方向 $(-1, 1)/\sqrt{2}$ 等量投影到两条坐标轴上。每个坐标的梯度因此都被陡峭模态主导，两坐标累积出几乎相同的尺度估计（在整个运行中两者的 $\hat{v}$ 相差不到百分之一）。因为逐坐标预条件子只能给每个坐标分配单个标量，它无法在不压扁平缓分量的前提下压低陡峭分量。两坐标尺度相等时，预条件子退化为单位阵的标量倍。纯缩放 Adam（$\beta_1 = 0$）由此退回步长受陡峭模态支配的梯度下降，平缓模态再度爬行。带 $\beta_1 = 0.9$ 的 Adam 退回重球动量：其动量接近最优的 $0.88$，但等效步长 $\eta/\sqrt{\hat{v}_t}$ 受梯度历史而非曲率支配，即便网格最优也比重球动量慢一倍。

<!--en:311747ef-->
没有动量时，旋转后的运行最终陷入震荡。起初陡峭分量收缩，导致 $\hat{\mathbf{v}}$ 减小、等效步长增大，直至越过陡峭模态的稳定上限 $2/h_{\max}$。在对齐狭谷的最优步长 $\eta = 0.2$ 下，损失在 $t = 1{,}700$ 左右降至约 $10^{-3}$，随即陡峭模态开始震荡。这种稳定震荡把梯度幅值钉死，驱动 $\hat{\mathbf{v}}_t \to \mathbf{g}_t^2$，使更新塌缩为跨谷长度为 $\eta\sqrt{2}$ 的符号步 $\eta\,\mathrm{sign}(\mathbf{g}_t)$。迭代点永陷振幅为 $\eta/\sqrt{2}$、损失为 $f = 250\,\eta^2 = 10$ 的二周期循环（练习 :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity` 在整个步长网格上验证了该公式）。动量会将这些交替步平均掉，所以 $\beta_1 = 0.9$ 最终仍能到达容差。:numref:`fig_mdl-opt-per-coordinate` 在一条足够宽以便清晰绘图的狭谷上展示了这三种行为。

<!--en:2ce1db85-->
![二维狭谷（$\kappa=20$；正文实验用 $\kappa=10^3$，等高线过细难以绘制）上从同一起点出发的对比。(a) 接近稳定上限的单一固定步长梯度下降沿陡峭方向来回震荡、沿平缓方向爬行。(b) 逐坐标归一化（$\beta_1=0$ 的 Adam）令两坐标以相同速度推进并平滑弯入最小值。(c) 将狭谷与起点旋转 $45^\circ$ 使坐标轴偏离曲率主方向，迭代点被迫沿谷底爬行（40 步后 $f=0.19$，对比 (b) 中的 $4\times10^{-7}$）。](../img/mdl-opt-per-coordinate.svg)

<!--en:310c0576-->
**逐坐标缩放消除病态条件数，当且仅当坐标轴与曲率特征向量对齐**。缩放用对角矩阵改变度量，而任何对角矩阵都无法捕捉混合多个坐标的方向上的曲率。由外积 $\mathbf{g}_\tau\mathbf{g}_\tau^\top$ 构造的完整矩阵会随问题旋转而避开这一缺陷，但存储并求逆对大型神经网络而言太过昂贵。本节末尾的结构化预条件子通过混合坐标的紧凑因子，在权重矩阵层面上解决了这一局限。

<!--en:2a362872-->
### Adam 的凸反例

<!--en:26a8ad8c-->
RMSProp 与 Adam 会遗忘旧梯度，而 AdaGrad 永久铭记它们。这种遗忘会不会连简单的凸问题都变得不可解？:citet:`Reddi.Kale.Kumar.2019` 用一维周期性凸损失序列证明：会的。

<!--en:7ab5b8c6-->
**命题**（Adam 未必收敛）。*设 $C > 2$，考虑 $x \in [-1, 1]$ 上具有如下周期性损失的在线优化：*

<!--en:218e7b84-->
*从 $x_1 = 1$ 出发，运行无偏差校正的 Adam，取 $\beta_1 = 0$、$\beta_2 = 1/(1 + C^2)$、满足 $\eta < \sqrt{1 - \beta_2}$ 的步长 $\eta_t = \eta/\sqrt{t}$，并每步将迭代点投影回 $[-1, 1]$。则对所有 $t$ 有 $x_t > 0$，且对所有 $k \ge 0$ 有 $x_{3k+1} = 1$。每个三步周期至少增加 $2C - 4 > 0$ 的遗憾，因此平均遗憾永不趋零。* :cite:`Reddi.Kale.Kumar.2019`

<!--en:0e799958-->
此处到 $[-1, 1]$ 的投影就是裁剪（:numref:`sec_mdl-constrained-optimization-duality` 一般性地讨论投影）。因为每个三步周期的梯度之和为 $C - 2 > 0$，事后最优固定点是 $x^\star = -1$。但 Adam 却在每个周期之初都回到区间最差点 $x = +1$。每个周期 Adam 至少付出 $C - 2$（第一步在 $x = 1$ 处付出 $C$，其余两步各自至少付出 $-1$），而 $x^\star = -1$ 付出 $-(C - 2)$，每周期至少累积 $2C - 4$ 的遗憾。证明对周期做归纳；练习 :exref:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand` 推导关键一步，其中 $\eta < \sqrt{1 - \beta_2}$ 确保向下那一步停留在 $(0, 1]$ 内。这种失效也并非取 $\beta_1 = 0$ 所致：同一篇论文对任意满足 $\beta_1 < \sqrt{\beta_2}$ 的固定参数对，都构造出了令 Adam 不收敛的在线凸序列和随机凸问题。

<!--en:cfeb61e0-->
取 $C = 4$ 与 $\beta_2 = 1/17$，在 $v$ 进入稳态周期循环后，只需看单个周期就能一目了然。面对梯度 $+4, -1, -1$，二阶矩估计 $v$ 依次取 $15.12$、$1.83$ 和 $1.05$，因此 $\sqrt{v}$ 为 $3.89$、$1.35$ 和 $1.02$。对应的三步位移 $-\eta g_t/\sqrt{v_t}$ 为

<!--en:e2f22645-->
每周期产生朝向 $+1$ 的净漂移 $+0.69\,\eta$。归一化把罕见的大梯度 $+C$ 压成了约 $\eta$ 的一步——几乎不比梯度为 $1$ 的步子大多少——而 $v$ 两步内就忘了 $C^2$ 尖峰。于是两个 $-1$ 梯度联手把 $x$ 向上推的距离，超过了单个 $+C$ 梯度把它向下拉的距离。相比之下，步长为 $\eta g_t/C$ 的普通 SGD 依次移动 $-\eta$、$+0.25\,\eta$、$+0.25\,\eta$，净位移 $-0.5\,\eta$ 指向最优解。与固定步长 SGD 的噪声下限（:numref:`sec_mdl-stochastic-gradient-methods`）不同，Adam 的反向漂移不会随步长缩小而消失：在任意步长下它都指向 $+1$。

<!--en:c89fcc42-->
为修补这一漏洞，:citet:`Reddi.Kale.Kumar.2019` 提出 **AMSGrad**，将分母中的 $\mathbf{v}_t$ 替换为未修正均值的历史最大值 $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$。等效步长 $\eta_t/\sqrt{\tilde{v}_t}$ 于是单调不增，大梯度永不被遗忘。在周期示例中，$\tilde{v}$ 全程钉在 $15.12$，把三步位移改写为 $-1.03\,\eta$、$+0.26\,\eta$、$+0.26\,\eta$——净位移 $-0.51\,\eta$ 朝向最优解。因此 Adam 应收敛至 $+1$，而 AMSGrad 与 SGD 收敛至 $-1$。下面的代码单元在相同 $1/\sqrt{t}$ 衰减下从区间中点 $x = 0$（甚至未把 Adam 放在坏端点）出发检验三者。

<!--en:9b327bb1-->
此处 `alpha` 充当命题中的 $\eta$，且 $\eta = 0.5 < \sqrt{16/17}$，满足步长假设。即便从区间中点出发，Adam 仍径直走向 $+1$：从 $t \approx 300$ 起，它在每个周期都回到 $+1$ 且再未跌破 $0.97$。同时，AMSGrad 与 SGD 稳步逼近最优解 $-1$，精度吻合至小数点后两位。这一反例证明 Adam 缺乏通用的凸收敛保证，不过它应被视为存在性定理，而非对典型深度学习问题失败的预言。

<!--en:23148934-->
## 解耦权重衰减

<!--en:b3edf4e9-->
### 耦合衰减与解耦衰减

<!--en:724c667f-->
几乎所有现代训练方案都包含权重衰减，这迫使自适应优化器作出设计抉择：衰减项是否应该经过预条件子？在 SGD 下并不存在这一区分。向损失加入 $\ell_2$ 惩罚 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 会在梯度中加上 $\lambda \mathbf{w}$，所得更新 $\mathbf{w}_t - \eta\,(\mathbf{g}_t + \lambda \mathbf{w}_t) = (1 - \eta\lambda)\, \mathbf{w}_t - \eta\, \mathbf{g}_t$ 既是损失上的梯度步，也是对权重的均匀收缩（:numref:`sec_adamw`，该节用 $\mathbf{x}$ 表示权重）。然而在 Adam 内部，这两种机制分道扬镳。将带惩罚的梯度送入 :eqref:`eq_mdl-opt-adam` 并分离出衰减项（为清晰起见令 $\beta_1 = 0$，使更新为 $-\eta\,(\mathbf{g}_t + \lambda\mathbf{w}_t)/(\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$），坐标 $i$ 的单步收缩变为

<!--en:de0b11f2-->
在耦合 Adam 中，预条件子同时除去了损失梯度与惩罚梯度，因此每个坐标的收缩速率与其梯度尺度成反比：梯度大的权重几乎不衰减，而安静的权重则被猛烈收缩。**AdamW** :cite:`Loshchilov.Hutter.2019` 将两项操作解耦，只让损失梯度经过预条件子，而让权重衰减直接作用于参数：

<!--en:302a6c6f-->
现在每个坐标每步都按完全相同的因子 $1 - \eta\lambda$ 收缩，与 SGD 一致，且矩估计只追踪损失梯度。

<!--en:56064a30-->
`torch.optim.Adam(weight_decay=...)` 将 $\lambda\mathbf{w}$ 加到梯度上，实现的是耦合规则；`torch.optim.AdamW` 实现解耦规则 :eqref:`eq_mdl-opt-adamw-decoupled`。

<!--en:12fe1b77-->
`mx.optimizer.Adam(wd=...)` 将 $\lambda\mathbf{w}$ 加到梯度上，实现的是耦合规则；`mx.optimizer.AdamW` 在预条件子之外施加权重衰减。

<!--en:dcfaee23-->
在 Keras 中，`weight_decay` 是所有优化器的参数且在预条件子之外作用于权重，因此 `keras.optimizers.Adam(weight_decay=...)` 与 `keras.optimizers.AdamW` 均实现解耦规则。实现耦合规则需要显式向损失添加 $\ell_2$ 惩罚。

<!--en:b8ef462e-->
`optax.adam` 不带权重衰减参数；`optax.adamw` 实现解耦规则。实现耦合规则需在损失中显式加惩罚，或使用 `optax.chain(optax.add_decayed_weights(lam), optax.adam(eta))`，在 Adam 见到梯度之前将 $\lambda\mathbf{w}$ 加入梯度。

<!--en:20363763-->
对 :eqref:`eq_mdl-opt-adamw` 最犀利的检验是考察损失梯度为纯零均值噪声的权重，此时权重衰减是唯一的系统性漂移。若噪声标准差为 $\sigma$，则 $\sqrt{\hat{v}} \approx \sigma$，因此预期耦合 Adam 在 $T$ 步后将权重缩至约 $e^{-\eta\lambda T/\sigma}$，而 AdamW 无论 $\sigma$ 多大都将每个权重缩至 $(1 - \eta\lambda)^T$。下面我们初始化 $10^4$ 个噪声尺度为 $\sigma = 10$ 的权重与 $10^4$ 个 $\sigma = 0.1$ 的权重（初值均为 $w = 1$），以 $\eta = 10^{-3}$ 与 $\lambda = 0.1$ 对两种方法各运行 4,000 步，将各组均值与预测对照。

<!--en:d367a808-->
同一个 $\lambda$ 给两组权重带来了每步 $10^{-5}$ 与 $10^{-3}$ 的耦合衰减率——相差整整百倍。高噪权重如预测般保留了初值的 $0.96$，而安静权重跌至约 $0.03$，略高于 $0.018$ 的估计。这一微小偏差原因直白：在 $w = 1$ 附近，安静权重上的惩罚梯度 $\lambda w = 0.1$ 与其噪声相当，抬高了它自身的 $\hat{v}$，减缓了初期衰减。相比之下，在 AdamW 下两组均精确落在 $0.67 = (1 - \eta\lambda)^{4000}$。对 AdamW 而言，该预测在期望意义上是精确的，因为归一化噪声步均值为零，且每步乘法衰减完全一致。

<!--en:fffcc2e8-->
### 不动点

<!--en:31a51a35-->
纯噪声实验没有驻点，因为梯度永不平息。但在精确梯度下，优化器可以停下来——而在不动点处，$\lambda$ 展现出截然不同的含义。

<!--en:a83d47ae-->
**命题**（耦合衰减与解耦衰减的不动点）。*设损失 $\ell$ 的梯度 $\mathbf{g}(\mathbf{w}) = \nabla\ell(\mathbf{w})$ 精确（无噪声）且 $\epsilon > 0$；若矩估计稳态后某更新在 $\mathbf{w}$ 处归零，则称其为该更新的不动点。(a) 作用于 $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 的 Adam 以 $\mathbf{w}$ 为不动点，当且仅当 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$，与惩罚损失上 SGD 的驻点完全一致。(b) AdamW 以 $\mathbf{w}$ 为不动点，当且仅当对每个坐标 $i$ 均有*

<!--en:b4d018d0-->
*因此 AdamW 的每个不动点都严格落在方盒 $|w_i| < 1/\lambda$ 内部；当 $\epsilon \to 0$ 时，该条件化作二分情形：要么 $g_i = 0$，要么 $|w_i| = 1/\lambda$ 且 $w_i$ 与 $g_i$ 异号。*

<!--en:0dbecf85-->
**证明**。在不动点处，送入矩平均的向量 $\mathbf{u}$ 恒定不变，因此 $\hat{\mathbf{m}}_t \to \mathbf{u}$ 且 $\hat{\mathbf{v}}_t \to \mathbf{u}^2$。(a) 对耦合 Adam，$\mathbf{u} = \mathbf{g} + \lambda\mathbf{w}$，坐标 $i$ 的更新趋近 $-\eta\, u_i/(|u_i| + \epsilon)$，归零当且仅当 $u_i = 0$。(b) 对 AdamW，$\mathbf{u} = \mathbf{g}$，坐标 $i$ 的更新趋近 $-\eta\lambda w_i - \eta\, g_i/(|g_i| + \epsilon)$；令其为零并同乘 $(|g_i| + \epsilon)/\eta$ 即得 :eqref:`eq_mdl-opt-adamw-fixed-point`。两边取绝对值得 $|w_i| = |g_i|/\bigl(\lambda(|g_i| + \epsilon)\bigr) < 1/\lambda$。令 $\epsilon \to 0$ 将条件化为 $\lambda w_i |g_i| = -g_i$，它成立当且仅当 $g_i = 0$ 或 $\lambda w_i = -\mathrm{sign}(g_i)$。$\blacksquare$

<!--en:05dcd101-->
该命题刻画了不动点的形态，并未断言不动点必然存在或迭代一定收敛过去。这种二分情形也绝非极限把戏：由于 $1 - \lambda|w_i| = \epsilon/(|g_i| + \epsilon)$，在 $\epsilon = 10^{-8}$ 下每个坐标要么紧贴方盒边界 $\epsilon/|g_i|$ 比例以内，要么梯度本身就在 $\epsilon$ 量级。

<!--en:f4d7c4be-->
一维例子让这种对比一目了然。考虑 $\ell(w) = \tfrac12 (w - 3)^2$，无约束最小值点为 $w = 3$。取 $\lambda = \tfrac14$ 时，耦合 Adam 停在惩罚最小值点 $3/(1 + \lambda) = 2.4$，而 AdamW 停在 $3.0$：方盒 $|w| \le 4$ 未被触发，解耦衰减分毫未动最小值点。取 $\lambda = 1$ 时，耦合 Adam 停在 $1.5$，而 AdamW 被钉死在方盒边界 $1.0$ 处。

<!--en:097017df-->
可见 $\lambda$ 的两种诠释截然不同。在噪声主导的训练阶段，AdamW 对所有坐标施加均匀的单步收缩，而耦合 Adam 按梯度尺度扭曲收缩。到了精确梯度不动点处，角色反转：耦合 Adam 保留了权重高斯先验下的最大后验（MAP）解（:numref:`sec_mdl-maximum_likelihood`），而 AdamW 则把 $\lambda$ 变成了 $\ell_\infty$ 约束方盒的半径 $1/\lambda$ :cite:`Xie.Li.2024`。练习 :exref:`ex_mdl-adaptive-stochastic-methods-adamw-linf` 将该方盒直接与约束优化联系起来。

<!--en:8ba51c39-->
## 预热

<!--en:662df56c-->
在 $t = 1$ 步，Adam 经偏差校正的矩估计为 $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ 与 $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$，更新步就是 $\eta\,\mathrm{sign}(\mathbf{g}_1)$——在每个坐标上都迈出完整的步长 $\eta$。仅凭单个小批量的证据，梯度为 $10^{-6}$ 的坐标走得就和梯度为 $10^3$ 的坐标一样远。**预热**在训练开头的若干步内将步长从近零线性爬升上去 :cite:`Goyal.Dollar.Girshick.ea.2017`，压小这些早期更新。人们很容易把这种早期不稳定归咎于 $t = 1$ 时仅基于单个样本的预条件子 $\hat{\mathbf{v}}_t$，但一个简单实验揭示了另有其因。

<!--en:91368d6f-->
步长 $\eta$ 真的太大了吗？对梯度方向一致的坐标而言并不大，它的稳态步长本来就是 $\eta$。但对梯度是纯噪声的坐标，这就是白白浪费的晃动。为测量这份无效晃动有多大，我们每步从 $\mathcal{N}(0, 1)$ 抽取 $2 \times 10^4$ 个独立梯度坐标，运行默认 Adam，并以 $\eta$ 为单位追踪更新量的均方根。我们对比四条曲线：标准 Adam；将 $\hat{\mathbf{v}}_t$ 替换为精确方差 $\sigma^2 = 1$ 的 Adam（彻底消除预条件子估计误差）；去掉两项偏差校正的 Adam；以及前 $20$ 步乘以线性预热的 Adam。

<!--en:8f93d401-->
标准 Adam 的 RMS 更新从 $1.00\,\eta$ 起步，到 $t = 10$ 时降至 $0.33\,\eta$，约五十步内稳定在 $\sqrt{(1 - \beta_1)/(1 + \beta_1)}\,\eta = 0.23\,\eta$——这正是独立单位噪声指数滑动平均的稳态幅值。因此在纯噪声坐标上，Adam 起始几步大约是其稳态幅值的四倍，这一瞬态持续约十步。

<!--en:1f64076c-->
罪魁祸首是含噪的预条件子吗？第二条曲线说不。用精确方差替代 $\hat{\mathbf{v}}_t$ 后，每一步的 RMS 更新变化都在 $0.01$ 以内（$2 \times 10^4$ 个坐标的抽样噪声）。四倍膨胀来自*动量*平均，它需要大约 $1/(1 - \beta_1) = 10$ 步才能把独立噪声平均掉。预条件子在 $t = 1$ 时真正做的是拉平不同尺度的坐标，而当所有坐标共享 $\sigma = 1$ 时这一效应被隐藏了。

<!--en:0a3d43a1-->
偏差校正的影响要大得多。去掉它后，第一步更新跃升至 $3.16\,\eta$——与 :numref:`fig_mdl-opt-bias-correction` 中的因子 $(1 - \beta_1)/\sqrt{1 - \beta_2}$ 吻合——并且瞬态从十步拉长到数百步：到 $t = 100$ 时更新仍在约 $0.75\,\eta$，到 $t = 1000$ 时仍有 $0.29\,\eta$，因为未修正的 $\mathbf{v}_t$ 在缓慢的 $1/(1 - \beta_2) = 1000$ 时间尺度上才慢慢填满。未修正的优化器光是为了抵消自己的零初始化，就需要上千步预热。在开启偏差校正后，短短 $20$ 步线性预热就能驯服残余瞬态，让预热曲线全程保持在 $0.26\,\eta$ 以下。

<!--en:03533d22-->
这解释了持续几十步的预热，却尚未解释大规模训练中动辄数千步的预热。更长的预热回应的是这个噪声模型中缺失的第二种机制：曲率。步长只有在低于最陡曲率方向施加的上限 $2/\lambda_{\max}$ 时才稳定（:numref:`subsec_mdl-quadratic-model`）。随机初始化刚结束时，该曲率可能异常庞大且剧烈变化，导致训练中后期安全的步长在初期反而失稳。:numref:`subsec_scheduler-warmup` 在真实神经网络上重新审视这两种机制，并直接测量开局步长。

<!--en:88072fff-->
## 结构化预条件子

<!--en:60b912af-->
### Kronecker 因子

<!--en:ddb91a09-->
旋转狭谷击溃了所有对角预条件子。本节全部方法都共享预条件形式 $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\, \mathbf{P}_t^{-1} \mathbf{g}_t$（$\mathbf{P}_t$ 为正定矩阵）：梯度下降用 $\mathbf{P} = \mathbf{I}$，牛顿法用 Hessian $\nabla^2 f$，Adam 用历史梯度估计的对角阵。完整曲率矩阵能捕捉任意方向（无论是否与轴对齐）的陡峭度，但实在太大而无法存储：单个 $4096 \times 4096$ 权重矩阵就有 $1.7 \times 10^7$ 个参数，其完整曲率矩阵含 $2.8 \times 10^{14}$ 个元素，双精度下约需 2 PB 内存。

<!--en:5459c0b2-->
折中方案之所以可行，在于神经网络参数天然按矩阵组织。考虑线性层 $\mathbf{y} = \mathbf{W}\mathbf{a}$，权重矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$，输入 $\mathbf{a} \in \mathbb{R}^n$，输出梯度 $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$。关于 $\mathbf{W}$ 的梯度是秩一外积 $\boldsymbol{\delta}\mathbf{a}^\top$。记 $\mathrm{vec}(\mathbf{V})$ 为将矩阵 $\mathbf{V}$ 按列堆叠所得的向量，则有 $\mathrm{vec}(\boldsymbol{\delta}\mathbf{a}^\top) = \mathbf{a} \otimes \boldsymbol{\delta}$，其中 **Kronecker 积** $\mathbf{B} \otimes \mathbf{D}$ 是第 $(i, j)$ 块为 $b_{ij}\mathbf{D}$ 的分块矩阵。

<!--en:142468bc-->
该层的外积曲率——即费希尔信息矩阵 $\mathbb{E}[\nabla\log p\,\nabla\log p^\top]$（我们将在 :numref:`sec_mdl-maximum_likelihood` 中学习）对应 $\mathbf{W}$ 的分块——因此是 $\mathbb{E}\bigl[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)\bigr]$。**K-FAC** :cite:`Martens.Grosse.2015` 将这一期望近似为 Kronecker 积 $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$，其中 $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top]$ 为 $n \times n$ 矩阵，$\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top]$ 为 $m \times m$ 矩阵。若输入与输出梯度统计独立，这一分解将精确成立；没人指望它在训练好的网络中严格成立，采用它是因为求逆极其廉价。

<!--en:886d89a0-->
具体而言，Kronecker 积的逆可直接作用在未堆叠的梯度矩阵上。对对称可逆因子，有

<!--en:bdd447e3-->
验证这一恒等式只需写出乘积 $\mathbf{D}\mathbf{V}\mathbf{B}$ 的第 $j$ 列 $\sum_k b_{kj}\, \mathbf{D}\mathbf{v}_k$（$\mathbf{v}_k$ 为 $\mathbf{V}$ 的第 $k$ 列）。按列堆叠即得分块乘积 $(\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$，因此 $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$。结合 $(\mathbf{B} \otimes \mathbf{D})^{-1} = \mathbf{B}^{-1} \otimes \mathbf{D}^{-1}$ 与因子的对称性，令 $\mathbf{B} = \mathbf{S}_{\mathrm{in}}^{-1}$、$\mathbf{D} = \mathbf{S}_{\mathrm{out}}^{-1}$ 即得 :eqref:`eq_mdl-opt-kronecker`。如此一来，含 $(mn)^2$ 个元素的曲率矩阵只需通过对阶数为 $n$ 和 $m$ 的两个适中矩阵求逆即可完成求逆与乘法。下面的代码单元对比了 $4096 \times 4096$ 层的存储量与运算量。

<!--en:65faa8c8-->
因子分解将存储量从 $2.8 \times 10^{14}$ 个元素砍至 $3.4 \times 10^7$ 个，并将求逆开销从 $4.7 \times 10^{21}$ 次运算砍至约 $1.4 \times 10^{11}$ 次。

<!--en:fa8c223c-->
### K-FAC、Shampoo 与 Muon

<!--en:39747b8b-->
Kronecker 恒等式留下了两个设计选择：分解哪两个矩阵，以及施加什么指数。现代结构化优化器共享作用于层梯度矩阵 $\mathbf{G}$（粗体，以区分遗憾分析中的标量梯度上界 $G$）的双侧预条件形式 $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-a}$。它们共同构成了从 Adam 对角缩放到矩阵级归一化的自然阶梯。

<!--en:0d6c4c71-->
K-FAC 用层输入与输出梯度的二阶矩构造因子并取指数 $a = 1$。它近似以费希尔信息矩阵做预条件——即**自然梯度** :cite:`Amari.1998`，相当于把 AdaGrad 度量视角中的度量换作费希尔矩阵。对 softmax 交叉熵与平方损失，费希尔矩阵（标签从模型抽样）与 Gauss–Newton 矩阵重合，后者是舍去网络二阶导数项后得到的 Hessian 矩阵的半正定的近似。因此对这两类损失，K-FAC 近似的是真正的曲率。

<!--en:0cf51a1e-->
**Shampoo** :cite:`Gupta.Koren.Singer.2018` 则秉承 AdaGrad 精神，直接由累积梯度矩阵构造左右因子：$\mathbf{P}_{\mathrm{l}} = \sum_t \mathbf{G}_t\mathbf{G}_t^\top$ 与 $\mathbf{P}_{\mathrm{r}} = \sum_t \mathbf{G}_t^\top\mathbf{G}_t$，取 $a = \tfrac14$。**Muon** :cite:`Jordan.Jin.Boza.ea.2024` 可视为无记忆的 Shampoo：仅用当前矩阵 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$（假定方阵且可逆），

<!--en:5f530062-->
这正是 $\mathbf{G}$ 的极因子。它保留 $\mathbf{G}$ 的全部奇异向量，同时把所有奇异值齐平为一。Adam 拉平更新的各个坐标，Muon 则拉平更新的各个奇异方向——且与逐坐标归一化不同，这一映射与行、列的正交旋转可交换（练习 :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d）。将这种正交化应用于动量矩阵的实用优化器 Muon 详见正文 :numref:`sec_muon`，而仅用矩阵乘法计算极因子的 Newton–Schulz 迭代将在 :numref:`subsec_mdl-orthogonalized-updates` 中分析。

<!--en:3bb1f9b7-->
这三种方法都未复现完整牛顿法。Muon 不存任何二阶矩矩阵，每步仅需寥寥几次矩阵乘法；K-FAC 与 Shampoo 则需对两个因子求逆或开矩阵根，通常将开销分摊到若干步。此外，本节的所有正面结论都假定曲率要么与坐标轴对齐，要么契合各层的 Kronecker 结构。由于深度神经网络的真实曲率既非对角也非固定，解释这些自适应方法在实践中为何如此出色，至今仍是一个活跃的开放问题。

<!--en:30ac03ff-->
## 小结

<!--en:ab35c525-->
用每个坐标历史梯度的均方根去除其更新——贯穿 AdaGrad、RMSProp 与 Adam 的共同主线——只要曲率与坐标轴对齐，就能消除条件数的影响。当 $\epsilon = 0$ 时，Adam 的迭代点严格对逐坐标缩放不变，使纯缩放在对齐狭谷上比最优调参的重球动量快上一个数量级。但只要将狭谷旋转 $45^\circ$，这一优势便荡然无存：纯缩放永不收敛，而带动量的 Adam 需要大约两倍于重球动量的步数。

<!--en:ca71d1bd-->
遗忘旧梯度还引入了更多微妙之处。在周期性凸损失序列上，Adam 较短的二阶矩记忆会将其推向定义域的最差点，而 AMSGrad 通过历史最大值修补了这一缺陷。面对权重衰减时，让 $\ell_2$ 惩罚穿过 Adam 会使各坐标收缩率与梯度大小成反比，同时保留 MAP 不动点；AdamW 将衰减解耦，使所有坐标每步均匀收缩，并在精确梯度不动点处把 $\lambda$ 转化为 $\ell_\infty$ 方盒的半径 $1/\lambda$。

<!--en:9896e968-->
最后，Adam 在纯噪声坐标上的开局更新约为稳态幅值的四倍，原因在于动量平均而非预条件子；去掉偏差校正还会使其在数百步内进一步膨胀；实践中更长的预热则针对的是早期高曲率。超越对角缩放后，K-FAC、Shampoo 与 Muon 等 Kronecker 分解预条件子用两个紧凑因子捕捉权重矩阵内的跨坐标结构，其中 Muon 齐平了层更新的各个奇异方向。

<!--en:2294243a-->
## 练习

<!--en:915d4364-->
1. **度量视角下的 AdaGrad**。:numref:`sec_mdl-gradient-based-optimization` 的练习 :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b 证明，在范数 $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P} \mathbf{d}}$ 下的最速下降方向正比于 $-\mathbf{P}^{-1}\nabla f$。
    1. 取 $\mathbf{P}_t = \mathrm{diag}\bigl(\sqrt{\mathbf{s}_t}\bigr) + \epsilon \mathbf{I}$（$\mathbf{s}_t = \sum_{\tau \le t} \mathbf{g}_\tau^2$），还原出 :eqref:`eq_mdl-opt-adagrad`。
    1. 将目标函数 $f$ 替换为 $cf$（常数 $c > 0$）并令 $\epsilon = 0$。AdaGrad 更新如何变化？若改用 $\mathbf{s}_t$ 而非 $\sqrt{\mathbf{s}_t}$ 构造 $\mathbf{P}_t$，更新又如何变化？将两者与梯度下降和牛顿法对比。
    1. 设某坐标的梯度独立同分布且 $\mathbb{E}[g_{t,i}^2] = \sigma^2$。在这两种选择下，该坐标的等效步长随 $t$ 衰减得多快？又如何依赖 $\sigma$？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`

<!--en:ddefe05e-->
1. **集中梯度与 AdaGrad 上界**。在欧几里得直径为 $D_2$ 的凸集上，当 $\|\mathbf{g}_t\| \le G$ 时，调优全局步长的投影在线梯度下降在常数因子意义下的遗憾为 $D_2 G \sqrt{T}$（练习 :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`）；对角 AdaGrad 的遗憾为 $D_\infty \sum_{i=1}^{d} \sqrt{\sum_{t=1}^{T} g_{t,i}^2}$，其中 $D_\infty$ 为集合在 $\ell_\infty$ 范数下的直径 :cite:`Duchi.Hazan.Singer.2011`。取方盒 $[-1, 1]^d$ 与独热梯度：每步独立以概率 $p_i$ 选中一个坐标 $i$ 收到 $+1$ 或 $-1$，其余坐标均收到 $0$。
    1. 计算两者的上界。对 AdaGrad，用 Jensen 不等式界定每个平方根的期望，证明 AdaGrad 上界与梯度下降上界之比至多为 $\sum_i \sqrt{p_i}/\sqrt{d}$。
    1. 对均匀 $p_i$ 以及 $d = 10^4$、$\alpha \in \{1, 2, 3\}$ 的齐普夫词频 $p_i \propto i^{-\alpha}$ 计算该比值。
    1. 自然文本中的词频服从 $\alpha \approx 1$ 的齐普夫定律，此时你算出的比值约为 $0.63$。词袋模型从 :numref:`subsec_mdl-per-coordinate` 所述的 $\sqrt{d}$ 因子中真正拿到了多少？哪种梯度质量分布能拿满全部增益？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`

<!--en:d7f40a1b-->
1. **手算 Reddi 反例**。取 $C = 4$、$\beta_1 = 0$、命题中的 $\beta_2 = 1/(1 + C^2) = 1/17$ 且不做偏差校正，与 `online` 相同。
    1. 假设固定步长 $\eta$、迭代点位于 $[-1, 1]$ 内部且 $v_t$ 已进入稳态周期。记 $+C$ 步之后的 $v$ 为 $v_a$，闭式求解三步递推以得 $v_a$，并导出正文的周期值 $15.12$、$1.83$、$1.05$ 及三步位移。计算 SGD 的三步位移 $\eta g_t/C$。相对于 SGD，Adam 放大了哪几步？为什么？
    1. AMSGrad 将 $v_t$ 替换为 $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$。证明只要 $\eta_t$ 单调不增，等效步长 $\eta_t/\sqrt{\tilde{v}_t}$ 也随 $t$ 单调不增。计算它在周期稳态下的三步位移，证明净位移为 $-0.51\,\eta$。
    1. 命题对步长 $\eta_t = \eta/\sqrt{t}$ 要求 $\eta < \sqrt{1 - \beta_2}$。指出这一条件用在哪里：从 $x = 1$ 开始一个周期，利用 $+C$ 梯度后满足 $v \ge (1-\beta_2)C^2$ 证明该周期第一步落入 $(0, 1)$，从而投影不起作用。
   :exlabel:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand`

<!--en:2e9f42d0-->
1. **在线梯度下降的遗憾**。● 投影在线梯度下降执行 $\mathbf{x}_{t+1} = \Pi_{\mathcal{C}}(\mathbf{x}_t - \eta_t \mathbf{g}_t)$（$\mathbf{g}_t = \nabla f_t(\mathbf{x}_t)$），其中 $\Pi_{\mathcal{C}}$ 是到直径为 $D$ 的闭凸集 $\mathcal{C}$ 的欧几里得投影，$\|\mathbf{g}_t\| \le G$，步长 $\eta_t$ 单调不增 :cite:`Zinkevich.2003`。
    1. 证明遗憾满足

       $$\sum_{t=1}^{T} f_t(\mathbf{x}_t) - \min_{\mathbf{x} \in \mathcal{C}} \sum_{t=1}^{T} f_t(\mathbf{x}) \;\le\; \frac{D^2}{2\eta_T} + \frac{G^2}{2} \sum_{t=1}^{T} \eta_t.$$

       从 $f_t(\mathbf{x}_t) - f_t(\mathbf{x}) \le \mathbf{g}_t^\top(\mathbf{x}_t - \mathbf{x})$ 出发，并利用投影不会增大到 $\mathcal{C}$ 中任意点的距离。
    1. 证明 $\eta_t = D/(G\sqrt{t})$ 给出至多 $\tfrac32 DG\sqrt{T}$ 的遗憾，而对任意 $c > 0$，$\eta_t = c/t$ 的上界均随 $T$ 线性增长。
    1. 结合这两条界与练习 :exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`c 中的衰减速率，解释为何 AdaGrad 除以 $\sqrt{\mathbf{s}_t}$ 而非 $\mathbf{s}_t$。
   :exlabel:`ex_mdl-adaptive-stochastic-methods-regret-ogd`

<!--en:235dcc95-->
1. [code] **旋转敏感性**。● 使用 `#adaptive-stochastic-methods-adam-vs-gd` 代码单元中的 `rotated`、`run` 及更新工厂函数。
    1. 证明在 $\mathbf{A}_\theta$ 上从 $\mathbf{R}_\theta(1, 1)^\top$ 出发的梯度下降与重球动量迭代点，等于它们在对齐狭谷上迭代点左乘 $\mathbf{R}_\theta$，因此步数不依赖 $\theta$。
    1. 对 $\beta_1 = 0$、$\theta = \pi/4$，在表格网格的每个 $\eta$ 下运行 $40{,}000$ 步并打印 $f$，与正文公式 $250\,\eta^2$ 比较。Adam 相对于梯度下降残存的优势来自哪个组件？
    1. 打印 $\theta = \pi/16$ 时 Adam 的逐坐标等效步长。为何哪怕如此微小的旋转，也会抹掉 Adam 在对齐狭谷上建立的大部分步长比？
    1. :numref:`sec_mdl-gradient-based-optimization` 的练习 :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` 指出，$-\mathrm{sign}(\mathbf{g})$ 是 $\ell_\infty$ 范数下的最陡方向，而 $-\mathbf{U}\mathbf{V}^\top$（$\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$）是谱范数下的最陡方向。证明 $\beta_1 = \beta_2 = 0$ 且 $\epsilon = 0$ 的 Adam 沿 $-\mathrm{sign}(\mathbf{g}_t)$ 迈步。再设 $\mathbf{Q}_1$ 与 $\mathbf{Q}_2$ 为正交矩阵，证明映射 $\mathbf{G} \mapsto \mathbf{U}\mathbf{V}^\top$ 与 $\mathbf{G} \mapsto \mathbf{Q}_1 \mathbf{G} \mathbf{Q}_2$ 可交换，并举一个 $2 \times 2$ 反例说明符号映射不可交换。这对 Muon 与 Adam 的旋转敏感性有何启示？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`

<!--en:990611fd-->
1. [extended] **AdamW 的隐式 $\ell_\infty$ 约束**。●● :numref:`subsec_mdl-decoupled-weight-decay` 的命题发现，AdamW 的不动点落在方盒 $|w_i| < 1/\lambda$ 内，且当 $\epsilon \to 0$ 时凡梯度非零的坐标均落在边界上。:citet:`Xie.Li.2024` 证明，若满足 $\beta_1 \le \beta_2$ 且步长 $\eta$ 单调不增、级数发散的全批量 AdamW 收敛，则其极限是 $\min_{\mathbf{w}} \ell(\mathbf{w})$ 满足 $\|\mathbf{w}\|_\infty \le 1/\lambda$ 的 KKT 点。
    1. 可行点 $\mathbf{w}$ 是该问题的 KKT 点（:numref:`sec_mdl-constrained-optimization-duality` 一般性地推导这些条件），当且仅当每个坐标在 $|w_i| < 1/\lambda$ 时满足 $\partial_i \ell(\mathbf{w}) = 0$、在 $|w_i| = 1/\lambda$ 时满足 $w_i\, \partial_i \ell(\mathbf{w}) \le 0$。证明在这样的点处，不存在任何可行方向能在一阶意义上降低 $\ell$。
    1. 在 AdamW 条件 :eqref:`eq_mdl-opt-adamw-fixed-point` 中令 $\epsilon = 0$（定理设定）。证明 $\partial_i \ell \ne 0$ 的坐标满足 KKT 条件。为什么单凭该条件无法保证梯度为零的坐标满足 $|w_i| \le 1/\lambda$？
    1. 生成 $n = 100$、$d = 5$、标准正态特征与标签 $y_i = \mathrm{sign}(\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}})$ 的线性可分逻辑回归数据，使无正则化损失不存在有限最小值点。对 $\lambda \in \{0.05, 0.1, 0.2\}$，取 $\epsilon = 10^{-16}$、余弦调度从 $10^{-2}$ 衰减至 $0$ 运行 $5 \times 10^4$ 步全批量 AdamW。将结果与投影梯度下降（每步梯度更新后将各坐标裁剪到 $[-1/\lambda, 1/\lambda]$）求得的方盒约束解以及在 $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 上运行的 Adam 对比。
    1. 用批量大小 $10$ 和 $50$ 的小批量梯度重复 AdamW 实验。迭代点最终落在方盒的什么位置？为什么？
    1. 综合以上结果，AdamW 中的 $\lambda$ 究竟控制什么？这与 :numref:`sec_mdl-maximum_likelihood` 中 $\lambda$ 的高斯先验诠释有何不同？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adamw-linf`

<!--en:a60e1f77-->
1. **Kronecker 恒等式及其代价**。对 $\mathrm{vec}$ 采用按列堆叠。
    1. 写出乘积的第 $j$ 列，证明 $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$，并证明 $(\mathbf{B} \otimes \mathbf{D})(\mathbf{B}' \otimes \mathbf{D}') = (\mathbf{B}\mathbf{B}') \otimes (\mathbf{D}\mathbf{D}')$。
    1. 对对称可逆因子导出 :eqref:`eq_mdl-opt-kronecker`。若因子不对称，或改用按行堆叠，该公式如何修改？
    1. 对 $m \times n$ 层，比较对完整 $mn \times mn$ 矩阵求逆并作用的运算量，与对两个因子求逆并按 :eqref:`eq_mdl-opt-kronecker` 作用的运算量（$O(m^3 + n^3 + mn(m + n))$）。在 $m = n = 4096$ 以及 $m = 4096$、$n = 16384$ 处分别计算两者数值。
    1. 对单个梯度 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$，令 $\mathbf{P}_{\mathrm{l}} = \mathbf{G}\mathbf{G}^\top$ 与 $\mathbf{P}_{\mathrm{r}} = \mathbf{G}^\top\mathbf{G}$。证明 Shampoo 步 $\mathbf{P}_{\mathrm{l}}^{-1/4}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-1/4}$ 等于 $\mathbf{U}\mathbf{V}^\top$。当 $\mathbf{G}$ 非方阵时，逆四次方根应如何理解？结果保留了哪些奇异向量？

<!--en:f53f2a34-->
[讨论](https://d2l.discourse.group/t/36829)

<!--en:b694fbe2-->
自适应方法<br>**AdaGrad · RMSProp · Adam 与偏差校正 · 尺度不变性 · 旋转敏感性 · AdamW · 预热 · K-FAC 与 Muon**

<!--en:9654e43b-->
::: {.slide title="为何单一全局学习率会卡住网络训练"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:25d8c212-->
现代神经网络拥有 $10^7$ 至 $10^{11}$ 个参数，各层与各坐标的曲率相差好几个数量级。在 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ 上从 $(1, 1)$ 降至 $f(\mathbf{x}) < 10^{-8}$：

<!--en:250c7aad-->
- **最优单步长 GD**（$\eta = 2/1001$）：$6{,}160$ 步。

<!--en:c790cd3d-->
- **调优重球动量**：$296$ 步。

<!--en:2382bcd5-->
- **逐坐标 RMS 缩放**（与轴对齐）：**$22$ 步**，且 $\kappa$ 从 $10^3$ 增至 $10^5$ 仅多 $6$ 步。

<!--en:dfb2be84-->
- **旋转 $45^\circ$ 后**：单靠缩放**永远**达不到 $10^{-8}$。

<!--en:1b295193-->
::: {.slide title="理想对角预条件与梯度代理"}

<!--en:a292733c-->
[逐坐标缩放]{.kicker}

<!--en:c764f46d-->
在对角碗 $f(\mathbf{x}) = \tfrac12\sum_i h_i x_i^2$ 上，各坐标按 $x_{t+1,i} = (1 - \eta_i h_i)x_{t,i}$ 更新：

<!--en:65f5dfc6-->
- **对角牛顿理想**：取 $\eta_i = 1/h_i$ 一步归零，彻底消除 $\kappa = h_{\max}/h_{\min}$。

<!--en:19092a99-->
- **未知且含噪的曲率**：深度学习中 $h_i$ 未知且被小批量噪声掩盖。

<!--en:090e1d6e-->
- **梯度 RMS 代理**：因 $|g_i| = h_i|x_i|$，用历史梯度的滑动 RMS $\sqrt{v_{t,i}}$ 去除每步，自动为更陡峭的轴分配更小步长。

<!--en:b1927b21-->
::: {.slide title="AdaGrad：累积逐坐标归一化"}

<!--en:260a9800-->
[AdaGrad]{.kicker}

<!--en:25a4f19e-->
**AdaGrad** 按元素累加梯度平方和 $\mathbf{s}_t$，并用 $\sqrt{s_{t,i}}$ 去除每一步：

<!--en:a57928d1-->
- **罕见特征与高频特征**：$10^4$ 步后，高频特征（$g_{t,1} = \pm 1$）步长为 $\eta/100$，仅触发一次的罕见词元嵌入仍保留完整步长 $\eta$。

<!--en:46b4d4ab-->
- **对角度量**：度量矩阵 $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$ 下的最速下降。

<!--en:fa9992cb-->
::: {.slide title="在线凸遗憾与 AdaGrad 的内置衰减"}

<!--en:260a9800-2-->
[AdaGrad]{.kicker}

<!--en:20310b10-->
AdaGrad 专为**在线凸优化**设计，旨在最小化累积遗憾 $\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$：

<!--en:b5ac5605-->
- **坐标自适应遗憾界**：在 $\ell_\infty$ 直径为 $D_\infty$（$D_2 = \sqrt{d}\,D_\infty$）的方盒上，在线梯度下降遗憾为 $O(D_2 G\sqrt{T})$，而 AdaGrad 达到：
  $$\text{Regret}_T(\text{AdaGrad}) = O\!\left(D_\infty \sum_{i=1}^d \sqrt{\sum_{t=1}^T g_{t,i}^2}\right)$$
  当梯度质量集中在少数坐标（如齐普夫词频）时，AdaGrad 上界的缩减因子最高可达 $\sqrt{d}$。

<!--en:97e879f1-->
- **AdaGrad 为何在深度网络上停滞**：在方差 $\sigma^2$ 的持久小批量噪声下，累计和线性增长（$s_{t,i} \approx \sigma^2 t$），即便优化器远未到达最小值，等效步长 $\eta/(\sigma\sqrt{t})$ 也会无情衰减归零。

<!--en:92b46ebf-->
::: {.slide title="RMSProp：梯度平方的指数滑动平均"}

<!--en:574f0b23-->
[RMSProp]{.kicker}

<!--en:347d2c90-->
**RMSProp** 用梯度平方的指数滑动平均（EMA）取代 AdaGrad 的全历史累加：

<!--en:226fb179-->
- **有限记忆窗口**：旧梯度平方的权重每 $k_{1/2} = \frac{\log 2}{1 - \beta_2}$ 步减半（$\beta_2 = 0.9$ 时 $\approx 7$ 步，$\beta_2 = 0.999$ 时 $\approx 693$ 步）。

<!--en:e128daba-->
- **步长不归零**：平稳噪声下等效步长保持远离零，并能追踪变化的曲率。

<!--en:b7ef2396-->
::: {.slide title="Adam：动量与 RMS 归一化的结合"}

<!--en:4fdf6ec1-->
[Adam]{.kicker}

<!--en:fc28ac09-->
**Adam** 将 RMSProp 的二阶矩 EMA $\mathbf{v}_t$ 与一阶矩动量 EMA $\mathbf{m}_t$ 配对，并对两者的零初始化做偏差校正：

<!--en:e75da66f-->
- **标准默认值**：$\beta_1 = 0.9$（半衰期 $\approx 7$ 步），$\beta_2 = 0.999$（半衰期 $\approx 693$ 步），$\epsilon = 10^{-8}$。

<!--en:31d19444-->
- **双重作用**：先由 $\hat{\mathbf{m}}_t$ 平滑高频震荡，再除以 $\sqrt{\hat{\mathbf{v}}_t}$ 做尺度归一化。

<!--en:e318e5f1-->
::: {.slide title="为何零初始化必须配偏差校正"}

<!--en:4fdf6ec1-2-->
[Adam]{.kicker}

<!--en:d0e9eca6-->
若梯度平方尺度平稳（$\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$），等比级数求和给出：

<!--en:b13cf763-->
- 当 $\beta_2 = 0.999$ 时，$\mathbf{v}_{10}$ 仅占 $\overline{\mathbf{g}^2}$ 的 $1\%$，$\mathbf{v}_{1000}$ 也仅占 $63\%$。

<!--en:8fdff086-->
- **无偏差校正时的步长膨胀**：去掉两项偏差校正会把更新放大 $\frac{1 - \beta_1^t}{\sqrt{1 - \beta_2^t}}$ 倍，从 $3.16\times$（$t=1$）起步并在 $t=12$ 飙升至 **$6.6\times$**，因为 $\mathbf{m}_t$ 填充速度比 $\mathbf{v}_t$ 快 $100\times$。

<!--en:4cada730-->
::: {.slide title="Adam 的精确逐坐标尺度不变性"}

<!--en:3142969a-->
[尺度不变性]{.kicker}

<!--en:02aab5fa-->
当 $\epsilon = 0$ 且 $\nabla\tilde{f}(\mathbf{x}) = \mathrm{diag}(c_1, \ldots, c_d)\nabla f(\mathbf{x})$（$c_i > 0$）时，EMA 的线性性给出 $\tilde{m}_{t,i} = c_i m_{t,i}$ 与 $\tilde{v}_{t,i} = c_i^2 v_{t,i}$：

<!--en:1a77bd6b-->
- **完全重合的轨迹**：Adam 在 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上从 $(1, 1)$ 出发所走的路径 $x_{t,1} = x_{t,2}$，与在圆球 $\tfrac12(x_1^2 + x_2^2)$ 上完全一致。

<!--en:54c5cecd-->
::: {.slide title="尺度不变性的推论与边界"}

<!--en:3142969a-2-->
[尺度不变性]{.kicker}

<!--en:7a7a8004-->
将尺度不变性定理应用于 $f(\mathbf{x}) = \tfrac12\sum_{i=1}^d h_i x_i^2$，同时解释了 Adam 在对齐狭谷上的威力及其结构边界：

<!--en:cb22dd60-->
- **每个对齐狭谷都是圆碗**：因为 $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$ 是各向同性球面 $\tfrac12\|\mathbf{x}\|^2$ 的梯度按 $c_i = h_i$ 缩放所得，Adam 在 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上从 $(1, 1)$ 出发走出的轨迹 $x_{t,1} = x_{t,2}$ 与在 $\tfrac12(x_1^2 + x_2^2)$ 上*完全相同*。

<!--en:c0ace18b-->
- **距离取代曲率**：由于前期每步无论 $h_i$ 多大都将各坐标移动约 $\pm\eta$，迭代次数随初始距离 $\|\mathbf{x}_0\|_\infty / \eta$ 而非 $\kappa = h_{\max}/h_{\min}$ 缩放。

<!--en:a5b0c075-->
- **不变性的三条边界**：
  1. 一旦 $|g_{t,i}| \lesssim \epsilon$，$\epsilon > 0$ 会打破不变性。
  2. Adam 一般*不是*符号下降：仅在 $t=1$、$\beta_1 = \beta_2 = 0$ 或 $|g_{t,i}|$ 在 $\hat{v}_t$ 记忆内恒定时退化为 $-\eta\,\mathrm{sign}(\mathbf{g}_t)$。
  3. 不变性仅对*对角*坐标缩放成立，在正交旋转下失效。

<!--en:d49581f7-->
::: {.slide title="公平基准：对齐狭谷与旋转 45° 狭谷"}

<!--en:61096002-->
[旋转敏感性]{.kicker}

<!--en:069f4ab7-->
在对齐狭谷与旋转 $\theta = 45^\circ$ 的狭谷上，将理论最优调参的 GD 与重球动量（已知精确特征值 $\mu = 1, L = 1000$）与 Adam（纯缩放 $\beta_1 = 0$ 对默认 $\beta_1 = 0.9$）的 7 点学习率扫描对比：

<!--en:3e8670ce-->
::: {.slide title="剖析基准：鲁棒性与旋转"}

<!--en:61096002-2-->
[旋转敏感性]{.kicker}

<!--en:d4c5362d-->
- **对齐**（$\theta = 0^\circ$）：纯缩放 Adam（$\beta_1 = 0$）仅需 **$22$ 步**，默认 Adam（$\beta_1 = 0.9$）在 $100\times$ 步长 $\eta$ 范围内均需 $165$–$205$ 步。

<!--en:e5f02348-->
- **旋转**（$\theta = 45^\circ$）：GD（$6{,}160$ 步）与重球动量（$296$ 步）旋转不变，而纯缩放 Adam 锁死在二周期循环，默认 Adam 退化至 $559$–$12{,}862$ 步。

<!--en:2264e929-->
- **为何 $45^\circ$ 击溃对角缩放**：陡峭模态 $(-1, 1)/\sqrt{2}$ 等量投影到两轴，使 $\hat{v}_{t,1} \approx \hat{v}_{t,2}$，对角预条件子塌缩为标量。

<!--en:0440115c-->
::: {.slide title="跨曲率比的等效步长"}

<!--en:61096002-3-->
[旋转敏感性]{.kicker}

<!--en:0107200e-->
在对齐狭谷（$\beta_1 = 0, \eta = 0.1, \epsilon = 0$）上，Adam 仅凭梯度幅值在第一步就发现了 $1000{:}1$ 的曲率比：

<!--en:eac28b69-->
- $\kappa$ 扩大 $10^5\times$（$1$ $\to$ $10^3$ $\to$ $10^5$）仅增加 $14$ 步（$40$ $\to$ $48$ $\to$ $54$），而将 $\mathbf{x}_0$ 移远 $100\times$（$1$ $\to$ $100$）使步数暴增 $\approx 86\times$（$48$ $\to$ $4{,}145$）。

<!--en:31d4da85-->
::: {.slide title="Reddi 凸反例：Adam 何时发散"}

<!--en:b72f7060-->
[收敛局限]{.kicker}

<!--en:5e7d86f7-->
在 $x \in [-1, 1]$ 上考虑三周期凸损失 $(+4x, -x, -x)$，每周期斜率之和为 $+2$，唯一最优解为 $x^\star = -1$：

<!--en:a75ecaf2-->
- **短 EMA 记忆**（$\beta_2 = 1/17, \beta_1 = 0$）：经 $(+4, -1, -1)$ 后 $\sqrt{v_t}$ 落定于 $(3.89, 1.35, 1.02)$，归一化步长为 $-1.03\eta, +0.74\eta, +0.98\eta$（净漂移 **$+0.69\eta > 0$**，奔向最差点 $x = +1$）。

<!--en:57a5cb31-->
- **AMSGrad 修复**：取历史最大值 $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$ 将历史极值钉在 $\sqrt{\tilde{v}_t} = 3.89$，恢复朝向 $x^\star = -1$ 的净漂移 $-0.51\eta$。

<!--en:43db8fef-->
::: {.slide title="AMSGrad 借历史最大值恢复收敛"}

<!--en:b72f7060-2-->
[收敛局限]{.kicker}

<!--en:de40e535-->
**AMSGrad** 将分母中的 $\mathbf{v}_t$ 替换为其历史最大值 $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$，保证等效步长 $\eta_t / \sqrt{\tilde{\mathbf{v}}_t}$ 单调不增，从而修补 Reddi 反例：

<!--en:0fa73d66-->
- 当 $\tilde{v}_t$ 钉在 $15.12$ 时，三步变为 $-1.03\eta, +0.26\eta, +0.26\eta$（净漂移 $-0.51\eta$ 朝向 $x^\star = -1$），与 SGD 齐头并进，而标准 Adam 锁死在 $x = +1$。

<!--en:1cb52370-->
::: {.slide title="自适应方法中的权重衰减：耦合对 AdamW"}

<!--en:1fdef517-->
[解耦权重衰减]{.kicker}

<!--en:de06a05d-->
在普通 SGD 中，向损失添加 $\ell_2$ 惩罚 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$（$\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{w}_t$）与每步将权重乘以 $(1 - \eta\lambda)$ 完全等价。在 Adam 中，让 $\lambda\mathbf{w}_t$ 经过预条件子 $\sqrt{\hat{\mathbf{v}}_t}$ 会把衰减与梯度尺度耦合在一起：

<!--en:8073ff85-->
- **耦合 $\ell_2$ 衰减的缺陷**：历史梯度大的坐标（$\sqrt{\hat{v}_{t,i}} \gg 1$）几乎不受权重衰减作用，而安静坐标（$\sqrt{\hat{v}_{t,i}} \ll 1$）被剧烈收缩。

<!--en:c0526a26-->
- **AdamW 更新**（Loshchilov 与 Hutter，2019）：
  $$\mathbf{w}_{t+1} = (1 - \eta\lambda)\,\mathbf{w}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$
  仅有数据损失梯度进入 $\mathbf{m}_t$ 与 $\mathbf{v}_t$，乘法收缩 $(1 - \eta\lambda)$ 均匀作用于所有参数。

<!--en:339f1e6f-->
::: {.slide title="耦合衰减如何在噪声下扭曲收缩"}

<!--en:1fdef517-2-->
[解耦权重衰减]{.kicker}

<!--en:096e57bb-->
仿真两组各 $10^4$ 个初始化为 $w_0 = 1$ 的权重，分别接收尺度为 $\sigma_1 = 10$ 与 $\sigma_2 = 0.1$ 的纯零均值高斯梯度噪声，运行 $T = 4{,}000$ 步（$\eta = 10^{-3}, \lambda = 0.1$）：

<!--en:c86a3eec-->
- 耦合 Adam 对安静权重的衰减快 $100\times$（每步 $10^{-3}$ 对 $10^{-5}$，终点约 $0.03$ 对 $0.96$），而 AdamW 将两组均匀收缩至 $(1 - \eta\lambda)^T \approx \exp(-0.4) \approx 0.670$。

<!--en:b5ab4f4f-->
::: {.slide title="精确梯度不动点：MAP 对 ℓ∞ 方盒"}

<!--en:1fdef517-3-->
[解耦权重衰减]{.kicker}

<!--en:fed116f0-->
当精确梯度稳态（$\hat{\mathbf{m}}_t \to \mathbf{u}, \hat{\mathbf{v}}_t \to \mathbf{u}^2$）时，耦合 Adam 与 AdamW 收敛到截然不同的驻点：

<!--en:2b28feef-->
- **耦合 Adam**：归零当且仅当 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$（高斯 MAP 解）。

<!--en:01558ae1-->
- **解耦 AdamW**（$\epsilon \to 0$）：强制满足隐式 $\ell_\infty$ 方盒约束 $\min_{\|\mathbf{w}\|_\infty \le 1/\lambda} \ell(\mathbf{w})$ 的 KKT 条件。

<!--en:050a06db-->
::: {.slide title="剖析起始几步与学习率预热"}

<!--en:88464b8d-->
[预热动力学]{.kicker}

<!--en:fae3482b-->
在 $t = 1$ 步，偏差校正给出 $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ 与 $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$，因此 Adam 的第一步在每个坐标上都是完整符号步：

<!--en:ba615cc3-->
- **为何纯噪声坐标在 $t = 1$ 时多跳 $4\times$**：在梯度为独立零均值噪声 $g_t \sim \mathcal{N}(0, \sigma^2)$ 的坐标上，$t = 1$ 步的 RMS 幅值为 $1.00\,\eta$。

<!--en:b389e874-->
- **动量 EMA 的稳态方差**：一旦 $\mathbf{m}_t = (1 - \beta_1)\sum_{\tau \le t}\beta_1^{t-\tau}g_\tau$ 平均了 $\sim \frac{1}{1-\beta_1} = 10$ 个独立样本，其方差降至 $\frac{1 - \beta_1}{1 + \beta_1}\sigma^2$，稳态 RMS 更新仅为：
  $$\text{RMS}\!\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}}\right) \to \sqrt{\frac{1 - \beta_1}{1 + \beta_1}} = \sqrt{\frac{0.1}{1.9}} \approx 0.23$$

<!--en:0f7f8b3e-->
::: {.slide title="分解早期不稳定：动量与偏差校正"}

<!--en:88464b8d-2-->
[预热动力学]{.kicker}

<!--en:aca4ddae-->
在 $20{,}000$ 个独立噪声坐标上追踪 RMS 更新（以 $\eta$ 计），剥离了动量窗口、偏差校正与线性预热各自的作用：

<!--en:e787d57a-->
::: {.slide title="分解早期不稳定：动量与偏差校正（续）"}

<!--en:88464b8d-3-->
[预热动力学]{.kicker}

<!--en:dbfd61e5-->
- 将 $\hat{\mathbf{v}}_t$ 替换为精确方差 $\sigma^2 = 1$ 后 $1.00 \to 0.23$ 曲线丝毫不变：含噪坐标的早期步长膨胀源于 $10$ 步动量窗口（$20$ 步预热即可驯服），而深度网络中更长的预热用于防范初期过高的 Hessian 锐度 $\lambda_{\max}$。

<!--en:e154f377-->
::: {.slide title="超越对角缩放：Kronecker 分解度量"}

<!--en:03593d93-->
[结构化预条件子]{.kicker}

<!--en:603ac64b-->
为了处理曲率混合坐标的旋转狭谷、又不必为完整 $d \times d$ 预条件子付出 $O(d^2)$ 存储，结构化方法利用了神经网络层的**矩阵形状**：

<!--en:78c115b8-->
- **秩一层梯度**：对线性层 $\mathbf{y} = \mathbf{W}\mathbf{a}$（$\mathbf{W} \in \mathbb{R}^{m \times n}$，输入 $\mathbf{a} \in \mathbb{R}^n$，输出梯度 $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$），权重梯度为 $\mathbf{G} = \boldsymbol{\delta}\mathbf{a}^\top$，按列堆叠成向量形式为 $\mathrm{vec}(\mathbf{G}) = \mathbf{a} \otimes \boldsymbol{\delta}$。

<!--en:27c59ab3-->
- **Kronecker 分解**：将 $(mn) \times (mn)$ 外积曲率 $\mathbb{E}[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)]$ 近似为 $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$（$\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top] \in \mathbb{R}^{n \times n}$，$\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top] \in \mathbb{R}^{m \times m}$），即可通过两次小矩阵乘法对预条件子求逆并作用：
  $$\big(\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}\big)^{-1}\mathrm{vec}(\mathbf{V}) = \mathrm{vec}\big(\mathbf{S}_{\mathrm{out}}^{-1}\,\mathbf{V}\,\mathbf{S}_{\mathrm{in}}^{-1}\big)$$

<!--en:d1ed3954-->
::: {.slide title="Kronecker 分解的存储与 FLOP 节省"}

<!--en:03593d93-2-->
[结构化预条件子]{.kicker}

<!--en:9822a076-->
对单个 $4096 \times 4096$ Transformer 权重矩阵（$d = mn \approx 1.68 \times 10^7$ 参数），对比完整 $(mn) \times (mn)$ 曲率矩阵与两个 $4096 \times 4096$ Kronecker 因子：

<!--en:6514b2d5-->
- Kronecker 分解将存储压缩 **$8.4 \times 10^6\times$**（从 $2.8 \times 10^{14}$ 个元素降至 $3.4 \times 10^7$），将求逆开销压缩 **$3.4 \times 10^{10}\times$**（从 $4.7 \times 10^{21}$ FLOPs 降至 $1.4 \times 10^{11}$ FLOPs）。

<!--en:9548be14-->
::: {.slide title="预条件阶梯：K-FAC、Shampoo、Muon"}

<!--en:03593d93-3-->
[结构化预条件子]{.kicker}

<!--en:c4bc3293-->
现代矩阵优化器对 $m \times n$ 梯度/动量矩阵 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 施加双侧预条件 $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$：

<!--en:79e6fe78-->
- **K-FAC**（$a = 1$）**与 Shampoo**（$a = 1/4$）：借行、列协方差近似费希尔 / 矩阵 AdaGrad 因子。

<!--en:14ca6977-->
- **Muon**（极因子 $\mathbf{U}\mathbf{V}^\top$）：经快速 Newton–Schulz 迭代将所有奇异值齐平为 $1$，且与任意正交旋转可交换。

<!--en:c798e3a3-->
::: {.slide title="概念自测：尺度不变性、AdamW 与 Muon"}

<!--en:26a317d8-->
[概念自测]{.kicker}

<!--en:d5f3fdb4-->
检验对自适应与矩阵预条件优化器的理解：

<!--en:7e3f3b1c-->
1. 在 $t = 1$ 步，带偏差校正的 Adam（$\epsilon = 10^{-8}$）会将梯度为 $g_{1,i} = 10^{-6}$ 的坐标移动多远？$\beta_2 = 0.999$ 经过多少步会将旧梯度平方的权重减半？

<!--en:3b6989ab-->
2. 在精确梯度与 $\lambda = 1$ 下的一维损失 $\ell(w) = \tfrac12(w - 3)^2$ 上，耦合 Adam（$\ell_2$ 惩罚）与解耦 AdamW（$\epsilon \to 0$）的稳态不动点分别是什么？

<!--en:6fce0983-->
3. 为何将 $1000{:}1$ 狭谷旋转 $45^\circ$ 会击溃 Adam 的对角缩放，却保持 Muon 极因子 $\mathbf{U}\mathbf{V}^\top$ 的等变性？

<!--en:399b9ffa-->
**答案**：**(1)** $t = 1$ 时 $\hat{m}_{1,i}/\sqrt{\hat{v}_{1,i}} = \mathrm{sign}(g_{1,i})$，步长为 $\eta \frac{10^{-6}}{10^{-6} + 10^{-8}} \approx \mathbf{0.99\,\eta}$。$\beta_2 = 0.999$ 的半衰期为 $\frac{\log 2}{1 - 0.999} \approx \mathbf{693\text{ steps}}$。**(2) 耦合 Adam** 解 $(w - 3) + \lambda w = 0 \implies w^\star = \frac{3}{1+1} = \mathbf{1.5}$；**AdamW** 将无约束最小值点 $w = 3$ 裁剪到 $\ell_\infty$ 方盒 $|w| \le 1/\lambda = 1$，停在 $w^\star = \mathbf{1.0}$。**(3)** 旋转 $45^\circ$ 混合了坐标，使两轴都看到陡峭模态（$\hat{v}_1 \approx \hat{v}_2$），Adam 的对角预条件子退化为标量单位阵；相反，在正交旋转 $\mathbf{Q}_1\mathbf{G}\mathbf{Q}_2^\top = (\mathbf{Q}_1\mathbf{U})\boldsymbol{\Sigma}(\mathbf{Q}_2\mathbf{V})^\top$ 下，极因子映为 $\mathbf{Q}_1(\mathbf{U}\mathbf{V}^\top)\mathbf{Q}_2^\top$，随基底干净旋转。

<!--en:912429bf-->
::: {.slide title="小结：自适应与结构化预条件子"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:b5b0979a-->
| 优化器 | 预条件子 / 更新形式 | 不变性 | 内存开销 | 核心优势与局限 |

<!--en:96274ca8-->
| **AdaGrad** | $\mathbf{s}_t = \sum_{\tau \le t}\mathbf{g}_\tau^2$，步长 $\propto \mathbf{s}_t^{-1/2}\mathbf{g}_t$ | 对角坐标尺度 | $1$ 个向量（$d$） | 最优稀疏凸遗憾；$1/\sqrt{t}$ 衰减在深度网络上停滞 |

<!--en:b5b66ecb-->
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | 对角坐标尺度 | $1$ 个向量（$d$） | 步长不归零；缺乏动量平滑时较含噪 |

<!--en:d7397442-->
| **Adam / AMSGrad** | 偏差校正 $\hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | 精确对角尺度（$\epsilon=0$） | $2$ 个向量（$2d$） | 在轴对齐狭谷上快且稳健；旋转 $45^\circ$ 时失效 |

<!--en:a17d0641-->
| **AdamW** | 解耦 $(1-\eta\lambda)\mathbf{w}_t - \eta\hat{\mathbf{m}}_t/\sqrt{\hat{\mathbf{v}}_t}$ | 跨尺度均匀衰减 | $2$ 个向量（$2d$） | Transformer 默认之选；不动点落在 $\ell_\infty$ 方盒 $\|\mathbf{w}\|_\infty \le 1/\lambda$ |

<!--en:1a64a295-->
| **K-FAC / Shampoo** | 双侧 $\mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$（$m \times n$ 层） | 层行/列变换 | 每层 $m^2 + n^2$ | 捕捉跨坐标相关性；需周期性求矩阵根/逆 |

<!--en:6fe15f13-->
| **Muon** | $\mathbf{M}_t$ 的正交极因子 $\mathbf{U}\mathbf{V}^\top$ | 正交行/列旋转 | $1$ 个矩阵（$mn$） | 借快速 Newton–Schulz 矩阵乘法齐平奇异值 |
