<!--en:69ea020b-->
# 动量法

<!--en:8604647f-->
在 :numref:`sec_gd` 中我们看到朴素梯度下降为何在病态山谷上举步维艰：最陡曲率 $\lambda_{\max}$ 施加了稳定性上限 $\eta < 2/\lambda_{\max}$，迫使最平缓方向 $\lambda_{\min}$ 每步至多收缩 $O(1/\kappa)$，其中 $\kappa = \lambda_{\max}/\lambda_{\min}$ 是条件数。朴素梯度下降缓慢的原因在于每步仅依赖瞬时梯度 $\mathbf{g}_t$。然而近期梯度的历史蕴含着清晰的几何信息：沿谷底方向，连续梯度始终指向同一侧；而跨越陡壁时，随着迭代点在两侧来回越冲，梯度不断翻转符号。

<!--en:06950f0c-->
:citet:`Polyak.1964` 提出沿过去梯度的指数加权和——称为**速度**——迈步，使沿平缓方向的持久分量不断累积，而跨陡峭方向的振荡分量相互抵消。类比于在摩擦力下滚落山槽的重球，**重球动量**以每个参数仅多存一个速度缓冲区的代价，将二次碗上的最坏迭代步数从 $O(\kappa)$ 压降至 $O(\sqrt{\kappa})$。

<!--en:36e5beac-->
本节分析速度递推、其有效步长与记忆时间尺度，以及经由临界阻尼实现的 $\sqrt{\kappa}$ 加速律。随后我们在全批量 softmax 回归与 `FashionCNN` 的小批量训练上检验动量法，引入 Nesterov 前瞻动量，并建立调优 $\beta$ 与 $\eta$ 的实用规则。

<!--en:dfc60fe6-->
## 动量法

<!--en:46752dd1-->
### 速度与有效步长

<!--en:5b5be529-->
给定第 $t$ 步的梯度 $\mathbf{g}_t$（精确梯度或小批量梯度），重球动量维护初值为 $\mathbf{v}_0 = \mathbf{0}$ 的速度向量 $\mathbf{v}_t$，按如下方式更新：

<!--en:e4811ab0-->
其中 $\beta \in [0, 1)$ 为动量系数（$\beta = 0$ 退化为梯度下降）。展开递推即可将速度表示为全部历史梯度的指数加权和：

<!--en:7f63dedf-->
考察该加权和在 $\eta = 0.6$ 下对山谷 $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$（$\lambda_1 = 0.2, \lambda_2 = 4$）两个坐标的作用——该步长高于朴素梯度下降的稳定性极限 $2/\lambda_2 = 0.5$，朴素梯度下降沿 $x_2$ 每步按 $1 - 4(0.6) = -1.4$ 发散。加入动量 $\beta = 0.5$ 后轨迹恢复稳定，仅用 $20$ 步就将两个坐标双双带入原点 $0.01$ 以内：

<!--en:ae08f7d7-->
两种极限情形解释了动量法为何能同时加速平缓坐标并稳定陡峭坐标：

<!--en:6c72fa63-->
* **持久梯度（平坦谷底）**：当连续梯度近乎恒定（$\mathbf{g}_{t-k} \approx \mathbf{g}$）时，速度累积至 $\mathbf{v}_t \approx (1 + \beta + \beta^2 + \cdots)\mathbf{g} = \frac{1}{1-\beta}\mathbf{g}$，给出**有效步长**
  $$\eta_\textrm{eff} = \frac{\eta}{1-\beta}.$$

<!--en:cb56143c-->
* **交替梯度（陡峭谷壁）**：当连续梯度交替变号（$\mathbf{g}_{t-k} \approx (-1)^k \mathbf{g}$）时，几何级数之和为 $1 - \beta + \beta^2 - \cdots = \frac{1}{1+\beta}$，有效步长被阻尼至 $\frac{\eta}{1+\beta}$。

<!--en:3436c174-->
:numref:`fig_opt_momentum_gain` 展示了单位大小梯度下的两种情形。

<!--en:4da29d1d-->
![$\beta = 0.5$ 时单位梯度 $g_t$（灰柱）对应的速度 $v_t = \beta v_{t-1} + g_t$（蓝线）。左图：同号梯度不断叠加，$v_t$ 趋近 $1/(1-\beta) = 2$。右图：交替变号梯度大幅抵消，$v_t$ 稳定在振幅 $1/(1+\beta) = 2/3$ 的振荡中。](../img/mdl-opt-momentum-gain.svg)

<!--en:e013621c-->
在 $\eta = 0.6$ 与 $\beta = 0.5$ 下，动量法将沿谷底的进展放大到 $\eta_{\text{eff}} = 0.6 / 0.5 = 1.2$，同时将跨越陡壁的振荡阻尼至 $0.6 / 1.5 = 0.4 < 0.5$。因此，曲率 $\lambda$ 的稳定性上限从 $\eta\lambda < 2$ 放宽至 $\eta\lambda < 2(1 + \beta)$（练习 :exref:`ex_momentum-stability`）。

<!--en:4f710858-->
### $\beta$ 的时间尺度与小批量噪声

<!--en:97ad41ef-->
由于权重 $1, \beta, \beta^2, \ldots$ 之和为 $1/(1-\beta)$，速度的有效记忆窗口为 $\tau = 1/(1-\beta)$ 步，半衰期为 $\log(1/2)/\log\beta$ 步：

<!--en:cec865dd-->
将 $\beta$ 从 $0.9$ 增至 $0.99$ 会把记忆视界与有效步长 $\eta_{\text{eff}} = \eta/(1-\beta)$ 同时扩大十倍（从 $10$ 步增至 $100$ 步）。

<!--en:756f357f-->
在随机梯度 $\mathbf{g}_t = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t$ 下，跨 $1/(1-\beta)$ 步求平均会缩小 :numref:`sec_sgd` 中的稳态噪声球吗？不会：每次噪声扰动 $\boldsymbol{\xi}_t$ 以权重 $1$ 进入 $\mathbf{v}_t$，并在后续各步按 $\beta^k$ 衰减，贡献的累积位移为 $\eta(1 + \beta + \beta^2 + \cdots)\boldsymbol{\xi}_t = \eta_{\text{eff}}\boldsymbol{\xi}_t$。因此，在有效步长 $\eta_{\text{eff}} = \eta/(1-\beta)$ 匹配时，带与不带动量的 SGD 落入方差几乎相同的稳态噪声球（练习 :exref:`ex_momentum-momentum-under-minibatch-noise`）。因此在噪声受限运行中调大 $\beta$ 时，应按 $1 - \beta$ 成比例缩小 $\eta$ 以保持 $\eta_{\text{eff}}$ 恒定。

<!--en:3834eb8f-->
## 加速与临界阻尼

<!--en:7ccb4310-->
在特征值为 $\lambda_{\min} \le \cdots \le \lambda_{\max}$、条件数 $\kappa = \lambda_{\max}/\lambda_{\min}$ 的二次型上，哪组 $(\eta, \beta)$ 最优？:citet:`Polyak.1964` 证明，取

<!--en:e5dcb3f6-->
即可达到最坏情况单步收缩因子

<!--en:fa1b1dbe-->
将达到相对精度 $\epsilon$ 所需步数从 $\frac{\kappa}{2}\log(1/\epsilon)$ 压降至 $\frac{\sqrt{\kappa}}{2}\log(1/\epsilon)$（:numref:`subsec_mdl-momentum-acceleration`）。

<!--en:997bd433-->
为了看清收缩因子为何等于 $\sqrt{\beta^\star}$，沿曲率为 $\lambda$ 的特征向量将 $\eta v_t = x_t - x_{t+1}$ 代入一维速度更新，得到二阶线性递推

<!--en:c97db829-->
其特征多项式为 $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$。由韦达定理，两根之积满足 $z_1 z_2 = \beta$。只要判别式 $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta$ 非正（对所有 $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ 成立），两根即构成共轭复根，模长完全相同，均为 $|z_1| = |z_2| = \sqrt{\beta}$，与曲率 $\lambda$ 无关（:numref:`fig_opt_critical_damping`）。

<!--en:4b4a7fe1-->
![重球动量沿曲率 $\lambda$ 的单步收缩因子随 $\beta$ 的变化。收敛在临界阻尼阈值 $\beta_\textrm{c} = (1 - \sqrt{\eta\lambda})^2$ 处最快；低于 $\beta_\textrm{c}$ 时该模态过阻尼，高于 $\beta_\textrm{c}$ 时则以模长 $\sqrt{\beta}$ 振荡衰减。](../img/mdl-opt-critical-damping.svg)

<!--en:952b3f5a-->
最优参数 :eqref:`eq_momentum-optimal` 令最平缓与最陡峭特征值的临界阻尼阈值相等，即 $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$，在使两个极端模态同时临界阻尼的同时，保证全部中间特征值 $\lambda \in [\lambda_{\min}, \lambda_{\max}]$ 均处于欠阻尼复根区间并以 $\sqrt{\beta^\star}$ 速率收缩。

<!--en:204174d9-->
在我们的山谷（$\kappa = 20$）上，:eqref:`eq_momentum-optimal` 给出 $\eta^\star \approx 0.668, \beta^\star \approx 0.403$，将渐近收缩因子从 $0.905$ 压低至 $\sqrt{\beta^\star} \approx 0.635$，把达到 $10^{-6}$ 相对误差的步数从 $139$ 步削减至 $40$ 步：

<!--en:9245e22c-->
留意第四行（$\eta = 0.3, \beta = 0.8$）：将 $\beta$ 设得远高于临界阈值 $\beta_{\text{c}}$ 会使两个坐标都处于欠阻尼状态，模长 $\sqrt{0.8} \approx 0.894$，导致轨迹越过原点并在其周围往复振铃：

<!--en:0981e9c1-->
## 数据上的动量法

<!--en:2c4af4d7-->
我们的分析预测了数据训练上的两种截然不同的区间：

<!--en:72ed1371-->
1. **曲率受限区间（精确梯度、大 $\kappa$）**：动量法允许更大的有效步长 $\eta_{\text{eff}}$，并将所需迭代次数大幅削减。

<!--en:06afa5d5-->
2. **噪声受限区间（小批量）**：稳态噪声下限由 $\eta_{\text{eff}} = \eta/(1-\beta)$ 主导，因此加入 $\beta = 0.9$ 会将最优学习率下移 $1 - \beta = 0.1$ 倍，而收敛速度大致相当。

<!--en:d73ceef7-->
我们在 Fashion-MNIST 上对比 $\beta = 0$ 与 $\beta = 0.9$ 来验证两种区间：(1) 全批量 softmax 回归（$b = 60{,}000$，精确梯度，因像素强度非负而病态）与 (2) 小批量（$b = 32$）的 `FashionCNN`（:numref:`subsec_fashioncnn`）。先将规范化后的 Fashion-MNIST 张量预加载到加速器上的内存加载器 `Batches` 中：

<!--en:62d3802f-->
接着定义零初始化的线性模型 `softmax_regression` 与按动量参数化的 SGD 构造器 `make_sgd(beta)`：

<!--en:e63032a0-->
现在对两个模型在 $\beta \in \{0.0, 0.9\}$ 下跨 `grids` 运行 `d2l.lr_sweep`，记录每种配置的最佳学习率、达到目标损失的步数以及最终损失：

<!--en:6f291a4e-->
两项预测均得到定量印证：

<!--en:a42eefb1-->
* 在全批量 **softmax 回归**上，加入动量 $\beta = 0.9$ 将最优学习率从 $\eta = 0.125$ 抬升至 $\eta = 0.4$（$\eta_{\text{eff}} = 4.0$，有效步长放大 $32\times$），将达到损失 $0.5$ 的步数缩减 $6\times$ 以上（$625 \to 100$ 步），并将最终损失从 $0.472$ 降至 $0.365$。

<!--en:25d3708d-->
* 在小批量 **`FashionCNN`**（$b = 32$）上，运行处于噪声受限区间：最优学习率从 $\beta = 0$ 时的 $\eta \approx 0.1$–$0.2$ 降至 $\beta = 0.9$ 时的 $\eta \approx 0.02$–$0.04$（缩小 $5$–$10$ 倍，使有效步长 $\eta_{\text{eff}}$ 保持在 $\beta = 0$ 对应值的两倍网格一格之内），两种配置达到损失 $0.3$ 的步数与 $0.26$–$0.30$ 的最终损失均落在 :numref:`sec_test_models` 的单种子起伏范围内。

<!--en:b493bcd5-->
## Nesterov 动量

<!--en:768cf354-->
在欠阻尼运行（$\eta = 0.3, \beta = 0.8$）中，重球动量之所以越过极小值，是因为它在当前位置 $\mathbf{x}_t$ 而非速度即将把迭代点带往的位置计算梯度。:citet:`Nesterov.1983` 提出在**前瞻点** $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 处求梯度（:numref:`fig_opt_nesterov_lookahead`）：

<!--en:65de7c87-->
![从相同迭代点与速度出发的重球动量与 Nesterov 动量单步对比。重球动量在 $\mathbf{x}_t$ 处求梯度而越冲；Nesterov 动量在前瞻点 $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 处求梯度，立即施加恢复校正。](../img/mdl-opt-nesterov-lookahead.svg)

<!--en:814d3202-->
在前瞻点处求梯度引入了超前阻尼，抑制陡峭方向的振荡。其理论保证也比重球动量更广泛：取常数 $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ 时，Nesterov 动量在所有光滑强凸函数上（而不仅是二次函数上）都达到 $\sqrt{\kappa}$ 速率；取递增调度 $\beta_t = (t-1)/(t+2)$ 时，则在一般光滑凸目标上达到最优的 $O(1/t^2)$ 收敛速率 :cite:`Nesterov.2018`（:numref:`subsec_mdl-momentum-acceleration`）。此处我们使用常数 $\beta$：

<!--en:db0ef59f-->
实践中，$\beta = 0.9$ 在绝大多数架构上都是稳健默认值，学习率按有效步长 $\eta_{\text{eff}} = \eta/(1-\beta)$ 调优。然而，动量法仍对所有坐标施加单一标量步长。当跨层梯度尺度相差数个数量级时（如 Transformer 中），我们需要逐坐标自适应缩放（:numref:`sec_adam`）。

<!--en:30ac03ff-->
## 小结

<!--en:c05f895f-->
重球动量沿记忆视界为 $1/(1-\beta)$ 的指数衰减速度 $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t$ 更新参数，将持久梯度方向放大至有效步长 $\eta_{\text{eff}} = \eta/(1-\beta)$，同时将交替变号方向阻尼至 $\eta/(1+\beta)$，并将稳定性上限放宽至 $\eta\lambda < 2(1+\beta)$。在条件数为 $\kappa$ 的二次碗上，于 $(\eta^\star, \beta^\star)$ 处对两端极端特征值施加临界阻尼，可将迭代复杂度从 $O(\kappa)$ 降至 $O(\sqrt{\kappa})$。Nesterov 动量在前瞻点 $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 处计算梯度，提供超前阻尼以抑制欠阻尼振铃，并将加速推广至一般光滑凸函数。在小批量噪声下，动量法在匹配有效步长 $\eta_{\text{eff}} = \eta/(1-\beta)$ 时保持相同的稳态噪声球，因而在曲率受限区间带来大幅加速，而在噪声受限区间则需令 $\eta \propto 1 - \beta$。

<!--en:2294243a-->
## 练习

<!--en:7c83754d-->
1. [code] **动量与学习率网格**。在 `f_valley` 上跨 $\beta \in \{0, 0.25, 0.5, 0.8\}$ 与 $\eta \in \{0.1, 0.3, 0.6, 1.0\}$ 运行 `momentum_2d` 至多 $1{,}000$ 步。制表记录达到 $\|\mathbf{x}_t\| \le 10^{-3}$ 所需步数（或是否发散），并将每个 $\eta$ 下的实证最优值与 $\beta^\star$ :eqref:`eq_momentum-optimal` 及 $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ 对比。
   :exlabel:`ex_momentum-momentum-learning-rate-together`

<!--en:41e3027e-->
1. **速度的噪信比**。设 $\mathbf{g}_t = \mathbf{g} + \boldsymbol{\xi}_t$，每坐标噪声独立同分布、零均值且方差为 $\sigma^2$，证明 :eqref:`eq_momentum` 中的 $\mathbf{v}_t$ 具有稳态均值 $\mathbf{g}/(1-\beta)$ 与稳态方差 $\sigma^2/(1-\beta^2)$，从而将速度的噪信比降低 $\sqrt{(1-\beta)/(1+\beta)}$ 倍。
   :exlabel:`ex_momentum-velocity-noise`

<!--en:1e1a713e-->
1. **Nesterov 动量的等价形式与稳定性**。
    1. 用数学归纳法证明，库实现形式 $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{y}_t)$、$\mathbf{y}_{t+1} = \mathbf{y}_t - \eta(\nabla f(\mathbf{y}_t) + \beta\mathbf{v}_t)$ 与取 $\mathbf{y}_t = \mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 时的 :eqref:`eq_nesterov` 产生完全相同的速度序列。
       :exlabel:`ex_momentum-two-forms-nesterov-momentum`
    1. 由 :eqref:`eq_momentum-recurrence` 证明：对 $0 \le \beta < 1$，$z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ 的两根严格位于单位圆内当且仅当 $0 < \eta\lambda < 2(1+\beta)$。
       :exlabel:`ex_momentum-stability`

<!--en:9dc3878e-->
1. **指数平均动量形式**。比较 :eqref:`eq_momentum` 与 Adam（:numref:`sec_adam`）采用的规范化 EMA 形式 $\mathbf{m}_t = \beta\mathbf{m}_{t-1} + (1-\beta)\mathbf{g}_t$、$\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha\mathbf{m}_t$。证明 $\mathbf{m}_t = (1-\beta)\mathbf{v}_t$，因此当 $\alpha = \eta/(1-\beta) = \eta_{\text{eff}}$ 时两条轨迹完全重合。
   :exlabel:`ex_momentum-averaged-form`

<!--en:7487ec2a-->
1. [code] **不同批量大小下小批量噪声中的动量法**。●
    1. 在含噪梯度 $g_t = \lambda x_t + \xi_t$ 的 $f(x) = \frac{\lambda}{2}x^2$ 上，对 $\alpha\lambda \in \{0.05, 0.2\}$ 对比步长为 $\alpha$ 的朴素 SGD 与 $\eta = (1-\beta)\alpha$ 的动量法（$\beta = 0.9$）的稳态迭代方差。
    1. 在批量大小 $b \in \{32, 500, 6000\}$、$\beta \in \{0, 0.9\}$ 且匹配有效步长 $\eta/(1-\beta) = 0.2$ 下训练 `d2l.FashionCNN` 共 $1{,}000$ 步；随后在 $b = 6000$ 处扫描 $\eta$，验证一旦批量大到进入曲率受限区间，动量法便会显著加速训练。
   :exlabel:`ex_momentum-momentum-under-minibatch-noise`

<!--en:e6b11b68-->
[讨论](https://d2l.discourse.group/t/1070)

<!--en:3183d2d1-->
[讨论](https://d2l.discourse.group/t/1071)

<!--en:93649e9b-->
动量法与 Nesterov 加速梯度<br>**速度递推 · 有效步长 · 记忆时间尺度 · 临界阻尼与 √κ 加速 · Nesterov 前瞻**

<!--en:67a6068e-->
::: {.slide title="为何无记忆梯度下降在山谷上步履维艰"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:f8aa5735-->
- **无记忆 $O(\kappa)$ 瓶颈**：在 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$（$\kappa = 20$）上，朴素 GD 达 $1\%$ 误差需 $47$ 步（达 $10^{-6}$ 需 $139$ 步），因为它忽视了梯度在时间上的对齐规律：
  - **沿平坦谷底（$x_1$）**：梯度**持续指向同一方向**。
  - **跨陡峭谷壁（$x_2$）**：梯度每步**交替翻转符号**。

<!--en:f6ba3323-->
- **Polyak 重球思想（1964）**：累积指数衰减的速度和，令谷底梯度彼此加强、谷壁振荡相互抵消。

<!--en:cbe9da60-->
::: {.slide title="重球动量：速度递推"}

<!--en:90578f94-->
[更新方程]{.kicker}

<!--en:6eb13c6c-->
- **速度更新（$\beta \in [0, 1)$，$\mathbf{v}_0 = \mathbf{0}$）**：
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \mathbf{g}_t, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\mathbf{v}_t$$

<!--en:e57229d9-->
- **展开的几何历史**：
  $$\mathbf{v}_t = \sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$$

<!--en:6b6f9187-->
- **物理类比**：一颗在记忆窗口 $\tau = \frac{1}{1-\beta}$ 内具惯性 $\beta$ 与粘滞摩擦 $1 - \beta$ 的重球滚落 $f(\mathbf{x})$。

<!--en:c0c59793-->
::: {.slide title="动量法稳定原本发散的学习率（η = 0.6）"}

<!--en:06892055-->
[山谷轨迹]{.kicker}

<!--en:2751cbb9-->
- 在 $\eta = 0.6 > 2/\lambda_2 = 0.5$ 处，朴素梯度下降沿陡壁剧烈发散，因为 $x_2$ 每步乘以 $1 - 4(0.6) = -1.4$（$1.4^{20} \approx 837$）。

<!--en:c4df96af-->
- 在*完全相同*的 $\eta = 0.6$ 下加入重球动量 **$\beta = 0.5$**，即可阻尼横向谷壁振荡，仅 **$20$ 步**就将两坐标带入原点 $1\%$ 以内。

<!--en:28f1efb2-->
- **表面悖论**：累加历史梯度增大了沿谷底的总步长——它怎能同时*稳定*陡壁？

<!--en:7f9bd9ad-->
::: {.slide title="持久放大对比交替抵消"}

<!--en:40756f41-->
[有效步长]{.kicker}

<!--en:3e80f0a4-->
- **持久谷底模态（$\mathbf{g}_{t-k} \approx \mathbf{g}$）**：几何级数 $\sum_{k \ge 0}\beta^k = \frac{1}{1-\beta}$ 给出有效步长 **$\eta_{\text{eff}} = \frac{\eta}{1-\beta}$**（$\eta=0.6, \beta=0.5$ 时为 $1.2$）。

<!--en:69850254-->
- **交替谷壁模态（$\mathbf{g}_{t-k} \approx (-1)^k\mathbf{g}$）**：交错级数 $\sum_{k \ge 0}(-\beta)^k = \frac{1}{1+\beta}$ 将步长阻尼至 **$\eta_{\text{alt}} = \frac{\eta}{1+\beta}$**（$0.4 < 0.5$，稳定）。

<!--en:fe9c9156-->
- **拓宽的稳定性上限**：$\eta\lambda_{\max} < 2(1+\beta)$，解锁比朴素 GD 大 $\frac{1+\beta}{1-\beta}$ 倍的谷底步长。

<!--en:5edae217-->
::: {.slide title="动量法如何拓宽稳定性上限"}

<!--en:d67b5088-->
[稳定性与最大加速]{.kicker}

<!--en:b5beaac6-->
由于变号模态 $x_t \propto (-1)^t$ 承受的是阻尼步长 $\frac{\eta}{1+\beta}$，稳定性阈值 $\frac{\eta}{1+\beta}\lambda < 2$ 放宽了 $1 + \beta$ 倍：

<!--en:e9fabbcd-->
| 优化器 | 变号模态步长 | 曲率 $\lambda$ 的稳定性上限 | 山谷上限（$\lambda_{\max} = 4$） | 最大稳定谷底步长 $\eta_{\text{eff}}$ |

<!--en:5e33461b-->
| **朴素梯度下降（$\beta = 0$）** | $\eta$ | $\eta\lambda < 2$ | $\eta < 0.50$ | $0.50$ |

<!--en:a3595806-->
| **重球动量（$\beta$）** | $\frac{\eta}{1 + \beta}$ | **$\eta\lambda < 2(1 + \beta)$** | $\eta < 0.75$（$\beta = 0.5$） | **$\frac{2(1+\beta)}{(1-\beta)\lambda_{\max}} = 1.50$**（$\beta = 0.5$） |

<!--en:38ec5240-->
- 在 $\beta = 0.5$ 时，动量法沿谷底可迈出比朴素梯度下降最大稳定步长大 $\frac{1+\beta}{1-\beta} = 3\times$ 的有效步长。

<!--en:eb90c4db-->
::: {.slide title="β 的记忆时间尺度与半衰期"}

<!--en:69562191-->
[指数视界]{.kicker}

<!--en:63e6d8af-->
- 由于几何权重 $1, \beta, \beta^2, \ldots$ 之和为 $\frac{1}{1-\beta}$，速度在特征**记忆窗口**上平均梯度：
  $$\tau = \frac{1}{1 - \beta} \text{ steps}$$

<!--en:a0ba2b60-->
- **半衰期**：某步梯度的权重 $\beta^k$ 经 $k_{1/2} = \frac{\ln 0.5}{\ln\beta} \approx 0.693\,\tau$ 步降至 $0.5$，前 $\tau$ 步始终占据总权重的 $1 - \beta^{1/(1-\beta)} \approx 1 - e^{-1} \approx 63\text{--}75\%$。

<!--en:1aa8dffe-->
- 将 $\beta$ 从 $0.9 \to 0.99$ 会把 $\tau$ 与 $\eta_{\text{eff}}$ 同时放大**十倍**（$10 \to 100$ 步）。

<!--en:02b8cece-->
::: {.slide title="小批量噪声下的动量法：噪声下限不变"}

<!--en:9ba355d1-->
[与随机噪声的相互作用]{.kicker}

<!--en:600f704d-->
- **单次噪声冲击 $\boldsymbol{\xi}_t$ 的积分冲量**：以权重 $\beta^k$ 持续留在 $\mathbf{v}_{t+k}$ 中，贡献的总累积位移为：
  $$-\eta\,(1 + \beta + \beta^2 + \cdots)\,\boldsymbol{\xi}_t = -\frac{\eta}{1 - \beta}\,\boldsymbol{\xi}_t = -\eta_{\text{eff}}\,\boldsymbol{\xi}_t$$

<!--en:bd79a7bc-->
- **匹配 $\eta_{\text{eff}}$ 时并无免费的噪声球缩减**：动量法将每次噪声冲击摊到 $\tau = \frac{1}{1-\beta}$ 步中，最终落入与步长为 $\eta_{\text{eff}}$ 的朴素 SGD 相同的稳态方差。

<!--en:4b82e2b8-->
- **调参法则**：在噪声受限运行中开启 $\beta = 0.9$ 时，按 $1 - \beta = 0.1$ 等比例调低 $\eta$。

<!--en:f346caa3-->
::: {.slide title="最优二次加速：从 O(κ) 到 O(√κ)"}

<!--en:b8b673ae-->
[Polyak 加速律]{.kicker}

<!--en:e23f921f-->
- **Polyak 最优调参（1964）**：
  $$\eta^\star = \frac{4}{\left(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\right)^2}, \qquad \beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^2$$

<!--en:f4d030ad-->
- **步数从 $O(\kappa)$ 降至 $O(\sqrt{\kappa})$**：收缩因子从 $\frac{\kappa-1}{\kappa+1} \approx 1 - \frac{2}{\kappa}$（朴素 GD）改进为 **$\sqrt{\beta^\star} = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1} \approx 1 - \frac{2}{\sqrt{\kappa}}$**（$\kappa = 1{,}400$ 时步数少 $37\times$）。

<!--en:6a7365e2-->
- **为何是 $\sqrt{\beta}$**？对 $\beta \ge \beta_{\text{c}}(\lambda) = (1-\sqrt{\eta\lambda})^2$，特征根 $z_1, z_2$ 共轭且 $z_1 z_2 = \beta \implies |z| = \sqrt{\beta}$。

<!--en:235f7ca8-->
::: {.slide title="二阶递推与 √β 复根定律"}

<!--en:8a09bacf-->
[为何收缩等于 √β]{.kicker}

<!--en:b5780800-->
为何*所有*中间特征模态都以完全相同的速率 $\sqrt{\beta^\star}$ 收缩，与各自曲率 $\lambda$ 无关？

<!--en:72a44218-->
- 沿曲率 $\lambda$ 的特征向量（$g_t = \lambda x_t$），将 $\eta v_{t-1} = x_{t-1} - x_t$ 代入 $x_{t+1} = x_t - \eta(\beta v_{t-1} + \lambda x_t)$ 得二阶线性递推：
  $$x_{t+1} - (1 + \beta - \eta\lambda)\,x_t + \beta\,x_{t-1} = 0$$

<!--en:ca33077d-->
- **特征多项式**：试解 $x_t = z^t$ 得 $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$，两根满足韦达乘积公式 **$z_1 z_2 = \beta$**。

<!--en:28a82da9-->
- **共轭复根区间**：只要判别式 $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta \le 0$（对所有 $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ 成立），两根 $z_1, z_2 = z_1^*$ 为模长相同的共轭复根：
  $$|z_1| = |z_2| = \sqrt{z_1 z_2} = \sqrt{\beta}$$

<!--en:e212d813-->
::: {.slide title="过阻尼、临界阻尼与欠阻尼模态"}

<!--en:688a5219-->
[临界阻尼几何]{.kicker}

<!--en:17ef1ef4-->
- **曲率 $\lambda$ 模态的三种阻尼区间**：
  - **过阻尼（$\beta < \beta_{\text{c}}$）**：两个不同实根；较大根无振荡却缓慢蠕向零。
  - **临界阻尼（$\beta = \beta_{\text{c}} = (1 - \sqrt{\eta\lambda})^2$）**：两根重合于 $z_1 = z_2 = \sqrt{\beta_{\text{c}}}$，给出该模态最快收缩。
  - **欠阻尼（$\beta > \beta_{\text{c}}$）**：复根以包络速率 $\sqrt{\beta}$ 振荡衰减。

<!--en:b6822252-->
- **Polyak 最优调参 $(\eta^\star, \beta^\star)$**令 $\lambda_{\min}$ 与 $\lambda_{\max}$ 的临界阈值相等：$(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$。

<!--en:6cf99f82-->
::: {.slide title="κ = 20 山谷上的定量验证"}

<!--en:adf60e20-->
[40 步对比 139 步]{.kicker}

<!--en:64d83061-->
- 在我们的山谷（$\lambda_1 = 0.2, \lambda_2 = 4.0, \kappa = 20$）上：
  - 最优调参给出 $\eta^\star \approx 0.668$ 与 $\beta^\star \approx 0.403$。
  - 单步收缩因子从 $0.905$（朴素 GD）降至 $\sqrt{\beta^\star} \approx 0.635$。
  - 达到 $10^{-6}$ 相对误差所需步数减少 **$3.5\times$**，从 **$139$ 步降至 $40$ 步**。

<!--en:72f9cc3a-->
::: {.slide title="β 超过临界阻尼时的欠阻尼振铃"}

<!--en:6c368af7-->
[越冲风险]{.kicker}

<!--en:287e88b7-->
- 若在 $\eta = 0.3$ 下取 $\beta = 0.8$——远高于两个坐标的临界阻尼阈值（$\beta_{\text{c}}(\lambda_1) = 0.57, \beta_{\text{c}}(\lambda_2) = 0.01$）——会发生什么？

<!--en:aec81681-->
- 两个坐标都深陷欠阻尼复根区间，模长 $\sqrt{0.8} \approx 0.894$（仅略快于朴素 GD 的 $0.905$）。

<!--en:09ac7d43-->
- 由于速度记住了 $\tau = \frac{1}{1-0.8} = 5$ 步的下坡推力，迭代点越过原点并沿两轴往复振铃。

<!--en:8ff6b868-->
::: {.slide title="真实数据上的两种区间：曲率对比噪声"}

<!--en:eb9c79b3-->
[Fashion-MNIST 实证检验]{.kicker}

<!--en:5c602bb3-->
我们的理论预测，在 Fashion-MNIST 上对比 $\beta = 0$ 与 $\beta = 0.9$ 会出现截然相反的两种结果：

<!--en:7e278928-->
- **1. 曲率受限（全批量 softmax 回归，$b = 60{,}000$）**：精确梯度、病态像素协方差。加入 $\beta = 0.9$ 将最优有效步长放大 $32\times$（$\eta_{\text{eff}}: 0.125 \to 4.0$），达到损失 $0.5$ 的步数缩减 **$6.25\times$**（$625 \to 100$ 步）。

<!--en:19986031-->
- **2. 噪声受限（`FashionCNN`，小批量 $b = 32$）**：最优 $\eta$ 下降 $\sim 10\times$（$0.2 \to 0.02$）以维持 $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$，最终步数与损失均大致相当。

<!--en:ead647db-->
::: {.slide title="Nesterov 加速梯度：前瞻校正"}

<!--en:f3f0260d-->
[超前阻尼]{.kicker}

<!--en:8081036d-->
- 为何欠阻尼重球动量会越冲？因为它在当前位置求 $\nabla f(\mathbf{x}_t)$，而非在动量步 $-\eta\beta\mathbf{v}_{t-1}$ 即将抵达的位置。

<!--en:8ada0986-->
- **Nesterov 动量**（1983）在**前瞻点** $\tilde{\mathbf{x}}_t = \mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1}$ 处求梯度：
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1})$$

<!--en:3036a06c-->
- 前瞻曲率评估在越冲发生*之前*为速度刹车，配合调度 $\beta_t = (t-1)/(t+2)$ 在一般光滑凸函数上达到最优 $O(1/t^2)$ 速率。

<!--en:3af6bc90-->
::: {.slide title="Nesterov 前瞻抑制欠阻尼振铃"}

<!--en:3f8bb317-->
[重球动量对比 Nesterov]{.kicker}

<!--en:d454abae-->
- 在山谷上以完全相同的欠阻尼超参数（$\eta = 0.3, \beta = 0.8$）运行 Nesterov 动量，超前阻尼立竿见影：
  - 沿 $x_2$ 的陡壁振荡在 $20$ 步内衰减至 $|x_2| < 10^{-4}$（重球动量仍为 $-0.25$）。
  - 沿 $x_1$ 的纵向越冲缩减近半。

<!--en:48251e3d-->
- 实践中，$\beta = 0.9$（重球或 Nesterov 前瞻）是标准默认配置，通过 $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$ 调优。

<!--en:60ba1718-->
::: {.slide title="概念自测：有效步长、时间尺度与 √κ"}

<!--en:929b7671-->
[概念自测]{.kicker}

<!--en:5cce3512-->
为以下各动量场景求出定量答案：

<!--en:44281f24-->
1. **改变 $\beta$ 时调整 $\eta$**：某小批量 SGD 运行在 $\eta = 0.02$、$\beta = 0.9$ 下训练良好。若将动量提高至 $\beta = 0.98$，取多大的学习率 $\eta$ 才能维持相同的有效步长 $\eta_{\text{eff}}$ 与稳态噪声球？记忆窗口 $\tau$ 又如何变化？

<!--en:0e4a1be0-->
2. **$\sqrt{\kappa}$ 加速**：对于条件数 $\kappa = 10{,}000$ 的二次型，最优动量 $\beta^\star$ 是多少？与最优朴素梯度下降相比，最优动量将误差缩小 $10^{-2}$ 所需步数减少了多少倍？

<!--en:9b831269-->
3. **批量大小转折**：为何加入 $\beta = 0.9$ 将全批量 softmax 回归（$b = 60{,}000$）的步数缩减了 $6\times$，在 $b = 32$ 的 `FashionCNN` 上却没有？

<!--en:a5a47016-->
::: {.slide title="概念自测：有效步长、时间尺度与 √κ（答案）"}

<!--en:929b7671-2-->
[概念自测]{.kicker}

<!--en:557b98b6-->
**答案**：

<!--en:50b29342-->
1. $\beta = 0.9$ 时 $\eta_{\text{eff}} = \frac{0.02}{1 - 0.9} = 0.2$、$\tau = 10$ 步。在 $\beta = 0.98$（$1 - \beta = 0.02$）下维持 $\eta_{\text{eff}} = 0.2$ 需要 **$\eta = 0.2 \times 0.02 = 0.004$**（缩小 $5\times$），而记忆窗口扩大 **$5\times$，从 $10 \to 50$ 步**。

<!--en:b4b6c3b9-->
2. 因 $\sqrt{\kappa} = 100$，**$\beta^\star = (99/101)^2 \approx 0.9608$**，将所需步数缩减 **$\frac{\kappa}{\sqrt{\kappa}} = \sqrt{\kappa} = 100\times$**（$\approx 230$ 步对比 $23{,}000$ 步）。

<!--en:0dedd414-->
3. $b = 32$ 时训练处于**噪声受限区间**（$b \ll b_{\text{crit}}$），$\eta_{\text{eff}}$ 被噪声球封顶；全批量（$b = 60{,}000$）下梯度噪声为零，训练处于**曲率受限区间**，从而释放出动量法 $32\times$ 更大的 $\eta_{\text{eff}}$。

<!--en:5126529b-->
::: {.slide title="小结：重球动量与 Nesterov 动量"}

<!--en:c5a222f8-->
[本节要点]{.kicker}

<!--en:0382e49d-->
| 概念 / 法则 | 数学表达 | 核心性质 | 实践指南 |

<!--en:90440225-->
| **重球速度** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t,\; \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\mathbf{v}_t$ | 展开为 $\sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$ | 默认 $\beta = 0.9$；每参数多占 1 个状态缓冲区 |

<!--en:71cf2ec9-->
| **有效步长与窗口** | $\eta_{\text{eff}} = \frac{\eta}{1-\beta},\quad \tau = \frac{1}{1-\beta}$ | 将交替步阻尼至 $\frac{\eta}{1+\beta}$；上限 $\eta\lambda < 2(1+\beta)$ | 噪声下改变 $\beta$ 时按 $\eta \propto (1-\beta)$ 缩放 |

<!--en:ce449060-->
| **临界阻尼与 $\sqrt{\kappa}$** | $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2,\; \rho^\star = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$ | $\beta \ge \beta_{\text{c}}$ 时复根模长为 $|z| = \sqrt{\beta}$ | 将曲率受限步数复杂度从 $O(\kappa)$ 降至 $O(\sqrt{\kappa})$ |

<!--en:fc134325-->
| **Nesterov 前瞻** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1})$ | 在预测位置 $\tilde{\mathbf{x}}_t$ 处评估曲率 | 抑制欠阻尼振铃；构成 Muon（§{sec_muon}）的基础 |
