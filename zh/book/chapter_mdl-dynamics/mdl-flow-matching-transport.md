<!--en:472a0b2c-->
# 流匹配与最优传输

<!--en:45ee1652-->
上一节的采样器每一步都要调用一次分数——反向链要调用一千次，确定性跨步也要几十次。之所以需要这么多步，是因为从噪声到数据的路径是弯曲的，求解器只能一小段一小段地沿着弯曲路径前行。没有人刻意设计过这些路径，它们只是随加噪过程附带产生的。我们能否自己挑选从噪声到数据的路径，而且挑出一条能让求解器迈大步的路径？

<!--en:d3cf585e-->
设想位于 $-2$ 和 $+2$ 的两个数据点，以及一团必须终结于这两点的高斯噪声。如果每个粒子都以恒定速度沿直线奔向各自的目标点，步长为一的单步欧拉法就能把它精确送到终点。但速度场是位置与时间的单值函数：奔向不同终点的粒子会途经同一个位置，而该处的速度场只能指向一个方向。

<!--en:666805ff-->
流匹配（flow matching）:cite:`Lipman.Chen.BenHamu.ea.2022` 与矫正流（rectified flow）:cite:`Liu.Gong.Liu.2022` 正是主动做出选择的方法：它们先规定好路径，只学习沿该路径搬运概率质量的速度场。究竟哪条路径代价最低是一个古老得多的问题——*最优传输*（optimal transport）。Gaspard Monge 早在 1781 年就提出了将一堆土搬进一个坑的最省力方案，而在平方距离代价下，最省力的运动恰恰就是我们刚才梦寐以求的那种：每个粒子以恒定速度沿直线行进 :cite:`McCann.1997,Benamou.Brenier.2000`。

<!--en:dbeef422-->
一次回归就能训练出由简单片段拼装而成的任意路径的速度场，因为该速度场是对粒子的平均，而最小二乘法天生擅长学习平均（:numref:`sec_mdl-flow-matching`）。笔直的片段拼起来仍会得到弯曲的流；重新配对噪声与数据可以把它拉直（:numref:`sec_mdl-rectified-flow`），而最优传输则指明了这种重新配对的终极目标（:numref:`sec_mdl-ot-connection`）。有两个部分可以留到第二遍阅读：:numref:`sec_mdl-score-velocity-dictionary` 中紧随高斯路径定义之后的分数–噪声–速度转换词典，以及 :numref:`sec_mdl-sampling-learned-dynamics` 中的求解器对比。

<!--en:bbd7cd40-->
::: {.callout-important title="统一时钟"}

<!--en:ea79e332-->
时间方向与上一节保持一致：从 $t = 0$ 处的数据走向如今置于 $t = 1$ 处的噪声。这对分数与速度一视同仁：训练沿时间正向对数据加噪，而所有采样器均从 $t = 1$ 反向积分至 $t = 0$。

<!--en:6040110b-->
本节引用的流匹配论文及其代码采用相反的时间方向——从 $0$ 处的噪声走向 $1$ 处的数据（:numref:`fig_mdl-dyn-time-conventions`）。要把公式与那些论文对照，只需将它们的 $t$ 替换为 $1 - t$，把它们的噪声 $\mathbf{x}_0$ 读作我们的 $\boldsymbol{\epsilon}$、把它们的数据 $\mathbf{x}_1$ 读作我们的 $\mathbf{x}_0$，并将每个速度场取反号。

<!--en:dda09edd-->
![本书统一时钟与原论文时钟。本书（上）将数据放在 $t = 0$、噪声放在 $t = 1$，沿时间正向加噪，并通过从 $1$ 到 $0$ 积分分数或速度来采样。流匹配原论文（下）将噪声放在 $0$、数据放在 $1$，沿正向采样。两端密度完全相同；替换 $t \mapsto 1 - t$ 即可在两种时钟间互换，并将每个速度反号。](../img/mdl-dyn-time-conventions.svg)

<!--en:8ded8d2d-->
数据记为 $\mathbf{x}_0 \sim p_0$，$p_t$ 是从 $p_0$ 到噪声 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 的密度路径。噪声端的样本有两个记号：当它特指高斯噪声时沿用上一节的 $\boldsymbol{\epsilon}$，而在适用于任意两端分布的配对陈述中记为 $\mathbf{x}_1$。

<!--en:88d3a2a1-->
## 流匹配

<!--en:151e5647-->
### 概率路径与速度场

<!--en:3446f349-->
扩散模型的路径来自加噪过程，随后必须学习分数才能倒放该过程。在这里，路径由我们自己挑选。**概率路径**（probability path）是一族密度 $(p_t)_{t \in [0, 1]}$，其中 $p_0$ 为数据、$p_1$ 为噪声。若速度场 $\mathbf{u}_t$ 与之共同满足 :numref:`sec_mdl-continuity-equation` 中的连续性方程（即被速度场推动的密度按质量净流入速率变化），则称它*实现*（realize）该路径：

<!--en:3c8c5ff5-->
于是对利普希茨速度场，从 $t = 1$ 的 $p_1$ 样本出发将 $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x})$ 反向积分至 $t = 0$，便在每个时刻给出 $p_t$ 的样本，并在 $t = 0$ 给出数据样本。注意方向：速度场指向加噪方向（从数据指向噪声），采样器则逆着它前进。若神经网络 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 逼近 $\mathbf{u}_t$，生成就只是从噪声出发的一次 ODE 求解。这样的模型本质上就是沿时间反向运行的连续归一化流（:numref:`sec_mdl-continuous-normalizing-flows`）：它从 $t = 1$ 到 $t = 0$ 的流映射就是生成器。而流匹配训练它时连一次 ODE 都不需要解。最自然的目标是**流匹配损失**（flow-matching loss）：

<!--en:0aaf1a93-->
它是在时间和点云上取平均的网络输出与真实速度之间的均方误差。按字面形式它无法直接使用，因为它回归的是一个我们无法求值的场：$\mathbf{u}_t$ 依赖于整个数据分布。

<!--en:2b033149-->
因此我们用可以手写出来的简单片段拼装出整条路径。设抽自分布 $q$ 的条件变量 $\mathbf{z}$ 是一个数据点，或者一对噪声点与数据点。对每个 $\mathbf{z}$，挑选一个移动的小概率团 $p_t(\mathbf{x} \mid \mathbf{z})$，它在 $t = 0$ 时落在数据点上、在 $t = 1$ 时终结于噪声（若 $\mathbf{z}$ 是数据点则铺满整个噪声分布，若 $\mathbf{z}$ 是样本对则落在其配对噪声点上）。每个小概率团都配有闭式已知的速度 $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$。整条路径就是这些小概率团的混合 $p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z}$，我们记 $\mathbf{x}_t$ 为其中的一个粒子：先从 $q$ 抽 $\mathbf{z}$，再从时刻 $t$ 对应的小概率团抽一点。究竟是哪个速度场在推动这一混合？本节的一切都建立在它的答案之上。

<!--en:6a93b6e6-->
**命题（边缘速度是后验均值）**。*假设对每个 $\mathbf{z}$，密度 $p_t(\cdot \mid \mathbf{z})$ 恒正且对 $(\mathbf{x}, t)$ 连续可微，与连续可微速度一起满足连续性方程 $\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla \cdot \left( p_t(\mathbf{x} \mid \mathbf{z})\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \right)$，且下文积分允许在积分号下求导。在 $\{p_t > 0\}$ 上定义* **边缘速度**（marginal velocity）

<!--en:61b78b70-->
*则 $(p_t, \mathbf{u}_t)$ 满足连续性方程。*

<!--en:8201c7b6-->
点云在 $\mathbf{x}$ 处的速度，等于所有可能把粒子送到 $\mathbf{x}$ 的小概率团速度的加权平均，权重即各自送达该点的后验概率。

<!--en:dd59372e-->
**证明**。在积分号下对混合密度求导，代入条件连续性方程，并将散度提到积分号外：

<!--en:3d01c677-->
最后一步分子分母同乘 $p_t(\mathbf{x})$ 并认出 :eqref:`eq_mdl-marginal-velocity`。$\blacksquare$

<!--en:56b07787-->
在只有一个小概率团经过的地方，边缘速度就是那个小概率团的速度；在多个小概率团交汇的地方，它变成它们的平均——正是这种平均使流发生了弯曲。

<!--en:f1bbddbd-->
### 条件流匹配定理

<!--en:2e0b99fc-->
:eqref:`eq_mdl-fm-loss` 的目标正是每个样本都能算出的量之后验均值 :eqref:`eq_mdl-marginal-velocity`。由回归引理（:numref:`sec_mdl-denoising-score-matching`），针对逐样本目标做最小二乘拟合的正是其条件均值。因此我们可以直接回归逐样本速度，这就是**条件流匹配**（conditional flow matching，CFM）损失：

<!--en:63905023-->
它只需要 $(t, \mathbf{z}, \mathbf{x})$ 的抽样以及闭式条件速度。

<!--en:49e2a7bf-->
**定理（CFM 训练边缘向量场）**。*设 $\mathbf{u}_t$ 为边缘速度 :eqref:`eq_mdl-marginal-velocity`，并假设 $\mathbb{E}\|\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\|^2 < \infty$。则*

<!--en:7d3f7fea-->
*其中 $C$ 与 $\boldsymbol{\theta}$ 无关。特别地，两个目标具有完全相同的梯度与极小值点* :cite:`Lipman.Chen.BenHamu.ea.2022,Tong.Fatras.Malkin.ea.2023`。

<!--en:9d114d28-->
**证明**。对 $X = (\mathbf{x}, t)$（其中 $\mathbf{x} \sim p_t(\cdot \mid \mathbf{z})$）与 $Y = \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$（由假设平方可积）应用回归引理。$X$ 的分布律即 $t \sim \mathcal{U}[0,1]$ 且 $\mathbf{x} \sim p_t$，而由定义 :eqref:`eq_mdl-marginal-velocity`，给定 $X$ 时 $Y$ 的条件均值正是边缘速度。引理将 $\mathcal{L}_{\mathrm{CFM}}$ 拆分为 $\mathbb{E}\| \mathbf{u}_{\boldsymbol{\theta}}(X) - \mathbf{u}_t(\mathbf{x}) \|^2 = \mathcal{L}_{\mathrm{FM}}$ 与不含 $\boldsymbol{\theta}$ 的 $C = \mathbb{E}\| Y - \mathbf{u}_t(\mathbf{x}) \|^2$。$\blacksquare$

<!--en:b944b624-->
因为回归引理挑起了大梁，证明只需一行，且定理除目标平方可积外对路径没有任何额外要求。它本身只说明回归拥有正确的极小值点；而这个极小值点从 $t = 1$ 积分到 $t = 0$ 确实能把 $p_1$ 送到 $p_0$，则由前一条命题保证。常数 $C$ 是目标的条件方差，度量途经同一点的不同样本速度彼此分歧的程度，因此完美向量场的 CFM 损失等于 $C$ 而非零。我们称 $C$ 为损失的*下界*（floor）。去噪分数匹配具有完全相同的结构：逐样本量是加噪核的分数，其后验均值则是边缘分数。

<!--en:ab65d449-->
这个损失中既没有求解器，训练时也无需积分任何轨迹。:numref:`sec_mdl-neural-odes` 中穿过十步欧拉法训练的模型用十步能击中目标、步长加密反而脱靶，因为它拟合的只是十步程序。而这里的回归拟合的是向量场本身，步数可以留到训练之后再自由决定。

<!--en:fdbff87d-->
### 分数、噪声与速度

<!--en:e34501f4-->
边缘速度命题要求我们提供带有已知速度的小概率团，而迄今我们尚未点名。第一族现成就在手边：上一节的高斯路径正是这类概率路径，而且在它们上面，速度并非新对象。假设一个网络已经像扩散模型那样训练好来预测噪声，我们还需要再训练一次才能得到速度吗？不需要。分数、噪声、干净点与速度都是同一个后验均值的仿射函数，学会噪声的网络也就同时学会了其余三者。

<!--en:bfb0f5b5-->
以数据点为条件变量 $\mathbf{z} = \mathbf{x}_0$，取路径

<!--en:ab90d30d-->
其中系数 $(\alpha_t, \sigma_t)$ 光滑，满足 $(\alpha_0, \sigma_0) = (1, 0)$ 与 $(\alpha_1, \sigma_1) = (0, 1)$。围绕 $\alpha_t \mathbf{x}_0$ 的小概率团宽度为 $\sigma_t$：在 $t = 0$ 时它是数据点，在 $t = 1$ 时是噪声。这正是上一节的加噪核，只是把噪声端放在了 $t = 1$。

<!--en:0e8b071d-->
先看最小算例：一维高斯数据 $x_0 \sim \mathcal{N}(0, s_0^2)$，走余弦路径 $\alpha_t = \cos\frac{\pi t}{2}$、$\sigma_t = \sin\frac{\pi t}{2}$。边缘分布是 $\mathcal{N}(0, s_t^2)$（$s_t^2 = \alpha_t^2 s_0^2 + \sigma_t^2$），分数为 $-x/s_t^2$，速度为 $u_t(x) = (\dot{s}_t/s_t)\, x$：高斯点云只做拉伸或收缩（练习 :exref:`ex_mdl-flow-matching-transport-kinetic-energy`）。取 $s_0 = 2$，在 $t = \tfrac12$ 时有 $s_t^2 = 2.5$，位于 $x$ 的粒子速度为 $-0.94\, x$。速度场指向内部，因为加噪将这团点云从 $t = 0$ 的宽度 $2$ 收缩到了 $t = 1$ 的宽度 $1$；采样器逆着它走，把点云重新拉回宽度 $2$。当 $s_0 = 1$ 时，每个 $p_t$ 都是标准高斯，点云纹丝不动：$u \equiv 0$。

<!--en:794b3b72-->
**命题（分数–速度恒等式）**。*对高斯路径 :eqref:`eq_mdl-gaussian-path`，在任意满足 $\alpha_t, \sigma_t > 0$ 的时刻 $t$ 以及 $\{p_t > 0\}$ 上，边缘速度是边缘分数的仿射函数：*

<!--en:0c7fccc5-->
速度等于位置的倍数加上分数的倍数，且调度本身唯一决定了这两个倍数，数据只通过分数进入。分数前的括号等于 $\sigma_t^2\, \frac{d}{dt} \log(\sigma_t/\alpha_t)$，只要噪信比随时间增长（我们使用的每条路径都满足这一点），它就严格为正。因此该恒等式可以反解出分数，两个向量场互相唯一决定。

<!--en:280ae437-->
**证明**。我们证明两端都是同一个后验均值 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ 的仿射函数。对路径求导得条件速度 $\dot{\mathbf{x}}_t = \dot{\alpha}_t \mathbf{x}_0 + \dot{\sigma}_t \boldsymbol{\epsilon}$，且 $\boldsymbol{\epsilon} = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$。按 :eqref:`eq_mdl-marginal-velocity` 取后验均值：

<!--en:060c3062-->
边缘分数是各转移核分数的后验均值，即上一节的 Tweedie 公式。转移核 $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ 的分数为 $(\alpha_t \mathbf{x}_0 - \mathbf{x})/\sigma_t^2$，因此

<!--en:3e784aba-->
将这一 $\hat{\mathbf{x}}_0$ 代入速度并合并 $\mathbf{x}$ 与 $\nabla \log p_t$ 项，即得 :eqref:`eq_mdl-score-velocity`。$\blacksquare$

<!--en:a3a0f932-->
有两个特例值得单独写出。在保方差路径上，$\alpha_t^2 + \sigma_t^2 = 1$，因此 $\sigma_t \dot{\sigma}_t = -\alpha_t \dot{\alpha}_t$，分数的系数坍缩为 $\dot{\alpha}_t/\alpha_t$：$\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$。对上一节的保方差 SDE，有 $\alpha_t = \exp\big(-\tfrac12 \int_0^t \beta(s)\, ds\big)$，从而 $\dot{\alpha}_t/\alpha_t = -\tfrac12 \beta(t)$，速度化为 $-\tfrac12 \beta(t) \big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$。这正是 :numref:`sec_mdl-continuity-equation` 中取 $\mathbf{f} = -\tfrac12 \beta\, \mathbf{x}$、$g^2 = \beta$ 时的概率流速度 $\mathbf{f} - \tfrac12 g^2 \nabla \log p_t$。在这条路径上，流匹配速度与概率流 ODE 在同一时钟下是完全相同的向量场。高斯例子中的余弦路径也是保方差的，可以顺手核对：$\nabla \log p_t = -x/s_t^2$ 给出 $\frac{\dot\alpha_t}{\alpha_t}(1 - 1/s_t^2)\, x = \alpha_t \dot{\alpha}_t (s_0^2 - 1)\, x / s_t^2$，正是前面算出的拉伸率 $\dot{s}_t/s_t$。

<!--en:e8848e47-->
在本节余下部分采用的直线路径 $\alpha_t = 1 - t$、$\sigma_t = t$ 上，该恒等式写作 $\mathbf{u}_t(\mathbf{x}) = -\big(\mathbf{x} + t\, \nabla \log p_t(\mathbf{x})\big)/(1 - t)$。

<!--en:20278f14-->
实践中网络所训练的各种目标背后都是同一个后验均值（:numref:`tab_mdl-score-noise-velocity`）。

<!--en:12301ce5-->
:高斯路径上的网络预测目标。每一行给出网络预测的量、它估计的后验均值，以及从分数出发的换算公式。$\mathbf{v}$-预测之名沿用文献；在余弦路径上，其目标 $\alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ 恰好是速度目标的 $2/\pi$ 倍。

<!--en:ebe37e77-->
| 网络预测目标 | 后验均值 | 由分数 $\mathbf{s} = \nabla \log p_t$ 换算 |

<!--en:bfe51d11-->
| 分数 $\mathbf{s}_{\boldsymbol{\theta}}$ | $\nabla \log p_t(\mathbf{x})$ | $\mathbf{s}$ |

<!--en:e69a4837-->
| 噪声 $\hat{\boldsymbol{\epsilon}}$ | $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t = \mathbf{x}]$ | $-\sigma_t\, \mathbf{s}$ |

<!--en:d7f1b1bc-->
| 干净点 $\hat{\mathbf{x}}_0$ | $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $(\mathbf{x} + \sigma_t^2\, \mathbf{s})/\alpha_t$ |

<!--en:12bf8309-->
| 速度 $\mathbf{u}_{\boldsymbol{\theta}}$ | $\mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t = \mathbf{x}]$ | 恒等式（:eqref:`eq_mdl-score-velocity`） |

<!--en:eabd397e-->
| $\mathbf{v}$-预测 $\hat{\mathbf{v}}$ | $\mathbb{E}[\alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $-\tfrac{\sigma_t}{\alpha_t}\, \mathbf{x} - \sigma_t\, \tfrac{\alpha_t^2 + \sigma_t^2}{\alpha_t}\, \mathbf{s}$ |

<!--en:213e5aa6-->
每一行都是同一后验均值关于 $t$ 的仿射函数，因此按任一行训练出的网络都同时定义了所有其他行。哪一行最容易学则是另一个问题，取决于训练目标在路径两端的方差特性（练习 :exref:`ex_mdl-flow-matching-transport-target-conditioning`）。可见噪声预测器本身也是一个速度场：经 :numref:`tab_mdl-score-noise-velocity` 换算后，本节的采样器同样适用于它。

<!--en:5fa852f0-->
### 示例：一维两点分布

<!--en:ad7ffbae-->
在挑选路径之前，我们先完整算透一个例子。对开头提到的两点数据集，迄今为止的每个对象都有闭式解，而这一闭式解恰好暴露了 :numref:`sec_mdl-rectified-flow` 要修复的缺陷。数据以各 $\tfrac12$ 的概率取 $x_0 = \pm a$（$a = 2$），即本章贯穿混合分布去掉峰宽后的两个峰。噪声 $\epsilon \sim \mathcal{N}(0, 1)$ 独立于 $x_0$ 抽取。我们取 $\alpha_t = 1 - t$、$\sigma_t = t$ 的高斯路径，它用恒速直线连接每个数据点与其噪声点：$x_t = (1 - t)\, x_0 + t\, \epsilon$，速度为 $\dot{x}_t = \epsilon - x_0$。

<!--en:a7bf46bd-->
以数据点为条件变量 $\mathbf{z} = x_0$。给定 $x_0$，位置 $x_t$ 服从 $\mathcal{N}((1 - t)\, x_0, t^2)$，在 $t > 0$ 时密度恒正，因此边缘速度命题适用。消去 $\epsilon = (x - (1 - t)\, x_0)/t$，将速度写成当前位置的函数：$u_t(x \mid x_0) = (x - x_0)/t$。沿时间反向运行时，粒子以恰好能在 $t = 0$ 准时抵达的速度奔向它的数据点。

<!--en:45fa611d-->
要对这一速度取平均，需要 $x_0$ 在点 $x$ 处的后验分布。$x$ 处 $+a$ 对 $-a$ 的后验几率等于两个高斯密度之比。指数中的 $x^2$ 与 $(1 - t)^2 a^2$ 项消去，只剩交叉项，于是后验几率为 $\exp\big(2 (1 - t)\, a x / t^2\big)$，后验均值为 $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big((1 - t)\, a x / t^2\big)$。因此边缘速度为

<!--en:5107564b-->
沿时间反向运行时，位于 $x$ 的点云朝两个目标的加权平均前进（权重为从 $x$ 看各目标的可信度），速度正好保证准时到达。在 $(t, x) = (0.5, 0.5)$ 处速度为 $-2.86$，在 $(0.7, -1)$ 处为 $0.97$。从 :eqref:`eq_mdl-two-point-velocity` 可以直接读出三条性质，:numref:`fig_mdl-dyn-two-point-flow` 绘出了前两条。

<!--en:185924fb-->
* **在 $t = 1$ 处向量场为 $u_1(x) = x$**。噪声样本不携带关于目标的任何信息，因此后验均值就是数据均值 $0$。从 $t = 1$ 到 $t = 0$ 的单步欧拉法 $x \mapsto x - u_1(x)$ 把*每一个*样本都送到了 $0$。在独立配对下这对任意数据都成立：$\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$，因此精确场的单步欧拉必然落在数据均值上。

<!--en:c34cdaf6-->
* **原点先吸引、后排斥**。当 $t$ 减小时，采样器逆着 $u_t$ 运动，因此原点处的正斜率把粒子拉向原点，负斜率则把它们推开。该斜率为 $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$：在 $t = 0.9$ 时为 $+0.56$，在 $t^* = 2\sqrt{2} - 2 \approx 0.83$（即 $(1 - t)\, a^2 = t^2$ 的根）处为零，在 $t = 0.8$ 时为 $-0.31$，到 $t = 0.5$ 时骤降至 $-14$。靠近 $0$ 的粒子在 $t$ 降到 $t^*$ 之前一直漂向 $0$，直到较晚时刻才奔向各自的目标峰——可见该流做决策很晚。远离原点处 $\tanh$ 饱和，$u_t \approx (x \mp a)/t$，退化为条件速度本身。

<!--en:a517602b-->
* **损失下界主要积攒在噪声端**。目标 $\epsilon - x_0$ 的均方为 $a^2 + 1 = 5$。其中 $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2 \approx 2.0$ 是不可约下界（这里 $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$），其余 $3.0$ 是边缘速度的均方。几乎全部 $C$ 都来自 $t > 0.5$——那里两个小概率团重叠，位置无法透露粒子奔向哪个终点。在 $t = 0.4$ 以下位置已清晰表明归属，尽管条件速度 $(x - x_0)/t$ 无界增长，那里贡献的下界却只有约千分之一（练习 :exref:`ex_mdl-flow-matching-transport-late-decisions`）。

<!--en:36cab35f-->
![位于 $\pm 2$ 的两个数据点与独立配对的标准高斯噪声；采样从右侧 $t=1$ 的噪声走向左侧 $t=0$ 的数据。(a) 叠画在两个条件概率团一倍标准差带上的精确边缘流轨迹：在 $t$ 降至 $t^*=0.83$ 之前所有轨迹都向 $0$ 靠拢，而从 $0$ 附近出发的轨迹直到 $t\approx 0.6$ 以下才奔向目标峰。(b) 速度 $u_t(x)$ 在 $t=1$ 处等于 $x$，随着 $t$ 减小原点处斜率转为陡峭的负值，远离原点处趋近 $(x\mp 2)/t$。](../img/mdl-dyn-two-point-flow.svg)

<!--en:5ca1050f-->
下面的代码单元用有限差分在第二条性质的三个时刻核对原点斜率，随后检验第一条性质并考察增加步数的效果：它从整个噪声分布出发，用 $1$、$2$、$4$ 和 $8$ 步等距欧拉法将精确向量场从 $t = 1$ 积分到 $t = 0$，打印落在任一数据点 $0.1$ 范围内的质量比例以及终态 $|x|$ 的均值。噪声分布用按高斯密度加权的细网格起点表示，因此输出不含任何随机性。

<!--en:58c770fb-->
斜率与公式分毫不差。走一步欧拉法后，没有任何质量落在数据点附近，$|x|$ 的均值为 $0$：所有样本都堆在了数据均值上。开头的美好愿望在第一次测试中就落空了：每条条件路径明明都是直的，但边缘流依然弯曲，我们指望的一步到位把所有样本坍缩到了均值。

<!--en:dce1163b-->
多走几步能迅速挽回局面：两步把略超三分之一的质量送到数据点，四步送达除百分之一外的全部质量，八步几乎全数送达。之所以区区几步就够，是因为任意网格的最后一步都落在后验均值 $a \tanh(\cdot)$ 上，只要前面几步把粒子推离原点足够远，它就已经等于 $\pm a$（练习 :exref:`ex_mdl-flow-matching-transport-late-decisions`）。但我们本来就是要省步数的。如何配对噪声与数据才能让流真正变直、一步即可到位，正是 :numref:`sec_mdl-rectified-flow` 的主题。

<!--en:ff5472b8-->
## 矫正流

<!--en:f7239a13-->
### 直线路径及其交叉

<!--en:952d2453-->
两点示例使用了笔直的条件路径。在 $d$ 维中，同样的构造将数据样本 $\mathbf{x}_0$ 与独立抽取的噪声样本 $\boldsymbol{\epsilon}$ 配对，并用恒速直线将它们相连：

<!--en:da05c4ed-->
条件速度不依赖于 $t$，CFM 损失 :eqref:`eq_mdl-cfm-loss` 由此化为**矫正流**（rectified flow）目标 :cite:`Liu.Gong.Liu.2022,Lipman.Chen.BenHamu.ea.2022`：

<!--en:b2c0e0bd-->
训练过程只需抽取数据与噪声、在两者之间插值，然后回归到两者的差值——这就是全部算法。它的名字着眼于下一步：*矫正*（rectified）意为“拉直”，而流要等到配对被修复之后才会真正变直。正如我们刚才所见，独立配对得到的流并不直。

<!--en:48140606-->
有一个技术细节需要说明。对高斯噪声，我们可以像两点示例那样只以 $\mathbf{x}_0$ 为条件，边缘速度命题直接适用。但稍后我们要改变配对方式，因此必须以样本对为条件；而给定样本对后，沿直线滑动的点没有概率密度，命题按原表述无法直接套用。不过其结论依然成立——只需把同样的计算改用在光滑检验函数 $\varphi$ 的期望 $\mathbb{E}\,\varphi(\mathbf{x}_t)$ 上即可（练习 :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`）。

<!--en:1d8565b0-->
流为什么会弯曲？在 $(\mathbf{x}, t)$ 处相交的两条线段会向后验均值 :eqref:`eq_mdl-marginal-velocity` 喂入两个不同的方向（:numref:`fig_mdl-dyn-fm-paths`）。函数在每一点只能取一个值，因此速度场只能对它们取平均。关于 $\mathbf{x}$ 利普希茨的 ODE 过每一点只有唯一一条轨迹（:numref:`sec_mdl-ode-existence-uniqueness`），因此学得的流的两条轨迹永不相交：在线段相交之处，轨迹只能彼此拐开。

<!--en:5b6d87aa-->
![一维中用直线段（虚线）连接的三对数据–噪声样本，其中两对相交（×）。在线段相交处，边缘速度对它们的方向取平均，因此其流的轨迹（实线，从 $t = 1$ 的噪声走向 $t = 0$ 的数据）弯曲而不相遇。每条轨迹终结于与自身线段不同的数据点，且到达时的次序与出发时相同。](../img/mdl-dyn-fm-paths.svg)

<!--en:2ec1e4c0-->
我们的目标是找到一个轨迹为恒速直线的速度场。这样的速度场沿每条轨迹保持恒定，因此任意长度的单步欧拉法都是精确的。独立配对离这一理想相去甚远：损失已经由正确的向量场最小化，而且每个片段已经直得不能再直，因此唯一能改的，只剩下把哪个噪声点与哪个数据点配成一对。

<!--en:2cca61cc-->
### 示例：双月分布

<!--en:d38f3796-->
两点分布有闭式公式，公式告诉我们一步欧拉会失败。那么在没有公式的数据上，训练出的网络究竟需要多少步？我们取双月分布（平面上两个交错的月牙），在上面训练一个小网络，然后实测步数。为了量化质量，我们采用具有有限一阶矩的分布 $P$ 与 $Q$ 之间的**平方能量距离**（squared energy distance）:cite:`Szekely.Rizzo.2013`：

<!--en:dbff5550-->
其中 $X, X' \sim P$ 与 $Y, Y' \sim Q$ 相互独立。它将 $P$ 与 $Q$ 样本之间的平均距离和各自内部的平均距离作比较。Székely 与 Rizzo 直接把该式称为能量距离；我们称其为平方距离，因为它的平方根才是度量。它属于平方 MMD（:numref:`sec_mdl-ipm-mmd`），当且仅当 $P = Q$ 时为零。我们用无偏 U-统计量从两批样本中估计它，下文引用的所有指标都是这一平方距离。

<!--en:c925cdd1-->
下面的代码单元生成按每坐标标准化为零均值、单位方差的数据、一组 $2{,}048$ 个留出样本，以及后续所有对比复用的同一批噪声数组 `z_eval`。随后它相对留出样本评估两个基准：一批新鲜的真实数据样本，以及集中在数据均值的点质量（即精确向量场一步欧拉的输出）。

<!--en:b3a1d975-->
来自同一分布的两批样本得分在零的千分之几以内，这就是该样本量下度量的分辨率；而点质量的得分约为 $0.9$。

<!--en:31aa1892-->
模型是一个输入 $(\mathbf{x}, t)$、输出速度的小型 tanh 网络，`field` 对其求值。函数 `train_rf` 接受一个样本对采样器，方便我们稍后更换配对方式。它返回训练好的网络以及最后 $500$ 个批次的平均损失（单批次波动较大），并按两个坐标取平均，因此打印出的值是 $\mathcal{L}_{\mathrm{RF}}/2$。

<!--en:4f1cdea5-->
第一轮训练独立配对噪声与数据。由 CFM 定理，其损失不可能降到零，而它停在哪里恰好衡量线段交叉的严重程度。下界 $C$ 是给定 $\mathbf{x}_t$ 时 $\boldsymbol{\epsilon} - \mathbf{x}_0$ 的条件方差对 $t$ 取平均。训练前能先算出它吗？对有限数据集可以，根本不需要网络。给定 $\mathbf{x}_t$，$\mathbf{x}_0$ 的后验给每个训练点 $\mathbf{x}_0'$ 赋予正比于 $\exp\big(-\|\mathbf{x}_t - (1 - t)\, \mathbf{x}_0'\|^2 / 2t^2\big)$ 的权重。回归目标为 $\boldsymbol{\epsilon} - \mathbf{x}_0 = (\mathbf{x}_t - \mathbf{x}_0)/t$，因此其条件方差等于 $\mathbf{x}_0$ 的后验方差除以 $t^2$。函数 `pairing_floor` 在 $4{,}000$ 次 $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ 抽样上平均该量并取半（因为 `train_rf` 汇报的是每坐标平均损失）。

<!--en:710c0a25-->
每坐标的下界约为 $1.37$（不同抽样会在小数点后第二位略有浮动）。完美网络也会停在这里。我们的网络含两层 $256$ 单元隐藏层，以每批 $2{,}048$ 对训练 $10{,}000$ 步以逼近该下界。

<!--en:ec4da3ff-->
损失稳定在每坐标约 $1.4$，距下界仅百分之几。因此 $1.4$ 的损失并不代表欠拟合：其中绝大部分来自交叉线段的内在分歧，任何网络都无法消除。由 CFM 定理，只有超出下界的那一小段才是向量场的拟合误差。

<!--en:e7dbdad2-->
不过，这百分之几并不像看上去那么微不足道。目标在每坐标上的均方为 $2$（噪声与标准化数据各占一），其中 $1.37$ 是下界；因此向量场本身的均方只有约 $0.6$，而这百分之几的误差占到了它的几个百分点。稍后我们在生成样本中还会看到这部分误差。

<!--en:3a8c6386-->
采样过程用欧拉法（:numref:`sec_mdl-euler-runge-kutta`）将 $\dot{\mathbf{x}} = \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 从 $t = 1$ 积分至 $0$：执行 $K$ 步、每步长度 $1/K$，在 $t = 1, 1 - 1/K, \ldots, 1/K$ 处依次减去 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)/K$。函数 `euler_path` 返回形状为 `(steps + 1, n, 2)` 的完整轨迹，其最后一行即生成样本。

<!--en:424e78e0-->
精确向量场的单步输出会得到得分 $0.9$ 的点质量。对训练好的向量场，代码单元以 $K = 1, 2, 4, \ldots, 64$ 步积分噪声数组 `z_eval`，并在双对数坐标上绘出与留出数据的平方能量距离。因为估计量无偏，在度量分辨率附近可能出现负值，绘图中将其截断在 $10^{-3}$。

<!--en:619894fe-->
一步得分在 $0.7$ 到 $0.75$ 之间，与均值点质量（$0.9$）同量级：网络（虽不完美地）学到了精确场在 $t = 1$ 处的坍缩。两步降至 $0.16$–$0.19$，四步降至 $0.03$–$0.04$，八步在 $0.01$ 左右或更低，从十六步起一直停在零的千分之几以内。这一衰减反映的是欧拉离散化误差；剩下的则是训练向量场本身的误差，已经小到 $2{,}048$ 个点的度量分辨率极限。增加步数确实越算越准——这正是无求解器拟合向量场应有的表现；而 :numref:`sec_mdl-neural-odes` 中穿过十步欧拉训练的场加密步长反而变差。

<!--en:8ca61300-->
单个指标只是一个数字，值得亲眼看看它背后对应的样本分布。下一个代码单元绘出 $1$、$2$、$8$ 和 $32$ 步的生成样本，并与留出数据并列。

<!--en:4ad3186c-->
一步生成均值附近的一团点，两步拉成一条斜带，八步展开成两个月牙，但月牙间仍散落着不少杂点；三十二步清除了大部分杂点，绘出两枚分离的月牙，与最右图的真实数据十分相似。不过仔细并列对比可见，生成的月牙略厚一些，缝隙里仍残留零星杂点。继续增加步数也消不掉它们，说明这些瑕疵属于向量场而非求解器——它们正是损失超出下界那百分之几在样本上的直观呈现。

<!--en:17b2f67b-->
平方能量距离几乎察觉不到这些瑕疵。它比较的是点间平均距离，因此主要反映质量大体的落位，远早于对边缘锐利度的敏感；得分达到度量分辨率并不意味着样本和数据一样锐利。增加步数消除的是求解器误差，按该指标衡量，每个样本需要十六到三十二次网络调用。这就是独立配对给流带来的弯曲代价。

<!--en:e53c3e6a-->
### 重流

<!--en:a61f04d2-->
让流弯曲的元凶是独立配对，而训练好的模型恰好提供了一个更好的配对。从新噪声出发运行它的 ODE，把每个噪声点 $\boldsymbol{\epsilon}$ 与它最终到达的终点 $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ 配成一对。同一个流的轨迹永不相交，因此这些新样本对的交叉程度远低于独立配对。用同一网络架构在这些新样本对上重新训练，称为**重流**（reflow）:cite:`Liu.Gong.Liu.2022`。

<!--en:69c5947e-->
重新配对会有副作用吗？它会不会破坏端点分布，或把相距更远的点配到一起？答案是都不会。一个配对搬运点的距离由其*传输代价*（transport cost）$\mathbb{E}\, c(\mathbf{x}_1 - \mathbf{x}_0)$ 度量，即位移的某个凸函数 $c$（例如平方长度）在所有样本对上的均值。在下面的陈述中，大写字母表示随机路径：$\mathbf{X}_t$ 是样本对的直线段，$\mathbf{Z}_t$ 是从同一噪声点出发的流轨迹。

<!--en:22dfd93f-->
**命题（重流保持边缘分布并降低传输代价）**。*设数据点与噪声点的配对 $(\mathbf{X}_0, \mathbf{X}_1)$ 具有有限二阶矩，令 $\mathbf{X}_t = (1 - t) \mathbf{X}_0 + t \mathbf{X}_1$，$\mathbf{u}_t$ 为该直线路径的边缘速度，并设 $\mathbf{Z}_t$ 从噪声端 $\mathbf{Z}_1 = \mathbf{X}_1$ 出发沿时间反向求解 $\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$。假设对任意 $t > 0$，$\mathbf{X}_t$ 具有正密度，且 $\mathbf{u}_t$ 连续可微并关于 $\mathbf{x}$ 一致利普希茨（常数与 $t$ 无关），从而该流存在。则 (i) 对每个 $t$，$\mathbf{Z}_t$ 与 $\mathbf{X}_t$ 同分布，特别地 $\mathbf{Z}_0 \sim p_0$；(ii) 对任意凸函数 $c$，有*

<!--en:f59a3811-->
**证明**。(i) 由覆盖点质量的弱形式边缘速度命题（取 $\mathbf{z} = (\mathbf{X}_0, \mathbf{X}_1)$，见练习 :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`），$\mathbf{X}_t$ 的分布律与 $\mathbf{u}_t$ 满足连续性方程。由于 $\mathbf{Z}_t$ 沿 $\mathbf{u}_t$ 运动，$\mathbf{Z}_t$ 的分布律也满足同一方程。两者在 $t = 1$ 时均等于 $p_1$，而在这种速度场下，连续性方程在某一时刻相等的两个解在所有时刻都相等。（这步唯一性我们不完整证明：:numref:`sec_mdl-probability-flow-ode` 对光滑正密度给出了论证——沿每条轨迹两个对数密度以相同速率 $-\nabla \cdot \mathbf{u}_t$ 变化——此处直接沿用而不重做弱形式证明。）(ii) 将位移写成时间积分并两次应用 Jensen 不等式：

<!--en:50702307-->
第一个不等号是对时间平均应用 Jensen 不等式；等号利用 (i) 将 $\mathbf{Z}_t$ 替换为 $\mathbf{X}_t$，再代入边缘速度的定义；最后一个不等号是条件 Jensen 不等式。$\blacksquare$

<!--en:9f16d6fb-->
取 $c = \|\cdot\|^2$ 时，最后一步恰好损失条件方差，因此传输代价至少下降旧配对的损失下界：$\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$。训练中令人头疼的下界 $C$，恰恰是一轮重流所保证的代价降幅。而在没有任何线段相交的地方，下界为零，重新配对也就无利可图。

<!--en:716e7bdf-->
命题的假设比我们的示例更强。对两点分布或任意与高斯噪声独立配对的有限训练集，边缘速度场在每个 $[\delta, 1]$（$\delta > 0$）上利普希茨，但无法延拓到 $t = 0$（两点场在 $t = 0.5$ 时斜率已达 $-14$，在 $t \to 0$ 时无界）。此时证明只覆盖到时刻 $\delta$：对 $t \ge \delta$ 给出 (i)，并以 $\mathbb{E}\, c\big((\mathbf{Z}_1 - \mathbf{Z}_\delta)/(1 - \delta)\big) \le \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0)$ 的形式给出 (ii)。我们不证明 $\delta \to 0$ 的极限，从这一意义上说，下面的例子超出了命题的直接假设。

<!--en:6c3d8e88-->
对两点分布，结论可以直接验证。一维流保序，因此一轮重流把每个噪声点 $\epsilon$ 与 $a \operatorname{sign}(\epsilon)$ 配对（练习 :exref:`ex_mdl-flow-matching-transport-reflow-two-points`）。该配对的代价为 $a^2 - 2a\sqrt{2/\pi} + 1 = 1.81$，远低于独立配对的 $a^2 + 1 = 5$；且其线段永不相交，因此第二轮的下界 $C = 0$，一步欧拉法即可精确积分。

<!--en:4ab5f51f-->
在双月分布上，下面的代码单元新抽 $8{,}192$ 个噪声点，用训练好的模型积分 $32$ 步得到终点，再用 `train_rf` 在这些固定样本对上训练一个新网络。

<!--en:d387454c-->
重流损失降到了千分之一以下（而第一轮停在 $1.4$），说明新线段几乎不再交叉。没有交叉的速度场沿轨迹近乎恒定，寥寥几步欧拉法就应该够用。下一个代码单元从同一批噪声出发，分别用 $1$、$2$ 和 $32$ 步对两个模型采样。

<!--en:c1449198-->
它还打印了旧配对与新配对的均方长度——即命题所界定的传输代价。旧配对代价为 $4$：噪声和标准化数据在两个坐标上各有单位方差，独立抽样方差相加。独立配对在两个坐标上的总下界是前面每坐标打印值的两倍，约 $2.75$。因此对精确边缘流，命题保证新配对的代价至多约为 $1.25$。

<!--en:c7d30a77-->
重流模型仅用一步欧拉法就取得了与原始模型三十二步相同的得分：至多千分之一二（度量分辨率极限），而原始模型一步得分高达约 $0.7$。它也不可能做得更好了：重流网络是照着原始模型的 $32$ 步终点训练的，因此在继承样本的同时也继承了第一轮模型的误差。

<!--en:5d8cf2cf-->
样本对的均方长度从 $4$ 骤降至约 $0.3$，远低于理论界保证的 $1.25$。松弛空间来自证明的第一步：在第一轮流的弯曲轨迹上，对时间平均的 Jensen 不等式远未取紧。

<!--en:af54696b-->
笔直程度也可以直接测量——计算每条 $32$ 步轨迹偏离连接其两端之弦的平均距离。

<!--en:56fef9d5-->
原始轨迹偏离其弦约四分之一个单位：它们先朝均值奔去（一步欧拉就把它们留在了那里），后来才拐向双月。重流轨迹偏离弦不到千分之五，笔直了约五十倍，这正是一步足矣的原因。不过，重流拉直了流，却未必使它最优。在一维以上，一个流可以既笔直又无交叉，却依然把质量搬运了多余的距离。

<!--en:6380f076-->
## 最优传输与笔直性

<!--en:c7e4097a-->
### 耦合与 Wasserstein 距离

<!--en:edf38578-->
重流降低了传输代价。这个代价最低能降到多少？代价最低的配对所对应的流一定是笔直的吗？我们重温 :numref:`sec_mdl-optimal-transport` 的术语。$p_0$ 与 $p_1$ 之间的**耦合**（coupling）$\pi$ 是以二者为边缘分布的样本对联合分布，也就是一份规定从每个源点向每个目标点搬运多少质量的方案。**2-Wasserstein 距离**即平方距离下最省力方案的代价：

<!--en:cd8383e7-->
其中 $\Pi(p_0, p_1)$ 是所有耦合的集合。因此 $W_2^2$ 是把一个分布变为另一个分布所需的最小均方位移。

<!--en:8dd3b85e-->
最省力的方案长什么样？当两个分布中至少有一个具有概率密度且两者都有有限二阶矩时，最优耦合唯一且不拆分质量：它是从具有密度的那个分布出发的一个确定映射。对我们而言这个分布是噪声 $p_1$，从噪声到数据的最优映射是某个凸函数的梯度，称为 *Brenier 映射*。这就是 Brenier 定理 :cite:`Brenier.1991`，此处直接引用而不作证明。数据本身不需要有密度：两点分布没有密度，像我们的 $8{,}192$ 个双月样本这样的有限训练集也没有密度。在一条直线上，该定理非常直观：一元凸函数的导数单调不减，因此最优映射保持点的次序不变。

<!--en:0b33fa13-->
最简单的例子是一维高斯分布：数据为 $\mathcal{N}(m, s^2)$（$s > 0$），噪声为 $\mathcal{N}(0, 1)$。排序配对把每个分位数映到相同的分位数 $x_0 = m + s\epsilon$，代价为 $\mathbb{E}(m + s\epsilon - \epsilon)^2 = m^2 + (s - 1)^2$。独立配对的代价则是 $\mathbb{E}(\epsilon - x_0)^2 = m^2 + 1 + s^2$。在一维中，排序配对对一切凸代价都是最优的：若两对交叉，交换它们的目标绝不会增加代价（见 :numref:`sec_mdl-test-functions-transport` 中的练习 :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d）。于是

<!--en:bd729f9e-->
该距离将平移均值的代价与拉伸宽度的代价清晰分离。$\mathcal{N}(0, 4)$ 与 $\mathcal{N}(0, 1)$ 之间的该距离等于 $1$，而独立配对代价为 $5$（:numref:`fig_mdl-dyn-couplings-energy` 中的图 (a) 与 (b)）：独立配对把五分之四的代价都浪费在了让质量彼此擦身而过上。

<!--en:f0bc16ce-->
这也解释了 :numref:`fig_mdl-dyn-fm-paths` 中的轨迹究竟落在何处。在一维中流的轨迹不能相交，因此流必定保序，而保序配对正是最优配对。由此可见，在直线上只需一轮重流就能直达最优传输（练习 :exref:`ex_mdl-flow-matching-transport-reflow-two-points`）。

<!--en:12016509-->
但在二维中，仅仅没有交叉是不够的。设想把平面上的标准高斯点云绕原点在单位时间内旋转四分之一圈，对应速度场为在点 $(\xi_1, \xi_2)$ 处赋予速度 $\tfrac{\pi}{2}\, (-\xi_2, \xi_1)$。没有任何两条轨迹相交，而且点云最终停在出发的原处，因此 $W_2^2(p_0, p_1) = 0$。然而每个粒子都在以速率 $\tfrac{\pi}{2}\|\mathbf{x}\|$ 奔跑。这就像一座旋转木马：人人都在移动，整团人却原地踏步（:numref:`fig_mdl-dyn-couplings-energy` 中的图 (c)）。

<!--en:8580af6b-->
把圆弧拉直也救不了它。把每个 $\mathbf{x}_0$ 与它旋转四分之一圈后的像 $\mathbf{R}\mathbf{x}_0$ 配对并用直线段相连。线段 $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ 永不相交，因为括号中的矩阵对任意 $t$ 均可逆，且每条线段都以恒速走完。于是 $C = 0$，重流不会改变这个配对，但它的代价高达 $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$，而 $W_2^2 = 0$。在直线上，交叉是浪费运动的唯一方式；但在平面上，一个配对可以既笔直又无交叉，却依然不是最优的。Brenier 定理指明了它缺少的东西：最优映射必须是凸函数的梯度，而四分之一圈旋转不是任何函数的梯度——梯度的导数是对称矩阵，而 $\mathbf{R}$ 并不对称。

<!--en:a1f4e0bf-->
![搬运高斯分布的三种方式。(a) $t=0$ 的数据 $\mathcal{N}(0,4)$ 与 $t=1$ 的噪声 $\mathcal{N}(0,1)$ 的独立配对，绘出十个等距分位点（$0.05, 0.15, \ldots, 0.95$）：线段交叉，均方位移为 $5$。(b) 排序配对 $x_0=2\epsilon$ 永不交叉，代价为 $1$（即平方 Wasserstein 距离）。(c) 平面上的标准高斯点云旋转四分之一圈。旋转圆弧（虚线）的动能为 $\pi^2/2$；连接每点与其旋转像的弦（箭头）笔直且永不交叉，代价为 $4$。点云终结于原处，因此 $W_2^2=0$：在二维中，笔直且无交叉的配对未必最优。](../img/mdl-dyn-couplings-energy.svg)

<!--en:888ad0c6-->
配对只记录每个粒子的起点与终点。中间的运动该如何计费？考虑单个粒子在单位时间内沿某条路径 $\mathbf{x}_t$ 从 $\mathbf{x}_1$ 走到 $\mathbf{x}_0$。由对时间平均的 Jensen 不等式，

<!--en:3655d4a6-->
当且仅当速度恒定时取等号。速率平方的积分在恒速直线上最小，它会为每一次绕路和每一次变速收费。对其在所有粒子上取均值，即得流的**动能**（kinetic energy）$\int_0^1 \mathbb{E}\|\mathbf{u}_t(\mathbf{x}_t)\|^2\, dt$。上述旋转木马的动能为 $(\pi/2)^2\, \mathbb{E}\|\mathbf{x}\|^2 = \pi^2/2 \approx 4.9$，全都白白浪费了。

<!--en:84d234af-->
动能还可以对具有相同端点的不同流排序。比较连接数据 $\mathcal{N}(0, 4)$ 与噪声 $\mathcal{N}(0, 1)$ 的三条流：排序配对的直线流、独立配对下直线段的边缘流，以及 :numref:`sec_mdl-score-velocity-dictionary` 中的余弦路径。哪条最省力？由直线段拼出的流一定胜过曲线路径吗？三条流的边缘分布都是高斯分布 $\mathcal{N}(0, s_t^2)$，因此速度均为 $(\dot{s}_t/s_t)\, x$，动能为 $\int_0^1 \dot{s}_t^2\, dt$（练习 :exref:`ex_mdl-flow-matching-transport-kinetic-energy`）。下面的代码单元先通过排序样本核对两个配对代价 $5$ 与 $1$。

<!--en:05e0cd24-->
排序直线流最省力，其动能恰好等于 $W_2^2 = 1$。令人意外的是另两者的排序：独立配对的直线段产生的边缘流代价高达 $1.86$，比余弦路径的 $1.23$ 还要贵。原因是它的方差 $s_t^2 = 4(1 - t)^2 + t^2$ 在 $t$ 从 $1$ 降到 $0.8$ 时先收缩再扩张，粒子先往里挤再往外散。配错了对的笔直条件线段，拼不出笔直的流。

<!--en:1fe155e5-->
### Benamou–Brenier 定理

<!--en:2ad9cd9e-->
三条流中最省力的那条代价恰好等于 $W_2^2$——最省力配对的代价。这并非高斯分布的巧合。连接任意两个分布的最省力流，其动能总是等于最省力配对的代价，而且正是把该最优配对中的每一对沿直线段恒速搬运的那条流。这是本节最深刻的结果：它把配对端点的静态问题 :eqref:`eq_mdl-w2`，与流匹配所训练的动态对象（流）直接连通了起来。

<!--en:2fc42dfc-->
**定理（Benamou–Brenier）**。*设 $p_0$ 与 $p_1$ 具有有限二阶矩，且其中之一（此处为噪声 $p_1$）具有概率密度。若 $\mathbf{u}_t$ 连续可微且关于 $\mathbf{x}$ 一致利普希茨（常数与 $t$ 无关），且该对满足端点为 $p_0$ 与 $p_1$ 的连续性方程，则称 $(p_t, \mathbf{u}_t)$ 是容许的（admissible）。(i) 任意容许对的动能都不小于 $W_2^2(p_0, p_1)$。(ii) 用直线段连接一个最优耦合的样本对；若该路径的边缘速度是容许的，则其动能等于 $W_2^2(p_0, p_1)$，从而在所有容许对上取最小值有* :cite:`Benamou.Brenier.2000`

<!--en:8a28541d-->
当 Brenier 映射是导数与逆导数均有界的光滑微分同胚时，(ii) 的条件自然满足。没有该条件时等式依然成立，只需将最小值扩展到具有平方可积速度的连续性方程弱解上。此处不证明一般形式，尽管我们的示例需要它：两点分布的最优场斜率为 $1/t$，并非容许场。

<!--en:aa1b2b0f-->
**证明**。我们分别从下方和上方用 $W_2^2$ 夹逼最小动能。第 II 步给出下界 (i)，第 III 步给出 (ii)。

<!--en:e6608e07-->
I. *每条流都定义一个耦合。* 设 $\mathbf{Z}_t$ 从 $\mathbf{Z}_1 \sim p_1$ 出发沿时间反向求解 $\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$。由重流命题中用过的唯一性，对任意 $t$ 有 $\mathbf{Z}_t \sim p_t$，因此 $(\mathbf{Z}_0, \mathbf{Z}_1)$ 是 $p_0$ 与 $p_1$ 的一个耦合。

<!--en:9d3d2c87-->
II. *下界。* 该耦合的代价至少为 $W_2^2$，而对时间平均的 Jensen 不等式将其界定在动能下方：

<!--en:95e42b41-->
III. *上界。* 取一个最优耦合 $\pi^\star$ 及其直线插值 $\mathbf{X}_t = (1 - t)\mathbf{X}_0 + t\mathbf{X}_1$，边缘速度为 $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t = \mathbf{x}]$。由弱形式边缘速度命题，该对满足端点正确的连续性方程；再由条件 Jensen 不等式，其动能满足

<!--en:f57ac540-->
上下界恰好汇合。$\blacksquare$

<!--en:f402ec81-->
该定理对模型意味着什么？在最优配对上训练矫正流，开篇的愿望便彻底成真：损失下界为零，精确场沿每条轨迹恒定，长度为单位一的单步欧拉法零误差积分。这两条性质都对应证明中两个不等式（也是重流命题里的两个不等式）同时取等号的情形：当最优耦合的流容许时它达到下界，因此 III 中不等式取等、条件方差为零，即最优耦合的线段永不交叉；而 II 中 Jensen 不等式取紧当且仅当每个粒子匀速运动，因此所有极小值流都让粒子沿直线恒速行进。正如四分之一圈旋转所揭示的，逆命题不成立：一个流可以笔直、无交叉且一步精确，却仍不是最省力的；只有当它的配对本身也是最优耦合时，它才达到 $W_2^2$（练习 :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`）。

<!--en:4566db42-->
最优耦合是理想目标，实践中主要有两种近似方法。重流借助模型自身重新配对；而*小批量最优传输*（minibatch optimal-transport）配对 :cite:`Tong.Fatras.Malkin.ea.2023,Pooladian.BenHamu.DomingoEnrich.ea.2023` 不需要预先训练的模型，只需在每步训练前按总平方距离最小的原则将当前批次的噪声点与数据点重新指派。练习 :exref:`ex_mdl-flow-matching-transport-minibatch-ot` 用这种配对训练双月分布，并测量它对损失平台、单步得分以及样本对长度的影响。两种方法都无法找到两个总体分布的精确最优耦合：小批量方案依赖于当前批次；重流则会停在任意无交叉配对上（无论最优与否，如旋转例子所示），而且还会继承第一轮模型的误差。

<!--en:eba4c8e0-->
## 用学得的向量场采样

<!--en:b534fa50-->
拉直流是节省网络调用次数的一条路；另一条路是把每次调用花在刀刃上：改用更高阶的求解器，或者把步子密布在路径真正移动的区间。这条路对学得的分数与学得的速度同样敞开，因为 :numref:`sec_mdl-score-based-generative-modeling` 的概率流 ODE 会把分数变成速度场，在保方差路径上更是直接化为流匹配要学的同一个场。每经过一个求解器阶段就要做一次向量场求值，问题在于如何分配给定的求值预算。下面我们做一个实验，直接使用不含学习误差的精确向量场，从而让所有误差都纯粹来自求解器。

<!--en:cd2ad25d-->
Heun 法是二阶方法，但每步要对向量场求值两次。多花一次求值划算吗？我们取贯穿混合分布（峰在 $\pm 2$、方差 $0.25$）在保方差调度（$\beta(t)$ 从 $0.1$ 线性增至 $20$）下的*精确*分数所对应的概率流 ODE。代码单元用欧拉法与 Heun 法（:numref:`sec_mdl-euler-runge-kutta`）从 $t = 1$ 积分至 $t = 0$，将 $8{,}000$ 个起点的终点与 $800$ 步 Heun 参考解对比。两种方法拿到完全相同的 $10$ 到 $80$ 次向量场求值预算（打印表中的 NFE 行，即函数求值次数），并在两套时间网格上测试：$t$ 上的均匀网格，以及向数据端 $t = 0$ 加密的*平方*网格 $t_k = (1 - k/K)^2$（$k = 0, \ldots, K$）。Heun 的误差随步长平方下降，欧拉随步长线性下降，因此预算足够大时 Heun 必胜。但十次求值够吗？

<!--en:3df3dc47-->
在均匀网格上，收敛阶直接体现在衰减速度中：预算每翻倍，欧拉误差约减半，Heun 误差缩小的倍数则从约三倍升向四倍。但按等预算对比，Heun 在 $10$ 次求值（约 $0.08$ 对比欧拉的 $0.04$）和 $20$ 次求值（近 $0.03$ 对比 $0.02$）时都输给了欧拉，直到 $40$ 次才反超。而在平方网格上，Heun 在所有预算下全胜，在 $10$ 次求值时的误差（约 $0.03$）就低于欧拉在任一网格上的表现。欧拉却截然相反：平方网格反而让它的误差翻了一倍多。在这个向量场和小预算下，究竟谁赢竟由时间网格决定。

<!--en:9faa611e-->
一阶方法怎么会打败二阶方法？终点误差是各步带符号误差的总和，而带符号的误差可以彼此抵消。下一个代码单元测量抵消了多少：它从精确路径上的点出发计算第 $k$ 个粗步的误差，再乘以终点对该时刻位移的灵敏度（由相邻精确流轨迹读出）。乘积 $c_k$ 即该步对终点误差的一阶贡献。代码单元打印两张表：求和后留存下来的比例 $|\sum_k c_k| / \sum_k |c_k|$，以及抵消前的绝对总和 $\sum_k |c_k|$（均对起点取平均）；最后一行报告每条路径在 $t = 1$ 到 $t = 0.5$ 之间走过了总长度的多大比例。

<!--en:8352b3bd-->
到 $t = 0.5$ 时，路径走过的距离还不到总长度的十分之一——因为在这段时间的大多数时候，加噪分布接近 $\mathcal{N}(0, 1)$，其分数几乎抵消了漂移。$t$ 上的均匀步长把一半的预算都浪费在了这不到十分之一的路程上，这正是尝试加密网格的初衷。

<!--en:76ee7482-->
留存比例揭开了欧拉领先的秘密。在均匀网格上，无论预算多少，欧拉的步误差只有约八分之一留存到了终点，而 Heun 留存了一半以上。抵消之前，欧拉的步误差其实大得多：第二张表中它的绝对总和在所有预算下都是 Heun 的两倍以上。如果留存比例相当，欧拉早就全面落败了。它的领先靠的是正负抵消——这是该向量场在该网格上的偶发性质，而非方法本身的本领。平方网格一举剥夺了这份运气：在平方网格上欧拉的步误差有约三分之一留存下来，而 Heun 的留存比例降到了四分之一到五分之二。

<!--en:9d6a2105-->
出人意料的是，平方网格几乎只改变了这一点。绝对总和几乎不理会网格的变化：在 $10$ 次求值时，Heun 的总和在均匀网格上是 $0.13$、在平方网格上是 $0.125$，在所有预算下两者相差都不过百分之几；欧拉的总和在平方网格上甚至更小（$10$ 次求值时小约七分之一，$80$ 次时小约十分之一），终点误差却反而翻倍。可见加密步长只略微减小了绝对步误差之和，真正改变的是误差互相抵消的程度——成全了 Heun，却坑了欧拉。平方网格其实比看上去粗犷：它在时刻 $t$ 的步长约为均匀步长的 $2\sqrt{t}$ 倍，在 $t = 1/4$ 以下更短，在其以上反而更长。

<!--en:6ab163b0-->
图像模型的采样器同样会把步长向数据端加密，并且通过实测来调优加密程度 :cite:`Karras.Aittala.Aila.ea.2022`（见 :numref:`sec_diffusion-samplers`）。我们的两张表说明了为何必须实测：在某套网格上对比求解器，得到的只是关于那套网格的结论。

<!--en:b822572d-->
仍有两大问题悬而未决。没有人知道如何在高维下廉价求得最优配对——重流和小批量重配对都只是逼近。而本章开篇提出的“模型究竟最少需要多少步”至今仍需对每个新向量场逐一试探：步数与步长分布是调出来的，而不是推出来的。:numref:`chap_diffusion` 将在图像任务上进一步探讨这两个问题。

<!--en:30ac03ff-->
## 小结

<!--en:bf785e3e-->
从噪声到数据的路径可以自主选择。实现该路径的速度场是逐样本路径速度的后验均值，因此条件流匹配通过最小二乘训练它，损失下界 $C$ 度量了各路径之间的分歧程度。本节与上一节的所有模型都以这种方式训练：拟合一个闭式已知之逐样本量的条件均值，再用求解器采样。在高斯路径上，分数、噪声与速度都是同一个后验均值的仿射函数，因此一个网络可以等价地解读为其中任何一种。笔直的条件路径只要在线段处发生交叉就会产生弯曲的边缘流；重流将噪声与流自身的终点重新配对，绝不增加传输代价，在双月分布上让一步欧拉媲美三十二步。传输代价不可能低于平方 Wasserstein 距离——连接两端分布的所有流中的最小动能——而恒速直线运动只有在最优配对下才能达到这一下界。一个向量场究竟需要多少步还取决于步子放在哪里，因为网格决定了步误差互相抵消的程度。在贯穿混合分布的精确场上，Heun 法在均匀网格上低于约 $40$ 次求值时落后于欧拉，而在向数据端加密的网格上则在所有预算下全面胜出。

<!--en:2294243a-->
## 练习

<!--en:107a5b9d-->
1. **随机插值**。● :citet:`Albergo.Boffi.VandenEijnden.2023` 将本节与上一节的路径统一写作 $\mathbf{x}_t = a_t \mathbf{x}_0 + b_t \mathbf{x}_1 + c_t \mathbf{w}$，其中 $(\mathbf{x}_0, \mathbf{x}_1)$ 抽自 $p_0$ 与 $p_1$ 的某个耦合，$\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 独立于两者，光滑调度满足 $a_0 = b_1 = 1$ 与 $a_1 = b_0 = c_0 = c_1 = 0$。当 $p_1$ 为高斯分布时，扩散与矫正流路径对应 $c \equiv 0$ 的单侧情形；而潜噪声项 $c_t \mathbf{w}$ 用于连接任意 $p_0$ 与 $p_1$ 的双侧路径。
    1. 在边缘速度 :eqref:`eq_mdl-marginal-velocity` 中取 $\mathbf{z} = (\mathbf{x}_0, \mathbf{x}_1, \mathbf{w})$。证明边缘速度为 $\mathbb{E}[\dot{a}_t \mathbf{x}_0 + \dot{b}_t \mathbf{x}_1 + \dot{c}_t \mathbf{w} \mid \mathbf{x}_t = \mathbf{x}]$，并写出对应的 CFM 损失 :eqref:`eq_mdl-cfm-loss`。
    1. 给出在独立端点与 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 下分别还原矫正流 :eqref:`eq_mdl-rf-path` 与余弦路径（数据和噪声系数分别为 $\cos \tfrac{\pi t}{2}$ 与 $\sin \tfrac{\pi t}{2}$）的调度。
    1. 对 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$、独立端点以及 $c_t > 0$，证明该插值与取 $c \equiv 0$ 且将 $b_t$ 替换为 $\sqrt{b_t^2 + c_t^2}$ 的插值具有相同的边缘速度。
    1. 对 $c_t > 0$，证明 $\nabla \log p_t(\mathbf{x}) = -\mathbb{E}[\mathbf{w} \mid \mathbf{x}_t = \mathbf{x}] / c_t$。当 $p_1$ 是任意分布而非高斯分布时，中间注入的噪声提供了什么作用？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants`

<!--en:8dd8e4b1-->
1. **较晚的决策**。考虑数据为 $\pm a$ 的两点示例。
    1. 给 $+a$ 赋予权重 $w$、给 $-a$ 赋予权重 $1 - w$。重复 :eqref:`eq_mdl-two-point-velocity` 的推导，证明后验均值变为 $a \tanh\big((1 - t)\, a x/t^2 + \tfrac12 \log\tfrac{w}{1 - w}\big)$。此时从 $t = 1$ 到 $t = 0$ 的一步欧拉法落在何处？
    1. 在等权情形下，证明 $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$，且随着 $t$ 减小，原点在 $t^* = \tfrac12\big(\sqrt{a^4 + 4a^2} - a^2\big)$ 处从吸引转为排斥（对 $a = 2$ 为 $2\sqrt{2} - 2 \approx 0.83$）。当 $a \to \infty$ 与 $a \to 0$ 时，$t^*$ 各如何表现？解释两个极限。
    1. 证明远离原点处斜率 $\partial_x u_t$ 趋于 $1/t$，且从 $\tanh$ 已饱和的任意点出发，从 $t = h$ 到 $t = 0$ 的一步欧拉法精确落在 $\pm a$ 上。那么究竟是流的哪一部分、在哪些时刻限制了固定步长求解器？
    1. 损失下界为 $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2$，其中 $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$。证明 $C \le a^2 + 1$。再解释为何尽管条件速度 $(x - x_0)/t$ 在那里无界，但接近 $t = 0$ 的时刻对 $C$ 几乎没有贡献（利用 $x_t$ 在 $0$ 附近的密度为 $e^{-(1 - t)^2 a^2/2t^2}/t$ 阶这一事实）。
   :exlabel:`ex_mdl-flow-matching-transport-late-decisions`

<!--en:f06f2ee0-->
1. **高斯路径的动能**。
    1. 证明在一维中若 $p_t = \mathcal{N}(0, s_t^2)$，则速度 $u_t(x) = (\dot{s}_t/s_t)\, x$ 满足连续性方程，且其动能为 $\int_0^1 \dot{s}_t^2\, dt$。为何一维高斯点云不需要任何其他速度？
    1. 对数据 $\mathcal{N}(0, 4)$ 与噪声 $\mathcal{N}(0, 1)$，写出代码单元中三条流各自的 $s_t$：排序配对的直线流、独立配对下直线段的边缘流，以及余弦路径。证明前两者的动能精确等于 $1$ 和 $5 - \pi$。
    1. 对数据 $\mathcal{N}(0, 1)$ 重复独立配对。证明尽管 $W_2^2 = 0$，其边缘流的动能仍为 $2 - \pi/2 \approx 0.43$。哪种配对代价为零，其对应的流是什么？
   :exlabel:`ex_mdl-flow-matching-transport-kinetic-energy`

<!--en:0f77541c-->
1. [code] **两点分布上的一轮重流**。取数据 $\pm a$、噪声 $\mathcal{N}(0, 1)$、独立配对，以及两点示例的边缘流 :eqref:`eq_mdl-two-point-velocity`。
    1. 利用 :numref:`subsec_mdl-flow-order` 中的保序命题与对称性，证明从 $t = 1$ 到 $t = 0$ 的流映射为 $\epsilon \mapsto a \operatorname{sign}(\epsilon)$，因此一轮重流即生成排序配对。
    1. 证明其传输代价为 $a^2 - 2a\sqrt{2/\pi} + 1$（$a = 2$ 时约为 $1.81$，对比独立配对的 $a^2 + 1 = 5$），并解释为何该代价就是 $W_2^2$。
    1. 证明重流后的线段 $(1 - t)\, a \operatorname{sign}(\epsilon) + t\, \epsilon$ 永不相交，从而第二轮的下界为 $C = 0$，并写出其速度场。对它走一步欧拉法是否精确？
    1. 用 RK4 从 $t = 1$ 处的 $20{,}000$ 个高斯抽样积分该闭式速度场至 $t = 10^{-3}$（速度场斜率按 $1/t$ 增长，因此略早于 $0$ 停止），并检验终点与传输代价。
    1. 对 $a = 2$，独立配对的损失下界为 $C \approx 2.03$。根据练习 :exref:`ex_mdl-flow-matching-transport-late-decisions` 第 (d) 问的公式用数值求积计算它，并找出 $99\%$ 的下界积攒在哪个时刻以上。检验重流命题中的界 $\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$，看这里留下了多少松弛空间。
   :exlabel:`ex_mdl-flow-matching-transport-reflow-two-points`

<!--en:cd1a4b95-->
1. [code] **小批量最优传输配对**。将 `independent_pairs` 替换为如下采样器：按每块 $256$ 个噪声点与 $256$ 个数据点成块抽样，并在每块内按总平方距离最小的原则重新指派（对 $256 \times 256$ 代价矩阵调用 `scipy.optimize.linear_sum_assignment`），再用 `train_rf` 训练。
    1. 报告损失平台、$1$、$2$、$8$ 和 $32$ 步时的平方能量距离，以及重新配对前后的样本对均方长度，并与独立配对和重流比较。
    1. 证明重新配对后的噪声点仍服从标准高斯分布、重新配对后的数据点仍服从数据分布，因此边缘速度场仍将 $p_1$ 映到 $p_0$。
    1. 解释为何批量配对不是两个总体分布的最优耦合，以及当块大小增大时会发生什么。两种重配对方法中，哪一种需要预先训练的模型，哪一种会继承该模型的误差？
   :exlabel:`ex_mdl-flow-matching-transport-minibatch-ot`

<!--en:0d3460ff-->
1. **预测目标的性态**。考虑一维数据 $x_0 \sim \mathcal{N}(0, 1)$ 与余弦路径上的高斯路径 :eqref:`eq_mdl-gaussian-path`。
    1. 将 :numref:`tab_mdl-score-noise-velocity` 中各抽样训练目标的方差表示为 $t$ 的函数：条件分数 $-\epsilon/\sigma_t$、噪声 $\epsilon$、干净点 $x_0$、速度 $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$ 以及 $\mathbf{v}$-目标 $\alpha_t \epsilon - \sigma_t x_0$。哪些目标会发散，分别在路径的哪一端？
    1. 按噪声目标训练的网络输出带误差 $\delta$ 的 $\hat{\epsilon}$。证明由此导出的干净点 $(x - \sigma_t \hat{\epsilon})/\alpha_t$ 携带误差 $\sigma_t \delta/\alpha_t$，而由带误差 $\delta$ 的干净点预测导出的噪声携带误差 $\alpha_t \delta/\sigma_t$。两者各在路径的哪一端被放大？
    1. 证明在余弦路径上，速度目标等于 $\mathbf{v}$-目标的 $\pi/2$ 倍（因此 $\mathbf{v}$-预测即速度预测），且由噪声预测导出的速度携带误差 $\pi\delta/(2\alpha_t)$。哪些参数化能在路径两端都保持误差有界？
    1. :numref:`tab_mdl-score-noise-velocity` 中的换算对任意数据都成立。在余弦路径的 $t = 0.4$ 处，在混合分布 $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$ 上数值验证 :eqref:`eq_mdl-score-velocity`：在一组网格点 $x$ 上，分别按各分量后验概率加权计算 $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$ 的后验均值，以及由加噪混合分布的分数换算边缘速度，两者应在舍入误差内一致。当混合权重改为 $0.8$ 与 $0.2$ 时，计算中哪些数值会变，哪些不变？
   :exlabel:`ex_mdl-flow-matching-transport-target-conditioning`

<!--en:9d04625d-->
1. **重流保持边缘分布且可能停滞**。
    1. 针对条件分布为点质量的直线路径，详细证明重流命题的第 (i) 部分。对紧支光滑检验函数 $\varphi$，证明 $\frac{d}{dt}\mathbb{E}\,\varphi(\mathbf{X}_t) = \mathbb{E}\big[\nabla\varphi(\mathbf{X}_t) \cdot \mathbf{u}_t(\mathbf{X}_t)\big]$，即弱形式的连续性方程。证明中何处用到了重期望性质，何处用到了利普希茨假设？
    1. 记 $\pi_k$ 为经过 $k$ 轮重流后的配对。证明 $\mathbb{E}_{\pi_k}\|\mathbf{x}_1 - \mathbf{x}_0\|^2$ 单调不增且以 $W_2^2$ 为下界，因而必收敛。
    1. 证明若一轮重流没有改变配对（$\pi_{k+1} = \pi_k$），则 $\pi_k$ 的损失下界 $C = 0$。指明一维中的不动点。
    1. 在二维中，将每个 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与 $\mathbf{R}\mathbf{x}_0$ 配对（其中 $\mathbf{R}$ 为四分之一圈旋转矩阵）。证明线段 $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ 永不相交（矩阵特征值为 $(1 - t) \pm \mathrm{i}\, t$，对一切 $t$ 均可逆），从而 $C = 0$、重流不做任何改变，而其代价 $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ 远高于 $W_2^2 = 0$。对哪些矩阵 $\mathbf{A}$，线性映射 $\mathbf{x} \mapsto \mathbf{A}\mathbf{x}$ 是凸函数的梯度，从而构成 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 与其像之间的最优配对？
   :exlabel:`ex_mdl-flow-matching-transport-reflow-fixed-points`

<!--en:c6fa5d85-->
1. [code] **流匹配模型的随机采样器**。●
    1. 在直线路径 $\alpha_t = 1 - t$、$\sigma_t = t$ 上，反解 :eqref:`eq_mdl-score-velocity` 得 $\nabla \log p_t(\mathbf{x}) = -\big(\mathbf{x} + (1 - t)\, \mathbf{u}_t(\mathbf{x})\big)/t$。
    1. 证明对任意 $g \ge 0$，由反向时间布朗运动 $\bar{\mathbf{W}}$ 驱动、从 $t = 1$ 积分至 $t = 0$ 的 SDE $d\mathbf{X} = \big[\mathbf{u}_t(\mathbf{X}) - \tfrac12 g^2 \nabla \log p_t(\mathbf{X})\big] dt + g\, d\bar{\mathbf{W}}$ 具有相同的边缘分布 $p_t$。作代换 $\tau = 1 - t$，写出关于 $\tau$ 的福克–普朗克方程并利用 $\nabla \cdot (p \nabla \log p) = \Delta p$。为何分数项在此带负号？可见训练好的速度场同样定义了一整族随机采样器。
    1. 在训练好的双月速度场上，用欧拉–丸山法实现该采样器，取 $g \in \{0, \tfrac12, 1\}$ 与 $K \in \{8, 32, 128\}$ 步。由于分数在 $t = 0$ 处奇异，仅在 $t = 1, 1 - 1/K, \ldots, 1/K$ 处求值分数，并报告每次运行的平方能量距离。要达到给定质量，哪个 $g$ 所需步数最少？在 $K = 8$ 时加入噪声有帮助吗？
    1. 在重流速度场上重复上述实验。从轨迹笔直性的角度解释，为何没有任何单步随机采样能媲美其单步确定性采样。
   :exlabel:`ex_mdl-flow-matching-transport-stochastic-sampler`

<!--en:8d978bc2-->
[讨论](https://d2l.discourse.group/t/36869)

<!--en:de8e941a-->
流匹配、矫正流与最优传输<br>**概率路径 · 条件流匹配 · 分数–速度词典 · 重流（Reflow） · Wasserstein 最优传输**

<!--en:b6ff0af8-->
::: {.slide title="为何扩散采样器需要这么多步？"}

<!--en:e02fdbdc-->
[研究动机]{.kicker}

<!--en:4e7e144b-->
- **弯曲的扩散路径**：继承自 OU / VP-SDE 加噪的概率流 ODE 轨迹随时间弯曲。在本节混合分布上，超过 $90\%$ 的路径长度挤在 $t = 0.5$ 以下，求解器需要 20–50 步才能跟住它们。

<!--en:d758b261-->
- **笔直恒速的理想**：若粒子沿互不相交的直线 $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1$ 运动（$\dot{\mathbf{x}}_t = \mathbf{x}_1 - \mathbf{x}_0$），**单步**欧拉法（$h = 1$）即可 $100\%$ 精确到达。

<!--en:30fadf6b-->
- **流匹配范式**：直接规定 $p_t$，并用最小二乘将 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 回归到逐样本速度上。

<!--en:b1b57b59-->
::: {.slide title="时间约定：数据在 t = 0，噪声在 t = 1"}

<!--en:50236848-->
[全章统一时钟]{.kicker}

<!--en:ccf7df02-->
为了在完全相同的基准上比较基于分数的扩散（§{sec_mdl-score-matching-diffusion-flow}）与流匹配（§{sec_mdl-flow-matching-transport}），本书全程保持**统一时钟**：数据 $\mathbf{x}_0 \sim p_0$ 在 $t = 0$，标准高斯噪声 $\mathbf{x}_1 = \boldsymbol{\epsilon} \sim p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 在 $t = 1$。

<!--en:230e31fe-->
- **采样从 $t = 1$ 积分至 $t = 0$**：速度 $\mathbf{u}_t(\mathbf{x})$ 指向前向加噪方向（$t: 0 \to 1$），因此生成欧拉步减去 $\Delta t\,\mathbf{u}_t(\mathbf{x})$。

<!--en:ea5879c0-->
- **换算流匹配论文**：将噪声放在 $t = 0$、数据放在 $t = 1$ 的文献只需替换 $t \mapsto 1 - t$、互换 $(\mathbf{x}_0, \mathbf{x}_1)$ 并将速度反号 $\mathbf{u} \mapsto -\mathbf{u}$ 即可转换。

<!--en:46f0cd6c-->
::: {.slide title="概率路径与边缘速度场"}

<!--en:49a0efea-->
[流匹配提法]{.kicker}

<!--en:ead67c6c-->
若速度场 $\mathbf{u}_t: \mathbb{R}^d \to \mathbb{R}^d$ 与连接 $p_0$ 和 $p_1$ 的概率路径 $(p_t)_{t \in [0, 1]}$ 共同满足连续性方程 $\partial_t p_t + \nabla \cdot (p_t\,\mathbf{u}_t) = 0$，则称该速度场**实现**该路径。当 $p_0$ 仅通过样本已知时，如何构造 $(p_t, \mathbf{u}_t)$？

<!--en:483186a9-->
- **用条件概率团拼装 $p_t$**：设条件变量 $\mathbf{z} \sim q$（单个干净数据点 $\mathbf{x}_0$ 或配对 $(\mathbf{x}_0, \mathbf{x}_1)$），选定满足 $\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla\cdot\big(p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\big)$ 的易处理条件密度 $p_t(\mathbf{x} \mid \mathbf{z})$ 及其已知速度 $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$。

<!--en:d5ed02ce-->
- **命题（边缘速度即后验均值）**：混合密度 $p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z}$ 与**边缘速度**共同满足连续性方程 $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$：
  $$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\!\left[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \,\middle|\, \mathbf{x}_t = \mathbf{x}\right] = \int \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\,\frac{p_t(\mathbf{x} \mid \mathbf{z})\,q(\mathbf{z})}{p_t(\mathbf{x})}\,d\mathbf{z}$$

<!--en:2b3c177e-->
- **一行证明**：积分号下求导得 $\partial_t p_t(\mathbf{x}) = -\nabla\cdot\int p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z} = -\nabla\cdot\big(p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})\big)$。

<!--en:c630b1e8-->
::: {.slide title="条件流匹配（CFM）定理"}

<!--en:43edd1f9-->
[无模拟训练]{.kicker}

<!--en:4b266ef8-->
由于边缘速度即后验均值 $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}]$，回归引理将边缘目标与条件目标联系起来，两者仅差一个常数下界 $C$：

<!--en:8576d6b7-->
- **交叉方差下界 $C$**：$C = \mathbb{E}[\operatorname{Var}(\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t)]$ 等于零（$C = 0$）当且仅当不同样本路径永不相交。

<!--en:09cb8b65-->
::: {.slide title="高斯路径上的分数–速度词典"}

<!--en:42c84e26-->
[统一扩散与流匹配]{.kicker}

<!--en:e794630f-->
在任意高斯路径 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$ 上，分数 $\mathbf{s}$、噪声 $\hat{\boldsymbol{\epsilon}}$、干净点 $\hat{\mathbf{x}}_0$ 与速度 $\mathbf{u}_t$ 彼此之间均为仿射换算：

<!--en:deb85976-->
- **同一个后验均值**：学习 $\mathbf{s}_{\boldsymbol{\theta}}$、$\hat{\boldsymbol{\epsilon}} = -\sigma_t\mathbf{s}$、$\hat{\mathbf{x}}_0 = (\mathbf{x} + \sigma_t^2\mathbf{s})/\alpha_t$ 或 $\mathbf{u}_{\boldsymbol{\theta}}$，底层训练的都是完全相同的条件期望。

<!--en:06c1d693-->
::: {.slide title="闭式算例：±2 处的两点分布"}

<!--en:9dc306cb-->
[解析流匹配]{.kicker}

<!--en:fc682c88-->
取两个数据点 $x_0 \in \{-a, +a\}$（$a = 2$，各以 $\frac{1}{2}$ 概率出现），与噪声 $\epsilon \sim \mathcal{N}(0, 1)$ **独立**配对，沿直线路径 $x_t = (1 - t)x_0 + t\epsilon$（$\dot{x}_t = \epsilon - x_0 = \frac{x_t - x_0}{t}$）运动：

<!--en:c37df62b-->
- **精确边缘速度**：由贝叶斯法则，$\mathbb{E}[x_0 \mid x_t = x] = a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)$，得：
  $$u_t(x) = \frac{x - a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)}{t}$$

<!--en:7442a4e5-->
- **较晚的分叉决策（$t^* = 2\sqrt{2} - 2 \approx 0.83$）**：原点处斜率为 $\partial_x u_t(0) = \frac{1}{t}\big(1 - \frac{(1-t)a^2}{t^2}\big)$。从 $t = 1$ 降至 $t^* = 0.83$ 时，$\partial_x u_t(0) > 0$ 将粒子拉*向* $x = 0$；唯有降到 $t^* = 0.83$ 以下时，原点才将粒子推向 $\pm 2$。

<!--en:974f7053-->
::: {.slide title="为何一步欧拉法将独立配对全部坍缩到 0"}

<!--en:b1785a1c-->
[单步坍缩]{.kicker}

<!--en:a6025d39-->
在 $t = 1$ 处，噪声抽样 $\mathbf{x}_1 = \boldsymbol{\epsilon}$ 不含关于其独立数据搭档 $\mathbf{x}_0$ 的任何信息，因此 $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_1 = \mathbf{x}] = \mathbb{E}[\mathbf{x}_0]$ 且 $\mathbf{u}_1(\mathbf{x}) = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$。于是从 $t = 1$ 到 $t = 0$ 的长度为 $1$ 的单步欧拉法把**每个**样本都映到了数据均值 $\mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\mathbf{x}_0] = \mathbf{0}$：

<!--en:ac4adb7a-->
::: {.slide title="矫正流：会相交的直线段"}

<!--en:3d6d655b-->
[为何边缘流会弯曲]{.kicker}

<!--en:6b62505a-->
**矫正流**沿恒速直线段 $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$ 配对 $\mathbf{x}_0 \sim p_0$ 与 $\boldsymbol{\epsilon} \sim p_1$，并用最小二乘将 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ 回归到常差值 $\boldsymbol{\epsilon} - \mathbf{x}_0$：

<!--en:96f0d904-->
- **相交的线段 vs. 不相交的 ODE 流**：当两条直线段 $(\mathbf{x}_0, \boldsymbol{\epsilon})$ 与 $(\mathbf{x}_0', \boldsymbol{\epsilon}')$ 在 $(\mathbf{x}, t)$ 处相交时，它们要求两个不同的速度。

<!--en:fc2ebf4f-->
- **取平均导致弯曲**：边缘场 $\mathbf{u}_t(\mathbf{x})$ 对相交速度取平均。由于利普希茨 ODE 过每一点只有唯一轨迹，积分路径无法相交——它们只能**彼此拐开**并互换终点。

<!--en:3cc041e9-->
::: {.slide title="双月基准与平方能量距离"}

<!--en:8c0c25b7-->
[评估二维样本质量]{.kicker}

<!--en:48748b9e-->
为在 $\mathbb{R}^2$ 中评测流匹配，我们将双月分布的 $8{,}192$ 个训练点标准化，并用**平方能量距离**度量其与 $2{,}048$ 个留出点之间的分布距离：

<!--en:4d073528-->
- **指标校准**：来自真实数据分布的两批独立 $2{,}048$ 样本得分在零的千分之几以内；而把所有样本坍缩到数据均值 $\mathbf{0}$（精确独立场一步欧拉的结果）得分 $\approx 0.9$。

<!--en:40f3d9ed-->
::: {.slide title="训练前预测 CFM 损失下界"}

<!--en:59d9b795-->
[交叉方差下界]{.kicker}

<!--en:87bead3e-->
在训练任何神经网络之前，我们可以通过在 $8{,}192$ 个训练点上平均 $\mathbf{x}_0$ 的后验方差，算出精确的每坐标不可约 CFM 损失下界 $C = \frac{1}{2}\mathbb{E}_{t, \mathbf{x}_t}\big[\operatorname{Var}(\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_t)\big]$：

<!--en:9116056d-->
- **近 70% 的目标总方差都是下界**：由于双月与 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 之间的独立直线段大量交叉，每坐标 $2.00$ 的总目标二阶矩中有 $C \approx 1.37$ 是不可约的交叉分歧。

<!--en:c6f89555-->
::: {.slide title="在独立样本对上训练矫正流"}

<!--en:7767e746-->
[抵达交叉平台]{.kicker}

<!--en:e8475b34-->
用 Adam 与余弦学习率衰减在 $10{,}000$ 个批次（每批 $2{,}048$ 对独立 $(\mathbf{x}_0, \boldsymbol{\epsilon})$）上训练两层隐藏层（每层 256 单元）的 `tanh` MLP：

<!--en:bb537e50-->
- **为何 $1.4$ 的损失反而是好拟合**：由 CFM 定理，$\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$。网络终态损失 $\approx 1.40$ 仅比总体下界 $C \approx 1.37$ 高出百分之几，意味着每坐标 $\mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) \approx 0.03$。

<!--en:12e273c9-->
::: {.slide title="双月分布上采样质量随欧拉步数的变化"}

<!--en:86481fc6-->
[离散化误差 vs. 向量场误差]{.kicker}

<!--en:69b78d3c-->
在 $2{,}048$ 个噪声点上以 $K \in \{1, 2, 4, 8, 16, 32, 64\}$ 步欧拉法将学得速度场 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 从 $t = 1$ 反向积分至 $t = 0$：

<!--en:8d70307b-->
- **单步坍缩（$K = 1$，$\mathcal{E}^2 \approx 0.7$）**：重现了理论上向数据均值 $\mathbf{0}$ 的坍缩。

<!--en:03452278-->
- **弯曲代价（$K = 16\text{–}32$，$\mathcal{E}^2 \le 0.01$）**：跟随独立配对诱发的弯曲轨迹需要每个样本 16–32 次网络求值。

<!--en:eccfed89-->
::: {.slide title="可视化双月分布上 1、2、8 与 32 步欧拉采样"}

<!--en:f84d987b-->
[求解器误差 vs. 网络误差]{.kicker}

<!--en:8bc0d1c0-->
绘出不同步数下的生成点云，将求解器的离散化误差与网络的逼近误差清晰分离：

<!--en:370ccd58-->
将步数从 $K = 1$ 增至 $K = 8$ 把均值团块展开成两个月牙，$K = 32$ 清除了散落其间的大多数点（消除欧拉截断误差）。而 $K = 32$ 时月牙略厚及少量杂点不会随步数增加而消失：它们源于超出下界 $C$ 的 $\approx 0.03$ 超额回归损失。

<!--en:bae04127-->
::: {.slide title="重流：通过模型重新配对拉直流"}

<!--en:8bda1188-->
[矫正流重新配对]{.kicker}

<!--en:1788e907-->
**重流**（Reflow）从噪声 $\mathbf{Z}_1 = \mathbf{X}_1 \sim p_1$ 将训练好的 ODE 积分至 $t = 0$ 得到确定性样本对 $(\mathbf{Z}_0, \mathbf{Z}_1)$，再在它们的直线弦上重新训练：

<!--en:8763b38d-->
- **边缘保持与代价下降**：对时间与后验 $\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]$ 应用 Jensen 不等式，保证凸传输代价下降并消除线段交叉（$C \to 0$）。

<!--en:4e998bd2-->
::: {.slide title="一轮重流将损失从 1.4 降至 0.001 以下"}

<!--en:c2b6acda-->
[消除线段交叉]{.kicker}

<!--en:2bd0eb15-->
用第一个网络积分 $32$ 步欧拉生成 $8{,}192$ 对耦合样本 $(\hat{\mathbf{x}}_0(\boldsymbol{\epsilon}), \boldsymbol{\epsilon})$，并在这些重新配对的终点上用完全相同的架构重新训练：

<!--en:2aa9d14e-->
- **交叉下界消失**：由于确定性 ODE 流的轨迹永不相交，连接 $\boldsymbol{\epsilon}$ 与 $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ 的直线弦在时空中几乎不再交叉，将训练损失下界从 $1.37$ 骤降至 $0.001$ 以下。

<!--en:9ba6ce66-->
::: {.slide title="一轮重流后，1 步即可媲美 32 步"}

<!--en:b060e29e-->
[双月上的重流实测]{.kicker}

<!--en:1e5e5c14-->
在 $K \in \{1, 2, 32\}$ 欧拉步及样本对位移代价上对比原始网络与重流网络：

<!--en:1bb33926-->
- **测试时 32 倍加速**：重流网络的**单步欧拉法**即取得与原始模型 $32$ 步相同的平方能量距离（$\le 0.002$，度量分辨率），同时样本对均方长度下降约 $13\times$（$\approx 4.0 \to \approx 0.3$，远低于理论界 $4.00 - 2.75 = 1.25$）。

<!--en:d7a8fb2c-->
::: {.slide title="通过弦偏离度量轨迹笔直度"}

<!--en:3db9fce9-->
[几何拉直]{.kicker}

<!--en:fb969edc-->
$32$ 步 ODE 轨迹偏离连接其噪声起点 $\mathbf{Z}_1$ 与生成数据终点 $\mathbf{Z}_0$ 的直线段（弦）有多远？

<!--en:7afeeb92-->
- **轨迹笔直约 50 倍**：原始轨迹先向原点 $\mathbf{0}$ 弯折再转向双月（平均弦偏离 $0.25$），而重流轨迹几乎沿直线前进（平均弦偏离 $\approx 0.005$）。

<!--en:cd92c348-->
::: {.slide title="最优传输、Wasserstein 距离与旋转"}

<!--en:a240bc11-->
[静态耦合与动态耦合]{.kicker}

<!--en:c50b132c-->
**耦合** $\pi \in \Pi(p_0, p_1)$ 是以 $p_0$ 与 $p_1$ 为边缘分布的联合分布，平方 **2-Wasserstein 距离**是所有耦合中的最小均方位移：

<!--en:af709b4f-->
- **一维单调排序 vs. 二维四分之一圈旋转木马**：在一维中，无交叉保序即足以最优（对 $m=0, s=2$，$W_2^2(\mathcal{N}(0, 1), \mathcal{N}(m, s^2)) = m^2 + (s - 1)^2 = 1$，对比独立配对的 $5$）。

<!--en:88bed06c-->
- **为何在 $\mathbb{R}^d$（$d \ge 2$）中无交叉还不够**：将 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与其 $90^\circ$ 旋转 $\mathbf{R}\mathbf{x}_0$ 配对产生永不相交的直线段 $((1-t)\mathbf{I} + t\mathbf{R})\mathbf{x}_0$（$C = 0$，重流的不动点），但代价 $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$，而 $W_2^2 = 0$。由 **Brenier 定理**，最优映射必须是凸函数的梯度 $\nabla\psi$（对称雅可比矩阵），而 $\mathbf{R} \ne \mathbf{R}^\top$ 具有旋度。

<!--en:95acb3f1-->
::: {.slide title="定理：动态最优传输（Benamou–Brenier）"}

<!--en:1cd6fdda-->
[动能下界]{.kicker}

<!--en:c914b350-->
静态 Wasserstein 距离 $W_2^2(p_0, p_1)$ 与流匹配所学习的连续速度场 $\mathbf{u}_t(\mathbf{x})$ 之间有何联系？

<!--en:d9071ba9-->
**定理（Benamou–Brenier，2000）**：在所有满足连续性方程 $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ 且连接 $p_0$ 与 $p_1$ 的容许对 $(p_t, \mathbf{u}_t)$ 中，最小**动能**恰好等于 $W_2^2(p_0, p_1)$：
$$W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \int_{\mathbb{R}^d} \|\mathbf{u}_t(\mathbf{x})\|^2\,p_t(\mathbf{x})\,d\mathbf{x}\,dt$$
并由沿恒速直线搬运最优 Brenier 耦合 $\pi^\star$ 的每对 $(\mathbf{x}_0, \mathbf{x}_1)$ 达到（$C = 0$，仅需 $1$ 步欧拉即精确）。

<!--en:687e3afa-->
::: {.slide title="等预算下求解器阶数 vs. 时间网格布置"}

<!--en:f1752f58-->
[概率流 ODE 上的欧拉 vs. Heun]{.kicker}

<!--en:79c06b55-->
在 $10$ 至 $80$ 次函数求值（NFE）的紧凑预算下对弯曲的概率流 ODE 采样时，二阶 **Heun**（$2$ NFE/步）一定胜过一阶 **欧拉**（$1$ NFE/步）吗？

<!--en:14aecf94-->
- **网格敏感性**：在**均匀网格**上，欧拉在 10 与 20 NFE 时反超 Heun；而在向数据端 $t = 0$ 加密的**平方网格** $t_k = (1 - k/K)^2$ 上，Heun 在所有预算下全胜，并将 10-NFE 误差降至约 $0.034$。

<!--en:773d83c4-->
::: {.slide title="为何欧拉在均匀网格上领先：误差抵消" layout="tall-output"}

<!--en:d30a4c4f-->
[诊断步误差]{.kicker}

<!--en:e721b421-->
将终点误差分解为传递至 $t = 0$ 的带符号步贡献 $c_k$，可揭示网格布置与求解器阶数的交互：

<!--en:550e3d76-->
- **大部分位移发生在后期**：路径的 $>90\%$ 长度位于 $t = 0.5$ 以下；$t = 1$ 附近分布几乎是 $\mathcal{N}(0, 1)$，因此均匀步把一半 NFE 预算花在了 $t = 0.5$ 以上 $<10\%$ 的路程上。

<!--en:264a8207-->
- **偶发的符号抵消**：欧拉的绝对步误差 $\sum_k |c_k|$ 在两套网格上都达到 Heun 的约 $2\times$ 以上，但在均匀网格上异号误差抵消了 $88\%$（留存比例 $0.12$）。将步长向 $t = 0$ 加密后，Heun 的 $O(h^2)$ 精度便占据主导。

<!--en:774f5804-->
::: {.slide title="概念检验：流匹配、重流与最优传输"}

<!--en:26a317d8-->
[检验理解]{.kicker}

<!--en:250ced7e-->
检验你对条件流匹配、重流与最优传输的理解：

<!--en:20923ef6-->
1. **独立配对下的一步欧拉**：对 $\mathbb{R}^d$ 中均值为 $\boldsymbol{\mu} = (3, -1)$ 的数据集，将其与 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 独立配对并沿 $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$ 连接。用精确边缘速度 $\mathbf{u}_1(\mathbf{x})$ 从 $t = 1$ 到 $t = 0$ 走单步欧拉，会把每个噪声点送到哪里？

<!--en:10a07107-->
2. **一维重流的最优性**：对一维数据 $p_0$ 与高斯噪声 $p_1$，为何**一轮**精确重流总能直达精确的 $W_2$-最优传输耦合且损失下界 $C = 0$？

<!--en:57f423aa-->
3. **二维重流的不动点**：举出一个 $p_0 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 之间的二维耦合，其直线段永不相交（$C = 0$，因此重流不会改变它），但传输代价严格大于 $W_2^2(p_0, p_1) = 0$。

<!--en:fa6dac62-->
::: {.slide title="概念检验：流匹配、重流与最优传输（续）"}

<!--en:26a317d8-2-->
[检验理解]{.kicker}

<!--en:557b98b6-->
**解答**：

<!--en:0c1d6ab0-->
1. 在 $t = 1$ 处，$\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0] = \mathbf{x} - \boldsymbol{\mu}$。单步欧拉 $\mathbf{x} - 1 \cdot \mathbf{u}_1(\mathbf{x}) = \boldsymbol{\mu} = (3, -1)$ 将每个点全部坍缩到数据均值。

<!--en:daf4f6b1-->
2. 在一维中，利普希茨 ODE 的轨迹不能相交，因此流映射 $\Phi_{1 \to 0}$ 严格递增（单调）。一维中唯一的单调映射就是分位数排序耦合，它是凸函数的梯度，最小化一切凸传输代价（$W_2^2$）。

<!--en:652cb388-->
3. $90^\circ$ 旋转配对 $\mathbf{x}_1 = \mathbf{R}\mathbf{x}_0$（其中 $\mathbf{R} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$）：矩阵 $(1-t)\mathbf{I} + t\mathbf{R}$ 对所有 $t \in [0, 1]$ 均可逆（特征值 $(1-t) \pm \mathrm{i}t \ne 0$），因此线段永不相交（$C = 0$），但 $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4 > W_2^2 = 0$。

<!--en:12176db9-->
::: {.slide title="小结：流匹配、重流与最优传输"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:f500b488-->
| 概念 / 定理 | 数学形式 | 生成建模与系统角色 |

<!--en:2afa6355-->
| **边缘速度** | $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\big[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}\big]$ | 逐样本速度的后验均值，满足 $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ |

<!--en:8fcff639-->
| **CFM 定理** | $\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$ | 无需模拟即可用最小二乘训练 $\mathbf{u}_{\boldsymbol{\theta}}$；下界 $C$ 度量路径交叉 |

<!--en:dc2082bc-->
| **分数–速度恒等式** | $\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\mathbf{x} - (\sigma_t\dot{\sigma}_t - \sigma_t^2\frac{\dot{\alpha}_t}{\alpha_t})\nabla\log p_t$ | 无需重训即可将任意扩散噪声/分数预测器转换为流速度 |

<!--en:249131f9-->
| **矫正流与重流** | $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$，重配对 $(\mathbf{Z}_0, \mathbf{Z}_1)$ | 消除交叉（$C \to 0$），降低代价 $\mathbb{E}\,c(\mathbf{Z}_1 - \mathbf{Z}_0)$，实现单步欧拉生成 |

<!--en:75e8328f-->
| **Benamou–Brenier 定理** | $W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \mathbb{E}_{p_t}\|\mathbf{u}_t\|^2\,dt$ | 最小动能等于 $W_2^2$，由恒速直线 Brenier 映射达到 |
