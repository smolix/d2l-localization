<!--en:a7b5ef60-->
# 高斯路径：扩散与流匹配

<!--en:e59b98e2-->
如 :numref:`sec_diffusion-denoising` 所示，单一噪声水平 $\sigma$ 无法兼顾混合与锐利生成：在小 $\sigma$ 下，Langevin 链被困在初始模式中；而在大 $\sigma$ 下，链虽能跨模式混合，却只能采样高度模糊的密度。解决之道是沿一条连续的*高斯路径* $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，将 $t = 0$ 处的数据分布与 $t = 1$ 处的单位高斯分布连接起来，再从高噪声一路走到零噪声。

<!--en:43450d3c-->
去噪扩散概率模型（DDPM）:cite:`ho2020denoising`、基于分数的模型 :cite:`song2019generative,song2021score` 以及流匹配 :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023`，都是通过最小二乘回归在全部噪声水平 $t \in [0, 1]$ 上训练单个时间条件网络。由于所有常见训练目标（干净点 $\mathbf{x}_0$、噪声 $\boldsymbol\epsilon$、分数 $\nabla \log p_t(\mathbf{x}_t)$、速度 $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ 以及角速度 $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$）均为 $\mathbf{x}_t$ 与后验均值 $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 的仿射函数，按其中任意一个目标训练出的网络都能直接决定其余全部目标。本节定义标准高斯路径及其共享的对数信噪比（log-SNR）时钟，在精确分数上验证退火 Langevin 采样，推导条件流匹配与目标换算字典，并在三峰混合分布上对照精确损失下界检验我们训练的网络。

<!--en:117b7e12-->
## 从数据到噪声的路径

<!--en:3c6efd83-->
要遍历所有噪声水平，需要把这些水平排成序列，并用时间参数加以标记。

<!--en:253436b9-->
### 信号、噪声与对数信噪比

<!--en:befcb7b0-->
上一节的加噪点 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 一旦让 $\sigma$ 随时间增长，就成为一条路径。该路径保持数据尺度不变，仅令噪声不断增大直至数据可忽略不计。其方差无界增长，因此称为*方差爆炸*（VE）路径。该路径上的网络面对的输入尺度随噪声剧烈增长——同一套权重既要处理量级为 1 的输入，在 Song 与 Ermon 的 CIFAR-10 图像模型中又要处理五十倍大的输入。因此大多数模型会在噪声增大的同时收缩数据，使所有输入保持接近单位尺度。一条*高斯路径*是定义在 $t \in [0, 1]$ 上的一对函数 $\alpha_t$ 与 $\sigma_t$，由它们定义加噪点

<!--en:cef8d225-->
起点为 $(\alpha_0, \sigma_0) = (1, 0)$。与 VE 路径不同，常用的两条路径均终止于（或近似终止于）纯噪声 $(\alpha_1, \sigma_1) = (0, 1)$。

<!--en:8c9c9e7e-->
DDPM :cite:`ho2020denoising` 的*保方差*（VP）路径保持 $\alpha_t^2 + \sigma_t^2 = 1$，使单位方差的数据始终维持单位方差。从 $\beta_{\min} = 0.1$ 线性增长至 $\beta_{\max} = 20$ 的速率 $\beta(t) = \beta_{\min} + (\beta_{\max} - \beta_{\min})\, t$ 决定它遗忘数据的快慢。在每个瞬间 $dt$，信号损失比例为 $\beta(t)\, dt$ 的方差，因此幸存信号比例等于速率积分之负的指数：

<!--en:ab10fa46-->
$0.1$ 与 $20$ 并非随意选取。它们正是 DDPM 的首步与末步方差 $10^{-4}$ 与 $0.02$ 乘以其 $1{,}000$ 步的结果，下一小节将说明离散步长如何化为连续速率。在路径终点 $\bar\alpha_1 = e^{-10.05} \approx 4 \cdot 10^{-5}$，对任何应用而言都已足够接近纯噪声。随时间追踪，VP 路径上的单个点执行的是时钟不断加速的 Ornstein–Uhlenbeck 过程——一种向原点拉回的随机游走（:numref:`sec_mdl-ornstein-uhlenbeck`）：拉力与噪声方差均按 $\beta(t)$ 缩放，终点处是起点处的两百倍。

<!--en:163cbdaa-->
流匹配与校正流 :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` 的*线性*路径在每个干净点与噪声之间连一条直线：

<!--en:8c23b723-->
它是精确终止于纯噪声的最简路径，每个样本沿直线匀速运动。正是这种简洁性使它成为本章默认模型以及 2024 年以来众多图像生成器的首选路径 :cite:`Esser.Kulal.Blattmann.ea.2024`。

<!--en:f286d3e4-->
两条路径在各自不同时刻何时向去噪器传达相同信息？去噪器能从 $\mathbf{x}_t$ 推断的内容仅取决于信噪比，记为*对数信噪比*（log-SNR）$\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$。原因很简单：将加噪点乘以 $c = 1/(\alpha_t + \sigma_t)$，则 $c\alpha_t \mathbf{x}_0 + c\sigma_t \boldsymbol\epsilon$ 的系数之和为 1，所得即为线性路径在时刻 $\sigma_t/(\alpha_t + \sigma_t)$ 上具有相同信噪比的点。乘以已知常数不损失任何信息，因此重缩放后的点与 $\mathbf{x}_t$ 携带完全相同的信息。

<!--en:3f7ff6f1-->
于是，在相同 $\lambda$ 时刻读取两条路径会得到关于干净点的相同信息，对数信噪比因此成为所有路径共享的时钟。它从数据处的 $+\infty$ 一直降至纯噪声处的 $-\infty$。线性路径覆盖整个区间，VP 路径则止步于 $\lambda = -10$ 附近。选择路径本质上就是选择此时钟走动的快慢，从而决定训练与采样把时间分配在何处。

<!--en:ae0b988f-->
`GaussianPath` 保存 $\alpha_t$ 与 $\sigma_t$，计算对数信噪比并抽取 $\mathbf{x}_t$。其构造函数可创建 VP 路径、线性路径以及下文即将介绍的第三条路径——余弦路径。

<!--en:fb556c3a-->
在 $t = 0.5$ 处，线性路径的信号与噪声各占一半，即 $\lambda = 0$。此时 VP 路径走到哪里了？

<!--en:8dc7e12e-->
时间刚过半，VP 路径就已几乎全是噪声（$\alpha = 0.28$，$\lambda \approx -2.5$）；到 $t = 0.9$ 时，它只保留了 2% 的信号，而线性路径还保留着 10%。它在 $t = 0.26$ 附近就越过 $\lambda = 0$，因此将四分之三的时间花在了噪声主导的区域（:numref:`fig_diffusion-paths`）。

<!--en:247b1a8c-->
![同一时钟上的两条高斯路径。（a）保方差路径（$\beta(t)$ 从 $0.1$ 升至 $20$）与线性路径的信号系数 $\alpha_t$（实线）和噪声系数 $\sigma_t$（虚线）。（b）二者的对数信噪比 $\lambda_t$（截断至 $[-10, 10]$）。保方差路径更早进入高噪声区。](../img/mdl-diffusion-paths.svg)

<!--en:0828cb12-->
对于小尺寸图像，这种分配颇为浪费。:citet:`Nichol.Dhariwal.2021` 观察到，在边长为 $32$ 和 $64$ 像素的图像上，DDPM 调度的最后一段几乎毫无贡献，因为图像早在 $t = 1$ 之前就已彻底淹没。他们提出的*余弦路径*取 $\alpha_t = \cos\frac{\pi t}{2}$（在数据端带微小偏移）与 $\sigma_t = \sin\frac{\pi t}{2}$。它同样是保方差路径，但其 $\bar\alpha_t$ 在中段近乎线性下降而在两端变化平缓，从而减少花在图像已完全消失区域的时间。

<!--en:d3d09605-->
::: {.callout-important title="时钟约定"}

<!--en:3405696a-->
全书始终将数据置于 $t = 0$、噪声置于 $t = 1$，所有采样器均从 $t = 1$ 向下积分至 $0$。流匹配论文往往反转时间（:numref:`fig_mdl-dyn-time-conventions`）：将其 $t$ 换为 $1 - t$，将其噪声 $\mathbf{x}_0$ 读作本书的 $\boldsymbol\epsilon$、数据 $\mathbf{x}_1$ 读作本书的 $\mathbf{x}_0$，并将每个速度取反即可。

<!--en:d41b94e3-->
不同扩散论文对同一批物理量使用了多种记号。:numref:`tab_diffusion-notation` 供随时查阅：它汇总了本章自此沿用的符号及其在文献中的常见写法。初读时可先跳过，待阅读论文遇到记号差异时再回头对照。

<!--en:4c3b244e-->
:扩散模型一章的符号约定。后续各节会在需要时补充少量专用符号。

<!--en:2b476dec-->
| 符号 | 含义 | 论文常见写法 |

<!--en:def4f6de-->
| $t \in [0, 1]$ | 沿路径的时间：数据在 $0$，噪声在 $1$ | 流匹配中数据在 $t = 1$；DDPM 中为整数步 |

<!--en:d072ade3-->
| $\mathbf{x}_0$、$\boldsymbol\epsilon$、$\mathbf{x}_t$ | 干净点、标准高斯噪声、加噪点 | 流匹配中 $\mathbf{x}_1$ 表示数据、$\mathbf{x}_0$ 表示噪声 |

<!--en:088543ae-->
| $\alpha_t$、$\sigma_t$ | 路径的信号系数与噪声系数 | DDPM 中为 $\sqrt{\bar\alpha_t}$、$\sqrt{1 - \bar\alpha_t}$（其 $\alpha_t$ 为 $1 - \beta_t$） |

<!--en:18f265d1-->
| $\bar\alpha_t = \alpha_t^2$、$\beta(t)$ | VP 路径的信号系数平方及其速率 | |

<!--en:14ea50d1-->
| $k$、$T$、$\beta_k$ | DDPM 链的步号、总步数、第 $k$ 步加入的方差 | 用 $t$ 表示 $k$ |

<!--en:da3d49e5-->
| $\lambda_t$ | 对数信噪比，$\log(\alpha_t^2 / \sigma_t^2)$ | VDM 中记为 $-\gamma(t)$ |

<!--en:8a878b57-->
| $\sigma$、$\tilde\sigma_i$ | VE 路径的噪声水平；噪声阶梯的第 $i$ 级 | 用 $\sigma_i$ 表示 $\tilde\sigma_i$ |

<!--en:18056bbe-->
| $p_t$、$\nabla \log p_t$ | $\mathbf{x}_t$ 的密度及其分数 | |

<!--en:15afdbac-->
| $\hat{\mathbf{x}}_0$、$\hat{\boldsymbol\epsilon}$ | 给定 $\mathbf{x}_t$ 下 $\mathbf{x}_0$ 与 $\boldsymbol\epsilon$ 的后验均值；带下标 $\boldsymbol\theta$ 表示网络预测 | $D_{\boldsymbol\theta}$（去噪器）、$\boldsymbol\epsilon_{\boldsymbol\theta}$ |

<!--en:4b025bf8-->
| $\mathbf{u}_t$、$\mathbf{u}_{\boldsymbol\theta}$ | 路径的边缘速度；预测它的网络 | 流匹配中为 $u_t$、$v_t$，符号相反 |

<!--en:f4675ca1-->
| $\mathbf{v}$ | $\alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$，$\mathbf{v}$-预测的目标 | |

<!--en:37344ce8-->
| $\pi_k$、$\boldsymbol\mu_k$、$s$ | 混合分布各分量的权重、均值与标准差（此处 $k$ 索引分量） | |

<!--en:a14e6867-->
### DDPM 马尔可夫链

<!--en:ffadd2bb-->
VP 路径最初并非以连续路径提出。:citet:`ho2020denoising` 定义了一条由 $T$ 个小步组成的马尔可夫链，每步略微收缩当前点并加入一点噪声：

<!--en:e0b3ac0d-->
其中 $\boldsymbol\epsilon_k$ 为独立标准高斯噪声，步方差 $\beta_k \in (0, 1)$。每一步都将单位方差映射为单位方差；由于各步噪声相互独立且为高斯分布，连续 $k$ 步可合成为单次抽样：

<!--en:e5d22fe0-->
其中幸存信号等于迄今所有步骤因子的乘积（归纳证明见 :numref:`sec_mdl-ddpm-discretized-sde`）。正是这一闭式表达使训练过程无需模拟整条链：任意 $\mathbf{x}_k$ 只需从 $\mathbf{x}_0$ 做一次高斯抽样即可得到。

<!--en:212aee69-->
将各步置于时刻 $t_k = k/T$ 并取 $\beta_k = 1 - \bar\alpha_{t_k} / \bar\alpha_{t_{k-1}}$，连乘便逐项消去得到 $\bar\alpha_{t_k}$，整条链正是网格上的 VP 路径。在细网格上 $\beta_k \approx \beta(t_k)/T$，因此步方差与速率本是同一物理量，只是分别按每步与每单位时间计量。:numref:`fig_diffusion-forward-reverse` 展示了前向链以及生成时运行的逆向链。

<!--en:be27e92e-->
![扩散模型的图模型。前向过程（上）是从数据 $\mathbf{x}_0$ 到噪声 $\mathbf{x}_T$ 的固定高斯转移马尔可夫链；逆向过程（下）是由网络预测均值的可学习高斯转移链。](../img/mdl-diffusion-forward-reverse.svg)

<!--en:403f6572-->
`grid` 在从噪声到数据的均匀时间点上列出 $\alpha$ 与 $\sigma$，是本章采样器的默认网格。

<!--en:b92badcf-->
对于 $T = 1000$，我们的路径给出怎样的步方差？由 $\beta_k \approx \beta(t_k)/T$，首步应接近 $10^{-4}$，末步接近 $0.02$。由于网格从噪声端开始排列时间，其最前面的元素对应最后一步。

<!--en:ab9e594f-->
步方差从 $1.1 \cdot 10^{-4}$ 增至 $0.0198$，紧贴 Ho 等人从 $10^{-4}$ 到 $0.02$ 的线性调度。经过一千步后，原始数据仅余 $\sqrt{\bar\alpha_T} \approx 0.007$ 倍。

<!--en:4d881b37-->
### 跨越噪声水平退火

<!--en:465970f9-->
遍历多个噪声水平能否做到单一水平做不到的事？由于平滑混合分布的分数精确已知，我们可以在训练任何网络之前先沿上一节的 VE 路径测试这一想法。我们沿着从 $3$ 降至 $0.05$、按对数均匀分布的十级噪声*阶梯* $\tilde\sigma_i$，运行 :numref:`sec_diffusion-denoising` 中的 Langevin 更新 $\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\nabla \log p(\mathbf{x}) + \sqrt{h}\,\boldsymbol\xi$（每步使用新采高斯噪声 $\boldsymbol\xi$）。每一级在精确分数上执行 $100$ 步，并从上一级的终点出发。步长 $h_i = 0.1\, \tilde\sigma_i^2$ 随噪声水平平方缩放，使每步噪声 $\sqrt{h_i} \approx 0.3\, \tilde\sigma_i$ 始终保持当前平滑尺度的固定比例。

<!--en:0ba4115e-->
对照组把同样的 $1{,}000$ 步全部花在最细水平上，并采用上一节的步长 $h = 0.05$。该步长比阶梯在最细水平上的步长大两百倍，给予对照组跨越谷底的最大机会。两组均从 $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ 抽取的同一批 $2{,}000$ 个点出发。若思路正确，阶梯组应落回 $0.5$、$0.3$ 与 $0.2$ 的权重附近，而对照组将停留在各约三分之一。

<!--en:01b045a9-->
阶梯组落在了距真实权重约 $0.03$ 以内，离群点（远离所有模式的点）占比 1% 至 2%，接近真实数据的约 1%。对照组虽在各模式周围具备正确散布，却保留了初始点各约三分之一的权重。模式比例是在平滑密度没有谷底的粗尺度上确立的，细尺度只负责锐化每个模式。扩散模型沿路径正是以同样的方式分工。此实验未涉及任何网络，纯然检验了退火思想本身；此后若再出偏差，问题必出在网络上。

<!--en:ecf581e1-->
这种*退火 Langevin 动力学*最早用于采样 :citet:`song2019generative` 提出的噪声条件分数网络（NCSN）。单个网络以噪声水平为输入，在阶梯的每一级上以 $\tilde\sigma_i^2$ 加权的去噪分数匹配训练（:numref:`sec_mdl-score-based-generative-modeling`）。其噪声级、步长与步数均需手工设定，在高维空间中颇为微妙（练习 :exref:`ex_gaussian-paths-ladder-spacing`）。连续路径以连续体取代了十级阶梯，并要求单个网络同时学会所有尺度。

<!--en:11f4f331-->
## 回归边缘场

<!--en:ff244abe-->
单个网络要服务路径上的每一个点。我们先确定它在各点应当学什么，再构造无需知道答案就能教会它的回归目标。

<!--en:784ef711-->
### 条件目标与边缘场

<!--en:846890c0-->
上一节的网络在单一噪声水平上学到了分数，并借由 Tweedie 公式得到干净点的后验均值 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$。在每个时刻，这同一个对象既决定分数，又指明加噪点该往哪里移动。它依赖完整的数据分布且未知。但如果同时以干净点为条件，问题就变得平凡：给定 $\mathbf{x}_0$，对 $\mathbf{x}_0$ 的最佳猜测就是 $\mathbf{x}_0$ 本身。

<!--en:700fa94a-->
采样器需要知道加噪点应向何方移动，我们不妨直接让网络预测这一方向。单个干净点与一次噪声抽样以*条件速度* $\dot{\mathbf{x}}_t = \dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ 运动，在线性路径上即为常数 $\boldsymbol\epsilon - \mathbf{x}_0$。在时刻 $t$ 有许多这样的轨迹经过给定点 $\mathbf{x}$，各自奔向不同方向，而点云整体在该处以它们的平均速度运动：

<!--en:8ea71d08-->
这便是*边缘速度*。在只有一个干净点可能生成 $\mathbf{x}$ 处，它就是该点的速度；在多个干净点都可能生成它处，它是它们按后验可能性加权的平均。

<!--en:c50f192d-->
对于混合分布，这一向量场具有精确闭式解。给定模式后，$\mathbf{x}_0$ 与 $\boldsymbol\epsilon$ 和 $\mathbf{x}_t$ 联合服从高斯分布，因此它们的条件均值关于 $\mathbf{x}_t$ 呈线性，`velocity` 按各模式的后验概率对其加权平均。

<!--en:c7c18f28-->
对真实数据我们无法计算该场，但依然能够学到它。最小二乘恢复条件均值，因此对期望内部的量直接做回归即可学得条件期望——去噪分数匹配正是如此恢复分数的。对速度执行回归即得*条件流匹配*损失，它与直接回归未知边缘场仅相差一个不依赖网络的常数 $C$：

<!--en:83f84269-->
等式两端具有相同的极小值点，因此用逐样本速度训练的网络学到的正是边缘速度（证明见 :numref:`sec_mdl-flow-matching`）。正如去噪器无需知道分数就能学到分数，我们也无需知道 $\mathbf{u}_t$ 就能学到它。:numref:`fig_diffusion-blueprint` 在混合分布上展示了这两种视角。固定 $\mathbf{x}_t = \mathbf{x}$ 时，线性路径的条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$ 等于 $(\mathbf{x} - \mathbf{x}_0)/t$，图中绘出的是其负值，即采样器移动的方向。

<!--en:42e2bbc2-->
![混合分布上线性路径的条件视角与边缘视角（精确计算）。（a）最重模式中单个干净点 $\mathbf{x}_0$ 的条件路径：五个时刻从 $0$ 到 $1$ 上以 $\alpha_t\mathbf{x}_0$ 为圆心、半径 $2\sigma_t$ 的圆。（b）边缘路径：同一组时刻上 $p_t$ 的等高线。（c）$t = 0.5$ 处的条件场 $-(\mathbf{x} - \mathbf{x}_0)/t$，指向该单个点。（d）边缘场 $-\mathbf{u}_{0.5}(\mathbf{x})$，即条件场的后验平均。](../img/mdl-diffusion-blueprint.svg)

<!--en:9dfdc739-->
`target` 在任意路径上计算逐样本目标，下方训练向它请求速度目标。`rates` 通过前向模式微分提供 $\dot\alpha_t$ 与 $\dot\sigma_t$，因此任何路径都无需手写导数。其余目标类型以及将预测转回 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 的 `x0_eps` 将在下一小节介绍。

<!--en:66bb77c0-->
整套方法如今只需一个代码单元。每步从混合分布新抽 $512$ 个点，各配一个时间与一份噪声，将上一节读取坐标点与时间正弦特征的小型网络 `TimeMLP` 回归到线性路径的条件速度上。训练运行 $40{,}000$ 步余弦退火学习率 Adam，并维护半衰期 $700$ 步的权重滑动平均。平均权重平滑了末步噪声，下方评估均使用平均权重。由于每个小批量都是全新抽样，不存在像上一节固定 $2{,}000$ 点那样的训练集可供记忆（练习 :exref:`ex_gaussian-paths-memorization` 考察固定训练集时会发生什么）。每个网络在单张 GPU 上一两分钟即可训完。

<!--en:7f25a388-->
曲线上每个点平均了 $400$ 步。损失在几千步内就平稳在 $5$ 附近，远高于零。难道网络卡住了吗？下文将说明，没有任何网络能比这低多少。

<!--en:af092958-->
### 等价目标

<!--en:787aa193-->
DDPM 的网络预测噪声，另一些模型预测干净点。不同选择会改变网络学到的东西吗？固定 $\mathbf{x}_t$ 时，它们并非不同的对象。对 :eqref:`eq_diffusion-gaussian-path` 两端取后验均值即得 $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$（其中 $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$），因此二者互相决定。

<!--en:174daa88-->
分数是同一对象的第三种视角。上一节的 Tweedie 公式指出，对 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 有 $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla \log p_\sigma(\tilde{\mathbf{x}})$。以 $\alpha_t \mathbf{x}_0$ 充当干净点、$\sigma_t$ 充当噪声水平套用该式，得 $\alpha_t \hat{\mathbf{x}}_0 = \mathbf{x}_t + \sigma_t^2 \nabla \log p_t(\mathbf{x}_t)$，因此分数为

<!--en:a1bb298f-->
分数从 $\mathbf{x}_t$ 指向缩放后的后验均值，同时也等于噪声预测除以 $-\sigma_t$。

<!--en:bc3c1057-->
边缘速度 :eqref:`eq_diffusion-marginal-velocity` 为 $\dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$，在它与分数之间消去 $\hat{\mathbf{x}}_0$ 即得分数–速度恒等式：

<!--en:dfb44afe-->
在 $\dot\alpha_t = -1$ 且 $\dot\sigma_t = 1$ 的线性路径上，该式化简为

<!--en:ccc4dfbd-->
速度等于点的已知倍数加上分数的已知倍数，两个系数完全由路径决定。速度模型本质上是换了外衣的分数模型。

<!--en:0d89d092-->
许多图像模型采用第五种目标——*$\mathbf{v}$-预测* :cite:`Salimans.Ho.2022`，即 $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$。在 VP 路径上可令 $\alpha_t = \cos\phi_t$、$\sigma_t = \sin\phi_t$，此时 $\mathbf{v} = d\mathbf{x}_t/d\phi_t$ 是单位角度（而非单位时间）的速度。在去掉微小偏移的余弦路径上，$\phi_t = \pi t/2$，于是 $\mathbf{v}$ 等于速度的 $2/\pi$ 倍（练习 :exref:`ex_gaussian-paths-v-to-velocity`）。Salimans 与 Ho 提出它是为了极少步采样器，这类采样器大多在低信噪比处查询网络：噪声预测需要除以很小的 $\alpha_t$ 才能还原干净点，而 $\mathbf{v}$ 无需任何除法即可还原。

<!--en:dabe2726-->
全部五种目标都是 $\mathbf{x}_t$ 与同一个后验均值的仿射函数，系数仅依赖路径与时间。我们将精确后验均值称为*真值先知*（oracle）——无论采用哪种目标，完美网络学到的都是它；将目标间的换算关系称为*字典*。:numref:`tab_mdl-score-noise-velocity` 完整列出了该字典。`target` 按正向读取字典，从 $(\mathbf{x}_0, \boldsymbol\epsilon)$ 算出任意目标；上方紧邻定义的 `x0_eps` 按反向读取，将任意预测转回 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$。因此，按某一目标训练的网络天然定义了全部五种目标，且在相同对数信噪比时刻也定义了任意其他路径上的全部目标。

<!--en:43947d35-->
让我们在一个点上亲眼检验字典。对混合分布，`oracle` 返回精确的 $\hat{\mathbf{x}}_0$ 与 $\hat{\boldsymbol\epsilon}$，使任何损失或采样器都可用它替代网络。在 VP 路径 $t = 0.5$（$\alpha = 0.28$，$\sigma = 0.96$）的点 $(0.5, -0.5)$ 处，我们打印出全部目标。最后一行将该点乘以 $1/(\alpha + \sigma)$ 重缩放至相同对数信噪比的线性路径（$t = 0.773$），并在那里调用精确场 `velocity`——不同点上的不同公式。它应当返回 $\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$，我们由前两行已可预先算出。

<!--en:7d695d89-->
干净点预测落在 $(0.29, -0.98)$，位于三个均值 $(-2.5, -1.5)$、$(2.5, -1.5)$ 与 $(0, 2.5)$ 构成的三角形内部且不靠近其中任何一个，因为在 $\alpha = 0.28$ 处后验仍分散在三个模式上。分数等于噪声预测除以 $-0.96$，线性路径的场返回 $(0.15, 0.75) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$。两条路径上的五种目标皆源自同一个后验均值。

<!--en:3f0cfe1d-->
那么该用哪种目标训练？如果网络能达到真值先知，选哪种都无所谓。但真实网络达不到，于是两条实践因素起决定作用。第一，噪声预测器在纯噪声处对干净点一无所知，因为 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ 会除以零，所以它适合 $\alpha_t$ 始终为正的路径（如 VP）。第二，不同目标对各时刻的加权不同。在线性路径上，速度损失等价于以 $1/(1 - t)^2$ 加权的噪声损失，也等价于以 $1/t^2$ 加权的干净点损失（练习 :exref:`ex_gaussian-paths-prediction-targets`），因此均匀的速度平方误差意味着在噪声端要求小噪声误差、在数据端要求小干净点误差。实践中三种搭配占主导：线性路径配速度、余弦路径配 $\mathbf{v}$、VP 路径配噪声。三者皆正确，字典可在其间自由换算。

<!--en:364e2a34-->
DDPM 的*简单损失* :cite:`ho2020denoising` 直接回归噪声：

<!--en:e3539b04-->
条件密度 $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$（给定 $\mathbf{x}_0$ 时 $\mathbf{x}_t$ 的分布）的逐样本分数为 $-\boldsymbol\epsilon/\sigma_t$，因此简单损失正是在每个水平上以 $\sigma_t^2$ 加权的去噪分数匹配（:numref:`sec_mdl-ddpm-discretized-sde`）。Ho 等人从似然的变分界推导出该式，随后舍弃了变分界对 $t$ 的权重，因为去掉权重后生成样本更好看。我们的第二个模型采用 DDPM 的选择——VP 路径配噪声目标——其余一切保持不变。

<!--en:8b6bf4ab-->
如果两个网络都训练得足够好，字典预言它们尽管路径与目标不同，却编码着同一个后验均值。损失下界让我们得以检验。

<!--en:576df726-->
### 损失下界

<!--en:43d1e1e1-->
为何速度损失平稳在 $5$ 附近？目标中包含该样本自身的噪声，任何网络都无法仅从 $\mathbf{x}_t$ 预测它。即便是真值先知，也必然在损失中留下目标的条件方差（沿路径平均）。这一在上一节单噪声水平上见过的*损失下界*，正是 :eqref:`eq_diffusion-cfm-loss` 中的常数 $C$。固定 $\mathbf{x}_t$ 后，噪声为 $(\mathbf{x}_t - \alpha_t \mathbf{x}_0)/\sigma_t$，因此每个目标都可写成 $c_t \mathbf{x}_0$ 加上仅关于 $\mathbf{x}_t$ 的函数，其在时刻 $t$ 的下界为

<!--en:d848d5fb-->
干净点对应 $c_t = 1$，噪声对应 $c_t = -\alpha_t/\sigma_t$，线性路径的速度对应 $c_t = -1/t$。不同目标的区别仅在于对同一个后验方差的放大倍数不同。

<!--en:7112c213-->
在数据端附近我们可以解析算出数值。在 $t = 0.1$ 处，各模式间距仍远大于噪声，因此后验近似为单高斯模式，每坐标方差为 $s^2 \sigma_t^2 / (\alpha_t^2 s^2 + \sigma_t^2)$。乘以 $c_t^2$ 并对两坐标求和，即得噪声下界 $2\alpha_t^2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$ 与线性路径（$\sigma_t = t$）的速度下界 $2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$。代入 $s = 0.5$，VP 路径（$\alpha = 0.95$，$\sigma = 0.32$）的噪声下界约为 $1.37$，线性路径（$\alpha = 0.9$，$\sigma = 0.1$）的速度下界为 $2.35$。

<!--en:e2a625ea-->
下方单元在百万次抽样上度量三个时刻及对 $t$ 平均的损失下界及其标准误。由于真值先知的误差与 $\mathbf{x}_t$ 的任何函数均不相关，任何网络的损失都可拆为下界加上其预测与真值先知之间的均方距离。因此该单元直接度量平均网络相对下界的超额误差（`excess` 列），并在一旁打印最后 $1{,}000$ 步的训练损失（`train loss` 列）。最后一行把速度网络当作 VP 路径上的噪声预测器来读取：`eps_from_velocity` 将每个点移至相同对数信噪比的线性路径，向速度网络查询，再用 `x0_eps` 把结果换算为 $\hat{\boldsymbol\epsilon}$。

<!--en:7f80245f-->
$t = 0.1$ 处的下界与单模式解析估计吻合在 $0.01$ 以内。沿路径前进时，两个下界朝相反方向变化：噪声下界在 $t = 0$ 附近最大（此处微小噪声与类内方差难以区分），到 $t = 0.9$ 处跌至 $0.002$；速度下界则在 $t = 0.9$ 处升至 $\approx 9$，最终在 $t = 1$ 处落回 $\operatorname{tr}\textrm{Cov}[\mathbf{x}_0]$（练习 :exref:`ex_gaussian-paths-loss-floor`）。在 $t \sim U(0, 1)$ 上取平均后，由于目标缩放因子 $c_t^2$ 与两条路径时钟的差异，两个下界相差一个数量级（噪声为 $0.54$，速度为 $4.9$）。

<!--en:da58ebf7-->
两个训练好的网络都抵达了各自的理论下界：相对精确真值先知的均方误差（`excess`）对噪声网络为 $0.0002$、对速度网络为 $0.001$，远低于下界本身的蒙特卡洛标准误。此外，当通过 `eps_from_velocity` 将线性路径的速度网络作为 VP 噪声预测器查询时，它取得了与直接在 VP 噪声目标上训练的网络完全相同的损失（$0.540$）与超额误差（$0.0002$）。两个网络学到了同一个底层后验均值。（原始分数目标 $-\boldsymbol\epsilon/\sigma_t$ 会将噪声下界除以 $\sigma_t^2$ 并在 $t \to 0$ 时发散，这正是分数网络以 $\sigma_t^2$ 加权 DSM 目标、将其化归为噪声预测的原因。）如何将这些学得的向量场转化为样本，是 :numref:`sec_diffusion-integration` 的主题。

<!--en:30ac03ff-->
## 小结

<!--en:759327f9-->
高斯路径 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ 在 $t = 0$ 处的干净数据与 $t = 1$ 处的高斯噪声之间插值，所有此类路径共享由对数信噪比 $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ 给出的规范时钟。跨越噪声水平退火解决了单水平的两难困境：高噪声水平跨过平滑谷底确立全局模式权重，低噪声水平则锐化每个模式。回归逐样本条件目标（$\mathbf{x}_0$、$\boldsymbol\epsilon$、$-\boldsymbol\epsilon/\sigma_t$、$\mathbf{v}$ 或 $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$）训练网络输出给定 $\mathbf{x}_t$ 下相应的条件期望；由于全部五种目标都是 $\mathbf{x}_t$ 与 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 的仿射函数，单个训练好的预测器便决定了任意高斯路径上的全部五种目标。最后，每个逐样本回归目标都因未观测噪声实现而具有正的损失下界 $c_t^2\, \mathbb{E}\operatorname{tr}\textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$，因此预测精度应由高出该下界的超额损失而非原始训练损失来衡量。

<!--en:2294243a-->
## 练习

<!--en:30930e21-->
1. **从 $\mathbf{v}$ 到速度**。在 VP 路径 $t = 0.5$（$\alpha_t = 0.28$，$\sigma_t = 0.96$）的点 $\mathbf{x} = (0.5, -0.5)$ 处，正文打印了精确预测 $\hat{\mathbf{v}} = (-0.15, 0.88)$。
    1. 在 VP 路径上有 $\alpha_t^2 + \sigma_t^2 = 1$。证明 $\hat{\mathbf{x}}_0 = \alpha_t \mathbf{x} - \sigma_t \hat{\mathbf{v}}$ 与 $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x} + \alpha_t \hat{\mathbf{v}}$，并手算还原正文打印的 $\hat{\mathbf{x}}_0$ 与 $\hat{\boldsymbol\epsilon}$。将输入四舍五入至两位小数约带来 $0.01$ 的误差。
    1. 令 $\alpha_t = \cos\phi_t$ 与 $\sigma_t = \sin\phi_t$。证明速度满足 $\mathbf{u}_t = \dot\phi_t\, \mathbf{v}$，从而说明 $\mathbf{v}$ 是单位角度的速度，并推导出余弦路径的因子 $2/\pi$。
    1. 对本节的 VP 路径证明 $\dot\phi_t = \beta(t)\, \alpha_t / (2 \sigma_t)$。在 $t = 0.5$ 处求值，并在（a）的四舍五入误差范围内由 $\hat{\mathbf{v}}$ 还原正文打印的速度 $(-0.22, 1.29)$。
   :exlabel:`ex_gaussian-paths-v-to-velocity`

<!--en:78362d2f-->
1. **速度、噪声与干净点目标**。在线性路径上，对 $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 取后验均值。
    1. 证明边缘速度既等于 $(\mathbf{x} - \hat{\mathbf{x}}_0)/t$，也等于 $(\hat{\boldsymbol\epsilon} - \mathbf{x})/(1 - t)$。
    1. 由（a）可知，$\hat{\mathbf{x}}_0$ 的误差会除以 $t$ 传入速度，而 $\hat{\boldsymbol\epsilon}$ 的误差会除以 $1 - t$ 传入速度。在路径的哪一端附近，每种预测都不适合用来计算速度？这如何解释为何从不在 $\alpha = 0$ 处查询噪声模型？（:numref:`sec_mdl-flow-matching-transport` 的练习 :exref:`ex_mdl-flow-matching-transport-target-conditioning` 推导了余弦路径上所有目标间的误差传播。）
    1. 证明 $\mathbf{u}_{\boldsymbol\theta} = (\mathbf{x} - \hat{\mathbf{x}}_{0,\boldsymbol\theta})/t$ 的速度损失等于以 $1/t^2$ 加权的干净点损失 $\mathbb{E}\|\hat{\mathbf{x}}_{0,\boldsymbol\theta} - \mathbf{x}_0\|^2$，而 $\mathbf{u}_{\boldsymbol\theta} = (\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \mathbf{x})/(1 - t)$ 的速度损失等于以 $1/(1 - t)^2$ 加权的噪声损失。相对于两种无权重损失，流匹配分别强调了哪些时刻？
   :exlabel:`ex_gaussian-paths-prediction-targets`

<!--en:ee1080ed-->
1. [code] **损失下界**。使用 `oracle` 与 `floor_and_excess`。
    1. 在 $(0, 1)$ 的网格上绘制线性路径速度目标与 VP 路径噪声目标的损失下界随 $t$ 的变化曲线。二者分别在何处最大？正文打印的训练损失是 $1{,}000$ 个 $512$ 点小批量的均值；由 `losses_v` 估计其标准误，并与打印训练损失和下界之间的差距对比。
    1. 设 $\boldsymbol\Sigma$ 为混合分布的协方差矩阵，特征值为 $\kappa_1, \kappa_2$。对具有相同协方差的高斯数据，证明线性路径在时刻 $t$ 的速度下界为 $\sum_i \kappa_i / \big((1 - t)^2 \kappa_i + t^2\big)$。将该曲线加入图中，并解释为何它不可能低于混合分布的下界。为何两条下界在路径两端重合？
    1. 分数目标 $-\boldsymbol\epsilon/\sigma_t$ 的下界等于噪声目标下界除以 $\sigma_t^2$。在 VP 路径的 $t = 0.01$、$0.1$ 与 $0.5$ 处求值，并解释为何没有网络会在 $t$ 于 $(0, 1)$ 均匀采样时直接用该目标训练。
    1. 噪声模型的训练损失约为速度模型的十分之一，它就是更好的模型吗？在 VP 时刻 $t \in \{0.1, 0.5, 0.9\}$ 处，用共同单位 $\mathbb{E}\|\hat{\mathbf{x}}_0 - \hat{\mathbf{x}}_0^\star\|^2$（其中 $\hat{\mathbf{x}}_0^\star$ 来自 `oracle`）度量两个网络相对真值先知的误差：用 `vp.x0_eps` 转换 `ema_eps`，用 `eps_from_velocity` 接 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ 转换 `ema_v`。结合正文的因子 $c_t$ 解释为何原始损失差异如此悬殊。原始损失、高出下界的超额误差、共同单位误差这三者中，哪一种才能为两个模型排序？

    *（d）改编自 CMU 10-799 [Homework 2](https://kellyyutonghe.github.io/10799S26/assets/pdf/hw2.pdf)（2026 春）第 3(a) 题。*
   :exlabel:`ex_gaussian-paths-loss-floor`

<!--en:c888bbb3-->
1. **高维空间中的阶梯间距**。● 设数据是 $\mathbb{R}^d$ 原点处的单点，于是 $p_{\tilde\sigma} = \mathcal{N}(\mathbf{0}, \tilde\sigma^2 \mathbf{I})$，并设阶梯按公比 $q = \tilde\sigma_{i-1}/\tilde\sigma_i > 1$ 几何递减。
    1. 证明对 $\mathbf{x} \sim p_{\tilde\sigma}$，半径 $r = \|\mathbf{x}\|$ 满足 $\mathbb{E}[r^2] = d\tilde\sigma^2$ 与 $\textrm{Var}[r^2] = 2d\tilde\sigma^4$，从而得出在大 $d$ 时 $r$ 近似服从 $\mathcal{N}(\tilde\sigma\sqrt d, \tilde\sigma^2/2)$。
    1. 带着 $p_{\tilde\sigma_{i-1}}$ 的样本离开第 $i - 1$ 级的链，以高概率在半径区间 $\tilde\sigma_{i-1}(\sqrt d \pm 3/\sqrt 2)$ 内进入第 $i$ 级。证明 $p_{\tilde\sigma_i}$ 在该区间上的概率质量为 $\Phi\big(\sqrt{2d}(q - 1) + 3q\big) - \Phi\big(\sqrt{2d}(q - 1) - 3q\big)$，其中 $\Phi$ 为标准正态分布函数。为何质量趋近零意味着链在网络几乎从未见过训练输入的区域启动该级？
    1. :citet:`Song.Ermon.2020` 选取 $q$ 使该质量约等于二分之一。在 CIFAR-10 图像维度 $d = 3072$ 下解出 $q$，并计算从 $\tilde\sigma = 50$ 降至 $0.01$ 所需的级数，与他们 CIFAR-10 模型的 $232$ 级作对比。
    1. 最高级还必须足够粗糙以合并各模式。位于 $\pm\mu$、方差为 $v$ 的两个等权高斯分量恰在 $\mu^2 \le v$ 时合并为单峰（:numref:`sec_mdl-fokker-planck-probability-flow` 的练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`）。将该判据用于混合分布下方的两个模式，估计二者合并的噪声水平，并与阶梯最高级 $3$ 作对比。
   :exlabel:`ex_gaussian-paths-ladder-spacing`

<!--en:827c8cfd-->
5. [code] **精确最优解只会记忆**。有限训练集本身就是一个由点质量混合构成的分布，其精确速度场已知。:citet:`Bertrand.Gagneux.Massias.ea.2025` 以从噪声出发沿该场积分只会复现训练点为出发点，追问为何训练好的网络反而能够泛化。
    1. 从混合分布抽取 $64$ 个点，仅在由这些点抽取的小批量上用 `regression_loss(linear, 'velocity')` 训练 `TimeMLP(256, 3)`。
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` 即该经验分布（同时传入 `device`），其 `velocity` 方法对 $t > 0$ 给出精确速度场。从同一批 $2{,}000$ 个标准高斯起点出发，沿精确场与训练网络各走 $100$ 步直线更新 $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$（$t = 1, 0.99, \ldots, 0.01$）。为两组生成样本绘制到最近训练点距离的直方图。
    1. 哪个场复现了训练集，哪个场产生了新点？Bertrand 等人认为使网络泛化的并非回归目标中的噪声。用 $1{,}024$ 个训练点重复前两步，并描述两幅直方图的变化。
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:fca5f435-->
5. [code] **精确最优解只会记忆**。有限训练集本身就是一个由点质量混合构成的分布，其精确速度场已知。:citet:`Bertrand.Gagneux.Massias.ea.2025` 以从噪声出发沿该场积分只会复现训练点为出发点，追问为何训练好的网络反而能够泛化。
    1. 从混合分布抽取 $64$ 个点，仅在由这些点抽取的小批量上用 `regression_loss(linear, 'velocity')` 训练 `TimeMLP(256, 3)`。
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` 即该经验分布，其 `velocity` 方法对 $t > 0$ 给出精确速度场。从同一批 $2{,}000$ 个标准高斯起点出发，沿精确场与训练网络各走 $100$ 步直线更新 $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$（$t = 1, 0.99, \ldots, 0.01$）。为两组生成样本绘制到最近训练点距离的直方图。
    1. 哪个场复现了训练集，哪个场产生了新点？Bertrand 等人认为使网络泛化的并非回归目标中的噪声。用 $1{,}024$ 个训练点重复前两步，并描述两幅直方图的变化。
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:d430f574-->
[讨论](https://d2l.discourse.group/t/36888)

<!--en:790b9f7c-->
高斯概率路径：扩散与流匹配<br>**VP、线性与余弦调度 · 对数信噪比时钟 · 退火 Langevin 阶梯 · 条件流匹配 · 目标字典 · 损失下界**

<!--en:e9c23ed7-->
::: {.slide title="为何需要连续的噪声水平谱"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:c9abeec0-->
- **高噪声（$\sigma \gg s$）确定全局权重**：高斯平滑填平模式间 $10\text{--}12$ 奈特的深谷，使轨迹确立真实的 $0.5 / 0.3 / 0.2$ 模式比例。

<!--en:2a165f12-->
- **低噪声（$\sigma \ll s$）刻画局部几何**：随着 $\sigma \to 0$，$\nabla\log p_\sigma \to \nabla\log p$，将点紧密拉回各模式中心。

<!--en:fd62e17e-->
- **统一连续路径**：在 $t \in [0, 1]$ 上插值 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$，跨所有尺度训练**单个时间条件网络**。

<!--en:0f8fd40c-->
::: {.slide title="精确分数上的退火 Langevin 动力学"}

<!--en:ab836e82-->
[训练前的原理验证]{.kicker}

<!--en:54c11b0e-->
在训练网络前，我们用精确混合分数 $\nabla \log p_{\tilde\sigma}$ 沿 10 级几何噪声阶梯 $\tilde\sigma_i \in [3.0, 0.05]$（每级 $100$ 步，步长 $h_i = 0.1\tilde\sigma_i^2$）检验多尺度退火：

<!--en:9adaa085-->
- **单一细水平（$\tilde\sigma = 0.05$ 下 $1{,}000$ 步）**：链受困于初始模式，返回等权重 $\approx [0.33, 0.33, 0.33]$。

<!--en:f82645c9-->
- **十级退火（$10 \times 100$ 步）**：粗尺度跨过平滑谷底混合、细尺度锐化各模式，在 $\pm 0.03$ 内恢复 $[0.50, 0.30, 0.20]$，离群点 $\approx 1.5\%$。

<!--en:8f8e15ee-->
- **为何从阶梯转向连续路径**：在高维空间手工调节离散级别 $\tilde\sigma_i$ 与步长 $h_i$ 十分脆弱；连续路径 $t \in [0, 1]$ 以光滑 ODE 或 SDE 取代阶梯。

<!--en:b19a953c-->
::: {.slide title="高斯概率路径：VE、VP 与线性路径"}

<!--en:c6d70f98-->
[前向插值调度]{.kicker}

<!--en:124fd6f7-->
方差爆炸（VE）路径 $\tilde{\mathbf{x}}_t = \mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ 会使输入范数膨胀五十倍，而现代调度在噪声 $\sigma_t$ 增大时同步收缩信号系数 $\alpha_t$，令输入保持 $O(1)$：

<!--en:c9cd8648-->
- **保方差（VP / DDPM）**：通过线性噪声速率 $\beta(t) = 0.1 + 19.9t$ 保持 $\alpha_t^2 + \sigma_t^2 = 1$：
  $$\bar\alpha_t = \alpha_t^2 = \exp\!\Big(-\int_0^t \beta(r)\,dr\Big)$$

<!--en:b689d64e-->
- **线性路径（流匹配 / 校正流）**：在 $t \in [0, 1]$ 上以恒定速度用直线连接 $\mathbf{x}_0$ 与 $\boldsymbol\epsilon$：$\alpha_t = 1 - t$ 且 $\sigma_t = t$。

<!--en:187b8cae-->
::: {.slide title="共享时钟：对数信噪比"}

<!--en:7a28b62e-->
[调度间的等价性]{.kicker}

<!--en:810385e5-->
- **精确重缩放至线性路径**：将 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ 除以 $\alpha_t + \sigma_t$（$c = 1/(\alpha_t + \sigma_t)$），即落在线性路径的 $t_{\textrm{lin}} = \sigma_t/(\alpha_t + \sigma_t)$ 处且具有相同的对数信噪比 $\lambda_t$。

<!--en:c8d4a14b-->
- **调度即时间重参数化**：所有高斯路径遍历的都是同一族以 $\lambda \in (-\infty, +\infty)$ 索引的分布，仅在时钟快慢上不同。

<!--en:5603f1a9-->
::: {.slide title="在代码中对比 VP、线性与余弦时钟"}

<!--en:27488ad1-->
[调度节奏]{.kicker}

<!--en:5387826d-->
在 $t \in \{0.1, 0.5, 0.9\}$ 处评估 `GaussianPath.vp()` 与 `GaussianPath.linear()`，可直观看出二者在对数信噪比上的时间分配差异：

<!--en:ebf2f702-->
**为何 Nichol 与 Dhariwal（2021）提出余弦调度**：线性 $\beta$ 的 VP 路径在 $t \approx 0.26$ 处即越过 $\lambda_t = 0$（信号与噪声相等），将 $74\%$ 的时间耗在噪声主导区。**余弦路径** $\alpha_t \approx \cos(\pi t / 2)$ 使对数信噪比在 $[0, 1]$ 上衰减得更均匀。

<!--en:6d0cc269-->
::: {.slide title="DDPM 马尔可夫链是网格上的 VP 路径"}

<!--en:afbfa960-->
[离散时间前向过程]{.kicker}

<!--en:f064a467-->
Ho 等（2020）将 DDPM 定义为 $T$ 步马尔可夫链，在每步 $k = 1, \ldots, T$ 将状态收缩 $\sqrt{1 - \beta_k}$ 并注入独立高斯噪声 $\sqrt{\beta_k}\,\boldsymbol\epsilon_k$：

<!--en:68ddb002-->
- **闭式 $k$ 步边缘分布**：因独立高斯分布的方差相加，连续 $k$ 步连乘化简为从 $\mathbf{x}_0$ 出发的单次抽样（$\bar\alpha_k = \prod_{j=1}^k (1 - \beta_j)$）：
  $$\mathbf{x}_k = \sqrt{\bar\alpha_k}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_k}\,\boldsymbol\epsilon$$

<!--en:b44a98ac-->
- **无需模拟链的训练**：训练从不依次运行 $k$ 步——任意 $\mathbf{x}_k$ 均可在 $O(1)$ 内由 $(\mathbf{x}_0, \boldsymbol\epsilon)$ 直接采样。

<!--en:fc190140-->
::: {.slide title="条件速度场与边缘速度场"}

<!--en:49a0efea-->
[流匹配表述]{.kicker}

<!--en:b6a4afd3-->
- **条件速度 $\dot{\mathbf{x}}_t = \dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon$**：单个样本对的速度（线性路径上为 $\boldsymbol\epsilon - \mathbf{x}_0$）；不同样本对的连线在空间中彼此交叉。

<!--en:e743313d-->
- **边缘速度场 $\mathbf{u}_t(\mathbf{x})$**：所有经过 $(\mathbf{x}, t)$ 的轨迹速度的后验平均，定义输运 $p_t$ 的单值向量场。

<!--en:e02863a8-->
::: {.slide title="可视化条件场与边缘场"}

<!--en:b511f6e4-->
[二维混合分布上的几何蓝图]{.kicker}

<!--en:4a7ceddf-->
在三峰混合分布上，单点条件路径 $p_t(\mathbf{x} \mid \mathbf{x}_0)$ 与完整边缘速度场 $\mathbf{u}_t(\mathbf{x})$ 均可闭式绘制：

<!--en:6cf2eeb2-->
- **（a）条件路径**：单个数据点 $\mathbf{x}_0$ 以 $\alpha_t\mathbf{x}_0$ 为圆心、半径 $2\sigma_t$ 不断扩张的圆。

<!--en:25d7c4dd-->
- **（b）边缘密度 $p_t$**：随着 $t$ 从 $0$ 增至 $1$，三个锐利模式融合为单个单位高斯 $\mathcal{N}(\mathbf{0}, \mathbf{I})$。

<!--en:621b6423-->
- **（c）条件场 $-(\mathbf{x} - \mathbf{x}_0)/t$**：笔直指向那单个训练样本 $\mathbf{x}_0$。

<!--en:c18b19b5-->
- **（d）边缘场 $-\mathbf{u}_t(\mathbf{x})$**：按 $p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ 对所有可能干净点加权平均，平滑指向三个模式。

<!--en:e0c02b4c-->
::: {.slide title="条件流匹配（CFM）回归"}

<!--en:fd47286a-->
[无需边缘场的训练]{.kicker}

<!--en:d360e3a3-->
- **条件流匹配恒等式（Lipman 等，2022）**：以 $\mathbf{x}_t$ 为条件可将损失拆为边缘场误差与不依赖 $\boldsymbol\theta$ 的方差下界 $C$ 之和。

<!--en:77d1a4a2-->
- **完全相同的梯度**：因 $\nabla_{\boldsymbol\theta} C = \mathbf{0}$，在随机样本对 $(\mathbf{x}_0, \boldsymbol\epsilon)$ 上执行 SGD 的期望梯度与直接回归未知真值 $\mathbf{u}_t(\mathbf{x}_t)$ 完全一致。

<!--en:aa14f0c8-->
::: {.slide title="五行代码训练速度网络"}

<!--en:5e1f4461-->
[实现与收敛]{.kicker}

<!--en:7ec8f50e-->
在线性路径上训练 `TimeMLP(256, 3)`，每步新抽 $512$ 个混合样本、均匀时间 $t \sim U(0, 1)$ 与噪声 $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，共执行 $40{,}000$ 步 Adam：

<!--en:0075f2ce-->
- **逐样本目标**：在线性路径上，`path.target('velocity', x0, eps, t)` 就是 `eps - x0`。

<!--en:6797a842-->
- **正弦时间特征**：`TimeMLP` 用 $1$ 至 $64\,\text{rad}$ 的几何频率嵌入 $t \in [0, 1]$，保持邻近噪声水平可区分。

<!--en:f07a8405-->
- **为何损失平稳在 $4.9$ 附近**？训练曲线迅速下降并在远高于零处走平——并非训练停滞，而是触及了不可约方差下界 $C$。

<!--en:6734bd4c-->
::: {.slide title="目标字典：同一真值先知的五种视角"}

<!--en:5c6ea3ae-->
[分数、噪声、干净点、v 与速度]{.kicker}

<!--en:3cd3cdc1-->
- **一个后验先知，五套坐标**：因条件期望呈线性，后验均值 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 与 $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ 决定全部五种目标：
  - **分数**：$\nabla\log p_t(\mathbf{x}_t) = -\hat{\boldsymbol\epsilon}/\sigma_t$
  - **角速度**：$\hat{\mathbf{v}} = \alpha_t\hat{\boldsymbol\epsilon} - \sigma_t\hat{\mathbf{x}}_0$
  - **边缘速度**：$\mathbf{u}_t = \dot\alpha_t\hat{\mathbf{x}}_0 + \dot\sigma_t\hat{\boldsymbol\epsilon}$

<!--en:c80048fb-->
::: {.slide title="跨路径的分数–速度恒等式"}

<!--en:7ce64d8a-->
[连接分数模型与流匹配]{.kicker}

<!--en:884f5937-->
- **线性路径（$\alpha_t = 1 - t, \sigma_t = t$）**：$\mathbf{u}_t(\mathbf{x}) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0 = -\frac{\mathbf{x} + t\nabla\log p_t(\mathbf{x})}{1 - t}$。

<!--en:7fcb7149-->
- **VP 路径（$\alpha_t^2 + \sigma_t^2 = 1$）**：$\mathbf{u}_t(\mathbf{x}) = -\frac{1}{2}\beta(t)\big(\mathbf{x} + \nabla\log p_t(\mathbf{x})\big)$。

<!--en:1d837a58-->
- **核心结论**：流匹配速度网络与基于分数的扩散模型是在不同坐标下学习完全相同的数学对象。

<!--en:67e46e69-->
::: {.slide title="在单点上验证目标字典"}

<!--en:8b60e5c1-->
[代码中的跨路径换算]{.kicker}

<!--en:83f3e74a-->
在 VP 路径 $t = 0.5$（$\alpha_t = 0.28, \sigma_t = 0.96$）的点 $\mathbf{x} = (0.5, -0.5)$ 处，向精确混合 `oracle` 查询全部五种目标并将该点换算到线性路径：

<!--en:547993ad-->
::: {.slide title="数值条件性：哪种目标配哪条路径？"}

<!--en:9124a48a-->
[数值与加权差异]{.kicker}

<!--en:e1aacb23-->
- **纯噪声处的除零奇点（$\alpha_1 = 0$）**：噪声预测（`'eps'`）经 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$ 还原干净点，在抵达精确纯噪声的调度上会除以 $\alpha_t \to 0$（因此 `'eps'` 需要 $\alpha_1 \approx 0.007 > 0$ 的 VP 路径）。

<!--en:45fc0d25-->
- **良态的速度与 $\mathbf{v}$-预测**：线性速度（$\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\hat{\mathbf{u}}$）与余弦 $\mathbf{v}$-预测（$\hat{\mathbf{x}}_0 = \alpha_t\mathbf{x}_t - \sigma_t\hat{\mathbf{v}}$）还原 $\hat{\mathbf{x}}_0$ 时无需除以 $\alpha_t$。

<!--en:3f84af8c-->
::: {.slide title="DDPM 简单损失与分数匹配加权"}

<!--en:e80f6bb1-->
[历史脉络的统一]{.kicker}

<!--en:06b82d3c-->
每个里程碑式的生成扩散家族都对应从字典中选择一条路径、一个目标与一种时间加权：

<!--en:c8778e0b-->
| 生成模型家族 | 前向路径 | 回归目标 | 与去噪分数匹配的关系 |

<!--en:9e9beb07-->
| **NCSN**（Song 与 Ermon，2019） | VE（$\alpha_t = 1, \tilde\sigma_i$） | 分数 $-\boldsymbol\epsilon/\tilde\sigma_i$ | 以 $\tilde\sigma_i^2$ 加权，损失化为 $\mathbb{E}\|\tilde\sigma_i\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon\|^2$ |

<!--en:8ef92214-->
| **DDPM**（Ho 等，2020） | VP（$\alpha_t^2 + \sigma_t^2 = 1$） | 噪声 $\boldsymbol\epsilon$ | $L_{\textrm{simple}} = \mathbb{E}\|\boldsymbol\epsilon - \boldsymbol\epsilon_{\boldsymbol\theta}(\mathbf{x}_t, t)\|^2 = \mathbb{E}\big[\sigma_t^2\|\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon/\sigma_t\|^2\big]$ |

<!--en:9d0564c8-->
| **$\mathbf{v}$-预测**（Salimans 与 Ho，2022） | 余弦 VP（$\cos\frac{\pi t}{2}$） | 角速度 $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | 等于 $(2/\pi)\,\mathbf{u}_t$；在 $\alpha_1 = 0$ 处良态 |

<!--en:b0307b42-->
| **流匹配**（Lipman 等，2022） | 线性（$1 - t, t$） | 速度 $\boldsymbol\epsilon - \mathbf{x}_0$ | 等于 $\frac{1}{(1-t)^2}\|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$；沿直线路径匀速运动 |

<!--en:36de75c4-->
::: {.slide title="跨目标与跨时刻的解析损失下界"}

<!--en:4517f4a7-->
[为何训练损失永不归零]{.kicker}

<!--en:780cff5e-->
- **固定 $\mathbf{x}_t$ 时每个目标均为 $c_t\mathbf{x}_0 + f(\mathbf{x}_t)$**：因此每个目标的不可约损失下界等于 $c_t^2$ 乘以后验协方差矩阵之迹。

<!--en:0d58c2e7-->
- **解释 $9\times$ 的平台差距（$4.91$ 对比 $0.54$）**：线性速度（$c_t = -1/t$）平稳在 $\approx 4.91$，而 VP 噪声（$c_t = -\alpha_t/\sigma_t$）平稳在 $\approx 0.54$——源于不同的缩放因子 $c_t^2$ 与两条路径不同的时钟。

<!--en:e362f24d-->
::: {.slide title="度量高出精确真值下界的超额损失"}

<!--en:00cefcbf-->
[验证跨路径等价性]{.kicker}

<!--en:5f5fdec9-->
利用 $10^6$ 次蒙特卡洛抽样，我们将训练好的线性速度网络（`ema_v`）与 VP 噪声网络（`ema_eps`）的损失分解为精确真值下界加上网络的超额误差 $\mathbb{E}\|\text{net} - \text{oracle}\|^2$：

<!--en:fdec55ee-->
**两个网络学到了完全相同的后验均值**：二者相对真值先知的超额误差均 $\le 0.001$（小于蒙特卡洛标准误），且通过 `eps_from_velocity` 将线性路径速度网络作为 VP 噪声预测器查询时，结果与 `ema_eps` 吻合至小数点后四位（损失 $0.540$，超额误差 $0.0002$）。

<!--en:c479528d-->
::: {.slide title="陷阱：跨目标直接比较原始训练损失"}

<!--en:3761e17b-->
[实践诊断]{.kicker}

<!--en:826bb660-->
由于损失下界随 $c_t^2$ 缩放，扩散与流匹配中的原始训练损失暗藏三个反直觉的诊断陷阱：

<!--en:ea419047-->
- **陷阱 1：高平台 $\neq$ 欠拟合**：平稳在 $4.9$ 的流匹配速度损失与平稳在 $0.54$ 的 DDPM 噪声损失，距贝叶斯最优真值先知*都*在 $0.001$ 以内。

<!--en:3ece2ef1-->
- **陷阱 2：原始损失更低 $\neq$ 模型更好**：$4.9$ 与 $0.54$ 之间的 $9\times$ 差异来自放大因子 $c_t^2$（$1/t^2$ 对比 $\alpha_t^2/\sigma_t^2$）以及两条路径的不同时钟。不同目标或调度下训练的模型必须在**共同目标单位**（如相同对数信噪比 $\lambda$ 下的 $\mathbb{E}\|\hat{\mathbf{x}}_0 - \mathbf{x}_0\|^2$）或样本质量上比较。

<!--en:7811cdc7-->
- **陷阱 3：有限数据集记忆**：在含 $N$ 个点的小数据集上，经验最优解是 $N$ 个狄拉克点质量的精确后验均值，会原样复制训练样本（练习 17.2.5）；神经网络之所以能泛化，是因为架构归纳偏置在空间上平滑了速度场。

<!--en:16e1ee8b-->
::: {.slide title="概念检验：对数信噪比时钟与目标换算"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:9db8c264-->
检验你对高斯概率路径与目标字典的掌握：

<!--en:be4d8ffe-->
1. **半信号半噪声时刻（$\lambda_t = 0$）**：在线性路径以及满足 $\log \bar\alpha_t = -(0.1t + 9.95t^2)$ 的 VP 路径上，信号方差与噪声方差相等（$\alpha_t^2 = \sigma_t^2$，即 $\lambda_t = 0$）分别发生在哪个时刻 $t \in [0, 1]$？

<!--en:93edb066-->
2. **跨路径重缩放**：在 $t = 0.5$ 处，VP 路径有 $\alpha_{0.5} = 0.28$ 与 $\sigma_{0.5} = 0.96$。哪个线性路径时刻 $t_{\textrm{lin}}$ 具有相同的对数信噪比？需将 VP 点 $\mathbf{x}_{0.5}$ 乘以哪个标量 $c$ 才能落到线性路径上？

<!--en:d6e71d06-->
3. **端点噪声下界**：在二维混合分布（$d = 2$）上，为何 VP 噪声预测下界在 $t \to 0$ 时趋近 $2$，而在 $t \to 1$ 时趋近 $0$？

<!--en:557b98b6-->
**解答**：

<!--en:52fd2ea3-->
1. **线性路径**：$1 - t = t \implies \mathbf{t = 0.50}$。**VP 路径**：$\bar\alpha_t = 0.5 \implies 0.1t + 9.95t^2 = \log 2 \approx 0.693 \implies \mathbf{t \approx 0.26}$（VP 将 $74\%$ 的时间花在噪声主导区）。

<!--en:df941d4a-->
2. **匹配的线性时刻**：$t_{\textrm{lin}} = \frac{\sigma}{\alpha + \sigma} = \frac{0.96}{0.28 + 0.96} \approx \mathbf{0.773}$，重缩放因子 $c = \frac{1}{\alpha + \sigma} = \frac{1}{1.24} \approx \mathbf{0.806}$。

<!--en:4bd08c7b-->
3. 当 $t \to 1$ 时，$\mathbf{x}_t \approx \boldsymbol\epsilon$，噪声 $\boldsymbol\epsilon$ 几乎精确可知（$\text{floor} \to \mathbf{0}$）。当 $t \to 0$ 时，微小噪声 $\sigma_t\boldsymbol\epsilon$ 与类内散布难以区分，因此 $\hat{\boldsymbol\epsilon} \to \mathbf{0}$，$\mathbb{E}\|\boldsymbol\epsilon - \mathbf{0}\|^2 = d = \mathbf{2}$。

<!--en:ceceb553-->
::: {.slide title="小结：高斯路径与等价目标"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:d35f4855-->
| 概念 / 路径 | 数学定义 | 关键性质 / 不变量 | 在扩散模型中的实践作用 |

<!--en:5d475d12-->
| **保方差（VP）** | $\mathbf{x}_t = \sqrt{\bar\alpha_t}\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\boldsymbol\epsilon$ | $\alpha_t^2 + \sigma_t^2 = 1$；网格上即离散 DDPM 链 | 保持单位方差输入始终为单位方差；$\alpha_1 \approx 0.007 > 0$ |

<!--en:37badb4d-->
| **线性路径（流匹配）** | $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | 直线条件路径；速度 $\boldsymbol\epsilon - \mathbf{x}_0$ | 匀速抵达精确纯噪声 $(\alpha_1 = 0, \sigma_1 = 1)$ |

<!--en:3a3111df-->
| **对数信噪比时钟** | $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ | 从 $+\infty$ 单调递减至 $-\infty$ | 借由 $c = 1/(\alpha_t + \sigma_t)$ 对齐所有高斯路径的规范时钟 |

<!--en:8b54fe1f-->
| **条件流匹配** | $\mathbb{E}\big[\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon)\|^2\big]$ | 等于边缘误差 $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta} - \mathbf{u}_t\|^2 + C$ | 仅凭逐样本对即可学得边缘速度 $\mathbf{u}_t(\mathbf{x})$ |

<!--en:d2b0ed5f-->
| **目标字典** | $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \nabla \log p_t, \hat{\mathbf{v}}, \mathbf{u}_t$ | 均关于 $\mathbf{x}_t$ 与 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 仿射 | 在不同目标与调度间自由换算任意训练好的预测器 |

<!--en:20419ccb-->
| **不可约损失下界** | $c_t^2\,\mathbb{E}[\operatorname{tr}\mathrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)]$ | $\approx 0.54$（VP 噪声）对比 $\approx 4.9$（线性速度） | 解释高损失平台；应按高出下界的超额误差比较模型 |
