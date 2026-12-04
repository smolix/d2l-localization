<!--en:ebe0b943-->
# 损失曲面与梯度下降

<!--en:c74a46d7-->
尽管在动量法、自适应预处理或学习率调度上各有差异，所有标准深度学习优化器反复执行的底层操作其实完全相同：计算损失的梯度，并沿相反方向迈出一步。为何这一步在某些目标函数上进展神速、在另一些上却举步维艰，又为何将学习率提过某个阈值就会瞬间发散？

<!--en:8d6f7d34-->
含 $d$ 个参数的网络在 $d$ 维参数向量 $\mathbf{x}$ 上定义了一个经验风险 $f: \mathbb{R}^d \to \mathbb{R}$。尽管泛化最终取决于未见数据上的期望风险（:numref:`subsec_empirical-risk-and-risk`），优化算法的首要任务是尽可能快速且可靠地降低经验目标 $f(\mathbf{x})$。传统非凸优化论述常强调陷入劣质局部极小值的风险；然而在高维神经网络中，主导训练动力学的是另外两种几何特征：**病态条件**（不同方向上的曲率悬殊）与**鞍点**。

<!--en:134ffc29-->
本节首先在病态二维二次山谷上分析梯度下降，建立曲率、最大稳定学习率与迭代步数之间的精确关系。随后考察高维损失曲面中的临界点、鞍点与高原，证明光滑函数的一般下降保证，展示学习率如何按锐度在局部极小值之间筛选（由此引出神经网络训练中的*稳定性边缘*），并引入*预处理*作为克服病态条件的对策。

<!--en:c523e94a-->
## 优化曲面与条件数

<!--en:85c9be8f-->
为单独剖析曲率不均的影响，考虑二维二次目标函数

<!--en:83fb3963-->
其唯一极小值位于原点。沿平缓轴 $x_1$ 的二阶导数（曲率）为 $\lambda_1 = 0.2$，沿陡峭轴 $x_2$ 的曲率为 $\lambda_2 = 4$，由此形成的狭长椭圆等高线构成了一道狭窄山谷。

<!--en:2efd081f-->
学习率为 $\eta > 0$ 的梯度下降按 $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$ 更新迭代点。由于 $\nabla f(\mathbf{x}) = (0.2 x_1, 4 x_2)$，两个坐标相互解耦并在每步按乘法演化：

<!--en:4f80d4cf-->
两个坐标对 $\eta$ 施加了相互牵制的约束：

<!--en:d505b673-->
* **稳定性上限（陡峭方向）**：陡峭坐标 $x_2$ 收缩当且仅当 $|1 - 4\eta| < 1$，这给出了刚性稳定性上限 $\eta < 0.5$。

<!--en:140eeafb-->
* **收敛步伐（平缓方向）**：对任意稳定步长 $\eta < 0.5$，平缓方向的收缩因子都满足 $1 - 0.2\eta > 0.9$，意味着每步最多只能消除 $x_1$ 上不到 $10\%$ 的剩余误差。

<!--en:949b3a7e-->
我们将山谷目标 `f_valley`、梯度 `valley_grad`、从 $(-5, -2)$ 出发的二维轨迹运行器 `train_2d` 以及朴素梯度下降步 `gd_2d` 存入 `d2l`，以便后续各节在同一曲面上评测所有优化器。

<!--en:d2765e7d-->
在略低于稳定性上限的 $\eta = 0.45$ 处，陡峭乘子为 $1 - 4(0.45) = -0.8$，因此 $x_2$ 每步都越过谷底并翻转符号，同时幅值收缩 $20\%$。与此同时，平缓乘子为 $1 - 0.2(0.45) = 0.91$，因此从 $(-5, -2)$ 出发走过 $30$ 步后，平缓坐标仍停在 $-5 \times 0.91^{30} \approx -0.3$ 附近。

<!--en:dd2480cb-->
在 $(0, 0.5]$ 上扫描 $\eta$ 可以看出，整体收敛时间（以两个坐标都降至初始距原点距离 $1\%$ 以内所需步数衡量）如何取决于平衡这两个因子：

<!--en:03ac74cf-->
最优步长令平缓与陡峭乘子的幅值相等，即 $1 - 0.2\eta = -(1 - 4\eta)$，解得 $\eta^\star = 2 / 4.2 \approx 0.476$，此时两个因子的幅值均为 $0.905$，收敛至 $1\%$ 需 $47$ 步。注意稳定性阈值附近的剧烈不对称性：略低于 $\eta^\star$ 取 $\eta = 0.45$ 仅多花两步（$49$ 步），而略高于它取 $\eta = 0.49$ 步数就翻倍有余（$113$ 步）。

<!--en:33000aa0-->
上述分析可直接推广到任意 $d$ 维正定二次函数 $f(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{H} \mathbf{x}$，其中海森矩阵 $\mathbf{H} \succ \mathbf{0}$ 对称。将 $\mathbf{x} = \sum_{i=1}^d c_i \mathbf{v}_i$ 按 $\mathbf{H}$ 的标准正交特征基展开（$\mathbf{H}\mathbf{v}_i = \lambda_i \mathbf{v}_i$ 且 $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max}$），梯度下降步便沿每个特征向量解耦：

<!--en:0f957214-->
稳定性要求对所有 $i$ 均有 $|1 - \eta\lambda_i| < 1$，由最大特征值主导：

<!--en:15c7183b-->
受此上限约束，沿最平缓特征向量 $\mathbf{v}_1$ 的进展仅取决于**条件数**

<!--en:521a64a5-->
将目标函数 $f$ 乘以正常数 $c > 0$ 会把所有特征值乘以 $c$ 并把稳定学习率除以 $c$，轨迹保持不变；无量纲比值 $\kappa$ 刻画了曲面固有的几何难度。令两端极值收缩因子相等 $1 - \eta\lambda_{\min} = -(1 - \eta\lambda_{\max})$，可得最优恒定学习率 $\eta^\star = 2 / (\lambda_{\min} + \lambda_{\max})$ 以及最坏情况单步收缩因子 $(\kappa - 1)/(\kappa + 1) \approx 1 - 2/\kappa$（:numref:`subsec_mdl-quadratic-model`）。因此，将误差缩减 $\epsilon$ 倍需要

<!--en:ee1ae004-->
步。在我们的山谷上（$\kappa = 4 / 0.2 = 20$，$\epsilon = 0.01$），该公式预测需要 $10 \log 100 \approx 46$ 步，与上文测得的 $47$ 步吻合。由于 $t$ 随 $\kappa$ 线性增长，任何标量学习率都无法克服病态条件；要加速收敛，必须改变更新方向本身。

<!--en:7515d192-->
## 临界点、鞍点与高原

<!--en:47e4b056-->
与凸二次碗不同，神经网络的损失曲面是非凸的，既存在许多满足 $\nabla f(\mathbf{x}) = \mathbf{0}$ 的**临界点**，也存在 $\|\nabla f(\mathbf{x})\|$ 微乎其微的**高原**。在二次可微函数 $f: \mathbb{R}^d \to \mathbb{R}$ 的任意临界点处，海森矩阵 $\mathbf{H} = \nabla^2 f(\mathbf{x})$ 的特征值决定了局部几何形态：

<!--en:5c047447-->
* **局部极小值**：全部 $d$ 个特征值严格为正（$\mathbf{H} \succ \mathbf{0}$）。

<!--en:10bfbbf9-->
* **局部极大值**：全部 $d$ 个特征值严格为负（$\mathbf{H} \prec \mathbf{0}$）。

<!--en:c852b5d9-->
* **鞍点**：$\mathbf{H}$ 兼具正特征值与负特征值，沿某些特征向量向上弯曲、沿另一些向下弯曲，如 $f(x, y) = x^2 - y^2$ 在原点处所示（:numref:`fig_mdl-opt-saddle`）。

<!--en:4f246c5d-->
* **退化临界点**：$\mathbf{H}$ 含有零特征值且不含异号特征值，因此需由高阶导数判定该点是极值点（如 $x^4$）还是拐点（如 $x^3$）。

<!--en:7b36a4b4-->
![鞍面 $z=x^2-y^2$ 沿 $x$ 方向取极小值、沿 $y$ 方向取极大值（左图），如过原点的两条截面所示（右图）。](../img/mdl-opt-saddle.svg)

<!--en:a7df9d17-->
在高维空间中，鞍点数量远超局部极小值。一个临界点要成为局部极小值，其全部 $d$ 个海森特征值都必须为正；按简单的随机符号启发式估算，全部 $d$ 个特征值为正的概率仅为 $2^{-d}$（随机矩阵理论也证实，对称随机矩阵的特征值在零两侧均匀分布，直到基准损失极低时才改变；见练习 :exref:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`）。神经网络上的海森实测同样表明，高损失处的临界点绝大多数是带有大量负特征值的鞍点，只有当损失降至很低时，负特征值比例才趋近于零 :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`。

<!--en:7a9b13c5-->
关键在于，**严格鞍点**（至少含一个负特征值 $\lambda < 0$ 的临界点）困不住梯度下降。沿曲率为 $-\mu < 0$ 的向下弯曲特征向量，每次梯度步都会将位移放大 $(1 + \eta\mu) > 1$ 倍。收敛进严格鞍点的初始化构成的稳定流形测度为零，因此从随机初始化出发的梯度下降以概率 1 逃离严格鞍点 :cite:`Lee.Simchowitz.Jordan.ea.2016`。从距山脊 $\delta$ 处起步，沿不稳定方向到达距离 $1$ 仅需 $\log(1/\delta)/\log(1 + \eta\mu) \approx \log(1/\delta)/(\eta\mu)$ 步——随 $\delta$ 对数增长，但与负曲率 $\mu$ 成反比。此外，哪怕 $\delta = 0$，小批量梯度噪声也会主动把迭代点踢下山脊（练习 :exref:`ex_optimization-intro-saddle-escape-time`）。

<!--en:663c7e0f-->
![从 $x=4$ 起最小化 $f(x)=\tanh x$ 会停滞在激活高原上：尽管不存在任何临界点，此处 $f'(4) \approx 0.0013$。](../img/mdl-opt-tanh-flat.svg)

<!--en:88102d7b-->
相比之下，当激活导数饱和时，即使没有任何临界点也会形成**高原**，例如 $f(x) = \tanh(x)$ 在 $x = 4$ 处（:numref:`fig_mdl-opt-tanh-flat`），此处 $f'(4) = 1 - \tanh^2(4) \approx 0.0013$，致使 $\eta = 1$ 的梯度下降要花 $370$ 步才能从 $x = 4$ 爬到 $x = 2$。在深度网络中，此类梯度消失（:numref:`sec_numerical_stability`）主要依靠架构设计消除：非饱和激活函数（:numref:`subsec_activation-functions`）、规范化层（:numref:`sec_batch_norm`）与残差连接（:numref:`sec_resnet`），从而将病态条件留作优化器面临的核心挑战。

<!--en:756fffb4-->
尽管神经网络损失在全局上是非凸的（例如，置换某一层的 $d$ 个隐藏单元会得到 $d!$ 个损失完全相同的不同参数向量，而它们的平均却坍缩为损失更高的单单元网络；见练习 :exref:`ex_optimization-intro-permutation-symmetric-minima`），任意迭代点附近的局部几何仍由其海森谱主导。深度网络的实证海森谱呈现出靠近零的庞大特征值主体，伴随少数很大的正离群特征值 :cite:`Ghorbani.Krishnan.Xiao.2019`。最大特征值称为**锐度** $\lambda_{\max}$，它为稳定学习率封顶，而平缓主体以 $\eta\lambda_i \ll 1$ 的速率缓步前行，在高维空间中重现了狭窄山谷瓶颈。

<!--en:9c9f1231-->
## 下降保证与极小值的稳定性

<!--en:0e58b42f-->
在非二次目标函数上，曲率随位置而变。为何 $2/\lambda_{\max}$ 规则依然主导步长稳定性？

<!--en:70f552e9-->
由一阶泰勒展开 $f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x})$ 及柯西–施瓦茨不等式可知，负梯度 $-\nabla f(\mathbf{x})$ 是局部最速下降方向。为保证有限步 $\mathbf{x} - \eta \nabla f(\mathbf{x})$ 确实降低 $f$，假设 $f$ 是 **$L$-光滑**的，即其梯度 $L$-利普希茨连续（一元情形下为 $|f'(y) - f'(x)| \le L|y - x|$，或 $|f''(x)| \le L$）。沿步长 $\epsilon$ 对斜率差积分，即可用一条曲率为 $L$ 的相切抛物线从上方界定 $f$：

<!--en:c89c9e7f-->
代入梯度步 $\epsilon = -\eta f'(x)$（在 $d$ 维中为 $\boldsymbol{\epsilon} = -\eta \nabla f(\mathbf{x})$，其中 $\|\nabla^2 f(\mathbf{x})\|_2 \le L$；:numref:`subsec_mdl-gd-smoothness`）即得**下降引理**：

<!--en:19f11827-->
只要 $0 < \eta < 2/L$，在任意非临界点处每一步梯度下降都严格降低 $f$，且在 $\eta = 1/L$ 处获得最大的保证单步降幅 $\|\nabla f(\mathbf{x})\|^2 / (2L)$。

<!--en:7e01987e-->
现在反过来看：在存在多个不同曲率局部极小值的损失曲面上固定学习率 $\eta$。在曲率为 $\lambda = f''(x^\star) > 0$ 的任意局部极小值 $x^\star$ 附近，一步梯度更新将微小位移 $x - x^\star$ 乘以 $1 - \eta\lambda$。因此：

<!--en:71382c94-->
* 若 $\lambda < 2/\eta$，则 $|1 - \eta\lambda| < 1$，该极小值**线性稳定**（吸引附近迭代点）。

<!--en:1720bba9-->
* 若 $\lambda > 2/\eta$，则 $1 - \eta\lambda < -1$，该极小值**不稳定**（排斥任何未恰好落在 $x^\star$ 上的迭代点）。

<!--en:c2b5109c-->
可见，学习率 $\eta$ 是按**锐度**而非深度筛选局部极小值：梯度下降只能收敛到锐度满足 $\lambda_{\max} \le 2/\eta$ 的极小值。我们可在 $f(x) = x\cos(0.15\pi x)$ 上直接观察这一筛选效应：该函数在 $x = 7.27$ 附近有一个较深、较尖的极小值（$f'' \approx 1.81$），在 $x = -1.83$ 附近有一个较浅、较平的极小值（$f'' \approx 0.98$），汇总于 :numref:`tab_gd-minima-factors`。

<!--en:83c657aa-->
:$f(x) = x \cos(0.15\pi x)$ 两个极小值处的局部曲率 $f''$ 与单步位移乘子 $1 - \eta f''$。

<!--en:ead7e82f-->
| 极小值 | 曲率 $f''$ | $\eta = 0.5$ 时的乘子 | $\eta = 2$ 时的乘子 |

<!--en:3b521c87-->
| 深极小值（$x = 7.27$） | $1.81$ | $0.09$（稳定） | $-2.62$（不稳定） |

<!--en:2bedc04a-->
| 浅极小值（$x = -1.83$） | $0.98$ | $0.51$（稳定） | $-0.96$（稳定） |

<!--en:e8267423-->
先定义一维梯度下降运行器 `gd` 与轨迹绘图函数 `show_trace`：

<!--en:23790a13-->
接着定义 $f(x) = x\cos(0.15\pi x)$ 及其一阶导数 `f_cos_grad` 和二阶导数 `f_cos_hess`：

<!--en:daa4da53-->
在两个局部极小值处计算 `f_cos_hess`，并从 $x = 10$ 出发在 $\eta \in \{0.5, 2\}$ 下运行 `gd`，即可展示稳定性上限 $2/\eta$ 如何在深尖极小值与浅平极小值之间做出选择：

<!--en:65595e50-->
从 $x = 10$ 出发，$\eta = 0.5$（$2/\eta = 4 > 1.81$）的运行迅速收敛到 $x = 7.269$ 处的深极小值。而在 $\eta = 2$（$2/\eta = 1 < 1.81$）下，深极小值不稳定（$1 - \eta f'' = -2.62$），迭代点转而落入 $x = -1.83$ 附近更平坦的极小值，那里 $f'' = 0.98 < 2/\eta$。

<!--en:bcc1ee4c-->
## 稳定性边缘

<!--en:6f3a90a7-->
在神经网络训练中，锐度 $\lambda_{\max}$ 与稳定性极限 $2/\eta$ 之间的关系变为动态过程。:citet:`Cohen.Kaur.Li.ea.2021` 证明，在全批量梯度下降下，随着损失下降，海森锐度 $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ 持续攀升（**渐进锐化**），直至触及稳定性阈值 $2/\eta$。此后模型并不发散，而是让锐度在剩余训练全程盘旋于 $2/\eta$ 附近，同时损失继续非单调下降。这一工作状态称为**稳定性边缘**。

<!--en:98db8fe3-->
我们可以在一个 25 参数的单隐藏层 $\tanh$ 网络上直接测量这一现象，用它拟合 $[-2, 2]$ 上 $y = \sin(3x)$ 的 $16$ 个采样点。由于 $d = 25$，我们能够跨越 $10$ 组随机初始化，分别在 $\eta = 0.4$（$2/\eta = 5$）和 $\eta = 0.25$（$2/\eta = 8$）下每隔 $500$ 步精确计算 $25 \times 25$ 海森矩阵及其最大特征值 $\lambda_{\max}$。

<!--en:0dbea375-->
从十组共享初始化 `P0` 出发，在 $\eta = 0.4$（$2/\eta = 5$）与 $\eta = 0.25$（$2/\eta = 8$）下运行 `gd_sharpness`，统计初始与最终锐度、最终损失以及后期损失上升的步数占比：

<!--en:476ad81c-->
在全部 $20{,}000$ 步中绘制按稳定性阈值规范化的锐度 $\lambda_{\max} / (2/\eta)$，可见两个学习率下的锐度均向稳定性边缘 $1$ 攀升：

<!--en:3e5078ba-->
从完全相同的初始化出发，规范化锐度 $\lambda_{\max} / (2/\eta)$ 攀升至 $1$ 并在此走平：$\eta = 0.4$ 的运行停在锐度 $\lambda_{\max} \approx 5.0$，而 $\eta = 0.25$ 的多数运行攀升至 $\lambda_{\max} \approx 8.0$。并非每次运行都会触及该阈值：在 $\eta = 0.25$ 下，少数初始化在锐度升到 $8$ 之前就已拟合完数据，从而停在阈值略下方，几乎没有任何损失上升的步骤。对于抵达阈值 $2/\eta$ 的运行，随着迭代点沿最陡特征向量振荡（$1 - \eta\lambda_{\max} \approx -1$）并沿其余 $24$ 个较平缓方向继续下降，损失通常在约 $50\%$ 的步骤中上升。每当 $\lambda_{\max}$ 短暂超过 $2/\eta$，沿最陡特征向量增长的振荡就会与损失的三阶导数耦合，诱发朝向更平坦区域的恢复漂移，将 $\lambda_{\max}$ 稳定在 $2/\eta$ :cite:`Damian.Nichani.Lee.2023`。这种自稳定机制也解释了为何在训练初期逐步抬高 $\eta$（*学习率预热*，:numref:`sec_scheduler`）能引导网络进入足够平坦、足以承受峰值学习率的区域 :cite:`Kalra.Barkeshli.2024`。

<!--en:d08779fa-->
上述实验使用的是全批量梯度下降，而本章其余部分采用动量法、Adam 与小批量训练。稳定性边缘在这三者下依然存在，只是各自的阈值不同。系数为 $\beta$ 的重球动量（:numref:`sec_momentum`）将稳定性极限从 $\eta\lambda_{\max} < 2$ 提高到 $\eta\lambda_{\max} < 2(1 + \beta)$，锐度也相应稳定在 $2(1 + \beta)/\eta$ :cite:`Cohen.Kaur.Li.ea.2021`。Adam（:numref:`sec_adam`）将更新步的每个坐标除以各自的梯度尺度，因此稳定下来的是经相同重缩放后海森矩阵的锐度，即*预处理锐度*；在 Adam 常用的动量系数 $\beta_1 = 0.9$ 下，其阈值约为 $38/\eta$ :cite:`Cohen.Ghorbani.Krishnan.ea.2022`。使用小批量梯度时，锐度会在低于 $2/\eta$ 处停止上升，且批量越小停止得越早。无论哪种情形，更大的学习率都意味着更低的锐度上限，因此预热的论据同样适用于下文使用的所有优化器。

<!--en:e8d4eee5-->
## 牛顿法与预处理

<!--en:ec1d3e77-->
### 二阶更新步与牛顿法

<!--en:f517e9d9-->
为何梯度下降在山谷 :eqref:`eq_opt-intro-valley` 上举步维艰？在 $(-5, -2)$ 处，负梯度 $(1, 8)$ 几乎直指陡壁对面，而非指向原点 $(0, 0)$。陡峭坐标 $x_2$ 需要 $\eta = 1/4 = 0.25$ 才能一步直达谷底，而平缓坐标 $x_1$ 需要 $\eta = 1/0.2 = 5$。

<!--en:1e595d30-->
**牛顿法**通过最小化 $\mathbf{x}$ 处的二阶泰勒近似，为每个方向赋予各自局部曲率的倒数：

<!--en:d6c8fd3b-->
令关于 $\boldsymbol{\epsilon}$ 的梯度为零，即得牛顿更新：

<!--en:cd95b0ad-->
对任意正定二次函数，二阶展开精确成立，因此无论条件数 $\kappa$ 多大，单步牛顿更新即可直达极小值。在一般光滑函数的正则局部极小值附近，牛顿法实现*二阶收敛*，每步将有效数字位数翻倍（:numref:`sec_mdl-curvature-methods`）。

<!--en:3d9d55e9-->
尽管局部收敛神速，精确牛顿步在深度神经网络中仍不切实际，原因有三：

<!--en:938d161e-->
1. **计算开销**：即便借助海森–向量积（:numref:`subsec_mdl-hvp`）避免存储 $d \times d$ 海森矩阵（$d = 10^9$ 时有 $10^{18}$ 个元素），迭代求解 $\mathbf{H}\boldsymbol{\epsilon} = -\nabla f(\mathbf{x})$ 每次参数更新仍需数十趟反向传播。

<!--en:cde0ae3e-->
2. **负曲率**：由于 $\mathbf{H}$ 对所有临界点一视同仁，除非施加阻尼或绝对谱投影修正（:numref:`subsec_mdl-why-not-newton`），否则负特征值会翻转更新方向，将迭代点推向上坡趋近鞍点或局部极大值。

<!--en:328b7123-->
3. **对小批量噪声敏感**：对接近零的含噪曲率估计求逆会灾难性地放大采样噪声。

<!--en:f2476681-->
### 对角预处理

<!--en:7ade00dd-->
实用深度学习优化器不对完整海森矩阵求逆，而是保留二阶方法中负担得起的核心思想：用廉价的曲率估计重缩放每个坐标（或层矩阵）。一般而言，形如 $\mathbf{x} \leftarrow \mathbf{x} - \eta \mathbf{P}^{-1} \nabla f(\mathbf{x})$ 的更新称为**预处理梯度下降**，其中**预条件子** $\mathbf{P}$ 用于降低 $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$ 的有效条件数。

<!--en:024afb21-->
最简单的选择是**对角预条件子** $\mathbf{P} = \operatorname{diag}(\mathbf{H})$，它将梯度的每个坐标除以各自的二阶导数：

<!--en:cecab97c-->
在 $\operatorname{diag}(\mathbf{H}) = (0.2, 4)$ 的轴对齐山谷上，:eqref:`eq_gd-diag-precond` 每步以相同因子 $1 - \eta$ 收缩两个坐标，将有效条件数从 $\kappa = 20$ 压至 $1$。取 $\eta = 0.5$ 时，两个坐标仅需 $7$ 步（$0.5^7 \approx 0.0078$）而非 $47$ 步就双双跌破初值的 $1\%$：

<!--en:1cc82bdf-->
在深度网络中，我们既无法直接拿到 $\operatorname{diag}(\mathbf{H})$，主曲率方向也不与坐标轴对齐（将山谷旋转 $45^\circ$ 会使 $\mathbf{H}$ 的对角元相等，令对角预处理完全失效；见练习 :exref:`ex_gd-diagonal-preconditioning`）。后续各节将逐一破解这两项局限：Adam（:numref:`sec_adam`）利用梯度平方在线估计逐坐标尺度，而动量法（:numref:`sec_momentum`）与 Muon（:numref:`sec_muon`）则沿非轴对齐方向加速前行。不过在此之前，我们先考察当精确梯度被含噪小批量估计取代时会发生什么（:numref:`sec_sgd`）。

<!--en:30ac03ff-->
## 小结

<!--en:ec32a070-->
在海森特征值为 $\lambda_{\min} \le \cdots \le \lambda_{\max}$ 的正定二次型上，梯度下降稳定当且仅当 $\eta < 2/\lambda_{\max}$，而在最优恒定步长 $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ 下达到相对精度 $\epsilon$ 需 $t \approx (\kappa/2)\log(1/\epsilon)$ 步，其中 $\kappa = \lambda_{\max}/\lambda_{\min}$ 为条件数。在高维非凸损失曲面上，高损失临界点主要是严格鞍点，梯度下降会沿负曲率特征向量将其逃离；激活高原多由现代激活函数、规范化层与残差连接消除。对任意 $L$-光滑目标，下降引理保证只要 $0 < \eta < 2/L$ 就单调下降；反过来，固定学习率 $\eta$ 会使锐度超过 $2/\eta$ 的任何极小值失稳，全批量神经网络训练则渐进锐化直至 $\lambda_{\max}$ 盘旋在*稳定性边缘* $2/\eta$ 附近。用曲率预条件子重缩放梯度可降低有效条件数，而对角预处理以 $O(d)$ 内存消除轴对齐病态条件，由此引出 :numref:`sec_adam` 的自适应逐坐标方法。

<!--en:2294243a-->
## 练习

<!--en:66808e51-->
1. [code] **鞍点逃离时间**。考虑 $\mu > 0$（向下曲率 $2\mu$）的鞍面 $f(x, y) = x^2 - \mu y^2$，以学习率 $\eta$ 从 $(1, \delta)$ 启动梯度下降。
    1. 证明当 $\eta\mu$ 较小时，到达 $|y| \geq 1$ 所需步数约为 $\log(1/\delta)/(2\eta\mu)$。在 $\delta = 10^{-2}$、$\eta = 0.1$ 与 $\mu \in \{1, 0.01\}$ 下数值验证该估计，并与将曲率为 $2\mu$ 的正曲率坐标缩小 $\delta$ 倍所需步数对比。
    1. 设 $\mu = 1$ 且 $\delta = 0$，向每次梯度求值加入标准差 $\sigma \in \{10^{-3}, 10^{-1}\}$ 的零均值高斯噪声，测量逃离时间。将结果与 :numref:`subsec_opt-intro-saddles` 的零测度稳定流形结论联系起来。
   :exlabel:`ex_optimization-intro-saddle-escape-time`

<!--en:c64c26be-->
1. [code] **学习率与锐度**。一个两层标量线性网络在输入 $1$ 上预测 $ab$，采用平方损失 $\ell(a, b) = \frac{1}{2}(ab - 1)^2$，因此双曲线 $ab = 1$ 上的每一点都是全局极小值点。
    1. 证明 $ab = 1$ 上极小值点 $(a, b)$ 处的海森最大特征值为 $\lambda_{\max} = a^2 + b^2$。哪些极小值点最平坦？
    1. 从 $(a, b) = (4, 0.1)$ 出发，在 $\eta \in \{0.05, 0.1, 0.15, 0.2\}$ 下各运行 $200$ 步梯度下降，将最终锐度 $\lambda_{\max}$ 与稳定性阈值 $2/\eta$ 对比。
   :exlabel:`ex_optimization-intro-learning-rate-sharpness`

<!--en:c83dc797-->
1. **置换对称极小值与非凸性**。● 设 $\boldsymbol{\theta}^\star$ 为含 $d \ge 2$ 个隐藏单元的单隐藏层 MLP 的局部极小值，且不存在两个传入权重完全相同的隐藏单元。
    1. 证明置换隐藏单元会得到 $d!$ 个损失相同的不同参数向量，并证明若损失为凸函数，它们的平均也将是全局极小值，且等价于单隐藏单元网络。
    1. 对 $\tanh$ 激活函数，指出每个隐藏单元的符号翻转对称性，并给出由此产生的等价极小值总数。
   :exlabel:`ex_optimization-intro-permutation-symmetric-minima`

<!--en:6a1d80b4-->
1. **对称随机矩阵的特征值**。● 设 $\mathbf{M}$ 为对称 $k \times k$ 随机矩阵，其独立元素 $M_{ij} = M_{ji}$（$i \le j$）采自对称分布 $p_{ij}(x) = p_{ij}(-x)$ :cite:`Wigner.1958`。
    1. 证明均匀随机选取的 $\mathbf{M}$ 的特征值 $\lambda$ 满足 $P(\lambda > 0) = P(\lambda < 0)$，并利用 $[-2\sigma, 2\sigma]$ 上的维格纳半圆律说明单个大尺寸样本 $\mathbf{M}/\sqrt{k}$ 中负特征值的极限比例。
    1. 对 $k = 2$ 且 $M_{ii} \sim \mathcal{N}(0, 1)$、$M_{12} \sim \mathcal{N}(0, 1/2)$，计算两个特征值均为正的精确概率，并与独立抛硬币估计 $2^{-2}$ 对比。
   :exlabel:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`

<!--en:aa3677ed-->
1. **多步下降保证**。设 $f$ 为 $L$-光滑且有下界 $f^\star$，以 $\eta = 1/L$ 从 $\mathbf{x}_0$ 运行梯度下降。
    1. 将 :eqref:`gd-guarantee` 跨 $T$ 步求和，证明 $\min_{0 \le t < T} \|\nabla f(\mathbf{x}_t)\|^2 \le 2L\,(f(\mathbf{x}_0) - f^\star)/T$。该上界需要凸性假设吗？
    1. 在从 $(-5, -2)$ 出发、$T = 100$ 的山谷实验中，将该上界与迭代点实际达到的梯度平方范数对比。
   :exlabel:`ex_gd-guarantee-long-run`

<!--en:12e58a20-->
1. [code] **触手可及的极小值与边缘下方运行**。
    1. 找出 $f(x) = x\cos(0.15\pi x)$ 在 $(-20, 30)$ 上的四个局部极小值，计算各处的 $f''$ 与稳定性阈值 $2/f''$，并在距各极小值 $0.01$ 处初始化，分别以阈值的 $0.9\times$ 和 $1.1\times$ 测试梯度下降。
       :exlabel:`ex_gd-minima-within-reach`
    1. 在 :numref:`subsec_gd-edge-of-stability` 的 25 参数网络上，先预测 `gd_sharpness(0.5, P0)` 的最终锐度再运行验证；随后在 $\eta = 0.1$ 下测试 $50{,}000$ 步（$2/\eta = 20$），解释为何在触及 $2/\eta$ 之前就拟合完数据的运行保持单调下降（`rising = 0%`）。
       :exlabel:`ex_gd-below-the-edge`

<!--en:aca2846c-->
1. [code] **旋转下的对角预处理与牛顿法收敛阶**。●
    1. 通过 $\mathbf{H}_\theta = \mathbf{R}_\theta \operatorname{diag}(0.2, 4)\mathbf{R}_\theta^\top$ 将山谷旋转角度 $\theta$。计算对角预处理海森矩阵 $\mathbf{D}^{-1/2}\mathbf{H}_\theta\mathbf{D}^{-1/2}$（其中 $\mathbf{D} = \operatorname{diag}(\mathbf{H}_\theta)$）的条件数随 $\theta$ 的变化，并在 $\theta = 45^\circ$ 处数值验证对角预处理退化为标量学习率缩放，$\kappa = 20$ 不变。
       :exlabel:`ex_gd-diagonal-preconditioning`
    1. 在 $f(x) = \cosh(0.5x)$ 上从 $x_0 = 10$ 运行一维牛顿法 $x_{t+1} = x_t - f'(x_t)/f''(x_t)$，估计 $0$ 附近 $|x_{t+1}| \approx C|x_t|^p$ 中的局部收敛阶 $p$，并从 $x - 2\tanh(0.5x)$ 的泰勒展开推导 $p = 3$。
       :exlabel:`ex_gd-newton-order`

<!--en:29170301-->
[讨论](https://d2l.discourse.group/t/351)

<!--en:4001df12-->
损失曲面与梯度下降<br>**病态山谷 · 条件数 κ · 鞍点与高原 · 下降引理 · 稳定性边缘 · 预处理**

<!--en:95a80165-->
::: {.slide title="为何梯度下降步履蹒跚或瞬间发散"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:b528e02e-->
- **经验风险最小化**：在高维空间（$d \gg 10^6$）执行 $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$ 时，主导全局的并非劣质局部极小值，而是三大几何性质：

<!--en:173f3909-->
- **1. 病态条件（$\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$）**：悬殊的曲率比值将稳定步长封顶于 $\eta < 2/\lambda_{\max}$，令平缓方向进展受阻。

<!--en:47e0f47f-->
- **2. 高维鞍点与渐进锐化**：高损失临界点绝大多数是鞍点，而锐度 $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ 会动态攀升直至停在 $2/\eta$。

<!--en:79117233-->
::: {.slide title="二次山谷：曲率 0.2 与 4.0"}

<!--en:805524a0-->
[二次模型]{.kicker}

<!--en:0c66987e-->
考虑轴对齐山谷 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$，其梯度为 $\nabla f(\mathbf{x}) = (0.2x_1, 4x_2)$，曲率为 $\lambda_1 = 0.2, \lambda_2 = 4.0$：

<!--en:91bab1ba-->
- **解耦乘法更新**：
  $$x_i \leftarrow (1 - \lambda_i \eta)\, x_i$$

<!--en:35a21bd3-->
- **稳定性上限（$x_2$，$\lambda_2 = 4$）**：收缩条件 $|1 - 4\eta| < 1$ 要求 **$\eta < 0.5$**。

<!--en:ce115c2a-->
- **收敛步伐（$x_1$，$\lambda_1 = 0.2$）**：对任意稳定 $\eta < 0.5$，平缓乘子满足 $1 - 0.2\eta > 0.9$，每步消除的 $x_1$ 误差 $<10\%$。

<!--en:bec8f0c0-->
::: {.slide title="η = 0.45 下的动力学：陡壁振荡对比谷底缓行"}

<!--en:06892055-->
[山谷轨迹]{.kicker}

<!--en:3558836f-->
- 在 $\eta = 0.45$（略低于稳定性上限 $2/\lambda_2 = 0.5$）处，从 $(-5, -2)$ 出发的两个坐标以悬殊速率演化：
  - **陡壁（$x_2$）**：乘子 $1 - 4(0.45) = -0.80$ 每步翻转符号，越过谷底的同时幅值每步收缩 $20\%$。
  - **谷底（$x_1$）**：乘子 $1 - 0.2(0.45) = 0.91$ 无变号地单调蠕行；$30$ 步后 $x_1 \approx -5 \times 0.91^{30} \approx -0.30$。

<!--en:231a1261-->
- $(-5, -2)$ 处的负梯度 $(1, 8)$ 几乎直指陡壁对面，而非指向原点。

<!--en:cddce95a-->
::: {.slide title="平衡两轴：最优步长 η* = 0.476"}

<!--en:9a07be39-->
[步长扫描]{.kicker}

<!--en:e9e5fc20-->
- 收敛要求*两个*坐标都缩至初始距离的 $1\%$ 以下：
  $$1 - \lambda_1 \eta^\star = -(1 - \lambda_2 \eta^\star)$$

<!--en:9dcbfe02-->
- 解得 $\eta^\star = \frac{2}{\lambda_1 + \lambda_2} = \frac{2}{4.2} \approx 0.476$，两乘子幅值均为 $0.905$，**$47$ 步**达 $1\%$。

<!--en:520e0613-->
- **$\eta^\star$ 上方的陡崖**：略降至 $\eta = 0.45$ 仅多花 $2$ 步（$49$ 步），略升至 $\eta = 0.49$ 步数就翻倍有余（$113$ 步）。

<!--en:9c5f5f8e-->
::: {.slide title="一般二次型与条件数 κ"}

<!--en:369fb24d-->
[特征基分析]{.kicker}

<!--en:018a23dd-->
- **解耦特征模态**：对特征值满足 $0 < \lambda_{\min} \le \cdots \le \lambda_{\max}$ 的 $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{H}\mathbf{x}$，各特征向量 $\mathbf{v}_i$ 独立按 $(1 - \eta\lambda_i)^t$ 收缩。

<!--en:64bd6682-->
- **全局稳定性上限**：所有模态均收缩要求 $|1 - \eta\lambda_i| < 1$，瓶颈在于最陡模态：**$\eta < 2/\lambda_{\max}$**。

<!--en:b546660e-->
- **条件数 $\kappa = \lambda_{\max}/\lambda_{\min}$**：取 $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$ 时最坏单步收缩为 $\frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$，共需 **$t \approx \frac{\kappa}{2}\ln\frac{1}{\epsilon}$** 步。

<!--en:3ba3d9ca-->
::: {.slide title="临界点：为何高维空间由鞍点主导"}

<!--en:a864f85b-->
[非凸几何]{.kicker}

<!--en:de5f0258-->
在任意临界点（$\nabla f(\mathbf{x}) = \mathbf{0}$）处，海森矩阵 $\mathbf{H} = \nabla^2 f(\mathbf{x})$ 的特征值决定局部几何：

<!--en:7cd7cdfc-->
- **局部极小值（$\mathbf{H} \succ \mathbf{0}$）**：全部 $d$ 个特征值严格为正。

<!--en:bbb81a1a-->
- **局部极大值（$\mathbf{H} \prec \mathbf{0}$）**：全部 $d$ 个特征值严格为负。

<!--en:99b4182e-->
- **鞍点**：兼具正负特征值（如 $z = x^2 - y^2$）。

<!--en:694c6396-->
- **高损失极小值的组合稀缺性**：若高损失处特征值符号大致对称分布于零两侧，全部 $d$ 个特征值为正的概率约为 $\sim 2^{-d}$，因此高损失临界点压倒性地是**鞍点**。

<!--en:7d69cbdc-->
::: {.slide title="为何严格鞍点困不住梯度下降"}

<!--en:2254ea91-->
[逃离鞍点]{.kicker}

<!--en:51809a55-->
- **沿不稳定模态指数排斥**：在含负特征值 $\lambda = -\mu < 0$ 的严格鞍点处，每步梯度都会放大位移 $c_t$：
  $$c_{t+1} = (1 + \eta\mu)\, c_t$$

<!--en:f614500b-->
- **零测度稳定流形**：随机初始化以概率 $1$ 在不稳定方向上具有非零投影（Lee 等，2016）。

<!--en:70cc3e66-->
- **对数级逃离时间**：从初始偏移 $\delta > 0$ 逃至距离 $1$ 仅需 $t \approx \frac{\ln(1/\delta)}{\eta\mu}$ 步——即便 $\delta = 0$，小批量噪声也会把迭代点踢下山脊。

<!--en:600960cb-->
::: {.slide title="激活高原对比离群–主体海森谱"}

<!--en:74fc93cd-->
[高原与神经谱]{.kicker}

<!--en:53449900-->
- **激活高原**：无需任何临界点，饱和非线性也会制造大片平坦区域——$f(x) = \tanh(x)$ 在 $x = 4$ 处 $f'(4) = 1 - \tanh^2(4) \approx 0.0013$，$\eta = 1$ 的梯度下降单是从 $x = 4$ 爬到 $x = 2$ 就要 $370$ 步。

<!--en:a5a6c253-->
- **架构缓解**：现代网络借助 ReLU/GELU 激活、LayerNorm/BatchNorm 与残差连接消除饱和高原。

<!--en:b5f2df5e-->
- **实证海森谱**：遗留下来的正是严重的**病态条件**：靠近零的庞大特征值主体加少数很大的正离群值，其最大值（**锐度** $\lambda_{\max}$）将步长封顶于 $\eta < 2/\lambda_{\max}$。

<!--en:2567003f-->
::: {.slide title="L-光滑性与下降引理"}

<!--en:93d69e5c-->
[非二次保证]{.kicker}

<!--en:b83f2c8f-->
- **二次上界（$L$-光滑性）**：若处处满足 $\|\nabla^2 f(\mathbf{x})\|_2 \le L$，则 $f(\mathbf{x}+\boldsymbol{\epsilon}) \le f(\mathbf{x}) + \boldsymbol{\epsilon}^\top\nabla f(\mathbf{x}) + \frac{L}{2}\|\boldsymbol{\epsilon}\|^2$。

<!--en:47ef1e19-->
- **下降引理（$\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x})$）**：
  $$f(\mathbf{x} - \eta\nabla f(\mathbf{x})) \le f(\mathbf{x}) - \eta\Big(1 - \frac{\eta L}{2}\Big)\|\nabla f(\mathbf{x})\|^2$$

<!--en:f6b484df-->
- **保证下降**：任意 $0 < \eta < 2/L$ 都严格降低 $f$，且 $\eta = 1/L$ 给出最大保证单步降幅 $\frac{\|\nabla f\|^2}{2L}$。

<!--en:086e89cd-->
::: {.slide title="学习率如何按锐度筛选极小值"}

<!--en:787edb90-->
[极小值的线性稳定性]{.kicker}

<!--en:7cc06f81-->
- **曲率滤波器**：在曲率为 $\lambda = f''(x^\star) > 0$ 的极小值 $x^\star$ 附近，单步将位移 $x - x^\star$ 乘以 $1 - \eta\lambda$：
  - **稳定（$\lambda < 2/\eta$）**：$|1 - \eta\lambda| < 1$ 将迭代点吸引至 $x^\star$。
  - **不稳定（$\lambda > 2/\eta$）**：$1 - \eta\lambda < -1$ 将迭代点弹出盆地。

<!--en:b20f8be8-->
- **在 $f(x) = x\cos(0.15\pi x)$ 上**：$\eta = 0.5$（$2/\eta = 4$）时深而尖的极小值（$f'' = 1.81$）与浅而平的极小值（$f'' = 0.98$）均稳定；抬高至 $\eta = 2.0$（$2/\eta = 1$）会令深极小值失稳（$-2.62$），迫使迭代点落入平坦极小值。

<!--en:5230d79b-->
::: {.slide title="实战中的锐度筛选：η = 0.5 对比 η = 2.0"}

<!--en:acde40e1-->
[实证演示]{.kicker}

<!--en:d7a6b308-->
- 在 $f(x) = x\cos(0.15\pi x)$ 上从 $x_0 = 10$ 出发：
  - **$\eta = 0.5$（$2/\eta = 4 > 1.81$）**：迅速收敛到 $x = 7.269$ 处深而尖的极小值。
  - **$\eta = 2.0$（$2/\eta = 1 < 1.81$）**：深极小值失稳（$1 - \eta f'' = -2.62$），迭代点被弹出深盆地，落入 $x = -1.83$ 附近更浅更平的极小值（$f'' = 0.98 < 1$）。

<!--en:998dde88-->
- **核心原则**：学习率 $\eta$ 按**曲率**（$\lambda_{\max} \le 2/\eta$）而非损失深度筛选解。

<!--en:a8e66899-->
::: {.slide title="渐进锐化与稳定性边缘"}

<!--en:da8a976d-->
[神经网络动力学]{.kicker}

<!--en:f98549cb-->
- 在全批量梯度下降训练的神经网络中，海森锐度 $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ 并非静止——它随损失下降而**持续攀升**（**渐进锐化**，Cohen 等，2021）。

<!--en:e5230551-->
- 在拟合 $y = \sin(3x)$ 的 25 参数 $\tanh$ 多层感知机上，我们跨 $10$ 组随机初始化每 $500$ 步精确计算 $25 \times 25$ 海森矩阵：
  - 规范化锐度 $\frac{\lambda_{\max}}{2/\eta}$ 持续攀升直至触及 **$1.0$**（$\lambda_{\max} \approx 2/\eta$），随后在余下训练中走平。

<!--en:2c875903-->
::: {.slide title="稳定性边缘处：非单调下降" layout="tall-output"}

<!--en:b892d649-->
[2/η 处的自稳定]{.kicker}

<!--en:621b785e-->
- **全部 $10$ 组随机初始化**：$\eta = 0.4$ 的运行停在锐度 $\lambda_{\max} \approx 5.0 = 2/0.4$；$\eta = 0.25$ 的多数运行攀升更高，达 $\lambda_{\max} \approx 8.0 = 2/0.25$（少数先拟合完数据而停在略下方，上升步比例 $\approx 0\%$）。

<!--en:61634499-->
- **为何运行不发散**？一旦 $\lambda_{\max}$ 短暂超过 $2/\eta$，沿最陡特征向量增长的振荡（$1 - \eta\lambda_{\max} \approx -1$，使 $\sim 50\%$ 的步骤损失上升）与损失三阶导数耦合，将迭代点推向更平坦区域（Damian 等，2023）。

<!--en:f1709aa0-->
::: {.slide title="牛顿法以及为何精确海森求逆会失效"}

<!--en:f20fdef3-->
[二阶优化]{.kicker}

<!--en:2102cae4-->
- **牛顿步（$\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1}\nabla f(\mathbf{x})$）**：将每个特征方向按 $1/\lambda_i$ 重缩放，使 $\kappa \to 1$，在 $1$ 步内即可求解任意正定二次型。

<!--en:e2201d53-->
- **为何精确牛顿步在深度学习中失效**：
  1. **$O(d^2)$ 存储与 $O(d^3)$ 求逆**：$d = 10^9$ 时 $\mathbf{H}$ 有 $10^{18}$ 个元素。
  2. **吸引至鞍点**：负特征值 $\lambda_i < 0$ 翻转步长方向，将迭代点*推向上坡*趋近鞍点或极大值。
  3. **噪声放大**：对接近零的含噪曲率估计求逆会引爆小批量方差。

<!--en:6c1d068c-->
::: {.slide title="对角预处理：重缩放每个坐标"}

<!--en:5e0396e7-->
[廉价曲率缩放]{.kicker}

<!--en:bf70c3dc-->
- **预处理梯度下降** $\mathbf{x} \leftarrow \mathbf{x} - \eta\mathbf{P}^{-1}\nabla f(\mathbf{x})$ 用廉价的 $O(d)$ 近似 $\mathbf{P}$ 替代 $\mathbf{H}$，降低 $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$ 的有效条件数。

<!--en:1312c5d0-->
- **对角预处理（$\mathbf{P} = \operatorname{diag}(\mathbf{H})$）**：
  $$x_i \leftarrow x_i - \eta\,\frac{\partial_i f(\mathbf{x})}{H_{ii}}$$

<!--en:8248b32e-->
- 在我们的轴对齐山谷（$\operatorname{diag}(\mathbf{H}) = (0.2, 4)$）上，两坐标均按 $1 - \eta$ 收缩，将 $\kappa = 20 \to 1$，在 $\eta = 0.5$ 下仅需 **$7$ 步**（$0.5^7 \approx 0.0078$）而非 $47$ 步即达 $1\%$ 误差。

<!--en:e97a3476-->
::: {.slide title="概念自测：条件数、稳定性与锐度"}

<!--en:929b7671-->
[概念自测]{.kicker}

<!--en:14696181-->
为以下各场景求出精确数值答案：

<!--en:e48c33c7-->
1. **条件数与步数**：某二次目标的特征值范围从 $\lambda_{\min} = 0.05$ 到 $\lambda_{\max} = 10$。最大稳定学习率 $\eta_{\max}$、条件数 $\kappa$，以及在 $\eta^\star$ 下达到 $\epsilon = e^{-4} \approx 1.8\%$ 误差所需的近似步数 $t \approx \frac{\kappa}{2}\ln(1/\epsilon)$ 分别是多少？

<!--en:f64231bc-->
2. **稳定性边缘预测**：在 25 参数 $\tanh$ 网络上，若以 $\eta = 0.5$ 运行全批量梯度下降，渐进锐化将在哪个海森锐度 $\lambda_{\max}$ 处走平？

<!--en:351a2bed-->
3. **旋转山谷陷阱**：若将 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ 旋转 $45^\circ$，旋转后海森矩阵的对角元 $H_{11}, H_{22}$ 是多少？经对角预处理后的条件数又是多少？

<!--en:557b98b6-->
**答案**：

<!--en:babefb6b-->
1. **$\eta_{\max} = 2/\lambda_{\max} = 0.2$**；**$\kappa = 10 / 0.05 = 200$**；**$t \approx \frac{200}{2} \times 4 = 400$ 步**。

<!--en:03562ec1-->
2. 锐度将停在稳定性上限 **$\lambda_{\max} \approx 2/\eta = 2/0.5 = 4.0$**。

<!--en:a57d0640-->
3. 在 $45^\circ$ 处，$H_{11} = H_{22} = \frac{0.2 + 4.0}{2} = 2.1$ 完全相等。除以 $\operatorname{diag}(\mathbf{H})$ 仅将 $\eta$ 缩放 $1/2.1$，**$\kappa = 20$ 丝毫不变**，由此引出动量法（§{sec_momentum}）与全矩阵预处理（§{sec_muon}）。

<!--en:780920cf-->
::: {.slide title="小结：损失曲面、条件数与梯度下降"}

<!--en:c5a222f8-->
[本节要点]{.kicker}

<!--en:75261ab7-->
| 概念 / 现象 | 数学公式 | 缩放与稳定性表现 | 实践启示 |

<!--en:ace98ed6-->
| **二次稳定性上限** | $\eta < \frac{2}{\lambda_{\max}}$ | 若 $\eta\lambda_{\max} \ge 2$，最陡特征向量变号并发散 | 最陡海森离群值封顶全局学习率 |

<!--en:74069387-->
| **条件数 $\kappa$** | $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} \ge 1$ | $\eta^\star = \frac{2}{\lambda_{\min}+\lambda_{\max}}$ 下达精度 $\epsilon$ 需 $t \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ 步 | 任何标量 $\eta$ 都无法加速病态山谷（$\kappa \gg 1$） |

<!--en:e241f550-->
| **严格鞍点逃离** | $c_{t+1} = (1 + \eta\mu)c_t$（$\lambda = -\mu < 0$） | 随机初始化下 $O(\frac{1}{\eta\mu}\log\frac{1}{\delta})$ 步逃离 | 高维鞍点困不住梯度下降 |

<!--en:7fa69be4-->
| **$L$-光滑下降引理** | $\Delta f \le -\eta(1 - \frac{\eta L}{2})\|\nabla f\|^2$ | $0 < \eta < 2/L$ 时严格下降；最优保证步长 $\eta = 1/L$ | 当 $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ 时界定单步进展 |

<!--en:8fdf881b-->
| **稳定性边缘** | $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t)) \to \frac{2}{\eta}$ | 渐进锐化停在 $2/\eta$ 并伴随非单调下降 | 较大 $\eta$ 筛选平坦盆地；预热引导至平坦区 |

<!--en:4e0e3516-->
| **对角预处理** | $\mathbf{x} \leftarrow \mathbf{x} - \eta\,\operatorname{diag}(\mathbf{H})^{-1}\nabla f(\mathbf{x})$ | 以 $O(d)$ 内存将轴对齐 $\kappa \to 1$（$47 \to 7$ 步） | 启发 AdaGrad、RMSProp 与 Adam 的在线坐标缩放 |
