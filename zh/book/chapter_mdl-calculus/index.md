<!--en:9cff79a7-->
# 微积分与自动微分

<!--en:dd6404e4-->
纵观全书，训练神经网络始终遵循同一节拍：计算损失、请框架返回梯度，再将每个权重沿下坡方向轻推一小步。我们一直依赖这一循环，却尚未停下来追问它背后两个自然的问题。第一，假设把学习率翻倍后训练突然发散。梯度本身依然正确，但这一步已经把我们带出了局部斜率能够可靠预测损失的小邻域。这种线性近似究竟能信赖到多远？第二，请留意梯度计算何其廉价。若逐个扰动一亿个权重来估计每条斜率，就需要一亿次前向传播，但单次反向调用只需区区数次前向传播的代价，就能返回全部梯度。这怎么可能？

<!--en:5fec5b3b-->
这两个问题都属于微积分——一门诞生于十七世纪的学科，当时牛顿与莱布尼茨追问如何度量连续变化，以及如何累加无穷多个微小片段。他们的两件工具——导数与积分——最终证明互为逆运算。在深度学习中，导数在当前权重附近提供了损失面的最佳线性模型，除损失值本身外，它是优化器唯一能看到的信息。而一旦数据或权重具有随机性，积分便立刻登场：概率或期望损失正是曲线下的面积，策略梯度（:numref:`sec_policygradient`）等方法还必须对所采样的分布本身求该积分的导数。

<!--en:5fa04170-->
本书前文列出了微分的基本法则（:numref:`sec_calculus`），并将自动微分视作现成工具（:numref:`sec_autograd`）。正文各章不再需要更多前置知识，因此这一附录章属于选读内容，面向希望看清背后原理及其数学保证的读者。三条结论承担了绝大部分重任：下降引理将曲率上界转化为 :numref:`sec_gd` 所引用的安全步长法则；写作雅可比矩阵乘积的链式法则，从损失端反向连乘时代价大减，从而给出反向传播（:numref:`sec_backprop`）；以及估计期望梯度的两类互补估计量，在通用性与方差之间做出权衡。

<!--en:5d924947-->
本章分三部分展开。我们首先在一元（:numref:`sec_mdl-single_variable_calculus`）与多元（:numref:`sec_mdl-multivariable_calculus`）情形下构建函数的线性与二次近似，以便界定安全步长并区分极小值点与鞍点。接着沿计算图中的路径求和追踪链式法则（:numref:`sec_mdl-chain-rule-graphs`），推进至层雅可比矩阵乘积（:numref:`sec_mdl-matrix-calculus`），最终落脚到自动完成这些乘积的算法（:numref:`sec_mdl-matrix-calculus-autodiff`）。收尾部分引入积分（:numref:`sec_mdl-integral_calculus`），并将采样与微分结合起来估计期望的梯度（:numref:`sec_mdl-expectation-gradients`）。

<!--en:7d2d7fbb-->
如果你已熟悉微积分入门内容，不妨略读若干节开篇的热身页面。本章略去梯度之外的矢量微积分（如散度与 Stokes 定理）以及测度论；关于微分方程，请参阅 :numref:`chap_mdl-dynamics`。

<!--en:fe9487c3-->
微积分与自动微分：从局部模型到反向传播<br>**泰勒近似 · 下降引理 · 梯度与 Hessian · 计算图 · 矩阵微积分 · 自动微分 · 期望梯度**

<!--en:e98fefaa-->
::: {.slide title="每个训练步背后的两个核心问题"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:138c191a-->
- **1. 局部斜率能信赖多远**？梯度 $\nabla\ell(\mathbf{w})$ 是一阶线性模型；曲率令损失偏离该直线的快慢决定了哪些学习率 $\eta$ 安全。

<!--en:5a2f8c69-->
- **2. 为何 $10^8$ 个权重的梯度如此廉价**？逐个扰动 $10^8$ 个权重约需 12 天，而一次反向传播约 30 毫秒即可返回全部 $10^8$ 个精确偏导数。

<!--en:8b9709e9-->
::: {.slide title="支撑深度学习微积分的三大支柱"}

<!--en:445a79e0-->
[统一原理]{.kicker}

<!--en:0896dab4-->
- **支柱 1：下降引理（§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}）**：泰勒的 Lagrange 余项将曲率上界 $|f''| \le L$ 转化为安全步长 $0 < \eta < 2/L$（$\eta^\star = 1/L$）。

<!--en:809fe1e1-->
- **支柱 2：反向模式雅可比乘积（§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}）**：从输出端反向结合 $((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1})\cdots\mathbf{J}_1$，只需 $O(1)$ 次扫描即可算出全部梯度。

<!--en:3893726c-->
- **支柱 3：对期望求导（§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}）**：分数函数（REINFORCE）与路径重参数化在通用性与蒙特卡洛方差之间权衡。

<!--en:45784cea-->
::: {.slide title="第 §{num:chap_mdl-calculus} 章路线图：从一维切片到随机采样"}

<!--en:b514d0e1-->
[架构递进]{.kicker}

<!--en:e8b513fb-->
- **第一部分：局部模型（§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}）**：泰勒多项式、Lagrange 余项、下降引理、梯度 $\nabla f \perp$ 等值面，以及对称 Hessian 矩阵 $\mathbf{H}_f$。

<!--en:acfcff02-->
- **第二部分：链式法则与自动微分（§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}）**：DAG 上的路径求和、微分法 $df = \langle \nabla f, d\mathbf{X}\rangle$、对偶数、Wengert 磁带、$2\sqrt{T}$ 检查点、HVP 与隐式微分。

<!--en:dafbee57-->
- **第三部分：积分与期望（§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}）**：黎曼和、微积分基本定理、Fubini 定理、流模型中的 $|\det\mathbf{J}_{\boldsymbol{\phi}}|$、Leibniz 法则、REINFORCE 与路径梯度。

<!--en:742191d0-->
::: {.slide title="锚定每一节的贯穿基准"}

<!--en:a077b1cf-->
[具体教学主线]{.kicker}

<!--en:7f1efce0-->
- **局部与矩阵模型（§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-matrix-calculus}）**：逻辑损失 $\ell(w) = \log(1+e^{-w})$（$L = 1/4$）、$(0, \log 2)$ 处的 log-sum-exp（$\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$）、4 输入整数 DAG（$\bar{w} = 73{,}472$）以及 2-2-1 ReLU MLP。

<!--en:d70237ab-->
- **自动微分与随机微积分（§§{sec_mdl-matrix-calculus-autodiff}–§{num:sec_mdl-expectation-gradients}）**：从零实现的 `Dual`/`Var` 引擎（$802$ 对比 $80{,}200$ 次运算）、极坐标高斯积分 $\sqrt{2\pi}$，以及 $\mathbb{E}[X^2]$ 方差（$\sigma = 2.0$ 对比 $7.18$）。

<!--en:c74ef8f3-->
::: {.slide title="如何阅读第 §{num:chap_mdl-calculus} 章"}

<!--en:123f19cf-->
[学习指南]{.kicker}

<!--en:8c69f975-->
- **若已熟悉微积分入门**：略读 §{sec_mdl-single_variable_calculus} 的求导表与 §{sec_mdl-integral_calculus} 的黎曼和/原函数回顾，直接跳至**中值定理、Lagrange 余项与下降引理**（§{sec_mdl-single_variable_calculus}）以及 **$\mathbb{R}^n$ 中的变量替换**（§{sec_mdl-integral_calculus}）。

<!--en:deb5217b-->
- **深度学习理论与推导必修**：掌握 §{sec_mdl-matrix-calculus} 中的**微分法** $df = \langle \nabla f, d\mathbf{X}\rangle$ 与迹移动法则——它取代上百条矩阵求导表，并避免方阵上的隐蔽转置错误。

<!--en:8f5ffabd-->
- **系统与现代机器学习必修**：精读 **§{sec_mdl-matrix-calculus-autodiff}（自动微分）**，弄清反向模式为何仅需约 3 次前向传播、激活检查点如何将显存从 $O(T)$ 压缩至 $2\sqrt{T}$、前向套反向如何不构造 4 TB Hessian 就算出 $\mathbf{H}\mathbf{v}$，以及 **§{sec_mdl-expectation-gradients}** 中的蒙特卡洛梯度方差。

<!--en:e680ad79-->
**下一节（§{sec_mdl-single_variable_calculus} 单变量微积分）**：一阶与二阶导数如何构建局部线性与二次模型、界定近似误差，并为梯度下降确立安全步长。
