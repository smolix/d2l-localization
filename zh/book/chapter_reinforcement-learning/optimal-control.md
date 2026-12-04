<!--en:e68f4615-->
# 最优控制、LQR 与模型预测控制

<!--en:25f0563b-->
动态规划（:numref:`sec_valueiter`）通过反复扫描一张包含 16 个状态价值的表格求解湿滑冰湖问题，直至贝尔曼最优方程在每个格子上成立；此后的每一种方法——从 Q 学习到行为克隆——也都为每个状态保留了一张表中的一行。然而，当状态是包含位置、角度与速度的连续向量 $\mathbf{x}_t \in \mathbb{R}^d$（如 :numref:`sec_mdp` 中的车辆），而动作是通过已知动力学 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ 施加作用的连续控制 $\mathbf{u}_t \in \mathbb{R}^m$ 时，会发生什么？网格离散化无法扩展：将 $d$ 个坐标各自划分为 $100$ 个区间就会产生 $100^d$ 个格子，这就是贝尔曼的*维度灾难*（curse of dimensionality）:cite:`BellmanDPBook`。

<!--en:2d9364b2-->
早在深度强化学习出现之前，控制论就已经在连续状态与连续动作空间中解决了这一问题，其起点是 :citet:`Kalman.1960` 的一项代数观察。当转移动力学关于状态与控制呈线性，且单步代价关于两者均为二次型时，贝尔曼反向动态规划在每一步都会保持价值函数的二次型结构。精确的价值函数不再需要包含 $100^d$ 个条目的表格，而是表示为 $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$，仅由一个含 $d(d+1)/2$ 个独立元素的 $d \times d$ 对称矩阵 $\mathbf{P}_t$ 参数化。贝尔曼回溯由此化简为*里卡蒂递推*（Riccati recursion），而最优策略则是线性状态反馈律 $\mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t$：即*线性二次型调节器*（Linear-Quadratic Regulator，LQR）:cite:`Kalman.1960,Anderson.Moore.2007`。

<!--en:347d1d6a-->
大多数物理系统都是非线性的，且执行器存在饱和限制。两项核心思想将 LQR 推广到了非线性连续控制，构成了现代轨迹优化与机器人控制的支柱 :cite:`Tedrake.2023,Bertsekas.2025`。其一，*迭代 LQR*（iLQR）:cite:`Li.Todorov.2004` 围绕候选轨迹反复对非线性动力学做线性化、对代价函数做二次化，在反向传播中求解一个时变 LQR 问题，进而在前向推演中改进轨迹。其二，*模型预测控制*（Model Predictive Control，MPC）:cite:`Rawlings.Mayne.Diehl.2017` 将有限视界轨迹优化转化为闭环策略：在每一步 $t$，它从当前测量状态 $\mathbf{x}_t$ 出发，在一个滚动前瞻视界上重新求解控制问题，仅施加第一步控制 $\mathbf{u}_{t|t}^*$，并在第 $t+1$ 步重新规划。本节将系统展开 LQR、iLQR 与滚动时域 MPC，展示何时局部线性反馈已足够、何时需要非线性能量泵浦，以及 MPC 如何为 :numref:`sec_model_based` 中基于学习到的神经动力学进行规划铺平道路。

<!--en:ad8ea4d7-->
## 线性二次型调节

<!--en:f01a288f-->
### 状态空间动力学与二次代价

<!--en:fc623c45-->
在控制论记号中，连续状态记为 $\mathbf{x}_t \in \mathbb{R}^d$，动作（或控制输入）记为 $\mathbf{u}_t \in \mathbb{R}^m$。与强化学习最大化奖励 $r(\mathbf{x}_t, \mathbf{u}_t)$ 相对，最优控制最小化阶段代价 $c(\mathbf{x}_t, \mathbf{u}_t) = -r(\mathbf{x}_t, \mathbf{u}_t)$。离散时间线性系统的演化方程为

<!--en:7c80c399-->
其中 $\mathbf{A} \in \mathbb{R}^{d \times d}$ 为状态转移矩阵，$\mathbf{B} \in \mathbb{R}^{d \times m}$ 为控制输入矩阵（即 :numref:`sec_mdl-odes-solvers` 中线性常微分方程的离散时间对应形式）。目标状态为原点 $\mathbf{x} = \mathbf{0}$。在长度为 $H$ 步的有限视界上，我们最小化总二次代价

<!--en:8e23e83b-->
其中 $\mathbf{Q} \succeq \mathbf{0}$ 与 $\mathbf{Q}_H \succeq \mathbf{0}$ 为 $d \times d$ 对称半正定状态代价矩阵，$\mathbf{R} \succ \mathbf{0}$ 为 $m \times m$ 对称正定控制代价矩阵。要求 $\mathbf{R} \succ \mathbf{0}$ 保证了大控制量始终带有正惩罚，从而使关于 $\mathbf{u}_t$ 的单步最小化具有唯一有限解。

<!--en:6f1c41ad-->
### 精确连续动态规划与里卡蒂递推

<!--en:be89e91c-->
记 $V_t(\mathbf{x})$ 为第 $t \in \{0, \ldots, H\}$ 步从状态 $\mathbf{x}$ 出发的最优未来代价（cost-to-go）。在终止时刻 $t = H$，不再施加控制，因此 $V_H(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_H \mathbf{x}$，其中 $\mathbf{P}_H = \mathbf{Q}_H$。从 $t+1$ 反向递推至 $t$，有限视界形式的贝尔曼最优方程（:numref:`sec_valueiter`）给出

<!--en:1458829c-->
按反向归纳法假设 $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top \mathbf{P}_{t+1} \mathbf{x}'$，其中 $\mathbf{P}_{t+1} \succeq \mathbf{0}$ 为对称半正定矩阵。代入 $\mathbf{x}' = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$ 后，方括号内的动作价值函数 $Q_t(\mathbf{x}, \mathbf{u})$ 展开为一个关于 $\mathbf{u}$ 的严格凸二次型：

<!--en:b406a119-->
令其关于 $\mathbf{u}$ 的梯度为零，

<!--en:36c6c7ef-->
即可求得唯一的闭式最优控制：

<!--en:92801560-->
将 $\mathbf{u} = -\mathbf{K}_t \mathbf{x}$ 代回 $Q_t(\mathbf{x}, \mathbf{u})$，即可验证 $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ 仍为纯二次型，且 $\mathbf{P}_t$ 满足反向*离散时间里卡蒂递推*：

<!--en:bad37c53-->
该递推从 $\mathbf{P}_H = \mathbf{Q}_H$ 出发只需反向运行一次，且完全不依赖任何具体状态。此后运行系统的开销极低：每一步控制器只需测量 $\mathbf{x}_t$ 并乘以预存的增益矩阵，如 :numref:`fig_rl_lqr_loop` 所示。

<!--en:5e9dfeb3-->
![闭环运行中的 LQR。控制器将测量到的状态 $\mathbf{x}_t$ 乘以增益 $-\mathbf{K}_t$，系统（在控制论中称为*被控对象*，plant）据此输出下一状态，该状态随即再次被测量。所有增益都在闭环开始前通过反向里卡蒂递推预先算好。](../img/mdl-rl-lqr-loop.svg)

<!--en:f92e6997-->
:eqref:`eq_lqr_gain` 与 :eqref:`eq_riccati_recursion` 的三条性质值得特别强调：

<!--en:b3867507-->
1. **无维度灾难**：每次贝尔曼回溯把在无限动作空间 $\mathbb{R}^m$ 和整个状态空间 $\mathbb{R}^d$ 上的最小化，替换为对 $\mathbf{P}_{t+1}$ 的 $O(d^3 + m^3)$ 矩阵运算。

<!--en:984fbcb8-->
2. **线性反馈增益**：最优策略 $\pi_t^*(\mathbf{x}) = -\mathbf{K}_t \mathbf{x}$ 关于状态呈线性，且增益矩阵 $\mathbf{K}_t \in \mathbb{R}^{m \times d}$ 仅取决于 $(\mathbf{A}, \mathbf{B}, \mathbf{Q}, \mathbf{R})$，与初始状态 $\mathbf{x}_0$ 无关。

<!--en:f5827be8-->
3. **确定性等价**：即便在状态转移中加入协方差为 $\boldsymbol{\Sigma}$ 的零均值独立噪声 $\mathbf{w}_t$（$\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$），交叉项 $\mathbb{E}[\mathbf{w}_t^\top \mathbf{P}_{t+1}(\mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t)]$ 仍为零，这仅给价值函数增加一个常数 $\textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$，而最优反馈矩阵 $\mathbf{K}_t$ 保持不变（练习 :exref:`ex_optimal-control-certainty-equivalence`）。

<!--en:02354bfa-->
当视界 $H \to \infty$ 时（在标准的可控性与可观性条件下），$\mathbf{P}_t$ 收敛到*离散代数里卡蒂方程*（Discrete Algebraic Riccati Equation，DARE）的稳态解 $\mathbf{P}_\infty$，而时不变控制器 $\mathbf{u}_t = -\mathbf{K}_\infty \mathbf{x}_t$ 使闭环动力学 $\mathbf{x}_{t+1} = (\mathbf{A} - \mathbf{B}\mathbf{K}_\infty)\mathbf{x}_t$ 稳定，即 $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ 的所有特征值都严格落在单位圆内，$\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) < 1$。

<!--en:b52bbe6e-->
### 双积分器

<!--en:48209fb7-->
我们在 :numref:`sec_mdp` 状态增广示例中的车辆模型上测试 `riccati_lqr`：一个沿直线运动的单位质量物体，状态为 $\mathbf{x}_t = (p_t, v_t)^\top$（位置与速度），控制输入为 $u_t$（加速度），时间步长 $\Delta t = 0.1$。由牛顿定律，$p_{t+1} = p_t + v_t \Delta t + \frac{1}{2} u_t \Delta t^2$，$v_{t+1} = v_t + u_t \Delta t$。我们用 $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ 惩罚位置与速度偏差，并在 $\mathbf{R} = [r_u]$ 中扫描控制代价权重 $r_u \in \{0.01, 0.10, 1.00\}$：

<!--en:593574f7-->
我们还可以绘制从 $\mathbf{x}_0 = (1, 0)^\top$ 出发、在这三种控制代价惩罚下的闭环位置轨迹 $p_t$：

<!--en:deb10f65-->
观察稳态反馈律 $u_t^* = -k_p p_t - k_v v_t$ 的两项：动态规划自动推导出了一个*比例–微分*（proportional-derivative，PD）控制器，以增益 $k_p$ 拉回位置误差 $p_t$，以增益 $k_v$ 抑制速度 $v_t$。当控制代价低廉时（$R = 0.01$），LQR 选择激进增益 $\mathbf{K}_\infty = [7.613, 4.585]$，每步以 $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) = 0.761$ 的速率收缩状态范数；当控制代价昂贵时（$R = 1.00$），它采用温和加速度 $\mathbf{K}_\infty = [0.930, 1.395]$，收缩率为 $\rho = 0.930$，累积代价 $V_0(\mathbf{x}_0) = \mathbf{x}_0^\top \mathbf{P}_\infty \mathbf{x}_0$ 也更高（$P_{00} = 15.00$ 对比 $6.02$）。

<!--en:38ae19ce-->
## 在平衡点附近线性化非线性系统

<!--en:d141faa3-->
### `Pendulum-v1` 的解析线性化

<!--en:5ba48bcf-->
现在考虑一个将贯穿本章其余部分及 :numref:`chap_deep_rl` 的物理基准：倒立摆（`Pendulum-v1`）。一根质量 $m = 1$、长度 $l = 1$ 的刚性杆一端铰接，在重力加速度 $g = 10$ 作用下受有界电机力矩 $u_t \in [-2, 2]$ 驱动。其连续状态为 $\mathbf{x}_t = (\vartheta_t, \dot\vartheta_t)^\top$，其中 $\vartheta_t$ 是相对于竖直向上方向的夹角（$\vartheta = 0$ 为直立，$\vartheta = \pi$ 为竖直下垂），$\dot\vartheta_t \in [-8, 8]$ 为角速度。由于水平位置（$\vartheta = \pi/2$）处的峰值重力矩为 $mgl/2 = 5 > 2$，该电机是*欠驱动*（underactuated）的：它无法靠一次发力把摆杆直接从底部举到顶部。在单个仿真时间步 $\Delta t = 0.05\text{ s}$ 上，半隐式欧拉转移 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ 为

<!--en:4ad09bd2-->
其中角速度截断在 $[-8, 8]$ 内。每一步产生二次阶段代价 $c(\vartheta_t, \dot\vartheta_t, u_t) = \vartheta_t^2 + 0.1\,\dot\vartheta_t^2 + 0.001\,u_t^2$（$\vartheta_t$ 卷绕至 $[-\pi, \pi]$，对应 $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ 与 $\mathbf{R} = [[0.001]]$），等价于发出奖励 $r_t = -c(\vartheta_t, \dot\vartheta_t, u_t)$。标准基准回合持续 $200$ 步（$10\text{ s}$）：不受控摆杆得分大约在 $-1{,}200$ 到 $-1{,}500$ 之间，而能够起摆并在顶部保持直立平衡的控制器在基准随机起点上的平均得分约为 $-200$ 或更高。这里我们直接利用已知运动方程（:eqref:`eq_pendulum_discrete`）进行规划；:numref:`sec_deeprl`、:numref:`sec_sac` 与 :numref:`sec_model_based` 将回到同一个倒立摆基准，届时智能体必须在未知物理规律的情况下行动或学习动力学模型。

<!--en:8552cd51-->
直立姿态 $\mathbf{x}^* = (0, 0)^\top$ 配合零力矩 $u^* = 0$ 是一个不动点，满足 $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$。在任意参考对 $(\bar{\mathbf{x}}, \bar{u})$ 附近，一阶泰勒展开用偏差 $\delta\mathbf{x}_t = \mathbf{x}_t - \bar{\mathbf{x}}$ 和 $\delta u_t = u_t - \bar{u}$ 上的局部线性模型来近似非线性转移：

<!--en:87d91525-->
将 :eqref:`eq_pendulum_discrete` 对 $(\vartheta_t, \dot\vartheta_t)$ 和 $u_t$ 求偏导，得到 $\partial\dot\vartheta_{t+1}/\partial\vartheta_t = \frac{3g}{2l}\cos(\vartheta_t)\Delta t$ 与 $\partial\dot\vartheta_{t+1}/\partial u_t = \frac{3}{ml^2}\Delta t$：

<!--en:6ff9e26c-->
在直立不动点处，开环雅可比矩阵 $\mathbf{A}$ 存在一个不稳定特征值 $\lambda_1 = 1.2133 > 1$：任何微小倾角每步都会以超过 $21\%$ 的速率呈指数放大，正如 :numref:`sec_mdl-odes-solvers` 的相图所示。使用 `Pendulum-v1` 的代价矩阵 $\mathbf{Q} = \textrm{diag}(1, 0.1)$ 与 $\mathbf{R} = [[0.001]]$ 求解里卡蒂递推，得到反馈增益 $\mathbf{K}_\infty = [19.693, 5.263]$，它将两个闭环特征值都拉回单位圆内（$\lambda_1 = 0.8537, \lambda_2 = 0.2467$）。

<!--en:929b3736-->
### 力矩饱和与吸引域

<!--en:bf42e44a-->
当电机力矩被截断在 $[-2, 2]$ 内时，这个线性控制器离顶部多远还能接住摆杆？向下拉动摆杆的重力矩为 $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$，而电机最多提供 $|u| = 2$。一旦 $|\vartheta| > \arcsin(2/5) \approx 0.412\text{ rad}$（$23.6^\circ$），重力便超过电机的最大维持力矩。我们在完整的非线性倒立摆上，从静止的五个初始角度 $\vartheta_0$ 出发测试截断 LQR 策略 $u_t = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}_t, -2, 2)$：

<!--en:e0b29754-->
在静态维持阈值以内（$\vartheta_0 = 0.20$ 和 $0.40\text{ rad}$），线性 LQR 直接将摆杆拉回直立（$\vartheta_{200} = 0.000$），代价几乎为零（回报 $-0.32$ 与 $-2.97$）。刚越过该阈值（$\vartheta_0 = 0.50\text{ rad}$），全力负力矩 $u = -2$ 已无法止住下坠，200 步后摆杆仍在底部摆动（回报 $-770.94$）。越过阈值后，结果不再随 $\vartheta_0$ 单调变化：从 $0.60\text{ rad}$ 出发时摆杆同样坠落，但摆动几圈后恰好以足够慢的速度荡回上方，被截断控制器接住（回报 $-546.37$）——这靠的是运气，而非控制。从底部（$\vartheta_0 = \pi$）出发时，线性控制器得分 $-1471.86$，永远无法到达顶部。由于电机欠驱动（$u_{\max} = 2 < 5$），从 $\vartheta_0 = \pi$ 起摆需要*能量泵浦*（energy pumping）：先向一侧推动，待摆杆荡回底部时反转力矩以积蓄动能与势能，直到摆杆爬入顶部捕获域后再切换至直立稳定控制。

<!--en:6782f321-->
## 基于迭代 LQR 的非线性轨迹优化

<!--en:eaf66320-->
### 沿轨迹线性化

<!--en:7af0af04-->
仅在 $(\mathbf{0}, 0)$ 处做一次线性化，完全不了解从 $\vartheta_0 = \pi$ 起摆沿途的非线性 sin$(\vartheta)$ 曲率。*迭代线性二次型调节*（Iterative Linear-Quadratic Regulation，iLQR）:cite:`Li.Todorov.2004` 是微分动态规划（Differential Dynamic Programming）:cite:`Mayne.1966` 的高斯–牛顿变体，它改为围绕整条标称轨迹进行线性化。

<!--en:38d13582-->
为了平滑地施加力矩约束 $u_t \in [-2, 2]$ 而避免硬截断带来的拐点，我们通过无约束控制变量 $v_t \in \mathbb{R}$ 将力矩参数化为 $u_t = 2\tanh(v_t)$。给定任意标称控制序列 $\bar{v}_{0:H-1}$ 及其在真实非线性动力学 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, v_t)$（不加角速度截断，下文起摆过程从未触及该上限）下的前向推演 $\bar{\mathbf{x}}_{0:H}$，iLQR 的每次迭代执行两趟扫描：

<!--en:afcc99c6-->
1. **沿 $(\bar{\mathbf{x}}_{0:H}, \bar{v}_{0:H-1})$ 的反向里卡蒂扫描**：在每一步 $t = H-1, \ldots, 0$，计算局部雅可比矩阵 $\mathbf{A}_t = \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}_t, \bar{v}_t)$ 与 $\mathbf{B}_t = \frac{\partial f}{\partial v}(\bar{\mathbf{x}}_t, \bar{v}_t)$，并结合阶段代价梯度 $(\boldsymbol{\ell}_{\mathbf{x},t}, \ell_{v,t})$、海森矩阵 $(\mathbf{L}_{\mathbf{x}\mathbf{x},t}, \ell_{vv,t})$ 以及下一步的价值梯度 $\mathbf{v}_{\mathbf{x},t+1}$ 与海森矩阵 $\mathbf{V}_{\mathbf{x}\mathbf{x},t+1}$，构造动作价值微扰 $\delta Q_t(\delta\mathbf{x}_t, \delta v_t)$ 的二阶泰勒近似：

   $$
   \begin{aligned}
   \mathbf{q}_{\mathbf{x},t} &= \boldsymbol{\ell}_{\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \qquad q_{v,t} = \ell_{v,t} + \mathbf{B}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \\
   \mathbf{Q}_{\mathbf{x}\mathbf{x},t} &= \mathbf{L}_{\mathbf{x}\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \qquad \mathbf{q}_{v\mathbf{x},t} = \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \\
   q_{vv,t} &= \ell_{vv,t} + \mu + \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{B}_t,
   \end{aligned}
   $$

   其中 $\mu > 0$ 为 Levenberg–Marquardt 阻尼项。对 $\delta v_t$ 最小化可得开环前馈步长 $k_t = -q_{v,t}/q_{vv,t}$ 与局部线性反馈增益 $\mathbf{K}_t = -\mathbf{q}_{v\mathbf{x},t}/q_{vv,t}$。

<!--en:361fe6f1-->
2. **带回溯线搜索的前向推演**：由于线性模型仅在 $(\bar{\mathbf{x}}_t, \bar{v}_t)$ 附近准确，我们以步长 $\alpha \in \{1, 1/2, 1/4, \ldots\}$ 在*真实非线性动力学*上进行前向推演，

   $$
   \begin{aligned}
   v_t^{\textrm{new}} &= \bar{v}_t + \alpha\, k_t + \mathbf{K}_t(\mathbf{x}_t^{\textrm{new}} - \bar{\mathbf{x}}_t), \\
   \mathbf{x}_{t+1}^{\textrm{new}} &= f(\mathbf{x}_t^{\textrm{new}}, v_t^{\textrm{new}}),
   \end{aligned}
   $$
   :eqlabel:`eq_ilqr_forward`

   并接受首个能降低真实非线性轨迹代价的 $\alpha$。

<!--en:d6d8b592-->
轨迹代价的一处设计细节颇具启发性。为了从 $\vartheta_0 = \pi$ 泵浦能量，摆杆必须先摆向另一侧使 $\vartheta > \pi$，再甩回 $\vartheta = 0$。如果在早期每一步 $t$ 上都施加很重的二次惩罚 $\vartheta_t^2$，局部梯度法就会拒绝远离 $0$，因为反摆过程中 $\vartheta_t^2$ 会增大。在摆动阶段轻加状态代价权重（$t < H - 20$ 时 $q_{\textrm{run}} = 0.02$），而在末尾捕获窗口重加权重（$t \geq H - 20$ 时 $q_T = 100$），就能让 iLQR 利用早期步数泵浦能量，并在最后几步把摆杆锁定在 $(\vartheta, \dot\vartheta) = (0, 0)$：

<!--en:6c2fa944-->
观察 iLQR 从底部 $(\pi, 0)$ 出发经 35 次迭代发现的轨迹：

<!--en:eae7aee9-->
- **第 0 至 10 步（初始反摆）**：向左施力（$u_0 = -1.782$）摆至 $\vartheta_{10} = 2.652\text{ rad}$。

<!--en:cfc48410-->
- **第 10 至 30 步（能量泵浦）**：反转力矩（$u_{10} = +0.965 \to u_{20} = +1.681$），驱动摆杆穿过底部摆到另一侧的 $\vartheta_{30} = 4.038\text{ rad}$ 以储存重力势能。

<!--en:dc509d95-->
- **第 30 至 60 步（甩起与捕获）**：再次反转力矩（$u_{30} = -1.807 \to u_{40} = -1.832$），以高达 $5.7\text{ rad/s}$ 的角速度掠过底部，越过水平线（$\vartheta_{40} = 1.567\text{ rad}$）时仍保持 $\dot\vartheta_{40} = -4.440\text{ rad/s}$，顺利冲入直立捕获域（$\vartheta_{50} = 0.375\text{ rad}$），并在顶部平顺制动静止（$\vartheta_{60} = 0.0009\text{ rad}$，$\vartheta_{80} = 0.0001\text{ rad}$，$u_{80} = 0.000$）。

<!--en:7e6e2474-->
该规划是一个局部最优解，不应将其误认为全局最佳起摆轨迹。每次 iLQR 迭代都在改进给定的轨迹，因此结果取决于初始控制序列。`ilqr_swingup` 在前 15 步施加一个小推力（$\bar{v}_t = 0.2$）、此后置零，并使用固定阻尼 $\mu$。这个初始推力至关重要：如果从 $\bar{v} = 0$ 出发，同样的 35 次迭代无法把摆杆停稳在顶部。这种对初始猜测的依赖在下文还会再次出现，并决定控制器能否从一次猛烈撞击中恢复。

<!--en:64648dcc-->
## 滚动时域模型预测控制

<!--en:0701b5a3-->
### 开环规划、局部反馈管道与在线重规划

<!--en:a4d41115-->
一条最优轨迹 $(\bar{\mathbf{x}}_{0:H}, \bar{u}_{0:H-1})$ 本身还不是鲁棒控制器。我们可以通过三种方式执行该规划：

<!--en:474eb915-->
1. **开环执行**：无视实际状态 $\mathbf{x}_t$，直接施加预计算序列 $\bar{u}_t$。由于直立姿态是一个不稳定鞍点，哪怕微小扰动或数值漂移都会把轨迹推离正轨。

<!--en:2f4c7d72-->
2. **时变 LQR（TV-LQR）跟踪**：利用 iLQR 最后一轮反向扫描算出的局部反馈矩阵 $\mathbf{K}_t$，施加 $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$。这以零在线规划开销在标称轨迹周围包上一条局部线性反馈管道，但如果强烈撞击将 $\mathbf{x}_t$ 推出管道、落入需要重新泵浦起摆的区域，它就会失效。

<!--en:2f5b9dfe-->
3. **滚动时域模型预测控制（MPC）**：在每一个时间步 $t$，观测真实状态 $\mathbf{x}_t$，从 $\mathbf{x}_t$ 出发在一个前瞻窗口上重新求解有限视界控制问题（将上一步的规划前移一步作为热启动），*仅施加第一步控制* $u_{t|t}^*$，并在第 $t+1$ 步重复该过程 :cite:`Rawlings.Mayne.Diehl.2017`。

<!--en:1b060e36-->
我们的 `mpc_action` 确定了第三种方案中的两个细节。其一是窗口长度：平移后的规划比上一步短一步，因此窗口从标称规划的 80 步开始随之缩短；一旦剩余 `H_min` $= 25$ 步，就在末尾补零并维持该长度滚动前进。其二是热启动失效时的应对策略：由于 iLQR 是局部方法，热启动得到的规划往往停留在旧轨迹附近，即便旧轨迹已无法通往顶部。如果重优化后的规划终点偏离直立超过 $0.2\text{ rad}$，`mpc_action` 会丢弃它，并采用 `ilqr_swingup` 默认的初始推力，在 `H_mpc` $= 60$ 步（$3\text{ s}$）上重新规划一条全新起摆轨迹。

<!--en:64104767-->
我们在从 $\mathbf{x}_0 = (\pi, 0)$ 出发的 $T = 120$ 步中对比这三种控制器，并于第 $t = 45$ 步——恰逢摆杆越过水平线冲向直立捕获域之时——施加外部角速度脉冲 $\Delta\dot\vartheta \in \{0.0, +0.5, +2.2\}\text{ rad/s}$：

<!--en:a744764b-->
:numref:`fig_rl_optimal_control` 将本节的三个阶段并排呈现：直立平衡点附近的局部 LQR 价值等高线与力矩饱和边界、$(\vartheta, \dot\vartheta)$ 相平面中的 iLQR 能量泵浦轨迹，以及在 $t = 45$ 遭受强脉冲 $\Delta\dot\vartheta = +2.2\text{ rad/s}$ 时的抗扰动轨迹。

<!--en:f1f9ce22-->
![从局部 LQR 到滚动时域 MPC 的最优控制。（a）直立 LQR 未来代价等高线 $V_\infty(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_\infty\mathbf{x}$ 与静态维持边界 $|\vartheta| \leq \arcsin(2/5) \approx 0.412\text{ rad}$（点线）：从 $\vartheta_0 = 0.40\text{ rad}$ 出发收敛至原点（蓝色），而从 $\vartheta_0 = 0.50\text{ rad}$ 出发触及电机力矩饱和 $|u| \leq 2$ 并坠落（橙色虚线）。（b）$(\vartheta, \dot\vartheta)$ 相平面上的 80 步 iLQR 起摆轨迹，从 $(\pi, 0)$ 泵浦至 $\vartheta_{30} = 4.04\text{ rad}$，再甩过底部抵达直立平衡点 $(0, 0)$。（c）$t = 45$（$2.25\text{ s}$，竖直点线）遭受脉冲 $\Delta\dot\vartheta = +2.2\text{ rad/s}$ 时的卷绕角度 $\vartheta_t$：开环与 TV-LQR 均告失败，而滚动时域 MPC 重新规划起摆并回到 $\vartheta = 0$。](../img/mdl-rl-optimal-control.svg)

<!--en:c494df1b-->
倒立摆基准上的三种扰动强度将三个控制器清晰地区分开来：

<!--en:827bdd9c-->
- **无扰动（$\Delta\dot\vartheta = 0.0$）**：三者均将摆杆甩起，120 步内回报在 $-332$ 到 $-334$ 之间。这低于前文引用的基准线 $-200$，原因有二：我们从最差状态（底部）出发，而基准是在随机起点上求平均；且 iLQR 最小化的是摆动阶段状态权重较轻的自定轨迹代价，而非评分所用的倒立摆奖励。在 $t=80$ 之后的最后 40 步里，开环控制在不稳定鞍点处开始漂移至 $\vartheta_{120} = +0.075\text{ rad}$，而 TV-LQR 与 MPC 始终保持 $\vartheta_{120} = 0.000\text{ rad}$。

<!--en:bf667b07-->
- **中等扰动（$\Delta\dot\vartheta = +0.5\text{ rad/s}$）**：开环执行被打离预计算日程，坠回底部并以 $\vartheta_{120} = -2.939\text{ rad}$ 告终（回报 $-502.3$）。TV-LQR（$\vartheta_{120} = -0.001\text{ rad}$，回报 $-333.9$）与 MPC（$\vartheta_{120} = +0.000\text{ rad}$，回报 $-331.7$）均吸收了这次推动，将摆杆牢牢锁在直立位置。

<!--en:9ba62eeb-->
- **强烈扰动（$\Delta\dot\vartheta = +2.2\text{ rad/s}$）**：撞击打断了上升势头，把摆杆砸回底部。TV-LQR 围绕旧标称轨迹的线性反馈发生力矩饱和而失效（$\vartheta_{120} = +1.959\text{ rad}$，回报 $-797.9$），因为恢复需要一次全新的起摆泵浦，而这在旧轨迹的线性邻域内并不存在。MPC 将摆杆恢复到了直立平衡态（$\vartheta_{120} = 0.000\text{ rad}$，回报 $-558.2$），这归功于重播初始推力的规则：在受撞击的那一步，热启动规划未能到达顶部，于是 `mpc_action` 从扰动后的状态出发规划了一条全新起摆轨迹并沿之执行。单靠热启动重规划无法恢复，因为热启动规划会被困在旧轨迹附近。

<!--en:d06401f6-->
### 从经典控制到强化学习

<!--en:ef0d2db7-->
:numref:`tab_control_vs_rl` 总结了经典最优控制与强化学习之间的概念对照表，并展示本章后续各节及 :numref:`chap_deep_rl` 如何逐一放宽 LQR 与 iLQR 的假设：

<!--en:de521a8c-->
:经典最优控制与强化学习之间的桥梁。

<!--en:b095358b-->
| 概念 | 经典最优控制 | 强化学习 |

<!--en:feae8bf9-->
| 变量 | 状态 $\mathbf{x}_t \in \mathbb{R}^d$，控制 $\mathbf{u}_t \in \mathbb{R}^m$ | 状态 $s_t \in \mathcal{S}$，动作 $a_t \in \mathcal{A}$ |

<!--en:a470ed08-->
| 目标 | 最小化累积代价 $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ | 最大化期望折扣回报 $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$ |

<!--en:97fdce49-->
| 价值函数 | 未来代价 $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$（LQR） | 状态价值 $V^\pi(s)$ 或动作价值 $Q^\pi(s, a)$ |

<!--en:23e91ca9-->
| 贝尔曼回溯 | 里卡蒂递推 :eqref:`eq_riccati_recursion` | 贝尔曼期望 / 最优算子（:numref:`sec_valueiter`） |

<!--en:34993305-->
| 已知非线性物理 $f$ | 基于梯度的轨迹优化（iLQR / DDP）+ MPC | 树搜索或基于采样的 MPC（:numref:`sec_model_based`） |

<!--en:555994e6-->
| 未知动力学，学习 $\hat{f}_\phi$ | 系统辨识 + 确定性等价 MPC | 基于随机打靶 / CEM 的基于模型 RL（:numref:`sec_model_based`） |

<!--en:a912dbc4-->
| 未知动力学，无模型 | 无模型自适应控制 | 策略梯度（:numref:`sec_policygradient`、:numref:`sec_deeprl`）、PPO（:numref:`sec_ppo`）、DQN（:numref:`sec_dqn`）、SAC（:numref:`sec_sac`） |

<!--en:a9ae8950-->
当动力学 $f$ 未知且必须在不拟合转移模型的情况下直接行动时，我们无法计算反向里卡蒂扫描所需的雅可比矩阵 $\mathbf{A}_t = \partial f/\partial \mathbf{x}$ 与 $\mathbf{B}_t = \partial f/\partial \mathbf{u}$。:numref:`sec_policygradient` 将展示随机策略 $\pi_\theta(a \mid s)$ 如何转而对自身采样动作的对数概率求导，从而绕开这些未知导数。

<!--en:30ac03ff-->
## 小结

<!--en:74c7b621-->
对于线性动力学 $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t$ 与二次代价 $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$，贝尔曼反向动态规划在连续空间中存在精确闭式解：未来代价保持二次型 $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$，其中 $\mathbf{P}_t$ 满足反向里卡蒂递推，最优策略为线性反馈控制器 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$（LQR）。通过解析雅可比矩阵在不稳定不动点附近线性化非线性系统，可以稳定位于执行器限幅所决定的捕获域内的状态，但在域外需要欠驱动起摆泵浦时便会失效。迭代 LQR（iLQR）围绕标称轨迹反复线性化动力学并二次化代价，经由反向里卡蒂扫描与前向非线性推演发现多阶段能量泵浦轨迹。开环执行规划在扰动下会失败，围绕固定轨迹的时变 LQR 反馈也只能应对小微扰；滚动时域模型预测控制（MPC）在每一步从当前状态重新求解有限视界问题，即使大扰动迫使系统走出一条全新轨迹也能成功恢复。

<!--en:2294243a-->
## 练习

<!--en:dc95d141-->
1. **里卡蒂回溯中的配方法**。记 $\mathbf{S}_{t+1} = \mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B}$ 与 $\mathbf{K}_t = \mathbf{S}_{t+1}^{-1}\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}$。
    1. 通过展开乘积证明：对任意 $\mathbf{x} \in \mathbb{R}^d$ 与 $\mathbf{u} \in \mathbb{R}^m$，

       $$Q_t(\mathbf{x}, \mathbf{u}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + (\mathbf{u} + \mathbf{K}_t\mathbf{x})^\top \mathbf{S}_{t+1}(\mathbf{u} + \mathbf{K}_t\mathbf{x}),$$

       其中 $\mathbf{P}_t$ 由 :eqref:`eq_riccati_recursion` 给出。
    1. 利用 $\mathbf{R} \succ \mathbf{0}$ 与 $\mathbf{P}_{t+1} \succeq \mathbf{0}$ 推出 $\mathbf{S}_{t+1} \succ \mathbf{0}$，$\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}$ 是 $Q_t(\mathbf{x}, \mathbf{u})$ 的唯一全局最小值点，且 $\mathbf{P}_t \succeq \mathbf{0}$。
    1. 验证约瑟夫稳定形式（Joseph stabilized form）

       $$\mathbf{P}_t = \mathbf{Q} + \mathbf{K}_t^\top\mathbf{R}\mathbf{K}_t + (\mathbf{A} - \mathbf{B}\mathbf{K}_t)^\top\mathbf{P}_{t+1}(\mathbf{A} - \mathbf{B}\mathbf{K}_t),$$

       并解释为什么即使将 $\mathbf{K}_t$ 替换为任意反馈矩阵 $\mathbf{K}$，等式右端的每一项仍然显然半正定。

<!--en:feed7733-->
1. **加性高斯噪声下的确定性等价**。假设线性动力学 :eqref:`eq_lqr_dynamics` 受到协方差为 $\mathbb{E}[\mathbf{w}_t\mathbf{w}_t^\top] = \boldsymbol{\Sigma}$ 的独立零均值噪声向量 $\mathbf{w}_0, \ldots, \mathbf{w}_{H-1}$ 扰动，即 $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$。
    1. 用反向归纳法证明最优未来代价为 $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + c_t$，其中 $\mathbf{P}_t$ 服从完全相同的确定性里卡蒂递推 :eqref:`eq_riccati_recursion`，且 $c_t = \sum_{k=t+1}^{H} \textrm{tr}(\mathbf{P}_k \boldsymbol{\Sigma})$。
    1. 由此推出最优反馈策略 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ 不依赖于噪声协方差 $\boldsymbol{\Sigma}$。如果噪声改为乘性噪声 $\mathbf{x}_{t+1} = (\mathbf{A} + \tilde{\mathbf{A}}_t)\mathbf{x}_t + (\mathbf{B} + \tilde{\mathbf{B}}_t)\mathbf{u}_t$，这一确定性等价性质会在何处失效？
   :exlabel:`ex_optimal-control-certainty-equivalence`

<!--en:36b5f72e-->
1. [code] **可控性与无限视界极限**。含 $d$ 维状态的线性系统 $(\mathbf{A}, \mathbf{B})$ 是*可控的*（controllable），当且仅当可控性矩阵 $\mathcal{C} = [\mathbf{B}, \mathbf{A}\mathbf{B}, \ldots, \mathbf{A}^{d-1}\mathbf{B}]$ 具有满行秩 $d$。
    1. 证明从 $\mathbf{x}_0 = \mathbf{0}$ 出发经 $d$ 步到达的状态满足 $\mathbf{x}_d = \mathcal{C}\,[\mathbf{u}_{d-1}^\top, \mathbf{u}_{d-2}^\top, \ldots, \mathbf{u}_0^\top]^\top$，因此 $\mathcal{C}$ 满行秩是在 $d$ 步内到达 $\mathbb{R}^d$ 中任意目标状态的充要条件。
    1. 计算双积分器 $(\mathbf{A}_{\textrm{di}}, \mathbf{B}_{\textrm{di}})$ 与线性化直立倒立摆 $(\mathbf{A}_p, \mathbf{B}_p)$ 的 $\textrm{rank}(\mathcal{C})$ 与 $\det(\mathcal{C})$。
    1. 对解耦的不稳定系统 $\mathbf{A} = \textrm{diag}(1.2, 0.8), \mathbf{B} = [0, 1]^\top$（第一维控制置为 $\mathbf{B}_{\textrm{un}} = [0, 0]^\top$）运行 `riccati_lqr`，取 $H \in \{10, 50, 100\}$。当 $H \to \infty$ 时，$\mathbf{P}_0$ 的哪一个元素发散？为什么？

<!--en:62e380fc-->
1. [code] **能量塑形 vs. 轨迹优化**。经典非线性控制常通过控制总机械能 $E(\vartheta, \dot\vartheta) = \frac{1}{6}ml^2\dot\vartheta^2 + \frac{1}{2}mgl\cos\vartheta$ 来使倒立摆起摆，其在直立静止平衡点 $(\vartheta=0, \dot\vartheta=0)$ 处为 $E^* = \frac{1}{2}mgl = 5$，在底部 $(\vartheta=\pi, \dot\vartheta=0)$ 处为 $-5$ :cite:`Tedrake.2023`。
    1. 证明沿连续时间无摩擦轨迹（$\ddot\vartheta = \frac{3g}{2l}\sin\vartheta + \frac{3}{ml^2}u$），能量随时间的变化率为 $\dot E = u\dot\vartheta$，因此只要 $\dot\vartheta \neq 0$，施加力矩 $u = -k_E (E - E^*)\dot\vartheta$（$k_E > 0$）就会使 $(E - E^*)^2$ 单调递减。
    1. 在 `pendulum_step` 上实现一个混合控制器：当 $|\textrm{wrap}(\vartheta)| > 0.35$ 时施加截断能量泵浦 $u = \textrm{clip}(-k_E (E - E^*)\dot\vartheta, -2, 2)$（辅以微小初始推力 $u_0 = 2$）；一旦 $|\textrm{wrap}(\vartheta)| \leq 0.35$ 则切换至直立 LQR 控制器 $u = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}, -2, 2)$。将其从 $(\pi, 0)$ 出发的 200 步回报与 iLQR 的回报进行对比。

<!--en:3ae20b74-->
1. [code] **MPC 中的视界长度与终端代价**。`mpc_action` 在至少 `H_min` $= 25$ 步上重优化平移后的规划；当该规划错过顶部时，则在 `H_mpc` $= 60$ 步（$3\text{ s}$）上重新规划一条起摆轨迹。
    1. 取 `H_mpc` $\in \{15, 25, 40, 60\}$ 重复本节的 $\Delta\dot\vartheta = +2.2$ 实验。哪些视界能让 MPC 把摆杆带回顶部？将它们与标称起摆到达顶部所需的步数对比，并解释为什么过短的视界会把规划器困在底部附近。
    1. 将 `ilqr_swingup` 中的终端代价矩阵 $q_T \mathbf{Q}_{\textrm{base}}$ 替换为 `riccati_lqr` 在直立平衡点算出的无限视界 DARE 矩阵 $\mathbf{P}_\infty$。证明对于已经位于直立吸引域内的初始状态（$|\vartheta_0| \leq 0.35$），带有终端代价 $\mathbf{x}_H^\top \mathbf{P}_\infty \mathbf{x}_H$ 的滚动时域 LQR 控制器即使前瞻仅一步（$H = 1$）也能给出*精确的*无限视界最优控制 $\mathbf{u}_t^* = -\mathbf{K}_\infty \mathbf{x}_t$。

<!--en:b2493278-->
1. **庞特里亚金协态与价值梯度**。设 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ 为平滑确定性系统，$J = \sum_{t=0}^{H-1} c(\mathbf{x}_t, \mathbf{u}_t) + c_H(\mathbf{x}_H)$。为约束 $\mathbf{x}_{t+1} - f(\mathbf{x}_t, \mathbf{u}_t) = \mathbf{0}$ 引入拉格朗日乘子（称为*协态*或*伴随变量*）$\boldsymbol{\lambda}_1, \ldots, \boldsymbol{\lambda}_H \in \mathbb{R}^d$。
    1. 将拉格朗日函数 $\mathcal{L} = J + \sum_{t=0}^{H-1} \boldsymbol{\lambda}_{t+1}^\top (f(\mathbf{x}_t, \mathbf{u}_t) - \mathbf{x}_{t+1})$ 对 $\mathbf{x}_t$ 与 $\mathbf{u}_t$ 求导，推导反向伴随方程

       $$\boldsymbol{\lambda}_H = \nabla_{\mathbf{x}} c_H(\mathbf{x}_H), \qquad \boldsymbol{\lambda}_t = \nabla_{\mathbf{x}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{A}_t^\top \boldsymbol{\lambda}_{t+1},$$

       以及梯度 $\nabla_{\mathbf{u}_t} J = \nabla_{\mathbf{u}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{B}_t^\top \boldsymbol{\lambda}_{t+1}$ :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`。
    1. 将该反向伴随递推与 `ilqr_swingup` 反向扫描中的一阶向量 $\mathbf{v}_{\mathbf{x},t}$、$q_{v,t}$（以及 :numref:`sec_bptt` 中的随时间反向传播）进行对比。在一阶随时间反向传播之外，iLQR 的二阶海森递推 $\mathbf{V}_{\mathbf{x}\mathbf{x},t}$ 额外提供了什么信息？

<!--en:5c578ac8-->
[讨论](https://d2l.discourse.group/t/36887)

<!--en:964cfee6-->
最优控制、LQR 与模型预测控制<br>**线性二次型调节 · 反向里卡蒂递推 · 局部线性化 · 迭代 LQR · 滚动时域 MPC**

<!--en:0fe41d6b-->
::: {.slide title="连续状态空间与贝尔曼维度灾难"}

<!--en:b0445376-->
[动机与心智模型]{.kicker}

<!--en:519a32a5-->
- **维度灾难**：将 $d$ 个状态坐标各划分为 $100$ 个区间需要 $100^d$ 个网格单元（对于 $d = 14$ 的 7 关节机械臂就是 $10^{28}$ 个）。

<!--en:5f7aa81b-->
- **Kalman 的代数洞察（1960）**：线性动力学与二次阶段代价使价值函数始终保持精确二次型 $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$，仅含 $d(d+1)/2$ 个独立矩阵元素。

<!--en:becc2d74-->
::: {.slide title="线性二次型调节器（LQR）问题"}

<!--en:e82de56e-->
[线性动力学与二次代价]{.kicker}

<!--en:b1606d16-->
- **动力学与惩罚项**：$\mathbf{A}, \mathbf{B}$ 支配状态演化；$\mathbf{Q} \succeq \mathbf{0}$ 惩罚状态误差，$\mathbf{R} \succ \mathbf{0}$ 严格惩罚控制代价。

<!--en:7be432e0-->
::: {.slide title="精确连续动态规划"}

<!--en:3b1a2852-->
[展开贝尔曼回溯]{.kicker}

<!--en:f853f082-->
从 $t = H$（$\mathbf{P}_H = \mathbf{Q}_H$）反向归纳，假设第 $t+1$ 步的未来代价为二次型 $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top\mathbf{P}_{t+1}\mathbf{x}'$，贝尔曼最优方程化为：

<!--en:100e9be2-->
- **关于 $\mathbf{u}$ 严格凸的二次型**：展开动作价值括号 $Q_t(\mathbf{x}, \mathbf{u})$ 可整理为 $\mathbf{x}$ 的二次项、交叉项 $2\mathbf{u}^\top\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x}$ 以及控制二次项 $\mathbf{u}^\top(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u}$。

<!--en:7d5edaaf-->
- **一阶最优性条件**：令 $\nabla_{\mathbf{u}} Q_t(\mathbf{x}, \mathbf{u}) = 2(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u} + 2\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x} = \mathbf{0}$，即可解析求得回溯的闭式解。

<!--en:4f00e5de-->
::: {.slide title="反向里卡蒂递推与增益矩阵"}

<!--en:bcdef964-->
[闭式线性状态反馈]{.kicker}

<!--en:757c5394-->
- **三条结构性质**：（1）每步复杂度 $O(d^3 + m^3)$；（2）$\mathbf{K}_t$ 与初始状态 $\mathbf{x}_0$ 无关；（3）加性高斯噪声 $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ 不改变 $\mathbf{K}_t$（*确定性等价*）。

<!--en:0e33df82-->
::: {.slide title="双积分器：LQR 自动推导出 PD 控制器" layout="tight"}

<!--en:5bb47a6b-->
[无限视界稳态反馈]{.kicker}

<!--en:01b93a7d-->
::: {.slide title="双积分器：LQR 自动推导出 PD 控制器（续）" layout="tight"}

<!--en:5bb47a6b-2-->
[无限视界稳态反馈]{.kicker}

<!--en:1453b7fd-->
将 `riccati_lqr` 应用于由加速度 $u_t$ 驱动的一维车辆 $\mathbf{x}_t = (p_t, v_t)^\top$，自动得到比例–微分（PD）控制器 $u_t^* = -k_p p_t - k_v v_t$：

<!--en:20e15f8f-->
- **渐近稳定性**：当 $H \to \infty$ 时，$\mathbf{P}_t \to \mathbf{P}_\infty$（离散代数里卡蒂方程），使 $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ 的所有特征值都严格位于单位圆内（$\rho < 1$）。

<!--en:c047ff2f-->
::: {.slide title="控制代价惩罚与阻尼速度的权衡"}

<!--en:4db807b3-->
[双积分器的闭环轨迹]{.kicker}

<!--en:338b2db6-->
从初始位置 $\mathbf{x}_0 = (1, 0)^\top$ 扫描控制惩罚 $R \in \{0.01, 0.10, 1.00\}$，可见 $\mathbf{R}$ 如何在执行器开销与收敛速度之间权衡：

<!--en:b0cb2959-->
- **低廉控制（$R = 0.01$）**：高增益 $\mathbf{K}_\infty = [7.613, 4.585]$ 迅速收缩状态误差（$\rho = 0.761$，价值 $P_{00} = 6.02$）。

<!--en:071055c2-->
- **昂贵控制（$R = 1.00$）**：温和增益 $\mathbf{K}_\infty = [0.930, 1.395]$ 缓慢制动（$\rho = 0.930$，价值 $P_{00} = 15.00$）。

<!--en:33c15fab-->
::: {.slide title="Pendulum-v1 连续控制基准"}

<!--en:0a6dd942-->
[非线性控制基准]{.kicker}

<!--en:5981ea43-->
- **严重欠驱动**：电机力矩截断在 $u_t \in [-2, 2]$，而水平位置（$\vartheta = \pi/2$）的峰值重力矩为 $\frac{1}{2}mgl = 5 > 2$。

<!--en:347d6790-->
- **阶段代价与平衡基线**：$c_t = \vartheta_t^2 + 0.1\,\dot{\vartheta}_t^2 + 0.001\,u_t^2$；随机策略得分 $\approx -1{,}200$，而起摆并保持平衡在随机起点上平均可达**约 $-200$ 或更高**。

<!--en:58f3bf72-->
::: {.slide title="在平衡点处线性化非线性物理系统"}

<!--en:97b94b3f-->
[一阶泰勒近似]{.kicker}

<!--en:87cbcc76-->
对于不动点 $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$ 附近的平滑非线性系统 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$，一阶泰勒展开在 $(\delta\mathbf{x}_t, \delta u_t)$ 上给出局部线性模型：

<!--en:550f9f3d-->
- **`Pendulum-v1` 的直立平衡点**：在 $(\vartheta^*, \dot{\vartheta}^*) = (0, 0)$、$u^* = 0$ 处，由 $\sin\vartheta_t \approx \vartheta_t$ 得到围绕不稳定顶部鞍点的精确局部线性模型 $(\mathbf{A}_p, \mathbf{B}_p)$。

<!--en:f8ac0d72-->
::: {.slide title="用局部 LQR 稳定直立倒立摆"}

<!--en:d8688f4d-->
[将不稳定特征值拉入单位圆内]{.kicker}

<!--en:c7255ef2-->
在直立平衡点 $\vartheta = 0$ 处计算 `Pendulum-v1` 的精确雅可比矩阵 $(\mathbf{A}_p, \mathbf{B}_p)$ 并运行里卡蒂递推，即可稳定该鞍点：

<!--en:8e266f8d-->
- **开环不稳定 vs. 闭环稳定**：开环雅可比矩阵存在不稳定特征值 $\lambda_1 = 1.2133 > 1$（倾角每步增长 $21\%$）；LQR 增益 $\mathbf{K}_\infty = [19.693, 5.263]$ 将两个特征值都拉入单位圆内（$0.8537$ 与 $0.2467$）。

<!--en:36d0f5ab-->
::: {.slide title="局部 LQR 在何处失效：力矩饱和"}

<!--en:8da34ba4-->
[欠驱动与捕获域]{.kicker}

<!--en:94fe11da-->
重力以 $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$ 的力矩向下拉动摆杆，而电机力矩截断在 $|u_t| \leq 2$，由此划定了 $|\vartheta| = \arcsin(2/5) \approx 0.412\text{ rad}$（$23.6^\circ$）的静态维持边界：

<!--en:0c650c16-->
- **清晰的吸引域阈值**：从 $\vartheta_0 = 0.20$ 或 $0.40\text{ rad}$ 出发时，截断线性 LQR 能接住摆杆并稳定在 $\vartheta_{200} = 0.000\text{ rad}$。

<!--en:ce823331-->
- **吸引域外失效**：在 $\vartheta_0 = 0.50\text{ rad}$（$5\sin 0.50 = 2.40 > 2$）或从底部（$\vartheta_0 = \pi$）出发时，满力矩 $u = -2$ 无法抗衡重力；起摆需要多回合**能量泵浦**。从 $0.60\text{ rad}$ 出发时摆杆同样坠落，只是摆动几圈后侥幸被接住。

<!--en:b2e8a7f7-->
::: {.slide title="迭代 LQR（iLQR）：沿轨迹线性化"}

<!--en:99799131-->
[高斯–牛顿轨迹优化]{.kicker}

<!--en:fce7b53d-->
- **平滑力矩压缩**：$u_t = 2\tanh(v_t)$ 以可微方式强制 $u_t \in (-2, 2)$。

<!--en:ef69c0d5-->
- **反向里卡蒂 + 前向线搜索**：计算时变雅可比矩阵 $(\mathbf{A}_t, \mathbf{B}_t)$，反向求解 $(k_t, \mathbf{K}_t)$，并以回溯步长 $\alpha$ 在真实非线性物理中前向推演。

<!--en:fe085d34-->
::: {.slide title="iLQR 发现多阶段能量泵浦" layout="tight"}

<!--en:87b66eb8-->
[从底部出发的非线性起摆]{.kicker}

<!--en:ae54042f-->
从下垂平衡态 $(\pi, 0)$ 出发经 35 次迭代，iLQR 在 $H = 80$ 步（$4.0\text{ s}$）内发现了三阶段起摆与捕获轨迹：

<!--en:f71d0087-->
- **第 0–10 步（反摆）**：向左推（$u_0 = -1.78$）至 $\vartheta_{10} = 2.65\text{ rad}$。

<!--en:70870944-->
- **第 10–30 步（能量泵浦）**：反转力矩（$u_{20} = +1.68$）穿过底部摆至 $\vartheta_{30} = 4.04\text{ rad}$。

<!--en:40ab622b-->
- **第 30–80 步（甩起与捕获）**：再次反转（$u_{40} = -1.83$），上冲途中仍保持 $\dot{\vartheta}_{40} = -4.44\text{ rad/s}$，最终制动停稳在 $\vartheta_{80} = 0.0001\text{ rad}$。

<!--en:db3d3971-->
::: {.slide title="iLQR 发现多阶段能量泵浦（续）"}

<!--en:87b66eb8-2-->
[从底部出发的非线性起摆]{.kicker}

<!--en:53bae74d-->
每隔 10 步的起摆轨迹，从下垂起点直至捕获后的直立状态：

<!--en:f5f1f813-->
::: {.slide title="开环 vs. TV-LQR vs. 滚动时域 MPC"}

<!--en:845a98a8-->
[从轨迹规划到闭环控制]{.kicker}

<!--en:f72870f8-->
1. **开环（$u_t = \bar{u}_t$）**：无视状态 $\mathbf{x}_t$ 直接施加预计算力矩；任何扰动都会使不稳定的顶部鞍点倾倒。

<!--en:90d2aeaa-->
2. **TV-LQR（$v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$）**：以零在线计算开销为路径套上局部反馈管道，但一旦被推出管道即失效。

<!--en:11787734-->
3. **滚动时域 MPC**：每步从测量状态 $\mathbf{x}_t$ 出发，以平移后的上一步规划为热启动重新求解 iLQR，仅施加 $u_{t|t}^*$ 并在第 $t+1$ 步重规划；若热启动规划未能到达顶部，则重新规划一条 60 步新起摆轨迹。

<!--en:14f9d41a-->
::: {.slide title="t = 45 脉冲扰动下的抗扰动测试" layout="tight"}

<!--en:16d9137a-->
[对比开环、TV-LQR 与 MPC]{.kicker}

<!--en:44b82a94-->
在 $t = 45$ 步（恰逢摆杆爬向捕获域时）施加外部角速度撞击 $\Delta\dot{\vartheta} \in \{0.0, +0.5, +2.2\}\text{ rad/s}$，即可区分三种控制器：

<!--en:6990b962-->
::: {.slide title="t = 45 脉冲扰动下的抗扰动测试（续）" layout="tall-output"}

<!--en:16d9137a-2-->
[对比开环、TV-LQR 与 MPC]{.kicker}

<!--en:8097d6eb-->
各控制器在不同撞击下的最终角度与回报：

<!--en:38c7aac4-->
::: {.slide title="相图与强撞击后的恢复"}

<!--en:caa4028d-->
[为何在线重规划不可或缺]{.kicker}

<!--en:1c64d539-->
对比下方三幅图，可以看出局部 LQR、轨迹优化与滚动时域重规划如何衔接：

<!--en:b7118125-->
- **中等撞击（$\Delta\dot{\vartheta} = +0.5$）**：开环坠落（$\vartheta_{120} = -2.94$），而 TV-LQR 与 MPC 均在线性管道内吸收了扰动（$\vartheta_{120} = 0.000$）。

<!--en:4cb7cdc2-->
- **强撞击（$\Delta\dot{\vartheta} = +2.2$）**：打断上冲；TV-LQR 围绕旧规划的线性反馈发生饱和而失效（$\vartheta_{120} = +1.96$），而 **MPC 发现热启动规划错过顶部，遂重新规划起摆并恢复 $\vartheta_{120} = 0.000$**。

<!--en:6f19a7bd-->
::: {.slide title="经典最优控制 vs. 强化学习"}

<!--en:92be91c3-->
[跨领域的统一词典]{.kicker}

<!--en:933f09ed-->
- **变量与目标**：最优控制在 $(\mathbf{x}_t, \mathbf{u}_t) \in \mathbb{R}^d \times \mathbb{R}^m$ 上最小化阶段代价 $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$；强化学习最大化折扣回报 $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$。

<!--en:726d12c5-->
- **回溯**：$\mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ 上的里卡蒂递推对应 $V(s), Q(s, a)$ 上的贝尔曼算子 $\mathcal{T}$。

<!--en:49549736-->
- **未知物理**：系统辨识 + MPC 直接衔接基于模型的 RL（§{sec_model_based}）与无模型策略梯度（§{sec_policygradient}）。

<!--en:46bca58d-->
::: {.slide title="概念检验：LQR、iLQR 与 MPC"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:b28f9f39-->
检验你对里卡蒂回溯、力矩饱和与滚动时域控制的直觉：

<!--en:799e1572-->
1. **里卡蒂维度**：对于状态维度为 $d = 36$ 的人形机器人，每轴粗分 $10$ 格的网格需要多少个条目？对称里卡蒂矩阵 $\mathbf{P}_t$ 又需要多少个独立元素？

<!--en:8b11b9a3-->
2. **确定性等价**：若零均值高斯阵风 $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ 扰动线性双积分器 $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$，最优反馈增益 $\mathbf{K}_t$ 会如何变化？

<!--en:7699d875-->
3. **TV-LQR vs. MPC**：为什么 TV-LQR 能从 $t = 45$ 处的 $+0.5\text{ rad/s}$ 脉冲中恢复，却在 $+2.2\text{ rad/s}$ 脉冲下彻底失效？

<!--en:557b98b6-->
**解答**：

<!--en:be245716-->
1. 10 格网格需要 $10^{36}$ 个单元，而 $\mathbf{P}_t \in \mathbb{R}^{36 \times 36}$ 仅有 $d(d+1)/2 = 36 \times 37 / 2 = 666$ 个独立数值。

<!--en:3b675c10-->
2. $\mathbf{K}_t$ 完全不变。在 $\mathbb{E}[(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})^\top\mathbf{P}_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})]$ 中，关于 $\mathbf{w}$ 的线性交叉项为零，且 $\mathbb{E}[\mathbf{w}^\top\mathbf{P}_{t+1}\mathbf{w}] = \textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ 仅增加一个与 $\mathbf{u}$ 无关的常数。

<!--en:3e196cab-->
3. $+0.5\text{ rad/s}$ 的推动仍使摆杆留在标称轨迹周围的局部线性管道内；而 $+2.2\text{ rad/s}$ 把摆杆砸回下方力矩饱和区，必须重新执行多回合能量泵浦（由 MPC 在线重规划完成）。

<!--en:bf971734-->
::: {.slide title="小结：经典最优控制方法"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:a026a255-->
| 方法 | 动力学与代价模型 | 策略形式与能力 |

<!--en:44776645-->
| **有限 / 无限视界 LQR** | 线性 $\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$，二次型 $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$ | 经由反向里卡蒂递推得到精确线性反馈 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ |

<!--en:2f6b126b-->
| **局部平衡点 LQR** | 不动点 $(\mathbf{x}^*, u^*)$ 处的雅可比线性化 $(\mathbf{A}, \mathbf{B})$ | 在执行器饱和限度内局部稳定不稳定平衡点 |

<!--en:7c20eacc-->
| **迭代 LQR（iLQR）** | 沿标称推演的时变雅可比矩阵 $(\mathbf{A}_t, \mathbf{B}_t)$ | 经由反向里卡蒂 + 线搜索发现非线性多回合轨迹 |

<!--en:405cc2b2-->
| **TV-LQR 跟踪** | 围绕标称 $(\bar{\mathbf{x}}_t, \bar{v}_t)$ 的线性微扰管道 | 应对小扰动的闭环反馈 $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$ |

<!--en:43d673c8-->
| **滚动时域 MPC** | 从 $\mathbf{x}_t$ 在线重解有限视界优化 | 全局闭环恢复；遭受强撞击后规划全新起摆轨迹 |
