<!--en:ab23166c-->
# 梯度惩罚与收敛性

<!--en:a0dadcc0-->
在 :numref:`sec_basic_gan` 的 Fashion-MNIST 实验中，判别器损失与生成器损失均未收敛到各自的理论平衡值。究竟是交替梯度下降收敛缓慢，还是它会围绕平衡点永无止境地盘旋而无法抵达？:numref:`sec_basic_gan`–:numref:`sec_gan_relativistic` 的总体散度分析刻画的是评判器处于精确最优解 $D^\star$ 时的极小极大目标，但在实践中两个网络执行的是小步长的同步或交替梯度更新，每次更新都在改变对方所面对的目标函数。

<!--en:f7e90f73-->
为直接分析梯度训练的动力学，:citet:`Mescheder.Geiger.Nowozin.2018` 提出了 *Dirac-GAN*——一个极简的双参数问题，由点质量数据分布、点质量生成器与线性评判器构成。即便在这个仅有两参数的系统上，无正则化的梯度下降也无法收敛，而惩罚评判器输入梯度的平方范数（$R_1$ 与 $R_2$）则使平衡点局部渐近稳定。将这些零中心梯度惩罚与 :numref:`sec_gan_relativistic` 的相对配对目标相结合，即得本章余下部分采用的 R3GAN 方案 :cite:`Huang.Gokaslan.Kuleshov.ea.2024`。

<!--en:e7fdb15b-->
## Dirac-GAN

<!--en:2ab44fb6-->
### 双参数极小极大系统

<!--en:81aac297-->
设数据分布为原点处的点质量 $p = \delta_0$，生成器在 $\theta \in \mathbb{R}$ 处放置点质量 $q_\theta = \delta_\theta$（从而 $q_\theta = p$ 当且仅当 $\theta = 0$），评判器为无偏置线性函数 $D_\psi(x) = \psi x$。在对称间隔目标 $V_\ell(D) = \mathbb{E}_{x \sim p}[\ell(D(x))] + \mathbb{E}_{x' \sim q}[\ell(-D(x'))]$（:numref:`sec_gan_objectives`）下，两个期望均化简为单点求值：

<!--en:46617fa8-->
我们取 logistic 收益 $\ell(t) = \log \sigma(t)$，它满足 $\ell'(t) = \sigma(-t) > 0$ 且 $\ell''(t) = -\sigma(t)\sigma(-t) < 0$，其中 $\ell'(0) = \tfrac12$、$\ell''(0) = -\tfrac14$。

<!--en:377554df-->
对任意 $\theta \neq 0$，$p$ 与 $q_\theta$ 的支集不相交：对 $\psi$ 最大化 $V(\theta, \psi)$ 会令 $\psi\theta \to -\infty$，使所有 $\theta \neq 0$ 处均取常数 $\sup_\psi V(\theta, \psi) = \ell(0)$，关于 $\theta$ 的梯度为零。

<!--en:c37801fd-->
### 连续时间中的无阻尼振荡

<!--en:38583078-->
梯度训练并非直接求解 $\sup_\psi V(\theta, \psi)$，而是从当前值出发增量更新 $\theta$ 与 $\psi$。:eqref:`eq_gan_dirac_value` 的唯一驻点是平衡点 $(\theta, \psi) = (0, 0)$。在同步连续时间梯度流（$\dot\theta = -\partial_\theta V$，$\dot\psi = +\partial_\psi V$）下，

<!--en:7e7cf81a-->
由于速度向量 $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)\,(\psi, -\theta)$ 处处与状态向量 $(\theta, \psi)$ 正交，到原点的平方距离守恒：

<!--en:c1c55a43-->
对任意严格递增收益 $\ell$，每条轨迹都是围绕 $(0, 0)$ 的等半径闭合圆周：生成器参数 $\theta$ 跨越 $0$ 来回振荡，永远不会收敛。

<!--en:81fa7ba7-->
在 $(\theta, \psi) = (0, 0)$ 附近对 :eqref:`eq_gan_dirac_flow` 线性化（:numref:`subsec_mdl-ode-linearization`），可得雅可比矩阵及其特征值：

<!--en:92dc98f3-->
纯虚特征值对应线性*中心*（即双线性鞍点问题 $\min_\theta \max_\psi \theta\psi$，:citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018`）。注意标量因子 $\ell'(-\psi\theta) = \sigma(D_\psi(\theta)) = w_{\textrm{sat}}$ 同时乘在两个分量上，因此只会缩放沿圆周运动的角速度。

<!--en:35fff7fe-->
### 离散时间中的向外螺旋与极限环

<!--en:7ca86f7c-->
在离散时间下，步长为 $h > 0$ 的同步梯度下降执行更新 $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$。由于 $\mathbf{u}(\theta, \psi) \perp (\theta, \psi)$，由勾股定理得：

<!--en:fa5b8075-->
因此，对任意 $h > 0$，每一步同步离散更新都严格*增大*到平衡点的距离，导致迭代点向外螺旋发散（练习 :exref:`ex_convergence-discrete-simultaneous-update-dirac`）。

<!--en:a8f0af25-->
交替梯度更新（先更新 $\psi$，再用更新后的 $\psi$ 更新 $\theta$）略胜一筹：在 $(0, 0)$ 附近，每半步都是保面积的线性错切，因此复合雅可比矩阵的行列式为 $1$。当 $h\,\ell'(0) \leq 2$ 时，两个特征值均位于单位圆上 :cite:`Mescheder.Geiger.Nowozin.2018`，交替迭代点在原点周围的有界环带内盘旋而不收敛（练习 :exref:`ex_convergence-alternating-updates`）。无论是非饱和生成器损失（在原点处具有相同的线性化矩阵 $J$）还是相对配对损失（$\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$，具有完全相同的梯度场），都无法改变这些局部特征值。

<!--en:b69554aa-->
## 零中心梯度惩罚

<!--en:72d3a980-->
要使平衡点 $(\theta, \psi) = (0, 0)$ 局部渐近稳定，必须将雅可比矩阵的特征值从虚轴移入左开半平面 $\operatorname{Re}(\nu) < 0$。由于平衡态评判器必然平坦（当 $q = p$ 时 $\nabla_x D^\star(x) = 0$），惩罚评判器输入梯度的平方范数既能为评判器引入阻尼，又不会移动平衡点 $q = p$。

<!--en:35f868a2-->
:citet:`Mescheder.Geiger.Nowozin.2018` 定义了两种*零中心梯度惩罚*：$R_1$（在真实数据 $x \sim p$ 处计算）与 $R_2$（在生成样本 $x' \sim q$ 处计算）：

<!--en:2892305e-->
其中惩罚权重 $\gamma > 0$。评判器最大化 $V_\ell(D) - R_1 - R_2$，生成器目标保持不变。记 $m = (p + q)/2$，二者之和即为混合分布下的期望平方梯度范数：

<!--en:6ad8898e-->
### 为 Dirac-GAN 引入阻尼

<!--en:2d68e6af-->
对线性评判器 $D_\psi(x) = \psi x$，处处有 $\nabla_x D_\psi(x) = \psi$，于是 $R_1 = R_2 = \tfrac{\gamma}{2}\psi^2$。从评判器目标中减去 $\tfrac{\gamma}{2}\psi^2$ 会向 $\dot\psi$ 加入线性阻尼项 $-\gamma\psi$（若同时包含 $R_1$ 与 $R_2$ 则为 $-2\gamma\psi$）：

<!--en:c488a4cc-->
$(0, 0)$ 处的雅可比矩阵与特征值变为：

<!--en:0dffd9df-->
对任意 $\gamma > 0$，两个特征值均具有严格负实部（$\operatorname{Re}(\nu_{1,2}) < 0$），从而平衡点 $(0, 0)$ 局部指数稳定。特征多项式 $\nu^2 + \gamma\nu + \ell'(0)^2 = 0$ 与阻尼谐振子完全相同（:numref:`subsec_mdl-ode-linearization`），呈现三种状态：

<!--en:af678754-->
1. *欠阻尼*（$\gamma < 2\ell'(0)$）：一对实部为 $-\gamma/2$ 的共轭复特征值；轨迹向内螺旋收敛（在同步欧拉步下当 $h < \gamma / \ell'(0)^2$ 时收敛，见练习 :exref:`ex_convergence-discrete-simultaneous-update-dirac`）。

<!--en:68937d32-->
2. *临界阻尼*（$\gamma = 2\ell'(0)$，对 logistic 损失即 $\gamma = 1$）：重实特征值 $\nu = -\ell'(0)$，给出最快的无振荡衰减。

<!--en:2cc32bd2-->
3. *过阻尼*（$\gamma > 2\ell'(0)$）：两个负实特征值，其中慢模态 $\nu \approx -\ell'(0)^2/\gamma$ 随着 $\gamma$ 增大而衰减变慢。

<!--en:8169131c-->
### 相图

<!--en:91ef77a5-->
我们从 $(\theta_0, \psi_0) = (1, 1)$（初始半径 $\sqrt{2} \approx 1.41$）出发，分别用四阶龙格–库塔（`rk4_step`）、同步前向欧拉（`euler_step`）与交替梯度更新（`alt_step`）积分 :eqref:`eq_gan_dirac_flow`，验证上述四种动力学状态。

<!--en:95e99743-->
所有轨迹均始于红点 $(\theta, \psi) = (1, 1)$，距黑叉标出的平衡点距离为 $\sqrt 2 \approx 1.41$。左图展示连续流；中图展示步长 $h = 0.2$ 的 300 步同步更新与 2,000 步交替更新；右图展示同样步长下带惩罚的 300 步同步更新，分别取欠阻尼的 $\gamma = 0.3$ 与临界阻尼的 $\gamma = 1$。

<!--en:f405f265-->
相图完全印证了四项预测：连续流（`RK4`）沿半径 $1.41$ 的圆周盘旋；300 步同步欧拉更新向外螺旋至半径 $2.87$；交替更新在 $[1.34, 1.42]$ 的环带内盘旋；加入零中心惩罚后，同步欧拉更新直奔原点（欠阻尼 $\gamma = 0.3$ 处达 $6.5 \times 10^{-4}$，临界阻尼 $\gamma = 1$ 处达 $7 \times 10^{-12}$）。

<!--en:76f9a98c-->
### 一般网络的局部收敛性与惩罚比较

<!--en:ed725751-->
:citet:`Mescheder.Geiger.Nowozin.2018` 将这一局部稳定性分析从双参数 Dirac-GAN 推广至一般神经网络：在生成器表示数据分布 $p$ 且评判器在 $\operatorname{supp}(p)$ 上平坦的平衡点附近，只要评判器具备足够的局部容量以检测一阶生成器扰动，带有 $R_1$ 或 $R_2$（且严格凹损失满足 $\ell'(0) \neq 0, \ell''(0) < 0$）的同步与交替梯度更新都会指数收敛至平衡流形（:citet:`Huang.Gokaslan.Kuleshov.ea.2024` 为相对配对目标建立了类似的局部收敛定理）。

<!--en:822c60b1-->
上述分析同样解释了两项重要的实践设计选择：

<!--en:48cc943c-->
- **零中心（$R_1, R_2$）对比 1-中心（WGAN-GP）惩罚**：WGAN-GP 惩罚 $(\|\nabla_x D\| - 1)^2$，即使在 $q = p$ 时也强迫评判器保持单位斜率。在采用线性收益 $\ell(t) = t$ 的 Dirac-GAN 上，1-中心惩罚会阻止收敛到 $\theta = 0$：当 $\gamma \geq 2$ 时，它将生成器停驻在 $|\theta| = \gamma$ 处（Wasserstein 梯度与惩罚平衡）；当 $\gamma$ 更小时，生成器越过该点并持续循环（练习 :exref:`ex_convergence-one-centered-dynamics`）。

<!--en:83810c83-->
- **同时使用 $R_1$ 与 $R_2$ 对比单用 $R_1$**：在 $q = p$ 附近，$R_1$ 与 $R_2$ 等价。但在远离平衡点时，$R_1$ 只惩罚真实数据点 $x \sim p$ 处的评判器斜率，对生成样本 $x' \sim q$ 处的斜率不加约束（例如 $D_c(x) = -cx^2$ 在 $p = \delta_0$ 处斜率为零、故 $R_1 = 0$，允许 $c \to \infty$ 并在 $x' = 1$ 处引发生成器梯度爆炸；练习 :exref:`ex_convergence-one-sided-penalty`）。加入 $R_2$ 可一并约束生成样本处的评判器梯度。

<!--en:515a8d1f-->
## 梯度惩罚对价值函数的影响

<!--en:c04e957e-->
零中心惩罚 $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D\|^2]$ 会如何改变生成器在平衡点附近最小化的散度？

<!--en:a0a8be0a-->
### 局部二次近似与高斯平移

<!--en:fcd9d021-->
在 $q = p$ 附近，最优评判器 $D$ 很小。将 $V_\ell(D)$ 内的 $\ell(t) \approx \ell(0) + \ell'(0)t - \tfrac12|\ell''(0)|t^2$ 对 $D$ 展开至二阶，得：

<!--en:9622b18f-->
其中 $\langle p - q, D \rangle = \mathbb{E}_p[D] - \mathbb{E}_q[D]$。考虑相距微小偏移 $\mu$ 的两个单位方差高斯分布 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$，以及线性评判器 $D(x) = cx$。对 $\mu$ 取主导阶，$\langle p - q, D \rangle = -c\mu$，$\int m\,D^2 \approx c^2$，惩罚项为 $\gamma\int m\,\|\nabla_x D\|^2 = \gamma c^2$。对 $c$ 最大化凹二次函数 $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$，可得最优斜率 $c^\star = -\frac{\ell'(0)\mu}{2(|\ell''(0)| + \gamma)}$ 与价值：

<!--en:5b4ac788-->
可见惩罚项将评判器斜率与局部价值同时缩小 $1 + 4\gamma$ 倍。当 $\gamma = 0$ 时恢复 $\mu^2/4 \approx 2\,\mathrm{JS}(p, q)$；当 $\gamma$ 较大时，价值按 $\mu^2/(16\gamma) = \tfrac{\ell'(0)^2}{4\gamma} W_2(p, q)^2$ 缩放。下面我们在 1D 网格上用牛顿法求精确带惩罚最优解，验证这一闭式近似。

<!--en:704835f9-->
对小偏移（$\mu = 0.2$），二次公式 $\mu^2/(4 + 16\gamma)$ 在所有 $\gamma$ 上与精确数值解吻合至 1% 以内。

<!--en:f850962c-->
### 对偶 Sobolev 范数与低通滤波

<!--en:5490029c-->
对于平衡点附近的一般分布 $p$ 与 $q$，分部积分可将梯度惩罚写成 $\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{L}_m D \rangle$，其中 $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$ 为 $m$-加权拉普拉斯算子。在所有函数 $D$ 上最大化局部二次近似可得（练习 :exref:`ex_convergence-prove-eqref-eq-gan`）：

<!--en:ae769464-->
当 $\gamma \to 0$ 时，它退化为 $\tfrac{\ell'(0)^2}{4|\ell''(0)|} \int (p - q)^2/m \approx 2\,\mathrm{JS}(p, q)$。当 $\gamma \to \infty$ 时，它趋近于平方*对偶 Sobolev 范数* $\dot H^{-1}(m)$ 的倍数：

<!--en:43a22a09-->
在 $m$ 近似均匀的区域，$\mathcal{L}_m$ 将波数为 $\omega$ 的傅里叶模态乘以 $m\omega^2$，从而赋予该模态权重 $(|\ell''(0)| + \gamma\omega^2)^{-1}$ 而非 $|\ell''(0)|^{-1}$。因此，$R_1 + R_2$ 相当于作用在 $p - q$ 上的空间*低通滤波器*，截止长度尺度为 $\sqrt{\gamma / |\ell''(0)|}$（logistic 损失下为 $2\sqrt{\gamma}$）。由于 $\nabla_x D$ 的量纲是长度的倒数，$\gamma$ 具有长度平方的量纲，并随数据分辨率与范数缩放。此外要注意，$R_1 + R_2$ 仅在 $m = (p+q)/2$ 的支集上惩罚 $\nabla_x D$；跨越不相交支集之间的空白空间时，梯度仍依赖神经网络评判器的光滑性（练习 :exref:`ex_convergence-penalized-best-response`）。

<!--en:4eb8ea01-->
## R3GAN 方案

<!--en:67f75286-->
R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` 将相对配对损失（:numref:`sec_gan_relativistic` 中的 `d2l.rpgan_loss_D` 与 `d2l.rpgan_loss_G`）与两个零中心梯度惩罚 $R_1$ 和 $R_2$ 结合起来。

<!--en:1e671c9a-->
### 损失与惩罚的实现

<!--en:ce74f528-->
为便于对比，我们也以相同的 `(critic, real, fake)` 接口保存 `gan_loss_D` 与 `gan_loss_G`，分别实现 :numref:`sec_basic_gan` 的经典 logistic 判别器损失与非饱和生成器损失。

<!--en:afaabf95-->
惩罚函数返回两个小批量上的逐样本平方输入梯度（尚未乘以系数 $\gamma/2$）。它对评判器打分之*和*关于输入小批量求导：由于每个分数只依赖自身所在行，一次反向传播即可得到所有样本的输入梯度（会混合行间信息的批量规范化会破坏这一性质）。输入梯度保留在自动微分计算图中，以便优化器进一步对评判器参数求惩罚项的导数；样本本身保持常量。二次求导使一次带惩罚评判器更新的开销约等于两次反向传播。

<!--en:8699414f-->
`create_graph=True` 为二次求导保留输入梯度的计算图，`detach` 将样本固定为常量。

<!--en:a6741bf1-->
对打分之和调用 `jax.grad` 得到输入梯度；对惩罚项关于评判器参数求导会在其外再嵌套一层梯度，而 `jax.lax.stop_gradient` 将样本固定为常量。

<!--en:d053ca34-->
### 训练步

<!--en:589072f4-->
训练循环在双方之间每次交替执行一步。`critic_step` 固定生成小批量，对评判器损失加上 $\gamma/2$ 倍两项惩罚执行一次优化器更新，并返回损失以及真实与生成样本上平方输入梯度的小批量均值（未乘 $\gamma/2$ 前的 $R_1$ 与 $R_2$），以便循环记录评判器的陡峭程度。随后 `generator_step` 针对更新后的评判器执行一步生成器损失更新。可选标签 `y` 用于 :numref:`sec_gan_conditional` 的条件评判器。

<!--en:240cf81a-->
损失函数是编译步的静态参数，因此每对损失只需编译一次；而 $\gamma$ 是被追踪的动态值，修改它无需重新编译。

<!--en:871700d8-->
### 25 高斯网格上的模式覆盖

<!--en:bf6d0766-->
为检验 $R_1 + R_2$ 与成对排序在神经网络中对模式覆盖的影响，我们在 $5 \times 5$ 二维高斯网格（间距 $2.0$，标准差 $\sigma = 0.05$）上训练 3 层 MLP 生成器（64 维潜在变量，两个 256 单元 ReLU 隐藏层）与 3 层 leaky-ReLU MLP 评判器。我们用四项指标评估 10,000 个生成样本：

<!--en:71d36f1a-->
1. *覆盖模式数*：获得的模式内样本数至少达到均分份额（$1/25$）之 $1/5$ 的模式个数。

<!--en:d8335a76-->
2. *模式内比例*：落在最近模式中心 $3\sigma = 0.15$ 范围内的样本比例（真实分布为 $98.9\%$）。

<!--en:a3a2a7d4-->
3. 到最近中心的*平均距离*（真实分布 $\approx 0.06$）。

<!--en:3fa0bf75-->
4. 生成样本处的*评判器陡峭度* $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$。

<!--en:5a3e0c32-->
为对照网格中心 `centers` 评估生成点云，`mode_stats` 将每个样本分配给最近的模式中心，并返回覆盖模式数、落在 $3\sigma$ 内的样本比例以及到最近中心的平均距离：

<!--en:e66879ba-->
`train_grid` 交替运行 `critic_step` 与 `generator_step` 共 10,000 步（批量大小 1,024），使用 $\beta_1 = 0$ 的 Adam（遵循 R3GAN，因为旋转向量场中的正一阶动量会缩小稳定域），并将学习率从 $2 \times 10^{-3}$ 余弦衰减至 $2 \times 10^{-4}$。

<!--en:50f73ea8-->
我们执行 $2 \times 2$ 因子实验，交叉组合两种目标（经典非饱和 `NS` 与 `pairing`）以及 $\gamma = 0$（无惩罚）与 $\gamma = 1$（$R_1 + R_2$），每组运行三个随机种子，外加一组 $\gamma = 10$ 的过阻尼对照。

<!--en:a4879047-->
下面我们汇总各次运行 10,000 个生成样本上的 `mode_stats`，并列出评判器最终的平方梯度范数 $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$：

<!--en:0056605a-->
将四个主实验组首次运行各 3,000 个生成样本与 25 个模式中心（`grid`）叠画，即可直观看出模式覆盖的差异：

<!--en:5ab7920e-->
实验结果清晰分离了梯度惩罚与配对损失各自的作用：

<!--en:cd9d7eeb-->
- **梯度惩罚驱动模式覆盖**：无惩罚（$\gamma = 0$）时，评判器梯度保持陡峭（$\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$），模式覆盖极不稳定（随随机种子跌至 12～25 个模式）。加入 $\gamma = 1$ 的 $R_1 + R_2$ 后，评判器梯度下降三个数量级（$\sim 10^{-3}$），在 `NS` 与 `pairing` 下每次运行都覆盖全部 25 个模式。

<!--en:93c0b679-->
- **大 $\gamma$ 导致过阻尼**：将 $\gamma$ 增至 $10$ 会使评判器过度平坦（$\sim 10^{-4}$），显著拖慢收敛，10,000 步后仅有 20%～30% 的样本落在模式 $3\sigma$ 范围内。

<!--en:7b9081cb-->
最后，查看检查点轨迹可说明为何平稳的评判器损失曲线必须谨慎解读：

<!--en:d6fa9238-->
在带惩罚运行中，从第一个检查点起评判器损失就紧贴其平衡值（`NS` 为 $2\log 2 \approx 1.39$，`pairing` 为 $\log 2 \approx 0.69$），即便此时仅有 1%～3% 的生成样本落在模式上——这是因为梯度惩罚处处压低了 $D(x)$。处于平衡值的评判器损失只表明评判器平坦，并不必然说明生成器已经收敛。

<!--en:30ac03ff-->
## 小结

<!--en:f3db6f33-->
在双参数 Dirac-GAN（$p = \delta_0, q_\theta = \delta_\theta, D_\psi(x) = \psi x$）上，连续时间梯度流沿等半径圆周盘旋，同步离散步向外螺旋发散，交替离散步则困在有界环带中。减去零中心梯度惩罚 $R_1 = \frac{\gamma}{2}\mathbb{E}_p[\|\nabla_x D(x)\|^2]$ 与 $R_2 = \frac{\gamma}{2}\mathbb{E}_q[\|\nabla_{x'} D(x')\|^2]$ 可对任意 $\gamma > 0$ 将雅可比特征值移入左开半平面（$\operatorname{Re}(\nu_{1,2}) < 0$），使平衡点局部指数稳定。在平衡点附近，$R_1 + R_2$ 作为作用于 $p - q$ 的空间低通滤波器（logistic 损失下截止长度尺度为 $2\sqrt{\gamma}$），在大尺度上接近 $2\,\mathrm{JS}(p, q)$，在细尺度上过渡到平方对偶 Sobolev 范数 $\|p - q\|_{\dot H^{-1}(m)}^2$。实验上，在 25 高斯网格中，取 $\gamma = 1$ 的 $R_1 + R_2$ 将评判器陡峭度降低三个数量级，使经典 logistic 与相对配对两种目标均实现完整模式覆盖。

<!--en:2294243a-->
## 练习

<!--en:6e8d31fd-->
1. [code] **Dirac-GAN 的离散时间稳定性**。步长为 $h$ 的同步梯度下降执行映射 $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$。
    1. 证明当 $\gamma = 0$ 时，离散更新在 $(0, 0)$ 处的雅可比特征值为 $1 \pm i\,h\,\ell'(0)$，对任意 $h > 0$ 其模长 $\sqrt{1 + h^2\ell'(0)^2} > 1$。
    1. 当 $\gamma > 0$ 时，特征值为 $1 + h\nu_{1,2}$，其中 $\nu_{1,2}$ 来自 :eqref:`eq_gan_dirac_pen`。证明在欠阻尼区 $\gamma < 2\ell'(0)$ 内，离散更新局部稳定（$|1 + h\nu_{1,2}| < 1$）当且仅当 $h < \gamma / \ell'(0)^2$。
    1. 在 $h = 1.1$ 与 $h = 1.3$ 处运行 `trajectory(euler_step, (0.1, 0.1), h, 3000, gamma=0.3)`，验证 $\gamma = 0.3$（$\ell'(0) = \tfrac12$，阈值 $h = 1.2$）处的这一阈值。
   :exlabel:`ex_convergence-discrete-simultaneous-update-dirac`

<!--en:1e4201a7-->
1. **Dirac-GAN 上的带惩罚最优响应**。考虑采用 $\ell = \log \sigma$ 的 Dirac-GAN 上的 $V_\gamma(\theta) = \sup_\psi \{V(\theta, \psi) - \gamma\psi^2\}$。
    1. 证明对小 $\theta$，最大化斜率为 $\psi^\star \approx -\ell'(0)\theta / (2\gamma)$ 且 $V_\gamma(\theta) = 2\ell(0) + \frac{\ell'(0)^2}{4\gamma}\theta^2 + O(\theta^4)$，与 $W_2(\delta_0, \delta_\theta) = |\theta|$ 下的 :eqref:`eq_gan_sobolev` 一致。
    1. 现令 $D$ 取遍受 $\gamma\int m\,\|\nabla_x D\|^2$ 惩罚的所有可微函数。证明对点质量 $p = \delta_0$ 与 $q_\theta = \delta_\theta$（$\theta \neq 0$），$\sup_D \{V_\ell(D) - R_1 - R_2\} = 2\sup_t \ell(t)$ 与 $\theta$ 无关。为何有限神经网络评判器仍能跨越间隔提供非零梯度？
   :exlabel:`ex_convergence-penalized-best-response`

<!--en:38d187f2-->
1. **单用 $R_1$ 与联用 $R_1 + R_2$ 的对比**。令 $p = \delta_0$、$q = \delta_1$、$\ell = \log \sigma$，考虑二次评判器 $D_c(x) = -cx^2$（$c \geq 0$）。
    1. 计算 $D_c$ 的 $R_1$ 与 $R_2$，并证明 $V_\ell(D_c) - R_1$ 关于 $c$ 严格递增，因而不存在有限极大值点。
    1. 证明在非饱和生成器损失 $-\log \sigma(D_c(x'))$ 下，$x' = 1$ 处的生成器梯度幅值随 $c$ 无界增长，而减去 $R_1 + R_2$ 则给出有限极大值点 $c^\star < 1/(8\gamma)$。
   :exlabel:`ex_convergence-one-sided-penalty`

<!--en:761818a1-->
1. [code] **Dirac-GAN 上的交替更新**。● 交替更新先执行 $\psi_{k+1} = \psi_k + h\,u_\psi(\theta_k, \psi_k)$，再执行 $\theta_{k+1} = \theta_k + h\,u_\theta(\theta_k, \psi_{k+1})$。
    1. 对 $\gamma = 0$ 在 $(0, 0)$ 处线性化组合更新，证明其雅可比行列式为 $1$，且特征值位于单位圆上当且仅当 $h\,\ell'(0) \leq 2$。
    1. 在 $\gamma = 0$ 下对 $h \in \{0.2, 1, 3, 5\}$ 运行 `trajectory(alt_step, (0.1, 0.1), h, 10**5)`，记录最后 $10^4$ 步的最小与最大半径，并与 $h = 0.2$、$\gamma = 0.3$ 的情形对比。
   :exlabel:`ex_convergence-alternating-updates`

<!--en:75285a96-->
1. [code] **局部二次价值与低通滤波**。● 记 $\mathcal{A} = |\ell''(0)|\,m + \gamma\mathcal{L}_m$，其中 $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$。
    1. 利用分部积分证明

       $$|\ell''(0)|\int m\,D^2 + \gamma\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{A}D \rangle$$

       并通过沿射线 $t D_0$ 最大化及应用柯西–施瓦茨不等式推导 :eqref:`eq_gan_local_value`。
    1. 令 $p = \mathcal{N}(0, 1)$ 与 $q(x) = p(x)(1 + 0.1\sin(\omega x))$。利用 `penalized_value` 对 $\omega \in \{0.5, 2, 8\}$ 计算 $\gamma \in \{0.01, 0.1, 1\}$ 处的带惩罚价值与 $\gamma = 0$ 处无惩罚价值之比，并与均匀 $m$ 时的傅里叶衰减因子 $(1 + 4\gamma\omega^2)^{-1}$ 对比。
   :exlabel:`ex_convergence-prove-eqref-eq-gan`

<!--en:92f68bc6-->
1. [code] **Dirac-GAN 上的 1-中心惩罚动力学**。● 考虑 WGAN 线性收益 $\ell(t) = t$（$\ell'(0) = 1$），并从评判器目标中减去 1-中心惩罚 $\frac{\gamma}{2}(|\psi| - 1)^2$。
    1. 证明同步梯度场对任意 $\psi \neq 0$ 永不为零，并求出其在 $\psi \to 0^\pm$ 时的单侧极限为零的生成器位置 $\theta$。
    1. 修改 `dirac_field` 以使用 1-中心惩罚，从 $(1, 1)$ 出发以 $h = 0.01$ 在 $\gamma = 1$ 与 $\gamma = 3$ 下各运行 `trajectory` 40,000 步，验证在 $\gamma = 3$ 处生成器停滞在 $\theta = 3$。
   :exlabel:`ex_convergence-one-centered-dynamics`

<!--en:7602ff77-->
[讨论](https://d2l.discourse.group/t/36811)

<!--en:dab7527a-->
极小极大博弈动力学与梯度惩罚<br>**Dirac-GAN · 旋转向量场 · 向外螺旋与极限环 · 零中心 $R_1$ 与 $R_2$ 惩罚 · 对偶 Sobolev 滤波 · R3GAN**

<!--en:8f508d5d-->
::: {.slide title="平衡点存在性与梯度收敛性"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:4785a917-->
- **静态最优解与耦合动力学**：第 §{num:sec_basic_gan}–§{num:sec_gan_relativistic} 节假定 $D$ 停留在 $D^\star$，而实践中双方执行增量梯度步，不断改变对方的目标函数。

<!--en:9ae46741-->
- **极简反例（Mescheder 等，2018）**：即便在仅有两参数、平衡点唯一为 $(0, 0)$ 的极小极大博弈中，从 $(1, 1)$ 出发执行 $300$ 步同步梯度更新（$h = 0.2$），到 $(0, 0)$ 的距离反而**翻倍**（从 $1.41$ 增至 $2.87$）。

<!--en:60893f85-->
- **核心问题**：零中心惩罚（$R_1, R_2$）如何使平衡点局部指数稳定？

<!--en:995a545c-->
::: {.slide title="Dirac-GAN：双参数极小极大系统"}

<!--en:501c00ab-->
[极简解析模型]{.kicker}

<!--en:f42a6077-->
- **两个标量参数（Mescheder 等，2018）**：真实数据 $p = \delta_0$，生成器 $q_\theta = \delta_\theta$（$q_\theta = p \iff \theta = 0$），线性评判器 $D_\psi(x) = \psi x$。

<!--en:f22b439f-->
- **不连续最优响应**：对任意 $\theta \neq 0$，最大化 $\psi$ 会令 $\psi\theta \to -\infty$，给出平坦的 $\sup_\psi V(\theta, \psi) = \ell(0)$，斜率为零。

<!--en:e5cb70a9-->
::: {.slide title="连续时间梯度流沿圆周盘旋"}

<!--en:0feff368-->
[旋转向量场]{.kicker}

<!--en:8ca68fe9-->
- **半径精确守恒**：由于速度 $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)(\psi, -\theta)$ 与 $(\theta, \psi)$ 正交，有 $\frac{d}{dt}(\theta^2 + \psi^2) = 0$。

<!--en:045b52f0-->
- **纯虚雅可比特征值**：在 $(0, 0)$ 处线性化得 $J = \left(\begin{smallmatrix} 0 & \ell'(0) \\ -\ell'(0) & 0 \end{smallmatrix}\right)$，特征值 $\nu_{1,2} = \pm i\,\ell'(0)$——线性**中心**，轨迹永久沿圆周盘旋。

<!--en:4484cc5c-->
::: {.slide title="离散时间：向外螺旋对比极限环带"}

<!--en:4b0f8e8a-->
[离散化隐患]{.kicker}

<!--en:943ae092-->
- **对所有 $h > 0$，同步欧拉步均向外螺旋**：因 $\mathbf{u} \perp (\theta, \psi)$，每步都增大半径（特征值 $1 \pm i\,h\,\ell'(0)$ 模长 $> 1$）。

<!--en:8bbb9d5f-->
- **交替步保面积**：复合 $\psi$ 与 $\theta$ 半步得到 $\det = 1$ 的 $2 \times 2$ 矩阵，使迭代点被困在有界环带内而不收敛。

<!--en:50792677-->
::: {.slide title="无惩罚与带惩罚梯度流的相图"}

<!--en:7c839ab5-->
[数值积分]{.kicker}

<!--en:99917632-->
从 $(\theta_0, \psi_0) = (1, 1)$（初始半径 $\sqrt{2} \approx 1.41$）出发积分 Dirac-GAN，印证了全部四种动力学状态：

<!--en:86493375-->
- **左（`flow`）**：连续 RK4 积分沿半径 $1.41$ 的圆周盘旋。

<!--en:92f2c76a-->
- **中（`steps`，$h = 0.2$）**：$300$ 步同步更新向外螺旋至半径 $2.87$，而 $2{,}000$ 步交替更新在 $[1.34, 1.42]$ 内盘旋。

<!--en:c624dff0-->
- **右（`penalized`，$h = 0.2$）**：加入零中心评判器惩罚后，同步欧拉步直奔 $(0, 0)$（$\gamma = 0.3$ 处达半径 $6.5 \times 10^{-4}$，$\gamma = 1.0$ 处达 $7 \times 10^{-12}$）。

<!--en:fee07822-->
::: {.slide title="零中心梯度惩罚（R₁ 与 R₂）"}

<!--en:409a615b-->
[为评判器引入阻尼]{.kicker}

<!--en:354c6a88-->
- **为何惩罚输入梯度**？在 $q = p$ 处，最优对数密度比评判器 $D^\star(x) = \log(p/q) = 0$ **完全平坦**（$\nabla_x D^\star = \mathbf{0}$），因此惩罚 $\|\nabla_x D\|^2$ 不会移动平衡点 $q = p$。

<!--en:954617e6-->
- **合并混合惩罚**：最大化 $V_\ell(D) - R_1 - R_2$ 即减去 $R_1 + R_2 = \gamma\,\mathbb{E}_{x \sim m}[\|\nabla_x D(x)\|^2]$。

<!--en:70845e5f-->
::: {.slide title="特征值与三种谐振子阻尼状态"}

<!--en:7f8dad08-->
[阻尼谐振子]{.kicker}

<!--en:4d678fa7-->
- **对所有 $\gamma > 0$ 局部指数稳定**：在全部三种谐振子状态（欠阻尼 $0 < \gamma < 2\ell'(0)$、临界阻尼 $\gamma = 2\ell'(0)$、过阻尼 $\gamma > 2\ell'(0)$）下均有 $\operatorname{Re}(\nu_{1,2}) < 0$。

<!--en:8ced3575-->
- **过阻尼陷阱（$\gamma \gg 1$）**：当 $\gamma$ 过大时，慢特征值 $\nu_{\textrm{slow}} \approx -\ell'(0)^2/\gamma \to 0$ 会拖慢生成器收敛。

<!--en:8d1e4504-->
::: {.slide title="一般网络局部收敛性与惩罚设计"}

<!--en:8ef87564-->
[泛化与设计准则]{.kicker}

<!--en:1d878eae-->
- **局部指数收敛（Mescheder 等，2018）**：在 $q_{\theta^\star} = p$ 且 $D_{\psi^\star}$ 在 $\operatorname{supp}(p)$ 上平坦的平衡点附近，带 $R_1$/$R_2$ 的同步与交替更新均指数收敛。

<!--en:cccd6a7a-->
- **零中心（$R_1, R_2$）对比 1-中心（WGAN-GP）**：WGAN-GP 即使在 $q = p$ 时也强制单位斜率 $\|\nabla_x D\| = 1$；此时 Dirac-GAN 永不到达原点：$\gamma \geq 2$ 时停驻在 $|\theta| = \gamma$，更小 $\gamma$ 时持续循环。

<!--en:8103b8de-->
- **为何 $R_1 + R_2$ 优于单用 $R_1$**：远离平衡点（$p = \delta_0, q = \delta_1$）时，二次评判器 $D_c(x) = -cx^2$ 在 $x = 0$ 处 $R_1 = 0$，允许 $c \to \infty$；加入 $R_2$ 则限制 $c^\star < 1/(8\gamma)$。

<!--en:d901e143-->
::: {.slide title="惩罚项对局部价值函数的影响"}

<!--en:fc6c1469-->
[二次展开与高斯平移]{.kicker}

<!--en:11c219c6-->
减去 $R_1 + R_2 = \gamma\int m\,\|\nabla_x D\|^2$ 会如何改变平衡点附近的散度？将 $\ell(t) \approx \ell(0) + \ell'(0)t - \frac{1}{2}|\ell''(0)|t^2$ 对 $D$ 展开至二阶可得：

<!--en:29ea9840-->
- **一维高斯平移（$p = \mathcal{N}(0, 1)$，$q = \mathcal{N}(\mu, 1)$，线性评判器 $D(x) = cx$）**：对小 $\mu$，在 logistic 损失（$\ell'(0) = \frac{1}{2}, |\ell''(0)| = \frac{1}{4}$）下最大化 $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$，会将最优斜率与局部价值同时缩小 $1 + 4\gamma$ 倍：
  $$c^\star = -\frac{\mu}{1 + 4\gamma}, \qquad V_\gamma(D^\star) - 2\ell(0) \approx \frac{\mu^2}{4 + 16\gamma}$$

<!--en:3ca8effe-->
::: {.slide title="惩罚项对局部价值函数的影响（检验）" layout="tall-output"}

<!--en:fc6c1469-2-->
[二次展开与高斯平移]{.kicker}

<!--en:b26d963c-->
在网格上精确求解带惩罚博弈（对 $D$ 做牛顿上升），并与局部值 $\mu^2/(4 + 16\gamma)$ 及大 $\gamma$ 近似 $\mu^2/(16\gamma)$ 对比：

<!--en:51723cc2-->
::: {.slide title="对偶 Sobolev 范数与空间低通滤波"}

<!--en:593d3556-->
[多尺度解释]{.kicker}

<!--en:97b8be21-->
- **在 JS 与对偶 Sobolev 范数之间插值**：记 $\mathcal{L}_m D = -\nabla \cdot (m\nabla D)$，局部价值从 $\gamma \to 0$ 时的 $2\,\mathrm{JS}(p, q)$ 过渡到 $\gamma \to \infty$ 时的 $\frac{\ell'(0)^2}{4\gamma}\|p - q\|_{\dot{H}^{-1}(m)}^2$。

<!--en:882511bf-->
- **空间低通滤波器**：对波数 $\omega$ 施加衰减因子 $(|\ell''(0)| + \gamma\omega^2)^{-1}$，截止长度尺度为 $2\sqrt{\gamma}$（$\gamma$ 具有**长度平方**量纲）。

<!--en:d7a3e679-->
::: {.slide title="实现可微的 R₁ + R₂ 惩罚"}

<!--en:ee7e92be-->
[高阶自动微分]{.kicker}

<!--en:068e79da-->
由于每个样本的评判器分数 $D(x_i)$ 仅依赖行 $x_i$（前提是不使用批量规范化），对总和 $\sum_i D(x_i)$ 关于输入小批量 $x$ 求导即可在一次反向传播中算完所有样本的输入梯度 $\nabla_{x_i} D(x_i)$：

<!--en:725e9360-->
**计算开销**：将输入梯度保留在自动微分图中以便优化器对 $\|\nabla_x D(x)\|^2$ 关于评判器参数求导，使每次带惩罚评判器更新大约消耗**两次反向传播**。

<!--en:d2f17ffe-->
::: {.slide title="R3GAN 评判器与生成器步函数" layout="tight"}

<!--en:d05abed0-->
[代码中的训练方案]{.kicker}

<!--en:192f1bc6-->
R3GAN（Huang 等，2024）将相对配对损失（`rpgan_loss_D`、`rpgan_loss_G`）与 $R_1 + R_2$ 结合。`critic_step` 按 `loss_D + gamma / 2 * (r1 + r2).mean()` 更新 `net_D`，并返回未缩放的 $R_1$ 与 $R_2$ 小批量均值以供记录：

<!--en:1faf0046-->
::: {.slide title="R3GAN 评判器与生成器步函数（续）" layout="tight"}

<!--en:d05abed0-2-->
[代码中的训练方案]{.kicker}

<!--en:1db90cfe-->
`generator_step` 针对当前评判器执行一步生成器损失更新：

<!--en:043c6037-->
::: {.slide title="模式覆盖基准：5×5 网格上的 25 个高斯"}

<!--en:5e7332f1-->
[实验设置]{.kicker}

<!--en:72c9740d-->
- **$5 \times 5$ 高斯网格（间距 $2.0, \sigma = 0.05$）**：3 层 ReLU MLP 生成器（$64 \to 256 \to 256 \to 2$）与 leaky-ReLU 评判器，以 Adam **$\beta_1 = 0, \beta_2 = 0.99$** 训练 $10{,}000$ 步。

<!--en:e5d93ca4-->
- **$2 \times 2$ 因子设计（每组 3 个随机种子）**：交叉组合目标（`NS` 与 `pairing`）及惩罚（$\gamma = 0$ 与 $\gamma = 1$），另设 $\gamma = 10$ 的过阻尼对照。

<!--en:5302c065-->
- **四项定量指标**：覆盖模式数（满分 $25$）、模式内比例（$3\sigma = 0.15$ 以内）、到最近中心的平均距离，以及评判器陡峭度 $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$。

<!--en:14467407-->
::: {.slide title="25 高斯结果：惩罚项驱动模式覆盖" layout="code"}

<!--en:c0b0d553-->
[定量对比]{.kicker}

<!--en:b3c4d662-->
在第 $10{,}000$ 步评估 $10{,}000$ 个样本，隔离各组件的作用：

<!--en:e89e817b-->
- **梯度惩罚（$\gamma = 1$ 的 $R_1 + R_2$）驱动模式覆盖**：无惩罚（$\gamma = 0$）时评判器梯度保持陡峭（$\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$），模式覆盖不稳定（$12\text{--}25$ 个模式）。取 $\gamma = 1$ 后评判器陡峭度下降三个数量级（$\sim 10^{-3}$），在 `NS` 与 `pairing` 下**每次运行均覆盖全部 $25$ 个模式**。

<!--en:9c10ac9f-->
::: {.slide title="可视化模式覆盖与过阻尼"}

<!--en:b71a2f41-->
[空间分布]{.kicker}

<!--en:68eac498-->
- **带惩罚对比无惩罚**：两组 $\gamma = 1$（`NS + R1 + R2` 与 `pairing + R1 + R2`）均填满全部 $25$ 个网格中心，而无惩罚运行遗漏模式或簇分布不均。

<!--en:1293cab6-->
- **为何相邻模式间出现细丝**：连续 ReLU 生成器将连通的高斯潜在空间 $\mathcal{N}(0, I_{64})$ 映射到连通曲面，在模式之间留下细桥。

<!--en:e165e485-->
- **过阻尼（$\gamma = 10$）**：过度压平评判器（$\mathbb{E}_q\|\nabla_x D\|^2 \sim 10^{-4}$）拖慢收敛，$10{,}000$ 步后仅有 $20\text{--}30\%$ 的样本落在模式 $3\sigma$ 范围内。

<!--en:7797546c-->
::: {.slide title="诊断陷阱：平稳损失什么也不能证明" layout="tall-output"}

<!--en:531426db-->
[监控隐患]{.kicker}

<!--en:e6a19a5a-->
在全部 $8$ 个检查点（每 $1{,}250$ 步）对比模式内样本比例与评判器损失，揭示了一个关键的监控隐患：

<!--en:e67e6383-->
**为何处于平衡值的评判器损失不能证明收敛**：在每次带惩罚运行中，从第 $1{,}250$ 步的首个检查点起，评判器损失就停在精确平衡值（`NS` 为 $2\log 2 \approx 1.39$，`pairing` 为 $\log 2 \approx 0.69$）——此时仅有 **$1\text{--}3\%$** 的生成样本落在模式上。由于 $R_1 + R_2$ 迫使 $D(x)$ 处处近乎平坦，处于平衡值的评判器损失只说明评判器受到了阻尼，绝不代表 $q$ 已匹配 $p$。

<!--en:2df0d67b-->
::: {.slide title="概念自测：极小极大动力学与梯度惩罚"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:5cfed2a1-->
自测对极小极大旋转动力学与零中心梯度惩罚的理解：

<!--en:c1fb0c56-->
1. **离散欧拉稳定阈值**：在采用 logistic 损失（$\ell'(0) = \frac{1}{2}$）的带惩罚 Dirac-GAN 上，欠阻尼区 $\gamma < 1$ 的连续雅可比特征值为 $\nu_{1,2} = -\frac{\gamma}{2} \pm i\sqrt{\ell'(0)^2 - \gamma^2/4}$。使同步离散欧拉步收敛（$|1 + h\nu_{1,2}| < 1$）的最大步长 $h$ 是多少？在 $\gamma = 0.3$ 处数值是多少？

<!--en:28d5853c-->
2. **带惩罚高斯平移**：对 logistic 损失下小偏移 $\mu = 0.2$ 的 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$，相比 $\gamma = 0$，$\gamma = 1$ 将最优线性评判器斜率 $c^\star$ 缩小了多少倍？

<!--en:557b98b6-->
**答案**：

<!--en:dc114740-->
1. 由 $\nu_1 \nu_2 = |\nu|^2 = \ell'(0)^2$ 与 $2\operatorname{Re}(\nu) = -\gamma$，得 $|1 + h\nu|^2 = 1 - h\gamma + h^2\ell'(0)^2 < 1$ $\iff$ $h < \frac{\gamma}{\ell'(0)^2} = \mathbf{4\gamma}$。在 $\gamma = 0.3$ 时，同步欧拉步在 **$h < 1.2$** 下收敛。

<!--en:17ba2658-->
2. 由 $c^\star = -\frac{\mu}{1 + 4\gamma}$，取 $\gamma = 1$ 会将评判器斜率与局部二次价值 $\frac{\mu^2}{4 + 16\gamma}$ 同时缩小 $1 + 4(1) = \mathbf{5\times}$。

<!--en:3923d6bc-->
::: {.slide title="概念自测：极小极大动力学与梯度惩罚（续）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:56978812-->
3. **Dirac-GAN 上的配对目标**：用相对配对损失 $\ell(D_\psi(0) - D_\psi(\theta))$ 替换单样本 logistic 损失，是否会改变无惩罚 Dirac-GAN 的向量场？

<!--en:23db34b8-->
**答案**：

<!--en:4a9026d1-->
3. **不会**。由于 $D_\psi(0) = 0$，配对目标 $\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$ 与单样本目标 $\ell(0) + \ell(-\psi\theta)$ 仅差常数 $\ell(0)$，产生完全相同的旋转向量场。

<!--en:4b595563-->
::: {.slide title="小结：动力学、梯度惩罚与 R3GAN"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:25042699-->
| 动力学状态 / 机制 | 数学形式 | 雅可比特征值 / 价值 | 训练行为与实践作用 |

<!--en:fb30d42d-->
| **无惩罚 Dirac-GAN 流** | $\dot{\theta} = \psi\ell'(-\psi\theta)$，$\dot{\psi} = -\theta\ell'(-\psi\theta)$ | $\nu_{1,2} = \pm i\,\ell'(0)$（线性中心） | $\frac{d}{dt}(\theta^2 + \psi^2) = 0$；沿等半径圆周盘旋 |

<!--en:d94ca99e-->
| **离散同步步** | $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$ | $1 \pm i\,h\,\ell'(0)$（$|\lambda| = \sqrt{1 + h^2\ell'(0)^2} > 1$） | 对任意步长 $h > 0$ 均向外螺旋发散 |

<!--en:96136fd7-->
| **离散交替步** | 评判器半步 $\to$ 生成器半步 | $\det = 1$；$h\ell'(0) \le 2$ 时位于单位圆上 | 保面积错切；在有界环带内盘旋 |

<!--en:3a4d613b-->
| **零中心惩罚（$R_1, R_2$）** | $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D(x)\|^2]$ | $\nu_{1,2} = -\frac{\gamma}{2} \pm \sqrt{\frac{\gamma^2}{4} - \ell'(0)^2}$（$\operatorname{Re} < 0$） | 对所有 $\gamma > 0$ 局部指数收敛 |

<!--en:ca520296-->
| **局部带惩罚价值** | $\frac{\ell'(0)^2}{4}\langle p - q, (|\ell''(0)|m + \gamma\mathcal{L}_m)^{-1}(p - q)\rangle$ | 将高斯平移缩小 $1 + 4\gamma$ 倍 | 在截止尺度 $2\sqrt{\gamma}$ 以下对 $p - q$ 低通滤波（$\dot{H}^{-1}(m)$） |

<!--en:d5b411bc-->
| **R3GAN 方案** | $\operatorname{softplus}(D(x') - D(x)) + \frac{\gamma}{2}(R_1 + R_2)$ | 搭配 Adam $\beta_1 = 0$ 且无 BatchNorm | 将评判器陡峭度降低 $1000\times$；覆盖全部 $25$ 个模式 |
