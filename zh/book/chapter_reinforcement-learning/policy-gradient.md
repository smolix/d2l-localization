<!--en:765ae55e-->
# 策略梯度

<!--en:18a2f980-->
在 :numref:`sec_imitation` 中，策略从专家处学习，对每个示教动作的对数概率以权重 1 执行一步梯度上升。在 :numref:`sec_optimal_control` 中，规划器对已知转移方程 $f(\mathbf{x}_t, \mathbf{u}_t)$ 求导以计算反向里卡蒂增益。现在假设既没有专家，也没有已知的可微环境模型——只有智能体自己的尝试以及每次尝试赢得的奖励。一个直观的猜测是保留克隆更新而只改变权重：按所属回合的回报加权，拉高智能体所采每个动作的对数概率，使来自高回报回合的动作变得更可能被选中。这个猜测有理论依据吗？当策略参数 $\theta$ 移动时，期望回报究竟如何变化？

<!--en:9ac3789b-->
Ronald Williams 在 1992 年回答了这个问题 :cite:`Williams.1992`。这一猜测更新的平均值恰好就是期望回报的梯度，因此该猜测本质上是随机梯度上升，他将这一算法命名为 REINFORCE。虽然回合的回报取决于智能体并不知道的环境转移概率，但该估计器只需采样回合以及策略自身的对数概率即可计算。将策略写作参数化函数 $\pi_\theta(a \mid s)$ 还打破了 :numref:`sec_qlearning` 中价值表的一项局限：在价值表上贪心决策需要在有限动作列表上取最大值，而参数化策略既可以输出连续力矩，也可以输出词表上的词元分布。将同一恒等式应用于语言模型的下一词元分布，便能仅凭赋予最终答案的单个奖励来训练推理模型。

<!--en:5fee8714-->
我们将从存在策略梯度的最小问题出发推导这一估计器，并在 :numref:`sec_mdp` 的验证器任务（其中每个梯度都可以精确计算）以及冰湖上运行它。它在平均意义下完全正确，但每次更新后都需要全新回合，且小批次下噪声很大。

<!--en:1e5b5377-->
## 参数化策略

<!--en:3d1e860b-->
梯度上升要求策略随其参数平滑变化。确定性策略是一个 argmax，它是分段常数的：参数的微小改动要么什么也不改变，要么直接跳变到另一个动作。而随机策略的概率可以随参数做任意微小的连续移动。

<!--en:a84cd6be-->
### Softmax 偏好

<!--en:ad4dd53f-->
:numref:`sec_imitation` 中的 `Policy.tabular` 为每个状态–动作对保存一个称为*偏好*（preference）的参数 $\theta_{s,a}$。对动作维度施加 softmax，即可将状态 $s$ 处的偏好转化为概率：

<!--en:62e0dc01-->
这正是以状态索引为输入的 :numref:`sec_softmax` 中的 softmax 回归，也是行为克隆所拟合的同一个策略。全零表格对应均匀策略。与 $Q(s,a)$ 不同，偏好不是对回报的估计；给某个状态下的所有偏好加上同一个常数，策略完全不变。

<!--en:32c59112-->
### 计分函数

<!--en:a2491da0-->
softmax 很容易求导。由于 $\log \pi_\theta(a \mid s) = \theta_{s,a} - \log \sum_{a''} e^{\theta_{s,a''}}$，它对同一状态下任意动作 $a'$ 的偏好 $\theta_{s,a'}$ 的导数为

<!--en:ba65204a-->
而对其他所有状态处偏好的导数均为零。向量 $\nabla_\theta\log\pi_\theta(a\mid s)$ 称为*计分函数*（score function）。用通俗的话说，提高 $a$ 的对数概率意味着抬高它自身的偏好，同时按当前概率成比例地压低状态 $s$ 处所有动作的偏好。记 $e_a$ 为动作 $a$ 的指示向量，则计分函数在状态 $s$ 处的这一行就是 $e_a - \pi_\theta(\cdot \mid s)$。其各分量之和为零，因此计分函数沿着“给 $s$ 处所有偏好加同一常数”这一不改变策略的方向没有分量。我们在随机偏好表上用 `Policy.log_prob` 的自动微分来核对这一公式：

<!--en:868aa8cb-->
JAX 对函数求导，而非对模块原地求导，因此检验代码像 `policy_step` 一样，将策略网络传回 `log_prob` 并对其求 `nnx.grad`。

<!--en:dd27cf6c-->
库函数 `log_prob` 在状态 6、动作 2 处的梯度与 :eqref:`eq_softmax_score` 吻合，且表中其余每一行均为零。

<!--en:d6236e11-->
## 策略梯度

<!--en:dcef83f6-->
期望回报的梯度是什么？它能否仅凭智能体自己采样的回合来估计？单状态情形下的答案最为清晰，而且其形式在推广到完整轨迹时保持不变。

<!--en:c392d439-->
### 最小情形

<!--en:74e9b017-->
考虑单个状态、两个动作，偏好分别为 $\theta_1$ 和 $\theta_2$。动作 1 获得奖励 $1$，动作 2 获得奖励 $0$。记 $p = \pi_\theta(1)$。期望奖励为 $J(\theta) = p$，由 :eqref:`eq_softmax_score` 可知其对 $\theta_1$ 的导数为 $p(1 - p)$。假设我们无法直接计算 $p$，只能亲自尝试动作。导数仍然可以写成对策略自身动作的期望：将每一项同乘再同除以 $\pi_\theta(a)$，得到

<!--en:e1f13b10-->
因此，单个采样动作的奖励乘以其计分函数，就是该导数的一个估计。以概率 $p$ 抽到动作 1，其奖励为 $1$、计分函数为 $1 - p$；以概率 $1 - p$ 抽到动作 2，奖励为零，估计也为零。该估计的均值是 $p(1 - p)$，恰好等于导数本身；二阶矩是 $p(1-p)^2$，因此标准差为 $(1-p)\sqrt{p(1-p)}$，它是均值的

<!--en:778347fc-->
倍。当能拿奖的动作十分罕见时，该估计在平均意义下无偏，但在几乎每一次单次抽样中都毫无用处：绝大多数时候是零，偶尔又比真值大约 $1/p$ 倍。将 $n$ 次独立抽样取平均会把该比值除以 $\sqrt n$。

<!--en:0522dfdd-->
冰湖在学习之初具有完全相同的结构。均匀策略在平静冰面和湿滑冰面上到达终点的概率都在 $1.4\%$ 左右（:numref:`sec_valueiter`），因为均匀随机指令对应的移动也是均匀随机的；未能到达终点的回合颗粒无收。当 $p = 0.014$ 时，上述比值为 $8.4$，且一个包含 16 个回合的批次中连一次成功都没有的概率高达 $(1 - 0.014)^{16} \approx 0.80$——五批里有四批给出的估计都是零。本节其余部分将把上述推导中的两个动作替换为完整轨迹。

<!--en:1fe0f284-->
### 轨迹上的优化问题

<!--en:3dbf5358-->
在冰湖上，一个回合是一条在首个终止状态 $s_T$ 结束的轨迹 $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots, s_T)$，其长度 $T$ 是随机的。智能体选择每一步动作，环境选择每一个下一状态，因此一条轨迹的概率是策略因子、转移核因子以及 :numref:`sec_mdp` 中初始分布 $\mu_0$ 的连乘积：

<!--en:ace8c561-->
其中只有策略因子依赖 $\theta$。优化目标是这些轨迹上的期望回报，其中 $R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t$：

<!--en:e285f867-->
冰湖有固定的起点状态，因此按 :numref:`sec_valueiter` 的记号有 $J(\theta) = V^{\pi_\theta}(s_0)$。在验证器任务上，$\mu_0$ 则是 4 个提示词上的均匀分布。

<!--en:32c1454d-->
### 对数导数技巧

<!--en:ae8d4541-->
最小情形中的步骤原封不动地适用。一条固定轨迹的回报 $R(\tau)$ 不依赖 $\theta$，只有它的概率如此。将梯度移入求和号内，再同乘并同除以 $P(\tau;\theta)$，即得

<!--en:5647e274-->
也就是

<!--en:8b503aba-->
恒等式 $\nabla \log P = \nabla P / P$ 称为*对数导数技巧*（log-derivative trick）。它把梯度重新变回当前策略所生成轨迹上的期望，而这些轨迹是我们可以直接采样的。尽管回合可以持续任意多步、对轨迹的求和是无穷级数，将梯度移入求和号内依然合法：在 softmax 策略下，每个状态都有正概率在几步之内到达终止状态，因此超长回合出现的概率呈指数衰减，且每一步贡献的计分函数长度有界。

<!--en:168894b0-->
### 转移概率的消去

<!--en:aaab4077-->
梯度中仍然出现 $\log P(\tau;\theta)$，而 $P(\tau;\theta)$ 包含智能体未知的转移核。但连乘积 :eqref:`eq_traj_prob` 取对数后化为求和，求导之后只有策略项得以留存：

<!--en:44af7ec5-->
:numref:`fig_rl_trajectory_chain` 展示了这条因子链。初始分布与转移核都不依赖 $\theta$，因此它们对数的梯度为零。转移核仍然决定了我们会采样到哪些轨迹，但估计器从未对它求值。这正是该方法成为*无模型*（model-free）方法的原因，也点明了推导所需的假设：环境动力学不能依赖策略参数（练习 :exref:`ex_policy-gradient-parameter-dependent-dynamics` 将放宽这一假设）。

<!--en:4a3306a9-->
![表示为因子链的轨迹概率 $P(\tau;\theta) = \mu_0(s_0)\prod_t \pi_\theta(a_t \mid s_t)\,P(s_{t+1} \mid s_t, a_t)$。只有策略因子（蓝色，链上方）依赖 $\theta$；初始分布与转移核（灰色，链下方）则不依赖它，因此其对数的梯度为零，轨迹的计分函数就是各步策略计分函数之和，无需知道 $P$ 即可计算。](../img/mdl-rl-trajectory-chain.svg)

<!--en:a0ec3c86-->
### REINFORCE 估计器

<!--en:3095db29-->
将计分函数之和代入 :eqref:`eq_pg_gradient`，并用当前策略采样的 $n$ 条轨迹 $\tau_1, \ldots, \tau_n$ 上的平均替代期望，得到

<!--en:707b56f1-->
每条轨迹都会按自身回报的比例，拉高它所采取的每一个动作的对数概率。这正是开篇的猜测，且每一项的期望都是 $\nabla_\theta J(\theta)$，因此 $\hat u$ 是梯度的无偏估计。REINFORCE 算法 :cite:`Williams.1992` 以步长 $\eta$ 执行上升步 $\theta \leftarrow \theta + \eta\, \hat u$，再从更新后的策略采样新批次。在冰湖上所有回报均非负，因此每个被采样的动作都会被拉高；未被采样的动作则通过计分函数中的 $-\pi_\theta(\cdot\mid s)$ 项失去概率，而回报为零的回合不产生任何改动。

<!--en:25cd73a9-->
:numref:`fig_rl_score_ascent` 用一个单步连续动作问题画出了一步更新的直观图像（四动作的 softmax 无法画成连续曲线）。策略为高斯分布 $\mathcal{N}(a; \mu, 1)$，其关于均值的计分函数为 $a - \mu$。一个回合就是单个动作 $a$，其回报 $R(a)$ 即该动作的奖励，更新步写作 $\mu \leftarrow \mu + \eta\, \frac{1}{n}\sum_i R(a_i)(a_i - \mu)$：均值被拉向回报最高的采样动作。12 个样本将均值推至 $0.32$，而精确梯度给出的位置是 $0.52$。

<!--en:0668dbbe-->
![单步问题上的一步 REINFORCE 更新。策略为 $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$（$\mu = 0$），奖励为 $R(a) = 0.4 + 2e^{-(a-2)^2/2}$，因此期望奖励 $J = 0.92$，精确梯度 $\mathrm{d}J/\mathrm{d}\mu = 0.52$。（a）12 个采样动作各自按其奖励加权拉高自身的对数概率；所有奖励均为正，因此所有箭头都向上。（b）取 $\eta = 1$ 的更新步 $\mu \leftarrow \mu + \eta\,\frac{1}{12}\sum_i R(a_i)(a_i - \mu)$ 将均值从 $0$ 移至 $0.32$，朝向更高奖励的动作；精确梯度本会将其移至 $0.52$。](../img/mdl-rl-score-ascent.svg)

<!--en:7130dbbc-->
## 在贯穿示例上运行 REINFORCE

<!--en:27b4451a-->
验证器任务每个回合只有一步且没有状态转移，因此每个量都能精确计算；冰湖的回合包含多步，且更新过程从不读取转移核。

<!--en:b5194d2b-->
### 验证器任务

<!--en:42eabb80-->
:numref:`sec_mdp` 的验证器任务包含 4 个算术提示词 $x$ 与它们共享的 9 个候选回复 $y$。策略是一张每个提示词占一行的偏好表 $\theta$，$\pi_\theta(y \mid x)$ 是第 $x$ 行的 softmax，验证器对正确答案给奖励 $r(x, y) = 1$、其余给 $0$。一条轨迹只是针对一个提示词的单条回复，概率为 $\mu_0(x)\,\pi_\theta(y \mid x)$，完全没有转移核。$\theta$ 的第 $x$ 行仅影响提示词 $x$ 的期望得分 $J_x(\theta) = \sum_y \pi_\theta(y \mid x)\, r(x, y)$，将 :eqref:`eq_softmax_score` 中的状态换作提示词，其精确梯度就是 9 项之和：

<!--en:47445218-->
REINFORCE 用 $K$ 条采样回复的平均替代这一求和。`verifier_step` 为每个提示词采样 $K$ 条回复，用函数 `weighting` 把它们的奖励转为权重，再沿 $K$ 个计分函数的加权平均乘以 `lr` $= \eta$ 移动 $\theta$ 的对应行。传入 `weighting = lambda r: r` 时权重即奖励，这一步正是 :eqref:`eq_reinforce`；:numref:`sec_baselines` 将传入其他加权方式。判定器由参数 `reward` 传入，因此同一更新函数也可针对不同验证器进行训练。

<!--en:4237cb5f-->
精确匹配验证器只奖励正确回复 $y^*$，因此提示词 $x$ 的估计值为 $\frac{c}{K}\big(e_{y^*} - \pi_\theta(\cdot \mid x)\big)$，其中 $c$ 是 $K$ 条采样中正确回复的条数。计数 $c$ 服从成功概率为 $p = \pi_\theta(y^* \mid x)$ 的二项分布，因此估计值的均值为 $p\,(e_{y^*} - \pi_\theta(\cdot\mid x))$（即精确梯度），相对标准差为 $\sqrt{(1-p)/(Kp)}$——正是最小情形的比值除以 $\sqrt K$。在参考偏好表上，两个可答提示词的 $p \approx 1/8$，因此一组 $K = 16$ 的采样误差应约为梯度长度的 $0.66$ 倍。

<!--en:22a2b4d7-->
下一个代码单元验证这一预测：它在参考表上抽取 10,000 个估计值（取 `lr=1.0` 时更新后的表减去 $\theta$ 即为估计值），并用 $\eta = 2$ 执行一步更新：

<!--en:80aadcfb-->
单个估计值的误差果然是梯度长度的 $0.66$ 倍，与预测一致。$M$ 个估计值之均值的误差随 $M$ 增大持续下降，平均按 $0.66/\sqrt M$ 衰减且没有下限平台：该估计器是无偏的。由于每个估计值本质上只是每个可答提示词的一个二项计数，单次平均的误差可能远低于该速率，也可能高出约两倍。在每个可答提示词上，约有 $12\%$ 的采样组不含任何正确回复（$(7/8)^{16} \approx 0.12$），从而贡献为零。在 `8*8` 和 `9*9` 上，没有任何候选回复能通过验证器，每个组都颗粒无收：对于无一回复能解出的提示词，再怎么采样也得不到梯度。取 $\eta = 2$ 的一步精确更新将成功率从 $0.062$ 提高到 $0.077$，而采样更新的中位数表现几乎同样好。在此任务上，采样更新绝不会降低成功率，因为唯一带正权重的计分函数属于正确回复。

<!--en:453924d2-->
### 冰湖

<!--en:4e0afc88-->
在冰湖上，一个回合包含多步，转移核也随之介入。这里我们使用平静冰湖（每条指令都按预期移动），而非前几节的湿滑冰面。原因在于单个回合能传递多少关于某个动作的信息。在均匀初始策略下，两张地图产生相同的随机游走，成功率都约为 $1.4\%$。但在湿滑冰面上，指令以各 $1/3$ 的概率朝指令方向或两个垂直方向移动，它唯一能控制的只是不往反方向走。在均匀起点处，这使湿滑冰面上的精确梯度长度只有平静冰面的三分之一，而单回合估计的噪声却大致相同，因此要达到同等精度，批次大小必须扩大为 9 倍（练习 :exref:`ex_policy-gradient-theorem-table` 推导了这一因子）。

<!--en:f8eaf0dd-->
随着策略不断改进，这一差距进一步拉大：湿滑冰面上的成功回合动辄持续数十步而非 6 步，因此每次成功要由多得多的动作分摊，且还要乘以折扣 $\gamma^{T-1}$。REINFORCE 在湿滑冰面上依然能学，只是学得很慢（练习 :exref:`ex_policy-gradient-softmax-plateaus`）。

<!--en:f45789b7-->
我们在该地图上移除了 Gymnasium 默认的 100 步上限。目标 :eqref:`eq_pg_objective` 定义在完整回合之上，被截断回合的奖励之和并不是它的真实回报（:numref:`sec_mdp`）。softmax 策略给每个动作赋予正概率，因此在此地图上每个回合都以概率 1 终止，10,000 步的上限只是远高于实际回合长度的安全阀：

<!--en:acee10d6-->
`Batch` 用扁平数组存储若干回合的转移，并记录每个回合最后一步之后的索引位置。`episode_returns` 计算每个回合的 $R(\tau)$，`per_step` 将每个回合的标量值复制到该回合的所有步上，从而把回报变成各步动作的权重。该容器还记录下一状态以及标志位 `term`——它仅标记*终止*（terminated），绝不标记*截断*（truncated）：按 :numref:`sec_mdp` 的规则，被时间上限截断的回合并未到达终止状态。这里的冰湖回合都会真正终止，因此该标志只在回合被截断时才起作用。

<!--en:5ac47bc4-->
`rollout` 负责填充批次。它用任意符合 `policy(obs, rng) -> action` 接口（即 :numref:`sec_valueiter` 中 `evaluate` 的动作协议）的策略运行完整回合，并追加每一步的状态、动作、奖励、下一状态与终止标志。智能体的全部随机性都来自 NumPy 生成器 `rng`，因此固定种子即可复现每一条采样回合。

<!--en:90526c54-->
训练循环复用 :numref:`sec_imitation` 中的 `policy_step`，在一个批次的 $N$ 步上对 $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ 执行一步优化器更新。行为克隆传入 $w_t = 1$，而 REINFORCE 传入第 $t$ 步所属回合的回报。在内部，`policy_step` 最小化该和式的相反数——一种*替代损失*（surrogate loss），它的数值本身并不能衡量策略表现的好坏，真正有意义的只有它在当前 $\theta$ 处的梯度（即策略梯度估计）。

<!--en:7d7ef581-->
代码与 :eqref:`eq_reinforce` 有两处细微差别。其一，`policy_step` 除以总步数 $N$ 而非回合数 $n$，相当于把估计值除以了该批次的平均回合长度（一个随批次波动的因子）。其二，优化器是 `Policy.tabular` 默认学习率为 $0.1$ 的 Adam，而非朴素梯度上升 $\theta \leftarrow \theta + \eta\hat u$。只要某个动作的概率很小，朴素上升就会举步维艰，因为按 :eqref:`eq_softmax_score`，其偏好的梯度带有该概率作为因子；而 Adam 大致按学习率移动每个坐标（练习 :exref:`ex_policy-gradient-softmax-plateaus` 对两者做了对比）。训练循环每轮收集新批次、用各自回合的回报为每步加权、执行一步更新，并返回该批次的平均回报与总步数：

<!--en:41092905-->
我们从均匀策略出发，用 12 个不同随机种子训练 12 个智能体，并将每个训练批次的平均回报（$J(\theta)$ 的估计）与 6 步最短路径的上限 $\gamma^5 \approx 0.774$ 绘于一图：

<!--en:10013f4a-->
图中绘制了 12 次运行的中位数，阴影带覆盖从最慢到最快的区间。中位数起初平贴于零，正如最小情形所预言：大多数早期批次没有一次成功，给出的梯度估计为零。一旦某个批次撞上终点，其动作的概率就会上升，成功变得越来越频繁，平均回报迅速攀升。所有运行在几十次更新内都逼近了虚线上限，并停在其略下方，因为策略仍保持一定随机性，偶尔会偏离最短路径。下一个代码单元展示第一个智能体学到的策略，标出每个格子概率最大的动作及其概率：

<!--en:d00085a8-->
该策略集中到了三条通往终点的最短路径之一，具体选哪一条取决于最先侥幸成功的回合。冰洞和终点保持均匀分布，因为智能体从不在那里采取动作。所选路径之外的格子大多保留着早期成功回合偶然经过时留下的偏好；只有当后续回合误入它们时才会更新，而随着主路径定型，这种情况越来越罕见；在两次访问之间，Adam 的动量会把上一次更新再向前推进几十步，此后这些格子便基本定格。整个训练循环从未对转移核求值：`rollout` 只是记下仿真器采样出的下一状态，更新过程只读取状态、动作与回报。这正是 :numref:`subsec_pg-cancellation` 中转移核消去发挥作用的现场写照——无转移核的验证器任务无法展现这一点。

<!--en:33fb9e4b-->
## 策略梯度定理

<!--en:c978f12f-->
REINFORCE 用整条轨迹的回报来加权每一个动作的计分函数，包括在该动作采取之前就已经获得的奖励。一个动作不可能影响已经收到的奖励，因此那些过去奖励在平均意义下不应产生任何贡献。策略梯度定理 :cite:`Sutton.McAllester.Singh.ea.2000` 将这一点精确化，并把梯度重写为对策略所访问状态的平均，而非对整条轨迹的平均。为表述该定理，令马尔可夫链在回合结束后停留在终止状态且奖励为零，从而对所有 $t$ 都有定义良好的 $s_t$。记 $d^{\pi_\theta}_t(s) = \Pr(s_t = s)$ 为策略 $\pi_\theta$ 下状态 $s_t$ 的分布，并定义其时间折扣平均为*折扣状态占用分布*（discounted state-occupancy distribution）：

<!--en:22311afe-->
因子 $1-\gamma$ 使权重 $\gamma^t$ 之和为 1，因此 $d^{\pi_\theta}_\gamma$ 是状态空间上的概率分布。

<!--en:fa871d2e-->
### 定理表述与证明

<!--en:25143585-->
**命题（策略梯度定理）**。 *对于目标函数 $J(\theta) = \mathbb{E}_{s_0 \sim \mu_0} [V^{\pi_\theta}(s_0)]$，有*

<!--en:8d37cafc-->
**证明**。 由 :eqref:`eq_pg_gradient` 与转移核消去，有 $\nabla_\theta J = \mathbb{E}\big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, R(\tau)\big]$。在每个时刻 $t$，将回报拆分为 $t$ 之前的奖励和从 $t$ 起的奖励。一旦智能体身处 $s_t$，$t$ 之前的奖励便已固定，而 $a_t$ 尚未抽取；且给定 $s_t$ 时 $a_t$ 的计分函数均值为零：$\sum_a \pi_\theta(a \mid s)\nabla_\theta \log\pi_\theta(a\mid s) = \sum_a \nabla_\theta \pi_\theta(a\mid s) = \nabla_\theta 1 = 0$。因此早期奖励的期望贡献为零。对于从 $t$ 起的奖励，在 $(s_t, a_t)$ 条件下取期望：由马尔可夫性质，它们的期望折扣和为 $\gamma^t Q^{\pi_\theta}(s_t, a_t)$，这就得到了第一种形式。为得第二种形式，将对 $t$ 的求和按访问到的状态分组：对任意函数 $f$，$\mathbb{E}\big[\sum_t \gamma^t f(s_t, a_t)\big] = \sum_s \sum_t \gamma^t d^{\pi_\theta}_t(s)\ \mathbb{E}_{a \sim \pi_\theta(\cdot\mid s)} f(s, a)$，再代入 $d^{\pi_\theta}_\gamma$ 的定义即可。在终止状态下 $Q^{\pi_\theta} = 0$，因此回合结束后的步数不产生任何贡献。$\blacksquare$

<!--en:a089e776-->
### 推论

<!--en:ab46ed47-->
该定理有三条推论。其一，时刻 $t$ 的计分函数只需要从 $t$ 起的奖励，因为证明已经把更早的奖励作为零均值噪声剔除，去掉它们的估计器具有相同的均值且通常方差更小。其二，梯度是策略所访问状态上的平均，按访问频率和访问早晚加权，因此策略极少到达的状态几乎得不到梯度，从未访问过该状态的批次对其对应行给出的估计严格为零；这正是上文所选路径之外的格子几乎不变的原因。其三，许多实际实现会从第一种形式中丢掉因子 $\gamma^t$，这相当于把 $d^{\pi_\theta}_\gamma$ 换成了无折扣的状态访问分布，改变了后期访问状态的相对权重，一般而言得到的更新不再是任何目标函数的梯度 :cite:`Nota.Thomas.2020`。练习 :exref:`ex_policy-gradient-discount-that-implementations-drop` 将深入考察这一差异。

<!--en:7ccd180d-->
## 代价与局限

<!--en:b0b86ca3-->
### 同轨策略的数据要求

<!--en:ab017358-->
估计器 :eqref:`eq_reinforce` 对从*当前*策略抽取的轨迹求平均。执行一次更新后参数已经改变，此前收集的轨迹不再服从 $P(\tau;\theta)$。具有这一要求的方法称为*同轨策略*（on-policy）方法，它们每次更新都要重新收集一批数据。相比之下，Q 学习是*异轨策略*（off-policy）的：它的更新可以从任意行为策略生成的转移中学习贪心策略（:numref:`sec_qlearning`）。我们来统计 REINFORCE 消耗的环境步数：

<!--en:c49c7657-->
批次均值首次达到 $0.7$（约上限的 $90\%$）需要 25 到 50 次更新，即 3,000 到 7,000 个环境步。完整的 256 次更新消耗约 27,000 步，因为即使策略早已不再提升，每次更新仍在不断采集新批次。在同一张地图上，步长 $\alpha = 0.9$ 的查表 Q 学习在几乎每次运行中都能找到直达终点的贪心表，而整个运行仅需约 3,500 步（:numref:`sec_qlearning`）。把同一批次复用多次更新看似是最直接的补救办法，但若不做修正则是站不住脚的（练习 :exref:`ex_policy-gradient-breaking-policy-rule-purpose`）。

<!--en:f19bfe1b-->
### 无偏性与方差

<!--en:47ab1d45-->
与验证器任务一样，由于冰湖模型已知，我们也可以将估计值与精确梯度核对。在 :numref:`sec_valueiter` 中，策略的价值满足线性方程组 $V^\pi = r_\pi + \gamma P_\pi V^\pi$，其中 $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$，$r_\pi(s) = \sum_a \pi(a \mid s)\, r(s, a)$。因此目标函数为

<!--en:996939ee-->
$P_{\pi_\theta}$ 与 $r_{\pi_\theta}$ 的每个元素都是 $\theta$ 的平滑函数，因此穿过线性方程求解器做自动微分即可得到精确的 $\nabla_\theta J$。在 `TabularMDP.from_gym` 中，冰洞和终点都是零奖励吸收态，因此求解过程已自动处理了终止条件。我们将随机种子 3 在第 16 次更新后的策略冻结为探针策略 `probe`——此时曲线已经开始爬升：

<!--en:4c00875a-->
`policy_objective` 按 :eqref:`eq_pg_exact_objective` 从偏好表、转移核 `P[s, a, s']` 与奖励 `r[s, a]` 计算 $J(\theta)$，再由框架的 `grad` 穿过线性求解器求导。我们计算探针策略处的 $J$ 及其精确梯度：

<!--en:05409cb8-->
探针策略恰好位于均匀策略与上限之间的半途。现在固定 $\theta$，多次抽取估计值。`tabular_score` 按 :eqref:`eq_softmax_score` 将批次中的加权计分向量 $w_t\,(e_{a_t} - \pi_\theta(\cdot \mid s_t))$ 分别累加到各自状态对应的行中。`reinforce_estimate` 借此像 `verifier_step` 一样计算 :eqref:`eq_reinforce` 的一次抽样：每步按所属回合的回报加权，总和除以 $n$。对每个批次大小 $n$，我们抽取 50 个估计值，并打印三个相对于 $\|\nabla_\theta J\|$ 的比值：单次抽样的均方根误差、50 次抽样均值的误差，以及无偏估计器在该均值上应留下的理论误差（第一个数除以 $\sqrt{50}$）：

<!--en:df10ab1e-->
在 $n = 4$ 时，单次抽样的误差超过所估计梯度长度的三倍，而且部分抽样甚至为零（因为批次中没有回合到达终点）。每当 $n$ 扩大 4 倍，误差减半，这正是最小情形中的 $1/\sqrt n$ 规律。在每个 $n$ 下，50 次抽样均值的误差都与无偏估计器的预期吻合，因此该检验未发现偏差；练习 :exref:`ex_policy-gradient-testing-unbiasedness` 会将抽样数扩大得多，足以暴露任何微小偏差。

<!--en:f82d046d-->
### 平台期与收敛性

<!--en:6430a96e-->
目标函数关于 $\theta$ 并非凹函数。即便在最小情形下，$J = p$ 也是 $\theta_1 - \theta_2$ 的逻辑斯蒂函数，两端均趋于平坦。对非凹函数做梯度上升通常可能停在糟糕的驻点。但对于查表 softmax 策略却不会：只要初始分布赋予每个状态正概率，就不存在次优驻点，步长足够小的精确梯度上升总能收敛到最优策略 :cite:`Agarwal.Kakade.Lee.ea.2021,Mei.Xiao.Szepesvari.ea.2020`。不过收敛仍可能十分缓慢：当某状态下更优动作的当前概率很小时，其偏好的梯度带有该概率作为因子，梯度上升便会在平台期上龟速爬行，且存在使精确 softmax 梯度上升需要关于状态数呈指数级步数的 MDP :cite:`Li.Wei.Chi.ea.2021`。

<!--en:ad72a7f9-->
固定步长的采样更新还带来第二种风险。少数碰巧走运的批次就可能让策略在某个状态上对一个较差动作变得近乎确定性，此后能够扭转该选择的梯度变得微乎其微，训练过程便会长期锁死在错误选择上 :cite:`Mei.Dai.Xiao.ea.2021`。在平静冰湖上，12 次运行最终都落在了上限下方几个百分点以内；但在湿滑冰面上，同样的做法在不同种子间会停在不同的水平上，有些远低于最优值，练习 :exref:`ex_policy-gradient-softmax-plateaus` 将查明原因。

<!--en:d8e2142c-->
至此，我们已经能够仅凭策略自身采样的回合与回报来改进策略，既不需要模型，也不需要专家或价值表；在验证器任务上，同样的更新已经具备语言模型后训练的形态：一条回复即一条轨迹，奖励在结尾给出。该估计器在平均意义下准确无误，但在探针策略处，每批 4 个回合的单次抽样误差就超过梯度长度的三倍，且每个失败回合毫无贡献。:numref:`sec_baselines` 将探讨：在不改变均值的前提下，究竟能消除多少噪声。

<!--en:30ac03ff-->
## 小结

<!--en:9ebc28cf-->
策略梯度方法通过对期望回报 $J(\theta)$ 执行梯度上升直接改进参数化策略 $\pi_\theta$。对数导数技巧把 $\nabla_\theta J$ 写成策略自身轨迹上“回报乘以轨迹计分函数”的期望，而转移核从计分函数中自动消去，从而无需模型即可仅凭采样回合估计梯度。REINFORCE 用所属回合的回报加权每个动作的计分函数，相当于将行为克隆更新中的单位权重替换为回报。在验证器任务和平静冰湖上，该估计器在平均意义下与精确梯度一致，但在冰湖上小批次的误差仍高达梯度长度的数倍，且仅按 $1/\sqrt n$ 衰减。策略梯度定理表明，动作之前收到的奖励只贡献噪声；此外，每次更新都必须从当前策略采集全新批次。

<!--en:2294243a-->
## 练习

<!--en:87bbf6a5-->
1. **依赖参数的动力学**。:numref:`subsec_pg-cancellation` 的推导假设转移概率不依赖 $\theta$。当用户看到某件商品越频繁、点击率越低时，推荐系统就会违背这一假设。
    1. 设动力学为 $P_\theta(s_{t+1} \mid s_t, a_t)$。重复对 $\nabla_\theta \log P(\tau; \theta)$ 的推导，并指出不再为零的那一项。智能体需要知道什么才能计算它？
    1. 在一个单步模型中，推荐系统以概率 $\pi_\theta(1) = \sigma(\theta)$ 展示商品 1，否则展示商品 0，其中 $\sigma$ 为逻辑斯蒂函数。展示商品 1 时的点击概率为 $1 - \sigma(\theta)$，商品 0 从不被点击，一次点击获得奖励 $1$。计算 $J(\theta)$ 与 $\mathrm{d}J/\mathrm{d}\theta$，并将该导数与丢弃上述项的 REINFORCE 估计器 :eqref:`eq_reinforce` 的期望进行对比。在这两种情况下，朴素梯度上升分别收敛到何处？
   :exlabel:`ex_policy-gradient-parameter-dependent-dynamics`

<!--en:a1353787-->
1. [code] **稀疏奖励**。正文中的最小情形只有一个状态、两个动作，动作 1 奖励 $1$、动作 2 奖励 $0$，且 $p = \pi_\theta(1)$；单样本估计的标准差是均值的 $\sqrt{(1-p)/p}$ 倍。在冰湖上，与之对应的量是均匀策略单回合到达终点的概率 $p_0 \approx 0.014$，它由 :numref:`subsec_vi_slippery_ice` 在 $\gamma = 1$ 下通过策略评估算得。
    1. 不含成功的批次给出零估计，`policy_step` 随之保持全零表格不变，因此在首次成功之前策略始终为均匀分布。直到（并包含）首次非零估计为止的更新次数服从什么分布？每批 16 个回合时其均值是多少？记录 12 次训练运行各自对应的该次数，并与理论预测以及训练曲线起初的平坦段对比。
    1. 证明 $n$ 个独立单样本估计之均值的标准差是均值的 $\sqrt{(1-p)/(np)}$ 倍。在 $p = p_0$ 处，每批需要多少个回合才能使标准差等于均值？随着训练提高成功概率，这一答案如何变化？
   :exlabel:`ex_policy-gradient-sparse-rewards`

<!--en:294f3897-->
1. [code] **表格中的策略梯度定理**。● 对于查表 softmax 策略，记 $\rho_\gamma(s) = \sum_{t \geq 0} \gamma^t d^{\pi_\theta}_t(s)$ 为状态 $s$ 的折扣访问次数，于是 :eqref:`eq_pg_theorem` 中有 $d^{\pi_\theta}_\gamma = (1 - \gamma)\rho_\gamma$。
    1. 结合 :eqref:`eq_pg_theorem` 的占用分布形式与 :eqref:`eq_softmax_score`，证明
       $$\frac{\partial J}{\partial \theta_{s,a'}} = \rho_\gamma(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big).$$
    1. 由 :numref:`sec_valueiter` 的练习 :exref:`ex_value-iter-linear-system`b 可知，$\rho_\gamma^\top$ 是 $(I - \gamma P_{\pi_\theta})^{-1}$ 中对应 $s_0$ 的那一行。利用 `mdp.P` 和 `mdp.r` 解线性方程组，算出 `probe` 参数处的 $\rho_\gamma$、$V^{\pi_\theta}$ 与 $Q^{\pi_\theta}$，拼装上述公式并与 `g_exact` 对比。
    1. 在湿滑冰面上，指令 $a$ 以各 $1/3$ 的概率使智能体朝方向 $a$ 或任一垂直方向移动。证明在均匀策略下两张地图诱导出相同的马尔可夫链，因而具有相同的 $\rho_\gamma$ 与 $V$，且湿滑冰面的 $Q(s, a)$ 满足 $Q_\textrm{slip}(s,a) - V(s) = -\tfrac{1}{3}\big(Q_\textrm{calm}(s, \bar a) - V(s)\big)$，其中 $\bar a$ 是与 $a$ 相反的指令。由此推出 $\theta = 0$ 处湿滑冰面的精确梯度长度仅为平静冰面的三分之一，并在两张转移表上用 `policy_objective` 验证。
   :exlabel:`ex_policy-gradient-theorem-table`

<!--en:695b3000-->
1. [code] **复用同一批次**。● 修改 `train_reinforce_tabular`，在不做任何修正的情况下对每个批次连续调用 `policy_step` $k$ 次，取 $k \in \{1, 2, 5, 20\}$。记收集该批次时的参数为 $\theta_\textrm{old}$。
    1. 在平静冰湖上，记录批次平均回报，以及第 $k$ 步之后整个批次上比值 $\pi_\theta(a_t \mid s_t) / \pi_{\theta_\textrm{old}}(a_t \mid s_t)$ 的均值与最大值（用 `log_prob_np` 评估两个策略）。每个 $k$ 需要多少个环境步才能使批次平均回报达到 $0.7$？比值会增长到多大？
    1. 随着 $k$ 增大，这些步子逼近固定批次上替代目标 $\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ 的最大值点，其中 $w_t$ 是第 $t$ 步所属回合的回报。求该最大化查表策略的闭式解，并用它解释第 a 小题的结果。
    1. 在湿滑地图（`is_slippery=True`）上，用根据湿滑转移表按 :eqref:`eq_pg_exact_objective` 算出的最终 $J(\theta)$ 对比 $k = 1$ 与 $k = 20$（每次运行只需数秒）。用第 b 小题的闭式解解释其与平静冰湖的差异。
   :exlabel:`ex_policy-gradient-breaking-policy-rule-purpose`

<!--en:1c0a1669-->
1. [code] **检验无偏性**。● 正文中的 50 次抽样检验无法揭示小于 50 次抽样噪声的偏差。更敏锐的检验是对 $M$ 个估计值求平均：对于无偏估计器，均值的误差随 $M$ 增大持续缩小；而对于有偏估计器，误差会在偏差水平处趋于平缓。
    1. 在 `probe` 的参数处，以 $n = 1$ 用 `reinforce_estimate` 抽取 $M = 25{,}600$ 个估计值。在对数坐标下绘制滑动平均相对于 $\|$`g_exact`$\|$ 的误差随 $M$ 变化的曲线，并解释曲线的斜率。
    1. 将重建环境时的 `max_episode_steps` 分别降至 $20$ 和 $10$，传入 `reinforce_estimate`，使 `rollout` 因截断而结束部分回合，重复上述测量。两条曲线各自稳定在什么水平？被截断的估计值究竟是哪个目标函数梯度的无偏估计？
   :exlabel:`ex_policy-gradient-testing-unbiasedness`

<!--en:3ea06591-->
1. **Softmax 平台期**。● 考虑单个状态、两个动作，奖励为 $1$ 和 $0$，初始偏好为 $\theta = (0, L)$（$L > 0$），从而更优动作的初始概率为 $1/(1 + e^L)$。这是 :numref:`subsec_pg-nonconcavity` 中平台期的最小形式。
    1. 证明 $J$ 仅通过 $x = \theta_1 - \theta_2$ 依赖 $\theta$，即 $J = \sigma(x)$（$\sigma$ 为逻辑斯蒂函数），由此推出 $J$ 非凹。
    1. 证明步长为 $\eta$ 的一步朴素梯度上升使 $x$ 增加 $2\eta\, \sigma(x)(1 - \sigma(x))$。将其视作微分方程，证明当 $L$ 较大时，从 $x = -L$ 到达 $\pi_\theta(1) = 1/2$ 大约需要 $e^L / (2\eta)$ 步。
    1. 只要梯度符号不变，喂入同样精确梯度的 Adam 每步大约将每个坐标移动学习率 $\eta$。估算它所需的步数，并在 $L = 10$、$\eta = 0.1$ 处与第 b 小题的结果对比。这一对比对 `Policy.tabular` 中使用 Adam 有何启示？
    1. [code] 在湿滑地图上用若干随机种子运行 `train_reinforce_tabular` 共 1,024 次更新，并用 :eqref:`eq_pg_exact_objective` 计算最终 $J(\theta)$。对于最终远低于 $V^*(s_0)$ 的那次运行，最终策略在哪些状态上近乎确定性，又锁在了哪些动作上？计算该处与均匀起点处的 $\|\nabla_\theta J\|$。最终的 $\theta$ 是驻点吗？分别从它和 $\theta = 0$ 出发运行精确梯度上升，并将观察到的现象与第 b、c 小题联系起来。
   :exlabel:`ex_policy-gradient-softmax-plateaus`

<!--en:04ec64f2-->
1. [code] **被丢弃的折扣因子**。●● 许多实现会省去 :eqref:`eq_pg_theorem` 轨迹形式中的因子 $\gamma^t$，从而得到更新场

   $$F(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ Q^{\pi_\theta}(s_t, a_t) \Big].$$

   :citet:`Nota.Thomas.2020` 证明 $F$ 未必是任何函数的梯度，并构造了一个 MDP，使得沿 $F$ 的精确更新反而把策略推向最差策略。下面几小题先在 FrozenLake 上验证第一个结论，再构造一个沿 $F$ 走一步会降低 $J$ 的小型 MDP（即第二个结论的起点）。
    1. 仿照练习 :exref:`ex_policy-gradient-theorem-table`a，证明

       $$F_{s,a'}(\theta) = \rho_1(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big),$$

       其中 $\rho_1(s) = \sum_{t \geq 0} \Pr(s_t = s,\ t < T)$ 是回合结束前对状态 $s$ 的期望访问次数。将策略转移矩阵中属于终止状态的行置零，通过解线性方程组计算 $\rho_1$。
    1. 连续可微梯度场的雅可比矩阵是海森矩阵，因而必为对称矩阵。用自动微分计算全零表格与 `probe` 参数处的雅可比矩阵 $DF$，并报告弗罗贝尼乌斯范数下的 $\|DF - DF^\top\| / \|DF\|$。对 $\nabla_\theta J$ 执行同样检验作为对照。
    1. 在同样的两个点处测量 $F$ 与 $\nabla_\theta J$ 之间的余弦相似度。给出一个实践上的理由，说明为什么各种实现仍然接受 $F$。
    1. 证明对查表 softmax 策略，在任意 $\theta$ 处恒有 $F(\theta)^\top \nabla_\theta J(\theta) \geq 0$，因此沿 $F$ 迈一小步在 FrozenLake 上绝不会降低 $J$。随后构造一个小型回合制 MDP，使单个参数同时控制依次访问的两个状态上的策略，并给出一个满足 $F(\theta)\, \mathrm{d}J/\mathrm{d}\theta < 0$ 的 $\theta$。
   :exlabel:`ex_policy-gradient-discount-that-implementations-drop`

<!--en:d3d8dcd9-->
[讨论](https://d2l.discourse.group/t/36798)

<!--en:64a6a941-->
策略梯度与 REINFORCE<br>**softmax 偏好与计分函数 · 对数导数技巧 · 转移核消去 · REINFORCE · 策略梯度定理 · 同轨策略方差**

<!--en:2e41d95c-->
::: {.slide title="直接从回合回报中学习策略"}

<!--en:b0445376-->
[动机与心智模型]{.kicker}

<!--en:423fc5cc-->
- **从克隆权重到回报权重**：行为克隆在专家数据上以 $w_t = 1$ 对 $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ 做梯度上升；REINFORCE 推演 $\pi_\theta$ 自身并设 $w_t = R(\tau)$。

<!--en:74d22bcc-->
- **Williams 的洞察（1992）**：用 $R(\tau)$ 加权每个采样动作的计分函数 $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$，即得 $J(\theta) = \mathbb{E}[R(\tau)]$ 的无偏随机梯度。

<!--en:81b6237c-->
::: {.slide title="Softmax 偏好与计分函数"}

<!--en:8507060c-->
[对随机策略求导]{.kicker}

<!--en:e2aebfbd-->
由于确定性 $\mathrm{argmax}$ 策略几乎处处梯度为零且会发生跳变，策略梯度方法参数化一个平滑的随机策略 $\pi_\theta(a \mid s)$：

<!--en:99fa7700-->
- **计分向量 $\nabla_\theta \log \pi_\theta(a \mid s)$**：在状态 $s$ 处，梯度为 $\mathbf{e}_a - \pi_\theta(\cdot \mid s)$——将所选动作的偏好提高 $1 - \pi_\theta(a \mid s)$，并按当前概率成比例压低其余各动作的偏好。

<!--en:5be8ce5e-->
- **行和为零**：由于 $\sum_{a'} (\mathbf{1}(a' = a) - \pi_\theta(a' \mid s)) = 0$，计分向量与整行平移常数正交。

<!--en:fd7a3d0e-->
::: {.slide title="最小情形：稀疏奖励意味着高方差"}

<!--en:627804ee-->
[单状态估计器的偏差与方差]{.kicker}

<!--en:d061d047-->
- **无偏但尖刺化**：以概率 $p$ 抽到动作 $1$ 时估计值为 $1 - p$；以概率 $1 - p$ 抽到动作 $2$ 时估计值为 $0$。

<!--en:944a00b9-->
- **相对标准差 $\sqrt{(1 - p)/p}$**：在 FrozenLake 上 $p \approx 0.014$，单回合噪声高达真实梯度的 $8.4\times$。

<!--en:b8602f4a-->
::: {.slide title="轨迹概率与对数导数技巧"}

<!--en:deb34594-->
[穿过期望求导]{.kicker}

<!--en:385fdd82-->
- **对数导数技巧（$\nabla_\theta P = P\,\nabla_\theta \log P$）**：同乘同除以 $P(\tau; \theta)$ 将 $\nabla_\theta \sum_\tau P(\tau; \theta)R(\tau)$ 变回可采样的期望 $\mathbb{E}_{\tau \sim P}[R(\tau)\,\nabla_\theta \log P(\tau; \theta)]$。

<!--en:fe8778b4-->
::: {.slide title="为何未知转移核会被消去"}

<!--en:e351748a-->
[无模型消去]{.kicker}

<!--en:b242f332-->
对轨迹连乘积 $P(\tau; \theta)$ 取对数后化为求和，其中仅策略项依赖 $\theta$：

<!--en:de9d12e3-->
- **无模型梯度估计**：环境动力学 $P(s_{t+1} \mid s_t, a_t)$ 决定了会采样到哪些轨迹，但它关于 $\theta$ 的导数恒为零。

<!--en:2024699c-->
::: {.slide title="REINFORCE 估计器与几何直觉"}

<!--en:d8cf329d-->
[蒙特卡洛策略梯度]{.kicker}

<!--en:c44ab3eb-->
在 $n$ 条采样轨迹 $\tau_1, \ldots, \tau_n$ 上对 $R(\tau)\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 取平均，即得 Williams 的 **REINFORCE** 估计器：

<!--en:f69a7b68-->
- **一维高斯单步示意**：对于 $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$，计分函数为 $\partial_\mu \log \pi_\theta(a) = a - \mu$。

<!--en:088f8b7c-->
- **按奖励加权的牵引**：每个采样动作 $a_i$ 按 $R(a_i)$ 的比例把 $\mu$ 拉向 $a_i$，12 个样本将 $\mu$ 从 $0$ 推至 $0.32$（精确梯度为 $0.52$）。

<!--en:15c2166b-->
::: {.slide title="验证器任务上的 REINFORCE"}

<!--en:140a50c6-->
[单步语言模型后训练]{.kicker}

<!--en:e34f39a5-->
在 `VerifierTask`（4 个提示词、9 个候选回复）上，一条轨迹即单条回复 $y \sim \pi_\theta(\cdot \mid x)$，`verifier_step` 对每个提示词平均 $K$ 个按奖励加权的计分向量 $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$：

<!--en:5c9eac0b-->
- **灵活的加权接口**：传入 `weighting = lambda r: r` 即执行朴素 REINFORCE；在 §{sec_baselines} 中传入组内标准化奖励，完全相同的函数即变身为 GRPO。

<!--en:7c97a577-->
::: {.slide title="在验证器任务上验证无偏性"}

<!--en:b8503742-->
[采样估计 vs. 精确 9 项梯度]{.kicker}

<!--en:d781f7f7-->
将 $10{,}000$ 次独立的 $K = 16$ 组估计与精确 9 项梯度 $\nabla_{\theta_x} J_x = \sum_y \pi_\theta(y \mid x)r(x, y)(\mathbf{e}_y - \pi_\theta(\cdot \mid x))$ 对比，验证了理论方差公式：

<!--en:a1a57a15-->
- **与 $\sqrt{(1-p)/(Kp)}$ 精确吻合**：在 $p \approx 1/8$、$K = 16$ 处，单组估计的均方根相对误差为 $\sqrt{7 / 16} = 0.66$，平均 $M$ 组后误差大致按 $0.66/\sqrt{M}$ 缩小（单次平均最高可超出约两倍），无偏差下限。

<!--en:a534dee4-->
- **无解提示词梯度为零**：在 `8*8` 与 `9*9` 上（所有候选均 $r = 0$），$100\%$ 的组都给出 $\hat{u} = \mathbf{0}$。

<!--en:44ba988c-->
::: {.slide title="在 FrozenLake 上实现回合制 REINFORCE"}

<!--en:deaa8662-->
[推演批处理与替代损失上升]{.kicker}

<!--en:a86d8671-->
`train_reinforce_tabular` 将 $n = 16$ 个完整回合收集到扁平的 `Batch` 中，通过 `batch.per_step(R)` 将每个回合的回报 $R(\tau_i)$ 复制到各步，再调用 `d2l.policy_step`：

<!--en:4ba31ea3-->
- **为何先用平静冰面**：在均匀起点处，湿滑冰面将每个动作的方向控制力削弱至 $1/3$，使 $\|\nabla_\theta J\|$ 缩小三倍，要达到同等信噪比需要 $9\times$ 更大的批次。

<!--en:127fa4ff-->
::: {.slide title="训练曲线与学到的策略网格" layout="tight"}

<!--en:b47186a7-->
[从零平台期走向确定性最短路径]{.kicker}

<!--en:4408ef86-->
在平静 FrozenLake 上用 12 个随机种子对 `Policy.tabular(16, 4)` 训练 256 次更新，呈现出策略梯度学习典型的 S 形曲线：

<!--en:bab91dd8-->
- **逃离初始平台期**：早期批次大多失败（$\hat{u} = \mathbf{0}$）；一旦有批次撞上终点，Adam 便推高这 6 个动作的概率，锁定在某条 6 步最短路径上（$\gamma^5 \approx 0.774$）。

<!--en:148f264f-->
::: {.slide title="策略梯度定理"}

<!--en:854a8a69-->
[因果性与折扣状态占用]{.kicker}

<!--en:e6c17e94-->
- **因果消去**：站在 $s_t$ 时过去奖励 $r_{<t}$ 已成定局，而 $\mathbb{E}_{a_t}[\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$。

<!--en:343ca8de-->
- **状态占用加权**：在状态 $s$ 处的更新按 $d_\gamma^{\pi_\theta}(s) = (1-\gamma)\sum_{t \geq 0} \gamma^t \Pr(s_t = s)$ 加权。

<!--en:c1e56a51-->
::: {.slide title="同轨策略数据采集的样本代价"}

<!--en:ffe7c45f-->
[为何 REINFORCE 每步都需要全新回合]{.kicker}

<!--en:c64ff3a7-->
因为期望 $\mathbb{E}_{\tau \sim P(\cdot; \theta)}$ 是针对*当前*参数 $\theta$ 取的，参数只要更新一次，旧轨迹就会失效：

<!--en:61eb1b37-->
- **同轨策略的样本税**：批次回报达到 $0.70$ 的中位数需要 $32$ 次更新（$4{,}313$ 步），256 次更新消耗 $\approx 27{,}000$ 步——而在同一平静冰湖上，异轨策略 Q 学习仅需 $\approx 3{,}500$ 步。

<!--en:6476c0b5-->
::: {.slide title="通过可微线性求解获得精确策略梯度"}

<!--en:69cbf500-->
[FrozenLake 上的真值参考]{.kicker}

<!--en:581a899e-->
由于 $J(\theta) = V^{\pi_\theta}(s_0) = [(I - \gamma P_{\pi_\theta})^{-1}r_{\pi_\theta}]_{s_0}$ 是 $\theta$ 的平滑有理函数，我们可以穿过 `linalg.solve` 求导，得到精确梯度 $\nabla_\theta J(\theta)$：

<!--en:0a770f6d-->
- **冻结的探针策略**：随机种子 3 经 16 次更新后，探针达到 $J(\theta) = 0.313$（大致位于均匀策略 $0.008$ 与上限 $0.774$ 的中点），为衡量估计器噪声提供了基准点。

<!--en:d8a526b8-->
::: {.slide title="对照精确梯度测量 REINFORCE 方差"}

<!--en:0d4983c6-->
[1/sqrt(n) 缩放律]{.kicker}

<!--en:b436f8f8-->
在冻结探针处，对批次大小 $n \in \{4, 16, 64\}$ 各抽取 50 次独立的 REINFORCE 批次估计，量化了原始回报加权的严重噪声：

<!--en:da96fc11-->
- **$n = 4$ 时噪声接近梯度长度的四倍**：单次 4 回合抽样偏离 $\nabla_\theta J$ 高达 **梯度范数的 $3.85\times$**（且 $3/50$ 的批次恒为零）；$n$ 每扩大四倍，误差大致减半（$3.85 \to 1.78 \to 0.96$），而 50 次抽样均值吻合 $\textrm{one}/\sqrt{50}$，验证了零偏差。

<!--en:98fdb748-->
::: {.slide title="非凹性、Softmax 平台期与过早锁定"}

<!--en:7507dbc1-->
[策略梯度的优化地形]{.kicker}

<!--en:6671bdc4-->
虽然 $J(\theta)$ 关于 $\theta$ 非凹（即使 1 状态 2 动作，$J(\theta) = \sigma(\theta_1 - \theta_2)$ 也有平坦的 sigmoid 尾部），查表 softmax 策略梯度仍具有良好的全局几何性质，但伴随实践隐患：

<!--en:52c16c49-->
- **无次优驻点（Agarwal 等，2021；Mei 等，2020）**：当 $\mu_0(s) > 0$ 处处成立时，精确查表 softmax 梯度上升全局收敛到 $\pi^*$。

<!--en:c9dd684f-->
- **罕见最优动作的梯度消失（Li 等，2021）**：因为 $\partial_{\theta_{s,a}} J \propto \pi_\theta(a \mid s)$，若最优动作 $a^*$ 当前概率极小（$\pi_\theta(a^* \mid s) \ll 1$），朴素 SGD 会在指数级平台期上缓慢爬行（Adam 的二阶矩归一化可缓解此问题）。

<!--en:4f000344-->
- **噪声下的过早锁定（Mei 等，2021）**：大幅含噪更新可能在足够样本到来扭转局面前，就把 $\pi_\theta(\cdot \mid s)$ 推向某个次优动作的近确定性分布。

<!--en:120a0d51-->
::: {.slide title="概念检验：策略梯度与 REINFORCE"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:bd583f31-->
检验你对计分函数、对数导数消去与方差缩放的掌握：

<!--en:8e494dc7-->
1. **一条幸运轨迹**：在均匀策略（$\pi_\theta(a \mid s) = 1/4$）、批次大小 $n = 16$ 下，假设 15 个回合掉入冰洞（$R = 0$），1 个回合在 6 步内到达终点（$R = \gamma^5 \approx 0.774$）。在所访问的 6 个状态上，REINFORCE 更新向量 $\hat{u}$ 分别是多少？

<!--en:021e2b8c-->
2. **无模型性质**：既然转移概率 $P(s_{t+1} \mid s_t, a_t)$ 从 $\nabla_\theta \log P(\tau; \theta)$ 中消失了，那它们是在哪里进入 $\nabla_\theta J(\theta)$ 的？

<!--en:2741072b-->
3. **批次大小缩放**：在冻结探针处，$n = 4$ 个回合的批次相对均方根误差为 $3.85$。要将单批次相对误差降到 $0.50$ 以下，每批大约需要多少个回合？

<!--en:557b98b6-->
**解答**：

<!--en:d09d7faa-->
1. 只有那条成功回合有贡献：在其访问的 6 个状态上，各有 $\hat{u}_s = \frac{\gamma^5}{16}(\mathbf{e}_{a_t} - \frac{1}{4}\mathbf{1})$，即所采动作处为 $+0.0363$，其余三个动作处为 $-0.0121$。

<!--en:e14650cc-->
2. $P(s_{t+1} \mid s_t, a_t)$ 决定了期望 $\mathbb{E}_{\tau \sim P(\cdot; \theta)}[\cdots]$ 所依赖的轨迹采样分布 $P(\tau; \theta)$，而这部分由环境仿真器代我们执行。

<!--en:e3fd949f-->
3. 由于均方根误差按 $1/\sqrt{n}$ 缩放，每批需要 $n \approx 4 \times (3.85 / 0.50)^2 \approx 4 \times 59.3 \approx 237$ 个回合，这正是 §{sec_baselines} 引入基线以降低方差的动机。

<!--en:42735f67-->
::: {.slide title="小结：策略梯度基础"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:207d291d-->
| 概念 | 数学公式 | 作用与实践要点 |

<!--en:79184098-->
| **Softmax 计分函数** | $\nabla_{\theta_s} \log \pi_\theta(a \mid s) = \mathbf{e}_a - \pi_\theta(\cdot \mid s)$ | 零和向量，拉高所选动作 $a$ 并压低其余动作 |

<!--en:966f2914-->
| **对数导数技巧** | $\nabla_\theta P(\tau; \theta) = P(\tau; \theta)\,\nabla_\theta \log P(\tau; \theta)$ | 将期望的梯度转化为计分函数的期望 |

<!--en:dabb4fd1-->
| **转移核消去** | $\nabla_\theta \log P(\tau; \theta) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ | 从梯度估计器中消去未知动力学 $P(s' \mid s, a)$ |

<!--en:c2aae91d-->
| **REINFORCE 估计器** | $\hat{u} = \frac{1}{n}\sum_{i=1}^n R(\tau_i)\sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$ | 无偏同轨策略蒙特卡洛梯度；方差高（$O(1/\sqrt{n})$） |

<!--en:1222f89c-->
| **策略梯度定理** | $\nabla_\theta J = \mathbb{E}_\tau[\sum_{t \geq 0} \gamma^t \nabla_\theta \log \pi_\theta(a_t \mid s_t) Q^{\pi_\theta}(s_t, a_t)]$ | 证明过去奖励 $r_{<t}$ 与第 $t$ 步计分函数的期望乘积为零 |
