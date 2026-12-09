<!--en:0962c676-->
# 积分采样

<!--en:86042f8f-->
沿高斯路径训练的网络在每个噪声水平 $t \in [0, 1]$ 上预测边缘速度 $\mathbf{u}_t(\mathbf{x})$（或等价地预测分数 $\nabla \log p_t(\mathbf{x})$）。为何将这一确定性向量场从 $t = 1$ 处的 $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 反向积分至 $t = 0$，就能产出服从 $p_0$ 的样本，并精确恢复固定噪声水平 Langevin 链所遗失的模式权重 $0.5, 0.3, 0.2$？

<!--en:a7f344f8-->
这一保证源于概率输运的*连续性方程*。由于每个条件高斯点云 $p_t(\mathbf{x} \mid \mathbf{x}_0)$ 在其条件速度下满足质量守恒，对 $p(\mathbf{x}_0)$ 取平均便表明边缘密度 $p_t$ 由后验平均速度 $\mathbf{u}_t(\mathbf{x})$ 输运。:citet:`song2021score` 通过这一*概率流 ODE* 表述确定性采样，而 :citet:`ho2020denoising` 则通过随机逆向马尔可夫链采样；正如我们将证明的，DDPM 的每一步祖先采样在一阶近似下恰好分解为概率流 ODE 的一步 Euler 更新加上当前噪声水平上的一步 Langevin 更新。本节推导这两种采样器，在路径无关的 $(\bar{\mathbf{x}}, \bar\sigma)$ 坐标中重写该 ODE，并在三峰混合分布上将训练好的网络与精确真值先知作对比。

<!--en:ee3537de-->
每节都作为独立笔记本运行，因此下方单元重建了 :numref:`sec_diffusion-gaussian-paths` 中所需的组件：三峰混合分布及其两条路径——保方差（VP）路径与线性路径。它同样定义了混合分布在任意点与噪声水平下的精确后验均值 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$，沿用上一节的命名 `oracle`。随后它重新训练两个网络，分别对应本节的两种采样器：用于概率流的线性路径速度模型，以及用于 DDPM 链的 VP 路径噪声模型。训练方案与上一节相同，但步数减半，两万步已足够。为此，该单元打印最后千步的平均训练损失，以便与上一节的损失下界（速度约 $4.9$、噪声约 $0.54$）对照。两个模型在单张 GPU 上合计约一分钟即可训完。

<!--en:3322648f-->
两个损失均已触及各自下界：从回归角度看，两个网络已几乎没有余量可学。它们在真正关键的采样表现上距真值先知有多近，是本节后半部分的主题。

<!--en:f4c9350a-->
## 概率质量的输运

<!--en:c111e835-->
我们先考察速度场如何作用在密度上。取一团服从 $p_t$ 的点云，让每个点在短时间内按其位置处的速度 $\mathbf{u}_t(\mathbf{x})$ 移动。既没有点凭空产生，也没有点凭空消失，因此 $\mathbf{x}$ 处的密度变化只能等于流入质量减去流出质量。单位时间穿过一个小窗口的质量是密度乘以速度，即 $p_t \mathbf{u}_t$。该流动在单位体积内从 $\mathbf{x}$ 周围小盒净带出的质量，正是其散度 $\nabla \cdot (p_t \mathbf{u}_t) = \sum_i \partial (p_t u_{t,i}) / \partial x_i$，于是该处密度恰以这一速率下降。这就是流体力学中的*连续性方程*：

<!--en:43d1a915-->
只要密度与向量场满足该方程，沿着该场运动的粒子在每个时刻（无论正向还是反向）都保持路径对应的密度。:numref:`sec_diffusion-gaussian-paths` 中的边缘速度与 $p_t$ 是否满足这一方程？

<!--en:6d8a6d00-->
先看单个干净点 $\mathbf{x}_0$。它的加噪版本构成高斯点云 $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$，点云中每个点以条件速度 $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ 移动，其中 $\boldsymbol\epsilon = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$ 是把它送到 $\mathbf{x}$ 的噪声。记该场为 $\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)$，它精确输运这单个点云：保持自身噪声 $\boldsymbol\epsilon$ 不变的点在每个时刻都位于 $\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$（恰好是该点云的一个抽样），因此该点云与其速度场满足连续性方程。边缘密度 $p_t$ 是所有点云在数据上的平均，而连续性方程关于密度是线性的，所以对各点云的方程求平均即得 $p_t$ 的方程，其右端为平均质量通量。由贝叶斯法则，$p(\mathbf{x}_0)\, p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})\, p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$，因此该通量为

<!--en:bc73525b-->
中间的后验平均正是边缘速度的定义。于是所有点云合力穿过 $\mathbf{x}$ 的质量等于该处密度乘以边缘速度，$p_t$ 与 $\mathbf{u}_t$ 满足连续性方程。后续各节的采样器皆建立在这一结论之上，严格条件与证明见 :numref:`sec_mdl-flow-matching-transport`。

<!--en:3115aed0-->
读者或许会质疑：平均后的速度并不会产生平均后的轨迹。这一质疑是对的。条件路径（线性路径上的直线）在每个时刻穿过空间各点并彼此交错，而同一个速度场的两条轨迹绝不会在同一时刻相交，因为每个点在给定时点只有一个速度。沿 $\mathbf{u}_t$ 运动的样本并不遵循任何一条条件路径。:numref:`fig_diffusion-crossing-paths` 在一维双峰高斯混合上绘出了这两种曲线：橙色标出的噪声原本配对的是右侧模式中的干净点，但它的轨迹最终落在了左侧模式。上述论证并不约束单条轨迹的归宿；它保证的是该向量场在每个时刻都精确复现*密度*，而采样器需要的正是密度。

<!--en:90fccf45-->
![一维双峰高斯混合分布线性路径上的条件路径与轨迹。时间从底部 $t = 0$ 的数据走向顶部 $t = 1$ 的噪声，阴影表示密度 $p_t$。（a）九对干净点 $\mathbf{x}_0$（叉号）与噪声 $\boldsymbol\epsilon$（圆点）的条件路径均为直线且相互交叉。（b）从同一批九个噪声点出发的边缘场 $\mathbf{u}_t$ 轨迹永不相交。橙色噪声沿条件路径终止于右侧模式，沿边缘场轨迹则终止于左侧模式。](../img/mdl-diffusion-crossing-paths.svg)

<!--en:d2dd39ce-->
这就回答了开篇的问题。精确求解时，概率流绝不会搞错模式权重，因为它在每一瞬间都严格守恒质量：一半的高斯噪声必然落入权重为二分之一的模式。Langevin 链一旦到达数据分布本可将其保持平稳，却没有任何力量把链带过深谷；退火阶梯在噪声填平谷底的粗尺度上跨越了深谷，但需要多少级与多少步全凭手工猜测。概率流则从已知的标准高斯密度出发，有保证地将其输运至数据分布。不过仍有两处可能出错：数值步长只是近似求解，而神经网络只是近似真实向量场。本节其余部分将分别度量这两项误差。

<!--en:86fa4127-->
于是，采样器从 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 抽取 $\mathbf{x}$，并求解常微分方程

<!--en:62728969-->
其解在每个时刻都是 $p_t$ 的抽样，在 $t = 0$ 时则是数据的抽样。:citet:`song2021score` 将其称为*概率流 ODE*（:numref:`sec_mdl-probability-flow-ode`）。起点确定之后不再引入任何随机性：样本的全部随机性都来自初始点。

<!--en:8090c07d-->
## 概率流 ODE 上的 Euler 法

<!--en:5d08d962-->
ODE 通常通过许多小段直线步来数值求解。*Euler 法*（:numref:`sec_mdl-euler-runge-kutta`）将从 $1$ 到 $0$ 的时间均分为 $K$ 步，在 $t = 1, 1 - 1/K, \ldots, 1/K$ 处沿速度反方向推进：$\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/K$。概率流究竟需要多少步？一般数据不易直观分析，因此我们仿照 :citet:`Nakkiran.Bradley.Zhou.ea.2025` 的思路，从答案显而易见的数据出发逐步推进。

<!--en:95c35aa1-->
### 从单点到数据均值

<!--en:4e3536d0-->
设数据仅由单个点 $\mathbf{x}_0$ 构成。在线性路径（$\alpha_t = 1 - t$，$\sigma_t = t$）上，时刻 $t$ 处的点 $\mathbf{x}$ 携带噪声 $\boldsymbol\epsilon = (\mathbf{x} - (1 - t)\mathbf{x}_0)/t$，并以速度 $\boldsymbol\epsilon - \mathbf{x}_0 = (\mathbf{x} - \mathbf{x}_0)/t$ 运动。每条轨迹都是匀速直奔 $\mathbf{x}_0$ 的直线，因此步长为 1 的单步 Euler 更新 $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbf{x}_0$ 即已精确。当数据有两个点时，速度场是两个此类直线场的后验加权平均，轨迹在后验从一点切换至另一点处发生弯曲（:numref:`subsec_mdl-fm-two-point`）。

<!--en:9efebc2a-->
任意分布都可视为点质量的混合，其轨迹在后验尚未决断之处弯曲。在 $t = 1$ 处，后验完全没有信息：纯噪声点丝毫不透露其源自哪个干净点，因此后验即先验，从而

<!--en:bfa66923-->
于是步长为 1 的单步 Euler 更新会把所有起点都送往数据均值。对该混合分布，未运行代码即可算出终点：$0.5\,(-2.5, -1.5) + 0.3\,(2.5, -1.5) + 0.2\,(0, 2.5) = (-0.5, -0.7)$——一个位于模式之间、距最近模式超过四个标准差的空区点。为观察增加步数的效果，我们从五个固定起点（原点及距原点 $1.5$ 的四个点）出发，在混合分布线性路径的精确场 `mix.velocity` 上分别运行 1 步、10 步与 100 步 Euler 法。

<!--en:29bfa2e1-->
1 步列与预测完全吻合：五个起点全部落在没有数据的 $(-0.50, -0.70)$ 上。10 步时，每个起点均已进入某个模式，距 100 步终点在约 $0.2$ 以内，且总是偏在靠近数据均值的内侧（粗步长残留了少许单步误差）。再看每个起点到达了*哪个*模式：原点及其下方与左侧的起点均落入最重模式，右侧起点落入右侧模式，上方起点落入顶部模式。这正是质量守恒在起作用：标准高斯的一半必须落入权重为二分之一的模式，因此该模式占据了最大的起点吸引域（此处包含了高斯中心）。终点也并非都落在模式中心：原点终止于 $(-1.98, -1.30)$，距该模式中心约一个标准差。概率流是从噪声到数据的映射，每个起点都对应着独一无二的样本。

<!--en:b4103b81-->
### 适用于任意路径的坐标

<!--en:8f2bb8b1-->
在 $t$ 上直接迈 Euler 步依赖于路径参数化。在 VP 路径上，噪声水平在 $t = 0.5$ 时仍高达 $\sigma_t = 0.96$，到 $t = 0.1$ 才降至 $0.32$（:numref:`sec_diffusion-gaussian-paths`）：前半段时间几乎没有去噪，而三分之二的噪声在接下来的五分之二时间内消失。在 $t$ 上迈步沿用的是步起点处的速率，在这样剧烈弯曲的曲线上迈大步会严重偏离（练习 :exref:`ex_integration-coordinates`）。因此，库中的采样器在让所有高斯路径外观完全一致的坐标中迈步。将路径除以 $\alpha_t$：

<!--en:d911a327-->
在该坐标下，数据保持自身尺度不变，只有噪声从数据处的 $\bar\sigma = 0$ 增长到纯噪声处的 $\bar\sigma = \infty$。每条路径都化为 :numref:`sec_diffusion-gaussian-paths` 中的方差爆炸（VE）路径（即退火阶梯走过的路径），$\bar\sigma$ 正是其噪声水平。:citet:`Karras.Aittala.Aila.ea.2022` 正是在这一坐标下采样所有路径。注意此处的横线表示除以 $\alpha_t$，不同于 DDPM 中表示平方的 $\bar\alpha_t = \alpha_t^2$（:numref:`tab_diffusion-notation`）。沿单条条件路径，$\bar{\mathbf{x}}$ 随 $\bar\sigma$ 以斜率 $\boldsymbol\epsilon$ 沿直线运动，边缘场则是这些斜率的后验平均——即噪声预测：

<!--en:c97c14fa-->
对第一式取后验均值即得 $\bar{\mathbf{x}}_t = \hat{\mathbf{x}}_0 + \bar\sigma_t \hat{\boldsymbol\epsilon}$，因此从 $\bar\sigma_t$ 降至 $\bar\sigma_s$ 的一步 Euler 更新为 $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon} = \hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$，再乘以 $\alpha_s$ 得

<!--en:15fd5d90-->
换言之，每一步预测干净点与噪声，并将它们放置到下一个噪声水平上。:numref:`sec_diffusion-samplers` 将以 DDIM 之名再次见到这一更新式。在线性路径上它正是 $t$ 中的 Euler 步，将 $\mathbf{x}_t = (1 - t)\hat{\mathbf{x}}_0 + t\hat{\boldsymbol\epsilon}$ 代入 $\mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$ 即可验证。在其余路径上它则是不同的方法，且对单点数据在任意步长下都精确无误，而前述 VP 路径上在 $t$ 中直接迈 Euler 步会偏离甚远（练习 :exref:`ex_integration-coordinates`）。

<!--en:df5a835b-->
`ode_sample` 沿着由 `sigma_bars` 根据路径 $t$ 网格算出的 $\bar\sigma$ 序列执行这些步骤。在纯噪声处 $\bar\sigma$ 为无穷大且 $\bar{\mathbf{x}}$ 未定义，但该步仅需 $\hat{\mathbf{x}}_0$ 与 $\hat{\boldsymbol\epsilon}$，预测器可直接由噪声本身算出，因此第一步直接从 $\mathbf{x}$ 出发。

<!--en:e100c2ed-->
采样器需要在任意 $(\alpha, \sigma)$ 处获取 $\hat{\mathbf{x}}_0$ 与 $\hat{\boldsymbol\epsilon}$，而 `make_pred` 可将任意类型的训练网络封装为这样的预测器。本节中每个网络均在自身路径上运行，`make_pred` 仅将其预测转换为该数对；后续章节会在另一条路径的网格上运行网络，届时 `make_pred` 会先通过 `time_at` 的二分查找定位自身路径上具有相同对数信噪比的时刻，并将点重缩放至该路径。噪声模型存在一处盲点：在纯噪声 $\alpha = 0$ 处，干净点 $\hat{\mathbf{x}}_0 = (\mathbf{x} - \sigma\hat{\boldsymbol\epsilon})/\alpha$ 无定义，因此噪声模型无法在线性路径上启动采样器；在 VP 路径上 $\alpha$ 始终为正（$t = 1$ 处约 $0.007$），这正是我们使用它的地方。

<!--en:fcd347d3-->
### 学得的向量场

<!--en:7d579c3a-->
训练好的速度网络表现是否与精确场一致——1 步落到数据均值，10 步进入各模式？我们从 $2{,}000$ 个标准高斯起点出发，用 `ode_sample` 分别运行 1 步、10 步与 100 步。为便于对照，额外加入两行：来自真实数据的 $2{,}000$ 个样本（图中的灰点），以及从相同起点出发执行相同 10 步的真值先知。最后，该单元将基于真值先知的 `ode_sample` 与使用 `mix.velocity` 的显式 Euler 循环对比；在线性路径上二者执行完全相同的步骤，理应在舍入误差内一致。

<!--en:19ba1928-->
单步将每个初始点坍缩至数据均值 $\approx (-0.5, -0.7)$（相差 $t = 1$ 处百分之几的微小网络近似误差）。10 步 Euler 已将三个模式分开，权重接近 $0.5, 0.3, 0.2$，但留下 $\approx 3\%$ 的离群点（真实数据为 $1.1\%$–$1.5\%$），并略微收窄了类内散布（$0.45$ 对比 $0.48$–$0.49$）。在精确 `oracle` 上运行 10 步 Euler 给出相同的模式权重（相差在 $0.003$ 以内）与 $0.46$ 的散布度——精确场几乎与网络一样收窄了模式，可见收窄源于求解器离散化。离群点则有双重来源：真值先知留下 $2\%$–$3\%$，高于真实数据但低于网络，说明求解器与网络共同造成了离群点。到 100 步 Euler 时，学得网络在蒙特卡洛误差内完全匹配真实数据的离群比例（$\approx 1.3\%$）、散布度与模式权重；而在精确真值先知上，`ode_sample` 与显式 Euler 循环吻合至单精度浮点精度（$10^{-4}$）。

<!--en:0dd21ccd-->
## 祖先链与逆向 SDE

<!--en:134342a1-->
DDPM 采用另一种采样方式：运行 :numref:`fig_diffusion-forward-reverse` 中的逆向链，从 $t = 1$ 到 $t = 0$ 逐个带噪步推进。为何一条带噪链能够有效采样，它又与概率流有何关联？

<!--en:1292cc6b-->
### 祖先步

<!--en:6cde4c64-->
小步前向转移的逆转近似服从高斯分布 :cite:`sohl2015deep`，而给定干净点时它精确服从高斯分布。对 $s < t$，由贝叶斯法则，$q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 正比于关于 $\mathbf{x}_s$ 的两个高斯分布之积——前向步 $q(\mathbf{x}_t \mid \mathbf{x}_s)$ 与加噪分布 $q(\mathbf{x}_s \mid \mathbf{x}_0)$——因此它是高斯分布，且均值关于 $\mathbf{x}_t$ 与 $\mathbf{x}_0$ 呈线性。Ho 等人的步骤用 $\hat{\mathbf{x}}_0$ 替换该均值中的 $\mathbf{x}_0$，并加入方差等于 $s$ 到 $t$ 前向步方差 $\beta = 1 - \alpha_t^2/\alpha_s^2$ 的新噪声。它被称为*祖先*（ancestral）采样，因为每个 $\mathbf{x}_s$ 都在给定其父节点 $\mathbf{x}_t$ 下抽取，如同图模型的祖先采样。在 VP 路径上，将 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ 与分数 $\nabla \log p_t = -\hat{\boldsymbol\epsilon}/\sigma_t$ 代入均值并化简，该步写作

<!--en:24bff9d3-->
这究竟是一种全新采样器，还是给旧采样器加上了噪声？将 $1/\sqrt{1 - \beta} \approx 1 + \beta/2$ 展开并保留关于 $\beta$ 的一阶项及噪声 $\sqrt\beta\, \mathbf{z}$，颇具启发性。该步随即拆分为两部分：

<!--en:5444b49e-->
方括号中正是 :numref:`sec_diffusion-denoising` 中在密度 $p_t$ 上以步长 $h = \beta$ 运行的 Langevin 步 $\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2} \nabla \log p + \sqrt{h}\, \boldsymbol\xi$：它保持 $p_t$ 不变，并将离群点拉回其中。第二项则是概率流 ODE 从 $t$ 退回 $s$ 的一步 Euler 更新。在 VP 路径上，边缘速度为 $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$——这是 :numref:`sec_diffusion-gaussian-paths` 的分数–速度恒等式代入 $\dot\alpha_t/\alpha_t = -\beta(t)/2$ 与 $\alpha_t^2 + \sigma_t^2 = 1$ 的结果。其中 $\beta(t) = 0.1 + 19.9\, t$ 是 VP 调度的速率，短步满足 $\beta \approx \beta(t)\, (t - s)$。因此从 $t$ 退回 $s$ 的 Euler 步将点移动 $-(t - s)\, \mathbf{u}_t = \tfrac12 \beta(t)\, (t - s)\, (\mathbf{x}_t + \nabla \log p_t) \approx \tfrac{\beta}{2} (\mathbf{x}_t + \nabla \log p_t)$，恰好是第二项。一步祖先采样即一步概率流更新加上当前噪声水平上的一步 Langevin 校正。这条链做着与 ODE 相同的输运，而其 Langevin 半步不断把点拉回 $p_t$，能够抵消部分先前误差；它在实践中是否奏效将在 :numref:`sec_diffusion-samplers` 中度量，届时 :numref:`fig_diffusion-two-samplers` 会从相同起点绘出确定性与随机轨迹。

<!--en:12dbc865-->
### 逆向 SDE

<!--en:46c430fc-->
在连续时间极限下，这一逆转变为精确的。本节代码虽无需该极限，但文献常用其记号表述采样器，因此值得掌握这一记号。*随机微分方程*（SDE）$d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ 是如下离散步在 $\Delta t \to 0$ 时极限的简写：

<!--en:65baf2b6-->
即确定性*漂移* $\mathbf{f}$ 加上方差与时间步长成正比的高斯噪声。DDPM 的前向链正是 $\Delta t = 1/T$、$\mathbf{f} = -\tfrac12 \beta(t)\, \mathbf{x}$ 且 $g^2 = \beta(t)$ 的这一步，因为 $\sqrt{1 - \beta_k} \approx 1 - \beta_k/2$ 且 $\beta_k \approx \beta(t)\, \Delta t$。:citet:`Anderson.1982` 证明，此类过程从 $t = 1$ 降至 $t = 0$ 的逆过程在 $\Delta t \to 0$ 极限下由步 $\mathbf{x} \leftarrow \mathbf{x} - [\mathbf{f} - g^2 \nabla \log p_t(\mathbf{x})]\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$ 给出：在该极限下，它们与前向过程具有完全相同的边缘分布 $p_t$。论文通常将该逆转写作时间反向流动的 SDE：

<!--en:82da04d9-->
其中 $d\bar{\mathbf{W}}$ 代表每个反向步的新鲜噪声。为何二者共享边缘分布？它们的反向步相差 $\tfrac12 g^2 \nabla \log p_t\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$，这正是 $p_t$ 上步长为 $h = g^2 \Delta t$ 的 Langevin 步，而 Langevin 步保持 $p_t$ 不变——这正是祖先步拆分在连续时间中的版本。对 VP 路径，右端 ODE 即 $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$，也就是该路径的概率流 ODE :eqref:`eq_diffusion-flow-ode`。逆向步写作 $\mathbf{x} + \tfrac12 \beta(t) \Delta t\, \mathbf{x} + \beta(t) \Delta t\, \nabla \log p_t + \sqrt{\beta(t) \Delta t}\, \mathbf{z}$，恰是取 $\beta = \beta(t)\, \Delta t$ 的展开祖先步：祖先链在一阶上是逆向 SDE 最简单的离散化——Euler–Maruyama 法（:numref:`sec_mdl-euler-maruyama`）。在不加噪声的 ODE 与 SDE 之间，存在一整族共享相同边缘分布的采样器：采样器注入的噪声越多，漂移中将多余散布拉回的分数项就越强（:numref:`sec_mdl-time-reversal`、:numref:`fig_mdl-dyn-lambda-family`）。

<!--en:7cf3032f-->
`ancestral_sample` 在任意路径与任意预测器 `pred(x, alpha, sigma) -> (x0, eps)` 上执行精确祖先步而非其一阶近似。它移动到给定 $\mathbf{x}_t$ 与 $\hat{\mathbf{x}}_0$ 下 $\mathbf{x}_s$ 的均值，并加入方差等于 $s$ 到 $t$ 前向步方差 $\sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$（在 VP 路径上即 $\beta$）的噪声。

<!--en:77c5d3dd-->
我们用噪声模型从与概率流相同的 $2{,}000$ 个起点出发运行 200 步祖先链。Ho 等人在图像上采用千步；在二维平面上 200 步已绰绰有余。

<!--en:a12f50ed-->
在 $2{,}000$ 点的抽样误差范围内，祖先链以正确权重恢复了三个模式，离群比例保持在约 1% 或以下，与 100 步概率流相当。

<!--en:05668a05-->
## 两种采样器的样本对比

<!--en:33d87545-->
此前每个采样器仅在 $2{,}000$ 个点上运行了一次，样本量太小，难以分辨网络误差与抽样运气。现在我们在完全相同的条件下将网络与真值先知对比：$20{,}000$ 个起点，噪声模型运行 200 步祖先采样、速度模型运行 100 步 Euler 采样，每次均在相同起点（对祖先链还使用完全相同的注入噪声）下用 `oracle` 替代网络重复运行。于是网络行与先知行之间的任何差异皆归因于网络本身。在此样本量下，模式权重的标准误约为 $0.0035$。该单元还统计网络与先知将多少起点送进了不同模式。

<!--en:294cc471-->
在两种采样器中，训练好的网络与精确真值先知仅在 20,000 个初始点的 $0.2\%$ 至 $0.5\%$ 上走向不同模式，且每次网络运行的模式权重与配对先知运行之差均在 $0.004$ 以内（与二项标准误 $\approx 0.0035$ 同量级）。两种采样器也均匹配真实数据的散布度（差距在 $0.01$ 以内）与离群比例（$\approx 1.1\%$，即高斯分布超出 $3s$ 的尾部概率）。

<!--en:04b63e24-->
在混合分布上运行 100～200 步时，确定性 ODE 与随机祖先链取得了几乎相同的分布精度。二者的差异在于结构性质：概率流 ODE 定义了噪声 $\mathbf{x}_1$ 与数据 $\mathbf{x}_0$ 之间的确定性可逆双射，支持潜在空间插值与精确似然计算；而祖先链注入的 Langevin 噪声可在沿途抑制离散化或分数误差（:numref:`sec_diffusion-samplers`）。:numref:`tab_diffusion_models` 总结了本章主要生成模型如何组合路径、目标与采样器。

<!--en:7f7788bc-->
: 本章的生成模型：训练网络所用的目标与路径，以及生成数据所用的采样器。

<!--en:49e62904-->
| 模型 | 目标与路径 | 采样器 | 所在章节 |

<!--en:ba306d9b-->
| 去噪分数模型 | 单一水平上的分数 $-\boldsymbol\epsilon/\sigma$ | Langevin 动力学 | :numref:`sec_diffusion-denoising` |

<!--en:10c9ea6d-->
| 噪声条件分数网络 | VE 路径阶梯各级的分数，以 $\tilde\sigma^2$ 加权 | 退火 Langevin 动力学 | :numref:`sec_diffusion-gaussian-paths` |

<!--en:722fa829-->
| DDPM | VP 路径上的 $\boldsymbol\epsilon$ | 祖先链或概率流 ODE | :numref:`sec_diffusion-gaussian-paths`、本节 |

<!--en:b4f11a93-->
| 流匹配、矫正流 | 线性路径上的 $\boldsymbol\epsilon - \mathbf{x}_0$ | 概率流 ODE 上的 Euler 步 | :numref:`sec_diffusion-gaussian-paths`、本节 |

<!--en:23f12ad9-->
| $\mathbf{v}$-预测 | 余弦路径上的 $\mathbf{v}$ | 两者皆可 | :numref:`sec_diffusion-gaussian-paths`、:numref:`sec_diffusion-design-space` |

<!--en:7a36f1cc-->
| EDM | 按噪声水平重缩放的 VE 路径干净点 | 概率流 ODE 的二阶求解器 | :numref:`sec_diffusion-samplers`、:numref:`sec_diffusion-design-space` |

<!--en:c622172e-->
在 :numref:`sec_diffusion-images` 中，我们将从二维平面迈向 $28 \times 28$ 图像——那里没有精确真值先知，且每次函数求值都需要执行一次卷积 U-Net 前向传播。

<!--en:30ac03ff-->
## 小结

<!--en:5d8ea303-->
边缘速度 $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \mid \mathbf{x}_t = \mathbf{x}]$ 与边缘密度 $p_t$ 共同满足连续性方程 $\partial_t p_t + \nabla \cdot (p_t \mathbf{u}_t) = 0$，因此将概率流 ODE $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 从 $t = 1$ 积分至 $t = 0$ 即可在保持模式权重的前提下把 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 输运至 $p_0$。虽然从 $t = 1$ 到 $t = 0$ 的单步 Euler 更新会把所有起点坍缩至数据均值 $\mathbb{E}[\mathbf{x}_0]$，但在重缩放坐标 $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ 与 $\bar\sigma = \sigma_t/\alpha_t$ 下，每条高斯路径都化为同一个 ODE $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$，其 Euler 步写作 $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$。在步方差 $\beta$ 的一阶近似下，DDPM 的随机祖先步分解为这一概率流 Euler 步加上 $p_t$ 上的一步 Langevin 更新，对应于 Anderson 反向时间 SDE 的 Euler–Maruyama 离散化。

<!--en:2294243a-->
## 练习

<!--en:0c014eac-->
1. **两种坐标系下的一步更新**。
    1. 在线性路径上，证明步 $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$ 等于 $t$ 中的 Euler 步 $\mathbf{x}_t - (t - s)\, \mathbf{u}_t(\mathbf{x}_t)$。
    1. 设数据为单个点 $\mathbf{x}_0 = \mathbf{0}$，路径为任意高斯路径。证明 $\hat{\boldsymbol\epsilon} = \mathbf{x}/\sigma_t$，经过 $\mathbf{x}_t$ 的精确轨迹为 $\mathbf{x}_s = (\sigma_s/\sigma_t)\, \mathbf{x}_t$，且（a）中的更新步对任意 $s < t$ 都精确贴合该轨迹。
    1. 在 VP 路径上，该单点数据的边缘速度为 $\mathbf{u}_t(\mathbf{x}) = (\dot\sigma_t/\sigma_t)\, \mathbf{x}$，其中 $d\sigma_t^2/dt = \beta(t)\, \alpha_t^2$ 且 $\beta(t) = 0.1 + 19.9\, t$。从 $t = 0.5$（$\alpha_t \approx 0.28$，$\sigma_t \approx 0.96$）迈一步到 $s = 0.1$（$\sigma_s \approx 0.32$）。$t$ 中的 Euler 步将 $\mathbf{x}$ 乘以什么因子？正确因子应是多少？这对少步采样器应采用的坐标系有何启示？
   :exlabel:`ex_integration-coordinates`

<!--en:ef6c7b02-->
1. **高斯数据上的一阶祖先步**。● 设数据服从 $\mathcal{N}(\mathbf{0}, v_0 \mathbf{I})$，从而在 VP 路径上 $p_t = \mathcal{N}(\mathbf{0}, v_t \mathbf{I})$，其中 $v_t = \alpha_t^2 v_0 + \sigma_t^2$。
    1. 证明以精确分数与 $\beta = 1 - \alpha_t^2/\alpha_s^2$ 执行从 $t$ 到 $s$ 的一步祖先更新 :eqref:`eq_diffusion-ancestral-score` 将 $p_t$ 映射为 $\mathcal{N}\big(\mathbf{0}, (v_s + \delta)\mathbf{I}\big)$，其中 $\delta = \beta^2 (1/v_t - 1)/(1 - \beta)$。
    1. 对何种数据该步精确无误？对于比标准高斯更窄的数据（如混合分布的一个分量 $v_0 = 0.25$），所得方差偏大还是偏小？
    1. 当把网格加密至步数翻倍、每步 $\beta$ 减半时，整条链累积的误差如何变化？
   :exlabel:`ex_gaussian-paths-ancestral-first-order`

<!--en:62048611-->
1. **步长与高斯逆转**。● 祖先链采用高斯转移，这仅在小步长下合理。本题度量步长需要多小。记 $\sigma_{t|s}^2 = \sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ 为 $s$ 到 $t > s$ 前向步的方差。
    1. 证明精确逆转是混合分布 $q(\mathbf{x}_s \mid \mathbf{x}_t) = \mathbb{E}_{\mathbf{x}_0 \mid \mathbf{x}_t}\big[q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)\big]$，其协方差为 $\tau^2 \mathbf{I} + c^2\, \textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$，其中 $\tau^2 = \sigma_{t|s}^2 \sigma_s^2/\sigma_t^2$ 是 $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 的方差，$c = \alpha_s \sigma_{t|s}^2/\sigma_t^2$ 是其均值中 $\mathbf{x}_0$ 的系数。
    1. 设一维数据以等概率取值 $\pm 1$，且 $x_t = 0$。证明逆转是 $\mathcal{N}(\pm c, \tau^2)$ 的等权混合，它恰在 $\zeta^2 = c^2/\tau^2$ 大于 1 时呈双峰，且 $\zeta^2 = \alpha_s^2 \sigma_{t|s}^2 / (\sigma_t^2 \sigma_s^2)$。随着步长 $t - s$ 缩小，$\zeta$ 如何收缩？
    1. 在 VP 路径上计算从 $t = 0.5$ 到 $s = 0.495$、$0.45$ 与 $0.3$，以及从 $t = 0.3$ 一步到 $s = 0$ 的 $\zeta$。哪些逆转是双峰的？在最后一种情形下，带最优均值的高斯转移在 $x_t = 0$ 处产出什么，而它本应产出什么？
   :exlabel:`ex_gaussian-paths-gaussian-reversal`

<!--en:b637d11e-->
1. [code] **定型时间**。● 样本沿路径行至何处决定其所属模式？:citet:`Biroli.Bonnaire.deBortoli.ea.2024` 通过克隆实验度量这一时刻：从 $p_t$ 的一个点出发，用独立噪声运行两条逆向链副本，记录它们是否落入同一模式。
    1. 抽取 $2{,}000$ 个干净点，在 VP 路径的 $t = 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1$ 处加噪至 $\mathbf{x}_t$，从每个点各运行两份 `ancestral_sample(pred_eps, x_t, vp, steps, t_start=t)`（步数约 $200\, t$）。绘制终点具有相同最近均值的点对占比 $\varphi(t)$ 曲线。当 $t \to 1$ 时 $\varphi$ 趋近何值，为什么？
    1. 设 $\Lambda$ 为数据协方差的最大特征值。Biroli 等人将分化时间定义为 $\alpha_t^2 \Lambda = 1$——此时沿第一主方向的信号不再主导噪声。为混合分布计算该时刻，并与你的曲线以及 :numref:`sec_diffusion-gaussian-paths` 中由粗尺度决定模式权重的退火阶梯作对比。（:numref:`sec_mdl-flow-matching-transport` 的练习 :exref:`ex_mdl-flow-matching-transport-late-decisions` 与 :numref:`sec_mdl-fokker-planck-probability-flow` 的练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` 在一维双峰情形下解析推导了同一问题。）
   :exlabel:`ex_gaussian-paths-commitment-time`

<!--en:f35e681c-->
1. **相同信噪比，相同概率流**。● 设两条高斯路径的系数满足 $\alpha^B_t = c_t\, \alpha^A_t$ 与 $\sigma^B_t = c_t\, \sigma^A_t$（$c_t$ 为光滑正函数），从而在每个时刻具有相同的对数信噪比。
    1. 证明 $p^B_t(\mathbf{y}) = c_t^{-d}\, p^A_t(\mathbf{y}/c_t)$。利用 :numref:`sec_diffusion-gaussian-paths` 的分数–速度恒等式 $\mathbf{u}_t(\mathbf{x}) = (\dot\alpha_t/\alpha_t)\, \mathbf{x} - \big(\sigma_t \dot\sigma_t - \sigma_t^2 \dot\alpha_t/\alpha_t\big) \nabla \log p_t(\mathbf{x})$，证明 $\mathbf{u}^B_t(\mathbf{y}) = (\dot c_t / c_t)\, \mathbf{y} + c_t\, \mathbf{u}^A_t(\mathbf{y}/c_t)$，从而得出概率流 ODE 的轨迹满足 $\mathbf{y}_t = c_t\, \mathbf{x}_t$。
    1. 设 $\tau(t)$ 单调递增。证明路径 $p_{\tau(t)}$ 由速度场 $\dot\tau(t)\, \mathbf{u}_{\tau(t)}$ 生成，且与 $\mathbf{u}$ 具有相同轨迹。
    1. 求时间变换 $\tau(t)$，使余弦路径 $(\cos\frac{\pi\tau}{2}, \sin\frac{\pi\tau}{2})$ 在时刻 $\tau(t)$ 具有线性路径在时刻 $t$ 的对数信噪比，并证明 $c_t = 1/\sqrt{(1 - t)^2 + t^2}$。沿路径何处重缩放幅度最大？
    1. 余弦路径的概率流 ODE 对服从 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 的数据做什么，为什么？线性路径的概率流 ODE 对同一数据又做什么？
   :exlabel:`ex_gaussian-paths-same-ratio-same-flow`

<!--en:709ed053-->
[讨论](https://d2l.discourse.group/t/36889)

<!--en:b17891ec-->
反向时间积分：ODE 与祖先链<br>**连续性方程 · 概率流 ODE · Euler 步与数据均值 · 路径无关坐标 · 祖先链与逆向 SDE**

<!--en:acdd0d69-->
::: {.slide title="为何沿速度场积分能恢复模式权重"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:28a851ed-->
- **固定水平 Langevin 失效**：局部分数 $\nabla\log p(\mathbf{x})$ 一旦抵达 $p$ 可维持其平稳，但无法在分隔模式的 $10\text{--}12$ 奈特深谷间提供全局通量。

<!--en:e9eb191e-->
- **从已知先验连续输运**：反向时间积分将已知先验 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 沿 $p_t$ 连续输运至 $p_0$。

<!--en:d51d7799-->
- **概率质量守恒**：由于轨迹既不凭空产生也不凭空消失，落入模式 $k$ 的高斯起点比例严格等于 $\pi_k$。

<!--en:98b92a54-->
::: {.slide title="两个训练好的预测器与精确真值先知"}

<!--en:5e7332f1-->
[实验设置]{.kicker}

<!--en:29220287-->
为分离离散化误差与神经网络近似误差，将两个训练好的 `TimeMLP(256, 3)` 模型与精确混合 `oracle` 对比：

<!--en:78aeab7a-->
- **线性路径速度网络（`ema_v`）**：沿 $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 在 $\boldsymbol\epsilon - \mathbf{x}_0$ 上训练，达到理论速度下界（$\approx 4.91$）。

<!--en:e7103092-->
- **VP 路径噪声网络（`ema_eps`）**：沿保方差调度在 $\boldsymbol\epsilon$ 上训练，达到理论噪声下界（$\approx 0.54$）。

<!--en:578bde99-->
- **精确后验先知（`oracle`）**：在任意 $(\mathbf{x}, \alpha_t, \sigma_t)$ 处计算闭式混合后验均值 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$。

<!--en:81bee7cd-->
::: {.slide title="质量守恒与连续性方程"}

<!--en:5ebecffe-->
[概率输运]{.kicker}

<!--en:18c20a3a-->
- **质量通量向量 $\mathbf{J}_t = p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})$**：度量单位时间穿过单位面积的概率质量；其负散度即密度增长速率。

<!--en:8cd80059-->
- **精确边缘输运定理**：若 $(p_t, \mathbf{u}_t)$ 满足连续性方程，则从 $\mathbf{x}_1 \sim p_1$ 出发并按 $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 演化的粒子在所有 $t \in [0, 1]$ 均具有精确边缘密度 $\mathbf{x}_t \sim p_t$。

<!--en:5a7e8b25-->
::: {.slide title="证明：边缘速度满足连续性方程"}

<!--en:bd547dcc-->
[从条件点云到边缘密度]{.kicker}

<!--en:5476d0df-->
- **第 1 步：条件守恒**：对每个固定 $\mathbf{x}_0$，高斯点云 $p_t(\mathbf{x} \mid \mathbf{x}_0)$ 满足 $\partial_t p_t(\mathbf{x} \mid \mathbf{x}_0) = -\nabla \cdot \big(p_t(\mathbf{x} \mid \mathbf{x}_0)\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big)$。

<!--en:12a5ca55-->
- **第 2 步：贝叶斯法则求平均**：利用 $p(\mathbf{x}_0)p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ 将 $p_t(\mathbf{x})$ 提出期望外，由线性性即得 $\partial_t p_t = -\nabla \cdot (p_t\mathbf{u}_t)$。

<!--en:c0ff42dd-->
::: {.slide title="为何 ODE 轨迹永不交叉条件直线"}

<!--en:239731d1-->
[概率流 ODE 的几何结构]{.kicker}

<!--en:d7717dce-->
- **条件直线处处相交**：不同模式的直线连线 $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 在 $\mathbb{R}^d \times (0, 1)$ 中交错纵横。

<!--en:9da3e09a-->
- **边缘 ODE 轨迹永不相交**：因 $\mathbf{u}_t(\mathbf{x})$ 为每个 $(\mathbf{x}, t)$ 指定唯一速度向量，Picard–Lindelöf 唯一性使轨迹在交点处弯曲绕行，形成光滑双射 $\mathcal{N}(\mathbf{0}, \mathbf{I}) \leftrightarrow p_0$。

<!--en:fc540905-->
::: {.slide title="Euler 法与单步均值坍缩"}

<!--en:f8432f18-->
[离散化概率流 ODE]{.kicker}

<!--en:183fe896-->
- **Euler 离散化**：跨 $K$ 步执行 $\mathbf{x}_{t_{k-1}} = \mathbf{x}_{t_k} - \frac{1}{K}\mathbf{u}_{t_k}(\mathbf{x}_{t_k})$。

<!--en:c60ce480-->
- **为何一般数据上 $K = 1$ 会坍缩**：在 $t = 1$ 处，$\mathbf{x}_1 = \boldsymbol\epsilon$ 与 $\mathbf{x}_0$ 独立，因此后验均值即全局数据均值 $\mathbb{E}[\mathbf{x}_0]$，单步 Euler 跳跃将**每个起点**都送往 $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$。

<!--en:ab9a783f-->
::: {.slide title="追踪五个起点在 1、10 与 100 步 Euler 下的轨迹"}

<!--en:c3906c83-->
[精确速度场轨迹]{.kicker}

<!--en:fc7bd0f5-->
从五个固定初始点——原点 $(0, 0)$ 与 $(\pm 1.5, 0), (0, \pm 1.5)$——对精确混合场 `mix.velocity` 积分，直观展示多步曲率如何划分先验空间：

<!--en:5ffa2c6d-->
- **1 步**：全部五个起点无一例外地坍缩到模式间空白谷底的 $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$。

<!--en:cc9c734c-->
- **10 步对比 100 步**：到 10 步时，每条轨迹都已归属某个模式（距 100 步终点在 $\approx 0.2$ 以内，略微偏向全局均值）。

<!--en:8f664d33-->
- **质量守恒的吸引域**：五个起点中的三个（含原点）流入最重模式（$(-2.5, -1.5)$ 处 $\pi_1 = 0.5$），$(1.5, 0)$ 流入模式 2，$(0, 1.5)$ 流入模式 3。

<!--en:d7075b8c-->
::: {.slide title="路径无关坐标：除以 α_t 重缩放"}

<!--en:8278fb79-->
[跨调度统一 ODE 积分]{.kicker}

<!--en:ba7a3e65-->
- **通用 VE 坐标（Karras 等，2022）**：将 $\mathbf{x}_t$ 除以 $\alpha_t$ 并定义噪声比 $\bar\sigma_t = \sigma_t/\alpha_t = e^{-\lambda_t/2}$，可吸收线性漂移，使每条路径均服从 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$。

<!--en:23682afb-->
- **路径无关 Euler 更新（= $\eta = 0$ 时的 DDIM）**：从 $\bar\sigma_t$ 迈至 $\bar\sigma_s$ 再乘以 $\alpha_s$，即得 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$。

<!--en:beb70719-->
::: {.slide title="实现路径无关 ODE 采样"}

<!--en:9e22d402-->
[通用预测器与 Euler 循环]{.kicker}

<!--en:f9e034f5-->
将 `make_pred`（在匹配的对数信噪比处把任意网络输出映射为 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$）与 `ode_sample` 配对，即可让任意求解器在任意调度上积分任意训练好的模型：

<!--en:e33a1273-->
- **处理纯噪声（$\alpha_1 = 0, \bar\sigma_1 = \infty$）**：在线性路径的 $t = 1$ 处，$\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ 为无穷大，但更新式 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ 仅需在 $(\mathbf{x}_1, \alpha_1 = 0, \sigma_1 = 1)$ 处求值的 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$。

<!--en:9ba36eb3-->
- **为何噪声模型需要 $\alpha_1 > 0$**：因 `'eps'` 经 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$ 还原干净点，无法在 $\alpha_1 = 0$ 处启动；在 VP 路径上，$\alpha_1 \approx 0.007 > 0$。

<!--en:0f6ba40c-->
- **线性路径上的等价性**：代入 $\alpha_s = 1 - s$ 与 $\sigma_s = s$ 得 $\mathbf{x}_s = (1 - s)\hat{\mathbf{x}}_0 + s\hat{\boldsymbol\epsilon} = \mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$，与 $t$ 中的显式 Euler 完全一致。

<!--en:434a9f80-->
- **单点数据上的精确性**：不同于 VP 路径上 $t$ 中的 Euler 法，$\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ 在任意步长下积分单点数据均零离散化误差。

<!--en:0cf4e516-->
::: {.slide title="在 1、10、100 步下采样学得的速度场"}

<!--en:4c78025d-->
[实证 ODE 收敛性]{.kicker}

<!--en:2ca2669f-->
从 $2{,}000$ 个高斯起点在训练好的线性速度网络 `ema_v` 上运行 `ode_sample`，展示离散化误差随 $K$ 增大的消退过程：

<!--en:31673eb0-->
::: {.slide title="区分离散化误差与网络误差"}

<!--en:a90dec1f-->
[剖析 10 步与 100 步运行]{.kicker}

<!--en:07c50e5b-->
- **10 步 Euler（训练 MLP 对比精确先知）**：两者均收窄类内散布（$0.45$ 与 $0.46$ 对比真实数据的 $0.48\text{--}0.49$），说明收窄源于求解器离散化而非网络误差；离群点从真实数据的 $1.1\text{--}1.5\%$ 升至 $\approx 3\%$（网络）与 $2\text{--}3\%$（先知）。

<!--en:47e7cf2d-->
- **100 步 Euler**：在抽样误差内匹配真实数据的模式权重、散布度（$0.48$）与离群比例（$\approx 1.3\%$）。

<!--en:9d392751-->
::: {.slide title="DDPM 祖先采样：一阶分解"}

<!--en:29f6544b-->
[随机逆向马尔可夫链]{.kicker}

<!--en:bd265ff0-->
- **一阶展开（$1/\sqrt{1-\beta} \approx 1 + \beta/2$）**：拆分 DDPM 逆向步的漂移项，揭示出两项同步更新。

<!--en:32226540-->
- **结构洞见**：每步祖先采样等于 **1 步概率流 ODE Euler 更新**（输运 $p_t \to p_s$）加上 **1 步 Langevin MCMC 更新**（抑制离群漂移误差）。

<!--en:72ff9031-->
::: {.slide title="连续时间：逆向 SDE 与概率流 ODE"}

<!--en:858e602e-->
[Anderson 时间反演定理（1982）]{.kicker}

<!--en:a36fd7ae-->
- **反向时间 SDE（随机）**：由 DDPM 祖先链离散化；新鲜布朗噪声 $g(t)\,d\bar{\mathbf{W}}$ 持续混合轨迹并抑制分数误差。

<!--en:70b7777f-->
- **概率流 ODE（确定性）**：去掉 $g\,d\bar{\mathbf{W}}$ 并将分数项减半（$g^2 \to \frac{1}{2}g^2$），定义共享完全相同边缘分布 $p_t(\mathbf{x})$ 的可逆双射 $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$。

<!--en:98e69a0e-->
::: {.slide title="配对基准：20,000 个起点对比精确真值先知"}

<!--en:f8a88645-->
[祖先链对比概率流 ODE]{.kicker}

<!--en:d2bf15aa-->
从 $20{,}000$ 个共享高斯起点 $\mathbf{x}_1$ 出发运行 $200$ 步祖先采样（VP 上的 `ema_eps`）与 $100$ 步 Euler ODE（线性路径上的 `ema_v`），并以相同起点与相同注入噪声的精确 `oracle` 运行配对对照：

<!--en:bf6d6c11-->
::: {.slide title="混合分布上 ODE 与祖先采样器对比"}

<!--en:5c0bad45-->
[解读 20,000 样本实验]{.kicker}

<!--en:fbc777c4-->
在 $N = 20{,}000$ 个样本下，模式权重的二项标准误为 $\sqrt{w(1-w)/N} \approx 0.0035$，足以对分布精度做严格检验：

<!--en:61dff380-->
- **与精确先知的模式分歧低于 1%**：在 $20{,}000$ 个起点中的 $99.5\%$ 至 $99.8\%$ 上，训练神经网络与精确解析后验均值将轨迹送入了**完全相同的模式**。

<!--en:bfbca854-->
- **模式权重落入抽样误差内**：200 步祖先链与 100 步 Euler ODE 均在 $\le 0.004$（$\approx 1\,\mathrm{SE}$）内匹配先知的模式权重，类内散布差距在 $0.01$ 以内，离群比例 $\approx 1.1\%$。

<!--en:37500ae2-->
- **确定性映射对比随机校正**：ODE 将每个初始 $\mathbf{x}_1$ 确定性地映射到唯一 $\mathbf{x}_0$（支持 §{sec_diffusion-samplers} 中的反演与潜在空间插值），而祖先链在每步注入 Langevin 噪声。

<!--en:aef88098-->
::: {.slide title="综合：第 §{num:chap_diffusion} 章的生成模型"}

<!--en:52fa418b-->
[统一路径、目标与采样器]{.kicker}

<!--en:0d4afdef-->
文献中每个扩散与流匹配模型都由三个模块化选择唯一确定——前向路径、回归目标与逆向积分器：

<!--en:ffcd8459-->
| 模型家族 | 前向路径 | 训练目标 | 逆向采样器 | 所在节 |

<!--en:aad6e6bc-->
| **单水平 DSM** | 固定平滑 $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$ | 分数 $-\boldsymbol\epsilon/\sigma$ | 固定 $\sigma$ Langevin MCMC | §{sec_diffusion-denoising} |

<!--en:93922094-->
| **NCSN**（Song 与 Ermon，2019） | 几何 VE 阶梯 $\tilde\sigma_i$ | 分数 $-\boldsymbol\epsilon/\tilde\sigma_i$（权重 $\tilde\sigma_i^2$） | 退火 Langevin 阶梯 | §{sec_diffusion-gaussian-paths} |

<!--en:b77bb6a7-->
| **DDPM**（Ho 等，2020） | 线性 $\beta$ VP（$\alpha_t^2 + \sigma_t^2 = 1$） | 噪声 $\boldsymbol\epsilon$ | 祖先链（逆向 SDE） | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-integration} |

<!--en:8c841b56-->
| **流匹配 / 矫正流** | 线性 $(1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | 速度 $\boldsymbol\epsilon - \mathbf{x}_0$ | 概率流 ODE 上的 Euler / Heun | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-samplers} |

<!--en:e0f5b193-->
| **$\mathbf{v}$-预测**（Salimans 与 Ho） | 余弦 VP（$\cos\frac{\pi t}{2}, \sin\frac{\pi t}{2}$） | 角速度 $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | ODE 或祖先采样器 | §{sec_diffusion-gaussian-paths}、§{sec_diffusion-design-space} |

<!--en:9174e2c5-->
| **EDM**（Karras 等，2022） | VE 坐标 $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon$ | 经预条件的干净点 $\hat{\mathbf{x}}_0$ | $\bar\sigma^{1/\rho}$ 网格上的二阶 Heun | §{sec_diffusion-samplers}–§{num:sec_diffusion-design-space} |

<!--en:c2d81b72-->
::: {.slide title="概念自测：输运、Euler 步与 SDE 拆分"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:99f18c36-->
自测对反向时间积分与采样器机制的理解：

<!--en:763156f3-->
1. **从纯噪声出发的单步 Euler**：在均值 $(-2.5, -1.5)$、$(2.5, -1.5)$、$(0, 2.5)$、权重 $(0.5, 0.3, 0.2)$ 的三峰混合分布上，单步 Euler 更新 $\mathbf{x}_0 = \mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1)$ 会将任意初始点 $\mathbf{x}_1$ 送往何处？

<!--en:277552ed-->
2. **纯噪声附近的误差放大**：在线性路径上，$\hat{\mathbf{x}}_0 = (\mathbf{x}_t - t\hat{\boldsymbol\epsilon})/(1 - t)$。若噪声预测器 $\hat{\boldsymbol\epsilon}$ 在 $t = 0.95$ 处有误差 $\boldsymbol\delta$，由此引起的速度 $\mathbf{u}_t = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$ 误差有多大？

<!--en:e37075dc-->
3. **为何逆向 SDE 与概率流 ODE 共享边缘分布**：逆向 SDE 与概率流 ODE 的反向步相差哪一项？为何该项不改变 $p_t$？

<!--en:557b98b6-->
**答案**：

<!--en:a0401291-->
1. 由于 $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$，每个起点 $\mathbf{x}_1$ 都坍缩到全局数据均值 $\mathbb{E}[\mathbf{x}_0] = 0.5(-2.5, -1.5) + 0.3(2.5, -1.5) + 0.2(0, 2.5) = \mathbf{(-0.50, -0.70)}$。

<!--en:1cd57152-->
2. 由于 $\mathbf{u}_t = (\hat{\boldsymbol\epsilon} - \mathbf{x}_t)/(1 - t)$，$\hat{\boldsymbol\epsilon}$ 中的误差 $\boldsymbol\delta$ 被放大 $1/(1 - t) = 1/0.05 = \mathbf{20\times}$（即 $\mathbf{20\,\boldsymbol\delta}$），并在 $t = 1$（$\alpha_1 = 0$）处发散。

<!--en:e3350239-->
3. 二者的反向步相差 $\frac{1}{2}g(t)^2\nabla \log p_t(\mathbf{x})\,\Delta t + g(t)\sqrt{\Delta t}\,\mathbf{z}$，这是步长 $h = g(t)^2\Delta t$ 的无穷小 **Langevin 步**，其平稳分布正是 $p_t$。

<!--en:4ef7ab1b-->
::: {.slide title="小结：反向时间积分机制"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:90706fd0-->
| 概念 / 采样器 | 数学方程 | 结构保证 | 实践表现 |

<!--en:1768ccc8-->
| **连续性方程** | $\partial_t p_t = -\nabla \cdot (p_t \mathbf{u}_t)$ | 守恒总概率质量 | 保证 $\mathbf{u}_t = \mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t]$ 恢复精确模式权重 |

<!--en:b5b44c7a-->
| **概率流 ODE** | $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$（$t: 1 \to 0$） | 光滑确定性双射 $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ | 可复现样本、潜在编码与精确似然 |

<!--en:c9604a8b-->
| **单步 Euler 坍缩** | $\mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1) = \mathbb{E}[\mathbf{x}_0]$ | $t = 1$ 处切线指向先验均值 | 所有起点坍缩至 $\mathbb{E}[\mathbf{x}_0]$；弯曲路径需 $\ge 10$ 步 |

<!--en:2733e331-->
| **重缩放 VE 坐标** | $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t, \;\bar\sigma = \sigma_t/\alpha_t$ | 任意路径上均有 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ | Euler 步 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$（= $\eta = 0$ 时的 DDIM） |

<!--en:e223fbf7-->
| **DDPM 祖先步** | $\frac{\mathbf{x}_t + \beta\nabla \log p_t}{\sqrt{1-\beta}} + \sqrt{\beta}\mathbf{z}$ | $= \text{Flow ODE Euler step} + \text{Langevin step}$ | 离散化 Anderson 逆向 SDE；抑制漂移误差 |
