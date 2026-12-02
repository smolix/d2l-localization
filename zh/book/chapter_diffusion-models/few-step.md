<!--en:5b1cad36-->
# 少步生成

<!--en:1c229abd-->
扩散模型通过反复调用网络生成样本。:numref:`sec_diffusion-samplers` 中的采样器将祖先链的一千次调用降至约五十次，:numref:`sec_diffusion-latent` 中的潜在模型降低了每次调用的开销，但五十次终究仍是五十次，而 GAN（:numref:`chap_gans`）的生成器只需一次。为何不能直接迈一大步？单步大跨步会失败，且并非因为网络不够好：即便使用精确速度场，概率流 ODE 的单步 Euler 更新也会把每个起点都送往数据均值（:numref:`sec_diffusion-integration`）。对于三团高斯混合分布，该均值落在三团之间的空区，那里根本没有数据。

<!--en:850f78ed-->
速度告诉采样器该往哪走，而单步生成需要知道终点在哪里。因此我们让网络直接学习 ODE 的解而非其右端项——即把某一时刻的点映射到其轨迹在更早时刻所在位置的映射。:citet:`Song.Dhariwal.Chen.ea.2023` 通过将训练好的扩散模型（*教师*）蒸馏到新网络（*学生*）中学习直达数据的跳跃，并将学生称为*一致性模型*。:citet:`Geng.Deng.Bai.ea.2025` 则仅凭数据学习跨越任意区间的跳跃，称该方法为 *MeanFlow*。训练依然是单网络回归，且相同噪声始终产出相同样本，因此学生可以逐图与教师对照。:numref:`sec_gan_beyond` 改用评判器训练单步生成器，我们将在本节末尾回到那条路线。首先我们观察一至数步 Euler 更新究竟错在哪里，再为两种流映射方法推导统一损失，并在贯穿示例与 Fashion-MNIST 上训练学生模型。

<!--en:521b2d3b-->
## 大步长 Euler 更新

<!--en:a9700a6f-->
在精确向量场上，大步长 Euler 更新只犯一种错：轨迹已经弯曲，它却仍沿切线直行。在 $t = 1$ 处这一误差达到顶峰：从每个起点出发的速度都指向数据均值，步长为 1 的一步直接落到那里（:numref:`sec_diffusion-integration`）。后续步骤从已开始归属某个模式的点出发，瞄得更准，但每一步仍会横切曲线。

<!--en:4d26998e-->
### 精确向量场上的 Euler 步

<!--en:54548251-->
:numref:`sec_diffusion-integration` 展示了 1 步、10 步与 100 步；2 步与 4 步表现如何？`mix.velocity` 计算混合分布的精确速度场，`d2l.make_pred` 将其封装为供 `d2l.ode_sample` 积分的预测器，我们从相同的 20,000 个高斯起点出发运行 1、2、4 与 10 步 Euler 法。2 步与 4 步两行正是本节学生模型必须击败的基线。

<!--en:1fe83372-->
1 步将所有样本都送到均值 $(-0.5, -0.7)$，被 `summary` 计为离群点并归给最近的模式（最重模式），因此权重为 1/0/0。2 步到达了三个模式，却在模式间留下约四分之一的离群样本，且权重偏移为约 0.64/0.22/0.14（而非 0.5/0.3/0.2）：前半步依然瞄向距最重模式最近的均值，使该模式占了便宜。4 步仍留下约 6.5% 离群样本，10 步留下约 2%（真实数据本身约 1%）。在精确向量场上，这些超额部分全由步长误差造成。

<!--en:e53c3e6a-->
### 重流（Reflow）

<!--en:f9300b8c-->
轨迹究竟为何会弯曲？每个训练样本用一条直线段连接数据点与独立抽取的噪声向量，但不同样本的线段彼此交叉。在交叉处，边缘速度场对各方向取平均，而永不相交的 ODE 轨迹被迫相互绕行弯曲（:numref:`sec_mdl-rectified-flow`）。曲率源于噪声与数据的配对方式，而非损失函数。

<!--en:2dce239f-->
*重流*（Reflow）:cite:`Liu.Gong.Liu.2022` 改变了配对方式：将每个噪声向量与训练好的模型从该噪声出发抵达的样本配对，再在这些新配对上重新训练网络。每条新线段都是旧模型单条轨迹的弦；既然旧轨迹永不相交，它们的弦也极少相交。:numref:`subsec_mdl-reflow` 证明，用精确场执行重流保持数据分布且永不增加输运代价，在双月数据上重流模型的单步 Euler 即可媲美原模型的多步积分。

<!--en:b6af0b58-->
但使用训练好的向量场会削弱这一保证。新配对终止于模型样本而非真实数据，因此重流模型继承了原模型的全部误差：在双月数据上它原样复现原模型样本及其瑕疵（:numref:`subsec_mdl-reflow`），图像模型同样会传递样本缺陷。每一轮重流还需完整重训一次，而且 :citet:`Liu.Gong.Liu.2022` 最佳的单步结果仍来自对重流模型做蒸馏。本节其余部分改为改变网络输出，而非改变数据配对。

<!--en:a37a065d-->
## 流映射

<!--en:40ace210-->
速度模型指明轨迹此刻的朝向；流映射直接给出轨迹抵达的位置。

<!--en:269eef68-->
### 速度的积分

<!--en:1c48246f-->
从时刻 $t$ 的点 $\mathbf{x}$ 出发，将概率流 ODE $d\mathbf{x}_\tau / d\tau = \mathbf{u}_\tau(\mathbf{x}_\tau)$ 反向运行至更早的时刻 $s \leq t$，所抵达的点称为*流映射* $\Phi_{t \to s}(\mathbf{x})$。对关于 $\mathbf{x}$ 满足 Lipschitz 条件的场，精确流映射是双射（:numref:`sec_mdl-vector-fields-trajectories`），我们想要的采样器正是 $\Phi_{1 \to 0}$。

<!--en:55ce71ad-->
沿经过 $\mathbf{x}_t$ 的轨迹 $\mathbf{x}_\tau$ 对 ODE 积分，可将流映射写成位移形式：

<!--en:3c363139-->
其中 $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ 是轨迹在两时刻之间的*平均速度*。Euler 法用起点速度 $\mathbf{u}_t(\mathbf{x}_t)$ 替代它，误差随步长增长（:numref:`sec_mdl-euler-runge-kutta`）。在零长度区间上两者重合，$\bar{\mathbf{u}}(\mathbf{x}, t, t) = \mathbf{u}_t(\mathbf{x})$，因此学习 $\bar{\mathbf{u}}$ 的网络只是多了一个终点时间输入的速度模型。

<!--en:332f2d8a-->
最简情形展示了平均速度知道哪些瞬时速度不知道的信息。设一维数据服从均值 $m$、标准差 $\varsigma$ 的高斯分布，则 $x_t$ 服从均值 $(1 - t)\, m$、标准差 $k_t = \sqrt{(1 - t)^2 \varsigma^2 + t^2}$ 的高斯分布。一维轨迹无法彼此超越，因此流保持每个点的分位数；对高斯分布，分位数由标准化位置 $(x - (1 - t) m) / k_t$ 唯一确定，于是流映射是仿射的：

<!--en:230810bd-->
取 $m = 2$、$\varsigma = 0.5$ 时，完整跳跃 $\Phi_{1 \to 0}(x) = 2 + 0.5\, x$ 将标准高斯噪声送往数据 $\mathcal{N}(2, 0.5^2)$，对应平均速度 $\bar{u}(x, 0, 1) = 0.5\, x - 2$。起点处的瞬时速度则是 $u_1(x) = x - 2$，其单步 Euler 对每个 $x$ 都返回 2。平均速度仅去除了一半噪声，因为另一半噪声的散布必须留作数据的散布。

<!--en:2feb08c7-->
既然无人能直接提供 $\Phi$ 的真值，网络如何学到它？办法是把唯有真实流映射才满足的恒等式转化为损失函数。沿轨迹移动起止两时刻有三种方式，各自对应一条恒等式（:numref:`fig_diffusion-flow-map`）。设 $\mathbf{x}_\tau$ 为时刻 $t$ 经过 $\mathbf{x}$ 的轨迹，且 $s \leq r \leq t$。

<!--en:30435d4c-->
*复合*（compositional）恒等式表明两段跳跃合为一段：$\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x})) = \Phi_{t \to s}(\mathbf{x})$。基于它的损失无需任何导数，只需在中间时刻评估模型，但目标精度受限于所拼接短跳的精度。渐进蒸馏 :cite:`Salimans.Ho.2022` 与快捷模型（shortcut models）:cite:`Frans.Hafner.Levine.ea.2025` 均采用这一恒等式。

<!--en:c9cf5b9f-->
*拉格朗日*（Lagrangian）恒等式固定起点、移动终点。映射点随场如粒子般运动：$\partial_s \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$。基于它的损失需要跳跃落点处的速度；而训练样本只在自身的 $\mathbf{x}_t$ 处给出条件速度，因此必须由教师或流映射自身提供落点速度（练习 :exref:`ex_few-step-lagrangian`）。

<!--en:843e9b63-->
*欧拉*（Eulerian）恒等式固定终点、沿轨迹滑动起点——同一条轨迹上的每个点都映射到同一终点：

<!--en:f41aab77-->
基于它的损失需要一次雅可比–向量积与起点处的速度（训练样本恰好在起点有条件速度），且目标仅涉及单个时间对，无需中间时刻也无需步长。

<!--en:e4d43372-->
在高斯算例中，三条恒等式皆可手算验证：比值 $k_s / k_t$ 满足复合律；随 $s$ 追踪 $\Phi_{t \to s}(x)$ 时其标准化位置不变，因而沿流运动；且标准化位置沿整条轨迹恒定。

<!--en:e2ccd38d-->
![流映射。左：一维双峰高斯混合分布的概率流 ODE 轨迹，从顶部 $t = 1$ 的噪声到底部 $t = 0$ 的数据；从 $(\mathbf{x}_t, t)$ 到 $(\mathbf{x}_s, s)$ 的弦即流映射的一次跳跃。右（单条轨迹上）：经由 $r$ 的两跳合为一跳（复合）；起点固定于 $t$ 而终点移动（拉格朗日）；终点固定于 $s$ 而起点移动（欧拉）。](../img/mdl-diffusion-flow-map.svg)

<!--en:2324de23-->
连同 $s = t$ 处的边界条件（映射为恒等映射且关于 $s$ 的斜率为瞬时速度），每条恒等式都唯一确定流映射。它们的区别仅在于损失需计算什么：复合最简单；欧拉恒等式则是唯一既不需要中间时刻、也不需要落点速度的恒等式，代价是一次雅可比–向量积。一致性模型与 MeanFlow 均采用欧拉恒等式；:citet:`Boffi.Albergo.VandenEijnden.2025` 正是按所施加的恒等式对少步方法加以分类。

<!--en:b6303e1c-->
### 一致性模型

<!--en:0dd99107-->
最早的流映射方法只保留直达数据的跳跃。*一致性模型* :cite:`Song.Dhariwal.Chen.ea.2023` 是一个在任意时刻输出 $\Phi_{t \to 0}(\mathbf{x})$ 的网络 $f(\mathbf{x}, t)$。其训练条件要求输入沿轨迹移动时输出保持不变，即 $\frac{d}{dt} f(\mathbf{x}_t, t) = \mathbf{0}$ 且 $f(\mathbf{x}, 0) = \mathbf{x}$——正是 $s = 0$ 处的欧拉恒等式 :eqref:`eq_diffusion-eulerian`。

<!--en:3eae2600-->
在*一致性蒸馏*中，Song 等人让教师在网格相邻两时刻间走一步 ODE，并要求学生在这两点的输出一致。较早点的输出充当固定目标，用学生权重的滑动平均计算。网格加密时，该差值除以步长即化为上述导数，:citet:`Lu.Song.2025` 直接使用了这一连续形式。*一致性训练*则无需教师：它用每个训练样本直线段的速度 $\boldsymbol\epsilon - \mathbf{x}_0$（即流匹配的条件速度）替换教师速度。

<!--en:72593339-->
一致性模型单次求值即可生成样本。但第二次求值无法从 $t = 1$ 跳到 $t = 0.5$，因为模型只知道轨迹终点在哪。它转而采用*重加噪*：用新噪声将样本退回 $t = 0.5$（$\mathbf{x}_{0.5} = 0.5\, \mathbf{x}_0 + 0.5\, \boldsymbol\epsilon'$），再从轨迹更平直处重新映射回数据。而同时接收起止时间的流映射无需重加噪：两次求值就是沿同一轨迹的两段跳跃，样本仍仅由初始噪声决定。

<!--en:5ed1008e-->
### 平均速度与 MeanFlow 恒等式

<!--en:234bb6b8-->
通过平均速度 :eqref:`eq_diffusion-flow-map` 改写流映射，可将欧拉恒等式转化为回归目标。将平均速度乘以区间长度（即速度积分），再在固定 $s$ 下沿轨迹关于 $t$ 求导：

<!--en:e534d2e7-->
对左端应用乘积法则，即得 :citet:`Geng.Deng.Bai.ea.2025` 的 *MeanFlow 恒等式*：

<!--en:6b4c4de3-->
平均速度等于起点瞬时速度，减去起点沿轨迹滑动时平均速度变化率的修正项。将 :eqref:`eq_diffusion-flow-map` 代入 :eqref:`eq_diffusion-eulerian` 即可看出两条恒等式完全等价。全导数等于 $\partial_t \bar{\mathbf{u}} + (\nabla_{\mathbf{x}} \bar{\mathbf{u}})\, \mathbf{u}_t$，即网络 $(\mathbf{x}, t) \mapsto \bar{\mathbf{u}}(\mathbf{x}, s, t)$ 沿切向量 $(\mathbf{u}_t, 1)$ 的雅可比–向量积，前向模式微分可在算出网络输出的同时以约一次反向传播的代价将其求得。因此单步训练仅比速度模型多一次反向传播，若有教师则另加一次教师前向求值。

<!--en:1d0eabaf-->
将网络回归到由网络自身算得且固定不求导的右端项，恒等式就化作损失函数。边缘速度 $\mathbf{u}_t$ 虽不可得，却有两种替代品：教师提供其对 $\mathbf{u}_t(\mathbf{x}_t)$ 的估计 $\hat{\mathbf{u}}$；没有教师时，训练样本的条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$ 同样有效，原因与流匹配相同——目标直接并通过雅可比–向量积的切向量关于速度呈仿射关系，因此在所有可能生成 $\mathbf{x}_t$ 的样本上取平均后，恰好变成以 $\mathbf{u}_t(\mathbf{x}_t)$ 替换条件速度的目标，而平方误差的极小值点正是这一平均。记所用速度为*参考速度* $\mathbf{u}_{\textrm{ref}}$，单样本损失为

<!--en:7879cfa7-->
其中 $\mathrm{sg}$ 表示*停止梯度*（stop-gradient），标记对损失求导时视作常数的量。前述求平均论证严格依赖它——只有当网络仅经由预测项进入损失时论证才成立。若允许梯度穿透目标，网络便可通过扭曲目标内部的雅可比来减小不同样本间目标的方差，而非满足恒等式（练习 :exref:`ex_few-step-stop-gradient`）。在整个推导中，这是复现时最容易写错的一步，因为有它与无它只差一行停止梯度调用。

<!--en:80bf9430-->
该调用为 `.detach()`。

<!--en:d31efb89-->
该调用为 `jax.lax.stop_gradient`。

<!--en:15b4f873-->
该损失留下两项选择：$\mathbf{u}_{\textrm{ref}}$ 从何而来，以及终点时间 $s$ 自由还是固定为零。主流方法正好落入这四种组合（尽管部分方法通过其他手段施加恒等式，且各自增添了 :numref:`sec_diffusion-further-reading` 所述的工程细节）。

<!--en:ea0749c3-->
| 速度 $\mathbf{u}_{\textrm{ref}}$ | 单时间，$s = 0$ | 双时间，$s \leq t$ |

<!--en:f75485aa-->
| 教师的 $\hat{\mathbf{u}}$ | 一致性蒸馏 | 流映射蒸馏 :cite:`Kim.Lai.Liao.ea.2024` |

<!--en:5773ffa6-->
| 样本的 $\boldsymbol\epsilon - \mathbf{x}_0$ | 一致性训练 | MeanFlow |

<!--en:438ccfea-->
当 $s = 0$ 时，:eqref:`eq_diffusion-flow-map` 写作 $f(\mathbf{x}, t) = \mathbf{x} - t\, \bar{\mathbf{u}}(\mathbf{x}, 0, t)$，因此左上格正是 :citet:`Lu.Song.2025` 的连续时间一致性蒸馏。`flow_map_error` 在线性路径上为全部四种方法逐样本实现了 :eqref:`eq_diffusion-flow-map-loss`：网络 `u` 计算 $\bar{\mathbf{u}}$，`teacher=None` 选用条件速度，调用方负责抽取时间并求平均。

<!--en:e9216092-->
关于 $t$ 的导数会穿过网络的时间特征，这正是流映射采用比本章其余部分更低频率的原因。特征 $\sin(\omega t)$ 的导数为 $\omega \cos(\omega t)$，每个特征都会乘以自身频率进入目标。其余网络以高达 64 的频率编码 $t$（:numref:`sec_diffusion-denoising`）；流映射则传入 `time_freqs=slow`（下方定义为 $10^{-4}$ 至 1 的频率 `slow`）。高频率会向导数引入巨大因子（嵌入 $1000\, t$ 的代码会将其放大高达千倍），这是 :citet:`Lu.Song.2025` 在一致性模型中报告的不稳定性根源。

<!--en:e394de6f-->
流映射一步便将 $\mathbf{x}_t$ 送往 $\mathbf{x}_s$（$\mathbf{x}_s = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)$），因此少步采样器只需将 $[0, 1]$ 均分为若干区间并逐段跳跃。

<!--en:4436e780-->
若用瞬时速度 $\mathbf{u}_t$ 替换 $\bar{\mathbf{u}}$，同一函数即退化为 Euler 法，因此一个采样器同时服务教师与学生。跳跃仅支持单向：本节所有损失均抽取 $s \leq t$，若要像 :numref:`sec_diffusion-samplers` 那样反演 ODE，还需在相反方向上训练该映射。

<!--en:3bac0a19-->
对于下一节末尾的图像实验，学生从教师 U-Net 的副本起步。区间长度 $t - s$ 经独立时间嵌入与零初始化线性层加到 U-Net 的嵌入上，使初始时 $\bar{\mathbf{u}}(\mathbf{x}, s, t) = \hat{\mathbf{u}}(\mathbf{x}, t)$，恰好等于教师速度。

<!--en:21765bae-->
## 训练流映射

<!--en:6dd0082b-->
### 三峰混合分布

<!--en:a5a2604c-->
该损失是否奏效？参考速度的来源是否要紧？混合分布可以同时回答这两个问题，因为其精确向量场给出了完美采样器的目标指标。教师是按 :numref:`sec_diffusion-gaussian-paths` 训练的速度模型——一个接收点坐标与 $t$ 正弦特征、宽度 256 的 `TimeMLP`，此处训练 20,000 步。

<!--en:f26a1270-->
三个学生对应 :numref:`tab_diffusion-flow-map-methods` 中的三个格子。三者都是接收起点 $t$ 与区间长度 $t - s$ 的 `TimeMLP`，按与教师相同的方式各训练六次（种子 2 至 7），以便区分方法固有性质与单次运行偶然性。一致性学生均匀抽取 $t$、固定 $s = 0$ 并使用教师速度；流映射蒸馏学生均匀抽取两个时间、取较小者为 $s$ 并同样使用教师速度；MeanFlow 学生以相同方式抽取时间但不用教师。第四格（一致性训练）无需单独训练学生，因为它的两项选择（单时间与样本速度）已分别被上述学生检验。

<!--en:b55f9ce4-->
训练损失应呈现何种走势？蒸馏学生的目标是点与时间的确定性函数，因此其损失可趋近零；而 MeanFlow 的目标两次包含样本自身的条件速度（一次作为 $\mathbf{u}_{\textrm{ref}}$，一次作为切向量方向），其损失不可能低于同一点与时间下不同样本目标的方差下界。

<!--en:02d839cd-->
蒸馏学生的损失均落到近零处——双时间学生约 0.03，一致性学生 0.06 至 0.08。MeanFlow 在六次运行中止步于 76 至 85，约为一致性学生的千倍。其中绝大部分可能是任何网络都无法消除的样本间差异下界；代码单元未度量该下界，因此该数值说明不了学生好坏。MeanFlow 必须凭样本而非训练损失评判。

<!--en:7e0e784e-->
所有模型现在从 Euler 实验的同一批 20,000 个起点出发：教师走 50 步 Euler，一致性学生跳 1 步或在 $t = 0.5$ 重加噪后跳 2 步，双时间学生跳 1、2 或 4 步；同时加入一组真实混合抽样展示完美采样器的标尺。表中每行先列出每次运行的最大权重误差（学生按种子顺序列出六个，数据与教师各一个），随后给出跨运行的离群比例区间（距所有模式中心超三倍标准差的样本占比）与散布度区间（非离群样本到其模式中心的平均平方距离，:numref:`sec_diffusion-denoising`）。

<!--en:14aa570c-->
仅需一次求值，每个学生的每次运行都将样本落在三个模式上，权重距 0.5/0.3/0.2 在 0.007 以内。20,000 个真实抽样本身的误差就有 0.004 至 0.005，可见单跳已在抽样噪声范围内找准了权重，且蒸馏双时间学生在 2 跳与 4 跳下始终维持同样精度。真实抽样的离群比例约 1%（高斯分布超出三倍标准差的尾部），50 步教师约 1.5%。两个蒸馏学生单次求值离群约 2%，并保持真实散布度（0.45 至 0.46 对比 0.47）。第二次求值无论采用重加噪（1.2% 至 1.5%）还是再跳一步（1.0% 至 1.1%），都将离群率压到教师水平或更低。在混合分布上，这些数字看不出重加噪的代价，而双时间第二跳保留了每个样本与其初始噪声的一一配对。MeanFlow 单跳离群约 4%，且其面板暴露了第二个缺陷：模式过于紧凑，单跳散布度仅 0.31 至 0.34，2 跳与 4 跳也仅 0.35 至 0.40——这正是它 4 跳离群率不高于真实数据的原因。

<!--en:74d1d19f-->
六次独立运行也揭示了单次运行的误导风险。蒸馏学生在所有运行中，2 跳与 4 跳的权重误差均稳定在 0.006 以内；而 MeanFlow 则不然：4 跳后六次中有一两次偏离 0.013 至 0.023（是真实抽样误差的两到六倍），其余则保持在 0.010 以内。可见 MeanFlow 多跳后的权重依赖具体训练运行，单次运行不足为凭，而蒸馏学生则十分稳健。

<!--en:46f9bd89-->
在此标签页中，发生漂移的是种子 6 的运行（表格第五列）：4 跳后偏差达 0.023。

<!--en:3d45b42b-->
在此标签页中，发生漂移的是种子 3 与种子 6 的运行（表格第二与第五列）：4 跳后偏差分别为 0.020 与 0.013，其中种子 3 在 2 跳后便已偏离 0.012。

<!--en:5873a2dc-->
这一对照精准定位了缺陷根源。两个双时间学生共享网络结构、时间对与更新步数，区别仅在于目标内部所用的速度。二者的散布度毫无重叠：1 跳后每次蒸馏运行均高出每次 MeanFlow 运行 0.1 以上，2 跳与 4 跳后至少高出 0.06，而同一学生六次运行的波动至多 0.013（蒸馏）与约 0.04（MeanFlow）。可见此处模式收缩完全源于用样本条件速度训练。高噪声目标为何导致映射过紧而非过噪，实验本身并未证明；一种合理解读是：只学到 :eqref:`eq_diffusion-meanflow` 修正项一部分的学生部分退化为大步 Euler 更新，而大步 Euler 正会如此收缩模式（:numref:`sec_diffusion-samplers`），但这只是推测而非定论。在混合分布上，配备教师物有所值：仅凭数据训练虽省去教师训练，却把噪声大得多的目标留给学生去平均。

<!--en:e44c6205-->
### Fashion-MNIST

<!--en:5a8b5886-->
图像教师是一个无条件速度 U-Net（`UNet(ch=64)`，约 120 万参数），采用低频时间特征训练 10,000 步（因学生将从其副本起步）。`train_regression` 同时返回训练网络与权重滑动平均，后者充当教师。

<!--en:fd0aba3f-->
我们沿用 :numref:`sec_diffusion-images` 的 Fréchet 距离（FD），在 Fashion-MNIST 分类器特征空间中对照 1,000 张测试图像评估 1,000 张样本，并以两组互不相交的 1,000 张测试图像之间的 FD 作为下限参照。

<!--en:caed21cb-->
学生是上述 `UNetFlowMap`，从教师副本初始化，以教师速度在自由双时间上训练。一半的时间对取 $s = t$，此时目标即教师速度本身——学生从教师起步，这些对角样本防止它在学习跳跃时遗忘瞬时速度；另一半如混合分布般抽取 $s < t$。从训练好的权重起步，学生以 $2 \cdot 10^{-4}$ 的学习率在 128 张图像的小批量上更新 5,000 步（教师 10,000 步的一半）。我们从同一教师出发用种子 2 与种子 3 训练两个学生，以检验结果对单次运行的敏感度。

<!--en:07c8f955-->
从同一批 1,000 张噪声图像出发，教师运行 1 至 50 步 Euler，每个学生运行 1、2 或 4 次跳跃，绘制 FD 随网络求值次数的曲线。教师单步理应落到平均图像上——像素版的混合分布均值坍缩——因此其 FD 应远高于其余所有点。

<!--en:f9f09d61-->
对照约 0.8 的下限，教师 FD 从 1 步 Euler 的约 145 至 170、2 步的约 80，一路降至 10 步的约 7 与 50 步的约 2.6。学生在小预算下大幅低于这条曲线：1 跳得分 11 至 12（教师 50 步 FD 的四到五倍），2 跳近两倍，4 跳仅 1.4 至 1.5 倍（逼近教师 20 步水平）。横向对照曲线，学生 2 跳落在教师 10 步与 20 步 Euler 之间，1 跳落在教师 4 步与 10 步之间。两个学生在每个预算上相差均在各自 FD 的十分之一以内，因此这些结论对两者皆成立。

<!--en:265c9156-->
蒸馏学生至多复现其教师的 ODE，因此其目标是教师精确 ODE 的 FD（50 步 Euler 从上方逼近它），而非真实数据下限。剩余差距中有多少可通过更长训练消除，本实验无法断定：此处每个学生只见过 640,000 张图像，而文献中的学生训练量远大于此，单步便能逼近教师得多 :cite:`Song.Dhariwal.Chen.ea.2023,Lu.Song.2025`。

<!--en:448f60f6-->
下方各行由完全相同的八张噪声图像生成：50 步与 2 步 Euler 的教师，以及 1 跳与 2 跳的种子 2 学生。

<!--en:cef5a803-->
各行逐列对应。2 步 Euler 的教师画出灰蒙蒙的服饰平均——像素空间里的均值坍缩——有些列甚至没画出 50 步对应的服饰品类。而学生从同一噪声出发，仅凭一次求值就在几乎每一列画出了教师的服饰。单跳损失的是细节：印花与条纹略显晕染，个别轮廓毛糙，偶见斑块；第二跳便将绝大多数列拉近到教师 50 步的水平。

<!--en:b01123f9-->
## 分布匹配

<!--en:b53f5081-->
流映射受限于它所学习的轨迹：蒸馏学生受限于教师的 ODE，仅凭数据训练的学生受限于对精确场的拟合精度（在混合分布上其散布度明显偏窄）。

<!--en:744ba2b7-->
另一条路线直接训练单步生成器 $g_{\boldsymbol\theta}(\mathbf{z})$ 去匹配分布而非轨迹。若仅用平方误差拟合教师样本，生成器会画出模糊平均：无法单次复现教师多步计算的网络会把若干噪声向量视作相近，平方误差于是奖励对应图像的平均（:numref:`sec_gan_beyond`）。该节给出了两种对策：引入对抗真实图像的评判器 :cite:`Sauer.Lorenz.Blattmann.ea.2023`，以及无需评判器的分布匹配蒸馏（DMD）:cite:`Yin.Gharbi.Zhang.ea.2024`。后者将生成器样本重新加噪为 $\mathbf{x}_t = (1 - t)\, g_{\boldsymbol\theta}(\mathbf{z}) + t\, \boldsymbol\epsilon$，并降低其分布 $q_{\boldsymbol\theta, t}$ 相对加噪数据 $p_t$ 的 Kullback–Leibler 散度，梯度为

<!--en:75b29f79-->
该梯度等于学生分数减去教师分数，因此一步梯度下降将每个加噪样本推向数据概率质量高于学生的区域。教师提供 $\nabla \log p_t$（因在线性路径上分数是速度的仿射函数，:numref:`sec_diffusion-gaussian-paths`），而在学生自身样本上同步训练的第二个扩散模型提供 $\nabla \log q_{\boldsymbol\theta, t}$（:numref:`fig_diffusion-dmd`）。此类学生受限于教师的分布而非轨迹；唯有引入真实图像的损失——如对抗蒸馏中的评判器，或在分布匹配上叠加评判器 :cite:`Yin.Gharbi.Park.ea.2024`——才能让学生超越教师（:numref:`sec_gan-further-reading`）。这两种变体均不沿 ODE 轨迹训练，因此给定噪声向量产出的样本未必与教师一致，基于 ODE 的反演与编辑也不再适用。

<!--en:7248aa96-->
![分布匹配蒸馏。学生单步将噪声 $\mathbf{z}$ 映射为样本，随后样本被加噪至时刻 $t$。冻结教师提供 $\mathbf{x}_t$ 处加噪数据的分数 $\nabla \log p_t$；在学生样本上同步训练的第二个扩散模型（橙色）提供加噪样本的分数 $\nabla \log q_{\boldsymbol\theta, t}$。两分数之差即传回学生的梯度（红色）。](../img/mdl-diffusion-dmd.svg)

<!--en:8995d7f6-->
选型取决于算力预算。若能承受五十次求值，配好求解器的教师无需二次训练。若延迟敏感，则从教师蒸馏双时间流映射：在 Fashion-MNIST 上，其两次跳跃已落在教师 10 步与 20 步 Euler 之间。无教师时，MeanFlow 可仅凭数据训练流映射，但在混合分布上用朴素平方误差会画出过紧的模式（原论文配方对损失做了重加权，见练习 :exref:`ex_few-step-stop-gradient`）。带或不带评判器的分布匹配同样可达单步，但放弃了反演与编辑所需的噪声–样本映射。

<!--en:467d7b29-->
两条路线都始于同一个前提：存在一条定义速度或分数的连续路径。但当 $\mathbf{x}$ 是离散词元序列时，两者皆不存在——这正是 :numref:`sec_diffusion-discrete` 的主题。

<!--en:30ac03ff-->
## 小结

<!--en:da278d8b-->
概率流 ODE 从 $t = 1$ 到 $t = 0$ 的单步 Euler 更新会把每个起点坍缩至数据均值 $\mathbb{E}[\mathbf{x}_0]$，因为它沿着弯曲轨迹的初始切线直行。流映射 $\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ 改为通过平均速度 $\bar{\mathbf{u}}$ 预测沿 ODE 轨迹的积分位移；对 $t$ 求导即得欧拉 / MeanFlow 恒等式 $\bar{\mathbf{u}} = \mathbf{u}_t - (t - s)\, \frac{d}{dt}\bar{\mathbf{u}}$，可仅凭单次前向模式雅可比–向量积与停止梯度目标训练。将参考速度 $\mathbf{u}_{\textrm{ref}}$ 的选择（预训练教师 $\hat{\mathbf{u}}$ 对比条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$）与时间域（$s = 0$ 对比 $s \le t$）组合，即可统一一致性蒸馏、一致性训练、流映射蒸馏与 MeanFlow。在三峰混合分布与 Fashion-MNIST 上，来自教师的流映射蒸馏保持了类内散布，以 2–4 次学生跳跃匹敌 10–20 步教师 Euler；而仅用朴素平方误差在带噪逐样本速度上训练的无教师 MeanFlow 则会收缩混合分布的模式。

<!--en:2294243a-->
## 练习

<!--en:3e4abab7-->
1. **一步与两步 Euler**。
    1. 确定性采样器从纯噪声到 $t = 0$ 的单步更新在任意路径上都对每个起点返回 $\mathbb{E}[\mathbf{x}_0]$（:numref:`sec_diffusion-integration`）。对于余弦路径 $\alpha_t = \cos\frac{\pi t}{2}$、$\sigma_t = \sin\frac{\pi t}{2}$ 上在 $t$ 中的单步 Euler 更新 $\mathbf{x} - \mathbf{u}_1(\mathbf{x})$，这一结论是否仍成立？该步返回什么？为何 $t$ 中的 Euler 步依赖路径，而 $\bar\sigma$ 中的步不依赖路径？
    1. 设一维数据在线性路径上以等概率取两点 $\pm a$。证明 $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big(a (1 - t) x / t^2\big)$，且步长为 $\tfrac12$ 的两步 Euler 将起点 $x$ 映射至 $a \tanh(a x)$（该例的精确流见 :numref:`subsec_mdl-fm-two-point`）。
    1. 取 $a = 2$，两步样本中有多大比例落在距某个数据点 $0.1$ 以内？精确流映射 $\Phi_{1 \to 0}$ 将 $x$ 送往何处？
   :exlabel:`ex_few-step-one-step-mean`

<!--en:e8965bb6-->
1. [code] **混合分布上的重流**。● 重流 :cite:`Liu.Gong.Liu.2022` 在噪声向量与当前模型由其生成的样本配对上重训速度模型。
    1. 抽取 20,000 个噪声向量，用本节教师跑 50 步 Euler 积分，再用速度损失与教师设定在这些配对上训练新的 `TimeMLP`。
    1. 报告新模型在 1、2、4 与 10 步 Euler 下的权重与离群率，以及其 50 步轨迹到各自弦线的平均距离，并与教师的相应数值并列对比。
    1. 重流消除了教师的哪些误差，继承了哪些，又引入了哪些？执行第二轮重流会对这三类误差产生何种影响？
   :exlabel:`ex_few-step-reflow`

<!--en:c31bae40-->
1. **拉格朗日损失**。● :citet:`Boffi.Albergo.VandenEijnden.2025` 用拉格朗日恒等式训练流映射。
    1. 将 :eqref:`eq_diffusion-flow-map` 代入 $\partial_s \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$，推导出涉及跳跃输出端速度的 $\bar{\mathbf{u}}$ 恒等式。
    1. 为何条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$ 无法用于该恒等式，从而需要速度模型？证明流映射自身的速度 $\bar{\mathbf{u}}(\cdot, s, s)$ 可以充当该速度，从而使单个网络自我训练。
    1. [code] 在混合分布上训练这样一个学生，并在离群率与每步训练开销上与 MeanFlow 学生对比。
   :exlabel:`ex_few-step-lagrangian`

<!--en:48baa9c3-->
1. [code] **停止梯度与损失加权**。:eqref:`eq_diffusion-flow-map-loss` 的两处细节决定了其极小值点。
    1. 将 `flow_map_error` 复制到新单元并移除目标上的停止梯度。用该损失在混合分布上训练 MeanFlow 学生，报告其单步权重、离群率与散布度。写出对目标同样求导时的损失梯度，指出停止梯度消去了哪一项。网络可以改变什么来在不满足 :eqref:`eq_diffusion-meanflow` 的前提下压低该损失？
    1. Song 等人改为用学生权重的滑动平均计算目标。用 `d2l.EMA` 实现并比较。
    1. MeanFlow 的 ImageNet 配方 :cite:`Geng.Deng.Bai.ea.2025` 将每个样本的平方误差 $e$ 除以固定不求导的 $e + c$（$c$ 很小），使其梯度等同于 $\log(e + c)$ 的梯度。平方误差被目标的条件均值最小化；该加权损失的极小值点会落在何处附近？无教师时，混合分布加噪点上的目标分散在三个模式上：先预测单跳样本的模式权重，再以该权重与 $c = 10^{-3}$ 训练 MeanFlow 学生加以验证。
    1. 在 $28 \times 28$ 图像上，$e$ 汇总了 784 个平方误差。论证此时在相同 $(s, t)$ 下它在不同样本间的变动远小于二维情形，从而该权重主要起跨时间加权的作用。混合分布上的实验对图像上的该配方说明了什么，又未能说明什么？
   :exlabel:`ex_few-step-stop-gradient`

<!--en:57410adb-->
1. [code] **带引导的学生**。● :numref:`subsec_diffusion-images-guided` 的无分类器引导每步需评估网络两次。:citet:`Meng.Rombach.Gao.ea.2023` 将引导速度蒸馏进单个网络，在减少步数之前便先将每步开销减半。仿照本节图像教师，用 `time_freqs=slow` 训练 :numref:`sec_diffusion-images` 的类别条件 U-Net，并将其蒸馏为双时间学生：对随机标签 $c$，参考速度 $\mathbf{u}_{\textrm{ref}}$ 取引导速度 $\tilde{\mathbf{u}}$（`d2l.cfg(teacher, c, 2.0)`），同时将标签作为学生输入。
    1. 比较 50 步引导 Euler 教师与 1、2、4 跳学生在 FD 及类别一致性上的表现。
    1. 每种情况下生成单张样本各需多少次网络求值？
    1. Meng 等人还将引导强度作为学生输入。训练期间应如何抽取引导强度？由此得到的学生相比固定在 $\gamma = 2$ 蒸馏的学生多出哪些能力？
   :exlabel:`ex_few-step-guided-student`

<!--en:8b826e5b-->
1. **匹配加噪分布**。● 分布匹配蒸馏 :cite:`Yin.Gharbi.Zhang.ea.2024` 沿梯度 :eqref:`eq_diffusion-dmd-gradient` 训练单步生成器 $\mathbf{x} = g_{\boldsymbol\theta}(\mathbf{z})$，其中 $q_{\boldsymbol\theta, t}$ 是加噪样本 $\mathbf{x}_t$ 的分布。
    1. 推导 :eqref:`eq_diffusion-dmd-gradient`。为何源自 $q_{\boldsymbol\theta, t}$ 自身对 $\boldsymbol\theta$ 依赖的那一项会消去？
    1. 在一维中，设生成器为 $m + b z$（$b > 0$），数据服从 $\mathcal{N}(\mu, v)$。闭式写出线性路径上的 $D_{\textrm{KL}}(q_t \,\|\, p_t)$，并证明在每个 $t < 1$ 处，$m = \mu$、$b^2 = v$ 是其唯一极小值点。
    1. 设数据为 $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$。在 $t \in \{0.1, 0.3, 0.5, 0.9\}$ 处于 $(m, b)$ 网格上通过数值积分计算 $D_{\textrm{KL}}(q_t \,\|\, p_t)$，找出每个 $t$ 处的极小值点。为何小 $t$ 处的最小值接近 $\log 2$？将结果与 GAN 中的模式遗漏（:numref:`subsec_gan_mode_dropping`）及噪声下的模式合并（:numref:`sec_mdl-fokker-planck-probability-flow` 练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`）联系起来。偏向大 $t$ 的水平加权能为高斯生成器带来什么，又有什么是任何加权都无法带来的？
   :exlabel:`ex_few-step-matching-noised`

<!--en:5903b8ca-->
[讨论](https://d2l.discourse.group/t/36893)

<!--en:27c0d252-->
少步生成：流映射、一致性与蒸馏<br>**弯曲 ODE 轨迹 · 校正流与重流 · 流映射与平均速度 · MeanFlow 恒等式 · 一致性模型 · DMD**

<!--en:e9910006-->
::: {.slide title="为何标准扩散模型无法一步生成？"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:2feb9d48-->
- **速度 $\neq$ 位移**：速度网络 $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t)$ 预测时刻 $t$ 处的瞬时切线 $d\mathbf{x}_t/dt$，而非直达 $t = 0$ 的弦。

<!--en:37249119-->
- **弯曲轨迹导致切线偏离**：即便使用精确场 $\mathbf{u}_t$，从 $t = 1$ 出发的单步 Euler 沿 $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$ 将所有样本坍缩至全局均值 $\mathbb{E}[\mathbf{x}_0]$。

<!--en:831c010a-->
- **通往 1–4 步的两条路径**：借**重流 / 流映射**拉直或积分轨迹，或借 **DMD / ADD** 直接匹配分布。

<!--en:974c824b-->
::: {.slide title="在精确向量场上量化少步 Euler 的失效"}

<!--en:9da8fb83-->
[二维混合分布上的 1、2、4 与 10 步 Euler]{.kicker}

<!--en:89bd23a5-->
在精确混合速度 `mix.velocity` 上从 $20{,}000$ 个高斯起点运行 Euler 法，确立少步生成器必须击败的基线：

<!--en:bf5a1771-->
- **1 步 Euler**：将 $100\%$ 起点坍缩到模式间空白谷底的 $(-0.5, -0.7)$（`weights` $[1, 0, 0]$，$100\%$ 离群）。

<!--en:ebe49c62-->
- **2 步 Euler**：分出三团，但留下 **$\approx 25\%$ 离群点**，且权重严重歪曲至 **$[0.64, 0.22, 0.14]$**（对比 $[0.50, 0.30, 0.20]$），因为前半步把所有点拉向距模式 1 最近的 $(-0.5, -0.7)$。

<!--en:d60f8ae8-->
- **4 步对比 10 步 Euler**：$4$ 步离群率仍达 $\approx 6.5\%$，$10$ 步降至 $\approx 2\%$（真实数据 $\approx 1\%$）。

<!--en:44fb27e0-->
::: {.slide title="校正流与重流：拉直轨迹"}

<!--en:76f3c8c6-->
[沿 ODE 弦重新配对噪声与数据]{.kicker}

<!--en:628e3c59-->
- **为何独立连线使 ODE 弯曲**：独立抽取的线段 $(1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 处处相交，迫使永不相交的边缘 ODE 轨迹在交点处弯曲绕行。

<!--en:0efdcd20-->
- **重流（Liu、Gong 与 Liu，2022）**：将噪声 $\mathbf{z}$ 与教师 ODE 终点 $\hat{\mathbf{x}}_0 = \Phi_{1 \to 0}(\mathbf{z})$ 配对以获得几乎不相交的弦，但需生成完整合成数据集且会继承教师误差。

<!--en:085dfa47-->
::: {.slide title="流映射与平均速度场"}

<!--en:46254f66-->
[直接学习 ODE 的解而非导数]{.kicker}

<!--en:dbfea6e7-->
与其靠重新配对拉直轨迹，不如训练网络直接输出**流映射** $\Phi_{t \to s}(\mathbf{x}_t)$——经过 $(\mathbf{x}_t, t)$ 的 ODE 轨迹在时刻 $s \le t$ 抵达的精确位置：

<!--en:ac2a95af-->
- **平均速度 $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$**：沿弯曲轨迹在 $[s, t]$ 上的时间平均速度。

<!--en:9f8c486b-->
- **零步长边界条件（$s \to t$）**：当 $s \to t$ 时，平均速度退化为瞬时速度：
  $$\bar{\mathbf{u}}(\mathbf{x}_t, t, t) = \mathbf{u}_t(\mathbf{x}_t)$$

<!--en:c4cd88ab-->
- **单步与多步采样**：单次求值 $\mathbf{x}_1 - \bar{\mathbf{u}}(\mathbf{x}_1, 0, 1)$ 即可从噪声直达数据。

<!--en:887b2032-->
::: {.slide title="算例：一维高斯数据上的精确流映射"}

<!--en:1a2b1e35-->
[为何平均速度保持散布而 Euler 坍缩]{.kicker}

<!--en:dd4c9df7-->
- **精确保持分位数**：对 $x_0 \sim \mathcal{N}(2, 0.5^2)$ 与 $k_t = \sqrt{0.25(1-t)^2 + t^2}$，一维 ODE 从 $t=1$（$k_1 = 1$）到 $s=0$（$k_0 = 0.5$）保持标准化 z 分数不变。

<!--en:0d139b3f-->
- **1 步 Euler 跳跃（$u_1(x) = x - 2$）**：落至 $x - (x - 2) = \mathbf{2}$，方差坍缩为零。

<!--en:2ed7c331-->
- **1 步流映射跳跃（$\bar{u}(x, 0, 1) = 0.5x - 2$）**：落至 $x - (0.5x - 2) = \mathbf{2 + 0.5x} \sim \mathcal{N}(2, 0.5^2)$。

<!--en:68a9a2e7-->
::: {.slide title="刻画流映射的三条微分恒等式"}

<!--en:66b729a6-->
[复合、拉格朗日与欧拉表述]{.kicker}

<!--en:84e2afd4-->
- **1. 复合（半群）**：$\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x}_t)) = \Phi_{t \to s}(\mathbf{x}_t)$，在 $r$ 处调用两次学生且无需导数（渐进蒸馏、快捷模型）。

<!--en:89007d56-->
- **2. 拉格朗日（移动终点 $s$）**：$\partial_s \Phi_{t \to s}(\mathbf{x}_t) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}_t))$，在落点 $\Phi_{t \to s}(\mathbf{x}_t)$ 处求速度 $\mathbf{u}_s$。

<!--en:81563c96-->
- **3. 欧拉（移动起点 $t$）**：$\partial_t \Phi_{t \to s} + (\nabla_{\mathbf{x}}\Phi_{t \to s})\mathbf{u}_t = \mathbf{0}$，经 1 次前向 JVP 在起点 $\mathbf{x}_t$ 处求速度 $\mathbf{u}_t$（一致性模型、MeanFlow）。

<!--en:766b5296-->
::: {.slide title="一致性模型：学习直达 t = 0 的跳跃"}

<!--en:91947990-->
[沿轨迹施加不变性]{.kicker}

<!--en:65d67025-->
- **固定终点 $s = 0$（Song 等，2023）**：沿每条轨迹强制 $f_{\boldsymbol\theta}(\mathbf{x}_t, t) = \Phi_{t \to 0}(\mathbf{x}_t)$，边界条件 $f_{\boldsymbol\theta}(\mathbf{x}_0, 0) = \mathbf{x}_0$。

<!--en:ea2fc585-->
- **为何多步采样需要随机重加噪**：因 $f_{\boldsymbol\theta}$ 只能跳至 $s = 0$，第二步必须用新鲜噪声 $\boldsymbol\epsilon'$ 将 $\hat{\mathbf{x}}_0$ 重新加噪至 $t = 0.5$，从而失去确定性 ODE 双射。

<!--en:58d1ab89-->
::: {.slide title="推导双时间 MeanFlow 恒等式"}

<!--en:90b806c5-->
[平均速度的精确回归目标]{.kicker}

<!--en:e176a08d-->
- **乘积法则推导（Geng 等，2025）**：在固定 $s$ 下对 $(t - s)\,\bar{\mathbf{u}}(\mathbf{x}_t, s, t) = \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\,d\tau$ 关于 $t$ 求导，得到 $\bar{\mathbf{u}}$ 的显式不动点目标。

<!--en:51f93131-->
- **单次前向模式 JVP**：沿 $d\mathbf{x}_t/dt = \mathbf{u}_t$，全导数 $\frac{d}{dt}\bar{\mathbf{u}} = \partial_t\bar{\mathbf{u}} + (\nabla_{\mathbf{x}}\bar{\mathbf{u}})\mathbf{u}_t$ 即沿切向量 $(\mathbf{u}_t, 1)$ 的一次 JVP。

<!--en:117e3ad0-->
::: {.slide title="统一流映射损失与停止梯度规则"}

<!--en:a43f5721-->
[一个方程涵盖四种少步方法]{.kicker}

<!--en:d243c163-->
- **2×2 统一**：在教师 $\hat{\mathbf{u}}_{\boldsymbol\phi}$ 与条件 $\boldsymbol\epsilon - \mathbf{x}_0$、以及 $s = 0$ 与 $s \le t$ 间选择，即得**一致性蒸馏**、**流映射蒸馏**、**一致性训练**与 **MeanFlow**。

<!--en:c81eeecb-->
- **必需的停止梯度 $\mathrm{sg}[\cdot]$**：冻结目标内的 $\boldsymbol\theta$ 可防止学生通过坍缩 $\nabla_{\mathbf{x}}\bar{\mathbf{u}}_{\boldsymbol\theta}$ 来压低方差。

<!--en:266e9593-->
::: {.slide title="实现流映射误差与低频时间嵌入" layout="tight"}

<!--en:63942fb9-->
[避免时间特征中的 JVP 不稳定]{.kicker}

<!--en:ff3ca392-->
代码中，`flow_map_error` 在单次 `jvp` 调用内同步求得 $\bar{\mathbf{u}}_{\boldsymbol\theta}$ 及其方向导数 $d\bar{\mathbf{u}}_{\boldsymbol\theta}/dt$：

<!--en:94fc7b67-->
::: {.slide title="实现流映射误差与低频时间嵌入（续）" layout="tight"}

<!--en:63942fb9-2-->
[避免时间特征中的 JVP 不稳定]{.kicker}

<!--en:9a939d0b-->
- **为何流映射使用低频正弦时间频率（`slow = (1e-4, 1.0)`）**：
  - 对 $\sin(\omega t)$ 关于 $t$ 求导会将其乘以角频率：$\frac{d}{dt}\sin(\omega t) = \omega\cos(\omega t)$。
  - 标准扩散嵌入使用高达 $64$ 或 $1{,}000$ 的 $\omega$，会将目标内的 JVP 梯度放大 $64\times$ 至 $1{,}000\times$，导致一致性训练失稳（Lu 与 Song，2025）。将频率限制在 $\omega \le 1.0$ 可使时间导数保持 $O(1)$。

<!--en:886854c4-->
::: {.slide title="在二维混合分布上训练三种少步学生"}

<!--en:90d5136c-->
[对比蒸馏与无教师 MeanFlow]{.kicker}

<!--en:eb5ae780-->
基于 20,000 步教师 `TimeMLP`，我们为三类学生各训练六个随机种子（`seeds 2..7`）——`consistency`（$s = 0$，有教师）、`distillation`（$s \le t$，有教师）与 `MeanFlow`（$s \le t$，无教师）：

<!--en:e51530de-->
- **为何蒸馏损失趋近 $0$ 而 MeanFlow 平稳在 $\approx 80$**：
  - 蒸馏学生回归到教师提供的 $(\mathbf{x}_t, s, t)$ 确定性函数，损失降至 $\approx 0.03$–$0.08$。
  - MeanFlow 将带噪的逐样本条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$ 同时代入 $\mathbf{u}_{\textrm{ref}}$ 与 JVP 切向量 $(\mathbf{u}_{\textrm{ref}}, 1)$，形成巨大的不可约条件方差下界（$\approx 76$–$85$）。

<!--en:bd038e9f-->
::: {.slide title="二维混合分布上的少步学生基准"}

<!--en:c785151a-->
[六个训练种子上的 1、2 与 4 次求值]{.kicker}

<!--en:e042bd6e-->
我们在 $20{,}000$ 个高斯起点上评估全部 18 个训练好的学生网络，并与 50 步教师 Euler 及真实数据对比：

<!--en:8c984381-->
::: {.slide title="二维混合分布上的少步学生基准（结果）" layout="tall-output"}

<!--en:c785151a-2-->
[六个训练种子上的 1、2 与 4 次求值]{.kicker}

<!--en:250b2c66-->
六个种子各自的模式权重误差、模式间离群样本比例以及类内散布度：

<!--en:08c5edb8-->
::: {.slide title="剖析无教师模式的收缩缺陷"}

<!--en:e3258ce8-->
[为何预训练教师速度物有所值]{.kicker}

<!--en:5dc9d79a-->
将六个独立种子的双时间 `distillation` 与无教师 `MeanFlow` 对比，精准隔离了用 $\boldsymbol\epsilon - \mathbf{x}_0$ 替代教师边缘速度 $\hat{\mathbf{u}}_t(\mathbf{x}_t)$ 的影响：

<!--en:e65bc74c-->
| 方法与步数预算 | 最大模式权重误差（6 种子） | 离群比例（$>3s$） | 类内散布度 | 核心发现 |

<!--en:e607fb1d-->
| **真实混合数据** | $0.005$（抽样噪声） | $1.1\%$ | **$0.474$** | *（真值目标）* |

<!--en:f3d8be69-->
| **教师（50 步 Euler）** | $0.003$ | $1.5\%$ | **$0.46$** | 紧密匹配数据分布 |

<!--en:764444a3-->
| **一致性（$s=0$），1 跳** | $0.002$–$0.006$ | $1.9\%$–$2.1\%$ | **$0.453$–$0.463$** | 单步权重与散布均准确 |

<!--en:e482c9f9-->
| **蒸馏（$s \le t$），1 / 2 / 4 跳** | $0.001$–$0.006$（全种子） | $2.0\% \to \mathbf{1.0\%}$ | **$0.45$–$0.47$** | 保持散布与确定性映射 |

<!--en:cf5191fe-->
| **MeanFlow（无教师），1 / 4 跳** | $\le 0.007 \to$ 高达 $\mathbf{0.02}$ | $\approx 4\% \to \approx 1\%$ | **$0.31$–$0.34 \to 0.35$–$0.39$** | **模式散布收缩 $\approx 30\%$（1 跳）、$15$–$25\%$（4 跳）** |

<!--en:36470879-->
**为何带噪 JVP 切向量会收缩散布**：当 $\boldsymbol\epsilon - \mathbf{x}_0$ 驱动 JVP 切向量时，修正项 $(t - s)\,d\bar{\mathbf{u}}/dt$ 的高方差使学生欠拟合曲率修正，部分退回会收缩模式方差的粗步 Euler 更新。

<!--en:182acf08-->
::: {.slide title="在 Fashion-MNIST 上蒸馏少步 U-Net 学生" layout="tight"}

<!--en:d93768c7-->
[零初始化区间长度条件化]{.kicker}

<!--en:97f31606-->
为将 $1.2\text{M}$ 参数 Fashion-MNIST 速度 U-Net 蒸馏为双时间流映射 `UNetFlowMap`，我们用教师精确副本初始化学生，并通过**零初始化线性层**注入步长区间 $t - s$：

<!--en:b94f7df2-->
::: {.slide title="在 Fashion-MNIST 上蒸馏少步 U-Net 学生（续）" layout="tight"}

<!--en:d93768c7-2-->
[零初始化区间长度条件化]{.kicker}

<!--en:52a70e40-->
- **从教师速度热启动**：因 `self.gap` 零初始化，第 $0$ 步时 $\bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t) = \hat{\mathbf{u}}_{\textrm{teacher}}(\mathbf{x}_t, t)$。

<!--en:69df9fb3-->
- **50% 对角锚点（$s = t$）**：每批一半样本设 $s = t$（目标即教师瞬时速度 $\hat{\mathbf{u}}_{\textrm{teacher}}$），确保学生在 $5{,}000$ 步学习长跳 $s < t$ 时不遗忘切线场。

<!--en:9e3f80c5-->
::: {.slide title="Fashion-MNIST 上教师 Euler 对比学生跳跃" layout="tight"}

<!--en:b5aa76d0-->
[1 至 50 次求值的 FD 曲线]{.kicker}

<!--en:3962846e-->
在 $1{,}000$ 张共享噪声图像上评估教师（$1$ 至 $50$ 步 Euler）与两个蒸馏学生（`seed 2, 3`，各 $1, 2, 4$ 跳），展现显著少步加速：

<!--en:64785e68-->
- **1 次求值**：教师 Euler 坍缩至灰色数据集均值（$\mathrm{FD} \approx 160$），而学生 1 跳即得 **$\mathrm{FD} \approx 11.5$**（降低 $14\times$）。

<!--en:e149c5d1-->
- **2 次求值**：教师 Euler 得分 $\mathrm{FD} \approx 80$，学生 2 跳即达 **$\mathrm{FD} \approx 4.5$ 至 $5$**（胜过约 $7$ 的教师 10 步）。

<!--en:ab9f30bf-->
- **4 次求值**：学生达到 **$\mathrm{FD} \approx 3.7$**，匹敌教师 20 步 Euler（$3.5$ 至 $4$），距教师 50 步（$2.6$）仅 $1.4\times$。

<!--en:14e677c8-->
::: {.slide title="轨迹保持：教师 Euler 对比学生跳跃"}

<!--en:3a98bc9d-->
[对比 50 步教师、2 步教师与 1–2 跳学生]{.kicker}

<!--en:c15b83d0-->
`UNetFlowMap` 遵循教师的确定性 ODE，因此每列从相同噪声 $\mathbf{z}_i$ 出发产出**同一件服饰**：

<!--en:7cc92fc9-->
- **第 1 行对比第 2 行（教师 50 步对比 2 步 Euler）**：2 步 Euler 产出模糊低对比度重影，常无法定型正确服饰类别。

<!--en:959aea82-->
- **第 3 行对比第 4 行（学生 1 跳对比 2 跳）**：即便**单次跳跃**（第 3 行）也已在几乎每列复现教师 50 步的轮廓与明暗；**两次跳跃**（第 4 行）将边缘与纹理锐化至接近教师质量。

<!--en:a8767445-->
::: {.slide title="分布匹配蒸馏（DMD）与评判器"}

<!--en:dca14e55-->
[匹配边缘密度而非 ODE 轨迹]{.kicker}

<!--en:bc57c726-->
- **分布匹配蒸馏（DMD；Yin 等，2024）**：对单步生成样本重新加噪 $\mathbf{x}_t = (1-t)g_{\boldsymbol\theta}(\mathbf{z}) + t\boldsymbol\epsilon$，跨噪声水平 $t$ 沿反向 KL 分数差下降。

<!--en:77e23247-->
- **与流映射的权衡**：叠加真实图像对抗评判器（ADD / DMD2）可在 1 步超越教师 FD，但放弃了确定性 ODE 轨迹双射 $\mathbf{z} \leftrightarrow \mathbf{x}_0$。

<!--en:a5c4b78c-->
::: {.slide title="概念检验：流映射、MeanFlow 与停止梯度"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:1a4350d9-->
检验你对流映射恒等式与少步蒸馏的理解：

<!--en:6177c482-->
1. **在一维高斯上验证 MeanFlow 恒等式**：对 $x_0 \sim \mathcal{N}(2, 0.5^2)$ 在 $s = 0, t = 1$ 处，已知 $\bar{u}(x, 0, 1) = 0.5x - 2$ 且瞬时速度 $u_1(x) = x - 2$。按 MeanFlow 恒等式 $\bar{u} = u_1 - (1 - 0)\frac{d}{dt}\bar{u}$，全导数 $\frac{d}{dt}\bar{u}(x_t, 0, t)$ 在 $t = 1$ 处必等于何值？

<!--en:d0546e71-->
2. **为何两步模式权重偏向最重模式**：在权重 $(0.5, 0.3, 0.2)$ 的二维混合分布上，为何精确速度场的 2 步 Euler 给模式 1 分配了 $0.64$ 而非 $0.50$ 的权重？

<!--en:557b98b6-->
**解答**：

<!--en:ffb1ef36-->
1. 由 MeanFlow 恒等式，$\frac{d}{dt}\bar{u} = u_1(x) - \bar{u}(x, 0, 1) = (x - 2) - (0.5x - 2) = \mathbf{0.5\,x}$。（直接算：沿轨迹 $\bar{u}(x_t, 0, t) = (x_t - x_0)/t$，因此在 $t = 1$ 处 $\frac{d}{dt}\bar{u} = (u_t - \bar{u})/t = 0.5x$。）

<!--en:c15c69e6-->
2. 在 $t = 1$ 处，前半步将所有点推向全局数据均值 $\mathbb{E}[\mathbf{x}_0] = (-0.5, -0.7)$，而该均值在空间上最靠近最重模式 $(-2.5, -1.5)$，因此在 $t = 0.5$ 时把额外质量送进了模式 1 的吸引域。

<!--en:951704c8-->
::: {.slide title="概念检验：流映射、MeanFlow 与停止梯度（续）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:96b8286c-->
3. **2 NFE 下保持噪声到图像的配对**：在一致性模型（$s = 0$）、双时间流映射（$s \le t$）与对抗蒸馏单步生成器三者中，哪一个的 2 次求值样本依然是初始噪声 $\mathbf{z}$ 的纯确定性函数？

<!--en:23db34b8-->
**解答**：

<!--en:8f6ac6ae-->
3. **唯有双时间流映射（$\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$）**：它沿同一条 ODE 轨迹复合两次确定性跳跃 $\Phi_{0.5 \to 0}(\Phi_{1 \to 0.5}(\mathbf{z}))$，而一致性模型与单步生成器都必须在 $t = 0.5$ 注入新鲜随机噪声 $\boldsymbol\epsilon'$。

<!--en:2bd73df3-->
::: {.slide title="小结：少步生成范式"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:48593f33-->
| 方法 | 网络输出与定义域 | 训练需求 | 多步机制 | 核心优势与局限 |

<!--en:e0c8e903-->
| **Euler ODE 求解器** | 瞬时速度 $\mathbf{u}_t(\mathbf{x}_t)$ | 标准 CFM 回归 | $K$ 步切线推进 | $K = 1$ 时坍缩至 $\mathbb{E}[\mathbf{x}_0]$；需 $20$–$50$ NFE |

<!--en:3864e296-->
| **重流（校正流）** | 瞬时速度 $\mathbf{u}_t(\mathbf{x}_t)$ | 在教师配对 $(\hat{\mathbf{x}}_0, \mathbf{z})$ 上重训 | 拉直后的 Euler 步 | 拉直弦线，但继承教师样本误差 |

<!--en:572a9391-->
| **一致性蒸馏** | 终点 $\Phi_{t \to 0}(\mathbf{x}_t)$（$s = 0$） | 预训练教师 + 1 次 JVP | 在 $t'$ 处随机重加噪 | 单步跳跃强劲；第二步需注入新鲜噪声 $\boldsymbol\epsilon'$ |

<!--en:25529e5c-->
| **流映射蒸馏** | 平均速度 $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | 预训练教师 + 1 次 JVP | 确定性跳跃 $t \to r \to s$ | 保持模式散布与噪声–样本双射（$2$ 跳 $\approx 15$ 步 Euler） |

<!--en:bdb0ff6f-->
| **MeanFlow** | 平均速度 $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | 无教师（$\boldsymbol\epsilon - \mathbf{x}_0$）+ 1 次 JVP | 确定性跳跃 $t \to r \to s$ | 省去教师训练，但带噪切向量收缩散布 |

<!--en:c5c2f7a5-->
| **DMD / 对抗蒸馏（ADD）** | 单步生成器 $g_{\boldsymbol\theta}(\mathbf{z})$ | 教师 + 伪分数 / 评判器 | $>1$ 步需重加噪 | 1 步即可持平或超越教师 FD；失去 ODE 可逆性 |
