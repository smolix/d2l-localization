<!--en:ed404131-->
# 条件生成

<!--en:e739237a-->
:numref:`sec_basic_gan` 与 :numref:`sec_dcgan` 中的生成器都是*无条件*的：它们从边缘数据分布 $p(x)$ 中随机采样，却无法指定所需的类别、文本提示或输入图像。在原始 GAN 论文问世后不久，:citet:`Mirza.Osindero.2014` 通过将条件变量 $c$ 同时输入生成器 $G(z, c)$ 与判别器 $D(x, c)$，提出了*条件 GAN*（cGAN）。

<!--en:2b358c20-->
本节围绕三个问题展开：

<!--en:1b4716f0-->
1. 条件形式优化的是什么目标，其最优评判器估计的是什么？

<!--en:2485cd2c-->
2. 应如何将条件变量 $c$ 融入生成器与判别器的架构？

<!--en:6a67092f-->
3. 如何分别从条件一致性、样本保真度与类内多样性三个维度评估条件生成器？

<!--en:b3c7601a-->
我们将通过在 CIFAR-10 的 10 个类别上训练并评估类别条件生成器来阐明这些概念。

<!--en:0ce06c5c-->
## 条件目标函数

<!--en:4f64c329-->
### 最优条件评判器

<!--en:54935a72-->
设数据–条件对 $(x, c) \sim p(x, c)$ 抽自联合数据分布，其中 $c$ 可以是离散类别标签、文本嵌入或图像。为匹配条件边缘分布 $p(c)$，我们从真实数据采样 $c \sim p(c)$，并生成 $x' = G(z, c) \sim q(\cdot \mid c)$，从而诱导生成联合分布 $q(x, c) = p(c)\,q(x \mid c)$。条件对数损失目标将经典二元对数损失形式（:numref:`sec_basic_gan`）直接应用于样本对 $(x, c)$：

<!--en:20a56e03-->
由于关于 $D(x, c)$ 的逐点优化与乘积空间 $\mathcal{X} \times \mathcal{C}$ 上的无条件推导完全一致，最优条件评判器即为联合密度的对数比，其中共享边缘分布 $p(c)$ 相互抵消：

<!--en:f356be1b-->
因此，对每个条件 $c$，最优评判器计算的是条件分布 $p(\cdot \mid c)$ 与 $q(\cdot \mid c)$ 之间的对数密度比。将 $D^\star(x, c)$ 代回 :eqref:`eq_gan_cond_V`，即得期望条件 Jensen–Shannon 散度：

<!--en:c0b2e78e-->
它在全局最小值 $-2\log 2$ 处取等，当且仅当对所有满足 $p(c) > 0$ 的条件 $c$ 均有 $q(\cdot \mid c) = p(\cdot \mid c)$。

<!--en:6c81ef3a-->
### 条件匹配与边缘匹配

<!--en:79313072-->
匹配每一个条件切片 $q(\cdot \mid c) = p(\cdot \mid c)$ 严格强于匹配边缘图像分布 $q(x) = p(x)$。例如，假设一个 CIFAR-10 生成器产出逼真图像，却将所有类别标签循环错位（$q(\cdot \mid c) = p(\cdot \mid c + 1)$）。由于 10 个类别具有相同的先验概率 $p(c) = 1/10$，其边缘图像分布 $q(x)$ 与 $p(x)$ 完全一致，在无条件散度上达到最小值 $\mathrm{JS}(p(x), q(x)) = 0$。然而在条件目标 :eqref:`eq_gan_cond_value` 中，每个切片都与错配类别比较（$\mathrm{JS}(p(\cdot \mid c), p(\cdot \mid c+1)) \approx \log 2$），从而产生接近最大的条件散度（练习 :exref:`ex_conditional-verify-decomposition-eqref-eq`）。

<!--en:8e6a9bfe-->
反之要注意，在 :eqref:`eq_gan_cond_value` 中每个条件 $c$ 按其先验频率 $p(c)$ 加权：概率为 $p(c) = \epsilon$ 的罕见条件对目标的贡献至多为 $2\epsilon \log 2$，因此不均衡数据集通常需要类别均衡采样，以防生成器忽略罕见类别。

<!--en:e71cd5ff-->
## 条件化架构

<!--en:b4a755be-->
### 三种条件注入机制

<!--en:1489fc3c-->
:numref:`fig_gan_conditioning` 展示了将条件 $c$ 注入生成器或判别器的三种主要方式：

<!--en:2cac0d6b-->
1. *拼接* :cite:`Mirza.Osindero.2014`：将 $c$ 嵌入为向量 $e_c$ 并与潜在向量 $z$ 拼接（或广播后与空间特征图拼接）。

<!--en:f9729191-->
2. *特征调制*：用关于 $c$ 的可学习函数对中间特征图 $h$ 的每个通道做缩放和平移：$a(c) \odot h + b(c)$。当 $h$ 先经归一化时，这就是*条件批量归一化* :cite:`De-Vries.Strub.Mary.ea.2017,Brock.Donahue.Simonyan.2019`（或 AdaIN / FiLM），可在生成器的每个分辨率上注入条件。

<!--en:6a3fc184-->
3. *投影判别器头* :cite:`Miyato.Koyama.2018`：计算类别嵌入 $e_c$ 与判别器汇聚特征向量 $\phi(x)$ 的内积，再加上一个无条件打分 $\psi_0(x)$。

<!--en:bd62b65d-->
![GAN 的三种条件注入机制。左：拼接将嵌入 $e_c$ 附加到输入或特征图。中：特征调制施加依赖条件的逐通道缩放与平移 $a(c) \odot h + b(c)$。右：投影判别器头计算 $e_c^\top \phi(x) + \psi_0(x)$。](../img/mdl-gan-conditioning.svg)

<!--en:fb0a902f-->
下面我们实现 `Modulate`，其逐类缩放与平移嵌入表初始化为 $a(c) = 1$ 与 $b(c) = 0$（恒等映射），并验证针对类别 3 的一次梯度更新只修改嵌入表的第 3 行。

<!--en:2a668a57-->
在运行该层之前，我们可以先做出两项预测：初始化时无论输入何种类别，输出必等于输入；而仅请求类别 3（下方 CIFAR-10 顺序中的猫）的小批量执行一步梯度更新后，必且只改变每张表的第 3 行，因为嵌入查表只将梯度传回被读取的行。该检验向玩具目标 $2h + 1$ 执行这样的一步更新。

<!--en:d4edd026-->
### 用贝叶斯法则推导投影头

<!--en:d143b536-->
对 :eqref:`eq_gan_cond_dstar` 的分子与分母应用贝叶斯法则 $p(x \mid c) = p(c \mid x)p(x)/p(c)$（利用共享先验 $p(c)$），可将最优条件评判器分解为两项：

<!--en:aaed50b8-->
第一项度量*类别一致性*（$x$ 处真实与生成类别后验的对数比），第二项度量*无条件样本逼真度*。若将两个类别后验均建模为共享特征表示 $\phi(x)$ 上的 softmax 分类器，即 $p(c \mid x) \propto \exp(u_c^\top \phi(x))$ 与 $q(c \mid x) \propto \exp(w_c^\top \phi(x))$，则它们的对数比为 $(u_c - w_c)^\top \phi(x)$ 加上一个与 $c$ 无关的对数配分函数之差。将该对数配分差与 $\log(p(x)/q(x))$ 合并为单个标量头 $\psi_0(x)$，并令 $e_c = u_c - w_c$，即得 :citet:`Miyato.Koyama.2018` 的*投影判别器*（练习 :exref:`ex_conditional-projection-derivation-modeled-both`；与练习 :exref:`ex_conditional-auxiliary-classifier-bias` 中的辅助分类器 GAN 对比）：

<!--en:c8f97d50-->
## CIFAR-10 上的类别条件生成

<!--en:5170f39f-->
现在我们在 CIFAR-10 的 50,000 张带标签 $32 \times 32$ 训练图像（每类 5,000 张，通过 `d2l.load_cifar10_arrays` 加载）上训练一个类别条件生成器。

<!--en:51e47f10-->
### 条件生成器与投影评判器

<!--en:07c14769-->
我们在 $32 \times 32$ 分辨率上扩展 :numref:`sec_dcgan` 中的 `d2l.Generator` 与 `d2l.Discriminator`：

<!--en:f811f55b-->
- `CondGenerator` 将 64 维单位方差类别嵌入广播至 $4 \times 4 \times 64$，送入生成器的 `extra` 输入槽（练习 :exref:`ex_conditional-modulated-generator` 将这种输入拼接与逐块 `Modulate` 层作对比）。

<!--en:6221a3fa-->
- `ProjectionCritic` 对 $4 \times 4$ 特征图 `self.phi(x)` 作空间求和得到 $\phi(x)$，并计算 $e_c^\top \phi(x) + \psi_0(\phi(x))$（:eqref:`eq_gan_cond_projection`），同时将 $e_c = 0$ 初始化，使评判器从无条件判别器起步。

<!--en:6a749dc1-->
`nnx.Embed` 的默认初始化器按嵌入宽度平方根的倒数（此处为八分之一）设定标准差，因此代码中显式要求单位方差。

<!--en:a72af257-->
`ProjectionCritic` 实现了 :eqref:`eq_gan_cond_projection`。基类的 `phi` 返回混合卷积后的 $4 \times 4$ 特征图；在空间位置上对其求和即得 $\phi(x)$。作用在 $\phi(x)$ 上的线性头给出 $\psi_0(x)$，取代原来读取展平特征图的基类头，而嵌入表为每个类别保存一个向量 $e_c$。嵌入表初始化为零，因此评判器从无条件评判器起步，再从数据中学习标签项。

<!--en:9d02a473-->
### 同类配对训练

<!--en:5d6ec6c9-->
我们使用 `d2l.train_r3gan`（:numref:`sec_dcgan`）以批量大小 128、梯度惩罚权重 $\gamma = 0.5$ 训练 15,000 步。在每个小批量中，生成图像以真实小批量的准确类别标签 $y$ 为条件，因此相对配对损失 $\log \sigma(D(x, c) - D(x', c))$ 始终比较*同一*类别 $c$ 的真实图像与生成图像。注意，由于比较完全在类内进行，$D(x, c)$ 对每个类别各自独立的加性常数 $\zeta_c$ 保持平移不变（练习 :exref:`ex_conditional-critic-classifier`）；在 512 个测试样本对上记录的留出成对排序准确率 $\hat P(D(x, c) > D(x', c))$ 对这些逐类平移不变。

<!--en:d32ff5a8-->
我们对最后 5,000 步的日志取平均，同时统计前 2,000 步的配对准确率均值。

<!--en:27fd4e53-->
绘制全部 15,000 步中 `loss_D`、`loss_G` 与留出 `accuracy` 的完整轨迹，可以看到投影评判器与条件生成器迅速进入稳态博弈：

<!--en:4d181d02-->
经历短暂初期过渡后，评判器配对损失稳定在 $0.52$ 附近（低于 $\log 2 \approx 0.69$），留出同类成对排序准确率稳定在 $0.80$ 左右。

<!--en:99eed541-->
### 类别条件样本

<!--en:04f38785-->
下面我们从 `ema_G` 为 CIFAR-10 的 10 个类别各生成 9 张样本。

<!--en:48639466-->
每个 $3 \times 3$ 面板都呈现出所请求类别的视觉特征（例如飞机与轮船的蓝天与水面、青蛙与鹿的绿色植被、汽车与卡车的道路背景），同时在 9 次潜在抽样中展现出多样的姿态与色彩。

<!--en:cb526ed2-->
## 评估条件生成器

<!--en:64c5d380-->
条件生成器可能沿三个不同轴失效：

<!--en:7056caee-->
1. *类别错误*（条件一致性差），

<!--en:d2f76664-->
2. *图像不逼真*（样本保真度差），或

<!--en:f6058389-->
3. *缺乏类内多样性*（各类内部的模式遗漏）。

<!--en:78fb2bb0-->
如 :numref:`tab_gan_cond_failures` 所汇总，没有任何单一指标能够捕获全部三种失效模式。因此，我们将*裁判分类器*（度量类别一致性）与边缘特征距离（FD 与 $\mathrm{MMD}^2$）以及*逐类* $K$-NN 精确率和召回率结合起来。

<!--en:facee8cb-->
:各评估指标对条件生成失效模式的敏感性。

<!--en:d36f18a9-->
| 失效模式 | 类别一致性 | 边缘 FD、$\mathrm{MMD}^2$ | 逐类精确率 | 逐类召回率 |

<!--en:230c9e5b-->
| 类别错误 | 可检测 | 失明 | 可检测 | 可检测 |

<!--en:1c44a041-->
| 图像保真度差 | 部分敏感 | 可检测 | 可检测 | 部分敏感 |

<!--en:a8524791-->
| 类内多样性低 | 失明（甚至奖励） | 可检测 | 失明（甚至奖励） | 可检测 |

<!--en:bab203cd-->
### 裁判分类器与类别一致性

<!--en:1eb61772-->
我们训练三块 CIFAR-10 分类器 `d2l.FeatureCNN`（:numref:`sec_dcgan`）15 轮作为独立裁判（测试准确率 $\sim 78\%$），并同时使用其类别预测与 128 维倒数第二层特征。

<!--en:917af285-->
我们从 `ema_G` 为每个类别生成 500 张图像，并将裁判在生成图像上的分类准确率（*一致性*）与它在各类真实测试图像上的准确率作对比。

<!--en:20f4dc22-->
将全部 10 个类别的 `align` 与裁判在真实测试图像上的准确率 `cls_acc` 并列制表，即可看出 `ema_G` 遵从所请求类别标签的程度：

<!--en:7c9f67de-->
10 个类别的平均类别一致性为 $0.72\text{--}0.74$，仅比裁判在真实 CIFAR-10 测试图像上的准确率（$0.78$）低 $4\text{--}6$ 个百分点。

<!--en:3ae56a00-->
### 保真度与类内多样性

<!--en:d855dd35-->
接下来，我们将每类 1,000 张测试图像划分为 500 张参考集（`f_real`）与 500 张真实下限集（`f_real2`），计算边缘 FD 与 $\mathrm{MMD}^2$（`d2l.fid_score`、`d2l.kid_score`）以及逐类 $K$-NN 精确率与召回率（`d2l.precision_recall`，$K = 3$）。

<!--en:985d3d63-->
现在我们对照参考集 `f_real`，比较真实测试下限 `f_real2` 与两组生成抽样（`f_gen`、`f_gen2`）的边缘特征距离（`d2l.fid_score`）和平方 MMD（`d2l.kid_score`），并检查原始像素值的越界比例 `out_of_range`：

<!--en:08ac7b78-->
在 FD 上，生成集距参考集的距离是下限基准的十到十二倍，而第二组抽样仅使 FD 变动不到十分之一，说明该距离归因于生成器本身而非抽样波动。在 $\mathrm{MMD}^2$ 上，下限基准在噪声范围内为零，生成集约为 0.11。截断前约百分之一的原始值落在 $[-1, 1]$ 之外，因此截断改动的像素极少、并未掩盖问题。

<!--en:fc910fb2-->
单一距离将所有差异折叠为一个数，而逐类精确率与召回率则分离两种差异：不像该类任何真实图像的生成图像，以及不像任何生成图像的真实图像。以每个特征向量为球心，作触及其在自身集合中第三近邻的球（:numref:`subsec_gan_precision_recall`）。*精确率*是落入类 $c$ 某个真实球内的类 $c$ 生成图像比例，*召回率*则是落入某个生成球内的类 $c$ 真实图像比例。下方代码对照参考集为每个类别计算这两项指标，打印跨类均值与最差类别，最后报告类内特征方差（即每个类内特征方差在所有特征与类别上的均值）。

<!--en:7d35c04e-->
生成图像的逐类精确率（$0.90$）实际上*高于*真实下限（$0.85$），说明生成特征稳稳落在真实类簇内部；然而逐类召回率显著偏低（$0.58$ 对比 $0.83$，伴随约 20% 更低的类内特征方差），表明生成器集中在各类模式附近，而非覆盖其全部多样性。

<!--en:5d356e2d-->
### 质心原型基线

<!--en:7f22bbd9-->
为说明高一致性与高精确率如何掩盖多样性缺失，我们构造一个*原型基线*：从每类真实下限图像中选出特征最接近类质心的 100 张图像，并与每类 100 张随机真实下限图像及 100 张生成图像对比。

<!--en:230c5340-->
正如 :numref:`tab_gan_cond_failures` 所预测，最近质心原型取得了近乎完美的一致性（约 $0.9$，高于随机真实图像）与精确率（约 $0.97$），却遭受严重退化的召回率（低于 $0.4$ 对比约 $0.85$）与更差的 FD（约 $3$ 对比 $0.43$），因为它们的特征协方差被人为收缩了。BigGAN 的*截断技巧*正是通过将潜在分布 $z$ 向零截断，刻意以召回率换取更高精确率与一致性（练习 :exref:`ex_conditional-biggan-s-truncation-trick`）。

<!--en:30ac03ff-->
## 小结

<!--en:52809c78-->
将生成器 $G(z, c)$ 与评判器 $D(x, c)$ 同时以 $c \sim p(c)$ 为条件，可得到最优切片评判器 $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$，并最小化期望条件散度 $\mathbb{E}_{c \sim p(c)}[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$。应用贝叶斯法则可将 $D^\star(x, c)$ 分解为类别一致性项 $\log(p(c \mid x)/q(c \mid x))$ 与无条件逼真度项 $\log(p(x)/q(x))$，从而引出投影判别器头 $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$ :cite:`Miyato.Koyama.2018`。评估条件生成器需要将条件一致性（独立裁判分类器）、样本保真度（逐类精确率）与类内多样性（逐类召回率与特征距离）分离开来。若缺少召回率指标，只产出典型类别原型的生成器便能在坍缩类内多样性的同时获得极高的分类器一致性与精确率。

<!--en:2294243a-->
## 练习

<!--en:db791930-->
1. [code] **密度已知的两个高斯切片**。设 $c \in \{1, 2\}$ 等概率出现，其中 $p(\cdot \mid 1) = \mathcal{N}(-2, 1)$、$p(\cdot \mid 2) = \mathcal{N}(2, 1)$，并假设 $q(\cdot \mid 1) = \mathcal{N}(0, 1)$ 而 $q(\cdot \mid 2) = \mathcal{N}(2, 1)$。
    1. 用一维数值积分计算理论值 :eqref:`eq_gan_cond_value`。
    1. 在 $(x, \text{one\_hot}(c))$ 上训练一个小型 MLP 评判器以最大化 :eqref:`eq_gan_cond_V`，验证其收敛目标与（a）一致，并为两个切片分别绘制 $D(x, c)$ 对精确对数密度比 :eqref:`eq_gan_cond_dstar` 的曲线。
    1. 现假设生成器互换两个类别：$q(\cdot \mid 1) = \mathcal{N}(2, 1)$ 且 $q(\cdot \mid 2) = \mathcal{N}(-2, 1)$。分别计算条件值 :eqref:`eq_gan_cond_value` 与边缘无条件值（忽略 $c$），并通过训练验证。
   :exlabel:`ex_conditional-verify-decomposition-eqref-eq`

<!--en:7d7c767b-->
1. **投影判别器头的表达能力**。:eqref:`eq_gan_cond_projection` 的推导假定 $p(c \mid x)$ 与 $q(c \mid x)$ 共享同一特征映射 $\phi(x)$。
    1. 若 $p(c \mid x) \propto \exp(u_c^\top \phi_p(x))$ 与 $q(c \mid x) \propto \exp(w_c^\top \phi_q(x))$ 使用不同的特征映射，证明所得最优评判器在拼接特征向量 $(\phi_p(x), \phi_q(x))$ 上仍具有投影形式 :eqref:`eq_gan_cond_projection`。
    1. 对 $K$ 个离散类别，证明只要 $\dim(\phi(x)) \geq K$，*任意*函数 $D(x, c)$ 均可写成 $e_c^\top \phi(x) + \psi_0(x)$ 的形式。
   :exlabel:`ex_conditional-projection-derivation-modeled-both`

<!--en:ef429280-->
1. [short-code] **将投影评判器用作分类器**。训练好的投影评判器 `net_D` 为每张图像 $x_i$ 给出十个分数 $S_{ic} = D(x_i, c)$。
    1. 利用 :eqref:`eq_gan_cond_bayes` 用 $p(c \mid x)$ 与 $q(c \mid x)$ 表示 $D^\star(x, c) - D^\star(x, c')$。为何 $\arg\max_c D^\star(x, c)$ 不同于贝叶斯分类器 $\arg\max_c p(c \mid x)$？
    1. 由于同类配对在 $D(x, c)$ 中留有任意逐类平移 $\zeta_c$，用类 $c$ 生成图像的平均评判器分数估计 $\hat\zeta_c$，并比较原始 $\arg\max_c S_{ic}$ 与平移校正后 $\arg\max_c (S_{ic} - \hat\zeta_c)$ 在 `test_X` 上的分类准确率。
    1. 为何当 $q(\cdot \mid c) \to p(\cdot \mid c)$ 时，平移校正后的评判器准确率必然趋近随机猜测（$1/10$）？
   :exlabel:`ex_conditional-critic-classifier`

<!--en:26eefb5b-->
1. [code] **调制生成器对比输入拼接**。● 构建一个条件生成器，通过在每个卷积块后加入 `Modulate` 层（而非输入拼接）注入类别信息。
    1. 在初始化（$a(c) = 1, b(c) = 0$）时，调制生成器的输出与 $c$ 无关。追踪第一步生成器更新中，来自投影评判器的关于 $a(c)$ 与 $b(c)$ 的非零梯度是如何产生的。
    1. 用两个随机种子将调制生成器与 `CondGenerator` 各训练 4,000 步，比较它们的平均类别一致性与逐类召回率。
   :exlabel:`ex_conditional-modulated-generator`

<!--en:a6b90c4f-->
1. [code] **截断技巧与精确率–召回率权衡**。截断技巧 :cite:`Brock.Donahue.Simonyan.2019` 从截断至 $[-\tau, \tau]$ 的标准正态分布采样每个潜在坐标。
    1. 对 100 维潜在向量与 $\tau \in \{0.5, 1, 2\}$，计算截断采样下的期望平方范数 $\mathbb{E}[\|z\|^2]$，并与训练期间的 $\mathbb{E}[\|z\|^2] = 100$ 作对比。
    1. 对 $\tau \in \{0.5, 1, 2, \infty\}$ 在截断采样下评估 `ema_G`，报告类别一致性、逐类精确率与召回率以及对照 `f_real` 的 FD。验证减小 $\tau$ 会以召回率换取更高的一致性与精确率，使生成器趋向质心原型状态。

   *改编自 Simon Prince，《[Understanding Deep Learning](https://udlbook.github.io/udlbook/)》，习题 15.6。*
   :exlabel:`ex_conditional-biggan-s-truncation-trick`

<!--en:42930edb-->
1. **辅助分类器 GAN（AC-GAN）的偏差**。● AC-GAN :cite:`Odena.Olah.Shlens.2017` 训练一个辅助分类器 $C(c \mid x)$，并将交叉熵 $-\mathbb{E}_{c \sim p(c), x \sim q(\cdot \mid c)}[\log C(c \mid x)]$ 加入生成器损失。
    1. 证明该辅助生成器损失等于

       $$\mathbb{E}_{x \sim q}\Big[H\big(q(\cdot \mid x)\big) + D_{\textrm{KL}}\big(q(\cdot \mid x) \,\|\, C(\cdot \mid x)\big)\Big].$$

    1. 当 $C(c \mid x) = p(c \mid x)$ 且类别存在重叠（$H(p(\cdot \mid x)) > 0$）时，解释为何最小化该项会驱使生成器避开数据分布的重叠区域，相比投影判别器（:eqref:`eq_gan_cond_bayes`）降低类内多样性。
   :exlabel:`ex_conditional-auxiliary-classifier-bias`

<!--en:042792e0-->
[讨论](https://d2l.discourse.group/t/36813)

<!--en:909a12ea-->
条件生成与投影判别器<br>**条件极小极大博弈 · 切片 JS 散度 · 特征调制 · Miyato–Koyama 投影头 · 一致性与多样性评估**

<!--en:fb5c23a8-->
::: {.slide title="为何无条件 GAN 无法响应类别请求"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:bfaa8ce0-->
无条件生成器从边缘图像分布 $p(x)$ 随机采样，缺乏指定特定类别 $c$（如*“鸟”*或*“船”*）、文本描述或源图像的机制：

<!--en:6bf88dcc-->
- **边缘匹配 $\neq$ 条件一致**：假设一个 10 类 CIFAR-10 生成器产出逼真图像，却将每个标签循环错位：$q(x \mid c) = p(x \mid c + 1 \bmod 10)$。

<!--en:3611b1b4-->
- 由于全部 $10$ 个类别具有相等先验 $p(c) = \frac{1}{10}$，其边缘分布 $q(x) = \sum_c p(c)q(x \mid c) = p(x)$ 与数据**完全一致**（$\mathrm{JS}(p(x), q(x)) = 0$），尽管每次类别请求都返回错误对象。

<!--en:2cd9bbb1-->
- **解决方案（Mirza 与 Osindero，2014）**：将条件 $c$ **同时**输入生成器 $G(z, c)$ 与判别器 $D(x, c)$。

<!--en:bd9fbf4b-->
::: {.slide title="(x, c) 样本对上的条件极小极大博弈"}

<!--en:9d5e7bff-->
[数学表述与最优评判器]{.kicker}

<!--en:5bccc0d5-->
- **联合真伪样本对**：将真实样本对 $(x, c) \sim p(x, c)$ 与生成样本对作对比，后者从真实边缘抽样 $c \sim p(c)$ 并生成 $x' = G(z, c) \sim q(\cdot \mid c)$。

<!--en:403e39c7-->
- **共享先验 $p(c)$ 抵消**：在 $\mathcal{X} \times \mathcal{C}$ 上逐点优化使分子与分母中的 $p(c)$ 消去，恢复精确的切片对数密度比。

<!--en:2e5f5ca0-->
::: {.slide title="期望条件 JS 散度与罕见类别"}

<!--en:78372514-->
[总体价值与类别不均衡]{.kicker}

<!--en:f6117c1e-->
- **按条件切片 $c$ 独立博弈**：在全局最小值 $-2\log 2$ 处取等当且仅当对所有满足 $p(c) > 0$ 的 $c$ 均有 $q(\cdot \mid c) = p(\cdot \mid c)$（立即捕获循环标签错位）。

<!--en:31399d60-->
- **罕见类别陷阱**：因切片 $c$ 按 $p(c)$ 加权，先验 $p(c) = 10^{-3}$ 的罕见类至多贡献 $0.0014$ 奈特——这促使我们采用类别均衡小批量采样。

<!--en:85134e03-->
::: {.slide title="三种条件注入架构机制"}

<!--en:cbef823d-->
[生成器与评判器条件化]{.kicker}

<!--en:7a360cf7-->
1. **拼接（Mirza 与 Osindero，2014）**：将 $c \mapsto e_c$ 嵌入并与潜在向量 $z$ 拼接，或广播至空间特征图（如 $4 \times 4 \times d_e$）。

<!--en:102e4b8e-->
2. **特征调制（条件 BatchNorm / AdaIN / FiLM）**：在生成器各卷积后施加依赖条件的逐通道缩放与平移 $a(c) \odot h + b(c)$。

<!--en:d6aed7b0-->
3. **投影判别器头（Miyato 与 Koyama，2018）**：计算类别嵌入 $e_c$ 与评判器汇聚特征向量 $\phi(x)$ 的内积 $e_c^\top \phi(x) + \psi_0(x)$。

<!--en:f3f7d2da-->
::: {.slide title="逐通道特征调制层"}

<!--en:c3a5cd44-->
[恒等初始化与稀疏梯度]{.kicker}

<!--en:9f6973f1-->
`Modulate` 保存逐类缩放 $a(c)$ 与平移 $b(c)$ 嵌入表，初始化为恒等变换 $a(c) = \mathbf{1}, b(c) = \mathbf{0}$。由于嵌入查表仅将梯度反传至小批量读取的行，针对类别 $3$ 的一步更新只修改第 $3$ 行：

<!--en:d2f8e103-->
::: {.slide title="用贝叶斯法则推导投影头"}

<!--en:ce3837d9-->
[Miyato 与 Koyama 分解]{.kicker}

<!--en:9f4a3cb5-->
- **可加分解**：贝叶斯法则将条件对数密度比拆为**类别一致性** $\log(p(c \mid x)/q(c \mid x))$ 与**无条件逼真度** $\log(p(x)/q(x))$ 之和。

<!--en:4ea7dc66-->
- **内积输出头（Miyato 与 Koyama，2018）**：将 $p(c \mid x)$ 与 $q(c \mid x)$ 建模为评判器特征 $\phi(x)$ 上的 softmax 分类器，使对数比关于 $\phi(x)$ 线性，类别嵌入为 $e_c = u_c - w_c$。

<!--en:0d6fb44b-->
::: {.slide title="投影判别器对比辅助分类器"}

<!--en:18c987fe-->
[为何不强制低类别熵？]{.kicker}

<!--en:a9c3c324-->
- **AC-GAN 的降熵偏差（Odena 等，2017）**：最小化 $H(q(\cdot \mid x'))$ 会惩罚生成器在真实类别重叠区（$H(p(\cdot \mid x)) > 0$）放置样本，使类内多样性坍缩为夸张的典型原型。

<!--en:1e6c7fcd-->
- **无偏投影评判器**：估计 $\log(p(c \mid x)/q(c \mid x))$，在 $q(\cdot \mid c) = p(\cdot \mid c)$ 处归零，不会强迫条件熵趋于零。

<!--en:3c373d43-->
::: {.slide title="实现 CondGenerator 与 ProjectionCritic"}

<!--en:2dc21d1a-->
[32×32 CIFAR-10 主干]{.kicker}

<!--en:79229161-->
::: {.slide title="实现 CondGenerator 与 ProjectionCritic（续）"}

<!--en:2dc21d1a-2-->
[32×32 CIFAR-10 主干]{.kicker}

<!--en:0ddda4d5-->
形状检查：生成器将 100 维潜变量与标签映射为 $32 \times 32$ RGB 图像，评判器为每张图像返回一个分数：

<!--en:085ecbfa-->
::: {.slide title="CIFAR-10 上的同类相对配对训练"}

<!--en:0dd06fbe-->
[训练协议与平移不变性]{.kicker}

<!--en:bc23c4d9-->
我们用 `train_r3gan`（批量大小 $128$，$\gamma = 0.5$）在 $50{,}000$ 张 CIFAR-10 图像（$32 \times 32$）上训练 `CondGenerator` 与 `ProjectionCritic` $15{,}000$ 步，将每张真实图像与**同一类别 $c$** 的生成图像配对：

<!--en:2d66ed17-->
- **同类配对损失**：$-\mathbb{E}_{c}[\log \sigma(D(x, c) - D(x', c))]$ 稳定在 $0.52$ 附近（低于 $\log 2 \approx 0.69$），留出同类排序准确率稳定在 $0.80$ 左右。

<!--en:a8e9e47a-->
- **逐类平移不变性**：因比较仅在各类 $c$ 内进行，将 $D(x, c) \mapsto D(x, c) + \zeta_c$ 加上任意依赖类别的常数 $\zeta_c$ 不改变配对损失。

<!--en:8ac61b3d-->
::: {.slide title="类别条件 CIFAR-10 样本"}

<!--en:251414b2-->
[可视化 10 个请求类别]{.kicker}

<!--en:f92e0b4b-->
从 EMA 生成器 `ema_G` 为 $10$ 个请求 CIFAR-10 类别各生成 $9$ 次随机潜在抽样：

<!--en:e5968fe0-->
::: {.slide title="评估中的三个正交失效轴"}

<!--en:f7ca5205-->
[评估分类]{.kicker}

<!--en:fa42de42-->
- **轴 1：类别错误（$q(\cdot \mid c) = p(\cdot \mid c')$）**：独立的**裁判分类器**可立即发现，而当边缘混合匹配时边缘 FD 与 $\mathrm{MMD}^2$ 完全失明。

<!--en:b32225f8-->
- **轴 2：样本保真度差（模糊/伪影）**：由**边缘 FD** 与**逐类 $K$-NN 精确率**检测。

<!--en:8e3ffc59-->
- **轴 3：类内多样性低（原型坍缩）**：裁判准确率与精确率反而*奖励*典型原型；必须借助**逐类 $K$-NN 召回率**捕获类 $c$ 内部的模式遗漏。

<!--en:69c92dd6-->
::: {.slide title="用裁判 CNN 度量类别一致性" layout="tall-output"}

<!--en:5c465d26-->
[轴 1：条件一致性]{.kicker}

<!--en:fcb77a4b-->
我们训练三块 CIFAR-10 分类器 `FeatureCNN`（含水平翻转与 4 像素平移）$15$ 轮作为独立裁判（测试准确率 $78\%$），并在每类 $500$ 张生成图像上评估其准确率：

<!--en:a484acf4-->
- **紧贴真实照片**：$10$ 个类别的平均类别一致性为 **$0.72\text{--}0.74$**，仅比裁判在真实 CIFAR-10 测试图像上的准确率（$0.78$）低 $4\text{--}6$ 个百分点。

<!--en:1c353cef-->
- 真实与生成图像均表现为*猫*（$0.51\text{--}0.58$）最难，*汽车/轮船/卡车*（$\ge 0.79$）最易。

<!--en:c71b18e0-->
::: {.slide title="边缘特征距离对比真实测试下限"}

<!--en:c9b0e3eb-->
[轴 2：边缘分布匹配]{.kicker}

<!--en:9614ffd7-->
将 $10{,}000$ 张 CIFAR-10 测试图像拆为 $5{,}000$ 张参考集（`f_real`，每类 $500$ 张）与 $5{,}000$ 张真实下限（`f_real2`，每类 $500$ 张），在裁判的 128 维特征空间评估 $5{,}000$ 张生成图像：

<!--en:1742ec37-->
- 生成集得分为 $\mathrm{FD} \approx 1.6\text{--}2.0$（为有限样本真实下限 $\approx 0.15$ 的 $10\text{--}12\times$）与 $\mathrm{MMD}^2 \approx 0.11$，第二组潜在抽样使 FD 变动 $< 0.1$。截断前落在 $[-1, 1]$ 之外的原始生成器输出不足 $1\%$。

<!--en:4d55e56d-->
::: {.slide title="CIFAR-10 上的逐类精确率与召回率"}

<!--en:b25ff3f4-->
[轴 3：类内覆盖度]{.kicker}

<!--en:c2033cd1-->
对照类 $c$ 的 $500$ 张参考测试图像，**在每个类 $c$ 内部分别**计算 3-NN 精确率与召回率，从而分离样本逼真度与类内多样性：

<!--en:934b30f2-->
- **精确率高于真实下限（$0.90$ 对比 $0.85$）**：生成特征稳稳落在每个真实类簇的高密度核心内。

<!--en:c4c4d1ad-->
- **召回率偏低（$0.58$ 对比 $0.83$）且类内方差低 $20\%$**：约 $42\%$ 的真实测试图像在其 3-NN 球内找不到生成邻居——说明生成器集中在典型类模式附近，而非覆盖每类的全部多样性。

<!--en:7edc716d-->
::: {.slide title="原型陷阱：一致性会奖励坍缩"}

<!--en:5c23d9ff-->
[质心原型基线]{.kicker}

<!--en:43892040-->
为证实高分类器一致性与高精确率能掩盖多样性坍缩，我们从每类真实下限中挑选最接近类特征质心的 $100$ 张图像构造**原型基线**：

<!--en:11111af9-->
**原型悖论**：仅挑选每类最典型的 $100$ 张真实图像会将**类别一致性**推高至 $\approx 0.9$（超过随机真实图像的 $\approx 0.8$）、**精确率**推高至 $\approx 0.97$，同时却令**召回率**从 $\approx 0.85 \to \approx 0.37$ 骤降、**FD** 恶化七倍（$0.43 \to \approx 3$）。BigGAN 的*截断技巧*正是通过截断 $z \in [-\tau, \tau]$ 刻意利用这一权衡。

<!--en:ad79f5b3-->
::: {.slide title="概念检验：条件评判器与指标"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:3d0bf752-->
检验你对条件 GAN 架构与评估的理解：

<!--en:31ef847f-->
1. **跨类别比较评判器分数**：在 CIFAR-10 上完成同类 RpGAN 训练后，你的投影评判器在真实猫上的均分为 $+4.2$，在真实卡车上的均分为 $-1.5$。这是否说明评判器认为猫比卡车更逼真？

<!--en:4d23db7f-->
2. **潜在截断（$\tau \downarrow$）的效应**：BigGAN 的截断技巧从截断至 $[-\tau, \tau]$ 的标准正态分布采样每个潜在坐标。当 $\tau$ 从 $\infty$ 降至 $0.5$ 时，类别一致性、逐类精确率、逐类召回率与 FD 分别朝哪个方向变化？

<!--en:557b98b6-->
**解答**：

<!--en:bb8aa35a-->
1. **不是**。由于同类配对只在同一类别 $c$ 内计算差值 $D(x, c) - D(x', c)$，加上任意逐类偏置 $\zeta_c$ 都不改变目标函数。不同类别之间的分数并不在同一标尺上。

<!--en:60d05002-->
2. 截断 $z$ 会将生成样本拉向每类的高密度质心，模拟**最近质心原型基线**：**类别一致性与精确率上升**，而**逐类召回率下降**且 **FD 恶化（上升）**。

<!--en:11d1870d-->
::: {.slide title="概念检验：条件评判器与指标（续）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:48824d90-->
3. **将评判器用作事后分类器**：为何随着生成器收敛（$q(\cdot \mid c) \to p(\cdot \mid c)$），平移校正后的最优条件评判器 $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ 的分类准确率必然跌至随机猜测（$1/10$）？

<!--en:23db34b8-->
**解答**：

<!--en:4e490368-->
3. 由贝叶斯法则，$D^\star(x, c) - D^\star(x, c')$ $= \log \frac{p(c \mid x)}{p(c' \mid x)} - \log \frac{q(c \mid x)}{q(c' \mid x)}$。随着 $q(\cdot \mid c) \to p(\cdot \mid c)$，生成后验趋近真实后验，对每个类别 $c$ 均有 $D^\star(x, c) \to 0$。

<!--en:1c6494ff-->
::: {.slide title="小结：条件 GAN 与评估"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:5f6d474b-->
| 组件 / 指标 | 数学形式 | 关键不变量或盲区 | 在条件 GAN 中的实践作用 |

<!--en:ee7b7bc0-->
| **条件对数损失博弈** | $\max_D V = \mathbb{E}_c[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$ | 最优评判器 $D^\star(x, c) = \log \frac{p(x \mid c)}{q(x \mid c)}$ | 匹配每个条件切片 $q(\cdot \mid c) = p(\cdot \mid c)$ |

<!--en:3c33657f-->
| **特征调制层** | $\mathrm{Modulate}(h, c) = a(c) \odot h + b(c)$ | 初始化 $a = \mathbf{1}, b = \mathbf{0}$（恒等）；稀疏行梯度 | 在每个生成器块注入类别/文本/时间步 |

<!--en:807e8f79-->
| **投影评判器头** | $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$，$\;e_c = u_c - w_c$ | 推导自 $\log\frac{p(c \mid x)}{q(c \mid x)} + \log\frac{p(x)}{q(x)}$ | 无偏条件评判器（避免 AC-GAN 降熵偏差） |

<!--en:f0a4cc2e-->
| **同类 RpGAN 配对** | $-\mathbb{E}_c[\log\sigma(D(x, c) - D(x', c))]$ | 对逐类平移 $D(x, c) + \zeta_c$ 不变 | 监控留出类内配对准确率 $\hat{P}(D(x,c) > D(x',c))$ |

<!--en:de48a264-->
| **裁判一致性与精确率** | $\hat{P}(\text{referee}(G(z, c)) = c)$ 与 3-NN 真实球覆盖 | 对类内坍缩失明（奖励原型） | 度量类别遵从度与逐样本逼真度 |

<!--en:8f74ecf3-->
| **逐类 3-NN 召回率与 FD** | 落入生成球内的真实类 $c$ 测试集比例 | 对样本集大小 $n$ 敏感 | 检测类内模式遗漏与原型坍缩 |
