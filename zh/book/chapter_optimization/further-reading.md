<!--en:7902ddfd-->
# 延伸阅读

<!--en:c6951c42-->
本节汇总奠基性教材、综述论文以及延伸本章方法的近期研究。正文中引用的收敛速率数学证明见 :numref:`chap_mdl-optimization`（更多理论文献见 :numref:`sec_mdl-optimization-further-reading`），自动超参数优化见 :numref:`chap_hyperopt`，分布式多设备训练系统则见 :numref:`chap_performance`。

<!--en:7e6a74bc-->
## 奠基性教材、综述与实践手册

<!--en:af678677-->
* **凸优化与数值优化**：:citet:`Boyd.Vandenberghe.2004`（*[Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)*）是条件数、梯度下降、牛顿法（:numref:`sec_gd`）以及一般范数下最速下降（:numref:`sec_muon`）的标准参考书。:citet:`Nocedal.Wright.2006`（*Numerical Optimization*）系统论述了牛顿法、拟牛顿法、线搜索与信赖域方法。

<!--en:06a2b213-->
* **随机优化**：:citet:`Bottou.Curtis.Nocedal.2018`（*[Optimization Methods for Large-Scale Machine Learning](https://arxiv.org/abs/1606.04838)*）综述了随机梯度噪声球、步长衰减（:numref:`sec_sgd`）与方差缩减。

<!--en:982305cd-->
* **交互式指南与实践手册**：Gabriel Goh 的 *[Why Momentum Really Works](https://distill.pub/2017/momentum/)*（Distill，2017）提供了临界阻尼与 $\sqrt{\kappa}$ 加速律的交互式可视化（:numref:`sec_momentum`）；Jeremy Bernstein 的 *[Deriving Muon](https://jeremybernste.in/writing/deriving-muon)* 与 :citet:`Bernstein.Newhouse.2024` 统一了不同范数球上的最速下降（:numref:`sec_muon`）；EleutherAI 的 *[Practitioner's Guide to Maximal Update Parameterization](https://blog.eleuther.ai/mutransfer/)* 详述了 $\mu\text{P}$ 坐标校验（:numref:`sec_scaling`）；Google Research 的 *[Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)* :cite:`Godbole.Dahl.Gilmer.ea.2023` 则形式化了贯穿 :numref:`sec_test_models` 与 :numref:`sec_practice` 的科学、干扰与固定超参数之分。

<!--en:efa04b17-->
## 损失曲面

<!--en:d26423de-->
### 高维损失曲面可视化与模式连通性

<!--en:522ac3f4-->
除非按滤波器逐一规范化扰动方向以消除正齐次尺度不变性（$c\,\mathbf{W}_1$ 与 $c^{-1}\mathbf{W}_2$ 计算同一个 ReLU 网络），否则神经网络损失曲面的低维截面极具误导性。借助滤波器规范化切片，:citet:`Li.Xu.Taylor.ea.2018` 表明残差连接（:numref:`sec_resnet`）能将崎岖的非凸曲面抚平为光滑盆地。

<!--en:2382e906-->
尽管两个独立训练网络之间的线性插值会翻越高损失势垒，:citet:`Garipov.Izmailov.Podoprikhin.ea.2018` 与 :citet:`Draxler.Veschgini.Salmhofer.ea.2018` 发现了**模式连通性**：仅带一个拐点的简单分段线性曲线就能沿训练与测试损失始终低平的路径连接独立极小值。:citet:`Entezari.Sedghi.Saukh.ea.2022` 与 :citet:`Ainsworth.Hayase.Srinivasa.2023` 证明，通过置换对称性（:numref:`sec_gd`）对齐隐藏单元后，宽网络之间的线性势垒几乎消失。

<!--en:47554bb1-->
### 平坦极小值与锐度感知最小化（SAM）

<!--en:d8f23678-->
基于更平坦的极小值泛化更好的假设，**锐度感知最小化（SAM）** :cite:`Foret.Kleiner.Mobahi.ea.2021` 先执行一次梯度上升扰动步再求下降梯度（每次更新付出 $2\times$ 梯度代价），从而最小化当前权重周围 $\ell_2$ 球内的最坏情况损失。但需注意，原始海森锐度在逐层重参数化下并不保持不变 :cite:`Dinh.Pascanu.Bengio.ea.2017`。

<!--en:afb51542-->
## 经典二阶与方差缩减方法

<!--en:31c92eb8-->
### 拟牛顿法、线搜索与信赖域方法

<!--en:e5c00a49-->
**拟牛顿法**仅用一阶梯度，从连续割线对 $(\mathbf{x}_{t+1} - \mathbf{x}_t, \mathbf{g}_{t+1} - \mathbf{g}_t)$ 近似逆海森矩阵 $\mathbf{H}^{-1}$。有限内存 BFGS（**L-BFGS**，:citet:`Liu.Nocedal.1989`）以 $O(md)$ 内存保存最近 $m$ 个割线对，是确定性光滑问题的首选方法（:numref:`subsec_mdl-quasi-newton`），但对小批量梯度差分颇为敏感。**线搜索**（借助 Armijo 充分下降检验动态选取 $\eta_t$）与**信赖域方法**（:numref:`subsec_mdl-trust-region`；Muon 的信赖域分析见 :citet:`Kovalev.2025`）同样擅长确定性优化。

<!--en:332f8348-->
### 无海森优化与无鞍牛顿法

<!--en:77d9f5b1-->
为了在不显式构造 $d \times d$ 海森矩阵的前提下将二阶方法用于深度网络，**无海森优化** :cite:`Martens.2010` 在半正定高斯–牛顿矩阵上利用海森–向量积（:numref:`subsec_mdl-hvp`）以共轭梯度近似求解 $\mathbf{H}\mathbf{d} = -\mathbf{g}$；而**无鞍牛顿法** :cite:`Dauphin.Pascanu.Gulcehre.ea.2014` 在低维 Krylov 子空间上用 $|\mathbf{H}|^{-1}$ 预条件，使负曲率方向排斥而非吸引迭代点。

<!--en:c6c4d065-->
### 随机收敛速率与方差缩减

<!--en:13a971b4-->
对一般凸目标，小批量 SGD 达到极小极大最优的 $O(1/\sqrt{T})$ 速率 :cite:`Nemirovski.Yudin.1983`（:numref:`subsec_mdl-fixed-budget-rates`）；对非凸光滑目标，则保证 $\min_{t \le T} \mathbb{E}[\|\nabla f(\mathbf{x}_t)\|^2] = O(1/\sqrt{T})$ :cite:`Ghadimi.Lan.2013`（:numref:`subsec_mdl-nonconvex-sgd`）。Polyak–Ruppert 迭代平均 :cite:`Polyak.Juditsky.1992` 达到最优渐近协方差（:numref:`subsec_practice-weight-averaging`）。在有限数据集上，**SVRG** :cite:`Johnson.Zhang.2013`（:numref:`sec_mdl-variance-reduction`）通过周期性全量控制变量消除稳态噪声球，但数据增广与快速漂移的特征限制了它在深度学习中的实效。

<!--en:50312ace-->
## 矩阵与结构化优化器

<!--en:97ac58c1-->
* **自然梯度、K-FAC 与 SOAP**：**自然梯度** :cite:`Amari.1998` 用逆费希尔信息矩阵预条件更新，在输出分布空间中度量步长。**K-FAC** :cite:`Martens.Grosse.2015` 将逐层费希尔块近似为输入协方差与输出梯度协方差的 Kronecker 积（:numref:`subsec_mdl-preconditioning-ladder`），而 **SOAP** :cite:`Vyas.Morwani.Zhao.ea.2024` 在 Shampoo 左右预条件子 :cite:`Gupta.Koren.Singer.2018` 的特征基中运行 Adam。

<!--en:5efd2c20-->
* **理解与缩放 Muon**：:citet:`Wang.Zhang.Li.ea.2025` 将 Muon 相比 AdamW 的加速归因于尾部特征上的关联记忆投影（注意力值/输出矩阵与 MLP 矩阵），呼应了 Adam 在低频词元上胜过 SGD 的优势 :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`；:citet:`Shah.Polloreno.Stratos.ea.2025` 则发现 Muon 在比 AdamW 更大的批量大小下仍保持高数据效率。**Scion** :cite:`Pethick.Xie.Antonakopoulos.ea.2025` 将算子范数最速下降推广至每一层（包括嵌入层与读出头），无需回退到 AdamW。

<!--en:88a4ea64-->
* **高效与分布式正交化**：**Polar Express** :cite:`Amsel.Persson.Musco.ea.2026` 与 :citet:`Cesista.You.Jordan.2025` 优化了逐步 Newton–Schulz 多项式系数（:numref:`fig_opt_ns_maps`），:citet:`Kim.Oh.2026` 分析了不精确 $q$ 步正交化下的收敛性，而 **Dion** :cite:`Ahn.Xu.Abreu.ea.2025` 对低秩动量近似做正交化，以降低分片训练中的跨设备通信开销。

<!--en:aa166138-->
## 调度、平均与大规模基准

<!--en:1080d580-->
* **热重启、无调度优化与模型汤**：余弦退火最初配合周期性热重启提出（**SGDR**，:citet:`Loshchilov.Hutter.2016`），催生了跨周期平均预测的**快照集成** :cite:`Huang.Li.Pleiss.ea.2017`；而**模型汤** :cite:`Wortsman.Ilharco.Gadre.ea.2022` 则平均从同一初始化微调所得各模型的权重。**无调度 SGD 与 AdamW** :cite:`Defazio.Yang.Mehta.ea.2024` 通过在当前迭代点与滑动迭代平均的插值处求梯度，省去了预设总步数 $T$ 的调度。

<!--en:13afdcce-->
* **批量攀升与缩放定律**：:citet:`Malladi.Lyu.Panigrahi.ea.2022` 推导了批量增大时 Adam 矩参数 $(\beta_1, \beta_2, \epsilon)$ 的完整随机微分方程缩放规则；:citet:`Zhang.Morwani.Vyas.ea.2024` 与 :citet:`Merrill.Arora.Groeneveld.ea.2025` 表明临界批量大小主要随已处理词元数而非模型规模增长；:citet:`Dey.Gosal.Chen.ea.2023`、:citet:`Bi.Chen.Chen.ea.2024` 与 :citet:`Meta.2025` 则记录了生产级大语言模型跨规模的超参数迁移。

<!--en:44a96548-->
* **优化器基准与规程**：一旦以同等力度调优基线的干扰超参数，新优化器（如 LARS/LAMB :cite:`You.Gitman.Ginsburg.2017` 或 NorMuon :cite:`Li.Liu.Liang.ea.2026`）表面上的收益往往缩水乃至消失 :cite:`Nado.Gilmer.Shallue.ea.2021,Schmidt.Schneider.Hennig.2021,Wen.Hall.Ma.ea.2025`。**AlgoPerf** :cite:`Dahl.Schneider.Nado.ea.2023,Kasimbeg.Schneider.Eschenhagen.ea.2025`、语言模型基准套件 :cite:`Semenov.Pagliardini.Jaggi.2025` 以及 **NanoGPT 速通**优化赛道 :cite:`Jordan.2024,Jordan.2026` 等标准化基准强制规定了显式调参预算与统计显著性阈值。最后，公开的 **OPT-175B 训练日志** :cite:`zhang2022opt` 毫不粉饰地逐日记录了大规模训练中的中途损失尖峰、检查点回退与硬件恢复。

<!--en:744960d2-->
[讨论](https://d2l.discourse.group/t/36851)
