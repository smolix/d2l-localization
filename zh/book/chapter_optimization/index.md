<!--en:5ef9f633-->
# 优化算法

<!--en:267e3a3d-->
前几章中的每个深度网络都沿用了标准训练方案——例如动量为 $0.9$ 的小批量 SGD，或配合线性预热与余弦衰减的 AdamW（:numref:`sec_training_recipes`）。训练发散到 `nan` 时，我们调低学习率；进展停滞时，我们调整调度或批量大小。本章打开优化器的黑盒，回答三个实践问题：究竟是什么决定了最大安全学习率以及其下的收敛速度？现代训练方案中的每个组件如何重塑更新步？当模型与批量大小增长时，这些超参数又该如何随之缩放？

<!--en:a1cfb999-->
梯度下降本身早于现代计算时代：Augustin-Louis Cauchy 于 1847 年提出它以计算行星轨道，而 Herbert Robbins 与 Sutton Monro 于 1951 年分析了噪声观测下采用衰减步长的求根方法。无论在经典还是现代场景中，两大根本障碍始终制约着所有基于梯度的优化器：

<!--en:20853ff6-->
1. **病态条件（曲率不均）**：当损失曲面在某些方向陡峭弯曲、在另一些方向平缓伸展时，小到足以在最陡方向保持稳定的学习率，在最平缓方向上只能龟速前行。

<!--en:6d77785d-->
2. **梯度噪声**：由于梯度由有限小批量而非全量数据集估计而来，每次更新都携带采样方差，使恒定步长的迭代点无法在极小值处静止。

<!--en:7f987165-->
![横纵曲率相差 $20$ 倍（$\kappa = 20$）的山谷上的两大障碍。左图：梯度下降沿陡峭方向来回折返，沿平缓方向缓步挪动。右图：在噪声梯度与恒定步长下，迭代点抵达极小值附近却永不静止，而在噪声球内徘徊（虚线椭圆为两倍标准差）。](../img/mdl-opt-two-obstacles.svg)

<!--en:2eb95fef-->
:numref:`fig_opt_two_obstacles` 在同一个二维山谷上展示了这两大障碍。现代优化器中的每一项设计选择都通过三个杠杆直击其中之一：

<!--en:02b01f48-->
* **更新方向**：动量法（:numref:`sec_momentum`）、Adam 与 AdamW 等自适应逐坐标方法（:numref:`sec_adam`），以及 Muon 等矩阵级正交化方法（:numref:`sec_muon`），用经过预条件或平滑的方向替代原始梯度，从而沿病态山谷更快前行。

<!--en:26068e71-->
* **步长调度**：学习率预热、余弦或线性衰减以及预热–稳定–衰减（WSD）调度（:numref:`sec_scheduler`）在前期快速穿越与后期低噪声收敛之间取得平衡。

<!--en:52fc5741-->
* **小批量大小与缩放**：临界批量大小（:numref:`sec_batch_size`）决定了增大小批量何时不再减少优化步数，而最大更新参数化（$\mu\text{P}$，:numref:`sec_scaling`）让在小代理模型上调好的学习率能够直接迁移到宽得多的网络上。

<!--en:30161f0b-->
我们通过将解析模型（条件数 $\kappa = 20$ 的二维二次山谷）与 :numref:`sec_test_models` 引入的两个神经网络基准上的系统实证测量相结合来展开每种方法：卷积分类器 `FashionCNN` 与字节级 Transformer 语言模型 `TinyLM`。最后，:numref:`sec_practice` 将梯度裁剪、权重平均与超参数缩放整合成一套端到端规程，用于配置与诊断大规模训练运行。

<!--en:4583ac54-->
本章假设读者熟悉梯度、对称矩阵的特征值以及基础小批量 SGD（:numref:`subsec_linear-regression-minibatch-sgd`）。凡是能直接指导超参数选择的推导，我们都会在文中简洁给出；较长的数学证明则留待 :numref:`chap_mdl-optimization`。教材、论文与实践手册的带注参考文献汇总于 :numref:`sec_optimization-further-reading`。

<!--en:544e580a-->
优化算法：几何、随机性与缩放<br>**病态条件 · 梯度噪声 · 动量 · AdamW 与 Muon · 调度 · 临界批量大小 · μP**

<!--en:1ff56a59-->
::: {.slide title="两大障碍制约着每个深度学习优化器"}

<!--en:acc8203e-->
[核心问题]{.kicker}

<!--en:b9b351be-->
- **障碍 1 — 病态条件（$\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$）**：
  - 在 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$（$\lambda_1 = 0.2, \lambda_2 = 4, \kappa = 20$）上，沿 $x_2$ 的稳定性将步长封顶于 $\eta < 2/\lambda_2 = 0.5$，迫使 $x_1$ 每步收缩 $<10\%$（降至 $1\%$ 误差需 $47$ 步）。

<!--en:550499f4-->
- **障碍 2 — 小批量梯度噪声（$\operatorname{tr}(\boldsymbol{\Sigma})/b$）**：
  - 采样 $b$ 个样本将恒定步长迭代点困在方差为 $\eta\sigma^2 / (2\lambda b)$ 的稳态**噪声球**内。

<!--en:26dd0777-->
- **本章主旨**：现代优化器的每一个杠杆都在攻克这两个瓶颈之一。

<!--en:bdab91cc-->
::: {.slide title="现代训练方案的三大设计杠杆"}

<!--en:49387932-->
[架构框架]{.kicker}

<!--en:80315afc-->
- **1. 更新方向与预条件（§§{sec_momentum}–§{num:sec_muon}）**：
  - 用动量速度（$\mathbf{v}_t$）、逐坐标 RMS 规范化（AdamW）或谱正交化（$\mathbf{U}\mathbf{V}^\top$，Muon）替代 $-\nabla f(\mathbf{x})$。

<!--en:d4d47dfd-->
- **2. 步长调度 $\eta_t$（§{sec_scheduler}）**：
  - 预热期抬升 $\eta_t$ 以压低曲率至 $2/\eta_0$ 以下，保持充裕行进预算 $B_T = \sum_t \eta_t$，末期衰减 $\eta_T \to 0$。

<!--en:347a23e7-->
- **3. 批量大小、宽度缩放与护栏（§§{sec_batch_size}–§{num:sec_practice}）**：
  - 按 $b_{\text{noise}}$ 匹配 $b$，经由 $\mu\text{P}$（$\eta/m$）跨宽度迁移学习率，并以全局范数裁剪与权重 EMA 兜底。

<!--en:af68ee7b-->
::: {.slide title="从精确解析模型到神经基准"}

<!--en:b7a658bf-->
[教学方法论]{.kicker}

<!--en:be94bbbe-->
- **解析二次型与线性数据（§§{sec_gd}–§{num:sec_sgd}）**：
  - 在 $\kappa=20$ 山谷与 NASA 翼型数据集（$n=1{,}500, d=6$）上精确求解稳定性上限、$\sqrt{\kappa}$ 临界阻尼以及超额损失 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$。

<!--en:8cabdac7-->
- **两个互补神经网络（§§{sec_test_models}–§{num:sec_practice}）**：
  - **`FashionCNN`（$421\text{K}$ 参数）**：多轮图像分类（$b = 256$ 下 $2{,}000$ 步合 $8.5$ 轮），报告留出测试准确率。
  - **`TinyLM`（$471\text{K}$ / $3.3\text{M}$ 参数）**：WikiText-103 上的单遍字节级 Transformer（各层梯度跨度达 $40\times$）。

<!--en:5ce1636c-->
::: {.slide title="第 §{num:chap_optimization} 章路线图：各节与核心不变量"}

<!--en:d1861b99-->
[章节导图]{.kicker}

<!--en:6dc634f1-->
- **基础与基准（§§{sec_gd}–§{num:sec_test_models}）**：
  - 稳定性 $\eta < 2/\lambda_{\max}$、稳定性边缘 $\lambda_{\max} \approx 2/\eta$、噪声球 $\frac{\eta\sigma^2}{2\lambda b}$、计数路标与 $3\times$ 多种子阈值。

<!--en:46a6adb8-->
- **预条件方向（§§{sec_momentum}–§{num:sec_muon}）**：
  - 动量 $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$（$O(\sqrt{\kappa})$）、AdamW 时间尺度 $\tau = \frac{1}{\eta\lambda}$ 以及 Muon 5 步 Newton–Schulz 正交化 $-\eta\mathbf{U}\mathbf{V}^\top$。

<!--en:4f271e46-->
- **调度、缩放与运维（§§{sec_scheduler}–§{num:sec_practice}）**：
  - 预热 + WSD/余弦预算 $B_T$、临界批量大小 $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$、$\mu\text{P}$ 隐藏层学习率 $\eta/m$、裁剪（$\theta=1$）与权重 EMA。

<!--en:223f6751-->
::: {.slide title="如何研读第 §{num:chap_optimization} 章与数学附录"}

<!--en:123f19cf-->
[学习指南]{.kicker}

<!--en:70b0b512-->
- **核心实践路线（§{sec_gd}–§{sec_adam}、§{sec_scheduler}–§{sec_batch_size}、§{sec_practice}）**：
  - 掌握两大瓶颈（**§{sec_gd}–§{sec_sgd}**）、实验基准方法（**§{sec_test_models}**）、动量与 AdamW（**§{sec_momentum}–§{sec_adam}**）、学习率调度（**§{sec_scheduler}**）、临界批量大小（**§{sec_batch_size}**）与生产诊断（**§{sec_practice}**）。

<!--en:3da22afa-->
- **进阶缩放与矩阵方法（§{sec_muon}、§{sec_scaling}）**：
  - 研读 **§{sec_muon}**（Muon）了解借助 Newton–Schulz 多项式的谱范数最速下降，研读 **§{sec_scaling}**（向上缩放）了解借助 $\mu\text{P}$ 跨宽度零样本迁移学习率。

<!--en:5b1bf5f3-->
- **与后续章节及证明的衔接**：
  - `TinyLM`、其 WikiText-103 字节加载器以及 AdamW/调度框架将在注意力、Transformer、状态空间模型与计算性能各章反复回归。
  - 直接指导超参数选择的简洁推导随文给出；完整收敛性证明与凸分析见**第 §{num:chap_mdl-optimization} 章（*深度学习数学基础：优化*）**。

<!--en:f508964c-->
**下一节（§{sec_gd} 损失曲面与梯度下降）**：方向曲率与条件数 $\kappa = \lambda_{\max}/\lambda_{\min}$ 如何决定最大稳定步长与稳定性边缘。
