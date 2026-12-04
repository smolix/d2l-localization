<!--en:7902ddfd-->
# 延伸阅读

<!--en:243f93d1-->
本节汇总了拓展本章所介绍方法的专著、教程、参考实现以及原始文献。

<!--en:21b2a03a-->
## 专著、课程与代码

<!--en:08face5d-->
- [*The Principles of Diffusion Models*](https://arxiv.org/abs/2510.21890) :cite:`Lai.Song.Kim.ea.2025` 分别沿变分、分数与流三条路径推导扩散模型，并展示它们在何处汇合。

<!--en:7dd3f191-->
- MIT 课程 6.S184 的[讲义、课程视频与实验](https://diffusion.csail.mit.edu/) :cite:`Holderrieth.Erives.2025` 涵盖流匹配、潜在扩散 Transformer 以及离散扩散。

<!--en:7224b94e-->
- [*Diffusion Meets Flow Matching*](https://diffusionflow.github.io/) :cite:`Gao.Hoogeboom.Heek.ea.2024` 借助交互式图表阐明，在调度重标度下 DDIM 与 Euler 流匹配采样器是等价的。

<!--en:94286aad-->
- [*Flow Matching Guide and Code*](https://arxiv.org/abs/2412.06264) :cite:`Lipman.Havasi.Holderrieth.ea.2024` 及其[代码库](https://github.com/facebookresearch/flow_matching)为 :numref:`sec_diffusion-gaussian-paths` 提供了完整证明与参考代码。

<!--en:ecb3c42c-->
- [*Step-by-Step Diffusion*](https://arxiv.org/abs/2406.08929) :cite:`Nakkiran.Bradley.Zhou.ea.2025` 仅用初等概率论（不借助随机微积分）推导出确定性与随机采样器（:numref:`sec_diffusion-integration` 与 :numref:`sec_diffusion-samplers`）。

<!--en:292b57c7-->
- Sander Dieleman 的[博客](https://sander.ai/)探讨了频域去噪 :cite:`Dieleman.2024`、潜在表示 :cite:`Dieleman.2025`、流映射 :cite:`Dieleman.2026` 以及语言建模中的连续与离散扩散之比较 :cite:`Dieleman.2026b`。

<!--en:f4863c1d-->
- 参考实现包括[官方 DDPM 仓库](https://github.com/hojonathanho/diffusion) :cite:`ho2020denoising`、[Score SDE 仓库](https://github.com/yang-song/score_sde_pytorch) :cite:`song2021score` 以及 [MDLM 仓库](https://github.com/kuleshov-group/mdlm) :cite:`Sahoo.Arriola.Schiff.ea.2024`。

<!--en:c50e15d7-->
- [*Deep Generative Models* 课程](https://kuleshov-group.github.io/dgm-website/) :cite:`Kuleshov.2023`、Yang Song 的[基于分数的生成模型教程](https://yang-song.net/blog/2021/score/) :cite:`Song.2021`、Lilian Weng 的 [*What Are Diffusion Models?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) :cite:`Weng.2021` 以及 :citet:`Luo.2022` 均提供了平易近人的分数匹配与变分扩散综述。

<!--en:bad89039-->
有五篇原始论文尤为奠基：:citet:`Karras.Aittala.Aila.ea.2022`（EDM）将采样器、预处理与噪声调度解耦；:citet:`Esser.Kulal.Blattmann.ea.2024`（Stable Diffusion 3）将校正流与多模态扩散 Transformer 结合；:citet:`Lu.Zhou.Bao.ea.2025`（DPM-Solver++）分析引导条件下的高阶求解器；:citet:`Lu.Song.2025`（sCM）在大规模场景下稳定了连续时间一致性模型；而 :citet:`Sahoo.Arriola.Schiff.ea.2024`（MDLM）给出了掩码离散扩散的简洁表述。相邻主题可见 :numref:`sec_gan-further-reading`（对抗蒸馏与分布匹配蒸馏、FID 评估）与 :numref:`sec_mdl-dynamics-further-reading`（指数积分器、分数误差界与 Schrödinger 桥）。

<!--en:0bde3a80-->
## 基于能量的模型与分数匹配

<!--en:358d6d8c-->
**训练基于能量的模型**。:citet:`Song.Kingma.2021` 综述了未归一化密度的最大似然训练方法。对比散度从数据出发初始化短 MCMC 链 :cite:`Hinton.2002`，这会阻碍链在分离模式之间充分混合（:numref:`sec_diffusion-denoising`）；而持久对比散度则在参数更新之间持续保留链状态 :cite:`Tieleman.2008,Du.Mordatch.2019`。

<!--en:2edb1f15-->
**噪声对比估计**。:citet:`Gutmann.Hyvarinen.2012` 并非通过求导消去归一化常数，而是将其视为可学习参数，通过相对已知噪声分布的逻辑回归来训练模型。

<!--en:49172c91-->
**分数匹配的局限**。Fisher 散度对跨低密度山谷的模式权重不敏感（:numref:`sec_diffusion-denoising`），这一现象由 :citet:`Wenliang.Kanagawa.2020` 进行了分析，而 :citet:`Koehler.Heckett.Risteski.2022` 则通过等周常数给出了分数匹配统计效率的界。

<!--en:843ff3c7-->
**噪声阶梯启发式规则**。:citet:`Song.Ermon.2020` 为几何噪声阶梯（:numref:`sec_diffusion-gaussian-paths`）提出了四条实用准则：将最大噪声尺度设为训练样本间最大成对距离、让相邻噪声水平足够接近以使高概率球壳重叠（:numref:`sec_diffusion-gaussian-paths` 的练习 :exref:`ex_gaussian-paths-ladder-spacing`）、调节 Langevin 步长，以及对权重应用指数滑动平均。

<!--en:43c71512-->
**经验贝叶斯**。Tweedie 公式源自经验贝叶斯估计 :cite:`Robbins.1956`，:citet:`Efron.2011` 推广了它在高维估计中校正选择偏差的应用。

<!--en:6b534ab1-->
## 图像网络与引导

<!--en:f06c3c9d-->
**大规模 U-Net 架构**。:citet:`Dhariwal.Nichol.2021`（ADM）以多分辨率注意力、残差重采样与自适应组规范化增强了 DDPM U-Net。:citet:`Karras.Aittala.Lehtinen.ea.2024`（EDM2）重新设计了 U-Net 以保持激活与权重幅值稳定，并引入了基于周期性检查点的事后 EMA 重构。

<!--en:6f1d843b-->
**避免饱和的引导**。过大的引导尺度会使像素强度饱和（:numref:`sec_diffusion-images` 的练习 :exref:`ex_image-diffusion-thresholding`）。:citet:`Sadat.Hilliges.Weber.2025` 将引导更新分解为平行于和正交于条件预测的两个分量，并对平行分量加以阻尼以防止饱和。

<!--en:8ecba538-->
**空间条件控制**。ControlNet :cite:`Zhang.Rao.Agrawala.2023` 通过经零初始化层连接的编码器可训练副本，使预训练文生图模型能够以空间图（边缘、深度、姿态）为条件。

<!--en:d3bea0c1-->
## 评估、记忆与泛化

<!--en:a8fd78b6-->
**提示词对齐**。由于 Fréchet 距离衡量的是分布相似性而非提示词遵循程度，CLIPScore :cite:`Hessel.Holtzman.Forbes.ea.2021` 在联合嵌入空间中度量图像与说明文本的相似度，而 GenEval :cite:`Ghosh.Hajishirzi.Schmidt.2023` 则借助目标检测器检验物体数量、位置与属性。

<!--en:26873971-->
**记忆现象**。:citet:`Carlini.Hayes.Nasr.ea.2023` 从大型文生图模型中提取出了训练图像的近似副本，而 :citet:`Biroli.Bonnaire.deBortoli.ea.2024` 在逆向过程中识别出分别对应类别确定（物种分化）与训练点记忆（坍缩）的不同动力学阶段。

<!--en:f95f5085-->
**去噪器的泛化**。尽管去噪目标的精确经验极小值会记忆有限训练集，:citet:`Bertrand.Gagneux.Massias.ea.2025` 指出仅靠目标噪声不足以解释泛化。在互不相交子集上训练的去噪器学到的分数场几乎相同 :cite:`Kadkhodaie.Guth.Simoncelli.ea.2024`，这在很大程度上受卷积局部性与等变性支配 :cite:`Kamb.Ganguli.2025`；综述可参见 :citet:`Massias.Bertrand.2026`。

<!--en:d29b7e35-->
## 采样器、编辑与逆问题

<!--en:f945cc79-->
**引导采样求解器**。高引导尺度会使高阶噪声预测求解器失稳（:numref:`sec_diffusion-samplers` 的练习 :exref:`ex_samplers-dpm-solver`）。DPM-Solver++ :cite:`Lu.Zhou.Bao.ea.2025` 改用干净图像估计来参数化多步更新，而 UniPC :cite:`Zhao.Bai.Rao.ea.2023` 则加入了零额外开销的校正步。

<!--en:278a52df-->
**ODE 求解器中的随机性**。:citet:`Karras.Aittala.Aila.ea.2022` 在每个 Heun 步前注入少量噪声，而 Restart 采样 :cite:`Xu.Deng.Cheng.ea.2023` 交替执行确定性 ODE 积分与较大幅度的前向加噪跳跃，以收缩累积的离散化误差。

<!--en:c02f2f27-->
**精确反演**。由于 DDIM 反演（:numref:`sec_diffusion-samplers`）在无分类器引导下会累积离散化误差，空文本反演（null-text inversion）:cite:`Mokady.Hertz.Aberman.ea.2023` 围绕无引导轨迹优化无条件嵌入，而 EDICT :cite:`Wallace.Gokul.Naik.2023` 则利用耦合仿射变换实现精确可逆性。

<!--en:d5ace9b1-->
**无需重训练的逆问题求解**。对于去模糊或超分辨率等线性逆问题，扩散后验采样（DPS）:cite:`Chung.Kim.Mccann.ea.2023` 在后验均值 $\hat{\mathbf{x}}_0(\mathbf{x}_t)$ 处近似观测似然梯度，而 DDRM :cite:`Kawar.Elad.Ermon.ea.2022` 则在观测算子的谱域中运行。

<!--en:01e8f000-->
## 调度、加权与似然

<!--en:d3bf9c07-->
**可学习的逆向方差**。在提出余弦调度（:numref:`sec_diffusion-gaussian-paths`）的同时，:citet:`Nichol.Dhariwal.2021` 将逆向方差参数化为 $\tilde\beta_k$ 与 $\beta_k$ 之间的可学习插值，并在变分界上进行训练。

<!--en:ad9f0f6f-->
**Min-SNR 加权**。:citet:`Hang.Gu.Li.ea.2023` 以 $\min(\mathrm{SNR}_t, \gamma)$ 对干净图像平方误差加权（等价于以 $\min(1, \gamma e^{-\lambda})$ 对噪声误差加权），从而防止低噪声步主导梯度更新。

<!--en:189c8f12-->
**似然优化**。变分扩散模型（VDM）:cite:`Kingma.Salimans.Poole.ea.2021` 通过优化噪声调度来最小化 ELBO 估计量的方差；:citet:`Song.Durkan.Murray.ea.2021` 推导了连续时间分数匹配的似然加权调度；:citet:`Zheng.Lu.Chen.ea.2023` 则改进了概率流 ODE 的精确似然训练与评估。

<!--en:6e0a285c-->
## 潜在空间、文本与视频

<!--en:2b27eb53-->
**文本条件控制**。大型文生图模型通过交叉注意力（:numref:`sec_diffusion-latent`）或图文联合自注意力 :cite:`Esser.Kulal.Blattmann.ea.2024` 以冻结的 CLIP :cite:`radford2021learning` 或 T5 :cite:`raffel2020exploring` 文本编码器为条件；:citet:`saharia2022photorealistic` 表明，扩大文本编码器规模比扩大 U-Net 更能提升提示词对齐度。

<!--en:e46427f5-->
**表示对齐与自编码器**。REPA :cite:`Yu.Kwak.Jang.ea.2025` 通过将中间隐藏状态与预训练视觉编码器对齐来加速潜在 DiT 训练。深度压缩自编码器（DC-AE）:cite:`Chen.Cai.Chen.ea.2025` 将空间下采样倍率推升至 $8\times$ 以上，而表示自编码器 :cite:`Zheng.Ma.Tong.ea.2026` 则将冻结语义编码器（如 DINO）与可学习解码器配对。

<!--en:f2481849-->
**视频生成**。视频扩散模型采用 3D 时空自编码器，并在空间与时间维度上使用分解注意力或联合注意力 :cite:`Ho.Salimans.Gritsenko.ea.2022,Blattmann.Dockhorn.Kulal.ea.2023,Polyak.Zohar.Brown.ea.2024`。

<!--en:0456db4f-->
## 少步生成

<!--en:90de5be8-->
**渐进蒸馏与引导蒸馏**。渐进蒸馏 :cite:`Salimans.Ho.2022` 迭代地将教师模型的步数减半，并引入了 $\mathbf{v}$-预测以改善低 SNR 下的数值稳定性。:citet:`Meng.Rombach.Gao.ea.2023` 将无分类器引导蒸馏进以引导尺度 $\gamma$ 为条件的单次前向传递中。

<!--en:510cb2e1-->
**大规模一致性与流映射**。改进一致性训练（iCT）:cite:`Song.Dhariwal.2024` 在离散时间下去除了教师模型，而 sCM :cite:`Lu.Song.2025` 借助三角路径与切向归一化在 ImageNet 规模上稳定了连续时间一致性训练。Improved MeanFlow :cite:`Geng.Lu.Wu.ea.2026` 直接回归瞬时速度，:citet:`Boffi.Albergo.VandenEijnden.2025` 则分析了 欧拉、拉格朗日与复合流映射恒等式下的自蒸馏。

<!--en:cc839eee-->
## 离散扩散

<!--en:ccc7c374-->
**替代核与重掩码**。离散流匹配 :cite:`Gat.Remez.Shaul.ea.2024` 通过单纯形上的概率路径来刻画离散生成。均匀破坏核允许在任意步骤修改词元，:citet:`Sahoo.Deschenaux.Gokaslan.ea.2025` 将均匀离散扩散与阈值化高斯扩散联系起来。ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025` 将重掩码引入吸收态扩散，而 :citet:`Kim.Shah.Kontonis.ea.2025` 展示了按置信度排序解掩码在数独等推理任务上的显著效果。

<!--en:badadf1b-->
**扩散语言模型**。LLaDA :cite:`Nie.Zhu.You.ea.2025` 从零训练了一个 8B 掩码扩散语言模型，而 Dream :cite:`Ye.Xie.Zheng.ea.2025` 则从自回归检查点初始化。块扩散 :cite:`Arriola.Gokaslan.Chiu.ea.2025` 将块间自回归生成与块内并行扩散结合起来，Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` 则加入了 KV 缓存复用（:numref:`sec_kv-cache`）。:citet:`Zheng.Chen.Mao.ea.2025` 提醒，32 位 Gumbel-max 采样会人为降低采样温度，使报告的生成困惑度看似更优，却以牺牲样本熵为代价。

<!--en:224e09cf-->
## 后训练与视觉、文本之外的应用

<!--en:6f051c20-->
**强化学习与偏好优化**。DDPO :cite:`Black.Janner.Du.ea.2024` 与 Flow-GRPO :cite:`Liu.Liu.Liang.ea.2025` 将策略梯度更新（:numref:`sec_rl_sequences`）应用于扩散与流模型的随机逆向转移。Diffusion-DPO :cite:`Wallace.Dang.Rafailov.ea.2024` 通过以扩散 ELBO 替代难以计算的模型对数似然，将直接偏好优化引入扩散模型。

<!--en:aafea46a-->
**音频、机器人与蛋白质**。DiffWave :cite:`Kong.Ping.Huang.ea.2021` 将扩散应用于原始音频波形。扩散策略 :cite:`Chi.Feng.Du.ea.2023` 以视觉观测为条件对多模态机器人动作轨迹建模，避免了直接 MSE 策略回归中的模式平均失效。多模态蛋白质模型 :cite:`Campbell.Yim.Barzilay.ea.2024` 联合扩散连续的 3D 原子坐标与离散的氨基酸序列。

<!--en:f75d086a-->
[讨论](https://d2l.discourse.group/t/36894)
