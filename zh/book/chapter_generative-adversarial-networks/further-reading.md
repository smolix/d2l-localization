<!--en:7902ddfd-->
# 延伸阅读

<!--en:34c6c7c0-->
本节将本章的核心概念（密度比估计、散度形式、相对目标函数、梯度惩罚与对抗后训练）与更广泛的文献及开源实现联系起来。

<!--en:2683e95e-->
## 推荐入门资料与代码库

<!--en:e2cac79e-->
1. **局部收敛性与梯度惩罚**：:citet:`Mescheder.Geiger.Nowozin.2018` 证明了 :numref:`sec_gan_convergence` 引用的局部收敛定理，指出在权重裁剪与以 1 为中心的惩罚（WGAN-GP）失效之处，零中心梯度惩罚（$R_1$ 与 $R_2$）能够稳定平衡点附近的交替梯度更新。他们的 [GAN stability 代码库](https://github.com/LMescheder/GAN_stability) 包含了 Dirac-GAN 与 $R_1$/$R_2$ 正则项的实现。

<!--en:16e9e296-->
2. **现代化 GAN 基线**（R3GAN）：:citet:`Huang.Gokaslan.Kuleshov.ea.2024` 将相对配对损失与 $R_1 + R_2$ 惩罚及现代卷积块结合，证明良好正则化的目标函数可以省去早期 GAN 中诸多特设的架构稳定技巧（[官方 R3GAN 代码库](https://github.com/brownvc/R3GAN)）。

<!--en:971361fe-->
3. **评估指标**（精确率、召回率、FID、KID）：:citet:`Kynkaanniemi.Karras.Laine.ea.2019` 提出了 :numref:`subsec_gan_precision_recall` 中的 $k$-NN 精确率与召回率指标，将样本保真度与模式覆盖度分离开来。[StyleGAN3 代码库](https://github.com/NVlabs/stylegan3) :cite:`Karras.Aittala.Laine.ea.2021` 提供了完整规模 FID、KID、精确率与召回率的参考实现。

<!--en:fda0b759-->
4. **对抗扩散蒸馏**：DMD2 :cite:`Yin.Gharbi.Park.ea.2024` 将分布匹配分数蒸馏与针对真实图像训练的判别器相结合，使单步学生生成器能够超越其多步扩散教师。

<!--en:e9b7586f-->
5. **交互式可视化与历史综述**：[NIPS 2016 教程](https://arxiv.org/abs/1701.00160) :cite:`Goodfellow.2016` 与 [ganhacks 清单](https://github.com/soumith/ganhacks) 记录了早期 GAN 训练的经验法则，而 [GAN Lab](https://poloclub.github.io/ganlab/) :cite:`Kahng.Thorat.Chau.ea.2018` 可在浏览器中直观演示二维生成器与判别器的动力学。在一项大规模基准评测中，:citet:`Lucic.Kurach.Michalski.ea.2018` 表明在相同的超参数调优预算下，多种对抗目标（:numref:`sec_gan_objectives`）能取得相近的 FID。

<!--en:9a32726f-->
## 目标函数与极小极大动力学

<!--en:0ad069d1-->
- **最小二乘 GAN**（LSGAN）**编码方案**：:numref:`sec_gan_objectives` 展示了 0–1 最小二乘判别器对应 $\tfrac14 \chi^2(p \,\|\, m)$。:citet:`Mao.Li.Xie.ea.2017` 分析了一般的目标标签 $b$（真实）、$a$（伪造）与 $c$（生成器目标），证明在最优评判器下，生成器目标化简为 $\tfrac14 (a + b - 2c)^2 + \tfrac14 (b - a)^2 \chi^2(p \,\|\, m)$——对任意 $b \neq a$ 都是同一 $\chi^2$ 散度的正倍数。

<!--en:66c091ce-->
- **$f$-GAN 的输出激活函数**：为确保评判器输出 $t$ 落在凸共轭 $f^*(t)$ 有限的定义域内（:numref:`sec_gan_objectives`），:citet:`Nowozin.Cseke.Tomioka.2016` 对原始网络输出 $v$ 施加与散度域匹配的输出激活 $t(v)$：前向 KL 取恒等映射，反向 KL 取 $-e^{-v}$（$t < 0$），Jensen–Shannon 取 $\log 2 - \mathrm{softplus}(-v)$（$t < \log 2$）。

<!--en:5d940e57-->
- **一般相对散度**：:citet:`Jolicoeur-Martineau.2020` 证明，只要凹收益函数 $\ell$ 满足 $\ell(0) = 0$、$\ell'(0) \neq 0$ 且 $\sup_{t > 0} \ell(t) > 0$，相对配对目标（:numref:`sec_gan_relativistic`）经校准后的最优值就构成一个有效散度。

<!--en:83ff3113-->
- **双线性极小极大问题的优化算法**：在双线性问题 $\min_\theta \max_\psi \theta\psi$ 上，步长为 $h$ 的同步梯度下降每步会将到原点的距离放大 $\sqrt{1 + h^2}$ 倍。*外梯度*（extragradient）法 :cite:`Korpelevich.1976` 在前瞻试探点处计算梯度，对 $0 < h < 1$ 将距离收缩 $\sqrt{1 - h^2 + h^4} < 1$ 倍。*乐观梯度下降* :cite:`Daskalakis.Ilyas.Syrgkanis.ea.2018` 利用上一步梯度近似前瞻，而负动量 :cite:`Gidel.Askari-Hemmat.Pezeshki.ea.2019` 可稳定交替更新。这些方法修改的是优化器，而大规模图像 GAN 则倾向于通过 $R_1$/$R_2$ 梯度惩罚修改目标函数（:numref:`sec_gan_convergence`）。

<!--en:6dbea5a1-->
## 固定差异度量与学习差异度量

<!--en:cef17807-->
能否不借助评判器网络，直接针对固定的双样本距离训练生成器？生成矩匹配网络 :cite:`Li.Swersky.Zemel.2015` 最小化固定核 MMD（:numref:`sec_gan_objectives`），隐式最大似然估计（IMLE）:cite:`Li.Malik.2018` 将每个真实样本与其最近的生成样本配对以防止模式遗漏，切片 Wasserstein 生成器 :cite:`Deshpande.Zhang.Schwing.2018` 则在随机投影上平均一维最优传输距离。但在自然图像上，固定像素空间核与随机投影难以刻画感知差异，这促使了 MMD-GAN 中的对抗核学习 :cite:`Li.Chang.Cheng.ea.2017,Binkowski.Sutherland.Arbel.ea.2018`。

<!--en:acd8039a-->
## 架构、特征空间与数据效率

<!--en:cff84a2d-->
- **架构演进**（2015–2021）：从 DCGAN :cite:`Radford.Metz.Chintala.2015` 到 R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` 之间，架构创新不断提升训练稳定性与高分辨率合成能力，包括渐进式增长 :cite:`Karras.Aila.Laine.ea.2017`、SAGAN 与 BigGAN 中的谱规范化及自注意力 :cite:`Miyato.Kataoka.Koyama.ea.2018,Zhang.Goodfellow.Metaxas.ea.2019,Brock.Donahue.Simonyan.2019`，以及 StyleGAN 的潜在映射网络、风格调制/解调与无混叠重采样 :cite:`Karras.Laine.Aila.2019,Karras.Laine.Aittala.ea.2020,Karras.Aittala.Laine.ea.2021`。

<!--en:65c9d879-->
- **特征空间与指标陷阱**：:citet:`Kynkaanniemi.Karras.Aittala.ea.2023` 表明 Inception-v3 特征深受 ImageNet 类别边界影响，而自监督 DINOv2 特征与人类感知判断更一致 :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Karras.Aittala.Kynkaanniemi.ea.2024`。此外，带混叠的图像缩放会扭曲 FID :cite:`Parmar.Zhang.Zhu.2022`，且有限样本 FID 偏差按 $O(1/n)$ 缩放，其斜率依赖具体模型 :cite:`Chong.Forsyth.2020`。

<!--en:4d1bda5c-->
- **评判器中的预训练特征**：Projected GAN :cite:`Sauer.Chitta.Muller.ea.2021` 与 StyleGAN-T :cite:`Sauer.Karras.Laine.ea.2023` 在冻结的预训练视觉主干之上施加轻量判别头，从而加速收敛；采用此类方法时，评估务必使用独立的特征提取器。

<!--en:caecb887-->
- **摊销梯度惩罚**：由于 $R_1$ 与 $R_2$ 需要穿过评判器执行二阶反向传播，StyleGAN2 每隔 16 个小批量才计算一次惩罚（*惰性正则化*，:citet:`Karras.Laine.Aittala.ea.2020`），而大型视频扩散后训练则在微小高斯输入扰动下用有限差分近似 $R_1$ :cite:`Lin.Xia.Ren.ea.2025`。

<!--en:42142a37-->
- **无泄漏数据增广**：在小数据集上，评判器会迅速记忆训练图像（:numref:`sec_dcgan`）。自适应判别器增强（ADA）:cite:`Karras.Aittala.Hellsten.ea.2020` 与 DiffAugment :cite:`Zhao.Liu.Lin.ea.2020` 在梯度路径内对真实与生成图像同时施加可逆的*无泄漏*变换，从而在不破坏目标分布的前提下抑制评判器过拟合。

<!--en:84f41cf8-->
## 条件控制、图像翻译与现代混合系统

<!--en:2a5e6f9e-->
- **特征调制层**：:numref:`sec_gan_conditional` 中的逐通道仿射调制 $a(c) \odot h + b(c)$ 以不同形态出现在条件批量规范化 :cite:`De-Vries.Strub.Mary.ea.2017`、FiLM :cite:`Perez.Strub.De-Vries.ea.2018`、用于风格迁移的自适应实例规范化（AdaIN）:cite:`Huang.Belongie.2017`，以及用于语义图像合成的空间变化 SPADE :cite:`Park.Liu.Wang.ea.2019` 中。

<!--en:d13d9eec-->
- **成对与非成对图像翻译**：Pix2pix :cite:`Isola.Zhu.Zhou.ea.2017` 将 U-Net 生成器与图像块级判别器（PatchGAN）配对，以锐化 $L_1$ 重建结果。CycleGAN :cite:`Zhu.Park.Isola.ea.2017` 通过施加循环一致性（$F(G(x)) \approx x$）将翻译推广至非成对域，不过当两个域的熵不同时，循环一致映射可能把源域信息隐藏在高频隐写扰动中 :cite:`Chu.Zhmoginov.Sandler.2017`。

<!--en:900beb96-->
- **词元化器、少步蒸馏与声码器**：在视觉词元化器（VQGAN、ViTok）中，对抗解码器损失以逐像素 PSNR 换取更高的感知重建质量 :cite:`Esser.Rombach.Ommer.2021,Hansen-Estruch.Yan.Chung.ea.2025,Hansen-Estruch.Chen.Ramanujan.ea.2026`。在扩散蒸馏中，LADD :cite:`Sauer.Boesel.Dockhorn.ea.2024`（用于 FLUX.1-schnell，:citet:`BlackForestLabs.2024`）与 SDXL-Lightning :cite:`Lin.Wang.Yang.2024` 直接在潜在空间或图像块空间施加判别器，而 MeanFlow :cite:`Geng.Deng.Bai.ea.2025` 与连续时间一致性模型 :cite:`Lu.Song.2025` 则探索无需评判器的少步回归目标。在语音合成方面，RAF :cite:`Lee.Choi.2026` 使用 :numref:`sec_gan_relativistic` 的相对配对目标升级了 BigVGAN :cite:`Lee.Ping.Ginsburg.ea.2023`。

<!--en:d598dcf4-->
- **将似然模型用作隐式评判器**（DDO）：直接判别优化 :cite:`Zheng.Chen.Chen.ea.2025` 通过将评判器本身参数化为对数似然比 $D_\theta(x) = \beta \log(q_\theta(x) / q_{\textrm{ref}}(x))$，相对冻结的参考副本 $q_{\textrm{ref}}$ 微调似然模型或扩散模型 $q_\theta$，从而省去了单独的判别器网络（练习 :exref:`ex_adversarial-losses-ddo-plays-log-loss`）。

<!--en:78ea4de4-->
[讨论](https://d2l.discourse.group/t/36874)
