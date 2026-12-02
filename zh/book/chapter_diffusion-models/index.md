<!--en:98cdb6cb-->
# 扩散模型

<!--en:ae2dba21-->
:numref:`chap_gans` 中的对抗生成器需要第二个网络——判别器或评判器，因为将噪声映射到数据的生成器缺乏直接的回归目标。扩散模型与流匹配模型通过对每个训练样本逐步施加高斯噪声来构造回归目标。逆转一小步高斯加噪过程，需要估计给定加噪观测下干净数据的条件期望。

<!--en:0904a9bc-->
这一视角统一了三条研究主线：非平衡热力学与去噪扩散概率模型（DDPM）:cite:`sohl2015deep,ho2020denoising`、基于分数的生成建模 :cite:`song2019generative,song2021score`，以及流匹配或随机插值 :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023`。在这三种表述中，单个神经网络在每个噪声水平 $t \in [0, 1]$ 上学习预测干净数据（或等价地预测所加噪声、分数 $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$ 或沿路径的速度），随后由数值采样器将这些预测从 $t = 1$ 处的纯噪声反向积分回 $t = 0$ 处的数据。

<!--en:d29c91cc-->
以回归取代对抗极小极大目标解决了 GAN 的三项局限：训练只需单个由平方误差优化的网络；加权回归损失给出了对数似然的变分界（并通过概率流 ODE 得到精确对数似然）；似然目标会惩罚遗漏模式。全章中，我们的默认表述沿线性路径 $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 回归速度 :cite:`Esser.Kulal.Blattmann.ea.2024`，同时并行介绍 DDPM 在保方差路径上的噪声预测器。

<!--en:bcfb3e03-->
前三节在二维三峰高斯混合分布上展开完整的数学与算法核心，该分布的真实密度、分数、后验均值与速度场均具有闭式解。:numref:`sec_diffusion-images` 转向 Fashion-MNIST 图像，引入时间条件 U-Net、Fréchet 距离评估与无分类器引导。接下来的四节依次考察采样器（:numref:`sec_diffusion-samplers`）、似然界与设计空间（:numref:`sec_diffusion-design-space`）、潜在扩散与 Transformer 主干（:numref:`sec_diffusion-latent`），以及基于流映射的少步蒸馏（:numref:`sec_diffusion-few-step`）。最后，:numref:`sec_diffusion-discrete` 以词元掩码取代高斯噪声，将扩散推广至离散词元。更详尽的数学证明见 :numref:`chap_mdl-dynamics`，外部教程、课程与参考实现汇总于 :numref:`sec_diffusion-further-reading`。

<!--en:ff904380-->
扩散与基于流的生成模型<br>**去噪与分数 · 高斯概率路径 · ODE 与 SDE 积分 · U-Net 与 DiT · 快速采样器 · 离散掩码**

<!--en:76656029-->
::: {.slide title="为何扩散模型能取代对抗极小极大博弈"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:14851172-->
将随机噪声映射到数据的生成器没有直接监督目标，迫使 GAN 训练一个相互竞争的判别器。渐进式高斯加噪在每个噪声水平上都构造出显式的回归目标：

<!--en:69e4cf4b-->
- **单网络回归**：将训练样本 $\mathbf{x}_0$ 破坏为 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，使单个网络可通过平方误差直接回归干净数据点、所加噪声、分数或速度。

<!--en:d614b1a5-->
- **精确似然与变分界**：加权去噪损失界定负对数似然 $-\log p_{\boldsymbol\theta}(\mathbf{x}_0)$，而确定性概率流 ODE 经变量替换给出精确对数密度。

<!--en:9b7f684b-->
- **模式覆盖保障**：最小化期望负对数似然 $\mathbb{E}_p[-\log p_{\boldsymbol\theta}] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$ 会严厉惩罚遗漏任何数据模式。

<!--en:62dbfe0d-->
::: {.slide title="高斯路径与共享的对数信噪比时钟"}

<!--en:7dd17f06-->
[前向加噪与时间约定]{.kicker}

<!--en:3958f321-->
本章中每个连续模型都在 $t = 0$ 处的干净数据与 $t = 1$ 处的标准高斯噪声 $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 之间插值：

<!--en:4e3aa045-->
- **线性路径（流匹配默认）**：$\alpha_t = 1 - t$ 且 $\sigma_t = t$，每对训练样本以恒定条件速度 $\dot{\mathbf{x}}_t = \boldsymbol\epsilon - \mathbf{x}_0$ 运动。

<!--en:e712d695-->
- **保方差（VP）路径（DDPM）**：$\alpha_t^2 + \sigma_t^2 = 1$，在 $T = 1{,}000$ 个离散前向步骤中保持单位方差。

<!--en:46f3992f-->
- **规范对数信噪比时钟**：$\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ 从 $t = 0$ 处的 $+\infty$ 单调降至 $t = 1$ 处的 $-\infty$；采样器始终从 $t = 1$ 反向积分至 $t = 0$。

<!--en:172b8637-->
::: {.slide title="同一个后验均值统一四种回归目标"}

<!--en:75ce520f-->
[数学核心]{.kicker}

<!--en:552bed7f-->
由于平方误差被给定输入下的条件期望唯一最小化，在逐样本目标上训练即可恢复后验均值 $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$：

<!--en:0c6810e1-->
- **Tweedie 恒等式**：干净点的后验均值与噪声的后验均值 $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ 决定了边缘密度 $p_t$ 的分数：
  $$\nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t) = -\frac{\hat{\boldsymbol\epsilon}(\mathbf{x}_t)}{\sigma_t}$$

<!--en:e7977c67-->
- **仿射目标等价性**：由于 $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$，干净预测 $\hat{\mathbf{x}}_0$、噪声 $\hat{\boldsymbol\epsilon}$、分数 $\nabla \log p_t$ 与边缘速度 $\mathbf{u}_t = \dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$ 互为仿射重参数化。

<!--en:e8d2cc35-->
- **逆时积分**：数值 ODE 或 SDE 求解器将 $\mathbf{u}_t(\mathbf{x})$ 从 $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 积分至 $\mathbf{x}_0$。

<!--en:9f3d2260-->
::: {.slide title="跨文献转换时间约定"}

<!--en:7c962db8-->
[阅读扩散与流匹配论文]{.kicker}

<!--en:19cde150-->
扩散论文将干净数据置于 $t = 0$，而许多流匹配论文反转时钟并将噪声置于 $t = 0$：

<!--en:9dc1a6ff-->
- **本书约定（扩散标准）**：干净数据位于 $t = 0$（$\mathbf{x}_0$），纯噪声位于 $t = 1$（$\mathbf{x}_1 = \boldsymbol\epsilon$），生成过程从 $t = 1$ 向下积分至 $t = 0$。

<!--en:9df74f98-->
- **转换流匹配论文**：将其时间 $t_{\textrm{FM}}$ 替换为 $1 - t$，将初始噪声 $\mathbf{x}_0^{\textrm{FM}}$ 映射为 $\boldsymbol\epsilon$、目标数据 $\mathbf{x}_1^{\textrm{FM}}$ 映射为 $\mathbf{x}_0$，并将每个速度向量取反（$\mathbf{v}_t^{\textrm{FM}} = -\mathbf{u}_{1-t}$）。

<!--en:c84ca325-->
- **借助对数信噪比校验**：始终确认论文中的 $t = 0.8$ 对应高信噪比（$\lambda > 0$，以数据为主）还是低信噪比（$\lambda < 0$，以噪声为主）。

<!--en:7818f8e3-->
::: {.slide title="贯穿第 §{num:chap_diffusion} 章的具体基准"}

<!--en:f3f40f68-->
[实证检验]{.kicker}

<!--en:12d83417-->
每条理论结论与架构选择都在具备精确参照或校准特征指标的受控基准上检验：

<!--en:675e2b20-->
- **二维三峰高斯混合（§{sec_diffusion-denoising}–§{num:sec_diffusion-integration}、§{sec_diffusion-design-space}、§{sec_diffusion-few-step}）**：权重 $(0.5, 0.3, 0.2)$、宽度 $s = 0.5$，其精确密度、分数、后验均值、速度与熵（$\approx 2.5$ 奈特）均有闭式解。

<!--en:8cfbe205-->
- **Fashion-MNIST 像素与潜在空间（§{sec_diffusion-images}–§{num:sec_diffusion-few-step}）**：$[-1, 1]$ 中的 $28 \times 28$ 图像及 $7 \times 7 \times 4$ VAE 潜在表示，以 Fréchet 距离（FD）对照有限样本真实对真实下限评估。

<!--en:086ba720-->
- **离散词元序列（§{sec_diffusion-discrete}）**：经词元掩码 $[\textrm{M}]$ 破坏的量化 $32 \times 32$ 网格点对与 784 词元二值服饰图像。

<!--en:abec5550-->
::: {.slide title="第 §{num:chap_diffusion} 章路线图：从分数匹配到词元"}

<!--en:123f19cf-->
[学习指南]{.kicker}

<!--en:61afbee2-->
- **§§{sec_diffusion-denoising}–§{num:sec_diffusion-integration} 核心理论**：去噪分数匹配、Tweedie 公式、高斯路径（$\lambda_t$）与逆向 ODE/SDE 输运（训练好的 MLP 在 $0.004$ 内匹配二维精确权重）。

<!--en:a2ad194e-->
- **§§{sec_diffusion-images}–§{num:sec_diffusion-design-space} 图像、快速求解器与设计空间**：U-Net + CFG（$\approx 90\%$ 类别一致性）、20-NFE Heun 与多步求解器、连续 ELBO（$w(\lambda) \equiv 1$）与 EDM 预处理。

<!--en:1d327088-->
- **§§{sec_diffusion-latent}–§{num:sec_diffusion-discrete} 潜在空间、少步蒸馏与离散词元**：KL-自编码器 + `adaLN-Zero` DiT（FLOPs 降低 $>10\times$）、双时间流映射蒸馏（$2$ 次跳跃匹敌 $15$ 步 Euler）与吸收态掩码扩散（$0.17$ bpp）。
