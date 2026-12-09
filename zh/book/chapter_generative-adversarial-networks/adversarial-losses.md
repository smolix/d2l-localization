<!--en:459023a5-->
# 超越 GAN 的对抗损失

<!--en:406dbd51-->
预测房价等单个标量时，最小化均方误差（$L_2$ 损失）是标准做法。但在条件图像生成问题上——例如超分辨率（将低分辨率缩略图 $c$ 映射为高分辨率图像 $x$）或草图转照片（pix2pix，:citet:`Isola.Zhu.Zhou.ea.2017`）——逐像素 $L_2$ 与 $L_1$ 回归损失会产生模糊输出。许多截然不同的高分辨率纹理都对应同一个低分辨率输入，最小化逐像素平方误差迫使网络输出它们的条件均值 $\mathbb{E}[x \mid c]$——一种不属于任何合理清晰图像的模糊结果。将回归损失与评判输出在条件 $c$ 下是否逼真的判别器 $D(x, c)$ 配对，即可恢复锐利的高频细节。

<!--en:dcf38e64-->
这一机制解释了为何尽管扩散模型与流匹配模型（:numref:`chap_diffusion`）已取代独立 GAN 成为通用图像合成的主力，对抗损失依然被广泛使用。学习到的判别器仍在训练从多步扩散模型蒸馏出的单步生成器、潜在扩散模型所依赖的图像自编码器（词元化器），以及从频谱图重建语音波形的神经音频声码器。下面我们在极简双峰回归问题上分析条件均值平均效应，展示为何缺少判别器时从高噪声去噪教师蒸馏的单步学生会坍缩至条件均值，并总结对抗损失在现代生成流水线中的应用。

<!--en:0682ddb2-->
## 条件均值与多峰目标

<!--en:b39714c3-->
### 条件均值分解

<!--en:2feda223-->
设 $g(c)$ 是在给定条件 $c$ 下对 $x$ 的确定性预测器，并记 $\mu(c) = \mathbb{E}[x \mid c]$ 为条件均值。在 $\mathbb{E}[\|x - g(c)\|^2]$ 内部加减 $\mu(c)$ 后，交叉项 $2\,\mathbb{E}[\langle x - \mu(c), \mu(c) - g(c) \rangle] = 0$（由给定 $c$ 的迭代期望法则）消去，留下正交分解：

<!--en:f8046c22-->
第一项是不可约的条件方差 $\operatorname{Var}(x \mid c)$，第二项是 $g(c)$ 与 $\mu(c)$ 之间的平方距离。因此，平方误差被条件均值 $g^\star(c) = \mu(c)$ 唯一最小化。当 $p(x \mid c)$ 单峰且集中时，$\mu(c)$ 是有代表性的目标；当 $p(x \mid c)$ 多峰时，$\mu(c)$ 会落入模式之间的低密度空区。将 $L_2$ 替换为 $L_1$ 损失 $\mathbb{E}[|x - g(c)|]$ 只是把条件均值换成逐坐标条件中位数（练习 :exref:`ex_adversarial-losses-mean-and-median`），它同样落在对称双峰分布的支集之外。

<!--en:edaf0e92-->
### 双峰双带基准

<!--en:2ee4f377-->
考虑一维条件分布，其中 $c \sim \textrm{Uniform}[-1, 1]$，两条平行数据带之间隔着一条空白走廊：

<!--en:e642bce1-->
条件均值 $\mu(c) = c$ 沿着两条数据带 $x = c \pm 1$ 之间的空白走廊延伸，其平方误差为 $\mathbb{E}[(x - \mu(c))^2] = 1 + 0.05^2 = 1.0025$。相比之下，坚定选择上带的预测器 $g(c) = c + 1$ 的平方误差为 $\tfrac12(0) + \tfrac12(2^2) + 0.05^2 = 2.0025$——足足大一倍。因此，平方误差反而惩罚对有效数据模式的坚定选择。

<!--en:0c1f6341-->
然而，条件判别器 $D(x, c)$ 估计的是对数密度比（:numref:`sec_gan_conditional`）：

<!--en:9f2cb398-->
在 $p(x, c) \approx 0$ 的空白走廊中，$D^\star(x, c)$ 为强负值，因此最小化非饱和对抗损失 $-\log \sigma(D(\hat x, c))$ 会迫使预测器 $\hat x = g(c)$ 落到其中一条高密度数据带上。

<!--en:4b6ff38c-->
我们从相同初始权重出发训练两个完全相同的双隐藏层 $\tanh$ MLP（`g_mse` 与 `g_adv`）以验证这一现象：`g_mse` 最小化平方误差，而 `g_adv` 使用 `d2l.gan_loss_D` 与 `d2l.gan_loss_G`（:numref:`sec_gan_convergence`）对抗一个 leaky-ReLU 判别器 $D(x, c)$。

<!--en:72917b8c-->
第一个学生用 Adam 最小化平方误差，学习率在 2,000 步内按余弦从 0.01 衰减至零。我们无需实验就能预知其终点：由 :eqref:`eq_beyond_condmean`，它必沿直线 $x = c$ 延伸，距两条带各差一个单位。它作为第二个学生的对照。

<!--en:d37088af-->
第二个学生运行对数损失博弈，采用 :numref:`sec_gan_convergence` 中的 `d2l.gan_loss_D` 与 `d2l.gan_loss_G`。每一步评判器先在真实对 $(x, c)$ 与预测对 $(\hat x, c)$ 上执行一步 逻辑回归更新，随后学生针对更新后的评判器在 $-\log \sigma\big(D(\hat x, c)\big)$ 上执行一步更新。预测值带着与数据相同的观测噪声进入博弈，即 $\hat x = g(c) + 0.05\,\xi'$（每次新采 $\xi' \sim \mathcal{N}(0, 1)$），使两个分布的差异仅在于概率质量所处位置而非平滑程度。博弈比回归推进更慢，因此该学生训练 8,000 步；平方误差学生在 2,000 步时已达最优，继续训练也不会再移动。

<!--en:9e6ab311-->
在 201 个输入网格点上，用三个指标汇总每个学生：曲线到较近数据带的平均距离、到条件均值 $x = c$ 的平均距离，以及曲线距两条带均超过 0.25 的输入比例。

<!--en:b4bb506a-->
将 `curves` 中的两条学习曲线叠画在训练样本 `(c_data, x_data)` 及虚线条件均值 $x = c$ 之上，回归与对抗训练的差异一目了然：

<!--en:c38bd3ff-->
正如预测，平方误差模型 `g_mse` 沿空白走廊紧贴条件均值 $\mu(c) = c$（距任一数据带约一个单位，$100\%$ 的预测偏离数据带）。对抗模型 `g_adv` 则贴合有效数据带（到较近带的平均距离仅百分之几，至多 $2\%$ 的点在分支切换处穿过走廊）。

<!--en:331c5c23-->
注意此处根本性的感知–失真权衡 :cite:`Blau.Michaeli.2017`：即便是理想随机采样器 $\hat x \sim p(x \mid c)$，其期望平方误差也是 $2\,\operatorname{Var}(x \mid c)$——模糊条件均值 $\mu(c)$ 的两倍 MSE（或低 $3\text{ dB}$ 的 PSNR；练习 :exref:`ex_adversarial-losses-perfect-sampler`）。此外，由于确定性函数 $g(c)$ 对每个输入 $c$ 只能输出一个值，要同时覆盖*两条*数据带，必须与 $c$ 一同传入随机潜在变量 $z$：$\hat x = g(c, z)$（练习 :exref:`ex_adversarial-losses-latent-bit`）。

<!--en:e69310a1-->
## 扩散蒸馏中的判别器

<!--en:938213a4-->
### 作为条件均值的去噪器

<!--en:7d7322b2-->
扩散模型与流匹配模型（:numref:`chap_diffusion`）通过平方误差训练去噪网络，从加噪输入 $x_\tau = x_0 + \tau\xi$（$\xi \sim \mathcal{N}(0, I)$）预测干净数据 $x_0$。由 :eqref:`eq_beyond_condmean`，最优去噪器计算的是后验条件均值 $\mathbb{E}[x_0 \mid x_\tau]$（:numref:`sec_diffusion-denoising`）。在高噪声水平 $\tau$ 下，许多干净图像都与 $x_\tau$ 相容，因此 $\mathbb{E}[x_0 \mid x_\tau]$ 是模糊平均；多步采样器通过从高噪声逐步走许多小步降至 $\tau \to 0$ 来避免直接返回这一平均。

<!--en:0b297d0a-->
将多步扩散教师*蒸馏*为快速单步学生生成器（:numref:`sec_diffusion-few-step`）时，一种常见做法是对学生输出 $\hat x$ 施加噪声 $\tau\xi$，并将 $\hat x$ 回归到冻结教师的去噪估计 $\mathbb{E}[x_0 \mid \hat x + \tau\xi]$。然而在高噪声 $\tau$ 下，教师的去噪目标本身就是条件均值——若不引入对抗评判器，会把单步学生拉回模糊平均。

<!--en:e4f571a9-->
### 双带基准上的闭式蒸馏

<!--en:99930088-->
在双带问题 :eqref:`eq_beyond_twoband` 上，噪声水平 $\tau$ 下的精确贝叶斯最优去噪教师存在闭式解。给定数据带 $b \in \{-1, +1\}$ 上某点的加噪观测 $\tilde x = x + \tau\xi$，有 $\tilde x \mid c, b \sim \mathcal{N}(c + b, \tau^2 + 0.05^2)$。由贝叶斯法则，$b = +1$ 相对 $b = -1$ 的后验对数几率为 $2(\tilde x - c)/(\tau^2 + 0.05^2)$，从而给出后验平均带中心：

<!--en:4e6b54b8-->
现在我们为每个学生 $g(c, z)$ 配备一维高斯潜在变量 $z \sim \mathcal{N}(0, 1)$ 使其具备覆盖两条带的能力，并在教师噪声水平 $\tau = 2$ 下对比三种训练目标：

<!--en:6d009697-->
1. *仅回归*：最小化 $\|\hat x - \operatorname{stop\_grad}(\text{teacher}(\hat x + \tau\xi, c, \tau))\|^2$。由于 $\tau = 2$ 时 :eqref:`eq_beyond_teacher` 关于 $\tilde x$ 的斜率至多为 $(\tau^2 + 0.05^2)^{-1} \approx \tfrac14 < 1$，偏移量 $u = g(c, z) - c$ 的不动点方程 $u = \mathbb{E}_\xi[\tanh((u + \sqrt{\tau^2 + 0.05^2}\,\xi)/(\tau^2 + 0.05^2))]$ 具有唯一压缩不动点 $u = 0$（空白走廊）。

<!--en:0df62ab1-->
2. *仅评判器*：使用 `d2l.gan_loss_D` 与 `d2l.gan_loss_G` 针对条件判别器 $D(x, c)$ 训练 $g(c, z)$。

<!--en:6cfad6c8-->
3. *评判器 + 回归*：将对抗损失与教师回归损失以相等权重相加（如同对抗扩散蒸馏 ADD，:citet:`Sauer.Lorenz.Blattmann.ea.2023`）。

<!--en:f689ab33-->
学生现在在每个 $c$ 处输出一个分布。函数 `band_shares` 在第一个实验的 201 个输入及潜在变量的 64 个等距分位数上评估学生，返回到较近带的平均距离，以及落在上带与下带 0.25 范围内的输出占比。

<!--en:caa1cc83-->
每个学生均运行三个随机种子。在同一随机种子内，三个学生从相同权重出发并见到相同数据。

<!--en:b2ba4445-->
三随机种子实验结果印证了不动点分析：

<!--en:7663dd9c-->
- *仅向高噪声教师回归*将 $100\%$ 的输出坍缩进空白走廊（距任一带约一个单位），完全忽略潜在变量 $z$。

<!--en:2cb0e85b-->
- *仅评判器*与*评判器 + 回归*都将 $98\text{--}99\%$ 的输出直接落在两条数据带上（平均距离百分之几，始终低于 $0.1$），并通过潜在变量 $z$ 将概率质量均匀分配在上下两条带（$\sim 49\% / 49\%$）。由于数据带宽度极窄（$\sigma = 0.05$），最优评判器的恢复斜率（$\delta / 0.05^2 = 400\delta$）轻松压倒高噪声教师微弱的向内拉力。

<!--en:5b6daf8c-->
### 大规模蒸馏、自编码器与声码器

<!--en:ae959f06-->
这种“回归/感知锚点 + 对抗判别器”的组合广泛出现在三大类现代生成系统中：

<!--en:f2960c5f-->
1. **对抗扩散蒸馏**（ADD 与 DMD2）：ADD :cite:`Sauer.Lorenz.Blattmann.ea.2023` 将去噪教师回归损失与建立在冻结 DINOv2 特征上的判别器结合，训练单步图像生成器，观察到与上述实验相同的排序（仅用教师回归产生模糊图像，加入判别器后产出锐利单步样本）。分布匹配蒸馏（DMD，:citet:`Yin.Gharbi.Zhang.ea.2024`）利用冻结教师分数 $\nabla_x \log p_\tau$ 与伪分布扩散模型分数 $\nabla_x \log q_\tau$ 之差沿 $D_{\textrm{KL}}(q_\tau \,\|\, p_\tau)$ 下降。我们此前已见过这一差值：$\nabla_x \log p_\tau - \nabla_x \log q_\tau = \nabla_x \lambda_\tau$ 正是加噪分布间最优评判器 $\lambda_\tau = \log(p_\tau/q_\tau)$ 的输入梯度。因此，DMD 的生成器更新正是练习 :exref:`ex_gan-generator-weight-divergences` 中的无权重（$w = 1$）反向 KL 更新，只不过评判器斜率由两个分数网络而非判别器提供。由于两个分布均已加噪，它们的支集在每个噪声水平 $\tau > 0$ 下都重叠——这正是 :numref:`subsec_gan_disjoint_supports` 中的实例噪声。DMD2 :cite:`Yin.Gharbi.Park.ea.2024` 进一步加入针对真实图像的对抗判别器，使单步学生的质量能够超越教师。

<!--en:f4fd6c32-->
2. **潜在图像自编码器**（词元化器）：潜在扩散模型（:numref:`sec_diffusion-latent`）借助自编码器（如 VQGAN 或 Stable Diffusion VAE，:citet:`Esser.Rombach.Ommer.2021,Rombach.Blattmann.Lorenz.ea.2022`）将图像压缩至低维潜在空间。由于压缩后的潜在编码无法唯一确定细粒度局部纹理，解码器训练除逐像素 $L_1/L_2$ 与感知（LPIPS）损失外，还叠加图像块级判别器（PatchGAN）以确保清晰的高频纹理。

<!--en:5984b9f1-->
3. **神经语音声码器**：文本转语音流水线通常先预测梅尔频谱图（给出帧级频率幅度但丢弃相位），再由 HiFi-GAN :cite:`Kong.Kim.Bae.2020` 等声码器将频谱图反演为音频波形。由于正弦波 $\sin(\omega n + \vartheta)$ 在未知相位 $\vartheta \sim \textrm{Uniform}[-a, a]$ 上的期望幅值衰减为 $\sin(a)/a$（当 $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$ 时彻底归零，见练习 :exref:`ex_adversarial-losses-phase`），直接波形回归会坍缩为静音；HiFi-GAN 改为将梅尔频谱图 $L_1$ 损失和判别器激活上的特征匹配损失与多周期、多尺度波形判别器配对。

<!--en:75054aad-->
## 比较本章的对抗目标函数

<!--en:6f0e4e44-->
:numref:`tab_gan_games` 从三个维度综合对比了本章研究的六种对抗表述：最优评判器估计什么、它如何对输入打分，以及评判器函数类如何正则化。

<!--en:f65f7f1c-->
: 本章分析的对抗目标函数汇总。

<!--en:8d2e8696-->
| 目标函数 | 最优评判器估计 | 打分规则 | 评判器约束 / 正则化 | 不相交支集上的表现（最优评判器处） |

<!--en:3cf54432-->
| 对数损失 / $f$-GAN（:numref:`sec_basic_gan`、:numref:`sec_gan_objectives`） | $\log(p/q)$ 或 $f'(p/q)$ | 单样本分类 | 无约束 | 饱和 |

<!--en:46b71a03-->
| 合页（:numref:`sec_gan_objectives`） | $\operatorname{sign}\log(p/q)$ | 间隔分类 | 无约束（或谱规范化） | 饱和（$\kappa$-Lipschitz 评判器下在 $2/\kappa$ 内线性） |

<!--en:77c406fa-->
| MMD（:numref:`sec_gan_objectives`） | 核平滑的 $p - q$（见证函数） | 均值之差 | RKHS 单位球 | 核带宽 $s$ 内梯度非零 |

<!--en:b5b7d8b0-->
| Wasserstein-1（:numref:`sec_gan_objectives`） | Kantorovich 势 | 均值之差 | 1-Lipschitz 球（如 WGAN-GP） | 任意分离距离均为单位斜率 |

<!--en:6bbbfc5b-->
| RpGAN（:numref:`sec_gan_relativistic`） | $\log(p/q) + c$ | 成对 Bradley–Terry 排序 | 无约束 | 饱和 |

<!--en:b5da4a4c-->
| R3GAN：RpGAN + $R_1 + R_2$（:numref:`sec_gan_convergence`） | 尺度 $2\sqrt{\gamma}$ 以下低通滤波的 $\log(p/q)$ | 成对 Bradley–Terry 排序 | $p$ 与 $q$ 上的零中心输入梯度惩罚 | 带惩罚网络平滑插值跨越间隔 |

<!--en:e6bc5681-->
与迭代式扩散和流模型（:numref:`chap_diffusion`）相比，对抗生成器在欠定逆问题上提供单步推理与锐利输出，但也伴随四项固有挑战：（i）无法显式评估似然；（ii）耦合的双网络极小极大动力学需要精心调节梯度惩罚；（iii）对模式遗漏的内在惩罚偏弱（:numref:`subsec_gan_mode_dropping`）；（iv）大规模训练时可能出现不稳定性 :cite:`Brock.Donahue.Simonyan.2019`。在下一章（:numref:`chap_diffusion`），我们将转向扩散模型与流匹配模型，以多步迭代去噪取代极小极大训练。

<!--en:30ac03ff-->
## 小结

<!--en:1481ad4d-->
最小化平方误差 $\mathbb{E}[\|x - g(c)\|^2]$ 会将预测器推向条件均值 $\mu(c) = \mathbb{E}[x \mid c]$（:eqref:`eq_beyond_condmean`），只要目标 $x$ 在给定 $c$ 下存在歧义，它就会跨不同模式取平均。将预测器与估计 $\log(p(x, c)/q(x, c))$ 的条件判别器 $D(x, c)$ 配对，可惩罚落在模式间低密度走廊里的预测并迫使输出回到数据流形上，以至多两倍 MSE（$3\text{ dB}$ PSNR）的代价换取感知逼真度 :cite:`Blau.Michaeli.2017`。由于扩散去噪器同样计算后验均值 $\mathbb{E}[x_0 \mid x_\tau]$，直接向高噪声去噪器回归来蒸馏单步生成器会把预测压缩回模糊平均，除非引入对抗评判器。出于同样的原因，对抗判别器依然是潜在图像自编码器、神经语音声码器与单步蒸馏扩散生成器的核心组件。

<!--en:2294243a-->
## 练习

<!--en:83b06ae0-->
1. **理想采样器的感知–失真权衡**。设 $\hat x \sim p(x \mid c)$ 在给定 $c$ 时与 $x$ 独立抽取，使预测器精确匹配真实条件分布 $p(x \mid c)$ :cite:`Blau.Michaeli.2017`。
    1. 利用 :eqref:`eq_beyond_condmean` 证明 $\mathbb{E}\big[(x - \hat x)^2\big] = 2\, \mathbb{E}\big[(x - \mu(c))^2\big]$。精确采样器相对于条件均值 $\mu(c)$ 会损失多少分贝的 PSNR（$10 \log_{10}(x_{\max}^2 / \text{MSE})$）？
    1. 在双带分布 :eqref:`eq_beyond_twoband` 上，比较精确采样器、$\mu(c) = c$（$1.0025$）与单带预测器 $g(c) = c + 1$（$2.0025$）的期望平方误差。三者之中哪一个无法被最优评判器 $D(x, c)$ 与真实数据区分开？
    1. 设 $x \sim \mathcal{N}(0, 1)$ 且 $c = x + \tau\xi$（$\xi \sim \mathcal{N}(0, 1)$ 独立）。证明确定性线性预测器 $\hat x = c / \sqrt{1 + \tau^2}$ 匹配 $x$ 的边缘分布 $\mathcal{N}(0, 1)$，并计算 $\tau \in \{0.1, 1, 10\}$ 时其 MSE 与条件均值 $\mathbb{E}[x \mid c]$ 的 MSE 之比。
   :exlabel:`ex_adversarial-losses-perfect-sampler`

<!--en:b3aa28dc-->
1. [code] **条件均值对比条件中位数（$L_2$ 对比 $L_1$）**。最小化绝对误差 $\mathbb{E}[|x - g(c)|]$ 得到满足 $P(x \leq x_{\textrm{med}}(c) \mid c) = \tfrac12$ 的条件中位数 $x_{\textrm{med}}(c)$。
    1. 若 :eqref:`eq_beyond_twoband` 中的偏移 $b$ 以概率 $(\tfrac13, \tfrac13, \tfrac13)$ 或 $(\tfrac14, \tfrac14, \tfrac12)$ 取值 $(-1, 0, +1)$，分别求出两种情况下的条件均值与条件中位数，并判断各自是否落在数据带上。
    1. 在具有非对称先验 $P(b = +1) = r$ 的双带问题上，求作为 $r$ 函数的条件均值，证明当 $r = \tfrac34$ 时条件中位数落在上带，并刻画 $r = \tfrac12$ 时走廊 $g(c) - c \in (-1, 1)$ 上的 $L_1$ 风险。
    1. 在（a）与（b）的设定下用 $L_1$ 损失训练 `g_mse` 的副本，并将学到的曲线与你的解析预测对比。
   :exlabel:`ex_adversarial-losses-mean-and-median`

<!--en:66b6e921-->
1. [code] **加入二元潜在变量**。● 为 :numref:`subsec_gan_beyond_capacity` 中的学生增加独立的均匀二元潜在变量 $z \in \{-1, +1\}$ 使 $\hat x = g(c, z)$，而评判器仍对 $(x, c)$ 样本对打分。
    1. 分别用平方误差与对抗方式各训练一个学生，检查 $z = -1$ 与 $z = +1$ 分别映射到哪条带。为何平方误差学生忽略了 $z$？
    1. 隐式最大似然估计（IMLE，:citet:`Li.Malik.2018`）无需评判器，直接最小化 $\mathbb{E}_{(c, x)}[\min_{z \in \{-1, +1\}} (g(c, z) - x)^2]$。用该损失训练一个学生，并解释为何对每个数据点在 $z$ 上取最小值会迫使两个潜在状态覆盖不同的数据带。
   :exlabel:`ex_adversarial-losses-latent-bit`

<!--en:8ff341bf-->
1. **直接判别优化**（DDO）。DDO :cite:`Zheng.Chen.Chen.ea.2025` 从 $\theta = \theta_{\textrm{ref}}$ 出发，通过将评判器直接参数化为对数似然比 $D_\theta(x) = \log(q_\theta(x) / q_{\textrm{ref}}(x))$，并最小化 logistic 判别器损失 $J(\theta) = -\mathbb{E}_{x \sim p}[\log \sigma(D_\theta(x))] - \mathbb{E}_{x \sim q_{\textrm{ref}}}[\log \sigma(-D_\theta(x))]$，相对冻结参考副本 $q_{\textrm{ref}}$ 微调似然模型 $q_\theta$。
    1. 证明若 $q_\theta = p$，则 $D_\theta(x)$ 等于 $p$ 与 $q_{\textrm{ref}}$ 之间的最优评判器 $D^\star(x)$。
    1. 利用 $\mathbb{E}_{x \sim q_\theta}[\nabla_\theta \log q_\theta(x)] = 0$，证明在初始化（$\theta = \theta_{\textrm{ref}}$，此时 $D_\theta(x) = 0$）处，梯度 $\nabla_\theta J(\theta)$ 等于负对数似然梯度 $-\nabla_\theta \mathbb{E}_{x \sim p}[\log q_\theta(x)]$ 的 $\tfrac12$ 倍。
   :exlabel:`ex_adversarial-losses-ddo-plays-log-loss`

<!--en:0463b050-->
1. **语音声码器中的相位歧义与波形平均**。将长度为 $N$ 的单个音频帧建模为正弦波 $x_n = \sin(\omega n + \vartheta)$（$n = 0, \ldots, N - 1$），其中频率 $\omega$ 由频谱图已知，相位 $\vartheta \sim \textrm{Uniform}[-a, a]$（$0 < a \leq \pi$）未观测。
    1. 证明条件均值波形 $\mathbb{E}_\vartheta[x_n] = \frac{\sin a}{a}\sin(\omega n)$ 的幅值衰减为 $\frac{\sin a}{a}$（当 $a = \pi$ 时归零为静音）。
    1. 对 $\omega = 2\pi k / N$（$0 < k < N/2$），证明离散傅里叶变换幅度 $|\hat x_m|$ 与 $\vartheta$ 无关。
    1. 若两个相邻帧以独立相位 $\vartheta_1 \neq \vartheta_2$ 生成，帧级 DFT 幅度损失在每一帧上均为零。帧边界处会出现何种伪影？为何时域波形判别器能够检测到它？
   :exlabel:`ex_adversarial-losses-phase`

<!--en:58234517-->
[讨论](https://d2l.discourse.group/t/36814)

<!--en:17e6e862-->
超越独立 GAN 的对抗损失<br>**条件均值模糊 · 感知–失真权衡 · 扩散蒸馏（ADD 与 DMD2） · VQGAN 图像块评判器 · HiFi-GAN 语音声码器**

<!--en:6090b2ea-->
::: {.slide title="为何逐像素回归会模糊多峰目标"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:4cb40cad-->
- **逐点损失的平均失效**：在每个条件 $c$ 对应多种合理输出 $x$ 的任务（超分辨率、图像修复、频谱反演）上，最小化逐像素 $L_2$ 或 $L_1$ 迫使预测器 $g(c)$ 输出**条件均值**或中位数——一种不属于任何模式的模糊结果。

<!--en:bf221b7d-->
- **对抗评判器如今依然不可或缺的场景**：（1）单步扩散蒸馏（ADD / SDXL-Turbo、DMD2），（2）潜在图像自编码器（VQGAN、Stable Diffusion VAE），以及（3）神经语音声码器（HiFi-GAN）。

<!--en:06099f1c-->
::: {.slide title="条件均值正交分解"}

<!--en:b0b2c77d-->
[为何 L₂ 会平均掉歧义]{.kicker}

<!--en:d2dd9303-->
- **唯一 $L_2$ 极小值点**：加减 $\mu(c) = \mathbb{E}[x \mid c]$ 后由迭代期望法则消去交叉项，证明逐像素最优解为 $g^\star(c) = \mu(c)$。

<!--en:450633a9-->
- **多峰空区**：当 $p(x \mid c)$ 为双峰时，条件均值 $\mu(c)$（$L_2$）与条件中位数（$L_1$）都落在两峰之间的空白低密度区。

<!--en:a1298380-->
::: {.slide title="双峰双带基准"}

<!--en:ee6baa3f-->
[极简解析基准]{.kicker}

<!--en:9fe79ca6-->
- **条件均值 $\mu(c) = c$（空白走廊）**：距每个数据点远达 $20\sigma$，却取得最小可能 MSE **$1.0025$**。

<!--en:233bdf6d-->
- **带上预测器 $g(c) = c + 1$**：始终落在有效数据上，MSE 却高达 **$2.0025$**（大 $2\times$）。

<!--en:c4dcf445-->
- **对抗评判器 $D(x, c)$**：惩罚空白走廊（$D^\star = \log(p/q) \ll 0$），将预测推上有效数据带。

<!--en:4d33cce4-->
::: {.slide title="训练平方误差与对抗预测器" only="pytorch"}

<!--en:ab269957-->
[受控代码对比]{.kicker}

<!--en:1b7a5132-->
从相同初始权重训练两个完全相同的双隐藏层 $\tanh$ MLP（`g_mse` 与 `g_adv`，$1 \to 32 \to 32 \to 1$）。`g_adv` 加上数据观测噪声 $0.05\,\xi'$，并用 `gan_loss_D` 与 `gan_loss_G` 对抗 leaky-ReLU 评判器 $D(x, c)$：

<!--en:54069185-->
::: {.slide title="训练平方误差与对抗预测器" only="jax"}

<!--en:ab269957-2-->
[受控代码对比]{.kicker}

<!--en:1b7a5132-2-->
从相同初始权重训练两个完全相同的双隐藏层 $\tanh$ MLP（`g_mse` 与 `g_adv`，$1 \to 32 \to 32 \to 1$）。`g_adv` 加上数据观测噪声 $0.05\,\xi'$，并用 `gan_loss_D` 与 `gan_loss_G` 对抗 leaky-ReLU 评判器 $D(x, c)$：

<!--en:dd8e650d-->
::: {.slide title="训练平方误差与对抗预测器（续）" only="jax"}

<!--en:ab269957-3-->
[受控代码对比]{.kicker}

<!--en:22c8e2db-->
`g_adv` 则改为对抗评判器，每小批量执行一步 `gan_loss_D` 与一步 `gan_loss_G`：

<!--en:fbd0cff8-->
::: {.slide title="双带实验结果：走廊对比模式贴合"}

<!--en:63718f6d-->
[实验验证]{.kicker}

<!--en:14420d0a-->
在 $201$ 个输入 $c \in [-1, 1]$ 上评估两个训练好的预测器，印证了解析预测：

<!--en:3b845f42-->
- **平方误差学生（`g_mse`）**：沿空白走廊紧贴条件均值 $x = c$（距任一带约一个单位；$100\%$ 的预测偏离数据带）。

<!--en:0a78c00c-->
- **对抗学生（`g_adv`）**：贴合有效数据带（到较近带平均仅百分之几；至多 $2\%$ 的点在连续曲线切换分支处偏离数据带）。

<!--en:8539f679-->
::: {.slide title="感知–失真权衡"}

<!--en:01e6b853-->
[Blau 与 Michaeli 定理]{.kicker}

<!--en:a85af4e7-->
- **精确的 2 倍 MSE 因子**：对完美匹配条件数据分布（$q = p$）的理想随机采样器 $\hat{x} \sim p(x \mid c)$，期望平方误差是条件均值 $\mu(c)$ 的**两倍**（$2.0050$ 对比 $1.0025$）。

<!--en:602c76fe-->
- **3 dB PSNR 代价（Blau 与 Michaeli，2018）**：与模糊条件均值相比，完美感知逼真度天然需要付出高达 $10\log_{10} 2 \approx 3.01\text{ dB}$ 的 PSNR 代价。

<!--en:f1f165ff-->
::: {.slide title="目标歧义与模型容量"}

<!--en:f59cc544-->
[为何需要潜在变量]{.kicker}

<!--en:b3045020-->
- **1. 目标歧义（偶然不确定性）**：由于 $c$ 关于数据带符号 $b \in \{-1, +1\}$ 不携带任何信息，无论宽窄深浅，*任何*确定性函数 $g(c)$ 都无法在同一 $c$ 处同时覆盖两条带。

<!--en:201aae48-->
- **2. 模型容量上限**：即便存在确定性映射（如扩散 ODE），小型单步网络在 $L_2$ 回归下仍会在陡峭跳变处取平均。

<!--en:c75a42b1-->
- **随机潜在变量路由**：为学生配备 $z \sim \mathcal{N}(0, 1)$，使 $\hat{x} = g(c, z)$ 将 $z > 0$ 与 $z < 0$ 均匀路由至两条数据带。

<!--en:949d1c4f-->
::: {.slide title="扩散去噪器与单步蒸馏"}

<!--en:1df56169-->
[为何高噪声教师会模糊]{.kicker}

<!--en:c4d150e9-->
- **低噪声（$\tau \ll 1$）对比高噪声（$\tau \gg 1$）**：低噪声时 $x_\tau = x_0 + \tau\xi$ 锁定 $x_0$，因此 $\mathbb{E}[x_0 \mid x_\tau]$ 清晰；高噪声时许多干净图像与 $x_\tau$ 相容，因此 $\mathbb{E}[x_0 \mid x_\tau]$ 模糊。

<!--en:266be1fa-->
- **单步蒸馏陷阱**：将单步学生 $\hat{x} = g(c, z)$ 直接回归到冻结高噪声教师 $\mathbb{E}[x_0 \mid \hat{x} + \tau\xi]$ 会把学生直接拉回条件均值。

<!--en:feb446c3-->
::: {.slide title="双带基准上的闭式去噪教师"}

<!--en:f3d2431d-->
[解析蒸馏模型]{.kicker}

<!--en:e29d8ef3-->
- **精确后验教师**：对 $\tilde{x} = x + \tau\xi$ 应用贝叶斯法则，最优去噪器施加斜率为 $(\tau^2 + 0.05^2)^{-1}$ 的 $\tanh$。

<!--en:672be39e-->
- **$\tau = 2$ 时压缩至空白走廊**：由于处处斜率 $\le (4.0025)^{-1} \approx 0.25 < 1$，不动点方程 $u = \mathbb{E}_\xi[\tanh(\frac{u + \sqrt{\tau^2 + 0.05^2}\xi}{\tau^2 + 0.05^2})]$ 将每个潜在变量 $z$ 压缩到唯一不动点 $u^\star = 0$（空白走廊）。

<!--en:c430154b-->
::: {.slide title="实现带评判器的单步蒸馏" only="pytorch"}

<!--en:29b545ed-->
[代码实验]{.kicker}

<!--en:c3a96431-->
`train_student` 使用冻结去噪教师回归损失（$\tau = 2.0$）、对抗评判器 $D(x, c)$ 或两者结合（`critic + regression`）训练随机学生 $g(c, z)$（$z \sim \mathcal{N}(0, 1)$）：

<!--en:b59b0c70-->
::: {.slide title="实现带评判器的单步蒸馏（续）" only="pytorch"}

<!--en:29b545ed-2-->
[代码实验]{.kicker}

<!--en:d9e5a56b-->
每步先更新评判器（若有），再将学生推向评判器与教师的固定估计：

<!--en:1d14a85a-->
::: {.slide title="实现带评判器的单步蒸馏" only="jax"}

<!--en:29b545ed-3-->
[代码实验]{.kicker}

<!--en:c3a96431-2-->
`train_student` 使用冻结去噪教师回归损失（$\tau = 2.0$）、对抗评判器 $D(x, c)$ 或两者结合（`critic + regression`）训练随机学生 $g(c, z)$（$z \sim \mathcal{N}(0, 1)$）：

<!--en:4f28f33a-->
::: {.slide title="实现带评判器的单步蒸馏（续）" only="jax"}

<!--en:29b545ed-4-->
[代码实验]{.kicker}

<!--en:020c80e4-->
学生损失将评判器项与 $\lambda$ 倍指向教师固定估计的平方误差相加：

<!--en:584ea3e5-->
::: {.slide title="蒸馏结果：评判器恢复两条数据带"}

<!--en:e0a190f8-->
[三随机种子对比]{.kicker}

<!--en:843bf78e-->
在三个随机种子上跨 $201$ 个输入 $c$ 与 $64$ 个潜在分位数 $z$ 评估全部三种学生配置，印证了不动点分析：

<!--en:a45a6e16-->
- **1. 仅教师回归**：将 $100\%$ 的输出坍缩进空白走廊（距任一带约一个单位），忽略 $z$。

<!--en:85381cda-->
- **2. 仅评判器与评判器 + 回归**：两者都将 **$98\text{--}99\%$** 的输出直接落在两条数据带上（相距百分之几），并经由 $z$ 将概率质量均匀分至上下两带（$\sim 49\% / 49\%$）。因带宽仅 $\sigma = 0.05$，评判器陡峭的恢复力（$\sim \delta / 0.05^2 = 400\delta$）轻松压倒高噪声教师微弱的向内拉力（$\delta \approx 0.008$）。

<!--en:afb0ad76-->
::: {.slide title="对抗扩散蒸馏（ADD 与 DMD2）"}

<!--en:687b319b-->
[单步基础模型蒸馏]{.kicker}

<!--en:931595da-->
- **ADD / SDXL-Turbo（Sauer 等，2023）**：将指向冻结扩散教师去噪估计的平方误差回归与建立在冻结 **DINOv2** 视觉特征上的条件判别器配对。

<!--en:8b8239cf-->
- **DMD 与 DMD2（Yin 等，2024）**：DMD 用冻结教师分数 $\nabla_x \log p_\tau$ 减去伪分数 $\nabla_x \log q_\tau$，沿 $\nabla_x \log(p_\tau/q_\tau)$（最优对数损失评判器的精确输入梯度）推移学生样本；DMD2 进一步加入真实图像 GAN 评判器以防模式遗漏。

<!--en:db65c1d0-->
::: {.slide title="潜在图像词元化器（VQGAN）与 PatchGAN"}

<!--en:8ca7697f-->
[潜在扩散的自编码器]{.kicker}

<!--en:9edad0bb-->
- **8× 空间潜在压缩**：潜在扩散模型（Stable Diffusion、Flux）通过自编码器（VQGAN 或 KL-VAE；Esser 等，2021；Rombach 等，2022）将 $H \times W \times 3$ 图像压缩为紧凑潜在网格。

<!--en:c36c9bf1-->
- **三项互补解码器损失**：
  1. **逐像素 $L_1$/$L_2$** 锚定低频色彩与布局。
  2. **感知 LPIPS** 匹配中层 VGG 特征统计量。
  3. **PatchGAN 评判器** 对局部 $N \times N$ 图像块打分，保证锐利高频纹理。

<!--en:7218a351-->
::: {.slide title="语音声码器（HiFi-GAN）与相位歧义"}

<!--en:d4eded27-->
[为何波形回归坍缩为静音]{.kicker}

<!--en:23e647dd-->
- **时域 $L_2$ 波形回归为何失效**：梅尔频谱图给出频率幅度 $\omega$ 却丢弃相位 $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$（$a = \pi$），使条件均值波形沦为**彻底静音**（$\frac{\sin\pi}{\pi} = 0$）。

<!--en:27d20fce-->
- **HiFi-GAN（Kong 等，2020）**：将梅尔频谱图 $L_1$ 损失与多周期、多尺度时域波形评判器配对，保证跨帧相位连贯。

<!--en:ae8c7044-->
::: {.slide title="综合：第 §{num:chap_gans} 章的全部对抗博弈"}

<!--en:cb8a9aab-->
[六种表述对比]{.kicker}

<!--en:6de1bfa1-->
| 对抗表述 | 最优评判器估计 | 打分机制 | 评判器约束 / 惩罚 | 不相交支集梯度（$D^\star$ 处） |

<!--en:df74f260-->
| **Logistic / $f$-GAN（§{sec_basic_gan}–§{num:sec_gan_objectives}）** | $\log(p/q)$ 或 $f'(p/q)$ | 单样本分类 | 无约束 | 饱和（$\mathrm{JS} = \log 2$） |

<!--en:d4917dfe-->
| **合页（§{sec_gan_objectives}）** | $\operatorname{sign}(\log(p/q))$ | 间隔分类 | 无约束或谱规范化 | 饱和（$\kappa$-Lip 下在 $2/\kappa$ 内线性） |

<!--en:0f68cdd7-->
| **MMD（§{sec_gan_objectives}）** | 核平滑的 $p - q$ | 均值之差 | RKHS 单位球（无评判器网） | 核带宽 $s$ 内非零 |

<!--en:bab1d83b-->
| **Wasserstein-1（§{sec_gan_objectives}）** | Kantorovich 势 | 均值之差 | 1-Lipschitz 球（WGAN-GP） | 任意距离恒为单位斜率 |

<!--en:4b844a0e-->
| **RpGAN（§{sec_gan_relativistic}）** | $\log(p/q) + c$ | 成对 Bradley–Terry 排序 | 无约束 | 饱和（$d_{\mathrm{Rp}} = \log 2$） |

<!--en:7be209f3-->
| **R3GAN（§{sec_gan_convergence}–§{num:sec_gan_conditional}）** | 尺度 $2\sqrt{\gamma}$ 以下低通滤波的 $\log(p/q)$ | 成对 Bradley–Terry 排序 | $p, q$ 上的零中心 $R_1 + R_2$ | 阻尼评判器平滑插值 |

<!--en:e7534d5d-->
::: {.slide title="概念自测：模糊、蒸馏与相位"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:2456dca4-->
自测对条件均值模糊及现代生成流水线中对抗损失的理解：

<!--en:bb6e08c1-->
1. **精确采样的 PSNR 代价**：利用 Blau 与 Michaeli 恒等式 $\mathbb{E}[\|x - \hat{x}\|^2] = 2\,\mathbb{E}[\|x - \mu(c)\|^2]$（针对理想采样器 $\hat{x} \sim p(x \mid c)$），完美逼真的生成器相比模糊条件均值 $\mu(c)$ 会损失多少分贝的峰值信噪比（$\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$）？

<!--en:dcc5edb1-->
2. **声码器中的部分相位不确定性**：在正弦音频帧模型 $x_n = \sin(\omega n + \vartheta)$ 中，相位 $\vartheta \sim \textrm{Uniform}[-\pi/2, \pi/2]$，则 $L_2$ 波形回归会将信号幅值衰减为真实幅值的几分之几？若声码器仅最小化帧级 DFT 幅度误差而无时域波形评判器，会产生何种伪影？

<!--en:557b98b6-->
**答案**：

<!--en:b8ddbd7a-->
1. MSE 翻倍使 $\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$ 降低 $10\log_{10}(2) \approx \mathbf{3.01\text{ dB}}$。

<!--en:23bd1023-->
2. 在 $a = \pi / 2$ 处，幅值衰减为 $\frac{\sin(\pi/2)}{\pi/2} = \mathbf{\frac{2}{\pi} \approx 0.637}$。仅最小化帧级 DFT 幅度误差会使各帧相位 $\vartheta_k$ 相互独立，在每个帧边界造成**相位不连续咔哒声**，而时域波形判别器会立即惩罚这种伪影。

<!--en:ef20a051-->
::: {.slide title="概念自测：模糊、蒸馏与相位（续）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:ac121b30-->
3. **选择合适的训练范式**：在（a）从零预训练通用文生图基础模型、（b）将 50 步扩散模型蒸馏为 1 步生成器，以及（c）训练潜在扩散图像词元化器解码器这三项任务中，哪些如今使用对抗评判器？

<!--en:23db34b8-->
**答案**：

<!--en:e49cd810-->
3. （**a**）使用多步扩散/流回归（以获广泛覆盖与稳定扩展），而（**b**）单步扩散蒸馏（ADD/DMD2）与（**c**）潜在自编码器解码器（VQGAN/SD-VAE）均将回归/感知锚点与**对抗评判器**配对，以防条件均值模糊。

<!--en:ef74c836-->
::: {.slide title="小结：超越 GAN 的对抗损失"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:1c43dba2-->
| 应用 / 概念 | 核心数学恒等式 | 为何单靠回归会失效 | 对抗评判器的作用 |

<!--en:116309ae-->
| **条件均值分解** | $\mathbb{E}[(x - g(c))^2] = \mathrm{Var}(x \mid c)$ $+ \mathbb{E}[(\mu(c) - g(c))^2]$ | 唯一 $L_2$ 极小值点 $\mu(c) = \mathbb{E}[x \mid c]$ 跨不同模式取平均 | 惩罚低密度走廊（$D^\star = \log\frac{p}{q} \ll 0$），迫使贴合模式 |

<!--en:7e9007a9-->
| **感知–失真权衡** | $\mathrm{MSE}(\hat{x} \sim p(\cdot \mid c)) = 2\,\mathrm{MSE}(\mu(c))$ | 优化 PSNR/MSE（精确样本低 $-3\text{ dB}$）奖励模糊平均 | 以逐点失真换取分布逼真度（$q(x \mid c) = p(x \mid c)$） |

<!--en:e4173a6e-->
| **单步扩散蒸馏** | $D_\tau^\star(x_\tau) = \mathbb{E}[x_0 \mid x_\tau]$（教师后验均值） | 高噪声教师目标将单步学生压缩回条件均值 | ADD 与 DMD2 将教师/分数回归与真实图像特征评判器配对 |

<!--en:7be03784-->
| **图像词元化器（VQGAN / VAE）** | $\mathcal{L}_{L_1} + \lambda_{\textrm{perc}}\mathcal{L}_{\textrm{LPIPS}}$ $+ \lambda_{\textrm{adv}}\mathcal{L}_{\textrm{PatchGAN}}$ | $8\times$ 潜在瓶颈使细粒度局部纹理在 $L_1$/LPIPS 下存在歧义 | PatchGAN 评判器在局部图像块上保证锐利高频纹理 |

<!--en:8bc862a1-->
| **语音声码器（HiFi-GAN）** | $\mathbb{E}_\vartheta[\sin(\omega n + \vartheta)] = \frac{\sin a}{a}\sin(\omega n)$ | 未知相位（$a = \pi$）使 $L_2$ 波形预测坍缩为静音（$0$） | 多周期与多尺度波形评判器保证幅值与相位连续 |
