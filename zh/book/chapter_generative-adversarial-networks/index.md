<!--en:4c69064d-->
# 生成对抗网络

<!--en:ff27bff3-->
假设我们抽取一个 100 维随机向量 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，并将其传入神经网络 $G(\mathbf{z})$ 以生成一张图像。写出这样一个生成器网络只需寥寥数行代码，而训练它才是真正的挑战。与最大化观测标签或词元对数似然的分类器或自回归语言模型不同，直接生成器在图像空间上定义了一个隐式分布，并没有可供最大化的显式密度 $q(\mathbf{x})$。当我们可以从一个生成模型中采样，却无法计算其似然时，该如何训练它？

<!--en:9cc971e5-->
我们此前已经见过分类器如何仅凭样本比较两个分布。在 :numref:`subsec_covariate-shift-correction` 中校正协变量偏移时，我们训练了一个二元分类器来区分训练输入与测试输入，而其最优 logit 恰好恢复了两个分布之间的对数密度比。:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 将这种双样本比较转化为一种生成式训练原则：在*生成对抗网络*（GAN）中，*判别器*（或*评判器*）$D$ 经训练以区分真实数据与生成样本，而*生成器* $G$ 则经训练以产出令判别器无法与真实数据区分开来的样本。借助判别器的梯度，生成器能够得知其样本相对于数据分布在何处过多或不足，全程无需将任一分布的密度显式写出来。

<!--en:3a0ca300-->
尽管扩散模型与流匹配模型（:numref:`chap_diffusion`）在通用图像合成领域已很大程度上取代了独立 GAN，但对抗目标依然是现代生成系统的核心组件——它被广泛用于训练潜在扩散模型背后的潜在自编码器、神经音频声码器，以及从多步扩散教师蒸馏而来的单步生成器。

<!--en:97299268-->
本章分三个阶段展开对抗建模。首先讨论目标函数与散度：:numref:`sec_basic_gan` 推导最优对数损失判别器、其对应的 Jensen–Shannon 散度以及非饱和生成器损失；:numref:`sec_gan_objectives` 将该框架推广至 $f$-散度与积分概率度量（最大均值差异与 Wasserstein-1 距离）；:numref:`sec_gan_relativistic` 引入基于 Bradley–Terry 排序的相对配对评判器（RpGAN）。接着，:numref:`sec_gan_convergence` 在 Dirac-GAN 上分析极小极大训练动力学，揭示无正则化更新为何会旋转或向外发散，以及零中心梯度惩罚（$R_1$ 与 $R_2$）如何稳定 R3GAN 方案 :cite:`Huang.Gokaslan.Kuleshov.ea.2024`。最后，:numref:`sec_dcgan` 与 :numref:`sec_gan_conditional` 将卷积架构和投影条件架构扩展至图像合成，并介绍特征空间评估指标（FID、KID 以及 $k$-NN 精确率与召回率），而 :numref:`sec_gan_beyond` 则阐明对抗评判器如何在扩散蒸馏、图像词元化器和语音声码器中消除条件均值模糊。

<!--en:5f1d3268-->
## 符号说明 {.unnumbered}

<!--en:12d973c1-->
:numref:`tab_gan_notation` 总结了本章使用的符号。散度与熵均以奈特（nat）为单位，并沿用 :numref:`chap_mdl-information-theory` 的约定：$D_{\textrm{KL}}$ 表示 Kullback–Leibler 散度，$\mathrm{JS}$ 表示 Jensen–Shannon 散度，$H$ 表示微分熵或离散熵，$H_b(t)$ 表示参数为 $t$ 的伯努利分布的二元熵。

<!--en:bdf56af1-->
: 本章所用符号。

<!--en:e31ebed0-->
| 符号 | 含义 | 首次出现 | 常见替代记法 |

<!--en:800c3ddf-->
| $p$、$q$、$m = \tfrac12(p + q)$ | 数据分布、生成器分布与均衡混合密度 | :numref:`sec_basic_gan` | $p_{\textrm{data}}$、$p_g$ |

<!--en:3f5823cd-->
| $x \sim p$、$x' \sim q$；$y \in \{0, 1\}$ | 真实样本、生成样本与来源标签（$1$ = 真实） | :numref:`sec_basic_gan` | |

<!--en:a1a1f280-->
| $z \in \mathbb{R}^{d_z}$、$G$ | 潜在向量与生成器网络（$x' = G(z)$） | :numref:`sec_basic_gan` | |

<!--en:86426113-->
| $D$；$V(D)$ | 评判器/判别器的真实度 logit；极小极大价值函数 | :numref:`sec_basic_gan` | |

<!--en:4ad45273-->
| $\rho = p/q$、$\lambda = \log(p/q)$ | 密度比与对数密度比 | :numref:`sec_basic_gan` | |

<!--en:b3a5ee6c-->
| $w_{\textrm{sat}}$、$w_{\textrm{ns}}$、$w_{\textrm{Rp}}$ | 逐样本生成器梯度权重（饱和、非饱和、相对） | :numref:`sec_basic_gan`、:numref:`sec_gan_relativistic` | |

<!--en:36ed181b-->
| $\eta = p/(p + q)$ | 贝叶斯类别后验 $P(y = 1 \mid x)$ | :numref:`sec_gan_objectives` | |

<!--en:6dccf4fe-->
| $\ell$、$L(\eta)$、$\Delta_\ell(p, q)$ | 间隔收益、条件贝叶斯风险与贝叶斯风险差 | :numref:`sec_gan_objectives` | |

<!--en:c0a0882c-->
| $D_f(p \,\|\, q)$；$k(x, x')$ | 凸函数 $f$ 对应的 $f$-散度；正定核 | :numref:`sec_gan_objectives` | |

<!--en:a28ded29-->
| $\Phi(D)$、$d_{\mathrm{Rp}}(p, q)$ | 相对配对目标函数与配对散度 | :numref:`sec_gan_relativistic` | |

<!--en:c7f6845e-->
| $R_1$、$R_2$；$\gamma$ | 真实样本与生成样本处的零中心梯度惩罚；惩罚权重 | :numref:`sec_gan_convergence` | |

<!--en:27a93164-->
| $c$、$e_c$、$\phi(x)$ | 条件变量、条件嵌入与特征表示 | :numref:`sec_dcgan`、:numref:`sec_gan_conditional` | |

<!--en:61f230be-->
生成对抗网络<br>**隐式密度估计 · 极小极大双样本博弈 · $f$-散度与 IPM · 旋转动力学与梯度惩罚 · 条件生成与感知评判器**

<!--en:84462dec-->
::: {.slide title="无似然训练隐式生成器"}

<!--en:86e68ef5-->
[核心问题]{.kicker}

<!--en:42ff4ccf-->
**隐式生成器**抽取潜在向量 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$（$d_z = 100$），经一次前向传播生成图像 $\mathbf{x}' = G(\mathbf{z}) \in \mathbb{R}^{d_x}$——它只定义了采样过程，而没有可供最大化的易算密度 $q(\mathbf{x})$：

<!--en:65e2309c-->
- **低维流形支集**：将 $100$ 个潜在坐标映射到 $784$（Fashion-MNIST）或 $12{,}288$（$64 \times 64$ RGB）像素时，生成样本集中在薄曲面上，不存在勒贝格密度。

<!--en:885abde9-->
- **为何似然具有误导性（Theis 等，2016）**：将真实密度与 $99\%$ 噪声混合得到 $\tilde{p} = 0.01\,p_{\textrm{data}} + 0.99\,p_{\textrm{noise}}$，它满足 $\log \tilde{p}(\mathbf{x}) \ge \log p_{\textrm{data}}(\mathbf{x}) - \log 100$——距离最优模型仅差 $4.6$ 奈特（而图像对数似然跨度数千奈特），却有 $99\%$ 的输出是纯噪声。

<!--en:c68320d4-->
- **核心思路**：用学习得到的**双样本评判器** $D$ 取代似然评估，直接检验生成样本。

<!--en:94639566-->
::: {.slide title="将双样本分类转化为密度比估计"}

<!--en:fa562a5e-->
[核心机制]{.kicker}

<!--en:7d022792-->
Goodfellow 等（2014）通过让**生成器** $G$ 与**判别器**（评判器）$D$ 博弈，将双样本二元分类转化为生成式训练原则：

<!--en:f1fa3993-->
- **均衡双样本博弈**：将真实样本 $x \sim p$ 赋予标签 $y = 1$，将生成样本 $x' = G(z) \sim q$ 赋予标签 $y = 0$，各自先验概率均为 $\frac{1}{2}$。

<!--en:798e5da2-->
- **最优评判器恢复对数密度比**：最小化二元对数损失得到贝叶斯后验 $\sigma(D^\star(x)) = \frac{p(x)}{p(x) + q(x)}$，因此最优 logit 为：
  $$D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$$

<!--en:88707ffb-->
- **无需密度的梯度**：通过 $D$ 反向传播可将生成样本 $x' = G(z)$ 沿 $\nabla_x D(x')$ 向上推移，把概率质量从样本过密区域（$q > p \implies D^\star < 0$）移向样本不足区域（$p > q \implies D^\star > 0$）。

<!--en:c2d36363-->
::: {.slide title="每个对抗博弈的三个设计轴"}

<!--en:69ffac88-->
[统一框架]{.kicker}

<!--en:657ede69-->
- **经典极小极大为何饱和**：当生成样本偏离数据支集时，$\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ 在 $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ 奈特处趋平，梯度消失。

<!--en:5dfbaa42-->
- **三类正交改进**：各种 GAN 目标函数分别改变评判器所估计的量（$D^\star(\lambda)$ 与见证函数 $T$）、样本打分方式（单样本与 Bradley–Terry 配对），或评判器梯度的正则化方式（$R_1 + R_2$）。

<!--en:90fe55c9-->
- **现代化 R3GAN 方案（Huang 等，2024）**：将成对排序（`RpGAN`）与零中心惩罚 $R_1 + R_2$ 结合，无需 BatchNorm 即可抑制旋转动力学。

<!--en:adf10ab6-->
::: {.slide title="第 §{num:chap_gans} 章路线图：理论、动力学与系统"}

<!--en:88710d83-->
[架构与数学路线图]{.kicker}

<!--en:f8aad7b5-->
- **第一部分：目标函数与散度（§§{sec_basic_gan}–§{num:sec_gan_relativistic}）**：从对数损失密度比估计（$D^\star = \log(p/q)$）和非饱和权重（$2\,D_{\textrm{KL}}(m \,\|\, p)$）出发，推广至 $f$-散度、IPM（$W_1$、MMD）与相对配对（$d_{\mathrm{Rp}}$）。

<!--en:5d265cc3-->
- **第二部分：动力学与收敛性（§{sec_gan_convergence}）**：剖析无惩罚极小极大步在 Dirac-GAN 上为何盘旋或外扩，以及零中心惩罚 $R_1 + R_2$ 如何将雅可比特征值推入左开半平面。

<!--en:03c5e235-->
- **第三部分：图像、条件生成与应用（§§{sec_dcgan}–§{num:sec_gan_beyond}）**：对比 DCGAN 与无规范化主干，介绍 FID/KID、$K$-NN 精确率/召回率、投影评判器及扩散蒸馏（ADD/DMD2）。

<!--en:72b72fbb-->
::: {.slide title="贯穿全章的基准测试与学习指南"}

<!--en:05adf916-->
[教学主线]{.kicker}

<!--en:2d86ef20-->
- **解析密度的二维高斯与混合分布（§{sec_basic_gan}–§{num:sec_gan_relativistic}）**：将评判器 logit 与解析 $\lambda(x) = \log(p(x)/q(x))$ 对照，并以 $D_{\textrm{KL}}(q \,\|\, p)$ 和 $\mathrm{JS}(p, q)$ 的精确奈特数衡量拟合质量。

<!--en:ea8a9616-->
- **25 高斯 $5 \times 5$ 网格（§{sec_gan_convergence}）**：隔离检验成对排序或 $R_1 + R_2$ 梯度惩罚能否消除模式遗漏。

<!--en:4e8f8ee1-->
- **图像与条件合成（§{sec_basic_gan}、§{sec_dcgan}–§{num:sec_gan_conditional}）**：Fashion-MNIST（$28 \times 28$）、宝可梦像素图（$64 \times 64$）与 10 类 CIFAR-10（$32 \times 32$）。

<!--en:9c0b1285-->
- **双峰回归与蒸馏（§{sec_gan_beyond}）**：配有精确闭式去噪教师的双带基准 $x = c \pm 1 + 0.05\,\xi$。

<!--en:e9d832ba-->
::: {.slide title="概念自测：把握对抗建模框架"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:d36a1bfa-->
结合本章概览中的三个基础情景检验直觉：

<!--en:ba1c76c2-->
1. **解读最优评判器的 logit**：最优对数损失评判器在点 $x_1$ 返回 $D^\star(x_1) = 1.2$，在点 $x_2$ 返回 $D^\star(x_2) = -2.0$。两点处的密度比 $p(x)/q(x)$ 分别是多少？生成器应在哪个点附近降低样本密度？

<!--en:97370dc0-->
2. **诊断三种失效模式**：训练期间若观察到：（a）生成样本远离数据，生成器梯度几乎为零；（b）双方损失徘徊在平衡值附近，而生成样本呈周期性盘旋；（c）请求生成“鸟”时总是返回完全相同的典型鸟图像。本章的哪项机制分别对应解决这三种现象？

<!--en:557b98b6-->
**答案**：

<!--en:0ece88d0-->
1. 由于 $D^\star(x) = \log(p(x)/q(x))$，可得 $p(x_1)/q(x_1) = e^{1.2} \approx \mathbf{3.32}$（真实数据密 $3.3\times$）以及 $p(x_2)/q(x_2) = e^{-2.0} \approx \mathbf{0.135}$（生成器密度高出 $\approx 7.4\times$）。生成器应将概率质量从 **$x_2$** 移向 **$x_1$**。

<!--en:11e01bae-->
2. （**a**）采用**非饱和生成器损失**（§{sec_basic_gan}）或平滑/带惩罚的评判器（§{sec_gan_objectives}），使被拒样本（$D(x') \ll 0$）保持单位梯度权重。（**b**）加入**零中心梯度惩罚 $R_1 + R_2$**（§{sec_gan_convergence}）与指数滑动平均（**EMA**，§{sec_dcgan}），以抑制极小极大旋转动力学。（**c**）度量**逐类 $K$-NN 召回率**（§{sec_gan_conditional}），捕获被高分类器一致率掩盖的类内模式坍缩。

<!--en:a8dec3da-->
::: {.slide title="小结：核心符号与全章综合"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:203ebc5e-->
- **双样本域与对数密度比**：真实样本 $x \sim p$ 与生成样本 $x' = G(z) \sim q$ 构成均衡混合 $m = \frac{1}{2}(p + q)$，最优评判器目标为 $\lambda(x) = \log(p(x)/q(x))$，贝叶斯后验为 $\eta(x) = \sigma(\lambda(x))$。

<!--en:6a8cae73-->
- **逐样本生成器权重**：分别用 $w_{\textrm{sat}} = \sigma(D(x'))$、$w_{\textrm{ns}} = \sigma(-D(x'))$ 或平移不变权重 $1 - w_{\textrm{Rp}} = \mathbb{E}_p[\sigma(D(x) - D(x'))]$ 对 $\nabla_\theta D(G_\theta(z))$ 重新加权。

<!--en:be63adec-->
- **平衡点阻尼**：零中心惩罚 $R_1 + R_2 = \frac{\gamma}{2}(\mathbb{E}_p\|\nabla_x D\|^2 + \mathbb{E}_q\|\nabla_{x'} D\|^2)$ 在 $q = p$（$\nabla_x D^\star = \mathbf{0}$）处为零，同时稳定极小极大轨迹。
