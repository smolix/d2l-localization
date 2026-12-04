<!--en:49b70a11-->
# 对抗图像生成

<!--en:0ce6b095-->
:numref:`sec_basic_gan` 中的多层感知机生成了可辨识的 $28 \times 28$ Fashion-MNIST 轮廓，但由于全连接层忽略空间局部性，其纹理呈颗粒状。生成一张 $64 \times 64$ RGB 图像需要从 100 维潜在向量产出 $12{,}288$ 个像素值。由此引出两个问题：

<!--en:c7caa376-->
1. 什么样的卷积架构能够稳定地进行对抗图像生成训练？

<!--en:a86b90d2-->
2. 在没有似然函数的情况下，如何定量评估并比较图像生成器？

<!--en:dda3900e-->
卷积生成器与判别器最早通过 :citet:`Radford.Metz.Chintala.2015` 的深度卷积 GAN（DCGAN）将 GAN 扩展到了自然图像领域。尽管扩散模型（:numref:`chap_diffusion`）此后成为通用图像合成的主流方法，卷积判别器与特征空间评估指标在现代图像词元化器和单步蒸馏生成器中依然处于核心地位（:numref:`sec_gan_beyond`）。

<!--en:223f61a6-->
本节在包含 40,597 张 $64 \times 64$ 宝可梦像素图的数据集上展开训练。我们首先实现经典的 2015 年 DCGAN 架构，然后受 R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` 启发构造一个极简的无规范化卷积主干。通过在三种目标函数（无惩罚经典 logistic 损失、带 $R_1 + R_2$ 惩罚的经典 logistic 损失，以及带 $R_1 + R_2$ 惩罚的相对配对损失）下训练这一无规范化主干，我们检验零中心梯度惩罚（:numref:`sec_gan_convergence`）能否取代批量规范化及其他架构启发式技巧。接着我们实现标准的特征空间评估指标——Fréchet 距离（FID）、核 Inception 距离（KID）以及 $k$-NN 精确率与召回率，并考察潜空间插值与判别器过拟合。

<!--en:f34a8962-->
## DCGAN 架构

<!--en:9a2ac32a-->
DCGAN :cite:`Radford.Metz.Chintala.2015` 保留了 :numref:`sec_basic_gan` 的经典非饱和 logistic 目标，并通过一组架构约定稳定卷积训练：

<!--en:5de4940a-->
- 生成器中的空间上采样采用*转置卷积*（微步卷积），而判别器中的下采样采用带步幅卷积以取代汇聚层。

<!--en:1f14b42f-->
- 除生成器输出层与判别器输入层外，每个卷积层之后均施加*批量规范化*。

<!--en:fcfb6174-->
- 生成器隐藏层使用 ReLU、输出层使用 $\tanh$（匹配 $[-1, 1]$ 的像素范围），而判别器全程使用 leaky ReLU（$\text{slope} = 0.2$）以防止零梯度死区。

<!--en:416195ca-->
- 权重从 $\mathcal{N}(0, 0.02^2)$ 初始化，Adam 采用降低后的动量 $\beta_1 = 0.5$。

<!--en:2c3850f5-->
### 宝可梦像素图数据集

<!--en:1f2c9537-->
我们的数据集包含来自 [pokemondb.net](https://pokemondb.net/sprites) 的 721 种宝可梦共 40,597 张 RGB 像素图，已缩放至 $64 \times 64$ 并归一化到 $[-1, 1]$。由于整个数据集可装入内存，`load_pokemon` 直接将其解码为单个张量。

<!--en:5e89459f-->
通过固定置换划出十分之一的图像，全程不参与训练。它们既作为评估生成图像的真实参照样本，也用于检验评判器是否给训练图像打出了高于未见图像的分数。划分按图像而非按物种进行，因此同一物种的不同变体可能同时出现在两边，复制训练像素图的生成器也可能落在留出变体附近。

<!--en:53d12cd4-->
### 转置卷积与批量规范化

<!--en:7944a414-->
为将 100 通道的 $1 \times 1$ 特征图上采样为 $64 \times 64$ 图像，DCGAN 使用*转置卷积*（:numref:`sec_transposed_conv`）。核大小为 $k$、步幅为 $s$、填充为 $p$ 的转置卷积将 $n \times n$ 空间网格映射为边长如下的输出：

<!--en:699a7d9e-->
取 $k = 4, s = 2, p = 1$ 时，每层将空间分辨率翻倍（$n \to 2n$）；首层取 $k = 4, s = 1, p = 0$，将 $1 \times 1$ 输入扩展为 $4 \times 4$。反之，取 $k = 4, s = 2, p = 1$ 的带步幅卷积将空间分辨率减半。

<!--en:4f1346b0-->
如 :numref:`fig_gan_dcgan` 所示，DCGAN 生成器串联五个转置卷积，依次跨越分辨率 $1 \to 4 \to 8 \to 16 \to 32 \to 64$，每阶段通道数减半，最终输出 3 个 RGB 通道。判别器以带步幅卷积镜像这一层级结构，直至输出单个 $1 \times 1$ logit。

<!--en:f3bfbf48-->
![DCGAN 架构 :cite:`Radford.Metz.Chintala.2015`（基础通道宽度 512，$4 \times 4$ 卷积核）。生成器通过转置卷积将 100 维潜在向量映射为 $64 \times 64$ RGB 图像；评判器以带步幅卷积反向执行该层级结构。除生成器输出层与评判器输入块外，每个块均使用批量规范化。](../img/mdl-gan-dcgan.svg)

<!--en:261594fc-->
将四个 `G_block` 阶段与末尾的转置卷积及 `tanh` 堆叠构成 `net_G`，而四个 `D_block` 阶段（首块省略批量规范化）接一个 $4 \times 4$ 卷积构成 `net_D`；对两个 100 维潜在向量做一次前向传播即可验证二者的输出形状：

<!--en:d589dd62-->
### 使用经典损失进行训练

<!--en:6065b2da-->
:numref:`sec_basic_gan` 中交替执行评判器 logistic 回归步与生成器非饱和步的循环 `d2l.train_gan` 可原封不动地用于图像。我们沿用 DCGAN 配置，仅将小批量大小从论文的 128 增至 256：学习率 $2 \cdot 10^{-4}$，$\beta_1 = 0.5$，卷积核从 $\mathcal{N}(0, 0.02^2)$ 初始化；批量规范化的缩放参数从 $\mathcal{N}(1, 0.02^2)$ 初始化、偏置为零，与作者开源代码一致。

<!--en:46765edb-->
我们从生成器近期权重的平均而非最后一步权重采样。`EMA` 维护参数的指数滑动平均，每步更新为

<!--en:df4704de-->
使得历史步的权重每过 $n_{1/2}$ 步（即*半衰期*）减半。由于博弈迭代点围绕平衡点旋转（:numref:`sec_gan_convergence`），它们的平均位置比单步迭代点更接近平衡点。批量规范化统计量并非可训练参数，平均副本直接从实时网络复制它们；这些复制值对应实时权重而非平均权重，因此训练结束后需重新估计。

<!--en:55993539-->
本节后续实验对 32,000 张图像取平均，在批量大小 64 下对应半衰期 500 步。在批量大小 256 下，同样的 32,000 张图像需 125 步，不足本次运行总计 2,840 步（20 轮，每轮 142 步）的二十分之一。

<!--en:fb1ae5b0-->
打印出的评判器损失是 :numref:`sec_basic_gan` 中两个小批量均值之和，在平衡点处等于 $2 \log 2 \approx 1.39$；生成器损失在平衡点处则等于 $\log 2 \approx 0.69$。

<!--en:1b036a95-->
下一单元在训练模式下用 100 个新的潜在编码小批量驱动平均生成器，从而重新估计平均权重的批量规范化统计量。滑动统计量每批以 0.1 的速率遗忘，因此复制而来的旧值仅保留 $0.9^{100} \approx 3 \cdot 10^{-5}$ 的权重，相当于完全清零。

<!--en:058a2619-->
我们在评估模式下采样，确保每张生成图像仅依赖自身的潜在编码。

<!--en:29851e2c-->
生成的像素图在白色背景上呈现出多样的轮廓与配色，但纹理略显斑驳。注意判别器损失（$\sim 0.25\text{--}0.45$）虽远低于 $2\log 2 \approx 1.39$，却并未引发模式坍缩。

<!--en:b69ac394-->
## 无规范化主干网络

<!--en:e7113128-->
在 DCGAN 之后的数年间，大规模图像 GAN 累积了众多架构稳定技巧（StyleGAN2 :cite:`Karras.Laine.Aittala.ea.2020` 组合了十种不同技术）。R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` 证明，一旦用 $R_1 + R_2$ 梯度惩罚与相对配对损失对目标函数加以正则化，这些特设架构装置均可移除。特别是，使用 $R_1$ 与 $R_2$ 时必须在判别器中省去批量规范化，因为批量规范化在小批量内耦合各样本，会破坏逐样本输入梯度的计算。

<!--en:bdd2d929-->
### 架构与扇入初始化

<!--en:075c9db5-->
我们构建一个不含规范化层、亦无输出 $\tanh$ 的极简卷积主干（:numref:`fig_gan_backbone`）：

<!--en:9d929955-->
- 生成器将可学习的 $4 \times 4 \times 128$ 常量张量与 $z$ 的线性投影（$4 \times 4 \times 100$，外加 :numref:`sec_gan_conditional` 中用于类别条件控制的可选通道）连结，再经四次双线性插值上采样（$4 \to 8 \to 16 \to 32 \to 64$），每次后接 $3 \times 3$ 卷积与 leaky ReLU（$\text{slope} = 0.2$）。双线性上采样接 $3 \times 3$ 卷积可避免转置卷积重叠不均引发的棋盘伪影（:numref:`fig_gan_transposed_overlap`）:cite:`Odena.Dumoulin.Olah.2016`。

<!--en:5fc2d4d5-->
- 评判器镜像这一结构，用 $3 \times 3$ 卷积、leaky ReLU 与双线性下采样将图像降至 $4 \times 4$ 特征图 $\phi(x)$，再接线性输出头。

<!--en:cfc66be1-->
- 为在无批量规范化时保持跨层激活方差，所有权重采用针对斜率 $0.2$ 的 leaky ReLU 缩放的 He 扇入初始化 :cite:`He.Zhang.Ren.ea.2015`：方差为 $2 / ((1 + 0.2^2)\,n_{\mathrm{in}})$。

<!--en:871cea05-->
![无规范化卷积主干。生成器将可学习的 $4 \times 4 \times 128$ 常量与投影后的潜在向量组合，再经四阶段双线性上采样、$3 \times 3$ 卷积与 leaky ReLU。评判器以双线性下采样镜像这一层级结构，最终接线性头。](../img/mdl-gan-backbone.svg)

<!--en:d0e859ce-->
![步幅为 2 的转置卷积重叠次数。每个输入像素将卷积核的一份副本印在输出上，每个数字统计远离边界处的该输出像素被多少份副本覆盖，图中勾勒了相邻两份副本的轮廓。采用 $3 \times 3$ 卷积核（左）时，覆盖次数在 4、2、1 之间交替，即便权重为常数也会绘出棋盘格；采用尺寸为步幅倍数的 $4 \times 4$ 卷积核（右）时，每个像素均被覆盖四次。](../img/mdl-gan-transposed-overlap.svg)

<!--en:16d92ecf-->
评判器镜像生成器：四个阶段的卷积、leaky ReLU 与双线性下采样将 $64 \times 64$ 图像降至 $4 \times 4$，随后经一个混合卷积与线性头返回单个分数。

<!--en:7267de97-->
生成器有 $\sim 2.8\text{M}$ 参数，评判器有 $\sim 1.6\text{M}$ 参数。

<!--en:33e620a8-->
## 受控损失函数对比

<!--en:ec05deb8-->
### 三个实验组

<!--en:f7aa79a4-->
我们从完全相同的初始权重出发，使用 Adam（$\beta_1 = 0, \beta_2 = 0.99, \text{lr} = 2 \times 10^{-4}$）、批量大小 64、随机水平翻转与 EMA（$\text{half-life} = 500$ 步）将无规范化主干训练三次，仅改变训练目标：

<!--en:07a5188f-->
其中 $L(D)$ 为经典 logistic 损失（`d2l.gan_loss_D`）或相对配对损失（`d2l.rpgan_loss_D`），生成器使用对应的非饱和损失：

<!--en:8e72bae3-->
| 实验组 | 评判器损失 | 梯度惩罚 | 步数 |

<!--en:c298424f-->
| `NS` | 经典 logistic | $\gamma = 0$（无） | 6,000 |

<!--en:1896ad0d-->
| `NS + R1 + R2` | 经典 logistic | $\gamma = 10$ | 12,000 |

<!--en:5e99d714-->
| `RpGAN + R1 + R2` | 相对配对 | $\gamma = 10$ | 12,000 |

<!--en:61fe43a0-->
对比前两组可隔离 $R_1 + R_2$ 梯度惩罚的作用（无惩罚组在第 6,000 步提前停止，因为它远在此前就已坍缩）；对比后两组可隔离成对排序的作用（练习 :exref:`ex_dcgan-penalty-weight-resolution` 分析 $\gamma$ 如何随图像分辨率缩放）。两个保存的辅助函数支撑训练循环：`sample_real` 抽取带水平翻转的随机小批量，`pair_stats` 计算成对排序准确率 $\hat P(D(x) > D(x'))$ 与平均相对排序权重 $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$。

<!--en:1360b763-->
在 JAX 中，我们首先编译 `r3gan_step`，将 `d2l.critic_step` 与 `d2l.generator_step` 合并为每次训练迭代的单次 JIT 编译调用：

<!--en:5ac5a855-->
保存的训练循环 `train_r3gan` 在翻转后的真实小批量上交替调用 :numref:`sec_gan_convergence` 的 `d2l.critic_step` 与 `d2l.generator_step`，并在每步后更新 EMA 生成器。评判器步返回 $R_1$ 与 $R_2$ 的小批量均值，因此每组都会记录评判器在真实图像上的陡峭度 $\mathbb{E}_x\|\nabla_x D(x)\|^2$（第一组中权重 $\gamma = 0$）。每隔 250 步，循环还会对 256 个新样本对调用 `pair_stats`：

<!--en:38e55f80-->
`train_arm` 在每组中用相同随机种子构造两个网络并完成训练，返回评判器的训练–留出差距：即它在 1,024 张训练图像与 1,024 张留出图像上的平均打分之差。

<!--en:31fa408d-->
带惩罚步的开销高于无惩罚步，因为惩罚项需要对评判器的输入梯度再求一次导。每次运行结束后，我们打印最后 2,000 步内八次检查的平均评判器损失与惩罚值，以及训练–留出差距。

<!--en:5c279c0f-->
两个带惩罚评判器均稳定在略低于各自平衡值的水平（经典 logistic 为 $1.04$ 对比 $2\log 2 \approx 1.39$；配对为 $0.47\text{--}0.51$ 对比 $\log 2 \approx 0.69$），而无惩罚评判器跌至 $0.57\text{--}0.58$。

<!--en:690cf827-->
### 训练轨迹与生成样本

<!--en:72bd2f80-->
每隔 250 步绘制评判器平方输入梯度 $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$、成对排序准确率 $\hat P(D(x) > D(x'))$ 以及相对排序权重 $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$，可以清晰看到梯度惩罚如何稳定训练：

<!--en:2c9526bf-->
没有 $R_1 + R_2$ 时，评判器平方梯度范数飙升两个数量级（高达 $1\text{--}8$，而带惩罚评判器仅为 $\sim 0.01$）。尽管三个评判器都能正确排序 $> 90\%$ 的样本对，带惩罚评判器保持了适度的分数间隔（$w_{\mathrm{Rp}} \in [0.25, 0.40]$，对应约 $0.7$ 的中位 logit 差），而无惩罚评判器则将 $w_{\mathrm{Rp}}$ 压低至 $0.15$ 以下。

<!--en:a759f42e-->
为直观比较样本质量，我们先定义辅助函数 `tile_images`，将 $[-1, 1]$ 中的一批图像拼接成单个 $[0, 1]$ 网格：

<!--en:a9dec851-->
现在我们在相同的 64 个潜在向量 `z_show` 上评估全部四个 EMA 生成器——DCGAN 与三个无规范化实验组——并将输出拼成 $8 \times 8$ 网格：

<!--en:ee7a24ce-->
在既无批量规范化也无梯度惩罚的情况下，`NS` 组发生彻底的模式坍缩（对全部 64 个潜在编码只产出均匀的灰色纹理；见练习 :exref:`ex_dcgan-rerun-arm-classic-loss`）。加入 $R_1 + R_2$（`NS + R1 + R2` 与 `RpGAN + R1 + R2`）成功避免了坍缩，在干净的白色背景上生成了多样、居中的像素图轮廓。

<!--en:ae892e27-->
## 定量评估指标

<!--en:c70106dc-->
目视检查很容易发现灾难性坍缩，但要比较两个正常工作的生成器，则需要定量指标。标准 GAN 评估流程通过预训练特征提取器 $\phi(x) \in \mathbb{R}^d$ 嵌入 $n$ 张真实图像与 $n$ 张生成图像，并利用 :numref:`sec_gan_objectives` 中的闭式距离度量两个经验特征分布之间的差异。

<!--en:cbb2d481-->
### FID 与 KID

<!--en:81b55e3e-->
1. **Fréchet Inception 距离（FID）**:cite:`Heusel.Ramsauer.Unterthiner.ea.2017` 用多维高斯分布 $\mathcal{N}(\mu_p, \Sigma_p)$ 与 $\mathcal{N}(\mu_q, \Sigma_q)$ 分别拟合真实与生成特征点云，并计算二者之间的平方 Wasserstein-2 距离 :cite:`Dowson.Landau.1982,Givens.Shortt.1984`：

   $$
   \begin{aligned}
   \mathrm{FID}
   &= \big\| \mu_p - \mu_q \big\|^2 \\
   &\quad + \operatorname{tr}\!\Big( \Sigma_p + \Sigma_q
   - 2 \big( \Sigma_p^{1/2}\, \Sigma_q\, \Sigma_p^{1/2} \big)^{1/2} \Big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_fid`

   FID 仅依赖特征分布的前两阶矩，且其代入式样本协方差估计在有限样本量下具有 $O(1/n)$ 的正偏差（练习 :exref:`ex_dcgan-measure-finite-sample-bias`）。

<!--en:1143fbfe-->
2. **核 Inception 距离（KID）**:cite:`Binkowski.Sutherland.Arbel.ea.2018` 采用三次多项式核 $k(u, v) = (u^\top v / d + 1)^3$ 计算无偏平方最大均值差异（`d2l.mmd2_unbiased`，:numref:`sec_gan_objectives`），可比较高达三阶的特征矩（练习 :exref:`ex_dcgan-moments-fid-kid`）：

   $$
   \begin{aligned}
   \widehat{\mathrm{MMD}}^2
   &= \frac{1}{n_p(n_p-1)} \sum_{i \neq i'} k\big(\phi(x_i), \phi(x_{i'})\big) \\
   &\quad + \frac{1}{n_q(n_q-1)} \sum_{j \neq j'} k\big(\phi(x'_j), \phi(x'_{j'})\big) \\
   &\quad - \frac{2}{n_p n_q} \sum_{i,j} k\big(\phi(x_i), \phi(x'_j)\big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_kid`

<!--en:cd64a997-->
### 特征提取网络

<!--en:ccb9c3b6-->
标准基准通常使用 ImageNet 预训练 Inception-v3 网络的 2,048 维特征或自监督 DINOv2 特征计算 FID 与 KID :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Oquab.Darcet.Moutakanni.ea.2024`。为保持本笔记本自包含，我们在 $32 \times 32$ 分辨率上训练轻量级三块 CIFAR-10 分类器 `d2l.FeatureCNN`（:numref:`subsec_utils_feature_cnn`）15 轮，并取其 128 维倒数第二层作为 $\phi$（通过 $2 \times 2$ 平均汇聚将 $64 \times 64$ 像素图下采样至 $32 \times 32$）。

<!--en:450419b5-->
借助 `batched` 实现内存安全评估，我们加载 CIFAR-10，在 $32 \times 32$ 分辨率下带随机 4 像素平移训练 `d2l.FeatureCNN`，并验证其测试集分类准确率：

<!--en:49a641c9-->
### 精确率与召回率

<!--en:64be1072-->
像 FID 或 KID 这样的单一距离会把两种截然不同的失效模式混为一谈：*保真度差*（在 $p$ 支集之外生成不逼真的图像）与*覆盖度差*（模式遗漏，未能覆盖 $p$ 的部分区域）。:citet:`Kynkaanniemi.Karras.Laine.ea.2019` 利用特征空间中的 $K$-近邻球将二者分离。以每个真实特征 $\phi(x_i)$ 为球心，作触及其第 $K$ 近真实邻居的欧氏球 $B(\phi(x_i), r_i)$；在生成特征中同理定义 $B(\phi(x'_j), r'_j)$（我们取 $K = 3$）。于是：

<!--en:fe8ec8eb-->
*精确率*是落入估计真实特征支集内的生成样本比例，而*召回率*是被估计生成特征支集覆盖的真实样本比例。当生成器坍缩到单一输出时，其 $K$-NN 半径 $r'_j$ 收缩为零，将召回率压至 $0$。

<!--en:a6739e5e-->
### 为各次运行打分

<!--en:7ed020bf-->
我们从每个生成器的滑动平均副本抽取 $n = 4{,}059$ 个样本，对照全部 4,059 张留出像素图打分。每个生成器都在两组独立潜在编码抽样上评估，因此第二行反映了仅更换样本时的波动幅度。作为下限基准，我们将两组互不相交的 4,059 张训练图像互相对照：二者之间的任何距离均来自估计噪声，对 FD 而言还包含有限样本偏差。由于所用特征网络是我们自训的，我们将分数称为 FD 与 $\mathrm{MMD}^2$ 而非 FID 与 KID；它们不能直接与论文发表值比较（后者样本量也高出十二倍）。无规范化主干没有 tanh 输出，因此打分前先对输出截断；最后两列报告截断前原始像素值大于 $+1$ 与小于 $-1$ 的比例。

<!--en:d3c3cc72-->
每组特征均与留出像素图的特征对比；第一行为真实下限基准。

<!--en:97919362-->
该表揭示了几条关键经验：

<!--en:4e846ab4-->
1. **真实对真实下限基准**：两组互不相交的 $4{,}059$ 张真实像素图得分为 $\text{FD} \approx 0.2$（源于有限样本协方差偏差）、$\widehat{\mathrm{MMD}}^2 \approx 0.000$，以及 $0.95$ 的精确率/召回率。更换第二组潜在编码抽样对 FD 的影响为 $\leq 0.2$。

<!--en:2caff9c3-->
2. **坍缩对比带惩罚训练**：发生坍缩的无惩罚 `NS` 组得分为 $\text{FD} \approx 64\text{--}72$，且 $\text{recall} = 0.00$、$\text{precision} \leq 0.07$。加入 $R_1 + R_2$ 将 FD 降低一个数量级（$\sim 3.5\text{--}5.5$），并将精确率提升至 $\sim 0.35\text{--}0.4$、召回率提升至 $\sim 0.4$。

<!--en:9afe1c5e-->
3. **特征空间敏感性（DCGAN 对比带惩罚主干）**：尽管带惩罚主干在 $64 \times 64$ 下生成了更干净的视觉轮廓与纯白背景，2015 年的 DCGAN 在我们的 $32 \times 32$ CIFAR-10 分类器特征下却取得了更低的 FD（$\sim 2$）与 $\widehat{\mathrm{MMD}}^2$——因为 $2 \times 2$ 下采样平滑掉了 DCGAN 的高频斑驳。特征空间指标始终反映其底层特征网络的不变性与分辨率。

<!--en:ee96e2fa-->
## 潜空间插值与评判器过拟合

<!--en:33782492-->
### 潜空间插值

<!--en:b788f25a-->
为检验生成器学到的是从潜在编码到图像的平滑映射而非死记硬背离散模板，我们在 64 对潜在向量之间作线性插值 $z_t = (1 - t)z_0 + t z_1$（$t \in [0, 1]$），并将生成图像 $G(z_t)$ 与逐像素渐变混合 $(1 - t)G(z_0) + t G(z_1)$ 作对比。

<!--en:2955f868-->
中间潜空间插值保持与随机生成抽样相同的特征精确率（$\sim 0.35\text{--}0.38$），并在形状与色彩上平滑过渡；而逐像素混合则产生重影双曝光，特征精确率腰斩（$\sim 0.18\text{--}0.21$）。

<!--en:603b81a4-->
### 评判器过拟合与无泄漏增强

<!--en:42f4e159-->
在 $1.6\text{M}$ 参数与 $36{,}538$ 张训练像素图下，评判器在 12,000 步内大约见过每张训练图 20 次。带惩罚评判器的训练–留出打分差距极小（$+0.02$ 至 $+0.05$，而真伪间隔为 $\sim 0.7$；练习 :exref:`ex_dcgan-scale-free-overfitting-statistic`）。但在更小的数据集或更长的训练中，判别器记忆会令 FID 恶化 :cite:`Karras.Aittala.Hellsten.ea.2020`。标准对策——自适应判别器增强（ADA，:citet:`Karras.Aittala.Hellsten.ea.2020`）与 DiffAugment :cite:`Zhao.Liu.Lin.ea.2020`——在梯度路径内对真实与生成图像同时施加可逆的*无泄漏*增强（相比之下，仅增强真实图像——如我们的水平翻转——会训练生成器去拟合增广后的分布；练习 :exref:`ex_dcgan-augmentation-leaks`）。

<!--en:30ac03ff-->
## 小结

<!--en:c913f398-->
DCGAN 借助转置与带步幅卷积、批量规范化、小方差权重初始化（$\sigma = 0.02$）以及 $\beta_1 = 0.5$ 的 Adam，稳定了经典 logistic 损失下的卷积对抗训练。移除批量规范化与架构稳定器会导致无惩罚 logistic 损失彻底坍缩，而加入零中心梯度惩罚（$R_1 + R_2$）可将评判器梯度降低两个数量级，使极简双线性重采样主干可靠训练。对生成器权重做指数滑动平均可进一步抑制极小极大振荡，但存在批量规范化时需重新校准其滑动统计量。最后，定量图像评估通过 Fréchet 距离（:eqref:`eq_gan_fid`）、核 Inception 距离（:eqref:`eq_gan_kid`）以及 $K$-NN 精确率与召回率比较真实与生成特征点云，并始终以真实对真实有限样本下限为标尺。

<!--en:2294243a-->
## 练习

<!--en:079b218a-->
1. **梯度惩罚权重与图像分辨率**。由于 $\nabla_x D(x)$ 具有长度倒数的量纲，惩罚权重 $\gamma$ 依赖图像分辨率与像素缩放。
    1. 设 $U$ 将 $64 \times 64$ 图像 $x$ 的每个像素复制为 $2 \times 2$ 块上采样至 $128 \times 128$，设 $A$ 对每个 $2 \times 2$ 块取平均使得 $D' = D \circ A$ 满足 $D'(Ux) = D(x)$。用 $\|\nabla D(x)\|^2$ 表示 $\|\nabla D'(Ux)\|^2$，并求出使 $128 \times 128$ 惩罚等于 $64 \times 64$ 惩罚的权重 $\gamma'$。
    1. 若将像素值归一化到 $[0, 1]$ 而非 $[-1, 1]$，$\gamma$ 应如何重新缩放？
    1. 将（a）中的结果与 StyleGAN2-ADA :cite:`Karras.Aittala.Hellsten.ea.2020` 中使用的经验公式 $\gamma \propto r^2 / B$（分辨率 $r$、批量大小 $B$）联系起来。
   :exlabel:`ex_dcgan-penalty-weight-resolution`

<!--en:25d1f16f-->
1. [code] **无标度评判器过拟合统计量**。为在不同打分尺度的目标之间比较评判器记忆程度，:citet:`Karras.Aittala.Hellsten.ea.2020` 定义了

   $$
   \begin{aligned}
   r_v &= \frac{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]}{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{generated}}]}, \\
   r_t &= \mathbb{E}\big[\operatorname{sign}(D_{\textrm{train}})\big].
   \end{aligned}
   $$

    1. 证明 $r_v$ 对正仿射变换 $D \mapsto aD + c$（$a > 0$）保持不变，而原始差值 $\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]$ 随 $a$ 缩放，$r_t$ 则依赖平移 $c$。
    1. 对平移不变的配对评判器，$\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ 在 $D$ 的哪些变换下保持不变？当训练分数与留出分数服从相同分布时，它取何值？
    1. 修改 `train_arm` 以返回 `net_D`，并在 1,024 张图像上为三个实验组分别计算 $r_v$ 与 $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$。
   :exlabel:`ex_dcgan-scale-free-overfitting-statistic`

<!--en:9cc0a1eb-->
1. [code] **FID 与 KID 的有限样本偏差**。
    1. 对 $n \in \{250, 500, 1000, 2000, 4059\}$ 各执行五次随机划分，计算两组互不相交的 $n$ 张训练像素图之间的真实对真实 FD 与 $\widehat{\mathrm{MMD}}^2$。
    1. 对 FD 关于 $1/n$ 作线性回归并外推至 $1/n \to 0$（:citet:`Chong.Forsyth.2020`）。在 $n = 500$ 与 $n = 4{,}059$ 处有限样本偏差有多大？
    1. 对 `RpGAN + R1 + R2` 生成器对照留出像素图重复 $1/n$ 线性拟合。由于 $1/n$ 的斜率依赖生成器的特征协方差，解释为何小 $n$ 处的有限样本偏差可能逆转两个生成器的排序。
   :exlabel:`ex_dcgan-measure-finite-sample-bias`

<!--en:8021cfc2-->
1. [code] **权重初始化与模式坍缩**。● 将样本多样性定义为 `z_show` 上生成图像的平均成对特征距离除以 64 张留出像素图的平均成对特征距离。
    1. 对无惩罚 `NS` 组在 He 扇入初始化以及 $\sigma \in \{0.01, 0.02, 0.05\}$ 的 $\mathcal{N}(0, \sigma^2)$ 初始化下，在 5,000 步内每隔 500 步记录样本多样性与 $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$。评判器梯度范数的尖峰是否先于多样性骤降出现？
    1. 用三个随机种子重复扇入初始化运行，测量坍缩步数在种子间的变化幅度。
   :exlabel:`ex_dcgan-rerun-arm-classic-loss`

<!--en:abbb7a5b-->
1. **FID 与 KID 捕获的矩**。●
    1. 利用二项式定理展开三次 KID 核 $k(u, v) = (u^\top v / d + 1)^3$，证明总体 $\mathrm{MMD}^2(p, q)$ 等于

       $$\sum_{j=1}^{3} \binom{3}{j} d^{-j}\, \big\| \mathbb{E}_p[u^{\otimes j}] - \mathbb{E}_q[u^{\otimes j}] \big\|_F^2,$$

       从而比较特征分布的前三阶矩。
    1. 在一维（$d = 1$）下，计算 $p = \mathcal{N}(0, 1)$ 与下列分布之间的总体 FID 及三次核 $\mathrm{MMD}^2$：（i）平移指数分布 $X - 1$，其中 $X \sim \textrm{Exp}(1)$（均值 $0$、方差 $1$、偏度 $2$）；（ii）对称混合分布 $\tfrac12\mathcal{N}(-a, 1 - a^2) + \tfrac12\mathcal{N}(a, 1 - a^2)$（$0 < a < 1$）。
   :exlabel:`ex_dcgan-moments-fid-kid`

<!--en:bce0717a-->
1. **无泄漏数据增广**。● 设 $F$ 为水平翻转算子，$T_\rho r = (1 - \rho)r + \rho\,F_\# r$ 为以概率 $\rho$ 翻转来自 $r$ 的样本所得到的分布。
    1. 当仅对真实图像以 $\rho = \tfrac12$ 翻转（如 `sample_real`）时，生成器被训练拟合 $T_{1/2} p$。若比例为 $\alpha$ 的真实像素图只朝左而无朝右对应物，最优生成器的样本中有多大比例会朝右？
    1. 当在评判器内部对真实与生成图像同时施加 $T_\rho$ 时，利用 $F^2 = I$ 证明只要 $\rho \neq \tfrac12$，就有 $T_\rho q = T_\rho p \implies q = p$（*无泄漏*，:citet:`Karras.Aittala.Hellsten.ea.2020`）；而在 $\rho = \tfrac12$ 处，任何与 $p$ 共享翻转对称化密度的分布都无法与 $p$ 区分。
   :exlabel:`ex_dcgan-augmentation-leaks`

<!--en:0168d7f7-->
[讨论](https://d2l.discourse.group/t/36812)

<!--en:2f3e9583-->
深度卷积 GAN 与架构稳定化<br>**转置卷积 · DCGAN 约定 · EMA 与 BatchNorm 重校准 · 无规范化 R3GAN 主干 · FID、KID 与精确率/召回率**

<!--en:35b9cdb9-->
::: {.slide title="从扁平向量扩展到 64×64 RGB 图像"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:a3111a77-->
全连接 MLP 生成器（§{sec_basic_gan}）忽略二维局部性，只给出颗粒状的 $28 \times 28$ 轮廓；$64 \times 64$ RGB 图像更具挑战性：

<!--en:e10682ad-->
- **高维空间合成**：一张 $64 \times 64$ RGB 图像包含 $3 \times 64 \times 64 = 12{,}288$ 个相关像素值，由 $100$ 维潜在向量 $z \sim \mathcal{N}(0, I_{100})$ 生成。

<!--en:53247227-->
- **基准数据集（$40{,}597$ 张宝可梦像素图）**：缩放到 $64 \times 64$ 并归一化至 $[-1, 1]$，划分为 $36{,}538$ 张训练图与 $4{,}059$ 张留出测试图供定量评估。

<!--en:fc02691c-->
- **两个核心问题**：（1）零中心梯度惩罚（$R_1 + R_2$）能否取代 BatchNorm 与架构稳定技巧？（2）无似然时如何量化图像保真度与模式覆盖度？

<!--en:a24e26c4-->
::: {.slide title="借助转置卷积进行空间上采样"}

<!--en:b6eae6dc-->
[分辨率翻倍]{.kicker}

<!--en:ad1ec1ba-->
- **分辨率翻倍层级**：第 1 阶段（$k = 4, s = 1, p = 0$）将 $1 \times 1 \to 4 \times 4$；第 2–5 阶段（$k = 4, s = 2, p = 1$）沿 $4 \to 8 \to 16 \to 32 \to 64$ 逐级翻倍。

<!--en:b76a100f-->
- **棋盘重叠陷阱（Odena 等，2016）**：当卷积核大小 $k$ 不能被步幅 $s$ 整除（如 $k = 3, s = 2$）时，相邻输出像素的重叠次数交替出现（$2, 1, 2, 1$），从而印出棋盘伪影。

<!--en:e453b079-->
::: {.slide title="2015 年 DCGAN 架构与稳定化约定"}

<!--en:fc0cea51-->
[架构约定]{.kicker}

<!--en:9fa67d90-->
Radford、Metz 与 Chintala（2015）通过五项架构约定稳定了无惩罚非饱和 logistic 损失：

<!--en:2bac0b35-->
1. **全卷积层级**：在 $G$ 中用转置卷积（$512 \to 256 \to 128 \to 64 \to 3$）、在 $D$ 中用带步幅卷积取代所有汇聚层与全连接层。

<!--en:1a348546-->
2. **批量规范化**：除生成器输出层与判别器输入块外，在每个卷积层后施加批量规范化。

<!--en:fc065211-->
3. **激活、初始化与 Adam**：$G$ 采用 ReLU 与输出 $\tanh$；$D$ 全程采用 leaky ReLU（$\text{slope} = 0.2$）；权重采样自 $\mathcal{N}(0, 0.02^2)$；Adam 采用较低动量 $\beta_1 = 0.5$。

<!--en:e8e90be1-->
::: {.slide title="实现 DCGAN 生成器与评判器模块" only="pytorch"}

<!--en:5a2cf839-->
[代码构建]{.kicker}

<!--en:bcce77dd-->
::: {.slide title="实现 DCGAN 生成器与评判器模块" only="jax"}

<!--en:5a2cf839-2-->
[代码构建]{.kicker}

<!--en:2b40cbf8-->
DCGAN 初始化：卷积核采样自 $\mathcal{N}(0, 0.02^2)$，BatchNorm 缩放参数采样自 $\mathcal{N}(1, 0.02^2)$，滑动统计量衰减率为 $0.9$：

<!--en:0a270180-->
::: {.slide title="实现 DCGAN 生成器与评判器模块（续）" only="jax"}

<!--en:5a2cf839-3-->
[代码构建]{.kicker}

<!--en:53de967e-->
生成器块用转置卷积上采样；评判器块用带步幅卷积下采样：

<!--en:6859f9b8-->
::: {.slide title="实现 DCGAN 生成器与评判器模块（网络）" only="jax"}

<!--en:5a2cf839-4-->
[代码构建]{.kicker}

<!--en:ad26929f-->
堆叠这些模块将 100 维潜变量映射为 $64 \times 64$ RGB 图像，并映射回单个分数：

<!--en:19d942e0-->
::: {.slide title="EMA 权重平均与 BatchNorm 重校准" only="pytorch"}

<!--en:b5f00f5b-->
[抑制旋转轨道]{.kicker}

<!--en:2bc5bedd-->
由于极小极大梯度迭代点围绕平衡点盘旋（§{sec_gan_convergence}），其质心比末步迭代点更接近解，因此我们从生成器参数的**指数滑动平均**（EMA）采样：

<!--en:c4f2d78e-->
- **半衰期参数化（$n_{1/2}$ 步，$\beta = 2^{-1/n_{1/2}}$）**：
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  我们将半衰期设为 $32{,}000$ 张图像（批量大小 $256$ 时 $n_{1/2} = 125$ 步；批量大小 $64$ 时 $500$ 步）。

<!--en:9d2a1a2b-->
- **陷阱：过时的 BatchNorm 统计量**：从实时网络复制的均值/方差缓冲区与平均权重 $\bar{\theta}$ 不匹配。训练结束后，在 `train()` 模式下前向运行 $100$ 个新小批量（$0.9^{100} \approx 3 \times 10^{-5}$），为 $\bar{\theta}$ 重新校准 BatchNorm 缓冲区。

<!--en:a2c4041d-->
::: {.slide title="EMA 权重平均与 BatchNorm 重校准" only="jax"}

<!--en:b5f00f5b-2-->
[抑制旋转轨道]{.kicker}

<!--en:2bc5bedd-2-->
由于极小极大梯度迭代点围绕平衡点盘旋（§{sec_gan_convergence}），其质心比末步迭代点更接近解，因此我们从生成器参数的**指数滑动平均**（EMA）采样：

<!--en:c4f2d78e-2-->
- **半衰期参数化（$n_{1/2}$ 步，$\beta = 2^{-1/n_{1/2}}$）**：
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  我们将半衰期设为 $32{,}000$ 张图像（批量大小 $256$ 时 $n_{1/2} = 125$ 步；批量大小 $64$ 时 $500$ 步）。

<!--en:9d2a1a2b-2-->
- **陷阱：过时的 BatchNorm 统计量**：从实时网络复制的均值/方差缓冲区与平均权重 $\bar{\theta}$ 不匹配。训练结束后，在 `train()` 模式下前向运行 $100$ 个新小批量（$0.9^{100} \approx 3 \times 10^{-5}$），为 $\bar{\theta}$ 重新校准 BatchNorm 缓冲区。

<!--en:b432368a-->
::: {.slide title="EMA 权重平均与 BatchNorm 重校准（续）" only="jax"}

<!--en:b5f00f5b-3-->
[抑制旋转轨道]{.kicker}

<!--en:d80c2dfa-->
`average` 是一次编译更新：将副本的每个参数向实时模型推进，并复制其余状态（如 BatchNorm 统计量）：

<!--en:93e63b94-->
::: {.slide title="宝可梦像素图上的 DCGAN 训练结果"}

<!--en:14bf9eab-->
[20 轮基线]{.kicker}

<!--en:7beed333-->
以经典非饱和 logistic 损失训练 DCGAN $20$ 轮（批量大小 $256$ 下 $2{,}840$ 步，$\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$），可产出可辨识且多样的像素图：

<!--en:3169b1fd-->
- **视觉检验**：生成像素图在白底上呈现多样的轮廓与配色，但带有高频斑驳纹理。

<!--en:d0193b27-->
- **低于平衡值的评判器损失**：尽管 `loss_D`（$\sim 0.25\text{--}0.45$）远低于随机猜测水平 $2\log 2 \approx 1.39$，批量规范化与 $\mathcal{N}(0, 0.02^2)$ 初始化仍避免了模式坍缩。

<!--en:ae811728-->
::: {.slide title="为何移除 BatchNorm？R3GAN 极简主干"}

<!--en:9ca574c2-->
[从启发式技巧到带惩罚目标]{.kicker}

<!--en:3f445209-->
- **为何在 $R_1 + R_2$ 下必须移除 BatchNorm**？批量规范化会耦合小批量内的所有样本，使 $R_1$ 与 $R_2$ 所惩罚的独立逐样本输入梯度 $\nabla_{x_i} D(x_i)$ 失效。

<!--en:c1c99b0b-->
- **极简无规范化架构（受 R3GAN 启发，Huang 等，2024）**：
  - **双线性重采样 + $3 \times 3$ 卷积**：取代 $4 \times 4$ 转置/带步幅卷积，避免棋盘伪影。
  - **无规范化层且无输出 $\tanh$**：$G$（$2.8\text{M}$ 参数，始于可学习的 $4 \times 4 \times 128$ 常量 + 投影后的 $z$）与 $D$（$1.6\text{M}$ 参数）均使用 leaky ReLU（$\text{slope} = 0.2$）与 He 扇入初始化 $\mathrm{Var}(w) = \frac{2}{(1 + 0.2^2)\,n_{\mathrm{in}}}$。

<!--en:b461d260-->
::: {.slide title="实现无规范化生成器" layout="tight"}

<!--en:ccb020e5-->
[代码架构]{.kicker}

<!--en:49cc584e-->
- **4×4 主干 + 4 个双线性阶段**：将可学习的 $4 \times 4 \times 128$ 常量张量与投影后的潜在向量连结，再通过双线性重采样 + $3 \times 3$ 卷积 + leaky ReLU 逐级上采样：

<!--en:dc0074ae-->
::: {.slide title="实现无规范化生成器（代码）" layout="tight"}

<!--en:ccb020e5-2-->
[代码架构]{.kicker}

<!--en:2940236e-->
::: {.slide title="实现无规范化评判器" layout="tight"}

<!--en:ccb020e5-3-->
[代码架构]{.kicker}

<!--en:66aaa1ab-->
- **独立小批量行**：不使用 BatchNorm，以四阶段 $3 \times 3$ 卷积、leaky ReLU 与双线性下采样镜像 $G$，直至 $4 \times 4$ 特征图 $\phi(x)$：

<!--en:6259aa2e-->
::: {.slide title="实现无规范化评判器（代码）" layout="tight"}

<!--en:ccb020e5-4-->
[代码架构]{.kicker}

<!--en:5fcdb130-->
::: {.slide title="受控三组目标消融实验"}

<!--en:0663da23-->
[实验设计]{.kicker}

<!--en:32e84cac-->
我们从完全相同的初始权重出发将无规范化主干训练三次（Adam $\beta_1 = 0$、$\beta_2 = 0.99$、$\text{lr} = 2 \times 10^{-4}$、批量大小 $64$、水平翻转、EMA 半衰期 $500$ 步），每次仅变动一个目标要素：

<!--en:8162d4c0-->
| 实验组 | 评判器损失 $L(D)$ | 梯度惩罚 $\frac{\gamma}{2}(R_1 + R_2)$ | 训练步数 | 所检验假设 |

<!--en:fa0fcd32-->
| **`NS`** | 经典 logistic（`gan_loss_D`） | $\gamma = 0$（无） | $6{,}000$ | 无 BatchNorm 且无惩罚时，朴素主干能否训练？ |

<!--en:fdf2ee61-->
| **`NS + R1 + R2`** | 经典 logistic（`gan_loss_D`） | $\gamma = 10$ | $12{,}000$ | 零中心惩罚 $R_1 + R_2$ 能否取代 BatchNorm？ |

<!--en:35dbe314-->
| **`RpGAN + R1 + R2`** | 相对配对（`rpgan_loss_D`） | $\gamma = 10$ | $12{,}000$ | 成对排序能否进一步改进带惩罚经典对数损失？ |

<!--en:01dba6a4-->
::: {.slide title="评判器陡峭度、配对准确率与排序权重" layout="tight"}

<!--en:2b547e79-->
[训练动力学轨迹]{.kicker}

<!--en:b0b9dd59-->
每隔 $250$ 步记录 $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$、成对排序准确率 $\hat{P}(D(x) > D(x'))$ 与相对排序权重 $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$，即可看清无惩罚运行为何坍缩：

<!--en:dd7363ec-->
- **评判器陡峭度（$\mathbb{E}_x\|\nabla_x D\|^2$，左）**：没有 $R_1 + R_2$ 时，评判器梯度范数高出 $100\times$（$1\text{--}8$ 对比两个带惩罚组的 $\sim 0.01$）。

<!--en:273f7849-->
- **准确率与排序权重（中、右）**：三个评判器对 $> 90\%$ 的样本对排序正确，单看准确率无法预警坍缩。但无惩罚评判器将 $w_{\mathrm{Rp}}$ 压低到 $0.15$ 以下，而带惩罚评判器保持适度 logit 间隔（$w_{\mathrm{Rp}} \in [0.25, 0.40]$，中位差 $\approx 0.7$）。

<!--en:b8b95539-->
::: {.slide title="视觉对比：梯度惩罚防止模式坍缩"}

<!--en:2112c738-->
[生成像素图网格]{.kicker}

<!--en:21457778-->
在相同的 $64$ 个潜在向量 `z_show` 上评估全部四个 EMA 生成器：

<!--en:89c9a9fc-->
- 既无 BatchNorm 又无 $R_1 + R_2$ 时，无惩罚 `NS` 组完全坍缩为均匀灰色纹理；而两个带惩罚组（`NS + R1 + R2` 与 `RpGAN + R1 + R2`）在干净白底上生成了清晰多样的像素图轮廓。

<!--en:c6e73c89-->
::: {.slide title="特征空间评估：FID 与 KID" layout="tight"}

<!--en:f0159241-->
[定量质量指标]{.kicker}

<!--en:54199155-->
为定量比较生成器，我们用预训练特征提取器 $\phi(x) \in \mathbb{R}^d$ 嵌入真实与生成图像，并计算特征分布间的闭式距离：

<!--en:24f70f07-->
- **Fréchet Inception 距离（FID；Heusel 等，2017）**：用高斯分布 $\mathcal{N}(\mu_p, \Sigma_p)$ 与 $\mathcal{N}(\mu_q, \Sigma_q)$ 拟合真实与生成特征，计算其平方 $W_2$ 距离：
  $$\mathrm{FID} = \|\mu_p - \mu_q\|^2 + \operatorname{tr}\!\Big(\Sigma_p + \Sigma_q - 2\big(\Sigma_p^{1/2}\Sigma_q\Sigma_p^{1/2}\big)^{1/2}\Big)$$
  刻画前两阶矩；具有 $O(1/n)$ 的正有限样本协方差偏差。

<!--en:cd71c20c-->
- **核 Inception 距离（KID；Bińkowski 等，2018）**：采用三次多项式核 $k(u, v) = (u^\top v / d + 1)^3$ 的无偏 $\widehat{\mathrm{MMD}}^2$（比较高达三阶矩，在任意样本量 $n$ 下无偏）。

<!--en:1b1c670f-->
::: {.slide title="特征空间评估：FID 与 KID（代码）" layout="tight"}

<!--en:f0159241-2-->
[定量质量指标]{.kicker}

<!--en:787c5433-->
::: {.slide title="保真度与覆盖度：k-NN 精确率与召回率" layout="tight"}

<!--en:20d5e8e3-->
[k-NN 支集估计]{.kicker}

<!--en:bd718e29-->
FID 或 KID 等单一距离会混淆**样本保真度差**（不逼真伪影）与**模式覆盖度差**（模式遗漏）。Kynkäänniemi 等（2019）在特征空间中利用 $K$-近邻球（$K = 3$）将二者分离：

<!--en:0b363998-->
- 以每个真实特征 $\phi(x_i)$ 为球心作触及其第 $K$ 近真实邻居的欧氏球 $B(\phi(x_i), r_i)$，并在生成特征中同理定义 $B(\phi(x'_j), r'_j)$：
  $$\mathrm{precision} = \frac{1}{n_q}\sum_{j=1}^{n_q}\mathbb{1}\!\left[\phi(x'_j) \in \bigcup_i B\big(\phi(x_i), r_i\big)\right]$$
  $$\mathrm{recall} = \frac{1}{n_p}\sum_{i=1}^{n_p}\mathbb{1}\!\left[\phi(x_i) \in \bigcup_j B\big(\phi(x'_j), r'_j\big)\right]$$

<!--en:9b53153e-->
- 当生成器坍缩到单一输出时，其半径 $r'_j \to 0$，导致 **$\mathrm{recall} \to 0$**。

<!--en:b718d984-->
::: {.slide title="保真度与覆盖度：k-NN 精确率与召回率（代码）" layout="tight"}

<!--en:20d5e8e3-2-->
[k-NN 支集估计]{.kicker}

<!--en:e5215078-->
::: {.slide title="对照真实下限基准为各次运行打分" layout="tall-output"}

<!--en:8ac029fe-->
[评估 4,059 张像素图]{.kicker}

<!--en:5bed6823-->
使用自训三块 CIFAR-10 分类器 `FeatureCNN` 的 128 维特征（$64 \times 64$ 像素图经平均汇聚降至 $32 \times 32$），我们在两组独立潜在抽样上将 $n = 4{,}059$ 个生成样本与 $4{,}059$ 张留出像素图对比：

<!--en:03af1577-->
- **1. 真实对真实下限**：两组互不相交的真实集得分为 $\mathrm{FD} \approx 0.18$（有限样本协方差偏差）、$\widehat{\mathrm{MMD}}^2 \approx 0.000$，精确率/召回率 $0.95$。

<!--en:b563e641-->
::: {.slide title="对照真实下限基准为各次运行打分（续）"}

<!--en:8ac029fe-2-->
[评估 4,059 张像素图]{.kicker}

<!--en:335de6ba-->
- **2. 坍缩对比带惩罚组**：无惩罚 `NS` 得分为 $\mathrm{FD} \approx 64\text{--}72$ 且 $\mathrm{recall} = 0.00$；加入 $R_1 + R_2$ 将 FD 降低十倍（$\sim 3.5\text{--}5.5$），并将精确率恢复至 $\sim 0.35\text{--}0.4$、召回率恢复至 $\sim 0.4$。

<!--en:2da0588a-->
- **3. 特征网络不变性**：由于 $2 \times 2$ 汇聚输入 $32 \times 32$ `FeatureCNN` 平滑掉了 DCGAN 的高频斑驳，DCGAN 尽管在 $64 \times 64$ 下略显斑驳，仍取得最低 FD（$\sim 2.0$）。

<!--en:db5473ce-->
::: {.slide title="潜空间插值对比像素渐变混合"}

<!--en:76209c44-->
[检验流形平滑性]{.kicker}

<!--en:59b3813b-->
为检验 `RpGAN + R1 + R2` 学到的是平滑图像流形而非死记硬背离散模板，我们在 $64$ 对潜在编码间线性插值 $z_t = (1 - t)z_0 + t z_1$（$t \in [0, 1]$），并将 $G(z_t)$ 与逐像素渐变混合 $(1 - t)G(z_0) + t G(z_1)$ 对比：

<!--en:97326296-->
- **流形上过渡**：中间潜空间步保持生成器的完整 3-NN 特征精确率（$\sim 0.35\text{--}0.38$），形状与色彩平滑过渡、无离散跳变。

<!--en:542afbe6-->
- **离流形混合**：逐像素混合产生重影双曝光，特征精确率减半（$\sim 0.18\text{--}0.21$）。

<!--en:f14e1a83-->
::: {.slide title="评判器过拟合与无泄漏增强"}

<!--en:3573544c-->
[小数据泛化陷阱]{.kicker}

<!--en:d16ea3fa-->
- **小数据集过拟合隐患**：在 $R_1 + R_2$ 下，$36{,}538$ 张像素图上的训练–留出评判器差距极小（$+0.02\text{--}0.05$），但更小数据集需数据增广防止评判器记忆。

<!--en:d5350e55-->
- **为何仅增强真实图像会泄漏**：仅对真实图像施加随机翻转 $T_\rho$ 会训练 $G$ 去拟合 $T_\rho p$（把原本只朝左的像素图也生成朝右副本）。

<!--en:791eb4be-->
- **无泄漏增强（ADA / DiffAugment）**：在 $D$ 内部对真实与生成图像**同时**施加可逆变换 $T_\rho$（$\rho \neq \frac{1}{2}$），使得 $T_\rho q = T_\rho p \implies q = p$。

<!--en:1d3250fe-->
::: {.slide title="概念检验：卷积、指标与翻转增强"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:8bc0297f-->
检验你对卷积 GAN 架构与评估指标的理解：

<!--en:9738d455-->
1. **$\gamma$ 随分辨率的缩放**：假设将 $64 \times 64$ 图像 $x$ 的每个像素复制为 $2 \times 2$ 块上采样至 $128 \times 128$（$Ux$），且 $128 \times 128$ 评判器 $D'(Ux) = D(x)$ 将每个 $2 \times 2$ 块平均还原。$\|\nabla D'(Ux)\|^2$ 与 $\|\nabla D(x)\|^2$ 有何关系？为保持惩罚不变，$\gamma'$ 应如何随分辨率 $r$ 缩放？

<!--en:1fc8339e-->
2. **通过精确率与召回率诊断失效模式**：生成器 A 取得 $(\text{precision}, \text{recall}) = (0.78, 0.01)$，生成器 B 取得 $(\text{precision}, \text{recall}) = (0.12, 0.68)$。两者分别呈现出哪种失效模式？

<!--en:557b98b6-->
**解答**：

<!--en:b2c4dafe-->
1. 由于 $x$ 的每个像素被分摊到 $Ux$ 的 $4$ 个像素上且权重各为 $\frac{1}{4}$，因此 $\|\nabla D'(Ux)\|^2 = 4 \cdot \frac{1}{16}\|\nabla D(x)\|^2$ $= \mathbf{\frac{1}{4}\|\nabla D(x)\|^2}$。分辨率翻倍时欲保持惩罚不变，权重须增至四倍：**$\gamma' = 4\gamma \propto r^2$**。

<!--en:8e071ade-->
2. **生成器 A** 精确率高而召回率近乎为零：陷入了**模式坍缩**（仅从一两个模式输出逼真样本）。**生成器 B** 精确率低而召回率高：广泛覆盖了数据支集，但生成了大量**低保真/噪声离群图像**。

<!--en:ffd482b1-->
::: {.slide title="概念检验：卷积、指标与翻转增强（续）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:1d3a1a7c-->
3. **会泄漏的水平翻转**：假设比例为 $\alpha$ 的真实像素图只朝左而无朝右对应物，其余像素图均左右对称。若仅对真实训练图像以概率 $\frac{1}{2}$ 翻转，最优生成器产出的样本中有多大比例会朝右？

<!--en:23db34b8-->
**解答**：

<!--en:9731ed3c-->
3. 生成器匹配翻转对称化后的分布 $T_{1/2}p$，其中不对称朝左质量 $\alpha$ 的一半被翻转朝右——因此有 **$\alpha / 2$** 比例的生成样本会朝右。

<!--en:4ae564a6-->
::: {.slide title="小结：卷积 GAN 与图像评估"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:c1d616dd-->
- **从 DCGAN 启发式到 R3GAN**：双线性重采样 + $3 \times 3$ 卷积消除转置卷积棋盘伪影；移除 BatchNorm 保持小批量各行独立，以精确计算逐样本 $R_1 + R_2$ 梯度惩罚。

<!--en:98821b57-->
- **EMA 权重平均**：平滑极小极大旋转轨道（$\bar{\theta} \leftarrow \beta\bar{\theta} + (1-\beta)\theta$）；若存在 BatchNorm，需运行 $100$ 次新 `train()` 前向传播以重校准统计缓冲区。

<!--en:abe10f69-->
- **互补特征指标**：以 $+O(1/n)$ 的真实对真实下限校准 **FID**，用 **KID** 进行有限 $n$ 无偏比较，并报告 **$K$-NN 精确率与召回率**以分离保真度与模式覆盖度。
