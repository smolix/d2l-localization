<!--en:25a68c1e-->
# 动力学：微分方程与生成流

<!--en:5b5ca6dc-->
残差网络在每一层都为输入加上一个微小更新，梯度下降一步步推动权重沿下坡移动，而扩散模型则沿着学得的向量场把噪声转化为图像。这三者都在离散化微分方程——规定状态变化快慢的规则。由此立刻引出两个实践问题：采样器最少可以走多少步？以及如何仅凭示例图像就学出速度方向或分数方向？

<!--en:557aa4ba-->
向训练图像逐步加噪从反方向回答了第二个问题。尽管每个带噪粒子都在不可预测地游走，整团粒子云的密度却按确定性规律演化，而逆转这一演化就能把高斯噪声变回数据。前面的章节尚未触及这套工具：反向传播是对固定计算图而非对常微分方程（ODE）解求导，静态概率不追踪移动中的密度，而 $\sqrt{\Delta t}$ 量级的布朗增量打破了普通的链式法则。

<!--en:67dc6f1b-->
本章分三个阶段展开。第一阶段考察确定性常微分方程如何精确及数值地推动单个状态：衰减最快的模态限制了梯度下降以及所有显式龙格–库塔求解器的步长（:numref:`sec_mdl-euler-runge-kutta`），而更笔直的传输路径使少步生成成为可能（:numref:`sec_mdl-rectified-flow`）。沿途，带输入驱动的线性常微分方程导出状态空间模型的递推关系（:numref:`subsec_mdl-ode-driven-linear`、:numref:`sec_ssm`），深度残差网络（:numref:`sec_resnet`）则过渡到神经常微分方程与连续归一化流（:numref:`sec_mdl-neural-odes-cnf`）。第二阶段通过随机微积分修复链式法则（:numref:`sec_mdl-sdes`），并借助福克–普朗克方程追踪粒子云密度，表明时间反演只需要*分数* $\nabla \log p_t$（:numref:`sec_mdl-fokker-planck-probability-flow`）。第三阶段表明，在带噪或插值样本对上做最小二乘回归即可直接学出分数或边缘速度，无需真实的场标签（:numref:`sec_mdl-score-matching-diffusion-flow`、:numref:`sec_mdl-flow-matching-transport`）。

<!--en:518ab661-->
直奔 :numref:`chap_diffusion` 的读者初读时可跳过连续伴随法（:numref:`sec_mdl-adjoint-method`）与最优传输（:numref:`sec_mdl-ot-connection`）。本章大多数实验在闭式向量场上测试采样器，以便干净地分离出离散化误差。我们假定读者已熟悉特征分解（:numref:`sec_mdl-eigendecompositions`）、雅可比矩阵（:numref:`subsec_mdl-jacobian`）与高斯条件分布，不要求测度论基础。

<!--en:5f1d3268-->
## 符号 {.unnumbered}

<!--en:a2267486-->
:numref:`tab_mdl-dyn-notation` 列出了在各节间反复出现的符号。每一节都会重申它所需的符号，并定义仅使用一次的字母。若表中某个字母承担两种含义，其所在行会注明各自适用的位置。

<!--en:78248bb3-->
:动力学一章的符号说明。

<!--en:969fc472-->
| 符号 | 含义 | 首次出现位置 |

<!--en:812595bb-->
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | 状态及其对时间的导数 | :numref:`sec_mdl-odes-solvers` |

<!--en:b5c29849-->
| $\mathbf x_0$ | $t=0$ 时的状态：轨迹的起点；对加噪过程而言为一个数据点 | :numref:`sec_mdl-odes-solvers` |

<!--en:ad7aa4f0-->
| $\mathbf f(\mathbf x,t)$ | 常微分方程的向量场；随机微分方程的漂移项 | :numref:`sec_mdl-odes-solvers`；:numref:`sec_mdl-sdes` |

<!--en:ffce713d-->
| $\Phi_t$; $\Phi_{s\to t}$ | 流映射，$\Phi_t(\mathbf x_0)=\mathbf x(t)$；将时刻 $s$ 的状态映至时刻 $t$ 状态的映射 | :numref:`sec_mdl-odes-solvers` |

<!--en:5ba1410a-->
| $L$ | $\mathbf f$ 的利普希茨常数 | :numref:`sec_mdl-odes-solvers` |

<!--en:eaf73320-->
| $T$ | 终止时间（时间跨度） | :numref:`sec_mdl-odes-solvers` |

<!--en:1d00be30-->
| $\mathbf A$; $\lambda_j=a_j+\mathrm i\,b_j$; $\mathbf V$, $\boldsymbol\Lambda$ | 线性场 $\dot{\mathbf x}=\mathbf A\mathbf x$ 的矩阵；其特征值；特征向量矩阵、特征值对角矩阵 | :numref:`sec_mdl-odes-solvers` |

<!--en:4fe1fce3-->
| $\lambda$ | $\mathbf A$ 或雅可比矩阵的特征值；对反向采样器而言，所注入噪声幅度的倍数 $\lambda g$ | :numref:`sec_mdl-odes-solvers`；:numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:6d5a6d1a-->
| $\mathbf K$ | 旋转方程 $\dot{\mathbf x}=\mathbf K\mathbf x$ 的矩阵 $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ | :numref:`sec_mdl-odes-solvers` |

<!--en:0435ba08-->
| $\mathbf J$ | $\mathbf f$ 的雅可比矩阵 | :numref:`sec_mdl-odes-solvers` |

<!--en:010cff50-->
| $\mathbf x^\star$ | 向量场的不动点，$\mathbf f(\mathbf x^\star)=\mathbf 0$；对梯度流而言为损失的临界点 | :numref:`sec_mdl-odes-solvers` |

<!--en:f0264de4-->
| $\mathbf u(t)$, $\mathbf B$ | 方程 $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ 中的输入及其矩阵 | :numref:`sec_mdl-odes-solvers` |

<!--en:39bf118f-->
| $h$, $t_n=nh$, $\mathbf x_n$ | 步长（在 :numref:`sec_mdl-sdes` 与 :numref:`sec_mdl-fokker-planck-probability-flow` 中写作 $\Delta t$）、时间网格、时刻 $t_n$ 处的状态（精确解或求解器迭代值） | :numref:`sec_mdl-odes-solvers`；:numref:`sec_mdl-euler-runge-kutta` |

<!--en:1ec22aa7-->
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | 输入在步长 $h$ 内保持恒定时的精确单步更新，$\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | :numref:`sec_mdl-odes-solvers` |

<!--en:13ffa0e2-->
| $R(z)$, $z=h\lambda$ | 求解器的稳定性函数 | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:faee3d21-->
| $\varepsilon_n$ | 全局误差 $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:abda2338-->
| $\mathcal L$, $\eta$, $\mathbf H$ | 损失、学习率、海森矩阵 | :numref:`sec_mdl-odes-solvers`；:numref:`sec_mdl-euler-runge-kutta` |

<!--en:303f859c-->
| $N$ | 到达终止时间的步数：求解器步数 $n=1,\ldots,N$ 且 $Nh=T$（前两节也用 $n$ 表示该步数）；在 :numref:`sec_mdl-score-matching-diffusion-flow` 中也表示 DDPM 的噪声水平 $t=1,\ldots,N$ | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:cd91af6e-->
| $\boldsymbol\theta$ | 网络参数 | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:80068c08-->
| $\mathbf a(t)$ | 伴随状态 | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:7240586f-->
| $p_t$ | 时刻 $t$ 处状态的概率密度 | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:4bc87d8f-->
| $\boldsymbol\epsilon$ | 在 :numref:`sec_mdl-neural-odes-cnf` 中为迹估计量的随机探针；自 :numref:`sec_mdl-sdes` 起表示标准高斯噪声（如 $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$），:numref:`sec_mdl-flow-matching-transport` 也将其写作噪声端点 $\mathbf x_1$ | :numref:`sec_mdl-neural-odes-cnf`；:numref:`sec_mdl-sdes` |

<!--en:5d65b758-->
| $\mathbf X_t$（一维中为 $X_t$） | 时刻 $t$ 处随机过程的状态（随机变量）；$\mathbf x$ 是其取值 | :numref:`sec_mdl-sdes` |

<!--en:67e1a8a6-->
| $\mathbf W_t$ | 布朗运动 | :numref:`sec_mdl-sdes` |

<!--en:38783c60-->
| $g$, $g(t)$; $\mathbf G$ | 随机微分方程的噪声幅度（扩散系数），常值或时变；噪声矩阵 | :numref:`sec_mdl-sdes` |

<!--en:7745aba9-->
| $\theta$ | OU 过程 $dX=-\theta X\,dt+g\,dW$ 的速率；在 :numref:`sec_mdl-neural-odes-cnf` 的标量例子中为 $\dot x=\theta x$ 的参数 | :numref:`sec_mdl-neural-odes-cnf`；:numref:`sec_mdl-sdes` |

<!--en:b708859e-->
| $\alpha_t$, $\sigma_t$ | 给定 $\mathbf X_0$ 时 $\mathbf X_t$ 的均值因子与标准差；$\sigma_t$ 为噪声水平 | :numref:`sec_mdl-sdes` |

<!--en:9116a1ed-->
| $\phi$ | 状态的光滑函数：伊藤引理中的函数与福克–普朗克方程背后的检验函数（别处表示角度） | :numref:`sec_mdl-sdes` |

<!--en:fcaf06cd-->
| $\psi$ | 向量微积分预备知识中的光滑标量场 | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d47a0041-->
| $\mathbf s_t=\nabla\log p_t$; $\mathbf s_{\boldsymbol\theta}$ | 分数；学得的分数 | :numref:`sec_mdl-fokker-planck-probability-flow`；:numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0d1ec1c3-->
| $\mathbf u_t$; $\mathbf u_{\boldsymbol\theta}$ | 传输 $p_t$ 的速度场（概率流速度），与输入 $\mathbf u(t)$ 无关；学得的速度 | :numref:`sec_mdl-fokker-planck-probability-flow`；:numref:`sec_mdl-flow-matching-transport` |

<!--en:89139d0b-->
| $\mathbf j$ | 概率流密度（probability current） | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:fff21276-->
| $\bar t=T-t$ | 反向时钟 | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:2518d8d3-->
| $w_k$, $r_k(\mathbf x)$, $v_k$ | 混合权重、后验权重、分量方差 | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d7526930-->
| $\beta(t)$; $\beta_t$, $\bar\alpha_t$ | 保方差 SDE 的速率；DDPM 的噪声调度，约等于 $\beta(t)$ 乘以步长（在 :numref:`sec_mdl-sdes` 中写作 $\beta_k$），以及其累积乘积 $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$，即本书的 $\alpha_t^2$ | :numref:`sec_mdl-sdes`；:numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:c6687a99-->
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | DDIM 坐标：缩放后的点 $\mathbf x_t/\sqrt{\bar\alpha_t}$ 及其噪信比 $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0175a508-->
| $w(t)$; $\gamma$ | 损失中噪声水平 $t$ 的权重；引导强度 | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:32b140c1-->
| $\pi$ | 耦合：数据与噪声配对的联合分布，也称配对 | :numref:`sec_mdl-flow-matching-transport` |

<!--en:cc94fe75-->
| $\mathrm i$, $\mathbf I$ | 虚数单位（正体）、单位矩阵 | 全章通用 |

<!--en:109c4cb5-->
动力学：微分方程、随机流与传输<br>**ODE 与求解器 · 神经 ODE · 伊藤 SDE · 福克–普朗克 PDE · 分数匹配 · 流匹配**

<!--en:525812b2-->
::: {.slide title="为何深度学习需要连续时间动力学"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:739b4546-->
- **作为欧拉步的架构与优化器**：残差块 $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}(\mathbf{x}_l)$（$h=1$）与梯度下降 $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla\mathcal{L}$（$h=\eta$）都是常微分方程的前向欧拉步，步长受限于 $\eta < 2/\lambda_{\max}(\mathbf{H})$。

<!--en:d38a9c2d-->
- **逆转噪声的生成采样**：加入布朗扰动（$\sim \sqrt{dt}$）通过福克–普朗克偏微分方程确定性地平滑 $p_t(\mathbf{x})$，该过程可从 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 逆转回 $p_{\text{data}}$。

<!--en:52e627fa-->
::: {.slide title="第 §{num:chap_mdl-dynamics} 章的三阶段数学路线图"}

<!--en:c8dfc67f-->
[本章结构]{.kicker}

<!--en:6cc56c3f-->
- **第一阶段：确定性常微分方程与流（§§{sec_mdl-odes-solvers}–§{num:sec_mdl-neural-odes-cnf}）**：Picard–Lindelöf 唯一性、矩阵指数 $e^{\mathbf{A}t}$、龙格–库塔稳定性 $R(h\lambda)$、连续伴随 ODE 与 Liouville 迹法则 $\frac{d}{dt}\log p_t = -\operatorname{tr}\mathbf{J}$。

<!--en:fd6d1ff6-->
- **第二阶段：随机微积分与密度流（§§{sec_mdl-sdes}–§{num:sec_mdl-fokker-planck-probability-flow}）**：二次变差 $(dW)^2 = dt$、伊藤引理、OU 高斯核、福克–普朗克偏微分方程、Anderson 反向时间 SDE 与概率流 ODE。

<!--en:6aa66c40-->
- **第三阶段：学习生成向量场（§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}）**：Vincent 去噪分数匹配、Tweedie 公式、DDPM/DDIM、条件流匹配与重流（Reflow）。

<!--en:23ef19e0-->
::: {.slide title="贯穿全章的具体基准算例"}

<!--en:05adf916-->
[教学主线]{.kicker}

<!--en:eee4fa07-->
- **线性与刚性 ODE**：平面螺旋汇（$\lambda = -0.5 \pm \mathrm{i}$）与刚性双模态衰减（$\mathrm{diag}(-50, -1)$）用于检验 $e^{\mathbf{A}t}$、RK4 阶数、伴随法与显式步长上限。

<!--en:0f0792e5-->
- **随机与多峰基准**：Ornstein–Uhlenbeck SDE（$dX = -\theta X\,dt + g\,dW$）与双峰高斯混合用于检验精确转移核、分数、反向时间 SDE 与 DDIM 大步长。

<!--en:83aba0c8-->
- **二维传输基准**：双月分布配对 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 用于检验相交线段、CFM 误差下界 $C$ 与重流（Reflow）拉直。

<!--en:3cbdd1b1-->
::: {.slide title="统一的核心方程：粒子、密度与反演"}

<!--en:39418420-->
[核心词典]{.kicker}

<!--en:9e3e68f4-->
- **前向与反向时间 SDE**：$d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ 通过 $d\mathbf{X} = [\mathbf{f} - g^2\nabla\log p_t]\,dt + g\,d\bar{\mathbf{W}}$ 反演。

<!--en:30d78ab6-->
- **确定性概率流 ODE**：$\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\nabla\log p_t(\mathbf{x})$ 共享全部边缘密度 $p_t(\mathbf{x})$。

<!--en:ea5f1305-->
- **关键恒等式**：将 $\tfrac12 g^2\Delta p_t = \nabla\cdot(p_t \cdot \tfrac12 g^2\nabla\log p_t)$ 改写后，拉普拉斯扩散即转化为沿分数场的确定性传输。

<!--en:09587a8c-->
::: {.slide title="第 §{num:chap_mdl-dynamics} 章的前置知识与阅读路径"}

<!--en:123f19cf-->
[学习指南]{.kicker}

<!--en:dcabe51c-->
- **数学前置**：特征分解与谱范数（§{chap_mdl-linear-algebra}）、多元雅可比矩阵、散度与分部积分（§{chap_mdl-calculus}），以及高斯条件期望（§{chap_mdl-probability-statistics}）。无需测度论。

<!--en:f4de0fea-->
- **优化与 SSM 路径（§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}）**：涵盖状态空间模型（Mamba/S4）的精确零阶保持离散化、动量法中的非正规瞬态增长以及梯度下降的数值刚性。

<!--en:07b6eb34-->
- **扩散与流模型速通路径**：阅读 **§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}** 掌握流与龙格–库塔求解器，**§{sec_mdl-sdes}** 掌握伊藤引理与 Ornstein–Uhlenbeck 核，**§{sec_mdl-fokker-planck-probability-flow}** 掌握反向时间 SDE 与概率流 ODE，以及 **§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}** 掌握分数匹配与流匹配。

<!--en:6fc2ec71-->
- **选读深入内容**：若直奔图像生成，初读时可跳过连续伴随法（**§{sec_mdl-neural-odes-cnf}**）与 Wasserstein 最优传输理论（**§{sec_mdl-flow-matching-transport}**）。
