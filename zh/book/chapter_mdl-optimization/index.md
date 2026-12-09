<!--en:16ebb42e-->
# 优化

<!--en:38ad263e-->
本书中的每一个神经网络都由同一个基本循环训练而成：计算损失的梯度，沿相反方向迈出一步，然后重复。在 :numref:`chap_optimization` 中，我们通过实验观察了动量、自适应步长和学习率调度在真实网络上对该循环的作用，但留下了三个悬而未决的问题。为什么学习率存在硬性上限？为什么安全低于该上限的步长仍然可能进展极其缓慢？又为什么梯度噪声会让训练过程难以稳定下来？

<!--en:8b34c7c6-->
优化理论将这三个问题一一与目标函数的几何结构联系起来。最陡峭的曲率决定了最大的安全步长；最陡峭曲率与最平缓曲率之比决定了迭代次数；凸性决定了驻点是否为全局最优。贯穿本章，我们将反复回到窄碗函数 $\tfrac12(x_1^2 + 1000\,x_2^2)$——它在一个方向上比另一个方向陡峭一千倍：沿着陡壁保持安全的步长，在平缓谷底几乎纹丝不动。:numref:`chap_optimization` 侧重于实践与测量，而本章则提供自洽的证明和背后的几何直觉。

<!--en:209bc91b-->
本章分三部分展开。在精确梯度设定下，:numref:`sec_mdl-gradient-based-optimization` 证明了步长上限与迭代次数，并展示了动量如何将曲率比替换为它的平方根；:numref:`sec_mdl-convexity` 确立了驻点何时是全局最小值；介于两者之间，:numref:`sec_mdl-curvature-methods` 介绍主动建模曲率的牛顿法、拟牛顿法和信赖域方法。转向含噪梯度后，:numref:`sec_mdl-stochastic-gradient-methods` 说明了为什么固定步长 SGD 会停滞在与步长成正比的噪声下限处，:numref:`sec_mdl-adaptive-stochastic-methods` 则将逐坐标缩放和 AdamW 与重球动量对比检验。最后，:numref:`sec_mdl-constrained-optimization-duality` 和 :numref:`sec_mdl-lagrangian-duality` 围绕范数预算（:numref:`sec_weight_decay`）建立 KKT 条件、投影、近端步和对偶理论，:numref:`sec_mdl-numerical-stability-conditioning` 则分析浮点精度、抵消误差和条件数（:numref:`sec_numerics`）。

<!--en:a64aa2fc-->
本章假定读者熟悉梯度与 Hessian 矩阵（:numref:`sec_mdl-multivariable_calculus`）以及特征分解（:numref:`sec_mdl-eigendecompositions`）。由于深度网络的损失既非全局光滑也非凸函数，本章定理充当局部模型，各节均会明确指出其适用边界；内点法与算子分裂法在 :numref:`sec_mdl-optimization-further-reading` 中概述。

<!--en:5f1d3268-->
## 符号说明 {.unnumbered}

<!--en:b82469ac-->
贯穿本章，我们遵循 :numref:`tab_mdl-opt-notation` 中汇总的符号说明。各节会重申其最常用的符号，而仅在单节出现的符号会在首次使用时引入。

<!--en:a81b9720-->
: 优化章的符号说明。五角星 $\star$ 标记最优点或最优值，星号 $*$ 标记凸共轭。矩阵用粗体表示。

<!--en:204b3fa2-->
| 符号 | 含义 |

<!--en:49e186c6-->
| $f$, $\ell(\mathbf{w})$ | 目标函数；作为权重函数的训练损失 |

<!--en:df138c29-->
| $\mathbf{x}^\star$, $f^\star$ | 最小值点与最小值 |

<!--en:24179639-->
| $\nabla f$, $\nabla^2 f$, $\mathbf{g}_k$ | 梯度、Hessian 矩阵；第 $k$ 步使用的梯度（或随机梯度） |

<!--en:c5aa368b-->
| $L$, $\mu$ | 光滑常数与强凸常数，$\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ |

<!--en:95d715eb-->
| $\kappa = L/\mu$; $\kappa(\mathbf{A})$ | 问题的条件数；矩阵的条件数 $\sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$ |

<!--en:ed4d4734-->
| $\lambda_i$, $\lambda_{\max}(\mathbf{A})$ | Hessian 矩阵或二次型矩阵 $\mathbf{A}$ 的特征值 |

<!--en:e8b62e6e-->
| $\eta$, $\beta$ | 步长（学习率）；动量系数 |

<!--en:fea0fdff-->
| $k$, $t$ | 迭代索引；自适应方法中的优化器步数 |

<!--en:87b65958-->
| $\epsilon$ | 目标精度；在 Adam 中用于保证除法有限的常数 |

<!--en:d63c6b79-->
| $n$, $d$, $\mathcal{B}$, $b$ | 样本数；变量维数；小批量及其大小 |

<!--en:5aaef151-->
| $\boldsymbol{\Sigma}$ | 单样本梯度的协方差矩阵 |

<!--en:78ad6c38-->
| $\mathbf{m}_t$, $\mathbf{v}_t$; $\beta_1$, $\beta_2$ | Adam 的一阶与二阶矩估计；其衰减率 |

<!--en:d73d4dd2-->
| $\mathbf{P}$ | 预条件子：更新步为 $-\eta\,\mathbf{P}^{-1}\mathbf{g}$ |

<!--en:4f3048e3-->
| $g_i$, $h_j$ | 不等式约束 $g_i(\mathbf{x}) \le 0$；等式约束 $h_j(\mathbf{x}) = 0$ |

<!--en:ca9eefa8-->
| $\lambda$, $\nu$ | 不等式与等式约束的乘子；$\lambda$ 也作为权重衰减项 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 的系数 |

<!--en:ff8754d1-->
| $\mathcal{L}$, $q$ | 拉格朗日函数；对偶函数 |

<!--en:4cce05c1-->
| $p^\star$, $d^\star$ | 原始问题与对偶问题的最优值 |

<!--en:0578cae4-->
| $f^*$ | $f$ 的凸共轭 |

<!--en:a986ab6b-->
| $\Pi_C$, $\mathrm{prox}_\psi$ | 到集合 $C$ 的欧几里得投影；$\psi$ 的近端算子 |

<!--en:d6b729a4-->
| $u$, $\varepsilon_{\mathrm{mach}}$ | 浮点格式的单位舍入误差与机器精度，$u = \varepsilon_{\mathrm{mach}}/2$ |

<!--en:4901a14e-->
深度学习数学基础：优化<br>**光滑性 · 条件数 · 动量 · 曲率 · 凸性 · 随机噪声 · 预条件 · 对偶 · 数值稳定性**

<!--en:6c116032-->
::: {.slide title="每个训练循环留下的三个问题"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:5e9d67b7-->
- **为什么存在硬性步长上限？** 沿最陡方向迈出超过 $2/L$ 的一步会越过谷壁，使损失反而上升。

<!--en:127c121a-->
- **为什么安全步长仍然爬行？** 当曲率相差 $\kappa = L/\mu$ 倍时，陡壁锁死了 $\eta$，而平缓方向几乎停滞。

<!--en:35f258cb-->
- **为什么小批量噪声会停在 $f^\star$ 之上？** 固定步长 SGD 会落入一个稳态噪声球，其损失 $\propto \eta\sigma^2/b$。

<!--en:ee854171-->
::: {.slide title="贯穿全章的基准：病态窄谷"}

<!--en:311edefe-->
[主线示例]{.kicker}

<!--en:1bc16447-->
以 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$（$\mu = 1, L = 1000, \kappa = 1000$）检验每一条定理：

<!--en:278d6061-->
- **一阶缩放规律**：固定步长 GD 需要 $6{,}908$ 步（$O(\kappa)$），而重球动量与 Nesterov 动量仅需 $315$–$508$ 步（$O(\sqrt{\kappa})$）。

<!--en:c7a78c17-->
- **预条件与旋转**：精确牛顿法 $1$ 步完成。与坐标轴对齐时，Adam 在 $22$–$48$ 步内达到 $f < 10^{-8}$（GD 需 $6{,}160$ 步），但旋转 $45^\circ$ 后对角缩放即失效。

<!--en:09955639-->
- **随机噪声下限**：固定步长 SGD（$\eta = 10^{-3}, \sigma^2 = 1$）停滞在损失 $7.5 \times 10^{-4}$ 处。

<!--en:df538ea7-->
::: {.slide title="第 §{num:chap_mdl-optimization} 章结构：三大核心部分"}

<!--en:99e0030a-->
[本章路线图]{.kicker}

<!--en:e26d048f-->
- **第一部分：精确梯度与几何**（§§{sec_mdl-gradient-based-optimization}–§{num:sec_mdl-convexity}）：$L$-光滑下降引理、$\kappa$ 对 $\sqrt{\kappa}$ 的动量规律、牛顿法/BFGS/信赖域方法，以及凸性保证。

<!--en:f19071c4-->
- **第二部分：随机与自适应方法**（§§{sec_mdl-stochastic-gradient-methods}–§{num:sec_mdl-adaptive-stochastic-methods}）：$1/b$ 方差规律、稳态噪声下限、Robbins–Monro 调度、AdamW 以及矩阵预条件（K-FAC、Muon）。

<!--en:d86b44fa-->
- **第三部分：约束、对偶与数值分析**（§§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}）：KKT 条件、投影、近端 ISTA、Fenchel 对偶以及浮点条件数。

<!--en:8a49cc84-->
::: {.slide title="核心数学量与符号"}

<!--en:edb10563-->
[符号参考]{.kicker}

<!--en:77ffc341-->
- **曲率与条件数**：
  - $L$, $\mu$：光滑上限与强凸下限，$\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$。
  - $\kappa = L/\mu$：问题条件数；对矩阵 $\mathbf{A}$，$\kappa(\mathbf{A}) = \sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$。
  - $\mathbf{P}$：预条件矩阵，将更新步缩放为 $-\eta \mathbf{P}^{-1}\mathbf{g}_k$。

<!--en:931f118c-->
- **随机与自适应状态**：
  - $\boldsymbol{\Sigma}$, $b$：单样本梯度协方差与小批量大小（噪声功率 $\operatorname{tr}\boldsymbol{\Sigma}/b$）。
  - $\mathbf{m}_t, \mathbf{v}_t$：衰减因子为 $\beta_1, \beta_2$ 的一阶与二阶矩滑动平均。

<!--en:982b93c9-->
- **约束、对偶与算子**：
  - $g_i(\mathbf{x}) \le 0$, $h_j(\mathbf{x}) = 0$：乘子为 $\lambda_i \ge 0$ 与 $\nu_j$ 的不等式与等式约束。
  - $\mathcal{L}$, $q$, $p^\star$, $d^\star$：拉格朗日函数、对偶函数、原始最优值与对偶最优值（$d^\star \le p^\star$）。
  - $f^*$, $\Pi_C$, $\mathrm{prox}_\psi$：凸共轭、到 $C$ 的欧几里得投影以及近端算子。

<!--en:bbf53d98-->
- **浮点精度**：
  - $\varepsilon_{\mathrm{mach}} = 2^{-p}$, $u = 2^{-p-1}$：$p$ 位尾数对应的机器精度与单位舍入误差。

<!--en:15d021a2-->
::: {.slide title="本章阅读指南"}

<!--en:123f19cf-->
[学习指南]{.kicker}

<!--en:b0bf7ff5-->
- **核心基础**（§{sec_mdl-gradient-based-optimization} 与 §{sec_mdl-convexity}）：由此入手，掌握 $2/L$ 步长上限、$\sqrt{\kappa}$ 动量加速、切线下界、Jensen 不等式与全局收敛速率。

<!--en:cd160025-->
- **深度学习主力方法**（§{sec_mdl-stochastic-gradient-methods} 与 §{sec_mdl-adaptive-stochastic-methods}）：接着学习 SGD 噪声下限、余弦/WSD 调度、Adam 尺度不变性、解耦 AdamW 与 Muon。

<!--en:a87c8e25-->
- **按需深入**（§{sec_mdl-curvature-methods}、§§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}）：查阅 L-BFGS/信赖域、KKT/投影/ISTA、Fenchel 对偶以及 `bf16` 数值稳定性。
