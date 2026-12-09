<!--en:5a3beed9-->
# 向上缩放

<!--en:408dded7-->
神经网络在小规模上研发，在大规模上部署。由于数十亿参数的预训练运行承受不起学习率网格搜索，实践者会在同一架构家族的小**代理模型**上调好超参数，再迁移至目标规模。

<!--en:4a3d2cb3-->
在深度学习框架默认采用的**标准参数化**（SP）下，每层权重按方差 $1/\text{fan-in}$ 初始化且所有层共用单一全局学习率 $\eta$，此时最优学习率*无法跨模型宽度迁移*。随着层宽度 $n$ 增大，由于矩阵向量积 $\Delta\mathbf{W}\,\mathbf{h}$ 中的 $n$ 项与输入激活 $\mathbf{h}$ 符号对齐，单步 Adam 更新会将隐藏层预激活改变 $O(\eta n)$。因此，最优学习率会随着模型加宽而不断向下漂移。

<!--en:c36434dd-->
**最大更新参数化**（$\mu\text{P}$，:citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`）依据每层的扇入与扇出增长缩放其学习率与输出乘子，从而消除这种漂移，确保当宽度 $n \to \infty$ 时每个隐藏层都经历 $\Theta(1)$ 量级的特征更新。本节跨越 $64\times$ 宽度的 MLP（$n = 128$ 至 $8{,}192$）测量 SP 下的学习率漂移，推导第一步缩放律，实现 $\mu\text{P}$ 并用单步**坐标校验** :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024` 加以验证，展示跨宽度的零样本学习率迁移，并将规则推广至 Transformer、谱范数优化器与深度缩放。

<!--en:bcccc463-->
## 标准参数化下的学习率与宽度

<!--en:af4af4fc-->
### 宽度家族与学习率漂移

<!--en:7589d0a5-->
考虑 Fashion-MNIST 上的三隐藏层 ReLU MLP，其隐藏宽度 $n$ 跨越 $\{128, 512, 2048, 8192\}$（参数量从 $1.35 \times 10^5$ 至 $1.41 \times 10^8$）。注意每个权重矩阵如何随 $n$ 缩放：

<!--en:1835b8eb-->
* **输入层（`fc_in`，$784 \to n$）**：扇入固定（$784$），扇出随 $n$ 增长。

<!--en:f8c39e60-->
* **隐藏层（`fc_h1`、`fc_h2`，$n \to n$）**：扇入与扇出均随 $n$ 增长。

<!--en:3875366a-->
* **输出读出层（`fc_out`，$n \to 10$）**：扇入随 $n$ 增长，扇出固定（$10$）。

<!--en:c63cee1e-->
在标准参数化（SP）下，每个权重矩阵均采自 $\mathcal{N}(0, 1/\text{fan-in})$，偏置初始化为零，所有参数共用单一 Adam 学习率 $\eta$。先将 $60{,}000$ 张 Fashion-MNIST 训练图像展平并规范化加载到加速器上：

<!--en:7e2c9b92-->
接着定义各层为 $784 \to n \to n \to n \to 10$、按标准差 $\text{fan-in}^{-1/2}$ 初始化、全部参数共用单一 Adam 学习率的 `MLP(width)`：

<!--en:f6247999-->
为测量最优学习率如何随宽度 $n$ 变化，`train_mlp` 用 Adam（$b = 512$）训练 `arch(width)` 共 $400$ 步，返回最后 $50$ 步的平均损失（发散运行封顶于 $2.5$）：

<!--en:e97b1233-->
辅助函数 `sweep`、`print_optimum` 与 `plot_sweep` 跨宽度、学习率与种子网格评估 `train_mlp`，拟合最优学习率 $\eta^\star(n)$ 对 $n$ 的双对数斜率，并绘制跨种子平均的损失曲线：

<!--en:cf023828-->
现在跨宽度 $n \in \{128, 512, 2048, 8192\}$ 与 $10$ 个对数间隔学习率 $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$、两个共享种子在 `MLP` 上执行 `sweep`：

<!--en:5b165635-->
在标准参数化下，随着宽度增长，U 形损失曲线持续向左平移：最优学习率下降 $16$–$32\times$（从宽度 $128$ 时的 $\sim 3.9 \times 10^{-3}$ 降至宽度 $8{,}192$ 时的 $\sim 1$–$2 \times 10^{-4}$，双对数斜率为 $-0.7$ 至 $-0.8$）。将宽度 $128$ 的最优学习率直接用到宽度 $8{,}192$ 的模型上，会将其推上曲线右侧的不稳定陡壁，彻底抵消参数量扩大 $1{,}000\times$ 带来的全部收益。

<!--en:73940d49-->
### 第一步 Adam 更新上的最优学习率漂移

<!--en:97b482bf-->
为了看清 $\eta^\star$ 为何必须随宽度 $n$ 下降，考虑将激活向量 $\mathbf{h} \in \mathbb{R}^n$ 映射为 $\mathbf{z} = \mathbf{W}\mathbf{h}$ 的方形隐藏权重矩阵 $\mathbf{W} \in \mathbb{R}^{n \times n}$。由于初始化时 $W_{ij} \sim \mathcal{N}(0, 1/n)$ 与 $\mathbf{h}$ 独立，每个坐标 $z_i$ 的方差为与 $n$ 无关的 $\Theta(1)$。

<!--en:f9c50bae-->
对于反向传播输出梯度为 $\boldsymbol{\delta} = \partial \ell / \partial \mathbf{z}$ 的单个样本，权重梯度为外积 $\mathbf{G} = \boldsymbol{\delta}\mathbf{h}^\top$。在第 $1$ 步，Adam 偏差校正后的更新为 $\Delta\mathbf{W} = -\eta\,\operatorname{sign}(\mathbf{G}) = -\eta\,\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$。作用在同一激活向量 $\mathbf{h}$ 上，预激活 $z_i$ 的偏移为

<!--en:9c11ca1e-->
其中 $\overline{|h|} = \frac{1}{n}\sum_{j=1}^n |h_j| = \Theta(1)$。由于 $\Delta W_{ij}$ 与 $h_j$ 相关，求和中的全部 $n$ 项符号相同并相干叠加（$O(n)$），而非像初始化随机符号项那样相互抵消（$O(\sqrt{n})$）。要使特征更新 $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ 不随宽度 $n$ 变化，扇入为 $n$ 的隐藏矩阵的学习率必须按 **$\eta \propto 1/n$** 缩放（双对数斜率 $-1$；完整 MLP 上测得的 $-0.7$ 至 $-0.8$ 斜率反映了 $n \times n$ 隐藏矩阵与固定扇入输入层及偏置之间的折中）。

<!--en:4f96f93f-->
## 最大更新参数化（$\mu\text{P}$）

<!--en:566a00a4-->
### $\mu\text{P}$ 缩放规则

<!--en:3045c227-->
**最大更新参数化**（$\mu\text{P}$，:citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`）不再强迫扇入缩放不同的各层共用单一全局学习率，而是通过**宽度乘子** $m = n / n_{\text{base}}$ 相对参考**基准宽度** $n_{\text{base}}$ 缩放每一层（:numref:`tab_mup-rules`）：

<!--en:eeb982ac-->
1. **输入权重与一维偏置/规范化（固定扇入）**：保持初始方差 $1/\text{fan-in}$ 与学习率 $\eta$ 不变。

<!--en:e7f61de5-->
2. **隐藏矩阵（扇入与扇出均 $\propto n$）**：保持初始方差 $1/\text{fan-in} = 1/n$，将 Adam 学习率缩放为 **$\eta / m$**，使 $(\eta / m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ 在任意宽度下成立。

<!--en:7ed835f9-->
3. **输出读出矩阵（扇入 $\propto n$、扇出固定）**：由于 $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ 与 $\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$ 都将 $n$ 个相关项累加进输出 logit，$\mathbf{W}_{\text{out}}$ 的元素幅值必须为 $O(1/n)$ 而非 $O(1/\sqrt{n})$。将未缩放的权重初始化方差固定在 $1/n_{\text{base}}$、在前向传播中将输出 logit 乘以 **$1/m$**，并保持 Adam 学习率为 $\eta$，可确保有效输出权重及其更新均按 $O(1/n)$ 缩放，在任意宽度下给出 $\Theta(1)$ 的 logit 更新。

<!--en:d90f09c6-->
: 相对基准宽度 $n_{\textrm{base}}$（宽度乘子 $m = n/n_{\textrm{base}}$）的 Adam 最大更新参数化（$\mu\text{P}$）规则。

<!--en:6387d4da-->
| 参数组 | 初始方差 | Adam 学习率 | 前向乘子 |

<!--en:7b26e829-->
| 输入权重与全部偏置 | $1/\textrm{fan-in}$（偏置为 $0$） | $\eta$ | $1$ |

<!--en:61e6392f-->
| 隐藏矩阵（$n \times n$） | $1/\textrm{fan-in} = 1/n$ | $\eta / m$ | $1$ |

<!--en:eb55f245-->
| 输出读出（$n \times d_{\text{out}}$） | $1/n_{\textrm{base}}$ | $\eta$ | $1/m$ |

<!--en:47f4466b-->
（*设 `base_width=8192` 使 `MuMLP` 在最大宽度 $n = 8{,}192$ 处与 `MLP` 完全一致，便于与上文的 SP 扫描直接对照；生产环境中则将 `base_width` 设为小代理宽度，以 $m > 1$ 放大至目标模型。*）

<!--en:f9ef91fe-->
### 坐标校验与学习率迁移

<!--en:a1745e33-->
为在启动扫描前验证 $\mu\text{P}$ 实现，**坐标校验** :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024` 跨宽度 $n \in \{128, 256, \ldots, 8192\}$ 执行单步 Adam 更新，并通过 `activations` 与 `coord_check` 测量每层的平均绝对激活 $\overline{|h_\ell|}$：

<!--en:e4399e60-->
在宽度 $128$ 的最优学习率 `lr_128` 下，跨七个宽度 $n \in \{128, 256, \ldots, 8192\}$ 对标准参数化 `MLP` 运行 `coord_check`，暴露出随宽度剧烈膨胀的激活爆炸：

<!--en:f73ce608-->
在基准宽度学习率 `lr_base` 下对 `MuMLP` 运行完全相同的单步 `coord_check`，证实 $\mu\text{P}$ 使全部三个隐藏层与输出 logit 跨宽度保持不变：

<!--en:c4ffb6a5-->
在 SP（`MLP`）下，第 $2$ 层、第 $3$ 层与输出 logit 在最宽处逼近 $O(n)$、$O(n^2)$ 与 $O(n^3)$ 增长（仅走一步，logit 从宽度 $128$ 到宽度 $8{,}192$ 就暴涨约 $1{,}000\times$）。在 $\mu\text{P}$（`MuMLP`）下，每一层的激活与 logit 尺度在全部七个宽度上保持平直。

<!--en:331675f0-->
在 $\mu\text{P}$ 下重复 $400$ 步学习率扫描，证实最优学习率在整整 $64\times$ 宽度跨度上对齐：

<!--en:31e73122-->
最后，我们在 SP 与 $\mu\text{P}$ 下分别比较宽度 $8{,}192$ 处的训练损失：直接迁移在窄宽度 $128$ 代理上调出的学习率，对比在宽度 $8{,}192$ 处直接重调：

<!--en:27fd3c74-->
在 $\mu\text{P}$ 下，$\eta^\star(n)$ 的双对数斜率从 SP 下的 $-0.7$ 或更陡坍缩至近零（跨 $64\times$ 宽度跨度最优点至多移动一格）：将在宽度 $128$ 上调好的学习率直接迁移至宽度 $8{,}192$ 仅损失 $\le 0.003$ 奈特（远低于种子噪声），而 SP 下损失高达 $0.10\text{--}0.15$ 奈特。

<!--en:e827a369-->
## 推广至 Transformer 与谱优化器

<!--en:69e119cb-->
### 面向 Transformer 的 $\mu\text{P}$ 规则

<!--en:268db817-->
将 $\mu\text{P}$ 应用于模型维度为 $d$、宽度乘子为 $m = d / d_{\text{base}}$ 的 Transformer（如 `TinyLM`，:numref:`subsec_tinylm`）遵循完全相同的扇入/扇出分类，只需为注意力 logit 多加一条规则（:numref:`tab_mup-transformer`）：由于学得的查询与键向量在训练中逐渐对齐，它们在头维度 $d_k \propto d$ 上的点积 $\mathbf{q}^\top\mathbf{k}$ 按 $O(d_k)$ 增长，因此需要将注意力缩放为 $1/d_k$（相对标准的 $1/\sqrt{d_k}$ 缩放多乘一个 $1/\sqrt{m}$ 因子 :cite:`Yang.Hu.Babuschkin.ea.2022`）。

<!--en:dce81039-->
: Adam 下 Transformer 的最大更新参数化（$\mu\text{P}$）规则（$m = d/d_{\textrm{base}}$）。

<!--en:5544c29e-->
| 组件 | 缩放原因 | $\mu\text{P}$ 规则 |

<!--en:b2ca103d-->
| 嵌入、一维偏置、LayerNorm 缩放/平移 | 固定扇入（查表或按元素） | 学习率 $\eta$ |

<!--en:b7eead8a-->
| 内部块矩阵（`qkv`、`proj`、`mlp1`、`mlp2`） | 扇入与扇出均 $\propto d$ | 学习率 $\eta/m$，初始方差 $1/\text{fan-in}$ |

<!--en:bacec1e1-->
| 输出读出 `head` | 扇入 $\propto d$，固定词表大小 $V$ | 初始方差 $1/d_{\text{base}}$，logit $\times 1/m$，学习率 $\eta$ |

<!--en:9233479a-->
| 注意力点积分数 | 对齐 $d_k$ 维向量的内积 | 按 $1/d_k$ 缩放分数（额外因子 $1/\sqrt{m}$） |

<!--en:0594f77c-->
| 深度 $L$ 同时增长时的残差分支 | $L$ 个分支输出在残差流中相加 | 每个分支乘以 $L_{\text{base}}/L$（:numref:`subsec_scaling-depth`） |

<!--en:4f055d08-->
### 谱缩放条件与 Muon

<!--en:b6a05429-->
正如 :citet:`Yang.Simon.Bernstein.2023` 所展示，全部 $\mu\text{P}$ 规则可统一到一条算子范数原则之下：对于将 $\|\mathbf{h}\|_2 = \Theta(\sqrt{d_{\text{in}}})$ 的 $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ 映射到 $\|\mathbf{z}\|_2 = \Theta(\sqrt{d_{\text{out}}})$ 的 $\mathbf{z} \in \mathbb{R}^{d_{\text{out}}}$ 的层，保持按元素激活与更新均为 $\Theta(1)$ 要求权重矩阵 $\mathbf{W}$ 与其更新 $\Delta\mathbf{W}$ 的谱范数均满足

<!--en:fa248568-->
对 $n \times n$ 方形隐藏矩阵，:eqref:`eq_spectral_condition` 要求 $\|\Delta\mathbf{W}\|_2 = \Theta(1)$。在 Adam 下，秩 $1$ 符号更新满足 $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n)$，因此需 $\eta \propto 1/n$。在 Muon（:numref:`sec_muon`）下，正交化更新 $\mathrm{NS}_5(\cdot)$ 天生具有单位谱范数；若乘以 $\sqrt{d_{\text{out}}/d_{\text{in}}}$ :cite:`Bernstein.2025`，其学习率无需任何 $1/m$ 校正即可跨宽度直接迁移（而 :numref:`sec_muon` 中匹配 AdamW 的因子 $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$ 具有谱范数 $\Theta(\eta\sqrt{n})$，因此按 $\eta \propto 1/\sqrt{n}$ 缩放；见练习 :exref:`ex_scaling-spectral`）。

<!--en:868a1b58-->
### 深度、权重衰减与有限尺寸

<!--en:9e0d2250-->
迄今我们只改变了宽度。真正的规模扩展还会增加层数，而且在 AdamW 下权重衰减必须随学习率的调整而联动。这两者都需要各自的规则。

<!--en:dba6e1cd-->
先看深度。在含 $L$ 个残差块的网络中，残差流是 $L$ 个分支输出之和。若每个分支贡献 $\Theta(1)$，其和随 $L$ 增长，单步优化器更新的效应也随之增长，因为每个块都在推动输出。对策与 logit 乘子同形：将每个残差分支乘以 $(L_{\text{base}}/L)^{\alpha}$。学界提出了两个指数：取 $\alpha = 1/2$ 时，分支输出像独立随机项那样叠加——初始化时确实如此 :cite:`Bordelon.Noci.Li.ea.2024,Yang.Yu.Zhu.ea.2024`；取 $\alpha = 1$ 时，它们像对齐项那样叠加——训练使其相关后正是如此，这与导出读出层取 $1/n$ 而非 $1/\sqrt{n}$ 的论证如出一辙。:citet:`Dey.Zhang.Noci.ea.2025` 发现，在 Transformer 中唯有 $\alpha = 1$ 能在 $L$ 增长时让每个块持续学习特征，并使学习率像跨宽度一样跨深度迁移。

<!--en:b1564ca7-->
再看权重衰减。在 AdamW 下，衰减时间尺度 $\tau = 1/(\eta\lambda)$ 决定权重逼近平衡范数的速度（:numref:`sec_adam`）。若某条规则把一层的学习率除以 $m$ 却不动 $\lambda$，该层的 $\tau$ 就会扩大 $m$ 倍，导致宽模型承受与小调参模型不同的正则化强度。一种一致的做法是保持 $\tau$ 固定：凡是将 $\eta$ 除以 $m$ 之处，均将 $\lambda$ 乘以 $m$ :cite:`Wang.Aitchison.2025`。

<!--en:05fb4210-->
最后，所有这些规则仅在无穷大尺寸极限下才精确成立。在实际宽度上，最优点仍会轻微漂移；在我们自己的扫描中就移动了一格。因此，迁移过来的学习率最好用作目标规模上窄范围扫描的中心点，而非完全省去扫描。

<!--en:30ac03ff-->
## 小结

<!--en:21fa2891-->
在标准参数化（SP）下，单步 Adam 更新会使扇入为 $n$ 的隐藏层输出偏移 $\Theta(\eta n)$，导致最优学习率 $\eta^\star(n)$ 随网络加宽向下漂移。**最大更新参数化**（$\mu\text{P}$）将隐藏矩阵学习率按 $1/m$（$m = n/n_{\text{base}}$）缩放，将输出层初始化方差固定在 $1/n_{\text{base}}$ 同时把 logit 乘以 $1/m$，并将 Transformer 注意力分数按 $1/d_k$ 缩放，从而实现 $\Theta(1)$ 特征更新与跨宽度的零样本学习率迁移。单步**坐标校验**跨等比递增的宽度验证单次优化器步后各层激活幅值保持平直。将超参数迁移推广至完整规模扩展时，还需随深度将残差分支按 $L_{\text{base}}/L$ 缩放，并在逐层学习率变化时保持 AdamW 衰减时间尺度 $\tau = 1/(\eta\lambda)$ 恒定，从而为目标规模上的窄范围扫描提供渐近锚点。

<!--en:2294243a-->
## 练习

<!--en:eb385a8a-->
1. [code] **用坐标校验诊断出错的 $\mu\text{P}$ 规则**。在 `MuMLP` 中设 `base_width=128`，在 `lr_128` 处用 `coord_check` 逐一测试三个故意植入的缺陷：(a) 漏掉 $1/m$ logit 乘子，(b) 漏掉 $\eta/m$ 隐藏学习率缩放，(c) 将隐藏学习率缩放为 $\eta/m^2$。指出 `coord_check` 能立刻揪出哪些错误，并解释为何过度缩小更新（$\eta/m^2$）需要多步损失扫描才能察觉。
   :exlabel:`ex_scaling-breaking-mup`

<!--en:2edbcc08-->
1. [code] **参考基准宽度的影响**。设 `base_width=128` 跨宽度 $\{128, 512, 2048, 8192\}$ 重跑 $\mu\text{P}$ 扫描，验证 $\eta^\star(n)$ 的双对数斜率仍近乎为零，并辨明哪个常数比值（输入与隐藏学习率之比还是初始 logit 尺度）解释了宽度 $8{,}192$ 处的损失差异。
   :exlabel:`ex_scaling-base`

<!--en:539b6328-->
1. **跨层与跨优化器的谱范数条件**。● 利用 :eqref:`eq_spectral_condition` 验证 :numref:`tab_mup-rules` 中的 $\mu\text{P}$ 规则在秩 $1$ Adam 步下赋予输入、隐藏与输出层谱范数为 $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ 的更新，并推导 Muon（:numref:`sec_muon`）在 `TinyLM` 四个块矩阵上所需的 $\eta$ 宽度缩放。
   :exlabel:`ex_scaling-spectral`

<!--en:8547f990-->
1. [code] **在 `TinyLM` 上实现 $\mu\text{P}$ 与坐标校验**。● 将 :numref:`tab_mup-transformer` 应用于跨 `d_model` $\in \{64, 128, 256, 512, 1024\}$（`num_heads=2`、`base_width=64`）的 `d2l.TinyLM`，在 $\eta = 3 \times 10^{-3}$ 下用单步坐标校验验证所有子层输出与 logit 幅值随宽度保持平直。
   :exlabel:`ex_scaling-tinylm`

<!--en:599e7d9e-->
[讨论](https://d2l.discourse.group/t/36766)

<!--en:0d4ec1de-->
宽度参数化与 μP 缩放<br>**标准参数化漂移 · 相干第一步 Adam · 最大更新参数化（μP）· 坐标校验 · 谱缩放**

<!--en:a9b4c0e7-->
::: {.slide title="为何代理学习率随网络加宽而失效"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:0ec76e5d-->
- **标准参数化（SP）漂移**：在窄代理（$n = 128$，$\eta^\star \approx 3.9 \times 10^{-3}$）上调好 Adam 再迁移至 $64\times$ 宽网络（$n = 8{,}192$），参数量扩大 $1{,}000\times$ 的收益荡然无存（损失 $\approx 0.34$ 对比重调的 $\approx 0.23$），因 $\eta^\star$ 向下漂移了 $16\times$。

<!--en:cb5655ed-->
- **最大更新参数化（$\mu\text{P}$，Yang 等，2022）**：按 $m = n/n_{\text{base}}$ 缩放逐层学习率与读出乘子，实现 $\eta^\star$ 跨宽度零样本迁移。

<!--en:a92db96d-->
::: {.slide title="跨网络宽度的扇入与扇出增长"}

<!--en:66082fdf-->
[层分类学]{.kicker}

<!--en:5fa92e00-->
在跨 $n \in \{128, 512, 2048, 8192\}$ 的三隐藏层 ReLU MLP $784 \to n \to n \to n \to 10$ 中，四个线性层分属三类缩放模式：

<!--en:06963a03-->
- **1. 输入层（`fc_in`，$784 \to n$）**：扇入固定（$784$），仅扇出随 $n$ 增长。

<!--en:c0cdd7e7-->
- **2. 隐藏层（`fc_h1`、`fc_h2`，$n \to n$）**：**扇入与扇出均随 $n$ 增长**。

<!--en:ca2b2b6e-->
- **3. 输出读出层（`fc_out`，$n \to 10$）**：**扇入随 $n$ 增长**，扇出固定（$10$）。

<!--en:9e3df0b0-->
- **标准参数化（SP）**：所有权重矩阵按 $\mathcal{N}(0, 1/\text{fan-in})$ 初始化、偏置为 $0$，全部层共用单一全局 Adam 学习率 $\eta$。

<!--en:98d8af54-->
::: {.slide title="在 SP 下，最优学习率向下漂移 16–32×"}

<!--en:fac34e8c-->
[测量 SP 漂移]{.kicker}

<!--en:efdd57f4-->
- 对宽度 $n \in \{128, 512, 2048, 8192\}$ 在 $10$ 个对数间隔学习率 $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ 上扫描 $400$ 步 Adam（$b = 512$，$2$ 个种子）：
  - 宽度 $n$ 扩大 $64\times$（$128 \to 8{,}192$）时，U 形损失曲线不断左移。
  - 最优学习率下降 **$16\text{--}32\times$**，双对数斜率为 **$-0.7$ 至 $-0.8$**。
  - 在宽度 $8{,}192$ 处，宽度 $128$ 的最优点高挂在曲线右侧不稳定陡壁上。

<!--en:78770f42-->
::: {.slide title="为何初始化为 Θ(1) 而 Adam 第 1 步为 Θ(ηn)"}

<!--en:dee534f1-->
[相干求和对比非相干求和]{.kicker}

<!--en:405a434c-->
- **初始化处（非相干随机符号 $\to \Theta(1)$）**：$W_{ij} \sim \mathcal{N}(0, 1/n)$ 独立于 $h_j = \Theta(1)$，因此 $z_i = \sum_{j=1}^n W_{ij}h_j$ 按平方和叠加，满足 $\operatorname{Var}(z_i) = \Theta(1)$。

<!--en:668c78db-->
- **1 步 Adam 后（对齐符号 $\to \Theta(\eta n)$）**：$\Delta\mathbf{W} = -\eta\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$ 将每一项符号与 $\mathbf{h}$ 对齐：
  $$(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\,\operatorname{sign}(\delta_i)\sum_{j=1}^n |h_j| = -\eta\,\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$$

<!--en:abc1acbb-->
::: {.slide title="扇入定律：单步 Adam 将输出偏移 Θ(ηn)"}

<!--en:f63f6636-->
[定量缩放分解]{.kicker}

<!--en:c9a3266a-->
由于全部 $n$ 项 $|h_j| > 0$ 同号叠加，单步 Adam 更新使隐藏单元预激活相对其初始 $\Theta(1)$ 尺度偏移 $\Theta(\eta n)$：

<!--en:d1d6637e-->
| 隐藏宽度 $n$ | `fc_h1`、`fc_h2`、`fc_out` 的扇入 | $\eta = 2^{-8} \approx 0.0039$ 时的第 1 步特征偏移 $\eta n$ | 固定 $\eta = 0.0039$ 下的区间 |

<!--en:6babbe25-->
| **$n = 128$** | $128$ | 激活尺度的 $0.50\times$ | 稳定特征精炼 |

<!--en:7dde032b-->
| **$n = 512$** | $512$ | 激活尺度的 $2.00\times$ | 偏大步幅 |

<!--en:7433560c-->
| **$n = 2{,}048$** | $2{,}048$ | 激活尺度的 $8.00\times$ | 越冲破坏初始表示 |

<!--en:652c441d-->
| **$n = 8{,}192$** | $8{,}192$ | **激活尺度的 $32.0\times$** | **灾难性层爆炸** |

<!--en:c70c90f7-->
**为何隐藏层学习率必须按 $1/n$ 缩放**：跨宽度保持 $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ 不变，要求每个扇入为 $n$ 的隐藏矩阵的 Adam 学习率按 **$\eta_{\text{hidden}} \propto 1/n$** 缩放（双对数斜率 $-1$）。

<!--en:8fd9dce5-->
::: {.slide title="面向 Adam 的最大更新参数化（μP）规则"}

<!--en:9d201f65-->
[三条逐层规则]{.kicker}

<!--en:07670065-->
- 相对基准宽度 $n_{\text{base}}$（宽度乘子 $m = n / n_{\text{base}}$），$\mu\text{P}$（Yang 等，2022）在 $m \to \infty$ 时保持每层激活与更新为 $\Theta(1)$：
  - **1. 输入权重与一维偏置**：初始方差 $1/\text{fan-in}$，Adam 学习率 $\eta$。
  - **2. 隐藏矩阵（$n \times n$）**：初始方差 $1/n$，缩放后 Adam 学习率 **$\eta / m$**。
  - **3. 输出读出（$n \to d_{\text{out}}$）**：初始方差 **$1/n_{\text{base}}$**，Adam 学习率 $\eta$，前向乘子 **$1/m$**。

<!--en:d8939ca9-->
::: {.slide title="为何输出层必须取平均（1/n）与基准宽度"}

<!--en:4d5ce1ee-->
[输出缩放与参考锚点]{.kicker}

<!--en:536ba6fc-->
- **1. 读出权重更新 $\frac{1}{m}\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$**：累加 $n$ 个符号对齐项；将 logit 除以 $m = n/n_{\text{base}}$ 使学习率 $\eta$ 下的 logit 更新保持 $\Theta(1)$。

<!--en:1dcaade6-->
- **2. 传入特征更新 $\frac{1}{m}\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$**：对齐的 $\Delta\mathbf{h}$ 累加 $n$ 项幅值为 $|\frac{1}{m}W_{\text{out},ij}|$ 的项；将未缩放初始方差定在 $1/n_{\text{base}}$ 使有效权重为 $O(1/n)$，求和维持 $\Theta(1)$。

<!--en:48fe6108-->
- **基准宽度 $n_{\text{base}}$**：在 $n = n_{\text{base}}$（$m = 1$）处，$\mu\text{P}$ 与 SP 完全重合。

<!--en:b975586f-->
::: {.slide title="15 行代码实现 μP"}

<!--en:7387d4d7-->
[继承标准参数化]{.kicker}

<!--en:33500d1b-->
- 设 `base_width=8192`（$n = 8{,}192$ 时 $m = 1$）使 `MuMLP` 在最宽处与 `MLP` 一致，两条扫描在 $n = 8{,}192$ 共享同一锚点：
  - **规则 3（`__init__`）**：将 `fc_out` 权重（初始标准差 $1/\sqrt{n}$）乘以 $\sqrt{m} = \sqrt{n / n_{\text{base}}}$，使方差变为 $\frac{1}{n} \cdot \frac{n}{n_{\text{base}}} = \frac{1}{n_{\text{base}}}$。
  - **规则 3（`forward`）**：将送入 `fc_out` 的特征除以 $m$。
  - **规则 2（`configure_adam`）**：将隐藏矩阵学习率设为 `lr / self.m`。

<!--en:0cab36e2-->
::: {.slide title="单步坐标校验：SP 按 O(n³) 爆炸"}

<!--en:52ccdc68-->
[训练前验证缩放]{.kicker}

<!--en:18cd5ae7-->
- **坐标校验**（Yang 等，2022）跨宽度 $n \in \{128, 256, \ldots, 8192\}$ 在单个小批量上执行 **1 步 Adam**，并绘制每层的平均绝对激活 $\overline{|h_\ell|}$。

<!--en:d06cb3c5-->
- **标准参数化（`MLP`）下**：
  - **第 1 层（`fc_in`，扇入 $784$）**：跨全部宽度平直（$\Theta(1)$）。
  - **第 2 层（`fc_h1`，扇入 $n$）**：随宽度按 **$O(n)$** 线性增长（斜率 $+1$）。
  - **第 3 层（`fc_h2`）**：将第 2 层的输入爆炸与自身 $O(n)$ 更新复合，按 **$O(n^2)$** 增长（斜率 $+2$）。
  - **输出 logit（`fc_out`）**：跨宽度跨度飙升约 $1{,}000\times$，在最宽处逼近 **$O(n^3)$**（斜率 $+3$）。

<!--en:9bd53b1e-->
::: {.slide title="μP 下每层坐标校验均平直"}

<!--en:286aad5d-->
[宽度不变的特征更新]{.kicker}

<!--en:9e229c1a-->
- 跨 $n \in \{128, 256, \ldots, 8192\}$ 对 `MuMLP` 运行完全相同的单步坐标校验，得到**四条完全平直的曲线**（每层、每个宽度均为 $\Theta(1)$）。

<!--en:f71d1e81-->
- **切记诊断不对称性**：
  - 坐标校验中上扬的曲线会立刻**揪出**错误的 $\mu\text{P}$ 实现（例如漏掉 $1/m$ logit 缩放或 $\eta/m$ 隐藏学习率）。
  - 平直曲线排除了*爆炸*更新（$\gg \Theta(1)$），但过度缩小的学习率（如 $\eta/m^2$）在第 1 步后同样显得平直，因为权重几乎未离开初始化。

<!--en:3ebfccd2-->
::: {.slide title="μP 下跨宽度的零样本学习率迁移"}

<!--en:bafccee3-->
[跨 64× 宽度跨度对齐最优点]{.kicker}

<!--en:64f9204f-->
- 在 $\mu\text{P}$ 下跨 $n \in \{128, 512, 2048, 8192\}$ 重复 $400$ 步学习率扫描：
  - U 形曲线如今在整整 $64\times$ 宽度跨度（135K 至 141M 参数）上**垂直对齐**。
  - $\eta^\star(n)$ 的双对数斜率从 SP 下的约 $-0.7$ 坍缩至**近零**（至多约 $0.2$；每个宽度的最优点均停在 $2.4 \times 10^{-4}$ 或其一格之内）。
  - 更宽的网络在完全相同的共享学习率下取得严格更低的训练损失。

<!--en:857d3391-->
::: {.slide title="量化迁移代价：SP 对比 μP"}

<!--en:a5e071c9-->
[代理到目标的迁移成本]{.kicker}

<!--en:0ac8c2e6-->
- 在宽度 $8{,}192$ 处直接沿用小 $1{,}000\times$ 的宽度 $128$ 代理调出的学习率，而非在宽度 $8{,}192$ 处重调，损失会高出多少？
  - **SP 下**：损失 **$0.09\text{--}0.15$ 奈特**（$\approx 0.34$ 对比 $\approx 0.23$），丝毫不优于窄宽度 $128$ 代理本身。
  - **$\mu\text{P}$ 下**：损失 **$\le 0.003$ 奈特**（两者均 $\approx 0.23$），与种子噪声无异。

<!--en:5a39ad1e-->
- 另外注意，在 $\mu\text{P}$ 下较窄的代理网络在 $\eta^\star$ 右侧更早翘起（步长 $\eta/m$ 在 $\eta = \sqrt{n}/n_{\text{base}}$ 处触及初始权重尺度 $1/\sqrt{n}$），因此在窄代理上稳定的学习率在宽目标上必定稳定。

<!--en:73610737-->
::: {.slide title="将 μP 推广至 Transformer：1/d_k 注意力规则"}

<!--en:0ad718a6-->
[Transformer 参数化]{.kicker}

<!--en:b0391a2b-->
- **嵌入与一维规范化/偏置（扇入 $= 1$）**：标准初始化，全额 AdamW 学习率 $\eta$。

<!--en:3d100eed-->
- **内部二维矩阵（`qkv`、`proj`、`mlp`）**：初始方差 $1/\text{fan-in}$，缩放后 AdamW 学习率 **$\eta / m$**（$m = d/d_{\text{base}}$）。

<!--en:ad107758-->
- **读出 `head`（$d \to V$）**：初始方差 $1/d_{\text{base}}$，前向 logit **$\times 1/m$**，学习率 $\eta$。

<!--en:182b8649-->
- **注意力分数（$d_k \propto d$ 上的 $\mathbf{q}^\top\mathbf{k}$）**：按 **$1/d_k$** 而非 $1/\sqrt{d_k}$ 缩放，因对齐更新 $\Delta\mathbf{q}, \Delta\mathbf{k}$ 累加 $d_k$ 个相干乘积（$\Theta(d_k)$）。

<!--en:95cd604b-->
::: {.slide title="谱条件：||ΔW||₂ = Θ(√(d_out/d_in))"}

<!--en:578f5191-->
[算子范数统一]{.kicker}

<!--en:7fa0410b-->
- **普适谱条件（Yang、Simon 与 Bernstein，2023）**：保持激活 $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ 与 $\mathbf{z} = \mathbf{W}\mathbf{h} \in \mathbb{R}^{d_{\text{out}}}$ 按元素为 $\Theta(1)$ 要求：
  $$\|\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right), \quad \|\Delta\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right)$$

<!--en:f5699c24-->
- **Adam 第 1 步是秩 1 符号外积**：$\|\Delta\mathbf{W}\|_2 = \eta\|\mathbf{s}\|_2\|\mathbf{t}\|_2 = \Theta(\eta\sqrt{d_{\text{out}}d_{\text{in}}})$，与 $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ 匹配当且仅当 **$\eta \propto 1/d_{\text{in}}$**。

<!--en:ee382d10-->
::: {.slide title="谱优化器的宽度缩放（Muon 对比 AdamW）"}

<!--en:3afb9cbc-->
[比较更新谱范数]{.kicker}

<!--en:7832438a-->
- 对 $n \times n$ 隐藏矩阵，要求 $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{n/n}) = \Theta(1)$ 决定了 $\eta$ 如何随宽度 $n$ 缩放：
  - **AdamW**：$\|\Delta\mathbf{W}\|_2 = \Theta(\eta n) \implies$ **$\eta \propto 1/n$**（$\eta/m$）。
  - **Muon（$0.2\sqrt{n}\,\mathrm{NS}_5$）**：$\|\Delta\mathbf{W}\|_2 = \Theta(\eta\sqrt{n}) \implies$ **$\eta \propto 1/\sqrt{n}$**（$\eta/\sqrt{m}$）。
  - **谱缩放 Muon（$\sqrt{d_{\text{out}}/d_{\text{in}}}\,\mathrm{NS}_5$）**：$\|\Delta\mathbf{W}\|_2 = \Theta(\eta) \implies$ **$\eta = \Theta(1)$**（无需 $1/m$ 因子直接迁移）。

<!--en:72d1c9ec-->
::: {.slide title="概念自测：相干求和、坐标校验与 μP"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:98667bb9-->
通过三道具体问题检验对宽度参数化的掌握：

<!--en:c12733f2-->
1. **SP 下宽度翻倍**：若在固定 Adam 学习率 $\eta$ 下将 MLP 的隐藏宽度 $n$ 翻倍，第 1 步 Adam 更新使 (a) 输入矩阵 `fc_in`（$784 \to n$）、(b) 隐藏矩阵 `fc_h1`（$n \to n$）与 (c) 读出矩阵 `fc_out`（$n \to 10$）的输出分别变化多少倍？

<!--en:a870f9d8-->
2. **解读出错的坐标校验**：你实现了 $m = n/n_{\text{base}} \ge 1$ 的 $\mu\text{P}$，记得把隐藏矩阵学习率设为 $\eta/m$，却忘了将输出 logit 除以 $m$。单步坐标校验的 4 条曲线会长什么样？

<!--en:557b98b6-->
**答案**：

<!--en:b57ef8f1-->
1. 第 1 步将某层输出偏移 $\Theta(\eta \cdot \text{fan-in})$：(a) `fc_in` 扇入固定为 $784$ $\to$ **$1\times$（不变）**；(b) `fc_h1` 与 (c) `fc_out` 扇入均为 $n$ $\to$ **偏移放大 $2\times$**。

<!--en:c317d270-->
2. 第 1、2、3 层（`h1`、`h2`、`h3`）将**完全平直（$\Theta(1)$）**，而**输出 logit 曲线将随宽度按 $O(n)$ 线性上升（斜率 $+1$）**，因为缺少 $1/m$ 除数时 $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ 累加了 $n$ 个对齐项。

<!--en:aed1d2bd-->
::: {.slide title="概念自测：随宽度缩减隐藏学习率"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:11fd7a6d-->
3. **从 $n = 128$ 扩展至 $n = 2{,}048$（$m = 16$）时缩减学习率**：宽度扩大 $16\times$ 时，(a) 带 $\mu\text{P}$ 的 Adam、(b) 带 $0.2\sqrt{\max(m,n)}$ 因子的 Muon 与 (c) 带 $\sqrt{d_{\text{out}}/d_{\text{in}}}$ 因子的 Muon 各自必须将隐藏矩阵学习率除以多少倍？

<!--en:23db34b8-->
**答案**：

<!--en:67a49071-->
3. 加宽 $16\times$（$m = 16$）时：(a) Adam $\mu\text{P}$ 除以 **$m = 16\times$**；(b) AdamW 尺度 Muon 除以 **$\sqrt{m} = 4\times$**；(c) 算子尺度 Muon 除以 **$1\times$（不变）**。

<!--en:74d2891e-->
::: {.slide title="小结：宽度参数化与 μP 缩放"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:eaf9cd77-->
| 概念 / 规则 | 数学机制 | 随宽度 $n$ 的缩放表现（$m = n/n_{\text{base}}$） | 实践工程作用 |

<!--en:5f7b6c9b-->
| **SP 第一步漂移** | $(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$ | $n$ 个对齐符号的相干和按 $\Theta(\eta n)$ 增长 | 令 $\eta^\star(n)$ 从 $n=128 \to 8{,}192$ 向下漂移 $16\text{--}32\times$ |

<!--en:8e8b183f-->
| **$\mu\text{P}$ 隐藏层规则** | 初始方差 $1/n$，Adam 学习率 $\eta / m$ | $(\eta/m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ | 抵消内部 $n \times n$ 矩阵上的 $O(n)$ 扇入求和 |

<!--en:91432ff5-->
| **$\mu\text{P}$ 输出层规则** | 初始方差 $1/n_{\text{base}}$，前向 logit $\times 1/m$，学习率 $\eta$ | 有效权重与更新均按 $O(1/n)$ 缩放 | 使 $\Delta\mathbf{W}_{\text{out}}\mathbf{h}$ 与 $\mathbf{W}_{\text{out}}\Delta\mathbf{h}$ 均保持 $\Theta(1)$ |

<!--en:e70900c8-->
| **单步坐标校验** | 1 步后绘制 $\overline{|h_\ell|}$ 随 $n \in \{128, \ldots, 8192\}$ 的变化 | SP 按 $O(n), O(n^2), O(n^3)$ 爆炸；$\mu\text{P}$ 平直 | 训练前数秒内即可揪出遗漏的 $\mu\text{P}$ 乘子 |

<!--en:40a09169-->
| **谱条件** | $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ | 统一 Adam（$\eta \propto 1/n$）与 Muon（$\eta \propto 1/\sqrt{n}$ 或 $1$） | 实现从小代理模型的零样本超参数迁移 |
