<!--en:ec4f9b5c-->
# Muon

<!--en:2de61e91-->
迄今考察的所有优化器（SGD、动量法与 AdamW）都将神经网络参数视作无结构的扁平向量。即便是 AdamW，也为权重矩阵 $\mathbf{W}$ 的每个元素 $W_{ij}$ 独立维护两个标量平均 $(m_{t,ij}, v_{t,ij})$：若任意置换 $\mathbf{W}$ 的元素，AdamW 迈出的步子丝毫不变。

<!--en:5e701ddc-->
然而，Transformer 中超过 $80\%$ 的参数位于二维隐藏投影矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 中，它们作为线性算子将层激活 $\mathbf{x} \in \mathbb{R}^n$ 映射到 $\mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$。当把权重矩阵*视作线性算子*时，什么才是它的最速下降方向？

<!--en:fa3eee24-->
正如 :citet:`Bernstein.Newhouse.2024` 所强调，最速下降是相对于约束更新步的范数定义的。在欧氏（$\ell_2$）范数下度量步长会得到 SGD 的原始梯度方向；在逐坐标 $\ell_\infty$ 盒范数下度量则得到符号下降，即 Adam 的无记忆极限。如果转而约束更新 $\Delta\mathbf{W}$ 在层输出上引起的最大变化 $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$——即**谱范数** $\|\Delta\mathbf{W}\|_2$——最速下降方向就会将梯度矩阵的每个非零奇异值替换为 $1$，得到**正交化梯度** $\mathbf{U}\mathbf{V}^\top$。

<!--en:7de100ae-->
每步求一次精确奇异值分解（SVD）对 GPU 而言过于缓慢，但五步奇次矩阵多项式（**Newton–Schulz 迭代**）只需矩阵乘法即可近似 $\mathbf{U}\mathbf{V}^\top$。将其施加于隐藏二维权重矩阵的 Nesterov 动量缓冲区（同时将嵌入表、一维参数与输出头交给 AdamW），即得 **Muon**（*Momentum Orthogonalized by Newton–Schulz*，:citet:`Jordan.Jin.Boza.ea.2024`）。本节推导欧氏、$\ell_\infty$ 与谱范数球上的最速下降，分析经调优的五次 Newton–Schulz 迭代，从零实现混合 Muon+AdamW 优化器，并在 `TinyLM` 上与 AdamW 正面评测。

<!--en:d6c2575c-->
## 范数与最速下降

<!--en:0db74f83-->
### 范数球内的最速下降

<!--en:abd395cc-->
给定一阶泰勒展开 $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle \mathbf{g}, \mathbf{d} \rangle$（其中梯度 $\mathbf{g} = \nabla f(\mathbf{x})$），范数 $\|\cdot\|$ 下半径 $\eta > 0$ 的最速下降步求解

<!--en:a2e52008-->
不同范数几何导出截然不同的更新方向 :cite:`Bernstein.Newhouse.2024`（:numref:`fig_opt_norm_balls` 与 :numref:`tab_muon_norms`）：

<!--en:ec32b180-->
1. **欧氏球（$\|\mathbf{d}\|_2 \le \eta$）**：由柯西–施瓦茨不等式，极小值沿负梯度方向取到，$\mathbf{d}^\star = -\eta\,\mathbf{g}/\|\mathbf{g}\|_2$，使线性化目标下降 $\eta\|\mathbf{g}\|_2$（SGD 的方向）。

<!--en:f5ff7920-->
2. **坐标盒（$\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$）**：在 $|d_i| \le \eta$ 约束下最小化 $\sum_i g_i d_i$ 会把每个坐标推至边界，$\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$，使线性化目标下降对偶 $\ell_1$ 范数 $\eta\|\mathbf{g}\|_1$。这正是符号下降，即 Adam 的零记忆（$\beta_1 = \beta_2 = 0$）极限（:numref:`sec_adam`）。

<!--en:857bbe50-->
### 矩阵与谱范数

<!--en:979843e1-->
对于执行 $\mathbf{x} \mapsto \mathbf{W}\mathbf{x}$ 的隐藏权重矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$，扰动 $\Delta\mathbf{W}$ 令输出偏移 $\|\Delta\mathbf{W}\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2 \|\mathbf{x}\|_2$，其中 $\|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$ 为**谱范数**（算子范数，:numref:`subsec_lin-alg-eigenvalues`）。设梯度矩阵 $\mathbf{G} \in \mathbb{R}^{m \times n}$ 的精简奇异值分解（:numref:`sec_mdl-svd-low-rank`）为

<!--en:f0bd4b85-->
其中 $\mathbf{U} \in \mathbb{R}^{m \times r}$ 与 $\mathbf{V} \in \mathbb{R}^{n \times r}$ 具有标准正交列，且 $\sigma_1 \ge \cdots \ge \sigma_r > 0$。注意，当各奇异值大小相近时，Frobenius 范数 $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$（展平矩阵的欧氏范数）可比谱范数 $\sigma_1$ 大出多达 $\sqrt{\min(m, n)}$ 倍。

<!--en:976b8dc3-->
在谱范数约束 $\|\Delta\mathbf{W}\|_2 \le \eta$ 下求解 :eqref:`eq_muon-ball` 即得**正交化梯度**：

<!--en:67bdc3a1-->
它将 $\mathbf{G}$ 的每个非零奇异值置为 $1$。证明立即可得：对任意满足 $\|\mathbf{A}\|_2 \le 1$ 的矩阵 $\mathbf{A}$，由迹的循环不变性有

<!--en:a8bc9ce4-->
因为 $\|(\mathbf{U}^\top \mathbf{A} \mathbf{V})\|_2 \le \|\mathbf{A}\|_2 \le 1$ 蕴含 $|(\mathbf{U}^\top \mathbf{A} \mathbf{V})_{ii}| \le 1$（练习 :exref:`ex_muon-diagonal-entry`）。取 $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$ 令 $\mathbf{U}^\top\mathbf{A}\mathbf{V} = -\mathbf{I}_r$，取到极小值 $-\eta\sum_i \sigma_i = -\eta\|\mathbf{G}\|_*$（对偶**核范数**）。

<!--en:85910aca-->
![三种范数球下的最速下降方向：欧氏 $\ell_2$（梯度方向）、坐标 $\ell_\infty$ 盒（符号下降）以及谱范数 $\|\cdot\|_2$（正交化梯度 $\mathbf{U}\mathbf{V}^{\top}$，每个活跃奇异值均为 $1$）。](../img/mdl-opt-norm-balls.svg)

<!--en:25b7a7e1-->
Adam 均衡的是*单个矩阵元素*的更新幅值（仍可能坍缩到秩 $1$ 方向，例如 $\operatorname{sign}\!\begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix} = \begin{bmatrix}1 & 1\\ 1 & 1\end{bmatrix}$ 的奇异值为 $2$ 和 $0$），而谱最速下降 $-\eta\mathbf{U}\mathbf{V}^\top$ 沿梯度的每个活跃奇异方向 $(\mathbf{u}_i, \mathbf{v}_i)$ 均迈出相等步长 $\eta$。:numref:`fig_opt_muon_spectrum` 展示了它对奇异值谱的作用：由少数方向主导的梯度被转化为对所有活跃方向一视同仁的更新。

<!--en:289952b7-->
![梯度矩阵 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 相对于最大奇异值的奇异值 $\sigma_i/\sigma_1$（左图），及其正交化结果 $\mathbf{U}\mathbf{V}^\top$ 的奇异值（右图）。正交化保留奇异向量并将每个非零奇异值置为 $1$，使更新沿每个方向均前进 $\eta$。](../img/mdl-opt-muon-spectrum.svg)

<!--en:16789a4c-->
: 三种范数几何下的最速下降。

<!--en:6558932e-->
| 更新范数球 | 最速方向 | 线性化降幅（对偶范数） | 适用参数组 |

<!--en:db71bc3b-->
| 欧氏（$\|\mathbf{d}\|_2 \leq \eta$） | $-\eta\, \mathbf{g} / \|\mathbf{g}\|_2$ | $\eta\, \|\mathbf{g}\|_2$ | 无结构向量（SGD） |

<!--en:82087f1e-->
| 坐标盒（$\|\mathbf{d}\|_\infty \leq \eta$） | $-\eta\, \mathrm{sign}(\mathbf{g})$ | $\eta\, \|\mathbf{g}\|_1$ | 异构坐标 / 嵌入（AdamW） |

<!--en:312654d2-->
| 谱范数（$\|\Delta \mathbf{W}\|_2 \leq \eta$） | $-\eta\, \mathbf{U}\mathbf{V}^\top$ | $\eta \|\mathbf{G}\|_* = \eta \sum_i \sigma_i$ | 稠密二维隐藏权重矩阵（Muon） |

<!--en:8733ed8a-->
### 与矩阵预条件子（Shampoo）的联系及参数划分

<!--en:1a572e43-->
正交化梯度 $\mathbf{U}\mathbf{V}^\top$ 也是 Kronecker 分解矩阵预条件的零记忆极限。**Shampoo** :cite:`Gupta.Koren.Singer.2018` 累积左右格拉姆矩阵 $\mathbf{L}_t = \sum_{s \le t} \mathbf{G}_s \mathbf{G}_s^\top$ 与 $\mathbf{R}_t = \sum_{s \le t} \mathbf{G}_s^\top \mathbf{G}_s$，通过 $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$ 预条件梯度。若在单个梯度 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 上不做历史累积直接求值，奇异值恰好恒等抵消：

<!--en:e600834e-->
通过对标准一阶矩动量缓冲区施加正交化，而非存储并求逆 $\mathbf{L}_t$ 与 $\mathbf{R}_t$，Muon 仅以每个矩阵一个动量缓冲区的开销就捕获了全矩阵预条件（:numref:`subsec_mdl-preconditioning-ladder`）。

<!--en:7e131a93-->
由于谱范数几何专门适用于激活空间之间的稠密线性映射，Muon **仅用于隐藏二维权重矩阵**（注意力 `qkv`/`proj` 与 MLP 权重）。嵌入表（执行独热按行查表）、一维偏置与 LayerNorm 尺度以及末端词表读出头仍交由 AdamW 优化 :cite:`Jordan.Jin.Boza.ea.2024`。

<!--en:adae62e2-->
## 借助 Newton–Schulz 实现正交化

<!--en:4fd247fa-->
训练期间通过显式 SVD 计算 $\mathbf{U}\mathbf{V}^\top$ 慢到不可行。相反，注意任何**奇次矩阵多项式**都会在保留 $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 奇异向量的同时独立作用于其奇异值：

<!--en:2c498b6f-->
因为 $\mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$。先规范化 $\mathbf{X} \leftarrow \mathbf{X} / \|\mathbf{X}\|_F$ 确保所有奇异值落入 $[0, 1]$。因此，迭代一个将 $(0, 1]$ 推向 $1$ 的奇次标量多项式 $p(x)$（**Newton–Schulz 迭代**，:numref:`subsec_mdl-orthogonalized-updates`）只需快速矩阵乘法即可正交化 $\mathbf{X}$。

<!--en:2a0774f7-->
相比原点斜率较小（$p'(0) = 1.5$）因而在 $5$ 步内抬升小奇异值过慢的经典三次多项式 $p(x) = \frac{3}{2}x - \frac{1}{2}x^3$，:citet:`Jordan.Jin.Boza.ea.2024` 改用初始斜率陡峭（$p'(0) = 3.4445$）的调优五次多项式：

<!--en:328dcff1-->
如 :numref:`fig_opt_ns_maps` 所示，复合五次 :eqref:`eq_muon-quintic` 即可将 $[0.01, 1]$ 内的每个奇异值抬升进窄带 $[0.68, 1.13]$（并将高于 $0.0015$ 的每个奇异值抬至至少 $0.68$），以放弃精确渐近收敛至 $1$ 为代价换取 $5$ 步内迅速放大微弱奇异方向。

<!--en:1afde417-->
![作用于奇异值的 Newton–Schulz 多项式。左图：经典三次与调优五次 :eqref:`eq_muon-quintic` 的单次映射。右图：在 $[10^{-3}, 1]$ 上复合五次迭代（并列展示多多项式 Polar Express 变体 :cite:`Amsel.Persson.Musco.ea.2026`）。](../img/mdl-opt-ns-maps.svg)

<!--en:252a0f4f-->
对于 $m \times n$（$m \le n$）矩阵与词元批量大小 $B$，五次 Newton–Schulz 迭代耗费 $5(4m^2n + 2m^3)$ 次浮点运算，而前向加反向传播耗费 $6mnB$ 次浮点运算——额外开销约为 $\sim 5m/B$（在 $B \sim 5 \times 10^5$ 的生产批量下 $<1\%$，在 $B = 4{,}096$ 的 `TinyLM` 上 $\sim 12\%$）。对一个 $96 \times 64$ 高斯矩阵应用 `newton_schulz`，可见迭代如何迅速压平奇异值谱：$k = 3$ 步后落入 $[0.68, 1.20]$，$k = 5$ 步后落入 $[0.68, 1.13]$：

<!--en:10a6c2b9-->
在真实网络梯度上，两处细节进一步助益 Muon：其一，Muon 正交化的是 Nesterov 动量缓冲区 $\mathbf{G}_t + \beta\mathbf{M}_t$（$\beta = 0.95$ 时跨越 $\sim 1/(1-\beta) = 20$ 步平均），而非含噪的单批量梯度；其二，低于 Frobenius 范数 $0.15\%$ 的任何奇异值（此时 $3.4445^5 \approx 485$ 不足以将其推至 $0.68$）仅被线性放大而非一律拉到 $1$，自然阻尼了尾部谱中的纯噪声方向。

<!--en:c8b784e4-->
## 从零实现 Muon

<!--en:64a6cdef-->
### 更新公式与 RMS 对齐

<!--en:59724c9e-->
对梯度为 $\mathbf{G}_t$ 的 $m \times n$ 隐藏权重矩阵 $\mathbf{W}$，Muon 更新动量缓冲区 $\mathbf{M}_t$（$\beta = 0.95$），对 Nesterov 前瞻梯度 $\mathbf{G}_t + \beta\mathbf{M}_t$ 执行五次 Newton–Schulz 迭代 $\mathrm{NS}_5$，并结合解耦权重衰减 :cite:`Liu.Su.Yao.ea.2025`：

<!--en:f833cb5b-->
为何乘以 $0.2\sqrt{\max(m, n)}$？一个 $m \times n$ 正交矩阵 $\mathbf{U}\mathbf{V}^\top$ 有 $\min(m, n)$ 个单位奇异值，Frobenius 范数为 $\sqrt{\min(m, n)}$，按元素 RMS 为 $\sqrt{\min(m, n)/(mn)} = 1/\sqrt{\max(m, n)}$。乘以 $0.2\sqrt{\max(m, n)}$ 使更新的按元素 RMS 恒为 $0.2\,\eta$，与矩阵尺寸无关——恰好匹配 :numref:`sec_adam` 中实测的 AdamW $\sim 0.2\,\eta$ 按元素 RMS 步长，从而让两种优化器共用同一个学习率 $\eta$ 与权重衰减 $\lambda$ :cite:`Liu.Su.Yao.ea.2025`。

<!--en:ce156b91-->
我们手写 Muon 是为了看清每一步细节，不过框架本身也自带实现。它的设置如何对应 :eqref:`eq_muon-update` 中的因子 $0.2\sqrt{\max(m, n)}$？为了弄清这一点，我们在一个 $96 \times 64$ 高斯梯度上从零权重出发，分别用我们的实现与库实现各走一步并比较两者的更新：

<!--en:4e9314eb-->
两个更新吻合在约百分之一以内，按元素 RMS 均约为 $0.18\,\eta$。这略低于名义值 $0.2\,\eta$，因为五次 Newton–Schulz 迭代将奇异值落在 $0.68$ 与 $1.13$ 之间而非精确等于 $1$。下文实验继续使用我们自己的实现。

<!--en:2aed377b-->
`torch.optim.Muon` 仅接受二维参数，因此偏置、规范化参数与嵌入仍需第二个优化器。其选项 `adjust_lr_fn='match_rms_adamw'` 对应因子 $0.2\sqrt{\max(m, n)}$；默认选项 `'original'` 则改乘 $\sqrt{\max(1, m/n)}$，默认权重衰减为 $0.1$。库实现以 bfloat16 运行 Newton–Schulz 迭代，这正是两个更新之间约百分之一差异的由来。

<!--en:b096c4d0-->
`optax.contrib.muon` 通过 `consistent_rms` 接收该因子的常数：设为 $0.2$ 即得 $0.2\sqrt{\max(m, n)}$；若省略则改乘 $\sqrt{\max(1, \text{fan-out}/\text{fan-in})}$。它自动对二维参数施加 Muon、对其他所有参数施加 Adam，因此可将整个模型直接交给它。

<!--en:4daae54f-->
### 参数分组与混合优化器

<!--en:97795973-->
在 `TinyLM` 上，将 $8$ 个内部块矩阵（跨越 $2$ 个块的 `qkv`、`proj`、`mlp1`、`mlp2`）交给 Muon，将其余 $22$ 个张量（嵌入、LayerNorm 向量、偏置与输出头）交给 AdamW，即把 $470{,}784$ 个参数中的 $393{,}216$ 个（$84\%$）划归 Muon。由于 Muon 每参数只存一个动量缓冲区而非 AdamW 的两个矩，混合优化器将总优化器状态显存削减了 $42\%$。

<!--en:058ac43a-->
随后我们通过 `muon_adamw` 将 `Muon`（在隐藏二维矩阵上带解耦权重衰减）与 `AdamW`（在其余参数上无权重衰减）合并为单一混合优化器：

<!--en:c87b66e2-->
### 与 AdamW 对比

<!--en:192729aa-->
我们在 $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}, 10^{-1}\}$（隐藏矩阵 $\lambda = 0.1$）上从共享初始权重出发训练 $2{,}000$ 步，对比 Muon+AdamW 混合优化器与标准 AdamW，每 $250$ 步评估一次验证损失。先通过 `run_lm` 运行 `adamw` 基线扫描：

<!--en:fda4616d-->
接着在完全相同的学习率网格 `lrs` 与初始 `seed` 上扫描 `muon_adamw` 混合优化器：

<!--en:bd9a3371-->
在各自最佳验证学习率（`best_adamw` 与 `best_muon`）处比较两种优化器，绘制平滑训练与验证曲线，并制表列出验证损失跌破 $1.6$ 奈特的步数以及可用学习率窗口：

<!--en:08ca519c-->
在 `TinyLM` 上，Muon+AdamW 在第 $500$ 步就建立起 $>0.1$ 奈特的验证领先优势，比 AdamW 至少提前一个检查点（$250$ 步）跨过 $1.6$ 奈特门槛，并将可用学习率窗口拓宽至 $\eta = 3 \times 10^{-2}$（在该学习率下 AdamW 终值远高于 $2$ 奈特，因为按元素规范化下的初期秩 $1$ 梯度其谱范数可达正交化更新的 $\sqrt{\min(m, n)}$ 倍）。

<!--en:425d6803-->
在更大规模上，这一优势有所收窄且公开实测较少。配合完整学习率衰减时，:citet:`Wen.Hall.Ma.ea.2025` 测得相对深度调优 AdamW 的步数缩减随模型增大而收窄，从 $0.1\text{B}$ 参数处的约 $1.4\times$ 降至 $1.2\text{B}$ 处的约 $1.1\times$。:citet:`Liu.Su.Yao.ea.2025` 则在自家缩放实验中报告了约为 AdamW 两倍的计算效率。万亿参数的 Kimi K2 采用 Muon 配合注意力 logit 裁剪完成训练 :cite:`Kimi.Team.2025`，但该规模并无同尺寸 AdamW 运行可供直接对比。不过，近乎减半的优化器状态显存节省并不随规模衰减。

<!--en:30ac03ff-->
## 小结

<!--en:79bec545-->
最速下降相对于约束更新步的范数球定义：欧氏 $\ell_2$ 球给出 SGD，坐标 $\ell_\infty$ 盒给出符号下降（经 Adam 平滑），而谱范数球 $\|\Delta\mathbf{W}\|_2 \le \eta$ 给出正交化梯度 $-\eta\mathbf{U}\mathbf{V}^\top$，沿矩阵算子的每个活跃奇异方向迈出同等步长。**Muon** 对每个隐藏二维权重矩阵的 Nesterov 动量缓冲区执行五次调优五次 Newton–Schulz 多项式迭代 :eqref:`eq_muon-quintic` 以近似 $\mathbf{U}\mathbf{V}^\top$，乘以 $0.2\sqrt{\max(m, n)}$ 匹配 AdamW 的按元素 RMS 步长，并施加解耦权重衰减，同时将嵌入表、一维向量与读出头交由 AdamW。在 `TinyLM` 上，该 Muon+AdamW 混合优化器加快了初期收敛，在比 AdamW 高 $3\times$ 的学习率下保持稳定，并将优化器状态显存削减了 $42\%$。

<!--en:2294243a-->
## 练习

<!--en:9a685631-->
1. **对角元上界与谱更新步的唯一性**。设 $\mathbf{U} \in \mathbb{R}^{m \times r}$ 与 $\mathbf{V} \in \mathbb{R}^{n \times r}$ 具有标准正交列。证明 $\|\mathbf{U}^\top\mathbf{A}\mathbf{V}\|_2 \le \|\mathbf{A}\|_2$ 与 $|(\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii}| \le \|\mathbf{A}\|_2$，并确定 :eqref:`eq_muon-spectral-step` 中的极小值点 $\Delta\mathbf{W}^\star = -\eta\mathbf{U}\mathbf{V}^\top$ 何时唯一。
   :exlabel:`ex_muon-diagonal-entry`

<!--en:c75f5092-->
1. [code] **实证更新 RMS 与奇异值谱**。在 `TinyLM` 上对 `Muon` 插桩，追踪 $2{,}000$ 步中 $\Delta\mathbf{W} / \eta$ 的按元素 RMS，并在第 $0$ 步与第 $500$ 步比较单小批量梯度 $\mathbf{G}_t$ 与动量缓冲区 $\mathbf{M}_t$ 的奇异值谱。
   :exlabel:`ex_muon-step-size`

<!--en:6560717a-->
1. [code] **Newton–Schulz 迭代次数与多项式次数**。在 `TinyLM` 上比较调优五次多项式（:eqref:`eq_muon-quintic`）取 `num_iters` $\in \{1, 3, 5, 10\}$ 与经典三次多项式 $p(x) = 1.5x - 0.5x^3$ 迭代 $5$ 次的效果，报告验证损失与每步挂钟时间。
   :exlabel:`ex_muon-iterations`

<!--en:b648b5d9-->
1. [code] **为何嵌入留在 AdamW**。
   :exlabel:`ex_muon-embeddings`
    1. 若 $m \times n$ 梯度矩阵 $\mathbf{M}$ 仅有 $r \le n$ 个线性无关的非零行（对应小批量中出现的 $r$ 个不同词元），证明无论某词元出现一次还是 $500$ 次，$\mathbf{U}\mathbf{V}^\top$ 的每个活跃行都具有单位 $\ell_2$ 范数。
    1. 在 `TinyLM` 上将 `token_emb` 移入 Muon 参数组，实证验证其验证困惑度相比将 `token_emb` 留在 AdamW 组有所退化。

<!--en:cd9d3531-->
[讨论](https://d2l.discourse.group/t/36764)

<!--en:c6c95b7f-->
矩阵预条件与 Muon<br>**范数球下的最速下降 · 谱范数与 UVᵀ · 五次 Newton–Schulz · RMS 对齐 · Muon+AdamW 混合优化器**

<!--en:d7fc58d1-->
::: {.slide title="权重矩阵是线性算子，而非扁平向量"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:b53781d0-->
- **按元素方法的置换盲区**：SGD、动量法与 AdamW 将 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 视作 $mn$ 个独立坐标——打乱 $\mathbf{W}$ 的元素不会改变 AdamW 的任何一步。

<!--en:f52b4369-->
- **算子几何（占 `TinyLM` 的 $83.5\%$）**：内部二维权重矩阵将层激活 $\mathbf{x} \in \mathbb{R}^n \mapsto \mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$。

<!--en:29776c00-->
- **核心问题**：约束激活偏移 $\Delta\mathbf{y} = \Delta\mathbf{W}\,\mathbf{x}$ 时，最速下降方向是什么？

<!--en:861bf260-->
::: {.slide title="最速下降取决于范数球"}

<!--en:847a5857-->
[最速下降的几何]{.kicker}

<!--en:06b9879f-->
给定一阶泰勒展开 $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle\mathbf{g}, \mathbf{d}\rangle$，范数 $\|\cdot\|$ 下半径 $\eta > 0$ 的最速下降步求解（Bernstein 与 Newhouse，2024）：

<!--en:d499e476-->
- **1. 欧氏球（$\|\mathbf{d}\|_2 \le \eta$）**：沿负梯度 $\mathbf{d}^\star = -\eta\,\frac{\mathbf{g}}{\|\mathbf{g}\|_2}$ 取极小（**SGD** 的方向）。

<!--en:0f68f2a3-->
- **2. 坐标盒（$\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$）**：将每个坐标推向顶点 $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$（**符号下降**，经 **Adam** 平滑）。

<!--en:8fd1ec29-->
::: {.slide title="用谱算子范数度量矩阵更新步"}

<!--en:1197854b-->
[矩阵算子几何]{.kicker}

<!--en:c145343f-->
- **谱范数界定激活偏移**：
  $$\|\Delta\mathbf{W}\,\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2\,\|\mathbf{x}\|_2, \quad \|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$$

<!--en:e77f880f-->
- **SVD 对比 Frobenius 范数**：对 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$，$\|\mathbf{G}\|_2 = \sigma_1$ 度量最大方向拉伸，而 $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ 会将秩 $r=128$ 的正交更新高估 $\sqrt{128} \approx 11.3\times$。

<!--en:51faf65e-->
::: {.slide title="谱范数下的最速下降正是 UVᵀ"}

<!--en:f1b01b59-->
[正交化梯度]{.kicker}

<!--en:44525c27-->
- **谱最速下降将每个活跃奇异值置为 $1$**：
  $$\Delta\mathbf{W}^\star = \operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\; \langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$$

<!--en:669a550c-->
- **经由迹对偶证明**：对 $\|\mathbf{A}\|_2 \le 1$，$\langle\mathbf{G}, \mathbf{A}\rangle = \sum_{i=1}^r \sigma_i (\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii} \ge -\sum_{i=1}^r \sigma_i = -\|\mathbf{G}\|_*$，在 $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$ 处取等。

<!--en:88cb1f6d-->
::: {.slide title="为何按元素符号下降可能坍缩至秩 1"}

<!--en:3135b2f3-->
[按元素对比谱均衡]{.kicker}

<!--en:3c1b954f-->
- 考虑 $\mathbf{G} = \begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix}$（$\sigma_1 \approx 3.41, \sigma_2 \approx 0.59$）：
  - **欧氏（$-\mathbf{G}/\|\mathbf{G}\|_F$）**：奇异值 $(0.99, 0.17)$ 饿死第二方向。
  - **坐标盒（$-\operatorname{sign}(\mathbf{G}) = -\mathbf{1}\mathbf{1}^\top$）**：奇异值 $(2.00, 0.00)$ **坍缩至秩 1**。
  - **谱范数（$-\mathbf{U}\mathbf{V}^\top = -\mathbf{I}_2$）**：奇异值 **$(1.00, 1.00)$** 沿每个正交特征模态均迈出满步。

<!--en:a79a30f8-->
::: {.slide title="三种范数几何与 Shampoo 的联系"}

<!--en:18db82cd-->
[统一预条件子]{.kicker}

<!--en:22e5bdca-->
| 更新范数约束 | 最速方向 | 线性化降幅 | 适用参数组 |

<!--en:4e1b7052-->
| **欧氏（$\|\mathbf{d}\|_2 \le \eta$）** | $-\eta\,\mathbf{g}/\|\mathbf{g}\|_2$ | $\eta\,\|\mathbf{g}\|_2$ | 无结构向量（SGD） |

<!--en:ce778d11-->
| **坐标盒（$\|\mathbf{d}\|_\infty \le \eta$）** | $-\eta\,\operatorname{sign}(\mathbf{g})$ | $\eta\,\|\mathbf{g}\|_1$ | 嵌入、一维规范化/偏置、读出头（AdamW） |

<!--en:5f8f20a8-->
| **谱范数（$\|\Delta\mathbf{W}\|_2 \le \eta$）** | $-\eta\,\mathbf{U}\mathbf{V}^\top$ | $\eta\,\|\mathbf{G}\|_* = \eta\sum_i \sigma_i$ | 稠密二维隐藏投影矩阵（Muon） |

<!--en:dab4bb0b-->
- **Muon 是无记忆 Shampoo**：**Shampoo**（Gupta 等，2018）累积左右格拉姆矩阵 $\mathbf{L}_t = \sum_{s \le t}\mathbf{G}_s\mathbf{G}_s^\top$ 与 $\mathbf{R}_t = \sum_{s \le t}\mathbf{G}_s^\top\mathbf{G}_s$，经 $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$ 预条件。在单个矩阵 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 上求值：
  $$(\mathbf{G}\mathbf{G}^\top)^{-1/4}\,\mathbf{G}\,(\mathbf{G}^\top\mathbf{G})^{-1/4} = \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\mathbf{U}^\top \cdot \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \cdot \mathbf{V}\boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top = \mathbf{U}\mathbf{V}^\top$$

<!--en:0dd6c57f-->
::: {.slide title="无需 SVD 的正交化：奇次矩阵多项式"}

<!--en:90ef9d24-->
[Newton–Schulz 迭代]{.kicker}

<!--en:d65255f4-->
- **奇次矩阵多项式保持奇异向量不变**：对 $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 及 $\mathbf{A} = \mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$：
  $$p(\mathbf{X}) = (a\mathbf{I} + b\mathbf{A} + c\mathbf{A}^2)\mathbf{X} = \mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$$

<!--en:3cc3ded6-->
- **两步 GPU 方案**：
  1. 规范化 $\mathbf{X}_0 = \mathbf{G} / (\|\mathbf{G}\|_F + \epsilon)$ 使 $\sigma_i \in [0, 1]$。
  2. 迭代 $\mathbf{X}_{k+1} = p(\mathbf{X}_k)$ 执行 $5$ 次快速矩阵乘法，令 $p^{(5)}(\sigma_i) \approx 1$。

<!--en:4e979f50-->
::: {.slide title="Jordan 等人的调优五次 Newton–Schulz 多项式"}

<!--en:e4128d7a-->
[以精确渐近换取 5 步高速]{.kicker}

<!--en:0a704b16-->
- 经典三次多项式 $p(x) = 1.5x - 0.5x^3$ 渐近收敛至 $1$，但原点斜率过小（$p'(0) = 1.5$，因此 $1.5^5 \approx 7.6$），在 $5$ 次迭代内抬升小奇异值太慢。

<!--en:1aa93dc7-->
- **Muon 的调优五次多项式**（Jordan 等，2024）最大化初始斜率 $p'(0) = 3.4445$（$3.4445^5 \approx 485\times$ 放大）：
  $$p(x) = 3.4445\,x - 4.7750\,x^3 + 2.0315\,x^5$$

<!--en:8b9c617b-->
- $5$ 次迭代后，$[0.0015, 1]$ 内的每个奇异值均落入窄带 **$[0.68, 1.13]$**。

<!--en:5438a9aa-->
::: {.slide title="实现 Newton–Schulz 及其 FLOP 开销"}

<!--en:ea34d214-->
[高速 GPU 正交化]{.kicker}

<!--en:bf01a058-->
- **转置高瘦矩阵（$m > n$）**：当 $m > n$ 时先转置 $\mathbf{X} \leftarrow \mathbf{M}^\top$，使格拉姆矩阵 $\mathbf{A} = \mathbf{X}\mathbf{X}^\top$ 具有较小维度 $\min(m,n) \times \min(m,n)$。

<!--en:1b2e0861-->
- **大规模下 FLOP 开销微乎其微**：
  - 对 $m \times n$（$m \le n$）矩阵与词元批量大小 $B$，$5$ 步 Newton–Schulz 耗费 $5(4m^2 n + 2m^3)$ FLOPs，对比前向加反向的 $6mnB$ FLOPs。
  - 开销 $\sim \frac{5m}{B}$：生产批量（$B \sim 5 \times 10^5$ 词元）下 **$<1\%$**，`TinyLM`（$m = 128, B = 4{,}096$）上 $\sim 12\%$。

<!--en:40019407-->
::: {.slide title="Newton–Schulz 下的奇异值谱坍缩"}

<!--en:3aff906a-->
[奇异值谱拉平]{.kicker}

<!--en:8abffa1c-->
- 对 $96 \times 64$ 高斯矩阵 $\mathbf{G}$（规范化奇异值跨度 $[0.02, 0.22]$）施加 `newton_schulz`，谱迅速压平：
  - **$k = 1$**：放大至多 $3.44\times$。
  - **$k = 3$**：整条谱压缩进 $[0.68, 1.20]$。
  - **$k = 5$**：拉平至 $[0.68, 1.13]$。

<!--en:549e8cc9-->
- **内建噪声阻尼**：任何低于 $\|\mathbf{G}\|_F$ 的 $0.15\%$（$0.68 / 3.4445^5 \approx 0.0014$）的尾部奇异值均保持微小，不会被放大至 $1$。

<!--en:5b4296f8-->
::: {.slide title="完整 Muon 更新与按元素 RMS 对齐"}

<!--en:e14d8b60-->
[匹配 AdamW 的学习率]{.kicker}

<!--en:e129c287-->
- **Muon 更新（$\beta = 0.95$，Liu 等，2025）**：
  $$\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\;\mathrm{NS}_5(\mathbf{G}_t + \beta\mathbf{M}_t)$$

<!--en:408df713-->
- **为何先平均再 $\mathrm{NS}_5$**？先跨 $20$ 步提取持久奇异方向，再施加非线性正交化。

<!--en:8b31d973-->
- **为何乘 $0.2\sqrt{\max(m, n)}$**？因 $\text{RMS}(\mathbf{U}\mathbf{V}^\top) = 1/\sqrt{\max(m,n)}$，该乘子把按元素步长 RMS 设为 **$0.2\,\eta$**，匹配 AdamW 使两者共用同一 $\eta$ 与 $\lambda$。

<!--en:757b8914-->
::: {.slide title="从零实现 Muon"}

<!--en:a4fbb6b9-->
[代码实现]{.kicker}

<!--en:57287f91-->
`Muon` 每参数只保留**一个动量缓冲区（`buf`）**，仅为 AdamW 优化器状态的一半：

<!--en:184a948b-->
::: {.slide title="参数划分：Muon + AdamW 混合优化器"}

<!--en:493c4f4c-->
[混合架构]{.kicker}

<!--en:8fcdee72-->
- 谱范数几何专门适用于连续激活向量之间的稠密线性变换：
  - **划归 Muon（$8$ 个张量、$393{,}216$ 参数、占 $83.5\%$）**：所有内部二维块矩阵（两层 Transformer 块的 `qkv`、`proj`、`mlp1`、`mlp2`），配解耦权重衰减 $\lambda = 0.1$。
  - **划归 AdamW（$22$ 个张量、$77{,}568$ 参数、占 $16.5\%$）**：词元/位置嵌入查表、一维偏置与 LayerNorm 尺度以及词表读出 `head`（$\lambda = 0$）。

<!--en:2183e6e8-->
- **优化器状态显存直降 42%**：对 $83.5\%$ 参数存 1 个缓冲区、$16.5\%$ 存 2 个，每参数仅占 $0.835(1) + 0.165(2) = 1.165$ 个缓冲区而非 $2.0$ 个（仅为 AdamW 状态显存的 $58\%$）。

<!--en:b3f612d1-->
::: {.slide title="在 TinyLM 上评测 Muon + AdamW 对比 AdamW"}

<!--en:6a8b4076-->
[训练与验证轨迹]{.kicker}

<!--en:6b52c6b0-->
- 从相同初始权重出发，在 $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}, 10^{-1}\}$（隐藏矩阵 $\lambda = 0.1$，$2{,}000$ 步）上扫描 `AdamW` 与 `Muon + AdamW`：
  - **初期进展神速**：第 $500$ 步时 Muon+AdamW 验证损失领先 **$>0.10$ 奈特**（约 $1.7$–$1.75$ 对比 $1.88$ 奈特）。
  - **提前跨过门槛**：比 AdamW 至少提前 **$250$ 步**跌破 $1.60$ 验证奈特。

<!--en:dc723930-->
::: {.slide title="高学习率稳定性：Muon+AdamW 承受 3× 更高学习率"}

<!--en:ad21732d-->
[可用学习率窗口]{.kicker}

<!--en:9d986920-->
- **AdamW 学习率扫描**：
  - 在 $\eta = 0.03$（高于其可用窗口上限 $\eta = 0.01$ 达 $3\times$）处，AdamW 停滞在 $2.4$ 奈特以上，因初期秩 1 符号更新的谱范数比等元素 RMS 正交化更新大 $\sqrt{\min(m,n)} \approx 11\times$。

<!--en:921a2dde-->
- **Muon + AdamW 混合扫描**：
  - 通过约束每个隐藏矩阵更新的谱范数，混合优化器在 $\eta = 0.03$ 下仍可顺畅训练（验证损失约 $1.67$），将可用学习率上限拓宽 $3\times$。

<!--en:8b35c6c5-->
::: {.slide title="将 Muon 扩展至长预训练与 QK-Clip"}

<!--en:e52359b6-->
[长视界预训练注意事项]{.kicker}

<!--en:5cd76a59-->
- **步数缩减随规模收窄：从 0.1B 参数的 ≈1.4× 降至 1.2B 的 ≈1.1×（Wen 等，2025）**。Kimi K2（1T，2025）采用 Muon 训练，但无同规模 AdamW 对比。长程运行须配两道护栏：

<!--en:43e4deb9-->
- **1. 必须启用解耦权重衰减（$\lambda > 0$）**：由于 $\mathrm{NS}_5$ 每步都将奇异值规范化至 $\sim 1$，缺少 $(1-\eta\lambda)$ 收缩时权重范数 $\|\mathbf{W}\|_F$ 会无界增长。

<!--en:8e631e30-->
- **2. 双线性 QK-Clip**：注意力 logit $\mathbf{q}^\top\mathbf{k} = \mathbf{x}^\top\mathbf{W}_Q^\top\mathbf{W}_K\mathbf{x}$ 是两矩阵之积；当最大 logit 超过 $100$ 时重缩放 $\mathbf{W}_Q, \mathbf{W}_K$ 可防止 softmax 饱和。

<!--en:3ef29bd6-->
::: {.slide title="概念自测：谱范数、五次多项式与 RMS 尺度"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:8e74b271-->
为以下各 Muon 设计问题求出精确数值答案：

<!--en:3b5d9f15-->
1. **按元素 RMS 匹配**：对 `TinyLM` 的第一层 MLP 矩阵 $\mathbf{W} \in \mathbb{R}^{512 \times 128}$，精确正交矩阵 $\mathbf{U}\mathbf{V}^\top \in \mathbb{R}^{512 \times 128}$ 的 Frobenius 范数与按元素 RMS 是多少？乘子 $0.2\sqrt{\max(512, 128)}$ 会将该按元素 RMS 变为多少？

<!--en:aab193ca-->
2. **为何嵌入留在 AdamW**：设某小批量含词元 $A$ 共 $500$ 次、词元 $B$ 仅一次，使嵌入梯度矩阵 $\mathbf{G}$ 仅有两非零行 $\mathbf{g}_A \perp \mathbf{g}_B$ 且 $\|\mathbf{g}_A\|_2 = 500\,\|\mathbf{g}_B\|_2$。精确正交化 $\mathbf{U}\mathbf{V}^\top$ 对这两行做了什么？AdamW 又做了什么？

<!--en:80584480-->
3. **3 步对比 5 步 Newton–Schulz 覆盖范围**：已知五次多项式初始斜率 $p'(0) = 3.4445$，规范化奇异值 $\sigma / \|\mathbf{G}\|_F$ 至少要多大才能在 $3$ 次迭代与 $5$ 次迭代内达到 $0.68$？

<!--en:de3e4419-->
::: {.slide title="概念自测：谱范数、五次多项式与 RMS 尺度（答案）"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:557b98b6-->
**答案**：

<!--en:d475a1b7-->
1. $\mathbf{U}\mathbf{V}^\top$ 有 $\min(512, 128) = 128$ 个单位奇异值，故跨 $512 \times 128 = 65{,}536$ 个元素的 $\|\mathbf{U}\mathbf{V}^\top\|_F = \sqrt{128}$，按元素 RMS 为 $\sqrt{\frac{128}{512 \times 128}} = \frac{1}{\sqrt{512}} \approx 0.0442$。乘以 $0.2\sqrt{512} \approx 4.525$ 恰好得按元素 RMS **$0.2$**。

<!--en:c5cbd933-->
2. $\mathbf{U}\mathbf{V}^\top$ 的两个活跃行均变为单位 $\ell_2$ 范数（跨词表耦合了低频与高频词元方向），而 AdamW 用各自的历史 EMA $\sqrt{\hat{v}_{t,ij}}$ 独立规范化每行元素。

<!--en:b66c8e38-->
3. 三步至多放大 $3.4445^3 \approx 40.9$ 倍，要求 $\sigma/\|\mathbf{G}\|_F \ge 0.68/40.9 \approx$ **$1.66\%$**；五步放大 $3.4445^5 \approx 485$ 倍，下探至 **$0.14\%$**。

<!--en:cdd0014a-->
::: {.slide title="小结：范数球、Newton–Schulz 与 Muon"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:6e132752-->
| 概念 / 组件 | 数学公式 | 计算 / 显存性质 | 深度学习中的作用 |

<!--en:cfebe371-->
| **谱最速下降** | $\operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$ | 将 $\mathbf{G}$ 所有活跃奇异值置 $1$；降幅 $\eta\|\mathbf{G}\|_*$ | 约束最坏激活偏移 $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2 \le \eta$ |

<!--en:d6207780-->
| **五次 Newton–Schulz** | $p(\mathbf{X}) = 3.4445\mathbf{X} - 4.7750\mathbf{A}\mathbf{X} + 2.0315\mathbf{A}^2\mathbf{X}$ | $5$ 次矩阵乘法迭代将 $\sigma/\|\mathbf{G}\|_F \ge 0.15\%$ 抬入 $[0.68, 1.13]$ | 在 GPU 上以 $\sim 5m/B < 1\%$ FLOP 开销近似 $\mathbf{U}\mathbf{V}^\top$ |

<!--en:6394cbe8-->
| **Muon 更新与尺度** | $\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\,\mathrm{NS}_5(\mathbf{G}_t+\beta\mathbf{M}_t)$ | 每矩阵 $1$ 个动量缓冲区（$\beta = 0.95$）；元素 RMS $\approx 0.2\eta$ | 直接与 AdamW 共用 $\eta$ 与 $\lambda$；状态显存省 $42\%$ |

<!--en:9496eb5e-->
| **Muon + AdamW 混合** | 隐藏二维矩阵用 Muon（$84\%$）；嵌入/头/一维用 AdamW（$16\%$） | `TinyLM` 上稳态学习率上限高 $3\times$；0.1B 步数少 $\approx 1.4\times$，1.2B 少 $\approx 1.1\times$ | 须配解耦权重衰减 $\lambda > 0$（超大规模配 QK-Clip） |
