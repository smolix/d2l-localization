<!--en:949c2ad4-->
# f-散度

<!--en:5590f6c1-->
在本书中，每当我们用最大似然拟合模型时，都会用一个数字——KL 散度——来衡量模型与数据的吻合程度。然而正如我们在 :numref:`sec_mdl-information_theory` 末尾看到的，KL 散度有一个显眼的盲区：一旦模型对实际发生的事件赋予零概率，它便立刻跳到无穷大。分类器很少撞上这个问题，因为 softmax 层永远不会输出精确的零。但把低维噪声向量映射到图像空间的生成网络立刻就会撞上它，因为其样本落在图像空间内的一张薄曲面上，完全可能与真实数据擦肩而过。我们还能用什么方式比较两个分布？哪些比较度量依然能够分辨“几乎正确”的模型与“相去甚远”的模型？

<!--en:680cfe59-->
最简单的例子就足以揭示症结所在。假设数据集中在单点 $P = \delta_0$，而模型把全部概率质量放在距离 $d$ 之外的单点 $Q = \delta_d$。直观上，位于 $d = 0.01$ 的模型几乎正确，位于 $d = 100$ 的模型相去甚远，因此有用的损失应当能区分两者。:numref:`tab_mdl-point-mass-table` 列出了五种标准比较度量的结果。

<!--en:bc775f45-->
:点质量 $\delta_0$ 与 $\delta_d$ 上的五种比较度量。MMD 一行采用长度尺度为 $1$ 的 RBF 核。

<!--en:6e8a594e-->
| 比较度量 | $d = 0.01$ | $d = 1$ | $d = 100$ |

<!--en:aa88dc72-->
| KL 散度 $D_{\textrm{KL}}(P\|Q)$ | $\infty$ | $\infty$ | $\infty$ |

<!--en:ba9a6195-->
| Jensen–Shannon 散度 | $\log 2$ | $\log 2$ | $\log 2$ |

<!--en:f1c9f3e1-->
| 全变差距离 | $1$ | $1$ | $1$ |

<!--en:0e7c00fd-->
| 最大均值差异 $\textrm{MMD}^2$ | $0.0001$ | $0.79$ | $2.00$ |

<!--en:0c7949ed-->
| Wasserstein 距离 $W_1$ | $0.01$ | $1$ | $100$ |

<!--en:b20f00b9-->
仔细看这张表：五行中有三行随 $d$ 变化纹丝不动。用这三种度量之一训练的模型，在 $d = 0.01$ 与 $d = 100$ 处收到完全相同的损失，因此关于 $d$ 的梯度为零。:numref:`chap_gans` 中最早的生成对抗网络（GAN）就身处这一困境，因为它的目标函数在相差常数的意义下正是 Jensen–Shannon 这一行。

<!--en:8668418c-->
这三行僵住的度量同属一个家族。KL 散度通过密度比 $p/q$ 比较 $P$ 与 $Q$。如果保留这一密度比，转而改变施加在其上的凸函数，就得到一个宽广的家族，称为 *f-散度*（f-divergence）。该家族的所有成员共享同一套非负性证明、同一套基于样本的估计方法，以及对距离 $d$ 视而不见的同一个结构性根源。其余两行会随 $d$ 变化，因为它们彻底绕开了密度比；我们将在 :numref:`sec_mdl-test-functions-transport` 中研究它们。

<!--en:7462d368-->
建立起这一家族后，我们将回答深度学习中反复出现的三个问题。第一，在 KL 中把哪个分布放在前面——像最大似然那样把数据放前面，还是像变分推断那样把模型放前面——有区别吗（:numref:`sec_mdl-fwd-vs-rev-kl`）？第二，对于试图区分 $P$ 与 $Q$ 的判别者，一个很小的散度究竟能保证什么（:numref:`sec_mdl-tv-pinsker`）？第三，当两个分布都只能通过样本获知时，我们还能计算什么（:numref:`sec_mdl-f-gan-dual`）？:numref:`sec_mdl-coding-compression` 正是停在这最后一个问题上，而对抗训练就建立在它的答案之上。

<!--en:eb807b32-->
本节通篇采用自然对数，因此 KL 散度与 Jensen–Shannon 散度均以奈特度量。我们用 $P$ 表示数据或目标分布，$Q$ 表示模型，用 $p$ 和 $q$ 表示它们的概率质量函数或密度函数，并用 $u = p/q$ 表示它们的*密度比*（density ratio）。

<!--en:d91be9ae-->
我们可以直接在代码中检验 :numref:`tab_mdl-point-mass-table` 的每一项。下一个代码单元将 $\delta_0$ 和 $\delta_d$ 表示为两点支撑集 $\{0, d\}$ 上的概率向量 $(1, 0)$ 与 $(0, 1)$，并按定义计算每种比较度量。其中三种定义将在本节给出，另两种将在下一节给出。

<!--en:ff87e4b2-->
## f-散度家族

<!--en:26ce30b4-->
在推广 KL 散度之前，我们先明确任何分布比较度量都应满足的最基本性质。随后，只需追问 KL 散度非负性证明真正用到了哪些要素，f-散度家族便自然浮现。

<!--en:82996d4e-->
### 散度与度量

<!--en:99ce8e45-->
最起码，“分布之间的距离”应当在两个分布重合时为零，在两者不同时严格为正。**散度**（divergence）就是具有这一性质的任意二元分布函数：

<!--en:9ecde5d7-->
除此之外别无要求。相比之下，像两个向量之间的欧氏距离 $\|\mathbf{x} - \mathbf{y}\|$（:numref:`sec_linear-algebra`）那样的**度量**（metric）还必须满足对称性 $D(P, Q) = D(Q, P)$ 和三角不等式 $D(P, R) \leq D(P, Q) + D(Q, R)$。KL 散度是一个散度：Gibbs 不等式（:numref:`sec_mdl-information_theory`）保证 $D_{\textrm{KL}}(P\|Q) \geq 0$，且仅当 $P = Q$ 时取等。不过它违反了两条度量公理，一对一元高斯分布立刻就能暴露这两处失效。正如我们在那一节算过的，两个高斯分布之间的 KL 散度为

<!--en:f9bd0b20-->
对 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(0, 4)$，该公式在一个方向给出 $D_{\textrm{KL}}(P\|Q) \approx 0.318$ 奈特，反方向给出 $D_{\textrm{KL}}(Q\|P) \approx 0.807$ 奈特，因此 KL 不对称。三角不等式的失效出于另一原因：取中心分别位于 $0$、$1$、$2$ 的三个单位方差高斯分布，公式对每对相邻分布给出 $D_{\textrm{KL}} = \tfrac{1}{2}$，对外侧一对却给出 $2$，而 $2 > \tfrac{1}{2} + \tfrac{1}{2}$。因为 KL 按均值距离的*平方*增长，它表现得更像平方欧氏距离，而非真正的长度。

<!--en:bc19e042-->
这两项“缺陷”都无需修补。最小化散度既不需要对称性也不需要三角不等式，而且 KL 的非对称性反而成为一项真正的建模选择（:numref:`sec_mdl-fwd-vs-rev-kl`）。不过，每当证明需要把从 $P$ 到 $Q$ 以及从 $Q$ 到 $R$ 的比较串联起来时，三角不等式就变得不可或缺。幸运的是，我们即将构造的家族中也包含真正的度量。

<!--en:77fa242b-->
### f-散度模板

<!--en:649f569c-->
正是 Gibbs 不等式让 KL 成为合法散度。我们来细看它的证明，因为共享同样两条性质的任何其他函数也都能定义出一个散度。

<!--en:f0c1afb4-->
首先，将 KL 改写为密度比 $u(x) = p(x)/q(x)$ 的函数在 $Q$ 下的期望：

<!--en:721b18fb-->
从这个视角看，KL 用 $Q$ 为每个结果加权，并通过函数 $u \log u$ 惩罚其密度比。我们在 :numref:`sec_mdl-information_theory` 的贯穿算例——离散分布对 $P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$——上检验该公式。此时密度比分别为 $u = 3$、$0.6$ 和 $\tfrac13$，权重为 $0.2$、$0.5$ 和 $0.3$：

<!--en:3220e14c-->
与我们先前算出的 KL 散度完全一致。

<!--en:e72e2b7f-->
其次，看非负性证明。在 :numref:`sec_mdl-information_theory` 中，我们在 $P$ 下对 $-\log(q/p)$ 应用了一次 Jensen 不等式。若改在 $Q$ 下对函数 $u \log u$ 运行同样的一步论证，只用到两个事实：该函数是凸的，且在 $u = 1$ 处为零。没有什么能阻止我们把 $u \log u$ 换成具备这两条性质的任意函数。设 $f : (0, \infty) \to \mathbb{R}$ 为满足 $f(1) = 0$ 的凸函数，并定义 $f(0) = \lim_{u \downarrow 0} f(u)$（可能为 $+\infty$）。暂且假设凡 $q(x) = 0$ 处均有 $p(x) = 0$（记作 $P \ll Q$），从而 $Q$ 下的期望能看到 $P$ 的全部支撑。$P$ 相对于 $Q$ 的 **f-散度**定义为 :cite:`Csiszar.1967`

<!--en:fb3f5742-->
逐点来看，比值 $u = p/q$ 度量 $P$ 相对于 $Q$ 对 $x$ 的高估或低估程度，而 $f$ 施加一个在 $u = 1$ 处归零的惩罚。我们称 $f$ 为*散度函数*（divergence function）。许多文献称它为散度的生成函数（generator），下面的代码也把这些函数存放在名为 `generators` 的字典中；但在正文中，我们把*生成器*一词留给产出样本的神经网络，以与 :numref:`sec_gan_objectives` 保持一致。

<!--en:4541be03-->
为了精确刻画散度何时为零，需要对凸性做一点温和加强：若存在过 $(1, 0)$ 的直线在其他各处都严格位于 $f$ 下方——即存在斜率 $c$ 使得对所有 $u \neq 1$ 有 $f(u) > c\,(u - 1)$——则称 $f$ *在 $1$ 处严格凸*。

<!--en:8e09e209-->
**命题（非负性）**。 *对任意满足 $f(1) = 0$ 的凸函数 $f$ 且 $P \ll Q$，有*

<!--en:1020c70b-->
*且若 $f$ 在 $1$ 处严格凸，则 $D_f(P\|Q) = 0$ 当且仅当 $P = Q$。*

<!--en:cf32a969-->
**证明**。 Jensen 不等式（:numref:`subsec_mdl-jensen`）表明对任意凸函数 $f$ 和随机变量 $U$ 有 $\mathbb{E}[f(U)] \geq f(\mathbb{E}[U])$。在 $x \sim Q$ 下对 $U = u(x)$ 应用该不等式。一切归结于一条恒等式：密度比在 $Q$ 下的平均值为 1，因为 $\mathbb{E}_Q[u] = \sum_x q(x)\, p(x)/q(x) = \sum_x p(x) = 1$。因此

<!--en:b1486db0-->
至于等号情形，取在 $1$ 以外严格位于 $f$ 下方的支撑直线 $c\,(u - 1)$。则 $D_f(P\|Q) \geq \mathbb{E}_Q[c\,(u - 1)] = 0$，差距正是 $f(u) - c\,(u - 1)$ 的期望，而该差值在凡 $u \neq 1$ 处均严格为正。因此 $D_f(P\|Q) = 0$ 迫使对每个 $q(x) > 0$ 的 $x$ 都有 $u(x) = 1$，即 $P = Q$。$\blacksquare$

<!--en:1950d86f-->
驱动上述证明的恒等式 $\mathbb{E}_Q[u] = 1$ 还有第二条我们将反复用到的便捷推论：给 $f$ 加上任意倍数 $c\,(u - 1)$ 都不改变任何散度，因为 $\mathbb{E}_Q[c\,(u - 1)] = 0$。例如，函数 $u \log u$ 与 $u \log u - u + 1$ 定义的是完全相同的 KL 散度。

<!--en:1c818a77-->
至此我们一直假定 $P \ll Q$，但开篇的点质量例子违反了这一条件。生成模型刚开始训练时也处于同样境地——其样本与数据占据互不相交的区域——因此我们必须将 $D_f$ 扩展到 $q$ 取零的情形。满足 $p(x) = q(x) = 0$ 的结果贡献为零；在 $p(x) = 0 < q(x)$ 处，按定义贡献为 $q(x)\, f(0)$；在 $q(x) = 0 < p(x)$ 处，密度比发散，因此我们将其贡献定义为 $q \downarrow 0$ 时 $q\, f(p/q)$ 的极限。令 $t = p/q$ 将其改写为 $p\, f(t)/t$，其极限为 $p(x)\, f'(\infty)$，其中 $f'(\infty) := \lim_{t \to \infty} f(t)/t$。对凸函数 $f$，割线斜率 $f(t)/t$ 与导数 $f'(t)$ 在无穷远处共享同一极限，这正是该记号的由来。$f(0)$ 或 $f'(\infty)$ 均可能为 $+\infty$。

<!--en:9704bf33-->
现在把这一规则应用到任意 $d \neq 0$ 的点质量 $\delta_0$ 与 $\delta_d$ 上。在 $x = 0$ 处有 $q = 0 < p = 1$，在 $x = d$ 处有 $p = 0 < q = 1$，因此

<!--en:f2fb3d0b-->
注意 $d$ 已从右端彻底消失。这揭示了比 :numref:`tab_mdl-point-mass-table` 本身强得多的结论：*每一个* f-散度在互不相交的支撑集上都是常数。它无法分辨擦肩而过与遥不可及，因此用它训练的模型从支撑集之间的距离中得不到任何梯度。对 KL 而言，$f(u) = u \log u$ 给出 $f(0) = 0$ 与 $f'(\infty) = \lim_{t \to \infty} \log t = \infty$，复现了 :numref:`tab_mdl-point-mass-table` 的第一行。一旦写出另外两行的散度函数，它们僵住的原因也随之揭晓。

<!--en:8092dc62-->
### 常见散度函数

<!--en:f622d520-->
:numref:`tab_mdl-f-div-generators` 的每一行对应一种 $f$ 的选择，:numref:`fig_mdl-f-div-generators` 并排画出了其中六条曲线。记录 $u = 1$ 处曲率的列 $f''(1)$ 将在下一小节扮演核心角色。

<!--en:707a8742-->
:常见散度函数。每一行给出一种散度的函数 $f$、它在 $u = 1$ 处的曲率、散度是否对称，以及它（或其平方根）是否为度量。

<!--en:8c37f10f-->
| 散度 | $f(u)$ | $f''(1)$ | 对称？ | 度量？ |

<!--en:efbacb76-->
| Kullback–Leibler（前向） | $u \log u$ | $1$ | 否 | 否 |

<!--en:e6d7146a-->
| 反向 KL | $-\log u$ | $1$ | 否 | 否 |

<!--en:e24bc821-->
| Pearson $\chi^2$ | $(u - 1)^2$ | $2$ | 否 | 否 |

<!--en:7ec89116-->
| 平方 Hellinger $d_{\mathrm{H}}^2$ | $(\sqrt{u} - 1)^2$ | $\tfrac12$ | 是 | $d_{\mathrm{H}}$ 是度量 |

<!--en:359cffef-->
| 全变差 | $\tfrac{1}{2}\lvert u - 1 \rvert$ | 无（尖角） | 是 | 是 |

<!--en:10b5f4f5-->
| Jensen–Shannon | $\tfrac{u}{2} \log u - \tfrac{u+1}{2} \log \tfrac{u+1}{2}$ | $\tfrac14$ | 是 | $\sqrt{\textrm{JS}}$ 是度量 |

<!--en:d71b73d7-->
| $\alpha$-散度（$\alpha \neq 0, 1$） | $\dfrac{u^\alpha-\alpha u+\alpha-1}{\alpha(\alpha-1)}$ | $1$ | 仅在 $\alpha = \tfrac{1}{2}$ | $\alpha = \tfrac{1}{2}$ 时平方根为度量 |

<!--en:a5fe3676-->
![六种散度函数，光滑曲线均减去 $f'(1)(u-1)$ 使其在 $u=1$ 处与零相切而不改变散度值。在 $u=1$ 附近，光滑曲线都是具有表中曲率 $1, 1, 2, \tfrac12, \tfrac14$ 的抛物线，而全变差则呈尖角。远离 $u=1$ 时它们对分歧的惩罚大相径庭：反向 KL 在 $u \to 0$ 时发散，KL 与 $\chi^2$ 超线性增长，而全变差仅线性增长。](../img/mdl-it-f-div-generators.svg)

<!--en:46af4513-->
**反向 KL** 采用 $f(u) = -\log u$，因为 $\mathbb{E}_Q[-\log(p/q)] = \mathbb{E}_Q[\log(q/p)] = D_{\textrm{KL}}(Q\|P)$。因此交换 KL 的两个参数无非是换了一个 $f$，两个方向得以并列在同一张表中。练习 :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`a 给出了交换任意 f-散度参数的通用配方。

<!--en:9dedb414-->
**全变差**（total variation）采用 $f(u) = \tfrac{1}{2}|u - 1|$，化简为 $\sum_x q(x)\, \tfrac12 |p(x)/q(x) - 1| = \tfrac{1}{2}\sum_x |p(x) - q(x)|$，记作 $\textrm{TV}(P, Q)$。它是概率向量间 $\ell_1$ 距离的一半；在贯穿分布对上，$\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.4$。我们将在 :numref:`sec_mdl-tv-pinsker` 剖析这个数字对区分 $P$ 与 $Q$ 意味着什么。在点质量上，其散度函数给出 $f(0) + f'(\infty) = \tfrac12 + \tfrac12 = 1$，解释了 :numref:`tab_mdl-point-mass-table` 的第三行。

<!--en:223f7b9d-->
**Pearson $\chi^2$ 散度**采用抛物线 $f(u) = (u - 1)^2$，给出 $\chi^2(P\|Q) = \sum_x q(x)\,\big(p(x)/q(x) - 1\big)^2 = \sum_x (p(x) - q(x))^2 / q(x)$。在贯穿分布对上，其值为 $0.16/0.2 + 0.04/0.5 + 0.04/0.3 = 1.0133$。注意在 $Q$ 较小处，失配权重有多重：仅第一个结果（$q = 0.2$）就贡献了总和中的 $0.8$。

<!--en:1f5b448a-->
**Jensen–Shannon 散度** :cite:`Lin.1991` 通过将两个分布都与它们的等权混合 $M = \tfrac{1}{2}(P + Q)$（质量函数记为 $m$）比较来对称化 KL：

<!--en:29f6f94c-->
由于凡 $P$ 或 $Q$ 有质量之处 $M$ 都有质量，比值 $p/m$ 与 $q/m$ 永不发散：$p/m = 2p/(p + q) \leq 2$，因此每一项 KL 至多为 $\log 2$。由此 JS 对称且有界，$0 \leq \textrm{JS}(P, Q) \leq \log 2$，且仅当 $P$ 与 $Q$ 支撑集互不相交（凡 $p > 0$ 处 $p/m = 2$）时触及上限 $\log 2$。令人惊叹的是，它的平方根是一个真正的度量 :cite:`Endres.Schindelin.2003`。将 :eqref:`eq_mdl-js-def` 改写为密度比 $u$ 的函数即得表中的散度函数（练习 :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`c），它满足 $f(0) = f'(\infty) = \tfrac12 \log 2$，两者之和为 $\log 2$，正是 :numref:`tab_mdl-point-mass-table` 的第二行。至此，单条恒等式 $D_f(\delta_0\|\delta_d) = f(0) + f'(\infty)$ 已解释了全部三行僵住的度量。

<!--en:c956e313-->
**平方 Hellinger 散度**为 $d_{\mathrm{H}}^2(P, Q) = \sum_x \big(\sqrt{p(x)} - \sqrt{q(x)}\big)^2$。它的平方根 $d_{\mathrm{H}}$ 正是向量 $\sqrt{p}$ 与 $\sqrt{q}$ 之间的欧氏距离，这立刻保证 $d_{\mathrm{H}}$ 是一个度量（练习 :exref:`ex_mdl-divergences-distances-prove-that-total-variation`b）。

<!--en:b34e944d-->
表的最后一行是家族中的连续子族——**$\alpha$-散度** :cite:`Amari.2016`，由下式生成：

<!--en:f2e99370-->
对任意 $\alpha \neq 0, 1$，该函数为凸且满足 $f_\alpha(1) = 0$ 与曲率 $f_\alpha''(1) = 1$。当 $\alpha \to 1$ 时它趋于 $u\log u - u + 1$，当 $\alpha \to 0$ 时趋于 $-\log u + u - 1$。既然加上 $u - 1$ 的倍数不改变散度，两个极限分别还原出前向与反向 KL。在两者正中（$\alpha = \tfrac12$）我们得到 $2(\sqrt{u} - 1)^2$（两倍平方 Hellinger），而 $\alpha = 2$ 给出 $\chi^2$ 的一半。因此，单一参数 $\alpha$ 从反向 KL 经 Hellinger 平滑插值到前向 KL 直至 $\chi^2$（练习 :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d 将这一家族与 Rényi 散度相连）。

<!--en:1a4a0959-->
我们在贯穿分布对的两种参数顺序上计算前六行。KL 应打印 $0.396$ 和 $0.365$ 奈特，与 :numref:`sec_mdl-information_theory` 一致，而 TV 与 $\chi^2(P\|Q)$ 应与上面的手算结果吻合。

<!--en:c4634e5f-->
不出所料，KL 一行不对称，而反向 KL 一行正是 KL 一行交换两列的结果。$\chi^2$ 一行同样不对称（$1.0133$ 对 $0.8000$）。相比之下，平方 Hellinger（$0.1862$）、TV（$0.4$）与 JS 对称，且 JS 为 $0.0911$ 奈特，远低于上限 $\log 2 \approx 0.693$。六种散度审视同一对分布，返回的数值跨越了一个数量级（从 $0.09$ 到 $1.01$）。然而如果把 KL 乘以 $2$、平方 Hellinger 乘以 $4$、JS 乘以 $8$，三个缩放后的数值分别是 $0.79$、$0.74$ 和 $0.73$。三个截然不同的密度比函数为何近乎一致？因子 $2$、$4$、$8$ 又是从哪里来的？

<!--en:148febe2-->
### 局部二次近似

<!--en:8e6b00c9-->
:numref:`fig_mdl-f-div-generators` 中的曲线在远离 $u = 1$ 时表现迥异，但在 $u = 1$ 附近却在相差常数倍的意义下坍缩为同一个函数——这或许是整个家族最令人称奇的性质。本节后续内容不依赖本小节，初读时可以跳过。

<!--en:fe3da86a-->
因为加上线性项 $c\,(u - 1)$ 不改变任何散度，无论函数值 $f(1) = 0$ 还是斜率 $f'(1)$ 都不影响 $D_f$。区分不同光滑散度函数的第一个特征是它的曲率 $f''(1)$。在 $u = 1$ 附近，每个光滑 $f$ 都像抛物线 $\tfrac12 f''(1)(u - 1)^2$，而 $(u - 1)^2$ 在 $Q$ 下的期望正是 $\chi^2$ 散度 $\mathbb{E}_Q[(u - 1)^2] = \sum_x (p(x) - q(x))^2/q(x)$。令 $r = \max_x |u(x) - 1|$ 度量密度比偏离 $1$ 的最大程度。

<!--en:ac01e00d-->
**命题（局部二次近似）**。 *设 $P \ll Q$，$0 < r < 1$，$f$ 在 $[1 - r, 1 + r]$ 上三阶可微且 $|f'''| \leq B$，并且对每个 $q(x) > 0$ 的 $x$ 有 $|u(x) - 1| \leq r$。则*

<!--en:232b9793-->
**证明**。 因 $f(1) = 0$，带余项的 泰勒定理给出 $f(u) = f'(1)(u - 1) + \tfrac12 f''(1)(u - 1)^2 + R(u)$，其中 $|R(u)| \leq B |u - 1|^3 / 6$。逐项取 $\mathbb{E}_Q$：线性项因 $\mathbb{E}_Q[u - 1] = 0$ 归零，消除了不同 $f$ 之间唯一的一阶差异；二次项变为 $\tfrac12 f''(1)\, \chi^2(P\|Q)$；余项满足 $\mathbb{E}_Q|R| \leq \tfrac{B}{6}\,\mathbb{E}_Q|u - 1|^3 \leq \tfrac{B r}{6}\, \mathbb{E}_Q(u - 1)^2 = \tfrac{B r}{6}\,\chi^2$。$\blacksquare$

<!--en:a96be2ff-->
简言之，$D_f \approx \tfrac12 f''(1)\, \chi^2$，相对误差正比于 $r$：只要 $P$ 接近 $Q$，所有光滑 f-散度都互为常数倍。我们刚才乘到 KL、平方 Hellinger 和 JS 上的因子 $2$、$4$、$8$ 正是 $2/f''(1)$，而三个乘积共同逼近的目标正是 $\chi^2(P\|Q) = 1.013$。在贯穿分布对上它们仍差了大约四分之一，这毫不意外：最大密度比为 $3$，即 $r = 2$，超出了命题的 $r < 1$ 假设。为了观察二次近似如何收紧，我们将 $P$ 沿线段 $P_t = Q + t\,(P - Q)$ 滑向 $Q$。这把每个 $u - 1$ 缩放 $t$ 倍，使 $r = 2t$。我们对四种光滑散度打印比值 $D_f(P_t\|Q) / \big(\tfrac12 f''(1)\, \chi^2(P_t\|Q)\big)$，它应当以正比于 $t$ 的速率收敛到 $1$。

<!--en:01412936-->
在 $t = 0.5$ 时，四种散度大约达到各自二次近似的 $75\%$ 到 $85\%$；在 $t = 0.1$ 时超过 $91\%$；在 $t = 0.01$ 时超过 $99\%$。最后两行间 $t$ 缩小十倍，各项差距也几乎缩小十倍，与命题中的线性因子 $r$ 一致。该界本身较为保守：对 $t = 0.1$ 处的 KL，有 $r = 0.2$ 与 $|f'''(u)| = 1/u^2 \leq 1/0.8^2$，允许约 $10\%$ 的相对误差，而实际差距仅有 $4\%$。对优化的实践启示十分直接：光滑 f-散度只有在分布相距较远时——即训练早期模型仍远离数据时——才会产生实质分歧。

<!--en:76c088bc-->
在参数族内部，这一共同的局部二次型由 :numref:`sec_mdl-maximum_likelihood` 中的 Fisher 信息矩阵 $\mathbf{I}(\boldsymbol{\theta}) = \mathbb{E}\big[\nabla_{\boldsymbol{\theta}} \log q_{\boldsymbol{\theta}}\, \nabla_{\boldsymbol{\theta}} \log q_{\boldsymbol{\theta}}^\top\big]$ 主导。对微小参数步长 $\mathbf{h}$，$q_{\boldsymbol{\theta} + \mathbf{h}}$ 与 $q_{\boldsymbol{\theta}}$ 的密度比展开为 $u \approx 1 + \mathbf{h}^\top \nabla_{\boldsymbol{\theta}} \log q_{\boldsymbol{\theta}}$。于是 $\chi^2(q_{\boldsymbol{\theta} + \mathbf{h}}\| q_{\boldsymbol{\theta}}) = \mathbb{E}[(u - 1)^2] \approx \mathbf{h}^\top \mathbf{I}(\boldsymbol{\theta})\, \mathbf{h}$，因此每个光滑 $D_f$ 在 $\mathbf{h} = \mathbf{0}$ 处的 海森矩阵都是 $f''(1)\, \mathbf{I}(\boldsymbol{\theta})$。:numref:`sec_mdl-adaptive-stochastic-methods` 中的自然梯度虽常以 KL 散度引出，但在任何光滑 f-散度下都会给出完全相同的更新。全变差是表中唯一例外：其散度函数在 $u = 1$ 处有尖角而无二阶导数，练习 :exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`b 将探讨这如何改变 $P$ 趋近 $Q$ 时的行为。

<!--en:6e2603a2-->
## 前向 KL 与反向 KL

<!--en:51e4536b-->
本书大多数模型背后的训练准则——最大似然——最小化以数据为第一个参数的 KL 散度；而变分推断最小化以模型为第一个参数的 KL 散度。两种顺序在 :numref:`tab_mdl-f-div-generators` 中各占一行，当我们将模型 $Q_{\boldsymbol{\theta}}$（密度为 $q_{\boldsymbol{\theta}}$）拟合到模型族之外的目标 $P$ 时，它们会把模型推向截然相反的方向：

<!--en:08c69487-->
* **前向 KL** $D_{\textrm{KL}}(P \,\|\, Q_{\boldsymbol{\theta}}) = \mathbb{E}_P[\log(p/q_{\boldsymbol{\theta}})]$ 在*真实分布*下取期望。只要在 $p(x) > 0$ 处 $q_{\boldsymbol{\theta}}(x) \to 0$，散度便发散。因此前向 KL 是*避零的*（zero-avoiding）或*覆盖众数的*（mode-covering）：模型必须铺展以覆盖数据的每一个众数（即 $p$ 集中的每个区域），哪怕这迫使它把概率质量洒向 $P$ 从未踏足的空白区域。

<!--en:00b76e57-->
* **反向 KL** $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \,\|\, P) = \mathbb{E}_{Q_{\boldsymbol{\theta}}}[\log(q_{\boldsymbol{\theta}}/p)]$ 在*模型*下取期望。此处模型在真实分布没有质量的区域放置质量会受到重罚，而被模型忽略的任何众数对目标函数贡献为零。因此反向 KL 是*强迫为零的*（zero-forcing）或*搜寻众数的*（mode-seeking）：模型会锁定目标分布中它能够较好解释的那一部分。

<!--en:32b740e5-->
实践中，方向的选择往往取决于我们实际能计算什么。前向 KL 需要来自 $P$ 的样本以及模型的密度，最小化它无非是最大似然：:numref:`subsec_mdl-nll-crossentropy` 表明平均负对数似然等于从经验分布到模型的交叉熵，与前向 KL 仅相差一个不依赖 $\boldsymbol{\theta}$ 的常数。反向 KL 需要来自模型的样本以及目标的密度，而且即便目标密度只在相差归一化常数的意义下已知也能工作。变分推断（:numref:`sec_mdl-latent-em-elbo`）正处于这一情形：其目标 $P$ 是归一化常数难以计算的后验分布，因此它在可处理的近似族 $Q_{\boldsymbol{\theta}}$ 上最小化 $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}}\|P)$。

<!--en:386d2ddd-->
然而，当双方都能提供样本与密度时，方向就成了真正的设计选择。从教师网络蒸馏出的学生网络[（:numref:`sec_lm_distillation`）]{.content-visible when-profile="staging"}，当教师在前时会铺展开以覆盖教师可能说出的一切，当学生在前时则会聚焦于教师最可能的输出。类似地，:numref:`sec_regularized` 中的 KL 惩罚将所学策略放在第一位，防止它涉足参考策略从不采取的动作。

<!--en:96ffbb83-->
若模型族包含 $P$，两个方向都会还原出 $P$。当模型*失配*（misspecified）时它们才分道扬镳，最清晰的例证是用单个高斯分布拟合双峰混合分布。对于前向 KL，甚至无需数值优化：由于前向 KL 等于常数减去 $\mathbb{E}_P[\log q(X)]$，其极小点就是用 $P$ 取代经验分布的最大似然高斯，而指数族中的最大似然直接匹配期望充分统计量（:numref:`subsec_mdl-moment-matching`）：只要方差有限，便有 $\mu^* = \mathbb{E}_P[X]$ 与 $(\sigma^*)^2 = \textrm{Var}_P(X)$。反向 KL 则没有这样的闭式解，且可能在每个众数附近各有一个局部极小点。

<!--en:1fdc9c50-->
对于双峰混合 $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$，我们可以事先算出前向拟合。其均值为 $0.7(-2) + 0.3(2) = -0.8$；其方差等于分量内方差加上分量间方差（对权重 $w_1$、$w_2$ 及间距 $\Delta$ 等于 $w_1 w_2 \Delta^2$），得 $0.36 + 0.7 \cdot 0.3 \cdot 4^2 = 3.72$。对于反向拟合，我们从两个起点——一次从原点，一次从较小众数附近——出发，对 $\boldsymbol{\theta} = (\mu, \log\sigma)$ 运行无导数优化器，并在网格上用数值求积计算每个 KL 散度。下一个代码单元为每种拟合报告均值、标准差以及两个方向的散度。

<!--en:29f0588e-->
前向拟合与我们的计算吻合：$\mu = -0.800$，$\sigma = 1.929 \approx \sqrt{3.72}$。它是一条横跨两个众数的宽阔钟形曲线，把大量概率质量铺在了 $P$ 几乎为零的中间山谷里。第一次反向拟合落在 $\mu = -1.998$、$\sigma = 0.603$：它紧贴主导分量，在次要分量上几乎不留任何质量。其反向 KL 为 $0.356$ 奈特，接近 $\log(1/0.7) \approx 0.357$，即把占 $70\%$ 的分量当成整个分布所付出的代价。从次要众数附近出发时，优化器转而停在 $\mu = +1.995$，反向 KL 为 $1.202$ 奈特，接近 $\log(1/0.3) \approx 1.204$。因此，变分近似究竟捕捉到哪个众数取决于初始化。

<!--en:25fee1af-->
因为反向 KL 在模型下取平均，模型未访问的任何众数都从未被检视。目标函数只注意到所选众数的权重是 $0.7$（或 $0.3$）而非 $1$。这正是变分后验向来低估不确定性的原因：此处反向拟合的标准差仅为 $0.60$，而目标分布的标准差是 $1.93$。

<!--en:9a119b4c-->
最后两列凸显了两种准则对同一模型的评价分歧有多剧烈。前向 KL（最大似然准则）给主导众数拟合开出 $5.98$ 奈特的罚单（超过宽拟合 $0.558$ 奈特的十倍），给次要众数拟合更是开出 $14.5$ 奈特。在这两种情形中，被丢弃的众数都落在模型均值六个多标准差之外，那里 $\log q$ 负得极深（练习 :exref:`ex_mdl-divergences-distances-mode-dropping`c）。反向 KL 对前两个拟合的排序恰好相反（$0.356$ 奈特对 $1.27$）：它无法容忍的是宽拟合把质量放进了众数之间的空谷。

<!--en:c75a036a-->
前面关于消失密度的边界规则在极限下刻画了这一对比。对前向 KL，$f(u) = u \log u$ 满足 $f'(\infty) = \infty$，因此在 $P$ 有正质量处放置零模型质量代价为无穷大，而 $f(0) = 0$ 意味着在 $P$ 为零处放置模型质量不产生任何边界惩罚。对反向 KL（$f(u) = -\log u$），这两个值恰好互换位置。

<!--en:e09bb560-->
## 全变差、Pinsker 不等式与数据处理

<!--en:0dfac395-->
单知道一个散度等于 $0.4$ 几乎说明不了什么，除非我们知道这个数字究竟提供了什么保证。对全变差而言，操作含义完全透明，而 Pinsker 不等式将这一含义的大部分传递给了 KL 散度。

<!--en:30ace03e-->
### 全变差

<!--en:5a0b84ce-->
散度函数 $\tfrac12|u - 1|$ 是 :numref:`tab_mdl-f-div-generators` 中最简单的一行：它只惩罚密度比偏离 $1$ 的绝对距离。它所定义的散度——$p$ 与 $q$ 之间 $\ell_1$ 距离的一半——具有第二种等价形式，使其数值立即可解。全变差是 $P$ 与 $Q$ 赋予任意事件 $A$ 的概率之差的最大值：

<!--en:b10f82d3-->
如果 $\textrm{TV}(P, Q) = 0.03$，那么无论什么事件，它在两个分布下的概率之差都不会超过三个百分点。上确界由 $P$ 比 $Q$ 更偏爱的结果集合 $A^\star = \{x : p(x) > q(x)\}$ 达到。为验证这一点，任取事件 $A$。则 $P(A) - Q(A) = \sum_{x \in A} (p(x) - q(x)) \leq \sum_{x \in A^\star} (p(x) - q(x))$，因为从 $A$ 切换到 $A^\star$ 只增加了非负项并去掉了非正项。由于 $\sum_x (p(x) - q(x)) = 0$，$p - q$ 的正部与负部总幅值相等，因此右端等于 $\tfrac12 \sum_x |p(x) - q(x)|$；同样的上界也适用于 $Q(A) - P(A)$。

<!--en:acf01501-->
在贯穿分布对上，$A^\star$ 仅包含第一个结果，给出 $\textrm{TV} = 0.6 - 0.2 = 0.4$，与先前一致。:numref:`fig_mdl-tv-area` 展示了两个连续密度的相同几何。全变差也是真正的度量：两种形式都显然对称，三角不等式则直接来自 $\ell_1$ 公式（练习 :exref:`ex_mdl-divergences-distances-prove-that-total-variation`a）。

<!--en:69f00d14-->
![两个等方差密度及其分歧区域。$p > q$ 的叶瓣与 $q > p$ 的叶瓣面积相等，这一共同面积就是全变差距离。达到上确界的事件为 $A^\star = \{p > q\}$，此处即交点左侧的半直线：在该区域猜 $P$、其余区域猜 $Q$ 是最优单样本检验。](../img/mdl-it-tv-area.svg)

<!--en:1bf64935-->
上确界形式赋予了 TV 具体的统计含义。想象把一个样本交给检验者，它以等概率 $\tfrac12$ 采自 $P$ 或 $Q$，要求判断是哪个分布生成了它。任何确定性检验都在样本落入某个区域 $A$ 时回答“$P$”，否则回答“$Q$”，其成功概率为

<!--en:64ad1ff1-->
等号在 $A = A^\star$ 处成立。每个检验都对应某个 $A$ 的这种形式（随机化检验只是对确定性检验取平均，不可能做得更好），因此即便是最佳检验者，胜率也至多比均匀抛硬币高出 $\textrm{TV}/2$。在贯穿分布对上，最优检验在第一个结果时回答“$P$”，正确率为 $70\%$。GAN 的判别器（试图分辨真实数据与生成样本）以及机器生成文本检测器都属于这类检验者，而全变差为它们凭单样本所能达到的准确率设定了硬上限。

<!--en:59b67f66-->
### Pinsker 不等式

<!--en:ea79c1e6-->
全变差界定一切统计检验，而 KL 散度通常是我们实践中能够计算或控制的量，因为神经网络损失建立在对数概率之上。Pinsker 不等式架起了两者之间的桥梁：很小的 KL 散度保证了任何检验都无法可靠区分 $P$ 与 $Q$。:numref:`sec_ppo` 中的策略信赖域就是经典例子：单调改进保证是用全变差证明的，实际执行却通过约束 KL 散度来实现。

<!--en:dd4919eb-->
**命题（Pinsker 不等式）**。 :cite:`Pinsker.1964,Csiszar.1967` *对有限或可数集合上的分布 $P$ 和 $Q$，有*

<!--en:660dbf0f-->
**证明**。 *步骤 1：两种结果。* 记 $\textrm{Ber}(a)$ 为正面概率为 $a$ 的硬币。对 $a \in [0, 1]$ 与 $b \in (0, 1)$，有 $D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = a \log\frac{a}{b} + (1-a) \log\frac{1-a}{1-b}$ 以及 $\textrm{TV}(\textrm{Ber}(a), \textrm{Ber}(b)) = |a - b|$。因此我们只需证明 $\rho(a) = D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) - 2(a - b)^2$ 非负。固定 $b$：显然 $\rho(b) = 0$，一阶导数 $\rho'(a) = \log\frac{a}{b} - \log\frac{1-a}{1-b} - 4(a - b)$ 在 $a = b$ 处也为零，而对 $0 < a < 1$ 二阶导数为

<!--en:b1a61d77-->
因为 $a(1-a) \leq \tfrac{1}{4}$。在 $a = b$ 处函数值与斜率皆为零的凸函数在 $(0, 1)$ 上处处非负，由连续性（连同 $0 \log 0 = 0$）在端点 $a = 0$ 与 $a = 1$ 处也成立。若 $b$ 为 $0$ 或 $1$，除非 $a = b$ 否则 KL 散度为无穷大，不等式显然成立。

<!--en:c929925d-->
*步骤 2：归约到两种结果。* 令 $A^\star = \{p > q\}$，记 $a = P(A^\star)$、$b = Q(A^\star)$，从而 $\textrm{TV}(P, Q) = a - b$。把 $A^\star$ 内的所有结果合并为一个桶、把 $A^\star$ 外的所有结果合并为另一个桶来粗化空间，只会*减小* KL 散度。这源于对数和不等式（log-sum inequality）：对非负数 $v_i$ 和 $w_i$，有

<!--en:08b6b7ed-->
它本身只需对 $t \mapsto t\log t$ 应用一次 Jensen 不等式即可得到。分别对 $A^\star$ 与其补集应用该不等式，得

<!--en:a186e1e1-->
整理即得 :eqref:`eq_mdl-pinsker`。$\blacksquare$

<!--en:2e33030b-->
在贯穿分布对上，Pinsker 不等式给出 $0.4 \leq \sqrt{0.396/2} = 0.445$，且我们可以手算追踪步骤 2。合并第二个与第三个结果将分布对坍缩为两枚硬币 $(0.6, 0.4)$ 与 $(0.2, 0.8)$：它们的 TV 距离保持 $0.4$，KL 散度从 $0.396$ 降至 $0.6 \log 3 + 0.4 \log \tfrac12 = 0.382$ 奈特，而步骤 1 再用 $2\,(0.4)^2 = 0.32$ 从下方界定之。

<!--en:9306d0fc-->
将偏置 $0.6$ 的硬币与均匀硬币比较时，KL 为 $0.6 \log 1.2 + 0.4 \log 0.8 = 0.0201$ 奈特，而 $2\,(0.1)^2 = 0.02$：对近乎相等的硬币，Pinsker 不等式几乎紧致。但关键的是不存在有用的逆命题：只要模型在单个罕见结果上取 $q = 0$，即便 TV 距离微乎其微，KL 依然无穷大。对于相距较远的分布，该界也会变得空洞，因为 TV 永不超过 $1$：相距 $50$ 的两个单位方差高斯分布满足 $\textrm{TV} \approx 1$，而 :eqref:`eq_mdl-dd-gaussian-kl` 给出 KL $= 50^2/2 = 1250$ 奈特。

<!--en:01d859ab-->
Pinsker 界在典型分布上有多紧？常数 $\tfrac12$ 还能再改进吗？为检验第一个问题，我们从单纯形上均匀采样 $10{,}000$ 对五结果随机分布；为检验第二个问题，我们让两枚硬币在 $a = b = \tfrac12$ 处彼此逼近——步骤 1 在那里二阶无损失，因此比值 $\textrm{TV}/\sqrt{\textrm{KL}/2}$ 应当一路攀升至 $1$。

<!--en:22062bea-->
散点图中的每一个点都落在曲线 $\sqrt{\textrm{KL}/2}$ 下方。中位数分布对位于该界约 $0.8$ 处，而 $10{,}000$ 对随机分布中最紧的一对距 $1$ 不到百分之几。一旦 $\textrm{KL} > 2$，曲线便升过 $1$，该界变得空洞。对近乎均匀的硬币，比值依次攀升过 $0.9899$、$0.9999$ 和 $0.999999$，证实常数 $\tfrac{1}{2}$ 无法再收紧（练习 :exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`c）。Pinsker 原始证明的常数较弱；紧致因子 $\tfrac{1}{2}$ 归功于 :citet:`Csiszar.1967`，以及独立证明它的 Kullback 与 Kemperman。

<!--en:092dab87-->
### 数据处理

<!--en:b40cdb54-->
特征提取器、量化器或任何其他后处理步骤，能否让两个分布更容易区分？在 Pinsker 的证明中，合并结果只会减小 KL，而 :numref:`subsec_mdl-kl-chain-rule` 的链式法则对丢弃变量对中的一个变量也展示了同样结论。同一原理适用于每一种 f-散度与每一种处理方式。*信道*（channel）$\kappa(y \mid x)$ 是将输入 $x$ 变换为输出 $y$ 的任意确定性或随机规则。让 $P$ 通过该信道产生输出分布 $(P\kappa)(y) = \sum_x \kappa(y \mid x)\, p(x)$，类似地让 $Q$ 通过信道产生 $Q\kappa$。

<!--en:34c174eb-->
**命题（f-散度的数据处理不等式）**。 *对有限或可数集合上的任意信道 $\kappa$、满足 $f(1) = 0$ 的凸函数 $f$ 以及 $P \ll Q$，有*

<!--en:d748665a-->
**证明**。 因 $\sum_y \kappa(y \mid x) = 1$，可将之展开为 $D_f(P\|Q) = \sum_y \sum_x \kappa(y \mid x)\, q(x)\, f\big(p(x)/q(x)\big)$。固定一个满足 $(Q\kappa)(y) > 0$ 的输出 $y$。归一化权重 $\kappa(y \mid x)\, q(x) / (Q\kappa)(y)$ 对 $x$ 求和为 1，在这些权重下对密度比 $p(x)/q(x)$ 取平均恰好得到 $(P\kappa)(y)/(Q\kappa)(y)$。因此对内层求和应用 Jensen 不等式，便从下方界定为 $(Q\kappa)(y)\, f\big((P\kappa)(y)/(Q\kappa)(y)\big)$，这正是 $D_f(P\kappa\|Q\kappa)$ 的第 $y$ 项。任何满足 $(Q\kappa)(y) = 0$ 的输出 $y$ 必然在凡 $q(x) > 0$ 处有 $\kappa(y \mid x) = 0$，从而 $(P\kappa)(y) = 0$，对两端均无贡献。对 $y$ 求和即证毕。$\blacksquare$

<!--en:05a11642-->
无论选取哪种散度函数，处理数据都绝不会让两个分布变得更易区分。在深度学习中，这一不等式常被反过来读：在所学特征、量化输出或数据的任何其他摘要上测得的散度，永远是原始输入之间散度的下界。Pinsker 证明中的合并结果不过是确定性信道 $x \mapsto \mathbf{1}(x \in A^\star)$。在贯穿分布对上，它把 KL 从 $0.396$ 降到 $0.382$，把 $\chi^2$ 从 $1.013$ 降到 $0.16/0.2 + 0.16/0.8 = 1$。KL 特例也是 :numref:`subsec_mdl-dpi` 中互信息数据处理不等式背后的引擎。

<!--en:32d6d2da-->
可逆变换在两个方向上都充当信道，从而迫使 :eqref:`eq_mdl-f-div-dpi` 取等号：每一种 f-散度都在重新标记结果或缩放坐标轴下保持不变。相比之下，:numref:`tab_mdl-point-mass-table` 的最后两行在缩放坐标轴时确实会变化。那些距离以放弃尺度不变性为代价，换取了对距离 $d$ 的几何敏感性。

<!--en:a8ffb947-->
## Fenchel 共轭与评判器界

<!--en:5fc56f42-->
假设我们有一个从分布 $Q$ 生成样本的生成网络，以及来自真实分布 $P$ 的样本数据集。两组样本都没有直接给出 :eqref:`eq_mdl-f-div-def` 所需的密度比 $p(x)/q(x)$。我们还能仅凭样本估计 $D_f$ 吗？事实证明，我们可以仅用 $P$ 和 $Q$ 下的期望从下方界定任意 f-散度，而这一对偶下界把任意散度都转化为了对抗训练目标。

<!--en:2be8bfb9-->
### 界的推导

<!--en:a3980efa-->
核心工具是 :numref:`subsec_mdl-convex-conjugate` 中的凸共轭。对凸函数 $f$，其共轭定义为

<!--en:fbcd0ec7-->
因此 $-f^*(t)$ 是 $f$ 的斜率为 $t$ 的切线的纵截距（:numref:`fig_mdl-f-gan-tangent-bound`）。对 $f(u) = u \log u$，上确界在 $\log u + 1 = t$ 处取得，得 $f^*(t) = e^{t-1}$。由于凸函数总位于其每一条切线的上方，我们得到 Fenchel–Young 不等式：

<!--en:feb71d18-->
等号在 $t$ 等于 $f$ 在 $u$ 处的斜率（即 $t = f'(u)$）时成立。

<!--en:44641f2d-->
![凸散度函数（此处为 $f(u)=u\log u$）是其所有切线的上包络。斜率为 $t$ 的切线纵截距为 $-f^*(t)$（此处为 $-e^{t-1}$）。保留单条切线给出 Fenchel–Young 下界，对斜率取上确界则还原 $f(u)$。将这一不等式逐点应用于密度比即得评判器界。](../img/mdl-it-f-gan-tangent-bound.svg)

<!--en:12dea593-->
现在在散度内部*逐点*应用 :eqref:`eq_mdl-fenchel-young`，让斜率随 $x$ 变化。具体而言，任取函数 $T(x)$（称为**评判器**，critic），并代入 $u = p(x)/q(x)$ 与 $t = T(x)$。

<!--en:432775c7-->
**命题（评判器界）**。 *设 $f$ 可微且为凸函数并满足 $f(1) = 0$，$P \ll Q$，$T$ 为任意满足 $\mathbb{E}_P|T| < \infty$ 与 $\mathbb{E}_Q|f^*(T)| < \infty$ 的评判器。则*

<!--en:f2057d1b-->
*此外，右端对所有评判器的上确界等于 $D_f(P\|Q)$，并在 $T^\star$ 有限之处由 $T^\star(x) = f'\big(p(x)/q(x)\big)$ 达到* :cite:`Nguyen.Wainwright.Jordan.2010,Nowozin.Cseke.Tomioka.2016`。

<!--en:95e83cc5-->
**证明**。 将 :eqref:`eq_mdl-fenchel-young` 在 $u = p(x)/q(x)$、$t = T(x)$ 处两边同乘以 $q(x) \geq 0$：

<!--en:275c6a9f-->
对 $x$ 求和（或积分）即得 :eqref:`eq_mdl-f-gan-bound`。由于 Fenchel–Young 不等式在 $t = f'(u)$ 处取等，选取 $T^\star(x) = f'(p(x)/q(x))$ 使不等式在每个 $x$ 处都化为等式，从而在期望意义下也取等。$\blacksquare$

<!--en:7684a090-->
:eqref:`eq_mdl-f-gan-bound` 右端的两项都只是简单的期望——$T$ 在真实数据上的期望与 $f^*(T)$ 在生成样本上的期望——完全不需要显式密度。因此我们可以将 $T$ 参数化为神经网络，在小批量上训练它以最大化该下界。对 KL 散度而言，该界写作对任意评判器 $T$ 均有 $D_{\textrm{KL}}(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T - 1}]$。:citet:`Nowozin.Cseke.Tomioka.2016` 提出的 **f-GAN**（:eqref:`eq_mdl-f-gan-bound` 也因此称为 f-GAN 界）将这一变分形式转化为双人博弈：评判器最大化该界以逼近散度，而生成 $Q$ 的生成器最小化该界。:numref:`sec_gan_objectives` 实现并训练了这类网络对。

<!--en:0bcb2e8f-->
### 原始 GAN

<!--en:b0362136-->
:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 的原始 GAN 在选取 $f(u) = u\log u - (u+1)\log(u+1)$ 时自然落入这一框架。它在 $t < 0$ 上的凸共轭为 $f^*(t) = -\log(1 - e^t)$。若将评判器写作判别器 $D(x) \in (0, 1)$ 的对数（令 $T = \log D$），评判器界便化为熟悉的二元交叉熵博弈：

<!--en:1812c35f-->
最优评判器 $T^\star = f'(p/q) = \log\big(p/(p+q)\big)$ 对应贝叶斯最优判别器 $D^\star = p/(p + q)$。对照 :numref:`tab_mdl-f-div-generators` 中的 Jensen–Shannon 散度函数 $f_{\textrm{JS}}$，我们发现 $f(u) = 2 f_{\textrm{JS}}(u) - (u - 1)\log 2 - \log 4$：两倍的 Jensen–Shannon 函数，加上关于 $u - 1$ 的线性项（不改变任何散度）以及常数 $f(1) = -\log 4$（只平移数值）。因此在 $D^\star$ 处，极小极大博弈达到 $2\,\textrm{JS}(P, Q) - \log 4$，在贯穿分布对上等于 $2(0.0911) - 1.386 = -1.204$。

<!--en:a7be20cc-->
### 界的局限

<!--en:70bec6aa-->
实践中，评判器界会遇到两条局限，我们可以直接度量第一条。由于该界仅在 $T^\star$ 处紧致，训练不足的评判器报告的值会小于真实散度。让我们观察评判器在训练过程中如何弥合这一差距。

<!--en:5211c233-->
在离散贯穿分布对上，期望只是简单求和，评判器只是由三个数（每个结果一个）组成的向量。以 $\chi^2$ 散度为例，其 $f(u) = (u-1)^2$，共轭 $f^*(t) = t + t^2/4$，最优评判器 $T^\star = 2(p/q - 1)$。（这里共轭对全体实数 $u$ 取上确界；练习 :exref:`ex_mdl-divergences-distances-derive-convex-conjugate`a 推导了它并检验这在 $T^\star$ 处没有任何损失。）从 $T = 0$（界为 $0$）出发，我们对下界执行步长为 $1$ 的梯度上升，其关于 $T(x)$ 的导数为 $p(x) - q(x)\,\big(1 + T(x)/2\big)$。由命题可知，上升过程必然从下方攀升逼近 $\chi^2(P\|Q) = 1.0133$。作为合理性检验，最后一行还评估了一个方向正确却过冲两倍的过度自信评判器 $2T^\star$。

<!--en:c1300424-->
五步之后，评判器在 $1.01$ 中只证出了 $0.70$（约占真实散度的 $70\%$）；十步后达到 $90\%$，二十步后达到 $99\%$。在整个过程中，该界从未超过真实值。就连过度自信的评判器 $2T^\star$ 也只报告零，丝毫不比未训练的评判器强。在精确期望下，任何对抗散度估计都是低估，而且数值本身从不透露究竟漏掉了多少。当期望被有限样本平均替代时，它仅在未用于训练评判器的新样本上（在期望意义下）仍构成有效下界。

<!--en:1edf7ce9-->
梯度更新还揭示了漏掉的散度藏在哪里。由于 $T(x)$ 的移动速率正比于 $q(x)$，评判器在模型样本最稀少的地方学得最慢。在贯穿分布对上，那正是密度比最大、绝大部分散度所在的第一个结果（练习 :exref:`ex_mdl-divergences-distances-derive-convex-conjugate`b）。

<!--en:bf99148e-->
第二条局限从评判器的视角把我们带回互不相交的支撑集。将 $T^\star = f'(p/q)$ 形式地推广到 $P \ll Q$ 假设之外，密度比在数据支撑集上为 $\infty$、在模型支撑集上为 $0$，因此 $T^\star$ 在一侧取常数 $f'(\infty)$，在另一侧取常数 $f'(0)$。因为生成器利用评判器在自身样本处的梯度来更新参数，一个在模型样本处局部为常数的评判器给出零梯度，生成器得不到任何指引它该往哪边移动的信号。

<!--en:9880b201-->
两条局限同出一源：密度比 $p/q$。有限样本从不直接交给我们 $p/q$，而且一旦支撑集分离，密度比便坍缩为 $0$ 或 $\infty$，抹去两个分布相距多远的一切痕迹。在 :numref:`sec_mdl-test-functions-transport` 中，我们将转向完全不依赖密度比的比较度量。

<!--en:30ac03ff-->
## 小结

<!--en:84115fb8-->
KL 散度是一个宽广家族中的一员：f-散度在 $Q$ 下对密度比 $p/q$ 的某个凸函数取平均。Jensen 不等式保证了所有成员的非负性；当 $P$ 与 $Q$ 彼此接近时，所有光滑成员在相差曲率 $f''(1)$ 的意义下一致；且任何数据后处理都不能增大任何 f-散度。选择 KL 的方向是一项建模决策：前向 KL（最大似然）铺展以覆盖所有众数，而反向 KL（变分推断）可能锁定单一众数。在操作意义上，区分 $P$ 与 $Q$ 的最优单样本检验成功概率为 $\tfrac12(1 + \textrm{TV})$，而 Pinsker 不等式用 $\sqrt{D_{\textrm{KL}}/2}$ 界定 TV。借助凸共轭，任意评判器都能仅通过 $P$ 与 $Q$ 下的期望从下方界定 $D_f$，这正是对抗训练从样本估计散度的方式。然而该家族的每个成员都共享密度比的同一盲区：在互不相交的支撑集上，无论支撑集相距远近，$D_f$ 都僵死在常数 $f(0) + f'(\infty)$。

<!--en:2294243a-->
## 练习

<!--en:27ef4aef-->
1. **散度函数与参数顺序**。 :numref:`tab_mdl-f-div-generators` 的每一行对应模板 :eqref:`eq_mdl-f-div-def` 中 $f$ 的一种选择。
    1. 对散度函数 $f$，定义 $f^\diamond(u) = u\, f(1/u)$。证明 $f^\diamond$ 是凸函数且满足 $f^\diamond(1) = 0$，并且 $D_f(Q\|P) = D_{f^\diamond}(P\|Q)$。计算 KL 函数 $u \log u$ 与 $\chi^2$ 函数 $(u - 1)^2$ 对应的 $f^\diamond$，并将后者定义的散度写成对 $x$ 的求和形式。
    1. 给 $f$ 加上 $c\,(u - 1)$ 不改变散度。证明只要存在常数 $c$ 使得 $f^\diamond(u) = f(u) + c\,(u - 1)$，$D_f$ 就是对称的。对 :numref:`tab_mdl-f-div-generators` 中标记为对称的各行检验该条件，并证明函数 :eqref:`eq_mdl-alpha-generator` 满足 $D_{f_\alpha}(Q\|P) = D_{f_{1-\alpha}}(P\|Q)$。利用该恒等式确认 $\alpha$-散度一行在“对称？”列中的结论。
    1. 将 :eqref:`eq_mdl-js-def` 按密度比 $u = p/q$ 展开，还原 :numref:`tab_mdl-f-div-generators` 中的 Jensen–Shannon 函数。
    1. *Rényi 散度。* 对 $\alpha > 0$ 且 $\alpha \neq 1$，定义 $D_\alpha(P\|Q) = \frac{1}{\alpha - 1} \log \sum_x p(x)^\alpha\, q(x)^{1-\alpha}$ :cite:`Renyi.1961`。证明 $\sum_x p^\alpha q^{1-\alpha} = 1 + \alpha(\alpha - 1)\, D_{f_\alpha}(P\|Q)$，且 $D_\alpha$ 是 $D_{f_\alpha}$ 的递增函数。由此推出 $D_\alpha \geq 0$，且 $D_\alpha$ 满足数据处理不等式（:eqref:`eq_mdl-f-div-dpi`）。求 $\lim_{\alpha \to 0} D_\alpha(P\|Q)$，并解释为何只要 $p$ 与 $q$ 在相同结果上为正它就等于 $0$。为什么 Rényi 家族在 $\alpha \to 0$ 时*没有*趋向反向 KL，而 $D_{f_\alpha}$ 却趋向反向 KL？
   :exlabel:`ex_mdl-divergences-distances-recover-kl-reverse-kl`

<!--en:92bd821f-->
1. **散度中的度量**。 :numref:`tab_mdl-f-div-generators` 最后一列记录了哪些散度是度量。
    1. 从半 $\ell_1$ 形式证明 TV 的三角不等式。
    1. 证明 Hellinger 距离 $d_{\mathrm{H}} = \sqrt{d_{\mathrm{H}}^2}$ 是向量 $\big(\sqrt{p(x)}\big)_x$ 与 $\big(\sqrt{q(x)}\big)_x$ 之间的欧氏距离，从而 $d_{\mathrm{H}}$ 是度量。找出两结果上的三个分布，使 $d_{\mathrm{H}}^2$ 与 JS 同时违反三角不等式。
   :exlabel:`ex_mdl-divergences-distances-prove-that-total-variation`

<!--en:495d33d7-->
1. **丢弃众数的代价**。 模型 $Q$ 漏掉了数据分布 $P$ 的一部分。
    1. 设 $P = (1 - w)\, Q + w R$（$0 < w < 1$），其中 $R$ 分布在 $Q$ 赋予零概率的集合上。将 $D_{\textrm{KL}}(P\|Q)$、$D_{\textrm{KL}}(Q\|P)$、$\textrm{TV}(P, Q)$ 与 $d_{\mathrm{H}}^2(P, Q)$ 计算为 $w$ 的函数。哪个方向的 KL 惩罚了缺失的质量？当 $w \to 0$ 时，各有限散度如何表现？
    1. 现在设 $P = w_1 \mathcal{N}(m_1, s^2) + w_2 \mathcal{N}(m_2, s^2)$，间距 $\Delta = |m_2 - m_1|$，且模型 $Q = \mathcal{N}(m_1, s^2)$ 只保留第一个分量。证明对一切 $\Delta$ 均有 $D_{\textrm{KL}}(Q\|P) \leq \log(1/w_1)$，在极限 $\Delta \to \infty$ 时取等，并将该极限与 (a) 联系起来。用这一上界解释高斯拟合混合分布实验打印出的两个反向 KL 值 $0.356$ 与 $1.202$ 奈特。
    1. 假定两个分量相距甚远，以致几乎每个 $x$ 在至多一个分量下具有不可忽略的密度。证明 $D_{\textrm{KL}}(P\|Q) \approx w_2 \Delta^2 / (2 s^2) + w_1 \log w_1 + w_2 \log w_2$。在该实验的混合分布上计算这一近似，并用 `kl(log_p(x), log_q(x, [-2.0, np.log(0.6)]), x)` 检验。实验在前向 KL 列中打印了两个可供对照的值：反向 KL 拟合处的 $5.981$ 奈特（其参数 $(-1.998, 0.603)$ 与 $(-2, 0.6)$ 略有差异）以及前向拟合处的 $0.558$ 奈特。
   :exlabel:`ex_mdl-divergences-distances-mode-dropping`

<!--en:32ff2231-->
1. **局部二次区域**。 命题 :eqref:`eq_mdl-f-div-local` 界定了 $D_f$ 与 $\tfrac12 f''(1)\, \chi^2$ 之间的差距。
    1. :numref:`sec_mdl-information_theory` 的练习 :exref:`ex_mdl-information-theory-gaussian-kl`b 找出了高斯 KL 散度两个方向首次出现差异的阶数。KL 与反向 KL 函数的哪项性质解释了这一阶数？将证明中的 泰勒展开多推进一步，证明局部二次实验打印的比值为 $1 + c\, t\, f'''(1)/f''(1) + O(t^2)$，其中 $c = \mathbb{E}_Q[(u - 1)^3] / \big(3 \chi^2(P\|Q)\big)$（对贯穿分布对约为 $0.49$）。计算四个函数的 $f'''(1)/f''(1)$。为什么反向 KL 在 $t = 0.01$ 处的差距是 KL 的两倍？为什么平方 Hellinger 与 JS 在那里打印出相同数值？
    1. 全变差函数 $\tfrac{1}{2}|u - 1|$ 在 $1$ 处没有二阶导数。令 $P_t = Q + t\,(P - Q)$（$t \in (0, 1]$）。$\textrm{TV}(P_t, Q)$ 与 $\chi^2(P_t\|Q)$ 分别如何随 $t$ 缩放？据此解释为何 Pinsker 不等式（:eqref:`eq_mdl-pinsker`）用 KL 的平方根而非 KL 的常数倍来界定 TV。
    1. 设 $P$ 与 $Q$ 是正面概率为 $b$ 与 $b + \delta$ 的硬币。用该命题证明 $D_{\textrm{KL}}(P\|Q) = \delta^2 / \big(2 b (1 - b)\big) + O(\delta^3)$。:numref:`sec_mdl-coding-compression` 的练习 :exref:`ex_mdl-information-theory-two-part-coin`a 直接从 伯努利 KL 散度得到了同一展开。因子 $1/\big(b(1-b)\big)$ 正是硬币的 Fisher 信息（:numref:`sec_mdl-maximum_likelihood`）。求 $\delta \to 0$ 时 $\textrm{TV}/\sqrt{D_{\textrm{KL}}/2}$ 的极限，以及在此极限下使 Pinsker 不等式取紧的 $b$ 值。Pinsker 不等式之后的硬币实验取 $b = \tfrac{1}{2}$，并在 $\delta = 10^{-3}$ 处打印出比值 $0.999999$。为何该比值以 $\delta^2$ 而非 $\delta$ 的速率逼近 $1$？
   :exlabel:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`

<!--en:16f7f244-->
1. **Hellinger 界与假设检验**。 ● 一旦 $D_{\textrm{KL}} > 2$，Pinsker 不等式便变得空洞。令 $\textrm{BC}(P, Q) = \sum_x \sqrt{p(x) q(x)} = 1 - \tfrac{1}{2} d_{\mathrm{H}}^2(P, Q)$ 为 Bhattacharyya 系数。
    1. 利用 $|p - q| = |\sqrt{p} - \sqrt{q}|\,(\sqrt{p} + \sqrt{q})$，证明 $\tfrac{1}{2} d_{\mathrm{H}}^2(P, Q) \leq \textrm{TV}(P, Q)$。
    1. 利用 :numref:`sec_mdl-geometry-linear-algebraic-ops` 的 柯西–施瓦茨不等式，证明 $\textrm{TV}(P, Q) \leq d_{\mathrm{H}}(P, Q) \sqrt{1 - \tfrac{1}{4} d_{\mathrm{H}}^2(P, Q)}$，并将其改写为 $\textrm{TV}^2 \leq 1 - \textrm{BC}^2$。
    1. 利用 Jensen 不等式证明 $\textrm{BC}(P, Q) \geq e^{-D_{\textrm{KL}}(P\|Q)/2}$，进而推出 Bretagnolle–Huber 不等式 $\textrm{TV}(P, Q) \leq \sqrt{1 - e^{-D_{\textrm{KL}}(P\|Q)}}$ :cite:`Bretagnolle.Huber.1978,Canonne.2022`。在 $D_{\textrm{KL}}$ 取哪些值时，它比 :eqref:`eq_mdl-pinsker` 更紧？
    1. 某检验以各自 $\tfrac{1}{2}$ 的概率看到 $n$ 个全部采自 $P$ 或全部采自 $Q$ 的独立样本。结合 (c) 与 :numref:`subsec_mdl-kl-chain-rule` 中 KL 在独立样本上的可加性，证明任何检验的出错概率至少为 $\tfrac{1}{4} e^{-n D_{\textrm{KL}}(P\|Q)}$。要使出错概率不超过 $\eta$ 至少需要多少样本？为什么 Pinsker 不等式无法给出这种界？
   :exlabel:`ex_mdl-divergences-distances-hellinger-bretagnolle-huber`

<!--en:984b47c7-->
1. **共轭与评判器**。 评判器界 :eqref:`eq_mdl-f-gan-bound` 需要散度函数的共轭 $f^*$。
    1. 在 $u \in \mathbb{R}$ 上取上确界，推导 $\chi^2$ 函数 $f(u) = (u - 1)^2$ 的共轭 $f^*(t) = t + t^2/4$ 及其最优评判器 $T^\star = 2(p/q - 1)$。再在函数定义域 $u \in (0, \infty)$ 上重做计算，证明上确界在 $t \geq -2$ 时为 $t + t^2/4$，在 $t \leq -2$ 时为 $-1$。
    1. 采用 $\mathbb{R}$-共轭。证明对任意评判器 $T$，$\chi^2(P\|Q)$ 与该界之间的差距等于 $\tfrac{1}{4} \mathbb{E}_Q\big[(T - T^\star)^2\big]$。由此推出缩放评判器 $T = c\,T^\star$ 证明的下界为 $\chi^2(P\|Q)\,(2c - c^2)$，从而解释实验为 $2T^\star$ 打印的数值。证明实验中的一步梯度上升将 $T(x) - T^\star(x)$ 乘以 $1 - q(x)/2$。十步之后，贯穿分布对中的哪个结果占了绝大部分差距，原因何在？哪些步长能使上升收敛？
    1. 在 $u \in (0, \infty)$ 上计算全变差函数 $f(u) = \tfrac{1}{2}|u - 1|$ 的共轭。证明取值在 $[-\tfrac{1}{2}, \tfrac{1}{2}]$ 的评判器足以最大化该界，从而得出 $\textrm{TV}(P, Q) = \sup_g \big(\mathbb{E}_P[g] - \mathbb{E}_Q[g]\big)$（上确界遍及所有满足 $|g| \leq \tfrac{1}{2}$ 的函数 $g$），这正是 :numref:`sec_mdl-ipm-mmd` 所研究的一类上确界。哪个 $g$ 达到该上确界？
   :exlabel:`ex_mdl-divergences-distances-derive-convex-conjugate`

<!--en:4d617747-->
[讨论](https://d2l.discourse.group/t/36835)

<!--en:6ca3bb72-->
f-散度与变分对偶<br>**密度比 · 前向与反向 KL · 全变差 · Pinsker 不等式 · Fenchel 对偶 · f-GAN**

<!--en:de78093a-->
::: {.slide title="为什么互不相交的支撑集会摧毁密度比损失"}

<!--en:874e7af4-->
[动机：点质量诊断]{.kicker}

<!--en:66714233-->
比较相距 $d > 0$ 的两个点质量 $P = \delta_0$ 与 $Q = \delta_d$：

<!--en:1ff9c940-->
- **僵住的 $f$-散度（$u = p/q$）**：对一切 $d > 0$，$D_{\textrm{KL}} = \infty$、$\textrm{JS} = \log 2 \approx 0.693$、$\textrm{TV} = 1.000$，提供的将 $Q$ 拉向 $P$ 的**梯度为零**。

<!--en:156175fd-->
- **感知几何的度量**：RBF $\textrm{MMD}^2 = 2(1 - e^{-d^2/(2\ell^2)})$ 提供局部梯度，而 Wasserstein $W_1(\delta_0, \delta_d) = |d|$ 在所有距离上提供单位梯度 $\pm 1$。

<!--en:1afc5b3a-->
::: {.slide title="在代码中检验点质量诊断"}

<!--en:def310aa-->
[互不相交原子上的五种比较]{.kicker}

<!--en:674cc3ca-->
将 $\delta_0$ 和 $\delta_d$ 表示为原子 $\{0, d\}$ 上的概率向量 $(1, 0)$ 与 $(0, 1)$ 即可直接复现该表：

<!--en:11386146-->
- 本节研究密度比家族（**$f$-散度**）以回答三个问题：(1) 前向与反向 KL 在失配模型上有何差异；(2) 全变差与 Pinsker 不等式对统计检验器能提供什么保证；(3) 凸对偶如何通过评判器网络仅凭样本估计任意 $D_f$。

<!--en:c537fa59-->
::: {.slide title="散度与真正的概率度量"}

<!--en:ae07c4b9-->
[数学基础]{.kicker}

<!--en:5a717e83-->
- **散度公理**：$D(P, Q) \ge 0$ 且 $D(P, Q) = 0 \iff P = Q$。

<!--en:63dc5846-->
- **真正度量公理**：还要求对称性 $D(P, Q) = D(Q, P)$ 与三角不等式 $D(P, R) \le D(P, Q) + D(Q, R)$（TV、$d_{\mathrm{H}}$、$\sqrt{\textrm{JS}}$、MMD、$W_1, W_2$ 均满足）。

<!--en:6b2741b1-->
- **为何 KL 不是度量**：不对称（在 $\mathcal{N}(0,1)$ 对 $\mathcal{N}(0,4)$ 上为 $0.318 \neq 0.807$）且像*平方*距离 $\tfrac12(\mu_1 - \mu_2)^2$，违反三角不等式（$2 > \tfrac12 + \tfrac12$）。

<!--en:52cdf097-->
::: {.slide title="f-散度模板与非负性"}

<!--en:ff368488-->
[统一密度比散度]{.kicker}

<!--en:de2eafc9-->
将 KL 散度改写为 $\mathbb{E}_{x \sim Q}[u(x)\log u(x)]$（其中 $u(x) = p(x)/q(x)$ 为密度比）揭示了一个通用模板：将 $u \log u$ 替换为任意满足 $f(1) = 0$ 的凸函数 $f : (0, \infty) \to \mathbb{R}$（假定 $P \ll Q$）：

<!--en:64cc3cae-->
- **一行非负性证明（Jensen 不等式）**：因为密度比在 $Q$ 下平均为 $1$（$\mathbb{E}_Q[u] = \sum_x q(x)\frac{p(x)}{q(x)} = \sum_x p(x) = 1$），$f$ 的凸性立刻给出：
  $$D_f(P \| Q) = \mathbb{E}_Q[f(u)] \ge f(\mathbb{E}_Q[u]) = f(1) = 0$$

<!--en:85d021bd-->
- **严格正性与仿射不变性**：若 $f$ 在 $u = 1$ 处严格凸（对所有 $u \neq 1$ 有 $f(u) > c(u-1)$），则处处有 $D_f(P \| Q) = 0 \iff u(x) = 1$（$P = Q$）。此外，给 $f(u)$ 加上 $c(u - 1)$ 不改变任何散度，因为 $\mathbb{E}_Q[c(u - 1)] = 0$。

<!--en:21402485-->
::: {.slide title="常见散度函数及其性质"}

<!--en:27cec8d8-->
[f-散度目录]{.kicker}

<!--en:83882999-->
- **非对称生成函数**：前向 KL（$u\log u$，$f''(1)=1$）、反向 KL（$-\log u$，$f''(1)=1$）与 Pearson $\chi^2$（$(u-1)^2$，$f''(1)=2$）。

<!--en:359a5925-->
- **对称与度量生成函数**：平方 Hellinger（$(\sqrt{u}-1)^2$，$f''(1)=1/2$）、Jensen–Shannon（$f''(1)=1/4$，$\sqrt{\textrm{JS}} \le \sqrt{\log 2}$）与全变差（$\tfrac12|u-1|$，在 $u=1$ 处呈 V 形尖角）。

<!--en:3f9b0b7f-->
::: {.slide title="u = 1 附近散度生成函数的几何"}

<!--en:5bbf20c8-->
[比较惩罚形状]{.kicker}

<!--en:a6633afd-->
将每条光滑生成函数减去 $f'(1)(u - 1)$ 使其都在 $u = 1$ 处与零相切，可见它们局部一致却在尾部大相径庭：

<!--en:e991c21f-->
- **$u = 1$ 附近（局部一致）**：每条光滑曲线都是抛物线 $\tfrac12 f''(1)(u - 1)^2$，而全变差呈 V 形尖角。

<!--en:b0be3128-->
- **$u \to 0$ 时（$p \ll q$，模型在空白区放质量）**：反向 KL（$-\log u$）发散到 $+\infty$，重罚虚假的模型众数。

<!--en:e81cf494-->
- **$u \to \infty$ 时（$p \gg q$，模型遗漏数据）**：前向 KL（$u \log u$）与 $\chi^2$（$(u-1)^2$）超线性增长，而 TV 与 JS 仅线性增长。

<!--en:6c3c1492-->
::: {.slide title="边界规则：为何互不相交的支撑集令 D_f 僵住"}

<!--en:4b3708f9-->
[奇异测度与不相交支撑]{.kicker}

<!--en:42e35a08-->
当 $P$ 与 $Q$ 把质量放在对方为零的区域时，$D_f(P \| Q)$ 会怎样？

<!--en:a121db39-->
- **$p = 0$ 与 $q = 0$ 处的边界极限**：
  - 在 $p(x) = 0 < q(x)$（$u = 0$）处，贡献为 $q(x)\,f(0)$，其中 $f(0) = \lim_{u \downarrow 0} f(u)$。
  - 在 $q(x) = 0 < p(x)$（$u \to \infty$）处，取 $\lim_{q \downarrow 0} q\,f(p/q) = p \lim_{t \to \infty} f(t)/t$ 得 $p(x)\,f'(\infty)$，其中 $f'(\infty) = \lim_{t \to \infty} f(t)/t$。

<!--en:c13c8c08-->
- **互不相交点质量上的普适常数（$d \neq 0$）**：在 $x = 0$（$p=1, q=0$）与 $x = d$（$p=0, q=1$）处：
  $$D_f(\delta_0 \| \delta_d) = f(0) + f'(\infty) \quad \text{for every } d \neq 0$$
  - **前向 KL（$u\log u$）**：$f(0) = 0$，$f'(\infty) = \infty$ $\implies$ $D_{\textrm{KL}}(\delta_0 \| \delta_d) = \infty$。
  - **Jensen–Shannon**：$f(0) = \tfrac12\log 2$，$f'(\infty) = \tfrac12\log 2$ $\implies$ $\textrm{JS}(\delta_0, \delta_d) = \log 2$。
  - **全变差（$\tfrac12|u-1|$）**：$f(0) = \tfrac12$，$f'(\infty) = \tfrac12$ $\implies$ $\textrm{TV}(\delta_0, \delta_d) = 1$。

<!--en:8bc73778-->
::: {.slide title="在贯穿分布对上计算六种 f-散度"}

<!--en:5dba7865-->
[数值比较]{.kicker}

<!--en:6d2b2ecb-->
在 $P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$ 上，六种散度跨越一个数量级（$0.091$ 到 $1.013$），但按 $2/f''(1)$ 缩放后 $2\,\textrm{KL} = 0.79$、$4\,d_{\mathrm{H}}^2 = 0.74$ 与 $8\,\textrm{JS} = 0.73$ 近乎一致：

<!--en:de0b39ff-->
::: {.slide title="局部二次定理：所有光滑 D_f 局部一致"}

<!--en:4e7b57e6-->
[二阶 泰勒展开]{.kicker}

<!--en:75673fae-->
在 $u = 1$ 附近展开 $f(u)$ 并取 $\mathbb{E}_Q$，一阶项 $f'(1)\mathbb{E}_Q[u - 1] = 0$ 消去：

<!--en:6eab6dd2-->
- **普适局部几何**：在 $P = Q$ 附近，$2\,\textrm{KL} \approx 4\,d_{\mathrm{H}}^2 \approx 8\,\textrm{JS} \approx \chi^2$。

<!--en:ced83017-->
- **Fisher 信息度量**：对 $q_{\boldsymbol{\theta}+\mathbf{h}}$ 与 $q_{\boldsymbol{\theta}}$，有 $D_f(q_{\boldsymbol{\theta}+\mathbf{h}} \| q_{\boldsymbol{\theta}}) \approx \tfrac12 f''(1)\mathbf{h}^\top\mathbf{I}(\boldsymbol{\theta})\mathbf{h}$。

<!--en:e1a13ee1-->
::: {.slide title="在代码中验证局部二次收敛"}

<!--en:85e7b08c-->
[渐近一致]{.kicker}

<!--en:ed728bed-->
将 $P_t = Q + t(P - Q)$ 滑向 $Q$ 会使 $r = 2t$；随着 $t$ 从 $0.1$ 缩小十倍至 $0.01$，$D_f(P_t \| Q)$ 与 $\tfrac12 f''(1)\chi^2(P_t \| Q)$ 的相对差距也缩小十倍至 $< 1\%$：

<!--en:bfded807-->
::: {.slide title="前向 KL 与反向 KL：覆盖众数对搜寻众数"}

<!--en:82c756dd-->
[作为建模选择的非对称性]{.kicker}

<!--en:b2b9ebe5-->
- **前向 KL $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$（避零 / 覆盖众数）**：当数据处 $q_{\boldsymbol{\theta}}(x) \to 0$ 时发散（$f'(\infty) = \infty$），迫使模型铺展覆盖 $P$ 的所有众数（最大似然）。

<!--en:3e98d833-->
- **反向 KL $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$（强迫为零 / 搜寻众数）**：当模型样本处 $p(x) \to 0$ 时发散（$f(0) = \infty$），迫使模型锁定 $P$ 的单个众数，代价为 $-\log w_k$（变分推断、RLHF）。

<!--en:09a0577a-->
::: {.slide title="用单个高斯分布拟合双峰混合"}

<!--en:c42c4b1c-->
[失配模型的行为]{.kicker}

<!--en:30d8b99c-->
考虑用 $Q_{\boldsymbol{\theta}} = \mathcal{N}(\mu, \sigma^2)$ 拟合非对称双峰混合 $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$：

<!--en:3132f1ec-->
- **精确前向 KL 拟合（矩匹配）**：最小化 $D_{\textrm{KL}}(P \| \mathcal{N}(\mu, \sigma^2))$ 匹配 $P$ 的均值与方差：
  $$\mu^* = 0.7(-2) + 0.3(2) = -0.800, \qquad (\sigma^*)^2 = 0.6^2 + 0.7(0.3)(-2 - 2)^2 = 3.72 \implies \sigma^* = 1.929$$

<!--en:dd8619d7-->
- **反向 KL 局部极小点（众数坍缩）**：若 $Q_{\boldsymbol{\theta}}$ 匹配混合权重为 $w_k$ 的单个分量 $\mathcal{N}(\mu_k, 0.6^2)$，则在该众数上有 $p(x) \approx w_k q_{\boldsymbol{\theta}}(x)$，从而：
  $$D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P) \approx \mathbb{E}_{Q_{\boldsymbol{\theta}}}\!\left[\log\frac{q_{\boldsymbol{\theta}}(x)}{w_k q_{\boldsymbol{\theta}}(x)}\right] = \log\frac{1}{w_k}$$
  - 锁定 $70\%$ 众数（$\mu \approx -2, \sigma \approx 0.6$）代价为 $\ln(1/0.7) \approx 0.357\text{ nats}$；锁定 $30\%$ 众数（$\mu \approx +2$）代价为 $\ln(1/0.3) \approx 1.204\text{ nats}$。

<!--en:72e32557-->
::: {.slide title="覆盖众数与搜寻众数拟合的可视化"}

<!--en:d03a91fc-->
[数值优化演示]{.kicker}

<!--en:cddb9623-->
注意反向 KL 将目标标准差低估了 $>3\times$（$\sigma = 0.603$ 对 $1.929$），并收敛到离初始化更近的那个众数：

<!--en:f562d955-->
::: {.slide title="全变差与最优单样本检验"}

<!--en:5ea1228d-->
[TV 的操作含义]{.kicker}

<!--en:4a226d0e-->
全变差距离 $\textrm{TV}(P, Q) = 0.4$ 在物理上保证了什么？

<!--en:35fe36e8-->
- **最坏事件概率差异**：
  $$\textrm{TV}(P, Q) = \frac{1}{2}\sum_x |p(x) - q(x)| = \sup_{A} |P(A) - Q(A)|$$

<!--en:affdb15d-->
- **最优分离事件**：因为 $p - q$ 的正叶瓣与负叶瓣面积相等，上确界由 $A^\star = \{x : p(x) > q(x)\}$ 达到。

<!--en:83297bbe-->
- **假设检验上限**：给定一个等可能采自 $P$ 或 $Q$ 的样本，*任何*检测器（GAN 判别器或 AI 文本检测器）的成功概率至多为 $\tfrac12(1 + \textrm{TV}(P, Q))$。

<!--en:b5378fe9-->
::: {.slide title="Pinsker 不等式：用 KL 界定 TV"}

<!--en:996426ba-->
[借助对数和的两步证明]{.kicker}

<!--en:7c094f5d-->
**Pinsker 不等式**通过基于对数概率的散度界定最坏事件偏移：

<!--en:c70cf2da-->
- **步骤 1（粗化至 $A^\star = \{p > q\}$）**：令 $a = P(A^\star), b = Q(A^\star)$（$a - b = \textrm{TV}$），数据处理不等式给出 $D_{\textrm{KL}}(P \| Q) \ge D_{\textrm{KL}}(\textrm{Ber}(a) \| \textrm{Ber}(b))$。

<!--en:a5d8f31b-->
- **步骤 2（伯努利曲率 $\ge 4$）**：$\frac{d^2}{da^2}D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = \frac{1}{a(1-a)} \ge 4 \implies D_{\textrm{KL}} \ge 2(a - b)^2$。

<!--en:398ee9f9-->
::: {.slide title="Pinsker 不等式的紧致性与局限"}

<!--en:7213e337-->
[蒙特卡洛验证]{.kicker}

<!--en:45cf88e7-->
在 $10{,}000$ 对随机五结果分布上，$\textrm{TV}/\sqrt{\textrm{KL}/2}$ 的中位数约为 $0.78$ 且永不超过 $1$，而近乎均匀的硬币（$\delta \to 0$）证明常数 $\tfrac12$ 无法进一步改进：

<!--en:9f3e4b59-->
::: {.slide title="f-散度的数据处理不等式"}

<!--en:92e120a0-->
[信道下的单调性]{.kicker}

<!--en:87468d20-->
特征提取器、量化器或随机变换能否让两个分布 $P$ 与 $Q$ 更容易区分？

<!--en:f6bf90dc-->
- **马尔可夫信道变换**：设 $\kappa(y \mid x)$ 为将 $x \mapsto y$ 的任意转移核，产生输出分布 $(P\kappa)(y) = \sum_x \kappa(y \mid x)p(x)$ 与 $(Q\kappa)(y) = \sum_x \kappa(y \mid x)q(x)$。

<!--en:78178fc3-->
- **普适收缩定理**：对每个输出 $y$ 在后验权重 $\frac{\kappa(y \mid x)q(x)}{(Q\kappa)(y)}$ 下应用 Jensen 不等式，可证对*每一种* $f$-散度均有：
  $$D_f(P\kappa \,\|\, Q\kappa) \le D_f(P \| Q)$$

<!--en:17a147dd-->
- **对深度学习的两条关键推论**：
  1. 在提取特征 $\phi(x)$ 上测得的任何散度都是原始空间散度 $D_f(P \| Q)$ 的*下界*。
  2. 任意可逆变换 $\phi$ 在两个方向上皆充当信道，迫使 $D_f(\phi_\# P \| \phi_\# Q) = D_f(P \| Q)$（**坐标尺度不变性**）。

<!--en:0f3c0d69-->
::: {.slide title="Legendre–Fenchel 共轭与切线下界"}

<!--en:dd532c1c-->
[凸对偶基础]{.kicker}

<!--en:9bb70ea3-->
当我们只有来自 $P$ 和 $Q$ 的样本而无法计算 $p(x)/q(x)$ 时，如何估计 $D_f(P \| Q)$？

<!--en:6e12250f-->
- **凸共轭**：每个凸函数 $f(u)$ 都是其斜率为 $t$、截距为 $-f^*(t)$ 的所有切线的上包络：
  $$f^*(t) = \sup_{u}\big(ut - f(u)\big)$$

<!--en:0c78ae36-->
- **Fenchel–Young 不等式**：对任意 $u$ 与斜率 $t$：
  $$f(u) \ge ut - f^*(t)$$
  等号在 $t = f'(u)$ 处成立。

<!--en:fc7e0846-->
- **示例**：$f(u) = u\log u$ $\implies$ $f^*(t) = e^{t-1}$；$f(u) = (u-1)^2$ $\implies$ $f^*(t) = t + t^2/4$。

<!--en:c82e92cb-->
::: {.slide title="变分评判器界与 f-GAN 训练"}

<!--en:5f4a78ae-->
[从样本估计散度]{.kicker}

<!--en:550d7b1b-->
应用 $f(p/q) \ge (p/q)T(x) - f^*(T(x))$ 并在 $Q$ 下取平均，即可消去未知密度比：

<!--en:0bec12ef-->
- **最优评判器**：在 $T^\star(x) = f'(p(x)/q(x))$ 处取等（对 KL 为 $1 + \log(p/q)$；对 $\chi^2$ 为 $2(p/q - 1)$）。

<!--en:3a60eb48-->
- **原始 GAN**：取 $T(x) = \log D(x)$ 与 $-f^*(T) = \log(1 - D(x))$ 还原出 $2\,\textrm{JS}(P, Q) - \log 4$。

<!--en:4ed23151-->
::: {.slide title="将原始 GAN 还原为 JS 对偶"}

<!--en:ff411223-->
[二元交叉熵判别器]{.kicker}

<!--en:b4518337-->
Goodfellow 等（2014）的原始 GAN 目标是 $f$-GAN 评判器界的特例：

<!--en:5022494d-->
- **1. 选取生成函数与共轭**：取 $f(u) = u\log u - (u+1)\log(u+1)$，它在 $t < 0$ 上的共轭为 $f^*(t) = -\log(1 - e^t)$。

<!--en:5bcd9439-->
- **2. 用 sigmoid 判别器 $D(x) \in (0, 1)$ 参数化评判器**：令 $T(x) = \log D(x)$ 将 $-f^*(T(x))$ 化为 $\log(1 - D(x))$，得到二元交叉熵博弈：
  $$\mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}[f^*(T(x))] = \mathbb{E}_{x \sim P}[\log D(x)] + \mathbb{E}_{x \sim Q}[\log(1 - D(x))]$$

<!--en:f5f91702-->
- **3. 最优判别器与 JS 值**：令 $T^\star(x) = f'(p/q) = \log\frac{p(x)}{p(x)+q(x)}$ 得到贝叶斯最优判别器 $D^\star(x) = \frac{p(x)}{p(x)+q(x)}$。由于 $f(u) = 2f_{\textrm{JS}}(u) - (u-1)\log 2 - \log 4$，在 $D^\star$ 处的目标值恰好等于 $2\,\textrm{JS}(P, Q) - \log 4$。

<!--en:7a208edc-->
::: {.slide title="对抗评判器界的实践陷阱"}

<!--en:db4d022c-->
[低估与梯度消失]{.kicker}

<!--en:451e39b2-->
在 $P = (0.6, 0.3, 0.1)$ 对 $Q = (0.2, 0.5, 0.3)$（$\chi^2 = 1.0133$）上用梯度上升训练 $\chi^2$ 评判器，暴露了变分界的两条结构性局限：

<!--en:56b2d661-->
::: {.slide title="对抗评判器界的实践陷阱（续）"}

<!--en:db4d022c-2-->
[低估与梯度消失]{.kicker}

<!--en:a8ecc767-->
- **向下偏差与不相交支撑饱和**：任何次优评判器（$T \neq T^\star$，包括 $2T^\star$）都会将 $D_f$ 低估 $\tfrac14\mathbb{E}_Q[(T - T^\star)^2]$；在互不相交的支撑集上，$T^\star$ 为常数（数据处 $f'(\infty)$、模型样本处 $f'(0)$），给生成器的梯度为零。

<!--en:8a0fca79-->
::: {.slide title="概念检验：f-散度、Pinsker 与评判器"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:46195ee5-->
完成以下三道计算：

<!--en:8607d451-->
1. **手算**：对 $P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$，计算 $\textrm{TV}(P, Q)$ 与 Pearson $\chi^2(P \| Q)$。哪一个结果主导了 $\chi^2(P \| Q)$，原因何在？

<!--en:36c84f7d-->
2. **AI 文本检测器上限**：设人类文本 $P$ 与大语言模型文本 $Q$ 满足 $D_{\textrm{KL}}(P \| Q) = 0.02\text{ nats}$。在 $50/50$ 混合上，任何单样本检测器能达到的最高准确率是多少？把文本送入特征提取器有帮助吗？

<!--en:1e76f097-->
3. **解读评判器得分**：用 $\chi^2$ 共轭 $f^*(t) = t + t^2/4$ 训练的评判器在全新留出测试集上报告 $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)] = 0.70$。你能对真实的 $\chi^2(P \| Q)$ 得出什么结论？

<!--en:557b98b6-->
**解答**：

<!--en:74040711-->
1. **TV 与 $\chi^2$**：$\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.40$（在 $A^\star = \{1\}$ 上达到）。$\chi^2 = \frac{0.4^2}{0.2} + \frac{0.2^2}{0.5} + \frac{0.2^2}{0.3} = 0.80 + 0.08 + 0.133 = 1.0133$；结果 $1$ 贡献了 $0.80$，因为 $\chi^2$ 除以 $q_1 = 0.2$。

<!--en:28134c63-->
2. **检测器上限**：由 Pinsker 不等式，$\textrm{TV}(P, Q) \le \sqrt{0.02/2} = 0.10$，因此最高准确率为 $\tfrac12(1 + \textrm{TV}) \le 55\%$。由数据处理不等式，任何特征提取器都不能增大 $D_{\textrm{KL}}$ 或 $\textrm{TV}$。

<!--en:6b89d838-->
3. **评判器界**：在新样本上，期望意义下 $\chi^2(P \| Q) \ge 0.70$——这是一个经证明的下界，但如果 $T \neq T^\star$，真实值可能大得多（正如我们上升第 5 步时真实值为 $1.0133$）。

<!--en:9bc079c4-->
::: {.slide title="小结：f-散度家族与对偶"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:ed3ddf33-->
| 概念 / 工具 | 数学形式 | 关键性质 / 定理 | 深度学习作用与注意事项 |

<!--en:55389cd3-->
| **$f$-散度** | $D_f(P \| Q) = \mathbb{E}_Q[f(p/q)]$ | 由 Jensen 不等式有 $D_f \ge 0$；局部满足 $D_f \approx \tfrac12 f''(1)\chi^2$ | 统一 KL、反向 KL、$\chi^2$、Hellinger、TV、JS；在互不相交支撑上僵死于 $f(0)+f'(\infty)$ |

<!--en:270c333f-->
| **前向与反向 KL** | $\mathbb{E}_P[\log(p/q)]$ 对 $\mathbb{E}_Q[\log(q/p)]$ | $f'(\infty) = \infty$（前向）对 $f(0) = \infty$（反向） | 前向 KL（MLE）覆盖所有众数；反向 KL（VI）锁定单一众数并低估方差 |

<!--en:ebb109ef-->
| **全变差（TV）** | $\tfrac12\|p-q\|_1 = \sup_A |P(A)-Q(A)|$ | 最优单样本检验准确率为 $\tfrac12(1 + \textrm{TV})$ | 取值 $[0, 1]$ 的真正度量；在不相交支撑上饱和于 $1$ |

<!--en:0cdbbbb2-->
| **Pinsker 不等式** | $\textrm{TV}(P, Q) \le \sqrt{\tfrac12 D_{\textrm{KL}}(P \| Q)}$ | $P \to Q$ 时常数 $1/2$ 紧致；无逆命题 | 将 KL 信赖域（PPO）转化为最坏事件概率界 |

<!--en:ab02c584-->
| **数据处理不等式** | $D_f(P\kappa \| Q\kappa) \le D_f(P \| Q)$ | 在任意信道 $\kappa(y \mid x)$ 下收缩 | 特征散度从下方界定输入散度；尺度不变性 |

<!--en:f32d6c05-->
| **Fenchel 评判器界** | $D_f(P \| Q) \ge \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ | 在 $T^\star = f'(p/q)$ 处紧致；GAN 对应 $2\,\textrm{JS} - \log 4$ | 支持仅凭样本的对抗训练（$f$-GAN），但次优 $T$ 会向下偏置 |
