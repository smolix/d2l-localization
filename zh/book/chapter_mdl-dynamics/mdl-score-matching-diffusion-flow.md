<!--en:db139de8-->
# 分数匹配与扩散模型

<!--en:9cebfb25-->
我们已经知道如何把高斯噪声变回数据：积分反向时间 SDE 或概率流 ODE。两者都只索要一样东西——加噪数据在沿途每一点上的分数 $\nabla\log p_t$。对上一节的双峰混合分布，一个公式直接给出了它。但图像只有样本，没有公式。本节我们从该混合分布抽取 4,096 个样本，用来充当图像训练集。我们必须学出一个连在单一点上都无法直接求值的向量场。

<!--en:fe14b46a-->
用最大似然拟合一个密度再对其求导并不可行，因为灵活的密度（神经网络输出的指数）需要归一化常数——一个遍及全空间的积分。Aapo Hyvärinen 在 2005 年注意到，分数根本不需要归一化常数，而且一次分部积分就能把未知的数据分数从目标函数中消去 :cite:`Hyvarinen.2005`。Pascal Vincent 则发现了更简单的办法 :cite:`Vincent.2011`：加噪数据的分数，等于所有可能产生该加噪点的干净样本上“指向干净样本之方向”的平均。对每一对训练样本，这个方向都是已知的，因此普通最小二乘法仅凭样本就能学会分数。

<!--en:70b63969-->
扩散模型正是这样训练的：它们的标准损失“预测你加入的噪声”就是带上特定权重的这种回归。它们最著名的两种采样器——DDPM 与 DDIM——也没有引入任何新方程，各自只是把我们已经推导出的方程离散化而已。在用混合分布检验之前，一维高斯分布会把每条结论化作可手算核对的具体数字。

<!--en:685ac24e-->
本节不训练神经网络。我们在单一噪声水平上用最小二乘法学习分数，模型小到可以精确求解。随后在混合分布的精确分数上分析采样器，从而把测得的误差纯粹归因于采样器本身：先在单一噪声水平上（结果证明这还不够），再在所有噪声水平上同时进行。接近尾声时，我们会让采样器运行在各个噪声水平用最小二乘法拟合出的分数上。神经网络及其误差是 :numref:`chap_diffusion` 的主题，该章建立在本节的三大结论之上：Vincent 定理、DDPM 与 :numref:`sec_mdl-sdes` 中保方差 SDE 的等价性，以及 DDIM 与欧拉法的等价性。Hyvärinen 恒等式的证明与引导（guidance）一小节在初读时可以跳过。

<!--en:10879995-->
## 学习分数

<!--en:dfd823bd-->
我们需要一个向量场 $\mathbf{s}_{\boldsymbol{\theta}}$（实践中是具有 $d$ 个输入和 $d$ 个输出的神经网络）去逼近数据的分数，但我们手头只有抽样样本。首要任务是构造一个既能度量模型与真实向量场之差、又能仅凭样本计算的目标函数。

<!--en:b73880d9-->
### 无需归一化常数的目标

<!--en:401c0cfd-->
神经网络定义概率密度最灵活的方式是通过能量函数：*基于能量的模型*（energy-based model）写作 $p_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}/Z_{\boldsymbol{\theta}}$，其中 $E_{\boldsymbol{\theta}}$ 是神经网络，$Z_{\boldsymbol{\theta}} = \int e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\, d\mathbf{x}$ 是归一化常数 :cite:`LeCun.Chopra.Hadsell.ea.2006`。最大似然估计需要计算 $\nabla_{\boldsymbol{\theta}} \log Z_{\boldsymbol{\theta}}$，这是一个每次更新 $\boldsymbol{\theta}$ 都会变化的 $d$ 维积分。而关于 $\mathbf{x}$ 的分数完全看不见它：$Z_{\boldsymbol{\theta}}$ 对 $\mathbf{x}$ 是常数，因此 $\nabla_{\mathbf{x}} \log p_{\boldsymbol{\theta}} = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}$。

<!--en:f0c1265e-->
于是我们转而比较向量场而非密度。记 $\nabla\log p$ 为数据分数，**显式分数匹配**（explicit score matching）目标是以数据分布为权重的两个向量场之间的均方距离：

<!--en:04c6cab0-->
当且仅当在数据有概率质量的所有位置上模型向量场都等于数据分数时，该目标为零。当 $\mathbf{s}_{\boldsymbol{\theta}}$ 是某个密度 $q$ 的分数时，它就是 :numref:`sec_mdl-fisher-divergence` 中的 Fisher 散度（该节也讨论了这类散度能看见什么、看不见什么）。在这里 $\mathbf{s}_{\boldsymbol{\theta}}$ 可以是任意向量场，因为具有 $d$ 个输出的神经网络不必是任何标量函数的梯度。这个目标虽然消去了归一化常数，却仍包含我们唯一不知道的向量场 $\nabla \log p$。Hyvärinen 的分部积分恰好能把它消掉。

<!--en:8cf629a0-->
**命题（Hyvärinen 恒等式）**。*设 $p$ 为光滑正密度，$\mathbf{s}_{\boldsymbol{\theta}}$ 为光滑向量场，满足当 $\|\mathbf{x}\| \to \infty$ 时 $p(\mathbf{x})\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \to \mathbf{0}$，且下文所有期望均有限。则*

<!--en:65751b4b-->
*其中 $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \sum_i \partial s_i / \partial x_i$ 为散度，$C = \tfrac12\mathbb{E}_p\|\nabla\log p\|^2$ 与 $\boldsymbol{\theta}$ 无关。*

<!--en:cf5f4716-->
**证明**。展开 :eqref:`eq_mdl-esm-objective` 中的平方。$\tfrac12 \mathbb{E}\|\nabla \log p\|^2$ 即常数 $C$，$\tfrac12 \mathbb{E}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ 原样保留在 :eqref:`eq_mdl-hyvarinen` 中，只需变换交叉项。在一维中，

<!--en:e5c63501-->
利用边界项 $\left[ s_{\boldsymbol{\theta}} \, p \right]_{-\infty}^{\infty} = 0$ 做分部积分，只剩下 $+\int s_{\boldsymbol{\theta}}'(x)\, p(x)\, dx = \mathbb{E}_p[s_{\boldsymbol{\theta}}']$。这正是 :numref:`sec_mdl-stein-discrepancy` 中的 Stein 恒等式 $\mathbb{E}_p[s_{\boldsymbol{\theta}}' + s_{\boldsymbol{\theta}}\, (\log p)'] = 0$：导数从未知密度挪到了模型上。在 $d$ 维中，对每个坐标 $i$ 重复相同步骤（以 $s_i$ 代 $s_{\boldsymbol{\theta}}$、以 $\partial_i p$ 代 $p'$，先对 $x_i$ 积分；上述可积性允许使用 Fubini 定理）。对 $i$ 求和后，交叉项化为 $\mathbb{E}_p[\sum_i \partial_i s_i] = \mathbb{E}_p[\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}]$。$\blacksquare$

<!--en:72ae5495-->
:eqref:`eq_mdl-hyvarinen` 右端的每一项都是对给定模型可直接求值之量在 $p$ 下的期望，因此样本均值即可估计它——既无需 $Z_{\boldsymbol{\theta}}$，也无需 $\nabla \log p$。右端称为**隐式分数匹配**（implicit score matching）。

<!--en:2ca6f65d-->
一个高斯例子足以检验该恒等式。设数据为 $x \sim \mathcal{N}(0, v)$（分数为 $-x/v$），取单参数模型 $s_w(x) = -x/w$。则 $\tfrac12 s_w^2 + s_w' = x^2/(2w^2) - 1/w$，因此隐式目标为 $J(w) = v/(2w^2) - 1/w$。其导数 $-v/w^3 + 1/w^2$ 在 $w = v$ 处为零：目标函数从未见过数据分数，却准确找回了真实方差。常数项也完全吻合：在极小点 $J(v) = -1/(2v)$，而 $C = \tfrac12\mathbb{E}[x^2/v^2] = 1/(2v)$，因此显式目标在该处为 $J(v) + C = 0$，正如模型与数据完全匹配时应有的结果。

<!--en:6d182166-->
实践中期望由样本均值替代。我们用从 $\mathcal{N}(0, 2)$ 抽取的 10,000 个样本的 $x^2$ 均值替代 $J$ 中的 $v$，并在 $w$ 网格上求极小值。极小值点正是该样本均值，其标准误为 $v\sqrt{2/10^4} \approx 0.03$，因此我们应该看到结果落在 $2$ 上下百分之几以内。

<!--en:cad539c3-->
结果确实如此。高斯例子也揭示了 :eqref:`eq_mdl-hyvarinen` 中两项如何相互拉扯。散度项 $-1/w$ 奖励在样本处向内汇聚的向量场（即在数据所在处形成一个“汇”），且汇聚越陡奖励越大；而平方范数项 $x^2/(2w^2)$ 阻止向量场无限增长。两者的平衡点恰好落在真实方差处。

<!--en:5c2dacbc-->
隐式分数匹配有两个局限。其一，证明要求边界项消失；对有界区间上的数据，边界项并不消失，隐式目标就会选出错误的向量场。其二，计算代价太高：散度是雅可比矩阵的迹 $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}\, (\partial \mathbf{s}_{\boldsymbol{\theta}} / \partial \mathbf{x})$。精确计算它需要对雅可比矩阵的每一行做一次反向模式遍历，共 $d$ 次，而图像的 $d$ 动辄数百万。Hutchinson 估计量（:numref:`sec_mdl-continuous-normalizing-flows`）虽能用每个随机方向一次向量–雅可比积替代迹，但会引入方差。去噪分数匹配则彻底绕开了求迹。

<!--en:18db6ce8-->
### 去噪分数匹配

<!--en:79f92d90-->
我们既想省去求迹，又想在采样器实际访问的所有位置（包括靠近但并不落在数据上的点）获得分数。匹配*加噪*数据的分数同时满足这两个要求。用尺度为 $\sigma$ 的高斯噪声扰动每个样本：

<!--en:8659b431-->
加噪后的边缘分布 $p_\sigma(\tilde{\mathbf{x}}) = \int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}$ 是经高斯核平滑后的数据密度，当 $\sigma$ 缩小时逼近 $p$。它的分数和数据分数一样未知。但*条件分布*的分数却可以直接从高斯密度取对数得到：

<!--en:03b7c231-->
该向量从加噪观测点指向产生它的干净样本，对我们生成的每一对样本都是已知的。**去噪分数匹配**（denoising score matching，DSM）直接拿它当作回归目标：

<!--en:dbdca5c0-->
这个损失要求网络仅凭加噪点去预测指向一个它看不见的干净点的方向。目标依赖于干净点，而我们想要的分数只依赖于加噪点。最小二乘法把两者连接起来，因为它拟合的正是目标的条件均值。下面的引理陈述这一事实。它非常初等，却是本节与下一节共同的基石——下一节将把它应用到速度场上。

<!--en:fa16efec-->
**引理（向条件均值回归）**。*设 $(X, Y)$ 联合分布且 $\mathbb{E}\|Y\|^2 < \infty$，记 $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$。则对任意满足 $\mathbb{E}\|\mathbf{v}(X)\|^2 < \infty$ 的可测函数 $\mathbf{v}$，有*

<!--en:ce9cbddd-->
*第二项不含 $\mathbf{v}$：针对含噪目标 $Y$ 最小化最小二乘损失，与针对条件均值 $\mathbf{m}(X)$ 最小化它是完全相同的优化问题，仅差一个加性常数。*

<!--en:5886cf1f-->
**证明**。在范数内插入 $\pm\mathbf{m}(X)$ 并展开。交叉项为 $2\, \mathbb{E}\left[ (\mathbf{v}(X) - \mathbf{m}(X))^\top (\mathbf{m}(X) - Y) \right]$。由重期望公式 $\mathbb{E}[Z] = \mathbb{E}[\mathbb{E}[Z \mid X]]$（:numref:`sec_mdl-joint-distributions`），先固定 $X$ 对 $Y$ 求平均，由 $\mathbb{E}[\mathbf{m}(X) - Y \mid X] = \mathbf{0}$ 可知交叉项为零。$\blacksquare$

<!--en:78250d33-->
**命题（Vincent 定理）**。*设加噪核 $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ 对 $\tilde{\mathbf{x}}$ 可微，且梯度与关于 $\mathbf{x}$ 的积分可交换（高斯核均满足这两条），并设 DSM 目标与 $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})$ 具有有限二阶矩。则*

<!--en:b4fc0540-->
*其中 $C$ 与 $\boldsymbol{\theta}$ 无关。右端正是针对 $p_\sigma$ 的显式目标 :eqref:`eq_mdl-esm-objective`，因此在加噪数据上，去噪分数匹配与显式分数匹配具有完全相同的极小值点和梯度。*

<!--en:14934b7c-->
**证明**。对 $X = \tilde{\mathbf{x}}$ 和 $Y = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ 应用上述引理。剩下的工作是求 $Y$ 的条件均值，而这正是定理的实质：*边缘分数等于条件分数的后验均值*。由贝叶斯法则写出后验 $p(\mathbf{x} \mid \tilde{\mathbf{x}})$，再交换梯度与积分：

<!--en:54573144-->
证明除了可微性外没有用到高斯分布的任何性质，也没有用到数据分布的任何性质：对有限训练集，积分变成求和，定理返回的是平滑后训练集的分数。这带来一个发人深省的后果：如果一个网络在每个噪声水平都达到理论最小值，且采样器无误差地跟随其分数，它最终只会原样吐出训练样本，别无新意（练习 :exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` 考察了 $\sigma\to0$ 的极限）。可见，生成模型之所以能创造新样本，归功于回归未达到经验极小值的泛化效应，而非目标函数本身；:numref:`sec_diffusion-further-reading` 梳理了目前关于何时发生泛化的已知结论。选择高斯噪声的原因在于，其条件分数 :eqref:`eq_mdl-dsm-target` 就是噪声本身乘以 $-1/\sigma$。于是预测分数与预测噪声 $\boldsymbol{\epsilon}$ 是同一个任务，预测噪声的网络 $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 直接定义了分数模型 $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma$。这种*噪声预测*形式正是扩散模型所采用的。

<!--en:ada92ade-->
**例：高斯分布**。再设数据为 $x \sim \mathcal{N}(0, v)$，加噪水平为 $\sigma$。加噪边缘分布为 $p_\sigma = \mathcal{N}(0, v + \sigma^2)$，分数为 $-\tilde x/(v + \sigma^2)$。对两个高斯分布应用贝叶斯法则，得干净点的后验分布：

<!--en:c8653e1f-->
这是把加噪点向数据均值收缩，且收缩后的离散程度与 $\tilde x$ 无关。本小节的每条结论在这里都变成了显式公式。目标 $Y = (x - \tilde x)/\sigma^2$ 的条件均值为 $\big(\tfrac{v}{v + \sigma^2} - 1\big)\tilde x/\sigma^2 = -\tilde x/(v + \sigma^2)$，正是边缘分数，符合 Vincent 定理。最优均方误差（即 :eqref:`eq_mdl-regression-lemma` 的第二项）等于目标的后验方差 $\textrm{Var}(x \mid \tilde x)/\sigma^4 = \tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$。取 $v = 1$、$\sigma = 0.5$ 时，这一误差下界为 $4 - 0.8 = 3.2$，干净点的后验均值为 $0.8\,\tilde x$。我们在 100,000 对样本上用蒙特卡洛检验这两个数字。

<!--en:684af425-->
最优回归函数在这些目标上的均方误差是 $3.2$ 而非 $0$，因为许多干净点都能解释同一个加噪点，回归只能输出它们的平均。在这里，损失为 $3.2$ 就是完美拟合，损失为零反而不可能。斜率 $0.80$ 正是收缩因子 $v/(v+\sigma^2)$。这两条观察都不局限于高斯分布。

<!--en:5d6882e7-->
这条斜率是 *Tweedie 公式* 的一个特例，由 Robbins 发表并归功于 Tweedie :cite:`Robbins.1956,Efron.2011`。重排 Vincent 恒等式 $\mathbb{E}[(\mathbf{x} - \tilde{\mathbf{x}})/\sigma^2 \mid \tilde{\mathbf{x}}] = \nabla \log p_\sigma(\tilde{\mathbf{x}})$ 即得

<!--en:38b03cfb-->
平方误差下的最优去噪器，就是让加噪点沿加噪数据的分数方向迈出步长为 $\sigma^2$ 的一步（:numref:`fig_mdl-dyn-tweedie`）。对高斯分布，它给出 $\tilde x - \sigma^2 \tilde x/(v + \sigma^2) = 0.8\,\tilde x$，正是刚才测得的斜率。

<!--en:6628d1c0-->
![在 $\sigma = 0.5$ 下加噪的混合分布 $\tfrac12\mathcal{N}(-2, 0.5^2) + \tfrac12\mathcal{N}(2, 0.5^2)$ 上的 Tweedie 公式。加噪观测 $\tilde{x}$ 落在加噪密度 $p_\sigma$ 的低密度山谷中。干净点的后验分布是双峰但不对称的，而步长更新 $\tilde{x} + \sigma^2 \nabla \log p_\sigma(\tilde{x})$ 恰好落在其均值 $\hat{x}_0 = \mathbb{E}[x \mid \tilde{x}]$（最优去噪器）上。](../img/mdl-dyn-tweedie.svg)

<!--en:d81e5331-->
误差下界同样具有普遍性。在最优点处，均方误差 $2J_{\mathrm{DSM}}$ 等于 $\mathbb{E}\|Y - \mathbf{m}(X)\|^2$，即目标的平均后验方差，也就是该回归问题的*贝叶斯风险*（Bayes risk）。为了计算它，对 $\mathbf{v} = \mathbf{0}$ 应用引理 :eqref:`eq_mdl-regression-lemma`，得 $\mathbb{E}\|Y\|^2 = \mathbb{E}\|\mathbf{m}(X)\|^2 + \mathbb{E}\|Y - \mathbf{m}(X)\|^2$。在 $d$ 维中，目标 $Y = -\boldsymbol{\epsilon}/\sigma$ 满足 $\mathbb{E}\|Y\|^2 = d/\sigma^2$，其条件均值即为分数，于是

<!--en:999664a0-->
对高斯分布，它再次化为 $\tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$。实际观测到的训练损失是在这一下界之上叠加了拟合本身的误差，因此应当与这一误差下界对比，而不是与零对比。

<!--en:1cb8de53-->
这一下界也揭示了极小噪声水平下会出现什么问题。对具有光滑密度的数据，当 $\sigma \to 0$ 时它按 $d/\sigma^2$ 增长：目标 $-\boldsymbol{\epsilon}/\sigma$ 变得极大，而它平均后得到的分数却保持有限的均方范数。因此，单一的极小噪声水平会导致病态回归，其目标几乎全是噪声。

<!--en:69becc2c-->
Tweedie 公式指明了最优去噪器把加噪点送往何处。再对它求一次导，就能知道该去噪结果随加噪点变化有多快，而这恰好限制了加噪密度能够弯曲得有多陡峭。我们只在最后一小节（将采样器引向特定类别时）用一次这个界，但趁后验分布就在眼前，几行就能把它证完。

<!--en:42709db5-->
**命题（加噪密度的曲率）**。*对任意数据分布与任意 $\sigma > 0$，有*

<!--en:586cf582-->
*因此 $-\nabla^2 \log p_\sigma$ 的任何特征值都不超过 $1/\sigma^2$。*

<!--en:17714a0d-->
**证明**。由 Tweedie 公式（:eqref:`eq_mdl-tweedie`），$\nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] - \tilde{\mathbf{x}})/\sigma^2$，因此只需对后验均值 $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \int \mathbf{x}\, p(\mathbf{x} \mid \tilde{\mathbf{x}})\, d\mathbf{x}$ 求导。后验通过贝叶斯法则依赖于 $\tilde{\mathbf{x}}$，从而 $\nabla_{\tilde{\mathbf{x}}} \log p(\mathbf{x} \mid \tilde{\mathbf{x}}) = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) - \nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbf{x} - \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}])/\sigma^2$。利用 $\nabla p = p\, \nabla \log p$ 在积分号下求导，得后验均值的雅可比矩阵：

<!--en:f434c58a-->
减去 $\tilde{\mathbf{x}}$ 的雅可比矩阵 $\mathbf{I}$ 并除以 $\sigma^2$ 即得 :eqref:`eq_mdl-noised-curvature`。协方差矩阵半正定，由此得出曲率上界。$\blacksquare$

<!--en:345fc9f6-->
加噪密度的弯曲程度绝不会超过它自身所加的噪声：它的任何峰都不会比平滑它的那个高斯核更窄。对高斯数据，:eqref:`eq_mdl-noised-curvature` 的右端为 $-\tfrac{1}{\sigma^2} + \tfrac{v}{\sigma^2 (v + \sigma^2)} = -\tfrac{1}{v + \sigma^2}$，正是 $\log \mathcal{N}(0, v + \sigma^2)$ 的曲率。

<!--en:e4407508-->
### 一维最小二乘分数拟合

<!--en:a1aa3900-->
高斯分布的分数是线性的，单参数模型就能表示。那么，在含噪样本对上做最小二乘，也能准确恢复弯曲的分数吗？数据仍取上一节的混合分布 $p = \tfrac12 \mathcal{N}(-2, 0.5^2) + \tfrac12 \mathcal{N}(2, 0.5^2)$，加噪水平为 $\sigma = 0.5$。加噪使每个分量的方差增加 $\sigma^2$，因此 $p_\sigma$ 仍是混合分布，分量方差为 $0.25 + 0.25 = 0.5$。如 :numref:`sec_mdl-score-function` 所推导，均值为 $\pm\mu$、公共分量方差为 $v$ 的对称混合分布的分数为 $(\mu \tanh(\mu x/v) - x)/v$。代入 $\mu = 2$、$v = 0.5$，目标曲线为

<!--en:048cd611-->
在每个峰附近它接近单个分量的线性分数 $-(\tilde x \mp 2)/0.5$；在两峰之间，它从 $\tilde x = -0.45$ 处的约 $-2.9$ 攀升至 $\tilde x = 0.45$ 处的 $+2.9$，将点推出山谷。

<!--en:9499493c-->
这里的模型不是神经网络，而是 17 个固定基函数的线性组合：均匀分布在 $[-4.5, 4.5]$ 上、宽度为 $0.6$ 的十六个高斯鼓包，加上恒等函数 $x$。之所以这样选，是因为拟合 DSM 损失 :eqref:`eq_mdl-dsm-loss` 就化为样本对 $(\tilde x, -\epsilon/\sigma)$ 上的普通最小二乘，`np.linalg.lstsq` 可以精确求解：拟合与真实分数之间的任何差距都纯粹是抽样误差，没有优化器可以归咎。抽取噪声几乎零成本，因此我们对 4,096 个干净点各加噪四次，在共 16,384 个样本对上拟合模型，将其与解析分数比较，并在远离数据之处（$x = 8$）评估两者。打印出的均方误差是 $2J_{\mathrm{DSM}}$，即回归引理所分解的量。

<!--en:11ca79b0-->
图像展示了回归所看到的全部信息：一团在每个 $\tilde x$ 处纵向散布数个单位的目标点 $-\epsilon/\sigma$。穿过点云正中的条件均值就是 $p_\sigma$ 的分数，而最小二乘拟合紧贴其上。打印输出完全符合回归引理。由数值求积算得的总体下界 :eqref:`eq_mdl-dsm-floor`（即 $\tfrac{1}{\sigma^2} - \mathbb{E}_{p_\sigma}(\nabla\log p_\sigma)^2$）为 $2.11$，代表点云围绕曲线的均方纵向散布。拟合结果与精确分数的均方误差都在这一下界的十分之一以内，且彼此相差仅约百分之一。两者都不必正好落在 $2.11$ 上，因为它们都是在单次抽样样本对上求平均，而该均值会随抽样波动。真正区分拟合与精确分数的是*超额风险*（excess risk），即引理的第一项，约为 $0.01$，不到下界的百分之一。

<!--en:7fab15e8-->
最后一个数字暴露了该方法的局限。没有任何加噪样本对落在 $|\tilde x| \approx 5$ 之外，因此在 $x = 8$ 处，拟合值完全取决于基函数如何外推。打印值可能恰好接近精确值 $-12$，也可能相去甚远，单次拟合看不出规律。为此我们将实验重复二十次，每次重新抽取数据与噪声，记录精确分数的均方误差（看单次抽样对它的扰动有多大），以及拟合在两个点上的取值：一是右峰侧翼样本充裕处的 $x = 1$，二是毫无样本的 $x = 8$。

<!--en:b3dc2877-->
在二十次抽样中，精确分数均方误差的标准差为 $0.03$ 到 $0.05$，可见单次样本对抽样只能把误差下界定到百分之几的精度（练习 :exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` 从单次样本得出了相同量级）。在 $x = 1$ 处，二十次拟合全部落在精确分数 $+2.0$ 上下约十分之二以内；而在 $x = 8$ 处，它们散布在数十个单位的范围内且正负兼有——在某些抽样中拟合分数甚至为正，指向*背离*数据的方向。回归对从未见过样本的区域毫无主见，却照样会返回一个数值。最小二乘只在样本对落足之处约束拟合，因此从远离数据处出发的采样器会在那里遭遇任意乱指的向量场。

<!--en:942f660d-->
## 基于分数的采样

<!--en:8428f227-->
上一节的采样器需要前向过程所有噪声水平上的分数。但如果只掌握单一噪声水平的分数——甚至直接拥有 $p$ 本身的精确分数——我们仍然可以采样，而且根本不需要前向过程。这种方法以 Paul Langevin 命名，他在 1908 年用外力加随机踢动描述了流体中粒子的运动。

<!--en:9c98222f-->
### 朗之万动力学

<!--en:2f47ba16-->
设想一个粒子沿对数密度向上漂移，同时不断受噪声推挤。漂移把它拉向高密度区，噪声则阻止它坍缩到峰顶。**朗之万动力学**（Langevin dynamics）是如下 SDE：

<!--en:e3ebc585-->
其漂移为分数的一半，噪声为标准布朗运动 $\mathbf{W}$。我们的断言是：$p$ 正是它的平稳分布律。

<!--en:057214b1-->
对高斯分布 $p = \mathcal{N}(0, v)$（分数为 $-x/v$），这一点我们早已知道。此时 :eqref:`eq_mdl-langevin` 化为 $dX = -\tfrac{X}{2v}\, dt + dW$，即 Ornstein–Uhlenbeck 过程。OU 过程 $dX = -\theta X\, dt + g\, dW$ 的平稳分布律为 $\mathcal{N}(0, g^2/(2\theta))$（:numref:`sec_mdl-ornstein-uhlenbeck`），代入 $\theta = 1/(2v)$ 与 $g = 1$ 恰好得到方差 $v$。下面的命题将这一事实推广到分数至多线性增长的光滑目标分布。

<!--en:fb9bc8e8-->
**命题（平稳性）**。*设 $p$ 为光滑正密度，其分数 $\nabla \log p$ 局部利普希茨且至多线性增长，从而 :eqref:`eq_mdl-langevin` 存在唯一不爆炸的解，且其福克–普朗克方程对任意初始密度均有唯一解。若 $\mathbf{X}_0 \sim p$，则对所有 $t \ge 0$ 有 $\mathbf{X}_t \sim p$。*

<!--en:ecb486c2-->
**证明**。对单位扩散的 SDE $d\mathbf{X} = \mathbf{b}\, dt + d\mathbf{W}$，$\mathbf{X}_t$ 的密度 $q_t$ 满足福克–普朗克方程 $\partial_t q = -\nabla \cdot (q\, \mathbf{b}) + \tfrac12 \Delta q$（:numref:`sec_mdl-fokker-planck`）。代入 $\mathbf{b} = \tfrac12 \nabla \log p$ 和 $q = p$，并利用 $p\, \nabla \log p = \nabla p$：

<!--en:dfd7d3d9-->
因此 $q_t \equiv p$ 满足初值为 $p$ 的方程。解的唯一性将“$p$ 满足方程”转化为“$\mathbf{X}_t$ 的分布律就是 $p$”。$\blacksquare$

<!--en:d1c0df54-->
漂移把概率质量推向对数密度高处的速率，恰好与噪声将其摊开的速率相抵。不过，平稳性尚未说明从其他分布出发的链会怎样，而采样器总是从其他分布出发的。对于满足命题条件（光滑、正密度且分数至多线性增长）的目标，$\mathbf{X}_t$ 的分布律确实从任意起点都收敛到 $p$ :cite:`Roberts.Tweedie.1996`，此处不作证明。收敛需要多长时间则是另一回事，下面的实验将直接测量它。

<!--en:0a7df5c6-->
为了采样，我们将其离散化。步长为 $h$ 的 :eqref:`eq_mdl-langevin` 的欧拉–丸山步即**朗之万采样器**（Langevin sampler）：

<!--en:4f35355f-->
它只需要一个分数 $\mathbf{s}$（精确的或学得的）。离散化后的马尔可夫链并不继承原 SDE 的精确平稳性。对高斯分布，该步为线性递推 $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$，其平稳方差 $V$ 满足 $V = (1 - \tfrac{h}{2v})^2 V + h$，解得 $V = v/(1 - h/(4v))$，可见采样器将方差高估了约 $h/4$（练习 :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity` 测量了这一偏差）。

<!--en:eeefe5b4-->
单峰高斯分布掩盖了真正的困难。现在把 :numref:`sec_mdl-time-reversal` 中的不对称混合分布 $p = 0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$ 交给采样器，而且直接提供 $p$ 的精确分数而非拟合分数，以确保任何问题都纯粹来自采样器本身。无论权重如何，$p$ 有五分之一的质量位于原点右侧，且 $\mathbb{E}X^2 = 4 + 0.25 = 4.25$。我们以步长 $h = 0.01$ 运行 10,000 条链共 2,000 步，分别从三种起点出发：宽分布 $\mathcal{N}(0, 3^2)$、左峰均值与右峰均值。看输出前不妨猜一猜：宽起点有多少比例最终落在原点右侧？从一侧峰出发的链又有多少跨到了另一侧？

<!--en:e796afd2-->
从重峰出发的 10,000 条链中，只有大约二百分之一最终跨到了另一侧；从轻峰出发的链中，也只有大约四十分之一到五十分之一跨过去。山谷里的密度极小，且漂移把链死死拉回它出发的那个峰。翻越山谷需要一连串罕见的同向噪声踢动，等待时间随 $-\log p$ 势垒高度呈指数增长。

<!--en:32ceb6e2-->
两个跨峰比例不同，这本是理所当然的。在平衡态下，从左到右与从右到左的概率流量必须相等，因此质量只有重峰四分之一的轻峰，其向外跨出的速率必须是重峰的四倍。采样器的速率比大致正确，但绝对值实在太小了。一个两态系统遗忘初始比例的速率等于两个转移速率之和，而打印出的两个比例相加每次运行只有约 $0.03$。也就是说，比例误差每缩小 $e$ 倍需要约 $2{,}000/0.03 \approx 67{,}000$ 步，超过我们整个运行长度的三十倍。

<!--en:e2c48d04-->
这改变了我们解读第一行输出的方式。二阶矩与 $4.25$ 吻合到百分之几以内（10,000 条链的抽样误差，步长偏差 $h/4 \approx 0.0025$ 远小于此）：每条链都在各自落入的峰内达到了局部平衡。但几乎一半的链停在了原点右侧，而 $p$ 在那里其实只有五分之一的质量。因为起点对称，每条链顺坡滑进各自那一侧的峰后就再也出不来了。最终比例反映的是起点的比例，而不是 $p$ 的比例（:numref:`sec_diffusion-denoising` 在三峰分布上用学得的分数测到了同样的盲区）。

<!--en:587a7600-->
一条链忘掉起点所需的时间称为*混合时间*（mixing time）。混合缓慢是 SDE 本身的性质，缩小步长无法解决它——缩小步长只能消除离散化偏差。

<!--en:9bdd861c-->
### 单一噪声水平的局限

<!--en:2d4b4db7-->
至此，单一噪声水平上的分数已经在三个方面受挫。第一，在没有加噪样本对落足的区域，学得的分数任意乱指。第二，即便拥有精确分数，朗之万动力学也几乎无法翻越峰间山谷。第三，它的样本保留的是起点的峰比例：在只占五分之一质量的峰里塞进了近一半样本。第三个失败并不全怪采样器——在相距甚远的多峰混合分布有质量的地方，无论权重如何，分数都几乎等同于最近单峰的分数（:numref:`sec_mdl-fisher-divergence`）：低噪声下的分数几乎不记录峰权重。

<!--en:9685c48e-->
:numref:`sec_mdl-time-reversal` 中的反向采样器从同样对称的起点面对同一个不对称混合分布，却准确地把五分之四的质量送回了左侧。它拥有朗之万动力学所缺乏的东西：所有噪声水平上的分数。它的比例是在中等噪声阶段定下来的——那时两个分量仍彼此重叠，但各自的拉力已经分化，权重由此决定了粒子的去向。

<!--en:f91203c6-->
一列递减的噪声水平同时破解了全部三大局限。在较大的 $\sigma$ 下，加噪密度没有山谷，且加噪样本对铺满了采样器会访问的整个区域。对对称混合分布，$p_\sigma$ 的分量方差为 $0.25 + \sigma^2$，一旦分量标准差达到中心到各峰的距离 $2$（见上一节的练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`），即 $\sigma \ge 1.94$ 时，它就变为单峰。权重不等时山谷会更早消失。随着 $\sigma$ 缩小，细节逐步浮现，而早已按正确比例分配到两峰的采样器只需在局部精修即可。

<!--en:ab960d69-->
*退火朗之万动力学*（annealed Langevin dynamics）:cite:`song2019generative` 沿这样一列噪声水平逐级向下运行采样器，每一级使用对应水平的分数。练习 :exref:`ex_mdl-score-matching-diffusion-flow-annealing` 用这种方法把链从单峰陷阱中解放出来，而 :numref:`sec_diffusion-gaussian-paths` 展示了这一序列能够恢复不等权重。但逐个挑选噪声水平留下了两个悬而未决的问题：如何安排它们的间距，以及如何从一级过渡到下一级。前向过程一举解决了这两个问题：它提供了连续的噪声水平谱，而它的时间反演本身就是采样器。

<!--en:56a53d9a-->
## 跨噪声水平的分数

<!--en:eeb352c8-->
从这里开始，模型是一个以噪声水平为第二输入的单一向量场 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t)$，通过下一小节的损失在所有噪声水平上同时训练。采样器则是我们最初的那两种：:numref:`sec_mdl-time-reversal` 中的反向时间 SDE 和 :numref:`sec_mdl-probability-flow-ode` 中的概率流 ODE。

<!--en:b561bbb5-->
### 前向过程与噪声条件损失

<!--en:48334e94-->
DSM 需要给定干净点时加噪点的条件分布，而且需要它是高斯分布以使回归目标显式可得。正如 :numref:`sec_mdl-ornstein-uhlenbeck` 对 OU 过程所证明的，凡是漂移关于 $\mathbf{x}$ 线性且噪声幅度不依赖 $\mathbf{x}$ 的 SDE，其转移核都是高斯的。:numref:`sec_mdl-sdes` 中的两个标准前向过程都属于此类，它们的转移核可以统一写作

<!--en:6151b804-->
系数 $\alpha_t$ 衰减信号，$\sigma_t$ 缩放噪声。两个过程只在这一对系数上有所不同。

<!--en:b5a1a6b8-->
* **方差爆炸（VE）** SDE $d\mathbf{X} = \sqrt{\tfrac{d}{dt}\sigma^2(t)}\; d\mathbf{W}$（其中 $\sigma^2(t)$ 递增且 $\sigma(0) = 0$）只加噪声而不衰减数据：$\alpha_t = 1$、$\sigma_t = \sigma(t)$。它是退火朗之万动力学所沿用的递减噪声序列的连续版本。

<!--en:550938de-->
* **保方差（VP）** SDE 是带时变速率的 Ornstein–Uhlenbeck 过程：

  $$
  d\mathbf{X} = -\tfrac12 \beta(t)\, \mathbf{X}\, dt + \sqrt{\beta(t)}\; d\mathbf{W},
  $$

  其中 $\alpha_t = e^{-\frac12 \int_0^t \beta(r)\, dr}$、$\sigma_t^2 = 1 - \alpha_t^2$，使单位方差数据在任意时刻 $t$ 都保持单位方差（:numref:`sec_mdl-sdes`）。

<!--en:dacf9567-->
本节其余部分均采用 VP 过程。VE 过程后面还会出现一次——作为使 DDIM 变得极其简洁的坐标系。

<!--en:9328ca53-->
在每个 $t$ 处都有高斯转移核，条件分数即为 $-\boldsymbol{\epsilon}/\sigma_t$，DSM 直接适用于每一级。以权重 $w(t) > 0$ 对各噪声水平取平均，即得**噪声条件 DSM 损失**（noise-conditional DSM loss）：

<!--en:6d73fc52-->
其中 $t$ 在训练区间上均匀抽取。每次抽取 $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ 即构成一个回归样本对。这就是本节后续使用的损失函数。至于权重的选择，初读时可视作细节。

<!--en:449328d0-->
权重决定的是网络优先服务哪些噪声水平，而不是它学什么。对任意正权重 $w$，由每个噪声水平上的 Vincent 定理，总体极小值点在所有 $t$ 处都是 $\mathbf{s}(\cdot, t) = \nabla \log p_t$（假设网络表达能力足够）。权重改变的是各层级对总损失的贡献大小。由 :eqref:`eq_mdl-dsm-floor`，层级 $t$ 的误差下界为 $d/\sigma_t^2 - \mathbb{E}\|\nabla \log p_t\|^2$，在 $\sigma_t$ 很小时按 $d/\sigma_t^2$ 增长，因此不加权的损失会被噪声最小的层级完全主导。

<!--en:6dc1a85b-->
有两种标准权重。下一小节的离散时间模型取 $w(t) = \sigma_t^2$，正好抵消上述增长，使每个噪声水平贡献同量级的损失。

<!--en:c84501fa-->
另一种是*似然加权*（likelihood weighting）$w = g^2$（前向 SDE 扩散系数的平方），在此权重下分数误差直接控制似然：以该权重对分数平方误差跨层级积分，就能给出数据分布到反向时间 SDE 所定义模型之 KL 散度的上界（除去 $p_T$ 与采样器初始高斯之间失配的那一项，见练习 :exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`）。但我们实际可算的损失在该误差之外还叠着不可约下界，而在似然加权下这个下界很棘手：对 VP 过程，$g^2 = \beta$，加权下界在 $t \to 0$ 时按 $d/t$ 增长，积到 $t = 0$ 会发散。因此训练必须从某个小正时刻 $\varepsilon > 0$ 开始（练习 :exref:`ex_mdl-score-matching-diffusion-flow-weightings`）。

<!--en:561f34bf-->
生成过程不需要任何新东西，只需把两个采样器中的精确分数换成学得的向量场。对 $[0, T]$ 上的前向 SDE $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\, dt + g(t)\, d\mathbf{W}$，我们从近似 $p_T$ 的高斯分布出发，将反向时间 SDE（:numref:`sec_mdl-time-reversal`）或概率流 ODE（:numref:`sec_mdl-probability-flow-ode`）从 $t = T$ 积分至 $0$：

<!--en:34cb312c-->
其中 $\bar{\mathbf{W}}$ 是沿时间反向运行的布朗运动。对 VP 过程，有 $\mathbf{f} = -\tfrac12 \beta \mathbf{x}$ 和 $g^2 = \beta$。

<!--en:4a477ee6-->
由此可见，一个扩散生成模型就是一个三元组：前向过程、学得的分数与采样器。:numref:`fig_mdl-dyn-noising-denoising` 在二维空间中展示了这三者的协同运作，可与 :numref:`fig_mdl-dyn-forward-reverse` 中的前向与反向密度相互对照。

<!--en:ea695284-->
![双月分布（two-moons）在 VP 前向过程下于 $t/T = 0$、$0.02$ 和 $1$ 时刻的演化（上行，从左到右），逐渐趋近各向同性高斯分布。下行按逆序（从右到左）穿越相同边缘分布；短箭头表示加噪数据精确分数 $\nabla\log p_t$ 的方向。高噪声时分数把点拉向原点，低噪声时指向数据流形。](../img/mdl-dyn-noising-denoising.svg)

<!--en:02d00894-->
### DDPM 与保方差 SDE

<!--en:a5c9afc2-->
去噪扩散概率模型（DDPM）:cite:`ho2020denoising` 写在离散时间里，乍看像是一套独立构造。它包含三个部分——加噪链、损失与采样器——而每一部分其实都是我们已经掌握的对象。加噪链是一条共 $N = 1000$ 步、调度为 $\beta_1, \ldots, \beta_N \in (0, 1)$ 的马尔可夫链：

<!--en:9bd9454b-->
每一步略微收缩状态并加入一点噪声。在本小节与下一小节中，$t$ 表示离散层级 $t = 0, 1, \ldots, N$，层级 $t$ 对应 SDE 的时刻 $t\, \Delta$（其中 $\Delta = T/N$）。

<!--en:416208ec-->
这条链与 VP-SDE 有何关系？取 $\beta_t = \beta((t-1)\Delta)\, \Delta$，该步在 $\beta_t$ 的一阶项上与 VP-SDE 的欧拉–丸山步 $(1 - \tfrac12 \beta_t)\, \mathbf{x}_{t-1} + \sqrt{\beta_t}\, \boldsymbol{\epsilon}_t$ 一致。不仅如此，正如 :numref:`sec_mdl-euler-maruyama` 对常速率情形所证，它甚至是 VP 过程在几乎等长区间上的*精确*转移！任意两个时刻之间的 VP 转移核都具有从 $0$ 出发的形式，只是把 $\beta$ 的积分区间换成这两时刻之间。取满足 $\int \beta(r)\, dr = -\log(1 - \beta_t)$ 的区间，其转移核均值系数为 $e^{-\frac12 \int \beta} = \sqrt{1 - \beta_t}$，方差为 $1 - (1 - \beta_t) = \beta_t$，正好是给定 $\mathbf{x}_{t-1}$ 时 :eqref:`eq_mdl-ddpm-forward` 的分布律。对标准调度的最大步 $\beta_t = 0.02$，该区间上的 $\int \beta = 0.0202$，几乎等于 $0.02$。因此 DDPM 链正是在离散时刻观测到的 VP 过程，给定 $\mathbf{x}_0$ 时 $\mathbf{x}_t$ 的分布律即从 $0$ 出发的 VP 转移核。这是本小节最值得记住的结论，DDPM 训练损失由此两行即出。用 DDPM 自身的记号，也可以不借助 SDE 直接在链上验证该边缘分布。

<!--en:e18c61b2-->
**命题（$\bar{\alpha}$-边缘分布）**。*记 $\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)$。则给定 $\mathbf{x}_0$ 时，*

<!--en:1d6a08de-->
**证明**。对 $t$ 归纳；$t = 0$ 时 $\bar\alpha_0 = 1$，显然成立。假设 :eqref:`eq_mdl-ddpm-marginal` 在 $t - 1$ 处成立，代入 :eqref:`eq_mdl-ddpm-forward`：

<!--en:b15edeeb-->
其中 $\boldsymbol{\epsilon}'$ 与 $\boldsymbol{\epsilon}_t$ 为独立标准高斯变量。独立高斯变量之和仍服从高斯分布，方差为两者之和 $(1 - \beta_t)(1 - \bar{\alpha}_{t-1}) + \beta_t = 1 - (1 - \beta_t)\bar{\alpha}_{t-1} = 1 - \bar{\alpha}_t$，且 $(1 - \beta_t)\bar{\alpha}_{t-1} = \bar{\alpha}_t$。$\blacksquare$

<!--en:69cb532b-->
按上一小节的转移核记号，DDPM 有 $\alpha_t = \sqrt{\bar{\alpha}_t}$ 与 $\sigma_t = \sqrt{1 - \bar{\alpha}_t}$。因此训练时从不需要模拟整条马尔可夫链：只需用 :eqref:`eq_mdl-ddpm-marginal` 一步跳到任意层级；又因转移核是高斯的，DSM 直接适用，条件分数为 $-\boldsymbol{\epsilon}/\sigma_t$。通过噪声预测网络参数化分数模型 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$，便有

<!--en:486594bc-->
可见 DDPM 的*简单损失*（simple loss）$\tfrac12\mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \|^2$ 就是取权重 $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$ 的噪声条件 DSM 损失 :eqref:`eq_mdl-ncsm-loss`。“预测你加入的噪声”本质上就是以抵消下界 $1/\sigma_t^2$ 增长之权重进行的去噪分数匹配，使每一级都贡献 $d$ 量级的损失。（给阅读 :cite:`ho2020denoising` 原文的读者提个醒：原论文用 $\alpha_t$ 表示 $1 - \beta_t$，而本文的 $\alpha_t$ 是信号系数 $\sqrt{\bar\alpha_t}$，且原文简单损失前没有我们的因子 $\tfrac12$。）

<!--en:ce3bfc89-->
第三部分是采样器。*祖先采样*（ancestral sampling）从 $N$ 逐级倒推至 $1$：

<!--en:f135fc94-->
最后一步不加噪声。在 $\beta_t$ 的一阶项上，这就是 $\mathbf{x}_t + \tfrac12 \beta_t \mathbf{x}_t + \beta_t \mathbf{s}_{\boldsymbol{\theta}} + \sqrt{\beta_t}\, \boldsymbol{\xi}$，即 VP 过程在 :eqref:`eq_mdl-score-samplers` 中反向 SDE 的欧拉–丸山步。该模型最初是通过另一条路线推导出来的 :cite:`sohl2015deep,ho2020denoising`——作为潜变量模型对数似然的变分下界（这正是 :numref:`sec_diffusion-design-space` 所走的路线），最终给出相同的回归形式，只是各层级权重不同。

<!--en:c15f9050-->
下面的采样器采用标准调度：$\beta_t$ 在 $N = 1000$ 级上从 $10^{-4}$ 线性增至 $0.02$。VP 过程面向单位方差数据，因此从此处起我们将混合分布*标准化*：除以 $\sqrt{4.25}$，使两峰位于 $\pm 2/\sqrt{4.25} = \pm 0.970$，分量标准差为 $0.243$。在运行采样之前，先审视调度本身：我们打印三个层级上的 $\bar\alpha_t$，以及首末两级的噪信比 $\sqrt{(1 - \bar\alpha_t)/\bar\alpha_t}$——下一小节将把它当作时间变量。

<!--en:61faaf07-->
信号起初衰减缓慢，最终彻底消逝。在 $t = 100$ 时，$\bar{\alpha} = 0.897$，加噪分布仍明显双峰，两峰位于 $\pm\sqrt{0.897} \cdot 0.970 = \pm 0.92$，分量标准差为 $\sqrt{0.897 \cdot 0.243^2 + 0.103} = 0.39$。到 $t = N$ 时，$\bar\alpha_N \approx 4 \times 10^{-5}$，无论原始数据如何，样本都已变为标准高斯。从第一级到最后一级，噪信比从 $0.01$ 暴增至 $157$，跨越四个数量级。

<!--en:178a0882-->
## 确定性采样与引导

<!--en:de3cc786-->
祖先采样每一级都要调用一次网络，生成一个样本需要 $N = 1000$ 次调用。同一个网络能否用少得多的调用次数生成样本？DDIM 做到了，而背后的原因只是关于 ODE 求解器的一个事实。我们先在精确分数上证明它，再在拟合分数上运行一次 DDIM，最后探讨把采样器引向特定类别时它究竟在追踪什么分布。

<!--en:b633571d-->
### 去噪扩散隐式模型

<!--en:92be2562-->
概率流 ODE 是确定且光滑的，因此用稀疏的层级网格就应该足以积分它。去噪扩散隐式模型（DDIM）:cite:`Song.Meng.Ermon.2020` 通过一种复用已训练噪声预测网络、允许跨级跳跃的更新实现了这一点。在层级 $t$，网络的噪声估计通过反解边缘关系 :eqref:`eq_mdl-ddpm-marginal` 给出对干净样本的一个猜测：

<!--en:f56f70f6-->
为了跳到任意更早的层级 $t' < t$，DDIM 用这一猜测与*同一个*噪声估计，换上层级 $t'$ 的系数来重构样本：

<!--en:e38095ca-->
这一更新是确定性的：没有新噪声注入。按字面理解，它把样本沿样本对 $(\hat{\mathbf{x}}_0, \boldsymbol{\epsilon}_{\boldsymbol{\theta}})$ 的前向曲线 $\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\epsilon}$ 移动。但最小二乘训练出的网络返回的是条件均值 $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$，而非当初产生该样本的那一次噪声抽样，且这一估计会随层级变化。那么，DDIM 究竟在积分哪个方程？跨出一大步又会引入多大误差？

<!--en:16aa4b71-->
一次坐标变换同时回答了这两个问题。将方程除以 $\sqrt{\bar\alpha_t}$。重标度后的点 $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ 等于 $\mathbf{x}_0 + \bar\sigma_t \boldsymbol{\epsilon}$，其中 $\bar\sigma_t = \sqrt{(1 - \bar{\alpha}_t)/\bar{\alpha}_t}$ 正是前面随调度打印出的噪信比。在这套坐标里，VP 过程变成了 VE 过程——干净数据加上尺度为 $\bar\sigma$ 的噪声，从第一级的 $0.01$ 增长到最后一级的 $157$。噪声调度仅仅决定了网格访问哪些 $\bar\sigma$ 值。（$\bar{\mathbf{x}}_t$ 与 $\bar\sigma_t$ 上的横线标记重标度后的点及其噪声水平，而 $\bar\alpha_t$ 上的横线沿用 DDPM 记号，含义不同。）

<!--en:897a729c-->
**命题（DDIM 即欧拉法）**。*在坐标 $(\bar\sigma, \bar{\mathbf{x}})$ 下，DDIM 更新 :eqref:`eq_mdl-ddim-update` 写作*

<!--en:2544ed25-->
*即 ODE $d\bar{\mathbf{x}}/d\bar\sigma = \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 的一步欧拉更新。若 $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 为精确噪声预测 $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$，则该 ODE 正是在坐标 $(\bar\sigma, \bar{\mathbf{x}})$ 中写出的 VP 过程概率流 ODE。*

<!--en:907bf4ea-->
**证明**。第 (i) 步是代数整理；实质在于 (ii) 和 (iii)，它们证明概率流 ODE 在新坐标下恰好呈现这一形式。在 (ii) 中，$t$ 是 SDE 的连续时间。

<!--en:9db20bb9-->
(i) 将 :eqref:`eq_mdl-ddim-update` 除以 $\sqrt{\bar\alpha_{t'}}$，并代入 $\hat{\mathbf{x}}_0 = \bar{\mathbf{x}}_t - \bar\sigma_t \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$，得 $\bar{\mathbf{x}}_{t'} = \hat{\mathbf{x}}_0 + \bar\sigma_{t'}\boldsymbol{\epsilon}_{\boldsymbol{\theta}} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$。

<!--en:5f8a23af-->
(ii) 对 :eqref:`eq_mdl-score-samplers` 中的 VP 概率流 ODE $d\mathbf{x}/dt = -\tfrac12\beta\mathbf{x} - \tfrac12\beta\nabla_{\mathbf{x}}\log p_t$ 做变量替换，其中 $\alpha_t = \sqrt{\bar\alpha(t)}$、$\bar\alpha(t) = e^{-\int_0^t\beta}$。记 $\bar p_t$ 为 $\bar{\mathbf{x}}_t$ 的密度，则 $\nabla_{\mathbf{x}}\log p_t = \nabla_{\bar{\mathbf{x}}}\log\bar p_t/\sqrt{\bar\alpha}$。由于 $d\sqrt{\bar\alpha}/dt = -\tfrac12\beta\sqrt{\bar\alpha}$，收缩项正好抵消，得 $d\bar{\mathbf{x}}/dt = -\tfrac{\beta}{2\bar\alpha}\nabla\log\bar p_t$。又由 $\bar\sigma^2 = 1/\bar\alpha - 1$ 得 $d\bar\sigma/dt = \beta/(2\bar\alpha\bar\sigma)$，两式相除即得 $d\bar{\mathbf{x}}/d\bar\sigma = -\bar\sigma\, \nabla \log \bar p(\bar{\mathbf{x}})$。

<!--en:a6d8c079-->
(iii) 对转移核 $\mathcal{N}(\mathbf{x}_0, \bar\sigma^2\mathbf{I})$ 应用 Tweedie 公式得 $\mathbb{E}[\mathbf{x}_0 \mid \bar{\mathbf{x}}] = \bar{\mathbf{x}} + \bar\sigma^2\nabla\log\bar p$，于是 $\mathbb{E}[\boldsymbol{\epsilon} \mid \bar{\mathbf{x}}] = (\bar{\mathbf{x}} - \mathbb{E}[\mathbf{x}_0\mid\bar{\mathbf{x}}])/\bar\sigma = -\bar\sigma\nabla\log\bar p$，恰好是 (ii) 的右端。以 $\bar{\mathbf{x}}_t$ 为条件等价于以 $\mathbf{x}_t$ 为条件。$\blacksquare$

<!--en:e4cceada-->
由此可见，DDIM 是在以噪声水平为时钟的坐标系中求解概率流 ODE 的一阶求解器。它的误差就是欧拉误差：在一步跨步内固定 $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$，而精确的 $\hat{\boldsymbol{\epsilon}}$ 却沿轨迹变化。下面两条推论标出了这一误差的两个极端。

<!--en:385f5529-->
**推论（单点质量积分无误差）**。*若数据是单个点 $\mathbf{x}_0$，则使用精确 $\hat{\boldsymbol{\epsilon}}$ 的任意长度 DDIM 跨步都精确落在概率流轨迹上。* 此时 $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$，而沿 $d\bar{\mathbf{x}}/d\bar\sigma = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ 的解，比值 $(\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ 为常数。对常右端项，一步欧拉法是精确的。

<!--en:0c5be765-->
**推论（高斯数据会收缩）**。*对数据 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，精确流是恒等映射，但使用精确噪声预测的一步 DDIM 跨步会将每个样本乘以*

<!--en:e9d3fda4-->
*对任意正长度跨步，该因子均严格小于 $1$。* VP 过程保持这类数据不变：每一级的边缘分布都是 $\mathcal{N}(\mathbf{0}, \mathbf{I})$，分数为 $-\mathbf{x}$，概率流漂移 $-\tfrac12 \beta \mathbf{x} - \tfrac12 \beta (-\mathbf{x})$ 恒为零，因此精确流中没有任何样本移动。由 Tweedie 公式有 $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \sqrt{1 - \bar\alpha_t}\, \mathbf{x}_t$，代入 :eqref:`eq_mdl-ddim-update` 即得上述收缩因子。记 $\bar\alpha_t = \cos^2\phi_t$，它就化为前进角度的余弦值。在重标度坐标中，精确解满足 $\bar{\mathbf{x}} \propto \sqrt{1 + \bar\sigma^2}$，因此 $\hat{\boldsymbol{\epsilon}} = \bar\sigma\bar{\mathbf{x}}/(1 + \bar\sigma^2)$ 沿轨迹变化；在一步跨步内固定它便削去了过多的信号，收缩倍数正好是上述因子。

<!--en:b2f47474-->
推论给出了单步收缩因子。跨越整次采样运行，各步因子相乘；我们计算 DDPM 调度上 10、50 和 999 次等距跨步的乘积（999 步即逐级走完 1,000 个层级）。在非高斯数据上，这种误差还剩下多少？为此，我们在标准化混合分布上用精确噪声预测 $\hat{\epsilon} = -\sqrt{1 - \bar\alpha_t}\, \nabla \log p_t$ 运行 DDIM（层级 $t$ 的加噪分布峰位在 $\pm\sqrt{\bar\alpha_t}\, m$、分量方差为 $\bar\alpha_t v_0 + 1 - \bar\alpha_t$，其中干净参数 $m = 0.970$、$v_0 = 0.243^2$）。从相同的初始噪声抽样出发，我们用两种指标将 10 步和 50 步与 999 步对比：配对终点之间的平均距离，以及两批样本之间的 Kolmogorov–Smirnov（KS）统计量（经验分布函数的最大差距）。

<!--en:77b278ab-->
10 步跨步将单位方差高斯数据收缩为 $0.832$ 倍，50 步为 $0.964$ 倍，999 步为 $0.998$ 倍。这些因子完全确定，由于噪声预测精确，它们纯粹度量欧拉误差。步数增加五倍使缺口从 $0.17$ 缩小到 $0.04$，完全符合一阶方法的规律。混合分布的表现如出一辙：10 步跨步的平均终点距 999 步结果相差 $0.08$（而两峰位于 $\pm 0.97$），KS 统计量也是 $0.08$；50 步将这两个数字双双压低到约 $0.02$。:numref:`fig_mdl-dyn-ddim-strides` 绘出了这两项实验。

<!--en:1f4cadbb-->
![(a) 标准化混合分布中每对前向样本 $(x_0,\epsilon)$ 各自拥有一条曲线；蓝色样本对跨过了山谷。从同一噪声端点出发，使用精确噪声预测的 DDIM 沿概率流 ODE（10 步跨步为圆点，999 步逐级为虚线）进入另一侧峰：它从未见过样本自己的前向曲线。(b) 对单位方差高斯数据，精确流是恒等映射（虚线）；使用精确噪声预测的 10 步 DDIM 将每个样本收缩 $0.83$ 倍，正是高斯推论给出的欧拉误差。](../img/mdl-dyn-ddim-strides.svg)

<!--en:10554afc-->
图 (a) 回答了前面按字面解读更新公式时的疑问：样本沿着穿过其噪声端点的概率流轨迹前进，而不是沿着当初生成它的前向曲线返回。DDIM 位于反向过程族（:numref:`sec_mdl-time-reversal`）的确定性一端；该族各成员按需重新注入不同强度的噪声，并共享前向过程的单时刻边缘分布，因此一个训练好的网络可以服务全部成员。:numref:`sec_diffusion-samplers` 讨论如何在它们之间抉择。

<!--en:39894750-->
### 在拟合分数上运行 DDIM

<!--en:e5d281c8-->
到此为止，每个采样器拿到的都是精确分数。现在我们在曾击败朗之万动力学的数据上真正学一个分数并用它采样：位于 $-m$ 与 $+m$ 的标准化双峰，重赋权重使左峰占 $0.8$、右峰占 $0.2$。

<!--en:90df1cc6-->
模型沿用在单噪声水平上奏效的 17 个固定基函数，现在针对 50 步 DDIM 所访问的 50 个层级分别独立拟合。在每一级，我们将 4,096 个干净抽样各加噪四次，并将噪声 $\epsilon$ 回归到加噪点的特征上（在 $\sqrt{4.25}\, x_t$ 处求值，使高斯鼓包像覆盖原始数据那样覆盖标准化数据）。对于某一级没有任何样本对落入的鼓包，加入微小的权重衰减（:numref:`sec_weight_decay`）来约束：否则普通最小二乘会让它们的权重任意乱飘（就像前面 $x = 8$ 处的外推那样），而惩罚项把它们归零。接着从上一个代码单元的同一批噪声出发运行两次 DDIM：一次用不对称混合分布的精确噪声预测，一次用拟合的噪声预测。如果逐级回归学到了单噪声水平学不到的信息，两行输出都应给出质量为 $0.2$ 的轻峰。

<!--en:5dc41536-->
结果确实如此。两行输出都将五分之一的样本送入轻峰，误差仅百分之一二——而在单噪声水平上拥有精确分数的朗之万动力学却把近一半样本留在了轻峰。拟合采样器从未见过概率密度、分数或数字 $0.2$；它见过的只有加噪点以及制造它们的噪声。

<!--en:30f1d632-->
两行输出从完全相同的噪声出发，因此它们共同的偏差是采样器误差，而彼此之差则是拟合误差。两者共同表现出轻峰位置比 $0.97$ 略小百分之几，且重峰略窄（约 $0.23$ 对比 $0.243$）。在精确噪声预测那一行，唯一的误差就是欧拉误差，所以这正是 50 步跨步的误差，其量级与高斯推论的预期一致（收缩百分之几，50 步在高斯数据上乘以 $0.964$）。拟合本身只引入了一处可见误差：轻峰宽度变为 $0.25$ 到 $0.28$，而精确行约为 $0.24$。两个峰除了样本占比外毫无区别，因此多出的误差正源于此：最小二乘把 17 个权重主要花在样本对密集的地方，而只有五分之一的样本对落在轻峰里。KS 统计量印证了这一点：两行结果距新抽取的真实数据都只有百分之几，彼此之间也相差无几。

<!--en:6a1ccf6a-->
真正的扩散模型不会对每个层级单独拟合，而是用一个以层级为输入的网络跨层级共享权重（练习 :exref:`ex_mdl-score-matching-diffusion-flow-learned-noise`）。但其背后的回归、采样器以及这两类误差保持不变。

<!--en:52a214ed-->
### 基于贝叶斯法则的引导

<!--en:bf738c32-->
针对 $p$ 的采样器会生成 $p$ 中包含的各类样本。但我们往往只想要其中一类：某个类别的图像，或符合某段文字描述的图像。*引导*（guidance）通过修改采样器所跟随的分数，将采样引向指定类别 $y$。:numref:`sec_diffusion-images` 构建了引导采样器并在图像上实测了它们。这里我们保留可以在混合分布上手算验证的两条事实：引导就是分数上的贝叶斯法则，而且当引导强度大于一时，采样器所跟随的密度不再可能是任何加噪数据的边缘分布。

<!--en:bc1aded3-->
在等权标准化混合分布上，令 $y$ 表示“右峰”，即我们只想从单个类别 $\mathcal{N}(m, v_0)$（$m = 0.970$、$v_0 = 0.243^2$）采样。噪声水平 $t$ 上的贝叶斯法则 $p_t(\mathbf{x} \mid y) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})$ 取对数求梯度后对分数是可加的，因为证据 $p(y)$ 不依赖 $\mathbf{x}$：

<!--en:1cd41e75-->
条件分数等于无条件分数加上分类器对数概率的梯度，本节的所有采样器都可以原封不动地使用它。**分类器引导**（classifier guidance）:cite:`Dhariwal.Nichol.2021` 从含噪输入分类器 $p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t)$ 取得第二项，并乘以一个**引导强度**（guidance scale）$\gamma$：

<!--en:983d47be-->
当 $\gamma = 1$ 时它就是精确的贝叶斯法则。当 $\gamma > 1$ 时，引导向量场对应一个将分类器概率取幂后的*倾斜*（tilted）密度的分数。**无分类器引导**（classifier-free guidance，CFG）:cite:`Ho.Salimans.2022` 把 :eqref:`eq_mdl-guidance-bayes` 从右往左读，即 $\nabla \log p_t(y \mid \mathbf{x}) = \nabla \log p_t(\mathbf{x} \mid y) - \nabla \log p_t(\mathbf{x})$，从而无需单独分类器，只需一个条件分数模型 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, y)$ 与一个无条件分数模型 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)$——两者可由同一个网络提供（:numref:`subsec_diffusion-images-guided`）：

<!--en:0e102b10-->
等价地写作 $(1 - \gamma)\, \mathbf{s}_\varnothing + \gamma\, \mathbf{s}_y$，当 $\gamma > 1$ 时它沿着条件分数方向向外推。

<!--en:f38285fc-->
有一条事实限制了对 $\gamma > 1$ 的直观解释：倾斜密度 $\tilde p_t$ 通常不是*任何*干净分布的加噪边缘分布。真实边缘分布 $p_t$ 是 $\sqrt{\bar\alpha_t}\, \mathbf{x}_0$ 加上尺度为 $\sigma_t$ 的噪声得到的，由曲率上界 :eqref:`eq_mdl-noised-curvature`，无论数据分布如何，$-\nabla^2 \log p_t$ 的任何特征值都不超过 $1/\sigma_t^2$。将分类器概率取 $\gamma$ 次幂会增加曲率，且在两类中间增加最多。对我们的混合分布，一旦 $\gamma > 1 + v_0 v_t/(\sigma_t^2 m^2)$（其中 $v_t = \bar\alpha_t v_0 + \sigma_t^2$ 是加噪类别的方差），该曲率上界就在两类中间被打破（练习 :exref:`ex_mdl-score-matching-diffusion-flow-guided-marginals`）。这一阈值在最高噪声级仅为 $1.0625$，在 $t = 100$ 时为 $1.09$。当 $\gamma = 3$ 时，全部一千个噪声级里只有噪声最低的大约十级满足该界；当 $\gamma = 10$ 时更少。

<!--en:084b533d-->
这为什么值得关心？如果倾斜密度族确实是某个干净分布的前向加噪边缘分布，那么沿它们的分数运行反向链就会稳稳停在那个分布上，就像对 $p$ 那样。既然不是，事前便没有任何保证告诉我们引导链会停在哪里。我们来实际看看。我们在精确分数——混合分布的无条件分数与单高斯 $\mathcal{N}(\sqrt{\bar\alpha_t}\, m,\ v_t)$ 的类条件分数——上按 :eqref:`eq_mdl-cfg` 组合，取 $\gamma \in \{1, 3, 10\}$，运行 :numref:`sec_mdl-ddpm-discretized-sde` 的祖先采样链。

<!--en:5350a944-->
在 $\gamma = 1$ 时，链精确复原了目标类别：所有质量都落在原点右侧（无条件混合只放了一半），均值和标准差都在精确值 $0.970$ 与 $0.243$ 的约 $0.01$ 以内。而在 $\gamma = 3$ 和 $10$ 时，峰间早已没有剩余质量可搬，于是引导直接把峰本身推离类边界——先推到约 $1.03$，再推到 $1.07$ 至 $1.08$ 之间；峰宽则几乎不变，仍保持在 $0.24$ 上下约 $5\%$ 以内。

<!--en:911bafa3-->
曲率上界被打破的后果在这里暴露无遗。在干净层级上，两类相距八个标准差，分类器几乎百分之百确定，因此对任意 $\gamma$，干净层级的倾斜密度都就是目标类本身（均值 $0.970$）。如果反向链追踪的是同一个前向过程的边缘分布，它就必定停在该处。但在 $\gamma = 3$ 和 $10$ 时，我们的链却停在它右侧约 $0.06$ 和 $0.1$ 处，正因为沿途追踪的这些密度并不属于同一个前向过程。这一偏移产生于加噪类别彼此重叠的中间层级（练习 :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels`）。可见 $\gamma > 1$ 的引导会把样本推离其他类别，甚至推到目标类自身的中心之外。单个高斯峰的类别本就没有多少多样性可损失；但在图像上，这种多样性的折损是实打实可测量的（:numref:`subsec_diffusion-images-guided`）。

<!--en:4baa454f-->
无论是否加引导，本节的每个采样器都要调用很多次分数，因为它们的路径是弯曲的。高斯推论已经表明，哪怕面对最简单的数据，DDIM 时钟里的路径也会弯曲。我们当初选择前向过程只是为了它的高斯转移核，从未问过它的路径是否容易追踪。究竟哪些从噪声到数据的路径是笔直的？

<!--en:30ac03ff-->
## 小结

<!--en:de6ef577-->
分数不需要归一化常数；而对加噪数据，它是每对训练样本都已知的目标 $-\boldsymbol{\epsilon}/\sigma$ 的条件均值。因此，在含噪样本对上做最小二乘就能仅凭样本学会分数，其损失止步于后验方差下界，而不是零。单一噪声水平远远不够：在远离数据之处拟合任意乱指，而朗之万动力学保留的是起点的比例，把近一半样本留在只占五分之一质量的峰里。一旦掌握前向过程所有噪声水平上的分数，两种最著名的采样器不过是在离散化我们早已推导出的方程：DDPM 是在离散时刻观测到的保方差 SDE，其损失是以 $\sigma_t^2$ 加权的去噪分数匹配；DDIM 是在坐标 $(\bar\sigma, \bar{\mathbf{x}})$ 中求解概率流 ODE 的欧拉法，对单点质量精确无误，对高斯数据则过度收缩。在逐级用最小二乘拟合的分数上运行 DDIM，成功还原了单噪声水平无法恢复的 $0.8$ 与 $0.2$ 权重。引导是分数上的贝叶斯法则，当 $\gamma > 1$ 时它追踪的密度比任何真实加噪密度弯曲得都要更陡峭。

<!--en:2294243a-->
## 练习

<!--en:ca210c8e-->
1. [code] **朗之万离散化偏差**。对高斯目标 $p = \mathcal{N}(0, v)$，步长为 $h$ 的 :eqref:`eq_mdl-langevin` 朗之万采样器是线性递推 $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$。
    1. 求出该递推存在平稳分布的步长范围，计算其平稳方差，并将偏差按 $h$ 展开到一阶。
    1. 将定义 `langevin` 的代码单元中混合分布的每个峰视作方差为 $v = 0.25$ 的独立高斯分布，预测在 $h \in \{0.01, 0.1, 0.25, 0.5\}$ 下的平稳 $\mathbb{E}[X^2]$。将每个预测偏差与 10,000 条链估计值的蒙特卡洛标准误对比。随后从 `warm` 的初始点 `rng.normal(0.0, 3.0, 10000)` 出发，在每个步长上运行 `langevin` 共 2,000 步。从哪个步长起实验能够分辨出这一偏差？
    1. Metropolis 调整朗之万算法（MALA）:cite:`Roberts.Tweedie.1996` 通过需要密度比 $p(\mathbf{x}') / p(\mathbf{x})$ 的接受–拒绝检验消除了该偏差。为何仅有已训练分数网络 $\mathbf{s}_{\boldsymbol{\theta}}$ 的采样器无法直接应用这一检验？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`

<!--en:16a83b42-->
1. [code] **退火逃离单峰陷阱**。在定义 `langevin` 的代码单元中，从 $0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$ 的单峰出发的链被困在原地，而宽起点则把近一半质量留在了右侧。退火朗之万动力学先在平滑密度 $p_\sigma$（此处为分量方差 $0.25 + \sigma^2$ 的混合分布）上沿递减噪声序列 $\sigma = 2, 1, 0.5, 0.25, 0.1, 0$ 运行采样器。
    1. 如正文所述，权重相等时 $p_\sigma$ 在 $\sigma \ge 1.94$ 时没有山谷。当权重为 $0.8$ 与 $0.2$ 时，山谷会更早消失。在细网格上统计 `ws=(0.8, 0.2)` 时 `mixture_score` 的变号次数，找出不再有山谷的最小 $\sigma$。上述序列中哪些层级没有山谷？
    1. 在序列的每一级运行 $300$ 步 `langevin`（将分量方差 $0.25 + \sigma^2$ 传给 `var`），分别对从 $-2$ 出发的 10,000 条链与从 $+2$ 出发的 10,000 条链执行。先用固定步长 $h = 0.01$ 做一次，再用 $h = 0.04\, (0.25 + \sigma^2)$（在 $\sigma = 0$ 时等于 $0.01$）做一次。报告四次运行结束时满足 $X > 0$ 的链比例。哪种步长规则忘掉了起点？它的比例接近目标 $0.2$ 但并未完全达到——计算每一级 $p_\sigma$ 落在原点右侧的质量，并指出比例是在哪一级定型的。
    1. :citet:`song2019generative` 将每一级的步长按 $\sigma^2$ 缩放。利用练习 :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity` 中线性递推的收缩因子，解释为何固定步长在大噪声级失效。
   :exlabel:`ex_mdl-score-matching-diffusion-flow-annealing`

<!--en:73e4404d-->
1. [code] **贝叶斯风险下界**。● 拟合 `w_ls` 的代码单元打印了拟合分数与精确分数在同一批 16,384 个含噪样本对上的均方误差，以及由数值求积算得的总体下界。
    1. 正文通过对 $\mathbf{v} = \mathbf{0}$ 应用引理得到了回归的贝叶斯风险下界 :eqref:`eq_mdl-dsm-floor`。利用 Tweedie 公式（:eqref:`eq_mdl-tweedie`）证明它也等于 $\mathbb{E}\, \operatorname{tr} \textrm{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] / \sigma^4$，并验证两个表达式在 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, v \mathbf{I})$ 上一致。当 $\sigma \to 0$ 时，对具有光滑密度的数据以及对包含 $n$ 个互异点的训练集，这一下界各趋向何处？在该极限下，训练集上的最优去噪器输出什么？
    1. 打印出的精确分数均值并不是总体下界。用两种方式计算它的标准误：一是将 16,384 个逐对平方误差当作独立样本计算，二是先对每个干净点的四个加噪副本取平均、再由 4,096 个均值计算。为何两者不同？哪一个与正文打印的二十次独立抽样标准差 `errs.std()` 吻合？打印值是否与总体下界相容？再解释为何在同一批样本对上求值时，拟合分数与精确分数之差远小于这一标准误。
   :exlabel:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor`

<!--en:f6fde0c2-->
1. **跨噪声水平的权重**。● 考虑 $[0, 1]$ 上采用线性调度 $\beta(t) = \beta_{\min} + t\, (\beta_{\max} - \beta_{\min})$（$\beta_{\min} = 0.1$、$\beta_{\max} = 20$）的 VP-SDE，从而 $\bar{\alpha}(t) = \exp\big(-\beta_{\min} t - \tfrac12 (\beta_{\max} - \beta_{\min}) t^2\big)$、$\sigma_t^2 = 1 - \bar{\alpha}(t)$。设 $\mathbb{R}^d$ 中的数据具有光滑密度，并假设当 $t \to 0$ 时 $\mathbb{E} \| \nabla \log p_t \|^2$ 保持有界。记 $R(t)$ 为噪声条件 DSM 损失 :eqref:`eq_mdl-ncsm-loss` 在层级 $t$ 的贝叶斯风险（即把 :eqref:`eq_mdl-dsm-floor` 中的 $\sigma$ 换成 $\sigma_t$）。
    1. 证明当 $t \to 0$ 时，$R(t) \approx d / (\beta_{\min} t)$。
    1. 分别求出 $w = 1$、DDPM 权重 $w = \sigma_t^2$ 以及似然权重 $w = g^2 = \beta(t)$ 下 $w(t)\, R(t)$ 在 $t \to 0$ 时的行为。哪些权重使 $\int_0^1 w(t)\, R(t)\, dt$ 有限？每种权重各自侧重哪些噪声水平？
    1. 训练时从 $[\varepsilon, 1]$ 上均匀抽取 $t$。对似然权重，证明此抽样下 $w(t)\, R(t)$ 的二阶矩按 $1/\varepsilon$ 增长。:citet:`Song.Durkan.Murray.ea.2021`（第 5.1 节）改从 $[\varepsilon, 1]$ 上正比于 $\beta(t) / \sigma_t^2$ 的密度抽取 $t$，并将抽中层级的 DSM 项乘以 $c\, \sigma_t^2$，其中常数 $c = \tfrac{1}{1 - \varepsilon} \int_\varepsilon^1 \beta(r) / \sigma_r^2\, dr$。证明该估计对似然加权损失无偏，且其在最优点处的值 $c\, \sigma_t^2\, R(t)$ 在 $t \to 0$ 时保持有界。
   :exlabel:`ex_mdl-score-matching-diffusion-flow-weightings`

<!--en:5a8efb9c-->
1. [code] **按噪声层级划分引导**。● 在定义 `cfg_sample` 的代码单元中，将 $\gamma$ 从 $1$ 提高到 $10$ 使引导样本的均值从约 $0.97$ 移至 $1.07$ 到 $1.08$ 之间。
    1. 正文断言在干净层级上倾斜密度就是类别本身，请检验之。在链的最后一级（`cfg_sample` 中的 $t = 0$），右峰的类后验是 $x$ 的逻辑函数。写出该函数，并用数值求积计算该层级上正比于 $p_t(x)\, p_t(y \mid x)^{\gamma}$ 的倾斜密度在 $\gamma \in \{1, 3, 10\}$ 时的均值。每个均值距 $m$ 有多远？而代码打印的均值又距它多远？
    1. 修改 `cfg_sample`，使其仅在 $t \ge 500$、仅在 $200 \le t < 500$ 或仅在 $t < 200$ 的步上使用 $\gamma = 10$，其余步用 $\gamma = 1$。哪个噪声频段产生了偏移？将答案与两个加噪类别的分离度 $\sqrt{\bar{\alpha}_t}\, m / \sqrt{v_t}$ 联系起来，其中 $m$ 和 $v_0$ 为变量 `m` 和 `v0`，$v_t = \bar{\alpha}_t\, v_0 + 1 - \bar{\alpha}_t$ 为加噪分量方差（`cfg_sample` 中的变量 `v`）。
    1. :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` 在图像模型上发现，引导在高噪声级有害、在低噪声级基本多余、在中间噪声级有益。这个一维例子复现了该规律的哪些部分，又无法展现哪些部分？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guidance-levels`

<!--en:ca7f414d-->
1. **引导密度与加噪边缘分布**。● $\gamma > 1$ 的引导场 :eqref:`eq_mdl-cfg` 是倾斜密度 $\tilde{p}_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})^{\gamma}$ 的分数。若某密度是某个干净分布 $\mathbf{x}_0$ 经 $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$（$\sigma_t^2 = 1 - \bar{\alpha}_t$）加噪得到的分布律，则称其为层级 $t$ 的加噪边缘分布。
    1. 对干净变量 $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0$ 应用 :eqref:`eq_mdl-noised-curvature`，证明任何加噪边缘分布 $p_t$ 均满足

       $$\nabla^2 \log p_t(\mathbf{x}) = -\frac{\mathbf{I}}{\sigma_t^2} + \frac{\bar{\alpha}_t}{\sigma_t^4} \textrm{Cov}\left[ \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x} \right].$$

       由此推出无论干净分布是什么，$-\nabla^2 \log p_t$ 的任何特征值都不超过 $1 / \sigma_t^2$。
    1. 在 `cfg_sample` 中，两个加噪类别是 $\mathcal{N}(\pm \sqrt{\bar{\alpha}_t}\, m, v_t)$，其中 $m$ 与 $v_0$ 为变量 `m` 与 `v0`，$v_t = \bar{\alpha}_t\, v_0 + \sigma_t^2$ 为加噪分量方差，标签 $y$ 指代右类。证明 $-(\log \tilde{p}_t)''(x) = 1/v_t + (\gamma - 1)\, a_t^2\, \varsigma(a_t x)\, (1 - \varsigma(a_t x))$，其中 $a_t = 2 \sqrt{\bar{\alpha}_t}\, m / v_t$，$\varsigma(u) = 1 / (1 + e^{-u})$ 为逻辑函数。
    1. 求出使 $\tilde{p}_t$ 在某点 $x$ 违反 (a) 中上界的最小 $\gamma$。在 `alpha_bar` 的层级 $t = 0$、$100$ 和 $500$ 处计算该值，并求其 $t \to N$ 时的极限。这些数值说明了 `cfg_sample` 的链在 $\gamma = 3$ 时所追踪的密度有何性质？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guided-marginals`

<!--en:3eeb069e-->
1. **分数误差与似然**。●● 由 :citet:`Song.Durkan.Murray.ea.2021` 的定理 1，在似然权重 $w = g^2$ 下，总体分数损失界定了数据分布到模型的 Kullback–Leibler 散度。原论文用路径测度证明该界；本题追随 :citet:`Lu.Zheng.Bao.ea.2022`（SDE 见其命题 C.1，概率流 ODE 见其定理 3.1），从 :numref:`sec_mdl-fokker-planck` 的福克–普朗克方程出发推导它。设前向 SDE $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ 在 $[0, T]$ 上的边缘分布为 $p_t$。在反向时间 $\bar t = T - t$ 中，精确时间反演与模型分别为

   $$\begin{aligned}d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \nabla \log p_t \right] d\bar t + g\, d\mathbf{B}_{\bar t}, \\ d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) \right] d\bar t + g\, d\mathbf{B}_{\bar t},\end{aligned}$$

   系数均在 $t = T - \bar t$ 处求值。前者具有边缘分布 $p_t$；后者在 $\bar t = 0$ 从先验 $\pi$ 出发，具有边缘分布 $q_t$。假定所有密度均光滑恒正，且衰减足够快以允许每次分部积分。
    1. 将两个关于 $\bar t$ 的福克–普朗克方程均改写为 $\partial_{\bar t} \rho = -\nabla \cdot (\rho\, \mathbf{u})$ 的形式，并指出速度场 $\mathbf{u}_p$ 与 $\mathbf{u}_q$。
    1. 证明 $\frac{d}{d\bar t} D_{\textrm{KL}}(p_t \,\|\, q_t) = \mathbb{E}_{p_t}\left[ (\mathbf{u}_p - \mathbf{u}_q)^\top \nabla \log (p_t / q_t) \right]$。
    1. 用 $\tfrac12 g^2\, \mathbb{E}_{p_t} \| \mathbf{s}_{\boldsymbol{\theta}} - \nabla \log p_t \|^2$ 界定右端，对 $\bar t$ 积分，得到

       $$\begin{aligned}D_{\textrm{KL}}(p_0 \,\|\, q_0) &\le D_{\textrm{KL}}(p_T \,\|\, \pi) \\ &\quad + \frac12 \int_0^T g(t)^2\, \mathbb{E}_{p_t} \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \nabla \log p_t(\mathbf{x}) \right\|^2 dt.\end{aligned}$$

       在 $q_t$ 满足什么条件时，导数的这一上界取等号？
    1. 对以 $\mathbf{s}_{\boldsymbol{\theta}}$ 替代精确分数的概率流 ODE 重复 (a) 和 (b)。使 (c) 得以成立的哪一项消失了？为何仅靠分数损失不再能界定 $D_{\textrm{KL}}(p_0 \,\|\, q_0)$？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`

<!--en:eef13283-->
1. [extended] **学习噪声预测网络**。●● 定义 `fit_eps` 的代码单元用 17 个固定特征在 $50$ 个层级上各自单独拟合噪声预测。而真正的扩散模型用同一个网络服务所有层级。请在相同数据（不对称标准化混合分布的抽样 `draw(size)`）以及 DDPM 调度 `beta` 和 `alpha_bar` 上构建这样的网络。
    1. 在你所选框架下，训练一个以 $(x_t, t/1000)$ 为输入、含两层 $64$ 单元 tanh 隐藏层的噪声预测网络 $\epsilon_{\boldsymbol{\theta}}(x_t, t)$：使用 Adam（学习率 $3\times10^{-3}$）在每批 $256$ 个新抽样上训练 4,000 步，损失为在 1,000 个层级上均匀抽样 $t$ 的简单损失。在若干层级 $t$ 的 $p_t$ 样本上计算它相对精确噪声预测 `eps_hat(xt, a, ws)` 的均方根误差，并对正文拟合特征在其所拟合的层级上做同样计算。两者的误差各在何处最大？
    1. 从噪声 `z` 出发，分别用 $K = 10$ 与 $K = 50$ 的 `ddim` 以及 :numref:`sec_mdl-ddpm-discretized-sde` 的祖先采样步（即把 `cfg_sample` 循环中的引导分数换成网络的分数）进行采样。按轻峰质量、两峰宽度和 `ks` 将每组样本与 `x_exact`、`x_fit` 和 `x_true` 对比。哪种采样器对 (a) 中的误差最敏感？误差是在该采样器的哪一步进入的？
    1. 改用对应于 $w = 1$ 与似然权重 $w = \beta$ 的逐级权重（即将层级 $t$ 的噪声损失乘以 $w(t) / (1 - \bar{\alpha}_t)$）重新训练，并重复 (a) 与 (b)。练习 :exref:`ex_mdl-score-matching-diffusion-flow-weightings` 预测了每种权重侧重哪些层级：实测误差是否与之吻合？

   最终提交内容包括：涵盖每种权重与采样器的 (b) 统计表，以及 (a) 中误差随 $t$ 变化的曲线图。
   :exlabel:`ex_mdl-score-matching-diffusion-flow-learned-noise`

<!--en:796c9793-->
[讨论](https://d2l.discourse.group/t/36840)

<!--en:4c36f03c-->
去噪分数匹配与基于分数的扩散模型<br>**Hyvärinen 与 Vincent 定理 · Tweedie 公式 · 朗之万混合 · DDPM 与 DDIM · 无分类器引导**

<!--en:85a36436-->
::: {.slide title="如何学习一个无法求值的分数场？"}

<!--en:e02fdbdc-->
[研究动机]{.kicker}

<!--en:41e3fbf0-->
两种生成反向过程——Anderson 反向时间 SDE 与概率流 ODE——都只需要同一个未知量：加噪数据分布的分数 $\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$。

<!--en:d193abc5-->
- **为何最大似然在基于能量的模型上受阻**：参数化灵活密度 $p_{\boldsymbol{\theta}}(\mathbf{x}) = \frac{e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}}{Z_{\boldsymbol{\theta}}}$ 需要归一化常数 $Z_{\boldsymbol{\theta}} = \int_{\mathbb{R}^d} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$，在高维下无法计算。

<!--en:d70a001b-->
- **分数消去归一化常数**：将 $\log p_{\boldsymbol{\theta}}(\mathbf{x})$ 对**状态 $\mathbf{x}$** 求导，使 $\log Z_{\boldsymbol{\theta}}$ 彻底消失：
  $$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_{\boldsymbol{\theta}}(\mathbf{x}) = -\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}(\mathbf{x})$$

<!--en:7bcc9184-->
- **训练悖论**：我们希望最小化**显式分数匹配**（ESM）目标 $J_{\text{ESM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}\sim p}\big[\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla\log p(\mathbf{x})\|^2\big]$，但我们手头只有 $n = 4{,}096$ 个数据样本 $\mathbf{x}_i \sim p$，连在单个点上都无法求值 $\nabla\log p(\mathbf{x}_i)$。

<!--en:704030a0-->
::: {.slide title="隐式分数匹配：分部积分"}

<!--en:fefa6f64-->
[Hyvärinen 恒等式（2005）]{.kicker}

<!--en:c7792de2-->
展开 $J_{\text{ESM}}(\boldsymbol{\theta})$ 中的平方并对交叉项 $-\int \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \cdot (\nabla\log p(\mathbf{x}))\,p(\mathbf{x})\,d\mathbf{x} = -\int \mathbf{s}_{\boldsymbol{\theta}} \cdot \nabla p\,d\mathbf{x}$ 做分部积分，可将导数从未知数据密度 $p$ 挪到网络 $\mathbf{s}_{\boldsymbol{\theta}}$ 上：

<!--en:9d533eba-->
- **几何机制**：最小化 $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) < 0$ 在观测数据样本处制造向内的**汇**（$\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ 为负），而二次惩罚 $\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ 防止汇变得无限陡峭。

<!--en:6c9350e5-->
- **计算瓶颈**：求散度 $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}(\partial\mathbf{s}_{\boldsymbol{\theta}}/\partial\mathbf{x})$ 对每个训练样本需要 $d$ 次反向传播（每张图像数百万次）。

<!--en:8770c1e8-->
::: {.slide title="在一维高斯分布上验证隐式分数匹配"}

<!--en:a7f9a231-->
[合理性检验]{.kicker}

<!--en:702bf32a-->
对数据 $x \sim \mathcal{N}(0, v)$ 与线性分数模型 $s_w(x) = -x/w$，隐式目标为 $J(w) = \mathbb{E}[\frac{1}{2}s_w^2 + s_w'] = \frac{v}{2w^2} - \frac{1}{w}$，其导数 $-\frac{v}{w^3} + \frac{1}{w^2} = 0$ 仅凭样本即可还原 $w = v$：

<!--en:d5c3d4c9-->
::: {.slide title="回归引理：最小二乘拟合 E[Y | X]"}

<!--en:509d03bc-->
[基础恒等式]{.kicker}

<!--en:08c77b39-->
对任意条件期望为 $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$ 的随机对 $(X, Y)$，重期望公式消去交叉项：

<!--en:b989c76b-->
- **无需算迹的推论**：将 $\mathbf{v}(X)$ 回归到含噪的逐样本目标 $Y$ 上，与回归到不可直接计算的真实条件均值 $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$ 上具有**完全相同的梯度与极小值点**。

<!--en:1798ab3b-->
::: {.slide title="去噪分数匹配与 Vincent 定理"}

<!--en:8efde7a9-->
[无迹分数学习]{.kicker}

<!--en:757be9c9-->
用尺度 $\sigma$ 的高斯噪声扰动每个干净样本 $\mathbf{x} \sim p$：$\tilde{\mathbf{x}} = \mathbf{x} + \sigma\boldsymbol{\epsilon}$（$\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$），从而 $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = \mathcal{N}(\tilde{\mathbf{x}}; \mathbf{x}, \sigma^2\mathbf{I})$。虽然边缘分数 $\nabla\log p_\sigma(\tilde{\mathbf{x}})$ 未知，但对每个训练对，**条件分数**均有闭式表达：

<!--en:48df4255-->
- **Vincent 恒等式（边缘分数 = 条件分数的后验均值）**：由贝叶斯法则，
  $$\mathbb{E}\!\left[\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) \,\middle|\, \tilde{\mathbf{x}}\right] = \int \frac{\nabla_{\tilde{\mathbf{x}}}p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}\frac{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})}{p_\sigma(\tilde{\mathbf{x}})}\,d\mathbf{x} = \frac{\nabla_{\tilde{\mathbf{x}}}\int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})\,d\mathbf{x}}{p_\sigma(\tilde{\mathbf{x}})} = \nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:cfabf417-->
- **定理（Vincent，2011）**：由回归引理，**去噪分数匹配**（DSM）损失
  $$J_{\text{DSM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}, \boldsymbol{\epsilon}}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x} + \sigma\boldsymbol{\epsilon}) + \frac{\boldsymbol{\epsilon}}{\sigma}\right\|^2\right] = \frac{1}{2}\mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] + C$$
  仅用普通最小二乘即可学习 $\nabla\log p_\sigma$，**完全不需要计算雅可比迹**。

<!--en:8dac1ee7-->
::: {.slide title="Tweedie 公式与非零 DSM 损失下界"}

<!--en:45f2af35-->
[最优去噪]{.kicker}

<!--en:667f5262-->
重排 Vincent 恒等式 $\nabla\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}\!\left[\frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2} \,\middle|\, \tilde{\mathbf{x}}\right]$，即得最小均方误差干净点估计量 $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}]$ 的 **Tweedie 公式**：

<!--en:e817eb86-->
- **Tweedie 公式**：
  $$\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\,\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:29737b0b-->
- **噪声预测（$\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$）**：参数化 $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})/\sigma$ 使分数匹配完全等同于预测加入的噪声 $\boldsymbol{\epsilon}$。

<!--en:868b1f4c-->
- **不可约 DSM 损失下界（$2J_{\text{DSM}}^\star$）**：在回归引理中令 $\mathbf{v} = \mathbf{0}$ 得：
  $$\mathbb{E}\!\left[\left\|-\frac{\boldsymbol{\epsilon}}{\sigma} - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] = \frac{d}{\sigma^2} - \mathbb{E}_{p_\sigma}\|\nabla\log p_\sigma\|^2$$

<!--en:5b022c88-->
::: {.slide title="验证 DSM 下界与曲率上界"}

<!--en:66fbf18e-->
[高斯检验与曲率]{.kicker}

<!--en:d264d32b-->
对高斯数据 $x \sim \mathcal{N}(0, v)$（$v = 1$，噪声 $\sigma = 0.5$），加噪边缘分布为 $p_\sigma = \mathcal{N}(0, 1.25)$，Tweedie 最优去噪器按 $\frac{v}{v+\sigma^2}\tilde{x} = 0.8\,\tilde{x}$ 收缩，不可约均方误差下界为 $\frac{1}{\sigma^2} - \frac{1}{v+\sigma^2} = 4 - 0.8 = 3.2 > 0$：

<!--en:b2e6ec1f-->
**任意加噪密度的曲率上界**：将 Tweedie 公式再对 $\tilde{\mathbf{x}}$ 求一次导，即证：
$$\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) = -\frac{\mathbf{I}}{\sigma^2} + \frac{1}{\sigma^4}\operatorname{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] \quad \Longrightarrow \quad -\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) \preceq \frac{1}{\sigma^2}\mathbf{I}$$
经 $\sigma$ 平滑后的任何密度峰，其弯曲程度都绝不会超过平滑它的高斯核 $\mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$。

<!--en:952b36b0-->
::: {.slide title="用最小二乘拟合弯曲双峰分数"}

<!--en:e18bfdaf-->
[一维混合实验]{.kicker}

<!--en:52594469-->
从 $p = \frac{1}{2}\mathcal{N}(-2, 0.5^2) + \frac{1}{2}\mathcal{N}(2, 0.5^2)$ 抽取 $4{,}096$ 个样本，每个在 $\sigma = 0.5$ 下加噪四次（共 $16{,}384$ 对），用 `np.linalg.lstsq` 对 17 个固定基函数拟合 $y = -\epsilon/\sigma$，即可准确还原精确分数 $4\tanh(4\tilde{x}) - 2\tilde{x}$：

<!--en:9eb9eec6-->
::: {.slide title="用最小二乘拟合弯曲双峰分数（续）"}

<!--en:e18bfdaf-2-->
[一维混合实验]{.kicker}

<!--en:61a64320-->
尽管目标点云 $-\epsilon/\sigma$ 以方差 $\approx 2.11$（总体下界）纵向散布，其条件均值正是精确分数曲线，最小二乘拟合的超额风险仅为 $0.01$。

<!--en:1cbd73c5-->
::: {.slide title="无训练样本对区域的外推风险"}

<!--en:ea196aad-->
[支撑集外方差]{.kicker}

<!--en:45131209-->
在 20 组独立数据与噪声抽样上重复最小二乘拟合，暴露了单噪声水平分数匹配的根本局限：

<!--en:90684651-->
- **支撑集内准确（$x = 1$）**：在加噪样本对充裕的区域，全部 20 次拟合均落在真实分数 $+2.0$ 的 $\pm 0.2$ 以内。

<!--en:4aabbecc-->
- **远尾处任意乱指（$x = 8$）**：由于 $|\tilde{x}| \approx 5$ 以外没有训练对，回归损失在 $x = 8$ 处毫无约束——拟合分数在数十个单位间剧烈摆动，甚至反号（指向*背离*数据的方向）。

<!--en:0eb40958-->
::: {.slide title="用单一分数采样：朗之万动力学"}

<!--en:3d8de7e6-->
[基于分数的 MCMC]{.kicker}

<!--en:b9dd1749-->
给定单一噪声水平下的分数场 $\nabla\log p(\mathbf{x})$，**朗之万动力学**沿对数密度攀升，同时注入单位布朗噪声以防止坍缩到峰顶：

<!--en:343e4161-->
- **命题（$p$ 是平稳分布）**：将漂移 $\mathbf{b} = \frac{1}{2}\nabla\log p$、单位扩散 $g = 1$ 与 $q_t = p$ 代入福克–普朗克方程得：
  $$\partial_t q_t = -\nabla \cdot \left(\frac{1}{2}p\,\nabla\log p\right) + \frac{1}{2}\Delta p = -\frac{1}{2}\nabla\cdot(\nabla p) + \frac{1}{2}\Delta p = 0$$

<!--en:9989a89b-->
- **步长方差偏差**：在 $p = \mathcal{N}(0, v)$ 上，离散递推 $x_{k+1} = (1 - \frac{h}{2v})x_k + \sqrt{h}\xi_k$ 的平稳方差为 $V = \frac{v}{1 - h/(4v)} \approx v + \frac{h}{4}$，比真实方差高出 $O(h)$。

<!--en:77ddc27c-->
::: {.slide title="为何单噪声水平朗之万在多峰数据上失败"}

<!--en:7ea3c2a9-->
[峰间混合瓶颈]{.kicker}

<!--en:60f90a36-->
使用不对称混合分布 $p = 0.8\,\mathcal{N}(-2, 0.5^2) + 0.2\,\mathcal{N}(2, 0.5^2)$ 的**精确分数**运行 $10{,}000$ 条朗之万链 $2{,}000$ 步（$h = 0.01$），会发生什么？

<!--en:095426d4-->
- **指数级山谷陷阱**：逆着恢复力翻越 $x = 0$ 附近的低密度山谷需要指数级罕见的同向噪声序列（重峰跨出率仅 $0.5\%$，轻峰为 $2$–$2.5\%$；混合弛豫时间约 $\sim 67{,}000$ 步）。

<!--en:8f6c5281-->
- **错误的峰比例（$0.48$ 对比 $0.20$）**：从对称 $\mathcal{N}(0, 3^2)$ 出发的链各自滑入最近的峰并被困住，保留了初始化的 $50/50$ 比例而非数据的 $80/20$ 权重。

<!--en:5f9ddf53-->
::: {.slide title="多尺度噪声如何一举化解三大失败"}

<!--en:2cbc2217-->
[噪声条件分数匹配]{.kicker}

<!--en:7248639d-->
在连续的高斯加噪谱 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$ 上训练单个时间条件分数网络 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$，同时治好了单噪声水平分数匹配的三大缺陷：

<!--en:5b61374d-->
1. **高噪声下无空白区域**：在较大 $\sigma_t$ 时，加噪密度铺满采样器起步的整个空间。

<!--en:77f5f2bb-->
2. **消除山谷势垒（$\sigma \ge 1.94$）**：一旦分量方差满足 $0.25 + \sigma^2 \ge \mu^2 = 4$，双峰山谷消失，合并为单一钟形曲线。

<!--en:65af7374-->
3. **正确的峰比例**：反向采样中噪声逐渐减小时，中等 $\sigma_t$ 处的分数分水岭按精确的混合权重 $(0.8, 0.2)$ 分配粒子。

<!--en:295c4ca9-->
::: {.slide title="噪声条件 DSM 损失与层级权重"}

<!--en:c73ccb7c-->
[跨全噪声水平训练]{.kicker}

<!--en:d6533f4c-->
以权重调度 $w(t) > 0$ 对噪声水平 $t \sim \mathcal{U}[\varepsilon, T]$ 取平均，得噪声条件 DSM 损失：

<!--en:9c6ed8c2-->
- **三种权重调度**：无加权 $w(t) = 1$ 按 $d/\sigma_t^2$ 爆炸；**DDPM 简单损失** $w(t) = \sigma_t^2$ 将所有层级的下界拉平为 $d = O(1)$（即 $\tfrac12\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}\|^2$）；**似然加权** $w(t) = g(t)^2$ 界定反向 SDE 的 KL 散度。

<!--en:5795d9e0-->
::: {.slide title="DDPM 即离散时间下的保方差 SDE"}

<!--en:94d4e0b3-->
[打通离散与连续]{.kicker}

<!--en:f1fb2243-->
**去噪扩散概率模型**（DDPM）运行一条 $N = 1000$ 步的马尔可夫链，调度为 $\beta_1, \ldots, \beta_N \in [10^{-4}, 0.02]$：

<!--en:00a0dbb3-->
- **精确 VP-SDE 转移**：每一步 DDPM 都是 VP-SDE $d\mathbf{X} = -\frac{1}{2}\beta(s)\mathbf{X}\,ds + \sqrt{\beta(s)}\,d\mathbf{W}$ 在满足 $\int \beta(s)\,ds = -\log(1 - \beta_t) \approx \beta_t$ 的区间上的*精确*转移。

<!--en:deeeb2d8-->
- **一步跳至任意层级**：训练从不模拟 1,000 步链——而是以 $O(1)$ 时间直接从 $\mathbf{x}_0$ 采样 $\mathbf{x}_t$，其噪信比 $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ 从 $0.01$ 升至 $157$。

<!--en:423f39bb-->
::: {.slide title="DDPM 简单损失与祖先反向 SDE 采样器"}

<!--en:14d08712-->
[噪声预测与采样]{.kicker}

<!--en:015aed61-->
通过噪声预测网络 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$（$\sigma_t = \sqrt{1 - \bar{\alpha}_t}$）参数化分数模型，将 DDPM 的训练与采样同基于分数的 SDE 完全统一起来：

<!--en:49ce4262-->
- **DDPM“预测噪声”损失**：将 $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma_t$ 代入取权重 $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$ 的噪声条件 DSM 损失，恰好消去 $1/\sigma_t^2$ 因子：
  $$\frac{1}{2}\sigma_t^2\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t}\right\|^2 = \frac{1}{2}\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right\|^2$$

<!--en:4b3d0aff-->
- **作为反向欧拉–丸山法的祖先采样**：从 $t = N$ 倒推至 $1$ 的更新
  $$\mathbf{x}_{t-1} = \frac{\mathbf{x}_t + \beta_t\,\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{1 - \beta_t}} + \sqrt{\beta_t}\,\boldsymbol{\xi}_t \approx \mathbf{x}_t + \left(\frac{1}{2}\beta_t\mathbf{x}_t + \beta_t\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right) + \sqrt{\beta_t}\,\boldsymbol{\xi}_t$$
  在 $\beta_t$ 的一阶项上正是 Anderson 反向 VP-SDE 的欧拉–丸山离散化（每生成一个样本需 $1{,}000$ 次网络求值）。

<!--en:59523ac5-->
::: {.slide title="DDIM：作为前向欧拉法的快速确定性采样"}

<!--en:cf502968-->
[借概率流 ODE 跨步跳跃]{.kicker}

<!--en:1466e929-->
**DDIM** 先预测 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}_{\boldsymbol{\theta}})/\sqrt{\bar{\alpha}_t}$，再直接跳到更早的层级 $t' < t$。在重标度坐标 $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ 与 $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ 中：

<!--en:9e12dd92-->
- **精确前向欧拉步**：DDIM 就是 VP 概率流 ODE $\frac{d\bar{\mathbf{x}}}{d\bar{\sigma}} = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ 上的一阶前向欧拉法，支持仅用 20–50 次确定性跨步完成采样。

<!--en:822e4d54-->
::: {.slide title="DDIM 跨步误差：点质量 vs. 高斯收缩"}

<!--en:802972f9-->
[分析 DDIM 截断误差]{.kicker}

<!--en:6f61b8af-->
由于 DDIM 是 $\bar{\sigma}$ 时钟下的一阶欧拉求解器，其跨步误差取决于 $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ 沿概率流轨迹弯曲的程度：

<!--en:ae187f07-->
- **在单点质量上精确**：当 $p_0 = \delta_{\mathbf{x}_0}$ 时，$\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar{\sigma}$ 沿精确射线恒定，因此**任意长度的单步 DDIM 都精确无误**。

<!--en:3f9af5c2-->
- **在 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 数据上收缩**：此时精确流是恒等映射，但在跨步内固定 $\hat{\boldsymbol{\epsilon}} = \sqrt{1-\bar{\alpha}_t}\mathbf{x}_t$ 会将每个样本收缩如下倍数：
  $$\sqrt{\bar{\alpha}_t\bar{\alpha}_{t'}} + \sqrt{(1-\bar{\alpha}_t)(1-\bar{\alpha}_{t'})} = \cos(\phi_t - \phi_{t'}) < 1$$
  其中 $\bar{\alpha}_t = \cos^2\phi_t$（10 步跨步收缩 $0.832\times$，50 步收缩 $0.964\times$）。

<!--en:6af1bc06-->
::: {.slide title="测量 DDIM 的跨步收缩与收敛"}

<!--en:60ed9f76-->
[10 步 vs. 50 步 vs. 999 步]{.kicker}

<!--en:18501b5f-->
在 $\mathcal{N}(0, 1)$ 数据与标准化双峰混合分布上，使用精确噪声预测 $\hat{\epsilon} = -\sqrt{1-\bar{\alpha}_t}\nabla\log p_t$，比较 10、50 和 999（每级一步）次等距 DDIM 跨步：

<!--en:0a53831d-->
- **一阶欧拉收敛**：从 $10$ 步增至 $50$ 步（步长缩小 $5\times$），高斯收缩误差缩小 $4.7\times$（$1 - 0.832 = 0.168 \to 1 - 0.964 = 0.036$），混合分布终点差距从约 $0.08$ 降至约 $0.015$。

<!--en:a6df0def-->
::: {.slide title="在最小二乘拟合分数上运行 DDIM 还原峰权重"}

<!--en:89b09f02-->
[端到端多层级学习]{.kicker}

<!--en:f2e9fb3a-->
在不对称 $0.8 / 0.2$ 混合分布上，对 50 步 DDIM 采样器访问的 $50$ 个噪声级分别用岭回归拟合 17 特征线性模型：

<!--en:d7086db5-->
**多层级回归解决峰权重分配**：在单噪声级使用*精确*分数的朗之万把 $48\%$ 样本留在轻峰之处，基于*最小二乘拟合*分数的 50 步 DDIM 将真实的 $20\%$ 轻峰质量还原到百分之一二以内，且与精确分数 DDIM 轨迹的 KS 距离仅百分之几。

<!--en:0f3c9b85-->
::: {.slide title="基于贝叶斯法则的分类器引导与无分类器引导"}

<!--en:a4a59926-->
[条件定向引导]{.kicker}

<!--en:79cc1b91-->
由贝叶斯法则，$\nabla\log p_t(y \mid \mathbf{x}) = \mathbf{s}_y - \mathbf{s}_\varnothing$。**无分类器引导**（CFG）以引导强度 $\gamma \ge 1$ 放大这一类间差分：

<!--en:9aea8e3c-->
- **曲率上界被打破（$\gamma > 1$）**：一旦 $\gamma$ 较大，$-\nabla^2\log\tilde{p}_t$ 便超过任何真实加噪密度的普适上界 $1/\sigma_t^2$，使终态峰变尖并向外偏移。

<!--en:3d9a63eb-->
::: {.slide title="测量高引导强度下的峰位偏移"}

<!--en:dd02b6e1-->
[引导实验]{.kicker}

<!--en:29f62c69-->
在引导强度 $\gamma \in \{1, 3, 10\}$ 下运行指向右峰（$y = \mathcal{N}(+0.970, 0.243^2)$）的 1,000 步祖先反向链：

<!--en:dc29e42e-->
在 $\gamma = 1$（精确贝叶斯法则）时，链还原出精确类均值 $0.970$ 与标准差 $0.243$。在 $\gamma = 3$ 与 $\gamma = 10$ 时，线性外推将样本推*离*对侧左峰，把终态均值向外推至 $1.03$ 与 $1.08$。

<!--en:54fd97ba-->
::: {.slide title="概念检验：分数匹配、DDIM 与引导"}

<!--en:26a317d8-->
[检验理解]{.kicker}

<!--en:00903f92-->
检验你对分数匹配与扩散采样器的理解：

<!--en:8dfdd261-->
1. **非零 DSM 损失**：你在 $d = 100$ 维数据、噪声水平 $\sigma = 0.1$ 上训练一个高容量分数网络，DSM 损失 $2J_{\text{DSM}}$ 在 $9{,}800$ 附近停滞不前。这么大的损失是否意味着欠拟合？

<!--en:c5957d32-->
2. **Tweedie 去噪器**：给定噪声尺度 $\sigma = 0.5$ 处的加噪观测 $\tilde{\mathbf{x}}$，学得的分数为 $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = (+4, -2)$，最小均方误差估计 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ 是多少？

<!--en:3a916364-->
3. **CFG 线性组合**：在引导强度 $\gamma = 7.5$ 的无分类器引导中，条件分数 $\mathbf{s}_y$ 与无条件分数 $\mathbf{s}_\varnothing$ 的权重各是多少？

<!--en:557b98b6-->
**解答**：

<!--en:1b79ae84-->
1. **不是**。由回归引理，不可约贝叶斯风险下界为 $\frac{d}{\sigma^2} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = \frac{100}{0.01} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = 10{,}000 - \mathbb{E}\|\nabla\log p_\sigma\|^2$。$9{,}800$ 的损失完全可以是全局最优拟合。

<!--en:e7974a6b-->
2. 由 Tweedie 公式，$\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2 \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + 0.25\,(4, -2) = \tilde{\mathbf{x}} + (1, -0.5)$。

<!--en:dee76533-->
3. $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y = -6.5\,\mathbf{s}_\varnothing + 7.5\,\mathbf{s}_y$（沿远离 $\mathbf{s}_\varnothing$ 的方向超越 $\mathbf{s}_y$ 的线性外推）。

<!--en:0e956392-->
::: {.slide title="小结：分数匹配与扩散采样器"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:ac413e33-->
| 方法 / 定理 | 数学公式 | 作用与实践特性 |

<!--en:274f0faa-->
| **Hyvärinen 恒等式（ISM）** | $\mathbb{E}_p\big[\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2 + \nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}\big] + C$ | 消去未知 $\nabla\log p$，但计算 $\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ 需 $O(d)$ 次反向传播 |

<!--en:a38de083-->
| **Vincent 定理（DSM）** | $\frac{1}{2}\mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}}\big\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \boldsymbol{\epsilon}/\sigma_t\big\|^2$ | 无需算迹地回归到 $-\boldsymbol{\epsilon}/\sigma_t$；最优下界为 $\frac{d}{\sigma_t^2} - \mathbb{E}\|\nabla\log p_t\|^2$ |

<!--en:8979db5a-->
| **Tweedie 公式** | $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\nabla\log p_\sigma(\tilde{\mathbf{x}})$ | 将任意分数或噪声预测器转化为最小均方误差干净点去噪器 |

<!--en:f5b8f8ac-->
| **DDPM 前向与损失** | $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$，$w(t) = \sigma_t^2$ | 精确离散 VP-SDE 转移；$\sigma_t^2$ 权重抵消 $1/\sigma_t^2$ 下界增长 |

<!--en:47d4fb7d-->
| **DDIM 确定性跨步** | $\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar{\sigma}_{t'} - \bar{\sigma}_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ | $(\bar{\sigma}, \bar{\mathbf{x}})$ 坐标下 VP 概率流 ODE 的前向欧拉法 |

<!--en:31944f5b-->
| **无分类器引导** | $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y$ | 经贝叶斯法则放大类别方向；$\gamma > 1$ 打破 $1/\sigma_t^2$ 曲率上界 |
