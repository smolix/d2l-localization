<!--en:641953e1-->
# 深度学习中的泛化

<!--en:d6e3203f-->
在 :numref:`sec_generalization_basics` 中，含 $20$ 个参数的 19 次多项式插值了 $20$ 个带噪数据点，在测试数据上彻底崩溃。按这种经典直觉，:numref:`sec_mlp-implementation` 中的 Fashion-MNIST MLP 用 $203{,}530$ 个参数拟合 $60{,}000$ 张训练图像（每张图像 $3.4$ 个参数），理应严重过拟合，尤其是训练到插值每一张训练图像时。但它却在未见图像上达到了 $\sim 87\%$ 的准确率。下文还将看到，同样架构仅用 $1{,}000$ 张训练图像并训练到 $100\%$ 训练准确率，仍能正确分类约 $80\%$ 的未见图像。

<!--en:9eb3bf99-->
理解高度过参数化网络为何能够泛化，是现代机器学习的核心开放问题之一。本节将受控实验与可解模型上的精确结论结合起来，揭示拼图中的四块关键拼片：

<!--en:252d352b-->
1. **随机标签记忆**：标准 MLP 在完全随机的标签上也能轻松达到 $100\%$ 训练准确率 :cite:`zhang2021understanding`，说明经典的分布无关容量界（如 VC 维）无法解释它们在真实标签上的泛化。

<!--en:2960a683-->
2. **双下降现象**：将模型宽度扫过插值阈值 $h = n$ 时，测试误差先在 $h = n$（特征矩阵近奇异）处陡增，随后因多余参数允许更小范数的插值解而出现*第二次下降* :cite:`Belkin.Hsu.Ma.ea.2019`。

<!--en:749683d0-->
3. **梯度下降的隐式偏置**：在无穷多个零损失解中，梯度下降在平方损失下自动选出最小范数插值解，在逻辑损失下自动趋向最大间隔分离超平面 :cite:`Soudry.Hoffer.Nacson.ea.2018`。

<!--en:847ab152-->
4. **先学干净模式与早停**：在带噪数据集上，梯度下降会先拟合干净的结构化模式，很久之后才记住受损标签 :cite:`Arpit.Jastrzebski.Ballas.ea.2017`，因此*早停*（early stopping）是一种强效正则化手段。

<!--en:0083e8bb-->
## 记忆与容量

<!--en:3ed959a8-->
### 随机标签

<!--en:ff98899d-->
仿照 :citet:`zhang2021understanding` 检验原始记忆容量：我们抽取 $2{,}000$ 张 Fashion-MNIST 训练图像（$1{,}000$ 张训练、$1{,}000$ 张验证）和 $2{,}000$ 张测试图像，定义辅助类 `ArrayData` 和 `Tracker` 以及采用 He 初始化的 256 单元 `MLP`，分别在真实标签（`fraction=0`）和完全随机标签（`fraction=1`）上各训练 200 轮：

<!--en:6639dbaf-->
两个轻量辅助类可简化后续实验：`ArrayData` 将 NumPy 数组打包为打乱顺序的小批量，`Tracker` 继承自 `Trainer`，用于逐轮记录任意命名数据集字典上的准确率。

<!--en:bee31f7e-->
模型仍是 :numref:`sec_mlp-implementation` 中的 256 单元 ReLU MLP，但改用 He 初始化（:numref:`subsec_he_init`）取代 `std=0.01`，使训练从第 1 轮起立即起飞（偏置置零，输入已预先展平）。

<!--en:48189174-->
现在定义 `corrupt(y, fraction, rng)`，以概率 `fraction` 将每个训练标签替换为 $\{0, \ldots, 9\}$ 中的均匀随机类别；分别在 `fraction = 0`（真实标签）和 `fraction = 1`（纯随机标签）下训练 `MLP(num_hiddens=256, lr=0.1)` 共 $200$ 轮，并绘制训练与测试准确率轨迹：

<!--en:03e58df0-->
两次运行的结果清楚地表明：

<!--en:18ad0d53-->
- 在**真实标签**上，训练准确率在 60–90 轮内即达到 $100\%$，而测试准确率稳定在 $80\%$ 以上（即便仅有 $1{,}000$ 张训练图像）。

<!--en:fd3c32cc-->
- 在**完全随机标签**上，完全相同的架构和优化器依然能达到 $100\%$ 训练准确率（略慢一些，约 $\sim 120$–$150$ 轮），而测试准确率停在 $10\%$ 的随机水平。

<!--en:43366802-->
### 容量界的局限与归纳偏置

<!--en:a90b446d-->
由于该 MLP 在真实总体误差为 $\epsilon(f) = 0.90$ 的随机标签上也能取得零训练误差（$\epsilon_{\mathcal{S}}(f) = 0$），*任何*仅依赖假设类 $\mathcal{F}$、形如 $\epsilon(f) \leq \epsilon_{\mathcal{S}}(f) + B(\mathcal{F}, n, \delta)$ 的分布无关界都必然满足 $B(\mathcal{F}, n, \delta) \geq 0.90$，因而在真实标签上同样形同虚设（见练习 :exref:`ex_generalization-deep-complexity`）。

<!--en:f8ea95b9-->
根据*没有免费午餐定理*（no free lunch theorem）:cite:`Wolpert.1996`，没有任何学习器能在所有分布上都泛化；泛化取决于学习器的*归纳偏置*（inductive bias）——即在无穷多个插值函数中偏好哪一个——是否契合真实数据的结构，正如 1-近邻分类器虽然 $100\%$ 插值训练数据，只要相邻输入共享标签就能良好泛化 :cite:`Cover.Hart.1967`。

<!--en:60598fcf-->
## 双下降现象

<!--en:2b6cd1b4-->
### 插值阈值与条件数

<!--en:c79c8e74-->
当模型宽度 $h$ 越过样本量 $n$ 时会发生什么？我们用可解析求解的*随机特征*（random-features）模型 :cite:`Rahimi.Recht.2007` 来测试：在 $n = 1{,}000$ 张中心化训练图像上冻结一个 He 初始化的第一层 $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 10000}$，预计算 $10{,}000$ 个随机 ReLU 特征 `H` 与 `H_test`，将标签编码为独热矩阵 `Y`，并定义 `error(H, W2, y)`：

<!--en:63bf0de5-->
接着让隐藏宽度 `h` 从 $50$ 到 $10{,}000$ 遍历 15 个取值，在前 `h` 列特征 `H[:, :h]` 上用最小范数最小二乘法（`np.linalg.lstsq`）拟合输出权重 $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$，同时记录最小奇异值 `s_min[h]` 与 Frobenius 范数 `norm[h]`：

<!--en:d3163073-->
这就是著名的*双下降现象*（double descent）曲线 :cite:`Belkin.Hsu.Ma.ea.2019`：

<!--en:693834c8-->
1. **经典 U 形曲线**（$h < n$）：测试误差从 $h = 50$ 时的 $\sim 30\%$ 降至 $h = 200$ 附近的 $\sim 23\%$，随后在*插值阈值*（interpolation threshold）$h = n = 1{,}000$ 处骤升至 $\sim 90\%$。

<!--en:702d0898-->
2. **第二次下降**（$h > n$）：随着 $h$ 越过 $n = 1{,}000$ 增至 $10{,}000$，每个模型都插值训练集，但测试误差回落至 $\sim 20\%$，优于最佳欠参数化模型。

<!--en:806231fe-->
为什么测试误差在 $h = n$ 处剧烈飙升，而在 $h \gg n$ 时又恢复正常？下面查看 $\mathbf{H}_{:, :h}$ 的最小奇异值 $s_{\min}$ 与 Frobenius 范数 $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$：

<!--en:f2d17f43-->
在 $h = n = 1{,}000$ 处，$\mathbf{H}$ 是 $1000 \times 1000$ 方阵且最小奇异值 $s_{\min}$ 极小，因此唯一精确逆 $\mathbf{H}^{-1}\mathbf{Y}$ 会将标签噪声除以 $s_{\min}$，把 $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ 放大到数百乃至更高。而在 $h \gg n$ 时，多余的列开辟了 $(h - n)$ 维精确插值子空间，使*最小范数*解能够避开病态方向，将 $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ 一路压低至 $\sim 2$。事实上，固定 $h = 1{,}000$ 不变，将训练集从 $n = 500$ 翻倍至 $n = 1{,}000$ 反而会把无正则化拟合正好推上 $h = n$ 的悬崖，使测试误差从 $\sim 30\%$ *飙升*到 $85\text{--}90\%$：

<!--en:4cab65f5-->
## 梯度下降的隐式偏置

<!--en:407a21a4-->
上面的第二次下降依赖于 `lstsq` 在无穷多个零损失解中挑选*最小范数*插值解。值得注意的是，梯度下降天生内建了完全相同的偏好——即便没有任何显式惩罚项，这种*隐式偏置*（implicit bias，又称*隐式正则化*，implicit regularization）也会起作用。

<!--en:e6918419-->
### 平方损失下的最小范数插值

<!--en:f0ff2f79-->
对于过参数化线性方程组 $\mathbf{H}\mathbf{w} = \mathbf{y}$（$h > n$，行满秩），唯一的最小范数插值解为 $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$。

<!--en:6f79f12a-->
**命题**。从 $\mathbf{w}_0 = \mathbf{0}$ 出发对 $L(\mathbf{w}) = \frac{1}{2}\|\mathbf{H}\mathbf{w} - \mathbf{y}\|_2^2$ 执行梯度下降（取收敛步长），迭代将收敛到最小范数插值解 $\mathbf{w}^\star$。

<!--en:62e29c84-->
**证明**。每个梯度 $\nabla L(\mathbf{w}) = \mathbf{H}^\top(\mathbf{H}\mathbf{w} - \mathbf{y})$ 都位于 $\mathbf{H}$ 的行空间内。从 $\mathbf{w}_0 = \mathbf{0}$ 出发，每一步迭代值 $\mathbf{w}_t$ 乃至极限 $\mathbf{w}_{\infty} = \mathbf{H}^\top\mathbf{a}$ 都保持在 $\mathbf{H}$ 的行空间中（:numref:`fig_mdl-mlp-min-norm`）。由于 $\mathbf{H}\mathbf{w}_{\infty} = \mathbf{H}\mathbf{H}^\top\mathbf{a} = \mathbf{y}$，可得 $\mathbf{a} = (\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$ 与 $\mathbf{w}_{\infty} = \mathbf{w}^\star$。其他任意插值解 $\mathbf{w}^\star + \mathbf{v}$ 均满足 $\mathbf{H}\mathbf{v} = \mathbf{0}$（即 $\mathbf{v} \perp \mathbf{w}^\star$），其范数平方 $\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$ 严格更大。$\blacksquare$

<!--en:3127daa2-->
![欠定线性方程 $\mathbf{h}^\top\mathbf{w} = y$ 上的梯度下降严格垂直于解超平面移动：从 $\mathbf{0}$ 出发（蓝色）落到最小范数解 $\mathbf{w}^\star$，而从 $\mathbf{w}_0 \neq \mathbf{0}$ 出发（橙色）会保留 $\mathbf{w}_0$ 的零空间分量。](../img/mdl-mlp-min-norm.svg)

<!--en:b74f1d51-->
我们在含 $100$ 个未知数的 $20$ 个方程上数值验证这一命题，对比 $\mathbf{w}_0 = \mathbf{0}$ 与随机初始化：

<!--en:f71ad080-->
### 逻辑损失下的最大间隔分类

<!--en:13a028a2-->
在线性可分的二元分类数据（$y_i \in \{-1, +1\}$）上使用逻辑（交叉熵）损失 $\sum_i \log(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i))$ 时，随着 $t \to \infty$，有 $\|\mathbf{w}_t\|_2 \to \infty$；:citet:`Soudry.Hoffer.Nacson.ea.2018` 证明*方向* $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ 以 $1/\log t$ 的速率收敛到硬间隔 SVM 的*最大间隔分离超平面*（:numref:`fig_mdl-mlp-max-margin`），因为间隔最小的支持向量主导了 $\log(1 + e^{-m})$ 指数衰减的尾部（关于层重缩放如何使多层 ReLU 网络中的参数范数间隔变得复杂，见练习 :exref:`ex_generalization-deep-implicit-bias`）。

<!--en:15bbbbb2-->
![线性可分逻辑回归上的梯度下降以对数速率将 $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ 旋转至最大间隔超平面（左），这一过程在训练准确率达到 $100\%$ 后仍长期持续（右）。](../img/mdl-mlp-max-margin.svg)

<!--en:99fdd486-->
## 早停

<!--en:fcf4a76f-->
即使 MLP 拥有足以记住错误标签的容量，梯度下降也会*先学习干净的结构化模式*，*随后很久才记住标签噪声* :cite:`Arpit.Jastrzebski.Ballas.ea.2017`。我们将含 $1{,}000$ 张图像的训练集中 $20\%$ 的标签替换为错误标签，并在 200 轮训练中分别跟踪干净训练样本、错标训练样本（按其被破坏后的标签计分）以及 $1{,}000$ 张干净验证图像上的准确率：

<!--en:e81d015c-->
到第 20 轮时，MLP 已正确分类超过 $80\%$ 的干净训练图像，而仅记住了不到 $20\%$ 的错误标签；验证准确率正是在这一早期窗口内达到峰值，之后才因后期记住噪声而下滑。*早停*（early stopping）是指在验证集性能在指定的*耐心*（patience）窗口内持续未见提升时停止训练（见练习 :exref:`ex_generalization-deep-patience`），并恢复验证集上表现最佳的检查点；这种方法既能挽回若干个百分点的测试准确率，又能节省计算开销（在线性最小二乘中，其作用类似于 $\ell_2$ 权重衰减；见练习 :exref:`ex_generalization-deep-early-stopping-ridge`）：

<!--en:bb6d2653-->
早停的一个著名例外是*顿悟*（grokking）:cite:`Power.Burda.Edwards.ea.2022`（:numref:`fig_grokking`，练习 :exref:`ex_generalization-deep-grokking`）：在小型算法任务（如模加法）上使用权重衰减训练网络时，网络会迅速记住训练表，但验证准确率在长达 $100\times$ 的训练时间里始终接近随机猜测水平，随后才突然跃升至 $100\%$。

<!--en:e316326b-->
![顿悟（:citet:`Power.Burda.Edwards.ea.2022`）：在模运算任务上，训练准确率在 $\sim 10^3$ 步内即趋于饱和，而验证准确率直到 $\sim 10^5$ 步之后才跃升至泛化水平。](../img/mdl-mlp-grokking.svg)

<!--en:30ac03ff-->
## 小结

<!--en:65b03958-->
过参数化神经网络既能记住完全随机的标签，又能在结构化数据上良好泛化，这使得与分布无关的容量界变得空洞，也将解释泛化的重任转移到了归纳偏置上。在随机特征最小二乘中，测试误差在插值阈值 $h = n$ 处急剧上升——此时极小的最小奇异值 $s_{\min}(\mathbf{H})$ 会大幅放大 $\|\mathbf{W}^{(2)}\|$——并在 $h \gg n$ 时随着最小范数插值将权重分散到冗余特征上而出现第二次下降。值得注意的是，从零初始化出发的梯度下降在平方损失下会自动找到这一最小范数插值器，在逻辑损失下则会在方向上收敛到最大间隔分离器。由于梯度下降同样会先拟合一致的模式再记住错误标签，基于验证集的早停就成为一种简洁而有效的正则化手段。

<!--en:2294243a-->
## 练习

<!--en:6e0d4f0a-->
1. **复杂度度量的局限性**。考虑一个对所有数据分布都成立的泛化界：在随机抽取 $n$ 个训练样本时，至少以 $1 - \delta$ 的概率，函数类 $\mathcal{F}$ 中的每个分类器 $f$ 都满足

    $$\epsilon(f) \leq \epsilon_\mathcal{S}(f) + B(\mathcal{F}, n, \delta).$$

    其中 $\epsilon(f)$ 为总体误差，$\epsilon_\mathcal{S}(f)$ 为训练误差，而项 $B$ 仅依赖于 $\mathcal{F}$、$n$ 和 $\delta$（就像 VC 界中的项 $c\sqrt{(v + \log(1/\delta))/n}$ 一样）。正文针对 1,000 张图像用随机标签论证检验了这类界。
    1. 假设当全部 60,000 张 Fashion-MNIST 训练图像的标签均为均匀随机抽取时，训练同样能在 $\mathcal{F}$ 中找到一个训练误差为零的分类器（正如 :citet:`zhang2021understanding` 在图像分类器上所观察到的那样）。由此可推导出 $B(\mathcal{F}, 60{,}000, \delta)$ 的什么下界？该泛化界对在真实标签上训练的网络又能给出什么保证？
    1. 许多后续泛化界允许第二项依赖于训练返回的分类器，例如通过其权重范数或在训练样本上的间隔。上述论证中的哪一步不再成立？如果该界要在真实标签上给出有意义的结论，这类量在随机标签训练中必须表现出什么行为？
   :exlabel:`ex_generalization-deep-complexity`

<!--en:6c2fa552-->
1. [code] **基于耐心的早停**。`FashionMNIST` 将 Fashion-MNIST 测试集用作验证数据，因此改从训练集中划出 10,000 张图像作为验证集。参照 :numref:`sec_mlp-implementation`，在其余图像上训练一个包含 256 个单元的单隐藏层 MLP，训练轮数设得足够大以产生过拟合，并在每轮结束后记录验证损失和测试准确率。容差为 $\theta$、耐心为 $k$ 的早停规则在验证损失连续 $k$ 轮未能在历史最佳值基础上改进超过 $\theta$ 时停止训练，随后保留迄今验证损失最低那一轮的参数。
    1. 固定 $\theta$，将该规则应用于 $k \in \{1, 5, 20\}$ 时记录的曲线。对每个 $k$，报告停止轮次、保留轮次以及这两轮对应的测试准确率。
    1. 保留轮次的测试准确率如何随 $k$ 变化？将这一依赖关系与验证损失在轮次间的波动联系起来。

    *改编自 Michael Nielsen，[Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap3.html)，第 3 章*。
   :exlabel:`ex_generalization-deep-patience`

<!--en:31c4eb74-->
1. [code] **阈值处的权重衰减**。将双下降实验中的最小范数拟合替换为 :numref:`sec_weight_decay` 中的岭回归解 $\mathbf{W}^{(2)} = (\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top\mathbf{Y}$，与该节一致，对 $n$ 个样本的平方误差取平均。
    1. 绘制 $\lambda \in \{10^{-5}, 10^{-3}, 10^{-1}\}$ 时测试误差随宽度的变化曲线。$h = n$ 处的峰值发生了什么变化？
    1. 证明当 $h > n$ 且 $\lambda \to 0$ 时，岭回归解趋近于最小范数解。提示：利用恒等式 $(\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top + n\lambda \mathbf{I})^{-1}$。
    1. 对每个宽度，在 1,000 张验证图像上选择 $\lambda$。调优后模型的测试误差曲线还会出现双下降吗？

<!--en:2d7b934c-->
1. **早停与权重衰减**。● 早停限制训练轮数，而权重衰减限制权重大小；线性最小二乘可以精确刻画两者的联系。设 $\mathbf{X}^\top\mathbf{X}/n$ 的特征值为 $\mu_i > 0$，令 $\mathbf{w}^*$ 最小化 $L(\mathbf{w}) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$，并从 $\mathbf{w}_0 = \mathbf{0}$ 出发以学习率 $\eta < 1/\max_i \mu_i$ 对 $L$ 运行梯度下降。
    1. 证明经过 $t$ 步后，$\mathbf{w}_t$ 沿第 $i$ 个特征向量方向的坐标等于 $\mathbf{w}^*$ 对应坐标的 $1 - (1 - \eta\mu_i)^t$ 倍。
    1. $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|^2$ 的极小点会将同一坐标缩放为原来的 $\mu_i/(\mu_i + \lambda)$ 倍（:numref:`subsec_wd-shrinkage`）。将 $\lambda$ 表示为 $\eta$ 和 $t$ 的函数：取何值时，这两个缩放因子在 $\eta\mu_i t \ll 1$ 和 $\eta\mu_i t \gg 1$ 的方向上都近似一致？

    *改编自 Ian Goodfellow、Yoshua Bengio 和 Aaron Courville，[Deep Learning](https://www.deeplearningbook.org/contents/regularization.html)，第 7.8 节*。
   :exlabel:`ex_generalization-deep-early-stopping-ridge`

<!--en:f73ebc79-->
1. **逻辑损失的隐式偏置**。● 对于线性可分数据，在逻辑损失上运行梯度下降会在方向上收敛到最大间隔分离器 :cite:`Soudry.Hoffer.Nacson.ea.2018`。设标签 $y_i \in \{-1, +1\}$。
    1. 对于线性预测器 $f(\mathbf{x}) = \mathbf{w}^\top\mathbf{x}$，证明在可分数据上，损失 $\sum_i \log\left(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i)\right)$ 对任意 $\mathbf{w}$ 都严格为正，但其下确界为零。由此推出，当梯度下降将损失压向零时，$\|\mathbf{w}_t\|$ 会无界增长，因此只有方向 $\mathbf{w}_t/\|\mathbf{w}_t\|$ 能够收敛。
    1. 对于两层 ReLU 网络 $f(\mathbf{x}) = \sum_j v_j \max(0, \mathbf{w}_j^\top\mathbf{x})$，证明用 $(c_j\mathbf{w}_j, v_j/c_j)$（其中 $c_j > 0$）替换 $(\mathbf{w}_j, v_j)$ 不改变函数 $f$。求 $\sum_j (\|\mathbf{w}_j\|^2 + v_j^2)$ 在所有这类缩放下的最小值。解释为什么用网络参数范数度量的间隔与线性预测器中用 $\|\mathbf{w}\|$ 度量的间隔不同，它并不只取决于函数 $f$ 本身。
   :exlabel:`ex_generalization-deep-implicit-bias`

<!--en:17eab2c6-->
1. [extended] **顿悟**。●● 复现 :citet:`Power.Burda.Edwards.ea.2022` 的实验设置：训练一个小型网络（原文使用两层 Transformer，但在独热编码对上训练宽 MLP 同样可行），从输入对 $(a, b)$ 预测 $c = (a + b) \bmod 97$；随机选取全部数据对的 50% 作为训练集，施加权重衰减，训练 $10^5$ 步或更长时间。绘制训练准确率和验证准确率随步数对数变化的曲线，并与 :numref:`fig_grokking` 比较。泛化之前的延迟如何随训练比例和权重衰减强度变化？
   :exlabel:`ex_generalization-deep-grokking`

<!--en:d3ba6d68-->
[讨论](https://d2l.discourse.group/t/7473)

<!--en:9329a875-->
深度学习中的泛化<br>**随机标签记忆 · 双下降现象 · 最小范数与最大间隔隐式偏置 · 早停与顿悟**

<!--en:55236420-->
::: {.slide title="深度学习中的过参数化悖论"}

<!--en:553a1a5a-->
[经典直觉与现代现象]{.kicker}

<!--en:ee76a4d4-->
- **经典阈值**（$p / n = 1.0$）：19 次多项式（$p = 20$）插值 $n = 20$ 个带噪点时剧烈振荡（测试 MSE $\geq 10^5$，真实三次函数仅 $0.01$）。

<!--en:a290b741-->
- **过参数化 MLP**（$p \gg n$）：256 单元 MLP（$p = 203{,}530$）在 $n = 60{,}000$ 图像（$p/n = 3.4$）上达 $\sim 87\%$ 测试准确率，在 $n = 1{,}000$ 图像（$p/n = 203.5$）上训练 $100\%$ 时测试仍有 $\approx 80\%$。

<!--en:4194577f-->
- **核心谜题**：解释 $p/n = 203.5$ 为何泛化，需考察容量、$h = n$ 处的条件数与 SGD 的隐式偏置。

<!--en:15f29f2f-->
::: {.slide title="实验 1：记忆随机标签与真实标签"}

<!--en:7c5e26a4-->
[记忆与容量]{.kicker}

<!--en:38a596cb-->
仿照 Zhang et al. (2017)，在 $n = 1{,}000$ 张 Fashion-MNIST 图像上分别用真实标签和均匀随机标签训练 He 初始化的 256 单元 MLP（$203{,}530$ 参数）共 $200$ 轮：

<!--en:45396116-->
- **真实标签**（`fraction = 0`）：60–90 轮内训练准确率达 $100\%$，测试准确率稳定在 $80\%$ 以上。

<!--en:d944e4ea-->
- **随机标签**（`fraction = 1`）：完全相同的网络和 SGD 学习率仍达 **$100\%$ 训练准确率**（约 $\sim 120$–$150$ 轮），测试准确率仅 $10\%$。

<!--en:3bc6fc35-->
::: {.slide title="分布无关容量界为何失效"}

<!--en:d950441c-->
[记忆与容量 · 理论]{.kicker}

<!--en:551d9ac6-->
- **朴素参数计数失效**：在 $n = 60{,}000$ 上以 $v \approx p = 203{,}530$ 近似 VC 维，得 $\sqrt{p/n} \approx 1.84 > 1$。

<!--en:ca0aa3db-->
- **随机标签击穿*所有*标签无关界**：因 $B(\mathcal{F}, n, \delta)$ 仅取决于函数类 $\mathcal{F}$ 与样本量 $n$，随机标签上 $\epsilon_{\mathcal{S}}(f) = 0$（$\epsilon(f) = 0.90$）迫使真实标签上也有 $B(\mathcal{F}, n, \delta) \ge 0.90$。

<!--en:0c3fa671-->
::: {.slide title="没有免费午餐与归纳偏置的作用"}

<!--en:b7e2d2c7-->
[归纳偏置]{.kicker}

<!--en:16b4b38c-->
- **没有免费午餐**（Wolpert, 1996）：对未见输入的所有可能标注均匀平均，任意学习算法的期望测试误差完全相同。

<!--en:3fc66d3e-->
- **插值 $\neq$ 过拟合**：1-近邻训练准确率 $100\%$，凭借局部 Voronoi 光滑性仍有渐近测试误差 $\le 2\epsilon^\star$。

<!--en:0c91e187-->
- **深度学习归纳偏置**：过参数化 MLP 配 SGD 选出最小范数 / 最大间隔插值解，先拟合一致信号再记噪声。

<!--en:7d6c645e-->
::: {.slide title="经典偏差–方差 U 形曲线与过参数化"}

<!--en:3103dfad-->
[从经典到现代机制]{.kicker}

<!--en:5b849fbd-->
在经典欠参数化区域（$h < n$），增大容量降低训练误差，测试误差呈 U 形曲线：

<!--en:05bb43c4-->
- **欠拟合（U 形左侧）**：特征过少，无法捕获真实信号。

<!--en:0424cf8d-->
- **逼近 $h = n$ 时的过拟合（U 形右侧）**：参数刚好够插值全部 $n$ 个带噪点，迫使函数在样本间剧烈振荡。

<!--en:3a5469f7-->
- **图外的问题**：当宽度 $h$ *越过* $n$（$h \gg n$），存在无穷多个零误差插值解且选取**最小范数**解时，会发生什么？

<!--en:dee8e5b3-->
::: {.slide title="随机特征最小二乘中的双下降现象"}

<!--en:b009b6bf-->
[双下降现象 · 实验]{.kicker}

<!--en:c567aad3-->
在 $n = 1{,}000$ 张图像上冻结 He 初始化随机 ReLU 层 $\mathbf{H} = \mathrm{ReLU}((\mathbf{X} - \bar{\mathbf{x}})\mathbf{W}^{(1)}) \in \mathbb{R}^{n \times h}$，在 $h \in [50, 10{,}000]$ 上用最小范数最小二乘（`np.linalg.lstsq`）拟合 $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$：

<!--en:ca5a9411-->
- **经典 U 形曲线**（$h < 1{,}000$）：测试误差在 $h = 200$ 降至 $\sim 23\%$，在**插值阈值** $h = n = 1{,}000$ 飙升至 $\sim 90\%$。

<!--en:2bd65166-->
- **第二次下降**（$h > 1{,}000$）：越过 $h = n$ 后训练误差保持 $0$，测试误差在 $h = 10{,}000$ 回落至 $\sim 20\%$，优于最佳 $h < n$ 模型。

<!--en:b8facbfc-->
::: {.slide title="测试误差为何在 h = n 处飙升：奇异条件数"}

<!--en:80d3b2cd-->
[双下降现象 · 条件数]{.kicker}

<!--en:0f3bdc78-->
查看最小奇异值 $s_{\min}(\mathbf{H})$ 与权重范数 $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$，即可同时解释 $h = n$ 的尖峰与 $h \gg n$ 的回落：

<!--en:bb639f5f-->
- **$h = n = 1{,}000$ 处**：$\mathbf{H}$ 为 $1000 \times 1000$ 方阵，仅有唯一精确逆 $\mathbf{W}^{(2)} = \mathbf{H}^{-1}\mathbf{Y}$。随机特征存在近共线方向（$s_{\min} \sim 10^{-4}\text{--}10^{-2}$），对 $\mathbf{H}$ 求逆将噪声除以 $s_{\min}$，使 $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ 爆炸。

<!--en:9aeadd02-->
- **$h = 10{,}000 \gg n$ 处**：多余特征提供 $9{,}000$ 维精确插值子空间，最小范数解将权重分散到良态方向（$\|\mathbf{W}^{(2)}\|_{\textrm{F}} \approx 2.2\text{--}2.4$）。

<!--en:29673f34-->
::: {.slide title="增加训练数据何时反而损害测试准确率"}

<!--en:7b7a8540-->
[双下降现象 · 样本维度]{.kicker}

<!--en:3d8e85c3-->
由于病态悬崖位于对角线 $h = n$ 上，在*固定*模型宽度 $h = 1{,}000$ 下增大样本量 $n$，可能把过参数化模型推上插值阈值：

<!--en:c6b4cb7e-->
固定宽度 $h = 1{,}000$ 时，在 $n = 500$ 张图像上训练处于过参数化区（$h = 2n$，测试误差 $\sim 28\text{--}30\%$）；数据集翻倍至 $n = 1{,}000$ 则正好落到 $h = n$，测试误差恶化至 $85\text{--}89\%$。$\ell_2$ 岭正则化可抑制 $1/s_{\min}$ 并消除该尖峰。

<!--en:dc0cbaec-->
::: {.slide title="隐式偏置 1：最小二乘中的最小范数解"}

<!--en:66eaebe6-->
[隐式偏置 · 平方损失]{.kicker}

<!--en:aa3f1bc5-->
为何 `lstsq` 的最小范数偏好在 $h \gg n$ 时泛化良好？因为**从 $\mathbf{w}_0 = \mathbf{0}$ 出发的梯度下降会自动找到最小范数插值解**，无需任何显式正则化：

<!--en:6b37eda1-->
- **行空间不变性**：每步梯度均为 $\mathbf{H}$ 各行的线性组合；从 $\mathbf{w}_0 = \mathbf{0}$ 出发，每步 $\mathbf{w}_t = \mathbf{H}^\top\mathbf{a}_t$ 始终正交于 $\mathrm{null}(\mathbf{H})$。

<!--en:f32160e9-->
- **勾股最优性**：收敛时（$\mathbf{H}\mathbf{w}^\star = \mathbf{y}$），$\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$；任意其他插值解 $\mathbf{w}^\star + \mathbf{v}$（$\mathbf{H}\mathbf{v} = \mathbf{0}$）范数平方 $\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$ 严格更大。

<!--en:fd37da4b-->
::: {.slide title="最小范数隐式偏置的数值验证"}

<!--en:8b4ea807-->
[隐式偏置 · 验证]{.kicker}

<!--en:159f438f-->
在欠定 $20 \times 100$ 方程组上运行 $2{,}000$ 步无正则化梯度下降，验证初始化 $\mathbf{w}_0$ 的作用：

<!--en:bc89d438-->
- **从 $\mathbf{w}_0 = \mathbf{0}$ 初始化**：收敛到精确最小范数解 $\mathbf{w}^\star$（`distance to w* = 0.0`，范数小于 $1$）。

<!--en:e8a032cd-->
- **随机初始化 $\mathbf{w}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$**：仍能插值数据（`residual` 达舍入误差量级），但保留初始零空间分量 $\mathbf{v}_0 \in \mathrm{null}(\mathbf{H})$，最终权重范数超过 $10\times$。

<!--en:cf945634-->
::: {.slide title="隐式偏置 2：分类中的最大间隔方向"}

<!--en:71c999ed-->
[隐式偏置 · 分类]{.kicker}

<!--en:5c3129a8-->
在线性可分分类（$y_i \in \{-1, +1\}$）的逻辑（交叉熵）损失 $\sum_i \log(1 + e^{-y_i \mathbf{w}^\top\mathbf{x}_i})$ 下，梯度下降有何隐式偏置？

<!--en:04fe0a0e-->
- **范数发散，方向收敛**：因任意有限间隔均有 $\log(1 + e^{-m}) > 0$，$\|\mathbf{w}_t\|_2 \to \infty$，而 $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ 转向硬间隔 SVM 的**最大间隔分离超平面**（Soudry et al., 2018）。

<!--en:29a93567-->
- **为何训练 $100\%$ 后间隔仍增大**：间隔最小的边界样本主导梯度 $\propto e^{-y_i\mathbf{w}^\top\mathbf{x}_i}$，在训练误差归 $0$ 后仍持续压低测试误差。

<!--en:9db6eafb-->
::: {.slide title="时间偏置：SGD 先拟合干净结构再记噪声"}

<!--en:a79ae95a-->
[早停 · 训练动力学]{.kicker}

<!--en:8444ac05-->
在含噪数据集上，梯度下降呈现出显著的时间顺序（Arpit et al., 2017）。随机替换 $1{,}000$ 张 Fashion-MNIST 图像中 $20\%$ 的标签（约 $\sim 18\%$ 错标），分别跟踪干净训练样本、错标训练样本与干净验证图像的准确率：

<!--en:8d9a2fe5-->
- **第 1–20 轮（先学干净窗口）**：干净图像的一致梯度将干净训练准确率推高至 $80\%$ 以上，此时仅记住不到 $20\%$ 的错标，验证准确率在此达峰。

<!--en:77032a5d-->
- **第 20–200 轮（记忆阶段）**：干净样本残差缩小后，SGD 将相互冲突的错标拟合至 $\sim 100\%$，拖累验证准确率下降数个百分点。

<!--en:f4790bfe-->
::: {.slide title="早停及其例外：顿悟现象"}

<!--en:33b8ba30-->
[早停与顿悟]{.kicker}

<!--en:aecaebc9-->
在最佳验证检查点停止训练（*早停*）可避免后期记住噪声，但带权重衰减的算法任务可能出现相反现象（*顿悟*，Power et al., 2022）：

<!--en:12d0dddf-->
- **早停即隐式岭回归**：在线性最小二乘中，以学习率 $\eta$ 训练 $t$ 步后停止，效果等价于 $\lambda \approx 1/(\eta t)$ 的 $\ell_2$ 权重衰减。

<!--en:682d8142-->
- **顿悟例外（右图）**：在带权重衰减的模加法 $(a + b) \bmod 97$ 上，训练准确率在 $10^3$ 步达 $100\%$，验证准确率停在随机水平直至 $10^5$ 步骤升至 $100\%$。

<!--en:54ad670e-->
::: {.slide title="概念自测：容量、条件数与隐式偏置"}

<!--en:ffcb46a8-->
[自测]{.kicker}

<!--en:aad3af10-->
检验你对现代泛化现象的理解：

<!--en:7244ade2-->
1. **错标比例计算**：将 $10$ 类共 $1{,}000$ 个标签中的 $20\%$ 均匀随机重抽，若网络在第 200 轮记住了 $100\%$ 的含噪训练集，它相对*真实*未损坏训练标签的准确率是多少？

<!--en:5316a23b-->
2. **非零初始化的梯度下降**：对单个线性方程 $w_1 + 2w_2 = 4$（$\mathbf{h} = (1, 2)^\top$），从 $\mathbf{w}_0 = (0, 0)$ 与 $\mathbf{w}_0 = (1, 1)$ 出发，梯度下降分别收敛到哪里？

<!--en:0a9321f8-->
3. **消除双下降峰值**：为什么加入 $\ell_2$ 岭惩罚 $\lambda\mathbf{I}$ 可以消除插值阈值 $h = n$ 处的测试误差尖峰？

<!--en:557b98b6-->
**答案**：

<!--en:343e5323-->
1. **$82\%$ 真实标签准确率**：重抽标签有 $1/10$ 的概率碰巧等于真实类别，因此真正出错并被记住的训练标签占 $0.20 \times (9/10) = 18\%$。

<!--en:955deb99-->
2. **投影到 $w_1 + 2w_2 = 4$**：从 $(0, 0)$ 出发收敛到最小范数点 $\mathbf{w}^\star = \frac{4}{5}(1, 2) = (0.8, 1.6)$（范数 $1.79$）；从 $(1, 1)$ 出发沿 $\mathbf{h}$ 移动到 $(1, 1) + \frac{4 - 3}{5}(1, 2) = (1.2, 1.4)$（范数 $1.84$）。

<!--en:6ef97a64-->
3. **抑制 $s_{\min}$**：岭回归将奇异值求逆 $1/s_i$ 替换为 $s_i / (s_i^2 + n\lambda)$，限制了 $h = n$ 处微小奇异值 $s_{\min} \approx 0$ 对噪声的放大。

<!--en:30c7ea67-->
::: {.slide title="小结：深度学习中的泛化"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:a9db3c5f-->
- **容量与双下降**：随机标签记忆使忽略标签的 VC 界空洞无用；测试误差在 $h = n$（$s_{\min}(\mathbf{H}) \approx 0$）处激增，在 $h \gg n$ 时再次下降。

<!--en:b350eb56-->
- **空间隐式偏置**：从 $\mathbf{w}_0 = \mathbf{0}$ 出发的梯度下降在平方损失下找到最小 $\ell_2$ 范数插值器，在逻辑损失下朝最大间隔 SVM 分离器旋转。

<!--en:bfa7a552-->
- **时间隐式偏置**：SGD 在约 $\sim 20$ 轮内先拟合一致的干净标签，随后才记忆噪声，使早停起到类似 $\lambda \approx 1/(\eta t)$ 岭正则化的作用。
