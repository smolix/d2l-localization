<!--en:f4c72ea5-->
# 矩阵微积分

<!--en:73790c9f-->
在过去两节中，我们将损失视为标量变量的函数。在 :numref:`sec_mdl-multivariable_calculus` 中，我们将其梯度组装为由偏导数构成的列向量；在 :numref:`sec_mdl-chain-rule-graphs` 中，我们通过在每个节点存放单个数字的计算图上执行反向传播来计算这一列向量。然而，神经网络并不是用标量写就的：每一层都将向量映射为向量，其权重则构成矩阵。损失关于向量或矩阵的导数是什么？又如何一次性为整层网络计算它？

<!--en:a9950bb3-->
一个足够小、可以手算的网络能清楚地展示我们需要什么。考虑一个具有两个输入、两个 ReLU 隐藏单元和一个输出的网络：

<!--en:3d87584d-->
其中 $\boldsymbol\varphi$ 对每个分量施加 $\max(0,\cdot)$。在 $\mathbf x=(1,1)$ 处，预激活值为 $\mathbf W_1\mathbf x+\mathbf b=(3,-2)$，因此第二个隐藏单元处于关闭状态，隐藏向量为 $(3,0)$，输出为 $g=6$。一次训练步骤会围绕该输出提出三个问题。第一，若输入移动一小步 $\boldsymbol\delta$，输出变化 $2\delta_1+4\delta_2$，这一由两个数字组成的行向量正是列向量梯度的转置。第二，若权重矩阵变化 $\Delta\mathbf W_1$，输出变化 $2\,\Delta W_{11}+2\,\Delta W_{12}$，且完全不经过第二行，因此关于矩阵的导数本身也是一个矩阵 $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$。第三，隐藏层 $\mathbf x\mapsto\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ 将向量映射为向量。无论是标量斜率还是梯度向量，都不足以描述它的导数，但输出恰恰仅通过这一层依赖于 $\mathbf W_1$。

<!--en:9896c009-->
这类导数在手算时出奇地容易出错。如果在方阵权重上漏写了一个转置，维度仍然匹配，不会触发任何报错，训练却会悄然偏离正轨。矩阵求导参考表往往长达数百条，但靠查表几乎无法避免这种疏漏。

<!--en:1fb10f31-->
本节用单个对象与单条原则同时回答上述三个问题。向量值映射的导数是一个矩阵——*雅可比矩阵*（Jacobian），它被定义为该映射的最佳线性近似。映射的复合对应其雅可比矩阵的相乘，因此网络的导数变成每层一个矩阵的连乘积。各层所需的每一种梯度（线性型、二次型、最小二乘、矩阵乘积与 softmax）都遵循同一种方法：写出函数的一阶变化量，并将其系数直接读作梯度。同样的方法既能推导出 :numref:`sec_backprop` 中每层的反向传播规则，也能给出 :numref:`subsec_softmax_and_derivatives` 中的分类器梯度 $\mathbf p-\mathbf y$。

<!--en:da468fe6-->
有三个结论值得牢记：雅可比矩阵的乘积 :eqref:`eq_mdl-jacobian-product`、梯度总是与其变量形状相同的规则，以及矩阵乘积的反向传播规则 :eqref:`eq_mdl-matmul-vjp`。初读时可以跳过链式法则的证明，但不要跳过微分法（:numref:`subsec_mdl-differential-method`），因为后续所有内容都依赖于它。

<!--en:857f9054-->
本节通篇使用以下导入语句。

<!--en:85828374-->
## 雅可比矩阵

<!--en:034d0cbc-->
### 最佳线性近似

<!--en:e8b70472-->
在 $\mathbf x=(1,1)$ 附近，我们网络的隐藏层是仿射的，因此其线性近似在该处精确成立，没有余项可供研究。为此，我们先从一个弯曲的映射出发——它将在本节与下一节中作为贯穿始终的例子，等定义就位后再回到前面的网络：

<!--en:57c9a288-->
在 $\mathbf x_0$ 处，该映射的取值为 $\mathbf f(\mathbf x_0)=(0.9794,\ 0.6250)$。两个输出各自有两个偏导数：$\partial f_1/\partial x=1$、$\partial f_1/\partial y=\cos y=0.8776$、$\partial f_2/\partial x=x=0.5$ 以及 $\partial f_2/\partial y=1$。我们将这四个数排成一个每个输出占一行、每个输入占一列的矩阵：

<!--en:fec0a449-->
第 $j$ 列记录了当输入 $j$ 变动时两个输出如何响应。这一矩阵就是 $\mathbf f$ 在 $\mathbf x_0$ 处的导数，意思是对于微小 $\boldsymbol\delta$ 有 $\mathbf f(\mathbf x_0+\boldsymbol\delta)\approx\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$，且没有任何其他矩阵能如此紧密地近似 $\mathbf f$。

<!--en:5b6eb18a-->
在一元情形中，导数是最佳直线拟合 $f(x+\delta)\approx f(x)+f'(x)\,\delta$ 的斜率。向量值推广建立在同样的局部近似之上。我们称 $\mathbf f:\mathbb R^n\to\mathbb R^m$ 在 $\mathbf x$ 处*可微*（differentiable），如果存在矩阵 $\mathbf J\in\mathbb R^{m\times n}$ 使得

<!--en:d2d1660b-->
即线性模型 $\mathbf f(\mathbf x)+\mathbf J\boldsymbol\delta$ 的误差除以 $\|\boldsymbol\delta\|$ 在 $\boldsymbol\delta\to\mathbf 0$ 时趋于零。只要这样的矩阵存在，它就唯一。我们称其为*雅可比矩阵*（Jacobian）$\mathbf J_{\mathbf f}(\mathbf x)$，其元素正是各个偏导数：

<!--en:03a5d172-->
要看清原因，只需将扰动 $\boldsymbol\delta=t\,\mathbf e_j$（沿第 $j$ 条坐标轴的一小步）代入 :eqref:`eq_mdl-jacobian-linearization` 并考察第 $i$ 个分量。除以 $t$ 并令 $t\to0$，无论最初选取的是哪个矩阵 $\mathbf J$，位置 $(i,j)$ 上留下的都是 $\partial f_i/\partial x_j$。因此，偏导数提供了 $\mathbf J$ 的各个元素，而线性近似才是定义它的根本。

<!--en:5c101401-->
仅有偏导数的存在并不足以保证可微性。考虑 :numref:`subsec_mdl-gradient` 中的函数 $f(x,y)=2xy/(x^2+y^2)$（$f(0,0)=0$）：原点处两个偏导数均为 $0$，但沿对角线 $x=y$ 上 $f$ 恒等于 $1$。唯一候选的雅可比矩阵是零行向量，它在对角线上的近似误差无论 $\boldsymbol\delta$ 多小都保持为 $1$，因此 $f$ 在原点没有雅可比矩阵。偏导数的连续性足以排除这种病态情形：若每个偏导数 $\partial f_i/\partial x_j$ 都在 $\mathbf x$ 的某个邻域内存在且在 $\mathbf x$ 处连续，则 $\mathbf f$ 在 $\mathbf x$ 处可微 :cite:`Rudin.1976`。

<!--en:d6346454-->
:numref:`fig_mdl-cal-jacobian-ellipse` 从几何上展示了这一定义：在 $\mathbf x_0$ 附近，映射的行为就像它的雅可比矩阵。以 $\mathbf x_0$ 为圆心、半径为 $r$ 的圆几乎被映射到椭圆 $\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$（$\|\boldsymbol\delta\|=r$）上，该椭圆的半轴长为 $r$ 乘以 $\mathbf J$ 的奇异值（如 :numref:`sec_mdl-svd-low-rank` 所示，任意矩阵都将单位圆映射为具有这些半轴长的椭圆）。这里奇异值为 $1.706$ 和 $0.329$，因此半径 $0.35$ 的圆变为半轴长 $0.60$ 与 $0.12$ 的椭圆。真实像与椭圆之间的最大差距在 $r=0.35$ 时为 $0.061$，在 $r=0.175$ 时为 $0.015$：半径减半，差距缩小为原来的四分之一。

<!--en:6e36b754-->
![可微映射在局部就是它的雅可比矩阵。以 $\mathbf x_0=(0.5,0.5)$ 为圆心、半径为 $0.35$ 和 $0.175$ 的两个圆（左），以及它们在 $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ 下的像（右，蓝色）与椭圆 $\mathbf f(\mathbf x_0)+\mathbf J(\mathbf x_0)\boldsymbol\delta$（橙色虚线）的对比。每个椭圆的半轴长为半径乘以 $\mathbf J$ 的奇异值 $1.71$ 和 $0.33$。半径减半使像与椭圆之间的最大差距从 $0.061$ 降至 $0.015$，这正是 $o(\|\boldsymbol\delta\|)$ 余项的体现。](../img/mdl-cal-jacobian-ellipse.svg)

<!--en:52fa1559-->
定义只保证线性模型的误差除以 $\|\boldsymbol\delta\|$ 趋于零，但没有说明它衰减得多快。让我们将扰动每次缩小十倍，观察该比值的变化。

<!--en:c916787b-->
比值从 $0.09$ 降至 $0.009$、$0.0009$ 与 $0.00009$。它趋于零，印证了定义中的 $o(\|\boldsymbol\delta\|)$ 余项。同时注意，$\|\boldsymbol\delta\|$ 每缩小十倍，该比值也缩小十倍，这意味着误差本身缩小一百倍，即具有 $O(\|\boldsymbol\delta\|^2)$ 阶。定义只承诺了第一条性质；更快的二次衰减成立是因为 $\mathbf f$ 具有连续的二阶导数。

<!--en:aaee95f0-->
### 梯度、Hessian 矩阵与导数的形状

<!--en:99eab6cd-->
:numref:`sec_mdl-multivariable_calculus` 中的梯度与 Hessian 矩阵都是雅可比矩阵的特例。从这一视角出发，可以一劳永逸地解决每次手算推导都会遇到的形状问题：导数究竟是行向量还是列向量，以及关于矩阵的导数应当如何排布。

<!--en:3c0fda6b-->
对于标量值函数 $f:\mathbb R^n\to\mathbb R$（$m=1$），雅可比矩阵是单行 $\partial f/\partial\mathbf x=[\partial f/\partial x_1,\ldots,\partial f/\partial x_n]$，此时 :eqref:`eq_mdl-jacobian-linearization` 化为一阶展开 $f(\mathbf x+\boldsymbol\delta)\approx f(\mathbf x)+(\partial f/\partial\mathbf x)\,\boldsymbol\delta$。在 :numref:`sec_mdl-multivariable_calculus` 中，我们将梯度写为列向量。两者互为转置：

<!--en:a2b3c086-->
本书同时使用这两种记法，各司其职。向量值映射的雅可比矩阵为 $m\times n$，每个输出占一行，这样下面的链式法则就能干净地直接复合而无需转置。标量的梯度是列向量 $\nabla_{\mathbf x}f$，与 $\mathbf x$ 的形状一致，便于优化器直接相减。对于开篇的网络，$\partial g/\partial\mathbf x=(2,\ 4)$ 是 $1\times2$ 雅可比矩阵，而 $\nabla_{\mathbf x}g=(2,4)^\top$ 是列向量梯度。

<!--en:09191df4-->
矩阵 $\mathbf W\in\mathbb R^{p\times q}$ 的标量函数还需要一条约定。我们将其梯度 $\nabla_{\mathbf W}f$ 定义为元素为 $\partial f/\partial W_{ij}$ 的 $p\times q$ 矩阵，与 $\mathbf W$ 的形状一致。此时一阶展开写作

<!--en:6ed0c8ac-->
其中内积 $\langle\cdot,\cdot\rangle$ 将两个同形矩阵按元素相乘再求和，与把矩阵展平为向量后的普通点积完全相同。用语言来说，$f$ 的一阶变化等于所有元素上“灵敏度乘以微调量”之和。在开篇的例子中，$\nabla_{\mathbf W_1}g$ 是 $2\times2$ 矩阵 $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$，而 $\langle\nabla_{\mathbf W_1}g,\Delta\mathbf W_1\rangle=2\,\Delta W_{11}+2\,\Delta W_{12}$ 正好复现了我们先前得到的变化量。这为本节中的每一个公式都提供了一条统一的合理性检验：梯度永远与其变量具有相同的形状。如果推导出的梯度形状不匹配，一定是漏了转置。

<!--en:485f2187-->
再求一次导便引出 Hessian 矩阵。梯度场 $\nabla f:\mathbb R^n\to\mathbb R^n$ 本身是一个向量值映射，其雅可比矩阵正是由二阶偏导数构成的 Hessian 矩阵 $\mathbf H_f$，元素为 $[\mathbf H_f]_{ij}=\partial^2 f/\partial x_i\partial x_j$。严格来说，$[\mathbf J_{\nabla f}]_{ij}=\partial^2 f/\partial x_j\partial x_i$ 的两次求导顺序恰好相反，但只要混合偏导数连续，两者相等且 $\mathbf H_f$ 对称（见 :numref:`sec_mdl-multivariable_calculus` 中的 Clairaut–Schwarz 定理）。

<!--en:c2908534-->
## 雅可比矩阵的链式法则

<!--en:97899d81-->
神经网络是各层的复合。在标量计算图上，链式法则将从输入到输出的每条路径上的导数乘积相加（:numref:`subsec_mdl-chain-rule-paths`）。当各层为向量值映射时，这种路径求和就变成了矩阵乘积。

<!--en:98da1538-->
### 复合即矩阵乘积

<!--en:58801f19-->
**命题（链式法则）**。*若 $\mathbf f:\mathbb R^n\to\mathbb R^p$ 在 $\mathbf x$ 处可微，且 $\mathbf g:\mathbb R^p\to\mathbb R^m$ 在 $\mathbf f(\mathbf x)$ 处可微，则 $\mathbf g\circ\mathbf f$ 在 $\mathbf x$ 处可微，且*

<!--en:70d285b2-->
**证明**。记 $\mathbf y=\mathbf f(\mathbf x)$、$\mathbf A=\mathbf J_{\mathbf f}(\mathbf x)$ 以及 $\mathbf B=\mathbf J_{\mathbf g}(\mathbf y)$。核心思路只是把 $\mathbf f$ 的线性模型代入 $\mathbf g$ 的线性模型。由 :eqref:`eq_mdl-jacobian-linearization`，有 $\mathbf f(\mathbf x+\boldsymbol\delta)=\mathbf y+\mathbf A\boldsymbol\delta +o(\|\boldsymbol\delta\|)$。将该位移记作 $\boldsymbol\eta=\mathbf A\boldsymbol\delta+o(\|\boldsymbol\delta\|)$ 并送入 $\mathbf g$，得

<!--en:f9e388d4-->
第二个等号依赖两个事实。第一，将 $o(\|\boldsymbol\delta\|)$ 余项左乘固定矩阵 $\mathbf B$ 仍是 $o(\|\boldsymbol\delta\|)$。第二，由于 $\|\boldsymbol\eta\|\le\|\mathbf A\|\,\|\boldsymbol\delta\|+o(\|\boldsymbol\delta\|)$ 受 $\|\boldsymbol\delta\|$ 的常数倍所界，来自 $\mathbf g$ 的余项 $o(\|\boldsymbol\eta\|)$ 同样是 $o(\|\boldsymbol\delta\|)$；这是唯一并非纯粹代数的步骤。因此，$\boldsymbol\delta$ 的系数矩阵满足 :eqref:`eq_mdl-jacobian-linearization`，由唯一性可知它正是复合映射的雅可比矩阵：$\mathbf J_{\mathbf g\circ\mathbf f}=\mathbf B\mathbf A$。$\blacksquare$

<!--en:45fafdb2-->
观察乘积的单个元素即可复现标量路径求和：$[\mathbf B\mathbf A]_{ik}=\sum_j (\partial g_i/\partial y_j)(\partial f_j/\partial x_k)$ 对所有中间变量 $y_j$ 求和，累加每条从 $x_k$ 到 $g_i$ 路径上的导数乘积。

<!--en:8b504874-->
### 网络的雅可比矩阵

<!--en:68938a3f-->
回到开篇的网络，我们可以把它看作三个映射的复合：仿射变换 $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$、ReLU 激活 $\mathbf h=\boldsymbol\varphi(\mathbf a)$ 以及线性输出 $g=\mathbf w_2^\top\mathbf h$。第一个映射本身就是仿射的，因此其雅可比矩阵为 $\mathbf W_1$；偏置只平移数值而不改变斜率。ReLU 独立作用于每个分量，在 $a_i>0$ 处斜率为 $1$、在 $a_i<0$ 处斜率为 $0$，因此其雅可比矩阵是由这些斜率构成的*掩码*（mask）$\mathbf m$ 形成的对角矩阵 $\operatorname{diag}(\mathbf m)$。最后，输出映射的雅可比矩阵为 $\mathbf w_2^\top$。在 $\mathbf x=(1,1)$ 处，$\mathbf a=(3,-2)$ 且 $\mathbf m=(1,0)$，链式法则将三个因子相乘：

<!--en:1ead6a0f-->
掩码将 $\mathbf w_2^\top$ 的第二个分量清零，因此 $\mathbf W_1$ 的第二行永远不会到达输出：非活跃单元的权重对导数毫无贡献（:numref:`fig_mdl-cal-relu-net-jacobian`）。所得行向量 $(2,4)$ 与开篇得到的变化量 $2\delta_1+4\delta_2$ 完全一致。换一个输入，掩码随之改变，雅可比矩阵也会变化。例如，在 $\mathbf x=(2,-3)$ 处，预激活值为 $(-4,5)$，掩码翻转为 $(0,1)$，从而 $\mathbf J_g=(0,\ -1)\,\mathbf W_1=(-3,\ 1)$。由于 ReLU 是分段线性的，只要步长足够小以保持掩码不变，沿各坐标轴的有限差分就会精确复现这些元素（练习 :exref:`ex_mdl-matrix-calculus-relu-jacobian`）。

<!--en:e51639d5-->
![2-2-1 ReLU 网络在 $\mathbf x=(1,1)$ 处的雅可比矩阵是三个矩阵的乘积。第二个单元的预激活值为 $-2$，因此其掩码元素为 $0$，$\mathbf W_1$ 的第二行无法到达输出：$\mathbf J_g=\mathbf w_2^\top\operatorname{diag}(1,0)\,\mathbf W_1=(2,\ 4)$。](../img/mdl-cal-relu-net-jacobian.svg)

<!--en:20bd6e44-->
每个多层感知机都由同样的两类因子构建。全连接层 $\mathbf x\mapsto\mathbf W\mathbf x$ 的雅可比矩阵为 $\mathbf W$。按元素激活 $\boldsymbol\varphi(\mathbf x)=(\varphi(x_1),\ldots,\varphi(x_n))$ 不耦合不同坐标，因此其雅可比矩阵是对角的：$\mathbf J_{\boldsymbol\varphi}(\mathbf x)=\operatorname{diag}\bigl(\varphi'(x_1),\ldots,\varphi'(x_n)\bigr)$。这里假定 $\varphi$ 在每个 $x_i$ 处均可微；ReLU 在 $0$ 处不可微，框架按约定赋予一个固定值（:numref:`sec_mdl-tangent-fails`）。深度为 $K$ 的网络是复合映射 $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$，反复应用 :eqref:`eq_mdl-jacobian-chain` 将其导数化为单个连乘积：

<!--en:407c25d6-->
其中每个因子都在各自层的输入处求值。对于全连接层与激活层交替的网络，这变为 $\mathbf J=\operatorname{diag}(\boldsymbol\varphi_K')\,\mathbf W_K\cdots \operatorname{diag}(\boldsymbol\varphi_1')\,\mathbf W_1$：权重矩阵与对角矩阵交错相乘。由于向量乘以对角矩阵只是按元素缩放，每个激活因子只需 $O(n)$ 次运算而非 $O(n^2)$ 次。

<!--en:d9a0f71e-->
现在让我们在代码中定义这个 2-2-1 网络（本节稍后还会复用它），并将乘积 $\mathbf w_2^\top\operatorname{diag}(\mathbf m)\mathbf W_1$ 与自动微分返回的梯度进行对比。

<!--en:d7a68f3f-->
两行输出均为 $(2,4)$，与预期相符。

<!--en:2baa70c8-->
连乘积 :eqref:`eq_mdl-jacobian-product` 还揭示了导数穿过深层网络时会放大或缩小到何种程度。当每个因子都是同一个矩阵 $\mathbf W$（就像循环网络在忽略激活函数时于每一步施加同一个权重矩阵）时，连乘积简化为 $\mathbf W^K$。对于可对角化矩阵 $\mathbf W=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$，有 $\mathbf W^K=\mathbf V\boldsymbol\Lambda^K\mathbf V^{-1}$，因此当 $K$ 很大时其范数按 $|\lambda_{\max}|^K$ 增长或衰减，其中 $\lambda_{\max}$ 是模最大的特征值：$0.9^{50}\approx0.005$，而 $1.1^{50}\approx117$。这种指数标度正是深层网络与循环网络中的梯度消失和梯度爆炸问题（:numref:`sec_numerical_stability`、:numref:`sec_bptt`）。请记住，$|\lambda_{\max}|^K$ 只描述长期速率。当 $\mathbf V$ 中的特征向量远非正交时，乘积可能在最终衰减之前先增长许多步（:numref:`subsec_mdl-transient-growth`）；而不同因子的乘积则由奇异值而非特征值主导（:numref:`subsec_mdl-jacobian-products`）。

<!--en:9b2e77ec-->
不过请注意 :eqref:`eq_mdl-jacobian-product` 在训练中的一个重要局限：它给出的是关于*输入*的导数。权重矩阵 $\mathbf W_k$ 在其中是作为固定因子而非变量出现的，因此它还不能告诉我们当权重变化时输出如何改变。计算权重梯度需要为每一层再补充一条规则，:numref:`subsec_mdl-layer-vjp` 将推导该规则并将其应用于同一个网络。

<!--en:79443745-->
### 乘法顺序

<!--en:a3fdaf4e-->
由于矩阵乘法满足结合律，我们可以按任意括号顺序计算连乘积 :eqref:`eq_mdl-jacobian-product` 而得到完全相同的矩阵。然而不同加括号方式的计算代价相差悬殊，差距随网络宽度增长。训练中我们要求标量损失 $\ell$ 的梯度，因此链条最左端是一个行向量：损失关于最后一层输出 $\mathbf h_K$ 的 $1\times h$ 雅可比矩阵 $\mathbf u^\top=\partial\ell/\partial\mathbf h_K$。从左向右相乘能使每个中间结果都保持为行向量，于是每一步都是矩阵–向量乘法。相反，从右向左相乘会一路构造昂贵的矩阵–矩阵乘积，直到最后才与行向量相乘。廉价的顺序正是让每一步都保持为矩阵–向量乘法的那一种。

<!--en:4106138b-->
简单的运算计数便能让这一差距具体可感。考虑形状分别为 $1\times h$、$h\times h$、$h\times h$ 和 $h\times n$ 的乘积 $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$，取 $h=n=1000$，并回忆 $p\times q$ 矩阵乘以 $q\times r$ 矩阵需要 $pqr$ 次乘法。从左向右计算，我们执行三次矩阵–向量乘法，共需 $h^2+h^2+hn=3\times10^6$ 次乘法。从右向左计算，先算 $\mathbf J_2\mathbf J_1$ 再算 $\mathbf J_3(\mathbf J_2\mathbf J_1)$ 各需 $h^2n=10^9$ 次乘法，最后与 $\mathbf u^\top$ 相乘再加 $hn=10^6$ 次，总计 $2.001\times10^9$ 次。三百万对比二十亿，相差约 $670$ 倍，即 $2h/3$ 倍（:numref:`fig_mdl-cal-jacobian-chain-order`）。

<!--en:c504c6ba-->
![当 $h=n=1000$ 时计算 $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ 的两种顺序。从左向右每步中间结果都是 $1\times h$ 行向量，每一步均为矩阵–向量乘法：共 $3\times10^6$ 次乘法。从右向左前两步是各需 $10^9$ 次乘法的矩阵–矩阵乘法。决定代价的是矩阵形状，而非深度。](../img/mdl-cal-jacobian-chain-order.svg)

<!--en:c4f1a8a7-->
这两种顺序对应穿过网络的两个方向。从左向右相乘以每层一次矩阵–向量乘法的代价，将输出的灵敏度反向传播回各层。当链条最右端是一个列向量 $\mathbf v$ 时，从右向左相乘才是廉价顺序：它将单个输入方向向前传播，得到 $\mathbf J\mathbf v$。将这两种顺序自动化的算法分别称为反向模式自动微分与前向模式自动微分（:numref:`sec_mdl-matrix-calculus-autodiff`）。

<!--en:38e2c0b9-->
上面的计数假定了各层等宽。当各因子形状变化时，两种端到端顺序都未必是最优的。对于单链，最廉价的加括号方式可用动态规划求出（练习 :exref:`ex_mdl-matrix-calculus-chain-order`）；而对于一般计算图，该问题是 NP 完全的 :cite:`Naumann.2008`。

<!--en:0029658b-->
## 关于向量与矩阵的导数

<!--en:3de79ba0-->
训练神经网络层需要计算标量损失关于向量和矩阵的梯度：包括层的输入、权重与偏置。本节我们用同一种方法推导出所需的全部梯度，并且该方法会自动以变量的原形状返回每一个结果。

<!--en:43032a0d-->
### 微分法

<!--en:0fef6d9f-->
记 $d\mathbf x$ 为变量的微小扰动，记 $df$ 为由此引起的 $f$ 的变化中关于 $d\mathbf x$ 的线性部分——它正是 :eqref:`eq_mdl-jacobian-linearization` 中的项 $\mathbf J\boldsymbol\delta$（仅将 $\boldsymbol\delta$ 改记为 $d\mathbf x$）。由 :eqref:`eq_mdl-jacobian-linearization` 与 :eqref:`eq_mdl-matrix-gradient`，这一线性部分就是与梯度的内积：

<!--en:039cd052-->
这对向量变量（$\langle\mathbf a,\mathbf b\rangle=\mathbf a^\top\mathbf b$）与矩阵变量均成立。我们可以从两个方向解读 :eqref:`eq_mdl-differential-rule`。已知梯度时，它告诉我们 $f$ 如何响应微调；已知 $f$ 时，它给出了求梯度的直接步骤：利用普通求导法则算出 $df$，将其整理成 $\langle\mathbf M,\,d\mathbf x\rangle$ 的形式，然后直接读出 $\nabla f=\mathbf M$。这种读法毫无歧义，因为关于 $d\mathbf x$ 的线性函数只能对唯一的 $\mathbf M$ 写成 $\langle\mathbf M,d\mathbf x\rangle$：令 $d\mathbf x$ 取位置 $(i,j)$ 为 $1$、其余全为零的矩阵，就能单独分离出 $M_{ij}$。

<!--en:d7cf8408-->
计算 $df$ 只需四条熟悉的规则。第一，微分具有线性性。第二，它满足乘积法则 $d(\mathbf A\mathbf B)=d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$，因为展开 $(\mathbf A+d\mathbf A)(\mathbf B+d\mathbf B)$ 与 $\mathbf A\mathbf B+d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$ 之间只差二阶项 $d\mathbf A\,d\mathbf B$。第三，微分与转置可交换，即 $d(\mathbf A^\top)=(d\mathbf A)^\top$。第四，按元素施加的标量函数在每个元素上都遵循标量链式法则：$d\varphi(\mathbf X)=\varphi'(\mathbf X)\odot d\mathbf X$，其中 $\odot$ 表示按元素乘法。

<!--en:4c3fabeb-->
要将 $df$ 整理成 $\langle\mathbf M,d\mathbf x\rangle$ 的形式，我们只需要再添一件工具。*移动法则*（move rule）把紧挨着 $d\mathbf x$ 的因子移到内积的另一侧：

<!--en:61e38222-->
这直接源于迹的循环性质 $\operatorname{tr}(\mathbf X\mathbf Y)=\operatorname{tr}(\mathbf Y\mathbf X)$：$\operatorname{tr}(\mathbf A^\top\mathbf B\mathbf C)=\operatorname{tr}\bigl((\mathbf B^\top\mathbf A)^\top\mathbf C\bigr) =\operatorname{tr}(\mathbf C\mathbf A^\top\mathbf B)=\operatorname{tr}\bigl((\mathbf A\mathbf C^\top)^\top\mathbf B\bigr)$。用语言来说，位于变量左侧的因子移到另一侧后作为其转置放在左侧，位于变量右侧的因子移到另一侧后作为其转置放在右侧。按元素因子移到另一侧时保持不变：$\langle\mathbf A,\mathbf B\odot\mathbf C\rangle=\langle\mathbf A\odot\mathbf B,\mathbf C\rangle$，因为两边都等于 $\sum_{ij}A_{ij}B_{ij}C_{ij}$。

<!--en:e93aad74-->
最简单的两种情形各只需一行。对于线性型，$d(\mathbf a^\top\mathbf x)=\mathbf a^\top d\mathbf x=\langle\mathbf a,d\mathbf x\rangle$，因此 $\nabla_{\mathbf x}\,\mathbf a^\top\mathbf x=\mathbf a$。对于二次型，乘积法则作用于 $\mathbf x$ 的两个副本：

<!--en:5ebf0cf9-->
在第二个等号中，我们对一个 $1\times1$ 矩阵取了转置：$d\mathbf x^\top\mathbf A\mathbf x$ 是标量，因此它等于自身的转置 $\mathbf x^\top\mathbf A^\top d\mathbf x$。读出系数即得 $\nabla_{\mathbf x}\,\mathbf x^\top\mathbf A\mathbf x=(\mathbf A+\mathbf A^\top)\mathbf x$；只要 $\mathbf A$ 对称，它便简化为 $2\mathbf A\mathbf x$。

<!--en:259581d6-->
展开下标提供了第二条路径。逐分量计算同一个导数得到 $\partial\bigl(\sum_{ij}x_iA_{ij}x_j\bigr)/\partial x_k=\sum_jA_{kj}x_j+\sum_ix_iA_{ik}$，正好还原出 $(\mathbf A+\mathbf A^\top)\mathbf x$ 的第 $k$ 个分量。下标推导更长，但绝不会在转置上留有疑问；:numref:`sec_backprop` 正是用它推导矩阵乘积规则的。

<!--en:a9834374-->
检验任意矩阵恒等式的一个快捷方法是把所有矩阵都设为 $1\times1$，此时公式必须退化为熟悉的标量规则。我们的二次型梯度通过了这项检验，因为 $\frac{d}{dx}(ax^2)=2ax=(a+a)x$。这种 *$1\times1$ 检验*能可靠地发现系数错误或漏项，但对转置和因子顺序视而不见，因为 $1\times1$ 矩阵满足交换律且等于自身转置。形状规则能捕获大多数转置错误，但遗憾的是当因子为方阵时却无能为力——这正是本节开头警告过的陷阱。对于方阵因子，只有数值检验才能揪出错误。取 $\mathbf A=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ 与 $\mathbf x=(1,2)$，则 $\mathbf x^\top\mathbf A\mathbf x=x_1x_2$，其真实梯度 $(x_2,x_1)=(2,1)$ 等于 $(\mathbf A+\mathbf A^\top)\mathbf x$。而受标量规则 $2ax$ 诱导做出的朴素猜测 $2\mathbf A\mathbf x=(4,0)$ 既通过了 $1\times1$ 检验，又具有正确形状，却仍然是错的。

<!--en:67c6a4bd-->
微分法处理矩阵变量毫不费力。对于残差为 $\mathbf r=\mathbf W\mathbf x-\mathbf y$ 的最小二乘损失 $\ell=\|\mathbf W\mathbf x-\mathbf y\|^2$，令 $\mathbf W$ 变动得 $d\mathbf r=d\mathbf W\,\mathbf x$，移动法则将 $\mathbf x$ 移到另一侧：$d\ell=2\mathbf r^\top d\mathbf r=\langle 2\mathbf r,\ d\mathbf W\,\mathbf x\rangle =\langle2\mathbf r\mathbf x^\top,\ d\mathbf W\rangle$。因此，

<!--en:714d5ea5-->
这是残差与输入的秩一外积，自动具有 $\mathbf W$ 的形状。若改为令 $\mathbf x$ 变动，则 $d\mathbf r=\mathbf W\,d\mathbf x$，且 $\nabla_{\mathbf x}\ell=2\mathbf W^\top\mathbf r$。两种情形下，梯度都是两倍残差乘以与变量相乘的另一因子的转置。

<!--en:8706aec4-->
### 层的反向传播规则

<!--en:fa1d68a4-->
在网络内部，层 $\mathbf Y=\mathbf F(\mathbf X)$ 只是通向标量损失 $\ell$ 的长计算中的一步。构造它的完整雅可比矩阵完全不可行：将 $1000\times1000$ 权重矩阵应用于包含 $1000$ 个样本的小批量，会由 $10^6$ 个权重生成 $10^6$ 个输出，输出关于权重的雅可比矩阵将包含 $10^{12}$ 个元素。幸运的是，反向传播所需的远比这少得多。一层网络只需将损失关于其输出的梯度转化为损失关于其输入和权重的梯度。沿用 :numref:`subsec_mdl-backpropagation` 的记号，我们记 $\bar{\mathbf Y}=\nabla_{\mathbf Y}\ell$ 为 $\mathbf Y$ 的伴随量——现在它是一个与 $\mathbf Y$ 同形的矩阵，保存损失关于 $\mathbf Y$ 每个元素的全导数。

<!--en:04dfef0b-->
**命题（层的反向传播规则）**。*设 $\mathbf Y=\mathbf F(\mathbf X)$ 在 $\mathbf X$ 处可微，且 $\ell$ 是关于 $\mathbf Y$ 的可微标量函数。则复合函数 $\ell(\mathbf F(\mathbf X))$ 的伴随量 $\bar{\mathbf X}$ 是满足下式的唯一矩阵：*

<!--en:601c1b10-->
*其中 $d\mathbf Y$ 是由 $d\mathbf X$ 引起的 $\mathbf F$ 的一阶变化。*

<!--en:4c2f99ea-->
**证明**。由链式法则 :eqref:`eq_mdl-jacobian-chain`（将矩阵视作展平的向量），复合函数的线性部分等于 $\ell$ 的线性部分作用于 $\mathbf F$ 的线性部分：$d\ell=\langle\bar{\mathbf Y},d\mathbf Y\rangle$。由于 $d\mathbf Y$ 关于 $d\mathbf X$ 线性，$d\ell$ 也是如此，这意味着它可以对唯一的矩阵 $\mathbf M$ 写成 $\langle\mathbf M,d\mathbf X\rangle$。由 :eqref:`eq_mdl-differential-rule`，有 $\mathbf M=\bar{\mathbf X}$。$\blacksquare$

<!--en:cafb61c0-->
在实践中，应用该命题归结为应用移动法则。对于满足 $d\mathbf y=\mathbf J\,d\mathbf x$ 的向量层，它给出 $\langle\bar{\mathbf y},\mathbf J\,d\mathbf x\rangle=\langle\mathbf J^\top\bar{\mathbf y},d\mathbf x\rangle$，因此 $\bar{\mathbf x}=\mathbf J^\top\bar{\mathbf y}$：层的反向规则正是其线性化的转置。线性映射的转置也称为其伴随算子，“伴随量”这一名称正由此而来。写作 $\bar{\mathbf x}^\top=\bar{\mathbf y}^\top\mathbf J$，它恰好就是 :eqref:`eq_mdl-jacobian-product` 从左向右顺序中的一步。行向量乘以雅可比矩阵称为*向量–雅可比积*（vector–Jacobian product，VJP）。上述命题让我们无需构造雅可比矩阵就能直接对矩阵变量计算它。

<!--en:0eaf380a-->
深度学习中最常出现的导数就是矩阵乘积的导数。根据我们处理的是小批量还是单个向量，权重位于数据的右侧或左侧，因此我们同时推导两种布局。每行一个样本的小批量 $\mathbf X\in\mathbb R^{n\times d}$（正文通篇采用此约定）乘以权重矩阵 $\mathbf W\in\mathbb R^{d\times q}$ 得到 $\mathbf Y=\mathbf X\mathbf W$。乘积法则给出 $d\mathbf Y=d\mathbf X\,\mathbf W+\mathbf X\,d\mathbf W$，移动法则将内积拆分为每个变量一项：$\langle\bar{\mathbf Y},d\mathbf X\,\mathbf W\rangle+\langle\bar{\mathbf Y},\mathbf X\,d\mathbf W\rangle =\langle\bar{\mathbf Y}\mathbf W^\top,d\mathbf X\rangle+\langle\mathbf X^\top\bar{\mathbf Y},d\mathbf W\rangle$。读出两个系数即得

<!--en:7b52796b-->
对于写为列向量的单个样本 $\mathbf y=\mathbf W\mathbf x$，完全相同的计算给出

<!--en:77b78cc0-->
这与 :eqref:`eq_mdl-lstsq-grad` 的模式完全一致：权重梯度是输出伴随量与输入的外积。两种布局互为转置。若 $\mathbf x_i^\top$ 与 $\bar{\mathbf y}_i^\top$ 分别是 $\mathbf X$ 与 $\bar{\mathbf Y}$ 的各行，则小批量公式 $\mathbf X^\top\bar{\mathbf Y}=\sum_i\mathbf x_i\bar{\mathbf y}_i^\top$ 正是把每个样本对应的外积累加起来。

<!--en:7309c379-->
因此，线性层的反向传播由两次矩阵乘法组成，每次的规模都与前向乘法相同：前向传播耗时 $ndq$ 次乘法，反向传播耗时 $2ndq$ 次。检查形状可确认两个转置：$\bar{\mathbf Y}\mathbf W^\top$ 为 $n\times d$，与 $\mathbf X$ 一致；$\mathbf X^\top\bar{\mathbf Y}$ 为 $d\times q$，与 $\mathbf W$ 一致。更复杂矩阵运算（求逆、行列式与矩阵分解）的反向传播规则也遵循完全相同的方法 :cite:`Giles.2008b`。

<!--en:b65c8f43-->
再添两类层就能拼出完整的多层感知机。按元素激活 $\mathbf Y=\boldsymbol\varphi(\mathbf X)$ 满足 $d\mathbf Y=\varphi'(\mathbf X)\odot d\mathbf X$，将 $\varphi'(\mathbf X)$ 移到内积另一侧得到 $\bar{\mathbf X}=\varphi'(\mathbf X)\odot\bar{\mathbf Y}$——即前面提到的对角雅可比矩阵直接作为掩码施加。偏置加法 $\mathbf y=\mathbf z+\mathbf b$ 满足 $d\mathbf y=d\mathbf b$，因此 $\bar{\mathbf b}=\bar{\mathbf y}$。对于小批量，偏置通过 $\mathbf Z=\mathbf X\mathbf W+\mathbf 1\mathbf b^\top$ 跨行广播，这不过是又一次矩阵乘法，给出 $\bar{\mathbf b}=\bar{\mathbf Z}^\top\mathbf 1$，即将伴随量在所有样本上求和。这三条局部规则正是 :numref:`sec_backprop` 组装多层感知机完整反向传播的基石。

<!--en:416a7444-->
它们也能让我们推导出开篇的权重梯度矩阵。在 $\mathbf x=(1,1)$ 处，从 $\bar g=1$ 开始对 :numref:`fig_mdl-cal-relu-net-jacobian` 中的网络逐层反向传播：

<!--en:039dbbd0-->
1. 输出层 $g=\mathbf w_2^\top\mathbf h$ 给出 $\bar{\mathbf h}=\mathbf w_2=(2,-1)$ 与 $\bar{\mathbf w}_2=\mathbf h=(3,0)$。

<!--en:f0ee916a-->
2. ReLU 给出 $\bar{\mathbf a}=\mathbf m\odot\bar{\mathbf h}=(2,0)$，偏置给出 $\bar{\mathbf b}=\bar{\mathbf a}=(2,0)$。

<!--en:032d0326-->
3. 仿射映射 $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$ 给出 $\bar{\mathbf W}_1=\bar{\mathbf a}\,\mathbf x^\top=\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$ 与 $\bar{\mathbf x}=\mathbf W_1^\top\bar{\mathbf a}=(2,4)$。

<!--en:f6f4346c-->
注意 $\bar{\mathbf x}$ 正是我们先前求得的雅可比行向量 $(2,4)$ 的转置，而 $\bar{\mathbf W}_1$ 正是我们在开篇通过微调权重得到的矩阵。在代码中对 `g` 关于 $\mathbf W_1$、$\mathbf b$ 与 $\mathbf w_2$ 求导，可验证这三个数组全部一致。

<!--en:c07086a7-->
值得留意零元素落在哪里。非活跃隐藏单元留下了三个零：$\bar{\mathbf W}_1$ 中的一整行零、$\bar{\mathbf b}$ 中的一个零，以及 $\bar{\mathbf w}_2$ 中的一个零（因为与 $w_{2,2}$ 相乘的是它的输出 $h_2=0$）。在该输入上执行一次训练步骤，该单元的全部四个参数都不会有任何变动。

<!--en:ab481cff-->
我们还欠一个能在方阵因子上捕获错位转置的数值测试。一个不可能失败的测试什么也证明不了，因此我们特意设计如下测试以暴露错误：下面的每个因子都是随机方阵（因而非对称），并且我们把每条正确规则与一个同形的似是而非的错误猜测并排打印。我们同时测试二次型与矩阵乘积。对于矩阵乘积，我们对随机 $\bar{\mathbf Y}$ 定义的标量 $\langle\bar{\mathbf Y},\mathbf X\mathbf W\rangle$ 求导；根据层的反向传播规则命题，它关于 $\mathbf X$ 与 $\mathbf W$ 的梯度恰好就是 $\bar{\mathbf X}$ 与 $\bar{\mathbf W}$。

<!--en:74ac018c-->
推导出的规则均打印 `True`，而错误猜测均打印 `False`。这里测试的设计甚至比结果本身更重要。若采用矩形因子，比如 $3\times4$ 的 $\mathbf X$ 与 $4\times2$ 的 $\mathbf W$，矩阵乘积的两个错误猜测甚至无法运行：错位的转置会在比较任何数值之前就触发形状报错，这正是形状规则在发挥作用。同样，若 $\mathbf A$ 对称，错误猜测 $2\mathbf A\mathbf x$ 会与真实梯度吻合从而蒙混过关。最棘手的情形是方阵且非对称的因子，因此数值检验必须抽取这类矩阵。

<!--en:d0ceddc4-->
矩阵乘积规则同样能轻松处理两个因子均未知的损失，例如练习 :exref:`ex_mdl-matrix-calculus-matmul-rules` 中的矩阵分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$。在每种情形下，反向规则都将传入的伴随量乘以前向传播中与该变量相乘的因子的转置。同时请注意每条规则需要哪些前向值：矩阵乘积需要 $\mathbf X$ 与 $\mathbf W$，激活层需要 $\varphi'(\mathbf X)$，偏置层则什么都不需要。反向传播必须保留来自前向传播的这些中间值，这一内存开销将在 :numref:`sec_mdl-matrix-calculus-autodiff` 中直接度量。

<!--en:5acc5c1a-->
### Softmax 与交叉熵

<!--en:d092ce06-->
分类器最常计算的导数是 softmax 与交叉熵损失复合后的导数。Softmax 将得分向量 $\mathbf z$——即 *logit*——转换为概率向量：令 $S=\sum_k e^{z_k}$，则 $p_i=e^{z_i}/S$。与 :numref:`sec_mdl-multivariable_calculus` 中给出二元对数求和指数 Hessian 矩阵完全相同的商法则，对任意类别数都能给出 softmax 的雅可比矩阵。记 $i=j$ 时 $\delta_{ij}=1$、否则为 $0$，有

<!--en:3d2707f7-->
换言之，增大第 $i$ 个 logit 会以 $p_i(1-p_i)$ 的速率提高 $p_i$，并以 $p_ip_j$ 的速率降低其他每个概率 $p_j$。作为快速检验，由于概率之和为一，$\mathbf J\mathbf 1=\mathbf p-\mathbf p(\mathbf p^\top\mathbf 1)=\mathbf 0$。这必然成立，因为给每个 logit 加上同一个常数不会改变 $\mathbf p$；因此，softmax 的雅可比矩阵总是奇异的。

<!--en:9bcc8f9a-->
注意 $\mathbf J_{\operatorname{softmax}}$ 还是对称的，这是任意雅可比矩阵未必具备的性质。原因在于它实际上是一个 Hessian 矩阵：softmax 正是本章贯穿例子——对数求和指数函数 $\operatorname{LSE}(\mathbf z)=\log\sum_k e^{z_k}$——的梯度，因为 $\partial\operatorname{LSE}/\partial z_i=e^{z_i}/S=p_i$，而梯度的雅可比矩阵正是其 Hessian 矩阵。与二元公式相比，:eqref:`eq_mdl-softmax-jacobian` 为该矩阵增添了清晰的统计含义。它是以概率 $\mathbf p$ 抽取的独热向量的协方差矩阵，因此对任意 $\mathbf z$ 和任意向量 $\mathbf v$，二次型 $\mathbf v^\top\mathbf J\mathbf v=\sum_ip_iv_i^2-\bigl(\sum_ip_iv_i\bigr)^2$ 就是 $\mathbf v$ 的各分量在分布 $\mathbf p$ 下的方差。由于方差永不为负，这一 Hessian 矩阵处处半正定，从而证明了对数求和指数函数是凸函数。常数向量 $\mathbf v$ 的方差为零，再次还原了零空间向量 $\mathbf 1$。

<!--en:a37d3975-->
现在将 softmax 与针对目标分布 $\mathbf y$ 的交叉熵损失 $\ell=-\sum_i y_i\log p_i$ 复合。链式法则将行向量 $\partial\ell/\partial\mathbf p=(-y_i/p_i)_i$ 与 :eqref:`eq_mdl-softmax-jacobian` 相乘，代数式随即大幅化简：

<!--en:d8179c49-->
关于 logit 的梯度就是预测概率减去目标，这正是 :numref:`subsec_softmax_and_derivatives` 中写作 $\hat{\mathbf y}-\mathbf y$ 的公式。由于最后一步仅用到了 $\sum_iy_i=1$，该结论对任意概率向量 $\mathbf y$ 都成立，而不仅限于独热标签——因此标签平滑与蒸馏目标均遵循完全相同的公式。若目标之和不为一，梯度则变为 $(\sum_iy_i)\,\mathbf p-\mathbf y$。例如在 $\mathbf z=(1,-0.5,2)$ 处，有 $\mathbf p=(0.254,\ 0.057,\ 0.690)$；以第二类为目标时，梯度为 $(0.254,\ -0.943,\ 0.690)$。

<!--en:14f97036-->
在实践中，框架出于数值稳定性将 softmax 与交叉熵融合为单个原语（:numref:`subsec_softmax-implementation-revisited`、:numref:`subsec_mdl-stable-softmax`）。下面我们用自动微分计算 $\mathbf z$ 处的 softmax 雅可比矩阵并打印其特征值，按照我们的方差论证，这些特征值应当非负且恰好有一个零。随后我们分别对上述独热目标和分量之和不为一的双热目标 $\mathbf y=(1,1,0)$ 求融合损失的梯度。

<!--en:45ba0539-->
特征值为 $0$、$0.079$ 和 $0.378$：一个零（对应方向 $\mathbf 1$）与两个正值。对于独热目标，融合损失的梯度为 $\mathbf p-\mathbf y=(0.2537,-0.9434,0.6897)$，与手算完全吻合。然而对于双热目标，它返回 $(-0.4926,-0.8868,1.3793)$，即 $2\mathbf p-\mathbf y$，而不是旁边打印的 $\mathbf p-\mathbf y$。“预测减去目标”是目标之和为一所带来的性质，而非损失本身单独具备的性质。

<!--en:2673f521-->
这里我们针对简单的三层链手动计算了 $\mathbf J_K\cdots\mathbf J_1$。在实践中，程序必须处理任意分叉与汇聚的计算图，保留每条反向规则所需的前向值，并无论网络有多少参数都能以仅相当于网络前向求值常数倍的代价算出所有梯度。这样的程序就是自动微分，也是 :numref:`sec_mdl-matrix-calculus-autodiff` 的主题。

<!--en:30ac03ff-->
## 小结

<!--en:e9db935f-->
映射 $\mathbf f:\mathbb R^n\to\mathbb R^m$ 的雅可比矩阵是其最佳线性近似对应的 $m\times n$ 矩阵，元素为 $[\mathbf J_{\mathbf f}]_{ij}=\partial f_i/\partial x_j$；梯度（单行向量，写作列向量）与 Hessian 矩阵（梯度的雅可比矩阵）都是它的特例。网络关于输入的导数是各层雅可比矩阵的连乘积 $\mathbf J_K\cdots\mathbf J_1$，而乘法顺序决定了计算代价：对于三层宽度为 $1000$ 的网络，分别是三百万次与二十亿次乘法。微分法则 $df=\langle\nabla f,d\mathbf x\rangle$ 以变量的原形状自动推导出每层所需的全部梯度，包括矩阵乘积的反向传播规则 $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ 与 $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$，以及 softmax 与交叉熵复合后化简为 $\mathbf p-\mathbf y$。虽然形状规则与 $1\times1$ 检验能捕获手算推导中的绝大多数失误，但方阵因子上的错位转置会同时逃过这两项检查，必须在非对称矩阵上进行数值测试。

<!--en:2294243a-->
## 练习

<!--en:ccf39f10-->
1. **ReLU 网络的雅可比矩阵**。设 $\mathbf g(\mathbf x)=\mathbf W_2\,\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$，其中 $\mathbf W_1\in\mathbb R^{h\times n}$、$\mathbf b\in\mathbb R^h$、$\mathbf W_2\in\mathbb R^{m\times h}$，$\boldsymbol\varphi$ 为按元素 ReLU。假设预激活值 $\mathbf W_1\mathbf x+\mathbf b$ 的任何分量都不为零。由 :eqref:`eq_mdl-jacobian-chain`，有 $\mathbf J_{\mathbf g}(\mathbf x)=\mathbf W_2\mathbf M(\mathbf x)\mathbf W_1$，其中对角矩阵 $\mathbf M(\mathbf x)$ 对每个活跃隐藏单元取 $1$，对每个非活跃单元取 $0$。
    1. 证明对任意充分小的 $\boldsymbol\delta$，都有 $\mathbf g(\mathbf x+\boldsymbol\delta)=\mathbf g(\mathbf x)+\mathbf J_{\mathbf g}(\mathbf x)\,\boldsymbol\delta$ 精确成立，从而 :eqref:`eq_mdl-jacobian-linearization` 中的余项恒为零。对于本节在 $\mathbf x=(1,1)$ 处的 2-2-1 网络，求使该式对所有满足 $\|\boldsymbol\delta\|_\infty<r$ 的 $\boldsymbol\delta$ 均成立的最大 $r$。当 $n=m=2$ 时，小圆在 $\mathbf g$ 下的像与 :numref:`fig_mdl-cal-jacobian-ellipse` 中的像有何不同？
    1. 设在 $\mathbf x$ 处有 $k$ 个隐藏单元处于活跃状态。证明 $\operatorname{rank}\mathbf J_{\mathbf g}(\mathbf x)\le k$。当 $n=m=2$ 且 $k=1$ 时，$\mathbf x$ 周围小圆的像是什么？
    1. 描述使某个预激活值为零的输入集合。当 $\mathbf x$ 穿过该集合时，$\mathbf J_{\mathbf g}$ 会发生什么变化？
   :exlabel:`ex_mdl-matrix-calculus-relu-jacobian`

<!--en:2d87440b-->
1. [code] **最廉价的链式乘法顺序**。● 由 :eqref:`eq_mdl-jacobian-product`，长度为 $K$ 的映射链的雅可比矩阵为 $\mathbf J_K\cdots\mathbf J_1$，其中 $\mathbf J_k\in\mathbb R^{d_k\times d_{k-1}}$。$p\times q$ 矩阵乘以 $q\times r$ 矩阵需要 $pqr$ 次乘法。
    1. 写出从右向左相乘的前向顺序以及从左向右相乘的反向顺序各自的代价（作为 $d_0,\ldots,d_K$ 的函数）。对宽窄交替的映射 $(d_0,\ldots,d_4)=(1000,10,1000,10,1000)$ 分别计算两种顺序的代价，并与本节对 $(1\times h)(h\times h)(h\times h)(h\times n)$ 的计数结果比较。
    1. 在子链 $\mathbf J_j\cdots\mathbf J_i$ 上编写动态规划程序，找出最廉价的加括号方式，并在 (a) 的维度上运行它。它选择了哪种顺序？比 (a) 中较优的顺序便宜多少倍？
    1. 对于标量输出（$d_K=1$），在数千个随机维度向量上比较最优顺序与反向顺序，其中 $K$ 取 $2$ 到 $6$ 之间，$d_0,\ldots,d_{K-1}$ 各自从 $\{1,\ldots,10\}$ 中均匀随机抽取。刻画存在比反向顺序更廉价方案的维度向量特征。
   :exlabel:`ex_mdl-matrix-calculus-chain-order`

<!--en:9ab95190-->
3. [code] **矩阵乘积的反向传播规则**。
    1. 对 $\mathbf Y=\mathbf X\mathbf W$，用微分法推导 :eqref:`eq_mdl-matmul-vjp`，再按元素下标重新推导一次以确认转置。
    1. 在 $\mathbf X\in\mathbb R^{3\times4}$、$\mathbf W\in\mathbb R^{4\times2}$ 与随机伴随量 $\bar{\mathbf Y}$ 上，使用向量–雅可比积 `backward(head_grad)` 验证两条规则。统计前向乘积与两个反向乘积的乘法次数。
    1. 对于残差为 $\mathbf R=\mathbf X-\mathbf U\mathbf V$ 的矩阵分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$，数值检验 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 与 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$。然后写出固定一个因子、令另一个因子梯度为零的交替最小二乘步，并证明每一步都是一次线性方程组求解。
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:099dd688-->
3. [code] **矩阵乘积的反向传播规则**。
    1. 对 $\mathbf Y=\mathbf X\mathbf W$，用微分法推导 :eqref:`eq_mdl-matmul-vjp`，再按元素下标重新推导一次以确认转置。
    1. 在 $\mathbf X\in\mathbb R^{3\times4}$、$\mathbf W\in\mathbb R^{4\times2}$ 与随机伴随量 $\bar{\mathbf Y}$ 上，使用向量–雅可比积 `torch.func.vjp` 验证两条规则。统计前向乘积与两个反向乘积的乘法次数。
    1. 对于残差为 $\mathbf R=\mathbf X-\mathbf U\mathbf V$ 的矩阵分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$，数值检验 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 与 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$。然后写出固定一个因子、令另一个因子梯度为零的交替最小二乘步，并证明每一步都是一次线性方程组求解。
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c364a51f-->
3. [code] **矩阵乘积的反向传播规则**。
    1. 对 $\mathbf Y=\mathbf X\mathbf W$，用微分法推导 :eqref:`eq_mdl-matmul-vjp`，再按元素下标重新推导一次以确认转置。
    1. 在 $\mathbf X\in\mathbb R^{3\times4}$、$\mathbf W\in\mathbb R^{4\times2}$ 与随机伴随量 $\bar{\mathbf Y}$ 上，使用向量–雅可比积 `tape.gradient(..., output_gradients=...)` 验证两条规则。统计前向乘积与两个反向乘积的乘法次数。
    1. 对于残差为 $\mathbf R=\mathbf X-\mathbf U\mathbf V$ 的矩阵分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$，数值检验 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 与 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$。然后写出固定一个因子、令另一个因子梯度为零的交替最小二乘步，并证明每一步都是一次线性方程组求解。
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c0ec462d-->
3. [code] **矩阵乘积的反向传播规则**。
    1. 对 $\mathbf Y=\mathbf X\mathbf W$，用微分法推导 :eqref:`eq_mdl-matmul-vjp`，再按元素下标重新推导一次以确认转置。
    1. 在 $\mathbf X\in\mathbb R^{3\times4}$、$\mathbf W\in\mathbb R^{4\times2}$ 与随机伴随量 $\bar{\mathbf Y}$ 上，使用向量–雅可比积 `jax.vjp` 验证两条规则。统计前向乘积与两个反向乘积的乘法次数。
    1. 对于残差为 $\mathbf R=\mathbf X-\mathbf U\mathbf V$ 的矩阵分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$，数值检验 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 与 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$。然后写出固定一个因子、令另一个因子梯度为零的交替最小二乘步，并证明每一步都是一次线性方程组求解。
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:871cc9b3-->
4. **Softmax 向量–雅可比积**。反向传播从不构造 softmax 雅可比矩阵 :eqref:`eq_mdl-softmax-jacobian`。它将概率的伴随量 $\mathbf u=\bar{\mathbf p}$ 直接映射为 logit 的伴随量 $\bar{\mathbf z}=\mathbf J_{\operatorname{softmax}}^\top\mathbf u$。
    1. 证明 $\mathbf J_{\operatorname{softmax}}^\top\mathbf u=\mathbf p\odot\bigl(\mathbf u-(\mathbf p^\top\mathbf u)\,\mathbf 1\bigr)$，其中 $\odot$ 为按元素乘法。对于 $n$ 个类别，比较该公式的运算量与构造 $\mathbf J_{\operatorname{softmax}}$ 再乘以 $\mathbf u$ 的运算量。
    1. 自注意力对 $n\times n$ 得分矩阵 $\mathbf S$ 的每一行施加 softmax 并产生权重矩阵 $\mathbf P$。$\mathbf P$ 关于 $\mathbf S$ 的雅可比矩阵共有多少个元素？其中最多有多少个非零元素？在 float32 下取 $n=4096$ 个词元，比较完整雅可比矩阵、其非零元素以及按行应用 (a) 中公式所返回的 $\mathbf S$ 伴随量各自占用的内存。

<!--en:cefb1804-->
1. [code] **LayerNorm 的雅可比矩阵**。层规范化 :cite:`Ba.Kiros.Hinton.2016` 将 $\mathbf x\in\mathbb R^n$ 映射为 $\hat{\mathbf x}=(\mathbf x-\mu\mathbf 1)/\sigma$，其中 $\mu=\frac1n\sum_ix_i$，$\sigma^2=\frac1n\sum_i(x_i-\mu)^2>0$（不含可学习缩放与 $\epsilon$）。
    1. 用微分法证明 $\mathbf J=\frac1\sigma\bigl(\mathbf I-\frac1n\mathbf 1\mathbf 1^\top-\frac1n\hat{\mathbf x}\hat{\mathbf x}^\top\bigr)$。*提示*：$d\mu=\frac1n\mathbf 1^\top d\mathbf x$ 且 $d\sigma=\frac1n\hat{\mathbf x}^\top d\mathbf x$。
    1. 证明 $\mathbf 1$ 与 $\hat{\mathbf x}$ 正交且 $\|\hat{\mathbf x}\|^2=n$。推出 $\sigma\mathbf J$ 是到 $\operatorname{span}\{\mathbf 1,\hat{\mathbf x}\}$ 正交补上的正交投影，且对 $n\ge2$ 有 $\operatorname{rank}\mathbf J=n-2$。LayerNorm 无法“看见”输入的哪两种变化？为什么？
    1. 对随机 $\mathbf x\in\mathbb R^5$，将 (a) 及两个零空间向量与自动微分计算的雅可比矩阵核对，并打印 $\mathbf J$ 的特征值。

<!--en:d89dd310-->
1. **对数行列式的梯度**。● 归一化流（normalizing flow）:cite:`rezende2015variational` 让随机向量 $\mathbf X$ 穿过若干可逆层。对于单层 $\mathbf Y=\mathbf g(\mathbf X)$，由概率密度的变量替换公式，$\mathbf Y$ 在 $\mathbf g(\mathbf x)$ 处的对数密度为 $\log p_{\mathbf X}(\mathbf x)-\log|\det\mathbf J_{\mathbf g}(\mathbf x)|$。对于线性层 $\mathbf x\mapsto\mathbf A\mathbf x$，修正项为 $-\log|\det\mathbf A|$，因此最大似然训练需要对 $\log|\det\mathbf A|$ 关于 $\mathbf A$ 求导。
    1. 将 $\det(\mathbf I+t\mathbf M)$ 展开至 $t$ 的一阶，并利用 $\det(\mathbf A+d\mathbf A)=\det\mathbf A\,\det(\mathbf I+\mathbf A^{-1}d\mathbf A)$ 为可逆矩阵 $\mathbf A$ 推导 Jacobi 公式 $d\det\mathbf A=\det\mathbf A\,\operatorname{tr}(\mathbf A^{-1}d\mathbf A)$。结合 :eqref:`eq_mdl-differential-rule` 推出 $\nabla_{\mathbf A}\log|\det\mathbf A|=\mathbf A^{-\top}$。为什么 $\det\mathbf A$ 的符号无关紧要？
    1. 在随机可逆 $3\times3$ 矩阵上，通过对 `np.linalg.slogdet` 做中心差分来验证该恒等式。
    1. 当 $\mathbf A$ 趋近奇异矩阵时，梯度的范数如何变化？这对权重矩阵接近奇异的流层意味着什么？

<!--en:7e8e86cf-->
1. **谱范数的梯度**。● 谱规范化（spectral normalization）:cite:`Miyato.Kataoka.Koyama.ea.2018` 将网络的每个权重矩阵 $\mathbf W$ 除以其最大奇异值 $\sigma_1(\mathbf W)$，因此训练需要对 $\sigma_1$ 求导。
    1. 设 $\mathbf S$ 为实对称矩阵，具有单特征值 $\lambda$ 及单位特征向量 $\mathbf q$，将其扰动为 $\mathbf S+t\mathbf E$（$\mathbf E$ 对称）。已知由 $(\mathbf S+t\mathbf E)\mathbf q=\lambda\mathbf q$ 与 $\mathbf q^\top\mathbf q=1$ 定义的 $\lambda(t)$ 与 $\mathbf q(t)$ 在 $t=0$ 附近可微（因为 $\lambda$ 是单特征值，由隐函数定理保证）。在 $t=0$ 处对两式求导，证明 Hellmann–Feynman 定理 $\lambda'(0)=\mathbf q^\top\mathbf E\,\mathbf q$，并给出内积 $\operatorname{tr}(\mathbf A^\top\mathbf B)$ 下的 $\nabla_{\mathbf S}\lambda$。
    1. 将 (a) 应用于 $\sigma_1(\mathbf W)^2=\lambda_{\max}(\mathbf W^\top\mathbf W)$，证明当 $\sigma_1>0$ 为单奇异值时有 $\nabla_{\mathbf W}\sigma_1=\mathbf u_1\mathbf v_1^\top$，其中 $\mathbf u_1$ 与 $\mathbf v_1$ 分别为最大左、右奇异向量。为什么需要 $\sigma_1>0$？考虑 $\mathbf w=\mathbf 0$ 附近的 $\mathbf W=\mathbf w\in\mathbb R^{n\times1}$。在 NumPy 中对随机 $5\times3$ 矩阵用中心差分检验该公式。
    1. 对正负微小 $t$ 计算 $\sigma_1(\mathbf I+t\operatorname{diag}(1,-1))$。$\sigma_1$ 在 $2\times2$ 单位矩阵处可微吗？(a) 中的哪条假设在该处失效了？

    *改编自 Alan Edelman 与 Steven G. Johnson，[《面向机器学习及更广领域的矩阵微积分》习题集 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf)，MIT 18.S096，IAP 2023，第 3 题。*

<!--en:37006531-->
[讨论](https://d2l.discourse.group/t/36857)

<!--en:e1f80a3e-->
矩阵微积分<br>**雅可比矩阵 · 链式法则与乘法顺序 · 微分法 · 层反向规则（VJP）· softmax 与交叉熵**

<!--en:d0f87d05-->
::: {.slide title="从标量节点到向量与矩阵层"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:96efe379-->
- **在 $\mathbf{x} = (1, 1)^\top$ 处的 2-2-1 ReLU 网络**：$g(\mathbf{x}) = \mathbf{w}_2^\top\boldsymbol{\varphi}(\mathbf{W}_1\mathbf{x} + \mathbf{b})$ 给出 $\mathbf{a} = (3, -2)^\top$、$\mathbf{h} = (3, 0)^\top$ 以及 $g = 6$。

<!--en:64181478-->
- **三种不同的导数形状**：输入雅可比矩阵 $\partial g/\partial\mathbf{x} \in \mathbb{R}^{1 \times 2}$、权重梯度 $\nabla_{\mathbf{W}_1}g \in \mathbb{R}^{2 \times 2}$ 与隐藏层雅可比矩阵 $\partial\mathbf{h}/\partial\mathbf{x} \in \mathbb{R}^{2 \times 2}$。

<!--en:48cd7aad-->
- **转置错误隐患**：方阵权重上漏掉转置不会触发形状报错；微分法可避免这一问题。

<!--en:13c16d9b-->
::: {.slide title="雅可比矩阵：向量函数的最佳线性映射"}

<!--en:d4577a42-->
[定义与元素]{.kicker}

<!--en:ad547e4e-->
- **一阶向量线性化**：$\mathbf{f}(\mathbf{x} + \boldsymbol{\delta}) = \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}(\mathbf{x})\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$，其中 $[\mathbf{J}_{\mathbf{f}}(\mathbf{x})]_{ij} = \frac{\partial f_i}{\partial x_j}(\mathbf{x}) \in \mathbb{R}^{m \times n}$。

<!--en:132eb3c0-->
- **行视角与列视角**：第 $i$ 行是 $\nabla f_i(\mathbf{x})^\top$；第 $j$ 列是 $\partial\mathbf{f}/\partial x_j$。

<!--en:d8265172-->
- **弯曲映射 $(x+\sin y, y+x^2/2)^\top$ 在 $(0.5, 0.5)^\top$ 处**：$\mathbf{J}_{\mathbf{f}} = \left(\begin{smallmatrix}1 & \cos 0.5 \\ 0.5 & 1\end{smallmatrix}\right)$。

<!--en:4642dbb5-->
::: {.slide title="雅可比矩阵的几何意义：圆映射为椭圆"}

<!--en:7dff711d-->
[奇异值形变]{.kicker}

<!--en:1b9d1321-->
- **局部仿射形变**：在 $\mathbf{x}_0 = (0.5, 0.5)^\top$ 附近，$\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta})$ 表现得像线性变换 $\mathbf{f}(\mathbf{x}_0) + \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}$。

<!--en:d5894f06-->
- **奇异值决定半轴长**：任意矩阵都将半径为 $r$ 的圆映射为半轴长为 $r\sigma_1$ 与 $r\sigma_2$ 的椭圆，其中 $\sigma_1 \approx 1.706$ 和 $\sigma_2 \approx 0.329$ 是 $\mathbf{J}(\mathbf{x}_0)$ 的奇异值。

<!--en:fb9bbdf0-->
- **差距的二次收敛**：半径 $r = 0.35$ 时，真实像（蓝色）与雅可比椭圆（橙色虚线）的最大偏差为 $0.061$；半径减半至 $r = 0.175$，差距缩小四倍至 $0.015$。

<!--en:03a44dab-->
::: {.slide title="验证雅可比矩阵的二次余项衰减"}

<!--en:7484a6ca-->
[经验检验]{.kicker}

<!--en:3f8fcdd9-->
将步长 $\boldsymbol{\delta}$ 每次缩小十倍，证实相对线性近似误差 $\|\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta}) - \mathbf{f}(\mathbf{x}_0) - \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}\| / \|\boldsymbol{\delta}\|$ 随 $\|\boldsymbol{\delta}\|$ 线性趋于零：

<!--en:5c404f30-->
**雅可比矩阵存在的充分条件**：正如 §{sec_mdl-multivariable_calculus} 所示，仅有偏导数存在并不够（$2xy/(x^2+y^2)$ 在 $\mathbf{0}$ 处无雅可比矩阵）；若所有偏导数 $\partial f_i / \partial x_j$ 在 $\mathbf{x}$ 附近**连续**，则 $\mathbf{f}$ 在 $\mathbf{x}$ 处可微，且光滑（$C^2$）映射具有 $O(\|\boldsymbol{\delta}\|^2)$ 误差。

<!--en:7ef510b6-->
::: {.slide title="分子布局、分母布局与形状规则"}

<!--en:f2a77ed4-->
[形状约定]{.kicker}

<!--en:3ec2624f-->
- **雅可比矩阵 $\mathbf{J}_{\mathbf{f}} \in \mathbb{R}^{m \times n}$（分子布局）**：直接通过 $\mathbf{J}_{\mathbf{g}}\mathbf{J}_{\mathbf{f}}$ 复合而无需转置。

<!--en:c94acb1a-->
- **梯度 $\nabla_{\mathbf{X}} f$（黄金形状不变量）**：通过 $df = \langle \nabla_{\mathbf{X}} f, d\mathbf{X}\rangle$ 始终与 $\mathbf{X}$ 形状完全一致（列向量 $\mathbb{R}^{n \times 1}$ 或矩阵 $\mathbb{R}^{p \times q}$）。

<!--en:0f5e69ed-->
- **Hessian 矩阵 $\mathbf{H}_f = \mathbf{J}_{\nabla f} \in \mathbb{R}^{n \times n}$**：梯度映射的雅可比矩阵。

<!--en:9297b85f-->
::: {.slide title="雅可比矩阵的链式法则：矩阵乘法"}

<!--en:4bd86744-->
[映射复合]{.kicker}

<!--en:992e4c41-->
- **矩阵链式法则**：若 $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^p$ 与 $\mathbf{g} : \mathbb{R}^p \to \mathbb{R}^m$ 可微，则 $\mathbf{J}_{\mathbf{g} \circ \mathbf{f}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}(\mathbf{f}(\mathbf{x}))\,\mathbf{J}_{\mathbf{f}}(\mathbf{x})$。

<!--en:7f494752-->
- **三行证明**：$\boldsymbol{\eta} = \mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|) \implies \mathbf{g}(\mathbf{y}+\boldsymbol{\eta}) = \mathbf{g}(\mathbf{y}) + \mathbf{B}\mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$。

<!--en:b168b3d1-->
- **与路径求和的联系**：$[\mathbf{B}\mathbf{A}]_{ik} = \sum_{j=1}^p \frac{\partial g_i}{\partial y_j}\frac{\partial f_j}{\partial x_k}$。

<!--en:12f6e8d1-->
::: {.slide title="多层感知机的雅可比矩阵"}

<!--en:1ab75ad2-->
[层因子]{.kicker}

<!--en:f631a960-->
- **2-2-1 $\mathrm{ReLU}$ 网络中的三个复合层**：
  1. 仿射层 $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$ 的雅可比矩阵为 $\mathbf{J}_1 = \mathbf{W}_1$。
  2. 按元素 $\mathrm{ReLU}$ 层 $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$ 解耦各坐标，因此其雅可比矩阵为对角阵 $\mathbf{J}_2 = \operatorname{diag}(\mathbf{m})$，指示掩码 $m_i = \mathbf{1}(a_i > 0)$。
  3. 输出层 $g = \mathbf{w}_2^\top \mathbf{h}$ 的 $1 \times 2$ 行雅可比矩阵为 $\mathbf{J}_3 = \mathbf{w}_2^\top$。

<!--en:25c61bfd-->
- **在 $\mathbf{x} = (1, 1)^\top$（$\mathbf{a} = (3, -2)^\top$，$\mathbf{m} = (1, 0)^\top$）处**：连乘给出 $(2, 4)$：
  $$\mathbf{J}_g(\mathbf{x}) = \mathbf{w}_2^\top \operatorname{diag}(\mathbf{m})\,\mathbf{W}_1$$

<!--en:0fbfc3f8-->
::: {.slide title="在代码中检验 2-2-1 网络的雅可比矩阵"}

<!--en:0b41a912-->
[自动微分验证]{.kicker}

<!--en:05c5b73e-->
对于 $K$ 层网络 $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$，反复应用链式法则得 $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$，使权重矩阵 $\mathbf{W}_k$ 与 $O(n)$ 对角激活掩码 $\operatorname{diag}(\boldsymbol{\varphi}_k')$ 交错相乘：

<!--en:f64209b0-->
::: {.slide title="深层雅可比乘积：范数消失与爆炸"}

<!--en:5695923a-->
[谱标度]{.kicker}

<!--en:f992edef-->
- **随深度的指数标度（$\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$）**：对于重复矩阵 $\mathbf{W} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$，$\mathbf{W}^K = \mathbf{V}\boldsymbol{\Lambda}^K\mathbf{V}^{-1}$ 按 $|\lambda_{\max}|^K$ 标度。

<!--en:439bb8d8-->
- **在深度 $K = 50$ 处**：$|\lambda_{\max}| = 0.9 \implies 0.9^{50} \approx 0.005$（消失）；$|\lambda_{\max}| = 1.1 \implies 1.1^{50} \approx 117$（爆炸）。

<!--en:89772c56-->
- **输入梯度与权重梯度**：$\mathbf{J}_K \cdots \mathbf{J}_1$ 给出 $\partial g/\partial\mathbf{x}$；训练需要的是 $\nabla_{\mathbf{W}_k}\ell$。

<!--en:72f7e9ca-->
::: {.slide title="结合律与 670× 的代价差距"}

<!--en:a688e324-->
[乘法顺序]{.kicker}

<!--en:db9d17e9-->
- **同一乘积，不同加括号方式**：为对标量损失 $\ell$ 求导，我们将 $1 \times h$ 行向量 $\mathbf{u}^\top = \partial\ell/\partial\mathbf{h}_3$ 乘入 $\mathbf{J}_3\mathbf{J}_2\mathbf{J}_1$（$h = n = 1000$）。

<!--en:d649d55e-->
- **从左向右（反向模式 / VJP）**：$(((\mathbf{u}^\top \mathbf{J}_3)\mathbf{J}_2)\mathbf{J}_1)$ 使每个中间结果保持为 $1 \times h$ 行向量：三次矩阵–向量乘法共需 $h^2 + h^2 + hn = 3 \times 10^6$ 次乘法。

<!--en:a6cb1ef8-->
- **从右向左（矩阵–矩阵乘法陷阱）**：先形成 $\mathbf{J}_2\mathbf{J}_1$ 与 $\mathbf{J}_3(\mathbf{J}_2\mathbf{J}_1)$ 需要 $2h^2n + hn = 2.001 \times 10^9$ 次乘法——**慢了 $667\times$（$2h/3$）**。

<!--en:764cda10-->
::: {.slide title="微分法：一条规则取代求导表"}

<!--en:13e64b06-->
[一阶微分]{.kicker}

<!--en:324d75e8-->
- **第 1 步：展开 $df$**：应用线性性、矩阵乘积法则 $d(\mathbf{A}\mathbf{B}) = (d\mathbf{A})\mathbf{B} + \mathbf{A}(d\mathbf{B})$、转置 $d(\mathbf{A}^\top) = (d\mathbf{A})^\top$ 以及按元素法则 $d\varphi(\mathbf{X}) = \varphi'(\mathbf{X})\odot d\mathbf{X}$。

<!--en:4a59db87-->
- **第 2 步：匹配标准内积**：整理为 $df = \langle \mathbf{M}, d\mathbf{X}\rangle = \operatorname{tr}(\mathbf{M}^\top d\mathbf{X})$，直接读出 $\nabla_{\mathbf{X}} f = \mathbf{M}$。

<!--en:47121926-->
::: {.slide title="用于分离 dX 的迹移动法则"}

<!--en:9b4b7f38-->
[伴随代数]{.kicker}

<!--en:4aef26e1-->
- **循环迹恒等式（$\operatorname{tr}(\mathbf{U}\mathbf{V}) = \operatorname{tr}(\mathbf{V}\mathbf{U})$）**：
  - 左乘因子：$\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$。
  - 右乘因子：$\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$。
  - Hadamard 掩码：$\langle \mathbf{A}, \mathbf{B} \odot \mathbf{C}\rangle = \langle \mathbf{A} \odot \mathbf{B}, \mathbf{C}\rangle$。

<!--en:f450828a-->
::: {.slide title="推导线性型、二次型与最小二乘梯度"}

<!--en:e0bca90d-->
[推导示例]{.kicker}

<!--en:8808a9f1-->
- **1. 线性型 $\mathbf{a}^\top\mathbf{x}$**：$df = \langle \mathbf{a}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{a}^\top\mathbf{x}) = \mathbf{a}$。

<!--en:a20088bb-->
- **2. 二次型 $\mathbf{x}^\top\mathbf{A}\mathbf{x}$**：$df = \langle (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{x}^\top\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$（仅当 $\mathbf{A} = \mathbf{A}^\top$ 时 $= 2\mathbf{A}\mathbf{x}$）。

<!--en:7c4f3b2d-->
- **3. 最小二乘 $\|\mathbf{W}\mathbf{x} - \mathbf{y}\|_2^2$**：$d\ell = \langle 2\mathbf{r}\mathbf{x}^\top, d\mathbf{W}\rangle \implies \nabla_{\mathbf{W}}\ell = 2(\mathbf{W}\mathbf{x} - \mathbf{y})\mathbf{x}^\top$。

<!--en:15c5760f-->
::: {.slide title="合理性检验：形状、1×1 标量与非对称测试"}

<!--en:2bbfdc94-->
[调试矩阵梯度]{.kicker}

<!--en:58ec089c-->
- **1. 形状检验**：能捕获矩形矩阵（$p \neq q$）上漏写的转置，但会漏掉方阵（$p = q$）。

<!--en:4d887d7a-->
- **2. $1 \times 1$ 标量检验**：能捕获漏掉的因子 $2$ 与符号错误，但看不到任何转置问题。

<!--en:c7c6cd46-->
- **3. 非对称数值测试**：在随机非对称方阵上与自动微分对比，可捕获*每一类*错误。

<!--en:4c25d777-->
::: {.slide title="层的通用反向传播规则（VJP）"}

<!--en:03a307b1-->
[层伴随量]{.kicker}

<!--en:9e452ada-->
- **无需 $10^{12}$ 元素的张量雅可比矩阵**：层 $\mathbf{Y} = \mathbf{F}(\mathbf{X})$ 直接将上游伴随量 $\bar{\mathbf{Y}} = \nabla_{\mathbf{Y}}\ell$ 映射为 $\bar{\mathbf{X}} = \nabla_{\mathbf{X}}\ell$。

<!--en:7e16b360-->
- **伴随对偶恒等式**：$\bar{\mathbf{X}}$ 是对所有 $d\mathbf{X}$ 满足 $\langle \bar{\mathbf{X}}, d\mathbf{X}\rangle = \langle \bar{\mathbf{Y}}, d\mathbf{Y}\rangle$ 的唯一矩阵。

<!--en:a3d8b867-->
- **向量 VJP**：当 $d\mathbf{y} = \mathbf{J}\,d\mathbf{x}$ 时，$\bar{\mathbf{x}} = \mathbf{J}^\top\bar{\mathbf{y}}$。

<!--en:61c352a7-->
::: {.slide title="批量矩阵乘法的反向传播规则"}

<!--en:7d71c639-->
[核心 MLP 原语]{.kicker}

<!--en:4748213d-->
- **批量矩阵乘法（$\mathbf{Y} = \mathbf{X}\mathbf{W}$）**：$\langle \bar{\mathbf{Y}}, (d\mathbf{X})\mathbf{W} + \mathbf{X}(d\mathbf{W})\rangle$ 立即给出 $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$ 与 $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$。

<!--en:0cd524c4-->
- **按元素激活与偏置规则**：$\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X}) \implies \bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$；$\mathbf{Z} = \mathbf{Y} + \mathbf{1}\mathbf{b}^\top \implies \bar{\mathbf{b}} = \bar{\mathbf{Z}}^\top\mathbf{1}$。

<!--en:4ed495b8-->
::: {.slide title="在代码中捕获方阵转置错误"}

<!--en:1b718c47-->
[数值验证]{.kicker}

<!--en:53ac6452-->
我们可以通过在随机**非对称方阵**（$3 \times 3$）上对标量探针 $s = \langle \bar{\mathbf{Y}}, \mathbf{X}\mathbf{W}\rangle$ 求导，并将结果与同形的似是而非转置错误并排比较，来直接检验矩阵乘积的反向规则：

<!--en:16ad2ee2-->
每条推导出的规则均打印 `True`，而每个看似合理的错误猜测（`2 A x`、`Ybar W` 与 `(X^T Ybar)^T`）均打印 `False`。务必在非对称矩阵上测试自定义反向规则。

<!--en:9df08b40-->
::: {.slide title="手算追踪 2-2-1 网络的全部权重梯度"}

<!--en:94e42837-->
[完整层扫描]{.kicker}

<!--en:fab30781-->
在 $\mathbf{x} = (1, 1)^\top$（其中 $\mathbf{a} = (3, -2)^\top$、掩码 $\mathbf{m} = (1, 0)^\top$、$\mathbf{h} = (3, 0)^\top$）处，从 $\bar{g} = 1$ 出发反向应用三条局部 VJP 规则，即可得到 2-2-1 网络的每个参数梯度：

<!--en:e6d335c1-->
1. **输出层 $g = \mathbf{w}_2^\top\mathbf{h}$**：$\bar{\mathbf{h}} = \bar{g}\mathbf{w}_2 = (2, -1)^\top$ 且 $\bar{\mathbf{w}}_2 = \bar{g}\mathbf{h} = (3, 0)^\top$。

<!--en:aee07695-->
2. **$\mathrm{ReLU}$ 与偏置 $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$，$\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$**：$\bar{\mathbf{a}} = \mathbf{m} \odot \bar{\mathbf{h}} = (2, 0)^\top$ 且 $\bar{\mathbf{b}} = \bar{\mathbf{a}} = (2, 0)^\top$。

<!--en:4bc45c8f-->
3. **第一线性层**：$\bar{\mathbf{W}}_1 = \bar{\mathbf{a}}\mathbf{x}^\top$ $= \begin{pmatrix} 2 & 2 \\ 0 & 0 \end{pmatrix}$ 且 $\bar{\mathbf{x}} = \mathbf{W}_1^\top\bar{\mathbf{a}} = (2, 4)^\top$。

<!--en:dfa56fb2-->
::: {.slide title="Softmax 雅可比矩阵与对数求和指数的凸性"}

<!--en:c389af16-->
[分类器导数]{.kicker}

<!--en:235473c4-->
- **Softmax 雅可比矩阵**：对 $p_i = e^{z_i}/\sum_k e^{z_k}$ 求导得 $\mathbf{J}_{\operatorname{softmax}}(\mathbf{z}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$，由平移不变性有零空间向量 $\mathbf{1}$。

<!--en:d23277f6-->
- **对数求和指数凸性的统计证明**：由于 $\mathbf{p} = \nabla\operatorname{LSE}(\mathbf{z})$，处处有 $\mathbf{v}^\top\mathbf{H}_{\operatorname{LSE}}\mathbf{v} = \operatorname{Var}_{I \sim \mathbf{p}}(v_I) \ge 0$。

<!--en:a74927d0-->
::: {.slide title="Softmax + 交叉熵化简为 p − y"}

<!--en:09e7377e-->
[Logit 梯度]{.kicker}

<!--en:4d9220bf-->
- **$1/p_i$ 的优雅消去**：将 $\frac{\partial\ell}{\partial p_i} = -\frac{y_i}{p_i}$ 乘入 $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ 恰好消去分母中的 $p_i$。

<!--en:6eaf1fbd-->
- **Logit 梯度公式**：$\nabla_{\mathbf{z}}\ell = \bigl(\sum_{i=1}^C y_i\bigr)\mathbf{p} - \mathbf{y}$，只要 $\sum_{i=1}^C y_i = 1$ 即化简为 $\mathbf{p} - \mathbf{y}$。

<!--en:80eb705c-->
::: {.slide title="验证 Softmax 谱与双热目标陷阱"}

<!--en:f989df99-->
[代码验证]{.kicker}

<!--en:513c7091-->
在 logit $\mathbf{z} = (1, -0.5, 2)^\top$ 处，softmax 雅可比矩阵有一个零特征值（沿 $\mathbf{1}$）和两个正特征值；而未归一化的双热目标 $\mathbf{y} = (1, 1, 0)^\top$（$\sum_i y_i = 2$）的梯度为 $2\mathbf{p} - \mathbf{y}$ 而非 $\mathbf{p} - \mathbf{y}$：

<!--en:43215298-->
::: {.slide title="概念检验：矩阵微积分"}

<!--en:b6d9a92f-->
[检验理解]{.kicker}

<!--en:712482ed-->
运用微分法、迹移动法则与雅可比链式法则回答以下三个问题：

<!--en:dbe7b769-->
1. **矩阵分解梯度**：对于残差 $\mathbf{R} = \mathbf{U}\mathbf{V} - \mathbf{X} \in \mathbb{R}^{m \times n}$、$\mathbf{U} \in \mathbb{R}^{m \times r}$ 与 $\mathbf{V} \in \mathbb{R}^{r \times n}$ 的损失 $\ell(\mathbf{U}, \mathbf{V}) = \tfrac{1}{2}\|\mathbf{U}\mathbf{V} - \mathbf{X}\|_F^2$，利用 $d\ell = \langle \mathbf{R}, (d\mathbf{U})\mathbf{V} + \mathbf{U}(d\mathbf{V})\rangle$ 求 $\nabla_{\mathbf{U}}\ell$ 与 $\nabla_{\mathbf{V}}\ell$。

<!--en:1e08faa9-->
2. **Softmax VJP 复杂度**：在涵盖 $C$ 个类别/词元的自注意力中，构造 $\mathbf{J}_{\operatorname{softmax}} \in \mathbb{R}^{C \times C}$ 再乘以 $\mathbf{u}$ 需要 $O(C^2)$ 次运算。在不构造 $\mathbf{J}$ 的情况下，计算 $\mathbf{J}_{\operatorname{softmax}}^\top\mathbf{u} = (\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ 最快能有多快？

<!--en:043b5c49-->
3. **失活 ReLU 参数**：在我们位于 $\mathbf{x} = (1, 1)^\top$ 的 2-2-1 $\mathrm{ReLU}$ 网络中，隐藏单元 2 的预激活值为 $a_2 = -2 < 0$。单元 2 的哪些参数在该样本上收到了非零梯度？

<!--en:557b98b6-->
**解答**：

<!--en:bef67de6-->
1. 应用迹移动法则得 $d\ell = \langle \mathbf{R}\mathbf{V}^\top, d\mathbf{U}\rangle + \langle \mathbf{U}^\top\mathbf{R}, d\mathbf{V}\rangle$，因此 $\nabla_{\mathbf{U}}\ell = \mathbf{R}\mathbf{V}^\top \in \mathbb{R}^{m \times r}$ 且 $\nabla_{\mathbf{V}}\ell = \mathbf{U}^\top\mathbf{R} \in \mathbb{R}^{r \times n}$（两者均与各自变量形状一致）。

<!--en:16ff99d8-->
2. 改写为 $(\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ $= \mathbf{p} \odot \bigl(\mathbf{u} - (\mathbf{p}^\top\mathbf{u})\mathbf{1}\bigr)$ 只需一次点积 $\mathbf{p}^\top\mathbf{u}$、一次广播减法和一次按元素乘法：**$O(C)$ 时间与内存**，而非 $O(C^2)$。

<!--en:208a945b-->
3. **没有任何参数**：$\bar{\mathbf{W}}_1$ 的第 2 行为 $(0, 0)$，$\bar{b}_2 = 0$（因为 $m_2 = 0$），且 $\bar{w}_{2,2} = h_2 = 0$。若一个 $\mathrm{ReLU}$ 单元在整个训练集上均为负，梯度下降将永远不会更新其权重（“死 $\mathrm{ReLU}$”）。

<!--en:1f9deb9b-->
::: {.slide title="小结：矩阵微积分与层反向规则"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:58d4cc85-->
| 运算 / 概念 | 前向公式 | 雅可比矩阵 / 反向 VJP 规则 |

<!--en:0ba85676-->
| **向量映射线性化** | $\mathbf{y} = \mathbf{f}(\mathbf{x}) : \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{f}(\mathbf{x}+\boldsymbol{\delta}) \approx \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}\boldsymbol{\delta}$，$[\mathbf{J}_{\mathbf{f}}]_{ij} = \frac{\partial f_i}{\partial x_j}$ |

<!--en:f36a3421-->
| **链式法则与 VJP 顺序** | $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$ | $\mathbf{u}^\top\mathbf{J} = ((\mathbf{u}^\top\mathbf{J}_K)\cdots)\mathbf{J}_1$（$O(Kh^2)$，而从右向左为 $O(Kh^3)$） |

<!--en:9008e8e7-->
| **微分与移动法则** | $df = \langle \nabla_{\mathbf{X}}f, d\mathbf{X}\rangle = \operatorname{tr}((\nabla_{\mathbf{X}}f)^\top d\mathbf{X})$ | $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$ $= \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$ |

<!--en:3c8a69e8-->
| **二次型** | $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$ | $\nabla_{\mathbf{x}} f = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$（当且仅当 $\mathbf{A} = \mathbf{A}^\top$ 时 $= 2\mathbf{A}\mathbf{x}$） |

<!--en:3b908d6a-->
| **批量线性层** | $\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{1}\mathbf{b}^\top$ | $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$，$\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$，$\bar{\mathbf{b}} = \bar{\mathbf{Y}}^\top\mathbf{1}$ |

<!--en:a29b74ac-->
| **按元素激活** | $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X})$ | $\bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$（$O(n)$ 运算的对角掩码） |

<!--en:f93de165-->
| **Softmax 与交叉熵** | $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$，$\ell = -\mathbf{y}^\top\log\mathbf{p}$ | $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$；$\nabla_{\mathbf{z}}\ell = \mathbf{p} - \mathbf{y}$（当 $\sum_i y_i = 1$） |
