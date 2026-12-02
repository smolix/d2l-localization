<!--en:321a9f76-->
# 自动微分

<!--en:c6fa9d57-->
在 :numref:`sec_calculus` 中，手工推导两参数直线模型的梯度 $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r}) = (2, 4)$ 轻而易举；但若面对几十层网络和数十亿个参数，手工推导就无能为力了。现代深度学习框架通过*自动微分*（*autograd*）实现这一过程的自动化：在程序计算标量损失的同时，框架将基本运算追踪记录成一张*计算图*，再反向遍历该图（*反向传播*）机械地套用链式法则。令人惊叹的是，无论模型有两个参数还是十亿个参数，单次反向扫描就能以仅相当于前向传播开销常数倍的代价，算出关于*所有*参数的精确梯度。

<!--en:cf8ffdd8-->
## 计算梯度

<!--en:9a7f0043-->
### 前向传播

<!--en:e1a73137-->
我们首先用框架张量搭出 :numref:`sec_calculus` 中在 $\mathbf{w} = (1, 0)$ 处的直线模型 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$，只编写前向传播代码：

<!--en:24a843c5-->
由于记录运算和保存中间激活值会占用内存，框架只追踪依赖于显式标记为需要梯度的参数的运算。

<!--en:85210098-->
调用 `w.attach_grad()` 将 `w` 标记为追踪梯度，并为其分配梯度缓冲区 `w.grad`（初始化为零）：

<!--en:4291d98a-->
调用 `w.requires_grad_(True)` 原地标记 `w`，使 PyTorch 追踪涉及 `w` 的运算并将所得梯度存入 `w.grad`：

<!--en:c7aea1f1-->
将 `w` 包装在 `tf.Variable` 中会将其标记为可训练参数，梯度带会自动监视它：

<!--en:117f3d1f-->
现在我们在 `with autograd.record():` 代码块内计算 `L = loss(w)`，使 MXNet 记录从 `w` 到 `L` 的所有运算：

<!--en:5a5f91b6-->
现在我们计算 `L = loss(w)`，PyTorch 会自动记录将 `w` 连接到 `L` 的运算序列：

<!--en:9c74c5e4-->
现在我们在 `with tf.GradientTape() as t:` 代码块内计算 `L = loss(w)`，使 TensorFlow 在梯度带 `t` 上记录从 `w` 到 `L` 的所有运算：

<!--en:26ef09db-->
JAX 采用纯函数式设计：数组不携带可变梯度缓冲区，因此直接调用 `loss(w)` 只执行普通数组运算并返回 `1.0`。相反，下文对 `loss` 求导时，`jax.grad(loss)` 会对其进行追踪：

<!--en:5bee0d8c-->
注意 `L` 上的 `grad_fn=<SumBackward0>`，它记录了计算图中的最后一步运算。

<!--en:1dbba45a-->
记录下来的轨迹构成了 :numref:`fig_autograd_graph` 所示的*计算图*，将损失拆解为四项基本运算：$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$、$\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$、$\mathbf{s} = \mathbf{r} \odot \mathbf{r}$ 以及 $L = \sum_i s_i$。

<!--en:77e38cac-->
![$L = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 在 $\mathbf{w} = (1, 0)$ 处的计算图，为 $\mathbf{w}$ 及由它算出的每个中间值各画一个节点；常数 $\mathbf{X}$ 和 $\mathbf{y}$ 未画出，$\mathbf{r} \odot \mathbf{r}$ 表示按元素平方。每个节点显示其取值（黑色）与 $L$ 对它的梯度（红色）。前向传播（蓝色）从左向右运行；反向传播（红色）从 $L$ 处的 $1$ 出发，自右向左依次应用各运算的局部法则。](../img/autograd-comp-graph.svg)

<!--en:e2e02f72-->
### 反向传播

<!--en:cab06b1c-->
触发反向传播会从输出端的 $\partial L/\partial L = 1$ 出发，经由每个节点的局部求导法则将灵敏度反向传播回 $\mathbf{w}$：

<!--en:687852ac-->
从而复现 $(2, 4)$：

<!--en:1da3ec35-->
`L.backward()` 执行反向传播，并将梯度存入 `w.grad`。

<!--en:d81950c1-->
`t.gradient(L, w)` 根据梯度带 `t` 计算 `L` 关于 `w` 的梯度。

<!--en:2e8dce24-->
`jax.grad(loss)(w)` 在 `w` 处计算梯度函数的值。

<!--en:dfdf2445-->
由于局部反向传播法则需要用到前向传播的中间激活值（如 $\mathbf{r}$ 和 $\mathbf{X}$），训练消耗的内存远大于推理（:numref:`fig_autograd_memory`）。

<!--en:67689383-->
![穿过四个网络层（输出为 $\mathbf{h}_1, \ldots, \mathbf{h}_4$）前向传播时的内存占用。（a）追踪梯度时，每一层输出都必须保留，因为反向传播（红色）需要用到它们。（b）不追踪梯度时（如推理阶段），某层输出一旦被下一层使用完毕即可立即释放。](../img/autograd-activation-memory.svg)

<!--en:5bafdc1d-->
### 重复反向传播

<!--en:2fe9e585-->
如果在同一参数向量 $\mathbf{w}$ 处第二次计算梯度，会发生什么？

<!--en:3a89e956-->
由于 `jax.grad(loss)(w)` 是纯函数，每次调用都返回新数组且不在 `w` 上保存状态，重复调用始终返回 `(2, 4)` 而无任何副作用；若要在多个微批量间累积梯度，只需显式将返回的数组相加即可。

<!--en:93959838-->
MXNet 默认在每次新的反向传播时覆写 `w.grad`，因此再次返回 `(2, 4)`。

<!--en:8515fec6-->
在 PyTorch 中，`w.grad` 变成了 `(4, 8)`，因为 PyTorch 默认将每次新算出的梯度*累加*进 `w.grad`——这在跨微批量或多个损失项求和时十分方便。在标准训练循环中，进入下一步前务必调用 `w.grad.zero_()` 清零缓冲区。

<!--en:1a4fd689-->
`t.gradient(L, w)` 返回全新张量且不在 `w` 上保存状态，因此再次得到 `(2, 4)`；若要跨微批量累积梯度，只需显式将返回的张量相加。

<!--en:ea810815-->
### 向量值函数

<!--en:685fbefd-->
当一个运算从 $n$ 个输入 $\mathbf{x} \in \mathbb{R}^n$ 生成包含 $m$ 个输出的向量 $\mathbf{u} \in \mathbb{R}^m$（对应 $m \times n$ 雅可比矩阵 $\mathbf{J}$）时，以权重向量 $\mathbf{v} \in \mathbb{R}^m$ 为起点启动反向传播，可在不物化 $\mathbf{J}$ 的情况下直接算出转置的*向量雅可比积* $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{x}}(\mathbf{v}^\top \mathbf{u})$。对逐样本平方误差 $(r_1^2, r_2^2, r_3^2)$ 传入 $\mathbf{v} = \mathbf{1}$ 等价于对它们的和求导：

<!--en:012c6d66-->
`losses.backward(v)` 接收 $\mathbf{v}$（省略时默认为 $\mathbf{1}$）。

<!--en:6202f257-->
对非标量张量调用 `backward()` 时，必须通过 `gradient=torch.ones(3)` 显式传入 $\mathbf{v}$（等价于 `losses.sum().backward()`）。

<!--en:c8b5621d-->
`t.gradient` 通过 `output_gradients` 接收 $\mathbf{v}$（省略时默认为 $\mathbf{1}$）。

<!--en:56f63dc5-->
`jax.vjp(losses, w)` 返回前向值以及一个将 $\mathbf{v}$ 映射到 $(\mathbf{J}^\top\mathbf{v},)$ 的函数。

<!--en:f5d36c16-->
## 控制计算图

<!--en:5054076c-->
### 分离计算

<!--en:a12480a2-->
*分离*一个张量会创建一个数值相同、但与计算图中祖先节点断开连接的视图或拷贝，从而让反向传播将其视作常数。考虑在 $\mathbf{x} = (0, 1, 2, 3)$ 上计算 $u = x^2$ 与 $z = u x$（:numref:`fig_autograd_detach`）：当 $u$ 保持连接时，梯度沿两条路径流回，得到 $\partial z/\partial x = 3x^2$；当 $u$ 被分离为 $c$ 时，对 $z = c x$ 求导会把 $c$ 视作常数，得到 $\partial z/\partial x = c = x^2$（每当网络计算自身的自举目标时，例如深度 Q 学习 :numref:`sec_dqn`，这一操作不可或缺）。

<!--en:1fe60a00-->
![$z = ux$（其中 $u = x^2$）在（a）保持连接与（b）分离时的计算图。蓝色箭头为前向传播运算；红色箭头表示反向传播，并标出了所乘的局部导数。分离 $u$ 会创建一个值相同、但与 $x$ 无连接的常数 $c$。](../img/autograd-detach.svg)

<!--en:d370327f-->
`u.detach()` 返回一个共享 `u` 的数值、但剥离了计算历史的张量。

<!--en:eded9e78-->
`tf.stop_gradient(u)` 前向传递 `u` 的值，同时阻断反向梯度。

<!--en:6537b7d4-->
`jax.lax.stop_gradient(u)` 在被微分的函数内部阻断梯度。

<!--en:7d9d00fd-->
相反，如果不分离 `u` 而直接计算 `z = u * x`，反向传播会同时穿过 $z = x^3$ 的两个因子，返回 $\partial z / \partial x = 3x^2 = (0, 3, 12, 27)$：

<!--en:0b77f7b8-->
### 禁用梯度追踪

<!--en:44c4d108-->
在验证、推理或执行参数更新 $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$ 时，我们禁用梯度追踪，以避免将这些操作记录进损失计算图：

<!--en:c6ef6e53-->
位于 `autograd.record()` 之外的代码不会被记录；`w[:] = ...` 在保留 `w.grad` 的同时原地更新 `w`。

<!--en:3e99d3fa-->
`with torch.no_grad():` 禁用梯度追踪（原地修改 `requires_grad=True` 的叶张量时必须使用）。

<!--en:8f5847ed-->
位于 `tf.GradientTape` 之外的代码不会被记录；`w.assign_sub(...)` 原地更新 `w`。

<!--en:fd254edc-->
在 `jax.grad` 之外，数组运算不会被追踪。

<!--en:9fa8f97b-->
与 :numref:`sec_calculus` 中一致，取 $\eta = 0.1$ 更新一步后，$\mathbf{w}$ 从 $(1, 0)$ 移至 $(0.8, -0.4)$，损失从 $1$ 降至 $0.4$。

<!--en:cde7bea8-->
## 对程序求导

<!--en:08cc83c2-->
### 控制流

<!--en:6a4c84b4-->
由于自动微分记录的是在给定输入上*实际执行*的基本运算序列，它可以直接对包含数据相关 `while` 循环与 `if`/`else` 分支的 Python 函数求导：

<!--en:874ee0de-->
对于任意非零标量 $a$（在 $a = 0$ 处 `while` 循环将永不终止），`f(a)` 执行一连串固定的乘 $2$ 运算（以及可能乘以 $100$），因此 `f(a) = k * a` 是分段线性函数，局部斜率为 $k = f(a)/a$（:numref:`fig_autograd_dynamic`）。具体而言，$a = 0.3$ 翻倍 $12$ 次达到 $0.3 \times 2^{12} = 1228.8 \ge 1000$ 并走正数分支（$k = 2^{12} = 4096$），而 $a = -0.75$ 翻倍 $11$ 次达到 $-1536$ 并走 `else` 分支（$k = 100 \times 2^{11} = 204{,}800$）。自动微分精确还原了这两个斜率：

<!--en:a609f90f-->
![`f` 为两个不同输入记录的计算图。对 $a = 0.3$，`f` 将 $a$ 翻倍 $12$ 次并执行第一个分支；对 $a = -0.75$，将 $a$ 翻倍 $11$ 次并执行第二个分支。两张图关于 $a$ 都是线性的，各自对应不同的斜率。](../img/autograd-dynamic.svg)

<!--en:d983e5f5-->
需要牢记，自动微分求导的对象是*已执行的轨迹*，而非抽象的数学函数：在循环次数发生跳变的阈值点，$f(a)$ 是不连续的，但自动微分仍会返回实际运行的那个分支的斜率。

<!--en:8dcc7309-->
## 前向模式与反向模式

<!--en:ec4a3859-->
对于具有 $m \times n$ 雅可比矩阵 $\mathbf{J}$ 的映射 $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^m$，链式法则可以沿任意方向遍历（:numref:`fig_autograd_fwd_rev`；见 :citet:`Wengert.1964,Linnainmaa.1970` 与 :numref:`sec_mdl-matrix-calculus-autodiff`）：

<!--en:2a33f32d-->
* **反向模式（向量雅可比积，VJP）**：在输出端以 $\mathbf{v} \in \mathbb{R}^m$ 为起点执行反向扫描，计算 $\mathbf{J}^\top \mathbf{v}$；以 $j^\textrm{th}$ 个标准基向量 $\mathbf{v} = \mathbf{e}_j$ 为起点即可提取 $\mathbf{J}$ 的第 $j$ 行（求完整雅可比矩阵需 $m$ 次扫描）。

<!--en:66ded8ad-->
* **前向模式（雅可比向量积，JVP）**：在输入端以切向量 $\mathbf{d} \in \mathbb{R}^n$ 为起点执行前向扫描，将导数与前向值同步向前传播以计算 $\mathbf{J}\mathbf{d}$；以 $\mathbf{d} = \mathbf{e}_i$ 为起点即可提取 $\mathbf{J}$ 的第 $i$ 列（求完整雅可比矩阵需 $n$ 次扫描，内存开销恒为 $2\times$）。

<!--en:ffb242db-->
![填充具有 $n$ 个输入和 $m$ 个输出的函数的 $m \times n$ 雅可比矩阵 $\mathbf{J}$ 的两种方式：（a）前向模式，共需 $n$ 次扫描；（b）反向模式，共需 $m$ 次扫描。](../img/autograd-fwd-vs-rev.svg)

<!--en:0a96d980-->
MXNet 仅实现了反向模式自动微分。

<!--en:2511c0e9-->
PyTorch 提供 `torch.func.vjp`、`torch.func.jvp`、`torch.func.jacrev` 与 `torch.func.jacfwd`。

<!--en:34a5499e-->
TensorFlow 提供 `GradientTape.jacobian`（反向模式）与 `tf.autodiff.ForwardAccumulator`（前向模式）。

<!--en:911ee726-->
JAX 提供 `jax.vjp`、`jax.jvp`、`jax.jacrev` 与 `jax.jacfwd`。

<!--en:1621c5cb-->
标量损失函数有 $m = 1$ 个输出和 $n$ 个参数，因此其雅可比矩阵是单行向量 $\nabla_{\mathbf{w}} L^\top$。反向模式（*反向传播*）只需*一次扫描*即可算出梯度的全部 $n$ 个分量，而前向模式则需要 $n$ 次扫描——这正是反向模式在深度网络训练中占据统治地位的原因。

<!--en:30ac03ff-->
## 小结

<!--en:5af680dd-->
自动微分将前向传播的基本运算追踪记录成计算图，并反向套用局部求导法则计算精确梯度，无需手写导数代码即可在直线模型上复现 $\nabla_{\mathbf{w}} L = (2, 4)$。分离中间值会切断其计算历史，使反向传播将其视作常数；禁用梯度追踪则将参数更新与推理求值排除在计算图之外，避免缓存前向激活值。由于计算图记录的是给定输入上实际执行的运算，自动微分能够无缝穿透 Python 循环与条件分支求导。最后，单次前向模式扫描计算雅可比向量积 $\mathbf{J}\mathbf{d}$（每个基种子对应一列），单次反向模式扫描计算向量雅可比积 $\mathbf{J}^\top\mathbf{v}$（每个基种子对应一行），因此对于标量损失（$m = 1$），一次反向扫描即可求得全部 $n$ 个参数的梯度。

<!--en:2294243a-->
## 练习

<!--en:46543801-->
1. [code] **分离中间变量**。令 `u = x * x` 且 `c = u.detach()`，考虑 `z = c * c`、`z = u * c` 与 `z = u * u`。对每个 `z`，在 `autograd.record()` 作用域内重新计算 `u`、`c` 与 `z` 并调用 `z.backward()`。在运行代码之前，先预测每次调用的结果（包括所得的 `x.grad`）。检验你的预测，并解释 `z = u * c` 与 `z = u * u` 梯度之间的比例关系。

<!--en:5ee70aef-->
2. [code] **手动参数更新**。将本节中的梯度更新步改写为 `w = w - 0.1 * w.grad` 而非 `w[:] = w - 0.1 * w.grad`，并检查 `w.grad`。解释重新绑定对 `attach_grad` 所分配缓冲区造成的影响，预测第二次带记录的前向传播及 `backward` 会发生什么，然后运行代码验证。

<!--en:ba97f06b-->
1. [code] **分离中间变量**。令 `u = x * x` 且 `c = u.detach()`，考虑 `z = c * c`、`z = u * c` 与 `z = u * u`。对每个 `z`，重新计算 `u` 和 `c`，重置 `x.grad`，并对 `z` 各元素之和调用 `backward`。在运行代码之前，先预测每次调用的结果（包括所得的 `x.grad`）。检验你的预测，并解释 `z = u * c` 与 `z = u * u` 梯度之间的比例关系。

<!--en:70f8818c-->
2. [code] **手动参数更新**。在 `torch.no_grad()` 之外将本节的梯度更新步写为 `w = w - 0.1 * w.grad`，并检查 `w.requires_grad`、`w.grad_fn`、`w.is_leaf` 与 `w.grad`。解释这次更新对计算图造成了什么影响，预测第二次前向和反向传播后 `w.grad` 中会留下什么，然后运行代码验证。

<!--en:145bfcd7-->
1. [code] **分离中间变量**。在持久化 `tf.GradientTape` `t` 内令 `u = x * x` 且 `c = tf.stop_gradient(u)`。在运行代码之前，先预测在 `t` 内分别计算 `z = c * c`、`z = u * c` 与 `z = u * u` 时的 `t.gradient(z, x)`。检验你的预测，并解释 `z = u * c` 与 `z = u * u` 结果之间的比例关系。

<!--en:93468bd7-->
2. [code] **手动参数更新**。将本节的梯度更新步改写为 `w = w - 0.1 * g`（其中 `g` 是梯度带返回的梯度）而非使用 `assign_sub`，并检查 `type(w)`。预测在新梯度带下执行第二次前向传播时 `gradient` 会返回什么，运行代码验证，并解释为何训练循环要使用 `assign_sub` 更新变量。

<!--en:d8691d1d-->
1. [code] **分离中间变量**。编写三个以 `x` 为参数的函数，它们均计算 `u = x * x` 与 `c = jax.lax.stop_gradient(u)`，并分别返回 `c * c`、`u * c` 与 `u * u`。在运行代码之前，先预测每个结果元素之和关于 `x` 的梯度。用 `jax.grad` 检验你的预测，并解释 `u * c` 与 `u * u` 结果之间的比例关系。

<!--en:8f79c6d8-->
2. [code] **手动参数更新**。令 `w = jnp.arange(4.0)` 且 `g = lambda x: (w * x).sum()`（从外层作用域读取 `w`）。预测 `jax.grad(g)(x)` 的结果，运行代码验证，并指出 `jax.grad` 是关于哪个数组求导的。接着重写 `g`，使 `jax.grad` 返回 `(w * x).sum()` 关于 `w` 的梯度，用它以 0.1 的学习率更新一次 `w`，并解释这对 JAX 训练循环必须如何向损失函数传入参数意味着什么。

<!--en:48f06460-->
3. [code] **从标量输入到向量输入**。将 :numref:`subsec_autograd_control_flow` 中定义的函数 `f` 的标量输入 `a` 替换为长度为 5 的随机向量，并对 `fa = f(a)` 各元素之和关于 `a` 求导。
    1. 用 `a` 表示 `f(a)`，并给出 `f` 在 `a` 处的雅可比矩阵以及 `fa` 元素之和的梯度。
    1. 用自动微分计算该梯度，检查它是否仍然按元素等于 `fa / a`。
    1. 描述使 `f` 发生跳变的输入 `a` 的集合。该集合中的哪一部分在标量输入情形下没有对应物？

<!--en:8a45abd7-->
1. [code] **程序与函数之别**。自动微分对程序执行的运算求导，而非对程序所计算的数学函数求导。
    1. 函数 $|x|$ 与 $\sqrt{x^2}$ 数学上相等。使用框架的绝对值和平方根函数，通过自动微分分别计算两者在 $x = 0$ 处的导数。从所涉及运算的局部导数出发解释两个结果。两个函数在 $0$ 处都不可导；这两个结果中哪一个在训练中危害更大，为什么？
    1. 编写一个对所有输入 $x$ 都返回 $x^2$、但其在 $x = 0$ 处的自动微分导数为 $1$ 而非 $0$ 的程序。解释为何自动微分无法察觉这一差异。

<!--en:7827b2eb-->
1. **二阶导数的开销**。● :numref:`subsec_autograd_fwd_rev` 中的计数论证将含 $n$ 个参数的标量损失的梯度开销定为一次反向扫描。用同样的论证，以函数求值次数为单位，估算完整海森矩阵（$n \times n$ 二阶导数矩阵）的开销以及单次海森–向量积的开销，并解释两者开销差异的原因。

<!--en:a0062c88-->
[讨论](https://d2l.discourse.group/t/34)

<!--en:c6310535-->
[讨论](https://d2l.discourse.group/t/35)

<!--en:aace7e50-->
[讨论](https://d2l.discourse.group/t/200)

<!--en:e6d9297e-->
[讨论](https://d2l.discourse.group/t/17970)

<!--en:882c7fed-->
自动微分：计算图、反向模式自动微分与动态程序<br>**前向与反向模式 · 计算图 · VJP · 分离与内存控制 · 动态控制流**

<!--en:e9d67459-->
::: {.slide title="对代码求导的三种方法：为何深度学习需要自动微分"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:402fd5d8-->
- **符号代数**：表达式呈指数膨胀，且无法处理 Python 循环与分支。

<!--en:33486ca2-->
- **数值有限差分**：消耗 $O(n)$ 次前向求值（每步 $10^9$ 次），且减法相消令 `float32` 损失一半精度。

<!--en:4a5e8037-->
- **反向模式自动微分**：沿执行轨迹套用精确局部 VJP 法则，**单次反向扫描**即可算出 $\nabla_{\mathbf{w}} L \in \mathbb{R}^n$。

<!--en:0932e548-->
::: {.slide title="前向模式与反向模式自动微分：n ≫ m 的不对称性"}

<!--en:3141b480-->
[雅可比矩阵与扫描]{.kicker}

<!--en:78720556-->
对于具有 $m \times n$ 雅可比矩阵 $\mathbf{J}$（$J_{ji} = \partial f_j / \partial x_i$）的函数 $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$：

<!--en:b0152040-->
- **前向模式（JVP，$\mathbf{d} \mapsto \mathbf{J}\mathbf{d}$）**：注入输入切向量 $\dot{\mathbf{x}} = \mathbf{e}_i$ 并前向传播，每次扫描算出**$\mathbf{J}$ 的一列**（需 $n$ 次扫描）。

<!--en:5769e42a-->
- **反向模式（VJP，$\mathbf{v} \mapsto \mathbf{J}^\top \mathbf{v}$）**：注入输出伴随向量 $\bar{\mathbf{y}} = \mathbf{e}_j$ 并反向传播，每次扫描算出**$\mathbf{J}$ 的一行**（需 $m$ 次扫描）。

<!--en:2d5d550d-->
- **为何反向传播可扩展**：标量损失满足 $m = 1 \ll n$，因此反向模式只需**一次反向传播**就能算出 $\nabla_{\mathbf{w}} L$ 的全部 $n$ 个分量。

<!--en:99ec0250-->
::: {.slide title="定义前向传播：从数学损失到代码"}

<!--en:43bf2c56-->
[前向轨迹]{.kicker}

<!--en:f01bea4b-->
- 在深度学习框架中，我们**只需编写前向传播**；模型代码中永远无需出现手写导数公式。

<!--en:7363c44c-->
- **贯穿示例（§{sec_calculus}）**：线性模型 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$，设计矩阵 $\mathbf{X} \in \mathbb{R}^{3 \times 2}$，目标 $\mathbf{y} = [1, 1, 0]^\top$，在 $\mathbf{w} = [1, 0]^\top$ 处求值。

<!--en:8b4f3a81-->
- `loss(w)` 中的每个基本算子（矩阵–向量积、减法、按元素平方与求和）都自带其局部反向 VJP 法则。

<!--en:87558343-->
::: {.slide title="开启梯度追踪并记录前向轨迹" except="jax"}

<!--en:f39e2496-->
[计算图构建]{.kicker}

<!--en:41f766b6-->
- **显式开启节省显存**：框架仅为显式标记追踪梯度的参数记录 DAG 节点。

<!--en:ef715e25-->
::: {.slide title="使用 jax.grad 实现函数式微分：纯函数，无可变状态" only="jax"}

<!--en:f39e2496-2-->
[计算图构建]{.kicker}

<!--en:d8b1a04f-->
- **纯函数式变换**：JAX 数组不携带 `.grad` 状态；`jax.grad(loss)` 将 `loss(w)` 变换为返回 $\nabla_{\mathbf{w}} L(\mathbf{w}) = [2, 4]^\top$ 的纯函数。

<!--en:953fe067-->
::: {.slide title="深入计算图：前向值与反向伴随量"}

<!--en:71b62cf0-->
[反向传播如何工作]{.kicker}

<!--en:905933a9-->
- **前向传播（蓝色，左 $\to$ 右）**：在 $\mathbf{w} = (1, 0)$ 处计算并缓存中间激活值：
  - $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} = (1,1,1)$ $\to$ $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y} = (0,0,1)$
  - $\mathbf{s} = \mathbf{r}^{\odot 2} = (0,0,1)$ $\to$ $L = \sum_i s_i = 1$

<!--en:dcc5557b-->
- **反向传播（红色，右 $\to$ 左）**：以 $\bar{L} = 1$ 为起点，逐节点应用局部 VJP 法则：
  - $\bar{L}=1$ $\to$ $\bar{\mathbf{s}}=(1,1,1)$ $\to$ $\bar{\mathbf{r}} = 2\mathbf{r} \odot \bar{\mathbf{s}} = (0,0,2)$
  - $\bar{\hat{\mathbf{y}}} = \bar{\mathbf{r}} = (0,0,2)$ $\to$ $\bar{\mathbf{w}} = \mathbf{X}^\top \bar{\hat{\mathbf{y}}} = (2,4)$

<!--en:93808dc4-->
::: {.slide title="执行反向传播并验证解析梯度"}

<!--en:fe05ce94-->
[反向传播]{.kicker}

<!--en:a5b82d6f-->
- 触发反向传播会按逆拓扑序遍历计算图，精确还原解析梯度 $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r}) = [2, 4]^\top$。

<!--en:e67a5f1a-->
- **在 $\mathbf{w} = [1, 0]^\top$ 处手工验证**：
  - **残差**：$\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y} = [1, 1, 1]^\top - [1, 1, 0]^\top = [0, 0, 1]^\top$。
  - **反向 VJP**：$\mathbf{X}^\top(2\mathbf{r}) = \begin{bmatrix} 1 & 1 & 1 \\ 0 & 1 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \\ 2 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \end{bmatrix}$。

<!--en:71a68ca1-->
::: {.slide title="梯度累积：为何 PyTorch 默认向 .grad 中累加" only="pytorch"}

<!--en:8dbd01f1-->
[有状态缓冲区]{.kicker}

<!--en:7e78258e-->
- **默认累加（`w.grad += g`）**：当完整批量超出显存时，便于跨多个微批量累加梯度。

<!--en:c723cd28-->
- **经典错误**：进入下一步前忘记调用 `w.grad.zero_()`，会把新梯度叠加到旧梯度上（`(2, 4) + (2, 4) = (4, 8)`）。

<!--en:ecb7d932-->
::: {.slide title="第二次反向传播返回全新的梯度" only="tensorflow,mxnet"}

<!--en:7d59fdbd-->
[无状态梯度]{.kicker}

<!--en:7d72253e-->
- **默认不累加**：每次反向传播仅返回当前损失的梯度，因此第二次传播仍得到 $(2, 4)$ 而非 $(4, 8)$。

<!--en:32f3c2d5-->
- **跨微批量累积**需要由你自行将返回的梯度相加。

<!--en:8431ea91-->
::: {.slide title="梯度累积与 JAX 中的纯函数式梯度" only="jax"}

<!--en:7d59fdbd-2-->
[无状态梯度]{.kicker}

<!--en:5375bb6c-->
- **不存储梯度状态**：`jax.grad(loss)(w)` 每次调用都返回全新数组，无需清零缓冲区，也不会有陈旧梯度污染下一步。

<!--en:ea5671d2-->
::: {.slide title="非标量输出的反向传播：向量雅可比积（VJP）"}

<!--en:a9ce307a-->
[向量输出]{.kicker}

<!--en:705dd6ac-->
- 对 $\mathbf{u}(\mathbf{w}) \in \mathbb{R}^m$ 求导从不构造 $m \times n$ 雅可比矩阵；以 $\mathbf{v} \in \mathbb{R}^m$ 为起点的反向传播直接计算 $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{w}}(\mathbf{v}^\top \mathbf{u})$（$\mathbf{v} = \mathbf{1}$ 即对逐样本梯度求和）。

<!--en:ca293c24-->
::: {.slide title="使用 detach 与 stop_gradient 分离计算子图"}

<!--en:a5ae4216-->
[计算图手术]{.kicker}

<!--en:bbceca6c-->
- 对于 $u = x^2$ 与 $z = u \cdot x = x^3$：
  - **保持连接（a）**：梯度沿两条路径流回 $\implies \frac{\partial z}{\partial x} = 2x^2 + x^2 = 3x^2$。
  - **分离（b）**：`c = u.detach()`（`stop_gradient(u)`）将 $u$ 冻结为常数 $x^2 \implies \frac{\partial z}{\partial x}\big|_c = c = x^2$。

<!--en:2587f097-->
- **机器学习用例**：DQN 目标网络、BYOL/SimSiam 教师分支以及 GAN 判别器更新。

<!--en:e4577fd5-->
::: {.slide title="代码中的分离：对比保持连接（3x²）与分离（x²）的梯度"}

<!--en:af80e978-->
[分离实践]{.kicker}

<!--en:45e0b126-->
- **使用 `detach()` / `stop_gradient()`（`z = c * x`）**：
  在 $\mathbf{x} = [0, 1, 2, 3]^\top$ 处，$c = \mathbf{x}^2 = [0, 1, 4, 9]^\top$ 充当常数，得到 $\nabla_{\mathbf{x}} \sum_i z_i = \mathbf{x}^2 = [0, 1, 4, 9]^\top$：

<!--en:18959810-->
- **不使用 `detach()`（`z = u * x`）**：
  从 $\mathbf{x}$ 到 $\mathbf{z}$ 的两条路径均传递梯度，得到完整的三次导数 $\nabla_{\mathbf{x}} \sum_i z_i = 3\mathbf{x}^2 = [0, 3, 12, 27]^\top$：

<!--en:ca039c3c-->
::: {.slide title="激活内存与禁用梯度追踪"}

<!--en:7d907b49-->
[内存与推理]{.kicker}

<!--en:eeba108d-->
- **训练缓存 $O(L)$ 激活值**：反向 VJP 需要前向中间结果（$2\mathbf{r}$ 需要 $\mathbf{r}$，$\mathbf{X}^\top$ 需要 $\mathbf{X}$），将每层激活值驻留在 HBM 中直至反向传播完成。

<!--en:506fd4e5-->
- **关闭追踪执行推理**：每层缓冲区用完即释放（$O(1)$ 深度内存），同时避免将 SGD 更新步记录进计算图。

<!--en:978f2682-->
::: {.slide title="动态控制流：穿透 Python 循环与分支求导"}

<!--en:90325ab6-->
[可微程序]{.kicker}

<!--en:47ac8bfd-->
- **按运行定义追踪**：每次前向求值都会记录在该具体输入上*实际运行*的基本张量运算序列。

<!--en:3d6dc927-->
- 考察 `f(a)`：
  1. 在数据相关的 `while` 循环中反复将 `b` 翻倍，直到 $\|\mathbf{b}\|_2 \ge 1000$（共翻倍 $k$ 次）。
  2. 根据 `b.sum() > 0` 分支，返回 `b` 或 `100 * b`。

<!--en:a29efbab-->
- 对任意标量输入 $a \neq 0$，执行轨迹都是一连串乘法 $f(a) = m \cdot 2^k \cdot a$，其中 $m \in \{1, 100\}$。

<!--en:43a07bc3-->
::: {.slide title="每条执行轨迹构建专属计算图并还原精确斜率"}

<!--en:5f712abd-->
[轨迹与函数]{.kicker}

<!--en:745298a1-->
- 由于 $f(a) = k \cdot a$ 沿每条执行路径呈分段线性，其导数等于精确斜率 $k = f(a) / a$：
  - $a = 0.3 > 0$：翻倍 $12$ 次（`if` 分支）$\implies k = 2^{12} = 4096$。
  - $a = -0.75 < 0$：翻倍 $11$ 次（`else` 分支）$\implies k = 100 \cdot 2^{11} = 204{,}800$。

<!--en:65b26457-->
- **注意事项**：自动微分对*已执行的轨迹*求导——在循环次数发生跳变的阈值处，它返回实际执行的分支的斜率。

<!--en:a215e57b-->
::: {.slide title="概念检验：激活内存、分离与累积缺陷" only="pytorch"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:63b829c1-->
预测以下每个场景的行为与梯度结果：

<!--en:fc1ad2fb-->
1. **忘记清零**：你评估了 3 个微批量并对每个调用 `L.backward()`，但从未调用 `w.grad.zero_()`。`w.grad` 中保存了什么？

<!--en:4d0ad23c-->
2. **分离分支**：令 `u = x * x` 且 `c = u.detach()`（或 `stop_gradient(u)`）。分别求（a）`z = u * u`、（b）`z = u * c` 与（c）`z = c * c` 时的 $\nabla_{\mathbf{x}} \sum_i z_i$。

<!--en:173df157-->
3. **前向扫描与反向扫描**：某物理仿真器将 $n = 3$ 个机翼外形参数映射到 $m = 10^6$ 个网格压力值。哪种自动微分模式计算完整 $10^6 \times 3$ 雅可比矩阵更快？需要多少次扫描？

<!--en:557b98b6-->
**答案**：

<!--en:fac9efca-->
1. **全部 3 个微批量梯度之和**（$\sum_{b=1}^3 \nabla_{\mathbf{w}} L_b$）。用于微批量梯度累积时是有意为之；若你在微批量 1 和 2 后已经执行了优化器更新，则是缺陷。

<!--en:1c7a1c21-->
2. （a）`z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**；（b）`z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$**（因一个因子被冻结，仅为 $4\mathbf{x}^3$ 的一半）；（c）`z = c * c` 没有通向 `x` 的活动路径 $\implies$ **$0$**（或无 `grad_fn`）。

<!--en:299ddd4c-->
3. **前向模式（JVP）**仅需 **$n = 3$ 次扫描**（每列一次），而反向模式需要 $m = 10^6$ 次扫描（每行一次）。

<!--en:3f5bca23-->
::: {.slide title="概念检验：激活内存、分离与累积缺陷" except="pytorch"}

<!--en:929b7671-2-->
[检验理解]{.kicker}

<!--en:63b829c1-2-->
预测以下每个场景的行为与梯度结果：

<!--en:8f5912e4-->
1. **微批量**：你连续在 3 个微批量上运行反向传播。最后一个梯度保存了什么？如何累积全部三个？

<!--en:4d0ad23c-2-->
2. **分离分支**：令 `u = x * x` 且 `c = u.detach()`（或 `stop_gradient(u)`）。分别求（a）`z = u * u`、（b）`z = u * c` 与（c）`z = c * c` 时的 $\nabla_{\mathbf{x}} \sum_i z_i$。

<!--en:173df157-2-->
3. **前向扫描与反向扫描**：某物理仿真器将 $n = 3$ 个机翼外形参数映射到 $m = 10^6$ 个网格压力值。哪种自动微分模式计算完整 $10^6 \times 3$ 雅可比矩阵更快？需要多少次扫描？

<!--en:557b98b6-2-->
**答案**：

<!--en:b0a55fb5-->
1. **仅包含第三个微批量的梯度** $\nabla_{\mathbf{w}} L_3$：不会叠加到先前结果上，因此需要由你自行将返回的三个梯度相加。

<!--en:1c7a1c21-2-->
2. （a）`z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**；（b）`z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$**（因一个因子被冻结，仅为 $4\mathbf{x}^3$ 的一半）；（c）`z = c * c` 没有通向 `x` 的活动路径 $\implies$ **$0$**（或无 `grad_fn`）。

<!--en:299ddd4c-2-->
3. **前向模式（JVP）**仅需 **$n = 3$ 次扫描**（每列一次），而反向模式需要 $m = 10^6$ 次扫描（每行一次）。

<!--en:50e899fb-->
::: {.slide title="小结：自动微分原语、内存效应与机器学习用例" only="pytorch"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:1d2b114b-->
| 操作 / 概念 | API | 计算图与内存行为 | 在深度学习中的主要作用 |

<!--en:5116f977-->
| **开启追踪** | `w.requires_grad_(True)` | 在显存中缓存前向激活值供反向 VJP 使用 | 标准神经网络训练（$O(1)$ 反向扫描） |

<!--en:10f45677-->
| **反向扫描（VJP）** | `L.backward()` 或 `u.backward(v)` | 算出 $\mathbf{J}^\top \mathbf{v}$ 后释放激活缓冲区 | 标量损失（$m = 1$）或上游向量 $\mathbf{v}$ 的反向传播 |

<!--en:78a1bfc1-->
| **重置 / 累积** | `w.grad.zero_()`（默认按 `+=` 累加） | 决定新梯度是叠加到旧梯度还是替换旧梯度 | 微批量梯度累积与新一轮优化器步 |

<!--en:9e0f8049-->
| **分离子图** | `u.detach()` | 零拷贝常数视图；切断反向边 | 强化学习目标网络、BYOL/SimSiam 教师分支、GAN 更新步 |

<!--en:666da2dd-->
| **推理 / 禁用梯度** | `with torch.no_grad():` | 跳过建图与激活缓存（显存减少 $3\text{--}10\times$） | 验证循环、生产推理、参数更新 |

<!--en:9c45af02-->
::: {.slide title="小结：自动微分原语、内存效应与机器学习用例" only="tensorflow"}

<!--en:c5a222f8-2-->
[核心要点]{.kicker}

<!--en:1d2b114b-2-->
| 操作 / 概念 | API | 计算图与内存行为 | 在深度学习中的主要作用 |

<!--en:dd331d1c-->
| **开启追踪** | `tf.Variable` + `tf.GradientTape()` | 在显存中缓存前向激活值供反向 VJP 使用 | 标准神经网络训练（$O(1)$ 反向扫描） |

<!--en:99837903-->
| **反向扫描（VJP）** | `t.gradient(L, w)` 或 `t.gradient(u, w, output_gradients=v)` | 算出 $\mathbf{J}^\top \mathbf{v}$ 后释放激活缓冲区 | 标量损失（$m = 1$）或上游向量 $\mathbf{v}$ 的反向传播 |

<!--en:ddaaeaf3-->
| **重置 / 累积** | 无：每次调用返回新张量 | 决定新梯度是叠加到旧梯度还是替换旧梯度 | 微批量梯度累积与新一轮优化器步 |

<!--en:e2ffcd7f-->
| **分离子图** | `tf.stop_gradient(u)` | 零拷贝常数视图；切断反向边 | 强化学习目标网络、BYOL/SimSiam 教师分支、GAN 更新步 |

<!--en:523fca08-->
| **推理 / 禁用梯度** | 位于 `GradientTape` 之外 | 跳过建图与激活缓存（显存减少 $3\text{--}10\times$） | 验证循环、生产推理、参数更新 |

<!--en:fc0d418a-->
::: {.slide title="小结：自动微分原语、内存效应与机器学习用例" only="jax"}

<!--en:c5a222f8-3-->
[核心要点]{.kicker}

<!--en:1d2b114b-3-->
| 操作 / 概念 | API | 计算图与内存行为 | 在深度学习中的主要作用 |

<!--en:ee184a57-->
| **开启追踪** | `jax.grad(f)` | 在显存中缓存前向激活值供反向 VJP 使用 | 标准神经网络训练（$O(1)$ 反向扫描） |

<!--en:295715f7-->
| **反向扫描（VJP）** | `jax.grad(loss)(w)` 或 `jax.vjp(f, w)` | 算出 $\mathbf{J}^\top \mathbf{v}$ 后释放激活缓冲区 | 标量损失（$m = 1$）或上游向量 $\mathbf{v}$ 的反向传播 |

<!--en:06df609b-->
| **重置 / 累积** | 无：每次调用返回新数组 | 决定新梯度是叠加到旧梯度还是替换旧梯度 | 微批量梯度累积与新一轮优化器步 |

<!--en:7ae527b9-->
| **分离子图** | `jax.lax.stop_gradient(u)` | 零拷贝常数视图；切断反向边 | 强化学习目标网络、BYOL/SimSiam 教师分支、GAN 更新步 |

<!--en:cfb2ff22-->
| **推理 / 禁用梯度** | 位于 `jax.grad` 之外 | 跳过建图与激活缓存（显存减少 $3\text{--}10\times$） | 验证循环、生产推理、参数更新 |

<!--en:0768ef12-->
::: {.slide title="小结：自动微分原语、内存效应与机器学习用例" only="mxnet"}

<!--en:c5a222f8-4-->
[核心要点]{.kicker}

<!--en:1d2b114b-4-->
| 操作 / 概念 | API | 计算图与内存行为 | 在深度学习中的主要作用 |

<!--en:4b2fa311-->
| **开启追踪** | `w.attach_grad()` + `autograd.record()` | 在显存中缓存前向激活值供反向 VJP 使用 | 标准神经网络训练（$O(1)$ 反向扫描） |

<!--en:10f45677-2-->
| **反向扫描（VJP）** | `L.backward()` 或 `u.backward(v)` | 算出 $\mathbf{J}^\top \mathbf{v}$ 后释放激活缓冲区 | 标量损失（$m = 1$）或上游向量 $\mathbf{v}$ 的反向传播 |

<!--en:242c8227-->
| **重置 / 累积** | 无：默认覆写 `w.grad` | 决定新梯度是叠加到旧梯度还是替换旧梯度 | 微批量梯度累积与新一轮优化器步 |

<!--en:9e0f8049-2-->
| **分离子图** | `u.detach()` | 零拷贝常数视图；切断反向边 | 强化学习目标网络、BYOL/SimSiam 教师分支、GAN 更新步 |

<!--en:0bff2f9c-->
| **推理 / 禁用梯度** | 位于 `autograd.record()` 之外 | 跳过建图与激活缓存（显存减少 $3\text{--}10\times$） | 验证循环、生产推理、参数更新 |
