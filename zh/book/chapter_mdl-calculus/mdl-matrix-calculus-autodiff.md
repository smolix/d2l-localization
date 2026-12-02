<!--en:321a9f76-->
# 自动微分

<!--en:0648fb11-->
在本书“基础”部分的通篇内容中，每一个梯度都来自对框架自动微分引擎的一次调用。上一节展示了这一调用在数学上计算了什么：网络的导数是各层雅可比矩阵的乘积，而这些矩阵相乘的顺序决定了计算代价。然而，真实的程序并非一张整齐的矩阵列表，而是一系列加法、乘法与函数调用。框架如何从普通代码中提取出这些因子，又如何按廉价的顺序将它们相乘？

<!--en:1631e647-->
廉价顺序节省的计算量在现代网络上显而易见。考虑一个拥有 $10^8$ 个参数并输出单个标量损失 $\ell$ 的模型。每一步训练都需要 $\ell$ 关于全部 $10^8$ 个参数的导数。直接的有限差分法每次微调一个参数、重新运行网络，再将 $\ell$ 的变化量除以微调量。这在每一步就需要运行 $10^8$ 次。按每次运行 10 ms 计，计算单个梯度就需要 $10^6$ s，将近十二天，而且步长的选择仍会引入截断误差和舍入误差。而反向传播返回全部 $10^8$ 个导数（精确到浮点舍入精度），其代价大约只相当于三次前向运行，约 30 ms。本节将解释这 $10^8$ 倍的差距究竟从何而来。

<!--en:ed16a9dd-->
核心思想出奇地简单：雅可比矩阵的乘积可以从任意一端开始计算。从输入端出发，每次扫描向前传播一个输入方向，因此 $10^8$ 个输入需要 $10^8$ 次扫描。从损失端出发，每次扫描向后传播一个输出方向，而标量损失只有一个输出。

<!--en:625eb165-->
在 :numref:`sec_autograd` 中，我们了解了如何在深度学习框架中调用这两种模式。本节我们将揭开引擎盖。我们会用几十行 Python 从零构建前向模式与反向模式，证明它们返回的是真实导数，手算追踪一次反向传播，并实测两种模式的开销。随后我们把两种模式复合起来，用来计算沿某方向的二阶曲率，并在不对求解器本身求导的情况下对一个方程的解求导。有两条核心结论最为突出：在*对偶数*（dual number）上运行程序会自动给出导数（本节唯一的命题），并且每次扫描的代价都只是程序单次求值的小常数倍——前向模式每个输入方向需一次扫描，反向模式每个输出方向需一次扫描。初读的读者可以将 :numref:`subsec_mdl-composing-products` 留到二读时再看。

<!--en:1f40d413-->
三个小型贯穿例子将锚定全节讨论：本章的对数求和指数函数 $\ell(\mathbf x)=\log\sum_j e^{x_j}$（其梯度为 softmax）、上一节的平面映射 $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$，以及足够小、可以完全手算追踪的多项式表达式 $y=(uv+u)^2$。

<!--en:857f9054-->
本节通篇使用以下导入语句。

<!--en:7286bb23-->
## 前向模式与对偶数

<!--en:12712f02-->
### 对偶数

<!--en:c9c7c82f-->
我们希望通过单次运行同时得到程序的值及其导数，既不需要调节步长，也不需要提前写出 $f'$ 的符号公式。其中的技巧是对实数做一个极小的扩张：引入一个非零的新符号 $\varepsilon$，但其平方为零：

<!--en:227df8ba-->
有了这一条规则，我们就可以用普通代数法则对形如 $a+b\varepsilon$ 的表达式——称为*对偶数*（dual number）——进行运算。:numref:`sec_mdl-single_variable_calculus` 中的每一条求导法则都是通过丢弃二阶项来发挥作用的，而设定 $\varepsilon^2=0$ 直接把这种丢弃内嵌进了算术本身。

<!--en:0b154256-->
让我们看看将这条规则应用于 $3+\varepsilon$ 会发生什么。对它求平方和立方得到

<!--en:fb75e3df-->
观察 $\varepsilon$ 的系数：$6$ 与 $27$ 正是 $x^2$ 与 $x^3$ 在 $x=3$ 处的导数。我们没有调用任何求导法则，导数直接从乘法中自然涌现。任意乘积皆如此。将两个对偶数相乘并丢弃 $\varepsilon^2$ 项，得到

<!--en:197effbc-->
如果 $b$ 和 $d$ 分别是取值为 $a$ 和 $c$ 的两个量的导数，那么 $ad+bc$ 正是它们乘积的导数。对偶数的乘法本身就是乘积法则。

<!--en:37da98d4-->
持怀疑态度的读者可能会反对：怎么会有非零的数其平方却为零？当然没有哪个实数能做到，但矩阵轻而易举就能做到。取 $\varepsilon=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$，则 $\varepsilon^2=\mathbf 0$，对偶数 $a+b\varepsilon$ 变为 $2\times2$ 矩阵 $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)$，而普通矩阵乘法 $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)\left(\begin{smallmatrix}c&d\\0&c\end{smallmatrix}\right)=\left(\begin{smallmatrix}ac&ad+bc\\0&ac\end{smallmatrix}\right)$ 恰好复现了 :eqref:`eq_mdl-dual-mul`。对偶数与 $2\times2$ 矩阵一样实在，正如复数与平面的旋转和缩放一样实在。

<!--en:741a785b-->
真实程序还会调用 $\sin$、$\exp$ 和 $\log$ 等初等函数。对于在 $a$ 附近由泰勒级数给出的函数 $\varphi$，将 $a+b\varepsilon$ 代入级数会消去从 $(b\varepsilon)^2$ 开始的所有高阶项，只留下线性近似：

<!--en:ca831bcd-->
因此 $e^{a+b\varepsilon}=e^a+e^a b\,\varepsilon$ 与 $\sin(a+b\varepsilon)=\sin a+(\cos a)\,b\,\varepsilon$ 是代数本身必然导出的结果。对于在 $a$ 处仅可微而非解析的原语，我们采用上式作为它作用于对偶数的定义。无论哪种情形，$\varepsilon$ 部分都遵循链式法则：传入的自变量导数 $b$ 乘以局部导数 $\varphi'(a)$。

<!--en:6b5f4848-->
**命题（对偶数计算导数）**。*设 $f$ 是由常数、恒等函数、和、积与原语 $\varphi$（如 $\sin$、$\exp$、$\log$）构成的表达式。假设每个原语在 $f$ 于 $x$ 处求值时接收到的自变量处均可微（对于 $\log$，自变量为正）。则在对偶数 $x+\varepsilon$ 上求值同一表达式得到*

<!--en:e49bb84e-->
**证明**。我们对表达式做结构归纳。常数 $c$ 表示为 $c+0\varepsilon$，恒等函数表示为 $x+1\varepsilon$，它们的 $\varepsilon$ 部分正是各自的导数 $0$ 与 $1$。现在假设两个子表达式满足 $g(x+\varepsilon)=g(x)+g'(x)\varepsilon$ 与 $h(x+\varepsilon)=h(x)+h'(x)\varepsilon$。它们之和的 $\varepsilon$ 部分为 $g'+h'=(g+h)'$。由 :eqref:`eq_mdl-dual-mul`，它们乘积的 $\varepsilon$ 部分为 $g'h+gh'=(gh)'$。最后，将原语 $\varphi$ 应用于 $g$，按上述规则令 $a=g(x)$、$b=g'(x)$，产生 $\varepsilon$ 部分 $\varphi'(g(x))\,g'(x)=(\varphi\circ g)'(x)$。每一种组合子表达式的方式都保持该性质，因此整个表达式满足 :eqref:`eq_mdl-dual-eval`。$\blacksquare$

<!--en:6948668f-->
因此，要对一个程序求导，我们只需在 $x+\varepsilon$ 上运行它并读出输出的 $\varepsilon$ 部分。包含循环与分支的程序也能自动处理：对于任意固定输入，程序都会执行一条具体的基本运算序列，这正是上述形式的表达式，而对偶数运行会对这条执行路径求导（:numref:`subsec_autograd_control_flow` 在各框架中演示了这一点）。不过请注意，所得结果是所执行路径的导数，仅当所有邻近输入都走相同分支时它才等于 $f'(x)$。一个在 `x != 0` 时返回 `x`、否则返回 `0.0` 的程序计算的其实是恒等函数，但在 $x=0$ 处它执行常数分支，于是对偶数运行报告斜率为 $0$。这正是我们在 :numref:`subsec_mdl-nonsmooth-training` 中遇到的 $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$ 失效情形。输入的 $\varepsilon$ 部分（此处为 $1$）称为*种子*（seed）。整个过程既不构造 $f'$ 的符号表达式，也不需要选择步长；唯一的误差来自浮点舍入。

<!--en:eacd806e-->
### 一个前向模式引擎

<!--en:7d348b44-->
运算符重载可将上述代数直接转化为代码。下面的 `Dual` 类同时存储数值 $a$ 及其导数部分 $b$——我们称其为*切向量*（tangent），并对量 $v$ 记作 $\dot v$。它为 `*` 实现了 :eqref:`eq_mdl-dual-mul`，并为 `sin`、`exp` 和 `log` 配备了原语规则。类计数器 `ops` 统计执行了多少次原语运算，我们将在 :numref:`subsec_mdl-cost-asymmetry` 中用它来度量开销。

<!--en:574827a6-->
让我们将 $1.3+\varepsilon$ 传入 `Dual`，在 $x=1.3$ 处测试 $f(x)=\sin(x^2)+e^x$，并将其 $\varepsilon$ 部分与手算导数 $f'(x)=2x\cos(x^2)+e^x$ 对比：

<!--en:a240c9e2-->
单次运行同时返回函数值 $4.6622$ 与导数 $3.360101$，在打印出的每一位数字上都与解析公式吻合。

<!--en:90a10706-->
然而，一元例子掩盖了前向模式的主要局限。考虑三维输入 $\mathbf x=(1,-0.5,2)$ 处的对数求和指数函数，其梯度是 softmax $\partial\ell/\partial x_j=e^{x_j}/\sum_k e^{x_k}=p_j$。前向模式需要多少次扫描才能求得这个完整梯度？将输入 $j$ 的种子设为 $1$、其余输入设为 $0$，输出的 $\varepsilon$ 部分只会给出单个偏导数 $\partial\ell/\partial x_j$，除此之外别无他物。

<!--en:4f9c4181-->
这需要三次扫描。每次扫描都重复计算相同的函数值 $2.371539$，却只回收一个 softmax 分量：$0.253716$、$0.056612$ 或 $0.689672$。更一般地，对 $n$ 个输入求梯度需要 $n$ 次扫描。对于开篇提到的 $10^8$ 参数网络，这又让我们回到了运行程序 $10^8$ 次的窘境。前向模式消除了有限差分步长，但没有消除运行次数。

<!--en:63962663-->
### 向量切向量与雅可比矩阵的列

<!--en:7c11e887-->
现在考虑具有 $m\times n$ 雅可比矩阵 $\mathbf J$ 的向量值映射 $\mathbf f:\mathbb R^n\to\mathbb R^m$。单次前向扫描计算的是什么？假设我们用任意方向 $\mathbf v$ 作为输入种子，将输入 $j$ 设为 $x_j+v_j\varepsilon$。将前面的命题应用于一维切片 $t\mapsto f_i(\mathbf x+t\mathbf v)$，可知输出 $i$ 为 $f_i(\mathbf x)+(\nabla f_i\cdot\mathbf v)\,\varepsilon$。将所有 $m$ 个输出的 $\varepsilon$ 部分收集起来，便得到向量 $\mathbf J\mathbf v$，称为*雅可比–向量积*（Jacobian–vector product，JVP）。当 $\mathbf v$ 取第 $j$ 个标准基向量 $\mathbf e_j$ 时，JVP 恰好挑出 $\mathbf J$ 的第 $j$ 列。一次前向扫描将一个输入方向携带穿过整个映射。

<!--en:cc2575ea-->
让我们在点 $(0.5,0.5)$ 处的平面映射 $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ 上验证这一点。其雅可比矩阵的第 $i$ 行保存第 $i$ 个输出的偏导数：

<!--en:7c90f53d-->
分别以 $\mathbf e_1$ 和 $\mathbf e_2$ 为种子执行两次前向扫描，即可复原它的两列。

<!--en:df092509-->
注意 `Dual` 中没有任何地方要求切向量必须是标量。如果给 $x$ 赋予向量切向量 $(1,0)$、给 $y$ 赋予向量切向量 $(0,1)$，每次运算都会同时传播两个输入方向，输出 $i$ 的切向量就会成为 $\mathbf J$ 的第 $i$ 行。一次扫描能恢复整个矩阵吗？

<!--en:5da44a95-->
确实可以，但这种节省只是幻觉。现在每次切向量运算都作用在长度为 $n$ 的数组上，因此这单次扫描执行的算术运算量大约是一次标量扫描的 $n$ 倍。统计扫描次数与统计算术运算量并不是一回事，我们将在 :numref:`subsec_mdl-cost-asymmetry` 中直接度量算术开销。对于具有 $10^8$ 个输入的标量损失，前向模式要么需要 $10^8$ 次标量扫描，要么需要一次携带长度为 $10^8$ 的切向量的扫描。无论哪种方式，其总工作量都按程序运行 $n$ 次标度。

<!--en:bc687f26-->
## 反向模式与磁带

<!--en:85c480ff-->
### 同一乘积的两种顺序

<!--en:3c0d36da-->
要消去因子 $n$，我们必须按相反的顺序计算导数链的乘积。在 :numref:`sec_mdl-matrix-calculus` 中我们看到，$K$ 步程序 $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$ 的雅可比矩阵是各步雅可比矩阵的连乘积：

<!--en:eaba6426-->
并且该乘积的加括号方式决定了计算代价：对于左侧乘以行向量的三层宽度 $1000$ 网络，从左结合需要 $3\times10^6$ 次乘法，而从右结合需要 $2\times10^9$ 次（:numref:`fig_mdl-cal-jacobian-chain-order`）。自动微分引擎从不显式构造这些雅可比矩阵，而是将种子向量一步一步传播过去。前向模式从右侧乘入列方向 $\mathbf v$；反向模式从左侧乘入行向量 $\mathbf u^\top$：

<!--en:3e2a583c-->
由于从一开始就带着种子向量，每一步都是矩阵–向量乘法，绝不出现矩阵–矩阵乘法。左边将一个输入方向向前传播，产生 JVP $\mathbf J\mathbf v$；右边将一个输出方向向后传播，产生*向量–雅可比积*（VJP）$\mathbf u^\top\mathbf J$，即 $\mathbf J$ 各行以 $\mathbf u$ 为权重的线性组合。令 $\mathbf u=\mathbf e_i$ 即可提取 $\mathbf J$ 的第 $i$ 行。

<!--en:5f2e9d3f-->
由此对称性直接得出自动微分的基本代价法则。前向模式每个输入方向需一次扫描，反向模式每个输出方向需一次扫描，且每次扫描的代价仅为程序单次求值的小常数倍。对于由 $+,-,\times,\div$ 构成的程序，Baur 与 Strassen 证明，同时计算所有偏导数至多消耗程序自身运算次数的固定倍数——具体取决于统计哪些运算，在三到五倍之间 :cite:`Baur.Strassen.1983`。标量损失拥有 $1\times n$ 的雅可比矩阵（仅有一行），因此以 $1$ 为种子的一次反向扫描即可一次性返回完整梯度。:numref:`fig_mdl-cal-jacobian-shapes` 从矩阵形状的角度展示了这一法则。

<!--en:2081d8d7-->
![雅可比矩阵的形状决定了更廉价的模式。标量损失具有 $1\times n$ 雅可比矩阵：一行、一次 VJP、一次反向传播。单输入映射具有 $m\times 1$ 雅可比矩阵：一列、一次 JVP、一次前向传播。用更廉价的模式计算完整 $m\times n$ 雅可比矩阵需要 $\min(m,n)$ 次扫描。](../img/mdl-cal-jacobian-shapes.svg)

<!--en:256bd843-->
两种模式从相反的两端计算完全相同的矩阵乘积。哪一端胜出完全取决于 $\mathbf J$ 的形状：更廉价的模式是种子数量与较短边匹配的那一种。神经网络损失只有一个标量输出，却有数百万乃至数十亿参数，其雅可比矩阵的扁平程度堪称极致。

<!--en:4d903979-->
### 磁带

<!--en:f2777096-->
前向模式与反向模式传播的是本质上不同的量。在将输入 $x$ 映射到输出 $y$ 的程序中，中间变量 $v$ 的切向量 $\dot v$ 度量当输入沿方向 $\dot x$ 移动时 $v$ 变化得多快。相比之下，:numref:`sec_mdl-chain-rule-graphs` 引入的*伴随量*（adjoint）$\bar v$ 是最终输出 $y$ 关于 $v$ 的全导数，即从 $v$ 到 $y$ 所有路径的贡献之和。切向量只依赖于 $v$ *之前*的步骤，而伴随量依赖于 $v$ *之后*的步骤。例如在 $y=v^2$、$v=3x$ 中，$\dot v=3\dot x$ 来自下方，而 $\bar v=2v$ 来自上方。

<!--en:96343d67-->
这种不对称性决定了两种模式的执行方式（:numref:`fig_mdl-cal-fwd-vs-rev`）。由于切向量与数值同向流动，前向模式随程序本身在单次遍历中即可完成，`Dual` 从不需要记住过去的中间值。然而伴随量逆着执行流传播：计算一个节点的伴随量需要所有使用它的节点的伴随量，而这些伴随量只有在程序到达输出之后才存在。因此反向模式分两个阶段运行。它先向前执行程序并记录每一条基本运算，然后反向回放这份记录。这份记录称为*磁带*（tape），又称 Wengert 列表，得名于 :citet:`Wengert.1964` 为前向模式引入的基本运算列表；将该列表反转即得到由 :citet:`Linnainmaa.1970` 引入的反向模式。

<!--en:a626b35d-->
![链 $x\to a\to b\to\ell$ 上的前向模式与反向模式。两者都从左向右求值（灰色）。前向模式（上）随数值一起携带切向量 $\dot v$，每次扫描处理一个输入方向。反向模式（下）先运行整条链，再从种子 $\bar\ell=1$ 出发将伴随量 $\bar v$（$\ell$ 关于 $v$ 的全导数）反向传回，每次扫描处理一个输出方向——对于标量损失而言，这就是完整梯度。](../img/mdl-cal-fwd-vs-rev.svg)

<!--en:6767a7ab-->
我们用大约四十行 Python 就能构建一个可运行的反向模式引擎。磁带上的每个节点保存其前向值、父节点以及一个小巧的反向闭包。给定节点自身的伴随量 $g$，该闭包将节点的贡献累加到每个父节点的伴随量中：对于 $c=a+b$，它向两个父节点各加上 $g$；对于 $c=ab$，它向 $\bar a$ 加上 $b\,g$，向 $\bar b$ 加上 $a\,g$。函数 `backprop` 对图做拓扑排序以使每个节点都排在其父节点之后，将输出伴随量初始化为 $1$，再按逆序调用各个闭包。与 `Dual` 一样，该类在前向与反向步骤中共同维护一个 `ops` 计数器。

<!--en:02af19cd-->
尽管 `Var` 只实现了 `+` 与 `*`，这已经足以处理我们的第三个贯穿例子 $y=(uv+u)^2$。在运行代码之前，先在 $u=2$、$v=-3$ 处完整手算追踪一次反向扫描。前向传播记录三条基本运算：$t=uv=-6$、$r=t+u=-4$，最后 $y=r\cdot r=16$。反向扫描按逆拓扑顺序（例如 $y,r,t,u,v$）访问节点，确保每个节点仅在所有依赖它的节点处理完毕后才被处理（`backprop` 恰好先访问 $v$ 再访问 $u$，同样合法）。每个伴随量都是沿其所有出边传回的贡献之和，每条贡献等于消费者伴随量乘以局部导数：

<!--en:c7df6e3e-->
| 节点 | 出边及其贡献 | 伴随量 |

<!--en:c12abaa9-->
| $y$ | 无：种子 | $\bar y=1$ |

<!--en:bc60dad5-->
| $r$ | $y=r\cdot r$ 的两个自变量：$\bar y\,r+\bar y\,r$ | $\bar r=-8$ |

<!--en:5029bc4a-->
| $u$ | $r=t+u$ 与 $t=uv$：$\bar r\cdot1+\bar t\cdot v$ | $\bar u=-8+24=16$ |

<!--en:965a9a41-->
直接对 $y=(uv+u)^2$ 求导证实了两个结果：$\partial y/\partial u=2(uv+u)(v+1)=2(-4)(-2)=16$，$\partial y/\partial v=2(uv+u)\,u=2(-4)(2)=-16$。注意累加在图中两处都至关重要：$r$ 同时喂给最后乘积的两个自变量，$u$ 同时喂给 $t$ 与 $r$（:numref:`fig_mdl-cal-tape-dag`）。若用覆写代替累加，会留下 $\bar r=-4$；即便修好了 $\bar r$，$\bar u$ 也会变成 $-8$ 或 $24$（取决于哪个闭包碰巧最后运行）。由于伴随量对所有出边求和（即链式法则的路径求和），每个反向闭包都必须用 `+=` 累加。

<!--en:e64de405-->
![$y=(uv+u)^2$ 在 $u=2$、$v=-3$ 处的磁带。每个方框显示节点的前向值；橙色标签显示其伴随量，即 $y$ 关于该节点的导数。该图是一个菱形而非单链：$u$ 同时喂给 $t=uv$ 与 $r=t+u$，$r$ 同时喂给 $y=r\cdot r$ 的两个自变量，因此 $r$ 与 $u$ 的伴随量都是两项贡献之和。](../img/mdl-cal-tape-dag.svg)

<!--en:ab1c3beb-->
用 `Var` 记录同一表达式并运行一次反向扫描，得到：

<!--en:20528c20-->
这与手算追踪得到的 $\bar u$ 和 $\bar v$ 完全吻合。生产级深度学习框架在张量规模上运行完全相同的算法，并给出相同的两个导数：

<!--en:78224e75-->
生产级框架与我们的玩具 `Var` 引擎在三个实用方面有所不同，但没有一项改变底层算法。第一，其节点保存整个张量而非标量，因此每个反向闭包实现的是整个张量运算的 VJP，例如矩阵乘法的 $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ 与 $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$（:numref:`subsec_mdl-layer-vjp`）。第二，其原语库庞大得多，每个原语都配有一条手工调优的 VJP 规则。第三，框架通过两种方式之一构建计算图。*动态磁带*（eager tape）在程序执行时动态记录运算，正如 `Var` 所做的那样；相比之下，*追踪器*（tracer）在抽象占位输入上运行程序一次以捕获运算序列，为每一步构建线性化前向模式规则，再将该序列转置并反转。两条路线生成完全相同的反向扫描。将这种反向模式扫描应用于神经网络，就是深度学习所说的*反向传播*（backpropagation）:cite:`Rumelhart.Hinton.Williams.ea.1988`。

<!--en:7e8a283f-->
PyTorch 动态记录：对 `requires_grad=True` 的张量执行的每次运算都会向图追加一个节点，`backward()` 按逆序回放这些节点。

<!--en:a7dafd20-->
MXNet 在 `autograd.record()` 内动态记录，`backward()` 按逆序回放记录下来的图。

<!--en:f1393209-->
TensorFlow 在 `GradientTape` 上下文内动态记录，`tape.gradient` 按逆序回放磁带。

<!--en:96ec8a30-->
JAX 是一个追踪器：`jax.grad` 追踪函数并返回一个新的 Python 函数，用于执行转置后的反向扫描。

<!--en:3e2fc1b5-->
各框架也继承了对偶数命题的前提假设：每个原语在其接收到的自变量处都必须可微。掩码（masking）是实践中该假设最常失效的地方。假设我们对填充向量中的真实元素求 $\log x_i$ 之和，并用 `where` 将填充位置置零。`where` 是在两个已经计算完毕的值之间做选择，因此 $\log$ 依然会运行在填充位（此处为 $x_2=0$）上。前向传播安然无恙：$-\infty$ 被丢弃，损失为 $\log 2\approx0.6931$。但在反向扫描中，`where` 向被丢弃的分支传回伴随量 $0$，而 $\log$ 的 VJP 会将它乘以局部导数 $1/0=\infty$。在浮点算术中，$0\cdot\infty$ 不是 $0$，而是 NaN。

<!--en:8de4e867-->
第一行报告的梯度为 $(0.5, \textrm{NaN})$，尽管损失根本不依赖填充项，那里的真实导数是 $0$。单个 NaN 并非局部瑕疵：$x_2$ 上游的每一个参数都会收到它。第二行展示了标准补救方法——*双重 where*（double where）。内层 `where` 在原语看到被掩码项之前先将它们替换为无害的值（此处为 $1$），从而永远不会产生无穷大的局部导数，梯度恢复为 $(0.5, 0)$。将自变量裁剪到远离定义域边界处也能达到同样效果。同样的陷阱也潜伏在 $0$ 处的 $\sqrt{x}$ 中，随之而来的还有在 $\mathbf x=\mathbf 0$ 处按 $\sqrt{\sum_i x_i^2}$ 计算的范数。

<!--en:ed05ecae-->
### 参数梯度

<!--en:97c95277-->
到目前为止，雅可比乘积 :eqref:`eq_mdl-ad-jacobian-product` 追踪的是关于网络输入的导数，而训练需要的是关于权重的导数。幸运的是，通过层的 VJP 规则（:numref:`subsec_mdl-layer-vjp`），权重梯度就在同一次反向扫描中顺带产出。对于权重矩阵 $\mathbf W_k$ 形状为 $d_k\times d_{k-1}$ 的线性层 $\mathbf h_k=\mathbf W_k\mathbf h_{k-1}$，该规则写作

<!--en:c4e74c98-->
即从上方传来的伴随量与从下方保存的激活值的外积。直观地说，一个权重的重要性同时正比于其输出对损失的影响强度及其输入激活值的大小。对我们的代价分析而言，关键在于这条规则需要多少算术运算。

<!--en:a6a36849-->
计算外积 $\bar{\mathbf h}_k\,\mathbf h_{k-1}^\top$ 需要 $d_kd_{k-1}$ 次乘法，与前向矩阵–向量乘积 $\mathbf W_k\mathbf h_{k-1}$ 次数相同。将伴随量向下传给前一层 $\bar{\mathbf h}_{k-1}^\top=\bar{\mathbf h}_k^\top\mathbf W_k$ 又需要 $d_kd_{k-1}$ 次乘法。按乘法次数衡量，反向扫描的代价大约是前向传播的两倍，因此一次前向加一次反向总共约相当于三次前向传播，正与开篇的 30 ms 数字吻合。相反，前向模式必须将每一个权重单独视作一个输入方向，仅单层就需要 $d_kd_{k-1}$ 次扫描。这就是为什么没有任何框架用前向模式训练神经网络。

<!--en:5f7e7738-->
### 两种模式的开销

<!--en:8998dd7d-->
既然两个引擎都是我们亲手搭建的，我们就可以直接测量它们的运算次数，而不必依赖渐近论证。取 $n=200$ 个输入 $x_j=0.01\,j$（$j=1,\ldots,200$）上的函数 $f(\mathbf x)=(\sum_j x_j^2)^2$。我们选用仅由 $+$ 和 $\times$ 构成的多项式，使 `Var` 无需添加 `exp` 和 `log` 闭包（那样只是重复 `Dual` 的方法）就能记录它。其梯度为 $\nabla f=4\bigl(\sum_jx_j^2\bigr)\mathbf x$，一次普通求值运行 $2n+1=401$ 次原语运算：$n$ 次平方、$n$ 次加法和最后一次平方。前向模式显然需要 $200$ 次扫描，每次 $401$ 次运算。在看下面的输出之前，不妨先停下来猜一猜反向模式需要多少次运算。

<!--en:7964c23b-->
前向模式执行了 $80{,}200=n(2n+1)$ 次运算，而反向模式只执行了 $802=2(2n+1)$ 次：前向传播记录 $401$ 次，反向扫描执行 $401$ 个反向闭包。两者之比为 $100=n/2$，且两个梯度在打印出的每一位数字上完全一致。对于这两个引擎，扫描次数相差 $n$ 倍，运算次数相差 $n/2$ 倍；在 $n=10^8$ 时，这在相同小常数因子下复现了开篇的差距。

<!--en:8e277217-->
乍一看，实测的两倍似乎与前面提到的三倍相矛盾。其实不然：`Var.ops` 将每个反向闭包计作一次运算，尽管乘法闭包内部实际上做了两次乘法。直接统计标量乘法会得到反向扫描 $402$ 次、前向传播 $201$ 次，因此同时计算函数值与梯度恰好是单独求值的三倍，与线性层完全一致。把累加伴随量的加法也算进来，反向扫描共 $1204$ 次运算，总倍数为四倍，仍稳稳落在 Baur–Strassen 界之内。

<!--en:2a0a7821-->
反向模式是用内存换取这一速度的。磁带必须一直保留全部 $401$ 个记录下的中间值，直到反向扫描消费它们为止；而前向模式与原程序一样，只需在当前值旁保存当前切向量。

<!--en:bddf54f6-->
### 梯度检查点

<!--en:d69166c9-->
长度为 $T$ 步的记录计算会在内存中保留 $T$ 个中间值，直到反向扫描抵达它们。在深层神经网络中，这些值是批次内每个样本在每一层的激活值；制约批量大小或网络深度的往往正是激活内存，而非算术计算量。

<!--en:0ef3f644-->
最简单的补救方法是把磁带划分为长度为 $s$ 步的若干段。在前向传播期间，我们只保存每隔 $s$ 步的值——即 $T/s$ 个*检查点*（checkpoint），而丢弃其间的一切。当反向扫描到达某一段时，它从该段保存的检查点出发，将这 $s$ 步重新计算到一条临时磁带上，反向扫描这条短磁带，然后立刻释放它。在任意时刻，内存中只保存这 $T/s$ 个检查点加上当前活跃的 $s$ 步片段。选择 $s$ 平衡这两项即可最小化峰值内存：

<!--en:00293899-->
这一最小值既可由令 $M'(s)=1-T/s^2=0$ 求得，也可直接由算术–几何平均不等式 $T/s+s\ge2\sqrt T$ 得到。现在峰值内存仅随计算长度的平方根增长，而非线性增长。由于每一步都恰好重算一次，额外计算开销只是一次附加的前向传播。当 $T=400$ 时，段长 $s=1,5,10,20,100,400$ 对应的峰值内存分别为 $M=401,85,50,40,104,401$，最小值落在 $s=20=\sqrt{400}$。当 $T=10^4$ 时，段长 $s=100$ 只需存储 $200$ 个值，而非 $10{,}000$ 个 :cite:`Chen.Xu.Zhang.ea.2016`。:numref:`fig_mdl-cal-checkpointing` 展示了这一调度方案。

<!--en:52736240-->
![长度为 $T$ 步的磁带上的梯度检查点。普通反向模式（上）保留全部 $T$ 个值直到反向扫描使用它们。检查点（下）每隔 $s$ 步保留一个值；当反向扫描到达某段时，从该段检查点重新计算后再扫描。内存占用为 $T/s+s$，在 $s=\sqrt T$ 处为 $2\sqrt T$，代价仅为一次额外的前向传播。](../img/mdl-cal-checkpointing.svg)

<!--en:e8451f9d-->
重要的是，只要重算过程是确定性的，检查点技术只改变时间与内存，丝毫不改变梯度：重算出的中间值完全相同，因此所得导数与普通反向模式逐位一致。深度学习框架在网络块粒度上暴露这一权衡，只保存被设为检查点的块的输入，并在反向传播期间重跑该块。此时上述前提需要留神：除非恢复随机数生成器状态，否则重跑块会抽取新的 dropout 掩码；批量归一化会第二次更新其滑动统计量；非确定性 GPU 内核也未必能复现第一次运行的每一位。若在每一段内部递归地应用同一思想，可将内存一路压低至 $O(\log T)$，代价为 $O(T\log T)$ 的重算量。

<!--en:86307fa2-->
## 复合雅可比乘积

<!--en:c3a4f568-->
自动微分提供了我们刚才用玩具引擎构建的两种线性算子：前向模式 JVP $\mathbf J\mathbf v$ 与反向模式 VJP $\mathbf u^\top\mathbf J$。一旦两者都能作为可组合原语使用，我们就能计算方向曲率、穿过数值求解器求导，或在需要时组装完整雅可比矩阵。

<!--en:2b19da33-->
MXNet 的自动微分仅提供反向模式 VJP，因此下面的 MXNet 代码绕过了缺失的 JVP。

<!--en:4ecc4658-->
### 雅可比–向量积与向量–雅可比积

<!--en:df07a826-->
在 :numref:`subsec_autograd_fwd_rev` 中，我们见到了两种乘积的框架 API。让我们在 $(0.5,0.5)$ 处以 $\mathbf v=\mathbf u=(1,2)$ 对平面映射求值。利用先前用 `Dual` 算出的雅可比矩阵，预期得到 $\mathbf J\mathbf v=(1+2\cdot0.8776,\ 0.5+2)=(2.7552,\ 2.5)$ 与 $\mathbf u^\top\mathbf J=(1+2\cdot0.5,\ 0.8776+2)=(2,\ 2.8776)$，而框架调用直接吻合这两个结果。

<!--en:8ee9d5d7-->
MXNet 的自动微分仅支持反向模式。本选项卡通过两次 VJP（每行一次）构建 $\mathbf J$，再将其乘以 $\mathbf v$；在 $2\times2$ 映射上，这并不比两次 JVP 更贵。

<!--en:a3e400f4-->
JVP 与 VJP 都只需单次扫描且仅传播一个导数信息向量，只不过 VJP 还需在磁带上保存前向中间值。组装稠密 $m\times n$ 雅可比矩阵需要在较廉价模式下执行 $\min(m,n)$ 次扫描，并存储 $mn$ 个数。当 $n$ 较小时（如这个 $2\times2$ 例子），或当算法需要其行列式时（例如用 $|\det\mathbf J|$ 变换概率密度的归一化流），显式构造完整矩阵才是正确的选择。

<!--en:ef532a0e-->
### Hessian–向量积

<!--en:a7fa6dbb-->
对于 $n=10^6$ 个参数的模型，Hessian 矩阵有 $10^{12}$ 个元素，在 float32 下会占用 4 TB 内存。然而二阶优化方法很少需要矩阵本身。牛顿法只用 Hessian 矩阵求解更新步 $\mathbf d$ 所满足的 $\mathbf H\mathbf d=-\nabla\ell$，而牛顿–共轭梯度法（Newton–CG，又称截断牛顿法）通过共轭梯度迭代求解该线性系统，仅通过矩阵–向量乘积 $\mathbf H\mathbf v$ 访问 $\mathbf H$ :cite:`Nocedal.Wright.2006,Martens.2010`。我们能否在不构造 $\mathbf H$ 的情况下计算 $\mathbf H\mathbf v$？

<!--en:63508c37-->
答案是可以，只需将反向模式与前向模式复合。由于 Hessian 矩阵是梯度映射 $\nabla\ell$ 的雅可比矩阵，乘积 $\mathbf H\mathbf v$ 不过是梯度的 JVP，度量梯度沿 $\mathbf v$ 的变化速率：

<!--en:f447f6eb-->
一次反向扫描求值 $\nabla\ell$，再以切向量 $\mathbf v$ 为种子对该梯度计算过程执行一次前向模式扫描，即沿 $\mathbf v$ 对其求导。这种复合称为*前向套反向*（forward over reverse）:cite:`Pearlmutter.1994`。无论维度 $n$ 多大，其代价都只是计算单次梯度的小常数倍。

<!--en:0e4d455a-->
对数求和指数函数为我们提供了一个带有闭式解的干净测试。它的梯度是 softmax $\mathbf p$，因此其 Hessian 矩阵是 softmax 雅可比矩阵（:numref:`sec_mdl-matrix-calculus`，等价于按 $\mathbf p$ 抽取 $J$ 的独热向量 $\mathbf e_J$ 的协方差矩阵）。于是，

<!--en:874d19b5-->
其中 $\odot$ 表示逐元素乘法。求值右端只需 $3n$ 次乘法，且从不构造 $n\times n$ 矩阵。在 $\mathbf x=(1,-0.5,2)$ 与 $\mathbf v=(1,0.5,-1)$ 处，有 $\mathbf p=(0.2537,0.0566,0.6897)$ 与 $\mathbf p^\top\mathbf v=-0.4077$，从而

<!--en:90ad5fe4-->
请注意，这是一项真正的检验，不同于在二次函数 $\tfrac12\mathbf x^\top\mathbf A\mathbf x$ 上测试。对于二次函数，$\mathbf v$ 处的梯度恰好等于 $\mathbf H\mathbf v$，因此有缺陷的实现也可能蒙混过关；而对于对数求和指数，$\mathbf H$ 随 $\mathbf x$ 变化，$\mathbf v$ 处的梯度 $\operatorname{softmax}(\mathbf v)=(0.574,0.348,0.078)$ 与 $\mathbf H\mathbf v$ 相去甚远。

<!--en:b9dd75ad-->
当两种模式都可用时，前向套反向只需一行代码。

<!--en:0b19e3fd-->
MXNet 缺少前向模式，且其二阶自动微分不支持 `exp`。因此本选项卡在 float64 下以步长 $h=10^{-4}$ 对反向模式梯度做中心差分来直接求值 :eqref:`eq_mdl-hvp`，与解析公式在约八位有效数字上吻合。

<!--en:86cf1417-->
算出的乘积在全部打印精度上均与 :eqref:`eq_mdl-ad-lse-hessian` 吻合，且从未构造过 $3\times3$ 的 Hessian 矩阵。在练习 :exref:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product` 中，你将直接用我们的 `Dual` 和 `Var` 类构建同一乘积，并比较前向套反向与反向套反向。

<!--en:7c3fde0d-->
### 隐式微分

<!--en:4c2a45a6-->
并非所有感兴趣的量都来自显式公式。许多量被隐式地定义为方程的解，并由迭代求解器算出：递推关系的不动点、物理系统的平衡态，或内层优化问题的极小值点。把二十步牛顿迭代记录到磁带上并对全部步骤反向传播固然可行，但它会保存每一步中间迭代值，而且求导对象是求解器碰巧走过的特定轨迹。我们能否仅从定义方程本身就求得导数？

<!--en:0e8cd33d-->
从最简单的情形开始：单未知数的单个方程 $g(x,\theta)=x^2-\theta=0$，其解为 $x^\star=\sqrt\theta$。我们不对闭式解求导，而是直接对恒等式 $x^\star(\theta)^2-\theta\equiv0$ 关于 $\theta$ 求导，得到 $2x^\star\,dx^\star/d\theta-1=0$，解出导数即得

<!--en:ebcdcd34-->
这正是 $\sqrt\theta$ 的导数（在 $\theta=4$ 处等于 $0.25$）。关键在于我们从未用过 $x^\star$ 的显式公式，只用到了方程 $g(x,\theta)=0$ 与解本身的数值。

<!--en:efbb7563-->
一般结论是*隐函数定理*（implicit function theorem）:cite:`Rudin.1976`，我们这里不加证明地陈述它。设 $\mathbf g(\mathbf x,\boldsymbol\theta)$ 将 $\mathbb R^d\times\mathbb R^p$ 映射到 $\mathbb R^d$，假设 $\mathbf g$ 在 $\mathbf g=\mathbf 0$ 的解 $(\mathbf x^\star,\boldsymbol\theta)$ 附近连续可微，且雅可比矩阵 $\partial\mathbf g/\partial\mathbf x$ 在该处可逆。则在 $\boldsymbol\theta$ 的某个邻域内，解是可微函数 $\mathbf x^\star(\boldsymbol\theta)$。对恒等式 $\mathbf g(\mathbf x^\star(\boldsymbol\theta),\boldsymbol\theta)\equiv\mathbf 0$ 应用链式法则得 $\frac{\partial\mathbf g}{\partial\mathbf x}\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta} +\frac{\partial\mathbf g}{\partial\boldsymbol\theta}=\mathbf 0$，因此

<!--en:87c3eecb-->
右端的两个雅可比矩阵都仅在解 $(\mathbf x^\star,\boldsymbol\theta)$ 处求值。无论求解器迭代了多少步，计算完整导数矩阵都只需对每个参数用 $\partial\mathbf g/\partial\mathbf x$ 求解一次线性方程组。更妙的是，写成 VJP 形式后，对所有参数合在一起也只需要求解一次线性方程组：$\mathbf u^\top\partial\mathbf x^\star/\partial\boldsymbol\theta =-\mathbf a^\top\partial\mathbf g/\partial\boldsymbol\theta$，其中伴随向量 $\mathbf a$ 满足 $(\partial\mathbf g/\partial\mathbf x)^\top\mathbf a=\mathbf u$。

<!--en:5d2f2aea-->
同一原理驱动着机器学习中的多项重要技术：穿过常微分方程求解器求导的伴随法（:numref:`sec_mdl-adjoint-method`）、将整层定义为不动点 $\mathbf z^\star=\mathbf f(\mathbf z^\star,\boldsymbol\theta)$ 并通过 :eqref:`eq_mdl-implicit-grad` 训练的深度平衡模型（deep equilibrium model）:cite:`Bai.Kolter.Koltun.2019`，以及穿过内层最小化进行的基于梯度的超参数调优。

<!--en:7e035981-->
让我们在一个非线性 $2\times2$ 方程组 $g_1=x_1^2+\theta x_2-2=0$、$g_2=x_1x_2+\theta-1=0$ 上测试 :eqref:`eq_mdl-implicit-grad`：用二十步牛顿法求解，并将隐式梯度与求解器输出的中心差分进行核对。

<!--en:c1d8902e-->
两个向量在有限差分的全部精度上完全吻合，而且二十步牛顿迭代从未在隐式公式中出现过。由于导数仅依赖于 $\mathbf g$ 与解 $\mathbf x^\star$，任何收敛到同一个根的求解器都会给出相同的梯度。

<!--en:1ec136f4-->
与任何定理一样，隐函数定理有两条清晰的边界，两者在实践中都很容易观察到。第一，$\partial\mathbf g/\partial\mathbf x$ 在解处必须可逆。在标量例子 $x^2=\theta$ 中，$\theta=0$ 处有 $\partial g/\partial x=2x^\star=0$，公式除以零，这正反映了 $\sqrt\theta$ 在原点的垂直切线。第二，公式假设求解器确实已经收敛。为了看清未收敛时会出什么问题，让我们从 $x=1$ 出发在 $x^2=4$ 上运行牛顿法，并在 $k=1,2,3$ 步后提前停止，比较在未收敛迭代值 $\tilde x_k$ 处求值的隐式公式 $1/(2\tilde x_k)$ 与 $k$ 步展开求解器自身的导数（通过对 $\theta$ 做中心差分估计）。

<!--en:15e7b68c-->
经过一、二、三步后，牛顿法分别到达 $2.5$、$2.05$ 和 $2.00061$。对照真实导数 $0.25$，隐式公式分别返回 $0.2000$、$0.2439$ 和 $0.2499$，而展开导数分别给出 $0.5000$、$0.2900$ 和 $0.2509$。在收敛之前两者都不准确：隐式公式继承了求解器的残差误差，而对截断迭代路径求导的展开导数在这里偏离得更远。补救办法很直接：先让求解器收敛。

<!--en:88dbf7c8-->
还有一个根本问题尚未解决。自动微分能将乘积 $\mathbf J_K\cdots\mathbf J_1$ 精确计算到浮点舍入精度，但它无法改变该乘积本身的数值。跨越许多层时，长串雅可比矩阵的乘积仍可能呈几何级数衰减或爆炸（:numref:`sec_mdl-matrix-calculus`），而一个精确到 $10^{-20}$ 的梯度对训练来说与零无异。控制梯度消失与梯度爆炸需要审慎的初始化与架构设计，我们将从 :numref:`sec_numerical_stability` 开始探讨。

<!--en:30ac03ff-->
## 小结

<!--en:9533ec94-->
程序的导数是其各基本步骤雅可比矩阵的连乘积，自动微分将该乘积作用在种子向量上，使每一步都是矩阵–向量乘法而非矩阵–矩阵乘法。前向模式在对偶数上运行程序，每次扫描计算一个雅可比–向量积（一个输入方向）；反向模式在前向传播期间记录磁带并反向回放，每次扫描计算一个向量–雅可比积（一个输出方向）。雅可比矩阵的形状决定了哪种模式更廉价。由于标量损失只有单个输出，一次反向扫描即可求出所有参数梯度，代价大约仅为求值损失的三倍。在 $n=200$ 个输入的 $(\sum_j x_j^2)^2$ 上，反向模式只用了 $802$ 次运算，而前向模式用了 $80{,}200$ 次。磁带的内存占用随计算长度 $T$ 线性增长，梯度检查点以一次额外前向传播为代价将峰值内存降至 $2\sqrt T$。最后，将前向模式套在反向模式之上可以单次梯度计算的小常数倍代价算出 Hessian–向量积，而隐函数定理仅在收敛解处求解一次线性方程组即可对求解器输出求导。

<!--en:2294243a-->
## 练习

<!--en:a52fb2b6-->
1. [code] **对偶步与复步求导**。考察 $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ 在 $\mathbf x_0=(0.5,0.5)$ 处雅可比矩阵的第二列 $\mathbf J\mathbf e_2=(\cos0.5,\ 1)$。中心差分 $(\mathbf f(\mathbf x_0+t\mathbf e_2)-\mathbf f(\mathbf x_0-t\mathbf e_2))/(2t)$ 的误差包含 $t^2$ 阶的截断误差与 $u/t$ 阶的舍入误差，其中 $u\approx10^{-16}$ 是 float64 的单位舍入误差。
    1. 预测最佳步长与最小误差，然后在 $t=10^{-1},10^{-2},\ldots,10^{-12}$ 上检验预测（你应在 $t=10^{-5}$ 附近看到约 $2\times10^{-11}$）。与以 $\mathbf e_2$ 为种子的单次 `Dual` 扫描比较。为什么对偶计算中不涉及任何步长？
    1. 对第一列 $\mathbf J\mathbf e_1$ 重复 (a)，并解释为什么在该处中心差分对任意 $t$（除舍入外）都是精确的。（提示：$\mathbf f$ 关于 $x$ 是二次多项式。）
    1. 将 $\varepsilon$ 替换为虚数单位 $i$ 得到复步估计 $\operatorname{Im}\mathbf f(\mathbf x_0+it\mathbf e_2)/t$ :cite:`Squire.Trapp.1998`，它适用于可解析延拓到复自变量的 $\mathbf f$（本例即如此）。将 $\mathbf f(\mathbf x_0+it\mathbf e_2)$ 展开到 $t$ 的三阶，证明该估计的误差为 $O(t^2)$。为什么该估计不涉及两个几乎相等的数相减？
    1. 用 NumPy 的复数运算在 $t=10^{-1},10^{-2},\ldots,10^{-20}$ 上计算复步估计，并将误差与 (a) 对比。$\varepsilon^2=0$ 与 $i^2=-1$ 之间的哪项差异导致了复步估计的 $O(t^2)$ 误差？

<!--en:170a9bf5-->
1. [code] **超参数梯度**。每个特征带有一个惩罚 $\lambda_j>0$ 的岭回归在训练数据 $(\mathbf X,\mathbf y)$ 上拟合

   $$\mathbf w^\star(\boldsymbol\lambda)=\operatorname*{argmin}_{\mathbf w}\ \|\mathbf X\mathbf w-\mathbf y\|^2+\sum_{j=1}^d\lambda_jw_j^2$$

   其在验证数据 $(\mathbf X_{\text{v}},\mathbf y_{\text{v}})$ 上的验证损失为 $V(\boldsymbol\lambda)=\|\mathbf X_{\text{v}}\mathbf w^\star(\boldsymbol\lambda)-\mathbf y_{\text{v}}\|^2$。
    1. 证明 $\mathbf w^\star$ 求解 $\mathbf g(\mathbf w,\boldsymbol\lambda)=(\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda))\,\mathbf w-\mathbf X^\top\mathbf y=\mathbf 0$，并利用 :eqref:`eq_mdl-implicit-grad` 推导 $\partial\mathbf w^\star/\partial\boldsymbol\lambda$。
    1. 证明 $\nabla_{\boldsymbol\lambda}V=-\mathbf a\odot\mathbf w^\star$，其中 $\mathbf a$ 求解一个系数矩阵为 $\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda)$ 的线性方程组，并给出其右端项。对 $d$ 个惩罚项，经由 $\partial\mathbf w^\star/\partial\boldsymbol\lambda$ 的前向路线需要多少次线性求解？伴随路线又需要多少次？
    1. 在包含 $50$ 个训练样本、$50$ 个验证样本和 $d=10$ 个特征的随机数据上用 NumPy 实现 $V$ 与伴随梯度。用 $V$ 的中心差分核对梯度。

    *改编自 Alan Edelman 与 Steven G. Johnson，[《面向机器学习及更广领域的矩阵微积分》习题集 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf)，MIT 18.S096，IAP 2023，第 1 题。*

<!--en:00f5d7af-->
1. [code] **Hessian–向量积**。● :numref:`subsec_mdl-cost-asymmetry` 中在 $n=200$ 的输入 `xs0` 处求值的函数 $f(\mathbf x)=\bigl(\sum_j x_j^2\bigr)^2$ 仅由加法与乘法构成，因此 `Dual` 和 `Var` 都能求值它。
    1. 推导 $f$ 的梯度 $\nabla f$ 与 Hessian 矩阵 $\mathbf H$，并以不构造 $\mathbf H$ 的形式写出 $\mathbf H\mathbf v$。
    1. 抽取随机方向 $\mathbf v$，将每个输入 $x_j$ 包装为 `Var(Dual(x_j, v_j))`，并运行 `backprop`。证明所得伴随量的实部构成 $\nabla f$，$\varepsilon$ 部分构成 $\mathbf H\mathbf v$，并将两者与 (a) 以及 :numref:`subsec_mdl-hvp` 中应用于同一 $f$ 的 Hessian–向量积进行对比。反向闭包中的哪些运算在以对偶数算术运行？为什么这使该计算在 :eqref:`eq_mdl-hvp` 的意义下成为前向套反向？
    1. 改为将磁带嵌套在自身中：将每个输入包装为 `Var(Var(x_j))` 并运行 `backprop`，此时伴随量是 `Var` 对象。用它们构成 $\sum_j(\nabla f)_jv_j$ 并对其运行 `backprop`，通过反向套反向得到 $\mathbf H\mathbf v$。统计每种方法创建的 `Var` 对象数量（例如在 `Var.__init__` 中加计数器），并将两者与单次普通梯度的计数比较。哪种方法记录了反向传播过程？这在内存上付出了什么代价？
   :exlabel:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product`

<!--en:f3e2a5f3-->
1. [code] **磁带上的检查点**。● 设 $x_k=x_{k-1}-0.01\,x_{k-1}^2$（$k=1,\ldots,T$），取 $T=400$、$x_0=1$，求 $x_T$ 关于 $x_0$ 的导数。`Var` 没有减法，因此每一步记为 `x + (-0.01) * x * x`。
    1. 用普通 `backprop` 将该链记录到磁带上，统计反向扫描开始时磁带持有的节点数。
    1. `backprop` 以 $1$ 作为输出伴随量的种子。将其推广以接受任意种子。证明：从表示 $x_i$ 的新叶节点出发记录片段 $x_i\mapsto x_j$，并以 $\partial x_T/\partial x_j$ 为种子从 $x_j$ 运行推广后的 `backprop`，会在该叶节点的伴随量中返回 $\partial x_T/\partial x_i$。
    1. 实现 :numref:`fig_mdl-cal-checkpointing` 中段长为 $s$ 步的调度：先用普通浮点数前向传播并保存 $x_0,x_s,x_{2s},\ldots$，再反向逐段从最后一段到第一段重新记录并应用 (b)。验证结果与 (a) 的梯度一致。
    1. 对 $s\in\{1,5,10,20,100,400\}$，报告保存的检查点数、最大磁带步数以及步骤 $x\mapsto x-0.01x^2$ 的总求值次数（含首次前向传播）。验证 :eqref:`eq_mdl-ad-checkpoint-memory` 中的内存 $T/s+s$（即 $401,85,50,40,104,401$）及其极小值点 $s=\sqrt T=20$。在 $T=100$ 与 $T=1600$ 上对满足 $s\le800$ 的 $T$ 的因子重复该扫描（单段 $1600$ 步会超过 `backprop` 中 Python 的默认递归深度限制）。最优 $s$ 如何随 $T$ 标度？最优调度总共需要多少次步骤求值？

<!--en:6fe9c6e5-->
1. [extended] **平衡层**。●● 深度平衡层 :cite:`Bai.Kolter.Koltun.2019` 输出不动点

   $$\mathbf z^\star=\tanh(\mathbf W\mathbf z^\star+\mathbf c),$$

   其中 $\mathbf c$ 取决于层的输入。设损失为 $\ell=\tfrac12\|\mathbf z^\star-\mathbf y\|^2$，并记 $\mathbf D=\operatorname{diag}\bigl(1-(z^\star_1)^2,\ldots,1-(z^\star_d)^2\bigr)$ 为 $\tanh$ 在不动点处的导数。
    1. 证明当 $\|\mathbf W\|_2<1$ 时映射 $\mathbf z\mapsto\tanh(\mathbf W\mathbf z+\mathbf c)$ 是压缩映射，从而不动点存在且唯一，且 $\mathbf I-\mathbf D\mathbf W$ 可逆。利用 :eqref:`eq_mdl-implicit-grad` 推导 $\nabla_{\mathbf W}\ell$，证明它等于 $(\mathbf D\mathbf a)(\mathbf z^\star)^\top$，其中伴随量 $\mathbf a$ 求解 $(\mathbf I-\mathbf D\mathbf W)^\top\mathbf a=\mathbf z^\star-\mathbf y$。
    1. 取 $d=20$、标准正态矩阵 $\mathbf G\in\mathbb R^{d\times d}$、$\mathbf S=\mathbf G+\mathbf G^\top$，以及 $\mathbf W=\rho\,\mathbf S/\|\mathbf S\|_2$（$\rho\in\{0.5,0.9,0.99\}$），并从 $\mathcal N(0,0.1^2)$ 独立抽取 $\mathbf c$ 与 $\mathbf y$ 的各分量。在 NumPy 中用不动点迭代求 $\mathbf z^\star$，并用一次线性求解计算 (a) 中的梯度。用 $\ell$ 的中心差分核对其中若干元素。
    1. 展开微分从 $\mathbf z_0=\mathbf 0$ 运行 $K$ 步迭代并对全部步骤反向传播。手写这一反向扫描（每步迭代一次 VJP）。将展开梯度相对于 (b) 中梯度的误差以及前向误差 $\|\mathbf z_K-\mathbf z^\star\|$ 随 $K$ 的变化绘于同图。比较两种误差的衰减速率与 $\mathbf D\mathbf W$ 的谱半径。随着 $K$ 增大，两种误差之比如何表现？为什么？两种梯度的内存如何随 $K$ 标度？
    1. 将线性求解替换为从 $\mathbf a=\mathbf 0$ 出发的 $m$ 步迭代 $\mathbf a\leftarrow(\mathbf z^\star-\mathbf y)+(\mathbf D\mathbf W)^\top\mathbf a$，这一截断 Neumann 级数被 :citet:`Geng.Zhang.Bai.ea.2021` 用作*幻影梯度*（phantom gradient）。证明该截断伴随量给出的梯度与从 $\mathbf z^\star$ 出发做 $m$ 步迭代再反向传播得到的梯度相同。对每个 $\rho$ 绘制截断梯度与精确梯度之间的余弦相似度随 $m$ 的变化。当 $m=1$ 时无需线性求解，这正是 :citet:`Fung.Heaton.Li.ea.2022` 的无雅可比反向传播（Jacobian-free backpropagation）。它仍然是 $\ell$ 的下降方向吗？

<!--en:0fb82e53-->
1. [code] **单次前向传播求二阶导数**。引入满足 $\varepsilon^3=0$（但 $\varepsilon^2\neq0$）的 $\varepsilon$，并将 $a+b\varepsilon+c\varepsilon^2$ 记为三元组 $(a,b,c)$。
    1. 推导乘积 $(a,b,c)(a',b',c')=(aa',\ ab'+ba',\ ac'+bb'+ca')$，并证明对解析函数 $\varphi$，有 $\varphi(a+b\varepsilon+c\varepsilon^2)=\varphi(a)+\varphi'(a)\,b\,\varepsilon+\bigl(\varphi'(a)\,c+\tfrac12\varphi''(a)\,b^2\bigr)\varepsilon^2$。
    1. 实现带有 `__add__`、`__mul__`、`sin` 和 `exp` 的 `Dual2`，并在 $(1.3,1,0)$ 上求值 $f(x)=\sin(x^2)+e^x$。证明结果为 $(f(1.3),\ f'(1.3),\ \tfrac12f''(1.3))$，并将 $f''(1.3)\approx-3.2806$ 与手算公式 $f''(x)=2\cos x^2-4x^2\sin x^2+e^x$ 核对。
    1. 对于以方向 $\mathbf v$ 为输入种子的 $\ell:\mathbb R^n\to\mathbb R$，$\varepsilon^2$ 部分返回什么？（答案：$\tfrac12\mathbf v^\top\mathbf H\mathbf v$，一个标量。）通过极化恒等式需要多少次这样的扫描才能得到向量 $\mathbf H\mathbf v$？与单次前向套反向扫描相比如何？
    1. 将 $\varepsilon$ 写成一个满足 $\varepsilon^3=\mathbf 0$ 的 $3\times3$ 矩阵，并用矩阵乘法验证 (a) 中的乘积。

<!--en:d09b7bf1-->
[讨论](https://d2l.discourse.group/t/36827)

<!--en:7cb316d6-->
自动微分<br>**对偶数与前向模式 · 反向模式与磁带 · 参数梯度 · 检查点 · HVP · 隐式微分**

<!--en:bbc05a5a-->
::: {.slide title="12 天对比 30 毫秒：10⁸ 参数的鸿沟"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:651d8fa2-->
- **有限差分（$10^8$ 次扫描）**：按每次扫描 10 ms 逐一微调 $10^8$ 个参数，每步耗时约 11.6 天。

<!--en:c0a65159-->
- **反向模式自动微分（1 次扫描）**：在约 3 次前向传播的时间（约 30 ms）内返回全部 $10^8$ 个精确偏导数。

<!--en:ae40f438-->
- **$\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$ 的列与行**：前向模式每次扫描传播 1 个输入列；反向模式传播 1 个输出行。

<!--en:2610faa3-->
::: {.slide title="对偶数：用代数方式截断泰勒级数"}

<!--en:332313f5-->
[前向模式代数]{.kicker}

<!--en:4f28132f-->
- **对偶算术（$a + b\varepsilon$ 且 $\varepsilon^2 = 0$）**：$(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon$ 自动编码了乘积法则。

<!--en:6b04d306-->
- **在 $x = 3$ 处的精确幂次**：$(3 + \varepsilon)^2 = 9 + 6\varepsilon$ 与 $(3 + \varepsilon)^3 = 27 + 27\varepsilon$，零步长误差。

<!--en:f06cbc23-->
- **$2 \times 2$ 矩阵同构**：$a + b\varepsilon \leftrightarrow \left(\begin{smallmatrix}a & b \\ 0 & a\end{smallmatrix}\right)$。

<!--en:8c27ac44-->
::: {.slide title="证明对偶求值返回精确导数"}

<!--en:9dbe3b2b-->
[结构归纳]{.kicker}

<!--en:095e02f6-->
- **重载原语**：定义 $\varphi(a + b\varepsilon) = \varphi(a) + \varphi'(a)b\varepsilon$ 确保对任意复合程序均有 $f(x + 1\varepsilon) = f(x) + f'(x)\varepsilon$。

<!--en:41439316-->
- **结构归纳证明**：基础情形（$c + 0\varepsilon$、$x + 1\varepsilon$）与归纳步骤（$+$、$\times$、$\varphi \circ g$）穿过循环与分支仍保持所执行路径的精确导数。

<!--en:ef769299-->
::: {.slide title="用运算符重载实现对偶数"}

<!--en:19b3043c-->
[前向模式引擎]{.kicker}

<!--en:b58b88bd-->
在 Python 中，一个简短的 `Dual(a, b)` 类重载了 `+`、`*`、`sin`、`exp` 和 `log`，并排传播数值 `a` 与切向量 `b`（$\dot{v}$）。在 `Dual(1.3, 1.0)` 上求值 $f(x) = \sin(x^2) + e^x$ 可在一次调用中同时返回 $f(1.3)$ 与 $f'(1.3) = 2x\cos(x^2) + e^x$：

<!--en:76955e2d-->
函数值 $4.6622$ 与导数 $3.360101$ 在打印出的每一位数字上都与解析公式吻合，且无需调节步长。

<!--en:fb520941-->
::: {.slide title="对数求和指数上的前向模式：每个输入一次扫描"}

<!--en:c192c596-->
[O(n) 瓶颈]{.kicker}

<!--en:4786f646-->
- **每次运行仅得一个偏导数**：用 `Dual(x_j, 1.0)` 为输入 $j$ 播种仅提取 $\partial\ell/\partial x_j = p_j$，对 $n$ 个输入需要 $n$ 次扫描。

<!--en:0e36160e-->
::: {.slide title="雅可比–向量积（JVP）与向量切向量"}

<!--en:a9290b1c-->
[列与算术量]{.kicker}

<!--en:40fe3780-->
- **方向 JVP**：用 $\mathbf{x} + \mathbf{v}\varepsilon$ 为输入播种，一次扫描即可求值 $\mathbf{f}(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$。

<!--en:549b80fc-->
- **向量切向量的幻觉**：传入长度为 $n$ 的数组切向量 $\mathbf{I}_n$ 虽只做一次 Python 调用，但在每个原语运算上仍执行相同的 $O(n)$ 向量算术。

<!--en:a7b8faee-->
::: {.slide title="两种结合顺序：JVP（右）与 VJP（左）"}

<!--en:6eb31bba-->
[复杂度规则]{.kicker}

<!--en:2a8139a2-->
- **绝不显式构造中间雅可比矩阵**：自动微分引擎将种子向量逐步乘过 $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$，要么前向（$\mathbf{J}\mathbf{v} = \mathbf{J}_K(\cdots(\mathbf{J}_1\mathbf{v}))$），要么反向：
  $$\mathbf{u}^\top\mathbf{J} = \bigl((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1}\cdots\bigr)\mathbf{J}_1$$

<!--en:6452ac3f-->
- **匹配 $\mathbf{J} \in \mathbb{R}^{m \times n}$ 较短的一边**：
  - **前向模式**：每个输入方向 $1$ 次扫描（完整 $\mathbf{J}$ 需 $n$ 次扫描；适合 $n \ll m$）。
  - **反向模式**：每个输出方向 $1$ 次扫描（完整 $\mathbf{J}$ 需 $m$ 次扫描；对标量损失 $m = 1$，**一次扫描**即得完整梯度）。

<!--en:1d7d183c-->
::: {.slide title="为什么反向模式需要磁带（Wengert 列表）"}

<!--en:b5685e3f-->
[执行不对称性]{.kicker}

<!--en:2ee9baee-->
- **切向量（$\dot{v}$）与伴随量（$\bar{v}$）**：
  - 切向量 $\dot{v} = \frac{\mathrm{d}v}{\mathrm{d}x}$ 仅依赖于 $v$ **之前**的运算，随数值一起向前流动而无需存储历史。
  - 伴随量 $\bar{v} = \frac{\mathrm{d}\ell}{\mathrm{d}v}$ 依赖于 $v$ **之后**的所有消费者（$\bar{v} = \sum_c \bar{c}\frac{\partial c}{\partial v}$），逆着执行流向后传播。

<!--en:71f2c2b4-->
- **两阶段执行（Wengert, 1964；Linnainmaa, 1970）**：反向模式必须先向前运行程序并将每个运算及中间值记录到**磁带**（tape）上，再从 $\bar{\ell} = 1$ 出发按逆拓扑顺序回放磁带。

<!--en:147356e1-->
::: {.slide title="剖析 40 行反向模式磁带引擎"}

<!--en:4676a2d3-->
[反向模式引擎]{.kicker}

<!--en:cc945a28-->
- **1. DAG 节点（`Var`）**：存储 `.value`、`.grad`（初始化为 `0.0`）、`._parents` 与 `._backward(g)`。

<!--en:56ae4a61-->
- **2. 局部 VJP 闭包**：加法向两个父节点各加上 `g`；乘法将 `g` 乘以*另一个*父节点的前向 `.value`。

<!--en:46eb9ca7-->
- **3. 后序拓扑排序**：从 `node.grad = 1.0` 开始按 `reversed(order)` 回放，确保在运行 `v._backward(v.grad)` 之前已累积完所有子节点伴随量。

<!--en:6ad7674e-->
::: {.slide title="手算追踪菱形磁带：为何 += 不可或缺"}

<!--en:96013fee-->
[多消费者节点]{.kicker}

<!--en:dff78b7e-->
- **$y = (uv + u)^2$ 在 $(2, -3)$ 处的前向磁带**：记录 $t = uv = -6$、$r = t + u = -4$ 与 $y = r \cdot r = 16$。

<!--en:373f8058-->
- **从 $\bar{y} = 1$ 开始的反向扫描**：
  - 节点 $r$ 同时喂给 $y = r \cdot r$ 的**两个**因子，因此 $\bar{r} = \bar{y}r + \bar{y}r = -4 + (-4) = -8$，且 $\bar{t} = \bar{r}(1) = -8$。
  - 输入 $u$ 同时喂给 $r = t+u$ 与 $t = uv$ **两者**，因此 $\bar{u} = \bar{r}(1) + \bar{t}(v) = -8 + (-8)(-3) = 16$，而 $\bar{v} = \bar{t}(u) = -16$。

<!--en:0da59514-->
- **为何必须用 `+=`**：在扇出节点 $r$ 和 $u$ 处若用 `=` 覆写，就会丢掉并行路径。

<!--en:74423e35-->
::: {.slide title="玩具磁带与生产框架自动微分对比"}

<!--en:f989df99-->
[代码验证]{.kicker}

<!--en:5d0bb75e-->
我们的 40 行 `Var` 磁带与生产级框架自动微分（将 `Var` 扩展至张量 VJP）均返回 $\partial y/\partial u = 16$ 与 $\partial y/\partial v = -16$：

<!--en:1e6d563a-->
::: {.slide title="为何参数梯度耗时约 3 次前向传播"}

<!--en:37a84155-->
[算术预算]{.kicker}

<!--en:525f526d-->
- **每层三次矩阵乘法（$\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$）**：
  1. 前向传播：$\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$（$d_k d_{k-1}$ 次乘法，保存 $\mathbf{h}_{k-1}$）。
  2. 权重梯度：$\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k\mathbf{h}_{k-1}^\top$（$d_k d_{k-1}$ 次乘法）。
  3. 伴随量下传：$\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top\bar{\mathbf{h}}_k$（$d_k d_{k-1}$ 次乘法）。

<!--en:b99048fe-->
- **总代价**：单次前向传播的 $3\times$（落在 Baur–Strassen 的 $3\text{--}5\times$ 界内）。

<!--en:6c3ac6bf-->
::: {.slide title="实测运算量差距：80,200 对比 802"}

<!--en:a55ebaca-->
[经验基准]{.kicker}

<!--en:80cf68d6-->
- **基准 $f(\mathbf{x}) = (\sum_{j=1}^{200} x_j^2)^2$（$2n+1 = 401$ 次运算）**：前向模式需 $200 \times 401 = 80{,}200$ 次运算；反向模式仅需 $2 \times 401 = 802$ 次运算（$100\times$ 加速）。

<!--en:4f0b3537-->
::: {.slide title="内存瓶颈与激活检查点"}

<!--en:c67bfd6a-->
[内存–计算权衡]{.kicker}

<!--en:8d42df11-->
- **为何反向模式受内存制约**：$T$ 步计算会将全部 $T$ 个中间激活值保存在磁带上，直到反向扫描消费它们。

<!--en:dd199fef-->
- **每 $s$ 步保存检查点（Chen et al., 2016）**：前向传播期间仅保存 $T/s$ 个检查点；反向扫描期间从检查点将每段长度为 $s$ 的片段重算到大小为 $s$ 的局部磁带上。

<!--en:ce0e78af-->
- **最优段长 $s^\star = \sqrt{T}$**：峰值内存为
  $$M(s) = \frac{T}{s} + s \ge 2\sqrt{T}$$
  当 $T = 400$（$s^\star = 20$）时，峰值内存骤降 $10\times$（$401 \to 40$），代价仅是**一次额外的前向传播**。

<!--en:8ef60dce-->
::: {.slide title="可组合原语：框架中的 JVP 与 VJP" only="pytorch,tensorflow,jax"}

<!--en:3c39c8b8-->
[框架 API]{.kicker}

<!--en:77f637f8-->
现代框架将前向模式 `jvp`（$\mathbf{J}\mathbf{v}$）与反向模式 `vjp`（$\mathbf{u}^\top\mathbf{J}$）这两种线性算子作为可组合的高阶变换暴露出来。在 $(0.5, 0.5)^\top$ 处以 $\mathbf{v} = \mathbf{u} = (1, 2)^\top$ 对 $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ 求值：

<!--en:4be003e2-->
$\mathbf{J}\mathbf{v} = (2.7552, 2.5)^\top$ 与 $\mathbf{u}^\top\mathbf{J} = (2.0, 2.8776)$ 都只需单次扫描，且从不分配 $m \times n$ 矩阵。仅当 $\min(m, n)$ 很小或需要 $\det \mathbf{J}$（如归一化流）时，才应显式构造稠密雅可比矩阵 $\mathbf{J}$。

<!--en:f154ddaf-->
::: {.slide title="可组合原语：框架中的 JVP 与 VJP" only="mxnet"}

<!--en:3c39c8b8-2-->
[框架 API]{.kicker}

<!--en:176a8091-->
前向模式给出 $\mathbf{J}\mathbf{v}$，反向模式给出 $\mathbf{u}^\top\mathbf{J}$。在 $(0.5, 0.5)^\top$ 处以 $\mathbf{v} = \mathbf{u} = (1, 2)^\top$ 对 $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ 求值：

<!--en:2da4ced5-->
MXNet 的自动微分仅支持反向模式。本选项卡通过两次 VJP（每行一次）构建 $\mathbf{J}$，再将其乘以 $\mathbf{v}$；在 $2\times2$ 映射上，这并不比两次 JVP 更贵。仅当 $\min(m, n)$ 很小或需要 $\det \mathbf{J}$（如归一化流）时，才应显式构造稠密雅可比矩阵 $\mathbf{J}$。

<!--en:7e9d2325-->
::: {.slide title="不构造 H 的 Hessian–向量积（HVP）"}

<!--en:5591a93f-->
[二阶自动微分]{.kicker}

<!--en:2ef33b9a-->
- **避开 4 TB 的 Hessian 矩阵（$n = 10^6$）**：二阶方法只需要 $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}(\mathbf{x})\mathbf{v} = \left.\frac{d}{dt}\nabla\ell(\mathbf{x} + t\mathbf{v})\right|_{t=0}$。

<!--en:2a7f9002-->
- **Pearlmutter 的前向套反向技巧**：对反向模式梯度运行一次前向模式 JVP（以切向量 $\mathbf{v}$ 播种），即可在 $O(n)$ 时间与内存内算出 $\mathbf{H}\mathbf{v}$，无需记录第二条磁带。

<!--en:85b08e80-->
::: {.slide title="在对数求和指数上验证前向套反向 HVP" only="pytorch,tensorflow,jax"}

<!--en:f5176dd2-->
[闭式检验]{.kicker}

<!--en:8f7befdf-->
对于对数求和指数 $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$，梯度为 $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$，Hessian 矩阵为 $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$，因此 $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ 仅需 $3n$ 次标量乘法：

<!--en:3a726c4f-->
在 $\mathbf{x} = (1, -0.5, 2)^\top$ 与 $\mathbf{v} = (1, 0.5, -1)^\top$ 处，前向套反向返回 $(0.3571, 0.0514, -0.4085)^\top$，无需构造 $3 \times 3$ 矩阵即可与 $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ 逐位吻合。

<!--en:78e43d13-->
::: {.slide title="在对数求和指数上验证 HVP" only="mxnet"}

<!--en:f5176dd2-2-->
[闭式检验]{.kicker}

<!--en:8f7befdf-2-->
对于对数求和指数 $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$，梯度为 $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$，Hessian 矩阵为 $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$，因此 $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ 仅需 $3n$ 次标量乘法：

<!--en:b6f0d506-->
MXNet 缺少前向模式，且其二阶自动微分不支持 `exp`。因此本选项卡在 float64 下以步长 $h=10^{-4}$ 对反向模式梯度做中心差分来求值 $\mathbf{H}\mathbf{v}$：在 $\mathbf{x} = (1, -0.5, 2)^\top$ 与 $\mathbf{v} = (1, 0.5, -1)^\top$ 处返回 $(0.3571, 0.0514, -0.4085)^\top$，无需构造 $3 \times 3$ 矩阵即与 $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ 吻合。

<!--en:8d284edf-->
::: {.slide title="穿过迭代求解器的隐式微分"}

<!--en:e6863620-->
[隐函数定理]{.kicker}

<!--en:fc9c9162-->
- **平衡层（$\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta}) = \mathbf{0}$）**：在根处求导给出 $\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^{-1}\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$，仅需 $O(1)$ 内存（无需展开求解器磁带）。

<!--en:9cd03012-->
- **一次伴随线性求解**：为 $\mathbf{a} \in \mathbb{R}^d$ 求解一次 $\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^\top\mathbf{a} = \mathbf{u}$，然后计算 $\mathbf{u}^\top\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$。

<!--en:0a39f007-->
::: {.slide title="隐式梯度对比展开 20 步牛顿法"}

<!--en:c43b303c-->
[与求解器无关的梯度]{.kicker}

<!--en:4d2a6e25-->
在 $\theta = 0.3$ 处的非线性 $2 \times 2$ 方程组 $g_1(x, \theta) = x_1^2 + \theta x_2 - 2 = 0$、$g_2(x, \theta) = x_1 x_2 + \theta - 1 = 0$ 上，在收敛根 $\mathbf{x}^\star$ 处求解一次 $-\bigl(\frac{\partial \mathbf{g}}{\partial \mathbf{x}}\bigr)^{-1}\frac{\partial \mathbf{g}}{\partial \theta}$，与 20 步牛顿求解器的中心差分在 8 位数字上一致：

<!--en:7063b21f-->
内存开销关于求解器步数 $K$ 为 $O(1)$，而且任何收敛到 $\mathbf{x}^\star$ 的求解器（牛顿法、Anderson 加速、不动点迭代）都会给出完全相同的隐式梯度。

<!--en:7bc07111-->
::: {.slide title="隐式微分的两种失效模式"}

<!--en:de8134d3-->
[边界条件]{.kicker}

<!--en:b8430f07-->
- **1. 奇异雅可比矩阵（$\partial g/\partial x = 0$）**：在 $x^2 - \theta = 0$ 的 $\theta = 0$ 处，$1/(2x^\star)$ 除以零。

<!--en:b573b9d4-->
- **2. 未收敛的求解器（$\tilde{x}_k \not\to x^\star$）**：在 $\theta = 4$ 的 $k = 1$ 步处，隐式公式（$0.20$）与展开求解器（$0.50$）都偏离 $0.25$，直到 $k \ge 3$。

<!--en:7ad5fa4d-->
::: {.slide title="自动微分无法修复的问题：病态乘积"}

<!--en:9b2d7c33-->
[架构展望]{.kicker}

<!--en:eedf1d6a-->
- **对消失数值的精确求值**：若 50 层每层都将激活缩小为 $0.5\times$，反向模式自动微分能迅速而精确地算出 $0.5^{50} \approx 8.9 \times 10^{-16}$，但训练仍会停滞。

<!--en:d0f98d52-->
- **架构补救措施**：要让 $\mathbf{J}_K \cdots \mathbf{J}_1$ 的奇异值保持在 $1$ 附近，需要 Xavier/He 初始化、LayerNorm/BatchNorm 以及残差跳跃连接。

<!--en:6ba822ce-->
::: {.slide title="概念检验：自动微分"}

<!--en:b6d9a92f-->
[检验理解]{.kicker}

<!--en:2fa9c400-->
检验你对前向与反向模式、检查点及隐式微分的掌握：

<!--en:247cb8b0-->
1. **选择更廉价的模式**：假设编码器 $\mathbf{f} : \mathbb{R}^{3} \to \mathbb{R}^{1000}$ 将 3 个相机姿态参数映射为 1000 像素的渲染列，且我们需要其完整的 $1000 \times 3$ 雅可比矩阵 $\mathbf{J}$。前向模式与反向模式各需多少次扫描？

<!--en:b1d28632-->
2. **激活检查点预算**：一个深层循环网络展开 $T = 10{,}000$ 个时间步。普通反向模式需要保存多少个中间状态？最优单级检查点实现的最小峰值内存 $2\sqrt{T}$ 是多少？

<!--en:d1992386-->
3. **伴随隐式求解**：在带有 $d = 5000$ 个正则化惩罚 $\lambda_j$ 的岭回归 $\mathbf{w}^\star(\boldsymbol{\lambda})$ 中，直接计算 $\partial\mathbf{w}^\star/\partial\boldsymbol{\lambda}$ 需要 $5000$ 次线性求解。使用 VJP 伴随路线计算标量验证损失 $V(\mathbf{w}^\star(\boldsymbol{\lambda}))$ 关于全部 $5000$ 个惩罚项的梯度，需要多少次线性求解？

<!--en:27050d7c-->
::: {.slide title="概念检验：自动微分（续）"}

<!--en:b6d9a92f-2-->
[检验理解]{.kicker}

<!--en:557b98b6-->
**解答**：

<!--en:98a9757b-->
1. 此处 $n = 3 \ll m = 1000$：**前向模式仅需 $3$ 次 JVP 扫描**（每个输入列 $\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3$ 一次，且零磁带内存），而反向模式需要 $1000$ 次 VJP 扫描。

<!--en:25ded5b3-->
2. 普通反向模式存储全部 $10{,}000$ 个状态；每隔 $s^\star = \sqrt{10{,}000} = 100$ 步设置检查点，内存中至多保留 $T/s + s = 100 + 100 = 200$ 个状态（以一次额外前向传播换取 **$50\times$ 内存缩减**）。

<!--en:0bf63e8e-->
3. **仅需 $1$ 次线性求解**：为伴随向量 $\mathbf{a} \in \mathbb{R}^{5000}$ 求解一次 $(\partial\mathbf{g}/\partial\mathbf{w})^\top \mathbf{a} = \nabla_{\mathbf{w}} V$，即可通过 $-\mathbf{a}^\top(\partial\mathbf{g}/\partial\boldsymbol{\lambda})$ 得出全部 $5000$ 个超参数导数。

<!--en:f38cfc42-->
::: {.slide title="小结：自动微分的模式与开销"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:060e1ce6-->
| 方法 / 技术 | 数学机制 | 复杂度与内存特征 |

<!--en:93e98a4f-->
| **前向模式（JVP）** | 对偶数 $f(\mathbf{x}+\mathbf{v}\varepsilon) = f(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$（$\varepsilon^2=0$） | 每个输入种子 $1$ 次扫描（$\mathbb{R}^n \to \mathbb{R}^m$ 需 $n$ 次）；$O(1)$ 额外内存 |

<!--en:7d67e925-->
| **反向模式（VJP）** | 前向磁带 + 反向扫描 $\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$ | 每个输出种子 $1$ 次扫描（标量损失 $1$ 次，$\sim 3\times$ 前向 FLOP）；$O(T)$ 磁带内存 |

<!--en:8ee8d5ac-->
| **层权重梯度** | $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k \mathbf{h}_{k-1}^\top$，$\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top \bar{\mathbf{h}}_k$ | $2 d_k d_{k-1}$ 次反向乘法对比 $1 d_k d_{k-1}$ 次前向乘法 |

<!--en:644e5d60-->
| **梯度检查点** | 每 $s$ 步保存一次；重算长度为 $s$ 的片段 | 在 $s = \sqrt{T}$ 时将磁带内存从 $T$ 降至 $T/s + s = 2\sqrt{T}$（+1 次前向传播） |

<!--en:4107acde-->
| **前向套反向 HVP** | $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}\mathbf{v} = \frac{d}{dt}\nabla\ell(\mathbf{x}+t\mathbf{v})\big|_{t=0}$ | 无需 $O(n^2)$ Hessian 存储，以 $O(1)$ 次扫描求精确 Hessian–向量积 |

<!--en:4e8aa0fe-->
| **隐式微分** | $\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta})=\mathbf{0}$ $\Rightarrow$ $(\frac{\partial\mathbf{g}}{\partial\mathbf{x}})^\top\mathbf{a} = \mathbf{u}$，$\nabla_{\boldsymbol{\theta}}\ell = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ | 以 $1$ 次线性求解与 $O(1)$ 内存对收敛根求导 |
