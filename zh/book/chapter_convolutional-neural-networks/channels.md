<!--en:d4c58907-->
# 多输入多输出通道

<!--en:7ff92f27-->
到目前为止，前文的卷积都是将单个二维网格映射到单个二维网格。真实图像与隐藏表示在输入和输出两侧都具有多个*通道*（channel）：一张 RGB 照片是形状为 $3 \times h \times w$ 的张量（要检测亮度相同的红绿边界，就必须跨通道比较），而隐藏层会并行提取数十甚至数百张不同的特征图。

<!--en:117785bc-->
如 :numref:`sec_why-conv` 所推导的，具有 $c_\textrm{i}$ 个输入通道和 $c_\textrm{o}$ 个输出通道的卷积层为每个输出通道维护一个 $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ 的卷积核，跨所有输入通道做互相关并求和。本节我们实现多通道卷积，核算受乘积 $c_\textrm{i} c_\textrm{o}$ 支配的参数量、浮点运算量（FLOP）与激活内存开销，并介绍 $1 \times 1$ 瓶颈卷积。

<!--en:c36b8301-->
## 多输入通道

<!--en:df7b8e0b-->
先看输入一侧。当输入包含 $c_\textrm{i}$ 个通道时，卷积核必须为每个输入通道提供一个 $k_\textrm{h}\times k_\textrm{w}$ 的滤波器，构成形状为 $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$ 的三阶卷积核张量。我们对每个输入通道 $\mathbf{X}_c$ 与其对应的卷积核切片 $\mathbf{K}_c$ 做二维互相关运算（:numref:`sec_conv_layer`，由 `corr2d` 计算），再将这 $c_\textrm{i}$ 张中间网格相加：

<!--en:acfd3e45-->
由此，所得二维输出的每个元素都是同一空间窗口在所有输入通道上的加权和，汇总了 $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ 个标量乘积。:numref:`fig_conv_multi_in` 展示了两个输入通道时的计算过程，其中阴影左上角输出元素等于 $(1\times1+2\times2+4\times3+5\times4)+(0\times0+1\times1+3\times2+4\times3)=56$。

<!--en:9bf57c84-->
![双输入通道的互相关运算：先对每个通道分别做互相关，再求和。](../img/conv-multi-in.svg)

<!--en:2cb504fd-->
跨通道求和正是让卷积核能够比较不同通道信息（如颜色）的关键。考虑一个红色通道权重为 $+1$、绿色通道权重为 $-1$ 的 $1\times 1$ 卷积核：它在每个像素处计算红减绿，在红色区域输出正值，在绿色区域输出负值，在任意亮度的中性灰区域输出零。只要相邻像素间符号翻转，就标示着红色区域与绿色区域的交界——即便两者亮度完全相同，灰度亮度滤波器完全看不出边缘，它也能清晰检出。

<!--en:28706580-->
多输入互相关的实现直接把公式译成 Python 代码：对每个通道调用一次 `corr2d`，再将结果求和。

<!--en:c6e41198-->
我们在 :numref:`fig_conv_multi_in` 的输入与卷积核张量上验证该实现；左上角输出元素应为 56。

<!--en:cbcc9b57-->
## 多输出通道

<!--en:f137bf78-->
无论读取多少个输入通道，单个多输入卷积核只能生成一张二维*特征图*（:numref:`subsec_why-conv-channels`）。为了同时提取 $c_\textrm{o}$ 张不同的特征图，卷积层维护 $c_\textrm{o}$ 个这样的卷积核，每个形状为 $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$。将它们沿新轴堆叠，就得到形状为 $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$ 的四阶卷积核张量，其中第 $o$ 个输出通道由下式给出

<!--en:2c0b4ddd-->
注意，每个输出通道都通过各自独立的 $k_\textrm{h}\times k_\textrm{w}$ 切片 $\mathbf{K}_{o,c}$ 与*每一个*输入通道相连；这种稠密的全对全通道连接正是卷积层计算开销的主要来源。为每个输出通道加上标量偏置 $u_o$，即恢复 :numref:`sec_why-conv` 中推导的多通道卷积层。在典型的 CNN 架构中，随着步幅或汇聚缩小空间分辨率，通道数逐步增加，以精细空间布局换取每个位置上更丰富的联合特征描述。

<!--en:7cadb75c-->
Gluon 以通道在前的布局将卷积核存为 $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$。

<!--en:c92f279b-->
PyTorch 以通道在前的布局将卷积核存为 $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$。

<!--en:eda768f2-->
Keras 以通道在后的布局将卷积核存为 $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$。

<!--en:034fcca0-->
Flax 以通道在后的布局将卷积核存为 $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$。

<!--en:95ef245a-->
为了实现多输出通道互相关，我们遍历各个输出卷积核，对每个核调用 `corr2d_multi_in`，再将得到的特征图沿第 0 轴堆叠。

<!--en:09d93357-->
将 `K`、`K + 1` 和 `K + 2` 堆叠成一个含三个输出通道的卷积核张量，测试该函数。

<!--en:560c5457-->
将 `corr2d_multi_in_out` 应用于双通道输入 `X` 与堆叠后的 $3 \times 2 \times 2 \times 2$ 卷积核 `K`，得到形状为 $(3, 2, 2)$ 的三通道输出张量。

<!--en:51ee9067-->
第一个输出通道与之前的结果一致，因为它的卷积核就是原始的 `K`。第二个通道可以用心算验证：把每个卷积核权重加 1，会使每个输出元素增加其感受窗口内两个输入通道所有元素之和。左上角窗口的该元素之和为 20，因此第二个通道的左上角为 $56 + 20 = 76$。

<!--en:b34f2951-->
### 参数量与计算开销

<!--en:0c564b8d-->
增加通道能增强网络表达能力，但也会让内存和计算开销迅速攀升。计入每个输出通道的一个标量偏置，卷积层共包含

<!--en:8d9a71a1-->
个可学习参数。在网络靠近输入端处，这一数字很小：:numref:`sec_why-conv` 中将 3 个 RGB 通道映射到 64 个通道的 $3\times 3$ 层只有 1,792 个参数。然而到了网络深处，通道数变得很大：将 256 个通道映射到 256 个通道的 $3\times 3$ 层需要 589,824 个权重外加 256 个偏置。

<!--en:2827b201-->
再看计算开销：每个输出元素都需要为其输出通道中的每个权重执行一次乘加运算（共 $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ 次）。对于空间尺寸为 $h_\textrm{o}\times w_\textrm{o}$、含 $c_\textrm{o}$ 个输出通道的特征图，该层共执行

<!--en:4acec263-->
次乘加运算。作用于 $56\times 56$ 特征图时，这个 256 到 256 的卷积层处理单张图像就要执行 $56^2\cdot 589{,}824 \approx 1.8\times 10^9$ 次乘加。参数量与算术开销都随乘积 $c_\textrm{i} c_\textrm{o}$ 缩放，这意味着把每层宽度翻倍会让两者同时增至四倍。由于同一组权重在每个空间位置复用，算术开销还直接与输出面积 $h_\textrm{o} w_\textrm{o}$ 成正比。

<!--en:25258d98-->
训练期间还有第三项同样关键却常被忽视的资源开销：*激活内存*（activation memory）。为了在反向传播中计算梯度，框架必须保留每一层的输出激活值，每个训练样本需存储 $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ 个数值（:numref:`subsec_memory_during_training`）。与参数内存不同，激活内存在*最靠前*的层最大——尽管那里参数量极少，空间分辨率却最高。例如，生成 $224\times 224$ 输出的 3 到 64 通道层每个样本就必须缓存 $224^2\cdot 64 \approx 3.2\times 10^6$ 个激活值，几乎是其 1,792 个参数的两千倍。

<!--en:b8045b4b-->
## $1\times 1$ 卷积

<!--en:f9996044-->
乍看之下，$1\times 1$ 卷积（$k_\textrm{h} = k_\textrm{w} = 1$）似乎毫无意义：它的空间窗口只覆盖单个像素，无法检测边缘、角点或任何跨越相邻像素的模式。然而在存在多个通道时，它却能发挥极大作用，正如前面的红减绿颜色滤波器一样。在每个空间坐标 $(i, j)$ 处，$1\times 1$ 卷积用共享的 $c_\textrm{o}\times c_\textrm{i}$ 权重矩阵乘以 $c_\textrm{i}$ 维通道向量，得到 $c_\textrm{o}$ 维输出向量。换言之，它等价于一个在每个像素上独立执行、且权重跨所有空间位置共享的全连接层。:numref:`fig_conv_1x1` 展示了将 3 个输入通道映射为 2 个输出通道、同时保持高度和宽度不变的 $1\times 1$ 卷积。

<!--en:331016e1-->
![3 个输入通道、2 个输出通道的 $1\times 1$ 卷积。每个输出元素都是同一位置各输入元素的线性组合。](../img/conv-1x1.svg)

<!--en:18b53dd9-->
由于每个像素都施加完全相同的线性变换，我们可以用单次矩阵乘法计算整个 $1\times 1$ 卷积：将输入重塑为 $c_\textrm{i}\times hw$ 矩阵，左乘 $c_\textrm{o}\times c_\textrm{i}$ 卷积核矩阵，再把输出重塑回 $(c_\textrm{o}, h, w)$。

<!--en:acf19fca-->
我们在随机输入上验证这种矩阵乘法形式与 `corr2d_multi_in_out` 一致。

<!--en:cb5fbe75-->
不出所料，两种结果在浮点舍入误差范围内完全吻合。

<!--en:3bc0704b-->
为什么 $1\times 1$ 卷积在现代架构中无处不在？它的核心优势在于以极低成本调整通道维度，从而让昂贵的空间卷积在更窄的表示上运行。回到前面 256 到 256 通道的 $3\times 3$ 卷积层。与其直接在全部 256 个通道上施加 $3\times 3$ 卷积核，不如先用 $1\times 1$ 卷积将 256 个通道投影到 64 个通道，在这 64 个通道上执行 $3\times 3$ 卷积，再用第二个 $1\times 1$ 卷积扩展回 256 个通道。三层合计仅用 $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ 个权重，而非 $589{,}824$ 个，参数量和乘加运算量双双削减了约 $8.5\times$。这种*瓶颈*（bottleneck）结构把中间的空间混合限制在 64 维子空间内，像 ResNet（:numref:`sec_resnet`）这样的架构非常乐意做此权衡，以换取深得多的网络。在 $1\times 1$ 卷积之后接上激活函数，就相当于在每个像素上运行一个微型非线性 MLP :cite:`Lin.Chen.Yan.2013`；若没有非线性函数，连续的线性卷积只会坍缩成单个线性变换。

<!--en:83ff5562-->
还有两种架构机制通过限制哪些输入通道馈入每个输出通道来削减 $c_\textrm{i} c_\textrm{o}$ 因子：由 ResNeXt 普及的*分组卷积*（grouped convolution，:numref:`subsec_resnext`），以及支撑轻量级移动端模型的*深度可分离卷积*（depthwise-separable convolution，:numref:`sec_depthwise_separable`）。下一章构建依赖它们的架构时，我们将逐一介绍。

<!--en:83bd0b3f-->
注意，仅靠多通道并未改变一个基本性质：只要输入平移，卷积输出依然逐像素随之平移。在 :numref:`sec_pooling` 中，我们引入汇聚层来汇总局部邻域，并建立对微小空间平移的容错能力。

<!--en:30ac03ff-->
## 小结

<!--en:ecfa5438-->
为处理多通道输入，卷积层将每个输入通道与其专属空间卷积核做互相关并求和，使单个滤波器能够整合颜色等跨通道线索。为生成 $c_\textrm{o}$ 张输出特征图，该层将 $c_\textrm{o}$ 个这样的多输入卷积核堆叠为形状 $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$ 的张量，产生 $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ 个参数和 $h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ 次乘加运算（两者均正比于 $c_\textrm{i} c_\textrm{o}$），同时训练时每个样本还需存储 $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ 个激活值。$1\times 1$ 卷积在每个像素上充当共享全连接层，使网络架构能够混合通道并构造参数与计算高效的瓶颈结构。

<!--en:2294243a-->
## 练习

<!--en:4c55fece-->
1. **卷积的复合**。两层步幅为 1、无填充、中间无非线性激活的卷积层，其卷积核形状分别为 $c_\textrm{m} \times c_\textrm{i} \times k_1 \times k_1$ 和 $c_\textrm{o} \times c_\textrm{m} \times k_2 \times k_2$。
    1. 证明两者的复合等价于单层卷积，并给出该卷积核的形状。
    1. 比较这两层与单层卷积的权重数量。当中间宽度 $c_\textrm{m}$ 满足什么条件时，两层组合更省参数？
    1. 如 :numref:`sec_conv_layer` 所示，三层堆叠的单通道 $3 \times 3$ 卷积核具有 $7 \times 7$ 感受野。判断每个单通道 $7 \times 7$ 卷积核是否都能表示为三个 $3 \times 3$ 卷积核的复合，并论证你的答案。

<!--en:47dc79e1-->
1. **三种开销，三个层**。某面向 $224\times 224$ RGB 图像的网络以四层填充为 1 的 $3\times 3$ 卷积开篇：步幅 1 下 3 到 64 通道、步幅 2 下 64 到 128 通道、步幅 1 下 128 到 128 通道，以及步幅 2 下 128 到 256 通道。
    1. 给出每层的输出形状、权重数量、每张图像的乘加运算量，以及训练时为反向传播必须保留的输出值数量。
    1. 哪一层权重最多？哪一层乘加运算量最大？哪一层保留的输出值最多？解释为什么它们分别是不同的三层。
    1. 若将图像替换为 $448\times 448$，这三类开销中哪些会改变？各自按什么因子变化？

<!--en:4917601d-->
1. [code] **多通道 im2col**。将 :numref:`subsec_conv_matmul` 中的图像块矩阵推广到多输入和多输出通道。重新构建 :numref:`fig_conv_multi_in` 中的双通道 `X` 和 :numref:`subsec_multi-output-channels` 中的三输出通道 `K`（本节后面的代码单元覆盖了两者）。构造图像块矩阵，使其各行为按 $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ 顺序展平的输入图像块，并将 `K` 排列成行顺序一致的 $c_\textrm{i} k_\textrm{h} k_\textrm{w} \times c_\textrm{o}$ 卷积核矩阵。确认两者的乘积重排为输出形状后，精确复现 `corr2d_multi_in_out(X, K)`。

    *改编自 Simon Prince，[Understanding Deep Learning](https://udlbook.github.io/udlbook/)，习题 10.6 与 10.7。*

<!--en:23645f35-->
[讨论](https://d2l.discourse.group/t/69)

<!--en:b7d28c4f-->
[讨论](https://d2l.discourse.group/t/70)

<!--en:3df6a369-->
[讨论](https://d2l.discourse.group/t/273)

<!--en:d46791c7-->
[讨论](https://d2l.discourse.group/t/17998)

<!--en:adcd2a94-->
多输入多输出通道<br>**多通道卷积核 · 特征图 · 计算与内存缩放 · 1×1 瓶颈层**

<!--en:eb89328a-->
::: {.slide title="为什么视觉网络需要多通道张量"}

<!--en:0f618e37-->
[动机与二次方通道缩放墙]{.kicker}

<!--en:483bd06e-->
- **多通道输入（$c_\textrm{i}$）**：RGB 图像每像素含 3 通道；隐藏阶段并行维护 $64\text{--}512$ 张特征图（$c_\textrm{o}$）。

<!--en:a3b9493c-->
- **$c_\textrm{i} c_\textrm{o}$ 缩放墙**：因每个输出通道连接每个输入通道，单层 $256 \to 256$ 的 $3 \times 3$ 卷积在 $56 \times 56$ 上就需要 **$590{,}080$ 个参数**和 **$1.85 \times 10^9$ 次 MAC**。

<!--en:6263b39a-->
- **解法预告**：$1 \times 1$ 瓶颈投影可将两者双双削减 $8.5\times$。

<!--en:c449b1cb-->
::: {.slide title="多输入通道互相关"}

<!--en:ffdeab82-->
[每个输入通道配一张空间滤波切片，再求和]{.kicker}

<!--en:cafb904b-->
当输入 $\mathsf{X}$ 有 $c_\textrm{i}$ 个通道、形状为 $(c_\textrm{i}, n_\textrm{h}, n_\textrm{w})$ 时，单个输出通道的卷积核 $\mathsf{K}$ 形状必为 $(c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$。对每个通道 $\mathbf{X}_c$ 与其切片 $\mathbf{K}_c$ 做互相关，再对所有 $c_\textrm{i}$ 个通道求和：

<!--en:d23a6827-->
- **每输出像素标量乘积数**：每个元素 $[\mathbf{Y}]_{i,j}$ 跨空间与通道汇总 $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ 个乘积。

<!--en:c4a50dc7-->
- **阴影左上输出 $(0,0)$（$c_\textrm{i}=2$）**：
  - 通道 0：$0{\cdot}0 + 1{\cdot}1 + 3{\cdot}2 + 4{\cdot}3 = 19$。
  - 通道 1：$1{\cdot}1 + 2{\cdot}2 + 4{\cdot}3 + 5{\cdot}4 = 37$。
  - 求和：$19 + 37 = 56$。

<!--en:3fe01a6f-->
::: {.slide title="跨通道求和如何检测颜色拮抗"}

<!--en:aba6d6f4-->
[为什么单靠空间滤波看不见等亮度边缘]{.kicker}

<!--en:0e97af97-->
- **拮抗色加权**：红通道权重 $+1$ 配绿通道权重 $-1$，在红色处输出 $+1$、绿色处输出 $-1$、任意亮度中性灰处输出 $0$。

<!--en:f30c84ce-->
- **等亮度边缘**：可检出灰度亮度完全平坦的红绿交界。

<!--en:c84b01ea-->
::: {.slide title="用代码实现多输入互相关"}

<!--en:486329f7-->
[沿通道轴累加二维互相关]{.kicker}

<!--en:723cfe5e-->
在 Python 中，`corr2d_multi_in` 将 `X` 和 `K` 的通道切片配对，逐对调用 `d2l.corr2d(x, k)`，并将所得二维网格求和：

<!--en:599bb492-->
::: {.slide title="多输出通道：四维卷积核张量"}

<!--en:ff61ad3f-->
[提取 c_o 张并行特征图]{.kicker}

<!--en:b4e99e35-->
- **四维滤波器组 $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$**：堆叠 $c_\textrm{o}$ 个独立三维卷积核，生成 $c_\textrm{o}$ 张输出特征图。

<!--en:cd7c35c1-->
- **内存布局**：视框架不同，通道轴排在前 $(B, C, H, W)$ 或排在后 $(B, H, W, C)$；算术完全一致。

<!--en:f35c6f53-->
::: {.slide title="实现多输入多输出卷积"}

<!--en:fe4131c7-->
[沿第 0 轴堆叠输出特征图]{.kicker}

<!--en:f63ff0cd-->
对四维张量 `K` 中的每个三维卷积核 `k` 调用 `corr2d_multi_in(X, k)` 并沿第 0 轴堆叠，即得三维输出张量 $(c_\textrm{o}, h_\textrm{o}, w_\textrm{o})$：

<!--en:392772ee-->
::: {.slide title="心算验证多通道输出"}

<!--en:46657185-->
[为什么所有核权重加 +1 会使位置 (0,0) 增加 20]{.kicker}

<!--en:01da81d9-->
- **对卷积核的线性性**：$\mathsf{K}$ 中每个权重增加 $+c$，输出就增加 $c$ 乘以窗口内所有输入元素之和。

<!--en:f1b73f6a-->
- **左上 $2 \times 2$ 窗口元素和**：$(0+1+3+4) + (1+2+4+5) = 20$。

<!--en:b84b2e43-->
- **$(0,0)$ 处精确输出**：通道 0 为 $56$，通道 1（$\mathsf{K}+1$）为 $56 + 20 = 76$，通道 2（$\mathsf{K}+2$）为 $56 + 40 = 96$。

<!--en:a17c1d9b-->
::: {.slide title="卷积层的三类不同资源开销"}

<!--en:d11dd2d7-->
[参数量、乘加运算量（MAC）与激活内存]{.kicker}

<!--en:f000c0f0-->
- **1. 参数量**：$c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$（与 $H \times W$ 无关）。

<!--en:884729d6-->
- **2. 乘加运算量（MAC）**：$h_\textrm{o} w_\textrm{o} \cdot c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$（随输出面积 $\times$ 权重数缩放）。

<!--en:505e0f46-->
- **3. 激活内存**：前向传播为反向传播缓存 $B \cdot h_\textrm{o} w_\textrm{o} c_\textrm{o}$。

<!--en:c9d0b865-->
::: {.slide title="系统陷阱：显存与计算究竟耗在哪里"}

<!--en:a1fec68d-->
[早期输入主干层与深层宽通道层对比]{.kicker}

<!--en:eca5f817-->
- **早期输入主干（$3 \to 64$ @ $224^2$）**：权重极小（$1{,}792$ 参数 = $7\textrm{ KB}$），缓存激活值巨大（$3.21\textrm{M}$ = **$12.8\textrm{ MB/image}**）。

<!--en:93b55dbe-->
- **深层阶段（$256 \to 256$ @ $56^2$）**：权重庞大（$590\textrm{K}$ 参数 = **$2.36\textrm{ MB}**），激活值小 $4\times$（$3.2\textrm{ MB/image}$）。

<!--en:0e5dca4e-->
- **训练爆显存规律**：GPU 显存由**批量大小 $\times$ 早期高分辨率特征图**主导。

<!--en:e1143667-->
::: {.slide title="1×1 卷积：逐像素通道 MLP"}

<!--en:e3fcb98d-->
[不做空间聚合的通道混合]{.kicker}

<!--en:cfb5d8de-->
在 $k_\textrm{h} = k_\textrm{w} = 1$ 时，空间窗口只覆盖单个像素 $(i, j)$——那么 $1 \times 1$ 卷积究竟在算什么？

<!--en:cdce3af1-->
- **跨空间共享的全连接层**：在每个像素 $(i, j)$ 处，用同一 $c_\textrm{o} \times c_\textrm{i}$ 权重矩阵 $\mathbf{K}$ 乘以 $c_\textrm{i}$ 维输入通道向量。

<!--en:d96a2a05-->
- **核心作用**：跨通道特征混合、升维或降维（$c_\textrm{i} \to c_\textrm{o}$），以及接 ReLU 后引入逐像素非线性。

<!--en:519a917e-->
::: {.slide title="用单次矩阵乘法实现 1×1 卷积"}

<!--en:dd506663-->
[无需 im2col 复制，直接将 (c_i, H, W) 重塑为 (c_i, H*W)]{.kicker}

<!--en:7073f7c0-->
::: {.slide title="1×1 瓶颈层：参数与 MAC 减少 8.5×"}

<!--en:8243e380-->
[打破宽 3×3 卷积的 c_i * c_o 开销墙]{.kicker}

<!--en:458f4642-->
- **直接 $3 \times 3$（$256 \to 256$）**：在 $56 \times 56$ 上需 $589{,}824$ 个权重和 $1.85 \times 10^9$ 次 MAC。

<!--en:fa0351f2-->
- **瓶颈层（$256 \xrightarrow{1\times 1} 64 \xrightarrow{3\times 3} 64 \xrightarrow{1\times 1} 256$）**：仅用 $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ 个权重（**减少 $8.5\times$**）。

<!--en:f6ba3d9c-->
- **必须插入非线性**：交错 ReLU 可防止 3 个线性层坍缩成单个秩 64 矩阵。

<!--en:ec1d20c1-->
::: {.slide title="超越 1×1 瓶颈：分组卷积与深度可分离卷积"}

<!--en:7f00cbed-->
[分解现代 CNN 中的全对全通道连接]{.kicker}

<!--en:73317876-->
- **分组卷积（$g$ 组）**：将通道拆为 $g$ 个独立组，权重与 MAC 同降 $g\times$（ResNeXt、RegNet）。

<!--en:7ff32900-->
- **深度可分离（$g = c_\textrm{i}$ + $1 \times 1$）**：解耦空间滤波（$c_\textrm{i} k^2$）与通道混合（$c_\textrm{o} c_\textrm{i}$），在 $3 \times 3$ 层节省 $\approx 8\text{--}9\times$（MobileNet、ConvNeXt）。

<!--en:fa526291-->
::: {.slide title="概念自测：多通道算术与缩放"}

<!--en:26a317d8-->
[概念自测]{.kicker}

<!--en:fe04b7e4-->
完成以下三道计算：

<!--en:911e1641-->
1. **手工互相关**：在前面双通道 $3 \times 3$ 输入与 $2 \times 2$ 卷积核的例子中，已算出 $[\mathbf{Y}]_{0,0} = 19 + 37 = 56$。计算第一行第二列元素 $[\mathbf{Y}]_{0,1}$。

<!--en:b55b74ef-->
2. **LeNet 第二卷积层**：在 $14 \times 14$ 输入上用无填充 $5 \times 5$ 卷积核将 $c_\textrm{i} = 6$ 映射到 $c_\textrm{o} = 16$ 通道。输出形状、参数量和乘加运算量各是多少？

<!--en:020b07fd-->
3. **分辨率翻倍检验**：若将输入图像分辨率从 $224 \times 224$ 翻倍到 $448 \times 448$，卷积层的 (a) 参数量、(b) 乘加运算量、(c) 激活内存各按什么精确因子变化？

<!--en:2bc32333-->
**答案**：
(1) 通道 0 右上窗口：$1{\cdot}0 + 2{\cdot}1 + 4{\cdot}2 + 5{\cdot}3 = 25$。通道 1 右上窗口：$2{\cdot}1 + 3{\cdot}2 + 5{\cdot}3 + 6{\cdot}4 = 47$。求和：$25 + 47 = 72$。
(2) 输出形状：$16 \times 10 \times 10$。参数量：$16 \times 6 \times 25 + 16 = 2{,}416$。MAC：$10^2 \times 2{,}400 = 240{,}000$。
(3) (a) 参数量：**$1\times$**（不变）；(b) 乘加运算量：**$4\times$**（$h_\textrm{o} w_\textrm{o}$ 变为四倍）；(c) 激活内存：**$4\times$**。

<!--en:ba43a2dd-->
::: {.slide title="小结与核心要点"}

<!--en:ce12e85f-->
[本节综合]{.kicker}

<!--en:ec7742dc-->
| 概念 / 机制 | 数学 / 张量形式 | 缩放开销 | 架构作用 |

<!--en:e0bc0b35-->
| **多输入卷积** | $\mathbf{Y} = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_c$ | $\mathsf{K} \in \mathbb{R}^{c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$ | 跨通道融合颜色或多特征线索 |

<!--en:54409a32-->
| **多输出卷积** | $\mathbf{Y}_o = u_o + \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_{o,c}$ | $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ 参数 | 提取 $c_\textrm{o}$ 张并行特征图；随 $H, W$ 缩小而增多 |

<!--en:e86127d9-->
| **计算与内存** | $\textrm{MACs} = h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ | $\textrm{Activations} = h_\textrm{o} w_\textrm{o} c_\textrm{o}$ | 早期层主导显存；深层宽层主导参数 |

<!--en:fab47780-->
| **$1 \times 1$ 卷积** | $\mathbf{Y} = \textrm{reshape}(\mathbf{K}\,\textrm{reshape}(\mathsf{X}))$ | $c_\textrm{o} c_\textrm{i} + c_\textrm{o}$ 参数 | 逐像素通道 MLP；瓶颈投影降本 $8.5\times$ |

<!--en:59564370-->
**下一节（§{sec_pooling}）**：如何通过**汇聚层**汇总局部邻域、吸收微小空间抖动，并将空间特征图压缩为平移不变向量。
