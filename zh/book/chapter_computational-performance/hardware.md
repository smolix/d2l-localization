<!--en:b8374a83-->
# 硬件

<!--en:036ff085-->
上一节用两个常数刻画了一块 GPU——峰值算力速率 $P$ 与显存带宽 $\beta$——并表明每字节执行 $I$ 次浮点运算的操作速度上限为 $\min(P, I\beta)$。在 RTX 4090 上，bf16 矩阵乘的 $P = 165$ TFLOP/s，而 $\beta \approx 1$ TB/s：在显卡从显存读取一字节的时间内，它能执行 165 次浮点运算。这两个数字从何而来？为何搬运一字节比执行一次浮点运算耗时如此之久？

<!--en:8c1d525f-->
考虑用 1B 参数的 GPT 每次生成一个词元（:numref:`sec_kv-cache`）。bf16 下其权重张量占 2 GB，每生成一个词元都要把它们全部读一遍。单个词元的算术量（$2 \times 10^9$ FLOPs）在 Tensor Core 上只需 12 µs，而在实测 0.9 TB/s 带宽下读取 2 GB 权重却要花 2.2 ms。因此单流解码速度上限仅为约 450 词元/秒，算术单元超过 99% 的时间处于空闲。

<!--en:e523b495-->
三个物理事实解释了这一鸿沟：数据必须跨越芯片边界；片外连线的微缩慢于片上晶体管；搬运一字节消耗的能量比用它做运算高出数个数量级。三者共同解释了为何屋脊拐点 $P/\beta$ 高达数百且随硬件代际不断攀升。本章贯穿实例是运行本书笔记本的工作站（四块 RTX 4090，2026 年末）；:citet:`Hennessy.Patterson.2011` 深入论述了计算机体系结构，:numref:`sec_hardware_buyers` 则讨论硬件选型。

<!--en:e4c07350-->
## 存储层次

<!--en:27b5060f-->
程序触及的每一个字节都位于以容量换速度的存储层次之中（:numref:`fig_memory_hierarchy`）。片上寄存器与 SRAM 缓存容量约 0.1 GB，带宽达数十 TB/s。GPU 的片外 DRAM——数据中心卡上的*高带宽显存*（HBM）或消费级卡上的 GDDR——容量从数十至数百 GB，带宽 1–8 TB/s。主机 DRAM 每 CPU 插槽拥有数百 GB 容量与约 0.5 TB/s 带宽，NVMe 闪存容量达数 TB、带宽约 14 GB/s，网络存储则更为遥远。

<!--en:c4043676-->
![2026 年末的存储层次。每向下一级，容量增加数个数量级，而每秒输送的字节数减少数个数量级。](../img/mdl-perf-memory-hierarchy.svg)

<!--en:2a80943d-->
### 带宽与延迟

<!--en:46abf130-->
:numref:`fig_bandwidth_ladder` 将训练作业涉及的数据通路横跨近三个数量级排序，从 14 GB/s（NVMe）直至 8 TB/s（NVIDIA B200 HBM）。一条法则即可解释每一级台阶：**带宽等于数据线数量乘以单线比特率**。RTX 4090 通过 384 根每根 21 Gb/s 的数据线访问 GDDR6X 显存（约 1 TB/s），而其 PCIe 4.0 ×16 插槽每方向只有 16 条每条 16 Gb/s 的通道（32 GB/s）——单线速率相近，但连线少了 $24\times$。

<!--en:7e21786d-->
距离决定了连线数量。HBM 堆叠位于 GPU 封装内部、距裸片仅数毫米，由数千根短连线相连；主板走线仅支持数百根连线，而插槽或线缆只能容纳几十条通道。**每远离裸片一步，连线数量以及随之而来的带宽大约缩减一个数量级。** B200 读取 HBM 达 8 TB/s，经 NVLink 5 到达对等 GPU 达 0.9 TB/s（约 36 条每条 200 Gb/s 的通道），经 PCIe 5.0 到达主机则为 64 GB/s。

<!--en:3450b9d9-->
![2026 年末训练作业使用的数据通路带宽。互联链路按单向计。橙色标出本机的显存与主机链路。](../img/mdl-perf-bandwidth-ladder.svg)

<!--en:48e46416-->
带宽决定稳态流量；*延迟*则是首字节到达所需的时间（:numref:`fig_latency_ladder`，RTX 4090 微基准数据源自 :citet:`Luo.Fan.Li.ea.2024`）。从 Python 发起一次即时运算需要 10–100 µs 主机耗时（其中硬件内核启动占 1–5 µs）。在 10 µs 内，RTX 4090 足以流式读取 10 MB 数据，这正是小规模运算由调度开销而非访存或算力主导的原因。

<!--en:55464b1b-->
![对数尺度下的延迟。高亮条目为从 Python 发起一次框架运算的主机耗时，内核启动包含其中。](../img/mdl-perf-latency-ladder.svg)

<!--en:72a70315-->
延迟与带宽通过*访问模式*相互作用。DRAM 只有在顺序地址上才能达到标称带宽。我们对一个 1 GiB 的 fp32 向量执行聚集操作 `x[idx]`，一次令 `idx` 为恒等排列，一次为随机排列。GPU 显存以 32 字节*扇区*为单位传输数据，因此每次随机 4 字节读取都会拉取整个 32 字节扇区，而索引向量与输出向量仍顺序流式访问（总搬运字节数约多出 $3\times$）。

<!--en:9e6597e0-->
恒等聚集的流式带宽约 0.9 TB/s，而随机聚集耗时约 37 ms（慢 $8\text{--}11\times$），即便每次读取都按整块 32 字节扇区计，也仅达到峰值带宽的三分之一。在 32 字节扇区之外，DRAM 从数千字节大小的已打开*行*中供给数据；连续地址共享同一已打开行，而随机地址则反复支付打开新行的延迟（并频繁未命中地址转换缓存）。

<!--en:3d6edfdb-->
稠密矩阵乘与嵌入查表（每个词元读取数千字节的连续行）能够高效流式传输；相反，细粒度随机访问（稀疏矩阵、图遍历、哈希表）只能跑到 $\beta$ 的一小部分。更一般地，以启动延迟 $\alpha$ 传输 $n$ 字节连续块耗时 $t(n) = \alpha + n/\beta$，并在 $n_{1/2} = \alpha\beta$ 处达到一半峰值带宽 :cite:`Hockney.1994`。对于 NVMe 固态盘（$\alpha \approx 50\text{--}100$ µs，$\beta = 14$ GB/s），$n_{1/2} \approx 1$ MB，这正是磁盘上的数据集按兆字节级分片而非单个样本打乱的原因。

<!--en:bb94955d-->
## 算力与显存带宽

<!--en:da2b5f00-->
### 面积与周长

<!--en:8aba480d-->
算术单元填满硅裸片内部（随面积按 $O(n^2)$ 扩展），而 I/O 焊盘排列在周长即*海岸线*上（随边长按 $O(n)$ 扩展，:numref:`fig_shoreline`）。晶体管微缩带来同样效应：特征尺寸减半时逻辑密度增至四倍，而裸片边缘焊球间距的缩小则慢得多。

<!--en:8e1beade-->
![算力是面积，I/O 是周长。裸片边长翻倍使算力增至四倍，但容纳 I/O 的空间仅翻倍。](../img/mdl-perf-shoreline.svg)

<!--en:930c1ef2-->
体系结构师用两种方式缓解海岸线瓶颈：

<!--en:47d2f167-->
1. **硅中介层上的 HBM**：在 GPU 裸片旁垂直堆叠 DRAM 裸片，以数千根短而密的中介层连线取代数百根主板走线（使 B200 达到 8 TB/s，而 CPU 插槽仅约 0.5 TB/s）。

<!--en:eca8a252-->
2. **多裸片封装**：由于光刻工艺将单裸片面积限制在*光罩极限*（约 $858\,\textrm{mm}^2$），B200 等旗舰加速器在同一封装内拼接两颗光罩极限裸片，使周长翻倍以容纳八组 HBM 堆叠。

<!--en:4fadae63-->
### 代际趋势

<!--en:5a052362-->
纵观 NVIDIA 从 V100（2017）经 A100、H100 至 B200（2024）的数据中心代际演进，稠密 16 位 FLOP/s 每代增长约 $2.6\times$，显存带宽每代增长约 $2.0\times$，容量每代增长约 $1.8\times$ :cite:`Gholami.Yao.Kim.ea.2024`。结果，屋脊拐点从 V100 的 139 FLOP/字节翻倍至 H100 的 295（B200 为 281）：算术强度为 200 FLOP/字节的运算在 V100 上曾是计算受限，在 H100 或 B200 上却转为访存带宽受限。

<!--en:56e34a57-->
### 单次运算能耗

<!--en:8a2d8354-->
功耗为带宽设下了第二道硬上限。在 45 nm CMOS 工艺下（:numref:`fig_energy_ladder`，:citet:`Horowitz.2014`），一次 fp32 乘法耗能 3.7 pJ，一次 8 位整数加法仅 0.03 pJ，而从片外 DRAM 读取 64 比特却消耗 1.3–2.6 nJ——大约相当于 **500 次 fp32 乘法**的能量。片上 SRAM 读取介于两者之间（视距离为 10–100 pJ）。尽管现代制程将所有绝对值等比例拉低，层级差距依然如故：搬运数据比做运算耗能高得多。内核融合、更窄数值格式与激活重计算之所以省电，与它们之所以省时出于完全相同的物理原因。

<!--en:f095d206-->
![45 nm 工艺下的单次运算能耗。一次 64 比特 DRAM 读取的能耗大约相当于 500 次 fp32 乘法。](../img/mdl-perf-energy-ladder.svg)

<!--en:cbaa3d48-->
## GPU

<!--en:7a32f066-->
### 流式多处理器

<!--en:a146d685-->
GPU 将裸片面积投入成千上万个算术单元，并按组组织为*流式多处理器*（SM；RTX 4090 上有 128 个）。每个 SM 以 32 个线程为锁步小组执行，称为*线程束*。SM 并不依赖庞大缓存来隐藏 DRAM 延迟，而是在每个时钟周期切换线程束，使部分线程束等待访存时其余线程束继续计算。

<!--en:3d5148b0-->
由利特尔法则 :cite:`Little.1961`，要在 250 ns 延迟下填满带宽 $\beta = 1.0$ TB/s 的访存管道，任意时刻都需要 $1.0\,\textrm{TB/s} \times 250\,\textrm{ns} \approx 250$ KB 数据在途（每 SM 约 2 KB，即每 SM 16 个线程束各自等待每线程 4 字节的加载）。若内核暴露的并行度不足以维持 250 KB 在途数据，它就会沦为延迟受限而非访存带宽受限。

<!--en:055566b3-->
### Tensor Core 与数值格式

<!--en:ae6bb8ee-->
*Tensor Core* 在单条指令中对小型矩阵张量分块执行乘加，将取指与译码开销分摊到整个分块上，十分类似 TPU 的脉动阵列 :cite:`Kung.1988,Jouppi.Young.Patil.ea.2017`。在 H100 上，bf16 Tensor Core 提供 989 TFLOP/s，而标量 fp32 仅为 67 TFLOP/s（相差 $15\times$）；在消费级 RTX 4090 上，这一比值为 $2\times$。

<!--en:9ac905a3-->
我们可以直接从规格书推导出 RTX 4090 的峰值吞吐量：128 个 SM $\times$ 128 个 fp32 单元 $= 16{,}384$ 个单元，每个单元在 2.52 GHz 加速频率下每周期执行一次融合乘加（2 FLOPs）：

<!--en:2e904c80-->
其 Tensor Core 执行 tf32 张量运算的速率同样为 82.6 TFLOP/s，bf16（配 fp32 累加）为 $2\times = 165.2$ TFLOP/s，fp8 标称值为 $4\times = 330.4$ TFLOP/s。本章实测了 tf32 与 bf16 速率；fp8 速率仅为标称值，本章代码未涉及。

<!--en:a4e9d5bf-->
![逐比特绘制的浮点格式。fp32、tf32 与 bf16 共享 8 位指数，因此动态范围相同。tf32 是 Tensor Core 的计算模式，张量元素仍以 32 位存储；其余每降一档都会使每值字节数减半。](../img/mdl-perf-float-formats.svg)

<!--en:4632738e-->
如 :numref:`fig_float_formats` 所示，收窄格式对 Roofline 有双重影响：

<!--en:4684f3ff-->
1. **位宽减半使搬运字节数减半**（将访存带宽受限内核加速至多 $2\times$ 并使权重显存减半），唯独 tf32 例外——它在 Tensor Core 内部按 19 位（10 位尾数）计算，但显存张量中仍存储 32 位浮点数。

<!--en:710b060c-->
2. **位宽减半通常使 Tensor Core 算力屋顶 $P$ 翻倍**。

<!--en:227b7338-->
8 位及更窄格式需要显式缩放因子。fp8 对前向激活与权重采用 E4M3、对梯度采用 E5M2，配逐张量或逐块缩放 :cite:`Micikevicius.Stosic.Burgess.ea.2022`。到 4 位（fp4 / E2M1，仅能编码 $-6$ 到 $6$ 之间的 15 个数值）时，逐张量缩放会被离群值击穿，因此硬件采用*微缩放*——每 16 个（NVFP4）或 32 个（OCP MX）元素共享一个缩放因子 :cite:`Rouhani.Zhao.More.ea.2023`。

<!--en:6cb67747-->
### 加速器规格

<!--en:d14e0128-->
:numref:`tab_gpu_specs` 对比了两款数据中心 GPU 与两款消费级显卡。

<!--en:03b7cff0-->
: 四款广泛部署的 GPU。加速频率下带 fp32 累加的稠密 Tensor Core 吞吐量，单位 TFLOP/s（TF）。两款消费级卡的 fp8 与 fp4 栏为标称值：fp8 为 bf16 速率的两倍，RTX 5090 的 fp4 栏采用厂商标称值而非实测。互联链路按单向计。

<!--en:e2ddb403-->
| | H100 SXM | B200 | RTX 4090（本机） | RTX 5090 |

<!--en:5048ecd2-->
| 显存容量 $C$ | 80 GB HBM3 | 180 GB HBM3e | 24 GB GDDR6X | 32 GB GDDR7 |

<!--en:cc557107-->
| 显存带宽 $\beta$ | 3.35 TB/s | 8 TB/s | 1.0 TB/s | 1.8 TB/s |

<!--en:1551fc5e-->
| bf16 | 989 TF | 2,250 TF | 165 TF | 210 TF |

<!--en:943efba4-->
| fp8 | 1,979 TF | 4,500 TF | 330 TF | 419 TF |

<!--en:a2858d50-->
| fp4 | — | 9,000 TF | — | 1,676 TF |

<!--en:b34b5278-->
| 屋脊拐点（bf16） | 295 FLOP/B | 281 FLOP/B | 164 FLOP/B | 117 FLOP/B |

<!--en:a65c09fa-->
| 卡间互联 | NVLink 4，450 GB/s | NVLink 5，900 GB/s | 经主机 PCIe 4.0 ×16，$\le 32$ GB/s | 经主机 PCIe 5.0 ×16，$\le 64$ GB/s |

<!--en:4d30628a-->
| 功耗 | 700 W | 1,000 W | 450 W | 575 W |

<!--en:9c5cd8ef-->
## GPU 之外的数据通路

<!--en:f4e34623-->
### 主机

<!--en:766b1cca-->
在 GPU 执行算术的同时，主机 CPU 仍承担三项可能成为训练瓶颈的任务：内核调度（每次调用耗时 $h$）、运行数据加载与预处理流水线，以及经 PCIe 暂存主机到设备的传输。

<!--en:8d1e251e-->
GPU 的 DMA *拷贝引擎*只有从页锁定（*锁页*）主机内存读取数据时，才能经 PCIe 与 SM 计算并发传输。来自普通*可分页*内存的传输必须先由 CPU 拷贝进内部锁页暂存缓冲区。下面对比 256 MiB 数组在可分页与锁页内存上的传输速率。

<!--en:d65690a3-->
锁页传输可达约 23 GB/s——约为 PCIe 4.0 ×16 理论上限 32 GB/s 的四分之三，比 GPU 显存慢 $40\times$——而可分页传输因额外的主机内存拷贝而更慢。装得进 GPU 显存的数据集应常驻设备；从主机流式送入的小批量则应使用锁页主机内存并与计算重叠。

<!--en:db32fa18-->
设置 `pin_memory=True` 的 `DataLoader` 会将小批量暂存在锁页内存中。

<!--en:b46f1c32-->
以 `'pinned_host'` 内存类型放置的数组驻留在锁页内存中。

<!--en:22a7fd3a-->
### GPU 之间的互联

<!--en:369927ea-->
数据中心 GPU 通过专用 NVLink 互连网络通信（H100 单向 450 GB/s，B200 单向 900 GB/s）。消费级 RTX 4090 既无 NVLink 也无 PCIe 对等直连（P2P）：如 :numref:`fig_pcie_topology` 所示，我们四卡工作站上的每一个卡间字节都必须沿一条 PCIe 4.0 链路上行、穿过主机 DRAM、再沿另一条链路下行，将卡间传输封顶在约 23 GB/s 的锁页拷贝速率（比 NVLink 5 慢 $40\times$）。

<!--en:6391251c-->
![`nvidia-smi topo` 报告的本机拓扑：四块 RTX 4090 成对挂在两个 PCIe 主机桥之后，既无对等直连也无 NVLink。高亮路径标示了任意两卡间每个字节必经的路线。](../img/mdl-perf-pcie-topology.svg)

<!--en:878b1873-->
对于 1B 参数 GPT（$S = 4$ GB 的 fp32 梯度），以 23 GB/s 搬运一次梯度在本机工作站上至少需 0.17 s，而在 NVLink 5 上不足 5 ms——这已超过峰值 bf16 吞吐量下 8,192 词元训练步 0.3 s 计算时间的一半。

<!--en:9c20bb79-->
## Roofline 上的典型负载

<!--en:9eaa867a-->
语言模型推理横跨两个区间（:numref:`subsec_kv-cache-prefill-decode`）。*预填充*并行处理 $n$ 个词元的提示词，算术强度达 $I \approx n$（上限为层宽），运行在算力屋顶上。*解码*每步生成一个词元，读取全部 $2N$ 字节 bf16 权重与 KV 缓存，算术强度仅 $I \approx 1$ FLOP/字节。

<!--en:cda2d309-->
### 单流解码与批量解码

<!--en:a6d22476-->
由于单流解码受访存带宽限制，其词元生成速率的上界为：

<!--en:c819778b-->
当模型权重填满显卡容量 $C$ 时，最高单流解码速率正是*显存全扫描时间* $C/\beta$（将 GPU DRAM 每个字节完整读一遍所需的时间）的倒数。纵观 :numref:`tab_gpu_specs` 中的全部四款 GPU，容量与带宽相差 $7\text{--}8\times$，但 $C/\beta$ 却始终停留在 **20 ms** 附近（H100 与 RTX 4090 为 24 ms，B200 为 22.5 ms，RTX 5090 为 18 ms）。因此，无论消费级显卡还是旗舰数据中心 GPU，任何填满单卡的稠密模型单流解码速率都大约在 40–55 词元/秒。该上界假定每个词元读取全部权重；混合专家模型（:numref:`sec_moe`）只读取路由器为当前词元选中的专家，因此解码速度高于 $C/\beta$ 给出的估算。

<!--en:7695a731-->
将 $B$ 条并发序列合批会把权重读取分摊到 $B$ 个词元上，使权重算术强度抬升至 $I \approx B$ FLOP/字节，直至 $B$ 触及屋脊拐点（如 :numref:`subsec_perf-roofline-test` 所测），不过每条序列仍须读取各自的 KV 缓存（:numref:`subsec_kv-cache-batching`）。

<!--en:0d18d98a-->
### 经验法则

<!--en:6ddc5a12-->
:numref:`tab_rules_of_thumb` 汇总了本章余下部分频繁使用的关键硬件常数。

<!--en:a97066dd-->
: 经验法则：:numref:`tab_gpu_specs` 中广泛部署 GPU 的典型量级（最新数据中心器件超过上限）、本机数值（四块无对等直连的 RTX 4090）以及各自的重要性。

<!--en:4c142f60-->
| 物理量 | 典型量级 | 本机数值 | 为何关键 |

<!--en:4194e0ec-->
| 单次调用主机耗时 $h$ | 10 µs 至 0.1 ms | 13–100 µs（:numref:`sec_perf_model`） | 小规模运算喂不饱 GPU |

<!--en:b7ce8508-->
| 峰值 bf16 算力 $P$ | 0.17–2.3 PFLOP/s | 165 TFLOP/s | 大规模矩阵乘的速度上限 |

<!--en:6548fdf7-->
| GPU 显存带宽 $\beta$ | 1–8 TB/s | 约 0.9 TB/s（标称 1.0） | 按元素运算与解码的速度上限 |

<!--en:9b4c845f-->
| 屋脊拐点 $P/\beta$ | 120–300 FLOP/字节 | 164 FLOP/字节 | 在其之下，显存带宽决定耗时 |

<!--en:6f1cf57e-->
| 全扫描时间 $C/\beta$ | 约 20 ms | 24 ms | 装满单卡的最大稠密模型单流解码约 40–55 词元/秒 |

<!--en:e5f16b92-->
| 主机到设备（锁页） | 32–64 GB/s（PCIe 4/5） | 约 23 GB/s | 训练数据应常驻设备或置于锁页内存 |

<!--en:98d11524-->
| 卡间互联 | 450–900 GB/s（NVLink） | 经主机 $\le 23$ GB/s（:numref:`sec_multi_gpu`） | 决定每次梯度交换耗时 |

<!--en:f1c3dc0f-->
| 每参数字节数（Adam） | 16（fp32），18（混合精度） | 16–18 | 决定单卡能装下多大模型（:numref:`sec_memory_precision`） |

<!--en:a653e3ca-->
| 解码每词元字节数 | $2N$ + KV 缓存（bf16） | | 词元/秒 $\lesssim \beta / \textrm{bytes per token}$ |

<!--en:30ac03ff-->
## 小结

<!--en:b1f04222-->
带宽等于连线数量乘以单线速率。由于连线沿裸片周长引出而算术单元填满裸片面积——且片外数据搬运能耗比算术运算高出数百倍——屋脊拐点 $P/\beta$ 高达数百 FLOP/字节并随硬件代际不断上升。显存从已打开的 DRAM 行以 32 字节扇区传输数据，因此细粒度随机读取只能达到 $\beta$ 的一小部分，而打满 $\beta$ 需要在各线程束间维持 $\beta \times \textrm{latency}$ 字节的在途数据。更窄的数值格式使访存流量减半且通常令 $P$ 翻倍。最后，单流解码速率受限于 $\beta / (2N + \textrm{KV bytes})$，而由于现代 GPU 的显存全扫描时间 $C/\beta$ 普遍在 20 ms 左右，装满任意单卡的最大稠密模型单流解码速率都在约 40–55 词元/秒。

<!--en:2294243a-->
## 练习

<!--en:2c201d4b-->
1. [code] **实测延迟与带宽**。● 带 $n_{1/2} = \alpha\beta$ 的块传输模型 $t(n) = \alpha + n/\beta$（:numref:`subsec_hw-bytes`）刻画单次同步调用。
    1. 取 :numref:`sec_perf_model` 中测得的 $\alpha = h$ 与 $\beta$，预测 :numref:`subsec_perf-regimes` 中按元素乘法 `x * 1.5` 的 $n_{1/2}$。
    1. 在 1 MB 到 2 GB 的张量规模上为 `x * 1.5` 计时，在对数-对数坐标下绘制实测带宽随规模的变化，并将区间转折与 :numref:`fig_latency_ladder` 以及 :numref:`fig_memory_hierarchy` 中的片上二级缓存容量联系起来。
    1. 在 4 KB 到 256 MB 的传输规模上重复 :numref:`subsec_hw-cpu` 的主机到设备测量，并拟合 $\alpha$ 与渐近带宽。

<!--en:a983328c-->
2. **连线与速率**。:numref:`subsec_hw-bytes` 将带宽写作连线数乘以单线速率。
    1. 一条 DDR5-6400 内存条有 64 根每根 6.4 Gb/s 的数据线；一组 HBM3e 堆叠有 1,024 根数据线，而 B200 配备八组堆叠。计算单条内存条的带宽、达到 0.5 TB/s CPU 插槽带宽所需的内存条数，以及 :numref:`tab_gpu_specs` 中 B200 8 TB/s 所对应的单线数据速率。哪一个因素解释了 CPU 插槽与 B200 之间的差距？
    1. B200 的两颗裸片各自紧邻八组 HBM 堆叠中的四组。若每颗裸片上的 SM 以合计 8 TB/s 的速率等频读取两半显存，封装内桥接链路每个方向须承载多大带宽？

<!--en:5079d506-->
3. **饥饿的输入流水线**。假设某训练作业的 GPU 计算每秒可处理 2 GB 解码后的图像。每个 CPU 工作进程按顺序执行两个阶段：以 1 GB/s（压缩后）从 NVMe 读取压缩 JPEG，再在单核 CPU 上以 0.3 GB/s（解码输出，体积膨胀 $8\times$）解码。随后训练循环在计算前以 12 GB/s 从可分页主机内存同步拷贝每个解码批量到 GPU。
    1. 单个工作进程以多高速率（解码后字节/秒）交付批量？哪一阶段成为瓶颈？
    1. 需要多少个并行工作进程才能喂饱 GPU？
    1. 同步可分页拷贝使每步拉长了多大比例？改用 24 GB/s 的异步锁页拷贝会如何改变这一结果？

<!--en:22ca7d18-->
4. **链路的屋脊拐点**。屋脊拐点 $P/\beta$ 适用于任意带宽为 $\beta$ 的数据通路，计量一字节跨过该通路期间设备可执行的 FLOPs。
    1. 计算 bf16 下 RTX 4090 相对自身 DRAM 与相对 23 GB/s 经主机卡间路径、以及 B200 相对自身 HBM 与相对单向 NVLink 5（900 GB/s）的 $P/\beta$。
    1. 在数据并行训练（:numref:`sec_multi_gpu`）中，每块 GPU 持有含 $N$ 个参数的模型，每步以每词元约 $6N$ FLOPs 处理 $T$ 个词元，并通过每卡发送约 $4N$ 字节的全归约对 bf16 梯度求和。在无重叠情况下，证明通信耗时不超过计算耗时当且仅当 $T$ 超过一个正比于链路屋脊拐点且与 $N$ 无关的阈值。
    1. 分别针对 NVLink 5、23 GB/s 锁页拷贝速率以及本机工作站默认经主机 NCCL 实测的 2.4 GB/s（:numref:`sec_multi_gpu_concise`）计算这一词元阈值。

<!--en:de47107f-->
5. **启动受限的解码**。在即时单流解码中，CPU 启动每个模块的每一个内核，而 GPU 读取该模块的权重。假设 $L$ 个宽度为 $d$ 的模块各自包含 $12d^2$ 个 bf16 权重，且每词元启动 $K = 12$ 个内核，每个内核耗费主机时间 $h = 8$ µs。
    1. 证明主机启动时间与权重读取时间谁起制约作用与 $L$ 无关，并求 RTX 4090 与 B200 上的交叉宽度 $d^*$。
    1. 在 RTX 4090 上对 GPT-2 Small（$d = 768$，$L = 12$）求值两道下界。哪一道起制约作用？
    1. $d^*$ 从 RTX 4090 到 B200 的偏移，对更快 GPU 上 CUDA 图捕获与重放（:numref:`sec_compilation`）的重要性意味着什么？

<!--en:da2d37bc-->
6. [code] **分块打乱聚集**。● 重复 :numref:`subsec_hw-bytes` 的聚集基准测试，但改为对 $k \in \{1, 2, 4, \ldots, 1024\}$ 的连续 $k$ 元素块而非单个元素做置换。绘制实测带宽随块字节数的变化曲线，并将转折尺寸与 32 字节扇区大小以及千字节级 DRAM 行大小对比。

<!--en:eed363c8-->
7. **延迟隐藏**。● 将利特尔法则（:numref:`subsec_hw-gpu`）应用于显存延迟隐藏：
    1. 计算在 250 ns 延迟下打满 B200 8 TB/s HBM 所需的在途字节数，并与 RTX 4090 的 250 KB 对比。在 DRAM 延迟几乎不变的前提下，带宽每代约 $2\times$ 的增长对内核必须暴露的并行度意味着什么？
    1. 在指针追逐中，每次加载的地址依赖上一次加载，每条链仅允许一个在途请求。在 90 ns DDR5 延迟与 64 字节缓存行的 CPU 上，计算单条链的带宽以及打满 0.5 TB/s 插槽所需的独立链数。

<!--en:8886704a-->
[讨论](https://d2l.discourse.group/t/36788)

<!--en:4eea747b-->
硬件剖析：CPU、GPU、Tensor Core 与存储层次<br>**存储层次 · 连线数与海岸线 · 扇区访问 · SM 与 Tensor Core · PCIe 与 NVLink · 解码扫描时间**

<!--en:9faf768d-->
::: {.slide title="为何 165 TFLOP/s 的 GPU 单流仅解码 450 词元/秒"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:e9ec4f16-->
- **算术耗时（$12\,\mu\text{s}$）**：在 $165\text{ TFLOP/s}$ 下为 1B GPT 每词元执行 $2N = 2 \times 10^9\text{ FLOPs}$ 只需 $12\,\mu\text{s}$。

<!--en:8349ac13-->
- **访存耗时（$2.2\text{ ms}$）**：以 $0.9\text{ TB/s}$ 从 GDDR6X 流式读取全部 $2\text{ GB}$ `bf16` 权重耗时 $2.2\text{ ms}$——长出近 **$200\times$**。

<!--en:646fa542-->
- **吞吐量上限（$\sim 450\text{ tok/s}$）**：单流解码令 Tensor Core 超过 $99\%$ 的时间处于空闲。

<!--en:ceff8f2d-->
::: {.slide title="存储层次：以容量换带宽"}

<!--en:9a868bb7-->
[存储层次]{.kicker}

<!--en:ac361101-->
- **片上寄存器与 SRAM（$L_1$/共享内存、$L_2$）**：距 ALU 仅数毫米，容量 $\sim 0.1\text{ GB}$，带宽达数十 $\text{TB/s}$。

<!--en:7c70234a-->
- **片外 GPU DRAM（GDDR6X / HBM3e）及更外层**：容量每跨一级激增数个数量级（$24\text{--}180\text{ GB}$ 显存 $\to$ 数百 $\text{GB}$ 主机内存 $\to$ $\text{TB}$ 级 NVMe），带宽则每跨一道边界骤降数个数量级。

<!--en:8acc2b43-->
::: {.slide title="带宽等于连线数乘以单线比特率"}

<!--en:4b6b3fdf-->
[物理带宽]{.kicker}

<!--en:2597bfe4-->
- **连线法则**：$\text{BW} = N_{\text{wires}} \times r_{\text{wire}}$（数据线数量乘以单线比特率）。

<!--en:64fb383f-->
- **RTX 4090 GDDR6X 对比 PCIe 4.0 $\times 16$**：显存为 $384\text{ wires} \times 21\text{ Gb/s} \approx 1.0\text{ TB/s}$；PCIe 单向为 $16\text{ lanes} \times 16\text{ Gb/s} = 32\text{ GB/s}$——单线速率接近，但**连线少了 $24\times$**。

<!--en:7b5ca0d2-->
- **距离决定连线数**：每远离硅裸片一步（HBM 中介层 $\to$ PCB 走线 $\to$ PCIe 插槽/线缆），连线密度与带宽约缩减 $10\times$。

<!--en:1db0205f-->
::: {.slide title="延迟阶梯：从寄存器周期到 Python"}

<!--en:e0e9d590-->
[访问延迟]{.kicker}

<!--en:669a3c23-->
- **带宽对比延迟**：带宽决定稳态流量；延迟 $\alpha$ 是首字节到达前的等待时间。

<!--en:e33038c7-->
- **片上对比片外**：寄存器/SRAM 读取耗时纳秒级（$10\text{--}30\text{ ns}$）；片外 GPU DRAM 耗时 $\sim 250\text{ ns}$。

<!--en:211bd83a-->
- **Python 调度（$10\text{--}100\,\mu\text{s}$）**：从 Python 发起一次即时运算比 DRAM 读取慢 $40\text{--}400\times$——足够 RTX 4090 流式传输 $10\text{ MB}$ 数据。

<!--en:1236efd3-->
::: {.slide title="顺序流式访问对比随机 32 字节扇区读取"}

<!--en:861ebe13-->
[访问模式]{.kicker}

<!--en:5fbe5e09-->
GPU DRAM 仅在顺序、合并地址上达到标称带宽 $\beta$。下面分别用恒等排列与随机排列对 $1\text{ GiB}$ `float32` 数组执行 `x[idx]` 聚集：

<!--en:12e94181-->
**为何随机聚集慢 $8\text{--}10\times$**：显存事务按 **32 字节扇区**拉取（每次随机 4 字节读取浪费 $32\text{ B}$ 中的 $28$ 字节），且随机地址反复未命中已打开的**千字节级 DRAM 行**与地址转换缓存。

<!--en:3253bb5b-->
::: {.slide title="块传输与半带宽尺寸 n_1/2"}

<!--en:a9e4506f-->
[Hockney 传输模型]{.kicker}

<!--en:4d6b3c77-->
- **半性能尺寸（$n_{1/2} = \alpha\beta$）**：传输时间 $n/\beta$ 等于启动延迟 $\alpha$ 时的载荷大小，此时达到 $\frac{1}{2}\beta$。

<!--en:4d490071-->
- **NVMe 磁盘打乱（$\alpha \approx 70\,\mu\text{s}$，$\beta = 14\text{ GB/s}$）**：$n_{1/2} \approx \mathbf{1\text{ MB}}$；随机 $4\text{ KB}$ 读取浪费 $>99\%$ 磁盘带宽，因此数据集须按兆字节分片存储。

<!--en:2ca8ab27-->
::: {.slide title="海岸线瓶颈：算力是面积，I/O 是边界"}

<!--en:88086dce-->
[硅片几何]{.kicker}

<!--en:b226c581-->
- **面积与周长缩放**：逻辑晶体管填满裸片内部（$O(L^2)$），而片外 I/O 焊盘沿裸片周长即*海岸线*排列（$O(L)$）。

<!--en:92b35be2-->
- **硅中介层上的 HBM**：在 GPU 旁垂直堆叠 DRAM 并经数千根微米级中介层连线互联，赋予 B200 $8\text{ TB/s}$ 带宽（对比 CPU DDR5 通道的 $\sim 0.5\text{ TB/s}$）。

<!--en:627a28cc-->
- **多裸片封装**：拼接两颗光罩极限裸片（每颗 $\sim 858\text{ mm}^2$）使海岸线翻倍，可容纳八组 HBM 堆叠。

<!--en:50e9371a-->
::: {.slide title="代际缩放：算力增速超过带宽"}

<!--en:da7e4482-->
[硬件趋势]{.kicker}

<!--en:afe26494-->
- **不成比例的增长（2017–2024）**：从 V100 $\to$ A100 $\to$ H100 $\to$ B200，16 位 Tensor Core 峰值 $P$ 增长 $18\times$，而 HBM 带宽 $\beta$ 仅增长 $8.9\times$。

<!--en:770f9622-->
- **屋脊拐点翻倍（$I^* = P/\beta$）**：打满算力所需的强度阈值从 $139\text{ FLOP/B}$（V100）攀升至 $281\text{--}295\text{ FLOP/B}$（B200/H100）。

<!--en:7ade6fe2-->
- **系统后果**：$I = 200\text{ FLOP/B}$ 的运算在 V100 上计算受限，在 H100 与 B200 上却转为**访存带宽受限**。

<!--en:575c0de0-->
::: {.slide title="搬运字节与算术运算的能耗对比"}

<!--en:b01d7338-->
[功耗与能耗]{.kicker}

<!--en:1149fd5a-->
- **片外访存主导功耗**：在 $45\text{ nm}$ CMOS 中（Horowitz，2014），一次 `fp32` 乘法耗能 $3.7\text{ pJ}$，而从片外 DRAM 读取 $64\text{ bits}$ 耗能 $1.3\text{--}2.6\text{ nJ}$——约合 **500 次 `fp32` 乘法**。

<!--en:12144c91-->
- **片上 SRAM 便宜 $20\text{--}100\times$**（$10\text{--}100\text{ pJ}$）。

<!--en:344e9dd4-->
- **功耗限制带宽**：凡是减少访存流量的技术（算子融合、更窄格式、片上分块），都因完全相同的物理原因同时省电与省时。

<!--en:b2e6fbc2-->
::: {.slide title="流式多处理器与延迟隐藏"}

<!--en:58dec86e-->
[GPU 执行模型]{.kicker}

<!--en:afaf00b8-->
- **零开销线程束切换**：$128$ 个 SM 各自以 32 线程**线程束**锁步执行，当一个线程束因 $250\text{ ns}$ DRAM 加载停顿时，每周期无缝切换到其他驻留线程束。

<!--en:36818245-->
- **利特尔法则占用率下界**：维持 $1.0\text{ TB/s}$ 需要 $\ge 250\text{ KB}$ 在途数据（每 SM $\sim 16$ 个活跃线程束各发起 4 字节加载）；微小网格无法隐藏 DRAM 延迟。

<!--en:6096c028-->
::: {.slide title="由 SM、频率与 Tensor Core 推导峰值 FLOP/s"}

<!--en:f9421e0b-->
[Tensor Core]{.kicker}

<!--en:2697ce8b-->
- **脉动分块乘法器**：Tensor Core 在单条指令中对矩阵分块执行乘加（伴随 `fp32` 累加），将取指与寄存器访问分摊到整个分块。

<!--en:3b6e2834-->
- **按精度缩放的吞吐量**：`tf32` 达 $82.6\text{ TFLOP/s}$（$1\times$），`bf16`/`fp16` 翻倍至 $165.2\text{ TFLOP/s}$（$2\times$），`fp8` 增至四倍达 $330.4\text{ TFLOP/s}$（$4\times$）。

<!--en:cd2f677f-->
::: {.slide title="浮点格式：指数范围与精度"}

<!--en:024af3ca-->
[数值格式]{.kicker}

<!--en:c8e7c385-->
- **为何 `bfloat16` 在训练中取代 `float16`**：`fp32`、`tf32` 与 `bf16` 共享 **8 位指数**（动态范围 $\sim 10^{\pm 38}$），因此 `bf16` 无需损失缩放。

<!--en:48dc42ec-->
- **双重 Roofline 收益**：位宽每减半（`tf32` 除外，它在 DRAM 中仍以 32 位 `fp32` 存储），既**减半搬运字节数**又**翻倍 Tensor Core 算力 $P$**。8 位以下格式（`fp8`、`fp4`）需逐张量或逐块（16–32 元素）微缩放。

<!--en:37ffb105-->
::: {.slide title="数据中心 GPU 与消费级 GPU 规格对比"}

<!--en:4c4e1fe3-->
[加速器对比]{.kicker}

<!--en:233e6669-->
对比两款旗舰数据中心 GPU 与两款消费级显卡，可见消费级卡在容量、带宽与多卡互联上的权衡：

<!--en:6fbf18ae-->
| 规格 | H100 SXM | B200 | RTX 4090（本机） | RTX 5090 |

<!--en:698f600d-->
| **显存容量（$C$）** | $80\text{ GB HBM3}$ | $180\text{ GB HBM3e}$ | $24\text{ GB GDDR6X}$ | $32\text{ GB GDDR7}$ |

<!--en:95c2cfb4-->
| **显存带宽（$\beta$）** | $3.35\text{ TB/s}$ | $8.0\text{ TB/s}$ | $1.01\text{ TB/s}$ | $1.79\text{ TB/s}$ |

<!--en:ae6ba066-->
| **`bfloat16` Tensor Core（$P$）** | $989\text{ TFLOP/s}$ | $2{,}250\text{ TFLOP/s}$ | $165.2\text{ TFLOP/s}$ | $209.5\text{ TFLOP/s}$ |

<!--en:b06ec2af-->
| **`fp8` / `fp4` Tensor Core** | $1{,}979$ / — | $4{,}500$ / $9{,}000$ | $330.4$ / — | $419$ / $1{,}676$ |

<!--en:3e9fbb60-->
| **屋脊拐点（$I^*$，`bf16`）** | $295\text{ FLOP/B}$ | $281\text{ FLOP/B}$ | $164\text{ FLOP/B}$ | $117\text{ FLOP/B}$ |

<!--en:47d2578c-->
| **卡间互联（单向）** | NVLink 4（$450\text{ GB/s}$） | NVLink 5（$900\text{ GB/s}$） | PCIe 4.0（$\le 32\text{ GB/s}$） | PCIe 5.0（$\le 64\text{ GB/s}$） |

<!--en:4b9de433-->
::: {.slide title="主机到设备传输：可分页内存对比锁页内存"}

<!--en:59dc1eb4-->
[主机数据通路]{.kicker}

<!--en:7fe7216f-->
只有当源缓冲区位于页锁定（**锁页**）主机 RAM 中时，GPU 的 DMA 拷贝引擎才能经 PCIe 与 SM 执行并发流式传输小批量：

<!--en:98d38aee-->
- **为何可分页内存更慢**：操作系统随时可能换出可分页页面，迫使驱动在启动 DMA 前先由 CPU 将可分页数组拷贝进私有锁页暂存缓冲区。

<!--en:fdbf2ad1-->
- **系统原则**：小数据集应常驻 GPU DRAM；流式数据集应在锁页内存中分配主机批量（`pin_memory=True` / `'pinned_host'`）并异步拷贝（`non_blocking=True`）。

<!--en:017b8b3c-->
::: {.slide title="卡间互联：NVLink 网络对比经主机中转 PCIe"}

<!--en:6827c9e1-->
[多 GPU 拓扑]{.kicker}

<!--en:f0aa8e1a-->
- **无 NVLink 或 PCIe 对等直连（P2P）**：如 `nvidia-smi topo` 所示，本机工作站上任意两卡间交换的每个字节都须经一条 PCIe 4.0 $\times 16$ 链路上行、穿过主机 DRAM、再经另一条链路下行（$\le 23\text{ GB/s}$，比 NVLink 5 的 $900\text{ GB/s}$ 慢近 **$40\times$**）。

<!--en:6c670de2-->
- **对 1B GPT（$4\text{ GB}$ `fp32` 梯度）的影响**：经主机中转 PCIe 传输一次梯度耗时 $\ge 0.17\text{ s}$，而 NVLink 5 下仅需 $< 5\text{ ms}$。

<!--en:c434f3fb-->
::: {.slide title="Roofline 上的大语言模型推理：预填充对比解码"}

<!--en:2881e5bb-->
[负载分析]{.kicker}

<!--en:4cb24938-->
对于以 `bfloat16` 存储（$2N$ 字节）的 $N$ 参数模型，自回归语言模型服务分为两个截然不同的 Roofline 区间：

<!--en:b668aa7a-->
- **单流解码上界**：由于生成一个词元需在 $I \approx 1 \ll I^*$ 下读取全部 $2N$ 权重字节及 KV 缓存，词元生成速率严格受显存带宽 $\beta$ 限制：
  $$\textrm{tokens/s} \;\lesssim\; \frac{\beta}{\textrm{bytes moved per token}} \;=\; \frac{\beta}{2N + \textrm{KV bytes}}$$

<!--en:445aee07-->
- **RTX 4090 上的 1B GPT（$\beta \approx 0.9\text{ TB/s}$，$2N = 2\text{ GB}$）**：短上下文下，$\textrm{tokens/s} \lesssim \frac{900\text{ GB/s}}{2\text{ GB}} \approx \mathbf{450\text{ tokens/s}}$。

<!--en:21c5f513-->
::: {.slide title="20 ms 显存全扫描时间与批量解码"}

<!--en:ffecd950-->
[容量与扫描时间]{.kicker}

<!--en:353a2c75-->
- **普适的 $\sim 20\text{ ms}$ 扫描不变量（$C/\beta$）**：完整读取一整块 GPU DRAM 在 RTX 4090、RTX 5090、H100 与 B200 上均耗时 $18\text{--}24\text{ ms}$。

<!--en:ce62d29d-->
- **满卡单流上限**：任何权重填满单卡的模型，单序列解码速率均约 $\beta/C \approx \mathbf{42\text{--}56\text{ tokens/s}}$。

<!--en:04c98d60-->
- **批量解码（$B$ 条流）**：将每次权重读取分摊给 $B$ 个词元（$I \approx B$），使总吞吐量线性增长直至 $B \approx I^*$。

<!--en:9809da66-->
::: {.slide title="概念自测：硬件带宽、格式与解码"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:394a8301-->
在 RTX 4090（实测带宽 $\beta_{\textrm{achieved}} \approx 0.9\text{ TB/s}$，`bf16` 峰值 $P = 165\text{ TFLOP/s}$，`fp8` 峰值 $330\text{ TFLOP/s}$，屋脊拐点 $I^* = 164\text{ FLOP/byte}$）上完成以下估算：

<!--en:d82f2004-->
1. 将（a）$I = 0.25\text{ FLOP/B}$ 的按元素内核与（b）$I = 1{,}000\text{ FLOP/B}$ 的大型矩阵乘从 `bfloat16` 切换为 `fp8`，两者各获得多大加速？为什么两者都达不到 $4\times$？

<!--en:d62d1ae2-->
2. 一个采用 `bfloat16` 的 8B 参数模型（$16\text{ GB}$ 权重，忽略 KV 缓存）运行在 RTX 4090 上。**单流**（$B = 1$）与 **64 条并发流**（$B = 64$）下的最高词元吞吐量各是多少？

<!--en:557b98b6-->
**解答**：

<!--en:034b037c-->
1. **（a）快 $2\times$**（访存受限：搬运字节减半）；**（b）快 $2\times$**（计算受限：Tensor Core $P$ 从 $165 \to 330\text{ TFLOP/s}$ 翻倍）。两者均非 $4\times$，因为同一时刻只有一条屋顶起制约作用。

<!--en:811a5b39-->
2. **单流（$B = 1$）**：以 $0.9\text{ TB/s}$ 流式读取 $16\text{ GB}$ 耗时 $17.8\text{ ms/step}$ $\to$ **$\approx 56\text{ tokens/s}$**。**批量 $B = 64$**：仍为访存受限（$I \approx 64 < 164$），每步仍耗时 $\sim 17.8\text{ ms}$ $\to$ 总吞吐 **$64 \times 56 \approx 3{,}600\text{ tokens/s}$**。

<!--en:a5e27904-->
::: {.slide title="小结：硬件规律与特征量级"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:d1a2ffc6-->
| 硬件原理 / 指标 | 法则 / 公式 | RTX 4090 / 工作站 | 实际系统后果 |

<!--en:e4f0c827-->
| **连线带宽法则** | $\beta = \textrm{wires} \times \textrm{rate/wire}$ | $1.0\text{ TB/s}$ 显存对比 $23\text{ GB/s}$ PCIe | 每远离裸片一级，连线数与带宽锐减 $\sim 10\text{--}40\times$ |

<!--en:f3d02f2e-->
| **海岸线与能耗** | 算力 $\propto L^2$，I/O $\propto L$ | $1\text{ DRAM read} \approx 500\text{ FLOPs}$ | 屋脊拐点（$117\text{--}295\text{ FLOP/B}$）逐代攀升 |

<!--en:140ff3fb-->
| **扇区与行访问** | $t(n) = \alpha + n/\beta$，32 B 扇区 | 随机聚集慢 $\sim 10\times$ | 合并访存读取；磁盘数据按 $\ge 1\text{ MB}$ 分片打乱 |

<!--en:4d57db85-->
| **利特尔法则（SM）** | $\textrm{In-flight} = \beta \times \textrm{latency}$ | $\approx 250\text{ KB}$（$128$ 个 SM） | 内核须暴露足够线程束以隐藏 $250\text{ ns}$ DRAM 延迟 |

<!--en:ebf9d672-->
| **精度收窄** | $\textrm{Bytes} \div 2$，Tensor Core $P \times 2$ | `tf32` $83\text{ TF/s} \to$ `bf16` $165\text{ TF/s}$ | 同时加速访存受限与计算受限内核 |

<!--en:33127d6d-->
| **解码与扫描时间** | $\textrm{tok/s} \lesssim \beta / (2N + \textrm{KV})$ | $C/\beta \approx 24\text{ ms}$（满卡 $\sim 42\text{ tok/s}$） | 单流解码受访存限制；合批将强度提至 $I \approx B$ |
