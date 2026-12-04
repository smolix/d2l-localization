<!--en:a7514c01-->
# Delta 法则

<!--en:8c450eec-->
:numref:`sec_matrix-state` 中的加性矩阵记忆通过将 $\mathbf{v}_t \mathbf{k}_t^\top$ 叠加到 $\mathbf{S}_{t-1}$ 已有内容之上来存储每个新键值对。只要每个键只绑定一次，这种做法就能奏效。然而真实文本与代码频繁*重绑定*键：程序先赋值 `rate = 0.05`，稍后又更新为 `rate = 0.07`；故事中一名角色从巴黎迁往罗马。在加性写入下，查询一个被写入两次的键会返回新旧值之和，反复更新则会把最新值掩埋在陈旧值之下。固定大小的矩阵记忆怎样才能覆盖某个键下存储的值？

<!--en:dbcf1af4-->
答案是*先读后写*：先计算记忆当前对 $\mathbf{k}_t$ 的预测（$\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$），再仅写入预测误差 $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$。这一 *Delta 法则* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021` 在前向传播期间对平方召回损失 $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 执行一步在线梯度下降。下文我们将推导 Delta 法则的投影几何，在随机键与相关键上同时度量其重绑定收益与信号侵蚀代价，将其与标量衰减结合到经由分块三角求解 :cite:`Yang.Wang.Zhang.ea.2024` 计算的 `GatedDeltaNet` :cite:`Yang.Kautz.Hatamizadeh.2024` 中，最后以将序列记忆统一视为在线回归求解器的视角作结。

<!--en:addf4128-->
## 加性写入

<!--en:eddc9cf6-->
### 被写入两次的键

<!--en:a29e2b5a-->
首先我们来量化键被重绑定时加性写入的失效程度。若单位键 $\mathbf{k}$ 被依次写入 $R$ 次，对应值为 $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$，加性记忆将返回它们的无权之和：

<!--en:cff7d725-->
外加跨键干扰 $\sum_i (\mathbf{k}_i^\top \mathbf{k})\mathbf{v}_i$。标量衰减 $a_t \in (0, 1)$ 固然能相对于新值削弱旧值，但它会无差别地衰减*所有*同龄的键——让只写入过一次的事实与重绑定键的陈旧值以同样快的速度淡出（练习 :exref:`ex_dn-decay`）。

<!--en:f3e9a211-->
为了将重绑定与跨键干扰隔离开来，`overwrite_recall` 在 $\mathbb{R}^{64}$ 中测试 8 个两两标准正交的键，每个键写入 $R \in \{1, 2, 4, 8\}$ 次（值取自 32 向量单位码本），并统计 $\mathbf{S}\mathbf{k}$ 的最近码本邻居与最新值 $\mathbf{v}^{(R)}$ 相匹配的频率。

<!--en:b915f5a8-->
即使 $\mathbb{R}^{64}$ 中的 8 个标准正交键之间零干扰，加性召回率仍从 $R = 1$ 时的 $1.00$ 跌至 $R = 2$ 时的 $0.51$（在两个叠加值之间抛硬币）以及 $R = 8$ 时的 $0.21$（练习 :exref:`ex_dn-order`）。

<!--en:8acc7bc5-->
## 将写入视为梯度步

<!--en:bb340002-->
### Delta 法则

<!--en:f57461fa-->
为了在替换绑定到 $\mathbf{k}_t$ 的值的同时尽量不扰动其他方向，我们度量记忆在新到键值对 $(\mathbf{k}_t, \mathbf{v}_t)$ 上的平方预测误差：

<!--en:1e62642d-->
并以步长（*写入强度*）$\beta_t$ 执行一步梯度下降 $\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t \nabla_{\mathbf{S}} \ell_t(\mathbf{S}_{t-1})$：

<!--en:d9cace69-->
这就是 *Delta 法则* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021`：先读取当前预测 $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$，再叠加上秩一修正 $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$。注意这一梯度步发生在训练与推理阶段每个词元的*前向传播内部*。对于单位键 $\|\mathbf{k}_t\| = 1$，在 :eqref:`eq_dn-delta` 之后立即查询 $\mathbf{k}_t$ 会返回 $\mathbf{S}_t \mathbf{k}_t = (1 - \beta_t)\hat{\mathbf{v}}_t + \beta_t \mathbf{v}_t$——在 $\beta_t = 1$ 时是精确替换，在 $\beta_t \in (0, 1)$ 时则是凸混合。（相比之下，加性写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 是对线性对齐度 $\mathbf{v}_t^\top \mathbf{S}\mathbf{k}_t$ 的梯度上升步，不存在饱和点。）

<!--en:76991b4b-->
### 状态转移

<!--en:1fe3a9c3-->
从 :eqref:`eq_dn-delta` 中提取公因子 $\mathbf{S}_{t-1}$，即可显露作用于既有记忆的矩阵转移：

<!--en:32eb5d1a-->
对于单位键 $\mathbf{k}_t$，对称矩阵 $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 保持与 $\mathbf{k}_t$ 正交的整个子空间不变（特征值 $1$），并将沿 $\mathbf{k}_t$ 方向的分量按特征值 $1 - \beta_t$ 缩放（:numref:`fig_dn-geometry`）：

<!--en:a57359f2-->
- $\beta_t = 0$：恒等变换（不写入）；

<!--en:1f04d7b4-->
- $\beta_t \in (0, 1)$：沿 $\mathbf{k}_t$ 方向部分收缩；

<!--en:fe753b0e-->
- $\beta_t = 1$：正交投影 $\mathbf{I} - \mathbf{k}_t \mathbf{k}_t^\top$，在写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 之前完全擦除 $\mathbf{k}_t$ 分量；

<!--en:e62cd025-->
- $\beta_t = 2$：Householder 反射 $\mathbf{I} - 2\mathbf{k}_t \mathbf{k}_t^\top$（特征值 $-1$），翻转沿 $\mathbf{k}_t$ 方向的符号。

<!--en:c79aec36-->
![转移矩阵 $\mathbf{I} - \beta\mathbf{k}\mathbf{k}^\top$ 作用于由单位键 $\mathbf{k}$ 与一正交方向所张平面内的向量 $\mathbf{s}$。沿 $\mathbf{k}$ 的分量乘以 $1 - \beta$：$\beta = 0$ 时保持不变，$\beta = 0.5$ 时减半，$\beta = 1$ 时擦除，$\beta = 2$ 时反向；正交分量保持不变。](../img/mdl-modernrnn-delta-geometry.svg)

<!--en:aec4f32b-->
特征值 $1 - \beta_t\|\mathbf{k}_t\|^2$ 带来两项推论：

<!--en:bcc7b4af-->
1. **单位范数键防止不稳定**：当 $\|\mathbf{k}_t\| = 1$ 且 $\beta_t \in [0, 2]$ 时，转移矩阵的所有特征值均位于 $[-1, 1]$ 内，因此齐次记忆状态绝不会呈几何级数爆炸。

<!--en:cbc20745-->
2. **负特征值解锁模 2 计数（奇偶校验）**：当 $\beta_t \in [0, 1]$ 时，所有转移特征值均非负，在有限精度下无法在任意长度序列上追踪奇偶性 :cite:`Grazzi.Siems.Franke.ea.2025`。将 $\beta_t$ 扩展至 $2$ 允许引入反射（特征值 $-1$），每遇到一个被计数的词元就翻转存储的状态，从而在任意长度上计算精确奇偶性。:numref:`subsec_dn-state-tracking` 将检验训练好的网络层能否学到这一解法。

<!--en:c0e1690e-->
### 修正的代价

<!--en:1d613e91-->
在标准正交键上，$\beta_t = 1$ 能够擦除重绑定键的陈旧值而不触动其他任何键。但当 $n > d_k$ 或键为随机单位向量、导致不同键 $\mathbf{k}_i$ 与 $\mathbf{k}_t$ 存在非零重叠 $\mathbf{k}_t^\top \mathbf{k}_i$ 时会发生什么？后续沿 $\mathbf{k}_t$ 的每一步 Delta 更新都会投影掉 $\mathbf{v}_i \mathbf{k}_i^\top$ 在 $\mathbf{k}_t$ 方向的分量，每步将键 $i$ 已存信号缩小 $1 - (\mathbf{k}_t^\top \mathbf{k}_i)^2 \approx 1 - 1/d_k$——因此经过 $m$ 次后续写入后，旧键值对的信号仅余 $(1 - 1/d_k)^m \approx e^{-m/d_k}$。

<!--en:7e6fe857-->
为了看清定向擦除何时有益、何时有害，`delta_rule(beta)` 实现了在线 Delta 写入，`correction_cost` 则在宽度 $d = 64$ 下跨多轮写入与不同键相关性测量平方读取误差和最近邻召回率：

<!--en:1441e30b-->
我们在三种情形下对比四种记忆法则（`additive`、`delta, β = 1`、`delta, β = 0.5` 以及离线 `least squares`，后者调用 `np.linalg.lstsq` 同时在所有键值对上最小化 $\sum_{s} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$）：（1）8 个标准正交键各写入 4 次，（2）$n \in \{32, 64, 128, 256\}$ 个独立随机单位键各写入一次，以及（3）64 个相关键（$\rho = 0.5$）各写入一次：

<!--en:d27535cd-->
表格凸显了在线投影的权衡：

<!--en:9033da41-->
- **重绑定（`8 orthonormal keys, 4 writes`）**：`delta` 在 $\beta = 1$ 与 $\beta = 0.5$ 下均达到 $1.00$ 召回率（平方误差分别为 $0.00$ 与 $0.33$），而 `additive` 与无权 `least squares` 将绑定到同一键的 4 个值取平均，得分仅为 $0.28$。

<!--en:359c6209-->
- **相关键（`64 keys, ρ = 0.5`）**：由于每个键都共享同一方向，`additive` 将所有值堆叠到该共享分量上（平方误差 $5.82$，召回率 $0.54$），而 `delta` 在写入前先减去沿共享方向的预测（$\beta = 1$ 时召回率 $0.77$，$\beta = 0.5$ 时达 $0.89$）。

<!--en:ed75b2fa-->
- **拥挤的独立键（`128 keys`、`256 keys`）**：此处 `delta, β = 1` 的平方误差低于 `additive`（$n = 128$ 时为 $1.06$ 对 $1.99$），但最近邻召回率却*更低*（$0.53$ 对 $0.96$）。原因在于将旧读出向 $\mathbf{0}$ 收缩会把它们的平方误差压低至 $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ 附近，却同时侵蚀了早期键值对相对于较新键值对的信号。改用更温和的步长 $\beta = 0.5$ 同时恢复了更低的平方误差（$0.67$）与高得多的召回率（$0.82$），这促使我们将 $\beta_t$ 设为输入依赖门，使网络在覆盖重绑定键时采用 $\beta_t \approx 1$，而在累积事实时采用较小的 $\beta_t$。

<!--en:e86329ae-->
## 门控 DeltaNet

<!--en:8fbf6ef5-->
### 衰减与修正

<!--en:dfe58852-->
由于 Delta 法则仅沿当前键 $\mathbf{k}_t$ 修改 $\mathbf{S}_{t-1}$，与近期键正交的方向绝不会自行衰减。*门控 DeltaNet* :cite:`Yang.Kautz.Hatamizadeh.2024` 将输入依赖的标量衰减 $a_t \in (0, 1)$（用于全局遗忘）与 Delta 法则的秩一定向更新（用于定向覆盖键）结合起来：

<!--en:5e0c0ee7-->
两个门各司其职，它们的联合取值赋予该层三种处理新键值对的方式（:numref:`fig_dn-gate-modes`）。当 $a_t$ 接近零时，该层清空此前存储的全部内容，仅保留新键值对，这是应对主题切换的正确方式。当 $a_t \approx 1$ 且 $\beta_t = 1$ 时，它替换当前键下的值而保持正交键不动，正如上文的重绑定测试所示。当 $a_t \approx 1$ 且 $\beta_t$ 较小时，它仅将读出向新值移动一小步，从而使相似键下的多次写入趋于平均而非仅由最后一次胜出。

<!--en:ea903058-->
![门控 DeltaNet 在三种门控设定下于 $2 \times 2$ 记忆上的单步更新。箭头表示沿当前键 $\mathbf{k}_t$（蓝色）与正交键（紫色）的读出，虚线为更新前，实线为更新后。接近零的衰减 $a_t$ 清空记忆，仅留新键值对；当 $a_t \approx 1$ 时，写入强度 $\beta_t = 1$ 将 $\mathbf{k}_t$ 下的值替换为 $\mathbf{v}_t$ 并保持另一键不变，而较小的 $\beta_t$ 仅将读出向 $\mathbf{v}_t$ 移动一部分。](../img/mdl-modernrnn-gated-delta-modes.svg)

<!--en:5dbd7fcc-->
### 分块计算

<!--en:1e26dab2-->
由于转移 $a_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$ 是一个 $d_k \times d_k$ 矩阵而非标量，朴素的词元级扫描会以 $O(T d_k^3)$ 的代价连乘 $d_k \times d_k$ 矩阵。:citet:`Yang.Wang.Zhang.ea.2024` 展示了如何借助 *WY 表示*在大小为 $m$ 的块上求值 :eqref:`eq_dn-gated`。将 :eqref:`eq_dn-gated` 改写为带衰减的加性更新 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$，其中*有效修正值* $\mathbf{u}_t = \beta_t(\mathbf{v}_t - a_t \mathbf{S}_{t-1}\mathbf{k}_t)$。在以初始状态 $\mathbf{S}_0$ 起始的长度为 $m$ 的块内，展开 $a_t \mathbf{S}_{t-1}\mathbf{k}_t = \gamma_t \mathbf{S}_0 \mathbf{k}_t + \sum_{s < t} L_{ts}(\mathbf{k}_s^\top \mathbf{k}_t)\mathbf{u}_s$（其中 $L_{ts} = \prod_{r=s+1}^t a_r$，$\gamma_t = \prod_{r=1}^t a_r$），即得关于该块修正值 $\mathbf{u}_1, \ldots, \mathbf{u}_m$ 的严格下三角 $m \times m$ 线性方程组：

<!--en:03c87c24-->
由于右端项关于 $\mathbf{S}_0$ 是仿射的，`delta_rule_writes` 在所有块和所有头上并行求解单位下三角 $m \times m$ 方程组 $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ 的两个右端项，得到 $\mathbf{W} = \mathbf{M}^{-1}(\boldsymbol{\beta} \odot \mathbf{V})$ 与 $\mathbf{Z} = \mathbf{M}^{-1}((\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K})$，从而一旦已知 $\mathbf{S}_0$ 即可算出 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$。

<!--en:38c5a861-->
将 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 代入块末状态 $\mathbf{S}_m = \gamma_m \mathbf{S}_0 + \mathbf{U}^\top \mathbf{D}\mathbf{K}$（其中 $\mathbf{D}$ 是到块末的衰减构成的对角矩阵），便将块转移表达为跨 $T / m$ 个块的仿射矩阵循环：

<!--en:82ede4ce-->
在 $T / m$ 个块上扫描 $(\mathbf{A}, \mathbf{W}^\top \mathbf{D}\mathbf{K})$ 仅需 $(T/m) d_k^3$ 次运算（当 $m \approx d_k$ 时与块内 $O(T d_k^2)$ 矩阵乘法相匹配），随后只需一次批量矩阵乘法即可求出 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 及全部输出 $\mathbf{Y}$。

<!--en:90e5770f-->
为验证 `chunked_delta_rule`，我们先实现逐词元顺序参考实现 `delta_rule_recurrent`：

<!--en:1e07fc2a-->
下面我们在长度为 $T = 256$、键经单位归一化的随机序列上，对比块大小 $m \in \{16, 64\}$ 的 `chunked_delta_rule` 与 `delta_rule_recurrent`：

<!--en:1a831ded-->
分块算法与词元级循环吻合至 $\sim 10^{-7}$ 相对误差。

<!--en:2cdc020d-->
### 网络层设计

<!--en:f9495a07-->
`GatedDeltaNet` 继承自 `d2l.GatedLinearAttention`（:numref:`sec_matrix-state`），仅新增写入强度投影 `W_beta`（每头 $\beta_{t,h} = \sigma(\mathbf{w}_{\beta,h}^\top \mathbf{x}_t + b_{\beta,h}) \in (0, 1)$），并覆写 `memory` 以调用 `chunked_delta_rule`。其余所有组件（宽度为 4 的因果卷积、$\ell_2$ 归一化的查询与键、逐头标量衰减、逐头 RMS 规范化以及 SiLU 输出门）完全一致。

<!--en:08491a83-->
### 重绑定

<!--en:b55ef495-->
训练好的 `GatedDeltaNet` 层能否在 `GatedLinearAttention` 吃力的键重绑定任务上实现覆盖？我们在 `d2l.associative_recall` 上测试单块 `SeqLM`（$d = 64$，4 个 16 维头，初始衰减时间尺度 $[256, 2048]$），任务包含从 128 个键中抽取的 16 个键和 16 类值，其中 8 个键在初次绑定仅 2 次写入后即被重绑定为新值（`num_rebound=8, gap=2`）。保持较短间隔可确保两次绑定的年龄几乎相同，使基于年龄的全局衰减难以在不遗忘单次写入键的前提下区分新旧值。（这里使用单块，是因为两块加性模型可以跨深度近似一步 Delta 更新；参见练习 :exref:`ex_dn-rebinding`。）

<!--en:5a3d9dae-->
借助 `recall_by_kind` 分别统计重绑定键（`rebound`）与仅写入一次的键（`~rebound`）上的准确率，我们在 16 对重绑定任务上对 `GatedLinearAttention` 与 `GatedDeltaNet` 各训练两个随机种子：

<!--en:f35b0ad3-->
仅增加含 260 个参数的 `W_beta` 投影，就将重绑定键的召回率从约 $0.9$（`gated linear attention`）提升至 $0.96$ 及以上（`Gated DeltaNet`），使重绑定键与单次写入键之间的差距缩小至约 $2$ 个百分点以内。

<!--en:7df486a6-->
### 状态追踪

<!--en:74e16226-->
至此的所有实验都要求记忆存储某些信息并在稍后取回。另一类截然不同的需求是*追踪*可能被每个词元改变的状态：经过一系列交换后哪个杯子藏着球、引号当前是否处于开启状态，或者在最简单的情形下，目前已读到的 1 的个数是奇数还是偶数。奇偶校验只需 1 比特状态：遇到 1 就翻转，遇到 0 则保持不变。这里无需长期记忆任何特定内容，但也不能漏掉任何一位，因为漏掉一位就会让之后的所有答案全部出错。

<!--en:5c22d934-->
GRU 像程序一样解决这一任务：它的门能看到前一状态 $\mathbf{h}_{t-1}$，因此单步即可计算“若输入为 1 则翻转”。本章的线性循环为了并行训练而放弃了这一点：它们的衰减与写入仅取决于输入本身（:numref:`sec_linear-recurrence`）。为了翻转存储的比特，这类循环必须将状态的某个坐标乘以负数，而 minGRU 的衰减 $\mathbf{z}_t \in (0, 1)$ 只能缩小坐标却永远无法改变其符号。只要写入强度是 sigmoid，Delta 法则同样受限于此，因为转移 :eqref:`eq_dn-transition` 沿键方向的特征值 $1 - \beta_t \in (0, 1)$。当 $\beta_t \in (0, 2)$ 时，特征值可以达到 $-1$。一个在每次遇到 1 时以 $\beta_t = 2$ 在固定键 $\mathbf{k}$ 下写入值 $\mathbf{v}$、遇到 0 时不写入的层，在每次遇到 1 时会按 $\mathbf{S}_t\mathbf{k} = 2\mathbf{v} - \mathbf{S}_{t-1}\mathbf{k}$ 改变读出。从空记忆出发，读出在 $2\mathbf{v}$ 与 $\mathbf{0}$ 之间交替，这正是奇偶校验。

<!--en:1841b126-->
这一构造固然存在，但训练过程能否找到它？我们采用 :citet:`Grazzi.Siems.Franke.ea.2025` 在该任务上的深度设定，在 64 比特随机串上训练宽度为 64 的两块 `d2l.SeqLM`，要求每步输出截至当前的比特奇偶性；随后在 256 比特串上测试，以区分真正学到规则的模型与仅拟合了训练长度的模型。四个混合器同台竞技：GRU、minGRU、`GatedDeltaNet` 以及将写入强度 sigmoid 翻倍（其余完全相同）的 `GatedDeltaNetReflect`。若上述论断正确，GRU 与 $\beta_t \in (0, 2)$ 的层应在所有位置（包括超出训练长度的位置）全部正确，而 minGRU 与 sigmoid Delta 法则应当失败，一旦序列超出训练长度便跌回随机猜测水平 $0.5$。

<!--en:504dc123-->
我们对每个混合器运行两次训练，并报告训练长度内位置 1–64 与长度外位置 65–256 的准确率：

<!--en:89905f1c-->
GRU 在两次运行中无论训练长度内外均在每个位置完全正确。minGRU 与 sigmoid Delta 法则则不然：在前 64 个位置上它们高于随机猜测（minGRU 略高于 $0.5$，门控 DeltaNet 约为 $0.75$ 到 $0.8$），但两者都未学到规则——超过位置 64 后两者均跌至 $0.50$，等同于抛硬币。将写入强度翻倍彻底改变了局面：`GatedDeltaNetReflect` 在训练长度上达到 $1.00$，并在延伸至 256 比特时保持这一准确率。这是典型结果而非侥幸：在另外约五十次运行中，除一次外其余全部实现了这种泛化，而那唯一一次例外在位置 64 之后仍取得了约 $0.9$ 的准确率。由此可见，线性本身并非障碍；线性循环放弃的是依赖状态的更新，而矩阵记忆能否照样追踪状态，取决于其转移矩阵的特征值范围。minGRU 既没有负特征值，也没有能看见状态的门，即使叠加第二个模块也补不上缺失的负号，因此模型失败。

<!--en:c4603589-->
不过反射机制相当精细：翻倍的 sigmoid 只能逼近 $\beta_t = 2$，因此每次翻转仍会略微缩小存储的比特，未能足够逼近 2 的运行在长串上会损失准确率（练习 :exref:`ex_dn-parity`）。更复杂的状态追踪（如在多次交换中追踪多个杯子）则需要在每个词元上执行不止一次反射。

<!--en:31afd808-->
## 将记忆视为回归

<!--en:e4d09b7e-->
退一步看，本章中的每一种矩阵记忆乃至 softmax 注意力，都可以理解为在读取序列的过程中实时拟合一个从键 $\mathbf{K}_t \in \mathbb{R}^{t \times d_k}$ 到值 $\mathbf{V}_t \in \mathbb{R}^{t \times d_v}$ 的回归预测器 :cite:`Wang.Shi.Fox.2025`。$\sum_{s \le t} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ 的精确线性最小二乘极小化器为：

<!--en:4251c516-->
其中当 $t < d_k$ 时以伪逆替代 $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$。观察 :eqref:`eq_dn-least-squares` 中的两个因子（:numref:`tab_dn-regression`）：

<!--en:7943d2dd-->
- **线性注意力**仅保留第一个因子，即未归一化的交叉矩 $\mathbf{V}_t^\top \mathbf{K}_t = \sum_{s \le t} \mathbf{v}_s \mathbf{k}_s^\top$，省略了用于对重叠键去相关的 Gram 矩阵逆 $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$。

<!--en:af53bcef-->
- **Delta 法则**在每个词元上朝着 :eqref:`eq_dn-least-squares` 执行一步在线随机梯度下降，而**门控 DeltaNet** 则在每步之前额外引入权重衰减（$a_t < 1$）。将显式梯度步替换为近端隐式步 $\arg\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 会得到 Longhorn :cite:`Liu.Wang.Wu.ea.2024` 的归一化步长 $\beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$（练习 :exref:`ex_dn-implicit`），而显式维护 $(\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$ 则得到递推最小二乘（练习 :exref:`ex_dn-rls`）。

<!--en:83f55fe6-->
- **Softmax 注意力**在查询时对全部已存键值对执行*非参数* Nadaraya–Watson 核回归（:numref:`sec_attention-pooling`），避免了参数化压缩，代价是 $O(t)$ 的 KV 缓存。

<!--en:ab92c337-->
精确拟合也可以逐对实时更新。每一对新键值仅以秩一项 $\mathbf{k}_t\mathbf{k}_t^\top$ 改变 $\mathbf{K}_t^\top \mathbf{K}_t$，因此 Sherman–Morrison 公式（:numref:`subsec_mdl-block-matrices`）无需重新求逆即可更新逆矩阵。这正是递推最小二乘，它在记忆矩阵之外额外携带一个大小为 $d_k \times d_k$ 的第二状态（练习 :exref:`ex_dn-rls`）。

<!--en:c87f7ae0-->
:将记忆视为对已读键值对的回归。

<!--en:99d76f8d-->
| 记忆 | 拟合对象 | 更新方式 | 状态 |

<!--en:e898c6e8-->
| Softmax 注意力 | 所有值的核加权平均 | 查询时计算 | 全部键值对 |

<!--en:496a3722-->
| 线性注意力 | $\mathbf{V}^\top\mathbf{K}$，不含键修正的最小二乘 | 每对一次加法 | $d_v \times d_k$ |

<!--en:bb77d212-->
| 门控线性注意力 | 同上，更偏重近期键值对 | 每对一次加法 | $d_v \times d_k$ |

<!--en:1e980258-->
| Delta 法则 | 近似最小二乘 | 每对一步梯度更新 | $d_v \times d_k$ |

<!--en:c5cb210f-->
| 门控 DeltaNet | 近似带权重衰减的最小二乘 | 每对一步梯度更新 | $d_v \times d_k$ |

<!--en:de31b8ab-->
在所有这些架构中，学习都在两个时间尺度上运行：状态 $\mathbf{S}_t$ 的*快权重*在前向传播中拟合当前上下文的键值关联，而网络的*慢权重*（$\mathbf{W}_{qkv}, \mathbf{W}_a, \mathbf{W}_\beta, \ldots$）则跨序列通过反向传播训练，以生成使该在线拟合行之有效的键、值、查询与步长。然而即便采用最优写入法则，$d_v \times d_k$ 矩阵的秩与比特容量依然有限；:numref:`sec_hybrids` 将度量这一硬上限，并展示如何通过穿插少量全注意力层来突破它。

<!--en:30ac03ff-->
## 小结

<!--en:644547ce-->
由于加性矩阵记忆会对同一键的所有写入直接叠加，查询重绑定键时会返回新旧值之和。Delta 法则先读取当前预测 $\mathbf{S}_{t-1}\mathbf{k}_t$ 再写入，仅叠加误差修正 $\beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$——即 $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 上的一步在线梯度下降，其转移矩阵 $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 沿 $\mathbf{k}_t$ 选择性地收缩记忆。尽管在键被重绑定或相关时定向擦除优于加性写入，但在大量随机键重叠时激进擦除（$\beta_t = 1$）会侵蚀早期信号。`GatedDeltaNet` 将输入依赖的写入强度 $\beta_t$ 与逐头标量衰减 $a_t$ 结合，并通过下三角求解（`delta_rule_writes`）与块级扫描（`chunked_delta_rule`）在并行分块中求值该循环，在联想回忆中可靠地找回重绑定键。

<!--en:2294243a-->
## 练习

<!--en:abdd1c3b-->
1. **顺序无关性**。 证明一系列写入之后的加性记忆不依赖于写入顺序。由此得出结论：无论读出法则多么巧妙，都无法仅凭加性记忆恢复同一键下写入的 $R$ 个值中的最新值，并计算当这 $R$ 个值互不相同时最优法则所能达到的召回率。当码本从 32 个值扩大到 1,024 个值时，八次写入后的实测召回率会如何变化？为什么？
   :exlabel:`ex_dn-order`

<!--en:00fc44cb-->
1. [code] **以衰减代替修正**。 为 `overwrite_recall` 的加性写入加入常数衰减 $\mathbf{S} \leftarrow a\mathbf{S} + \mathbf{v}\mathbf{k}^\top$。
    1. 对 $R = 2, 4, 8$，求使最新值至少有 95% 概率被召回的最大衰减 $a$。为什么该答案取决于同一键两次写入之间相隔的写入次数？为什么在此测试中更小的衰减从不造成损害？
    1. 现在将标准正交键替换为宽度 64 下的 16 个随机单位键。像之前一样将其中 8 个键重写 $R$ 次，其余 8 个键在开头仅写入一次，并在末尾测量两类键的召回率。哪一种写入法则能同时兼顾两类键？
   :exlabel:`ex_dn-decay`

<!--en:e3c84f91-->
1. **隐式步**。 证明 $\tfrac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \tfrac{\beta}{2}\|\mathbf{S}\mathbf{k} - \mathbf{v}\|^2$ 的极小化器为 $\mathbf{S}_{t-1} - \frac{\beta}{1 + \beta\|\mathbf{k}\|^2} (\mathbf{S}_{t-1}\mathbf{k} - \mathbf{v})\mathbf{k}^\top$。（提示：令梯度为零，再右乘 $\mathbf{k}$ 先求出 $\mathbf{S}\mathbf{k}$。）给出其转移矩阵的特征值，并证明该步仅在 $\beta \to \infty$ 的极限下精确召回新键值对。
   :exlabel:`ex_dn-implicit`

<!--en:8eea3d19-->
1. [code] **递推最小二乘**。 当 $\lambda \to 0$ 时趋近于 :eqref:`eq_dn-least-squares` 的正则化最小二乘拟合，如果记忆同时维护 $\mathbf{P}_t = (\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$，便可逐对更新。
    1. 利用 :numref:`subsec_mdl-block-matrices` 中的 Sherman–Morrison 公式推导新键值对到来后 $\mathbf{P}_t$ 与 $\mathbf{S}_t$ 的更新式，并证明 $\mathbf{S}_t$ 的更新是一种沿 $\mathbf{P}_t\mathbf{k}_t$ 而非 $\mathbf{k}_t$ 写入的 Delta 法则。与 Delta 法则的 $d_v d_k$ 相比，状态如今保存多少个数值？
    1. 实现该算法并在覆盖测试中与 Delta 法则比较。为什么对所有键值对拟合最优的递推最小二乘反而难以召回最新值？怎样可以修复？
   :exlabel:`ex_dn-rls`

<!--en:78302446-->
1. [code] **奇偶校验**。 ● `GatedDeltaNet` 的写入强度采用 sigmoid，因此其转移沿键方向的特征值 $1 - \beta_t$ 落在 $(0, 1)$ 内；将 $\sigma(\cdot)$ 换为 $2\sigma(\cdot)$ 后则落在 $(-1, 1)$ 内。
    1. 即便如此，训练好的层也只能逼近 $\beta_t = 2$。在 :numref:`subsec_dn-state-tracking` 的奇偶构造中，设每个被计数词元上 $\beta = 2 - \epsilon$，证明经过 $n$ 个被计数词元后读出为 $\big(1 - (\epsilon - 1)^n\big)\mathbf{v}$。奇数次与偶数次计数后的读出之差衰减得有多快？当 $\epsilon = 0.01$ 时，经过多少个被计数词元后该差值低于 $\|\mathbf{v}\|$ 的 1%？这对有限精度读出意味着什么？
    1. :numref:`subsec_dn-state-tracking` 在训练长度的四倍上测试了模型。重新训练 `Gated DeltaNet, 2σ` 并在 1,024 比特与 4,096 比特串上测试。准确率从多长开始下降？该长度与你在第一部分的答案是否一致？
   :exlabel:`ex_dn-parity`

<!--en:23506d47-->
1. [code] **重绑定的其他途径**。 重绑定实验固定了三项设定，使得只有写入法则能够修正旧值。逐一放宽它们并解释每次的结果。
    1. 通过覆写门控线性注意力的 `decays` 方法（返回 $\log a_t$）使其返回同形状全零张量来关闭衰减（即全部 $a_t = 1$），然后重新训练。重写键与单次写入键的召回率分别如何变化？
    1. 恢复衰减，并允许每次重写出现在之后的任意位置（在 `task` 中设 `gap=None`）。两层之间的差距是否缩小？结合两个值的年龄予以解释。
    1. 将两层均改为两块而非单块后重新训练。两层加性模块如何协同修正一个值？
   :exlabel:`ex_dn-rebinding`

<!--en:e74aae10-->
[讨论](https://d2l.discourse.group/t/36784)

<!--en:6f6e76f7-->
Delta 法则与门控 DeltaNet<br>**先读后写误差修正 · Householder 投影几何 · 分块 WY 三角求解 · 作为在线回归的记忆**

<!--en:149202ac-->
::: {.slide title="为何加性矩阵记忆在重绑定键上失效"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:6ba14efa-->
程序与叙事不断更新状态（`rate = 0.05` $\to$ `rate = 0.07`，或角色从巴黎迁往罗马）。当单位键 $\mathbf{k}$ 被依次写入 $R$ 次、对应值为 $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$ 时，加性记忆返回的是它们的无权叠加：

<!--en:cb551021-->
在 $\mathbb{R}^{64}$ 中测试 $8$ 个两两标准正交的键（零跨键干扰），每个键各写入 $R \in \{1, 2, 4, 8\}$ 次：

<!--en:aa850fde-->
即便维度是键数的 $8\times$，最新值的加性召回率在 $R = 2$ 时就跌至抛硬币水平（$0.51$），在 $R = 8$ 时跌至 $0.21$。全局衰减 $a_t < 1$ 只能通过无差别地使*所有*键衰老来淡化旧值。

<!--en:046c7199-->
::: {.slide title="Delta 法则：召回损失上的一步在线梯度下降"}

<!--en:f42cfda6-->
[先读后写]{.kicker}

<!--en:6c14dae3-->
- **先读后写**：先读取预测 $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$，再写入缩放后的误差残差 $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$。

<!--en:6002e646-->
- **$\beta_t = 1$ 时精确替换**：当 $\|\mathbf{k}_t\| = 1$ 时，一步即可使 $\mathbf{S}_t \mathbf{k}_t = \mathbf{v}_t$。

<!--en:e1d289da-->
::: {.slide title="Delta 转移矩阵的投影几何"}

<!--en:7e4ea30e-->
[定向擦除]{.kicker}

<!--en:30cb410d-->
从 Delta 更新中提取 $\mathbf{S}_{t-1}$ 即可显露右乘的状态转移矩阵：

<!--en:12dd69bc-->
对于单位键 $\|\mathbf{k}_t\| = 1$，$\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 在 $(d_k - 1)$ 维子空间 $\mathbf{k}_t^\perp$ 上的特征值为 **$1$**，沿 $\mathbf{k}_t$ 方向的特征值为 **$1 - \beta_t$**：

<!--en:1e237e32-->
- **$\beta_t = 0$**：恒等矩阵 $\mathbf{I}$（记忆不变）。

<!--en:c73bdf92-->
- **$\beta_t \in (0, 1)$**：沿 $\mathbf{k}_t$ 部分收缩。

<!--en:c91fd284-->
- **$\beta_t = 1$**：正交投影 $\mathbf{I} - \mathbf{k}_t\mathbf{k}_t^\top$（写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 前彻底擦除 $\mathbf{k}_t$ 分量）。

<!--en:37a8eb53-->
- **$\beta_t = 2$**：Householder 反射 $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$（特征值 $-1$，翻转沿 $\mathbf{k}_t$ 的符号）。

<!--en:c8f2b5b0-->
::: {.slide title="单位键稳定性与 Householder 奇偶反射"}

<!--en:add1fec0-->
[谱性质]{.kicker}

<!--en:560229c2-->
- **必须对键做 $\ell_2$ 归一化**：沿 $\mathbf{k}_t$ 的特征值 $\lambda_{\mathbf{k}} = 1 - \beta_t\|\mathbf{k}_t\|^2$ 仅在 $\|\mathbf{k}_t\| = 1$ 时对 $\beta_t \in [0, 2]$ 保持在 $[-1, 1]$ 内。

<!--en:c175820e-->
- **负特征值解锁奇偶校验**：正衰减 $a_t > 0$ 无法模 $2$ 计数；在 $\beta_t = 2$ 处，Householder 反射（$\lambda_{\mathbf{k}} = -1$）使读出在 $\mathbf{0} \leftrightarrow 2\mathbf{v}$ 间翻转。

<!--en:37abad06-->
::: {.slide title="修正的隐性代价：信号侵蚀"}

<!--en:c035ecef-->
[拥挤的随机键]{.kicker}

<!--en:047642b0-->
- **连带收缩**：后续每个随机单位键 $\mathbf{k}_s$ 与 $\mathbf{k}_i$ 的期望平方重叠为 $1/d_k$，每步将 $\mathbf{v}_i$ 缩小 $1 - 1/d_k$。

<!--en:3068966a-->
- **拥挤衰减**：以 $\beta = 1$ 经历 $m = 2d_k$ 次随机写入后，早期信号被侵蚀至 $e^{-2} \approx 13.5\%$。

<!--en:d926a87d-->
::: {.slide title="在三种情形下对比四种写入法则" layout="code"}

<!--en:b8ef1134-->
[加性写入、Delta 法则与最小二乘]{.kicker}

<!--en:c4fb8137-->
在宽度 $d = 64$ 下对比 `additive`、`delta, β = 1`、`delta, β = 0.5` 与离线 `least squares`（$\mathbf{S}^\star = \mathbf{V}^\top \mathbf{K}(\mathbf{K}^\top \mathbf{K})^+$，同时拟合所有键值对）：

<!--en:f14e0e5a-->
::: {.slide title="定向擦除何时有益——以及为何 βt 必须可学习"}

<!--en:2cc16424-->
[解读写入法则对比表]{.kicker}

<!--en:ab32d595-->
该基准揭示了三种截然不同的情形，促使我们学习输入依赖门 $\beta_t \in (0, 1)$：

<!--en:ff529376-->
1. **键重绑定（`8 orthonormal keys, 4 writes`）**：`delta`（$\beta = 1$ 或 $0.5$）对最新值达到 **$1.00$ 召回率**，而 `additive` 与无权 `least squares` 将绑定到每个键的 $4$ 个值取平均（$0.28$）。

<!--en:de46967a-->
2. **相关键（`64 keys, ρ = 0.5`）**：`additive` 将所有值堆叠到共享键方向上（误差 $5.82$，召回率 $0.54$），而 `delta` 在写入前先减去沿共享方向的预测（$\beta = 0.5$ 时召回率达 **$0.89$**）。

<!--en:ba406d64-->
3. **拥挤的独立键（`128 keys`、`256 keys`）**：在 $n = 128$ 处，`delta, β = 1` 的平方误差*低于* `additive`（$1.06$ 对 $1.99$），但召回率却*更差*（$0.53$ 对 $0.96$），因为将旧读出向 $\mathbf{0}$ 收缩会把平方误差压在 $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ 附近，同时侵蚀早期信号。将步长减半至 $\beta = 0.5$ 可恢复 **$0.82$ 召回率**与 **$0.67$ 平方误差**。

<!--en:2141b3e2-->
::: {.slide title="门控 DeltaNet：全局衰减与定向覆盖"}

<!--en:3792beea-->
[门控 DeltaNet 循环]{.kicker}

<!--en:954507c4-->
- **三种工作模式（Yang 等，2024）**：
  1. **全局清空（$a_t \to 0$）**：在主题边界处清零整个矩阵。
  2. **定向键更新（$a_t \approx 1, \beta_t \to 1$）**：覆盖 $\mathbf{k}_t$ 同时保留 $\mathbf{k}_t^\perp$。
  3. **温和累积（$a_t \approx 1, \beta_t \approx 0.2$）**：低侵蚀的联想写入。

<!--en:fdc094b9-->
::: {.slide title="借助下三角求解（WY 形式）实现分块计算"}

<!--en:39be9e78-->
[块内三角线性系统]{.kicker}

<!--en:5ced0d7e-->
- **WY 表示**：利用修正后的值 $\mathbf{u}_t$，将 Delta 循环改写为 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$。

<!--en:55dac04e-->
- **并行 $m \times m$ 三角求解**：在所有块上并行求解 $\mathbf{M}\mathbf{W} = \boldsymbol{\beta} \odot \mathbf{V}$ 与 $\mathbf{M}\mathbf{Z} = (\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K}$，进而得到 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$。

<!--en:fbc50197-->
::: {.slide title="块间矩阵扫描与数值验证"}

<!--en:eceb3ce9-->
[分块算法验证]{.kicker}

<!--en:b8891f38-->
将 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 代入块末状态，即可得到跨 $T/m$ 个块的仿射矩阵循环：

<!--en:7941f9e5-->
- **均衡复杂度**：跨 $T/m$ 个块复合 $\mathbf{A}^{(c)}$ 耗费 $(T/m)d_k^3$ 次浮点运算——只要块大小 $m \approx d_k$，就与块内 $O(T d_k^2)$ GEMM 相匹配。

<!--en:a0132ae6-->
::: {.slide title="将 GatedDeltaNet 实现为 GLA 的即插即用子类"}

<!--en:597bc086-->
[简洁的面向对象设计]{.kicker}

<!--en:9c8d1db4-->
由于 `GatedLinearAttention`（§{sec_matrix-state}）已将状态循环隔离在 `memory(X, Q, K, V, log_a)` 中，`GatedDeltaNet` 只需添加一个线性投影 `W_beta`（$d \to h$）并覆写 `memory`：

<!--en:c98a55d1-->
其余所有组件（宽度为 4 的因果卷积、$\ell_2$ 归一化的查询与键、对数均匀头衰减初始化、逐头 RMSNorm 以及 SiLU 输出门控）均原样继承。

<!--en:383f1923-->
::: {.slide title="键重绑定实验：短间隔覆盖"}

<!--en:edf40355-->
[重绑定基准结果]{.kicker}

<!--en:c17b2812-->
我们在 $16$ 对联想回忆任务上对比单块 `GatedLinearAttention` 与单块 `GatedDeltaNet`（$d = 64$，$4$ 个 $16 \times 16$ 的头），其中 $16$ 个键中的 $8$ 个在初次绑定仅 **`gap=2` 次写入后**就被重绑定为新值：

<!--en:81718780-->
- **为何 `gap=2` 能隔离 Delta 法则**：当一个键在首次绑定仅 $2$ 对之后就被覆盖，两次绑定的年龄几乎相同——因此全局衰减 $a_t$ 无法在不擦除更早单次写入键的前提下淡化旧值。

<!--en:f18a6bdc-->
- **可靠覆盖**：增加含 $260$ 个参数的 `W_beta` 投影即可使重绑定键准确率在各次运行中升至 **$0.96$ 及以上**，领先于 `GatedLinearAttention`（约 $0.9$），并与单次写入准确率相差在约 $2$ 个百分点以内。

<!--en:667d2e70-->
::: {.slide title="为何测试单块：深度可近似一步 Delta 更新"}

<!--en:ed9152e6-->
[多层交互]{.kicker}

<!--en:20632a06-->
- **两层加性模块可模拟一步 Delta 更新**：第 1 块（`GLA`）可将 $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}^{(1)}\mathbf{k}_t$ 查询进残差流，使第 2 块（`GLA`）写入 $(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$。

<!--en:4cb86c2b-->
- **层内 Delta 的优势**：`GatedDeltaNet` 在*每一单层内部*对任意次重绑定 $R$ 执行先读后写，从而释放更深层用于推理。

<!--en:ac5f68bf-->
::: {.slide title="隐式近端 Delta 步（Longhorn）"}

<!--en:63b3626e-->
[无需键归一化的无条件稳定性]{.kicker}

<!--en:a7ae83c3-->
- **隐式近端目标（Liu 等，2024）**：在*新*状态 $\mathbf{S}_t$ 处最小化 $\frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|_F^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$。

<!--en:6d44d6ad-->
- **无条件稳定**：对任意 $\|\mathbf{k}_t\|$ 与 $\beta_t > 0$，定向特征值 $\frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$。

<!--en:56b68b56-->
::: {.slide title="将序列混合器统一视为在线回归求解器"}

<!--en:f8ac5a25-->
[测试时回归视角]{.kicker}

<!--en:a7c172a4-->
- **快权重（$\mathbf{S}_t$）**：在前向传播中跨词元 $1\ldots t$ 求解上下文内线性回归 $\mathbf{S}_t \mathbf{k}_s \approx \mathbf{v}_s$。

<!--en:b0062406-->
- **慢权重（$\theta$）**：由外循环 AdamW 训练，用于塑造 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, a_t, \beta_t)$。

<!--en:337a5401-->
::: {.slide title="作为回归算法的序列记忆分类学"}

<!--en:de5cfb1c-->
[回归对照表]{.kicker}

<!--en:c760839b-->
| 序列记忆 | 上下文内回归目标 / 估计器 | 每词元对 $(\mathbf{k}_t, \mathbf{v}_t)$ 的在线更新 | 携带状态 |

<!--en:f2a5d482-->
| **线性注意力** | 未归一化交叉矩 $\mathbf{V}_t^\top \mathbf{K}_t$（省去 $(\mathbf{K}_t^\top\mathbf{K}_t)^{-1}$） | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:b7ec41c0-->
| **门控线性注意力** | 指数加权交叉矩 | $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:0881a85e-->
| **DeltaNet** | $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 上的在线 SGD | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:df73f627-->
| **门控 DeltaNet** | 带权重衰减 $a_t \in (0, 1)$ 的在线 SGD | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:392b9550-->
| **Longhorn（隐式步）** | 近端步 $\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ | 步长归一化为 $\frac{\beta_t}{1 + \beta_t\|\mathbf{k}_t\|^2}$ 的 Delta 法则 | $d_v \times d_k$ |

<!--en:5b253289-->
| **递推最小二乘** | 精确岭回归 $\mathbf{V}_t^\top\mathbf{K}_t(\mathbf{K}_t^\top\mathbf{K}_t + \lambda\mathbf{I})^{-1}$ | 沿 $\mathbf{P}_t\mathbf{k}_t$ 的 Sherman–Morrison 更新 | $d_v d_k + d_k^2$ |

<!--en:e3054842-->
| **Softmax 注意力** | 非参数 Nadaraya–Watson 核回归 | 将 $(\mathbf{k}_t, \mathbf{v}_t)$ 追加进缓存；查询时求值 | $t \times (d_k + d_v)$ |

<!--en:d9a85aa2-->
::: {.slide title="概念检验：Delta 转移与分块求解"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:b1fef131-->
用以下三个问题检验你对 Delta 法则的掌握：

<!--en:88f4dcb5-->
1. 假设 $\mathbf{S}_{t-1}\mathbf{k}_t = \hat{\mathbf{v}}_t$。若以单位键 $\|\mathbf{k}_t\| = 1$ 与写入强度 $\beta_t = 0.5$ 执行 Delta 法则，立即读出 $\mathbf{S}_t \mathbf{k}_t$ 返回什么？对于任意满足 $\mathbf{q} \perp \mathbf{k}_t$ 的查询，$\mathbf{S}_t \mathbf{q}$ 又会发生什么？

<!--en:a8e0db03-->
2. 为什么隐式近端更新（Longhorn）会将 $\beta_t$ 替换为 $\tilde{\beta}_t = \beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$？为什么隐式步无法计算精确奇偶校验？

<!--en:7e6824e2-->
3. 在 `chunked_delta_rule` 中，为什么块内方程组矩阵 $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ 是单位下三角矩阵？

<!--en:557b98b6-->
**解答**：

<!--en:cf367c97-->
1. $\mathbf{S}_t \mathbf{k}_t = (1 - 0.5)\hat{\mathbf{v}}_t + 0.5\mathbf{v}_t = \mathbf{\tfrac{1}{2}(\hat{\mathbf{v}}_t + \mathbf{v}_t)}$（折中混合）；对 $\mathbf{q} \perp \mathbf{k}_t$ 有 $\mathbf{k}_t^\top \mathbf{q} = 0$，因此 $\mathbf{S}_t \mathbf{q} = \mathbf{\mathbf{S}_{t-1}\mathbf{q}}$（**完全不变**）。

<!--en:4117543a-->
2. 求解 $\mathbf{S} - \mathbf{S}_{t-1} + \beta_t(\mathbf{S}\mathbf{k}_t - \mathbf{v}_t)\mathbf{k}_t^\top = \mathbf{0}$ 使用的是*更新后*的预测 $\mathbf{S}\mathbf{k}_t$，对所有 $\beta_t > 0$ 给出定向特征值 $1 - \tilde{\beta}_t\|\mathbf{k}_t\|^2 = \frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$——无需键归一化即可防止过冲，但也排除了奇偶反射所需的负特征值（$\lambda = -1$）。

<!--en:a5193fad-->
3. 因为因果性保证了第 $t$ 步的修正值 $\mathbf{u}_t$ 仅依赖块内更早的写入 $s < t$（$\textrm{tril}_{-1}$ 对角线及上方全为零，因此 $\mathbf{M}$ 对角线上全为 $1$）。

<!--en:8c964813-->
::: {.slide title="小结：Delta 法则与门控 DeltaNet"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:ed4ad812-->
| 概念 / 组件 | 数学形式 | 核心能力与权衡 |

<!--en:dc754dcf-->
| **Delta 法则** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 上的一步在线梯度下降；先读后写 |

<!--en:41170557-->
| **转移几何** | $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$（$\|\mathbf{k}_t\| = 1$） | $\mathbf{k}_t^\perp$ 上特征值为 $1$，沿 $\mathbf{k}_t$ 为 $1 - \beta_t$（$\beta=1$ 为投影，$\beta=2$ 为反射） |

<!--en:7ec0b203-->
| **信号侵蚀代价** | $m$ 次随机写入后剩 $(1 - 1/d_k)^m \approx e^{-m/d_k}$ | 激进的 $\beta_t = 1$ 会侵蚀早期重叠键；可学习 $\beta_t \in (0, 1)$ 平衡两者 |

<!--en:7b244eb5-->
| **门控 DeltaNet** | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | 结合全局头衰减 $a_t$ 与定向键覆盖 $\beta_t$（重绑定上达 $0.96+$） |

<!--en:7bb2223d-->
| **分块 WY 算法** | 三角求解 $\mathbf{M}\mathbf{W}, \mathbf{M}\mathbf{Z}$ + 块间扫描 | 借助并行 Tensor Core GEMM 在 $O(T d_k^2)$ 计算量下求值 $d_k \times d_k$ 矩阵转移 |
