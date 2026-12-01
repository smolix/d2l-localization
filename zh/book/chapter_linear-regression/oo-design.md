<!--en:8386c2f6-->
# 面向对象的实现设计

<!--en:0b062db3-->
在 :numref:`sec_linear_scratch` 中，我们用原始张量实现了线性回归，并用一个短短十二行的独立 `train` 函数将其与单个模型、单个数据集直接绑定。随着后续章节逐步深入多层感知机、卷积网络、循环网络和 Transformer，如果在每一节都重写数据加载器、轮次循环、指标求均和实时绘图，真正的新思想就会被重复的底层代码淹没。

<!--en:5bbb8438-->
为了将注意力集中在建模本身，同时让训练框架的每一行代码都透明可控，我们借鉴 PyTorch Lightning 等框架的设计思路 :cite:`Falcon.ea.2019`，围绕三个清晰的面向对象抽象来组织 `d2l` 库（:numref:`fig_oo_design`）：

<!--en:2af4f292-->
1. **`Module`（模型）**：持有可训练参数，定义前向传播 `forward`，计算损失 `loss`，指定 `training_step` 和 `validation_step`，并通过 `configure_optimizers` 返回优化器。

<!--en:c0ea323f-->
2. **`DataModule`（数据）**：封装数据集的下载、预处理和划分，对外提供可迭代的 `train_dataloader()` 和 `val_dataloader()`。

<!--en:7565dc6c-->
3. **`Trainer`（训练循环）**：将任意 `Module` 与任意 `DataModule` 连接起来，逐轮执行小批量训练和验证，按批量汇总指标均值，并在 `ProgressBoard` 上实时绘制学习曲线。

<!--en:d9bad7a4-->
![`d2l` 训练框架的三个核心类：`DataModule` 提供训练与验证小批量，`Module` 定义模型、损失与优化器，`Trainer` 驱动训练与验证循环。](../img/mdl-linreg-oo-classes.svg)

<!--en:e0ac1db6-->
## 实用工具

<!--en:9605999e-->
在构建这三个核心类之前，先介绍两个小巧的 Python 工具，让 Jupyter Notebook 中的类定义既清晰又自洽：

<!--en:1896af79-->
1. **`@add_to_class(Class)`**：在教材或 Notebook 中，把 60 行的类塞进一个庞大的代码块里，很难边写边讲清每个方法。装饰器 `@add_to_class(Class)` 允许我们先定义类的骨架，再在后续代码单元格中逐步挂载新方法。

<!--en:96adce25-->
2. **`HyperParameters`（`save_hyperparameters()`）**：在每个 `__init__` 开头手写 `self.a = a; self.b = b; ...` 纯属样板代码。继承 `HyperParameters` 并调用 `self.save_hyperparameters()`，即可检查调用栈帧，自动把 `__init__` 的所有参数（除 `ignore` 中列出的以外）绑定为 `self` 的属性。

<!--en:e994fee1-->
我们在一个示例类 `A` 和已经实例化的对象 `a` 上试一下：

<!--en:edd11414-->
现在我们在另一个单元格中为它挂载新方法 `do`。由于 Python 在调用时才从类上解析方法，已有实例 `a` 立刻就能调用 `do`：

<!--en:54bd4e3f-->
第二个辅助工具用来消除构造函数里的样板代码，避免到处充斥 `self.lr = lr` 和 `self.batch_size = batch_size` 这类重复赋值。深度学习中构造函数的大多数参数都是超参数，因此只需继承 `d2l.HyperParameters` 并调用 `self.save_hyperparameters()`，即可自动将除 `ignore` 外的所有构造参数绑定为 `self` 的属性。它在底层借助 Python 的 `inspect` 模块检查调用栈帧，具体实现见 :numref:`sec_utils`。

<!--en:a7b9d20c-->
本节余下部分构建的每个类都继承自 `HyperParameters`。

<!--en:0281e568-->
## 模型

<!--en:ce374478-->
`Module` 类是本书所有模型的基类，同时继承框架原生的神经网络容器和 `d2l.HyperParameters`。默认行为如下：

<!--en:7667c9ac-->
- 调用 `model(X)` 会触发 `model.forward(X)`。

<!--en:8a22a3a6-->
- `training_step(batch)` 将特征 `batch[:-1]` 送入模型，把预测结果与标签 `batch[-1]` 比较，返回该小批量的平均损失（后续模型也可返回包含 `'loss'` 键的指标字典）。

<!--en:e03db1cb-->
- `validation_step(batch)` 在验证数据的小批量上计算同样的损失（到 :numref:`sec_softmax_scratch` 时，`Classifier` 会重写 `validation_step`，同时报告 `'loss'` 和 `'acc'`）。

<!--en:29615dca-->
- 辅助函数 `as_metrics` 将单个标量或字典返回值统一转为指标字典，以便 `Trainer` 一致地记录任意命名指标。

<!--en:9d0d26c2-->
在 MXNet 中，该容器是 `nn.Block`。

<!--en:e5df3e7f-->
在 PyTorch 中，该容器是 `nn.Module`。

<!--en:81762897-->
在 TensorFlow 中，该容器是 `tf.keras.Model`。

<!--en:1ef8561b-->
在 JAX 中，该容器是 Flax 的 `nnx.Module`。

<!--en:1646ff34-->
按照约定，每个小批量都是一个元组，最后一个元素是标签张量，前面的元素是模型输入。`training_step` 和 `validation_step` 都将 `*batch[:-1]` 解包传给 `self(...)`，与 `batch[-1]` 计算损失，然后直接*返回*结果——自身不做任何打印、绘图或日志记录。让模型完全不感知训练器是刻意的设计：任何自定义循环都能训练或评估 `Module`，不会产生隐蔽的副作用。

<!--en:1973420a-->
本章中，每一步只返回一个标量，即小批量平均损失。从 :numref:`sec_softmax_scratch` 开始，每一步还可以返回把指标名映射到小批量均值的字典（始终包含 `'loss'`，以及 `'acc'` 等其他量）。小巧的 `as_metrics` 函数会把裸标量损失包装成 `{'loss': out}`，让训练器统一处理两种情况。

<!--en:af9c78fb-->
### 将线性回归封装为 Module

<!--en:8be254f5-->
在使用框架内置层之前，我们先看看 `Module` 的实际用法：把从零实现的线性回归参数 $(\mathbf{w}, b)$、前向传播、平方损失和从零实现的 `SGD` 更新器封装进 `LinearRegressionScratch(d2l.Module)`：

<!--en:cda42036-->
接着挂载 `forward` 和 `loss`——与 :numref:`sec_linear_scratch` 中的 `linreg` 和 `squared_loss` 完全相同，只是改为从模型实例读取 `self.w` 和 `self.b`。

<!--en:a6686047-->
然后，我们把从零实现的小批量随机梯度下降更新规则封装成可复用的 `SGD(d2l.HyperParameters)` 类，并由 `LinearRegressionScratch.configure_optimizers` 返回：

<!--en:d89ef5f2-->
最后，`configure_optimizers` 将模型连接到我们的 `SGD` 优化器：

<!--en:69e3dc6d-->
我们向 `SGD` 传入 `.data()` 返回的底层数组，反向传播时梯度会写入它们的 `.grad` 属性。

<!--en:864d49c6-->
## 数据

<!--en:44c6f214-->
`DataModule` 基类在数据端与 `Module` 对应。每个具体数据集子类都实现 `train_dataloader()` 和 `val_dataloader()`（通常两者都委托给 `get_dataloader(train=True/False)`）：

<!--en:618e6ee5-->
下面将 :numref:`sec_synthetic-regression-data` 中的合成回归数据生成器封装为 `SyntheticRegressionData(d2l.DataModule)`。它预先生成 `num_train + num_val` 个样本（默认 1,000 个训练样本和 1,000 个验证样本），方便 `Trainer` 在每轮结束后同时追踪训练损失和留出的验证损失：

<!--en:0bf27647-->
### 可跨轮复用的数据加载器

<!--en:1be1b249-->
在 `get_dataloader` 中，我们需要一个每轮都能遍历一次的对象：在每轮开始时重新打乱训练集，而验证集则按确定顺序读取。`get_tensorloader` 方法负责用对应划分的张量构造这个对象。

<!--en:906a7b29-->
我们从零编写一个 `ArrayLoader` 类，封装 :numref:`sec_linear_scratch` 中按切片读取随机排列索引的逻辑：

<!--en:3f5404da-->
`TensorDataset` 沿首个样本轴对齐各个张量，`DataLoader` 将它们切分为小批量，并在 `shuffle=True` 时于每轮自动重新洗牌。

<!--en:f3d180ce-->
`from_tensor_slices` 将各张量中的样本配对，`shuffle` 从缓冲区中采样（训练时用整个划分大小实现均匀洗牌，验证时用 `1` 保持原序），`batch` 则将样本分组为小批量。

<!--en:8a44c864-->
`get_tensorloader` 切出所需的数据划分，并将张量包装进 `ArrayLoader`。

<!--en:0c2236b3-->
`get_tensorloader` 切出所需的数据划分，并将张量包装进 `ArrayLoader`（与 Gluon 的 `DataLoader` 逐个样本拼装小批量不同，`ArrayLoader` 对每个张量做一次向量化切片即可取出整个批量）。

<!--en:2fb4a44d-->
现在 `SyntheticRegressionData.get_dataloader` 只需两行代码——切出训练或验证划分，再交给 `get_tensorloader`：

<!--en:0e6b5e14-->
我们来实例化合成数据集，并重复前面难住普通生成器的两遍遍历测试：

<!--en:6b833440-->
这一次，两遍遍历都产出了全部 $32$ 个小批量（末尾是含 $8$ 个样本的余数批量），且每遍都以全新的随机顺序开始。更方便的是，无需遍历数据集就能直接查询 `len(loader)`：

<!--en:4723154f-->
## 训练

<!--en:0148ef68-->
### 训练循环与历史记录

<!--en:f912df6a-->
现在我们来构建将 `Module` 和 `DataModule` 串联起来的引擎 `Trainer`。调用 `trainer.fit(model, data)` 会准备好数据加载器、绑定模型与优化器，并执行 `max_epochs` 轮训练。每轮中，`fit_epoch` 遍历训练小批量（更新参数并累计训练指标均值），随后调用 `validate` 遍历验证小批量，将本轮均值记入 `self.history` 并刷新 `ProgressBoard` 实时曲线：

<!--en:7bbf9706-->
为了支持 :numref:`sec_scheduler` 中的学习率调度，当 `configure_optimizers` 返回 `(optimizer, scheduler)` 元组时，`prepare_optimizer` 也会将其解包。

<!--en:ff8d32c8-->
`prepare_model` 为模型创建两个共享参数的视图（一个用于训练，一个用于评估），以便暂退法（dropout）和批量规范化等层在各自模式下表现正确。`prepare_optimizer` 将 Optax 梯度变换包装进 `nnx.Optimizer`，并缓存变换结构，让重复拟合时可以复用已编译的 JIT 内核。

<!--en:14782a83-->
`fit(model, data)` 方法实现了与 :numref:`sec_linear_scratch` 中 `train` 函数相同的外层循环。执行完三个初始化钩子后，它循环运行 `max_epochs` 轮：每轮先由 `fit_epoch()` 遍历训练加载器并返回平均训练指标，再由 `validate()` 在存在验证加载器时做评估，最后由 `record()` 记录并绘制两者。

<!--en:31b6a56c-->
注意，`fit` 将当前轮次暴露在 `self.epoch` 上，本身不直接返回值——所有记录下的曲线都保存在 `trainer.history` 中，这是一个以“划分名+指标名”（如 `'train_loss'`、`'val_loss'` 以及后续的 `'val_acc'`）为键的列表字典。因此 `trainer.history['val_loss'][-1]` 可以直接取出最终的验证损失。将 `'loss'` 排在首位还能保证不同模型在进度面板上的曲线配色一致。

<!--en:05d75079-->
两条曲线的绘制横坐标并不相同，:numref:`fig_oo_epoch_timeline` 解释了原因。第 $e$ 轮的训练损失是该轮所有小批量步骤的均值，每步对应不同的参数，因此 `fit` 将其画在轮次中点 $e + \frac{1}{2}$ 处。验证损失则是用本轮结束时的参数一次性算出的，因此画在 $e + 1$ 处。

<!--en:632290d1-->
![进度面板上的一轮训练。各小批量的损失（灰色）随参数改进而下降；它们的均值即训练损失，绘制在 $e + \frac{1}{2}$ 处。验证损失基于本轮结束时的参数计算，绘制在 $e + 1$ 处。](../img/mdl-linreg-epoch-timeline.svg)

<!--en:2c64989a-->
### 轮次均值

<!--en:28577fae-->
由于一轮的最后一个小批量往往小于 `batch_size`（例如 $1{,}000 = 31 \times 32 + 8$），如果对各批平均损失做无权平均，最后 8 个样本就会与前面每批 32 个样本占有同等权重。`Averager` 辅助类按批量大小 `n` 对各批指标加权累加，因此 `avg.mean()` 始终返回整个划分上精确的逐样本均值：

<!--en:b55ca022-->
### 训练与验证遍历

<!--en:58703ff3-->
下面由 `validate` 和 `fit_epoch` 在四个框架中执行逐批量的验证与训练循环（并预留了可选的梯度裁剪参数 `gradient_clip_val`，供 :numref:`chap_rnn` 的循环网络使用）：

<!--en:b1645821-->
因为同一个训练器将运行本书余下的所有模型，所以它的代码比单纯线性回归所需略长——但算法核心依然是 :numref:`fig_linreg_sgd_cycle` 中的四步 SGD 循环（前向传播、计算损失、反向传播、参数更新），只是额外预留了几个供后续章节启用的钩子。

<!--en:d6deb0fb-->
两个 `if` 分支分别是梯度裁剪和学习率调度器的钩子。将指标传入 `Averager` 之前调用 `.detach()`，可以防止累计损失在内存中持续保留每个小批量的计算图；而 `model.train()` / `model.eval()` 则会在后续引入暂退法（dropout）和批量规范化等层时切换其模式。

<!--en:d3592d43-->
由于损失已经是小批量均值，`self.optim.step(1)` 传入的批量大小为 `1`。对上一批损失调用 `wait_to_read()` 可使 Python 最多领先 MXNet 异步后端一个小批量，从而控制内存占用。

<!--en:afdeaf52-->
在 Python 中逐条即时执行 TensorFlow 运算开销很大，因此这里的 `prepare_model` 重写先执行一次虚拟前向传播（让 Keras 创建全部层变量），再用 `tf.function` 包装 `train_step` 和 `val_step`，将其编译为高效的融合计算图。

<!--en:28744b54-->
用 `@nnx.jit` 装饰 `_trainer_train_step` 和 `_trainer_validation_step`，可将前向传播、损失、梯度和优化器更新编译为单次融合 XLA 计算。传入 `has_aux=True` 使 `nnx.grad` 在对 `out['loss']` 求导的同时，一并返回完整的指标字典。

<!--en:7a93eb4e-->
### 进度面板

<!--en:66310bc6-->
最后，`ProgressBoard` 在 Notebook 运行期间逐轮绘制实时学习曲线（批量跑静默实验时，可通过 `trainer.board.display = False` 关闭绘图）：

<!--en:765b63c7-->
## 再次训练线性回归

<!--en:cc6c6283-->
下面端到端测试刚组装好的 `Module`、`DataModule` 和 `Trainer`：在 `SyntheticRegressionData` 上训练 `LinearRegressionScratch` 共 10 轮，并检查恢复出的参数：

<!--en:577e31cd-->
验证损失走出了与 :numref:`sec_linear_scratch` 完全相同的轨迹，每轮骤降约 $7\times$，直到触及 $5 \times 10^{-5}$ 附近的噪声下界，训练曲线几乎与之重合（模型仅有 $3$ 个参数，却有 $1{,}000$ 个样本，几乎不会记住标签噪声）。下面用数值检验最终验证损失与参数恢复误差：

<!--en:592cd636-->
训练损失与验证损失都平滑降至 $0.00005$ 的噪声下界，恢复的参数与 $(\mathbf{w}^*, b^*)$ 误差在千分之一左右，说明这套面向对象框架既复现了独立的从零实现循环，又免去了后续章节的样板代码。在 :numref:`sec_linear_concise` 中，我们将迈出下一步，把手动编写的张量、平方损失和 `SGD` 类替换为各框架内置的层、损失函数和优化器。

<!--en:30ac03ff-->
## 小结

<!--en:9fc407f6-->
为了让后续章节专注于建模而非重复的训练样板代码，`d2l` 库将模型（`Module`）、数据集（`DataModule`）和优化循环（`Trainer`）解耦，并辅以 `@add_to_class`、`HyperParameters`、`Averager` 和 `ProgressBoard`。`DataModule` 返回可跨轮复用的数据加载器，每轮自动重新打乱训练样本而不会在第一轮后耗尽；`Averager` 按样本数对每个小批量的指标加权，避免末尾不完整批量扭曲轮次均值。由于 `Module` 对外提供清晰的返回值约定（`training_step`、`validation_step` 和 `configure_optimizers`），无论模型像 `LinearRegressionScratch` 那样用原始张量构建，还是用框架层构建，都能通过同一个 `trainer.fit(model, data)` 调用完成训练和验证。

<!--en:2294243a-->
## 练习

<!--en:6a4b1d05-->
1. **解读训练曲线**。训练器将每轮的平均训练损失画在轮次中点，将验证损失画在轮次末尾。
    1. 训练初期，尽管训练集和验证集来自同一分布，训练曲线却常高于验证曲线。从两种均值的计算方式出发解释原因。
    1. 假设 `fit` 像计算验证损失一样，用每轮结束时的参数计算训练损失。这在每轮会增加多少计算成本？此时两条曲线之间的差距又衡量什么？

<!--en:624bce41-->
1. [code] **早停**。按固定轮数训练可能停得过早或过晚。编写一个 `d2l.Trainer` 子类，使其 `fit` 仅根据 `self.history` 判断，一旦验证损失连续 `patience` 轮未下降便终止训练。解释为何无需修改任何模型类或数据集类，并在合成回归数据上用较大的 `max_epochs` 测试你的训练器。

<!--en:2d23c93c-->
1. [code] **普朗克定律**。● 同样的 `Module` 和 `Trainer` 适用于任何损失可微的模型，而不限于线性模型。利用[普朗克定律](https://en.wikipedia.org/wiki/Planck%27s_law)，根据若干波长处的谱辐射亮度测量值来确定黑体温度。谱辐射亮度为

    $$B(\lambda, T) = \frac{2 hc^2}{\lambda^5} \cdot \left(\exp \frac{h c}{\lambda k T} - 1\right)^{-1},$$

    其中 $\lambda$ 是波长，$T$ 是温度，$c$ 是光速，$h$ 是普朗克常数，$k$ 是玻尔兹曼常数。在已知 $T$ 下生成测量数据，编写一个 `d2l.Module` 子类，以 $T$ 作为唯一参数在 `forward` 中计算 $B(\lambda, T)$，并用 `d2l.Trainer` 拟合。拟合前请选择合适单位，使 $B$ 和 $T$ 均在 1 的量级。

<!--en:5d2b6e53-->
1. **末尾的不完整小批量**。每个划分含 1,000 个样本，设 `batch_size=32` 时，每个加载器在遍历末尾都会剩下一个含 8 个样本的不完整小批量。传入 `drop_last=True` 时，`ArrayLoader` 会将其丢弃。训练加载器每轮都会重新洗牌，而验证加载器按固定顺序读取。针对两个加载器分别说明：在多轮训练中，丢弃末尾小批量会漏掉哪些样本？哪个加载器适合丢弃？

<!--en:33781f8f-->
1. **末尾的不完整小批量**。每个划分含 1,000 个样本，设 `batch_size=32` 时，每个加载器在遍历末尾都会剩下一个含 8 个样本的不完整小批量。传入 `drop_last=True` 时，`DataLoader` 会将其丢弃。训练加载器每轮都会重新洗牌，而验证加载器按固定顺序读取。针对两个加载器分别说明：在多轮训练中，丢弃末尾小批量会漏掉哪些样本？哪个加载器适合丢弃？

<!--en:cce5d52f-->
1. **末尾的不完整小批量**。每个划分含 1,000 个样本，设 `batch_size=32` 时，每个加载器在遍历末尾都会剩下一个含 8 个样本的不完整小批量。传入 `drop_remainder=True` 时，`Dataset.batch` 会将其丢弃。训练加载器每轮都会重新洗牌，而验证加载器按固定顺序读取。针对两个加载器分别说明：在多轮训练中，丢弃末尾小批量会漏掉哪些样本？哪个加载器适合丢弃？

<!--en:4b4306cb-->
1. **末尾的不完整小批量**。每个划分含 1,000 个样本，设 `batch_size=32` 时，每个加载器在遍历末尾都会剩下一个含 8 个样本的不完整小批量。传入 `drop_last=True` 时，`ArrayLoader` 会将其丢弃。
    1. 训练加载器每轮都会重新洗牌，而验证加载器按固定顺序读取。针对两个加载器分别说明：在多轮训练中，丢弃末尾小批量会漏掉哪些样本？哪个加载器适合丢弃？
    1. 编译后的步骤每遇到一种新输入形状就会编译一次。计算十轮训练中保留该不完整小批量会导致训练步和验证步各编译多少次，并将这一开销与每轮丢弃 8 个样本的代价比较。

<!--en:3a961683-->
1. [code] **实时生成数据**。编写一个不存储 $\mathbf{X}$ 或 $\mathbf{y}$ 的 `DataModule` 子类，其训练加载器在每次请求小批量时直接从数据生成过程中现采现用。
    1. 源源不断的新小批量流没有自然终点，但 `Trainer` 只有在遍历完训练加载器时才结束一轮。确定每轮产出的小批量数，使每次遍历在达到该数量时停止，并让 `len` 返回该数值。
    1. 决定验证加载器是否也应在每次遍历时重新采样，并实现你的选择。结合验证损失的用途说明理由。

<!--en:5dc98cd0-->
[讨论](https://d2l.discourse.group/t/6645)

<!--en:739cd97c-->
[讨论](https://d2l.discourse.group/t/6646)

<!--en:44c2b62f-->
[讨论](https://d2l.discourse.group/t/6647)

<!--en:08edde1e-->
[讨论](https://d2l.discourse.group/t/17974)

<!--en:e5b5c54b-->
深度学习的面向对象设计<br>
**Module · DataModule · Trainer · 可复用数据加载器 · 按样本量加权的轮次均值**

<!--en:24b7cb33-->
::: {.slide title="为何解耦模型、数据集与训练循环？"}

<!--en:2159915a-->
[软件架构动机]{.kicker}

<!--en:d6119c66-->
- **关注点分离**：将实验拆分为 `DataModule`、`Module` 和 `Trainer`，用一套可复用框架取代 $N \times M$ 份重复循环。

<!--en:95f8802d-->
::: {.slide title="d2l 训练框架的三大核心抽象"}

<!--en:3031be70-->
[类职责与接口]{.kicker}

<!--en:0015a5f9-->
- **`DataModule`（数据）**：管理原始数组/文件与划分索引，提供 `train_dataloader()` 和 `val_dataloader()`。

<!--en:e7624856-->
- **`Module`（模型）**：管理可训练参数与层，定义 `forward(X)`、`loss(y_hat, y)`、`training_step(batch)` 和 `configure_optimizers()`。

<!--en:bef8dc3f-->
- **`Trainer`（训练循环）**：通过 `fit(model, data)` 连接任意 `Module` 与 `DataModule`，驱动 `fit_epoch()`、`validate()` 和 `ProgressBoard`。

<!--en:382a5a0c-->
::: {.slide title="Notebook 工具：add_to_class 与 HyperParameters"}

<!--en:bc5c4d5b-->
[清晰的文学化代码]{.kicker}

<!--en:102beca0-->
- **渐进挂载与自动绑定**：`@add_to_class(Class)` 跨单元格追加方法，`self.save_hyperparameters()` 自动将 `__init__` 参数绑定到 `self`。

<!--en:6c275772-->
::: {.slide title="Module 基类的接口约定"}

<!--en:b212bab0-->
[模型抽象]{.kicker}

<!--en:d7992e53-->
- **前向与损失（`forward`、`loss`）**：`forward(X)` 默认调用 `self.net(X)`；`loss(y_hat, y)` 计算单小批量标量目标。

<!--en:33b56be3-->
- **单步钩子（`training_step`、`validation_step`）**：解包 `*batch[:-1]` 与 `batch[-1]`，返回标量损失或指标字典（由 `as_metrics` 归一化）。

<!--en:e5f12b1c-->
- **零训练器耦合**：模型自身不打印、不绘图，也不直接修改训练器状态。

<!--en:100fd718-->
::: {.slide title="将从零实现的线性回归封装为 Module"}

<!--en:7bdb6108-->
[LinearRegressionScratch]{.kicker}

<!--en:24303e99-->
- **参数注册**：将原始张量注册为模块参数，以便自动发现梯度与迁移设备。

<!--en:68c31b57-->
::: {.slide title="将从零实现的 SGD 封装为优化器"}

<!--en:5f6c4845-->
[优化器接口]{.kicker}

<!--en:7e42a01e-->
::: {.slide title="DataModule 与可跨轮复用的数据加载器"}

<!--en:02d2af58-->
[数据管道抽象]{.kicker}

<!--en:e65b50a9-->
- **可复用加载器为何优于裸生成器**：Python `yield` 生成器在第 1 轮后即耗尽，而 `get_tensorloader` 返回的加载器每轮都生成新的洗牌迭代器，并支持 $O(1)$ 查询 `len(loader)`。

<!--en:faca8514-->
::: {.slide title="在合成数据上验证跨轮洗牌"}

<!--en:d02844cd-->
[加载器行为]{.kicker}

<!--en:a3a581aa-->
调用 `data.train_dataloader()` 返回可复用加载器，每遍都产出 $32$ 个小批量（末批含 $8$ 个样本），且每轮以新的随机排列开始：

<!--en:bcb854fa-->
::: {.slide title="陷阱：无权批量平均会扭曲轮次均值"}

<!--en:c009d88e-->
[按样本量加权的轮次均值]{.kicker}

<!--en:fdb261a1-->
- **精确按样本加权**：由于 $1{,}000 = 31 \times 32 + 8$，无权均值会把最后 8 个样本的权重放大 $4\times$；`Averager` 按每批大小 $n_b$ 加权。

<!--en:edffc034-->
::: {.slide title="Trainer 外层循环与逐轮历史记录"}

<!--en:1de2fa9e-->
[驱动训练周期]{.kicker}

<!--en:b7167d82-->
::: {.slide title="训练与验证数据点的横坐标位置"}

<!--en:1de2fa9e-2-->
[驱动训练周期]{.kicker}

<!--en:302be3c1-->
- **轮中与轮末坐标**：`fit_epoch()` 对整轮更新中的训练损失求均值，画在 $x = \text{epoch} + 0.5$；`validate()` 评估轮末权重，画在 $x = \text{epoch} + 1.0$。

<!--en:2f1fd1ab-->
::: {.slide title="fit_epoch 与 validate 内部：四步核心" only="pytorch"}

<!--en:8a0d2cde-->
[单小批量执行]{.kicker}

<!--en:6af99427-->
- **脱离计算图**：对记录的指标调用 `.detach()`，立即释放每个批量的自动微分计算图。

<!--en:3d542247-->
::: {.slide title="fit_epoch 与 validate 内部：四步核心" only="tensorflow"}

<!--en:8a0d2cde-2-->
[单小批量执行]{.kicker}

<!--en:cb8e9d7a-->
- **编译后的单步**：`train_step` 在 `tf.GradientTape` 下记录前向传播、计算并应用梯度；`prepare_model` 用 `tf.function` 包装它，整步作为单个编译图执行。

<!--en:631dc0d5-->
- **轻量外层循环**：`fit_epoch` 只负责向编译步送入小批量，并将返回的指标加入按大小加权的 `Averager`。

<!--en:5df5e3b0-->
::: {.slide title="fit_epoch 与 validate 内部：四步核心" only="jax"}

<!--en:8a0d2cde-3-->
[单小批量执行]{.kicker}

<!--en:84f6b25e-->
- **编译后的单步**：`_trainer_train_step` 用 `nnx.grad(..., has_aux=True)` 计算损失与梯度并更新优化器，全程在单个 `@nnx.jit` 编译的 XLA 计算内完成。

<!--en:631dc0d5-2-->
- **轻量外层循环**：`fit_epoch` 只负责向编译步送入小批量，并将返回的指标加入按大小加权的 `Averager`。

<!--en:a9f2a183-->
::: {.slide title="fit_epoch 与 validate 内部：四步核心" only="mxnet"}

<!--en:8a0d2cde-4-->
[单小批量执行]{.kicker}

<!--en:38b18b6b-->
- **单小批量四步流程**：`fit_epoch` 在 `autograd.record()` 下记录前向与损失，调用 `backward()` 并执行 `self.optim.step(1)`（损失已是小批量均值）。

<!--en:af558fee-->
- **受控异步执行**：等待上一批损失（`wait_to_read()`），使 Python 最多领先 MXNet 异步后端一个小批量。

<!--en:fcf6b2de-->
::: {.slide title="ProgressBoard 实时绘图接口"}

<!--en:6db02ea3-->
[训练进度可视化]{.kicker}

<!--en:32e1a467-->
`ProgressBoard` 原地实时重绘训练与验证曲线：

<!--en:93e741a1-->
::: {.slide title="ProgressBoard：绘图坐标与无界面模式"}

<!--en:6db02ea3-2-->
[训练进度可视化]{.kicker}

<!--en:08aecc6d-->
- **轮中训练与轮末验证**：将 `'train_loss'` 画在 $x = \text{epoch} + 0.5$、`'val_loss'` 画在 $x = \text{epoch} + 1.0$，使两条曲线与各自参数评估的平均时刻对齐。

<!--en:7ed3a992-->
- **无界面 / 超参数搜索模式**：设置 `trainer.board.display = False` 可关闭绘图渲染，同时仍填充 `trainer.history` 供超参数扫描使用。

<!--en:fa6aa5b5-->
::: {.slide title="端到端验证：训练 LinearRegressionScratch"}

<!--en:967cbd68-->
[复现从零实现基准]{.kicker}

<!--en:d9af4fa1-->
用 `Trainer(max_epochs=10)` 训练 `LinearRegressionScratch(2, lr=0.03)`，复现了每轮 $7\times$ 的收敛速率及约 $10^{-3}$ 以内的参数恢复精度：

<!--en:800146c7-->
- **训练与验证曲线重合**：仅有 $3$ 个参数和 $1{,}000$ 个样本，模型难以记忆噪声，验证损失随训练损失一同降至 $\sigma^2/2 = 5 \times 10^{-5}$。

<!--en:02706483-->
- **衔接简洁实现**：下一节将直接换用内置层、损失和优化器，无需改动 `SyntheticRegressionData` 或 `Trainer`。

<!--en:e68e959b-->
::: {.slide title="概念自测：Averager 计算、曲线时机与设计"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:3ae10682-->
通过以下三个问题检验对面向对象训练框架的理解：

<!--en:9e3959c9-->
1. **按大小加权的 `Averager` 计算**：在 $1{,}000$ 个验证样本上按 $32$ 分批（$31$ 个满批 $32$ 与 $1$ 个余批 $8$），若 $31$ 个满批的平均损失均为 $0.010$，最后一个 $8$ 样本批的平均损失为 $0.050$，`Averager` 报告的轮次均值是多少？对 $32$ 个批量均值做无权平均又会得到多少？

<!--en:fba5f9f5-->
2. **为何训练初期训练损失高于验证损失**：第 1 轮中，即使训练集与验证集同分布，绘制出的训练损失为何常*高于*验证损失？

<!--en:47c1a7fb-->
3. **在哪里扩展**：分别应修改哪个类和哪个方法来：(a) 随损失一同报告分类准确率，(b) 将 SGD 换为 Adam 算法，或 (c) 在验证损失停滞时加入早停？

<!--en:557b98b6-->
**答案**：

<!--en:e6257a93-->
1. `Averager` 报告 $(992 \times 0.010 + 8 \times 0.050) / 1000 = 0.01032$。无权批量平均报告 $(31 \times 0.010 + 1 \times 0.050) / 32 = 0.01125$——高估了 $9\%$，因为这 $8$ 个噪声样本获得了真实权重的 $4\times$。

<!--en:f59e697a-->
2. `fit_epoch()` 对整轮过程中的训练损失求均值（包含第 1 步的高初始损失，画在 $x = 0.5$），而 `validate()` 在本轮全部 $32$ 次梯度更新已经压低损失*之后*才评估模型（画在 $x = 1.0$）。

<!--en:4b7f4aae-->
3. (a) 重写 `Module.validation_step` 返回 `{'loss': ..., 'acc': ...}`；(b) 修改 `Module.configure_optimizers`；(c) 子类化并重写一次 `Trainer.fit` 以检查 `self.history['val_loss']`——无需改动任何模型或数据集类。

<!--en:ba43a2dd-->
::: {.slide title="小结与核心要点"}

<!--en:d018528e-->
[小结]{.kicker}

<!--en:81abff0c-->
| 类 / 工具 | 核心职责 | 规避的关键陷阱 | 与全书后续章节的约定 |

<!--en:40fdfbb0-->
| **`@add_to_class` 与 `HyperParameters`** | 渐进挂载方法；自动赋值 `self.<arg>` | 消除 60 行冗长单元格与构造函数样板代码 | 所有 `Module`、`DataModule` 和 `Trainer` 的基类 |

<!--en:259780c9-->
| **`d2l.Module`** | 持有参数、`forward`、`loss`、`training_step` 与优化器 | 纯返回值约定（`as_metrics`）使模型与日志解耦 | 本书所有神经网络的基类 |

<!--en:6c57f313-->
| **`d2l.DataModule`** | 封装数据划分，返回可跨轮复用的加载器 | 防止第 1 轮后单次生成器静默耗尽 | 合成、表格、视觉和序列数据集的基类 |

<!--en:1ab03b7c-->
| **`d2l.Averager`** | 在设备上累加 $\sum_b n_b \bar{L}_b / \sum_b n_b$ | 防止末尾不完整小批量（$n_B < |\mathcal{B}|$）扭曲轮次均值 | 跨所有任务用于 `fit_epoch` 与 `validate` |

<!--en:e5735b51-->
| **`d2l.Trainer`** | 运行轮次循环，记录 `history` 与 `ProgressBoard` | 防止记录的指标持续持有各批梯度计算图 | 通过 `trainer.fit(model, data)` 将任意 `Module` 拟合到任意 `DataModule` |
