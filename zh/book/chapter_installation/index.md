<!--en:a04bc782-->
# 安装

<!--en:8f3faf64-->
要充分掌握本书内容，你需要亲手运行、修改代码，并在实践中不断实验。每一章都提供可执行的 Jupyter Notebook。为了让本地配置尽可能省心，我们为每个支持的框架都提供了自包含的 `.zip` 压缩包（可从页面顶部的**笔记本**菜单下载）。每个压缩包都包含已保存运行输出与插图的 Jupyter Notebook，方便你直接浏览，同时附带对应版本的 `d2l` 库源代码以及针对 CPU 和 GPU 环境锁定的 [uv](https://docs.astral.sh/uv/) 依赖锁定文件。

<!--en:2e4f21f8-->
无需安装任何深度学习库，你就可以直接阅读 Jupyter Notebook 中预先计算好的输出；不过，若要运行和修改代码，则需要 Python、JupyterLab 以及你选定的框架。附带的 `uv` 锁定文件只需几条命令即可安装一套完整且经过测试的环境。

<!--en:c640e612-->
## 选择框架

<!--en:f8172ba1-->
如果你还没有明确偏好，建议从 **PyTorch** 入手——它是唯一覆盖全书所有章节的框架。基础篇（从 :numref:`chap_preliminaries` 到 :numref:`chap_rnn`）、图像模型（:numref:`chap_cv`）、深度学习数学基础（从 :numref:`chap_mdl-linear-algebra` 到 :numref:`chap_mdl-dynamics`）以及深度学习工具（:numref:`chap_appendix_tools`）均提供全部四种框架（PyTorch、JAX、TensorFlow 和 MXNet）的实现。进阶篇（从 :numref:`chap_optimization` 到 :numref:`chap_diffusion`）提供 PyTorch 和 JAX 实现[，语言模型部分（从 :numref:`chap_lm_pretrained` 开始）则提供 PyTorch 实现]{.content-visible when-profile="staging"}。

<!--en:654dccbc-->
入门阶段无需专用硬件：前几章在任何现代笔记本电脑的 CPU 上都能流畅运行。等到后面训练更大的卷积神经网络、Transformer 和生成模型时，GPU 才会发挥更大作用。

<!--en:1be28c09-->
可下载的 Jupyter Notebook 压缩包与本网站发布的书籍版本保持一致。如果你想查看最新的源文件、构建脚本或开发环境，也可以直接从 [GitHub](https://github.com/smolix/d2l-neu) 克隆代码仓库：

<!--en:0d8b8cd0-->
不过，如果只是阅读和运行 Jupyter Notebook，按框架打包的 `.zip` 压缩包体积小得多，所需的构建依赖也少得多。

<!--en:129dda44-->
## 安装 `uv`

<!--en:15759085-->
我们使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 同时管理 Jupyter Notebook 所需的 Python 解释器和软件包依赖，因此你无需安装 Conda 或提前配置 Python。在 macOS 或 Linux 上，可以使用 `uv` 的独立安装脚本（或系统包管理器）来安装：

<!--en:966ef21a-->
在 Windows PowerShell 中，运行：

<!--en:42b16734-->
如果安装程序更新了 `PATH`，重新打开一个终端窗口并验证 `uv` 是否可用：

<!--en:37e592a4-->
本书的 Jupyter Notebook 环境面向 Python 3.12；如果你的机器上尚未安装 Python 3.12，`uv` 会自动下载并管理一个隔离的解释器。

<!--en:b554221e-->
## 下载并解压 Jupyter Notebook

<!--en:10e19672-->
从页面顶部的**笔记本**菜单下载所选框架的压缩包并解压。例如，在 macOS 或 Linux 上，可以在下载目录中运行以下命令解压 PyTorch 压缩包：

<!--en:94faaf8b-->
在 Windows 上，可以使用文件资源管理器或 PowerShell 解压 `.zip` 压缩包。后续所有命令均需在解压后的文件夹内运行，该文件夹包含 `pyproject.toml`、`d2l/` 包源码以及 `uv` 锁定文件。

<!--en:a6ea99ac-->
## 配置 CPU 环境

<!--en:3f68b305-->
建议先配置 CPU 环境，以便快速验证安装。进入解压后的 Jupyter Notebook 目录，创建一个隔离的 Python 3.12 虚拟环境，并按锁定的 CPU 依赖文件同步依赖：

<!--en:0ebc3709-->
如果你在 Apple Silicon Mac 上使用 MXNet，改用专用的 macOS 锁定文件同步：

<!--en:ea000e91-->
在 Linux 上使用 MXNet 时，`pylock.cpu.toml` 会采用我们[维护的 MXNet 2.0 发布版本](https://github.com/smolix/mxnet/releases/tag/mxnet-2.0.0.zombie.1)所分发的 Linux `x86-64` wheel 包。注意，MXNet 构建仅支持 Linux（`x86-64`）和 macOS（Apple Silicon）；在 Windows 上，使用 PyTorch、JAX 或 TensorFlow，或在托管云环境中运行 Jupyter Notebook。对于 PyTorch、JAX 和 TensorFlow，`pylock.cpu.toml` 会自动为你的操作系统和硬件架构选择合适的软件包。

<!--en:4d95a546-->
环境同步完成后，启动 JupyterLab：

<!--en:28f23ec3-->
JupyterLab 通常会在默认浏览器中自动打开一个标签页；如果没有自动打开，复制并粘贴终端中打印的本地 `http://localhost:...` 地址。传入 `--no-sync` 会告知 `uv` 直接在你刚刚用 `uv pip sync` 同步好的 CPU 或 GPU 环境中运行。

<!--en:0c4d418d-->
针对语言模型部分（:numref:`chap_lm_pretrained` 及之后），PyTorch 压缩包（`d2l-pytorch.zip`）还包含 `pylock.lm-cpu.toml` 和 `pylock.lm-gpu.toml`，它们在 PyTorch 之上额外加入了 Hugging Face `transformers`、`accelerate`、OpenAI 客户端以及检索和数据整理库。建议将这些额外依赖放在单独的 `.venv-lm` 虚拟环境中，以保持主环境 `.venv` 轻量精简：

<!--en:ecf475a5-->
## 配置 GPU 环境

<!--en:48c6eb2f-->
附带的 GPU 锁定文件复现了本书执行代码时所用的硬件加速环境，面向配备 NVIDIA GPU 的 Linux（`x86-64`）机器。安装 GPU 环境前，先确认 NVIDIA 驱动程序已启用且可见：

<!--en:8c2464eb-->
在解压后的 Jupyter Notebook 目录中，创建虚拟环境（如果尚未创建）并按 GPU 锁定文件同步依赖：

<!--en:a65ba9af-->
从 CPU 切换到 GPU 无需另建虚拟环境：在现有环境中运行 `uv pip sync pylock.gpu.toml` 即可干净地将 CPU 软件包替换为对应的 GPU 版本（同样，运行 `VIRTUAL_ENV=.venv-lm uv pip sync pylock.lm-gpu.toml` 即可升级 PyTorch 压缩包中的语言模型环境）。GPU 锁定文件固定的加速软件栈如下：

<!--en:92d52e20-->
* **PyTorch**：CUDA 12.8 wheel 包。

<!--en:17405190-->
* **JAX**：CUDA 12 pip 发行版。

<!--en:30a2aa80-->
* **TensorFlow**：自带捆绑 CUDA 库的 `and-cuda` 发行版。

<!--en:aab96f43-->
* **MXNet**：来自 `smolix/mxnet` 的维护版 CUDA 13.3 构建。

<!--en:47e45ce5-->
由于 GPU 软件栈取决于操作系统、内核驱动和 GPU 架构，锁定的依赖文件偶尔可能与具体机器的要求不符。如果 `pylock.gpu.toml` 与你的硬件或操作系统不匹配，可查阅 [PyTorch](https://pytorch.org/get-started/locally/)、[JAX](https://docs.jax.dev/en/latest/installation.html) 或 [TensorFlow](https://www.tensorflow.org/install/pip) 的官方安装指南。你随时可以先用 CPU 锁定文件学习前面的章节，待进入后文计算量更大的章节时，再切换到托管笔记本（见 :numref:`sec_hosted_notebooks`）或云端 GPU 实例（见 :numref:`sec_cloud_instances`）。

<!--en:707e075f-->
## 验证安装

<!--en:6f9cdc79-->
可以用一行命令验证框架是否已正确安装，并检查它是否检测到 GPU 加速器：

<!--en:a63a46cd-->
在仅含 CPU 的安装环境中，第二行会打印 `False`；当有可用的 NVIDIA GPU 时，会打印 `True`。

<!--en:0099091a-->
在仅含 CPU 的安装环境中，`jax.devices()` 会列出单个 CPU 设备；当有可用的 NVIDIA GPU 时，则会列出你的 GPU 设备。

<!--en:1bb1e073-->
在仅含 CPU 的安装环境中，`list_physical_devices('GPU')` 会返回空列表 `[]`；当有可用的 NVIDIA GPU 时，则会列出你的 GPU 设备。

<!--en:f897c06d-->
在仅含 CPU 的安装环境中，`num_gpus()` 会打印 `0`；当有可用的 NVIDIA GPU 时，则会打印检测到的 GPU 数量。

<!--en:4f53fce8-->
## 标准导入

<!--en:3befd324-->
本书的每个 Jupyter Notebook 都以一个标准前置代码单元开头，用于导入提供标量函数和常量的 Python 内置 `math` 模块、以标准别名 `np` 导入用于 CPU 数组的 NumPy、深度学习框架本身，以及以 `d2l` 为名导入配套库的对应后端：

<!--en:e45921e3-->
这里的 `torch` 是 PyTorch 的核心包。其 `nn` 模块以有状态类的形式提供神经网络层和损失函数，而 `F`（`torch.nn.functional`）则以无状态函数的形式提供相应运算，例如 `F.relu` 和 `F.cross_entropy`。

<!--en:f0b6ed27-->
这里的 `jax` 提供函数变换（如 `jax.grad` 和 `jax.jit`）与显式伪随机数生成器（PRNG）密钥管理，而 `jnp` 则提供支持加速器且兼容 NumPy 的数组接口。我们使用 Flax 的 `nnx` 模块构建神经网络层与模型，并使用 `optax` 提供的优化器和调度器训练模型。

<!--en:037884d1-->
这里按惯例将 TensorFlow 以别名 `tf` 导入，其高层神经网络层和模型抽象位于 `tf.keras` 中。

<!--en:2055c50f-->
由于 MXNet 的数组模块与 NumPy API 一一对应，我们将其导入为 `mnp`，从而让 `np` 明确指代标准 NumPy。`npx` 模块添加了深度学习扩展，`autograd` 负责记录计算图以实现自动微分，`gluon` 和 `nn` 提供神经网络层，`init` 提供参数初始化器。调用 `npx.set_np()` 即可启用 MXNet 兼容 NumPy 的数组语义。

<!--en:db60fd12-->
最后一条导入语句将本书配套包的对应后端绑定到统一名称 `d2l`。每当某一节定义并讲解了带有 `#@save` 标记的可复用辅助函数或类时，它都会被导出到 `d2l` 中，方便后续章节直接调用而无需重复定义。

<!--en:86174fac-->
为了保持全书篇幅整洁，我们仅在此处展示一次这一标准导入单元。可下载和托管的 Jupyter Notebook 会在每个文件顶部包含该单元，以确保每个笔记本都能独立运行；而网页版和 PDF 版则直接从各节主题对应的代码开始。每当某个 Jupyter Notebook 需要额外库（如强化学习章节中的 Gymnasium）或在初始化框架前需要配置编译器标志时，我们都会显式展示该额外配置单元。绘图无需额外样板代码：Jupyter 默认以内联方式渲染图形。

<!--en:068ea902-->
## 数据、模型与磁盘空间

<!--en:0663fe11-->
虽然 Jupyter Notebook 的 `.zip` 压缩包包含所有笔记本、预先计算好的单元输出和插图，但并未打包大型训练数据集或预训练模型权重。相反，Jupyter Notebook 会在首次使用时自动下载这些资源并存入本地缓存目录。因此，你可以完全离线阅读笔记本并查看已保存的输出，但运行依赖数据的笔记本需要联网并预留额外的磁盘空间。

<!--en:a9822b41-->
最后需要留意，后文部分进阶章节所需的内存或算力可能超出普通笔记本电脑的承载范围。建议先在 CPU 环境中学习基础章节，待工作负载需要时再迁移到本地 GPU 或云端机器。如果你正考虑购买用于深度学习的专用硬件，:numref:`sec_hardware_buyers` 提供了实用的选购指南。
