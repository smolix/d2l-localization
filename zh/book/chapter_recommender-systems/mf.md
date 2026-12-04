<!--en:950283c6-->
# 矩阵分解

<!--en:94fbad73-->
矩阵分解（matrix factorization，MF）用低维向量表示每位用户与每个物品，并利用二者内积预测评分 :cite:`Koren.Bell.Volinsky.2009`。该方法因 Netflix Prize 竞赛而声名大噪，当时潜因子模型是夺冠集成方案的核心组件 :cite:`Toscher.Jahrer.Bell.2009`。它的长久价值既体现在实用效果上，也体现在概念启发上：稀疏交互矩阵可以通过两组紧凑的嵌入向量来建模，并在所有已观测评分之间共享统计强度。

<!--en:3cb5b6c6-->
## 矩阵分解模型

<!--en:4f4fe183-->
设 $\mathbf R\in\mathbb R^{m\times n}$ 包含 $m$ 名用户对 $n$ 个物品的显式评分。我们用 $\hat{\mathbf R}=\mathbf P\mathbf Q^\top$ 近似它，其中 $\mathbf P\in\mathbb R^{m\times k}$ 存放用户嵌入，$\mathbf Q\in\mathbb R^{n\times k}$ 存放物品嵌入，且 $k\ll\min(m,n)$。

<!--en:59ae3be0-->
行向量 $\mathbf p_u$ 表示用户 $u$，行向量 $\mathbf q_i$ 表示物品 $i$；当两个嵌入方向一致时，其内积较大。单个坐标通常不应直接解读为固定的语义属性：用同一个正交矩阵同时旋转两个嵌入空间，所有预测值都保持不变。模型识别出的是有用的相对几何结构，而非每个潜在坐标的唯一语义标签。预测评分矩阵为

<!--en:c97b0bdc-->
单纯的内积忽略了系统性偏移：有些用户打分普遍偏高，有些物品在所有用户中得分普遍偏高。引入用户偏置与物品偏置即可刻画这类效应：

<!--en:9f276c94-->
我们仅在已观测集合 $\mathcal K$ 上拟合模型，并对所有待学参数施加正则化：

<!--en:a238ec7c-->
该损失不会将缺失条目当作零分处理。系数 $\lambda$ 惩罚嵌入向量与偏置项的幅值，模型参数可通过随机梯度方法拟合。

<!--en:d13b3fbe-->
![矩阵分解查找用户嵌入 $\mathbf p_u$ 与物品嵌入 $\mathbf q_i$，以其内积加上用户和物品偏置预测 $R_{ui}$；各参数在稀疏交互矩阵上共享信息。](../img/rec-mf.svg)

<!--en:9771c4a7-->
## 模型实现

<!--en:df6b82df-->
首先实现上述矩阵分解模型。用户和物品的潜因子可用 `nn.Embedding` 创建：嵌入表的行数等于用户数或物品数，宽度等于潜因子维度 $k$；将宽度设为 1 时，同样可以用 `nn.Embedding` 创建用户与物品偏置。在 `forward` 函数中，根据用户和物品 ID 查找对应嵌入。

<!--en:8d4bbf06-->
在 Gluon 中，嵌入表的行数和宽度分别对应 `input_dim` 和 `output_dim` 参数。

<!--en:34323a43-->
在 PyTorch 中，嵌入表的行数和宽度分别对应 `num_embeddings` 和 `embedding_dim` 参数。

<!--en:60265a55-->
## 评估指标

<!--en:1b972772-->
接着实现均方根误差（root-mean-square error，RMSE）指标，它常用于衡量模型预测分值与真实观测评分之间的差异 :cite:`Gunawardana.Shani.2015`。RMSE 定义为：

<!--en:6c73d3f8-->
其中 $\mathcal{T}$ 是待评估的用户–物品对集合，$|\mathcal{T}|$ 为该集合的大小。

<!--en:63e22ef8-->
这里可以直接调用 MXNet `mx.gluon.metric` 提供的 RMSE 函数。

<!--en:1a30daaa-->
我们在测试集上累加平方误差，最后开平方得到 RMSE。

<!--en:3408e754-->
## 训练和评估模型

<!--en:0523ab4b-->
在训练函数中，我们采用带权重衰减的 $\ell_2$ 损失；权重衰减机制与 $\ell_2$ 正则化具有同等作用。

<!--en:01c92da0-->
最后将各部分串联起来训练模型，这里将潜因子维度设为 30。

<!--en:f4f86c24-->
下面用训练好的模型预测用户（ID 20）对物品（ID 30）可能给出的评分。

<!--en:30ac03ff-->
## 小结

<!--en:c09d2907-->
* 矩阵分解模型广泛应用于推荐系统，可用于预测用户对物品可能给出的评分。

<!--en:cd4c0e6c-->
* 我们可以面向推荐系统实现并训练矩阵分解模型。

<!--en:2294243a-->
## 练习

<!--en:996c00d7-->
1. `split_and_load_ml100k` 默认使用 `split_mode='seq-aware'`，因此上文测试集保存的是每位用户最近一次评分。用相同超参数在 `split_mode='random'` 上训练 `MF`，报告两种划分下的测试 RMSE，并从两个测试集各自要求模型预测的目标出发解释差异原因。

<!--en:b173390d-->
1. `MF` 没有设置全局偏移项，因此初始化为零的偏置表必须自行吸收约 3.5 的平均分。请添加一个可学习的全局偏移 $\mu$，并再编写一个仅保留 $\mu + b_u + b_i$ 的变体。在相同设置下训练这两个模型，将它们的测试 RMSE 与 `MF` 以及将 $\mu$ 固定为训练集均值的常数预测对比。`MF` 相对于常数预测的提升中，有多大一部分来自偏置项？

<!--en:221ede80-->
1. 在 `train_recsys_rating` 中，Adam 的权重衰减会在每一步向所有参数的梯度加上 $\lambda\boldsymbol\theta$，包括并未出现在当前小批量中的用户嵌入行。而许多 SGD 实现最小化的则是 $\sum_{(u,i)\in\mathcal K}\big[(R_{ui}-\hat R_{ui})^2
   +\lambda(\|\mathbf p_u\|^2+\|\mathbf q_i\|^2)\big]$。对一名拥有 $n_u$ 条训练评分的用户，统计在一轮训练中，上述两种方案以及正文中仅对 $\|\mathbf P\|_F^2$ 惩罚一次的目标函数各自将 $\mathbf p_u$ 向零拉近多少次。哪种方案对高频用户的正则化强度高于低频用户？

<!--en:e406a66b-->
1. 取 $k \in \{1, 5, 30, 100\}$ 且权重衰减 $\in \{0, 10^{-5}, 10^{-3}\}$ 训练 `MF`，将最终训练损失与测试 RMSE 整理成表。该模型共有 $(m+n)(k+1)$ 个参数：当 $k$ 取何值时参数量超过训练评分总数？在不同权重衰减下，测试 RMSE 开始回升的 $k$ 值是否相同？

<!--en:ada09c00-->
1. 证明：对任意可逆矩阵 $\mathbf A$，将 $\mathbf P$ 替换为 $\mathbf P\mathbf A$、将 $\mathbf Q$ 替换为 $\mathbf Q\mathbf A^{-\top}$ 不会改变任何预测值，而正则化项 $\|\mathbf P\|_F^2+\|\mathbf Q\|_F^2$ 仅当 $\mathbf A$ 为正交矩阵时保持不变。接着证明 $\min\{\tfrac12(\|\mathbf P\|_F^2+\|\mathbf Q\|_F^2) :
   \mathbf P\mathbf Q^\top=\mathbf X\}=\|\mathbf X\|_*$，即 $\mathbf X$ 的奇异值之和（:numref:`sec_mdl-svd-low-rank`）：上界可将奇异值分解 $\mathbf X=\mathbf U\boldsymbol\Sigma\mathbf V^\top$ 中的奇异值平分给两个因子；下界可将 $\|\mathbf X\|_*=\operatorname{tr}(\mathbf U^\top\mathbf X
   \mathbf V)$ 写出并对 $\langle\mathbf U^\top\mathbf P,\mathbf V^\top\mathbf Q\rangle_F$ 应用柯西–施瓦茨不等式。这说明带该正则化项的目标函数偏好怎样秩的矩阵？

<!--en:8fb9b323-->
[讨论](https://d2l.discourse.group/t/400)

<!--en:8fb9b323-2-->
[讨论](https://d2l.discourse.group/t/400)

<!--en:92209a84-->
::: {.slide title="矩阵分解"}

<!--en:9f10499c-->
**矩阵分解**——所有其他推荐算法都要与之较量的经典基线。将评分矩阵 $\mathbf{R} \in \mathbb{R}^{m \times n}$（用户 × 物品）近似为低秩乘积：

<!--en:70d1d40d-->
用户 $u$ 对应 $k$ 维潜向量 $\mathbf{p}_u$，物品 $i$ 对应 $\mathbf{q}_i$；预测评分等于二者点积加上偏置项：

<!--en:2b16694c-->
训练过程最小化已观测评分上的平方误差加正则化项：

<!--en:d776e5ef-->
因赢得 Netflix Prize 时代而闻名（Koren et al., 2009）。至今仍是强力基线，深度模型在此基础上进一步扩充容量。

<!--en:1f81fede-->
::: {.slide title="点积衡量用户–物品匹配度"}

<!--en:22f651cd-->
两张嵌入表 + 每个用户 / 每个物品的偏置：

<!--en:212e977a-->
::: {.slide title="RMSE 评估留出的已观测评分"}

<!--en:f224df2e-->
标准评分预测指标：

<!--en:d177718f-->
::: {.slide title="仅已观测评分进入目标函数"}

<!--en:a4cb9e98-->
在 MSE 损失上配合 $\ell_2$ 权重衰减运行 Adam（约束嵌入幅值，对未观测对尤为关键）：

<!--en:67c0984f-->
::: {.slide title="拟合出的子空间无须具备具名坐标"}

<!--en:b39d878e-->
初始化嵌入表并运行评分预测训练：

<!--en:592f8a10-->
::: {.slide title="拟合出的子空间无须具备具名坐标（续）"}

<!--en:43c9636d-->
最终 RMSE 是在 1–5 分制上的平均预测误差。训练好的模型可为任意用户–物品对打分：

<!--en:f5d006d3-->
::: {.slide title="低秩结构在稀疏评分间共享证据"}

<!--en:2de721fb-->
- 矩阵分解 = 用户 × 物品评分矩阵的低秩近似。

<!--en:cb5af6e6-->
- $\hat r_{ui} = \mathbf{p}_u^\top \mathbf{q}_i + b_u + b_i$，采用 MSE + 权重衰减训练。

<!--en:a1490462-->
- 点积是*唯一的*非线性（双线性）交互；神经协同过滤用多层感知机取代它。

<!--en:ee71a163-->
- 冷启动（新用户或新物品）会使所有纯嵌入方法失效——本章后文的富特征 CTR 模型专门解决这一问题。
