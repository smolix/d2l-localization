<!--en:b8107830-->
# 强化学习

<!--en:52cecb39-->
本书迄今为止的每个模型都是在静止的数据集上训练的：模型的预测绝不会改变下一个出现的样本。现在设想一个正在解数学题的语言模型。它写下一千个推理词元，直到最后验证器才告诉它答案是否正确。没有任何单个词元自带标签，而每一个词元都会改变模型接下来能写什么。在移动小车上平衡倒立摆的控制器也处于同样的境地：每一次推力都会改变它下一步必须纠正的倾角，而唯一的奖励就是摆杆保持直立的时间。:numref:`fig_rl_agent_env` 描绘了决策者——*智能体*（agent）——与它所作用的世界——*环境*（environment）——之间的这一闭环。

<!--en:4af4acea-->
![智能体与环境之间的闭环。在第 $t$ 步，智能体遵循其策略 $\pi$ 选择动作 $a_t$（蓝色）；受转移概率 $P$ 与奖励 $r$ 支配的环境返回奖励 $r_t$ 与下一状态 $s_{t+1}$（橙色）。不断重复这一交互便生成轨迹 $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$。](../img/mdl-rl-agent-env.svg)

<!--en:f2184032-->
由此引出两个核心问题：当奖励姗姗来迟时，哪些决策应当获得信用？当无人示范正确做法时，学习者又该如何找到好的决策？20 世纪 50 年代，Richard Bellman 在规则已知的情形下回答了第一个问题：按未来仍可获得的奖励为每个状态打分，将长视界问题化为一连串单步前瞻 :cite:`BellmanDPBook`。80 年代，Andrew Barto、Richard Sutton 与 Chris Watkins 通过试错学会了这些分数 :cite:`Barto.Sutton.Anderson.1983,Sutton.1988,Watkins.1989`，而 Ronald Williams 展示了如何直接根据尝试所获的奖励来改进决策规则——即*策略*（policy）:cite:`Williams.1992`。由于学习者自行采集数据，它的失误会改变接下来学到的样本分布，这也解释了为何当模型从未练习过从自身错误中恢复时，单靠模仿远远不够。

<!--en:18e46521-->
本章分三个阶段展开。首先，我们形式化马尔可夫决策过程（:numref:`sec_mdp`），在规则已知时计算精确最优策略（:numref:`sec_valueiter`），从采样转移中学习动作价值（:numref:`sec_qlearning`），并量化探索遗憾（:numref:`sec_exploration`）。接着，我们考察专家示教在长视界下遗漏了什么（:numref:`sec_imitation`），以及在已知物理动力学下连续动态规划如何化为线性二次型调节器（LQR）、迭代 LQR（iLQR）与滚动时域模型预测控制（MPC）（:numref:`sec_optimal_control`）。最后，我们通过计分函数梯度直接优化策略（:numref:`sec_policygradient`），借助基线与组相对权重降低方差（:numref:`sec_baselines`），并用神经网络取代查找表，进而勾勒出本章与下一章的方法版图（:numref:`sec_deeprl`）。

<!--en:a2aa64c4-->
所有示例均在 PyTorch 与 JAX 中运行，且大多小到足以将每一项估计与精确解逐一核对。:numref:`chap_deep_rl` 将继续探讨自举评论员、经验回放、学习得到的动力学模型以及固定离线数据集，而语言模型篇则会更深入地讨论基于偏好的后训练。

<!--en:5dd576ec-->
## 资源与延伸阅读 {.unnumbered}

<!--en:0124b728-->
以下免费开放的资源提供了理论阐述、课程、代码实现与经验指南。

<!--en:311cd888-->
**教材**

<!--en:cabb7b05-->
- Sutton 与 Barto，*Reinforcement Learning: An Introduction* :cite:`Sutton.Barto.2018` 系统介绍了价值方法、策略方法、规划与函数逼近。Sutton 与 Barto 凭借在强化学习领域的奠基性贡献荣获 2024 年图灵奖。

<!--en:1725f7f1-->
- Szepesvári，*Algorithms for Reinforcement Learning* :cite:`Szepesvari.2010` 在不到百页的篇幅中精炼阐述了本章的算法及其理论保证。

<!--en:2a027965-->
- Bertsekas，*A Course in Reinforcement Learning* :cite:`Bertsekas.2025` 从最优控制与动态规划的视角构建强化学习体系。

<!--en:fe304d58-->
- Agarwal、Jiang、Kakade 与 Sun，*Reinforcement Learning: Theory and Algorithms* :cite:`Agarwal.Jiang.Kakade.ea.2019` 给出了本章定性陈述的样本复杂度速率证明。

<!--en:e1e65e47-->
- Lattimore 与 Szepesvári，*Bandit Algorithms* :cite:`Lattimore.Szepesvari.2020` 是 :numref:`sec_exploration` 背后的完整理论著作。

<!--en:e53a40b7-->
- 针对 :numref:`sec_optimal_control`，:citet:`Kalman.1960` 与 :citet:`Anderson.Moore.2007` 发展了线性二次型调节器（LQR），微分动态规划 :cite:`Mayne.1966` 与迭代 LQR :cite:`Li.Todorov.2004` 将反向里卡蒂扫描推广至非线性轨迹优化，:citet:`Rawlings.Mayne.Diehl.2017` 涵盖带约束的滚动时域模型预测控制，而 :citet:`Tedrake.2023` 论述了欠驱动机器人与轨迹优化。

<!--en:3e1e13d6-->
**课程**

<!--en:13842fe7-->
- [Berkeley CS285: Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/) 在研究生层面涵盖策略梯度、价值方法、基于模型的学习与离线强化学习。

<!--en:6bc85c3c-->
- [Stanford CS234: Reinforcement Learning](https://web.stanford.edu/class/cs234/) 是范围与本章最接近的课程：基础理论、探索以及带理论保证的策略梯度。

<!--en:f4d069ff-->
- [Stanford CS224R: Deep Reinforcement Learning](https://cs224r.stanford.edu/) 聚焦实践，涵盖模仿学习与离线方法。

<!--en:982afea8-->
- [CMU 10-703: Deep Reinforcement Learning and Control](https://cmudeeprl.github.io/703website/) 将算法与控制及物理具身系统相结合。

<!--en:4947b987-->
- [MIT 6.7920: Reinforcement Learning: Foundations and Methods](https://web.mit.edu/6.7920/www/) 深入展开 :numref:`sec_valueiter` 引入的动态规划理论。

<!--en:ce8a4e45-->
**带注释的代码实现**

<!--en:217fb7cd-->
- [CleanRL](https://github.com/vwxyzjn/cleanrl) :cite:`Huang.Dossa.Ye.ea.2022` 提供了 :numref:`sec_deeprl` 之后讨论的主要深度强化学习算法的单文件、经基准测试的实现。

<!--en:ed5acff1-->
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) :cite:`Raffin.Hill.Gleave.ea.2021` 提供了相同算法的库级实现，并在配套模型库中附带调优超参数。

<!--en:76ce63c4-->
- [Gymnasium](https://gymnasium.farama.org/) :cite:`Towers.Kwiatkowski.Terry.ea.2024` 记录了本系列章节所用的环境接口文档。

<!--en:c6b3100d-->
**经验实践**

<!--en:beeca0d6-->
- [Spinning Up in Deep RL](https://spinningup.openai.com/) :cite:`Achiam.2018` 是一套从计分函数到 SAC 的精炼教程，适合对照可运行代码阅读。

<!--en:e4f655c4-->
- [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) :cite:`Huang.Dossa.Raffin.ea.2022` 记录了算法描述中常被省略的实现细节如何影响 PPO 的性能与可复现性。

<!--en:b7b234df-->
强化学习基础<br>**马尔可夫决策过程 · 动态规划 · 时序差分 · 探索 · 模仿学习 · 最优控制 · 策略梯度 · 方差缩减**

<!--en:649a629f-->
::: {.slide title="行动会改变学习者下一步看到的数据"}

<!--en:8619d0ac-->
[序贯决策闭环]{.kicker}

<!--en:d613a313-->
监督学习中的数据集静止不动，而序贯智能体的决策会改变未来状态并决定接下来到达的数据：

<!--en:690f2004-->
- **策略 $\pi(a_t \mid s_t)$**：将当前状态 $s_t$ 映射到动作 $a_t$（例如电机力矩、网格移动或生成的词元）。

<!--en:d78787d6-->
- **环境动力学 $P(s_{t+1} \mid s_t, a_t)$**：随机演化状态并输出标量奖励 $r_t$。

<!--en:8a74da1b-->
- **闭环反馈**：重复交互生成轨迹 $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$，其分布取决于策略 $\pi$。

<!--en:b64e2aef-->
::: {.slide title="延迟信用分配与试错搜索"}

<!--en:cf471910-->
[两大核心挑战]{.kicker}

<!--en:d511f929-->
- **时间信用分配**：当奖励仅在漫长推演的末尾到来时，早先的哪些决策该记功或担责？

<!--en:26aa3d27-->
- **贝尔曼原理（1957）**：用期望折扣未来回报为每个状态打分，将视界为 $1/(1-\gamma)$ 的问题化为单步前瞻。

<!--en:1019ab95-->
- **无教师探索**：在利用高价值动作与探索不确定动作之间取得平衡。

<!--en:84417a2a-->
::: {.slide title="基准 1：湿滑冰面颠覆最短路径直觉"}

<!--en:4a73abd6-->
[表格型 MDP 基准]{.kicker}

<!--en:a18fa7ed-->
我们的第一个贯穿基准是 $4 \times 4$ 的 `FrozenLake-v1`，它小到能求解至机器精度，又足够随机以击溃朴素贪心启发式：

<!--en:3396d493-->
- **湿滑转移核**：每条指令以 $1/3$ 概率按预期方向移动，并以各 $1/3$ 概率向两侧垂直打滑。

<!--en:e58ddad8-->
- **最短路径对比考虑打滑的最优解**：沿平静冰面的 6 步最短路径仅在 **$4.5\%$** 的回合中成功，因为打滑会把它甩进相邻冰洞。

<!--en:9e23e6ba-->
- **风险最小化控制**：最优策略 $\pi^*$ 在 **$73.0\%$** 的回合中抵达终点——在四个格子里甚至故意指向*背离*终点的方向，以将落洞风险降至最低。

<!--en:6e4f071c-->
::: {.slide title="基准 2：作为验证器 MDP 的语言生成"}

<!--en:015b2589-->
[语言模型后训练基准]{.kicker}

<!--en:80215e22-->
- **坍缩的单步视角**：在确定性词元追加与终局奖励 $r(x, y) \in \{0, 1\}$ 下，整段回复 $y$ 相当于在提示 $x$ 处采取的单个动作。

<!--en:ee8e9eb3-->
- **参考策略对比上限**：均匀 softmax 参考策略的通过率为 $6.2\%$（在 `2+2` 与 `3*4` 上为 $\approx 1/8$，在无解的 `8*8` 与 `9*9` 上为 $0$），而理论上限为 $50\%$。

<!--en:c0cf26e0-->
- **奖励投机隐患**：第九个候选是兜底回复（“4, 12, 64 or 81”）；精确检查器给它打 $0$ 分，而宽松的子串检查器会在每个提示上都给它发 $1.0$ 分。

<!--en:b9813a17-->
::: {.slide title="第 §{num:chap_reinforcement_learning} 章路线图：从精确表格到神经评论员"}

<!--en:deaa4fa5-->
[架构与算法演进]{.kicker}

<!--en:c7209fe6-->
- **从已知到未知物理（§§{sec_mdp}–§{num:sec_exploration}）**：形式化 MDP，求解贝尔曼压缩扫描，从单次样本学习 $Q^*$，并借助 UCB 与汤普森采样界定探索遗憾。

<!--en:20140ac7-->
- **示教与连续物理（§§{sec_imitation}–§{num:sec_optimal_control}）**：诊断 $O(\varepsilon T^2)$ 克隆偏移（DAgger），并通过 里卡蒂 LQR、iLQR 与滚动时域 MPC 求解连续线性/非线性控制。

<!--en:92eabaa7-->
- **策略梯度与神经评论员（§§{sec_policygradient}–§{num:sec_deeprl}）**：通过 REINFORCE、基线、RLOO、GRPO 与 `tanh` MLP 评论员对随机策略求微并优化。

<!--en:9d54645d-->
::: {.slide title="概念检验：刻画序贯决策问题"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:ceb8c25b-->
在进入 §{sec_mdp} 之前，先思考这三个基础问题：

<!--en:49386d38-->
1. **信用分配与折扣**：哪个折扣因子 $\gamma$ 对应 $50$ 步的有效规划视界 $1/(1-\gamma)$？$50$ 步之后的奖励获得多大权重？

<!--en:e757b251-->
2. **随机控制**：在湿滑 FrozenLake 的 9 号格（正上方是 5 号洞），为何最优策略下达*向下*指令，即便*向下*有三分之二的概率向两侧打滑？

<!--en:096f282a-->
3. **奖励设定**：为何在 4 提示算术任务上，只检查正确答案是否作为子串出现的宽松验证器会失效？

<!--en:557b98b6-->
**解答**：

<!--en:045bda33-->
1. 令 $1/(1-\gamma) = 50$ 得 $\gamma = 0.98$，一个视界之外的奖励权重为 $0.98^{50} \approx e^{-1} \approx 0.368$。

<!--en:8a8ac5e9-->
2. 在 9 号格下达*向左*、*向右*或*向上*均有 $1/3$ 概率滑进 5 号洞，而*向下*的单步落洞风险为 $0$，只会落入安全的 8、13 或 10 号格。

<!--en:e0662bdd-->
3. 优化器会钻空子，在每个提示上都输出兜底回复“one of 4, 12, 64 or 81”，不解算术题就能拿到 $1.0$。
