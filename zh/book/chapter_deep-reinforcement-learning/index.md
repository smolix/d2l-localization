<!--en:ff4a4c24-->
# 深度强化学习

<!--en:b4a2a305-->
:numref:`chap_reinforcement_learning` 中的最后一个智能体经过几十万步才将倒立摆甩起来。在仿真器里这很便宜，但真实机械臂还没练成就先磨损了，用自身回答来训练的语言模型也不能每更新一次就丢弃整批回答。那个智能体每次都要等完整回合结束，每批数据只用一次，而且从未限制单次更新把策略改得多远。单个样本究竟能教会智能体多少东西？当我们试图从它身上榨取更多信息时，又会出什么问题？

<!--en:d7be8a07-->
四个核心思想给出了答案，但各自也伴随特有的误差。智能体可以信任学到的剩余回合估计，而不必等待回合结束 :cite:`Samuel.1959,Sutton.1988`，但估计在早期存在偏差。它可以复用旧策略的数据，通过重加权或回放复用旧数据 :cite:`Lin.1992`，但数据会过时，回归目标也会移动。它可以按策略行为的变化幅度来约束每次更新 :cite:`Kakade.Langford.2002,Schulman.Wolski.Dhariwal.ea.2017`，但约束只限制单步幅度，不决定长期走向。它还可以学习环境模型并在模型中规划 :cite:`Sutton.1990`，但会继承模型误差，且每一步都需要额外计算。一旦学到的目标、跨状态共享的网络与来自另一策略的数据三者结合，价值估计就可能发散，而表格方法绝不会如此。控制器、博弈程序和后训练语言模型正是建立在这些思想之上。

<!--en:6a9175ed-->
本章分三个阶段展开这些思想。首先讨论同轨策略与正则化策略优化：:numref:`sec_actorcritic` 用自举评论员和多步优势取代等待完整回合；:numref:`sec_ppo` 通过概率比裁剪在多次受控更新中复用每次采样轨迹；:numref:`sec_regularized` 在奖励本身由偏好比较拟合得到时，将策略锚定到参考分布。接着转向异轨策略回放与规划：:numref:`sec_dqn` 用冻结的目标网络副本和双重深度 Q 网络（double DQN）稳定基于回放转移的神经 Q 学习；:numref:`sec_sac` 将双评论员与最大熵连续演员相结合，只需几千步就能甩起倒立摆；:numref:`sec_model_based` 从几百步交互中学习物理动力学并在模型内规划。最后研究无在线探索或无转移不确定性的场景：:numref:`sec_offline` 从固定日志中保守学习，而 :numref:`sec_rl_sequences` 将本章工具特化到词元级的语言模型后训练。

<!--en:0a3d8bbd-->
CartPole 在统一的交互步数坐标轴上承载离散动作方法，Pendulum 承载柔性演员–评论员和所学模型，验证器任务与两个小型网格世界则提供精确的闭式检验。所有示例均可在 PyTorch 和 JAX 的 CPU 上几分钟内运行完毕。:numref:`fig_rl_roadmap` 与 :numref:`tab_rl_map` 定位了两章中的所有方法，:numref:`sec_deep_rl-further-reading` 梳理了超出本章范围的扩展方向，而语言模型部分则讨论大规模的基于偏好的后训练。

<!--en:fcb2e89d-->
深度强化学习：样本效率与函数逼近<br>**自举评论员 · 信赖域 · KL 惩罚 · 经验回放池 · 世界模型 · 离线日志 · 大语言模型后训练**

<!--en:2a2457a4-->
::: {.slide title="为什么朴素策略梯度会浪费交互样本"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:5b0222ea-->
- **等待完整回合**：蒙特卡洛回报 $\hat{G}_t$ 迫使学习停等到回合终止或触及步数上限。

<!--en:d2c602f2-->
- **一次性经验**：每批 $1{,}600$ 条转移只驱动一次梯度更新，随即被丢弃。

<!--en:4b61e0fb-->
- **无约束的参数步长**：没有任何机制限制一次带噪更新对动作概率的改变幅度，可能导致不可逆的策略崩溃。

<!--en:08485b7a-->
::: {.slide title="从每个样本榨取更多信息的四种机制"}

<!--en:1388122f-->
[核心思想]{.kicker}

<!--en:6c7c55fc-->
- **1. 自举评论员（§{sec_actorcritic}，§{sec_dqn}–§{num:sec_sac}）**：用评论员取代回合尾部 $\hat{G}_{t+1}$，代价是早期评论员偏差 $e(s')$。

<!--en:4b7976f8-->
- **2. 复用旧转移（§{sec_ppo}，§{sec_dqn}–§{num:sec_offline}）**：取代新鲜采样，代价是分布偏移与移动目标。

<!--en:309b5e65-->
- **3. 约束策略偏移（§{sec_ppo}–§{num:sec_regularized}，§{sec_rl_sequences}）**：通过概率比裁剪或相对 $\pi_{\textrm{ref}}$ 的 KL 牵引限制步幅。

<!--en:c929d493-->
- **4. 在世界模型中规划（§{sec_model_based}）**：用测试期推演替代真实试错，代价是展开误差累积。

<!--en:1c8c8cec-->
::: {.slide title="致命三元组：价值网络何时发散"}

<!--en:c6154d07-->
[根本隐患]{.kicker}

<!--en:d6fc516a-->
- **1. 自举**：目标 $y = r + \gamma \hat{V}_w(s')$ 随网络自身预测而移动。

<!--en:bcc0f0d4-->
- **2. 函数逼近**：共享参数 $w$ 将所有状态全局耦合在一起。

<!--en:8d228ef2-->
- **3. 异轨策略数据**：转移来自经验回放池或固定日志而非当前策略，即便在 Baird 线性 MDP 上也会导致 $\|\mathbf{w}\|_\infty \to \infty$（§{sec_dqn}）。

<!--en:d8bf700d-->
::: {.slide title="深度强化学习方法分类图谱"}

<!--en:abaa9b03-->
[算法图谱]{.kicker}

<!--en:d85c6b8e-->
- **两条组织轴**：第 §{num:chap_reinforcement_learning} 章与第 §{num:chap_deep_rl} 章中的每种方法都按*学习对象*（策略、动作价值或动力学模型）和*驱动更新的数据来源*（同轨策略、异轨策略回放或固定离线日志）定位。

<!--en:29887adb-->
- **自左向右演进**：从严格同轨策略采样（§{sec_actorcritic}），走向受控多轮批次复用（§{sec_ppo}）、异轨策略经验回放池（§{sec_dqn}–§{num:sec_model_based}）以及纯离线数据集（§{sec_offline}–§{num:sec_rl_sequences}）。

<!--en:ec7026bf-->
::: {.slide title="贯穿全章的基准与样本效率提升"}

<!--en:f83b166d-->
[实验套件]{.kicker}

<!--en:09d2058f-->
- **连续控制 Pendulum-v1（目标 $\ge -200$）**：样本开销从 REINFORCE 的 $\sim 300\text{k}$ 步降至 SAC（§{sec_sac}）的 $2.4\text{k}$–$11\text{k}$ 步，以及世界模型 MPC（§{sec_model_based}）的 $200$–$800$ 步。

<!--en:4f979d80-->
- **离散控制 CartPole-v1（上限 $500$）**：多轮 PPO（§{sec_ppo}）将单轮更新的样本开销减半（$\gtrsim 50\text{k} \to \sim 25\text{k}$ 步），DQN（§{sec_dqn}）在 $\sim 40\text{k}$ 步求解。

<!--en:03895502-->
- **精确表格与验证器审计**：对照闭式最优解诊断奖励投机（§{sec_regularized}，§{sec_rl_sequences}）与离线高估（§{sec_offline}）。

<!--en:258bf3c6-->
::: {.slide title="第 §{num:chap_deep_rl} 章路线图：八个核心问题"}

<!--en:123f19cf-->
[学习指南]{.kicker}

<!--en:bf63b610-->
| 小节 | 核心问题 | 核心数学机制 |

<!--en:c46cf16b-->
| **§{sec_actorcritic} 演员–评论员与 GAE** | 策略必须等到回合结束才能更新吗？ | TD 误差 $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ 与反向扫描 $\sum_l (\gamma\lambda)^l \delta_{t+l}$ |

<!--en:258a6ca9-->
| **§{sec_ppo} 信赖域与 PPO** | 一批数据能安全驱动多少次更新？ | 单步重要性比 $\rho_t(\theta)$ 与裁剪替代目标 $\min(\rho_t \hat{A}_t, \textrm{clip}(\rho_t)\hat{A}_t)$ |

<!--en:d89282f4-->
| **§{sec_regularized} KL 正则化强化学习** | 策略可以偏离偏好数据多远？ | 参考倾斜 $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$ 与柔性回溯 $V_\beta = \beta \log \sum_a \pi_{\textrm{ref}} e^{Q_\beta/\beta}$ |

<!--en:6d4eaf3b-->
| **§{sec_dqn} 深度 Q 网络** | 神经网络能否从任意转移学习价值？ | 均匀经验回放、冻结目标网络 $Q_{w^-}$ 与 Double DQN 解耦 |

<!--en:7ea30964-->
| **§{sec_sac} 柔性演员–评论员** | 如何在 $3{,}000$ 步内学会连续控制？ | 最大熵目标 $-\beta \log \pi$、压缩高斯雅可比行列式、双评论员 $\min_j Q_j$ |

<!--en:47c64869-->
| **§{sec_model_based} 世界模型与 MPC** | 学到的物理模型能否规划倒立摆起摆？ | 状态增量回归 $\hat{f}_\phi(s,a)$、热启动随机打靶、策略蒸馏 |

<!--en:d5eb5c1c-->
| **§{sec_offline} 离线强化学习** | 不允许任何新试错时能学到什么？ | 经验 MDP 拼接与悲观惩罚 $-\kappa/\sqrt{n(s,a)}$（CQL / TD3+BC） |

<!--en:71cf2b77-->
| **§{sec_rl_sequences} 序列强化学习** | 当动作是词元时，哪些方法依然有效？ | 词元信用分解、可验证奖励、带 $k_3$ KL 损失的 GRPO 与 DPO |
