<!--en:7902ddfd-->
# 延伸阅读

<!--en:c45e1dc7-->
本章每一节讲授一种核心方法并在小型任务上实测其效果。读者翻开近期论文时会遇到这些方法的诸多变体，而大多数变体只改动了一件事：更新规则的某处细节、更新可用什么数据，或者更新约束什么对象。本页按章节顺序点名读者最常遇到的变体，说明各自针对的问题与改动之处，最后列出参考资料以及一个完整构建 :numref:`sec_rl_sequences` 后训练循环的实践项目。

<!--en:e16fc97d-->
## 实践中的策略优化

<!--en:3a647a0d-->
:numref:`sec_ppo` 的 PPO 足以达到 CartPole 的上限，但在更难任务上复现已发表结果的实现往往包含许多论文很少明说的细节选择。:citet:`Huang.Dossa.Raffin.ea.2022` 将其中 37 项细节逐一追溯到参考代码行。对更新影响最大的几项如下：

<!--en:e3d9467b-->
| 细节 | 改动之处 |

<!--en:d331c4dc-->
| 观测与奖励规范化 | 滑动统计量使网络输入与评论员目标保持在单位尺度附近 |

<!--en:b34efdf3-->
| 小批量内优势规范化 | 将 :numref:`sec_baselines` 的批内标准化应用于每个小批量 |

<!--en:2cfda119-->
| 学习率退火至零 | 训练后期步幅逐渐缩小 |

<!--en:203d32d7-->
| 正交初始化与小权重策略头 | 初始策略近乎均匀，使首批概率比贴近 1 |

<!--en:d2749ec0-->
| 全局梯度范数截断 | 同时在参数空间中限制单步幅度 |

<!--en:d6bc0311-->
| 演员与评论员共用单一损失 | 策略、价值与熵项共享每次小批量遍历，而 :numref:`sec_ppo` 先拟合评论员 |

<!--en:2b7af87a-->
| 价值损失裁剪 | 对评论员改动设裁剪区间（部分实现采用，部分未采用） |

<!--en:eadfa0d7-->
| 基于近似 KL 的早停 | 一旦实测 KL 超过阈值便终止当前批次的遍历 |

<!--en:daea6e43-->
两项实证研究衡量了其中哪些真正关键。:citet:`Engstrom.Ilyas.Santurkar.ea.2020` 发现，去掉这些细节后 PPO 的比值会自由越出裁剪区间，而给 TRPO 配上同样细节后表现几乎与 PPO 不相上下，可见 PPO 的很大一部分优势来自目标函数之外的代码细节。:citet:`Andrychowicz.Raichuk.Stanczyk.ea.2021` 在此类选择的网格上训练了数十万个智能体并提炼出建议：观测规范化在多数任务上有帮助，但两项研究均未发现价值损失裁剪有效。对照 :numref:`sec_ppo` 阅读一份维护良好的单文件实现，便能把这张表落到代码上。

<!--en:973bddb1-->
PPO 原论文还提供了第二种步幅约束方式 :cite:`Schulman.Wolski.Dhariwal.ea.2017`：对偏离旧策略的 KL 散度施加惩罚，若某批超出目标 KL 就把惩罚权重翻倍，低于目标则减半。在论文实验中它的表现逊于裁剪，但与 :numref:`sec_regularized` 中相对固定参考策略的惩罚颇为相近。

<!--en:f4fdeda7-->
在分布式训练中，多个演员进程使用滞后于学习器数次更新的策略副本采集数据。IMPALA 的 V-trace 目标 :cite:`Espeholt.Soyer.Munos.ea.2018` 用截断在 1 处的重要性比校正 :numref:`sec_actorcritic` 的 $n$ 步目标：截断控制住方差，代价是目标估计的是介于演员策略与学习器策略之间的某种策略的价值。

<!--en:a0168576-->
当仿真器本身运行在 GPU 上时，数千个环境并行推进，成本变成了挂钟时间而非样本数 :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`。此时超大批量 PPO 配合域随机化成为足式与灵巧机器人的标准配方 :cite:`Rudin.Hoeller.Reist.ea.2022`，而下文的异轨策略与基于模型方法则更适合在真实硬件上采样。

<!--en:af00877e-->
## DQN 之后的价值学习

<!--en:eeb56867-->
:numref:`sec_dqn` 中的 DQN 在 CartPole 上需要数万步，且对带噪估计取最大会引入高估。后续方法各自改动了一个部件：多步目标把 :numref:`sec_actorcritic` 的 $n$ 步回报嵌入 Q 学习目标，使奖励以更少更新回传到更早状态；优先经验回放 :cite:`Schaul.Quan.Antonoglou.ea.2016` 按 TD 误差比例采样转移，并用重要性权重消除由此引入的偏差；决斗网络（dueling network）:cite:`Wang.Schaul.Hessel.ea.2016` 将输出拆分为状态价值与逐动作优势，使共享的状态价值能从所有动作的转移中学习。

<!--en:a747ee68-->
分布式强化学习（distributional RL）学习回报的完整分布而非均值，建立在分布版本的贝尔曼方程之上 :cite:`Bellemare.Dabney.Munos.2017`。:citet:`Lyle.Castro.Bellemare.2019` 证明，在表格与线性设定下它学到的期望价值与普通更新完全一致，可见其收益来自更丰富的目标对深度网络表征的塑造。Rainbow :cite:`Hessel.Modayil.vanHasselt.ea.2018` 集成了其中六项改进（含 :numref:`sec_dqn` 的双重估计器）；其在 Atari 上的消融实验将优先回放与多步目标排在最重要位置，将双重估计器与决斗头排在最末。后来的发现与 Lyle 等人的观点遥相呼应：将标量目标分散到离散化回报的相邻分箱上、用交叉熵损失训练评论员，在平方损失失效的大网络上依然能够良好扩展 :cite:`Farebrother.Orbay.Vuong.ea.2024`。下文提及的 Dreamer 与 TD-MPC2 均采用此类损失训练价值函数。

<!--en:8ed574de-->
:citet:`vanHasselt.Doron.Strub.ea.2018` 在大量配置下实测了 :numref:`sec_dqn` 致命三元组在深度 Q 网络中引发问题的频率：无界发散其实罕见，但估计值一度涨过任何可达回报的现象却很普遍，多步目标与目标网络能减少这类情形。两项较新设计干脆放弃了 :numref:`sec_dqn` 的两项修补：PQN :cite:`Gallici.Fellows.Ellis.ea.2025` 在许多并行环境的批次上训练并在网络中加入层规范化，既不用经验回放池也不用目标网络；流式方法 :cite:`Elsayed.Vasan.Mahmood.2024` 在规范化观测和奖励并限制单步幅度后，每条转移到达时仅学习一次。可见经验回放与冻结副本只是应对相关数据与移动目标的一种解法，并非唯一解法。

<!--en:6ccc93a2-->
## 2018 年以来的连续控制

<!--en:6a0c1161-->
针对确定性演员容易爬上评论员误差峰的 DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016`，TD3 :cite:`Fujimoto.vanHoof.Meger.2018` 作了三项改动：:numref:`sec_sac` 采纳的双评论员、低于评论员频率的延迟演员更新，以及在目标动作上加噪声以防止演员钻评论员窄尖峰的空子。

<!--en:5e87cef5-->
此后大部分进展来自提高每步环境交互对应的梯度步数（即 :numref:`sec_sac` 的更新–数据比），同时避免评论员估值失控。REDQ :cite:`Chen.Wang.Zhou.ea.2021` 维护大型评论员集成并每次随机取一对求最小，从而支撑极高更新比；DroQ :cite:`Hiraoka.Imagawa.Hashimoto.ea.2022` 用两个带暂退法（dropout）和层规范化的评论员替代大集成；CrossQ :cite:`Bhatt.Palenicek.Belousov.ea.2024` 则是例外——它在每步仅更新一次且没有目标网络的情况下追平了 REDQ，做法是在评论员中使用批量规范化并将当前与下一状态–动作对拼成同一批通过网络，使两者共享统计量；BRO :cite:`Nauman.Ostaszewski.Jankowski.ea.2024` 将评论员扩展为带层规范化的宽残差网络并加入乐观探索。与 PQN 一脉相承的共同主线正是评论员内部的规范化。

<!--en:dbd6958e-->
高估并非更新比的唯一瓶颈。:citet:`Nikishin.Schwarzer.DOro.ea.2022` 发现高更新比智能体会过度拟合最早的数据、随后难以吸收新数据（首因偏差），而在保留经验回放池的同时定期重置网络参数可恢复学习能力。借助定期重置，更新比还能进一步抬高，直到回报不再增长 :cite:`DOro.Schwarzer.Nikishin.ea.2023`。

<!--en:4671e4cb-->
## 模型、想象与搜索

<!--en:ef7763ae-->
:numref:`sec_model_based` 中的规划器每走一步真实交互都要消耗数千次模型求值，且只在数据附近信任模型；以下方法以不同方式利用学到的模型。Dyna :cite:`Sutton.1990` 用模型为无模型学习器想象额外转移（如 :numref:`sec_qlearning` 的计数模型在真实步间隙驱动 Q 学习更新）。MBPO :cite:`Janner.Fu.Zhang.ea.2019` 保持想象推演很短——从经验回放池状态出发分支推演几步——并混入柔性演员–评论员的批次中，从而将模型累积误差控制在较小范围。前文提及的 REDQ 不用模型就追平了 MBPO 的样本效率，说明 MBPO 的很大一部分收益源自每步真实交互对应的更多更新。

<!--en:ae2866c9-->
PETS :cite:`Chua.Calandra.McAllister.ea.2018` 拟合概率网络集成并用交叉熵方法在采样轨迹上规划：集成成员在数据稠密处意见一致、在稀疏处产生分歧，分歧本身就标出了规划不可信的区域。Dreamer :cite:`Hafner.Pasukonis.Ba.ea.2025` 直接从图像在学到的潜在空间中拟合循环动力学模型，并完全在想象的潜在轨迹上训练演员与评论员，凭一套统一超参数横跨众多领域。

<!--en:4ca316a1-->
将搜索与学习价值函数结合，便补齐了 :numref:`sec_model_based` 的闭环。AlphaZero :cite:`Silver.Schrittwieser.Simonyan.ea.2017,Silver.Hubert.Schrittwieser.ea.2018` 以棋类规则为模型、在叶节点接上价值网络进行搜索，再把搜索选择蒸馏进策略。MuZero :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020` 学习的模型根本不预测观测，只预测奖励、价值与策略，并在其中搜索。TD-MPC2 :cite:`Hansen.Su.Wang.2024` 在潜在模型中做短视野规划，并用学到的价值函数收束每条计划。

<!--en:e1a51a38-->
只要离线学习器在数据稀薄处不轻信模型，学到的模型在无法采集新数据时同样大有用武之地。MOPO :cite:`Yu.Thomas.Yu.ea.2020` 与 MOReL :cite:`Kidambi.Rajeswaran.Netrapalli.ea.2020` 在模型集成出现分歧处惩罚想象奖励——本质上是将 :numref:`sec_offline` 的悲观主义施加到了模型之上。

<!--en:ddb2a44d-->
## 大规模离线方法

<!--en:3e2199a9-->
:numref:`sec_offline` 的惩罚随日志中状态–动作对计数的平方根缩小。在连续动作空间里，学得策略提议的几乎每个动作计数都是零，因此深度离线方法用网络可估计的量取代计数。它们按约束对象的不同而区分：

<!--en:0812710f-->
| 方法 | 约束对象 | 机制 |

<!--en:03f34a7b-->
| BCQ :cite:`Fujimoto.Meger.Precup.2019` | 策略允许采取的动作 | 用日志动作的生成模型提议候选，策略只在候选中挑选 |

<!--en:617d5a47-->
| CQL :cite:`Kumar.Zhou.Tucker.ea.2020` | 动作价值 | 损失项在策略动作上压低 $Q$、在日志动作上抬高它 |

<!--en:6727e182-->
| IQL :cite:`Kostrikov.Nair.Levine.2022` | 回溯所查询的动作 | 仅在日志动作上将 $V$ 拟合到 $Q$ 的高分位期望（upper expectile），再以优势加权回归提取策略 |

<!--en:d4c9ebf6-->
| TD3+BC :cite:`Fujimoto.Gu.2021` | 策略与数据的距离 | 在 TD3 演员损失中加入行为克隆项 |

<!--en:4facf895-->
另一大家族——回报条件化序列模型——及其局限已在 :numref:`sec_offline` 中讨论。

<!--en:bb6913cb-->
上述多数方法拟合高斯或确定性策略，但人类示教往往并非这种形状：人类操作员会用多种方式完成同一任务，用单个高斯拟合两种做法会把它们平均成一个没人采取过的无效动作。扩散策略（diffusion policy）:cite:`Chi.Feng.Du.ea.2023` 借助 :numref:`chap_diffusion` 的生成模型克隆示教，能够同时表达多种模态，已成为机器人学中行为克隆的常规形式。离线方法进而以此类模型为策略并如上文那样将其约束在日志附近 :cite:`Wang.Hunt.Zhou.2023`，之后常衔接下文所述的在线微调。

<!--en:136660bc-->
许多实际应用既手握日志，也能再采集少量新数据。Cal-QL :cite:`Nakamoto.Zhai.Singh.ea.2023` 校准悲观价值使其不低于参考策略（如日志策略）的价值，从而消除过低估值在开启在线微调时引发的回报骤降。RLPD :cite:`Ball.Smith.Kostrikov.ea.2023` 则跳过离线阶段，从一开始就在线运行异轨策略学习器，每批数据一半抽自日志，并配上前述的规范化评论员。

<!--en:9fa65a88-->
## 后训练变体

<!--en:f4229ff7-->
:numref:`sec_rl_sequences` 用 :numref:`sec_baselines` 的组权重、PPO 的裁剪概率比与 :numref:`sec_regularized` 的 KL 惩罚组装了后训练更新，并介绍了 DAPO、Dr. GRPO 与 GSPO。在推理模型规模上训练时 :cite:`Shao.Wang.Zhu.ea.2024,DeepSeekAI.2025`，该更新暴露出单词元任务看不见的问题，这些变体正是针对性的回应。DAPO :cite:`Yu.Zhang.Zhu.ea.2025` 还将损失直接在整批所有词元上取平均（而非先在每条回答内部平均），使长回答按长度比例计权，并对触及长度上限被截断的回答做奖励塑形。Dr. GRPO :cite:`Liu.Chen.Li.ea.2025` 将两类偏差追溯到它去掉的两个除法：除以回答长度会缩小长错误答案的逐词元惩罚，导致训练越写越长；除以组标准差则会把最大权重交给组内几乎全对或全错的提示。GSPO :cite:`Zheng.Liu.Li.ea.2025` 则是为稳定大型混合专家模型而提出，因为这类模型的逐词元概率比噪声尤为剧烈。

<!--en:11549c34-->
过程奖励改变了奖励的来源。:citet:`Lightman.Kosaraju.Burda.ea.2024` 在人类对每个推理步骤的标注上训练奖励模型，其评判解答的准确度胜过仅看最终答案的模型。学到的过程奖励像 :numref:`sec_rl_sequences` 的前缀价值那样为每一步分配独立信用，但同时也带来了 :numref:`sec_regularized` 测过的学习奖励可被投机利用的误差。

<!--en:9d0a786d-->
## 超越本章视野

<!--en:05b55ee2-->
这两章依赖的四条前提在更广场景下可能失效。第一，当多个智能体同时学习时，每个智能体的环境都包含其余智能体，平稳性不复存在；自博弈结合搜索已在双人无限注德州扑克中达到超人水平 :cite:`Brown.Sandholm.2017`。第二，当智能体只能看到局部观测而非完整状态时，:numref:`sec_mdp` 的马尔可夫性质失效，策略需要记忆、循环网络或对状态的信念分布 :cite:`Kaelbling.Littman.Cassandra.1998`。第三，当任务发生变化时，智能体可以学习凭几个回合快速适应新任务（元学习），或学习跨多步执行的子策略及在其中选择的顶层策略（分层强化学习）。第四，当奖励稀疏到随机动作几乎永难触及时，$\epsilon$-贪心与熵奖励探索过慢，智能体必须主动寻找未曾见过的区域。神经网络没有可直接转成 :numref:`sec_exploration` 探索奖励的访问计数，因此深度方法代之以网络能够提供的量：密度模型的伪计数 :cite:`Bellemare.Srinivasan.Ostrovski.ea.2016`、预测下一状态的预测误差 :cite:`Pathak.Agrawal.Efros.ea.2017`，或预测固定随机网络输出的误差 :cite:`Burda.Edwards.Storkey.ea.2019`，均在经验稀薄处叠加为内在奖励；另一种做法是整个回合跟随价值函数集成中随机抽取的一个成员行动，而各成员恰在数据稀薄处分歧最大 :cite:`Osband.Blundell.Pritzel.ea.2016`。Murphy 的综述 :cite:`Murphy.2025` 对这四个方向均有系统梳理。

<!--en:2619697c-->
## 参考书目、基准与代码库

<!--en:a398a79c-->
除了 :numref:`chap_reinforcement_learning` 列出的基础资源（包括 CleanRL 的单文件实现 :cite:`Huang.Dossa.Ye.ea.2022` 以及 PPO 实现细节目录 :cite:`Huang.Dossa.Raffin.ea.2022`）外，以下文献分别对应本章各节：

<!--en:4ec45e61-->
- Sutton 与 Barto 教材的第 11 至 13 章 :cite:`Sutton.Barto.2018` 讨论 :numref:`sec_actorcritic` 的 $\lambda$-回报与资格迹、建立其上的演员–评论员方法，以及 :numref:`sec_dqn` 的致命三元组和去掉其中任一要素后可证的收敛性；第 8 章展开 Dyna 与基于学习模型的规划（:numref:`sec_model_based`）。

<!--en:5ced3d7c-->
- :citet:`Engstrom.Ilyas.Santurkar.ea.2020` 的受控对比研究与 :numref:`sec_ppo` 配套：在代码级选择对齐后 PPO 与 TRPO 表现几乎相同，说明 PPO 实践优势的很大一部分来自其目标函数未提及的实现细节。

<!--en:13768bd2-->
- [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) :cite:`Raffin.Hill.Gleave.ea.2021` 提供了针对各环境调优的 PPO（:numref:`sec_ppo`）、DQN（:numref:`sec_dqn`）与 SAC（:numref:`sec_sac`）超参数。

<!--en:79721658-->
- [rliable](https://github.com/google-research/rliable) :cite:`Agarwal.Schwarzer.Castro.ea.2021` 提供分层自助法置信区间与性能剖面，用于在少量随机种子上可靠比较深度强化学习实验。

<!--en:47df5cc5-->
- :citet:`Levine.Kumar.Tucker.ea.2020` 的综述承接 :numref:`sec_offline`，从表格诊断延伸至深度离线方法。

<!--en:8307001c-->
- [The RLHF Book](https://rlhfbook.com/) :cite:`Lambert.2026` 在完整大语言模型规模上系统展开了 :numref:`sec_regularized` 与 :numref:`sec_rl_sequences` 所拼装的后训练方法。

<!--en:2c81a0f1-->
## 实践项目

<!--en:99499977-->
:numref:`sec_rl_sequences` 拼装了后训练更新并将其应用于单个样本组。本项目围绕它构建完整训练循环，并与本章可精确计算的理论结果核对。

<!--en:01c88719-->
1. **任务设定**。使用验证器任务的四个提示，按 :numref:`sec_rl_sequences` 的方式用两个数字词元作答，使 `04`、`12`、`64` 与 `81` 成为正确答案。策略是两张偏好表：一张按提示给出十位数字偏好，另一张按提示与十位数字给出个位数字偏好；参考策略取均匀分布。

<!--en:254869dd-->
2. **更新规则**。将 `grpo_step` 推广到双词元回答。对每个提示采样 16 条回答为一组，保存其词元对数概率，并在组内标准化奖励。随后在 $\epsilon_{\textrm{clip}} = 0.2$ 的逐词元裁剪替代目标（在组内所有词元上取平均）减去 $\beta$ 倍 :numref:`sec_rl_sequences` 的 $k_3$ 项上，以步长 1 执行 $E$ 轮梯度上升，并记录每轮的裁剪比例。

<!--en:f1987787-->
3. **基本校验**。第一轮中所有比值均等于 1 且裁剪比例为零，因此当 $E = 1$ 时该更新退化为带组标准化权重的 REINFORCE 步。

<!--en:78a18370-->
4. **复用达标线**。在 $\beta = 0$ 与相同步长下，每组遍历四轮应当在每个测试种子上都用约单轮一半的采样回答数达到 0.9 的成功率，同时裁剪比例从第一轮升至第四轮。

<!--en:dd0af492-->
5. **惩罚达标线**。在 :numref:`sec_rl_sequences` 的单词元宽松验证器任务上，采用 :numref:`sec_baselines` 的留一权重与 $\beta = 1/2$ 训练至策略收敛。在 $k_3$ 损失下，对冲回答在 `8*8` 上应保留约一半概率——即反向 KL 另一方向目标的最大化策略（练习 :exref:`ex_rl-sequences-kl-loss`）；而将惩罚折入奖励后，它应压低到 2% 以下——即倾斜最优解。解释为何需要留一权重才能精确得到这两个数字，以及改用组标准化会带来什么变化。

<!--en:829dcf23-->
[讨论](https://d2l.discourse.group/t/36873)
