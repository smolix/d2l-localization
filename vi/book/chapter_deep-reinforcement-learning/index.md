<!--en:ff4a4c24-->
# Học tăng cường sâu

<!--en:b4a2a305-->
Tác nhân cuối cùng của :numref:`chap_reinforcement_learning` đã vung được con lắc đứng thẳng lên sau vài trăm nghìn bước tương tác. Trên trình mô phỏng thì cái giá đó rất rẻ, nhưng một cánh tay robot thật sẽ hao mòn hỏng hóc trước khi học xong, còn một mô hình ngôn ngữ tự học từ câu trả lời của chính nó cũng không thể vứt bỏ mỗi batch câu trả lời chỉ sau một lần cập nhật. Tác nhân ấy đã phải chờ mọi lượt tương tác kết thúc, dùng mỗi batch đúng một lần và không hề giới hạn mức độ dịch chuyển chính sách sau mỗi bước cập nhật. Một mẫu dữ liệu có thể dạy được tối đa bao nhiêu, và điều gì sẽ đổ vỡ khi ta ép nó dạy nhiều hơn?

<!--en:d7be8a07-->
Bốn ý tưởng trả lời câu hỏi đó, và mỗi ý tưởng đều mang theo một dạng sai số riêng. Tác nhân có thể tin vào ước lượng học được cho phần còn lại của lượt tương tác thay vì ngồi chờ lượt kết thúc :cite:`Samuel.1959,Sutton.1988`; đổi lại ước lượng đó bị chệch khi mạng còn non. Tác nhân có thể tái sử dụng dữ liệu của chính sách cũ thông qua đánh trọng số lại hoặc phát lại :cite:`Lin.1992`; đổi lại dữ liệu trở nên lỗi thời và các mục tiêu dịch chuyển liên tục. Tác nhân có thể chặn mỗi bước cập nhật theo mức thay đổi hành vi của chính sách :cite:`Kakade.Langford.2002,Schulman.Wolski.Dhariwal.ea.2017`; nhưng cận này chỉ kìm từng bước đơn lẻ chứ không kiểm soát đích đến cuối cùng của chuỗi bước. Và tác nhân có thể học một mô hình của môi trường rồi lập kế hoạch bên trong đó :cite:`Sutton.1990`, chấp nhận kế thừa sai số của mô hình và gánh chi phí tính toán ở mọi bước điều khiển. Khi kết hợp đồng thời mục tiêu học được, mạng nơ-ron chia sẻ tham số trên toàn không gian trạng thái và dữ liệu từ chính sách khác, các ước lượng giá trị có thể phân kỳ mất kiểm soát – điều không bao giờ xảy ra với bảng giá trị. Các bộ điều khiển robot, chương trình chơi trò chơi và mô hình ngôn ngữ hậu huấn luyện ngày nay đều được xây dựng từ bốn ý tưởng ấy.

<!--en:6a9175ed-->
Chương này phát triển bốn ý tưởng trên qua ba chặng. Chúng ta mở đầu bằng tối ưu hóa chính sách theo chính sách và có điều chuẩn: :numref:`sec_actorcritic` thay việc chờ hết lượt bằng một critic có bootstrap và lợi thế nhiều bước, :numref:`sec_ppo` tái sử dụng mỗi đợt thu thập dữ liệu qua nhiều bước cập nhật có bảo vệ nhờ cắt ngưỡng tỷ số xác suất, còn :numref:`sec_regularized` neo chính sách vào một phân phối tham chiếu khi bản thân hàm phần thưởng được khớp từ dữ liệu so sánh cặp. Tiếp theo, ta chuyển sang phát lại ngoài chính sách và lập kế hoạch: :numref:`sec_dqn` ổn định Q-learning nơ-ron trên các bước chuyển tiếp phát lại bằng bản sao mục tiêu đóng băng và Double DQN, :numref:`sec_sac` ghép đôi hai critic sinh đôi với actor liên tục cực đại hóa entropy để vung con lắc đứng lên chỉ sau vài nghìn bước, còn :numref:`sec_model_based` học quy luật vật lý từ vài trăm bước rồi lập kế hoạch ngay bên trong mô hình. Cuối cùng, ta khảo sát các bối cảnh không được phép khám phá trực tuyến hoặc không có bất định chuyển trạng thái: :numref:`sec_offline` học một cách thận trọng từ nhật ký dữ liệu cố định, và :numref:`sec_rl_sequences` chuyên biệt hóa bộ công cụ của cả chương cho bài toán hậu huấn luyện mô hình ngôn ngữ ở cấp độ token.

<!--en:0a3d8bbd-->
CartPole đảm nhận vai trò bài toán chuẩn cho các phương pháp hành động rời rạc trên trục đo chung là số bước môi trường, Pendulum đảm nhận phần actor-critic mềm và mô hình động lực học được, còn tác vụ bộ kiểm chứng cùng hai thế giới lưới nhỏ cung cấp các phép kiểm tra nghiệm đóng chính xác. Mọi ví dụ đều chạy trên cả PyTorch và JAX chỉ trong vài phút CPU. :numref:`fig_rl_roadmap` và :numref:`tab_rl_map` định vị toàn bộ các phương pháp của cả hai chương, :numref:`sec_deep_rl-further-reading` điểm qua các hướng mở rộng ngoài phạm vi sách, trong khi Phần *Mô hình ngôn ngữ* sẽ trình bày hậu huấn luyện dựa trên thị hiếu ở quy mô lớn.

<!--en:fcb2e89d-->
Học tăng cường sâu: hiệu quả mẫu và xấp xỉ hàm<br>**critic có bootstrap · miền tin cậy · phạt KL · bộ đệm phát lại · mô hình thế giới · nhật ký ngoại tuyến · hậu huấn luyện LLM**

<!--en:2a2457a4-->
::: {.slide title="Vì sao gradient chính sách ngây thơ lãng phí tương tác"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:5b0222ea-->
- **Phải chờ hết lượt tương tác:** Lợi tức Monte Carlo $\hat{G}_t$ trì hoãn việc học cho tới khi lượt tương tác kết thúc hoặc chạm giới hạn thời gian.

<!--en:d2c602f2-->
- **Kinh nghiệm dùng một lần rồi bỏ:** Mỗi batch gồm $1{,}600$ bước chuyển tiếp chỉ phục vụ đúng một bước gradient rồi bị vứt bỏ ngay.

<!--en:4b61e0fb-->
- **Bước cập nhật tham số không rào chắn:** Không có cơ chế nào chặn mức độ dịch chuyển xác suất hành động của một bước cập nhật nhiễu, dẫn tới nguy cơ sụp đổ chính sách không thể phục hồi.

<!--en:08485b7a-->
::: {.slide title="Bốn cơ chế khai thác tối đa thông tin từ mỗi mẫu"}

<!--en:1388122f-->
[Ý tưởng cốt lõi]{.kicker}

<!--en:6c7c55fc-->
- **1. Bootstrap từ critic (§{sec_actorcritic}, §{sec_dqn}–§{num:sec_sac}):** Thay phần đuôi lượt $\hat{G}_{t+1}$, đổi lại chịu độ chệch $e(s')$ khi critic còn non.

<!--en:4b7976f8-->
- **2. Tái sử dụng bước chuyển tiếp cũ (§{sec_ppo}, §{sec_dqn}–§{num:sec_offline}):** Thay các đợt thu thập mới, đổi lại chịu lệch phân phối và mục tiêu di động.

<!--en:309b5e65-->
- **3. Chặn mức dịch chuyển chính sách (§{sec_ppo}–§{num:sec_regularized}, §{sec_rl_sequences}):** Kìm các bước cập nhật bằng cắt ngưỡng tỷ số hoặc dây cương phạt KL neo về $\pi_{\textrm{ref}}$.

<!--en:c929d493-->
- **4. Lập kế hoạch trong mô hình thế giới (§{sec_model_based}):** Dùng trí tưởng tượng lúc chạy thực thi thay cho thử nghiệm thật, đổi lại chịu sai số tích lũy dọc theo quỹ đạo.

<!--en:1c8c8cec-->
::: {.slide title="Bộ ba tử thần: khi mạng giá trị phân kỳ"}

<!--en:c6154d07-->
[Hiểm họa nền tảng]{.kicker}

<!--en:d6fc516a-->
- **1. Bootstrap:** Mục tiêu $y = r + \gamma \hat{V}_w(s')$ dịch chuyển theo chính dự đoán của mạng.

<!--en:bcc0f0d4-->
- **2. Xấp xỉ hàm:** Bộ tham số dùng chung $w$ ghép nối toàn cục mọi trạng thái với nhau.

<!--en:8d228ef2-->
- **3. Dữ liệu ngoài chính sách:** Các bước chuyển tiếp đến từ bộ đệm phát lại hoặc nhật ký cố định thay vì chính sách hiện tại, đẩy $\|\mathbf{w}\|_\infty \to \infty$ ngay cả trên MDP tuyến tính của Baird (§{sec_dqn}).

<!--en:d8bf700d-->
::: {.slide title="Lộ trình phân loại các phương pháp học tăng cường sâu"}

<!--en:abaa9b03-->
[Bản đồ thuật toán]{.kicker}

<!--en:d85c6b8e-->
- **Hai trục tổ chức:** Mọi phương pháp ở hai chương thứ §{num:chap_reinforcement_learning} và §{num:chap_deep_rl} đều được định vị theo *đại lượng học* (chính sách, giá trị hành động hoặc mô hình động lực học) và *nguồn dữ liệu dẫn dắt cập nhật* (theo chính sách, phát lại ngoài chính sách hoặc nhật ký ngoại tuyến cố định).

<!--en:29887adb-->
- **Tiến trình từ trái sang phải:** Ta đi từ thu thập dữ liệu theo chính sách chặt chẽ (§{sec_actorcritic}) sang tái sử dụng batch nhiều epoch có rào chắn (§{sec_ppo}), bộ đệm phát lại ngoài chính sách (§{sec_dqn}–§{num:sec_model_based}) và tập dữ liệu ngoại tuyến thuần túy (§{sec_offline}–§{num:sec_rl_sequences}).

<!--en:ec7026bf-->
::: {.slide title="Bài toán chuẩn xuyên suốt và mức tăng hiệu quả mẫu"}

<!--en:f83b166d-->
[Bộ thí nghiệm chuẩn]{.kicker}

<!--en:09d2058f-->
- **Pendulum-v1 liên tục (mục tiêu $\ge -200$):** Chi phí mẫu giảm từ $\sim 300\text{k}$ bước (REINFORCE) xuống $2.4\text{k}$–$11\text{k}$ (SAC, §{sec_sac}) và chỉ còn $200$–$800$ bước (MPC với mô hình thế giới, §{sec_model_based}).

<!--en:4f979d80-->
- **CartPole-v1 rời rạc (mức trần $500$):** PPO nhiều epoch (§{sec_ppo}) cắt giảm một nửa chi phí mẫu so với cập nhật đơn epoch ($\gtrsim 50\text{k} \to \sim 25\text{k}$ bước), còn DQN (§{sec_dqn}) giải được trong $\sim 40\text{k}$ bước.

<!--en:03895502-->
- **Kiểm toán chính xác dạng bảng và bộ kiểm chứng:** Chẩn đoán hiện tượng khai thác sai lệch phần thưởng (§{sec_regularized}, §{sec_rl_sequences}) và ước lượng quá cao ngoại tuyến (§{sec_offline}) đối chiếu với nghiệm tối ưu dạng đóng.

<!--en:258bf3c6-->
::: {.slide title="Lộ trình chương thứ §{num:chap_deep_rl}: tám câu hỏi cốt lõi"}

<!--en:123f19cf-->
[Hướng dẫn học tập]{.kicker}

<!--en:bf63b610-->
| Mục | Câu hỏi trọng tâm | Cơ chế toán học cốt lõi |

<!--en:c46cf16b-->
| **§{sec_actorcritic} Actor-critic và GAE** | Chính sách có bắt buộc phải chờ hết lượt tương tác? | Sai số TD $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ và phép quét ngược $\sum_l (\gamma\lambda)^l \delta_{t+l}$ |

<!--en:258a6ca9-->
| **§{sec_ppo} Miền tin cậy và PPO** | Một batch có thể dẫn dắt an toàn bao nhiêu lần cập nhật? | Tỷ số quan trọng từng bước $\rho_t(\theta)$ và hàm đại diện cắt ngưỡng $\min(\rho_t \hat{A}_t, \textrm{clip}(\rho_t)\hat{A}_t)$ |

<!--en:d89282f4-->
| **§{sec_regularized} RL điều chuẩn KL** | Chính sách được phép rời xa dữ liệu thị hiếu đến đâu? | Nghiêng mũ theo tham chiếu $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$ và phép cập nhật ngược mềm $V_\beta = \beta \log \sum_a \pi_{\textrm{ref}} e^{Q_\beta/\beta}$ |

<!--en:6d4eaf3b-->
| **§{sec_dqn} Mạng Q sâu** | Mạng nơ-ron có học được giá trị từ mọi bước chuyển tiếp? | Phát lại kinh nghiệm đều, mạng mục tiêu đóng băng $Q_{w^-}$ và tách đôi trong Double DQN |

<!--en:7ea30964-->
| **§{sec_sac} Actor-critic mềm** | Làm sao học điều khiển liên tục chỉ trong $3{,}000$ bước? | Mục tiêu cực đại hóa entropy $-\beta \log \pi$, định thức Jacobi phân phối Gauss nén, cặp critic sinh đôi $\min_j Q_j$ |

<!--en:47c64869-->
| **§{sec_model_based} Mô hình thế giới và MPC** | Mô hình vật lý học được có tự lập kế hoạch vung con lắc? | Hồi quy độ biến thiên trạng thái $\hat{f}_\phi(s,a)$, bắn thử ngẫu nhiên khởi động nóng, chưng cất chính sách |

<!--en:d5eb5c1c-->
| **§{sec_offline} RL ngoại tuyến** | Học được gì khi không được phép thử nghiệm mới? | Khâu nối trên MDP thực nghiệm và lượng phạt bi quan $-\kappa/\sqrt{n(s,a)}$ (CQL / TD3+BC) |

<!--en:71cf2b77-->
| **§{sec_rl_sequences} RL cho dữ liệu chuỗi** | Công cụ nào còn giữ lại khi hành động là các token? | Phân rã công trạng theo token, phần thưởng kiểm chứng được, GRPO kèm mất mát KL dạng $k_3$, và DPO |
