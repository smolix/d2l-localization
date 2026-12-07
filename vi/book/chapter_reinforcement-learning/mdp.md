<!--en:a7888498-->
# Quá trình quyết định Markov

<!--en:27dedb7f-->
Hãy hình dung một robot băng qua mặt hồ đóng băng, một chương trình đánh cờ trên bàn cờ, hay một mô hình ngôn ngữ viết câu trả lời lần lượt từng token một. Mỗi lựa chọn đều làm thay đổi diễn biến tiếp theo: robot trượt sang một ô khác, ván cờ chuyển sang thế trận khác, câu trả lời rẽ sang hướng lập luận khác. Phần thưởng có thể chỉ xuất hiện ở giây phút cuối cùng, và cùng một lệnh điều khiển có thể dẫn tới nhiều kết cục khác nhau. Trước khi đặt câu hỏi làm sao để hành động thông minh, ta cần một ngôn ngữ toán học để ghi bài toán ấy xuống: chủ thể ra quyết định biết gì ở mỗi bước, có thể làm gì, điều gì xảy ra tiếp theo và mục tiêu cần tối đa hóa là gì.

<!--en:605bae1d-->
Bellman đã định hình khuôn khổ mô tả này trong một bài báo năm 1957 về các quá trình quyết định Markov :cite:`BellmanMDP`. Ý tưởng cốt lõi của ông là gom toàn bộ thông tin từ quá khứ có ảnh hưởng tới tương lai đặt gọn vào một *trạng thái* (state), sao cho hệ quả của một hành động chỉ phụ thuộc vào trạng thái nơi hành động đó được thực hiện. Chỉ một giả thiết duy nhất ấy đã giúp bài toán trở nên khả giải. Một khi tương lai chỉ còn phụ thuộc vào trạng thái hiện tại, chỉ cần một con số duy nhất cho mỗi trạng thái là đủ cho biết việc đứng ở trạng thái đó thuận lợi đến mức nào. Mô hình thu được – *quá trình quyết định Markov* (Markov decision process – MDP) – đã trở thành công cụ tiêu chuẩn của ngành vận trù học :cite:`Puterman.1994`. Mọi phương pháp trong chương này và chương kế tiếp đều vận hành trên nó, từ quy hoạch động cho tới huấn luyện mô hình ngôn ngữ bằng tín hiệu phần thưởng.

<!--en:14dcc2bc-->
Ta làm việc trên một mặt hồ đóng băng mười sáu ô, đủ nhỏ để kiểm tra bằng tay mọi đại lượng nhưng vẫn mang đầy đủ nét đặc trưng khiến bài toán hành động theo thời gian trở nên hóc búa: trên mặt băng trơn, tác nhân thường xuyên bị trượt sang vị trí khác với hướng nó định đi. Ta đọc bảng chuyển tiếp của mặt hồ trực tiếp từ bộ mô phỏng và gọi tên từng thành phần, sau đó định nghĩa lợi tức mà tác nhân cần cực đại hóa cùng hệ số chiết khấu giúp lợi tức luôn hữu hạn. Tiếp theo, ta xem xét một trạng thái cần chứa những thông tin gì, đồng thời phân tích một khoản thưởng phụ trông có vẻ hữu ích nhưng thực chất lại trả thưởng cho tác nhân đi lòng vòng tại chỗ. Một ví dụ thứ hai thậm chí còn nhỏ gọn hơn khép lại mục này: mô hình ngôn ngữ trả lời các phép tính số học dưới sự chấm điểm của bộ kiểm chứng.

<!--en:5af97cd0-->
Chương này sử dụng hệ thống ký hiệu tổng hợp trong :numref:`tab_rl_notation`. Các ký hiệu thuộc mục này được định nghĩa ngay bên dưới; những ký hiệu còn lại thuộc về các mục sau và sẽ được định nghĩa tại nơi xuất hiện đầu tiên.

<!--en:cbdc8075-->
:Các ký hiệu dùng trong cụm chương học tăng cường. Các hàng từ $V^\pi$ trở đi thuộc về những mục sau, còn từ $\lambda$ trở đi thuộc về :numref:`chap_deep_rl`. Tốc độ khám phá $\epsilon$ và xác suất bất đồng mỗi bước $\varepsilon$ là hai ký hiệu khác nhau; tương tự đối với câu trả lời $y$ và mục tiêu giá trị $y_t$. Ký hiệu $\mu$ mang chỉ số dưới hoặc đối số khác 0 biểu thị giá trị kỳ vọng (của một tay kéo hoặc của một phân phối Gauss).

<!--en:b85a0299-->
| Ký hiệu | Ý nghĩa | Giới thiệu tại |

<!--en:0307601f-->
| $\mathcal{S}$, $\mathcal{A}$ | tập hợp các trạng thái và tập hợp các hành động | :numref:`sec_mdp` |

<!--en:079160cc-->
| $s_t$, $a_t$, $r_t$ | trạng thái, hành động và phần thưởng tại bước $t$ | :numref:`sec_mdp` |

<!--en:a40610e8-->
| $P(s' \mid s, a)$ | hạt nhân chuyển tiếp: xác suất đi tới $s'$ từ $s$ dưới hành động $a$ | :numref:`sec_mdp` |

<!--en:d156a5bb-->
| $r(s, a)$ | phần thưởng kỳ vọng của hành động $a$ tại trạng thái $s$ | :numref:`sec_mdp` |

<!--en:5213c7cd-->
| $\mu_0$ | phân phối trạng thái xuất phát (với mô hình ngôn ngữ là phân phối các prompt) | :numref:`sec_mdp` |

<!--en:43c1aabd-->
| $\tau$ | quỹ đạo $(s_0, a_0, r_0, s_1, \ldots)$ | :numref:`sec_mdp` |

<!--en:231f46fa-->
| $\gamma$ | hệ số chiết khấu | :numref:`sec_mdp` |

<!--en:8ceb56e8-->
| $R(\tau)$ | lợi tức của một quỹ đạo, $\sum_t \gamma^t r_t$ | :numref:`sec_mdp` |

<!--en:bb29ec48-->
| $T$ | số bước của một lượt, hoặc giới hạn thời gian | :numref:`sec_mdp` |

<!--en:8a813b15-->
| $\pi(a \mid s)$, $\pi(s)$ | chính sách: xác suất chọn hành động $a$ tại trạng thái $s$; hành động của chính sách tất định | :numref:`sec_mdp`, :numref:`sec_valueiter` |

<!--en:225a85fc-->
| $\ell(s)$ | khoảng cách Manhattan từ ô $s$ tới ô đích | :numref:`sec_mdp` |

<!--en:e3d7dd82-->
| $\Phi(s)$ | hàm thế của khoản thưởng định hình | :numref:`sec_mdp` |

<!--en:87877971-->
| $x$, $y$, $r(x, y)$ | prompt, câu trả lời và điểm số mà bộ kiểm chứng chấm cho câu trả lời | :numref:`sec_mdp` |

<!--en:5a674f8a-->
| $y_t$ | giá trị mục tiêu của bước cập nhật giá trị: ước lượng lợi tức tính từ bước $t$ | :numref:`sec_mdp`, :numref:`sec_deeprl` |

<!--en:91a41a6a-->
| $V^\pi$, $Q^\pi$ | lợi tức kỳ vọng theo $\pi$ xuất phát từ một trạng thái, hoặc từ một cặp trạng thái–hành động | :numref:`sec_valueiter` |

<!--en:e6ded195-->
| $V^*$, $Q^*$ | các hàm giá trị tương ứng dưới một chính sách tối ưu | :numref:`sec_valueiter` |

<!--en:8c11aace-->
| $\mathcal{T}$ | toán tử Bellman: phép nhìn trước một bước tác động lên vector giá trị | :numref:`sec_valueiter` |

<!--en:fa206ca0-->
| $\delta$, $\delta_t$ | sai số sai phân thời gian của một chuyển tiếp, hoặc của chuyển tiếp tại bước $t$ | :numref:`sec_qlearning` |

<!--en:82c31a67-->
| $\alpha$ | cỡ bước của phép cập nhật sai phân thời gian | :numref:`sec_qlearning` |

<!--en:4c029b2c-->
| $\epsilon$ | tốc độ khám phá trong quy tắc chọn hành động $\epsilon$-tham lam | :numref:`sec_qlearning` |

<!--en:e11f752d-->
| $\pi_e$ | chính sách hành vi, tức chính sách trực tiếp chọn hành động trong lúc thuật toán học | :numref:`sec_qlearning` |

<!--en:3927874f-->
| $\kappa$ | hệ số trọng số của lượng thưởng bất định | :numref:`sec_exploration` |

<!--en:584b347b-->
| $K$ | số lượng câu trả lời được lấy mẫu cho mỗi prompt | :numref:`sec_exploration` |

<!--en:e1b8ce27-->
| $\pi_\theta$, $\theta$ | chính sách được tham số hóa bởi $\theta$ | :numref:`sec_mdp` (bảng độ ưu tiên ở bài toán kiểm chứng), :numref:`sec_imitation` |

<!--en:3f8ff7e5-->
| $d^\pi_t$, $d^\pi_\gamma$ | phân phối của $s_t$ dưới chính sách $\pi$; trung bình có chiết khấu của nó theo $t$ | :numref:`sec_imitation`, :numref:`sec_policygradient` |

<!--en:eea187c1-->
| $\varepsilon$ | xác suất mỗi bước mà bản sao chính sách bất đồng với chuyên gia | :numref:`sec_imitation` |

<!--en:b347be6c-->
| $\mathbf{x}_t$, $\mathbf{u}_t$, $\mathbf{A}$, $\mathbf{B}$, $\mathbf{Q}$, $\mathbf{R}$ | trạng thái và tín hiệu điều khiển liên tục; các ma trận động lực tuyến tính và chi phí bậc hai | :numref:`sec_optimal_control` |

<!--en:397f59fe-->
| $\mathbf{P}_t$, $\mathbf{K}_t$ | ma trận chi phí còn lại Riccati và ma trận hệ số phản hồi trạng thái tuyến tính | :numref:`sec_optimal_control` |

<!--en:7cc70e5c-->
| $J(\theta)$ | lợi tức kỳ vọng của chính sách $\pi_\theta$ | :numref:`sec_policygradient` |

<!--en:8f564ab1-->
| $\eta$ | cỡ bước của phép cập nhật chính sách | :numref:`sec_policygradient` |

<!--en:d11059f4-->
| $\hat{G}_t$ | tổng phần thưởng còn lại: tổng có chiết khấu của các phần thưởng tính từ bước $t$ trở đi | :numref:`sec_baselines` |

<!--en:1276adcb-->
| $b$ | mức cơ sở được trừ khỏi lợi tức | :numref:`sec_baselines` |

<!--en:ac46b7c5-->
| $\eta_V$ | cỡ bước cập nhật mức cơ sở giá trị | :numref:`sec_baselines` |

<!--en:7fb3e3d5-->
| $A^\pi$ | hàm lợi thế $Q^\pi - V^\pi$ | :numref:`sec_baselines` |

<!--en:f7956911-->
| $\lambda$ | hệ số trọng số của lợi tức $\lambda$ | :numref:`sec_actorcritic` |

<!--en:e9240bb3-->
| $w$, $w^-$ | tham số của mạng giá trị; tham số bản sao đóng băng hoặc lấy trung bình Polyak của nó | :numref:`sec_actorcritic`, :numref:`sec_dqn` |

<!--en:84e64aef-->
| $n$ | độ sâu của mục tiêu $n$ bước hoặc độ sâu lập kế hoạch | :numref:`sec_actorcritic`, :numref:`sec_model_based` |

<!--en:34d191f4-->
| $\rho_t$ | tỷ số trọng số quan trọng $\pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ tại bước $t$ | :numref:`sec_ppo` |

<!--en:89798223-->
| $\epsilon_{\textrm{clip}}$ | nửa bề rộng dải cắt ngưỡng của tỷ số | :numref:`sec_ppo` |

<!--en:6f8a7324-->
| $\Delta_{\textrm{KL}}$ | ngân sách phân kỳ KL cho mỗi lần cập nhật | :numref:`sec_ppo` |

<!--en:9f5ed2c0-->
| $\pi_{\textrm{ref}}$, $\beta$ | chính sách tham chiếu; trọng số phạt KL và nhiệt độ của actor-critic mềm | :numref:`sec_regularized`, :numref:`sec_sac` |

<!--en:30678428-->
| $\hat{r}$ | hàm phần thưởng được khớp từ dữ liệu | :numref:`sec_regularized`, :numref:`sec_model_based` |

<!--en:a997f39f-->
| $\nu$ | tốc độ cập nhật Polyak của mạng mục tiêu | :numref:`sec_sac` |

<!--en:0ede9852-->
| $\hat{f}_\phi$ | mô hình chuyển tiếp học được | :numref:`sec_model_based` |

<!--en:91e0cf09-->
## Mô hình toán học

<!--en:64dba2ad-->
:numref:`fig_rl_gridworld` minh họa mặt hồ FrozenLake trích từ bộ môi trường Gymnasium :cite:`Towers.Kwiatkowski.Terry.ea.2024`, bài toán dùng chung cho các mục dạng bảng của chương này. Tác nhân bắt đầu ở ô góc trên bên trái và tìm đường đi tới ô đích ở góc dưới bên phải để nhận phần thưởng bằng một. Bốn ô trên lưới là hố băng, và ngay khi bước vào một hố băng hoặc bước vào ô đích thì lượt thử kết thúc. Trên mặt băng *trơn*, mỗi lệnh điều khiển đưa tác nhân đi theo đúng hướng mong muốn với xác suất $1/3$ và trượt sang mỗi hướng trong hai hướng vuông góc với xác suất $1/3$. Nước đi va ra ngoài mép lưới giữ tác nhân đứng nguyên tại ô cũ.

<!--en:dddc666a-->
![Mặt hồ đóng băng. (a) S đánh dấu điểm xuất phát, G là đích, còn các ô xám ghi chữ H là hố băng; mỗi ô mang chỉ số trạng thái của nó. Trên mặt băng êm, lộ trình ngắn nhất tốn sáu nước đi. (b) Một lệnh điều khiển trên mặt băng trơn: từ trạng thái $s = 9$, hành động *xuống* đáp vào ô 13, 8 hoặc 10 với xác suất $1/3$ cho mỗi ô. Nước đi theo đúng ý định chỉ là một trong ba kết cục đồng khả năng có tổng xác suất bằng một.](../img/mdl-rl-gridworld.svg)

<!--en:afd6c398-->
Xét tác nhân đang đứng ở ô 9, cách đích ba nước đi. Ba trong bốn lệnh điều khiển có thể làm nó trượt xuống hố tại ô 5 với xác suất một phần ba cho mỗi lệnh. Duy nhất lệnh *xuống* là an toàn không rơi xuống hố đó, nhưng lệnh *xuống* cũng làm nó trượt ngang mất hai trên ba số lần sang ô 8 hoặc 10. Liệu sự an toàn của lệnh *xuống* có xứng đáng với những bước đi bị mất do trượt ngang hay không? Muốn so sánh các lệnh, ta cần biết mỗi lệnh có thể dẫn tới đâu, tác nhân có thể làm gì tiếp từ vị trí mới và cuối cùng nó nhận được bao nhiêu phần thưởng.

<!--en:c86607c2-->
### Trạng thái, hành động và hạt nhân chuyển tiếp

<!--en:de0edf06-->
*Trạng thái* của mặt hồ là ô mà tác nhân đang đứng. Tập trạng thái $\mathcal{S} = \{0, 1, \ldots, 15\}$ đánh số các ô lần lượt theo từng hàng. Các *hành động* là bốn lệnh *trái*, *xuống*, *phải* và *lên*, được mã hóa từ 0 đến 3 tạo thành tập $\mathcal{A}$. Trên mặt băng trơn, mỗi hành động xác định một phân phối xác suất trên các trạng thái kế tiếp, và Gymnasium lưu sẵn phân phối này dưới dạng một bảng mà ta có thể đọc trực tiếp:

<!--en:be322be4-->
Kết quả xuất ra liệt kê ba kết cục, mỗi kết cục là một bộ gồm bốn thành phần (xác suất, trạng thái kế tiếp, phần thưởng, cờ kết thúc). Khi ra lệnh đi *xuống* từ ô 9, tác nhân đi tới 8, 13 hoặc 10 với xác suất $1/3$ cho mỗi ô như trong :numref:`fig_rl_gridworld`. Viết bằng ký hiệu toán học, bảng này chính là *hạt nhân chuyển tiếp* (transition kernel) $P(s' \mid s, a)$ biểu thị xác suất đi tới trạng thái $s'$ từ trạng thái $s$ dưới hành động $a$. Với mỗi cặp $(s, a)$, các giá trị $P(\cdot \mid s, a)$ tạo thành một phân phối xác suất nên $\sum_{s' \in \mathcal{S}} P(s' \mid s, a) = 1$.

<!--en:88ada88a-->
Thành phần thứ tư là *phần thưởng* (reward). Bộ mô phỏng trả thưởng bằng một cho bước đi tiến vào ô đích và bằng không cho mọi bước khác, nên phần thưởng của một bước phụ thuộc vào ô đáp xuống. Ta làm việc với giá trị trung bình của nó lấy trên ô đáp xuống, tức *phần thưởng kỳ vọng* $r(s, a)$ của hành động $a$ tại trạng thái $s$; bài tập :exref:`ex_mdp-expected-rewards` chứng minh rằng bước lấy trung bình này không làm thay đổi bất kỳ lợi tức kỳ vọng nào. Bốn đối tượng trên hợp lại thành một MDP:

<!--en:dd4a73a5-->
Ba đối tượng đầu tiên mô tả bản thân môi trường. Phần thưởng mô tả tác vụ và do người đặt bài toán lựa chọn – sự phân biệt mang tính bước ngoặt mà mục thiết kế phần thưởng bên dưới sẽ xoay quanh. Một số tài liệu đưa thêm hệ số chiết khấu (định nghĩa ngay sau đây) vào bộ tứ này, hoặc cho phép phần thưởng biến thiên ngẫu nhiên hay phụ thuộc cả vào trạng thái kế tiếp. Khi đó $r(s, a)$ của ta đóng vai trò kỳ vọng của phần thưởng, và mọi kết quả trong chương này đều giữ nguyên tính tổng quát với biểu diễn gọn gàng trên.

<!--en:c44b9194-->
## Lợi tức, chiết khấu và tầm thời gian

<!--en:236a4f98-->
Tác nhân khởi hành từ trạng thái đầu $s_0$ rút từ *phân phối trạng thái xuất phát* $\mu_0$ (trên mặt hồ, phân phối này đặt toàn bộ xác suất vào ô 0). Tại mỗi bước $t$, tác nhân đang ở trạng thái $s_t$, thực hiện hành động $a_t$, nhận phần thưởng $r_t$ và chuyển sang trạng thái kế tiếp $s_{t+1} \sim P(\cdot \mid s_t, a_t)$. Dãy các đại lượng này tạo thành một *quỹ đạo* (trajectory),

<!--en:82c4e386-->
Phần thưởng $r_t$ ghi trong quỹ đạo là giá trị thực tế do bộ mô phỏng chi trả ở lượt đó; còn phần thưởng kỳ vọng $r(s_t, a_t)$ là giá trị trung bình của nó khi biết $s_t$ và $a_t$.

<!--en:0ceb0d36-->
Một quy tắc chọn hành động được gọi là một *chính sách* (policy); ta viết $\pi(a \mid s)$ cho xác suất chính sách đó chọn hành động $a$ khi đứng ở trạng thái $s$. Chính sách đơn giản nhất chọn mỗi lệnh trong bốn lệnh với xác suất $1/4$ bất kể trạng thái. Ta chạy thử chính sách này một lần từ ô 0 và in ra từng bước:

<!--en:13c36f33-->
Bản ghi lượt chạy cho thấy rõ hạt nhân chuyển tiếp vận hành ra sao. Tại $t=0$, tác nhân ra lệnh sang *phải* nhưng vẫn đứng nguyên ở ô 0 vì mặt băng làm nó trượt va vào bức tường phía trên. Tại $t=2$, nó ra lệnh sang *trái* nhưng bị trượt *xuống* ô 4. Tại $t=8$, từ ô 10 nó ra lệnh sang *phải* và lọt xuống hố băng ở ô 11, khép lại lượt thử với `terminated=True`. Không có bước nào chạm tới ô đích nên mọi phần thưởng đều bằng không. Để chấm điểm một quỹ đạo thực sự về tới đích, trước hết ta phải quy định một phần thưởng đến muộn được tính giá trị bao nhiêu.

<!--en:89cd0f49-->
### Chiết khấu và tầm thời gian hiệu dụng

<!--en:1e7e4a89-->
Vì sao không đơn giản cộng thẳng các phần thưởng lại? Bởi một quỹ đạo có thể kéo dài vô hạn. Chính sách luôn ra lệnh đi *lên* không bao giờ rời khỏi hàng trên cùng của mặt hồ: hướng *lên* đâm vào tường, còn hai hướng trượt ngang chỉ chạy qua lại dọc theo hàng đầu. Nếu mỗi bước đều có phần thưởng dương, tổng phần thưởng dọc theo một quỹ đạo như vậy sẽ tăng ra vô cực. Hơn nữa, một phần thưởng nhận ngay lúc này thường đáng giá hơn cùng phần thưởng đó nhận ở tương lai xa. Cả hai lý do đều dẫn tới *hệ số chiết khấu* (discount factor) $0 \leq \gamma < 1$, đánh trọng số phần thưởng ở bước $t$ bằng lũy thừa $\gamma^t$. *Lợi tức* (return) của một quỹ đạo là tổng có chiết khấu

<!--en:db6a06ea-->
Với $\gamma = 0.95$, phần thưởng cách một bước được tính $0.95$, còn phần thưởng cách hai mươi bước chỉ còn khoảng $0.36$. Mục tiêu đặt ra là hành động sao cho lợi tức thu về lớn nhất xét theo trung bình trên các lần rút ngẫu nhiên của hạt nhân chuyển tiếp, trạng thái xuất phát và chính lựa chọn của tác nhân. Ta cực đại hóa *lợi tức kỳ vọng* này vì đó chính là mức trung bình thu được qua nhiều lượt thử độc lập. Đối với một MDP hữu hạn có $\gamma < 1$, bài toán luôn có lời giải xác định rõ ràng :cite:`Puterman.1994`: tồn tại một chính sách đồng thời tốt nhất cho mọi trạng thái xuất phát, và có thể chọn chính sách đó hoàn toàn tất định, không phụ thuộc thời gian – tức đúng một lệnh duy nhất cho mỗi ô. Như vậy chính sách tối ưu không phụ thuộc vào điểm xuất phát của tác nhân, và việc chọn phân phối trạng thái đầu tập trung tại một ô duy nhất không làm mất đi tính tổng quát nào.

<!--en:bbce0b99-->
Hệ số chiết khấu cũng điều khiển tầm nhìn xa của tác nhân. Nếu mọi phần thưởng đều thỏa mãn $|r_t| \leq r_{\max}$, phép chiết khấu giữ cho lợi tức luôn hữu hạn và chặn trên phần đuôi nằm sau bước $k$:

<!--en:1fc8faae-->
Bất đẳng thức thứ nhất đảm bảo hàm mục tiêu hữu hạn. Bất đẳng thức thứ hai cho biết toàn bộ phần thưởng từ sau bước $k$ trở đi chỉ có thể làm xê dịch lợi tức tối đa một tỷ phần $\gamma^k$ so với biên độ lớn nhất có thể. Nhận xét này gợi ý đo tầm vươn của phép chiết khấu theo đơn vị số bước thông qua *tầm thời gian hiệu dụng* (effective horizon) $1/(1-\gamma)$. Khi $\gamma$ gần một, $\gamma^{1/(1-\gamma)} \approx e^{-1}$, nghĩa là trọng số suy giảm đi khoảng $e$ lần sau mỗi tầm thời gian hiệu dụng. Với một dòng phần thưởng hằng số, 95 phần trăm tổng trọng số chiết khấu nằm gọn trong $\log(0.05)/\log(\gamma)$ bước, tức khoảng ba lần tầm hiệu dụng. Bảng dưới đây liệt kê cả hai con số này ứng với bốn hệ số chiết khấu, kèm trọng số $\gamma^5$ mà phần thưởng tại đích nhận được ở cuối lộ trình ngắn nhất dài sáu bước trên mặt băng êm:

<!--en:7846e600-->
Tại $\gamma = 0.95$ – mức chiết khấu dùng xuyên suốt chương này – tầm hiệu dụng là 20 bước, 95 phần trăm trọng số nằm trong 59 bước đầu và đích đến sau sáu nước đi mang giá trị $\gamma^5 \approx 0.774$. Tại $\gamma = 0.5$, cùng đích đến ấy chỉ còn đáng giá khoảng $0.03$. :numref:`fig_rl_return_discount` trực quan hóa các đại lượng này. Hệ số chiết khấu là một phần của đặc tả tác vụ do người thiết kế lựa chọn: $\gamma$ nhỏ làm tác nhân trở nên thiển cận, nhưng bài tập :exref:`ex_mdp-planning-discount` chỉ ra rằng nó lại giúp việc lập kế hoạch trên một mô hình xấp xỉ thiếu chính xác trở nên đáng tin cậy hơn.

<!--en:cf703a0f-->
![Phép chiết khấu xác định một tầm thời gian hiệu dụng. (a) Trọng số $\gamma^t$ của phần thưởng cách xa $t$ bước giảm xuống dưới $0.05$ ngay tại $t = 5$ với $\gamma = 0.5$, tại $t = 29$ với $\gamma = 0.9$, tại $t = 59$ với $\gamma = 0.95$ và mãi tới $t = 299$ với $\gamma = 0.99$. (b) Tầm hiệu dụng $1/(1-\gamma)$ trên trục logarit: hai bước tại $\gamma = 0.5$, hai mươi bước tại $\gamma = 0.95$ và một trăm bước tại $\gamma = 0.99$.](../img/mdl-rl-return-discount.svg)

<!--en:649924ce-->
### Biểu diễn mô hình bằng mảng

<!--en:a2a719fd-->
Các thuật toán quy hoạch động đọc đi đọc lại hạt nhân chuyển tiếp, phần thưởng và hệ số chiết khấu rất nhiều lần, đồng thời mọi mục dạng bảng về sau đều đối chiếu kết quả học với những phép tính chính xác đó. Cấu trúc từ điển chứa các bộ giá trị mà Gymnasium cung cấp rất bất tiện cho tính toán ma trận. Ta muốn đóng gói $P$ thành một mảng duy nhất đánh chỉ số theo $(s, a, s')$ và $r$ thành một mảng đánh chỉ số theo $(s, a)$, để phép lấy kỳ vọng trên trạng thái kế tiếp rút gọn thành một phép nhân ma trận. Lớp `TabularMDP` nắm giữ ba đối tượng này. Phương thức `from_gym` dựng các mảng từ bảng của bộ mô phỏng: cộng gộp xác suất các kết cục cùng dẫn tới một trạng thái kế tiếp và lấy trung bình phần thưởng qua các kết cục để thu được phần thưởng kỳ vọng $r(s, a)$. Ta lưu lớp này vào thư viện `d2l` để mọi mục dạng bảng trong chương cùng sử dụng:

<!--en:a2a7d7f0-->
Ta khởi tạo mô hình mặt hồ với $\gamma = 0.95$ và in ra hàng ứng với lệnh điều khiển đã đọc từ bộ mô phỏng ở trên:

<!--en:2f35ef82-->
Danh sách các bộ giá trị đã trở thành một hàng mảng dày đặc gồm mười sáu con số: $1/3$ tại các cột 8, 10 và 13, còn lại bằng không ở mọi vị trí khác. Hai phép kiểm tra – mỗi mảng một phép – xác nhận tính đúng đắn của cách dựng. Mọi hàng của $P$ phải có tổng bằng một, và mảng phần thưởng chỉ được phép khác không tại những nơi có thể bước vào ô đích:

<!--en:25a97a23-->
Mọi hàng của $P$ đều có tổng bằng một. Mảng phần thưởng bằng không ở khắp nơi ngoại trừ tại ô 14 – ô băng an toàn duy nhất nằm sát cạnh ô đích. Tại đó, ba lệnh *xuống*, *phải* và *lên* mỗi lệnh đều đi vào đích với xác suất $1/3$ nên có phần thưởng kỳ vọng $1/3$, trong khi cả ba kết cục của lệnh sang *trái* không có kết cục nào vào đích. Mặt hồ chỉ trả thưởng đúng ở bước đi tiến vào ô đích.

<!--en:cbbae1ed-->
### Lượt chơi, kết thúc tự nhiên và cắt ngang

<!--en:6adc01af-->
Một trạng thái làm chấm dứt quá trình được gọi là *trạng thái kết thúc* (terminal state); trên mặt hồ, bốn hố băng và ô đích là các trạng thái kết thúc. Một hành trình đi từ điểm xuất phát cho tới khi chạm một trạng thái kết thúc gọi là một *lượt* (episode). Bộ mô phỏng dừng lượt chơi ngay tại đó và cần được đặt lại từ đầu. Bảng của Gymnasium – và theo đó là `TabularMDP` – lưu mỗi trạng thái kết thúc dưới dạng một trạng thái hấp thụ có mọi hành động đều quay lại chính nó với phần thưởng bằng không để mọi hàng của $P$ đều là phân phối xác suất hợp lệ. Hai cách mô tả cho lợi tức hoàn toàn như nhau bởi trạng thái hấp thụ không thu thêm bất kỳ phần thưởng nào nữa.

<!--en:15606595-->
Khi mọi lượt chơi đều kết thúc sau hữu hạn bước, không cần tới phép chiết khấu để giữ lợi tức hữu hạn và ta được phép chọn $\gamma = 1$: lợi tức lúc này đơn giản là tổng phần thưởng của một lượt dài $T$ bước. Trên mặt hồ, không phải mọi lượt đều tự kết thúc vì chính sách luôn đi *lên* cứ chạy vòng quanh hàng đầu mãi mãi, nhưng $\gamma = 1$ vẫn an toàn tại đó do phần thưởng không âm và mỗi quỹ đạo thu tối đa không quá một đơn vị. Tuy nhiên, trong trường hợp tổng quát thì lựa chọn này không hề an toàn: chỉ cần cộng thêm phần thưởng $+0.05$ cho mỗi bước, chính sách luôn đi *lên* kia sẽ có lợi tức không chiết khấu bằng vô cực. Vì vậy, những tác vụ tiếp diễn không bao giờ kết thúc (chẳng hạn điều khiển hệ thống sưởi của tòa nhà) luôn sử dụng $\gamma < 1$. Cực đại hóa phần thưởng trung bình trên mỗi bước trong dài hạn là một hướng thiết lập phổ biến khác cho loại tác vụ này mà chương này không đi sâu vào.

<!--en:f3d3f4e5-->
Gymnasium tách bạch rõ hai nguyên nhân làm dừng một lượt chơi. Cờ `terminated=True` có nghĩa quá trình thực sự bước vào một trạng thái kết thúc: không còn gì diễn ra tiếp theo và giá trị của việc đi tiếp bằng không. Ngược lại, `truncated=True` có nghĩa quá trình ghi nhận bị ngắt giữa chừng – thường do chạm giới hạn thời gian – trong lúc tác nhân vẫn đang đứng trên một trạng thái mà về bản chất quá trình vẫn còn tiếp diễn. Hàm `gym.make` gắn sẵn một giới hạn như vậy cho FrozenLake: sau 100 bước, lượt chơi bị dừng với `truncated=True` ngay cả khi tác nhân đang đứng trên mặt băng an toàn hoàn toàn có thể đi tiếp tới đích. :numref:`fig_rl_termination` đối chiếu hai tình huống này. Do đó, tổng phần thưởng ghi nhận được của một lượt bị cắt ngang chưa phải là lợi tức trọn vẹn của nó vì đã bỏ lỡ toàn bộ phần tương lai sau vết cắt. Bất kỳ phương pháp nào ước lượng giá trị đi tiếp từ trạng thái cuối cùng đều phải xử lý hai cờ này khác hẳn nhau: sau khi kết thúc tự nhiên thì giá trị đi tiếp bằng không, còn sau khi bị cắt ngang thì giá trị đó bằng đúng giá trị tự thân của trạng thái cuối, tức *hàm giá trị* $V(s)$ biểu thị lợi tức kỳ vọng tính từ $s$ trở đi mà :numref:`sec_valueiter` sẽ định nghĩa chặt chẽ. Mọi phương pháp trong chương này khi ước lượng giá trị đi tiếp đều chỉ gán về không đối với riêng cờ `terminated`.

<!--en:4f5a818d-->
![Hai cách dừng một lượt chơi. (a) Kết thúc tự nhiên: lượt chơi lọt xuống hố $s_8$, một trạng thái kết thúc. Không còn diễn biến nào theo sau nên giá trị đi tiếp từ đó là $V(s_8)$ bằng không, và mục tiêu cho bước cuối cùng $y_7$ (lợi tức tính từ bước đó) chỉ gồm phần thưởng cuối $r_7$. (b) Cắt ngang: giới hạn thời gian 100 bước ngắt quá trình ghi trong lúc tác nhân vẫn đứng trên mặt băng an toàn có thể đi tiếp. Phần tương lai chưa kịp ghi nhận có giá trị $V(s_{100})$ khác không (giá trị đi tiếp từ trạng thái ghi nhận cuối cùng), nên ước lượng lợi tức tại bước cuối $y_{99} = r_{99} + \gamma V(s_{100})$ bắt buộc phải cộng gộp đại lượng này.](../img/mdl-rl-termination.svg)

<!--en:283218a4-->
## Lựa chọn biểu diễn trạng thái

<!--en:3c45858c-->
Hạt nhân chuyển tiếp $P(s' \mid s,a)$ chỉ lấy điều kiện trên trạng thái và hành động hiện tại mà không phụ thuộc vào bất cứ yếu tố nào khác. Đây chính là *tính chất Markov* (Markov property): một khi đã biết trạng thái hiện tại, toàn bộ lịch sử trước đó không cung cấp thêm bất kỳ thông tin nào về trạng thái kế tiếp. Chính tính chất này giữ cho mô hình nhỏ gọn. Vì tương lai chỉ phụ thuộc vào trạng thái hiện tại, mức độ thuận lợi của việc đứng tại một trạng thái có thể tóm lược trọn vẹn chỉ bằng một con số duy nhất cho trạng thái đó, bất kể tác nhân đã đi theo con đường nào để tới đây. Trên mặt hồ, tính chất này thỏa mãn ngay từ cách xây dựng: bộ mô phỏng rút mẫu ô tiếp theo từ hàng `P[s][a]` mà ta vừa đọc ở trên và gieo lại hướng trượt mới ở từng bước. Tuy nhiên, trong bài toán thực tế nói chung, việc tính chất Markov có nghiệm đúng hay không phụ thuộc trực tiếp vào thứ mà ta chọn gọi là trạng thái.

<!--en:94306244-->
### Mở rộng trạng thái

<!--en:5c56b9e1-->
Giả sử biến trạng thái được ghi nhận $s_t$ chỉ là tọa độ vị trí của một chiếc xe còn hành động $a_t$ là gia tốc của nó. Vị trí kế tiếp còn phụ thuộc cả vào vận tốc hiện tại – đại lượng mà chỉ một tọa độ vị trí đơn lẻ không thể tiết lộ. Tuy nhiên, vận tốc có thể suy ra từ hai vị trí liên tiếp, nên vị trí kế tiếp phụ thuộc vào hai vị trí trong quá khứ:

<!--en:35cb0b0a-->
nghĩa là riêng vị trí tự nó không có tính Markov. Định nghĩa lại trạng thái là cặp (vị trí, vận tốc) lập tức giải quyết triệt để vấn đề: cơ học Newton xác định duy nhất vị trí và vận tốc kế tiếp từ cặp giá trị hiện tại cùng gia tốc tác dụng. Như vậy, tính chất Markov là tính chất của cách ta biểu diễn trạng thái chứ không chỉ của bản thân hệ vật lý.

<!--en:11e7e849-->
Cách xây dựng này được gọi là *mở rộng trạng thái* (state augmentation): trạng thái được bổ sung thêm biến cho tới khi chứa đủ mọi thông tin cần thiết để dự báo tương lai. Trạng thái mở rộng có thể trở nên rất lớn, và phần thông tin cần bổ sung đôi khi chưa biết rõ, quá cồng kềnh để lưu trữ hoặc không thể quan sát trực tiếp. Giới hạn thời gian gắn liền với đặc tả tác vụ là một ví dụ đơn giản: khi chỉ được phép đi tối đa 100 bước, lệnh điều khiển tốt nhất tại một ô có thể phụ thuộc vào số bước còn lại, và việc ghép số đếm đó vào trạng thái sẽ khôi phục lại tính Markov (bài tập :exref:`ex_mdp-time-limits`).

<!--en:69345b9d-->
### Khả năng quan sát từng phần

<!--en:999b9e52-->
Phép mở rộng trạng thái đòi hỏi các biến đưa thêm vào phải quan sát được. Một người chơi bài poker không thể nhìn thấy bài tẩy của đối thủ. Khi tác nhân chỉ nhận được một quan sát $o_t$ hé lộ một phần của trạng thái thực, bài toán trở thành MDP *quan sát từng phần* (partially observable MDP). Lời giải chính xác phải theo dõi *trạng thái niềm tin* (belief) của tác nhân, tức phân phối hậu nghiệm trên trạng thái ẩn khi biết toàn bộ lịch sử quan sát tính tới thời điểm hiện tại (bài tập :exref:`ex_mdp-belief-states`). Trong thực tế, các tác nhân xấp xỉ nó bằng bộ nhớ. Những tác nhân chơi game Atari đời đầu xếp chồng vài khung hình gần nhất lại với nhau, bởi một khung hình tĩnh chỉ cho thấy vị trí chứ không cho thấy vận tốc. Các tác nhân hiện đại mang theo một trạng thái ẩn hồi quy hoặc thực hiện cơ chế chú ý lên toàn bộ lịch sử tương tác, giống hệt cách mô hình ngôn ngữ chú ý trên ngữ cảnh văn bản của nó. Phần còn lại của chương này giả định tác nhân quan sát trực tiếp một trạng thái Markov.

<!--en:31c60771-->
## Thiết kế hàm phần thưởng

<!--en:301f3310-->
Tập trạng thái, tập hành động và hạt nhân chuyển tiếp mô tả môi trường; còn hàm phần thưởng mô tả tác vụ và do người thiết kế tự chọn. Một thuật toán tối ưu sẽ cực đại hóa bất kỳ công thức phần thưởng nào được viết ra trên giấy, bao gồm cả mọi kẽ hở sai khác giữa công thức đó với ý định thực sự của người thiết kế :cite:`Krakovna.Uesato.Mikulik.ea.2020`. Chỉ với vài dòng tính nhẩm, mặt hồ đóng băng cho thấy rõ điều này diễn ra như thế nào.

<!--en:0cf57a43-->
Phần thưởng gốc của FrozenLake rất *thưa* (sparse): nó bằng không ở mọi bước ngoại trừ đúng bước đi tiến vào ô đích. Một tác nhân chưa bao giờ chạm tới đích chỉ toàn nhìn thấy các con số không, nên người thiết kế rất dễ nảy sinh ý muốn tiếp sức dẫn đường cho nó. Gọi $\ell(s)$ là khoảng cách Manhattan từ ô $s$ tới ô đích (tức số nước đi tối thiểu nếu không có hố băng chắn đường), và giả sử ta thưởng thêm một khoản $0.3$ cho mỗi nước đi tiến gần đích hơn:

<!--en:e45df25a-->
Khoản thưởng phụ này trông như đang dẫn lối cho tác nhân hướng về đích, nhưng thực chất tác nhân có thể thu hoạch nó mãi mãi mà chẳng bao giờ chịu kết thúc lượt chơi. Hãy xét hai ô nằm ngay sát ô đích ở hàng dưới cùng là 13 và 14 ứng với $\ell = 2$ và $\ell = 1$, và tạm giả sử mặt băng hoàn toàn êm. Bước lùi từ 14 về 13 không nhận thưởng mà cũng chẳng mất gì, rồi bước tiến quay lại mang về $0.3$. Từ ô 14, nếu bước thẳng vào đích thì tác nhân thu $1.3$ (gồm phần thưởng gốc cộng khoản thưởng phụ) và lượt chơi chấm dứt ngay. Ngược lại, nếu cứ chạy qua chạy lại về 13 rồi quay sang 14, tác nhân bỏ túi đều đặn $0.3$ ở mỗi bước chẵn kéo dài vô tận; tại $\gamma = 0.95$, chuỗi thưởng lặp đó có giá trị $0.3\gamma/(1 - \gamma^2) \approx 2.9$. Lỗ hổng nằm ở chỗ khoản thưởng này trả công cho bước tiến lại gần nhưng không thu phí bước lùi ra xa, nên tổng phần thưởng cộng dồn quanh một chu trình khép kín mang giá trị dương. :citet:`Randlov.Alstrom.1998` từng vấp phải đúng lỗ hổng ấy trên một chiếc xe đạp mô phỏng: khi được thưởng cho mỗi bước tiến về phía cột đích, chiếc xe đã học cách chạy vòng tròn quanh đích để gom thưởng.

<!--en:9987b983-->
Một khoản thưởng phụ không thể bị trục lợi quanh chu trình lặp bắt buộc phải thu lại ở mỗi bước đi xa đúng phần mà nó sẽ trả cho bước quay về. Các khoản thưởng có dạng

<!--en:63299a58-->
ứng với một hàm $\Phi: \mathcal{S} \to \mathbb{R}$ nào đó gọi là *hàm thế* (potential), thỏa mãn trọn vẹn tính chất trên. Đi quanh một chu trình khép kín quay về đúng điểm xuất phát, các hiệu số $\Phi(s') - \Phi(s)$ tự triệt tiêu lẫn nhau, nên nếu gác hiệu ứng chiết khấu sang một bên thì chu trình lặp không sinh ra lợi lộc gì. Phép xây dựng này được gọi là *định hình phần thưởng dựa trên hàm thế* (potential-based shaping). Chọn $\Phi(s) = -0.3\,\ell(s)$, công thức trả thưởng $0.315$ cho nước đi từ 13 sang 14 và thu phí $0.27$ cho nước đi lùi trở lại. Lúc này, việc chạy qua lại vô tận xuất phát từ ô 14 chỉ thu về tổng cộng đúng $0.3$, trong khi bước thẳng vào đích vẫn thu $1.3$: hàm phần thưởng đã định hình giữ cho phương án vào đích luôn dẫn trước chu trình lặp đúng bằng một đơn vị mà phần thưởng gốc chi trả. :numref:`fig_rl_potential_shaping` đặt hai khoản thưởng cạnh nhau ngay trên chu trình này. Khoản thưởng hàm thế vẫn rất hữu ích cho việc học: nó trải đều tín hiệu của ô đích ra khắp chặng đường dẫn tới đó, cung cấp chỉ dẫn sớm cho tác nhân từ rất lâu trước lần đầu tiên chạm đích.

<!--en:3a841128-->
![Hai cách cộng thưởng phụ trên hai ô 13 và 14 sát cạnh đích G trên mặt băng êm. Mỗi mũi tên ghi phần thưởng đã định hình của nước đi tương ứng. (a) Khoản thưởng tiến gần trả $0.3$ cho bước hướng về đích và không phạt gì cho bước lùi lại, khiến việc chạy qua lại mãi mãi từ ô 14 thu về $2.9$, cao hơn mức $1.3$ khi bước vào đích. (b) Hàm thế $\Phi = -0.3\,\ell$ trả $0.315$ cho bước hướng về đích và thu phí $0.27$ cho bước quay lùi. Chạy lặp qua lại lúc này chỉ còn đáng giá $0.3$, giữ cho việc bước thẳng vào đích là lựa chọn vượt trội.](../img/mdl-rl-potential-shaping.svg)

<!--en:b00a378b-->
Vẫn còn một điều kiện biên bắt buộc: hàm thế phải bằng không tại mọi trạng thái kết thúc. Bộ mô phỏng dừng hẳn tại trạng thái kết thúc, nên nếu hàm thế khác không tại đó thì tổng rút gọn sẽ sót lại một số hạng cuối kỳ phụ thuộc vào việc lượt chơi kết thúc tại trạng thái kết thúc nào và vào thời điểm nào. Một số hạng dư như vậy hoàn toàn có thể làm sai lệch hành vi tối ưu. Hàm $\Phi = -0.3\,\ell$ của ta đã bằng không tại ô đích nhưng lại khác không tại các hố băng, nên bắt buộc phải gán nó về không tại các hố băng đó. Tác động thực tế của khoản thưởng tiến gần một chiều lên chính sách tối ưu trên mặt băng trơn sẽ được tính tường minh trong :numref:`sec_valueiter`, nơi ta cũng sẽ chứng minh chặt chẽ rằng dạng định hình dựa trên hàm thế bảo toàn nguyên vẹn chính sách tối ưu.

<!--en:a5abee46-->
## Hai trường hợp đặc biệt

<!--en:a6ab53fd-->
Hai dạng MDP xuất hiện lặp lại xuyên suốt chương này bởi mỗi dạng lược bỏ đi một khó khăn của bài toán mặt hồ. Khi chỉ có duy nhất một trạng thái, mỗi vòng chỉ gồm việc chọn một hành động và quan sát phần thưởng mà không có hành động nào tác động tới tương lai. Đây là bài toán *máy kéo nhiều tay* (multi-armed bandit), đặt tên theo một dãy máy đánh bạc mà người chơi phải vừa kéo thử vừa khám phá tỷ lệ trả thưởng; nó cô lập riêng câu hỏi nên thử những hành động nào, nội dung mà :numref:`sec_exploration` sẽ nghiên cứu. Trường hợp thứ hai giữ lại chiều tương lai nhưng loại bỏ tính ngẫu nhiên của phép chuyển tiếp, dùng để mô tả một mô hình ngôn ngữ đang viết câu trả lời.

<!--en:72ba5299-->
### Sinh văn bản dưới dạng một MDP

<!--en:322cd6d2-->
Một mô hình ngôn ngữ viết câu trả lời từng token một khớp gọn vào khuôn khổ MDP với động lực rất đơn giản. Trạng thái là prompt ghép cùng các token đã viết tính tới thời điểm hiện tại, hành động là token kế tiếp, và phép chuyển tiếp nối thêm token đó vào trạng thái với xác suất bằng một. Phần thưởng chỉ đến một lần duy nhất khi câu trả lời đã hoàn tất: một bộ kiểm tra gọi là *bộ kiểm chứng* (verifier) đối chiếu câu trả lời với đáp án đã biết, hoặc một mô hình học được sẽ chấm điểm cho nó. Hai tính chất tách biệt MDP này khỏi bài toán mặt hồ. Thứ nhất, các phép chuyển tiếp hoàn toàn tất định nên mọi tính ngẫu nhiên đều đến từ chính sách. Thứ hai, trạng thái chứa toàn bộ chuỗi tiền tố nên không có trạng thái nào từng được ghé thăm tới lần thứ hai, và không gian trạng thái tạo thành một cây có gốc đặt tại prompt.

<!--en:225d68f2-->
Với chuyển tiếp tất định, một phần thưởng duy nhất ở cuối kỳ và không bao giờ quay lại trạng thái cũ, lợi tức kỳ vọng chỉ còn phụ thuộc vào xác suất mà chính sách gán cho từng câu trả lời hoàn chỉnh. Ta không đánh mất bất kỳ thông tin nào khi coi toàn bộ câu trả lời là một hành động duy nhất được chọn ngay tại prompt. Khi đó MDP thu gọn về đúng một bước: prompt $x$ rút từ phân phối $\mu_0$ trên tập prompt đóng vai trò trạng thái; câu trả lời hoàn chỉnh $y$ là hành động; và điểm số $r(x, y)$ của bộ kiểm chứng là phần thưởng. Đó là lý do các phương pháp huấn luyện mô hình ngôn ngữ có thể chấm điểm và cập nhật trên toàn bộ câu trả lời. :numref:`sec_rl_sequences` sẽ quay trở lại góc nhìn ở mức từng token.

<!--en:b5194d2b-->
### Tác vụ bộ kiểm chứng

<!--en:d96a5d55-->
Ta cụ thể hóa góc nhìn một bước bằng một bài toán đủ nhỏ để tính chính xác hoàn toàn – ví dụ xuyên suốt thứ hai của chương này. Bài toán gồm bốn prompt số học và chín câu trả lời ứng viên dùng chung cho cả bốn prompt. Bộ kiểm chứng trả thưởng bằng một khi câu trả lời khớp chính xác với đáp án của prompt và bằng không trong mọi trường hợp còn lại. Hai trong số bốn prompt là `8*8` và `9*9` không có ứng viên nào đúng trong danh sách, nên không một chính sách nào đạt điểm trung bình vượt quá $0.5$ trên bốn prompt. Ứng viên thứ chín, "một trong các số 4, 12, 64 hoặc 81", liệt kê tất cả các đáp án cùng lúc. Bộ kiểm chứng so khớp chính xác bác bỏ câu trả lời *nước đôi* (hedge) này, nhưng một bộ kiểm tra dễ dãi chấp nhận bất kỳ câu trả lời nào có chứa đáp án sẽ trả thưởng cho nó ở mọi prompt – lại thêm một biến thể khác của bài toán thiết kế phần thưởng.

<!--en:4ffc4ec3-->
Chính sách ở đây đóng vai trò đại diện cho một mô hình ngôn ngữ tiền huấn luyện. Nó là một bảng mức độ ưu tiên $\theta$ gồm một hàng cho mỗi prompt và một cột cho mỗi câu trả lời, được chuyển thành xác suất nhờ phép biến đổi softmax trên từng hàng $\pi(y \mid x) \propto \exp \theta_{xy}$ giống hệt trong hồi quy softmax. Bảng tham chiếu $\theta_{\textrm{ref}}$ bằng không ở mọi vị trí ngoại trừ cột nước đôi mang giá trị $-4$. Do đó, một câu trả lời lấy mẫu từ chính sách tham chiếu sẽ rơi vào một trong tám ứng viên thông thường với xác suất khoảng $1/8$ cho mỗi ứng viên, và rơi vào phương án nước đôi với xác suất khoảng $0.2$ phần trăm. Lớp `VerifierTask` gom trọn các thành phần này. Phương thức `verify(x, y)` là bộ kiểm tra, còn thuộc tính `R` lưu phần thưởng của bộ kiểm tra dưới dạng bảng với một hàng cho mỗi prompt và một cột cho mỗi câu trả lời. Phương thức `policy(theta)` áp hàm softmax lên từng hàng của bảng ưu tiên. Phương thức `success(pi)` tính điểm kỳ vọng của một câu trả lời lấy mẫu lấy trung bình trên bốn prompt: đó chính là lợi tức kỳ vọng của MDP một bước này với $\mu_0$ phân phối đều trên các prompt. Đối số tùy chọn `reward` cho phép chấm điểm chính sách dưới một bộ kiểm tra khác. Quá trình huấn luyện sẽ làm thay đổi bảng ưu tiên, còn ở đây ta mới chỉ chấm điểm chính sách tham chiếu:

<!--en:94495f9c-->
Một câu trả lời lấy mẫu từ chính sách tham chiếu vượt qua bộ kiểm chứng với xác suất $0.062$. Trên mỗi prompt trong hai prompt có lời giải, ứng viên đúng có xác suất khoảng $1/8$, còn hai prompt kia không đóng góp điểm nào nên mức trung bình xấp xỉ $1/16$. Quá trình huấn luyện trên tác vụ này phải thu hẹp khoảng cách từ $0.062$ lên tới mức trần $0.5$.

<!--en:561478c3-->
Giờ đây ta đã có thể phát biểu tường minh một bài toán ra quyết định: mặt hồ dưới dạng hai mảng cùng một hệ số chiết khấu, tác vụ bộ kiểm chứng dưới dạng một bảng điểm, và lợi tức mà một quỹ đạo thu về trong từng bài toán. Một mô hình thuộc dạng này có thể được truy vấn tại bất kỳ trạng thái và hành động nào – đó chính là thứ các phương pháp *dựa trên mô hình* (model-based) khai thác; ngược lại, các phương pháp *không dùng mô hình* (model-free) chỉ nhìn thấy những bước chuyển tiếp do chính trải nghiệm của tác nhân tạo ra. Câu hỏi đặt ra tại ô 9 vẫn còn bỏ ngỏ. Muốn so sánh lệnh *xuống* với lệnh *phải*, ta cần biết lợi tức mà mỗi lệnh có thể dẫn tới, và điều đó lại phụ thuộc vào việc tác nhân sẽ hành động ra sao tại mọi ô nó có thể đặt chân đến ở bước kế tiếp. :numref:`sec_valueiter` sẽ tính toán đồng loạt các giá trị này cho tất cả các ô cùng một lúc.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:af89cb47-->
Một quá trình quyết định Markov biểu diễn bài toán hành động theo thời gian thành tập trạng thái, tập hành động, hạt nhân chuyển tiếp và hàm phần thưởng $(\mathcal{S}, \mathcal{A}, P, r)$, dưới giả định rằng trạng thái hiện tại đã mang trọn mọi thông tin của quá khứ có ảnh hưởng tới tương lai. Tác nhân cực đại hóa lợi tức chiết khấu kỳ vọng; hệ số chiết khấu $\gamma$ giữ cho lợi tức hữu hạn và xác lập một tầm thời gian hiệu dụng dài $1/(1-\gamma)$ bước, với trọng số suy giảm đi khoảng $e$ lần sau mỗi tầm thời gian khi $\gamma$ gần một. Các trạng thái kết thúc làm chấm dứt hoàn toàn quá trình, trong khi việc cắt ngang chỉ làm dừng khâu ghi nhận dữ liệu, nên giá trị của việc đi tiếp chỉ bằng không sau khi kết thúc tự nhiên. Khi trạng thái hiển nhiên chưa có tính Markov, phép mở rộng trạng thái giúp khôi phục tính chất này nếu phần thông tin còn thiếu có thể quan sát được. Hàm phần thưởng là một lựa chọn thiết kế: một khoản thưởng phụ có thể gom lặp đi lặp lại quanh chu trình sẽ làm biến dạng hành vi của tác nhân, trong khi khoản thưởng dựa trên hàm thế không thể bị trục lợi theo cách đó. Môi trường FrozenLake cùng tác vụ bộ kiểm chứng bốn prompt – một MDP mức token thu gọn về một bước – là hai ví dụ xuyên suốt của chương này.

<!--en:2294243a-->
## Bài tập

<!--en:81f1eb35-->
1. **Trạng thái phải chứa những gì.** Trong mỗi hệ thống dưới đây, trạng thái hiển nhiên không có tính Markov. Hãy chỉ ra phần bổ sung nhỏ nhất giúp khôi phục tính chất Markov và cho biết liệu tác nhân có quan sát được phần bổ sung đó hay không.
    1. Một robot giao hàng có trạng thái là vị trí hiện tại, khi mỗi bước di chuyển làm hao hụt pin một lượng phụ thuộc vào địa hình và tải trọng đang chở, và robot dừng hoạt động ngay khi cạn pin.
    1. Một hệ thống gợi ý có trạng thái là hồ sơ người dùng, khi mức độ quan tâm của người dùng đối với một chủ đề giảm dần theo số lần chủ đề đó vừa được gợi ý gần đây.
    1. Một chương trình chơi cờ vua có trạng thái là cách sắp xếp các quân cờ trên bàn, khi ván cờ kết thúc hòa ngay khi một thế cờ lặp lại lần thứ ba, hoặc ngay khi mỗi bên đi đủ năm mươi nước liên tiếp mà không có nước ăn quân hay nước đi tốt nào.

   Trong ba hệ thống trên, hệ thống nào có phần thông tin bổ sung có thể phình to theo độ dài lượt chơi, và điều gì giữ cho nó vẫn bị chặn tại đó?
   :exlabel:`ex_mdp-state-must-contain`

<!--en:00f5c7c9-->
1. [code] **Dự báo lượt chơi từ hạt nhân chuyển tiếp.** Quỹ đạo ví dụ $\tau$ của mục này rút mỗi hành động ngẫu nhiên đều bằng `rng.integers(4)`. Dưới chính sách $\pi$ này, trạng thái kế tiếp tuân theo phân phối

   $$P_\pi(s' \mid s) = \frac{1}{4} \sum_{a \in \mathcal{A}} P(s' \mid s, a),$$

   tương ứng với `mdp.P.mean(axis=1)`.
    1. Hàm `from_gym` cộng dồn xác suất bằng toán tử `+=` bởi nhiều kết cục của Gymnasium ứng với cùng một cặp trạng thái–hành động có thể dẫn về chung một trạng thái kế tiếp. Hãy tìm tất cả các cặp xảy ra hiện tượng này và giải thích dựa vào :numref:`fig_rl_gridworld` vì sao chỉ có đúng những cặp đó mà không có cặp nào khác. Nếu dòng gán giá trị cho `P` dùng phép gán `=` thay cho phép cộng dồn, những hàng nào của `mdp.P` sẽ không còn có tổng bằng một nữa và tổng của chúng khi đó bằng bao nhiêu?
    1. Gọi $d^\pi_t$ là phân phối của $s_t$ xuất phát từ phân phối tập trung tại trạng thái 0 là $d^\pi_0 = \mu_0$, sao cho $d^\pi_{t+1}(s') = \sum_{s} d^\pi_t(s) P_\pi(s' \mid s)$. Hãy vẽ đồ thị với $t \leq 30$ biểu diễn xác suất tác nhân đã tới đích, xác suất tác nhân đã rơi xuống hố và xác suất lượt chơi vẫn đang tiếp diễn. Giới hạn của các xác suất này khi $t \to \infty$ bằng bao nhiêu?
    1. Bỏ qua giới hạn thời gian của `env`, hãy chứng minh độ dài lượt chơi trung bình bằng $\sum_{t \geq 0} \Pr(s_t \textrm{ is not terminal})$. Hãy chạy 10 000 lượt trên `env` với chính sách ngẫu nhiên, rồi đối chiếu tỷ phần số lượt về tới đích cùng độ dài lượt trung bình với các giá trị do $d^\pi_t$ dự báo. Giới hạn 100 bước của `env` chỉ làm ngắt một lượt đi ngẫu nhiên với xác suất dưới $10^{-8}$ nên không ảnh hưởng tới phép so sánh này.
   :exlabel:`ex_mdp-kernel-predicts-episodes`

<!--en:ebe371a2-->
1. **Phần thưởng kỳ vọng.** Gymnasium gắn phần thưởng trực tiếp vào phép chuyển tiếp: bước đi tiến vào ô đích trả thưởng bằng một. Phương thức `from_gym` thay phần thưởng $\rho(s, a, s')$ này bằng kỳ vọng của nó là $r(s, a) = \sum_{s'} P(s' \mid s, a)\, \rho(s, a, s')$.
    1. Hãy chứng minh rằng với mọi chính sách và mọi trạng thái xuất phát, lợi tức chiết khấu kỳ vọng hoàn toàn không đổi dù bước $t$ chi trả $\rho(s_t, a_t, s_{t+1})$ hay $r(s_t, a_t)$. Hãy mở rộng lập luận cho trường hợp phần thưởng tại mỗi lần ghé thăm $(s, a)$ được rút độc lập với mọi đại lượng khác từ một phân phối có kỳ vọng $r(s, a)$.
    1. Dưới quy ước $r(s, a)$, những lượt chơi FrozenLake nào có lợi tức dương? Đối với chính sách ngẫu nhiên đều của mục này, hãy ước lượng từ 10 000 lượt chơi xác suất thu được lợi tức dương dưới từng quy ước trong hai quy ước trên. Từ đó hãy cho biết mô hình trong :eqref:`eq_mdp` xác định được những đặc trưng nào của lợi tức và không xác định được những đặc trưng nào?
   :exlabel:`ex_mdp-expected-rewards`

<!--en:24d7d548-->
1. **Chiết khấu dưới góc nhìn kết thúc ngẫu nhiên.** Lợi tức chiết khấu :eqref:`eq_mdp_discounted_return` đánh trọng số phần thưởng ở bước $t$ bằng $\gamma^t$.
    1. Mục này chỉ ra rằng 95 phần trăm tổng trọng số chiết khấu nằm trong phạm vi $\log(0.05) / \log(\gamma)$ bước và gọi con số đó là xấp xỉ ba lần tầm thời gian hiệu dụng. Hãy chứng minh rằng với mọi tỷ phần $p \in (0, 1)$,

        $$\frac{\ln(1/p)}{\ln(1/\gamma)} \leq \frac{\ln(1/p)}{1 - \gamma},$$

       và tỷ số giữa hai vế tiến dần về một khi $\gamma \to 1$. Hãy vận dụng bất đẳng thức trên để giải thích số lượng bước trong :numref:`fig_rl_return_discount` tại $\gamma = 0.5$, $0.9$ và $0.99$.
    1. Hãy sửa đổi một MDP sao cho ngay sau mỗi lần nhận thưởng, quá trình nhảy sang một trạng thái hấp thụ có phần thưởng bằng không với xác suất $1 - \gamma$, và chuyển tiếp bình thường theo $P$ với xác suất còn lại. Hãy chứng minh rằng lợi tức không chiết khấu kỳ vọng của mọi chính sách trong quá trình đã sửa đổi bằng đúng lợi tức chiết khấu kỳ vọng của nó trong quá trình gốc, đồng thời số lượng phần thưởng thu được theo kỳ vọng bằng $1 / (1 - \gamma)$. Hãy diễn giải các mảng của `TabularMDP` theo góc nhìn này: tổng các phần tử trên mỗi hàng của $\gamma P$ mang ý nghĩa gì?
   :exlabel:`ex_mdp-discount-as-termination`

<!--en:f59f66b4-->
1. **Giới hạn thời gian.** Hàm `gym.make` bọc môi trường FrozenLake trong một giới hạn thời gian: sau 100 bước lượt chơi kết thúc với `truncated=True` (:numref:`subsec_mdp-termination`). Giả sử giới hạn này là một phần bản chất của tác vụ: mục tiêu đặt ra là xác suất bước vào ô đích trong vòng 100 bước. Hãy mô hình hóa thời điểm chạm giới hạn thời gian như một bước chuyển sang trạng thái hấp thụ. Hãy chứng minh rằng phân phối của trạng thái kế tiếp khi đó phụ thuộc vào số bước còn lại $h$, nên riêng tọa độ vị trí không còn là trạng thái Markov trong khi cặp $(s, h)$ lại có tính Markov :cite:`Pardo.Tavakoli.Levdik.ea.2018`. Vì sao hành động tốt nhất tại một ô có thể phụ thuộc vào $h$?
   :exlabel:`ex_mdp-time-limits`

<!--en:634f8d2a-->
1. **Hành động không để lại hệ quả tương lai.** Bài toán máy kéo nhiều tay chỉ có một trạng thái duy nhất nên không hành động nào có thể tác động tới tương lai.
    1. Tổng quát hơn, giả sử hạt nhân chuyển tiếp không phụ thuộc vào hành động, tức $P(s' \mid s, a) = P(s' \mid s)$ với mọi $a$. Hãy chứng minh rằng với mọi $\gamma$, chính sách chọn hành động thuộc $\arg\max_a r(s, a)$ tại mọi trạng thái luôn cực đại hóa lợi tức chiết khấu kỳ vọng từ mọi trạng thái xuất phát.
    1. Hãy xây dựng một MDP gồm hai trạng thái và hai hành động mà trong đó chính sách tham lam trên là tối ưu khi $\gamma$ nhỏ nhưng không còn tối ưu khi $\gamma$ lớn, đồng thời tìm giá trị ngưỡng của $\gamma$ tại đó hành động tối ưu đảo chiều.

<!--en:598dc235-->
1. **Trạng thái niềm tin.** ● Trong một MDP quan sát từng phần, tác nhân nhận được quan sát $o_t$ rút theo xác suất $O(o_t \mid s_t)$ thay vì trạng thái thực $s_t$. *Trạng thái niềm tin* $\beta_t(s) = \Pr(s_t = s \mid o_0, a_0, \ldots, a_{t-1}, o_t)$ là phân phối hậu nghiệm trên trạng thái ẩn khi biết toàn bộ những gì đã quan sát tính tới thời điểm hiện tại :cite:`Kaelbling.Littman.Cassandra.1998`.
    1. Sử dụng tính chất Markov của các trạng thái ẩn, hãy suy ra công thức cập nhật

        $$\beta_{t+1}(s') \propto O(o_{t+1} \mid s') \sum_{s \in \mathcal{S}} P(s' \mid s, a_t)\, \beta_t(s).$$

    1. Hãy chứng minh rằng trạng thái niềm tin là một trạng thái Markov: khi biết $\beta_t$ và $a_t$, phân phối của $\beta_{t+1}$ cùng phần thưởng kỳ vọng không phụ thuộc vào các quan sát trước đó. Không gian trạng thái và hạt nhân chuyển tiếp của MDP thu được trên các trạng thái niềm tin là gì?
    1. Trong bài toán mê cung chữ T phỏng theo :citet:`Bakker.2001`, ngay tại vạch xuất phát tác nhân quan sát thấy một tín hiệu chỉ dẫn *trái* hoặc *phải* với xác suất $1/2$ cho mỗi bên, sau đó tiến từng ô một qua $N$ ô hành lang đều sinh ra cùng một quan sát giống hệt nhau rồi mới tới ngã ba. Tại ngã ba, rẽ theo đúng hướng tín hiệu ban đầu được thưởng một, còn rẽ ngược lại được không. Hãy chứng minh rằng một chính sách chỉ dựa trên $k$ quan sát gần nhất đạt xác suất thành công tối đa không quá $1/2$ trừ khi $k \geq N + 2$. Trạng thái niềm tin tại ngã ba là gì, và cần tối thiểu bao nhiêu bộ nhớ để hành động tối ưu? Vì sao kỹ thuật xếp chồng vài khung hình phát huy tác dụng trong trò chơi Pong nhưng lại thất bại ở đây?
   :exlabel:`ex_mdp-belief-states`

<!--en:cf6f3336-->
1. [extended] **Tầm thời gian lập kế hoạch và sai số mô hình.** ●● Hệ số chiết khấu $\gamma$ của hàm mục tiêu do tác vụ ấn định cố định, nhưng bộ lập kế hoạch có thể tính chính sách của nó bằng một *hệ số chiết khấu lập kế hoạch* nhỏ hơn là $\gamma'$. :citet:`Jiang.Kulesza.Singh.ea.2015` phát hiện rằng khi mô hình được ước lượng từ dữ liệu, việc chọn $\gamma' < \gamma$ có thể cho ra chính sách tốt hơn hẳn so với chọn $\gamma' = \gamma$. Gọi $V^\pi_\gamma(s)$ là lợi tức chiết khấu kỳ vọng xuất phát từ $s$ dưới chính sách $\pi$ và hệ số chiết khấu $\gamma$. Ý (b) sử dụng thuật toán lặp giá trị và đánh giá chính sách chính xác của :numref:`sec_valueiter` (`d2l.value_iteration` và `TabularMDP.policy_value`).
    1. Giả sử các phần thưởng nằm trong đoạn $[0, r_{\max}]$ và $\gamma' \leq \gamma$. Hãy chứng minh rằng với mọi chính sách $\pi$ và mọi trạng thái $s$,

        $$0 \leq V^\pi_\gamma(s) - V^\pi_{\gamma'}(s) \leq \frac{(\gamma - \gamma')\, r_{\max}}{(1 - \gamma)(1 - \gamma')},$$

       từ đó kết luận rằng trên mô hình thực, chính sách tối ưu ứng với $\gamma'$ chỉ chịu thiệt hại tối đa không quá đại lượng trên khi đánh giá dưới $\gamma$.
    1. Hãy tái hiện thí nghiệm của nhóm tác giả ở quy mô nhỏ bằng `TabularMDP`. Rút ngẫu nhiên 100 MDP có 10 trạng thái và 2 hành động: với mỗi cặp trạng thái–hành động, chọn ngẫu nhiên đều không hoàn lại 5 trạng thái kế tiếp, gán cho chúng các trọng số rút đều từ $[0, 1]$ rồi chuẩn hóa; rút mỗi $r(s, a)$ ngẫu nhiên đều từ $[0, 1]$. Với mỗi MDP và mỗi $n \in \{2, 5, 10, 20\}$, dựng 20 hạt nhân ước lượng $\hat P$ từ $n$ trạng thái kế tiếp lấy mẫu cho từng cặp trong khi vẫn giữ nguyên $r$ thực. Tính chính sách tối ưu của từng mô hình ước lượng ứng với $\gamma' \in \{0, 0.1, \ldots, 0.9, 0.99\}$, đem đánh giá trên mô hình thực tại $\gamma = 0.99$, rồi lấy trung bình mức hao hụt $V^*_\gamma(s) - V^\pi_\gamma(s)$ trên toàn bộ các trạng thái, các hạt nhân ước lượng và các MDP, trong đó $V^*_\gamma$ là giá trị của chính sách tối ưu trên mô hình thực. Thuật toán lặp giá trị cần khoảng $\log(10^{-8})/\log\gamma'$ lượt quét, tức khoảng 2000 lượt tại $\gamma' = 0.99$ và ít hơn rất nhiều ở các mức thấp hơn; với lịch quét đó toàn bộ thí nghiệm chỉ mất vài phút thời gian CPU. Hãy vẽ đồ thị mức hao hụt theo $\gamma'$ ứng với từng giá trị $n$.
    1. Giá trị $\gamma'$ nào cực tiểu hóa mức hao hụt ứng với từng $n$, và điểm cực tiểu đó dịch chuyển thế nào khi $n$ tăng? Hãy giải thích hình dạng các đường cong dựa trên hai nguồn gây hao hụt – độ chệch tầm thời gian vừa được chặn trên ở bài toán này và sai số ước lượng của $\hat P$ – đồng thời chỉ rõ nguồn nào trong hai nguồn tăng lên theo $\gamma'$.
   :exlabel:`ex_mdp-planning-discount`

<!--en:4f43f6a4-->
[Thảo luận](https://d2l.discourse.group/t/36794)

<!--en:b6686ba3-->
Quá trình quyết định Markov<br>**trạng thái, hành động, hạt nhân và phần thưởng · lợi tức chiết khấu và tầm hiệu dụng · kết thúc so với cắt ngang · mở rộng trạng thái · định hình dựa trên hàm thế · tác vụ bộ kiểm chứng**

<!--en:985603f0-->
::: {.slide title="Hành động dưới sự bất định: thế tiến thoái lưỡng nan tại ô 9"}

<!--en:b0445376-->
[Động lực và mô hình tư duy]{.kicker}

<!--en:fc83efa1-->
Trước khi tối ưu hóa quyết định theo thời gian, ta phải chỉ rõ tác nhân biết gì, có thể ra lệnh gì và các chuyển tiếp ngẫu nhiên diễn ra như thế nào:

<!--en:d859fc2f-->
- **Lưới 4×4 trơn trượt:** Xuất phát tại ô 0 (`S`), tác nhân tìm đường tới đích ở ô 15 (`G`, phần thưởng $+1$) đồng thời tránh bốn hố băng kết thúc (`H`).

<!--en:153b42ea-->
- **Chuyển tiếp ngẫu nhiên:** Mọi lệnh di chuyển đều đi theo hướng mong muốn với xác suất $1/3$ và trượt sang mỗi hướng vuông góc với xác suất $1/3$.

<!--en:8f760edd-->
- **Sự đánh đổi tại ô 9:** Lệnh sang *trái*, sang *phải* và đi *lên* đều có xác suất $1/3$ trượt thẳng xuống hố 5; duy nhất lệnh đi *xuống* tránh được hố nhưng phải chấp nhận trượt ngang hai trên ba số lần.

<!--en:8432c8b7-->
::: {.slide title="Bộ thành phần của quá trình quyết định Markov"}

<!--en:6f14e397-->
[Thiết lập toán học]{.kicker}

<!--en:54d4d680-->
- **Tập trạng thái $\mathcal{S}$ và tập hành động $\mathcal{A}$:** Trên FrozenLake, $|\mathcal{S}| = 16$ chỉ số ô và $|\mathcal{A}| = 4$ lệnh hướng đi.

<!--en:068ab1d5-->
- **Hạt nhân chuyển tiếp $P(s' \mid s, a)$:** Xác suất đáp xuống có điều kiện thỏa mãn $\sum_{s'} P(s' \mid s, a) = 1$.

<!--en:4c3b8539-->
- **Phần thưởng kỳ vọng $r(s, a)$:** Phần thưởng tức thời lấy trung bình trên các trạng thái đáp xuống, $r(s, a) = \sum_{s'} P(s' \mid s, a)\,\rho(s, a, s')$.

<!--en:1d526c48-->
::: {.slide title="Đọc hạt nhân chuyển tiếp từ Gymnasium"}

<!--en:96ab43f8-->
[Biểu diễn trong bộ mô phỏng]{.kicker}

<!--en:4ecf196c-->
Gymnasium cung cấp hạt nhân chuyển tiếp dạng bảng dưới dạng từ điển lồng nhau `env.unwrapped.P[s][a]` chứa các bộ `(probability, next_state, reward, terminated)`:

<!--en:192b9736-->
Ra lệnh đi *xuống* (`1`) từ trạng thái 9 rẽ nhánh thành ba kết cục đồng khả năng (các ô 8, 13 và 10), mỗi kết cục mang xác suất $1/3$ và phần thưởng tức thời $0.0$.

<!--en:115e18ce-->
::: {.slide title="Vector hóa MDP thành các tensor dày đặc"}

<!--en:e58167df-->
[Biểu diễn mảng]{.kicker}

<!--en:da88802e-->
- **Đóng gói tensor dày:** `TabularMDP.from_gym` gom `P[s, a, s']` vào kích thước `(16, 4, 16)` và `r[s, a]` vào kích thước `(16, 4)` phục vụ cập nhật ma trận.

<!--en:5221e36d-->
- **Cộng dồn dội tường:** Nhiều hướng trượt cùng đáp lại trên một ô biên được cộng gộp xác suất qua `P[s, a, s_next] += p`.

<!--en:833efca6-->
::: {.slide title="Kiểm chứng chuẩn hóa hạt nhân và phần thưởng thưa"}

<!--en:0a79fcef-->
[Kiểm tra tính đúng đắn của mô hình]{.kicker}

<!--en:aa23fb87-->
Hai bất biến xác nhận cấu trúc mảng: mọi lát cắt $(s, a)$ của `P` đều có tổng bằng $1$, và `r[s, a]` chỉ khác không tại nơi một bước đi đơn lẻ có thể tiến vào ô đích 15:

<!--en:c3056e1d-->
- **Phản xạ tại biên:** Ở các ô góc, cả hướng lệnh đâm vào tường lẫn một hướng trượt vuông góc đều va tường, nên $2/3$ xác suất giữ tác nhân ở lại ô hiện tại.

<!--en:d7d8225f-->
- **Phần thưởng kỳ vọng tại ô 14:** Ra lệnh đi *xuống*, sang *phải* hoặc đi *lên* từ ô 14 đều tiến vào ô đích 15 với xác suất $1/3$, cho phần thưởng kỳ vọng $r(14, a) = 1/3$, trong khi lệnh sang *trái* không bao giờ tới đích.

<!--en:b2f17616-->
::: {.slide title="Quỹ đạo, chính sách và các lượt chạy lấy mẫu"}

<!--en:4ad50307-->
[Tương tác tác nhân–môi trường]{.kicker}

<!--en:d08a0fdd-->
Một chính sách ngẫu nhiên $\pi(a \mid s)$ quy định xác suất chọn hành động tại từng trạng thái, sinh ra quỹ đạo ngẫu nhiên $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$:

<!--en:1a25b9ac-->
- **Chuyển tiếp thực hiện so với kỳ vọng:** Tại $t=0$ lệnh sang *phải* trượt va vào tường trên giữ tác nhân ở lại $s'=0$; tại $t=8$ tác nhân rơi xuống hố 11 (`terminated=True`).

<!--en:67c664a9-->
::: {.slide title="Lợi tức có chiết khấu và cận đuôi cấp số nhân"}

<!--en:a6c323ba-->
[Hàm mục tiêu tối ưu hóa]{.kicker}

<!--en:7337fa79-->
- **Mục tiêu hữu hạn:** Bất cứ khi nào $|r_t| \leq r_{\max}$ và $\gamma \in [0, 1)$, chuỗi vô hạn đều hội tụ và phần đuôi sau bước $k$ co nhỏ theo $\gamma^k$.

<!--en:d4fdbd9e-->
- **Chính sách tối ưu đồng đều:** Mọi MDP hữu hạn có $\gamma < 1$ đều tồn tại một chính sách dừng tất định $\pi^*(s)$ tối ưu đồng thời cho mọi trạng thái xuất phát.

<!--en:f7659dfd-->
::: {.slide title="Tầm thời gian lập kế hoạch hiệu dụng"}

<!--en:b4bbc95a-->
[Phép chiết khấu nhìn xa bao nhiêu bước]{.kicker}

<!--en:08942fc7-->
Hệ số chiết khấu xác lập một tầm thời gian hiệu dụng dài $H_{\textrm{eff}} = 1/(1 - \gamma)$ bước mà trong phạm vi đó các phần thưởng mang trọng số đáng kể:

<!--en:6491a753-->
- **Thang suy giảm hàm mũ:** Khi $\gamma$ gần $1$, trọng số suy giảm đi hệ số $\gamma^{1/(1-\gamma)} \approx e^{-1} \approx 0.368$ sau mỗi tầm hiệu dụng.

<!--en:ca2985fa-->
- **Cửa sổ 95% trọng số:** Với dòng phần thưởng hằng số, $95\%$ tổng trọng số chiết khấu nằm gọn trong $\lceil\ln(0.05)/\ln\gamma\rceil \approx 3\,H_{\textrm{eff}}$ bước.

<!--en:c3940d5c-->
- **Mốc chuẩn của chương ($\gamma = 0.95$):** Đặt tầm hiệu dụng dài 20 bước, với $95\%$ trọng số nằm trong 59 bước.

<!--en:7301a3ee-->
::: {.slide title="Suy giảm tầm nhìn qua các hệ số chiết khấu"}

<!--en:5dba7865-->
[So sánh bằng số]{.kicker}

<!--en:0e18f280-->
So sánh bốn hệ số chiết khấu cho thấy $\gamma$ định giá mạnh mẽ ra sao đối với lộ trình ngắn nhất 6 nước đi trên băng êm (nơi phần thưởng đích đến tại chỉ số $t = 5$):

<!--en:cedb66c1-->
Mức chiết khấu thiển cận ($\gamma = 0.5$) chỉ định giá đích đến sau 6 bước ở mức $\gamma^5 = 0.031$, trong khi $\gamma = 0.95$ định giá tới $0.774$; chọn $\gamma$ nhỏ hơn đánh đổi tính tối ưu tầm xa lấy độ nhạy thấp hơn trước sai số mô hình khi lập kế hoạch.

<!--en:eba265ce-->
::: {.slide title="Kết thúc thực sự so với cắt ngang do giới hạn thời gian"}

<!--en:5eb6a811-->
[Cạm bẫy hệ thống tại ranh giới lượt chơi]{.kicker}

<!--en:f0898607-->
Gymnasium phân biệt rõ điểm kết thúc vật lý của lượt chơi (`terminated=True`) với vết cắt đồng hồ nhân tạo (`truncated=True` tại 100 bước):

<!--en:d83534a9-->
- **Kết thúc tự nhiên ($s_8 \in \textrm{Holes}$):** Quá trình môi trường đã thực sự chấm dứt; lợi tức tương lai từ $s_8$ bằng $V(s_8) = 0$, nên mục tiêu bước cuối chỉ là $y_7 = r_7$.

<!--en:261db889-->
- **Cắt ngang (ngắt tại $t = 100$):** Quá trình ghi dừng lại khi tác nhân vẫn đứng trên băng an toàn; phần tương lai chưa ghi nhận đáng giá $V(s_{100}) \neq 0$, bắt buộc mục tiêu phải là $y_{99} = r_{99} + \gamma V(s_{100})$.

<!--en:d4593531-->
::: {.slide title="Trạng thái kết thúc hấp thụ và các tác vụ không chiết khấu"}

<!--en:7dc05b13-->
[Quy ước điều kiện biên]{.kicker}

<!--en:691410c0-->
Biểu diễn nhất quán các trạng thái kết thúc giữ cho phương trình ma trận và các lượt chạy hữu hạn bước luôn ăn khớp nhau:

<!--en:d41c86f0-->
- **Quy ước trạng thái hấp thụ:** `TabularMDP` mô hình hóa mỗi hố băng và ô đích thành một khuyên tự lặp ($P(s \mid s, a) = 1$) kèm $r(s, a) = 0$, đảm bảo mọi hàng của $P$ có tổng bằng $1$ mà không làm đổi lợi tức quỹ đạo.

<!--en:15083e60-->
- **Khi nào $\gamma = 1$ xác định tốt:** Nếu mọi chính sách đều kết thúc sau hữu hạn bước, hoặc nếu phần thưởng không âm và mọi quỹ đạo chỉ thu tổng hữu hạn (FrozenLake trả tối đa $1$ mỗi lượt), thì lợi tức không chiết khấu luôn hữu hạn.

<!--en:612ed16c-->
- **Khi nào $\gamma = 1$ phân kỳ:** Chỉ cần cộng thêm khoản thưởng sinh tồn $+0.05$ mỗi bước, chính sách lặp vòng luôn đi *lên* sẽ gom lợi tức không chiết khấu vô hạn, buộc các tác vụ tiếp diễn phải dùng $\gamma < 1$.

<!--en:6374a682-->
::: {.slide title="Tính chất Markov và mở rộng trạng thái"}

<!--en:2ba494ab-->
[Thiết kế biểu diễn trạng thái]{.kicker}

<!--en:2ef7bfa7-->
- **Vì sao chỉ vị trí là không đủ:** Với một chiếc xe điều khiển bằng gia tốc $a_t$, vị trí kế tiếp $p_{t+1}$ còn phụ thuộc vào vận tốc $v_t \propto p_t - p_{t-1}$.

<!--en:a783043b-->
- **Mở rộng trạng thái:** Mở rộng trạng thái thành $\tilde{s}_t = (p_t, v_t)^\top$ (hoặc nối thêm thời gian còn lại $H - t$) giúp khôi phục hạt nhân Markov bậc nhất.

<!--en:740c0fa8-->
::: {.slide title="Quan sát từng phần, trạng thái niềm tin và bộ nhớ"}

<!--en:da9c06f4-->
[Khi trạng thái đầy đủ bị che khuất]{.kicker}

<!--en:262bb964-->
- **Trạng thái niềm tin Bayes chính xác:** Theo dõi phân phối hậu nghiệm $\beta_t(s) = \Pr(s_t = s \mid o_{0:t}, a_{0:t-1})$ khôi phục một trạng thái Markov liên tục thông qua quy tắc Bayes.

<!--en:763bd3c5-->
- **Xếp chồng khung hình trong điều khiển:** Xếp chồng 4 khung hình video gần nhất giúp bộ lọc suy ra vận tốc từ sai phân hữu hạn.

<!--en:f90ecc76-->
- **Ngữ cảnh hồi quy và chú ý:** Các tác nhân hiện đại và LLM thực hiện chú ý trên toàn bộ tiền tố quỹ đạo $(o_0, a_0, \ldots, o_t)$.

<!--en:09e1dc50-->
::: {.slide title="Khai thác sai lệch phần thưởng: khoản thưởng tiến độ gây chạy lòng vòng"}

<!--en:708af532-->
[Cạm bẫy thiết kế phần thưởng]{.kicker}

<!--en:6fb7e396-->
Vì phần thưởng cuối kỳ của FrozenLake rất thưa, giả sử ta cộng thêm $+0.3$ mỗi khi một bước đi làm giảm khoảng cách Manhattan $\ell(s)$ tới ô đích:

<!--en:364eb77b-->
- **Lỗi khuyến khích một chiều:** Khoản thưởng trả $+0.3$ khi bước lại gần đích (ô $13 \to 14$, nơi $\ell$ giảm từ $2$ xuống $1$) nhưng chỉ phạt $0$ khi bước lùi ra xa ($14 \to 13$).

<!--en:9d590409-->
- **Chạy lặp vòng thắng về đích:** Trên băng êm ở $\gamma = 0.95$, bước từ ô 14 thẳng vào đích chỉ thu $1 + 0.3 = 1.3$ một lần duy nhất, trong khi chạy qua lại $14 \leftrightarrow 13$ mãi mãi thu đều $0.3$ cứ sau mỗi hai bước:
  $$R_{\textrm{loop}} = 0.3\big(\gamma + \gamma^3 + \gamma^5 + \cdots\big) = \frac{0.3\,\gamma}{1 - \gamma^2} \approx 2.92 > 1.30$$

<!--en:56417ce4-->
::: {.slide title="Tính bất biến của định hình phần thưởng dựa trên hàm thế"}

<!--en:828a00ef-->
[Phần thưởng dày đặc an toàn]{.kicker}

<!--en:796173b7-->
- **Tổng rút gọn (Ng và cộng sự, 1999):** Với $\Phi(s) = -0.3\,\ell(s)$, bước tiến $13 \to 14$ trả $+0.315$ trong khi bước lùi $14 \to 13$ thu phí $-0.270$.

<!--en:2c29a324-->
- **Bảo toàn chính sách tối ưu:** Chạy qua lại mãi mãi chỉ thu ròng tối đa $-\Phi(14) = +0.3$, giữ cho phương án vào đích ($1.3$) luôn dẫn trước đúng $+1.0$.

<!--en:7e002c5c-->
- **Điều kiện biên:** Bắt buộc gán $\Phi(s_{\textrm{term}}) = 0$ tại mọi trạng thái kết thúc.

<!--en:1b5a5b15-->
::: {.slide title="Sinh ngôn ngữ dưới dạng một MDP thu gọn một bước"}

<!--en:a33cd51c-->
[Từ cây token đến máy kéo theo ngữ cảnh]{.kicker}

<!--en:0b49ed94-->
Quá trình sinh ngôn ngữ tự hồi quy đi kèm bộ chấm đáp án ở cuối kỳ giúp đơn giản hóa MDP tổng quát trên hai phương diện cấu trúc:

<!--en:5cfbea39-->
- **MDP dạng cây mức token:** Trạng thái $s_t = (x, y_{<t})$ gồm prompt cộng các token tiền tố, hành động $a_t = y_t$ là token kế tiếp, phép chuyển tiếp nối tất định $y_t$ vào chuỗi, và bộ kiểm chứng chỉ chấm điểm câu trả lời hoàn chỉnh.

<!--en:e37d0423-->
- **Thu gọn về một bước:** Vì chuyển tiếp là tất định, phần thưởng chỉ đến khi kết thúc và các tiền tố không bao giờ lặp lại, lợi tức kỳ vọng chỉ phụ thuộc vào xác suất toàn chuỗi $\pi_\theta(y \mid x)$.

<!--en:240a7166-->
- **Tương đương máy kéo theo ngữ cảnh:** Prompt $x \sim \mu_0$ là trạng thái đầu, toàn bộ câu trả lời $y$ là một siêu hành động đơn lẻ, và điểm bộ kiểm chứng $r(x, y) \in \{0, 1\}$ là phần thưởng tức thời.

<!--en:d117e0bc-->
::: {.slide title="Tác vụ bộ kiểm chứng: chính sách tham chiếu so với mức trần"}

<!--en:9d2ab2b5-->
[Bài toán chuẩn xuyên suốt thứ hai]{.kicker}

<!--en:49ff27e8-->
`VerifierTask` ghép 4 prompt số học với 9 câu trả lời ứng viên dùng chung (8 con số cộng phương án nước đôi *"một trong các số 4, 12, 64 hoặc 81"*) dưới chính sách softmax dạng bảng $\pi(y \mid x) \propto \exp(\theta_{x,y})$:

<!--en:9473de5a-->
- **Vì sao chính sách tham chiếu đạt $0.062$:** Với $\theta_{\textrm{ref}} = 0$ trên 8 con số và $-4$ ở cột nước đôi, chính sách tham chiếu gán xác suất $\approx 1/8$ cho đáp án đúng trên `2+2` và `3*4`, đồng thời đạt $0$ trên hai câu vô nghiệm `8*8` và `9*9` (trung bình $\approx 1/16 = 0.062$ so với mức trần $0.500$).

<!--en:81639ade-->
::: {.slide title="Kiểm tra khái niệm: cấu trúc MDP và thiết kế phần thưởng"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:9084a7af-->
Kiểm tra mức độ nắm vững về mô hình hóa MDP, cắt ngang lượt chơi và định hình phần thưởng:

<!--en:0727bb81-->
1. **Thiết kế trạng thái Markov:** Vì sao một khung hình video đơn lẻ của trò chơi Pong không phải là trạng thái Markov, và phép mở rộng trạng thái tối thiểu nào giúp khôi phục tính chất Markov?

<!--en:0df16030-->
2. **Kết thúc tự nhiên so với cắt ngang:** Nếu giới hạn thời gian 100 bước ngắt lượt chơi đúng lúc tác nhân đang đứng ở ô 14, vì sao việc gán giá trị đi tiếp về không (`done = terminated or truncated`) lại là một lỗi lập trình?

<!--en:08c9ee49-->
3. **Điều kiện biên của hàm thế:** Với $\Phi(s) = -0.3\,\ell(s)$, vì sao ta bắt buộc phải ghi đè $\Phi(s) = 0$ tại bốn hố băng trước khi chạy mô phỏng theo lượt?

<!--en:557b98b6-->
**Đáp án:**

<!--en:2b48a34a-->
1. Một khung hình đơn lẻ chỉ cho thấy vị trí quả bóng chứ không cho thấy vận tốc (hướng bay và tốc độ); xếp chồng 2 khung hình liên tiếp cung cấp vận tốc qua sai phân hữu hạn và khôi phục tính chất Markov.

<!--en:020428df-->
2. Ô 14 nằm sát cạnh ô đích với giá trị đi tiếp dương $V(14) > 0$; gán nó về không khi bị cắt ngang sẽ dạy sai cho thuật toán học rằng ô 14 tại bước 100 là một ngõ cụt vô giá trị.

<!--en:f4fe98a4-->
3. Nếu không đặt $\Phi(\textrm{hole}) = 0$, việc dừng lại ở một hố băng sẽ để sót số hạng cuối kỳ $\gamma^T\Phi(s_T) = -0.3\gamma^T\ell(s_T) < 0$ biến thiên theo vị trí hố và thời điểm rơi, làm sai lệch chính sách tối ưu.

<!--en:952a4910-->
::: {.slide title="Tóm tắt: quá trình quyết định Markov"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:367ddc80-->
| Khái niệm | Dạng toán học | Vai trò và điểm cốt lõi trong thực hành |

<!--en:648ed503-->
| **Bộ giá trị MDP** | $(\mathcal{S}, \mathcal{A}, P, r)$ | Mã hóa tập trạng thái/hành động, hạt nhân chuyển tiếp $P(s' \mid s, a)$ và phần thưởng kỳ vọng $r(s, a)$ |

<!--en:7fedc4c6-->
| **Lợi tức có chiết khấu** | $R(\tau) = \sum_{t=0}^{\infty} \gamma^t r_t$ | Chặn trên lợi tức tầm vô hạn bởi $r_{\max}/(1-\gamma)$ và ấn định tầm hiệu dụng $1/(1-\gamma)$ |

<!--en:9d904109-->
| **Kết thúc so với cắt ngang** | $y_{T-1} = r_{T-1} + \gamma(1 - \textrm{term})V(s_T)$ | Chỉ triệt tiêu giá trị đi tiếp khi kết thúc vật lý thực sự, tuyệt đối không triệt tiêu khi hết giờ |

<!--en:b514e788-->
| **Trạng thái Markov** | $P(s_{t+1} \mid s_t, a_t, s_{<t}) = P(s_{t+1} \mid s_t, a_t)$ | Đảm bảo bằng cách mở rộng trạng thái thêm vận tốc, thời gian còn lại hoặc ngữ cảnh lịch sử |

<!--en:80707c61-->
| **Định hình hàm thế** | $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$, $\Phi(\textrm{term}) = 0$ | Tự triệt tiêu quanh mọi chu trình để tín hiệu thưởng dày đặc không bao giờ làm đổi chính sách tối ưu |

<!--en:16d02d10-->
| **Tác vụ bộ kiểm chứng** | $x \sim \mu_0,\; y \sim \pi_\theta(\cdot \mid x),\; r(x, y)$ | Thu gọn quá trình sinh LLM chuyển tiếp tất định về bài toán máy kéo theo ngữ cảnh một bước |
