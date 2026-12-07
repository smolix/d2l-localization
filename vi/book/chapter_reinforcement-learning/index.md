<!--en:b8107830-->
# Học tăng cường

<!--en:52cecb39-->
Mọi mô hình từ đầu cuốn sách tới nay đều được huấn luyện trên những tập dữ liệu nằm yên: không dự đoán nào của mô hình làm thay đổi mẫu dữ liệu sẽ xuất hiện kế tiếp. Bây giờ hãy xét một mô hình ngôn ngữ đang từng bước giải một bài toán. Nó viết ra một nghìn token lập luận, và chỉ tới cuối cùng bộ kiểm chứng mới cho biết đáp án đúng hay sai. Không một token đơn lẻ nào có nhãn đúng sai riêng, và mỗi token được viết ra lại làm biến đổi những gì mô hình có thể viết tiếp theo. Bộ điều khiển giữ thăng bằng thanh lắc trên một chiếc xe trượt cũng ở đúng hoàn cảnh đó: mỗi cú đẩy làm thay đổi góc nghiêng mà nó phải hiệu chỉnh ở bước kế tiếp, và phần thưởng duy nhất là quãng thời gian thanh lắc còn đứng vững. :numref:`fig_rl_agent_env` phác họa vòng lặp tương tác này giữa chủ thể ra quyết định là *tác nhân* (agent) và thế giới mà nó tác động lên là *môi trường* (environment).

<!--en:4af4acea-->
![Vòng lặp tương tác giữa tác nhân và môi trường. Tại bước $t$, tác nhân tuân theo chính sách $\pi$ chọn một hành động $a_t$ (màu xanh dương); môi trường bị chi phối bởi xác suất chuyển tiếp $P$ và hàm phần thưởng $r$ trả về phần thưởng $r_t$ cùng trạng thái kế tiếp $s_{t+1}$ (màu cam). Lặp lại cuộc trao đổi này sinh ra quỹ đạo $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$.](../img/mdl-rl-agent-env.svg)

<!--en:f2184032-->
Hai câu hỏi lớn lập tức đặt ra: những quyết định nào xứng đáng được ghi công khi phần thưởng chỉ đến muộn ở cuối chặng, và làm thế nào thuật toán học tìm ra các quyết định tốt khi không có ai chỉ sẵn cho nó? Thập niên 1950, Richard Bellman đã giải quyết câu hỏi thứ nhất cho trường hợp quy luật môi trường đã biết: hãy chấm điểm mỗi trạng thái bằng tổng phần thưởng sẽ còn thu được về sau, biến bài toán tầm xa thành một chuỗi các bước nhìn trước một bước :cite:`BellmanDPBook`. Tới thập niên 1980, Andrew Barto, Richard Sutton và Chris Watkins học các điểm số đó trực tiếp qua thử và sai :cite:`Barto.Sutton.Anderson.1983,Sutton.1988,Watkins.1989`, còn Ronald Williams chỉ ra cách cải thiện quy tắc ra quyết định – tức *chính sách* (policy) – trực tiếp từ phần thưởng mà các lần thử thu về :cite:`Williams.1992`. Bởi tác nhân tự thu thập dữ liệu của chính mình nên mỗi sai lầm của nó làm thay đổi những gì nó sẽ học ở bước kế tiếp; đây cũng là lý do riêng việc bắt chước chuyên gia không đủ vững vàng khi mô hình chưa từng tập tự cứu mình thoát khỏi sai sót của bản thân.

<!--en:18e46521-->
Chương này triển khai theo ba chặng. Trước hết, ta hình thức hóa quá trình quyết định Markov (:numref:`sec_mdp`), tính chính xác các chính sách tối ưu khi biết quy luật môi trường (:numref:`sec_valueiter`), học giá trị hành động từ các chuyển tiếp lấy mẫu (:numref:`sec_qlearning`) và định lượng độ tiếc nuối của quá trình khám phá (:numref:`sec_exploration`). Tiếp theo, ta khảo sát những gì dữ liệu minh họa của chuyên gia bỏ sót trên tầm thời gian dài (:numref:`sec_imitation`), cũng như diện mạo của quy hoạch động liên tục dưới các quy luật vật lý đã biết thông qua bộ điều chỉnh tuyến tính–bậc hai (LQR), LQR lặp (iLQR) và điều khiển dự báo mô hình tầm trượt (MPC) (:numref:`sec_optimal_control`). Cuối cùng, ta tối ưu hóa trực tiếp chính sách bằng gradient hàm điểm (:numref:`sec_policygradient`), cắt giảm phương sai của chúng bằng mức cơ sở và trọng số tương đối theo nhóm (:numref:`sec_baselines`), rồi thay các bảng tra bằng mạng nơ-ron trước khi phác thảo bản đồ tổng thể kết nối các phương pháp của chương này với chương kế tiếp (:numref:`sec_deeprl`).

<!--en:a2aa64c4-->
Toàn bộ các ví dụ đều chạy trên cả PyTorch và JAX, và phần lớn đều đủ nhỏ gọn để kiểm tra mọi ước lượng đối chiếu với nghiệm chính xác. :numref:`chap_deep_rl` sẽ tiếp nối với các mạng critic có bootstrap, phát lại kinh nghiệm, mô hình động lực học được và tập dữ liệu ngoại tuyến cố định, trong khi Phần Mô hình ngôn ngữ đi sâu hơn vào các kỹ thuật hậu huấn luyện dựa trên thị hiếu.

<!--en:5dd576ec-->
## Tài liệu và đọc thêm {.unnumbered}

<!--en:0124b728-->
Các tài nguyên miễn phí dưới đây cung cấp nền tảng lý thuyết, khóa học, mã nguồn lập trình chuẩn và kinh nghiệm thực nghiệm.

<!--en:311cd888-->
**Giáo trình**

<!--en:cabb7b05-->
- Sutton và Barto, *Reinforcement Learning: An Introduction* :cite:`Sutton.Barto.2018` mang đến lời giới thiệu toàn diện về các phương pháp giá trị, phương pháp chính sách, lập kế hoạch và xấp xỉ hàm. Sutton và Barto đã được trao Giải thưởng Turing năm 2024 cho những đóng góp nền tảng đặt nền móng cho học tăng cường.

<!--en:1725f7f1-->
- Szepesvári, *Algorithms for Reinforcement Learning* :cite:`Szepesvari.2010` trình bày súc tích các thuật toán của chương này cùng bảo chứng lý thuyết của chúng trong chưa đầy một trăm trang sách.

<!--en:2a027965-->
- Bertsekas, *A Course in Reinforcement Learning* :cite:`Bertsekas.2025` phát triển học tăng cường từ góc nhìn điều khiển tối ưu và quy hoạch động.

<!--en:fe304d58-->
- Agarwal, Jiang, Kakade và Sun, *Reinforcement Learning: Theory and Algorithms* :cite:`Agarwal.Jiang.Kakade.ea.2019` cung cấp các tốc độ độ phức tạp mẫu cụ thể cho những kết quả được phát biểu định tính trong chương này.

<!--en:e1e65e47-->
- Lattimore và Szepesvári, *Bandit Algorithms* :cite:`Lattimore.Szepesvari.2020` là tài liệu lý thuyết đầy đủ đứng sau :numref:`sec_exploration`.

<!--en:e53a40b7-->
- Đối với :numref:`sec_optimal_control`, :citet:`Kalman.1960` và :citet:`Anderson.Moore.2007` xây dựng bộ điều chỉnh tuyến tính–bậc hai (LQR), quy hoạch động vi phân :cite:`Mayne.1966` cùng LQR lặp :cite:`Li.Todorov.2004` mở rộng lượt quét ngược Riccati sang tối ưu hóa quỹ đạo phi tuyến, :citet:`Rawlings.Mayne.Diehl.2017` trình bày điều khiển dự báo mô hình tầm trượt có ràng buộc, và :citet:`Tedrake.2023` khảo sát robot thiếu cơ cấu chấp hành cùng tối ưu hóa quỹ đạo.

<!--en:3e1e13d6-->
**Khóa học**

<!--en:13842fe7-->
- [Berkeley CS285: Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/) giảng dạy ở bậc sau đại học về gradient chính sách, phương pháp giá trị, học dựa trên mô hình và học tăng cường ngoại tuyến.

<!--en:6bc85c3c-->
- [Stanford CS234: Reinforcement Learning](https://web.stanford.edu/class/cs234/) là khóa học có phạm vi gần gũi nhất với chương này: các nguyên lý nền tảng, khám phá và gradient chính sách đi kèm các bảo chứng lý thuyết.

<!--en:f4d069ff-->
- [Stanford CS224R: Deep Reinforcement Learning](https://cs224r.stanford.edu/) đi sâu vào khía cạnh thực hành, bao gồm cả học bắt chước và các phương pháp ngoại tuyến.

<!--en:982afea8-->
- [CMU 10-703: Deep Reinforcement Learning and Control](https://cmudeeprl.github.io/703website/) gắn kết các thuật toán học tăng cường với lý thuyết điều khiển và hệ thống vật lý.

<!--en:4947b987-->
- [MIT 6.7920: Reinforcement Learning: Foundations and Methods](https://web.mit.edu/6.7920/www/) phát triển sâu lý thuyết quy hoạch động được giới thiệu trong :numref:`sec_valueiter`.

<!--en:ce8a4e45-->
**Mã nguồn minh họa có chú giải**

<!--en:217fb7cd-->
- [CleanRL](https://github.com/vwxyzjn/cleanrl) :cite:`Huang.Dossa.Ye.ea.2022` cung cấp bản lập trình gói gọn trong một tệp đơn lẻ, đã đo kiểm chuẩn kỹ lưỡng cho các thuật toán học tăng cường sâu chủ chốt được thảo luận sau :numref:`sec_deeprl`.

<!--en:ed5acff1-->
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) :cite:`Raffin.Hill.Gleave.ea.2021` cung cấp bản lập trình dạng thư viện cho cùng nhóm thuật toán đó kèm kho siêu tham số đã được tinh chỉnh sẵn.

<!--en:76ce63c4-->
- [Gymnasium](https://gymnasium.farama.org/) :cite:`Towers.Kwiatkowski.Terry.ea.2024` là tài liệu chuẩn cho giao diện môi trường được sử dụng xuyên suốt các chương này.

<!--en:c6b3100d-->
**Kinh nghiệm thực nghiệm**

<!--en:beeca0d6-->
- [Spinning Up in Deep RL](https://spinningup.openai.com/) :cite:`Achiam.2018` là giáo trình ngắn gọn dẫn dắt từ hàm điểm tới thuật toán SAC, được biên soạn để đọc song hành cùng mã lệnh thực thi.

<!--en:e4f655c4-->
- [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) :cite:`Huang.Dossa.Raffin.ea.2022` ghi chép tỉ mỉ cách những chi tiết lập trình thường bị lược bỏ khỏi mô tả giả mã ảnh hưởng sâu sắc tới hiệu năng và khả năng tái lập của PPO.

<!--en:b7b234df-->
Nền tảng học tăng cường<br>**quá trình quyết định Markov · quy hoạch động · sai phân thời gian · khám phá · học bắt chước · điều khiển tối ưu · gradient chính sách · giảm phương sai**

<!--en:649a629f-->
::: {.slide title="Hành động làm thay đổi dữ liệu mà tác nhân nhìn thấy tiếp theo"}

<!--en:8619d0ac-->
[Vòng lặp ra quyết định tuần tự]{.kicker}

<!--en:d613a313-->
Trong học có giám sát tập dữ liệu đứng yên, trái lại các quyết định của một tác nhân tuần tự làm biến đổi trạng thái tương lai và quyết định dữ liệu nào sẽ xuất hiện kế tiếp:

<!--en:690f2004-->
- **Chính sách $\pi(a_t \mid s_t)$:** Ánh xạ trạng thái hiện tại $s_t$ sang hành động $a_t$ (chẳng hạn mômen xoắn động cơ, bước đi trên lưới hoặc token sinh ra).

<!--en:d78787d6-->
- **Động lực môi trường $P(s_{t+1} \mid s_t, a_t)$:** Chuyển trạng thái một cách ngẫu nhiên và phát ra phần thưởng vô hướng $r_t$.

<!--en:8a74da1b-->
- **Phản hồi vòng kín:** Lặp lại tương tác sinh ra quỹ đạo $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$ có phân phối phụ thuộc trực tiếp vào $\pi$.

<!--en:b64e2aef-->
::: {.slide title="Phân bổ công trạng trễ và tìm kiếm qua thử–sai"}

<!--en:cf471910-->
[Hai thách thức cốt lõi]{.kicker}

<!--en:d511f929-->
- **Phân bổ công trạng theo thời gian:** Những quyết định nào trước đó xứng đáng được ghi công hay chịu trách nhiệm khi phần thưởng chỉ xuất hiện ở cuối một lượt chạy dài?

<!--en:26aa3d27-->
- **Nguyên lý Bellman (1957):** Chấm điểm mỗi trạng thái bằng lợi tức chiết khấu tương lai kỳ vọng, biến bài toán có tầm $1/(1-\gamma)$ thành các bước nhìn trước một bước.

<!--en:1019ab95-->
- **Khám phá không có người dạy:** Cân bằng giữa khai thác các hành động giá trị cao đã biết và khám phá những lựa chọn còn bất định.

<!--en:84417a2a-->
::: {.slide title="Bài kiểm chuẩn 1: băng trơn đảo ngược tư duy đường đi ngắn nhất"}

<!--en:4a73abd6-->
[Bài kiểm chuẩn MDP dạng bảng]{.kicker}

<!--en:a18fa7ed-->
Bài kiểm chuẩn xuyên suốt đầu tiên của ta là `FrozenLake-v1` cỡ $4 \times 4$, đủ nhỏ để giải tới độ chính xác máy nhưng đủ ngẫu nhiên để đánh bại các mẹo tham lam ngây thơ:

<!--en:3396d493-->
- **Hạt nhân chuyển tiếp trơn trượt:** Mỗi lệnh di chuyển đi đúng hướng mong muốn với xác suất $1/3$ và trượt vuông góc sang mỗi bên với xác suất $1/3$.

<!--en:e58ddad8-->
- **Đường ngắn nhất so với nghiệm tối ưu tính tới trượt băng:** Đi theo lộ trình ngắn nhất 6 nước đi của băng êm chỉ thành công trong **$4.5\%$** số lượt vì các cú trượt đẩy tác nhân rơi xuống những hố kề bên.

<!--en:9e23e6ba-->
- **Điều khiển cực tiểu hóa rủi ro:** Chính sách tối ưu $\pi^*$ về đích trong **$73.0\%$** số lượt – chủ động hướng lệnh *quay lưng* khỏi ô đích tại bốn ô để triệt tiêu nguy cơ rơi xuống hố.

<!--en:6e4f071c-->
::: {.slide title="Bài kiểm chuẩn 2: sinh ngôn ngữ dưới dạng một MDP bộ kiểm chứng"}

<!--en:015b2589-->
[Bài kiểm chuẩn hậu huấn luyện mô hình ngôn ngữ]{.kicker}

<!--en:80215e22-->
- **Góc nhìn thu gọn thành một bước:** Với phép nối token tất định và phần thưởng cuối kỳ $r(x, y) \in \{0, 1\}$, toàn bộ câu trả lời $y$ đóng vai trò một hành động duy nhất tại prompt $x$.

<!--en:ee8e9eb3-->
- **Tham chiếu so với mức trần:** Chính sách tham chiếu softmax đều giải đúng $6.2\%$ thời gian ($\approx 1/8$ trên `2+2` và `3*4`, bằng $0$ trên `8*8` và `9*9` không có đáp án), so với mức trần $50\%$.

<!--en:c0cf26e0-->
- **Hiểm họa khai thác sai lệch phần thưởng:** Ứng viên thứ chín trả lời nước đôi (*"4, 12, 64 or 81"*); bộ chấm khớp chính xác cho $0$ điểm, nhưng bộ chấm chuỗi con dễ dãi lại trả thưởng $1.0$ trên mọi prompt.

<!--en:b9813a17-->
::: {.slide title="Lộ trình chương thứ §{num:chap_reinforcement_learning}: từ bảng chính xác đến critic mạng nơ-ron"}

<!--en:deaa4fa5-->
[Tiến trình kiến trúc và thuật toán]{.kicker}

<!--en:c7209fe6-->
- **Từ động lực đã biết sang chưa biết (§§{sec_mdp}–§{num:sec_exploration}):** Thiết lập MDP, giải các lượt quét ánh xạ co Bellman, học $Q^*$ từ mẫu đơn lẻ và chặn độ tiếc nuối khám phá bằng UCB cùng lấy mẫu Thompson.

<!--en:20140ac7-->
- **Dữ liệu minh họa và vật lý liên tục (§§{sec_imitation}–§{num:sec_optimal_control}):** Chẩn đoán dịch chuyển $O(\varepsilon T^2)$ khi sao chép (DAgger), và giải điều khiển liên tục tuyến tính/phi tuyến qua LQR Riccati, iLQR cùng MPC tầm trượt.

<!--en:92eabaa7-->
- **Gradient chính sách và critic mạng nơ-ron (§§{sec_policygradient}–§{num:sec_deeprl}):** Lấy đạo hàm chính sách ngẫu nhiên qua REINFORCE, mức cơ sở, RLOO, GRPO và các mạng critic MLP dùng `tanh`.

<!--en:9d54645d-->
::: {.slide title="Kiểm tra khái niệm: đóng khung bài toán ra quyết định tuần tự"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:ceb8c25b-->
Giải ba câu hỏi nền tảng sau trước khi đi sâu vào §{sec_mdp}:

<!--en:49386d38-->
1. **Phân bổ công trạng và chiết khấu:** Hệ số chiết khấu $\gamma$ bằng bao nhiêu cho tầm lập kế hoạch hiệu dụng $1/(1-\gamma)$ dài $50$ bước, và một phần thưởng cách xa $50$ bước nhận trọng số bao nhiêu?

<!--en:e757b251-->
2. **Điều khiển ngẫu nhiên:** Tại ô 9 của FrozenLake trơn (ngay phía trên là hố 5), vì sao chính sách tối ưu lại ra lệnh đi *xuống* dù lệnh *xuống* bị trượt ngang tới hai trên ba số lần?

<!--en:096f282a-->
3. **Đặc tả hàm phần thưởng:** Vì sao một bộ kiểm chứng dễ dãi chỉ kiểm tra xem đáp án đúng có xuất hiện dưới dạng chuỗi con hay không lại thất bại trên tác vụ số học 4 prompt?

<!--en:557b98b6-->
**Đáp án:**

<!--en:045bda33-->
1. Đặt $1/(1-\gamma) = 50$ cho $\gamma = 0.98$, và một phần thưởng nằm cách đúng một tầm hiệu dụng mang trọng số $0.98^{50} \approx e^{-1} \approx 0.368$.

<!--en:8a8ac5e9-->
2. Ra lệnh sang *trái*, sang *phải* hoặc đi *lên* từ ô 9 đều trượt thẳng vào hố 5 với xác suất $1/3$, trong khi lệnh đi *xuống* có rủi ro rơi hố trong một bước bằng $0$ và đáp xuống các ô an toàn 8, 13 hoặc 10.

<!--en:e0662bdd-->
3. Bộ tối ưu sẽ khai thác kẽ hở đặc tả bằng cách luôn xuất ra câu trả lời nước đôi *"one of 4, 12, 64 or 81"* cho mọi prompt, thu trọn $1.0$ điểm mà không hề giải phép toán.
