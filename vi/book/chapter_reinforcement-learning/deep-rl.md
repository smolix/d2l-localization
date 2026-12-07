<!--en:5394ee7a-->
# Xấp xỉ hàm trong học tăng cường

<!--en:8f944e82-->
Ngoại trừ các bộ hoạch định của :numref:`sec_optimal_control` vốn làm việc trực tiếp từ phương trình chuyển động đã biết, mọi đại lượng mà chúng ta học từ đầu chương đến giờ đều nằm trong bảng: mười sáu hàng cho các ô trên mặt hồ, một hàng cho mỗi prompt trong tác vụ bộ kiểm chứng. Giờ hãy hình dung một chiếc xe trượt giữ thăng bằng cho một thanh sào gắn bản lề phía trên nó. Trạng thái của hệ gồm bốn số thực – vị trí và vận tốc của xe cùng góc nghiêng và vận tốc góc của thanh sào – và trong cả nghìn lượt tương tác, tác nhân sẽ không bao giờ bắt gặp đúng cùng bộ bốn con số ấy lặp lại lần thứ hai. Một bảng tra trên không gian trạng thái như vậy sẽ cần thêm một hàng mới cho mỗi lần ghé thăm, và những gì học được ở lần này chẳng nói lên điều gì cho lần kế tiếp. Thứ ta cần là một hàm gán giá trị tương tự cho các trạng thái tương tự, để kinh nghiệm mà tác nhân học được khi thanh sào nghiêng sang trái ở một tốc độ có thể chuyển giao sang khoảnh khắc nó nghiêng sang trái ở một tốc độ hơi khác.

<!--en:dd86ee45-->
Bài toán này đã có tuổi đời ngang với chính lĩnh vực học tăng cường. Bellman đặt tên cho sự bùng nổ kích thước bảng theo số biến trạng thái là *lời nguyền số chiều* :cite:`BellmanDPBook`, và ngay từ năm 1959, chương trình chơi cờ đam của Arthur Samuel đã chấm điểm thế cờ bằng tổng có trọng số của các đặc trưng thay vì tra bảng :cite:`Samuel.1959`. Việc thay thế bảng tra bằng một hàm có tham số được gọi là *xấp xỉ hàm*. Khi dùng mạng nơ-ron làm hàm xấp xỉ, hướng tiếp cận này đã đưa học tăng cường chinh phục cờ backgammon :cite:`Tesauro.1995`, các trò chơi Atari :cite:`mnih2015human` và cờ vây :cite:`Silver.Huang.Maddison.ea.2016`.

<!--en:c7c4d3c3-->
Đối với các phương pháp gradient chính sách, bước chuyển này rất ngắn gọn bởi không có chỗ nào trong các biến đổi của :numref:`sec_policygradient` và :numref:`sec_baselines` đòi hỏi cấu trúc bảng. REINFORCE chỉ cần hàm điểm $\nabla_\theta \log \pi_\theta(a \mid s)$, và mạng nơ-ron cung cấp đại lượng đó thuận tiện chẳng kém gì một hàng trong bảng. Điều thay đổi nằm ở chỗ một bước cập nhật giờ đây làm dịch chuyển ước lượng tại mọi trạng thái cùng lúc. Sự chia sẻ tham số này giúp việc học trên trạng thái liên tục trở nên khả thi, nhưng đồng thời cũng mở ra một con đường mới khiến quá trình học có thể chệch hướng. Chúng ta sẽ thực hiện bước chuyển này trên hai tác vụ điều khiển nhỏ – xe đẩy giữ thanh sào và con lắc dẫn động bằng mômen xoắn liên tục – đo lường phạm vi lan tỏa của một bước cập nhật, và khép lại bằng những giới hạn mà tác nhân thu được vẫn chưa vượt qua được.

<!--en:06e49a03-->
## Mạng nơ-ron thay thế bảng tra

<!--en:a29f3fcd-->
Các bảng tra ở những mục trước trở thành mạng nơ-ron tại hai vị trí: chính sách hành động và ước lượng giá trị đóng vai trò mức cơ sở. Trước khi viết mã cho hai mạng này, hãy nhìn lại bảng tra dưới một dạng biểu diễn mà mạng nơ-ron mở rộng trực tiếp.

<!--en:76bf5dfc-->
### Bảng tra dưới góc nhìn mạng tuyến tính trên trạng thái one-hot

<!--en:1dc26328-->
Phương thức `Policy.tabular` của :numref:`sec_imitation` lưu các mức ưu tiên trong một bảng embedding $\theta$ cỡ $16 \times 4$, và mức ưu tiên tại trạng thái $s$ chính là hàng $s$ của bảng đó. Hàng $s$ bằng $\theta^\top \mathbf{e}_s$, với $\mathbf{e}_s$ là vector one-hot của trạng thái $s$. Như vậy, một bảng tra thực chất là một mạng tuyến tính có đặc trưng đầu vào là các vector one-hot cố định. Giải pháp kinh điển cho trạng thái liên tục cũng mang đúng hình thức ấy: chia không gian trạng thái thành các ô hộp và đặt $\mathbf{e}_s$ là vector one-hot của ô hộp chứa $s$. Một bộ điều khiển học sớm cho bài toán xe và thanh sào dưới đây đã dùng 162 ô hộp như thế, được phân hoạch thủ công :cite:`Barto.Sutton.Anderson.1983`. Một mạng có một tầng ẩn giữ nguyên cấu trúc này nhưng thay các đặc trưng cố định bằng đặc trưng học được: mức ưu tiên trở thành $\mathbf{W}_2 \tanh(\mathbf{W}_1 \mathbf{s} + \mathbf{b}_1) + \mathbf{b}_2$, trong đó $\mathbf{s}$ giờ đây là chính vector quan sát nhận giá trị thực.

<!--en:03a78045-->
Hai dạng biểu diễn khác nhau ở tác động của một bước cập nhật đơn lẻ. Xét ước lượng giá trị $\hat{V}_w$ có tham số $w$ và một bước gradient cỡ $\eta_V$ trên hàm mất mát $\frac{1}{2}\big(y - \hat{V}_w(s_0)\big)^2$ nhằm kéo ước lượng tại một trạng thái duy nhất $s_0$ về phía mục tiêu $y$. Tính đến bậc nhất theo $\eta_V$, ước lượng tại trạng thái $s$ bất kỳ thay đổi một lượng bằng

<!--en:466175a3-->
Như vậy, mức thay đổi tại $s$ bằng mức thay đổi được yêu cầu tại $s_0$ nhân với độ chồng lấp giữa gradient tại hai trạng thái. Đối với bảng tra, $\nabla_w \hat{V}(s) = \mathbf{e}_s$, nên $k(s, s_0)$ bằng $1$ khi $s = s_0$ và bằng $0$ ở mọi nơi khác: một bước gradient tại một trạng thái giữ nguyên hoàn toàn mọi mục còn lại. (Adam – bộ tối ưu mặc định của `Policy` – vẫn có thể làm xê dịch một mục có gradient bằng không trong batch hiện tại thông qua động lượng đã lưu, nên khẳng định này phát biểu cho bản thân gradient chứ không phải cho mọi bước tối ưu hóa.) Đối với mạng nơ-ron, $k$ là một hàm trơn của cặp trạng thái, được gọi là *hạt nhân tiếp tuyến* (tangent kernel) của mạng :cite:`Jacot.Gabriel.Hongler.2018`. Khi đó một bước cập nhật tại $s_0$ sẽ kéo ước lượng ở các trạng thái lân cận dịch chuyển theo. Bài tập :exref:`ex_deep-rl-tangent-kernel` suy ra :eqref:`eq_deeprl_kernel`, còn :numref:`subsec_deeprl_coupling` đo trực tiếp hình dạng của $k$ trên mạng mà chúng ta huấn luyện.

<!--en:52713464-->
### Mạng chính sách và mạng giá trị

<!--en:c152d744-->
Lớp chứa `Policy` của :numref:`sec_imitation` nắm giữ mạng chính sách cùng bộ tối ưu của nó. Trong :numref:`sec_baselines`, mức cơ sở học được là một bảng NumPy tách rời: sau mỗi batch, nó dịch chuyển $\hat{V}(s_t)$ một bước $\eta_V$ về phía tổng phần thưởng còn lại $\hat{G}_t$ quan sát được tại mọi trạng thái ghé thăm. Ở đây, mức cơ sở cũng trở thành một mạng nơ-ron và được đưa vào chung trong lớp chứa. Lớp `ActorCritic` kế thừa `Policy` và bổ sung mô-đun giá trị `value` kèm bộ tối ưu Adam riêng `opt_v`. Phương thức `V` trả về giá trị dưới dạng mảng của framework – dạng mà hàm mất mát lấy đạo hàm qua được – còn `value_np` nhận và trả về mảng NumPy giống các phương thức giao tiếp biên của `Policy`. Tên gọi này phản ánh hai thành phần của nó: chính sách thường được gọi là *actor* còn ước lượng giá trị được gọi là *critic*. Hàm khởi tạo `tabular` dựng cả hai dưới dạng bảng khởi tạo bằng không, nhờ đó bảng tra có thể thay thế cho bất kỳ mạng nào như trong phép đo ở cuối mục này:

<!--en:47345a73-->
Hàm khởi tạo `mlp` cung cấp các mạng nơ-ron thay cho bảng tra, mỗi mạng được dựng bởi `tanh_mlp`: một mạng chính sách có `obs_dim` đầu vào và một mức ưu tiên cho mỗi hành động, cùng một mạng giá trị có cùng kiến trúc nhưng chỉ gồm một đầu ra. Mỗi mạng có một tầng ẩn gồm 64 đơn vị – độ rộng phổ biến cho các tác vụ nhỏ cỡ này – đi kèm hàm kích hoạt tanh, vốn được một nghiên cứu quy mô lớn về các phương pháp theo chính sách xác nhận là hoạt động tốt nhất cho mạng chính sách :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`. Phép softmax của :numref:`sec_policygradient`, $\pi_\theta(a \mid s) \propto \exp(\textrm{preference}_a)$, tác động lên đầu ra của mạng y hệt như trên một hàng của bảng. Hàm điểm giờ đây đi xuyên qua cả tầng ẩn, và vi phân tự động thực hiện phần quy tắc dây chuyền tăng thêm đó:

<!--en:0e0ccd61-->
Các tầng mạng là `d2l.Linear` (:numref:`sec_multihead-attention`), một lớp `nnx.Linear` có trọng số và hệ số điều chỉnh được rút từ phân phối đều trên $[-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}}]$ với $n_\textrm{in}$ đầu vào. Mặc định của Flax rút trọng số theo phân phối chuẩn LeCun có độ trải rộng lớn hơn khoảng 1.7 lần và đặt hệ số điều chỉnh bằng không. Chúng ta dùng cách khởi tạo đều cho mọi mạng trong chương này và chương tiếp theo vì nó huấn luyện các mạng nhỏ này ổn định hơn. Trong thuật toán DQN của :numref:`sec_dqn`, khi chạy 50 hạt giống cho mỗi cách khởi tạo, khởi tạo đều giải được CartPole ở khoảng hai phần ba số lượt chạy trong khi mặc định của Flax chỉ giải được khoảng một phần tư.

<!--en:6b74d3f9-->
### Hồi quy giá trị

<!--en:3566cc3e-->
Đối với bảng tra, phép cập nhật mức cơ sở học được chỉ dịch chuyển một mục về phía một mục tiêu quan sát được. Đối với mạng nơ-ron, phép tương ứng là hồi quy: thực hiện nhiều bước tối ưu trên sai số bình phương trung bình giữa $\hat{V}(s_t)$ và các mục tiêu của toàn bộ batch. Hàm `fit_value` thực hiện `num_steps` bước như vậy hướng tới một vector mục tiêu cố định trên mạng giá trị `ac.value` của đối tượng `ActorCritic` ở trên.

<!--en:6b1f5327-->
Mức cơ sở cần bao nhiêu bước cập nhật trên mỗi batch? Các mục tiêu là lợi tức chiết khấu có độ lớn cỡ $100$ ở cả hai tác vụ bên dưới, trong khi mỗi bước Adam chỉ dịch chuyển từng tham số một lượng xấp xỉ tốc độ học $0.01$. Nếu chỉ chạy một bước mỗi batch, mức cơ sở sẽ tụt lại phía sau các mục tiêu của nó. Trên tác vụ con lắc bên dưới, tỷ lệ phương sai của mục tiêu được mức cơ sở giải thích, $1 - \textrm{Var}(\hat{G} - \hat{V}) / \textrm{Var}(\hat{G})$, khi ấy chỉ leo lên mức từ $0.4$ đến $0.8$ vào cuối lượt chạy ở đa số hạt giống, và còn thấp hơn ở một số hạt giống khác. Phần còn lại trong trọng số $\hat{G}_t - \hat{V}(s_t)$ chính là nhiễu mà một mức cơ sở tốt lẽ ra đã loại bỏ. Bốn mươi bước mỗi batch nâng tỷ lệ này lên khoảng $0.99$, và bốn mươi cũng là con số mà vòng lặp huấn luyện bên dưới sử dụng.

<!--en:78c2f05f-->
Phương thức `value_np` chạy mạng giá trị qua `d2l.forward_np`, còn `fit_value` chạy lượt tính đã biên dịch `_value_pass` trên batch được đệm tới độ dài khung bằng `d2l.padded` giống như `policy_step`; mặt nạ giúp giới hạn hàm mất mát chỉ tính trên các hàng dữ liệu thực. Các hàm phụ trợ này nằm trong :numref:`sec_utils`.

<!--en:0bcc09ba-->
### Giới hạn thời gian

<!--en:28234f9a-->
Cả hai tác vụ của mục này đều dừng lượt tương tác theo đồng hồ đếm bước: CartPole dừng sau 500 bước, Pendulum dừng sau 200 bước. :numref:`sec_mdp` đã chỉ rõ hệ quả: tổng phần thưởng của một lượt tương tác bị cắt bởi giới hạn thời gian không phải là lợi tức thực của nó, bởi quá trình lẽ ra vẫn còn tiếp diễn. Tổng phần thưởng còn lại lại coi điểm cắt đó là kết thúc thật. Xét một lượt CartPole giữ thăng bằng thanh sào cho tới tận giới hạn thời gian. Khi tiến sát điểm cắt, tổng phần thưởng còn lại của nó co dần về $1$, trong khi mạng giá trị nhìn thấy một thanh sào đang thăng bằng giống hệt mọi thời điểm khác nên vẫn dự đoán xấp xỉ mức dành cho các trạng thái thẳng đứng ở đầu lượt. Khi ấy các trọng số $\hat{G}_t - \hat{V}(s_t)$ ở những bước cuối trở nên âm nặng, khiến phép cập nhật ép giảm chính những hành động đã giữ cho thanh sào đứng vững. Cụ thể, lấy $\gamma = 0.99$, $T = 500$ và một mạng giá trị dự đoán $1/(1-\gamma) = 100$ – giá trị của việc giữ thăng bằng mãi mãi. Tại $t = 490$, tổng phần thưởng còn lại chỉ là $\hat{G}_t = (1 - 0.99^{10})/0.01 \approx 9.6$, dẫn tới trọng số xấp xỉ $-90$. Bài tập :exref:`ex_deep-rl-time-limit` tính các trọng số này dọc suốt toàn bộ lượt tương tác.

<!--en:0037fd5a-->
Phép hiệu chỉnh cộng bù lại giá trị của phần tương lai bị nhát cắt che khuất :cite:`Pardo.Tavakoli.Levdik.ea.2018`. Cách làm này coi giới hạn thời gian là một tiện ích huấn luyện chứ không phải một phần bản chất của tác vụ; nếu giới hạn thời gian thực sự thuộc về tác vụ, thời gian còn lại phải được đưa vào vector trạng thái (:numref:`sec_mdp`). Giả sử một lượt tương tác gồm các bước $t = 0, \ldots, T-1$, gọi $s_T$ là trạng thái mà hành động cuối cùng đi tới, và đặt $\mathrm{term} \in \{0, 1\}$ ghi nhận liệu trạng thái đó có phải trạng thái kết thúc thật sự hay không. Khi đó mục tiêu tại bước $t$ trở thành

<!--en:ba2d4847-->
Đối với một lượt kết thúc thật sự, không có gì được cộng thêm. Đối với một lượt bị cắt ngang do hết giờ, mọi bước đều nhận thêm giá trị chiết khấu của trạng thái tại thời điểm ngừng ghi nhận, như thể lượt tương tác vẫn tiếp diễn từ đó. Tại bước $t = 490$ nêu trên, phép hiệu chỉnh cộng thêm $0.99^{10} \cdot 100 \approx 90.4$, nhờ vậy $y_t \approx 100$ và trọng số quay về xấp xỉ $0$. Cấu trúc `Batch` của :numref:`sec_policygradient` đã ghi sẵn mọi thông tin cần thiết: `next_obs` lưu $s_{t+1}$ cho mọi bước, còn `term` chỉ ghi nhận sự kết thúc thật chứ không bao giờ bật khi bị cắt ngang theo đúng quy tắc của :numref:`sec_mdp`. Hàm `truncation_bootstrap` dựng một vector bằng không ở mọi nơi trừ bước cuối cùng của mỗi lượt tương tác – nơi nó mang giá trị $\gamma (1 - \mathrm{term}) \hat{V}(s_T)$ – rồi chạy phép quét ngược $x_t + \gamma x_{t+1} + \gamma^2 x_{t+2} + \cdots$ của :numref:`sec_baselines` trên vector đó để truyền giá trị ấy ngược về mọi bước sớm hơn với thừa số $\gamma^{T-t}$:

<!--en:deb6ec62-->
## REINFORCE trên CartPole

<!--en:2d937d47-->
Khi mạng chính sách, mạng giá trị và các mục tiêu đã sẵn sàng, chúng ta lắp ghép vòng lặp huấn luyện và chạy thử trên bài toán xe đẩy giữ thanh sào.

<!--en:b53114de-->
### Vòng lặp huấn luyện

<!--en:f4943bca-->
Hàm `train_reinforce` thực hiện REINFORCE có mức cơ sở học được cho bất kỳ đối tượng chính sách nào: `make_agent(seed)` khởi tạo tác nhân còn `env_name` chỉ định tên môi trường. Mỗi lần cập nhật thu thập tám lượt tương tác bằng `rollout`, tính các mục tiêu $y_t$, thực hiện một bước cập nhật chính sách với các trọng số tính từ $y_t - \hat{V}(s_t)$, rồi khớp $\hat{V}$ với các mục tiêu qua bốn mươi bước hồi quy. Ngoài việc dùng mạng nơ-ron, có bốn điểm khác biệt so với các lượt chạy mức cơ sở học được của :numref:`sec_baselines`. Bộ tối ưu là Adam – bộ tối ưu thuộc sở hữu của mỗi `Policy` – thay vì SGD thuần túy. Các trọng số đi qua `d2l.standardize`, tức trừ trung bình batch và chia cho độ lệch chuẩn của batch. Mức cơ sở được khớp bằng hồi quy thay vì cập nhật từng mục rời rạc. Các lượt tương tác bị cắt ngang do hết giờ được bù giá trị dự đoán.

<!--en:cc0a37c0-->
Dưới Adam, việc chia mọi trọng số cho cùng một số dương hầu như không làm thay đổi bước đi, bởi Adam tự chia từng tọa độ cho ước lượng trượt của tỷ lệ riêng của tọa độ đó (bài tập :exref:`ex_deep-rl-normalization-adam` làm rõ tính chất này). Dẫu vậy, bước chuẩn hóa vẫn đảm nhận hai vai trò. Phần quy tâm của nó đóng vai trò một mức cơ sở thứ hai được tính ngay từ chính batch hiện tại. Phần phép chia giữ cho thang độ lớn của các trọng số ổn định trong khi lợi tức tăng dần suốt lượt chạy – một sự trôi tỷ lệ mà trung bình suy giảm chậm của Adam chỉ bám theo được với độ trễ.

<!--en:e5d3005c-->
Phép cập nhật thu được không phải là gradient của hàm mục tiêu $J(\theta)$. Với $N$ bước trong batch và các trọng số đã chuẩn hóa $\tilde{w}_t$, bước cập nhật chính sách đi theo

<!--en:69cecd9b-->
Có bốn yếu tố tách $\hat{g}$ rời khỏi $\nabla_\theta J$. Thừa số $\gamma^t$ bị lược bỏ nên hàm điểm ở bước muộn được tính nặng ngang bước sớm; đây là bộ ước lượng tổng phần thưởng còn lại của :numref:`sec_baselines`, vốn nhìn chung không phải là gradient của bất kỳ hàm mục tiêu nào :cite:`Nota.Thomas.2020`. Các mục tiêu $y_t$ của một lượt tương tác bị cắt ngang có chứa $\hat{V}(s_T)$, nên sai số của critic tại điểm cắt đi vào trọng số dưới dạng độ chệch. Phép quy tâm dùng trung bình của chính batch đó, phụ thuộc yếu vào các hành động được lấy mẫu. Phép chia cho $N$ và cho độ lệch chuẩn của batch co giãn mỗi batch theo dữ liệu riêng của nó, rồi sau đó Adam thực hiện một bước có kích thước xấp xỉ cố định. Không có định lý xấp xỉ ngẫu nhiên nào áp dụng trực tiếp cho tổ hợp này, nên bằng chứng cho thấy vòng lặp hoạt động tốt đến từ thực nghiệm chứ không phải từ một chứng minh hội tụ.

<!--en:34634cf1-->
### CartPole

<!--en:5c1537e2-->
CartPole là bài toán giữ thăng bằng thanh sào kinh điển :cite:`Barto.Sutton.Anderson.1983`. Trạng thái của nó là bộ bốn số thực nêu ở đầu mục, và hai hành động của nó đẩy xe sang trái hoặc sang phải. Mỗi bước giữ được thanh sào chưa đổ nhận phần thưởng $1$. Lượt tương tác kết thúc khi thanh sào nghiêng quá giới hạn hoặc xe trượt ra khỏi đường ray, và bị cắt ngang sau 500 bước, nên lợi tức cao nhất có thể đạt được là 500. So với các lượt chạy trên mặt hồ, có ba thiết lập thay đổi: hàm khởi tạo là `ActorCritic.mlp(4, 2)` thay cho `Policy.tabular(16, 4)`, môi trường là `'CartPole-v1'`, và hệ số chiết khấu là $0.99$, nâng tầm nhìn hiệu dụng $1/(1-\gamma)$ của :numref:`sec_mdp` từ 20 lên 100 bước. Hàm `d2l.run_seeds` (:numref:`sec_utils`) chạy hàm sinh huấn luyện một lần cho mỗi hạt giống rồi xếp chồng các kết quả thu được. Chúng ta huấn luyện ba hạt giống trong 60 lần cập nhật:

<!--en:122ace41-->
Chính sách chưa huấn luyện giữ thăng bằng thanh sào được khoảng 20 bước. Trung bình batch của cả ba hạt giống đều chạm trần 500 bước vào khoảng lần cập nhật thứ 50 và phần lớn duy trì ở mức đó, dù thỉnh thoảng vẫn có batch đơn lẻ tụt xuống thấp hơn. Trên tác vụ này, phép hiệu chỉnh giới hạn thời gian hầu như không làm thay đổi lợi tức trung bình trong các lượt chạy của chúng ta vì chỉ những lượt đã thành công mới bị cắt ngang, nhưng nếu bỏ hiệu chỉnh đó thì chính sách rời khỏi mức trần thường xuyên hơn ở giai đoạn cuối lượt chạy.

<!--en:22320d69-->
### Hàm mất mát đại diện

<!--en:851c7442-->
Hàm `train_reinforce` trả thêm một con số thứ hai ở mỗi lần cập nhật: giá trị `L` của hàm mất mát đại diện (surrogate loss) mà `policy_step` cực tiểu hóa (:numref:`sec_policygradient`). Các framework học sâu biểu diễn phép cập nhật thông qua hàm mất mát vô hướng, nên thay vì lắp ráp tường minh $\hat{g}$, `policy_step` cực tiểu hóa

<!--en:71085d95-->
với các trọng số $\tilde{w}_t$ được giữ cố định. Chúng đi vào dưới dạng mảng NumPy và không mang đồ thị tính toán gradient. Gradient của $L$ là $-\hat{g}$, nên một bước hạ gradient trên $L$ chính là một bước tiến theo hướng $\hat{g}$. Tuy nhiên, bản thân giá trị của $L$ không hề ước lượng chất lượng vận hành của chính sách. Đại lượng $L$ được dựng lên chỉ để có đạo hàm đúng tại bộ tham số hiện tại chứ không mang ý nghĩa nào khác, vì thế việc $L$ giảm xuống không nhất thiết đồng nghĩa với lợi tức tăng lên. Các lượt chạy CartPole đã ghi lại cả hai đại lượng:

<!--en:4e34fe16-->
Trong khi lợi tức tăng từ 20 lên 500, giá trị $L$ vẫn luôn nhỏ – độ lớn dưới $0.1$ – và mang dấu âm ở hầu hết mọi lần cập nhật sau lần đầu tiên. Vì các trọng số chuẩn hóa có trung bình bằng không và độ phân tán đơn vị, $L$ bằng âm tích của độ lệch chuẩn các log-xác suất trong batch với hệ số tương quan giữa chúng và trọng số (bài tập :exref:`ex_deep-rl-surrogate-value`). Nó nhận giá trị âm khi những hành động có trọng số dương vốn đã có xác suất cao hơn trung bình, và độ lớn của nó không nói lên điều gì về lợi tức. Để theo dõi quá trình huấn luyện, hãy quan sát lợi tức cùng các đại lượng mô tả bản thân bước cập nhật, chẳng hạn chính sách đã dịch chuyển đi bao xa.

<!--en:2131d126-->
## Hành động liên tục

<!--en:676b92e7-->
Phép softmax đòi hỏi một danh sách hữu hạn các hành động. Trong khi đó, nhiều bài toán điều khiển lại có hành động nhận giá trị thực như mômen xoắn hay góc đánh lái. Biến đổi hàm điểm của :numref:`sec_policygradient` chưa bao giờ dùng tới tính hữu hạn của tập hành động; nó chỉ cần $\log \pi_\theta(a \mid s)$ khả vi theo $\theta$. Vì vậy, một chính sách có hàm mật độ trên không gian hành động thực thỏa mãn tính chất đó hoàn toàn có thể được huấn luyện bằng chính vòng lặp trên.

<!--en:43196153-->
### Chính sách Gauss

<!--en:87ab5d6d-->
Chúng ta quay lại bài toán con lắc của :numref:`sec_optimal_control` (`Pendulum-v1`). Một con lắc treo trên trục quay có gắn động cơ, với hành động là mômen xoắn $u \in [-2, 2]$. Ta ký hiệu $\vartheta$ là góc lệch của con lắc so với phương thẳng đứng hướng lên, dành $\theta$ cho tham số chính sách. Các bộ hoạch định của :numref:`sec_optimal_control` biết rõ phương trình chuyển động và lấy đạo hàm trực tiếp qua chúng. Tác nhân gradient chính sách thì hoàn toàn mù thông tin về động lực học: nó chỉ nhìn thấy vector quan sát $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ và ở mỗi bước nhận phần thưởng $-(\vartheta^2 + 0.1\,\dot{\vartheta}^2 + 0.001\,u^2)$ với $\vartheta$ được cuộn về đoạn $[-\pi, \pi]$, nên chi phí thấp nhất khi con lắc đứng yên ở vị trí cao nhất. Mỗi lượt tương tác bắt đầu ở một góc ngẫu nhiên và bị cắt ngang sau 200 bước. Một con lắc không được điều khiển thu về lợi tức gần $-1200$, còn một bộ điều khiển biết vung nó lên rồi giữ thăng bằng thu được khoảng $-200$ hoặc tốt hơn.

<!--en:2fba39b6-->
Chúng ta sử dụng chính sách Gauss $\pi_\theta(a \mid s) = \mathcal{N}\big(a; \mu_\theta(s), \sigma^2\big)$ có mạng nơ-ron sinh ra hành động trung bình. Lớp `GaussianHead` chính là mạng đó. Một *thân mạng* (trunk) tính các đặc trưng ẩn, mặc định là một tầng tanh; đối số `trunk` cho phép thay nó bằng bất kỳ mô-đun nào có `hidden` đầu ra. Một tầng tuyến tính ánh xạ đặc trưng sang trung bình $\mu_\theta(s)$; khi bật `zero_mean=True`, trọng số và hệ số điều chỉnh của tầng này khởi đầu bằng không – thiết lập được dùng trong các lượt chạy Pendulum bên dưới. Log độ lệch chuẩn $\log \sigma$ mặc định là một vector tham số học được dùng chung, nên $\sigma$ như nhau tại mọi trạng thái. Khi bật `state_std=True`, nó trở thành tầng tuyến tính thứ hai đặt trên đặc trưng và bị kẹp trong đoạn $[-5, 2]$ để $\sigma$ phụ thuộc vào trạng thái; bài tập :exref:`ex_deep-rl-gaussian-score` khai thác tùy chọn này. Vì $\log \sigma$ thuộc về mô-đun chính sách, bước cập nhật chính sách sẽ cập nhật nó đồng thời với trung bình:

<!--en:4ee9aec1-->
Lớp `GaussianPolicy` kế thừa `ActorCritic`, dựng một `GaussianHead` cùng một mạng giá trị bằng `tanh_mlp` giống như ở `mlp`, và ghi đè ba phương thức phụ thuộc vào phân phối là `log_prob`, `act` và `act_greedy`. Các hàm `rollout`, `policy_step`, `fit_value` và `train_reinforce` chỉ giao tiếp qua giao diện này nên không cần sửa đổi gì:

<!--en:640c5393-->
Môi trường tự động kẹp mỗi mômen xoắn lấy mẫu vào đoạn $[-2, 2]$, nên `act` có thể trả trực tiếp mẫu Gauss chưa kẹp; `log_prob` chấm điểm mẫu chưa kẹp đó, và bài tập :exref:`ex_deep-rl-gaussian-score` chứng minh vì sao ước lượng vẫn không chệch. Phép cập nhật chỉ dùng `log_prob` thông qua gradient của nó, tức hàm điểm. Đặt $z = (a - \mu)/\sigma$, hàm điểm của phân phối Gauss là

<!--en:a6314f54-->
Khi trọng số dương, một mẫu nằm trên trung bình sẽ kéo $\mu$ tăng lên, một mẫu nằm xa trung bình về bất kỳ phía nào sẽ kéo $\sigma$ tăng lên, còn một mẫu nằm sát trung bình sẽ kéo $\sigma$ giảm xuống. Chúng ta đối chiếu `log_prob` với công thức mật độ Gauss và đối chiếu gradient của nó với hai công thức trên tại $\sigma = 0.5$ trên năm trạng thái và hành động ngẫu nhiên. Hệ số điều chỉnh của tầng trung bình đi vào $\mu$ với đạo hàm bằng $1$, nên gradient của nó chính là tổng hàm điểm theo $\mu$ qua năm mẫu:

<!--en:84a7ab02-->
Cả ba phép kiểm tra đều in ra `True`: `log_prob` tính đúng mật độ Gauss, và gradient của nó chính là hàm điểm mà phép cập nhật sử dụng.

<!--en:658f23b4-->
### Pendulum

<!--en:8eedb550-->
Các đường cong báo cáo lợi tức 200 bước không chiết khấu, trong khi phép cập nhật lại chiết khấu với $\gamma = 0.95$, ứng với tầm nhìn hiệu dụng 20 bước. Hệ số chiết khấu ở đây là lựa chọn thiết kế của chúng ta chứ không phải một phần của tác vụ. Một mômen xoắn tác động mạnh tới vài chục bước kế tiếp hơn nhiều so với chi phí ở cả trăm bước sau đó, và tầm nhìn ngắn hơn tạo ra các mục tiêu có phương sai thấp hơn dù chấp nhận một chút độ chệch so với mục tiêu báo cáo; trong các thử nghiệm của chúng ta, $\gamma = 0.9$ cũng huấn luyện tốt tương đương.

<!--en:4fc59dea-->
Hàm `pendulum_agent` đặt trọng số và hệ số điều chỉnh của tầng trung bình bằng không (`zero_mean=True`) để mọi hạt giống đều xuất phát tại $\mu = 0$ với $\sigma = 1$, bất kể kết quả khởi tạo ngẫu nhiên ở các tầng khác. Nếu giá trị trung bình ban đầu nằm ngoài đoạn $[-2, 2]$, việc học sẽ bị tê liệt. Khi đó môi trường sẽ kẹp hầu như mọi mẫu về cùng một biên, phần thưởng không còn phụ thuộc vào mẫu nào được rút ra, và hàm điểm sẽ bị nhân với những trọng số không mang chút thông tin nào về hành động. Cách khởi tạo các tầng của chúng ta vốn đã giữ trung bình ban đầu nằm gọn trong biên, nhưng các cách khởi tạo có trọng số lớn hơn sẽ đẩy nó ra ngoài biên ở một số hạt giống và khiến các hạt giống đó chết kẹt. Khởi tạo tầng cuối của mạng chính sách với trọng số rất nhỏ hoặc bằng không là khuyến nghị tiêu chuẩn cho các phương pháp theo chính sách :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`. Chính sách trước hết phải học cách vung con lắc lên rồi mới giữ thăng bằng được, nên chúng ta huấn luyện qua 300 lần cập nhật, mỗi lần tám lượt tương tác:

<!--en:8d9cf864-->
Lợi tức khởi đầu gần mức $-1200$. Mọi lượt chạy đều học được cách vung con lắc lên và giữ thăng bằng. Trung bình trượt mười lần cập nhật vượt ngưỡng $-200$ sau khoảng 150 đến 300 lần cập nhật – tức sau vài trăm nghìn bước môi trường – và mức tốt nhất duy trì trong khoảng từ $-150$ đến $-200$. Các lần cập nhật về sau phần lớn neo quanh mức đó, dù đôi lúc một lượt chạy có thể tụt xuống vài trăm điểm trong vài bước cập nhật. Xuyên suốt quá trình chạy, $\sigma$ giảm xuống còn khoảng một nửa giá trị ban đầu, đúng theo chiều hướng mà bài tập :exref:`ex_deep-rl-gaussian-score` dự đoán khi tiến gần hành động tốt. Ở bài toán này, phép hiệu chỉnh giới hạn thời gian đóng vai trò quyết định: mọi lượt tương tác Pendulum đều bị cắt ngang do hết giờ, và nếu bỏ hiệu chỉnh đó thì chỉ khoảng một nửa số hạt giống trong thử nghiệm của chúng ta chạm được ngưỡng $-200$ với cùng ngân sách.

<!--en:c867eb8e-->
Vài trăm nghìn bước tương tác là cái giá trải nghiệm rất đắt cho một tác vụ nhỏ đến vậy. Mỗi batch gồm 1600 bước chỉ phục vụ đúng một lần cập nhật rồi bị vứt bỏ, và các trọng số được lấy từ toàn bộ lợi tức thay vì từ một ước lượng học được cho giá trị của từng hành động. Thuật toán actor-critic mềm (:numref:`sec_sac`) chạm ngưỡng $-200$ trên cùng tác vụ này chỉ trong khoảng 5000 đến 11 000 bước. Làm thế nào một phương pháp có thể khai thác nhiều thông tin hơn đến thế từ mỗi mẫu dữ liệu chính là câu hỏi mà :numref:`chap_deep_rl` sẽ giải quyết.

<!--en:abbb9e5f-->
### Gradient hàm điểm và gradient theo đường đi

<!--en:70f42736-->
Không gian hành động liên tục còn cho phép cách thứ hai để lấy đạo hàm phần thưởng kỳ vọng. Xét một trạng thái đơn lẻ, chính sách Gauss $a \sim \mathcal{N}(\mu, \sigma^2)$ và hàm phần thưởng khả vi đã biết $Q(a)$. Gradient của $\mathbb{E}[Q(a)]$ theo $\mu$ có hai dạng tương đương:

<!--en:4cc68995-->
Đẳng thức thứ nhất là đồng nhất thức hàm điểm được dùng xuyên suốt chương này. Đẳng thức thứ hai đặt $a = \mu + \sigma z$, chuyển $\mu$ từ phân phối sang bên trong hàm $Q$ rồi lấy đạo hàm xuyên qua mẫu ngẫu nhiên. Đây được gọi là gradient *theo đường đi* (pathwise) hay gradient tái tham số hóa :cite:`Kingma.Welling.2014`, và :numref:`fig_rl_score_vs_pathwise` minh họa luồng lan truyền gradient của từng bộ ước lượng. Khi $Q$ đã biết, cả hai đều không chệch. Ta so sánh mức nhiễu của chúng trên hàm $Q(a) = -(a - 1)^2$ tại $\mu = 0$ và $\sigma = 0.5$, nơi gradient chính xác bằng $2$:

<!--en:6f749ca1-->
Trung bình mẫu của cả hai đều xấp xỉ $2$. Tuy nhiên, phương sai một mẫu chính xác là $21.75$ đối với hàm điểm và chỉ $1.0$ đối với bộ ước lượng theo đường đi – chênh nhau khoảng hai mươi lần – và nếu cộng thêm hằng số $10$ vào $Q$ thì phương sai hàm điểm vọt lên tới $281.75$ vì $Q$ nhân trực tiếp với hàm điểm. Ngược lại, bộ ước lượng theo đường đi chỉ phụ thuộc vào $Q'$ nên việc cộng hằng số không làm nó suy suyển. Bài tập :exref:`ex_deep-rl-score-pathwise-variance` suy ra các công thức phương sai này; tỷ số giữa chúng phụ thuộc vào $Q$, vào $\sigma$ và vào độ dịch hằng số. Cái giá phải trả để có phương sai thấp hơn là phải tiếp cận được $Q$ như một hàm khả vi theo hành động. Trong thực tế, $Q$ là một mạng critic học được $Q_w$, và khi đó sai số ở đạo hàm theo hành động $\partial Q_w / \partial a$ sẽ đi thẳng vào gradient chính sách dưới dạng độ chệch.

<!--en:ac056aef-->
![Hai bộ ước lượng cho cùng một gradient. (a) Bộ ước lượng hàm điểm chỉ tương tác với môi trường thông qua phần thưởng trả về, nên bản thân môi trường không cần khả vi. (b) Bộ ước lượng theo đường đi viết mẫu hành động dưới dạng $a = \mu_\theta(s) + \sigma_\theta z$, ở đây với một tham số học được duy nhất $\sigma_\theta$, rồi lấy đạo hàm xuyên qua $\partial Q_w / \partial a$ và $\partial a / \partial \theta$. Mạng critic $Q_w$ bắt buộc phải khả vi theo hành động. Nó có thể được huấn luyện bằng hồi quy trên dữ liệu phát lại, và sai số của nó trong $\partial Q_w / \partial a$ sẽ trở thành độ chệch của gradient.](../img/mdl-rl-score-vs-pathwise.svg)

<!--en:793da22d-->
Dạng gradient theo đường đi cũng là chìa khóa giúp điều khiển liên tục tránh được bài toán cực đại hóa trên tập hành động. Một phương pháp dựa trên giá trị hành động bằng cách tính $\max_a Q(s, a)$ – chỉ là phép tra cứu giữa bốn hành động trên mặt hồ nhưng lại trở thành một bài toán tối ưu hóa trên $a \in \mathbb{R}^d$ ở mỗi bước thời gian. Thay vào đó, phương pháp gradient chính sách tất định huấn luyện một mạng actor xuất trực tiếp hành động có giá trị cao bằng cách lần theo $\partial Q_w / \partial a$ xuyên qua mạng critic học được :cite:`Silver.Lever.Heess.ea.2014`.

<!--en:500cbf8b-->
## Khái quát hóa qua các trạng thái

<!--en:99aeec88-->
Phần mở đầu đã đặt ra nhu cầu về một hàm gán giá trị tương tự cho các trạng thái tương tự. :eqref:`eq_deeprl_kernel` cho biết một bước cập nhật gradient lan tỏa qua các trạng thái theo hạt nhân $k$. Bây giờ chúng ta đo trực tiếp mức lan tỏa đó trên một mạng giá trị vừa khởi tạo có cùng cấu trúc với mạng đã huấn luyện CartPole.

<!--en:d63ba7fb-->
### Phép thăm dò độ liên kết trạng thái

<!--en:fb4097c1-->
Phép thăm dò nâng $\hat{V}$ tại một trạng thái trong số 256 trạng thái ngẫu nhiên thuộc $[-1, 1]^4$ bằng một bước gradient hướng tới mục tiêu cao hơn ước lượng hiện tại một đơn vị, rồi ghi lại mức thay đổi trên toàn bộ 256 trạng thái. Sau đó nó lặp lại đúng thao tác này cho một bảng tra gồm mười sáu mục. Mỗi phép thăm dò thay bộ tối ưu Adam `opt_v` bằng SGD thuần túy (`d2l.plain_sgd`, :numref:`sec_utils`) để bước cập nhật tuân theo đúng :eqref:`eq_deeprl_kernel`; nếu dùng Adam thì từng tham số sẽ bị co giãn theo tỷ lệ trượt riêng. Hàm `fit_value` cực tiểu hóa sai số bình phương trung bình – vốn có gradient gấp đôi một nửa bình phương sai số – nên cỡ bước $0.25$ của bảng tra làm dịch chuyển mục được tác động thêm $0.5$. Ô mã sắp xếp 255 điểm thăm dò còn lại theo khoảng cách tới trạng thái vừa được đẩy lên:

<!--en:77095610-->
Trạng thái được đẩy tăng lên, và mười điểm thăm dò gần nó nhất cũng tăng gần bằng mức đó – đạt hơn 80 phần trăm độ biến thiên của nó. Mức thay đổi giảm dần theo khoảng cách, và ở những điểm thăm dò xa nhất thì tiến sát không hoặc hơi âm: một số điểm dịch chuyển theo chiều ngược lại. Trong khi đó, bảng tra dịch chuyển mục được tác động đúng $+0.50$ và giữ nguyên tuyệt đối mọi mục khác. Các điểm xa nhất tụt xuống bao nhiêu và có bao nhiêu điểm đi xuống phụ thuộc vào lần khởi tạo ngẫu nhiên của mạng, nhưng hình dạng chung thì không đổi. :numref:`fig_rl_table_vs_network` minh họa sự tương phản tương tự trên không gian trạng thái một chiều.

<!--en:1529d9e0-->
![Phạm vi tác động của một lần cập nhật giá trị. Một ước lượng giá trị trên trạng thái một chiều được khớp dưới dạng bảng tra mười sáu mục và dưới dạng mạng nơ-ron gồm 64 đơn vị tanh; mỗi mô hình thực hiện một bước gradient hướng tới mục tiêu cao hơn ước lượng hiện tại một đơn vị tại trạng thái đánh dấu $x_0$, với cỡ bước $\eta_V$ được chọn sao cho giá trị tại $x_0$ tăng thêm $+0.50$. (a) Bảng tra chỉ dịch chuyển duy nhất một mục và giữ nguyên phần còn lại. (b) Mạng nơ-ron làm dịch chuyển toàn bộ đường cong vì ước lượng ở mọi trạng thái đều dùng chung tham số với ước lượng của $x_0$. (c) Đặt hai mức biến thiên cạnh nhau. Tính đến bậc nhất, độ thay đổi của mạng đối với mục tiêu $y$ là $\eta_V\,\big(y - \hat{V}(x_0)\big)\,k(x, x_0)$, trong đó $k$ là tích vô hướng giữa hai gradient theo tham số tại $x$ và $x_0$: tạo thành một gò dương quanh $x_0$ rồi đổi sang âm khi vượt quá $x \approx 0.7$ và chạm mức $-0.20$ ở đầu xa.](../img/mdl-rl-table-vs-network.svg)

<!--en:f9d95612-->
Gò nhô dương chính là sự khái quát hóa: trải nghiệm tại một trạng thái cung cấp thông tin cho ước lượng ở những trạng thái giống nó, nhờ vậy mạng nơ-ron học được CartPole mà không cần phân hoạch thủ công không gian trạng thái. Vùng âm ở xa chính là sự giao thoa gây nhiễu: việc khớp một vùng của không gian trạng thái làm xê dịch ước lượng ở những vùng không hề xuất hiện trong batch. Một chính sách CartPole giữ thăng bằng giỏi chỉ thu thập các batch gồm những trạng thái gần như thẳng đứng, và việc khớp chúng lại làm dịch chuyển ước lượng tại những góc nghiêng lớn mà batch không bao giờ ghé qua (bài tập :exref:`ex_deep-rl-tangent-kernel` khảo sát chi tiết hiện tượng này). Những dịch chuyển ngoài ý muốn đó có thể khiến đường cong huấn luyện sụt giảm ngay cả khi mỗi lần cập nhật vẫn khớp rất tốt batch dữ liệu của riêng nó.

<!--en:11872edd-->
### Những giới hạn của tác nhân Monte Carlo

<!--en:650e4767-->
Mạng giá trị trong mục này được khớp trực tiếp với các lợi tức quan sát được, ngoại trừ tại điểm cắt giới hạn thời gian nơi mục tiêu có chứa ước lượng $\hat{V}(s_T)$ của chính nó. Cách xa điểm cắt đó, việc khớp mạng đơn thuần là hồi quy thông thường. Các phương pháp sử dụng *ước lượng từ dự đoán kế tiếp* (bootstrap) ở mọi bước – tức đưa ước lượng tại trạng thái kế tiếp vào mọi mục tiêu – đánh mất tính chất này. Mục tiêu của chúng dịch chuyển sau mỗi bước cập nhật, phép cập nhật không còn là gradient của một hàm mục tiêu cố định nữa, và khi kết hợp với bộ xấp xỉ phi tuyến hoặc dữ liệu thu từ chính sách khác thì quá trình lặp hoàn toàn có thể phân kỳ :cite:`Tsitsiklis.VanRoy.1997`.

<!--en:cf70873e-->
Đến đây, chúng ta đã huấn luyện được mạng chính sách trên cả trạng thái liên tục lẫn hành động liên tục bằng bộ ước lượng REINFORCE, mức cơ sở học được và phép hiệu chỉnh giới hạn thời gian. Tuy nhiên, tác nhân này vẫn còn ba giới hạn lớn. Nó phải chờ mọi lượt tương tác kết thúc mới học được vì mục tiêu là lợi tức toàn phần; :numref:`sec_actorcritic` dùng ước lượng từ dự đoán kế tiếp để học sớm hơn. Nó chỉ dùng mỗi batch cho đúng một bước cập nhật rồi vứt bỏ; :numref:`sec_ppo` tái sử dụng một batch cho vài bước có kiểm soát, còn :numref:`sec_dqn` phát lại các chuyển trạng thái cũ. Và nó không giới hạn mức độ dịch chuyển của chính sách trong một bước cập nhật, dù một bước nhảy quá đà có thể làm hỏng cả lợi tức hiện tại lẫn luồng dữ liệu thu thập kế tiếp. :numref:`chap_deep_rl` sẽ giải quyết trọn vẹn cả ba vấn đề này, đồng thời thu hẹp khoảng cách từ vài trăm nghìn bước tương tác ở đây xuống chỉ còn mười nghìn bước với actor-critic mềm.

<!--en:337022ac-->
## Bản đồ các phương pháp

<!--en:8ae0f72f-->
Chương này và chương tiếp theo giới thiệu rất nhiều phương pháp. Hai câu hỏi giúp định vị từng phương pháp là: phương pháp đó học đại lượng gì, và nguồn dữ liệu nào được phép dẫn dắt phép cập nhật của nó? :numref:`fig_rl_roadmap` sắp xếp các phương pháp theo hai trục câu hỏi này.

<!--en:57bc259f-->
![Các phương pháp của chương này và của :numref:`chap_deep_rl`, được sắp xếp theo đại lượng mà chúng học và nguồn dữ liệu dẫn dắt phép cập nhật. Các ô nét liền chứa những phương pháp thuộc chương này; các ô nét đứt và tên màu xám thuộc về :numref:`chap_deep_rl`. Sao chép hành vi học từ một tập minh họa cố định, trong khi DAgger học từ chính các trạng thái của tác nhân được chuyên gia gán lại nhãn, nên nằm ở cột theo chính sách. Lặp giá trị nằm ở cột ngoài chính sách vì phép cập nhật của nó dùng hạt nhân chuyển trạng thái đã biết thay vì dữ liệu từ một chính sách cụ thể. Mũi tên xuất phát từ ô chính sách ở cột theo chính sách đánh dấu việc tái sử dụng các batch gần đây, vốn đòi hỏi phép hiệu chỉnh vì chính sách đã thay đổi kể từ lúc thu thập dữ liệu. Mô hình học được ở cột ngoài chính sách được khớp trên trải nghiệm đã lưu của chính tác nhân để tác nhân hoạch định bên trong đó (:numref:`sec_model_based`).](../img/mdl-rl-roadmap.svg)

<!--en:30a34358-->
:numref:`tab_rl_map` liệt kê các thuật toán của cả hai chương kèm đại lượng mà mỗi thuật toán ước lượng, loại dữ liệu nó có thể sử dụng và nơi nó được giới thiệu.

<!--en:67604796-->
:Bản đồ thuật toán của hai chương này. Cụm "được nêu tại" đánh dấu những phương pháp được cuốn sách mô tả nhưng không lập trình.

<!--en:20d47c76-->
| thuật toán | đại lượng ước lượng | dữ liệu dẫn dắt phép cập nhật | vị trí |

<!--en:caff372e-->
| lặp giá trị, lặp chính sách | $V^*$ chính xác bằng cách quét toán tử Bellman; $V^\pi$ qua đánh giá chính sách | không dùng dữ liệu mẫu: dùng trực tiếp hạt nhân $P$ và phần thưởng $r$ | :numref:`sec_valueiter` |

<!--en:f5870ab4-->
| sao chép hành vi | $\pi(a \mid s)$ bằng entropy chéo trên dữ liệu minh họa | tập dữ liệu chuyên gia cố định | :numref:`sec_imitation` |

<!--en:cd81608c-->
| DAgger | cùng mục tiêu khớp trên | các trạng thái của chính người học, được chuyên gia gán nhãn lại khi gọi | :numref:`sec_imitation` |

<!--en:895a3690-->
| LQR, iLQR, MPC tầm nhìn trượt | chi phí còn lại bậc hai chính xác $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ và phản hồi tuyến tính $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ qua truy hồi Riccati | không dùng dữ liệu mẫu: lấy đạo hàm động lực đã biết $f(\mathbf{x}, \mathbf{u})$ và chi phí bậc hai | :numref:`sec_optimal_control` |

<!--en:7376b8a4-->
| Q-learning (dạng bảng) | $Q^*$ từ các phép cập nhật lùi lấy mẫu | chuyển trạng thái từ bất kỳ chính sách hành vi nào (ngoài chính sách) | :numref:`sec_qlearning` |

<!--en:e15e4375-->
| SARSA | hàm $Q$ của chính chính sách hành vi, bao gồm cả thăm dò | chuyển trạng thái của chính nó (theo chính sách) | :numref:`sec_qlearning` |

<!--en:79ff0100-->
| hoạch định tương đương chắc chắn | $Q^*$ của mô hình ước lượng bằng đếm mẫu | chuyển trạng thái từ bất kỳ chính sách hành vi nào, được kiểm đếm | :numref:`sec_qlearning` |

<!--en:c5669b93-->
| UCB, lấy mẫu Thompson | trung bình các tay kéo cộng độ bất định của chúng | các lượt kéo của chính nó (bài toán bandit) | :numref:`sec_exploration` |

<!--en:7f3a5650-->
| REINFORCE | $\nabla_\theta J$ thông qua hàm điểm | chỉ các quỹ đạo mới thu thập từ chính sách hiện hành | :numref:`sec_policygradient` |

<!--en:21691c52-->
| REINFORCE có mức cơ sở, RLOO | cùng gradient đó với phương sai thấp hơn | các quỹ đạo mới từ chính sách hiện hành | :numref:`sec_baselines` |

<!--en:20083d19-->
| GRPO | lợi thế chuẩn hóa theo nhóm, không dùng mạng giá trị | các nhóm phản hồi mới cho mỗi prompt, tái sử dụng qua vài bước cắt ngưỡng | trọng số ở :numref:`sec_baselines`; cơ chế ở :numref:`sec_rl_sequences` |

<!--en:b814f7bc-->
| REINFORCE có mức cơ sở học được trên mạng | $\pi_\theta$ và $\hat{V}$ dưới dạng mạng nơ-ron | các quỹ đạo mới từ chính sách hiện hành | :numref:`sec_deeprl` |

<!--en:06547cc1-->
| actor-critic (A2C) | $\pi_\theta$ cộng critic ước lượng từ dự đoán kế tiếp | các quỹ đạo mới hoặc gần với chính sách hiện hành | :numref:`sec_actorcritic` |

<!--en:3a8bba0e-->
| PPO | $\pi_\theta$ dưới tỷ số xác suất bị kẹp | một batch được tái sử dụng cho vài bước cập nhật | :numref:`sec_ppo` |

<!--en:b8b95e96-->
| tối ưu chính sách điều chuẩn KL (hàm mục tiêu nền tảng của RLHF) | chính sách nghiêng khỏi chính sách tham chiếu theo phần thưởng | các lượt cuộn được chấm điểm bởi mô hình phần thưởng học được | :numref:`sec_regularized`; RLHF ở quy mô lớn được để dành cho phần Mô hình ngôn ngữ trình bày chuyên sâu hơn |

<!--en:de6d416f-->
| DQN, Double DQN | $Q$ dưới dạng mạng nơ-ron | bộ đệm phát lại chứa trải nghiệm cũ | :numref:`sec_dqn` |

<!--en:98732b82-->
| Rainbow | DQN cộng các thành phần cải tiến đã kiểm chứng | bộ đệm phát lại | được nêu tại :numref:`sec_deep_rl-further-reading` |

<!--en:461666ee-->
| DDPG, TD3 | một critic và một actor tất định được huấn luyện để cực đại hóa critic | bộ đệm phát lại (ngoài chính sách) | được nêu tại :numref:`sec_sac` |

<!--en:19af135c-->
| SAC | cặp critic mềm và actor ngẫu nhiên bị nén cực đại hóa phần thưởng cộng entropy | bộ đệm phát lại (ngoài chính sách) | :numref:`sec_sac` |

<!--en:ef6cc582-->
| điều khiển dự báo theo mô hình học được; chưng cất tìm kiếm vào chính sách | mô hình động lực và phần thưởng khớp bằng hồi quy, kèm kế hoạch tìm kiếm trong đó | trải nghiệm lưu trữ của chính tác nhân, dùng để khớp lại mô hình | :numref:`sec_model_based` |

<!--en:55d843ff-->
| Dyna, MBPO | cùng mô hình đó, dùng để tưởng tượng thêm chuyển trạng thái cho bộ học ngoài chính sách | bộ đệm phát lại cộng các lượt cuộn trong mô hình | được nêu tại :numref:`sec_model_based` |

<!--en:c5c0534f-->
| Q-learning ngoại tuyến bi quan, CQL | hàm $Q$ bị phạt nặng ở những vùng dữ liệu thưa | tập dữ liệu nhật ký cố định, hoàn toàn không tương tác thêm | :numref:`sec_offline` |

<!--en:6862cb7e-->
| Decision Transformer | mô hình chuỗi đặt điều kiện theo lợi tức | tập dữ liệu nhật ký cố định | được nêu tại :numref:`sec_offline` |

<!--en:3e447af2-->
| MuZero, Dreamer | mô hình môi trường học được để hoạch định hoặc tưởng tượng bên trong | tương tác của chính tác nhân, được phát lại qua mô hình | được nêu tại :numref:`sec_deep_rl-further-reading` |

<!--en:553da28d-->
| DPO | nghiệm tối ưu có điều chuẩn trực tiếp từ dữ liệu thị hiếu | tập dữ liệu thị hiếu cố định | :numref:`sec_rl_sequences`; tối ưu hóa thị hiếu ở quy mô lớn được để dành cho Phần Mô hình ngôn ngữ trình bày chuyên sâu hơn |

<!--en:30ac03ff-->
## Tóm tắt

<!--en:e121dd15-->
Một bảng giá trị trên không gian trạng thái liên tục sẽ cần một hàng riêng cho mỗi lần ghé thăm, vì vậy chính sách và ước lượng giá trị được thay bằng các mạng nơ-ron; bảng tra chẳng qua là trường hợp riêng của mạng tuyến tính trên các trạng thái one-hot. Phép suy dẫn gradient chính sách chỉ cần tới hàm điểm, nên thuật toán REINFORCE kèm mức cơ sở học được chuyển sang mạng nơ-ron với ba bổ sung thực tế: mức cơ sở được khớp qua đủ nhiều bước hồi quy để bám kịp các giá trị mục tiêu của nó, các trọng số được chuẩn hóa, và những lượt bị cắt ngang bởi giới hạn thời gian được tự mồi bằng giá trị ước lượng tại trạng thái cuối cùng. Phép cập nhật mà vòng lặp này thực thi là hàm mục tiêu đại diện theo từng bước chứ không phải gradient không chệch của $J$, và bản thân giá trị số của hàm mất mát đại diện không phản ánh hiệu năng của chính sách. Chính sách Gauss mở rộng vòng lặp sang mômen xoắn liên tục, giúp mọi lần chạy trên bài toán Pendulum đều vung con lắc lên và giữ thăng bằng sau vài trăm nghìn bước. Một bước cập nhật làm dịch chuyển ước lượng tại mọi trạng thái, nâng các trạng thái tương đồng lên và hạ các trạng thái ở xa xuống. Tuy nhiên, tác nhân vẫn phải chờ thu thập trọn vẹn cả lượt, chỉ dùng mỗi batch đúng một lần và không giới hạn độ lớn bước cập nhật – đó chính là điểm khởi đầu của :numref:`chap_deep_rl`.

<!--en:2294243a-->
## Bài tập

<!--en:bf1be588-->
1. **Chiết khấu tại giới hạn thời gian.** Hàm `train_reinforce` trả về lợi tức trung bình không chiết khấu của các lượt trong mỗi batch, trong khi bước cập nhật của nó đánh trọng số từng bước bằng phần thưởng còn lại ứng với $\gamma = 0.99$. Mỗi bước trong CartPole nhận phần thưởng bằng $1$, và môi trường cắt ngắn bất kỳ lượt nào chạm mốc 500 bước.
    1. Hãy chứng minh rằng lợi tức có chiết khấu của một lượt có độ dài $T$ bằng $(1 - \gamma^T)/(1 - \gamma)$, và tính giá trị này với $T \in \{20, 100, 200, 500\}$. Từ đó hãy kết luận rằng lợi tức không chiết khấu và lợi tức có chiết khấu xếp hạng các lượt giống hệt nhau. Mỗi đại lượng tăng lên gấp bao nhiêu lần khi độ dài một lượt tăng từ 200 lên 500 bước?
    1. Khi chưa có hiệu chỉnh giới hạn thời gian, hãy tính phần thưởng còn lại $\hat{G}_t$ tại $t \in \{0, 400, 450, 490\}$ của một lượt chạm tới giới hạn. Mạng giá trị chỉ nhìn thấy trạng thái, mà các trạng thái ở cuối một lượt thành công lại rất giống các trạng thái ở đầu lượt đó. Trọng số của những bước cuối cùng trong một lượt thành công thường mang dấu gì, và bước cập nhật chính sách sẽ tác động ra sao lên các hành động đã thực hiện tại những bước ấy?
    1. Hàm `train_reinforce` cộng thêm `batch.truncation_bootstrap(gamma, ac.value_np)` vào các mục tiêu này. Giả sử $\hat{V}$ dự đoán $1/(1 - \gamma)$ tại mọi trạng thái khi thanh lắc còn dựng đứng. Hãy chứng minh rằng mục tiêu $y_t$ tại mọi bước của một lượt bị cắt ngang khi đó đều bằng $1/(1 - \gamma)$ bất kể bước đó cách mốc giới hạn bao xa. Vì sao mục tiêu của một lượt kết thúc do thanh lắc bị đổ vẫn giảm dần về cuối lượt, và vì sao điều đó lại đúng đắn?
    1. Mọi lượt trong Pendulum đều kết thúc do cắt ngang giới hạn thời gian, trong khi ở CartPole chỉ những lượt thành công mới bị cắt ngang. Hãy dùng nhận xét này để giải thích vì sao việc bỏ bước hiệu chỉnh làm chậm quá trình học trên Pendulum nghiêm trọng hơn nhiều so với trên CartPole.
   :exlabel:`ex_deep-rl-time-limit`

<!--en:e1c1382c-->
1. [code] **Hàm điểm Gauss.** Lớp `GaussianHead` tham số hóa một hành động một chiều bằng kỳ vọng $\mu$ và loga độ lệch chuẩn $\ell = \log \sigma$ (tức `log_std`). Đặt $z = (a - \mu)/\sigma$ ứng với một hành động được lấy mẫu $a$.
    1. Hãy chứng minh rằng $\partial \log \pi / \partial \mu = z / \sigma$ và $\partial \log \pi / \partial \ell = z^2 - 1$, đồng thời cả hai đều có kỳ vọng bằng không dưới phân phối của chính sách.
    1. Giả sử $Q$ là một hàm bậc hai theo hành động có đạo hàm bậc hai $Q''$. Sử dụng $\mathbb{E}[z^4] = 3$, hãy chứng minh rằng $\mathbb{E}\big[Q(a)\,(z^2 - 1)\big] = \sigma^2 Q''$. Bước cập nhật gradient chính sách kỳ vọng sẽ dịch chuyển $\sigma$ theo chiều nào ở lân cận một điểm cực đại của $Q$? Kết quả đó có ý nghĩa gì đối với mức độ khám phá của một chính sách có kỳ vọng tiến dần về hành động tốt nhất?
    1. Môi trường Pendulum kẹp mỗi giá trị mômen xoắn lấy mẫu vào đoạn $[-2, 2]$, trong khi `log_prob` tính điểm trên mẫu chưa bị kẹp. Hãy giải thích vì sao ước lượng hàm điểm vẫn không chệch đối với lợi tức của môi trường có kẹp ngưỡng.
    1. Hãy khởi tạo tác nhân của `pendulum_agent` bằng `GaussianPolicy(3, 1, state_std=True)` để $\sigma$ phụ thuộc vào trạng thái, rồi huấn luyện ba hạt giống bằng `train_reinforce` giống như lượt chạy Pendulum trong bài. Sau mỗi 25 lần cập nhật, hãy ghi lại $\sigma$ tại trạng thái treo thõng $(\cos\vartheta, \sin\vartheta, \dot{\vartheta}) = (-1, 0, 0)$ và tại trạng thái dựng đứng $(1, 0, 0)$. Giá trị $\sigma$ co nhỏ lại ở trạng thái nào trước, và hiện tượng này khớp với câu b như thế nào? Hãy so sánh đường cong lợi tức thu được với `runs_p`.

    *Phỏng theo Richard S. Sutton và Andrew G. Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf), Bài tập 13.4.*
   :exlabel:`ex_deep-rl-gaussian-score`

<!--en:2a5a8454-->
1. [code] **Phần thưởng gián đoạn.** Đẳng thức thứ hai trong :eqref:`eq_score_vs_pathwise` lấy đạo hàm xuyên qua hàm $Q$. Hãy chọn $\mu = 0$ và $\sigma = 0.5$ giống như trong phép tính `g_score` và `g_path`, cùng phần thưởng dạng ngưỡng $Q(a) = 1$ khi $a > 1$ và $Q(a) = 0$ trong trường hợp ngược lại.
    1. Hãy tính gradient chính xác $\nabla_\mu \mathbb{E}[Q(a)]$. Ước lượng theo đường đi trả về giá trị gì trên mọi mẫu? Bước suy dẫn nào của đẳng thức thứ hai bị vi phạm?
    1. Hãy thay `Q` trong phép tính đó bằng hàm bước trơn $Q_k(a) = 1 / \big(1 + e^{-k(a - 1)}\big)$ ứng với $k \in \{1, 10, 100, 1000\}$, rồi ghi lại kỳ vọng và phương sai của `g_score` cũng như của `g_path`. Vì các mẫu ở độ chính xác đơn, khi $k \geq 100$ thừa số $e^{-k(a - 1)}$ bị tràn số tại các mẫu nhỏ nhất khiến đạo hàm tính theo đúng công thức viết trên sinh ra NaN tại đó; hãy lập trình $Q_k$ bằng hàm sigmoid ổn định số học. Hãy vẽ đồ thị cả hai phương sai theo $k$. Bộ ước lượng nào có phương sai thấp hơn khi $k$ lớn? Hãy giải thích cách phương sai của `g_path` phụ thuộc vào $k$ thông qua chiều cao và bề rộng của $Q_k'$, cũng như cách phương sai của `g_score` phụ thuộc vào $k$ thông qua $Q_k$.
    1. Pendulum kẹp mỗi mômen xoắn lấy mẫu vào đoạn $[-2, 2]$. Ước lượng theo đường đi đi xuyên qua mômen xoắn đã kẹp trả về kết quả gì tại những mẫu rơi ra ngoài đoạn này? Vì sao ước lượng hàm điểm ở bài tập :exref:`ex_deep-rl-gaussian-score`c không làm mất thông tin từ những mẫu đó?

<!--en:4fa94afd-->
1. **Giá trị của hàm mất mát đại diện.** Hàm `policy_step` tính giá trị hàm đại diện trong :eqref:`eq_pg_surrogate_loss` ngay trên batch mà chính sách hiện tại vừa thu thập. Các trọng số từ `d2l.standardize` có trung bình bằng $0$ và độ lệch chuẩn bằng $1$ trên $N$ bước của batch.
    1. Hãy chứng minh rằng $L(\theta) = -s\, c$, trong đó $s$ là độ lệch chuẩn của $\log \pi_\theta(a_t \mid s_t)$ trên toàn batch còn $c$ là hệ số tương quan giữa các trọng số và các xác suất loga đó. Từ đó suy ra $|L(\theta)| \leq s$.
    1. Đối với `GaussianPolicy` có một chiều hành động, hãy chứng minh rằng $s \approx 1/\sqrt{2}$ với mọi mạng kỳ vọng và mọi $\sigma$. Kết quả này kéo theo hệ quả gì đối với giá trị mất mát chính sách trong các lượt chạy Pendulum?
    1. Đại lượng $s$ biến đổi ra sao trên CartPole khi chính sách tiến dần tới tất định? Điều đó nói lên gì về giá trị của $L$ ở giai đoạn cuối huấn luyện?
   :exlabel:`ex_deep-rl-surrogate-value`

<!--en:96643939-->
1. [code] **Chuẩn hóa dưới bộ tối ưu Adam.** ● Dưới SGD thuần túy, phép chia các trọng số cho độ lệch chuẩn của chúng làm thay đổi tốc độ học hiệu dụng (bài tập :exref:`ex_baselines-step-size-confound-quantified` trong :numref:`sec_baselines`). Ngược lại, `train_reinforce` cập nhật bằng Adam. Bước cập nhật trên từng tọa độ của nó là $-\eta\, \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon_0)$, trong đó $\hat{m}_t$ và $\hat{v}_t$ là các trung bình trượt đã hiệu chỉnh độ chệch của gradient $g_t$ và $g_t^2$ với hệ số suy giảm $\beta_1 = 0.9$ và $\beta_2 = 0.999$.
    1. Hãy chứng minh rằng khi $\epsilon_0 = 0$, việc nhân mọi gradient với cùng một hằng số $c > 0$ giữ nguyên mọi bước cập nhật của Adam.
    1. Hãy chứng minh rằng

       $$\hat{v}_t = \frac{1 - \beta_2}{1 - \beta_2^t} \sum_{i=1}^{t} \beta_2^{t-i} g_i^2.$$

       Tại $t = 300$ (độ dài các lượt chạy Pendulum), trọng số của bình phương gradient cũ nhất và mới nhất chênh lệch nhau bao nhiêu lần? Giả sử gradient của một tọa độ giữ nguyên dấu và giảm độ lớn đi mười lần ở nửa chặng đường của một lượt chạy gồm 300 bước cập nhật. Bước cập nhật ở cuối lượt chạy nhỏ hơn bước cập nhật ở đầu lượt chạy bao nhiêu lần?
    1. Hãy giữ bước trừ trung bình của `d2l.standardize` trong `train_reinforce` nhưng bỏ phép chia độ lệch chuẩn, sao cho các trọng số là `A - A.mean()` với `A = G - ac.value_np(batch.obs)` và hai biến thể chỉ khác nhau về thang độ lớn. Hãy ghi nhật ký độ lệch chuẩn của các trọng số ở mọi batch, rồi huấn luyện ba hạt giống cho cả hai biến thể trên CartPole và trên Pendulum. Thang độ lớn của các trọng số tiến triển như thế nào trên từng tác vụ? Theo dự đoán từ câu b, việc bỏ phép chia sẽ làm thay đổi đường cong lợi tức trên tác vụ nào nhiều hơn?
   :exlabel:`ex_deep-rl-normalization-adam`

<!--en:f9ec0418-->
1. **Phương sai ước lượng hàm điểm so với theo đường đi.** ● Hai mẫu `g_score` và `g_path` ước lượng hai dạng trong :eqref:`eq_score_vs_pathwise` cho $Q(a) = -(a - 1)^2$ tại $\mu = 0$. Hãy sử dụng $\mathbb{E}[z^4] = 3$ và $\mathbb{E}[z^6] = 15$ với $z \sim \mathcal{N}(0, 1)$.
    1. Hãy chứng minh rằng phương sai một mẫu của ước lượng hàm điểm bằng $15\sigma^2 + 14 + 1/\sigma^2$, còn của ước lượng theo đường đi bằng $4\sigma^2$. Hãy tính giá trị cả hai tại $\sigma = 0.5$ và đối chiếu với các phương sai in ra từ chương trình.
    1. Việc cộng thêm hằng số $c$ vào $Q$ tương đương với việc trừ đi mức cơ sở $b = -c$. Thay hàm điểm $a/\sigma^2$ vào công thức tính $b^*$ ở bài tập :exref:`ex_baselines-optimal-constant-baseline` trong :numref:`sec_baselines`, hãy chứng minh rằng $b^* = -(1 + 3\sigma^2)$ và phương sai ước lượng hàm điểm nhỏ nhất đạt được là $6\sigma^2 + 8$. Hãy kiểm tra phương sai in ra ứng với $c = 10$ so với công thức của bạn.
    1. Cho $\sigma \to 0$. Hai phương sai biến thiên như thế nào khi có và không có mức cơ sở tối ưu? Hãy giải thích giới hạn bằng $8$ của phương sai hàm điểm thông qua khai triển Taylor của $Q$ quanh $\mu$. Bộ ước lượng nào trong hai bộ ước lượng vẫn còn sử dụng được cho một actor tất định?
   :exlabel:`ex_deep-rl-score-pathwise-variance`

<!--en:d347fef3-->
1. [code] **Hạt nhân tiếp tuyến.** ● Phép đo `dV` nâng giá trị $\hat{V}$ tại một trạng thái thăm dò bằng một bước cập nhật SGD thuần túy của `fit_value`. Ký hiệu $w$ là vector tham số của mạng giá trị và

   $$k(s, s') = \nabla_w \hat{V}(s)^\top \nabla_w \hat{V}(s')$$

   là hạt nhân tiếp tuyến của nó như trong :eqref:`eq_deeprl_kernel`.
    1. Hãy chứng minh rằng một bước cập nhật gradient cỡ $\eta$ trên hàm $\frac{1}{2}\big(y - \hat{V}(s_0)\big)^2$ làm thay đổi ước lượng tại $s$ một lượng bằng $\eta\, \big(y - \hat{V}(s_0)\big)\, k(s_0, s) + O(\eta^2)$. Hàm `fit_value` thực tế cực tiểu hóa $\big(y - \hat{V}(s_0)\big)^2$; dự đoán trên thay đổi thế nào?
    1. Trên một mạng `net_probe` vừa khởi tạo mới, hãy tính các gradient $\nabla_w \hat{V}$ tại 256 trạng thái thăm dò `S` cùng các giá trị hạt nhân $k(s_0, s)$ ứng với $s_0$ = `S[0]`. Hãy thực hiện một bước gradient thuần túy với $\eta = 10^{-3}$ hướng tới $y = \hat{V}(s_0) + 1$ (không dùng Adam), rồi so sánh mức biến thiên đo được tại từng điểm thăm dò với giá trị dự đoán.
    1. Hãy vẽ đồ thị $k(s_0, s) / k(s_0, s_0)$ theo khoảng cách $\|s - s_0\|$. Có bao nhiêu điểm thăm dò mang giá trị hạt nhân âm, và con số đó khớp ra sao với số lượng điểm thăm dò bị kéo giảm xuống mà ô mã trong bài đã báo cáo?
    1. Một chính sách CartPole giữ thăng bằng tốt sẽ thu thập các batch chủ yếu gồm những trạng thái thanh lắc gần thẳng đứng. Hãy dùng hạt nhân tiếp tuyến để giải thích cách việc khớp một batch như vậy làm thay đổi ước lượng giá trị cũng như chính sách tại những góc nghiêng lớn vốn không bao giờ xuất hiện trong batch. Vì sao sự thay đổi đó có thể làm chính sách hoạt động kém đi tại những góc nghiêng lớn ấy?
   :exlabel:`ex_deep-rl-tangent-kernel`

<!--en:504906ed-->
[Thảo luận](https://d2l.discourse.group/t/36800)

<!--en:3120a937-->
Xấp xỉ hàm trong học tăng cường<br>**bảng tra như mạng tuyến tính one-hot · hạt nhân tiếp tuyến nơ-ron · MLP ActorCritic · bù giá trị khi cắt thời gian · chính sách Gauss · gradient hàm điểm so với gradient theo đường đi**

<!--en:f4dbbc9d-->
::: {.slide title="Vì sao điều khiển liên tục đòi hỏi xấp xỉ hàm"}

<!--en:b0445376-->
[Động lực và mô hình tư duy]{.kicker}

<!--en:2e9e7f94-->
- **Không bao giờ lặp lại trạng thái trên `CartPole-v1`:** Vì $\mathbf{s}_t = (x_t, \dot{x}_t, \vartheta_t, \dot{\vartheta}_t)^\top \in \mathbb{R}^4$ là liên tục, tác nhân không bao giờ ghé thăm đúng cùng một vector trạng thái hai lần qua $1{,}000$ lượt tương tác.

<!--en:f5f8c63e-->
- **Khái quát hóa nhờ chia sẻ trọng số:** Bảng tra chẳng học được gì tại $\vartheta + 10^{-4}$ từ một lần cập nhật ở $\vartheta$, trong khi mạng nơ-ron chia sẻ bộ tham số $\theta$ trên toàn bộ không gian trạng thái.

<!--en:4b4d4682-->
::: {.slide title="Bảng tra dưới dạng mạng tuyến tính one-hot và hạt nhân tiếp tuyến"}

<!--en:d055dc30-->
[Cách một lần cập nhật lan tỏa qua các trạng thái]{.kicker}

<!--en:5596b72b-->
- **Cô lập dạng bảng ($k(s, s_0) = \mathbf{1}(s = s_0)$):** Đặc trưng one-hot $\nabla_w \hat{V}_w(s) = \mathbf{e}_s$ giữ nguyên mọi trạng thái chưa ghé thăm.

<!--en:d61236e9-->
- **Liên kết nơ-ron ($k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$):** Mang giá trị dương cho các trạng thái lân cận $s \approx s_0$ (khái quát hóa), nhưng khác không hoặc âm tại các trạng thái ở xa (giao thoa gây nhiễu).

<!--en:62573b8e-->
::: {.slide title="Lớp chứa ActorCritic và các mạng MLP dùng tanh"}

<!--en:5680b301-->
[Thay bảng chính sách và bảng giá trị bằng mạng nơ-ron]{.kicker}

<!--en:14863a98-->
- **Hai mạng MLP `tanh` 64 đơn vị tách biệt:** `ActorCritic` ghép cặp một mạng actor (`opt_pi`) với một mạng mức cơ sở critic (`opt_v`).

<!--en:ba6f27d0-->
- **Vì sao chọn kích hoạt `tanh`:** Bề mặt kích hoạt trơn vượt trội hơn ReLU trên các bài toán chuẩn điều khiển ít chiều theo chính sách (Andrychowicz và cộng sự, 2021).

<!--en:0fcd1bc1-->
::: {.slide title="Hồi quy giá trị nhiều bước trên mỗi batch"}

<!--en:d5fa5963-->
[Giữ cho mức cơ sở critic luôn chính xác]{.kicker}

<!--en:4b55998c-->
Khác với phép cập nhật bảng tại chỗ ($\eta_V = 0.1$), mạng giá trị khớp các mục tiêu $y_t \sim 100$ qua các bước Adam cỡ $10^{-2}$:

<!--en:99050266-->
- **Vì sao 1 bước gradient mỗi batch bị tụt hậu:** Trên Pendulum, chỉ chạy `num_steps=1` mỗi batch chỉ giải thích được $40\%$–$80\%$ phương sai lợi tức ($1 - \textrm{Var}(y - \hat{V})/\textrm{Var}(y)$), để sót lượng nhiễu khổng lồ trong trọng số chính sách; `num_steps=40` nâng phương sai giải thích được lên $\approx 99\%$.

<!--en:6bbae790-->
::: {.slide title="Bù giá trị dự đoán cho các lượt bị cắt do giới hạn thời gian"}

<!--en:b89031a5-->
[Ngăn chặn án phạt nhân tạo lên các lượt tương tác dài]{.kicker}

<!--en:d0e01247-->
- **Mức độ nghiêm trọng bằng số trên CartPole ($\gamma = 0.99$):** Tại bước $t = 490$ của một lượt thắng dài 500 bước ($\hat{V} \approx 100$), giá trị chưa bù $\hat{G}_{490} \approx 9.6$ sinh ra lợi thế $-90.4$, trừng phạt chính lối chơi giữ thăng bằng tốt.

<!--en:76d2bffe-->
::: {.slide title="Vòng lặp huấn luyện REINFORCE bằng mạng nơ-ron"}

<!--en:22709e19-->
[Kết hợp cuộn quỹ đạo, bù giá trị cắt thời gian và hồi quy giá trị]{.kicker}

<!--en:34477627-->
Hàm `train_reinforce` thu thập 8 lượt tương tác mỗi lần cập nhật, cộng `truncation_bootstrap` vào `reward_to_go`, chuẩn hóa các lợi thế thực nghiệm $y_t - \hat{V}_w(s_t)$, cập nhật actor một bước và khớp critic trong 40 bước:

<!--en:9b1bb91c-->
- **Bốn khác biệt thực tế so với $\nabla_\theta J$ chính xác:** (1) Bỏ $\gamma^t$ khiến mọi bước được tính ngang nhau; (2) bù giá trị tại $s_T$ đưa độ chệch của critic vào điểm cắt; (3) quy tâm theo batch làm các mẫu phụ thuộc lẫn nhau; và (4) chia cho $\sigma$ của batch cùng $N$ co giãn lại gradient trước bước chuẩn hóa từng tọa độ của Adam.

<!--en:7d327804-->
::: {.slide title="REINFORCE với mức cơ sở học được trên CartPole"}

<!--en:ed5fad26-->
[Chạm mức trần 500 bước]{.kicker}

<!--en:8d42676d-->
Huấn luyện 3 hạt giống của `ActorCritic.mlp(4, 2)` trên `CartPole-v1` với $\gamma = 0.99$ (tầm nhìn hiệu dụng 100 bước) giải quyết trọn vẹn tác vụ trong vòng 50 lần cập nhật ($\approx 120{,}000$ bước môi trường):

<!--en:f7c56124-->
- **Tăng tốc nhanh từ lối chơi ngẫu nhiên:** Các mạng MLP chưa huấn luyện làm đổ thanh sào sau $\approx 20$ bước; cả 3 hạt giống đều chạm trần $500$ bước vào lần cập nhật thứ 50.

<!--en:67e97ec8-->
- **Vai trò của bù giá trị cắt thời gian:** Nếu thiếu `truncation_bootstrap`, các lần cập nhật muộn thường xuyên sụt xuống dưới mức $500$ do các quỹ đạo thành công tự trừng phạt những bước cuối của chính mình.

<!--en:aaa9e489-->
::: {.slide title="Vì sao giá trị vô hướng của hàm mất mát đại diện không mang thông tin"}

<!--en:6b4df173-->
[Theo dõi huấn luyện học tăng cường đúng cách]{.kicker}

<!--en:431f790d-->
Các framework học sâu tính gradient chính sách bằng cách lấy đạo hàm **hàm mất mát đại diện** vô hướng $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$ với $\tilde{w}_t$ đã ngắt gradient:

<!--en:80f5616d-->
- **Gradient khớp nhưng giá trị vô hướng thì không:** Trong khi lợi tức CartPole leo từ $20$ lên $500$, $L(\theta)$ chỉ dao động quanh $-0.05$ vì các trọng số chuẩn hóa $\tilde{w}_t$ có trung bình bằng $0$ và phương sai đơn vị.

<!--en:cb27c277-->
- **Nguyên tắc gỡ lỗi:** Luôn theo dõi lợi tức lượt tương tác, tỷ lệ phương sai giải thích được của mạng giá trị và entropy chính sách – tuyệt đối không nhìn vào giá trị vô hướng của $L(\theta)$.

<!--en:0a594cb1-->
::: {.slide title="Hành động liên tục: chính sách Gauss"}

<!--en:25522586-->
[Tham số hóa mômen xoắn nhận giá trị thực]{.kicker}

<!--en:2fec61b0-->
Đối với điều khiển liên tục (`Pendulum-v1`, mômen xoắn $u \in [-2, 2]$), `GaussianPolicy` mô hình hóa $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$ bằng đầu mạng MLP dự đoán trung bình $\mu_\theta(s)$ kèm tham số log độ lệch chuẩn học được $\log\sigma$:

<!--en:b03d695d-->
trong đó $z = (a - \mu_\theta(s))/\sigma$.

<!--en:7a73b2f1-->
- **Cách $\mu$ và $\sigma$ thích nghi:** Trọng số lợi thế dương $\tilde{w}_t > 0$ kéo trung bình $\mu_\theta(s)$ về phía $a_t$ (qua $z/\sigma$), mở rộng $\sigma$ khi một mẫu ngoại lai $|z| > 1$ thành công và thu hẹp $\sigma$ khi các hành động gần trung bình $|z| < 1$ thành công.

<!--en:487644cf-->
::: {.slide title="Vung ngược con lắc Pendulum bằng REINFORCE nơ-ron"}

<!--en:1a97dd48-->
[Khởi tạo trung bình bằng không và độ phức tạp mẫu]{.kicker}

<!--en:973394ea-->
Huấn luyện `GaussianPolicy(3, 1, zero_mean=True)` trên `Pendulum-v1` qua 300 lần cập nhật với 8 lượt tương tác mỗi lần (tổng cộng $480{,}000$ bước) vung được con lắc lên và giữ thăng bằng trên mọi hạt giống:

<!--en:f8c4990f-->
- **Vì sao `zero_mean=True` quan trọng:** Khởi tạo tầng trung bình cuối cùng bằng không ($\mu_0(s) = 0, \sigma_0 = 1$) ngăn mômen xoắn giai đoạn đầu bão hòa ở biên kẹp $[-2, 2]$, nơi tín hiệu phản hồi từ phần thưởng biến mất.

<!--en:d3fbf1b9-->
- **Chi phí mẫu theo chính sách cao so với §{sec_optimal_control} và §{sec_sac}:** Không giống bộ hoạch định iLQR của §{sec_optimal_control} (lấy đạo hàm trực tiếp qua động lực vật lý đã biết), REINFORCE phi mô hình chỉ học từ quan sát lượng giác $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ và phần thưởng vô hướng – mất $150$–$300$ lần cập nhật ($\sim 300{,}000$ bước) để vượt ngưỡng cân bằng $-200$ của §{sec_optimal_control}, trong khi SAC ngoài chính sách (§{sec_sac}) sẽ giải bài toán này chỉ trong $5{,}000$–$11{,}000$ bước.

<!--en:e0f3214b-->
::: {.slide title="Gradient hành động theo hàm điểm so với theo đường đi"}

<!--en:9c4c2a98-->
[Hai cách lấy đạo hàm qua hành động liên tục]{.kicker}

<!--en:3e5e5320-->
Khi lợi tức hoặc mạng critic $Q(a)$ là hàm khả vi của hành động liên tục $a = \mu + \sigma z$ với $z \sim \mathcal{N}(0, 1)$, ta có thể đặt gradient hàm điểm lên bàn cân với **gradient theo đường đi** (Kingma và Welling, 2014):

<!--en:f09bbd6c-->
- **Phương sai thấp hơn 20× và bất biến với phép tịnh tiến:** Trên $Q(a) = -(a-1)^2$ tại $\mu = 0, \sigma = 0.5$, bộ ước lượng theo đường đi có phương sai $1.00$ so với $21.5$ của hàm điểm (giá trị lý thuyết chính xác: $21.75$), và hoàn toàn bất biến khi cộng thêm $+10$ vào $Q(a)$ (thao tác làm phương sai hàm điểm phình lên tới $281$).

<!--en:4059089b-->
::: {.slide title="Luồng thông tin: hàm điểm so với critic theo đường đi"}

<!--en:5f909a7c-->
[Đánh đổi giữa phần thưởng hộp đen và độ chệch của critic]{.kicker}

<!--en:6bf6657d-->
So sánh đồ thị tính toán giải thích vì sao REINFORCE theo chính sách dùng hàm điểm trong khi các phương pháp actor-critic liên tục ngoài chính sách (DDPG, TD3, SAC) lại dùng gradient theo đường đi:

<!--en:8874e5b1-->
- **Hàm điểm (a):** Coi môi trường là một hộp đen không khả vi chỉ trả về con số vô hướng $R$, nên hoạt động được cho cả hành động rời rạc lẫn động lực chưa biết mà không chịu độ chệch từ độ dốc của critic.

<!--en:9093c6c4-->
- **Gradient theo đường đi (b):** Lấy đạo hàm $\partial Q_w / \partial a \cdot \partial a / \partial \theta$ xuyên qua mạng critic nơ-ron học được $Q_w(s, a)$, đánh đổi mức giảm phương sai khổng lồ với độ nhạy trước sai số trong $\partial Q_w / \partial a$.

<!--en:3c9642fd-->
::: {.slide title="Đo độ liên kết trạng thái qua hạt nhân tiếp tuyến"}

<!--en:6ef0380c-->
[Khái quát hóa và giao thoa gây nhiễu trong mạng MLP giá trị]{.kicker}

<!--en:ff11e719-->
Thực hiện một bước SGD thuần túy để nâng $\hat{V}_w(s_0)$ tại một trạng thái $s_0 \in [-1, 1]^4$ thêm $+0.50$ giúp đo mức dịch chuyển của mạng MLP `tanh` 64 đơn vị trên 255 trạng thái ngẫu nhiên khác sắp xếp theo khoảng cách Euclid $\|s - s_0\|$:

<!--en:16c22031-->
- **Khái quát hóa cục bộ so với trôi dạt trường xa:** 10 trạng thái gần nhất trong $\mathbb{R}^4$ tăng từ $+0.43$ đến $+0.49$ (đạt gần $90\%$ mức tăng từ $+0.49$ đến $+0.55$ của $s_0$), trong khi 10 trạng thái xa nhất trôi nhẹ sang âm ($-0.01$ đến $-0.06$, với $6$–$15$ trên $255$ trạng thái đi *xuống*), còn bảng tra chỉ tăng đúng $+0.50$ tại $s_0$ và bằng $0.000000$ ở mọi nơi khác.

<!--en:bf381d44-->
::: {.slide title="Trực quan hóa sự cô lập của bảng tra so với liên kết của mạng"}

<!--en:71a8d2a0-->
[Con dao hai lưỡi của xấp xỉ hàm]{.kicker}

<!--en:2f69fceb-->
Vẽ lát cắt 1D của hàm giá trị trước và sau một bước cập nhật $+0.50$ tại $x_0$ minh họa vì sao học tăng cường nơ-ron vừa mạnh mẽ vừa mong manh:

<!--en:0eb726c9-->
- **Khái quát hóa (gò nhô dương quanh $x_0$):** Trải nghiệm tại $x_0$ lập tức cung cấp thông tin cho các trạng thái lân cận dù chưa từng ghé thăm chúng.

<!--en:527fd6a1-->
- **Giao thoa và bộ ba tử thần:** Khớp các batch gồm những trạng thái CartPole thẳng đứng làm thay đổi cả $\hat{V}_w(s)$ ở các góc nghiêng lớn; khi kết hợp thêm ước lượng từ dự đoán kế tiếp và dữ liệu ngoài chính sách (**bộ ba tử thần** của §{sec_dqn}; Tsitsiklis và Van Roy, 1997, đã chứng minh sự phân kỳ), sự liên kết tham số toàn cục có thể khiến quá trình học giá trị bị phân kỳ.

<!--en:787fd309-->
::: {.slide title="Tổng hợp: lộ trình của chương thứ §{num:chap_reinforcement_learning} và chương thứ §{num:chap_deep_rl}"}

<!--en:d9b3ea77-->
[Đại lượng mỗi phương pháp học và nguồn dữ liệu nó tiêu thụ]{.kicker}

<!--en:dd11e162-->
Mọi thuật toán xuyên suốt hai chương thứ §{num:chap_reinforcement_learning} và §{num:chap_deep_rl} đều được định vị bởi hai trục: **đối tượng được tham số hóa** (giá trị, chính sách hay mô hình động lực) và **phân phối dữ liệu dẫn dắt phép cập nhật**:

<!--en:cba37c25-->
- **Các ô nét liền (chương thứ §{num:chap_reinforcement_learning}):** Quy hoạch động chính xác trên $P$, TD dạng bảng (Q-learning/SARSA), bandit (UCB/Thompson), học bắt chước (BC/DAgger), điều khiển tối ưu (LQR/iLQR/MPC), và gradient chính sách Monte Carlo theo chính sách (REINFORCE/RLOO/GRPO).

<!--en:906c2821-->
- **Các ô nét đứt (chương thứ §{num:chap_deep_rl}):** Actor-critic ước lượng từ dự đoán kế tiếp (A2C), tái sử dụng batch có cắt ngưỡng (PPO), mạng giá trị dùng bộ đệm phát lại (DQN, SAC), mô hình động lực học được và học tăng cường ngoại tuyến bi quan.

<!--en:b54c51ac-->
::: {.slide title="Kiểm tra khái niệm: xấp xỉ hàm trong RL"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:dc750f4d-->
Kiểm tra mức độ nắm vững về bù giá trị khi cắt thời gian, hàm điểm Gauss và gradient theo đường đi:

<!--en:e4355598-->
1. **Bù giá trị cắt thời gian:** Tại bước $t = 490$ của một lượt tương tác CartPole dài 500 bước ($\gamma = 0.99$) nơi $\hat{V}_w(s) \approx 100$ cho mọi trạng thái thẳng đứng, tổng phần thưởng còn lại chưa bù $\hat{G}_{490}$ bằng bao nhiêu, và mục tiêu đã bù $y_{490}$ bằng bao nhiêu?

<!--en:005d1068-->
2. **Sự suy giảm thăm dò của chính sách Gauss:** Dưới hàm điểm Gauss $\partial_{\log\sigma} \log \pi_\theta(a \mid s) = z^2 - 1$, vì sao $\sigma$ tự động co nhỏ lại khi mạng trung bình $\mu_\theta(s)$ hội tụ về hành động tối ưu $a^*(s)$?

<!--en:c9c052eb-->
3. **Hàm điểm so với theo đường đi trên phần thưởng gián đoạn:** Nếu một bộ kiểm chứng trả phần thưởng hàm bậc thang $Q(a) = \mathbf{1}(a > 1)$, bộ ước lượng theo đường đi $\mathbb{E}[Q'(\mu + \sigma z)]$ trả về gradient bằng bao nhiêu, và vì sao bộ ước lượng hàm điểm vẫn hoạt động?

<!--en:557b98b6-->
**Đáp án:**

<!--en:ff5d2be7-->
1. Khi chưa bù, $\hat{G}_{490} = \sum_{k=0}^9 0.99^k = (1 - 0.99^{10})/0.01 \approx 9.56$, sinh ra lợi thế âm giả tạo $9.56 - 100 = -90.44$. Cộng thêm $\gamma^{10}\hat{V}_w(s_{500}) = 0.99^{10}(100) \approx 90.44$ khôi phục lại $y_{490} \approx 100.0$ và lợi thế bằng không.

<!--en:709ee633-->
2. Một khi $\mu_\theta(s) \approx a^*(s)$, các mẫu nằm gần trung bình ($|z| < 1$, nơi $z^2 - 1 < 0$) đạt lợi tức cao nhất nên nhận trọng số lợi thế dương $\tilde{w}_t > 0$, trong khi các mẫu ở xa ($|z| > 1$) nhận trọng số âm – cả hai chiều đều kéo $\log\sigma$ giảm xuống.

<!--en:d364c075-->
3. Vì $Q'(a) = 0$ ở mọi nơi trừ bước nhảy tại $a = 1$, bộ ước lượng theo đường đi trả về $0$ trên mọi mẫu và thất bại hoàn toàn; bộ ước lượng hàm điểm lấy đạo hàm của $\log \pi_\theta(a)$ thay vì $Q(a)$ nên vẫn không chệch đối với phần thưởng gián đoạn.

<!--en:0158bb90-->
::: {.slide title="Tóm tắt: từ RL dạng bảng đến xấp xỉ hàm"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:bf227398-->
| Thành phần | Dạng toán học | Mục đích và hành vi hệ thống |

<!--en:76f449c9-->
| **Hạt nhân tiếp tuyến** | $k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$ | Chi phối cách một bước cập nhật ở $s_0$ khái quát hóa sang $s$ lân cận và gây nhiễu ở xa |

<!--en:c7c46193-->
| **Bù giá trị cắt thời gian** | $y_t = \hat{G}_t + (1 - \textrm{term}_T)\gamma^{T-t}\hat{V}_w(s_T)$ | Khôi phục giá trị tương lai chưa kịp ghi nhận khi lượt tương tác chạm giới hạn đồng hồ |

<!--en:e9e5ab22-->
| **Hàm mất mát đại diện** | $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$ | Sinh ra $-\hat{g}$ qua vi phân tự động; giá trị vô hướng $-s_{\log\pi}\textrm{corr}$ không phản ánh lợi tức |

<!--en:d275f775-->
| **Chính sách Gauss** | $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$ | Chấm điểm hành động liên tục qua $\partial_\mu \log\pi = z/\sigma$ và $\partial_{\log\sigma}\log\pi = z^2 - 1$ |

<!--en:687ab006-->
| **Gradient theo đường đi** | $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}_{z \sim \mathcal{N}(0, 1)}[Q'(\mu + \sigma z)]$ | Phương sai thấp hơn $20\times$ so với hàm điểm, nhưng đòi hỏi critic khả vi $Q_w$ |
