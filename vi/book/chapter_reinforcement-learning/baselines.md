<!--en:6ae91db4-->
# Mức cơ sở và giảm phương sai

<!--en:33079fe0-->
Trong mục trước, chúng ta đã huấn luyện một chính sách bằng cách tăng log-xác suất của mọi hành động được lấy mẫu tỷ lệ với lợi tức của quỹ đạo chứa nó,

<!--en:b28bd62a-->
Tính trung bình, ước lượng này chính là gradient của lợi tức kỳ vọng $J(\theta)$. Nhưng trong một lần lấy mẫu đơn lẻ thì không: với bốn lượt tương tác mỗi lần cập nhật, một ước lượng đơn tại chính sách đã huấn luyện một phần thường lệch hơn gấp ba lần độ dài của gradient thực, còn một batch không có lượt thành công nào thì hoàn toàn không tạo ra cập nhật. Các trọng số giải thích phần lớn hiện tượng này. Trên mặt hồ lặng, mọi lợi tức chỉ nhận giá trị bằng không hoặc $\gamma^{T-1}$, nên mỗi hành động chỉ hoặc bị phớt lờ hoặc được thưởng. Một bước đi vòng trong lượt thành công vẫn được đẩy tăng lên, còn bước sẩy chân xuống hố băng trong lượt thất bại không bao giờ bị ép giảm xuống.

<!--en:a3678510-->
Williams đã nhận ra vấn đề này ngay trong bài báo năm 1992 giới thiệu REINFORCE và đề xuất cách khắc phục tại đó: trừ đi một mức tham chiếu – gọi là *mức cơ sở* (baseline) – khỏi lợi tức trước khi nhân trọng số :cite:`Williams.1992`. Các nhà thống kê gọi đây là biến điều khiển phương sai (control variate). Khi trừ đi một đại lượng mà ta đã biết kỳ vọng, ước lượng vẫn giữ nguyên kỳ vọng trong khi phương sai của nó có thể giảm mạnh. Xuất phát từ một sự kiện duy nhất – rằng hàm điểm của hành động do chính chính sách sinh ra có kỳ vọng bằng không – mục này xác định những đại lượng nào được phép trừ đi và mỗi đại lượng triệt tiêu bao nhiêu phương sai khi đo so với gradient chính xác. Các phương pháp actor-critic của chương tiếp theo cũng như các phép cập nhật theo nhóm dùng trong hậu huấn luyện mô hình ngôn ngữ đều chính là bộ ước lượng này với những mức cơ sở khác nhau.

<!--en:b04bfb8d-->
Chúng ta giữ nguyên bài toán mặt hồ lặng, $\gamma = 0.95$ và bảng softmax của :numref:`sec_policygradient`. Trên mặt hồ lặng, mọi hành động đều tác động rõ rệt tới lợi tức; trên mặt băng trơn, thành công chủ yếu nhờ may rủi nên lợi tức nói lên rất ít về bất kỳ hành động đơn lẻ nào (ngay tại điểm khởi đầu đều, :numref:`sec_policygradient` cho thấy kích thước batch ở đó phải lớn gấp khoảng chín lần mới đạt cùng độ chính xác). Mỗi lần cập nhật dùng bốn lượt tương tác – đủ ít để sự chênh lệch về phương sai bộc lộ rõ – và mỗi phép so sánh huấn luyện chạy hai mươi hạt giống ngẫu nhiên, riêng ở cỡ bước lớn nhất thì chạy một trăm hạt giống. Các lượt tương tác bị cắt sau 200 bước. Chỉ những chính sách mắc kẹt trong vòng lặp mới đi lâu đến vậy, và giá trị của chúng gần bằng không nên việc cắt này không làm thay đổi đáng kể trọng số nào; nếu không cắt, các cỡ bước lớn dùng bên dưới sẽ sinh ra những lượt tương tác dài hàng nghìn bước.

<!--en:61f302bc-->
## Đồng nhất thức kỳ vọng bằng không

<!--en:7ac04572-->
Mọi phương pháp trong mục này đều thay đổi trọng số của hàm điểm nhưng phải giữ nguyên kỳ vọng. Một đồng nhất thức từng được dùng trong chứng minh định lý gradient chính sách (:numref:`sec_policygradient`) đảm bảo điều đó; dưới đây ta phát biểu nó cho mọi chính sách khả vi.

<!--en:e462f16d-->
### Bổ đề kỳ vọng bằng không

<!--en:28bca877-->
Đối với bảng softmax, hàm điểm của hành động $a$ tại trạng thái $s$ chỉ có duy nhất một khối khác không, nằm tại các mức ưu tiên của trạng thái $s$:

<!--en:c3f18593-->
Khi lấy trung bình theo hành động của chính chính sách tại $s$, hàm chỉ thị có trung bình bằng $\pi_\theta(a' \mid s)$ và triệt tiêu số hạng thứ hai. Sự triệt tiêu này đúng với mọi chính sách khả vi.

<!--en:9e9cc77a-->
**Bổ đề.** Với mọi trạng thái $s$, $\ \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\ \nabla_\theta \log \pi_\theta(a \mid s) = 0$.

<!--en:be95708e-->
**Chứng minh.** $\sum_a \pi_\theta(a \mid s) \nabla_\theta \log \pi_\theta(a \mid s) = \sum_a \nabla_\theta\, \pi_\theta(a \mid s) = \nabla_\theta \sum_a \pi_\theta(a \mid s) = \nabla_\theta 1 = 0.$ $\blacksquare$

<!--en:74eaf309-->
Diễn đạt bằng lời: tại bất kỳ trạng thái nào, hàm điểm của hành động được lấy mẫu luôn có kỳ vọng bằng không. Khối lượng xác suất mà một hành động thu thêm chính là phần mà các hành động khác mất đi.

<!--en:384e71b5-->
### Đồng nhất thức có điều kiện

<!--en:8ce32343-->
Hệ quả hữu ích còn mạnh hơn đôi chút. Giả sử $c$ là bất kỳ đại lượng nào đã được xác định vào thời điểm tác nhân đứng tại trạng thái $s_t$: một phần thưởng thu được sớm hơn trên quỹ đạo, một hằng số, hoặc một hàm của chính $s_t$. Khi đặt điều kiện trên tiền tố quỹ đạo $(s_0, a_0, r_0, \ldots, s_t)$, giá trị $c$ đã cố định trong khi hành động $a_t$ vẫn ngẫu nhiên, và vì chính sách chỉ phụ thuộc vào $s_t$, kỳ vọng bên trong chính là kỳ vọng được bổ đề bao hàm:

<!--en:4d785fac-->
Do đó, ta có thể nhân bất kỳ hàm điểm nào trong bộ ước lượng REINFORCE với một đại lượng như vậy, hoặc trừ đại lượng đó khỏi trọng số của nó, mà không làm dịch chuyển kỳ vọng. Điều kiện cốt lõi nằm ở tiền tố: bất kỳ đại lượng nào phụ thuộc vào $a_t$ hoặc vào những gì xảy ra sau nó đều không thuộc phạm vi áp dụng.

<!--en:ef33d8d7-->
## Tổng phần thưởng còn lại, mức cơ sở và biến điều khiển phương sai

<!--en:659ba126-->
Đồng nhất thức trên cho phép thực hiện hai phép biến đổi lên trọng số tại bước $t$: lược bỏ các số hạng đã cố định trước $a_t$, và trừ đi một đại lượng đã cố định trước $a_t$. Cả hai phép biến đổi đều không làm thay đổi kỳ vọng. Còn việc chúng có làm giảm phương sai hay không lại là một câu hỏi riêng.

<!--en:331c31a1-->
### Tổng phần thưởng còn lại và tính nhân quả

<!--en:7413758e-->
Trong bộ ước lượng REINFORCE, hàm điểm tại bước $t$ được nhân với lợi tức $R(\tau_i)$ của toàn bộ quỹ đạo, bao gồm cả các phần thưởng thu được trước khi hành động $a_t^i$ được rút mẫu. Những phần thưởng đó đã cố định theo tiền tố, nên theo đồng nhất thức có điều kiện, tích của chúng với hàm điểm tại bước $t$ có kỳ vọng bằng không. Loại bỏ chúng sẽ còn lại

<!--en:3e798be9-->
Đây chính là *tính nhân quả*: một hành động chỉ có thể tác động đến tương lai chứ không thể tác động đến quá khứ. Tổng bên trong bằng $\gamma^t \hat{G}_t$, trong đó

<!--en:60db3d61-->
là *tổng phần thưởng còn lại* (reward-to-go) kể từ bước $t$, tức lợi tức chiết khấu của phần còn lại của lượt tương tác. Bộ ước lượng thuần túy nhân tổng của $T$ hàm điểm với một lợi tức vốn cũng là tổng qua $T$ bước, nên phương sai của nó tăng rất nhanh theo độ dài lượt tương tác khi phần thưởng xuất hiện ở mọi bước; việc bỏ đi các phần thưởng trước đó giúp rút ngắn tổng nhân với từng hàm điểm. Tuy nhiên, tự thân việc bỏ đi một số hạng có kỳ vọng bằng không chưa chắc đã làm giảm phương sai, bởi số hạng bị bỏ có thể tương quan với phần còn lại; các phép đo bên dưới sẽ cho thấy cả hai khả năng.

<!--en:633fae28-->
Các bản lập trình thực tế, kể cả của chúng ta, còn lược bỏ luôn thừa số $\gamma^t$ và chỉ đánh trọng số hàm điểm tại bước $t$ bằng $\hat{G}_t$:

<!--en:fe1073e8-->
Việc bỏ $\gamma^t$ không được đồng nhất thức bảo chứng. Nó tính một lần ghé thăm muộn tới một trạng thái nặng ngang bằng một lần ghé thăm sớm, nên với $\gamma < 1$, kỳ vọng của :eqref:`eq_rtg` bị nghiêng lệch khỏi $\nabla_\theta J$. :citet:`Thomas.2014` đã chỉ ra độ chệch này trong các thuật toán actor-critic, và :citet:`Nota.Thomas.2020` chứng minh rằng phép cập nhật đó thậm chí không phải là gradient của bất kỳ hàm mục tiêu nào. Tại chính sách được khảo sát bên dưới, góc nghiêng này vào khoảng tám độ (cosin bằng $0.991$) và vector kỳ vọng dài gấp khoảng $1.4$ lần (bài tập :exref:`ex_baselines-reward-to-go-taken-apart`). Chúng ta vẫn giữ quy ước này – vốn được các phương pháp xây dựng trên bộ ước lượng này dùng chung – và đo đạc cả hai phiên bản.

<!--en:f78f8c78-->
Tổng phần thưởng còn lại ở mọi bước thu được chỉ từ một lượt quét ngược cho mỗi lượt tương tác, $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$, xuất phát từ giá trị không ngay sau bước cuối cùng. Hàm `backward_scan` chạy hệ thức truy hồi này cho bất kỳ vector và hệ số nhân nào (các mục sau sẽ quét những đại lượng khác với hệ số khác) trên từng lượt tương tác do `Batch.episodes` của :numref:`sec_policygradient` cung cấp, còn `reward_to_go` áp dụng nó cho các phần thưởng với hệ số $\gamma$:

<!--en:f1e0afa7-->
### Mức cơ sở

<!--en:7c5f1810-->
Phép biến đổi thứ hai là phép trừ. Bất kỳ đại lượng $b$ nào được xác định bởi tiền tố quỹ đạo cho đến $s_t$, dù là hằng số hay một hàm $b(s_t)$ của trạng thái hiện tại, đều có thể trừ khỏi tổng phần thưởng còn lại:

<!--en:aac9fe65-->
Đại lượng $b$ như vậy được gọi là *mức cơ sở*. Số hạng dôi ra là $b(s_t)$ nhân với hàm điểm, vốn có kỳ vọng bằng không theo đồng nhất thức có điều kiện, nên :eqref:`eq_pg_baseline` và :eqref:`eq_rtg` có cùng kỳ vọng.

<!--en:0e435392-->
Trên mặt hồ, không có tổng phần thưởng còn lại nào âm, nên nếu thiếu mức cơ sở thì không hành động được lấy mẫu nào từng bị ép giảm xuống. Trừ đi một giá trị nằm gần mức tổng phần thưởng còn lại điển hình sẽ gán trọng số dương cho những phần tiếp nối làm tốt hơn mức điển hình và trọng số âm cho những phần làm kém hơn. Nếu kỳ vọng không đổi thì việc học thay đổi bằng cách nào? Thông qua phương sai, điều mà tiểu mục tiếp theo sẽ tính toán. Vậy tại sao không trừ luôn ước lượng của $Q(s_t, a_t)$, bộ dự đoán tốt nhất cho trọng số đó? Bởi nó phụ thuộc vào $a_t$, khiến đồng nhất thức không còn hiệu lực và làm lệch kỳ vọng (bài tập :exref:`ex_baselines-admissible`).

<!--en:50a04b06-->
### Biến điều khiển phương sai

<!--en:f39b095f-->
Phép trừ mức cơ sở là một trường hợp cụ thể của một phương pháp tổng quát trong ước lượng Monte Carlo. Giả sử ta cần tính $\mathbb{E}[X]$, và mỗi mẫu còn đi kèm một đại lượng tương quan $Y$ đã biết trước kỳ vọng. Với số vô hướng $c$ bất kỳ, đặt

<!--en:2c3d53da-->
Vì $\mathbb{E}[Y-\mathbb{E}[Y]]=0$, bộ ước lượng $X_c$ có cùng kỳ vọng với $X$ với mọi $c$. Phương sai của nó là

<!--en:b6bae1d5-->
một tam thức bậc hai theo $c$, đạt cực tiểu tại

<!--en:d5203bfa-->
Thay $c^*$ ngược trở lại cho phương sai còn $(1 - \mathrm{corr}^2)\, \textrm{Var}(X)$, trong đó $\mathrm{corr}$ là hệ số tương quan giữa $X$ và $Y$. Tương quan mạnh cho phép giảm phương sai rất lớn: tại $\mathrm{corr}=0.9$, phương sai giảm đi khoảng năm lần, trong khi tại $\mathrm{corr}=0$ phương sai giữ nguyên. Đại lượng $Y$ được gọi là *biến điều khiển phương sai* cho $X$.

<!--en:60c07ccb-->
Đối với gradient chính sách, chọn $X = \hat{G}_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ và $Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$. Theo bổ đề, $\mathbb{E}[Y\mid s_t]=0$, và việc đặt $c=b(s_t)$ khôi phục lại :eqref:`eq_pg_baseline`: mức cơ sở chính là một biến điều khiển phương sai được xây dựng từ hàm điểm. Hệ số tốt nhất là $c^*$, tính riêng cho từng trạng thái; khi hàm điểm nhận giá trị vector, tích vô hướng thay thế phép nhân thông thường và cho ra mức cơ sở tối ưu $b^*$ của bài tập :exref:`ex_baselines-optimal-constant-baseline`. :citet:`Greensmith.Bartlett.Baxter.2004` phát triển phân tích này cho các phương pháp gradient chính sách.

<!--en:31c62bf6-->
Trường hợp nhỏ nhất đã cho thấy độ lớn của hiệu ứng này. Xét bài toán một bước của :numref:`fig_rl_score_ascent`: một hành động $a$ rút từ phân phối chuẩn $\mathcal{N}(a; \mu, 1)$ tại $\mu = 0$, và phần thưởng $R(a)=0.4+2e^{-(a-2)^2/2}$. Phần thưởng kỳ vọng là $J = \mathbb{E}[R] = 0.92$, hàm điểm theo $\mu$ là $a - \mu = a$, và gradient chính xác là $\mathrm{d}J/\mathrm{d}\mu = 0.52$. Ước lượng một mẫu $R(a)\,a$ có đúng kỳ vọng này nhưng độ lệch chuẩn lên tới $1.34$, lớn hơn gấp hai lần rưỡi đại lượng mà nó ước lượng. Trừ đi phần thưởng trung bình, $(R(a) - 0.92)\,a$, giúp cắt giảm độ lệch chuẩn xuống $0.69$. Hằng số tốt nhất là $b^* = \mathbb{E}[R(a)\,a^2] / \mathbb{E}[a^2] = 1.18$, cao hơn phần thưởng trung bình vì các hành động xa điểm không vừa có hàm điểm lớn vừa có phần thưởng lớn trong bài toán này; nó chỉ để lại $1-\mathrm{corr}^2 = 0.23$ phần phương sai so với khi không dùng mức cơ sở (:numref:`fig_rl_variance_reduction`).

<!--en:95b9a87d-->
![Hai cách giảm nhiễu cho bộ ước lượng hàm điểm. (a) Trong một lượt tương tác nhiều bước, các phần thưởng thu được trước một hành động có tích kỳ vọng bằng không với hàm điểm của hành động đó, nên chỉ còn lại tổng phần thưởng còn lại $\hat G_3$. (b) Trên bài toán một bước của :numref:`fig_rl_score_ascent`, việc trừ phần thưởng trung bình cắt giảm độ lệch chuẩn của ước lượng một mẫu từ $1.34$ xuống $0.69$; cả hai biểu đồ tần suất đều được cắt ở phân vị thứ 1 và thứ 95. (c) Phương sai theo mức cơ sở hằng số $b$ là một đường parabol, đạt cực tiểu tại $b^* = 1.18$, nơi chỉ còn lại $0.23$ phần phương sai tại $b = 0$.](../img/mdl-rl-variance-reduction.svg)

<!--en:5d30aca9-->
### Hàm lợi thế và mức cơ sở học được

<!--en:eb3c70c4-->
Trên mặt hồ, một hằng số duy nhất không thể phù hợp cho mọi trạng thái: ô nằm ngay sát đích có tổng phần thưởng còn lại kỳ vọng cao hơn hẳn ô xuất phát. Mức cơ sở phụ thuộc trạng thái tự nhiên nhất chính là giá trị của trạng thái đó. Theo :numref:`sec_valueiter`, $V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a)$ là trung bình theo chính sách của giá trị các hành động. *Lợi thế* (advantage) của một hành động đo lường mức độ hành động đó tốt hơn mức trung bình ấy bao nhiêu,

<!--en:eb12b62b-->
Kỳ vọng của lợi thế bằng không theo đúng hệ thức vừa nêu. Lợi thế dương đánh dấu một hành động vượt lên trên mức trung bình của chính sách tại $s$. Vì $\mathbb{E}[\hat{G}_t \mid s_t, a_t] = Q^{\pi_\theta}(s_t, a_t)$, trọng số $\hat G_t - V^{\pi_\theta}(s_t)$ là một mẫu của lợi thế của hành động đã thực hiện, nên phép cập nhật đẩy tăng những hành động vượt mức trung bình của trạng thái và kéo giảm phần còn lại.

<!--en:1b488bcc-->
Ta không biết $V^{\pi_\theta}$, nhưng có thể ước lượng nó từ chính các batch dữ liệu đó. Hãy duy trì một bảng $\hat{V}(s)$, và sau mỗi batch hãy dịch chuyển mục của mọi trạng thái vừa ghé thăm về phía tổng phần thưởng còn lại quan sát được tại đó,

<!--en:5d2afa11-->
với cỡ bước $\eta_V$. Đây là thuật toán REINFORCE có mức cơ sở :cite:`Williams.1992`. Bảng giá trị được khớp bằng hồi quy trên các tổng phần thưởng Monte Carlo, tức các giá trị tổng phần thưởng còn lại của những lượt tương tác hoàn chỉnh. Nếu xây dựng mục tiêu từ các dự đoán của chính $\hat{V}$ ở một bước sau đó, ta sẽ thu được các phương pháp actor-critic của :numref:`chap_deep_rl`, nơi ước lượng lợi thế rút gọn về $\hat{G}_t - \hat{V}(s_t)$ khi không dùng ước lượng từ dự đoán kế tiếp.

<!--en:381d306c-->
## Quy tâm, co giãn tỷ lệ và chuẩn hóa

<!--en:33986c4a-->
Người làm thực hành thường chuẩn hóa các trọng số của mỗi batch hoặc so sánh các mẫu trong cùng một nhóm với nhau, đồng thời mọi bản lập trình đều phải quyết định chia tổng mất mát cho đại lượng nào. Mỗi lựa chọn hoặc làm thay đổi bản thân bộ ước lượng hoặc chỉ làm đổi tỷ lệ của nó, và hai hiệu ứng này rất dễ bị nhầm lẫn. Để phân biệt rạch ròi chúng, ta cần một chính sách cố định đã biết trước gradient chính xác.

<!--en:4cbf63b6-->
Chúng ta dựng lại chính sách thăm dò `probe` giống hệt như trong :numref:`sec_policygradient`, bằng `d2l.train_reinforce_tabular` với đúng mười sáu bước cập nhật, mỗi bước mười sáu lượt tương tác. Giá trị của nó $J(\theta)=V^{\pi_\theta}(s_0)$ là phần tử đầu tiên trong nghiệm của hệ phương trình tuyến tính $V = r_\pi + \gamma P_\pi V$ ở :numref:`sec_valueiter`, với $P_\pi(s' \mid s) = \sum_a \pi_\theta(a \mid s)\, P(s' \mid s, a)$ và $r_\pi(s) = \sum_a \pi_\theta(a \mid s)\, r(s, a)$. Thuộc tính `probe.probs` đọc $\pi_\theta$ từ chính sách thăm dò, còn `mdp.policy_value(pi_np)` giải hệ này trong NumPy và trả về $V^{\pi_\theta}$ tại mọi trạng thái – tức mức cơ sở trạng thái chính xác:

<!--en:5151054a-->
Hàm `exact_gradient` lấy đạo hàm `d2l.policy_objective` của :numref:`sec_policygradient` – chính hệ phương trình đó được viết bằng mảng của framework – tại bảng mức ưu tiên của chính sách thăm dò. Hàm nhận bảng phần thưởng `r` làm đối số nên cũng dùng được cho bài toán phần thưởng biến đổi ở đoạn sau:

<!--en:568cf6bb-->
Giá trị in ra $J(\theta) = 0.313$, đặt cạnh mức tối đa khả dĩ $\gamma^5 \approx 0.77$, chính là giá trị của chính sách thăm dò trong :numref:`sec_policygradient`. Gradient chính xác của nó là mốc tham chiếu cho mọi phép đo dưới đây.

<!--en:81cb41df-->
### Quy tâm theo batch so với co giãn theo phương sai

<!--en:4971e47a-->
Một biến thể phổ biến chuẩn hóa các giá trị tổng phần thưởng còn lại bên trong từng batch. Hãy gom mọi $\hat{G}_t^i$ trong batch hiện hành, tính trung bình $\bar{R}$ và độ lệch chuẩn $\sigma$ của chúng, rồi dùng

<!--en:d9cb34ed-->
thay cho $\hat{G}_t^i$, trong đó hằng số $10^{-8}$ giúp tránh phép chia cho không. Phép trừ $\bar{R}$ đóng vai trò một mức cơ sở: nó thay đổi trọng số tương đối giữa các mẫu và có thể làm đổi hướng của ước lượng. Vì $\bar{R}$ được tính từ chính batch đó, nó phụ thuộc yếu vào các hành động được lấy mẫu; tiểu mục tiếp theo sẽ tính độ chệch phát sinh cho trường hợp trọng số theo từng quỹ đạo, còn bài tập :exref:`ex_baselines-batch-centering` xét trường hợp trọng số theo từng bước dùng ở đây.

<!--en:cdc80d56-->
Phép chia cho $\sigma + 10^{-8}$ nhân toàn bộ ước lượng của batch với cùng một số dương, nên trong phạm vi một batch nó hoạt động như một cỡ bước tự thích nghi với độ trải rộng của phần thưởng chứ không phải một mức cơ sở. Qua nhiều batch, hệ số nhân này ngẫu nhiên và tương quan với chính batch đó, khiến cập nhật kỳ vọng cũng bị nghiêng đi; bài tập :exref:`ex_baselines-sigma-objective` phân tích hiệu ứng liên quan khi $\sigma$ khác nhau giữa các prompt. Trên mặt hồ, $0\leq\hat{G}_t\leq1$ kéo theo $\sigma\leq1/2$, nên ở cùng một cỡ bước cố định, chuẩn hóa tạo ra các bước dài gấp ít nhất hai lần so với chỉ quy tâm; bên dưới ta đo được khoảng ba lần. Hàm `standardize` lập trình :eqref:`eq_pg_normalized`:

<!--en:4e24b8a9-->
### Mức cơ sở bỏ một mẫu

<!--en:2aab77ce-->
Trung bình của batch bao gồm cả chính mẫu bị trừ. Quy tâm kiểu bỏ một mẫu (leave-one-out) loại bỏ sự tự phụ thuộc này bằng cách lấy trung bình của các quỹ đạo *còn lại* làm mức cơ sở cho mỗi quỹ đạo,

<!--en:6c517835-->
Các quỹ đạo được lấy mẫu độc lập nên $b_i$ độc lập với quỹ đạo $i$, và đồng nhất thức kỳ vọng bằng không có điều kiện áp dụng trực tiếp mà không cần hiệu chỉnh: bộ ước lượng hoàn toàn không chệch ở mọi kích thước batch. Các trọng số của nó chính là trọng số quy tâm theo $\bar{R}$ được nhân tỷ lệ,

<!--en:ae166cad-->
do đó quy tâm thông thường với trọng số theo từng quỹ đạo sẽ nhân kỳ vọng của bộ ước lượng với $(n-1)/n$, tức còn một nửa khi $n = 2$. Ta kiểm chứng cả hai khẳng định trên một bài toán đủ nhỏ để liệt kê vét cạn: hai trạng thái được đi qua theo thứ tự, mỗi trạng thái có hai hành động, phần thưởng tra từ bảng. Hàm `leave_one_out` tính các trọng số $R_i - b_i$ của một batch:

<!--en:122a056d-->
Ô mã tiếp theo tính gradient chính xác `g` từ bốn quỹ đạo khả dĩ cùng kỳ vọng chính xác của cả hai bộ ước lượng trên toàn bộ mười sáu batch có thứ tự gồm hai quỹ đạo:

<!--en:6f85c8c0-->
Cả hai đồng nhất thức đều khớp tới độ chính xác máy. :citet:`Kool.Hoof.Welling.2019` đã đề xuất mức cơ sở bỏ một mẫu cho REINFORCE khi lấy nhiều mẫu trên mỗi đầu vào, và dưới tên gọi RLOO, phương pháp này được dùng để hậu huấn luyện các mô hình ngôn ngữ :cite:`Ahmadian.Cremer.Galle.ea.2024`: lấy mẫu $n$ phản hồi cho một prompt rồi gán trọng số cho mỗi phản hồi bằng phần thưởng của nó trừ đi phần thưởng trung bình của $n-1$ phản hồi còn lại.

<!--en:2adc7917-->
### Nhóm đóng vai trò batch

<!--en:33ec5a6e-->
Trên mặt hồ, mọi lượt tương tác đều xuất phát từ cùng một ô nên một giá trị trung bình batch dùng chung được cho tất cả. Tác vụ bộ kiểm chứng của :numref:`sec_mdp` lại khác: có bốn prompt số học, chín phản hồi ứng viên dùng chung và một bộ kiểm chứng trả thưởng một cho câu trả lời đúng; chính sách tham chiếu thành công với xác suất $0.062$, và không chính sách nào vượt quá được $0.5$ vì hai prompt không có ứng viên đúng nào. Mỗi prompt là một trạng thái bắt đầu riêng với tỷ lệ thành công riêng, nên mức cơ sở phải được tính theo từng prompt. Hàm `verifier_step` của :numref:`sec_policygradient` lấy mẫu $K$ phản hồi cho mỗi prompt và nhân hàm điểm $\mathbf{e}_y - \pi(\cdot \mid x)$ của từng phản hồi $y$ với một hàm của $K$ phần thưởng. Chính $K$ phản hồi cho cùng một prompt – tức *nhóm* (group) – cung cấp mức cơ sở đó.

<!--en:248bd1dc-->
Với phần thưởng chỉ nhận giá trị không và một, phép quy tâm theo trung bình nhóm có dạng rất gọn. Nếu $k$ trong số $K$ phản hồi là đúng thì trung bình nhóm bằng $k/K$, nên mỗi phản hồi đúng nhận trọng số $1 - k/K$ còn mỗi phản hồi sai nhận $-k/K$. Khi chưa có mức cơ sở, phản hồi sai nhận trọng số bằng không; giờ đây nó bị ép giảm xuống, và bị ép càng mạnh khi chính sách vốn đã thành công càng thường xuyên trên prompt đó. Chia tiếp cho độ lệch chuẩn của nhóm là $\sqrt{\hat p(1 - \hat p)}$ với $\hat p = k/K$ sẽ biến hai trọng số thành

<!--en:c8732a52-->
Với $K = 16$ và hai câu trả lời đúng, mỗi phản hồi đúng nhận khoảng $+2.65$ còn mỗi phản hồi sai nhận khoảng $-0.38$: một lần thành công hiếm hoi trên prompt khó nhận được lực đẩy rất lớn. Một nhóm mà mọi phản hồi đều đạt điểm như nhau – cùng sai hết hoặc cùng đúng hết – không có gì để đối chiếu nên gán trọng số bằng không cho mọi phản hồi; :numref:`sec_exploration` đã đếm tần suất xảy ra tình huống đó.

<!--en:ef73bc8a-->
Trọng số đã chuẩn hóa của phản hồi $j$ trong nhóm của nó là

<!--en:146bad4f-->
trong đó $\bar{R}$ và $\sigma$ là trung bình và độ lệch chuẩn của $K$ phần thưởng trong nhóm. Đây chính là dạng theo từng quỹ đạo của :eqref:`eq_pg_normalized`, với prompt đóng vai trò trạng thái bắt đầu và nhóm đóng vai trò batch: mỗi phản hồi có một phần thưởng được chuẩn hóa, thay vì một tổng phần thưởng còn lại ở từng bước. Đó là trọng số của thuật toán tối ưu chính sách tương đối theo nhóm (Group Relative Policy Optimization – GRPO) :cite:`Shao.Wang.Zhu.ea.2024`, và `group_step` chính là `verifier_step` sử dụng `standardize` làm hàm tính trọng số:

<!--en:cfff1b19-->
Trung bình nhóm bao gồm cả phần thưởng của chính phản hồi đang xét, nên theo phép tính bỏ một mẫu ở trên, cập nhật quy tâm theo nhóm có kỳ vọng bằng $(K-1)/K$ lần gradient thực. Ta kiểm tra chính xác điều này cho các nhóm cỡ hai mà không chia cho $\sigma$. Ô mã dưới đây tính hàm điểm của mọi phản hồi (`Sv`), gradient chính xác của xác suất thành công trên từng prompt dưới dạng tổng chín số hạng $\sum_y \pi(y \mid x)\, r(x, y)\, (\mathbf{e}_y - \pi(\cdot \mid x))$ (`gv`), và trung bình chính xác của phép cập nhật đã quy tâm trên mọi cặp phản hồi có thứ tự (`u`):

<!--en:f134a051-->
Độ chệch này quan trọng đến mức nào? Tại $K=1$, thừa số bằng không: trung bình nhóm trùng với phần thưởng của chính phản hồi đó, mọi trọng số đều bằng không, và chính sách đứng yên dù gradient của nó khác không. Với $K \geq 2$, thừa số này chỉ làm co ngắn bước cập nhật. Phép quét dưới đây cố định ngân sách ở mức $6{,}400$ phản hồi được chấm điểm cho mỗi prompt, nên nhóm nhỏ hơn sẽ thực hiện nhiều bước hơn ($3{,}200$ bước ở $K = 2$, $200$ bước ở $K = 32$):

<!--en:617dbd61-->
Tại $K=1$, chính sách giữ nguyên điểm tham chiếu $0.062$ đúng như dự đoán, còn mọi $K\geq2$ đều chạm trần $0.5$ trong cùng ngân sách trên cả mười hạt giống mà chúng ta thử nghiệm. Nhóm phản hồi cung cấp phép so sánh theo từng prompt mà nếu không có nó ta sẽ phải dùng tới một bảng giá trị học được. Việc chia cho $\sigma$ theo từng prompt còn tạo ra một hiệu ứng nữa chưa bộc lộ ở ví dụ này: nó làm thay đổi việc phép cập nhật ưu tiên những prompt nào (bài tập :exref:`ex_baselines-sigma-objective`).

<!--en:b9ec0747-->
### Mẫu số của hàm mất mát

<!--en:627987d4-->
Tổng kép trong :eqref:`eq_rtg` chạy qua các lượt tương tác và các bước thời gian, và khi lập trình ta buộc phải chia nó cho một đại lượng nào đó. Chia cho số lượt tương tác $n$ cho ra đúng công thức ấy. Chia cho tổng số bước sẽ co giãn mỗi batch theo nghịch đảo độ dài lượt tương tác trung bình của nó, vốn thay đổi khi chính sách tốt dần lên. Chia từng lượt tương tác cho độ dài riêng của nó sẽ đánh lại trọng số giữa các lượt và có thể làm đổi hướng gradient. Chia cho một hằng số cố định chỉ làm thay đổi tỷ lệ. Chúng ta tính cả bốn cách trên cùng một batch gồm bốn lượt tương tác có độ dài khác nhau; hàm `agg` cộng dồn các hàm điểm của batch `b` dưới chính sách `pi` bằng `d2l.tabular_score` của :numref:`sec_policygradient`, mỗi bước được nhân với tổng phần thưởng còn lại và hệ số theo bước `scale`:

<!--en:fe4b6958-->
Ba trong bốn vector gradient song song với nhau nhưng chênh nhau tới một bậc độ lớn; riêng phiên bản chia theo độ dài từng lượt bị nghiêng lệch khỏi ba phiên bản kia. Hàm `policy_step` của :numref:`sec_imitation` chia cho tổng số bước – tức lựa chọn thứ ba – nên vòng lặp huấn luyện bên dưới nhân lại tỷ lệ các trọng số để khôi phục lựa chọn thứ nhất. Huấn luyện mô hình ngôn ngữ cũng đứng trước đúng lựa chọn này khi phản hồi ứng với lượt tương tác còn token ứng với bước thời gian: GRPO chia mỗi phản hồi cho độ dài riêng của nó, DAPO chia cho tổng số token :cite:`Yu.Zhang.Zhu.ea.2025`, còn Dr. GRPO chia cho một hằng số – lựa chọn duy nhất co giãn mọi batch theo cùng một hệ số :cite:`Liu.Chen.Li.ea.2025`.

<!--en:9a39e3c4-->
## So sánh năm bộ ước lượng

<!--en:c9bad0fa-->
Giờ đây chúng ta đã có năm cách đánh trọng số cho hàm điểm tại bước $t$. Những cách nào làm giảm phương sai, và giảm được bao nhiêu? Trước hết ta trả lời câu hỏi này tại một chính sách cố định – nơi đã biết gradient chính xác – rồi sau đó xét trong quá trình huấn luyện.

<!--en:192ed29b-->
### Bộ ước lượng tại một chính sách đóng băng

<!--en:c4f6a8b2-->
Năm cách đánh trọng số đó là:

<!--en:001b7aaf-->
1. **Lợi tức quỹ đạo** $R(\tau)$, bộ ước lượng REINFORCE không chệch được trình bày ở đầu mục này.

<!--en:9e6eb192-->
2. **Tổng phần thưởng còn lại** $\hat{G}_t$ như trong :eqref:`eq_rtg`, đã lược bỏ thừa số $\gamma^t$.

<!--en:08296160-->
3. Tổng phần thưởng còn lại **đã quy tâm** $\hat{G}_t - \bar{R}$, với $\bar{R}$ là trung bình trên toàn bộ các bước của batch.

<!--en:f8ae4c0d-->
4. Tổng phần thưởng còn lại **đã chuẩn hóa** :eqref:`eq_pg_normalized`.

<!--en:f77174ec-->
5. **Mức cơ sở giá trị** $\hat{G}_t - V(s_t)$: tại chính sách cố định là $V^{\pi_\theta}$ chính xác từ phép giải hệ tuyến tính mà ở đây ta tính được dễ dàng; trong huấn luyện là bảng học được $\hat{V}$ của :eqref:`eq_value_baseline`.

<!--en:fd2fd487-->
Hàng thứ sáu, **nhân quả** (causal), đánh trọng số hàm điểm tại bước $t$ bằng $\gamma^t \hat{G}_t$ – bộ ước lượng không chệch thu được từ lập luận nhân quả; hàng này giúp tách bạch hiệu ứng bỏ phần thưởng quá khứ khỏi hiệu ứng bỏ $\gamma^t$.

<!--en:e2aef09a-->
Giữ cố định chính sách thăm dò, chúng ta rút $2{,}000$ batch gồm bốn lượt tương tác và tính mọi bộ ước lượng trên từng batch. Hàm `estimate` cộng các hàm điểm có trọng số của một batch bằng `d2l.tabular_score` rồi chia cho số lượt tương tác như trong :eqref:`eq_rtg`; `discounted` nhân mỗi tổng phần thưởng còn lại với $\gamma^t$, tính $t$ từ đầu lượt tương tác của nó; `weightings` ánh xạ mỗi tên gọi sang một hàm theo batch, tổng phần thưởng còn lại và bảng giá trị (`per_step` lặp lại lợi tức của mỗi lượt qua các bước của nó). Hàm `stats` tính ba cột được in ra. Hai cột `|mean|/|grad J|` và `cos` cho biết tỷ lệ độ lớn và hướng của kỳ vọng bộ ước lượng: độ dài vector trung bình của các mẫu rút được so với $\nabla_\theta J$, cùng cosin góc giữa chúng. Cột `noise` là phương sai tương đối, tức vết của ma trận hiệp phương sai của các mẫu chia cho bình phương độ dài trung bình của chính chúng. Đại lượng này được đo theo kỳ vọng riêng của từng bộ ước lượng vì trọng số chuẩn hóa chính là trọng số quy tâm chia cho $\sigma$, và một bộ ước lượng chỉ bị co giãn tỷ lệ không đáng bị phạt vì tỷ lệ của nó.

<!--en:0b15246c-->
Bài toán mặt hồ chỉ có duy nhất một phần thưởng ở ô đích, nên không có phần thưởng quá khứ nào để lược bỏ. Để thấy tính nhân quả phát huy tác dụng, ô mã lặp lại phép đo với mức phí $0.1$ cho mỗi bước di chuyển từ một ô còn sống. Mọi bước được ghi lại đều là bước di chuyển như vậy, nên trừ $0.1$ khỏi mọi phần thưởng của batch sẽ giữ nguyên các lượt tương tác dưới hàm phần thưởng mới; `costly` là MDP có cùng hạt nhân chuyển trạng thái kèm phần thưởng tính phí này, dùng để cung cấp gradient chính xác và $V^\pi$:

<!--en:bfb65ef8-->
Trên mặt hồ không tính phí, hàng lợi tức và hàng nhân quả trùng khớp từng mẫu một: khi chỉ có một phần thưởng ở cuối lượt thành công, $\gamma^t \hat{G}_t = \gamma^{T-1}$ chính là lợi tức tại mọi bước. Tổng phần thưởng còn lại chỉ khác hai hàng này ở chỗ bỏ $\gamma^t$, với vector trung bình dài gấp khoảng $1.4$ lần và cosin thấp hơn đôi chút. Một bộ ước lượng không chệch lấy trung bình qua $2{,}000$ mẫu có cosin gần $0.997$, nên cột đó chủ yếu phản ánh độ nghiêng này. Cột nhiễu cho thấy thứ tự luôn giữ vững khi lặp lại phép lấy mẫu với các hạt giống khác: mức cơ sở giá trị ít nhiễu nhất, kế đến là quy tâm và chuẩn hóa với mức nhiễu ngang nhau, còn lợi tức và tổng phần thưởng còn lại nhiễu nhất. Quy tâm loại bỏ khoảng 40 phần trăm nhiễu của tổng phần thưởng còn lại, còn mức cơ sở giá trị loại bỏ khoảng một nửa. Quy tâm cũng rút ngắn vector trung bình xuống còn khoảng 0.8 lần so với tổng phần thưởng còn lại, gần với hệ số $(n-1)/n = 3/4$ của quy tâm theo quỹ đạo. Phép chia cho $\sigma$ kéo dài vector trung bình lên khoảng ba lần và giữ nguyên mức nhiễu tương đối như khi quy tâm, đúng với bản chất của một phép đổi cỡ bước.

<!--en:9ce86b21-->
Khi tính phí mỗi bước đi, việc bỏ phần thưởng quá khứ cắt giảm nhiễu của lợi tức đi khoảng ba lần ở đây. Nhưng điều đó không phải lúc nào cũng xảy ra. Các số hạng bị lược bỏ có kỳ vọng bằng không nhưng tương quan với phần còn lại, mà $\textrm{Var}(X+Y) = \textrm{Var}(X) + \textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y)$ hoàn toàn có thể nhỏ hơn $\textrm{Var}(X)$: với mức phí $0.01$ mỗi bước, việc bỏ chúng lại làm tăng nhiễu thêm khoảng một phần sáu (bài tập :exref:`ex_baselines-reward-to-go-taken-apart`). Thứ tự giữa các hàng còn lại cũng gắn với chính sách cụ thể này; tại chính sách đều ban đầu, quy tâm không hề giúp giảm nhiễu (bài tập :exref:`ex_baselines-variance-ordering`).

<!--en:6359d511-->
### Cỡ bước và phương sai trong quá trình huấn luyện

<!--en:be00a4c2-->
Quá trình huấn luyện tích lũy qua nhiều bước cập nhật, và lúc này cỡ bước bắt đầu can dự. Các nhánh thử nghiệm bên dưới dùng chung các hạt giống ngẫu nhiên và chỉ khác nhau ở trọng số truyền vào `policy_step`. Chúng cập nhật bằng SGD thuần túy với cỡ bước $\eta$, bởi Adam tự co giãn từng tọa độ nên sẽ xóa nhòa một phần sự khác biệt về tỷ lệ đang cần khảo sát. Mọi lượt chạy đều cập nhật $\hat{V}$ theo :eqref:`eq_value_baseline`, dù chỉ nhánh mức cơ sở giá trị thực sự sử dụng bảng này. Hàm `entropy` tính trung bình entropy $-\sum_a \pi(a \mid s) \log \pi(a \mid s)$ theo đơn vị nat trên các trạng thái trong batch, nên mỗi trạng thái được tính đúng theo tần suất tác nhân ghé thăm nó:

<!--en:91564d7a-->
Hàm `train` chạy REINFORCE bằng SGD thuần túy với một trong các cách đánh trọng số `weightings` và cỡ bước `eta`. Các đối số còn lại là môi trường và các thiết lập đã cố định ở đầu mục. Vì `policy_step` lấy trung bình trên $N$ bước của batch trong khi bảng chính sách đóng băng lấy trung bình trên $n$ lượt tương tác, việc nhân mọi trọng số với $N/n$ sẽ biến trung bình thứ nhất thành trung bình thứ hai, giúp mỗi nhánh chạy đúng bộ ước lượng mà bảng trên đã đo. Nếu thiếu thừa số này, cỡ bước hiệu dụng sẽ là $\eta\, n/N$, tự phình to khi các lượt tương tác ngắn dần. Khi truyền MDP vào đối số `exact`, `train` thay bảng học được bằng $V^{\pi_\theta}$ chính xác của chính sách sắp cập nhật, được giải mới trước mỗi bước cập nhật giống như ở chính sách đóng băng; ta gọi nhánh này là *mức cơ sở chính xác*. Mỗi lần cập nhật ghi lại tỷ lệ thành công của batch, độ dài bước tham số và entropy dọc theo batch.

<!--en:a86b3202-->
Hàm `table` sao chép bảng mức ưu tiên ra khỏi chính sách, `d2l.plain_sgd` (:numref:`sec_utils`) thay bộ tối ưu Adam của chính sách bằng SGD thuần túy, còn `d2l.run_seeds` (:numref:`sec_utils`) gọi `train` một lần cho mỗi hạt giống rồi xếp chồng các kết quả:

<!--en:de5ef1c3-->
Hàm `train` chạy đồng thời tất cả các hạt giống. Mỗi hạt giống giữ bộ sinh số ngẫu nhiên, môi trường và bảng giá trị riêng, còn quá trình cuộn thu thập dữ liệu lặp qua từng hạt giống vì môi trường bước từng trạng thái một trong Python. Phép cập nhật là một tính toán JAX duy nhất: `sgd_step` thực hiện `policy_step` bằng SGD thuần túy trên một bảng mức ưu tiên, và `jax.vmap` ánh xạ nó qua trục đầu của các hạt giống để một lời gọi đã biên dịch cập nhật mọi bảng cùng lúc. Mỗi hạt giống rút đúng dãy số ngẫu nhiên như khi chạy độc lập:

<!--en:e3b70bbe-->
Khi các hàm phụ trợ đã sẵn sàng, `train` chạy vòng lặp REINFORCE bằng SGD thuần túy qua `num_updates` batch, nhân tỷ lệ mỗi trọng số theo bước từ `weighting(batch, G, V)` với `len(batch) / batch_episodes`, cập nhật bảng giá trị `V` theo :eqref:`eq_value_baseline` (hoặc giải chính xác $V^\pi$ khi `exact` được cung cấp), đồng thời ghi nhận lợi tức trung bình, chuẩn bước tham số và entropy chính sách:

<!--en:e477fe1e-->
Các cách đánh trọng số có tỷ lệ độ lớn khác nhau, nên cùng một $\eta$ chung sẽ tạo ra các bước có độ dài khác nhau, mà riêng độ dài bước đã đủ làm thay đổi tốc độ học. Cân bằng độ dài bước trung bình cũng không gỡ bỏ được sự pha trộn này. Độ dài của một bước bao gồm cả nhiễu của nó, và bước của nhánh có mức cơ sở sẽ co nhỏ lại một khi chính sách thành công, trong khi nhánh không có mức cơ sở vẫn tiếp tục đẩy tăng các hành động mà nó vốn đã chọn; vì thế các nhánh dù được cân bằng về trung bình vẫn bước những quãng dài ngắn khác nhau trong suốt quá trình học. Phép kiểm tra sạch sẽ phải giữ cố định vector cập nhật kỳ vọng. Giá trị chính xác $V^{\pi_\theta}$ đã cố định trước khi rút batch, và bảng học được $\hat{V}$ cũng vậy vì nó chỉ được khớp trên các batch trước đó. Theo đồng nhất thức có điều kiện, tổng phần thưởng còn lại, mức cơ sở giá trị và mức cơ sở chính xác có cùng cập nhật kỳ vọng tại mọi $\theta$, nên ở cùng một $\eta$ chúng chỉ khác nhau duy nhất ở mức nhiễu. Chúng ta chạy cả sáu nhánh tại $\eta = 2$ (`shared`) và chạy lại ba nhánh cùng kỳ vọng này tại $\eta = 16$ trên `num_seeds_large` hạt giống (`large`). Từ điển `setup` gom các thiết lập dùng chung, và kết quả chạy của mỗi nhánh được xếp chồng thành mảng có kích thước (số hạt giống, số lần cập nhật, 3):

<!--en:c789bd0c-->
Tỷ lệ thành công của ba nhánh có chung kỳ vọng tại $\eta = 16$, được làm mượt trên cửa sổ mười lần cập nhật, với mỗi dải màu trải rộng theo khoảng tứ phân vị của các hạt giống quanh đường trung vị:

<!--en:165ba123-->
Hàm `to90` tìm lần cập nhật đầu tiên mà tỷ lệ thành công trên mười lần cập nhật gần nhất đạt 90 phần trăm; dung sai nhỏ giúp hấp thụ sai số làm tròn của mức chín trên mười. Ô mã in ra cho cả hai cỡ bước giá trị trung vị qua các hạt giống kèm hạt giống nhanh nhất và chậm nhất, số lượt chạy không bao giờ chạm mức 90 phần trăm trong vòng 150 lần cập nhật, và độ dài bước trung bình qua các lần cập nhật trước khi lượt chạy đạt 90 phần trăm:

<!--en:06a92d0c-->
Ở cỡ bước dùng chung, thứ tự nhanh chậm thực chất là hiệu ứng của cỡ bước. Nhánh chuẩn hóa cần ít lần cập nhật nhất – khoảng 30 so với 50 đến 70 – nhưng trước khi đạt 90 phần trăm, các bước của nó dài gấp khoảng ba lần so với nhánh quy tâm và hơn một lần rưỡi so với tổng phần thưởng còn lại. Nhánh quy tâm chỉ nhanh ngang lợi tức thuần túy và chậm hơn tổng phần thưởng còn lại – chính đại lượng mà nó quy tâm – bởi nó làm co ngắn bước đi. Ba nhánh có chung kỳ vọng không thể phân biệt được ở cỡ bước nhỏ này: mỗi nhánh đều cần khoảng 50 lần cập nhật.

<!--en:3c7d0e5d-->
Tại $\eta = 16$, ba nhánh tách biệt rõ rệt. Cả ba đều học nhanh hơn so với tại $\eta = 2$, nhưng mức cơ sở chính xác hưởng lợi nhiều nhất: trung vị giảm từ 50 xuống khoảng 20 lần cập nhật, trong khi tổng phần thưởng còn lại chỉ giảm từ 51 xuống khoảng 35. Khác biệt lớn hơn nằm ở các lượt thất bại. Cứ khoảng bảy lượt chạy tổng phần thưởng còn lại thì có một lượt không bao giờ đạt 90 phần trăm, so với không lượt nào ở mức cơ sở chính xác. Hầu như mọi lượt thất bại như vậy đều bị chết kẹt: những bước dài theo hướng nhiễu khiến chính sách trở nên gần như tất định trên một đường đi lặp vòng cho tới hết giới hạn thời gian hoặc lao xuống hố, khiến mọi lượt tương tác về sau đều trả về lợi tức bằng không, mọi trọng số bằng không và chính sách không bao giờ nhúc nhích nữa. Bảng giá trị học được nằm ở khoảng giữa (trung vị 26 lần cập nhật và một trên hai mươi lượt chạy không đạt 90 phần trăm), vì ở cỡ bước lớn này chính sách thay đổi nhanh hơn tốc độ bám đuổi của $\hat{V}$. Cột độ dài bước xác nhận rằng lợi ích thu được không đến từ bước đi dài hơn: trước khi đạt 90 phần trăm, mỗi lần cập nhật của mức cơ sở chính xác chỉ đi xa hơn tổng phần thưởng còn lại tối đa khoảng một phần sáu. Phương sai thấp hơn không làm cho bước nhỏ trở nên tốt hơn – vì nhiều bước nhỏ tự khắc trung bình hóa triệt tiêu nhiễu – mà giúp ta dùng được cỡ bước lớn hơn một cách an toàn (bài tập :exref:`ex_baselines-step-size-confound-quantified`).

<!--en:01cfce7b-->
Tại $\eta = 2$, hạt giống chậm nhất của mỗi nhánh cần số lần cập nhật gấp từ hai đến sáu lần hạt giống nhanh nhất, và tại $\eta = 16$ các lượt chạy không dùng mức cơ sở chính xác còn phân tán rộng hơn nữa. Do đó, chỉ hai mươi hạt giống hoàn toàn có thể đảo lộn thứ tự các trung vị nằm sát nhau. Trong một thí nghiệm riêng với 200 hạt giống mỗi nhánh rồi rút ngẫu nhiên hai mươi hạt giống, trung vị của tổng phần thưởng còn lại và mức cơ sở chính xác tại $\eta = 2$ chênh nhau hơn sáu lần cập nhật ở khoảng một trên bảy lần rút; tại $\eta = 16$, mức cơ sở chính xác có trung vị thấp hơn trong khoảng 49 trên 50 lần rút, nhưng chỉ một hạt giống tổng phần thưởng còn lại đổi hướng cũng có thể xê dịch trung vị của hai mươi hạt giống đi hơn mười lăm lần cập nhật. Vì vậy các nhánh tại $\eta = 16$ được chạy tới 100 hạt giống. Chúng ta báo cáo cả trung vị lẫn khoảng biến thiên, và luôn kiểm tra lại nhận định trên nhiều hạt giống hơn trước khi tin cậy nó :cite:`Henderson.Islam.Bachman.ea.2018,Agarwal.Schwarzer.Castro.ea.2021`.

<!--en:0c01badf-->
Chính sách trở nên tất định tới mức nào dọc theo các trạng thái mà tác nhân ghé thăm?

<!--en:9674362e-->
Tại $\eta = 16$, trung vị entropy dọc theo batch của cả hai nhánh đều sụt từ mức $\ln 4 \approx 1.39$ nat của chính sách đều xuống dưới $0.1$ nat chỉ trong 20 đến 40 lần cập nhật đầu tiên, trong đó tổng phần thưởng còn lại thường sụt sớm hơn. Một lượt chạy bị chết kẹt cũng tất định chẳng kém gì một lượt thành công – xấp xỉ không nat trên con đường mà nó cứ lặp đi lặp lại. Nếu lấy trung bình trên toàn bộ mười sáu trạng thái thì giá trị vẫn nằm trên $0.4$ nat, bởi bốn hố băng và ô đích không bao giờ có hành động nào được thực hiện nên vẫn giữ mức $\ln 4$.

<!--en:724f49a6-->
Giờ ta đã có thể kết luận những trọng số nào được phép dùng, mỗi loại triệt tiêu bao nhiêu phương sai, và làm sao phân biệt một bộ ước lượng tốt hơn với một bước cập nhật dài hơn. Mọi bộ ước lượng ở đây đều tra bảng: mười sáu hàng mức ưu tiên và mười sáu mục của $\hat{V}$. Thế nhưng một chiếc xe trượt trên thanh ray được mô tả bởi bốn số thực và không bao giờ đi qua đúng cùng một trạng thái hai lần; :numref:`sec_deeprl` sẽ thay cả hai bảng đó bằng mạng nơ-ron.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:ca4c1c48-->
Hàm điểm của hành động do chính chính sách sinh ra có kỳ vọng bằng không, và tích của nó với bất cứ đại lượng nào cố định trước hành động đó cũng vậy. Nhờ đó ta có thể lược bỏ các phần thưởng thu được trước đó và trừ đi một mức cơ sở mà không làm đổi gradient kỳ vọng. Mức cơ sở chính là một biến điều khiển phương sai; giá trị trạng thái $V^\pi$ – biến trọng số thành lợi thế lấy mẫu – đã loại bỏ khoảng một nửa nhiễu tại chính sách mà chúng ta đo đạc. Quy tâm lợi tức của mỗi quỹ đạo theo trung bình batch hoặc trung bình nhóm sẽ nhân gradient kỳ vọng với $(n-1)/n$, điều mà phương pháp bỏ một mẫu khắc phục triệt để; quy tâm theo từng bước làm co gradient theo một hệ số khác. Chia cho độ phân tán làm thay đổi cỡ bước, và với phần thưởng nhị phân, trọng số chuẩn hóa theo nhóm của GRPO giúp ép các lần thất bại giảm xuống; một nhóm chỉ có một mẫu không thể học được. Cỡ bước dùng chung luôn ưu ái cách đánh trọng số nào tạo ra bước dài nhất. Khi được so sánh ở cùng một cỡ bước và cùng kỳ vọng, mức cơ sở giá trị chính xác và tổng phần thưởng còn lại học nhanh ngang nhau ở bước nhỏ, nhưng ở bước lớn thì mức cơ sở học nhanh hơn và không bị chết kẹt.

<!--en:2294243a-->
## Bài tập

<!--en:112c73aa-->
1. **Mức cơ sở chấp nhận được.** Đồng nhất thức kỳ vọng bằng không có điều kiện cho phép trừ khỏi $\hat{G}_t$ bất kỳ đại lượng nào đã được xác định khi tác nhân đứng tại $s_t$. Với từng ứng viên dưới đây, hãy cho biết việc trừ nó trong :eqref:`eq_pg_baseline` có giữ nguyên gradient kỳ vọng hay không, và giải thích dựa trên điều kiện đó:
    1. chỉ số thời gian $t$;
    1. tổng $r_0 + \cdots + r_{t-1}$ của các phần thưởng thu được trước bước $t$;
    1. số bước còn lại $T - t$ trong lượt tương tác;
    1. một hàm của trạng thái kế tiếp $s_{t+1}$;
    1. một ước lượng giá trị hành động $\hat{Q}(s_t, a_t)$.

   Đối với ứng viên cuối cùng khi chọn $\hat{Q} = Q^{\pi_\theta}$, hãy tính đóng góp kỳ vọng của bước $t$ sau phép trừ. Kết quả đó nói lên điều gì về các mức cơ sở phụ thuộc vào hành động?
   :exlabel:`ex_baselines-admissible`

<!--en:c1989873-->
1. **Mức cơ sở hằng số tối ưu.** Cố định một trạng thái $s$, viết $\boldsymbol{\psi} = \nabla_\theta \log \pi_\theta(a \mid s)$ cho hàm điểm của hành động được lấy mẫu, và xét bộ ước lượng một bước $(\hat{G} - b)\, \boldsymbol{\psi}$ với hằng số $b$. Kỳ vọng của nó không phụ thuộc vào $b$, nên ta đo nhiễu bằng vết của ma trận hiệp phương sai,

   $$\mathbb{E}\big[\|(\hat{G} - b)\, \boldsymbol{\psi}\|^2\big] - \big\|\mathbb{E}[\hat{G}\, \boldsymbol{\psi}]\big\|^2.$$

    1. Hãy cực tiểu hóa vết này theo $b$ và chứng minh rằng điểm cực tiểu là

       $$b^* = \frac{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\, \hat{G}\big]}{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]}.$$

       Hãy chứng minh rằng mọi giá trị $b$ khác đều cộng thêm đúng $\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]\, (b - b^*)^2$ vào vết, và $b^*$ chính là hệ số $c^*$ của :eqref:`eq_control_variate` cho $X = \hat{G}\, \boldsymbol{\psi}$ và $Y = \boldsymbol{\psi}$, với tích vô hướng thay cho phép nhân vô hướng.
    1. Trong bài toán một bước của :numref:`fig_rl_variance_reduction`, hành động là $a \sim \mathcal{N}(\mu, 1)$ tại $\mu = 0$, nên hàm điểm theo $\mu$ là $a$. Hãy tính $b^*$ cho $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ và xác nhận giá trị $b^* = 1.18$. Tích của mật độ chuẩn tắc với $e^{-(a-2)^2/2}$ tỷ lệ với một mật độ chuẩn khác. Vì sao $b^*$ lớn hơn $\mathbb{E}[R] = 0.92$?
   :exlabel:`ex_baselines-optimal-constant-baseline`

<!--en:3da7fceb-->
1. [code] **Độ chệch của quy tâm theo batch.** ● :numref:`subsec_leave_one_out` suy ra thừa số $(n-1)/n$ làm co gradient kỳ vọng khi quy tâm theo batch ở mức từng quỹ đạo từ đồng nhất thức bỏ một mẫu $R_i - b_i = \frac{n}{n-1}(R_i - \bar{R})$. Lập luận đó chỉ áp dụng cho trọng số theo từng quỹ đạo.
    1. Hãy suy ra thừa số này trực tiếp mà không dùng mức cơ sở bỏ một mẫu. Hãy viết ước lượng đã quy tâm dưới dạng $\frac{1}{n}\sum_{i=1}^n \big(R(\tau_i) - \bar{R}\big)\, \mathbf{S}_i$, trong đó $\mathbf{S}_i$ là tổng hàm điểm của quỹ đạo $i$ còn $\bar{R}$ là lợi tức trung bình của batch, khai triển $\mathbb{E}[\bar{R}\, \mathbf{S}_i]$ thành $n$ số hạng của nó và sử dụng tính độc lập giữa các quỹ đạo. Những số hạng nào có kỳ vọng khác không?
    1. Nhánh quy tâm của `train` lại trừ trung bình của toàn bộ các giá trị tổng phần thưởng còn lại trong batch theo từng bước. Hãy mở rộng phép liệt kê vét cạn cho cách đánh trọng số này. Mỗi quỹ đạo của bài toán hai trạng thái có $\hat{G}_0 = r_0 + r_1$ và $\hat{G}_1 = r_1$ do phép liệt kê không dùng chiết khấu, và hàng $s$ của `S[i]` là hàm điểm của bước thực hiện tại trạng thái $s$. Hãy tính ước lượng kỳ vọng với $n \in \{2, 4, 8\}$ rồi so sánh với `g` thông qua tỷ số chuẩn và cosin.
    1. Hãy giải thích kết quả so sánh đó. Với mỗi bước trong hai bước, những giá trị tổng phần thưởng còn lại nào bên trong trung bình batch có tích kỳ vọng khác không với hàm điểm của bước đó?
   :exlabel:`ex_baselines-batch-centering`

<!--en:9f9c3ceb-->
1. **Hàm mục tiêu chuẩn hóa theo $\sigma$.** ● GRPO chia các phần thưởng đã quy tâm của mỗi nhóm cho độ lệch chuẩn $\sigma$ của nhóm, một lựa chọn được :citet:`Liu.Chen.Li.ea.2025` phân tích. Xét một prompt $x$ có phần thưởng nhị phân, $r = 1$ cho phản hồi đúng và $r = 0$ trong trường hợp ngược lại, trên đó chính sách hiện hành thành công với xác suất $p_x$. Giả sử kích thước nhóm đủ lớn để $\bar{R}$ và $\sigma$ bằng đúng giá trị quần thể $p_x$ và $\sqrt{p_x (1 - p_x)}$.
    1. Hãy tính $\sigma$ tại $p_x = 0.5$ và tại $p_x = 0.9$. Phép chia này khuếch đại cập nhật của prompt thứ hai lên gấp bao nhiêu lần so với prompt thứ nhất?
    1. Gọi $y$ là phản hồi được lấy mẫu. Hãy chứng minh rằng

       $$\mathbb{E}\big[(r - p_x)\, \nabla_\theta \log \pi_\theta(y \mid x)\big] = \nabla_\theta\, p_x.$$

       Từ đó suy ra cập nhật chuẩn hóa theo $\sigma$ leo dốc theo hàm $\sum_x h(p_x)$ với hàm $h$ thỏa mãn $h'(p) = 1/\sqrt{p(1-p)}$, và hãy tìm $h$.
    1. Hãy so sánh $h$ với hàm mục tiêu $\sum_x p_x$ của phép cập nhật không chuẩn hóa. Những prompt nào được tăng trọng số tương đối so với mục tiêu không chuẩn hóa? Đó có phải là cách đánh trọng số mà người làm thực hành mong muốn khi phần lớn prompt trong tập huấn luyện hoặc hầu như luôn giải được hoặc hầu như không bao giờ giải được hay không?
    1. Với một nhóm hữu hạn gồm $K$ phản hồi, một prompt sẽ không đóng góp gradient nào khi cả $K$ phần thưởng đều giống nhau. Hãy tính xác suất của biến cố này với $p_x = 0.9$ và $K = 8$, đồng thời giải thích biến cố ấy kìm hãm sự khuếch đại đối với các prompt có $\sigma$ nhỏ như thế nào.
   :exlabel:`ex_baselines-sigma-objective`

<!--en:078414eb-->
1. [code] **Thứ tự phương sai qua các chính sách khác nhau.** ● Phép so sánh tại chính sách đóng băng của :numref:`subsec_five_estimators` khảo sát một chính sách duy nhất là `probe` sau mười sáu lần cập nhật, nơi $J(\theta) = 0.313$. Hãy lặp lại phép so sánh tại các chính sách đạt được sau $k \in \{0, 8, 32, 64\}$ lần cập nhật thăm dò: thay đổi số vòng lặp huấn luyện `probe`, và tính lại `theta_probe`, `pi_np`, `g_exact` cùng `V_pi` trước khi rút $2{,}000$ batch.
    1. Hãy lập bảng độ nhiễu của năm bộ ước lượng theo $k$. Thứ tự tìm thấy ở mười sáu lần cập nhật có còn giữ nguyên tại mọi chính sách không? Tại chính sách nào thì phép quy tâm ngừng mang lại lợi ích, và vì sao?
    1. Hai bộ ước lượng không có mức cơ sở hành xử ra sao khi $J(\theta)$ tiến gần giá trị cực đại $\gamma^5 \approx 0.77$, và vì sao?
    1. Tại $k = 0$, hãy đếm xem có bao nhiêu batch không chứa lượt thành công nào, và giải thích một batch như vậy đóng góp gì cho từng bộ ước lượng trong năm bộ ước lượng.
   :exlabel:`ex_baselines-variance-ordering`

<!--en:c3fb6458-->
1. [code] **Biến nhiễu cỡ bước.** ● Ở cỡ bước dùng chung, nhánh chuẩn hóa của `train` chạm mốc 90% thành công sau ít lần cập nhật nhất, nhưng nó cũng thực hiện các bước dài nhất. Trên một batch có $\sigma > 0$, trọng số chuẩn hóa :eqref:`eq_pg_normalized` tạo ra đúng bước cập nhật SGD của trọng số quy tâm tại cỡ bước $\eta / (\sigma + 10^{-8})$.
    1. Hãy ghi nhật ký $\sigma$ theo từng batch ở nhánh chuẩn hóa và vẽ đường trung vị qua các hạt giống của $1/(\sigma + 10^{-8})$ theo chỉ số cập nhật, bỏ qua các batch không có lượt thành công nào. Hệ số nhân cỡ bước này thay đổi ra sao khi chính sách tốt dần lên? Điều đó hàm ý gì đối với nỗ lực cân bằng hai nhánh bằng cách chạy nhánh chuẩn hóa ở cỡ bước $\eta$ chia cho trung bình cả lượt chạy của $1/(\sigma + 10^{-8})$?
    1. Hãy lặp lại phép so sánh giữa tổng phần thưởng còn lại, mức cơ sở giá trị và mức cơ sở chính xác tại $\eta \in \{4, 8, 32\}$, rồi vẽ theo $\eta$ cho mỗi nhánh số lần cập nhật trung vị để đạt 90% và tỷ lệ lượt chạy không bao giờ đạt tới mốc đó. Cỡ bước nào là tốt nhất cho từng nhánh? Hãy giải thích vì sao cỡ bước tốt nhất lại tăng lên khi độ nhiễu của bộ ước lượng giảm xuống.
    1. Ngược lại, việc cân bằng độ dài bước sẽ cấp cho nhánh nhiều nhiễu hơn một $\eta$ nhỏ hơn. Hãy chọn cho từng nhánh trong năm nhánh của `shared` một cỡ bước sao cho độ dài bước trung bình qua 40 lần cập nhật đầu tiên vào khoảng $0.6$, và ghi riêng độ dài bước trung bình trước và sau khi mỗi lượt chạy chạm mốc 90%. Những nhánh nào bước dài hơn trong lúc đang học, và vì sao phép so sánh ở cùng độ dài bước trung bình vẫn trộn lẫn phương sai với cỡ bước?
   :exlabel:`ex_baselines-step-size-confound-quantified`

<!--en:6bc444ef-->
1. [code] **Mức cơ sở trạng thái tối ưu.** ●● Bài tập :exref:`ex_baselines-optimal-constant-baseline` đã suy ra mức cơ sở hằng số tối ưu về phương sai tại một trạng thái. Áp dụng cho từng trạng thái, công thức đó cho ra hàm mức cơ sở tối ưu của :citet:`Greensmith.Bartlett.Baxter.2004`, giúp cực tiểu hóa phương sai của số hạng tại một bước đơn lẻ. Bài toán này tính tường minh hàm đó cho chính sách softmax dạng bảng và xét xem khi nào nó cũng tối ưu cho ước lượng theo lượt `estimate`.
    1. Từ hàm điểm softmax, hãy chứng minh rằng

       $$\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2 = 1 - 2\pi_\theta(a \mid s) + \sum_{a'} \pi_\theta(a' \mid s)^2.$$

       Hãy dùng $\mathbb{E}[\hat{G}_t \mid s_t = s, a_t = a] = Q^{\pi_\theta}(s, a)$ để biểu diễn mức cơ sở tối ưu $b^*(s)$ theo $\pi_\theta(\cdot \mid s)$ và $Q^{\pi_\theta}(s, \cdot)$.
    1. Ước lượng của một lượt tương tác cộng các hàm điểm có trọng số qua mọi bước của nó. Hãy chứng minh rằng trong cách tham số hóa dạng bảng, hàm điểm của hai bước tại hai trạng thái khác nhau trực giao với nhau, nhờ đó bình phương chuẩn của ước lượng tách thành tổng từng bước cộng với các số hạng chéo giữa những lần ghé thăm lại cùng một trạng thái. Dưới điều kiện nào của các lượt tương tác thì $b^*(s)$ cực tiểu hóa chính xác vết hiệp phương sai của `estimate`? Môi trường FrozenLake có thỏa mãn điều kiện đó không?
    1. Hãy tính $b^*(s)$ tại `probe` với $Q^{\pi_\theta}$ lấy từ `mdp.backup(V_pi)`, rồi thêm cách đánh trọng số `G - b_star[b.obs]` vào `weightings` trong :numref:`subsec_five_estimators` dưới dạng `lambda b, G, V: G - b_star[b.obs]`. Hãy so sánh độ nhiễu của nó với mức cơ sở chính xác tại `probe` và tại chính sách sau 64 lần cập nhật thăm dò.
    1. Tại những trạng thái nào thì $b^*(s)$ khác biệt nhiều nhất so với $V^{\pi_\theta}(s)$? Dựa vào các trọng số $\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2$, hãy giải thích vì sao một trạng thái gần như tất định lại kéo $b^*(s)$ về phía giá trị hành động của những hành động hiếm khi được chọn, đồng thời liên hệ khoảng chênh giữa hai mức cơ sở với phần phương sai dôi ra tìm được ở bài toán :exref:`ex_baselines-optimal-constant-baseline`a.
   :exlabel:`ex_baselines-optimal-state-baseline`

<!--en:ad2110f7-->
1. [code] **Mổ xẻ tổng phần thưởng còn lại.** ● Trọng số tổng phần thưởng còn lại của :eqref:`eq_rtg` tạo ra hai thay đổi so với lợi tức quỹ đạo: lược bỏ các phần thưởng thu được trước mỗi hành động – điều được đồng nhất thức có điều kiện cho phép – và lược bỏ thừa số $\gamma^t$ – điều không được đồng nhất thức cho phép.
    1. Đặt $\rho(s) = \mathbb{E}\big[\sum_t \mathbf{1}(s_t = s)\big]$ là số lần ghé thăm kỳ vọng tới trạng thái $s$ trong một lượt tương tác. Giống như ở bài toán :exref:`ex_policy-gradient-discount-that-implementations-drop`a, kỳ vọng của :eqref:`eq_rtg` là $\sum_s \rho(s) \sum_a \nabla_\theta \pi_\theta(a \mid s)\,
       Q^{\pi_\theta}(s, a)$, trong khi gradient chính sách lại đánh trọng số các trạng thái bằng $\sum_t \gamma^t \Pr(s_t = s)$. Với giá trị $\gamma$ nào thì hai biểu thức trùng nhau?
    1. Tại `probe`, hãy tính $\rho$ bằng cách giải hệ $\rho = \mathbf{e}_{s_0} + P_\pi^\top \rho$ trên mười một ô không phải hố băng cũng không phải ô đích, lấy $Q^{\pi_\theta}$ từ `mdp.backup(V_pi)` và tính chính xác kỳ vọng của :eqref:`eq_rtg`. Hãy so sánh cosin của nó với `g_exact` cùng độ dài tương đối so với `g_exact` với hàng tổng phần thưởng còn lại trong bảng chính sách đóng băng.
    1. Việc bỏ các phần thưởng sớm hơn tương đương với loại bỏ một số hạng $Y$ có kỳ vọng bằng không khỏi ước lượng $X + Y$. Hãy chứng minh rằng $\textrm{Var}(X) < \textrm{Var}(X + Y)$ khi và chỉ khi $\textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y) > 0$. Hãy lặp lại phép so sánh giữa hàng lợi tức và hàng nhân quả với mức phí $0.01$ mỗi bước thay vì $0.1$, cũng như tại chính sách đạt được sau 64 lần cập nhật thăm dò. Tính nhân quả có luôn làm giảm nhiễu hay không? Hãy giải thích từng trường hợp dựa vào dấu của hiệp phương sai giữa tổng phần thưởng quá khứ và tổng phần thưởng còn lại.
   :exlabel:`ex_baselines-reward-to-go-taken-apart`

<!--en:ebf297c4-->
[Thảo luận](https://d2l.discourse.group/t/36799)

<!--en:dffe2f88-->
Mức cơ sở và giảm phương sai<br>**đồng nhất thức hàm điểm kỳ vọng bằng không · tổng phần thưởng còn lại · mức cơ sở biến điều khiển phương sai · lợi thế và V học được · chuẩn hóa nhóm RLOO và GRPO**

<!--en:533ae521-->
::: {.slide title="Vì sao đánh trọng số bằng lợi tức thô quá nhiễu"}

<!--en:b0445376-->
[Động lực và mô hình tư duy]{.kicker}

<!--en:745d5632-->
- **Trọng số được ăn cả ngã về không:** Lợi tức không âm $R(\tau) \in \{0, \gamma^{T-1}\}$ đẩy các vòng lặp lãng phí bên trong lượt thắng *tăng lên*, trong khi các bước sẩy chân xuống hố nhận trọng số $0$ và không bao giờ bị ép *giảm xuống*.

<!--en:e4bc493e-->
- **Giải pháp biến điều khiển phương sai:** Trừ đi $b(s_t)$ giúp đẩy các hành động trên trung bình lên và kéo các hành động dưới trung bình xuống mà không làm đổi $\mathbb{E}[\hat{u}]$.

<!--en:97f9f7a7-->
::: {.slide title="Bổ đề hàm điểm kỳ vọng bằng không và đồng nhất thức tiền tố"}

<!--en:389cf276-->
[Vì sao trừ mức cơ sở không gây chệch]{.kicker}

<!--en:d9be8a31-->
- **Đồng nhất thức tiền tố có điều kiện:** Với mọi đại lượng $c(s_{0:t}, a_{0:t-1})$ được xác định trước khi lấy mẫu $a_t$, $\mathbb{E}[c\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$.

<!--en:5cff622d-->
- **Quy tắc chấp nhận được:** Mọi đại lượng thuộc tiền tố đều có thể trừ đi mà không gây chệch; bất cứ thứ gì phụ thuộc vào $a_t$ hay $s_{t+1}$ đều làm chệch kỳ vọng.

<!--en:b704994c-->
::: {.slide title="Tính nhân quả và tổng phần thưởng còn lại"}

<!--en:644fd8f5-->
[Lược bỏ phần thưởng quá khứ bằng quét ngược]{.kicker}

<!--en:23971d1c-->
Lược bỏ phần tiền tố $\sum_{t'<t} \gamma^{t'} r_{t'}$ của $R(\tau)$ (có tích kỳ vọng bằng không với hàm điểm ở bước $t$) để lại **tổng phần thưởng còn lại**:

<!--en:238141df-->
- **Quy ước thực tế so với $\gamma^t\hat{G}_t$ chính xác:** Hầu hết các bản lập trình đánh trọng số bước $t$ bằng $\hat{G}_t$ thay vì $\gamma^t\hat{G}_t$ (tính các lần ghé thăm muộn nặng ngang các lần ghé thăm sớm, làm nghiêng kỳ vọng khoảng $\approx 8^\circ$ tại chính sách thăm dò cố định của chúng ta).

<!--en:d58103e5-->
::: {.slide title="Mức cơ sở dưới góc nhìn biến điều khiển phương sai thống kê"}

<!--en:9dcf8809-->
[Cực tiểu hóa phương sai bộ ước lượng]{.kicker}

<!--en:ee75705f-->
Trong ước lượng Monte Carlo cho $\mathbb{E}[X]$, việc trừ đi biến tương quan có kỳ vọng bằng không $c\,(Y - \mathbb{E}[Y])$ giữ nguyên kỳ vọng đồng thời đưa phương sai về một đường parabol theo $c$:

<!--en:0ded1da5-->
- **Hệ số tối ưu $c^* = \textrm{Cov}(X, Y)/\textrm{Var}(Y)$:** Cắt giảm phương sai xuống còn $(1 - \textrm{corr}^2)\,\textrm{Var}(X)$ (giảm gấp $5\times$ khi $\textrm{corr} = 0.9$).

<!--en:88f8c300-->
- **Chuyên biệt hóa cho gradient chính sách:** Đặt $X = \hat{G}_t\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ và $Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ (nơi $\mathbb{E}[Y \mid s_t] = \mathbf{0}$) thu được bộ ước lượng mức cơ sở phụ thuộc trạng thái:
  $$\hat{u} = \frac{1}{n}\sum_{i=1}^n \sum_{t=0}^{T_i-1} \big(\hat{G}_t^i - b(s_t^i)\big)\,\nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$$

<!--en:67492c16-->
::: {.slide title="Trực quan hóa hiệu quả giảm phương sai trên tác vụ 1 bước"}

<!--en:4e7c7a19-->
[Tính nhân quả và đường parabol phương sai]{.kicker}

<!--en:675ba320-->
Trên bài toán Gauss 1 bước $a \sim \mathcal{N}(\mu, 1)$ tại $\mu = 0$ với phần thưởng $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ ($\mathbb{E}[R] = 0.92$, gradient chính xác $0.52$), việc trừ mức cơ sở hằng số $b$ thu hẹp mạnh độ phân tán của bộ ước lượng:

<!--en:22c29961-->
- **Giảm phương sai hơn $4\times$:** Đại lượng thô $R(a)\,a$ có độ lệch chuẩn $1.34$; trừ phần thưởng trung bình $b = 0.92$ giảm một nửa độ phân tán xuống $0.69$, còn điểm tối ưu có trọng số hàm điểm $b^* = \mathbb{E}[R(a)a^2]/\mathbb{E}[a^2] = 1.18$ chỉ để lại $23\%$ phương sai ban đầu.

<!--en:deb2152a-->
::: {.slide title="Giá trị trạng thái và hàm lợi thế"}

<!--en:766c7fa8-->
[Học mức cơ sở phụ thuộc trạng thái]{.kicker}

<!--en:0d30e2f8-->
- **Lợi thế lấy mẫu $\hat{G}_t - V^{\pi_\theta}(s_t)$:** Trừ $V^{\pi_\theta}(s_t)$ giúp quy tâm mọi trạng thái quanh giá trị không – đẩy các hành động có $Q^\pi(s_t, a_t) > V^\pi(s_t)$ lên và kéo các hành động kém hơn xuống.

<!--en:2269b0a4-->
- **Mức cơ sở bảng giá trị trực tuyến:** Duy trì $\hat{V}(s)$ được cập nhật sau mỗi batch qua $\hat{V}(s_t) \leftarrow \hat{V}(s_t) + \eta_V(\hat{G}_t - \hat{V}(s_t))$.

<!--en:be258995-->
::: {.slide title="Quy tâm theo batch so với co giãn theo độ lệch chuẩn"}

<!--en:4ce1d0b2-->
[Tách bạch phép trừ mức cơ sở với phép co giãn cỡ bước]{.kicker}

<!--en:6b61fcc6-->
Trong thực hành, người ta thường chuẩn hóa toàn bộ trọng số tổng phần thưởng còn lại trong mỗi batch qua $\tilde{G}_t^i = (\hat{G}_t^i - \bar{R})/(\sigma + 10^{-8})$:

<!--en:8c5d4127-->
- **Trừ $\bar{R}$ là một mức cơ sở:** Dịch chuyển trọng số tương đối để các quỹ đạo dưới trung bình nhận trọng số âm (kèm hệ số co nhẹ $(n-1)/n$ do tự gộp mẫu).

<!--en:722de56f-->
- **Chia cho $\sigma$ là hệ số nhân cỡ bước thích nghi:** Nhân toàn bộ gradient của batch với $1/\sigma$; trên FrozenLake nơi $\hat{G}_t \in [0, 1]$, ta có $\sigma \leq 0.5$, nên việc chia cho $\sigma$ phóng đại bước SGD lên khoảng $\approx 3\times$.

<!--en:806f5f6d-->
::: {.slide title="Mức cơ sở bỏ một mẫu (RLOO) triệt tiêu độ chệch quy tâm"}

<!--en:a3d299be-->
[Quy tâm theo batch không chệch chính xác]{.kicker}

<!--en:0b38c952-->
Vì trung bình batch $\bar{R} = \frac{1}{n}\sum_{j=1}^n R_j$ chứa cả lợi tức $R_i$ của chính quỹ đạo $i$, quy tâm thông thường làm co gradient kỳ vọng theo thừa số $(n-1)/n$; **mức cơ sở bỏ một mẫu (RLOO)** (Kool và cộng sự, 2019; Ahmadian và cộng sự, 2024) dùng trung bình của $n-1$ quỹ đạo *còn lại*:

<!--en:b629872c-->
- **Không chệch chính xác với mọi $n \geq 2$:** Vì các quỹ đạo độc lập $j \neq i$ không phụ thuộc vào các hành động của $\tau_i$, đẳng thức $\mathbb{E}[b_i \nabla_\theta \log P(\tau_i; \theta)] = \mathbf{0}$ nghiệm đúng tuyệt đối.

<!--en:c95604af-->
::: {.slide title="Tối ưu chính sách tương đối theo nhóm (GRPO)"}

<!--en:9ac9a8b7-->
[Mức cơ sở không cần critic cho mô hình ngôn ngữ]{.kicker}

<!--en:ad635d2f-->
Trong hậu huấn luyện LLM, mỗi prompt $x$ có độ khó riêng $p_x$, nên **GRPO** (Shao và cộng sự, 2024) lấy mẫu một nhóm gồm $K$ phản hồi cho prompt $x$ và dùng chính trung bình cùng độ phân tán của nhóm đó làm mức cơ sở:

<!--en:d1035abb-->
- **Vì sao $K = 1$ không bao giờ học được còn $K \geq 2$ chạm trần:** Tại $K = 1$, $r_1 - \bar{R}_x = 0$ đồng nhất; với mọi $K \geq 2$, quy tâm theo nhóm ép câu trả lời sai xuống ($-k/K$) và đẩy câu trả lời đúng lên ($1 - k/K$), chạm mức trần $0.500$ mà không cần mạng giá trị.

<!--en:e808deff-->
::: {.slide title="Mẫu số hàm mất mát ảnh hưởng thế nào đến hướng và tỷ lệ"}

<!--en:f90d4612-->
[Số lượt tương tác so với tổng số bước và độ dài từng lượt]{.kicker}

<!--en:ce0bf540-->
Khi cộng các hàm điểm có trọng số trên những lượt tương tác có độ dài khác nhau $T_i$ (tổng số bước $N = \sum_{i=1}^n T_i$), bốn mẫu số phổ biến hành xử rất khác nhau:

<!--en:27adba86-->
- **Ba song song, một nghiêng hướng:** Chia cho số lượt $n$, tổng số bước $N$ (DAPO) hoặc một hằng số cố định (Dr. GRPO) đều tạo ra các gradient song song (`cos = 1.000`) chỉ khác nhau về tỷ lệ, trong khi chia mỗi lượt cho độ dài riêng $T_i$ (GRPO) đánh lại trọng số giữa lượt ngắn với lượt dài và làm nghiêng hướng cập nhật (`cos = 0.937`).

<!--en:195ffe22-->
::: {.slide title="Đánh giá sáu bộ ước lượng tại chính sách đóng băng" layout="tall-output"}

<!--en:e9bf0272-->
[Tỷ lệ độ lớn, hướng và phương sai tương đối]{.kicker}

<!--en:3f11e499-->
Đánh giá $2{,}000$ batch gồm 4 lượt tương tác tại chính sách thăm dò đóng băng ($J = 0.313$, nơi $\nabla_\theta J$ và $V^{\pi_\theta}$ chính xác được tìm qua hệ tuyến tính) giúp so sánh độ chệch và nhiễu tương đối $\textrm{tr}(\textrm{Cov})/\|\textrm{mean}\|^2$:

<!--en:a0224a51-->
::: {.slide title="Diễn giải bảng phương sai tại chính sách đóng băng"}

<!--en:be19ce8b-->
[Yếu tố nào giảm nhiễu và khi nào tính nhân quả phát huy tác dụng]{.kicker}

<!--en:597cdbfe-->
- **Mức cơ sở giá trị trạng thái ít nhiễu nhất:** Trừ $V^{\pi_\theta}(s_t)$ cắt giảm hơn một nửa nhiễu tương đối (từ khoảng $12$ xuống dưới $6$) trong khi vẫn giữ nguyên tỷ lệ độ lớn ($1.38$) và hướng (`cos = 0.990`).

<!--en:84b2f4b0-->
- **Quy tâm so với chuẩn hóa:** Quy tâm theo batch cắt giảm nhiễu $\approx 40\%$ kèm hệ số co $(n-1)/n$; chia tiếp cho $\sigma$ giữ nguyên nhiễu tương đối ($7.5$) nhưng làm tăng gấp ba độ dài bước ($3.28$).

<!--en:dbf80a07-->
- **Lược bỏ phần thưởng quá khứ:** Khi có phí $-0.1$ mỗi bước, tính nhân quả cắt giảm nhiễu hơn **$3\times$** ($19.5 \to 5.8$).

<!--en:18f18cd3-->
::: {.slide title="Gỡ rối cỡ bước khỏi phương sai trong huấn luyện" layout="tall-output"}

<!--en:81050056-->
[Cỡ bước nhỏ dùng chung so với cỡ bước lớn]{.kicker}

<!--en:4cdab83a-->
So sánh cả sáu bộ ước lượng dưới SGD thuần túy tại $\eta = 2$ (20 hạt giống) với ba bộ ước lượng cùng kỳ vọng tại $\eta = 16$ (100 hạt giống) phơi bày biến nhiễu cỡ bước:

<!--en:b5fe7f6d-->
- **Tại $\eta = 2$, chuẩn hóa thắng thuần túy nhờ bước dài gấp $3\times$:** Chuẩn hóa đạt $90\%$ thành công sau trung vị $32.0$ lần cập nhật vì chuẩn bước của nó là $0.93$, so với $0.32$ của quy tâm và $0.53$ của tổng phần thưởng còn lại.

<!--en:2d24c3d6-->
::: {.slide title="Phương sai thấp hơn mở khóa các cỡ bước lớn và ổn định"}

<!--en:bc10bc9c-->
[Vì sao mức cơ sở giá trị thắng ở eta = 16]{.kicker}

<!--en:707cae07-->
Giữ vector cập nhật kỳ vọng giống hệt nhau giữa `reward-to-go`, `value baseline` ($\hat{V}$ học được) và `exact baseline` ($V^{\pi_\theta}$) tại $\eta = 16$ cho thấy lợi ích thực sự mà việc giảm phương sai mang lại:

<!--en:e9247ab1-->
- **Hội tụ nhanh hơn mà không chết kẹt:** Tại $\eta = 16$, `exact baseline` đạt $90\%$ thành công sau trung vị **khoảng $20$ lần cập nhật với $0/100$ lượt bị kẹt**.

<!--en:b53ca352-->
- **Chết kẹt nghiêm trọng khi thiếu mức cơ sở:** `reward-to-go` thất bại không chạm nổi $90\%$ ở **khoảng một trên bảy lượt chạy** vì một bước lớn nhiều nhiễu khóa cứng chính sách vào vòng lặp có lợi tức bằng không, nơi mọi trọng số về sau đều bằng $0$.

<!--en:d1c04235-->
::: {.slide title="Sụp đổ entropy chính sách dưới cỡ bước lớn"}

<!--en:3c2cabd2-->
[Chẩn đoán các lượt chết kẹt qua entropy trên batch]{.kicker}

<!--en:a228dc04-->
Theo dõi entropy Shannon $\mathcal{H}(\pi_\theta(\cdot \mid s)) = -\sum_a \pi_\theta(a \mid s)\log\pi_\theta(a \mid s)$ lấy trung bình dọc theo các trạng thái ghé thăm cho thấy các bước lớn làm chính sách trở nên tất định nhanh đến mức nào:

<!--en:eab0e9de-->
- **Từ phân phối đều ($\ln 4 \approx 1.39$ nat) đến tất định ($< 0.1$ nat):** Chỉ trong 20 đến 40 lần cập nhật tại $\eta = 16$, cả hai nhánh đều co sụp về một quỹ đạo gần như tất định.

<!--en:014739af-->
- **Vì sao lượt chết kẹt không bao giờ phục hồi:** Một lượt chạy `reward-to-go` bị kẹt cũng tất định ($\approx 0$ nat) chẳng kém gì lượt thắng – lặp mãi con đường lao xuống hố với entropy bằng không và gradient bằng không.

<!--en:f4fdc111-->
::: {.slide title="Kiểm tra khái niệm: mức cơ sở và giảm phương sai"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:90f1de82-->
Kiểm tra mức độ nắm vững về mức cơ sở chấp nhận được, RLOO và biến nhiễu cỡ bước:

<!--en:44a4199d-->
1. **Mức cơ sở chấp nhận được:** Đại lượng nào sau đây có thể trừ khỏi $\hat{G}_t$ tại bước $t$ mà không làm chệch gradient kỳ vọng: (a) chỉ số bước $t$, (b) số bước còn lại của lượt tương tác $T - t$, hay (c) ước lượng giá trị hành động $\hat{Q}(s_t, a_t)$?

<!--en:c4007f8b-->
2. **Quy tâm so với RLOO:** Trong một batch gồm $n = 4$ lượt tương tác có một lượt tới đích ($R_1 = 0.77$) và ba lượt rơi xuống hố ($R_2 = R_3 = R_4 = 0$), quy tâm theo batch ($R_i - \bar{R}$) và RLOO ($R_i - b_i$) gán những trọng số nào cho lượt thắng và các lượt thua?

<!--en:8f12cea0-->
3. **Đánh giá phép chuẩn hóa:** Tại $\eta = 2$, vì sao kết luận rằng `normalized` là bộ ước lượng gradient có phương sai thấp hơn `value baseline` chỉ vì nó đạt $90\%$ thành công sau ít lần cập nhật hơn lại là sai lầm?

<!--en:557b98b6-->
**Đáp án:**

<!--en:13d43b8e-->
1. Chỉ **(a) chỉ số bước $t$** là chấp nhận được vì nó đã xác định trước khi lấy mẫu $a_t$; cả $T - t$ lẫn $\hat{Q}(s_t, a_t)$ đều phụ thuộc vào hành động được lấy mẫu $a_t$ nên làm chệch kỳ vọng.

<!--en:ae3a026b-->
2. Với $\bar{R} = 0.77/4 = 0.1925$, quy tâm theo batch gán $+0.5775$ cho lượt thắng và $-0.1925$ cho mỗi lượt thua; RLOO nhân các giá trị này với $\frac{n}{n-1} = \frac{4}{3}$, gán $0.77 - 0 = +0.77$ cho lượt thắng và $0 - 0.77/3 = -0.2567$ cho mỗi lượt thua.

<!--en:3122838b-->
3. Phép chia cho $\sigma \leq 0.5$ nhân tốc độ học SGD hiệu dụng lên khoảng $\approx 3\times$; tại chính sách thăm dò đóng băng, `normalized` thực chất có nhiễu tương đối cao hơn ($7.5$) so với `value baseline` ($5.7$).

<!--en:ccb1ad59-->
::: {.slide title="Tóm tắt: giảm phương sai cho gradient chính sách"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:cc748a01-->
| Bộ ước lượng / kỹ thuật | Công thức trọng số $w_t^i$ | Tính chất kỳ vọng và phương sai |

<!--en:4b0e8845-->
| **Lợi tức quỹ đạo** | $R(\tau_i) = \sum_{t'=0}^{T_i-1} \gamma^{t'} r_{t'}^i$ | Không chệch ($\nabla_\theta J$); phương sai cao nhất trên toàn quỹ đạo |

<!--en:d3fdac4b-->
| **Tổng phần thưởng còn lại nhân quả** | $\gamma^t \hat{G}_t^i$ với $\hat{G}_t^i = \sum_{t' \geq t} \gamma^{t'-t} r_{t'}^i$ | Không chệch ($\nabla_\theta J$); lược bỏ phần thưởng quá khứ $r_{<t}$ nhờ bổ đề kỳ vọng bằng không |

<!--en:84727a94-->
| **Mức cơ sở giá trị trạng thái** | $\hat{G}_t^i - V(s_t^i)$ (lợi thế lấy mẫu $A_t^i$) | Bảo toàn kỳ vọng; cắt giảm phương sai tương đối khoảng $\approx 50\%$ trên bài toán hồ băng |

<!--en:6a318c33-->
| **Bỏ một mẫu (RLOO)** | $R(\tau_i) - \frac{1}{n-1}\sum_{j \neq i} R(\tau_j) = \frac{n}{n-1}(R_i - \bar{R})$ | Quy tâm theo batch/nhóm không chệch, không bị hệ số co $(n-1)/n$ |

<!--en:bf628a1e-->
| **Trọng số nhóm GRPO** | $(r(x, y_j) - \bar{R}_x)/(\sigma_x + \varepsilon)$ qua $K \geq 2$ mẫu | Mức cơ sở theo từng prompt không cần critic + co giãn bước thích nghi theo $\sigma_x^{-1}$ |
