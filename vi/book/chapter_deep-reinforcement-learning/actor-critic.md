<!--en:0984934b-->
# Phương pháp actor-critic và lợi tức nhiều bước

<!--en:e10976f8-->
Tác nhân của :numref:`sec_deeprl` học được cách giữ thăng bằng thanh gỗ, nhưng nó học khá muộn. Mỗi lần cập nhật của nó phải chờ trọn tám lượt tương tác, lên tới 4000 bước giữ thăng bằng, rồi mới hỏi từng hành động xem phần còn lại của lượt đó có diễn ra tốt hơn kỳ vọng hay không. Tác nhân Q-learning của :numref:`sec_qlearning` không cần tới sự kiên nhẫn ấy: nó thay đổi một ô trong bảng ngay sau mỗi bước chuyển, dùng chính ước lượng của bản thân về những gì sắp diễn ra để thay cho phần còn lại của lượt tương tác. Liệu một tác nhân gradient chính sách có thể học theo cùng cách đó không?

<!--en:4943fe0b-->
Hoàn toàn có thể, và mảnh ghép nó cần đã nằm sẵn trong tay. Mức cơ sở học được $\hat{V}$ của :numref:`sec_deeprl` vốn được huấn luyện để dự đoán tổng phần thưởng còn lại (reward-to-go), tức tổng chiết khấu của các phần thưởng theo sau một trạng thái. Nếu nó đã dự đoán phần còn lại của lượt tương tác, tác nhân không cần phải chờ lượt kết thúc: một phần thưởng cộng với dự đoán tại trạng thái kế tiếp có thể thay thế cho phần đuôi lấy mẫu. Khi đó chính sách trở thành *actor* và ước lượng giá trị trở thành *critic* của nó. :citet:`Barto.Sutton.Anderson.1983` đã xây dựng cặp mô hình đầu tiên như vậy cho chính bài toán xe đẩy–thanh gỗ này, và thuật ngữ "phần tử critic thích nghi" trong bài báo của họ đã đặt tên cho critic.

<!--en:5053891f-->
Phép thay thế này đánh đổi tính ngẫu nhiên của tương lai lấy sai số của critic. Mục này phân tích chi tiết sự đánh đổi đó: một bước chuyển đơn lẻ có thể cho actor biết điều gì, nên giữ lại bao nhiêu phần của đuôi lấy mẫu, và sự đánh đổi ấy diễn ra như thế nào trên CartPole, nơi sai số của critic hóa ra quan trọng hơn lượng phương sai mà nó loại bỏ. Hầu hết các phương pháp trong phần còn lại của chương đều mang một critic ở dạng nào đó, và bộ ước lượng được xây dựng tại đây, tức tổ hợp hình học giữa các mục tiêu một bước và nhiều bước, chính là bộ ước lượng mà PPO sử dụng.

<!--en:1561e3e6-->
Chúng ta giữ nguyên tác vụ và tác nhân của :numref:`sec_deeprl`. Trạng thái của CartPole gồm bốn con số là vị trí và vận tốc của xe đẩy cùng góc nghiêng và vận tốc góc của thanh gỗ; hai hành động đẩy xe sang trái hoặc sang phải; mỗi bước giữ được thanh gỗ đứng thẳng trả phần thưởng $1$; và mỗi lượt tương tác bị ngắt sau 500 bước, nên lợi tức (return) lớn nhất có thể đạt được là 500. Hệ số chiết khấu là $\gamma = 0.99$. Tác nhân là `ActorCritic.mlp`, gồm một mạng chính sách và một mạng giá trị, mỗi mạng có một tầng ẩn 64 đơn vị và bộ tối ưu hóa Adam riêng. Các lần chạy huấn luyện chính bên dưới thực hiện 150 bước cập nhật, mỗi bước gồm tám lượt tương tác, lên tới 600 000 bước môi trường. Siêu tham số mới `critic_steps` quy định số lượt hồi quy mà critic thực hiện trên mỗi batch, còn `grad_clip` chặn trên chuẩn gradient của actor; cả hai sẽ được giải thích cùng vòng lặp huấn luyện.

<!--en:43e6495a-->
## Lợi thế sai phân thời gian

<!--en:747d6f24-->
### Bootstrap tổng phần thưởng còn lại

<!--en:ab8eec65-->
Để thấy critic có thể thay thế cho đại lượng nào, hãy khai triển một bước của tổng phần thưởng còn lại:

<!--en:019d352c-->
Mức cơ sở học được được hồi quy về phía tổng phần thưởng còn lại, nên $\hat{V}(s_{t+1})$ dự đoán đúng đại lượng mà $\hat{G}_{t+1}$ lấy mẫu. Thay vì chờ mẫu thực tế, chúng ta thế dự đoán vào: $\hat{G}_t \approx r_t + \gamma \hat{V}(s_{t+1})$. Trọng số gắn với hàm điểm tại bước $t$ trước đây là $\hat{G}_t - \hat{V}(s_t)$; sau phép thế, nó trở thành

<!--en:9d170512-->
với $\hat{V}(s_{t+1}) = 0$ khi $s_{t+1}$ là trạng thái kết thúc. *Sai số sai phân thời gian* (*temporal-difference error*, viết tắt là TD) này so sánh hai dự đoán về cùng một lợi tức: một dự đoán đưa ra tại $s_t$, và một dự đoán đưa ra sau đó một bước khi đã nắm trong tay phần thưởng thực tế.

<!--en:2901c000-->
Sai số TD của :numref:`sec_qlearning` có cùng dạng nhưng khác ở một điểm. Q-learning ước lượng tự tiếp nối (bootstrapping) dựa trên hướng đi tiếp tốt nhất là $\max_{a'} \hat{Q}(s', a')$ vì nó ước lượng các giá trị tối ưu; còn ở đây phép tự tiếp nối dùng chính giá trị tiếp diễn của chính sách hiện tại, giống như trong mục tiêu SARSA của mục đó. Mặt nạ kết thúc tuân theo cờ `terminated` chứ không theo `truncated`: giới hạn thời gian chỉ dừng việc quan sát mà không kết thúc bản thân tác vụ, nên giá trị của trạng thái tại điểm cắt thời gian không bằng số không (:numref:`sec_mdp`). Hàm `td_target` tính mục tiêu $r_t + \gamma \hat{V}(s_{t+1})$ cho mọi bước chuyển trong một `Batch`, bản ghi phẳng lưu các bước chuyển và ranh giới lượt tương tác do `d2l.rollout` điền vào (:numref:`sec_policygradient`), từ bất kỳ hàm nào ánh xạ trạng thái sang giá trị. Hàm này trả về một mảng NumPy để gradient của critic không truyền ngược qua mục tiêu.

<!--en:d864a1b0-->
Giống như trong bộ ước lượng tổng phần thưởng còn lại của :numref:`sec_baselines`, bước cập nhật của actor lược bỏ thừa số $\gamma^t$ vốn sẽ chiết khấu các bước muộn trong lượt tương tác mạnh hơn so với các bước đầu.

<!--en:8cc3e9a3-->
### Tính tay một bước chuyển

<!--en:4f71f245-->
Ba con số sau cho thấy trọng số mới nói lên điều gì. Giả sử critic dự đoán $100$ tại mọi trạng thái, tức giá trị $1/(1-\gamma)$ của việc giữ thăng bằng mãi mãi tại $\gamma = 0.99$. Ở một bước mà thanh gỗ vẫn đứng thẳng, $\delta_t = 1 + 0.99 \cdot 100 - 100 = 0$: bước này diễn ra đúng như dự đoán, nên hành động vừa thực hiện không được khuyến khích thêm cũng không bị phạt. Ở bước thanh gỗ bị đổ, lượt tương tác kết thúc, giá trị bootstrap bị che bằng 0 và $\delta_t = 1 - 100 = -99$: hành động làm kết thúc lượt bị kéo giảm rất mạnh.

<!--en:0fd3af25-->
Một critic vừa mới khởi tạo dự đoán giá trị gần $0$ ở khắp mọi nơi. Khi đó mọi bước đều cho $\delta_t \approx 1$, bất kể hành động giữ được thanh gỗ đứng thẳng hay làm rơi nó. Mọi hành động đã thực hiện đều được đẩy tăng lên cùng một lượng, và actor hầu như chưa học được gì cho tới khi critic phân biệt được hai tình huống đó.

<!--en:9f08753e-->
### Critic chính xác cho giá trị lợi thế

<!--en:27fec17d-->
Với một critic hoàn hảo, sai số TD ước lượng đúng cùng đại lượng như trọng số Monte Carlo. Hãy tạm giả sử rằng $\hat{V} = V^\pi$. Giá trị hành động thỏa mãn $Q^\pi(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s')$, tức phương trình Bellman của :numref:`sec_valueiter` viết theo $V^\pi$. Do đó, lấy trung bình :eqref:`eq_td_error_v` theo trạng thái kế tiếp sẽ cho

<!--en:ec8ef3cc-->
Vế phải chính là hàm lợi thế (advantage) $A^\pi(s_t, a_t)$, đo xem hành động được chọn tốt hơn mức trung bình của chính sách tại trạng thái đó bao nhiêu. Mức cơ sở học được của :numref:`sec_baselines` đã ước lượng nó bằng $\hat{G}_t - \hat{V}(s_t)$. Chỉ một bước chuyển duy nhất, với một phần thưởng và hai lần tính critic, đã cung cấp một mẫu không chệch của lợi thế, trong khi trọng số Monte Carlo phải cần tới toàn bộ phần còn lại của lượt tương tác.

<!--en:c7d73386-->
Trong quá trình huấn luyện, $\hat{V}$ không bằng $V^\pi$, và khi đó $\delta_t$ là một ước lượng chệch của lợi thế. Đồng nhất thức kỳ vọng bằng không trong :numref:`sec_baselines` khẳng định rằng bất kỳ đại lượng nào cố định trước khi chọn hành động đều có thể trừ khỏi trọng số mà không làm dịch chuyển kỳ vọng của gradient. Điều này áp dụng được cho $\hat{V}(s_t)$, vốn chỉ phụ thuộc vào trạng thái hiện tại. Nhưng nó không áp dụng được cho $\hat{V}(s_{t+1})$, vốn phụ thuộc vào hành động thông qua trạng thái kế tiếp, nên sai số của critic tại những trạng thái mà các hành động dẫn tới sẽ đi vào bước cập nhật dưới dạng độ chệch (Bài tập :exref:`ex_actor-critic-why-baseline-argument-does`). Độ chệch này cộng dồn thêm vào độ nghiêng vốn đã xuất hiện khi lược bỏ $\gamma^t$ (:numref:`sec_baselines`).

<!--en:96072dab-->
Bản thân bước cập nhật của critic là phép đánh giá chính sách theo mẫu. Đánh giá chính sách trong :numref:`sec_valueiter` áp dụng phép cập nhật kỳ vọng Bellman có điểm bất động là $V^\pi$. Việc hồi quy $\hat{V}(s_t)$ về phía $r_t + \gamma \hat{V}(s_{t+1})$ thay kỳ vọng đó bằng một bước chuyển lấy mẫu, giống hệt như cách Q-learning thay phép cập nhật tối ưu bằng một mẫu. Critic ước lượng giá trị của chính sách hiện tại còn actor cải thiện chính sách dựa trên ước lượng đó, nên actor-critic là một dạng xấp xỉ của lặp chính sách tổng quát hóa ở :numref:`sec_valueiter`. Vì mục tiêu hồi quy có chứa chính $\hat{V}$, gradient chỉ được lấy qua dự đoán $\hat{V}(s_t)$ chứ không lấy qua mục tiêu. Một bước cập nhật như vậy được gọi là bước *bán gradient* (semi-gradient): cập nhật kỳ vọng của nó không phải là gradient của bất kỳ hàm mục tiêu cố định nào.

<!--en:99f26d2f-->
### Ví dụ chuỗi trạng thái

<!--en:31745466-->
Phép tự tiếp nối loại bỏ được bao nhiêu phương sai và đưa thêm vào bao nhiêu độ chệch? Một chuỗi trạng thái nhỏ sẽ trả lời cả hai câu hỏi dưới dạng công thức đóng. Hãy xét mười trạng thái $0, 1, \ldots, 9$. Từ trạng thái $s$, tác nhân luôn di chuyển sang $s+1$, và bước chuyển rời khỏi trạng thái $9$ kết thúc lượt tương tác đồng thời trả phần thưởng $1$. Mọi phần thưởng đều mang nhiễu Gauss độc lập có độ lệch chuẩn $\sigma = 0.15$, với $\gamma = 0.97$. Critic mắc sai số $e(s) = 0.5\,(1 - s/9)^2$: sai rất lớn ở đầu chuỗi và không sai chút nào ở cuối chuỗi. Học TD xuất phát từ khởi tạo bằng số không thường tạo ra sai số có hình dạng như vậy, bởi phần thưởng ở cuối lượt lan truyền tới các trạng thái muộn trước tiên.

<!--en:92c5f040-->
Một mục tiêu lấy mẫu $n$ phần thưởng rồi mới tự tiếp nối từ critic tại trạng thái $n$ sẽ thừa hưởng sai số đã chiết khấu của critic tại đó cùng với nhiễu của $n$ phần thưởng. Độ chệch và phương sai của nó lần lượt là

<!--en:ab8a113b-->
với $n \leq 9$; mục tiêu Monte Carlo ứng với $n = 10$ không có độ chệch. Tại $n = 1$, độ chệch bằng $0.38$ và phương sai bằng $0.02$; tại $n = 10$, độ chệch bằng không và phương sai bằng $0.17$. Sai số bình phương trung bình, bằng bình phương độ chệch cộng phương sai, giảm từ $0.17$ tại $n = 1$ xuống $0.10$ tại $n = 4$ rồi tăng trở lại lên $0.17$ tại $n = 10$.

<!--en:122b1dfc-->
Độ sâu tốt nhất nằm ở khoảng giữa vì các mục tiêu sâu hơn tự tiếp nối từ những trạng thái đã được biết chính xác hơn. Nếu một critic sai cùng một mức $0.5$ tại mọi trạng thái thì sai số sẽ biến thiên đơn điệu qua các độ sâu tự tiếp nối (Bài tập :exref:`ex_actor-critic-optimal-bootstrap-depth`). :numref:`fig_rl_td_mc_spectrum` vẽ họ các mục tiêu cùng những đường cong đo được.

<!--en:604231de-->
![Họ các mục tiêu tự tiếp nối. Trái: sơ đồ truy hồi ở độ sâu một, hai, $n$ và cho tới khi kết thúc lượt, trong đó nút màu lục đánh dấu trạng thái mà tại đó mục tiêu ngừng lấy mẫu để tin vào critic, kèm các trọng số $(1-\lambda)\lambda^{n-1}$ mà lợi tức $\lambda$ trong mục này gán cho chúng tại $\lambda = 0.9$; phải: độ chệch, phương sai và sai số bình phương trung bình của mục tiêu độ sâu $n$ trên chuỗi mười trạng thái trong bài, đo trên $20{,}000$ lượt chạy với sai số nhỏ nhất đạt tại $n = 4$.](../img/mdl-rl-td-mc-spectrum.svg)

<!--en:20898e9e-->
## Cập nhật actor-critic

<!--en:ddede46d-->
### Hai phép cập nhật từ một con số

<!--en:cc5eb809-->
Cả hai bộ học giờ đây đều cập nhật từ cùng một số vô hướng. Ký hiệu $w$ là tham số của critic và $\hat{V}_w$ là critic. Sau bước chuyển tiếp $(s_t, a_t, r_t, s_{t+1})$, hai phép cập nhật là

<!--en:ff5bbda5-->
với cỡ bước $\alpha$ cho critic, giống như học TD trong :numref:`sec_qlearning`, và $\eta$ cho actor, giống như gradient chính sách trong :numref:`sec_policygradient`. Cập nhật của critic là bước bán gradient hướng tới mục tiêu một bước. Cập nhật của actor là bước gradient chính sách của :numref:`sec_baselines` với trọng số là $\delta_t$. Một con số đảm nhận cả hai việc: $\delta_t$ cho critic biết dự đoán của nó sai bao nhiêu, đồng thời cho actor biết hành động vừa thực hiện mang lại kết quả tốt hơn hay kém hơn mức critic kỳ vọng (:numref:`fig_rl_actor_critic_loop`). Vì $\delta_t$ chỉ cần một bước chuyển tiếp duy nhất, ta có thể áp dụng :eqref:`eq_actor_critic` ở mọi bước trong lúc tác nhân hành động, giống cách Q-learning cập nhật bảng giá trị, mà không cần đợi lượt tương tác kết thúc mới bắt đầu học.

<!--en:f4b5f9c3-->
![Vòng lặp actor-critic: một bước chuyển tiếp sinh ra một sai số TD, vừa hiệu chỉnh dự đoán của critic vừa đánh trọng số cho bước cập nhật của actor.](../img/mdl-rl-actor-critic-loop.svg)

<!--en:e8e0fe5e-->
Mục tiêu của critic dịch chuyển theo cả hai mạng. Một bước của actor làm thay đổi các giá trị mà critic cần dự đoán, còn một bước của critic cũng làm thay đổi chính mục tiêu của nó. Nếu actor di chuyển nhanh hơn tốc độ theo kịp của critic, actor sẽ bị đánh trọng số theo sai số của một critic đã lỗi thời. :citet:`Konda.Tsitsiklis.2000` đã chứng minh rằng với critic tuyến tính và cỡ bước giảm dần, actor-critic hội tụ khi cỡ bước của critic giảm chậm hơn cỡ bước của actor, nhờ đó critic luôn theo kịp chính sách hiện tại. Vòng lặp dưới đây đạt hiệu quả tương tự bằng cách cho critic chạy nhiều lượt hồi quy trên mỗi batch.

<!--en:7c44dbb7-->
### Vòng lặp theo batch

<!--en:b092719b-->
Đoạn mã không áp dụng :eqref:`eq_actor_critic` ngay sau từng bước chuyển tiếp. Nó giữ nguyên các batch gồm tám lượt tương tác của :numref:`sec_deeprl` và chỉ thay đổi cách xử lý từng batch. Trước hết, critic thực hiện `critic_steps` lượt hồi quy hướng tới các mục tiêu một bước của batch, đồng thời tính lại mục tiêu từ critic hiện tại trước mỗi lượt. Phép hồi quy hướng tới các mục tiêu chứa chính dự đoán của bộ hồi quy được gọi là *TD khớp lặp* (fitted TD), và việc tính lại mục tiêu khiến chúng trở thành mục tiêu di động. Sau đó, actor thực hiện một bước cập nhật được đánh trọng số bằng sai số TD của critic vừa khớp lại. Ta gọi vòng lặp này là actor-critic một bước theo batch. Biến thể nổi tiếng nhất của nó là actor-critic lợi thế của :citet:`Mnih.Badia.Mirza.ea.2016`, đánh trọng số cùng hàm điểm đó bằng lợi thế $n$ bước và cộng thêm phần thưởng entropy. Phiên bản gốc A3C chạy bất đồng bộ nhiều tiến trình thu thập dữ liệu. Dạng đồng bộ mà các bản lập trình hiện nay sử dụng là *A2C*, thực hiện một bước gradient chung trên mỗi đợt thu thập song song từ nhiều môi trường.

<!--en:1f4f8c02-->
Trọng số của actor là sai số TD thô, không chuẩn hóa trong nội bộ batch như trọng số Monte Carlo ở :numref:`sec_deeprl`, do cách bộ tối ưu Adam co giãn cỡ bước. Adam chia từng tọa độ gradient cho căn bậc hai của trung bình trượt các bình phương trước đó; với hệ số suy giảm mặc định, trung bình này ghi nhớ khoảng một nghìn bước, dài hơn cả 150 lần cập nhật của ta. Do đó, các bước đầu tiên có độ lớn xấp xỉ như nhau bất kể thang đo của trọng số, và các bước về sau chỉ nhỏ lại khi gradient giảm xuống dưới mức ban đầu. Khi critic tốt dần lên, sai số TD giảm từ độ lệch chuẩn khoảng $3$ ở đầu quá trình huấn luyện xuống $0.1$ hoặc thấp hơn khi tiệm cận mức trần – lúc này chủ yếu chỉ còn nhiễu của chính critic – kéo theo cỡ bước của Adam giảm khoảng tám lần trong suốt lượt chạy. Nếu chuẩn hóa sai số TD, gradient sẽ giữ nguyên độ lớn như lúc đầu và Adam sẽ tiếp tục bước những bước lớn theo hướng do nhiễu đó quyết định (xem bài tập :exref:`ex_actor-critic-gradient-norms`).

<!--en:6a7b0bff-->
Ở giai đoạn đầu huấn luyện, các trọng số thô – và kéo theo đó là gradient của actor – lớn hơn mức mà trọng số đã chuẩn hóa tạo ra. Ta giới hạn chuẩn của gradient ở mức $0.5$, một giá trị thông dụng. Dưới bộ tối ưu Adam, ngưỡng chặn này không trực tiếp giới hạn độ lớn của một bước cập nhật, mà giới hạn mức độ đóng góp của các batch lớn ban đầu vào trung bình trượt của Adam. Hàm `policy_step_clip` chính là `policy_step` của :numref:`sec_imitation` – thực hiện một bước gradient trên log-xác suất có trọng số của các hành động trong batch kèm theo ngưỡng gọt gradient – và trả về chuẩn đo được trước khi gọt.

<!--en:1830f367-->
Riêng hàm mất mát được tách thành `actor_loss` để phép thăm dò ở cuối mục này tái sử dụng.

<!--en:66a1198b-->
Hàm `policy_step_clip` đệm batch tới độ dài khung cố định bằng `d2l.padded`, giống như `d2l.policy_step`, để hàm biên dịch `_actor_pass` được tái sử dụng cho các batch có độ dài khác nhau; mặt nạ giúp loại các hàng đệm khỏi hàm mất mát. Riêng phần tính gradient được tách thành `actor_grads` để phép thăm dò ở cuối mục này tái sử dụng.

<!--en:57ed6861-->
Hàm `train` là vòng lặp huấn luyện. Mỗi lần cập nhật thu thập một batch bằng `d2l.rollout`, gọi hàm `weight(ac, b)` để lấy trọng số của actor tại mọi bước trong batch `b`, thực hiện một bước actor có gọt gradient với các trọng số đó, rồi sinh ra tổng số bước môi trường đã đi, lợi tức trung bình của batch và chuẩn gradient của actor trước khi gọt. Hàm tính trọng số đồng thời khớp cả critic, nên vòng lặp giữ nguyên cho mọi bộ ước lượng trong mục này và chỉ thay đổi hàm trọng số. Trọng số của actor-critic là `td_weight`: hàm `d2l.fit_value` (:numref:`sec_deeprl`) thực hiện một bước Adam trên sai số bình phương giữa dự đoán của critic và vector mục tiêu, `ac.value_np` tính giá trị của critic trên một batch trạng thái, và sau các lượt cập nhật của critic thì trọng số chính là sai số TD thô của critic vừa khớp lại.

<!--en:d2c40009-->
Khớp critic trước khi tính trọng số cho actor là một lựa chọn thiết kế. A2C và hầu hết các bản lập trình GAE đều tính sai số TD bằng critic hiện hành tại thời điểm thu thập batch, rồi mới cập nhật cả hai mạng sau đó. Nếu chỉ cập nhật critic một bước cho mỗi đợt thu thập như trong A2C, thứ tự này hầu như không tạo ra khác biệt. Nhưng với hai mươi lượt mỗi batch thì khác: critic sau khi khớp lại nằm gần $V^\pi$ hơn nhiều trên chính các trạng thái của batch, nên trọng số của actor – vốn phụ thuộc hoàn toàn vào critic ở đây – mang ít sai số của critic hơn (bài tập :exref:`ex_actor-critic-critic-passes` so sánh hai thứ tự này).

<!--en:efed8168-->
Các batch mới còn giúp ích cho critic theo cách thứ hai. Mỗi batch đều xuất phát từ chính sách hiện tại và các trạng thái mà nó ghé thăm, nên bất kỳ sai số nào của critic ảnh hưởng đến hành vi hiện tại đều dễ gặp các bước chuyển tiếp liên quan ngay ở batch kế tiếp. Cơ chế phản hồi này không đảm bảo hội tụ: TD bán gradient với critic phi tuyến vẫn có thể phân kỳ ngay trên dữ liệu của chính chính sách đang xét :cite:`Tsitsiklis.VanRoy.1997`. Khi huấn luyện trên các bước chuyển tiếp phát lại từ những chính sách cũ hơn, cùng phép cập nhật ấy kết hợp xấp xỉ hàm, bootstrap và dữ liệu ngoài chính sách – *bộ ba tử thần* (deadly triad) của :citet:`Sutton.Barto.2018` – khiến hiện tượng phân kỳ trở nên phổ biến; :numref:`sec_dqn` sẽ giải quyết trường hợp này.

<!--en:1fcf03a6-->
### Trọng số bootstrap và trọng số Monte Carlo trên CartPole

<!--en:0761e890-->
Liệu trọng số bootstrap có học nhanh hơn trọng số Monte Carlo mà nó thay thế không? Đối chứng ở đây là REINFORCE với mức cơ sở học được – vòng lặp của :numref:`sec_deeprl` – được viết thành hàm trọng số thứ hai `mc_weight` để hai nhánh dùng chung mọi dòng mã khác. Hai chi tiết nữa đảm bảo sự khác biệt chỉ nằm ở trọng số: bước cập nhật của actor đi qua `policy_step_clip`, và critic cũng thực hiện đúng `critic_steps` lượt hồi quy mỗi batch, nhưng hướng tới các mục tiêu Monte Carlo cố định $\hat{G}_t$. Giống như trong :numref:`sec_deeprl`, `truncation_bootstrap` cộng giá trị chiết khấu của critic tại điểm cắt giới hạn thời gian vào tổng phần thưởng còn lại, `d2l.standardize` chuẩn hóa trọng số trong nội bộ batch, và trọng số được tính trước các lượt hồi quy của critic; vì actor và critic là hai mạng tách biệt nên thứ tự này không làm thay đổi bước đi của actor.

<!--en:980df5ed-->
Chúng ta huấn luyện mỗi nhánh với ba hạt giống ngẫu nhiên và vẽ đồ thị lợi tức trung bình của batch theo số bước môi trường – thước đo chi phí được dùng xuyên suốt phần còn lại của chương. Hàm `d2l.plot_curves` (:numref:`sec_utils`) vẽ đường trung vị qua các hạt giống kèm dải biên từ hạt giống thấp nhất đến cao nhất. Vì các hạt giống tốn số bước khác nhau ở mỗi lần cập nhật nên `d2l.on_grid` nội suy mọi lượt chạy lên chung một lưới bước trước khi vẽ.

<!--en:3b5e8dd5-->
Bây giờ ta huấn luyện nhánh `'actor-critic'` dùng `td_weight` trên cùng ba hạt giống đó, nội suy cả hai nhánh lên chung lưới bước `grid` bằng `d2l.on_grid`, rồi vẽ lợi tức batch trung vị cùng dải cực tiểu–cực đại qua các hạt giống:

<!--en:f16fd4b4-->
Để đọc kết quả theo từng hạt giống, ta đếm số bước mỗi lượt chạy cần cho tới khi lợi tức trung bình của mười batch gần nhất lần đầu chạm mức 450, cũng như tần suất ngưỡng chặn chuẩn gradient của actor kích hoạt. Hàm `steps_to` tìm bước đầu tiên thỏa mãn điều kiện đó trong bảng ghi của lượt chạy; :numref:`sec_sac` sẽ dùng lại hàm này.

<!--en:0312f550-->
Áp dụng `steps_to(run, 450, 10)` cho từng hạt giống trong `runs` giúp tóm tắt số nghìn bước môi trường mà mỗi nhánh cần để duy trì lợi tức trung bình 450 trong mười batch, cùng tỷ lệ các lần cập nhật mà chuẩn gradient của actor vượt quá `grad_clip`:

<!--en:b9e5d5a6-->
Trọng số Monte Carlo chạm trần trước ở ít nhất hai trong ba hạt giống hiển thị. Ba hạt giống là một mẫu nhỏ; khi chạy trên 40 hạt giống với cùng hai mươi lượt cập nhật critic mỗi batch, REINFORCE đạt mức 450 trước ở ít nhất 35 hạt giống, thường tốn ít hơn từ một phần sáu đến một phần ba số bước môi trường, và không có lượt chạy REINFORCE nào kết thúc thấp xa dưới mức trần trong khi có hai lượt actor-critic bị như vậy. Ngưỡng gọt gradient kích hoạt ở một phần năm đến hai phần năm số lần cập nhật của actor-critic nhưng không kích hoạt lần nào ở REINFORCE nhờ trọng số đã chuẩn hóa giữ cho gradient luôn nhỏ.

<!--en:a9273f04-->
Trên CartPole, kỹ thuật bootstrap thậm chí không giúp các lượt chạy ổn định hơn. Phần thưởng là giá trị tất định $+1$ ở mỗi bước, và phép bootstrap tại giới hạn thời gian đã thay phần đuôi dài của mọi lượt bị cắt cụt bằng giá trị của critic, nên trọng số Monte Carlo ít nhiễu hơn nhiều so với trường hợp xấu nhất của nó. Phần còn lại chính là độ chệch của critic, lớn nhất khi critic còn non – đúng giai đoạn mà actor-critic bị tụt lại. Trường hợp cực đoan chính là $\delta_t \approx 1$ đồng đều của một critic chưa qua huấn luyện.

<!--en:d1790810-->
### So sánh hai trọng số trên cùng các batch

<!--en:f72fef94-->
Nếu bootstrap không tăng tốc độ học ở đây thì nó thay đổi điều gì? Ta đo cả hai trọng số trên cùng các batch. Ô mã dưới đây chạy lại nhánh actor-critic cho một hạt giống với hàm trọng số gọi `td_weight`, đồng thời ở mỗi lần cập nhật ghi lại độ lệch chuẩn của sai số TD và của lợi thế Monte Carlo `A_mc` (trọng số của `mc_weight` trước khi chuẩn hóa).

<!--en:72302ea0-->
Từ `trace`, ta so sánh độ lệch chuẩn trung vị của sai số TD với độ lệch chuẩn trung vị của lợi thế Monte Carlo trong 10 lần cập nhật đầu và 50 lần cập nhật cuối, tính tỷ số phương sai trung vị giữa chúng, rồi vẽ phương sai theo từng batch của cả hai trên thang logarit:

<!--en:ba2de90c-->
Trên cùng các bước chuyển tiếp, lợi thế Monte Carlo có độ lệch chuẩn gấp hai đến ba lần sai số TD ở những lần cập nhật đầu (tức phương sai lớn gấp năm đến mười lần), và tính trên toàn bộ lượt chạy thì phương sai của nó lớn gấp vài chục lần phương sai của sai số TD; trục tung của đồ thị dùng thang logarit. Sai số TD chỉ phụ thuộc vào một phần thưởng và một bước chuyển tiếp, trong khi lợi thế Monte Carlo phụ thuộc vào mọi phần thưởng và mọi bước chuyển tiếp còn lại của lượt tương tác. Cả hai phương sai đều giảm mạnh khi hầu hết các lượt tương tác chạm ngưỡng cắt 500 bước: phương sai của sai số TD giảm vì lúc này critic đã chính xác, còn phương sai của lợi thế Monte Carlo giảm vì phép bootstrap đã thay phần đuôi của mọi lượt bị cắt bằng giá trị của critic.

<!--en:f0bcf2cd-->
Mức giảm phương sai là có thật, nhưng trên CartPole đó không phải yếu tố giới hạn tốc độ học. REINFORCE lấy trung bình tám lượt tương tác mỗi lần cập nhật và chuẩn hóa trọng số; khi đi cùng một mức cơ sở khớp tốt thì chừng đó đã đủ, trái lại độ chệch của critic làm chậm mọi bước cập nhật cho tới khi critic bắt kịp.

<!--en:ab85078d-->
Ưu thế lâu dài của bootstrap mang tính cấu trúc: sai số TD chỉ cần một bước chuyển tiếp, nên phép cập nhật có thể diễn ra trước khi lượt tương tác kết thúc. Trong bài toán tiếp diễn không điểm dừng thì lợi tức không bao giờ kết thúc để thu về, còn trong bài toán có mỗi lượt kéo dài hàng nghìn bước thì tám lượt mỗi lần cập nhật đòi hỏi hàng chục nghìn bước. Khi đó dùng critic là lựa chọn duy nhất (bài tập :exref:`ex_actor-critic-fully-online` xây dựng dạng trực tuyến hoàn toàn). Nằm giữa hai thái cực này là một núm điều chỉnh: thực hiện bootstrap sau vài bước thay vì một bước, nhờ đó giữ lại phần lớn mức giảm phương sai mà chịu ít độ chệch của critic hơn.

<!--en:edef40c8-->
## Lợi tức nhiều bước và GAE

<!--en:46000c1f-->
### Lợi tức n bước

<!--en:aa091060-->
Mục tiêu một bước và lợi tức Monte Carlo là hai đầu mút của cùng một họ ước lượng. Ta gộp $n$ phần thưởng lấy mẫu thực tế rồi mới bootstrap từ critic:

<!--en:bae22576-->
và dùng $\hat{G}^{(n)}_t-\hat{V}(s_t)$ làm ước lượng lợi thế. Với $n=1$, đây chính là $\delta_t$; khi $n$ vươn tới cuối lượt tương tác, nó trở thành lợi thế Monte Carlo. Mỗi bước cộng thêm sẽ chiết khấu sai số của critic thêm một thừa số $\gamma$ và đánh giá nó ở trạng thái muộn hơn, đồng thời cộng thêm một phần thưởng và một bước chuyển tiếp lấy mẫu. Đây chính là sự đánh đổi trong ví dụ chuỗi trạng thái trước đó, nơi $n = 4$ cân bằng được hai yếu tố.

<!--en:b3c92ca0-->
### Lợi tức $\lambda$ và đồng nhất thức rút gọn ống lồng

<!--en:16327494-->
Thay vì chọn một độ sâu duy nhất, ta có thể lấy trung bình tất cả các độ sâu với trọng số cấp số nhân để tổng trung bình dễ tính toán:

<!--en:c7187455-->
Các trọng số $(1-\lambda)\lambda^{n-1}$ có tổng bằng một. Tại $\lambda = 0$, toàn bộ trọng số đặt vào ước lượng một bước. Trên một lượt tương tác có điểm dừng, mọi độ sâu vượt quá thời điểm kết thúc đều bằng lợi thế Monte Carlo, nên khi $\lambda \to 1$ hỗn hợp này hội tụ về lợi thế Monte Carlo. Viết theo công thức trên, bộ ước lượng tưởng như phải tính riêng từng độ sâu, nhưng thực ra không cần vì hỗn hợp này rút gọn được.

<!--en:4aa5f413-->
**Mệnh đề.** Hỗn hợp trên là tổng chiết khấu của các sai số TD:

<!--en:42612293-->
**Chứng minh.** Mỗi độ sâu rút gọn kiểu ống lồng thành tổng các sai số TD: $\sum_{l=0}^{n-1} \gamma^l \delta_{t+l} = \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t) = \hat{G}^{(n)}_t - \hat{V}(s_t)$, do các số hạng $\hat{V}$ ở giữa triệt tiêu nhau từng cặp. Thay biểu thức này vào :eqref:`eq_lambda_return` rồi đổi thứ tự hai tổng: cặp $(n, l)$ với $l < n$ đóng góp $(1-\lambda)\lambda^{n-1} \gamma^l \delta_{t+l}$, nên $\hat{A}^{\textrm{GAE}}_t = \sum_{l \ge 0} \gamma^l \delta_{t+l}\, (1-\lambda) \sum_{n \ge l+1} \lambda^{n-1}$. Tổng cấp số nhân bên trong bằng $\lambda^l$. $\blacksquare$

<!--en:8f706c1a-->
Đồng nhất thức này biến phép trung bình qua mọi độ sâu thành một lượt quét ngược duy nhất dọc theo lượt tương tác với chi phí tuyến tính theo độ dài lượt – đây chính là cách các bản lập trình tính toán nó :cite:`Schulman.Moritz.Levine.ea.2016`. Trong bài toán theo lượt, các tổng dừng tại thời điểm kết thúc (nơi $\hat{V} = 0$ và không còn phần thưởng nào theo sau), nên mọi $\delta$ sau điểm kết thúc đều bằng không và tổng vô hạn cũng chính là tổng hữu hạn.

<!--en:46601a7f-->
### GAE dưới dạng phép quét ngược

<!--en:17bbaeda-->
Tổng :eqref:`eq_gae_deltas` cho ta thuật toán *ước lượng lợi thế tổng quát* (generalized advantage estimation – GAE): tính các sai số TD, sau đó tích lũy ngược chúng từ cuối về đầu với hệ số $\gamma\lambda$, khởi động lại tại mỗi ranh giới lượt tương tác. Phương thức `Batch.backward_scan` ở :numref:`sec_baselines` – vốn tính tổng phần thưởng còn lại theo hệ thức truy hồi $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$ – đã lập trình sẵn phép truy hồi này; chỉ cần đổi đầu vào và hệ số nhân.

<!--en:8660bcf5-->
Cả hai đầu mút đều là những đồng nhất thức có thể kiểm chứng ngay trên một batch. Tại $\lambda = 0$, phép quét trả về chính các sai số TD. Tại $\lambda = 1$, trên các lượt tương tác kết thúc tự nhiên, phép rút gọn ống lồng chạy tới điểm kết thúc và trả về tổng phần thưởng còn lại trừ đi mức cơ sở, tức lợi thế Monte Carlo của :numref:`sec_baselines`.

<!--en:2544e4b6-->
Đồng nhất thức tại $\lambda = 1$ đòi hỏi các lượt tương tác phải kết thúc tự nhiên. Với lượt bị cắt cụt do giới hạn thời gian, `gae` tự động bootstrap phần tương lai bị khuyết thông qua sai số TD cuối cùng, trong khi `reward_to_go` coi phần tương lai là rỗng cho đến khi `truncation_bootstrap` cộng bù lại; chính sách chưa huấn luyện ở trên làm đổ thanh cân bằng từ rất lâu trước ngưỡng cắt nên phép kiểm tra khẳng định vẫn đúng. Cùng tổng quét ngược này còn có dạng trực tuyến là TD($\lambda$), duy trì một *vết đủ điều kiện* (eligibility trace) suy giảm dần cho mỗi tham số của critic, phù hợp với các tác nhân học trực tiếp từ dòng dữ liệu mà không lưu trữ toàn bộ lượt tương tác :cite:`Sutton.1988,Elsayed.Vasan.Mahmood.2024`.

<!--en:91dc9a94-->
## Độ chệch và phương sai của lợi tức $\lambda$

<!--en:82cd75cc-->
### Quét tham số $\lambda$

<!--en:486bd1cc-->
Giá trị $\lambda$ nào huấn luyện tốt nhất? Núm điều chỉnh này cần một trọng số mới và một mục tiêu critic mới. Actor được đánh trọng số bằng lợi thế GAE, còn critic được khớp hướng tới lợi tức $\lambda$ – tức tổng của lợi thế và giá trị gốc dùng để đo lợi thế đó – do hàm `lambda_return` tính; tại $\lambda = 0$, đây chính là mục tiêu một bước của `td_weight`. :numref:`sec_ppo` cũng khớp critic theo đúng cách này.

<!--en:043131ee-->
Hàm `gae_weight(lam)` trả về hàm trọng số ứng với một mức đặt của núm điều chỉnh, và `gae_run` huấn luyện một hạt giống với hàm đó. Khác với `td_weight`, trọng số ở đây được chuẩn hóa vì khi ở gần $\lambda = 1$, nó mang thang đo của lợi thế Monte Carlo với phương sai hàng chục đơn vị; nếu để trọng số thô thì các giá trị $\lambda$ lớn sẽ chạm ngưỡng gọt gradient còn $\lambda$ nhỏ thì không. Ngân sách huấn luyện được giữ ngắn – 50 lần cập nhật, mỗi lần bốn lượt tương tác – để phép so sánh cho thấy bộ ước lượng nào hỗ trợ tốt nhất khi critic vẫn đang trong quá trình học.

<!--en:0b1ad7ca-->
Với mỗi giá trị $\lambda$ trong `sweep`, ta báo cáo mức lợi tức trung bình trượt 20 lần cập nhật cao nhất của từng hạt giống (cùng trung vị qua các hạt giống) và vẽ đường lợi tức batch trung vị suốt 50 lần cập nhật:

<!--en:e8a07d4c-->
Xét theo trung vị qua các hạt giống, $\lambda = 0$ và $\lambda = 0.5$ đạt cửa sổ 20 lần cập nhật tốt nhất ở khoảng 150 đến 250, thấp xa dưới mức trần, trong khi $\lambda \geq 0.9$ đạt mức cao gấp đôi. Từng hạt giống riêng lẻ có sự chồng lấn qua ranh giới này nên ta so sánh theo trung vị. Với ngân sách ngắn, critic còn sai trong phần lớn thời gian huấn luyện, nên những bộ ước lượng ít dựa vào critic nhất lại học nhanh nhất. Đây chính là phép so sánh trên CartPole lúc nãy nhìn từ chiều ngược lại: trên CartPole, độ chệch của critic còn non gây thiệt hại lớn hơn lượng phương sai mà nó cắt giảm được.

<!--en:86166ce3-->
### Thăm dò trên chính sách đóng băng

<!--en:3c5c641a-->
Đường cong huấn luyện trộn lẫn chất lượng của bộ ước lượng với động lực tối ưu hóa và dữ liệu thay đổi liên tục. Để khảo sát riêng bộ ước lượng, ta đóng băng một tác nhân đã huấn luyện một phần, lấy mẫu nhiều batch tại bộ tham số cố định đó rồi so sánh ước lượng gradient chính sách của từng $\lambda$ với một chuẩn đối chiếu. Chuẩn đối chiếu là trung bình của các ước lượng $\lambda = 1$ trên toàn bộ các lần lấy mẫu. Khi các lượt tương tác kết thúc trước giới hạn thời gian, giá trị này xấp xỉ gradient Monte Carlo không chệch mà không cần mô hình môi trường (bài tập :exref:`ex_actor-critic-lambda-return-recursion` xét trường hợp lượt bị cắt cụt). Hàm `grad_vec` trả về gradient của log-xác suất có trọng số trên một batch dưới dạng vector trải phẳng.

<!--en:5e036e65-->
Tiếp theo, `freeze` huấn luyện một tác nhân mới bằng `td_weight` trong `warmup=40` lần cập nhật actor-critic (khoảng một phần tư lượt chạy đầy đủ) để ta kiểm tra các ước lượng gradient chính sách khi critic vẫn còn chưa chính xác:

<!--en:7eb39b9b-->
Hàm `probe` lấy mẫu 200 batch (mỗi batch bốn lượt tương tác) tại tác nhân đóng băng và trả về, ứng với mỗi $\lambda$, độ chệch của ước lượng trung bình và phương sai của một lần ước lượng đơn lẻ – trong đó độ chệch được tính tương đối theo độ dài vector đối chiếu, còn phương sai tính tương đối theo bình phương độ dài đó. Tổng của bình phương độ chệch và phương sai chính là sai số bình phương kỳ vọng của một lần lấy mẫu.

<!--en:23827e43-->
Một tác nhân đóng băng chỉ là một mẫu đơn lẻ trong vô số khả năng, và giá trị $\lambda$ tốt nhất cho từng tác nhân phụ thuộc vào mức độ sai lệch cụ thể của critic trong tác nhân ấy. Vì vậy, ta đóng băng tám tác nhân và báo cáo theo từng $\lambda$ giá trị trung vị qua tám tác nhân của độ chệch, phương sai và tổng sai số chia cho sai số tại $\lambda = 1$ của chính tác nhân đó:

<!--en:638662b0-->
Qua tám tác nhân đóng băng, sai số trung vị đạt cực tiểu tại $\lambda = 0.9$ hoặc $0.95$, chỉ bằng khoảng một nửa đến ba phần năm sai số tại $\lambda = 1$. Nó cũng thấp hơn sai số tại $\lambda = 0$ với biên độ chênh lệch dao động khá mạnh giữa các lượt chạy. Khi tăng từ $\lambda = 0$ lên $\lambda = 1$, độ chệch giảm về không còn phương sai tăng hơn mười lần – phần lớn mức tăng dồn vào bước cuối cùng khi trọng số $(\gamma\lambda)^l$ của các sai số TD ở xa ngừng suy giảm. Từng tác nhân riêng lẻ có khác nhau: đa số đạt sai số nhỏ nhất ở $0.9$ hoặc $0.95$, còn ở vài tác nhân khác một giá trị $\lambda$ nhỏ hơn lại thắng, đúng như mệnh đề dưới đây dự đoán khi critic đã đủ chính xác. Hàng $\lambda = 1$ có độ chệch bằng không theo cách xây dựng vì trung bình của chính nó được lấy làm chuẩn đối chiếu. Giá trị mặc định phổ biến trong các bản lập trình PPO là $\lambda = 0.95$ :cite:`Schulman.Wolski.Dhariwal.ea.2017`.

<!--en:34b39483-->
### Nguồn gốc của điểm tối ưu nằm bên trong khoảng

<!--en:32ec377b-->
Vì sao giá trị $\lambda$ tốt nhất lại nằm hẳn bên trong hai đầu mút? Xét trường hợp đối lập với một critic hoàn hảo sẽ cho ta câu trả lời.

<!--en:6bb1fa9a-->
**Mệnh đề.** Giả sử critic chính xác tuyệt đối, $\hat{V} = V^\pi$, và các lượt tương tác không bị giới hạn thời gian. Khi đó mọi $\lambda$ đều cho ước lượng không chệch của $A^\pi(s_t, a_t)$, đồng thời

<!--en:f8357cbe-->
do đó sai số của ước lượng nhỏ nhất tại $\lambda = 0$.

<!--en:e7d3026d-->
**Chứng minh.** Với critic chính xác, sai số TD tại bất kỳ trạng thái nào đều có kỳ vọng bằng không khi biết trạng thái đó: $\mathbb{E}[\delta_{t+l} \mid s_{t+l}] = \sum_a \pi(a \mid s_{t+l})\, Q^\pi(s_{t+l}, a) - V^\pi(s_{t+l}) = 0$, theo đồng nhất thức ở mục trước khi lấy trung bình qua hành động. Nhờ tính chất Markov, điều này vẫn đúng khi biết toàn bộ lịch sử cho tới $s_{t+l}$ – mà với $l \geq 1$ lịch sử ấy bao gồm cả $s_t$, $a_t$ và mọi sai số TD trước đó. Vì vậy mọi số hạng có $l \geq 1$ trong :eqref:`eq_gae_deltas` đều có kỳ vọng bằng không khi biết $(s_t, a_t)$, và kỳ vọng của ước lượng bằng $\mathbb{E}[\delta_t \mid s_t, a_t] = A^\pi(s_t, a_t)$. Với $k < l$, số hạng chéo $\mathbb{E}[\delta_{t+k}\, \delta_{t+l} \mid s_t, a_t]$ cũng triệt tiêu vì cùng lý do, chỉ còn lại tổng các bình phương. Mỗi số hạng bình phương đều không âm và có trọng số $(\gamma\lambda)^{2l}$ tăng theo $\lambda$ trong khi kỳ vọng không đổi, nên sai số bình phương trung bình tăng theo $\lambda$. $\blacksquare$

<!--en:c426439a-->
Khi có critic chính xác, phần đuôi lấy mẫu chỉ làm tăng thêm nhiễu nên sai số TD một bước là tốt nhất. Điểm tối ưu nằm bên trong khoảng vì thế chính là thước đo sai số của critic: nó tồn tại do critic còn sai, và sẽ dịch dần về $\lambda = 0$ khi critic chính xác hơn – điều mà bài tập :exref:`ex_actor-critic-bias-of-gae` kiểm chứng trên một chính sách đóng băng. Theo nghĩa này, giá trị mặc định $\lambda = 0.95$ phản ánh mức độ chính xác thường thấy của critic trong thực tế huấn luyện.

<!--en:dda65763-->
### Dùng critic hay mức cơ sở theo nhóm

<!--en:76c9f2ba-->
Học một mạng critic là một cách ước lượng lợi thế. :numref:`sec_baselines` đã giới thiệu một cách khác là mức cơ sở theo nhóm, so sánh nhiều mẫu xuất phát từ cùng một trạng thái đầu với nhau. Nên chọn cách nào suy ra trực tiếp từ sự đánh đổi của mục này. Critic là bộ ước lượng tốt hơn khi phần thưởng xuất hiện ở mọi bước, lượt tương tác kéo dài và việc đánh giá trạng thái ít tốn kém: sai số của nó giảm dần khi học và cho phép cập nhật trước khi lượt tương tác kết thúc. Ngược lại, mức cơ sở theo nhóm tốt hơn khi mỗi lượt chỉ kết thúc bằng một phần thưởng duy nhất và chi phí lấy mẫu đắt đỏ, chẳng hạn khi mô hình ngôn ngữ trả lời một prompt rồi bộ kiểm tra chấm điểm câu trả lời đó. Nếu dùng critic, mạng sẽ phải dự đoán điểm số cuối cùng từ mọi tiền tố của mọi câu trả lời – tự thân đã là một bài toán hồi quy rất khó – trong khi các câu trả lời khác cho cùng prompt cung cấp ngay một mức cơ sở mà không cần mạng thứ hai. GRPO, với công thức trọng số đã suy ra ở :numref:`sec_baselines`, đi theo lựa chọn này.

<!--en:0177a1e8-->
Các bản lập trình actor-critic triển khai thực tế cũng không thu thập trọn vẹn từng lượt tương tác. Chúng cho nhiều môi trường bước song song một số bước cố định, cắt mọi đoạn thu thập tại đó bất kể lượt tương tác đã kết thúc hay chưa, rồi cập nhật ngay. Điểm cắt được xử lý hệt như giới hạn thời gian: sai số TD cuối cùng của đoạn chưa kết thúc sẽ bootstrap từ giá trị của critic tại điểm cắt – đúng như cách `td_target` xử lý lượt bị cắt cụt – và phép quét ngược của `gae` khởi động lại tại mỗi điểm cắt. Các đoạn có độ dài cố định giúp khoảng cách giữa các lần cập nhật độc lập với độ dài lượt tương tác, khai thác đúng ưu thế cấu trúc của bootstrap mà cách gom batch trọn lượt bỏ phí.

<!--en:cd5cc470-->
Giờ đây ta đã có thể cập nhật chính sách chỉ từ một bước chuyển tiếp và chủ động chọn giữ lại bao nhiêu phần đuôi lấy mẫu: dùng sai số TD cho một bước, lợi tức $\lambda$ cho hỗn hợp cấp số nhân của mọi độ sâu, và GAE để tính hỗn hợp đó chỉ bằng một lượt quét ngược. Trên CartPole, lựa chọn tốt nhất giữ lại phần lớn đuôi mẫu với $\lambda$ gần $0.95$ vì critic còn non trong phần lớn quá trình huấn luyện. Tuy nhiên, hai hạn chế của :numref:`sec_deeprl` vẫn còn đó: mỗi batch chỉ được dùng cho đúng một bước actor rồi bỏ đi, và chưa có cơ chế nào giới hạn mức độ dịch chuyển chính sách của bước cập nhật đó. :numref:`sec_ppo` sẽ giải quyết cả hai.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:e63e70cc-->
Phương pháp actor-critic đánh trọng số gradient chính sách bằng sai số TD của một critic học được thay cho lợi tức lấy mẫu. Với critic chính xác, sai số TD là một mẫu một bước chuyển tiếp không chệch của hàm lợi thế; với critic học được, nó đánh đổi phương sai của phần đuôi lấy mẫu lấy độ chệch của critic, còn bản thân phép cập nhật critic là một bước bán gradient của đánh giá chính sách theo mẫu. Trên CartPole, khi cấp cùng ngân sách cập nhật critic, trọng số Monte Carlo chạm trần với ít bước môi trường hơn vì độ chệch của critic còn non gây hại nhiều hơn lượng phương sai mà nó cắt giảm; ưu thế bền vững của bootstrap nằm ở chỗ phép cập nhật không cần đợi lượt tương tác kết thúc. Lợi tức $n$ bước và lợi tức $\lambda$ nội suy giữa hai trọng số này, còn GAE tính lợi tức $\lambda$ bằng một lượt quét ngược các sai số TD. Tại một chính sách đóng băng, sai số đạt cực tiểu quanh $\lambda = 0.9$ đến $0.95$; nếu critic chính xác tuyệt đối thì sai số sẽ nhỏ nhất tại $\lambda = 0$, nên điểm tối ưu nằm bên trong khoảng chính là thước đo sai số của critic.

<!--en:2294243a-->
## Bài tập

<!--en:010374b1-->
1. **Độ chệch của trọng số bootstrap.** Đồng nhất thức kỳ vọng có điều kiện bằng không ở :numref:`sec_baselines` cho phép trừ bất kỳ hàm $b(s_t)$ nào của trạng thái hiện tại khỏi trọng số của hàm điểm $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ mà không làm chệch gradient. Ký hiệu $e(s) = \hat{V}(s) - V^{\pi}(s)$ là sai số của critic, với $e = 0$ tại các trạng thái kết thúc nơi cả hai giá trị đều bằng không.
    1. Hãy chứng minh rằng sai số TD ở :eqref:`eq_td_error_v` tách thành $\delta_t = \delta^{\pi}_t + \gamma\, e(s_{t+1}) - e(s_t)$, trong đó $\delta^{\pi}_t$ là sai số TD của critic chính xác $V^{\pi}$. Đồng nhất thức nói trên loại bỏ được một trong hai số hạng sai số. Với số hạng còn lại, bước nào trong phép chứng minh đồng nhất thức không còn đúng?
    1. Hãy chứng minh rằng độ chệch của số hạng tại bước $t$ là $\mathbb{E}[\delta_t\, \boldsymbol{\psi}_t]$ so với $\mathbb{E}[A^{\pi}(s_t, a_t)\, \boldsymbol{\psi}_t]$ bằng $\gamma\, \mathbb{E}\big[\bar{e}(s_t, a_t)\, \boldsymbol{\psi}_t\big]$ với $\bar{e}(s, a) = \mathbb{E}[e(s_{t+1}) \mid s_t = s, a_t = a]$. Với điều kiện nào trên $e$ thì độ chệch triệt tiêu? Đẳng thức $\hat{V} = V^{\pi}$ có phải là điều kiện cần không?
    1. Giả sử critic ước lượng cao hơn giá trị thật cùng một hằng số $c > 0$ tại mọi trạng thái chưa kết thúc. Tại một trạng thái mà một hành động làm kết thúc lượt tương tác còn hành động kia thì không, độ chệch thiên vị hành động nào, và điều gì thay đổi khi $c < 0$? Trên CartPole (trả thưởng $1$ mỗi bước), một critic mới khởi tạo dự đoán giá trị gần bằng không trong khi $V^{\pi}$ dương. Mô hình này dự đoán độ chệch sẽ đẩy chính sách theo hướng nào ở đầu quá trình huấn luyện?
   :exlabel:`ex_actor-critic-why-baseline-argument-does`

<!--en:708dffcc-->
1. [code] **Độ sâu bootstrap tối ưu.** Xét ví dụ chuỗi trạng thái của mục này: $\sigma = 0.15$, $\gamma = 0.97$ và sai số critic $e(s) = 0.5\,(1 - s/9)^2$.
    1. Hãy suy ra độ chệch $\gamma^n e(n)$ và phương sai $\sigma^2 (1 - \gamma^{2n}) / (1 - \gamma^2)$ của mục tiêu độ sâu $n$ tính từ trạng thái $0$. Sau đó hãy mô phỏng $20{,}000$ lượt chạy cho mỗi độ sâu, so sánh sai số bình phương trung bình đo được với công thức lý thuyết và xác nhận điểm tối ưu $n = 4$.
    1. Hãy thay sai số của critic bằng hằng số $e(s) = 0.5$ tại mọi trạng thái chưa kết thúc. Chứng minh rằng với $n \leq 9$, sai số bình phương trung bình bằng

       $$\frac{\sigma^2}{1 - \gamma^2} + \gamma^{2n} \Big( 0.25 - \frac{\sigma^2}{1 - \gamma^2} \Big),$$

       nên đơn điệu trên các độ sâu có bootstrap với mọi $\sigma$. Khi gộp thêm mục tiêu Monte Carlo $n = 10$ thì tính đơn điệu đó có còn giữ nguyên không? Những độ sâu nào có thể là tối ưu đối với một critic như vậy, và độ sâu nào tối ưu tại $\sigma = 0.15$?
    1. Hãy quay lại sai số giảm dần ban đầu và tìm độ sâu tối ưu cho $\sigma = 0.04$ và $\sigma = 0.3$, rồi giải thích chiều dịch chuyển của điểm tối ưu.
   :exlabel:`ex_actor-critic-optimal-bootstrap-depth`

<!--en:fa7c97df-->
1. [code] **Số lượt cập nhật critic và thứ tự cập nhật.** Hàm `td_weight` cho critic chạy `critic_steps` lượt hồi quy trên mỗi batch và tính lại `td_target` trước mỗi lượt.
    1. Hãy chạy lại nhánh actor-critic với `critic_steps` nhận giá trị trong $\{1, 5, 20\}$, mỗi cấu hình hai hạt giống, và vẽ các đường cong học. Số lượt cập nhật làm thay đổi tốc độ học và hành vi khi tiệm cận mức trần $500$ như thế nào?
    1. Thay vào đó, hãy chỉ tính mục tiêu một lần cho mỗi batch và khớp bằng `d2l.fit_value(ac, b.obs, target, num_steps=critic_steps)`. Hãy huấn luyện cùng hai hạt giống đó với $20$ lượt. Nếu bỏ qua sự khái quát hóa giữa các trạng thái, ảnh hưởng của một phần thưởng lên $\hat{V}$ có thể truyền ngược tối đa bao nhiêu bước dọc theo một lượt tương tác trong phạm vi một batch khi giữ mục tiêu cố định? Và truyền ngược tối đa bao nhiêu bước khi tính lại mục tiêu trước mỗi lượt? Hãy dùng hai câu trả lời này để giải thích sự khác biệt giữa đường cong mục tiêu cố định và đường cong tính lại mục tiêu ở mức $20$ lượt.
    1. Hãy chuyển dòng tính `delta` lên trước các lượt cập nhật của critic để actor được đánh trọng số bằng sai số TD của critic hiện hành lúc thu thập batch. Huấn luyện mười hạt giống cho mỗi thứ tự và đếm số lượt chạy có trung bình mười batch cuối thấp hơn 300. Vì sao thứ tự cập nhật lại quan trọng hơn khi dùng hai mươi lượt so với khi chỉ dùng một lượt?
   :exlabel:`ex_actor-critic-critic-passes`

<!--en:74a551db-->
1. **Hệ thức truy hồi của lợi tức $\lambda$.** Ký hiệu $G^{\lambda}_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$ là mục tiêu mà `gae_weight` dùng để khớp critic.
    1. Từ :eqref:`eq_gae_deltas`, hãy chứng minh rằng $\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma \lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$ trong phạm vi một lượt tương tác, từ đó suy ra tại một bước chưa kết thúc và không phải bước cuối của lượt thì

       $$G^{\lambda}_t = r_t + \gamma \big( (1 - \lambda)\, \hat{V}(s_{t+1}) + \lambda\, G^{\lambda}_{t+1} \big).$$

       Hệ thức truy hồi này trở thành gì tại bước cuối cùng của một lượt kết thúc tự nhiên, và tại bước cuối cùng của một lượt bị cắt cụt do giới hạn thời gian?
    1. Giả sử một lượt tương tác bị cắt cụt sau $T$ bước và gọi $s_T$ là `next_obs` cuối cùng của nó. Hãy chứng minh rằng tại bước $t$ của lượt này, `b.gae(value_fn, gamma, 1.0)` lớn hơn `b.reward_to_go(gamma) - value_fn(b.obs)` đúng một lượng $\gamma^{T-t}\, \hat{V}(s_T)$. Với $\lambda$ tổng quát, hãy tính đạo hàm của $G^{\lambda}_t$ theo $\hat{V}(s_T)$. Khi $\lambda < 1$, giá trị của critic tại điểm cắt cụt ảnh hưởng tới những bước nào của lượt bị cắt cụt?
    1. Trọng số của $\delta_{t+l}$ trong :eqref:`eq_gae_deltas` là $(\gamma \lambda)^l$. Hãy suy ra công thức chu kỳ bán rã $\tau$ – số bước mà sau đó trọng số này giảm xuống còn một nửa giá trị tại $l = 0$ – rồi tính giá trị của nó tại $\gamma = 0.99$ với $\lambda \in \{0.5, 0.9, 0.95, 1\}$. Phương sai do phép thăm dò chính sách đóng băng in ra tăng mạnh nhất trong khoảng giữa $\lambda = 0.95$ và $\lambda = 1$. Hãy liên hệ hiện tượng này với các chu kỳ bán rã vừa tính.

   *Phỏng theo Richard S. Sutton và Andrew G. Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf), Bài tập 12.1 và 12.2.*
   :exlabel:`ex_actor-critic-lambda-return-recursion`

<!--en:b2e3d594-->
1. [extended] **Trực tuyến hoàn toàn.** ● Phép cập nhật :eqref:`eq_actor_critic` có thể áp dụng ngay sau từng bước chuyển tiếp mà không cần gom batch: thực hiện một bước critic hướng tới mục tiêu đơn lẻ $r_t + \gamma\, \hat{V}(s_{t+1})$ (có che mặt nạ khi kết thúc lượt) và một bước actor đánh trọng số trực tiếp bằng $\delta_t$ như trong `td_weight`.
    1. Hãy lập trình biến thể này bằng cách áp dụng `d2l.fit_value` và `policy_step_clip` cho các mảng độ dài một. Đếm tổng số bước môi trường trong một lượt chạy actor-critic của `train` và cấp cho biến thể trực tuyến đúng số bước đó. Huấn luyện ba hạt giống ở tốc độ học mặc định của `ActorCritic.mlp` và ở tốc độ học nhỏ hơn mười lần (truyền qua đối số `lr` bên trong `cartpole_agent`), rồi so sánh các đường cong thu được với vòng lặp theo batch.
    1. Các lần cập nhật liên tiếp giờ đây đến từ các trạng thái liên tiếp của cùng một lượt tương tác. Điều gì sẽ trục trặc? Bộ đệm phát lại lưu các bước chuyển tiếp trong quá khứ và huấn luyện trên các minibatch lấy mẫu đều từ đó. Nó khắc phục được trục trặc nào trong số trên? Vì sao phép cập nhật theo hàm điểm của actor không thể đơn giản huấn luyện trực tiếp trên các bước chuyển tiếp phát lại?
    1. Các môi trường song song giúp khử tương quan dữ liệu mà không cần bộ đệm phát lại :cite:`Mnih.Badia.Mirza.ea.2016`. Hãy cho tám môi trường CartPole bước đồng bộ và cập nhật trên từng lát cắt gồm tám bước chuyển tiếp (mỗi môi trường một bước). Cách này sửa được trục trặc nào và còn để lại trục trặc nào?
   :exlabel:`ex_actor-critic-fully-online`

<!--en:0fd97653-->
1. [code] **Chuẩn gradient và ngưỡng gọt.** ● Chuẩn mà `policy_step_clip` báo cáo là chuẩn của $\hat{\mathbf{g}} = \frac{1}{N} \sum_t \hat{A}_t\, \boldsymbol{\psi}_t$, trong đó $\hat{A}_t$ là trọng số của actor (lợi thế Monte Carlo đã chuẩn hóa ở `mc_weight` và sai số TD thô ở `td_weight`), còn $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$. Cột cuối cùng của `runs` ghi lại giá trị này ở mọi lần cập nhật.
    1. Hãy so sánh chuẩn trung vị của hai nhánh trong `runs`. Coi $N$ số hạng là độc lập và có cùng phân phối, hãy chứng minh rằng

       $$\mathbb{E}\big[\|\hat{\mathbf{g}}\|^2\big] = \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 + \frac{1}{N} \Big( \mathbb{E}\big[\|\hat{A}_t\, \boldsymbol{\psi}_t\|^2\big] - \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 \Big).$$

       Hãy tách trọng số thành phần tín hiệu $\mathbb{E}[\hat{A}_t \mid s_t, a_t] - \mathbb{E}[\hat{A}_t \mid s_t]$ và phần dư còn lại, rồi chứng minh rằng chỉ phần tín hiệu mới đóng góp vào $\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]$. Phần dư lớn trong một trọng số có phương sai đơn vị sẽ tác động thế nào đến chuẩn này?
    1. Tại tác nhân `freeze(0)`, hãy lấy mẫu 50 batch (mỗi batch tám lượt tương tác) bằng `d2l.rollout`. Với mỗi batch, hãy tính chuẩn của `grad_vec(ac, b, d2l.standardize(w))` cho sai số TD và cho lợi thế Monte Carlo `b.reward_to_go(gamma) - ac.value_np(b.obs)`, rồi tính lại lần nữa sau khi hoán vị ngẫu nhiên từng vector trọng số trong nội bộ batch. Chuẩn hóa cả hai trọng số giúp loại bỏ chênh lệch thang đo mà sai số TD thô của `td_weight` mang theo. Phép hoán vị loại bỏ điều gì? Chuẩn của mỗi bộ ước lượng so với phiên bản đã hoán vị của nó ra sao?
    1. Hãy sửa nhánh actor-critic để ghi lại ở mỗi batch độ lệch chuẩn của `delta` (trong `td_weight`) và chuẩn độ biến thiên tham số của actor sau mỗi bước cập nhật (trong `train`). Huấn luyện mười hạt giống theo ba quy tắc: giữ nguyên như mã gốc, đặt `clip=float('inf')`, và dùng `d2l.standardize(delta)` làm trọng số. Hãy so sánh độ biến thiên tham số trong mười lần cập nhật đầu và năm mươi lần cập nhật cuối dưới từng quy tắc, đồng thời đếm số lượt chạy tụt xuống dưới mức trung bình trượt 300 sau khi đã vượt qua 475. Dựa vào độ lệch chuẩn đã ghi và cơ chế co giãn theo từng tọa độ của Adam, hãy giải thích vì sao việc chuẩn hóa một trọng số đang co dần về mức nhiễu của critic lại có thể gây hại ở cuối quá trình huấn luyện, và ngưỡng gọt chuẩn thay đổi điều gì dưới Adam.
   :exlabel:`ex_actor-critic-gradient-norms`

<!--en:405ad163-->
1. [code] **Độ chệch của GAE.** ● Bài tập :exref:`ex_actor-critic-why-baseline-argument-does` đã tìm ra độ chệch của trọng số $\delta_t$ theo sai số critic $e = \hat{V} - V^{\pi}$. Bài tập này mở rộng kết quả đó cho mọi $\lambda$; xét các lượt tương tác kết thúc tự nhiên với $e = 0$ tại và sau thời điểm kết thúc.
    1. Hãy chứng minh rằng

       $$\hat{A}^{\textrm{GAE}}_t = \sum_{l \geq 0} (\gamma \lambda)^l\, \delta^{\pi}_{t+l} - e(s_t) + (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, e(s_{t+k}),$$

       trong đó $\delta^{\pi}$ là sai số TD của $V^{\pi}$. Kết hợp với mệnh đề về điểm tối ưu bên trong khoảng, hãy suy ra độ chệch của số hạng bước $t$ trong ước lượng gradient là $\mathbf{b}(\lambda) = (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, \mathbf{c}_k$ với $\mathbf{c}_k = \mathbb{E}[e(s_{t+k})\, \boldsymbol{\psi}_t]$.
    1. Giả sử $\mathbf{c}_k = q^{k-1} \mathbf{c}_1$ với một vector cố định $\mathbf{c}_1$ và $0 \leq q \leq 1$: ảnh hưởng của hành động lên sai số critic ở các trạng thái về sau suy giảm theo cấp số nhân. Hãy chứng minh rằng $\|\mathbf{b}(\lambda)\| / \|\mathbf{b}(0)\| = (1 - \lambda) / (1 - \gamma \lambda q)$, rồi tính tỷ số này cho các giá trị trong `lams` tại $\gamma = 0.99$ với $q = 1$ và $q = 0.9$. Với mỗi tác nhân trong tám tác nhân của phép thăm dò chính sách đóng băng, hãy chia độ chệch tại từng $\lambda$ cho độ chệch tại $\lambda = 0$ và đối chiếu với tỷ số lý thuyết. Giá trị $q$ nào khớp với thực nghiệm? Nếu tỷ số vượt quá $1$, điều đó cho biết gì về các vector $\mathbf{c}_k$?
    1. Hãy giữ cố định chính sách của `freeze(0)` và tiếp tục khớp riêng critic của nó: chạy thêm 50 batch cập nhật critic mà không cập nhật actor, rồi lặp lại phép thăm dò. Độ chệch tương đối và giá trị $\lambda$ có sai số một lần lấy mẫu nhỏ nhất dịch chuyển như thế nào khi critic được khớp lâu hơn trên chính sách cố định? Điểm tối ưu đo được có dịch về phía $\lambda = 0$ như mệnh đề dự đoán cho critic chính xác không?
   :exlabel:`ex_actor-critic-bias-of-gae`

<!--en:741da015-->
[Thảo luận](https://d2l.discourse.group/t/36801)

<!--en:f3cb366d-->
Phương pháp actor-critic và ước lượng lợi thế tổng quát<br>**sai số TD làm lợi thế · critic bán gradient · đánh đổi độ chệch–phương sai · lợi tức n bước · quét ngược GAE**

<!--en:8e5f789f-->
::: {.slide title="Vì sao phải chờ hết lượt tương tác mới cập nhật?"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:2f0fa2b9-->
- **Nút thắt Monte Carlo:** Đánh trọng số bằng $\hat{G}_t - \hat{V}(s_t)$ phải chờ tới khi lượt tương tác kết thúc và tích lũy phương sai đuôi lớn trên toàn bộ các bước còn lại.

<!--en:e6f4c2ec-->
- **Tổng hợp actor-critic:** Vì $\hat{V}(s_{t+1})$ đã dự đoán $\hat{G}_{t+1}$, ta thay phần đuôi lấy mẫu bằng dự đoán của critic, đánh đổi phương sai phần còn lại của lượt lấy độ chệch của critic còn non.

<!--en:3ad198c4-->
::: {.slide title="Bootstrap tổng phần thưởng còn lại bằng một critic"}

<!--en:fea45a4a-->
[Lợi thế TD]{.kicker}

<!--en:888d2dc6-->
Khai triển một bước của hệ thức truy hồi tổng phần thưởng còn lại $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$ và thế $\hat{V}(s_{t+1})$ cho $\hat{G}_{t+1}$ sẽ biến trọng số đã trừ mức cơ sở $\hat{G}_t - \hat{V}(s_t)$ thành **sai số sai phân thời gian (TD)**:

<!--en:3b4151fc-->
**Kết thúc thực sự so với cắt ngang do hết giờ:** Giá trị tự tiếp nối chỉ bị gán bằng không khi `terminated` đúng ($\hat{V}(s_{\textrm{term}}) = 0$); tại điểm cắt `truncated` do giới hạn 500 bước, thanh gỗ chưa đổ nên giá trị tương lai vẫn khác không.

<!--en:b86ae5e7-->
::: {.slide title="Tính tay một bước chuyển trên CartPole"}

<!--en:21490583-->
[Trực giác cụ thể]{.kicker}

<!--en:afbbe55f-->
- **Critic đã hiệu chỉnh ($\hat{V}(s) = 100$):** Giữ được thăng bằng cho $\delta_t = 1 + 0.99(100) - 100 = 0$; làm đổ thanh gỗ (`terminated`) cho $\delta_t = 1 + 0 - 100 = -99$.

<!--en:bfd3b994-->
- **Critic mới khởi tạo ($\hat{V}(s) \approx 0$):** Cả giữ thăng bằng lẫn làm đổ đều tạo ra cùng sai số TD dương hệt nhau $\delta_t \approx +1$, chưa dạy được gì cho actor cho tới khi critic bắt kịp.

<!--en:07d7b39a-->
::: {.slide title="Critic chính xác mang lại mẫu lợi thế không chệch"}

<!--en:014e75ac-->
[Nền tảng lý thuyết]{.kicker}

<!--en:4c2babd6-->
- **Sai số tại trạng thái hiện tại triệt tiêu:** Sai số $e(s_t) = \hat{V}(s_t) - V^\pi(s_t)$ chỉ phụ thuộc vào $s_t$ và có kỳ vọng bằng không trong gradient chính sách.

<!--en:eb24e44e-->
- **Liên kết với trạng thái kế tiếp:** Sai số $\gamma e(s_{t+1})$ phụ thuộc vào hành động $a_t$ qua $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ và gây chệch cho bước cập nhật của actor.

<!--en:22cb3ce7-->
::: {.slide title="Đánh giá chính sách bán gradient trong critic"}

<!--en:ae66fdcb-->
[Cơ chế của critic]{.kicker}

<!--en:cb73393c-->
- **Cập nhật Bellman lấy mẫu:** Hồi quy $\hat{V}_w(s_t)$ về phía mục tiêu một bước $y_t = r_t + \gamma \hat{V}_w(s_{t+1})$.

<!--en:4722814d-->
- **Vì sao gọi là bán gradient?** Hàm `td_target` chặn gradient đi qua $y_t$ để đạo hàm chỉ được lấy qua dự đoán $\hat{V}_w(s_t)$.

<!--en:7cab5db0-->
::: {.slide title="Đánh đổi độ chệch–phương sai trên chuỗi mười trạng thái"}

<!--en:31238753-->
[Phân tích dạng đóng]{.kicker}

<!--en:fe1ab023-->
- Xét chuỗi tất định gồm 10 trạng thái ($s \to s+1$, nhiễu phần thưởng $\sigma = 0.15$, $\gamma = 0.97$) nơi một critic còn non có sai số giảm dần $e(s) = 0.5(1 - s/9)^2$.

<!--en:698f5425-->
- Một mục tiêu $n$ bước lấy mẫu $n$ phần thưởng rồi tự tiếp nối tại trạng thái $n$:
  $$\textrm{Bias}(n) = \gamma^n e(n), \quad \textrm{Var}(n) = \sigma^2 \frac{1 - \gamma^{2n}}{1 - \gamma^2}$$

<!--en:6de3f706-->
- **Điểm tối ưu nằm giữa ($n = 4$):** $\textrm{MSE} = \textrm{Bias}^2 + \textrm{Var}$ giảm từ $0.17$ tại $n=1$ xuống $0.10$ tại $n=4$, rồi tăng trở lại lên $0.17$ tại $n=10$ (Monte Carlo).

<!--en:0b94c5ac-->
::: {.slide title="Hai cập nhật tham số được dẫn dắt bởi một số vô hướng"}

<!--en:1f34cfe9-->
[Vòng lặp actor-critic]{.kicker}

<!--en:3c971ad6-->
- Mỗi bước chuyển $(s_t, a_t, r_t, s_{t+1})$ tạo ra một sai số TD vô hướng duy nhất $\delta_t = r_t + \gamma \hat{V}_w(s_{t+1}) - \hat{V}_w(s_t)$ dẫn dắt cả hai mạng:
  $$w \leftarrow w + \alpha\, \delta_t\, \nabla_w \hat{V}_w(s_t)$$
  $$\theta \leftarrow \theta + \eta\, \delta_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

<!--en:d4471ad1-->
- **Yêu cầu hai thang thời gian (Konda và Tsitsiklis, 2000):** Nếu actor di chuyển nhanh hơn critic, nó sẽ leo theo các ước lượng giá trị đã lỗi thời; critic phải cập nhật nhanh hơn (`critic_steps = 20` lượt mỗi batch) để bám sát $V^{\pi_\theta}$.

<!--en:506d00e0-->
::: {.slide title="Giới hạn chuẩn gradient của actor dưới Adam" only="pytorch"}

<!--en:f3cf294d-->
[Cơ chế tối ưu hóa]{.kicker}

<!--en:eca6a08f-->
Ta cập nhật actor bằng sai số TD thô (chưa chuẩn hóa) đồng thời giới hạn chuẩn gradient ở `grad_clip = 0.5`:

<!--en:7876bdac-->
**Vì sao dùng $\delta_t$ thô với Adam?** Khi critic hội tụ, $\textrm{std}(\delta_t)$ co lại từ $\sim 3.0$ xuống $\le 0.1$ (chủ yếu là nhiễu của critic). Vì Adam chia cho trung bình trượt dài hạn của bình phương gradient ($\beta_2 = 0.999$), sai số TD thô nhỏ dần sẽ tự nhiên làm giảm cỡ bước hiệu dụng khoảng $\sim 8\times$ khi gần chạm trần, trong khi sai số TD chuẩn hóa theo batch sẽ khuếch đại nhiễu của critic ở giai đoạn cuối.

<!--en:54ba8c42-->
::: {.slide title="Giới hạn chuẩn gradient của actor dưới Adam" only="jax"}

<!--en:f3cf294d-2-->
[Cơ chế tối ưu hóa]{.kicker}

<!--en:eca6a08f-2-->
Ta cập nhật actor bằng sai số TD thô (chưa chuẩn hóa) đồng thời giới hạn chuẩn gradient ở `grad_clip = 0.5`:

<!--en:54bb5e53-->
::: {.slide title="Giới hạn chuẩn gradient của actor dưới Adam (tiếp)" only="jax"}

<!--en:f3cf294d-3-->
[Cơ chế tối ưu hóa]{.kicker}

<!--en:a6e0e4cb-->
Hàm `policy_step_clip` đệm batch và chạy bước cập nhật đã biên dịch kèm giới hạn chuẩn:

<!--en:7876bdac-2-->
**Vì sao dùng $\delta_t$ thô với Adam?** Khi critic hội tụ, $\textrm{std}(\delta_t)$ co lại từ $\sim 3.0$ xuống $\le 0.1$ (chủ yếu là nhiễu của critic). Vì Adam chia cho trung bình trượt dài hạn của bình phương gradient ($\beta_2 = 0.999$), sai số TD thô nhỏ dần sẽ tự nhiên làm giảm cỡ bước hiệu dụng khoảng $\sim 8\times$ khi gần chạm trần, trong khi sai số TD chuẩn hóa theo batch sẽ khuếch đại nhiễu của critic ở giai đoạn cuối.

<!--en:e804c3f4-->
::: {.slide title="Vòng lặp actor-critic TD khớp lặp theo batch"}

<!--en:ce0f4436-->
[Lập trình]{.kicker}

<!--en:a2775fc9-->
Mỗi lần cập nhật thu thập dữ liệu từ 8 lượt tương tác, khớp lại critic qua `critic_steps = 20` lượt hồi quy với các mục tiêu một bước được tính mới liên tục (*TD khớp lặp*), rồi thực hiện một bước actor có gọt gradient:

<!--en:54532a0e-->
::: {.slide title="Ba lựa chọn thiết kế trong actor-critic theo batch"}

<!--en:17e72255-->
[Quyết định thiết kế]{.kicker}

<!--en:d0b6fb39-->
- **1. Khớp lại critic *trước khi* chấm điểm actor:** 20 lượt TD khớp lặp trên `b` chạy trước khi tính $\delta_t$, giúp trọng số của actor mang ít sai số của critic hơn.

<!--en:2cccc504-->
- **2. Tính lại mục tiêu ở mỗi lượt:** Gọi `b.td_target` bên trong vòng lặp 20 bước giúp lan truyền phần thưởng ngược tối đa 20 bước trong mỗi batch.

<!--en:56e1b092-->
- **3. Dùng $\delta_t$ thô + gọt chuẩn gradient ở $0.5$:** Tránh khuếch đại nhiễu critic ở giai đoạn cuối đồng thời kìm hãm các bước TD lớn ban đầu dưới Adam.

<!--en:3af76e05-->
::: {.slide title="Trọng số bootstrap so với Monte Carlo trên CartPole"}

<!--en:5b1e3b8b-->
[So sánh thực nghiệm]{.kicker}

<!--en:267a7970-->
- Để tách riêng tác động của trọng số, `mc_weight` cấp cho REINFORCE đúng `critic_steps = 20` lượt hồi quy và ngưỡng gọt chuẩn gradient `0.5` y hệt.

<!--en:0bd727e8-->
- Trên 40 hạt giống, **REINFORCE + mức cơ sở** chạm mức lợi tức 450 trước ở ít nhất 35 hạt giống, tốn ít hơn $15\%$–$35\%$ số bước môi trường so với actor-critic một bước.

<!--en:e7bfbeaf-->
- Ngưỡng gọt gradient kích hoạt ở $20\%$–$40\%$ số lần cập nhật của actor-critic (do $\delta_t$ ban đầu chưa chuẩn hóa) và $0\%$ ở REINFORCE.

<!--en:5f53ab89-->
::: {.slide title="Vì sao độ chệch của critic còn non làm chậm CartPole giai đoạn đầu"}

<!--en:858fcfb2-->
[Phân tích chẩn đoán]{.kicker}

<!--en:6fbef916-->
- Đo cả hai trọng số trên cùng các quỹ đạo xác nhận phương sai của sai số TD **nhỏ hơn từ $25\times$ đến $60\times$** so với phương sai của lợi thế Monte Carlo.

<!--en:8ffee643-->
- **Vì sao phương sai thấp hơn vẫn không thắng trên CartPole?** Phần thưởng của CartPole là $+1$ tất định mỗi bước, và phép bootstrap tại điểm cắt 500 bước đã loại bỏ phương sai của phần đuôi vô hạn.

<!--en:0ab0bc99-->
- Với 8 lượt tương tác mỗi batch, phương sai Monte Carlo đã nằm trong tầm kiểm soát, trong khi **độ chệch** của critic còn non lại dẫn lệch hướng các bước cập nhật actor ban đầu.

<!--en:2585ca13-->
::: {.slide title="Nội suy tầm nhìn với lợi tức n bước"}

<!--en:5780512f-->
[Lợi tức nhiều bước]{.kicker}

<!--en:c92004dd-->
- **Đầu mút $\lambda = 0$:** Đặt toàn bộ trọng số vào $n = 1$, thu lại sai số TD một bước $\delta_t$.

<!--en:b373039a-->
- **Đầu mút $\lambda \to 1$:** Đặt toàn bộ trọng số vào lợi tức trọn lượt, thu lại $\hat{G}_t - \hat{V}(s_t)$.

<!--en:9642aee8-->
::: {.slide title="Rút gọn kiểu ống lồng lợi tức lambda thành các sai số TD"}

<!--en:de057a66-->
[Biến đổi toán học]{.kicker}

<!--en:51505bcf-->
- **Triệt tiêu kiểu ống lồng:** Mọi lợi thế $n$ bước $\hat{G}^{(n)}_t - \hat{V}(s_t)$ đều thu gọn thành $\sum_{l=0}^{n-1} \gamma^l \delta_{t+l}$ khi các số hạng $\pm \gamma^l \hat{V}(s_{t+l})$ ở giữa triệt tiêu từng cặp.

<!--en:8623aaa7-->
- **Tổng cấp số nhân:** Số hạng $\gamma^l \delta_{t+l}$ xuất hiện ở mọi độ sâu $n \ge l + 1$ với tổng trọng số $(1 - \lambda) \sum_{n > l} \lambda^{n-1} = \lambda^l$.

<!--en:1dbd3f4f-->
::: {.slide title="Ước lượng lợi thế tổng quát chỉ trong hai dòng mã"}

<!--en:fc59d994-->
[Lập trình GAE]{.kicker}

<!--en:c3991695-->
Vì $\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma\lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$, GAE giống hệt phép quét ngược `backward_scan` dùng cho tổng phần thưởng còn lại trong chương thứ §{num:chap_reinforcement_learning}, chỉ khác là chạy trên $\delta_t$ với hệ số chiết khấu $\gamma\lambda$:

<!--en:1073e590-->
::: {.slide title="Quét tham số lambda trên CartPole với ngân sách ngắn" layout="tight"}

<!--en:61fca2e0-->
[Quét thực nghiệm]{.kicker}

<!--en:3a816602-->
- Với GAE, critic khớp **lợi tức $\lambda$** là $G^\lambda_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$; còn actor dùng lợi thế đã chuẩn hóa.

<!--en:b5a93611-->
- Với ngân sách ngắn (50 lần cập nhật × 4 lượt tương tác, 5 hạt giống), các bộ ước lượng phụ thuộc nặng vào bootstrap ($\lambda = 0$ và $\lambda = 0.5$) chững lại ở lợi tức trung vị $150$–$250$.

<!--en:3264577c-->
- Các hỗn hợp tầm nhìn dài hơn ($\lambda \in \{0.9, 0.95, 1.0\}$) đạt mức cao gấp khoảng hai lần (trung vị khoảng $350$–$450$), vì lợi ích từ việc giảm trọng số độ chệch của critic còn non vượt xa lượng nhiễu phần thưởng tăng thêm.

<!--en:3de8713a-->
::: {.slide title="Đo độ chệch và phương sai gradient trên chính sách đóng băng"}

<!--en:9d495338-->
[Thăm dò chính sách đóng băng]{.kicker}

<!--en:0939109b-->
Để tách chất lượng bộ ước lượng khỏi động lực huấn luyện, ta đóng băng 8 tác nhân đã huấn luyện một phần (ở bước cập nhật 40), lấy mẫu 200 batch (mỗi batch 4 lượt tương tác), rồi đo độ chệch và phương sai gradient tương đối so với trung bình 200 batch của $\lambda = 1$:

<!--en:3ebf2459-->
Qua 8 tác nhân đóng băng, tăng $\lambda$ từ $0$ lên $1$ đưa độ chệch về $0$ nhưng làm phương sai tăng hơn $10\times$ (tăng gắt nhất trong khoảng từ $0.95$ lên $1.0$, khi chu kỳ bán rã của $(\gamma\lambda)^l$ nhảy từ $11$ bước lên $69$ bước). Tổng sai số $\textrm{Bias}^2 + \textrm{Var}$ đạt cực tiểu tại **$\lambda \in [0.9, 0.95]$**.

<!--en:86023579-->
::: {.slide title="Vì sao critic chính xác khiến lambda = 0 là tối ưu"}

<!--en:038d89f8-->
[Lý thuyết và thực tế]{.kicker}

<!--en:6408d0dd-->
- **Mệnh đề (critic chính xác $\hat{V} = V^\pi$):** Vì $\mathbb{E}[\delta_{t+l} \mid s_t, a_t, \delta_t, \dots, \delta_{t+l-1}] = 0$ với mọi $l \ge 1$ theo tính chất Markov, mọi số hạng chéo đều triệt tiêu và:
  $$\mathbb{E}\big[(\hat{A}^{\textrm{GAE}}_t)^2 \mid s_t, a_t\big] = \sum_{l=0}^{\infty} (\gamma\lambda)^{2l}\, \mathbb{E}\big[\delta_{t+l}^2 \mid s_t, a_t\big]$$
  biểu thức này đạt cực tiểu chặt tại **$\lambda = 0$**. Do đó, điểm tối ưu nằm bên trong khoảng ($\lambda \approx 0.95$) tồn tại *thuần túy* vì critic chưa hoàn hảo.

<!--en:b33bc58f-->
| Kiến trúc ước lượng | Cấu trúc phần thưởng | Tầm nhìn lượt tương tác | Chi phí phụ thêm | Trường hợp sử dụng điển hình |

<!--en:4de61cbf-->
| **Critic học được + GAE** | Phần thưởng dày theo từng bước | Dài hoặc tiếp diễn | Mạng giá trị + độ chệch critic | Robot, trò chơi, PPO (§{sec_ppo}) |

<!--en:568b29ad-->
| **Mức cơ sở theo nhóm (GRPO)** | Một phán quyết duy nhất ở cuối | Một lần sinh hoàn chỉnh | $K$ lượt chạy song song mỗi prompt | Suy luận LLM có bộ kiểm chứng (§{sec_rl_sequences}) |

<!--en:b465137a-->
::: {.slide title="Kiểm tra khái niệm: sai số TD, tầm nhìn GAE và độ chệch critic"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:6ad34534-->
Hãy giải ba câu hỏi chẩn đoán sau:

<!--en:b60050df-->
1. **Tầm hiệu dụng:** Tại $\gamma = 0.99$, sau bao nhiêu bước $l$ thì trọng số GAE $(\gamma\lambda)^l$ suy giảm còn $0.5$ khi $\lambda = 0.95$ so với khi $\lambda = 1.0$?

<!--en:3a8207d9-->
2. **Thích nghi lịch tham số:** Ở cuối một lượt huấn luyện dài, critic $\hat{V}_w$ đã trở nên gần như chính xác trên mọi trạng thái ghé thăm. Nên tăng $\lambda$ về $1$ hay giảm về $0$?

<!--en:d30eeb70-->
3. **Ước lượng quá cao hằng số:** Giả sử $\hat{V}(s) = V^\pi(s) + c$ với hằng số dương $c > 0$ tại mọi trạng thái chưa kết thúc (và $\hat{V} = 0$ tại trạng thái kết thúc). Liệu $\delta_t$ có còn không chệch?

<!--en:557b98b6-->
**Đáp án:**

<!--en:41c1d72d-->
1. Chu kỳ bán rã $l_{1/2} = \ln 2 / (-\ln(\gamma\lambda))$: với $\lambda = 0.95$ ($\gamma\lambda = 0.9405$), **$l_{1/2} \approx 11.3$ bước**; với $\lambda = 1.0$ ($\gamma\lambda = 0.99$), **$l_{1/2} \approx 69.0$ bước**.

<!--en:76939824-->
2. **Giảm $\lambda$ về $0$:** một khi độ chệch của critic triệt tiêu, các sai số TD tương lai $\delta_{t+l}$ ($l \ge 1$) có kỳ vọng có điều kiện bằng không và chỉ cộng thêm phương sai.

<!--en:213baf08-->
3. **Chỉ không chệch trên các bước chuyển tiếp chưa kết thúc** nơi $\gamma c - c = (\gamma - 1)c$ không phụ thuộc trạng thái; tại bất kỳ trạng thái nào mà một hành động có nguy cơ kết thúc lượt ($e(s') = 0$), lượng $+c$ làm chệch actor theo hướng *né tránh* kết thúc lượt.

<!--en:0bda4151-->
::: {.slide title="Tóm tắt: các bộ ước lượng lợi thế trên phổ TD–MC"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:50ad3804-->
| Bộ ước lượng | Công thức trọng số lợi thế $\hat{A}_t$ | Độ chệch (khi $\hat{V} \neq V^\pi$) | Phương sai một mẫu | Cần lượt đã kết thúc? |

<!--en:75377a47-->
| **TD một bước ($\lambda = 0$)** | $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ | **Cao nhất** ($\gamma \mathbb{E}[e(s_{t+1})]$) | **Thấp nhất** ($1$ chuyển tiếp) | **Không** (trực tuyến hoàn toàn / 1 bước) |

<!--en:5cac73d6-->
| **Lợi tức $n$ bước** | $\sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t)$ | Suy giảm theo $\gamma^n \mathbb{E}[e(s_{t+n})]$ | Tăng theo tầm nhìn $n$ | **Không** (nhìn trước $n$ bước) |

<!--en:cd6d6114-->
| **GAE ($\lambda \in (0, 1)$)** | $\sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$ (`backward_scan`) | Chỉnh được qua $1 - \lambda$ | Cân bằng quanh $\lambda \approx 0.95$ | Cắt đoạn + bootstrap |

<!--en:1e07a48a-->
| **Monte Carlo ($\lambda = 1$)** | $\hat{G}_t - \hat{V}(s_t) = \sum_{l=0}^{T-t-1} \gamma^l r_{t+l} - \hat{V}(s_t)$ | **Bằng không** (mức cơ sở đúng) | **Cao nhất** (tổng toàn bộ đuôi) | **Có** (hoặc cắt giới hạn thời gian) |
