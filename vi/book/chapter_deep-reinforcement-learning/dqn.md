<!--en:b311d0df-->
# Mạng Q sâu

<!--en:128e2fcd-->
Trong :numref:`sec_qlearning`, tác nhân học bảng giá trị hành động qua từng bước chuyển tiếp một, từ dữ liệu do bất kỳ hành vi nào tạo ra. Sang :numref:`sec_deeprl`, chúng ta đã thay bảng chính sách bằng một mạng nơ-ron và huấn luyện nó trên CartPole. Làm điều tương tự cho Q-learning thoạt nhìn chỉ như sửa một dòng mã: để mạng xuất ra hai giá trị hành động và giữ nguyên công thức cập nhật. Với gradient chính sách, phép thay thế này không gây hệ lụy nào vì toàn bộ biến đổi toán học của nó không hề dựa vào cấu trúc bảng. Nhưng với Q-learning, bảng giá trị nằm ngay bên trong mục tiêu $r + \gamma \max_{a'} Q(s', a')$. Một khi bảng được thay bằng mạng, mỗi lần cập nhật sẽ làm dịch chuyển cả mục tiêu lẫn dự đoán, một bước cập nhật làm thay đổi giá trị của cả những trạng thái chưa từng ghé thăm, và lập luận ánh xạ co vốn đảm bảo hội tụ cho phương pháp dạng bảng không còn áp dụng được nữa. Liệu mạng nơ-ron có giữ được đặc quyền học từ mọi bước chuyển tiếp như bảng giá trị hay không?

<!--en:c4c3377b-->
Vào năm 2013, một nhóm nghiên cứu tại DeepMind đã làm cho phép thay thế này hoạt động: một mạng nơ-ron học chơi bảy trò chơi Atari trực tiếp từ điểm ảnh màn hình thông qua việc huấn luyện trên kho lưu trữ các bước chuyển tiếp đã qua :cite:`mnih2013playing`. Họ gọi đó là mạng Q sâu (Deep Q-Network – DQN). Đến năm 2015, cùng kiến trúc mạng và bộ siêu tham số ấy, nay bổ sung thêm một bản sao đóng băng của mạng để tính mục tiêu, đã chơi được 49 trò chơi, trong đó hơn một nửa đạt trình độ ngang ngửa người chơi thử nghiệm :cite:`mnih2015human`. Hai cơ chế giữ cho nó ổn định – kho lưu trữ bước chuyển tiếp và bản sao đóng băng – đã trở thành thành phần quen thuộc của hầu hết mọi phương pháp học sâu ngoài chính sách kể từ đó. Chúng cũng mang lại cho tác nhân khả năng mà các mục trước không có: actor-critic chỉ dùng mỗi batch một lần và PPO dùng trong vài epoch, còn DQN huấn luyện lặp đi lặp lại rất nhiều lần trên mọi bước chuyển tiếp đã lưu.

<!--en:d6dac93a-->
Trước tiên, chúng ta chỉ ra vì sao phép thay thế ngây thơ có thể thất bại thông qua một ví dụ bảy trạng thái mà trọng số tăng không giới hạn dù không hề có nhiễu lấy mẫu. Sau đó, ta xây dựng DQN trên CartPole, thử bỏ bản sao đóng băng để xem nó ngăn chặn hiện tượng gì, và kết thúc bằng độ chệch dương do phép lấy cực đại trong mục tiêu gây ra cùng một chỉnh sửa nhỏ giúp giảm độ chệch ấy. :numref:`sec_regularized` từng thay phép cực đại đó bằng cực đại mềm, còn ở đây ta giữ nguyên cực đại cứng.

<!--en:d4e4bda9-->
Ta tiếp tục dùng CartPole với hệ số chiết khấu $0.99$, nhưng quy định ngân sách huấn luyện là $50{,}000$ bước môi trường vì độ dài mỗi lượt tương tác thay đổi khi chính sách tốt dần lên. Cứ sau hai bước môi trường, tác nhân thực hiện một bước gradient trên một minibatch gồm 128 bước chuyển tiếp đã lưu. Mạng Q ánh xạ trạng thái qua hai tầng ẩn (mỗi tầng 128 đơn vị) tới một giá trị cho mỗi hành động, và hành động tham lam là argmax. Chiến lược khám phá là $\epsilon$-tham lam với $\epsilon$ giảm tuyến tính từ 1 xuống 0.05 trong 10 000 bước đầu theo hàm `linear_schedule` của :numref:`sec_qlearning`. Hàm `make_env` khởi tạo môi trường với đối số tùy chọn `copies` cho phép nhân bản mỗi hành động thành nhiều bản sao (phục vụ thí nghiệm cuối mục này, còn trước đó giữ bằng 1).

<!--en:951d39c8-->
Tiếp theo, `make_qnet(seed, copies=1)` khởi tạo một MLP hai tầng ẩn có gắn hạt giống, ánh xạ trạng thái 4 chiều của CartPole sang $2 \times \text{copies}$ giá trị hành động:

<!--en:fda610a6-->
Các tầng của mạng Q dùng `d2l.Linear` với phép khởi tạo đều được mô tả ở :numref:`sec_deeprl`. Trong các lượt chạy thử của chúng ta, nếu dùng khởi tạo mặc định của Flax thì DQN này giải được CartPole trên ít hạt giống hơn.

<!--en:61874785-->
## Nguồn gây mất ổn định

<!--en:1c0358b2-->
### Cập nhật bán gradient

<!--en:aebed964-->
Khi thay bảng giá trị ở :numref:`sec_qlearning` bằng mạng $Q_w$ có tham số $w$, quy tắc cập nhật vẫn giữ nguyên bản chất là một bước bán gradient hướng tới mục tiêu bootstrap. Lấy mẫu một bước chuyển tiếp $(s, a, r, s')$, lập mục tiêu

<!--en:a77af6e1-->
giữ cố định $y$, rồi thực hiện một bước tối ưu hóa kéo $Q_w(s, a)$ về phía $y$. Hàm chỉ báo sẽ tắt phần bootstrap khi $s'$ kết thúc lượt tương tác. Từng bước riêng lẻ là một bước hồi quy thông thường hướng tới một con số cố định. Tuy nhiên, cả dãy bước lại không phải là hạ gradient trên bất kỳ hàm mục tiêu cố định nào vì con số mục tiêu dịch chuyển theo $w$ – điều mà :numref:`sec_deeprl` đã nhận xét đối với mọi mục tiêu bootstrap. Do đó, hàm mất mát giảm chỉ cho thấy mạng đang khớp tốt với mục tiêu hiện tại của nó chứ không đảm bảo bản thân các mục tiêu đó là đúng.

<!--en:c48b5ef8-->
Đối với bảng giá trị, cập nhật kỳ vọng là một bước lặp giá trị có giảm chấn, và phép cập nhật ngược Bellman là một ánh xạ co (:numref:`sec_valueiter`): nó co sai số lớn nhất trên mọi trạng thái theo hệ số $\gamma$. Mạng nơ-ron không thể biểu diễn mọi hàm sau bước cập nhật ngược, nên mỗi lần hồi quy chỉ trả về hàm thuộc lớp mô hình nằm gần mục tiêu nhất. Độ "gần" được đo bằng bình phương tối thiểu trên dữ liệu huấn luyện, trong đó sai số tại mỗi trạng thái được tính trọng số tỷ lệ với tần suất dữ liệu ghé thăm trạng thái đó; với đặc trưng tuyến tính, phép khớp này là một phép chiếu. Bước cập nhật ngược co sai số cực đại, trong khi bước khớp hồi quy lại co sai số trung bình có trọng số theo tần suất ghé thăm. Hai thước đo này lệch nhau: một phép khớp làm giảm sai số trung bình có trọng số vẫn có thể làm phình sai số tại một trạng thái ít gặp, rồi bước cập nhật ngược kế tiếp lại đưa sai số đó vào mục tiêu của các trạng thái dẫn tới nó. Khi dữ liệu đến từ chính chính sách đang được đánh giá, hai thước đo hòa hợp đủ tốt để đặc trưng tuyến tính hội tụ :cite:`Tsitsiklis.VanRoy.1997`. Nhưng với dữ liệu thu từ một chính sách khác, ngay cả đặc trưng tuyến tính cũng có thể phân kỳ.

<!--en:1f9d0f60-->
### Dữ liệu tương quan và mục tiêu di động

<!--en:069d56a1-->
Hai mối ghép nối khiến bài toán dùng mạng khó hơn hẳn dạng bảng trong thực tế. Mối ghép thứ nhất nằm ở dữ liệu. Các bước chuyển tiếp liên tiếp trong cùng một lượt tương tác gần như giống hệt nhau vì xe và thanh cân bằng chỉ nhích rất nhẹ sau mỗi bước, nên nếu huấn luyện trực tiếp trên dòng dữ liệu vừa tới, mạng sẽ cập nhật liên tiếp nhiều lần vào một vùng hẹp của không gian trạng thái. Bảng giá trị chỉ sửa đúng ô vừa ghé thăm nên tính tương quan chỉ làm chậm tốc độ học. Ngược lại, mạng nơ-ron thay đổi dự đoán tại nhiều trạng thái sau mỗi bước cập nhật (:numref:`fig_rl_table_vs_network`), nên một chuỗi cập nhật tương tự nhau có thể ghi đè làm hỏng những gì mạng đã học ở vùng khác.

<!--en:e39f7031-->
Mối ghép thứ hai nằm ở mục tiêu. Mục tiêu $y$ chứa $Q_w$, nên mỗi bước của bộ tối ưu vừa thay đổi dự đoán vừa thay đổi luôn con số mà dự đoán đang hồi quy tới. Critic trong :numref:`sec_actorcritic` cũng có mối ghép này, nhưng nó được khớp lại trên các bước chuyển tiếp mới tinh của chính sách hiện tại sau mỗi lần cập nhật, nên sai số tại những trạng thái mà chính sách ghé thăm sớm bị phơi bày và hiệu chỉnh.

<!--en:8462ae85-->
### Bộ ba tử thần và phản ví dụ của Baird

<!--en:b7a799b3-->
Ba thành phần cùng hội tụ trong phiên bản dùng mạng của Q-learning: *xấp xỉ hàm*, *bootstrap* và *dữ liệu ngoài chính sách* (tức dữ liệu thu thập bởi một chính sách khác với chính sách đang cần học giá trị). :numref:`fig_rl_deadly_triad` sắp xếp các thuật toán của chương này và chương trước theo những thành phần mà chúng sử dụng. Mỗi vùng giao của hai thành phần đều chứa một phương pháp hội tụ dưới các điều kiện riêng của nó. Q-learning dạng bảng thực hiện bootstrap từ dữ liệu ngoài chính sách và hội tụ dưới điều kiện cỡ bước của :numref:`sec_qlearning`. Học sai phân thời gian tuyến tính – tức critic của actor-critic ở dạng đơn giản nhất – kết hợp bootstrap với xấp xỉ hàm và hội tụ cho đặc trưng tuyến tính khi dữ liệu đến từ chính sách đang đánh giá. Sao chép hành vi khớp mạng trên dữ liệu ngoài chính sách mà không bootstrap, quy về hồi quy có giám sát với nhãn cố định. Đây là các điều kiện đủ chứ không phải định lý khẳng định cứ hai thành phần là an toàn: học sai phân thời gian phi tuyến vẫn có thể phân kỳ ngay cả khi theo chính sách :cite:`Tsitsiklis.VanRoy.1997`. Tên gọi *bộ ba tử thần* chỉ sự xuất hiện đồng thời của cả ba thành phần :cite:`Sutton.Barto.2018,vanHasselt.Doron.Strub.ea.2018`.

<!--en:cf009db2-->
Phản ví dụ của Baird cô lập bộ ba này trong một bài toán tuyến tính bảy trạng thái :cite:`Baird.1995`. Mọi phần thưởng đều bằng không, nên hàm giá trị thật bằng không và biểu diễn được chính xác bởi $w = 0$. Phép tính dùng cập nhật sai phân thời gian kỳ vọng nên hoàn toàn không có nhiễu lấy mẫu. Nó đánh trọng số đều cho cả bảy trạng thái (một phân phối ngoài chính sách) trong khi đánh giá một chính sách luôn chuyển sang trạng thái 7:

<!--en:9265af0e-->
Sau giai đoạn quá độ ban đầu, trọng số tăng theo một hệ số nhân cố định sau mỗi lượt quét: sau một nghìn lượt quét, chuẩn cực đại của trọng số tăng từ $10$ lên $335$, và giá trị mà bộ trọng số gán cho trạng thái 7 lên tới $677$ dù giá trị thật bằng không. Ở đây không hề có sai số lấy mẫu, và giảm cỡ bước chỉ làm chậm tốc độ phân kỳ chứ không triệt tiêu được nó. Vì hàm giá trị thật biểu diễn được chính xác nên nguyên nhân cũng không phải sai số xấp xỉ. Dưới phép đánh trọng số ngoài chính sách, cập nhật kỳ vọng tồn tại một hướng mà dọc theo đó trọng số phình ra mãi :cite:`Sutton.Barto.2018`. Ngược lại, nếu đánh trọng số các trạng thái theo đúng tần suất ghé thăm của chính sách đang đánh giá thì hiện tượng phân kỳ chấm dứt, dù giá trị hội tụ sẽ sai tại những trạng thái mà phân phối này không bao giờ ghé qua (bài tập :exref:`ex_dqn-baird-on-policy`).

<!--en:7be64a52-->
Phát lại kinh nghiệm và mạng mục tiêu không loại bỏ thành phần nào của bộ ba tử thần. Chúng làm giảm tương quan theo thời gian và làm chậm tốc độ biến đổi của mục tiêu, giúp quá trình huấn luyện ổn định hơn nhiều trong thực tế dù không khôi phục được đảm bảo hội tụ tổng quát.

<!--en:23dec802-->
![Bộ ba tử thần. Mỗi vòng tròn biểu diễn một thành phần, và mỗi vùng tương ứng với một thuật toán đã học trong hai chương này; phần tâm giao của cả ba thành phần là nơi DQN và Q-learning ngoại tuyến cư ngụ, cũng là nơi phản ví dụ của Baird cho thấy hiện tượng phân kỳ có thể xảy ra. Bỏ đi bất kỳ một thành phần nào cũng mở ra lập luận hội tụ dưới các điều kiện riêng về cỡ bước, độ phủ dữ liệu và biểu diễn: bộ ba này là một khuôn mẫu cảnh báo chứ không phải định lý điều kiện cần và đủ.](../img/mdl-rl-deadly-triad.svg)

<!--en:d64bdad9-->
## Phát lại kinh nghiệm và mạng mục tiêu

<!--en:5f272508-->
DQN hóa giải hai mối ghép nối bằng hai cơ chế, mỗi cơ chế xử lý một mối ghép. :numref:`fig_rl_dqn_dataflow` minh họa cách chúng phối hợp với nhau.

<!--en:2bfefa15-->
![Q-learning sâu dưới góc nhìn luồng dữ liệu. Chính sách hành vi tương tác thông qua mạng trực tuyến; các bước chuyển tiếp đi vào bộ đệm phát lại, và các minibatch lấy mẫu đều sẽ xáo trộn trật tự thời gian, giúp dữ liệu gần như độc lập và tái sử dụng được. Mục tiêu hồi quy được tính từ bản sao đóng băng của mạng, làm mới sau mỗi $C$ bước nên mục tiêu đứng yên giữa hai lần đồng bộ. Gradient chỉ truyền theo đúng một nhánh vào mạng trực tuyến; nhánh đánh dấu từ bản sao đóng băng không mang gradient. Mỗi bước chuyển tiếp lưu trữ đều kèm cờ $\mathrm{term}$, và mặt nạ $1 - \mathrm{term}$ trong mục tiêu chỉ dừng bootstrap khi lượt tương tác thực sự kết thúc. Bộ đệm trong hình đang đầy và loại bỏ dần các phần tử cũ nhất – trạng thái ổn định của một lượt chạy dài; trong các thí nghiệm của mục này, ngân sách 50 000 bước chưa làm đầy vòng đệm 200 000 ô nên không có phần tử nào bị loại bỏ.](../img/mdl-rl-dqn-dataflow.svg)

<!--en:55e44b01-->
### Phát lại kinh nghiệm

<!--en:2f2b808e-->
Giải pháp cho dữ liệu tương quan là *bộ đệm phát lại kinh nghiệm* (experience replay buffer) :cite:`Lin.1992`. Mọi bước chuyển tiếp đều được lưu vào một mảng lớn, và mỗi minibatch huấn luyện được lấy mẫu đều từ mảng đó. Nhờ vậy, một minibatch pha trộn các bước chuyển tiếp thu thập ở nhiều thời điểm khác nhau, đồng thời mỗi bước chuyển tiếp được tái sử dụng trong nhiều lần cập nhật. Q-learning cho phép làm điều này vì mục tiêu của $(s, a, r, s')$ không phụ thuộc vào chính sách đã chọn hành động $a$. Tuy nhiên, phát lại kinh nghiệm cũng có mặt trái: phần lớn bước chuyển tiếp trong kho được thu thập bởi các chính sách cũ, nên sai số trong mục tiêu có thể tồn đọng qua nhiều lần cập nhật cho đến khi hành vi hiện tại ghé thăm lại những trạng thái chứa sai số đó.

<!--en:ff315f26-->
Lớp `ReplayBuffer` lưu năm trường của một bước chuyển tiếp trong các mảng cấp phát sẵn: trạng thái, hành động, phần thưởng, trạng thái kế tiếp và cờ `term` ghi nhận sự kiện kết thúc lượt. Phương thức `add` ghi bước chuyển tiếp mới vào ô trống kế tiếp (ghi đè lên phần tử cũ nhất khi mảng đầy), còn `sample` lấy mẫu đều `batch_size` ô và trả về dưới dạng đối tượng `Batch` của :numref:`sec_policygradient`:

<!--en:1f440462-->
Sức chứa dùng trong mục này là $200{,}000$ bước chuyển tiếp, lớn hơn ngân sách $50{,}000$ bước nên không có bước chuyển tiếp nào bị ghi đè; bài tập :exref:`ex_dqn-shrink-buffer` khảo sát bộ đệm nhỏ hơn. Phương thức `sample` khai báo mỗi bước chuyển tiếp là một mảnh lượt tương tác có độ dài bằng một, vì phép lấy mẫu đều không giữ trật tự lượt. Trên một batch như vậy, `reward_to_go` chính là bản thân phần thưởng, còn `truncation_bootstrap` của :numref:`sec_deeprl` cộng thêm $\gamma (1 - \mathrm{term})\, \hat{V}(s')$ cho ước lượng giá trị $\hat V$ tương ứng, nên tổng của chúng đúng bằng mục tiêu một bước mà `td_target` ở :numref:`sec_actorcritic` tính toán. Phát lại kinh nghiệm chỉ giữ lại mục tiêu một bước, đó là lý do nó gắn liền với bootstrap một bước. Mục tiêu $n$ bước đòi hỏi các bước chuyển tiếp liên tiếp nhau nên bộ đệm sẽ phải lưu giữ cả thứ tự của chúng (xem bài tập :exref:`ex_dqn-nstep-replay`).

<!--en:c26cac42-->
### Mạng mục tiêu

<!--en:4e0657d7-->
Giải pháp cho mục tiêu di động là *mạng mục tiêu* (target network) :cite:`mnih2015human`. Một bản sao đóng băng $Q_{w^-}$ của mạng trực tuyến đứng ra tính mọi giá trị bootstrap,

<!--en:d6901edc-->
và bản sao này được đồng bộ với trọng số trực tuyến, $w^- \leftarrow w$, sau mỗi $C$ bước môi trường (ở đây là 250). Giữa hai lần đồng bộ, các mục tiêu đứng yên và mạng trực tuyến giải một bài toán hồi quy thông thường. Dự đoán chỉ phản hồi ngược vào mục tiêu mỗi lần đồng bộ một lần thay vì sau từng bước gradient. Critic ở :numref:`sec_actorcritic` có thể bootstrap ngay từ bộ trọng số mới nhất của nó vì mỗi batch đều là dữ liệu mới thu thập; bộ đệm phát lại làm mất tính tươi mới đó, nên DQN chấp nhận dùng mục tiêu trễ vài trăm bước để đổi lấy một bài toán hồi quy biến đổi chậm.

<!--en:2aad4569-->
Hai chốt kiểm soát nữa giúp giới hạn độ lớn của mỗi bước cập nhật. Hàm mất mát Huber có dạng bậc hai với phần dư nhỏ hơn 1 và tuyến tính khi lớn hơn 1, nên đạo hàm của nó theo dự đoán không bao giờ vượt quá 1. Tuy nhiên, gradient đầy đủ còn chứa nhân tử $\nabla_w Q_w(s, a)$ mà hàm mất mát Huber không chặn được, vì vậy phép cập nhật gọt thêm chuẩn gradient tham số ở mức 10 – giá trị mặc định của Stable-Baselines3 thay vì bài báo gốc :cite:`Raffin.Hill.Gleave.ea.2021`. Trong mã nguồn, `q_values` chạy mạng trên mảng trạng thái NumPy mà không ghi nhận gradient, `fit_q` thực hiện một bước Huber có gọt gradient kéo $Q_w(s, a)$ về phía mục tiêu cố định $y$, còn `q_step` là bước cập nhật DQN: mục tiêu được tính bằng `batch.td_target` với phần bootstrap $\max_{a'} Q_{w^-}(s', a')$ lấy từ bản sao đóng băng.

<!--en:bee12a54-->
Hàm `q_values` chính là `d2l.forward_np`, biên dịch một lượt lan truyền xuôi cho mỗi cấu trúc mạng (:numref:`sec_utils`). Bước gọt chuẩn nằm sẵn trong chuỗi bộ tối ưu, và `q_step` được biên dịch gộp cả phép tính `td_target` bên trong. Vì hàm biên dịch nhận đầu vào là các mảng chứ không nhận `d2l.Batch`, nên `q_step` nhận từng cột của batch rồi dựng lại đối tượng `Batch` bên trong chỉ để gọi `td_target`.

<!--en:b53114de-->
### Vòng lặp huấn luyện

<!--en:02d20d5a-->
Những thành phần của bộ học khác nhau giữa các framework được gói trong `make_learner`: bản sao đóng băng, bộ tối ưu, hàm `update` thực hiện một bước theo quy tắc cập nhật `step` trên batch lấy mẫu, và hàm `sync` sao chép trọng số trực tuyến sang bản sao đóng băng.

<!--en:dec6d9e3-->
`nnx.cached_partial` gắn kết mạng trực tuyến, bản sao và bộ tối ưu vào bước cập nhật đã biên dịch một lần duy nhất, giúp vòng lặp không phải duyệt lại cây mô-đun ở mỗi lần gọi.

<!--en:d48e636d-->
Vòng lặp hành động theo chiến lược $\epsilon$-tham lam thông qua `epsilon_greedy` của :numref:`sec_qlearning` (chọn hành động ngẫu nhiên với xác suất $\epsilon$ và chọn argmax trong trường hợp còn lại), lưu mọi bước chuyển tiếp vào bộ đệm, và sau 1000 bước khởi động ban đầu sẽ gọi `update` trên một minibatch lấy mẫu cứ mỗi hai bước một lần. Một công tắc duy nhất thiết lập thí nghiệm của mục này: với `use_target=True`, bản sao được làm mới sau mỗi `sync_every` bước; với `use_target=False`, bản sao được làm mới ngay sau từng bước, tức mục tiêu được tính từ chính mạng trực tuyến theo công thức ngây thơ không có mạng mục tiêu. Đối số `step` chọn quy tắc cập nhật, còn `copies` chọn số bản sao của mỗi hành động. Cuối mỗi lượt tương tác, bộ sinh trả về tổng số bước đã đi, lợi tức của lượt đó và ước lượng $\max_a Q_w(s_0, a)$ của mạng tại trạng thái xuất phát ở tâm $s_0 = \mathbf{0}$.

<!--en:5fed1bb3-->
Bộ đệm chỉ lưu cờ `terminated`, tuyệt đối không lưu `truncated`. Một lượt CartPole bị cắt ở bước 500 kết thúc tại một trạng thái vẫn còn tương lai phía trước, và :numref:`sec_qlearning` đã chỉ ra rằng nếu che mặt nạ tắt bootstrap tại đó thì ta sẽ dạy mạng rằng việc tiếp tục sống sót chẳng có giá trị gì; bài tập :exref:`ex_dqn-terminated-not-done` khảo sát chi tiết hậu quả này.

<!--en:ecb04604-->
### Nghiên cứu cắt bỏ mạng mục tiêu

<!--en:3bbdd245-->
Bản sao đóng băng có thực sự cần thiết không? Ta huấn luyện mỗi nhánh với ba hạt giống giống hệt nhau ngoại trừ công tắc bật/tắt mạng mục tiêu. Các nhận xét dưới đây về tần suất xuất hiện của hiện tượng qua các hạt giống đều đã được kiểm chứng trên hai mươi hạt giống mỗi nhánh. Các mạng được khởi tạo bên ngoài vòng lặp huấn luyện để những ô mã sau có thể đánh giá các tác nhân đã huấn luyện. Hàm `train_checked` bọc ngoài `train_dqn`: nó thu thập bản ghi theo từng lượt tương tác và, ngay khi kết thúc lượt đầu tiên vượt qua mỗi bội số của 5000 bước môi trường (cũng như một lần nữa khi hết ngân sách), cho chạy *chính sách tham lam* – luôn chọn $\mathrm{argmax}_a Q_w(s, a)$ – trong mười lượt trên một bản sao môi trường tách biệt; `d2l.evaluate` là hàm đánh giá Monte Carlo ở :numref:`sec_valueiter` tính lợi tức trung bình của chính sách qua nhiều lượt, còn `greedy` biến mạng Q thành chính sách như vậy. Các đợt kiểm tra này không can thiệp vào quá trình huấn luyện; ta sẽ đọc chúng sau khi hiểu rõ diễn biến của ước lượng giá trị.

<!--en:c5068294-->
Sử dụng `train_checked`, bây giờ ta huấn luyện ba hạt giống cho mỗi nhánh trong `arms = ('DQN', 'no target network')`, lưu bản ghi huấn luyện từng lượt vào `runs` và điểm đánh giá tham lam định kỳ vào `checks`:

<!--en:107c7b9d-->
Vì các hạt giống hoàn thành số lượt tương tác khác nhau nên ta vẽ đồ thị theo số bước môi trường – đơn vị dùng để quy định ngân sách. Hàm `d2l.on_grid` lấy mẫu lại bản ghi theo lượt của từng lần chạy lên chung một lưới bước môi trường, và `d2l.plot_curves` vẽ đường trung vị qua các hạt giống kèm dải biên từ hạt giống thấp nhất đến cao nhất:

<!--en:6a4f41ed-->
Khi có mạng mục tiêu, mọi hạt giống đều cải thiện từ mức lợi tức khoảng 20 của chính sách ngẫu nhiên lên hàng trăm, dù đường cong vẫn còn gập ghềnh. Lợi tức của chính sách hành vi thấp hơn năng lực thực của chính sách vì tỷ lệ khám phá cuối cùng $\epsilon = 0.05$ vẫn ép chọn ngẫu nhiên một lần trong mỗi hai mươi bước. Ngược lại, khi không có mạng mục tiêu, lợi tức không bao giờ vượt lên trên mức ngẫu nhiên và chẳng mấy chốc tụt xuống khoảng 9 – đúng bằng độ dài một lượt tương tác khi xe bị đẩy liên tục về cùng một phía ở mọi bước.

<!--en:e5baa4b5-->
Các ước lượng giá trị phơi bày nguyên nhân thất bại. Vòng lặp huấn luyện ghi lại $\max_a Q_w(s_0, a)$ tại trạng thái xuất phát ở tâm, và ta có thể tính trước giá trị đích mà nó phải tiến tới. Bộ đệm chỉ tắt bootstrap theo cờ `terminated`, nên phép cập nhật tiếp tục bootstrap xuyên qua ngưỡng cắt 500 bước trong khi trạng thái không chứa đồng hồ đếm thời gian. Do đó, mạng học giá trị của một bài toán tiếp diễn vô hạn, nơi giới hạn thời gian chỉ dừng việc thu thập dữ liệu chứ không kết thúc quá trình. Một chính sách giữ thăng bằng mãi mãi thu về $\sum_t \gamma^t = 1/(1-\gamma) = 100$ tính từ lúc bắt đầu, và không chính sách nào thu được nhiều hơn vì mỗi bước chỉ trả thưởng 1. Đường nét đứt đánh dấu mức trần này:

<!--en:774b2742-->
Ước lượng của DQN tăng dần lên sát mức trần, trong khi ước lượng không dùng mạng mục tiêu vọt qua $10^8$. Sự bùng nổ này lao thẳng lên trên thay vì đi theo hướng tùy ý bởi CartPole trả thưởng 1 ở mọi bước. Mọi mục tiêu của bước chuyển tiếp chưa kết thúc lượt đều có dạng $1 + \gamma \max_{a'} Q_w(s', a')$, lớn hơn đầu ra đã chiết khấu của chính mạng đó một đơn vị; và bộ tham số dùng chung khi nâng $Q_w(s, a)$ lên gần mục tiêu cũng đồng thời nâng luôn $Q_w(s', \cdot)$ vì $s'$ nằm ngay sát $s$. Thế là mục tiêu cứ chạy trước dự đoán ở mọi bước và không gì kìm lại được đà leo thang. :numref:`fig_rl_target_feedback` vẽ chu trình phản hồi này cùng nhánh duy nhất bị bản sao đóng băng cắt đứt.

<!--en:b745e16a-->
![Q-learning không có mạng mục tiêu trên CartPole. Một bước gradient nâng $Q_w(s, a)$ về phía mục tiêu $y$; bộ trọng số dùng chung kéo $Q_w(s', \cdot)$ tăng theo; mục tiêu kế tiếp được tính từ $Q_w(s', \cdot)$ nên lại dâng cao hơn, và bước cập nhật sau tiếp tục đuổi theo mục tiêu mới đó. Bản sao đóng băng $Q_{w^-}$ đứng ra tính mục tiêu thay thế sẽ cắt đứt nhánh được đánh dấu cho tới kỳ đồng bộ tiếp theo.](../img/mdl-rl-target-feedback.svg)

<!--en:547603cc-->
Bản sao đóng băng giữ yên mục tiêu trong 125 bước gradient, nên giá trị chỉ có thể nhích lên từng nấc sau mỗi lần đồng bộ. Giả sử mọi giá trị khởi đầu bằng không và mạng trực tuyến khớp chính xác tuyệt đối các mục tiêu của nó giữa hai kỳ đồng bộ. Khi đó, sau $n$ lần đồng bộ không một giá trị nào vượt quá

<!--en:7368074c-->
tức lợi tức chiết khấu của $n$ bước có phần thưởng bằng 1. Ngân sách huấn luyện chứa khoảng 196 lần đồng bộ sau bước gradient đầu tiên, giới hạn giá trị tại trạng thái xuất phát ở mức khoảng 86. Đường ước lượng trên đồ thị bám sát cận trên này, nhỉnh hơn vài điểm từ khoảng bước 10 000 trở đi và kết thúc trên mức 86 ở mọi hạt giống nhờ khả năng khái quát hóa của mạng: một bước nâng giá trị của một trạng thái cũng nâng luôn các trạng thái lân cận, khiến giá trị lan truyền nhanh hơn tốc độ một bước cập nhật ngược mỗi kỳ đồng bộ (xem bài tập :exref:`ex_dqn-sync-period`).

<!--en:f4528e64-->
Mạng mục tiêu là một cách khắc phục vòng phản hồi này nhưng không phải cách duy nhất. PQN :cite:`Gallici.Fellows.Ellis.ea.2025` bỏ cả bản sao đóng băng lẫn bộ đệm phát lại, chuẩn hóa kích hoạt của mọi tầng ẩn và thu thập dữ liệu song song từ nhiều môi trường; bài tập :exref:`ex_dqn-layernorm` thử nghiệm kỹ thuật chuẩn hóa này trên CartPole.

<!--en:f1b8c48d-->
### Đánh giá chính sách tham lam

<!--en:ff7ed917-->
Đường cong lợi tức trong lúc huấn luyện là một thước đo tóm tắt khá tệ cho lượt chạy: nó pha lẫn các hành động khám phá, giá trị cuối cùng phụ thuộc vào thời điểm dừng ngẫu nhiên, còn việc chọn giá trị cao nhất sau khi nhìn toàn bộ đường cong lại tâng bốc mọi phương pháp. Vì thế, ta đánh giá chính sách tham lam tại các mốc ngân sách ấn định trước. Đó chính là các đợt kiểm tra mà `train_checked` đã ghi lại – lợi tức tham lam trung bình trên mười lượt sau mỗi 5000 bước môi trường và một lần ở cuối ngân sách:

<!--en:113dd0c2-->
Đo theo cách này, chính sách tham lam của DQN chủ yếu dao động ở mức lợi tức 50 đến 250 trong 30 000 bước đầu (đôi khi có đợt kiểm tra sớm chạm 500), rồi đạt mức 500 ở đa số hạt giống trong khoảng từ 35 000 đến 45 000 bước. Tuy nhiên, một đợt kiểm tra đạt điểm cao chưa phải kết quả vĩnh viễn: một số hạt giống về sau tụt lại hàng trăm điểm như thấy ở một hạt giống trong kết quả in ra, và khoảng một nửa trong số hai mươi hạt giống gặp hiện tượng này. Nếu không có mạng mục tiêu, chính sách tham lam không bao giờ trụ quá khoảng 10 bước ở bất kỳ mốc kiểm tra nào, nên huấn luyện lâu hơn cũng không cứu vãn được. Dù DQN huấn luyện lặp lại nhiều lần trên từng bước chuyển tiếp đã lưu, nó vẫn cần nhiều bước môi trường hơn để giữ thăng bằng trọn lượt so với PPO dùng bốn epoch mỗi batch ở :numref:`sec_ppo`.

<!--en:a4a3e02e-->
Lợi tức tham lam cho biết chính sách tốt đến đâu, chứ không cho biết mạng có tự đánh giá đúng độ tốt đó hay không. :citet:`Hasselt.Guez.Silver.2016` kiểm tra ước lượng giá trị bằng cách đối chiếu với lợi tức chiết khấu thực tế mà chính sách tham lam kiếm được – đại lượng mà ước lượng đó tuyên bố dự đoán. Hàm `audit` tính ba con số cho mạng đã huấn luyện: lợi tức tham lam trên 100 lượt, lợi tức chiết khấu của chính sách tham lam trên 20 lượt (`d2l.evaluate` kèm `gamma`), và ước lượng $\max_a Q_w(s_0, a)$. Vì các lượt tương tác đều bắt đầu sát trạng thái tâm nên lợi tức chiết khấu đo đúng giá trị tại $s_0$. Dưới giới hạn 500 bước, ngay cả một chính sách hoàn hảo cũng chỉ thu được $(1 - \gamma^{500})/(1 - \gamma) \approx 99.3$, thấp hơn đôi chút so với mức trần của bài toán tiếp diễn vô hạn.

<!--en:1a6f6a89-->
Ở những hạt giống mà chính sách tham lam giữ thăng bằng thành công, giá trị ước lượng nằm trong khoảng tám điểm quanh lợi tức chiết khấu thực tế (thường thấp hơn một chút vì giá trị vẫn đang trên đà tăng khi hết ngân sách: đồ thị giá trị trạng thái đầu ở trên vẫn chưa đi ngang). Ngược lại, ở những hạt giống mà chính sách tham lam thất bại (chiếm khoảng hai phần năm số hạt giống), ước lượng lại cao hơn mức chính sách thực sự đạt được, vượt quá 20 điểm ở khoảng một nửa số lượt thất bại đó. Với chỉ hai hành động, các lượt chạy thất bại này là dấu hiệu duy nhất cho thấy mạng hứa hẹn cao hơn khả năng thực hiện của chính sách – quá ít ỏi và pha tạp với các sai số khác nên khó đo lường tách bạch. Muốn có phép kiểm chứng rõ ràng hơn, ta cần phép lấy cực đại trên nhiều hành động hơn.

<!--en:aa00c0b7-->
## Hiện tượng ước lượng quá cao

<!--en:5f8d90a6-->
### Độ chệch cực đại hóa qua các con số

<!--en:099f8fba-->
Mục tiêu :eqref:`eq_dqn_target` lấy cực đại trên các giá trị hành động ước lượng. Khi ước lượng có nhiễu, $\mathbb{E}[\max_{a'}\hat{Q}(s',a')]\geq\max_{a'}\mathbb{E}[\hat{Q}(s',a')]$, và bất đẳng thức trở thành ngặt hễ nhiễu có thể làm đảo ngôi hành động lớn nhất. :numref:`sec_qlearning` đã minh họa độ chệch này trên bảng giá trị, còn :numref:`sec_regularized` đã chỉ ra rằng cực đại cứng chính là giới hạn khi $\beta\to0$ của phép cập nhật ngược mềm với phân phối tham chiếu đều. Khi dùng xấp xỉ hàm, độ chệch tại một trạng thái sẽ truyền tiếp vào mục tiêu của những trạng thái dẫn tới nó :cite:`Thrun.Schwartz.1993`.

<!--en:ad2acbcb-->
Mô phỏng dưới đây gán cùng giá trị thật bằng không cho bốn hành động và cộng nhiễu độc lập có phương sai đơn vị vào từng ước lượng. Bộ ước lượng đơn vừa chọn vừa đánh giá hành động trên cùng một tập giá trị có nhiễu. Bộ ước lượng kép chọn hành động bằng tập giá trị nhiễu thứ nhất và đánh giá bằng tập giá trị nhiễu thứ hai độc lập :cite:`vanHasselt.2010`:

<!--en:6cbce485-->
Giá trị cực đại của bốn ước lượng có nhiễu đơn vị mang độ chệch dương khoảng một đơn vị. Khi dùng hai ước lượng độc lập để chọn và đánh giá, nhiễu của bộ đánh giá luôn có kỳ vọng bằng không bất kể hành động nào được chọn, nên độ chệch đo được xấp xỉ bằng không. :numref:`fig_rl_max_bias` cho thấy độ chệch của bộ ước lượng đơn tăng dần theo số lượng hành động, trong khi bộ ước lượng kép độc lập luôn giữ ở mức không. Một mô hình ngôn ngữ chọn token kế tiếp trong số $10^5$ hành động sẽ phải chịu độ chệch lớn hơn rất nhiều nếu lấy cực đại trên các ước lượng có nhiễu – đây là một trong nhiều lý do khiến hậu huấn luyện mô hình ngôn ngữ dùng gradient chính sách thay vì mạng Q. Một tập dữ liệu cố định còn làm độ chệch này trầm trọng hơn nữa, bởi không có tương tác mới nào sửa sai cho một hành động bị đánh giá quá cao (:numref:`sec_offline`).

<!--en:ec722469-->
![Phép lấy cực đại trên các ước lượng có nhiễu luôn bị chệch lên trên. Trái: phân phối của giá trị lớn nhất trong bốn ước lượng độc lập của cùng giá trị thật bằng không, đặt cạnh phân phối của một ước lượng đơn lẻ; giá trị cực đại mang độ chệch đo được là $1.03$. Phải: độ chệch của bộ ước lượng đơn tăng theo số hành động, trong khi độ chệch của bộ ước lượng kép độc lập (một tập ước lượng chọn hành động và một tập độc lập chấm điểm hành động đó) không phân biệt được với mức không trên toàn dải.](../img/mdl-rl-max-bias.svg)

<!--en:539886ec-->
### Double DQN

<!--en:17ea875b-->
Bộ ước lượng kép cần hai ước lượng giá trị, mà bản thân DQN đã có sẵn hai mạng. Double DQN :cite:`Hasselt.Guez.Silver.2016` dùng mạng trực tuyến để chọn hành động và dùng mạng mục tiêu để đánh giá hành động đó:

<!--en:651ad81e-->
Nhờ vậy, một hành động tình cờ bị mạng trực tuyến đánh giá quá cao sẽ được chấm điểm bởi một mạng khác. Thay đổi này không cần thêm mạng mới mà chỉ tốn thêm một lượt lan truyền xuôi của mạng trực tuyến trên $s'$. Tất nhiên hai mạng không hoàn toàn độc lập vì bản sao chính là mạng trực tuyến cách đó tối đa 125 bước gradient, nên Double DQN chỉ loại bỏ một phần độ chệch. Nếu ước lượng dùng để đánh giá có hệ số tương quan $\rho$ với ước lượng dùng để chọn, phần độ chệch còn sót lại bằng $\rho$ nhân với độ chệch của bộ ước lượng đơn (xem bài tập :exref:`ex_dqn-max-bias-closed-form`). Phép sửa hàm `q_step` chỉ gói gọn trong ba dòng:

<!--en:06f726ac-->
### Nhân bản hành động

<!--en:280c9c0a-->
CartPole gốc có quá ít lựa chọn để phép lấy cực đại bộc lộ rõ tác hại. Độ chệch của giá trị lớn hơn trong hai ước lượng nhiễu đơn vị độc lập chỉ là $1/\sqrt{\pi} \approx 0.56$ (khoảng một nửa mức của bốn hành động), hơn nữa ước lượng hai hành động trong thí nghiệm cắt bỏ còn bị kéo theo chiều ngược lại do độ trễ giữa các kỳ đồng bộ. Để quan sát rõ độ chệch trên mạng thực tế mà không làm đổi bản chất bài toán, ta cung cấp mỗi hành động của CartPole chín lần. Lệnh `make_env(copies=9)` mở ra 18 hành động – đúng bằng kích thước tập hành động đầy đủ của Atari – trong đó hành động $a$ đẩy xe y hệt hành động $a \bmod 2$; hàm `make_qnet(seed, copies=9)` có 18 đầu ra. Các bản sao này không làm thay đổi giá trị tối ưu cũng như mức trần 100. Lúc này 18 đầu ra trở thành chín ước lượng nhiễu cho mỗi giá trị trong hai giá trị thật, và phép lấy cực đại trong mục tiêu sẽ nhặt ra đầu ra may mắn nhất trong chín bản sao – tái hiện đúng phần bên phải của :numref:`fig_rl_max_bias` trên một mạng nơ-ron thực thụ. Ô mã tiếp theo huấn luyện DQN và Double DQN với 18 hành động cùng Double DQN với hai hành động, rồi kiểm toán mọi mạng sau huấn luyện (nhánh DQN hai hành động lấy từ thí nghiệm cắt bỏ trước đó):

<!--en:ce0b73aa-->
Với mỗi nhánh, ta in theo từng hạt giống lợi tức tham lam, lợi tức chiết khấu của chính sách tham lam và giá trị ước lượng tại trạng thái xuất phát:

<!--en:6a5bbd4b-->
Đồ thị ước lượng tại trạng thái xuất phát của cặp mô hình 18 hành động so với mức trần trong suốt quá trình huấn luyện:

<!--en:b9bc5cb9-->
Khi mỗi hành động được cung cấp chín lần, ước lượng tại trạng thái xuất phát của DQN vượt lên trên mức trần ở mọi hạt giống, thường cao hơn từ 10 đến 30 điểm. Ở những hạt giống mà chính sách tham lam giữ thăng bằng trọn vẹn và thu về khoảng 99 điểm, giá trị ước lượng cũng vượt lợi tức thực tế chừng ấy điểm. Không một giá trị hợp lệ nào của bài toán có thể nằm trên mức trần, nên hiện tượng ước lượng quá cao là điều chắc chắn mà không cần đánh giá gì thêm. Trên đồ thị, ước lượng của DQN cắt qua mức trần trước bước 40 000 rồi tiếp tục leo thang, trong khi Double DQN luôn giữ ở gần hoặc dưới mức trần. Ước lượng cuối kỳ của Double DQN thấp hơn từ 10 đến 25 điểm ở hầu hết mọi hạt giống và nằm sát mức trần, dù ở hạt giống mà chính sách thất bại thì nó vẫn có thể vọt lố so với lợi tức thực. Vài lượt trong hai mươi lượt chạy DQN 18 hành động vẫn còn đang leo tiếp tại mốc 50 000 bước do độ chệch tự khuếch đại ngược qua vòng bootstrap. Với hai hành động, hai cách tính mục tiêu cho kết quả sát nhau trong vòng vài điểm, và ở ngân sách này lợi tức tham lam của hai nhánh không khác biệt vượt ngoài dao động tự nhiên giữa các hạt giống. Trên CartPole, bộ ước lượng kép giúp dự đoán giá trị chính xác hơn mà không làm thay đổi khả năng giữ thăng bằng của chính sách tham lam.

<!--en:3c10f2ec-->
Đến đây, ta đã có thể huấn luyện mạng giá trị trên các bước chuyển tiếp thu từ bất kỳ chính sách nào và phát lại nhiều lần, dùng bản sao đóng băng để giữ yên mục tiêu và dùng ước lượng thứ hai để ngăn phép lấy cực đại thổi phồng giá trị. Cả hai giải pháp đều giả định rằng ta tính được cực đại qua tập hành động: hai cú đẩy của CartPole hay 18 thao tác cần điều khiển của Atari đều liệt kê được thành danh sách hữu hạn. Nhưng mômen xoắn của một động cơ là một số thực thuộc một khoảng liên tục, nên tìm argmax trên đó tự thân đã là một bài toán tối ưu hóa riêng ở mỗi bước. Mục tiếp theo giữ lại bộ đệm phát lại cùng bản sao đóng băng, đồng thời thay phép lấy cực đại bằng một mạng thứ hai được huấn luyện để đề xuất hành động tốt nhất, khép lại cột phương pháp ngoài chính sách của :numref:`fig_rl_roadmap`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:81c838a6-->
Đặt mạng nơ-ron vào chỗ của bảng Q sẽ kết hợp đồng thời xấp xỉ hàm, bootstrap và dữ liệu ngoài chính sách; ví dụ bảy trạng thái của Baird chỉ ra rằng tổ hợp này có thể phân kỳ ngay cả khi hàm giá trị thật biểu diễn được chính xác và hoàn toàn không có nhiễu lấy mẫu. DQN giữ nguyên cả ba thành phần nhưng tháo gỡ hai mối ghép nối: bộ đệm phát lại phá vỡ tương quan giữa các bước chuyển tiếp liên tiếp và tái sử dụng mỗi bước nhiều lần, còn mạng mục tiêu đóng băng giữ cho mục tiêu hồi quy đứng yên giữa các kỳ đồng bộ. Trên CartPole, bỏ bản sao đóng băng khiến giá trị trạng thái đầu vọt qua $10^8$; khi có nó, giá trị tăng từng nấc theo mỗi kỳ đồng bộ lên mức trần 100, và chính sách tham lam giữ thăng bằng trọn 500 bước trên đa số hạt giống sau 35 000 đến 45 000 bước môi trường. Phép lấy cực đại trong mục tiêu làm chệch giá trị lên trên – càng nhiều hành động thì càng chệch mạnh – nên khi nhân bản mỗi hành động chín lần, ước lượng của DQN kết thúc cao hơn mức trần ở mọi hạt giống. Double DQN chọn hành động bằng mạng trực tuyến rồi đánh giá bằng bản sao đóng băng, loại bỏ phần lớn độ chệch đó chỉ với chi phí thêm một lượt lan truyền xuôi.

<!--en:2294243a-->
## Bài tập

<!--en:3e98d4e8-->
1. [code] **Phản ví dụ Baird dưới trọng số theo chính sách.** Phép tính phản ví dụ của Baird trong :numref:`subsec_dqn-deadly-triad` đánh trọng số đều cho cả bảy trạng thái thông qua `.mean(0)`. Ở dạng ma trận, mỗi lượt quét là $\mathbf{w} \leftarrow \mathbf{w} + \alpha A \mathbf{w}$ với $\alpha = 0.01$ và

   $$A = \Phi^\top D (\gamma P - I) \Phi,$$

   trong đó $D$ là ma trận đường chéo chứa trọng số các trạng thái và $P$ là ma trận chuyển trạng thái của chính sách đang đánh giá (mọi hàng đều dồn toàn bộ xác suất vào trạng thái 7).
    1. Hãy tính các trị riêng của $A$ khi $D = I/7$. So sánh $1 + \alpha\lambda$ (ứng với trị riêng $\lambda$ có phần thực lớn nhất) với hệ số tăng trưởng mỗi lượt quét của chuẩn cực đại của $\mathbf{w}$ ở giai đoạn cuối của lượt chạy $20{,}000$ lượt quét.
    1. Chính sách đang đánh giá đi tới trạng thái 7 rồi ở yên tại đó, nên phân phối ghé thăm dừng của nó đặt toàn bộ trọng số vào trạng thái 7. Hãy chạy lại vòng lặp với phép đánh trọng số này. Trọng số và giá trị trạng thái hội tụ về đâu, và các giá trị đó so với giá trị thật như thế nào?
    1. Hãy pha trộn hai phân phối trọng số theo $\mathbf{d} = (1 - p)\,\mathbf{1}/7 + p\,\mathbf{e}_7$, rồi dùng phương pháp chia đôi tìm giá trị $p$ nhỏ nhất để $A$ không còn trị riêng nào có phần thực dương ứng với $\gamma \in \{0.9, 0.95, 0.99\}$. Lượng trọng số ngoài chính sách mà phép lặp chịu đựng được phụ thuộc vào hệ số chiết khấu ra sao?
   :exlabel:`ex_dqn-baird-on-policy`

<!--en:c4352e39-->
1. **Kết thúc thực sự chứ không phải hết giờ.** Hàm `train_dqn` lưu `float(terminated)`, nhờ đó bước chuyển tiếp chạm giới hạn thời gian 500 bước của CartPole vẫn tiếp tục bootstrap. Xét một bản lập trình lưu `float(terminated or truncated)` thay vào đó.
    1. Thay đổi này ảnh hưởng tới những bước chuyển tiếp đã lưu nào khi chính sách tham lam vẫn còn làm đổ thanh sau vài trăm bước, và ảnh hưởng tới những bước nào một khi mọi lượt tương tác đều chạm giới hạn thời gian?
    1. Quan sát không chứa đồng hồ đếm bước, nên mạng không thể phân biệt trạng thái tại bước 499 với trạng thái cân bằng tương tự tại bước 50. Hãy mô hình hóa ước lượng của mạng trên các trạng thái cân bằng bằng một con số duy nhất $q$ – giá trị của bài toán một trạng thái trả thưởng 1 ở mọi bước và bị cắt sau $H$ bước. Với mặt nạ sai nói trên, $H - 1$ trong số $H$ bước chuyển tiếp của một lượt có mục tiêu $1 + \gamma q$ còn bước cuối cùng có mục tiêu $1$. Hãy chứng minh điểm bất động của phép cập nhật trung bình là $q = H / \big(H - \gamma (H - 1)\big)$, rồi tính giá trị tại $H = 500$ và $\gamma = 0.99$. Đồ thị giá trị trạng thái xuất phát ở :numref:`subsec_dqn-ablation` đánh dấu $1/(1 - \gamma)$ làm mức trần. Hãy so sánh $q$ với giá trị trạng thái xuất phát của một lượt dài 500 bước khi biết trước thời gian còn lại là $(1 - \gamma^{H})/(1 - \gamma)$. Trong hai con số đó, đâu mới là mức trần của bản lập trình lỗi đối với mạng không có đồng hồ? Nếu ước lượng cuối cùng đạt $94$ thì con số đó phản ánh điều gì?
   :exlabel:`ex_dqn-terminated-not-done`

<!--en:56bc4aca-->
1. [code] **Công thức nghiệm đóng của độ chệch cực đại hóa.** Giả sử các ước lượng $X_1, \ldots, X_m$ của $m$ hành động có cùng giá trị thật bằng $0$ tuân theo phân phối chuẩn đồng thời với phương sai mỗi biến là $\sigma^2$.
    1. Với $m = 2$ và hai ước lượng độc lập, hãy chứng minh rằng $\mathbb{E}[\max(X_1, X_2)] = \sigma/\sqrt{\pi}$ bằng cách sử dụng đẳng thức $\max(x, y) = (x + y)/2 + |x - y|/2$.
    1. Các đầu ra của cùng một mạng dùng chung các tầng ẩn nên sai số của chúng có tương quan với nhau. Với $m = 2$ và hệ số tương quan $c$ giữa $X_1$ và $X_2$, hãy chứng minh độ chệch trở thành $\sigma \sqrt{(1 - c)/\pi}$.
    1. Trong Double DQN, mạng mục tiêu đánh giá hành động do mạng trực tuyến chọn, và sai số của hai mạng có tương quan với nhau. Hãy mô hình hóa ước lượng đánh giá của hành động $a$ bằng $Y_a = \rho X_a + \sqrt{1 - \rho^2}\, Z_a$, trong đó $Z_1, \ldots, Z_m$ có kỳ vọng bằng không, phương sai mỗi biến là $\sigma^2$ và độc lập với $X_1, \ldots, X_m$, sao cho $Y_a$ có phương sai $\sigma^2$ và hệ số tương quan $\rho$ với $X_a$. Hãy chứng minh độ chệch của $Y_{\mathrm{argmax}_a X_a}$ bằng $\rho\, \mathbb{E}[\max_a X_a]$.
    1. Hãy kiểm chứng phần (a) và (c) bằng cách sửa mô phỏng ở :numref:`subsec_dqn-max-bias`: dùng hai hành động và sinh ước lượng thứ hai theo công thức `rho * est + np.sqrt(1 - rho**2) * noise` với `noise` lấy mới từ phân phối chuẩn tắc ứng với $\rho \in \{0, 0.5, 0.9\}$.
   :exlabel:`ex_dqn-max-bias-closed-form`

<!--en:666f19a7-->
1. [code] **Tần suất tái sử dụng và sức chứa bộ đệm phát lại.** ● Một khi bộ đệm đã tích đủ `warmup` bước chuyển tiếp, cứ mỗi `train_freq` $= 2$ bước môi trường thì `train_dqn` thực hiện một bước gradient trên `batch_size` $= 128$ bước chuyển tiếp lấy mẫu đều. Với sức chứa mặc định, không có bước chuyển tiếp nào bị loại bỏ.
    1. Hãy chứng minh rằng một bước chuyển tiếp lưu vào ở bước $t_0 \geq 1000$ được lấy mẫu kỳ vọng khoảng $64 \ln(50{,}000/t_0)$ lần trong suốt lượt chạy, và tính giá trị này cho $t_0 \in \{1000, 25{,}000, 49{,}000\}$. Dữ liệu từ giai đoạn nào của quá trình huấn luyện chiếm tỷ trọng áp đảo trong các lần cập nhật?
    1. Với sức chứa 500 bước chuyển tiếp, một bước chuyển tiếp được lấy mẫu kỳ vọng bao nhiêu lần trong suốt thời gian nó tồn tại trong bộ đệm đã đầy? Hãy so sánh con số này với phần (a).
    1. Hãy đặt `buffer_size` bằng $500$ và $5000$, đồng thời hạ `warmup` xuống 500 cho cấu hình sức chứa nhỏ hơn (vì `train_dqn` chờ bộ đệm tích đủ `warmup` bước chuyển tiếp mới học). Huấn luyện một hạt giống cho mỗi mức sức chứa và so sánh đường cong lợi tức cùng quỹ đạo giá trị trạng thái đầu với lượt chạy mặc định. Thiệt hại xuất hiện ở giai đoạn nào của quá trình huấn luyện?
    1. Một bộ đệm nhỏ vừa làm các bước chuyển tiếp trong minibatch bị tương quan vừa vứt bỏ các trạng thái cũ. Để tách riêng hai hiệu ứng này, hãy giữ nguyên sức chứa mặc định nhưng sửa `ReplayBuffer.sample` để trả về `batch_size` bước chuyển tiếp liên tiếp nhau tính từ một chỉ số bắt đầu lấy mẫu đều. Hãy so sánh lượt chạy này với lượt chạy ở sức chứa 500. Hiệu ứng nào trong hai hiệu ứng trên là thủ phạm chính gây ra thiệt hại ở phần (c)?
   :exlabel:`ex_dqn-shrink-buffer`

<!--en:4d7d3a57-->
1. [code] **Chu kỳ đồng bộ.** ● Hàm `train_dqn` sao chép trọng số trực tuyến sang mạng mục tiêu sau mỗi `sync_every` $= 250$ bước môi trường, tức mỗi 125 bước gradient.
    1. :numref:`subsec_dqn-ablation` chặn mọi giá trị sau $n$ lần đồng bộ bởi $(1 - \gamma^n)/(1 - \gamma)$. Hãy tính cận trên này ở cuối ngân sách cho `sync_every` $\in \{10, 50, 250, 1000, 5000\}$, chỉ đếm các lần đồng bộ diễn ra sau bước gradient đầu tiên.
    1. Hãy chạy lại nhánh DQN với năm giá trị này (mỗi giá trị hai hạt giống), ghi lại kết quả đánh giá tham lam khi hết ngân sách cùng quỹ đạo giá trị trạng thái đầu. Đầu nào của dải quét hành xử giống lượt chạy không có mạng mục tiêu? Ở đầu nào thì cận trên của phần (a) kìm hãm mức giá trị mà lượt chạy có thể vươn tới?
    1. Cận trên nói trên giả định mọi giá trị đều xuất phát từ số không và mạng trực tuyến khớp chính xác tuyệt đối mục tiêu giữa các lần đồng bộ. Với `sync_every` $= 250$, hãy ghi lại $\max_a Q_w(s_0, a)$ ngay trước từng lần trong 40 lần đồng bộ đầu tiên của một hạt giống và vẽ đồ thị đối chiếu với đường cận trên. Lượt chạy vượt qua cận trên lần đầu ở đâu, và sự vượt cận đó vi phạm giả định nào trong hai giả định?
   :exlabel:`ex_dqn-sync-period`

<!--en:4d8f3f9a-->
1. **Mục tiêu n bước từ bộ đệm phát lại.** ● Nhiều thuật toán kế nhiệm DQN thay mục tiêu một bước :eqref:`eq_dqn_target` bằng mục tiêu $n$ bước – tức lợi tức $n$ bước của :numref:`sec_actorcritic` có gắn phép lấy cực đại ở cuối:

   $$y^{(n)}_t = \sum_{i=0}^{n-1} \gamma^i r_{t+i} + \gamma^n \max_{a'} Q_{w^-}(s_{t+n}, a'),$$

   viết ở đây cho lượt tương tác vẫn tiếp diễn qua khỏi bước $t + n$.
    1. Phương thức `ReplayBuffer.sample` hiện trả về các bước chuyển tiếp rời rạc. Bộ đệm cần lưu thêm thông tin gì và `sample` phải chọn chỉ số ra sao để lập được $y^{(n)}_t$?
    1. Hãy viết biểu thức $y^{(n)}_t$ cho một lượt tương tác kết thúc tự nhiên tại bước $t + j$ với $j < n$. Biểu thức đó thay đổi thế nào nếu lượt tương tác bị cắt cụt do giới hạn thời gian tại bước $t + j$?
    1. Các hành động $a_{t+1}, \ldots, a_{t+n-1}$ trước đó được chọn bởi chính sách hành vi $\epsilon$-tham lam của một mạng cũ. Với $n = 2$ và $Q_{w^-} = Q^*$, hãy viết $\mathbb{E}[y^{(2)}_t \mid s_t, a_t]$ và chứng minh nó chỉ bằng mục tiêu một bước của $Q^*$ khi $a_{t+1}$ là hành động tham lam theo $Q^*$ với xác suất bằng một. Vậy mục tiêu $n$ bước thực chất ước lượng giá trị của chính sách nào?
    1. Vì sao lợi tức $n$ bước trong :numref:`sec_actorcritic` không gặp vấn đề nêu ở phần (c)?
   :exlabel:`ex_dqn-nstep-replay`

<!--en:b24c3ccb-->
1. [code] **Phản ví dụ Baird có mạng mục tiêu.** ●● DQN tính giá trị bootstrap từ bản sao đóng băng của trọng số. Trong phép tính phản ví dụ Baird ở :numref:`subsec_dqn-deadly-triad`, hãy tính `delta` từ bản sao `w_target` theo công thức `gamma * (Phi @ w_target)[6] - Phi @ w`, và gán `w_target = w.copy()` sau mỗi $k$ lượt quét.
    1. Hãy chạy $100{,}000$ lượt quét cho $k \in \{1, 10, 30, 100, 300, 1000\}$ và vẽ cả chuẩn cực đại của $\mathbf{w}$ lẫn sai số giá trị lớn nhất $\max_i |(\Phi \mathbf{w})_i|$. Với những giá trị $k$ nào thì phép lặp hội tụ, và tốc độ hội tụ phụ thuộc vào $k$ ra sao? Vì sao chuẩn cực đại của $\mathbf{w}$ không tiến về không ngay cả khi các giá trị trạng thái tiến về không?
    1. Hãy chứng minh bảy hàng của `Phi` độc lập tuyến tính để suy ra mọi vector giá trị mục tiêu đều biểu diễn được chính xác bởi một $\mathbf{w}$ nào đó. Từ đó suy ra nếu bài toán hồi quy giữa hai kỳ đồng bộ được giải chính xác tuyệt đối thì mỗi lần đồng bộ sẽ ánh xạ vector giá trị $\mathbf{v}$ sang $\gamma P \mathbf{v}$ dưới mọi phân phối trọng số trạng thái dương. Hãy dùng kết quả này để giải thích hai đầu của dải quét ở phần (a).
    1. Trong phản ví dụ của Tsitsiklis và Van Roy, hai trạng thái chưa kết thúc có giá trị lần lượt là $w$ và $2w$ theo một trọng số duy nhất $w$, còn mọi phần thưởng đều bằng không. Trạng thái thứ nhất chuyển sang trạng thái thứ hai; trạng thái thứ hai giữ nguyên tại chỗ với xác suất $1 - \xi$ và kết thúc lượt trong trường hợp ngược lại. Đánh trọng số hai trạng thái bằng nhau. Hãy chứng minh phép hồi quy bình phương tối thiểu chính xác hướng tới mục tiêu của trọng số đóng băng $w_k$ cho ra $w_{k+1} = \gamma (6 - 4\xi)\, w_k / 5$, đồng thời phép lặp bán gradient không dùng mạng mục tiêu cũng phân kỳ dưới đúng cùng điều kiện trên $\gamma$ và $\xi$.
    1. Cả hai ví dụ đều chứa đủ ba thành phần của bộ ba tử thần. Tính chất nào của lớp hàm xấp xỉ đã phân tách ví dụ mà mạng mục tiêu khắc phục được khỏi ví dụ mà mạng mục tiêu bó tay?

    *Phỏng theo Richard S. Sutton và Andrew G. Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf), Ví dụ 11.1.*
   :exlabel:`ex_dqn-baird-target-network`

<!--en:a9593da7-->
1. [extended] **Dùng LayerNorm thay cho mạng mục tiêu.** ●● :citet:`Gallici.Fellows.Ellis.ea.2025` chứng minh rằng một mạng Q đủ rộng có gắn LayerNorm và được huấn luyện kèm phạt $\ell_2$ trên trọng số tầng cuối sẽ thỏa mãn điều kiện ổn định cho học sai phân thời gian mà không cần mạng mục tiêu, ngay cả trên dữ liệu ngoài chính sách. Trong thí nghiệm của họ, chỉ riêng LayerNorm đã đủ ổn định trên mọi môi trường ngoại trừ phản ví dụ của Baird.
    1. Hãy chèn một tầng LayerNorm ngay sau mỗi tầng tuyến tính ẩn của `make_qnet` (trước hàm kích hoạt ReLU) rồi chạy lại nhánh không có mạng mục tiêu trên ba hạt giống. So sánh quỹ đạo giá trị trạng thái đầu và điểm đánh giá tham lam với cả hai nhánh ở :numref:`subsec_dqn-ablation`.
    1. Hãy thêm đúng các tầng LayerNorm đó vào nhánh DQN (vẫn giữ mạng mục tiêu). LayerNorm làm thay đổi điều gì ở nhánh này?
    1. Nếu ở phần (a) vẫn còn hạt giống bị phân kỳ, hãy cộng thêm số hạng phạt $\ell_2$ lên trọng số của tầng tuyến tính cuối cùng và tìm hệ số phạt nhỏ nhất ngăn được phân kỳ. Hệ số phạt lớn sẽ gây tác động gì lên các giá trị học được?
    1. Định lý gốc xét các mạng đủ rộng đi kèm phép cập nhật có điều chuẩn. Thí nghiệm của bạn thỏa mãn những giả thiết nào trong số đó? Kết quả nào ở các phần (a)–(c) sẽ mâu thuẫn với khẳng định của bài báo, và kết quả nào chỉ đơn thuần nằm ngoài phạm vi áp dụng của định lý?
   :exlabel:`ex_dqn-layernorm`

<!--en:42be191d-->
[Thảo luận](https://d2l.discourse.group/t/36804)

<!--en:486893f4-->
Mạng Q sâu, bộ đệm phát lại và Double DQN<br>**bộ ba tử thần · phản ví dụ của Baird · phát lại kinh nghiệm · mạng mục tiêu · độ chệch cực đại hóa · Double DQN**

<!--en:09051ca5-->
::: {.slide title="Vì sao Q-learning nơ-ron ngây thơ bùng nổ vượt quá 10^8"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:cd1bcb68-->
- **Vòng phản hồi mất kiểm soát:** Trên CartPole ($V^\infty = 100$ tại $\gamma = 0.99$), hồi quy trực tiếp $Q_w(s, a)$ vào $1 + \gamma \max_{a'} Q_w(s', a')$ kéo $Q_w(s', \cdot)$ tăng theo qua bộ trọng số dùng chung, đẩy dự đoán vượt quá **$10^8$** trong khi lợi tức tham lam sụp xuống $\sim 9$.

<!--en:6458e095-->
- **Bước đột phá DQN (Mnih và cộng sự, 2015):** Phát lại kinh nghiệm và mạng mục tiêu đóng băng $Q_{w^-}$ giúp ổn định việc học giá trị ngoài chính sách.

<!--en:1748ced5-->
::: {.slide title="Vì sao cập nhật ngược bán gradient xung đột với bình phương tối thiểu"}

<!--en:470751d7-->
[Các nguồn gây mất ổn định]{.kicker}

<!--en:6e52c0f2-->
- **Mục tiêu di động:** Các bước bán gradient giữ cố định $y$ trong lúc cập nhật $w$, nên không phải là hạ gradient trên bất kỳ hàm mất mát cố định nào.

<!--en:fa09cfc0-->
- **Lệch chuẩn đo:** Phép cập nhật ngược Bellman là ánh xạ co theo chuẩn cực đại $\|\cdot\|_\infty$, trong khi hồi quy mạng nơ-ron chiếu theo chuẩn $L_2(d)$ có trọng số tần suất ghé thăm nên có thể làm phình $\|\cdot\|_\infty$.

<!--en:d4f25bd9-->
::: {.slide title="Bộ ba tử thần và phản ví dụ của Baird"}

<!--en:db0f0718-->
[Lý thuyết nền tảng]{.kicker}

<!--en:bc6dbafd-->
- **Bộ ba tử thần (Sutton và Barto, 2018):** Mất ổn định nảy sinh khi **xấp xỉ hàm**, **bootstrap** và **dữ liệu ngoài chính sách** cùng xuất hiện đồng thời.

<!--en:3bd7a315-->
- **Phản ví dụ 7 trạng thái của Baird (1995):** Hàm giá trị tuyến tính $v = \Phi \mathbf{w}$ (8 trọng số, 7 trạng thái), phần thưởng bằng không ở mọi nơi ($V^* = \mathbf{0}$, biểu diễn chính xác bởi $\mathbf{w} = \mathbf{0}$), dùng cập nhật kỳ vọng chính xác (không có nhiễu).

<!--en:824ae128-->
- Dưới trọng số trạng thái phân bố đều ngoài chính sách trong khi đánh giá chính sách luôn nhảy sang trạng thái 7, $\|\mathbf{w}\|_\infty$ phân kỳ theo hàm mũ từ $10 \to 335$.

<!--en:800afc5b-->
::: {.slide title="Vị trí của các thuật toán bên trong bộ ba tử thần"}

<!--en:e9c6b82f-->
[Phân loại thuật toán]{.kicker}

<!--en:1092ca7e-->
- **Tổ hợp hai thành phần bất kỳ đều có thể hội tụ:**
  - *Bootstrap + ngoài chính sách (không dùng mạng):* **Q-learning dạng bảng** hội tụ nhờ tính co theo chuẩn $\|\cdot\|_\infty$.
  - *Xấp xỉ hàm + bootstrap (theo chính sách):* **TD($0$) tuyến tính / actor-critic** hội tụ dưới phân phối dừng của chính sách đang đánh giá (Tsitsiklis và Van Roy, 1997).
  - *Xấp xỉ hàm + ngoài chính sách (không bootstrap):* **Sao chép hành vi** là học có giám sát tiêu chuẩn với mục tiêu cố định.

<!--en:1334c912-->
- **Vùng giao trung tâm:** DQN và RL ngoại tuyến kết hợp cả ba thành phần, đòi hỏi các cơ chế ổn định về mặt kiến trúc.

<!--en:9bd23766-->
::: {.slide title="Hai cơ chế kiến trúc: bộ đệm phát lại và mạng mục tiêu"}

<!--en:d9229db3-->
[Kiến trúc DQN]{.kicker}

<!--en:dcc216fe-->
- **Cơ chế 1 – Bộ đệm phát lại kinh nghiệm:** Lưu các bước chuyển tiếp $(s, a, r, s', \textrm{term})$ trong bộ đệm vòng và lấy mẫu đều các minibatch, giúp phá vỡ tương quan thời gian và tái sử dụng mỗi bước chuyển tiếp hàng chục lần.

<!--en:0198cf3d-->
- **Cơ chế 2 – Mạng mục tiêu đóng băng ($Q_{w^-}$):** Tính giá trị bootstrap $\max_{a'} Q_{w^-}(s', a')$ từ bản sao trọng số đóng băng chỉ đồng bộ mỗi $C = 250$ bước môi trường, giữ mục tiêu đứng yên suốt $125$ bước gradient.

<!--en:6f93c5df-->
::: {.slide title="Phát lại kinh nghiệm: bộ đệm vòng cấp phát trước" layout="tight"}

<!--en:db513a2b-->
[Cơ chế phát lại]{.kicker}

<!--en:cfc13c85-->
- **Bộ đệm vòng ($200{,}000$ ô):** Ghi đè các bước chuyển tiếp cũ nhất tại `ptr = (ptr + 1) % cap` và lấy mẫu đều các minibatch gồm $128$ mảnh 1 bước không tương quan.

<!--en:f30d83c6-->
::: {.slide title="Phát lại kinh nghiệm: bộ đệm vòng cấp phát trước (mã nguồn)" layout="tight"}

<!--en:db513a2b-2-->
[Cơ chế phát lại]{.kicker}

<!--en:fe7c93aa-->
::: {.slide title="Hồi quy mạng mục tiêu với hàm mất mát Huber có gọt gradient"}

<!--en:90a8fefb-->
[Lập trình phép cập nhật]{.kicker}

<!--en:79e8791c-->
Giữa các lần đồng bộ (mỗi $C = 250$ bước), $Q_w$ giải bài toán hồi quy Huber tĩnh với chuẩn gradient được gọt ở `10.0`:

<!--en:8320039f-->
::: {.slide title="Vòng lặp huấn luyện DQN trên CartPole" layout="tight"}

<!--en:b0a65151-->
[Vòng lặp huấn luyện]{.kicker}

<!--en:d77fcefa-->
Sau $1{,}000$ bước khởi động, `train_dqn` hành động theo $\epsilon$-tham lam ($\epsilon: 1.0 \to 0.05$ trong $10\text{k}$ bước), cập nhật mỗi `train_freq = 2` bước và đồng bộ $w^- \leftarrow w$ mỗi `sync_every = 250` bước (hoặc sau mỗi bước khi `use_target=False`):

<!--en:4620fd49-->
::: {.slide title="Vòng lặp huấn luyện DQN trên CartPole (tiếp)" layout="tight"}

<!--en:b0a65151-2-->
[Vòng lặp huấn luyện]{.kicker}

<!--en:7df0f4b2-->
Mỗi bước môi trường thực hiện hành động, lưu bước chuyển tiếp, rồi huấn luyện và đồng bộ theo lịch tương ứng:

<!--en:7f1aa261-->
Luôn lưu `float(terminated)` chứ không bao giờ lưu `terminated or truncated`, để các lượt tương tác chạm giới hạn 500 bước của CartPole vẫn tiếp tục bootstrap giá trị nối tiếp của chúng.

<!--en:405891d6-->
::: {.slide title="Nghiên cứu cắt bỏ: lợi tức hành vi khi có và không có đồng bộ mục tiêu"}

<!--en:2f6749f2-->
[Cắt bỏ mạng mục tiêu]{.kicker}

<!--en:ea26f3b3-->
- Với mạng mục tiêu đóng băng làm mới mỗi $250$ bước (**DQN**), mọi hạt giống đều tăng từ lợi tức chính sách ngẫu nhiên ($\sim 20$) lên hàng trăm bước (trong đó khám phá $\epsilon = 0.05$ vẫn chọn ngẫu nhiên $1$ trong $20$ hành động).

<!--en:4461ad27-->
- **Khi không có mạng mục tiêu** (`use_target=False`, đồng bộ sau mỗi bước), chính sách sụp đổ xuống $\sim 9$ bước ở mọi hạt giống và không bao giờ phục hồi.

<!--en:fd8ab646-->
::: {.slide title="Chặn sự lan truyền giá trị qua các kỳ đồng bộ mục tiêu"}

<!--en:81350fdb-->
[Vì sao mạng mục tiêu hiệu quả]{.kicker}

<!--en:2a98ddb3-->
- Không có mạng mục tiêu, trọng số dùng chung nâng $Q_w(s', \cdot)$ lên cùng lúc với $Q_w(s, a)$, đẩy $\max_a Q_w(s_0, a) > 10^8$.

<!--en:094c384d-->
- **Cận đồng bộ hóa:** Nếu các giá trị khởi đầu bằng $0$ và khớp chính xác mục tiêu giữa các lần đồng bộ, thì sau $n$ lần đồng bộ với $r=1$ không giá trị nào vượt quá:
  $$Q \le \sum_{k=0}^{n-1} \gamma^k = \frac{1 - \gamma^n}{1 - \gamma}$$

<!--en:237ccba5-->
- Trong $50{,}000$ bước ($n \approx 196$ lần đồng bộ sau khởi động), cận trên là $\approx 86$; khả năng khái quát hóa của mạng nơ-ron nâng $\max_a Q_w(s_0, a)$ nhỉnh hơn đường cận này một chút, hướng về mức trần thực $100$.

<!--en:a719fa6e-->
::: {.slide title="Đánh giá tham lam định kỳ tại các mốc ngân sách bước cố định"}

<!--en:024ded35-->
[Đánh giá chính sách]{.kicker}

<!--en:0aeed4eb-->
Đường cong lợi tức huấn luyện trộn lẫn các hành động khám phá $\epsilon$-tham lam với sự cải thiện thực sự của chính sách. Đánh giá **chính sách tham lam** tất định ($\operatorname{argmax}_a Q_w(s, a)$) trong 10 lượt tại các cột mốc cố định mỗi $5{,}000$ bước cho ta dấu vết tiến bộ không chệch:

<!--en:9f7466b0-->
- **Tiến triển của DQN:** Lợi tức tham lam dao động quanh $50$–$250$ trong $30{,}000$ bước đầu, rồi chạm trần $500$ bước ở đa số hạt giống trong khoảng $35{,}000$ đến $45{,}000$ bước (dù một vài hạt giống có lúc tụt xuống tạm thời).

<!--en:f042b146-->
- **Không có mạng mục tiêu:** Không bao giờ vượt quá $\sim 10$ bước tại bất kỳ mốc kiểm tra nào suốt lượt chạy $50{,}000$ bước.

<!--en:7122e43b-->
::: {.slide title="Kiểm toán ước lượng giá trị so với lợi tức thực tế"}

<!--en:b9106305-->
[Hiệu chuẩn giá trị]{.kicker}

<!--en:d38551fc-->
Lợi tức tham lam cao chỉ cho thấy *thứ hạng argmax* tốt, chứ chưa chứng tỏ *dự đoán giá trị* chính xác. Theo van Hasselt, Guez và Silver (2016), hàm `audit` đối chiếu $\max_a Q_w(s_0, a)$ với lợi tức chiết khấu 500 bước thực tế của chính sách (mức trần $(1 - 0.99^{500})/0.01 \approx 99.3$):

<!--en:1578fc72-->
- Trên các hạt giống giải thành công, $Q_w(s_0, a)$ nằm trong phạm vi $\sim 8$ điểm quanh $99.3$; trên các hạt giống thất bại (làm đổ thanh sớm), mạng thường **ước lượng quá cao** lợi tức chiết khấu thực của chính nó hơn $20+$ điểm.

<!--en:97b51fe1-->
::: {.slide title="Độ chệch cực đại hóa: vì sao phép lấy max luôn ước lượng quá cao"}

<!--en:bc589876-->
[Độ chệch ước lượng quá cao]{.kicker}

<!--en:4c82cfe3-->
- Theo bất đẳng thức Jensen, giá trị cực đại của các ước lượng có nhiễu luôn bị chệch lên trên: $\mathbb{E}[\max_a \hat{Q}(s', a)] \ge \max_a \mathbb{E}[\hat{Q}(s', a)]$ (Thrun và Schwartz, 1993).

<!--en:17577cfb-->
- Với $m = 4$ hành động có giá trị thật bằng $0$ và nhiễu độc lập $\mathcal{N}(0, 1)$, bộ ước lượng đơn $\max_a \hat{Q}(a)$ có trung bình **$+1.03$**.

<!--en:f5941ee7-->
- **Bộ ước lượng kép (van Hasselt, 2010):** Chọn $a^\star = \operatorname{argmax}_a \hat{Q}^{(1)}(a)$ bằng ước lượng thứ nhất rồi đánh giá $\hat{Q}^{(2)}(a^\star)$ bằng ước lượng độc lập thứ hai cho kỳ vọng đúng bằng **$0.000$** với mọi số lượng hành động $m$.

<!--en:e70eeab7-->
::: {.slide title="Double DQN: tách việc chọn hành động khỏi việc đánh giá"}

<!--en:85d73890-->
[Double DQN]{.kicker}

<!--en:391ab3f7-->
- **Tách chọn và đánh giá (van Hasselt và cộng sự, 2016):** Tận dụng mạng trực tuyến $Q_w$ để *chọn* $a^\star$ và mạng mục tiêu $Q_{w^-}$ để *đánh giá* hành động đó.

<!--en:6c00916a-->
::: {.slide title="Bộc lộ hiện tượng ước lượng quá cao bằng 18 hành động nhân bản"}

<!--en:e6766613-->
[Kiểm toán 18 hành động]{.kicker}

<!--en:afd57b88-->
Nhân bản mỗi cú đẩy trong 2 hành động của CartPole lên $9$ lần (`copies=9`, tạo ra 18 hành động – bằng kích thước tập hành động Atari) giữ nguyên $Q^*$ và mức trần $V^\infty = 100$, nhưng buộc $\max_{a'}$ chọn đầu ra may mắn nhất trong $9$ đầu ra hành động có nhiễu:

<!--en:bfea2a5c-->
- Với 18 hành động, **DQN tiêu chuẩn kết thúc cao hơn mức trần bất khả thi $100$ từ $10$ đến $30$ điểm trên mọi hạt giống**, trong khi **Double DQN** kéo ước lượng giảm xuống $10$–$25$ điểm để bám sát mức $100$.

<!--en:c83ebc57-->
::: {.slide title="Double DQN giữ ước lượng 18 hành động nằm sát mức trần"}

<!--en:cdbe23e5-->
[So sánh quỹ đạo giá trị]{.kicker}

<!--en:816c0ca8-->
- Theo dõi $\max_a Q_w(s_0, a)$ suốt quá trình huấn luyện trên bài toán CartPole 18 hành động cho thấy DQN tiêu chuẩn vượt mức trần lý thuyết $100$ trước bước $40{,}000$ và tiếp tục leo cao khi độ chệch cực đại hóa phản hồi ngược qua bootstrap.

<!--en:5de72181-->
- Mục tiêu tách đôi của Double DQN giữ quỹ đạo giá trị bị chặn quanh mức trần tiếp diễn thực sự là $100$.

<!--en:a712b046-->
::: {.slide title="Kiểm tra khái niệm: bộ ba tử thần, chu kỳ đồng bộ và không gian token"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:1775cdbb-->
Hãy giải ba câu hỏi thiết kế sau:

<!--en:3e0b5ed6-->
1. **Nhận diện bộ ba tử thần:** Thành phần nào của bộ ba tử thần vắng mặt trong (a) Q-learning dạng bảng, (b) REINFORCE theo chính sách dùng mạng nơ-ron và (c) sao chép hành vi?

<!--en:c976ac55-->
2. **Giãn chu kỳ đồng bộ:** Nếu tăng `sync_every` từ $C = 250$ lên $C = 1{,}000$ trong ngân sách $50{,}000$ bước ($1{,}000$ bước khởi động), cận trên lý thuyết $(1 - \gamma^n)/(1 - \gamma)$ của $Q(s_0, a)$ sau $n = 49$ lần đồng bộ tại $\gamma = 0.99$ là bao nhiêu?

<!--en:37199cdf-->
3. **Q-learning cho LLM:** Vì sao ta không huấn luyện DQN tiêu chuẩn trực tiếp trên từ vựng $m = 10^5$ token của mô hình ngôn ngữ?

<!--en:557b98b6-->
**Đáp án:**

<!--en:58007ad6-->
1. (a) Không có **xấp xỉ hàm**; (b) Không có **bootstrap** và không có **dữ liệu ngoài chính sách**; (c) Không có **bootstrap**.

<!--en:9347ea17-->
2. Với $n = 49$ lần đồng bộ, $(1 - 0.99^{49}) / 0.01 \approx \mathbf{38.9}$ – đồng bộ mạng mục tiêu quá chậm giúp ổn định hồi quy nhưng làm nghẽn sự lan truyền giá trị.

<!--en:9dc336cb-->
3. Kỳ vọng cực đại của $m = 10^5$ biến nhiễu phương sai đơn vị là $\approx \mathbf{4.4\sigma}$ (bị chặn bởi $\sqrt{2 \ln 10^5} \approx 4.8\sigma$, hơn nữa $Q_{w^-}$ vẫn tương quan mạnh với $Q_w$), gây ra độ chệch cực đại hóa khổng lồ trên $10^5$ đầu ra.

<!--en:c5f03741-->
::: {.slide title="Tóm tắt: ổn định việc học giá trị sâu ngoài chính sách"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:e6a8810d-->
| Thành phần / biến thể | Cơ chế | Kiểu lỗi được ngăn chặn | Chi phí / đánh đổi |

<!--en:2c1036ed-->
| **Phát lại kinh nghiệm** | Lấy mẫu minibatch đều từ bộ đệm vòng | Tương quan thời gian và quên thảm khốc | Đòi hỏi mục tiêu ngoài chính sách; dùng mảnh 1 bước |

<!--en:226bca0c-->
| **Mạng mục tiêu ($Q_{w^-}$)** | Bản sao đóng băng đồng bộ mỗi $C = 250$ bước | Vòng phản hồi mất kiểm soát ($Q(s_0) > 10^8$) | Chỉ lan truyền phần thưởng thêm $1$ bước tầm nhìn mỗi kỳ đồng bộ |

<!--en:3d051f78-->
| **Mặt nạ kết thúc lượt** | Chỉ tắt bootstrap theo `terminated`, không tắt theo `truncated` | Dạy sai rằng sống sót tới bước 500 có giá trị bằng $0$ | Học giá trị tiếp diễn $V^\infty = 1/(1-\gamma) = 100$ |

<!--en:ebfe42b6-->
| **Double DQN** | $Q_{w^-}(s', \operatorname{argmax}_{a'} Q_w(s', a'))$ | Độ chệch dương do cực đại hóa trên nhiều hành động | Tốn thêm $1$ lượt lan truyền xuôi mạng trực tuyến mỗi lần cập nhật |
