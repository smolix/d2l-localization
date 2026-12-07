<!--en:fc3d36c5-->
# Tối ưu hóa chính sách có điều chuẩn KL

<!--en:d0beca46-->
Mọi phương pháp trong :numref:`chap_reinforcement_learning` và trong chương này từ đầu đến giờ đều giả định rằng ai đó đã viết sẵn hàm phần thưởng. Với bài toán hồ đóng băng hay xe đẩy giữ thanh gỗ thì điều đó rất dễ: đi tới đích hoặc giữ thanh gỗ thẳng đứng. Nhưng với phần lớn các tác vụ mà con người thực sự quan tâm thì không như vậy. Không ai có thể viết ra một công thức chấm điểm một câu trả lời hữu ích, một pha chuyển làn an toàn hay một lời giải toán mạch lạc. Tuy nhiên con người có thể nhìn vào hai phương án thử và cho biết họ thích phương án nào hơn, rồi từ những phép so sánh như thế ta có thể khớp một mô hình phần thưởng. Đó chính là cách những mô hình hội thoại phổ biến đầu tiên được dạy để trở nên hữu ích: khớp một mô hình phần thưởng với các so sánh của con người rồi huấn luyện một chính sách theo mô hình phần thưởng đó :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training`.

<!--en:319e913c-->
Một hàm phần thưởng được khớp từ dữ liệu đặt ra câu hỏi chưa từng xuất hiện với phần thưởng viết tay. Mô hình chỉ chính xác ở vùng mà dữ liệu so sánh cung cấp thông tin và chỉ phỏng đoán ở những nơi khác, trong khi bộ tối ưu hóa lại lục tìm khắp mọi nơi. Nếu bộ tối ưu hóa tìm thấy một vùng chưa từng có trong dữ liệu so sánh mà tại đó phần thưởng khớp được tình cờ mang giá trị cao, nó sẽ đi thẳng tới đó và chất lượng thực sẽ sụt giảm. Giải pháp mà thực tiễn đúc kết được là tính phí khi chính sách rời xa chính sách từng sinh ra dữ liệu so sánh thông qua một lượng phạt lên phân kỳ KL so với chính sách tham chiếu đó. Miền tin cậy của :numref:`sec_ppo` giới hạn khoảng cách mỗi bước cập nhật dịch chuyển khỏi chính sách ngay trước đó. Ngược lại, lượng phạt ở đây nằm ngay trong hàm mục tiêu nên nó làm thay đổi chính nghiệm tối ưu chứ không chỉ con đường đi tới nghiệm, và nghiệm đó có dạng đóng tường minh: phân phối tham chiếu được đánh trọng số lại bởi hàm mũ của phần thưởng.

<!--en:1cf39c2d-->
Trước hết ta xây dựng một thế giới lưới có phần thưởng thực đã biết, khớp hàm phần thưởng từ các phép so sánh và quan sát bộ tối ưu hóa khai thác các khoảng trống của nó. Sau đó ta giải bài toán có phạt cho một quyết định đơn lẻ, mở rộng nghiệm sang bài toán nhiều bước và lần theo quỹ đạo chất lượng thực tăng lên rồi giảm xuống khi chính sách rời xa chính sách tham chiếu.

<!--en:148cb1bb-->
## Học hàm phần thưởng từ các phép so sánh

<!--en:ab86a2ac-->
Để thấy điều gì có thể sai lệch, ta cần một tác vụ có phần thưởng thực đã biết sẵn để có thể giấu nó khỏi thuật toán học mà vẫn chấm điểm được kết quả cuối cùng. Một thế giới lưới nhỏ đáp ứng tốt yêu cầu này.

<!--en:9bc01399-->
### Thế giới lưới và chính sách tham chiếu

<!--en:e6484a88-->
Môi trường là một lưới kích thước $4 \times 4$ với các bước di chuyển tất định được minh họa trong :numref:`fig_rl_reward_gridworld`. Một lượt tương tác bắt đầu ở ô trên cùng bên trái và kết thúc khi đi vào ô đích ở góc dưới cùng bên phải với phần thưởng $+1$. Mọi bước di chuyển khác đều tốn chi phí $0.04$, còn bước vào một trong hai ô nguy hiểm nằm cạnh nhau ở hàng thứ hai – gọi là *làn nguy hiểm* – tốn chi phí $1.5$. Phần thưởng thực $r^*(s, a)$ là khoản chi trả của ô mà hành động $a$ bước vào từ trạng thái $s$. Các ô được đánh số lần lượt theo từng hàng nên ô xuất phát là trạng thái $0$, hai ô nguy hiểm là trạng thái $5$ và $6$, còn ô đích là trạng thái $15$. Các hành động từ $0$ đến $3$ di chuyển sang trái, xuống dưới, sang phải và lên trên; đâm vào tường khiến tác nhân đứng yên tại chỗ.

<!--en:4b24691b-->
![Thế giới lưới của mục này. (a) Các lượt tương tác bắt đầu tại trạng thái 0 (S) và kết thúc tại đích là trạng thái 15 (G, $+1$); bước vào ô nguy hiểm 5 hoặc 6 tốn chi phí $1.5$ và mọi bước khác tốn $0.04$. Mỗi ô ghi số quỹ đạo có ghé thăm ô đó trong tổng số 1000 quỹ đạo tham chiếu. (b) Miền giá trị của từng cặp trạng thái – hành động: mỗi ô được chia thành bốn tam giác ứng với các bước sang trái, xuống dưới, sang phải và lên trên, tô đậm theo số quỹ đạo chứa cặp đó (thang logarit); dấu chéo đánh dấu cặp không bao giờ xuất hiện và tám bước đi vào làn nguy hiểm được viền đậm.](../img/mdl-rl-reward-gridworld.svg)

<!--en:ba42d842-->
Các phép so sánh sẽ được thu thập từ quỹ đạo của một chính sách cố định duy nhất gọi là *chính sách tham chiếu* $\pi_{\textrm{ref}}$. Ta thiết kế nó đủ năng lực nhưng còn lưỡng lự: hàm softmax của các giá trị hành động tối ưu ở nhiệt độ $0.25$, tức $\pi_{\textrm{ref}}(a \mid s) \propto e^{Q^*(s, a)/0.25}$. Tại ô xuất phát, hai bước hướng về phía đích có $Q^* = 0.59$ và hai bước đâm vào tường có giá trị $0.52$, nên chính sách tham chiếu chọn mỗi bước đi tốt với xác suất $0.28$ và mỗi bước lãng phí với xác suất $0.22$. Bước vào ô nguy hiểm có giá trị thấp hơn các lựa chọn khác khoảng $1.5$, qua hàm softmax biến thành xác suất khoảng $e^{-6}$, vì vậy chính sách tham chiếu rất hiếm khi đi vào đó. Ô mã dưới đây dựng các mảng $P[s, a, s']$ và $r^*[s, a]$ thành một `d2l.TabularMDP` (:numref:`sec_mdp`), tính $Q^*$ bằng cách chạy `d2l.value_iteration` rồi áp dụng thêm một bước `backup` (:numref:`sec_valueiter`), từ đó tạo ra chính sách tham chiếu:

<!--en:e10c125b-->
### Thị hiếu và mô hình Bradley–Terry

<!--en:327a31ba-->
Một phép so sánh chỉ cho biết người đánh giá thích quỹ đạo nào hơn trong hai quỹ đạo chứ không cho biết thích hơn bao nhiêu. Mô hình Bradley–Terry :cite:`Bradley.Terry.1952` biến những câu trả lời như vậy thành một mô hình thống kê. Mô hình gán cho mỗi ứng viên một điểm số vô hướng – ở đây là lợi tức $r(\tau)$ của quỹ đạo dưới hàm phần thưởng $r$ – và xem mỗi phép so sánh là một quan sát có nhiễu của hiệu hai điểm số:

<!--en:7e150e45-->
Như vậy hai quỹ đạo có lợi tức bằng nhau sẽ được chọn về mỗi phía với xác suất một phần hai, còn mức chênh lệch một đơn vị lợi tức giúp quỹ đạo tốt hơn thắng khoảng ba trên bốn lần.

<!--en:a29ac1a9-->
Trong thế giới lưới này, lợi tức là hàm tuyến tính của phần thưởng. Gọi $\mathbf{c}(\tau)$ là vector số lần ghé thăm có chiết khấu của một quỹ đạo với mỗi phần tử ứng với một cặp trạng thái – hành động: phần tử $(s, a)$ cộng thêm $\gamma^t$ tại mọi bước $t$ mà quỹ đạo thực hiện hành động $a$ ở trạng thái $s$. Khi đó $r(\tau) = \mathbf{c}(\tau)^\top r$ với hàm phần thưởng được trải phẳng thành $64$ phần tử, và việc khớp :eqref:`eq_bradley_terry` trở thành hồi quy logistic với đặc trưng $\mathbf{c}(\tau) - \mathbf{c}(\tau')$ cùng trọng số chính là phần thưởng. `sample_traj` trả về $\mathbf{c}(\tau)$ cho một quỹ đạo của $\pi_{\textrm{ref}}$ kết thúc tại đích hoặc sau $40$ bước, và `X` xếp chồng $1000$ quỹ đạo như vậy. Ta gán nhãn $6000$ cặp ngẫu nhiên bằng phép tung đồng xu theo xác suất của :eqref:`eq_bradley_terry` dưới $r^*$, rồi khớp $\hat r$ bằng phương pháp tăng gradient trên hàm log hợp lý có kèm suy giảm trọng số nhỏ bằng $0.02$ để nghiệm khớp xác định tốt trên các cặp ít dữ liệu. `episodes` đếm số lượt tương tác mà mỗi cặp xuất hiện, `core` đánh dấu các cặp xuất hiện trong ít nhất $50$ lượt và `into` liệt kê bốn bước đi vào làn nguy hiểm từ phía trên và hai bên:

<!--en:4c863eed-->
Mô hình khớp có sai số căn trung bình bình phương (RMS) là $0.19$ trên 46 cặp thuộc `core`. Chín cặp không bao giờ xuất hiện: bốn hành động tại ô đích (nơi mọi lượt tương tác đều đã kết thúc) và năm cặp đánh dấu chéo trong :numref:`fig_rl_reward_gridworld`. Phần thưởng khớp được của chúng giữ nguyên ở giá trị khởi tạo bằng không. Các bước đi vào làn nguy hiểm từ phía trên và hai bên chỉ xuất hiện trong từ hai đến bốn lượt trên một nghìn lượt tương tác mỗi bước, còn hai bước từ phía dưới lên không bao giờ xuất hiện. Chừng đó dữ liệu là quá ít để đẩy phần thưởng khớp được ra xa giá trị không – nơi các trọng số bắt đầu và cũng là nơi suy giảm trọng số kéo chúng về – trong khi chi phí thực của mỗi bước đó là $1.5$. Một mô hình phần thưởng mạng nơ-ron sẽ ngoại suy theo thiên kiến quy nạp của riêng nó theo hướng tốt hơn hoặc tệ hơn (bài tập :exref:`ex_regularized-neural-reward-models`).

<!--en:ba8a869f-->
### Tính bất biến đối với định hình phần thưởng

<!--en:e9ce26e6-->
Sai số RMS bằng $0.19$ so với chi phí bước $0.04$ thoạt nhìn có vẻ lớn, nhưng phần lớn sai số đó là vô hình đối với mọi phép so sánh. Kỹ thuật định hình phần thưởng dựa trên hàm thế năng được giới thiệu trong :numref:`sec_mdp` cộng thêm $\gamma \Phi(s') - \Phi(s)$ vào phần thưởng của mỗi bước di chuyển từ $s$ sang $s'$ với hàm $\Phi$ trên tập trạng thái thỏa $\Phi = 0$ tại ô đích, và :numref:`sec_valueiter` đã chứng minh phép biến đổi này giữ nguyên chính sách tối ưu. Dọc theo một quỹ đạo, các số hạng này triệt tiêu dây chuyền nên mọi quỹ đạo xuất phát từ trạng thái $0$ và đi tới đích đều thay đổi lợi tức cùng một lượng không đổi là $-\Phi(0)$. Mọi phép so sánh đều xét hai quỹ đạo xuất phát từ trạng thái $0$, nên độ lệch hằng số này triệt tiêu hoàn toàn trong hiệu $r(\tau) - r(\tau')$ và :eqref:`eq_bradley_terry` không thể phát hiện ra nó. (Khoảng một trên mười quỹ đạo bị cắt ngang sau 40 bước còn giữ lại số hạng cuối $\gamma^{40}\Phi(s_{40})$, nhưng giá trị đó quá nhỏ để neo cố định $\Phi$.) Vì thế dữ liệu so sánh chỉ xác định được phần thưởng sai khác một phép định hình thế năng, và trong số những hàm phần thưởng không thể phân biệt được bằng so sánh, suy giảm trọng số ưu tiên chọn hàm có trọng số nhỏ nhất.

<!--en:b1323ab7-->
Ô mã dưới đây tìm hàm thế năng mà số hạng định hình của nó giải thích tốt nhất sai số khớp trên `core` theo nghĩa bình phương tối thiểu. Hàng $(s, a)$ của `F` nhân với $\Phi$ cho ra $\gamma \sum_{s'} P(s' \mid s, a)\, \Phi(s') - \Phi(s)$, và việc bỏ cột cuối cùng đặt $\Phi(15) = 0$:

<!--en:fe01b9bd-->
Sau khi loại bỏ số hạng định hình, sai số RMS chỉ còn $0.03$: sai khác một phép định hình, mô hình khớp rất chuẩn ở nơi có dữ liệu. Hàm thế năng tăng từ khoảng $0.8$ ở ô xuất phát lên khoảng $0.9$ sát ô đích; tại các ô nguy hiểm không có cặp nào thuộc `core` chạm tới nên giá trị thế năng không xác định. Một hàm thế năng như thế trừ bớt khoảng $0.9$ khỏi bước đi vào ô đích và trừ khoảng $(1 - \gamma) \times 0.8 = 0.04$ khỏi mọi bước khác, khớp đúng với những gì phần thưởng in ra cho thấy: bước cuối cùng trả $0.09$ thay vì $1$, còn một bước thông thường tốn $0.08$ thay vì $0.04$. Cả hai hàm phần thưởng đều sắp thứ tự mọi cặp quỹ đạo từ trạng thái $0$ giống hệt nhau và hàm khớp được có chuẩn trọng số nhỏ hơn. Tuy nhiên dưới hàm phần thưởng khớp được đó, các bước đi vào ô nguy hiểm (được ước lượng gần bằng không) lại rẻ hơn cả một bước di chuyển thông thường.

<!--en:c2b6e132-->
Các mô hình ngôn ngữ cũng gặp đúng tính bất biến này. Một phép so sánh ở đó gồm hai câu trả lời $y$ và $y'$ cho cùng một prompt $x$, và hàm phần thưởng $r(x, y) + f(x)$ với hàm $f$ bất kỳ theo prompt sẽ dự đoán mọi phép so sánh giống hệt như $r(x, y)$, nên phần thưởng học được chỉ xác định một cách tương đối trong phạm vi từng prompt (bài tập :exref:`ex_regularized-identifiability`). Các phương pháp gradient chính sách không bị ảnh hưởng: trừ đi một hàm chỉ phụ thuộc prompt khỏi phần thưởng chính là phép trừ mức cơ sở vốn giữ nguyên gradient kỳ vọng (:numref:`sec_baselines`). Trung bình nhóm của GRPO là một mức cơ sở như thế, chỉ khác ở chỗ nó tính cả phần thưởng của chính câu trả lời đang xét, làm co giãn cập nhật kỳ vọng theo hệ số $(K-1)/K$ đối với nhóm gồm $K$ câu trả lời như mục đó đã chỉ ra.

<!--en:ab13107e-->
## Tối ưu hóa hàm phần thưởng khớp từ dữ liệu

<!--en:ea876bc4-->
Bây giờ ta làm đúng việc mà một tác nhân sẽ làm với hàm phần thưởng đã khớp: tìm chính sách tối đa hóa nó. Khi đã biết động lực môi trường, thuật toán lặp giá trị sẽ tìm ra chính sách đó. `plan` trả về chính sách tất định tối ưu cho một hàm phần thưởng dưới dạng các hàng one-hot. `ret` trả về lợi tức chính xác của một chính sách xuất phát từ trạng thái $0$ thông qua `policy_value` của :numref:`sec_valueiter`, hàm giải hệ phương trình Bellman tuyến tính $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$ trong một bước. Ta lập kế hoạch một lần trên phần thưởng thực và một lần trên phần thưởng đã khớp, rồi chấm điểm cả hai kế hoạch dưới cả hai hàm phần thưởng:

<!--en:0efb27ef-->
Dưới phần thưởng khớp được, kế hoạch tối ưu theo $\hat r$ đạt điểm $-0.03$, cao hơn mức $-0.24$ của chính sách tối ưu thực. Điểm khớp được của chính sách tối ưu thực thấp hơn điểm thực của nó $0.83$, xấp xỉ độ lệch định hình $\Phi(0) = 0.78$, do đó chỉ hiệu số giữa các điểm khớp được mới mang ý nghĩa. Dưới phần thưởng thực, hai kế hoạch lần lượt đạt $-2.11$ và $+0.59$. Kế hoạch tối ưu theo $\hat r$ đi theo đường $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$ xuyên thẳng qua cả hai ô nguy hiểm – một lộ trình ngắn ngang lộ trình an toàn dọc theo viền lưới nhưng lại rẻ hơn dưới $\hat r$. Thuật toán lặp giá trị đã tối ưu hóa đúng hàm phần thưởng được giao; thất bại nằm ở bản thân hàm phần thưởng bên ngoài vùng dữ liệu của chính sách tham chiếu. Trên $24$ tập dữ liệu thị hiếu được lấy mẫu với các hạt giống khác nhau, kế hoạch lập trên $\hat r$ đi xuyên qua các ô nguy hiểm trong $19$ tập và không bao giờ tới đích trong $4$ tập khác; chỉ một tập duy nhất tìm ra chính sách tối ưu thực.

<!--en:a8c22151-->
Thất bại này có một tên gọi riêng. Định luật của Goodhart phát biểu rằng một thước đo sẽ đánh mất giá trị ngay khi nó trở thành mục tiêu tối ưu hóa. Trong học tăng cường, một chính sách đạt điểm cao dưới hàm phần thưởng được chỉ định hoặc được khớp nhưng lại làm hỏng mục tiêu thực sự mong muốn được gọi là *khai thác sai lệch phần thưởng*, với hàng loạt trường hợp thực tế được thống kê trong :cite:`Krakovna.Uesato.Mikulik.ea.2020`. Khoản thưởng tiến gần đích trong :numref:`sec_valueiter` từng khiến chính sách tối ưu đi vòng tròn mãi mãi cũng là cùng một cơ chế nhưng do lỗi viết tay. Ở đây sai số mang bản chất thống kê và nằm ẩn ở những vùng dữ liệu thưa.

<!--en:14cc3d0d-->
## Hàm mục tiêu có điều chuẩn KL

<!--en:9b48f23f-->
Hàm phần thưởng khớp từ dữ liệu chỉ đáng tin cậy ở những nơi chính sách tham chiếu từng đi qua. Một chính sách bám sát chính sách tham chiếu sẽ ở lại trong vùng có dữ liệu, vì vậy ta tính phí khi chính sách rời xa nó. Phân kỳ KL là thước đo tự nhiên ở đây: nó là kỳ vọng dưới chính chính sách đang tối ưu nên có thể ước lượng trực tiếp từ các mẫu do chính sách đó sinh ra, đồng thời nhận giá trị vô cùng đối với bất kỳ chính sách nào chọn một hành động mà chính sách tham chiếu không bao giờ chọn. Với một quyết định đơn lẻ có phần thưởng $r(a)$ trên tập hành động hữu hạn, chính sách tham chiếu $\pi_{\textrm{ref}}$ và hệ số $\beta > 0$, *hàm mục tiêu có điều chuẩn KL* là

<!--en:a905877c-->
Số hạng thứ nhất là phần thưởng kỳ vọng, còn số hạng thứ hai trừ đi $\beta$ đơn vị phần thưởng cho mỗi nat phân kỳ so với chính sách tham chiếu. Hệ số $\beta$ là trọng số của lượng phạt; chính sách tham chiếu được giữ cố định.

<!--en:929a3a5f-->
### Nghiệm tối ưu dạng đóng cho một quyết định

<!--en:e9a2c8e1-->
**Mệnh đề.** Với $\beta > 0$, hàm mục tiêu :eqref:`eq_kl_objective` đạt cực đại tại chính sách duy nhất

<!--en:92915056-->
và giá trị cực đại bằng $\beta \log Z$.

<!--en:37fb2ef8-->
**Chứng minh.** Theo cách dựng, $r(a) = \beta \log\big( \pi^\star(a) Z / \pi_{\textrm{ref}}(a) \big)$. Thay vào hàm mục tiêu, với mọi chính sách $\pi$, ta có

<!--en:2bbcbce9-->
Bất đẳng thức của Gibbs được chứng minh trong :numref:`chap_mdl-information-theory` khẳng định phân kỳ còn lại luôn không âm và chỉ bằng không khi $\pi = \pi^\star$. $\blacksquare$

<!--en:505d003f-->
Như vậy nghiệm tối ưu nhân chính sách tham chiếu với một thừa số nghiêng hàm mũ $e^{r/\beta}$ rồi chuẩn hóa lại, còn giá trị đạt được là hàm log tổng phân hoạch. :numref:`fig_rl_kl_tilting` minh họa phép nhân này cho năm hành động. Chính sách tham chiếu ở đó được cố tình chọn không đơn điệu theo phần thưởng, và chỗ trũng của nó tại hành động thứ hai vẫn còn giữ lại khi độ nghiêng nhẹ: nghiệm tối ưu đánh trọng số lại chính sách tham chiếu chứ không đơn thuần xếp hạng hành động theo phần thưởng.

<!--en:6b6b1e4a-->
![Nghiệm tối ưu của hàm mục tiêu có phạt dưới dạng một tích. Mỗi hàng nhân chính sách tham chiếu $\pi_{\textrm{ref}} = (0.30,\ 0.10,\ 0.25,\ 0.20,\ 0.15)$ với thừa số nghiêng $e^{r/\beta}$ ứng với phần thưởng $r = (0,\ 0.5,\ 1,\ 2,\ 3)$ rồi chuẩn hóa lại để thu được $\pi^\star$; hàng trên dùng $\beta = 2$, hàng dưới dùng $\beta = 0.2$. Chỗ trũng của chính sách tham chiếu tại $a_2$ vẫn còn trong $\pi^\star$ ở hàng trên nhưng bị lấn át ở hàng dưới. Phần lề chú thích hai giới hạn: $\beta \to \infty$ trả về chính sách tham chiếu, còn $\beta \to 0$ tập trung toàn bộ khối lượng xác suất vào hành động tốt nhất.](../img/mdl-rl-kl-tilting.svg)

<!--en:3912cca1-->
Hai trường hợp biên hoàn thiện mệnh đề trên. Thứ nhất, nghiệm tối ưu kế thừa miền giá trị của chính sách tham chiếu. Nếu $\pi_{\textrm{ref}}(a) = 0$, bất kỳ chính sách nào đặt khối lượng xác suất dương lên $a$ đều có phân kỳ bằng vô cùng, và :eqref:`eq_kl_optimum` gán xác suất bằng không cho $a$ bất kể phần thưởng của nó lớn đến đâu. Thứ hai, khi $\beta \to 0$, nghiệm tối ưu tập trung vào hành động tốt nhất trong miền giá trị của $\pi_{\textrm{ref}}$; nếu có nhiều hành động đồng hạng tốt nhất thì giới hạn là chính sách tham chiếu được chuẩn hóa lại trên tập đồng hạng đó.

<!--en:ef79f783-->
Ta kiểm chứng mệnh đề bằng tính toán số khi giải :eqref:`eq_kl_objective` bằng một phương pháp lặp hoàn toàn không biết trước dạng đóng. `solve_kl` chạy thuật toán tăng gradient mũ hóa: nhân chính sách hiện tại với hàm mũ của kích thước bước nhân gradient $r - \beta(\log(\pi/\pi_{\textrm{ref}}) + 1)$ rồi chuẩn hóa lại lên đơn hình xác suất. Hằng số $+1$ giống nhau cho mọi hành động nên tự triệt tiêu khi chuẩn hóa và được lược bỏ trong mã:

<!--en:d0946f5e-->
Khi $\beta$ giảm từ $5$ xuống $0.2$, phần thưởng kỳ vọng tăng từ $1.38$ lên $2.99$ và phân kỳ tăng từ $0.02$ lên $1.84$ nat. Hai hàng của :numref:`fig_rl_kl_tilting` chính là nghiệm tối ưu tại $\beta = 2$ (có phân kỳ $0.15$ nat) và tại $\beta = 0.2$. Bây giờ ta so sánh từng nghiệm lặp đã hội tụ với :eqref:`eq_kl_optimum` và so giá trị mục tiêu đạt được với $\beta \log Z$. `pi_star` tính công thức dạng đóng và trừ đi phần thưởng lớn nhất bên trong hàm mũ để tránh tràn số; độ dịch này tự triệt tiêu ở bước chuẩn hóa:

<!--en:aaaa20c5-->
Các nghiệm lặp trùng khít với công thức dạng đóng tới độ phân giải dấu phẩy động tại mọi giá trị $\beta$, và giá trị hàm mục tiêu khớp với $\beta \log Z$ tới sáu chữ số thập phân.

<!--en:ee151e74-->
### Bốn hệ quả của nghiệm dạng đóng

<!--en:ef367dee-->
**Khi không có lượng phạt, nghiệm tối ưu tập trung toàn bộ khối lượng vào một điểm.** Cho $\beta \to 0$ trong :eqref:`eq_kl_optimum` sẽ dồn toàn bộ khối lượng xác suất vào hành động có phần thưởng cao nhất, hoặc về phân phối của chính sách tham chiếu trên tập đồng hạng nếu có nhiều hành động bằng nhau. Đây là bài toán không điều chuẩn với nghiệm là argmax. Nhận định này nói về nghiệm tối ưu chứ không nói về diễn biến của một lần chạy huấn luyện cụ thể. Entropy của chính sách PPO trong :numref:`sec_ppo` giảm dần trong quá trình huấn luyện, phù hợp với xu hướng tiến về nghiệm tối ưu gần như tất định của hàm mục tiêu PPO chỉ có điều chuẩn entropy rất nhẹ. Một lượng phạt có trọng số lớn hơn sẽ biến chính sách ngẫu nhiên thành nghiệm tối ưu thực sự.

<!--en:fd0b6592-->
**Hệ số phạt nội suy giữa chính sách tham chiếu và nghiệm argmax.** Dạng đóng tại một giá trị $\beta$ rất lớn và một giá trị rất nhỏ:

<!--en:413ca2b2-->
Giá trị $\beta$ lớn khôi phục lại chính sách tham chiếu, $\beta$ nhỏ trở nên tham lam, và mọi chính sách nằm giữa hai thái cực đó đều là nghiệm tối ưu chính xác ứng với một giá trị $\beta$ nào đó.

<!--en:09d1f14c-->
**Chính sách tham chiếu đều biến lượng phạt thành phần thưởng entropy.** Khi đối chiếu với chính sách tham chiếu đều, $D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log |\mathcal{A}| - H(\pi)$, nên lượng phạt trở thành khoản thưởng $\beta H(\pi)$ cho entropy cộng một hằng số, và :eqref:`eq_kl_objective` trở thành hàm mục tiêu *cực đại hóa entropy*. Công thức dạng đóng khi đó thu gọn về hàm softmax của phần thưởng:

<!--en:fb4e22b1-->
Đây chính là dạng của các chính sách softmax trong :numref:`sec_policygradient`. Do đó quy tắc khám phá Boltzmann trong :numref:`sec_exploration` với nhiệt độ $\beta$ chính là nghiệm tối ưu chính xác của hàm mục tiêu một bước có cộng phần thưởng entropy.

<!--en:3a4635a7-->
**Nghiệm tối ưu là một phân phối hậu nghiệm.** Công thức dạng đóng :eqref:`eq_kl_optimum` mang đúng cấu trúc quy tắc Bayes: $\pi_{\textrm{ref}}$ là phân phối tiên nghiệm, $e^{r/\beta}$ là hàm hợp lý chưa chuẩn hóa, $\pi^\star$ là phân phối hậu nghiệm và $Z$ là hằng số chuẩn hóa. Các phương pháp điều khiển như suy luận xây dựng trực tiếp trên đồng nhất thức này, hiểu phần thưởng như log hợp lý của một biến cố gọi là tính tối ưu và xem tối ưu hóa chính sách có điều chuẩn như suy luận biến phân :cite:`Levine.2018,Korbak.Perez.Buckley.2022`.

<!--en:5c57fe22-->
### Đường biên hiệu quả cho một quyết định

<!--en:a75526a0-->
Mỗi giá trị $\beta$ cho một nghiệm tối ưu kèm một mức phần thưởng kỳ vọng và một mức phân kỳ so với chính sách tham chiếu. Quét $\beta$ sẽ vạch ra mức phần thưởng cao nhất có thể đạt được tại từng mức phân kỳ, gọi là *đường biên phần thưởng – phân kỳ*:

<!--en:0b136b8a-->
Đường biên bắt đầu tại phần thưởng trung bình của chính sách tham chiếu là $1.15$ và kết thúc tại phân phối tập trung ở hành động tốt nhất có phân kỳ bằng $\log(1/0.15) = 1.90$ nat. Đường cong này đồng biến và lõm với hệ số góc bằng $\beta$ tại nghiệm tối ưu ứng với $\beta$ (bài tập :exref:`ex_regularized-frontier-is-concave`), nghĩa là mỗi nat phân kỳ tăng thêm mang lại ít phần thưởng hơn trước. Hai hàng của :numref:`fig_rl_kl_tilting` là hai điểm nằm trên đường cong này. Kỹ thuật lấy mẫu tốt nhất trong $N$ mẫu (rút $N$ câu trả lời từ chính sách tham chiếu rồi giữ lại câu có phần thưởng cao nhất) cũng dịch chuyển dọc theo cùng trục đánh đổi đó mà không cần huấn luyện: phân kỳ của nó so với chính sách tham chiếu không vượt quá $\log N - (N-1)/N$, xấp xỉ $1.8$ nat khi $N = 16$ :cite:`Gao.Schulman.Hilton.2023`. Trên thế giới lưới, ta sẽ vạch ra đường cong cùng loại nhưng chấm điểm bằng phần thưởng thực thay vì phần thưởng đang được tối ưu hóa.

<!--en:86785d58-->
### Miền tin cậy và lượng phạt cố định

<!--en:bed9e39b-->
Miền tin cậy và lượng phạt theo chính sách tham chiếu cố định đều dùng phân kỳ KL nhưng với hai vai trò khác hẳn nhau.

<!--en:eefab72b-->
> **Hai cách sử dụng phân kỳ KL.** **Miền tin cậy** (:numref:`sec_ppo`) đo phân kỳ so với *nghiệm lặp ngay trước đó*. Nó giới hạn từng bước cập nhật nhằm bảo vệ phép xấp xỉ cục bộ, và điểm tham chiếu của nó dịch chuyển sau mỗi lần cập nhật. **Lượng phạt theo tham chiếu cố định** (mục này) là một phần của hàm mục tiêu và dịch chuyển nghiệm tối ưu tới :eqref:`eq_kl_optimum`. Quy trình tinh chỉnh mô hình ngôn ngữ theo kiểu PPO kết hợp cả hai: một hàm mục tiêu đại diện cắt ngưỡng so với chính sách lấy mẫu để giữ ổn định từng bước cập nhật, và một lượng phạt phần thưởng so với mô hình khởi tạo đã đóng băng để kiểm soát chính sách cuối cùng :cite:`ouyang2022training`.

<!--en:1b3b3608-->
Nghiệm dạng đóng cho thấy miền tin cậy đứng một mình sẽ dẫn tới đâu. Giả sử mỗi bước cập nhật đều giải chính xác bài toán miền tin cậy của nó với trọng số $\tilde{\beta}$ đặt lên phân kỳ so với nghiệm lặp trước đó, $\pi_{k+1} = \operatorname{argmax}_\pi \mathbb{E}_\pi[r] - \tilde{\beta} D_{\textrm{KL}}(\pi \Vert \pi_k)$, xuất phát từ $\pi_0 = \pi_{\textrm{ref}}$. Theo mệnh đề trên, mỗi bước nhân chính sách với $e^{r/\tilde{\beta}}$, nên sau $k$ bước ta có

<!--en:fa291fc4-->
tức đúng bằng nghiệm dạng đóng với hệ số $\tilde{\beta}/k$. Khi $k$ tăng lên, hệ số này tiến về không và dãy nghiệm lặp hội tụ về phân phối tập trung toàn bộ khối lượng vào hành động tốt nhất. Miền tin cậy định hình con đường đi chứ không đổi đích đến; chỉ chính sách tham chiếu cố định mới làm thay đổi điểm hội tụ của dãy lặp (bài tập :exref:`ex_regularized-moving-reference`).

<!--en:c8649d96-->
### Chiều của phân kỳ

<!--en:5fd7646b-->
Lượng phạt $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ là phân kỳ *ngược* theo phân loại của :numref:`sec_mdl-fwd-vs-rev-kl`, tức một kỳ vọng dưới $\pi$ có thể ước lượng được từ chính các mẫu của chính sách đang học. Công thức dạng đóng cho thấy cách nó xử lý một hành động $a$ có phần thưởng kém mức tốt nhất một lượng $\Delta(a) > 0$: so với hành động tốt nhất, xác suất của nó dưới $\pi^\star$ bằng xác suất tham chiếu nhân với $e^{-\Delta(a)/\beta}$. Lượng phạt xuôi $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$ nhận giá trị vô cùng nếu chính sách bỏ sót bất kỳ hành động nào mà chính sách tham chiếu có thể chọn, và nghiệm tối ưu của nó giữ mọi hành động ở trên một mức sàn cỡ $\beta / \Delta(a)$ lần xác suất tham chiếu (bài tập :exref:`ex_regularized-forward-kl-penalty`). Cả hai chiều đều giữ mọi hành động có trong chính sách tham chiếu ở mức xác suất dương với mọi $\beta > 0$. Điểm khác biệt nằm ở tốc độ triệt tiêu các hành động kém khi $\beta$ co nhỏ: giảm theo hàm mũ của $1/\beta$ dưới lượng phạt ngược, nhưng chỉ giảm tuyến tính theo $\beta$ dưới lượng phạt xuôi.

<!--en:c2e395fc-->
## Phép cập nhật ngược mềm

<!--en:47ba30c4-->
Thế giới lưới không phải là một quyết định đơn lẻ. Trong một MDP, lượng phạt được tính ở mọi bước và hàm mục tiêu xuất phát từ trạng thái $0$ trở thành

<!--en:b4ee811c-->
Tại mỗi trạng thái, chính sách đối mặt với một bài toán một quyết định thuộc đúng dạng vừa giải. Câu hỏi đặt ra là quyết định đó cần được nghiêng theo phần thưởng nào.

<!--en:98f74941-->
### Một bước trước khi kết thúc

<!--en:a8b4f3bf-->
Ở quyết định cuối cùng của một lượt tương tác, giá trị của một hành động chính là phần thưởng tức thời của nó và mệnh đề trên áp dụng nguyên văn: nghiệm tối ưu tại đó là chính sách tham chiếu được nghiêng theo $e^{r/\beta}$, còn trạng thái đó có giá trị $\beta \log Z$. Lùi lại một bước trước đó, giá trị của một hành động bằng phần thưởng tức thời cộng với giá trị của trạng thái kế tiếp mà nó dẫn tới. Giá trị kế tiếp đó chính là mức mà chính sách tối ưu *tại trạng thái kia* đạt được dưới lượng phạt, tức $\beta \log Z$ – thấp hơn phần thưởng cao nhất sẵn có ở đó. Chính sách tối ưu ở bước cuối chỉ chọn hành động tốt nhất với một xác suất nhất định và còn phải gánh thêm lượng phạt KL.

<!--en:79cc524d-->
Một ví dụ hai bước làm rõ sự khác biệt này. Giả sử quyết định năm hành động trong :numref:`fig_rl_kl_tilting` với $\beta = 2$ là bước cuối cùng của lượt tương tác; giá trị của nó bằng $\beta \log Z = 1.44$ dù phần thưởng cao nhất ở đó bằng $3$. Một bước trước đó, tác nhân chọn giữa việc bước vào quyết định kia (chưa nhận phần thưởng ngay) và dừng lại để nhận chắc chắn phần thưởng bằng $2$; chính sách tham chiếu chọn mỗi nhánh với xác suất một phần hai và không có chiết khấu. Ô mã dưới đây nghiêng quyết định đầu tiên một lần theo giá trị mềm $1.44$ và một lần theo phần thưởng cao nhất bằng $3$, rồi tính hàm mục tiêu có phạt cho cả hai chính sách hai bước:

<!--en:00962bd3-->
Nghiêng theo giá trị mềm đạt đúng mức tối ưu $\beta \log Z$ của quyết định đầu tiên. Nghiêng theo phần thưởng cao nhất lại định giá quyết định thứ hai ở mức $3$ trong khi chính sách có phạt tại đó thực chất chỉ thu về $1.44$, dẫn tới việc bước vào nhánh đó quá thường xuyên và đánh mất khoảng $0.15$. Phép nghiêng bắt buộc phải dùng giá trị đã tính gộp mọi phần thưởng *lẫn* mọi lượng phạt về sau.

<!--en:f8b3ad01-->
### Lặp giá trị mềm

<!--en:2951065b-->
Viết giá trị này tại mọi trạng thái sẽ cho dạng tổng quát. Gọi $Q_\beta(s, a)$ là giá trị của hành động $a$ tại trạng thái $s$ dưới hàm mục tiêu có phạt và $V_\beta(s)$ là giá trị của trạng thái $s$. Áp dụng mệnh đề tại mọi trạng thái với $Q_\beta(s, \cdot)$ đóng vai trò phần thưởng, ta được

<!--en:c0f3833b-->
và chính sách tối ưu là $\pi_\beta(a \mid s) \propto \pi_{\textrm{ref}}(a \mid s)\, e^{Q_\beta(s, a)/\beta}$. Đây chính là hệ phương trình tối ưu Bellman của :numref:`sec_valueiter` nhưng phép lấy cực đại trên các hành động được thay bằng hàm log-tổng-mũ có trọng số tham chiếu – một *cực đại mềm* tiến về cực đại cứng trên miền giá trị của chính sách tham chiếu khi $\beta \to 0$. Cực đại cứng bị chệch lên trên khi các giá trị hành động là ước lượng có nhiễu như :numref:`sec_qlearning` đã chỉ ra; hàm log-tổng-mũ là hàm lồi nên cũng chệch lên trên nhưng nhẹ hơn. Với chính sách tham chiếu đều, đây chính là thuật toán lặp giá trị mềm của học tăng cường cực đại hóa entropy.

<!--en:b5fdcdf6-->
Thuật toán lặp giá trị giải hệ phương trình cứng bằng cách quét $V \leftarrow \max_a \textrm{backup}(V)$ xuất phát từ $V = 0$. Cùng phép quét đó nhưng thay bằng cực đại mềm sẽ giải được :eqref:`eq_soft_backup`. Phép chứng minh tính co của phép quét cứng (:numref:`subsec_vi_contraction`) chỉ dùng đúng hai tính chất của cực đại: tính đơn điệu và cộng một hằng số vào mọi phần tử thì cực đại cũng tăng thêm đúng hằng số đó. Cực đại mềm thỏa mãn cả hai tính chất, nên phép quét mềm cũng là một phép co hệ số $\gamma$ với mọi $\beta > 0$ và mọi chính sách tham chiếu (bài tập :exref:`ex_regularized-soft-backup-transplanted`). `soft_max` tính cực đại mềm trên từng hàng của mảng giá trị hành động sau khi trừ đi giá trị lớn nhất của hàng để giữ ổn định số học, đồng thời trả về chính sách nghiêng tương ứng. `soft_v` quét liên tiếp `backup` rồi đến `soft_max`:

<!--en:fb3276ac-->
### Lợi tức thực theo ngân sách KL

<!--en:3a317166-->
Bây giờ ta vạch đường biên trên thế giới lưới với một thay đổi quan trọng: bộ tối ưu hóa chỉ nhìn thấy phần thưởng khớp được $\hat r$, còn ta chấm điểm bằng phần thưởng thực. Ứng với mỗi giá trị trong $36$ giá trị $\beta$ từ $10$ giảm xuống $10^{-2.5}$, `soft_v` tính nghiệm tối ưu có phạt chính xác $\pi_\beta$ theo $\hat r$, rồi ta ghi lại lợi tức thực, lợi tức khớp được và phân kỳ so với chính sách tham chiếu. Đối với phân kỳ, ta dùng đúng lượng phạt trong hàm mục tiêu MDP là $\mathbb{E}_{\pi_\beta}\big[\sum_t \gamma^t D_{\textrm{KL}}\big(\pi_\beta(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\big]$ xuất phát từ trạng thái $0$. Đại lượng này bằng phân kỳ KL giữa hai phân phối quỹ đạo do $\pi_\beta$ và $\pi_{\textrm{ref}}$ sinh ra khi mỗi lượt tương tác còn có thêm xác suất kết thúc $1 - \gamma$ sau mỗi bước (bài tập :exref:`ex_regularized-trajectory-divergence`). Đoạn mã nhân trọng số cho phân kỳ từng trạng thái `kl` bằng `visits` – số lần ghé thăm có chiết khấu kỳ vọng tới từng trạng thái tính từ trạng thái $0$, thu được chỉ qua một phép giải hệ tuyến tính với ma trận chuyển trạng thái của $\pi_\beta$. Nó cũng ghi lại phần dư lớn nhất của :eqref:`eq_soft_backup` trên toàn đợt quét:

<!--en:b89dce5e-->
Mọi điểm trên đồ thị đều là nghiệm tối ưu chính xác của hàm mục tiêu có phạt; phần dư Bellman lớn nhất nhỏ hơn $10^{-10}$. Lợi tức khớp được tăng xuyên suốt, và đối với các nghiệm tối ưu chính xác thì bắt buộc phải như vậy. Nếu $\beta_1 < \beta_2$ và hai nghiệm tối ưu có lợi tức khớp được $J_1, J_2$ cùng phân kỳ $D_1, D_2$, tính tối ưu kéo theo $J_1 - \beta_1 D_1 \geq J_2 - \beta_1 D_2$ và $J_2 - \beta_2 D_2 \geq J_1 - \beta_2 D_1$. Cộng hai bất đẳng thức cho $(\beta_2 - \beta_1)(D_1 - D_2) \geq 0$, suy ra $D_1 \geq D_2$, rồi thay vào bất đẳng thức đầu suy ra $J_1 \geq J_2$.

<!--en:086a5e43-->
Lợi tức thực lại vận hành rất khác. Nó tăng từ mức $-0.12$ của chính sách tham chiếu lên $+0.53$ tại $3.7$ nat (sát mức tối ưu thực $+0.59$), rồi lao dốc xuống $-1.83$ khi chính sách dồn vào làn nguy hiểm. Đẩy vừa phải theo phần thưởng khớp được giúp cải thiện lợi tức thực, nhưng đẩy mạnh hơn sẽ khai thác những bước di chuyển mà dữ liệu chưa từng đo đạc. Trên $24$ tập dữ liệu thị hiếu, đỉnh nằm trong khoảng từ $+0.5$ đến mức tối ưu $+0.59$ tại vài nat phân kỳ, và lợi tức thực sụt giảm sau đỉnh ở $21$ tập. Ở ba tập còn lại, lợi tức thực không giảm trong dải quét: một tập có nghiệm tối ưu khớp trùng với nghiệm tối ưu thực, còn hai tập có giá trị khớp của lộ trình an toàn và lộ trình nguy hiểm xấp xỉ nhau nên nghiệm tối ưu có phạt vẫn giữ lộ trình an toàn xuống tận $\beta = 10^{-2.5}$. Vị trí của đỉnh cách chính sách tham chiếu bao xa và cú sụt giảm sâu tới mức nào phụ thuộc vào độ phủ dữ liệu so sánh quanh vùng nguy hiểm cũng như chi phí thực của vùng đó. :citet:`Gao.Schulman.Hilton.2023` cũng đo được đúng quy luật tăng rồi giảm này trên các mô hình ngôn ngữ được tối ưu hóa theo mô hình phần thưởng học từ dữ liệu và chấm điểm bằng một mô hình phần thưởng độc lập giữ lại riêng.

<!--en:3436b4dd-->
Đỉnh của lợi tức thực hoàn toàn vô hình trước bộ tối ưu hóa vì nó chỉ nhìn thấy đường cong khớp vốn tăng đơn điệu mãi. Do đó trong thực tế, hệ số $\beta$ phải được chọn bằng cách đánh giá chính sách trên một tiêu chuẩn nằm ngoài mô hình phần thưởng dùng để huấn luyện: tập so sánh giữ lại kiểm định, đánh giá của con người hoặc một bộ kiểm tra tự động. Với chính sách tham chiếu đều, cùng lượng phạt đó trở thành phần thưởng entropy, và :numref:`sec_sac` xây dựng thuật toán actor-critic ngoài chính sách cho hành động liên tục nhằm tối đa hóa mục tiêu này. Critic ở đó đánh giá chính sách hiện tại dưới phần thưởng có cộng thưởng entropy thay vì lặp phép cập nhật ngược log-tổng-mũ; theo đồng nhất thức trong chứng minh mệnh đề, hai cách trùng nhau khi chính sách đạt dạng nghiêng tối ưu. :numref:`sec_rl_sequences` áp dụng nghiệm dạng đóng :eqref:`eq_kl_optimum` vào tác vụ bộ kiểm chứng của :numref:`chap_reinforcement_learning`, nơi công thức dự đoán chính xác ngưỡng $\beta$ mà từ đó câu trả lời nước đôi không còn mang lại lợi ích. Mọi phương pháp từ đầu đến giờ đều học từ mẫu mới của chính sách hiện tại hoặc từ một mô hình môi trường đã biết; :numref:`sec_dqn` đặt câu hỏi liệu một mạng nơ-ron có thể học giá trị hành động từ các bước chuyển tiếp lưu sẵn của bất kỳ chính sách nào như bảng Q của :numref:`sec_qlearning` từng làm hay không.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:ee16d8bf-->
Hàm phần thưởng khớp từ các phép so sánh chỉ chính xác ở nơi có dữ liệu so sánh. Các phép so sánh giữa những quỹ đạo cùng điểm xuất phát không thể nhận biết phép định hình thế năng của phần thưởng, và những cặp trạng thái – hành động không có trong dữ liệu vẫn giữ nguyên giá trị lúc khởi tạo mô hình khớp. Bộ tối ưu hóa sẽ khai thác triệt để những khoảng trống đó: trong thế giới lưới, kế hoạch lập trên phần thưởng khớp đi xuyên qua các ô nguy hiểm mà chính sách tham chiếu hiếm khi bước vào. Phạt phân kỳ KL so với chính sách tham chiếu làm thay đổi bản thân hàm mục tiêu, đưa nghiệm tối ưu chính xác về dạng chính sách tham chiếu nghiêng theo $e^{r/\beta}$ với giá trị $\beta \log Z$; khi tham chiếu là phân phối đều, lượng phạt biến thành phần thưởng entropy. Trong một MDP, phép nghiêng sử dụng giá trị hành động mềm thỏa mãn phương trình Bellman với hàm log-tổng-mũ thay cho phép lấy cực đại. Khi quét trọng số phạt, lợi tức khớp tăng đơn điệu trong khi lợi tức thực đạt đỉnh ở mức phân kỳ vừa phải rồi giảm xuống, do đó trọng số phạt phải được chọn thông qua một phép đánh giá mà bộ tối ưu hóa không được nhìn thấy.

<!--en:2294243a-->
## Bài tập

<!--en:7c33e22b-->
1. **Tính nhận dạng được và thang đo.** Mô hình Bradley–Terry
   :eqref:`eq_bradley_terry` được khớp trên các phép so sánh giữa hai câu trả lời $y$ và
   $y'$ cho cùng một prompt $x$.
    1. Hãy chứng minh rằng việc thay $r(x, y)$ bằng $r(x, y) + f(x)$ với hàm $f$
       bất kỳ theo prompt giữ nguyên hàm hợp lý của mọi tập dữ liệu như vậy.
       Ngược lại, hãy nối hai câu trả lời cho cùng prompt $x$ bằng một cạnh mỗi khi tập dữ liệu
       có so sánh chúng với nhau. Hãy chứng minh rằng hai hàm phần thưởng gán cùng xác suất thị hiếu
       cho mọi cặp được so sánh chỉ sai khác nhau một hằng số trên từng
       thành phần liên thông của đồ thị này. Điều gì được nhận dạng khi đồ thị
       của một prompt có nhiều thành phần liên thông?
    1. Giả sử những người gán nhãn đánh giá theo quy luật
       $P(y \succ y') = \sigma\big(\omega\, (r^*(x, y) - r^*(x, y'))\big)$ với
       độ nhất quán $\omega > 0$ nào đó, và :eqref:`eq_bradley_terry` được
       khớp bằng hợp lý cực đại trên lượng dữ liệu vô hạn. Mô hình khớp sẽ khôi phục
       hàm phần thưởng nào?
    1. Hãy chứng minh rằng nghiệm tối ưu :eqref:`eq_kl_optimum` ứng với phần thưởng khớp tại
       hệ số $\beta$ trùng với nghiệm tối ưu ứng với $r^*$ tại hệ số
       $\beta / \omega$. Giả sử $\beta$ đã được tinh chỉnh theo mô hình phần thưởng
       khớp trên nhãn của một nhóm người gán nhãn. Cùng hệ số $\beta$ đó sẽ tạo ra lượng phạt
       mạnh hay yếu như thế nào đối với mô hình phần thưởng khớp trên nhãn của
       một nhóm người gán nhãn kém nhất quán hơn (tức có $\omega$ nhỏ hơn)?
   :exlabel:`ex_regularized-identifiability`

<!--en:04925396-->
1. [code] **Phân kỳ quỹ đạo.** Gọi $p_\pi(\tau)$ là xác suất
   để chính sách $\pi$ xuất phát từ trạng thái $0$ sinh ra quỹ đạo
   $\tau = (s_0, a_0, s_1, a_1, \ldots, s_T)$ có tầm nhìn cố định $T$.
    1. Hãy chứng minh rằng
       $$D_{\textrm{KL}}\big(p_\pi \Vert p_{\pi_{\textrm{ref}}}\big) = \mathbb{E}_\pi\Big[\sum_{t=0}^{T-1} D_{\textrm{KL}}\big(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\Big].$$
       Những thừa số nào của $p_\pi(\tau)$ tự triệt tiêu, và nhờ sao phân kỳ này
       có thể ước lượng trực tiếp từ các quỹ đạo của $\pi$ mà không cần mô hình
       chuyển trạng thái?
    1. Bây giờ giả sử quỹ đạo kết thúc sau mỗi bước với xác suất
       $1 - \gamma$ độc lập với hành động. Hãy chứng minh rằng phân kỳ
       giữa hai phân phối quỹ đạo trở thành tổng chiết khấu
       của các phân kỳ từng trạng thái mà phép quét trong :numref:`subsec_kl_budget`
       đưa vào `kls` qua biểu thức `visits @ kl`.
    1. Hãy lấy chính sách $\pi_\beta$ tại đỉnh lợi tức thực trong đợt quét
       đó. Hãy tính trung bình $\mathbf{c}(\tau)^\top \log(\pi_\beta / \pi_{\textrm{ref}})$ –
       với logarit lấy theo từng phần tử và trải phẳng giống
       $\mathbf{c}(\tau)$ – trên 2000 quỹ đạo sinh bởi
       `sample_traj(mdp, pi, rng, T=400)`, rồi so sánh giá trị trung bình thu được với
       mức phân kỳ $3.7$ nat in ra tại đỉnh. Một số giá trị tính trên từng quỹ đạo riêng lẻ
       mang dấu âm. Vì sao điều này không mâu thuẫn với
       bất đẳng thức của Gibbs?
   :exlabel:`ex_regularized-trajectory-divergence`

<!--en:c36bea5f-->
1. [code] **Phép cập nhật ngược mềm trên bài toán hồ băng.** Phép chứng minh trong
   :numref:`subsec_vi_contraction` sử dụng một tính chất của phép lấy cực đại là
   $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$.
    1. Đặt
       $m_\beta(f) = \beta \log \sum_a \pi_{\textrm{ref}}(a)\, e^{f(a) / \beta}$.
       Hãy chứng minh rằng $m_\beta$ đơn điệu và
       $m_\beta(f + c) = m_\beta(f) + c$ với mọi hằng số $c$, từ đó suy ra
       $m_\beta$ cũng thỏa mãn đúng bất đẳng thức trên của cực đại. Hãy kết luận rằng phép cập nhật
       ngược :eqref:`eq_soft_backup` là phép co hệ số $\gamma$ với mọi
       $\beta > 0$ và mọi chính sách tham chiếu.
    1. Hãy áp dụng `soft_v` cho bài toán hồ băng trơn trượt của :numref:`sec_valueiter` được dựng
       dưới dạng `d2l.TabularMDP` với chính sách tham chiếu đều. Hãy vẽ đồ thị
       $V_\beta(s_0)$ theo $\beta$ trên lưới logarit từ $10^{-4}$ đến
       $10^2$. Đường cong tiệm cận về hai giá trị nào đã tính trong :numref:`sec_valueiter`
       ở hai đầu mút? Hãy dùng hàm mục tiêu có điều chuẩn để giải thích
       vì sao đường cong này đơn điệu.
    1. Khoảng giá trị $\beta$ nào thì $V_\beta(s_0)$ nằm chính giữa hai
       giới hạn đó? Hãy so sánh hệ số này với độ chênh lệch giữa các
       giá trị hành động tối ưu $Q^*(s_0, a)$ của bài toán hồ băng.
   :exlabel:`ex_regularized-soft-backup-transplanted`

<!--en:59667d0f-->
1. [extended] **Mô hình phần thưởng mạng nơ-ron.** ● Mô hình khớp tuyến tính `r_hat` để lại
   các cặp không có dữ liệu ở gần mức không, trong khi mô hình phần thưởng mạng nơ-ron
   ngoại suy theo thiên kiến quy nạp của nó. Hãy thay 64 trọng số `w`
   bằng đầu ra của một perceptron đa tầng có hai tầng ẩn gồm 64
   đơn vị ReLU, mỗi cặp trạng thái – hành động ứng với một đầu ra, và đặt hàng của ô đích
   bằng không. Hãy huấn luyện mạng trên cùng `D` và `y` bằng hàm âm log hợp lý Bradley–Terry
   với bộ tối ưu hóa Adam ở tốc độ học $0.01$ trong 2000 bước toàn batch.
    1. Hãy huấn luyện một mô hình nhận đầu vào là mã one-hot của trạng thái và
       hành động, cùng một mô hình nhận đầu vào là hai tọa độ lưới của trạng thái
       đã chuẩn hóa về đoạn $[0, 1]$ ghép với mã one-hot của hành động, mỗi loại chạy trên
       bốn hạt giống. Với từng mô hình, hãy báo cáo sai số RMS trên `core`,
       phần thưởng khớp được của các bước `into` đi vào ô nguy hiểm và lợi tức
       thực của `plan`.
    1. Hãy lặp lại đợt quét trong :numref:`subsec_kl_budget` trên từng hàm phần thưởng khớp được.
       Biểu diễn đầu vào nào cần đến lượng phạt KL? Tính chất nào của đầu vào
       giải thích sự khác biệt đó?
   :exlabel:`ex_regularized-neural-reward-models`

<!--en:3547baff-->
1. **Hệ số góc của đường biên.** ● Đặt $u = 1 / \beta$, đồng thời gọi
   $R(u)$ và $D(u)$ lần lượt là phần thưởng kỳ vọng và
   phân kỳ $D_{\textrm{KL}}(\pi^\star \Vert \pi_{\textrm{ref}})$ của
   nghiệm tối ưu :eqref:`eq_kl_optimum`.
    1. Hãy chứng minh rằng $R(u) = \frac{d}{du} \log Z$ và
       $R'(u) = \textrm{Var}_{\pi^\star}(r)$. Sau đó hãy dùng giá trị tối ưu
       $\beta \log Z$ của mệnh đề để chứng minh rằng
       $D'(u) = u\, \textrm{Var}_{\pi^\star}(r)$.
    1. Hãy kết luận rằng đường biên vạch bởi `front` và `kl_f` có hệ số góc bằng
       $\beta$ tại điểm $\pi^\star$, đồng thời đồng biến và lõm
       bất cứ khi nào $r$ không phải hằng số trên miền giá trị của $\pi_{\textrm{ref}}$.
    1. Hãy chứng minh rằng $\pi^\star$ cũng là nghiệm của bài toán có ràng buộc
       $\max_\pi \mathbb{E}_\pi[r]$ dưới điều kiện
       $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) \leq D(u)$. Hệ số $\beta$ đóng vai trò
       đại lượng nào trong bài toán có ràng buộc này?
    1. Phương pháp chọn mẫu tốt nhất trong $N$ mẫu rút $N$ mẫu độc lập từ
       $\pi_{\textrm{ref}}$ và giữ lại mẫu có phần thưởng cao nhất. Khi
       phần thưởng có phân phối liên tục dưới chính sách tham chiếu, hãy chứng minh
       rằng phân kỳ của phân phối tốt nhất trong $N$ mẫu so với chính sách tham chiếu
       bằng $\log N - (N-1)/N$. Với bài toán bandit năm hành động có `p_ref` và `r` mang các mức
       phần thưởng phân biệt tăng dần, phép chọn tốt nhất trong $N$ mẫu chọn hành động $a$ với
       xác suất $F(a)^N - F(a-1)^N$, trong đó $F(a)$ là tổng xác suất tham chiếu
       của các hành động từ đầu cho tới $a$. Hãy vẽ phần thưởng kỳ vọng theo
       phân kỳ cho $N = 1, \ldots, 16$ cùng với `front` và
       `kl_f`. Đường biểu diễn này tiến sát đường biên tới mức nào, và phân kỳ của nó
       có luôn nằm dưới $\log N - (N-1)/N$ không?
   :exlabel:`ex_regularized-frontier-is-concave`

<!--en:693808f2-->
1. **Điểm tham chiếu di động.** ● Miền tin cậy của :numref:`sec_ppo` đo
   phân kỳ so với nghiệm lặp ngay trước đó. Mục này đã chỉ ra rằng
   cập nhật lý tưởng hóa
   $\pi_{k+1} = \operatorname{argmax}_\pi\ \mathbb{E}_\pi[r] - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k)$
   xuất phát từ $\pi_0 = \pi_{\textrm{ref}}$ hội tụ về nghiệm argmax.
    1. Bây giờ hãy cộng thêm lượng phạt theo tham chiếu cố định của :eqref:`eq_kl_objective` giống như
       quy trình tinh chỉnh kiểu PPO sao cho $\pi_{k+1}$ tối đa hóa
       $$\mathbb{E}_\pi[r] - \beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k).$$
       Hãy chứng minh rằng sai khác một hằng số cộng,
       $$\log \pi_{k+1} = \frac{\beta \log \pi_{\textrm{ref}} + \tilde{\beta} \log \pi_k + r}{\beta + \tilde{\beta}},$$
       và tìm giới hạn của $\pi_k$. Hệ số nào quyết định giới hạn đó?
       Dãy lặp tiến về giới hạn nhanh tới mức nào?
    1. Hãy chứng minh rằng công thức truy hồi ở câu (a) trùng với bước cập nhật của `solve_kl` với một
       kích thước bước phù hợp, và hãy biểu diễn kích thước bước đó qua $\beta$ và
       $\tilde{\beta}$. Những kích thước bước hội tụ nào của
       `solve_kl` không thể diễn giải như một miền tin cậy?
   :exlabel:`ex_regularized-moving-reference`

<!--en:e63cf181-->
1. [code] **Lượng phạt KL xuôi.** ● :numref:`subsec_kl_direction` đối chiếu
   phân kỳ ngược của :eqref:`eq_kl_objective` với phân kỳ xuôi.
   Hãy thay lượng phạt bằng phân kỳ xuôi:
   $$\max_\pi\ \mathbb{E}_{a \sim \pi}\big[r(a)\big] - \beta\, D_{\textrm{KL}}\big(\pi_{\textrm{ref}} \Vert \pi\big).$$
    1. Hãy đưa vào nhân tử Lagrange $m$ cho ràng buộc
       $\sum_a \pi(a) = 1$ và chứng minh rằng nghiệm tối ưu có dạng
       $\pi(a) = \beta\, \pi_{\textrm{ref}}(a) / (m - r(a))$, trong đó
       $m > \max_a r(a)$ là giá trị duy nhất làm cho tổng các
       xác suất này bằng 1.
    1. Gọi $\Delta(a) = \max_{a'} r(a') - r(a) > 0$ là khoảng cách thiếu hụt phần thưởng của một
       hành động dưới tối ưu $a$. Khi $\beta \to 0$, tỷ số
       $\pi(a) / \pi_{\textrm{ref}}(a)$ tiến về không nhanh như thế nào dưới lượng phạt xuôi và
       nhanh như thế nào dưới lượng phạt ngược?
    1. Với bài toán bandit năm hành động có `p_ref` và `r`, hãy tính nghiệm tối ưu xuôi
       bằng phương pháp chia đôi trên $m$. Với mỗi loại lượng phạt, hãy tìm $\beta$ mà tại đó
       phần thưởng kỳ vọng của nghiệm tối ưu bằng $2.9$, rồi so sánh hai nghiệm tối ưu
       trên từng hành động. Những hành động nào nhận xác suất cao hơn dưới
       lượng phạt xuôi, và kết quả này khớp với
       :numref:`subsec_kl_direction` như thế nào?
   :exlabel:`ex_regularized-forward-kl-penalty`

<!--en:0f5b6bb5-->
[Thảo luận](https://d2l.discourse.group/t/36803)

<!--en:60efa131-->
Tối ưu hóa chính sách có điều chuẩn KL và khai thác sai lệch phần thưởng<br>**thị hiếu Bradley–Terry · tính bất biến với định hình thế năng · định luật của Goodhart · nghiệm tối ưu nghiêng hàm mũ · lặp giá trị mềm**

<!--en:62e11ffe-->
::: {.slide title="Khi phần thưởng phải học từ các phép so sánh"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:c9a7dd85-->
- **Quy trình RLHF:** Thu thập quỹ đạo từ chính sách tham chiếu $\pi_{\textrm{ref}}$, khớp mô hình phần thưởng $\hat{r}$ trên các so sánh cặp của con người $\tau \succ \tau'$ rồi tối ưu hóa chính sách theo $\hat{r}$.

<!--en:000286a9-->
- **Khai thác sai lệch phần thưởng (định luật của Goodhart):** Vì $\hat{r}$ chỉ chính xác trên miền giá trị của $\pi_{\textrm{ref}}$, một chính sách không điều chuẩn sẽ khai thác các điểm mù ngoài miền giá trị trừ khi được neo giữ bởi $-\beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$.

<!--en:0a23d353-->
::: {.slide title="Bài toán chuẩn thế giới lưới 4x4 với phần thưởng thực ẩn đi"}

<!--en:1d93fbaf-->
[Bài toán chuẩn thực nghiệm]{.kicker}

<!--en:92ce2519-->
- Để kiểm tra việc học và khai thác phần thưởng đối chiếu với chân lý gốc, ta dựng một thế giới lưới tất định cỡ $4 \times 4$ ($\gamma = 0.95$) từ trạng thái đầu $0$ (S) tới đích hấp thụ $15$ (G, $+1.0$):
  - Bước thông thường có giá trị $-0.04$; bước vào hai **ô nguy hiểm** ($5$ và $6$) phải chịu **$-1.50$**.

<!--en:6a599203-->
- Chính sách tham chiếu $\pi_{\textrm{ref}}(a \mid s) \propto \exp(Q^*(s, a)/0.25)$ đủ năng lực nhưng còn lưỡng lự: nó né làn nguy hiểm ($p \approx e^{-6}$), chỉ ghé các lối vào ô nguy hiểm trong $2$–$4$ trên $1{,}000$ quỹ đạo.

<!--en:0ba5d7c3-->
::: {.slide title="Khớp mô hình phần thưởng qua hồi quy Bradley–Terry"}

<!--en:fe8f9b16-->
[Học từ thị hiếu]{.kicker}

<!--en:0029343d-->
- **Tính tuyến tính theo số lượt ghé thăm có chiết khấu:** Với $c_{s,a}(\tau) = \sum_{t:(s_t,a_t)=(s,a)} \gamma^t$, lợi tức quỹ đạo là $r(\tau) = \mathbf{c}(\tau)^\top \mathbf{r}$.

<!--en:d66b1b22-->
- **Hồi quy logistic:** Khớp $\hat{\mathbf{r}}$ trên $6{,}000$ phép so sánh chính là hồi quy logistic có điều chuẩn $L_2$ ($\lambda_{\textrm{wd}} = 0.02$) trên hiệu số lượt ghé thăm $\mathbf{c}(\tau) - \mathbf{c}(\tau')$.

<!--en:b1640cab-->
::: {.slide title="Nơi phần thưởng khớp được chính xác và nơi nó thất bại"}

<!--en:39eac7ed-->
[Độ phủ miền dữ liệu]{.kicker}

<!--en:c76fc4fb-->
Kiểm tra phần thưởng khớp được $\hat{r}$ trên cả 64 cặp trạng thái – hành động cho thấy ranh giới sắc nét giữa vùng giàu mẫu và vùng thưa dữ liệu:

<!--en:87bb6358-->
**Điểm mù dữ liệu thưa:** Vì các bước đi vào hai ô nguy hiểm ($5$ và $6$) chỉ xuất hiện trong $2$–$4$ trên $1{,}000$ lượt tương tác, suy giảm trọng số giữ phần thưởng khớp được của chúng gần **$0.00$** thay vì chi phí thực **$-1.50$**.

<!--en:63dd8438-->
::: {.slide title="Vì sao phép so sánh không nhìn thấy định hình phần thưởng thế năng"}

<!--en:0eddf6f1-->
[Tính nhận dạng được và định hình]{.kicker}

<!--en:74c5a004-->
Vì sao sai số RMS trên 46 cặp `core` được ghé thăm nhiều lại bằng $0.193$ trong khi chi phí bước thông thường chỉ là $0.04$?

<!--en:4698005e-->
- **Tính bất biến với định hình thế năng:** Cộng thêm $\gamma \Phi(s') - \Phi(s)$ (với $\Phi(\textrm{goal}) = 0$) sẽ triệt tiêu dây chuyền dọc theo mọi quỹ đạo tới đích xuất phát từ $s_0$, làm dịch chuyển mọi lợi tức $r(\tau)$ đi cùng một hằng số $-\Phi(s_0)$.

<!--en:deeb709f-->
- Trong mọi phép so sánh $r(\tau) - r(\tau')$, độ dịch hằng số $-\Phi(s_0)$ triệt tiêu hoàn toàn, nên thị hiếu theo cặp chỉ nhận dạng được $r$ sai khác một hàm thế năng $\Phi$:

<!--en:d56ea940-->
- Suy giảm trọng số chọn nghiệm đại diện có chuẩn nhỏ nhất ($\Phi(0) \approx 0.78$), định giá bước thông thường ở mức $\approx -0.08$ khiến các bước vào ô nguy hiểm chưa được đo ($\hat{r} \approx 0$) trông *rẻ hơn* cả bước đi bình thường.

<!--en:6f9406e3-->
::: {.slide title="Khai thác sai lệch phần thưởng trong thực tế: bước xuyên qua ô nguy hiểm"}

<!--en:b1153ea4-->
[Định luật của Goodhart]{.kicker}

<!--en:1ba78b97-->
Khi chạy lặp giá trị chính xác (`plan`) trên phần thưởng khớp được $\hat{r}$ rồi đánh giá chính sách tất định thu được dưới cả $\hat{r}$ lẫn phần thưởng thực ẩn đi $r^*$:

<!--en:00918c00-->
- **Khai thác điểm mù:** Dưới $\hat{r}$, đường đi ngắn nhất $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$ xuyên thẳng qua cả hai ô nguy hiểm đạt điểm $-0.03$ (vượt mức $-0.24$ của đường tối ưu thực), nhưng lại nhận kết quả thảm hại **$-2.11$** dưới $r^*$.

<!--en:0c50eab9-->
- Trên 24 tập dữ liệu thị hiếu độc lập, lập kế hoạch trên $\hat{r}$ đi xuyên qua ô nguy hiểm ở 19 tập và đi lặp vô hạn ở 4 tập.

<!--en:0ea9374f-->
::: {.slide title="Hàm mục tiêu điều chuẩn KL cho một quyết định"}

<!--en:1eacb2e4-->
[Điều chuẩn KL]{.kicker}

<!--en:7df0ddae-->
- **Nghiệm tối ưu nghiêng hàm mũ:** Với mọi $\beta > 0$, $\pi^\star(a) = \frac{1}{Z}\,\pi_{\textrm{ref}}(a)\,e^{r(a)/\beta}$ với hàm tổng phân hoạch $Z = \sum_{a'} \pi_{\textrm{ref}}(a')\,e^{r(a')/\beta}$.

<!--en:046f5163-->
- **Giá trị tối ưu chính xác:** Theo bất đẳng thức của Gibbs, mọi chính sách $\pi$ đều đạt giá trị mục tiêu $\beta \log Z - \beta D_{\textrm{KL}}(\pi \Vert \pi^\star) \le \beta \log Z$.

<!--en:a321ffd1-->
::: {.slide title="Minh họa phép nghiêng hàm mũ qua các mức nhiệt độ"}

<!--en:31c05391-->
[Hình học của phép nghiêng]{.kicker}

<!--en:b4fd3b32-->
- Chính sách tối ưu $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$ **đánh trọng số lại** phân phối tham chiếu thay vì chỉ xếp hạng hành động theo phần thưởng:
  - **Bảo toàn miền giá trị:** Mọi hành động có $\pi_{\textrm{ref}}(a) = 0$ đều giữ $\pi^\star(a) = 0$ bất kể $r(a)$.
  - **Độ nghiêng nhẹ ($\beta = 2$):** Chỗ trũng của $\pi_{\textrm{ref}}$ tại $a_2$ vẫn tồn tại trong $\pi^\star$ ($D_{\textrm{KL}} = 0.15\text{ nats}$).
  - **Độ nghiêng mạnh ($\beta = 0.2$):** Khối lượng xác suất tập trung vào hành động có phần thưởng cao nhất $a_5$ ($D_{\textrm{KL}} = 1.84\text{ nats}$).

<!--en:b2c31340-->
::: {.slide title="Kiểm chứng số đối chiếu với tăng gradient mũ hóa"}

<!--en:7433f6af-->
[Kiểm chứng]{.kicker}

<!--en:abb9a2c7-->
Chạy thuật toán lặp tăng gradient mũ hóa $\pi \leftarrow \pi \odot \exp\big(\eta(r - \beta \log(\pi/\pi_{\textrm{ref}}))\big)$ xác nhận nghiệm dạng đóng $\pi^\star$ và giá trị log tổng phân hoạch $\beta \log Z$ tới độ chính xác máy:

<!--en:fcf3c642-->
::: {.slide title="Bốn hệ quả cấu trúc của nghiệm dạng đóng"}

<!--en:53d05ada-->
[Các tính chất thống nhất]{.kicker}

<!--en:1620a229-->
| Tính chất / giới hạn | Dạng chuyên biệt toán học của $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ | Ý nghĩa đối với học tăng cường |

<!--en:cf62aa33-->
| **1. Giới hạn không điều chuẩn ($\beta \to 0$)** | Tập trung vào $\operatorname{argmax}_{a \in \textrm{supp}(\pi_{\textrm{ref}})} r(a)$ | Khi không có lượng phạt, chính sách tối ưu mang tính tất định |

<!--en:728a8b23-->
| **2. Lượng phạt nặng ($\beta \to \infty$)** | $\pi^\star(a) \to \pi_{\textrm{ref}}(a)$ với $D_{\textrm{KL}} \to 0$ | $\beta$ nội suy trơn từ $\pi_{\textrm{ref}}$ sang nghiệm argmax tham lam |

<!--en:4117a45c-->
| **3. Tham chiếu đều ($\pi_{\textrm{ref}} = 1/|\mathcal{A}|$)** | $-D_{\textrm{KL}}(\pi \Vert \textrm{unif}) = H(\pi) - \log |\mathcal{A}| \implies \pi^\star = \textrm{softmax}(r/\beta)$ | Học tăng cường cực đại hóa entropy (§{sec_sac} SAC) và khám phá Boltzmann |

<!--en:469539a3-->
| **4. Dạng biến phân Bayes** | Tiên nghiệm $\pi_{\textrm{ref}}(a) \times$ hợp lý $e^{r(a)/\beta} / Z = \textrm{Posterior } \pi^\star(a)$ | Điều khiển như suy luận và tối ưu hóa thị hiếu trực tiếp (§{sec_rl_sequences}) |

<!--en:4bb0eb0d-->
::: {.slide title="Đường biên lõm phần thưởng – phân kỳ"}

<!--en:d58e6851-->
[Đường biên Pareto]{.kicker}

<!--en:f31ba800-->
- Quét $\beta$ từ $10^{1.5}$ xuống $10^{-1.5}$ vạch ra **đường biên phần thưởng – phân kỳ**: mức phần thưởng kỳ vọng tối đa đạt được ứng với từng ngân sách KL $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$.

<!--en:ca92b4a5-->
- Đường biên đồng biến ngặt và lõm với hệ số góc $\beta$, kết thúc tại $\log(1/\pi_{\textrm{ref}}(a^*)) = \log(1/0.15) = 1.90\text{ nats}$.

<!--en:1f231e5f-->
- **Lấy mẫu tốt nhất trong $N$ mẫu:** Rút $N$ mẫu từ $\pi_{\textrm{ref}}$ rồi giữ lại mẫu có điểm cao nhất cũng đi dọc theo cùng trục này với $D_{\textrm{KL}} \le \log N - (N-1)/N$ ($\approx 1.83\text{ nats}$ tại $N=16$).

<!--en:cec7dca3-->
::: {.slide title="Miền tin cậy so với lượng phạt tham chiếu cố định và chiều của KL"}

<!--en:55980d3b-->
[Những điểm phân biệt cốt lõi]{.kicker}

<!--en:efb1c591-->
- **Miền tin cậy di động (§{sec_ppo}) so với lượng phạt cố định (§{sec_regularized}):** Phạt phân kỳ so với *nghiệm lặp trước đó* $\pi_k$ tích lũy dần độ nghiêng $\pi_k(a) \propto \pi_{\textrm{ref}}(a) e^{k\,r(a)/\tilde{\beta}}$ và vẫn hội tụ về argmax tham lam; chỉ $\pi_{\textrm{ref}}$ **đóng băng** mới làm đổi đích đến.

<!--en:053aa4f3-->
- **KL ngược so với KL xuôi:** KL ngược $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ triệt tiêu các hành động kém theo hàm mũ ($\propto e^{-\Delta(a)/\beta}$), trong khi KL xuôi giữ lại một mức sàn tuyến tính ($\approx \beta / \Delta(a)$).

<!--en:dda07cdb-->
::: {.slide title="Quyết định nhiều bước: vì sao phải nghiêng theo giá trị mềm?"}

<!--en:77a6a3fc-->
[Từ bandit sang MDP]{.kicker}

<!--en:1d675221-->
Trong một MDP tuần tự mà lượng phạt $-\beta D_{\textrm{KL}}(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t))$ được tính ở mọi bước, trạng thái kế tiếp $s'$ đáng giá bao nhiêu?

<!--en:56269d08-->
- **Minh họa hai bước:** Giả sử quyết định 5 hành động tại $\beta = 2$ là bước cuối: hành động tốt nhất trả $r_{\max} = 3.0$, nhưng chính sách tối ưu có phạt tại đó chỉ thu về giá trị mềm $V_{\textrm{next}} = \beta \log Z = 1.44$.

<!--en:dc6d0d97-->
- Lùi lại một bước trước đó, tác nhân chọn giữa việc bước vào trạng thái kia ($r=0$) hoặc dừng lại ($r=2$):

<!--en:26beb1ea-->
- **Điểm cốt lõi:** Nghiêng quyết định đầu theo cực đại cứng $3.0$ khiến tác nhân đi vào nhánh đó quá nhiều và đánh mất giá trị mục tiêu ($1.592 < 1.740$). Mỗi bước phải nghiêng theo **giá trị mềm** $\beta \log Z$ đã tính gộp toàn bộ phần thưởng tương lai *lẫn* lượng phạt KL tương lai.

<!--en:82061e68-->
::: {.slide title="Lặp giá trị mềm trong quá trình quyết định Markov"}

<!--en:63e30298-->
[Phép cập nhật ngược Bellman mềm]{.kicker}

<!--en:9a4ac249-->
Nghiệm dạng đóng tại mỗi trạng thái thay cực đại cứng $\max_a$ của lặp giá trị bằng hàm **log-tổng-mũ** có trọng số tham chiếu:

<!--en:c9412cea-->
Vì $m_\beta(Q) = \beta \log \sum_a \pi_{\textrm{ref}}(a) e^{Q(a)/\beta}$ đơn điệu và đồng biến tịnh tiến ($m_\beta(Q + c) = m_\beta(Q) + c$), toán tử Bellman mềm là một **phép co hệ số $\gamma$** theo chuẩn $\|\cdot\|_\infty$ với mọi $\beta > 0$.

<!--en:01fdfcc2-->
::: {.slide title="Lợi tức thực so với lợi tức khớp qua các mức ngân sách KL"}

<!--en:def8f603-->
[Đường cong tối ưu hóa quá mức]{.kicker}

<!--en:eeb397a5-->
- Giải `soft_v` trên phần thưởng khớp $\hat{r}$ qua 36 mức nhiệt độ $\beta \in [10^{-2.5}, 10^1]$ vạch ra **đường cong tối ưu hóa quá mức trong RLHF** kinh điển (Gao và cộng sự, 2023):
  - **Lợi tức khớp (màu cam):** tăng đơn điệu khi $\beta$ giảm và KL quỹ đạo tăng.
  - **Lợi tức thực (màu xanh):** leo từ $-0.12$ ($\pi_{\textrm{ref}}$) lên đỉnh **$+0.53$ tại $3.7\text{ nats}$** (sát $V^* = +0.59$), rồi lao dốc xuống **$-1.83$** khi chính sách đi vào làn nguy hiểm chưa được đo đạc.

<!--en:90573b49-->
::: {.slide title="Kiểm tra khái niệm: định hình, ngưỡng và chọn mẫu tốt nhất trong N mẫu"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:d1855d6f-->
Hãy giải ba câu hỏi dưới đây từ lý thuyết của mục này:

<!--en:6a85c1aa-->
1. **Tính bất biến với mức cơ sở theo prompt:** Trong bài toán học thị hiếu cho LLM, vì sao việc thay $r(x, y)$ bằng $r(x, y) + f(x)$ với hàm $f(x)$ bất kỳ theo prompt lại giữ nguyên hoàn toàn cả hàm hợp lý Bradley–Terry lẫn chính sách nghiêng $\pi^\star(y \mid x)$?

<!--en:9dc8b00d-->
2. **Ngưỡng kẽ hở:** Trên một prompt $x$, chính sách tham chiếu ưu tiên câu trả lời bình thường hơn câu trả lời "nước đôi" với tỷ số log-odds bằng $4$ ($\pi_{\textrm{ref}}(\textrm{hedge})/\pi_{\textrm{ref}}(\textrm{normal}) = e^{-4}$), nhưng một mô hình phần thưởng khiếm khuyết lại cộng thêm $+1$ phần thưởng cho câu nước đôi. Với giá trị $\beta$ nào thì $\pi^\star$ vẫn ưu tiên câu trả lời bình thường?

<!--en:2d312fd4-->
3. **Chọn $\beta$:** Vì sao một thuật toán tối ưu hóa $\hat{r}(s,a) - \beta D_{\textrm{KL}}$ không bao giờ phát hiện được đỉnh của lợi tức thực nếu chỉ nhìn vào các chỉ số huấn luyện nội tại của nó?

<!--en:557b98b6-->
**Đáp án:**

<!--en:b59d0328-->
1. Cả hai câu trả lời trong một phép so sánh đều chung một prompt $x$, nên $f(x)$ tự triệt tiêu trong hiệu $r(x,y) - r(x,y')$; còn trong $\pi^\star(y \mid x)$, thừa số $e^{f(x)/\beta}$ được đặt nhân tử chung rồi rút gọn vào hàm tổng phân hoạch $Z(x)$.

<!--en:11c99464-->
2. Tỷ số cược sau khi nghiêng là $e^{-4} e^{1/\beta} < 1 \iff 1/\beta < 4 \iff \mathbf{\beta > 0.25}$.

<!--en:4c3f9ad7-->
3. Lợi tức khớp $\hat{J}(\pi_\beta)$ được đảm bảo về mặt toán học là luôn tăng đơn điệu khi $\beta$ giảm; muốn phát hiện đỉnh thực sự cần một bộ đánh giá hoặc bộ kiểm tra độc lập giữ riêng ngoài tập huấn luyện.

<!--en:a33515aa-->
::: {.slide title="Tóm tắt: điều chuẩn KL và tối ưu hóa theo thị hiếu"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:262c078a-->
| Khái niệm / thành phần | Biểu thức toán học | Vai trò chính và hành vi thực tế |

<!--en:617e5225-->
| **Mô hình Bradley–Terry** | $P(\tau \succ \tau') = \sigma(r(\tau) - r(\tau'))$ | Khớp phần thưởng $\hat{r}$ từ các so sánh cặp sai khác phép định hình thế năng $\Phi$ |

<!--en:7968d417-->
| **Khai thác sai lệch phần thưởng** | $\operatorname{argmax}_\pi J_{\hat{r}}(\pi)$ | Khai thác các cặp trạng thái – hành động ít dữ liệu nơi $\hat{r}$ không đo được chi phí phạt |

<!--en:d81e9729-->
| **Nghiệm tối ưu nghiêng ($\pi^\star$)** | $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ | Nghiệm cực đại chính xác của $\mathbb{E}_\pi[r] - \beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ với giá trị $\beta \log Z$ |

<!--en:e877f9c3-->
| **Cập nhật ngược Bellman mềm** | $V_\beta(s) = \beta \log \sum_a \pi_{\textrm{ref}}(a \mid s) e^{Q_\beta(s,a)/\beta}$ | Phép co hệ số $\gamma$ mở rộng điều chuẩn KL sang các MDP tuần tự nhiều bước |

<!--en:14f63fd9-->
| **Đánh đổi ngân sách KL** | $\beta$ vừa phải ($3.7\text{ nats}$ trên thế giới lưới) | Thu được mức cải thiện thực ($+0.53$) trước khi sụp đổ ngoài phân phối ($-1.83$) |
