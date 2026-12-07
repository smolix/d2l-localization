<!--en:9ab3c867-->
# Quy hoạch động

<!--en:730c0ea3-->
Mục trước đã biểu diễn mặt hồ đóng băng thành hai mảng số cùng một hệ số chiết khấu và để ngỏ một câu hỏi. Tại ô 9, *xuống* là lệnh điều khiển duy nhất không bao giờ làm tác nhân trượt lọt xuống hố băng sát bên cạnh, nhưng đổi lại nó làm tác nhân trượt ngang mất hai trên ba số lần. Sự an toàn ấy liệu có đáng đánh đổi những nước đi bị mất hay không? Trên mặt băng êm thì chẳng có gì phải đắn đo: lộ trình ngắn nhất về đích tốn sáu nước đi và cứ bám thẳng lộ trình đó là tối ưu. Thế nhưng trên mặt băng trơn, lộ trình ngắn nhất chạy sát mép các hố băng, nên một lệnh điều khiển giúp tiến gần đích thêm một ô hoàn toàn có thể chấm dứt luôn lượt chơi chỉ sau một cú trượt. Không thể nhìn vào riêng ô kế tiếp mà phán xét lệnh nào tốt nhất được: điều đó phụ thuộc vào lượng phần thưởng mà tác nhân vẫn còn kỳ vọng thu về từ tất cả các ô nó có thể đáp xuống nếu tiếp tục hành động khôn ngoan từ đó trở đi.

<!--en:c7da81f1-->
Richard Bellman đã nghiên cứu những bài toán quyết định đa giai đoạn như vậy vào những năm năm mươi của thế kỷ hai mươi và phát hiện ra rằng điểm số ấy – tức *giá trị* (value) của một trạng thái – thỏa mãn một phương trình cục bộ :cite:`BellmanDPBook`. Giá trị của mỗi ô bằng phần thưởng của một nước đi cộng với giá trị có chiết khấu của ô mà nước đi đó dẫn tới lấy trung bình qua các hướng trượt. Dù hàm giá trị được định nghĩa bởi toàn bộ tương lai vô hạn, mỗi giá trị lại chỉ ràng buộc trực tiếp với giá trị của các ô lân cận ngay sát nó, nên tất cả có thể được tính đồng thời bằng cách lặp đi lặp lại phép nhìn trước một bước. Bellman đặt tên cho phương pháp này là *quy hoạch động* (dynamic programming). Nghiệm của nó chính là đáp án chính xác tuyệt đối mà các phương pháp học ở những mục sau nỗ lực tiệm cận, và trên các bài toán quy mô nhỏ nó đóng vai trò thước đo chuẩn mực để kiểm định các phương pháp học đó.

<!--en:a05bff06-->
Mục này định nghĩa hàm giá trị cho một chính sách cố định cũng như cho chính sách tốt nhất, suy ra hệ phương trình Bellman và chứng minh rằng việc lặp lại phép nhìn trước chắc chắn hội tụ kèm quy tắc dừng có bảo chứng sai số. Trên mặt hồ băng trơn, chính sách mà quy hoạch động tìm ra về tới đích thường xuyên gấp khoảng mười sáu lần so với lộ trình ngắn nhất, thậm chí tại bốn ô trên lưới nó còn chủ động quay lưng bước ra xa đích; ta sẽ tính tường minh lý do vì sao. Cuối mục, ta quay lại khoản thưởng phụ tiến gần đích của mục trước và tính chính xác xem khoản thưởng ấy làm biến dạng chính sách tối ưu ra sao. Mọi phép tính tại đây đều đọc trực tiếp bảng chuyển tiếp đã biết $P$.

<!--en:63c44335-->
## Hàm giá trị và phương trình Bellman

<!--en:d1ffe34a-->
### Chính sách và hàm giá trị

<!--en:960b970d-->
:numref:`sec_mdp` gọi bất kỳ quy tắc chọn hành động nào là một chính sách. Tổng quát, một *chính sách* $\pi(a \mid s)$ là một phân phối xác suất có điều kiện trên tập hành động $a \in \mathcal{A}$ khi biết trạng thái $s \in \mathcal{S}$: chẳng hạn tại một ô nào đó trên mặt hồ, xác suất của bốn lệnh *trái*, *xuống*, *phải* và *lên* có thể là $(0.4, 0.2, 0.1, 0.3)$. Ta viết $\pi(\cdot \mid s)$ cho toàn bộ phân phối hành động tại trạng thái $s$. Một chính sách *tất định* (deterministic) dồn toàn bộ xác suất vào duy nhất một hành động, được viết gọn là $\pi(s)$.

<!--en:e6a57176-->
Cố định một chính sách. Tác nhân khởi hành từ $s_0$ lần lượt rút $a_t \sim \pi(\cdot \mid s_t)$, chuyển sang $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ và thu về lợi tức có chiết khấu $\sum_t \gamma^t r(s_t, a_t)$ của :numref:`sec_mdp`. Các lượt chạy khác nhau sinh ra các quỹ đạo ngẫu nhiên khác nhau, nên ta chấm điểm trạng thái xuất phát bằng lợi tức trung bình:

<!--en:32a62b72-->
Đây là *hàm giá trị* (value function) của chính sách $\pi$. Vì trạng thái xuất phát có thể chọn tùy ý nên $V^\pi$ gán một con số cho mọi trạng thái: lượng phần thưởng chiết khấu mà tác nhân đi theo $\pi$ kể từ trạng thái đó có thể kỳ vọng thu được. Trên mặt hồ, phần thưởng duy nhất xuất hiện ở bước tiến vào ô đích, nên $V^\pi(s)$ chính là xác suất đi tới đích từ $s$ với mỗi hành trình thành công được nhân trọng số $\gamma^t$ ứng với chỉ số bước $t$ chạm đích.

<!--en:1acd58c0-->
Câu hỏi tại ô 9 đòi hỏi so sánh từng lệnh điều khiển riêng rẽ trong khi $V^\pi$ đã lấy trung bình gộp qua các lệnh. *Giá trị hành động* (action value) ghim cố định hành động đầu tiên rồi mới đi theo chính sách từ bước kế tiếp trở đi:

<!--en:c32989e7-->
Tổng bên trong bắt đầu từ $t = 1$ bởi phần thưởng đầu tiên đã được ấn định bởi $a_0$: thực hiện hành động chỉ định trong một bước đầu rồi tuân theo chính sách mãi mãi về sau. Lấy trung bình giá trị hành động theo chính hành động đầu tiên do chính sách chọn sẽ khôi phục lại hàm giá trị trạng thái:

<!--en:975432be-->
Như vậy $V^\pi(s)$ là trung bình có trọng số của các con số $Q^\pi(s, \cdot)$ nên không bao giờ vượt quá giá trị lớn nhất trong số chúng: $\max_a Q^\pi(s, a) \geq V^\pi(s)$, và dấu bằng chỉ xảy ra khi chính sách dồn toàn bộ xác suất vào những hành động đạt cực đại. Mọi bước cải thiện chính sách trong mục này đều bắt nguồn từ bất đẳng thức trên.

<!--en:75970310-->
### Dạng kỳ vọng

<!--en:7b600de9-->
Các hàm giá trị được định nghĩa bằng tổng vô hạn, nhưng tính chất Markov ràng buộc gọn mỗi giá trị với các trạng thái lân cận. Hãy tách một quỹ đạo ngay sau bước chuyển tiếp đầu tiên của nó. Phần đầu chứa hành động $a_0$, phần thưởng $r(s_0, a_0)$ và trạng thái kế tiếp $s_1$; phần còn lại là một quỹ đạo mới khởi hành từ $s_1$. Theo tính chất Markov, lợi tức kỳ vọng của phần còn lại chỉ phụ thuộc vào quá khứ thông qua $s_1$ và bằng đúng $V^\pi(s_1)$. Do đó, giá trị tại $s_0$ bằng phần thưởng tức thời kỳ vọng cộng với giá trị kỳ vọng có chiết khấu của trạng thái kế tiếp:

<!--en:49fd169b-->
Kỳ vọng vòng ngoài lấy trung bình theo lựa chọn hành động $a_0$ của chính sách; kỳ vọng vòng trong lấy trung bình theo trạng thái kế tiếp $s_1$ của môi trường khi đã biết hành động đó. Đối với không gian trạng thái và hành động hữu hạn, các phép lấy kỳ vọng viết thành tổng hữu hạn:

<!--en:18d825df-->
Lấy điều kiện cố định thêm hành động đầu tiên cho ta phương trình tương ứng của hàm giá trị hành động:

<!--en:2db2357b-->
Hai phương trình trên được gọi là *hệ phương trình kỳ vọng Bellman* (Bellman expectation equations). Với một chính sách cố định, biểu thức trong :eqref:`eq_dynamic_programming_val` là một hệ gồm $|\mathcal{S}|$ phương trình tuyến tính theo $|\mathcal{S}|$ ẩn số $V^\pi(s)$: tầm thời gian vô hạn đã tan biến gọn vào cấu trúc đệ quy.

<!--en:a2ff5392-->
Xét thử một ô trên mặt hồ để thấy rõ bản chất của hệ phương trình này. Lấy một chính sách ra lệnh đi *xuống* tại ô 14 nằm sát cạnh ô đích. Hướng *xuống* va vào bức tường đáy giữ tác nhân đứng lại ở ô 14, còn hai hướng trượt ngang đưa nó sang trái về ô 13 hoặc sang phải lọt vào ô đích nhận thưởng bằng một. Mỗi kết cục có xác suất $1/3$, và ô đích là trạng thái kết thúc có giá trị bằng không, nên phương trình trong :eqref:`eq_dynamic_programming_val` viết tại ô 14 có dạng

<!--en:b6e924d6-->
Ẩn số $V^\pi(14)$ xuất hiện ở cả hai vế vì cú trượt va tường có thể giữ tác nhân ở nguyên vị trí cũ, đồng thời $V^\pi(13)$ lại phụ thuộc vào các ô lân cận của chính nó mà trong đó có cả ô 14. Trên một cây trò chơi không có chu trình, ta có thể điền giá trị lần lượt từng nút một từ các nút lá ngược về gốc. Thế nhưng mặt hồ băng trơn chứa đầy các vòng lặp nên các phương trình của nó bắt buộc phải được giải đồng thời: hoặc giải trực tiếp như một hệ đại số tuyến tính, hoặc xuất phát từ một vector dự đoán ban đầu rồi áp dụng vế phải lặp đi lặp lại. Cả hai cách giải đều sẽ xuất hiện ngay dưới đây.

<!--en:8af570d1-->
Mọi vế phải ở trên đều tính chung một biểu thức trong ngoặc cho từng cặp trạng thái–hành động: phần thưởng tức thời cộng với giá trị kỳ vọng có chiết khấu của trạng thái kế tiếp. Phép nhìn trước một bước này được gọi là *phép cập nhật ngược* (backup) vì nó tải giá trị từ các trạng thái kế tiếp truyền ngược về trạng thái hiện tại. Trên các mảng của `TabularMDP` từ :numref:`sec_mdp`, toàn bộ phép cập nhật ngược cho mọi cặp trạng thái–hành động gói gọn trong một phép nhân ma trận duy nhất co trục cuối cùng của `P[s, a, s']` với vector giá trị `V`. Ta bổ sung thao tác này vào lớp dưới dạng phương thức `backup` trả về mảng các giá trị trong ngoặc đánh chỉ số theo $(s, a)$:

<!--en:2e4fbddf-->
### Phương trình tối ưu

<!--en:3d871996-->
Một chính sách *tối ưu* (optimal) cực đại hóa hàm giá trị. Về mặt nguyên lý, chính sách tốt nhất có thể phụ thuộc vào trạng thái xuất phát, phải nhìn lại toàn bộ lịch sử của lượt chơi hoặc phải gieo xúc xắc ngẫu nhiên. Tuy nhiên, đối với một MDP hữu hạn có chiết khấu thì không cần tới bất kỳ sự phức tạp nào trong số đó như :numref:`sec_mdp` đã khẳng định:

<!--en:36afc271-->
**Mệnh đề (sự tồn tại chính sách tối ưu đồng đều).** *Trong một MDP hữu hạn với hệ số chiết khấu $0 \leq \gamma < 1$, luôn tồn tại một chính sách dừng và tất định $\pi^*$ đạt tối ưu tại mọi trạng thái cùng một lúc: $V^{\pi^*}(s) \geq V^\pi(s)$ với mọi $s \in \mathcal{S}$ và mọi chính sách $\pi$, bao gồm cả các chính sách ngẫu nhiên và các chính sách phụ thuộc lịch sử* :cite:`Puterman.1994`.

<!--en:e865eeec-->
Giá trị của một chính sách phụ thuộc lịch sử vẫn được định nghĩa bằng cùng công thức lợi tức kỳ vọng đó. Ta viết gọn $V^* \equiv V^{\pi^*}$ và $Q^* \equiv Q^{\pi^*}$, rồi đặt câu hỏi $V^*$ thỏa mãn phương trình nào. Hai phép so sánh lập tức cho ra câu trả lời. Thứ nhất, phương trình kỳ vọng của $\pi^*$ cho biết $V^*(s)$ bằng biểu thức trong ngoặc $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^*(s')$ ứng với hành động $a = \pi^*(s)$, nên $V^*(s)$ không thể vượt quá giá trị lớn nhất trong các biểu thức ngoặc. Thứ hai, xét một chính sách thực hiện hành động $a$ bất kỳ tại $s$ ở bước đầu tiên rồi theo sát $\pi^*$ từ đó về sau thì giá trị của nó bằng đúng biểu thức ngoặc của $a$; theo mệnh đề trên không chính sách nào vượt qua được $\pi^*$, nên không biểu thức ngoặc nào lớn hơn $V^*(s)$. Kết hợp hai chiều bất đẳng thức, $V^*(s)$ bằng đúng giá trị lớn nhất của các biểu thức ngoặc:

<!--en:6dd0deb2-->
Đây là *phương trình tối ưu Bellman* (Bellman optimality equation) :cite:`BellmanDPPaper,BellmanDPBook`. Phát biểu bằng lời, giá trị của một trạng thái dưới lối chơi tối ưu bằng giá trị của nước đi đầu tiên tốt nhất cộng tiếp với lối chơi tối ưu từ bất kỳ vị trí nào mà nước đi đó dẫn tới. Khác với dạng kỳ vọng, phương trình tối ưu không nhắc tới bất kỳ chính sách nào: nó là phương trình tự thân theo bảng ẩn số $V^*$ và mang tính phi tuyến do chứa toán tử lấy cực đại. Phép so sánh thứ nhất cũng chỉ ra rằng hành động $\pi^*(s)$ chính là phần tử đạt cực đại. Bởi vậy, một khi đã biết $V^*$, ta tìm được ngay hành động tối ưu chỉ bằng một bước nhìn trước với mô hình:

<!--en:d7ccc7ef-->
Phiên bản giá trị hành động của :eqref:`eq_bellman_optimality` suy ra trực tiếp bằng cách thế $V^*(s') = \max_{a'} Q^*(s', a')$ vào biểu thức trong ngoặc:

<!--en:ea432ab6-->
Hai dạng phương trình khác nhau ở lượng thông tin cần có khi trích xuất chính sách. Từ $Q^*$, hành động tối ưu đơn giản là $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$ mà không cần biết mô hình, trong khi trích xuất từ $V^*$ thông qua :eqref:`eq_optimal_policy` bắt buộc phải dùng $P$ và $r$. Khác biệt này trở nên sống còn ngay khi mô hình môi trường chưa biết. Ngược lại, khi đã biết mô hình, phép nhìn trước một bước của :eqref:`eq_optimal_policy` còn có thể mở rộng ra nhìn trước nhiều bước. Các chương trình chơi cờ bàn tìm kiếm trước hàng chục nước đi bằng cách lấy chính luật chơi làm mô hình :cite:`Silver.Hubert.Schrittwieser.ea.2018` hoặc dùng một mô hình do chúng tự học :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020`.

<!--en:f667fe8f-->
### Sơ đồ cập nhật ngược

<!--en:72553858-->
Cả bốn phương trình Bellman đều chia sẻ chung một cấu trúc: giá trị tại nút gốc được lắp ghép từ các giá trị nằm thấp hơn nó đúng một bước. :numref:`fig_rl_backups` đặt bốn sơ đồ cạnh nhau. Sơ đồ cuối cùng phác họa điều mà một thuật toán học buộc phải làm khi không có mô hình: vì không thể lấy trung bình qua các trạng thái kế tiếp của môi trường, nó sử dụng duy nhất bước chuyển tiếp thực tế vừa quan sát được.

<!--en:8a29f13b-->
![Các sơ đồ cập nhật ngược. Vòng tròn rỗng biểu diễn trạng thái, chấm tròn đặc biểu diễn cặp trạng thái–hành động, và mỗi sơ đồ cho thấy cách lắp ghép giá trị tại nút gốc từ các giá trị nằm dưới nó một bước. Từ trái sang phải: (a) hàm giá trị trạng thái lấy trung bình qua các hành động của chính sách và các trạng thái kế tiếp của môi trường; (b) hàm giá trị hành động cố định hành động đầu tiên rồi lấy trung bình ở các nhánh sau; (c) toán tử tối ưu thay phép lấy trung bình theo hành động bằng phép lấy cực đại được vẽ bằng cung tròn nối ngang; (d) phép cập nhật ngược lấy mẫu không thể tính trung bình của môi trường nên đi theo nhánh chuyển tiếp duy nhất quan sát được tô màu lam và giữ nguyên phép lấy cực đại tại trạng thái kế tiếp.](../img/mdl-rl-backups.svg)

<!--en:f7a40e5e-->
## Lặp giá trị

<!--en:df8e6716-->
Chúng ta nạp mặt hồ trơn trượt của :numref:`sec_mdp` dưới dạng một `TabularMDP` với $\gamma = 0.95$, kèm theo một ký tự mũi tên cho mỗi hành động để phục vụ việc in kết quả:

<!--en:23685785-->
### Thuật toán

<!--en:a4600db9-->
Phương trình tối ưu chỉ định nghĩa $V^*$ một cách ngầm định. Để tính nó, hãy đọc vế phải của :eqref:`eq_bellman_optimality` như một ánh xạ: *toán tử tối ưu Bellman* $\mathcal{T}$ nhận vào bất kỳ bảng $V: \mathcal{S} \to \mathbb{R}$ nào và trả về bảng gồm các biểu thức ngoặc vuông tốt nhất,

<!--en:29325f5a-->
Phương trình tối ưu phát biểu rằng $V^* = \mathcal{T}V^*$: hàm giá trị tối ưu là một *điểm bất động* (fixed point) của $\mathcal{T}$. Cách đơn giản nhất để tìm điểm bất động là áp dụng lặp đi lặp lại ánh xạ đó. Bắt đầu từ $V_0 = 0$ rồi quét qua từng lượt

<!--en:86594dc2-->
tức là $V_{k+1} = \mathcal{T}V_k$. Đây chính là *lặp giá trị* (value iteration) :cite:`BellmanDPBook`. Mỗi lượt quét thực hiện một phép cập nhật ngược cho từng cặp trạng thái–hành động và giữ lại giá trị tốt nhất tại mỗi trạng thái. Trong mã nguồn, lượt quét chỉ gói gọn trong một dòng vì hàm `backup` tính đồng thời tất cả các biểu thức ngoặc vuông. Hàm trả về mọi bước lặp để ta có thể quan sát quá trình dịch chuyển của các giá trị:

<!--en:829ba9f6-->
Các giá trị lặp không chỉ đơn thuần là những bậc đệm trên đường tiến tới $V^*$. Bản thân mỗi bước lặp đều trả lời một câu hỏi riêng. Giả sử tác nhân chỉ còn lại đúng $k$ bước để hành động và không nhận thêm phần thưởng nào sau đó. Khi không còn bước nào, nó không thu được gì, tương ứng $V_0 = 0$. Khi còn một bước, kết quả tốt nhất nó có thể đạt được là phần thưởng tức thời kỳ vọng lớn nhất, $\mathcal{T}V_0$, và theo quy nạp $V_k = \mathcal{T}V_{k-1}$ là lợi tức kỳ vọng tốt nhất trong $k$ bước. Đây là quy hoạch động *tầm thời gian hữu hạn* (finite-horizon). Một bài toán kết thúc sau $H$ bước được giải ngược từ điểm cuối về đầu: nếu $V_t$ ký hiệu lợi tức tốt nhất tính từ bước $t$ trở đi, thì $V_H = 0$ (hoặc bằng phần thưởng kết thúc nếu có), và $V_t = \mathcal{T}V_{t+1}$. Có một điểm thay đổi so với bài toán dừng: giá trị nay phụ thuộc vào cả thời điểm lẫn trạng thái, và hành động tốt nhất cũng vậy – một đường vòng an toàn vốn tối ưu về dài hạn có thể không còn đáng đi khi chỉ còn lại ít bước. :numref:`sec_optimal_control` giải các bài toán điều khiển theo dạng truy ngược này.

<!--en:abc63e25-->
### Mặt băng êm

<!--en:e5fe5e44-->
Trường hợp nhỏ gọn nhất là mặt hồ không trơn trượt, nơi mọi lệnh điều khiển đều thực hiện đúng hướng đã chọn. Phần thưởng của đích được trả ngay ở nước đi bước vào ô đích, nên một ô cách đích một nước đi có giá trị bằng 1. Một ô cách đích hai nước đi có giá trị $\gamma$, bởi nước đi tốt nhất từ đó sẽ chạm tới một ô có giá trị 1 sau một bước. Tổng quát hơn, một ô có lộ trình ngắn nhất vòng qua các hố băng tốn $j$ nước đi sẽ mang giá trị $V^*(s) = \gamma^{j-1}$. Lặp giá trị xuất phát từ $V_0 = 0$ tìm ra các giá trị này theo từng vòng đồng tâm một. Sau lượt quét thứ $k$, những ô nằm trong phạm vi $k$ nước đi tính từ đích đều nhận giá trị khác không và đã đạt giá trị cuối cùng, trong khi các ô còn lại vẫn bằng không. :numref:`fig_rl_value_wavefront` minh họa sáu lượt quét đầu tiên.

<!--en:33a1636c-->
![Lặp giá trị trên FrozenLake mặt băng êm, nơi các giá trị có nghiệm dạng đóng. Lượt quét thứ $k$ vươn tới các ô trong phạm vi $k$ nước đi tính từ đích, đường viền màu cam đánh dấu các ô mới được chạm tới, và một ô cách đích $j$ nước đi có giá trị $\gamma^{j-1}$. Ô xuất phát cách đích sáu nước đi, nên ước lượng của nó giữ bằng không suốt năm lượt quét đầu và nhận giá trị $\gamma^5 = 0.774$ kể từ lượt quét thứ sáu trở đi.](../img/mdl-rl-value-wavefront.svg)

<!--en:ba1678be-->
Ô mã dưới đây chạy mười lượt quét trên mặt hồ êm, đếm số ô có giá trị khác không sau mỗi lượt quét và trích xuất chính sách tham lam `shortest` theo :eqref:`eq_optimal_policy`:

<!--en:93d99de8-->
Số lượng ô tăng lần lượt 1, 3, 5, 7, 10, 11 rồi giữ nguyên ở 11, đúng bằng tổng số ô băng đóng ngoại trừ ô đích. Sau sáu lượt quét, mọi giá trị đều đã chốt xong và ô xuất phát mang giá trị $\gamma^5 = 0.774$. Trên mặt băng êm, lặp giá trị thực chất là một thuật toán tìm đường đi ngắn nhất: các giá trị lan ngược từ đích về với tốc độ một nước đi mỗi lượt quét. Chính sách tham lam `shortest` của nó di chuyển dọc theo một lộ trình ngắn nhất từ mọi ô. Tại ô 0 và ô 9 có hai hướng đi ngắn ngang nhau, và `argmax` chọn hướng đứng trước là *xuống dưới*.

<!--en:899a5917-->
Sự trơn trượt làm thay đổi một điều cốt lõi. Một cú trượt có thể đẩy tác nhân lùi lại ô vừa đi qua hoặc giữ nó dậm chân tại chỗ như ở ô 14 bên trên, khiến các giá trị hồi tiếp lẫn nhau. Khi đó không một số hữu hạn lượt quét nào chạm đích tuyệt đối được nữa, buộc ta phải đặt câu hỏi liệu phép lặp có hội tụ hay không, hội tụ nhanh đến mức nào và khi nào thì dừng được.

<!--en:3888aabb-->
### Hội tụ nhờ tính co

<!--en:d95e0fd2-->
Cả ba câu hỏi đều dựa trên duy nhất một tính chất của $\mathcal{T}$: nó kéo mọi cặp bảng giá trị lại gần nhau hơn. Ta đo khoảng cách giữa hai bảng bằng chuẩn cực đại $\|V\|_\infty = \max_{s} |V(s)|$, tức mức chênh lệch lớn nhất tại bất kỳ trạng thái nào.

<!--en:f6386d48-->
**Mệnh đề (toán tử Bellman là một phép co hệ số $\gamma$).** *Với hai bảng bất kỳ $V, V': \mathcal{S} \to \mathbb{R}$,*

<!--en:f9d4939d-->
**Chứng minh.** Cố định $s$ và viết $f(a)$ cùng $g(a)$ cho các biểu thức trong ngoặc vuông của $(\mathcal{T}V)(s)$ và $(\mathcal{T}V')(s)$. Với mọi $a$, $|f(a) - g(a)| = \gamma\, |\sum_{s'} P(s' \mid s, a)(V(s') - V'(s'))| \leq \gamma \|V - V'\|_\infty$, bởi các xác suất đều không âm và có tổng bằng một. Hiệu giữa hai giá trị cực đại bị chặn trên bởi độ chênh lớn nhất giữa các đầu vào của chúng, $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$, suy ra $|(\mathcal{T}V)(s) - (\mathcal{T}V')(s)| \leq \gamma \|V - V'\|_\infty$ với mọi $s$. $\blacksquare$

<!--en:ed92fe7f-->
Như vậy, mỗi lượt quét làm co độ lệch lớn nhất giữa hai bảng bất kỳ đi ít nhất một thừa số $\gamma$, bất kể hai bảng đó là gì. Đem áp dụng cho $V_k$ và $V^*$ (bảng mà $\mathcal{T}$ giữ nguyên tại chỗ), tính chất này khẳng định rằng mỗi lượt quét làm giảm sai số của lặp giá trị đi ít nhất $\gamma$ lần. :numref:`fig_rl_contraction` minh họa hiện tượng này trên một MDP gồm hai trạng thái, nơi mỗi bảng là một điểm trên mặt phẳng.

<!--en:c2e0ea41-->
![Lặp giá trị hội tụ vì toán tử Bellman $\mathcal T$ là phép co theo chuẩn cực đại. MDP có hai trạng thái; ở mỗi trạng thái tác nhân có thể ở lại hoặc chuyển trạng thái, ở lại $s_1$ được thưởng 1, mọi lựa chọn khác được 0, và $\gamma = 0.8$ nên $V^* = (5, 4)$. Các hình vuông là những hình cầu chuẩn cực đại bán kính $\gamma^k r_0$ quanh $V^*$, với $r_0 = \|V_0 - V^*\|_\infty = 7$ ứng với điểm đầu $V_0 = (-2, 3)$, và lượt quét thứ $k$ rơi vào bên trong hình vuông thứ $k$.](../img/mdl-rl-contraction.svg)

<!--en:b0df4595-->
Từ đây suy ra bốn hệ quả. Hệ quả thứ nhất là điểm bất động là duy nhất. Nếu $V$ và $V'$ cùng là điểm bất động thì $\|V - V'\|_\infty = \|\mathcal{T}V - \mathcal{T}V'\|_\infty \leq \gamma \|V - V'\|_\infty$, mà với $\gamma < 1$ thì bất đẳng thức này buộc $V = V'$. Vậy $V^*$ là nghiệm duy nhất của phương trình tối ưu.

<!--en:2f50204d-->
Hệ quả thứ hai là lặp giá trị hội tụ từ mọi điểm khởi đầu với tốc độ cấp số nhân. Ký hiệu $e_k = \|V_k - V^*\|_\infty$ là sai số sau $k$ lượt quét. Khi đó

<!--en:e906e8b6-->
nên sai số giảm xuống dưới ngưỡng $10^{-6}$ sau tối đa $\log(e_0/10^{-6})/\log(1/\gamma)$ lượt quét. Khi $\gamma$ tiến gần một, mẫu số xấp xỉ bằng $1-\gamma$, và số lượt quét cần thiết tăng tỷ lệ thuận với tầm hiệu dụng $1/(1-\gamma)$ của :numref:`sec_mdp`.

<!--en:e78824b7-->
Hệ quả thứ ba là bản thân dãy lặp tự chứng nhận độ chính xác của chính nó. Ta không thể quan sát trực tiếp sai số $e_k$ vì $V^*$ chính là đại lượng đang cần tính, nhưng độ biến thiên giữa hai bước lặp liên tiếp thì hoàn toàn quan sát được và nó chặn trên sai số thực (Bài tập :exref:`ex_value-iter-certificate` chứng minh cận này):

<!--en:a77270fc-->
Vế phải chỉ phụ thuộc vào hai bước lặp gần nhất, nên lặp giá trị có thể dừng ngay khi đại lượng này rơi xuống dưới ngưỡng mục tiêu.

<!--en:a8709a0c-->
Hệ quả thứ tư liên quan đến các chính sách. Thay phép lấy cực đại trong $\mathcal{T}$ bằng phép lấy trung bình theo một chính sách cố định $\pi$ sẽ cho ta toán tử $\mathcal{T}^\pi$, ánh xạ bảng $V$ sang vế phải của phương trình kỳ vọng :eqref:`eq_dynamic_programming_val` với $V$ thế vào vị trí của $V^\pi$. Phép chứng minh ở trên khi thay cực đại bằng trung bình cho thấy $\mathcal{T}^\pi$ cũng là phép co hệ số $\gamma$, nên $V^\pi$ là điểm bất động duy nhất của nó :cite:`Puterman.1994,Bertsekas.2025`. Bây giờ gọi $\pi$ là chính sách tham lam đối với $V^*$ như trong :eqref:`eq_optimal_policy`. Khi đó $\mathcal{T}^\pi V^* = \mathcal{T}V^* = V^*$, nghĩa là $V^*$ chính là điểm bất động của $\mathcal{T}^\pi$, tức bằng $V^\pi$. Do vậy mọi chính sách tham lam theo $V^*$ đều là chính sách tối ưu bất kể cách phân xử khi có nhiều hành động cùng đạt cực đại, và việc trích xuất chính sách bằng `argmax` là hoàn toàn an toàn.

<!--en:4185711a-->
Cả bốn hệ quả đều đòi hỏi $\gamma < 1$. Tại $\gamma = 1$, chứng minh trên chỉ cho thấy $\mathcal{T}$ không làm tăng khoảng cách, và cả tính duy nhất lẫn sự hội tụ đều có thể thất bại (Bài tập :exref:`ex_value-iter-undiscounted-lake`). Chính sách luôn đi *lên trên* của :numref:`sec_mdp`, vốn không bao giờ kết thúc lượt chơi, là ví dụ điển hình: nếu thưởng $0.05$ cho mỗi bước, các giá trị không chiết khấu của nó sẽ tăng thêm $0.05$ sau mỗi lượt quét và không bao giờ hội tụ. Những bài toán mà mọi chính sách đều kết thúc lượt chơi với xác suất bằng một, gọi là bài toán đường đi ngắn nhất ngẫu nhiên, vẫn giữ được nghiệm duy nhất tại $\gamma = 1$ một khi giá trị của các trạng thái kết thúc được chốt cố định bằng không :cite:`Bertsekas.2025`.

<!--en:d729abbf-->
### Mặt băng trơn trượt

<!--en:71d82027-->
Bây giờ ta chạy lặp giá trị trên mặt hồ trơn trượt. Sau 1000 lượt quét, cận bảo đảm $\gamma^{1000} e_0$ đã nhỏ hơn $10^{-22}$, nên ta lấy bước lặp cuối cùng làm $V^*$ và trích xuất chính sách tham lam $\pi^*$ theo :eqref:`eq_optimal_policy`. Ô mã dưới đây kiểm tra phương trình tại ô 14 bằng các giá trị vừa tính, in ra các giá trị hành động $Q^*(9, \cdot)$ cho câu hỏi ở ô 9, đồng thời vẽ bảng giá trị cùng lệnh điều khiển tham lam trên cả hai mặt hồ:

<!--en:054e5584-->
Phương trình tại ô 14 nghiệm đúng với $V^*(13) = 0.509$: $\tfrac13 + 0.95\,(0.509 + 0.724)/3 = 0.724$, hai vế cho cùng một con số. Câu hỏi ở ô 9 cũng đã có lời giải. Ra lệnh đi *xuống dưới* mang lại giá trị $0.375$, cao hơn mức $0.289$ của lệnh sang *phải* (lựa chọn tốt hơn trong hai lệnh có nguy cơ rơi xuống hố): sự an toàn của hướng *xuống dưới* hoàn toàn xứng đáng dù phải chịu những cú trượt ngang. So với mặt băng êm, sự trơn trượt kéo thấp mọi giá trị. Ô xuất phát giảm từ $0.774$ xuống $0.180$, và ngay cả ô 14 nằm sát đích cũng chỉ đáng giá $0.724$ thay vì $1$. Các lệnh điều khiển tối ưu cũng thay đổi hẳn. Ở bốn ô, lệnh tối ưu trên băng trơn lại hướng ra xa khỏi đích, và ở một số ô khác lại đâm thẳng vào tường; :numref:`subsec_vi_slippery_ice` sẽ giải thích từng trường hợp này.

<!--en:4ca16f33-->
Các lượt quét hội tụ nhanh đến mức nào? Ô mã dưới đây vẽ sai số $e_k$ của 170 lượt quét đầu tiên đối chiếu với cận bảo đảm $\gamma^k e_0$, kèm ngưỡng dung sai $10^{-6}$ vẽ bằng đường nét đứt, đồng thời kiểm định rằng cận bảo đảm không bao giờ bị vi phạm:

<!--en:12791b6b-->
Trên thang logarit, sự suy giảm theo cấp số nhân hiện ra thành một đường thẳng. Cận bảo đảm giảm theo hệ số $\gamma = 0.95$ sau mỗi lượt quét; xuất phát từ $e_0 = V^*(14) = 0.724$, nó chạm ngưỡng $10^{-6}$ tại lượt quét 264. Sai số thực đo giảm nhanh hơn, theo hệ số khoảng $0.92$ mỗi lượt quét, và cắt qua đường nét đứt ở lượt quét 158. Cận bảo đảm đúng cho mọi MDP có cùng hệ số chiết khấu này, nên cả số lượng ô lẫn khoảng cách tới đích đều không xuất hiện trong công thức cận (Bài tập :exref:`ex_value-iter-contraction-rate` giải thích tốc độ hội tụ nhanh hơn đó).

<!--en:e030a58e-->
### Quy tắc dừng

<!--en:edde3ee9-->
Một bản lập trình thực tế không thể theo dõi sai số thực vì nó không biết trước $V^*$. Nó buộc phải dừng dựa trên đại lượng quan sát được. Ô mã dưới đây so sánh hai quy tắc quan sát được với sai số thực: dừng khi độ biến thiên giữa hai lượt quét $\|V_k - V_{k-1}\|_\infty$ rơi xuống dưới $10^{-6}$, hoặc dừng khi chứng chỉ sai số :eqref:`eq_vi_certificate` rơi xuống dưới ngưỡng đó:

<!--en:9d227453-->
Quy tắc dựa trên độ biến thiên thô dừng ở lượt quét 128. Tại đó sai số thực vẫn là $1.1 \times 10^{-5}$, cao gấp hơn mười một lần ngưỡng dung sai, mà không dấu hiệu nào quy tắc ấy nhìn thấy có thể tiết lộ điều này. Ngược lại, quy tắc dùng chứng chỉ dừng ở lượt quét 164, chỉ sáu lượt quét sau khi sai số thực lần đầu giảm xuống dưới $10^{-6}$ ở lượt quét 158. Quy tắc này thận trọng, nhưng chỉ dư ra rất ít.

<!--en:e0aeac20-->
## Đánh giá chính sách và lặp chính sách

<!--en:d91f88e6-->
Lặp giá trị cải thiện chính sách một cách ngầm định ngay trong từng lượt quét. Họ phương pháp thứ hai tách bạch hai công việc này: đo xem một chính sách cho trước tốt đến đâu, rồi sau đó cải thiện nó. Bản thân việc đo lường cũng hữu ích một cách độc lập vì nó chấm điểm được bất kỳ chính sách nào, kể cả những chính sách không phải do ta tối ưu hóa mà có.

<!--en:fd6fea82-->
### Đánh giá chính sách

<!--en:7e44746e-->
Thay phép lấy cực đại trong lượt quét bằng trung bình theo chính sách đang xét, tức áp dụng $\mathcal{T}^\pi$ thay cho $\mathcal{T}$:

<!--en:43139aca-->
Đây là *đánh giá chính sách* (policy evaluation). Quá trình này hội tụ về $V^\pi$ từ mọi điểm khởi đầu vì $\mathcal{T}^\pi$ là một phép co hệ số $\gamma$. Đoạn mã chính là lượt quét của lặp giá trị nhưng thay phép lấy cực đại bằng trung bình có trọng số `pi[s, a]`; ta áp dụng nó cho chính sách ngẫu nhiên đều:

<!--en:93bafc7f-->
Chính sách ngẫu nhiên đều có giá trị tại ô xuất phát là $0.0078$, chỉ bằng khoảng bốn phần trăm mức tối ưu $0.180$: một người đi bộ chọn lệnh hoàn toàn ngẫu nhiên hiếm khi tới được đích, mà nếu có tới được thì cũng rất muộn.

<!--en:5f82ae4d-->
Khi bỏ phép lấy cực đại, hệ phương trình trở thành tuyến tính và trên bảng hữu hạn ta có thể giải trực tiếp. Viết $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ cho hạt nhân chuyển trạng thái dưới chính sách $\pi$ (xác suất đi từ $s$ sang $s'$ trong một bước khi hành động được rút từ $\pi$), và $r_\pi(s) = \sum_a \pi(a \mid s) r(s, a)$ cho phần thưởng kỳ vọng của nó. Khi đó :eqref:`eq_dynamic_programming_val` viết gọn thành $V^\pi = r_\pi + \gamma P_\pi V^\pi$, có nghiệm là

<!--en:df83b985-->
Ma trận $I - \gamma P_\pi$ khả nghịch với $\gamma < 1$ vì $\gamma P_\pi$ làm co mọi vector trong chuẩn cực đại; Bài tập :exref:`ex_value-iter-linear-system` diễn giải nghịch đảo của nó như số lượt ghé thăm có chiết khấu. Với bài toán dạng bảng, chỉ một lần giải hệ tuyến tính đã cho ra chính xác $V^\pi$. Các lượt quét lặp thực hiện cùng công việc đó theo từng bước co một, và đây chính là dạng có thể mở rộng sang những bài toán quá lớn không thể giải hệ trực tiếp. Ta bổ sung phép giải hệ vào `TabularMDP`:

<!--en:f181f6ec-->
Cả hai phương pháp đều cho kết quả $0.0078$. Hàm `einsum` lập ma trận $P_\pi$ bằng cách lấy trung bình các hàng của hạt nhân chuyển trạng thái qua các hành động theo xác suất của chính sách. Phép giải hệ trực tiếp đòi hỏi $\gamma < 1$ trên các mảng này: `from_gym` lưu mỗi trạng thái kết thúc như một trạng thái mà mọi hành động đều quay lại chính nó, nên tại $\gamma = 1$ ma trận $I - P_\pi$ có một hàng toàn không tại đó và suy biến. Do vậy, những đại lượng tính ở $\gamma = 1$, chẳng hạn xác suất chạm tới đích, sẽ sử dụng các lượt quét lặp.

<!--en:5f4d239c-->
### Lặp chính sách và lặp chính sách tổng quát

<!--en:fa649ff4-->
Kết hợp khâu đánh giá với bước chọn tham lam gợi mở một thuật toán khác do :citet:`Howard.1960` đề xuất: đánh giá chính xác chính sách hiện tại, hành động tham lam dựa trên các giá trị vừa tính, rồi lặp lại. Bước tham lam dựa trên bất đẳng thức $\max_a Q^\pi(s, a) \geq V^\pi(s)$ ở đầu mục, áp dụng đồng thời tại mọi trạng thái.

<!--en:3de83b04-->
**Mệnh đề (cải thiện chính sách).** *Cho $\pi$ là một chính sách bất kỳ và $\pi'$ là chính sách tham lam đối với $V^\pi$, nghĩa là $\pi'(s) = \mathrm{argmax}_a \big[ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^\pi(s') \big]$. Khi đó $V^{\pi'}(s) \geq V^\pi(s)$ tại mọi trạng thái, và nếu dấu bằng xảy ra ở khắp mọi nơi thì cả hai chính sách đều là tối ưu.*

<!--en:9f69dd47-->
**Chứng minh.** Tính tham lam khẳng định rằng đi một bước theo $\pi'$ rồi nhận tiếp giá trị của $\pi$ sẽ tốt ít nhất bằng đi theo $\pi$: $\mathcal{T}^{\pi'} V^\pi = \mathcal{T} V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$. Toán tử $\mathcal{T}^{\pi'}$ đơn điệu vì các hệ số của nó đều là xác suất: $V \leq U$ tại mọi trạng thái kéo theo $\mathcal{T}^{\pi'} V \leq \mathcal{T}^{\pi'} U$. Áp dụng liên tiếp toán tử này cho ta $V^\pi \leq \mathcal{T}^{\pi'} V^\pi \leq (\mathcal{T}^{\pi'})^2 V^\pi \leq \cdots$, và dãy này hội tụ về điểm bất động duy nhất của $\mathcal{T}^{\pi'}$ chính là $V^{\pi'}$. Nếu $V^{\pi'} = V^\pi$, bất đẳng thức đầu tiên trở thành $\mathcal{T}V^\pi = V^\pi$, nghĩa là $V^\pi$ thỏa mãn phương trình tối ưu; nghiệm duy nhất của phương trình đó là $V^*$, suy ra $\pi$ là tối ưu. $\blacksquare$

<!--en:a225ecce-->
Vì vậy mỗi vòng của *lặp chính sách* (policy iteration) hoặc nâng cao giá trị tại ít nhất một trạng thái nào đó, hoặc giữ nguyên mọi giá trị không đổi, mà ở trường hợp thứ hai thì chính sách đã tối ưu rồi. Các giá trị không bao giờ giảm nên không một chính sách nào lặp lại trước khi chạm tới tối ưu, mà một MDP hữu hạn chỉ có hữu hạn chính sách tất định: do đó lặp chính sách chắc chắn kết thúc sau hữu hạn vòng :cite:`Puterman.1994`. Phép kiểm tra điều kiện dừng chính là điều kiện dấu bằng của mệnh đề, tức bước tham lam không còn thu thêm được lợi ích nào tại bất kỳ trạng thái nào. Nếu thay vào đó lại kiểm tra xem chính sách tham lam đã ngừng thay đổi hay chưa thì thuật toán có thể bị kẹt khi có các hành động hòa điểm, điều xảy ra ngay trên mặt hồ trơn trượt: tại ô 6, *sang trái* và *sang phải* có cùng giá trị hành động, và sai số làm tròn có thể lật kết quả `argmax` qua lại giữa hai hướng từ vòng này sang vòng kế tiếp. Vòng lặp dưới đây bắt đầu từ chính sách đều, đánh giá từng chính sách bằng `policy_value` và dừng ngay khi không còn hành động nào vượt giá trị hiện tại quá mức sai số làm tròn:

<!--en:8f359bfc-->
Lệnh kiểm định xác nhận rằng lặp chính sách và lặp giá trị thống nhất trên $V^*$ tới mười hai chữ số thập phân. Ô mã tiếp theo đếm khối lượng tính toán mà mỗi thuật toán đã thực hiện. Một phép cập nhật ngược là một lần tính biểu thức trong ngoặc vuông cho một cặp trạng thái–hành động, nên mỗi lượt quét của lặp giá trị tiêu tốn $|\mathcal{S}||\mathcal{A}| = 64$ phép cập nhật ngược:

<!--en:67311b3f-->
Lặp chính sách chỉ cần hai lần giải hệ chính xác. Chính sách tham lam rút ra từ hàm giá trị của chính sách đều đã là $\pi^*$ ngay lập tức, và vòng thứ hai chỉ dùng để xác nhận rằng bước tham lam không cải thiện thêm gì nữa. Lặp giá trị cần tới 10 496 phép cập nhật ngược để chứng nhận hội tụ cho các giá trị, nhưng chính sách tham lam của nó thực chất đã trùng với $\pi^*$ ngay sau 14 lượt quét, tức chỉ 896 phép cập nhật ngược. Một chính sách chỉ phụ thuộc vào việc giá trị hành động nào lớn nhất, nên nó có thể ổn định rất lâu trước khi bản thân các con số giá trị hội tụ xong. Mỗi vòng lặp chính sách giải một hệ tuyến tính 16 ẩn nên rất nhẹ ở bài toán này; nhưng khi có rất nhiều trạng thái, chi phí bậc ba của phép giải hệ trực tiếp chính là lý do khiến các lượt quét lặp được ưu tiên hơn (Bài tập :exref:`ex_value-iter-backup-budgets` so sánh chi tiết hai mức chi phí này).

<!--en:ea16b9c7-->
Đánh giá và cải thiện không nhất thiết phải luân phiên thành từng pha hoàn chỉnh. *Lặp chính sách tổng quát* (generalized policy iteration) là tên gọi chung cho mọi lược đồ đan xen giữa các bước kéo hàm giá trị về phía $V^\pi$ và các bước kéo chính sách về phía chính sách tham lam :cite:`Sutton.Barto.2018`. Lặp chính sách hoàn tất trọn vẹn mỗi đợt đánh giá trước khi cải thiện; lặp giá trị cải thiện ngay sau đúng một lượt quét đánh giá. Các phương pháp học từ trải nghiệm thực hiện những bước nhỏ hơn và nhiều nhiễu hơn thuộc cùng hai loại đó, được tính từ các chuyển trạng thái lấy mẫu thay vì từ mô hình. :numref:`fig_rl_gpi` phác họa bốn lược đồ như vậy.

<!--en:e2226811-->
![Lặp chính sách tổng quát. Đường $V = V^\pi$ chứa các ước lượng giá trị khớp chính xác với chính sách tương ứng, đường $\pi = \mathrm{greedy}(V)$ chứa các chính sách tham lam đối với ước lượng hiện hành, và cả hai chỉ giao nhau tại $(V^*, \pi^*)$. Từ cùng điểm xuất phát, lặp chính sách đánh giá đi hết quãng đường tới đường thứ nhất trước mỗi lần cải thiện, lặp giá trị chỉ quét một bước hướng về đường đó, các phép cập nhật ngược theo mẫu đi những bước ngắn có nhiễu, còn những phương pháp cập nhật đồng thời cả chính sách lẫn ước lượng giá trị thì dịch chuyển nhẹ cả hai tọa độ cùng lúc. Hai trục tượng trưng cho không gian hàm giá trị và không gian chính sách; hình vẽ mang tính sơ đồ minh họa.](../img/mdl-rl-gpi.svg)

<!--en:a819bbae-->
## Chính sách tối ưu trên mặt băng trơn trượt

<!--en:770c4729-->
Các bảng giá trị khẳng định $\pi^*$ là chính sách tốt nhất. Nhưng nó vượt trội hơn bao nhiêu so với phương án thay thế hiển nhiên là đường đi ngắn nhất trên băng êm, và vì sao ở bốn ô nó lại chỉ hướng ra xa khỏi đích? Ta sẽ trả lời chính xác cả hai câu hỏi từ mô hình, rồi kiểm chứng lại bằng mô phỏng.

<!--en:2662cbd9-->
### Đánh giá Monte Carlo

<!--en:ea5e5cd0-->
Một phép kiểm tra không dùng đến mô hình là cho chạy trực tiếp chính sách trong trình mô phỏng rồi lấy trung bình các lợi tức thu được. Để làm việc này, ta biểu diễn mỗi chính sách bằng một hàm `policy(obs, rng)` ánh xạ từ quan sát sang hành động, có rút mẫu từ bộ sinh ngẫu nhiên `rng` nếu chính sách mang tính ngẫu nhiên. Hàm `evaluate` trả về lợi tức chiết khấu trung bình qua một số lượng lượt chơi:

<!--en:0f52be98-->
Biến `discount` lưu $\gamma^t$ ở bước hiện tại, và mỗi lượt chơi kết thúc khi gặp `terminated` hoặc `truncated`. Với mặc định $\gamma = 1$ và phần thưởng duy nhất của mặt hồ khi bước vào ô đích, lợi tức trung bình chính là tỷ lệ các lượt chơi chạm tới đích trong giới hạn 100 bước của trình mô phỏng.

<!--en:501fa7cd-->
### Tỷ lệ thành công

<!--en:c182f26c-->
Cùng xác suất đó có thể tính chính xác từ mô hình. Tại $\gamma = 1$, $k$ lượt quét đánh giá chính sách xuất phát từ $V_0 = 0$ cộng dồn phần thưởng kỳ vọng của $k$ bước đầu tiên. Vì phần thưởng duy nhất là khi bước vào ô đích, bước lặp thứ $k$ tại $s_0$ chính là xác suất tới được đích trong vòng $k$ bước, và $k = 100$ khớp đúng với giới hạn của trình mô phỏng. Ta dựng mô hình có $\gamma = 1$ đặt tên là `lake1` rồi tính xác suất cho $\pi^*$, cho `shortest` và cho chính sách đều, đặt cạnh mỗi kết quả một ước lượng Monte Carlo từ 2000 lượt chơi:

<!--en:ccede963-->
Chính sách tối ưu chạm đích trong vòng 100 bước với xác suất $0.730$, chính sách đường đi ngắn nhất đạt xác suất $0.045$ (chỉ bằng khoảng một phần mười sáu), còn người đi bộ ngẫu nhiên chỉ đạt $0.014$. Mỗi ước lượng Monte Carlo chỉ lệch khỏi giá trị chính xác trong phạm vi nhiễu lấy mẫu: sai số chuẩn của 2000 lượt chơi là khoảng một điểm phần trăm quanh mức $0.73$ và một phần tư điểm phần trăm quanh mức $0.014$. Giới hạn thời gian làm $\pi^*$ thiệt đi một chút, bởi các lệnh điều khiển thận trọng của nó tạo ra những lượt chơi kéo dài nên một số lượt lẽ ra tới đích sau hơn 100 bước đã bị cắt ngang.

<!--en:95e449f1-->
### Những lệnh điều khiển quay lưng lại với đích

<!--en:4a7bea43-->
Vì sao đường đi ngắn nhất lại thất bại thảm hại đến vậy? Ta xem xét từng ô trong mười một ô băng đóng nơi tác nhân ra quyết định và hỏi hai điều: lệnh của $\pi^*$ chỉ về hướng nào, và lệnh của mỗi chính sách có xác suất bao nhiêu đẩy tác nhân rơi xuống hố ngay ở bước kế tiếp. Hướng đi được đọc từ bảng giá trị trên băng êm: một lệnh được gọi là tiến về phía đích nếu ô kế tiếp trên băng êm có giá trị `V_calm` lớn hơn, là đâm vào tường nếu ô kế tiếp vẫn là chính ô đó, và là đi ra xa đích trong các trường hợp còn lại; nước đi bước vào hố hoặc vào đích được tính là đi xa trong phân loại này vì cả hai đều có giá trị bằng không trên băng êm. Mảng `risk[s, a]` lưu xác suất rơi xuống hố trong một bước $\sum_{s' \textrm{ a hole}} P(s' \mid s, a)$:

<!--en:af0e6889-->
Chính sách tối ưu chỉ tiến thẳng về phía đích ở đúng hai ô là 9 và 13. Ở năm ô gồm 0, 1, 3, 4 và 14, nó ra lệnh đâm thẳng vào tường. Một lệnh như vậy biến hướng di chuyển chủ định thành đứng yên tại chỗ và chỉ để hai cú trượt vuông góc trở thành những chuyển động thực sự diễn ra. Chẳng hạn tại ô 4, lệnh *sang trái* chỉ làm tác nhân trượt lên hoặc trượt xuống dọc theo bức tường chứ không bao giờ đi sang phải để lọt xuống hố ở ô 5. Tại ô 14, cả lệnh *xuống dưới* lẫn *sang phải* đều vào đích một lần trên ba và ở lại ô 14 một lần trên ba. Kết cục thứ ba của lệnh *xuống dưới* là sang ô 13 còn của lệnh *sang phải* là lên ô 10, mà ô 10 có giá trị thấp hơn (0.40 so với 0.51 trên lưới giá trị ở trên).

<!--en:bfcc6397-->
Ở bốn ô gồm 2, 6, 8 và 10, chính sách tối ưu chỉ hướng đi ra xa khỏi đích. Tại ô 8 và ô 10, các lệnh hướng về phía đích đều có thể dẫn xuống hố – hố 12 ngay dưới ô 8 và hố 11 sát cạnh ô 10; trong khi lệnh *lên trên* ở ô 8 và *sang trái* ở ô 10 hoàn toàn tránh được hố, mà lệnh *sang trái* ở ô 10 vẫn có một lần trên ba trượt tác nhân xuống ô 14. Tại ô 6, mọi lệnh đều có nguy cơ rơi xuống hố vì hai bên trái phải đều là hố. Lệnh *sang trái* và *sang phải* chịu rủi ro một phần ba, *lên trên* và *xuống dưới* chịu rủi ro tới hai phần ba, nên $\pi^*$ chọn một trong hai lệnh ít rủi ro nhất vốn hòa điểm nhau; `argmax` chọn *sang trái*, dù *sang phải* mới hướng về phía đích. Nó chấp nhận ra lệnh đi thẳng về phía hố 5 (xảy ra một lần trên ba) bởi cả hai hướng trượt vuông góc của lệnh này đều đáp xuống ô an toàn, trong khi cả hai hướng trượt của lệnh *lên trên* hay *xuống dưới* đều rơi tọt xuống hố. Tại ô 2 không có lệnh nào đối mặt nguy cơ rơi xuống hố, và lệnh *sang trái* thắng thế vì nó không thể làm tác nhân trượt vào ô góc 3 – ô có giá trị thấp nhất ở hàng trên cùng mà từ đó mọi lộ trình đều buộc phải quay ngược qua ô 2.

<!--en:3f49937f-->
Trên toàn bộ mười một ô, rủi ro tức thời của lệnh tối ưu luôn ở mức thấp nhất có thể, và bằng không ở khắp mọi nơi ngoại trừ ô 6. Ngược lại, chính sách đường đi ngắn nhất gánh rủi ro một phần ba tại các ô 1, 3, 4, 8 và 10, và tới hai phần ba tại ô 6. Tuy nhiên các rủi ro một bước này chưa cho biết lượt chơi thực sự kết thúc ở đâu, bởi điều đó còn phụ thuộc vào tần suất ghé thăm từng ô. Với một chính sách tất định $\pi$, gọi $P_\pi$ là hạt nhân chuyển trạng thái dưới $\pi$ sau khi đã gán các hàng ứng với trạng thái kết thúc bằng không để quá trình dừng hẳn tại đó. Cả hai chính sách đang xét đều kết thúc mọi lượt chơi với xác suất bằng một nên $I - P_\pi$ khả nghịch, và số lượt ghé thăm kỳ vọng tới từng trạng thái khi xuất phát từ $s_0 = 0$ tạo thành hàng ứng với $s_0$ của ma trận $(I - P_\pi)^{-1}$, đại lượng mà hàm `falls` tìm được bằng cách giải hệ phương trình chuyển vị. Lấy số lượt ghé thăm nhân với rủi ro rơi xuống hố của lệnh tại từng ô sẽ cho ra xác suất lượt chơi kết thúc dưới hố xuất phát từ chính ô đó:

<!--en:daf624df-->
Khi không áp giới hạn thời gian, chính sách tối ưu rơi xuống hố với xác suất $0.22$ (toàn bộ đều xảy ra từ ô 6) và tới đích trong $78$ phần trăm số lượt chơi còn lại; giới hạn 100 bước kéo con số này xuống mức $0.730$ ở trên. Chính sách đường đi ngắn nhất rơi xuống hố trong tới $96$ phần trăm số lượt chơi. Khoảng một phần ba số lần rơi bắt nguồn từ ô 4 nằm ngay trên lộ trình của nó, và một phần ba khác lại xuất phát từ ô 1 vốn chẳng hề nằm trên lộ trình đó. Ngay lệnh đầu tiên là đi *xuống dưới* tại ô 0 đã làm tác nhân trượt sang phải tới ô 1 một lần trên ba, và tại đó `shortest` lại ra lệnh *sang phải*, khiến tác nhân trượt xuống hố ở ô 5 một lần trên ba. Phần còn lại của các cú rơi xuất phát từ các ô 8, 6, 3 và 10. Đường đi ngắn nhất thất bại trên chính lộ trình dự kiến của nó còn ít hơn là tại những ô mà các cú trượt đẩy nó trôi dạt tới, trong khi chính sách tối ưu chủ động né hố ở mọi ô chừng nào còn tồn tại một lệnh cho phép làm vậy.

<!--en:4075de2a-->
## Định hình phần thưởng và chính sách tối ưu

<!--en:40c0ad6b-->
:numref:`sec_mdp` từng đề xuất hỗ trợ tác nhân học trên mặt hồ có phần thưởng thưa bằng khoản thưởng phụ $0.3$ cho mỗi bước tiến lại gần đích hơn theo khoảng cách Manhattan $\ell(s)$, đồng thời đã dùng số học trên mặt băng êm để chỉ ra rằng khoản thưởng phụ này trả công cho việc đi lòng vòng. Với lặp giá trị và đánh giá chính sách chính xác trong tay, giờ đây ta có thể tính tường minh tác động của khoản thưởng phụ đó lên chính sách tốt nhất trên băng trơn trượt, đồng thời chứng minh rằng dạng hàm thế năng được đề xuất ở mục trước giữ nguyên hoàn toàn chính sách tối ưu.

<!--en:a93e1c84-->
### Khoản thưởng phụ khi tiến gần đích

<!--en:06be0f27-->
Khi lấy trung bình qua trạng thái kế tiếp, khoản thưởng phụ cộng thêm $0.3$ nhân với xác suất tiến gần đích hơn vào phần thưởng kỳ vọng:

<!--en:114450e4-->
Ô mã dưới đây xây dựng hàm phần thưởng này cho các mức thưởng phụ $0.3$, $0.1$ và $0$, tìm chính sách tối ưu của từng MDP đã định hình bằng lặp giá trị, rồi đánh giá chính sách đó dưới hàm phần thưởng gốc bằng `policy_value`. Dòng ứng với mức thưởng phụ $0$ chính là bài toán gốc:

<!--en:f8689aee-->
Với mức thưởng phụ $0.3$, chính sách tối ưu sau định hình ra lệnh đi *sang trái* tại ô 14, nước đi dẫn tới ô 13, 10 hoặc 14 chứ không bao giờ bước vào ô đích. Dưới phần thưởng đã định hình, giá trị tại ô xuất phát của nó vọt lên $2.15$, vượt xa con số $0.180$ của chính sách tối ưu gốc; nhưng khi chấm dưới phần thưởng gốc thì giá trị của nó bằng không tròn trĩnh vì không bao giờ tới đích. Bảng giá trị sau định hình giải thích rõ nguyên nhân. Dưới phần thưởng định hình, ô 13 còn đáng giá hơn cả ô 14 ($1.71$ so với $1.52$), bởi bước từ 13 sang 14 thu được tiền thưởng phụ, rồi từ 14 tác nhân lại luôn có thể quay về 13 để lĩnh thưởng phụ lần nữa. Đây chính là vòng lặp của :numref:`sec_mdp` nay được gắn con số cụ thể: chạy qua lại giữa ô 13 và ô 14 kiếm được tiền thưởng phụ ở mọi vòng lặp, có tổng giá trị còn cao hơn phần thưởng đích cộng thưởng phụ chỉ lĩnh được một lần duy nhất khi bước vào đích. Khi hạ mức thưởng phụ xuống $0.1$, vòng lặp đó kém giá trị hơn ô đích nên chính sách tối ưu sau định hình quay lại đi về đích, nhưng giá trị thực của nó chỉ đạt $0.115$ thay vì $0.180$, nghĩa là nó đã biến thành một chính sách khác tệ hơn. Một khoản thưởng phụ nghe rất hợp lý đã làm biến dạng hoàn toàn chính sách tối ưu, và giảm nhỏ khoản thưởng ấy đi vẫn làm sai lệch chính sách.

<!--en:dc46e414-->
### Định hình dựa trên thế năng

<!--en:ef661e97-->
Khoản thưởng phụ mà :numref:`sec_mdp` đề xuất để thay thế có dạng hiệu của hai giá trị thế năng,

<!--en:51bb53d5-->
với $\Phi$ là một hàm bị chặn trên tập trạng thái. Khi đi quanh một chu trình, các số hạng của nó tự triệt tiêu lẫn nhau tới sai khác chiết khấu, và mệnh đề dưới đây chứng minh rằng nó làm dịch chuyển giá trị của mọi chính sách đi cùng một lượng như nhau.

<!--en:9c803deb-->
**Mệnh đề (định hình dựa trên thế năng).** *Cho $0 \leq \gamma < 1$, giả sử các trạng thái kết thúc đều là trạng thái hấp thụ như trong `TabularMDP`, và gọi $\tilde V^\pi$ cùng $\tilde Q^\pi$ là các hàm giá trị dưới phần thưởng đã định hình. Khi đó với mọi chính sách $\pi$, trạng thái $s$ và hành động $a$,*

<!--en:ae21837e-->
*Đặc biệt, $\tilde V^* = V^* - \Phi$ và $\tilde Q^*(s, a) = Q^*(s, a) - \Phi(s)$, do đó MDP đã định hình và MDP gốc có chung tập chính sách tối ưu* :cite:`Ng.Harada.Russell.1999`.

<!--en:7e381f09-->
**Chứng minh.** Dọc theo bất kỳ quỹ đạo nào, các số hạng định hình của $T$ bước đầu tiên rút gọn kiểu lồng nhau:

<!--en:8144ab1b-->
Khi $T \to \infty$, số hạng đầu tiên tiến về không vì $\Phi$ bị chặn và $\gamma < 1$. Bởi vậy lợi tức đã định hình của mọi quỹ đạo đều bằng lợi tức gốc của nó trừ đi $\Phi(s_0)$. Lấy kỳ vọng theo $\pi$ xuất phát từ $s$ cho ta đồng nhất thức thứ nhất, và xuất phát từ $(s, a)$ cho ta đồng nhất thức thứ hai. Tại mỗi trạng thái, lượng dịch chuyển $\Phi(s)$ là hoàn toàn như nhau đối với mọi chính sách và mọi hành động, nên thứ tự so sánh giữa các chính sách cũng như tập các hành động đạt cực đại của $Q^*(s, \cdot)$ đều giữ nguyên không đổi. $\blacksquare$

<!--en:7ac37a39-->
Như vậy hàm thế năng làm thay đổi mọi con số giá trị, nhưng mọi chính sách đều cảm nhận lượng thay đổi đó ngang nhau, nên phép so sánh giữa các chính sách – thứ duy nhất mà bài toán tối ưu hóa sử dụng – vẫn giữ nguyên. Bài tập :exref:`ex_mdp-reward-design-its-failure`c kiểm chứng đẳng thức $\tilde V^* = V^* - \Phi$ trên mặt hồ. :citet:`Ng.Harada.Russell.1999` còn chứng minh chiều đảo lại: nếu số hạng cộng thêm $F(s, a, s')$ không có dạng hiệu thế năng, sẽ tồn tại một hạt nhân chuyển trạng thái và một hàm phần thưởng trên cùng tập trạng thái và hành động đó sao cho không một chính sách tối ưu nào của MDP đã định hình còn là tối ưu cho MDP gốc. Khoản thưởng phụ khi tiến gần đích chính là một số hạng như vậy, và mặt hồ trơn trượt chính là một MDP như thế.

<!--en:1bda9a3a-->
Nếu hàm thế năng không thể làm thay đổi chính sách tối ưu thì ta dùng nó để làm gì? Đối với lập kế hoạch chính xác thì quả thực không có lý do gì để dùng, bởi lặp giá trị tìm ra cùng một chính sách dù có thế năng hay không. Mục đích thực sự nằm ở tác nhân học chỉ nhìn thấy các chuyển trạng thái lấy mẫu. Một thế năng tăng dần về phía đích, chẳng hạn $\Phi = -0.3\,\ell$, giúp trải đều phần thưởng của đích ra khắp lộ trình để tác nhân học nhận được tín hiệu dẫn đường ngay ở từng nước đi thay vì chỉ ở nước đi cuối cùng.

<!--en:9d3d887d-->
Phép chứng minh trên đã sử dụng một tính chất của `TabularMDP`: các trạng thái kết thúc đều là hấp thụ, nên quỹ đạo kéo dài vô tận và số hạng $\gamma^T \Phi(s_T)$ triệt tiêu ở giới hạn. Ngược lại, trình mô phỏng dừng ngay tại trạng thái kết thúc đầu tiên gặp phải. Nếu lượt chơi dừng sau $T$ bước, lợi tức đã định hình của lượt chơi bằng lợi tức gốc cộng thêm $\gamma^T \Phi(s_T) - \Phi(s_0)$. Số hạng $\gamma^T \Phi(s_T)$ phụ thuộc vào việc lượt chơi kết thúc tại trạng thái dừng nào và vào thời điểm nào, nên nó có thể làm đảo lộn chính sách tốt nhất trừ khi $\Phi$ bằng không tại mọi trạng thái kết thúc. Đây chính là điều kiện mà :numref:`sec_mdp` từng phát biểu bằng lời. Hàm thế năng $\Phi = -0.3\,\ell$ bằng không tại ô đích nhưng lại mang giá trị âm tại các hố băng. Do đó trong trình mô phỏng, nó sẽ phạt thêm tác nhân khi rơi xuống hố – rơi càng sớm bị phạt càng nặng – tức tự đặt thêm một khoản phạt mà bài toán gốc không hề có.

<!--en:9ca2e4b1-->
Mọi phép tính trong mục này đều đọc trực tiếp bảng $P$: từng phép cập nhật ngược đều lấy trung bình qua các trạng thái kế tiếp theo đúng xác suất chính xác của chúng. Đến đây ta đã biết cách tính giá trị của mọi trạng thái và mọi lệnh điều khiển trong một MDP hữu hạn đã biết mô hình, tìm chính sách tối ưu kèm chứng chỉ sai số, cũng như kiểm tra tác động khi thay đổi hàm phần thưởng. Thế nhưng trong thực tế, tác nhân học hiếm khi được trao sẵn bảng xác suất đó. Nó chỉ quan sát từng bước chuyển trạng thái một do chính hành động của mình tạo ra. :numref:`sec_qlearning` sẽ đặt câu hỏi liệu hàm giá trị và chính sách tối ưu có thể học được chỉ từ những mẫu rời rạc như vậy hay không.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:a4f5ad35-->
Quy hoạch động tính ra chính sách tốt nhất của một MDP đã biết từ giá trị của các trạng thái. Giá trị $V^\pi(s)$ là lợi tức chiết khấu kỳ vọng xuất phát từ $s$ theo chính sách $\pi$, và hệ phương trình Bellman ràng buộc giá trị của mỗi trạng thái với giá trị các trạng thái kế tiếp: thông qua phép lấy trung bình theo hành động đối với chính sách cố định, và thông qua phép lấy cực đại đối với chính sách tối ưu. Khi $\gamma < 1$, toán tử Bellman $\mathcal{T}$ là phép co hệ số $\gamma$, nhờ đó lặp giá trị hội tụ theo cấp số nhân về nghiệm duy nhất $V^*$ từ mọi điểm khởi đầu và độ biến thiên giữa hai lượt quét chứng nhận trực tiếp sai số của nó; lặp chính sách luân phiên giữa đánh giá chính xác bằng một lần giải hệ tuyến tính và một bước cải thiện tham lam. Trên mặt hồ trơn trượt, chính sách tối ưu chạm tới đích thường xuyên gấp khoảng mười sáu lần so với đường đi ngắn nhất, bởi tại mỗi ô nó luôn chọn lệnh có rủi ro rơi xuống hố thấp nhất ngay cả khi lệnh đó chỉ hướng ra xa khỏi đích. Một khoản thưởng phụ trả cho việc tiến lại gần đích có thể làm sai lệch chính sách tối ưu, trong khi khoản thưởng phụ có dạng hiệu của hàm thế năng thì hoàn toàn bảo toàn chính sách tối ưu.

<!--en:2294243a-->
## Bài tập

<!--en:e3d5ef90-->
1. [code] **Đánh giá chính sách dưới dạng hệ tuyến tính.** Theo :eqref:`eq_policy_value_solve`, $V^\pi = M_\pi r_\pi$ với $M_\pi = (I - \gamma P_\pi)^{-1}$.
    1. Hãy chứng minh rằng $I - \gamma P_\pi$ khả nghịch với $0 \leq \gamma < 1$ và $M_\pi = \sum_{t \geq 0} \gamma^t P_\pi^t$.
    1. Hãy diễn giải phần tử $M_\pi(s, s')$ theo số lượt ghé thăm trạng thái $s'$ của một tác nhân xuất phát từ $s$ và tuân theo chính sách $\pi$ trong quá trình có dừng ngẫu nhiên ở Bài tập :exref:`ex_mdp-discount-as-termination`b của :numref:`sec_mdp`. Từ đó suy ra tổng mọi hàng của $M_\pi$ đều bằng $1/(1-\gamma)$, sao cho $(1 - \gamma) M_\pi(s, \cdot)$ là một phân phối xác suất trên tập trạng thái, gọi là *phân phối ghé thăm trạng thái có chiết khấu* của $\pi$ xuất phát từ $s$. Hãy biểu diễn $V^\pi(s)$ bằng $1/(1-\gamma)$ nhân với kỳ vọng của $r_\pi$ dưới phân phối này.
    1. Hãy tính $M_\pi$ cho chính sách `uniform` trên mặt hồ trơn trượt và kiểm tra rằng $M_\pi r_\pi$ tái tạo đúng giá trị trạng thái xuất phát $0.0078$ do `policy_evaluation` in ra. Các lượt chơi của chính sách này trung bình kéo dài chưa tới tám bước, thế nhưng hàng ứng với trạng thái xuất phát lại có tổng bằng $20$. Phần khối lượng còn lại nằm ở đâu?
   :exlabel:`ex_value-iter-linear-system`

<!--en:0ef2dd89-->
1. **Chứng chỉ dừng.** Chứng chỉ :eqref:`eq_vi_certificate` chặn sai số không quan sát được $\|V_k - V^*\|_\infty$ thông qua độ biến thiên quan sát được $\|V_k - V_{k-1}\|_\infty$.
    1. Hãy suy ra chứng chỉ này từ mệnh đề tính co trong :numref:`subsec_vi_contraction` bằng cách chặn phần đuôi $\sum_{j \geq k} \|V_{j+1} - V_j\|_\infty$ của một tổng rút gọn lồng nhau. Độ biến thiên giữa hai lượt quét liên tiếp phải nhỏ đến mức nào để bảo đảm sai số thấp hơn một ngưỡng dung sai cho trước?
    1. Hãy suy ra một cận tiên nghiệm ấn định trước số lượt quét ngay trước khi lặp giá trị bắt đầu mà chỉ sử dụng $\gamma$, ngưỡng dung sai và $\|V_1 - V_0\|_\infty$. Hãy tính giá trị cận này trên mặt hồ trơn trượt với $V_0 = 0$ và dung sai $10^{-6}$, rồi so sánh với con số $164$ lượt quét mà chứng chỉ hậu nghiệm đã cần trong phép lặp giá trị ở :numref:`subsec_vi_value_iteration` trên mặt hồ này.
   :exlabel:`ex_value-iter-certificate`

<!--en:ee0d0cd3-->
1. **Mặt hồ không chiết khấu.** Mệnh đề tính co trong :numref:`subsec_vi_contraction` đòi hỏi $\gamma < 1$, thế nhưng lặp giá trị trên FrozenLake vẫn hội tụ ngay cả tại $\gamma = 1$. Trong FrozenLake, các hố băng và ô đích là những trạng thái hấp thụ có phần thưởng bằng không, còn phần thưởng khác không duy nhất bằng $1$ được nhận ngay lúc bước vào ô đích.
    1. Hãy lặp lại phép chứng minh mệnh đề đó với $\gamma = 1$. Chứng minh ấy vẫn còn khẳng định được điều gì? Tiếp theo hãy chỉ ra rằng bất cứ khi nào toán tử $\mathcal{T}$ của :eqref:`eq_bellman_operator` có một điểm bất động tại $\gamma = 1$ thì nó có vô số điểm bất động.
    1. Hãy chứng minh rằng lặp giá trị xuất phát từ $V_0 = 0$ tại $\gamma = 1$ sinh ra một dãy không giảm $V_0 \leq V_1 \leq V_2 \leq \cdots$ và bị chặn trên bởi một, do đó hội tụ. Giá trị $V_k(s)$ đo đại lượng gì?
    1. Hãy dựng một MDP hai trạng thái với một hành động duy nhất mà trên đó $V_k$ tăng không bị chặn tại $\gamma = 1$. MDP này thiếu tính chất nào của FrozenLake đã được sử dụng ở ý b?
   :exlabel:`ex_value-iter-undiscounted-lake`

<!--en:926237fa-->
1. [code] **Lượt quét tại chỗ.** ● Hàm `value_iteration` tính toàn bộ $V_{k+1}$ từ bảng $V_k$ cũ. Ngược lại, một lượt quét *tại chỗ* duyệt qua các trạng thái theo một thứ tự cố định và ghi đè $V(s)$ ngay lập tức, để những trạng thái đứng sau trong cùng lượt quét sử dụng luôn các giá trị mới vừa cập nhật.
    1. Hãy chứng minh rằng một lượt quét tại chỗ là phép co hệ số $\gamma$ theo chuẩn cực đại đối với mọi thứ tự duyệt trạng thái, đồng thời có cùng điểm bất động với $\mathcal{T}$ của :eqref:`eq_bellman_operator`. Từ đó kết luận rằng chứng chỉ :eqref:`eq_vi_certificate` vẫn giữ nguyên hiệu lực cho dãy lặp của nó.
    1. Hãy lập trình lượt quét tại chỗ và đếm số lượt quét mà chứng chỉ cần để chạm ngưỡng $10^{-6}$ khi duyệt trạng thái theo thứ tự tăng dần và theo thứ tự giảm dần, trên cả bản đồ $4 \times 4$ lẫn $8 \times 8$ ở hai chế độ băng trơn và băng êm. Hãy so sánh các số đếm này với kết quả của `value_iteration`.
    1. Vì sao thứ tự duyệt lại ảnh hưởng mạnh trên mặt băng êm hơn nhiều so với trên mặt băng trơn? Hãy giải thích số lượt quét trên băng êm dựa vào :numref:`fig_rl_value_wavefront`.

    *Phỏng theo Sutton và Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    ấn bản thứ 2, các mục 4.1 và 4.5.*

<!--en:f9baee31-->
1. [code] **Tốc độ co thực đo.** ● Trong :numref:`subsec_vi_value_iteration`, sai số của lặp giá trị co lại theo hệ số khoảng $0.92$ sau mỗi lượt quét, nhanh hơn mức bảo đảm $\gamma = 0.95$. Kể từ lượt quét 14 trở đi, chính sách tham lam của mọi bước lặp đều cố định là `pi_star`.
    1. Hãy chứng minh rằng kể từ thời điểm đó trở đi, sai số tuân theo hệ thức truy hồi tuyến tính $V_{k+1} - V^* = \gamma P_{\pi^*} (V_k - V^*)$, với $P_{\pi^*}$ là hạt nhân chuyển trạng thái dưới $\pi^*$ trong :eqref:`eq_policy_value_solve`, đồng thời sai số bằng không tại các hố băng và ô đích. Từ đó suy ra tốc độ co tiệm cận chính là bán kính phổ $\rho$ của ma trận $\gamma P_{\pi^*}$ thu hẹp trên tập trạng thái chưa kết thúc, và hãy tính $\rho$.
    1. Hãy tính $\rho$ tại $\gamma = 0.999$ bằng chính sách tối ưu ở mức chiết khấu đó, rồi dự đoán số lượt quét mà lặp giá trị cần để đạt sai số $10^{-6}$. Cận bảo đảm $\gamma^k \|V_0 - V^*\|_\infty$ đòi hỏi tới hơn $13{,}000$ lượt quét. Hãy kiểm tra dự đoán bằng `value_iteration`. Tính chất nào của FrozenLake làm cho $\rho$ nhỏ hơn $\gamma$?
    1. Quy tắc dừng $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ trong :numref:`subsec_vi_value_iteration` dừng tại lượt quét 128. Ở thời điểm đó sai số thực gấp $11.7$ lần độ biến thiên giữa hai lượt quét, thấp hơn nhiều so với hệ số $\gamma/(1-\gamma) = 19$ của chứng chỉ. Hãy chứng minh rằng một sai số co theo cấp số nhân với tỷ số $\rho$ sẽ sinh ra hệ số $\rho/(1-\rho)$. Vì sao chứng chỉ :eqref:`eq_vi_certificate` không thể dùng $\rho$ thay cho $\gamma$?
   :exlabel:`ex_value-iter-contraction-rate`

<!--en:2c72df1b-->
1. [code] **Định lượng mức cải thiện chính sách.** ● Mệnh đề cải thiện chính sách trong :numref:`subsec_vi_policy_iteration` khẳng định bước tham lam không làm giảm hàm giá trị. Đồng nhất thức dưới đây, dạng ma trận của bổ đề hiệu hiệu năng :cite:`Kakade.Langford.2002`, đo chính xác mức tăng thêm đó. Với một chính sách $\pi'$, gọi $\mathcal{T}^{\pi'}$ là toán tử đánh giá chính sách ở :eqref:`eq_policy_eval` ứng với $\pi'$, và $M_{\pi'}$ là ma trận trong Bài tập :exref:`ex_value-iter-linear-system`.
    1. Hãy chứng minh rằng với hai chính sách bất kỳ $\pi$ và $\pi'$

       $$V^{\pi'} - V^\pi = M_{\pi'} \big( \mathcal{T}^{\pi'} V^\pi - V^\pi \big),$$

       và $(\mathcal{T}^{\pi'} V^\pi - V^\pi)(s) = \sum_a \pi'(a \mid s)\, \big[ Q^\pi(s, a) - V^\pi(s) \big]$.
    1. Hãy dùng đồng nhất thức trên để chứng minh lại mệnh đề cải thiện chính sách. Hãy chỉ ra rằng mức cải thiện là ngặt tại mọi trạng thái $s$ thỏa mãn $Q^\pi(s, \pi'(s)) > V^\pi(s)$.
    1. Hãy áp dụng đồng nhất thức với $\pi^*$ đóng vai trò của $\pi$ để chứng minh $V^{\pi'} \leq V^*$ đối với mọi chính sách dừng $\pi'$, bao gồm cả các chính sách ngẫu nhiên.
    1. Hãy kiểm chứng đồng nhất thức bằng số học tại trạng thái xuất phát với $\pi$ = `uniform` và $\pi' = \pi^*$.
   :exlabel:`ex_value-iter-improvement-quantified`

<!--en:bbfc3b9e-->
1. [code] **Định hình dựa trên thế năng.** ● Mệnh đề trong :numref:`subsec_vi_shaping` nghiệm đúng với mọi hàm thế năng khi các trạng thái kết thúc là hấp thụ như trong `TabularMDP`, nhưng chỉ nghiệm đúng với những thế năng triệt tiêu tại các trạng thái kết thúc khi lượt chơi dừng hẳn tại đó như trong trình mô phỏng.
    1. Hãy cộng thêm một hằng số $c$ vào mọi phần tử của `mdp.r`, kể cả các trạng thái hấp thụ. Hãy chứng minh rằng lợi tức chiết khấu của mọi quỹ đạo đều thay đổi cùng một lượng như nhau và tìm lượng đó. Hàm thế năng hằng $\Phi$ nào thỏa mãn $\gamma \Phi(s') - \Phi(s) = c$?
    1. Bây giờ chỉ tính hằng số đó trong lúc lượt chơi đang diễn ra: chỉ cộng $c$ vào $r(s, a)$ tại các trạng thái chưa kết thúc. Với $c \in \{-0.02, -0.01, 0.01, 0.05\}$, hãy tìm chính sách tối ưu bằng `value_iteration`, rồi báo cáo hành động của nó tại trạng thái 0, giá trị của nó dưới phần thưởng gốc qua `mdp.policy_value`, và xác suất chạm đích trong vòng 100 bước tính như trong :numref:`subsec_vi_slippery_ice`. Hãy giải thích tác động của từng dấu âm/dương của $c$ thông qua thế năng hằng và điều kiện tại trạng thái kết thúc.
    1. Hãy thay khoản thưởng phụ tiến gần đích của `shaped` bằng hàm thế năng $\Phi(s) = -0.3\, \ell(s)$, với $\ell$ là khoảng cách Manhattan `dist`, rồi lấy trung bình phần thưởng định hình qua trạng thái kế tiếp, thu được tại mọi trạng thái

        $$\tilde r(s, a) = r(s, a) + \sum_{s'} P(s' \mid s, a)\,[\gamma \Phi(s') - \Phi(s)].$$

       Hãy kiểm tra rằng các giá trị $\tilde V$ do `value_iteration` trả về thỏa mãn $\tilde V(s) = V^*(s) - \Phi(s)$ tại mọi trạng thái, và rằng chính sách tối ưu sau định hình đạt đúng cùng giá trị dưới phần thưởng gốc như `pi_star`; tại ô 6 nơi lệnh *sang trái* và *sang phải* hòa điểm, hai chính sách có thể chọn khác nhau. Sau đó hãy bỏ số hạng định hình tại các trạng thái kết thúc giống như cách một trình mô phỏng dừng tại đó, rồi tính lại giá trị của chính sách tối ưu mới dưới phần thưởng gốc. Cuối cùng hãy đặt $\Phi$ bằng không tại các trạng thái kết thúc rồi lặp lại phép kiểm tra.

    *Phỏng theo Sutton và Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Bài tập 3.15 và 3.16.*
   :exlabel:`ex_mdp-reward-design-its-failure`

<!--en:9a9f64f2-->
1. [extended] **Ngân sách phép cập nhật ngược.** ●● Lặp chính sách trong :numref:`subsec_vi_policy_iteration` chỉ cần hai vòng, mỗi vòng giải chính xác một hệ tuyến tính, trong khi lặp giá trị cần tới 164 lượt quét để chứng nhận hội tụ. Khi số trạng thái lớn, việc giải hệ trực tiếp trở nên quá đắt đỏ nên khâu đánh giá được thay bằng các lượt quét lặp. Hãy đo chi phí theo số *phép cập nhật ngược*: một phép cập nhật ngược định giá biểu thức ngoặc vuông của :eqref:`eq_value_iteration` cho một cặp trạng thái–hành động, nên một lượt quét lặp giá trị tốn $|\mathcal{S}||\mathcal{A}|$ phép cập nhật ngược còn một lượt quét đánh giá chính sách tất định chỉ tốn $|\mathcal{S}|$. *Lặp chính sách cải biên* :cite:`Puterman.1994` nội suy giữa hai thuật toán này. Thuật toán bắt đầu từ $U_0 = 0$. Vòng thứ $k$ thực hiện một lượt quét lặp giá trị (đồng thời thu được chính sách tham lam $\pi_k$ theo $U_k$), tiếp nối bởi $m$ lượt quét :eqref:`eq_policy_eval` cho $\pi_k$ xuất phát từ bảng hiện tại. Với toán tử $\mathcal{T}^{\pi_k}$ của :eqref:`eq_policy_eval`, mỗi vòng viết gọn là $U_{k+1} = (\mathcal{T}^{\pi_k})^{m+1} U_k$. Khi $m = 0$ đó chính là lặp giá trị, và khi $m \to \infty$ thuật toán trở thành lặp chính sách.
    1. Gọi $V_k = \mathcal{T}^k U_0$ là dãy lặp của lặp giá trị. Hãy chứng minh rằng $\mathcal{T} U_0 \geq U_0$ kéo theo $V_k \leq U_k \leq U_{k+1} \leq V^*$ với mọi $k$ và mọi $m$, đồng thời kiểm tra giả thiết đó thỏa mãn trên FrozenLake. Từ đó suy ra rằng sau cùng một số vòng, lặp chính sách cải biên không bao giờ nằm xa $V^*$ hơn lặp giá trị.
    1. Hãy lập trình lặp chính sách cải biên và vẽ đồ thị sai số $\|U - V^*\|_\infty$ của bảng hiện tại $U$ sau mỗi lượt quét theo tổng số phép cập nhật ngược tích lũy cho $m \in \{0, 1, 5, 20, 100\}$ trên bản đồ trơn trượt $4 \times 4$ và $8 \times 8$ ở $\gamma = 0.95$.
    1. Hãy giải thích hình dạng các đường cong khi $m$ lớn. Vì sao sai số lại chững lại ở quãng giữa các bước cập nhật tham lam?
    1. Hãy lặp lại ý b ở $\gamma = 0.99$. Giá trị $m$ giúp chạm ngưỡng sai số $10^{-6}$ với ít phép cập nhật ngược nhất dịch chuyển theo chiều nào khi $\gamma \to 1$?
   :exlabel:`ex_value-iter-backup-budgets`

<!--en:ce0b2b04-->
[Thảo luận](https://d2l.discourse.group/t/36795)

<!--en:1b62fa42-->
Quy hoạch động<br>**giá trị trạng thái và hành động · phương trình kỳ vọng và tối ưu Bellman · ánh xạ co và chứng chỉ dừng · lặp chính sách · điều khiển ngại rủi ro**

<!--en:555c188b-->
::: {.slide title="Vì sao khoảng cách cục bộ thất bại trên mặt băng trơn"}

<!--en:b0445376-->
[Động lực và mô hình tư duy]{.kicker}

<!--en:8da6cdaa-->
Trên băng êm, đi theo lộ trình ngắn nhất dài 6 nước luôn về tới đích; trên băng trơn, cũng chính sách lộ trình ngắn nhất ấy chỉ thành công vỏn vẹn **$4.5\%$** số lượt chơi:

<!--en:bf686d10-->
- **Quyết định đa giai đoạn ràng buộc lẫn nhau:** Tại ô 9, lệnh sang *phải* tiến gần đích hơn trên băng êm, nhưng trên băng trơn lại trượt lọt xuống hố 5 một trên ba số lần.

<!--en:b83836a8-->
- **An toàn đánh đổi lấy độ trễ:** Lệnh đi *xuống* không bao giờ rơi vào hố 5, nhưng lại trượt ngang sang ô 8 hoặc 10 hai trên ba số lần.

<!--en:322d3848-->
- **Nhận xét cốt lõi của Bellman:** Không thể xếp hạng hành động theo khoảng cách một bước; ta phải chấm điểm mỗi ô bằng tổng lợi tức tương lai còn có thể thu về từ ô đó.

<!--en:3bb12176-->
::: {.slide title="Hàm giá trị trạng thái và hàm giá trị hành động"}

<!--en:92fe9cf1-->
[Chấm điểm các trạng thái và lệnh điều khiển]{.kicker}

<!--en:3889dc13-->
- **Diễn giải trên FrozenLake:** $V^\pi(s)$ là xác suất về tới đích xuất phát từ $s$, được đánh trọng số $\gamma^t$ ứng với bước chạm đích $t$.

<!--en:cde3de2b-->
- **Giá trị hành động $Q^\pi(s, a)$:** Cam kết chọn hành động $a$ tại bước $0$ rồi đi theo $\pi$ từ đó về sau, thỏa mãn $V^\pi(s) = \sum_a \pi(a \mid s) Q^\pi(s, a)$.

<!--en:66b77e0a-->
::: {.slide title="Phương trình kỳ vọng Bellman và cập nhật ngược tensor"}

<!--en:34c79b0f-->
[Nhìn trước đệ quy một bước]{.kicker}

<!--en:ac872332-->
Tách quỹ đạo ngay sau bước đầu tiên và áp dụng tính chất Markov biến tổng tầm vô hạn thành hệ phương trình tuyến tính liên kết giữa các trạng thái lân cận:

<!--en:2ce38032-->
- **Biểu thức ngoặc cập nhật ngược một bước:** Với mọi vector giá trị $\mathbf{V} \in \mathbb{R}^{|\mathcal{S}|}$, phép nhìn trước trên toàn bộ các cặp $(s, a)$ rút gọn thành một tích ma trận–vector duy nhất:

<!--en:f651b358-->
::: {.slide title="Hệ phương trình tối ưu Bellman"}

<!--en:dcdc949b-->
[Đặc trưng hóa lối chơi tối ưu]{.kicker}

<!--en:d7967fea-->
- **Tính tối ưu trên giá trị hành động:** $Q^*(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \max_{a'} Q^*(s', a')$.

<!--en:51cf7fc7-->
- **Trích xuất dựa trên mô hình so với không dùng mô hình:** Trích xuất $\pi^*$ từ $V^*$ cần nhìn trước một bước bằng $P$ và $r$, trong khi $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$ không cần mô hình.

<!--en:087c261e-->
::: {.slide title="Trực quan hóa cập nhật ngược Bellman chính xác và lấy mẫu"}

<!--en:2f96d869-->
[Sơ đồ cây cập nhật ngược]{.kicker}

<!--en:54c6716a-->
Mọi phương trình Bellman đều lắp ghép giá trị tại nút gốc từ các giá trị nằm thấp hơn nó một bước:

<!--en:d1e1c032-->
- **Kỳ vọng so với tối ưu (a–c):** $V^\pi$ và $Q^\pi$ lấy trung bình theo hành động chính sách $\pi(a \mid s)$, trong khi toán tử tối ưu thay trung bình hành động bằng $\max_a$ (vẽ bằng hình cung tròn).

<!--en:60cb5163-->
- **Cập nhật ngược lấy mẫu (d):** Khi chưa biết $P$ (§{sec_qlearning}), thuật toán học đi theo duy nhất nhánh chuyển tiếp thực tế quan sát được (màu lam) thay vì lấy tổng theo $P(s' \mid s, a)$.

<!--en:664cb022-->
::: {.slide title="Lặp giá trị: quét toán tử Bellman"}

<!--en:19e495e0-->
[Lặp điểm bất động]{.kicker}

<!--en:eb14323f-->
**Toán tử tối ưu Bellman** $\mathcal{T}$ ánh xạ mọi bảng giá trị $V$ sang giá trị nhìn trước một bước tốt nhất $(\mathcal{T}V)(s) = \max_a \big[r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')\big]$:

<!--en:0712e503-->
- **Đặc trưng điểm bất động:** Bảng giá trị tối ưu $V^*$ thỏa mãn $V^* = \mathcal{T}V^*$; lặp giá trị xuất phát từ $V_0 = \mathbf{0}$ và áp dụng liên tiếp $V_{k+1} = \mathcal{T}V_k$.

<!--en:aed428c2-->
::: {.slide title="Lan truyền mặt sóng trên mặt băng êm"}

<!--en:7293394c-->
[Giới hạn đường đi ngắn nhất tất định]{.kicker}

<!--en:d537fd9b-->
Khi chuyển trạng thái là tất định, lặp giá trị lan truyền các giá trị chính xác ngược từ đích về theo từng vành đai sau mỗi lượt quét:

<!--en:a84e6853-->
- **Giá trị dạng đóng trên băng êm:** Một ô có đường đi ngắn nhất vòng qua các hố tốn $j$ nước đi mang giá trị chính xác $V^*(s) = \gamma^{j-1}$.

<!--en:64155355-->
- **Kết thúc hữu hạn sau 6 lượt quét:** Lượt quét $k$ chốt xong mọi ô ở khoảng cách $k$; ô xuất phát ($j = 6$) giữ giá trị $0$ trong năm lượt quét đầu rồi khóa vào $\gamma^5 = 0.774$ ở lượt quét 6.

<!--en:052ba08a-->
- **Vì sao băng trơn cần giải tích hội tụ:** Các cú trượt ngẫu nhiên tạo ra chu trình (như $14 \leftrightarrow 13$), làm ràng buộc mọi trạng thái lại với nhau qua vô hạn lượt quét.

<!--en:d2d8b543-->
::: {.slide title="Tính co của toán tử Bellman theo chuẩn cực đại"}

<!--en:d1b75494-->
[Vì sao lặp giá trị luôn hội tụ]{.kicker}

<!--en:67832d9a-->
Trong chuẩn cực đại $\|V\|_\infty = \max_s |V(s)|$, toán tử $\mathcal{T}$ thu hẹp khoảng cách giữa hai bảng giá trị bất kỳ đi ít nhất thừa số $\gamma$:

<!--en:9ad3ea62-->
- **Chứng minh qua hai bất đẳng thức:** Thứ nhất, lấy trung bình theo $P(\cdot \mid s, a)$ không thể vượt quá $\max_{s'} |V(s') - V'(s')|$; thứ hai, $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$.

<!--en:45740789-->
- **Các hình cầu lồng nhau theo cấp số nhân:** Xuất phát ở khoảng cách $r_0 = \|V_0 - V^*\|_\infty$, lượt quét thứ $k$ nằm gọn trong hình vuông chuẩn cực đại bán kính $\gamma^k r_0$ quanh $V^*$.

<!--en:792cbb83-->
::: {.slide title="Tính duy nhất, tốc độ hội tụ và chứng chỉ sai số"}

<!--en:52f43092-->
[Bốn hệ quả của tính co]{.kicker}

<!--en:f7f52528-->
1. **Điểm bất động duy nhất:** $V = \mathcal{T}V$ và $V' = \mathcal{T}V'$ kéo theo $V = V' = V^*$.

<!--en:f403a5dc-->
2. **Suy giảm cấp số nhân:** Sai số $e_k \leq \gamma^k e_0$ co lại theo thừa số $\gamma$ sau mỗi lượt quét.

<!--en:c01a676b-->
3. **Chứng chỉ dừng quan sát được:** Chặn khoảng cách thực bằng hai bước lặp liên tiếp nhân với hệ số tầm nhìn $\gamma/(1-\gamma)$.

<!--en:e217d5e1-->
::: {.slide title="Giá trị và chính sách tối ưu: mặt băng êm so với băng trơn" layout="tight"}

<!--en:7194fcf9-->
[Giải chính xác bài toán FrozenLake]{.kicker}

<!--en:227b84e0-->
Chạy lặp giá trị trên FrozenLake trơn trượt giải đáp câu hỏi ở ô 9 và cho thấy các cú trượt ngẫu nhiên làm thay đổi hành vi tối ưu mạnh mẽ đến mức nào:

<!--en:5a4d2891-->
- **Sự an toàn thắng thế tại ô 9:** $Q^*(9, \textrm{down}) = 0.375$ đánh bại $Q^*(9, \textrm{right}) = 0.289$; tránh được hố 5 hoàn toàn xứng đáng với việc bị trượt ngang hai trên ba lần.

<!--en:bd399c64-->
- **Giá trị giảm ở khắp mọi nơi:** Trơn trượt kéo giá trị trạng thái đầu $V^*(s_0)$ từ $0.774$ xuống $0.180$, và ngay cả ô 14 kề sát đích cũng giảm từ $1.000$ xuống $0.724$.

<!--en:91639a44-->
::: {.slide title="Hội tụ thực nghiệm so với các quy tắc dừng" layout="tight"}

<!--en:5293367e-->
[Chứng nhận độ chính xác]{.kicker}

<!--en:5ac981b8-->
Đối chiếu khoảng cách thực $\|V_k - V^*\|_\infty$ với cận tiên nghiệm $\gamma^k e_0$ và chứng chỉ quan sát được làm lộ rõ một cạm bẫy phổ biến khi dừng lặp:

<!--en:e568236a-->
- **Dừng theo độ biến thiên thô là quá sớm:** Dừng ngay khi $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ sẽ ngắt ở lượt quét 128, nơi sai số thực vẫn còn $1.1 \times 10^{-5}$ (cao gấp $11\times$ dung sai).

<!--en:e2bcfc15-->
- **Độ tin cậy của chứng chỉ:** Chờ tới khi $\frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ sẽ dừng ở lượt quét 164, chỉ 6 lượt quét sau khi sai số thực cắt qua mốc $10^{-6}$ ở lượt quét 158.

<!--en:8e5a53e1-->
::: {.slide title="Đánh giá chính sách: quét lặp so với giải hệ tuyến tính trực tiếp" layout="tight"}

<!--en:5ceb004b-->
[Chấm điểm một chính sách cố định]{.kicker}

<!--en:7b898573-->
- **Hệ phương trình Bellman tuyến tính:** Dưới một chính sách cố định $\pi$, $V^\pi = r_\pi + \gamma P_\pi V^\pi$ với $P_\pi(s' \mid s) = \sum_a \pi(a \mid s)P(s' \mid s, a)$.

<!--en:f74ed5d1-->
- **Giải ma trận chính xác:** Với $\gamma < 1$, $V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ tìm ra ngay giá trị xuất phát của chính sách đều $V(s_0) = 0.0078$ chỉ bằng một lần giải hệ $O(|\mathcal{S}|^3)$.

<!--en:34bf1fdc-->
::: {.slide title="Đánh giá chính sách: quét lặp so với giải hệ tuyến tính trực tiếp (mã nguồn)" layout="tight"}

<!--en:5ceb004b-2-->
[Chấm điểm một chính sách cố định]{.kicker}

<!--en:1ef322e5-->
::: {.slide title="Cải thiện chính sách và lặp chính sách"}

<!--en:a68c6885-->
[Vòng lặp cải thiện đơn điệu của Howard]{.kicker}

<!--en:b2d65eab-->
Hành động tham lam theo $V^\pi$ qua $\pi'(s) = \mathrm{argmax}_a Q^\pi(s, a)$ bảo đảm cải thiện đơn điệu $V^{\pi'}(s) \geq V^\pi(s)$ tại mọi trạng thái:

<!--en:ffe9bd9d-->
- **Chứng minh qua tính đơn điệu:** Tính tham lam bảo đảm $\mathcal{T}^{\pi'}V^\pi = \mathcal{T}V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$; áp dụng lặp lại toán tử đơn điệu $\mathcal{T}^{\pi'}$ cho $V^\pi \leq (\mathcal{T}^{\pi'})^k V^\pi \to V^{\pi'}$.

<!--en:c9296845-->
- **Điều kiện dừng an toàn khi hòa điểm:** Dừng khi $\max_a Q^\pi(s, a) \leq V^\pi(s) + \varepsilon$ ở mọi nơi, thay vì kiểm tra chỉ số `argmax` có đổi hay không (vốn có thể lặp vô tận tại các ô hòa điểm như ô 6).

<!--en:089ab257-->
::: {.slide title="Lặp chính sách tổng quát (GPI)"}

<!--en:e8a031aa-->
[Đan xen giữa đánh giá và cải thiện]{.kicker}

<!--en:e8e7fa98-->
Lặp chính sách và lặp giá trị là hai thái cực của **lặp chính sách tổng quát**, cơ chế luân phiên các bước đánh giá giá trị hướng tới $V^\pi$ với các bước cải thiện tham lam hướng tới $\textrm{greedy}(V)$:

<!--en:2e221f6d-->
- **Lặp chính sách:** Hoàn tất đánh giá chính xác ($V = V^\pi$) trước mỗi bước tham lam; trên FrozenLake, ngay bước tham lam đầu tiên trên giá trị của chính sách đều đã cho ra $\pi^*$ (tổng cộng 2 lần giải hệ).

<!--en:e7b054f2-->
- **Lặp giá trị:** Chỉ thực hiện một lượt quét đánh giá trước khi cải thiện; dù việc chứng nhận $V^*$ cần 164 lượt quét ($10{,}496$ phép cập nhật ngược), chính sách tham lam của nó đã khóa vào $\pi^*$ ngay từ lượt quét 14 ($896$ phép cập nhật ngược).

<!--en:3966e81e-->
::: {.slide title="Chính sách tối ưu có xét trơn trượt đánh bại đường ngắn nhất với tỷ số 16 trên 1"}

<!--en:f45c4686-->
[Tỷ lệ thành công chính xác so với Monte Carlo]{.kicker}

<!--en:96b69d9c-->
Đánh giá các chính sách qua 100 lượt quét tại $\gamma = 1$ cho ra xác suất chính xác chạm đích trong giới hạn 100 bước của Gymnasium, khớp với kết quả mô phỏng Monte Carlo 2000 lượt chơi:

<!--en:020fd65c-->
- **Khoảng cách sống còn khổng lồ:** Chính sách tối ưu có xét trượt $\pi^*$ tới đích trong **$73.0\%$** số lượt chơi, so với chỉ **$4.5\%$** của đường đi ngắn nhất trên băng êm và **$1.4\%$** của đi ngẫu nhiên.

<!--en:6efb5c1a-->
::: {.slide title="Vì sao chính sách tối ưu lại bước ra xa khỏi đích"}

<!--en:319135b6-->
[Phân tích rủi ro qua từng ô]{.kicker}

<!--en:2c7b8016-->
Giải hệ $(I - P_\pi^\top)\,\mathbf{v} = \mathbf{e}_{s_0}$ tìm số lượt ghé thăm kỳ vọng trước khi kết thúc giúp chỉ rõ chính xác những vị trí làm lượt chơi rơi xuống hố:

<!--en:890dbc6a-->
- **Đâm vào tường làm lá chắn:** Ở năm ô (0, 1, 3, 4, 14), $\pi^*$ ra lệnh *đâm vào tường* để hướng chủ định đứng yên tại chỗ còn cả hai hướng trượt vuông góc đều tránh xa hố băng.

<!--en:027d43c0-->
- **Hướng ra xa khỏi đích:** Ở bốn ô (2, 6, 8, 10), $\pi^*$ chỉ hướng ra xa đích, kéo rủi ro rơi hố trong một bước về $0$ ở mọi nơi ngoại trừ ô 6 (bị kẹp giữa hai hố 5 và 7), nơi diễn ra toàn bộ $22\%$ số lần rơi của nó.

<!--en:9b643a1a-->
::: {.slide title="Khoản thưởng phụ ngây thơ khi tiến gần đích làm hỏng lối chơi tối ưu ra sao"}

<!--en:b6946204-->
[Kiểm chứng định hình phần thưởng]{.kicker}

<!--en:1795567c-->
Chạy lặp giá trị trên MDP đã định hình $\tilde{r}(s, a) = r(s, a) + b \sum_{s'} P(s' \mid s, a)\mathbf{1}(\ell(s') < \ell(s))$ chứng minh rằng các khoản thưởng tiến độ ngây thơ phá hỏng $\pi^*$ trên mặt băng trơn:

<!--en:e4faffb7-->
- **Đi vòng lặp thảm họa ($b = 0.3$):** Chính sách tối ưu sau định hình ra lệnh *sang trái* (`<`) ngay tại ô 14 để lùi về ô 13 cày tiền thưởng phụ, thu giá trị định hình $2.15$ nhưng **giá trị đích thực sự bằng $0.000$**.

<!--en:d001c7e5-->
- **Tính bất biến dựa trên thế năng (Ng và cộng sự, 1999):** Định hình qua $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$ chỉ làm dịch giá trị của mọi chính sách đi cùng một lượng $-\Phi(s)$ ($\tilde{V}^\pi = V^\pi - \Phi$), giữ $\pi^*$ hoàn toàn bất biến.

<!--en:95ccbec2-->
::: {.slide title="Kiểm tra khái niệm: phương trình Bellman và tính co"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:7e2f748c-->
Hãy giải ba câu hỏi về quy hoạch động sau đây:

<!--en:279e30a8-->
1. **Phương trình Bellman tại ô 14:** Ô 14 nằm ngay bên trái ô đích sát bức tường đáy. Nếu chính sách $\pi$ ra lệnh đi *xuống dưới* tại ô 14, hãy viết phương trình kỳ vọng Bellman cho $V^\pi(14)$ theo $V^\pi(13)$ và $V^\pi(14)$.

<!--en:09bf1316-->
2. **Tính co và chứng chỉ sai số:** Nếu $\gamma = 0.95$ và hai lượt quét lặp giá trị liên tiếp thỏa mãn $\|V_k - V_{k-1}\|_\infty = 10^{-5}$, chứng chỉ sai số đặt cận trên bằng bao nhiêu lên $\|V_k - V^*\|_\infty$?

<!--en:37a95d2a-->
3. **Giá trị hành động so với giá trị trạng thái:** Một khi đã hội tụ về các bảng tối ưu, vì sao tác nhân có thể hành động tối ưu trực tiếp từ $Q^*$ mà không cần biết $P(s' \mid s, a)$, trong khi muốn hành động từ $V^*$ vẫn buộc phải biết $P$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:8f71996d-->
1. Ra lệnh đi *xuống dưới* sẽ đâm vào tường đáy (ở lại ô 14), trượt sang trái về ô 13, hoặc trượt sang phải vào đích (thưởng 1, giá trị tiếp theo bằng 0) với xác suất mỗi nhánh $1/3$: $V^\pi(14) = \frac{1}{3} + \frac{\gamma}{3}[V^\pi(13) + V^\pi(14)]$.

<!--en:b1dfe87c-->
2. Theo bất đẳng thức chứng chỉ, $\|V_k - V^*\|_\infty \leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty = 19 \times 10^{-5} = 1.9 \times 10^{-4}$.

<!--en:b1226b0e-->
3. Vì $Q^*(s, a)$ đã tính sẵn trung bình qua phân phối chuyển trạng thái $P(\cdot \mid s, a)$ nên trích xuất tham lam chỉ đơn giản là $\mathrm{argmax}_a Q^*(s, a)$, trong khi dùng $V^*$ vẫn đòi hỏi phải tính $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V^*(s')$.

<!--en:ab5fb31e-->
::: {.slide title="Tóm tắt: các phương pháp quy hoạch động"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:4f8b270a-->
| Phương pháp / toán tử | Công thức cập nhật toán học | Chi phí tính toán và bảo đảm lý thuyết |

<!--en:075d9f66-->
| **Kỳ vọng Bellman $\mathcal{T}^\pi$** | $(\mathcal{T}^\pi V)(s) = \sum_a \pi(a \mid s)[r + \gamma \sum_{s'} P V(s')]$ | Phép co tuyến tính hệ số $\gamma$; điểm bất động $V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ |

<!--en:c0cccee4-->
| **Tối ưu Bellman $\mathcal{T}$** | $(\mathcal{T}V)(s) = \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')]$ | Phép co phi tuyến hệ số $\gamma$ trong $\|\cdot\|_\infty$; điểm bất động duy nhất $V^*$ |

<!--en:d9315a92-->
| **Lặp giá trị** | $V_{k+1} = \mathcal{T}V_k$ từ $V_0 = \mathbf{0}$ | $O(|\mathcal{S}|^2|\mathcal{A}|)$ mỗi lượt quét; sai số $\leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty$ |

<!--en:e0ca16e9-->
| **Lặp chính sách** | Giải $V^{\pi_k} = \mathcal{T}^{\pi_k}V^{\pi_k}$, đặt $\pi_{k+1} = \mathrm{argmax}_a Q^{\pi_k}$ | $O(|\mathcal{S}|^3)$ mỗi lần giải chính xác; hội tụ sau 2 vòng ngoài trên mặt hồ |

<!--en:93c77c3d-->
| **Định hình thế năng** | $\tilde{r}(s, a, s') = r(s, a) + \gamma\Phi(s') - \Phi(s)$ | Dịch chuyển $\tilde{Q}^*(s, a) = Q^*(s, a) - \Phi(s)$, bảo toàn chính xác $\pi^*$ |
