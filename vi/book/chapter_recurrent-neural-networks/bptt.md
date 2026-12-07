<!--en:7c88427c-->
# Lan truyền ngược qua thời gian

<!--en:b330af27-->
Các thí nghiệm với mô hình ngôn ngữ RNN trong :numref:`sec_rnn-scratch` đã để lại cho chúng ta hai phát hiện thực nghiệm đáng chú ý: nếu không gọt gradient, phần lớn các lần huấn luyện đều mất ổn định; khi có gọt gradient, quá trình huấn luyện hội tụ ổn định, thế nhưng mạng sau khi học lại chỉ sử dụng vài token cuối cùng trong cửa sổ ngữ cảnh dài 32 token của nó. Cả hai hiện tượng bắt nguồn từ đúng cùng một gốc rễ toán học. Vì mạng hồi tiếp áp dụng lặp đi lặp lại cùng một ma trận trọng số tại mọi bước thời gian, bất kỳ gradient nào lan truyền ngược qua chuỗi đều bị nhân liên tiếp với ma trận Jacobi trạng thái ở từng bước. Qua nhiều bước, các nhân tử này nhân dồn lên giống hệt như lãi kép, khiến gradient phình to hoặc co nhỏ theo cấp số nhân.

<!--en:fd67a699-->
Ngay cả một hệ thức truy hồi vô hướng $h_t = w_\textrm{h} h_{t-1} + x_t$ cũng cho thấy rõ lý do: khai triển ra được $h_t = \sum_{s \leq t} w_\textrm{h}^{t-s} x_s$, nên $\partial h_t / \partial h_{t-k} = w_\textrm{h}^k$. Qua bốn mươi bước, $w_\textrm{h} = 0.9$ làm co gradient xuống còn $0.9^{40} \approx 0.015$, trong khi $w_\textrm{h} = 1.1$ thổi phồng nó lên tới $1.1^{40} \approx 45$. Gradient bùng nổ làm mất ổn định quá trình tối ưu hóa ngay tức khắc, buộc ta phải gọt chặn các bước cập nhật; ngược lại, gradient tiêu biến diễn ra âm thầm nhưng dai dẳng và nguy hiểm hơn, làm suy yếu tín hiệu lỗi từ các token ở xa cho tới khi mô hình không còn khả năng học các mối phụ thuộc tầm xa.

<!--en:0e1ad48c-->
Việc tính gradient trong RNN không đòi hỏi thuật toán vi phân mới nào: ta trải hệ thức truy hồi ra theo trục thời gian thành một mạng truyền thẳng sâu dùng chung trọng số rồi áp dụng lan truyền ngược tiêu chuẩn (:numref:`sec_backprop`), quy trình được gọi là *lan truyền ngược qua thời gian* (backpropagation through time, BPTT) :cite:`Werbos.1990`. Dưới đây, chúng ta suy dẫn trực tiếp công thức truy hồi ngược dưới dạng ma trận, đo xem thực tế gradient truyền đi được bao xa bên trong mạng RNN đã huấn luyện từ :numref:`sec_rnn-scratch` và khảo sát kỹ thuật lan truyền ngược qua thời gian bị cắt xén.

<!--en:599549e0-->
## Tiêu biến và bùng nổ gradient

<!--en:aad65e67-->
Hãy xét một mạng RNN được trải ra trên $T$ bước thời gian với các tham số hồi tiếp dùng chung và mất mát trung bình trên chuỗi $L = \frac{1}{T}\sum_{t=1}^T l(\mathbf{y}_t,
\mathbf{o}_t)$. Lan truyền ngược xử lý việc chia sẻ trọng số bằng cách cộng tổng các đóng góp gradient cục bộ từ mọi bước thời gian nơi ma trận trọng số đó xuất hiện. Để nhìn rõ cấu trúc của lượt truyền ngược một cách tường minh nhất, hãy lấy mạng RNN của :numref:`sec_rnn` và tạm thời bỏ qua các hệ số điều chỉnh cùng hàm phi tuyến $\tanh$ (ta sẽ đưa $\tanh$ trở lại ngay sau đó). Trên một minibatch gồm $b$ chuỗi với đầu vào tại mỗi bước $\mathbf{X}_t \in \mathbb{R}^{b\times d}$, mạng RNN tuyến tính tính

<!--en:c8d44cc2-->
với $\mathbf{W}_\textrm{xh}\in\mathbb{R}^{d\times h}$, $\mathbf{W}_\textrm{hh}\in\mathbb{R}^{h\times h}$ và $\mathbf{W}_\textrm{hq}\in\mathbb{R}^{h\times q}$. :numref:`fig_rnn_bptt` minh họa ba bước thời gian trải phẳng của mạng này, biểu diễn luồng truyền xuôi bằng màu xám và luồng truyền ngược bằng màu đỏ.

<!--en:cc9edc8c-->
![Lượt truyền xuôi (xám) và lượt truyền ngược (đỏ) của mạng RNN tuyến tính trải ra trên ba bước thời gian. Gradient đi tới mỗi trạng thái ẩn (trừ trạng thái cuối cùng) là tổng của hai mũi tên đỏ: một mũi tên đi từ chính đầu ra của nó qua $\mathbf{W}_\textrm{hq}^\top$, và một mũi tên đi từ trạng thái kế tiếp qua $\mathbf{W}_\textrm{hh}^\top$.](../img/mdl-rnn-bptt.svg)

<!--en:483c38e1-->
Đặt $\mathbf{G}_t = \partial L/\partial \mathbf{H}_t$ là gradient của tổng hàm mất mát theo $\mathbf{H}_t$. Vì $\mathbf{H}_t$ đi vào cả đầu ra tức thời $\mathbf{O}_t$ lẫn trạng thái ẩn kế tiếp $\mathbf{H}_{t+1}$, đồng thời lan truyền ngược qua phép nhân bên phải tương ứng với nhân cho ma trận trọng số chuyển vị (:numref:`sec_backprop`), nên $\mathbf{G}_t$ tuân theo hệ thức truy hồi ngược

<!--en:73cf4fb4-->
tương ứng với hai mũi tên đỏ đi vào mỗi trạng thái ẩn trong :numref:`fig_rnn_bptt`. Khai triển ngược :eqref:`eq_bptt_partial_L_ht_recur` từ $\mathbf{G}_T$ lùi dần về $\mathbf{G}_t$ cho ta

<!--en:8dd8a3d1-->
Như vậy, mất mát ở bước tương lai $j$ truyền thông tin ngược về trạng thái cách đó $k = j - t$ bước thông qua lũy thừa bậc $k^\textrm{th}$ của $\mathbf{W}_\textrm{hh}^\top$ (đối với phép chuyển tiếp phi tuyến tổng quát $\mathbf{H}_t = g(\mathbf{H}_{t-1}, \mathbf{X}_t, \mathbf{W}_\textrm{hh})$, lũy thừa ma trận này được thay bằng tích của $j - t$ ma trận Jacobi trạng thái trung gian $\prod_{i=t+1}^j \partial \mathbf{H}_i / \partial \mathbf{H}_{i-1}$). Một khi $\mathbf{G}_1, \ldots, \mathbf{G}_T$ đã được tính xong chỉ qua một lượt quét ngược duy nhất, gradient theo các tham số đơn giản là tổng của mỗi bước một tích ngoài:

<!--en:d041f7cf-->
Như đã thấy trong :numref:`subsec_lin-alg-eigenvalues` và :numref:`sec_numerical_stability`, nâng một ma trận lên lũy thừa bậc $k^\textrm{th}$ sẽ nhân mỗi vector riêng với $\lambda^k$. Gọi $\rho$ là *bán kính phổ* (giá trị $|\lambda|$ lớn nhất) của $\mathbf{W}_\textrm{hh}$, chuẩn của $(\mathbf{W}_\textrm{hh}^\top)^k$ tiệm cận co giãn theo $\rho^k$: khi $\rho < 1$, đóng góp từ các bước ở xa tiêu biến theo hàm mũ; khi $\rho > 1$, chúng bùng nổ theo hàm mũ. Đưa hàm kích hoạt $\tanh$ trở lại sẽ nhân từng phần tử của gradient truyền ngược tại mỗi bước với đạo hàm cục bộ $1 - \mathbf{H}_t^2 \in (0, 1]$ trước khi nhân với $\mathbf{W}_\textrm{hh}^\top$. Vì $1 - h^2 \leq 1$, hàm $\tanh$ không bao giờ khuếch đại gradient mà còn kéo mạnh về phía tiêu biến mỗi khi các nút ẩn bão hòa gần $\pm 1$, tuy vẫn cho phép xảy ra bùng nổ nếu $\mathbf{W}_\textrm{hh}$ đủ lớn và các kích hoạt nằm gần số không.

<!--en:7c396b80-->
Hãy đo xem điều gì thực sự diễn ra bên trong mô hình ngôn ngữ đã huấn luyện từ :numref:`sec_rnn-scratch`. Trước hết ta nạp tập dữ liệu `TimeMachine` với các cửa sổ dài 32 token.

<!--en:5361699a-->
Tiếp theo, ta khởi tạo mô hình ngôn ngữ hồi tiếp viết từ đầu `RNNLMScratch` với chiều embedding $d = 512$, kích thước ẩn $h = 128$ và dropout.

<!--en:d30b4af5-->
Ta huấn luyện `model` trong 10 epoch với tốc độ học `lr=4` và gọt gradient toàn cục ở ngưỡng `gradient_clip_val=1`.

<!--en:a1dd3f4d-->
Để thăm dò dòng chảy gradient trên chân trời dài hơn, ta lấy mẫu 256 đoạn kiểm định ngẫu nhiên `seqs` có độ dài $L = 64$ (gấp đôi cửa sổ huấn luyện) kèm các token kế tiếp `targets` của chúng.

<!--en:5ad30106-->
Bây giờ ta chạy xuôi `model.rnn` qua `seqs` để thu thập toàn bộ 64 trạng thái ẩn theo từng bước vào `H`, các `logits` tại bước cuối cùng cũng như hai ma trận trọng số `W_hh` và `W_hq`.

<!--en:a90e6313-->
Xuất phát từ gradient mất mát tại bước cuối cùng $\partial L_L / \partial
\mathbf{O}_L = \textrm{softmax}(\mathbf{O}_L) - \mathbf{Y}_L$, ta bước lùi dần qua thời gian theo công thức $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 -
\mathbf{H}_t^2))\mathbf{W}_\textrm{hh}^\top$ và vẽ trung bình nhân của chuẩn gradient tương đối $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ theo hàm của độ trễ $k$.

<!--en:ba77ea2b-->
Mặc dù ma trận $\mathbf{W}_\textrm{hh}$ sau huấn luyện có bán kính phổ gần bằng $1.8$ (mức chắc chắn sẽ gây bùng nổ trong một hệ truy hồi thuần tuyến tính), gradient thực tế lại tiêu biến rất nhanh: nó tụt xuống dưới 1% chuẩn ban đầu chỉ trong khoảng tám bước và co nhỏ xuống chỉ còn vài phần tỷ sau 32 token. Mỗi bước truyền ngược chỉ giữ lại được hơn một nửa chuẩn gradient đôi chút (giá trị in ra tại độ trễ 8 cho $0.008^{1/8} \approx 0.55$), rất sát với ước tính sơ bộ $1.8 \times 0.27 \approx 0.5$ khi lấy bán kính phổ nhân với đạo hàm trung bình của hàm $\tanh$. Tốc độ suy giảm này hoàn toàn nhất quán với phát hiện ở :numref:`sec_rnn-scratch` rằng mất mát kiểm định theo vị trí đi ngang chỉ sau hai hoặc ba token ngữ cảnh, nhưng bản thân nó chưa chứng minh tiêu biến gradient là nguyên nhân duy nhất. Tại độ trễ 2 và 4, gradient vẫn còn khoảng một phần ba và một phần mười độ lớn ban đầu, mức suy giảm mà SGD vẫn thường xuyên học tốt, đồng thời thống kê đếm Kneser–Ney ở :numref:`sec_rnn-scratch` cũng bão hòa ở đúng độ dài ngữ cảnh ấy dù chẳng hề dùng tới gradient. Tuy nhiên, điều mà sự suy giảm này chắc chắn loại trừ là khả năng học từ những token nằm lùi xa hơn nhiều về phía trước, bất kể dữ liệu có chứa thông tin gì ở đó.

<!--en:60d339e6-->
### Biện pháp khắc phục bùng nổ và tiêu biến gradient

<!--en:0742aa08-->
Bùng nổ và tiêu biến gradient đòi hỏi những giải pháp khác nhau về bản chất. Vì một cú bùng nổ gradient đe dọa làm hỏng toàn bộ tham số chỉ trong một bước cập nhật quá khổ duy nhất, gọt gradient toàn cục (:numref:`sec_rnn`) mang lại chốt an toàn đơn giản và hiệu quả; thế nhưng việc nhân toàn bộ tổng gradient :eqref:`eq_bptt_partial_L_ht` với một số vô hướng không bao giờ làm thay đổi tỷ trọng *tương đối* giữa các độ trễ ở xa so với các độ trễ gần. Do đó, muốn khắc phục tiêu biến gradient bắt buộc phải thay đổi chính bản thân phép truy hồi sao cho ma trận Jacobi trạng thái duy trì gần đơn vị dọc theo các hướng lưu giữ bộ nhớ: hoặc thông qua các ô hồi tiếp *có cổng* (như LSTM và GRU) tạo ra đường bộ nhớ cộng được điều khiển bởi các cổng học được, hoặc thông qua các *hệ thức truy hồi tuyến tính có cấu trúc* và mô hình không gian trạng thái loại bỏ hàm phi tuyến trên trạng thái rồi neo các trị riêng nằm sát đường tròn đơn vị. Cả hai họ kiến trúc này đều được phát triển chi tiết trong :numref:`chap_modern_rnn`.

<!--en:412f1bb0-->
## Lan truyền ngược qua thời gian bị cắt xén

<!--en:7d0508f3-->
Việc tính :eqref:`eq_bptt_partial_L_ht_recur` xuyên suốt toàn bộ kho ngữ liệu gồm $T$ token đòi hỏi phải giữ tất cả $T$ trạng thái ẩn chiều xuôi trong bộ nhớ và duyệt qua đủ $T$ bước chỉ cho một lần cập nhật tham số duy nhất. *Lan truyền ngược qua thời gian bị cắt xén* (truncated backpropagation through time) chặn trên cả bộ nhớ lẫn chi phí tính toán cho mỗi lần cập nhật bằng cách cắt các luồng dài thành những đoạn có độ dài cố định $T_0$ và dừng lan truyền ngược tại ranh giới của mỗi đoạn (:numref:`fig_truncated_bptt`).

<!--en:172987d3-->
![Lan truyền ngược qua thời gian toàn phần và bị cắt xén trên một chuỗi token. Cả hai đều chạy cùng một lượt truyền xuôi (xám). Lan truyền ngược toàn phần gửi gradient (đỏ) đi ngược xuyên suốt toàn bộ chuỗi. Phép cắt xén chia chuỗi thành các đoạn dài bốn token và tách rời trạng thái tại mỗi ranh giới: giá trị trạng thái vẫn đi sang đoạn kế tiếp, nhưng không có gradient nào truyền ngược qua ranh giới đó.](../img/mdl-rnn-truncated-bptt.svg)

<!--en:e641541f-->
Cho dù mỗi cửa sổ đặt lại $\mathbf{H}_0 = \mathbf{0}$ (như trong :numref:`sec_rnn-scratch`) hay mang tiếp trạng thái cuối cùng của đoạn trước sang phía trước đồng thời *tách rời* nó khỏi đồ thị tính toán (như trong :numref:`fig_truncated_bptt`), không có gradient nào vượt qua được ranh giới đoạn, áp đặt một chân trời học cứng tối đa là $T_0$ bước :cite:`Jaeger.2002`. Tuy nhiên, trong một mạng RNN cổ điển, hiện tượng tiêu biến gradient vốn đã bóp nghẹt tín hiệu truyền ngược chỉ sau khoảng tám bước, nằm lọt thỏm bên trong cửa sổ 32 token của chúng ta, nên chỉ kéo dài cửa sổ thôi sẽ không thể mở rộng tầm nhớ hiệu dụng của mô hình.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:2a0b99a0-->
Lan truyền ngược qua thời gian áp dụng lan truyền ngược thông thường lên mạng RNN đã trải phẳng, truyền ngược độ nhạy của hàm mất mát qua :eqref:`eq_bptt_partial_L_ht_recur` và lấy tổng gradient tham số trên mọi bước thời gian (:eqref:`eq_bptt_param_grads`). Vì một gradient đi ngược $k$ bước phải nhân qua $k$ ma trận Jacobi trạng thái, vốn rút gọn về $(\mathbf{W}_\textrm{hh}^\top)^k \sim \rho^k$ trong RNN tuyến tính, gradient sẽ bùng nổ khi $\rho > 1$ và tiêu biến khi $\rho < 1$. Khi đưa hàm $\tanh$ vào, mỗi bước bị nhân thêm với $1 - \mathbf{H}_t^2 \in (0, 1]$, khiến gradient trong mạng RNN đã huấn luyện của chúng ta tụt xuống dưới 1% chỉ trong khoảng tám bước mặc dù $\rho \approx 1.8$. Gọt gradient kiềm chế các gai bùng nổ, BPTT cắt xén chặn trên bộ nhớ và chi phí tính toán mỗi lần cập nhật, còn các cải tiến về kiến trúc (:numref:`chap_modern_rnn`) là điều bắt buộc để bảo toàn gradient trên những tầm nhìn dài.

<!--en:2294243a-->
## Bài tập

<!--en:2e4e3622-->
1. **Tính tay lượt truyền ngược.** Một bước của `RNNScratch` (:numref:`sec_rnn-scratch`) tính
   $$\mathbf{H}_t = \tanh(\mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}} + \mathbf{b}_\textrm{h}).$$
   Gọi $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ là gradient truyền tới từ các bước phía sau cùng với đầu ra ngay tại bước $t$.
    1. Hãy suy dẫn phần đóng góp của bước này vào $\partial L / \partial \mathbf{W}_{\textrm{xh}}$, $\partial L / \partial \mathbf{W}_{\textrm{hh}}$, $\partial L / \partial \mathbf{b}_\textrm{h}$ và $\partial L / \partial \mathbf{H}_{t-1}$ dưới dạng hàm của $\mathbf{G}_t$, $\mathbf{X}_t$, $\mathbf{H}_t$, $\mathbf{H}_{t-1}$ và $\mathbf{W}_{\textrm{hh}}$.
    1. Cộng thêm đóng góp từ đầu ra tại bước $t-1$ vào phần đóng góp cho $\partial L / \partial \mathbf{H}_{t-1}$ sẽ cho hệ thức đệ quy tính $\mathbf{G}_{t-1}$. Hãy chỉ ra rằng hệ thức đó rút gọn về :eqref:`eq_bptt_partial_L_ht_recur` khi lược bỏ hàm $\tanh$ và hệ số điều chỉnh, đồng thời nêu rõ nhân tử mà hàm $\tanh$ đưa thêm vào ở mỗi bước. Hãy giải thích thêm cách các gradient tham số tích lũy qua $T$ bước của cửa sổ và đối chiếu với :eqref:`eq_bptt_param_grads`.

    *Phỏng theo CMU 11-785,
    [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf).*
   :exlabel:`ex_bptt-backward-pass-hand`

<!--en:d6b83c5d-->
1. **Phép lặp lũy thừa và sự căn hướng.** Giả sử $\mathbf{M} \in \mathbb{R}^{h \times h}$ là ma trận đối xứng có các trị riêng $\lambda_i$ và các vector riêng $\mathbf{v}_i$ với $i = 1, \ldots, h$, được sắp thứ tự sao cho $|\lambda_i| \geq |\lambda_{i+1}|$.
    1. Hãy chứng minh rằng $\mathbf{M}^k$ có các trị riêng $\lambda_i^k$ đi kèm đúng cùng các vector riêng đó.
    1. Hãy chứng minh rằng đối với một vector ngẫu nhiên $\mathbf{x} \in \mathbb{R}^h$ có các phần tử độc lập tuân theo phân phối chuẩn tắc, tích $\mathbf{M}^k \mathbf{x}$ sẽ dần căn thẳng hướng với $\mathbf{v}_1$ khi $k$ tăng lên. Hãy phát biểu điều kiện cần có trên các trị riêng và nêu rõ sự căn hướng đó nghiệm đúng theo nghĩa nào.
    1. Kết quả này hàm ý điều gì đối với gradient :eqref:`eq_bptt_partial_L_ht` của mạng RNN, vượt ra ngoài sự thay đổi đơn thuần về độ lớn chuẩn của nó?

<!--en:1eb79e18-->
1. [code] **Lập trình lượt truyền ngược bằng mã nguồn.** ● Hãy huấn luyện `d2l.RNNLMScratch` trên `d2l.TimeMachine` giống như trong :numref:`sec_rnn-scratch`. Sử dụng các công thức gradient một bước và hệ thức đệ quy của Bài tập :exref:`ex_bptt-backward-pass-hand`, hãy lập trình lượt truyền ngược cho ô `RNNScratch` của mô hình trên toàn bộ cửa sổ chỉ bằng các phép toán tensor, xuất phát từ gradient của hàm mất mát theo các logit (:numref:`subsec_softmax_and_derivatives`). Hãy chạy hàm đó trên một minibatch huấn luyện và đối chiếu các gradient của `W_xh`, `W_hh` cùng `b_h` do bạn tính với kết quả từ vi phân tự động.

    *Phỏng theo CMU 11-785,
    [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf).*

<!--en:657be6de-->
1. [code] **Ma trận Jacobi phi tuyến.** ● Hãy rút một ma trận đối xứng ngẫu nhiên cỡ $100 \times 100$, co giãn tỷ lệ để nó đạt bán kính phổ $\rho \in \{0.9, 1.0, 1.1\}$, rồi vẽ chuẩn của lũy thừa bậc $k^\textrm{th}$ là $\|\mathbf{J}^k\|$ theo $k$ trên trục logarit: bạn sẽ thu được ba đường thẳng đúng như các trị riêng dự báo. Sau đó hãy rời khỏi trường hợp tuyến tính đối xứng này.
    1. Hãy thay ma trận đối xứng bằng ma trận tổng quát bất đối xứng $\mathbf{W}_\textrm{hh}$ được co giãn về từng bán kính phổ trên, rồi vẽ $\|\mathbf{J}^k\|$ theo $k$. Hãy báo cáo giá trị lớn nhất của $\|\mathbf{J}^k\|$ tại $\rho = 0.9$ cùng độ trễ nơi đạt đỉnh đó. Hãy giải thích vì sao tỷ số $\|\mathbf{J}^k\| / \rho^k$ có thể vượt quá một và vì sao nó vẫn bị chặn khi $k$ tăng lớn (lưu ý rằng một ma trận ngẫu nhiên chéo hóa được với xác suất bằng một).
    1. Hãy quay lại ma trận đối xứng $\mathbf{W}_\textrm{hh}$ và chạy mạng RNN dùng $\tanh$
       $$\mathbf{H}_t = \tanh(\mathbf{H}_{t-1}\mathbf{W}_\textrm{hh} + \mathbf{X}_t), \qquad \mathbf{H}_0 = \mathbf{0},$$
       cho một chuỗi đơn lẻ ($\mathbf{H}_t \in \mathbb{R}^{1 \times h}$) với đầu vào $\mathbf{X}_t$ có các phần tử rút độc lập từ $\mathcal{N}(0, s^2)$.
       Hãy vẽ chuẩn của tích các ma trận Jacobi $\partial \mathbf{H}_j / \partial \mathbf{H}_{j-1}$ dọc theo quỹ đạo ứng với $s = 0.1$ và $s = 1$. Hàm phi tuyến và thang độ đầu vào làm thay đổi tốc độ tăng trưởng của chuẩn như thế nào, và vì sao?
    1. Hãy giải thích vì sao việc giá trị suy biến lớn nhất của $\mathbf{W}_\textrm{hh}$ nhỏ hơn một là điều kiện đủ để tích co nhỏ dần, trong khi giá trị suy biến lớn nhất vượt quá một mới chỉ là điều kiện cần chứ chưa đủ để tích tăng lớn :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`. Hãy liên hệ lập luận đó với các đường cong $\tanh$ của bạn tại $\rho = 0.9$ và $\rho = 1.1$.

<!--en:28c06f49-->
1. [code] **Độ dài cửa sổ và tầm nhớ.** ● Trong mô hình của :numref:`subsec_bptt_analysis`, gradient của mất mát tại vị trí cuối cùng tụt xuống dưới 1% độ lớn ban đầu chỉ trong khoảng tám bước, nằm sâu bên trong cửa sổ huấn luyện dài 32 token.
    1. Trước khi chạy bất kỳ đoạn mã nào: nếu huấn luyện lại mô hình với `num_steps=128`, bạn có kỳ vọng tầm xa này dịch chuyển không? Hãy lập luận dựa trên tích các ma trận Jacobi trạng thái trong :eqref:`eq_bptt_partial_L_ht`.
    1. Hãy huấn luyện lại với `num_steps` đặt bằng 128, đo độ lớn gradient theo độ trễ trên các đoạn dài 256 token kiểm định và so sánh kết quả với dự đoán của bạn.
    1. Hãy lặp lại phép đo mất mát theo từng vị trí của :numref:`sec_rnn-scratch` trên mô hình vừa huấn luyện lại. Liệu hàm mất mát giờ đây có tiếp tục cải thiện sau token ngữ cảnh thứ ba không?

<!--en:a44b5276-->
[Thảo luận](https://d2l.discourse.group/t/334)

<!--en:e035fd62-->
Lan truyền ngược qua thời gian<br>**đồ thị tính toán trải phẳng · tích ma trận Jacobi · lũy thừa ma trận và bán kính phổ · tiêu biến so với bùng nổ gradient · BPTT cắt xén**

<!--en:15559302-->
::: {.slide title="Hai bí ẩn thực nghiệm chung một gốc rễ toán học"}

<!--en:cb967ea7-->
[Động lực và trực giác vô hướng]{.kicker}

<!--en:4523d2e4-->
- **Phép nhân tích lũy qua thời gian:** Trong truy hồi tuyến tính 1D $h_t = w_{\textrm{h}} h_{t-1} + x_t$, độ nhạy qua độ trễ $k$ co giãn theo cấp số nhân $w_{\textrm{h}}^k$.

<!--en:9e2d85dd-->
- **Lưỡi dao mỏng sau 40 bước:** Tại $w_{\textrm{h}} = 0.9$, gradient lùi về 40 bước co xuống còn $0.9^{40} \approx 0.015$ (**tiêu biến**); tại $w_{\textrm{h}} = 1.1$, nó phình lên tới $1.1^{40} \approx 45.3$ (**bùng nổ**).

<!--en:3e74c16d-->
- **Lan truyền ngược qua thời gian (BPTT):** Trải hệ thức truy hồi ra $T$ bước và áp dụng vi phân tự động chế độ ngược giúp giải thích cả hai hiện tượng dưới dạng ma trận.

<!--en:4ea3f0f1-->
::: {.slide title="Trải phẳng hệ thức truy hồi thành đồ thị dùng chung trọng số"}

<!--en:51621992-->
[Cấu trúc đồ thị tính toán]{.kicker}

<!--en:8c779f72-->
- **Ràng buộc trọng số qua chiều sâu:** Trải ra $T$ bước tạo thành một mạng sâu $T$ tầng mà ở đó $w_{\textrm{h}}$ được dùng chung tại mọi bước $t \in \{1, \ldots, T\}$.

<!--en:2ef4b4e3-->
- **Đạo hàm toàn phần khi dùng chung trọng số:** Theo quy tắc dây chuyền nhiều biến, $w_{\textrm{h}}$ tích lũy **tổng** các đường truyền gradient cục bộ của nó trên cả $T$ bước.

<!--en:cf96696c-->
- **Độ nhạy đệ quy:** Thay đổi $w_{\textrm{h}}$ làm biến đổi $h_t = g(h_{t-1}, x_t, w_{\textrm{h}})$ vừa trực tiếp ngay tại bước $t$ vừa gián tiếp thông qua $h_{t-1}$.

<!--en:a2ad175a-->
::: {.slide title="Quy tắc dây chuyền theo thời gian: đệ quy độ nhạy chiều xuôi"}

<!--en:fb14519d-->
[Khai triển tích ma trận Jacobi]{.kicker}

<!--en:786394d0-->
- **Đệ quy độ nhạy bậc nhất:** Áp dụng quy tắc dây chuyền cho $\frac{\partial h_t}{\partial w_{\textrm{h}}} = u_t + c_t \frac{\partial h_{t-1}}{\partial w_{\textrm{h}}}$ với tác động tức thời $u_t = \partial g_t / \partial w_{\textrm{h}}$ và đạo hàm Jacobi theo bước $c_t = \partial g_t / \partial h_{t-1}$.

<!--en:a795fbbb-->
- **Vì sao BPTT chế độ ngược vượt trội:** Tính riêng $\prod_{j=i+1}^t c_j$ cho từng cặp $(i, t)$ sẽ tốn $O(T^2)$ phép nhân Jacobi; vi phân tự động chế độ ngược đặt nhân tử chung từ cuối về đầu chỉ trong một lượt quét bậc $O(T)$.

<!--en:feea68f2-->
::: {.slide title="Luồng truyền xuôi và ngược trong mạng RNN tuyến tính trải phẳng"}

<!--en:59e69589-->
[Thiết lập BPTT dạng ma trận]{.kicker}

<!--en:1732734a-->
Để thấy rõ cấu trúc ma trận chính xác của lượt quét ngược, xét mạng RNN tuyến tính theo minibatch ($\phi = \textrm{id}$, hệ số điều chỉnh bằng không) với đầu vào $\mathbf{X}_t \in \mathbb{R}^{b \times d}$, trạng thái $\mathbf{H}_t \in \mathbb{R}^{b \times h}$ và đầu ra $\mathbf{O}_t \in \mathbb{R}^{b \times q}$:

<!--en:cad8d85e-->
- **Phương trình truyền xuôi (các mũi tên xám):**
  $$\mathbf{H}_t = \mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$$
  $$\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}}$$

<!--en:c94ed2a5-->
- **Hai nút con đi ra từ mỗi trạng thái ẩn:** Trên đồ thị trải phẳng, mỗi trạng thái $\mathbf{H}_t$ (với $t < T$) đi vào hai nút phía sau: đầu ra tức thời $\mathbf{O}_t$ (qua $\mathbf{W}_{\textrm{hq}}$) và trạng thái kế tiếp $\mathbf{H}_{t+1}$ (qua $\mathbf{W}_{\textrm{hh}}$).

<!--en:27d22530-->
- **Luồng truyền ngược (các mũi tên đỏ):** Theo vi phân chế độ ngược, biến liên hợp $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ là tổng của hai mũi tên đỏ đi vào nút $\mathbf{H}_t$.

<!--en:1765444d-->
::: {.slide title="Hệ thức truy hồi ngược cho gradient trạng thái ẩn"}

<!--en:a925d76d-->
[Quy hoạch động chế độ ngược]{.kicker}

<!--en:d60d608c-->
- **Hai đường đi vào tại $\mathbf{H}_t$:** Vì $\mathbf{H}_t$ cung cấp đầu vào cho cả $\mathbf{O}_t$ và $\mathbf{H}_{t+1}$, biến liên hợp $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t \in \mathbb{R}^{b \times h}$ lấy tổng độ nhạy đầu ra cục bộ với biến liên hợp tương lai truyền ngược về (quy ước $\mathbf{G}_{T+1} = \mathbf{0}$).

<!--en:bb10d0ce-->
- **Một lượt quét ngược bậc $O(T)$ duy nhất:** Mỗi bước lùi từ $t = T$ về $1$ chỉ cần đúng một phép GEMM cỡ $(b \times h) \times (h \times h)$ nhân với $\mathbf{W}_{\textrm{hh}}^\top$.

<!--en:3cc52e3f-->
::: {.slide title="Khai triển G_t: lũy thừa ma trận qua các độ trễ thời gian"}

<!--en:1c69ce36-->
[Khai triển tường minh lũy thừa ma trận]{.kicker}

<!--en:ba8f388f-->
- **Toán tử độ trễ $k$:** Tín hiệu mất mát tại bước $j$ phải đi qua lũy thừa ma trận bậc $k^\textrm{th}$ là $(\mathbf{W}_{\textrm{hh}}^\top)^k$ ($k = j - t$) để về tới $\mathbf{H}_t$.

<!--en:e8de1fc6-->
- **Tích lũy tích ngoài:** Sau khi tính xong $\mathbf{G}_{1:T}$, gradient của các ma trận trọng số chỉ là tổng các tích ngoài tại từng bước.

<!--en:1ca26e94-->
::: {.slide title="Bán kính phổ chi phối tốc độ tăng trưởng lũy thừa ma trận"}

<!--en:6de34a91-->
[Phân tích trị riêng và giá trị suy biến]{.kicker}

<!--en:4c93226c-->
- **Quy luật hàm mũ tiệm cận ($\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho^k$):** Gọi $\rho = \max_i |\lambda_i(\mathbf{W}_{\textrm{hh}})|$ là **bán kính phổ**, nâng $\mathbf{W}_{\textrm{hh}}^\top$ lên lũy thừa bậc $k^\textrm{th}$ sẽ nhân mỗi vector riêng với $\lambda_i^k$:
  - **Tiêu biến ($\rho < 1$):** $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \to 0$ theo hàm mũ.
  - **Bùng nổ ($\rho > 1$):** Không gian riêng dẫn đầu tăng vọt theo $\rho^k \to \infty$.
  - **Ranh giới tới hạn ($\rho = 1$):** Chỉ các hướng có $|\lambda_i| = 1$ mới bảo toàn được chuẩn qua tầm nhìn dài.

<!--en:d26f64dd-->
- **Tăng trưởng quá độ phi chuẩn tắc:** Nếu $\mathbf{W}_{\textrm{hh}}$ bất đối xứng với $\sigma_{\max}(\mathbf{W}_{\textrm{hh}}) > 1 > \rho$, chuẩn có thể nhô cao lên ở các độ trễ nhỏ trước khi suy giảm theo $\rho^k$.

<!--en:446273d8-->
::: {.slide title="Hàm phi tuyến tanh thay đổi bức tranh BPTT tuyến tính ra sao"}

<!--en:ebd463cf-->
[Ma trận Jacobi trạng thái phi tuyến]{.kicker}

<!--en:249fccea-->
- **Co cục bộ nghiêm ngặt:** Vì $H_{t,i} \in (-1, 1)$, mọi phần tử của $\tanh'(z) = 1 - \mathbf{H}_t^2$ đều nằm trong $(0, 1]$ và không bao giờ khuếch đại gradient.

<!--en:e6891d48-->
- **Hiện tượng bão hòa đẩy nhanh tiêu biến:** Bất cứ khi nào một nút ẩn bão hòa gần $\pm 1$, hệ số $1 - H_{t,i}^2 \approx 0$ bóp nghẹt dòng gradient truyền ngược.

<!--en:ec353276-->
- **Hệ số nhân hiệu dụng mỗi bước:** Ngay cả khi $\rho(\mathbf{W}_{\textrm{hh}}) > 1$, hệ số ròng mỗi bước $\overline{(1 - H^2)} \cdot \rho(\mathbf{W}_{\textrm{hh}})$ vẫn có thể rơi xuống thấp hơn nhiều so với $1$.

<!--en:200ac4fa-->
::: {.slide title="Thiết lập thí nghiệm đo tầm xa gradient (L = 64)"}

<!--en:ff4f0b47-->
[Thăm dò thực nghiệm trên mạng RNN đã huấn luyện]{.kicker}

<!--en:250e4d3a-->
Để đo khoảng cách thực tế mà gradient truyền đi được bên trong mô hình ngôn ngữ đã huấn luyện từ §{sec_rnn} ($d = 512, h = 128$, dropout $0.5$, gọt tại $\theta = 1$), ta chạy xuôi mạng đã huấn luyện trên 256 đoạn kiểm định dài $L = 64$ token:

<!--en:627e7c1f-->
- **Cô lập độ nhạy tại độ trễ $k$:** Chỉ lấy mất mát entropy chéo tại vị trí cuối cùng $t = L$ rồi truyền ngược $\mathbf{G}_t$ suốt 64 bước qua $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ mà không cộng thêm mất mát của các đầu ra trung gian.

<!--en:7ca5c6b8-->
::: {.slide title="Suy giảm gradient đo được bên trong mạng RNN đã huấn luyện"}

<!--en:84c7aa8a-->
[Kết quả thăm dò thực nghiệm]{.kicker}

<!--en:2f5122d5-->
Đồ thị trung bình nhân chuẩn gradient tương đối $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ theo độ trễ $k \in \{0, \ldots, 63\}$ lý giải tầm nhớ ngắn từng gặp ở §{sec_rnn}:

<!--en:ae347504-->
- **Trọng số lớn nhưng vẫn tiêu biến nhanh:** Dù $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$, sự bão hòa của $\tanh$ kéo đạo hàm trung bình xuống chỉ còn $\overline{1 - H^2} \approx 0.27$.

<!--en:9551ad91-->
- **Còn $\approx 0.55\times$ sau mỗi bước:** Gradient co lại gần một nửa sau mỗi bước ($1.80 \times 0.27 \approx 0.49$), rơi **xuống dưới $1\%$ ngay ở độ trễ $k = 8$** và còn $\sim 10^{-9}$ tại độ trễ 32.

<!--en:8d6f10ae-->
- **Tầm nhớ hiệu dụng ngắn:** Độ trễ 2–4 còn giữ được $10\text{--}35\%$ tín hiệu (cũng là nơi Kneser–Ney bão hòa); vượt quá độ trễ 8, hầu như không còn gradient nào chạm tới $\mathbf{W}_{\textrm{hh}}$.

<!--en:7e351ec2-->
::: {.slide title="Vì sao gọt gradient khắc phục được bùng nổ nhưng không chữa được tiêu biến"}

<!--en:0b812df0-->
[Tính bất đối xứng của hai bệnh lý gradient]{.kicker}

<!--en:e9eb2e91-->
- **Những gì gọt gradient sửa được (các gai bùng nổ):** Khi một quỹ đạo chưa bão hòa làm $\|\mathbf{g}\| \gg \theta$, phép co tỷ lệ theo $\theta/\|\mathbf{g}\|$ chặn cỡ bước ở mức $\eta\theta$ để tham số không phân kỳ.

<!--en:3b61fa10-->
- **Những gì gọt gradient không thể sửa (tỷ số tiêu biến):** Nhân toàn bộ tổng gradient $\mathbf{g}$ với cùng một số vô hướng sẽ co giãn số hạng trễ $0$ và số hạng trễ $20$ như nhau, giữ nguyên tỷ số chênh lệch $1 : 10^{-6}$ giữa tín hiệu tầm ngắn và tầm xa.

<!--en:3bf611a7-->
::: {.slide title="Giải pháp kiến trúc: cơ chế cổng và truy hồi tuyến tính"}

<!--en:2e595180-->
[Xem trước chương Mô hình không gian trạng thái]{.kicker}

<!--en:5bd64a85-->
Muốn khắc phục tiêu biến gradient phải thiết kế lại phép chuyển tiếp trạng thái hồi tiếp $g$ sao cho ma trận Jacobi từng bước $\mathbf{J}_t = \partial \mathbf{H}_t / \partial \mathbf{H}_{t-1}$ có các trị riêng nằm gần $1$ dọc theo các hướng ghi nhớ:

<!--en:d4306b64-->
| Họ kiến trúc | Cơ chế chuyển tiếp trạng thái cốt lõi | Vì sao ma trận Jacobi trạng thái giữ gần đơn vị ($\mathbf{J}_t \approx \mathbf{I}$) |

<!--en:4308db6a-->
| **RNN $\tanh$ cổ điển (§{sec_rnn})** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{J}_t = \textrm{diag}(1 - \mathbf{H}_t^2)\mathbf{W}_{\textrm{hh}}^\top$ co lại $\sim 0.5\times$ mỗi bước khi các nút bão hòa |

<!--en:2e2b0097-->
| **RNN có cổng (LSTM, GRU – mục Mạng hồi tiếp có cổng)** | Trạng thái ô cộng tính $\mathbf{C}_t = \mathbf{F}_t \odot \mathbf{C}_{t-1} + \mathbf{I}_t \odot \tilde{\mathbf{C}}_t$ với các cổng sigmoid học được $\mathbf{F}_t \in (0, 1)^h$ | Khi cổng quên $\mathbf{F}_t \approx \mathbf{1}$, $\partial \mathbf{C}_t / \partial \mathbf{C}_{t-1} = \textrm{diag}(\mathbf{F}_t) \approx \mathbf{I}$, tạo xa lộ gradient không suy giảm |

<!--en:566c7afb-->
| **Mô hình không gian trạng thái có cấu trúc (SSM / RNN tuyến tính – mục Truy hồi tuyến tính và Mô hình không gian trạng thái)** | Truy hồi trạng thái tuyến tính $\mathbf{h}_t = \mathbf{A}\mathbf{h}_{t-1} + \mathbf{B}\mathbf{x}_t$ kèm các tầng đọc ra phi tuyến | Loại bỏ hoàn toàn bão hòa $\tanh$ hồi tiếp và neo các trị riêng của $\mathbf{A}$ nằm sát đĩa đơn vị ($|\lambda_i| \le 1$) |

<!--en:6830b809-->
::: {.slide title="Chi phí bộ nhớ và tính toán của BPTT toàn chuỗi"}

<!--en:1076c29f-->
[Nút thắt hệ thống trên các luồng dữ liệu dài]{.kicker}

<!--en:e83275d1-->
- **Bộ nhớ kích hoạt tăng tuyến tính theo $T$ ($O(Tbh)$):** Tính lượt ngược tại bước $t$ đòi hỏi cả $\mathbf{H}_t$ (cho $1 - \mathbf{H}_t^2$) lẫn $\mathbf{H}_{t-1}$ (cho $\mathbf{H}_{t-1}^\top \mathbf{G}_t$). Autodiff chế độ ngược buộc phải giữ toàn bộ $T$ trạng thái trong VRAM cho tới khi lượt quét ngược hoàn tất.

<!--en:29396e09-->
- **Độ trễ cập nhật tỷ lệ theo $O(T)$:** Chạy BPTT toàn phần trên tác phẩm *The Time Machine* ($T = 65{,}741$ token) sẽ phải thực hiện $65{,}741$ bước xuôi và $65{,}741$ bước ngược chỉ để đổi lấy **một lần cập nhật trọng số duy nhất**.

<!--en:4801353c-->
::: {.slide title="BPTT cắt xén: tách rời trạng thái qua ranh giới các đoạn"}

<!--en:60f8f826-->
[Chặn bộ nhớ và tính toán trên mỗi lần cập nhật]{.kicker}

<!--en:957d7954-->
**Lan truyền ngược qua thời gian bị cắt xén (TBPTT)** cắt chuỗi dài thành các đoạn cố định có độ dài $T_0$ (ví dụ $T_0 = 32$ token) và dừng lượt lan truyền ngược tại mỗi ranh giới đoạn:

<!--en:d7729d4b-->
- **Trạng thái xuôi truyền tiếp, gradient ngược dừng lại:** Khi đọc luồng nối tiếp qua các đoạn liên tục, trạng thái cuối $\mathbf{H}_{T_0}$ được truyền sang làm trạng thái đầu của đoạn kế tiếp sau khi **tách rời** khỏi đồ thị autograd (ngắt gradient).

<!--en:81dfcba7-->
- **Bộ nhớ bậc $O(T_0 bh)$ và cập nhật thường xuyên:** Autograd giải phóng đồ thị tính toán của từng đoạn ngay sau bước cập nhật của đoạn đó, chặn bộ nhớ chỉ còn $T_0$ trạng thái.

<!--en:dda28e5c-->
::: {.slide title="Đánh đổi thống kê của tầm nhìn cắt xén"}

<!--en:2f19acaa-->
[Những gì phép cắt ngắn phải hy sinh]{.kicker}

<!--en:3e5ef95a-->
Cắt xén lan truyền ngược về các cửa sổ độ dài $T_0$ đánh đổi khả năng phân bổ tín hiệu học tầm xa để lấy bộ nhớ bị chặn và khả năng xáo trộn minibatch song song:

<!--en:c7e246ec-->
- **Chân trời phân bổ tín hiệu cứng ở mức $T_0$ bước:** Bên trong một đoạn dài $T_0 = 32$, mất mát tại vị trí $j \in \{1, \ldots, 32\}$ lan truyền ngược qua $j - 1$ bước trong đoạn đó (tối đa $31$ bước, trung bình $15.5$ bước) và **không bao giờ gửi gradient vượt qua ranh giới đã tách rời** sang đoạn đứng trước.

<!--en:8fb22010-->
- **Cửa sổ trạng thái không so với truyền luồng có tách rời:** Trong §{sec_rnn}, `d2l.TimeMachine` lấy mẫu các cửa sổ 32 token xáo trộn ngẫu nhiên bắt đầu từ $\mathbf{H}_0 = \mathbf{0}$ để các minibatch độc lập cùng phân phối cho SGD; truyền luồng có trạng thái mang $\mathbf{H}_{T_0}$ qua các đoạn cho ngữ cảnh suy luận nhưng vẫn chặn gradient tại $T_0$.

<!--en:9a9cb213-->
- **Chân trời nào chạm giới hạn trước?** Trong mạng RNN $\tanh$ cổ điển của chúng ta, gradient vốn đã tiêu biến xuống dưới $1\%$ ngay tại độ trễ $k = 8 \ll T_0 = 32$, nên sự suy giảm Jacobi của ô nhớ chứ không phải cửa sổ 32 token mới là nút thắt đang chi phối.

<!--en:ed072157-->
::: {.slide title="Kiểm tra khái niệm: ma trận Jacobi BPTT, gọt và tách rời đồ thị"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:de28a550-->
Kiểm tra mức độ hiểu bài về lũy thừa ma trận, tách rời đồ thị và tầm xa gradient:

<!--en:83dedc98-->
1. **Độ nhạy qua cửa sổ 32 token:** Trong một mạng RNN tuyến tính trên cửa sổ $T_0 = 32$ token, có bao nhiêu ma trận Jacobi theo bước nằm giữa mất mát cuối cùng tại $t = 32$ và trạng thái đầu tiên $\mathbf{H}_1$, và độ nhạy đó co giãn theo hệ số bao nhiêu nếu $\rho(\mathbf{W}_{\textrm{hh}}) = 0.9$ so với $\rho(\mathbf{W}_{\textrm{hh}}) = 1.1$?

<!--en:6e08b242-->
2. **Lỗi quên tách rời trạng thái:** Giả sử bạn huấn luyện một mạng RNN qua 1000 đoạn 32 token liên tiếp trên GPU, truyền `state` từ đoạn $s$ sang đoạn $s+1$, nhưng quên tách rời `state` (ngắt gradient) ở cuối mỗi đoạn. Điều gì sẽ xảy ra với bộ nhớ GPU và thời gian chạy lượt ngược ở các đoạn $s = 1, 2, 3, \ldots$?

<!--en:41775312-->
3. **Mở rộng cửa sổ trên RNN cổ điển:** Nếu huấn luyện lại mạng RNN $\tanh$ cổ điển từ §{sec_rnn} với `num_steps = 128` thay vì `num_steps = 32`, liệu đường cong mất mát kiểm định theo vị trí của nó có tiếp tục giảm sau token thứ 3 hay không? Vì sao?

<!--en:c48c9bf0-->
::: {.slide title="Kiểm tra khái niệm: ma trận Jacobi BPTT, gọt và tách rời đồ thị (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:85faa7e0-->
1. **$31$ ma trận Jacobi:** Tại $\rho = 0.9$, ta có $0.9^{31} \approx 0.038$ (mất $96\%$); tại $\rho = 1.1$, ta có $1.1^{31} \approx 19.2$. Chỉ dịch chuyển $\rho$ một lượng $\pm 10\%$ quanh mức $1.0$ đã làm chuẩn gradient qua 32 bước thay đổi gấp **$500\times$**.

<!--en:c0b51654-->
2. **Đồ thị phình to không giới hạn (tràn bộ nhớ OOM):** Khi không tách rời, đoạn $s$ vẫn dính liền với đồ thị tính toán của toàn bộ các đoạn trước đó $1, \ldots, s-1$. Thời gian chạy ngược và bộ nhớ GPU tăng tuyến tính theo $O(s \cdot T_0)$ ở mỗi bước cho tới khi tràn hết bộ nhớ.

<!--en:8593d284-->
3. **Không:** Vì tốc độ suy giảm đo được $\approx 0.55$ mỗi bước đã làm gradient tụt xuống dưới $1\%$ chỉ trong vòng 8 bước bất kể độ dài cửa sổ, việc kéo dài $T_0$ từ $32 \to 128$ không bổ sung thêm chút tín hiệu gradient tầm xa hữu dụng nào.

<!--en:e91860ab-->
::: {.slide title="Tóm tắt: lan truyền ngược qua thời gian (BPTT)"}

<!--en:408fcbdb-->
[Các ý chính của mục]{.kicker}

<!--en:45722085-->
| Khái niệm / cơ chế | Biểu thức toán học | Độ phức tạp / tiệm cận | Hệ quả thực tiễn |

<!--en:7a492e95-->
| **Đệ quy ngược tuyến tính** | $\mathbf{G}_t = \nabla_{\mathbf{O}_t} L\,\mathbf{W}_{\textrm{hq}}^\top + \mathbf{G}_{t+1}\mathbf{W}_{\textrm{hh}}^\top$ | Quét ngược $O(T)$ ($1$ GEMM/bước) | Vi phân tự động chế độ ngược chính xác trên đồ thị trải phẳng |

<!--en:411a1b53-->
| **Khai triển độ trễ $k$** | $\mathbf{G}_t = \sum_{j=t}^T \nabla_{\mathbf{O}_j} L\,\mathbf{W}_{\textrm{hq}}^\top (\mathbf{W}_{\textrm{hh}}^\top)^{j-t}$ | $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho(\mathbf{W}_{\textrm{hh}})^k$ | $\rho < 1 \implies$ tiêu biến; $\rho > 1 \implies$ bùng nổ |

<!--en:629e20c2-->
| **BPTT phi tuyến với $\tanh$** | $\mathbf{G}_{t-1} = \nabla_{\mathbf{O}_{t-1}} L\,\mathbf{W}_{\textrm{hq}}^\top + (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ | Suy giảm thực tế $\approx 0.55$ mỗi bước (ước tính $\overline{(1 - H^2)}\,\rho \approx 0.49$) | Chuẩn gradient rơi xuống dưới $1\%$ sau $\sim 8$ bước dù $\rho \approx 1.8$ |

<!--en:d8f2b09c-->
| **Gradient tham số dùng chung** | $\nabla_{\mathbf{W}_{\textrm{hh}}} L = \sum_{t=1}^T \mathbf{H}_{t-1}^\top \mathbf{G}_t$, $\nabla_{\mathbf{W}_{\textrm{xh}}} L = \sum_{t=1}^T \mathbf{X}_t^\top \mathbf{G}_t$ | Tổng của $T$ tích ngoài; cần lưu $\mathbf{H}_{1:T}$ | Bị chi phối bởi các số hạng trễ nhỏ ($j - t \le 3$) khi gradient tiêu biến |

<!--en:a5323c02-->
| **Gọt gradient toàn cục** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | Nhân cùng một số vô hướng lên toàn bộ tổng $\mathbf{g}$ | Chặn các gai cập nhật bùng nổ; không đổi được tỷ số giữa trễ gần và xa |

<!--en:4adf1b16-->
| **BPTT cắt xén (`detach`)** | Ngắt gradient qua ranh giới đoạn độ dài $T_0$ | Chặn bộ nhớ ở mức $O(T_0 bh)$ mỗi lần cập nhật | Chân trời gán tín hiệu học bị chặn $k < T_0$; bắt buộc đối với luồng dài |
