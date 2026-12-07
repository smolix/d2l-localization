<!--en:6a1d8dc7-->
# Mạng hồi tiếp có cổng

<!--en:9be19792-->
Mạng hồi tiếp thuần túy của :numref:`sec_rnn-scratch` sinh ra được các từ ngữ và dấu câu có thể nhận biết, nhưng ngữ pháp của nó nhanh chóng rệu rã chỉ sau hơn vài từ. Hãy xét việc dự đoán động từ theo sau cụm *"the keys to the cabinet in the hall"*: để chọn *"are"* thay vì *"is"*, mô hình phải nhớ được rằng danh từ *"keys"* nằm cách đó 30 ký tự ở dạng số nhiều. Vì mạng RNN thuần túy ghi đè toàn bộ trạng thái tại mỗi bước thông qua cùng một ma trận hồi tiếp và hàm phi tuyến $\tanh$, cả tín hiệu xuôi lẫn gradient lan truyền ngược đều suy giảm rất nhanh chỉ sau vài chục bước. Làm thế nào một mạng hồi tiếp có thể lưu giữ thông tin đã đọc qua hàng trăm bước?

<!--en:627e119b-->
Giải pháp ra đời vào cuối thập niên 1990 là để mạng tự quyết định, trên từng đơn vị và tại từng bước, tỷ lệ trạng thái cần giữ lại thông qua một *cổng* (gate): vector gồm các giá trị trong khoảng $(0, 1)$ được tính từ đầu vào hiện tại và trạng thái trước đó. Một đơn vị có cổng giữ gần mức $1$ sẽ truyền cả nội dung đang lưu lẫn gradient ngược đi qua bước thời gian gần như nguyên vẹn. Dưới đây chúng ta xây dựng hai kiến trúc có cổng kinh điển là bộ nhớ ngắn hạn dài (LSTM) và nút hồi tiếp có cổng (GRU), rồi đánh giá chúng trên tác vụ truy hồi có trễ tổng hợp cũng như trên chuẩn đánh giá WikiText-103 mức byte của :numref:`chap_transformers`. Dù cơ chế cổng giải quyết được bài toán lưu giữ tầm xa, việc phụ thuộc vào trạng thái trước đó vẫn buộc quá trình huấn luyện phải diễn ra tuần tự từng bước; :numref:`sec_linear-recurrence` sẽ gỡ bỏ nút thắt này.

<!--en:7ccd7d65-->
Xuyên suốt chương này, chúng ta viết các phương trình cho một chuỗi đơn lẻ bằng vector cột, trong khi mã nguồn xử lý các minibatch chuỗi bằng vector hàng.

<!--en:b19401fc-->
## Cơ chế cổng

<!--en:609da68f-->
### Tiêu biến gradient

<!--en:3c9e608e-->
Nhắc lại từ :numref:`subsec_bptt_analysis` cách gradient lan truyền qua một mạng RNN thuần túy có trạng thái ẩn $\mathbf{h}_t \in \mathbb{R}^d$:

<!--en:eb3d6908-->
Một nhiễu nhỏ tại $\mathbf{h}_{t-k}$ khi truyền tới $\mathbf{h}_t$ sẽ bị nhân với chuỗi tích gồm $k$ ma trận Jacobi theo bước $\mathbf{J}_s = \textrm{diag}(1 - \mathbf{h}_s^2)\,\mathbf{W}_\textrm{hh}$:

<!--en:4eb7b466-->
Đối với một đơn vị vô hướng đơn lẻ, mỗi nhân tử là $w(1 - h_s^2)$ có độ lớn tối đa bằng $|w|$. Khi $|w| < 1$, tích này co nhỏ nhanh ít nhất theo hàm mũ $|w|^k$ (với $w = 0.9$, giảm xuống còn khoảng $4\%$ sau 30 bước và $\le 0.003\%$ sau 100 bước).

<!--en:71d5728c-->
Đối với ma trận $\mathbf{W}_\textrm{hh}$, nếu giá trị suy biến lớn nhất của nó nhỏ hơn $1$, mỗi nhân tử đều co mọi vector nên tích bắt buộc phải tiêu biến. Qua nhiều bước, lũy thừa ma trận tăng giảm theo $\rho^k$, trong đó *bán kính phổ* (spectral radius) $\rho$ (độ lớn trị riêng cực đại) thỏa mãn $\rho \le \|\mathbf{W}_\textrm{hh}\|_2$. Nếu $\rho \approx 1$ và trạng thái còn nhỏ để $\tanh$ gần như tuyến tính, các thành phần dọc theo những vector riêng dẫn đầu có thể tồn tại qua nhiều bước, một chế độ giáp ranh mà ta sẽ quan sát thấy trong các thí nghiệm bên dưới. Khi rời xa ngưỡng $\rho \approx 1$, gradient hoặc sẽ bùng nổ (có thể chặn trên bằng gọt gradient) hoặc sẽ tiêu biến (không phép co giãn hậu kiểm nào khôi phục lại được).

<!--en:f1168068-->
### Bộ nhớ kiểu cộng

<!--en:a28f9280-->
Hệ thức truy hồi đơn giản nhất có ma trận Jacobi đơn vị là tổng tích lũy thuần túy $c_t = c_{t-1} + x_t$, có $\partial c_t / \partial c_{t-k} = 1$ ở mọi độ trễ $k$. Tuy nhiên, tổng không trọng số chẳng bao giờ quên: mọi đầu vào quá khứ đều chồng chập lên nhau với trọng số ngang nhau, khiến phương sai của trạng thái tăng dần theo độ dài chuỗi.

<!--en:e095d906-->
### Cổng dưới góc nhìn suy giảm học được

<!--en:a7a5ccc1-->
Để giữ lại các đầu vào liên quan đồng thời loại bỏ các đầu vào không liên quan, ta cho mạng chọn tại mỗi bước một tỷ lệ lưu giữ $f_t \in (0, 1)$ và một tỷ lệ nạp vào $i_t \in (0, 1)$ nhân với nội dung ứng viên mới $\tilde{c}_t$:

<!--en:d2da23ff-->
Dọc theo đường bộ nhớ trực tiếp, đạo hàm qua $k$ bước chính là tích của các tỷ lệ lưu giữ, $\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s$. Ở tỷ lệ giữ không đổi $f$, một giá trị đang lưu suy giảm theo $f^k$ với *chu kỳ bán rã* bằng $\ln 2 / \ln(1/f)$ bước: xấp xỉ 7 bước tại $f = 0.9$, 69 bước tại $f = 0.99$ và 693 bước tại $f = 0.999$. Đưa $f_t \to 1$ bảo toàn giá trị cùng gradient của nó vô thời hạn; đưa $f_t \to 0$ xóa sạch ô nhớ chỉ trong một bước duy nhất.

<!--en:54b03ac8-->
Trong một tầng có độ rộng $d$, bộ nhớ trở thành vector $\mathbf{c}_t \in \mathbb{R}^d$ đi kèm một trạng thái ẩn lộ ra ngoài $\mathbf{h}_t \in \mathbb{R}^d$. Mỗi *cổng* tính một vector thuộc $(0, 1)^d$ thông qua tầng sigmoid đọc đầu vào hiện tại $\mathbf{x}_t$ và đầu ra trước đó $\mathbf{h}_{t-1}$:

<!--en:06da2577-->
Khác với RNN thuần túy vốn nhân toàn bộ trạng thái với ma trận dày đặc $\mathbf{W}_\textrm{hh}$ và áp dụng $\tanh$ tại mỗi bước, bộ nhớ có cổng cập nhật từng tọa độ bằng phép nhân theo từng phần tử với hệ số học được riêng của nó là $f_{t,j} \in (0, 1)$. Vì $f_{t,j} \le 1$, gradient dọc theo đường bộ nhớ trực tiếp không thể bùng nổ, và việc giữ $f_{t,j}$ sát mức $1$ ngăn không cho chúng tiêu biến.

<!--en:dba65260-->
Vẫn còn hai chi tiết thực tiễn. Thứ nhất, khi $f_t \approx 1$, các lượt ghi lặp đi lặp lại vẫn có thể làm giá trị lưu trữ $c_t$ phình to, nên LSTM áp dụng hàm $\tanh$ khi đọc $\mathbf{c}_t$ ra thành $\mathbf{h}_t$. Thứ hai, dưới khởi tạo hệ số điều chỉnh bằng số không, các cổng sigmoid xuất phát gần mức $\sigma(0) = 1/2$ (chu kỳ bán rã chỉ vỏn vẹn một bước), nên mạng có cổng đủ khả năng biểu diễn bộ nhớ dài hạn nhưng mặc định không khởi đầu ở chế độ đó.

<!--en:0deed749-->
## Bộ nhớ ngắn hạn dài

<!--en:bb7e7fd6-->
### Ô nhớ

<!--en:ad235184-->
Kiến trúc *bộ nhớ ngắn hạn dài* (long short-term memory – LSTM) của :citet:`Hochreiter.Schmidhuber.1997`, được bổ sung thêm cổng quên của :citet:`Gers.Schmidhuber.Cummins.2000`, xây dựng một tầng hồi tiếp xoay quanh :eqref:`eq_lstm-gated-sum`. Nó duy trì hai vector có độ rộng $d$: một *ô nhớ* nội tại $\mathbf{c}_t$ tiến hóa thuần túy nhờ đóng mở cổng theo từng phần tử và phép cộng, cùng một *trạng thái ẩn* lộ ra ngoài $\mathbf{h}_t$ cung cấp góc nhìn đã nén và lọc qua cổng của $\mathbf{c}_t$ cho các tầng phía trên cũng như cho các cổng ở bước thời gian kế tiếp.

<!--en:f0a5121d-->
Ba cổng sigmoid gồm *cổng đầu vào* $\mathbf{i}_t$, *cổng quên* $\mathbf{f}_t$ và *cổng đầu ra* $\mathbf{o}_t$ điều khiển quyền truy cập vào ô nhớ:

<!--en:999ac456-->
Phép chiếu thứ tư kèm hàm kích hoạt $\tanh$ đề xuất *nút đầu vào* ứng viên $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc} \mathbf{x}_t + \mathbf{W}_\textrm{hc} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{c})$. Khi đó ô nhớ và trạng thái ẩn cập nhật qua phép nhân theo từng phần tử ($\odot$):

<!--en:3702a3c0-->
Việc tách biệt $\mathbf{c}_t$ khỏi $\mathbf{h}_t$ cho phép một đơn vị âm thầm giữ thông tin cho tới đúng thời điểm cần dùng: chẳng hạn, nếu $c_{t-1} = 0.8$ với $f_t = 0.95$, $i_t = 0.1$, $\tilde{c}_t = -0.5$ và $o_t = 0.2$, ô nhớ vẫn giữ ở mức $c_t = 0.71$ trong khi chỉ bộc lộ ra ngoài $h_t = 0.2\tanh(0.71) = 0.12$ (:numref:`fig_lstm_cell`).

<!--en:625da204-->
![Ô nhớ LSTM. Đầu ra trước đó $\mathbf{h}_{t-1}$ và đầu vào $\mathbf{x}_t$ đi vào bốn tầng: ba cổng sigmoid và một nút đầu vào $\tanh$. Ô nhớ $\mathbf{c}_t$ được cập nhật theo lối cộng có nhân tỷ lệ bởi cổng quên, còn cổng đầu ra điều khiển phần thông tin mà phần còn lại của mạng nhìn thấy.](../img/mdl-modernrnn-lstm-cell.svg)

<!--en:4d172920-->
Khi coi các cổng là cố định, ma trận Jacobi trực tiếp từ ô nhớ sang ô nhớ $\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1}$ đơn giản là $\textrm{diag}(\mathbf{f}_t)$ (đường ray trên cùng trong :numref:`fig_lstm_cell`). Đạo hàm toàn phần còn bao gồm các số hạng gián tiếp đi qua $\mathbf{h}_{t-1}$ và các cổng, nhưng đường ray ô nhớ tạo ra một xa lộ không suy giảm bất cứ khi nào $\mathbf{f}_t$ duy trì gần mức $1$.

<!--en:869d223f-->
### Lập trình

<!--en:4ca59599-->
Vì $\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ và $\mathbf{o}_t$ đều cùng đọc cặp $(\mathbf{x}_t, \mathbf{h}_{t-1})$, ta ghép chồng trọng số của chúng thành hai ma trận $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ và $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$, chỉ thực hiện một phép nhân ma trận duy nhất cho mỗi đầu vào rồi chia kết quả thành bốn phần bằng nhau.

<!--en:a75d2644-->
Để kiểm chứng rằng `LSTMScratch` tính đúng cùng hệ thức truy hồi như tầng LSTM tích hợp sẵn của framework, ta sao chép trọng số từ tầng thư viện sang lớp tự viết và đối chiếu đầu ra trên một batch ngẫu nhiên.

<!--en:3ac15281-->
Tầng thư viện ở đây là `nn.LSTM` hợp nhất.

<!--en:3797f97c-->
Tầng thư viện ở đây là `nnx.LSTMCell`.

<!--en:43ceb982-->
Hai đầu ra khớp nhau trong phạm vi sai số làm tròn float32 ($\sim 10^{-7}$), nên từ đây trở đi chúng ta sử dụng các tầng thư viện hợp nhất có tốc độ nhanh hơn.

<!--en:dbaace24-->
## Nút hồi tiếp có cổng

<!--en:a636cbdc-->
Liệu một tầng có cổng có thực sự cần tới hai vector trạng thái và ba cổng hay không? *Nút hồi tiếp có cổng* (gated recurrent unit – GRU) của :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` gộp ô nhớ và trạng thái ẩn thành một vector duy nhất $\mathbf{h}_t$ chỉ do hai cổng điều khiển (một *cổng đặt lại* $\mathbf{r}_t$ và một *cổng cập nhật* $\mathbf{z}_t$) mà vẫn đạt hiệu năng ngang ngửa LSTM trên nhiều tác vụ chuỗi :cite:`Chung.Gulcehre.Cho.ea.2014`:

<!--en:dbe59dd3-->
Cổng đặt lại lọc lượng thông tin từ $\mathbf{h}_{t-1}$ được phép đi vào *trạng thái ứng viên* đề xuất:

<!--en:2cd76dc6-->
Sau đó cổng cập nhật $\mathbf{z}_t$ nội suy lồi giữa trạng thái cũ và trạng thái ứng viên:

<!--en:db300ba9-->
Biểu thức :eqref:`gru_H` chính là tổng có cổng :eqref:`eq_lstm-gated-sum` với cổng quên và cổng đầu vào được ghép cặp ràng buộc ($f_t = z_t, i_t = 1 - z_t$). Vì mỗi tọa độ pha trộn lồi hai giá trị thuộc $[-1, 1]$, $\mathbf{h}_t$ tự động bị chặn trong đoạn $[-1, 1]$ mà không cần thêm hàm $\tanh$ ở đầu ra (:numref:`fig_gru_cell`), đồng thời một tầng GRU chỉ cần $6d^2$ trọng số hồi tiếp/đầu vào so với mức $8d^2$ của LSTM. (Các bản GRU hợp nhất trong thư viện áp dụng $\mathbf{r}_t$ *sau* khi nhân với $\mathbf{W}_\textrm{hh}$ để gộp toàn bộ các phép nhân ma trận hồi tiếp vào chung một lời gọi; xem phần bài tập.)

<!--en:fc2f9dbe-->
![Ô GRU. Cổng đặt lại lọc trạng thái trước đó bên trong ứng viên $\tilde{\mathbf{h}}_t$; cổng cập nhật pha trộn trạng thái cũ với ứng viên.](../img/mdl-modernrnn-gru-cell.svg)

<!--en:7e09b2af-->
## Huấn luyện các mạng có cổng

<!--en:ed16f781-->
### Truy hồi có trễ

<!--en:3854aee8-->
Các phương trình có cổng *cho phép* tạo ra bộ nhớ kéo dài hàng trăm bước, nhưng liệu hạ gradient có thực sự tìm ra chúng hay không? Chúng ta kiểm tra trực tiếp khả năng lưu giữ trên tác vụ *truy hồi có trễ* (delayed recall) tổng hợp: mỗi chuỗi mở đầu bằng một trong 8 ký hiệu mục tiêu (0–7), theo sau là $T - 1$ token đệm ngẫu nhiên rút từ 8 ký hiệu khác (8–15), và tại bước $T$ mô hình phải phân loại đúng ký hiệu ban đầu (độ chính xác đoán ngẫu nhiên là $1/8 = 0.125$).

<!--en:670e68f9-->
Mô hình đánh giá (`RecallModel`) nhúng các token vào không gian 32 chiều, chạy một tầng hồi tiếp đơn lẻ có độ rộng 64 rồi áp dụng bộ phân loại tuyến tính tại bước cuối cùng. Xuyên suốt chương này, ta khởi tạo mọi ma trận trọng số tuyến tính, tích chập và hồi tiếp bằng phân phối chuẩn LeCun (phương sai $1 / n_\textrm{in}$) kèm các hệ số điều chỉnh bằng số không (:numref:`sec_numerical_stability`).

<!--en:e19f0d4a-->
`init_lecun` áp dụng trọng số chuẩn LeCun và hệ số điều chỉnh bằng không trên các mô-đun tuyến tính, tích chập và hồi tiếp, còn `Recurrent` bọc các mô-đun hồi tiếp của PyTorch để chỉ trả về tensor chuỗi đầu ra.

<!--en:bd91aa99-->
Các tầng tuyến tính và phép chiếu đầu vào hồi tiếp của Flax vốn đã mặc định dùng chuẩn LeCun, trong khi hạt nhân hồi tiếp mặc định dùng ma trận trực giao; ta truyền `recurrent_kernel_init` để dùng chuẩn LeCun ở cả đó.

<!--en:e7e1a643-->
Chúng ta đối chiếu sáu cấu hình hồi tiếp chia thành ba cặp:

<!--en:c7260d18-->
1. **RNN thuần túy:** một mô hình dùng trọng số hồi tiếp chuẩn LeCun ($\sigma = 1/\sqrt{64} = 1/8$) và một mô hình đối chứng dùng trọng số phân phối đều trên $[-1/8, 1/8]$ (phương sai bằng $1/3$ chuẩn LeCun).

<!--en:529aca41-->
2. **LSTM và GRU mặc định:** hệ số điều chỉnh của cổng bằng không, nên mọi cổng xuất phát gần $\sigma(0) = 1/2$ (chu kỳ bán rã 1 bước).

<!--en:517ea473-->
3. **LSTM và GRU khởi tạo cổng giữ (`init_keep_gate`):** hệ số điều chỉnh cổng quên của LSTM và cổng cập nhật của GRU được khởi tạo ở mức $+5$ ($\sigma(5) = 0.993$, chu kỳ bán rã $\approx 100$ bước), đồng thời hệ số điều chỉnh cổng đầu vào của LSTM được đặt bằng $-5$ ($\sigma(-5) = 1 - \sigma(5) = 0.007$). Việc ghép cặp $b_\textrm{i} = -b_\textrm{f}$ chặn biên độ ô nhớ LSTM không vượt quá $\sigma(-5)/(1 - \sigma(5)) = 1$ qua các đoạn token đệm dài để hàm $\tanh$ đầu ra không bị bão hòa, khớp với cơ chế ghép cặp $1 - \mathbf{z}_t$ sẵn có của GRU (xem :citet:`Jozefowicz.Zaremba.Sutskever.2015` và *khởi tạo chrono* của :citet:`Tallec.Ollivier.2018`).

<!--en:244c051e-->
Mô hình đối chứng phân phối đều khớp với khởi tạo mặc định của `nn.RNN` trong PyTorch.

<!--en:4c82f655-->
Hãy lưu ý điều mà phép tính số học đơn giản dự báo cho các mạng có cổng mặc định với hệ số điều chỉnh bằng không: khi mọi cổng khởi đầu tại $1/2$, đường truyền trực tiếp giữa bước $1$ và bước $T$ bị suy giảm đi $2^{-(T-1)}$ theo cả hai chiều, tức xấp xỉ $10^{-6}$ tại $T = 20$ (vẫn phân giải được trong float32) nhưng tụt xuống $10^{-15}$ tại $T = 50$. Trạng thái tại bước $T$ cộng đóng góp của ký hiệu đầu vào chung với các đóng góp cỡ $O(1)$ của những bước gần đây, nên bất kỳ lượng nào nhỏ hơn độ chính xác tương đối $\sim 10^{-7}$ của float32 đều bị làm tròn mất trước khi phép đọc ra nhìn thấy, và gradient quay về embedding của ký hiệu đầu cũng nhỏ y như vậy. Vì thế ta kỳ vọng LSTM/GRU mặc định sẽ thành công ở $T = 20$ nhưng thất bại từ $T = 50$, trong khi các biến thể khởi tạo cổng giữ sẽ thành công ở mọi độ trễ lên tới $T = 200$.

<!--en:3b8b6a72-->
Ta lưu các hàm trợ giúp huấn luyện `train_queries`, `query_accuracy` và `train_delayed_recall` để tái sử dụng cho mọi tác vụ truy hồi tổng hợp trong chương này.

<!--en:2690f6f9-->
Trước khi huấn luyện, hãy kiểm tra thêm bán kính phổ và giá trị suy biến lớn nhất của hai cách khởi tạo RNN thuần túy cỡ $64 \times 64$:

<!--en:26989872-->
Ma trận chuẩn LeCun có bán kính phổ $1.02$ (nằm ngay ranh giới $\rho \approx 1$ nơi các mode riêng dẫn đầu không tiêu biến cũng không bùng nổ khi trạng thái còn nhỏ), trong khi ma trận phân phối đều theo thang mặc định có bán kính phổ $0.62$ (làm co trạng thái đi $\sim 0.6$ sau mỗi bước). Bây giờ ta huấn luyện hai hạt giống ngẫu nhiên cho cả sáu mô hình qua các độ trễ $T \in \{20, 50, 100, 200\}$.

<!--en:110da650-->
Kết quả thực nghiệm xác nhận phân tích trên đối với GRU cũng như ở mọi độ trễ $T \ge 50$, đồng thời bổ sung một hiệu chỉnh đáng chú ý cho LSTM:

<!--en:b5692cd5-->
- **LSTM và GRU mặc định so với khởi tạo cổng giữ:** Với hệ số điều chỉnh cổng bằng không, GRU thành công tại $T = 20$ và cả hai loại ô đều sụp về mức đoán ngẫu nhiên ($0.12$) khi $T \ge 50$. Tuy nhiên, LSTM mặc định vốn đã thiếu ổn định ngay tại $T = 20$, nơi phép ước tính số học dự đoán thành công. Ước tính đó mới chỉ tính riêng các cổng quên. Ta chưa cô lập nguyên nhân tuyệt đối, nhưng lời giải thích hợp lý nhất là ký hiệu đầu vào trong LSTM còn phải đi vào ô nhớ qua cổng đầu vào mở một nửa rồi đi ra qua cổng đầu ra mở một nửa kèm một hàm $\tanh$, đẩy ngưỡng $T = 20$ ra sát rìa khả năng khôi phục của quá trình huấn luyện. Khi dùng `init_keep_gate`, cả hai kiến trúc đều đạt độ chính xác $1.00$ ở mọi lần chạy trên mọi độ trễ lên tới $T = 200$.

<!--en:eb3c656b-->
- **RNN thuần túy ở ranh giới so với chế độ co:** Vì RNN chuẩn LeCun xuất phát với bán kính phổ $\rho \approx 1$, một số hạt giống ngẫu nhiên mang được ký hiệu đi xa đáng ngạc nhiên (thậm chí tới $T = 100$) dù thiếu nhất quán giữa các hạt giống, trong khi RNN thang mặc định có $\rho \approx 0.62$ lúc được lúc mất cho tới $T = 50$ và thất bại hoàn toàn ở mọi hạt giống từ $T = 100$ trở đi. Các cổng có hệ số điều chỉnh khởi tạo hợp lý đã biến sự lưu giữ phập phù dựa vào phổ ma trận thành cơ chế điều khiển bộ nhớ tin cậy tới từng đơn vị.

<!--en:7c259aa7-->
### Mạng có cổng trên dữ liệu văn bản

<!--en:2975b648-->
Trong :numref:`subsec_gpt-rnn-baseline`, một mạng RNN thuần túy một tầng rộng đã tụt lại sau mô hình GPT đa khối ngay sau vài byte ngữ cảnh đầu tiên và không bao giờ đuổi kịp. Để so sánh các bộ trộn chuỗi trên mặt bằng hoàn toàn bình đẳng, không làm lẫn lộn bản thân phép truy hồi với độ sâu phần dư và các tầng MLP theo vị trí, chúng ta đặt mọi bộ trộn trong chương này vào cùng một khung xương sống phần dư tiền chuẩn hóa (`SeqLM`), khớp với :numref:`sec_transformer-block`: tầng nhúng token, một chồng các khối mà mỗi khối áp dụng `H = H + mixer(norm(H))` theo sau là MLP hai tầng dùng GELU `H = H + mlp(H)`, và cuối cùng là chuẩn hóa theo tầng cùng đầu ra tuyến tính (:numref:`fig_seqlm_backbone`).

<!--en:5d939266-->
![Khung xương sống dùng chung `SeqLM`. Mỗi khối cộng đầu ra của bộ trộn, rồi sau đó là của MLP, vào luồng phần dư, mỗi nhánh đều đi sau tầng chuẩn hóa riêng. Chỉ duy nhất bộ trộn thay đổi giữa các mô hình trong chương này; các mô hình ngôn ngữ đều xếp chồng $L = 4$ khối.](../img/mdl-modernrnn-seqlm-backbone.svg)

<!--en:5155b5ae-->
Đường cơ sở dùng chú ý bên trong `SeqLM` là `AttentionMixer`, bọc chú ý đa đầu nhân quả kèm mã hóa vị trí quay RoPE (:numref:`sec_gpt`, :numref:`sec_positional-information`), khởi tạo chuẩn LeCun và một tầng tích chập nhân quả theo chiều sâu tùy chọn trên $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ (được dùng về sau trong :numref:`sec_hybrids`).

<!--en:5b9d52b2-->
Chúng ta cũng lưu ba hàm trợ giúp đánh giá dùng xuyên suốt cả chương. Trước hết, `loss_by_position` tính trung bình entropy chéo kiểm định theo đơn vị nat tại từng vị trí của cửa sổ ngữ cảnh:

<!--en:cf6ffb78-->
Tiếp theo, `train_text` huấn luyện mô hình trong 1000 bước bằng AdamW (khởi động tăng dần 100 bước lên $2 \times 10^{-3}$ rồi suy giảm cosin), còn `text_table` chạy hai hạt giống cho mỗi cấu hình để báo cáo số lượng tham số, mất mát kiểm định tổng thể và theo từng dải vị trí (`0-15`, `16-63`, `64-127`), cùng số mili-giây trên mỗi bước:

<!--en:8d04044e-->
Bây giờ ta đánh giá các bộ trộn hồi tiếp và chú ý trên WikiText-103 mức byte (`d2l.WikiText103`, cửa sổ 128 byte, kích thước batch 64):

<!--en:60d57e3b-->
Mỗi `text_model` xếp chồng 4 khối phần dư ở độ rộng $d = 256$, đối chiếu `RNN` thuần túy, `LSTM`, `GRU` và `attention` nhân quả 8 đầu, cộng thêm một RNN thuần túy mở rộng lên $d = 302$ để cân bằng số lượng tham số ($3.81\textrm{M}$ tham số, bằng đúng chồng GRU):

<!--en:c908f717-->
Gọi `text_table` sẽ huấn luyện hai lần chạy cho mỗi nhánh và in ra bảng so sánh trực diện:

<!--en:a8188d4f-->
Ba phát hiện nổi bật từ bảng kết quả:

<!--en:42e577bd-->
1. **Xếp chồng phần dư kết hợp cơ chế cổng:** Chỉ riêng việc đặt 4 tầng RNN $\tanh$ hẹp vào khung xương sống phần dư tiền chuẩn hóa kèm MLP đã đạt $\sim 1.35$ nat/byte, ngang ngửa mô hình GPT dùng SwiGLU 6 khối của :numref:`sec_gpt`. Thay bộ trộn RNN thuần túy bằng LSTM hoặc GRU giúp hạ mất mát kiểm định xuống thêm $0.05$ nat/byte nữa (còn $\sim 1.30$), trong khi việc mở rộng RNN thuần túy cho bằng số tham số của GRU (`RNN, d=302`) chỉ thu hẹp chưa đầy một phần ba cách biệt đó (khoảng $1.33$).

<!--en:888f5c11-->
2. **Khai thác ngữ cảnh ngắn:** Trên mọi mô hình trong chế độ 1000 bước, cửa sổ 128 byte này, mất mát giảm mạnh từ dải `0-15` sang `16-63` rồi thay đổi chưa tới $0.005$ sau byte 16. Ở đây các cổng giành được ưu thế nhờ quản lý ngữ cảnh byte tầm ngắn hiệu quả hơn chứ chưa phải nhờ mang bộ nhớ dài 100 bước; chồng chú ý (khoảng $1.38$) đã tụt lại sau các bộ trộn hồi tiếp ngay trong 16 byte đầu tiên ở ngân sách huấn luyện nhỏ này.

<!--en:c62c5daf-->
3. **Chi phí mỗi bước:** Dù đã dùng vòng lặp thư viện hợp nhất, LSTM và GRU vẫn tốn thời gian mỗi bước huấn luyện dài gấp $1.4\times$–$3\times$ so với RNN thuần túy. Nguyên nhân nằm ở khối lượng tính toán bên trong từng bước: ba hoặc bốn tích ma trận cho các cổng ở nơi mà RNN thuần túy chỉ tính một tích. Đó chưa phải là chi phí của tính tuần tự, bởi bản thân RNN thuần túy cũng phải chờ trạng thái ẩn của bước trước $\mathbf{h}_{t-1}$ theo đúng cách như vậy. Ở độ dài 128 bước, sự phụ thuộc nối tiếp ấy chưa phải chi phí áp đảo nên bảng này chưa bộc lộ nó. Phép quét độ dài của :numref:`subsec_linear-recurrence-cost` sẽ tách riêng yếu tố đó ra: tại đó thời gian mỗi bước của GRU tăng hơn mười lăm lần khi đi từ 512 lên 16 384 token.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:293efa7e-->
Trong mạng hồi tiếp thuần túy, tín hiệu và gradient phải đi qua tích các ma trận Jacobi theo bước do một ma trận dùng chung duy nhất $\mathbf{W}_\textrm{hh}$ chi phối, nên chỉ tồn tại qua những khoảng thời gian dài khi bán kính phổ nằm sát mức $1$. Các mạng hồi tiếp có cổng đưa vào đường bộ nhớ cộng theo từng phần tử $c_t = f_t c_{t-1} + i_t \tilde{c}_t$ do các cổng sigmoid học được điều khiển. LSTM tách riêng ô nhớ nội tại $\mathbf{c}_t$ (do cổng đầu vào, cổng quên và cổng đầu ra bảo vệ) khỏi trạng thái lộ ra ngoài $\mathbf{h}_t$, trong khi GRU ràng buộc cổng quên với cổng đầu vào ($1 - \mathbf{z}_t$) và lọc trạng thái hồi tiếp qua cổng đặt lại $\mathbf{r}_t$ ngay trên một vector trạng thái duy nhất. Trên bài toán truy hồi có trễ tổng hợp, việc khởi tạo cổng quên/cập nhật gần $1$ (`init_keep_gate`) mang tính quyết định, biến độ chính xác mức ngẫu nhiên ở $T \ge 50$ thành truy hồi đúng $100\%$ ở $T = 200$. Trên WikiText-103 mức byte bên trong khung xương sống phần dư (`SeqLM`), các bộ trộn LSTM và GRU vượt qua cả RNN thuần túy cùng độ rộng lẫn RNN thuần túy cân bằng tham số từ $0.03$–$0.05$ nat/byte, nhưng sự phụ thuộc vào $\mathbf{h}_{t-1}$ bên trong các cổng vẫn buộc quá trình huấn luyện phải chạy tuần tự qua $T$ bước.

<!--en:2294243a-->
## Bài tập

<!--en:ba88212b-->
1. **Giữ một giá trị qua thời gian.** Giả sử ký tự tại bước $s$ quyết định dự đoán ở một bước $t$ rất xa về sau, và một đơn vị LSTM có nhiệm vụ mang thông tin đó từ $s$ tới $t$.
    1. Hãy nêu giá trị mà từng cổng của đơn vị đó trong :eqref:`lstm_gates` nên nhận tại bước $s$, tại các bước nằm chặt giữa $s$ và $t$, cũng như tại bước $t$. Sau đó hãy trả lời câu hỏi tương tự cho cổng cập nhật của một đơn vị GRU trong :eqref:`gru_H`.
    1. Một cổng sigmoid không bao giờ chạm tới đúng bằng 1. Giả sử tiền kích hoạt của cổng quên giữ nguyên ở hằng số $b$, sao cho giá trị cổng bằng $\sigma(b)$ tại mọi bước. Bao nhiêu phần của giá trị lưu trữ còn sống sót sau $k$ bước dọc theo đường trực tiếp? Hằng số $b$ phải lớn đến mức nào để 90% giá trị còn giữ được sau 1000 bước?
    1. Hãy chứng minh rằng đặt hệ số điều chỉnh cổng quên bằng $\log(T - 1)$ sẽ cho giá trị cổng quên ban đầu bằng $1 - 1/T$ khi các trọng số bằng không, nhờ đó với $T$ lớn một giá trị đang lưu chỉ suy giảm đi xấp xỉ $e$ lần sau $T$ bước. Phương pháp *khởi tạo chrono* của :citet:`Tallec.Ollivier.2018` rút hệ số điều chỉnh cổng quên của mỗi đơn vị theo $\log u$ với $u$ phân phối đều trên $[1, T_\textrm{max} - 1]$, đồng thời đặt $\mathbf{b}_\textrm{i} =
       -\mathbf{b}_\textrm{f}$. Hãy chỉ ra rằng khi trọng số bằng không, cách đặt này làm cho $\mathbf{f}_t + \mathbf{i}_t = 1$, và hãy so sánh công thức cập nhật ô nhớ thu được với :eqref:`gru_H`.

<!--en:36eb5965-->
1. **Phép ép đầu ra.** Nút đầu vào $\tilde{\mathbf{c}}_t$ vốn đã được ép biên độ qua một hàm $\tanh$, thế nhưng :eqref:`lstm_update` vẫn áp dụng thêm một hàm $\tanh$ nữa lên $\mathbf{c}_t$ trước cổng đầu ra.
    1. Xuất phát từ $\mathbf{c}_0 = \mathbf{0}$, hãy chứng minh rằng mọi phần tử của $\mathbf{c}_t$ đều có độ lớn nhỏ hơn $t$. Hãy chứng minh thêm rằng nếu mọi giá trị cổng quên không vượt quá $f_\textrm{max} < 1$ và mọi giá trị cổng đầu vào không vượt quá $i_\textrm{max}$, thì mọi phần tử luôn có độ lớn nhỏ hơn $i_\textrm{max} / (1 - f_\textrm{max})$ với mọi $t$.
    1. Giả sử đầu ra được tính bằng $\mathbf{h}_t = \mathbf{o}_t \odot
       \mathbf{c}_t$ thay cho công thức chuẩn. Sau nhiều bước tích lũy, điều gì xảy ra với các tiền kích hoạt của cổng ở bước kế tiếp, và điều đó tác động thế nào tới các gradient truyền ngược qua cổng?

<!--en:cca46e2b-->
1. **Đặt lại trước hay sau phép nhân ma trận.** Các tầng GRU hợp nhất trong những framework học sâu áp dụng cổng đặt lại sau phép nhân ma trận hồi tiếp. Bỏ qua vị trí đặt các số hạng hệ số điều chỉnh, chúng tính ứng viên theo công thức
   $$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_\textrm{xh} \mathbf{x}_t + \mathbf{r}_t \odot (\mathbf{W}_\textrm{hh} \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h})$$
   thay cho :eqref:`gru_tilde_H`.
    1. Hãy chứng minh rằng hai công thức ứng viên trùng nhau với mọi $\mathbf{r}_t$ và $\mathbf{h}_{t-1}$ khi và chỉ khi $\mathbf{W}_\textrm{hh}$ là ma trận đường chéo. Đối với $\mathbf{W}_\textrm{hh}$ tổng quát, những giá trị nào của cổng đặt lại vẫn làm cho hai công thức cho kết quả như nhau?
    1. Các tích đầu vào $\mathbf{W}_{\textrm{x}\cdot} \mathbf{x}_t$ tại mọi bước có thể được tính gộp thành một phép nhân lớn duy nhất trước khi bắt đầu vòng lặp truy hồi. Dưới mỗi dạng công thức ứng viên, mỗi bước thời gian phải thực hiện nối tiếp nhau bao nhiêu phép nhân ma trận có liên quan tới trạng thái trước đó? Vì sao các hạt nhân GRU hợp nhất lại chọn dạng công thức ở trên?

<!--en:fc179a87-->
4. [code] **Lập trình GRU từ đầu.** Hãy viết lớp `GRUScratch` bằng cách chỉnh sửa `LSTMScratch`: ba nhánh chiếu tuân theo :eqref:`gru_gates` và :eqref:`gru_tilde_H`, bước cập nhật :eqref:`gru_H` và trạng thái chỉ gồm duy nhất $\mathbf{h}_t$.
    1. Hãy sao chép trọng số từ tầng GRU của thư viện sang tầng của bạn giống như ta đã làm với LSTM rồi so sánh hai đầu ra. Chúng sẽ chưa khớp nhau. Hãy vận dụng bài tập ngay trước để sửa đúng một dòng trong tầng của bạn sao cho hai đầu ra khớp nhau hoàn toàn. (Đồng thời giữ một phần ba cuối của `bias_hh_l0`, tức hệ số điều chỉnh hồi tiếp của ứng viên, làm vector riêng bên trong cổng đặt lại, hoặc gán nó bằng không trước khi sao chép.)
    1. Hãy loại bỏ cổng đặt lại bằng cách cố định $\mathbf{r}_t = \mathbf{1}$, và ở một tầng thứ hai loại bỏ cổng cập nhật bằng cách cố định $\mathbf{z}_t =
       \mathbf{0}$. Trước khi huấn luyện, hãy dự đoán từ :eqref:`gru_H` xem việc loại bỏ cổng nào gây hại nặng hơn cho bài toán truy hồi có trễ. Sau đó hãy chạy thí nghiệm của :numref:`subsec_delayed-recall` để kiểm chứng dự đoán của bạn.

<!--en:e6ee5b3c-->
4. [code] **Lập trình GRU từ đầu.** Hãy viết lớp `GRUScratch` bằng cách chỉnh sửa `LSTMScratch`: ba nhánh chiếu tuân theo :eqref:`gru_gates` và :eqref:`gru_tilde_H`, bước cập nhật :eqref:`gru_H` và trạng thái chỉ gồm duy nhất $\mathbf{h}_t$.
    1. Hãy sao chép trọng số từ tầng GRU của thư viện sang tầng của bạn giống như ta đã làm với LSTM rồi so sánh hai đầu ra. Chúng sẽ chưa khớp nhau. Hãy vận dụng bài tập ngay trước để sửa đúng một dòng trong tầng của bạn sao cho hai đầu ra khớp nhau hoàn toàn.
    1. Hãy loại bỏ cổng đặt lại bằng cách cố định $\mathbf{r}_t = \mathbf{1}$, và ở một tầng thứ hai loại bỏ cổng cập nhật bằng cách cố định $\mathbf{z}_t =
       \mathbf{0}$. Trước khi huấn luyện, hãy dự đoán từ :eqref:`gru_H` xem việc loại bỏ cổng nào gây hại nặng hơn cho bài toán truy hồi có trễ. Sau đó hãy chạy thí nghiệm của :numref:`subsec_delayed-recall` để kiểm chứng dự đoán của bạn.

<!--en:f4fc336c-->
5. [code] **Các đường truyền khác của ô nhớ.** ● Hãy xét một mạng LSTM có một đầu vào và một đơn vị ẩn, sao cho mọi đại lượng trong :eqref:`lstm_gates` và :eqref:`lstm_update` đều là số vô hướng, đồng thời ký hiệu $w_\textrm{hf}$, $w_\textrm{hi}$ và $w_\textrm{hc}$ lần lượt cho trọng số hồi tiếp của cổng quên, cổng đầu vào và nút đầu vào.
    1. Cổng đầu ra $o_{t-1}$ phụ thuộc vào $h_{t-2}$ nhưng không phụ thuộc vào $c_{t-1}$. Sử dụng $h_{t-1} = o_{t-1} \tanh(c_{t-1})$, hãy suy dẫn đạo hàm toàn phần $\textrm{d}c_t / \textrm{d}c_{t-1}$. Hãy viết nó dưới dạng giá trị đường truyền trực tiếp $f_t$ cộng thêm một số hạng hiệu chỉnh, rồi phân tích số hạng hiệu chỉnh thành tích của một thừa số từ bước $t$ với đạo hàm $\textrm{d}h_{t-1} / \textrm{d}c_{t-1}$.
    1. Với những giá trị nào của các cổng, của $\tilde{c}_t$ và của $c_{t-1}$ thì số hạng hiệu chỉnh đó triệt tiêu? Mạng có thể chủ động thiết lập những điều kiện nào trong số đó thông qua các cổng của mình trong lúc ô nhớ đang lưu giữ một giá trị?
    1. Hãy huấn luyện một mạng LSTM trên bài toán truy hồi có trễ ở một độ trễ mà mạng giải thành công. Trên một chuỗi kiểm tra, hãy tính chuẩn gradient của hàm mất mát theo ô nhớ $\mathbf{c}_{T-k}$ với mọi $k$ bằng vi phân tự động, rồi so sánh với gradient chỉ truyền qua riêng đường trực tiếp (nhân từng phần tử gradient tại $\mathbf{c}_T$ với tích các giá trị cổng quên trên $k$ bước cuối cùng). Hai đường cong bắt đầu tách nhau ở đâu và đường nào lớn hơn?

<!--en:7e0201f4-->
1. [code] **Rò rỉ thông tin hai chiều.** ● Một tầng hồi tiếp cũng có thể đọc chuỗi theo chiều ngược lại. Mạng *hai chiều* :cite:`Schuster.Paliwal.1997` chạy thêm một tầng thứ hai từ bước cuối về bước đầu rồi ghép nối đầu ra của hai tầng lại, sao cho biểu diễn tại mỗi vị trí phụ thuộc vào toàn bộ chuỗi. Cấu trúc này rất hữu ích bất cứ khi nào toàn bộ chuỗi đầu vào được cho trước ngay từ đầu, chẳng hạn khi gán nhãn từ loại cho câu hoặc mã hóa câu nguồn để dịch. Nhưng mô hình ngôn ngữ lại là chuyện khác hẳn.
    1. Hãy xây dựng một bộ trộn hai chiều bằng cách chạy tầng LSTM thứ hai trên chuỗi đảo ngược, lật ngược lại các đầu ra của nó, ghép nối chúng với đầu ra của tầng LSTM xuôi rồi chiếu kết quả trở về độ rộng $d$. Hãy huấn luyện `SeqLM` dùng các bộ trộn như vậy thay cho các tầng LSTM của :numref:`subsec_deep-rnn` bằng `train_text`, và so sánh mất mát kiểm định với mô hình một chiều xuôi. Hãy giải thích con số thu được: tầng chạy ngược đọc đầu vào nào tại vị trí $t$? Mô hình có thể làm được gì ở thời điểm sinh văn bản khi các byte phía sau còn chưa tồn tại?
    1. Một bộ dự đoán hai chiều không rò rỉ cho byte $x_t$ sẽ kết hợp trạng thái xuôi ngay sau bước $t-1$ với trạng thái ngược ngay sau bước $t+1$, tức mô hình hóa xác suất của $x_t$ khi biết tất cả các byte còn lại trong cửa sổ. Bằng một ví dụ chuỗi gồm hai token nhị phân, hãy chứng minh rằng tích các xác suất có điều kiện này theo $t$ không nhất thiết có tổng bằng một trên toàn bộ không gian các chuỗi. Điều này hàm ý gì đối với việc dùng tích đó để chấm điểm toàn chuỗi hoặc báo cáo perplexity?

<!--en:922f4127-->
[Thảo luận](https://d2l.discourse.group/t/1057)

<!--en:9ae4b930-->
[Thảo luận](https://d2l.discourse.group/t/18016)

<!--en:ebf0985c-->
Mạng hồi tiếp có cổng: LSTM và GRU<br>**tiêu biến gradient · cổng suy giảm sigmoid · ô nhớ · khởi tạo hệ số điều chỉnh cổng · bộ trộn chuỗi phần dư**

<!--en:108647b1-->
::: {.slide title="Vì sao RNN thuần túy đánh mất ngữ cảnh ngữ pháp tầm xa"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:7103ba49-->
- **Ghi đè toàn bộ trạng thái:** Mỗi bước đều nhân $\mathbf{h}_{t-1}$ với $\mathbf{W}_\textrm{hh}$ rồi ép qua hàm $\tanh$.

<!--en:3bb174bc-->
- **Suy giảm tín hiệu theo cấp số nhân:** Tại $w = 0.9$, nhiễu co nhỏ xuống $0.9^{30} \approx 4\%$ sau $30$ bước và $0.9^{100} \approx 0.003\%$ sau $100$ bước.

<!--en:8520e448-->
::: {.slide title="Tích ma trận Jacobi và ranh giới bán kính phổ"}

<!--en:3f6eb9b2-->
[Tiêu biến và bùng nổ gradient]{.kicker}

<!--en:a4717ead-->
- **Chế độ co so với chế độ giãn:** Vì $|1 - h_s^2| \le 1$, lũy thừa co giãn theo $\rho^k$ ($\rho = \max_i |\lambda_i(\mathbf{W}_\textrm{hh})|$), tiêu biến khi $\rho < 1$ và bùng nổ khi $\rho > 1$.

<!--en:0a9d68d6-->
- **Tính bất đối xứng của sự cố:** Gọt gradient chặn được bùng nổ, nhưng không thể cứu các gradient trễ dài đã tràn dưới về không.

<!--en:0cfd9f2e-->
::: {.slide title="Từ tổng tích lũy không bị chặn đến các cổng suy giảm học được"}

<!--en:1eb1f3ff-->
[Nguyên lý đóng mở cổng]{.kicker}

<!--en:49379e14-->
- **Xa lộ gradient theo từng phần tử:** Dọc theo đường ray bộ nhớ trực tiếp, $\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s \le 1$ mà không có phép nhân ma trận $\mathbf{W}_\textrm{hh}$.

<!--en:9ff7eb72-->
- **Tầm nhớ điều chỉnh được:** Giữ $f_t \approx 0.99$–$0.999$ kéo dài chu kỳ bán rã bộ nhớ từ $1$ bước lên $69$–$693$ bước.

<!--en:62e78e80-->
::: {.slide title="Kiến trúc bộ nhớ ngắn hạn dài (LSTM)"}

<!--en:3c66796d-->
[Cơ chế LSTM]{.kicker}

<!--en:fdb4f04c-->
LSTM (Hochreiter và Schmidhuber, 1997; Gers và cộng sự, 2000) duy trì một **ô nhớ** nội tại $\mathbf{c}_t \in \mathbb{R}^d$ và một **trạng thái ẩn** lộ ra ngoài $\mathbf{h}_t \in \mathbb{R}^d$:

<!--en:4af7bd2e-->
- **Ba cổng sigmoid trong $(0, 1)^d$:** Cổng đầu vào $\mathbf{i}_t$, cổng quên $\mathbf{f}_t$ và cổng đầu ra $\mathbf{o}_t$ đều áp dụng $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$.

<!--en:a58daf49-->
- **Nút đầu vào ứng viên:** $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc}\mathbf{x}_t + \mathbf{W}_\textrm{hc}\mathbf{h}_{t-1} + \mathbf{b}_\textrm{c}) \in (-1, 1)^d$.

<!--en:05d8fa3b-->
- **Cập nhật ô nhớ kiểu cộng và đọc ra qua cổng:**
  $$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$
  với trạng thái lộ ra ngoài $\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$.

<!--en:7633d7f4-->
::: {.slide title="Tách biệt lưu trữ nội tại khỏi đầu ra bộc lộ"}

<!--en:e37170a7-->
[Lưu giữ âm thầm và xa lộ gradient]{.kicker}

<!--en:fded6141-->
- **Lưu trữ âm thầm cho tới khi cần:** Giữ $f_t = 0.95, i_t = 0.1$ bảo toàn $c_t = 0.71$ trong khi cổng đầu ra khép nhỏ ($o_t = 0.2$) che chắn cho các tầng phía sau ($h_t = 0.12$).

<!--en:50056636-->
- **Chặn biên độ ô nhớ:** Hàm ép $\tanh(\mathbf{c}_t)$ lúc đọc ra giữ $\mathbf{h}_t \in (-1, 1)^d$ ngay cả khi nhiều lượt ghi đẩy $|c_t| > 1$.

<!--en:fb0eeaa3-->
- **Ma trận Jacobi trực tiếp của ô nhớ:** Dọc theo đường ray ô nhớ phía trên, $\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1} = \textrm{diag}(\mathbf{f}_t)$.

<!--en:ed1edc1f-->
::: {.slide title="Phép chiếu ma trận hợp nhất 4 cổng và kiểm chứng" only="pytorch"}

<!--en:61aefc63-->
[Lập trình LSTM]{.kicker}

<!--en:f933c041-->
Vì $\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ và $\mathbf{o}_t$ đều cùng đọc $(\mathbf{x}_t, \mathbf{h}_{t-1})$, việc ghép trọng số của chúng thành $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ và $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$ giúp tính cả bốn tiền kích hoạt chỉ trong một phép nhân ma trận theo batch mỗi bước:

<!--en:adcf8cc0-->
Vòng lặp tự viết từ đầu khớp với `nn.LSTM` hợp nhất tới mức sai số làm tròn `float32` ($\sim 10^{-7}$), nên ta dùng các hạt nhân thư viện hợp nhất khi huấn luyện.

<!--en:2ef06a9a-->
::: {.slide title="Phép chiếu ma trận hợp nhất 4 cổng và kiểm chứng" only="jax"}

<!--en:61aefc63-2-->
[Lập trình LSTM]{.kicker}

<!--en:f933c041-2-->
Vì $\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ và $\mathbf{o}_t$ đều cùng đọc $(\mathbf{x}_t, \mathbf{h}_{t-1})$, việc ghép trọng số của chúng thành $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ và $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$ giúp tính cả bốn tiền kích hoạt chỉ trong một phép nhân ma trận theo batch mỗi bước:

<!--en:0b6a34a6-->
Vòng lặp tự viết từ đầu khớp với `nnx.LSTMCell` tới mức sai số làm tròn `float32` ($\sim 10^{-7}$), nên ta dùng các hạt nhân thư viện hợp nhất khi huấn luyện.

<!--en:7a6217cd-->
::: {.slide title="Nút hồi tiếp có cổng (GRU): ghép cặp đặt lại và cập nhật"}

<!--en:72ee2d92-->
[Kiến trúc GRU]{.kicker}

<!--en:9987a487-->
GRU (Cho và cộng sự, 2014) gộp ô nhớ và trạng thái ẩn thành một vector duy nhất $\mathbf{h}_t \in \mathbb{R}^d$ do hai cổng điều khiển:

<!--en:9a4bdf79-->
- **Cổng đặt lại $\mathbf{r}_t$ và cổng cập nhật $\mathbf{z}_t$:** Cả hai đều được tính qua $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$.

<!--en:981a5fec-->
- **Ứng viên lọc qua cổng đặt lại:** $\mathbf{r}_t$ điều tiết lượng trạng thái quá khứ đi vào đề xuất phi tuyến:
  $$\tilde{\mathbf{h}}_t = \tanh\big(\mathbf{W}_\textrm{xh}\mathbf{x}_t + \mathbf{W}_\textrm{hh}(\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h}\big)$$

<!--en:0c562117-->
- **Nội suy lồi ($i_t = 1 - f_t$):**
  $$\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$$

<!--en:dbe0dff9-->
::: {.slide title="LSTM so với GRU: đánh đổi về cấu trúc và hệ thống"}

<!--en:61810873-->
[So sánh kiến trúc]{.kicker}

<!--en:1c126ac6-->
- **Số lượng trạng thái và cổng:** LSTM mang hai vector $(\mathbf{c}_t, \mathbf{h}_t)$ điều khiển bởi 3 cổng độc lập ($8d^2$ tham số); GRU mang một vector $\mathbf{h}_t$ với 2 cổng ($6d^2$ tham số, gọn hơn $25\%$).

<!--en:ebb04294-->
- **Cơ chế chặn biên độ:** LSTM chặn $\mathbf{h}_t$ qua phép đọc $\tanh(\mathbf{c}_t)$, trong khi tổ hợp lồi $\mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$ của GRU tự động giữ $\mathbf{h}_t \in [-1, 1]^d$.

<!--en:cb528d8a-->
::: {.slide title="Bài kiểm tra áp lực tổng hợp: chuẩn đánh giá truy hồi có trễ"}

<!--en:5e7332f1-->
[Thiết lập thực nghiệm]{.kicker}

<!--en:2f678452-->
Các phương trình có cổng *biểu diễn* được bộ nhớ dài hạn, nhưng liệu hạ gradient có thực sự khám phá ra chúng? Ta kiểm tra khả năng lưu giữ trên bài toán **truy hồi có trễ** tổng hợp:

<!--en:56caead4-->
- **Cấu trúc tác vụ:** Bước $1$ đưa ra một ký hiệu mục tiêu rút từ $\{0, \ldots, 7\}$, theo sau là $T - 1$ token đệm ngẫu nhiên rút từ $\{8, \ldots, 15\}$. Tại bước $T$, mạng phải phân loại ký hiệu ban đầu (độ chính xác ngẫu nhiên $= 1/8 = 0.125$).

<!--en:44e65bed-->
- **Kiến trúc (`RecallModel`):** Nhúng token ($d_\textrm{in} = 32$) $\to$ một tầng hồi tiếp duy nhất ($d = 64$, trọng số chuẩn LeCun) $\to$ bộ phân loại tuyến tính tại bước $T$, huấn luyện trong $1{,}500$ bước Adam ($\text{lr} = 3 \times 10^{-3}$, kích thước batch $128$).

<!--en:e28e7fc3-->
::: {.slide title="Cạm bẫy: cổng có hệ số điều chỉnh bằng 0 khởi đầu với tầm nhớ 1 bước"}

<!--en:4f4ec00e-->
[Nguy cơ từ khởi tạo]{.kicker}

<!--en:60de47a1-->
- **Chu kỳ bán rã ban đầu chỉ một bước:** Với $\mathbf{b}_\textrm{f} = \mathbf{0}$, các cổng xuất phát tại $\sigma(0) = 1/2$, làm suy giảm gradient trực tiếp từ bước $T$ về bước $1$ đi $2^{-(T-1)}$ lần.

<!--en:44b8bb72-->
- **Bức tường tràn dưới tại $T \ge 50$:** Trong khi $2^{-19} \approx 1.9 \times 10^{-6}$ tại $T=20$ vẫn còn tồn tại trong `float32`, mức $2^{-49} \approx 1.8 \times 10^{-15}$ tại $T=50$ bị làm tròn biến mất ngay khi trạng thái cộng nó vào các đóng góp cỡ $O(1)$ của những bước gần đây.

<!--en:7b1b562c-->
::: {.slide title="Khởi tạo cổng giữ và chặn biên độ ô nhớ"}

<!--en:e33612ff-->
[Hệ số điều chỉnh chrono và cổng giữ]{.kicker}

<!--en:7c18aee3-->
- **Tầm nhìn ban đầu 100 bước:** Đặt $b_\textrm{f} = +5$ giúp cổng khởi đầu tại $\sigma(5) \approx 0.9933$ ($\tau_{1/2} \approx 103$ bước), bảo toàn $0.9933^{50} \approx 71\%$ gradient qua $50$ bước.

<!--en:d27dfe23-->
- **Ghép cặp hệ số điều chỉnh đầu vào ($b_\textrm{i} = -5$):** Để mặc $b_\textrm{i} = 0$ khiến ô nhớ LSTM phình tới $|c_t| \le 0.5 / 0.0067 \approx 75$; đặt $b_\textrm{i} = -b_\textrm{f} = -5$ gắn kết $i_t = 1 - f_t$ giúp giữ $|c_t| \le 1$.

<!--en:a4fea71a-->
::: {.slide title="Khởi tạo RNN thuần túy: giáp ranh đơn vị so với co"}

<!--en:fa72b027-->
[Phân tích bán kính phổ]{.kicker}

<!--en:ea14933f-->
Trước khi huấn luyện, ta cũng so sánh hai cách khởi tạo ma trận hồi tiếp $\mathbf{W}_\textrm{hh}$ cỡ $64 \times 64$ của RNN thuần túy:

<!--en:2432fe21-->
- **Chuẩn LeCun ($\mathcal{N}(0, 1/64)$):** Theo định luật tròn của lý thuyết ma trận ngẫu nhiên, các trị riêng lấp đầy đĩa đơn vị ($\rho \approx 1.02$) dù giá trị suy biến lớn nhất $\approx 2.0$. Các trạng thái nhỏ dọc theo mode riêng dẫn đầu không tiêu biến cũng không bùng nổ.

<!--en:445b54d6-->
- **Phân phối đều mặc định ($\mathcal{U}[-1/8, 1/8]$):** Có phương sai bằng $1/3$ chuẩn LeCun, cho bán kính phổ $\rho \approx 0.62$ và làm co mọi tín hiệu theo tốc độ $\sim 0.6^k$.

<!--en:2ea6e4f5-->
::: {.slide title="Kết quả truy hồi có trễ từ 20 đến 200 bước thời gian"}

<!--en:dfdf448d-->
[Kết quả thực nghiệm]{.kicker}

<!--en:f3e35938-->
Độ chính xác qua hai hạt giống ngẫu nhiên tại các độ trễ $T \in \{20, 50, 100, 200\}$ (ngẫu nhiên $= 0.125$):

<!--en:7646dc3b-->
Khởi tạo hệ số điều chỉnh cổng quên/cập nhật bằng $+5$ (`keep gate`) biến sự thất bại hoàn toàn ($0.12$) ở $T \ge 50$ thành độ chính xác $1.00$ trên mọi hạt giống và mọi độ trễ lên tới $T = 200$.

<!--en:b248e9d2-->
::: {.slide title="Vì sao khởi tạo cổng quyết định khả năng truy hồi tầm xa"}

<!--en:c77cc3d1-->
[Diễn giải kết quả quét truy hồi]{.kicker}

<!--en:6fada77c-->
Đối chiếu ba cặp mô hình trong bảng truy hồi có trễ giúp tách bạch vai trò của kiến trúc khỏi vai trò của khởi tạo:

<!--en:f02ff73c-->
- **LSTM và GRU hệ số điều chỉnh bằng không:** GRU giải được $T = 20$ ($1.00$) còn LSTM đã phập phù ngay ở đó ($0.2$–$1.00$); cả hai đều sụp xuống mức ngẫu nhiên ($0.12$–$0.14$) tại $T \in \{50, 100, 200\}$ vì đóng góp cỡ $2^{-49}$ bị làm tròn mất trong `float32`.

<!--en:8b469768-->
- **LSTM và GRU cổng giữ:** Kiến trúc và số lượng tham số giống hệt, nhưng chỉ cần xuất phát tại $\sigma(5) = 0.993$ là đạt **độ chính xác $1.00$ trong mọi lần chạy** từ $T = 20$ đến $T = 200$.

<!--en:29f7f6f1-->
- **RNN thuần túy giáp ranh so với co:** RNN chuẩn LeCun có $\rho \approx 1.02$ đôi lúc mang được ký hiệu tới $T = 100$ (dao động lớn giữa các hạt giống), trong khi RNN phân phối đều có $\rho \approx 0.62$ phập phù tới $T = 50$ và thất bại hoàn toàn từ $T = 100$ trở đi.

<!--en:143507d0-->
Cơ chế cổng thay thế việc căn chỉnh trị riêng mong manh trên toàn ma trận bằng **suy giảm học được trên từng đơn vị**, miễn là các hệ số điều chỉnh ban đầu giữ cho chân trời gradient luôn mở.

<!--en:671fc43b-->
::: {.slide title="Chuẩn đánh giá ngôn ngữ công bằng qua chồng phần dư dùng chung"}

<!--en:7a563f94-->
[Khung xương sống SeqLM]{.kicker}

<!--en:16332701-->
- **Kiến trúc có đối chứng:** Nhúng byte $\to$ $4$ khối phần dư tiền chuẩn hóa ($d = 256$, MLP GELU rộng $4d$) $\to$ LayerNorm + đầu ra tuyến tính trên các cửa sổ WikiText-103 dài 128 byte.

<!--en:c0c2dc4d-->
- **Cô lập bộ trộn:** Chỉ duy nhất `mixer(·)` thay đổi xuyên suốt §§{sec_lstm}–§{num:sec_hybrids}.

<!--en:99503069-->
::: {.slide title="WikiText-103 mức byte: đối chiếu trực diện các bộ trộn"}

<!--en:a94e4287-->
[Chuẩn đánh giá mô hình hóa ngôn ngữ]{.kicker}

<!--en:71a0f821-->
Hai lần chạy cho mỗi cấu hình, báo cáo số tham số, mất mát kiểm định tổng thể (nat/byte), mất mát theo từng dải vị trí cửa sổ (`0-15`, `16-63`, `64-127`) và thời gian mỗi bước huấn luyện:

<!--en:376d2625-->
::: {.slide title="Mổ xẻ kết quả WikiText-103 và độ trễ mỗi bước"}

<!--en:8d68a0f4-->
[Chất lượng so với chi phí bước]{.kicker}

<!--en:5b9a50d9-->
Ba bài học về hệ thống và mô hình hóa rút ra từ chuẩn đánh giá WikiText-103:

<!--en:554bcf87-->
1. **Chồng phần dư thu hẹp khoảng cách của RNN thuần túy:** Chỉ cần đặt $4$ tầng RNN $\tanh$ hẹp vào trong `SeqLM` đã đạt $\sim 1.35$ nat/byte, ngang ngửa mô hình GPT dùng SwiGLU 6 khối của §{num:chap_transformers} và vượt qua chồng `attention` dùng GELU 4 khối ($1.38$) ở ngân sách $1{,}000$ bước này.

<!--en:2fbf567c-->
2. **Cơ chế cổng hiệu quả hơn tăng số tham số thô:** Thay RNN thuần túy bằng `LSTM` hoặc `GRU` giúp giảm mất mát thêm $0.05$ nat/byte xuống $\sim 1.30$, trong khi mở rộng RNN thuần túy cho bằng $3.81\text{M}$ tham số của GRU (`RNN, d=302`) chỉ thu hẹp chưa đầy một phần ba khoảng cách đó ($\sim 1.33$).

<!--en:f849879b-->
3. **Chi phí mỗi bước:** `LSTM` và `GRU` chạy **lâu hơn $1.4\times$–$3\times$ mỗi bước** so với RNN thuần túy vì mỗi bước phải tính ba hoặc bốn tích ma trận cho cổng thay vì một. Cả ba đều phải chờ $\mathbf{h}_{t-1}$; phép quét độ dài ở §{sec_linear-recurrence} sẽ cô lập riêng chi phí tuần tự đó.

<!--en:7f673778-->
::: {.slide title="Kiểm tra khái niệm: chu kỳ bán rã của cổng và cận bão hòa"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:38a668a3-->
Hãy giải ba câu hỏi thiết kế sau:

<!--en:a945c0d7-->
1. Nếu cổng quên của LSTM được giữ ở mức $f_t = 0.99$, chu kỳ bán rã bộ nhớ của nó bằng bao nhiêu bước, và bao nhiêu phần gradient ô nhớ trực tiếp còn tồn tại sau $k = 100$ bước?

<!--en:34910dc4-->
2. Vì sao `init_keep_gate` đặt hệ số điều chỉnh cổng đầu vào của LSTM bằng $b_\textrm{i} = -5$ đi kèm với $b_\textrm{f} = +5$, trong khi GRU chỉ cần đặt $b_\textrm{z} = +5$?

<!--en:0aa2aab7-->
3. Vì sao gọt gradient ổn định được một mạng RNN có bán kính phổ $\rho = 1.3$, nhưng không thể sửa được lỗi của LSTM có hệ số điều chỉnh bằng không trên bài toán truy hồi có trễ $100$ bước?

<!--en:557b98b6-->
**Đáp án:**

<!--en:7b6e0fba-->
1. Chu kỳ bán rã $\tau_{1/2} = \ln 2 / \ln(1/0.99) \approx \mathbf{69\text{ steps}}$; sau $100$ bước, còn $0.99^{100} \approx \mathbf{36.6\%}$ gradient trực tiếp sống sót.

<!--en:16a6fdb9-->
2. GRU tự động ràng buộc trọng số nạp vào bằng $1 - z_t = 1 - \sigma(5) = \sigma(-5)$; còn trong LSTM, nếu để $b_\textrm{i} = 0$ ($i_t = 0.5$) thì trạng thái ô nhớ có thể phình lên tới $0.5 / (1 - 0.9933) \approx 75$, làm bão hòa hàm $\tanh(c_t)$.

<!--en:b02d74d4-->
3. Gọt gradient chỉ co nhỏ các gradient quá lớn xuống, trong khi $2^{-99} \approx 1.6 \times 10^{-30}$ bị tràn dưới về không trong `float32` khi cộng với gradient của các bước gần đây, làm mất hoàn toàn thông tin hướng cập nhật.

<!--en:850eef61-->
::: {.slide title="Tóm tắt: kiến trúc hồi tiếp thuần túy so với hồi tiếp có cổng"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:d9461fc0-->
| Kiến trúc / thiết lập | Đường bộ nhớ trực tiếp | Số tham số hồi tiếp ($d_\textrm{in}=d$) | Độ chính xác truy hồi $T=200$ | WikiText-103 (nat/byte) | Độ sâu huấn luyện |

<!--en:05f7c249-->
| **RNN thuần túy (thang đều)** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$, $\rho \approx 0.62$ | $2d^2$ | $0.12$ (ngẫu nhiên) | – | $T$ bước tuần tự |

<!--en:448fd2e5-->
| **RNN thuần túy (chuẩn LeCun)** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$, $\rho \approx 1.02$ | $2d^2$ | $0.12$–$0.24$ (lên tới $1.00$ ở $T=100$) | $1.346$–$1.349$ ($1.332$–$1.337$ ở $d=302$) | $T$ bước tuần tự |

<!--en:9bf0431c-->
| **LSTM (hệ số điều chỉnh cổng 0)** | $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$, $f_0 = 0.5$ | $8d^2$ | $0.12$ (ngẫu nhiên ở $T \ge 50$) | **$1.292$–$1.296$** | $T$ bước tuần tự |

<!--en:10618da9-->
| **GRU (hệ số điều chỉnh cổng 0)** | $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1-\mathbf{z}_t)\odot \tilde{\mathbf{h}}_t$ | $6d^2$ | $0.12$–$0.13$ (ngẫu nhiên ở $T \ge 50$) | **$1.297$–$1.300$** | $T$ bước tuần tự |

<!--en:47cfde43-->
| **LSTM / GRU (cổng giữ $+5$)** | Cổng ban đầu $\sigma(5) = 0.993$ ($\tau_{1/2} \approx 103$) | $8d^2$ / $6d^2$ | **$1.00$** (mọi hạt giống) | – | $T$ bước tuần tự |
