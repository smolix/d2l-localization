<!--en:07a5ff2e-->
# Mạch chú ý

<!--en:8fb72da2-->
Như đã lưu ý ở :numref:`sec_queries-keys-values`, bản đồ nhiệt chú ý chỉ là một giả thuyết về phép tính mà tầng thực hiện chứ không phải một phép chứng minh. Bản đồ nhiệt cho biết một đầu chú ý nhìn vào đâu, tức mới chỉ là một nửa phép tính của nó; nội dung mà đầu chú ý thực sự ghi ra đầu ra còn phụ thuộc vào các phép chiếu giá trị và đầu ra của nó. Một đầu chú ý tập trung sắc nhọn vào một token có thể sao chép định danh của token đó, trích xuất một đặc trưng không gian con đơn lẻ, hoặc chỉ đóng góp một vector không đáng kể.

<!--en:5483a8f3-->
Để hiểu những gì các đầu chú ý đã huấn luyện thực sự tính toán, ta áp dụng khuôn khổ mạch cơ giới của :citet:`Elhage.Nanda.Olsson.ea.2021` trên mô hình ngôn ngữ chỉ dùng chú ý `TinyCharLM` (:numref:`sec_positional-information`). Mỗi đầu phân tích thành hai toán tử song tuyến tính/tuyến tính có hạng tối đa $d_h$ tác động lên *luồng phần dư* (residual stream): một *mạch QK* (QK circuit) quyết định những vị trí nào được chú ý tới, và một *mạch OV* (OV circuit) quyết định cách các vector được chú ý làm thay đổi logit đầu ra. Sử dụng phép phân rã này, ta chỉ ra vì sao mô hình một tầng có thể biểu diễn các quy tắc bigram và skip-trigram (bao gồm sao chép token đơn lẻ) nhưng không thể thực hiện hoàn thiện mẫu trong ngữ cảnh ($[\mathrm{A}][\mathrm{B}] \ldots
[\mathrm{A}] \to [\mathrm{B}]$), trong khi mô hình hai tầng có thể hợp thành một *đầu token liền trước* (previous-token head) với một *đầu đối sánh và sao chép* (match-and-copy head) để tạo nên một *đầu quy nạp* (induction head) :cite:`Olsson.Elhage.Nanda.ea.2022`. Cuối cùng, ta kiểm định giả thuyết mạch này thông qua việc khảo sát trọng số và cắt bỏ nhân quả từng đầu chú ý.

<!--en:a0d5299d-->
## Mạch chú ý và luồng phần dư

<!--en:97dde2ec-->
### Mạch QK và mạch OV

<!--en:6520a2c0-->
Trong `TinyCharLM` (:numref:`subsec_tinycharlm`), các embedding token $\mathbf{e}_{x_i} \in \mathbb{R}^d$ ($d = 128$) đi qua $N$ khối phần dư, mỗi khối gồm $H = 4$ đầu chú ý nhân quả có bề rộng $d_h =
d/H = 32$ mà không có MLP, tầng chuẩn hóa hay hệ số điều chỉnh, theo sau là phép chiếu giải nhúng gắn kết trọng số $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$.

<!--en:fc500027-->
Khi viết các vector token dưới dạng vector cột $\mathbf{h}_j \in \mathbb{R}^d$, mỗi đầu chiếu $\mathbf{h}_j$ qua $\mathbf{W}_v \in \mathbb{R}^{d_h \times d}$ và lập tổng có trọng số $\sum_{j \le i} \alpha_{ij} \mathbf{W}_v
\mathbf{h}_j$. Chia ma trận đầu ra của khối thành $H$ lát cột $\mathbf{W}_o \in \mathbb{R}^{d \times d_h}$ (mỗi đầu một lát) giúp biểu diễn bước ghép nối và chiếu dưới dạng tổng đóng góp độc lập của từng đầu:

<!--en:a0c5bf54-->
Tương tự, điểm số trước softmax giữa vị trí truy vấn $i$ và vị trí khóa $j$ là $(\mathbf{W}_q \mathbf{h}_i)^\top (\mathbf{W}_k \mathbf{h}_j) /
\sqrt{d_h}$ với $\mathbf{W}_q, \mathbf{W}_k \in \mathbb{R}^{d_h \times d}$. Do đó, mỗi đầu chú ý được đặc trưng trọn vẹn bởi hai ma trận kích thước $d \times d$ có hạng tối đa $d_h$ :cite:`Elhage.Nanda.Olsson.ea.2021`:

<!--en:0ad8fe51-->
* **Mạch QK** $\mathbf{W}_{\mathrm{QK}}$ (hoặc $\mathbf{W}_q^\top
  \mathbf{R}_{j-i} \mathbf{W}_k$ khi dùng RoPE, :numref:`subsec_pos-rope`) chi phối việc đầu chú ý nhìn *vào đâu*.

<!--en:b1ec01dc-->
* **Mạch OV** $\mathbf{W}_{\mathrm{OV}}$ chi phối *vector nội dung nào* mà đầu chú ý ghi vào vị trí đích khi một vị trí nguồn được chú ý tới.

<!--en:884a1a25-->
Việc nghiên cứu trực tiếp hai tích $\mathbf{W}_{\mathrm{QK}}$ và $\mathbf{W}_{\mathrm{OV}}$ thay vì từng thừa số riêng lẻ giúp loại bỏ bậc tự do chuẩn ($\mathbf{W}_o \mathbf{G}^{-1}$ và $\mathbf{G}\mathbf{W}_v$ cho ra chính xác cùng một $\mathbf{W}_{\mathrm{OV}}$ với mọi ma trận khả nghịch $\mathbf{G} \in \mathbb{R}^{d_h \times d_h}$) đồng thời làm lộ rõ nút thắt không gian con hạng $d_h$.

<!--en:7e9f97de-->
### Biểu diễn phần dư qua các tầng

<!--en:9dc74be1-->
Đặt $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$, khối thứ $\ell \in \{1, \ldots,
N\}$ cập nhật biểu diễn tại vị trí $i$ theo kiểu cộng dồn:

<!--en:0f0d95f2-->
và đầu ra gắn kết trọng số sinh ra các logit $\mathbf{z}_i = \mathbf{E}\,
\mathbf{h}_i^{(N)}$. Dãy vector $\mathbf{h}_i^{(0)}, \ldots,
\mathbf{h}_i^{(N)}$ chính là *luồng thặng dư* tại vị trí $i$ (:numref:`fig_residual-stream`): một kênh giao tiếp dùng chung mà mọi đầu chú ý đều đọc từ đó và ghi cộng dồn vào đó.

<!--en:e75097b9-->
![Luồng phần dư. Mỗi vị trí mang theo một vector đi từ embedding của nó tới các logit đầu ra. Mạch QK xác định trọng số chú ý $\alpha_{3j}$, còn mạch OV xác định phần đóng góp của từng vector được chú ý vào luồng đích.](../img/mdl-attention-residual-stream.svg)

<!--en:8f2af948-->
### Bigram, skip-trigram và giới hạn của một tầng

<!--en:47f2be2d-->
Khai triển :eqref:`eq_stream-update` theo độ sâu cho thấy rõ những lớp hàm mà $N$ tầng chú ý có thể biểu diễn:

<!--en:30bdff45-->
* **Không khối nào ($N = 0$):** $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$, chỉ mô hình hóa được các logit bigram của token chịu ràng buộc thông qua ma trận Gram đối xứng, nửa xác định dương $\mathbf{E}\mathbf{E}^\top$ (Bài tập :exref:`ex_what-attention-computes-tied-bigrams`).

<!--en:510045ab-->
* **Một khối ($N = 1$):**

  $$
  \mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^{H} \sum_{j \leq i} \alpha_{ij}^{m}\; \mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^{m}\,\mathbf{e}_{x_j}.
  $$
  :eqlabel:`eq_one-layer-paths`

  Mỗi số hạng của một đầu thực thi một quy tắc *skip-trigram* có dạng $x_j \ldots
  x_i \to x_{\textrm{next}}$ (ví dụ: chú ý từ từ *"in"* ngược về từ *"keep"* đứng trước rồi đẩy cao logit của từ *"mind"*, hoặc *sao chép* bằng cách đẩy cao chính $x_j$).

<!--en:da2791f3-->
* **Hai khối ($N = 2$) và đầu quy nạp:** Giả sử ngữ cảnh chứa $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ và mô hình phải dự đoán $[\mathrm{B}]$ bằng tra cứu trong ngữ cảnh. Mô hình một khối không thể thực hiện điều này bằng đối sánh nội dung: để sao chép $[\mathrm{B}]$ từ vị trí $j$, một đầu phải chú ý tới vị trí $j$, nhưng trong :eqref:`eq_one-layer-paths` khóa tại vị trí $j$ chỉ phụ thuộc vào $\mathbf{e}_{x_j} = \mathbf{e}_{[\mathrm{B}]}$ và hoàn toàn không biết gì về token đứng liền trước nó là $x_{j-1} =
  [\mathrm{A}]$.

  Hai khối giải được bài toán này nhờ *hợp thành K* (K-composition; xem :numref:`fig_induction-circuit`, Bài tập :exref:`ex_what-attention-computes-paths`): ở khối 1, một *đầu token liền trước* chú ý về độ lệch $-1$ và ghi $x_{j-1} =
  [\mathrm{A}]$ vào luồng phần dư $\mathbf{h}_j^{(1)}$ tại vị trí $j$; sang khối 2, một *đầu quy nạp* đối sánh truy vấn $[\mathrm{A}]$ của nó với đặc trưng khóa vừa ghi trong $\mathbf{h}_j^{(1)}$ rồi dùng mạch OV của mình để sao chép $x_j = [\mathrm{B}]$ vào các logit dự đoán.

<!--en:ec65f413-->
![Mạch quy nạp bắc cầu qua hai tầng. Ở tầng 1, một đầu token liền trước ghi token đứng trước mỗi vị trí vào luồng của vị trí đó, nhờ vậy khóa tại vị trí của B có thể thông báo "đứng sau A". Ở tầng 2, mạch QK của đầu quy nạp đối sánh token A hiện tại với lời thông báo đó, còn mạch OV của nó sao chép B vào dự đoán.](../img/mdl-attention-induction-circuit.svg)

<!--en:988058d1-->
## Sao chép và quy nạp

<!--en:dadd9db6-->
### Tác vụ chuỗi lặp lại

<!--en:fd2b32de-->
Để kiểm tra xem hạ gradient có tự khám phá ra mạch hai tầng này hay không, ta huấn luyện trên các chuỗi tổng hợp gồm *các token ngẫu nhiên lặp lại*: mỗi chuỗi rút đều một mẫu ngẫu nhiên có độ dài $L \in [L_{\min}, L_{\max}]$ từ bộ từ vựng kích thước $64$ rồi lát lặp lại mẫu đó cho đủ độ dài $64$. Vì mỗi mẫu đều được rút mới hoàn toàn, bản sao đầu tiên ($t < L$) là không thể đoán trước (entropy chéo ngẫu nhiên bằng $\log 64
\approx 4.16$ nat). Token tại vị trí $t = L$ nơi mẫu bắt đầu lặp lại cũng vậy: chưa có gì trong ngữ cảnh của nó từng lặp lại và mô hình không thể biết trước $L$. Do đó ta tính các đích $t \le L$ thuộc về bản sao đầu tiên. Các bản sao về sau ($t > L$) có thể dự đoán được từ ngữ cảnh thông qua tra cứu trong ngữ cảnh.

<!--en:e7df75f3-->
Hàm `eval_copy` đo entropy chéo trên bản sao đầu tiên ($t \le L$), entropy chéo trên các bản sao về sau ($t > L$) và độ chính xác top-1 trên các bản sao về sau:

<!--en:af51fdbb-->
### Nghiệm độ lệch cố định

<!--en:3fc218c8-->
Trước khi thử nghiệm với chu kỳ thay đổi, giả sử chu kỳ mẫu được cố định ở $L = 32$. Một mô hình *một khối* (`num_blks=1, bias=True`) dễ dàng đạt độ chính xác $100\%$ trên bản sao thứ hai:

<!--en:b3b2bfad-->
Làm thế nào một tầng đơn lẻ có thể sao chép token kế tiếp trong khi phân tích mạch của ta vừa lập luận rằng quy nạp dựa trên nội dung đòi hỏi hai tầng? Khi $L = 32$ không đổi, token đích tại vị trí $i + 1$ luôn bằng đúng token ở độ lệch cố định $j = i - 31$. Một đầu RoPE đơn lẻ có hệ số điều chỉnh hằng số trên truy vấn và khóa có thể chú ý thuần túy theo độ lệch tương đối $-31$ mà không cần đối sánh nội dung chút nào (Bài tập :exref:`ex_what-attention-computes-shortcut-bias`). Khi đánh giá `model_shortcut` trên các mẫu có chu kỳ $L = 24$ (nơi đích nằm ở độ lệch $-23$), đường tắt này lập tức lộ diện: sự chú ý vẫn khóa cứng ở độ lệch $-31$ và độ chính xác sụp đổ về mức đoán mò ($1/64 \approx 0.02$):

<!--en:a3bd48f8-->
### Mạch quy nạp hai khối

<!--en:19b936d7-->
Việc lấy mẫu đều chu kỳ từ tập $L \in \{16, \ldots, 32\}$ loại bỏ mọi đường tắt dựa vào độ lệch cố định. Ta huấn luyện ba mô hình hai khối độc lập cùng một mô hình đối chứng một khối (tất cả đều đặt `bias=False`) trong $5{,}000$ bước:

<!--en:dad9bbc2-->
Cả ba lần chạy hai khối đều đạt độ chính xác trên các bản sao sau vượt mức $90\%$ (mất mát khoảng $0.2$–$0.4$ nat), trong khi mô hình một khối bị chững lại ở mức trên $3$ nat (độ chính xác $\sim 10\%$, chỉ có thể nâng xác suất tập unigram các token đã xuất hiện trong ngữ cảnh). Mất mát trên bản sao đầu tiên kết thúc ở mức *cao hơn* đôi chút so với mức ngẫu nhiên $\log 64$ trong mọi lần chạy. Cả bốn mô hình đều đã học cách thiên vị những token từng xuất hiện trong ngữ cảnh, và ở chu kỳ đầu tiên sự tự tin này bị đặt nhầm chỗ: khi một token tình cờ lặp lại trong chu kỳ đầu, mô hình hai khối sẽ dự đoán token kế tiếp của lần xuất hiện trước đó. Hơn nữa, đường cong huấn luyện bộc lộ một bước chuyển pha đột ngột sau giai đoạn đi ngang ban đầu:

<!--en:74cb450f-->
## Bằng chứng cho mạch quy nạp

<!--en:75d397ff-->
Để kiểm chứng xem `model_two` có thực sự lập trình mạch quy nạp hai bước trong :numref:`fig_induction-circuit` hay không, ta khảo sát (1) các bản đồ chú ý, (2) các ma trận sao chép OV và (3) các thí nghiệm cắt bỏ đầu chú ý.

<!--en:7d300a69-->
### Khuôn mẫu chú ý của các đầu đã học

<!--en:a3111dc1-->
Trên một chuỗi kiểm tra có chu kỳ $L = 24$, mạch của ta dự đoán rằng ít nhất một đầu ở khối 1 sẽ chú ý lùi một vị trí ($j = i - 1$), còn các đầu ở khối 2 sẽ chú ý vào đích quy nạp $j = i + 1 - L = i - 23$ ngay khi $i \ge
24$:

<!--en:a5a6cfd6-->
Để định lượng cả hai vai trò qua các độ dài mẫu thay đổi $L \in \{16, \ldots,
32\}$ và trên cả ba lần chạy, hàm `head_scores` tính trọng số chú ý trung bình của mỗi đầu đặt vào token liền trước ($j = i - 1$) và đặt vào đích quy nạp ($j = i + 1 - L$ với $i \ge L$):

<!--en:8d20f638-->
Trong mọi lần chạy, có từ một đến ba đầu của khối 1 chuyên biệt hóa thành các đầu token liền trước, trong khi các đầu của khối 2 tập trung sự chú ý vào đích quy nạp $j = i + 1

<!--en:f21f8c94-->
- L$.

<!--en:1c548db7-->
### Ma trận sao chép

<!--en:3b1569b2-->
Việc chú ý tới vị trí $j$ chỉ dẫn đến dự đoán $x_j$ nếu mạch OV của khối 2 đẩy cao logit của token $x_j$. Gọi

<!--en:ed1a3e57-->
là mức tăng logit gán cho token $b$ khi mạch OV lấy tổng của một khối đọc vector luồng phần dư trung bình $\bar{\mathbf{h}}_a$ tại các vị trí chứa token $a$ (hoặc đọc embedding thô $\mathbf{e}_a$). Một mạch OV thực hiện sao chép sẽ đạt cực đại của hàng nằm ngay trên đường chéo ($b = a$) ở gần như toàn bộ $64$ hàng (so với tỷ lệ ngẫu nhiên $1/64 \approx 0.02$):

<!--en:5c509a52-->
Đánh giá `diagonal_share(copy_matrix(...))` trên cả ba lần chạy huấn luyện hai khối (cả trên luồng phần dư trung bình sau khối 1 là $\bar{\mathbf{h}}_a$ lẫn trên embedding token thô $\mathbf{e}_a$) cũng như trên mô hình đối chứng một khối cho thấy mạch OV tạo thành một ma trận sao chép gần như chéo:

<!--en:81054cb5-->
Hãy lưu ý hai điểm tinh tế giàu tính gợi mở: (1) mô hình đối chứng một khối *cũng* học được một ma trận sao chép OV chéo, cho thấy riêng phép sao chép OV mà thiếu hợp thành K ở mạch QK thì không thể truy xuất token kế tiếp trong ngữ cảnh (xem Bài tập :exref:`ex_what-attention-computes-k-composition`); và (2) khối 2 sao chép từ luồng khối 1 $\bar{\mathbf{h}}_a$ ổn định hơn hẳn so với chỉ từ embedding thô $\mathbf{e}_a$, nơi tỷ phần đường chéo dao động mạnh giữa các lần chạy.

<!--en:ae39b506-->
### Cắt bỏ đầu chú ý

<!--en:44e946a9-->
Để kiểm tra tính tất yếu nhân quả, hàm `ablate` xóa lát chiếu đầu ra $\mathbf{W}_o^m$ của các đầu được chọn trong một khối về số không. Ta so sánh việc gỡ bỏ các đầu token liền trước của khối 1 (điểm $> 0.2$), gỡ bỏ các đầu còn lại của khối 1, và gỡ bỏ tích lũy dần các đầu quy nạp của khối 2 từ mạnh nhất đến yếu nhất:

<!--en:2f113c13-->
Áp dụng `ablate` trên cả ba mô hình hai khối đã huấn luyện giúp định lượng mức độ suy giảm của entropy chéo trên bản sao sau và độ chính xác sao chép khi gỡ bỏ các đầu token liền trước của khối 1 so với các đầu quy nạp hàng đầu của khối 2:

<!--en:b721adcb-->
Cắt bỏ các đầu token liền trước ở khối 1 làm độ chính xác trên bản sao sau sụp xuống dưới $0.2$ (ngang mức mô hình một khối), xác nhận tính tất yếu của chúng. Thú vị thay, việc cắt bỏ các đầu *còn lại* của khối 1 cũng làm hỏng khả năng truy xuất: vì `copy_matrix` dựa trên luồng đã biến đổi qua khối 1 (đồng thời phép cắt bỏ về số không làm lệch chuẩn của luồng trong một mạng không có tầng chuẩn hóa; xem Bài tập :exref:`ex_what-attention-computes-circuit-ablation` về cắt bỏ thay bằng trung bình), khối 2 cũng phụ thuộc vào cả những đầu đó. Ở khối 2, cả bốn đầu chia sẻ dư thừa khối lượng công việc quy nạp, nên phải cắt bỏ đồng thời nhiều đầu thì độ chính xác mới rơi về mức ngẫu nhiên.

<!--en:6a9930c4-->
## Học trong ngữ cảnh

<!--en:c68500e1-->
### Khái quát hóa sang các mẫu chưa từng gặp

<!--en:8684f784-->
Vì tồn tại tới $64^{16} \approx 8 \times 10^{28}$ mẫu khả dĩ, mọi chuỗi kiểm tra đều hoàn toàn mới và mọi cặp token đều có xác suất xuất hiện ngang nhau trên toàn phân phối huấn luyện. Mạch quy nạp gắn kết tức thời mỗi token với token kế tiếp của nó chỉ từ một lần tiếp xúc duy nhất trong cửa sổ ngữ cảnh; đây là một ví dụ tối giản của *học trong ngữ cảnh* (in-context learning):

<!--en:52f1826f-->
Độ chính xác nhảy vọt từ mức $1/64$ ở bản sao đầu tiên (và ngay tại ranh giới khởi đầu lại $t = 24$, nơi phép đối sánh nội dung chưa gặp token lặp lại nào) lên khoảng $0.8$ tại vị trí $25$ và vượt $0.9$ chỉ sau vài vị trí tiếp theo.

<!--en:efbdf9fd-->
Điều gì gây ra phần sai số còn lại sau điểm khởi đầu lặp lại? Khi một token xuất hiện $K > 1$ lần bên trong mẫu dài $L$ token kéo theo các token kế tiếp khác nhau, việc chỉ đối sánh dựa trên token hiện tại sẽ bị nhập nhằng: chọn đều trong số $K$ lần xuất hiện chỉ đúng với xác suất $1/K$. Với $L = 24$ và $p = 1/64$, một token lặp lại trong mẫu với xác suất $1 - (63/64)^{23} \approx 0.30$, và phép đối sánh đơn token chọn đều dự đoán độ chính xác tổng thể bằng

<!--en:ba2e09f9-->
và đạt $\approx 0.47$ nếu chỉ tính riêng trên các token bị lặp. Khi tách các vị trí kiểm tra theo $K = 1$ (duy nhất) so với $K > 1$ (lặp lại), cả ba lần chạy đều đạt từ $0.97$ trở lên trên các token duy nhất và khoảng $0.7$–$0.9$ trên các token lặp lại, vượt xa mức cơ sở đơn token $0.47$. Một lời giải thích hợp lý (dù ta không kiểm định tại đây) là mô hình còn đối sánh thêm ngữ cảnh $n$-gram dài hơn và ưu tiên một số độ lệch RoPE nhất định (Bài tập :exref:`ex_what-attention-computes-paths`):

<!--en:b32a8533-->
### Đầu quy nạp trong các mô hình lớn hơn

<!--en:0c8550c3-->
:citet:`Olsson.Elhage.Nanda.ea.2022` chứng minh rằng các đầu quy nạp hình thành trong một bước chuyển pha đột ngột ở các mô hình ngôn ngữ qua nhiều quy mô, trùng khớp với thời điểm xuất hiện năng lực học trong ngữ cảnh tổng quát (Bài tập :exref:`ex_what-attention-computes-text`). Vượt ra ngoài phép sao chép và hoàn thiện mẫu mờ, các tầng chú ý còn có thể thực thi các bước hạ gradient ngay trong ngữ cảnh trên các tác vụ hồi quy (Bài tập :exref:`ex_what-attention-computes-in-context-regression`, :cite:`Oswald.Niklasson.Randazzo.ea.2023`), mặc dù câu hỏi liệu các mô hình ngôn ngữ tiền huấn luyện có học trong ngữ cảnh theo cách đó hay không vẫn còn đang gây tranh luận :cite:`Shen.Mishra.Khashabi.2024`.

<!--en:9f19e80d-->
Phân tích của ta dựa trên một mô hình không có tầng chuẩn hóa và không có MLP, trong khi một khối Transformer thực thụ (:numref:`chap_transformers`) có cả hai thành phần đó. Mỗi thành phần làm thay đổi kỹ thuật phân tích nhưng không làm đổi ý tưởng cốt lõi. Chuẩn hóa theo tầng co giãn lại luồng theo chuẩn của chính nó, nên ánh xạ từ luồng sang logit chỉ tuyến tính một khi hệ số tỷ lệ ấy được giữ cố định; các phân tích mạch đóng băng hệ số đó tại giá trị quan sát được rồi xử lý phần còn lại như cũ. Các khối MLP bổ sung thêm những đường truyền không đi qua bất kỳ khuôn mẫu chú ý nào, và đầu ra của một đầu chú ý có thể được MLP viết lại trước khi một đầu ở tầng sau đọc nó. Cuối cùng, các đầu quy nạp trong những mô hình ngôn ngữ đã huấn luyện thực hiện đối sánh mờ: chúng hoàn thiện $[\mathrm{A}^*][\mathrm{B}^*] \ldots [\mathrm{A}] \to [\mathrm{B}]$ cho cả những token chỉ tương đồng chứ không nhất thiết trùng khít với các token đã gặp trước đó.

<!--en:2c4350f5-->
## Trọng số chú ý trong vai trò lời giải thích

<!--en:7f9ed73a-->
Cuộc khảo sát của ta minh họa rõ vì sao chỉ riêng bản đồ nhiệt chú ý là không đủ để làm lời giải thích cơ giới:

<!--en:1c4952b0-->
* **Những đầu quan trọng có thể mang bản đồ rất mờ nhạt:** Các đầu không phải đầu token liền trước ở khối 1 trông như bất hoạt trên bản đồ nhiệt, nhưng cắt bỏ chúng lại làm hỏng khả năng truy xuất của khối 2.

<!--en:74426518-->
* **Những bản đồ sắc nhọn có thể chỉ tạo tác động không đáng kể:** Trong các mô hình ngôn ngữ tiền huấn luyện, những đầu đang ở trạng thái nghỉ thường dồn phần lớn trọng số vào token đầu tiên (một *điểm hút chú ý*), nơi vector OV của nó có chuẩn gần như bằng không :cite:`Xiao.Tian.Chen.ea.2024,Gu.Pang.Du.ea.2025`.

<!--en:c4d031e1-->
:numref:`tab_induction-evidence` tóm tắt hệ thống phân cấp bằng chứng được dùng để xác thực mạch quy nạp.

<!--en:53e70893-->
:Bằng chứng cho cách diễn giải đầu quy nạp phân theo cấp độ.

<!--en:513c843a-->
| phép kiểm tra trong mục này | cấp độ bằng chứng | kết luận được củng cố | hạn chế còn lại |

<!--en:7bd7c8ae-->
| mất mát ở bản sao sau | hành vi | hai khối giải được tác vụ lặp token, một khối không giải được | không xác định được thành phần bên trong |

<!--en:dc1997fb-->
| đổi chu kỳ | can thiệp đầu vào | mô hình chu kỳ cố định dùng vị trí chứ không dùng nội dung | làm thay đổi cả tác vụ lẫn đầu vào |

<!--en:43077ecc-->
| điểm số của đầu chú ý | giá trị kích hoạt | các đầu chú ý đúng theo những độ lệch đã dự đoán | bỏ qua phép biến đổi trên giá trị |

<!--en:3bf5165d-->
| ma trận sao chép | trọng số và kích hoạt trung bình | các mạch OV của khối 2 sao chép token | cũng xuất hiện ở mô hình không truy xuất được |

<!--en:1bce30ca-->
| cắt bỏ đầu chú ý | can thiệp thành phần | dự đoán ở bản sao sau cần toàn bộ khối 1 (chứ không chỉ các đầu token liền trước) cùng các đầu quy nạp của khối 2 | xóa về số không đẩy luồng lệch khỏi phân phối huấn luyện |

<!--en:30ac03ff-->
## Tóm tắt

<!--en:063b2e90-->
Mỗi đầu chú ý tác động lên luồng phần dư thông qua hai ma trận có hạng tối đa $d_h$: một **mạch QK** $\mathbf{W}_q^\top \mathbf{W}_k$ chi phối vị trí mà nó chú ý tới và một **mạch OV** $\mathbf{W}_o \mathbf{W}_v$ chi phối vector nội dung mà nó ghi vào vị trí đích. Một tầng chú ý đơn lẻ có thể biểu diễn các quy tắc bigram và skip-trigram (bao gồm sao chép token đơn lẻ), trong khi việc hoàn thiện các mẫu mới trong ngữ cảnh $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$ đòi hỏi ít nhất hai tầng để một **đầu token liền trước** và một **đầu quy nạp** đối sánh–sao chép có thể hợp thành với nhau qua luồng phần dư. Khi được huấn luyện trên các mẫu ngẫu nhiên lặp lại có chu kỳ thay đổi, mô hình hai khối trải qua một bước chuyển pha sắc nét để vượt độ chính xác $90\%$ trong ngữ cảnh, trái với trường hợp chu kỳ cố định vốn cho phép mô hình một khối khai thác một đường tắt vị trí mong manh. Do đó, để xác lập những gì một đầu chú ý thực sự tính toán trong thực tế, ta phải kết hợp phép thăm dò khuôn mẫu chú ý, khảo sát trọng số OV và cắt bỏ nhân quả đầu chú ý.

<!--en:2294243a-->
## Bài tập

<!--en:b68fb3bc-->
1. **Bigram gắn kết trọng số.** Khi không có khối chú ý nào, logit của token $b$ đứng ngay sau token $a$ bằng $\mathbf{e}_b^\top \mathbf{e}_a$, nên riêng hình học của các vector embedding đã cố định token kế tiếp mà mô hình ưu tiên. Ta gọi $b$ là *token kế tiếp đứng đầu* của $a$ khi $\mathbf{e}_b^\top \mathbf{e}_a$ là logit lớn nhất trên hàng đó, và giả sử không có trường hợp đồng hạng.
    1. Hãy chứng minh rằng nếu mọi embedding có cùng chuẩn, token kế tiếp đứng đầu của mọi token chính là bản thân token đó.
    1. Hãy bỏ giả thiết chuẩn bằng nhau. Hãy chứng minh rằng một token $b \neq a$ chỉ có thể là token kế tiếp đứng đầu của $a$ nếu $\|\mathbf{e}_b\| >
       \|\mathbf{e}_a\|$, từ đó kết luận rằng các token kế tiếp đứng đầu không thể tạo thành một chu trình $a_1 \to a_2 \to \cdots \to a_k \to a_1$ với $k \geq 2$.
    1. Giả sử trong một kho ngữ liệu, ký tự kế tiếp phổ biến nhất sau `t` là `h`, sau `h` là `e`, sau `e` là dấu cách, và sau dấu cách là `t`. Hãy chứng minh rằng không một mô hình không khối nào có thể tái hiện đồng thời cả bốn chuyển tiếp ấy làm các dự đoán kế tiếp đứng đầu dù được huấn luyện lâu đến đâu.
    1. Trong mô hình một khối, mọi đầu chú ý tại vị trí đầu tiên chỉ chú ý vào chính vị trí đó. Hãy viết các logit tại đây dưới dạng $\mathbf{E}\mathbf{M}
       \mathbf{e}_{x_0}$ với ma trận $\mathbf{M}$ được tạo từ các mạch OV, rồi giải thích vì sao cả hai ràng buộc ở các ý trước đều không còn áp đặt lên $\mathbf{E}\mathbf{M}\mathbf{E}^\top$.
   :exlabel:`ex_what-attention-computes-tied-bigrams`

<!--en:40336399-->
1. **Các đường truyền qua hai khối.** Hãy cố định các khuôn mẫu chú ý của một mô hình gồm $N$ khối, mỗi khối có $H$ đầu trên một chuỗi dài $T$ token, và ký hiệu $\mathbf{A}^{\ell m}$ là ma trận kích thước $T \times T$ có các phần tử $\alpha_{ij}^{\ell m}$.
    1. Hãy khai triển các logit trong :eqref:`eq_stream-update` ứng với $N = 2$ thành tổng của các số hạng theo đường truyền. Hãy chứng minh rằng đường truyền đi qua đầu $m$ của khối 1 và đầu $m'$ của khối 2 hoạt động giống như một đầu đơn lẻ có khuôn mẫu $\mathbf{A}^{2m'}\mathbf{A}^{1m}$ cùng mạch OV $\mathbf{W}_{\mathrm{OV}}^{2m'}\mathbf{W}_{\mathrm{OV}}^{1m}$, đồng thời tìm cận trên cho hạng của mạch đó.
    1. Hãy đếm tổng số số hạng đường truyền đối với $N$ khối và tính con số này cho `model_two`.
    1. Trong một mô hình đã huấn luyện, các khuôn mẫu của khối 2 không cố định: chúng phụ thuộc vào $\mathbf{h}^{(1)}$ thông qua mạch QK của khối 2. Hãy thay $\mathbf{h}_i^{(1)}$ và $\mathbf{h}_j^{(1)}$ vào điểm số trong :eqref:`eq_qkov` rồi phân loại các số hạng tùy theo việc phía truy vấn, phía khóa hay cả hai phía chứa đầu ra của một đầu thuộc khối 1. Những số hạng này được gọi là *hợp thành Q* và *hợp thành K*, còn đường truyền ở ý đầu tiên được gọi là *hợp thành V* :cite:`Elhage.Nanda.Olsson.ea.2021`. Mạch quy nạp trong :numref:`fig_induction-circuit` dựa vào loại số hạng nào?
    1. Hãy chứng minh rằng hai khối có thể đối sánh dựa trên tiền tố hai token $(x_{i-1}, x_i)$ khi khối 1 chứa các đầu chú ý về độ lệch $-1$ và $-2$, đồng thời gọi tên số hạng hợp thành đảm nhận từng nửa của phép đối sánh đó.
   :exlabel:`ex_what-attention-computes-paths`

<!--en:4af21001-->
1. [code] **Đường tắt khi không có hệ số điều chỉnh.** Mô hình độ lệch cố định trong :numref:`subsec_fixed-offset-shortcut` sử dụng hệ số điều chỉnh trong các phép chiếu.
    1. Giả sử truy vấn và khóa trước khi quay của một đầu là những vector hằng số $\mathbf{q}$ và $\mathbf{k}$ giống nhau tại mọi vị trí. Sử dụng tính chất $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$, hãy chứng minh rằng điểm số chỉ phụ thuộc vào độ lệch $j - i$, và giải thích cách chọn $\mathbf{q}$ cùng $\mathbf{k}$ để điểm số đạt giá trị lớn nhất tại độ lệch $-31$.
    1. Khi không có hệ số điều chỉnh, mọi truy vấn và khóa đều là hàm tuyến tính của luồng phần dư. Các embedding token phải chứa thành phần gì để một đầu chú ý tạo ra được các truy vấn và khóa gần như hằng số?
    1. Hãy huấn luyện mô hình một khối trong bài với `bias=False` ba lần rồi báo cáo độ chính xác trên bản sao thứ hai cùng trọng số chú ý của từng đầu tại độ lệch 31. Đường tắt này hình thành ổn định đến mức nào khi không có hệ số điều chỉnh, và liệu nó có vượt qua được phép thử đổi sang chu kỳ 24 hay không?
   :exlabel:`ex_what-attention-computes-shortcut-bias`

<!--en:3fe27ab2-->
1. **Những bộ trọng số không làm thay đổi gì.** Theo :eqref:`eq_stream-update`, đầu ra của một đầu chú ý tại truy vấn $i$ là $\mathbf{W}_{\mathrm{OV}} \sum_j \alpha_{ij}\, \mathbf{h}_j$, và hàm softmax làm cho mọi trọng số $\alpha_{ij}$ trên khóa không bị che đều mang giá trị dương. :citet:`Jain.Wallace.2019` nhận thấy rằng trong các bộ phân loại văn bản đã huấn luyện, những phân phối chú ý rất khác nhau thường vẫn giữ nguyên dự đoán, từ đó kết luận rằng trọng số chú ý không giải thích được dự đoán.
    1. Hãy chứng minh rằng tập các phân phối chú ý trên $n$ khóa cho ra cùng đầu ra đầu chú ý như $\boldsymbol{\alpha}_i$ chứa (xung quanh $\boldsymbol{\alpha}_i$) một mảnh không gian con affine có số chiều ít nhất bằng $n - 1 - d_h$. Hãy tính giá trị cận này cho truy vấn cuối cùng của một đầu vào dài 63 token đưa vào `model_two`.
    1. Các phân phối thay thế ở ý đầu được xây dựng riêng lẻ cho từng đầu vào một, giống như cách làm của :citet:`Jain.Wallace.2019`. :citet:`Wiegreffe.Pinter.2019` phản biện rằng một phân phối thay thế chỉ thực sự bác bỏ lời giải thích nếu tồn tại một mô hình đã huấn luyện duy nhất sinh ra được các phân phối thay thế như vậy trên mọi đầu vào mà vẫn đưa ra dự đoán gần như y hệt. Hãy giải thích vì sao phép đếm số chiều ở ý đầu không nói lên điều gì về sự tồn tại của một mô hình như thế, và hãy mô tả một thí nghiệm giúp phân định câu hỏi đó cho `model_two`.

<!--en:e95788ec-->
1. [code] **Cắt bỏ về số không và cắt bỏ bằng trung bình.** Các phép cắt bỏ trong :numref:`subsec_head-ablation` gán đầu ra của một đầu chú ý về số không.
    1. Hãy giải thích vì sao việc xóa các cột thuộc về một đầu trong `proj` về số không lại gỡ bỏ chính xác đóng góp của đầu đó vào luồng phần dư. Khi gỡ bỏ một đầu ở khối 1, những khuôn mẫu chú ý nào giữ nguyên không đổi và những khuôn mẫu nào có thể thay đổi?
    1. Trong lúc huấn luyện, đầu ra của một đầu không bao giờ bằng số không hoàn toàn, nên xóa về số không sẽ đẩy luồng sang những trạng thái mà mô hình chưa từng gặp. Thay vào đó, *cắt bỏ bằng trung bình* thay đầu ra $\mathbf{o}_m$ của đầu thứ $m$ bằng trung bình $\bar{\mathbf{o}}_m$ của nó lấy trên các vị trí và các chuỗi. Hãy lập trình phép cắt bỏ này: khởi tạo một `TinyCharLM` với `bias=True`, sao chép trọng số của `model_two` sang với các hệ số điều chỉnh `qkv` bằng số không, xóa các cột ứng với đầu $m$ của `proj` về số không, và gán hệ số điều chỉnh của `proj` bằng tích giữa các cột đó (trước khi xóa) với $\bar{\mathbf{o}}_m$. Hãy lặp lại các thí nghiệm cắt bỏ trong bài. Việc gỡ bỏ các đầu không phải đầu token liền trước ở khối 1 có còn làm hỏng khả năng truy xuất hay không, và kết quả đó ủng hộ cách lý giải nào trong hai cách nêu ở :numref:`subsec_head-ablation`?
    1. Hãy gỡ bỏ riêng lẻ đầu quy nạp mạnh thứ nhì ở khối 2. Hãy so sánh tổng mức tăng mất mát trên bản sao sau của hai lần cắt từng đầu riêng lẻ với mức tăng khi gỡ bỏ đồng thời cả hai đầu. Phép so sánh đó cho biết điều gì về cách các đầu chia sẻ công việc?
    1. Phép cắt bỏ bằng trung bình loại bỏ được những hạn chế nào trong :numref:`tab_induction-evidence`, và những hạn chế nào vẫn còn giữ nguyên?
   :exlabel:`ex_what-attention-computes-circuit-ablation`

<!--en:88d071d9-->
1. [code] **Hợp thành K trực tiếp trên trọng số.** ● Phép đối sánh của đầu quy nạp hoạt động được là nhờ mạch QK của khối 2 đọc thông tin do mạch OV của khối 1 ghi vào luồng phần dư.
    1. Với mọi cặp gồm đầu $m$ của khối 1 và đầu $m'$ của khối 2 trong `model_two`, hãy tính ma trận kích thước $64 \times 64$
       $$\mathbf{E}\, \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{W}_{\mathrm{OV}}^{1m}\, \mathbf{E}^\top,$$
       trong đó phần tử $(a, b)$ chấm điểm một token truy vấn $a$ đối chiếu với một khóa có token liền trước là $b$. Hãy đo tỷ lệ các hàng có phần tử lớn nhất nằm trên đường chéo chính, tương tự phép kiểm tra sao chép trong :eqref:`eq_copy-matrix`.
    1. Hãy so sánh kết quả trên với đường truyền trực tiếp $\mathbf{E}\,
       \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{E}^\top$ của cùng các đầu khối 2 đó. Những cặp đầu nào đảm nhận phép đối sánh, và chúng có khớp với điểm số dựa trên trọng số chú ý từ `head_scores` hay không?
    1. Phép tính trên đã bỏ qua phép quay mà RoPE áp dụng bên trong mạch QK. Hãy đưa thêm phép quay tương đối $\mathbf{R}_{j-i}$ ứng với một độ lệch cố định vào công thức, và kiểm tra xem việc tính tại độ lệch $-23$ có làm thay đổi thứ hạng của các cặp đầu hay không.
   :exlabel:`ex_what-attention-computes-k-composition`

<!--en:d7c763f0-->
1. [code] **Một đầu chú ý thực hiện bước hạ gradient.** ● Các đầu quy nạp học từ ngữ cảnh bằng cách sao chép. Ngoài ra, mô hình còn có thể suy ra quy tắc từ các mẫu có nhãn ngay trong ngữ cảnh của nó. Giả sử một chuỗi lưu các cặp $(\mathbf{x}_i,
   y_i)$ với $i = 1, \ldots, n$, trong đó $\mathbf{x}_i \in
   \mathbb{R}^p$ tuân theo phân phối chuẩn tắc và $y_i = \mathbf{w}^\top \mathbf{x}_i$ với vector $\mathbf{w}$ được rút mới cho từng chuỗi, theo sau là một truy vấn $\mathbf{x}_q$ cần dự đoán nhãn.
    1. Hãy chứng minh rằng một bước hạ gradient trên hàm mục tiêu $\frac{1}{2}\sum_i (y_i -
       \mathbf{w}^\top \mathbf{x}_i)^2$, xuất phát từ $\mathbf{w} =
       \mathbf{0}$ với tốc độ học $\eta$, đưa ra dự đoán $\hat{y}_q = \eta
       \sum_i y_i\, \mathbf{x}_i^\top \mathbf{x}_q$. Hãy đọc biểu thức này như một phép chú ý không có softmax: đại lượng nào đóng vai trò truy vấn, khóa và giá trị? Hãy so sánh nó với chú ý tuyến tính ở :numref:`sec_windowed-linear-attention` khi dùng ánh xạ đặc trưng $\phi(\mathbf{x}) = \mathbf{x}$.
    1. Hãy biểu diễn mỗi mẫu bằng token $\mathbf{z}_i = [\mathbf{x}_i; y_i] \in
       \mathbb{R}^{p+1}$ và biểu diễn truy vấn bằng token $\mathbf{z}_q =
       [\mathbf{x}_q; 0]$. Hãy chọn các ánh xạ truy vấn, khóa và giá trị của một đầu không có softmax sao cho đầu ra của nó tại token truy vấn bằng $\hat{y}_q$. Vì sao việc token truy vấn cũng tự chú ý vào chính nó không gây ảnh hưởng gì? Hãy lập trình đầu chú ý này và kiểm tra đối chiếu với bước hạ gradient. Trọng số của đầu chú ý đó có phụ thuộc vào $\mathbf{w}$ hay không?
    1. Với $\eta = 1/n$, hãy chứng minh rằng bước cập nhật trên cho $\mathbf{w}_1 =
       \big(\frac{1}{n}\sum_i \mathbf{x}_i \mathbf{x}_i^\top\big)
       \mathbf{w}$ và $\mathbb{E}\,\|\mathbf{w}_1 - \mathbf{w}\|^2 =
       \frac{p+1}{n}\|\mathbf{w}\|^2$. Gợi ý: với vector chuẩn tắc $\mathbf{x}$, ta có $\mathbb{E}[(\mathbf{x}^\top \mathbf{w})^2
       \|\mathbf{x}\|^2] = (p+2)\|\mathbf{w}\|^2$. Từ đó hãy kết luận rằng sai số bình phương kỳ vọng của $\hat{y}_q$ chia cho phương sai của $y_q$ bằng $(p+1)/n$.
    1. Với $p = 8$, hãy đo sai số tương đối trên 500 chuỗi tại $n =
       10$, 100 và 1000 rồi so sánh với giá trị lý thuyết $9/n$. Tại $n =
       10$, hiệu năng của đầu chú ý này so với dự đoán hằng số bằng không ra sao?
   :exlabel:`ex_what-attention-computes-in-context-regression`

<!--en:dabe3f69-->
1. [extended] **Đầu quy nạp trên văn bản tự nhiên.** ●● :citet:`Olsson.Elhage.Nanda.ea.2022` gắn sự hình thành các đầu quy nạp trong mô hình ngôn ngữ với một bước nhảy vọt về năng lực học trong ngữ cảnh, được đo bằng độ giảm mất mát từ những vị trí đầu ngữ cảnh xuống những vị trí cuối ngữ cảnh. Hãy kiểm nghiệm mối liên hệ này trên mô hình mức byte ở :numref:`subsec_pos-experiment`.
    1. Hãy huấn luyện `d2l.TinyCharLM` với `pos='rope'` trên dữ liệu byte WikiText-103 của :numref:`subsec_pos-experiment` qua 30 vòng, mỗi vòng gồm 100 bước `d2l.train_steps`. Sau mỗi vòng, hãy ghi lại hai đại lượng. Đại lượng thứ nhất là điểm số đích quy nạp lớn nhất của một đầu thuộc khối 2 trên các chuỗi ngẫu nhiên lặp lại lấy từ bộ từ vựng văn bản với độ dài mẫu từ 16 đến 32, tính bằng `head_scores`. Đại lượng thứ hai là độ lợi học trong ngữ cảnh, tức mất mát kiểm định tại các vị trí đích từ 0 đến 15 trừ đi mất mát kiểm định tại các vị trí từ 96 đến 127.
    1. Hãy vẽ đồ thị cả hai đại lượng theo bước huấn luyện. Điểm số quy nạp và độ lợi học trong ngữ cảnh có tăng vọt trong cùng một khoảng thời gian hay không?
    1. Sau khi huấn luyện xong, hãy dùng `ablate` gỡ bỏ các đầu thuộc khối 2 có điểm số quy nạp cao nhất, rồi đo lại độ lợi học trong ngữ cảnh và mất mát kiểm định. Những đầu này đóng góp bao nhiêu phần trong tổng độ lợi đó?
    1. Các chuỗi ngẫu nhiên lặp lại không chứa cấu trúc nào khác ngoài sự lặp lại, trong khi văn bản tự nhiên lặp lại các từ và cụm từ ở những khoảng cách không đều đặn. Những kết quả nào của bạn sẽ thay đổi nếu văn bản không chứa bất kỳ từ lặp lại nào, và vì sao?
   :exlabel:`ex_what-attention-computes-text`

<!--en:03980222-->
[Thảo luận](https://d2l.discourse.group/t/36773)

<!--en:9e19b826-->
Mạch chú ý: luồng phần dư, phân rã QK/OV và đầu quy nạp<br>**luồng phần dư · mạch QK và OV · skip-trigram · đầu quy nạp hai tầng · cắt bỏ nhân quả đầu chú ý · học trong ngữ cảnh**

<!--en:1bfbdb4d-->
::: {.slide title="Vì sao riêng bản đồ nhiệt chú ý không thể giải thích một đầu chú ý"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:fb9908ea-->
- **Đường tắt vị trí có thể bắt chước truy xuất:** Mô hình 1 khối huấn luyện trên các chuỗi 64 token lặp lại một mẫu ngẫu nhiên 32 token đạt **độ chính xác $100\%$** ở bản sao thứ hai bằng cách nhìn lùi $31$ vị trí.

<!--en:10bc21cc-->
- **Kiểm tra ở chu kỳ 24 phơi bày ảo giác:** Khi đánh giá trên các mẫu 24 token, độ chính xác sụp xuống **$1.6\%$ (ngẫu nhiên)** vì các đầu của nó vẫn nhìn mù quáng vào độ lệch $-31$.

<!--en:52559156-->
::: {.slide title="Phân rã đầu ra đa đầu thành tổng đóng góp của từng đầu"}

<!--en:04d93862-->
[Phân rã cộng tính theo đầu]{.kicker}

<!--en:fb205b2d-->
- Chia $\mathbf{W}_o \in \mathbb{R}^{d \times H d_h}$ thành $H$ lát cột $\mathbf{W}_o^m \in \mathbb{R}^{d \times d_h}$ giúp viết lại chú ý đa đầu thành tổng của $H$ lượng cập nhật độc lập:
  $$\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m = \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\big(\mathbf{W}_o^m \mathbf{W}_v^m\big)\,\mathbf{h}_j$$

<!--en:fe47a2e6-->
- **Chỉ tích $\mathbf{W}_o^m \mathbf{W}_v^m$ mới quan trọng:** Phép chiếu giá trị $\mathbf{W}_v^m$ và lát đầu ra $\mathbf{W}_o^m$ chỉ tác động duy nhất thông qua tích hạng $d_h$ của chúng.

<!--en:2cc4a47a-->
::: {.slide title="Mỗi đầu chú ý là hai ma trận hạng d_h: QK và OV"}

<!--en:8475a0cd-->
[Mạch QK và mạch OV]{.kicker}

<!--en:4a6019dd-->
- Mỗi đầu chú ý có bề rộng $d_h$ được xác định hoàn toàn bởi hai ma trận kích thước $d \times d$ có hạng $\le d_h$ (Elhage và cộng sự, 2021):
  $$\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k, \qquad \mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$$

<!--en:5eeec445-->
- **Mạch QK ($\mathbf{W}_{\mathrm{QK}}$):** Dạng song tuyến tính chi phối việc đầu chú ý nhìn *vào đâu* ($\alpha_{ij}$).

<!--en:8c094dee-->
- **Mạch OV ($\mathbf{W}_{\mathrm{OV}}$):** Toán tử tuyến tính chi phối *vector nào* $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ được cộng vào đích $i$.

<!--en:f02695e8-->
::: {.slide title="Luồng phần dư như một kênh giao tiếp dùng chung"}

<!--en:50f47a36-->
[Luồng phần dư]{.kicker}

<!--en:40e02f78-->
- Khởi đầu từ embedding token $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$, mỗi khối $\ell = 1, \ldots, N$ cộng trực tiếp đầu ra các đầu chú ý của nó vào vector tích lũy tại vị trí $i$:
  $$\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^{\ell m}\,\mathbf{W}_{\mathrm{OV}}^{\ell m}\,\mathbf{h}_j^{(\ell-1)}$$

<!--en:27aba8c1-->
- **Kênh đọc/ghi dùng chung:** Mọi đầu chú ý đều đọc các không gian con của $\mathbf{h}^{(\ell-1)}$ qua mạch QK và OV rồi cộng kết quả trở lại vào $\mathbf{h}^{(\ell)}$, kết thúc tại các logit đầu ra buộc chung $\mathbf{z}_i = \mathbf{E}\,\mathbf{h}_i^{(N)}$.

<!--en:19d34c3d-->
![Mỗi đầu chú ý đọc luồng phần dư trước đó qua mạch QK và ghi cộng dồn qua mạch OV.](../img/mdl-attention-residual-stream.svg){.nostretch width=100%}

<!--en:d2c382f2-->
::: {.slide title="Những gì 0 và 1 tầng chú ý có thể biểu diễn"}

<!--en:f7765c9c-->
[Khả năng biểu diễn theo độ sâu]{.kicker}

<!--en:9453bd78-->
- Khai triển luồng phần dư với $N = 1$ làm lộ rõ số hạng bigram 0 tầng và các số hạng skip-trigram 1 tầng:
  $$\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$$

<!--en:16e7e78b-->
- **Không khối nào ($N = 0$):** Bảng đối xứng $\mathbf{E}\mathbf{E}^\top$ (không thể biểu diễn các chu trình bất đối xứng).

<!--en:059fe3a8-->
- **Một khối ($N = 1$):** Biểu diễn được skip-trigram $x_j \ldots x_i \to x_{\textrm{next}}$, nhưng **không thể** hoàn thiện mẫu mới $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$ bởi khóa của $[\mathrm{B}]$ không hề biết gì về token đứng trước nó là $[\mathrm{A}]$.

<!--en:cf3141ad-->
::: {.slide title="Hai tầng tạo thành đầu quy nạp thông qua hợp thành K"}

<!--en:b7379725-->
[Mạch quy nạp hai tầng]{.kicker}

<!--en:d1b9888c-->
- Hoàn thiện mẫu $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ đòi hỏi **hai tầng hợp thành qua đường truyền khóa (hợp thành K)**:

<!--en:cae5455d-->
- **Tầng 1 (đầu token liền trước):** Dùng thiên kiến độ lệch RoPE để chú ý lùi $1$ bước ($j - 1$) và ghi $\mathbf{W}_{\mathrm{OV}}^{1}\,\mathbf{e}_{[\mathrm{A}]}$ vào luồng phần dư $\mathbf{h}_j^{(1)}$ ngay tại vị trí $j$ của $[\mathrm{B}]$.

<!--en:e2490500-->
- **Tầng 2 (đầu quy nạp):** Mạch QK đối sánh truy vấn hiện tại $\mathbf{e}_{[\mathrm{A}]}$ với đặc trưng khóa vừa được ghi trong $\mathbf{h}_j^{(1)}$ ($\mathbf{e}_{[\mathrm{A}]}^\top \mathbf{W}_{\mathrm{QK}}^{2}\mathbf{W}_{\mathrm{OV}}^{1}\mathbf{e}_{[\mathrm{A}]}$), còn mạch OV sao chép $x_j = [\mathrm{B}]$ vào các logit đầu ra.

<!--en:aa649f97-->
![Mạch quy nạp hai tầng hợp thành một đầu token liền trước ở tầng 1 với một đầu đối sánh và sao chép ở tầng 2.](../img/mdl-attention-induction-circuit.svg){.nostretch width=100%}

<!--en:5331eb5f-->
::: {.slide title="Bài kiểm chuẩn tổng hợp: các mẫu token ngẫu nhiên lặp lại"}

<!--en:49023aac-->
[Cô lập khả năng truy xuất trong ngữ cảnh]{.kicker}

<!--en:2a268c83-->
Liệu phương pháp hạ gradient có tìm ra mạch này không? Mỗi chuỗi lát lặp lại một mẫu ngẫu nhiên độ dài $L \in [L_{\min}, L_{\max}]$ trên $64$ token:

<!--en:9f9025b6-->
- **Bản sao đầu tiên không thể đoán trước ($t \le L$):** Mỗi mẫu đều hoàn toàn mới, nên chu kỳ đầu tiên giữ ở mức đoán ngẫu nhiên (entropy chéo $\log 64 \approx 4.16\text{ nats}$, độ chính xác $1/64 \approx 1.6\%$). Token khởi đầu lại tại $t = L$ cũng vậy vì chưa có gì lặp lại.

<!--en:2fcd1fab-->
- **Các bản sao sau có thể dự đoán ($t > L$):** Một khi mẫu bắt đầu lặp lại, từng token đều có thể được dự đoán từ ngữ cảnh bằng cách tra cứu lần xuất hiện trước đó.

<!--en:8bda1cd7-->
::: {.slide title="Cạm bẫy: đường tắt vị trí có độ lệch cố định"}

<!--en:03853197-->
[Vì sao chu kỳ cố định gây hiểu nhầm]{.kicker}

<!--en:cf794029-->
Điều gì xảy ra nếu ta huấn luyện một mô hình **một khối** (`num_blks=1, bias=True`) trên các chuỗi có chu kỳ mẫu *cố định* $L = 32$?

<!--en:0f4800bc-->
**Cạm bẫy cơ giới:** Trên $L = 32$, mô hình 1 khối đạt độ chính xác $1.00$ (khoảng $0.1\text{ nats}$) bằng cách dùng các truy vấn và khóa có hệ số điều chỉnh hằng số dưới RoPE để chú ý thuần túy vào độ lệch cố định $j - i = -31$. Khi kiểm tra trên chu kỳ $L = 24$ (đích ở độ lệch $-23$), các đầu của nó vẫn dồn hơn $0.9$ khối lượng trọng số vào độ lệch $-31$ và độ chính xác sụp xuống $0.02$, tức mức đoán mò.

<!--en:3fc4e0a1-->
::: {.slide title="Chu kỳ thay đổi buộc mô hình học quy nạp dựa trên nội dung"}

<!--en:6b1f0238-->
[Thí nghiệm 1 khối so với 2 khối]{.kicker}

<!--en:83be1b7a-->
Việc lấy mẫu đều chu kỳ từ $L \in \{16, \ldots, 32\}$ trên từng chuỗi phá bỏ hoàn toàn mọi đường tắt độ lệch cố định. Ta huấn luyện ba lần chạy 2 khối và một mô hình đối chứng 1 khối (`bias=False`) trong $5{,}000$ bước Adam:

<!--en:cb4da30b-->
- **Hai khối giải được bài toán truy xuất:** Cả ba hạt giống 2 khối đều giảm xuống dưới $1\text{ nat}$ trong khoảng từ bước $1{,}000$ đến $3{,}000$, đạt khoảng $0.2$–$0.4\text{ nats}$ và độ chính xác trên các bản sao sau vượt $90\%$.

<!--en:ab685f42-->
- **Một khối thất bại:** Mô hình đối chứng 1 khối bị chững lại ở trên $3.5\text{ nats}$ (độ chính xác khoảng $10\%$); tất cả những gì nó làm được chỉ là nâng xác suất tập unigram các token từng xuất hiện đâu đó trong tiền tố.

<!--en:035588c3-->
::: {.slide title="Bước chuyển pha trong quá trình hình thành đầu quy nạp"}

<!--en:e7406901-->
[Động lực học huấn luyện]{.kicker}

<!--en:3476cd74-->
- **Mất mát sụt giảm đột ngột:** Trong hơn một nghìn bước đầu tiên, mô hình 2 khối nằm trên vùng đi ngang gần $4\text{ nats}$, chỉ nhỉnh hơn mức ngẫu nhiên đôi chút; ngay khi đầu ra OV của khối 1 căn chỉnh khớp với mạch QK của khối 2, mất mát trên bản sao sau lao dốc hơn $3\text{ nats}$.

<!--en:3fccc64c-->
- **Tác dụng phụ ở bản sao đầu:** Mất mát trên bản sao đầu tiên *nhích nhẹ* lên trên $\log 64 \approx 4.16$ đúng tại điểm chuyển pha: một khi cơ chế quy nạp kích hoạt, token nào tình cờ lặp lại bên trong chu kỳ đầu tiên sẽ khiến mô hình dự đoán token đứng ngay sau lần xuất hiện trước của nó.

<!--en:d6b70a45-->
::: {.slide title="Bằng chứng cấp độ 1: quan sát bản đồ nhiệt chú ý"}

<!--en:a33ee4fe-->
[Khuôn mẫu kích hoạt]{.kicker}

<!--en:c2c76712-->
- Đánh giá `model_two` trên một chuỗi kiểm tra có chu kỳ $L = 24$ làm lộ rõ hai dấu ấn hình học tách biệt qua hai khối:

<!--en:7ece2c6d-->
- **Khối 1 (hàng trên):** Nhiều đầu tạo thành một dải sọc dưới đường chéo chính tại $j = i - 1$ (**các đầu token liền trước**).

<!--en:92758ec7-->
- **Khối 2 (hàng dưới):** Ngay khi bản sao thứ hai bắt đầu từ $i \ge 24$, cả bốn đầu đều tạo thành một dải sọc chéo song song tại $j = i + 1 - L = i - 23$ (**các đầu quy nạp**).

<!--en:4e7cc7bd-->
::: {.slide title="Định lượng điểm số đầu token liền trước và đầu quy nạp" layout="tall-output"}

<!--en:d8f4914a-->
[Chỉ số chú ý tổng hợp]{.kicker}

<!--en:0db6a195-->
Hàm `head_scores` lấy trung bình trọng số chú ý của từng đầu đặt vào token liền trước ($j = i - 1$) và đặt vào đích quy nạp thay đổi ($j = i + 1 - L$ với $i \ge L$) trên $256$ chuỗi có $L \in \{16, \ldots, 32\}$:

<!--en:88a56f13-->
- **Phân công nhiệm vụ rõ rệt:** Trong mọi lần chạy, khối 1 có $1$–$3$ đầu token liền trước (điểm từ khoảng $0.3$ đến $0.99$) với điểm quy nạp tối đa chỉ $0.02$, trong khi các đầu khối 2 tập trung tới $\approx 0.6$ khối lượng trọng số trực tiếp vào đích di động $i + 1 - L$ (so với mức ngẫu nhiên đều $\approx 0.025$).

<!--en:5d95262c-->
::: {.slide title="Bằng chứng cấp độ 2: đọc ma trận sao chép OV"}

<!--en:2c4e4ec6-->
[Phân tích mạch trong không gian trọng số]{.kicker}

<!--en:c01b2198-->
- Việc chú ý tới vị trí $j$ chỉ dự đoán được token $x_j$ nếu mạch OV của khối 2 đẩy cao logit của $x_j$:
  $$C_{ab} \stackrel{\textrm{def}}{=} \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\,\bar{\mathbf{h}}_a$$

<!--en:e96216e6-->
- **Dấu ấn sao chép:** Nếu mạch OV sao chép định danh token, phần tử lớn nhất ở hàng $a$ sẽ nằm trên đường chéo ($b = a$) ở gần như $100\%$ trong tổng số $64$ token (so với $1/64 \approx 0.02$ khi khởi tạo ngẫu nhiên).

<!--en:586f71ce-->
::: {.slide title="Kết quả ma trận sao chép OV và hai điểm tinh tế quan trọng" layout="tight"}

<!--en:d10a7fc2-->
[Kết quả khảo sát trọng số]{.kicker}

<!--en:f9c0b043-->
- **Điểm tinh tế 1 (luồng so với embedding):** Ma trận OV của khối 2 sao chép gần như hoàn hảo (tỷ phần đường chéo $0.9$–$1.0$) trên luồng khối 1 $\bar{\mathbf{h}}_a$, nhưng kém ổn định hơn (dao động từ $0.3$ tới gần $1.0$) trên embedding thô $\mathbf{e}_a$; khối 2 còn đọc cả những đặc trưng đã được biến đổi bởi mạch OV của khối 1 (**hợp thành V**).

<!--en:56a41d84-->
- **Điểm tinh tế 2 (sao chép $\neq$ truy xuất):** Mô hình 1 khối *cũng* có ma trận sao chép OV chéo gần như hoàn hảo (tỷ phần $\approx 1.00$), nhưng chỉ đạt độ chính xác $10\%$ vì mạch QK của nó không định vị được đích.

<!--en:11ee6dbd-->
::: {.slide title="Bằng chứng cấp độ 3: cắt bỏ nhân quả đầu chú ý"}

<!--en:698dec90-->
[Can thiệp thành phần]{.kicker}

<!--en:550489bb-->
Tương quan trên bản đồ chú ý hay trọng số chưa phải là quan hệ nhân quả. Để kiểm tra những đầu nào thực sự cần thiết về mặt nhân quả, hàm `ablate` xóa lát chiếu đầu ra $\mathbf{W}_o^m$ của các đầu được chọn về số không:

<!--en:dbe88289-->
- **Gỡ bỏ cộng tính chính xác:** Vì khối $\ell$ cộng $\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m$ vào luồng phần dư, xóa $\mathbf{W}_o^m$ về số không chỉ loại bỏ đóng góp của đầu thứ $m$ mà giữ nguyên vẹn mọi đầu khác.

<!--en:1bf71c52-->
- **Thiết kế thí nghiệm:** Ở khối 1, so sánh việc gỡ bỏ các đầu token liền trước (điểm $> 0.2$) với việc gỡ bỏ toàn bộ các đầu *khác* của khối 1; ở khối 2, gỡ bỏ tích lũy dần $k \in \{1, 2, 3, 4\}$ đầu quy nạp mạnh nhất.

<!--en:dbf62909-->
::: {.slide title="Kết quả cắt bỏ: tính tất yếu, tính dư thừa và những bất ngờ" layout="tall-output"}

<!--en:9396f57c-->
[Diễn giải kết quả can thiệp]{.kicker}

<!--en:4e79ed2a-->
- **1. Các đầu token liền trước ở khối 1 là tất yếu:** Gỡ bỏ chúng làm độ chính xác sụt từ trên $0.9$ xuống dưới $0.2$.

<!--en:ec1d9ea7-->
- **2. Bất ngờ: các đầu tưởng như "bất hoạt" ở khối 1 cũng tất yếu:** Gỡ bỏ chúng kéo độ chính xác xuống dưới $0.15$ vì mạch sao chép OV của khối 2 dựa vào phép biến đổi luồng của chúng (đồng thời cắt bỏ về số không cũng đẩy chuẩn của luồng lệch khỏi phân phối).

<!--en:7e284b42-->
- **3. Tính dư thừa ở khối 2:** Gỡ bỏ một đầu quy nạp mạnh nhất vẫn giữ độ chính xác ở mức $0.7$–$0.9$; cả bốn đầu khối 2 cùng chia sẻ tác vụ quy nạp nên phải gỡ bỏ đồng thời tất cả mới rơi về mức ngẫu nhiên.

<!--en:feb78033-->
::: {.slide title="Học trong ngữ cảnh: khái quát hóa sang các mẫu chưa từng thấy"}

<!--en:aa006219-->
[Hoàn thiện mẫu chỉ sau một lần gặp]{.kicker}

<!--en:0f3c7333-->
- Với $64^{24} \approx 2.2 \times 10^{43}$ mẫu khả dĩ có độ dài $24$, mô hình chưa từng gặp bất kỳ mẫu kiểm tra nào trong lúc huấn luyện, và mọi chuyển tiếp token đều có xác suất tiên nghiệm bằng nhau.

<!--en:33c9b25f-->
- **Bản sao thứ nhất ($t < 24$):** Độ chính xác nằm đúng ở đường cơ sở ngẫu nhiên $1/64 \approx 0.016$.

<!--en:d253f70d-->
- **Bản sao thứ hai ($t \ge 25$):** Nhảy vọt ngay lập tức lên khoảng $0.8$ và vượt $0.90$ chỉ sau vài vị trí, chỉ từ *một lần* tiếp xúc trong ngữ cảnh. (Ngay tại điểm khởi đầu lại $t = 24$, phép đối sánh nội dung chưa nhìn thấy token lặp lại nào.)

<!--en:51737fdf-->
::: {.slide title="Mổ xẻ phần sai số còn lại: các token lặp lại"}

<!--en:2362901c-->
[Vượt lên trên đối sánh đơn token]{.kicker}

<!--en:1e62e7eb-->
Vì sao độ chính xác sau điểm khởi đầu lặp lại chững lại thấp hơn $100\%$ vài điểm phần trăm? Khi một token xuất hiện $K > 1$ lần bên trong mẫu dài $L$ token với các token kế tiếp khác nhau, phép đối sánh chỉ dựa vào token hiện tại sẽ bị nhập nhằng:

<!--en:a5c9ca9c-->
Trên các token xuất hiện duy nhất trong mẫu ($K = 1$, chiếm $70\%$ số vị trí), `model_two` đạt **độ chính xác $0.97$–$1.00$**; trên các token lặp lại ($K > 1$, chiếm $30\%$ số vị trí), mô hình vẫn đạt khoảng **$0.7$–$0.9$**, vượt xa mức đối sánh đơn token chọn đều $0.47$ nhờ kết hợp ngữ cảnh tiền tố đa token với sự ưu tiên khoảng cách của RoPE.

<!--en:798a8699-->
::: {.slide title="Hạ gradient trong ngữ cảnh thông qua chú ý tuyến tính"}

<!--en:164612c3-->
[Vượt ra ngoài phép sao chép]{.kicker}

<!--en:799acb9d-->
- Một đầu chú ý tuyến tính đơn lẻ cũng có thể thực thi **một bước hạ gradient** trên tác vụ hồi quy trong ngữ cảnh $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$ (Oswald và cộng sự, 2023):
  $$\mathbf{w}_1 = \eta \sum_{i=1}^n y_i\,\mathbf{x}_i \;\Longrightarrow\; \hat{y}_q = \sum_{i=1}^n (\mathbf{x}_q^\top \mathbf{x}_i)\,(\eta y_i)$$

<!--en:1beea685-->
- Đóng gói các mẫu huấn luyện dưới dạng $\mathbf{z}_i = [\mathbf{x}_i; y_i]$ và truy vấn dưới dạng $\mathbf{z}_q = [\mathbf{x}_q; 0]$ giúp tính $\hat{y}_q$ chỉ trong một lượt truyền xuôi duy nhất mà không cần cập nhật trọng số mô hình.

<!--en:3dc26334-->
::: {.slide title="Hệ thống phân cấp bằng chứng cơ giới"}

<!--en:2f9a0648-->
[Phương pháp luận diễn giải]{.kicker}

<!--en:ef6d62ff-->
Cuộc khảo sát về đầu quy nạp cho thấy rõ vì sao để xác lập phép tính mà một mạch thực hiện, ta cần một hệ thống bằng chứng nhiều cấp độ:

<!--en:2afb821a-->
| Phép thăm dò chẩn đoán | Cấp độ bằng chứng | Điều được xác lập | Câu hỏi bỏ ngỏ / hạn chế |

<!--en:165f6123-->
| **1. Mất mát ở bản sao sau** | Hành vi | Hai khối giải được bài toán lặp chu kỳ thay đổi; một khối không thể | Chưa chỉ ra thành phần hay thuật toán bên trong |

<!--en:198df1a6-->
| **2. Dịch chu kỳ ($32$ $\to$ $24$)** | Can thiệp đầu vào | Vạch trần đường tắt độ lệch cố định $-31$ của mô hình 1 khối | Làm biến đổi phân phối đầu vào cùng lúc với phép thăm dò |

<!--en:ece3421d-->
| **3. Điểm số đầu chú ý** | Thăm dò kích hoạt | Khối 1 chú ý vào $i-1$; khối 2 chú ý vào $i+1-L$ | Chỉ cho biết đầu nhìn *ở đâu*, chưa rõ giá trị truyền *thông tin gì* |

<!--en:d67fa1b7-->
| **4. Ma trận sao chép OV ($\mathbf{C}$)** | Trọng số + luồng | Mạch OV của khối 2 nâng logit của token được chú ý | Cũng có dạng chéo ($\approx 1.00$) ở mô hình đối chứng 1 khối thất bại |

<!--en:3fbcb68d-->
| **5. Cắt bỏ về số không / trung bình** | Can thiệp nhân quả | Cả hai nhóm đầu ở khối 1 lẫn các đầu khối 2 đều cần thiết nhân quả | Cắt bỏ về số không làm lệch chuẩn luồng (cần kiểm chứng lại bằng cắt bỏ trung bình) |

<!--en:cb69810b-->
::: {.slide title="Kiểm tra khái niệm: các mạch, phép hợp thành và điểm hút"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:46d623a0-->
Kiểm tra mức độ hiểu của bạn về các mạch QK/OV và các phép can thiệp cơ giới:

<!--en:e0190e48-->
1. **Hợp thành Q, K và V:** Khi một đầu ở khối 2 chấm điểm $\mathbf{h}_i^{(1)\top}\mathbf{W}_{\mathrm{QK}}^{2}\mathbf{h}_j^{(1)}$, vì sao mạch quy nạp dựa vào **hợp thành K** ($\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2} \mathbf{W}_{\mathrm{OV}}^{1} \mathbf{e}_{x_{j-1}}$) thay vì hợp thành Q?

<!--en:be054e6e-->
2. **Điểm hút chú ý:** Trong các mô hình LLM tiền huấn luyện, nhiều đầu đặt $> 80\%$ trọng số chú ý vào token đầu tiên (`<bos>`) ở hầu hết mọi truy vấn. Bạn cần đo hai đại lượng nào trước khi khẳng định rằng `<bos>` mang thông tin ngữ nghĩa quan trọng?

<!--en:80a9ac2a-->
3. **Chu trình bigram ở mô hình 0 khối:** Vì sao mô hình 0 khối có logit nhúng/giải nhúng buộc chung $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$ không bao giờ có thể biến chu trình `t` $\to$ `h` $\to$ `e` $\to$ `␣` $\to$ `t` thành dự đoán kế tiếp đứng đầu tại mỗi token?

<!--en:557b98b6-->
**Đáp án:**

<!--en:cb459024-->
1. Bởi vì truy vấn tại vị trí đích $i$ chính là bản thân token hiện tại $x_i = [\mathrm{A}]$ ($\mathbf{e}_{x_i}$), trong khi *khóa* tại vị trí nguồn $j$ ($x_j = [\mathrm{B}]$) buộc phải chứa đầu ra OV của khối 1 mã hóa thông tin rằng token đứng ngay trước nó là $x_{j-1} = [\mathrm{A}]$.

<!--en:5f082b48-->
2. (1) Chuẩn của vector đầu ra OV $\|\mathbf{W}_{\mathrm{OV}}\mathbf{h}_{\langle\mathrm{bos}\rangle}\|$ (vốn gần bằng không đối với một **điểm hút chú ý** chỉ hấp thụ phần trọng số softmax dư thừa), và (2) mức thay đổi của hàm mất mát khi cắt bỏ đầu chú ý đó.

<!--en:03759624-->
3. Để $b \neq a$ vượt qua tự logit $\mathbf{e}_a^\top\mathbf{e}_a$ của chính $a$, bất đẳng thức Cauchy–Schwarz đòi hỏi $\|\mathbf{e}_b\| > \|\mathbf{e}_a\|$; bất đẳng thức nghiêm ngặt này không thể đồng thời thỏa mãn quanh một chu trình khép kín $\|\mathbf{e}_{\texttt{t}}\| < \|\mathbf{e}_{\texttt{h}}\| < \|\mathbf{e}_{\texttt{e}}\| < \|\mathbf{e}_{\texttt{␣}}\| < \|\mathbf{e}_{\texttt{t}}\|$.

<!--en:983eec02-->
::: {.slide title="Tóm tắt: mạch chú ý và đầu quy nạp"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:aeaee6e3-->
| Khái niệm / mạch | Biểu thức toán học | Yêu cầu về hạng / độ sâu | Vai trò cơ giới trong mô hình chuỗi |

<!--en:1e60822f-->
| **Mạch QK** | $\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k$ (hoặc $\mathbf{W}_q^\top \mathbf{R}_{j-i}\mathbf{W}_k$) | Hạng $\le d_h$ ($d \times d$) | Quyết định vị trí *nơi* đầu chú ý hướng tới ($\alpha_{ij}$) |

<!--en:fdced10b-->
| **Mạch OV** | $\mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$ | Hạng $\le d_h$ ($d \times d$) | Quyết định *vector nội dung nào* $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ được ghi vào đích $i$ |

<!--en:c27e0c05-->
| **Luồng phần dư** | $\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m, j \le i} \alpha_{ij}^{\ell m}\mathbf{W}_{\mathrm{OV}}^{\ell m}\mathbf{h}_j^{(\ell-1)}$ | Kênh vector dùng chung bề rộng $d$ | Cho phép các tầng sau đọc và hợp thành đầu ra của các đầu tầng trước |

<!--en:de8c0681-->
| **Skip-trigram** | $\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$ nhân trọng số $\alpha_{ij}^m$ | $N = 1$ tầng chú ý | Thực thi quy tắc $x_j \ldots x_i \to x_{\textrm{next}}$ và sao chép token đơn lẻ |

<!--en:e6cb6b33-->
| **Mạch quy nạp** | Hợp thành K $\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2m'} \mathbf{W}_{\mathrm{OV}}^{1m} \mathbf{e}_{x_{j-1}}$ | **$N \ge 2$ tầng chú ý** | Hoàn thiện các mẫu mới trong ngữ cảnh $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ |

<!--en:e0c67418-->
| **Ma trận sao chép và cắt bỏ** | $C_{ab} = \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\bar{\mathbf{h}}_a$; xóa/lấy trung bình $\mathbf{W}_o^m$ | Trọng số + can thiệp | Tách biệt các mạch nhân quả thực thụ khỏi điểm hút chú ý và đường tắt |
