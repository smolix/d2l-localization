<!--en:b7e6a72e-->
# Quy luật mở rộng quy mô

<!--en:c4c0d6c2-->
Khi tiền huấn luyện một mô hình ngôn ngữ Transformer (:numref:`sec_gpt`), hai đại lượng vĩ mô quyết định hóa đơn tính toán: số lượng **tham số ngoài bảng embedding $N$** trong $L$ khối Transformer, và số lượng **token huấn luyện $D$** đi qua bộ tối ưu hóa. Vì mỗi token đòi hỏi một số phép toán dấu phẩy động (FLOP) xác định trước trên mỗi tham số, một ngân sách tính toán huấn luyện cố định $C$ (tính bằng FLOP) buộc ta phải đánh đổi trực tiếp giữa kích thước mô hình $N$ và ngân sách dữ liệu $D$: nên huấn luyện mô hình lớn hơn với ít bước hơn, hay mô hình nhỏ hơn trên nhiều token hơn?

<!--en:71ccda42-->
Các **quy luật mở rộng mạng nơ-ron** thực nghiệm :cite:`kaplan2020scaling` cho thấy mất mát entropy chéo kiểm định tuân theo một mặt hàm lũy thừa trơn $\mathcal{L}(N, D)$ trải rộng qua nhiều bậc độ lớn của $N$ và $D$. Tiếp đó, :citet:`hoffmann2022training` chỉ ra rằng để cực tiểu hóa mất mát dưới ngân sách tính toán tiền huấn luyện cố định $C \approx 6 N D$, cần mở rộng số tham số mô hình $N^*(C)$ và số token huấn luyện $D^*(C)$ theo **tỷ lệ ngang nhau** ($N^* \propto C^{1/2}, D^* \propto C^{1/2}$, với tỷ số xấp xỉ $D^* / N^* \approx 20$ token trên mỗi tham số, :numref:`fig_mdl-transformers-chinchilla`). Mục này thiết lập công thức kiểm kê tham số $N \approx 12 L d^2$ và quy tắc FLOP $C \approx 6 N D$, kiểm chứng cả hai bằng bộ đếm toán tử chính xác, chạy một lưới mở rộng 15 mô hình qua 5 kích thước và 3 ngân sách token trên WikiText-103, đồng thời giải thích vì sao việc tính đến **chi phí suy luận** đã dịch chuyển các mô hình mở hiện đại theo hướng huấn luyện những mô hình nhỏ hơn vượt xa tỷ số Chinchilla.

<!--en:b9a7e99d-->
## Đếm tham số ($N \approx 12 L d^2$) và FLOP ($C \approx 6 N D$)

<!--en:73aba09e-->
### Khối Transformer so với bảng embedding

<!--en:3160c592-->
Trong một mô hình `GPT` đặc $L$ khối có độ rộng ẩn $d$, dùng chú ý đa đầu tiêu chuẩn ($H_{\textrm{kv}} = H$) và độ rộng `SwiGLU` là $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ (:numref:`sec_transformer-block`):

<!--en:d6cebebe-->
- Mỗi tầng con chú ý chứa bốn ma trận chiếu $d \times d$ ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$): **$4 d^2$** tham số.

<!--en:fdce0f52-->
- Mỗi mạng FFN `SwiGLU` chứa ba ma trận ($\mathbf{W}_g, \mathbf{W}_1 \in \mathbb{R}^{d \times \frac{8}{3}d}$ và $\mathbf{W}_2 \in \mathbb{R}^{\frac{8}{3}d \times d}$): **$8 d^2$** tham số.

<!--en:6a6fc888-->
- Do đó mỗi khối chứa **$12 d^2$** tham số ma trận (cộng $2d$ hệ số khuếch đại `RMSNorm`), và $L$ khối chứa

  $$N \;=\; 12 L d^2$$

  tham số ma trận ngoài bảng embedding, trong khi bảng embedding token gắn kết trọng số cộng thêm $V d$ tham số:

<!--en:8a9d89b6-->
Chúng ta kiểm chứng rằng số lượng tham số ngoài bảng embedding bằng $12 L d^2$ (sai khác không đáng kể cỡ $O(Ld)$ từ các hệ số khuếch đại chuẩn hóa và hệ số điều chỉnh) trên cả mô hình `GPT` mức byte 6 khối lẫn GPT-2 Small 12 khối:

<!--en:da12482e-->
### Sáu FLOP cho mỗi tham số và mỗi token ($C \approx 6 N D$)

<!--en:ab1ec4af-->
Vì sao một token huấn luyện tiêu tốn xấp xỉ $6 N$ FLOP trên toàn bộ $N = 12 L d^2$ tham số chiếu tuyến tính?

<!--en:b42a6bac-->
1. **Lượt truyền xuôi ($2 N$ FLOP/token):** Nhân một vector token $\mathbf{x} \in \mathbb{R}^{d_{\textrm{in}}}$ với ma trận trọng số $\mathbf{W} \in \mathbb{R}^{d_{\textrm{in}} \times d_{\textrm{out}}}$ thực hiện $d_{\textrm{in}} d_{\textrm{out}}$ phép nhân–cộng $= 2 P$ FLOP (với $P = d_{\textrm{in}} d_{\textrm{out}}$ là số tham số của ma trận). Lấy tổng trên toàn bộ $N$ tham số ma trận qua $D$ token cho ra $2 N D$ FLOP truyền xuôi.

<!--en:3811d602-->
2. **Lượt truyền ngược ($4 N$ FLOP/token):** Lan truyền ngược qua $\mathbf{Y} = \mathbf{X}\mathbf{W}$ đòi hỏi *hai* phép nhân ma trận cỡ $P$ cho mỗi token: $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$ ($2P$ FLOP) và $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ ($2P$ FLOP), tổng cộng là $4 N D$ FLOP truyền ngược.

<!--en:6753554b-->
Cộng lượt truyền xuôi và lượt truyền ngược ta thu được xấp xỉ tính toán huấn luyện cơ bản :cite:`kaplan2020scaling`:

<!--en:c4d8ba6a-->
(Nếu tính cả các tích vô hướng điểm chú ý $Q K^\top$ và $A V$ trên độ dài cửa sổ ngữ cảnh $T$ thì cộng thêm $12 L T d D$ FLOP, tức nhân $6 N D$ với $1 + \frac{T}{6d}$, xấp xỉ bằng $1$ bất cứ khi nào $T \ll 6d$. Một cách lập trình bỏ qua nửa bị che của ma trận chú ý nhân quả sẽ giảm một nửa lượng hiệu chỉnh này.)

<!--en:e35a756b-->
### Kiểm tra phép tính số học với bộ đếm phần cứng

<!--en:b0e9cd2e-->
Ta có thể kiểm chứng :eqref:`eq_six_nd` trực tiếp bằng số đếm FLOP chính xác của framework trên một bước huấn luyện đơn lẻ của `gpt(256, act='gelu')`:

<!--en:be97e161-->
`FlopCounterMode` của PyTorch đếm số FLOP của từng toán tử.

<!--en:2f0d4996-->
Phân tích chi phí của XLA đếm số FLOP của chương trình đã biên dịch trên CPU.

<!--en:3a148e0d-->
Lượt truyền ngược đo được lớn gấp khoảng hai lần lượt truyền xuôi ($2.0\text{--}2.1\times$), và $6 N D$ (khi tính cả đầu ra gắn kết trọng số cùng số hạng điểm chú ý $12 L T d D$) khớp với số đếm toán tử chính xác trong phạm vi vài phần trăm.

<!--en:84b18ab8-->
## Nghiên cứu mở rộng quy mô thu nhỏ trên WikiText-103

<!--en:be99b4fa-->
### Năm kích thước mô hình qua ba ngân sách dữ liệu

<!--en:1a4381eb-->
Để trực tiếp quan sát hành vi mở rộng quy mô, chúng ta huấn luyện một lưới gồm **15 mô hình** trên WikiText-103: năm kiến trúc trải rộng trong khoảng $N \in [0.3\textrm{M}, 14\textrm{M}]$ tham số ngoài bảng embedding (`(d, L, H)` từ `(96, 3, 4)` lên tới `(384, 8, 8)`) tổ hợp với ba ngân sách số bước $s \in \{500, 1000, 2000\}$ bước (tương ứng $D \in \{4.10\textrm{M}, 8.19\textrm{M}, 16.38\textrm{M}\}$ byte huấn luyện):

<!--en:6f3071c2-->
Sau khi nạp kho ngữ liệu, chúng ta huấn luyện toàn bộ $5 \times 3 = 15$ cấu hình `(size, budget)` với tốc độ học đỉnh co tỷ lệ theo độ rộng $\eta = 2 \times 10^{-3} \cdot (256 / d)$, rồi ghi lại số tham số ngoài bảng embedding `Ns` cùng entropy chéo kiểm định `val` của từng mô hình:

<!--en:99d9b157-->
### Mất mát theo kích thước mô hình, ngân sách dữ liệu và lượng tính toán

<!--en:544bdad0-->
Vẽ đồ thị entropy chéo kiểm định theo số tham số ngoài bảng embedding $N$ trên trục logarit cho từng ngân sách token $D$, và theo tổng lượng tính toán huấn luyện $C = 6 N D$:

<!--en:32fec6eb-->
Vẽ lại cùng 15 giá trị mất mát kiểm định đó theo tổng lượng tính toán huấn luyện $C = 6 N D$ (đồng thời in ra ba lượt chạy có lượng tính toán tương đương, $C \approx 2\text{--}3 \times 10^{14}\textrm{ FLOPs}$ và chênh nhau trong phạm vi $2\times$) cho thấy kích thước mô hình tối ưu tính toán dịch chuyển lên trên như thế nào khi ngân sách FLOP tăng:

<!--en:9c2394cd-->
Hai quy luật nổi bật hiện ra:

<!--en:800641f1-->
1. Tại ngân sách token lớn nhất ($2{,}000$ bước, $D = 16.4\textrm{M}$ byte), mất mát kiểm định giảm gần như tuyến tính theo $\log N$ qua các mô hình nhỏ và vừa trước khi uốn phẳng ở mô hình lớn nhất ($N = 14.16\textrm{M}$), nơi $2{,}000$ bước ($D/N \approx 1.2$ byte mỗi tham số) vẫn còn quá đói dữ liệu so với $14\textrm{M}$ tham số.

<!--en:0d8dc7f6-->
2. Khi vẽ toàn bộ 15 lượt chạy theo tổng số FLOP huấn luyện $C = 6 N D$, đường bao dưới của chúng vạch ra **đường biên tính toán tối ưu Pareto**: ở mức tính toán thấp, các mô hình nhỏ thắng thế; ở mức tính toán cao hơn, các mô hình lớn hơn sẽ vượt lên một khi được cấp đủ số bước huấn luyện.

<!--en:0caaf108-->
## Phân bổ tối ưu theo tính toán (mở rộng quy mô Chinchilla)

<!--en:fa3d0698-->
### Quy luật tham số hóa Chinchilla

<!--en:dcf8a1fa-->
:citet:`hoffmann2022training` (cùng bản khớp lại của :citet:`Besiroglu.Erdil.Barnett.ea.2024`) mô hình hóa mặt mất mát kiểm định $\mathcal{L}(N, D)$ bằng tổng của một sàn entropy văn bản bất khả quy $L_\infty$ và hai số hạng phạt hàm lũy thừa theo $N$ và $D$:

<!--en:0bd0635c-->
### Tỷ lệ phân chia tối ưu tính toán ($N^*(C)$ và $D^*(C)$)

<!--en:e67a1825-->
Cực tiểu hóa :eqref:`eq_chinchilla_law` theo $N$ và $D$ dưới ràng buộc $C = 6 N D$ (thay $D = C / (6N)$ và đặt $\partial \mathcal{L} / \partial N = 0$) dẫn tới quy luật hàm lũy thừa cho cả kích thước mô hình tối ưu $N^*(C)$ lẫn ngân sách token tối ưu $D^*(C)$:

<!--en:b48111c1-->
trong đó

<!--en:3c95af28-->
![Các đường đồng mức mất mát của quy luật Chinchilla với các hằng số khớp lại của Besiroglu và cộng sự (2024), được giới thiệu bên dưới, theo số tham số và số token huấn luyện. Nét đứt: các ngân sách có cùng lượng tính toán $C = 6ND$; dấu chấm: mô hình tối ưu tính toán của từng ngân sách; đường màu cam: quỹ đạo tối ưu tính toán. Ô vuông của Chinchilla nằm ngay trên điểm tối ưu của ngân sách đó, che khuất dấu chấm tương ứng; Llama 3 8B, với ngân sách gần bằng Chinchilla, nằm cách xa quỹ đạo này ở kích thước chỉ bằng một phần mười mức tối ưu.](../img/mdl-transformers-chinchilla.svg)

<!--en:fa5e0893-->
Vì $\alpha \approx \beta \approx 0.34\text{--}0.37$, các số mũ thỏa mãn $a \approx b \approx 0.5$: khi lượng tính toán huấn luyện $C$ tăng lên $100\times$, cả kích thước mô hình $N^*$ lẫn số token huấn luyện $D^*$ đều tăng $\sim 10\times$, giữ tỷ số tối ưu tính toán $D^* / N^* \approx 20$ token trên mỗi tham số gần như không đổi.

<!--en:c3d85ec4-->
Đây không phải là câu trả lời đầu tiên cho bài toán này. Hai năm trước đó, :citet:`kaplan2020scaling` đã khớp các quy luật hàm lũy thừa cùng dạng và kết luận rằng phần lớn lượng tính toán tăng thêm nên dồn vào mô hình: $N^* \propto C^{0.73}$, chỉ để lại $D^* \propto C^{0.27}$ cho dữ liệu (:numref:`fig_mdl-transformers-kaplan-chinchilla`). Hai nghiên cứu bất đồng chủ yếu ở lịch trình tốc độ học. Kaplan và cộng sự dùng chung một lịch trình cho mọi lượt chạy và đọc mất mát của các ngân sách token nhỏ hơn từ những checkpoint trung gian, khi tốc độ học vẫn chưa suy giảm hết. Cách làm này khiến việc huấn luyện trên ít token trông tệ hơn thực tế, nên dữ liệu có vẻ kém hữu ích hơn giá trị thật của nó. Các mô hình của họ cũng nhỏ, tối đa chỉ $1.5\textrm{B}$ tham số. Hoffmann và cộng sự huấn luyện các mô hình lên tới $16\textrm{B}$ tham số và khớp lịch trình cosin theo đúng độ dài của từng lượt chạy. Lưới thực nghiệm của chúng ta ở trên cũng làm như vậy, nên mỗi lượt trong 15 lượt chạy đều có chân trời cosin riêng (Bài tập :exref:`ex_scaling-laws-frozen-learning-rate` đo lường hậu quả nếu không làm thế).

<!--en:6bd3bd5e-->
![Kích thước mô hình tối ưu tính toán theo lượng tính toán huấn luyện dưới hai số mũ đã công bố: $0.73$ (Kaplan và cộng sự) và $0.5$ (Hoffmann và cộng sự). Cả hai đường đều đi qua cùng một mô hình tại $10^{18}$ FLOP, và chỉ hệ số góc là lấy từ hai bài báo. Ngân sách lớn hơn $100\times$ đòi hỏi mô hình lớn hơn $29\times$ theo số mũ thứ nhất và lớn hơn $10\times$ theo số mũ thứ hai. Ô vuông đánh dấu Chinchilla.](../img/mdl-transformers-kaplan-chinchilla.svg)

<!--en:d1633d65-->
Hàm `optimum` dưới đây tính giá trị :eqref:`eq_chinchilla_optimum` tại ngân sách huấn luyện của Chinchilla, $C = 5.76 \times 10^{23}$ FLOP, một lần với các hằng số do Hoffmann và cộng sự công bố và một lần với bộ hằng số khớp lại của Besiroglu và cộng sự:

<!--en:5168d889-->
### Huấn luyện vượt điểm tối ưu Chinchilla để phục vụ suy luận

<!--en:e7c562b1-->
Vì sao Llama 3 8B (:numref:`fig_mdl-transformers-chinchilla`) lại huấn luyện một mô hình 8B tham số trên $15\textrm{T}$ token ($D / N \approx 1{,}875$ token mỗi tham số, gần gấp $100\times$ tỷ số Chinchilla) thay vì huấn luyện một mô hình $70\textrm{B}$ tối ưu theo Chinchilla trên $1.4\textrm{T}$ token ở cùng mức tính toán tiền huấn luyện $C \approx 7 \times 10^{23}$ FLOP?

<!--en:1fcebce4-->
Lý do là Chinchilla chỉ cực tiểu hóa **riêng số FLOP tiền huấn luyện $6 N D$**, bỏ qua $2 N D_{\textrm{inf}}$ FLOP suy luận và bộ nhớ đệm KV tiêu tốn khi phục vụ mô hình sau triển khai :cite:`Sardana.Portes.Doubov.ea.2024`. Di chuyển dọc theo đường đồng mức mất mát không đổi $\mathcal{L}(N, D) = \mathcal{L}_{\textrm{target}}$ cho thấy một mô hình 8B được huấn luyện vượt mức trên $15\textrm{T}$ token đạt mức mất mát xấp xỉ mô hình $30\textrm{B}\text{--}40\textrm{B}$ phân bổ theo Chinchilla, đồng thời giúp mọi token suy luận về sau rẻ hơn $4\text{--}5\times$ khi phục vụ:

<!--en:30ac03ff-->
## Tóm tắt

<!--en:ac4cdbb6-->
Một mô hình Transformer đặc $L$ tầng có độ rộng $d$ dùng SwiGLU ($d_{\textrm{ff}} \approx \frac{8}{3}d$) chứa **$N \approx 12 L d^2$** tham số ma trận ngoài bảng embedding ($4 L d^2$ ở phần chú ý và $8 L d^2$ ở mạng FFN) và tiêu tốn **$C \approx 6 N D$** FLOP huấn luyện trên $D$ token ($2 N D$ ở lượt truyền xuôi và $4 N D$ ở lượt truyền ngược, :eqref:`eq_six_nd`). Theo **quy luật mở rộng Chinchilla** $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ (:eqref:`eq_chinchilla_law`), việc cực tiểu hóa mất mát kiểm định dưới ngân sách tính toán tiền huấn luyện cố định $C = 6 N D$ làm số tham số và số token mở rộng với các số mũ $a = \beta/(\alpha+\beta) \approx 0.5$ và $b = \alpha/(\alpha+\beta) \approx 0.5$ (:eqref:`eq_chinchilla_optimum`–:eqref:`eq_chinchilla_allocation`), cho tỷ số xấp xỉ $D^* / N^* \approx 20$ token trên mỗi tham số. Khi tính đến **lượng tính toán suy luận trọn vòng đời** ($2 N D_{\textrm{inf}}$) và độ trễ phục vụ, điểm tối ưu tổng tính toán dịch chuyển dọc theo đường đồng mức mất mát không đổi về phía các mô hình nhỏ hơn $N$ được huấn luyện vượt mức trên hàng trăm đến hàng nghìn token mỗi tham số.

<!--en:2294243a-->
## Bài tập

<!--en:517384ad-->
1. **Hiệu chỉnh FLOP cho điểm chú ý ($1 + T / (6d)$).** :eqref:`eq_six_nd` bỏ qua các tích điểm/giá trị chú ý $\mathbf{Q}\mathbf{K}^\top$ và $\mathbf{A}\mathbf{V}$ cùng đầu ra $\mathbf{H}^{(L)}\mathbf{E}^\top$.
   1. Hãy chứng minh rằng trong mô hình $L$ khối có độ rộng $d$ và độ dài cửa sổ $T$, các tích vô hướng chú ý ở lượt truyền xuôi thực hiện $4 L T^2 d$ FLOP mỗi cửa sổ ($4 L T d$ FLOP mỗi token), và các tích vô hướng chú ý ở cả truyền xuôi + truyền ngược thực hiện $12 L T d$ FLOP mỗi token (hoặc $6 L T d$ khi FlashAttention khai thác tính đối xứng nhân quả).
   2. Hãy lập tỷ số giữa $6 L T d$ và $6 N = 72 L d^2$ để chứng minh rằng chú ý nhân quả cộng thêm một tỷ phần FLOP tương đối là $T / (12 d)$ (hoặc $T / (6 d)$ nếu không bỏ qua các ô nhân quả). Tại độ dài ngữ cảnh $T^*$ nào thì phần chú ý có số FLOP ngang bằng các phép chiếu tuyến tính của Llama 3 8B ($d = 4096$)?

<!--en:f84661f4-->
2. **Tổng tham số so với tham số ngoài bảng embedding trong lưới mở rộng.** Mỗi mô hình trong đợt quét 5 kích thước trên WikiText-103 đều dùng từ vựng mức byte ($V = 256$), nơi $V d$ chiếm tối đa khoảng $7\%$ so với $12 L d^2$. Hãy lặp lại `census` cho cùng năm khung kiến trúc `(d, L, H)` nếu chúng chuyển sang dùng từ vựng BPE gồm $V = 128{,}256$ token (Llama 3). Bảng embedding sẽ chiếm bao nhiêu phần của tổng tham số ở mô hình nhỏ nhất (`d=96, L=3`) so với mô hình lớn nhất (`d=384, L=8`), và vì sao :citet:`kaplan2020scaling` lại khớp quy luật hàm lũy thừa theo $N_{\textrm{non-emb}} = 12 L d^2$ thay vì $N_{\textrm{total}}$?
   :exlabel:`ex_scaling-laws-embedding-count`

<!--en:8e91ef28-->
3. **Chân trời suy giảm cosin so với chân trời số bước cố định.** Trong nghiên cứu mở rộng 15 lượt chạy của chúng ta, mỗi ngân sách $s \in \{500, 1000, 2000\}$ đều chạy một lịch trình cosin riêng giảm tốc độ học về số không tại bước $s$ (việc khớp lịch trình với độ dài lượt chạy chính là hiệu chỉnh then chốt của :citet:`hoffmann2022training` đối với :citet:`kaplan2020scaling`). Hãy chạy lại ba ngân sách đó cho mô hình cỡ trung bình `(192, 4, 6)` bằng một chân trời cosin cố định duy nhất `num_steps=2000` bên trong `LMOptimizer` và chỉ đọc mất mát kiểm định tại các bước 500, 1000 và 2000. Việc không giảm tốc độ học tại $s = 500$ và $s = 1000$ làm ước lượng quá cao mất mát của các lượt chạy ngắn thêm bao nhiêu?
   :exlabel:`ex_scaling-laws-frozen-learning-rate`

<!--en:a47d04bb-->
4. **Khớp quy luật Chinchilla trên lưới 15 điểm.** Hãy dùng `scipy.optimize.minimize` (hoặc tìm kiếm lưới + bình phương tối thiểu phi tuyến) để khớp bộ tham số $(L_\infty, A, B, \alpha, \beta)$ của :eqref:`eq_chinchilla_law` vào 15 điểm `(N, D, val_loss)` đo được trong đợt quét WikiText-103. Lưới 15 điểm mức byte này cho ra các số mũ mở rộng $a = \beta/(\alpha+\beta)$ và $b = \alpha/(\alpha+\beta)$ bằng bao nhiêu?
   :exlabel:`ex_scaling-laws-fit-grid`

<!--en:a20fe21b-->
5. **Tối ưu hóa tính toán trọn vòng đời với nhu cầu suy luận $D_{\textrm{inf}}$.** Một mô hình kích thước $N$ được huấn luyện trên $D$ token và triển khai để phục vụ $D_{\textrm{inf}}$ token suy luận tiêu tốn tổng số FLOP trọn vòng đời $C_{\textrm{tot}}(N, D) = 6 N D + 2 N D_{\textrm{inf}}$.
   1. Hãy dùng nhân tử Lagrange trên ràng buộc $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta} = \mathcal{L}_{\textrm{target}}$ để chứng minh rằng tại điểm cực tiểu tính toán trọn vòng đời $(N^*, D^*)$, tỷ số biên thỏa mãn

      $$\frac{\beta B (D^*)^{-\beta}}{\alpha A (N^*)^{-\alpha}} \;=\; \frac{6 N^* D^*}{6 N^* D^* + 2 N^* D_{\textrm{inf}}} \;=\; \frac{1}{1 + \frac{D_{\textrm{inf}}}{3 D^*}}.$$

   2. Hãy kiểm chứng rằng khi $D_{\textrm{inf}} = 0$ công thức này thu về điều kiện cân bằng Chinchilla $\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$, và giải số để tìm $(N^*, D^*)$ tại $\mathcal{L}_{\textrm{target}} = \mathcal{L}(70\textrm{B}, 1.4\textrm{T})$ khi $D_{\textrm{inf}} \in \{10\textrm{T}, 100\textrm{T}, 500\textrm{T}\}$ token.
   :exlabel:`ex_scaling-laws-training-for-inference`

<!--en:ad025382-->
6. **Lưu điểm kiểm tra kích hoạt và quy tắc $8 N D$.** Kỹ thuật lưu điểm kiểm tra kích hoạt toàn bộ ở mức khối chỉ lưu đầu vào $\mathbf{X}^{(\ell-1)}$ của từng khối trong lượt truyền xuôi ($2 N D$ FLOP) và tính lại lượt truyền xuôi của từng khối một lần trong quá trình lan truyền ngược trước khi tính các tích ma trận truyền ngược ($4 N D$ FLOP). Hãy chứng minh rằng kỹ thuật lưu điểm kiểm tra kích hoạt đổi công thức tính toán tiền huấn luyện từ $C \approx 6 N D$ thành $C \approx 8 N D$, và xác định xem việc thay $6$ bằng $8$ trong :eqref:`eq_chinchilla_optimum` làm co giãn $N^*(C)$ và $D^*(C)$ như thế nào dưới ngân sách FLOP cố định $C$.

<!--en:128c43b6-->
[Thảo luận](https://d2l.discourse.group/t/36780)

<!--en:e771fb7a-->
Quy luật mở rộng mạng nơ-ron và huấn luyện tối ưu tính toán (Chinchilla)<br>**N ≈ 12Ld² và C ≈ 6ND · lưới mở rộng 15 mô hình · đường đồng mức IsoFLOP · điểm tối ưu Chinchilla · huấn luyện vượt mức cho suy luận**

<!--en:01b31777-->
::: {.slide title="Vì sao một lượt chạy 10²⁵ FLOP phải được lên kế hoạch trước khi bắt đầu"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:57bce442-->
- Tiền huấn luyện một mô hình ngôn ngữ tiên phong là khoản đầu tư vốn đơn lẻ, không thể lặp lại, trải rộng trên hàng nghìn GPU suốt nhiều tháng ($3.8 \times 10^{25}\text{ FLOPs}$ cho Llama 3 bản 405B).

<!--en:c7f196dd-->
- **Câu hỏi phân bổ cốt lõi:** Với ngân sách tính toán huấn luyện cố định $C \approx 6 N D$, nên chia $C$ giữa số tham số mô hình $N$ và số token huấn luyện $D$ như thế nào để cực tiểu hóa mất mát kiểm định $\mathcal{L}(N, D)$?

<!--en:6e893d87-->
::: {.slide title="Kiểm kê tham số: các khối (12Ld²) so với bảng embedding (Vd)"}

<!--en:90b25bbf-->
[Hạch toán tham số]{.kicker}

<!--en:4fe3c052-->
Trong một Transformer đặc $L$ khối có độ rộng $d$ với $H_{\text{kv}} = H$ và `SwiGLU` ($d_{\text{ff}} \approx \frac{8}{3}d$), mỗi khối chứa $4d^2$ trọng số chú ý và $8d^2$ trọng số FFN:

<!--en:c85e2d1a-->
- **Từ vựng nhỏ ($V = 256$ byte):** Bảng embedding chỉ chiếm $1.4\%$ trong mô hình $4.79\text{M}$ tham số ($N_{\text{blocks}} = 12.01\,L d^2$).

<!--en:d5514c9c-->
- **Từ vựng BPE lớn ($V = 50{,}257$ trong GPT-2 Small):** Bảng embedding token và vị trí giữ $39.4\text{M}$ ($31.6\%$) trên tổng $124.4\text{M}$ tham số, trong khi 12 khối giữ $85.0\text{M}$ ($12.02\,L d^2$).

<!--en:fd08bfb3-->
::: {.slide title="Lập trình phép kiểm kê tham số"}

<!--en:90b25bbf-2-->
[Hạch toán tham số]{.kicker}

<!--en:445b2c32-->
::: {.slide title="Vì sao huấn luyện tốn sáu FLOP cho mỗi tham số và mỗi token"}

<!--en:65fdc80c-->
[Quy luật C ≈ 6ND]{.kicker}

<!--en:4998f802-->
- Với mỗi phép chiếu tuyến tính $\mathbf{Y} = \mathbf{X}\mathbf{W}$ có $P = d_{\text{in}} d_{\text{out}}$ tham số qua $D$ token:
  $$C \approx \underbrace{2 N D}_{\text{forward}} + \underbrace{4 N D}_{\text{backward}} = 6 N D$$

<!--en:3f5f8bbe-->
- **Truyền xuôi ($2P$ FLOP/token):** $\mathbf{Y} = \mathbf{X}\mathbf{W}$.

<!--en:d3bf5a09-->
- **Truyền ngược ($4P$ FLOP/token):** Gradient kích hoạt $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$ ($2P$) + gradient trọng số $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ ($2P$).

<!--en:80ec9019-->
::: {.slide title="Tính đến các tích vô hướng điểm chú ý"}

<!--en:547e34fe-->
[Số hạng FLOP chú ý]{.kicker}

<!--en:b0e8eced-->
- Bên trong mỗi khối, cơ chế chú ý còn tính $\mathbf{Q}\mathbf{K}^\top$ và $\mathbf{A}\mathbf{V}$ ($4Td$ FLOP truyền xuôi/token so với $24d^2$ FLOP chiếu tuyến tính/token), tạo ra lượng hiệu chỉnh tương đối $T / (6d)$ (hoặc $T / (12d)$ khi bỏ qua ô nhân quả).

<!--en:8416a8ec-->
- **Ngữ cảnh ngắn ($T \ll 6d$):** Chỉ $\approx +8\%$ trong GPT mức byte của chúng ta ($T = 128, d = 256$).

<!--en:5e7f7910-->
- **Điểm giao cắt ngữ cảnh dài ($T \ge 6d$):** Ngang bằng số FLOP chiếu tuyến tính tại $T = 6d = 24{,}576$ token trong Llama 3 8B ($d = 4{,}096$).

<!--en:04d9fdad-->
::: {.slide title="Kiểm chứng C ≈ 6ND bằng bộ đếm phần cứng chính xác" only="pytorch"}

<!--en:f795cc80-->
[Kiểm toán FLOP thực nghiệm]{.kicker}

<!--en:6eebfcbf-->
Đo một bước truyền xuôi + truyền ngược đầy đủ của `gpt(256, act='gelu')` trên batch $(64, 128)$ ($D_{\text{step}} = 8{,}192$ token) bằng `FlopCounterMode` xác nhận công thức giải tích:

<!--en:447e8b6d-->
Số đếm FLOP nhân ma trận chính xác đạt **$1.082 \times 6 N D$**, khớp với $1 + \frac{4 L T d}{2 N} = 1.082$ tới ba chữ số thập phân, và tỷ số truyền ngược trên truyền xuôi là **$\mathbf{2.00}$** ($4 N D$ so với $2 N D$).

<!--en:1bfbea00-->
::: {.slide title="Kiểm chứng C ≈ 6ND bằng bộ đếm phần cứng chính xác" only="jax"}

<!--en:f795cc80-2-->
[Kiểm toán FLOP thực nghiệm]{.kicker}

<!--en:83d14f1a-->
Đo một bước truyền xuôi + truyền ngược đầy đủ của `gpt(256, act='gelu')` trên batch $(64, 128)$ ($D_{\text{step}} = 8{,}192$ token) bằng `cost_analysis()` HLO của bước đã biên dịch xác nhận công thức giải tích:

<!--en:518ebe35-->
Phân tích chi phí HLO báo cáo **$1.116 \times 6 N D$** và tỷ số truyền ngược trên truyền xuôi là **$2.06$**, cao hơn vài phần trăm so với dự đoán nhân ma trận $1 + \frac{4 L T d}{2 N} = 1.082$ và tỷ số $2$ ($4 N D$ so với $2 N D$).

<!--en:25750c16-->
::: {.slide title="Nghiên cứu mở rộng quy mô thực nghiệm 15 mô hình trên WikiText-103"}

<!--en:e531ac0c-->
[Thiết kế lưới mở rộng]{.kicker}

<!--en:43d4b08f-->
Để trực tiếp quan sát các quy luật mở rộng mạng nơ-ron, ta huấn luyện một lưới $5 \times 3$ gồm **15 mô hình GPT mức byte** trải rộng $43\times$ về tham số ngoài bảng embedding $N$ và ba ngân sách dữ liệu $D$:

<!--en:7e8a068b-->
| Trục thực nghiệm | Giá trị trong lưới 15 lượt chạy | Phạm vi và mục đích |

<!--en:bdfc8c0d-->
| **5 kích thước khung chính `(d, L, H)`** | `(96, 3, 4)`, `(128, 3, 4)`, `(192, 4, 6)`, `(256, 6, 8)`, `(384, 8, 8)` | $N \in [0.33\text{M},\; 14.16\text{M}]$ tham số ngoài bảng embedding (dải rộng $43\times$) |

<!--en:b44b3ffd-->
| **3 ngân sách số bước ($s$ bước)** | $500$, $1{,}000$, $2{,}000$ bước ($8{,}192$ byte/bước) | $D \in \{4.1\text{M},\; 8.2\text{M},\; 16.4\text{M}\}$ byte ($\le 6\%$ kho ngữ liệu $270\text{M}$) |

<!--en:0844045d-->
| **Tốc độ học đỉnh co theo độ rộng** | $\eta_{\max}(d) = 2 \times 10^{-3} \cdot (256 / d)$ | Tốc độ học AdamW tối ưu tỷ lệ nghịch với độ rộng $d$ |

<!--en:d94ec85a-->
| **Chân trời cosin khớp độ dài** | Khởi động $\max(100, s/10)$, cosin giảm về $0$ tại bước $s$ | Mọi lượt chạy đều được đánh giá ở cuối lịch trình ủ riêng của nó |

<!--en:c95a1b47-->
::: {.slide title="Cạm bẫy: chân trời cố định làm sai lệch số mũ mở rộng"}

<!--en:80b628f4-->
[Cạm bẫy phương pháp luận thực nghiệm]{.kicker}

<!--en:2db1feaa-->
- **Hiệu chỉnh của Hoffmann và cộng sự (2022) đối với Kaplan và cộng sự (2020):** Trong một lịch trình cosin $2{,}000$ bước duy nhất, tốc độ học ở bước $500$ vẫn còn gần mức đỉnh ($\eta_{500} \approx 0.9\,\eta_{\max}$).

<!--en:46964393-->
- **Độ chệch hệ thống ở ngân sách nhỏ:** Đọc các checkpoint trung gian của một lịch trình chưa giảm nhiệt sẽ thổi phồng giả tạo mất mát của các lượt chạy ngắn, khiến việc thêm token $D$ trông kém giá trị hơn thêm tham số $N$.

<!--en:9b405c36-->
::: {.slide title="Kết quả lưới: lợi suất giảm dần khi chỉ tăng N"}

<!--en:3819a9f6-->
[Mặt mở rộng quy mô thực nghiệm]{.kicker}

<!--en:96a546c8-->
- **Tăng $N$ khi cố định số token $D$:** Tăng gấp ba kích thước mô hình từ $0.59\text{M} \to 1.77\text{M}$ giúp giảm mất mát $0.05\text{--}0.09\text{ nats}$, trong khi tăng gấp ba từ $4.72\text{M} \to 14.16\text{M}$ chỉ thu được $0.02\text{--}0.04\text{ nats}$ vì $500\text{--}2{,}000$ bước khiến mô hình $14.16\text{M}$ bị đói dữ liệu.

<!--en:c6ff6572-->
- **Tăng $D$ khi cố định kích thước $N$:** Tăng gấp bốn lượng token ($4.1\text{M} \to 16.4\text{M}$) làm giảm mất mát kiểm định **$0.20\text{--}0.27\text{ nats}$** ở mọi kích thước mô hình.

<!--en:dc0bfcc0-->
::: {.slide title="Đánh đổi IsoFLOP: mô hình nhỏ hơn được huấn luyện lâu hơn sẽ thắng"}

<!--en:cc89a756-->
[Đường biên tính toán Pareto]{.kicker}

<!--en:4a2a1b2c-->
- **Vẽ toàn bộ 15 lượt chạy theo tổng số FLOP $C = 6 N D$:** Tại những vùng mà đường cong của các kích thước mô hình khác nhau chồng lên nhau về lượng tính toán $C$, **mô hình nhỏ hơn được huấn luyện trên nhiều token hơn** luôn đạt mất mát kiểm định thấp hơn.

<!--en:e41fb840-->
- **So sánh IsoFLOP cụ thể:**
  - $N = 14.16\text{M}$ trên $D = 4.1\text{M}$ ($C = 3.5 \times 10^{14}$): **$1.42\text{ nats}$**
  - $N = 4.72\text{M}$ trên $D = 8.2\text{M}$ ($C = 2.3 \times 10^{14}$): **$1.34\text{ nats}$**
  - $N = 1.77\text{M}$ trên $D = 16.4\text{M}$ ($C = 1.7 \times 10^{14}$): **$1.29\text{ nats}$** (mất mát thấp nhất chỉ với *một nửa* số FLOP).

<!--en:aa7ee6b2-->
::: {.slide title="Quy luật mở rộng tham số hóa Chinchilla"}

<!--en:ad7f80de-->
[Mặt mất mát tham số hóa]{.kicker}

<!--en:87174072-->
- Hoffmann và cộng sự (2022) phân rã mất mát kiểm định $\mathcal{L}(N, D)$ thành ba số hạng cộng tính:
  $$\mathcal{L}(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

<!--en:d00ebf57-->
- **Sàn entropy ($L_\infty \approx 1.7\text{--}1.8$):** Entropy bất khả quy của ngôn ngữ tự nhiên.

<!--en:c0b133b6-->
- **Dung lượng mô hình ($A / N^\alpha$) và mẫu dữ liệu ($B / D^\beta$):** Các số hạng phạt hàm lũy thừa với $\alpha \approx 0.35, \beta \approx 0.37$.

<!--en:65d4d0d7-->
::: {.slide title="Thiết lập tỷ lệ phân chia tối ưu tính toán N*(C) và D*(C)"}

<!--en:96ee8bde-->
[Tối ưu hóa có ràng buộc]{.kicker}

<!--en:6a370cef-->
Để cực tiểu hóa $\mathcal{L}(N, D)$ dưới ngân sách tính toán cố định $C = 6 N D$, thay $D = C / (6N)$ vào $\mathcal{L}(N, C/(6N))$ và cho đạo hàm theo $N$ bằng không:

<!--en:73fcc85d-->
- **Cân bằng lợi suất biên ($\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$):** Tại điểm tối ưu tính toán, số hạng phạt do mô hình hữu hạn và số hạng phạt do dữ liệu hữu hạn co lại với tốc độ tương xứng:
  $$N^*(C) = G\left(\frac{C}{6}\right)^a, \qquad D^*(C) = G^{-1}\left(\frac{C}{6}\right)^b$$
  với $a = \frac{\beta}{\alpha + \beta}$, $b = \frac{\alpha}{\alpha + \beta}$ và $G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$.

<!--en:293c5ae9-->
- **Mở rộng ngang nhau ($a \approx b \approx 0.5$):** Vì $\alpha \approx \beta$, tăng lượng tính toán $C$ lên $100\times$ sẽ mở rộng **cả $N^*$ lẫn $D^*$ lên $\sim 10\times$**.

<!--en:837229fa-->
::: {.slide title="Các đường đồng mức IsoFLOP và quỹ đạo tối ưu tính toán"}

<!--en:9914b045-->
[Trực giác hình học]{.kicker}

<!--en:8e4846b4-->
- **Các đường ngân sách IsoFLOP (nét đứt, hệ số góc $-1$ trên hệ trục log–log):** Những đường có lượng tính toán huấn luyện không đổi $C = 6 N D$.

<!--en:8c24a580-->
- **Sống tối ưu tính toán (đường màu cam, hệ số góc $\approx +1$):** Nối các tiếp điểm $(N^*(C), D^*(C))$ nơi mỗi đường ngân sách tiếp xúc với đường đồng mức mất mát thấp nhất có thể.

<!--en:a3700fa1-->
- **Quy tắc 20 token trên mỗi tham số:** Dọc theo quỹ đạo màu cam, $D^* / N^* \approx 20$ token mỗi tham số (`Chinchilla` 70B trên $1.4\text{T}$ token).

<!--en:bc13df1d-->
::: {.slide title="Các đường đồng mức IsoFLOP và quỹ đạo tối ưu tính toán (tiếp)"}

<!--en:9914b045-2-->
[Trực giác hình học]{.kicker}

<!--en:6c12c439-->
Tính nghiệm đóng tối ưu $N^*(C), D^*(C)$ cho hai bộ hằng số đã công bố tại ngân sách của Chinchilla $C = 5.76 \times 10^{23}$ FLOP:

<!--en:9569ad11-->
::: {.slide title="Dung hòa kết quả của Kaplan (2020) và Chinchilla (2022)"}

<!--en:13b166b0-->
[Vì sao các số mũ dịch chuyển]{.kicker}

<!--en:f3ded24d-->
- **Kaplan và cộng sự (2020):** Tìm ra $N^* \propto C^{0.73}, D^* \propto C^{0.27}$ do đọc mất mát trung gian từ các lịch trình tốc độ học chưa giảm hết và bỏ qua tham số bảng embedding $V d$.

<!--en:019278e0-->
- **Chinchilla (2022) và các nghiên cứu tái lập:** Khớp chân trời suy giảm cosin với từng ngân sách $s$ và hạch toán đầy đủ tham số/FLOP cho kết quả $N^* \propto C^{0.50}, D^* \propto C^{0.50}$ ($D^* / N^* \approx 20$).

<!--en:d0c703e0-->
::: {.slide title="Vì sao các mô hình triển khai thực tế huấn luyện vượt xa tỷ số Chinchilla"}

<!--en:acef1204-->
[Mở rộng quy mô có xét đến suy luận]{.kicker}

<!--en:b34a3f48-->
Hãy quan sát vị trí của các mô hình trọng số mở gần đây so với điểm tối ưu tiền huấn luyện theo Chinchilla của chúng:

<!--en:4f730c05-->
- **Chinchilla chỉ tối ưu hóa chi phí tiền huấn luyện ($6 N D$):** Quy luật này gán **chi phí bằng không** cho số FLOP suy luận ($2 N$ trên mỗi token sinh ra) và lượng VRAM tiêu tốn để phục vụ mô hình sau khi phát hành.

<!--en:f49b6d65-->
- **Đường đồng mức mất mát rất thoải quanh điểm tối ưu:** Huấn luyện `Llama 3 8B` trên $15\text{T}$ token ($1{,}875\text{ tokens/param}$, bằng $0.10\times$ kích thước tối ưu Chinchilla cho ngân sách đó) chỉ chịu thiệt $+0.054\text{ nats}$ so với mô hình $\sim 80\text{B}$ tối ưu Chinchilla nhưng giúp **mọi token suy luận rẻ hơn $\sim 10\times$** khi sinh.

<!--en:8f110e0c-->
::: {.slide title="Tính toán trọn vòng đời: cân bằng giữa tiền huấn luyện và phục vụ"}

<!--en:ffcf5006-->
[Tổng chi phí sở hữu]{.kicker}

<!--en:dc1a06a2-->
- Tổng lượng tính toán trọn vòng đời qua $D$ token huấn luyện và $D_{\text{inf}}$ token suy luận sinh ra là:
  $$C_{\mathrm{lifetime}}(N, D) = 6 N D + 2 N D_{\mathrm{inf}}$$

<!--en:f82da7cc-->
- **Ngưỡng hoàn vốn của Llama 3 8B ($D = 15\text{T}$) so với mô hình Chinchilla 34B có cùng mức mất mát:** Phần $5.9 \times 10^{23}$ FLOP huấn luyện bỏ ra thêm ban đầu tiết kiệm được $5.2 \times 10^{10}\text{ FLOPs}$ trên mỗi token sinh ra, hoàn vốn sau **$D_{\text{inf}} \approx 11.3\text{T}$ token suy luận**.

<!--en:3fd13d7a-->
::: {.slide title="Kiểm tra khái niệm: hạch toán FLOP và phân bổ ngân sách"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:025f4585-->
Hãy kiểm tra mức độ nắm vững các quy luật mở rộng quy mô qua ba phép tính:

<!--en:684dcdda-->
1. **Lượng tính toán và hiệu chỉnh chú ý của GPT-2 Small:** GPT-2 Small có tổng cộng $N = 124\text{M}$ tham số ($d = 768$) và được huấn luyện trên khoảng $D = 10\text{B}$ token ở độ dài ngữ cảnh $T = 1{,}024$. Hãy ước lượng số FLOP huấn luyện $6ND$ và lượng hiệu chỉnh điểm chú ý tương đối $T / (6d)$.

<!--en:26099519-->
2. **Mở rộng ngân sách tính toán lên 100×:** Nếu một phòng thí nghiệm tăng ngân sách tính toán tiền huấn luyện $C$ lên $100\times$ (từ $10^{23}$ lên $10^{25}\text{ FLOPs}$), họ cần nhân số tham số mô hình $N^*$ và số token huấn luyện $D^*$ lên bao nhiêu lần để duy trì trên quỹ đạo tối ưu tính toán Chinchilla ($a \approx b \approx 0.5$)?

<!--en:86abd34e-->
3. **Lưu điểm kiểm tra kích hoạt ($8ND$):** Kỹ thuật lưu điểm kiểm tra kích hoạt toàn bộ ở mức khối tính lại lượt truyền xuôi ($2ND$) một lần trong quá trình lan truyền ngược ($4ND$). Điều này làm thay đổi công thức chi phí huấn luyện trên mỗi token như thế nào?

<!--en:557b98b6-->
**Đáp án:**

<!--en:8f73aac5-->
1. **$C \approx 6 \times (1.24 \times 10^8) \times 10^{10} \approx \mathbf{7.4 \times 10^{18}\text{ FLOPs}}$**, và số hạng chú ý cộng thêm $T / (6d) = 1024 / (6 \times 768) \approx \mathbf{22.2\%}$ lên trên các phép chiếu tuyến tính.

<!--en:59176b1f-->
2. Cả $N^*$ lẫn $D^*$ đều tăng theo hệ số **$100^{0.5} = \mathbf{10\times}$**, giữ bất biến tỷ số $D^* / N^* \approx 20$ token mỗi tham số.

<!--en:055a1c49-->
3. Tổng lượng tính toán huấn luyện tăng thêm $33\%$, từ $C \approx 6 N D$ lên **$C \approx (2 + 2 + 4) N D = \mathbf{8 N D}$**, để đổi lấy bộ nhớ kích hoạt $O(1)$ trên mỗi tầng.

<!--en:e3222d32-->
::: {.slide title="Tóm tắt: quy luật mở rộng tham số, FLOP và Chinchilla"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:8702d295-->
| Quy luật / đại lượng | Công thức | Ý nghĩa thực tiễn và quy tắc kinh nghiệm |

<!--en:e6dac5e6-->
| **Tham số ngoài bảng embedding** | $N \approx 12 L d^2$ ($4 L d^2$ chú ý $+ 8 L d^2$ FFN) | Chính xác tới $<1\%$ cho mô hình đặc; cộng thêm $V d$ cho bảng embedding gắn kết trọng số |

<!--en:a9c049c2-->
| **FLOP huấn luyện** | $C \approx 6 N D \cdot \bigl(1 + \frac{T}{6d}\bigr)$ | $2ND$ truyền xuôi $+ 4ND$ truyền ngược; chú ý chỉ chiếm ưu thế khi $T \gtrsim 6d$ |

<!--en:9d4de3d2-->
| **Mặt mất mát Chinchilla** | $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ | Phân rã cộng tính thành sàn entropy, sai số dung lượng và sai số dữ liệu |

<!--en:02db57ea-->
| **Phân chia tối ưu tính toán** | $N^*(C) \propto C^{\frac{\beta}{\alpha+\beta}} \approx C^{0.5},\; D^*(C) \propto C^{0.5}$ | Mở rộng $N$ và $D$ ngang nhau theo $\sqrt{C}$; duy trì $D^* / N^* \approx 20\text{ tokens/param}$ |

<!--en:93494dbf-->
| **Dịch chuyển tối ưu suy luận** | Cực tiểu hóa $6 N D + 2 N D_{\text{inf}}$ dọc $\mathcal{L}(N,D)=\mathcal{L}_0$ | Huấn luyện mô hình nhỏ hơn tới $200\text{--}2{,}000\text{ tokens/param}$ để cắt giảm chi phí phục vụ |
