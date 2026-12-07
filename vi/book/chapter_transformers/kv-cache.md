<!--en:4ebbe344-->
# Bộ nhớ đệm KV và các kỹ thuật thu gọn bộ đệm

<!--en:a53c9ef7-->
Hãy quan sát kỹ những gì `GPT.generate` (:numref:`subsec_gpt-sampling`) thực hiện tại bước giải mã thứ $t$: để lấy mẫu token $t+1$, hàm chạy trọn một lượt truyền xuôi qua toàn bộ tiền tố $x_{1:t}$ dài $t$ token, chỉ đọc duy nhất vector logit cuối cùng $\mathbf{z}_t \in \mathbb{R}^V$, nối thêm $x_{t+1}$, rồi sang bước $t+1$ lại đưa cả chuỗi $x_{1:t+1}$ đi qua toàn bộ $L$ khối thêm một lần nữa từ đầu. Vì chú ý nhân quả có cấu trúc tam giác dưới, biểu diễn tại vị trí $s \le t$ ở mọi tầng chỉ phụ thuộc vào các token $1, \dots, s$, nên việc tính lại các khóa và giá trị ở những vị trí $1, \dots, t-1$ tại bước $t$ chỉ tái tạo lại đúng chính các tensor đã tính xong từ bước $t-1$. Qua $T$ token được sinh ra, sự tính toán lại dư thừa này đẩy tới $O(T^2)$ lượt token đi qua các ma trận trọng số trong khi thực chất chỉ cần đúng $T$ lượt.

<!--en:c3194b5d-->
Lưu giữ các khóa và giá trị trong quá khứ vào một **bộ nhớ đệm khóa–giá trị (KV)** (:numref:`fig_kv-cache`) sẽ xóa bỏ hoàn toàn sự dư thừa đó: tại bước $t$, mỗi tầng chỉ chiếu duy nhất một token mới $x_t$ thành $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$, ghi $(\mathbf{k}_t, \mathbf{v}_t)$ vào ô thứ $t$ của vùng đệm đã cấp phát sẵn, rồi cho $\mathbf{q}_t$ chú ý lên tiền tố đã lưu đệm $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$.

<!--en:1062e509-->
Thế nhưng việc loại bỏ số FLOP dư thừa lại làm lộ diện một nút thắt phần cứng khác: **dung lượng bộ nhớ và băng thông bộ nhớ**. Trong quá trình giải mã từng token đơn lẻ, mỗi token sinh ra đều buộc phải luân chuyển cả bộ trọng số mô hình lẫn toàn bộ bộ nhớ đệm KV từ bộ nhớ GPU (HBM) chỉ để thực hiện vài phép nhân ma trận–vector. Ở ngữ cảnh dài hoặc kích thước batch lớn, bộ nhớ đệm KV phình lên tới hàng chục gigabyte và đóng trần thông lượng giải mã. Nửa đầu của mục này xây dựng lượt truyền xuôi có lưu đệm và phân tích ba chế độ **điền trước**, **giải mã** cùng **gom batch** trên mô hình roofline phần cứng. Nửa sau (:numref:`sec_kv-cache-reduction`) nén bộ nhớ đệm KV dọc theo cả ba chiều của nó: số lượng đầu chú ý (**GQA/MQA**), độ rộng kênh (**phép chiếu khóa–giá trị hạng thấp**) và độ dài chuỗi (**cửa sổ trượt kèm điểm hút chú ý**).

<!--en:f6154d1c-->
## Từ tính toán lại sang lưu bộ nhớ đệm

<!--en:27b3595e-->
![Một bước giải mã tại vị trí $t$. Lối sinh ngây thơ tính lại mọi hàng khóa, giá trị và điểm chú ý của toàn bộ tiền tố rồi rốt cuộc chỉ dùng mỗi hàng cuối cùng. Khi có bộ nhớ đệm KV, các khóa và giá trị quá khứ được đọc từ bộ nhớ, còn bước hiện tại chỉ tính đúng một khóa, một giá trị và một hàng điểm chú ý mới.](../img/mdl-transformers-kv-cache.svg)

<!--en:91a2b96a-->
### Lượt truyền xuôi có lưu đệm

<!--en:f1eb1560-->
Vì sao tại mỗi khối ta lại lưu đệm các khóa và giá trị $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ thay vì lưu truy vấn $\mathbf{Q}_{1:t}$ hay trạng thái phần dư $\mathbf{H}_{1:t}$? Dưới mặt nạ nhân quả, truy vấn $\mathbf{q}_s$ ($s < t$) chỉ được dùng đúng lúc phát ra token $s+1$ và không bao giờ được tham chiếu lại nữa. Đồng thời, việc lưu đệm trực tiếp các khóa $\mathbf{k}_s$ *sau khi quay RoPE* cùng các giá trị $\mathbf{v}_s$ (mỗi tensor có kích thước $(B, H_{\textrm{kv}}, 1, d_h)$) giúp các token quá khứ không bao giờ phải chiếu lại qua $\mathbf{W}_k, \mathbf{W}_v$ hay quay lại bằng RoPE.

<!--en:d56be464-->
`init_cache` cấp phát trước các vùng đệm khóa và giá trị chứa toàn số không `ks, vs` có kích thước $(B, H_{\textrm{kv}}, T_{\max}, d_h)$ cho từng khối trong số $L$ khối. :numref:`fig_mdl-transformers-kv-buffer` minh họa một vùng đệm như vậy ở lưng chừng quá trình sinh: các ô đứng trước vị trí $t$ đã được điền dữ liệu, bước hiện tại ghi vào ô $t$, còn các ô phía sau vẫn bằng không và được mặt nạ che khuất.

<!--en:a47f30bc-->
![Vùng đệm lưu trữ của một khối trong bước tính tại vị trí $t$ (xét một chuỗi, một đầu khóa–giá trị). Các ô $0, \dots, t-1$ nắm giữ khóa và giá trị của những bước trước đó. Bước hiện tại ghi $\mathbf{k}_t$ và $\mathbf{v}_t$ vào ô $t$. Các ô đứng sau $t$ vẫn chứa giá trị không và bị mặt nạ che đi, nên truy vấn $t$ chỉ chú ý tới các ô $0, \dots, t$.](../img/mdl-transformers-kv-buffer.svg)

<!--en:718cb812-->
`forward_cached(model, X, ks, vs, t)` xử lý một lát cắt `X` gồm $n$ token mới bắt đầu tại độ lệch vị trí `t` (truyền `offset=t` cho RoPE hoặc lấy chỉ số `pos_emb[t:t+n]`), ghi khóa và giá trị của chúng vào `[:, :, t:t+n, :]`, rồi thực hiện chú ý đối chiếu với `[:, :, :t+n, :]`:

<!--en:b5e297bb-->
Sử dụng `forward_cached`, hàm `generate_cached` chia quá trình sinh văn bản thành hai giai đoạn: (1) **điền trước** (prefill), xử lý toàn bộ prompt dài $T_p$ chỉ trong một lời gọi song song (`t = 0, n = T_p`), và (2) **giải mã** (decode), xử lý từng token mới lấy mẫu ở mỗi bước (`n = 1` tại các độ lệch vị trí `t = T_p, T_p+1, ...`):

<!--en:3cc1ed95-->
### Kiểm tra tính tương đương chính xác

<!--en:55fda0b8-->
Trước khi bấm giờ `generate_cached`, ta kiểm chứng rằng việc điền trước một prompt rồi bước tiếp từng token một qua bộ nhớ đệm sinh ra **các logit giống hệt** (tới ngưỡng làm tròn dấu phẩy động $\sim 10^{-6}$) so với khi chạy `model(X)` một lần trên toàn bộ chuỗi, cho cả hai chế độ `pos='rope'` lẫn `pos='learned'`:

<!--en:a5cbd2bb-->
Bây giờ ta khởi tạo một mạng `GPT` 3 khối dưới cả hai kiểu embedding vị trí quay (`pos='rope'`) và vị trí tuyệt đối học được (`pos='learned'`), điền trước $16$ token đầu tiên của một chuỗi dài $48$ token trong một lời gọi, bước lần lượt qua $32$ vị trí còn lại từng token một, rồi đo độ sai lệch tuyệt đối cực đại so với lượt truyền xuôi toàn chuỗi không dùng đệm `model(x)`:

<!--en:5be1fa40-->
### Đo mức tăng tốc từ bậc hai xuống tuyến tính

<!--en:ec74c8d8-->
Trên một mô hình 12 tầng có kích thước ngang GPT-2 ($d = 768, H = 12, L = 12$), so sánh thời gian thực của một lượt truyền xuôi không lưu đệm qua $n$ token (`time_forward`, thao tác mà giải mã ngây thơ lặp lại ở *mọi* bước) với một bước giải mã có lưu đệm tại độ dài ngữ cảnh $n$ (`time_decode`) chỉ rõ vì sao bộ nhớ đệm là bắt buộc khi sinh văn bản ngữ cảnh dài:

<!--en:5833f957-->
Tiếp theo, ta định nghĩa hai hàm bấm giờ trợ giúp bằng `d2l.Benchmark`: `time_forward(model, n)` đo một lượt truyền xuôi toàn tiền tố đã biên dịch trên $n$ token, còn `time_decode(model, batch_size, n)` lấy trung bình độ trễ thời gian thực của $32$ bước giải mã đơn token có lưu đệm bắt đầu từ độ dài ngữ cảnh $n$:

<!--en:e5763145-->
Quét độ dài ngữ cảnh $n$ qua các lũy thừa của hai từ $256$ lên $4{,}032$ token làm nổi bật sự tương phản giữa mức tăng tuyến tính của mỗi bước không lưu đệm và độ trễ gần như đi ngang của bước giải mã có lưu đệm:

<!--en:4b5ab363-->
Vẽ cả hai đường cong độ trễ trên mỗi token lên hệ trục log–log cho thấy bước ngây thơ có chi phí tăng tỷ lệ thuận với độ dài ngữ cảnh $n$, trong khi bước có lưu đệm gần như nằm phẳng (truy vấn mới vẫn phải tính điểm với toàn bộ $n$ khóa đã lưu đệm, nhưng phần chi phí này có hệ số hằng rất nhỏ):

<!--en:dfc965db-->
Tính gộp trên toàn bộ quá trình sinh đầu-cuối $256$ token mới sau một prompt dài $3{,}584$ token, việc thay thế `model.generate` bằng `model.generate_cached` mang lại mức tăng tốc thời gian thực vượt hơn một bậc độ lớn:

<!--en:cd91e1c8-->
## Dung lượng bộ nhớ và mô hình roofline phần cứng

<!--en:5f90fd33-->
Đối với một mô hình có $L$ khối, kích thước batch $B$, độ dài chuỗi $n$ và $H_{\textrm{kv}}$ đầu khóa–giá trị có độ rộng $d_h$ lưu ở mức $b$ byte mỗi con số ($b = 4$ với FP32, $2$ với BF16/FP16, $1$ với FP8), mỗi khối lưu giữ hai tensor ($\mathbf{K}$ và $\mathbf{V}$) có kích thước $(B, H_{\textrm{kv}}, n, d_h)$. Do đó tổng dung lượng bộ nhớ đệm KV là

<!--en:f6881c86-->
Tính `kv_cache_bytes` trên mô hình FP32 124M tham số của ta tại $n = 4{,}096$ token xác nhận rằng các vùng đệm được cấp phát khớp chính xác với :eqref:`eq_kv-cache-bytes` ($288\textrm{ MiB}$) và riêng lượng này đã vượt quá một nửa dung lượng $471\textrm{ MiB}$ của bộ trọng số mô hình:

<!--en:a97d9621-->
### Điền trước so với giải mã trên mô hình roofline

<!--en:a6320d44-->
Vì sao một lượt điền trước 2048 token lại chỉ tốn thời gian mỗi lời gọi cùng cỡ bậc độ lớn với khoảng mười lăm bước giải mã đơn token? **Mô hình roofline** (:numref:`fig_kv-cache-roofline`) giải thích sự khác biệt này thông qua **cường độ số học** (số FLOP thực hiện trên mỗi byte truyền qua lại giữa HBM và các khối tính toán):

<!--en:765b16fe-->
- **Điền trước ($n = 2048$ token song song, giới hạn bởi tính toán):** Mỗi ma trận trọng số $\mathbf{W}$ chỉ đọc từ HBM một lần rồi đem nhân với $B n$ vector token ($2 B n N_{\textrm{params}}$ FLOP trên $b_w N_{\textrm{params}}$ byte trọng số), đạt cường độ số học $\sim 2 B n / b_w \gg 80\textrm{ FLOPs/byte}$ – vượt xa điểm gờ của GPU và làm bão hòa các nhân tensor.

<!--en:40694422-->
- **Giải mã đơn luồng ($B = 1, n = 1$ token mỗi bước, giới hạn bởi băng thông bộ nhớ):** Mỗi bước chỉ thực hiện $2 N_{\textrm{params}}$ FLOP nhân ma trận–vector nhưng vẫn phải luân chuyển **toàn bộ** $b_w N_{\textrm{params}}$ byte trọng số cộng thêm $M_{\textrm{KV}}(n, 1)$ byte bộ nhớ đệm từ HBM, khiến cường độ số học chỉ đạt $\le 2 / b_w \approx 0.5\textrm{ FLOPs/byte}$ (ở FP32, hoặc $1.0\textrm{ FLOP/byte}$ ở BF16) – thấp hơn mái tính toán tới hơn $100\times$.

<!--en:4c39b888-->
![Đường mái nhà fp32 của RTX 4090. Thông lượng đạt được bằng giá trị nhỏ hơn giữa mái tính toán (khoảng 83 TFLOP/s) và tích của cường độ số học với băng thông bộ nhớ (khoảng 1 TB/s); hai đường gặp nhau tại điểm gờ khoảng 82 FLOP trên mỗi byte. Một bước giải mã của mô hình cỡ GPT-2 tại ngữ cảnh 2048 token chỉ thực hiện 0.38 FLOP trên mỗi byte nên nằm tít phía dưới sườn dốc băng thông; ngược lại một lượt điền trước 2048 token đạt cường độ khoảng 780 khi chỉ tính trọng số và bộ đệm nên nằm ngay dưới mái tính toán.](../img/mdl-transformers-roofline.svg)

<!--en:dcb9f087-->
Đối chiếu thông lượng token và cường độ số học thu được với ngân sách băng thông HBM $1\textrm{ TB/s}$ giải thích rõ vì sao giải mã đơn luồng nằm sát trần băng thông bộ nhớ trong khi lượt điền trước $2{,}048$ token đạt thông lượng cao hơn tới trên $100\times$:

<!--en:c463d52e-->
### Giải mã theo batch

<!--en:684fbc1b-->
Vì một bước giải mã đơn luồng ($B = 1$) dành phần lớn thời gian để luân chuyển các byte trọng số của mô hình $M_{\textrm{weights}} = b_w N_{\textrm{params}}$ từ HBM, việc giải mã đồng thời một batch gồm $B$ chuỗi giúp tái sử dụng mỗi lượt đọc trọng số cho cả $B$ token trong khi chỉ phải đọc riêng $B$ bộ nhớ đệm KV phân biệt ($B \, M_{\textrm{KV}}(n, 1)$ byte). Ở mức băng thông bộ nhớ $\mathcal{B}_{\textrm{HBM}}$ (byte/s), thông lượng giải mã bị giới hạn bởi băng thông (tính bằng token/s) là

<!--en:d03e0ba6-->
Ở các kích thước batch nhỏ ($B \, M_{\textrm{KV}} \ll M_{\textrm{weights}}$), thông lượng tăng gần như tuyến tính theo $B$ ("gom batch miễn phí"); khi $B$ hoặc $n$ lớn dần ($B \, M_{\textrm{KV}} \gg M_{\textrm{weights}}$), lưu lượng đọc bộ nhớ đệm KV vươn lên chi phối đường truyền HBM và thông lượng bão hòa tại **trần băng thông KV** $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$:

<!--en:26ac2e35-->
## Thu gọn bộ nhớ đệm KV

<!--en:aee8b43c-->
Vì cả dung lượng bộ nhớ (:eqref:`eq_kv-cache-bytes`) lẫn trần thông lượng giải mã theo batch lớn (:eqref:`eq_kv-cache-batch-throughput`) đều bị chi phối bởi kích thước bộ nhớ đệm trên mỗi chuỗi $M_{\textrm{KV}}(n, 1) = 2 b L n H_{\textrm{kv}} d_h$, các kiến trúc Transformer hiện đại nén tích $n \cdot H_{\textrm{kv}} \cdot d_h$ theo ba trục trực giao:

<!--en:e2d3d42e-->
1. **Ít đầu khóa–giá trị hơn ($H_{\textrm{kv}} < H$):** Chú ý truy vấn theo nhóm (GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` và chú ý đa truy vấn (MQA) :cite:`Shazeer.2019` chia sẻ mỗi đầu khóa–giá trị cho $G = H / H_{\textrm{kv}}$ đầu truy vấn (:numref:`fig_gqa`).

<!--en:7db8b26d-->
2. **Biểu diễn trên mỗi token hẹp hơn ($2 H_{\textrm{kv}} d_h \to r$):** Các phép chiếu khóa–giá trị hạng thấp và chú ý tiềm ẩn đa đầu (MLA) :cite:`Liu.Feng.Xue.ea.2024` nén khóa và giá trị của mọi đầu thành một vector tiềm ẩn số chiều thấp (:numref:`subsec_kv-cache-low-rank`).

<!--en:16b2dd8a-->
3. **Ngữ cảnh lưu đệm ngắn hơn ($n \to w + s$):** Chú ý cửa sổ trượt loại bỏ các token cũ hơn cửa sổ $w$, đồng thời giữ lại $s \ge 1$ token **điểm hút chú ý** ban đầu :cite:`Xiao.Tian.Chen.ea.2024` để mẫu số softmax duy trì tính ổn định (:numref:`subsec_kv-cache-sinks`).

<!--en:42bbda8c-->
![Các đầu truy vấn và những đầu khóa–giá trị mà chúng đọc. Chú ý đa đầu cấp cho mỗi đầu truy vấn một đầu khóa–giá trị riêng; chú ý truy vấn theo nhóm chia sẻ một đầu cho mỗi nhóm đầu truy vấn; chú ý đa truy vấn chia sẻ một đầu duy nhất cho tất cả. Bộ nhớ đệm tăng tỷ lệ với số lượng đầu khóa–giá trị.](../img/mdl-transformers-gqa.svg)

<!--en:3ba8b913-->
### Trục 1: chú ý truy vấn theo nhóm và huấn luyện nâng cấp từ checkpoint

<!--en:098f4fcb-->
Lớp `CausalAttention` của chúng ta (:numref:`sec_gpt`) đã nhận tham số `num_kv_heads`: đặt $H_{\textrm{kv}} = H / G$ sẽ thu nhỏ $\mathbf{W}_{qkv}$ và cắt giảm $M_{\textrm{KV}}$ đi $G = H / H_{\textrm{kv}}$ lần. Hơn nữa, :citet:`Ainslie.Lee-Thorp.Jong.ea.2023` đã chỉ ra rằng một checkpoint đa đầu có sẵn ($H_{\textrm{kv}} = H$) có thể được chuyển đổi sang mô hình GQA hoặc MQA bằng cách **gộp trung bình** từng nhóm $G$ đầu chiếu khóa và giá trị (`pool_heads`) rồi **huấn luyện nâng cấp** với một phần nhỏ ($\sim 5\text{--}10\%$) ngân sách huấn luyện ban đầu.

<!--en:e5952525-->
Chúng ta so sánh việc huấn luyện từ đầu mô hình `GPT` mức byte 6 khối ($H = 8$) trong 1000 bước tại $H_{\textrm{kv}} \in \{8, 2\}$ (và tại $H_{\textrm{kv}} = 2$ chỉ trong 50 bước) với việc chuyển đổi checkpoint $H_{\textrm{kv}} = 8$ đã huấn luyện xuống $H_{\textrm{kv}} = 2$ bằng cách gộp trung bình và bằng cách giữ lại đầu thứ nhất của mỗi nhóm, cả ở chế độ zero-shot (0 bước) lẫn sau 50 và 100 bước ($10\%$) huấn luyện nâng cấp, qua hai lần chạy:

<!--en:d61a3099-->
Bây giờ chúng ta huấn luyện `GPT` mức byte 6 khối trên `WikiText103` tại $H_{\textrm{kv}} \in \{8, 2\}$ và đánh giá `pool_heads` với cả hai cách gộp đầu `'mean'` và `'first'` tại $0$, $50$ và $100$ bước huấn luyện nâng cấp:

<!--en:8a3f1ad0-->
Việc chia sẻ khóa và giá trị cho 4 đầu truy vấn ($H_{\textrm{kv}} = 2$, giúp bộ nhớ đệm KV nhỏ hơn $4\times$) không làm giảm chất lượng đáng kể khi huấn luyện từ đầu (1.34–1.35 so với 1.34 nat/byte). Gộp đầu khởi điểm ở mức gần 2.8 nat/byte, và 100 bước huấn luyện nâng cấp đưa mô hình gộp trung bình về khoảng 1.47, phục hồi xấp xỉ 90% quãng chênh lệch, trong khi huấn luyện 50 bước từ đầu chỉ đạt khoảng 2.7 và cách giữ lại đầu thứ nhất của mỗi nhóm vẫn kém hơn gộp trung bình sau khi huấn luyện nâng cấp.

<!--en:5303cab8-->
### Trục 2: phép chiếu khóa–giá trị hạng thấp

<!--en:34edc0b3-->
Thay vì giảm số lượng đầu $H_{\textrm{kv}}$, liệu ta có thể nén vector ghép nối khóa–giá trị $2 d$ chiều $[\mathbf{k}_t; \mathbf{v}_t] \in \mathbb{R}^{2d}$ của mỗi token tại tầng $i$ vào một không gian con hạng $r$ ($r \ll 2d$) không? Chúng ta kiểm nghiệm trực tiếp ý tưởng này trên **GPT-2 Small** tiền huấn luyện (`124M`, với $d = 768$ và $2d = 1536$) trên một đoạn văn gồm $T = 1024$ token của cuốn The Time Machine:

<!--en:b25809ca-->
Để chặn bắt và biến đổi các khóa cùng giá trị bên trong mọi tầng mà không cần viết lại `GPT`, ta định nghĩa `forward_blocks(model, X, attn_fn)` nhằm ủy quyền phép chú ý của khối $i$ cho hàm gọi lại `attn_fn(q, k, v, i)`, đồng thời kiểm chứng rằng chú ý nhân quả tiêu chuẩn khớp với `gpt2(x)` trong phạm vi $10^{-5}$ và thiết lập mức cơ sở `tail_loss` trên các vị trí $512 \dots 1023$:

<!--en:4138db14-->
Sử dụng 1024 token tiếp theo của cuốn sách (`calib`) để khớp một cơ sở PCA/SVD thực nghiệm $\mathbf{U}_i \in \mathbb{R}^{2d \times r}$ cho các hàng khóa–giá trị ghép nối của từng tầng (`fit_bases`) rồi chiếu khóa và giá trị của đoạn văn đánh giá `x` lên $r \in \{512, 256, 128\}$ hướng hàng đầu (`projected`), ta đo được mức độ khả nén của bộ nhớ đệm KV trong GPT-2 ngay cả khi không huấn luyện lại:

<!--en:5e43661f-->
Vì mỗi khối tính $2d$ khóa và giá trị từ một đầu vào $d$ chiều bằng một ma trận và một hệ số điều chỉnh, chúng nằm trong một không gian con affine chỉ có $d = 768$ chiều, tương ứng với phần "of 768" trong kết quả in ra. Ngay cả phép chiếu tuyến tính hậu nghiệm cũng nén được các vector KV của GPT-2 đi $6\times$ ($r = 256$ trên $2d = 1536$) mà không gây suy giảm đo được (3.61 so với 3.58 nat), trong khi $r = 128$ làm mất hơn nửa nat; khi nút cổ chai hạng thấp được huấn luyện đầu-cuối như trong **chú ý tiềm ẩn đa đầu (MLA)** của DeepSeek-V2/V3 :cite:`Liu.Feng.Xue.ea.2024`, một vector tiềm ẩn 512 chiều duy nhất thay thế toàn bộ khóa và giá trị của tất cả các đầu với tỷ lệ nén $>16\times$.

<!--en:69f7ea47-->
### Trục 3: cửa sổ trượt và điểm hút chú ý

<!--en:215527fd-->
Trục thứ ba giới hạn độ dài chuỗi $n$ lưu trong bộ nhớ đệm vào một cửa sổ cuốn chiếu gồm $w$ token gần nhất (:numref:`sec_windowed-linear-attention`). Tuy nhiên, nếu áp dụng cửa sổ trượt thuần túy ($w = 256$) cho GPT-2 tiền huấn luyện trên một đoạn văn dài 1024 token, entropy chéo trên các token phần đuôi ($t \ge 512$) tăng vọt từ $\sim 3.6$ nat lên hơn $8$ nat.

<!--en:b58bef88-->
Để hiểu nguyên nhân, `sink_mass` đo xác suất chú ý trung bình mà các truy vấn tại những vị trí $t \ge 64$ gán cho **token 0** (token đầu tiên của chuỗi) trong từng tầng của 12 tầng GPT-2:

<!--en:9cb64c07-->
Ở các tầng giữa và tầng trên của GPT-2, các truy vấn dồn **30% đến gần 60% toàn bộ trọng số chú ý vào token 0**, bất kể từ nào nằm ở vị trí 0. Vì tổng các xác suất softmax phải bằng $1$, các đầu chú ý sử dụng (các) token đầu tiên – những vị trí duy nhất hiển thị với *mọi* truy vấn nhân quả – làm **điểm hút chú ý** mặc định :cite:`Xiao.Tian.Chen.ea.2024` khi không có token cục bộ nào khớp. Một khi cửa sổ trượt thuần túy trượt qua khỏi vị trí 0 ($t \ge w$), việc loại bỏ token 0 khỏi mẫu số softmax buộc $30\text{--}60\%$ khối lượng xác suất đó phải dồn sang các token còn lại trong cửa sổ và làm xáo trộn luồng phần dư.

<!--en:b46ea181-->
Chỉ cần giữ cố định $s \in \{1, 4\}$ token điểm hút ban đầu ở đầu bộ nhớ đệm bên cạnh $w = 256$ token gần nhất (tổng cộng $w + s$ token lưu đệm) là mất mát kiểm định của GPT-2 được khôi phục gần như hoàn toàn về mức cơ sở toàn ngữ cảnh:

<!--en:4304831a-->
## So sánh các phương pháp giảm bộ nhớ đệm

<!--en:434460fc-->
:Tóm tắt các cơ chế giảm bộ nhớ đệm KV theo ba thừa số của $M_{\textrm{KV}} = 2 b B L n H_{\textrm{kv}} d_h$.

<!--en:7fa37808-->
| Phương pháp | Thừa số được giảm | Số phần tử lưu trên mỗi chuỗi | Có cần huấn luyện? |

<!--en:726b8869-->
| **Chia sẻ đầu KV (GQA, MQA)** :cite:`Shazeer.2019,Ainslie.Lee-Thorp.Jong.ea.2023` | Số đầu $H_{\textrm{kv}} < H$ | $2 L n H_{\textrm{kv}} d_h$ | Có: huấn luyện từ đầu hoặc huấn luyện nâng cấp ($\sim 5\text{--}10\%$) |

<!--en:68887846-->
| **Tiềm ẩn hạng thấp (MLA)** :cite:`Liu.Feng.Xue.ea.2024` | Độ rộng $2 H_{\textrm{kv}} d_h \to r$ | $\approx L n r$ (cộng một khóa quay nhỏ) | Có với MLA; cơ sở SVD hậu nghiệm hiệu quả tới $\sim 6\times$ |

<!--en:54c1e51d-->
| **Cửa sổ trượt kèm điểm hút** :cite:`Xiao.Tian.Chen.ea.2024` | Độ dài $n \to w + s$ | $2 L (w + s) H_{\textrm{kv}} d_h$ | Hoạt động zero-shot trên mô hình tiền huấn luyện khi $s \ge 1$ |

<!--en:30ac03ff-->
## Tóm tắt

<!--en:6614a6e0-->
**Lưu đệm KV** lưu trữ khóa và giá trị sau RoPE của các token trước đó để mỗi bước giải mã chỉ chiếu duy nhất một token mới (`n = 1`), qua đó giảm khối lượng phép chiếu trên $T$ token sinh ra từ $O(T^2)$ xuống $O(T)$ lần tính token (và giảm việc tính điểm chú ý từ $O(T^3)$ xuống $O(T^2)$) mà vẫn cho ra các logit hoàn toàn giống hệt. Trên mô hình roofline phần cứng (:numref:`fig_kv-cache-roofline`), quá trình phục vụ tách thành giai đoạn **điền trước** bị giới hạn bởi tính toán ($n = T_p$ token của prompt được xử lý song song với cường độ số học cao) và giai đoạn **giải mã** bị giới hạn bởi băng thông bộ nhớ ($n = 1$ token mỗi bước với cường độ số học thấp). **Giải mã theo batch** khấu hao lượt đọc trọng số trên $B$ chuỗi đồng thời (:eqref:`eq_kv-cache-batch-throughput`), giúp thông lượng tăng tuyến tính theo $B$ cho tới khi lưu lượng bộ nhớ đệm KV chiếm ưu thế và thông lượng bão hòa tại $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$. Để nâng cả sức chứa lẫn thông lượng ở batch lớn, các kiến trúc hiện đại nén $M_{\textrm{KV}} = 2 b L n H_{\textrm{kv}} d_h$ (:eqref:`eq_kv-cache-bytes`) theo ba trục trực giao (:numref:`tab_kv-cache-reduction`): số lượng đầu (**GQA/MQA**), độ rộng kênh (**KV hạng thấp / MLA**) và độ dài chuỗi (**cửa sổ trượt kèm điểm hút chú ý**).

<!--en:2294243a-->
## Bài tập

<!--en:3ef60c5b-->
1. **Bộ nhớ đệm và giới hạn batch của mô hình 70B.** Llama 3.1 70B có $L = 80$ tầng, kích thước ẩn $d = 8192$, $H = 64$ đầu truy vấn ($d_h = 128$) và $H_{\textrm{kv}} = 8$ đầu khóa–giá trị, được lưu ở định dạng BF16 ($b = 2$ byte).
   1. Hãy dùng :eqref:`eq_kv-cache-bytes` để tính kích thước bộ nhớ đệm KV $M_{\textrm{KV}}(n, 1)$ của một chuỗi đơn ở độ dài ngữ cảnh tối đa $n = 131{,}072$ ($128\textrm{K}$), và so sánh với chi phí bộ nhớ đệm nếu dùng MHA tiêu chuẩn ($H_{\textrm{kv}} = 64$).
   2. Trên một nút 8 GPU có tổng cộng $8 \times 80 = 640\textrm{ GB}$ HBM (trong đó $140\textrm{ GB}$ chứa trọng số mô hình BF16), kích thước batch tối đa $B$ gồm các chuỗi dài $128\textrm{K}$ token có thể chứa vừa trong $500\textrm{ GB}$ còn lại dưới GQA ($H_{\textrm{kv}} = 8$) so với MHA ($H_{\textrm{kv}} = 64$) là bao nhiêu?
   :exlabel:`ex_kv-cache-70b`

<!--en:b7661909-->
2. **Thông lượng giải mã theo batch và trần băng thông KV.** Hãy phục vụ mô hình 70B ở :exref:`ex_kv-cache-70b` tại độ dài ngữ cảnh $n = 32{,}768$ trên một hệ thống có tổng băng thông HBM $\mathcal{B}_{\textrm{HBM}} = 24\textrm{ TB/s}$ và $M_{\textrm{weights}} = 140\textrm{ GB}$.
   1. Hãy tính cận trên băng thông :eqref:`eq_kv-cache-batch-throughput` tại các kích thước batch $B \in \{1, 8, 32, 128, 512\}$ cho cả GQA ($H_{\textrm{kv}} = 8$) lẫn MHA ($H_{\textrm{kv}} = 64$).
   2. Tại kích thước batch $B_{1/2}$ nào thì mỗi cấu hình đạt một nửa mức trần tiệm cận $\lim_{B \to \infty} \textrm{Throughput}(B, n) = \mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$?
   :exlabel:`ex_kv-cache-70b-batch`

<!--en:6df49ae2-->
3. **Chia sẻ tiền tố qua $K$ phần hoàn thành.** Giả sử $K = 16$ chuỗi trong một batch dùng chung một system prompt gồm $n_{\textrm{shared}} = 4096$ token và mỗi chuỗi đã sinh $n_{\textrm{unique}} = 256$ token riêng. Hãy sửa mẫu số của :eqref:`eq_kv-cache-batch-throughput` khi bộ nhớ đệm KV của tiền tố chung được lưu và đọc **một lần** mỗi bước cho toàn bộ $K$ chuỗi, rồi tính mức tăng tốc thông lượng thu được tại $K = 16$ đối với mô hình GQA 70B.
   :exlabel:`ex_kv-cache-shared-reads`

<!--en:84ebd5d7-->
4. **Lượng tử hóa bộ nhớ đệm KV sang INT8 / FP8.** Hãy lưu các khóa và giá trị trong bộ nhớ đệm của GPT-2 ở hàm `forward_blocks` bằng lượng tử hóa số nguyên 8-bit đối xứng theo từng token: với mỗi vector token $\mathbf{u} \in \mathbb{R}^d$, tính hệ số tỷ lệ $s = \max_j |u_j| / 127$, lượng tử hóa $\tilde{\mathbf{u}} = s \cdot \textrm{round}(\mathbf{u} / s)$, rồi dùng $\tilde{\mathbf{u}}$ trong phép chú ý. Hãy đo mức thay đổi của `tail_loss` trên `x` khi lượng tử hóa khóa và giá trị xuống 8 bit (nhỏ hơn $4\times$ so với bộ nhớ đệm FP32 của chúng ta, nhỏ hơn $2\times$ so với BF16) so với 4 bit (`max / 7`, nhỏ hơn $8\times$ / $4\times$).
   :exlabel:`ex_kv-cache-quantization`

<!--en:0bdb69b2-->
5. **Điểm hút chú ý và logit điểm hút ảo ($\textrm{softmax}_1$).** :citet:`Xiao.Tian.Chen.ea.2024` và gpt-oss (:numref:`tab_modern-recipe`) nhận xét rằng một đầu cần điểm hút chú ý vì hàm softmax tiêu chuẩn buộc tổng các trọng số chú ý phải bằng $1$.
   1. Hãy thay hàm softmax trong `forward_blocks` bằng $\textrm{softmax}_1(\mathbf{s})_j = \frac{e^{s_j}}{e^{b} + \sum_{m} e^{s_m}}$ (cộng thêm một logit điểm hút không gắn với token $b = 5.0$ vào mẫu số mà không thêm bất kỳ vector giá trị nào).
   2. Hãy đánh giá cửa sổ trượt thuần túy ($w = 256, s = 0$ token điểm hút được giữ lại) trên GPT-2 với $b = 5.0$. Logit mẫu số ảo này triệt tiêu được bao nhiêu phần của cú nhảy vọt mất mát khi $s = 0$?
   :exlabel:`ex_kv-cache-sink-logit`

<!--en:08408049-->
6. **Gộp phép khôi phục khóa–giá trị hạng thấp vào $\mathbf{W}_q$ và $\mathbf{W}_o$.** Giả sử tầng $\ell$ nén mỗi token $j$ thành một vector tiềm ẩn duy nhất $\mathbf{c}_j \in \mathbb{R}^r$ ($r \ll d_h H$), từ đó khóa và giá trị của đầu $m$ được khôi phục qua $\mathbf{k}_{j,m} = \mathbf{c}_j \mathbf{B}_{k,m}$ và $\mathbf{v}_{j,m} = \mathbf{c}_j \mathbf{B}_{v,m}$ ($\mathbf{B}_{k,m}, \mathbf{B}_{v,m} \in \mathbb{R}^{r \times d_h}$).
   1. Hãy chứng minh rằng $\mathbf{q}_{t,m}\mathbf{k}_{j,m}^\top = (\mathbf{x}_t \mathbf{W}_{q,m} \mathbf{B}_{k,m}^\top)\mathbf{c}_j^\top$ và $\bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{v}_{j,m}\bigr)\mathbf{W}_{o,m} = \bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{c}_j\bigr)(\mathbf{B}_{v,m}\mathbf{W}_{o,m})$.
   2. Hãy giải thích vì sao việc gộp $\mathbf{B}_{k,m}^\top$ vào $\mathbf{W}_{q,m}$ và $\mathbf{B}_{v,m}$ vào $\mathbf{W}_{o,m}$ trong lúc giải mã giúp tránh hoàn toàn việc phải cụ thể hóa đầy đủ các khóa $\mathbf{k}_{j,m}$ hay giá trị $\mathbf{v}_{j,m}$ trong HBM, đồng thời giải thích vì sao DeepSeek-V2/V3 áp dụng RoPE lên một khóa tách rời hẹp riêng biệt $\mathbf{k}_j^{\textrm{RoPE}}$ thay vì quay $\mathbf{c}_j \mathbf{B}_{k,m}$.
   :exlabel:`ex_kv-cache-absorbed`

<!--en:a3c66b42-->
7. **Lập trình bộ nhớ đệm luồng dùng buffer vòng kích thước cố định.** Hãy viết một biến thể `StreamingCache` của `init_cache` và `forward_cached` chỉ cấp phát trước đúng $s + w$ ô token mỗi tầng (giữ nguyên $s = 4$ vị trí điểm hút đầu tiên tại các ô $0 \dots s-1$ và ghi đè các ô $s + ((t - s) \bmod w)$ theo kiểu buffer vòng khi $t \ge s$), rồi kiểm chứng rằng nó sinh được 2048 token với bộ nhớ đệm hằng số $O(s + w)$. Vì `gpt2` chỉ có 1024 vị trí học được, hãy dùng mô hình có embedding vị trí quay (`pos='rope'`) vốn cho phép chỉ số vị trí tăng không giới hạn, hoặc gán cho mỗi token của `gpt2` vị trí tương ứng với ô bộ nhớ đệm của nó như cách :citet:`Xiao.Tian.Chen.ea.2024` thực hiện.
   :exlabel:`ex_kv-cache-streaming`

<!--en:9f984824-->
[Thảo luận](https://d2l.discourse.group/t/36776)

<!--en:003eaccb-->
Bộ nhớ đệm KV, mái nhà phần cứng và các kỹ thuật thu gọn bộ đệm<br>**lưu đệm KV · điền trước so với giải mã · cường độ số học · thông lượng theo batch · GQA và huấn luyện nâng cấp · MLA hạng thấp · điểm hút chú ý**

<!--en:e58995e3-->
::: {.slide title="Sinh văn bản ngây thơ thực hiện lượng công việc dư thừa gấp 250×"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:b40bd735-->
- **`GPT.generate` ngây thơ (chi phí $O(T^2)$):** Chạy lại toàn bộ tiền tố độ dài $3{,}584, 3{,}585, \dots, 3{,}839$ ở mỗi token mới sinh ra (tổng cộng $950{,}144$ lượt định giá token).

<!--en:8f8de9a3-->
- **Vì sao tính lại quá khứ là dư thừa:** Dưới mặt nạ nhân quả, cặp $(\mathbf{k}_s, \mathbf{v}_s)$ tại vị trí $s < t$ không bao giờ thay đổi khi token $t$ xuất hiện.

<!--en:8f1123af-->
- **Sinh văn bản có lưu đệm (chi phí $O(T)$):** Chỉ xử lý prompt một lần và mỗi token mới đúng một lần ($3{,}840$ lượt định giá – **ít công việc hơn $250\times$**).

<!--en:0e978d61-->
::: {.slide title="Tính nhân quả đóng băng các khóa và giá trị quá khứ"}

<!--en:e49b26ee-->
[Nguyên lý lưu bộ nhớ đệm]{.kicker}

<!--en:af8f48dd-->
- **Cần lưu đệm gì ở mỗi khối:** Truy vấn $\mathbf{q}_s$ ($s < t$) chỉ dùng lúc phát ra token $s+1$ và không bao giờ cần lại nữa. Chỉ các khóa sau RoPE $\mathbf{K}_{1:t}$ cùng các giá trị $\mathbf{V}_{1:t}$ mới được những bước tương lai đọc tới.

<!--en:845101a4-->
- **Giai đoạn 1 – Điền trước ($n = T_p$ token):** Xử lý toàn bộ prompt trong một lượt truyền xuôi song song (`offset = 0`), điền dữ liệu vào các ô $0, \dots, T_p - 1$ của bộ nhớ đệm.

<!--en:5dce16dd-->
- **Giai đoạn 2 – Giải mã ($n = 1$ token/bước):** Chỉ chiếu token mới nhất $x_t$ thành $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$, ghi vào ô $t$, rồi cho $\mathbf{q}_t$ chú ý qua vùng đệm $(\mathbf{K}_{0:t}, \mathbf{V}_{0:t})$.

<!--en:d9855c47-->
::: {.slide title="Vùng đệm tĩnh cấp phát trước và độ lệch vị trí"}

<!--en:a67ece75-->
[Kiến trúc vùng đệm]{.kicker}

<!--en:5675e9a5-->
- **Cấp phát vùng đệm kích thước cố định (`init_cache`):** Cấp phát trước các tensor chứa toàn số không `ks[i], vs[i]` có kích thước $(B, H_{\text{kv}}, T_{\max}, d_h)$ cho từng khối trước khi bắt đầu sinh.

<!--en:6a6ecab7-->
- **Độ lệch vị trí `t` và mặt nạ logic:** Xoay truy vấn/khóa tại độ lệch $t$ và che các ô chưa ghi $> t$ (`arange(T_max) <= pos[:, None]`), giữ kích thước tensor tĩnh hoàn toàn để trình biên dịch chỉ phải biên dịch bước giải mã **đúng một lần**.

<!--en:796ed340-->
::: {.slide title="Bước chạy có đệm: ghi một ô, đọc toàn tiền tố" only="pytorch"}

<!--en:ce0f4436-->
[Lập trình]{.kicker}

<!--en:d1dc40ac-->
Bên trong `forward_cached`, mỗi khối chuẩn hóa trước chỉ chiếu các token mới `X`, ghi trực tiếp tại chỗ `k, v` vào `pos = t + arange(T)` rồi thực hiện chú ý trên toàn vùng đệm:

<!--en:5c86a123-->
Đánh dấu các tensor đệm bằng `torch._dynamo.mark_static_address(u)` cho phép `torch.compile` kèm `triton.cudagraphs=True` phát lại toàn bộ bước giải mã với chi phí điều phối Python gần như bằng không.

<!--en:cfef7cd4-->
::: {.slide title="Bước chạy có đệm: ghi một ô, đọc toàn tiền tố" only="jax"}

<!--en:ce0f4436-2-->
[Lập trình]{.kicker}

<!--en:7b6f6602-->
Bên trong `forward_cached`, mỗi khối chuẩn hóa trước chỉ chiếu các token mới `X`, cập nhật lát cắt `(0, t, 0, 0)` của `ks[i], vs[i]` rồi thực hiện chú ý trên toàn vùng đệm:

<!--en:311d0222-->
Truyền `donate_argnames=('ks', 'vs')` vào `@jax.jit` bao quanh `jax.lax.fori_loop` cho phép XLA cập nhật trực tiếp tại chỗ các vùng đệm KV đã hiến tặng mà không phải cấp phát bản sao mới.

<!--en:05debd3e-->
::: {.slide title="Kiểm chứng sự tương đương logit tuyệt đối"}

<!--en:8cd49386-->
[Kiểm chứng tính đúng đắn]{.kicker}

<!--en:f630b905-->
Lưu đệm KV **không phải là phép xấp xỉ**: điền trước $16$ token rồi bước lần lượt từng token qua $32$ vị trí tiếp theo cho ra **cùng các logit** hệt như một lượt truyền không đệm qua cả $48$ token (chỉ sai khác tới mức làm tròn $\sim 10^{-6}$), đúng cho cả vị trí quay lẫn vị trí học được:

<!--en:bd7b7215-->
::: {.slide title="Tăng tốc thực nghiệm: nhanh hơn trên 20× ở ngưỡng 4000 token"}

<!--en:974e8e9e-->
[Đo chuẩn thời gian thực]{.kicker}

<!--en:e58adc22-->
- **Thời gian bước ngây thơ tăng tuyến tính theo ngữ cảnh $n$:** Tính lại toàn bộ tiền tố trên mô hình 124M tham số tốn tới $33\text{--}53\text{ ms/token}$ tại $n = 4{,}032$, khiến việc sinh nối tiếp 256 token mất hơn $8\text{ seconds}$.

<!--en:1fa95fb7-->
- **Thời gian bước có lưu đệm giữ phẳng ($\sim 1\text{ ms/token}$):** Chiếu một token đơn lẻ chỉ mất $0.8\text{--}1.3\text{ ms}$ xuyên suốt toàn bộ dải $4{,}096$ token.

<!--en:ae501d39-->
::: {.slide title="Công thức dung lượng bộ nhớ của bộ đệm KV"}

<!--en:55c7ed9c-->
[Hạch toán bộ nhớ]{.kicker}

<!--en:10482bf3-->
- Lưu giữ cả $\mathbf{K}$ lẫn $\mathbf{V}$ qua $L$ khối, kích thước batch $B$, độ dài $n$ và $H_{\text{kv}}$ đầu có độ rộng $d_h$ ở mức $b$ byte/phần tử đòi hỏi:
  $$M_{\mathrm{KV}}(n, B) = 2 \, b \, B \, L \, n \, H_{\mathrm{kv}} \, d_h \;\;\text{bytes}$$

<!--en:c93815c9-->
- Trong GPT-2 Small (FP32, $72\text{ KiB/token}$), ngữ cảnh $n = 4{,}096$ chiếm $288\text{ MiB}$ tại $B = 1$ và vọt lên **$4.5\text{ GiB}$ tại $B = 16$** (gấp $10\times$ dung lượng trọng số).

<!--en:2c081b7b-->
::: {.slide title="Vì sao giải mã đơn token bị giới hạn bởi băng thông bộ nhớ"}

<!--en:463ae47f-->
[Mức sàn băng thông]{.kicker}

<!--en:e7761e84-->
- **Tính toán so với truyền bộ nhớ:** Trên GPT-2 Small ($B = 1$), thực hiện $2N \approx 2.5 \times 10^8\text{ FLOPs}$ chỉ mất $0.003\text{ ms}$ ở tốc độ $83\text{ TFLOP/s}$, thế nhưng luân chuyển $498\text{ MB}$ trọng số FP32 qua HBM băng thông $1\text{ TB/s}$ đã áp đặt mức sàn truyền dữ liệu cứng **$0.50\text{ ms/token}$**.

<!--en:6de07444-->
- **Độ trễ thực đo ($0.8\text{--}1.3\text{ ms/token}$):** Nằm trong khoảng $1.6\text{--}2.6\times$ mức sàn đọc trọng số (còn sát hơn nữa nếu cộng thêm số byte đọc bộ đệm ở ngữ cảnh dài).

<!--en:efcc2cae-->
::: {.slide title="Điền trước so với giải mã trên mô hình roofline phần cứng"}

<!--en:eacee862-->
[Mô hình roofline]{.kicker}

<!--en:ef22d533-->
- **Cường độ số học ($I = \text{FLOPs} / \text{Bytes}$):** Tỷ số giữa hiệu năng tính toán đỉnh ($83\text{ TFLOP/s}$) và băng thông HBM ($1\text{ TB/s}$) xác định **điểm gờ** phần cứng tại $I^* \approx 82\text{ FLOPs/byte}$.

<!--en:09c131c4-->
- **Giải mã ($n = 1, B = 1$):** Thực hiện $2N$ FLOP trong khi đọc $4N + M_{\text{KV}}$ byte ($I \approx 0.38\text{ FLOPs/byte}$ ở ngữ cảnh $2{,}048$) – thấp hơn điểm gờ tới $200\times$ (**bị giới hạn bởi băng thông**).

<!--en:e0900634-->
- **Điền trước ($n = 2{,}048$ chạy song song):** Tái sử dụng mỗi lượt đọc trọng số qua $2{,}048$ token ($I \approx 780\text{ FLOPs/byte}$) – cao vượt điểm gờ (**bị giới hạn bởi tính toán**).

<!--en:e0184ea1-->
::: {.slide title="Đo thông lượng điền trước so với giải mã"}

<!--en:d66f3092-->
[Kiểm chứng mô hình roofline]{.kicker}

<!--en:a1ad9234-->
- Đo chuẩn lượt điền trước 2048 token đối chiếu với một bước giải mã đơn token ở ngữ cảnh $2{,}048$ xác nhận khoảng cách $100\times$ giữa hai chế độ phục vụ suy luận:

<!--en:0939a94e-->
- **TTFT** bị chi phối bởi giai đoạn điền trước giới hạn tính toán, trong khi **ITL** bị chi phối bởi giai đoạn giải mã giới hạn băng thông bộ nhớ.

<!--en:674445eb-->
::: {.slide title="Giải mã theo batch và trần băng thông bộ đệm KV"}

<!--en:e5656e41-->
[Khấu hao lượt đọc trọng số]{.kicker}

<!--en:d490a647-->
Giải mã đồng thời $B$ chuỗi chỉ đọc bộ trọng số mô hình $M_{\text{weights}}$ **đúng một lần** mỗi bước cho cả $B$ token, nhưng vẫn phải đọc riêng $B$ bộ nhớ đệm KV phân biệt ($B \cdot M_{\text{KV}}(n, 1)$ byte):

<!--en:c8d0e459-->
- **Chế độ batch nhỏ ($B \, M_{\text{KV}} \ll M_{\text{weights}}$):** Đọc trọng số thống trị lưu lượng HBM, nên tổng thông lượng tăng gần như tuyến tính theo $B$ ("gom batch miễn phí").

<!--en:868a4297-->
- **Kích thước batch nửa bão hòa ($B_{1/2} = M_{\text{weights}} / M_{\text{KV}}(n, 1)$):** Kích thước batch mà tại đó tổng số byte bộ đệm KV bằng đúng số byte trọng số mô hình ($B_{1/2} \approx 53$ ở $n = 128$, nhưng giảm xuống $B_{1/2} \approx 6.6$ ở $n = 1{,}024$).

<!--en:e12c7117-->
::: {.slide title="Thông lượng giải mã thực đo theo kích thước batch"}

<!--en:e5656e41-2-->
[Khấu hao lượt đọc trọng số]{.kicker}

<!--en:aa7aa3d9-->
::: {.slide title="Ba trục trực giao giúp thu nhỏ bộ nhớ đệm KV"}

<!--en:4a87d871-->
[Tổng quan nén bộ nhớ đệm]{.kicker}

<!--en:cba7b250-->
- Vì cả dung lượng VRAM lẫn trần thông lượng batch lớn $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n, 1)$ đều tỷ lệ nghịch với $M_{\text{KV}}(n, 1) = 2 b L n H_{\text{kv}} d_h$, các LLM hiện đại nén đồng thời cả ba nhân tử:
  1. **Số lượng đầu ($H_{\text{kv}}$):** GQA và MQA ($4\text{--}8\times$).
  2. **Độ rộng đặc trưng ($2 H_{\text{kv}} d_h$):** SVD hạng thấp / MLA ($6\text{--}16\times$).
  3. **Độ dài chuỗi ($n$):** Cửa sổ trượt $w$ + $s$ điểm hút.

<!--en:e87cb65e-->
::: {.slide title="Trục 1: chú ý truy vấn theo nhóm (GQA) và chú ý đa truy vấn"}

<!--en:7f410f60-->
[Chia sẻ các đầu khóa–giá trị]{.kicker}

<!--en:7c95c119-->
- **Chú ý đa đầu (MHA, $H_{\text{kv}} = H$):** Mỗi đầu truy vấn sở hữu một đầu khóa và một đầu giá trị riêng biệt.

<!--en:c768d884-->
- **Chú ý đa truy vấn (MQA, $H_{\text{kv}} = 1$, Shazeer 2019):** Toàn bộ $H$ đầu truy vấn dùng chung duy nhất một đầu khóa và giá trị, cắt giảm bộ nhớ đệm đi $H\times$.

<!--en:0cfd992d-->
- **Chú ý truy vấn theo nhóm (GQA, $1 < H_{\text{kv}} < H$, Ainslie và cộng sự 2023):** Chia $H$ đầu truy vấn thành $H_{\text{kv}}$ nhóm kích thước $G = H / H_{\text{kv}}$, cắt giảm bộ nhớ đệm đi $G\times$ mà vẫn giữ chất lượng ngang MHA (được dùng trong Llama 3 và Qwen3).

<!--en:e1735094-->
::: {.slide title="Chuyển đổi checkpoint MHA bằng huấn luyện nâng cấp GQA"}

<!--en:933f125e-->
[Huấn luyện nâng cấp checkpoint]{.kicker}

<!--en:dc081b09-->
Liệu có thể chuyển đổi một checkpoint đa đầu đã huấn luyện ($H_{\text{kv}} = H$) thành mô hình GQA ($H_{\text{kv}} = H/G$) mà không cần huấn luyện lại từ đầu không?

<!--en:cffe9aaf-->
- **Huấn luyện từ đầu:** GQA ($H_{\text{kv}} = 2$, bộ nhớ đệm nhỏ hơn $4\times$) ngang bằng MHA ($H_{\text{kv}} = 8$) ở mức **$1.34\text{ nats/byte}$**.

<!--en:9c3e11f6-->
- **Gộp trung bình + $5\text{--}10\%$ huấn luyện nâng cấp:** Chuyển đổi zero-shot khởi đầu gần $2.8\text{ nats}$, nhưng chỉ $100$ bước ($10\%$) huấn luyện nâng cấp đã khôi phục về **$1.47\text{--}1.48\text{ nats}$** – vượt xa cách chỉ giữ đầu thứ nhất (`first`) hoặc huấn luyện từ đầu trong 50 bước ($2.7\text{ nats}$).

<!--en:a28cf49e-->
::: {.slide title="Trục 2: không gian con KV hạng thấp và chú ý tiềm ẩn (MLA)"}

<!--en:24d8b5d1-->
[Nén KV hạng thấp]{.kicker}

<!--en:daa261e7-->
- **Phép chiếu SVD hậu nghiệm ($6\times$):** Chiếu vector $[\mathbf{k}_t; \mathbf{v}_t]$ cỡ $1{,}536$ chiều của GPT-2 lên $r = 256$ vector kỳ dị hàng đầu vẫn bảo toàn perplexity ($37$ so với $36$).

<!--en:5f36d824-->
- **Chú ý tiềm ẩn đa đầu (MLA, DeepSeek-V2/V3):** Lưu đệm một vector tiềm ẩn dùng chung $\mathbf{c}_t \in \mathbb{R}^{r}$ ($r = 512$) và gộp các phép chiếu nâng chiều vào $\mathbf{W}_q$ và $\mathbf{W}_o$ trong quá trình giải mã.

<!--en:d090ebf8-->
::: {.slide title="Trục 3: cửa sổ trượt thất bại nếu thiếu điểm hút chú ý"}

<!--en:b249eb03-->
[Hiện tượng điểm hút chú ý]{.kicker}

<!--en:6a3f98f2-->
- Trên GPT-2 tiền huấn luyện, cửa sổ trượt thuần túy ($w = 256, s = 0$) khiến perplexity phần đuôi tăng vọt từ **$36$ lên $\approx 3{,}840$**.

<!--en:7f9ea3c9-->
- **Vì sao?** Do tổng trọng số softmax phải bằng $1$, các đầu rỗi dồn $30\%\text{--}57\%$ trọng số vào **token 0**. Loại bỏ token 0 khi $t \ge w$ sẽ làm xáo trộn luồng phần dư.

<!--en:f8b4fed1-->
::: {.slide title="Khôi phục perplexity cửa sổ trượt bằng các token điểm hút"}

<!--en:c1175535-->
[StreamingLLM và điểm hút]{.kicker}

<!--en:835ccf30-->
Giữ cố định chỉ $s \in \{1, 4\}$ token **điểm hút chú ý** ban đầu trong các ô bộ nhớ đệm $0 \dots s-1$ bên cạnh $w = 256$ ô cửa sổ cuốn chiếu (tổng cộng $w + s$ token lưu đệm, Xiao và cộng sự, 2024) khắc phục hoàn toàn sự sụp đổ theo kiểu zero-shot:

<!--en:722b1ecc-->
Chỉ giữ một token điểm hút ($s = 1$) đã kéo perplexity từ $\approx 3{,}840$ xuống còn $47$ ($s = 4$ đạt $43$, so với $36$ của chú ý đầy đủ $1{,}024$ token). Các kiến trúc hiện đại (như `gpt-oss`) còn tiến thêm một bước bằng cách cấp cho mỗi đầu chú ý một hệ số điều chỉnh điểm hút ảo khả học ngay trong mẫu số softmax.

<!--en:89811416-->
::: {.slide title="Kiểm tra khái niệm: mô hình roofline và định cỡ bộ nhớ đệm KV"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:c216c9f9-->
Hãy thực hiện ba phép tính phục vụ mô hình sau:

<!--en:34afe91d-->
1. **Dung lượng bộ nhớ đệm GQA 70B:** Llama 3.1 70B có $L = 80$ tầng, $H = 64$ đầu truy vấn, $H_{\text{kv}} = 8$ đầu KV với độ rộng $d_h = 128$, cùng trọng số BF16 ($140\text{ GB}$) và bộ nhớ đệm BF16 ($b = 2\text{ B}$). Bộ nhớ đệm KV tiêu tốn bao nhiêu kilobyte cho mỗi token, và tại độ dài ngữ cảnh $n$ nào thì bộ nhớ đệm của một chuỗi đơn lẻ bằng với $140\text{ GB}$ trọng số (khi dùng GQA so với MHA)?

<!--en:5b77ce44-->
2. **Kích thước batch nửa bão hòa:** Với GPT-2 Small ở FP32 ($M_{\text{weights}} \approx 498\text{ MB}$, $72\text{ KiB/token}$), tại kích thước batch $B_{1/2}$ nào thì lưu lượng bộ nhớ đệm KV bằng lưu lượng trọng số ở ngữ cảnh $n = 4{,}096$, và trần thông lượng giải mã tiệm cận tại băng thông $1\text{ TB/s}$ là bao nhiêu?

<!--en:579607ca-->
3. **Bộ nhớ cửa sổ + điểm hút:** Bộ nhớ đệm luồng với cửa sổ $w = 256$ và $s = 4$ điểm hút sử dụng bao nhiêu bộ nhớ trên GPT-2 Small (FP32) khi sinh $100{,}000$ token?

<!--en:46176696-->
::: {.slide title="Kiểm tra khái niệm: mô hình roofline và định cỡ bộ nhớ đệm KV (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:e81fb346-->
1. **$2 \times 2 \times 80 \times 8 \times 128 = 327{,}680\text{ B} = 320\text{ KiB/token}$** với GQA (nhỏ hơn $8\times$ so với $2.5\text{ MiB/token}$ của MHA). Một chuỗi bằng với $140\text{ GB}$ trọng số tại **$n \approx 427\text{K}$ token** khi dùng GQA, so với chỉ **$53\text{K}$ token** khi dùng MHA.

<!--en:841e163f-->
2. Tại $n = 4{,}096$, bộ nhớ đệm của một chuỗi là $302\text{ MB}$, nên **$B_{1/2} = 498 / 302 \approx 1.6$ chuỗi**, và thông lượng không bao giờ vượt quá $10^{12} / (3.02 \times 10^8) \approx \mathbf{3{,}310\text{ tokens/s}}$ ở bất kỳ kích thước batch nào.

<!--en:86430f96-->
3. **Hằng số $(256 + 4) \times 72\text{ KiB} = 18.3\text{ MiB}$** ở mọi độ dài chuỗi (so với $6.9\text{ GiB}$ của bộ nhớ đệm $100\text{K}$ không dùng cửa sổ).

<!--en:8ae0b12a-->
::: {.slide title="Tóm tắt: các chế độ phục vụ và nén bộ nhớ đệm KV"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:043ae25d-->
| Khái niệm / phương pháp | Quan hệ toán học / quy tắc | Ý nghĩa hệ thống và kiến trúc |

<!--en:c5e28c2c-->
| **Giải mã có lưu đệm** | Lưu đệm $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ sau RoPE, bước tiến với $n = 1$ | Giảm FLOP trọng số khi sinh $T$ token từ $O(T^2)$ xuống $O(T)$ với logit giữ nguyên |

<!--en:e033a9e7-->
| **Dung lượng bộ nhớ đệm KV** | $M_{\text{KV}}(n, B) = 2 b B L n H_{\text{kv}} d_h$ | Tăng tuyến tính theo batch $B$ và ngữ cảnh $n$ ($288\text{ MiB}$ tại $n = 4096$ trên GPT-2) |

<!--en:87d891f9-->
| **Điền trước so với giải mã** | $I_{\text{prefill}} \approx \frac{2Bn}{b_w} \gg I^*$; $I_{\text{decode}} \le \frac{2}{b_w} \ll I^*$ | Điền trước **bị giới hạn bởi tính toán** ($>10^5\text{ tok/s}$); giải mã **bị giới hạn bởi băng thông** ($\sim 10^3\text{ tok/s}$) |

<!--en:8574c720-->
| **Giải mã theo batch** | $\text{Throughput}(B,n) \le \frac{B \mathcal{B}_{\text{HBM}}}{M_{\text{weights}} + B M_{\text{KV}}(n,1)}$ | Tăng tốc tuyến tính khi $B \ll B_{1/2}$; bão hòa tại $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n,1)$ |

<!--en:755966f5-->
| **GQA / MQA** | Chia sẻ 1 đầu KV cho $G = H / H_{\text{kv}}$ đầu truy vấn | Thu nhỏ bộ nhớ đệm đi $G\times$; checkpoint MHA chuyển đổi qua gộp trung bình + $5\text{--}10\%$ huấn luyện nâng cấp |

<!--en:f4776996-->
| **Hạng thấp / MLA và điểm hút** | Vector tiềm ẩn hạng $r$ là $\mathbf{c}_t \in \mathbb{R}^r$; cửa sổ $w + s$ điểm hút | Nén độ rộng $6\text{--}16\times$; $s \ge 1$ token điểm hút ngăn softmax cửa sổ trượt sụp đổ |
