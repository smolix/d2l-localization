<!--en:d7b95771-->
# Bộ mã hóa, bộ giải mã và chú ý chéo

<!--en:f37e8b4d-->
Mọi chồng mạng Transformer chúng ta xây dựng từ đầu chương đến nay đều là **bộ giải mã nhân quả** (causal decoder; xem :numref:`sec_gpt`): một mặt nạ tam giác giới hạn token $i$ chỉ được chú ý tới các vị trí tiền tố $j \le i$, biến một lượt truyền xuôi duy nhất thành $T$ bài toán dự đoán token kế tiếp chạy song song. Che mặt nạ nhân quả là điều bắt buộc khi sinh văn bản từng token một, bởi tại thời điểm suy luận các token tương lai chưa hề tồn tại. Thế nhưng khi *toàn bộ* chuỗi đầu vào đã có sẵn ngay từ đầu – chẳng hạn khi nhúng một tài liệu để truy hồi, phân loại token, mã hóa câu nguồn để dịch máy hoặc mã hóa lưới mảnh ảnh (:numref:`sec_vision-transformer`) – việc cấm vị trí $i$ đọc các vị trí $j > i$ sẽ vứt bỏ mất một nửa ngữ cảnh xung quanh.

<!--en:6c96e267-->
Tùy thuộc vào việc những token nào có sẵn lúc bắt đầu tính toán và liệu đầu vào với đầu ra có thuộc cùng một chuỗi hay không, chính cùng khối `TransformerBlock` (:numref:`sec_transformer-block`) hỗ trợ ba sơ đồ đấu nối chuẩn mực (:numref:`fig_three-wirings`):

<!--en:bff9b4da-->
1. **Chỉ bộ mã hóa (tự chú ý hai chiều):** Mọi token đều chú ý tới mọi token (`is_causal=False`), tính ra biểu diễn giàu ngữ cảnh cho toàn bộ chuỗi đầu vào hoàn chỉnh chỉ trong một lượt truyền (BERT :cite:`Devlin.Chang.Lee.ea.2018`, RoBERTa :cite:`Liu.Ott.Goyal.ea.2019`, ViT :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`).

<!--en:cf4590ca-->
2. **Chỉ bộ giải mã (tự chú ý nhân quả):** Mỗi token chỉ chú ý tới chính nó và các vị trí đứng trước (`is_causal=True`), hỗ trợ cả việc đọc prompt lẫn sinh tự hồi quy trong cùng một chồng mạng đồng nhất duy nhất (GPT, Llama 3, Qwen3).

<!--en:5eacca8b-->
3. **Bộ mã hóa–giải mã (bộ mã hóa hai chiều + bộ giải mã nhân quả kèm chú ý chéo):** Một bộ mã hóa hai chiều ánh xạ chuỗi nguồn $\mathbf{X}_{\textrm{src}}$ sang các biểu diễn ngữ cảnh $\mathbf{H}_{\textrm{enc}}$, còn một bộ giải mã nhân quả sinh chuỗi đích $\mathbf{Y}_{\textrm{tgt}}$ từng token một đồng thời truy vấn $\mathbf{H}_{\textrm{enc}}$ thông qua **chú ý chéo** (cross-attention; như kiến trúc Transformer nguyên bản năm 2017 :cite:`Vaswani.Shazeer.Parmar.ea.2017`, T5 :cite:`raffel2020exploring`, Whisper :cite:`radford2023whisper`).

<!--en:222e20ca-->
## Kiến trúc bộ mã hóa, bộ giải mã và bộ mã hóa–giải mã

<!--en:62475b2c-->
![Ba sơ đồ đấu nối cùng khuôn mẫu chú ý tương ứng (vị trí truy vấn chạy dọc xuống dưới, vị trí khóa chạy ngang sang phải; ô được tô đậm biểu thị truy vấn được phép chú ý tới khóa đó). Chỉ bộ mã hóa: mọi token chú ý tới mọi token. Chỉ bộ giải mã: mỗi token chỉ chú ý tới chính nó và quá khứ của nó. Bộ mã hóa–giải mã: chuỗi nguồn tự chú ý hai chiều với chính nó, trong khi mỗi token đích vừa chú ý tới toàn bộ chuỗi nguồn qua chú ý chéo (các ô sáng màu) vừa chú ý nhân quả tới quá khứ của chuỗi đích. Khung thứ ba ẩn đi một chi tiết cấu trúc quan trọng: các hàng nguồn và các hàng đích thuộc về hai chồng mạng tách biệt, và mọi khối giải mã đều đọc đầu ra của khối mã hóa cuối cùng.](../img/mdl-transformers-three-wirings.svg)

<!--en:7f349cdc-->
## Ngữ cảnh hai chiều và dự đoán token bị che

<!--en:523f954c-->
### Bộ mã hóa hai chiều

<!--en:07f8da1a-->
Gỡ bỏ mặt nạ nhân quả khỏi `d2l.TransformerBlock` sẽ biến một chồng mạng nhân quả thành **bộ mã hóa Transformer hai chiều** (`TransformerEncoder`), ánh xạ một batch chỉ số token đầu vào (kèm mặt nạ đệm tùy chọn) sang các biểu diễn ngữ cảnh có kích thước $(B, n, d)$:

<!--en:9ad2ca11-->
### Hàm mục tiêu mô hình hóa ngôn ngữ có che mặt nạ (MLM)

<!--en:949e9a85-->
Vì sao không thể huấn luyện một chồng mạng hai chiều bằng hàm mục tiêu dự đoán token kế tiếp của :numref:`sec_gpt`? Nhãn mục tiêu tại vị trí $t$ là token $x_{t+1}$, mà token đó lại chính là đầu vào nằm ngay ở vị trí $t+1$. Khi không có mặt nạ, chỉ riêng một khối đầu tiên đã cho phép vị trí $t$ chú ý thẳng sang vị trí $t+1$ và đọc trực tiếp đáp án của chính nó tại đó (:numref:`fig_mdl-transformers-leakage`), làm bài toán dự đoán token kế tiếp suy biến thành phép sao chép tầm thường.

<!--en:c1768a8b-->
![Dự đoán token kế tiếp chỉ trong một khối. Khi không có mặt nạ, vị trí 3 chú ý tới mọi đầu vào, bao gồm cả $x_4$ vốn chính là mục tiêu cần dự đoán của nó. Khi có mặt nạ nhân quả, nó chỉ đọc được các vị trí từ 1 đến 3.](../img/mdl-transformers-leakage.svg)

<!--en:4d28580d-->
**Mô hình hóa ngôn ngữ có che mặt nạ (MLM)**, được giới thiệu trong **BERT** :cite:`Devlin.Chang.Lee.ea.2018`, thay thế dự đoán token kế tiếp bằng bài toán điền khuyết: chọn ngẫu nhiên một tập con các vị trí $M \subset \{1, \dots, n\}$ (thường lấy $p = 15\%$ số token), thay thế mỗi $x_i$ ($i \in M$) bằng một chỉ số token `<mask>` chuyên dụng trong chuỗi đầu vào đã làm nhiễu $\tilde{\mathbf{x}}$, rồi cực tiểu hóa mất mát entropy chéo (cross-entropy) khi khôi phục các token gốc *chỉ tính tại những vị trí bị che* $i \in M$:

<!--en:d0503cbc-->
Ta huấn luyện mô hình `MaskedLM` cấp độ byte gồm 4 khối ($d = 128, H = 4, L = 4$) trên chính cùng luồng byte WikiText-103 như trong :numref:`sec_gpt`, dành riêng chỉ số token `MASK = len(data.vocab)` ($256$) cho `<mask>`:

<!--en:d6e9ceb4-->
### Mất mát theo lượng ngữ cảnh sẵn có

<!--en:df35f2b8-->
Trong :numref:`subsec_gpt-rnn-baseline`, mất mát kiểm định theo từng vị trí của mô hình ngôn ngữ nhân quả giảm đơn điệu từ trái ($t = 0$, chỉ có một byte ngữ cảnh) sang phải ($t = T - 1$, có trọn vẹn ngữ cảnh tiền tố). Vậy `loss_by_position` sẽ có hình dạng ra sao đối với mô hình hai chiều `MaskedLM` khi ta đánh giá mất mát khôi phục tại từng vị trí cửa sổ $t \in \{0, \dots, n-1\}$?

<!--en:45be31d4-->
Bộ mã hóa hai chiều vạch ra một **đường cong hình bồn tắm (hình chữ U)** đối xứng: mọi vị trí nằm bên trong đều được hưởng cả ngữ cảnh bên trái lẫn bên phải (khoảng 1.5–1.6 nat/byte), và mất mát chỉ dâng cao ở hai mép rìa cửa sổ ($t \approx 0$ và $t \approx n-1$, khoảng 2.4 nat/byte) nơi một phía ngữ cảnh bị ranh giới cửa sổ cắt cụt. Đánh giá `model` trên một câu bị che khuyết cho thấy rõ cách ngữ cảnh bên phải giúp khử nhập nhằng cho các byte khuyết nằm ở giữa:

<!--en:6be38e71-->
## Chú ý chéo trong bộ mã hóa–giải mã

<!--en:dcb7753f-->
### Bài toán chuỗi-sang-chuỗi có căn chỉnh đã biết

<!--en:2fed3239-->
Để nghiên cứu kiến trúc **bộ mã hóa–giải mã** (:numref:`fig_three-wirings`, bên phải) trên một bài toán căn chỉnh chuỗi-sang-chuỗi thật tường minh, ta huấn luyện mô hình đảo ngược chuỗi trên bảng chữ cái gồm $V = 16$ chữ cái (`a`–`p`) có độ dài $T = 12$: cho chuỗi nguồn $\mathbf{x} = (x_1, \dots, x_T)$, bộ giải mã nhận đầu vào $\textrm{dec\_in} = (\texttt{<bos>}, x_T, x_{T-1}, \dots, x_2)$ và dự đoán chuỗi đảo ngược $\mathbf{y} = (x_T, x_{T-1}, \dots, x_1)$:

<!--en:f7ac59b4-->
### Khối giải mã và `EncoderDecoder`

<!--en:d933bcc4-->
Một `DecoderBlock` chèn thêm tầng con **chú ý chéo** (`d2l.MultiHeadAttention`) vào giữa tầng tự chú ý nhân quả và mạng FFN SwiGLU. Trong chú ý chéo, **các truy vấn xuất phát từ bộ giải mã** ($\mathbf{Q} = \textrm{Norm}(\mathbf{Y})\mathbf{W}_q \in \mathbb{R}^{B \times T_{\textrm{dec}} \times d}$) trong khi **các khóa và giá trị xuất phát từ đỉnh của bộ mã hóa** ($\mathbf{K} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_k \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$, $\mathbf{V} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_v \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$). Vì toàn bộ biểu diễn nguồn đã mã hóa $\mathbf{H}_{\textrm{enc}}$ đều tồn tại đầy đủ trước khi quá trình giải mã bắt đầu nên chú ý chéo **không dùng mặt nạ nhân quả**:

<!--en:6f59ba51-->
`EncoderDecoder` ghép cặp một `TransformerEncoder` với chồng các tầng `DecoderBlock` cùng một tầng đầu ra tuyến tính. Hãy lưu ý rằng `decode(dec_in, enc)` nhận vào đầu ra đã tính sẵn `enc` của bộ mã hóa, nhờ đó trong suốt quá trình sinh tự hồi quy, bộ mã hóa **chỉ chạy đúng một lần** trên chuỗi nguồn trong khi `decode` bước qua từng token đích:

<!--en:8c8eda23-->
### Huấn luyện và giải mã tự hồi quy

<!--en:bc142ac2-->
Huấn luyện `EncoderDecoder` trong 300 bước trên các batch ngẫu nhiên gồm 128 chuỗi rồi chạy giải mã tự hồi quy tham lam (`reverse`) đạt độ chính xác đảo ngược khớp nguyên chuỗi gần như tuyệt đối:

<!--en:baf87237-->
Tại thời điểm suy luận, `reverse(model, src)` mã hóa chuỗi nguồn một lần rồi giải mã tham lam từng token đích mỗi bước bắt đầu từ `<bos>`, đạt tỷ lệ khớp chính xác toàn chuỗi gần như tuyệt đối trên $1{,}000$ chuỗi ngẫu nhiên kiểm thử độc lập:

<!--en:46139c86-->
### Đọc bản đồ căn chỉnh của chú ý chéo

<!--en:2d8e016e-->
Trong bài toán đảo ngược chuỗi, bước đích $t$ xuất ra token nguồn ở vị trí $T - 1 - t$. Vậy ma trận trọng số chú ý chéo có bắt buộc phải tập trung dọc theo đường chéo phụ $(t, T - 1 - t)$ hay không? Hãy so sánh mô hình `EncoderDecoder` vừa huấn luyện gồm một khối mã hóa và một khối giải mã (`with` – có tự chú ý ở bộ mã hóa) với một mô hình giống hệt ở mọi phần khác nhưng bộ mã hóa không có khối nào mà chỉ giữ tầng embedding (`without` – không có tự chú ý, nên vị trí mã hóa $j$ chỉ có thể chứa thông tin về đúng token nguồn $j$):

<!--en:194e930b-->
Chạy sáu hạt giống độc lập cho cả hai cấu hình `with` và `without` tự chú ý ở bộ mã hóa, rồi vẽ bản đồ nhiệt chú ý chéo ít bám đường chéo phụ nhất của mỗi nhóm giúp làm rõ sự tương phản giữa tra cứu vị trí trực tiếp và định tuyến đa tầng:

<!--en:2537faaf-->
Khi bộ mã hóa không có tự chú ý (`without`), chú ý chéo *bắt buộc* phải nhìn thẳng vào đường chéo phụ $(t, T - 1 - t)$ để lấy được token nguồn $T - 1 - t$. Ngược lại, khi bộ mã hóa có tự chú ý hai chiều (`with`), bản thân các tầng mã hóa đã có thể định tuyến hoặc tổ chức lại thông tin nguồn qua các vị trí trước khi chú ý chéo đọc $\mathbf{H}_{\textrm{enc}}$ – một lời nhắc kinh điển :cite:`Jain.Wallace.2019` rằng trọng số chú ý thô trong mạng nhiều tầng phản ánh cơ chế định tuyến giữa các tầng chứ không hẳn là bản đồ quy kết trực tiếp từng token với từng token.

<!--en:3877c146-->
## Chú ý chéo như một giao diện: nút thắt tiềm ẩn kích thước cố định

<!--en:a503eba4-->
Vì chú ý chéo chỉ yêu cầu các truy vấn $\mathbf{Q} \in \mathbb{R}^{B \times M \times d}$ cùng cặp khóa–giá trị $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{B \times N \times d}$ có chung độ rộng đặc trưng $d$, cơ chế này cho phép tách rời độ dài xử lý nội bộ $M$ khỏi độ dài đầu vào thô $N$ (:numref:`fig_latent-bottleneck`).

<!--en:ba788cf6-->
![Nút thắt tiềm ẩn với đầu vào dài $N$, $M$ vector tiềm ẩn học được, độ rộng $d$ và $L$ khối tiềm ẩn. Mọi vector tiềm ẩn đều đọc toàn bộ đầu vào (dải tô mờ); đường đọc của một vector tiềm ẩn được vẽ đầy đủ. Một lượt đọc chú ý chéo có chi phí trộn $O(MNd)$; mỗi tầng tự chú ý tiềm ẩn kế tiếp có chi phí trộn $O(M^2d)$, tổng cộng là $O(LM^2d)$ trên toàn chồng mạng. Các biểu thức bậc độ lớn này giữ cố định kích thước batch, số đầu chú ý và độ rộng, đồng thời lược bỏ phần chiếu tuyến tính và mạng FFN.](../img/mdl-transformers-latent-bottleneck.svg)

<!--en:4a3c302e-->
Trong **Perceiver** :cite:`Jaegle.Gimeno.Brock.ea.2021` (cũng như các bộ lấy mẫu lại đa phương thức thị giác–ngôn ngữ :cite:`alayrac2022flamingo`), một mảng học được gồm $M \ll N$ vector truy vấn tiềm ẩn $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ thực hiện chú ý chéo vào đầu vào dài $N$ token $\mathbf{X} \in \mathbb{R}^{B \times N \times d}$ với chi phí $O(M N d)$ phép toán, sau đó $L$ khối tự chú ý xử lý mảng tiềm ẩn nhỏ gọn độ dài $M$ chỉ trong $O(L M^2 d)$ phép toán thay vì $O(L N^2 d)$:

<!--en:8f2fe29d-->
## Lựa chọn giữa ba sơ đồ đấu nối

<!--en:6c2d164e-->
* **Chỉ bộ mã hóa (`is_causal=False`)** cung cấp cho mọi token toàn bộ ngữ cảnh hai chiều chỉ trong một lượt truyền duy nhất, trở thành mạng xương sống tiêu chuẩn cho nhúng văn bản đặc, xếp hạng lại, phân loại token và các mạng xương sống thị giác phi tự hồi quy (:numref:`sec_vision-transformer`).

<!--en:0c7e1bbf-->
* **Chỉ bộ giải mã (`is_causal=True`)** huấn luyện trên $100\%$ số token của chuỗi thông qua dự đoán token kế tiếp (so với $15\%$ trong MLM), đồng thời xử lý cả prompt lẫn phần văn bản sinh nối tiếp trên cùng một chồng tham số thống nhất và bộ nhớ đệm KV (:numref:`sec_kv-cache`), trở thành kiến trúc thống trị cho các mô hình ngôn ngữ đa dụng.

<!--en:b699e535-->
* **Bộ mã hóa–giải mã (kèm chú ý chéo)** tỏa sáng khi đầu vào và đầu ra khác nhau về phương thức dữ liệu hoặc độ dài – chẳng hạn từ ảnh phổ tiếng nói sang văn bản trong Whisper :cite:`radford2023whisper`, hay các mảng hình ảnh/cảm biến độ phân giải cao được nén qua giao diện chú ý chéo tiềm ẩn kích thước cố định (:numref:`fig_latent-bottleneck`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:aca49938-->
Cùng một `TransformerBlock` có thể được đấu nối thành **bộ mã hóa hai chiều** (`is_causal=False`), **bộ giải mã nhân quả** (`is_causal=True`) hoặc **bộ mã hóa–giải mã có chú ý chéo** (:numref:`fig_three-wirings`). Vì tự chú ý không mặt nạ làm lộ nhãn mục tiêu của mọi vị trí dưới bài toán dự đoán token kế tiếp nên các bộ mã hóa hai chiều được huấn luyện bằng **mô hình hóa ngôn ngữ có che mặt nạ (MLM)** (:eqref:`eq_mlm`), tạo ra đường cong `loss_by_position` hình chữ U đối xứng trên toàn cửa sổ. Trong kiến trúc **bộ mã hóa–giải mã**, mỗi `DecoderBlock` đan xen tự chú ý nhân quả trên chuỗi đích với **chú ý chéo** (các truy vấn của bộ giải mã chú ý sang khóa và giá trị của bộ mã hóa) cùng mạng FFN theo từng vị trí, nhờ đó bộ mã hóa chỉ chạy một lần trên chuỗi nguồn trong khi bộ giải mã bước tự hồi quy qua chuỗi đích. Tổng quát hơn, chú ý chéo sử dụng $M \ll N$ vector truy vấn học được (`PerceiverEncoder`) giúp nén đầu vào $N$ token vào nút thắt tiềm ẩn $M$ token trong thời gian $O(M N d + L M^2 d)$ (:numref:`fig_latent-bottleneck`).

<!--en:2294243a-->
## Bài tập

<!--en:2415ae1a-->
1. **Công thức che mặt nạ 80 / 10 / 10 của BERT.** Hàm `mask_tokens` thay thế mọi vị trí được chọn ($15\%$ số byte) bằng `<mask>`. Vì token `<mask>` không bao giờ xuất hiện lúc tinh chỉnh hay suy luận thực tế, :citet:`Devlin.Chang.Lee.ea.2018` chỉ thay các token được chọn bằng `<mask>` trong $80\%$ trường hợp, thay bằng một token từ vựng chọn ngẫu nhiên đều trong $10\%$ trường hợp, và giữ nguyên token gốc không đổi trong $10\%$ trường hợp còn lại. Hãy lập trình quy tắc 80 / 10 / 10 này trong `mask_tokens` và giải thích vì sao việc giữ $10\%$ không che cùng $10\%$ ngẫu nhiên lại buộc bộ mã hóa phải duy trì biểu diễn chính xác ngay cả tại *các token không mang nhãn `<mask>`*.
   :exlabel:`ex_encdec-masking-recipe`

<!--en:bf5e822e-->
2. **Mặt nạ đệm trên các batch chuỗi-sang-chuỗi có độ dài không đều.** Khi một batch chứa các chuỗi nguồn có độ dài biến thiên $(s_1, \dots, s_B) \le S$ và các chuỗi đích có độ dài $(t_1, \dots, t_B) \le T_{\textrm{dec}}$, ta cần ba mặt nạ logic: (a) mặt nạ đệm cho bộ mã hóa kích thước $(B, 1, S, S)$, (b) mặt nạ kết hợp nhân quả + đệm cho bộ giải mã kích thước $(B, 1, T_{\textrm{dec}}, T_{\textrm{dec}})$, và (c) mặt nạ chữ nhật đệm chuỗi nguồn cho chú ý chéo kích thước $(B, 1, T_{\textrm{dec}}, S)$. Hãy viết hàm trợ giúp `make_seq2seq_masks(src_len, tgt_len, S, T_dec)` tạo đủ cả ba mặt nạ trên và kiểm chứng rằng việc nối thêm các token đệm vào `src` trong `EncoderDecoder` không làm thay đổi các logit giải mã ở vùng không đệm.
   :exlabel:`ex_encdec-padding`

<!--en:546c2212-->
3. **Thay đổi tỷ lệ che mặt nạ $p$ trong MLM.** Hãy huấn luyện `MaskedLM` trong 2000 bước tại các tỷ lệ che $p \in \{0.05, 0.15, 0.30, 0.50\}$ rồi đánh giá cả bốn mô hình trên cùng tập kiểm định có $p = 0.15$ là `masked.val_dataloader()`. Tham số $p$ đánh đổi số lượng tín hiệu gradient có giám sát trong mỗi batch với lượng ngữ cảnh nguyên vẹn còn lại xung quanh từng vị trí bị che như thế nào?

<!--en:694750dc-->
4. **Chiều thời gian xuôi so với ngược trong mô hình nhân quả và mô hình hai chiều.** Một mô hình ngôn ngữ nhân quả xử lý văn bản từ trái sang phải ($x_1 \to x_n$). Hãy đảo ngược mọi cửa sổ byte trong `WikiText103` để mô hình nhân quả dự đoán từ phải sang trái ($x_n \to x_1$), huấn luyện trong 1000 bước, rồi so sánh mất mát kiểm định trung bình trên mỗi byte cùng đường cong `loss_by_position` của nó với mô hình nhân quả trái-sang-phải và với mô hình hai chiều `MaskedLM`. Vì sao tổng hợp lý logarit đồng thời $\sum_{t=1}^n \log P(x_t \mid \textrm{past})$ về mặt lý thuyết lại bất biến khi đảo ngược chiều thời gian, và mô hình hai chiều thu được lợi thế vượt lên trên cả hai mô hình một chiều từ đâu?
   :exlabel:`ex_encdec-times-arrow`

<!--en:3b90a346-->
5. **Căn chỉnh chú ý chéo định địa chỉ theo nội dung so với định địa chỉ theo vị trí.** Trong thí nghiệm đảo ngược chuỗi của ta, mọi chữ cái trong chuỗi ngẫu nhiên đều có thể lặp lại nên thông tin vị trí là bắt buộc để phân biệt các chữ cái trùng nhau. Hãy sửa `sample_batch` để mỗi chuỗi dài 12 ký tự là một hoán vị ngẫu nhiên của 12 chữ cái *đôi một phân biệt*, rồi huấn luyện `EncoderDecoder` sau khi đã gỡ bỏ số hạng vị trí khỏi lượt truyền xuôi của bộ mã hóa. Vì sao một bộ mã hóa 1 tầng không có embedding vị trí vẫn thất bại trên bài toán đảo ngược chuỗi ngay cả khi cả 12 chữ cái đều phân biệt, trong khi bài toán sắp xếp (xuất các chữ cái đầu vào theo thứ tự bảng chữ cái `a..p`) lại thành công mà không cần bất kỳ embedding vị trí nào ở bộ mã hóa?
   :exlabel:`ex_encdec-depth-heads`

<!--en:a50359ab-->
6. **Perceiver IO cho bài toán đảo ngược chuỗi-sang-chuỗi.** Perceiver IO :cite:`Jaegle.Borgeaud.Alayrac.ea.2022` ghép một `PerceiverEncoder` ($M$ truy vấn tiềm ẩn học được chú ý vào đầu vào $N$ token) với một **bộ giải mã** chú ý chéo, trong đó $N_{\textrm{out}}$ vector embedding vị trí đích $\mathbf{Q}_{\textrm{out}} \in \mathbb{R}^{N_{\textrm{out}} \times d}$ chú ý chéo vào $M$ vector tiềm ẩn $\mathbf{Z}^{(L)} \in \mathbb{R}^{B \times M \times d}$. Hãy xây dựng `PerceiverAutoencoder` mã hóa chuỗi 12 chữ cái thành $M \in \{2, 4, 8, 12\}$ vector tiềm ẩn ($d = 128$) và giải mã ra chuỗi đảo ngược chỉ trong một lượt đọc chú ý chéo song song duy nhất. Độ chính xác đảo ngược thay đổi ra sao theo kích thước nút thắt $M$?
   :exlabel:`ex_encdec-perceiver-reversal`

<!--en:34839f7f-->
[Thảo luận](https://d2l.discourse.group/t/36777)

<!--en:6048b93f-->
Bộ mã hóa hai chiều, bộ mã hóa–giải mã và chú ý chéo<br>**ba sơ đồ đấu nối khối · mô hình hóa ngôn ngữ có che mặt nạ · chú ý chéo chuỗi-sang-chuỗi · nút thắt tiềm ẩn Perceiver**

<!--en:8cdd20b6-->
::: {.slide title="Vì sao che mặt nạ nhân quả gây bất lợi khi đã biết trọn đầu vào"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:4999b5af-->
- **Khử nhập nhằng điền khuyết:** Trong `Homarus gammarus, known as _he European lobster`, tiền tố bên trái `known as ` cho phép hàng trăm cách điền tiếp, trong khi ngữ cảnh bên phải `he European` ghim chặt byte bị thiếu vào chữ `t` (xác suất $96\text{--}97\%$).

<!--en:37481860-->
- **Lợi ích từ ngữ cảnh hai phía:** Trên các cửa sổ byte WikiText-103, mất mát khôi phục một byte bị che giảm mạnh từ **$\sim 2.4\text{ nats}$** ở rìa cửa sổ chỉ có 1 phía ngữ cảnh xuống còn **$\approx 1.55\text{ nats}$** ở vùng giữa có đủ ngữ cảnh 2 phía.

<!--en:9dbc3829-->
::: {.slide title="Một khối Transformer, ba sơ đồ đấu nối chuẩn mực"}

<!--en:161e9166-->
[Phân loại kiến trúc]{.kicker}

<!--en:e2a20ee6-->
- **1. Chỉ bộ mã hóa (`is_causal=False`):** Mọi token chú ý tới mọi token xuyên suốt $L$ tầng trong một lượt truyền hai chiều duy nhất (BERT, RoBERTa, ViT).

<!--en:38126379-->
- **2. Chỉ bộ giải mã (`is_causal=True`):** Mỗi token chỉ chú ý tới các vị trí $j \le i$, xử lý cả đọc prompt lẫn sinh văn bản trong một chồng mạng đồng nhất (GPT, Llama 3, Qwen3).

<!--en:afac055b-->
- **3. Bộ mã hóa–giải mã:** Bộ mã hóa hai chiều ánh xạ chuỗi nguồn $\mathbf{X}_{\text{src}} \to \mathbf{H}_{\text{enc}}$, còn bộ giải mã nhân quả sinh $\mathbf{Y}_{\text{tgt}}$ đồng thời đọc $\mathbf{H}_{\text{enc}}$ qua **chú ý chéo** (Transformer 2017, T5, Whisper).

<!--en:e4c10e20-->
::: {.slide title="Bộ mã hóa hai chiều gỡ bỏ mặt nạ nhân quả" only="pytorch"}

<!--en:0cc5f3e5-->
[Lập trình bộ mã hóa]{.kicker}

<!--en:5f2336b2-->
Gỡ bỏ mặt nạ tam giác khỏi `d2l.TransformerBlock` biến chồng mạng nhân quả thành `TransformerEncoder`, ánh xạ một batch chỉ số token kích thước $(B, n)$ sang các biểu diễn ngữ cảnh hai chiều thuộc $\mathbb{R}^{B \times n \times d}$:

<!--en:97508c8c-->
Mỗi vector đầu ra $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ tóm tắt toàn bộ chuỗi từ góc nhìn của vị trí $i$; gộp qua các vị trí (gộp trung bình hoặc đọc tại chỉ số 0) tạo ra một vector embedding độ rộng cố định duy nhất cho mỗi tài liệu.

<!--en:0f63717e-->
::: {.slide title="Bộ mã hóa hai chiều gỡ bỏ mặt nạ nhân quả" only="jax"}

<!--en:0cc5f3e5-2-->
[Lập trình bộ mã hóa]{.kicker}

<!--en:5f2336b2-2-->
Gỡ bỏ mặt nạ tam giác khỏi `d2l.TransformerBlock` biến chồng mạng nhân quả thành `TransformerEncoder`, ánh xạ một batch chỉ số token kích thước $(B, n)$ sang các biểu diễn ngữ cảnh hai chiều thuộc $\mathbb{R}^{B \times n \times d}$:

<!--en:97508c8c-2-->
Mỗi vector đầu ra $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ tóm tắt toàn bộ chuỗi từ góc nhìn của vị trí $i$; gộp qua các vị trí (gộp trung bình hoặc đọc tại chỉ số 0) tạo ra một vector embedding độ rộng cố định duy nhất cho mỗi tài liệu.

<!--en:caa34b13-->
::: {.slide title="Cạm bẫy: vì sao không thể huấn luyện bộ mã hóa bằng mất mát token kế tiếp"}

<!--en:121d0f94-->
[Nguy cơ rò rỉ thông tin]{.kicker}

<!--en:1c3bfe33-->
- **Rò rỉ trực tiếp ngay ở tầng 1:** Truy vấn $t$ chú ý thẳng tới khóa $t+1$, sao chép luôn embedding mục tiêu $\mathbf{e}_{x_{t+1}}$ vào $\mathbf{h}_t^{(1)}$.

<!--en:d918912f-->
- **Rò rỉ bắc cầu ở tầng 2:** Ngay cả khi khóa cặp $(t, t+1)$, truy vấn $t$ ở tầng 2 vẫn chú ý tới vị trí $t+2$ (hoặc $t-1$) vốn đã đọc $x_{t+1}$ từ tầng 1.

<!--en:ba91b82b-->
- **Quy tắc:** Mọi token mục tiêu $x_i$ ($i \in \mathcal{M}$) bắt buộc phải được thay bằng `<mask>` ngay ở đầu vào trước tầng 1.

<!--en:938f758a-->
::: {.slide title="Mô hình hóa ngôn ngữ có che mặt nạ (MLM)"}

<!--en:270c247e-->
[Tiền huấn luyện hai chiều]{.kicker}

<!--en:ad1ada60-->
Được giới thiệu trong **BERT** (Devlin và cộng sự, 2018), **mô hình hóa ngôn ngữ có che mặt nạ** lấy mẫu ngẫu nhiên một tập con các vị trí $\mathcal{M} \subset \{1, \dots, n\}$ (với xác suất $p = 0.15$), thay mỗi $x_i$ ($i \in \mathcal{M}$) bằng chỉ số token chuyên dụng `<mask>` trong $\tilde{\mathbf{x}}$, và chỉ tính điểm mất mát entropy chéo trên *riêng* tập con bị che $\mathcal{M}$:

<!--en:89fea7c4-->
- **Che nhãn mục tiêu (`-100`):** Các vị trí không bị che ($i \notin \mathcal{M}$, chiếm $85\%$ số token) nhận nhãn mục tiêu `-100` để chúng đóng góp ngữ cảnh mà không cộng thêm các số hạng sao chép tầm thường vào hàm mất mát.

<!--en:8d8f3462-->
- **Đánh đổi hiệu quả sử dụng mẫu:** Mỗi cửa sổ huấn luyện chỉ giám sát $15\%$ số token của nó (khoảng $10$ trên $64$ byte), so với mức $100\%$ số token trong mạng GPT nhân quả.

<!--en:ac3a6af9-->
::: {.slide title="Đường cong mất mát hình chữ U qua các vị trí cửa sổ"}

<!--en:68ad9631-->
[Giá trị của ngữ cảnh hai phía]{.kicker}

<!--en:0eebc105-->
Đánh giá mô hình `MaskedLM` cấp độ byte 4 khối đã huấn luyện qua các vị trí cửa sổ $t \in \{0, \dots, 63\}$ tạo nên sự tương phản sắc nét với đường cong giảm đơn điệu của mô hình nhân quả:

<!--en:0b203097-->
- **Hồ sơ hình bồn tắm (chữ U) đối xứng:** Các vị trí phía trong ($t \in [16, 47]$) được hưởng cả ngữ cảnh trái lẫn phải, đạt mức mất mát trung bình phẳng **$\approx 1.55\text{ nats/byte}$** (độ chính xác khớp byte $\approx 53\%$).

<!--en:f174e77c-->
- **Phạt rìa biên tại $t = 0$ và $t = 63$:** Ở hai ranh giới cửa sổ nơi một phía ngữ cảnh bị cắt cụt, mất mát vọt lên **$2.36\text{--}2.44\text{ nats/byte}$** – định lượng rõ lợi thế $\sim 0.85\text{-nat}$ của việc có thêm phía ngữ cảnh thứ hai.

<!--en:3426b424-->
::: {.slide title="Cách ngữ cảnh bên phải hóa giải những chỗ khuyết nhập nhằng"}

<!--en:4c18e4bc-->
[Thăm dò định tính]{.kicker}

<!--en:c0941cc5-->
- Che lần lượt từng byte trong `'Homarus gammarus , known as the European lobster'` cho thấy cách cơ chế chú ý hai chiều dung hợp các ràng buộc chính tả từ cả bên trái lẫn bên phải:

<!--en:44b657f1-->
- Tại vị trí 28 (`known as _he European`), bộ mã hóa gán xác suất $96\text{--}97\%$ cho `'t'`; tại vị trí 22 (`kno_n as`), nó gán $47\text{--}66\%$ cho `'w'`.

<!--en:2fbf75f5-->
::: {.slide title="Cách ngữ cảnh bên phải hóa giải những chỗ khuyết nhập nhằng (tiếp)"}

<!--en:4c18e4bc-2-->
[Thăm dò định tính]{.kicker}

<!--en:e74d86d3-->
Đoạn mã thăm dò che từng byte một và in ra ba dự đoán hàng đầu của bộ mã hóa cho vị trí đó:

<!--en:d1b9c804-->
::: {.slide title="Căn chỉnh chuỗi-sang-chuỗi: đảo ngược chuỗi"}

<!--en:c119ee6c-->
[Bài đo chuẩn mã hóa–giải mã]{.kicker}

<!--en:943ce95e-->
- **Đầu vào giải mã có cưỡng bức giáo viên (`dec_in`):** Ghép `<bos>` (`id = 16`) vào đầu và dịch chuỗi đích đảo ngược sang phải một ô: `dec_in` $= (\texttt{<bos>}, x_T, \dots, x_2)$ dùng để dự đoán `tgt` $= (x_T, \dots, x_1)$.

<!--en:b08140a8-->
- **Căn chỉnh chuẩn xác tuyệt đối:** Để phát ra vị trí đích $t$, bộ giải mã phải truy xuất token nguồn ở vị trí $T - 1 - t$ (tức $x_{T - t}$) nằm dọc theo **đường chéo phụ** $(t, T - 1 - t)$.

<!--en:a3291564-->
::: {.slide title="Căn chỉnh chuỗi-sang-chuỗi: đảo ngược chuỗi (tiếp)"}

<!--en:c119ee6c-2-->
[Bài đo chuẩn mã hóa–giải mã]{.kicker}

<!--en:954cf6d9-->
Lấy mẫu một batch sẽ tạo chuỗi nguồn, bản đảo ngược làm chuỗi đích và chuỗi đầu vào giải mã đã dịch phải:

<!--en:7733238a-->
::: {.slide title="Khối giải mã: bổ sung thêm tầng con chú ý chéo"}

<!--en:f48e9797-->
[Giải phẫu khối giải mã]{.kicker}

<!--en:3d11f1ea-->
- Mỗi `DecoderBlock` chứa **ba** tầng con phần dư chuẩn hóa trước trên luồng đích $\mathbf{X} \in \mathbb{R}^{B \times T_{\text{dec}} \times d}$ khi biết biểu diễn nguồn đã mã hóa $\mathbf{H}_{\text{enc}} \in \mathbb{R}^{B \times T_{\text{src}} \times d}$:
  $$\mathbf{U} = \mathbf{X} + \mathrm{SelfAttn}_{\mathrm{causal}}(\mathrm{Norm}_1(\mathbf{X}))$$
  $$\mathbf{V} = \mathbf{U} + \mathrm{CrossAttn}(\mathrm{Norm}_2(\mathbf{U}), \mathbf{H}_{\mathrm{enc}}, \mathbf{H}_{\mathrm{enc}})$$
  $$\mathbf{Y} = \mathbf{V} + \mathrm{FFN}(\mathrm{Norm}_3(\mathbf{V}))$$

<!--en:d1eac44d-->
::: {.slide title="Lập trình DecoderBlock trong mã nguồn" only="pytorch"}

<!--en:ce0f4436-->
[Lập trình]{.kicker}

<!--en:89cbcf40-->
Lưu ý rằng `self_attention` áp dụng mặt nạ nhân quả trên tiền tố đích, trong khi `cross_attention` chú ý lên toàn bộ chuỗi nguồn đã mã hóa `enc` (chỉ dùng mặt nạ đệm nguồn tùy chọn `cross_mask`):

<!--en:801e2e2d-->
Trong suy luận tự hồi quy, `enc = self.encoder(src)` cùng các phép chiếu khóa–giá trị chú ý chéo của nó chỉ phụ thuộc vào chuỗi nguồn, nên có thể tính **đúng một lần cho mỗi prompt** rồi lưu đệm (hàm `reverse` của ta tính lại các phép chiếu này ở mỗi bước cho gọn mã; chỉ riêng bộ mã hóa chạy một lần).

<!--en:cbcbbb49-->
::: {.slide title="Lập trình DecoderBlock trong mã nguồn" only="jax"}

<!--en:ce0f4436-2-->
[Lập trình]{.kicker}

<!--en:89cbcf40-2-->
Lưu ý rằng `self_attention` áp dụng mặt nạ nhân quả trên tiền tố đích, trong khi `cross_attention` chú ý lên toàn bộ chuỗi nguồn đã mã hóa `enc` (chỉ dùng mặt nạ đệm nguồn tùy chọn `cross_mask`):

<!--en:801e2e2d-2-->
Trong suy luận tự hồi quy, `enc = self.encoder(src)` cùng các phép chiếu khóa–giá trị chú ý chéo của nó chỉ phụ thuộc vào chuỗi nguồn, nên có thể tính **đúng một lần cho mỗi prompt** rồi lưu đệm (hàm `reverse` của ta tính lại các phép chiếu này ở mỗi bước cho gọn mã; chỉ riêng bộ mã hóa chạy một lần).

<!--en:c4cc0fbc-->
::: {.slide title="Huấn luyện và giải mã tham lam trên bài toán đảo ngược chuỗi"}

<!--en:7c2cac5e-->
[Chuỗi-sang-chuỗi đầu-cuối]{.kicker}

<!--en:01bb59df-->
Huấn luyện mạng `EncoderDecoder` 1 khối trên các batch ngẫu nhiên mới gồm $128$ chuỗi kéo entropy chéo từ $\ln 16 \approx 2.77\text{ nats}$ xuống $0.002\text{ nats}$ sau $300$ bước, đạt độ khớp nguyên chuỗi $100\%$ trên $1{,}000$ chuỗi kiểm thử chưa từng gặp:

<!--en:0b5b3852-->
::: {.slide title="Kết hợp mặt nạ qua ba tầng chú ý"}

<!--en:1c82926c-->
[Quy tắc mặt nạ]{.kicker}

<!--en:ba807f98-->
- **1. Tự chú ý ở bộ mã hóa $(S \times S)$:** Mặt nạ đệm chuỗi nguồn ($j < s_b$).

<!--en:ca4a7f7f-->
- **2. Tự chú ý ở bộ giải mã $(T_{\text{dec}} \times T_{\text{dec}})$:** Tam giác dưới nhân quả $\land$ mặt nạ đệm chuỗi đích.

<!--en:88ab4966-->
- **3. Chú ý chéo $(T_{\text{dec}} \times S)$:** **Chỉ dùng** mặt nạ đệm chuỗi nguồn – không bao giờ áp mặt nạ nhân quả lên chú ý chéo, bởi ngay token đích $t = 0$ đã phải đọc token nguồn $S - 1$ tức thì.

<!--en:47901212-->
::: {.slide title="Cạm bẫy: trọng số chú ý chéo có phản ánh quy kết trực tiếp không?"}

<!--en:9b60c60d-->
[Cạm bẫy khả giải thích]{.kicker}

<!--en:1168a659-->
- **Khi bộ mã hóa không có tự chú ý (`without`, bản đồ nhiệt bên phải):** Ô mã hóa $j$ chỉ nắm giữ đúng token $x_j$, buộc chú ý chéo phải bám khít đường chéo phụ $(t, T-1-t)$ ($100\%$ số hàng).

<!--en:8289abf2-->
- **Khi bộ mã hóa có tự chú ý (`with`, bản đồ nhiệt bên trái):** Cả hai mô hình đều đạt độ chính xác đảo chuỗi $99.9\text{--}100\%$, thế nhưng chú ý chéo chỉ căn chỉnh theo đường chéo phụ trên ít tới $15\%\text{--}17\%$ số hàng vì tầng tự chú ý của bộ mã hóa đã có thể hoán vị hoặc gộp thông tin các token qua lại giữa các vị trí từ trước.

<!--en:8baa5017-->
::: {.slide title="Chú ý chéo trong vai trò nút thắt tiềm ẩn kích thước cố định"}

<!--en:05922e76-->
[Kiến trúc Perceiver]{.kicker}

<!--en:44e68c32-->
- **Tách chi phí tính toán khỏi độ dài đầu vào $N$:** Trong `CrossAttn`, độ dài chuỗi đầu ra bằng số lượng **truy vấn $M$** chứ không phải số lượng **khóa/giá trị $N$**.

<!--en:15e90338-->
- **Perceiver (Jaegle và cộng sự, 2021):** Dùng $M \ll N$ vector truy vấn tiềm ẩn học được $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ để chú ý chéo vào đầu vào dài $N$ token với thời gian **$O(M N d)$**, rồi chạy $L$ khối tự chú ý trên mảng tiềm ẩn ngắn đó trong thời gian **$O(L M^2 d)$** – xóa bỏ nút thắt bậc hai $O(L N^2 d)$.

<!--en:ffd2b380-->
::: {.slide title="Lập trình PerceiverEncoder trong mười dòng mã" only="pytorch"}

<!--en:cdeef85c-->
[Mã nguồn nút thắt tiềm ẩn]{.kicker}

<!--en:c99ec4e2-->
::: {.slide title="Lập trình PerceiverEncoder trong mười dòng mã" only="jax"}

<!--en:cdeef85c-2-->
[Mã nguồn nút thắt tiềm ẩn]{.kicker}

<!--en:9290867c-->
::: {.slide title="Lựa chọn giữa ba sơ đồ đấu nối trong các hệ thống hiện đại"}

<!--en:79da16e4-->
[Hướng dẫn quyết định kiến trúc]{.kicker}

<!--en:1208c7fa-->
- **Chỉ bộ mã hóa:** Ngữ cảnh 2 phía đầy đủ trong một lượt truyền song song duy nhất (tạo embedding, xếp hạng lại, ViT).

<!--en:57efd542-->
- **Chỉ bộ giải mã:** Tính mất mát trên $100\%$ số token mỗi lượt với một chồng mạng thống nhất và bộ nhớ đệm KV (LLM đa dụng, sinh mã, hội thoại).

<!--en:7a411dc2-->
- **Bộ mã hóa–giải mã:** Mã hóa một tín hiệu nguồn dài đúng một lần rồi giải mã các chuỗi đích gọn nhẹ qua chú ý chéo (nhận dạng tiếng nói Whisper, bộ lấy mẫu lại Perceiver).

<!--en:089fe715-->
::: {.slide title="Kiểm tra khái niệm: mặt nạ, độ phức tạp và lựa chọn sơ đồ đấu nối"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:6d48d68f-->
Hãy giải ba câu hỏi thiết kế kiến trúc sau:

<!--en:64f43024-->
1. **Đếm số cặp điểm chú ý của Perceiver:** Giả sử một mảng âm thanh hoặc hình ảnh có $N = 8{,}192$ token và một `PerceiverEncoder` sử dụng $M = 64$ vector tiềm ẩn học được cùng $L = 6$ khối tự chú ý tiềm ẩn. Hãy so sánh số cặp điểm chú ý trên mỗi đầu trong Perceiver với một bộ mã hóa tự chú ý toàn phần 6 tầng.

<!--en:2c2052fc-->
2. **Lưu đệm chú ý chéo:** Trong quá trình giải mã tự hồi quy $T_{\text{dec}} = 100$ token đích từ một chuỗi nguồn đã mã hóa dài $T_{\text{src}} = 1{,}000$, các phép chiếu khóa và giá trị chú ý chéo $\mathbf{H}_{\text{enc}}\mathbf{W}_k, \mathbf{H}_{\text{enc}}\mathbf{W}_v$ cần được tính bao nhiêu lần?

<!--en:8ef5f784-->
3. **Lựa chọn kiến trúc:** Bạn cần nhúng $50\text{ million}$ đoạn mô tả sản phẩm thành các vector $768$ chiều để phục vụ tìm kiếm láng giềng gần nhất. Bạn chọn sơ đồ đấu nối nào và vì sao?

<!--en:557b98b6-->
**Đáp án:**

<!--en:2fc3049d-->
1. **Bộ mã hóa toàn phần:** $6 \times 8192^2 \approx \mathbf{4.03 \times 10^8}$ cặp điểm/đầu. **Perceiver:** $64 \times 8192 + 6 \times 64^2 = 524{,}288 + 24{,}576 \approx \mathbf{5.49 \times 10^5}$ cặp điểm/đầu (**ít hơn $734\times$**).

<!--en:8dadebd0-->
2. **Đúng một lần**, nếu được lưu đệm ngay sau khi bộ mã hóa chạy xong, bởi $\mathbf{H}_{\text{enc}}$ không bao giờ thay đổi trong lúc các token đích được sinh ra (một vòng lặp ngây thơ như hàm `reverse` của ta mới tính lại chúng ở mọi bước).

<!--en:cad42121-->
3. **Chỉ bộ mã hóa:** mọi token đều hưởng trọn ngữ cảnh hai chiều, và mỗi đoạn mô tả được nhúng chỉ trong một lượt truyền xuôi song song duy nhất mà không cần vòng lặp giải mã tự hồi quy.

<!--en:80e112eb-->
::: {.slide title="Tóm tắt: bộ mã hóa, bộ giải mã và chú ý chéo"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:d63ef6ea-->
- **Bộ mã hóa hai chiều + MLM:** Tự chú ý không mặt nạ đọc trọn ngữ cảnh trái và phải; thay $15\%$ số token bằng `<mask>` giúp ngăn rò rỉ nhãn mục tiêu.

<!--en:5ec3ebfa-->
- **Chú ý chéo:** Bắc cầu nối giữa hai chồng mạng nguồn và đích riêng biệt ($\mathbf{Q}$ lấy từ đích, $\mathbf{K}, \mathbf{V}$ lấy từ $\mathbf{H}_{\text{enc}}$).

<!--en:7a591657-->
- **Nút thắt tiềm ẩn Perceiver:** $M \ll N$ truy vấn học được kéo chi phí chú ý từ $O(L N^2 d)$ xuống còn $O(M N d + L M^2 d)$.
