<!--en:7902ddfd-->
# Đọc thêm

<!--en:66927834-->
Các kiến trúc được xây dựng trong chương này đều chia sẻ chung một bản thiết kế: luồng phần dư chuẩn hóa trước (:numref:`sec_transformer-block`), cơ chế chú ý đa đầu nhân quả hoặc hai chiều (:numref:`sec_gpt`, :numref:`sec_transformer`), bộ nhớ đệm khóa–giá trị được nén theo số đầu chú ý, theo token hoặc theo kênh (:numref:`sec_kv-cache`), cùng các tầng truyền xuôi được mở rộng quy mô hoặc theo lối đặc (:numref:`sec_scaling-laws`) hoặc thông qua định tuyến chuyên gia thưa (:numref:`sec_moe`). Mục này điểm qua những biến thể kiến trúc quan trọng và các hướng nghiên cứu phát triển dựa trên nền tảng đó.

<!--en:caa58cfa-->
## Vị trí đặt chuẩn hóa và các biến thể luồng phần dư

<!--en:85ee2203-->
Chuẩn hóa trước (đặt `RMSNorm` ngay trước mỗi tầng con) là lựa chọn mặc định trong hầu hết các mô hình Transformer hiện đại vì nó bảo toàn đường đồng nhất không suy hao từ đầu ra truyền ngược về tận tầng đầu tiên (:numref:`sec_transformer-block`). Tuy nhiên trong những mô hình rất sâu hoặc các đợt huấn luyện dài ở FP16/BF16, luồng phần dư không được chuẩn hóa có thể tích lũy chuẩn kích hoạt rất lớn dọc theo chiều sâu, đồng thời độ lớn điểm chú ý có thể trôi dần lên cao cho tới khi hàm softmax bị bão hòa. Hai họ cải tiến dưới đây giải quyết vấn đề này (:numref:`fig_norm-taxonomy`):

<!--en:70d88e79-->
![Bốn cách đặt phép chuẩn hóa xung quanh một tầng con $f$: post-LN chuẩn hóa trực tiếp luồng phần dư; pre-LN chỉ chuẩn hóa đầu vào của tầng con; chuẩn hóa sau tầng con (OLMo 2) chỉ chuẩn hóa đầu ra của tầng con trước khi cộng trả lại vào luồng chính; Peri-LN (Sandwich-LN, Gemma 3) chuẩn hóa cả đầu vào lẫn đầu ra của tầng con.](../img/mdl-transformers-norm-taxonomy.svg)

<!--en:ee13b226-->
- **Chuẩn hóa đầu ra tầng con (Sandwich-LN / Peri-LN) và các biến thể chuẩn hóa sau.** Chuẩn hóa cả đầu vào lẫn đầu ra của mỗi tầng con ($x + \operatorname{Norm}(f(\operatorname{Norm}(x)))$) giúp chặn độ lớn của từng lượng cập nhật phần dư trong khi vẫn giữ nguyên vẹn kết nối tắt đồng nhất, khuôn mẫu được áp dụng trong CogView :cite:`Ding.Yang.Hong.ea.2021` và Gemma 2/3 :cite:`Gemma.Team.2024,Gemma.Team.2025`. Ngược lại, OLMo 2 :cite:`OLMo.2025` dời RMSNorm ra phía đầu ra của mỗi tầng con ($x + \operatorname{Norm}(f(x))$) và kết hợp cùng QK-Norm, giúp kìm hãm sự phình to của luồng phần dư mà không chắn ngang đường đồng nhất bằng một phép chuẩn hóa đặt sau phép cộng.

<!--en:98fd5eb8-->
- **Chuẩn hóa truy vấn–khóa (QK-Norm).** Áp dụng RMSNorm lên truy vấn và khóa trên từng đầu chú ý trước khi tính $QK^\top / \sqrt{d_h}$ (:numref:`subsec_qk-norm`) giúp chặn cứng các logit trước softmax theo bất đẳng thức Cauchy–Schwarz bất kể luồng phần dư tăng trưởng ra sao :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`. Kỹ thuật này đã trở thành tiêu chuẩn trong ViT-22B, Gemma 3, Qwen3 và OLMo 2.

<!--en:e0c720ff-->
- **Chuẩn hóa sau co giãn theo chiều sâu và kẹp mềm logit.** DeepNorm :cite:`Wang.Ma.Dong.ea.2024` giữ nguyên khối Post-LN nhưng nhân trọng số nhánh tắt lên theo hằng số phụ thuộc tường minh vào chiều sâu, $\operatorname{Norm}(\alpha x + f(x))$ với $\alpha = (2L)^{1/4}$, đồng thời thu nhỏ khởi tạo trọng số của nhánh tính toán theo hệ số $\beta = (8L)^{-1/4}$. Cả hai thao tác giữ cho mỗi lượng cập nhật luôn nhỏ so với luồng chính, giúp ổn định các mạng Transformer Post-LN sâu tới 1000 tầng. Theo một hướng khác, Gemma 2 chặn các logit chú ý và logit đầu ra cuối bằng hàm kẹp mềm tanh trơn ($c \tanh(z / c)$), dù trong các mô hình mới hơn QK-Norm phần lớn đã thay thế kỹ thuật kẹp mềm logit chú ý.

<!--en:9ff7da3e-->
## Mạng truyền xuôi và hàm kích hoạt

<!--en:d954cc7d-->
Kiến trúc Transformer nguyên bản dùng mạng truyền xuôi ReLU hai ma trận có độ rộng trung gian $d_{\textrm{ff}} = 4d$ :cite:`Vaswani.Shazeer.Parmar.ea.2017`. GPT-2 và BERT thay ReLU bằng GELU :cite:`Hendrycks.Gimpel.2016`. Tiếp nối công trình của :citet:`Shazeer.2020`, hầu hết các mô hình ngôn ngữ hiện đại đều dùng đơn vị tuyến tính có cổng :cite:`Dauphin.Fan.Auli.ea.2017`, hoặc **SwiGLU** (cổng SiLU) hoặc **GeGLU** (cổng GELU), với độ rộng trung gian $d_{\textrm{ff}} \approx \frac{8}{3}d$ được làm tròn về bội số thân thiện phần cứng của 128 hoặc 256 sao cho ba ma trận chiếu ($W_{\textrm{gate}}, W_{\textrm{up}}, W_{\textrm{down}}$) khớp đúng ngân sách tham số và số FLOP cỡ $8d^2$ của mạng FFN không cổng độ rộng $4d$ (:numref:`sec_transformer-block`). Ở những độ rộng cực lớn, **các khối Transformer song song** (PaLM :cite:`chowdhery2022palm`, ViT-22B :cite:`Dehghani.Djolonga.Mustafa.ea.2023`) tính cơ chế chú ý và mạng FFN song song từ cùng một đầu vào đã chuẩn hóa ($x + \operatorname{Attn}(\operatorname{Norm}(x)) + \operatorname{FFN}(\operatorname{Norm}(x))$), cho phép gộp các phép chiếu đầu vào của cả chú ý lẫn FFN vào một phép nhân ma trận lớn duy nhất.

<!--en:0ca03e62-->
## Suy luận ngữ cảnh dài và nén bộ nhớ đệm

<!--en:f2465935-->
Vì giai đoạn giải mã bị giới hạn bởi băng thông bộ nhớ (:numref:`subsec_kv-cache-prefill-decode`), giảm lưu lượng truy cập bộ nhớ đệm khóa–giá trị là bài toán trọng tâm để phục vụ suy luận hiệu quả:

<!--en:bfef77ed-->
- **Chú ý truy vấn theo nhóm và chú ý tiềm ẩn đa đầu.** Chú ý đa truy vấn (MQA) :cite:`Shazeer.2019` và chú ý truy vấn theo nhóm (GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` chia sẻ chung các đầu khóa và giá trị cho từng nhóm đầu truy vấn (:numref:`sec_kv-cache-reduction`). **Chú ý tiềm ẩn đa đầu (MLA)**, được giới thiệu trong DeepSeek-V2 :cite:`DeepSeek-AI.2024` và tiếp tục dùng trong DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024`, tổng quát hóa kỹ thuật nén KV hạng thấp (:numref:`subsec_kv-cache-low-rank`) bằng cách chiếu đồng thời khóa và giá trị vào chung một vector tiềm ẩn số chiều thấp $c_t^{\textrm{KV}} \in \mathbb{R}^{d_c}$ ($d_c \ll H d_h$) lưu trong bộ nhớ đệm, đi kèm một vector khóa RoPE ít chiều tách rời để mã hóa vị trí quay vẫn tương thích với phép hấp thụ trọng số trong lúc giải mã.

<!--en:0dafd3cd-->
- **Cửa sổ trượt, điểm hút chú ý và chồng mạng lai.** Giữ lại vài token đầu tiên của prompt bên cạnh cửa sổ cuốn chiếu gồm các token gần nhất (**StreamingLLM** :cite:`Xiao.Tian.Chen.ea.2024`, :numref:`subsec_kv-cache-sinks`) giúp bảo toàn chất lượng sinh văn bản trong suy luận luồng liên tục, bởi mẫu số của hàm softmax có chỗ giải tỏa phần khối lượng xác suất dư thừa vào các token "điểm hút" ở đầu chuỗi. Nhiều kiến trúc gần đây đan xen các tầng chú ý cửa sổ trượt cục bộ với các tầng chú ý nhân quả toàn cục (cứ năm tầng cục bộ lại có một tầng toàn cục trong Gemma 3, hoặc xen kẽ chẵn lẻ trong gpt-oss), hay đan xen các tầng chú ý với các tầng không gian trạng thái / hồi tiếp thời gian tuyến tính (:numref:`chap_modern_rnn`).

<!--en:776959da-->
- **Giải mã suy đoán.** Vì kiểm chứng song song $m$ token ứng viên tốn chi phí băng thông bộ nhớ gần như ngang bằng với giải mã một token đơn lẻ (:numref:`subsec_kv-cache-prefill-decode`), **giải mã suy đoán** (speculative decoding) :cite:`Leviathan.Kalman.Matias.2023,Chen.Borgeaud.Irving.ea.2023` dùng một mô hình nháp tốc độ cao (hoặc các đầu dự đoán đa token gắn thêm trên mô hình đích) để đề xuất $m$ token rồi kiểm chứng tất cả chỉ trong một lượt truyền xuôi duy nhất của mô hình đích thông qua quy tắc lấy mẫu bác bỏ bảo toàn chính xác phân phối đầu ra của mô hình đích.

<!--en:777177e0-->
## Bộ mã hóa, chú ý chéo và mạng xương sống thị giác

<!--en:cdf6bdea-->
- **Bộ mã hóa hai chiều và truy hồi thông tin.** Trong khi các bộ giải mã nhân quả thống trị tác vụ sinh văn bản mở, bộ mã hóa hai chiều (:numref:`sec_transformer`) vẫn là chủ lực cho nhúng văn bản đặc, xếp hạng lại và phân loại cấp độ token. RoBERTa :cite:`Liu.Ott.Goyal.ea.2019` và DeBERTa :cite:`He.Liu.Gao.ea.2021` tinh chỉnh công thức tiền huấn luyện MLM của BERT, còn ModernBERT :cite:`Warner.Chaffin.Clavie.ea.2024` đưa trọn bộ chồng kỹ thuật hiện đại gồm chuẩn hóa trước, RoPE, SwiGLU và FlashAttention không đệm vào bộ mã hóa hai chiều.

<!--en:b9998588-->
- **Vision Transformer và các kiến trúc lai phân cấp.** Huấn luyện hiệu quả ViT ở quy mô dữ liệu vừa phải dựa trên tăng cường dữ liệu và điều chuẩn mạnh (DeiT :cite:`touvron2021training`), tự giám sát bằng dự đoán mảnh ảnh bị che (MAE :cite:`he2022masked`) hoặc tự chưng cất (DINOv2 :cite:`Oquab.Darcet.Moutakanni.ea.2024`), cùng embedding vị trí quay hai chiều. Đối với các bài toán dự đoán đặc (phát hiện vật thể, phân vùng ảnh) đòi hỏi bản đồ đặc trưng đa tỷ lệ, Swin Transformer :cite:`liu2021swin` giới hạn tự chú ý trong các cửa sổ 2D cục bộ có dịch chuyển qua một tháp phân cấp, trong khi ConvNeXt :cite:`liu2022convnet` chuyển ngược các lựa chọn thiết kế khối Transformer về lại mạng tích chập tách chiều sâu thuần túy.

<!--en:66531f99-->
## Quy luật mở rộng quy mô và thiết kế hỗn hợp chuyên gia

<!--en:cfbf9027-->
- **Mở rộng tối ưu tính toán so với mở rộng có xét chi phí suy luận.** :citet:`kaplan2020scaling` lần đầu thiết lập quy luật hàm lũy thừa của mất mát entropy chéo trong mô hình ngôn ngữ theo kích thước mô hình $N$, kích thước tập dữ liệu $D$ và ngân sách tính toán $C$. :citet:`hoffmann2022training` (Chinchilla) chứng minh qua các đường cong IsoFLOP rằng mất mát huấn luyện đạt cực tiểu dưới ngân sách tính toán tiền huấn luyện cố định khi $N$ và $D$ mở rộng theo cùng tỷ lệ ($D \approx 20 N$). Các mô hình trọng số mở hiện đại (như Llama 3 8B huấn luyện trên 15T token, hay Qwen3) chủ ý huấn luyện các mô hình nhỏ vượt xa tỷ lệ Chinchilla (:numref:`sec_scaling-laws`) nhằm khấu hao chi phí tiền huấn luyện vào tổng chi phí suy luận suốt vòng đời vận hành :cite:`Sardana.Portes.Doubov.ea.2024`.

<!--en:bca33215-->
- **Hỗn hợp chuyên gia thưa.** Phát triển từ cơ chế cổng có nhiễu Top-$K$ :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`, GShard :cite:`Lepikhin.Lee.Xu.ea.2021` và Switch Transformer :cite:`fedus2022switch`, các mô hình MoE hiện đại khác nhau chủ yếu ở độ mịn của chuyên gia (:numref:`sec_moe`): Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` định tuyến mỗi token tới 2 trong 8 chuyên gia có độ rộng đầy đủ, trong khi Qwen3 :cite:`Yang.Li.Yang.ea.2025` và DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` chọn 8 trong số hơn một trăm chuyên gia hẹp. DeepSeek-V3 còn bổ sung một chuyên gia dùng chung luôn kích hoạt :cite:`Dai.Deng.Zhao.ea.2024` và cân bằng tải chủ yếu bằng hệ số điều chỉnh động trên từng chuyên gia của bộ định tuyến :cite:`Wang.Gao.Zeng.ea.2024`, chỉ giữ lại một số hạng phạt phụ trợ rất nhỏ. Các bản checkpoint đặc cũng có thể được chuyển đổi thành mô hình MoE thông qua **nâng cấp thưa** (sparse upcycling) :cite:`Komatsuzaki.Puigcerver.Lee-Thorp.ea.2023`, khởi tạo từng chuyên gia từ mạng FFN đặc đã huấn luyện trước khi tiếp tục tiền huấn luyện.

<!--en:1a8fd496-->
[Thảo luận](https://d2l.discourse.group/t/36853)
