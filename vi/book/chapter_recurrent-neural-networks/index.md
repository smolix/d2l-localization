<!--en:37fbf7fc-->
# Mô hình chuỗi

<!--en:1940ee51-->
Sau hai chương dành cho dữ liệu ảnh, chúng ta khép lại phần này của cuốn sách bằng việc chuyển sang dữ liệu tuần tự. Mọi mô hình ta xây dựng từ đầu sách đến giờ đều kỳ vọng đầu vào có kích thước cố định, chẳng hạn một vector thuộc tính dạng bảng hay một lưới điểm ảnh kích thước $28 \times 28$, đồng thời xử lý từng mẫu một cách độc lập. Thế nhưng một câu văn, một bản ghi âm, một đoạn video hay một dòng số liệu cảm biến lại vận hành khác hẳn: độ dài của chúng thay đổi từ mẫu này sang mẫu khác, và các phần tử phụ thuộc chặt chẽ vào nhau cũng như vào đúng trật tự xuất hiện của chúng. Hãy xét câu mở đầu cuốn tiểu thuyết *The Time Machine* của H. G. Wells, tập dữ liệu xuyên suốt chương này: "The Time Traveller (for so it will be convenient to speak of him) was expounding a recondite matter to us." Để đoán được từ cuối cùng, người đọc phải đọc lần lượt mười chín từ đứng trước nó theo đúng thứ tự. Làm sao một mô hình duy nhất có thể đưa ra dự đoán đó khi đoạn văn bản đi trước có thể dài tùy ý?

<!--en:7115d391-->
Claude Shannon đã phát biểu câu hỏi này dưới dạng một trò chơi đoán chữ :cite:`Shannon.1951`, ước lượng mức độ khả đoán của tiếng Anh in ấn bằng cách yêu cầu người đọc đoán từng ký tự tiếp theo của một đoạn văn. Một *mô hình ngôn ngữ* cũng chơi đúng trò chơi đó: nó gán xác suất cho *token* kế tiếp (dù là ký tự, từ con hay từ nguyên vẹn) khi biết chuỗi token đi trước, và có thể sinh văn bản mới bằng cách đưa chính token vừa chọn quay trở lại làm đầu vào cho bước kế tiếp.

<!--en:82f17362-->
Vì phần lịch sử đã đọc dài thêm sau mỗi bước, việc giới hạn sự quan sát trong một cửa sổ cố định gồm vài token gần nhất sẽ vứt bỏ toàn bộ thông tin xa hơn về trước. Ngược lại, một *mạng nơ-ron hồi tiếp* (RNN) duy trì một *trạng thái ẩn* có kích thước cố định nhằm tóm lược chuỗi đã đọc tính đến hiện tại, cập nhật trạng thái đó bằng cùng một bộ tham số sau mỗi token. Ngay cả khi các mô hình ngôn ngữ lớn hiện đại thay thế phép hồi tiếp bằng cơ chế chú ý (:numref:`chap_attention`) hoặc các mô hình không gian trạng thái có cấu trúc (:numref:`chap_modern_rnn`), những bộ phận cốt lõi của chương này – tách token từ con, đánh giá bằng perplexity và số bit trên mỗi byte, cùng giải mã tự hồi quy – vẫn giữ nguyên giá trị.

<!--en:72abfdcf-->
Chúng ta mở đầu bằng việc thiết lập bài toán dự báo chuỗi tự hồi quy và quan sát vì sao quá trình sinh tự do nhiều bước lại suy giảm chất lượng nhanh hơn hẳn dự đoán một bước (:numref:`sec_sequence`). Tiếp theo, ta chuyển văn bản thô thành chuỗi token từ con thông qua thuật toán Byte Pair Encoding ở mức byte (:numref:`sec_text-sequence`), rồi dựng các mô hình ngôn ngữ $n$-gram dựa trên đếm tần suất song hành cùng hai thước đo perplexity và số bit trên mỗi byte (:numref:`sec_language-model`). Sau đó, ta xây dựng công thức và lập trình mô hình ngôn ngữ mạng nơ-ron hồi tiếp cả từ đầu lẫn bằng API bậc cao (:numref:`sec_rnn`), ổn định hóa quá trình huấn luyện nhờ gọt gradient và đối chiếu các biểu diễn học được với mô hình $n$-gram Kneser–Ney. Cuối cùng, :numref:`sec_bptt` thiết lập giải thuật lan truyền ngược qua thời gian để lý giải vì sao gradient của RNN thuần túy bị triệt tiêu hoặc bùng nổ, còn :numref:`sec_decoding` nghiên cứu tìm kiếm tham lam, tìm kiếm chùm và các phương pháp lấy mẫu cắt cụt đuôi để sinh văn bản.

<!--en:a013cd3a-->
Mô hình chuỗi và mạng nơ-ron hồi tiếp<br>**tự hồi quy · tách token từ con BPE · mô hình ngôn ngữ · perplexity và số bit trên mỗi byte · RNN · BPTT · giải mã**

<!--en:15ff545e-->
::: {.slide title="Vì sao mô hình truyền thẳng kích thước cố định thất bại trên dữ liệu chuỗi"}

<!--en:25d9aa8a-->
[Động lực và bài toán cốt lõi]{.kicker}

<!--en:25f13b36-->
- **Ngữ cảnh nhân quả không bị chặn:** Hoàn thành câu mở đầu dài 20 từ trong *The Time Machine* của H. G. Wells đòi hỏi tích hợp mười chín từ đứng trước theo đúng trật tự thời gian.

<!--en:80079357-->
- **Bùng nổ tổ hợp ngữ cảnh:** Theo dõi 20 token trên bộ từ vựng 1024 token tạo ra $1024^{20} \approx 10^{60}$ ngữ cảnh; ngay cả với bộ ba từ dài 3 từ ($n = 3$), $87\%$ số bộ ba trên tập kiểm định chưa từng xuất hiện lúc huấn luyện.

<!--en:c4c68f58-->
- **Nén vào trạng thái hữu hạn:** Mô hình chuỗi phải nén tiền tố dài tùy ý $x_{<t} = (x_1, \ldots, x_{t-1})$ vào một biểu diễn kích thước cố định với số lượng tham số không đổi và chi phí tính toán $O(1)$ mỗi bước.

<!--en:281e28aa-->
::: {.slide title="Lộ trình chương thứ §{num:chap_rnn}: từ chuỗi thời gian đến giải mã"}

<!--en:b514d0e1-->
[Tiến trình kiến trúc]{.kicker}

<!--en:4701a887-->
- **Dữ liệu và biểu diễn (§§{sec_sequence}–§{num:sec_text-sequence}):** Thiết lập tự hồi quy theo quy tắc dây chuyền (cửa sổ $m$ bước so với trạng thái tiềm ẩn $\mathbf{h}_t$) và chuyển chuỗi UTF-8 thô thành định danh từ con qua Byte Pair Encoding (BPE) có tiền tách từ.

<!--en:829fa6e4-->
- **Chấm điểm xác suất và RNN (§§{sec_language-model}–§{num:sec_rnn}):** Đo chuẩn $n$-gram Kneser–Ney theo đơn vị bit trên byte ($\textrm{bpb}$) bất biến với bộ tách token, rồi thay bảng đếm bằng ô hồi tiếp $\tanh$ chia sẻ trọng số được ổn định hóa bằng gọt gradient toàn cục.

<!--en:ce722e62-->
- **Phân bổ tín hiệu học và giải mã (§§{sec_bptt}–§{num:sec_decoding}):** Thiết lập lan truyền ngược qua thời gian (BPTT) để giải thích hiện tượng triệt tiêu hoặc bùng nổ gradient, đồng thời so sánh tìm kiếm chùm với các bộ lấy mẫu cắt cụt đuôi ($\text{top-}k$, $\text{top-}p$, $\text{min-}p$).

<!--en:a94c4ee8-->
::: {.slide title="Mốc thực nghiệm đầu-cuối trên tiểu thuyết của Wells"}

<!--en:4ed205ed-->
[Điểm neo thực nghiệm]{.kicker}

<!--en:de6cf1d0-->
- **Độ trôi sinh nhiều bước và nén từ con (§§{sec_sequence}–§{num:sec_text-sequence}):** Mô hình AR($4$) tuyến tính đạt MSE 1 bước bằng $0.05$ trên sóng sin có nhiễu nhưng suy giảm gấp $5\times$ lên $0.25$ khi cuộn tự do 64 bước; BPE-1024 nén *The Time Machine* về $2.72$ byte/token mà không phát sinh từ ngoài từ vựng.

<!--en:ae1ca8a4-->
- **Mô hình đếm so với mô hình ngôn ngữ nơ-ron (§§{sec_language-model}–§{num:sec_rnn}):** Kneser–Ney kéo PPL trigram mức từ giảm từ $2{,}481 \to 300$ ($1.90$ bpb trên văn bản chữ thường BPE-1024); trên văn bản thô, `RNNLMScratch` có gọt gradient (trạng thái $512$ byte, $89\%$ tham số nằm ở hai tầng từ vựng) đạt $2.12$ bpb, bám sát trigram Kneser–Ney ($2.09$).

<!--en:fc45e067-->
- **Chân trời gradient và sinh văn bản (§§{sec_bptt}–§{num:sec_decoding}):** Dù bán kính phổ $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$, hệ số co của $\tanh'$ ($\approx 0.27$) vẫn làm gradient suy giảm xuống dưới $1\%$ chỉ trong $8$ bước; các bộ lấy mẫu cắt cụt đuôi khôi phục `distinct-3` $\approx 0.99$.

<!--en:d709b8c3-->
::: {.slide title="Kiểm tra khái niệm: thiết kế mô hình ngôn ngữ đầu-cuối"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:8c949491-->
Trước khi đi vào §{sec_sequence}, hãy kiểm tra cách các thành phần trong luồng mô hình hóa chuỗi tương tác với nhau:

<!--en:1974da16-->
1. **Bộ tách token so với perplexity:** Mô hình A dùng bộ từ vựng 27 ký tự và đạt perplexity kiểm tra $\textrm{PPL} = 6.5$. Mô hình B dùng bộ từ vựng BPE 1024 token ($2.78$ byte/token) và đạt $\textrm{PPL} = 60.0$. Mô hình nào nén văn bản kiểm tra tốt hơn khi đo bằng số bit trên mỗi byte?

<!--en:d54e0235-->
2. **Bộ nhớ trạng thái so với độ dài chuỗi:** Một mạng RNN một tầng kiểu `float32` với $h = 128$ nút ẩn cần bao nhiêu byte bộ nhớ trạng thái ẩn để xử lý một cửa sổ 32 token so với một cuốn sách dài 1 000 000 token?

<!--en:37fb2086-->
3. **Độ lệch giữa huấn luyện và suy luận:** Vì sao một mô hình tự hồi quy có thể đạt mất mát entropy chéo 1 bước rất thấp trong quá trình huấn luyện theo teacher forcing nhưng lại suy biến thành văn bản lặp từ hoặc lạc đề khi sinh tự do?

<!--en:557b98b6-->
**Đáp án:**

<!--en:a024acd9-->
1. **Mô hình B thắng:** Mô hình ký tự A (1 byte/ký tự) tốn $\log_2(6.5) / 1.0 \approx 2.70$ bit/byte, trong khi mô hình BPE B chỉ tốn $\log_2(60.0) / 2.78 \approx 5.91 / 2.78 \approx 2.13$ bit/byte. Không thể so sánh trực tiếp perplexity thô giữa các độ mịn tách token khác nhau.

<!--en:d70b9865-->
2. **Bằng hệt nhau ($512$ byte):** $128 \times 4\text{ bytes} = 512\text{ bytes}$ cho mỗi chuỗi bất kể độ dài $T$, bởi $\mathbf{h}_t$ ghi đè trực tiếp lên $\mathbf{h}_{t-1}$ ở mỗi bước.

<!--en:41617665-->
3. **Thiên kiến phơi nhiễm và tích lũy sai số khi cuộn:** Teacher forcing luôn cấp tiền tố thực $x_{<t}$, trong khi lúc sinh tự do mô hình phải ăn lại các token tự lấy mẫu $\hat{x}_t$; chỉ một token xác suất thấp ở đuôi hoặc một chu kỳ tất định cũng đủ đẩy trạng thái $\mathbf{h}_t$ trượt ra ngoài phân phối huấn luyện.

<!--en:e6e88fe1-->
::: {.slide title="Ý chính: luồng xây dựng mô hình chuỗi"}

<!--en:1038e504-->
[Tổng hợp chương]{.kicker}

<!--en:91bc384f-->
- **Từ con vạn năng và thước đo bất biến (§§{sec_text-sequence}–§{num:sec_language-model}):** BPE mức byte có tiền tách từ xóa bỏ hoàn toàn token `<unk>` đồng thời dành riêng các định danh đặc biệt nằm trên $|\mathcal{V}_{\textrm{BPE}}|$; số bit trên mỗi byte ($\textrm{bpb}$) đặt mọi cách tách token lên chung một thang nén không mất dữ liệu.

<!--en:8f4729de-->
- **Hồi tiếp bộ nhớ hằng số và BPTT (§§{sec_rnn}–§{num:sec_bptt}):** Bộ trọng số chia sẻ cập nhật trạng thái kích thước cố định $\mathbf{H}_t \in \mathbb{R}^{b \times h}$ với chi phí $O(1)$ mỗi bước; BPTT cắt xén giới hạn bộ nhớ ở $O(T_0 bh)$ và gọt chuẩn gradient toàn cục ngăn các bước cập nhật bùng nổ.

<!--en:c62b15e0-->
- **Giải mã tự hồi quy có kiểm soát (§{sec_decoding}):** Tìm kiếm chùm có chuẩn hóa độ dài phục vụ các tác vụ có ràng buộc, trong khi nhiệt độ kết hợp cắt cụt đuôi $\text{top-}p / \text{min-}p$ xóa bỏ vòng lặp lặp từ khi sinh văn bản mở.
