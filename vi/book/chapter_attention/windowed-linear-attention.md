<!--en:2665d492-->
# Chú ý cửa sổ trượt và chú ý tuyến tính

<!--en:41521434-->
Các nhân hợp nhất (:numref:`sec_attention-at-scale`) loại bỏ được ma trận điểm số trung gian kích thước $O(n^2)$, nhưng cả số lượng phép tính $\Theta(n^2 d)$ FLOP lẫn bộ nhớ đệm khóa–giá trị của chúng vẫn tăng theo độ dài chuỗi $n$. Tuy nhiên, khi xử lý một văn bản dài 100 000 token, phần lớn các token chủ yếu phụ thuộc vào ngữ cảnh cục bộ và chỉ thỉnh thoảng mới có những phép tra cứu thực sự cần truy xuất tầm xa.

<!--en:db30ddfc-->
Hai chiến lược kiến trúc chính giúp giảm chi phí tính toán của cơ chế chú ý xuống $O(n)$:

<!--en:be450e5b-->
1. **Chú ý cửa sổ trượt** (sliding-window attention) :cite:`child2019generating,beltagy2020longformer` giới hạn mỗi truy vấn chỉ nhìn vào $w$ khóa gần nhất, giảm khối lượng tính toán mỗi tầng xuống $O(nw)$ và chặn trên bộ nhớ đệm khóa–giá trị ở mức $w$ token.

<!--en:44fd3ece-->
2. **Chú ý tuyến tính** (linear attention) :cite:`Katharopoulos.Vyas.Pappas.ea.2020` thay hạt nhân softmax $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ bằng một hạt nhân phân tích nhân tử $\phi(\mathbf{q})^\top \phi(\mathbf{k})$, cho phép cộng dồn các khóa và giá trị vào một ma trận trạng thái hồi tiếp kích thước cố định $d_h \times d_v$.

<!--en:535cd64b-->
Cả hai hướng tiếp cận đều tính một hàm khác với chú ý softmax dày đặc. Mục này phân tích cách cửa sổ trượt đánh đổi tầm vươn một bước lấy độ thưa theo ô, xây dựng các dạng song song, hồi tiếp và chia khúc của chú ý tuyến tính, đồng thời minh họa vì sao các ánh xạ đặc trưng phân tích nhân tử lại thiếu đi cơ chế nhiệt độ làm sắc nhọn của softmax.

<!--en:bb9568e1-->
## Chú ý cửa sổ trượt

<!--en:f7acf14d-->
### Mặt nạ dải băng

<!--en:095cd014-->
Trong *chú ý cửa sổ trượt* nhân quả có bề rộng $w$, truy vấn $i$ chỉ chú ý tới khóa $j$ nếu $j \le i$ và $i - j < w$. Phép hội giữa tính nhân quả và tính cục bộ này thay tam giác dưới gồm $n(n+1)/2$ cặp hoạt động bằng một dải băng chéo chứa tối đa $nw$ cặp:

<!--en:f90d5f37-->
### Mở rộng vùng tiếp nhận theo độ sâu

<!--en:32100ae2-->
Giống hệt như các tầng tích chập xếp chồng mở rộng vùng tiếp nhận theo độ sâu (:numref:`chap_cnn`), việc xếp chồng $L$ tầng cửa sổ trượt có bề rộng $w$ cho phép thông tin lan truyền lùi tối đa $w - 1$ bước qua mỗi tầng, tạo ra vùng tiếp nhận lý thuyết rộng

<!--en:1878f4e7-->
token. Ví dụ, Mistral 7B v0.1 :cite:`Jiang.Sablayrolles.Mensch.ea.2023` sử dụng $w = 4{,}096$ qua $L = 32$ tầng, bao phủ tối đa $131{,}041$ token. Tuy nhiên, tầm vươn lý thuyết khác hẳn với truy xuất trực tiếp: trong khi tự chú ý đầy đủ kết nối hai token bất kỳ chỉ trong một bước nhảy, một chồng các tầng cửa sổ cần tới $\lceil \Delta / (w - 1) \rceil$ bước chuyển tiếp tuần tự qua các tầng để truyền đạt một thông tin đi qua khoảng cách $\Delta$. Hơn nữa, thông tin chuyển tiếp còn bị pha loãng sau mỗi bước nhảy. :numref:`fig_window-receptive-field` minh họa trường hợp nhỏ nhất: dưới phép lấy trung bình đều trong cửa sổ ($w = 4$, $L = 4$), một token nằm ở biên $\Delta = 12$ đi tới đích dọc theo một đường duy nhất gồm bốn bước nhảy với trọng số $(1/4)^4 = 1/256$, so với mức $1/13$ trong một tầng toàn cục duy nhất.

<!--en:ed7cdccc-->
![Các cửa sổ xếp chồng so với một tầng toàn cục. Bên trái: với bốn tầng cửa sổ bề rộng $w = 4$, đầu ra ở góc trên bên phải phụ thuộc vào một hình nón các vị trí trước đó, và đầu vào cách lùi $\Delta = 12$ vị trí chỉ tới được đích qua một đường duy nhất gồm bốn bước nhảy (màu xanh dương) với trọng số $(1/4)^4 = 1/256$ khi trọng số chú ý phân bố đều. Bên phải: một tầng toàn cục kết nối cùng hai vị trí đó chỉ trong một bước nhảy với trọng số $1/13$.](../img/mdl-attention-window-receptive-field.svg)

<!--en:82b6aa27-->
### Tầng toàn cục

<!--en:a67aff3c-->
Để giữ được khả năng truy xuất tầm xa trong một bước nhảy mà vẫn bảo toàn phần lớn mức tiết kiệm bộ nhớ và tính toán của cửa sổ cục bộ, các kiến trúc ngữ cảnh dài hiện đại đan xen $r$ tầng cửa sổ trượt với một tầng chú ý đầy đủ (*toàn cục*) – chẳng hạn, Gemma 3 dùng $r = 5$ tầng cửa sổ ($w = 1{,}024$) đi kèm mỗi tầng toàn cục :cite:`Gemma.Team.2025`. Vì một tầng cửa sổ chỉ lưu đệm $\min(n, w)$ khóa và giá trị gần nhất trong quá trình sinh (:numref:`sec_kv-cache`), kiến trúc đan xen giúp thu gọn tổng bộ nhớ đệm KV xuống còn tỷ phần

<!--en:36f18588-->
so với mô hình toàn cục ở mọi tầng ($\approx 27\%$ tại $n = 8{,}192$ và tiệm cận $1/6$ ứng với $r = 5, w = 1{,}024$).

<!--en:93d6aeee-->
### Ô tính toán trong nhân hợp nhất

<!--en:6f238f9d-->
Việc áp dụng `window_mask` bên trong một phép nhân ma trận dày $n \times n$ vẫn tính toàn bộ $n^2$ điểm số. Để thực sự đạt thời gian và bộ nhớ $O(nw)$, phép lập trình chỉ được tính trên dải băng hoạt động – chẳng hạn bằng cách gom các truy vấn thành từng khối kích thước $w$ và chỉ chú ý vào khối khóa hiện tại cùng khối khóa ngay liền trước nó (tổng cộng $2nw$ điểm số):

<!--en:5d535bd9-->
Trong một nhân GPU chia ô như FlashAttention hoặc FlexAttention :cite:`Dong.Feng.Guessous.ea.2025`, phép tính diễn ra trên các ô kích thước $b \times b$ (mặc định $b = 128$ trong FlexAttention), và một ô chỉ được bỏ qua khi *toàn bộ* $b^2$ phần tử của nó đều bị che bỏ. Tại $n = 2{,}048$ và $b = w = 128$, mặt nạ nhân quả phải duyệt $T(T+1)/2$ trên tổng số $T^2$ ô ($53.1\%$ với $T = n/b = 16$), trong khi cửa sổ trượt chỉ duyệt ô trên đường chéo và ô láng giềng ngay bên trái nó trên mỗi hàng ô ($2T - 1 = 31$ ô, tức $12.1\%$; :numref:`fig_window-tiles`):

<!--en:3abe58c9-->
![Các ô được nhân hợp nhất duyệt qua ứng với $T = 16$ hàng ô. Phần tô đậm là các điểm số được phép, còn phần mờ còn lại trong một ô vuông đánh dấu ô bị đường biên mặt nạ cắt ngang nhưng nhân tính toán vẫn buộc phải ghé thăm. Mặt nạ nhân quả (bên trái) duyệt $T(T+1)/2 = 136$ ô và chỉ cắt ngang $16$ ô trên đường chéo. Cửa sổ bề rộng $w = b$ (bên phải) chỉ duyệt ô đường chéo và ô kề bên trái trên mỗi hàng, tổng cộng $2T - 1 = 31$ ô, và cắt ngang tất cả các ô đó.](../img/mdl-attention-window-tiles.svg)

<!--en:520c915c-->
Cả `windowed_attention` lẫn nhân cửa sổ trượt hợp nhất của framework đều khớp với định nghĩa che mặt nạ dày đặc tới sai số làm tròn float32:

<!--en:c89c427d-->
Nhân hợp nhất ở đây là `flex_attention` kết hợp với `create_block_mask`.

<!--en:b1dc7d9b-->
Nhân hợp nhất ở đây là `dot_product_attention` với tham số `local_window_size=(w - 1, 0)`.

<!--en:10b9afdb-->
### So sánh nhân cửa sổ trượt và nhân dày đặc

<!--en:75e43f39-->
Với $T = n / 128$ hàng ô, tỷ số giữa số ô nhân quả hoạt động và số ô cửa sổ trượt hoạt động ($w = b = 128$) là $T(T + 1) / (2(2T - 1)) \approx T/4$, dự báo mức giảm số ô lý thuyết gấp $64\times$ tại $n = 32{,}768$ ($T =
256$). Ta đo kiểm chuẩn cả hai mặt nạ bên trong cùng một nhân hợp nhất bfloat16 qua các độ dài $n \in [512, 32{,}768]$ ($H = 32$ đầu, $d_h = 64$):

<!--en:d5394fd5-->
Vượt quá $n \approx 2{,}048$, thời gian chạy nhân quả dày đặc tăng bậc hai trong khi thời gian chạy cửa sổ trượt tăng tuyến tính, đạt mức tăng tốc $> 30\times$ tại $n =
32{,}768$. Con số này bằng khoảng một nửa đến ba phần tư mức $64\times$ mà phép đếm ô dự báo. Phép đếm ô xem mọi ô được ghé thăm đều tốn lượng công việc như nhau, nên nó chỉ là cận trên của mức tăng tốc chứ không phải ước lượng trực tiếp.

<!--en:0005a3d1-->
Trong FlexAttention, mọi ô được duyệt của dải băng bề rộng $b$ đều bị biên mặt nạ cắt qua (:numref:`fig_window-tiles`) nên phải gánh thêm chi phí che mặt nạ theo từng phần tử, trong khi các ô nằm hẳn bên trong tam giác nhân quả chạy mà không cần kiểm tra mặt nạ.

<!--en:e92c71e0-->
Thư viện cuDNN không công bố chi tiết cách chia ô ma trận điểm số, nên $b = 128$ ở đây là giả định của ta.

<!--en:245ed4f7-->
## Chú ý tuyến tính

<!--en:5dddedf6-->
### Hạt nhân hóa điểm số

<!--en:837adff3-->
Thay vì giới hạn những cặp nào được chấm điểm, *chú ý tuyến tính* :cite:`Katharopoulos.Vyas.Pappas.ea.2020` thay độ tương đồng hàm mũ $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ bằng một hạt nhân phân tích nhân tử $K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$ sử dụng ánh xạ đặc trưng không âm theo từng phần tử $\phi: \mathbb{R}^{d_h} \to
\mathbb{R}_+^{d_h}$. Nhờ tính chất kết hợp của phép nhân ma trận,

<!--en:90221679-->
giúp tránh việc phải lập ma trận $n \times n$ là $\phi(\mathbf{Q})\phi(\mathbf{K})^\top$ và thay bằng một ma trận tóm lược kích thước $d_h \times d_v$. Dưới mặt nạ nhân quả ($s \le t$), việc đặt thừa số chung $\phi(\mathbf{q}_t)^\top$ ra ngoài tổng ở tử số và mẫu số cho ta

<!--en:ca86aed8-->
Theo :citet:`Katharopoulos.Vyas.Pappas.ea.2020`, ta chọn $\phi(x) =
\mathrm{elu}(x) + 1 > 0$ theo từng phần tử (cộng thêm hằng số nhỏ $\epsilon = 10^{-6}$ ở mẫu số để chống hụt số float32). Hai tổng tiền tố $(\mathbf{S}_t,
\mathbf{z}_t)$ thỏa mãn hệ thức truy hồi tuyến tính

<!--en:715e1249-->
biến chú ý nhân quả thành một mạng RNN có trạng thái ẩn là một ma trận bộ nhớ liên kết kích thước $d_h \times d_v$ được cập nhật bằng các tích ngoài – tức một *bộ lập trình trọng số nhanh* (fast weight programmer) :cite:`Schlag.Irie.Schmidhuber.2021`. Ta có thể tính :eqref:`eq_linear-attn` theo lối song song bằng tổng tích lũy (`cumsum`) hoặc tính truy hồi từng bước một với bộ nhớ $O(d_h d_v)$:

<!--en:5dbd7fcc-->
### Tính toán theo khúc

<!--en:077f177e-->
Khi huấn luyện trên GPU, việc cấp phát toàn bộ $n$ ma trận trung gian $\mathbf{S}_t \in \mathbb{R}^{d_h \times d_v}$ trong `linear_attention_parallel` tiêu tốn bộ nhớ $O(n d_h d_v)$ (256 MiB mỗi đầu tại $n = 16{,}384, d_h = d_v
= 64$), trong khi `linear_attention_recurrent` lại thực thi $n$ bước vector tuần tự không tận dụng hết các nhân ma trận của GPU. Việc chia chuỗi thành các khúc có độ dài $c$ :cite:`Yang.Wang.Shen.ea.2024` kết hợp ưu điểm của cả hai: đối với một khúc bắt đầu tại $t_0$ có trạng thái đầu khúc là $(\mathbf{S}, \mathbf{z})$,

<!--en:1ffb2719-->
nhờ đó cả phép chú ý nội khúc ($c \times c$) lẫn phép lan truyền trạng thái liên khúc đều sử dụng nhân ma trận dày đặc với chi phí $O(nc(d_h + d_v) + n d_h d_v)$ FLOP và chỉ cần lưu $n/c$ trạng thái khúc:

<!--en:b56ce3a6-->
Cả ba dạng đều tính ra kết quả khớp hệt nhau tới sai số làm tròn float32, và trạng thái hồi tiếp chiếm dung lượng không đổi 16 KiB mỗi đầu ($64 \times 64 + 64$ số thực) bất kể độ dài chuỗi:

<!--en:15de51ec-->
### Dung lượng và độ sắc nhọn

<!--en:546a03e8-->
Việc nén số lượng tùy ý các cặp khóa–giá trị vào một ma trận trạng thái kích thước $d_h \times d_v$ phải trả hai cái giá cơ bản:

<!--en:7f2398c8-->
1. **Dung lượng liên kết hữu hạn:** Vì $\phi(\mathbf{k}_s) \in
   \mathbb{R}_+^{d_h}$ không âm, một truy vấn chỉ có thể cô lập một giá trị lưu trữ đơn lẻ không bị nhiễu xuyên kênh khi các vector đặc trưng khóa gần như trực giao nhau (có miền giá trị khác không gần như rời nhau), giới hạn số khóa truy xuất chính xác ở mức tối đa $d_h$.

<!--en:d4398c65-->
2. **Thiếu cơ chế làm sắc nhọn bằng nhiệt độ:** Trong chú ý softmax, việc nhân truy vấn với hệ số $\beta > 1$ sẽ lũy thừa hóa các chênh lệch điểm số ($e^{\beta \Delta}$), đẩy phân phối tiến về phép tra cứu one-hot khi $\beta \to \infty$. Ngược lại, trong chú ý tuyến tính với $\phi(x) = \mathrm{elu}(x) + 1$, khi nhân $\mathbf{q}$ với $\beta$ lớn ta có $\phi(\beta \mathbf{q}) \approx \beta\,
   \mathrm{relu}(\mathbf{q})$, khiến hệ số tỷ lệ $\beta$ tự triệt tiêu giữa tử số và mẫu số (Bài tập :exref:`ex_attention-at-scale-feature-map`):

<!--en:29ab3538-->
### Khả năng hồi tưởng dưới từng cơ chế

<!--en:e6db1d18-->
Cả hai giới hạn trên, cùng với giới hạn của cửa sổ trượt, đều lộ rõ ngay trong bài toán tra cứu đơn giản nhất có thể đặt ra. Ta lưu $N$ cặp khóa–giá trị ngẫu nhiên có bề rộng $d_h = 64$, truy vấn bằng đúng một trong các khóa đã lưu, và tính là truy xuất trúng khi đầu ra có tích vô hướng với giá trị đúng lớn hơn tích vô hướng với bất kỳ giá trị đã lưu nào khác. Bốn cơ chế cùng trả lời truy vấn: chú ý softmax dày đặc; cửa sổ trượt chỉ nhìn thấy $w = 16$ cặp cuối cùng; chú ý tuyến tính dùng ánh xạ đặc trưng elu+1; và *trạng thái tích ngoài* $\mathbf{q}^\top \sum_i \mathbf{k}_i \mathbf{v}_i^\top$, tức chú ý tuyến tính với ánh xạ đặc trưng đồng nhất và không chia chuẩn hóa. Cơ chế cuối cùng tách bỏ vai trò của ánh xạ đặc trưng để phơi bày riêng dung lượng tự thân của một trạng thái kích thước $d_h
\times d_v$:

<!--en:f41101d4-->
Chú ý softmax tìm đúng cặp khóa–giá trị ở mọi giá trị $N$. Cửa sổ trượt chỉ tìm thấy khi cặp cần tìm nằm trong $w$ vị trí cuối cùng, nên tỷ lệ hồi tưởng của nó xấp xỉ $w/N$: hoàn hảo tại $N = 16$, còn một phần tư tại $N = 64$ và chỉ còn vài phần trăm tại $N = 1{,}024$. Đáng kinh ngạc hơn là chú ý tuyến tính elu+1 thất bại ngay cả tại $N = 16$, nơi ma trận trạng thái có số hàng gấp bốn lần số cặp cần lưu trữ. Các trọng số của nó không thể tự làm sắc nhọn, nên đầu ra nằm gần trung bình cộng của toàn bộ các giá trị đã lưu khiến giá trị đúng hầu như không nổi bật lên được.

<!--en:39c07a5c-->
Trạng thái tích ngoài hoạt động tốt hơn hẳn và cho thấy giới hạn dung lượng một cách rành mạch. Với truy vấn $\mathbf{q} = \mathbf{k}_j$, đầu ra của nó là $\|\mathbf{k}_j\|^2\, \mathbf{v}_j \approx d_h \mathbf{v}_j$ cộng với nhiễu xuyên kênh $\sum_{i \ne j} (\mathbf{k}_j^\top \mathbf{k}_i)\, \mathbf{v}_i$ từ các cặp còn lại. Mỗi hệ số nhiễu xuyên kênh có độ lớn cỡ $\sqrt{d_h}$, nên tỷ số nhiễu trên tín hiệu vào khoảng $\sqrt{(N - 1)/d_h}$. Khả năng hồi tưởng gần như hoàn hảo cho tới $N \approx d_h$, giảm xuống khoảng hai phần ba tại $N = 4 d_h$ và sụp đổ hoàn toàn tại $N = 16 d_h$. Chú ý softmax giữ lại toàn bộ $N$ cặp nên hồi tưởng được ở mọi $N$; một trạng thái kích thước cố định chỉ hồi tưởng tốt chừng nào $N$ còn nằm quanh bề rộng của nó.

<!--en:e1c036ad-->
## Lựa chọn cơ chế phù hợp

<!--en:06b82224-->
* **Chú ý hợp nhất chính xác** là lựa chọn mặc định cho các ngữ cảnh ngắn đến trung bình, mang lại khả năng truy xuất một bước nhảy chính xác chỉ với bộ nhớ làm việc $O(n)$.

<!--en:0d13a5f4-->
* **Đan xen các tầng cửa sổ trượt và tầng toàn cục** là thiết kế tiêu chuẩn cho các mô hình Transformer ngữ cảnh dài (ví dụ: Gemma 3), cắt giảm bộ nhớ đệm KV và số FLOP theo ô ở các tầng cục bộ trong khi vẫn giữ được định tuyến toàn cục một bước nhảy ở các tầng toàn cục định kỳ.

<!--en:a42e3a7f-->
* **Chú ý tuyến tính** đòi hỏi các cổng suy giảm phụ thuộc dữ liệu (để có thể quên bớt các mục cũ; xem Bài tập :exref:`ex_attention-at-scale-decaying-state` và :numref:`chap_modern_rnn`) cùng kiến trúc lai đan xen với các tầng softmax đầy đủ (ví dụ: MiniMax-01, :cite:`MiniMax.2025`) nhằm xử lý bài toán hồi tưởng liên kết chính xác :cite:`Arora.Eyuboglu.Zhang.ea.2024,Yang.Wang.Shen.ea.2024`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:1bd57f3e-->
Chú ý cửa sổ trượt giới hạn mỗi truy vấn trong $w$ khóa gần nhất, giảm số phép tính xuống $O(nw)$ và bộ nhớ đệm xuống $O(w)$ trong khi mở rộng vùng tiếp nhận hiệu dụng lên $1 + L(w - 1)$ token qua $L$ tầng; các mô hình ngữ cảnh dài hiện đại đan xen những tầng cục bộ này với các tầng chú ý toàn cục định kỳ để bảo toàn khả năng truy xuất một bước nhảy. Trên GPU, các nhân chia ô hiện thực hóa mức tăng tốc này bằng cách bỏ qua hoàn toàn những ô điểm số $b \times b$ bị che kín, ngoại trừ phần chi phí phụ trợ che mặt nạ tại biên. Chú ý tuyến tính đi theo con đường đại số, thay thế điểm số hàm mũ bằng hạt nhân tương đồng phân tích nhân tử $\phi(\mathbf{q})^\top \phi(\mathbf{k})$ giúp thu gọn chú ý nhân quả thành một hệ thức truy hồi $O(n)$ trên ma trận trạng thái cố định kích thước $d_h \times d_v$ có thể huấn luyện song song theo từng khúc. Vì một trạng thái kích thước cố định dùng đặc trưng không âm không thể làm sắc nhọn trọng số thông qua việc nhân tỷ lệ truy vấn hay lưu trữ nhiều hơn $O(d_h)$ khóa trực giao mà không bị nhiễu xuyên kênh, các kiến trúc chú ý tuyến tính thực tế đều tích hợp thêm cổng suy giảm phụ thuộc dữ liệu và các tầng softmax lai.

<!--en:2294243a-->
## Bài tập

<!--en:5486f914-->
1. [code] **Các ô của nhân hợp nhất.** Một nhân hợp nhất làm việc trên các ô gồm $b \times b$ điểm số và chỉ bỏ qua một ô nếu mặt nạ loại trừ toàn bộ ô đó. Đặt $T = n/b$.
    1. Hãy chứng minh rằng mặt nạ nhân quả giữ lại $T(T+1)/2$ trong tổng số $T^2$ ô, và cửa sổ trượt bề rộng $w = kb$ (với số nguyên $k < T$) giữ lại $T(k + 1) - k(k + 1)/2$ ô. Hãy kiểm tra cả hai công thức đếm bằng `tiles_visited`. Số lượng ô thay đổi ra sao khi $w$ không phải là bội của $b$?
    1. Nhiều văn bản được đóng gói vào chung một chuỗi dài $n = 2048$ token, và mặt nạ kết hợp tính nhân quả với điều kiện "cùng văn bản" giống như các mặt nạ ở :numref:`sec_attention-scoring-functions`. Sử dụng `tiles_visited` với $b = 128$, hãy so sánh trường hợp bốn văn bản dài 512 token với trường hợp các văn bản dài 1,000, 600, 300 và 148 token. Hãy giải thích vì sao những văn bản có ranh giới không nằm trùng với ranh giới ô lại tiêu tốn nhiều ô hơn.

<!--en:371f2083-->
1. [code] **Ánh xạ đặc trưng.** Ánh xạ đặc trưng $\phi(x) =
   \mathrm{elu}(x) + 1$ trong hàm `phi` chỉ là một trong nhiều lựa chọn. Hãy so sánh nó với $\phi(x) = \mathrm{relu}(x)$ và $\phi(x) = \exp(x)$ (cả hai đều tác động theo từng phần tử) trên $n = 512$ truy vấn và khóa ngẫu nhiên có bề rộng `d_h`.
    1. Với từng ánh xạ, hãy tính ma trận trọng số chú ý tuyến tính nhân quả có các phần tử
       $$\frac{\phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)}{\sum_{s' \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_{s'})}, \qquad s \leq t,$$
       rồi đo độ lệch tuyệt đối lớn nhất giữa nó với ma trận trọng số softmax nhân quả `d2l.masked_softmax(Q @ K.T / math.sqrt(d_h), d2l.causal_mask(n))`, cũng như entropy trung bình của các hàng.
    1. Dưới điều kiện nào đối với $\mathbf{q}_t$ và các khóa $\mathbf{k}_1, \ldots, \mathbf{k}_t$ thì ánh xạ ReLU sinh ra một hàng không xác định? Hãy suy ra xác suất xảy ra biến cố này ở hàng $t$ khi mọi phần tử đều độc lập và tuân theo phân phối chuẩn tắc, rồi tính giá trị xác suất đó cho $t = 1$ tại bề rộng $64$ và bề rộng $4$.
    1. Mục này đã nhân tỷ lệ các truy vấn với $\beta \in \{1, 4, 16\}$ và quan sát trọng số lớn nhất. Hãy làm tương tự cho ánh xạ ReLU và ánh xạ hàm mũ, nhưng đo entropy trung bình theo hàng. Với từng ánh xạ trong ba ánh xạ trên, hãy tìm giới hạn của các trọng số đã chuẩn hóa khi $\beta \to \infty$, và giải thích vì sao không ánh xạ nào trở thành one-hot ở nơi mà softmax đạt tới one-hot.
   :exlabel:`ex_attention-at-scale-feature-map`

<!--en:ffa857b6-->
1. **Ánh xạ đặc trưng chính xác.** ● Hạt nhân softmax $K(\mathbf{q},
   \mathbf{k}) = \exp(\mathbf{q}^\top \mathbf{k} / \sqrt{d_h})$ thực chất cũng phân tích nhân tử được, nhưng đòi hỏi tới vô hạn đặc trưng.
    1. Hãy khai triển $K$ thành chuỗi Taylor và chứng minh rằng số hạng bậc $p$ bằng $\phi_p(\mathbf{q})^\top \phi_p(\mathbf{k})$ với ánh xạ đặc trưng $\phi_p$ có số chiều $d_h^p$ được xây dựng từ tích tensor bậc $p$ của đối số.
    1. Hãy cắt cụt chuỗi sau bậc $2$. Hãy chứng minh rằng hạt nhân cắt cụt luôn dương với mọi cặp $\mathbf{q}$ và $\mathbf{k}$ nên mẫu số chuẩn hóa trong :eqref:`eq_linear-attn` không bao giờ triệt tiêu, đồng thời cho biết số chiều của ánh xạ đặc trưng ghép nối $\phi_0$, $\phi_1$ và $\phi_2$. Với $d_h = 64$ và các giá trị có bề rộng $64$, hãy tính kích thước của trạng thái $(\mathbf{S}, \mathbf{z})$ ở độ chính xác đơn cũng như độ dài chuỗi $n$ mà tại đó bộ nhớ đệm khóa–giá trị của một đầu softmax đạt tới cùng kích thước này. Phép cắt cụt kiểu này chính là ánh xạ đặc trưng của kiến trúc Based :cite:`Arora.Eyuboglu.Zhang.ea.2024`.
    1. Công nhận kết quả rằng ma trận kích thước $n \times n$ có các phần tử $K(\mathbf{x}_i, \mathbf{x}_j)$ xác định dương đối với các điểm phân biệt $\mathbf{x}_1, \ldots, \mathbf{x}_n$. Hãy chứng minh rằng không một ánh xạ đặc trưng nào có số chiều $D < n$ tái hiện chính xác được $K$ trên các điểm đó khi tập truy vấn và tập khóa trùng nhau.

<!--en:e3fd15be-->
1. [code] **Trạng thái có suy giảm.** ● Hãy bổ sung hệ số suy giảm vô hướng $\gamma \in (0, 1)$ vào trạng thái trong :eqref:`eq_linear-attn-recurrence`:
   $$\mathbf{S}_t = \gamma\, \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top, \qquad \mathbf{z}_t = \gamma\, \mathbf{z}_{t-1} + \phi(\mathbf{k}_t).$$
    1. Hãy chứng minh rằng dạng song song lúc này đánh trọng số đóng góp của vị trí $s$ vào đầu ra tại $t$ theo hệ số $\gamma^{t-s}$, và hãy lập trình nó bằng cách co giãn lại các tổng tích lũy trong `linear_attention_parallel` bằng các lũy thừa của $\gamma$.
    1. Hãy thêm hệ số suy giảm vào `linear_attention_recurrent` và kiểm chứng rằng hai dạng khớp nhau với $n = 512$ và $\gamma = 0.99$.
    1. Phép co giãn trên nhân vị trí $s$ với $\gamma^{-s}$ trước khi lấy tổng tích lũy. Tại những giá trị $n$ nào thì phép nhân này gây tràn số ở độ chính xác đơn ứng với $\gamma = 0.9$ và ứng với $\gamma = 0.5$?
    1. Hãy đưa hệ số suy giảm vào `linear_attention_chunked`: co giãn mỗi vị trí tương đối so với điểm đầu khúc của nó, và truyền trạng thái từ khúc này sang khúc kế tiếp bằng hệ thức truy hồi có suy giảm. Hãy chứng minh rằng không có thừa số nào lớn hơn $\gamma^{-c}$ xuất hiện, chạy kết quả với $\gamma = 0.5$, $n = 512$ và $c = 64$, rồi so sánh với dạng hồi tiếp.
    1. Hãy tính độ trễ mà tại đó trọng số $\gamma^{t-s}$ giảm xuống dưới $0.01$ khi $\gamma = 0.99$. Giả sử một tác vụ đòi hỏi hồi tưởng một token nằm cách lùi $2000$ vị trí trong khi toàn bộ các token ở giữa chỉ là phần đệm lấp chỗ. Hãy giải thích vì sao không một giá trị $\gamma$ cố định nào phục vụ tốt cho cả token cần nhớ lẫn phần đệm đó, và một hệ số suy giảm được tính trực tiếp từ đầu vào của từng token có thể giải quyết vấn đề này ra sao.
   :exlabel:`ex_attention-at-scale-decaying-state`

<!--en:d968aeda-->
[Thảo luận](https://d2l.discourse.group/t/36882)

<!--en:5c10d5ce-->
Chú ý cửa sổ trượt, chú ý thưa và chú ý tuyến tính<br>**mặt nạ cửa sổ trượt · vùng tiếp nhận đa bước nhảy · độ thưa theo ô · chú ý tuyến tính hạt nhân hóa · dạng hồi tiếp và chia khúc**

<!--en:d039d0df-->
::: {.slide title="Vì sao chú ý chính xác hợp nhất vẫn tốn thời gian O(n²)"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:d9617a11-->
- FlashAttention loại bỏ ma trận điểm số $O(n^2)$ trong bộ nhớ HBM, nhưng tại $n = 32{,}768$ ($T = 256$ hàng ô kích thước $b = 128$) nó vẫn phải duyệt $T(T+1)/2 = \mathbf{32{,}896}$ ô và lưu đệm toàn bộ $32{,}768$ token KV.

<!--en:2069a223-->
- Để cắt giảm số phép tính xuống dưới $\Theta(n^2 d)$ và chặn trên bộ nhớ khi sinh chuỗi, ta buộc phải **chấm điểm ít cặp hơn** (cửa sổ trượt: $511$ ô) hoặc **phân tích nhân tử hạt nhân tương đồng** (chú ý tuyến tính: trạng thái $d_h \times d_v$).

<!--en:c512d92b-->
::: {.slide title="Hai con đường kiến trúc tiến tới chú ý O(n)"}

<!--en:5d233c39-->
[Đánh đổi thiết kế]{.kicker}

<!--en:c4f28ad4-->
- **Hướng 1 – Chú ý cửa sổ trượt:** Giới hạn mỗi truy vấn $i$ trong $w$ khóa gần nhất ($i - w < j \le i$), bảo toàn nguyên vẹn độ sắc nhọn của softmax ở phạm vi cục bộ với chi phí $O(nw)$.

<!--en:9d141887-->
- **Hướng 2 – Chú ý tuyến tính:** Thay $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ bằng tích ánh xạ đặc trưng không âm $\phi(\mathbf{q})^\top\phi(\mathbf{k})$, gom toàn bộ khóa/giá trị quá khứ vào một ma trận trạng thái cố định $d_h \times d_v$.

<!--en:4013534e-->
::: {.slide title="Chú ý cửa sổ trượt: mặt nạ dải băng nhân quả"}

<!--en:b0d9df37-->
[Chú ý cục bộ]{.kicker}

<!--en:2edb9e62-->
Một cửa sổ trượt nhân quả có bề rộng $w$ cho phép truy vấn $i$ chú ý tới khóa $j$ khi và chỉ khi $j \le i$ (tính nhân quả) và $i - j < w$ (tính cục bộ):

<!--en:2e3195dd-->
- **Phép hội boolean:** `window_mask(n, w)` là phép hội logic AND (`&`) giữa `d2l.causal_mask(n)` và ràng buộc độ lệch `i[:, None] - i[None, :] < w`.

<!--en:3838cff9-->
- **Số cặp tuyến tính:** Trong khi tam giác nhân quả giữ lại $n(n+1)/2$ cặp hoạt động, dải băng trượt chỉ giữ tối đa $nw$ cặp ($\approx 4.2 \times 10^6$ so với $5.4 \times 10^8$ tại $n = 32{,}768, w = 128$).

<!--en:27a1a8a5-->
::: {.slide title="Mở rộng vùng tiếp nhận qua các tầng cửa sổ xếp chồng"}

<!--en:74d84392-->
[Lan truyền đa bước nhảy]{.kicker}

<!--en:44a7314d-->
- Xếp chồng $L$ tầng cửa sổ trượt bề rộng $w$ giúp lùi thêm tối đa $w - 1$ vị trí sau mỗi tầng:
  $$\textrm{Receptive Field}(L, w) = 1 + L(w - 1)$$

<!--en:5fa10706-->
- **Tầm vươn lý thuyết so với độ suy hao thực tế:** Vươn tới khoảng cách $\Delta$ cần $\lceil \Delta / (w - 1) \rceil$ bước nhảy qua các tầng; với trọng số cửa sổ đều ($w = 4, L = 4$), một token ở biên $\Delta = 12$ tới đích chỉ còn trọng số $(1/4)^4 = 1/256$.

<!--en:19fbeaa7-->
::: {.slide title="Đan xen các tầng chú ý cửa sổ trượt và toàn cục"}

<!--en:e878e77c-->
[Kiến trúc lai cho ngữ cảnh dài]{.kicker}

<!--en:ac07ac06-->
- Các mô hình Transformer ngữ cảnh dài hiện đại đan xen $r$ tầng cửa sổ trượt với $1$ tầng toàn cục đầy đủ:
  $$\frac{\textrm{Hybrid Cache}}{\textrm{All-Global Cache}} = \frac{r \min(n, w) + n}{(r + 1)\,n} \;\xrightarrow{\;n \gg w\;}\; \frac{1}{r + 1}$$

<!--en:5f253d61-->
- **Gemma 3 ($r = 5, w = 1{,}024$):** Thu gọn bộ nhớ đệm KV xuống còn **$17.3\%$** tại $n = 128\text{K}$ mà vẫn đảm bảo đường truyền chú ý toàn cục 1 bước nhảy ở mỗi tầng thứ 6.

<!--en:8bb505fb-->
::: {.slide title="Hiện thực hóa chi phí O(nw) bằng tính toán dải băng theo khối"}

<!--en:bc1cb38c-->
[Lập trình theo khối]{.kicker}

<!--en:d4e67c74-->
Truyền `window_mask(n, w)` vào phép nhân ma trận dày $n \times n$ vẫn tính cả $n^2$ điểm số. Để chạy đúng thời gian và bộ nhớ $O(nw)$, `windowed_attention` chia các truy vấn thành từng khối kích thước $w$ và chỉ chấm điểm mỗi khối với chính khối khóa tương ứng cùng khối khóa liền trước ($2nw$ điểm số):

<!--en:0f2239b1-->
::: {.slide title="Cách các nhân hợp nhất khai thác độ thưa theo ô của mặt nạ khối"}

<!--en:507b5f02-->
[Bỏ qua ô trên phần cứng]{.kicker}

<!--en:acca214e-->
- Các nhân GPU chia ô (FlashAttention, các nhân kiểu flex-attention, cuDNN) phân hoạch ma trận điểm số $n \times n$ thành các ô $b \times b$ (thường chọn $b = 128$) và **chỉ bỏ qua một ô khi toàn bộ $b^2$ phần tử của nó đều bị che**.

<!--en:03709e14-->
- Tại $n = 2{,}048$ và $b = w = 128$ ($T = n/b = 16$ hàng ô):
  - **Mặt nạ nhân quả:** Duyệt $T(T+1)/2 = 136$ trên $256$ ô (**$53.1\%$**).
  - **Cửa sổ trượt ($w = 128$):** Chỉ duyệt ô đường chéo và ô kề ngay bên trái trên mỗi hàng: $2T - 1 = 31$ ô (**$12.1\%$**).

<!--en:07b4d257-->
::: {.slide title="Đo kiểm chuẩn nhân cửa sổ trượt so với nhân nhân quả dày đặc" layout="tight"}

<!--en:56da99b6-->
[Thời gian thực thi thực tế tới 32K]{.kicker}

<!--en:2dc398dd-->
- Đo thời gian chú ý nhân quả dày đặc so với cửa sổ trượt ($w = 128$) bên trong cùng nhân hợp nhất `bfloat16` đã biên dịch ($H = 32, d_h = 64$) từ $n = 512$ đến $n = 32{,}768$:

<!--en:d7ba6423-->
- **Độ dốc tuyến tính so với bậc hai:** Khi vượt trên $n = 2{,}048$, thời gian chạy dày đặc tăng gấp bốn mỗi khi nhân đôi $n$, trong khi thời gian cửa sổ trượt chỉ tăng tuyến tính ($2\times$ mỗi khi nhân đôi).

<!--en:37e4d4b6-->
- **Tăng tốc $> 30\times$ tại $32\text{K}$:** Đạt từ một nửa đến ba phần tư tỷ số số ô $64.4\times$. Phép đếm ô coi mọi ô được ghé thăm tốn công ngang nhau nên đóng vai trò cận trên của mức tăng tốc.

<!--en:6a9ac9a5-->
::: {.slide title="Chú ý tuyến tính: phân tích nhân tử hạt nhân tương đồng"}

<!--en:eb42d192-->
[Hạt nhân phân tích nhân tử]{.kicker}

<!--en:10813951-->
- **Chú ý tuyến tính** (Katharopoulos và cộng sự, 2020) thay $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ bằng $K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$ với $\phi(x) = \mathrm{elu}(x) + 1 > 0$:
  $$\bigl(\phi(\mathbf{Q})\,\phi(\mathbf{K})^\top\bigr)\,\mathbf{V} \;=\; \phi(\mathbf{Q})\,\bigl(\phi(\mathbf{K})^\top \mathbf{V}\bigr)$$

<!--en:2e7187ec-->
- **Thủ thuật tính kết hợp:** Tính $\phi(\mathbf{K})^\top \mathbf{V} \in \mathbb{R}^{d_h \times d_v}$ trước giúp hạ chi phí từ $\Theta(n^2 d_h)$ xuống **$\Theta(n d_h d_v)$** mà không bao giờ lập ma trận $n \times n$.

<!--en:632b15be-->
::: {.slide title="Chú ý tuyến tính nhân quả như mạng RNN trọng số nhanh"}

<!--en:6cf6f5bb-->
[Trạng thái ma trận hồi tiếp]{.kicker}

<!--en:e39a46e9-->
- Dưới mặt nạ nhân quả ($s \le t$), việc đặt thừa số $\phi(\mathbf{q}_t)^\top$ ra ngoài các tổng biến chú ý tuyến tính nhân quả thành một hệ thức truy hồi chính xác:
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}, \qquad \mathbf{S}_t = \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top$$

<!--en:818751a9-->
- **Trạng thái sinh có kích thước hằng số:** $(\mathbf{S}_t, \mathbf{z}_t)$ có kích thước cố định $d_h d_v + d_h$ ($16.25\text{ KiB}$ ở `float32` khi $d_h = d_v = 64$) cho mọi độ dài chuỗi $n$.

<!--en:ebf61ddf-->
::: {.slide title="Chú ý tuyến tính dạng song song và dạng hồi tiếp trong mã lệnh"}

<!--en:3e003ea9-->
[Hai cách tính tương đương]{.kicker}

<!--en:70efb962-->
Vì hệ thức truy hồi trạng thái $\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ là một tổng tiền tố, ta có thể tính song song bằng `cumsum` hoặc tuần tự từng bước. Dạng song song (khi huấn luyện):

<!--en:f1f2d486-->
::: {.slide title="Chú ý tuyến tính dạng song song và dạng hồi tiếp trong mã lệnh (tiếp theo)"}

<!--en:3e003ea9-2-->
[Hai cách tính tương đương]{.kicker}

<!--en:d9e27076-->
Dạng hồi tiếp (khi sinh chuỗi) mang theo trạng thái kích thước $(d_h, d_v)$ và cập nhật lần lượt từng token:

<!--en:47f458fd-->
::: {.slide title="Chú ý tuyến tính chia khúc: huấn luyện thân thiện với phần cứng"}

<!--en:2be2e366-->
[Dạng song song theo từng khúc]{.kicker}

<!--en:dc37a9db-->
- **Phân rã theo khúc (Yang và cộng sự, 2024):** Chia chuỗi thành $n/c$ khúc có độ dài $c$ ($c = 64$); với một khúc bắt đầu tại $t_0$ mang trạng thái đầu khúc $(\mathbf{S}, \mathbf{z})$:
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S} + \sum_{t_0 \le s \le t} \big(\phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)\big)\,\mathbf{v}_s^\top}{\phi(\mathbf{q}_t)^\top \mathbf{z} + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s) + \epsilon}$$

<!--en:11ae8593-->
- Thực thi cả số hạng liên khúc ($\mathbf{Q}_p \mathbf{S}$) lẫn nội khúc ($\mathrm{tril}(\mathbf{Q}_p \mathbf{K}_p^\top)\mathbf{V}_c$) dưới dạng các phép GEMM dày đặc trên Tensor Core trong khi chỉ lưu $n/c$ trạng thái khúc.

<!--en:78c1bba5-->
::: {.slide title="Lập trình và kiểm chứng chú ý tuyến tính chia khúc"}

<!--en:7c74fdb6-->
[Mã lệnh chia khúc và tính tương đương]{.kicker}

<!--en:0cab97ec-->
Hàm `linear_attention_chunked` khớp với cả hai dạng còn lại tới độ chính xác `float32` ($\sim 10^{-7}$):

<!--en:9b0ee779-->
::: {.slide title="So sánh ba chế độ thực thi của chú ý tuyến tính"}

<!--en:eb93d8b3-->
[So sánh hệ thống]{.kicker}

<!--en:86d14685-->
- **Song song (`cumsum`):** Cấp phát toàn bộ $n$ ma trận trạng thái ($256\text{ MiB}$ tại $n = 16\text{K}$); chỉ hữu ích cho các chuỗi gỡ lỗi ngắn.

<!--en:f301ba9f-->
- **Vòng lặp hồi tiếp:** Trạng thái hằng số $16\text{ KiB}$ ($O(1)$ mỗi bước); lý tưởng khi sinh từng token một.

<!--en:ad504271-->
- **Chia khúc ($c = 64$):** Kết hợp phép nhân GEMM trên Tensor Core với bộ nhớ trạng thái nhỏ hơn $64\times$, giúp huấn luyện song song và nạp tiền tố nhanh.

<!--en:c822fc80-->
::: {.slide title="Giới hạn của chú ý tuyến tính: dung lượng và độ sắc nhọn"}

<!--en:beae4b52-->
[Những hạn chế cơ bản]{.kicker}

<!--en:a260c2f9-->
Việc nén một lịch sử cặp khóa–giá trị không giới hạn vào ma trận cố định kích thước $d_h \times d_v$ với ánh xạ đặc trưng hữu hạn $\phi$ dẫn đến hai bất lợi cơ bản về truy xuất:

<!--en:a2443622-->
- **1. Dung lượng trực giao hữu hạn ($\le d_h$ khóa):** Vì $\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ lấy tổng các tích ngoài trong $\mathbb{R}^{d_h \times d_v}$, muốn truy xuất $\mathbf{v}_s$ không bị nhiễu xuyên kênh thì $\phi(\mathbf{q}_t)$ phải trực giao với $\phi(\mathbf{k}_{s'})$ ở mọi $s' \neq s$, điều chỉ khả thi cho tối đa $d_h$ khóa.

<!--en:da78c2d3-->
- **2. Không có làm sắc nhọn bằng nhiệt độ:** Trong softmax, phép nhân tỷ lệ $\mathbf{q} \mapsto \beta \mathbf{q}$ lũy thừa hóa chênh lệch điểm số ($e^{\beta\Delta} \to \infty$), hội tụ về tra cứu 1-hot. Với $\phi(x) = \mathrm{elu}(x) + 1$, khi $\beta$ lớn ta có $\phi(\beta \mathbf{q}) \approx \beta\,\mathrm{relu}(\mathbf{q})$ nên $\beta$ **tự triệt tiêu giữa tử số và mẫu số**.

<!--en:aa1a6cf0-->
::: {.slide title="Hướng dẫn kỹ thuật: lựa chọn cơ chế chú ý"}

<!--en:79da16e4-->
[Cẩm nang quyết định kiến trúc]{.kicker}

<!--en:611485e1-->
- **Ngữ cảnh ngắn/trung bình ($n \le 32\text{K}$):** FlashAttention hợp nhất chính xác (thời gian $\Theta(n^2 d)$, hồi tưởng 1 bước nhảy đầy đủ).

<!--en:9aa817bd-->
- **Ngữ cảnh dài ($n = 128\text{K}\text{--}1\text{M}$):** Đan xen cửa sổ trượt với các tầng toàn cục định kỳ (ví dụ: lịch $5{:}1$ của Gemma 3 giảm bộ nhớ đệm KV xuống còn $17\%$).

<!--en:10dee32b-->
- **Xử lý luồng trạng thái hằng số:** Chú ý tuyến tính có cổng / các mạng RNN hiện đại dùng cổng suy giảm phụ thuộc đầu vào $\gamma_t$ kết hợp các tầng softmax lai.

<!--en:0ace03ab-->
::: {.slide title="Kiểm tra khái niệm: chia ô, bộ nhớ đệm và hạt nhân tuyến tính"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:e2f7e05b-->
1. **Bề rộng cửa sổ nhỏ hơn kích thước ô:** Trong một nhân hợp nhất có kích thước ô $b = 128$ ở độ dài chuỗi $n = 2{,}048$ ($T = 16$ hàng ô), cửa sổ nhân quả bề rộng $w = 128$ duyệt qua $2T - 1 = 31$ ô. Nhân đó sẽ duyệt qua bao nhiêu ô $128 \times 128$ nếu bạn thu nhỏ cửa sổ xuống $w = 32$?

<!--en:dacbd070-->
2. **Co giãn ánh xạ đặc trưng ReLU:** Nếu bạn dùng $\phi(x) = \mathrm{relu}(x)$ trong chú ý tuyến tính và nhân vector truy vấn $\mathbf{q}_t$ với $\beta = 16$ (giả sử $\phi(\mathbf{q}_t)^\top \mathbf{z}_t > 0$), các trọng số chú ý thay đổi bao nhiêu lần?

<!--en:d80f2efd-->
3. **Ánh xạ đặc trưng Taylor bậc 2 (Based):** Khai triển $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h}) \approx 1 + \frac{\mathbf{q}^\top\mathbf{k}}{\sqrt{d_h}} + \frac{(\mathbf{q}^\top\mathbf{k})^2}{2d_h}$ phân tích thành một ánh xạ đặc trưng có số chiều $D = 1 + d_h + d_h^2$. Với $d_h = 64$, trạng thái $\mathbf{S}_t \in \mathbb{R}^{D \times d_v}$ ($d_v = 64$) lớn bao nhiêu, và tại độ dài chuỗi $n$ nào thì bộ nhớ đệm KV của softmax vượt quá nó?

<!--en:07dcea37-->
::: {.slide title="Kiểm tra khái niệm: chia ô, bộ nhớ đệm và hạt nhân tuyến tính (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:bc4d5998-->
1. **Vẫn là $31$ ô.** Vì nhân tính toán chỉ bỏ qua những ô $128 \times 128$ hoàn toàn trống rỗng, mọi cửa sổ $2 \le w \le 128$ đều vươn qua ranh giới sang ô láng giềng bên trái và duyệt chính xác cùng $2T - 1 = 31$ ô đó.

<!--en:31cbd9c5-->
2. **Không thay đổi (bằng 0).** Vì $\mathrm{relu}(16x) = 16\,\mathrm{relu}(x)$ thuần nhất dương bậc 1, thừa số $16$ bị triệt tiêu hoàn toàn giữa tử số và mẫu số.

<!--en:356a13ac-->
3. **$D = 1 + 64 + 4{,}096 = 4{,}161$**, nên $\mathbf{S}_t$ lưu $4{,}161 \times 64$ số thực ($1.02\text{ MiB}$ ở fp32), ngang bằng bộ nhớ đệm KV của softmax ($2 \times 64$ số thực/token) tại **$n = 2{,}081$ token**.

<!--en:7da8e1ec-->
::: {.slide title="Tóm tắt: chú ý cửa sổ trượt và chú ý tuyến tính"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:51cbf751-->
| Khái niệm / biến thể | Quy tắc toán học | Chi phí thời gian và bộ nhớ | Đánh đổi chính / bài học kỹ thuật |

<!--en:dd7faa32-->
| **Cửa sổ trượt nhân quả** | $j \le i$ và $i - j < w$ | $\Theta(nwd)$ FLOP, đệm $O(wd)$ | $L$ tầng vươn tới $1 + L(w-1)$ token qua chuyển tiếp đa bước nhảy |

<!--en:bd018e26-->
| **Lai cửa sổ + toàn cục** | $r$ tầng cửa sổ trên mỗi $1$ tầng toàn cục | Tỷ phần đệm $\to \dfrac{1}{r+1}$ khi $n \gg w$ | Giữ được truy xuất tầm xa 1 bước nhảy chỉ với một phần nhỏ đệm KV |

<!--en:2a9e9fbf-->
| **Độ thưa khối chia ô** | Bỏ qua ô $b \times b$ khi và chỉ khi cả $b^2$ ô đều `False` | Cửa sổ $w=b$ duyệt $2T-1$ so với $T(T+1)/2$ ô | Tăng tốc $> 30\times$ tại $n=32\text{K}$; nên căn chỉnh $w$ và văn bản đóng gói theo cỡ ô $b$ |

<!--en:b76af88d-->
| **Chú ý tuyến tính** | $\mathbf{o}_t^\top = \dfrac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}$ | $\Theta(n d_h d_v)$ FLOP, **trạng thái $O(d_h d_v)$** | Tính kết hợp $(\phi(\mathbf{Q})\phi(\mathbf{K})^\top)\mathbf{V} = \phi(\mathbf{Q})(\phi(\mathbf{K})^\top\mathbf{V})$ khử $n^2$ |

<!--en:1ed986e8-->
| **Dạng tuyến tính chia khúc** | Nội khúc $c \times c$ + liên khúc $\mathbf{Q}_p\mathbf{S}$ | $\Theta(nc d_h + n d_h d_v)$ FLOP | Chạy trên Tensor Core của GPU mà không cần lưu $n$ ma trận trạng thái đầy đủ |

<!--en:42af3a35-->
| **Dung lượng và độ sắc nhọn** | $\operatorname{rank}(\mathbf{S}_t) \le d_h$; $\beta$ tự triệt tiêu với $\mathrm{elu}+1$ | Lưu tối đa $d_h$ khóa trực giao | Đòi hỏi cổng suy giảm phụ thuộc dữ liệu $\gamma_t$ và các tầng softmax lai |
