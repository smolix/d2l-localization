<!--en:eaf2b34b-->
# Thông tin vị trí

<!--en:81c8f7a4-->
Hai câu *"dog bites man"* và *"man bites dog"* chứa cùng ba từ như nhau. Khi đi qua tầng tự chú ý không che mặt nạ ở :numref:`sec_multihead-attention`, chúng tạo ra chính xác cùng các vector đầu ra chỉ khác thứ tự hoán vị, bởi vì các trọng số chú ý chỉ phụ thuộc vào nội dung của token. Để phân biệt trật tự từ, thông tin vị trí phải được đưa vào biểu diễn hoặc vào quy tắc chấm điểm.

<!--en:9437f17f-->
Các phương pháp mã hóa vị trí thuộc ba họ chính: cộng một vector vị trí $\mathbf{p}_i$ vào mỗi vector embedding của token, quay các truy vấn và khóa theo những góc phụ thuộc vị trí tức *embedding vị trí quay* (rotary position embeddings, RoPE), hoặc trừ đi một lượng phạt khoảng cách khỏi các điểm số chú ý (*ALiBi*). Mặc dù cả ba họ đều phân biệt tốt các vị trí trong phạm vi độ dài ngữ cảnh huấn luyện, chúng bộc lộ hành vi rất khác nhau khi phải ngoại suy sang các chuỗi dài hơn. Trước hết ta hình thức hóa tính đối xứng hoán vị của tự chú ý, sau đó xây dựng và so sánh năm phương pháp mã hóa vị trí trên một mô hình ngôn ngữ mức byte hai tầng chỉ dùng chú ý (`TinyCharLM`) được huấn luyện ở độ dài $128$ và đánh giá lên tới độ dài $512$.

<!--en:d55116c7-->
## Tính đẳng biến hoán vị

<!--en:bbac62b1-->
Gọi $\mathbf{X} \in \mathbb{R}^{n \times d}$ là ma trận chứa $n$ vector token và gọi $f(\mathbf{X}) = \mathrm{softmax}(\mathbf{S})\,\mathbf{X}\mathbf{W}_v$ với $\mathbf{S} = \mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top/\sqrt{d_h}$ là phép tự chú ý không che mặt nạ (:numref:`sec_multihead-attention`) khi tắt dropout. Việc sắp xếp lại thứ tự của $n$ token tương ứng với phép nhân $\mathbf{X}$ từ bên trái với một ma trận hoán vị $\boldsymbol{\Pi}$ kích thước $n \times n$.

<!--en:588907e2-->
**Mệnh đề (Tính đẳng biến hoán vị).** Với mọi ma trận hoán vị $\boldsymbol{\Pi}$, ta có $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi}
f(\mathbf{X})$.

<!--en:1e186a78-->
**Chứng minh.** Vì các phép chiếu tuyến tính tác động theo từng hàng nên $(\boldsymbol{\Pi}\mathbf{X})\mathbf{W} = \boldsymbol{\Pi}(\mathbf{X}\mathbf{W})$ đối với $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$. Ma trận điểm số trở thành $\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top$. Vì hàm softmax theo từng hàng giao hoán với các phép hoán vị hàng và cột nên $\mathrm{softmax}(\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top) =
\boldsymbol{\Pi}\, \mathrm{softmax}(\mathbf{S})\, \boldsymbol{\Pi}^\top$. Nhân với ma trận giá trị đã hoán vị $\boldsymbol{\Pi}\mathbf{X}\mathbf{W}_v$ và áp dụng đẳng thức $\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$ cho ta $\boldsymbol{\Pi} f(\mathbf{X})$. Việc ghép nối các đầu và áp dụng $\mathbf{W}_o$ theo từng hàng vẫn bảo toàn tính đẳng biến. $\blacksquare$

<!--en:a448c398-->
Ta kiểm chứng bằng số tính đẳng biến hoán vị trên một tầng `MultiHeadAttention` bốn đầu:

<!--en:7794bbee-->
Việc xếp chồng nhiều tầng đẳng biến hoặc các mạng MLP theo từng token vẫn bảo toàn tính đẳng biến. Tuy nhiên, lưu ý rằng *mặt nạ nhân quả* phá vỡ tính đối xứng hoán vị vì vị trí $i$ chú ý trên $i+1$ vị trí đứng trước; chính sự bất đối xứng này được *NoPE* khai thác ở phần dưới.

<!--en:8ed36138-->
## Embedding vị trí tuyệt đối

<!--en:8953f510-->
Kiến trúc Transformer nguyên bản :cite:`Vaswani.Shazeer.Parmar.ea.2017` phá vỡ tính đối xứng hoán vị ngay tại đầu vào bằng cách cộng một vector vị trí $\mathbf{p}_i
\in \mathbb{R}^d$ (hàng thứ $i$ của $\mathbf{P}$) vào mỗi embedding token $\mathbf{x}_i$: khi xáo trộn thứ tự các token, $\mathbf{X} + \mathbf{P}$ biến thành $\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq
\boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$.

<!--en:f0d50527-->
### Vị trí học được

<!--en:7382974a-->
Các mô hình như BERT :cite:`Devlin.Chang.Lee.ea.2018` và GPT-2 :cite:`Radford.Wu.Child.ea.2019` xem $\mathbf{P} \in \mathbb{R}^{L_{\max}
\times d}$ là một bảng embedding khả huấn với một hàng tham số cho mỗi vị trí lên tới độ dài tối đa cố định $L_{\max}$. Vì các hàng nằm ngoài độ dài ngữ cảnh huấn luyện không bao giờ nhận được gradient, bảng học được không thể ngoại suy sang những vị trí chưa từng gặp.

<!--en:b383b8bf-->
### Mã hóa dạng sin

<!--en:66cb9e89-->
Để xác định các vector vị trí cho độ dài tùy ý mà không cần tham số học được, :citet:`Vaswani.Shazeer.Parmar.ea.2017` điền hàng thứ $i$ của $\mathbf{P}$ bằng các hàm sin và cosin tại $d/2$ tần số cách đều theo cấp số nhân $\omega_m =
10000^{-2m/d}$:

<!--en:aa50e297-->
Khi $\omega_m$ giảm dần từ $1$ radian mỗi token ($m = 0$) về phía $10^{-4}$ ($m = d/2 - 1$), các cặp cột hoạt động như phiên bản liên tục của một bộ đếm nhị phân: các cột chỉ số thấp dao động nhanh để phân tách những vị trí lân cận, trong khi các cột chỉ số cao biến thiên chậm qua những vùng rộng lớn.

<!--en:bcda5c59-->
Hiển thị toàn bộ ma trận mã hóa `P` kích thước $60 \times 32$ dưới dạng bản đồ nhiệt cho thấy rõ cách các cặp tần số cao dao động nhanh ở bên trái chuyển tiếp sang các cặp tần số thấp biến thiên chậm ở bên phải, rất giống các chữ số nhị phân của một bộ đếm số nguyên:

<!--en:69b3a8eb-->
### Mã hóa dạng sin dưới góc nhìn phép quay

<!--en:d9fb6f03-->
Theo các đẳng thức lượng giác cộng góc, việc dịch vị trí $i$ đi một độ lệch $\delta$ tương đương với việc tác động một phép quay kích thước $2 \times 2$ chỉ phụ thuộc vào $\delta$ lên từng cặp tần số $(2m, 2m+1)$:

<!--en:ff9ec4d9-->
Tuy nhiên, vì $\mathbf{p}_i$ được *cộng* vào $\mathbf{x}_i$, điểm số chú ý song tuyến tính với $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top /
\sqrt{d_h}$ khai triển thành bốn số hạng:

<!--en:cff8dc2e-->
Hai số hạng chéo ghép cặp nội dung với vị trí *tuyệt đối* (thay đổi khi cả $i$ và $j$ cùng tịnh tiến), và ngay cả số hạng $\mathbf{p}_i^\top \mathbf{A}\,
\mathbf{p}_j$ cũng chỉ phụ thuộc thuần túy vào hiệu $j - i$ khi $\mathbf{A}$ có dạng chéo theo khối gồm các khối phép quay có nhân tỷ lệ kích thước $2 \times 2$ (Bài tập :exref:`ex_positional-information-additive-codes`).

<!--en:31aead68-->
## Embedding vị trí quay

<!--en:c5810dcc-->
*Embedding vị trí quay* (RoPE) :cite:`Su.Lu.Pan.ea.2021` tác động các phép biến đổi vị trí theo kiểu *nhân tính* lên các truy vấn và khóa sao cho mọi điểm số chỉ phụ thuộc vào độ lệch tương đối $j - i$:

<!--en:5fdb4a90-->
Yêu cầu $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ với $\mathbf{R}_0$ đủ hạng kéo theo: (1) $\mathbf{R}_0 = \mathbf{I}$ (từ $\mathbf{R}_0^\top
\mathbf{R}_0 = \mathbf{R}_0$); (2) $\mathbf{R}_i^\top \mathbf{R}_i =
\mathbf{I}$, nên mọi $\mathbf{R}_i$ đều trực giao và bảo toàn chuẩn; và (3) $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$, nên $\mathbf{R}_i =
\mathbf{R}_1^i$. Trong một cơ sở trực chuẩn thích hợp (có thể gộp vào $\mathbf{W}_q, \mathbf{W}_k$), mọi ma trận trực giao $\mathbf{R}_1$ đều phân rã thành các phép quay phẳng kích thước $2 \times 2$. RoPE chia $d_h$ tọa độ của mỗi truy vấn và khóa thành $d_h/2$ cặp rồi quay cặp thứ $m$ tại vị trí $i$ đi góc $i\omega_m$ với $\omega_m = 10000^{-2m/d_h}$ (:numref:`fig_rope-rotation`):

<!--en:5c2cf492-->
Các vector giá trị không bị quay, đảm bảo đầu ra của tầng luôn bất biến với các phép tịnh tiến vị trí toàn cục. RoPE là phương pháp mã hóa vị trí tiêu chuẩn trong các mô hình ngôn ngữ trọng số mở hiện đại.

<!--en:71e13ed8-->
![Embedding vị trí quay thực hiện quay mỗi cặp đặc trưng hai chiều của truy vấn và khóa một góc tỷ lệ với vị trí. Khi tịnh tiến cả hai vị trí cùng một lượng (ở đây là 3), cả hai vector cùng quay đi một góc như nhau nên góc hợp bởi chúng ($2\theta + \varphi$ ở cả hai phần) và do đó điểm số chú ý được giữ nguyên không đổi. Ở đây $\theta = \omega_m$ là góc quay của cặp thứ $m$ trên mỗi đơn vị vị trí, còn $\varphi$ là góc giữa truy vấn và khóa khi chưa quay.](../img/mdl-attention-rope-rotation.svg)

<!--en:ebe96f42-->
Việc tịnh tiến toàn bộ các vị trí đi một độ lệch tùy ý giữ nguyên điểm số RoPE chính xác tới ngưỡng làm tròn float32, trong khi điểm số dạng sin cộng tính thay đổi cỡ $O(1)$ do các số hạng chéo nội dung–vị trí trong :eqref:`eq_pos-four-terms`:

<!--en:8af2b07b-->
## Lượng phạt khoảng cách và không mã hóa vị trí

<!--en:34a5e94e-->
Hai phương pháp khác giữ nguyên hoàn toàn các vector token, truy vấn và khóa:

<!--en:20be502d-->
* **ALiBi** (*Attention with Linear Biases*, :cite:`Press.Smith.Lewis.2022`) trừ trực tiếp một lượng phạt khoảng cách tuyến tính khỏi điểm số chú ý nhân quả ở đầu thứ $h \in \{1, \ldots, H\}$:

  $$
  \mathrm{score}_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}.
  $$
  :eqlabel:`eq_alibi-def`

  Các hệ số góc cấp số nhân $m_h$ (ví dụ: $1/4, 1/16, 1/64, 1/256$ với $H = 4$) trang bị cho các đầu khác nhau những tầm nhìn gần xa khác nhau và không đòi hỏi kích thước bảng cố định.

<!--en:e425cbf7-->
* **NoPE** (*No Positional Encoding*, :cite:`Kazemnejad.Padhi.Ramamurthy.ea.2023`) hoàn toàn không cộng thêm tín hiệu vị trí nào, chỉ dựa vào mặt nạ nhân quả (vốn để lộ $i + 1$ khóa tại vị trí $i$) để phá vỡ tính đối xứng hoán vị.

<!--en:9d2f8ab2-->
## Ngoại suy vượt quá độ dài huấn luyện

<!--en:8fa07ec4-->
Để so sánh hiệu năng của năm phương pháp trên trong miền huấn luyện và khi ngoại suy sang ngữ cảnh dài hơn, ta huấn luyện ở độ dài $L = 128$ byte rồi đánh giá perplexity tại các độ dài $128$, $256$ và $512$.

<!--en:10838bd3-->
### Mô hình ngôn ngữ TinyCharLM

<!--en:a32739ea-->
`TinyCharLM` nhúng 256 giá trị byte sang bề rộng $d = 128$, áp dụng hai khối tự chú ý nhân quả ($H = 4$ đầu có bề rộng $d_h = 32$, không dùng MLP hay tầng chuẩn hóa nào để thông tin vị trí chỉ đi vào duy nhất qua `pos`), rồi chiếu ngược về logit của byte thông qua trọng số embedding buộc chung :cite:`Press.Wolf.2017`.

<!--en:bc8f79b0-->
Trong phương thức `embed`, bảng dạng sin được nhân tỷ lệ $1/\sqrt{d}$ để độ lớn các phần tử của nó khớp với thang độ lớn $\mathcal{N}(0, 0.02^2)$ của các embedding token mà không làm biến đổi các logit đầu ra dùng chung trọng số:

<!--en:ad338f01-->
Trong phương thức `attend`, RoPE quay các truy vấn và khóa, trong khi ALiBi cộng độ lệch khoảng cách $-m_h(i - j)$ vào các điểm số trước softmax:

<!--en:060eb7bf-->
### Thí nghiệm

<!--en:336100b8-->
Ta huấn luyện ba hạt giống ngẫu nhiên cho mỗi phương pháp trong $3{,}000$ bước AdamW trên các cửa sổ 128 byte của tập `d2l.WikiText103` (:numref:`subsec_tinylm`).

<!--en:9d0ab10b-->
Ta đánh giá perplexity trên tập kiểm định bằng chính chuỗi byte kiểm định đó được gom nhóm lại thành các cửa sổ độ dài $n \in \{128, 256, 512\}$, đặt cạnh đường cơ sở bigram mức byte nghiệm đóng.

<!--en:f4880414-->
Để làm mốc quy chiếu cho những con số này, ta tính perplexity bigram mức byte chính xác trên cùng các cửa sổ kiểm định từ số lượt chuyển tiếp thực nghiệm có làm trơn Laplace trên kho ngữ liệu huấn luyện:

<!--en:cd2e6a1f-->
Tại độ dài huấn luyện ($n = 128$), RoPE đạt perplexity thấp nhất ($7.3$), vượt lên trên vị trí học được ($9.6$), mã hóa dạng sin ($9.7$–$9.8$) và ALiBi ($9.9$–$10.0$); tất cả các phương pháp này đều cải thiện so với đường cơ sở bigram mức byte ($11.6$), riêng NoPE vẫn dậm chân ở mức bigram trong mô hình nhỏ hai khối này.

<!--en:4bcb9820-->
Tại $n = 512$, cả ba phương pháp có biểu diễn gặp phải giá trị vượt ngoài miền huấn luyện đều suy giảm mạnh: embedding học được rơi vào các hàng chưa từng được huấn luyện ($128$–$511$), các cột tần số chậm của mã hóa dạng sin nhận những giá trị chưa từng thấy, còn các cặp tần số thấp của RoPE quay tới những góc chưa bao giờ xuất hiện khi huấn luyện. Perplexity của ALiBi vẫn giữ phẳng ở mức $9.9$. Để hiểu lý do, ta đo tỷ lệ trọng số chú ý mà bốn đầu của ALiBi đặt lên các khóa ở khoảng cách $\ge 128$, đồng thời so sánh với việc che bỏ toàn bộ các khóa ở khoảng cách $\ge 128$:

<!--en:9876812d-->
Ta xác nhận trực tiếp điều này bằng `WindowedALiBi`, mô hình sao chép các trọng số ALiBi đã huấn luyện và che cứng toàn bộ các khóa ở khoảng cách $\ge 128$ (`window=train_len`) khi đánh giá ở độ dài $T = 512$:

<!--en:7a33f43c-->
Việc loại bỏ toàn bộ các khóa ở khoảng cách $\ge 128$ không làm thay đổi perplexity của ALiBi: các đầu có hệ số góc dốc của nó vốn đã bỏ qua những khóa ở xa, còn các đầu có hệ số góc thoải chỉ tính một trung bình có trọng số độ gần trên diện rộng và không thu thêm lợi ích gì từ các byte vượt quá 128. Như vậy, một đường cong ngoại suy phẳng chỉ cho thấy phương pháp đó tránh bị hỏng trước các khóa ở xa, chứ không nhất thiết chứng tỏ nó trích xuất được thông tin tầm xa từ chúng.

<!--en:a0e5a8a0-->
### Mở rộng ngữ cảnh của mô hình đã huấn luyện

<!--en:3430fec0-->
Vì sao RoPE bị hỏng khi vượt quá độ dài huấn luyện $L = 128$, và ta có thể khắc phục bằng cách nào? Với bề rộng đầu chú ý $d_h = 32$, $16$ cặp tọa độ có chu kỳ $2\pi / \omega_m = 2\pi \cdot 10000^{m/16}$. Có $6$ cặp *nhanh* đầu tiên mang chu kỳ $\le 112 < 128$ nên đã hoàn thành trọn vẹn các vòng quay ngay trong cửa sổ huấn luyện; $10$ cặp *chậm* còn lại có chu kỳ từ $199$ đến $35{,}000$ nên bị quay sang những miền góc chưa từng thấy tại $n = 512$.

<!--en:16186e4c-->
*Nội suy vị trí* (position interpolation) :cite:`Chen.Wong.Chen.ea.2023` co giãn toàn bộ các góc đi tỷ lệ $128 / 512 = 1/4$ nhằm ánh xạ miền ngữ cảnh mới quay về đoạn đã huấn luyện $[0, 128)$. Tuy nhiên, việc co giãn cả các cặp nhanh mà không tinh chỉnh tiếp sẽ phá hủy độ lệch pha cục bộ dùng để phân biệt các byte kề nhau. Giữ nguyên các cặp nhanh và *chỉ* co giãn các cặp chậm – ý tưởng cốt lõi đằng sau *YaRN* :cite:`Peng.Quesnelle.Fan.ea.2024` và *co giãn nhận biết NTK* (tăng cơ số $b \mapsto b\, s^{d_h/(d_h - 2)}$) – giúp khôi phục phần lớn perplexity ngoại suy mà không tốn bất kỳ chi phí huấn luyện nào:

<!--en:ec44e8a7-->
Chỉ co giãn lại các cặp chậm đã cắt giảm perplexity ở độ dài 512 từ khoảng $27$ xuống còn khoảng $9$ mà không cần cập nhật một trọng số nào, và một bước tinh chỉnh ngắn ở độ dài mục tiêu sẽ xóa bỏ nốt khoảng cách còn lại (Bài tập :exref:`ex_positional-information-position-interpolation`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:767d02ff-->
Tự chú ý không che mặt nạ có tính đẳng biến hoán vị, thỏa mãn $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$ với mọi phép hoán vị token $\boldsymbol{\Pi}$. Các embedding vị trí cộng tính (học được hoặc dạng sin) phá vỡ tính đối xứng này ngay tại đầu vào, nhưng lại sinh ra các số hạng chéo nội dung–vị trí gắn chặt với chỉ số tuyệt đối và suy giảm chất lượng khi vượt quá độ dài huấn luyện. Việc đòi hỏi điểm số chú ý chỉ phụ thuộc vào độ lệch tương đối $j - i$ dẫn thẳng tới các phép quay phẳng trực giao trên truy vấn và khóa (*RoPE*), trong khi *ALiBi* trừ đi một lượng phạt khoảng cách tuyến tính theo từng đầu $-m_h(i - j)$. Khi vượt ra ngoài cửa sổ huấn luyện, RoPE suy giảm cụ thể ở các cặp tọa độ tần số thấp có bước sóng lớn hơn độ dài huấn luyện, và việc nội suy chọn lọc những cặp chậm đó trong khi giữ nguyên các cặp tần số cao giúp khôi phục hiệu năng trên ngữ cảnh dài.

<!--en:2294243a-->
## Bài tập

<!--en:f3b22fbe-->
1. **Vị trí phân biệt cho mã phân biệt.** Gọi $\mathbf{p}_i$ là hàng thứ $i$ của ma trận mã hóa dạng sin trong :eqref:`eq_sinusoidal-def` có bề rộng $d$, với các tần số $\omega_m = 1/10000^{2m/d}$.
    1. Hãy chứng minh rằng
       $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m),$$
       từ đó suy ra $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|^2$ và kết luận rằng cả hai đại lượng này đều chỉ phụ thuộc vào độ lệch $\delta$.
    1. Hãy kết luận rằng $\mathbf{p}_i = \mathbf{p}_{i'}$ chỉ khi $(i - i')\,\omega_m$ là bội nguyên của $2\pi$ với mọi $m$, và không có hai vị trí nguyên phân biệt nào có cùng một hàng mã hóa bất kể giá trị của `max_len`.
    1. Cặp nhanh nhất có chu kỳ $2\pi$, nên nó gần như lặp lại tại những độ lệch nguyên xấp xỉ bội của $2\pi$. Hãy tìm độ lệch $\delta < 512$ mà tại đó góc của cặp này tiến gần nhất tới một bội của $2\pi$, và cho biết góc dư tương ứng. Với $d = 32$, hãy so sánh $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|$ tại độ lệch này với giá trị tại $\delta = 1$, chỉ ra những cặp nào giữ cho hai vị trí gần lặp lại ấy vẫn tách biệt nhau, và liên hệ câu trả lời với cơ chế đếm nhị phân trong :numref:`subsec_pos-sinusoidal`.
   :exlabel:`ex_positional-information-distinct-positions-distinct-codes`

<!--en:0de0f84e-->
1. **Mã cộng tính trong điểm số chú ý.** Với phép mã hóa cộng tính của :numref:`subsec_pos-sinusoidal`, một đầu ở tầng thứ nhất chấm điểm hai đầu vào tại vị trí $i$ và $j$ bằng bốn số hạng trong :eqref:`eq_pos-four-terms`, với $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$.
    1. Gọi $\mathbf{J}$ là phép quay mặt phẳng đi góc $\pi/2$. Sử dụng :eqref:`eq_sinusoidal-rotation`, hãy chứng minh rằng số hạng vị trí–vị trí $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$ chỉ phụ thuộc vào $j - i$ khi $\mathbf{A}$ có dạng chéo theo khối gồm các khối kích thước $2 \times 2$ có dạng $a_m \mathbf{I} + b_m \mathbf{J}$, mỗi khối ứng với một cặp tần số. Bài tập :exref:`ex_positional-information-distinct-positions-distinct-codes` xét trường hợp $\mathbf{A} = \mathbf{I}$. Tiếp theo, hãy chứng minh rằng chỉ cần một phần tử khác không duy nhất của $\mathbf{A}$ ghép cặp hai cặp tần số khác nhau cũng đủ làm mất tính chất này.
    1. Hãy xác định khi nào số hạng nội dung–vị trí $\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j$ không đổi qua mọi phép tịnh tiến của $j$. Hãy dùng kết quả đó để giải thích sự thay đổi điểm số của mã hóa cộng tính trong phép kiểm tra tịnh tiến ở :numref:`subsec_pos-rope`, cũng như lý do RoPE không có số hạng nội dung–vị trí.
   :exlabel:`ex_positional-information-additive-codes`

<!--en:b50c4679-->
1. [code] **Ngoại suy thất bại ở đâu.** Các giá trị perplexity trong :numref:`subsec_pos-experiment` tại ngữ cảnh 512 lấy trung bình hàm mất mát trên toàn bộ các vị trí của mỗi chuỗi.
    1. Hãy kiểm tra bằng số rằng trong cả năm mô hình, các logit tại các vị trí từ 0 đến 127 của một chuỗi dài 512 khớp (tới sai số làm tròn dấu phẩy động) với các logit được tính chỉ từ 128 token đầu tiên của chuỗi đó. Hai tính chất nào của `TinyCharLM` đảm bảo điều này cho mọi phương pháp mã hóa vị trí?
    1. Hãy tính mất mát kiểm định tại từng vị trí của các chuỗi dài 512 cho cả năm mô hình, lấy trung bình trượt trên các cửa sổ 16 vị trí và vẽ đồ thị theo vị trí. Với từng phương pháp, đường cong rời khỏi mức nền dưới vị trí 128 từ chỗ nào, và mất mát nhảy vọt ngay tại vị trí 128 hay tăng dần lên?
    1. Hãy giới hạn mỗi truy vấn của `models['rope']` chỉ được nhìn 128 khóa gần nhất (tính cả chính nó) bằng cách thêm một ràng buộc dải băng vào mặt nạ nhân quả trong một lớp con ghi đè phương thức `attend`, sao chép các trọng số đã huấn luyện sang lớp con đó rồi đo lại. Hãy so sánh đường cong có cửa sổ ở vùng sau vị trí 128 với đường cong không cửa sổ ở vùng dưới vị trí 128. Liệu các độ lệch lớn hơn 127 có giải thích cho sự suy giảm của RoPE ở ngữ cảnh 512 hay không?
   :exlabel:`ex_positional-information-where-extrapolation-fails`

<!--en:dcdade14-->
1. **Các độ lệch bảo toàn tính đối xứng.** ● Giả sử một ma trận cố định $\mathbf{B} \in \mathbb{R}^{n \times n}$ được cộng vào ma trận điểm số $\mathbf{S}$ trong phần chứng minh trước khi lấy softmax, sao cho tầng tự chú ý (:numref:`sec_multihead-attention`) tính $\mathrm{softmax}(\mathbf{S} + \mathbf{B})\, \mathbf{X}\mathbf{W}_v$.
    1. Hãy chứng minh rằng mệnh đề đẳng biến vẫn đúng với mọi ma trận hoán vị $\boldsymbol{\Pi}$ thỏa mãn $\boldsymbol{\Pi}^\top \mathbf{B}
       \boldsymbol{\Pi} = \mathbf{B}$.
    1. Hãy tìm tất cả các ma trận $\mathbf{B}$ thỏa mãn điều kiện này với mọi phép hoán vị, và mô tả cách mỗi ma trận đó làm thay đổi trọng số chú ý.
    1. Khi bỏ mặt nạ nhân quả, độ lệch ALiBi trong :eqref:`eq_alibi-def` mở rộng đối xứng thành $B_{ij} = -m_h\,|i - j|$. Hãy xác định các phép hoán vị bảo toàn ma trận này, và nêu ý nghĩa của kết quả đó đối với một tầng không che mặt nạ chỉ nhận độ lệch này mà không có tín hiệu vị trí nào khác. Hãy giải thích vì sao ALiBi nhân quả trong :eqref:`eq_alibi-def` không chia sẻ tính đối xứng ấy.

<!--en:2d2411b9-->
1. **Sự ưu tiên độ lệch trong RoPE.** ● Hãy tách một truy vấn $\mathbf{q}$ và một khóa $\mathbf{k}$ thành $d_h/2$ cặp hai chiều $\mathbf{q}^{(m)},
   \mathbf{k}^{(m)} \in \mathbb{R}^2$ mà :eqref:`eq_rope-def` tác động lên, và gọi $\delta = j - i$ là độ lệch từ vị trí truy vấn $i$ tới vị trí khóa $j$.
    1. Hãy chứng minh rằng điểm số RoPE ở :eqref:`eq_rope-goal` bằng
       $$\sum_{m=0}^{d_h/2-1} \|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\| \cos(\delta\,\omega_m - \psi_m),$$
       trong đó $\psi_m$ là góc quay từ $\mathbf{k}^{(m)}$ sang $\mathbf{q}^{(m)}$ (tức góc $\varphi$ trong :numref:`fig_rope-rotation` nhưng mang dấu ngược lại).
    1. Hãy chọn các góc $\psi_m$ sao cho mọi cặp đều đóng góp giá trị cực đại tại độ lệch $\delta = -1$, tức token liền trước. Khi tất cả các tích $\|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\|$ đều bằng $c$, hãy chứng minh rằng điểm số (xem như hàm theo $\delta$) bằng $c$ nhân với một bản sao dịch chuyển của tích vô hướng $\mathbf{p}_i^\top
       \mathbf{p}_{i+\delta}$ trong Bài tập :exref:`ex_positional-information-distinct-positions-distinct-codes` ứng với bảng dạng sin có bề rộng $d_h$.
    1. Lấy $d_h = 32$ và xét truy vấn tại vị trí 127 chú ý lên các độ lệch $\delta = -127, \ldots, 0$. Giả sử các logit chú ý bằng đúng những điểm số này, với hệ số $1/\sqrt{d_h}$ đã được gộp vào $c$. Hãy tìm giá trị $c$ để độ lệch $-1$ nhận được một nửa tổng trọng số softmax, đồng thời xác định những độ lệch cạnh tranh mạnh nhất với nó. Những cặp tần số nào quyết định khoảng cách điểm số giữa độ lệch $-1$ và các vị trí lân cận của nó?
   :exlabel:`ex_positional-information-offset-preference-rope`

<!--en:317a171f-->
1. [extended] **Nội suy vị trí.** ● Ô mã cuối cùng của :numref:`subsec_pos-context-extension` co giãn các góc của những mô hình RoPE đã huấn luyện mà không cần huấn luyện lại. Bài tập này giải thích kết quả đó, bổ sung phép đổi cơ số của kỹ thuật co giãn nhận biết NTK và hoàn thiện quy trình bằng một bước tinh chỉnh.
    1. Hãy chứng minh rằng một cặp hoàn thành ít nhất một vòng quay trọn vẹn trong phạm vi độ lệch huấn luyện từ 0 đến 127 đã từng gặp mọi góc do độ lệch dài hơn sinh ra với sai lệch tối đa $\omega_m/2$ theo modulo $2\pi$. Hãy tính khoảng cách điểm số trong Bài tập :exref:`ex_positional-information-offset-preference-rope` giữa điểm số tại độ lệch $-1$ và điểm số tại các vị trí lân cận ứng với $d_h = 32$ trong ba trường hợp: trước khi co giãn, sau khi co giãn đồng loạt theo tỷ lệ $128/512$, và sau khi chỉ co giãn những cặp có chu kỳ vượt quá 128 vị trí. Hãy liên hệ kết quả thu được với các giá trị perplexity tại ngữ cảnh 128 trong ô mã đó.
    1. Hãy chứng minh rằng cơ số mới $b' = b\, s^{d_h/(d_h-2)}$ giữ nguyên $\omega_0$ và chia $\omega_{d_h/2-1}$ cho $s$. Hãy gán `rope_base` của `models['rope']` bằng cơ số này với $s = 4$, đánh giá mô hình tại độ dài 128, 256 và 512 mà không huấn luyện lại, rồi so sánh với hai cách co giãn trong ô mã trên.
    1. Hãy tinh chỉnh mô hình vài trăm bước tại ngữ cảnh 512 trên `d2l.WikiText103(batch_size=16, num_steps=512)` với từng cách trong hai cách co giãn của ô mã, mỗi cách xuất phát từ một bản sao của `models['rope']` đã huấn luyện. Hãy đánh giá lại tại độ dài 128, 256 và 512, rồi so sánh với mô hình chưa co giãn cũng như mô hình ALiBi của thí nghiệm trong :numref:`subsec_pos-experiment` ở cùng các độ dài đó.
   :exlabel:`ex_positional-information-position-interpolation`

<!--en:b1c6e1ed-->
[Thảo luận](https://d2l.discourse.group/t/36771)

<!--en:5b235496-->
Thông tin vị trí: dạng sin, học được, RoPE và ALiBi<br>**tính đẳng biến hoán vị · embedding tuyệt đối · embedding quay (RoPE) · ALiBi và NoPE · ngoại suy độ dài**

<!--en:7169724b-->
::: {.slide title="Vì sao riêng tự chú ý lại mù trước trật tự từ"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:04bc160b-->
- **Mù trật tự:** Hai câu *"dog bites man"* và *"man bites dog"* chứa cùng ba từ; khi đi qua tự chú ý không che mặt nạ, chúng sinh ra chính xác cùng các vector đầu ra ở những vị trí bị hoán vị.

<!--en:7ffa190c-->
- **Thách thức ngoại suy độ dài:** Các mô hình như GPT-2 small học một bảng tra cố định gồm $1{,}024$ vector vị trí, nên token thứ $1{,}025$ không có biểu diễn đã huấn luyện.

<!--en:75d51c34-->
- **Mục tiêu:** Đưa thông tin vị trí vào mô hình sao cho vừa bảo toàn khoảng cách tương đối vừa khái quát hóa vượt quá độ dài ngữ cảnh huấn luyện.

<!--en:5339050d-->
::: {.slide title="Định lý: tự chú ý không che mặt nạ có tính đẳng biến"}

<!--en:2eb43f08-->
[Đối xứng hoán vị]{.kicker}

<!--en:8d858e88-->
- **Tính đẳng biến hoán vị:** Với mọi ma trận hoán vị kích thước $n \times n$ là $\boldsymbol{\Pi}$ ($\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$):
  $$f(\boldsymbol{\Pi}\mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$$

<!--en:4d6468e6-->
- **Cơ chế bốn bước:** Các phép chiếu theo hàng giao hoán với $\boldsymbol{\Pi}$, điểm số biến đổi thành $\boldsymbol{\Pi}\mathbf{S}\boldsymbol{\Pi}^\top$, softmax theo hàng bảo toàn dạng $\boldsymbol{\Pi}\mathbf{A}\boldsymbol{\Pi}^\top$, và phép nhân với $\boldsymbol{\Pi}\mathbf{V}$ triệt tiêu qua $\boldsymbol{\Pi}^\top\boldsymbol{\Pi} = \mathbf{I}$.

<!--en:06011a8a-->
- **Bất biến theo độ sâu:** Việc xếp chồng số lượng tùy ý các tầng chú ý không che mặt nạ và MLP vẫn bảo toàn tính đẳng biến hoán vị.

<!--en:916900c4-->
::: {.slide title="Kiểm chứng tính đẳng biến hoán vị bằng mã lệnh"}

<!--en:7484a6ca-->
[Kiểm tra thực nghiệm]{.kicker}

<!--en:5b455e43-->
Truyền $8$ vector token ngẫu nhiên qua tầng `MultiHeadAttention` gồm $4$ đầu trước và sau một phép hoán vị ngẫu nhiên cho ra các kết quả khớp hệt nhau tới sai số làm tròn `float32`:

<!--en:0a33d6a6-->
Lưu ý rằng **mặt nạ nhân quả** phá vỡ tính đối xứng hoán vị ngay cả khi không có vector vị trí (**NoPE**), bởi truy vấn $i$ lấy trung bình trên $i + 1$ vị trí đứng trước.

<!--en:be01a357-->
::: {.slide title="Embedding vị trí tuyệt đối: bảng học được"}

<!--en:542058a6-->
[Mã hóa tuyệt đối]{.kicker}

<!--en:5b60b768-->
- **Phá vỡ đối xứng tại đầu vào:** Cộng vector vị trí $\mathbf{p}_i \in \mathbb{R}^d$ (hàng thứ $i$ của $\mathbf{P}$) vào mỗi token $\mathbf{x}_i$ giúp phá vỡ tính đẳng biến:
  $$\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq \boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$$

<!--en:832853f3-->
- **Bảng vị trí học được (BERT, GPT-2):** Xem $\mathbf{P} \in \mathbb{R}^{L_{\max} \times d}$ là một ma trận tham số tự do.

<!--en:d32a8900-->
- **Thất bại ngoại suy do gradient bằng không:** Khi huấn luyện ở độ dài $L = 128$, các hàng $128, \ldots, L_{\max}-1$ nhận gradient bằng không và vẫn chỉ là nhiễu ngẫu nhiên.

<!--en:7107bb2b-->
::: {.slide title="Mã hóa vị trí dạng sin qua các tần số"}

<!--en:385c3c56-->
[Mã tuyệt đối tất định]{.kicker}

<!--en:07d2de36-->
- Vaswani và cộng sự (2017) điền hàng thứ $i$ của $\mathbf{P} \in \mathbb{R}^{n \times d}$ bằng các hàm sin và cosin tại $d/2$ tần số cách đều theo cấp số nhân $\omega_m = 10000^{-2m/d}$:
  $$p_{i, 2m} = \sin(i\,\omega_m)$$
  $$p_{i, 2m+1} = \cos(i\,\omega_m)$$

<!--en:a76addc7-->
- **Bước sóng theo cấp số nhân:** Chu kỳ $2\pi / \omega_m$ tăng dần từ $2\pi \approx 6.28$ token ($m = 0$) tới $2\pi \times 10^4$ token (khoảng $35{,}000$ tại $m = d/2 - 1$ ứng với $d = 32$).

<!--en:a9bd3a1d-->
::: {.slide title="Hàm dạng sin như một bộ đếm nhị phân liên tục"}

<!--en:50843f62-->
[Hình học đa thang đo]{.kicker}

<!--en:5d4fefb7-->
- **Bộ đếm nhị phân liên tục:** Trong hệ nhị phân, bit có trọng số thấp nhất đổi trạng thái sau mỗi bước, bit kế tiếp sau mỗi $2$ bước, bit tiếp theo sau mỗi $4$ bước. Các cặp cột dạng sin thực hiện đúng cơ chế đó một cách trơn tru trên đường tròn đơn vị.

<!--en:ca38b7ce-->
- **Tích vô hướng chỉ phụ thuộc độ lệch:** Tích vô hướng giữa hai hàng dạng sin chỉ phụ thuộc vào độ lệch tương đối $\delta$ của chúng:
  $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m)$$

<!--en:5769ecc9-->
::: {.slide title="Dịch chuyển vị trí dưới dạng các phép quay phẳng 2×2"}

<!--en:1c761583-->
[Đẳng thức dịch chuyển lượng giác]{.kicker}

<!--en:0920a24c-->
- **Toán tử độ lệch tuyến tính:** Theo công thức cộng góc, phép dịch $i \mapsto i + \delta$ áp dụng một phép quay kích thước $2 \times 2$ *chỉ* phụ thuộc vào $\delta$:
  $$\begin{bmatrix} \cos(\delta \omega_m) & \sin(\delta \omega_m) \\ -\sin(\delta \omega_m) & \cos(\delta \omega_m) \end{bmatrix} \begin{bmatrix} \sin(i \omega_m) \\ \cos(i \omega_m) \end{bmatrix} = \begin{bmatrix} p_{i+\delta, 2m} \\ p_{i+\delta, 2m+1} \end{bmatrix}$$

<!--en:0a82d622-->
- **Độ lệch tương đối nằm sẵn trong $\mathbf{P}$:** Với mọi cặp tần số $m$, mã vị trí tại $i + \delta$ là một phép quay tuyến tính cố định của mã tại $i$.

<!--en:b6e30302-->
::: {.slide title="Vì sao việc cộng vector vị trí làm nhiễu điểm số"}

<!--en:80cb6803-->
[Khai triển bốn số hạng]{.kicker}

<!--en:e5f0f791-->
- **Khai triển $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$** với $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$ sinh ra bốn số hạng song tuyến tính.

<!--en:4883efba-->
- **Ghép cặp số hạng chéo tuyệt đối:** Hai số hạng chéo $\mathbf{x}_i^\top \mathbf{A}\,\mathbf{p}_j$ và $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{x}_j$ ghép trực tiếp nội dung token với các vector vị trí *tuyệt đối*, thay đổi mỗi khi $i$ và $j$ cùng tịnh tiến.

<!--en:5edffb21-->
- **Trộn chéo giữa các tần số:** Ngay cả $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{p}_j$ cũng đánh mất tính bất biến tịnh tiến khi $\mathbf{A}$ trộn lẫn các cặp tần số khác nhau.

<!--en:3d021a65-->
::: {.slide title="Xây dựng RoPE từ tính bất biến theo độ lệch tương đối"}

<!--en:973e861d-->
[Embedding vị trí quay (RoPE)]{.kicker}

<!--en:07b02b83-->
Thay vì cộng $\mathbf{p}_i$ vào $\mathbf{x}_i$, **embedding vị trí quay** (Su và cộng sự, 2021) biến đổi truy vấn và khóa theo kiểu *nhân tính* qua các ma trận $\mathbf{R}_i$ để mọi tích vô hướng chỉ phụ thuộc vào $j - i$:

<!--en:766f7427-->
- **1. Đồng nhất tại gốc không ($i = j = 0$):** $\mathbf{R}_0^\top \mathbf{R}_0 = \mathbf{R}_0$; yêu cầu đủ hạng buộc $\mathbf{R}_0 = \mathbf{I}$.

<!--en:73702c1b-->
- **2. Tính trực giao ($i = j$):** $\mathbf{R}_i^\top \mathbf{R}_i = \mathbf{R}_0 = \mathbf{I}$, nên mọi $\mathbf{R}_i$ đều trực giao và bảo toàn chuẩn của truy vấn/khóa.

<!--en:220abbf2-->
- **3. Đồng cấu nhóm:** $\mathbf{R}_{-i} = \mathbf{R}_i^\top$ và $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$, buộc $\mathbf{R}_i = \mathbf{R}_1^i$ (lũy thừa của một phần tử sinh trực giao $\mathbf{R}_1$, phân rã thành các phép quay phẳng kích thước $2 \times 2$).

<!--en:adbef69c-->
::: {.slide title="RoPE: các phép quay phẳng 2×2 chéo theo khối"}

<!--en:1f4fdb09-->
[Hình học của RoPE]{.kicker}

<!--en:03977158-->
- Phân hoạch $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_h}$ thành $d_h/2$ cặp tọa độ $(2m, 2m+1)$ rồi quay cặp thứ $m$ tại vị trí $i$ đi góc $i\,\omega_m$ với $\omega_m = 10000^{-2m/d_h}$:
  $$R(i\omega_m) = \begin{bmatrix} \cos(i\omega_m) & -\sin(i\omega_m) \\ \sin(i\omega_m) & \cos(i\omega_m) \end{bmatrix}$$

<!--en:cdc192dd-->
- **Tính bất biến tịnh tiến:** Dịch cả hai vị trí thêm $+3$ sẽ quay cả $\mathbf{q}$ và $\mathbf{k}$ đi cùng một góc $3\omega_m$, giữ nguyên góc hợp bởi hai vector (cũng như tích vô hướng của chúng).

<!--en:efdf3e51-->
- **Giữ nguyên giá trị không quay:** Chỉ truy vấn và khóa được quay, nhờ đó các vector giá trị luôn bất biến với phép tịnh tiến.

<!--en:7456c787-->
![RoPE quay mỗi cặp đặc trưng 2D một góc tỷ lệ với vị trí, bảo toàn các góc tương đối dưới phép tịnh tiến.](../img/mdl-attention-rope-rotation.svg){.nostretch width=100%}

<!--en:fce52cc3-->
::: {.slide title="Lập trình RoPE và kiểm tra tính bất biến tịnh tiến"}

<!--en:8e3495db-->
[Mã lệnh và kiểm chứng]{.kicker}

<!--en:a2f437e0-->
- Hàm `rope` tách các tọa độ chẵn (`0::2`) và lẻ (`1::2`), áp dụng phép quay $2 \times 2$ dùng góc `float32` ép kiểu về `x.dtype`, rồi đan xen các cặp trở lại.

<!--en:60825335-->
- Tịnh tiến toàn bộ $32$ vị trí thêm $1$, $17$ hoặc $480$ chỉ làm điểm số RoPE thay đổi ở mức sai số làm tròn `float32` ($\sim 10^{-6}$ đến $10^{-5}$), trong khi điểm số dạng sin cộng tính thay đổi tới $2.7$.

<!--en:12c12710-->
::: {.slide title="Lượng phạt khoảng cách (ALiBi) và chỉ dùng mặt nạ (NoPE)"}

<!--en:a58c6a2f-->
[Các phương án thay thế]{.kicker}

<!--en:97ca71f3-->
- **ALiBi (Press và cộng sự, 2022):** Trừ một lượng phạt khoảng cách tuyến tính khỏi điểm số nhân quả trước softmax ở đầu thứ $h$:
  $$\mathrm{score}_{ij}^{(h)} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \quad m_h = 2^{-8h/H}$$

<!--en:f7b00ff2-->
- **Hệ số góc đa tầm nhìn:** Các đầu dốc ($m_1 = 1/4$) tập trung cục bộ, trong khi các đầu thoải ($m_4 = 1/256$) tích hợp thông tin trên phạm vi rộng.

<!--en:6642e74d-->
- **NoPE (Kazemnejad và cộng sự, 2023):** Chỉ dựa thuần túy vào mặt nạ nhân quả (mở ra $i + 1$ khóa tại vị trí $i$) để phá vỡ tính đối xứng.

<!--en:d2cd6ea1-->
::: {.slide title="Năm phương pháp mã hóa vị trí trong TinyCharLM"}

<!--en:d1dbc8f7-->
[Kiến trúc thí nghiệm]{.kicker}

<!--en:02e9aeb1-->
- **Mô hình kiểm chuẩn (`TinyCharLM`):** Mô hình ngôn ngữ mức byte hai khối chỉ dùng chú ý ($d = 128, H = 4, d_h = 32$, buộc chung đầu ra) được huấn luyện trên WikiText-103 ở độ dài $n = 128$.

<!--en:206e2518-->
- **Các phương pháp tại đầu vào (`learned`, `sinusoidal`):** Cộng vector vị trí một lần duy nhất bên trong `embed(X)`.

<!--en:4bb9935a-->
- **Các phương pháp tại tầng chú ý (`rope`, `alibi`, `none`):** Giữ nguyên embedding và tác động bên trong lệnh gọi `attend` của từng khối.

<!--en:f19504de-->
::: {.slide title="Lập trình embed, alibi và attend"}

<!--en:0b473ed6-->
[Lập trình TinyCharLM]{.kicker}

<!--en:285cd9c6-->
RoPE quay `q` và `k` ở mỗi khối; ALiBi cộng độ lệch `-m_h * (i - j)` vào các điểm số:

<!--en:aebe575f-->
::: {.slide title="Huấn luyện ngắn (128), kiểm tra dài (128, 256, 512)"}

<!--en:4934aaaa-->
[Kiểm chuẩn ngoại suy]{.kicker}

<!--en:4e1116ab-->
Sau khi huấn luyện $3$ hạt giống cho mỗi phương pháp trong $3{,}000$ bước AdamW ở ngữ cảnh $n = 128$, ta đánh giá perplexity mức byte trên tập kiểm định từ cùng chuỗi byte WikiText-103 được gom lại thành các cửa sổ $n \in \{128, 256, 512\}$:

<!--en:d504b150-->
::: {.slide title="Phân tích perplexity trong miền và ngoài miền"}

<!--en:de1bc839-->
[Vì sao ngoại suy thất bại]{.kicker}

<!--en:f8f859e3-->
Vì mặt nạ nhân quả đảm bảo các vị trí $0 \ldots 127$ luôn tính ra các logit y hệt nhau bất kể tổng độ dài cửa sổ, mọi mức tăng perplexity tại $n \in \{256, 512\}$ đều xuất phát từ các vị trí $\ge 128$:

<!--en:0f2a51f8-->
- **RoPE thắng trong miền ($7.3$ tại $n = 128$) nhưng suy giảm mạnh tại $512$ ($\approx 27$):** Các phép quay thuần độ lệch tạo ra thiên kiến quy nạp mạnh nhất trong cửa sổ đã huấn luyện, nhưng ở độ lệch $> 127$ các cặp tần số thấp quay sang những miền góc chưa từng xuất hiện khi huấn luyện.

<!--en:041727e7-->
- **Vị trí học được ($9.6 \to 20$–$25$) và dạng sin ($\approx 9.7 \to \approx 15.5$):** Embedding học được đụng phải các hàng ngẫu nhiên chưa huấn luyện $128 \ldots 511$; các cột chậm dạng sin nhận những tổ hợp mới xung đột với các số hạng chéo nội dung–vị trí.

<!--en:b7f585cf-->
- **NoPE chững lại ở đường cơ sở bigram mức byte ($11.6$):** Không có mã vị trí tường minh, mô hình hai khối chỉ dùng chú ý dự đoán gần như hoàn toàn dựa vào byte hiện tại trong luồng phần dư.

<!--en:7b6c3b50-->
::: {.slide title="Cạm bẫy: perplexity phẳng có đồng nghĩa với khai thác tầm xa?"}

<!--en:866a7db4-->
[Thăm dò ALiBi ngoài phạm vi cửa sổ]{.kicker}

<!--en:6ba9a296-->
Perplexity của ALiBi giữ phẳng hoàn toàn ở mức $\approx 9.9$ khi tăng từ $n = 128$ lên $n = 512$. Liệu ALiBi thực sự trích xuất thông tin hữu ích từ các byte cách xa $\ge 128$ vị trí về trước, hay nó chỉ đơn giản là phớt lờ chúng?

<!--en:2fe4c0bc-->
**Ghi chú chẩn đoán:** Việc che cứng toàn bộ các khóa ở khoảng cách $\ge 128$ (`WindowedALiBi`) giữ nguyên perplexity của ALiBi tại độ dài $512$ ($9.9$). Các đầu dốc ($1, 2$) gán trọng số $0.000$ cho vùng vượt quá $128$, còn các đầu thoải ($3, 4$) chỉ tính trung bình độ gần trên diện rộng. Đường cong ngoại suy phẳng chỉ cho thấy một phương pháp *tránh bị hỏng* trước các khóa ở xa, chứ không chứng tỏ nó *truy xuất* được thông tin từ đó.

<!--en:b42514ca-->
::: {.slide title="Vì sao RoPE bị hỏng: cặp tần số nhanh so với cặp tần số chậm"}

<!--en:ef8b95ed-->
[Phân rã tần số]{.kicker}

<!--en:92dc3930-->
- **6 cặp nhanh ($m = 0 \ldots 5$, chu kỳ $\le 112 < 128$):** Đã hoàn thành trọn vẹn các vòng quay $2\pi$ bên trong cửa sổ huấn luyện $128$ byte; mọi góc tại độ lệch $400$ đều đã từng gặp theo modulo $2\pi$.

<!--en:e41f760c-->
- **10 cặp chậm ($m = 6 \ldots 15$, chu kỳ từ $199$ đến $35{,}000 > 128$):** Quay sang những vùng góc chưa từng thấy tại $n = 512$, làm sai lệch tích vô hướng QK.

<!--en:cdda6d8a-->
- **Co giãn chọn lọc cặp chậm:** Giữ nguyên hệ số tỷ lệ $1.0$ cho các cặp nhanh (bảo toàn pha byte cục bộ) và chỉ co giãn các cặp chậm theo tỷ lệ $128/512 = 0.25$.

<!--en:821a05f7-->
::: {.slide title="Mở rộng ngữ cảnh không cần huấn luyện lại bằng co giãn cặp chậm"}

<!--en:880d147a-->
[Nội suy chọn lọc]{.kicker}

<!--en:4e52af0e-->
Giữ nguyên $6$ cặp nhanh (`scale = 1.0`) và *chỉ* nhân $10$ cặp chậm với $128/512 = 0.25$ giúp khôi phục perplexity ở độ dài $512$ từ $\approx 27$ xuống $\approx 9$ **mà không cần cập nhật bất kỳ trọng số nào của mô hình**:

<!--en:d280c1fc-->
Việc co giãn đồng loạt mọi cặp (`all pairs`) mà không tinh chỉnh làm hỏng độ phân giải byte cục bộ ở mọi độ dài ngữ cảnh (perplexity $\sim 40\text{--}41$, tệ hơn cả mô hình bigram), trong khi co giãn chọn lọc cặp chậm bảo toàn pha cục bộ và chỉ nén những góc chậm nằm ngoài phân phối huấn luyện.

<!--en:62ac33bb-->
::: {.slide title="Công thức thực tế: YaRN và co giãn nhận biết NTK"}

<!--en:5ab26556-->
[Kỹ thuật LLM ngữ cảnh dài]{.kicker}

<!--en:6fc3f2cc-->
Các mô hình ngôn ngữ trọng số mở hiện đại mở rộng ngữ cảnh RoPE từ $4\text{K}$/$8\text{K}$ lên $128\text{K}+$ bằng hai kỹ thuật co giãn tần số có quan hệ mật thiết:

<!--en:5704506c-->
- **Co giãn cơ số nhận biết NTK:** Thay cơ số RoPE $b = 10000$ bằng $b' = b \cdot s^{d_h / (d_h - 2)}$ với hệ số mở rộng ngữ cảnh $s = L_{\textrm{new}} / L_{\textrm{train}}$.
  - Cặp $m = 0$ giữ nguyên tần số $\omega_0 = (b')^0 = 1$ radian/token (bảo toàn độ phân giải cục bộ).
  - Cặp chậm nhất $m = (d_h - 2)/2$ có tần số bị chia cho $(b'/b)^{(d_h-2)/d_h} = s$, thu gọn ngữ cảnh dài gấp $s$ lần vào đúng cung góc đã huấn luyện.

<!--en:6d49bda8-->
- **YaRN (Yet another RoPE extensioN, Peng và cộng sự, 2024):** Giữ nguyên các tần số nhanh ($\text{scale} = 1$), nội suy tuyến tính các tần số chậm ($\text{scale} = 1/s$), chuyển tiếp mượt các tần số trung gian bằng hàm dốc trơn và áp dụng hệ số co giãn nhiệt độ softmax, theo sau là một bước tinh chỉnh ngắn.

<!--en:2c379d9a-->
::: {.slide title="Kiểm tra khái niệm: đối xứng, RoPE và ngoại suy"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:fbc3c5d2-->
Kiểm tra mức độ nắm vững của bạn về mã hóa vị trí và mở rộng ngữ cảnh:

<!--en:b47fd322-->
1. **Góc tương đối trong RoPE:** Cặp $m = 0$ quay với tốc độ $\omega_0 = 1\text{ rad/token}$. Nếu một truy vấn và một khóa có cùng vector cặp-$0$ khi chưa quay, góc giữa hai vector cặp-$0$ của chúng bằng bao nhiêu khi truy vấn ở vị trí $i = 3$ và khóa ở vị trí $j = 5$? Kết quả ra sao nếu $i = 1{,}003$ và $j = 1{,}005$?

<!--en:0dc7c8f7-->
2. **Các số hạng chéo cộng tính:** Trong khai triển $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$, những số hạng nào thay đổi khi ta dịch đồng thời cả hai token thêm $+17$ vị trí ($i \mapsto i+17$, $j \mapsto j+17$)?

<!--en:463de279-->
3. **Tính cơ số nhận biết NTK:** Để mở rộng một đầu có bề rộng $d_h = 64$ từ $4\text{K}$ lên $16\text{K}$ token ($s = 4$) bằng kỹ thuật co giãn nhận biết NTK từ cơ số $b = 10{,}000$, cơ số mới $b'$ bằng bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:2f75b359-->
1. **Đều bằng $2\text{ radians}$ trong cả hai trường hợp** ($(5 - 3)\omega_0 = (1005 - 1003)\omega_0 = 2$). Chỉ có độ lệch tương đối $j - i$ mới ảnh hưởng tới góc hợp bởi hai vector và tích vô hướng.

<!--en:464c366f-->
2. **Các số hạng chéo nội dung–vị trí** $\mathbf{x}_i^\top\mathbf{A}\mathbf{p}_j$ và $\mathbf{p}_i^\top\mathbf{A}\mathbf{x}_j$ (cùng với $\mathbf{p}_i^\top\mathbf{A}\mathbf{p}_j$ trừ phi $\mathbf{A}$ chéo theo khối gồm các phép quay có nhân tỷ lệ kích thước $2 \times 2$).

<!--en:88789151-->
3. **$b' = 10{,}000 \times 4^{64/62} \approx 41{,}826$**, giá trị này giữ nguyên $\omega_0 = 1$ đồng thời chia tần số chậm nhất $\omega_{31}$ cho $4$.

<!--en:963d3627-->
::: {.slide title="Tóm tắt: thông tin vị trí trong cơ chế chú ý"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:037bce8a-->
| Phương pháp | Quy tắc đưa vào | Bất biến theo độ lệch tương đối? | PPL trong miền ($128$) | PPL ngoại suy ($512$) | Điểm mạnh và hạn chế chính |

<!--en:771888a7-->
| **NoPE** | Chỉ dùng mặt nạ nhân quả $j \le i$ | Không áp dụng | $\approx 11.7$ | $\approx 11.8$ | Chi phí bằng không, nhưng phân giải vị trí yếu ở mô hình nông |

<!--en:037bbfdf-->
| **Học được** | $\mathbf{x}_i + \mathbf{p}_i$ (bảng khả huấn) | Không | $9.6$ | $20$–$25$ | Đơn giản, linh hoạt trong miền; các hàng $\ge L_{\textrm{train}}$ có gradient bằng không |

<!--en:aa6ceb2c-->
| **Dạng sin** | $\mathbf{x}_i + \mathbf{p}_i/\sqrt{d}$ (hàm sin cố định) | Không (do số hạng chéo) | $\approx 9.7$ | $\approx 15.5$ | Bộ đếm không tham số; các số hạng chéo cộng tính bị vỡ khi dịch vị trí |

<!--en:c5d3ea58-->
| **ALiBi** | $s_{ij} - m_h(i - j)$ | Có | $\approx 10$ | **$9.9$** | Ngoại suy phẳng nhờ thiên kiến độ gần; làm suy giảm các khóa ở xa |

<!--en:e797bed4-->
| **RoPE** | $(\mathbf{R}_i\mathbf{q}_i)^\top(\mathbf{R}_j\mathbf{k}_j) = \mathbf{q}_i^\top\mathbf{R}_{j-i}\mathbf{k}_j$ | **Có (chính xác)** | **$7.3$** | $\approx 27 \to \mathbf{\approx 9}^*$ | Chất lượng trong miền tốt nhất; $*$co giãn cặp chậm / YaRN khôi phục ngữ cảnh dài |
