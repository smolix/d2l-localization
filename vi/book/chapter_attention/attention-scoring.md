<!--en:eff35701-->
# Chấm điểm chú ý và che mặt nạ

<!--en:79bcc1ee-->
Trong :numref:`sec_attention-pooling`, các trọng số chú ý được xác định bởi một hạt nhân Gauss cố định dựa trên khoảng cách Euclid trong không gian đầu vào. Tuy nhiên, trong mô hình chuỗi, độ tương đồng phải được học từ dữ liệu: một động từ đang tìm chủ ngữ của nó cần từ đóng vai trò cú pháp đó, chứ không phải vector embedding thô gần nhất. Việc biến phép tra cứu mềm thành một tầng mạng khả huấn đặt ra hai câu hỏi: tầng đó nên tính hàm chấm điểm $a(\mathbf{q}, \mathbf{k})$ nào và những cặp truy vấn–khóa nào cần bị loại khỏi phép tra cứu?

<!--en:765f696d-->
Vì một đầu chú ý đọc $n = 1{,}024$ token phải tính giá trị cho $n^2 = 1{,}048{,}576$ cặp truy vấn–khóa trên mỗi chuỗi, phép chấm điểm phải có chi phí tính toán thấp và ánh xạ gọn gàng lên phần cứng nhân ma trận. Hơn nữa, các cặp không hợp lệ (chẳng hạn như các token đệm trong một minibatch có độ dài thay đổi hoặc các token tương lai trong mô hình ngôn ngữ tự hồi quy) phải được triệt tiêu về số không trước bước chuẩn hóa.

<!--en:360b0c97-->
Mục này xây dựng cơ chế *chú ý tích vô hướng có chuẩn hóa tỷ lệ* (scaled dot-product attention) $\mathbf{q}^\top\mathbf{k}/\sqrt{d}$, giải thích cách hệ số $1/\sqrt{d}$ ngăn chặn hiện tượng bão hòa softmax tại thời điểm khởi tạo, lập trình phép che mặt nạ kiểu boolean cùng phép kết hợp mặt nạ, đồng thời minh họa cách cơ chế chú ý học được có thể khôi phục các phép căn chỉnh chuỗi chỉ từ tín hiệu giám sát ở đầu ra.

<!--en:cc1a6ca7-->
## Chú ý tích vô hướng

<!--en:e084fc70-->
Khai triển bình phương khoảng cách mang dấu âm của hạt nhân Gauss có bề rộng băng thông đơn vị từ :numref:`sec_attention-pooling` cho ta một tích vô hướng cộng với hai bình phương chuẩn:

<!--en:2d46eee9-->
Vì $-\tfrac{1}{2}\|\mathbf{q}\|^2$ là hằng số trên mọi khóa $i$, bước chuẩn hóa softmax sẽ triệt tiêu hạng tử này. Nếu mọi khóa có cùng chuẩn, hạng tử $-\tfrac{1}{2}\|\mathbf{k}_i\|^2$ cũng bị triệt tiêu theo. Việc lược bỏ cả hai hạng tử chuẩn ngay cả khi chuẩn của các khóa khác nhau cho ta *điểm số tích vô hướng* (dot-product score) $\mathbf{q}^\top
\mathbf{k}_i$. Khác với hạt nhân Gauss vốn phạt các giá trị $\|\mathbf{k}_i\|$ lớn, tích vô hướng cho phép chuẩn của khóa đóng vai trò như một tiên nghiệm nhân tính: khóa dài hơn sẽ thu hút trọng số lớn hơn từ mọi truy vấn cùng hướng với nó (Bài tập :exref:`ex_queries-keys-values-average-two-values`c).

<!--en:eedb06e3-->
Thay vào đó, các mô hình dịch máy nơ-ron đời đầu sử dụng một mạng MLP một tầng ẩn được gọi là *chú ý cộng tính* (additive attention) :cite:`Bahdanau.Cho.Bengio.2014`:

<!--en:8f9827da-->
với các ma trận học được $\mathbf{W}_q \in \mathbb{R}^{r \times d_q}$, $\mathbf{W}_k \in \mathbb{R}^{r \times d_k}$ và vector trọng số $\mathbf{w}_v \in \mathbb{R}^{r}$. Mặc dù chấm điểm cộng tính và chấm điểm tích vô hướng có số phép toán tiệm cận tương đương nhau ($O(nmr)$ so với $O(nmd)$ cho $n$ truy vấn và $m$ khóa), chú ý cộng tính buộc phải cấp phát một tensor kích hoạt ẩn kích thước $n \times m
\times r$ và áp dụng hàm $\tanh$ theo từng phần tử. Chú ý tích vô hướng tính toàn bộ $n \times m$ điểm số chỉ trong một phép nhân ma trận duy nhất $\mathbf{Q}\mathbf{K}^\top$. Điểm số song tuyến tính kém tổng quát hơn một mạng MLP, nhưng sự thiếu hụt này không gây hệ quả thực tế nào khi bản thân các truy vấn và khóa được tạo ra từ các phép chiếu học được $(\mathbf{W}_q \mathbf{q})^\top (\mathbf{W}_k \mathbf{k})$ (xem thêm Bài tập :exref:`ex_attention-scoring-additive-near-zero`).

<!--en:71931340-->
Vẫn còn lại một hệ số chuẩn hóa tỷ lệ then chốt. Giả sử các tọa độ của $\mathbf{q},
\mathbf{k} \in \mathbb{R}^d$ là các biến ngẫu nhiên độc lập có kỳ vọng bằng $0$ và phương sai bằng $1$. Khi đó, mỗi số hạng $q_j k_j$ có kỳ vọng bằng $0$ và phương sai bằng $1$, nên tổng $\mathbf{q}^\top \mathbf{k}$ có kỳ vọng bằng $0$ và phương sai bằng $d$ (độ lệch chuẩn bằng $8$ tại $d = 64$). Để ngăn các tích vô hướng lớn đẩy hàm softmax vào vùng triệt tiêu gradient khi $d$ lớn, :citet:`Vaswani.Shazeer.Parmar.ea.2017` chia cho $\sqrt{d}$ nhằm khôi phục phương sai đơn vị, thu được điểm số *tích vô hướng có chuẩn hóa tỷ lệ*:

<!--en:f42d7a71-->
Ở đây $1/\sqrt{d}$ đóng vai trò nhiệt độ nghịch đảo $1/\sigma^2$ trong :numref:`sec_attention-pooling`, được hiệu chỉnh tự động theo bề rộng vector $d$. Sau đó, bước chuẩn hóa softmax cho ta các trọng số chú ý

<!--en:1adb1c4c-->
và đầu ra $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\, \mathbf{v}_i$.

<!--en:7bf4dd3f-->
### Ví dụ minh họa

<!--en:5b1b13f5-->
Xét $d = 4$ (nên $1/\sqrt{d} = 1/2$) với hai truy vấn và ba cặp khóa–giá trị:

<!--en:f0c0bafc-->
1. *Điểm số:* $\mathbf{q}_1$ có tích vô hướng thô $(4, 0, 0)$ với ba khóa; $\mathbf{q}_2$ có $(0, 2, 2)$.

<!--en:505fc8f6-->
2. *Chuẩn hóa tỷ lệ:* Chia cho $\sqrt{4} = 2$ cho ta $(2, 0, 0)$ và $(0, 1, 1)$.

<!--en:fdae2e2b-->
3. *Softmax:* $\mathbf{q}_1$ gán các trọng số $\big(e^2/(e^2 + 2),\, 1/(e^2 + 2),\, 1/(e^2 + 2)\big) \approx
   (0.787, 0.107, 0.107)$; $\mathbf{q}_2$ gán $\big(1/(1 + 2e),\, e/(1 + 2e),\, e/(1 + 2e)\big) \approx
   (0.155, 0.422, 0.422)$.

<!--en:3b6ef542-->
4. *Tổng có trọng số:* $\mathbf{o}_1 = 0.787\,\mathbf{v}_1 + 0.107\,\mathbf{v}_2
   + 0.107\,\mathbf{v}_3 \approx (0.893, 0.213)$ và $\mathbf{o}_2 \approx
   (0.578, 0.845)$.

<!--en:916f53f1-->
Ngay cả một khóa trực giao cũng nhận trọng số softmax khác không ($0.107$), và các khóa có điểm số bằng nhau trên các tọa độ hoạt động của một truy vấn ($\mathbf{k}_2$ và $\mathbf{k}_3$ dưới $\mathbf{q}_2$) sẽ chia đều phần trọng số còn lại. Nếu bỏ qua hệ số tỷ lệ $1/2$, trọng số của $\mathbf{q}_1$ đặt lên $\mathbf{k}_1$ sẽ tăng vọt từ $0.787$ lên $e^4/(e^4 + 2) \approx 0.96$.

<!--en:7502f5a3-->
### Phương sai điểm số và hệ số $1/\sqrt{d}$

<!--en:31410242-->
Khi một điểm số vượt trội hơn hẳn tất cả các điểm số còn lại, vector trọng số $\boldsymbol{\alpha}$ tiến dần về vector one-hot và hàm softmax bị *bão hòa* (saturate). Ma trận Jacobi của $\boldsymbol{\alpha} = \mathrm{softmax}(\mathbf{a})$,

<!--en:0e391e57-->
hội tụ về ma trận không khi $\boldsymbol{\alpha}$ trở thành one-hot (Bài tập :exref:`ex_attention-scoring-softmax-jacobian`). Trong một hàng bị bão hòa, gradient lan truyền ngược theo các điểm số sẽ bị triệt tiêu, khiến các khóa chưa được chọn rất khó tăng trọng số trong quá trình huấn luyện.

<!--en:347a7a9e-->
Ta có thể đo hiệu ứng này trên các truy vấn ngẫu nhiên tuân theo phân phối chuẩn tắc ($2{,}048$ truy vấn, mỗi truy vấn chú ý trên $64$ khóa ngẫu nhiên) qua các số chiều $d \in
\{4, \ldots, 512\}$, so sánh điểm số chưa chuẩn hóa tỷ lệ với điểm số được nhân tỷ lệ $1/\sqrt{d}$. Trọng số phân bố đều trên $64$ khóa có entropy bằng $\log 64 \approx
4.16$ nat, trong khi phân phối one-hot có entropy bằng $0$.

<!--en:8c243bad-->
Quét bề rộng đầu chú ý $d$ từ $4$ đến $512$ trên trục logarit cho thấy chú ý tích vô hướng chưa chuẩn hóa tỷ lệ bị sụp đổ entropy nhanh chóng khi $d$ tăng, trong khi việc nhân tỷ lệ $1/\sqrt{d}$ giữ cho entropy chú ý phẳng qua mọi bề rộng:

<!--en:3ca69b1c-->
Bảng dưới đây trình bày entropy, trọng số cực đại trung bình và chuẩn Frobenius trung bình của ma trận Jacobi của softmax tại năm giá trị bề rộng.

<!--en:72db801b-->
Khi chuẩn hóa tỷ lệ bằng $1/\sqrt{d}$, entropy duy trì gần mức $\log 64 - \tfrac{1}{2}
\approx 3.66$ nat ở mọi bề rộng (Bài tập :exref:`ex_attention-scoring-entropy-of-random-scores`), với trọng số cực đại $\approx 0.11$ và chuẩn ma trận Jacobi $\approx 0.18$. Nếu không chuẩn hóa tỷ lệ, độ lệch chuẩn của điểm số tăng theo $\sqrt{d}$: tại $d = 512$, entropy sụp xuống $\approx 0.2$ nat, khóa đứng đầu chiếm hơn $90\%$ trọng số ngay khi khởi tạo ngẫu nhiên và chuẩn ma trận Jacobi giảm đi một nửa. Việc nhân tỷ lệ $1/\sqrt{d}$ tách biệt độ sắc nhọn ban đầu của softmax khỏi bề rộng đầu chú ý, đồng thời vẫn để các phép chiếu học được tự do làm sắc nhọn trọng số trong quá trình huấn luyện (một khi truy vấn và khóa đã căn chỉnh với nhau, tích vô hướng tăng theo $O(d)$, tạo động lực cho phép chia tỷ lệ $1/d$ trong tham số hóa cập nhật cực đại ở :numref:`sec_scaling`). Nhiều mô hình gần đây thậm chí không giao phó nhiệt độ cho các phép chiếu: chúng chuẩn hóa truy vấn và khóa về độ dài đơn vị rồi học thang điểm số như một tham số riêng, một thiết kế gọi là *QK-norm* mà ta sẽ gặp trong :numref:`sec_transformer-block`.

<!--en:a2344bb8-->
Phép chuẩn hóa tỷ lệ này cố định độ sắc nhọn theo bề rộng $d$, nhưng không cố định theo số lượng khóa $m$. Với các điểm số có phương sai đơn vị, entropy xấp xỉ $\log m -
\tfrac{1}{2}$, nên các trọng số trải ra trên khoảng $0.6\,m$ khóa: một tỷ lệ cố định của ngữ cảnh bất kể ngữ cảnh dài bao nhiêu. Phép tra cứu cũng bị pha loãng theo cùng cách đó. Nếu khóa khớp dẫn trước mỗi khóa trong $m - 1$ khóa còn lại một khoảng cách điểm số $g$, nó nhận trọng số $1/(1 + (m-1)e^{-g})$. Khoảng cách $g = 9$ mang lại trọng số khoảng $0.9$ giữa $1{,}000$ khóa nhưng chưa tới $0.1$ giữa $100{,}000$ khóa. Để duy trì độ sắc nhọn, khoảng cách điểm số phải tăng theo $\log m$. Do đó, một mô hình được huấn luyện ở một độ dài ngữ cảnh sẽ chú ý phân tán hơn khi chạy trên ngữ cảnh dài hơn; đây là lý do một số mô hình tăng hệ số tỷ lệ điểm số theo độ dài ngữ cảnh (:numref:`sec_attention-further-reading`).

<!--en:c4d98b0a-->
## Che mặt nạ

<!--en:919f31c0-->
Hai điều kiện chuẩn thường loại trừ các cặp truy vấn–khóa cụ thể khỏi cơ chế chú ý:

<!--en:41702b19-->
1. **Đệm:** Khi các chuỗi có độ dài không bằng nhau được đệm thêm token `<blank>` để tạo thành một minibatch, không truy vấn nào được phép chú ý tới các vị trí đệm.

<!--en:1ba4e8fa-->
2. **Tính nhân quả:** Trong mô hình hóa ngôn ngữ tự hồi quy, truy vấn tại vị trí $t$ chỉ được phép chú ý tới các khóa tại các vị trí $j \le t$.

<!--en:9e038af0-->
Cả hai ràng buộc đều được biểu diễn bằng một tensor *mặt nạ* (mask) kiểu boolean mang giá trị `True` tại những nơi truy vấn $i$ được phép chú ý tới khóa $j$.

<!--en:f30dd2a1-->
### Phép toán softmax có che mặt nạ

<!--en:f87fde03-->
Để giữ nguyên kích thước tensor dày, phép *softmax có che mặt nạ* (masked softmax) thay thế các điểm số bị loại (`~mask`) bằng một số âm lớn trước khi gọi `softmax`. Việc chọn giá trị điền này đòi hỏi sự cẩn trọng trên các định dạng dấu phẩy động:

<!--en:441091d6-->
* Một hằng số gán cứng chẳng hạn như $-10^6$ sẽ gây tràn số trong float16 (định dạng có độ lớn hữu hạn tối đa là $65{,}504$).

<!--en:dad43285-->
* Giá trị $-\infty$ nguyên văn sinh ra `NaN` bất cứ khi nào toàn bộ một hàng truy vấn bị che bỏ, bởi vì hàm softmax ổn định số học trừ đi giá trị lớn nhất của hàng là $-\infty$, tạo thành $-\infty - (-\infty) = \mathrm{NaN}$.

<!--en:d0d9c4e6-->
* Sử dụng giá trị *hữu hạn* âm nhất của kiểu dữ liệu tensor (`finfo(dtype).min`) làm các hàm mũ bị loại hụt số về đúng số không trong float16, bfloat16 và float32 mà không sinh ra `NaN`. Đối với bất kỳ hàng truy vấn nào có toàn bộ khóa bị che (`~mask.any(-1)`), hàm `masked_softmax` sẽ tường minh gán các trọng số kết quả về số không.

<!--en:4991cabf-->
Vì `mask` chỉ cần tương thích lan truyền (broadcast) với `X`, một mặt nạ đệm dùng chung cho mọi truy vấn trong cùng một chuỗi có thể được lưu với kích thước `(batch, 1, keys)`.

<!--en:774c6325-->
Trên một batch gồm hai chuỗi có điểm số bằng không với độ dài $4$ và độ dài hợp lệ lần lượt là $2$ và $3$, hàm `masked_softmax` phân phối trọng số đều trên tiền tố hợp lệ của mỗi hàng:

<!--en:7e834401-->
### Che mặt nạ nhân quả

<!--en:a39c5cd9-->
Mặt nạ nhân quả chỉ cho phép truy vấn $i$ chú ý tới khóa $j$ nếu $j \le i$, tạo thành một ma trận tam giác dưới loại bỏ $n(n-1)/2$ trong tổng số $n^2$ cặp ($523{,}776$ cặp tại $n = 1{,}024$). Khi `num_queries < num_keys` (chẳng hạn trong quá trình sinh văn bản có bộ nhớ đệm), hàm `causal_mask` căn chỉnh các truy vấn khớp với những vị trí cuối cùng của chuỗi.

<!--en:d6d880d9-->
### Kết hợp mặt nạ

<!--en:bec7b2ad-->
Khi nhiều ràng buộc cùng có hiệu lực, một cặp chỉ hợp lệ nếu mọi ràng buộc đều cho phép nó; do đó, các mặt nạ boolean kết hợp với nhau thông qua phép hội logic AND (`&`) kèm cơ chế lan truyền (:numref:`fig_mask-algebra`).

<!--en:cc20a6ce-->
![Các mặt nạ kết hợp với nhau bằng phép hội logic AND. Với một chuỗi có độ dài 6 và độ dài hợp lệ bằng 3, mặt nạ đệm lưu một hàng khóa và cơ chế lan truyền lặp lại hàng đó cho mọi truy vấn (màu nhạt); mặt nạ nhân quả là một tam giác dưới; phép AND của chúng chỉ cho phép một cặp khi cả hai mặt nạ cùng cho phép. Hàng là truy vấn, cột là khóa và các ô được tô màu là những vị trí được phép.](../img/mdl-attention-mask-algebra.svg)

<!--en:2eb80812-->
Việc kết hợp mặt nạ đệm (độ dài hợp lệ $6$ và $3$) với mặt nạ nhân quả trên các điểm số bằng nhau tạo ra một tam giác nhân quả đầy đủ cho chuỗi thứ nhất và cắt cụt toàn bộ các hàng của chuỗi thứ hai tại khóa $3$:

<!--en:ae1132a4-->
Ở chuỗi ngắn hơn, bản thân các truy vấn từ $4$ đến $6$ là vị trí đệm, nhưng mỗi truy vấn này vẫn có các khóa hợp lệ vì tam giác nhân quả luôn vươn ngược về tới khóa $1$. Đây là tính chất của hình dạng mặt nạ chứ không phải của phép AND. Nếu ta kết hợp mặt nạ đệm với mặt nạ *cửa sổ trượt* vốn chỉ cho mỗi truy vấn nhìn thấy vài khóa gần nhất của nó, một truy vấn có cửa sổ nằm trọn bên trong vùng đệm sẽ không còn giữ được khóa hợp lệ nào cả. Những mặt nạ tưởng chừng vô hại khi đứng riêng lẻ lại có thể để trống cả một hàng khi kết hợp cùng nhau, và đây chính là trường hợp mà `masked_softmax` xóa về số không.

<!--en:8ad5fdf3-->
Cùng đại số boolean đó xử lý được *các chuỗi đóng gói* (packed sequences), nơi nhiều văn bản ngắn được nối tiếp vào chung một hàng để tránh chi phí đệm dư thừa. Phép AND giữa chỉ báo cùng văn bản `doc[:, None] == doc[None, :]` và `causal_mask` tạo ra một mặt nạ nhân quả chéo theo khối:

<!--en:03ac08ca-->
## Chú ý cho một minibatch

<!--en:041d0186-->
Việc xếp chồng $n$ truy vấn thành $\mathbf{Q} \in \mathbb{R}^{n \times d}$, $m$ khóa thành $\mathbf{K} \in \mathbb{R}^{m \times d}$ và $m$ giá trị thành $\mathbf{V} \in \mathbb{R}^{m \times d_v}$ giúp biểu diễn chú ý tích vô hướng có chuẩn hóa tỷ lệ dưới dạng hai phép nhân ma trận và một phép softmax theo từng hàng (:numref:`fig_attention-shapes`):

<!--en:6e5479e4-->
![Kích thước tensor trong chú ý tích vô hướng có chuẩn hóa tỷ lệ. $\mathbf{Q}\mathbf{K}^\top/\sqrt{d}$ lưu điểm số của toàn bộ $n \times m$ cặp truy vấn–khóa; bước che mặt nạ và softmax trên từng hàng biến chúng thành ma trận trọng số $\mathbf{A}$ (ở đây dùng mặt nạ nhân quả nên tam giác trên để trống); phép nhân với $\mathbf{V}$ cho ra một tổng giá trị có trọng số cho mỗi truy vấn.](../img/mdl-attention-shapes.svg)

<!--en:c9b7dd2c-->
Đối với đầu vào theo batch có các trục batch (và đầu chú ý) đứng trước, phép nhân ma trận theo batch `@` tác động lên hai chiều cuối cùng và tự động lan truyền qua các trục đứng trước. Với một đầu chú ý của mô hình GPT-2 small ($n = m = 1{,}024$, $d = d_v =
64$), ma trận điểm số chứa $1{,}048{,}576$ số thực dấu phẩy động (4 MiB ở định dạng fp32) và hai phép nhân ma trận tiêu tốn $4n^2 d \approx 0.27$ GFLOP, cả hai đều tăng bậc hai theo $n$.

<!--en:e41b5f81-->
### Lớp DotProductAttention

<!--en:639f1439-->
Lớp `DotProductAttention` lập trình :eqref:`eq_softmax_QK_V` kèm tùy chọn che mặt nạ và dropout trên trọng số chú ý (mặc định $0.0$), đồng thời lưu lại trọng số chú ý gần nhất trong thuộc tính `attention_weights` để kiểm tra.

<!--en:e3a903ad-->
Chạy `DotProductAttention` trên các vector từ :numref:`subsec_attention-worked-example` tái hiện chính xác kết quả tính tay của ta:

<!--en:375cc14a-->
### Đối sánh chữ cái của hai từ

<!--en:2cc0b42d-->
Để thấy phép đối sánh nội dung chưa qua phép chiếu có thể và không thể phân biệt điều gì, ta gán cho mỗi chữ cái phân biệt trong `"attention"` và `"translation"` một vector embedding chuẩn tắc ngẫu nhiên $\mathbf{e} \in \mathbb{R}^{32}$, rồi cho các chữ cái của `"attention"` truy vấn các chữ cái của `"translation"`. Các chữ cái giống hệt nhau có điểm số đã chuẩn hóa tỷ lệ kỳ vọng bằng $\mathbb{E}[\|\mathbf{e}\|^2]/\sqrt{32} = \sqrt{32}
\approx 5.7$, trong khi các chữ cái khác nhau có điểm số kỳ vọng bằng $0$ và phương sai đơn vị.

<!--en:a795a189-->
Ba hành vi nổi bật hiện rõ:

<!--en:01396aaa-->
1. Các cặp khớp duy nhất (`i`, `o`) tập trung gần như toàn bộ trọng số vào đúng chữ cái đối ứng của chúng.

<!--en:0eab7449-->
2. Các cặp khớp lặp lại (`a`, `t`, `n`) chia đều trọng số cho mọi lần xuất hiện của chữ cái đó trong `"translation"`, bởi vì các khóa chỉ chứa nội dung không mang thông tin định danh vị trí.

<!--en:4c759120-->
3. Truy vấn không có cặp khớp (`e`) trải khối lượng xác suất của nó ra khắp các khóa ngẫu nhiên, bởi tổng trọng số softmax buộc phải bằng một ngay cả khi không tồn tại khóa liên quan nào – trong các mô hình ngôn ngữ đã huấn luyện, token đầu tiên thường hấp thụ phần khối lượng dư thừa này trong vai trò một *điểm hút chú ý* (attention sink) :cite:`Xiao.Tian.Chen.ea.2024`.

<!--en:63642c6b-->
## Chú ý như phép căn chỉnh học được

<!--en:c9e9ee37-->
Cơ chế chú ý học được khởi nguồn từ dịch máy nơ-ron :cite:`Bahdanau.Cho.Bengio.2014` nhằm giải tỏa nút thắt cổ chai vector kích thước cố định của các mạng RNN chuỗi sang chuỗi (:numref:`sec_seq2seq`). Tại mỗi bước giải mã, bộ giải mã truy vấn toàn bộ các trạng thái của bộ mã hóa, và các trọng số chú ý học được đã tự phát khôi phục sự căn chỉnh từ ngữ giữa ngôn ngữ nguồn và ngôn ngữ đích: một đường chéo đơn điệu kèm các điểm giao cắt lệch đường chéo tại những nơi trật tự từ khác nhau (ví dụ: cụm tiếng Anh *"black cat"* so với tiếng Pháp *"chat noir"*).

<!--en:3c0d6ec8-->
Ta có thể quan sát sự hình thành căn chỉnh trong một mô hình tối giản `ToyAligner`. Các chuỗi nguồn gồm $8$ token được lấy từ từ vựng kích thước $16$, còn chuỗi đích áp dụng một phép hoán vị cố định $\pi$ hoán đổi hai vị trí $3$ và $4$. Mỗi vị trí đầu ra $j$ có một vector truy vấn học được; mỗi khóa nguồn là một phép chiếu tuyến tính của vector nối giữa one-hot token và one-hot vị trí nguồn; còn các giá trị chính là các vector one-hot của token nguồn.

<!--en:6c8b229e-->
Ta huấn luyện `ToyAligner` bằng thuật toán Adam trong 100 bước thông qua việc cực tiểu hóa hàm hợp lý cực đại loga âm của các token đích đã hoán vị.

<!--en:16659da1-->
So sánh mô hình chưa huấn luyện với ba lần chạy huấn luyện độc lập trên $1{,}000$ chuỗi kiểm tra cho thấy phương pháp hạ gradient hội tụ ổn định tới độ chính xác $100\%$, đặt trung bình hơn $99\%$ trọng số vào đúng $\pi(j)$ trên các vị trí đầu ra:

<!--en:866a051d-->
Trực quan hóa ma trận trọng số chú ý trên chuỗi kiểm tra đầu tiên trước và sau khi huấn luyện xác nhận rằng `ToyAligner` đã biến phân phối ban đầu chưa có cấu trúc thành đúng ma trận hoán vị của $\pi$ (với cặp hoán đổi lệch đường chéo tại vị trí $3$ và $4$):

<!--en:4372bdd8-->
Bản đồ nhiệt chú ý sau huấn luyện khôi phục chính xác ma trận hoán vị của $\pi$ ngay cả khi các token lặp lại trong chuỗi nguồn, bởi các khóa đã mã hóa vị trí song hành cùng định danh token. Tuy nhiên, trong bài toán mô hình hóa chuỗi tổng quát, các truy vấn phải được suy ra từ chính chuỗi đó, một vị trí đơn lẻ có thể cần truy xuất đồng thời nhiều giá trị khác nhau (:numref:`sec_multihead-attention`), và các phép mã hóa vị trí phải khái quát hóa được qua nhiều độ dài chuỗi (:numref:`sec_positional-information`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:a38a4d0f-->
Phép chấm điểm tích vô hướng có chuẩn hóa tỷ lệ $a(\mathbf{q}, \mathbf{k}) = \mathbf{q}^\top \mathbf{k} / \sqrt{d}$ lược bỏ các hạng tử phạt chuẩn bậc hai của hạt nhân Gauss và tính toàn bộ điểm số theo cặp chỉ bằng một phép nhân ma trận $\mathbf{Q}\mathbf{K}^\top$. Phép chia cho $\sqrt{d}$ bảo toàn phương sai điểm số đơn vị khi đầu vào có phương sai đơn vị, ngăn chặn hiện tượng bão hòa softmax và triệt tiêu gradient điểm số khi bề rộng đầu chú ý $d$ tăng lên. Các ràng buộc cấu trúc như đệm chuỗi và giải mã nhân quả được áp đặt qua các mặt nạ boolean kết hợp bằng phép hội logic AND, sử dụng `finfo(dtype).min` kết hợp xóa tường minh các hàng rỗng về số không nhằm tránh tràn số ở `float16` và tránh lan truyền `NaN`. Cuối cùng, các khóa chỉ chứa nội dung sẽ chia đều sự chú ý cho các token trùng lặp, trong khi các khóa nhận biết vị trí cho phép học các phép căn chỉnh chuỗi theo kiểu đầu cuối.

<!--en:2294243a-->
## Bài tập

<!--en:e148c7aa-->
1. **Các tính bất biến của điểm số.** Điểm số Gauss :eqref:`eq_gaussian-expansion` và tích vô hướng có chuẩn hóa tỷ lệ :eqref:`eq_dot_product_attention` đều xác định trọng số chú ý thông qua hàm softmax :eqref:`eq_attn-scoring-alpha`.
    1. Với mỗi hàm chấm điểm trong hai hàm trên, hãy xác định phép biến đổi nào sau đây giữ nguyên các trọng số: cộng cùng một vector $\mathbf{c}$ vào mọi khóa; cộng $\mathbf{c}$ vào truy vấn và vào mọi khóa; nhân truy vấn và mọi khóa với cùng một ma trận trực giao.
    1. Các truy vấn và khóa thường được tính từ đầu vào bằng các ánh xạ affine $\mathbf{q} = \mathbf{W}_q \mathbf{x} + \mathbf{b}_q$ và $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$. Hãy khai triển $\mathbf{q}^\top \mathbf{k}_i$ thành bốn số hạng và chứng minh rằng các trọng số không phụ thuộc vào $\mathbf{b}_k$. Gradient của hàm mất mát theo $\mathbf{b}_k$ bằng bao nhiêu?
    1. Vector $\mathbf{b}_q$ tác động lên các trọng số thông qua những số hạng nào trong bốn số hạng đó, và nó có thể biểu đạt sự ưu tiên nào trên các khóa mà điểm số không có hệ số điều chỉnh không biểu đạt được?

<!--en:32df9b25-->
1. [code] **Ma trận Jacobi của softmax.** Hàm `jacobian_norm` đo chuẩn Frobenius của ma trận Jacobi :eqref:`eq_softmax-jacobian`.
    1. Hãy suy ra :eqref:`eq_softmax-jacobian` từ :eqref:`eq_attn-scoring-alpha`, chứng minh rằng với các điểm số hữu hạn thì không gian hạt nhân của nó được sinh bởi vector toàn số một, và kiểm tra công thức này so với vi phân tự động trên một vector điểm số ngẫu nhiên.
    1. Hãy tính chuẩn này khi trọng số phân bố đều trên $k$ khóa trong tổng số $m$ khóa, tìm giá trị $k$ làm cực đại hóa chuẩn đó, và xác nhận bằng cách lấy mẫu các vector trọng số ngẫu nhiên rằng không có vector nào vượt quá giá trị cực đại này. Hãy dùng kết quả thu được để giải thích vì sao chuẩn chưa chuẩn hóa tỷ lệ trong bảng lại tăng từ $d = 4$ lên $d = 16$ rồi mới giảm xuống.
   :exlabel:`ex_attention-scoring-softmax-jacobian`

<!--en:d9a976bb-->
1. **Các hàng bị che toàn bộ.** Hàm `masked_softmax` ghi đè các điểm số bị loại bằng giá trị hữu hạn âm nhất của kiểu dữ liệu rồi xóa về số không các hàng của những truy vấn không có khóa hợp lệ nào.
    1. Hãy tạo một hàng gồm bốn điểm số trong đó mọi khóa đều bị loại. Hãy điền hàng đó lần lượt bằng $-10^6$ ở định dạng float16, bằng $-\infty$ ở định dạng float32 và bằng `finfo(dtype).min` ở định dạng float32, sau đó áp dụng hàm softmax của framework cho từng trường hợp mà không thực hiện bước xóa về số không cuối cùng của `masked_softmax`. Hãy cho biết kết quả thu được và lần theo từng kết quả qua bước trừ giá trị lớn nhất của hàng.
    1. Trong một tầng tự chú ý mà truy vấn, khóa và giá trị đều xuất phát từ cùng một chuỗi, giả sử một truy vấn tại vị trí đệm không có khóa hợp lệ nào (như các mặt nạ tổ hợp ở :numref:`subsec_composing-masks` có thể tạo ra), và các điểm số bị loại được ghi đè bằng $-\infty$ khiến đầu ra tại vị trí đó là NaN. Đầu ra này bị bỏ qua, và ở tầng chú ý tiếp theo mọi truy vấn hợp lệ đều loại trừ vị trí đệm đó khỏi tập khóa. Hãy giải thích vì sao giá trị NaN ấy vẫn làm hỏng đầu ra của tất cả các vị trí hợp lệ của chuỗi trong tầng tiếp theo.

<!--en:f8004b14-->
1. **Mặt nạ tổ hợp.** :numref:`subsec_composing-masks` kết hợp các mặt nạ bằng phép hội logic AND và cảnh báo rằng các mặt nạ vô hại khi đứng riêng lẻ vẫn có thể khiến một truy vấn không còn khóa hợp lệ nào. Một cửa sổ trượt nhân quả có bề rộng $w$ cho phép truy vấn tại vị trí $t$ chú ý tới các khóa tại các vị trí $t - w + 1, \ldots,
   t$.
    1. Với một chuỗi có độ dài $6$ và độ dài hợp lệ bằng $3$, hãy viết mặt nạ đệm và mặt nạ cửa sổ trượt nhân quả bề rộng $2$ dưới dạng các ma trận boolean kích thước $6 \times 6$. Hãy kiểm tra rằng mỗi mặt nạ riêng lẻ đều để lại ít nhất một khóa cho mọi truy vấn, và tìm các truy vấn có hàng kết quả sau phép AND bị rỗng.
    1. Hãy chứng minh rằng phép AND của các mặt nạ không có hàng rỗng nào nếu mọi mặt nạ đều cho phép mỗi truy vấn chú ý tới chính vị trí của nó. Những mặt nạ nào trong số mặt nạ đệm, mặt nạ nhân quả, mặt nạ cửa sổ trượt và mặt nạ chuỗi đóng gói thỏa mãn điều kiện này, và câu trả lời đó cho biết điều gì về các hàng rỗng mà bạn tìm được?
    1. Một số cách lập trình cộng thêm một ma trận độ lệch có phần tử bằng $0$ cho các cặp được phép và bằng $c < 0$ cho các cặp bị loại, rồi kết hợp các mặt nạ bằng cách cộng các ma trận độ lệch của chúng. Hãy lấy $c$ là giá trị hữu hạn âm nhất ở độ chính xác đơn, xấp xỉ $-3.4 \times 10^{38}$. Hãy tính tổng của hai độ lệch như vậy ở độ chính xác đơn, và xác định kết quả mà hàm softmax trả về đối với một hàng có mọi khóa đều bị cả hai mặt nạ loại bỏ và đối với một hàng có mọi khóa đều bị loại bỏ nhưng một số khóa chỉ bị loại bởi một mặt nạ.
   :exlabel:`ex_attention-scoring-composite-masks`

<!--en:ef81a0c6-->
1. **Entropy của các điểm số ngẫu nhiên.** ● Đường cong entropy đã chuẩn hóa tỷ lệ ở trên duy trì gần mức $3.7$ nat, thấp hơn giá trị phân phối đều $\log 64 \approx 4.16$. Hãy cố định một truy vấn $\mathbf{q} \in \mathbb{R}^d$ và rút ngẫu nhiên $m$ khóa có các tọa độ chuẩn tắc độc lập giống như hàm `softmax_weights` thực hiện.
    1. Hãy chứng minh rằng các điểm số đã chuẩn hóa tỷ lệ $a_i = \mathbf{q}^\top \mathbf{k}_i /
       \sqrt{d}$ là các biến chuẩn độc lập có kỳ vọng bằng $0$ và phương sai $s^2 = \|\mathbf{q}\|^2 / d$, đồng thời tính giá trị kỳ vọng của $s^2$ khi $\mathbf{q}$ được lấy mẫu như trong `softmax_weights`.
    1. Entropy của các trọng số là $H = \log Z - \sum_i \alpha_i a_i$ với $Z = \sum_j \exp(a_j)$. Khi $m$ lớn, hãy thay $Z/m$ và $\sum_i \exp(a_i)\, a_i / m$ bằng giá trị kỳ vọng của chúng và suy ra
       $$H \approx \log m - \frac{s^2}{2}.$$
       Hãy tính giá trị xấp xỉ này tại $m = 64$ và $s = 1$.
    1. Phép xấp xỉ trên cần $Z$ tập trung quanh kỳ vọng của nó. Hãy tính độ lệch chuẩn tương đối của $Z$ như một hàm theo $s$ và $m$, từ đó suy ra điều kiện đối với $s^2$ để phép xấp xỉ còn hiệu lực. Các điểm số chưa chuẩn hóa tỷ lệ có $s^2 = \|\mathbf{q}\|^2$ với giá trị kỳ vọng bằng $d$. Hãy tính độ lệch chuẩn tương đối cho $m = 64$ tại $s^2 = 4$ và $s^2 = 8$, rồi so sánh giá trị xấp xỉ với các mức entropy chưa chuẩn hóa tỷ lệ đã vẽ ở trên tại $d = 4$ và $d = 8$.
   :exlabel:`ex_attention-scoring-entropy-of-random-scores`

<!--en:3b849c69-->
1. [code] **Điểm số cộng tính ở lân cận điểm không.** ● Điểm số cộng tính :eqref:`eq_additive-attn` cộng truy vấn đã chiếu với khóa đã chiếu bên trong hàm $\tanh$.
    1. Hãy thay hàm $\tanh$ bằng ánh xạ đồng nhất và chứng minh rằng khi đó các trọng số chú ý không phụ thuộc vào truy vấn.
    1. Hãy khai triển hàm $\tanh$ đến bậc ba quanh điểm không, xác định các số hạng bậc thấp nhất mà qua đó trọng số phụ thuộc vào truy vấn, và nêu quy luật co giãn của sự phụ thuộc này khi cả $\mathbf{W}_q$ lẫn $\mathbf{W}_k$ đều được nhân với một hệ số nhỏ $\epsilon$.
    1. Hãy lập trình hàm chấm điểm cộng tính cho $3$ truy vấn và $6$ khóa trong $\mathbb{R}^8$ có các phần tử chuẩn tắc với bề rộng tầng ẩn $r = 16$, khởi tạo $\mathbf{W}_q$, $\mathbf{W}_k$ và $\mathbf{w}_v$ bằng các phần tử chuẩn tắc chia cho căn bậc hai bề rộng đầu vào của chúng. Hãy nhân $\mathbf{W}_q$ và $\mathbf{W}_k$ với $\epsilon \in \{1, 0.3, 0.1, 0.03\}$, đo độ chênh lệch lớn nhất giữa các hàng trọng số của ba truy vấn lấy trung bình qua nhiều lần rút mẫu, rồi kiểm tra quy luật co giãn mà bạn đã suy ra. Ở những thang độ lớn nào trong số trên thì các trọng số phụ thuộc đáng kể vào truy vấn?
   :exlabel:`ex_attention-scoring-additive-near-zero`

<!--en:c83eee72-->
1. [code] **Các biến thể căn chỉnh.** ● Mô hình `ToyAligner` trong :numref:`subsec_learned-alignment` học phép hoán vị $\pi$ từ một truy vấn học được cho mỗi vị trí đầu ra cùng các khóa mang thông tin token và vị trí.
    1. Hãy loại bỏ vector one-hot vị trí khỏi các khóa để chúng chỉ còn phụ thuộc vào token. Trước khi huấn luyện, hãy dự đoán xem liệu vị trí đầu ra $j$ có còn đặt trọng số vào đúng $\pi(j)$ được hay không và mô hình có thể đạt độ chính xác khoảng bao nhiêu; sau đó hãy huấn luyện mô hình và so sánh. Hãy liên hệ kết quả này với thí nghiệm đối sánh chữ cái ở :numref:`subsec_cross-attention-alignment`.
    1. Hãy thay hàm chấm điểm bằng quy tắc cộng tính :eqref:`eq_additive-attn` và so sánh số bước cập nhật mà mỗi mô hình cần để đạt độ chính xác $99\%$. Trước khi huấn luyện, hãy dùng Bài tập :exref:`ex_attention-scoring-additive-near-zero` để dự đoán hành vi khởi đầu của mô hình cộng tính khi các ma trận chiếu của nó được khởi tạo nhỏ, rồi kiểm nghiệm dự đoán đó.
    1. Hãy đặt bề rộng của truy vấn và khóa là $d \in \{16, 256, 1024\}$ với khởi tạo chuẩn tắc, rồi huấn luyện trong hai trường hợp có và không có hệ số $1/\sqrt{d}$. Hãy liên hệ các đường cong huấn luyện với entropy của các trọng số tại thời điểm khởi tạo.
    1. Hãy chứng minh rằng `ToyAligner` không thể học một quy tắc sắp xếp lại phụ thuộc vào token, chẳng hạn như chỉ hoán đổi hai vị trí kề nhau khi token đứng trước thuộc về một tập con xác định của từ vựng. (Gợi ý: điểm số của mô hình này gồm một số hạng token dùng chung cho mọi vị trí cộng với một số hạng vị trí; hãy so sánh điểm số của hai vị trí kề nhau.) Hãy nêu rõ truy vấn hoặc các khóa sẽ phải phụ thuộc vào yếu tố nào để làm được điều đó.

<!--en:647c3ed8-->
[Thảo luận](https://d2l.discourse.group/t/36769)

<!--en:6eabebea-->
Các hàm chấm điểm chú ý, tích vô hướng có chuẩn hóa tỷ lệ và che mặt nạ<br>**chấm điểm tích vô hướng so với cộng tính · chuẩn hóa phương sai 1/√d · ma trận Jacobi của softmax · đại số mặt nạ boolean · căn chỉnh học được**

<!--en:12f3d0f5-->
::: {.slide title="Hai yêu cầu đối với tầng chú ý khả huấn"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:823659a1-->
- **1. Chấm điểm nhanh và học được ($n^2$ cặp):** Một đầu chú ý đơn lẻ đọc $n = 1{,}024$ token phải tính $1{,}024^2 = 1{,}048{,}576$ cặp truy vấn–khóa ở mỗi tầng; quy tắc chấm điểm $a(\mathbf{q}, \mathbf{k})$ phải ánh xạ trực tiếp lên phần cứng nhân ma trận dày trên GPU.

<!--en:466d31de-->
- **2. Loại bỏ các cặp không hợp lệ (che mặt nạ):** Các minibatch có đệm chứa các token `<blank>`, và các mô hình ngôn ngữ nhân quả phải chặn $n(n-1)/2 = 523{,}776$ cặp tương lai để vị trí $t$ không thể nhìn trộm các token ở vị trí $> t$.

<!--en:3bb14460-->
::: {.slide title="Từ khoảng cách Gauss đến điểm số tích vô hướng"}

<!--en:74227c94-->
[Xây dựng hàm chấm điểm]{.kicker}

<!--en:a63b8a29-->
- **Khai triển khoảng cách Gauss:**
  $$-\frac{1}{2}\|\mathbf{q} - \mathbf{k}_i\|^2 = \mathbf{q}^\top \mathbf{k}_i - \frac{1}{2}\|\mathbf{k}_i\|^2 - \frac{1}{2}\|\mathbf{q}\|^2$$

<!--en:19f1b5e3-->
- **Triệt tiêu chuẩn truy vấn:** Vì $-\frac{1}{2}\|\mathbf{q}\|^2$ là hằng số trên mọi khóa $i$, tính bất biến tịnh tiến của softmax sẽ triệt tiêu nó.

<!--en:6c88bd63-->
- **Độ dài khóa làm tiên nghiệm:** Lược bỏ $-\frac{1}{2}\|\mathbf{k}_i\|^2$ cho ta $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$, cho phép $\|\mathbf{k}_i\|$ đóng vai trò tiên nghiệm nhân tính về mức độ nổi bật.

<!--en:920268df-->
::: {.slide title="Chấm điểm cộng tính (MLP) so với tích vô hướng"}

<!--en:5c3066c9-->
[Hiệu quả phần cứng]{.kicker}

<!--en:aed405b2-->
- **Chú ý cộng tính (Bahdanau và cộng sự, 2014):** $a_{\textrm{add}}(\mathbf{q}, \mathbf{k}) = \mathbf{w}_v^\top \tanh(\mathbf{W}_q \mathbf{q} + \mathbf{W}_k \mathbf{k})$ phải cấp phát một tensor kích hoạt trung gian 3D kích thước $(n, m, r)$.

<!--en:21b28dfd-->
- **Rủi ro khi trọng số nhỏ:** Ở gần $0$, $\tanh(u) \approx u$ xấp xỉ tuyến tính, nên số hạng truy vấn $\mathbf{W}_q\mathbf{q}$ bị triệt tiêu qua các khóa trong hàm softmax.

<!--en:1284c47d-->
- **Tích vô hướng có chuẩn hóa tỷ lệ ($\mathbf{Q}\mathbf{K}^\top / \sqrt{d}$):** Tính toàn bộ $n \times m$ điểm số bằng một phép nhân GEMM duy nhất trên Tensor Core và ghép cặp song tuyến tính $\mathbf{q}$ với $\mathbf{k}$ ở mọi thang độ lớn.

<!--en:be5ae169-->
::: {.slide title="Vì sao tích vô hướng chưa chuẩn hóa tỷ lệ tăng theo √d"}

<!--en:5b01b6a8-->
[Hiệu chỉnh phương sai]{.kicker}

<!--en:8cae2414-->
- **Phương sai tăng tuyến tính:** Với các tọa độ độc lập có phương sai đơn vị $q_j, k_j$:
  $$\mathbb{E}[\mathbf{q}^\top \mathbf{k}] = 0, \qquad \textrm{Var}(\mathbf{q}^\top \mathbf{k}) = d$$

<!--en:744c09b4-->
- **Độ phân tán ngày càng rộng:** Tích vô hướng chưa chuẩn hóa tỷ lệ có độ lệch chuẩn bằng $\sqrt{d}$ ($8$ tại $d = 64$; $22.6$ tại $d = 512$), đẩy hàm softmax vào vùng bão hòa.

<!--en:665ea0f3-->
- **Nhiệt độ tự động ($1/\sqrt{d}$):** Phép chia cho $\sqrt{d}$ khôi phục phương sai đơn vị của điểm số trên mọi bề rộng đầu chú ý $d$.

<!--en:a8c64602-->
::: {.slide title="Ví dụ minh họa: tính tay tích vô hướng có chuẩn hóa tỷ lệ"}

<!--en:525a8730-->
[Theo dõi từng bước]{.kicker}

<!--en:219d3499-->
- **Thiết lập ($d = 4$, hệ số tỷ lệ $1/\sqrt{4} = 1/2$):** Các truy vấn $\mathbf{q}_1 = (2,2,0,0)$, $\mathbf{q}_2 = (0,0,2,0)$ chú ý lên các khóa $\mathbf{k}_1 = (1,1,0,0)$, $\mathbf{k}_2 = (0,0,1,1)$, $\mathbf{k}_3 = (0,0,1,-1)$.

<!--en:085448f3-->
- **Khóa trực giao vẫn nhận trọng số:** Hai khóa $\mathbf{k}_2, \mathbf{k}_3$ có tích vô hướng bằng $0$ với $\mathbf{q}_1$, nhưng $e^0 = 1$ vẫn cấp cho mỗi khóa $10.7\%$ trọng số.

<!--en:d7a137ef-->
- **Tác động của chuẩn hóa tỷ lệ:** Bỏ qua hệ số tỷ lệ $1/2$ làm trọng số của $\mathbf{q}_1$ đặt lên $\mathbf{k}_1$ tăng vọt từ $0.787$ lên $0.965$.

<!--en:20344e8d-->
::: {.slide title="Hiện tượng bão hòa softmax và ma trận Jacobi của softmax"}

<!--en:1edfba85-->
[Động lực học gradient]{.kicker}

<!--en:8dd8a272-->
- **Ma trận Jacobi đối xứng của softmax:**
  $$\frac{\partial \boldsymbol{\alpha}}{\partial \mathbf{a}} = \mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$$

<!--en:2ec8c15e-->
- **Triệt tiêu tại các góc one-hot:** Khi $\boldsymbol{\alpha} \to \mathbf{e}_{i^*}$, mọi phần tử trên đường chéo $\alpha_i(1 - \alpha_i) \to 0$ và mọi phần tử ngoài đường chéo $-\alpha_i \alpha_j \to 0$.

<!--en:bd314f0b-->
- **Hệ quả huấn luyện:** Trong một hàng bị bão hòa, gradient điểm số lan truyền ngược $\partial \mathcal{L} / \partial \mathbf{a}$ bị triệt tiêu, làm đóng băng các khóa không được chọn.

<!--en:06d3586d-->
::: {.slide title="Đo hiện tượng sụp đổ entropy theo bề rộng đầu chú ý"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:06c69923-->
- **Thiết lập thí nghiệm:** $2{,}048$ truy vấn chuẩn tắc chú ý trên $m = 64$ khóa chuẩn tắc qua các bề rộng $d \in \{4, \ldots, 512\}$.

<!--en:0fcbacf4-->
- **Tính bất biến khi có chuẩn hóa tỷ lệ:** Với $1/\sqrt{d}$, entropy trọng số giữ phẳng gần mức $\log 64 - \frac{1}{2} \approx 3.66$ nat (tương đương tập hiệu dụng khoảng $\approx 39$ khóa) ở mọi bề rộng.

<!--en:fd6ad26a-->
- **Sụp đổ khi không chuẩn hóa tỷ lệ:** Không có $1/\sqrt{d}$, entropy lao dốc xuống $\approx 0.2$ nat tại $d = 512$, trở nên gần như one-hot trước cả khi có bất kỳ bước cập nhật gradient nào.

<!--en:5f2ccfe6-->
::: {.slide title="Trọng số lớn nhất và chuẩn ma trận Jacobi theo số chiều d"}

<!--en:2a7ab2ed-->
[Chẩn đoán định lượng]{.kicker}

<!--en:7e57ca84-->
So sánh trọng số cực đại trung bình $\max_i \alpha_i$ và chuẩn Frobenius trung bình $\|\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top\|_F$ xác nhận cách hệ số $1/\sqrt{d}$ ổn định hóa gradient:

<!--en:1a0f193b-->
Vì sao chuẩn ma trận Jacobi khi chưa chuẩn hóa tỷ lệ lại tăng từ $d = 4$ ($\approx 0.26$) lên $d = 16$ ($\approx 0.29$) trước khi giảm xuống? Đại lượng $\|\mathbf{J}\|_F$ đạt cực đại khi trọng số chia đều cho $k = 2$ khóa cạnh tranh nhau ($\|\mathbf{J}\|_F = 1/2$), trạng thái xuất hiện thoáng qua khi các trọng số chuyển tiếp từ phân phối đều ($m = 64$) sang one-hot ($k = 1$).

<!--en:393e1afa-->
::: {.slide title="Vì sao mô hình chuỗi cần mặt nạ chú ý boolean"}

<!--en:f9fefd89-->
[Che mặt nạ chú ý]{.kicker}

<!--en:1c74b1e4-->
Phép nhân ma trận dày trên GPU tính đồng thời toàn bộ $n \times m$ cặp truy vấn–khóa, nên các ràng buộc cấu trúc được áp đặt bằng cách che bỏ những cặp bị cấm trước bước chuẩn hóa softmax:

<!--en:fd603f17-->
- **1. Mặt nạ đệm (batch có độ dài thay đổi):** Khi các chuỗi có độ dài $2, 3, 4$ được đệm bằng token `<blank>` để dùng chung một tensor kích thước `(batch, 4)`, không một truy vấn nào được phép đọc khóa `<blank>`.

<!--en:cd085010-->
- Kích thước lan truyền `(batch, 1, keys)` áp dụng cùng một tiền tố khóa hợp lệ cho mọi truy vấn trong chuỗi.

<!--en:f26f02fa-->
- **2. Mặt nạ nhân quả (giải mã tự hồi quy):** Khi dự đoán token $t + 1$ từ các vị trí $\le t$, truy vấn $i$ chỉ được chú ý tới khóa $j$ nếu $j \le i$.

<!--en:1386f54c-->
- Một ma trận boolean tam giác dưới kích thước `(queries, keys)` loại bỏ toàn bộ $n(n-1)/2$ cặp tương lai ở tam giác trên.

<!--en:9d84bd89-->
::: {.slide title="Cạm bẫy: chọn giá trị điền cho softmax có che mặt nạ"}

<!--en:15f6abbb-->
[Rủi ro dấu phẩy động]{.kicker}

<!--en:8aa8c519-->
- **Gán cứng `-1e6`:** Gây tràn số ở định dạng `float16` (vốn có độ lớn hữu hạn tối đa là $65{,}504$).

<!--en:c273622f-->
- **Dùng trực tiếp `-inf`:** Trên bất kỳ hàng nào bị che toàn bộ (`all False`), giá trị lớn nhất của hàng là $-\infty$, nên phép trừ giá trị lớn nhất tính ra $-\infty - (-\infty) = \mathrm{NaN}$ và làm nhiễm bẩn mọi token trong phép GEMM của tầng kế tiếp.

<!--en:8cc88e4e-->
- **Kết hợp `finfo(dtype).min` và xóa về số không:** Đẩy các hàm mũ bị loại hụt số xuống dưới ngưỡng biểu diễn về `0.0` trong `float16`, `bfloat16` và `float32`, đồng thời `where(mask.any(-1))` đưa các hàng rỗng về số không một cách an toàn.

<!--en:62edf891-->
::: {.slide title="Lập trình softmax có che mặt nạ an toàn và mặt nạ đệm"}

<!--en:ce0f4436-->
[Lập trình]{.kicker}

<!--en:adab0fa1-->
Hàm `masked_softmax` điền `finfo(X.dtype).min` vào các phần tử bị loại và tường minh xóa về số không bất kỳ hàng truy vấn nào không có khóa hợp lệ:

<!--en:cb017247-->
::: {.slide title="Kết hợp mặt nạ bằng đại số boolean (phép hội logic AND)"}

<!--en:89b6052d-->
[Kết hợp mặt nạ]{.kicker}

<!--en:650106e1-->
- **Quy tắc hội:** Khi nhiều ràng buộc cùng áp dụng đồng thời, truy vấn $i$ được chú ý tới khóa $j$ khi và chỉ khi *mọi* ràng buộc đều cho phép cặp $(i, j)$:
  $$\texttt{mask} = \texttt{padding\_mask} \;\mathbin{\&}\; \texttt{causal\_mask}$$

<!--en:d060c208-->
- **Phép giao có lan truyền:** Mặt nạ đệm kích thước `(batch, 1, n)` và mặt nạ nhân quả kích thước `(n, n)` lan truyền gọn gàng dưới toán tử `&` thành kích thước `(batch, n, n)`.

<!--en:aebfc18b-->
![Mặt nạ đệm và mặt nạ nhân quả kết hợp với nhau qua phép hội logic AND dưới cơ chế lan truyền.](../img/mdl-attention-mask-algebra.svg){.nostretch width=100%}

<!--en:029f94bf-->
::: {.slide title="Trực quan hóa mặt nạ tổ hợp đệm và nhân quả"}

<!--en:3450d0fe-->
[Bản đồ nhiệt mặt nạ]{.kicker}

<!--en:c9078cc3-->
- **Đệm `&` nhân quả:** Trên các điểm số bằng không đồng nhất, hàng $i$ lấy trung bình trên $\min(i+1, \ell_{\textrm{valid}})$ khóa, cắt cụt chuỗi thứ hai tại khóa $3$.

<!--en:b8c656b8-->
::: {.slide title="Trực quan hóa mặt nạ văn bản đóng gói"}

<!--en:3450d0fe-2-->
[Bản đồ nhiệt mặt nạ]{.kicker}

<!--en:6c7e3f1b-->
- **Đóng gói văn bản:** Nối các văn bản ngắn `doc = [0,0,0, 1,1, 2]` vào chung một hàng rồi tính `(doc[:, None] == doc[None, :]) & causal_mask(6)` tạo ra mặt nạ nhân quả chéo theo khối mà không hề rò rỉ thông tin giữa các văn bản.

<!--en:a2a0418b-->
::: {.slide title="Chú ý theo batch dưới dạng hai phép nhân ma trận"}

<!--en:a276c29b-->
[Công thức ma trận]{.kicker}

<!--en:497641d8-->
- Xếp chồng $n$ truy vấn vào $\mathbf{Q} \in \mathbb{R}^{n \times d}$, $m$ khóa vào $\mathbf{K} \in \mathbb{R}^{m \times d}$ và $m$ giá trị vào $\mathbf{V} \in \mathbb{R}^{m \times d_v}$ giúp tính toàn bộ $n$ phép tra cứu chỉ trong hai phép nhân GEMM:
  $$\textrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V} \in \mathbb{R}^{n \times d_v}$$

<!--en:7cbf99a2-->
- **Đầu chú ý của GPT-2 small ($n=m=1{,}024, d=d_v=64$):** Ma trận điểm số lưu $1{,}024^2 = 1{,}048{,}576$ số thực dấu phẩy động ($4\text{ MiB}$ ở định dạng `float32`); hai phép nhân tiêu tốn $4n^2 d \approx 0.27\text{ GFLOPs}$.

<!--en:045d84f0-->
![Kích thước các tensor trong chú ý tích vô hướng có chuẩn hóa tỷ lệ theo batch.](../img/mdl-attention-shapes.svg){.nostretch width=100%}

<!--en:1b29bfcf-->
::: {.slide title="Mô-đun DotProductAttention"}

<!--en:f18ec381-->
[Lập trình mô-đun]{.kicker}

<!--en:b6700a0e-->
Hoạt động trên hai trục cuối cùng, `DotProductAttention` tự động mang theo mọi trục batch và trục đầu chú ý đứng trước:

<!--en:724d1b22-->
::: {.slide title="Kiểm chứng kết quả tính tay bằng mã lệnh"}

<!--en:a7f9a231-->
[Kiểm tra tính đúng đắn]{.kicker}

<!--en:9f5cbd64-->
Truyền hai truy vấn $4\text{D}$ và ba khóa $4\text{D}$ từ ví dụ minh họa vào `DotProductAttention` tái hiện chính xác các trọng số và đầu ra đã tính tay:

<!--en:0713de01-->
Luôn kiểm chứng các mô-đun chú ý và che mặt nạ tự viết trên các đầu vào nhỏ có nghiệm softmax dạng đóng đã biết trước khi huấn luyện ở quy mô lớn.

<!--en:f38af194-->
::: {.slide title="Đối sánh chỉ dựa trên nội dung làm được gì và không làm được gì"}

<!--en:3e2f79c9-->
[Tra cứu thuần nội dung]{.kicker}

<!--en:4ddfd593-->
- Gán cho mỗi chữ cái phân biệt trong `"attention"` và `"translation"` một vector embedding ngẫu nhiên $\mathbf{e} \in \mathbb{R}^{32}$ (các chữ cái giống nhau đạt điểm $\approx \sqrt{32} \approx 5.7$; các chữ cái khác nhau đạt điểm $\approx 0 \pm 1$):

<!--en:edecf18a-->
- **Cặp khớp duy nhất (`i`, `o`):** Tập trung gần như $100\%$ trọng số vào đúng chữ cái đối ứng.

<!--en:6ca907e1-->
- **Cặp khớp lặp lại (`a`, `t`, `n`):** Chia *đều* trọng số cho mọi bản sao vì riêng nội dung không thể phân biệt được các vị trí.

<!--en:21bc5566-->
- **Truy vấn không có cặp khớp (`e`):** Do tổng trọng số buộc phải bằng $1$, khối lượng xác suất bị dàn trải ra các khóa ngẫu nhiên (tạo động lực cho **điểm hút chú ý** trong các mô hình ngôn ngữ lớn).

<!--en:0c81e89e-->
::: {.slide title="Học phép căn chỉnh chuỗi đầu cuối"}

<!--en:70791179-->
[Căn chỉnh học được]{.kicker}

<!--en:830e82e7-->
Liệu phương pháp hạ gradient có thể khám phá quy tắc sắp xếp lại từ ngữ chỉ từ tín hiệu giám sát ở đầu ra? Trong `ToyAligner`, vị trí đầu ra $j$ phải sao chép token nguồn $\pi(j)$ với $\pi = (0, 1, 2, 4, 3, 5, 6, 7)$ hoán đổi hai vị trí $3$ và $4$:

<!--en:309f8fff-->
- **Kiến trúc mô hình:** Mỗi vị trí đầu ra $j$ nắm giữ một truy vấn khả huấn $\mathbf{q}_j \in \mathbb{R}^{16}$.

<!--en:4e94faa9-->
- **Khóa nhận biết vị trí:** Vị trí nguồn $i$ nối vector one-hot token ($16\text{D}$) với vector one-hot vị trí ($8\text{D}$) trước khi nhân với $\mathbf{W}_k \in \mathbb{R}^{24 \times 16}$.

<!--en:8d3af678-->
- **Giá trị:** Các vector one-hot của token nguồn, nhờ đó đầu ra chú ý trực tiếp cho phân phối dự đoán trên các token.

<!--en:4dc63da9-->
::: {.slide title="Học phép căn chỉnh chuỗi đầu cuối (tiếp theo)"}

<!--en:70791179-2-->
[Căn chỉnh học được]{.kicker}

<!--en:19c8173f-->
`ToyAligner` xây dựng các khóa nhận biết vị trí và để `DotProductAttention` đọc ra các giá trị one-hot:

<!--en:4c9df242-->
::: {.slide title="Sự xuất hiện của ma trận hoán vị trong ToyAligner"}

<!--en:cba18bb6-->
[Kết quả huấn luyện]{.kicker}

<!--en:4317ee1a-->
- Sau $100$ bước cập nhật Adam cực tiểu hóa hàm hợp lý cực đại loga âm trên các chuỗi ngẫu nhiên, cả ba lần chạy đều đạt độ chính xác kiểm tra $100\%$ và đặt trung bình hơn $99\%$ trọng số vào $\pi(j)$:

<!--en:7ed93b49-->
- Ngay cả khi các token nguồn lặp lại, phép chiếu khóa học được vẫn định tuyến rành mạch từng truy vấn tới $\pi(j)$, thể hiện rõ qua cặp hoán đổi lệch đường chéo tại hai vị trí $3$ và $4$ (đếm từ $0$).

<!--en:ee26445c-->
::: {.slide title="Kiểm tra khái niệm: chuẩn hóa tỷ lệ, che mặt nạ và tính bất biến"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:5cdb4b26-->
Kiểm tra mức độ hiểu của bạn về chấm điểm tích vô hướng có chuẩn hóa tỷ lệ và che mặt nạ boolean:

<!--en:8d24e785-->
1. **Tỷ số điểm khi không chuẩn hóa tỷ lệ:** Trong một đầu chú ý có bề rộng $d = 64$, hai khóa cách nhau một độ lệch chuẩn về điểm số tích vô hướng thô ($\Delta = \sqrt{64} = 8$). Tỷ số trọng số softmax của chúng khi không chia tỷ lệ $1/\sqrt{d}$ so với khi có $1/\sqrt{d}$ là bao nhiêu?

<!--en:fa4d3979-->
2. **Tính bất biến với hệ số điều chỉnh affine của khóa:** Giả sử các khóa được sinh ra bởi một tầng affine $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$. Vì sao vector hệ số điều chỉnh $\mathbf{b}_k$ có gradient bằng không ($\nabla_{\mathbf{b}_k} \mathcal{L} = \mathbf{0}$) trong chú ý tích vô hướng?

<!--en:d823655e-->
3. **Rủi ro tổ hợp cửa sổ trượt và mặt nạ đệm:** Giả sử chuỗi 2 có độ dài hợp lệ bằng $3$ trong một tensor được đệm tới độ dài $6$, và ta áp dụng `padding_mask & sliding_window(w=2)`. Điều gì xảy ra với hàng mặt nạ của vị trí truy vấn $i = 5$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:d8029ce2-->
1. **Không chuẩn hóa tỷ lệ:** $e^8 \approx 2{,}981 : 1$. **Chuẩn hóa tỷ lệ bằng $1/\sqrt{64} = 1/8$:** $\Delta' = 1$, cho tỷ số $e^1 \approx 2.72 : 1$.

<!--en:74402cec-->
2. Khai triển $\mathbf{q}^\top(\mathbf{W}_k\mathbf{y}_i + \mathbf{b}_k) = \mathbf{q}^\top\mathbf{W}_k\mathbf{y}_i + \mathbf{q}^\top\mathbf{b}_k$ cho thấy hạng tử $\mathbf{q}^\top\mathbf{b}_k$ không phụ thuộc vào chỉ số khóa $i$, nên tính bất biến tịnh tiến của softmax triệt tiêu hoàn toàn hạng tử này.

<!--en:2aa6f810-->
3. **Hàng $i = 5$ hoàn toàn trống rỗng (`all False`).** Cửa sổ trượt chỉ cho phép các khóa $\{4, 5\}$ trong khi mặt nạ đệm chỉ cho phép $\{0, 1, 2\}$, có giao bằng $\emptyset$; đó là lý do `masked_softmax` phải xóa các hàng rỗng về số không một cách an toàn.

<!--en:deddbddb-->
::: {.slide title="Tóm tắt: chấm điểm chú ý và che mặt nạ"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:0f5d90b3-->
- **Tích vô hướng có chuẩn hóa tỷ lệ ($\mathbf{q}^\top\mathbf{k} / \sqrt{d}$):** Tính toàn bộ $n \times m$ cặp trong một phép nhân GEMM duy nhất ($2nmd$ FLOP) đồng thời duy trì $\textrm{Var}(a) = 1$ để ma trận Jacobi của softmax $\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$ không bị triệt tiêu.

<!--en:a9850760-->
- **Chấm điểm cộng tính:** Xử lý trường hợp $d_q \neq d_k$ thông qua $\mathbf{w}_v^\top \tanh(\mathbf{W}_q\mathbf{q} + \mathbf{W}_k\mathbf{k})$ với chi phí bộ nhớ $O(nmr)$.

<!--en:e82be382-->
- **Đại số mặt nạ an toàn:** Kết hợp mặt nạ đệm và mặt nạ nhân quả bằng toán tử boolean `&`, rồi điền giá trị âm cho các điểm số bị cấm trước bước softmax.
