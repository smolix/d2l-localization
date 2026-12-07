<!--en:af0fe3df-->
# Truy vấn, khóa và giá trị

<!--en:c52a8f04-->
Mạng nơ-ron hồi tiếp (:numref:`sec_rnn`) nén mọi thông tin đã đọc vào một vector trạng thái có kích thước cố định trước cả khi biết những chi tiết nào sẽ cần đến cho dự đoán về sau. Ví dụ, một mô hình hồi tiếp có số chiều ẩn 768 khi đọc 1024 token buộc phải tóm lược toàn bộ 1024 vị trí chỉ trong 768 con số.

<!--en:c1071ac6-->
Một cơ sở dữ liệu tránh việc nén quá sớm bằng cách lưu nguyên văn các bản ghi và chỉ quyết định truy xuất thông tin nào khi có một truy vấn gửi tới. Tuy nhiên, phép tra cứu cơ sở dữ liệu chính xác lại không liên tục: với tập cặp khóa–giá trị $\mathcal{D}=\{(2,10),(5,20)\}$, truy vấn khớp đúng $q=5$ trả về $20$, trong khi $q=4$ không khớp với khóa nào. Để huấn luyện được bằng hạ gradient, ta thay phép tra cứu cứng bằng phép tra cứu *mềm* chấm điểm mọi khóa (chẳng hạn bằng bình phương khoảng cách mang dấu âm $a(q,k)=-(q-k)^2$) rồi chuyển các điểm số thành trọng số lồi thông qua hàm softmax. Tại $q=4$, điểm số ứng với hai khóa $2$ và $5$ lần lượt là $-4$ và $-1$, cho trọng số $e^{-4}/(e^{-4}+e^{-1}) \approx 0.05$ và $0.95$, cùng giá trị có trọng số $0.05 \cdot 10 + 0.95 \cdot 20 \approx 19.5$. Đầu ra biến thiên trơn theo truy vấn, mở rộng được cho số lượng bản ghi lưu trữ tùy ý và không đòi hỏi nút thắt cổ chai kích thước cố định nào trước thời điểm truy vấn.

<!--en:00de58de-->
Phép tra cứu khóa–giá trị khả vi này chính là *cơ chế chú ý* (attention mechanism) :cite:`Bahdanau.Cho.Bengio.2014`. Trước hết ta thiết lập công thức gộp chú ý cho các vector truy vấn, khóa và giá trị, sau đó khảo sát tiền thân phi tham số cổ điển của nó là hồi quy hạt nhân Nadaraya–Watson, nơi một tham số bề rộng băng thông duy nhất điều khiển độ sắc nhọn của phép tra cứu.

<!--en:347f47f9-->
## Chú ý như phép tra cứu khả vi

<!--en:1a70b45a-->
Gọi $\mathcal{D} \stackrel{\textrm{def}}{=} \{(\mathbf{k}_1, \mathbf{v}_1),
\ldots, (\mathbf{k}_m, \mathbf{v}_m)\}$ là một cơ sở dữ liệu gồm $m$ cặp khóa–giá trị với các khóa $\mathbf{k}_i \in \mathbb{R}^{d}$ và các giá trị $\mathbf{v}_i \in
\mathbb{R}^{d_v}$. Cho một truy vấn $\mathbf{q} \in \mathbb{R}^{d}$, phép *gộp chú ý* (attention pooling) trả về một tổng có trọng số của các giá trị:

<!--en:7cf1aaaf-->
trong đó $\alpha(\mathbf{q},\mathbf{k}_i) \ge 0$ và $\sum_{i=1}^m
\alpha(\mathbf{q},\mathbf{k}_i) = 1$. Do đó, đầu ra là một tổ hợp lồi của các giá trị, nội suy giữa tra cứu chính xác (vector trọng số one-hot) và gộp trung bình (trọng số phân bố đều $1/m$).

<!--en:85f808ce-->
Để ánh xạ các điểm số tương thích mang giá trị thực tùy ý $a(\mathbf{q},
\mathbf{k}_i)$ sang các trọng số lồi, ta áp dụng hàm softmax (:numref:`sec_softmax`):

<!--en:28d893ff-->
Vì $\alpha_i = 1 / \big(1 + \sum_{j \neq i} e^{a_j - a_i}\big)$, các trọng số chỉ phụ thuộc vào hiệu điểm số $a_j - a_i$ và bất biến khi cộng thêm cùng một hằng số vào mọi khóa. Cả hàm softmax lẫn tổ hợp tuyến tính đều khả vi theo $\mathbf{q}$, $\mathbf{k}_i$ và $\mathbf{v}_i$.

<!--en:4ba4e9fd-->
Làm một ví dụ cụ thể với vector, ta lấy $a(\mathbf{q}, \mathbf{k}) = -\|\mathbf{q}

<!--en:884264f4-->
- \mathbf{k}\|^2$ với truy vấn $\mathbf{q} = (1, 1)$, các khóa $\mathbf{k}_1 = (1,
1)$, $\mathbf{k}_2 = (2, 1)$, $\mathbf{k}_3 = (0, 0)$ và các giá trị $\mathbf{v}_1 = (1, 3)$, $\mathbf{v}_2 = (0, 0)$, $\mathbf{v}_3 = (4, 1)$. Các điểm số lần lượt là $0$, $-1$ và $-2$, cho trọng số softmax $(1, e^{-1}, e^{-2}) / (1 + e^{-1} + e^{-2}) \approx (0.67, 0.24, 0.09)$ cùng đầu ra

<!--en:b5e43445-->
Lưu ý hai tính chất được minh họa trong :numref:`fig_qkv`. Thứ nhất, dù $\mathbf{k}_1$ khớp hoàn toàn với $\mathbf{q}$, nó chỉ nhận được khoảng hai phần ba tổng trọng số; nếu nhân các điểm số lên hệ số $10$ (thành $0, -10, -20$), tới $99.995\%$ trọng số sẽ tập trung vào $\mathbf{k}_1$. Như vậy, độ lớn của điểm số chi phối mức độ quyết đoán của hàm softmax. Thứ hai, mặc dù $\mathbf{v}_2 = (0, 0)$ cộng thêm số không vào tổng, trọng số $0.24$ của nó vẫn kéo đầu ra về phía gốc tọa độ thông qua việc làm pha loãng các giá trị còn lại.

<!--en:94d3274c-->
![Tra cứu mềm của truy vấn $\mathbf{q} = (1, 1)$ trên ba cặp khóa–giá trị có khóa $(1, 1)$, $(2, 1)$, $(0, 0)$ và giá trị $(1, 3)$, $(0, 0)$, $(4, 1)$. Các điểm số $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$ trở thành các trọng số softmax $\alpha_i$ có tổng bằng một (bên trái), còn đầu ra $\mathbf{o} \approx (1.0, 2.1)$ là tổng có trọng số của các giá trị, tức một điểm nằm bên trong tam giác có ba đỉnh là ba giá trị (bên phải).](../img/mdl-attention-soft-lookup.svg)

<!--en:34483fb8-->
Quy tắc chú ý trong :eqref:`eq_attention_pooling` áp dụng nguyên vẹn cho bất kỳ số lượng bản ghi $m$ nào, cho phép một tầng duy nhất xử lý các chuỗi có độ dài tùy ý mà không cần nén chúng vào một trạng thái kích thước cố định. Chi phí lúc này chuyển sang bộ nhớ: trong khi một tầng hồi tiếp bề rộng 768 chỉ lưu giữ 768 con số, một tầng chú ý 12 đầu của GPT-2 small ($d = 64$ mỗi đầu) trên 1024 token phải lưu $2 \times 1{,}024 \times 64 = 131{,}072$ phần tử khóa và giá trị cho mỗi đầu, hay xấp xỉ $1.6 \times 10^6$ con số tính gộp cả 12 đầu.

<!--en:f957e553-->
## Gộp chú ý với hạt nhân cố định

<!--en:265b8c11-->
Từ rất lâu trước học sâu, *hồi quy hạt nhân Nadaraya–Watson* (Nadaraya–Watson kernel regression) :cite:`Nadaraya.1964,Watson.1964` đã sử dụng :eqref:`eq_attention_pooling` cho bài toán hồi quy phi tham số, xem các đầu vào huấn luyện là khóa, các nhãn huấn luyện là giá trị và một hàm hạt nhân tương đồng cố định là quy tắc chấm điểm.

<!--en:d880db0d-->
### Hàm hạt nhân và ước lượng Nadaraya–Watson

<!--en:bf1acd80-->
Cho một hàm hạt nhân tương đồng không âm $K(\mathbf{q}, \mathbf{k})$, chẳng hạn như hạt nhân Gauss với *bề rộng băng thông* (bandwidth) $\sigma > 0$,

<!--en:1797c97f-->
bước chuẩn hóa trên tất cả các khóa cho ta *ước lượng Nadaraya–Watson*:

<!--en:515d2a21-->
Với mọi hàm hạt nhân dương thực sự, :eqref:`eq_nadaraya-watson` chính là chú ý softmax trong :eqref:`eq_softmax_attention` với điểm số $a(\mathbf{q}, \mathbf{k})
= \log K(\mathbf{q}, \mathbf{k})$. Đối với hạt nhân Gauss, $a(\mathbf{q},
\mathbf{k}) = -\|\mathbf{q} - \mathbf{k}\|^2 / (2\sigma^2)$, thu lại đúng ví dụ mở đầu của ta khi $2\sigma^2 = 1$. Dưới các điều kiện chính quy về mật độ và hàm mục tiêu, khi $m \to \infty$ và $\sigma \to 0$ với tốc độ phù hợp, $f(\mathbf{q})$ hội tụ về kỳ vọng có điều kiện $\mathbb{E}[y \mid \mathbf{q}]$ :cite:`mack1982weak`.

<!--en:85398a97-->
### Bề rộng băng thông

<!--en:db1f1f8b-->
Để quan sát cách bề rộng băng thông $\sigma$ điều khiển ước lượng, ta lấy mẫu $n = 40$ quan sát huấn luyện có nhiễu từ hàm $y = 2\sin(x) + x + \epsilon$ với $\epsilon
\sim \mathcal{N}(0, 1)$ trên đoạn $[0, 5)$ rồi tính dự đoán trên một lưới dày.

<!--en:e296f2df-->
Đoạn mã lập trình tính toàn bộ khoảng cách theo từng cặp truy vấn–khóa, tính giá trị hạt nhân Gauss, chuẩn hóa từng hàng truy vấn rồi nhân với `y_train`.

<!--en:a5e6c63a-->
Khi $\sigma \to 0$, toàn bộ trọng số tập trung vào điểm huấn luyện gần nhất (nội suy 1 láng giềng gần nhất); khi $\sigma \to \infty$, mọi trọng số tiến dần về $1/n$ (trung bình mẫu toàn cục). Ta vẽ đồ thị cho $\sigma \in \{0.1, 0.5,
2.0\}$ ở hình dưới.

<!--en:7b82baf1-->
Bề rộng băng thông hẹp ($\sigma = 0.1$) bị quá khớp theo từng nhãn nhiễu riêng lẻ, trong khi bề rộng băng thông lớn ($\sigma = 2.0$) làm trơn quá mức thành một đường gần như nằm ngang. Giá trị trung gian $\sigma = 0.5$ bám sát đường cong thực ngoại trừ vùng gần hai biên, nơi toàn bộ các điểm lân cận đều nằm dồn về một phía. Trong thực tế, có thể chọn $\sigma$ bằng kiểm định chéo bỏ một phần tử (leave-one-out), vốn chỉ cần xóa đường chéo của ma trận trọng số về số không rồi chuẩn hóa lại các hàng của nó (Bài tập :exref:`ex_queries-keys-values-learned-metric`).

<!--en:14809aef-->
Nhìn rộng hơn, $1/\sigma^2$ đóng vai trò một nhiệt độ nghịch đảo nhân với các điểm số thô $-\tfrac{1}{2}(q - k)^2$ trước bước softmax. Việc phóng đại điểm số làm giãn khoảng cách giữa các cặp và đẩy softmax tiến về phép tra cứu one-hot; việc thu nhỏ điểm số làm nén các khoảng cách và kéo softmax về phép lấy trung bình đều. Ta sẽ gặp lại chính cơ chế co giãn nhiệt độ này trong chú ý tích vô hướng (:numref:`sec_attention-scoring-functions`).

<!--en:45db0849-->
## Trọng số chú ý như một công cụ chẩn đoán

<!--en:3e3b98d5-->
Vì mỗi hàng của ma trận chú ý $\mathbf{A}$ là một phân phối xác suất trên các khóa, việc vẽ $\mathbf{A}$ dưới dạng bản đồ nhiệt cho thấy mỗi truy vấn tham khảo những khóa nào.

<!--en:d3a79b80-->
Tại $\sigma = 0.1$, trọng số tập trung thành một dải chéo hẹp quanh các đầu vào huấn luyện gần nhất; tại $\sigma = 2.0$, trọng số trải rộng trên toàn bộ tập dữ liệu: không có trọng số nào vượt quá khoảng hai lần mức phân phối đều $1/40 = 0.025$; các giá trị lớn nhất (khoảng $0.05$) thuộc về những truy vấn ở hai biên, nơi các khóa ở đầu xa vẫn nhận khoảng $0.002$.

<!--en:48cfc3c4-->
Cần lưu ý hai điểm hạn chế khi quan sát bản đồ nhiệt chú ý trong các mạng sâu:

<!--en:12500eef-->
1. **Trọng số cho biết tầng nhìn vào đâu, chứ không phải tầng truyền đi thông tin gì:** Một khóa có thể nhận trọng số chú ý rất lớn ngay cả khi vector giá trị của nó bằng không (như $\mathbf{v}_2 = (0, 0)$ trong ví dụ vector của ta) hoặc nằm trong không gian hạt nhân của các phép chiếu phía sau. Để xác minh vai trò nhân quả của một đầu chú ý, ta cần các thí nghiệm can thiệp (:numref:`sec_what-attention-computes`).

<!--en:b73e3f57-->
2. **Hạt nhân cố định áp đặt một độ đo tương đồng tĩnh:** Trong :eqref:`eq_nadaraya-watson`, mọi truy vấn đều sử dụng cùng khoảng cách Euclid trong không gian đầu vào. Tuy nhiên, trong mô hình hóa chuỗi, mức độ liên quan phụ thuộc vào ngữ cảnh và tác vụ: một động từ có thể cần chủ ngữ cú pháp nằm cách nó vài token. Vì vậy, các tầng chú ý học được chiếu đầu vào sang các không gian truy vấn, khóa và giá trị khả huấn trước khi chấm điểm.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:940d33e8-->
Phép gộp chú ý tính một tổ hợp lồi của các vector giá trị $\sum_i \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$, trong đó các trọng số softmax $\alpha(\mathbf{q}, \mathbf{k}_i)$ nội suy trơn giữa tra cứu từ điển chính xác và gộp trung bình đều. Khác với trạng thái hồi tiếp có kích thước cố định, cơ chế chú ý truy cập trực tiếp toàn bộ các cặp khóa–giá trị được lưu trữ bằng một quy tắc không phụ thuộc vào số lượng cặp $m$, trong khi bộ nhớ làm việc tăng tuyến tính theo $m$. Hồi quy hạt nhân Nadaraya–Watson tương ứng với phép gộp chú ý dùng hạt nhân tương đồng Euclid cố định có bề rộng băng thông $\sigma$ đóng vai trò nhiệt độ softmax chi phối sự đánh đổi độ chệch–phương sai. Mặc dù bản đồ nhiệt chú ý giúp trực quan hóa sự căn chỉnh truy vấn–khóa, để vượt khỏi khoảng cách cố định trong không gian đầu vào ta cần các phép chiếu khả huấn cùng những hàm chấm điểm học được.

<!--en:2294243a-->
## Bài tập

<!--en:269b9cdf-->
1. **Trung bình cộng của hai giá trị.** Giả sử các khóa $\mathbf{k}_1, \ldots,
   \mathbf{k}_m$ trực chuẩn và hàm chấm điểm là $a(\mathbf{q},
   \mathbf{k}) = \mathbf{q}^\top \mathbf{k}$ với các trọng số theo :eqref:`eq_softmax_attention`.
    1. Với truy vấn $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ trong đó $c > 0$, hãy tính toàn bộ $m$ trọng số và chứng minh rằng đầu ra tiến về $\tfrac{1}{2}(\mathbf{v}_a + \mathbf{v}_b)$ khi $c \to \infty$.
    1. Giá trị $c$ phải lớn bao nhiêu để hai khóa được chọn nhận ít nhất 99% tổng trọng số khi $m = 10$?
    1. Bây giờ giả sử các khóa trực giao nhưng thỏa mãn $\|\mathbf{k}_b\| =
       2\,\|\mathbf{k}_a\|$. Hãy tìm một truy vấn tiếp tục lấy trung bình cộng của $\mathbf{v}_a$ và $\mathbf{v}_b$, đồng thời cho biết truy vấn $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ sẽ trả về kết quả gì khi $c \to \infty$.

    *Phỏng theo khóa học Stanford CS224N, [Assignment 4](https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf), Bài 1(b) và 1(c).*
   :exlabel:`ex_queries-keys-values-average-two-values`

<!--en:60f4a429-->
1. [code] **Số lượng khóa hiệu dụng.** Với các trọng số $\alpha_i(q)$ của một truy vấn, ta định nghĩa số lượng khóa hiệu dụng là $n_{\textrm{eff}}(q) = 1 / \sum_i \alpha_i(q)^2$.
    1. Giả sử các giá trị có dạng $y_i = g(x_i) + \epsilon_i$ với nhiễu độc lập có phương sai $s^2$, và giữ cố định các khóa. Hãy chứng minh rằng phương sai của ước lượng ở :eqref:`eq_nadaraya-watson` tại $q$ bằng $s^2 / n_{\textrm{eff}}(q)$.
    1. Hãy tính $n_{\textrm{eff}}$ tại mọi truy vấn trong `x_val` từ các trọng số do `nadaraya_watson` trả về ứng với từng bề rộng băng thông trong `sigmas`, rồi vẽ ba đường cong tương ứng. Sau đó hãy lấy mẫu lại nhiễu trong `y_train` 200 lần với `x_train` giữ cố định, và so sánh độ lệch chuẩn của ước lượng tại mỗi truy vấn với $1 / \sqrt{n_{\textrm{eff}}(q)}$.

<!--en:1878df0a-->
1. [code] **Gradient của phép chú ý.** ● Giả sử $a(\mathbf{q},
   \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$ và $\mathbf{k}_i =
   \mathbf{v}_i$ với mọi $i = 1, \ldots, m$. Ký hiệu $p(\mathbf{k}_i;
   \mathbf{q})$ là phân phối trên các khóa được xác định bởi phép chuẩn hóa softmax trong :eqref:`eq_softmax_attention`.
    1. Hãy chứng minh rằng
       $$\nabla_{\mathbf{q}} \mathop{\textrm{Attention}}(\mathbf{q}, \mathcal{D}) = \textrm{Cov}_{p(\mathbf{k}_i; \mathbf{q})}[\mathbf{k}_i].$$
    1. Hãy kết luận rằng ma trận Jacobi này nửa xác định dương, và xác định xem với những cơ sở dữ liệu nào thì nó là ma trận không.
    1. Đặt $\mathbf{q} = c\,\mathbf{u}$ với một hướng cố định $\mathbf{u}$ mà tại đó có duy nhất một khóa đạt điểm số lớn nhất $\mathbf{u}^\top \mathbf{k}_i$. Hãy tìm giới hạn của ma trận Jacobi khi $c \to \infty$, và nêu ý nghĩa của kết quả đó đối với việc huấn luyện truy vấn bằng hạ gradient.
    1. Hãy kiểm chứng đẳng thức và giới hạn trên bằng vi phân tự động trên một cơ sở dữ liệu ngẫu nhiên với $m = 8$ và $d = 4$.

<!--en:c06772d1-->
1. [code] **Tra cứu mềm dưới góc độ truy xuất.** ● Hãy xây dựng một cơ sở dữ liệu gồm $m$ khóa được lấy mẫu đều trên mặt cầu đơn vị trong $\mathbb{R}^{16}$, với giá trị $\mathbf{v}_i$ là vector chỉ báo one-hot của chỉ số $i$, và gán trọng số cho chúng bằng hạt nhân Gauss có bề rộng băng thông $\sigma$ được chuẩn hóa như trong :eqref:`eq_nadaraya-watson` để đầu ra chính là vector trọng số. Hãy thực hiện truy vấn bằng một bản sao có nhiễu $\mathbf{q} = \mathbf{k}_i +
   \boldsymbol{\epsilon}$ của một khóa lưu trữ, với $\boldsymbol{\epsilon} \sim
   \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$.
    1. Hãy chứng minh rằng trọng số lớn nhất luôn thuộc về khóa nằm gần truy vấn nhất với mọi $\sigma > 0$, nghĩa là bề rộng băng thông không làm thay đổi chỉ số chiến thắng. Tuy nhiên, nó quyết định tỷ phần trọng số mà khóa chiến thắng nắm giữ.
    1. Khi không có nhiễu, trọng số đặt lên khóa đúng là
       $$\alpha_i = \frac{1}{1 + \sum_{j \neq i} \exp\big(-\|\mathbf{k}_i - \mathbf{k}_j\|^2 / 2\sigma^2\big)}.$$
       Hãy xấp xỉ $\mathbf{k}_i^\top \mathbf{k}_j \approx 0$ đối với các vector đơn vị ngẫu nhiên để có $\|\mathbf{k}_i - \mathbf{k}_j\|^2 \approx 2$, từ đó suy ra bề rộng băng thông mà tại đó $\alpha_i$ giảm xuống còn $0.9$ cho $m = 20$ và $m = 200$. Bề rộng băng thông $\sigma$ phải thu nhỏ như thế nào khi $m$ tăng?
    1. Một phép tra cứu có đầu ra hữu dụng cho tầng kế tiếp cần dồn phần lớn trọng số vào một khóa duy nhất, chứ không chỉ đơn thuần dẫn đầu về tỷ phần. Ta gọi truy vấn là được truy xuất thành công khi $\alpha_i \geq 0.5$. Hãy quét $\tau$ từ $0$ đến $1$ tại $m = 20$ và $m = 200$ với bề rộng băng thông tìm được ở câu (b) cho từng $m$, rồi vẽ đồ thị độ chính xác truy xuất theo $\tau$. Hãy tính các trọng số bằng hàm softmax ở :eqref:`eq_softmax_attention` trên các điểm số $-\|\mathbf{q} - \mathbf{k}_j\|^2 / 2\sigma^2$. Hãy giải thích vì sao khi giữ cố định $\tau$, giá trị $m$ lớn hơn lại làm giảm độ chính xác dù khoảng cách từ truy vấn tới khóa đúng không hề thay đổi.

<!--en:c68ac9ce-->
1. [extended] **Độ đo học được.** ● Hồi quy hạt nhân với khoảng cách học được :cite:`Weinberger.Tesauro.2007` thay độ đo tương đồng cố định trong :eqref:`eq_nadaraya-watson` bằng một độ đo học từ dữ liệu. Hãy rút mẫu đều $n = 200$ đầu vào $\mathbf{x}_i$ từ $[0, 5]^5$ và sinh nhãn $y_i =
   2\sin(x_{i1}) + x_{i1} + \epsilon_i$ với nhiễu Gauss chuẩn, sao cho chỉ có tọa độ đầu tiên thực sự quan trọng. Hãy chấm điểm truy vấn đối chiếu với khóa theo công thức
   $$a(\mathbf{q}, \mathbf{k}) = -\tfrac{1}{2} \|\mathbf{W}(\mathbf{q} - \mathbf{k})\|^2, \qquad \mathbf{W} = \textrm{diag}(w_1, \ldots, w_5),$$
   chuẩn hóa như trong :eqref:`eq_softmax_attention` và khớp $\mathbf{W}$ nhằm cực tiểu hóa sai số bỏ một phần tử (trong đó ước lượng tại $\mathbf{x}_i$ loại trừ cặp $(\mathbf{x}_i, y_i)$). Hãy đo sai số kiểm tra trên $1000$ đầu vào mới đối chiếu với hàm không nhiễu.
    1. Hãy khớp hạt nhân đẳng hướng $w_1 = \cdots = w_5 = 1/\sigma$ bằng tìm kiếm lưới trên $\sigma$.
    1. Xuất phát từ nghiệm đẳng hướng, hãy khớp năm hệ số co giãn bằng hạ gradient. Hãy so sánh các hệ số học được với mức độ liên quan của từng tọa độ, đồng thời so sánh sai số kiểm tra với hạt nhân đẳng hướng và với một mô hình tiên tri chỉ dùng tọa độ đầu tiên tại bề rộng băng thông tốt nhất của nó.
    1. Hãy so sánh sai số bỏ một phần tử của độ đo học được và độ đo tiên tri với sai số kiểm tra của chúng, rồi lặp lại phép so sánh tại $n = 1000$. Kết quả đó cho biết điều gì về việc học độ đo tương đồng từ một mẫu hữu hạn?
    1. Một ma trận đầy đủ $\mathbf{W} \in \mathbb{R}^{5 \times 5}$ ánh xạ truy vấn và khóa bằng cùng một ánh xạ tuyến tính, trong khi chú ý học được ánh xạ chúng bằng hai ma trận riêng biệt $\mathbf{W}_q$ và $\mathbf{W}_k$. Hãy nêu hai tính chất của điểm số $a$ được đảm bảo bởi ánh xạ dùng chung nhưng bị mất đi khi dùng hai ánh xạ riêng biệt.
   :exlabel:`ex_queries-keys-values-learned-metric`

<!--en:afed111e-->
[Thảo luận](https://d2l.discourse.group/t/36768)

<!--en:8f9a1575-->
Truy vấn, khóa và giá trị: từ làm trơn phi tham số đến cơ chế chú ý<br>**tra cứu khả vi · tổ hợp lồi · hồi quy hạt nhân Nadaraya–Watson · bề rộng băng thông như nhiệt độ**

<!--en:19722da5-->
::: {.slide title="Vì sao trạng thái hồi tiếp kích thước cố định đánh mất ngữ cảnh đầu chuỗi"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:ba2c0c99-->
- **Chênh lệch dung lượng cụ thể:** Trong một mô hình cỡ GPT-2 small ($d = 768$) đọc $n = 1{,}024$ token, các biểu diễn token nắm giữ $1{,}024 \times 768 = 786{,}432$ con số, trong khi trạng thái hồi tiếp chỉ giữ lại $768$ con số.

<!--en:e16a9f13-->
- **Tóm lược quá sớm:** Mạng RNN phải ghi $\mathbf{h}_t$ ngay tại bước $t$ mà chưa thể biết liệu token $t$ có cần dùng tới sau đó $900$ bước hay không.

<!--en:0c1cf627-->
- **Giải pháp kiểu cơ sở dữ liệu:** Lưu nguyên văn toàn bộ $m$ bản ghi trong bộ nhớ $O(md)$ và chỉ truy xuất các giá trị liên quan khi có một **truy vấn** gửi đến.

<!--en:3cf4ad1d-->
::: {.slide title="Vì sao không thể huấn luyện phép tra cứu cơ sở dữ liệu chính xác"}

<!--en:aaa3d47e-->
[Từ tra cứu cứng sang tra cứu mềm]{.kicker}

<!--en:71d62326-->
- **Tra cứu cứng gián đoạn:** Cho $\mathcal{D} = \{(2, 10), (5, 20)\}$, truy vấn chính xác $q = 5$ trả về $20$, trong khi $q = 4$ không tìm thấy kết quả khớp (hoặc nhảy bậc đột ngột tại trung điểm $q = 3.5$).

<!--en:f70c40a8-->
- **Gradient bằng không hầu khắp nơi:** Vì hàm bậc thang hằng từng khúc nằm ngang ở ngoài các điểm nhảy, đạo hàm của nó theo truy vấn và khóa bằng không hầu khắp nơi.

<!--en:6e412a61-->
- **Nới lỏng khả vi:** Chấm điểm *mọi* khóa đối chiếu với truy vấn và trả về trung bình trơn có trọng số softmax của tất cả các giá trị lưu trữ.

<!--en:2632b703-->
::: {.slide title="Ví dụ minh họa: tra cứu mềm trên hai bản ghi vô hướng"}

<!--en:a94b2d66-->
[Tra cứu mềm vô hướng]{.kicker}

<!--en:d404a4e6-->
- **Chấm điểm bằng bình phương khoảng cách âm:** Tại truy vấn $q = 4$, hai khóa $k_1 = 2$ và $k_2 = 5$ đạt điểm $a_1 = -(4-2)^2 = -4$ và $a_2 = -(4-5)^2 = -1$.

<!--en:18b31f9b-->
- **Chuẩn hóa qua softmax:** Lấy hàm mũ rồi chia cho $e^{-4} + e^{-1}$ cho ta các trọng số $\alpha_1 \approx 0.047$ và $\alpha_2 \approx 0.953$.

<!--en:bb71774c-->
- **Tổng lồi các giá trị:**
  $$\textrm{Attention}(q=4, \mathcal{D}) = 0.047(10) + 0.953(20) \approx 19.53$$

<!--en:76aca579-->
::: {.slide title="Hình thức hóa gộp chú ý trên các bản ghi vector"}

<!--en:6f14e397-->
[Thiết lập toán học]{.kicker}

<!--en:b478bf3a-->
- **Gộp chú ý:** Trên $m$ bản ghi $\mathcal{D} = \{(\mathbf{k}_i, \mathbf{v}_i)\}_{i=1}^m$ với $\mathbf{q}, \mathbf{k}_i \in \mathbb{R}^d$ và $\mathbf{v}_i \in \mathbb{R}^{d_v}$:
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) \stackrel{\textrm{def}}{=} \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i \in \mathbb{R}^{d_v}$$

<!--en:662164db-->
- **Ràng buộc đơn hình:** $\alpha(\mathbf{q}, \mathbf{k}_i) \ge 0$ và $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i) = 1$, giới hạn đầu ra nằm trong bao lồi của $\{\mathbf{v}_i\}$.

<!--en:cc17b57a-->
- **Phổ nội suy:** Trọng số one-hot $\mathbf{e}_{i^*}$ thu lại phép tra cứu chính xác; trọng số đều $1/m$ thu lại phép gộp trung bình.

<!--en:5f49820d-->
::: {.slide title="Từ điểm số tương thích đến trọng số softmax"}

<!--en:50e125bc-->
[Chuẩn hóa softmax]{.kicker}

<!--en:e5d08fee-->
- **Ánh xạ softmax:** Mọi điểm số tương thích thực $a(\mathbf{q}, \mathbf{k}_i) \in \mathbb{R}$ đều ánh xạ vào đơn hình xác suất thông qua:
  $$\alpha(\mathbf{q}, \mathbf{k}_i) = \frac{\exp(a(\mathbf{q}, \mathbf{k}_i))}{\sum_{j=1}^m \exp(a(\mathbf{q}, \mathbf{k}_j))}$$

<!--en:075e24ce-->
- **Tính bất biến tịnh tiến:** Cộng thêm hằng số bất kỳ không phụ thuộc khóa $c(\mathbf{q})$ vào mọi điểm số sẽ tự triệt tiêu, nên trọng số chỉ phụ thuộc vào hiệu $a_j - a_i$.

<!--en:1e29dadc-->
- **Tính ổn định số học:** Trừ đi $M = \max_j a_j$ chặn trên toàn bộ số mũ bởi $0$, ngăn ngừa tràn số hoặc hụt số dạng $0/0$.

<!--en:4c94dd5e-->
::: {.slide title="Ví dụ minh họa: tra cứu mềm vector trên mặt phẳng"}

<!--en:3a19eee9-->
[Tra cứu vector 2D]{.kicker}

<!--en:f017ce4e-->
- **Truy vấn $\mathbf{q} = (1, 1)$ trên 3 bản ghi:** Với $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$, các khóa $(1,1)$, $(2,1)$ và $(0,0)$ đạt điểm $0, -1, -2$ và nhận trọng số $(0.67, 0.24, 0.09)$.

<!--en:69cf01b8-->
- **Mức độ cam kết chưa tuyệt đối:** Ngay cả khóa khớp chính xác $\mathbf{k}_1 = \mathbf{q}$ cũng chỉ chiếm $67\%$ trọng số trừ phi điểm số được nhân phóng đại lên.

<!--en:7133a94c-->
- **Pha loãng bởi giá trị không:** Bản ghi 2 mang giá trị $\mathbf{v}_2 = (0, 0)$ cộng không vào tổng nhưng vẫn hấp thụ $24\%$ trọng số, kéo $\mathbf{o} \approx (1.03, 2.09)$ lệch về phía gốc tọa độ.

<!--en:f8207474-->
::: {.slide title="Góc nhìn hình học: bao lồi của các giá trị lưu trữ"}

<!--en:5931bd17-->
[Hình học của chú ý]{.kicker}

<!--en:df99adcc-->
- **Bất biến bao lồi:** Vì $\alpha_i \ge 0$ và $\sum_{i=1}^m \alpha_i = 1$, đầu ra $\mathbf{o}$ luôn bị giam chặt bên trong bao lồi của $\{\mathbf{v}_1, \ldots, \mathbf{v}_m\}$ (tam giác có các đỉnh $(1,3)$, $(0,0)$ và $(4,1)$).

<!--en:796dea6f-->
- **Nhân tỷ lệ điểm số làm sắc nhọn cam kết:** Nhân toàn bộ điểm số với $10$ (thành $0, -10, -20$) tập trung $99.995\%$ trọng số vào $\mathbf{k}_1$, kéo $\mathbf{o}$ sát về đỉnh $\mathbf{v}_1 = (1, 3)$.

<!--en:c6e49d00-->
- **Không thể ngoại suy:** Chú ý softmax chỉ nội suy giữa các giá trị lưu trữ; nó không bao giờ xuất ra được một điểm nằm ngoài bao lồi của chúng.

<!--en:17b93f41-->
![Phép tra cứu mềm ánh xạ các điểm số sang trọng số trên đơn hình và xuất ra một điểm nằm trong tam giác các giá trị.](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}

<!--en:06a0b949-->
::: {.slide title="Tính độc lập độ dài so với mức tăng bộ nhớ tuyến tính"}

<!--en:d94bd695-->
[Quy luật co giãn hệ thống]{.kicker}

<!--en:7bb3bd85-->
- **Quy tắc độc lập với độ dài:** Toán tử gộp chú ý $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$ không có tham số nào bị trói buộc vào độ dài ngữ cảnh $m$.

<!--en:eab48098-->
- **Bộ nhớ khóa–giá trị tuyến tính:** Tại $m = 1{,}024$ trong GPT-2 small ($d = 768, H = 12, d_h = 64$), một đầu chú ý lưu $2 \times 1{,}024 \times 64 = 131{,}072$ số thực ($1.57\text{M}$ số thực trên cả $12$ đầu, so với $768$ trong mạng RNN).

<!--en:37b42a74-->
- **Truy cập trực tiếp 1 bước:** Token thứ $m$ chấm điểm trực tiếp token thứ $1$ thông qua $\alpha(\mathbf{q}_m, \mathbf{k}_1)$ mà không qua nén hồi tiếp.

<!--en:c1dcc233-->
::: {.slide title="Tiền thân cổ điển: hồi quy Nadaraya–Watson"}

<!--en:1e32c07a-->
[Thống kê phi tham số (1964)]{.kicker}

<!--en:11a552e8-->
Từ rất lâu trước học sâu, Nadaraya (1964) và Watson (1964) đã thiết lập bài toán hồi quy phi tham số dưới dạng phép gộp chú ý trên tập dữ liệu huấn luyện $\{(x_i, y_i)\}_{i=1}^n$:

<!--en:9bcfebbb-->
- **Đồng nhất với cơ sở dữ liệu:** Các đầu vào huấn luyện $x_i$ đóng vai trò **khóa**, các nhãn huấn luyện $y_i$ đóng vai trò **giá trị**, còn điểm kiểm tra $q$ đóng vai trò **truy vấn**.

<!--en:6654a09a-->
- **Tương đương với chú ý softmax:** Với mọi hàm hạt nhân dương thực sự $K(q, k) > 0$, việc chuẩn hóa $K(q, x_i)$ qua các khóa tương đương hệt với chú ý softmax có điểm số $a(q, k) = \log K(q, k) = -\|q - k\|^2 / (2\sigma^2)$.

<!--en:74878e44-->
- **Tính vững thống kê:** Khi $n \to \infty$ và bề rộng băng thông $\sigma \to 0$ theo tốc độ phù hợp, $f(q)$ hội tụ về đúng kỳ vọng có điều kiện $\mathbb{E}[y \mid x = q]$.

<!--en:ea41f332-->
::: {.slide title="Bài kiểm chuẩn tổng hợp và lập trình vector hóa"}

<!--en:a4fbb6b9-->
[Lập trình mã lệnh]{.kicker}

<!--en:4a322a49-->
Rút mẫu $n = 40$ quan sát có nhiễu từ $y = 2\sin(x) + x + \epsilon$ với $\epsilon \sim \mathcal{N}(0, 1)$ trên $[0, 5)$ và tính toàn bộ khoảng cách truy vấn–khóa thông qua cơ chế lan truyền:

<!--en:5bdf5176-->
- **Ma trận khoảng cách lan truyền:** `x_val[:, None] - x_train[None, :]` lan truyền kích thước `(50, 1)` với `(1, 40)` để lập ma trận hiệu từng cặp $q - k_i$ kích thước `(50, 40)`.

<!--en:5af0a447-->
- **Chuẩn hóa theo từng hàng:** `k / k.sum(1, keepdims=True)` chuẩn hóa mỗi hàng truy vấn trên cả $40$ khóa, và `attention_w @ y_train` tính toàn bộ $50$ dự đoán chỉ trong một phép nhân ma trận–vector.

<!--en:eff5268f-->
::: {.slide title="Cách bề rộng băng thông điều khiển đánh đổi độ chệch–phương sai"}

<!--en:76c7c8c5-->
[Trực quan hóa ước lượng]{.kicker}

<!--en:9a99010a-->
- **Băng thông hẹp ($\sigma = 0.1$):** Độ chệch thấp, phương sai cao; trọng số tập trung vào điểm huấn luyện gần nhất ($\to$ nội suy 1-NN khi $\sigma \to 0$), chạy theo từng đỉnh nhiễu riêng lẻ.

<!--en:b23941eb-->
- **Trung gian ($\sigma = 0.5$):** Bám sát đường cong thực $2\sin(x) + x$ ở miền trong, chỉ trễ lại gần hai biên nơi mọi láng giềng đều nằm lệch về một phía.

<!--en:95e1c9f2-->
- **Băng thông rộng ($\sigma = 2.0$):** Độ chệch cao, phương sai thấp; các trọng số san phẳng về $1/n$, làm trơn quá mức về trung bình mẫu toàn cục $\bar{y}$.

<!--en:be3c1440-->
::: {.slide title="Bề rộng băng thông như nhiệt độ nghịch đảo của softmax"}

<!--en:7b16e109-->
[Núm chỉnh độ sắc nhọn]{.kicker}

<!--en:0de8192f-->
- **Nghịch đảo phương sai làm nhiệt độ ($\beta = 1/\sigma^2$):**
  $$\alpha_i(q) = \mathrm{softmax}_i\!\left(\frac{1}{\sigma^2} \cdot \left(-\frac{1}{2}\|q - k_i\|^2\right)\right)$$

<!--en:b5341294-->
- **Nhiệt độ thấp ($\sigma \to 0$, $1/\sigma^2$ lớn):** Kéo giãn khoảng cách điểm số từng cặp $\Delta a / \sigma^2 \to \infty$, đẩy softmax về phép tra cứu **one-hot argmax**.

<!--en:7f9e7b88-->
- **Nhiệt độ cao ($\sigma \to \infty$, $1/\sigma^2$ nhỏ):** Nén khoảng cách điểm số về số không, kéo trọng số về phép lấy trung bình **phân phối đều $1/n$** (giảm $\sigma: 2.0 \to 0.1$ nhân khoảng cách điểm số lên $400\times$).

<!--en:69afbca0-->
::: {.slide title="Số lượng khóa hiệu dụng và phương sai của ước lượng"}

<!--en:94526b3d-->
[Chẩn đoán thống kê]{.kicker}

<!--en:e66a440c-->
Có bao nhiêu khóa thực sự đóng góp vào dự đoán của một truy vấn? Nếu $y_i = g(x_i) + \epsilon_i$ với nhiễu quan sát độc lập $\textrm{Var}(\epsilon_i) = s^2$, phương sai có điều kiện của ước lượng chú ý là:

<!--en:2bcca72a-->
- **Cỡ mẫu hiệu dụng $n_{\textrm{eff}}(q) \in [1, n]$:** Đo số lượng giá trị huấn luyện thực sự được lấy trung bình tại truy vấn $q$.

<!--en:cb736376-->
- **Giới hạn one-hot ($\sigma \to 0$):** $\sum_i \alpha_i^2 = 1$ $\to$ $n_{\textrm{eff}}(q) = 1$, giữ nguyên toàn bộ phương sai nhiễu $s^2$ của một quan sát đơn lẻ.

<!--en:bc572e8a-->
- **Giới hạn phân phối đều ($\sigma \to \infty$):** $\alpha_i = 1/n$ $\to$ $\sum_i \alpha_i^2 = 1/n$ $\to$ $n_{\textrm{eff}}(q) = n$, giảm phương sai nhiễu xuống còn $s^2/n$.

<!--en:fec6abe7-->
::: {.slide title="Quan sát bản đồ nhiệt trọng số chú ý"}

<!--en:9b77dc58-->
[Chẩn đoán trực quan]{.kicker}

<!--en:7eb06795-->
- **Ma trận ngẫu nhiên theo hàng:** Mỗi hàng của $\mathbf{A} \in \mathbb{R}^{n_q \times n_k}$ là một phân phối xác suất trên các khóa ứng với một truy vấn.

<!--en:f2c95b23-->
- **Dải chéo hẹp tại $\sigma = 0.1$:** Khi sắp xếp truy vấn và khóa theo thứ tự, trọng số tạo thành một gờ chéo mảnh nơi mỗi truy vấn chỉ tham khảo $2$–$3$ khóa cục bộ.

<!--en:97515ffb-->
- **Mặt phẳng phân tán tại $\sigma = 2.0$:** Khối lượng xác suất trải rộng trên gần như toàn bộ $40$ khóa, cao nhất chỉ gấp khoảng hai lần mức nền đều $1/40 = 0.025$ (đạt đỉnh $\approx 0.05$ ở hai biên).

<!--en:7316f363-->
::: {.slide title="Cạm bẫy 1: truy vấn ngoài miền và hiện tượng hụt số"}

<!--en:48ee3cb6-->
[Cạm bẫy số học và thống kê]{.kicker}

<!--en:67310bb4-->
- **Bị kẹp bởi bao lồi:** Khi $q \to \infty$ vượt ra ngoài $[0, 5)$, khóa biên gần nhất $x_{\max}$ lấn át toàn bộ các khóa còn lại nên $f(q) \to y_{\max}$ (một đường tiệm cận ngang không thể bám theo xu hướng tuyến tính).

<!--en:703af4ae-->
- **Hụt số float32 sinh ra `NaN`:** Tại $q = 15, \sigma = 0.5$, số mũ $-(q - x_i)^2/(2\sigma^2) < -200$ bị hụt số trong `float32` khiến $\exp(-200) \to 0.0$, dẫn tới `k / k.sum()` tính ra `0.0 / 0.0 = NaN`.

<!--en:dc5c02ee-->
- **Cách khắc phục:** Truyền trực tiếp các điểm số loga $-(q - k_i)^2/(2\sigma^2)$ vào hàm `softmax` có trừ giá trị lớn nhất.

<!--en:04547451-->
::: {.slide title="Cạm bẫy 2: vì sao hạt nhân cố định và bản đồ nhiệt dễ gây hiểu nhầm"}

<!--en:b088e25c-->
[Giới hạn diễn giải và mô hình hóa]{.kicker}

<!--en:061bb831-->
Trước khi xây dựng các tầng chú ý sâu, cần ghi nhớ hai hạn chế nền tảng của phép gộp hạt nhân cố định:

<!--en:79b7426d-->
- **1. Trọng số chú ý chỉ ra tầng nhìn *ở đâu*, không phải *nội dung gì* được truyền đi:** Trong ví dụ vector 2D của ta, khóa $\mathbf{k}_2 = (2, 1)$ chiếm $24\%$ trọng số chú ý dù giá trị $\mathbf{v}_2 = (0, 0)$ của nó không truyền đi gì cả. Trong mạng sâu, một token được chú ý mạnh nhưng có giá trị nằm trong không gian hạt nhân của các phép chiếu phía sau sẽ không tạo ra tác động nhân quả nào.

<!--en:55652c32-->
- **2. Độ đo cố định trong không gian đầu vào không nắm bắt được sự liên quan cú pháp hay tác vụ:** Hồi quy Nadaraya–Watson đo khoảng cách Euclid $\|q - k\|^2$ trực tiếp trên tọa độ đầu vào thô với một bề rộng băng thông đẳng hướng $\sigma$ duy nhất.

<!--en:5734ac5e-->
- **Vì sao mạng sâu học các phép chiếu:** Trong ngôn ngữ hoặc thị giác, một động từ tìm chủ ngữ hay một đại từ tìm tiền ngữ đều cần **các phép chiếu truy vấn, khóa và giá trị học được** ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$) để chính tác vụ định nghĩa độ tương đồng.

<!--en:254c6e82-->
::: {.slide title="Kiểm tra khái niệm: tra cứu mềm, bề rộng băng thông và co giãn"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:793a3cfa-->
Giải ba câu hỏi sau từ các phương trình chú ý softmax:

<!--en:6c0b2326-->
1. **Giảm một nửa bề rộng băng thông:** Tại bề rộng băng thông $\sigma$, hai khóa nhận trọng số chú ý theo tỷ số $\alpha_1 / \alpha_2 = 2 : 1$. Nếu giảm bề rộng băng thông đi một nửa còn $\sigma / 2$, tỷ số trọng số mới $\alpha_1' / \alpha_2'$ bằng bao nhiêu?

<!--en:1047c934-->
2. **Lấy trung bình với khóa trực chuẩn:** Giả sử $\mathbf{k}_1, \ldots, \mathbf{k}_m$ trực chuẩn với điểm số tích vô hướng $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$. Điều gì xảy ra với đầu ra chú ý cho truy vấn $\mathbf{q} = c\,(\mathbf{k}_1 + \mathbf{k}_2)$ khi $c \to \infty$?

<!--en:9657b2e1-->
3. **Triệt tiêu gradient theo truy vấn:** Khi $c \to \infty$ và $\boldsymbol{\alpha}$ hội tụ về vector one-hot tại một khóa chiến thắng duy nhất, điều gì xảy ra với gradient $\nabla_{\mathbf{q}} \textrm{Attention}(\mathbf{q}, \mathcal{D})$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:70cf0cc0-->
1. **$16 : 1$.** Giảm một nửa $\sigma$ sẽ nhân $1/\sigma^2$ lên $4$ lần, nên hiệu điểm số $\Delta$ trở thành $4\Delta$ và $e^{4\Delta} = (e^\Delta)^4 = 2^4 = 16$.

<!--en:81265ac4-->
2. **Hội tụ về $\frac{1}{2}(\mathbf{v}_1 + \mathbf{v}_2)$.** Hai khóa $1$ và $2$ đồng hạng với điểm số $c$ trong khi mọi khóa khác có điểm bằng $0$, nên trọng số của mỗi khóa trong hai khóa đó tiến về $e^c / (2e^c + m - 2) \to 1/2$.

<!--en:6324fae3-->
3. **Gradient bị triệt tiêu ($\to \mathbf{0}$).** Một khi một khóa duy nhất nắm trọn trọng số bằng $1$, các nhiễu nhỏ trên $\mathbf{q}$ hầu như không làm thay đổi trọng số, khiến ma trận Jacobi của softmax bị bão hòa.

<!--en:7e5ca085-->
::: {.slide title="Tóm tắt: phép tra cứu khóa–giá trị khả vi"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:33942d70-->
- **Gộp lồi mềm:** $\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$ với $\boldsymbol{\alpha} \in \Delta^{m-1}$.

<!--en:3ab4e260-->
- **Nhiệt độ và số khóa hiệu dụng:** Bề rộng băng thông $\sigma$ nội suy từ láng giềng gần nhất ($\sigma \to 0, n_{\textrm{eff}} \to 1$) tới trung bình đều ($\sigma \to \infty, n_{\textrm{eff}} \to m$).

<!--en:646fd4d6-->
- **Ổn định bằng trừ giá trị cực đại:** Trừ đi $m(\mathbf{q}) = \max_j a(\mathbf{q}, \mathbf{k}_j)$ giúp ngăn chặn hiện tượng hụt số `0/0 = NaN`.
