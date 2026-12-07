<!--en:7fa7f22f-->
# Vision Transformer (ViT)

<!--en:c6fa6769-->
Mạng nơ-ron tích chập (:numref:`chap_cnn`, :numref:`chap_modern_cnn`) cài cứng hai tiên nghiệm hình học về ảnh trực tiếp vào kiến trúc của chúng: **tính cục bộ không gian** (một hạt nhân $k \times k$ chỉ liên kết các điểm ảnh lân cận) và **tính đẳng biến tịnh tiến** (cùng bộ trọng số hạt nhân trượt qua mọi vị trí $(r, c)$). Liệu một bộ mã hóa Transformer hai chiều tiêu chuẩn (:numref:`sec_transformer`) – vốn *không hề* có khái niệm sẵn có nào về lân cận lưới 2D hay tính đẳng biến dịch chuyển – có thể phân loại ảnh với hiệu năng cạnh tranh hay không?

<!--en:53060e18-->
Áp dụng tự chú ý trực tiếp lên từng điểm ảnh riêng lẻ có độ phức tạp bậc hai theo số điểm ảnh: ngay cả một bức ảnh $96 \times 96$ cũng có $9{,}216$ điểm ảnh ($9216^2 \approx 8.5 \times 10^7$ cặp chú ý trên mỗi đầu). :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` đã giới thiệu **Vision Transformer (ViT)** (:numref:`fig_vit`) bằng cách tách ảnh thành một lưới gồm các **mảnh** $p \times p$ không chồng lấp: một bức ảnh $96 \times 96$ với kích thước mảnh $p = 16$ trở thành một chuỗi ngắn gồm $m = (96 / 16)^2 = 36$ token mảnh. Mỗi mảnh được chiếu sang độ rộng $d$, một token khả học `<cls>` được ghép vào đầu, các embedding vị trí 1D học được được cộng vào, rồi cả 37 token đi qua $L$ khối Transformer chuẩn hóa trước hai chiều.

<!--en:87b0b119-->
## Biểu diễn mảnh ảnh dưới dạng token (`PatchEmbedding`)

<!--en:a07ebd71-->
Phân hoạch một tensor ảnh có kích thước $(B, C, H, W)$ thành các mảnh $p \times p$ không chồng lấp rồi áp dụng chung một phép chiếu tuyến tính $\mathbb{R}^{C p^2} \to \mathbb{R}^d$ lên từng mảnh hoàn toàn tương đương với một **phép tích chập 2D có kích thước hạt nhân $p \times p$, sải bước $p$ và $d$ kênh đầu ra**, tiếp nối bởi bước trải phẳng lưới không gian 2D có chiều cao $H/p$ và chiều rộng $W/p$ thành một chuỗi gồm $m = (H/p)(W/p)$ vector token:

<!--en:3ac60a92-->
Trên một minibatch gồm bốn ảnh đơn kênh cỡ $96 \times 96$ với kích thước mảnh $p = 16$, `PatchEmbedding` xuất ra $(96 / 16)^2 = 36$ token mảnh có độ rộng $d = 512$:

<!--en:14fec1c0-->
## Kiến trúc Vision Transformer

<!--en:4bc4497f-->
![Mô hình Vision Transformer trên ảnh $96 \times 96$. Một phép tích chập có sải bước biến lưới $6 \times 6$ gồm các mảnh $16 \times 16$ thành 36 token. Một token học được “&lt;cls&gt;” được ghép vào đầu và các embedding vị trí học được được cộng thêm; $L$ khối Transformer chuẩn hóa trước xử lý toàn bộ 37 token, rồi một đầu phân loại tuyến tính phân loại biểu diễn cuối cùng của token “&lt;cls&gt;”.](../img/mdl-transformers-vit.svg)

<!--en:c5faa4f9-->
### Khối bộ mã hóa (`ViTBlock`)

<!--en:a7eda102-->
Theo :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`, `ViTBlock` kế thừa từ lớp khả cấu hình `d2l.TransformerBlock` (:numref:`sec_transformer-block`) với `LayerNorm` chuẩn hóa trước và một MLP hai tầng dùng `GELU` có độ rộng ẩn tùy chỉnh `mlp_num_hiddens`. Mặc định các phép chiếu chú ý không mang hệ số điều chỉnh (`use_bias=False`), trong khi hai tầng tuyến tính của MLP và `LayerNorm` vẫn giữ hệ số điều chỉnh của chúng:

<!--en:147edaf3-->
### Token `<cls>`, embedding vị trí và `ViT`

<!--en:47ddf104-->
Để tổng hợp $m$ biểu diễn mảnh thành một vector mức toàn ảnh duy nhất mà không thiên vị bất kỳ vị trí không gian nào, `ViT` ghép thêm một vector tham số khả học `cls_token` có kích thước $(1, 1, d)$ vào chỉ số $0$, cộng bảng embedding vị trí khả học `pos_embedding` kích thước $(1, m + 1, d)$ trên toàn bộ $m + 1$ vị trí, chạy $L$ tầng `ViTBlock`, chuẩn hóa bằng `LayerNorm`, rồi đưa chỉ số $0$ (`X[:, 0]`) vào đầu phân loại tuyến tính:

<!--en:f22fafe5-->
## Huấn luyện trên Fashion-MNIST

<!--en:4f512446-->
### Lượt chạy đầu tiên

<!--en:ff8ef1e7-->
Chúng ta huấn luyện mô hình `ViT` 2 khối ($d = 512, d_{\textrm{mlp}} = 2048, H = 8, L = 2, p = 16$, $\approx 6.5\textrm{M}$ tham số) trên tập Fashion-MNIST cỡ $96 \times 96$ trong 10 epoch bằng AdamW ($\lambda = 0.05$) kèm khởi động tuyến tính và suy giảm tốc độ học theo hàm cosin:

<!--en:865738b7-->
Trước khi huấn luyện, ta khởi tạo `model = vit()` và lưu một bản sao của các embedding vị trí mảnh ngẫu nhiên ban đầu `pos_init` để về sau đo được quá trình huấn luyện bổ sung thêm bao nhiêu cấu trúc không gian so với lúc khởi tạo:

<!--en:c6cefe6e-->
Khớp `model` trong 10 epoch bằng `d2l.Trainer` đạt độ chính xác kiểm định xấp xỉ $89\%$ trên các ảnh Fashion-MNIST đã phóng lên kích thước $96 \times 96$:

<!--en:952c0308-->
### Vai trò của vị trí không gian và cấu trúc tô-pô lưới 2D học được

<!--en:6073c5ae-->
Nếu không có `pos_embedding`, `ViT` có tính **bất biến hoán vị** trên $m = 36$ mảnh: bất kỳ phép hoán vị nào trên 36 mảnh chỉ đơn thuần hoán vị các hàng $1 \dots 36$ của mọi ma trận chú ý và giữ nguyên hoàn toàn hàng $0$ (`<cls>`). Khi có `pos_embedding` học được, mảnh $k$ nhận vector vị trí $\mathbf{p}_k$ tương ứng với ô vị trí $k$ mà nó rơi vào. Ta có thể kiểm tra mức độ phụ thuộc của `ViT` đã huấn luyện vào bố cục không gian bằng cách hoán vị 36 mảnh của từng ảnh kiểm định qua 5 phép hoán vị ngẫu nhiên ở thời điểm kiểm tra (`shuffled_accuracy`):

<!--en:7f33e8c4-->
Đánh giá `shuffled_accuracy` qua năm phép hoán vị ngẫu nhiên cố định của $36$ mảnh giúp đo mức sụt giảm mạnh của độ chính xác khi bố cục không gian bị xáo trộn lúc kiểm tra:

<!--en:3d7fc488-->
Xáo trộn cách sắp xếp lưới mảnh $6 \times 6$ làm độ chính xác kiểm định tụt từ khoảng 0.89 xuống còn chừng 0.25–0.45 tùy theo phép xáo trộn, chứng tỏ mô hình `ViT` đã huấn luyện dựa rất nhiều vào vị trí đặt từng mảnh. Tuy vậy, kết quả này vẫn cao hơn xa mức đoán ngẫu nhiên 0.1, bởi kết cấu cục bộ trong từng mảnh $16 \times 16$ – chẳng hạn gót giày hay hình dáng cổ áo – đã đủ để nhận diện nhiều lớp trang phục thô theo kiểu "túi các mảnh".

<!--en:72056fdd-->
Liệu bảng vị trí 1D phi cấu trúc `pos_embedding` ($36 \times d$) có thực sự khám phá ra hình học 2D của lưới ảnh $6 \times 6$ hay không? Tính độ tương đồng cosin trung bình giữa các vector vị trí mảnh như một hàm của khoảng cách lưới 2D $\max(|r - r'|, |c - c'|)$ trên lưới $6 \times 6$ (`grid_similarity`) sẽ trả lời câu hỏi đó; để đối chiếu, ta tính cùng đường cong này cho mã dạng sin 2D (vốn mã hóa sẵn cấu trúc lưới ngay từ cách xây dựng) và cho các vector ngẫu nhiên (không mang cấu trúc lưới):

<!--en:bdde23ef-->
Sau mười epoch, câu trả lời là: hầu như chưa đáng kể. Các mảnh kề nhau (khoảng cách 1) và các mảnh nằm ở hai viền đối diện (khoảng cách 5) có độ tương đồng nhỉnh hơn đôi chút so với các vector ngẫu nhiên (khoảng $+0.05$ so với $-0.03$); ở các khoảng cách trung gian, đường cong học được nằm hơi thấp hơn số không, và phần mà quá trình huấn luyện cộng thêm vào nhiễu ban đầu lại lớn nhất ở khoảng cách 5. Ngược lại, mã dạng sin 2D giảm mạnh từ khoảng $0.75$ ở khoảng cách 1 xuống thấp hơn số không rất nhiều. Cấu trúc 2D rõ nét mà :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` tìm thấy trong các embedding vị trí của ViT chỉ xuất hiện khi huấn luyện lâu hơn nhiều trên các tập dữ liệu lớn hơn nhiều.

<!--en:03bd98aa-->
## So sánh với mạng tích chập có cùng số tham số

<!--en:ce0809f3-->
Mô hình `ViT` 6.5M tham số của chúng ta thể hiện ra sao trên tập dữ liệu 60 000 ảnh này khi đặt cạnh một mô hình tích chập cơ sở kiểu ResNet có cùng số tham số (`CompactResNet`, $\approx 6.5\textrm{M}$ tham số) được huấn luyện trong 10 epoch với cùng chính xác lịch trình AdamW cosin?

<!--en:dc9fe370-->
Ta tạo hàm khởi tạo `compact_cnn` và tạo thực thể `cnn` với tốc độ học đỉnh $10^{-3}$:

<!--en:5a68eccd-->
Huấn luyện `CompactResNet` trong 10 epoch (cộng thêm hạt giống thứ hai cho cả `CompactResNet` lẫn `ViT` để kiểm tra độ ổn định giữa các lần chạy) giúp so sánh hai kiến trúc ở cùng chính xác ngân sách $6.5\textrm{M}$ tham số:

<!--en:bbbe1ed4-->
Vẽ chồng quỹ đạo độ chính xác kiểm định qua 10 epoch của `ViT` và `CompactResNet` làm nổi bật khoảng cách về hiệu quả mẫu xuyên suốt toàn bộ quá trình chạy:

<!--en:72ac6143-->
Trên tập dữ liệu nhỏ gồm 60 000 ảnh không có tăng cường dữ liệu hay tiền huấn luyện quy mô lớn, `CompactResNet` hội tụ nhanh hơn và kết thúc cao hơn `ViT` khoảng 5 điểm phần trăm. Kết quả này minh họa sự đánh đổi cốt lõi được :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` chỉ ra: tính cục bộ 2D và tính đẳng biến tịnh tiến được cài cứng của CNN mang lại một **thiên kiến quy nạp** mạnh mẽ trong chế độ ít dữ liệu, trong khi Vision Transformer học các quan hệ không gian một cách linh hoạt từ dữ liệu – thua kém CNN trên các tập dữ liệu nhỏ không tăng cường, nhưng bắt kịp hoặc vượt qua chúng khi được tiền huấn luyện trên hàng chục triệu ảnh (hoặc khi huấn luyện kèm tăng cường dữ liệu mạnh, chưng cất tri thức :cite:`touvron2021training`, hay tái tạo mảnh bị che :cite:`he2022masked`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:a0fe5dc4-->
**Vision Transformer (ViT)** chuyển đổi một bức ảnh có kích thước $(C, H, W)$ thành chuỗi gồm $m = (H/p)(W/p)$ token thông qua một phép tích chập có sải bước $p$ (`PatchEmbedding`), ghép thêm token `<cls>` vào đầu, cộng các embedding vị trí 1D học được, rồi áp dụng bộ mã hóa Transformer chuẩn hóa trước hai chiều (:numref:`fig_vit`). Khi không có embedding vị trí, ViT bất biến nghiêm ngặt với mọi hoán vị của các mảnh; khi có embedding vị trí 1D học được, mô hình đã huấn luyện phụ thuộc mạnh vào bố cục mảnh, ngay cả khi mười epoch trên Fashion-MNIST mới chỉ in dấu mờ nhạt cấu trúc lưới 2D lên bảng vị trí của nó. Vì ViT thiếu tính cục bộ 2D và tính đẳng biến tịnh tiến tích hợp sẵn của phép tích chập, một mạng ResNet có cùng số tham số vượt trội hơn nó khi huấn luyện từ đầu trên các tập dữ liệu nhỏ không tăng cường, trong khi ViT vượt qua CNN ở quy mô tiền huấn luyện lớn và cung cấp giao diện token thống nhất cho các mô hình đa phương thức.

<!--en:2294243a-->
## Bài tập

<!--en:189817e5-->
1. **Kích thước mảnh $p$, số lượng tham số và số FLOP chú ý.** Trong mô hình `ViT` cỡ $96 \times 96$ của chúng ta, kích thước mảnh là $p = 16$ ($m = 36$ mảnh).
   1. Số tham số của `PatchEmbedding`, số tham số của `pos_embedding` và số tham số của $L$ tầng `ViTBlock` thay đổi như thế nào khi giảm một nửa kích thước mảnh xuống $p = 8$ ($m = 144$) hoặc giảm còn một phần tư xuống $p = 4$ ($m = 576$)?
   2. Kích thước ma trận điểm chú ý mỗi tầng $(m + 1)^2$ tăng lên bao nhiêu lần khi chuyển từ $p = 16$ sang $p = 8$ và $p = 4$? Hãy huấn luyện mô hình `ViT` có $p = 8$ trong 10 epoch rồi so sánh thời gian chạy thực tế cũng như độ chính xác kiểm định của nó với trường hợp $p = 16$.
   :exlabel:`ex_vision-transformer-parameters-compute`

<!--en:a373a571-->
2. **Đọc ra qua `<cls>` so với gộp trung bình toàn cục.** Hãy thay bước đọc ra token `<cls>` trong `ViT` bằng phép gộp trung bình toàn cục trên $m = 36$ token mảnh (`self.head(X[:, 1:].mean(1))`, hoặc bỏ hẳn `cls_token` và lấy trung bình toàn bộ 36 token). Hãy huấn luyện trong 10 epoch trên Fashion-MNIST và so sánh độ chính xác kiểm định với cách đọc ra qua `<cls>`.

<!--en:d14dd4ce-->
3. **Tính bất biến hoán vị chính xác khi không có embedding vị trí.** Hãy đặt toàn bộ `model.pos_embedding` bằng số không và chuyển `model` sang chế độ đánh giá (tắt dropout). Hãy chứng minh bằng đại số, đồng thời kiểm chứng bằng số trên một batch kiểm định trong sai số $10^{-6}$, rằng việc áp dụng `shuffle_patches(X, perm)` với bất kỳ hoán vị `perm` nào của $\{0, \dots, 35\}$ cũng giữ nguyên hoàn toàn các logit đầu ra `model(X)`.
   :exlabel:`ex_vision-transformer-position-information`

<!--en:dd9df7c7-->
4. **Kiểm định hoán vị thống kê cho việc khám phá lưới 2D.** Gọi $\Delta$ là hiệu của `grid_similarity` giữa các mảnh kề nhau (khoảng cách lưới bằng 1) và các mảnh có khoảng cách lưới $\ge 4$ đối với `model.pos_embedding` đã huấn luyện. Hãy tính phân phối giả thuyết không của $\Delta$ qua 1000 phép hoán vị ngẫu nhiên trên 36 hàng của `pos_embedding`, và báo cáo giá trị $p$ thực nghiệm. Liệu cấu trúc lưới mờ nhạt của các embedding vị trí học được có phân biệt được với ngẫu nhiên hay không?
   :exlabel:`ex_vision-transformer-grid-test`

<!--en:676e510d-->
5. **Độ nhạy tịnh tiến dưới mức mảnh so với nguyên mảnh.** Trong CNN, dịch ảnh đầu vào đi $s$ điểm ảnh sẽ làm dịch các bản đồ đặc trưng bên trong đi $s$ điểm ảnh (sai khác tối đa theo sải bước gộp). Trong `ViT` ($p = 16$), dịch ảnh đi $s = 16$ điểm ảnh (đúng bằng độ rộng một mảnh) chỉ đơn thuần đẩy mỗi mảnh sang ô mảnh kế bên, trong khi dịch đi $s = 8$ điểm ảnh (nửa mảnh) lại cắt ngang qua mọi ranh giới mảnh $16 \times 16$. Hãy đánh giá độ chính xác kiểm định của `ViT` và `CompactResNet` đã huấn luyện trên các ảnh kiểm định bị dịch sang phải $s \in \{0, 2, 4, 8, 12, 16\}$ điểm ảnh (đệm số không ở viền trái). Vì sao `ViT` lại xuất hiện điểm trũng không đơn điệu tại $s = 8$ so với $s = 16$?

<!--en:2f521364-->
6. **Khoảng cách chú ý trung bình theo chiều sâu.** :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` định nghĩa **khoảng cách chú ý trung bình** của một đầu là trung bình có trọng số chú ý của khoảng cách điểm ảnh Euclid 2D $\sum_{i,j=1}^{36} \alpha_{ij} \, d_{\textrm{pixel}}(i, j) / 36$ giữa mảnh truy vấn $i$ và mảnh khóa $j$. Hãy tính khoảng cách chú ý trung bình cho từng đầu trong 8 đầu ở khối 1 và khối 2 của mô hình `ViT` đã huấn luyện. Liệu các đầu ở tầng sớm có chú ý cục bộ hơn các đầu ở tầng sâu hơn, tương tự vùng tiếp nhận mở rộng dần của CNN hay không?

<!--en:28963ddf-->
[Thảo luận](https://d2l.discourse.group/t/36778)

<!--en:8981109a-->
Transformer cho thị giác (ViT)<br>**mảnh ảnh làm token · nhánh đầu vào tích chập có sải bước · `<cls>` và embedding vị trí · thăm dò lưới 2D · so sánh với CNN tương đương**

<!--en:108e2d3e-->
::: {.slide title="Vì sao tự chú ý ở mức điểm ảnh bùng nổ theo hàm bậc hai"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:e72d1820-->
- **Token điểm ảnh ($96 \times 96$):** $m = 9{,}216$ token $\to$ $m^2 = 84.9\text{M}$ cặp chú ý trên mỗi đầu và mỗi tầng ($2.52\text{B}$ cặp trên ImageNet $224 \times 224$).

<!--en:c5de31ae-->
- **Token mảnh $16 \times 16$ (`ViT`):** Phân hoạch ảnh thành các mảnh $p \times p$ không chồng lấp giúp giảm độ dài chuỗi đi $p^2$ lần ($256\times$) và giảm số điểm chú ý đi $p^4$ lần (**ít hơn $65{,}536\times$ số cặp**).

<!--en:89db0573-->
::: {.slide title="Thiên kiến quy nạp: tính cục bộ của CNN và trộn mảnh toàn cục"}

<!--en:2cd89814-->
[Đánh đổi kiến trúc]{.kicker}

<!--en:6441d104-->
- **Mạng tích chập (CNN):** Cài cứng tính cục bộ không gian 2D (bộ lọc trượt $k \times k$) và tính đẳng biến tịnh tiến; vùng tiếp nhận mở rộng dần theo chiều sâu.

<!--en:3bf3359f-->
- **Vision Transformer (ViT):** Vùng tiếp nhận toàn cục mọi cặp ngay từ tầng 1 (chú ý $m \times m$), nhưng không có bất kỳ tiên nghiệm lưới 2D sẵn có nào nếu thiếu embedding vị trí.

<!--en:5799703e-->
::: {.slide title="Giải phẫu kiến trúc Vision Transformer (ViT)"}

<!--en:c12b0ef7-->
[Tổng quan kiến trúc]{.kicker}

<!--en:6f578e53-->
- **1. Nhánh tách mảnh (`PatchEmbedding`):** Ánh xạ ảnh $96 \times 96$ với kích thước mảnh $p = 16$ thành lưới $6 \times 6$ gồm $m = 36$ vector mảnh trong $\mathbb{R}^d$.

<!--en:724be03b-->
- **2. Token `<cls>` và bảng vị trí:** Ghép vào đầu 1 vector khả học `<cls>` và cộng các embedding vị trí 1D học được trên toàn bộ $m + 1 = 37$ ô.

<!--en:eed762ac-->
- **3. Bộ mã hóa hai chiều + đầu phân loại:** Đưa 37 token qua $L$ tầng `ViTBlock` chuẩn hóa trước không che mặt nạ và phân loại vector `<cls>` cuối cùng `X[:, 0]`.

<!--en:36eb8456-->
::: {.slide title="Tách mảnh và chiếu trong một phép tích chập có sải bước"}

<!--en:621fc398-->
[Nhánh embedding mảnh]{.kicker}

<!--en:61dc082b-->
- Cắt một ảnh $(H, W, C)$ thành $m = (H/p)(W/p)$ mảnh $p \times p$ không chồng lấp rồi nhân từng mảnh với $\mathbf{W}_E \in \mathbb{R}^{C p^2 \times d}$ hoàn toàn tương đương với **phép tích chập 2D có `kernel_size=p, stride=p`**.

<!--en:fd210403-->
- Đổi kích thước đầu ra tích chập $(B, d, H/p, W/p)$ thành $(B, m, d)$ tạo ra chuỗi token chỉ trong một nhân GPU hợp nhất.

<!--en:d081e713-->
::: {.slide title="Lập trình và kiểm chứng PatchEmbedding"}

<!--en:65ee4e26-->
[Lập trình nhánh đầu vào]{.kicker}

<!--en:64cf8649-->
`PatchEmbedding` kiểm tra `96 % 16 == 0` và ánh xạ bốn ảnh $96 \times 96$ thành `(4, 36, 512)`:

<!--en:bee85e49-->
::: {.slide title="Kiểm chứng PatchEmbedding trên bốn ảnh"}

<!--en:65ee4e26-2-->
[Lập trình nhánh đầu vào]{.kicker}

<!--en:319f2d20-->
::: {.slide title="Khối bộ mã hóa ViT (ViTBlock)"}

<!--en:96ecf918-->
[Khối bộ mã hóa]{.kicker}

<!--en:afff07f5-->
Theo Dosovitskiy và cộng sự (2021), `ViTBlock` cấu hình `d2l.TransformerBlock` (§{sec_transformer-block}) với `LayerNorm` chuẩn hóa trước, tự chú ý đa đầu không che mặt nạ và mạng MLP hai tầng dùng `GELU` chính xác:

<!--en:0ca42c37-->
Vì sao ViT dùng `LayerNorm` và `GELU` thay vì `RMSNorm` và `SwiGLU`? Lý do chỉ là để giữ đúng nguyên bản bài báo ViT năm 2020 – các khung kiến trúc thị giác hiện đại đều áp dụng thành phần của LLM: AIMv2 dùng `RMSNorm` và `SwiGLU`, còn DINOv3 dùng `RoPE` 2D.

<!--en:a1032097-->
::: {.slide title="Token đọc ra `<cls>` và lượt truyền xuôi của ViT" only="pytorch"}

<!--en:90f2d159-->
[Đọc ra và truyền xuôi]{.kicker}

<!--en:f3140bb0-->
Để gộp $m = 36$ token mảnh thành một biểu diễn toàn ảnh duy nhất mà không thiên vị vị trí mảnh cụ thể nào, `ViT` ghép `self.cls_token` vào chỉ số $0$ và đọc `X[:, 0]` sau $L$ khối:

<!--en:49827e40-->
Gộp trung bình toàn cục trên $m$ đầu ra mảnh (`X[:, 1:].mean(dim=1)`) cho hiệu quả tương đương trong thực tế; `<cls>` là một quy ước gọn gàng kế thừa từ BERT.

<!--en:3c54726a-->
::: {.slide title="Token đọc ra `<cls>` và lượt truyền xuôi của ViT" only="jax"}

<!--en:90f2d159-2-->
[Đọc ra và truyền xuôi]{.kicker}

<!--en:f3140bb0-2-->
Để gộp $m = 36$ token mảnh thành một biểu diễn toàn ảnh duy nhất mà không thiên vị vị trí mảnh cụ thể nào, `ViT` ghép `self.cls_token` vào chỉ số $0$ và đọc `X[:, 0]` sau $L$ khối:

<!--en:29290362-->
Gộp trung bình toàn cục trên $m$ đầu ra mảnh (`X[:, 1:].mean(axis=1)`) cho hiệu quả tương đương trong thực tế; `<cls>` là một quy ước gọn gàng kế thừa từ BERT.

<!--en:c9a0f98c-->
::: {.slide title="Mã hóa vị trí không gian 2D trong một chuỗi 1D"}

<!--en:2f80ed13-->
[Mã hóa vị trí cho lưới]{.kicker}

<!--en:9df0869b-->
- **Bảng 1D học được (ViT gốc):** Vector tự do $\mathbf{p}_k \in \mathbb{R}^d$ cho từng chỉ số quét dòng $k \in \{0, \dots, m\}$; buộc phải tự khám phá tô-pô lưới 2D từ dữ liệu.

<!--en:d64d0b17-->
- **Mã dạng sin 2D:** Ghép nối mã hàng $\mathbf{s}_r$ cỡ $d/2$ chiều với mã cột $\mathbf{s}_c$ cỡ $d/2$ chiều.

<!--en:f5dedde4-->
- **RoPE dọc trục 2D:** Quay một nửa số kênh truy vấn/khóa theo hàng $r$ và một nửa theo cột $c$ (dùng trong DINOv3).

<!--en:b93b7db6-->
::: {.slide title="Độ nhạy với bộ tối ưu hóa: vì sao ViT đòi hỏi AdamW"}

<!--en:821003f6-->
[Công thức tối ưu hóa]{.kicker}

<!--en:8e1f839b-->
- Khác với ResNet (vốn huấn luyện ổn định bằng SGD + động lượng), ViT huấn luyện kém hơn rõ rệt dưới SGD vì các phép chiếu chú ý ($\mathbf{W}_q, \mathbf{W}_k$) và MLP có thang độ lớn gradient chênh lệch rất xa.

<!--en:c6a60229-->
- **Công thức huấn luyện ViT:** AdamW ($\eta_{\max} = 3 \times 10^{-4}$), suy giảm trọng số có chọn lọc ($\lambda = 0.05$ chỉ áp dụng trên trọng số 2D/4D), cùng khởi động tuyến tính 1 epoch + suy giảm cosin.

<!--en:7086b512-->
::: {.slide title="Huấn luyện mô hình ViT 6.5M tham số trên Fashion-MNIST"}

<!--en:14def771-->
[Lượt huấn luyện đầu tiên]{.kicker}

<!--en:1e6ec4fe-->
- **Cấu hình mô hình:** Ảnh $96 \times 96$, kích thước mảnh $p = 16$ ($m = 36$ mảnh), độ rộng $d = 512$, độ rộng MLP $d_{\text{mlp}} = 2{,}048$, $H = 8$ đầu, $L = 2$ khối ($\mathbf{6.46\text{M}}$ tham số).

<!--en:f90e7eca-->
- **Quỹ đạo 10 epoch:** Độ chính xác kiểm định tăng mượt lên **$\approx 89\%$** ($0.888\text{--}0.892$ qua các hạt giống) sau $10$ epoch với minibatch $128$ ảnh.

<!--en:d249e1a4-->
::: {.slide title="Mô hình ViT đã huấn luyện có dựa vào bố cục mảnh không?"}

<!--en:9ba06f49-->
[Thăm dò hoán vị không gian]{.kicker}

<!--en:45fd7828-->
Kiểm tra mức độ phụ thuộc của `ViT` đã huấn luyện vào bố cục không gian 2D bằng cách hoán vị $36$ mảnh của mọi ảnh kiểm định qua năm phép hoán vị ngẫu nhiên (`shuffle_patches`) ở thời điểm kiểm tra:

<!--en:dd06c2da-->
- **Phụ thuộc mạnh vào không gian ($89\% \to 25\%\text{--}45\%$):** Xáo trộn vị trí rơi của các mảnh làm giảm độ chính xác khoảng **45–65 điểm phần trăm**, chứng minh bộ phân loại dựa rất nhiều vào vị trí mảnh.

<!--en:af71198f-->
- **Ngưỡng sàn túi các mảnh ($\gg 10\%$ đoán ngẫu nhiên):** Ngay cả ảnh bị xáo trộn vẫn cao gấp $2.5\text{--}4.5\times$ mức sàn ngẫu nhiên $10\%$ nhờ các kết cấu cục bộ $16 \times 16$ (đế bốt, đường khoét cổ áo) nhận diện được một số lớp trang phục mà không cần hình học toàn cục.

<!--en:c112abed-->
::: {.slide title="Embedding vị trí học được có khám phá ra lưới 2D không?"}

<!--en:175f74a3-->
[Thăm dò hình học vị trí]{.kicker}

<!--en:8fe65723-->
- **Độ tương đồng cosin theo khoảng cách lưới Chebyshev $k = \max(|r - r'|, |c - c'|)$:** Đối chiếu bảng vị trí $36 \times 512$ đã huấn luyện với lưới dạng sin 2D cài cứng và các vector ngẫu nhiên.

<!--en:39b3df14-->
- **Cấu trúc cục bộ mờ nhạt sau 10 epoch:** Chỉ $k = 1$ và $k = 5$ (hai biên đối diện) cho độ tương đồng dôi dư dương ($\approx +0.05$ so với $-0.03$ của nhiễu ngẫu nhiên), trong khi mã dạng sin 2D giảm dốc từ $+0.76$ xuống $-0.46$.

<!--en:a39b3e9f-->
- **Vì sao?** Việc khám phá toàn bộ tô-pô lưới 2D từ các chỉ số quét dòng 1D đòi hỏi tập dữ liệu lớn và hàng trăm epoch (Dosovitskiy và cộng sự, 2021).

<!--en:1d907085-->
::: {.slide title="Độ tương đồng vị trí theo khoảng cách lưới"}

<!--en:175f74a3-2-->
[Thăm dò hình học vị trí]{.kicker}

<!--en:d367ee5d-->
::: {.slide title="So sánh có kiểm soát: ViT và ResNet tương đương"}

<!--en:0663da23-->
[Thiết kế thực nghiệm]{.kicker}

<!--en:b1718875-->
- Để tách riêng thiên kiến quy nạp tích chập một cách công bằng, `CompactResNet` (7 khối phần dư) khớp với `ViT` ($L = 2, d = 512, p = 16$) trên cả bốn trục thực nghiệm:

<!--en:0c453e25-->
- **Ngân sách giống hệt:** $6.46\text{M}$ so với $6.45\text{M}$ tham số, $0.48$ so với $0.55\text{ GFLOPs/image}$, 10 epoch trên Fashion-MNIST $96 \times 96$, cùng AdamW ($\lambda = 0.05$) kèm khởi động + suy giảm cosin.

<!--en:50877f48-->
::: {.slide title="Trong chế độ ít dữ liệu, CNN dẫn trước 5 điểm"}

<!--en:436d3895-->
[Kết quả ViT so với CNN]{.kicker}

<!--en:9111f2fe-->
- **Lợi thế 5 điểm nhất quán của CNN:** Qua hai lần chạy mỗi mô hình (chênh lệch giữa các hạt giống tối đa khoảng nửa điểm), `CompactResNet` đạt độ chính xác kiểm định **$\approx 94\%$** so với **$\approx 89\%$** của `ViT`.

<!--en:d180e70b-->
- **Hội tụ sớm nhanh hơn:** Tính cục bộ 2D và tính đẳng biến tịnh tiến tích hợp sẵn giúp CNN dẫn trước vài điểm ngay từ epoch 1 và duy trì khoảng cách đó tới hết epoch 10.

<!--en:cdbbe9b0-->
::: {.slide title="Khi nào ViT vượt qua CNN? Quy mô và tiền huấn luyện"}

<!--en:058a0b2b-->
[Quy luật mở rộng cho thị giác]{.kicker}

<!--en:7592c382-->
- **Điểm giao cắt theo quy mô tập dữ liệu (Dosovitskiy và cộng sự, 2021):** ResNet dẫn trước ở mức dưới $10\text{M}$ ảnh, nhưng ViT vượt qua ResNet ở quy mô $30\text{M}\text{--}300\text{M}$ ảnh nơi chú ý toàn cục vượt trội hơn các bộ lọc cục bộ cố định.

<!--en:2bc5aec2-->
- **Giao diện đa phương thức thống nhất:** Vì ViT biến ảnh thành các vector token tiêu chuẩn, việc đưa các mảnh thị giác vào LLM hay bộ lấy mẫu lại Perceiver **không đòi hỏi bất kỳ thay đổi kiến trúc nào**.

<!--en:be2dcdbe-->
::: {.slide title="Kiểm tra khái niệm: định cỡ mảnh, FLOP và tính bất biến"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:175ccaf7-->
Hãy giải ba câu hỏi định lượng sau:

<!--en:88c71ef3-->
1. **Giảm một nửa kích thước mảnh:** Trong mô hình `ViT` trên ảnh $96 \times 96$ ($d = 512, L = 2$), giả sử ta giảm một nửa kích thước mảnh từ $p = 16$ xuống $p = 8$. Điều gì xảy ra với (a) số lượng token mảnh $m$, (b) số tham số của $L$ tầng `ViTBlock`, và (c) số FLOP truyền xuôi trên mỗi ảnh?

<!--en:c5aee1f6-->
2. **Số lượng token trên ImageNet:** Một bức ảnh ImageNet $224 \times 224$ tạo ra bao nhiêu token mảnh $m$ và bao nhiêu điểm chú ý mỗi đầu $m^2$ tại $p = 16$ so với $p = 8$?

<!--en:c7c1d11e-->
3. **Đặt embedding vị trí bằng số không:** Nếu đặt `model.pos_embedding.zero_()` ở thời điểm kiểm tra và đánh giá `shuffled_accuracy(model, data, perm)` qua 5 phép hoán vị ngẫu nhiên khác nhau `perm`, 5 giá trị độ chính xác sẽ lệch nhau bao nhiêu?

<!--en:09b92175-->
::: {.slide title="Kiểm tra khái niệm: định cỡ mảnh, FLOP và tính bất biến (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:afeed5a0-->
1. (a) Số token mảnh tăng gấp bốn: **$m = 36 \to 144$** (lưới $12 \times 12$). (b) Số tham số của `ViTBlock` ($12 L d^2$) **hoàn toàn không đổi** (và tổng số tham số giảm $<1\%$ khi nhánh tích chập $16 \times 16$ thu nhỏ thành $8 \times 8$). (c) Số FLOP truyền xuôi **tăng gấp bốn** ($0.48 \to 1.92\text{ GFLOPs}$).

<!--en:135cbdc3-->
2. Tại $p = 16$: **$m = 14^2 = 196$ token** ($38{,}416$ điểm/đầu). Tại $p = 8$: **$m = 28^2 = 784$ token** ($614{,}656$ điểm/đầu, **nhiều hơn $16\times$ số điểm chú ý**).

<!--en:55a51afa-->
3. **Không chênh lệch (giống hệt nhau tới sai số làm tròn dấu phẩy động):** khi không có embedding vị trí, tự chú ý đẳng biến nghiêm ngặt với hoán vị và phép đọc ra `<cls>` bất biến nghiêm ngặt với hoán vị.

<!--en:55f782ca-->
::: {.slide title="Tóm tắt: mô hình Vision Transformer so với mạng tích chập"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:19eacaf6-->
- **Nhánh mảnh có sải bước $p$:** Ánh xạ $(C, H, W) \to m = HW / p^2$ token chỉ bằng một tầng tích chập trong khi giữ số tham số của các khối ($12 L d^2$) độc lập với $m$.

<!--en:dcd36d6f-->
- **Thiên kiến quy nạp không gian:** Nếu thiếu embedding vị trí, ViT bất biến hoán vị trên các mảnh; xáo trộn mảnh ở thời điểm kiểm tra làm độ chính xác tụt từ $89\%$ xuống $25\%\text{--}45\%$.

<!--en:04007229-->
- **Ít dữ liệu so với quy mô lớn:** ResNet tương đương dẫn trước $5\%$ khi huấn luyện từ đầu trên dữ liệu nhỏ, trong khi ViT tiền huấn luyện chiếm ưu thế ở quy mô mô hình nền tảng.
