<!--en:768360f4-->
# Phân loại tuyến tính

<!--en:0bb62bb9-->
Trong :numref:`chap_regression`, mục tiêu của chúng ta là dự đoán một đại lượng liên tục chẳng hạn như giá bán của một ngôi nhà. Tuy nhiên, nhiều bài toán lại yêu cầu dự đoán một hạng mục rời rạc: ảnh chụp trên danh mục mua sắm trực tuyến mô tả một chiếc áo sơ mi, áo khoác hoặc đôi xăng-đan, chứ không bao giờ là "5.5" của bất cứ thứ gì. Đánh số đơn thuần các hạng mục từ 1 đến 10 rồi chạy hồi quy tuyến tính sẽ thất bại nặng nề, bởi cách làm đó áp đặt một thứ tự tùy tiện cứ như thể áo len chui đầu nằm lưng chừng giữa quần dài và váy liền, đồng thời khiến mô hình không thể diễn đạt mức độ bất định đã hiệu chuẩn ("rất có thể là áo sơ mi, cũng có khả năng là áo len chui đầu").

<!--en:586df2de-->
May mắn thay, hầu như toàn bộ bộ máy huấn luyện hồi quy của chúng ta – bộ nạp dữ liệu minibatch, lượt truyền xuôi vector hóa, vi phân tự động và SGD theo minibatch – đều chuyển sang bài toán *phân loại* một cách nguyên vẹn. Chỉ có ba thành phần thay đổi: ta biểu diễn các hạng mục không thứ tự bằng *vector one-hot*, tính một điểm số tuyến tính (*logit*) cho từng hạng mục rồi chuẩn hóa chúng qua hàm *softmax* thành một phân phối xác suất, đồng thời thay sai số bình phương bằng *hàm mất mát entropy chéo* (được suy ra từ ước lượng hợp lý cực đại dưới mô hình nhãn phạm trù, hệt như sai số bình phương xuất phát từ nhiễu Gauss). Hầu hết mọi bộ phân loại nơ-ron trong cuốn sách này, cho tới tận các mô hình ngôn ngữ lớn, đều kết thúc bằng tầng softmax này và được huấn luyện dưới hàm mất mát này.

<!--en:c5bbaa25-->
Trước hết, chúng ta xây dựng công thức cho hồi quy softmax và hàm mất mát entropy chéo, suy ra gradient phần dư $\hat{\mathbf{y}} - \mathbf{y}$ và liên hệ nó với lý thuyết thông tin của Shannon (:numref:`sec_softmax`). Tiếp đó, ta xây dựng luồng dữ liệu ảnh `FashionMNIST` có thể tái sử dụng (:numref:`sec_fashion_mnist`) và lập trình hồi quy softmax theo cả hai cách từ đầu và súc tích (:numref:`sec_softmax_scratch`), chẩn đoán lỗi bằng ma trận nhầm lẫn cùng các khuôn mẫu trọng số kích thước $28 \times 28$ học được, đồng thời khắc phục triệt để hiện tượng tràn trên và tràn dưới dấu phẩy động bằng hàm mất mát gộp log-sum-exp.

<!--en:3a0e3086-->
Điểm khiến bài toán phân loại tách biệt hẳn khỏi hồi quy nằm ở khâu *đánh giá* và *triển khai*, cũng là nội dung chiếm nửa sau của chương. Độ chính xác thô dễ gây ngộ nhận bất cứ khi nào mẫu dương tính hiếm gặp hoặc các sai lầm mang chi phí bất đối xứng, từ đó thúc đẩy việc sử dụng precision, recall, ngưỡng quyết định nhạy chi phí và các phép chẩn đoán hiệu chuẩn (:numref:`sec_classification`). Ngay cả khi các lớp cân bằng, một tập kiểm tra hữu hạn vẫn mang thanh sai số thống kê bị xói mòn khi tái sử dụng nhiều lần, dẫn ta tới các cận Hoeffding, hiện tượng quá khớp thích nghi và lý thuyết Vapnik–Chervonenkis (VC) (:numref:`chap_classification_generalization`). Cuối cùng, :numref:`sec_environment-and-distribution-shift` đặt câu hỏi điều gì sẽ xảy ra khi dữ liệu lúc triển khai trôi dạt khỏi phân phối huấn luyện, từ đó phát triển phương pháp hiệu chỉnh dịch chuyển biến đồng hành có trọng số tầm quan trọng, ước lượng dịch chuyển nhãn dựa trên ma trận nhầm lẫn và các biện pháp phòng vệ trước vòng lặp phản hồi mất kiểm soát.

<!--en:53a3d02e-->
Mạng nơ-ron tuyến tính cho phân loại: từ logit đến quyết định đáng tin cậy<br>**nhãn one-hot · softmax · entropy chéo · Fashion-MNIST · hiệu chuẩn · khái quát hóa · dịch chuyển phân phối**

<!--en:f8833c6b-->
::: {.slide title="Vì sao phân loại cần hàm mất mát và công cụ chẩn đoán riêng"}

<!--en:1f3b154f-->
[Thách thức trọng tâm]{.kicker}

<!--en:6846f0a9-->
Dự đoán một hạng mục rời rạc không thứ tự ($y \in \{1, \ldots, q\}$) khác biệt với hồi quy liên tục ở ba điểm nền tảng:

<!--en:a88f331f-->
- **Mã số nguyên tùy tiện làm méo mó hình học:** Đánh số mười món trang phục từ $1$ đến $10$ dưới mất mát bình phương sẽ phạt lỗi nhầm áo phông ($1$) $\to$ bốt ($10$) nặng gấp $81\times$ so với áo phông ($1$) $\to$ quần dài ($2$).

<!--en:8b78f045-->
- **Độ chính xác thô che giấu các thất bại bất đối xứng:** Khi tỷ lệ mắc bệnh là $1\%$, việc luôn dự đoán *khỏe mạnh* đạt độ chính xác $99\%$ nhưng phát hiện được $0\%$ bệnh nhân thực sự.

<!--en:3f28b9a2-->
- **Tập kiểm tra chỉ bảo chứng cho chính phân phối của nó:** Một mô hình tuyến tính đạt độ chính xác $85\%$ trên miền nguồn có thể sụp xuống $\sim 50\%$ khi gặp dịch chuyển phân phối lúc triển khai.

<!--en:5ab41206-->
::: {.slide title="Từ hồi quy sang phân loại: những gì thay đổi"}

<!--en:a1c79e72-->
[Công thức mô hình hóa]{.kicker}

<!--en:416c0c4a-->
Luồng huấn luyện hồi quy – bộ nạp minibatch, phép nhân ma trận tổng quát GEMM vector hóa, vi phân tự động và SGD – được giữ nguyên cùng ba nâng cấp có chủ đích:

<!--en:b8e2a924-->
- **Nhãn mục tiêu one-hot và đầu ra đa logit:** Thay giá trị vô hướng $y \in \mathbb{R}$ và $\hat{y}$ bằng vector one-hot $\mathbf{y} \in \{0, 1\}^q$ cùng $q$ logit affine $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$ được chuẩn hóa qua $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$.

<!--en:e3dd7b1d-->
- **Hàm mất mát hợp lý entropy chéo:** Thay sai số bình phương Gauss bằng đối log hợp lý phạm trù $l(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$.

<!--en:92befe33-->
- **Dạng gradient phần dư giống hệt:** Gradient theo logit rút gọn thành $\nabla_{\mathbf{o}}\, l = \hat{\mathbf{y}} - \mathbf{y}$ (dự đoán trừ mục tiêu).

<!--en:5ae0c3fe-->
::: {.slide title="Kiến trúc và lộ trình của chương thứ §{num:chap_classification}"}

<!--en:99e0030a-->
[Lộ trình chương]{.kicker}

<!--en:7e143e5a-->
Sáu mục trong chương tiến triển từ xây dựng công thức toán học và dữ liệu chuẩn đến lập trình, thước đo ra quyết định, bảo đảm thống kê và độ bền vững khi triển khai:

<!--en:c8693da4-->
- **Mô hình và luồng dữ liệu (§{sec_softmax}–§{sec_softmax_scratch}):** Xác suất softmax, mất mát entropy chéo, `DataModule` Fashion-MNIST ($60\text{k} + 10\text{k}$ món trang phục), lớp cơ sở `Classifier`, ma trận nhầm lẫn $10\times 10$ và mất mát gộp LogSumExp.

<!--en:7f5ddf9f-->
- **Quyết định, cận thống kê và dịch chuyển (§{sec_classification}–§{sec_environment-and-distribution-shift}):** Precision/recall, ngưỡng chi phí Bayes, hiệu chuẩn ECE, thanh sai số tập kiểm tra ($\le 0.5/\sqrt{n}$), quá khớp thích nghi, số chiều VC và hiệu chỉnh dịch chuyển biến đồng hành/nhãn.

<!--en:268ead54-->
::: {.slide title="Các mốc thực nghiệm xuyên suốt trong từng mục"}

<!--en:4ed205ed-->
[Các điểm neo thực nghiệm]{.kicker}

<!--en:f91443c1-->
Mọi khái niệm trong chương này đều gắn chặt với các con số cụ thể và thí nghiệm có thể tái lập:

<!--en:58cb1508-->
- **Mô hình cốt lõi (§{sec_softmax}–§{sec_softmax_scratch}):** Logit minh họa $2\times 2$ với $(1.0, 2.2, 0.3) \to (0.21, 0.69, 0.10)$ ($0.37\text{ nats}$); bộ phân loại Fashion-MNIST gồm $7{,}850$ tham số đạt độ chính xác kiểm định $\sim 83\%$ sau $10$ epoch.

<!--en:a0955624-->
- **Kiểm định và dịch chuyển (§{sec_classification}–§{sec_environment-and-distribution-shift}):** Sàng lọc với tỷ lệ lưu hành $1\%$ ($90\%$ recall $\to 15.4\%$ precision, $\tau^* \approx 1\%$ ở tỷ lệ chi phí $100:1$); bán kính xấp xỉ chuẩn $\pm 0.7\%$ so với cận Hoeffding $\pm 1.4\%$ tại $n=10\text{k}$; đánh trọng số tầm quan trọng ($\sim 55\% \to 95\%$) và khôi phục dịch chuyển nhãn $\mathbf{C}^{-1}\boldsymbol{\mu}$.

<!--en:55017918-->
::: {.slide title="Kiểm tra khái niệm và hướng dẫn học tập chương"}

<!--en:7a972241-->
[Tự đánh giá]{.kicker}

<!--en:73302fd2-->
Trước khi đi sâu vào §{sec_softmax}, hãy kiểm tra trực giác của bạn qua ba câu hỏi nền tảng tạo động lực cho cả chương:

<!--en:0b028eac-->
1. **Số lượng đầu ra:** Vì sao bộ phân loại tuyến tính 10 lớp trên ảnh kích thước $28 \times 28$ cần $7{,}850$ tham số thay vì $785$ tham số như trong hồi quy tuyến tính?

<!--en:9c4d1a39-->
2. **Miền giá trị số học:** Trong biểu diễn dấu phẩy động chính xác đơn (`float32`), vì sao phép tính $\exp(1000) / (\exp(1000) + \exp(0) + \exp(0))$ trả về `NaN` dù tỷ số toán học bằng $1$?

<!--en:4deeeb78-->
3. **Độ chụm đánh giá:** Nếu hai mô hình chênh nhau $0.3$ điểm phần trăm trên tập kiểm tra gồm $10{,}000$ ảnh quanh mức độ chính xác $83\%$, khoảng chênh lệch đó có phân biệt được về mặt thống kê với nhiễu lấy mẫu hay không?

<!--en:c5f3f3eb-->
**Đáp án:** **(1)** Mỗi lớp trong $q = 10$ lớp cần vector trọng số $784$ điểm ảnh $\mathbf{w}_j$ và hệ số điều chỉnh $b_j$ riêng để chấm điểm lớp $j$ so với tất cả các lớp khác ($784 \times 10 + 10 = 7{,}850$). **(2)** Kiểu `float32` bị tràn trên thành `inf` quanh mốc $\exp(88.7) \approx 3.4 \times 10^{38}$, biến tỷ số thành $\infty / \infty = \texttt{NaN}$; trừ đi $\max_k o_k = 1000$ trước sẽ giữ mọi số mũ $\le 0$. **(3)** Không: tại $\epsilon = 0.17$ và $n = 10{,}000$, sai số chuẩn của một mô hình đơn lẻ là $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.38$ điểm phần trăm (bán kính tin cậy $95\%$ là $\pm 0.74$ điểm).
