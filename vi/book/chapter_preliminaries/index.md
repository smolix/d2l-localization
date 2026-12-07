<!--en:99f029dc-->
# Kiến thức cơ sở

<!--en:1c878d5c-->
Để chuẩn bị hành trang bước vào thế giới học sâu, bạn sẽ cần nắm vững một vài kỹ năng sinh tồn thiết yếu: (i) kỹ thuật lưu trữ và thao tác dữ liệu nhiều chiều trong bộ nhớ (:numref:`sec_ndarray`); (ii) công cụ nạp và làm sạch dữ liệu dạng bảng từ tệp thô có chứa ô khuyết giá trị và trường văn bản phân loại (:numref:`sec_pandas`); (iii) sự thành thạo các phép toán đại số tuyến tính dùng để biến đổi biểu diễn nhiều chiều và đo độ lớn của chúng (:numref:`sec_linear-algebra`); (iv) giải tích vi phân để xác định chiều điều chỉnh từng tham số sao cho giảm hàm mất mát (:numref:`sec_calculus`); (v) vi phân tự động để framework tự thực thi quy tắc dây chuyền xuyên qua hàng triệu tham số thay cho bạn (:numref:`sec_autograd`); và (vi) nền tảng thực hành về xác suất và thống kê – ngôn ngữ chủ đạo giúp suy luận dưới sự bất định và tách tín hiệu thực khỏi nhiễu lấy mẫu (:numref:`sec_prob`).

<!--en:b260a88f-->
Điểm mới mà học sâu đưa thêm vào đại số tuyến tính, giải tích và xác suất cổ điển chính là *quy mô*: chúng ta áp dụng chúng trên hàng triệu hoặc hàng tỷ biến số, nơi mọi phép tính tay đều bất khả thi. Làm được điều đó là nhờ hai trụ cột phần mềm mà mọi chương về sau đều mặc nhiên sử dụng: *thư viện tensor* – thực thi song song các phép toán đã biên dịch trên toàn bộ mảng số ở CPU và GPU – và *vi phân tự động* – lấy đạo hàm cơ học cho các chương trình tính toán số bất kỳ.

<!--en:f80eaf99-->
Chương này cung cấp một khóa ôn tập thực hành ngắn gọn, súc tích về những kiến thức tiên quyết đó. Nếu đã quen thuộc với NumPy, đại số tuyến tính và giải tích nhiều biến, bạn có thể đọc lướt qua các mục quen thuộc, nhưng chúng tôi vẫn khuyên bạn nên đọc kỹ :numref:`sec_autograd` về vi phân tự động và :numref:`sec_prob` về sai số chuẩn cùng ước lượng thống kê vì các chương sau dựa vào hai nội dung này liên tục. Nếu muốn tìm hiểu nền tảng lý thuyết sâu hơn kèm đầy đủ chứng minh và suy diễn, phụ lục *Toán cho học sâu* trình bày chi tiết về đại số tuyến tính (:numref:`chap_mdl-linear-algebra`), giải tích (:numref:`chap_mdl-calculus`) cũng như xác suất và thống kê (:numref:`chap_mdl-probability-statistics`).

<!--en:f95cd064-->
Nền tảng toán học và các trụ cột phần mềm của học sâu<br>**tensor · tiền xử lý dữ liệu · đại số tuyến tính · giải tích · vi phân tự động · xác suất**

<!--en:6cf1b367-->
::: {.slide title="Vì sao học sâu cần hai trụ cột phần mềm mới"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:ae10ee56-->
- **Quy mô lớn đánh gãy mã lệnh vô hướng:** Chỉ một batch Fashion-MNIST gồm 256 ảnh đã chứa $200{,}704$ điểm ảnh; các mô hình nền tảng cập nhật tới $10^9\text{--}10^{12}$ trọng số ở mỗi bước.

<!--en:a3dfb076-->
- **Trụ cột 1 – Các hạt nhân tensor liên tiếp:** Đóng gói dữ liệu vào vùng đệm RAM/VRAM thô không bọc đối tượng và biến đổi trọn cả batch trên các làn SIMD/GPU.

<!--en:4f0d8e66-->
- **Trụ cột 2 – Autograd chế độ ngược:** Ghi lại đồ thị DAG thực thi để thu trọn toàn bộ gradient tham số $\nabla_{\mathbf{w}} L$ chỉ trong một lượt quét ngược.

<!--en:b7e16f22-->
- **Nền tảng thống kê:** Chặn độ bất định trên tập kiểm tra ($\sigma/\sqrt{n}$) và cập nhật niềm tin qua quy tắc Bayes.

<!--en:0b98ef17-->
::: {.slide title="Giải phẫu một vòng lặp học máy hoàn chỉnh"}

<!--en:23989a1a-->
[Vòng lặp học tập]{.kicker}

<!--en:9a266d27-->
- **Từ dữ liệu sang tensor:** Đọc bảng dữ liệu thô, điền giá trị khuyết không gây rò rỉ dữ liệu và đóng gói các batch vào vùng đệm `float32` / `bfloat16` liên tiếp.

<!--en:f26dd743-->
- **Lượt truyền xuôi:** Chiếu đầu vào sang các logit lớp qua phép nhân ma trận theo batch $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$.

<!--en:23471840-->
- **Mất mát và lượt quét ngược:** Tính giá trị mất mát vô hướng $L$ rồi lan truyền ngược các tích vector–Jacobi để tính $\nabla_{\mathbf{W}} L$.

<!--en:5ce4354d-->
- **Cập nhật bước và đánh giá thống kê:** Cập nhật tham số và định lượng thanh sai số mẫu hữu hạn.

<!--en:1505df49-->
::: {.slide title="Ví dụ xuyên suốt cụ thể làm mỏ neo cho từng mục"}

<!--en:05adf916-->
[Mạch sư phạm]{.kicker}

<!--en:a48d1fdf-->
- **Tensor và đại số tuyến tính (batch `images`):** Minibatch Fashion-MNIST `(256, 1, 28, 28)` được trải phẳng thành $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ rồi nhân với $\mathbf{W} \in \mathbb{R}^{784 \times 10}$.

<!--en:e733e01c-->
- **Tiền xử lý dữ liệu (`house_tiny.csv`):** 10 căn nhà có ô khuyết số phòng, trường phân loại kiểu mái và độ chênh lệch thang đo tới $500\times$.

<!--en:ab706a3d-->
- **Giải tích và autograd (mất mát đường thẳng và luồng điều khiển):** Khớp $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ trên 3 điểm và lấy đạo hàm xuyên qua vòng lặp Python.

<!--en:3f8a21a9-->
- **Xác suất (tung đồng xu và xét nghiệm sàng lọc):** Dải tin cậy cỡ $1/\sqrt{n}$ và chẩn đoán y khoa Bayes hai giai đoạn.

<!--en:caba10a0-->
::: {.slide title="Cách khai thác chương Kiến thức cơ sở và phụ lục Toán cho học sâu"}

<!--en:123f19cf-->
[Hướng dẫn học tập]{.kicker}

<!--en:9b3735d4-->
- **Trọng tâm hệ thống thực hành:** Mọi khái niệm đều đi đôi trực tiếp với mã lệnh chạy được trên framework về kích thước, kiểu dữ liệu, chia sẻ vùng nhớ và gradient.

<!--en:094e4495-->
- **Hai mục nhất định nên đọc:** Ngay cả khi đã vững NumPy và giải tích, bạn vẫn nên đọc kỹ **mục autograd** để nắm ngữ nghĩa DAG (`detach`, bẫy sửa tại chỗ) và **mục xác suất** để nắm sai số chuẩn mẫu hữu hạn.

<!--en:168f56e1-->
- **Chứng minh lý thuyết chuyên sâu:** Chuyển tới **§{num:chap_mdl-linear-algebra}, §{num:chap_mdl-calculus} và §{num:chap_mdl-probability-statistics} (phụ lục Toán cho học sâu)** để xem SVD, các đồng nhất thức giải tích ma trận và lý thuyết tiệm cận MLE.
