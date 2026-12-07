<!--en:a44c40a3-->
# Hồi quy tuyến tính

<!--en:6c9e1436-->
*Hồi quy* là công cụ chủ lực của dự báo định lượng bất cứ khi nào đại lượng mục tiêu là một con số mang ý nghĩa đo lường thay vì một hạng mục rời rạc: ước tính giá bán một ngôi nhà từ diện tích sàn và tuổi công trình, dự báo số ngày nằm viện của bệnh nhân từ các dấu hiệu sinh tồn, hay dự đoán nhu cầu tiêu thụ điện của quý tiếp theo. Đây cũng là thao trường thử nghiệm lý tưởng cho học sâu. Hầu hết mọi thành phần của quá trình huấn luyện mạng nơ-ron – từ lượt truyền xuôi có tham số, hàm mất mát đặt nền tảng trên ước lượng hợp lý cực đại, hạ gradient ngẫu nhiên theo minibatch, bộ khung huấn luyện tái sử dụng, chẩn đoán khái quát hóa cho tới điều chuẩn theo chuẩn trọng số – đều đã xuất hiện dưới hình hài đơn giản và minh bạch nhất trong *hồi quy tuyến tính*.

<!--en:6749e303-->
Chúng ta mở đầu trong :numref:`sec_linear_regression` bằng việc thiết lập mô hình affine và hàm mất mát sai số bình phương, giải bài toán theo cả hai cách dạng đóng qua phép chiếu trực giao lẫn lặp qua hạ gradient ngẫu nhiên theo minibatch (SGD), đồng thời liên hệ mất mát bình phương với ước lượng hợp lý cực đại Gauss. Trước khi chạm vào dữ liệu thực, :numref:`sec_synthetic-regression-data` dựng một bài toán chuẩn tổng hợp có sẵn tham số thực $(\mathbf{w}^*, b^*)$ và mức nhiễu $\sigma$, cung cấp mốc chuẩn chính xác để kiểm thử mã nguồn. Ba mục kế tiếp xây dựng luồng huấn luyện theo từng chặng: đầu tiên từ các tensor thô và vi phân tự động (:numref:`sec_linear_scratch`), tiếp đó tách thành các lớp tái sử dụng `Module`, `DataModule` và `Trainer` vận hành toàn bộ phần còn lại của cuốn sách (:numref:`sec_oo-design`), và cuối cùng diễn đạt gói gọn trong vài dòng bằng các tầng cùng bộ tối ưu hóa bậc cao của framework (:numref:`sec_linear_concise`).

<!--en:210521c9-->
Khớp dữ liệu huấn luyện mới chỉ là một nửa bài toán. Thông qua bài toán khớp đường cong đa thức, :numref:`sec_generalization_basics` tách bạch lỗi huấn luyện với lỗi khái quát hóa, phân rã lỗi kiểm tra kỳ vọng thành độ chệch bình phương, phương sai và nhiễu, đồng thời chỉ ra cách tập kiểm định và kiểm định chéo $K$ phần lựa chọn độ phức tạp mô hình mà không nhìn trộm dữ liệu kiểm tra. Cuối cùng, :numref:`sec_weight_decay` chế ngự hiện tượng quá khớp trong không gian nhiều chiều bằng cách cộng thêm số hạng phạt bình phương chuẩn $\ell_2$, cho thấy suy giảm trọng số co nhỏ có chọn lọc những phương mà đầu vào huấn luyện xác định kém.

<!--en:19c19f7b-->
Mạng nơ-ron tuyến tính cho hồi quy<br>
**mô hình affine · mất mát bình phương · phương trình chuẩn · SGD theo minibatch · khái quát hóa · suy giảm trọng số**

<!--en:a5fce629-->
::: {.slide title="Hồi quy tuyến tính là học sâu thu nhỏ"}

<!--en:678b9332-->
[Thao trường thử nghiệm]{.kicker}

<!--en:2a45b287-->
- **Lượt truyền xuôi có tham số và hàm mất mát:** Dự đoán qua $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ và đo độ lệch qua $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$, đặt nền tảng trên ước lượng hợp lý cực đại Gauss.

<!--en:ade204c0-->
- **Nghiệm dạng đóng chính xác so với phép lặp mở rộng được:** Phương trình chuẩn $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ chiếu trực giao $\mathbf{y}$ với chi phí $O(nd^2 + d^3)$, trong khi SGD theo minibatch cập nhật với chi phí $O(|\mathcal{B}|d)$ mỗi bước.

<!--en:03fa90b0-->
- **Hai chế độ thất bại thường gặp:** Lỗi lệch kích thước âm thầm ($(32,) - (32, 1) \to 32 \times 32$) vẫn làm giảm mất mát, còn đa thức bậc cao nội suy qua 20 điểm nhiễu lại thất bại trên dữ liệu mới.

<!--en:536c67b9-->
::: {.slide title="Từ nguyên lý cơ bản đến luồng huấn luyện tái sử dụng"}

<!--en:c7d201c1-->
[Lộ trình kiến trúc]{.kicker}

<!--en:4004a8f2-->
- **Lý thuyết và bộ sinh chuẩn tổng hợp:** Thiết lập mô hình affine, mất mát bình phương, phương trình chuẩn và SGD theo minibatch, sau đó kiểm chứng đối chiếu với tham số thực $(\mathbf{w}^*, b^*)$ cùng sàn nhiễu $\sigma^2/2$.

<!--en:ecdd1c6c-->
- **Ba tầng lập trình:** Xây dựng vòng lặp autograd trên tensor từ đầu, tách cấu trúc thành `Module` / `DataModule` / `Trainer`, rồi thay bằng các tầng kết nối đầy đủ và bộ tối ưu hóa của framework.

<!--en:6686eb27-->
- **Khái quát hóa và suy giảm trọng số:** Chẩn đoán dưới khớp so với quá khớp thông qua độ chệch–phương sai và kiểm định chéo $K$ phần, đồng thời dập tắt nhiễu cộng tuyến bằng phép co trọng số ridge $\ell_2$.

<!--en:5b6075a6-->
::: {.slide title="Mốc thực nghiệm xuyên suốt toàn chương"}

<!--en:418d9f93-->
[Các điểm neo định lượng]{.kicker}

<!--en:acad204f-->
- **Phép chiếu và bộ thử nghiệm tổng hợp:** Đường thẳng qua 3 điểm $(0,1),(1,1),(2,0)$ cho $\hat{\mathbf{w}} = (7/6, -1/2)^\top$ với $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$; trên $n = 1{,}000$ mẫu với $\mathbf{w}^* = (2, -3.4)^\top, b^* = 4.2, \sigma = 0.01$, mất mát giảm từ $16.6$ xuống $\sigma^2/2 = 5 \times 10^{-5}$.

<!--en:f8c01af4-->
- **Khớp đường cong đa thức ($n = 20$):** Mẫu có nhiễu từ hàm bậc ba ($\sigma = 0.1$): bậc $1$ dưới khớp, bậc $3$ chạm sàn $\sigma^2 = 0.01$, bậc $19$ bùng nổ.

<!--en:7d373300-->
- **Hồi quy ridge nhiều chiều ($d = 200, n = 300$):** Hệ số phạt tiên nghiệm $\lambda = \sigma^2/(n\tau^2) = 1/3$ co số tham số hiệu dụng về $\operatorname{df} \approx 127$.

<!--en:5ce72ec9-->
::: {.slide title="Vòng lặp học có giám sát hoàn chỉnh"}

<!--en:33b69155-->
[Góc nhìn đầu cuối]{.kicker}

<!--en:061cdd10-->
Mọi mô hình trong phần còn lại của cuốn sách – từ perceptron đa tầng đến Transformer – đều tái sử dụng đúng luồng huấn luyện mà ta xây dựng trong chương này:

<!--en:9797c31e-->
- **Truyền xuôi và mất mát (`Module`):** Ánh xạ đầu vào minibatch $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$ sang dự đoán $\hat{\mathbf{y}}$ và tính hàm mất mát thực nghiệm có phạt $L_{\mathcal{B}}(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$.

<!--en:b3aa3992-->
- **Truyền ngược và cập nhật (`Trainer`):** Lấy đạo hàm $L_{\mathcal{B}}$ bằng autograd chế độ ngược và cập nhật tham số theo $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$.

<!--en:40a2f71b-->
- **Kiểm định và lựa chọn (`DataModule`):** Theo dõi rủi ro trên tập tách riêng sau mỗi epoch để tinh chỉnh siêu tham số $(\eta, |\mathcal{B}|, \lambda)$ mà không làm rò rỉ dữ liệu kiểm tra.

<!--en:462821b0-->
Nhìn dưới góc độ mạng nơ-ron, hồi quy tuyến tính là một tầng kết nối đầy đủ duy nhất gồm $d$ đầu vào và $1$ nơ-ron đầu ra tuyến tính.
