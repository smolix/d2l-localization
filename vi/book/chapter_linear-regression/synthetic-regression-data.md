<!--en:dbe3d8d5-->
# Dữ liệu tổng hợp

<!--en:c9dd53f3-->
Các tập dữ liệu thực tế luôn lộn xộn, và tệ hơn nữa, chúng không bao giờ đi kèm đáp án chuẩn: khi bạn huấn luyện một thuật toán mới trên hồ sơ nhà đất thực tế và thu được vector trọng số $\hat{\mathbf{w}}$, bạn không có cách nào biết được bộ tham số sinh dữ liệu thực sự $\mathbf{w}^*$ hay mức sàn nhiễu bất khả quy. Trước khi tung một bản lập trình vào dữ liệu thực, một nhà nghiên cứu dày dạn kinh nghiệm luôn kiểm thử nó trước tiên trên *dữ liệu tổng hợp* được sinh ra từ một mô hình có tham số thực đã biết.

<!--en:007751a8-->
Trên tập dữ liệu tổng hợp, chúng ta nắm toàn quyền kiểm soát phân phối đặc trưng, trọng số thực $\mathbf{w}^*$ cùng hệ số điều chỉnh $b^*$, cỡ mẫu $n$ và mức nhiễu $\sigma$. Điều đó mang lại hai phép kiểm tra trực tiếp cho mã nguồn: ta có thể kiểm tra xem các tham số học được $(\hat{\mathbf{w}}, \hat{b})$ có tiến sát $(\mathbf{w}^*, b^*)$ hay không, đồng thời so sánh giá trị mất mát cuối cùng với sàn nhiễu lý thuyết $\frac{1}{2}\sigma^2$. Trong mục này, ta xây dựng tập dữ liệu tổng hợp sẽ được sử dụng xuyên suốt ba mục tiếp theo, quan sát các biểu đồ phân tán của nó và tính nghiệm khớp bình phương tối thiểu làm mốc chuẩn đối chiếu.

<!--en:ad7b0083-->
## Sinh dữ liệu

<!--en:ef4135b1-->
Để dễ dàng trực quan hóa mà vẫn vận dụng đầy đủ đại số ma trận đa đặc trưng, ta sinh $n = 1{,}000$ mẫu huấn luyện với $d = 2$ đặc trưng. Ta rút ma trận thiết kế $\mathbf{X} \in \mathbb{R}^{1000 \times 2}$ gồm các phần tử chuẩn tắc độc lập $X_{ij} \sim \mathcal{N}(0, 1)$ và sinh nhãn theo mô hình tuyến tính

<!--en:ceffe8eb-->
sử dụng bộ tham số thực

<!--en:ddd6fb7a-->
cùng nhiễu Gauss cộng tính $\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$ có độ lệch chuẩn $\sigma = 0.01$. Hãy lưu ý rằng phần tín hiệu $(\mathbf{X}\mathbf{w}^* + b^*)$ biến thiên ở thang đo vài đơn vị, trong khi mức nhiễu $\sigma = 0.01$ nhỏ hơn hàng trăm lần – vì vậy bất kỳ bộ tối ưu hóa lành mạnh nào cũng phải khôi phục được $\mathbf{w}^*$ và $b^*$ với sai số chỉ vài phần nghìn.

<!--en:11e04bc9-->
Vì JAX sử dụng các khóa giả ngẫu nhiên hàm tường minh (:numref:`sec_ndarray`), hàm sinh dữ liệu của ta nhận thêm một đối số `key`, được lấy từ tiện ích quản lý khóa có trạng thái `d2l.get_key`.

<!--en:0f375d73-->
Ta hãy rút $2{,}000$ mẫu với $\mathbf{w}^* = (2, -3.4)$, $b^* = 4.2$ và $\sigma = 0.01$: ta dành $1{,}000$ mẫu đầu tiên cho huấn luyện và $1{,}000$ mẫu còn lại cho kiểm định. Vì các mẫu kiểm định xuất phát từ chính cùng phân phối đó nhưng không bao giờ được chạm tới trong quá trình khớp tham số, việc đánh giá hàm mất mát trên chúng cho biết mô hình dự đoán dữ liệu chưa từng gặp chính xác đến đâu – một sự phân biệt mà ta sẽ khảo sát kỹ trong :numref:`sec_generalization_basics`.

<!--en:5245bfbb-->
Mỗi hàng của `X` lưu một vector đặc trưng hai chiều và mỗi hàng của `y` lưu nhãn vô hướng tương ứng. Kiểm tra mẫu đầu tiên và tính ngược lại phần nhiễu $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$ cho ta một bước kiểm tra hợp lý tức thời.

<!--en:3ad23f9c-->
Trên mẫu đầu tiên, hãy kiểm tra nhẩm phép tính: $2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ khớp với $y^{(1)}$ sai khác đúng lượng nhiễu rất nhỏ $\mathcal{N}(0, 0.01^2)$.

<!--en:27181f46-->
## Quan sát dữ liệu

<!--en:f9f75fac-->
Trước khi khớp bất kỳ mô hình nào, ta hãy vẽ đồ thị nhãn $y$ theo từng đặc trưng riêng lẻ $x_1$ và $x_2$:

<!--en:91fc7890-->
Mỗi biểu đồ phân tán đều bộc lộ xu hướng tuyến tính rõ nét mang đúng dấu kỳ vọng: $y$ đi lên theo $x_1$ (hệ số góc $+2$) và đi xuống dốc hơn theo $x_2$ (hệ số góc $-3.4$). Vì sao mỗi biểu đồ phân tán 2D lại trông giống một dải băng dày thay vì một đường thẳng mảnh như lưỡi dao trong khi $\sigma = 0.01$ nhỏ đến thế? Bởi việc vẽ $y$ theo riêng $x_2$ đã phớt lờ biến thiên theo $x_1$ của từng điểm: số hạng không được vẽ $2 x_1$ có độ lệch chuẩn bằng $2$, làm tung độ của các điểm trải rộng thành một dải dày vài đơn vị. Quan sát hình chiếu biên 2D của một quan hệ đa biến luôn gập toàn bộ biến thiên của các tọa độ không được vẽ vào độ phân tán biểu kiến theo phương thẳng đứng.

<!--en:afe3cea8-->
## Khôi phục tham số

<!--en:956882f2-->
Vì ta đã thiết lập hệ phương trình chuẩn dạng đóng trong :numref:`subsec_linear-regression-analytic-solution`, hãy tính ngay nghiệm bình phương tối thiểu chính xác $(\hat{\mathbf{w}}, \hat{b})$ trên 1000 mẫu bằng cách gọi `lstsq` trên ma trận thiết kế mở rộng $[\mathbf{X}, \mathbf{1}]$. Nghiệm này cung cấp mốc chuẩn vàng trên mẫu hữu hạn mà SGD theo minibatch trong :numref:`sec_linear_scratch` sẽ hướng tới tái tạo:

<!--en:7c381e18-->
Bây giờ ta in ra sai số ước lượng thực tế đặt cạnh sai số chuẩn dự báo $\sigma / \sqrt{n}$.

<!--en:fd42669e-->
Ngay cả khi `lstsq` giải bài toán mất mát thực nghiệm tới độ chính xác máy, $(\hat{\mathbf{w}}, \hat{b})$ vẫn lệch khỏi bộ giá trị thực $(2, -3.4, 4.2)$ ở chữ số thập phân thứ tư. Độ lệch nhỏ bé đó là *sai số ước lượng thống kê* chứ không phải sai số số học: 1000 giá trị nhiễu $\boldsymbol{\epsilon}$ tình cờ tương quan nhẹ với các cột của $\mathbf{X}$, làm nghiêng mặt phẳng bình phương tối thiểu đi một lượng cỡ $\sigma / \sqrt{n} = 0.01 / \sqrt{1000} \approx 3 \times 10^{-4}$ (Bài tập :exref:`ex_synthetic-regression-data-recovery-under-noise`). Đây là giới hạn nội tại của dữ liệu chứ không phải của bộ giải: không một ước lượng không chệch nào tính từ 1000 điểm nhiễu này đạt được sai số bình phương kỳ vọng nhỏ hơn (*cận Cramér–Rao*), dù một lần chạy đơn lẻ có thể rơi gần hơn nhờ may mắn. Và như Bài tập :exref:`ex_synthetic-regression-data-misspecified` khảo sát, khi hàm sinh dữ liệu thực sự là phi tuyến, bình phương tối thiểu sẽ tìm xấp xỉ tuyến tính tốt nhất cho hàm đó trên phân phối đặc trưng.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:80072e72-->
Việc sinh dữ liệu tổng hợp từ một mô hình tuyến tính đã biết $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ với $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ và $\sigma = 0.01$ mang lại hai phép kiểm chứng định lượng mà dữ liệu thực không có: sàn mất mát bất khả quy $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ và các tham số thực đã biết trước. Vẽ $y$ theo một tọa độ đơn lẻ $x_j$ sẽ gập biến thiên của các đặc trưng không vẽ vào độ trải dọc, biến một mặt phẳng gần như không nhiễu thành một dải 2D rộng. Ngay cả bộ giải bình phương tối thiểu chính xác cũng lệch khỏi $(\mathbf{w}^*, b^*)$ một lượng sai số ước lượng thống kê cỡ $\sigma/\sqrt{n}$ ($\approx 3 \times 10^{-4}$ khi $n = 1{,}000$), xác lập mục tiêu độ chính xác cho phương pháp tối ưu hóa lặp ở mục tiếp theo.

<!--en:2294243a-->
## Bài tập

<!--en:26bd0fb8-->
1. [code] **Khôi phục tham số dưới nhiễu.** ● Hãy lặp lại phép khớp bình phương tối thiểu của :numref:`subsec_synthetic-regression-data-recovery` trên 1000 tập dữ liệu độc lập cho từng cấu hình dưới đây và đo độ lệch chuẩn của sai số ước lượng $\hat{w}_1 - w_1^*$ trên trọng số thứ nhất.
    1. Cho `noise` thay đổi qua $\{0.001, 0.01, 0.1, 1\}$ với 1000 mẫu huấn luyện, và cho số mẫu huấn luyện $n$ thay đổi qua $\{10, 100, 1{,}000, 10{,}000\}$ với `noise=0.01`. Hãy vẽ cả hai dãy kết quả đo đối chiếu với dự đoán $\sigma/\sqrt{n}$ trên hệ trục logarit.
    1. Hãy tìm giá trị $n$ nhỏ nhất mà kết quả đo khớp với $\sigma/\sqrt{n}$ trong phạm vi 10%, đồng thời nêu rõ phép xấp xỉ nào đằng sau dự đoán đó bị vi phạm khi số mẫu ít hơn.
    1. Viết $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$, $\tilde{\mathbf{w}}^* = (\mathbf{w}^*, b^*)$ và $\hat{\tilde{\mathbf{w}}} = (\hat{\mathbf{w}}, \hat{b})$. Từ hệ phương trình chuẩn, hãy chứng minh rằng $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$ và suy ra $\textrm{Cov}(\hat{\tilde{\mathbf{w}}}) = \sigma^2(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$. Tiếp đó hãy sinh các đặc trưng tương quan $x_2 = \rho x_1 + \sqrt{1 - \rho^2}\, z$, với $x_1$ và $z$ là hai biến chuẩn tắc độc lập, cho $\rho \in \{0, 0.9, 0.99\}$. Hãy dự đoán sai số chuẩn của $\hat{w}_1$ từ công thức trên, kiểm chứng bằng tính toán số và giải thích vì sao các dự đoán $\hat{\tilde{\mathbf{w}}}^\top \tilde{\mathbf{x}}$ với $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$ trên những mẫu mới rút từ cùng phân phối vẫn chính xác ngay cả khi bản thân các trọng số không còn chính xác.
   :exlabel:`ex_synthetic-regression-data-recovery-under-noise`

<!--en:7fb8973a-->
1. [code] **Mô hình định dạng sai.** ● Hãy cộng thêm số hạng $c\,x_1^2$ với $c = 0.5$ vào mọi nhãn sao cho nhãn không còn tuân theo hàm tuyến tính của các đặc trưng nữa, rồi khớp mô hình tuyến tính bằng bình phương tối thiểu như trong mục này.
    1. Dựa vào $\mathbb{E}[x_1^2] = 1$ và $\mathbb{E}[x_1^3] = 0$, hãy dự đoán tham số nào trong ba tham số $\hat{w}_1$, $\hat{w}_2$ và $\hat{b}$ sẽ lệch hẳn khỏi giá trị thực và lệch khoảng bao nhiêu.
    1. Hãy kiểm tra dự đoán trên với $n \in \{100, 1{,}000, 10{,}000\}$ mẫu huấn luyện. Những sai số ước lượng nào co nhỏ khi $n$ tăng, những sai số nào không co nhỏ, và các sai số co nhỏ so với $\sigma/\sqrt{n}$ như thế nào?
    1. Một bài kiểm thử tự động gắn cờ lỗi khi có bất kỳ sai số tham số nào vượt quá $10^{-3}$ (khoảng ba lần sai số chuẩn) sẽ chấm đạt cho một bản lập trình đúng trên dữ liệu của mục này. Liệu bài kiểm thử đó có kết luận nhầm rằng một bản lập trình đúng bị lỗi khi chạy trên dữ liệu đã thêm số hạng bậc hai này không? Hãy giải thích việc vượt qua hay trượt một bài kiểm thử như vậy cho bạn biết điều gì khi mô hình không khớp với quy luật sinh dữ liệu.
   :exlabel:`ex_synthetic-regression-data-misspecified`

<!--en:b667324b-->
1. **Sàn mất mát và biến động của nó.** Mục tiếp theo đánh giá một lượt chạy huấn luyện thông qua mất mát kiểm định, tức trung bình của $\frac{1}{2}(\hat{y} - y)^2$ trên 1000 mẫu kiểm định.
    1. Hãy chứng minh rằng mô hình mang bộ tham số thực có mất mát kỳ vọng bằng $\sigma^2/2$ trên một mẫu mới, và không bộ tham số nào khác đạt giá trị nhỏ hơn. Đây chính là mức sàn mà một lượt chạy huấn luyện đúng sẽ hội tụ và đi ngang tại đó.
    1. Với $\epsilon \sim \mathcal{N}(0, \sigma^2)$, ta có $\mathbb{E}[\epsilon^4] = 3\sigma^4$. Hãy tính độ lệch chuẩn của mất mát trên một mẫu $\frac{1}{2}\epsilon^2$, từ đó suy ra sai số chuẩn của mất mát kiểm định tại bộ tham số thực trên $n' = 1{,}000$ mẫu dưới dạng tỷ lệ so với mức sàn.
    1. [code] Hãy kiểm chứng cả hai con số bằng cách đánh giá bộ tham số thực trên nhiều tập kiểm định độc lập. Sau đó dùng kết quả câu (a) để tìm độ lệch tham số nhỏ nhất làm mất mát kỳ vọng tăng thêm đúng một sai số chuẩn của mất mát kiểm định, rồi đem so sánh với ngưỡng sai số tham số $10^{-3}$ ở bài tập trước.
   :exlabel:`ex_synthetic-regression-data-loss-floor`

<!--en:e071e12b-->
[Thảo luận](https://d2l.discourse.group/t/6662)

<!--en:be388e90-->
[Thảo luận](https://d2l.discourse.group/t/6663)

<!--en:6f0f1fa4-->
[Thảo luận](https://d2l.discourse.group/t/6664)

<!--en:b998e753-->
[Thảo luận](https://d2l.discourse.group/t/17975)

<!--en:2ed41750-->
Dữ liệu hồi quy tổng hợp: kiểm chứng bằng tham số thực<br>
**tham số đã biết · bộ sinh Gauss · sàn nhiễu · sai số ước lượng thống kê**

<!--en:ff3e9dca-->
::: {.slide title="Vì sao nên gỡ lỗi mã học máy trên dữ liệu tổng hợp?"}

<!--en:66f66102-->
[Thế tiến thoái lưỡng nan khi gỡ lỗi]{.kicker}

<!--en:f6e6f2c3-->
- **Sự mơ hồ trên dữ liệu thực:** Khi mất mát đi ngang trên dữ liệu thực, liệu do mô hình chọn sai dạng hàm, nhãn bị nhiễu bẩn, hay mã nguồn ẩn chứa lỗi ngầm?

<!--en:54e67ecc-->
- **Tham số thực có kiểm soát:** Sinh dữ liệu $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ với $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ và $\sigma = 0.01$ giúp mô hình tuyến tính cùng mất mát bình phương trở thành tối ưu thống kê ngay từ cách dựng.

<!--en:4d99c362-->
- **Thước đo đạt/trượt định lượng:** Bất kỳ thất bại nào trong việc chạm sàn mất mát $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ hoặc khôi phục $(\mathbf{w}^*, b^*)$ trong phạm vi $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ đều kết tội trực tiếp mã nguồn.

<!--en:d7691e62-->
::: {.slide title="Quá trình sinh dữ liệu có tham số thực"}

<!--en:697851d4-->
[Đặc tả toán học]{.kicker}

<!--en:4dc08b7b-->
- **Tham số thực và tỷ số tín hiệu trên nhiễu cao:** Trọng số $\mathbf{w}^* = (2, -3.4)^\top$, hệ số điều chỉnh $b^* = 4.2$ và độ lệch chuẩn tín hiệu $\sqrt{2^2 + (-3.4)^2} \approx 3.94$ (lớn gấp $400\times$ mức nhiễu $\sigma = 0.01$).

<!--en:e01df669-->
- **Chia tập huấn luyện/kiểm định:** Rút $2{,}000$ mẫu i.i.d. cung cấp $1{,}000$ mẫu huấn luyện để khớp mô hình và $1{,}000$ mẫu kiểm định để đánh giá ngoài mẫu.

<!--en:820c5e2f-->
::: {.slide title="Lập trình bộ sinh dữ liệu tổng hợp"}

<!--en:88a2d6d8-->
[Sinh dữ liệu vector hóa]{.kicker}

<!--en:b4b76810-->
- **Kích thước cột tường minh `(-1, 1)`:** Đổi kích thước `w` về `(d, 1)` bảo đảm `matmul(X, w)` sinh ra cột `(n, 1)` khớp với `eps` cỡ `(n, 1)`, ngăn thảm họa lan truyền thành tổng ngoài `(n, n)`.

<!--en:20fb2ed6-->
::: {.slide title="Tách khóa PRNG tường minh trong JAX" only="jax"}

<!--en:901bc94e-->
[Tính ngẫu nhiên phi trạng thái · JAX]{.kicker}

<!--en:0e314633-->
- **Vì sao phải tách khóa:** Truyền *cùng* một `key` cho cả `X` lẫn `eps` sẽ rút ra các biến ngẫu nhiên chuẩn giống hệt nhau; `jax.random.split` phân nhánh tất định thành hai khóa con độc lập `key1` và `key2`.

<!--en:c17ceb2e-->
::: {.slide title="Kiểm tra các tensor sinh ra và giá trị nhiễu thực tế"}

<!--en:0c466f91-->
[Kiểm tra hợp lý trên dữ liệu]{.kicker}

<!--en:f25e1fa3-->
Ta rút $2{,}000$ mẫu và quan sát cặp huấn luyện đầu tiên $(\mathbf{x}^{(1)}, y^{(1)})$ cùng nhiễu thực tế $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$:

<!--en:4c44d0b0-->
Kiểm chứng số học trực tiếp: $2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ khớp với nhãn quan sát $y^{(1)}$ sai khác đúng lượng nhiễu Gauss nhỏ $\epsilon^{(1)}$ cỡ $\sigma = 0.01$.

<!--en:2fbb2298-->
::: {.slide title="Vì sao biểu đồ phân tán biên 2D trông như những dải băng dày"}

<!--en:9914b045-->
[Trực giác hình học]{.kicker}

<!--en:458d70d1-->
Nếu $\sigma = 0.01$ rất nhỏ, vì sao vẽ $y$ theo $x_1$ và $x_2$ lại cho thấy các đám mây thẳng đứng dày vài đơn vị thay vì những đường thẳng sắc nét?

<!--en:149b790b-->
- **Phép chiếu khuyết biến:** Trong không gian 3D $(x_1, x_2, y)$, hầu như toàn bộ $1{,}000$ điểm đều nằm gọn trong khoảng $\pm 0.03$ ($3\sigma$) quanh mặt phẳng nghiêng $y = 2x_1 - 3.4x_2 + 4.2$.

<!--en:7c7cd578-->
- **Phương sai từ đặc trưng không vẽ:** Chiếu lên $(x_2, y)$ gập tọa độ không vẽ $2x_1 \sim \mathcal{N}(0, 4)$ của mỗi điểm vào độ trải dọc ($\textrm{std} = 2.0$), còn chiếu lên $(x_1, y)$ gập thêm $-3.4x_2$ ($\textrm{std} = 3.4$).

<!--en:93b1bc7d-->
Biểu đồ phân tán biên 2D của một hàm đa biến luôn gập biến thiên của các đặc trưng không hiển thị vào độ phân tán theo phương thẳng đứng.

<!--en:7360c17c-->
::: {.slide title="Sàn mất mát bất khả quy của bộ tham số thực"}

<!--en:42df1fda-->
[Mốc chuẩn lý thuyết]{.kicker}

<!--en:5ca1df46-->
- **Sàn nhiễu bất khả quy:** Vì các giá trị nhiễu tương lai $\epsilon \sim \mathcal{N}(0, \sigma^2)$ độc lập với $\mathbf{x}$, *không* bộ dự đoán nào đạt được mất mát kiểm định kỳ vọng thấp hơn $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$.

<!--en:15095610-->
- **Dao động trên mẫu hữu hạn:** Trên $n' = 1{,}000$ mẫu kiểm định, trung bình mẫu của $\frac{1}{2}\epsilon^2$ dao động quanh $5 \times 10^{-5}$ với sai số chuẩn $\sigma^2/\sqrt{2n'} \approx 2.2 \times 10^{-6}$.

<!--en:06a33aae-->
::: {.slide title="Khôi phục I: sai số ước lượng tuyến tính theo nhiễu"}

<!--en:58261667-->
[Phân tích khôi phục thống kê]{.kicker}

<!--en:2eff2f8a-->
- **Triệt tiêu tín hiệu:** Thay $\mathbf{y} = \tilde{\mathbf{X}}\tilde{\mathbf{w}}^* + \boldsymbol{\epsilon}$ vào hệ phương trình chuẩn sẽ khử gọn vector tham số thực $\tilde{\mathbf{w}}^*$.

<!--en:1075f988-->
- **Tính không chệch và giới hạn không nhiễu:** Vì $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$, ước lượng $\hat{\tilde{\mathbf{w}}}$ không chệch ($\mathbb{E}[\hat{\tilde{\mathbf{w}}}] = \tilde{\mathbf{w}}^*$) và khôi phục $\tilde{\mathbf{w}}^*$ tới độ chính xác máy khi $\sigma = 0$.

<!--en:95fa89b9-->
::: {.slide title="Khôi phục II: đặc trưng đẳng hướng làm cho X̃ᵀX̃ ≈ nI"}

<!--en:e1feba22-->
[Luật số lớn trên ma trận Gram]{.kicker}

<!--en:3168b44a-->
- **Tập trung trên đường chéo:** Các phương sai mẫu $\frac{1}{n}\sum_{i=1}^n (x_j^{(i)})^2$ tập trung chặt quanh $\mathbb{E}[x_j^2] = 1$.

<!--en:9d5dac77-->
- **Tách rời ngoài đường chéo:** Các tích chéo mẫu $\frac{1}{n}\sum_{i=1}^n x_j^{(i)} x_k^{(i)}$ tập trung quanh $\mathbb{E}[x_j x_k] = 0$, tách rời ba thành phần sai số tham số.

<!--en:7bea5ef7-->
::: {.slide title="Khôi phục III: mức sàn sai số chuẩn σ/√n"}

<!--en:51037c3f-->
[Giới hạn thống kê]{.kicker}

<!--en:0933f563-->
- **Quy luật căn bậc hai cỡ mẫu:** Muốn giảm sai số ước lượng đi $10\times$ cần số mẫu huấn luyện nhiều gấp $100\times$ ($n = 100{,}000$), trong khi giảm $\sigma$ đi $10\times$ sẽ co sai số xuống $10\times$ ngay lập tức.

<!--en:ba157fba-->
- **Ma trận hiệp phương sai chính xác:** $\operatorname{Cov}(\hat{\tilde{\mathbf{w}}} \mid \tilde{\mathbf{X}}) = \sigma^2 (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$ phình to khi các đặc trưng cộng tuyến.

<!--en:3cc55571-->
::: {.slide title="Kiểm chứng nghiệm tham chiếu bình phương tối thiểu trong mã"}

<!--en:bad5a28e-->
[Mốc chuẩn vàng]{.kicker}

<!--en:a6d08a77-->
Ta giải hệ phương trình chuẩn trên $n = 1{,}000$ mẫu huấn luyện bằng `lstsq` và đối chiếu sai số tham số thực tế với $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$:

<!--en:a571df4e-->
- **Dung sai đạt/trượt:** Mọi bộ tối ưu hóa lặp đã hội tụ trong chương này đều phải rơi vào phạm vi $\sim 10^{-3}$ ($\approx 3\text{ SE}$) quanh $(\mathbf{w}^*, b^*)$.

<!--en:c26d20c4-->
::: {.slide title="Kiểm tra khái niệm: sàn mất mát, cỡ mẫu và hiện tượng cộng tuyến"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:a53f3b8a-->
Hãy dự đoán tác động định lượng của từng thay đổi sau lên bài toán chuẩn tổng hợp:

<!--en:bf23bb97-->
1. **Cỡ mẫu so với nhiễu:** Sai số chuẩn của $\hat{w}_1$ bằng bao nhiêu khi (a) $n = 100, \sigma = 0.01$, và (b) $n = 1{,}000, \sigma = 0.1$?

<!--en:8c48b484-->
2. **Số hạng bậc hai không được mô hình hóa:** Giả sử nhãn thực được sinh bởi $y = 2x_1 - 3.4x_2 + 4.2 + 0.5x_1^2 + \epsilon$ với $x_1, x_2 \sim \mathcal{N}(0, 1)$, và ta khớp mô hình tuyến tính $\hat{y} = w_1 x_1 + w_2 x_2 + b$. Tham số nào sẽ hấp thụ số hạng $0.5x_1^2$ khi $n \to \infty$?

<!--en:628ea3a3-->
3. **Đặc trưng tương quan mạnh:** Nếu $x_2 = 0.99 x_1 + \sqrt{1 - 0.99^2}\,z$, vì sao sai số từng trọng số riêng lẻ $|\hat{w}_j - w_j^*|$ phình lên gấp $\sim 7\times$ trong khi các dự đoán $\hat{\mathbf{w}}^\top\mathbf{x}$ trên điểm kiểm tra mới rút từ cùng phân phối vẫn chính xác?

<!--en:557b98b6-->
**Đáp án:**

<!--en:ca2b99de-->
1. (a) $\sigma / \sqrt{n} = 0.01 / \sqrt{100} = 10^{-3}$; (b) $0.1 / \sqrt{1000} \approx 3.16 \times 10^{-3}$.

<!--en:b068f1be-->
2. Vì $\mathbb{E}[x_1^2] = 1$ và $\mathbb{E}[x_1 \cdot x_1^2] = \mathbb{E}[x_1^3] = 0$, số hạng bậc hai $0.5x_1^2$ trực giao với $x_1$ và $x_2$ nhưng dịch trung bình nhãn lên $+0.5$, nên $\hat{b} \to 4.2 + 0.5 = 4.7$ trong khi $\hat{\mathbf{w}} \to (2, -3.4)^\top$.

<!--en:b38b5dce-->
3. Khi $x_1 \approx x_2$, phương hiệu $x_1 - x_2$ có phương sai rất nhỏ ($1 - \rho = 0.01$) làm phình $\operatorname{Var}(\hat{w}_1 - \hat{w}_2)$, nhưng các điểm kiểm tra mới từ cùng phân phối cũng thỏa $x_1 \approx x_2$ nên chỉ thăm dò tổng được xác định tốt $\hat{w}_1 + \hat{w}_2$.

<!--en:ba43a2dd-->
::: {.slide title="Tóm tắt và các ý chính"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:4f24074f-->
| Đại lượng chuẩn | Công thức / định nghĩa | Giá trị trên ví dụ xuyên suốt | Vai trò chẩn đoán ở các mục sau |

<!--en:c31a22e8-->
| **Bộ sinh dữ liệu** | $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ | $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$, $\sigma = 0.01$ | Bệ thử nghiệm tuyến tính có đáp án thực ($n = 1{,}000$ huấn luyện, $1{,}000$ kiểm định) |

<!--en:e3ccc6b9-->
| **Sàn mất mát bất khả quy** | $\mathbb{E}[L(\mathbf{w}^*, b^*)] = \frac{1}{2}\sigma^2$ | $5 \times 10^{-5}$ (hoặc $\sigma^2 = 10^{-4}$ khi bỏ $\frac{1}{2}$) | Mức đi ngang mục tiêu cho đường cong mất mát huấn luyện và kiểm định |

<!--en:6b9d7afe-->
| **Sai số ước lượng** | $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$ | Bằng không chính xác khi $\sigma = 0$ | Tách biệt sàn nhiễu thống kê khỏi sai số tối ưu hóa |

<!--en:3e6f3f25-->
| **Sai số chuẩn tham số** | $\operatorname{SE}(\hat{w}_j) \approx \sigma / \sqrt{n}$ | $0.01 / \sqrt{1000} \approx 3.2 \times 10^{-4}$ | Thiết lập ngưỡng dung sai đạt/trượt $3\text{ SE} \approx 10^{-3}$ cho trọng số khôi phục |
