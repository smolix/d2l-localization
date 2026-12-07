<!--en:bf55a7a0-->
# Lập trình hồi quy tuyến tính từ đầu

<!--en:6c096796-->
Sau khi đã nắm vững lý thuyết hồi quy tuyến tính (:numref:`sec_linear_regression`) cùng một tập dữ liệu tổng hợp có sẵn tham số thực (:numref:`sec_synthetic-regression-data`), giờ chúng ta đã sẵn sàng đưa cả hai vào mã nguồn. Trong mục này, ta tự tay xây dựng mọi thành phần của luồng huấn luyện từ đầu – gồm khởi tạo tham số, lượt truyền xuôi tuyến tính, hàm mất mát bình phương, vi phân tự động, bộ lặp minibatch và vòng lặp cập nhật SGD – chỉ dựa trên các phép toán số học tensor cơ bản và vi phân tự động. Việc tự viết từng bước sẽ gạt bỏ lớp máy móc ẩn bên dưới để ta thấy rõ dòng chảy của gradient cũng như cách các siêu tham số như tốc độ học định hình sự hội tụ. Khi mọi bộ phận chuyển động đã sáng tỏ, :numref:`sec_oo-design` sẽ tổ chức các thành phần này thành những lớp tái sử dụng (`Module`, `DataModule` và `Trainer`), còn :numref:`sec_linear_concise` diễn đạt lại cùng mô hình đó chỉ trong vài dòng mã bằng các tầng, hàm mất mát và bộ tối ưu hóa tích hợp sẵn của framework.

<!--en:1396cf9a-->
## Mô hình, hàm mất mát và gradient

<!--en:ddf0cb95-->
Ta hãy bắt đầu bằng việc sinh $2{,}000$ mẫu dữ liệu tổng hợp ($1{,}000$ mẫu huấn luyện và $1{,}000$ mẫu kiểm định) với tham số thực $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ và nhiễu $\sigma = 0.01$:

<!--en:4eeafb8a-->
### Tham số

<!--en:0c91ca15-->
Mô hình của chúng ta gồm một vector trọng số $\mathbf{w} \in \mathbb{R}^2$ và một hệ số điều chỉnh vô hướng $b \in \mathbb{R}$. Ta khởi tạo trọng số bằng các giá trị ngẫu nhiên nhỏ rút từ $\mathcal{N}(0, 0.01^2)$ và đặt hệ số điều chỉnh bằng $0$ (đối với hồi quy tuyến tính, xuất phát từ toàn số không cũng hoạt động tốt như vậy – xem Bài tập :exref:`ex_linear-regression-scratch-initialization` – dù việc phá vỡ tính đối xứng bằng trọng số ngẫu nhiên sẽ trở nên thiết yếu một khi ta xếp chồng các tầng ẩn trong :numref:`chap_perceptrons`).

<!--en:18f3ed98-->
Ta bật `requires_grad=True` trên cả hai tensor để bộ máy autograd của PyTorch ghi lại mọi phép toán liên quan tới chúng.

<!--en:b9d0e3cc-->
Ta gọi `attach_grad()` trên cả hai tham số để cấp phát vùng đệm gradient và chỉ dẫn MXNet theo dõi các phép toán bên trong `autograd.record()`.

<!--en:e4c67612-->
Ta bọc cả hai tensor trong `tf.Variable`, đối tượng được `GradientTape` của TensorFlow tự động theo dõi.

<!--en:4e829160-->
Các mảng JAX là những giá trị bất biến; `jax.grad` lấy đạo hàm trực tiếp trên các hàm thuần khiết theo đối số mà không cần thay đổi cờ trạng thái trên mảng.

<!--en:9a7f0043-->
### Lượt truyền xuôi

<!--en:ac1c3252-->
Cho ma trận thiết kế của một minibatch $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$, tham số $\mathbf{w} \in \mathbb{R}^{d \times 1}$ và hệ số điều chỉnh vô hướng $b$, dự đoán tuyến tính $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ chỉ gồm một phép nhân ma trận–vector cộng với phép cộng lan truyền:

<!--en:762f27d1-->
### Hàm mất mát

<!--en:348530b5-->
Tiếp theo, ta lập trình hàm sai số bình phương trung bình $L(\mathbf{w}, b) = \frac{1}{2|\mathcal{B}|}\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$. Ta đổi kích thước `y` thành vector cột `(-1, 1)` để khớp với `y_hat`: nếu một tensor có kích thước `(n, 1)` còn tensor kia có kích thước `(n,)`, phép trừ giữa chúng sẽ âm thầm lan truyền thành ma trận `(n, n)` chứa toàn bộ hiệu từng cặp. Điều khiến lỗi này cực kỳ hiểm hóc là quá trình huấn luyện không hề báo lỗi dừng lại. Trung bình trên toàn bộ $n^2$ bình phương hiệu đạt nhỏ nhất khi mọi dự đoán đều bằng trung bình cộng của nhãn, nên SGD kéo $\mathbf{w}$ về $\mathbf{0}$ và $b$ về $\bar{y}$, làm đường cong mất mát giảm trơn tru xuống bằng một nửa phương sai của nhãn, tức $\frac{1}{2}(2^2 + 3.4^2) \approx 7.8$ trên dữ liệu của ta. Vì vậy, một đường cong mất mát đi xuống là bằng chứng rất yếu cho thấy mã nguồn đã đúng. Ở đoạn sau của mục này, ta sẽ kiểm tra đối chiếu giá trị mất mát với mức lý thuyết nó phải đạt tới, cũng như đối chiếu các tham số học được với giá trị thực.

<!--en:699278a4-->
### Gradient

<!--en:7ced92d2-->
Trước khi giao phó toàn bộ cho vi phân tự động, ta hãy kiểm tra trên một minibatch đơn lẻ gồm 32 mẫu xem vi phân tự động có sinh ra đúng các gradient trùng với công thức giải tích ta đã biến đổi tay trong :numref:`subsec_linear-regression-minibatch-sgd` hay không:

<!--en:a0c1cb57-->
Ta hãy cắt lấy 32 mẫu huấn luyện đầu tiên `(Xb, yb)` và so sánh gradient giải tích với kết quả từ vi phân tự động:

<!--en:be03f928-->
Độ sai lệch lớn nhất theo từng phần tử bằng không (hoặc tối đa $\sim 10^{-7}$, đúng cỡ sai số làm tròn của `float32`), xác nhận rằng autograd tính ra chính xác gradient minibatch như kỳ vọng. Từ đây trở đi, ta để framework tự động lấy đạo hàm cho lượt truyền xuôi và hàm mất mát.

<!--en:d5d9a066-->
## Huấn luyện từ đầu

<!--en:0a21023b-->
### Bước cập nhật

<!--en:03d148cf-->
Ở mỗi bước, ta cập nhật các tham số theo hướng ngược với gradient của chúng, $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta\,(\nabla_{\mathbf{w}} L, \nabla_b L)$, đồng thời lưu ý không ghi bản thân phép cập nhật tham số vào trong đồ thị tính toán.

<!--en:5573628b-->
### Sinh minibatch

<!--en:6b6d15f0-->
Để quét qua tập dữ liệu theo các minibatch ngẫu nhiên cỡ $|\mathcal{B}|$, hàm sinh `minibatches` rút một hoán vị ngẫu nhiên mới của các chỉ số $0, \ldots, n - 1$ vào đầu mỗi epoch và lần lượt trả về các lát cắt kế tiếp có kích thước `batch_size` (Bài tập :exref:`ex_linear-regression-scratch-why-reshuffle`):

<!--en:d3378927-->
Với $1{,}000$ mẫu huấn luyện và `batch_size=32`, một epoch sinh ra $\lceil 1000 / 32 \rceil = 32$ minibatch: $31$ batch đầy gồm $32$ mẫu cộng thêm một batch dư cuối cùng gồm $8$ mẫu. Ta hãy kiểm tra một lượt duyệt qua bộ sinh này và xem chuyện gì xảy ra nếu ta vô tình lặp qua *cùng* đối tượng bộ sinh đó lần thứ hai.

<!--en:99101c97-->
Mỗi cặp `(Xb, yb)` được sinh ra có kích thước `(32, 2)` và `(32, 1)`. Lượt duyệt đầu tiên (một *epoch*) trả về đủ cả $32$ minibatch như dự kiến, trong khi lượt duyệt thứ hai trả về không. Một hàm sinh trong Python chỉ dùng được một lần và sẽ âm thầm cạn kiệt ngay sau khi duyệt hết, đó là lý do vòng lặp huấn luyện phải gọi mới `minibatches(...)` vào đầu mỗi epoch.

<!--en:b53114de-->
### Vòng lặp huấn luyện

<!--en:002ca26c-->
Bây giờ ta lắp ráp vòng lặp huấn luyện hoàn chỉnh trong hàm `train(lr, num_epochs, batch_size)`. Ở mỗi epoch, ta lặp qua `minibatches(X, y, batch_size)`, tính mất mát trên minibatch, lấy đạo hàm theo `w` và `b`, rồi áp dụng bước cập nhật SGD:

<!--en:ce25bb1f-->
Vòng lặp kết thúc bằng bước xóa sạch từng gradient, bởi PyTorch cộng dồn gradient mới vào giá trị đang lưu thay vì ghi đè lên nó (:numref:`sec_autograd`).

<!--en:23eb57f1-->
Hãy lưu ý rằng phần lõi của vòng lặp huấn luyện chỉ dài chừng mười hai dòng mã, và chính bốn bước đó (truyền xuôi $\rightarrow$ mất mát $\rightarrow$ truyền ngược $\rightarrow$ cập nhật tham số, minh họa trong :numref:`fig_linreg_sgd_cycle`) sẽ huấn luyện mọi mạng học sâu trong phần còn lại của cuốn sách.

<!--en:eea94d0a-->
![Một bước cập nhật của SGD theo minibatch. Lượt truyền xuôi tính các dự đoán cho một minibatch, hàm mất mát rút gọn chúng về một con số duy nhất, lượt truyền ngược lấy đạo hàm con số đó theo các tham số, và bước cập nhật dịch chuyển tham số ngược chiều gradient. Chu trình sau đó lặp lại với minibatch kế tiếp.](../img/mdl-linreg-sgd-cycle.svg)

<!--en:c9217201-->
## Kiểm chứng bản lập trình

<!--en:c974d439-->
### Mất mát kỳ vọng

<!--en:8504ecd2-->
Khi huấn luyện thành công, giá trị mất mát phải giảm xuống nhỏ đến mức nào? Ngay cả tại đúng bộ tham số thực $(\mathbf{w}^*, b^*)$, phần dư vẫn bằng nhiễu Gauss $\hat{y}^{(i)} - y^{(i)} = -\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$, nên mất mát kỳ vọng chính là *sàn nhiễu bất khả quy*:

<!--en:bac96f95-->
Ngược lại, tại thời điểm khởi tạo ($\mathbf{w} \approx \mathbf{0}, b = 0$), phần dư là $-y = -(\mathbf{x}^\top\mathbf{w}^* + b^* + \epsilon)$, có kỳ vọng bằng $-b^* = -4.2$ và phương sai bằng $\|\mathbf{w}^*\|_2^2 + \sigma^2 = 2^2 + (-3.4)^2 + 0.01^2 = 15.5601$. Do đó, mất mát khởi tạo kỳ vọng bằng

<!--en:151e1dda-->
Trong suốt quá trình huấn luyện, ta vì thế kỳ vọng mất mát sẽ lao dốc năm bậc độ lớn, từ khoảng $16.6$ xuống tới sàn nhiễu $0.00005$.

<!--en:6b0922c6-->
Cùng phép tính đó cũng dự báo mất mát sẽ giảm *nhanh* tới mức nào. Tại bộ tham số bất kỳ, phần dư là $r = \mathbf{x}^\top(\mathbf{w} - \mathbf{w}^*) + (b - b^*) - \epsilon$. Vì hai đặc trưng là các biến ngẫu nhiên chuẩn tắc độc lập và nhiễu cũng độc lập với cả hai, mọi số hạng chéo đều có kỳ vọng bằng không, dẫn tới

<!--en:7de38882-->
Gradient của mất mát kỳ vọng này theo $(\mathbf{w}, b)$ đơn giản chính là *sai số tham số* $(\mathbf{w} - \mathbf{w}^*, b - b^*)$, nên một bước hạ gradient cỡ $\eta$ sẽ co sai số tham số theo thừa số $1 - \eta$ và co *phần mất mát dư* phía trên sàn nhiễu theo thừa số $(1 - \eta)^2$. Gradient trên minibatch chỉ khớp với gradient kỳ vọng theo nghĩa trung bình, nên công thức này cho quỹ đạo xấp xỉ thay vì đồng nhất thức tuyệt đối. Tại $\eta = 0.03$, một epoch gồm $32$ bước cập nhật minibatch sẽ kéo giảm mất mát dư đi một hệ số xấp xỉ $1 / (1 - 0.03)^{64} \approx 7$.

<!--en:cd477beb-->
### Lượt chạy huấn luyện

<!--en:b042a525-->
Ta hãy chạy hàm `train` trong 10 epoch với tốc độ học $\eta = 0.03$ và kích thước minibatch $|\mathcal{B}| = 32$, đồng thời vẽ mất mát kiểm định sau mỗi epoch trên thang logarit:

<!--en:4c17ff8c-->
Đúng như dự đoán, mất mát kiểm định lao xuống theo một đường thẳng, giảm khoảng $7\times$ sau mỗi epoch trước khi đi ngang sát mức sàn dự báo $5 \times 10^{-5}$ quanh epoch 7 hoặc 8. Ta hãy đối chiếu phần mất mát dư đo được với dự đoán dạng đóng qua từng epoch trong bảy epoch đầu tiên.

<!--en:079d514b-->
Mất mát dư đo được và dự đoán bám rất sát nhau trong những epoch đầu rồi dần tách nhẹ ra, chênh nhau tối đa một hệ số khiêm tốn cỡ 3 hoặc 4 vào epoch 7. Vì sao có độ trôi nhẹ này? Dự đoán lý tưởng hóa của ta giả định ma trận hiệp phương sai mẫu $\mathbf{H} = \frac{1}{n}\sum_i \tilde{\mathbf{x}}^{(i)}(\tilde{\mathbf{x}}^{(i)})^\top$ (xem Bài tập :exref:`ex_linear-regression-scratch-stability`) bằng đúng ma trận đơn vị. Trên mẫu hữu hạn gồm $1{,}000$ điểm, các trị riêng của nó lệch trong khoảng $10\%$ quanh $1$, và qua nhiều epoch những sai lệch nhỏ này tích lũy dần khiến lượt chạy thực nghiệm đi nhanh hơn hoặc chậm hơn đôi chút so với đường lý tưởng. Cả tốc độ suy giảm lẫn sàn nhiễu đều khớp chặt với lý thuyết.

<!--en:4312a4f3-->
### Tham số khôi phục được

<!--en:f9d55cac-->
Vì tập dữ liệu là tổng hợp, ta còn có thể đem bộ $(\mathbf{w}, b)$ học được so sánh trực tiếp với giá trị thực $\mathbf{w}^* = (2, -3.4)^\top$ và $b^* = 4.2$:

<!--en:6ec9bfe6-->
Cả trọng số lẫn hệ số điều chỉnh đều được khôi phục chính xác tới hàng phần nghìn, khớp với mức sàn ước lượng thống kê $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ mà ta từng tìm thấy bằng bộ giải bình phương tối thiểu trong :numref:`sec_synthetic-regression-data`.

<!--en:f319e23f-->
### Tốc độ học

<!--en:0236cbb5-->
Chuyện gì sẽ xảy ra nếu ta chọn tốc độ học không phù hợp? Ta hãy chạy chính vòng lặp 10 epoch đó với bốn mức tốc độ học trải rộng qua ba bậc độ lớn, $\eta \in \{0.003, 0.03, 0.3, 3\}$, và in ra mất mát kiểm định cuối cùng của từng lượt chạy (Bài tập :exref:`ex_linear-regression-scratch-stability`):

<!--en:1ad5d5bb-->
Các kết quả hoàn toàn ăn khớp với lý thuyết. Tại $\eta = 0.003$, sai số chỉ co lại theo hệ số $0.997$ mỗi bước, khiến mất mát sau mười epoch vẫn còn quanh mức $2$ đến $3$ (ngay sát $16.6 \times 0.997^{640} \approx 2.4$). Tại $\eta = 0.3$, mô hình lao thẳng xuống sàn nhiễu ngay trong epoch đầu tiên. Còn tại $\eta = 3$, mỗi bước cập nhật làm sai số tăng gần gấp đôi và đổi dấu liên tục, nhanh chóng tràn số thành `nan`. Hãy ghi nhớ rằng ngưỡng trần ổn định bằng $2$ là hệ quả từ *thang đo dữ liệu* của ta chứ không phải hằng số phổ quát của SGD: nó xuất hiện vì các đặc trưng có phương sai đơn vị. Co giãn một đặc trưng lên $s > 1$ lần sẽ làm độ cong của hàm mất mát dọc theo trọng số tương ứng tăng lên $s^2$ lần và thu hẹp tốc độ học ổn định tối đa xuống còn khoảng $2 / s^2$ – một lý do thực tiễn quan trọng giải thích vì sao ta luôn chuẩn hóa các đặc trưng đầu vào trước khi huấn luyện (:numref:`sec_pandas`).

<!--en:d1b55dc8-->
Tiếp theo, :numref:`sec_oo-design` đóng gói bộ máy huấn luyện vừa xây dựng thành các lớp hướng đối tượng tái sử dụng (`Module`, `DataModule` và `Trainer`), còn :numref:`sec_linear_concise` chỉ ra cách thay thế các tensor, hàm mất mát và hàm cập nhật viết tay bằng những thành phần dựng sẵn của framework.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:b48c5d36-->
Một vòng lặp huấn luyện hoàn chỉnh chỉ cần bốn thành phần cơ sở: lượt truyền xuôi có tham số $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, hàm mất mát vô hướng $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$, vi phân tự động chế độ ngược và bước cập nhật SGD theo minibatch thực thi bên ngoài vùng ghi gradient. Vì bản thân đường cong mất mát đi xuống không chứng minh được mã nguồn sạch lỗi (một lỗi lệch kích thước âm thầm vẫn có thể hạ mất mát về mức nửa phương sai nhãn), ta kiểm chứng định lượng bản lập trình trên dữ liệu tổng hợp: mất mát kiểm định suy giảm theo hàm mũ đúng tốc độ dự báo $(1 - \eta)^{64}$ mỗi epoch xuống sàn nhiễu $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$, đồng thời các tham số học được khớp với $(\mathbf{w}^*, b^*)$ trong phạm vi $O(\sigma/\sqrt{n})$. Xét trên các mức tốc độ học, cỡ bước quá nhỏ bò đi rất chậm, cỡ bước vừa phải nhanh chóng chạm sàn nhiễu, còn cỡ bước vượt quá $2/\mu_{\max}$ sẽ vọt lố qua mặt paraboloid bậc hai và phân kỳ.

<!--en:2294243a-->
## Bài tập

<!--en:b8f90efc-->
1. [code] **Khởi tạo tại các thái cực.** Hàm `init_params` rút các trọng số với độ lệch chuẩn `sigma=0.01`. Hãy dự đoán xem quá trình huấn luyện có chạm tới sàn nhiễu hay không khi các trọng số được khởi tạo bằng đúng không và khi `sigma=1000`. Hãy dùng :eqref:`eq_linreg-scratch-expected-loss` để ước tính trường hợp thứ hai cần thêm bao nhiêu epoch nữa ở tốc độ học 0.03, sau đó kiểm tra lại ước tính của bạn.
   :exlabel:`ex_linear-regression-scratch-initialization`

<!--en:96f68e6e-->
2. [code] **Đạo hàm bậc hai.** Hãy tính tay ma trận Hesse kích thước $3 \times 3$ của hàm mất mát trên minibatch theo $\boldsymbol{\theta} = (\mathbf{w}, b)$ và cho biết ma trận này phụ thuộc vào những đại lượng nào. Sau đó hãy tính lại bằng vi phân tự động thông qua `torch.func.hessian` (:numref:`sec_autograd`) trên một minibatch cố định của dữ liệu tổng hợp, một lần tại thời điểm khởi tạo và một lần sau khi huấn luyện. Hãy so sánh cả hai kết quả với công thức của bạn cũng như với độ cong của :eqref:`eq_linreg-scratch-expected-loss`.

<!--en:dc815248-->
2. [code] **Đạo hàm bậc hai.** Hãy tính tay ma trận Hesse kích thước $3 \times 3$ của hàm mất mát trên minibatch theo $\boldsymbol{\theta} = (\mathbf{w}, b)$ và cho biết ma trận này phụ thuộc vào những đại lượng nào. Sau đó hãy tính lại bằng vi phân tự động thông qua `jax.hessian` (hoặc `jax.jacrev(jax.grad(...))`, :numref:`sec_autograd`) trên một minibatch cố định của dữ liệu tổng hợp, một lần tại thời điểm khởi tạo và một lần sau khi huấn luyện. Hãy so sánh cả hai kết quả với công thức của bạn cũng như với độ cong của :eqref:`eq_linreg-scratch-expected-loss`.

<!--en:aeb9463d-->
2. [code] **Đạo hàm bậc hai.** Hãy tính tay ma trận Hesse kích thước $3 \times 3$ của hàm mất mát trên minibatch theo $\boldsymbol{\theta} = (\mathbf{w}, b)$ và cho biết ma trận này phụ thuộc vào những đại lượng nào. Sau đó hãy tính lại bằng vi phân tự động bằng cách ghi lại gradient bên trong một `tf.GradientTape` bao ngoài rồi gọi `jacobian` (:numref:`sec_autograd`) trên một minibatch cố định của dữ liệu tổng hợp, một lần tại thời điểm khởi tạo và một lần sau khi huấn luyện. Hãy so sánh cả hai kết quả với công thức của bạn cũng như với độ cong của :eqref:`eq_linreg-scratch-expected-loss`.

<!--en:fefd91d7-->
2. [code] **Đạo hàm bậc hai.** Hãy tính tay ma trận Hesse kích thước $3 \times 3$ của hàm mất mát trên minibatch theo $\boldsymbol{\theta} = (\mathbf{w}, b)$ và cho biết ma trận này phụ thuộc vào những đại lượng nào. Vì `autograd` của MXNet hỗ trợ vi phân chế độ ngược bậc nhất (:numref:`sec_autograd`), hãy ghép ba cột của ma trận Hesse bằng sai phân trung tâm của gradient autograd $(\nabla L(\boldsymbol{\theta} + h\mathbf{e}_j) - \nabla L(\boldsymbol{\theta} - h\mathbf{e}_j)) / (2h)$ trên một minibatch cố định của dữ liệu tổng hợp, một lần tại thời điểm khởi tạo và một lần sau khi huấn luyện. Hãy so sánh cả hai kết quả với công thức của bạn cũng như với độ cong của :eqref:`eq_linreg-scratch-expected-loss`.

<!--en:14ab5122-->
1. [code] **Tính ổn định và kích thước minibatch.** ● Mất mát kỳ vọng dự báo rằng các bước cập nhật dọc theo gradient của nó sẽ phân kỳ khi $\eta > 2$. Đặt $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$ là đầu vào đã nối thêm $1$ cho hệ số điều chỉnh.
    1. Với hạ gradient toàn batch, hãy chứng minh rằng mỗi bước cập nhật nhân hiệu số giữa tham số hiện tại và nghiệm bình phương tối thiểu với ma trận $\mathbf{I} - \eta \mathbf{H}$, trong đó $\mathbf{H}$ là trung bình của $\tilde{\mathbf{x}}\tilde{\mathbf{x}}^\top$ trên tập huấn luyện. Hãy tính các trị riêng của $\mathbf{H}$ và dự đoán tốc độ học ổn định lớn nhất.
    1. Hãy huấn luyện với các minibatch gồm 1000, 32 và 1 mẫu, cấp cho mỗi lượt chạy cùng số bước cập nhật, chẳng hạn 320 bước. Ứng với từng kích thước minibatch, hãy tìm tốc độ học lớn nhất trên một lưới giá trị tự chọn sao cho mất mát huấn luyện cuối cùng nhỏ hơn $10^{-3}$.
    1. Hãy chứng minh rằng một bước cập nhật trên một mẫu đơn lẻ sẽ nhân thành phần sai số tham số dọc theo $\tilde{\mathbf{x}}$ với $1 - \eta \|\tilde{\mathbf{x}}\|^2$, rồi dùng $\mathbb{E}\|\tilde{\mathbf{x}}\|^2 = 3$ để giải thích ngưỡng giới hạn bạn tìm được cho minibatch cỡ một mẫu.
   :exlabel:`ex_linear-regression-scratch-stability`

<!--en:74705400-->
1. **Vì sao phải xáo trộn lại.** Hàm `minibatches` rút một thứ tự ngẫu nhiên mới trong mỗi epoch. Hãy giải thích thao tác này bảo toàn tính chất nào của gradient minibatch. Sau đó hãy dựng một thứ tự cố định cho tập huấn luyện, chẳng hạn sắp xếp theo nhãn, mà dưới đó SGD theo minibatch không xáo trộn lại sẽ hành xử khác hẳn, đồng thời mô tả quỹ đạo của $(\mathbf{w}, b)$ bên trong một epoch và qua nhiều epoch.
   :exlabel:`ex_linear-regression-scratch-why-reshuffle`

<!--en:7ff3e9e9-->
1. [code] **Các hàm mất mát bền vững.** ● Hãy thay `squared_loss` bằng sai số tuyệt đối trung bình `d2l.reduce_mean(d2l.abs(y_hat - d2l.reshape(y, (-1, 1))))`.
    1. Hãy huấn luyện trên dữ liệu tổng hợp rồi so sánh các tham số khôi phục được cùng đường cong mất mát với kết quả của mất mát bình phương.
    1. Hãy gán một nhãn huấn luyện thành $y^{(5)} = 10{,}000$ – đúng phép làm nhiễu đã dùng trong :numref:`subsec_linear-regression-loss-function` – rồi huấn luyện với cả hai hàm mất mát. Ghi lại giá trị $b$ sau mỗi bước cập nhật minibatch, vẽ đồ thị giá trị đó theo bước lặp cho cả hai lượt chạy và giải thích quy luật của đường cong mất mát bình phương, bao gồm yếu tố quyết định giá trị hội tụ cuối cùng của nó.
    1. Trên dữ liệu đã bị làm nhiễu đó, hãy thay hàm mất mát bằng trung bình trên minibatch của hàm mất mát Huber

        $$l_\delta(y, y') = \begin{cases}\frac{1}{2}(y-y')^2 & \textrm{ if } |y-y'| \leq \delta \\ \delta \left(|y-y'| - \frac{\delta}{2}\right) & \textrm{ otherwise,}\end{cases}$$

        có phần bậc hai trùng khít với mất mát bình phương trong mục này. Hãy huấn luyện với $\delta \in \{1, 10, 10^2, 10^3, 10^4\}$ và vẽ khoảng cách $|\hat{b} - b^*|$ từ hệ số điều chỉnh học được tới hệ số điều chỉnh sinh dữ liệu $b^* = 4.2$ theo $\delta$ trên hệ trục logarit. Hãy giải thích hình dạng đường cong dựa trên đạo hàm của $l_\delta$ theo $y'$, đồng thời liên hệ kết quả với các đường cong hàm phạt trong :numref:`fig_linreg-loss-menu`.
   :exlabel:`ex_linear-regression-scratch-robust-losses`

<!--en:b47a84f9-->
[Thảo luận](https://d2l.discourse.group/t/42)

<!--en:a5e79d23-->
[Thảo luận](https://d2l.discourse.group/t/43)

<!--en:e66727b4-->
[Thảo luận](https://d2l.discourse.group/t/201)

<!--en:fa843179-->
[Thảo luận](https://d2l.discourse.group/t/17976)

<!--en:87b5f1cc-->
Lập trình hồi quy tuyến tính từ đầu<br>
**tham số tensor · chốt chặn lan truyền · kiểm chứng autograd · vòng lặp SGD theo minibatch · sàn hội tụ**

<!--en:147014b3-->
::: {.slide title="Vì sao đường cong mất mát đi xuống chưa bao giờ chứng minh mã đã đúng"}

<!--en:49269ae8-->
[Hiểm họa gỡ lỗi hệ thống]{.kicker}

<!--en:a3e84709-->
- **Lỗi lan truyền âm thầm:** Trừ một tensor nhãn 1D `y` cỡ `(32,)` khỏi `y_hat` cỡ `(32, 1)` sẽ lan truyền thành ma trận `(32, 32)` chứa toàn bộ $1{,}024$ hiệu từng cặp.

<!--en:f92390c6-->
- **Đường cong mất mát đánh lừa:** Cực tiểu hóa trung bình trên ma trận $32 \times 32$ kéo các dự đoán về $\bar{y}$, làm mất mát giảm trơn tru trong khi $\mathbf{w} \to \mathbf{0}$ thay vì $\mathbf{w}^* = (2, -3.4)^\top$.

<!--en:53c48109-->
- **Kiểm chứng kép:** Luôn kiểm tra cả sàn mất mát kiểm định ($\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$) lẫn độ chính xác khôi phục tham số ($\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$).

<!--en:8eb89377-->
::: {.slide title="Khởi tạo tham số có theo dõi gradient"}

<!--en:019b723c-->
[Thiết lập lập trình từ đầu]{.kicker}

<!--en:5ace2010-->
- **Theo dõi gradient:** Các tham số được khởi tạo sao cho framework có thể lấy đạo hàm của hàm mất mát theo chúng.

<!--en:d824ed01-->
::: {.slide title="Lượt truyền xuôi và bước đổi kích thước phòng thủ trong mất mát bình phương"}

<!--en:ec3910ed-->
[Các hàm cơ sở của mô hình và mất mát]{.kicker}

<!--en:9af2bf17-->
- **Căn chỉnh kích thước phòng thủ:** `squared_loss` gọi `d2l.reshape(y, (-1, 1))` trước khi trừ, bảo đảm thu được vector phần dư `(32, 1)` theo từng phần tử.

<!--en:05ff6b5e-->
::: {.slide title="Kiểm chứng autograd đối chiếu với gradient giải tích"}

<!--en:f07244df-->
[Kiểm tra gradient]{.kicker}

<!--en:7754519d-->
- **Khớp tuyệt đối:** Đối chiếu `autograd` chế độ ngược với $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top\mathbf{r}$ và $\partial_b L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{1}^\top\mathbf{r}$ xác nhận sự trùng khớp tới ngưỡng epsilon máy của `float32` ($\sim 10^{-7}$).

<!--en:4ab5cc17-->
::: {.slide title="Vì sao xáo trộn lại mỗi epoch là điều thiết yếu với SGD"}

<!--en:695c58aa-->
[Bất biến lấy mẫu ngẫu nhiên]{.kicker}

<!--en:35b439d3-->
- **Tính không chệch đòi hỏi lấy mẫu ngẫu nhiên:** Một minibatch lấy mẫu đều thỏa $\mathbb{E}[\nabla L_{\mathcal{B}}] = \nabla L$, với trung bình batch $\bar{y}_{\mathcal{B}} \approx 4.2 \pm 0.7$ đưa $b$ tiến đều lên tới $b^* = 4.2$.

<!--en:4a84ee4c-->
- **Bệnh lý của dữ liệu đã sắp xếp:** Nếu các mẫu được sắp thứ tự theo nhãn, batch 1 chứa toàn bộ 32 nhãn âm nhất ($\bar{y}_{\mathcal{B}} \approx -4.6$), đẩy $b$ đi xuống *ra xa* $4.2$ và khiến tham số dao động chu kỳ dữ dội qua từng epoch.

<!--en:a158ab12-->
::: {.slide title="Hàm sinh minibatch và hiện tượng cạn kiệt sau một lượt"}

<!--en:85923e2b-->
[Cạm bẫy khi lặp dữ liệu]{.kicker}

<!--en:5f2da984-->
- **Cạn kiệt bộ sinh dùng một lần:** Đối tượng generator của Python sẽ cạn ngay sau một lượt duyệt và trả về $0$ batch ở vòng lặp `for` thứ hai; hãy gọi mới `minibatches(...)` bên trong mỗi epoch.

<!--en:ef71ecd5-->
::: {.slide title="Bước cập nhật bốn chặng và vòng lặp huấn luyện mười hai dòng"}

<!--en:d811697c-->
[Vòng lặp từ đầu hoàn chỉnh]{.kicker}

<!--en:e2ea1656-->
- **Chốt chặn autograd:** Phép cập nhật tham số chạy bên ngoài vùng ghi đồ thị gradient và mỗi bước chỉ dùng duy nhất gradient của minibatch hiện tại.

<!--en:55e6850d-->
::: {.slide title="Dự đoán tốc độ hội tụ trước khi chạy mã"}

<!--en:2139f508-->
[Lý thuyết định lượng cho đường cong mất mát]{.kicker}

<!--en:6764b800-->
- **Mất mát dư ban đầu:** Xuất phát gần $(\mathbf{0}, 0)$, mất mát ban đầu là $\frac{1}{2}(2^2 + (-3.4)^2 + 4.2^2) \approx 16.6$, cao hơn sàn nhiễu $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ trên $5$ bậc độ lớn.

<!--en:ea4970a5-->
- **Độ co mỗi epoch ($32$ bước tại $\eta = 0.03$):** Mỗi bước nhân sai số tham số với $(1 - \eta) = 0.97$ và nhân mất mát dư với $0.97^2$, nên một epoch co mất mát dư theo $0.97^{64} \approx 1/7$ (**giảm $7\times$ mỗi epoch**).

<!--en:a7de162c-->
::: {.slide title="Lượt chạy huấn luyện: suy giảm hàm mũ xuống sàn nhiễu"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:b6bfb9ed-->
Chạy `train(lr=0.03)` trong 10 epoch xác nhận cả độ dốc hàm mũ giảm $7\times$ mỗi epoch lẫn đoạn đi ngang tại sàn nhiễu lý thuyết:

<!--en:8e013550-->
Trên đồ thị thang log, sự hội tụ hàm mũ $(1 - \eta)^{64k}$ hiện ra như một đường thẳng dốc xuống suốt 7 epoch đầu tiên cho đến khi mất mát dư giảm xuống dưới sàn nhiễu bất khả quy $\sigma^2/2 = 5 \times 10^{-5}$.

<!--en:2846cf2d-->
::: {.slide title="Kiểm chứng khả năng khôi phục tham số về (2, −3.4) và 4.2"}

<!--en:086ee197-->
[Kiểm tra độ chính xác tham số]{.kicker}

<!--en:84b2d4bf-->
- **Sai số thống kê so với sai số số học:** Trọng số học được khớp với $(\mathbf{w}^*, b^*)$ trong phạm vi $\sim \sigma / \sqrt{n} \approx 3.2 \times 10^{-4}$.

<!--en:b6701c45-->
- **Vì sao chỉ nhìn mất mát không phát hiện được độ lệch $10^{-3}$:** Độ lệch tham số cỡ $5 \times 10^{-4}$ chỉ làm mất mát kiểm định tăng thêm $\sim 4 \times 10^{-7}$ ($<1\%$ của sàn nhiễu $5 \times 10^{-5}$).

<!--en:828fab7c-->
::: {.slide title="Tính ổn định theo tốc độ học: bò chậm so với phân kỳ"}

<!--en:3881afee-->
[Giới hạn cỡ bước]{.kicker}

<!--en:b2122e15-->
- **Biên ổn định ($0 < \eta < 2/\mu_{\max}$):** $\eta = 0.003$ bò rất chậm (mất mát $\approx 2$–$3$); $\eta \in \{0.03, 0.3\}$ chạm sàn $5 \times 10^{-5}$; $\eta = 3 > 2$ nhân sai số với $1 - 3 = -2$ sau mỗi bước và tràn số thành `nan`.

<!--en:bcbe2478-->
::: {.slide title="Kiểm tra khái niệm: gradient, co giãn mất mát và tính ổn định" only="pytorch"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:29e819e3-->
Hãy kiểm tra mức độ nắm vững cơ chế vòng lặp huấn luyện qua ba tình huống sau:

<!--en:5e4cecdf-->
1. **Quên gọi `zero_grad()`:** Nếu bạn bỏ sót `param.grad.zero_()` bên trong vòng lặp huấn luyện, bước thứ $t$ sẽ trừ vector nào khỏi `param` và dãy điểm lặp sẽ hành xử ra sao trên mặt paraboloid bậc hai?

<!--en:eed58c33-->
2. **Mất mát tính tổng so với tính trung bình:** Giả sử hàm mất mát tính *tổng* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$ trên một minibatch cỡ $|\mathcal{B}| = 32$ mà không chia cho $2|\mathcal{B}|$. Tốc độ học $\eta$ nào sẽ tái tạo lại bước cập nhật tự viết của ta tại $\eta_{\textrm{scratch}} = 0.03$?

<!--en:ce98df1a-->
3. **Tính ổn định khi đổi thang đo đặc trưng:** Nếu bạn nhân đặc trưng $x_1$ với $10$ (khiến phương sai của nó thành $100$ thay vì $1$), tốc độ học ổn định tối đa $\eta_{\max}$ sẽ thay đổi như thế nào?

<!--en:557b98b6-->
**Đáp án:**

<!--en:9f78f5fc-->
1. Khi không xóa gradient, bước thứ $t$ trừ đi $\eta \sum_{s=1}^t \mathbf{g}_s$ (tổng tích lũy của mọi gradient trong quá khứ), hoạt động giống như động lượng không chiết khấu nên vọt lố qua điểm cực tiểu và dao động mãi không hội tụ.

<!--en:7e0d5430-->
2. Mất mát tính tổng lớn gấp $2|\mathcal{B}| = 64$ lần mất mát tự viết của ta, nên gradient của nó là $64\mathbf{g}$; ta phải chia tốc độ học cho $64$ xuống còn $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$.

<!--en:0e672b88-->
3. Nhân $x_1$ với $10$ làm trị riêng lớn nhất của ma trận Hesse $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ tăng lên $10^2 = 100$ lần, kéo trần ổn định $\eta_{\max} = 2 / \mu_{\max}$ giảm đi $100\times$ (từ $\approx 2$ xuống $\approx 0.02$).

<!--en:c669f7b8-->
::: {.slide title="Kiểm tra khái niệm: gradient, co giãn mất mát và tính ổn định" except="pytorch"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:96ed735b-->
Hãy kiểm tra mức độ nắm vững cơ chế vòng lặp huấn luyện qua hai tình huống sau:

<!--en:7dea0389-->
1. **Mất mát tính tổng so với tính trung bình:** Giả sử hàm mất mát tính *tổng* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$ trên một minibatch cỡ $|\mathcal{B}| = 32$ mà không chia cho $2|\mathcal{B}|$. Tốc độ học $\eta$ nào sẽ tái tạo lại bước cập nhật tự viết của ta tại $\eta_{\textrm{scratch}} = 0.03$?

<!--en:db60e24c-->
2. **Tính ổn định khi đổi thang đo đặc trưng:** Nếu bạn nhân đặc trưng $x_1$ với $10$ (khiến phương sai của nó thành $100$ thay vì $1$), tốc độ học ổn định tối đa $\eta_{\max}$ sẽ thay đổi như thế nào?

<!--en:557b98b6-2-->
**Đáp án:**

<!--en:d54fb870-->
1. Mất mát tính tổng lớn gấp $2|\mathcal{B}| = 64$ lần mất mát tự viết của ta, nên gradient của nó là $64\mathbf{g}$; ta phải chia tốc độ học cho $64$ xuống còn $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$.

<!--en:0154e750-->
2. Nhân $x_1$ với $10$ làm trị riêng lớn nhất của ma trận Hesse $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ tăng lên $10^2 = 100$ lần, kéo trần ổn định $\eta_{\max} = 2 / \mu_{\max}$ giảm đi $100\times$ (từ $\approx 2$ xuống $\approx 0.02$).

<!--en:ba43a2dd-->
::: {.slide title="Tóm tắt và các ý chính"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:737a3372-->
| Chặng huấn luyện | Phép toán toán học | Chốt chặn hệ thống / lập trình | Kiểm chứng định lượng ($\sigma = 0.01, n = 1000$) |

<!--en:215f3976-->
| **1. Truyền xuôi và mất mát** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, $L_{\mathcal{B}} = \frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | Đổi kích thước `y` về `(-1, 1)` để ngăn lan truyền `(B,) - (B, 1) -> (B, B)` | Mất mát ban đầu $\mathbb{E}[L(\mathbf{0}, 0)] \approx 16.6$ |

<!--en:eda190b3-->
| **2. Lượt truyền ngược** | $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top(\hat{\mathbf{y}} - \mathbf{y})$ | Kiểm chứng `autograd` với công thức tay trên 1 batch | Sai lệch cực đại $\lesssim 10^{-7}$ (epsilon của `float32`) |

<!--en:617925ae-->
| **3. Cập nhật SGD** | $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$ | Chạy cập nhật ngoài băng ghi autograd; chỉ dùng gradient hiện tại | Ổn định khi $0 < \eta < 2/\mu_{\max}$; $\eta=0.03$ giảm mất mát $7\times$/epoch |

<!--en:72b424e3-->
| **4. Xáo trộn lại mỗi epoch** | Hoán vị đều trên $\{0, \ldots, n-1\}$ | Tạo mới bộ sinh ở mỗi epoch để không bị cạn sau epoch 1 | Mất mát chạm sàn tại $\sigma^2/2 = 5 \times 10^{-5}$; $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$ |

<!--en:c7efc539-->
**Tiếp theo (thiết kế hướng đối tượng và lập trình súc tích):** Trước hết ta đóng gói vòng lặp thuần này vào các lớp tái sử dụng `Module`, `DataModule` và `Trainer` (`LinearRegressionScratch`), sau đó thay bằng các tầng, hàm mất mát MSE và bộ tối ưu hóa bậc cao của framework (`LinearRegression`).
