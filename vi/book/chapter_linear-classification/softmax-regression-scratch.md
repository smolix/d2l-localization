<!--en:38c9d41c-->
# Lập trình hồi quy softmax

<!--en:263d3f8d-->
Giống như khi chúng ta lập trình hồi quy tuyến tính theo cả hai cách từ đầu và súc tích trong :numref:`chap_regression`, giờ ta sẽ xây dựng hồi quy softmax trên Fashion-MNIST theo cả hai cách. Ta bắt đầu từ các tensor thô – tự lập trình hàm softmax theo từng hàng, hàm mất mát entropy chéo vector hóa và các tham số của `SoftmaxRegressionScratch` ($\mathbf{W} \in \mathbb{R}^{784 \times 10}, \mathbf{b} \in \mathbb{R}^{10}$) song hành cùng lớp cơ sở tái sử dụng `Classifier(d2l.Module)` – rồi huấn luyện tới độ chính xác kiểm định khoảng $83\%$ và quan sát những gì mô hình tuyến tính học được thông qua ma trận nhầm lẫn kích thước $10 \times 10$ cùng các khuôn mẫu trọng số kích thước $28 \times 28$. Sau đó, trong :numref:`sec_softmax_concise`, ta thay các tensor thủ công và bước kẹp ngưỡng xác suất bằng một tầng tuyến tính tích hợp sẵn cùng hàm mất mát entropy chéo *log-sum-exp* có dịch mức tính trực tiếp từ logit thô, loại bỏ đồng thời cả lỗi tràn trên lẫn tràn dưới dấu phẩy động.

<!--en:bbc94b68-->
## Hàm softmax

<!--en:a55f96a7-->
### Chuẩn hóa từng hàng

<!--en:22fbe1e5-->
Đối với một minibatch gồm $n$ mẫu, các logit tạo thành ma trận $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ kích thước $n \times q$ (:numref:`subsec_softmax_vectorization`). Hàm softmax chuẩn hóa độc lập từng hàng:

<!--en:02183d31-->
Trong mã nguồn, ta lấy hàm mũ của `O`, tính tổng dọc theo các cột (`axis=1`) với `keepdims=True` để tổng mỗi hàng giữ nguyên kích thước `(n, 1)`, rồi thực hiện phép chia thông qua cơ chế phát rộng:

<!--en:5578b840-->
Ta hãy kiểm tra nhanh hàm `softmax` trên hai hàng: bộ logit mèo/gà/chó $(1.0, 2.2, 0.3)$ từ :numref:`sec_softmax` và một hàng gồm ba số không giống hệt nhau.

<!--en:2156f2af-->
### Tràn trên

<!--en:eefbb4e0-->
Vì sao bạn không bao giờ nên triển khai công thức `softmax` ba dòng này trong hệ thống thực tế? Bởi trong biểu diễn dấu phẩy động 32 bit (`float32`), giá trị số đạt trần quanh $3.4 \times 10^{38}$, nên $\exp(o)$ bị tràn trên thành `inf` ngay khi $o > 88.7$. Chỉ cần đưa bộ logit $(1000, 0, 0)$ vào `softmax`, phép chia $\infty / \infty$ sẽ trả về `NaN`, mặc dù phân phối xác suất thực sự đạt $(1, 0, 0)$ tới độ chính xác máy.

<!--en:ce8434c9-->
Như đã chứng minh trong :numref:`sec_softmax`, hàm softmax bất biến khi ta dịch mọi logit trong cùng một hàng đi cùng một hằng số. Trừ đi giá trị cực đại của hàng $o_{\max} = \max_k o_k$ trước khi lấy hàm mũ đảm bảo mọi số mũ $o_j - o_{\max}$ đều thỏa $\leq 0$ (và số lớn nhất bằng $0$), khiến hiện tượng tràn trên không thể xảy ra. Hàm softmax tích hợp sẵn của mọi framework đều tự động áp dụng phép dịch này ở bên trong:

<!--en:6114b4ad-->
Trong lượt chạy lập trình từ đầu trên Fashion-MNIST dưới đây, giá trị điểm ảnh nằm trong đoạn $[0, 1]$ và các trọng số luôn nhỏ, nên `softmax` không bị tràn trên trong quá trình huấn luyện; tuy nhiên, chỉ dịch mức thôi thì các logit rất âm vẫn dễ bị *tràn dưới* ($\exp(-200) = 0.0$ trong kiểu float32, làm $\log 0$ biến thành $-\infty$). Trong :numref:`sec_softmax_concise` bên dưới, ta sẽ loại bỏ vĩnh viễn cả hai nguy cơ này bằng cách gộp hàm softmax và phép lấy logarit trong không gian log.

<!--en:0860e30f-->
## Mất mát và độ chính xác

<!--en:1fa8011d-->
### Hai cách sử dụng logit

<!--en:72aa17fc-->
Trong khi thuật toán hạ gradient tối ưu hóa hàm mất mát entropy chéo trơn, con người lại đánh giá bộ phân loại bằng *độ chính xác* – tỷ lệ mẫu mà lớp có điểm số cao nhất trùng khớp với nhãn thực $y^{(i)}$:

<!--en:c09debcf-->
Cả hai thước đo đều bắt nguồn từ chính cùng một vector logit (:numref:`fig_mdl-clf-loss-accuracy`), và việc theo dõi đồng thời cả hai trong quá trình kiểm định là điều thiết yếu: nếu mô hình trở nên quá tự tin ở một vài mẫu dự đoán sai, mất mát entropy chéo kiểm định của nó có thể tăng lên ngay cả khi độ chính xác kiểm định vẫn đang cải thiện.

<!--en:0a1e3bf9-->
![Quá trình huấn luyện (trên) ánh xạ các logit qua softmax tới hàm mất mát entropy chéo trơn; quá trình đánh giá (dưới) so sánh $\operatorname{argmax}_j o_j$ với nhãn $y$ để tính độ chính xác rời rạc.](../img/mdl-clf-loss-accuracy.svg)

<!--en:396262d2-->
### Lớp `Classifier`

<!--en:be52e686-->
Chúng ta đóng gói hành vi kiểm định hai thước đo này vào `Classifier(d2l.Module)`, lớp cơ sở cho mọi mô hình phân loại trong cuốn sách, bắt đầu bằng phương thức `validation_step` trả về cả `'loss'` và `'acc'` trên từng minibatch kiểm định:

<!--en:43e91e35-->
Tiếp theo, ta gắn `accuracy(self, Y_hat, Y, averaged=True)` vào `Classifier`: phương thức này trải phẳng `Y_hat` thành một hàng điểm số các lớp cho mỗi mẫu, tìm chỉ số lớp dự đoán bằng `argmax` dọc theo `axis=1`, ép kiểu về `Y.dtype`, rồi trả về giá trị trung bình hoặc mặt nạ so sánh bằng kiểu float32 trên từng mẫu `preds == Y`:

<!--en:a6334316-->
Cuối cùng, ta cài đặt SGD theo minibatch thuần túy với tốc độ học `self.lr` làm phương thức `configure_optimizers` mặc định trên `d2l.Module` để mọi bộ phân loại đều kế thừa sẵn một bộ tối ưu hóa hoạt động ngay:

<!--en:12b218dc-->
## Mô hình và hàm mất mát

<!--en:c720f4d1-->
### Tham số và lượt lan truyền xuôi

<!--en:d97dc202-->
Trải phẳng mỗi ảnh Fashion-MNIST kích thước $28 \times 28$ cho ra $d = 784$ đặc trưng đầu vào cho $q = 10$ lớp, do đó `SoftmaxRegressionScratch` cấp phát $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ (khởi tạo từ $\mathcal{N}(0, 0.01^2)$) và $\mathbf{b} \in \mathbb{R}^{10}$ (khởi tạo bằng $0$), tổng cộng $7{,}850$ tham số. Hãy lưu ý một phép kiểm tra hợp lý nhanh: các trọng số khởi tạo gần bằng không sinh ra các logit gần bằng không, nên mô hình chưa huấn luyện bắt đầu sát với dự đoán đều ($\hat{y}_j \approx 0.1$) cùng mức mất mát entropy chéo ban đầu xấp xỉ $-\log(0.1) = \log 10 \approx 2.30$:

<!--en:b15da458-->
Trong `forward(self, X)`, ta trải phẳng mỗi ảnh trong minibatch thành một vector hàng có độ dài `self.num_inputs` ($784$) bằng `d2l.reshape(X, (-1, self.num_inputs))` và đưa các logit affine $\mathbf{X}\mathbf{W} + \mathbf{b}$ đi qua hàm `softmax`:

<!--en:1b7fdcec-->
### Hàm mất mát entropy chéo

<!--en:85097c8c-->
Hãy nhớ lại từ :numref:`subsec_softmax-regression-loss-func` rằng $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y$. Thay vì tạo tường minh các ma trận one-hot rồi tính tích vô hướng, ta trích xuất xác suất của đúng lớp thật $\hat{y}^{(i)}_{y^{(i)}}$ cho mọi hàng $i$ chỉ bằng một bước truy xuất chỉ số vector hóa:

<!--en:a7aa456e-->
TensorFlow trích xuất các phần tử này bằng `tf.gather(y_hat, y, batch_dims=1)`.

<!--en:04c0a6ba-->
Thao tác đó trích ra 0.1 cho mẫu thứ nhất và 0.5 cho mẫu thứ hai. Gói bước này vào hàm `cross_entropy`, ta lấy trung bình các giá trị đối logarit trên toàn minibatch. Hãy lưu ý bước kẹp ngưỡng phòng thủ tại $10^{-12}$ trước khi lấy logarit: nó ngăn xác suất bị tràn dưới về không biến thành $-\infty$, giới hạn trần mất mát trên từng mẫu ở mức $27.6$, dù việc kẹp ngưỡng cũng triệt tiêu gradient về không bất cứ khi nào chạm ngưỡng. Ở đoạn sau của mục này (:numref:`sec_softmax_concise`), ta sẽ thay giải pháp tình thế này bằng một hàm mất mát gộp tính trực tiếp từ các logit.

<!--en:7f00ae20-->
Phép tính đó cho giá trị trung bình của $-\log 0.1 \approx 2.30$ và $-\log 0.5 \approx 0.69$, tức khoảng 1.50. Ta hãy gắn hàm này làm phương thức `loss` của mô hình:

<!--en:e1f67b84-->
## Huấn luyện và đánh giá

<!--en:cd477beb-->
### Lượt chạy huấn luyện

<!--en:d339a89c-->
Ta hãy huấn luyện `SoftmaxRegressionScratch` trên Fashion-MNIST trong $10$ epoch với kích thước minibatch là $256$ và tốc độ học $\eta = 0.1$:

<!--en:a99437e8-->
Để chấm điểm mô hình đã huấn luyện trên toàn bộ một tập chia dữ liệu bất cứ khi nào cần, ta gắn thêm phương thức trợ giúp `evaluate(self, model, data, train=False)` vào `d2l.Trainer` nhằm gán `self.val_dataloader` với bộ nạp kiểm định hoặc bộ nạp huấn luyện rồi gọi `self.validate()`:

<!--en:aa8e4c77-->
Khi lấy trung bình trên toàn bộ 10 000 ảnh kiểm định, các chỉ số này khớp với những điểm cuối cùng được ghi nhận trong `trainer.history['val_loss'][-1]` và `trainer.history['val_acc'][-1]`.

<!--en:8220a90c-->
Bộ phân loại của chúng ta dự đoán đúng khoảng $83\%$ số ảnh kiểm định; truyền `train=True` sẽ đánh giá chính bộ trọng số đó trên toàn bộ $60{,}000$ ảnh huấn luyện:

<!--en:4e93e02e-->
Sau 10 epoch, độ chính xác kiểm định ổn định quanh mức $83\%$ (dao động $\pm 1\%$ giữa các hạt giống ngẫu nhiên) và độ chính xác huấn luyện nằm quanh mức $84\%$. Khoảng cách khái quát nhỏ bé $1\%$ đó phản ánh dung lượng hạn chế của bộ phân loại tuyến tính: $7{,}850$ tham số không thể ghi nhớ thuộc lòng $60{,}000$ bức ảnh (:numref:`chap_classification_generalization`).

<!--en:0aa5c03e-->
### Các ảnh bị phân loại sai

<!--en:214bf662-->
Để thấy mô hình mắc lỗi *như thế nào*, ta hãy lấy minibatch kiểm định đầu tiên gồm $256$ ảnh và đếm số trường hợp dự đoán sai:

<!--en:9a1203fc-->
Ta hãy hiển thị tám ảnh bị phân loại sai đầu tiên, ghi nhãn thực ở phía trên dự đoán của mô hình (`true → pred`):

<!--en:5d960914-->
### Ma trận nhầm lẫn

<!--en:1db75c21-->
Để tóm tắt quy luật lỗi trên toàn bộ $10{,}000$ ảnh kiểm định, ta kiểm đếm *ma trận nhầm lẫn* $\mathbf{N} \in \mathbb{R}^{q \times q}$ kích thước $10 \times 10$, trong đó các hàng đánh chỉ số lớp dự đoán $\hat{c}^{(m)} = \operatorname{argmax}_j o^{(m)}_j$ còn các cột đánh chỉ số lớp thực $y^{(m)}$:

<!--en:509f2b17-->
(Việc đặt lớp thực ở các cột và lớp dự đoán ở các hàng giúp các xác suất có điều kiện chuẩn hóa theo cột nhân gọn gàng dưới dạng $\boldsymbol{\mu} = \mathbf{C}\mathbf{p}$ khi ta nghiên cứu dịch chuyển nhãn trong :numref:`sec_environment-and-distribution-shift`.) Sử dụng hai ma trận one-hot $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times q}$ cho lớp dự đoán và lớp thực của một minibatch, tích $\mathbf{P}^\top\mathbf{Y}$ cộng dồn toàn bộ $100$ số đếm chỉ bằng một phép nhân ma trận duy nhất trên mỗi minibatch:

<!--en:5771443b-->
Toàn bộ 10 000 ảnh kiểm định đều đã được tính đủ. Vì số đếm thô phụ thuộc vào tần suất xuất hiện của từng lớp, ta chuẩn hóa mỗi cột của $\mathbf{N}$ theo tổng cột để thu được $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$, tức ước lượng thực nghiệm của xác suất có điều kiện $P(\hat{c} = i \mid y = j)$. Mỗi cột cho biết các mẫu thuộc lớp thực $j$ rơi vào những lớp dự đoán nào, trong khi đường chéo chính cho biết tỷ lệ nhận dạng đúng của từng lớp. Ta hãy hiển thị $\mathbf{C}$ dưới dạng bản đồ nhiệt thông qua `d2l.show_heatmaps`.

<!--en:21aabb93-->
Ta cũng hãy in ra năm phần tử ngoài đường chéo lớn nhất để làm nổi bật những cặp nhầm lẫn phổ biến nhất:

<!--en:c5b79671-->
Ma trận nhầm lẫn xác nhận đúng những gì bước quan sát trực quan trong :numref:`sec_fashion_mnist` đã dự báo: quần dài, túi xách và nhóm giày dép được nhận dạng đúng khoảng $\sim 90\%$ hoặc cao hơn, trong khi cả năm cặp nhầm lẫn ngoài đường chéo lớn nhất đều diễn ra giữa bốn loại áo thân trên có ngoại hình tương tự nhau (áo phông, áo len chui đầu, áo khoác và áo sơ mi) – riêng áo sơ mi chỉ được nhận dạng đúng khoảng một nửa số lần hoặc thấp hơn vì đường bao của nó nằm ngay chính giữa ba lớp còn lại.

<!--en:69a4e73d-->
### Các khuôn mẫu học được

<!--en:8aad19ed-->
Vì mỗi logit $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ là tích vô hướng giữa ảnh đã trải phẳng $\mathbf{x}$ và cột thứ $j$ của $\mathbf{W}$, việc đổi kích thước mỗi cột $\mathbf{w}_j$ gồm 784 phần tử trở lại lưới $28 \times 28$ cho phép ta quan sát toàn bộ bộ phân loại như mười *khuôn mẫu* trực quan (màu đỏ ứng với trọng số dương, màu xanh lam ứng với trọng số âm):

<!--en:dc7bfec3-->
Mỗi khuôn mẫu là một bóng hình đường bao dễ nhận biết của món trang phục tương ứng – hãy lưu ý rãnh âm màu xanh lam nằm giữa hai ống quần dài giúp phạt điểm váy liền, cũng như hình dáng thân áo tương tự nhau của bốn loại áo thân trên vốn chỉ khác biệt chủ yếu quanh vùng cổ áo và tay áo. Vì một tầng tuyến tính chỉ có thể lấy một tích vô hướng toàn cục cố định duy nhất cho mỗi lớp, các đặc trưng cục bộ tinh tế như cổ áo hay hàng cúc không thể lấn át phần diện tích đường bao chồng lấn tổng thể; muốn vượt qua ngưỡng $\sim 83\%$ cần đến các tầng ẩn phi tuyến (:numref:`chap_perceptrons`) và các phép tích chập không gian (:numref:`chap_cnn`).

<!--en:d52bb9d8-->
## Lập trình súc tích

<!--en:7116af25-->
Bây giờ ta hãy xem các framework học sâu đơn giản hóa hồi quy softmax ra sao, đồng thời khắc phục vĩnh viễn nguy cơ tràn trên và tràn dưới của hàm `softmax` ngây thơ cùng hàm `cross_entropy` kẹp ngưỡng trước đó.

<!--en:bd68577a-->
### Định nghĩa mô hình

<!--en:4f999f64-->
Trong `SoftmaxRegression(d2l.Classifier)`, một bước trải phẳng và một tầng kết nối đầy đủ tích hợp sẵn duy nhất với $10$ đầu ra sẽ tính các logit $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ (khởi tạo trọng số theo $\mathcal{N}(0, 0.01^2)$ và hệ số điều chỉnh bằng không để khớp với mô hình cơ sở lập trình từ đầu). Điểm then chốt là **`forward` trả về trực tiếp các logit thô $\mathbf{O}$ mà không áp dụng softmax**:

<!--en:6e3ed5e8-->
### Hàm mất mát entropy chéo ổn định số

<!--en:cf70f535-->
Vì sao `SoftmaxRegression.forward` dừng lại ở các logit thay vì trả về xác suất? Hãy nhớ lại hai hiểm họa dấu phẩy động đi kèm nhau khi tính $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$ trước rồi mới tính $-\log \hat{y}_y$ sau trong kiểu `float32`:

<!--en:3063a6b6-->
1. **Tràn trên:** $\exp(o)$ tràn trên thành `inf` khi $o > 88.7$. Trừ $o_{\max} = \max_k o_k$ khỏi mọi logit sẽ xử lý được tràn trên vì mọi số mũ sau khi dịch $o_k - o_{\max}$ đều thỏa $\leq 0$.

<!--en:313d4476-->
2. **Tràn dưới:** Ngay cả sau khi đã dịch theo $o_{\max}$, bất kỳ lớp nào có logit thấp hơn $o_{\max}$ quá $104$ đơn vị (chẳng hạn lớp thứ hai, tức nhãn 1 trong mã nguồn, của $\mathbf{o} = (0, -200, 0)$) đều khiến $\exp(o_y - o_{\max})$ tràn dưới về đúng `0.0` trong kiểu float32. Khi đó phép lấy $\log(0.0)$ sinh ra `-inf` (hoặc, với mức kẹp `1e-12` ở bản lập trình từ đầu, chặn trần mất mát tại $27.6$ và **triệt tiêu gradient về không**, khiến mô hình không thể học từ một sai lầm đầy tự tin).

<!--en:1dbe5d34-->
Chúng ta tránh được cả tràn trên lẫn tràn dưới bằng cách *không bao giờ tính tường minh các xác suất trung gian*. Kết hợp phép lấy logarit với hàm softmax đã dịch mức bằng biến đổi đại số thông qua *thủ thuật LogSumExp* sẽ biến phép chia thành phép trừ:

<!--en:01c1bb48-->
Vì mọi số mũ sau khi dịch $o_k - o_{\max}$ đều thỏa $\leq 0$ và có ít nhất một số hạng bằng $0$, tổng bên trong logarit luôn nằm trong đoạn $[1, q]$, kéo theo giá trị logarit của nó nằm trong đoạn $[0, \log q]$. Cả hiện tượng tràn trên lẫn $\log 0$ đều không thể xảy ra, và vi phân tự động trả về gradient hữu hạn $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$.

<!--en:30b339cb-->
Mọi framework đều cung cấp sẵn hàm mất mát entropy chéo gộp theo log-sum-exp này. Ta cài đặt nó một lần duy nhất trên `d2l.Classifier.loss` để mọi bộ phân loại trong phần còn lại của cuốn sách đều kế thừa:

<!--en:bb9ae1d6-->
Kiểm thử `SoftmaxRegression.loss` trên các logit cực đoan `O = [[1000.0, 0.0, 0.0], [1000.0, 0.0, 0.0]]` với nhãn thực `y = [0, 1]` xác nhận rằng bản lập trình gộp LogSumExp trả về chính xác giá trị mất mát từng mẫu `[0., 1000.]` mà không hề bị tràn trên hay tràn dưới:

<!--en:10ed2efe-->
(Hãy cảnh giác với một cạm bẫy kinh điển: vì `Classifier.loss` kỳ vọng đầu vào là các logit thô và tự áp dụng log-softmax ở bên trong, việc vô tình đặt thêm một tầng softmax ở cuối `forward` sẽ áp dụng softmax *hai lần*, giam hãm mất mát huấn luyện phía trên một mức sàn dương; xem Bài tập :exref:`ex_softmax-double-softmax` bên dưới.)

<!--en:70d292d9-->
### Huấn luyện

<!--en:bb20c1d8-->
Huấn luyện `SoftmaxRegression` bằng `d2l.Trainer` chỉ mất bốn dòng mã và tái tạo mức độ chính xác kiểm định $\sim 83\%$ với độ ổn định số vững chắc:

<!--en:30ac03ff-->
## Tóm tắt

<!--en:76b3a150-->
Quá trình lập trình hồi quy softmax từ đầu giới thiệu lớp cơ sở tái sử dụng `Classifier`, kết hợp tối ưu hóa mất mát entropy chéo trơn trong lúc huấn luyện với độ chính xác $\operatorname{argmax}$ rời rạc trong lúc kiểm định, đạt độ chính xác kiểm định khoảng $83\%$ trên Fashion-MNIST sau mười epoch. Cộng dồn các tích one-hot $\mathbf{P}^\top\mathbf{Y}$ giúp xây dựng ma trận nhầm lẫn kích thước $10 \times 10$ và chỉ ra rằng lỗi của mô hình tuyến tính tập trung ở bốn loại trang phục thân trên có các khuôn mẫu trọng số kích thước $28 \times 28$ chồng lấn mạnh. Vì tính tách rời `softmax` và `log` sẽ gây tràn trên với các logit dương lớn và tràn dưới thành $\log 0$ với các logit âm lớn, bản lập trình súc tích trả về logit thô từ `forward` và tính hàm mất mát entropy chéo dịch mức theo log-sum-exp $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$, đảm bảo giá trị hữu hạn cùng gradient nguyên vẹn trên mọi bậc độ lớn của logit.

<!--en:2294243a-->
## Bài tập

<!--en:324d790f-->
1. [code] **Entropy chéo từ nhãn one-hot.** Hàm `cross_entropy` trong mục này chọn xác suất của lớp đúng bằng cách truy xuất chỉ số. Hãy lập trình một phiên bản thay thế bám sát định nghĩa $-\sum_j y_j \log \hat{y}_j$ theo đúng nghĩa đen bằng cách chuyển `y` sang ma trận one-hot rồi lấy tích vô hướng theo từng hàng.
    1. Hãy dùng hàm đó làm `loss` của `SoftmaxRegressionScratch` và xác nhận rằng quá trình huấn luyện không thay đổi.
    1. Hãy đo thời gian chạy của cả hai phiên bản trên các ma trận xác suất ngẫu nhiên gồm $256$ hàng và $q \in \{10, 10^3, 10^5\}$ cột, đồng thời nêu quy luật tăng dung lượng bộ nhớ mà mỗi phiên bản cấp phát theo $q$.
    1. Hãy mô tả một bối cảnh mà dạng tích vô hướng áp dụng được nhưng dạng truy xuất chỉ số thì không.

<!--en:ea83e057-->
1. **Từ vựng kích thước lớn.** Giả sử hồi quy softmax dự đoán từ tiếp theo từ một vector đặc trưng có số chiều $d = 1024$. Bộ từ vựng gồm $V = 10^6$ từ và mỗi minibatch chứa $n = 256$ mẫu. Hãy liệt kê các phép toán trong `forward` và `cross_entropy` có chi phí tăng theo $V$. Hãy tính số phép nhân-cộng của tích ma trận, dung lượng bộ nhớ float32 của `W` và dung lượng bộ nhớ float32 của ma trận xác suất kích thước $n \times V$, rồi so sánh từng con số với mô hình Fashion-MNIST trong mục này.

<!--en:58054d8a-->
1. [code] **Khuôn mẫu trọng số và trung bình lớp.** Các khuôn mẫu trọng số là kết quả mà SGD theo minibatch đúc kết được từ những điểm ảnh nó đã quan sát.
    1. Hãy huấn luyện lại `SoftmaxRegressionScratch` với `std=0` sao cho mọi trọng số đều bắt đầu bằng 0 và mọi lớp đều khởi đầu với cùng một giá trị logit. Hãy giải thích vì sao quá trình huấn luyện vẫn hoạt động bình thường, đồng thời so sánh độ chính xác và các khuôn mẫu thu được với kết quả trong bài.
    1. Hãy chứng minh rằng sau một bước cập nhật SGD xuất phát từ trọng số bằng không, cột thứ $j$ của $\mathbf{W}$ tỷ lệ thuận với $\sum_i \big(y^{(i)}_j - \tfrac{1}{10}\big)\, \mathbf{x}^{(i)}$ trên minibatch đầu tiên: tổng các ảnh thuộc lớp $j$ trừ đi một phần mười tổng của toàn bộ các ảnh.
    1. Hãy tính ảnh trung bình của từng lớp trên tập huấn luyện và so sánh nó với khuôn mẫu đã huấn luyện của lớp đó bằng mắt thường và bằng hệ số tương quan giữa các điểm ảnh. Chúng thống nhất ở đâu và khuôn mẫu tách biệt khỏi ảnh trung bình ở đâu? Hãy giải thích vì sao một khuôn mẫu chỉ sao chép đơn thuần trung bình lớp sẽ càng nhầm lẫn các loại áo thân trên nhiều hơn nữa.

<!--en:ab0c8640-->
1. [code] **Softmax kép.** Hàm `loss` của mục này kỳ vọng đầu vào là các logit. Giả sử phương thức `forward` của một mô hình vô tình kết thúc bằng hàm softmax. Khi đó hàm mất mát nhận vào một vector xác suất $\mathbf{p}$ thay cho các logit và tính $-\log \mathrm{softmax}(\mathbf{p})_y$.
    1. Hãy tìm giá trị nhỏ nhất mà hàm mất mát này có thể đạt được trên mọi vector xác suất $\mathbf{p}$ và nhãn $y$ dưới dạng một hàm theo số lớp $q$. Hãy tính giá trị đó khi $q = 10$.
    1. Hãy dùng hàm `softmax` lập trình từ đầu đã định nghĩa ở đoạn trước của mục này (hàm này không nằm trong gói `d2l`). Hãy kế thừa `SoftmaxRegression` sao cho `forward` áp dụng hàm `softmax` này lên các logit. Huấn luyện mô hình với `lr=0.1`, `d2l.FashionMNIST(batch_size=256)` và `d2l.Trainer(max_epochs=10)`. Hãy so sánh mất mát huấn luyện và độ chính xác kiểm định của nó với `SoftmaxRegression`, đồng thời liên hệ giá trị mất mát huấn luyện cuối cùng với con số tính được ở bước trước.
   :exlabel:`ex_softmax-double-softmax`

<!--en:13ec7d45-->
1. [code] **Hàm softplus ổn định số.** Đối với bài toán hai lớp có bộ logit $(x, 0)$, số hạng đầu tiên của hàm mất mát là $\log(1 + e^x)$, tức hàm *softplus* của $x$.
    1. Hãy vẽ đồ thị $\log(1 + e^x)$ và $\max(x, 0)$ trên đoạn $[-5, 5]$. Hãy chứng minh rằng hàm thứ nhất vượt hàm thứ hai tối đa một lượng $\log 2$ tại $x = 0$, và giải thích trong một câu vì sao log-sum-exp được gọi là hàm cực đại trơn.
    1. Hãy chứng minh rằng $\log(1 + e^x) = \max(x, 0) + \log(1 + e^{-|x|})$.
    1. Ở độ chính xác đơn, hãy tính biểu thức ngây thơ `log(1 + exp(x))`, biểu thức viết lại và biểu thức viết lại có thay `log(1 + ...)` bằng `log1p` tại $x \in \{-100, -20, -5, 0, 5, 20, 100\}$. Hãy so sánh từng giá trị với kết quả tham chiếu ở độ chính xác kép, rồi cho biết mỗi phiên bản bị tràn trên ở đâu và mất toàn bộ độ chính xác tương đối ở đâu.
    1. Hãy tính đạo hàm của biểu thức ngây thơ tại $x = -20$ bằng vi phân tự động. Hãy giải thích vì sao đạo hàm vẫn chính xác dù giá trị của biểu thức thì không, và điều này hàm ý gì đối với việc huấn luyện cũng như việc báo cáo giá trị mất mát trên những mẫu đã được phân loại rất tự tin.

<!--en:8da8096a-->
1. [code] **Gradient vẫn được bảo toàn.** Với bộ logit $(0, -200, 0)$ và nhãn thực bằng 1, xác suất softmax đã dịch mức của lớp 1 bị tràn dưới về $0$ trong kiểu float32, khiến hàm mất mát tự lập trình có kẹp ngưỡng `cross_entropy(softmax(O - O_max), y)` chạm sàn `1e-12` và có gradient bằng không theo các logit. Hãy truyền cùng bộ logit và nhãn đó vào hàm `loss` gộp của `SoftmaxRegression` rồi tính gradient theo các logit bằng vi phân tự động. Hãy so sánh kết quả với $\hat{\mathbf{y}} - \mathbf{y}$ trong :numref:`sec_softmax`, và giải thích vì sao hàm mất mát gộp dịch chuyển được logit của lớp 1 trong khi hàm mất mát kẹp ngưỡng thì không.

<!--en:9877c042-->
1. **Định dạng biểu diễn số.** Các định dạng bán chính xác lưu mỗi con số trong 16 bit: FP16 có 5 bit phần mũ và 10 bit phần định trị, BFLOAT16 có 8 và 7 bit, còn FP32 có 8 và 23 bit. Hãy xác định cho từng định dạng giá trị logit $o$ lớn nhất mà tại đó $\exp(o)$ chưa bị tràn trên. Sau đó hãy giải thích vì sao một mạng có logit đạt tới 20 có thể huấn luyện bằng BFLOAT16 nhưng không thể huấn luyện bằng FP16 trừ khi bước softmax được tính ở FP32. Cuối cùng, hãy xét tổng đã dịch mức trong :eqref:`eq_softmax-concise-lse-loss` cho $q = 10^5$ lớp, mỗi số hạng tối đa bằng 1, được cộng dồn ở định dạng FP16: chuyện gì xảy ra một khi tổng tích lũy vượt quá 2048, và phần định trị 10 bit liên quan gì đến hiện tượng đó?

<!--en:ab8a3a37-->
[Thảo luận](https://d2l.discourse.group/t/52)

<!--en:f5f4e50e-->
[Thảo luận](https://d2l.discourse.group/t/53)

<!--en:98b2688b-->
[Thảo luận](https://d2l.discourse.group/t/260)

<!--en:c431dd80-->
[Thảo luận](https://d2l.discourse.group/t/17983)

<!--en:cc4cdb12-->
Lập trình hồi quy softmax: từ đầu đến LogSumExp<br>**softmax theo từng hàng · tràn trên và tràn dưới float32 · lớp cơ sở `Classifier` · ma trận nhầm lẫn · khuôn mẫu trọng số · mất mát gộp LogSumExp**

<!--en:9dcd72b1-->
::: {.slide title="Vì sao softmax và entropy chéo ngây thơ gặp lỗi trong float32"}

<!--en:b1a22a93-->
[Động lực số học và hệ thống]{.kicker}

<!--en:39b1f531-->
Xây dựng hồi quy softmax trên Fashion-MNIST ($d = 784$, $q = 10$, $7{,}850$ tham số) đòi hỏi giải quyết hai bài toán trước mắt:

<!--en:70c80e09-->
- **Tràn trên và tràn dưới float32:** Kiểu `float32` tràn trên thành `inf` khi vượt $\exp(88.7) \approx 3.4 \times 10^{38}$ ($\infty / \infty = \texttt{NaN}$) và tràn dưới về $0.0$ khi thấp hơn $\exp(-104)$ ($-\log 0 = +\infty$).

<!--en:359bbba0-->
- **Trừu tượng hóa mô hình hai thước đo:** Mọi bộ phân loại đều tối ưu hóa entropy chéo trơn khi lan truyền ngược nhưng đồng thời ghi nhận độ chính xác $\operatorname{argmax}$ rời rạc trên các minibatch kiểm định có kích thước thay đổi.

<!--en:3233af30-->
::: {.slide title="Hàm softmax theo từng hàng qua cơ chế phát rộng"}

<!--en:c4146cde-->
[Lập trình softmax từ đầu]{.kicker}

<!--en:482d3673-->
Cho một minibatch các logit $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$, hàm softmax chuẩn hóa độc lập từng hàng:

<!--en:84cf35a8-->
- **Giữ lại trục rút gọn (`keepdims=True`):** Bảo toàn kích thước `(n, 1)` để phép chia phát rộng tổng của mỗi hàng ra khắp $q$ cột.

<!--en:74590981-->
::: {.slide title="Kiểm chứng softmax theo từng hàng trên các logit thử nghiệm"}

<!--en:a7f9a231-->
[Kiểm tra hợp lý]{.kicker}

<!--en:6b6684c4-->
Thử nghiệm `softmax` trên bộ logit mèo/gà/chó $(1.0, 2.2, 0.3)$ từ §{sec_softmax} cùng một hàng gồm ba số không giống hệt nhau xác nhận tính chuẩn hóa theo hàng:

<!--en:d5a1f466-->
- **Kết quả kỳ vọng:** Hàng thứ nhất tái tạo $(0.21, 0.69, 0.10)$, hàng thứ hai cho phân phối đều $(1/3, 1/3, 1/3)$ và tổng mỗi hàng đều bằng $1.0$.

<!--en:a3293581-->
::: {.slide title="Trừ giá trị cực đại của hàng giúp ngăn tràn trên"}

<!--en:eda64bb1-->
[Chốt chặn chống tràn trên]{.kicker}

<!--en:7429e605-->
Trừ đi giá trị cực đại của hàng $o_{\max} = \max_k o_k$ đảm bảo mọi logit sau khi dịch $o_j - o_{\max} \le 0$ (và phần tử lớn nhất bằng $0$):

<!--en:f013f89e-->
- **Vì sao chỉ dịch mức là chưa đủ đối với hàm mất mát:** Trừ $o_{\max}$ khắc phục được lỗi tràn trên của `exp`, nhưng nếu $o_y - o_{\max} < -104$ thì $\exp(o_y - o_{\max})$ vẫn tràn dưới về $0.0$, khiến $-\log \hat{y}_y = +\infty$.

<!--en:dbc6b1c7-->
::: {.slide title="Hai nhánh từ cùng một vector logit: mất mát và độ chính xác"}

<!--en:23393bdc-->
[Thước đo huấn luyện và đánh giá]{.kicker}

<!--en:5e2cafd2-->
Cả huấn luyện lẫn đánh giá đều sử dụng chính cùng một ma trận logit $\mathbf{O} \in \mathbb{R}^{n \times q}$, nhưng rẽ theo hai nhánh khác nhau:

<!--en:5aec2d08-->
- **Nhánh huấn luyện (trên):** Đưa các logit qua hàm softmax để tính hàm mất mát entropy chéo trơn, khả vi $l(\mathbf{y}, \hat{\mathbf{y}})$.

<!--en:28dc4eb9-->
- **Nhánh đánh giá (dưới):** Lấy trực tiếp $\operatorname{argmax}_j o_j$ để tính **độ chính xác** rời rạc:
  $$\mathrm{accuracy} = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\!\Big(\operatorname*{argmax}_j o^{(i)}_j = y^{(i)}\Big)$$

<!--en:e04b0cb6-->
- **Vì sao phải theo dõi cả hai?** Nếu mô hình trở nên quá tự tin trên một vài mẫu kiểm định khó, mất mát kiểm định có thể tăng lên ngay cả khi độ chính xác kiểm định vẫn đang cải thiện.

<!--en:7787bcde-->
::: {.slide title="Lớp cơ sở Classifier và phép tính độ chính xác vector hóa"}

<!--en:87f9e309-->
[Trừu tượng hóa hướng đối tượng tái sử dụng]{.kicker}

<!--en:90d6a99f-->
Ta đóng gói quy trình kiểm định hai thước đo vào `Classifier(d2l.Module)`, lớp cơ sở cho mọi mạng phân loại trong sách:

<!--en:e291e856-->
- **So sánh an toàn kiểu dữ liệu:** `accuracy` trải phẳng các trục batch về `(-1, q)`, ép kiểu `argmax(axis=1)` sang `Y.dtype` rồi lấy trung bình tensor chỉ báo.

<!--en:04438baf-->
::: {.slide title="Bộ tối ưu hóa SGD theo minibatch mặc định trên Module"}

<!--en:455c6b5d-->
[Cấu hình bộ tối ưu hóa]{.kicker}

<!--en:f0d3ca40-->
Vì hầu hết các mô hình cơ sở đều được huấn luyện bằng hạ gradient ngẫu nhiên theo minibatch với tốc độ học `self.lr`, ta gắn phương thức `configure_optimizers` mặc định trực tiếp vào `d2l.Module`:

<!--en:ac38f672-->
- **Tự động thu thập tham số:** Bộ tối ưu hóa của framework tự động gom toàn bộ các tham số khả học đã đăng ký của mô hình.

<!--en:45abb3b5-->
::: {.slide title="Đăng ký tham số từ đầu và lượt lan truyền xuôi"}

<!--en:03e89cbc-->
[7850 tham số khả học]{.kicker}

<!--en:a4372d3e-->
Trải phẳng một ảnh Fashion-MNIST kích thước $28 \times 28$ cho ra $d = 784$ đặc trưng cho $q = 10$ lớp trang phục ($\mathbf{W} \in \mathbb{R}^{784 \times 10}$ lấy từ $\mathcal{N}(0, 0.01^2)$, $\mathbf{b} = \mathbf{0} \in \mathbb{R}^{10}$):

<!--en:e7d3b354-->
::: {.slide title="Kích thước tham số và bước kiểm tra mất mát ban đầu"}

<!--en:03e89cbc-2-->
[7850 tham số khả học]{.kicker}

<!--en:a31b3273-->
- **Số lượng tham số:** $784 \times 10$ trọng số cộng với $10$ hệ số điều chỉnh tạo thành $7{,}850$ tham số khả học.

<!--en:e7d97693-->
- **Kiểm tra hợp lý mất mát ban đầu:** Với $\mathbf{W} \approx \mathbf{0}$, ta có $\hat{y}_j \approx 0.1$ và mất mát entropy chéo ban đầu nằm gần $-\log(0.1) = \log 10 \approx 2.30\text{ nats}$.

<!--en:76e49703-->
::: {.slide title="Entropy chéo vector hóa bằng truy xuất chỉ số nguyên"}

<!--en:2d6dbcc5-->
[Truy xuất chỉ số O(n) so với tích one-hot O(nq)]{.kicker}

<!--en:83076378-->
Thay vì tạo ma trận one-hot kích thước $n \times q$, một phép gom theo chỉ số nguyên độ phức tạp $O(n)$ trích xuất trực tiếp $\hat{Y}_{i, y_i}$ của từng hàng:

<!--en:e79e8936-->
::: {.slide title="Truy xuất gom so với one-hot và điểm mù của phép kẹp ngưỡng"}

<!--en:2d6dbcc5-2-->
[Truy xuất chỉ số O(n) so với tích one-hot O(nq)]{.kicker}

<!--en:6b840ec3-->
- **Chi phí tuyến tính:** Phép truy xuất gom chỉ chạm tới $n$ phần tử, trong khi tích vô hướng one-hot phải nhân toàn bộ $nq$ phần tử mà hầu hết đều bằng không.

<!--en:bc400a05-->
- **Vì sao kẹp ngưỡng `1e-12` chỉ là giải pháp tình thế:** Tại mọi nơi $\max(\hat{y}_y, 10^{-12})$ bị kích hoạt, đạo hàm bằng **không**, làm triệt tiêu hoàn toàn gradient ở chính những sai lầm nghiêm trọng nhất.

<!--en:9a1a67b2-->
::: {.slide title="Huấn luyện hồi quy softmax từ đầu"}

<!--en:f3f57318-->
[10 epoch SGD theo minibatch]{.kicker}

<!--en:6f53a8f1-->
Ta huấn luyện `SoftmaxRegressionScratch` trong $10$ epoch trên Fashion-MNIST với kích thước minibatch $n = 256$ và tốc độ học $\eta = 0.1$:

<!--en:c3d95f43-->
- **Hội tụ nhanh:** Độ chính xác kiểm định vượt mốc $75\%$ ngay trong epoch đầu tiên và ổn định gần $83\%$ ở epoch thứ $10$, trong khi mất mát entropy chéo kiểm định giảm từ $\approx 2.30$ xuống $\approx 0.50$ (và mất mát huấn luyện xuống $\approx 0.46$).

<!--en:199f3c27-->
- **Đánh giá trên toàn bộ các tập chia:** Đánh giá trên toàn bộ $10{,}000$ ảnh kiểm định và $60{,}000$ ảnh huấn luyện cho thấy khoảng cách khái quát rất nhỏ $\sim 1\%$:

<!--en:d04d36ab-->
::: {.slide title="Quan sát từng mẫu trang phục bị phân loại sai"}

<!--en:637372a8-->
[Phân tích lỗi định tính]{.kicker}

<!--en:76a05556-->
Trong minibatch kiểm định đầu tiên gồm $256$ ảnh, có khoảng $35$ đến $40$ món trang phục bị phân loại sai. Vẽ ra tám lỗi đầu tiên (`true → predicted`) cho thấy một quy luật trực quan rõ nét:

<!--en:10c68a4f-->
- **Nhầm lẫn do đường bao:** Hầu như mọi sai sót đều hoán đổi hai mẫu áo thân trên (áo sơ mi, áo len chui đầu, áo khoác, áo phông) hoặc hai mẫu giày dép có chung đường viền điểm ảnh tổng thể.

<!--en:060a03f8-->
::: {.slide title="Tích lũy ma trận nhầm lẫn 10 × 10"}

<!--en:01e1b510-->
[Phân rã lỗi định lượng]{.kicker}

<!--en:856e7760-->
Hai ma trận one-hot $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times 10}$ kiểm đếm toàn bộ dự đoán qua phép cộng dồn $\mathbf{N} \mathrel{+}= \mathbf{P}^\top\mathbf{Y}$:

<!--en:97ef660b-->
- **Các cột ứng với lớp thực:** Chuẩn hóa theo cột cho ta $C_{ij} = P(\hat{c} = i \mid y = j)$.

<!--en:8aaea7bf-->
::: {.slide title="Trực quan hóa ma trận nhầm lẫn chuẩn hóa theo cột"}

<!--en:f2094fcd-->
[Nơi mô hình tuyến tính gặp khó khăn]{.kicker}

<!--en:d93253ab-->
Biểu diễn $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$ thành bản đồ nhiệt kích thước $10 \times 10$ chỉ rõ các mẫu của từng hạng mục trang phục thực tế rơi vào đâu:

<!--en:6136ada9-->
- **Các lớp có độ chính xác cao ($\ge 90\%$):** Quần dài (`1`), túi xách (`8`), xăng-đan (`5`), giày thể thao (`7`) và bốt cổ thấp (`9`) có hình dáng đường bao tách biệt cùng các ô sáng rõ trên đường chéo.

<!--en:23041e01-->
- **Điểm nghẽn ở nhóm áo thân trên:** Cả năm cặp nhầm lẫn ngoài đường chéo lớn nhất đều xảy ra giữa **áo phông (`0`), áo len chui đầu (`2`), áo khoác (`4`) và áo sơ mi (`6`)**.

<!--en:49eb8999-->
- **Áo sơ mi chỉ được nhận dạng đúng khoảng một nửa số lần hoặc thấp hơn:** Phần thân áo hình hộp của chúng chồng lấn lên cả ba lớp áo đối thủ.

<!--en:a60ea772-->
::: {.slide title="Trực quan hóa các cột học được của W thành khuôn mẫu"}

<!--en:221e8fef-->
[Những gì bộ phân loại tuyến tính học được]{.kicker}

<!--en:4595b023-->
Vì $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ là tích vô hướng giữa ảnh $\mathbf{x}$ và cột thứ $j$ của $\mathbf{W}$, việc đổi kích thước mỗi cột $\mathbf{w}_j$ gồm 784 phần tử về $28 \times 28$ làm lộ rõ mười **khuôn mẫu** không gian (đỏ $> 0$, xanh lam $< 0$):

<!--en:57df574b-->
**Đối sánh khuôn mẫu toàn cục:** Hãy lưu ý rãnh âm màu xanh lam giữa hai ống quần dài giúp phạt điểm váy liền, cũng như các mảng thân áo màu đỏ gần như y hệt nhau của bốn loại áo thân trên. Vì một tầng tuyến tính chỉ lấy *một tích vô hướng toàn cục duy nhất* cho mỗi lớp, các chi tiết cục bộ ở cổ áo hay hàng cúc không thể bù lại mức độ chồng lấn đường bao tổng thể.

<!--en:d92976b8-->
::: {.slide title="Mô hình súc tích: trả về logit thô"}

<!--en:3dfbbc6e-->
[Lập trình súc tích bằng framework]{.kicker}

<!--en:853462e7-->
Trong `SoftmaxRegression(d2l.Classifier)`, một tầng trải phẳng và một tầng tuyến tính tích hợp sẵn duy nhất thay thế toàn bộ việc quản lý tham số thủ công:

<!--en:0e575c7a-->
::: {.slide title="Vì sao forward dừng lại ở các logit"}

<!--en:3dfbbc6e-2-->
[Lập trình súc tích bằng framework]{.kicker}

<!--en:0d245fc2-->
- **Bất biến then chốt – `forward` trả về logit thô $\mathbf{O}$:** Cả `Classifier.accuracy` ($\operatorname{argmax}_j O_{ij}$) lẫn hàm entropy chéo gộp đều nhận trực tiếp các logit chưa chuẩn hóa. Đặt thêm softmax bên trong `forward` sẽ áp dụng softmax **hai lần**.

<!--en:6991c6d2-->
::: {.slide title="Thủ thuật LogSumExp: gộp softmax và logarit"}

<!--en:5060ac47-->
[Loại bỏ đồng thời tràn trên và tràn dưới]{.kicker}

<!--en:f90b62be-->
Gộp $\mathrm{softmax}(\mathbf{o})_y$ và $-\log(\cdot)$ bằng đại số trong không gian log kết hợp dịch mức theo $o_{\max} = \max_k o_k$:

<!--en:d622d255-->
- **Không thể tràn trên:** Mọi $o_k - o_{\max} \le 0$, nên $\exp(o_k - o_{\max}) \in (0, 1]$.

<!--en:88730011-->
- **Không thể tràn dưới thành $\log(0)$:** Tại $k = \operatorname{argmax} o_k$, ta có $\exp(0) = 1$, giữ tổng luôn nằm trong $[1, q]$ và giá trị log nằm trong $[0, \log q]$ với gradient chính xác $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$.

<!--en:5df1dacc-->
::: {.slide title="Cài đặt entropy chéo gộp trên Classifier"}

<!--en:ea226035-->
[Hàm mất mát trên logit của framework]{.kicker}

<!--en:720ee151-->
Ta cài đặt hàm mất mát entropy chéo gộp LogSumExp của framework lên `d2l.Classifier.loss` và kiểm thử trên bộ logit cực đoan $(1000, 0, 0)$:

<!--en:d08f62de-->
::: {.slide title="Lượt chạy huấn luyện súc tích trên Fashion-MNIST"}

<!--en:fa641af1-->
[Kiểm chứng đầu-cuối]{.kicker}

<!--en:6e151cf8-->
Huấn luyện `SoftmaxRegression` với `d2l.Trainer` chỉ gói gọn trong bốn dòng mã và tái tạo độ chính xác kiểm định $\sim 83\%$ với độ ổn định số tuyệt đối trên mọi bậc độ lớn của logit:

<!--en:dd51eff9-->
- **Quỹ đạo toán học hệt nhau:** Vì trọng số khởi tạo từ $\mathcal{N}(0, 0.01^2)$ và hệ số điều chỉnh bằng $0$, mô hình súc tích đi theo đúng động lực tối ưu hóa của `SoftmaxRegressionScratch`.

<!--en:86e02b8b-->
- **Nền tảng cho các chương từ §{num:chap_perceptrons} đến §{num:chap_rnn}:** Thay tầng tuyến tính đơn lẻ bên trong `self.net` bằng perceptron đa tầng hoặc mạng tích chập không đòi hỏi bất kỳ chỉnh sửa nào đối với `Classifier`, `loss` hay `Trainer`.

<!--en:736e8bb6-->
::: {.slide title="Kiểm tra khái niệm: tràn dưới, softmax kép và mở rộng quy mô"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:b57533e0-->
Hãy kiểm tra mức độ nắm vững của bạn về tính ổn định số và các cạm bẫy khi lập trình:

<!--en:6c7c51ec-->
1. **Logit âm cực đoan:** Hàm `softmax` tự lập trình chưa dịch mức sẽ trả về gì trên $\mathbf{o} = (-1000, -1000, -1000)$ ở kiểu `float32`, và công thức có dịch mức sẽ trả về gì?

<!--en:fd9b1fd9-->
2. **Lỗi softmax kép:** Giả sử người lập trình vô tình đặt `softmax` ở cuối `forward` trước khi truyền đầu ra vào hàm mất mát entropy chéo của framework. Với $q = 10$ lớp, giá trị mất mát thấp nhất mà mô hình có thể đạt tới là bao nhiêu, ngay cả khi nó dự đoán một vector one-hot tất định $\mathbf{p} = (1, 0, \ldots, 0)$?

<!--en:bb7ab0bf-->
3. **Mở rộng quy mô từ vựng:** Trong một mô hình ngôn ngữ có kích thước ẩn $d = 1024$, kích thước batch $n = 256$ và từ vựng $q = 10^6$ token, ma trận trọng số đầu ra $\mathbf{W} \in \mathbb{R}^{d \times q}$ cùng ma trận logit $\mathbf{O} \in \mathbb{R}^{n \times q}$ chiếm bao nhiêu bộ nhớ `float32`?

<!--en:4520b9d0-->
**Đáp án:** **(1)** Khi chưa dịch mức: $\exp(-1000) = 0.0$ ở cả ba vị trí, dẫn đến $0.0 / 0.0 = \texttt{NaN}$; khi dịch theo $o_{\max} = -1000$: $\mathrm{softmax}(0, 0, 0) = (1/3, 1/3, 1/3)$. **(2)** Đưa $\mathbf{p} = (1, 0, \ldots, 0)$ vào $-\log\mathrm{softmax}(\mathbf{p})_1$ cho $-\log(e^1 / (e^1 + 9e^0)) = \log(e + 9) - 1 \approx 1.46\text{ nats}$, giam mất mát huấn luyện phía trên mốc $1.46$. **(3)** Ma trận $\mathbf{W}$ chiếm $1024 \times 10^6 \times 4\text{ B} \approx 4.10\text{ GB}$, còn một batch logit $\mathbf{O}$ chiếm $256 \times 10^6 \times 4\text{ B} \approx 1.02\text{ GB}$.

<!--en:22841c4a-->
::: {.slide title="Tóm tắt: hồi quy softmax lập trình từ đầu và lập trình súc tích"}

<!--en:27de615d-->
[Tóm tắt mục]{.kicker}

<!--en:2b5426fe-->
| Thành phần | Lập trình từ đầu | Lập trình súc tích bằng framework |

<!--en:9a3d2473-->
| **Tham số** | Khai báo thủ công $\mathbf{W} \in \mathbb{R}^{784\times 10},\; \mathbf{b} \in \mathbb{R}^{10}$ ($7{,}850$ tham số) | Tầng tuyến tính tích hợp sẵn với $10$ đầu ra |

<!--en:1539197a-->
| **Đầu ra truyền xuôi** | Ma trận xác suất $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{X}\mathbf{W}+\mathbf{b})$ | Ma trận logit thô $\mathbf{O} = \mathbf{X}\mathbf{W}+\mathbf{b}$ (không qua softmax) |

<!--en:bcf416da-->
| **Mất mát entropy chéo** | $-\log \max(\hat{Y}_{i, y_i}, 10^{-12})$ (truy xuất chỉ số kèm kẹp ngưỡng) | Gộp LogSumExp: $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$ |

<!--en:6ab12091-->
| **Độ ổn định số** | Tràn trên khi $o > 88.7$; kẹp ngưỡng làm triệt tiêu gradient khi tràn dưới | Miễn nhiễm tràn trên và tràn dưới; gradient chính xác $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$ |

<!--en:ad434712-->
| **Lớp cơ sở `Classifier`** | Ghi nhận `'loss'` và `'acc'` kiểm định; bộ tối ưu SGD mặc định | Mọi bộ phân loại trong toàn sách kế thừa nguyên vẹn |

<!--en:cfa7ed9a-->
| **Chẩn đoán ($83\%$ kiểm định)** | Ma trận nhầm lẫn $10\times 10$ với $\mathbf{N} = \sum \mathbf{P}^\top\mathbf{Y}$ và khuôn mẫu $28\times 28$ | Nhầm lẫn tập trung ở $4$ lớp áo thân trên có đường bao chồng lấn |
