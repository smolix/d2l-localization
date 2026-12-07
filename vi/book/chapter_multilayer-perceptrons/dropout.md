<!--en:61d6eacc-->
# Dropout

<!--en:a0b2a3fa-->
Khi một mạng dư tham số được huấn luyện qua nhiều epoch trên dữ liệu khan hiếm hoặc nhiễu, rốt cuộc nó sẽ ghi nhớ cả những chi tiết ngẫu nhiên của tập huấn luyện lẫn các nhãn bị hỏng (:numref:`sec_generalization_deep`). Trong khi suy giảm trọng số (:numref:`sec_weight_decay`) phạt các trọng số có độ lớn cao và dừng sớm (:numref:`subsec_early_stopping`) ngắt quá trình huấn luyện trước giai đoạn ghi nhớ muộn, thì *dropout* :cite:`Hinton.Srivastava.Krizhevsky.ea.2012,Srivastava.Hinton.Krizhevsky.ea.2014` điều chuẩn mạng bằng cách bơm trực tiếp nhiễu nhân tính vào các tầng ẩn trong lúc huấn luyện: ở mỗi lượt lan truyền xuôi, từng đơn vị ẩn bị xóa độc lập về không với xác suất $p$, buộc mỗi đơn vị phải học các đặc trưng hoạt động đáng tin cậy mà không ỷ lại vào những đơn vị đồng hành cố định nào (*đồng thích nghi*). Khi kiểm tra, dropout được tắt đi và toàn bộ mạng chạy một cách tất định.

<!--en:5efc8186-->
Trong mục này, ta xây dựng công thức che mặt nạ và co giãn lại của dropout nghịch đảo (inverted dropout), lập trình nó từ đầu cũng như theo cách súc tích trong một mạng MLP hai tầng ẩn trên Fashion-MNIST, đồng thời minh họa trên thí nghiệm nhiễu nhãn nặng cách dropout làm chậm sự ghi nhớ và giữ lại được bao nhiêu độ chính xác kiểm định nhờ cơ chế đó.

<!--en:4d7e7e87-->
## Nhiễu trong các tầng ẩn

<!--en:0f0f89be-->
### Che mặt nạ và co giãn lại (dropout nghịch đảo)

<!--en:45a6bf3d-->
Bơm nhiễu ngẫu nhiên vào đầu vào trong lúc huấn luyện sẽ khuyến khích mô hình học các hàm trơn và bền vững trước nhiễu loạn :cite:`Bishop.1995`; thực tế, đối với mô hình tuyến tính $\mathbf{w}^\top\mathbf{x} + b$ dưới sai số bình phương, việc cộng nhiễu độc lập có kỳ vọng bằng không và phương sai $s^2$ vào đầu vào sẽ cộng thêm $s^2\|\mathbf{w}\|_2^2$ vào mất mát kỳ vọng, tức chính là suy giảm trọng số $\ell_2$. Dropout mở rộng nguyên lý bơm nhiễu này sang các tầng ẩn thông qua mặt nạ nhị phân ngẫu nhiên.

<!--en:975cc0ee-->
Đối với một giá trị kích hoạt ẩn $h_j$ và *xác suất dropout* $p \in [0, 1)$, ở mỗi bước huấn luyện ta lấy một mặt nạ Bernoulli độc lập $\xi_j \in \{0, 1\}$ với $P(\xi_j = 0) = p$ và $P(\xi_j = 1) = 1 - p$, rồi thay $h_j$ bằng

<!--en:c01ee068-->
Chia các giá trị kích hoạt còn sống sót cho $1 - p$ ngay trong lúc huấn luyện (*dropout nghịch đảo*) giúp giữ kỳ vọng không chệch:

<!--en:0d43bfcb-->
Vì $\mathbb{E}[h_j'] = h_j$ được bảo toàn suốt quá trình huấn luyện, **tại thời điểm suy luận ta chỉ việc tắt dropout ($h_j' = h_j$) mà không cần co giãn lại trọng số**. (Lưu ý rằng với mô hình hồi quy tuyến tính có dropout ở đầu vào, công thức phương sai $\mathrm{Var}[x_j'] = \frac{p}{1-p}x_j^2$ cộng thêm một lượng phạt ridge thích nghi $\mathbb{E}[(\mathbf{w}^\top\mathbf{x}' + b - y)^2] = (\mathbf{w}^\top\mathbf{x} + b - y)^2 + \frac{p}{1-p}\sum_j x_j^2 w_j^2$ vào mất mát bình phương; trong mạng phi tuyến sâu, vì $\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$, mạng tất định lúc kiểm tra là một xấp xỉ hiệu quả cho tổ hợp gồm $2^h$ mạng con đã tỉa thưa; xem Bài tập :exref:`ex_dropout-monte-carlo-dropout` và :exref:`ex_dropout-geometric-mean`.)

<!--en:50c31334-->
## Lập trình

<!--en:3a469f20-->
### Tầng dropout

<!--en:86fe8cc3-->
Hàm tự viết từ đầu `dropout_layer(X, dropout)` rút một tensor phân phối đều trong $[0, 1)$, giữ lại các phần tử $\geq$ `dropout` và chia cho `1.0 - dropout` (trả về toàn số không khi `dropout == 1`):

<!--en:fef4737c-->
Hãy kiểm thử `dropout_layer` trên một tensor cỡ $2 \times 8$ với các xác suất dropout $0$, $0.5$ và $1$. Ta cũng áp dụng $p = 0.2$ lên một vector gồm một triệu số một để xác nhận rằng trung bình và phương sai thực nghiệm khớp với hai giá trị lý thuyết $1$ và $p/(1 - p) = 0.25$.

<!--en:d4963cb5-->
### Định nghĩa và huấn luyện mô hình từ đầu

<!--en:2d29f689-->
Ta áp dụng dropout lên đầu ra của từng tầng ẩn ngay sau hàm kích hoạt ReLU của nó (:numref:`fig_dropout2`), và *chỉ* bật trong lúc huấn luyện. Dưới đây ta định nghĩa bộ phân loại hai tầng ẩn khởi tạo He `DropoutMLPScratch` ($784 \to 256 \to 256 \to 10$) với hai xác suất dropout riêng rẽ `dropout_1` và `dropout_2`:

<!--en:b5317627-->
![Dropout tắt ngẫu nhiên một tập con các đơn vị ẩn (minh họa $h_2$ và $h_5$) cùng các kết nối đi ra từ chúng ở mỗi bước huấn luyện.](../img/dropout2.svg)

<!--en:0cb00fbd-->
Các tầng kiểm tra `autograd.is_training()`, hàm này chỉ nhận giá trị đúng bên trong ngữ cảnh `autograd.record()`.

<!--en:ae0b4b2d-->
Các tầng kiểm tra `self.training`, cờ này được phương thức `model.eval()` của bộ huấn luyện đặt về `False`.

<!--en:04c950dd-->
Các tầng kiểm tra `self.training`, thuộc tính này được `Module.call` gán theo đối số `training` do Keras truyền vào.

<!--en:ff8410a7-->
Các tầng kiểm tra `self.deterministic`, thuộc tính này được chế độ đánh giá của bộ huấn luyện đặt thành `True`.

<!--en:a63aea76-->
Bây giờ ta khởi tạo `DropoutMLPScratch` với `dropout_1 = 0.2` sau tầng ẩn thứ nhất, `dropout_2 = 0.5` sau tầng ẩn thứ hai và tốc độ học `lr = 0.1` (đóng gói các siêu tham số vào `hparams` để tái sử dụng bên dưới), rồi huấn luyện trong $20$ epoch trên Fashion-MNIST:

<!--en:c0d81a71-->
Hãy để ý rằng trong những epoch đầu tiên, mất mát huấn luyện nằm *cao hơn* mất mát kiểm định vì mất mát huấn luyện được tính khi các mặt nạ dropout nhiễu đang bật, trong khi mất mát kiểm định chạy toàn bộ mạng tất định.

<!--en:41f09a2d-->
### Lập trình súc tích

<!--en:8ff0824f-->
Sử dụng các tầng `Dropout` có sẵn của framework bên trong `Sequential`, ta có thể biểu diễn đúng cùng kiến trúc hai tầng ẩn đó chỉ trong vài dòng mã:

<!--en:47353cd0-->
## Tác động của dropout dưới nhiễu nhãn

<!--en:f05f1e41-->
Trên toàn bộ tập dữ liệu Fashion-MNIST gồm $60{,}000$ ảnh huấn luyện trong 20 epoch, ngay cả mạng MLP không điều chuẩn cũng hầu như chưa quá khớp, nên chưa có nhiều dư địa để dropout thể hiện sức mạnh. Để quan sát cách dropout chống lại sự ghi nhớ nghiêm trọng, ta quay lại bài toán kiểm chuẩn nhãn nhiễu $1{,}000$ ảnh từ :numref:`subsec_early_stopping`, làm hỏng ngẫu nhiên $40\%$ số nhãn huấn luyện qua `d2l.corrupt` ($\sim 36\%$ nhãn sai, đánh chỉ số bằng mặt nạ Boole `wrong = labels != y`):

<!--en:f0109cff-->
Bây giờ ta huấn luyện `DropoutMLP` trong $200$ epoch trên `(X, labels)` với xác suất dropout `p = 0` (không dùng dropout) đối chiếu với `p = 0.5` ở cả hai tầng ẩn, dùng `d2l.Tracker` để ghi lại độ chính xác trên tập con huấn luyện bị hỏng nhãn `X[wrong]` song song với độ chính xác kiểm định trên tập tách riêng `X_val`:

<!--en:ede111f2-->
Hãy quan sát hai quỹ đạo thu được:

<!--en:97b673e3-->
- **Không có dropout ($p = 0$):** Tới epoch 100, mạng MLP đã học thuộc lòng $100\%$ các nhãn huấn luyện bị làm hỏng, kéo độ chính xác kiểm định sụt giảm $\sim 10$ điểm phần trăm so với mức đỉnh ban đầu.

<!--en:47caeb0e-->
- **Có dropout ($p = 0.5$):** Quá trình ghi nhớ nhãn sai chậm hẳn lại. Tại epoch 200, mạng MLP chỉ tái hiện khoảng $70$–$85\%$ số nhãn sai thay vì toàn bộ, và độ chính xác kiểm định trong 10 epoch cuối **cao hơn từ 3 đến 6 điểm phần trăm** so với mạng không điều chuẩn. Tuy vậy, đường cong nhãn sai vẫn còn đang đi lên: dropout trì hoãn thiệt hại chứ không xóa bỏ hoàn toàn, đó là lý do nó thường được kết hợp cùng dừng sớm.

<!--en:51962aae-->
Trong thực tế, dropout phát huy giá trị cao nhất đúng vào lúc số lượng tham số vượt xa kích thước tập dữ liệu và quá trình huấn luyện lặp lại qua nhiều epoch (như ở các bộ phân loại thị giác đầu thập niên 2010 kiểu AlexNet trong :numref:`sec_alexnet`); còn trong tiền huấn luyện mô hình nền tảng chỉ duyệt dữ liệu một lượt hoặc đặt ngay phía trước các tầng chuẩn hóa theo batch (:numref:`sec_batch_norm`, nơi sự phóng đại phương sai lúc huấn luyện theo tỷ lệ $1/(1-p)$ của dropout gây ra lệch phương sai huấn luyện–kiểm tra :cite:`Li.Chen.Hu.ea.2019`), dropout thường được giảm nhỏ hoặc lược bỏ.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:a75b41b0-->
Dropout nghịch đảo xóa độc lập từng giá trị kích hoạt ẩn về không với xác suất $p$ và co giãn các giá trị còn sống sót theo hệ số $1/(1 - p)$ trong lúc huấn luyện. Vì phép co giãn này bảo toàn $\mathbb{E}[h_j'] = h_j$ đồng thời bơm thêm phương sai $\frac{p}{1 - p}h_j^2$, toàn bộ mạng không che mặt nạ có thể chạy tất định lúc kiểm tra mà không cần co giãn lại trọng số. Trên các tập dữ liệu nhỏ hoặc nhiễu có số lượng tham số vượt xa cỡ mẫu, dropout ngăn cản sự đồng thích nghi mong manh giữa các đơn vị ẩn, làm chậm việc ghi nhớ nhãn sai và nâng độ chính xác trên tập tách riêng thêm vài điểm phần trăm. Do tác dụng của nó là trì hoãn chứ không triệt tiêu vĩnh viễn sự ghi nhớ về cuối, dropout hoạt động hiệu quả nhất khi đi kèm với dừng sớm và suy giảm trọng số.

<!--en:2294243a-->
## Bài tập

<!--en:75cbaf74-->
1. [code] **Các xác suất dropout.** Mô hình của mục này tắt các đơn vị với xác suất 0.2 sau tầng ẩn thứ nhất và 0.5 sau tầng ẩn thứ hai.
    1. Hãy huấn luyện mô hình khi hoán đổi hai xác suất này cho nhau, khi đặt cả hai cùng bằng 0.5 và khi đặt cả hai cùng bằng 0.8. Với mỗi lần chạy, hãy báo cáo độ chính xác kiểm định cao nhất. Tầng nào chịu được xác suất dropout cao hơn?
    1. Lớp `Trainer` tính mất mát huấn luyện dùng để vẽ đồ thị trong lúc các mặt nạ đang bật. Sau khi huấn luyện xong, hãy đánh giá mất mát trên tập ảnh huấn luyện khi đã tắt mặt nạ, rồi so sánh độ chênh giữa mất mát huấn luyện và mất mát kiểm định đối với mạng có dùng và không dùng dropout.

<!--en:d9ad732f-->
1. **Dropout và khởi tạo He.** Khởi tạo He trong :numref:`subsec_he_init` chọn phương sai trọng số sao cho trung bình bình phương của các giá trị tiền kích hoạt giữ không đổi từ tầng này sang tầng kế tiếp.
    1. Trong lúc huấn luyện, dropout với xác suất $p$ làm thay đổi trung bình bình phương các giá trị tiền kích hoạt của tầng kế tiếp theo hệ số nào? Hãy tính hệ số đó cho từng tầng trong hai tầng dropout của mô hình ở mục này.
    1. Trong một mạng gồm $K - 1$ tầng ẩn, mỗi tầng đều theo sau bởi dropout với xác suất $p$, hệ số ấy tăng theo $K$ như thế nào? Phép khởi tạo có nên hiệu chỉnh theo hệ số đó không, xét việc mạng chạy không có dropout ở thời điểm kiểm tra? Hãy liên hệ câu trả lời của bạn với sự sai khác giữa huấn luyện và kiểm tra mà dropout gây ra khi đặt trước một tầng chuẩn hóa theo batch.

<!--en:6f5aa4d6-->
1. [code] **Dropout Monte Carlo.** Thay vì tắt dropout lúc kiểm tra, hãy giữ nguyên trạng thái bật trên mô hình `DropoutMLPScratch` đã huấn luyện và chạy $T = 20$ lượt lan truyền xuôi cho mỗi ảnh kiểm định, sau đó lấy trung bình các đầu ra softmax :cite:`Gal.Ghahramani.2016`. Hãy so sánh độ chính xác và mức hiệu chuẩn (trung bình của xác suất softmax lớn nhất đối chiếu với độ chính xác) với kết quả chạy một lượt của mạng đầy đủ. Độ chính xác thay đổi thế nào khi $T$ tăng từ 1 lên 20?
   :exlabel:`ex_dropout-monte-carlo-dropout`

<!--en:db8d98d7-->
1. [code] **Dropout và suy giảm trọng số.** Suy giảm trọng số và dropout cùng điều chuẩn mô hình của mục này nhưng theo hai cơ chế khác nhau. Hãy đo mỗi lần chạy qua độ chính xác kiểm định tốt nhất và qua độ chênh giữa mất mát huấn luyện với mất mát kiểm định, trong đó cả hai mất mát đều được tính khi đã tắt mặt nạ.
    1. Khi đặt cả hai xác suất dropout bằng không, hãy thêm suy giảm trọng số như trong :numref:`sec_weight_decay` với các cường độ $\lambda \in \{10^{-4}, 10^{-3}, 10^{-2}\}$. Hãy so sánh những lần chạy này với các lần chạy có và không có dropout của mục này.
    1. Giữ hai xác suất dropout ở mức 0.2 và 0.5, đồng thời thêm suy giảm trọng số ở cùng các cường độ trên. Tác động của hai phương pháp điều chuẩn cộng gộp tuyến tính, giảm dần hiệu suất biên hay triệt tiêu lẫn nhau?

<!--en:3505f5e8-->
1. **Dropout tại thời điểm kiểm tra.** ● Đặt `dropout_1` bằng không để chỉ riêng tầng ẩn thứ hai bị che mặt nạ, và gọi $\boldsymbol{\xi}$ là biến chạy qua các mặt nạ của tầng đó. Gọi $\mathbf{o}(\boldsymbol{\xi})$ và $\hat{\mathbf{y}}(\boldsymbol{\xi})$ lần lượt là các logit và đầu ra softmax dưới mặt nạ $\boldsymbol{\xi}$ xuất hiện với xác suất $P(\boldsymbol{\xi})$. Hãy chứng minh rằng các logit của mạng đầy đủ bằng $\sum_{\boldsymbol{\xi}} P(\boldsymbol{\xi})\, \mathbf{o}(\boldsymbol{\xi})$. Hãy chứng minh thêm rằng đầu ra softmax của mạng đầy đủ bằng trung bình nhân có trọng số đã chuẩn hóa

    $$\tilde{y}_j = \frac{\prod_{\boldsymbol{\xi}} \hat{y}_j(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}{\sum_k \prod_{\boldsymbol{\xi}} \hat{y}_k(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}.$$

    Hãy giải thích vì sao cả hai đẳng thức trên nói chung đều không còn đúng một khi `dropout_1` khác không.
   :exlabel:`ex_dropout-geometric-mean`

<!--en:f1aa5423-->
[Thảo luận](https://d2l.discourse.group/t/100)

<!--en:0f39d062-->
[Thảo luận](https://d2l.discourse.group/t/101)

<!--en:02567678-->
[Thảo luận](https://d2l.discourse.group/t/261)

<!--en:a723aec0-->
[Thảo luận](https://d2l.discourse.group/t/17987)

<!--en:abfa3783-->
Dropout: điều chuẩn bằng nhiễu nhân tính tại tầng ẩn<br>**đồng thích nghi · dropout nghịch đảo $1/(1-p)$ · ngữ nghĩa huấn luyện so với kiểm tra · làm chậm ghi nhớ nhãn nhiễu**

<!--en:c85aadba-->
::: {.slide title="Vì sao lại bơm nhiễu ngẫu nhiên vào các đơn vị ẩn?"}

<!--en:fe8bdd90-->
[Động lực và hiện tượng đồng thích nghi]{.kicker}

<!--en:17115cf4-->
- **Ba cơ chế điều chuẩn bổ trợ nhau:** Suy giảm trọng số phạt chuẩn trọng số lớn $\|\mathbf{W}\|_{\textrm{F}}^2$; dừng sớm ngắt huấn luyện trước giai đoạn ghi nhớ nhiễu về cuối; **dropout** (Srivastava và cộng sự, 2014) xóa ngẫu nhiên từng đơn vị ẩn về không với xác suất $p$ ở mỗi bước huấn luyện.

<!--en:d367b0d1-->
- **Ngăn chặn đồng thích nghi giữa các đơn vị ẩn:** Khi các đơn vị luôn có mặt cùng nhau, từng nhóm nơ-ron có thể cấu kết để vá víu những lỗi huấn luyện cá biệt. Mặt nạ ngẫu nhiên buộc mỗi đơn vị phải tự trích xuất đặc trưng hữu ích khi đi kèm bất kỳ tập con đối tác ngẫu nhiên nào.

<!--en:a48c14f4-->
::: {.slide title="Khởi động: nhiễu đầu vào tương đương suy giảm trọng số L2"}

<!--en:677b1197-->
[Nhiễu dưới góc nhìn điều chuẩn]{.kicker}

<!--en:a4dc89de-->
- **Sự tương đương của Bishop (1995):** Nhiễu loạn đầu vào bằng nhiễu trung bình không $\boldsymbol{\epsilon}$ có phương sai $s^2$ cho số hạng chéo bằng không ($\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$) và cộng thêm đúng lượng phạt ridge $\ell_2$ bằng $s^2\|\mathbf{w}\|_2^2$.

<!--en:9b65913a-->
- **Từ nhiễu cộng tính sang nhiễu nhân tính:** Dropout mở rộng phép bơm nhiễu thành mặt nạ nhân tính nhị phân trên khắp mọi tầng ẩn.

<!--en:1d5a6fda-->
::: {.slide title="Dropout nghịch đảo: che mặt nạ và co giãn theo 1/(1 − p)"}

<!--en:6f14e397-->
[Công thức toán học]{.kicker}

<!--en:feb83ec5-->
- **Kỳ vọng huấn luyện không chệch ($\mathbb{E}[h_j'] = h_j$):** Chia các đơn vị sống sót cho $1 - p$ trong lúc huấn luyện đảm bảo $\mathbb{E}[h_j'] = p \cdot 0 + (1 - p)\frac{h_j}{1 - p} = h_j$.

<!--en:c8f9ea6a-->
- **Không tốn chi phí phụ trội lúc kiểm tra:** Khi suy luận ta chỉ việc tắt dropout ($h_j' = h_j$) mà không cần co giãn lại bất kỳ trọng số nào.

<!--en:d6d78254-->
::: {.slide title="Phóng đại phương sai dưới dropout nghịch đảo"}

<!--en:e608a2ca-->
[Co giãn mômen bậc hai]{.kicker}

<!--en:79b09a6e-->
- **Cường độ nhiễu nhân tính:** Tại $p = 0.5$, các đơn vị sống sót nhân đôi giá trị ($2\times$) và độ lệch chuẩn bơm vào bằng $100\%$ độ lớn $|h_j|$; tại $p = 0.8$, các đơn vị sống sót nhân lên $5\times$ ($\textrm{std} = 2|h_j|$).

<!--en:3a4d2ed7-->
- **Dịch chuyển mômen bậc hai:** Vì quá trình huấn luyện phóng đại $\mathbb{E}[(h_j')^2]$ lên theo hệ số $\frac{1}{1-p}$, đặt dropout ngay trước BatchNorm sẽ gây lệch phương sai trượt giữa lúc huấn luyện và lúc suy luận.

<!--en:2ab8cadc-->
::: {.slide title="Lượng phạt ridge thích nghi so với sai khác phi tuyến lúc kiểm tra"}

<!--en:9e4ccb43-->
[Tính chính xác tuyến tính so với xấp xỉ trên ReLU]{.kicker}

<!--en:ec10d4d7-->
Mạng tất định lúc kiểm tra ($h_j' = h_j$) liên hệ như thế nào với $2^h$ mạng con ngẫu nhiên được lấy mẫu trong lúc huấn luyện?

<!--en:2c5c5429-->
**1. Lượng phạt ridge thích nghi chính xác trên tầng tuyến tính:**

<!--en:e6075348-->
- Phạt từng bình phương trọng số $w_j^2$ tỷ lệ thuận với năng lượng đặc trưng $x_j^2$ của nó (các đặc trưng xuất hiện thường xuyên được điều chuẩn mạnh hơn).

<!--en:e19a6e3b-->
**2. Độ lệch kỳ vọng phi tuyến ($\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$):**

<!--en:487e66ce-->
| $(h_1', h_2')$ tại $p = 0.5$ | $(0, 0)$ | $(2, 0)$ | $(0, 2)$ | $(2, 2)$ |

<!--en:f2de7e52-->
| Tiền kích hoạt $z = h_1' - h_2'$ | $0$ | $+2$ | $-2$ | $0$ |

<!--en:75365b9c-->
- Trung bình các ReLU đã tỉa thưa bằng $\mathbb{E}[\mathrm{ReLU}(z)] = 0.5$, trong khi mạng kiểm tra tất định cho $\mathrm{ReLU}(\mathbb{E}[z]) = \mathrm{ReLU}(0) = 0$.

<!--en:552dc9c0-->
::: {.slide title="Lập trình dropout nghịch đảo trong ba dòng mã"}

<!--en:e0151bb4-->
[Tầng tự xây dựng từ đầu]{.kicker}

<!--en:9cfc761a-->
Hàm `dropout_layer(X, dropout)` rút các số ngẫu nhiên phân phối đều trong $[0, 1)$, giữ lại những phần tử $\ge p$ và co giãn theo $1 / (1 - p)$:

<!--en:fedcb087-->
::: {.slide title="Vị trí của dropout trong mạng MLP nhiều tầng"}

<!--en:beee0837-->
[Kiến trúc và chuyển đổi chế độ]{.kicker}

<!--en:75453b18-->
Ta chèn dropout ngay sau hàm kích hoạt ReLU của mỗi tầng ẩn, **chỉ bật trong lúc huấn luyện** và bỏ qua trong lúc kiểm định/suy luận:

<!--en:f920b335-->
- **Mạng MLP Fashion-MNIST hai tầng ẩn:** $784 \to 256 \to 256 \to 10$ ($269{,}322$ tham số, khởi tạo He).

<!--en:4ee54bf3-->
- **Lịch dropout theo tầng:** Đặt dropout thấp hơn ở gần đầu vào (`dropout_1 = 0.2`) để giữ tín hiệu đặc trưng thô; đặt dropout mạnh hơn ở tầng sâu (`dropout_2 = 0.5`) nơi nguy cơ đồng thích nghi cao nhất.

<!--en:3d66c908-->
- **Lượt ngược tự động được che mặt nạ:** Vì $h_j' = \frac{\xi_j}{1 - p}h_j$, cơ chế autograd tự động nhân gradient đi qua các đơn vị bị tắt với $0$ và qua các đơn vị sống sót với $\frac{1}{1 - p}$.

<!--en:dc3fb122-->
::: {.slide title="Định nghĩa và huấn luyện DropoutMLPScratch"}

<!--en:f6f46dbb-->
[Mô hình tự xây dựng từ đầu]{.kicker}

<!--en:9676c0e6-->
Trong `DropoutMLPScratch`, ta bọc mỗi lời gọi `dropout_layer` bên dưới cờ chế độ huấn luyện của framework:

<!--en:b32bb124-->
::: {.slide title="Đường cong huấn luyện 20 epoch trên toàn bộ Fashion-MNIST"}

<!--en:0b6411a5-->
[Thực nghiệm chuẩn trên toàn tập dữ liệu]{.kicker}

<!--en:af67f020-->
Huấn luyện `DropoutMLPScratch` trong $20$ epoch trên toàn bộ $60{,}000$ ảnh đạt độ chính xác kiểm định $\sim 87\%$:

<!--en:0523388a-->
- **Vì sao mất mát huấn luyện nằm *cao hơn* mất mát kiểm định ở giai đoạn đầu:** `train_loss` được tính trên các mạng con nhiễu đã tỉa thưa ($p_1 = 0.2, p_2 = 0.5$), trong khi `val_loss` dùng mạng xấp xỉ tổ hợp đầy đủ không nhiễu.

<!--en:a6022661-->
- **Ít quá khớp trên $60{,}000$ ảnh sạch:** Trong $20$ epoch, ngay cả mạng MLP không điều chuẩn cũng hầu như chưa quá khớp trên toàn tập dữ liệu; để thấy sức mạnh thực sự của dropout, tiếp theo ta kiểm thử dưới nhiễu nhãn.

<!--en:5262f50c-->
::: {.slide title="Lập trình súc tích với các tầng Dropout của framework"}

<!--en:05952cca-->
[Giao diện lập trình bậc cao]{.kicker}

<!--en:2d4e70db-->
Các bộ chứa `Sequential` của framework xen kẽ mô-đun `Dropout(p)` ngay sau mỗi `ReLU`, tự động bật tắt mặt nạ giữa hai chế độ `train` và `eval` bên trong `Trainer`:

<!--en:0933aeea-->
::: {.slide title="Chống ghi nhớ dưới mức làm hỏng 40% nhãn"}

<!--en:9c425cb9-->
[Kiểm thử chịu tải dưới nhiễu nhãn]{.kicker}

<!--en:b5b23e5d-->
Trên bài toán kiểm chuẩn $1{,}000$ ảnh với $40\%$ nhãn bị rút lại ngẫu nhiên ($\sim 36\%$ nhãn sai), ta huấn luyện `DropoutMLP` trong $200$ epoch với $p = 0$ so với $p = 0.5$:

<!--en:ec5ac706-->
- **Không dropout ($p = 0$, màu lam):** Học thuộc lòng $100\%$ số nhãn sai ngay tại epoch 100 (`C0--`), kéo độ chính xác kiểm định (`C0-`) tụt khoảng $\sim 10$ điểm từ mức đỉnh sớm.

<!--en:fdefe227-->
- **Có dropout ($p = 0.5$, màu cam):** Làm chậm quá trình ghi nhớ nhãn sai (`C1--`, chỉ tái hiện $70$–$85\%$ tại epoch 200 dù vẫn đang tăng nhẹ) và kết thúc với độ chính xác kiểm định **cao hơn từ 3 đến 6 điểm phần trăm** (`C1-`).

<!--en:0821d58e-->
::: {.slide title="Ba góc nhìn diễn giải bổ trợ nhau về dropout"}

<!--en:2d703e6e-->
[Các góc nhìn lý thuyết]{.kicker}

<!--en:1ef0f1c3-->
- **Điều chuẩn nhiễu thích nghi:** Bơm phương sai nhân tính $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$, phạt các trọng số ứng với đặc trưng năng lượng cao theo tỷ lệ $\propto \frac{p}{1-p}x_j^2 w_j^2$.

<!--en:6901205e-->
- **Chống đồng thích nghi (Hinton và cộng sự):** Mọi cặp đơn vị chỉ cùng xuất hiện với xác suất $(1 - p)^2$ ($25\%$ tại $p = 0.5$), bẻ gãy các liên minh nhiều đơn vị mong manh dùng để học thuộc nhãn nhiễu.

<!--en:0bb787ad-->
- **Tổ hợp mạng con ngầm:** Chia sẻ trọng số trên $2^h$ mạng con tỉa thưa ($2^{512} \approx 10^{154}$ mặt nạ trong mạng MLP 2 tầng của ta).

<!--en:1ed0b0a3-->
::: {.slide title="Khi nào nên dùng dropout và khi nào nên tránh"}

<!--en:57bd6a5d-->
[Hướng dẫn kỹ thuật hiện đại]{.kicker}

<!--en:69ef322e-->
- **Các tầng kết nối đầy đủ trên dữ liệu nhỏ/nhiễu ($p \in [0.2, 0.5]$):** Tỷ số $p/n$ cao qua nhiều epoch tạo nguy cơ đồng thích nghi rất lớn.

<!--en:e85e86fe-->
- **Transformer nhiều epoch ($p \approx 0.1$) so với LLM một epoch ($p = 0.0$):** Tiền huấn luyện duyệt một lượt trên hàng nghìn tỷ token gặp dữ liệu mới ở mọi bước nên sự ghi nhớ lặp theo epoch không thể tích tụ.

<!--en:f5039e95-->
- **Tránh đặt ngay trước BatchNorm ($p = 0.0$):** Sự phóng đại mômen bậc hai theo $\frac{1}{1-p}$ lúc huấn luyện gây lệch phương sai huấn luyện/kiểm tra trong thống kê trượt của BatchNorm (Li và cộng sự, 2019).

<!--en:b7ce1573-->
::: {.slide title="Kiểm tra khái niệm: dropout nghịch đảo, đơn vị đồng hành và phương sai"}

<!--en:ffcb46a8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:79ad73f0-->
Hãy kiểm tra khả năng nắm vững toán học và hành vi hệ thống của dropout:

<!--en:847acf37-->
1. **Dropout cực đoan ($p = 0.8$):** Nếu một đơn vị ẩn có kích hoạt $h_j = 1.0$ và ta áp dụng dropout nghịch đảo với $p = 0.8$, đơn vị còn sống sót nhận giá trị bao nhiêu, đồng thời $\mathbb{E}[h_j']$ và $\mathrm{Var}[h_j']$ bằng bao nhiêu?

<!--en:31170022-->
2. **Xác suất đồng thích nghi theo nhóm:** Trong một tầng ẩn 256 đơn vị với $p = 0.5$, trung bình có bao nhiêu đơn vị sống sót trên mỗi ví dụ, và trong bao nhiêu phần các bước huấn luyện thì ba đơn vị đồng hành cụ thể $(j_1, j_2, j_3)$ *cùng* hoạt động một lúc?

<!--en:f60f0533-->
3. **Quên tắt dropout lúc kiểm tra:** Những triệu chứng nào sẽ xuất hiện nếu bạn vô tình để mô hình ở chế độ huấn luyện trong lúc chạy kiểm định?

<!--en:557b98b6-->
**Đáp án:**

<!--en:fac36778-->
1. **Tại $p = 0.8$:** Các đơn vị sống sót được nhân lên thành $1 / (1 - 0.8) = 5.0$ (xảy ra $20\%$ số lần). Kỳ vọng bằng $\mathbb{E}[h_j'] = 0.2 \times 5.0 = 1.0$, còn phương sai bằng $\mathrm{Var}[h_j'] = \frac{0.8}{0.2}(1.0)^2 = 4.0$ (độ lệch chuẩn $2.0 = 2|h_j|$).

<!--en:a2538629-->
2. **Tỷ lệ đối tác cùng sống sót:** Trung bình có $256 \times 0.5 = 128$ đơn vị sống sót, và một bộ ba $(j_1, j_2, j_3)$ bất kỳ chỉ cùng xuất hiện trong $(1 - 0.5)^3 = 1/8 = 12.5\%$ số bước.

<!--en:de046b62-->
3. **Lỗi lúc kiểm tra:** Dự đoán trên tập kiểm định trở nên bất định giữa các lần gọi và chịu độ chính xác một lượt thấp hơn (trừ phi được lấy trung bình qua $T \ge 20$ lượt chạy Monte Carlo).

<!--en:fdbcfd4c-->
::: {.slide title="Tóm tắt: điều chuẩn bằng dropout"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:f2929934-->
- **Mặt nạ nghịch đảo không chệch:** $h_j' = \frac{\xi_j h_j}{1 - p}$ giữ $\mathbb{E}[h_j'] = h_j$ trong lúc huấn luyện để mạng lúc kiểm tra chạy nguyên bản không cần co giãn ($h_j' = h_j$).

<!--en:dcaa35e8-->
- **Điều chuẩn thích nghi:** Bơm phương sai nhân tính $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$, đóng vai trò như lượng phạt $\ell_2$ có trọng số theo năng lượng trên các tầng tuyến tính.

<!--en:13511773-->
- **Tác động thực nghiệm:** Trên Fashion-MNIST bị làm hỏng $40\%$ nhãn ($n = 1{,}000$), mức $p = 0.5$ làm chậm sự ghi nhớ nhãn sai và nâng độ chính xác kiểm định thêm $3$–$6$ điểm phần trăm.
