<!--en:8e665c76-->
# Khởi tạo tham số

<!--en:5a0276f0-->
Mọi mạng nơ-ron mà ta huấn luyện từ đầu sách tới giờ đều xuất phát từ các trọng số ngẫu nhiên, thường được rút bởi bộ khởi tạo mặc định của framework. Thế nhưng :numref:`sec_numerical_stability` đã chỉ ra điểm xuất phát ấy khắc nghiệt đến nhường nào: chỉ cần mỗi tầng khuếch đại hoặc làm suy giảm các giá trị kích hoạt đi đôi chút, một chồng mạng sâu sẽ nhân dồn hệ số đó lên theo hàm mũ, làm quá trình huấn luyện tê liệt trước cả khi kịp bắt đầu.

<!--en:6ce14970-->
Mục đó cũng đã suy ra liều thuốc giải cho một tầng đơn lẻ: rút các trọng số có độ lệch chuẩn $g/\sqrt{n_\textrm{in}}$, trong đó $n_\textrm{in}$ là bề rộng đầu vào của tầng còn *hệ số khuếch đại* (gain) $g$ bù lại cho hàm kích hoạt đi ngay sau đó: $g = \sqrt{2}$ trước hàm ReLU (khởi tạo He, :numref:`subsec_he_init`) và $g = 1$ cho đầu ra tuyến tính. Dưới quy tắc này, mỗi tầng đều bảo toàn trung bình bình phương của đầu vào.

<!--en:290b36c7-->
Hẳn bạn sẽ nghĩ rằng chỉ cần áp dụng quy tắc trên cho mọi tầng là bài toán khởi tạo được giải quyết triệt để. Đáng ngạc nhiên là không phải vậy. Trong một mạng phần dư, các giá trị kích hoạt vẫn bùng nổ theo độ sâu ngay cả khi từng tầng riêng lẻ đều tuân thủ nghiêm ngặt khởi tạo He. Mỗi khối phần dư cộng đầu ra của phần thân $f$ (:numref:`sec_model_construction`) vào đầu vào của chính nó. Nếu phần thân bảo toàn trung bình bình phương của đầu vào và sinh ra một đầu ra không tương quan với đầu vào, tổng của chúng sẽ có trung bình bình phương *tăng gấp đôi*. Đi qua 32 khối phần dư, độ lệch chuẩn của kích hoạt phình to gấp $2^{16} \approx 65{,}000$ lần trước cả khi thực hiện bất kỳ bước cập nhật gradient nào.

<!--en:9d316d5d-->
Do đó, một phép khởi tạo vững chắc phụ thuộc vào *sơ đồ đấu nối của kiến trúc* chứ không chỉ phụ thuộc vào loại tầng riêng lẻ, và ta cần những cơ chế gọn sạch để áp dụng các quy tắc tùy chỉnh trên toàn bộ cây mô-đun. Nửa đầu của mục này trình bày phần cơ chế thực thi: áp dụng bộ khởi tạo trên toàn cây mô-đun, chặn các giá trị rút mẫu cực đoan bằng phân phối chuẩn cụt, viết bộ khởi tạo tùy chỉnh và chỉnh sửa trọng số tại chỗ. Hãy đọc chậm lại ở nửa sau, nơi ta phân tích sự tăng trưởng phương sai qua các khối phần dư và khắc phục nó bằng cách thu nhỏ tỷ lệ hoặc gán bằng không cho phép chiếu đầu ra của từng khối.

<!--en:d794788b-->
## Áp dụng bộ khởi tạo

<!--en:9f3f4f2a-->
Như đã thấy trong :numref:`sec_numerical_stability`, các bộ khởi tạo mặc định của tầng tuyến tính không áp dụng khởi tạo He (:numref:`subsec_he_init`). Để áp dụng khởi tạo He (hoặc phép co giãn phần dư phụ thuộc độ sâu mà ta sắp xây dựng) trên toàn bộ mô hình, ta duyệt qua cây mô-đun (:numref:`sec_model_construction`). Dưới đây ta so sánh khởi tạo mặc định với khởi tạo He trên một chồng 10 tầng ReLU có bề rộng 256 (không dùng hệ số điều chỉnh) nhận vào 1024 mẫu đầu vào chuẩn tắc.

<!--en:09971a39-->
Mặc định của Gluon rút mẫu từ $U(-0.07, 0.07)$. Lệnh `net.initialize(init.MSRAPrelu(factor_type='in', slope=0), force_reinit=True)` áp dụng khởi tạo He ($g = \sqrt{2}$) trên toàn bộ cây khối, ghi đè các trọng số hiện có:

<!--en:2330a90c-->
Mặc định của PyTorch rút mẫu từ $U(-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}})$ (có phương sai chỉ bằng một phần sáu phương sai của He). Lệnh `net.apply(init_he)` gọi `init_he` trên mọi mô-đun con, sử dụng hàm sửa tại chỗ `nn.init.kaiming_normal_` (có dấu gạch dưới ở cuối) để giữ nguyên các tham chiếu `nn.Parameter` hiện hành:

<!--en:90400139-->
Keras mặc định dùng phân phối đều Glorot. Để khởi tạo lại một mô hình Keras đã tạo, ta lặp qua `model.layers` và dùng `assign` gán mẫu rút mới tại chỗ – lưu ý tạo mới một thể hiện `initializer_class()` cho từng tầng bởi một thể hiện bộ khởi tạo Keras không gắn hạt giống sẽ phát lại cùng dãy số nếu bị tái sử dụng:

<!--en:2509bf53-->
NNX mặc định dùng phân phối chuẩn LeCun (phương sai bằng một nửa của He). Ta duyệt `nnx.iter_modules(model)`, tách một khóa ngẫu nhiên mới cho từng tầng `nnx.Linear`, rồi cập nhật `layer.kernel[...]` tại chỗ bằng `nnx.initializers.he_normal()`:

<!--en:f7fa322f-->
Dưới bộ khởi tạo mặc định, trung bình bình phương ở đầu ra suy sụp đi nhiều bậc độ lớn bởi mỗi tầng đều nhân phương sai với một hệ số nhỏ hơn một thực sự. Chuyển sang khởi tạo He đưa trung bình bình phương đầu ra quay trở lại nằm trong khoảng hệ số hai quanh mức 1 (trung bình bình phương của đầu vào), trong đó phần dao động còn lại đơn thuần đến từ biến động ngẫu nhiên do bề rộng hữu hạn tích tụ qua mười tầng.

<!--en:a0c185f9-->
Mẫu thao tác này chính là toàn bộ giao diện cần thiết. Các chương sau đóng gói nó thành những hàm bổ trợ như `init_cnn` cho mạng tích chập, nhưng bản chất mỗi hàm đều giống như `init_he` được truyền vào `apply`.

<!--en:68e70fa3-->
### Phân phối chuẩn cụt

<!--en:031a2497-->
Phân phối Gauss chuẩn cho phương sai đúng như mong muốn, nhưng hai đuôi của nó kéo dài tới vô cực. Với một tầng nhỏ thì điều đó hiếm khi gây phiền toái; tuy nhiên, trên $10^8$ trọng số của một mô hình lớn, hàng chục phần tử gần như chắc chắn sẽ rơi ra ngoài ngưỡng năm lần độ lệch chuẩn. Để tránh các giá trị ngoại lai cực đoan ngay từ lúc khởi tạo, các mô hình ngôn ngữ và thị giác hiện đại như BERT và Vision Transformer rút mẫu từ *phân phối chuẩn cụt* (truncated normal), loại bỏ và rút lại bất kỳ mẫu nào vượt ra ngoài một bội số cố định của $\sigma$ :cite:`Devlin.Chang.Lee.ea.2018,Dosovitskiy.Beyer.Kolesnikov.ea.2021`. Việc cắt bỏ hai đuôi cũng làm phương sai hụt đi đôi chút; một số bản lập trình của framework nhân co giãn bù lại phần hụt đó, trong khi số khác giữ nguyên.

<!--en:dde7d87f-->
Vì `mxnet.init` không có sẵn phân phối chuẩn cụt, ta rút lại các phần tử nằm ngoài $\pm 2\sigma$ bằng một vòng lặp:

<!--en:865db9a3-->
Hàm `nn.init.trunc_normal_` nhận hai ngưỡng cắt *tuyệt đối* `a` và `b` (mặc định là $\pm 2$), nên muốn cắt tại $\pm 2\sigma$ ứng với `std=0.02` ta phải truyền `a=-0.04, b=0.04`:

<!--en:e7538756-->
`tf.keras.initializers.TruncatedNormal` cắt tại $\pm 2\sigma$ mà không nhân bù tỷ lệ (trong khi `HeNormal` vừa cắt cụt vừa nhân bù để đạt đúng phương sai mục tiêu):

<!--en:c81d9fca-->
`nnx.initializers.truncated_normal` nhận ngưỡng cắt tính theo bội số của $\sigma$ (mặc định `lower=-2.0, upper=2.0`):

<!--en:3070ac10-->
Trong một triệu lần rút chuẩn tắc với $\sigma = 0.02$, các trọng số cực đoan vươn tới gần $5\sigma = 0.1$, trong khi phân phối chuẩn cụt đảm bảo $|w| \leq 0.04$. Việc cắt hai đuôi làm độ lệch chuẩn thực nghiệm giảm từ $0.02$ xuống khoảng $0.0176$. Những công thức dùng $\sigma$ cố định như BERT chấp nhận luôn mức giảm nhẹ đó, còn các phương pháp bảo toàn phương sai sẽ nhân bù tỷ lệ sau khi cắt cụt để đạt chính xác phương sai mục tiêu.

<!--en:571b69e3-->
## Bộ khởi tạo tùy chỉnh và chỉnh sửa trực tiếp

<!--en:9cf8b1b0-->
Bất cứ khi nào các bộ khởi tạo dựng sẵn không khớp với yêu cầu của một bài báo hay kiến trúc mới, ta đều có thể tự viết bộ khởi tạo riêng hoặc chỉnh sửa trực tiếp các tensor tham số. Cả hai cách đều dựa trên giao diện bộ khởi tạo của từng framework:

<!--en:6250ce76-->
Trong Gluon, một bộ khởi tạo là lớp con của `init.Initializer` có phương thức `_init_weight` điền giá trị tại chỗ vào mảng được trao.

<!--en:a1fe1c6a-->
Trong PyTorch, một bộ khởi tạo là một hàm ghi đè giá trị tại chỗ lên tham số đầu vào.

<!--en:c8d611cc-->
Trong Keras, một bộ khởi tạo là đối tượng ánh xạ `(shape, dtype)` sang một tensor: hãy kế thừa `tf.keras.initializers.Initializer` và lập trình phương thức `__call__`. Sau đó các tầng nhận một thể hiện của lớp này thông qua đối số bộ khởi tạo của chúng.

<!--en:aa45a973-->
Trong NNX, một bộ khởi tạo là bất kỳ hàm nào có chữ ký `(key, shape, dtype) -> array`.

<!--en:902e89a0-->
### Quy tắc khởi tạo với hệ số khuếch đại tùy chọn

<!--en:e90c85b3-->
Bây giờ ta lập trình quy tắc phân phối chuẩn tham số hóa theo hệ số khuếch đại từ phần mở đầu: rút các trọng số có độ lệch chuẩn $g/\sqrt{n_\textrm{in}}$ ứng với hệ số khuếch đại $g$ bất kỳ được chọn. Khởi tạo He tương ứng với $g = \sqrt{2}$, và các thí nghiệm mạng phần dư bên dưới của ta sẽ thử nghiệm thêm $g = 1$, $g = 1/\sqrt{N}$ (cho $N$ khối) và $g = 0$ trên phép chiếu đầu ra của mỗi khối. Chỉ cần viết một bộ khởi tạo tái sử dụng được là xử lý gọn gàng cả bốn trường hợp.

<!--en:3c1cfdd3-->
Lớp con lưu giữ hệ số khuếch đại. Ma trận trọng số của Gluon có kích thước $(n_\textrm{out}, n_\textrm{in})$:

<!--en:d2114cd4-->
Hàm tuân theo quy ước của `torch.nn.init`: ghi đè trực tiếp lên tensor được truyền vào và có tên kết thúc bằng dấu gạch dưới. Ma trận trọng số của PyTorch có kích thước $(n_\textrm{out}, n_\textrm{in})$:

<!--en:708ae98b-->
Lớp con lưu giữ hệ số khuếch đại. Ma trận trọng số kernel của Keras có kích thước $(n_\textrm{in}, n_\textrm{out})$:

<!--en:a166fe8a-->
Một hàm nhận hệ số khuếch đại trả về hàm khởi tạo tương ứng. Ma trận trọng số kernel của NNX có kích thước $(n_\textrm{in}, n_\textrm{out})$:

<!--en:1621841d-->
### Chỉnh sửa trực tiếp

<!--en:394186ab-->
Đôi khi ta muốn sửa đổi trực tiếp giá trị tham số ngay sau bước khởi tạo hoặc sau khi nạp trọng số có sẵn. Vì hàm ReLU thuần nhất dương, việc chia đôi trọng số của tầng cuối cùng trong chồng mười tầng sẽ làm giảm một nửa mọi giá trị kích hoạt đầu ra, kéo theo trung bình bình phương đầu ra giảm đi đúng bốn lần.

<!--en:d09c81f1-->
`weight.data()[:] *= 0.5` chỉnh sửa mảng bên dưới tại chỗ ở ngoài phạm vi `autograd.record()`.

<!--en:b59385f9-->
Hãy bọc các thao tác sửa tại chỗ trên những tensor lá `nn.Parameter` bên trong khối `with torch.no_grad():` để autograd không từ chối chúng.

<!--en:1ca11600-->
`w.assign(0.5 * w)` cập nhật biến `tf.Variable` tại chỗ ở ngoài mọi phạm vi `GradientTape`.

<!--en:f1fbd632-->
`kernel[...] *= 0.5` thay đổi trực tiếp mảng bên trong biến `nnx.Param` đang được theo dõi.

<!--en:fc0e538e-->
Đúng như dự đoán, trung bình bình phương của đầu ra giảm xuống còn đúng một phần tư giá trị trước đó.

<!--en:3a31b6a7-->
## Khởi tạo mạng phần dư

<!--en:e05a429d-->
### Mức tăng phương sai qua các khối

<!--en:675db8eb-->
Trước đó chúng ta đã khẳng định rằng một chồng khối phần dư sâu vẫn bùng nổ ngay lúc khởi tạo dù từng tầng riêng lẻ đều tuân theo quy tắc He. Để chứng minh điều này, lưu ý rằng một khối phần dư tính $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$. Xét phần thân hai tầng từ :numref:`sec_model_construction`, được mở rộng gấp bốn lần ở giữa như trong nhiều khối phần dư hiện đại và kiến trúc Transformer: một tầng tuyến tính từ độ rộng $d$ lên $4d$, hàm ReLU và một *phép chiếu đầu ra* tuyến tính từ $4d$ trở về $d$. Tất cả các hệ số điều chỉnh đều bắt đầu bằng không. Tầng đầu tiên dùng khởi tạo He ($g = \sqrt{2}$) vì theo sau nó là ReLU, trong khi phép chiếu đầu ra dùng độ lệch chuẩn $g/\sqrt{4d}$ với hệ số khuếch đại $g$ để tự do ($g = 1$ là quy tắc tiêu chuẩn cho tầng tuyến tính trong :numref:`sec_numerical_stability`).

<!--en:666bb71c-->
![Trung bình bình phương của tín hiệu tại từng vị trí trong một khối phần dư. Tầng He nhân đôi $m_k$, hàm ReLU chia đôi nó trở lại, và phép chiếu đầu ra nhân nó với $g^2$. Nhánh đồng nhất đưa $m_k$ đi vòng qua phần thân, và hai trung bình bình phương cộng lại ở phép tính tổng.](../img/bg-res-variance.svg)

<!--en:f9ef1c3c-->
Gọi $m_k$ là trung bình bình phương các phần tử của $\mathbf{x}_k$; :numref:`fig_bg_res-variance` theo dõi đại lượng này đi qua khối. Đi qua tầng tuyến tính đầu tiên làm tăng gấp đôi $m_k$, rồi ReLU giảm một nửa trở về $m_k$ (:numref:`subsec_he_init`). Sau đó, phép chiếu đầu ra nhân trung bình bình phương với $4d \cdot g^2/(4d) = g^2$, nên đầu ra phần thân $f_k(\mathbf{x}_k)$ có trung bình bình phương $g^2 m_k$. Bây giờ là bước then chốt: vì trọng số của phép chiếu đầu ra có kỳ vọng bằng không và độc lập với $\mathbf{x}_k$, đầu ra phần thân $f_k(\mathbf{x}_k)$ không tương quan với tín hiệu tắt $\mathbf{x}_k$. Do đó trung bình bình phương của chúng cộng trực tiếp với nhau:

<!--en:9558c174-->
Mỗi khối phóng đại trung bình bình phương của kích hoạt lên hệ số $1 + g^2 > 1$ bất cứ khi nào $g \neq 0$. Tại $g = 1$, mỗi khối nhân đôi phương sai, nên qua $N$ khối, độ lệch chuẩn của kích hoạt tăng theo hệ số $2^{N/2}$: gấp $2\times$ sau 2 khối, $16\times$ sau 8 khối và $65{,}536\times$ sau 32 khối. Từng tầng riêng lẻ đều tuân thủ quy tắc phương sai của một tầng, nhưng toàn bộ mạng vẫn bùng nổ vì quy tắc cục bộ đó không nhìn thấy việc kết nối tắt cộng ngược đầu vào tại mỗi khối.

<!--en:041f0e21-->
### Thu nhỏ phép chiếu đầu ra

<!--en:071c6ddb-->
Qua $N$ khối, hệ số ở mỗi khối tích lũy thành $(1 + g^2)^N$. Vì vậy, để giữ các giá trị kích hoạt ở thang đo hợp lý với độ sâu tùy ý, ta phải giảm $g$ khi $N$ tăng. Chọn $g^2 = 1/N$, tức nhân phép chiếu đầu ra của mọi phần thân với $1/\sqrt{N}$, sẽ chặn gọn sự tích lũy này:

<!--en:647ea4c7-->
vì $(1 + 1/N)^N$ tăng đơn điệu tiến tới $e$. Độ lệch chuẩn của kích hoạt lúc này tăng tối đa $\sqrt{e} \approx 1.65$ bất kể độ sâu ($1.5$ sau 2 khối, $1.60$ sau 8 khối và $1.64$ sau 32 khối). Cách thu phóng $1/\sqrt{N}$ này được dùng rộng rãi trong thực tế: chẳng hạn, GPT-2 :cite:`Radford.Wu.Child.ea.2019` thu nhỏ độ lệch chuẩn ban đầu của phép chiếu đầu ra ở mọi *nhánh* phần dư đi hệ số $1/\sqrt{N}$, trong đó $N$ là tổng số nhánh phần dư trong mạng. Các khối của GPT-2 chuẩn hóa đầu vào nên mức tăng có tính cộng thay vì nhân (xem phần bài tập), và cùng phép thu phóng đó vẫn giữ cho tổng bị chặn. Fixup :cite:`Zhang.Dauphin.Ma.2019` cũng xây dựng một phép thu phóng phụ thuộc độ sâu tương tự cho các mạng phần dư hoàn toàn không dùng tầng chuẩn hóa.

<!--en:688036a4-->
### Phép chiếu đầu ra bằng không

<!--en:d2050dd3-->
Điều gì xảy ra nếu ta đẩy ý tưởng này tới giới hạn và đặt $g = 0$? Thoạt nhìn, khởi tạo bằng không nghe rất nguy hiểm: đặt *mọi* trọng số bằng không sẽ giam tất cả các nút ẩn trong tính đối xứng hệt nhau mãi mãi (:numref:`sec_numerical_stability`). Tuy nhiên, chỉ đặt bằng không *riêng* phép chiếu đầu ra của mỗi phần thân phần dư lại hoàn toàn khác. Ở bước không, mọi phần thân đều xuất giá trị không, nên mỗi khối hoạt động đúng như ánh xạ đồng nhất và toàn bộ mạng khởi đầu ổn định, trong khi độ sâu dần phát huy tác dụng trong quá trình huấn luyện. Tính đối xứng không bao giờ làm đóng băng việc học vì tầng đầu tiên của phần thân vẫn giữ trọng số ngẫu nhiên: ngay ở lượt truyền ngược đầu tiên, phép chiếu đầu ra nhận gradient khác không (do đầu vào sau ReLU của nó khác không) và lập tức rời khỏi giá trị không; từ bước thứ hai trở đi, gradient cũng truyền tự do vào tầng đầu tiên. :numref:`fig_bg_zero-out-proj` minh họa ba giai đoạn này và đối chiếu chúng với bẫy khởi tạo toàn số không.

<!--en:4fa35449-->
![Chỉ đặt bằng không phép chiếu đầu ra $W_{\mathrm{out}}$ của phần thân phần dư. Ở lượt truyền xuôi đầu tiên, phần thân xuất $f = 0$ nên cả khối là ánh xạ đồng nhất, nhưng kích hoạt ẩn $\mathbf{h}$ vẫn khác không. Nhờ vậy, lượt truyền ngược đầu tiên cung cấp cho $W_{\mathrm{out}}$ gradient khác không $\boldsymbol{\delta}\mathbf{h}^\top$, với $\boldsymbol{\delta}$ là gradient truyền tới đầu ra phần thân, trong khi $W_{\mathrm{in}}$ chưa nhận gradient. Từ bước kế tiếp trở đi cả hai tầng cùng được huấn luyện. Hàng dưới: khi cả hai tầng đều bằng không, $\mathbf{h} = 0$ và không tầng nào từng nhận được gradient.](../img/bg-zero-out-proj.svg)

<!--en:2bd65afb-->
Các nhánh khởi tạo bằng không có lịch sử phát triển rất rõ ràng. :citet:`Goyal.Dollar.Girshick.ea.2017` đặt hệ số tỷ lệ cuối cùng của mỗi khối phần dư bằng không để huấn luyện ResNet với minibatch lớn. Fixup kết hợp phép chiếu đầu ra bằng không với phép thu phóng phụ thuộc độ sâu. Các công trình về sau thay ma trận không bằng một số vô hướng học được duy nhất cho mỗi nhánh, khởi đầu bằng không :cite:`De.Smith.2020,Bachlechner.Majumder.Mao.ea.2021`.

<!--en:f4419e59-->
### Đo phương sai theo độ sâu

<!--en:9f32ca44-->
Bây giờ chúng ta kiểm chứng thực nghiệm cả ba dự đoán. `WideResidualBlock` lập trình khối phần dư $d \to 4d \to d$ dùng bộ khởi tạo chuẩn có hệ số khuếch đại tùy chỉnh của ta, với hệ số $\sqrt{2}$ ở tầng mở rộng và `out_gain` tùy chỉnh ở phép chiếu đầu ra:

<!--en:f6b03778-->
Tiếp theo, `std_across_depth` xếp chồng `num_blocks` khối có độ rộng 64, đưa vào 256 đầu vào tuân theo $\mathcal{N}(0, 1)$ và theo dõi độ lệch chuẩn của kích hoạt ngay tại đầu vào cũng như sau từng khối:

<!--en:b7b94990-->
Ta so sánh cả ba chế độ hệ số khuếch đại: không thu phóng ($g = 1$), có thu phóng ($g = 1/\sqrt{N}$) và bằng không ($g = 0$), in độ lệch chuẩn cuối cùng ứng với $N = 2, 8, 32$ đồng thời vẽ toàn bộ biên dạng theo độ sâu tại $N = 32$:

<!--en:49d922c0-->
Các đường cong thực nghiệm xác nhận phân tích của ta. Chồng khối không thu phóng tăng xấp xỉ $\sqrt{2}$ qua mỗi khối (một đường thẳng trên thang logarit), vọt lên khoảng từ 20 000 đến 200 000 sau 32 khối (đa số các lần chạy riêng lẻ nằm thấp hơn một chút so với giá trị lý thuyết $\sqrt{\mathbb{E}[m_{32}]} = 65{,}536$ vì tích của các thừa số dương ngẫu nhiên tạo ra phân phối lệch phải có trung vị nhỏ hơn căn bậc hai của kỳ vọng). Khi kích hoạt ban đầu đã lên tới hàng chục nghìn, việc cố huấn luyện chồng khối không thu phóng hầu như vô ích. Ngược lại, chồng khối thu phóng theo $1/\sqrt{N}$ luôn nằm gọn giữa 1.4 và 1.9 ở mọi độ sâu, khớp với dự đoán 1.5–1.65, trong khi đặt các phép chiếu đầu ra bằng không giữ độ lệch chuẩn phẳng ở mức 1 suốt cả 32 khối.

<!--en:86496eb7-->
Chạy nhanh một bước chẩn đoán truyền xuôi như thế này giúp phát hiện ngay các phép khởi tạo hỏng trước khi lãng phí thời gian GPU vào huấn luyện. Tuy nhiên, lưu ý rằng phép kiểm tra này không thể cho bạn biết thu phóng $1/\sqrt{N}$ hay khởi tạo bằng không sẽ tối ưu nhanh hơn khi bắt đầu huấn luyện: cả hai đều bảo toàn thang đo tín hiệu ở bước không, chỉ khác nhau ở chỗ các nhánh phần dư hoạt động ngay từ đầu hay thức dậy dần qua vài bước cập nhật đầu tiên.

<!--en:b1cb85bb-->
Cuối cùng, hãy nhớ rằng khởi tạo chỉ kiểm soát bước không. Khi các bước hạ gradient cập nhật trọng số, bản thân phép khởi tạo không thể bảo đảm các giá trị kích hoạt tiếp tục giữ thang đo tốt; đó chính là lúc các tầng chuẩn hóa (:numref:`sec_batch_norm`) phát huy vai trò.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:1d69c352-->
Các bộ khởi tạo mặc định của framework không dùng khởi tạo He, do đó các mạng sâu không có tầng chuẩn hóa cần được khởi tạo tường minh (thông qua đối số hàm tạo, hàm gọi lại duyệt toàn cây mô-đun hoặc chỉnh sửa trực tiếp tại chỗ), đồng thời phân phối chuẩn cụt giúp ngăn các giá trị ngoại lai cực đoan hiếm gặp trong mô hình lớn. Điều cốt yếu là các quy tắc phương sai theo từng tầng (:numref:`sec_numerical_stability`) vẫn chưa đủ đối với kiến trúc phần dư: việc cộng đầu ra phần thân của mỗi khối trở lại đầu vào làm nhân trung bình bình phương kích hoạt với $1 + g^2$, khiến lựa chọn $g = 1$ bùng nổ theo hệ số $\sqrt{2}$ ở mỗi khối. Thu phóng phép chiếu đầu ra của mỗi khối theo $1/\sqrt{N}$ giới hạn mức tăng kích hoạt ở $\sqrt{e}$ với mọi độ sâu $N$, trong khi đặt phép chiếu đầu ra bằng không giúp mọi khối khởi đầu như ánh xạ đồng nhất mà không giam mạng trong bẫy đối xứng.

<!--en:2294243a-->
## Bài tập

<!--en:0b8f0959-->
1. **Phân phối chuẩn cụt.** Với phân phối chuẩn cụt tại $\pm 2\sigma$: phép cắt này loại bỏ bao nhiêu phần mẫu rút ra, và làm co độ lệch chuẩn đi bao nhiêu? Cả hai đại lượng đều không có dạng đóng sơ cấp; hãy biểu diễn chúng qua hàm mật độ và hàm phân phối tích lũy chuẩn tắc rồi tính giá trị bằng bảng tra. Hãy kiểm chứng độ lệch chuẩn với kết quả in ra từ minh họa trong :numref:`subsec_truncated_normals`, và kiểm chứng tỷ lệ bị loại bằng cách đếm số phần tử nằm ngoài $\pm 2\sigma$ trong mẫu chuẩn thông thường của minh họa đó.

<!--en:e7513012-->
2. [code] **Đầu vào đã chuẩn hóa.** Nhiều mạng phần dư chuẩn hóa đầu vào của mỗi phần thân: phần thân đọc $\mathbf{x}_k / r_k$, trong đó $r_k$ là căn bậc hai trung bình bình phương các phần tử của $\mathbf{x}_k$ trên từng mẫu, thay vì đọc trực tiếp $\mathbf{x}_k$.
    1. Hãy chứng minh rằng khi đó đầu ra của phần thân có trung bình bình phương bằng $g^2$ bất kể thang đo của $\mathbf{x}_k$, và với $m_0 = 1$ thì trung bình bình phương sau $N$ khối là $1 + N g^2$. Tốc độ tăng theo độ sâu này khác thế nào so với các khối không chuẩn hóa trong mục này?
    1. Hệ số khuếch đại nào giữ cho trung bình bình phương ở cuối chồng khối luôn bằng 2 với mọi $N$? Hãy so sánh nó với quy tắc thu phóng của GPT-2.
    1. Hãy thêm bước chuẩn hóa này vào `WideResidualBlock`, đo độ lệch chuẩn theo độ sâu ứng với $g = 1$ và $g = 1/\sqrt{N}$ tại $N = 32$, rồi so sánh với dự đoán của bạn cũng như với đồ thị đo được trong :numref:`subsec_variance_across_depth`.

<!--en:8ea92892-->
3. [code] **Khởi tạo Kaiming.** Hãy lập trình hai bộ khởi tạo Kaiming (He) trong :numref:`subsec_he_init`, phân phối đều và phân phối chuẩn, với đối số tường minh `nonlinearity` để chuyển đổi hệ số khuếch đại giữa `'relu'` và `'linear'`.
    1. Hãy kiểm tra cả hai trên ma trận trọng số của một tầng có 512 đầu vào và 256 đầu ra theo kỳ vọng, độ lệch chuẩn và miền giá trị: đối chiếu bộ khởi tạo chuẩn với bộ khởi tạo chuẩn có thu phóng trong mục này, và đối chiếu bộ khởi tạo đều với cận dự đoán cùng độ lệch chuẩn lý thuyết của nó. Hãy giải thích mọi sự khác biệt về miền giá trị.
    1. Hãy áp dụng bộ khởi tạo chuẩn của bạn cho chồng khối trong :numref:`subsec_variance_across_depth` với hệ số khuếch đại `'relu'` ở cả hai tầng của mỗi khối. Hãy dự đoán hệ số mà mỗi khối nhân vào trung bình bình phương, rồi kiểm chứng bằng một đường cong thực nghiệm vẽ thêm vào đồ thị của :numref:`subsec_variance_across_depth`.

    *Phỏng theo CMU 10-714, [Homework 2](https://github.com/dlsyscourse/hw2) và [Homework 4](https://github.com/dlsyscourse/hw4).*

<!--en:87579008-->
4. [code] **Gradient theo độ sâu.** ● Lượt truyền ngược qua một khối nhân gradient với chuyển vị ma trận Jacobi của ánh xạ $\mathbf{x} \mapsto \mathbf{x} + f(\mathbf{x})$.
    1. Hãy lặp lại lập luận của mục này cho lượt truyền ngược. Hãy chứng minh rằng phần thân nhân trung bình bình phương của gradient với $g^2$, mặc dù lượt truyền ngược lấy tổng theo các đầu ra của mỗi tầng thay vì các đầu vào của nó, nhờ đó mỗi khối lại nhân trung bình bình phương của gradient với $1 + g^2$.
    1. Hãy kiểm chứng dự đoán cho ba lựa chọn hệ số khuếch đại tại $N = 32$: tính gradient của tổng các đầu ra ở cuối chồng khối theo đầu vào ban đầu, rồi so sánh trung bình bình phương của nó với trung bình bình phương của gradient tại đầu ra.

<!--en:4e24f4d9-->
5. [code] **Hiệu chuẩn dựa trên dữ liệu.** ● Hãy khởi tạo chồng khối trong :numref:`subsec_variance_across_depth` với hệ số khuếch đại chưa thu phóng, sau đó hiệu chuẩn lần lượt từng khối trên một minibatch đầu vào có phương sai đơn vị. Với từng khối theo thứ tự, hãy chạy truyền xuôi minibatch tới khối đó, đo độ lệch chuẩn đầu ra phần thân $f_k(\mathbf{x}_k)$, rồi thu phóng lại phép chiếu đầu ra của khối sao cho độ lệch chuẩn này bằng $1/\sqrt{N}$. Cách làm này điều chỉnh phương pháp khởi tạo phương sai đơn vị tuần tự theo tầng của :citet:`Mishkin.Matas.2016` cho chồng khối phần dư.
    1. Hãy giải thích vì sao các khối phải được hiệu chuẩn lần lượt theo thứ tự thay vì hiệu chuẩn đồng loạt chỉ từ một lượt truyền xuôi duy nhất.
    1. Hãy giải thích vì sao bước hiệu chuẩn nhắm vào đầu ra phần thân thay vì đầu ra toàn khối $\mathbf{x}_k + f_k(\mathbf{x}_k)$.
    1. Hãy dự đoán độ lệch chuẩn ở cuối chồng khối đã hiệu chuẩn. Vẽ đường cong độ sâu theo độ lệch chuẩn sau hiệu chuẩn bên cạnh đường cong của phương pháp thu phóng hệ số khuếch đại, và giải thích sự khác biệt.

<!--en:c9cd8213-->
[Thảo luận](https://d2l.discourse.group/t/36754)

<!--en:63ca25c0-->
Khởi tạo tham số<br>**mặc định của framework · bộ khởi tạo toàn cây · phân phối chuẩn cụt · phương sai phần dư $(1 + g^2)^N$ · co giãn $1/\sqrt{N}$ và khởi tạo bằng không**

<!--en:ead987e9-->
::: {.slide title="Vì sao khởi tạo He trên từng tầng vẫn bùng nổ trong ResNet"}

<!--en:4bb8ae0b-->
[Nghịch lý khởi tạo mạng phần dư]{.kicker}

<!--en:9f7049f6-->
- **Kết nối tắt cộng tính:** Mỗi khối phần dư tính $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$.

<!--en:99a6e699-->
- **Phương sai không tương quan cộng dồn:** Khi cả $\mathbf{x}_k$ lẫn $f_k(\mathbf{x}_k)$ đều có trung bình bình phương đơn vị và không tương quan nhau, tổng của chúng có trung bình bình phương **tăng gấp đôi** (phương sai nhân $2\times$ sau mỗi khối).

<!--en:0950e4cd-->
- **Bùng nổ hàm mũ theo độ sâu:** Qua $N = 32$ khối phần dư, độ lệch chuẩn kích hoạt nhân dồn tới $2^{32/2} = 2^{16} = 65{,}536\times$ ngay tại bước $0$.

<!--en:3d87873d-->
::: {.slide title="Bộ khởi tạo mặc định không dùng khởi tạo He" only="pytorch"}

<!--en:c9f9870b-->
[Vì sao mặc định làm suy sụp các chồng ReLU sâu]{.kicker}

<!--en:3f3a2187-->
- **Hệ số nhân phương sai mặc định qua mỗi tầng ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `nn.Linear` rút từ $U(\pm 1/\sqrt{n_{\text{in}}})$, nên $\sigma^2 = \frac{1}{3n_{\text{in}}}$ và mỗi tầng nhân trung bình bình phương với $\frac{1}{6}$ (còn $6^{-10} \approx 1.7 \times 10^{-8}$ sau 10 tầng).

<!--en:0324cefa-->
- **Khởi tạo He** ($\sigma^2 = 2/n_{\text{in}}$) giữ hệ số nhân bằng đúng $1$.

<!--en:48656355-->
::: {.slide title="Bộ khởi tạo mặc định không dùng khởi tạo He" only="tensorflow"}

<!--en:c9f9870b-2-->
[Vì sao mặc định làm suy sụp các chồng ReLU sâu]{.kicker}

<!--en:667b5732-->
- **Hệ số nhân phương sai mặc định qua mỗi tầng ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `Dense` dùng phân phối đều Glorot; khi $n_{\text{in}} = n_{\text{out}}$ ta có $\sigma^2 = \frac{1}{n_{\text{in}}}$ và hệ số nhân bằng $\frac{1}{2}$ (còn $2^{-10} \approx 9.8 \times 10^{-4}$ sau 10 tầng).

<!--en:0324cefa-2-->
- **Khởi tạo He** ($\sigma^2 = 2/n_{\text{in}}$) giữ hệ số nhân bằng đúng $1$.

<!--en:d12b2438-->
::: {.slide title="Bộ khởi tạo mặc định không dùng khởi tạo He" only="jax"}

<!--en:c9f9870b-3-->
[Vì sao mặc định làm suy sụp các chồng ReLU sâu]{.kicker}

<!--en:97d082c1-->
- **Hệ số nhân phương sai mặc định qua mỗi tầng ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `nnx.Linear` dùng chuẩn LeCun với $\sigma^2 = \frac{1}{n_{\text{in}}}$, nên mỗi tầng nhân trung bình bình phương với $\frac{1}{2}$ (còn $2^{-10} \approx 9.8 \times 10^{-4}$ sau 10 tầng).

<!--en:0324cefa-3-->
- **Khởi tạo He** ($\sigma^2 = 2/n_{\text{in}}$) giữ hệ số nhân bằng đúng $1$.

<!--en:cdc8aaf7-->
::: {.slide title="Bộ khởi tạo mặc định không dùng khởi tạo He" only="mxnet"}

<!--en:c9f9870b-4-->
[Vì sao mặc định làm suy sụp các chồng ReLU sâu]{.kicker}

<!--en:2e2cb1d0-->
- **Hệ số nhân phương sai mặc định qua mỗi tầng ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `nn.Dense` rút từ $U(-0.07, 0.07)$, ứng với hệ số nhân $0.21$ tại bề rộng $256$ (còn $\approx 1.6 \times 10^{-7}$ sau 10 tầng).

<!--en:0324cefa-4-->
- **Khởi tạo He** ($\sigma^2 = 2/n_{\text{in}}$) giữ hệ số nhân bằng đúng $1$.

<!--en:97915821-->
::: {.slide title="Áp dụng khởi tạo He trên toàn bộ cây mô-đun 10 tầng"}

<!--en:40fcfc2c-->
[Khởi tạo trên toàn cây]{.kicker}

<!--en:3327a490-->
- Duyệt cây mô-đun để áp dụng khởi tạo He ($\sigma = \sqrt{2 / n_{\text{in}}}$) khôi phục trung bình bình phương đầu ra của chồng ReLU 10 tầng về cỡ đơn vị.

<!--en:6c981907-->
::: {.slide title="Duyệt cây để áp dụng khởi tạo He"}

<!--en:40fcfc2c-2-->
[Khởi tạo trên toàn cây]{.kicker}

<!--en:bc871219-->
::: {.slide title="Phân phối chuẩn cụt loại bỏ các giá trị ngoại lai cực đoan ban đầu"}

<!--en:2e227be1-->
[Chặn các giá trị đuôi ở quy mô lớn]{.kicker}

<!--en:50d85ee0-->
- Trên $10^8$ trọng số, phân phối Gauss sinh ra hàng chục điểm ngoại lai $>5\sigma$. BERT và ViT dùng **phân phối chuẩn cụt** rút lại mọi mẫu nằm ngoài $\pm 2\sigma$ (độ lệch chuẩn $\approx 0.88\times$):

<!--en:b382ea61-->
::: {.slide title="Viết bộ khởi tạo tùy chỉnh tham số hóa theo hệ số khuếch đại" only="pytorch,mxnet"}

<!--en:b3fa61f9-->
[Giao diện bộ khởi tạo tùy chỉnh]{.kicker}

<!--en:65b4a3cf-->
- Lập trình một bộ khởi tạo chuẩn tái sử dụng được có độ lệch chuẩn $\sigma = g / \sqrt{n_{\text{in}}}$ (trọng số lưu theo kích thước `(n_out, n_in)`):

<!--en:3c28b707-->
::: {.slide title="Viết bộ khởi tạo tùy chỉnh tham số hóa theo hệ số khuếch đại" only="tensorflow,jax"}

<!--en:b3fa61f9-2-->
[Giao diện bộ khởi tạo tùy chỉnh]{.kicker}

<!--en:aef389a6-->
- Lập trình một bộ khởi tạo chuẩn tái sử dụng được có độ lệch chuẩn $\sigma = g / \sqrt{n_{\text{in}}}$ (ma trận trọng số lưu theo kích thước `(n_in, n_out)`):

<!--en:9de1d271-->
::: {.slide title="Chỉnh sửa trực tiếp các tensor tham số tại chỗ"}

<!--en:f4dd4886-->
[Thao tác trực tiếp trên trọng số]{.kicker}

<!--en:32be834a-->
Ta cũng có thể co giãn hoặc sửa trực tiếp các tensor tham số tại chỗ. Vì ReLU thuần nhất dương, việc chia đôi trọng số tầng cuối làm trung bình bình phương đầu ra giảm đi bốn lần:

<!--en:52e8d812-->
::: {.slide title="Suy ra mức tăng phương sai qua một khối phần dư"}

<!--en:c82ffbad-->
[Phân tích phương sai khối phần dư]{.kicker}

<!--en:5cb33b84-->
1. **Tầng mở rộng + ReLU bảo toàn thang đầu vào:** Tầng He $d \to 4d$ ($\text{Var} = 2/d$) nhân đôi trung bình bình phương lên $2m_k$, rồi ReLU chia đôi trở lại về $m_k$.

<!--en:1e112da2-->
2. **Phép chiếu đầu ra nhân tỷ lệ $g^2$:** Phép chiếu $4d \to d$ ($\text{Var} = g^2/(4d)$) cho trung bình bình phương phần thân bằng $g^2 m_k$.

<!--en:024d4efc-->
3. **Nhánh tắt và phần thân không tương quan cộng dồn:** $\mathbb{E}[\mathbf{x}_k^\top f_k(\mathbf{x}_k)] = 0 \implies m_N = (1 + g^2)^N m_0$.

<!--en:7fb08e55-->
::: {.slide title="Ba lịch chọn hệ số khuếch đại cho chồng phần dư độ sâu N"}

<!--en:44f46334-->
[Kiểm soát tích lũy theo độ sâu]{.kicker}

<!--en:125ac519-->
- **Không co giãn ($g = 1$):** Nhân đôi phương sai sau mỗi khối ($m_N = 2^N m_0$), thổi phồng độ lệch chuẩn kích hoạt lên $2^{16} = 65{,}536\times$ tại $N = 32$.

<!--en:e701b842-->
- **Co giãn theo độ sâu ($g = 1/\sqrt{N}$, GPT-2):** Nhân phương sai với $1 + 1/N$ mỗi khối, chặn trên $m_N \le e\,m_0$ ($\text{std} \le \sqrt{e} \approx 1.65\times$).

<!--en:6f339093-->
- **Khởi tạo bằng không ($g = 0$, Fixup):** Khởi đầu mọi khối phần dư như một ánh xạ đồng nhất chính xác ($m_N = m_0$, $\text{std} = 1.00\times$).

<!--en:685cfc63-->
::: {.slide title="Vì sao co giãn theo 1/√N kìm mức tăng ở √e với mọi độ sâu"}

<!--en:ccee0831-->
[Quy tắc co giãn phần dư của GPT-2]{.kicker}

<!--en:10773cc4-->
- **Cận không phụ thuộc độ sâu:** Vì $(1 + 1/N)^N \nearrow e$, độ lệch chuẩn kích hoạt không bao giờ vượt quá $\sqrt{e} \approx 1.65\times$ thang đầu vào – dù mô hình có 8, 32 hay 1000 khối.

<!--en:7c37133f-->
- **Ứng dụng trong thực tế:** GPT-2 thu nhỏ độ lệch chuẩn ban đầu của phép chiếu đầu ra ở mọi nhánh phần dư theo tỷ lệ $1/\sqrt{N}$.

<!--en:781f5f9d-->
::: {.slide title="Vì sao khởi tạo bằng không ở phép chiếu đầu ra tránh được bẫy đối xứng"}

<!--en:75f1be44-->
[Phép chiếu đầu ra bằng không (g = 0)]{.kicker}

<!--en:0c83a622-->
- **Bước 0 (mạng đồng nhất):** Chỉ gán bằng không cho *riêng* phép chiếu đầu ra ($\mathbf{W}_{\text{out}} = \mathbf{0}$) đặt $f_k(\mathbf{x}_k) = \mathbf{0}$ nên $\mathbf{x}_{k+1} = \mathbf{x}_k$ giữ nguyên phương sai đơn vị.

<!--en:ed7d43e8-->
- **Lượt truyền ngược bước 1 (phá điểm không):** Vì tầng mở rộng ($d \to 4d$) mang trọng số He ngẫu nhiên, các kích hoạt sau ReLU $\mathbf{h}_k$ của nó khác không và phân biệt nhau.

<!--en:560efa37-->
- **Đánh thức tức thì:** $\nabla_{\mathbf{W}_{\text{out}}} L = (\nabla_{\mathbf{x}_{k+1}} L)\mathbf{h}_k^\top \neq \mathbf{0}$ cập nhật $\mathbf{W}_{\text{out}}$ ngay ở bước 1 để gradient chảy vào phần thân từ bước 2 trở đi.

<!--en:23468837-->
::: {.slide title="WideResidualBlock với hệ số khuếch đại đầu ra tùy chỉnh"}

<!--en:5e7332f1-->
[Thiết lập thí nghiệm]{.kicker}

<!--en:ca2d0705-->
Ta kiểm tra cả ba chế độ trên khối phần dư $d \to 4d \to d$ (`WideResidualBlock`, độ rộng $d = 64$) dùng khởi tạo He ($g = \sqrt{2}$) ở tầng mở rộng và `out_gain` ở phép chiếu đầu ra:

<!--en:cc2c4972-->
::: {.slide title="Đo độ lệch chuẩn kích hoạt theo độ sâu"}

<!--en:70e4f6ac-->
[Chẩn đoán lượt truyền xuôi]{.kicker}

<!--en:7901f818-->
`std_across_depth` xếp chồng `num_blocks` khối có độ rộng $d = 64$, đưa vào một minibatch gồm 256 vector tuân theo $\mathcal{N}(0, 1)$ và ghi lại độ lệch chuẩn thực nghiệm sau mỗi khối:

<!--en:94131e87-->
::: {.slide title="Kiểm chứng thực nghiệm qua 32 khối phần dư"}

<!--en:24d6ce89-->
[Lý thuyết đối chiếu đo đạc]{.kicker}

<!--en:bd9175e1-->
Đo $g = 1$, $1/\sqrt{N}$ và $0$ qua $N \in \{2, 8, 32\}$ khối xác nhận quy luật $(1+g^2)^N$:

<!--en:81229fdc-->
- **Luôn chạy kiểm tra truyền xuôi ở bước 0:** Đưa một batch có phương sai đơn vị qua kiến trúc mới giúp phát hiện sớm bùng nổ phương sai chỉ trong vài mili-giây.

<!--en:36c90c3c-->
::: {.slide title="Kiểm tra khái niệm: khởi tạo và thu phóng phần dư"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:4f7fedec-->
Hãy tính hệ số nhân phương sai cho ba tình huống khởi tạo sau:

<!--en:3355259e-->
1. Một MLP dùng ReLU gồm 10 tầng ($256 \to 256$, không có hệ số điều chỉnh) sử dụng bộ khởi tạo $\mathcal{U}(-1/\sqrt{n_{\text{in}}}, 1/\sqrt{n_{\text{in}}})$. Mỗi tầng nhân trung bình bình phương kích hoạt với hệ số bao nhiêu, và điều gì xảy ra sau 10 tầng?

<!--en:0c1c1141-->
2. Một bộ khởi tạo lấy mẫu từ $\mathcal{N}(0, \sigma^2)$, cắt cụt tại $\pm 2\sigma$ (làm độ lệch chuẩn giảm đi hệ số $0.88$), rồi thu phóng lại để độ lệch chuẩn cuối cùng bằng $\sigma = 0.02$. Độ lớn cực đại có thể có $|w|$ sau khi thu phóng lại là bao nhiêu?

<!--en:ebce58c3-->
3. Hệ số khuếch đại phép chiếu đầu ra $g$ lớn nhất là bao nhiêu để giữ trung bình bình phương sau $N = 100$ khối phần dư không vượt quá $3\times$ trung bình bình phương đầu vào?

<!--en:557b98b6-->
**Đáp án:**

<!--en:c774da1f-->
1. **$\frac{1}{6}$ mỗi tầng ($6^{-10} \approx 1.7 \times 10^{-8}$ sau 10 tầng):** $\text{Var}(w) = \frac{1}{3 n_{\text{in}}}$ nhân phương sai với $\frac{1}{3}$, rồi ReLU chia đôi xuống còn $\frac{1}{6}$.

<!--en:f2eadc11-->
2. **$|w|_{\max} = \frac{2\sigma}{0.88} \approx 2.27\sigma = 0.0455$:** Bước thu phóng lại chia ngưỡng cắt $\pm 0.04$ cho $0.88$.

<!--en:547ac629-->
3. **$g \le \sqrt{3^{1/100} - 1} \approx \sqrt{\ln(3)/100} \approx 0.105$** (xấp xỉ $1/\sqrt{100} = 0.10$, ứng với $1.01^{100} \approx 2.70$).

<!--en:efdf9274-->
::: {.slide title="Tóm tắt: khởi tạo tham số"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:f2767a5e-->
- **Khởi tạo cho từng tầng và toàn cây mô-đun:** $\sigma = g/\sqrt{n_{\text{in}}}$ ($g = \sqrt{2}$ cho ReLU) áp dụng trên toàn cây mô-đun ngăn tín hiệu suy giảm ở mạng sâu; phân phối chuẩn cụt loại bỏ các giá trị ngoại lai $>2\sigma$.

<!--en:1e256ed2-->
- **Tích lũy phương sai phần dư:** $m_{k+1} = (1 + g^2)m_k \implies m_N = (1 + g^2)^N m_0$ bùng nổ theo $2^N$ khi $g = 1$.

<!--en:554487e1-->
- **Thu phóng nhánh phần dư:** Đặt hệ số khuếch đại phép chiếu đầu ra $g = 1/\sqrt{N}$ chặn mức tăng độ lệch chuẩn ở $\sqrt{e} \approx 1.65\times$, trong khi $g = 0$ khởi đầu đúng bằng ánh xạ đồng nhất.
