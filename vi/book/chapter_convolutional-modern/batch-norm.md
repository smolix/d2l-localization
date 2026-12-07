<!--en:d8eab9a9-->
# Tầng chuẩn hóa

<!--en:e56249eb-->
Khi huấn luyện LeNet ở :numref:`sec_lenet`, tốc độ học từng vận hành trơn tru cho mạng MLP lại thất bại: ở mức 0.1, độ chính xác kiểm định loanh quanh ngưỡng đoán mò suốt nhiều epoch và chỉ đạt khoảng 73% sau mười epoch, buộc ta phải đẩy tốc độ học lên gấp hai mươi lần tới 2.0 và huấn luyện trong 30 epoch mới đạt khoảng 89%. Ta cũng gặp đúng sự mong manh ấy ở :numref:`sec_blocks`, nơi tốc độ học đỉnh 0.1 huấn luyện VGG gọn gàng nhưng lại làm NiN và GoogLeNet chững lại hoặc phân kỳ. Một mạng năm tầng đáng lẽ không nên nhạy cảm với cỡ bước đến thế. Vì sao tốc độ học dùng được lại phụ thuộc tinh vi vào kiến trúc như vậy, và liệu ta có thể chèn một tầng ngay bên trong mạng để xóa bỏ sự mong manh đó hay không?

<!--en:e8b34625-->
Nguyên nhân gốc rễ nằm ở việc thang độ lớn của tín hiệu và gradient bị trôi dạt khi lan truyền qua chiều sâu của mạng. Mỗi tầng trong bốn tầng sigmoid của LeNet làm co gradient lan truyền ngược đi ít nhất một hệ số $1/4$, khiến các tầng đầu mạng chỉ nhận được lượng cập nhật tí hon so với các tầng sau, thành ra không một tốc độ học đơn lẻ nào vừa vặn cho toàn mạng. Tăng thêm chiều sâu càng làm vấn đề trầm trọng hơn vì mỗi tầng lại nhân tỷ lệ lại các kích hoạt đi vào tầng kế tiếp. Dù hàm kích hoạt ReLU và phép khởi tạo cẩn thận (:numref:`subsec_he_init`) giúp cân bằng phương sai kích hoạt tại bước số không, chẳng có cơ chế nào giữ cho các thang độ lớn ấy tiếp tục thẳng hàng một khi các bước cập nhật gradient bắt đầu làm dịch chuyển trọng số.

<!--en:e37f2d69-->
*Chuẩn hóa theo batch* (batch normalization) :cite:`Ioffe.Szegedy.2015` giải quyết động vấn đề này xuyên suốt quá trình huấn luyện. Đặt ngay trước hàm phi tuyến của một tầng, phép biến đổi này chuẩn hóa từng đặc trưng theo kỳ vọng và phương sai của minibatch hiện hành, sau đó áp dụng một hệ số co giãn và độ dịch học được. Phép biến đổi đơn giản ấy làm ổn định cả kích hoạt truyền xuôi lẫn gradient truyền ngược, đồng thời giúp mỗi tầng đã chuẩn hóa trở nên bất biến với phép nhân tỷ lệ trọng số. Như ta sẽ quan sát bên dưới, thêm chuẩn hóa theo batch giúp LeNet huấn luyện gọn gàng không chỉ ở tốc độ học của MLP mà trên cả một dải cỡ bước rộng gấp 300 lần. Sát cánh cùng các kết nối phần dư ở mục tiếp theo, chuẩn hóa theo batch đã mở khóa những mạng sâu quá một trăm tầng – dù giới nghiên cứu vẫn còn tranh luận về cơ chế chính xác đứng sau toàn bộ sức mạnh thực nghiệm của nó. Tuy nhiên, vì chuẩn hóa theo batch ghép nối các mẫu bên trong cùng một minibatch nên nó suy giảm chất lượng khi minibatch quá nhỏ; ở nửa sau của mục này, ta giới thiệu *chuẩn hóa theo tầng* (layer normalization) và *chuẩn hóa theo nhóm* (group normalization), những phương pháp chuẩn hóa độc lập từng mẫu riêng lẻ.

<!--en:22ec41e3-->
## Chuẩn hóa theo batch

<!--en:8b3ff613-->
### Chuẩn hóa thống kê trên một minibatch

<!--en:e224ffde-->
Xét một đặc trưng tiền kích hoạt đơn lẻ do một tầng kết nối đầy đủ tính ra trên minibatch $\mathcal{B}$ gồm $m$ mẫu, sinh các giá trị vô hướng $x_1, \ldots, x_m$. Chuẩn hóa theo batch tính trung bình mẫu và phương sai mẫu của chúng trên minibatch đó,

<!--en:3cc0f4e3-->
rồi biến đổi từng giá trị theo công thức

<!--en:14583b99-->
Phân số trên đưa đặc trưng qua minibatch về trung bình bằng không và phương sai $\hat{\sigma}^2_\mathcal{B} / (\hat{\sigma}^2_\mathcal{B} +
\epsilon)$, xấp xỉ sát dưới 1. Hằng số dương cực nhỏ $\epsilon > 0$ (thường chọn $10^{-5}$) bảo vệ khỏi phép chia cho số không bất cứ khi nào mọi phần tử trong minibatch trùng giá trị nhau. Trong một tầng có nhiều đặc trưng, từng đặc trưng được chuẩn hóa độc lập bằng trung bình và phương sai minibatch của riêng nó.

<!--en:8a3b4680-->
Để kiểm tra cụ thể, bốn giá trị $(2, 4, 6, 8)$ có trung bình bằng 5 và phương sai $(9 + 1 + 1 + 9)/4 = 5$, sau khi chuẩn hóa (bỏ qua $\epsilon$) sẽ trở thành $(x_i - 5)/\sqrt{5} \approx (-1.34, -0.45, 0.45, 1.34)$. Lưu ý rằng $(20, 40, 60, 80)$ và $(102, 104, 106, 108)$ đều ánh xạ về đúng bốn con số y hệt như vậy: bước chuẩn hóa thống kê đã tước bỏ cả thang tỷ lệ lẫn độ lệch tùy ý của đặc trưng đi vào.

<!--en:9120362f-->
Tuy vậy, trung bình bằng không và phương sai đơn vị không hẳn lúc nào cũng lý tưởng cho mọi hàm kích hoạt phía sau – chẳng hạn hàm sigmoid hành xử gần như tuyến tính trên miền đầu vào có phương sai đơn vị. Để khôi phục trọn vẹn tự do biểu diễn, :eqref:`eq_batchnorm` đưa thêm tham số *co giãn* $\gamma$ và *độ dịch* $\beta$ học được cho từng đặc trưng, khởi tạo tại $\gamma = 1$ và $\beta = 0$ rồi huấn luyện cùng với trọng số mạng. Vì nếu gán $\gamma$ và $\beta$ bằng đúng độ lệch chuẩn và trung bình thực của tập dữ liệu thì ta thu lại đặc trưng gốc chưa chuẩn hóa (sai khác chỉ ở dao động lấy mẫu minibatch), nên chuẩn hóa theo batch không hề làm giảm năng lực biểu diễn của mạng.

<!--en:b651f2b7-->
### Tính bất biến theo tỷ lệ

<!--en:cf7aaf74-->
Việc tước bỏ thang tỷ lệ của đặc trưng tạo ra hai hiệu ứng mạnh mẽ lên quá trình tối ưu hóa. Hiệu ứng đầu tiên thấy ngay tức khắc và giải thích trực tiếp cách chuẩn hóa theo batch cứu vãn LeNet: bất cứ khi nào một đặc trưng biến thiên rất ít qua minibatch (chẳng hạn sau khi đi qua các hàm sigmoid bão hòa co cụm quanh $1/2$), phép chia cho độ lệch chuẩn tí hon $\hat{\sigma}_\mathcal{B}$ sẽ khôi phục phương sai đơn vị ở lượt truyền xuôi, đồng thời theo quy tắc dây chuyền cũng khuếch đại gradient lan truyền ngược lên cùng hệ số $1/\hat{\sigma}_\mathcal{B}$. Cả tín hiệu triệt tiêu lẫn gradient triệt tiêu đều tự động được co giãn lại về mức cân đối.

<!--en:23531496-->
Hiệu ứng thứ hai tinh tế hơn và tác động ngay lên trọng số của tầng. Viết $x_i = \mathbf{w}^\top \mathbf{h}_i + b$ cho giá trị tiền kích hoạt của mẫu $i$. Khi nhân cả $\mathbf{w}$ và $b$ với bất kỳ hằng số dương $a > 0$ nào, mọi $x_i$ cùng trung bình và độ lệch chuẩn của chúng đều được nhân lên $a$ lần, giữ nguyên đầu ra sau chuẩn hóa (bỏ qua $\epsilon$):

<!--en:a30e3f63-->
Hệ quả là hàm mất mát chỉ phụ thuộc vào *hướng* của $\mathbf{w}$ chứ không phụ thuộc vào chuẩn Euclid của nó. Lấy đạo hàm hai vế theo $\mathbf{w}$ cho thấy gradient tại $a \mathbf{w}$ bằng $1/a$ lần gradient tại $\mathbf{w}$ :cite:`Ioffe.Szegedy.2015`: trọng số nhỏ nhận gradient lớn hơn trong khi trọng số lớn nhận gradient nhỏ hơn.

<!--en:e2a9f2c0-->
Hãy xét điều gì xảy ra nếu ta chọn một tốc độ học $\eta$ quá lớn. Vì hàm mất mát không đổi dọc theo tia xuyên tâm của $\mathbf{w}$, gradient $\mathbf{g}$ trực giao với $\mathbf{w}$, nên mỗi bước SGD đều làm tăng ngặt chuẩn trọng số: $\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$. Một bước cập nhật quá mạnh sẽ thổi phồng $\|\mathbf{w}\|$ nhanh chóng, kéo theo mọi gradient kế tiếp tự động co nhỏ đi đúng bấy nhiêu lần – tạo nên một vòng phản hồi tự ổn định tích hợp sẵn cho các tốc độ học lớn :cite:`Arora.Li.Lyu.2019`.

<!--en:c1c22d9c-->
Hãy lưu ý những điều kiện biên của phân tích này. Nói chặt chẽ, phân tích giả định SGD thuần không có suy giảm trọng số (khi có suy giảm trọng số, chuẩn trọng số tiến tới trạng thái cân bằng nơi đà phình ra do gradient cân bằng với lực kéo co vào); nó chỉ áp dụng cho các tầng có đặt chuẩn hóa ngay phía sau (không áp dụng cho tầng đầu ra cuối cùng của bộ phân loại); và nó không thể ngăn sự phân kỳ ngay trong vài bước đầu tiên trước khi chuẩn trọng số kịp tăng lên. Ngay cả với những lưu ý đó, tính bất biến theo tỷ lệ vẫn đem lại lời giải thích sáng tỏ nhất cho việc mạng có chuẩn hóa chịu được dải tốc độ học rộng hơn hẳn.

<!--en:5a5aaace-->
### Tầng kết nối đầy đủ và tầng tích chập

<!--en:6e69d93b-->
Đối với một tầng kết nối đầy đủ có trọng số $\mathbf{W}$, hệ số điều chỉnh $\mathbf{b}$ và hàm phi tuyến $\phi$, chuẩn hóa theo batch được đặt chen giữa phép biến đổi affine và hàm kích hoạt như đề xuất trong :citet:`Ioffe.Szegedy.2015`:

<!--en:5692d9dc-->
Ở đây mỗi nút đầu ra được xem là một đặc trưng riêng biệt có trung bình minibatch, phương sai, $\gamma_j$ và $\beta_j$ riêng.

<!--en:0b65ca2f-->
Đối với một tầng tích chập, chuẩn hóa theo batch tôn trọng tính đẳng biến tịnh tiến bằng cách coi mỗi *kênh* đầu ra là một đặc trưng, tính chung một trung bình và một phương sai gộp qua cả $m$ mẫu trong minibatch *lẫn* toàn bộ $p \times q$ vị trí không gian ($m \cdot p \cdot q$ giá trị mỗi kênh). Ở tầng tích chập đầu tiên của LeNet (6 kênh cỡ $28 \times 28$ với kích thước batch 128), thống kê của mỗi kênh gộp trên $128 \cdot 28 \cdot 28 = 100{,}352$ phần tử – ổn định hơn xa so với 128 phần tử mỗi nút ở tầng kết nối đầy đủ. Mỗi kênh cũng dùng chung một cặp số vô hướng $\gamma$ và $\beta$ trên mọi tọa độ không gian để tầng sau chuẩn hóa vẫn bảo toàn tính đẳng biến theo dịch chuyển.

<!--en:8ac5cc0f-->
### Huấn luyện và dự đoán

<!--en:875adeaa-->
Lúc suy luận thực tế, một mô hình triển khai thường chấm điểm từng ảnh một, và dự đoán cho một đầu vào cụ thể phải hoàn toàn tất định chứ không thể phụ thuộc vào những bức ảnh tình cờ nằm chung minibatch với nó. Vì thế, chuẩn hóa theo batch vận hành ở hai chế độ tách biệt. Ở *chế độ huấn luyện*, tầng chuẩn hóa bằng thống kê của minibatch hiện tại theo :eqref:`eq_batchnorm`, đồng thời cập nhật trung bình trượt mũ $\hat{\mu}$ và $\hat{\sigma}^2$ (khởi tạo bằng 0 và 1) sau mỗi bước:

<!--en:07007bfa-->
Hệ số *suy giảm* $\rho$ chi phối cửa sổ hiệu dụng của các thống kê trượt này: một minibatch từ $k$ bước trước mang trọng số $(1 - \rho)\rho^k$. Tại $\rho = 0.9$, trọng số giảm một nửa sau khoảng bảy bước, tương đương lấy trung bình trên khoảng $1/(1 - \rho) = 10$ minibatch gần nhất (trong tổng số 469 minibatch cỡ 128 của một epoch Fashion-MNIST). Ở *chế độ dự đoán*, tầng đóng băng các ước lượng trượt này và dùng chúng để chuẩn hóa mọi đầu vào, rút gọn chuẩn hóa theo batch thành một phép biến đổi affine cố định và tất định. Giống như dropout (:numref:`sec_dropout`), chuẩn hóa theo batch do đó hành xử khác nhau giữa lúc huấn luyện và lúc đánh giá.

<!--en:7fa1e9f4-->
Hãy cảnh giác với một điểm thiếu nhất quán API khét tiếng giữa các thư viện: một số framework đặt tên tham số $\rho$ là `momentum`, trong khi một số khác lại gọi $1 - \rho$ là `momentum` – và cả hai đều chẳng liên quan gì tới động lượng của bộ tối ưu. Xuyên suốt chương này, ta thống nhất chọn $\rho = 0.9$ và $\epsilon = 10^{-5}$, truyền tường minh chúng bất cứ nơi nào giá trị mặc định của framework khác đi.

<!--en:6275dcac-->
## Lập trình từ đầu

<!--en:82349654-->
Bên dưới, hàm `batch_norm` lập trình cả :eqref:`eq_batchnorm` lẫn :eqref:`eq_bn_running` qua hai chế độ huấn luyện và dự đoán cho cả đầu vào kết nối đầy đủ (2D) lẫn đầu vào tích chập (4D).

<!--en:36418d60-->
Ảnh được lưu theo thứ tự (mẫu, kênh, chiều cao, chiều rộng), nên trục kênh là trục 1.

<!--en:739885b6-->
Ảnh được lưu theo thứ tự (mẫu, chiều cao, chiều rộng, kênh), nên trục kênh nằm ở cuối cùng.

<!--en:de3e3273-->
Bọc `batch_norm` thành một tầng `BatchNorm` đòi hỏi quản lý hai loại trạng thái tách biệt: các tham số học được (`gamma` và `beta`) do bộ tối ưu cập nhật, và các bộ đệm không huấn luyện (`moving_mean` và `moving_var`) mà bộ tối ưu bỏ qua nhưng mô-đun vẫn lưu xuống đĩa và chuyển sang GPU cùng với trọng số.

<!--en:dcb6990a-->
`autograd.is_training()` mang giá trị đúng bên trong `autograd.record()` (bộ Trainer ghi nhận mọi bước huấn luyện), nên chế độ chạy không cần cờ riêng. Các ước lượng trượt là tham số đặt `grad_req='null'` để không nhận gradient.

<!--en:1716b73d-->
`register_buffer` đăng ký một tensor được `model.to(device)` chuyển thiết bị và được `state_dict()` lưu lại, nhưng `parameters()` không trả về. Thuộc tính `self.training` do `model.train()` và `model.eval()` thiết lập, vốn được Trainer gọi trước pha huấn luyện và kiểm định.

<!--en:02781d76-->
`add_weight(..., trainable=False)` tạo các biến được tầng lưu giữ nhưng bộ tối ưu bỏ qua. Keras truyền `training=True` vào `call` trong các bước huấn luyện.

<!--en:b37493b3-->
NNX lưu các ước lượng trượt trong biến `BatchStat`, được bộ tối ưu bỏ qua vì bộ tối ưu chỉ cập nhật các biến `Param`. Trainer tạo góc nhìn huấn luyện của mô hình với `deterministic=False` và góc nhìn dự đoán với `deterministic=True`; `set_view` nhận cờ này.

<!--en:41d61185-->
Để kiểm chứng bản lập trình từ đầu, ta chạy cả `BatchNorm` lẫn tầng tích hợp sẵn của framework (cùng đặt $\rho = 0.9$ và $\epsilon = 10^{-5}$) trên cùng một minibatch gồm 128 bản đồ đặc trưng sáu kênh cỡ $28 \times 28$ sinh ngẫu nhiên với kỳ vọng bằng 2 và độ lệch chuẩn bằng 3. Bên dưới, ta kiểm tra mọi kênh đầu ra đều có trung bình bằng 0 và phương sai bằng 1, đầu ra của ta khớp với tầng tích hợp sẵn của framework, và trung bình trượt cập nhật đúng quy tắc sau một bước.

<!--en:a9c1549e-->
Mọi kênh lúc này đều có trung bình bằng không và phương sai đơn vị tới mức sai số làm tròn độ chính xác đơn, đồng thời bản lập trình của ta khớp với tầng tích hợp sẵn trong phạm vi $10^{-6}$. Sau một minibatch duy nhất, các trung bình trượt đã dịch chuyển một tỷ phần $1 - \rho = 0.1$ quãng đường từ 0 tiến về trung bình minibatch bằng 2.

<!--en:867943c9-->
`nn.BatchNorm2d(6)` dùng mặc định `momentum=0.1` của PyTorch, tương ứng đúng với $\rho = 0.9$ của ta.

<!--en:43014826-->
## LeNet với chuẩn hóa theo batch

<!--en:a445abe5-->
Bây giờ ta quay lại LeNet (:numref:`sec_lenet`) để thử lửa chuẩn hóa theo batch. Giữ nguyên phép khởi tạo Xavier, `BNLeNet` chèn một tầng chuẩn hóa theo batch tích hợp sẵn ngay sau mỗi tầng trong bốn tầng ẩn của LeNet (hai tầng tích chập 6 và 16 kênh cùng hai tầng kết nối đầy đủ 120 và 84 nút), ngay trước từng hàm kích hoạt sigmoid. Lưu ý rằng ta tắt hệ số điều chỉnh trên cả bốn tầng đó: phép trừ đi trung bình minibatch đã triệt tiêu hoàn toàn mọi hệ số điều chỉnh cộng ngay trước chuẩn hóa theo batch, trong khi $\beta$ đảm nhận luôn vai trò ấy. Tính trên toàn bộ $6 + 16 + 120 + 84 = 226$ đặc trưng được chuẩn hóa, đổi 226 hệ số điều chỉnh lấy 226 cặp $(\gamma, \beta)$ chỉ cộng thêm đúng 226 tham số huấn luyện vào tổng số 61 706 tham số của LeNet.

<!--en:6a087edb-->
`BatchNorm` của Gluon mặc định đặt `momentum=0.9`, tức chính là $\rho$, và `epsilon=1e-5`. `init.Xavier()` lấy mẫu trọng số của các tầng tích chập và kết nối đầy đủ từ phân phối đều Xavier, đồng thời giữ nguyên hệ số co giãn và độ dịch của mỗi tầng chuẩn hóa theo batch ở 1 và 0.

<!--en:42205d61-->
`LazyBatchNorm2d` chuẩn hóa từng kênh của đầu vào bốn trục và `LazyBatchNorm1d` chuẩn hóa từng đặc trưng của đầu vào hai trục. Giá trị mặc định `momentum=0.1` và `eps=1e-5` của chúng tương ứng với $\rho = 0.9$ và $\epsilon$ của ta. `BNLeNet` dùng lại `weight_init` của LeNet; chỉ còn duy nhất tầng đầu ra có hệ số điều chỉnh để hàm này gán về không.

<!--en:5733f14b-->
`BatchNormalization` của Keras mặc định đặt `momentum=0.99` và `epsilon=1e-3`, nên ta truyền tường minh $\rho = 0.9$ và $\epsilon = 10^{-5}$. Tham số `momentum` của Keras chính là $\rho$, giống như trong bản lập trình của ta. Khởi tạo Xavier (`glorot_uniform`) và hệ số điều chỉnh bằng không cho tầng đầu ra vốn là mặc định của Keras.

<!--en:41658cf6-->
`nnx.BatchNorm` của Flax mặc định đặt `momentum=0.99` nên ta truyền $\rho = 0.9$; còn `epsilon` mặc định đã là $10^{-5}$. Mặc định Flax cũng tính phương sai bằng trung bình bình phương trừ đi bình phương trung bình, dễ mất độ chính xác khi giá trị trung bình lớn hơn nhiều so với độ lệch chuẩn; đặt `use_fast_variance=False` sẽ trừ trung bình trước khi bình phương giống như bản lập trình của ta. Flax mặc định đệm `'SAME'`, nên tầng tích chập thứ hai chỉ định `'VALID'`, và đầu ra sau trải phẳng có $16 \cdot 5 \cdot 5 = 400$ phần tử.

<!--en:e5fbde30-->
Trước khi huấn luyện, hãy để ý một tương tác tinh tế giữa chế độ dự đoán và tốc độ học. Vì các trung bình trượt trễ hơn khoảng mười minibatch, bất cứ khi nào trọng số mạng vẫn đang biến thiên nhanh thì các trung bình ấy mô tả một ảnh chụp hơi cũ của mạng. Hiện tượng này không chỉ dừng ở lý thuyết: dưới tốc độ học hằng định 0.1, độ chính xác kiểm định ở chế độ dự đoán của `BNLeNet` có thể sụt đột ngột 10 điểm phần trăm hoặc hơn ở từng epoch riêng lẻ, kể cả epoch cuối cùng. Hạ mượt tốc độ học về không giải quyết triệt để vấn đề này: khi cỡ bước co nhỏ, trọng số lắng dần và các trung bình trượt khóa chặt vào trạng thái mạng cuối cùng. Do đó, ta dùng lại lịch trình khởi động kèm suy giảm cosin từ :numref:`sec_alexnet` (sẽ khảo sát sâu hơn ở :numref:`chap_optimization`), khởi động trong một phần mười đầu của `num_steps`, đồng thời bọc `d2l.LeNet` thành lớp con `CosineLeNet` để hai mô hình chạy trên cùng một lịch trình y hệt nhau.

<!--en:74f1f1c6-->
Ta hãy huấn luyện cả `CosineLeNet` lẫn `BNLeNet` dưới thiết lập giống hệt nhau (tốc độ học đỉnh 0.1, kích thước batch 128 và 10 epoch) rồi theo dõi độ chính xác kiểm định qua từng epoch.

<!--en:ac6f42a5-->
Vẽ quỹ đạo độ chính xác kiểm định theo từng epoch lưu trong `curves` giúp đối chiếu trực diện tốc độ hội tụ giữa `CosineLeNet` và `BNLeNet`.

<!--en:e5d7e7da-->
Ta cũng in độ chính xác kiểm định ở epoch thứ 10 cuối cùng `acc[-1]` từ `curves` của cả hai mô hình để so sánh kết quả đích.

<!--en:a2d5d289-->
Khi không có chuẩn hóa theo batch, LeNet dậm chân ở mức đoán mò (10%) suốt hai đến năm epoch đầu và chỉ đạt khoảng 60% sau mười epoch (thấp hơn mức 73% ở :numref:`sec_lenet`, nhiều khả năng vì suy giảm cosin làm giảm một nửa cỡ bước trung bình). Khi có chuẩn hóa theo batch, đúng kiến trúc ấy vượt mốc 70% ngay ở epoch đầu tiên và leo lên khoảng 88% sau mười epoch – gần chạm mức 88–90% mà LeNet chưa chuẩn hóa phải cần tốc độ học cao gấp hai mươi lần và số epoch dài gấp ba lần mới đạt tới. Cũng hãy để ý đường cong phẳng dần thật êm ở những epoch cuối khi tốc độ học hạ dần về không. Thêm vỏn vẹn 226 tham số không hề mở rộng sức chứa biểu diễn của mạng; nó đơn giản đưa kích hoạt và gradient của mọi tầng về một thang độ lớn lành mạnh.

<!--en:356e3195-->
Tuy nhiên, chỉ so sánh tại một tốc độ học đơn lẻ vẫn bỏ ngỏ một câu hỏi quan trọng: phải chăng chuẩn hóa theo batch chỉ dịch chuyển điểm tối ưu sang cỡ bước khác, hay nó thực sự mở rộng dải tốc độ học khả dụng? Để tìm câu trả lời, ta quét tốc độ học đỉnh trên dải rộng gấp 300 lần từ 0.03 đến 10 và vẽ độ chính xác kiểm định sau 10 epoch của cả hai mô hình.

<!--en:e97c29d2-->
Phép quét đưa ra câu trả lời dứt khoát. LeNet thuần chỉ thành công trong một dải hẹp quanh mức 1 đến 3 (đạt 84–87%): thấp hơn cửa sổ đó mạng học quá chậm trong 10 epoch, còn tại mức 10 mạng trở nên thất thường, đôi lúc kẹt cứng ở ngưỡng đoán mò. Trái lại, `BNLeNet` vượt khoảng 85% tại *mọi* tốc độ học từ 0.03 đến 10, và chạm khoảng 91% ở các mức tốc độ từ 1 trở lên (cao hơn ba điểm trọn vẹn so với tại 0.1). Nơi mạng chưa chuẩn hóa buộc phải căn chỉnh trong phạm vi hệ số ba thì mạng đã chuẩn hóa vận hành trơn tru trên phạm vi hệ số 300 – đúng như phân tích bất biến tỷ lệ đã dự đoán (dù trần này không thể kéo dài vô hạn vì tầng đầu ra cuối cùng vẫn không được chuẩn hóa).

<!--en:736faea4-->
Lý do chuẩn hóa theo batch giúp ích mạnh mẽ cho mạng sâu vượt ra ngoài câu chuyện dịch chuyển hiệp biến nội bộ :cite:`Ioffe.Szegedy.2015`: các nghiên cứu sau đó chỉ ra rằng nó làm trơn bề mặt hàm mất mát cùng gradient :cite:`Santurkar.Tsipras.Ilyas.ea.2018`, giữ thang kích hoạt và gradient cân bằng suốt chiều sâu, biến trọng số ẩn thành bất biến theo tỷ lệ để tốc độ học lớn tự ổn định, đồng thời bơm thêm nhiễu minibatch nhẹ nhàng đóng vai trò điều chuẩn tương tự dropout :cite:`Luo.Wang.Shao.ea.2018,brock2021nfnet`.

<!--en:172ed380-->
## Chuẩn hóa không phụ thuộc thống kê batch

<!--en:02ca3136-->
Việc buộc đầu ra của một mẫu phụ thuộc vào những mẫu khác cùng minibatch là một tính chất khác thường đối với một tầng mạng nơ-ron, kéo theo hai nhược điểm thực tế. Thứ nhất, thống kê minibatch xuống cấp nhanh khi kích thước batch co nhỏ. Ở trường hợp cực đoan của một tầng kết nối đầy đủ với minibatch chỉ gồm một mẫu, mọi phần tử đều bằng chính trung bình của nó, ép mọi kích hoạt sau chuẩn hóa về 0 khiến tầng luôn xuất ra hằng số $\beta$ bất kể đầu vào là gì. Những bài toán ngốn bộ nhớ như phát hiện vật thể và phân vùng ngữ nghĩa thường chỉ nhét vừa một hoặc hai ảnh độ phân giải cao trên mỗi GPU – đúng vùng mà thống kê batch nhiễu nhất. Thứ hai, chuẩn hóa theo batch tính hai hàm khác nhau ở chế độ huấn luyện và chế độ dự đoán; bất cứ khi nào ước lượng trượt trôi lệch khỏi phân phối đầu vào lúc kiểm tra (chẳng hạn sau khi tinh chỉnh chuyển miền), độ chính xác có thể sụt giảm âm thầm theo cách cực kỳ khó gỡ lỗi.

<!--en:97dc7ae3-->
Cả hai hạn chế đều biến mất nếu ta tính thống kê chuẩn hóa *độc lập bên trong từng mẫu*. :numref:`fig_norm_axes` đối chiếu họ các tầng chuẩn hóa thu được trên một tensor kích hoạt tích chập gồm trục batch $N$, trục kênh $C$ và trục không gian $H \cdot W$: mọi biến thể đều dùng chung đúng một công thức chuẩn hóa và chỉ khác nhau ở tập các phần tử được gom lại để chia sẻ chung một kỳ vọng và phương sai.

<!--en:9204beca-->
![Các phương pháp chuẩn hóa trên tensor kích hoạt có số mẫu $N$, số kênh $C$ và vị trí không gian $H\cdot W$. Những ô tô đậm dùng chung một trung bình và một phương sai. Chuẩn hóa theo batch lấy trung bình từng kênh qua minibatch và mọi vị trí; chuẩn hóa theo tầng lấy trung bình từng mẫu qua mọi kênh và vị trí; chuẩn hóa theo nhóm lấy trên một nhóm kênh và mọi vị trí; chuẩn hóa theo thực thể lấy trên một kênh đơn lẻ. Chuẩn hóa theo tầng trong Transformer và ConvNeXt lấy trung bình qua các kênh tại một vị trí duy nhất.](../img/arch-norm-axes.svg)

<!--en:166c5c32-->
### Chuẩn hóa theo tầng

<!--en:c131c077-->
*Chuẩn hóa theo tầng* :cite:`Ba.Kiros.Hinton.2016` chuẩn hóa độc lập toàn bộ $n$ đặc trưng $\mathbf{x} = (x_1, \ldots, x_n)$ của một mẫu đơn lẻ:

<!--en:c45dacf4-->
Đây chính là :eqref:`eq_batchnorm` được chuyển vị: thay vì lấy trung bình một đặc trưng qua nhiều mẫu, ta lấy trung bình một mẫu qua các đặc trưng của chính nó trong khi vẫn giữ hệ số co giãn $\gamma_j$ và độ dịch $\beta_j$ học được theo từng đặc trưng. Vì không có mẫu nào khác tham gia vào phép tính, chuẩn hóa theo tầng hoạt động giống hệt nhau ở mọi kích thước batch cũng như ở cả chế độ huấn luyện lẫn dự đoán, hoàn toàn không cần tới thống kê trượt. Lưu ý rằng trong thực tế, các trục cụ thể được gộp dưới tên gọi "chuẩn hóa theo tầng" còn tùy thuộc vào kiến trúc: trên tensor tích chập, nó có thể gộp qua toàn bộ các kênh và vị trí không gian của một mẫu (khung thứ hai trong :numref:`fig_norm_axes`), trong khi Transformer chuẩn hóa độc lập vector đặc trưng của từng token và ConvNeXt (:numref:`sec_convnext`) tương tự chuẩn hóa vector kênh tại từng điểm ảnh riêng lẻ mà không gộp qua không gian (khung ngoài cùng bên phải).

<!--en:fdefa096-->
### Chuẩn hóa theo nhóm và theo thực thể

<!--en:a2b632d1-->
Được thiết kế riêng cho các tầng tích chập, *chuẩn hóa theo nhóm* :cite:`wu2018groupnorm` chia $c$ kênh thành $G$ nhóm, mỗi nhóm gồm $c/G$ kênh, rồi chuẩn hóa từng mẫu trên $(c/G) \cdot p \cdot q$ phần tử của mỗi nhóm, theo sau là phép co giãn và dịch học được cho từng kênh. Phương pháp này nội suy mượt giữa hai thái cực: $G = 1$ gộp qua mọi kênh và mọi vị trí (tức chuẩn hóa theo tầng không gian ở :numref:`fig_norm_axes`), còn $G = c$ chuẩn hóa riêng từng kênh của từng mẫu, được gọi là *chuẩn hóa theo thực thể* (instance normalization). Các lựa chọn trung gian (thường là $G = 32$) cung cấp đủ số phần tử mỗi nhóm để ước lượng thống kê đáng tin cậy mà không ép những kênh đặc trưng không liên quan phải chia sẻ chung một trung bình và phương sai. Bên dưới, ta kiểm chứng trên một batch gồm 32 tensor (16 kênh, 4 nhóm) rằng mọi lát cắt `(example, group)` đều được đưa về trung bình bằng không và phương sai đơn vị, đồng thời chuẩn hóa riêng mẫu đầu tiên một mình vẫn cho ra kết quả giống hệt như khi chuẩn hóa nó bên trong toàn bộ batch.

<!--en:66985a96-->
Đúng như kỳ vọng, mọi nhóm đều đạt trung bình bằng không và phương sai đơn vị tới mức sai số làm tròn, và đầu ra của mẫu thứ nhất hoàn toàn độc lập với phần còn lại của batch. Sự độc lập này có phải đánh đổi bằng độ chính xác hay không? Ở kích thước batch lớn, mức đánh đổi cực kỳ nhỏ: trên ImageNet với ResNet-50 chạy 32 ảnh mỗi GPU, :citet:`wu2018groupnorm` báo cáo lỗi top-1 là 23.6% cho chuẩn hóa theo batch so với 24.1% cho chuẩn hóa theo nhóm. Thế nhưng khi hạ xuống còn 2 ảnh mỗi GPU, lỗi của chuẩn hóa theo batch vọt lên 34.7% trong khi chuẩn hóa theo nhóm vẫn đứng vững ở 24.1% – đưa chuẩn hóa theo nhóm trở thành lựa chọn tiêu chuẩn cho các mô hình phát hiện vật thể và phân vùng ảnh huấn luyện với batch nhỏ trên mỗi GPU.

<!--en:7737984e-->
### Mạng không dùng tầng chuẩn hóa

<!--en:1d14a901-->
Chuẩn hóa kích hoạt không phải con đường duy nhất để giữ thang tín hiệu ổn định trong các mạng tích chập sâu. *Mạng không dùng tầng chuẩn hóa* (normalizer-free networks, NFNets) :cite:`brock2021nfnet` đã huấn luyện những kiến trúc sâu kiểu ResNet mà không cần một tầng chuẩn hóa nào nhưng vẫn đạt độ chính xác hàng đầu trên ImageNet (tính trong nhóm mô hình chỉ huấn luyện thuần trên ImageNet). Thay vì chuẩn hóa kích hoạt, NFNets trực tiếp chuẩn hóa trọng số của từng hạt nhân, duy trì xuyên suốt quá trình huấn luyện trạng thái cân bằng phương sai mà phép khởi tạo (:numref:`subsec_he_init`) vốn chỉ thiết lập được tại bước số không, đồng thời ghép cặp kỹ thuật này với phép gọt gradient thích nghi theo chuẩn của từng tensor trọng số. Dù ta không lập trình NFNets tại đây, thành công của chúng cung cấp một bằng chứng sáng rõ: việc mạng tích chập sâu vẫn huấn luyện tốt tương đương khi kiểm soát thang tín hiệu thông qua trọng số thay vì kích hoạt củng cố mạnh mẽ quan điểm rằng kiểm soát thang độ lớn chính là nhiệm vụ cốt lõi của một tầng chuẩn hóa.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3391a45d-->
Chuẩn hóa theo batch chuẩn hóa từng đặc trưng của tầng kết nối đầy đủ, hoặc từng kênh của tầng tích chập, bằng kỳ vọng và phương sai của minibatch hiện tại, nối tiếp bởi hệ số co giãn và độ dịch học được. Nhờ giữ tín hiệu truyền xuôi cùng gradient truyền ngược ở thang độ lớn hợp lý và làm các tầng đã chuẩn hóa bất biến với chuẩn trọng số, nó giúp LeNet huấn luyện trơn tru trên dải tốc độ học đỉnh trải từ 0.03 đến 10 (dải rộng gấp 300 lần so với dải gấp 3 lần khi không có nó), dù lời giải thích lý thuyết trọn vẹn cho lợi ích của nó trên mạng sâu vẫn còn bỏ ngỏ. Khi suy luận, chuẩn hóa theo batch chuyển sang dùng các trung bình trượt mũ đã đóng băng của thống kê lúc huấn luyện. Vì việc ghép nối giữa các mẫu đổ vỡ ở kích thước batch cực nhỏ, chuẩn hóa theo tầng và chuẩn hóa theo nhóm tính thống kê gói gọn bên trong từng mẫu riêng lẻ, xóa bỏ cả độ nhạy theo kích thước batch lẫn sự chia tách chế độ huấn luyện–kiểm tra. Trong mục tiếp theo, ta sẽ kết hợp chuẩn hóa theo batch với các kết nối phần dư để đẩy chiều sâu mạng vượt ngưỡng một trăm tầng.

<!--en:2294243a-->
## Bài tập

<!--en:d11bcf56-->
1. **Hệ số điều chỉnh đặt trước chuẩn hóa theo batch.** `BNLeNet` xây dựng bốn tầng được chuẩn hóa mà không dùng hệ số điều chỉnh. Dựa vào :eqref:`eq_batchnorm`, hãy chứng minh rằng việc cộng thêm hệ số điều chỉnh $\mathbf{b}$ ngay trước chuẩn hóa theo batch không làm thay đổi đầu ra ở chế độ huấn luyện lẫn gradient trọng số, và $\partial L / \partial \mathbf{b} = \mathbf{0}$. Điều gì xảy ra với hệ số điều chỉnh như vậy ở chế độ dự đoán?

<!--en:e2e993ff-->
1. [code] **Trần tốc độ học.** Trong phép quét của mục này, `BNLeNet` đã huấn luyện ổn định ở mọi tốc độ đỉnh lên tới 10.
    1. Hãy mở rộng phép quét cho `BNLeNet` lên các tốc độ đỉnh 30, 100 và 300. Quá trình huấn luyện bắt đầu đổ vỡ tại đâu?
    1. Tầng tuyến tính đầu ra là tầng có trọng số duy nhất không đặt chuẩn hóa theo batch theo sau. Hãy kiểm tra xem có phải chính tầng này ấn định mức trần hay không bằng cách cố định tốc độ học của tầng đầu ra ở 0.1 trong khi quét tốc độ đỉnh của các tầng đã chuẩn hóa qua 30, 100 và 300.
    1. Hãy thay các hàm sigmoid trong cả `CosineLeNet` lẫn `BNLeNet` bằng ReLU (dùng khởi tạo He) và lặp lại phép quét tốc độ học. Dải tốc độ học khả dụng của mạng chưa chuẩn hóa thay đổi như thế nào, và vì sao?

<!--en:e4dcb016-->
1. [code] **Trung bình trượt và thống kê tính lại.** Hệ số suy giảm $\rho$ trong :eqref:`eq_bn_running` quyết định số lượng minibatch gần nhất mà thống kê trượt lấy trung bình.
    1. Sau bao nhiêu bước thì trọng số của một minibatch trong trung bình trượt giảm xuống dưới 1% trọng số của minibatch mới nhất ứng với $\rho = 0.9$ và $\rho = 0.99$? Hãy so sánh hai tầm nhìn đó với 469 bước của một epoch Fashion-MNIST.
    1. Hãy huấn luyện `BNLeNet` trong 10 epoch với tốc độ học cố định 0.1 (`d2l.Classifier.configure_optimizers`). Sau mỗi epoch, hãy đánh giá mô hình hai lần: một lần ở chế độ dự đoán dùng trung bình trượt sẵn có, và một lần sau khi tính lại thống kê mới trên 100 minibatch huấn luyện với trọng số đóng băng. Hãy vẽ cả hai đường cong kiểm định cạnh đường cong dùng lịch trình cosin và giải thích khoảng chênh lệch.

<!--en:0090525b-->
1. [code] **Ghép nối trong minibatch.** Vì chuẩn hóa theo batch ghép nối các mẫu trong cùng minibatch, hãy đánh giá một mô hình `BNLeNet` đã huấn luyện trên tập kiểm định theo ba cách (đo chế độ dự đoán trước tiên để các lượt chạy chế độ huấn luyện không ghi đè mất thống kê trượt): (i) chế độ dự đoán, (ii) chế độ huấn luyện với kích thước batch kiểm định bằng 128, và (iii) chế độ huấn luyện với kích thước batch kiểm định bằng 2 (hoặc 1). Hãy giải thích ba mức độ chính xác thu được.

<!--en:79dc5ec7-->
1. [code] **Huấn luyện batch nhỏ: BatchNorm so với GroupNorm/LayerNorm.** ● Hãy xây dựng một biến thể của `BNLeNet` thay `BatchNorm` bằng chuẩn hóa theo nhóm (2 nhóm) sau hai tầng tích chập và chuẩn hóa theo tầng (:numref:`subsec_layer-normalization-in-bn`) sau hai tầng ẩn kết nối đầy đủ. Hãy huấn luyện cả `BNLeNet` lẫn biến thể này trong 2 epoch ở kích thước batch bằng 4 và kích thước batch bằng 128. Độ chính xác kiểm định của từng mô hình thay đổi thế nào khi kích thước batch giảm từ 128 xuống 4, và vì sao?

<!--en:bb9c5cac-->
1. [code] **Lượt truyền ngược của chuẩn hóa theo batch.** ● Vì $\hat{\mu}_\mathcal{B}$ và $\hat{\sigma}^2_\mathcal{B}$ trong :eqref:`eq_batchnorm` phụ thuộc vào mọi phần tử của minibatch nên lượt truyền ngược của chuẩn hóa theo batch ghép nối tất cả $m$ mẫu với nhau.
    1. Hãy tự biến đổi tay công thức gradient $\partial L / \partial x_i$ của hàm mất mát vô hướng $L$ theo từng đầu vào $x_i$ của một tầng chuẩn hóa theo batch 1D, và từ công thức đó chứng minh đồng nhất thức $\sum_{i=1}^m \partial L / \partial x_i = 0$.
    1. Hãy lập trình công thức truyền ngược vừa tìm được và kiểm chứng rằng kết quả khớp với vi phân tự động tới độ chính xác máy.

<!--en:47c258e3-->
[Thảo luận](https://d2l.discourse.group/t/83)

<!--en:53204b95-->
[Thảo luận](https://d2l.discourse.group/t/84)

<!--en:d0e38981-->
[Thảo luận](https://d2l.discourse.group/t/330)

<!--en:035119cf-->
[Thảo luận](https://d2l.discourse.group/t/18005)

<!--en:57d0028c-->
Tầng chuẩn hóa<br>**chuẩn hóa thống kê minibatch · bất biến tỷ lệ và tốc độ học tự ổn định · chế độ huấn luyện so với đánh giá · LayerNorm và GroupNorm**

<!--en:430c6eb6-->
::: {.slide title="Vì sao mạng không chuẩn hóa có tốc độ học rất mong manh"}

<!--en:d6899680-->
[Động lực và sự trôi thang độ lớn]{.kicker}

<!--en:1fb35e28-->
- **Trôi thang độ lớn ở sigmoid và ReLU:** LeNet chững lại tại $\eta = 0.1$ ($\approx 60\%$) và chỉ huấn luyện được trong dải hẹp gấp $3\times$ ($\eta_0 \in [1, 3]$); NiN và GoogLeNet phân kỳ ngay ở $\eta_0 = 0.1$.

<!--en:355c0085-->
- **Khởi tạo chỉ có hiệu lực ở bước 0:** Ngay khi các bước cập nhật gradient làm thay đổi trọng số, thang kích hoạt và gradient giữa các tầng sẽ trôi lệch nhau nếu không được chuẩn hóa chủ động.

<!--en:ab784ce0-->
::: {.slide title="Chuẩn hóa theo batch: chuẩn hóa thống kê trên minibatch"}

<!--en:6f14e397-->
[Công thức toán học]{.kicker}

<!--en:ac889cd0-->
- **Mômen trên minibatch:** $\hat{\mu}_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m x_i$ và $\hat{\sigma}^2_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m (x_i - \hat{\mu}_\mathcal{B})^2$ ($\epsilon = 10^{-5}$).

<!--en:b1a56146-->
- **Khôi phục affine ($\gamma, \beta$):** Hệ số co giãn (khởi tạo $1$) và độ dịch (khởi tạo $0$) học được cho từng đặc trưng giúp bảo toàn năng lực biểu diễn.

<!--en:19d8c7d8-->
::: {.slide title="Ví dụ chuẩn hóa cụ thể và vì sao hệ số điều chỉnh trước BN triệt tiêu"}

<!--en:b8b322d9-->
[Bất biến với biến đổi affine]{.kicker}

<!--en:a24eef5e-->
- **Bất biến với dịch chuyển và co giãn:** $(2, 4, 6, 8)$, $(20, 40, 60, 80)$ và $(102, 104, 106, 108)$ đều chuẩn hóa về đúng $(-1.34, -0.45, 0.45, 1.34)$.

<!--en:e0ad67ea-->
- **Vì sao đặt `bias=False` trước BN:** Trong $x_i = \mathbf{w}^\top \mathbf{h}_i + b$, hệ số điều chỉnh $b$ làm dịch $\hat{\mu}_\mathcal{B}$ thêm $+b$ rồi triệt tiêu hoàn toàn trong hiệu $x_i - \hat{\mu}_\mathcal{B}$ ($\partial L / \partial b = 0$).

<!--en:d718880e-->
::: {.slide title="Tính bất biến theo tỷ lệ và tốc độ học tự ổn định"}

<!--en:4fa35305-->
[Lý thuyết tối ưu hóa]{.kicker}

<!--en:6234647c-->
- **Gradient trực giao ($\mathbf{w}^\top \mathbf{g} = 0$):** Theo định lý Pythagoras, $\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$.

<!--en:27414d8a-->
- **Tốc độ học tự ổn định:** $\eta$ lớn làm tăng $\|\mathbf{w}\|$, từ đó tự động giảm biên độ các gradient kế tiếp theo tỷ lệ $1/\|\mathbf{w}\|$.

<!--en:1b3a4b35-->
::: {.slide title="Chuẩn hóa theo batch ở tầng kết nối đầy đủ so với tầng tích chập"}

<!--en:80a97033-->
[Tính đẳng biến không gian]{.kicker}

<!--en:3bbb8e85-->
- **Tầng kết nối đầy đủ ($m \times d$):** Gộp thống kê dọc trục `0` ($m$ mẫu trên mỗi đặc trưng, kích thước $1 \times d$).

<!--en:c8cc1b00-->
- **Tầng tích chập ($m$ mẫu, $c$ kênh, $p \times q$ điểm ảnh):** Gộp thống kê trên cả trục batch lẫn hai trục không gian ($m \cdot p \cdot q$ giá trị mỗi kênh, mỗi kênh một bộ thống kê) nhằm bảo toàn tính đẳng biến tịnh tiến không gian ($100{,}352$ giá trị/kênh ở Conv1 của LeNet).

<!--en:46d80023-->
::: {.slide title="Chế độ huấn luyện so với chế độ dự đoán và trung bình trượt"}

<!--en:e2c40921-->
[Hai chế độ thực thi]{.kicker}

<!--en:8111d88a-->
- **Tách biệt huấn luyện và đánh giá:** Lúc huấn luyện dùng thống kê batch tức thời $(\hat{\mu}_\mathcal{B}, \hat{\sigma}^2_\mathcal{B})$ và cập nhật bộ đệm trượt; lúc đánh giá đóng băng $(\hat{\mu}, \hat{\sigma}^2)$ để chấm điểm tất định ở $N=1$.

<!--en:a923807b-->
- **Cạm bẫy:** Các tầng BatchNorm trong framework đều gọi trọng số trộn là `momentum`, nhưng nơi thì định nghĩa nó là $1-\rho$ (ví dụ $0.1$), nơi lại định nghĩa là $\rho$ (ví dụ $0.9$), nên ta luôn truyền giá trị tường minh khi mặc định khác nhau.

<!--en:9a2c3acb-->
::: {.slide title="Lập trình chuẩn hóa theo batch từ đầu"}

<!--en:c8bf2621-->
[Lập trình từ đầu]{.kicker}

<!--en:16345209-->
Hàm `batch_norm` của ta rẽ nhánh theo `training`, gộp thống kê trên trục `0` cho tầng kết nối đầy đủ và các trục `(0, 2, 3)` (hoặc `(0, 1, 2)` ở bố cục kênh nằm cuối) cho tầng tích chập:

<!--en:9e945765-->
::: {.slide title="Lập trình tầng BatchNorm có trạng thái"}

<!--en:e36546be-->
[Tham số huấn luyện so với bộ đệm trượt]{.kicker}

<!--en:857d6950-->
`BatchNorm` tách riêng `gamma`, `beta` học được khỏi hai bộ đệm trượt `moving_mean`, `moving_var`:

<!--en:4f9f2937-->
::: {.slide title="Kiểm chứng đối chiếu với tầng tích hợp sẵn của framework"}

<!--en:1b718c47-->
[Kiểm chứng số học]{.kicker}

<!--en:bc7266f6-->
::: {.slide title="Đưa chuẩn hóa theo batch vào LeNet (BNLeNet)"}

<!--en:0854bfd4-->
[Lập trình súc tích]{.kicker}

<!--en:87676cc6-->
Đặt BatchNorm trước bốn hàm sigmoid ẩn của LeNet chỉ cộng thêm $226$ tham số vào $61{,}706$ tham số sẵn có:

<!--en:f9435a20-->
::: {.slide title="Vì sao suy giảm cosin làm ổn định các thống kê trượt"}

<!--en:224db193-->
[Tương tác giữa lịch trình và thống kê trượt]{.kicker}

<!--en:e1d844af-->
So sánh `CosineLeNet` và `BNLeNet` qua 10 epoch ở tốc độ học đỉnh $\eta_0 = 0.1$ cho thấy cả tốc độ hội tụ nhanh hơn lẫn lý do suy giảm tốc độ học là thiết yếu đối với chuẩn hóa theo batch:

<!--en:9dc5b527-->
- **Hội tụ ngay tức khắc tại $\eta_0 = 0.1$:** LeNet thuần kẹt ở mức đoán mò (10%) suốt nhiều epoch và kết thúc quanh $\approx 60\%$, trong khi `BNLeNet` vượt $70\%$ ngay ở epoch 1 và đạt **$\approx 88\%$**.

<!--en:d74675bf-->
- **Xóa bỏ độ trễ thống kê trượt:** Dưới mức $\eta = 0.1$ không đổi, trọng số liên tục nhảy mạnh trong khi trung bình trượt trễ khoảng $\sim 10$ bước, gây ra những cú sụt 10 điểm trên tập kiểm định. Hạ mượt $\eta_t \to 0$ giúp trọng số lắng đọng để $(\hat{\mu}, \hat{\sigma}^2)$ khóa chặt vào mạng cuối cùng.

<!--en:993a9787-->
::: {.slide title="Dải tốc độ học khả dụng rộng gấp 300 lần"}

<!--en:50374458-->
[Bất biến tỷ lệ thực nghiệm]{.kicker}

<!--en:bd00240a-->
Quét tốc độ học đỉnh $\eta_0 \in \{0.03, 0.1, 0.3, 1, 3, 10\}$ qua 10 epoch xác nhận dự đoán tự ổn định nhờ bất biến theo tỷ lệ:

<!--en:ee5c1d97-->
- **LeNet chưa chuẩn hóa (dải $3\times$):** Chỉ thành công trong cửa sổ hẹp quanh $\eta_0 \in [1, 3]$ ($84\text{--}87\%$); dưới $1$ gradient quá yếu, còn tại $10$ các lần chạy trở nên thất thường hoặc kẹt ở mức đoán mò.

<!--en:3b88f3fe-->
- **`BNLeNet` có chuẩn hóa (dải $300\times$):** Vượt $\approx 85\%$ tại **mọi** tốc độ đỉnh từ $0.03$ đến $10$, chạm mức $\approx 91\%$ với $\eta_0 \ge 1$ (chỉ bị giới hạn ở tốc độ cao hơn nữa bởi tầng tuyến tính đầu ra cuối cùng không được chuẩn hóa).

<!--en:85f544ff-->
::: {.slide title="Khi thống kê batch thất bại: batch nhỏ và dữ liệu chuỗi"}

<!--en:cb93cc31-->
[Giới hạn của ghép nối minibatch]{.kicker}

<!--en:94305245-->
- **Sụp đổ ở micro-batch ($m \le 2$):** Trong tầng kết nối đầy đủ tại $m=1$, $x_1 = \hat{\mu}_\mathcal{B} \implies \textrm{BN}(x_1) \equiv \beta$ (gradient bằng 0). Trên ImageNet với 2 ảnh/GPU, lỗi của ResNet-50 dùng BN vọt từ $23.6\%$ lên **$34.7\%$**.

<!--en:554f16a8-->
- **Lệch pha huấn luyện–kiểm tra và chuỗi:** Thống kê trượt dễ bị trôi khi tinh chỉnh chuyển miền, còn chuỗi tự hồi quy nhân quả không thể gộp thống kê xuyên qua các token tương lai hay các mẫu khác.

<!--en:47f93a49-->
::: {.slide title="Chuẩn hóa theo tầng, theo nhóm và theo thực thể"}

<!--en:4de0874f-->
[Chuẩn hóa trên từng mẫu đơn]{.kicker}

<!--en:1032c542-->
Mọi bộ chuẩn hóa thay thế đều áp dụng đúng công thức $\gamma (x - \hat{\mu})/\sqrt{\hat{\sigma}^2 + \epsilon} + \beta$ nhưng tính $(\hat{\mu}, \hat{\sigma}^2)$ *gói gọn bên trong từng mẫu độc lập* (không gộp qua trục $N$):

<!--en:e54f0cf6-->
- **Chuẩn hóa theo tầng (LN):** Chuẩn hóa bên trong một mẫu qua toàn bộ các kênh/đặc trưng (trong Transformer và ConvNeXt là qua $C$ kênh tại từng vị trí token hoặc điểm ảnh riêng lẻ).

<!--en:e4885e2f-->
- **Chuẩn hóa theo nhóm (GN):** Chia $C$ kênh thành $G$ nhóm (thường chọn $G=32$) rồi gộp thống kê trên $(C/G) \times H \times W$ cho từng mẫu.

<!--en:9a7d90b8-->
- **Chuẩn hóa theo thực thể (IN):** Giới hạn khi $G = C$, chuẩn hóa riêng từng bản đồ không gian $(N, C)$ trên mặt phẳng $H \times W$.

<!--en:0da434fa-->
::: {.slide title="Chuẩn hóa theo nhóm giữ vững độ chính xác ở mức 2 ảnh mỗi GPU"}

<!--en:9ea88d7b-->
[Độc lập với kích thước batch]{.kicker}

<!--en:c304e362-->
Kiểm chứng `GroupNorm` bằng mã nguồn và trên ImageNet giải thích vì sao các bộ chuẩn hóa đơn mẫu không cần trung bình trượt và không bao giờ suy giảm ở kích thước batch nhỏ:

<!--en:2cfcf3f3-->
- **Bất biến tuyệt đối trên từng mẫu đơn:** Tính `gn(X[:1])` cho ra tensor giống hệt `gn(X)[:1]` (không hề có chia tách huấn luyện/đánh giá).

<!--en:6f56dd9b-->
- **Lỗi top-1 của ResNet-50 trên ImageNet (Wu và He, 2018):**
  - Tại **32 ảnh/GPU:** BatchNorm $23.6\%$ so với GroupNorm $24.1\%$ (BN nhỉnh hơn $0.5\%$ nhờ nhiễu điều chuẩn từ minibatch).
  - Tại **2 ảnh/GPU:** BatchNorm vọt lỗi lên **$34.7\%$**, trong khi GroupNorm giữ nguyên ở **$24.1\%$**.

<!--en:c4df3146-->
::: {.slide title="Mạng không dùng tầng chuẩn hóa và chuẩn hóa trực tiếp trọng số"}

<!--en:a43607cf-->
[Kiểm soát thang độ lớn thay thế]{.kicker}

<!--en:5a3958a2-->
- **NFNets (Brock và cộng sự, 2021):** Chuẩn hóa trực tiếp trọng số bộ lọc và áp dụng gọt gradient thích nghi ($\|\mathbf{G}_l\|_F / \|\mathbf{W}_l\|_F \le \lambda$).

<!--en:2eec1f98-->
- **Bài học rút ra:** Khẳng định rằng duy trì thang độ lớn tín hiệu qua chiều sâu chính là vai trò cốt lõi của chuẩn hóa.

<!--en:bf7bbaf0-->
::: {.slide title="Kiểm tra khái niệm: trục chuẩn hóa, bộ đệm và lỗi đánh giá"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:aaceeb94-->
Hãy giải ba bài toán chuẩn hóa cụ thể sau:

<!--en:94b02109-->
1. **Số phần tử gộp cho mỗi trung bình:** Một tầng tích chập có $N = 16$ mẫu, $C = 64$ kênh và $H \times W = 32 \times 32$ vị trí không gian. Có bao nhiêu kích hoạt vô hướng được lấy trung bình để tính ra một giá trị $\hat{\mu}$ trong (a) chuẩn hóa theo batch 2D, (b) chuẩn hóa theo nhóm ($G = 16$) và (c) chuẩn hóa theo tầng trên kênh tại từng điểm ảnh (như ở ConvNeXt)?

<!--en:06591bb6-->
2. **Tham số huấn luyện so với bộ đệm:** Một tầng chuẩn hóa theo batch 2D gồm 64 kênh cộng thêm bao nhiêu tham số huấn luyện được và bao nhiêu bộ đệm trượt không huấn luyện?

<!--en:f668323d-->
3. **Chế độ huấn luyện tại $N=1$:** Điều gì xảy ra nếu bạn vô tình đánh giá một mạng kết nối đầy đủ dùng chuẩn hóa theo batch 1D ở chế độ huấn luyện với kích thước batch $N=1$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:92f01a3e-->
1. **(a) BatchNorm:** gộp trên $(N, H, W) \implies 16 \cdot 32 \cdot 32 = 16{,}384$ phần tử. **(b) GroupNorm($G=16$):** gộp trên $(C/G, H, W) = (4, 32, 32) \implies 4{,}096$ phần tử. **(c) LayerNorm theo điểm ảnh:** gộp trên $C \implies 64$ phần tử.

<!--en:bd9a94bf-->
2. **128 tham số huấn luyện được** ($\gamma, \beta \in \mathbb{R}^{64}$) và **128 bộ đệm không huấn luyện** (`moving_mean`, `moving_var` $\in \mathbb{R}^{64}$).

<!--en:c9a2bc81-->
3. Mọi đặc trưng đều bằng đúng trung bình của chính nó ($x_1 - \hat{\mu}_\mathcal{B} = 0$), khiến mọi tầng chuẩn hóa đều xuất hằng số $\beta$ bất kể ảnh đầu vào là gì (hoặc ném ngoại lệ `ValueError` của framework).

<!--en:af89cf6a-->
::: {.slide title="Tóm tắt: các ý chính về tầng chuẩn hóa"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:d137458d-->
- **BatchNorm (BN):** Gộp $(N, H, W)$ cho từng kênh $C$; dùng thống kê trượt $(\hat{\mu}, \hat{\sigma}^2)$ lúc đánh giá và gộp được vào trọng số tích chập ($N \ge 16$).

<!--en:4914ee94-->
- **GroupNorm (GN, $G=32$):** Gộp $(C/G, H, W)$ trên từng mẫu $N$; độc lập kích thước batch cho phát hiện vật thể/phân vùng ảnh ($N=1\text{--}2$).

<!--en:94e5df68-->
- **LN theo điểm ảnh và InstanceNorm:** LN gộp $(C,)$ tại từng token/điểm ảnh (ViT, ConvNeXt); IN gộp $(H, W)$ trên từng kênh (chuyển đổi phong cách).
