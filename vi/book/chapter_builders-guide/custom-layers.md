<!--en:6c8090c7-->
# Tầng và hàm tùy chỉnh

<!--en:113b57c0-->
Thư viện dựng sẵn của một framework học sâu bao quát những tầng tiêu chuẩn mà ai cũng cần từ hôm qua: phép chiếu tuyến tính, hàm kích hoạt, dropout. Tuy nhiên, nghiên cứu luôn vận động nhanh hơn chu kỳ phát hành phần mềm, và một tầng mới được đề xuất có thể mất hàng năm trời mới xuất hiện trong các thư viện chính thức. *RMSNorm*, một tầng chuẩn hóa co giãn lại mỗi vector kích hoạt về độ lớn căn trung bình bình phương đơn vị, là một ví dụ điển hình: được công bố năm 2019 :cite:`Zhang.Sennrich.2019`, phải mất nhiều năm sau tầng này mới có mặt trong các thư viện tầng tiêu chuẩn. Cho tới lúc đó, mọi mã nguồn muốn dùng RMSNorm đều phải tự lập trình bằng tay hoặc nhập một phiên bản của bên thứ ba. Để hoạt động trơn tru như một tầng dựng sẵn hạng nhất, bất kỳ tầng tùy chỉnh nào ta viết ra cũng phải khớp nối liền mạch vào framework: tham số của nó phải tới tay bộ tối ưu, trạng thái của nó phải tuần tự hóa được vào bản checkpoint và di chuyển được sang GPU, đồng thời nó phải lắp vừa vào các bộ chứa tuần tự hay tùy chỉnh bên cạnh những tầng dựng sẵn.

<!--en:9beb757b-->
Đôi khi rào cản hoàn toàn không nằm ở phép tính truyền xuôi mà lại nằm ở đạo hàm của nó. Để nhồi gọn một mô hình 8 tỷ tham số (:numref:`sec_model_construction`) vào bộ nhớ hạn hẹp, người làm thực hành thường lượng tử hóa trọng số xuống số nguyên 4-bit, cắt giảm dung lượng lưu trữ xuống chỉ còn 4 GB (bằng một phần tư so với dấu phẩy động 16-bit). Việc lượng tử hóa một mô hình đã huấn luyện xong không cần tới gradient. Nhưng *huấn luyện* với các trọng số bị lượng tử hóa ngay trong lượt truyền xuôi thì có, và phép làm tròn chính là vật cản: đạo hàm của nó bằng không hầu khắp nơi, khiến mọi trọng số bị lượng tử hóa trong lượt truyền xuôi đều nhận gradient bằng không và ngừng học.

<!--en:108a220e-->
Trong mục này, ta xây dựng cả hai kiểu mở rộng trên. Vì mọi thao tác của framework (tối ưu hóa, lưu checkpoint và di chuyển thiết bị) đều duyệt qua các trạng thái đã đăng ký trên cây mô-đun (:numref:`sec_model_construction`), việc kế thừa lớp mô-đun cơ sở và đăng ký các tensor của ta là tất cả những gì cần làm để một tầng tùy chỉnh tự động tham gia trọn vẹn vào hệ sinh thái đó. Ta sẽ lần lượt đi qua bốn ví dụ cụ thể: một tầng phi trạng thái, `RMSNorm` có tham số học được, một tầng đặc trưng ngẫu nhiên nắm giữ các bộ đệm cố định không huấn luyện, và một lượt truyền ngược tùy chỉnh *ước lượng truyền thẳng* (straight-through estimator) cho phép gradient chảy xuyên qua phép làm tròn.

<!--en:fce2e222-->
## Tầng không có tham số

<!--en:3d5a6aa1-->
Ta bắt đầu với tầng tùy chỉnh đơn giản nhất có thể: một tầng hoàn toàn không lưu giữ trạng thái nào. `CenteredLayer` trừ đi trung bình toàn cục khỏi tensor đầu vào của nó. Để xây dựng tầng này, ta kế thừa lớp mô-đun cơ sở của framework và chỉ cần lập trình lượt truyền xuôi.

<!--en:4ea1c8fb-->
Vector `[1, 2, 3, 4, 5]` có trung bình bằng 3, nên `CenteredLayer` dịch nó về dải từ $-2$ đến $2$:

<!--en:5939ba1c-->
Vì `CenteredLayer` dùng chung đúng giao diện mô-đun như các tầng dựng sẵn, ta có thể đặt nó trực tiếp vào một bộ chứa tuần tự ngay sau một tầng tuyến tính để quy tâm các đầu ra. Giá trị trung bình thu được về lý thuyết phải triệt tiêu; trong số học dấu phẩy động, việc thấy một phần dư cực nhỏ cỡ $10^{-8}$ hoặc nhỏ hơn chỉ là sai số làm tròn thông thường chứ không phải lỗi.

<!--en:aa9687f2-->
Tầng `Dense` đặt cạnh tầng của ta có tham số, nên bộ chứa cần được gọi `initialize()` trước lần chạy đầu tiên.

<!--en:23fc7cf7-->
NNX khởi tạo các tham số của `Linear` ngay trong hàm tạo, nên ta truyền cả hai bề rộng tại đó.

<!--en:102c9ddf-->
## Tầng có tham số

<!--en:22f2a493-->
Trong :numref:`sec_numerical_stability`, ta đã thấy thang độ lớn của các giá trị kích hoạt có thể bị trôi dần theo độ sâu tùy thuộc vào trọng số các tầng. Một *tầng chuẩn hóa* loại bỏ độ nhạy đó bằng cách co giãn mỗi vector kích hoạt về một độ lớn được kiểm soát và trao cho mạng một tham số tỷ lệ học được để tự điều chỉnh. Ta sẽ khảo sát sâu họ tầng này bắt đầu từ :numref:`sec_batch_norm`; tại đây, ta lập trình thành viên gọn sáng nhất của họ đó là *RMSNorm*.

<!--en:bb93ce31-->
### RMSNorm

<!--en:96e0926e-->
Cho vector đầu vào $\mathbf{x} \in \mathbb{R}^d$ có căn trung bình bình phương $\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$, RMSNorm chia $\mathbf{x}$ cho giá trị RMS của nó rồi nhân tỷ lệ theo từng phần tử với một vector *hệ số khuếch đại* (gain) học được $\mathbf{g} \in \mathbb{R}^d$:

<!--en:7cb19041-->
Một hằng số nhỏ $\epsilon$ (chẳng hạn $10^{-6}$) giúp bảo vệ khỏi phép chia cho số không. Khi khởi tạo $\mathbf{g}$ bằng $\mathbf{1}$, đầu ra luôn có căn trung bình bình phương xấp xỉ bằng 1 bất kể thang độ lớn của đầu vào. Ví dụ, với $\mathbf{x} = (3, 4)$, trung bình bình phương là $(9 + 16)/2 = 12.5$ và RMS bằng $3.536$, cho kết quả $(0.849, 1.131)$, và khi nhân phóng đại đầu vào lên thành $(300, 400)$ ta vẫn thu được chính xác cùng đầu ra đó. Về mặt hình học (:numref:`fig_bg_rmsnorm`), RMSNorm bảo toàn hướng của $\mathbf{x}$ đồng thời chiếu nó lên mặt cầu bán kính $\sqrt{d}$, sau đó $\mathbf{g}$ kéo giãn từng trục tọa độ.

<!--en:a452fff6-->
![RMSNorm trong không gian hai chiều. Bên trái: với hệ số khuếch đại bằng 1, mọi đầu vào (màu xanh dương) trượt dọc theo tia nối từ gốc tọa độ lên đường tròn bán kính $\sqrt{2}$ (màu cam); hai đầu vào nằm trên cùng một tia có độ dài 0.6 và 2.9 cùng đáp xuống một điểm duy nhất. Bên phải: hệ số khuếch đại $\mathbf{g} = (1.5, 0.5)$ kéo đường tròn thành hình elip có các bán trục $1.5\sqrt{2}$ và $0.5\sqrt{2}$.](../img/bg-rmsnorm.svg)

<!--en:9133da9f-->
RMSNorm tinh gọn hóa *chuẩn hóa theo tầng* (layer normalization) :cite:`Ba.Kiros.Hinton.2016`, phép toán vốn trừ thêm giá trị trung bình của từng mẫu (giống như `CenteredLayer` áp dụng trên từng hàng) và cộng thêm hệ số điều chỉnh học được sau bước co giãn. Zhang và Sennrich chỉ ra rằng việc lược bỏ bước trừ trung bình hiếm khi làm giảm chất lượng mà lại tiết kiệm tính toán; đó là lý do nhiều mô hình ngôn ngữ hiện đại, bao gồm Llama 3 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` (:numref:`sec_model_construction`), sử dụng RMSNorm xuyên suốt toàn mạng.

<!--en:b43cd0c3-->
Vì $\mathbf{g}$ cần được huấn luyện, tầng đăng ký nó làm một tham số (:numref:`sec_parameters`); phần còn lại của mã lập trình bám sát trực tiếp công thức toán học.

<!--en:6f6bb63d-->
Trong Gluon, việc gán một đối tượng `gluon.Parameter` vào thuộc tính sẽ đăng ký tham số đó. Tham số được khai báo kèm tên, kích thước và bộ khởi tạo; mảng dữ liệu của nó được cấp phát khi `initialize()` chạy, và lượt truyền xuôi lấy bản sao nằm trên thiết bị của đầu vào thông qua `data(X.device)`.

<!--en:d0bec796-->
Trong PyTorch, việc gán một tensor được bọc trong `nn.Parameter` vào thuộc tính của mô-đun sẽ tự động đăng ký nó.

<!--en:853b1c21-->
Trong Keras, phương thức `add_weight` tạo và đăng ký một biến. Ta gọi nó bên trong phương thức `build` (chạy ở lần gọi đầu tiên ngay khi biết kích thước đầu vào), nhờ vậy tầng của ta không cần khai báo trước bề rộng.

<!--en:c9e19d33-->
Trong NNX, việc gán một mảng được bọc trong `nnx.Param` vào thuộc tính sẽ biến nó thành tham số của mô-đun.

<!--en:5245170c-->
Ta kiểm tra `RMSNorm` trên $(3, 4)$ và trên vector được nhân gấp 100 lần $(300, 400)$; cả hai hàng đều phải ánh xạ về $(0.849, 1.131)$:

<!--en:4e246375-->
### Đăng ký vào cây mô-đun

<!--en:d2329f3e-->
Vì sao nên gói RMSNorm vào một lớp con của mô-đun thay vì gọi một hàm thuần túy đi kèm tensor hệ số khuếch đại rời bên ngoài? Bởi việc đăng ký vào mô-đun tự động trao cho tầng tùy chỉnh của ta đủ cả bốn năng lực của các tầng dựng sẵn: được bộ tối ưu tự động tìm thấy tham số, kết hợp linh hoạt bên trong các bộ chứa, tuần tự hóa vào checkpoint và di chuyển giữa các thiết bị (:numref:`sec_model_construction`, :numref:`sec_parameters`). Ta kiểm chứng toàn diện quy trình này bằng cách kẹp `RMSNorm` vào giữa hai tầng tuyến tính, thực hiện một bước cập nhật gradient để hệ số khuếch đại dịch chuyển khỏi vector toàn số một, rồi sao chép toàn bộ trạng thái sang một bản sao vừa khởi tạo mới; sau bước đó cả hai mô hình phải xuất ra kết quả giống hệt nhau (:numref:`sec_read_write` mở rộng cơ chế này sang lưu checkpoint trên ổ đĩa).

<!--en:f755d2ea-->
Đúng như kỳ vọng, hệ số khuếch đại cập nhật rời khỏi giá trị một và bản sao khớp từng bit với mô hình đã huấn luyện mà không cần viết thêm bất kỳ mã khuôn mẫu dư thừa nào bên trong `RMSNorm` ngoài dòng đăng ký `self.gain`.

<!--en:f0a7369f-->
### Đối chiếu với bản lập trình sẵn của framework

<!--en:6765297f-->
Vượt qua các phép kiểm tra tích hợp chỉ chứng minh rằng tầng của ta cắm đúng chuẩn vào framework, chứ chưa chứng minh công thức toán bên trong không có lỗi. Bất cứ khi nào thư viện đã cung cấp phiên bản gốc tương đương, việc đối chiếu tầng tự viết với phiên bản gốc bằng các trọng số không tầm thường luôn mang lại một phép kiểm tra tính đúng đắn số học tức thì.

<!--en:8e4bad43-->
Gluon có sẵn `nn.LayerNorm` nhưng chưa tích hợp RMSNorm dựng sẵn, nên lớp `RMSNorm` tùy chỉnh của ta chính là bản lập trình để sử dụng.

<!--en:f68182cb-->
Ta gán một vector hệ số khuếch đại không tầm thường (`linspace(0.5, 1.5, 8)`) cho cả `RMSNorm` tự viết lẫn `nn.RMSNorm` gốc của thư viện và xác nhận đầu ra của chúng khớp nhau:

<!--en:29091cf2-->
Ta gán một vector hệ số khuếch đại không tầm thường (`linspace(0.5, 1.5, 8)`) cho cả `RMSNorm` tự viết lẫn `tf.keras.layers.RMSNormalization` gốc của thư viện và xác nhận đầu ra của chúng khớp nhau:

<!--en:25f896ce-->
Ta gán một vector hệ số khuếch đại không tầm thường (`linspace(0.5, 1.5, 8)`) cho cả `RMSNorm` tự viết lẫn `nnx.RMSNorm` gốc của thư viện và xác nhận đầu ra của chúng khớp nhau:

<!--en:ae3304f5-->
Bất cứ khi nào tầng dựng sẵn của thư viện khớp đúng đặc tả bạn cần, hãy ưu tiên dùng nó trong môi trường triển khai thực tế để hưởng lợi từ khả năng bảo trì và tốc độ của các kernel hợp nhất; chỉ viết tầng tùy chỉnh cho những phép toán mới hoặc những biến tấu mà thư viện chưa hỗ trợ.

<!--en:27ce4ae6-->
## Tầng có trạng thái cố định

<!--en:03ff3ec5-->
Một số tầng phụ thuộc vào những mảng dữ liệu không được học qua hạ gradient mà cũng không được tính lại từ đầu ở mỗi lần gọi: chúng chỉ được sinh một lần duy nhất lúc khởi tạo và phải giữ cố định suốt vòng đời của mô hình. Một ví dụ kinh điển là tầng *đặc trưng ngẫu nhiên* (random features) :cite:`Rahimi.Recht.2007`, chiếu một minibatch $\mathbf{X}$ qua ma trận chuẩn tắc cố định $\mathbf{W} \in \mathbb{R}^{d \times D}$, dịch đi các pha ngẫu nhiên $\mathbf{b} \in \mathbb{R}^D$ rút đều từ $[0, 2\pi]$, rồi lấy hàm cosin theo từng phần tử:

<!--en:4a230b3d-->
Mỗi hàng của $\mathbf{Z}$ cung cấp $D$ đặc trưng phi tuyến cố định; đáng chú ý là ngay cả khi không bao giờ cập nhật $\mathbf{W}$ hay $\mathbf{b}$, chỉ cần đặt một tầng tuyến tính khả huấn duy nhất lên trên cũng đủ xấp xỉ các hàm phi tuyến phong phú.

<!--en:a8ff0aeb-->
Giống hệt các thống kê tích lũy trong `Standardizer` (:numref:`subsec_params_buffers`), $\mathbf{W}$ và $\mathbf{b}$ phải giữ cố định trong suốt quá trình tối ưu nhưng vẫn phải đi theo mô hình vào các bản checkpoint và di chuyển qua các thiết bị. Do đó ta đăng ký chúng dưới dạng bộ đệm (buffer):

<!--en:a2a5cc02-->
Bây giờ ta đưa `RandomFeatures` vào thử nghiệm bằng cách khớp hàm $y = \sin(3x)$ trên 100 điểm cách đều trong đoạn $[-2, 2]$, sử dụng 500 đặc trưng ngẫu nhiên nối vào một tầng tuyến tính duy nhất được huấn luyện bằng Adam. Vì $\mathbf{W}$ và $\mathbf{b}$ được đăng ký làm bộ đệm chứ không phải tham số, khi giao toàn bộ mô hình cho bộ tối ưu thì chỉ có đầu tuyến tính được cập nhật:

<!--en:09f4acb5-->
Tổ hợp học được bám sát hàm $\sin(3x)$, kéo sai số bình phương trung bình xuống dưới 0.01 (so với mức 0.5 của đường cơ sở hằng số không).

<!--en:1ccef5ce-->
Hãy quan sát điều xảy ra nếu bản checkpoint chỉ lưu lại riêng đầu tuyến tính đã huấn luyện: một mô hình mới được khởi tạo sẽ rút ngẫu nhiên một cặp $\mathbf{W}$ và $\mathbf{b}$ hoàn toàn khác, đưa vào tầng tuyến tính những đặc trưng mà nó chưa từng nhìn thấy. Dưới đây ta so sánh việc chỉ khôi phục đầu tuyến tính với việc khôi phục toàn bộ trạng thái bao gồm cả các bộ đệm:

<!--en:6fd9c038-->
Chỉ nạp trọng số tuyến tính khiến MSE bùng nổ hơn hai bậc độ lớn (không khá hơn dự đoán hằng số không), trong khi việc khôi phục đầy đủ trạng thái kèm bộ đệm lấy lại chính xác đường khớp đã huấn luyện.

<!--en:6ac608ef-->
Chính cơ chế bộ đệm này được dùng để lưu các bảng không huấn luyện và thống kê tích lũy xuyên suốt các chương sau, chẳng hạn như trung bình trượt và phương sai trượt của chuẩn hóa theo batch (:numref:`sec_batch_norm`).

<!--en:3018e5db-->
## Hàm có gradient tùy chỉnh

<!--en:ef8a0dc2-->
Cho tới đây ta mới chỉ viết lượt truyền xuôi và phó thác cho vi phân tự động cung cấp lượt truyền ngược. Autograd lấy đạo hàm mọi phép toán một cách trung thực tuyệt đối, nhưng đôi khi chính sự trung thực ấy lại cản đường ta. Hãy quay lại ví dụ lượng tử hóa 4-bit ở đầu mục: phép làm tròn trọng số thành số nguyên trong lượt truyền xuôi là một hàm hằng từng khúc nên đạo hàm thực của nó bằng không hầu khắp nơi, bỏ lại mọi trọng số đứng sau bước làm tròn với gradient bằng không:

<!--en:c7d93d64-->
TensorFlow khai báo phép làm tròn là không khả vi, nên nếu thiếu đối số `unconnected_gradients` thì băng ghi sẽ trả về `None`; đối số này yêu cầu trả về đúng các giá trị không mà giải tích quy định.

<!--en:3dc0468a-->
Về mặt toán học, gradient bằng không là hoàn toàn chính xác; nhưng về mặt thực hành, nó làm quá trình học đứng khựng lại ngay tức khắc. *Ước lượng truyền thẳng* (STE) :cite:`Bengio.Leonard.Courville.2013` vượt qua trở ngại này bằng cách tách rời hai chiều tính toán: lượt truyền xuôi vẫn làm tròn về số nguyên, còn lượt truyền ngược giả vờ như phép làm tròn là hàm đồng nhất và truyền nguyên vẹn gradient từ phía sau đi qua (đạo hàm bằng 1). Dù cố ý *không* dùng đạo hàm thực, kỹ thuật này hoạt động rất hiệu quả trong thực tế vì hàm bậc thang $\textrm{round}(x)$ không bao giờ lệch quá $1/2$ so với đường đồng nhất (:numref:`fig_bg_ste`). Do autograd không thể tự bịa ra một đạo hàm đại diện khác với hàm truyền xuôi, ta phải cung cấp tường minh quy tắc truyền ngược.

<!--en:e5146107-->
![Ước lượng truyền thẳng. Truyền xuôi: hàm bậc thang round(x) luôn bám gần đường đồng nhất (nét đứt). Truyền ngược: đạo hàm thực của phép làm tròn bằng không hầu khắp nơi; bộ ước lượng thay bằng đạo hàm của ánh xạ đồng nhất là 1.](../img/bg-ste.svg)

<!--en:2ee77b5e-->
Trong Gluon, công cụ sử dụng là một lớp con của `autograd.Function` với hai chiều tính toán là hai phương thức:

<!--en:c98f8612-->
Trong PyTorch, công cụ sử dụng là một lớp con của `torch.autograd.Function` với hai chiều tính toán là hai phương thức tĩnh:

<!--en:49b5cb73-->
Trong TensorFlow, công cụ sử dụng là bộ trang trí `@tf.custom_gradient`: hàm được trang trí trả về đầu ra kèm theo quy tắc truyền ngược của nó:

<!--en:454a60d8-->
Trong JAX, công cụ sử dụng là `jax.custom_vjp`, gắn một quy tắc truyền ngược viết tay (tích vector–Jacobi) vào một hàm thông thường:

<!--en:2b660eb1-->
Hãy khởi tạo một thể hiện `RoundSTE()` mới ở mỗi lần gọi (mỗi thể hiện `Function` chỉ dùng một lần); nếu `backward` cần các tensor từ lượt truyền xuôi, hãy lưu chúng bằng `self.save_for_backward`.

<!--en:43efd269-->
Luôn gọi qua `RoundSTE.apply(X)` (gọi trực tiếp `forward` sẽ bỏ qua bước đăng ký với autograd); nếu `backward` cần các tensor của lượt truyền xuôi, hãy lưu chúng bằng `ctx.save_for_backward`.

<!--en:2b442889-->
`@tf.custom_gradient` trả về cặp `(output, grad_fn)`, trong đó bao đóng bên trong `grad(upstream)` có thể bắt giữ bất kỳ tensor truyền xuôi nào từ phạm vi bao ngoài.

<!--en:68796c57-->
`round_ste_fwd` trả về `(output, residuals)` (dùng `None` khi không cần lưu giá trị truyền xuôi), còn `round_ste_bwd(residuals, grad_output)` trả về bộ một phần tử `(grad_output,)` khớp với số đối số đầu vào.

<!--en:03a6e364-->
Ta kiểm chứng quy tắc truyền ngược tùy chỉnh bằng cách nhân các trọng số đã làm tròn với $(1, 2, 3)$ rồi lấy tổng: ước lượng truyền thẳng phải trả về trực tiếp $(1, 2, 3)$ làm gradient theo $\mathbf{w}$:

<!--en:0f66e764-->
Gradient truyền thẳng ngược về $\mathbf{w}$ hệt như thể phép làm tròn là ánh xạ đồng nhất, trong khi lượt truyền xuôi vẫn vận hành trên các trọng số đã làm tròn nguyên. Liệu hạ gradient có thực sự học được thông qua đạo hàm đại diện này? Dưới đây, ta khớp một mô hình tuyến tính tám trọng số có trọng số bị làm tròn nguyên ở mỗi lượt truyền xuôi trên dữ liệu tổng hợp sinh từ các trọng số rút đều trong đoạn $[-7, 7]$ (phần đối xứng của miền có dấu 4-bit $[-8, 7]$). Xuất phát từ $\mathbf{w} = \mathbf{0}$, ta so sánh phép làm tròn thuần túy với ước lượng truyền thẳng, đặt cạnh mất mát ban đầu và mất mát của trọng số thực sau khi làm tròn để làm mốc tham chiếu (làm tròn riêng rẽ từng trọng số chưa hẳn là nghiệm nguyên tốt nhất):

<!--en:14b58c45-->
Với phép làm tròn thuần túy, mọi gradient đều bằng không nên hàm mất mát đứng yên không nhúc nhích khỏi giá trị khởi đầu. Với ước lượng truyền thẳng, hàm mất mát lao dốc từ hàng chục hay hàng trăm xuống chỉ còn 1 hoặc 2, xấp xỉ mức mất mát của trọng số chuẩn thực tế đã làm tròn. Một gradient đại diện cố ý xấp xỉ đã huấn luyện thành công mô hình lượng tử hóa.

<!--en:61fd37c6-->
Ánh xạ đồng nhất chỉ là một lựa chọn đại diện. Một bộ lượng tử hóa 4-bit đầy đủ còn kẹp đầu vào trong đoạn $[-8, 7]$, nên các bản lập trình thực tế thường chỉ cho gradient đi qua bên trong miền biểu diễn được và triệt tiêu chúng về không ở miền bão hòa bên ngoài (xem phần bài tập). Việc chọn hàm đại diện phù hợp là một quyết định mô hình hóa được thiết kế riêng cho phép toán mà nó xấp xỉ.

<!--en:c96fb68c-->
Khi đạo hàm đại diện *chính là* ánh xạ đồng nhất, có một thủ thuật một dòng thanh lịch giúp tránh hẳn việc phải viết hàm autograd tùy chỉnh, và đây cũng là cách viết bạn sẽ bắt gặp thường xuyên nhất trong mã nguồn thực tế. Sử dụng toán tử *chặn gradient* (stop-gradient, hoạt động như hàm đồng nhất ở lượt truyền xuôi nhưng có đạo hàm bằng không ở lượt truyền ngược), biểu thức $X + \textrm{stop}(\textrm{round}(X) - X)$ tính ra đúng $\textrm{round}(X)$ ở chiều xuôi nhưng chỉ lấy đạo hàm qua số hạng $X$ đứng đầu ở chiều ngược. Ta vẫn cần cơ chế truyền ngược tùy chỉnh đầy đủ cho những hàm đại diện khác đồng nhất như bộ lượng tử hóa có cắt ngưỡng, nhưng đối với làm tròn truyền thẳng thuần túy thì hai cách định nghĩa khớp hệt nhau cả về giá trị lẫn gradient:

<!--en:ce7c8011-->
Trong MXNet, phép toán chặn gradient là `npx.stop_gradient`.

<!--en:1f97b86f-->
Trong PyTorch, phép toán chặn gradient là phương thức `detach()`, trả về một tensor mang cùng giá trị nhưng được autograd xem là hằng số.

<!--en:388b195a-->
Trong TensorFlow, phép toán chặn gradient là `tf.stop_gradient`.

<!--en:6b775ebd-->
Trong JAX, phép toán chặn gradient là `jax.lax.stop_gradient`.

<!--en:78a559be-->
Một quy tắc truyền ngược viết tay có thể mắc lỗi mà lượt truyền xuôi không hề bộc lộ dấu hiệu nào. Phép thử tiêu chuẩn là *kiểm tra gradient* (gradient check): làm nhiễu từng đầu vào một lượng nhỏ, đo mức biến thiên của đầu ra, rồi so sánh hệ số góc sai phân hữu hạn này với gradient mà quy tắc trả về. Dưới đây ta kiểm tra một hàm dựng sẵn trơn tru và quy tắc truyền thẳng của ta:

<!--en:c9a34505-->
Hàm dựng sẵn vượt qua bài kiểm tra còn ước lượng truyền thẳng thì không. Sự không khớp này là hoàn toàn có chủ đích. Lượt truyền xuôi là một hàm bậc thang có độ dốc bằng không tại mọi điểm mà sai phân hữu hạn đo được, trong khi quy tắc truyền ngược của ta báo cáo độ dốc bằng một. Như vậy, phép kiểm tra gradient cho biết liệu một quy tắc có phải là đạo hàm toán học của lượt truyền xuôi hay không, chứ không đánh giá quy tắc đó có hữu ích hay không. Hãy luôn chạy kiểm tra gradient trên mọi quy tắc được thiết kế để tính đạo hàm chính xác, chẳng hạn như phép kẹp ngưỡng trong phần bài tập.

<!--en:f0969e75-->
Hãy ghi nhớ rằng gradient tùy chỉnh ghi đè đạo hàm của một biểu thức được ghép từ các phép toán tensor có sẵn; việc viết kernel GPU tùy chỉnh từ đầu là một mảng kỹ thuật hệ thống riêng nằm ngoài phạm vi cuốn sách, dù :numref:`chap_performance` sẽ trình bày cách tối đa hóa tốc độ bằng chính những phép toán nguyên thủy mà framework cung cấp.

<!--en:3ba34a95-->
Vẫn còn một câu hỏi sống còn đối với những tầng như `RMSNorm`: liệu số học dấu phẩy động của chúng có thực sự an toàn? Việc bình phương các giá trị kích hoạt rồi cộng dồn rất dễ gây tràn số ở các định dạng 16-bit. Trong :numref:`sec_numerics`, ta sẽ khảo sát trực tiếp các định dạng số học và kỹ thuật huấn luyện độ chính xác hỗn hợp.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:732f25fb-->
Một tầng tùy chỉnh đơn giản là một lớp con kế thừa mô-đun cơ sở của framework và lập trình lượt truyền xuôi; việc đăng ký các tensor của nó giúp xử lý tự động tối ưu hóa, bộ chứa, lưu checkpoint và đặt thiết bị. Trọng số học được thì đăng ký làm tham số (như hệ số khuếch đại của `RMSNorm`), trong khi các tensor cố định không huấn luyện (chẳng hạn các phép chiếu ngẫu nhiên trong `RandomFeatures`) được đăng ký làm bộ đệm để bản checkpoint bảo toàn chúng mà không đưa chúng cho bộ tối ưu. Khi đạo hàm thực của một phép toán không mang lại thông tin học hữu ích (như phép làm tròn), một quy tắc truyền ngược tùy chỉnh như ước lượng truyền thẳng (hoặc đường tắt dùng chặn gradient) giúp quá trình huấn luyện tiếp diễn bình thường. Bất cứ khi nào thư viện đã có sẵn tầng khớp đúng đặc tả của bạn, hãy ưu tiên sử dụng nó để dễ bảo trì và đạt tốc độ kernel hợp nhất.

<!--en:2294243a-->
## Bài tập

<!--en:f425b8b5-->
1. [code] **Tính bất biến tỷ lệ của RMSNorm.** ● Đặt $\epsilon = 0$.
    1. Hãy chứng minh rằng $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$ với mọi $c > 0$.
    1. Hãy lấy đạo hàm hai vế theo $c$ tại $c = 1$ và kết luận rằng ma trận Jacobi $\mathbf{J}$ của RMSNorm tại $\mathbf{x}$ thỏa mãn $\mathbf{J}\mathbf{x} = \mathbf{0}$.
    1. Từ đó hãy kết luận rằng gradient của bất kỳ hàm mất mát nào theo đầu vào $\mathbf{x}$ của RMSNorm luôn trực giao với $\mathbf{x}$, và hãy kiểm tra tính chất này bằng vi phân tự động trên một vector $\mathbf{x}$ ngẫu nhiên cùng một hàm mất mát tuyến tính ngẫu nhiên. Một bước cập nhật gradient nhỏ sẽ tác động thế nào lên độ dài của $\mathbf{x}$?

<!--en:5f38661c-->
2. [code] **Hệ số điều chỉnh của RMSNorm.** Hãy thêm một hệ số điều chỉnh học được tùy chọn $\mathbf{b}$ vào `RMSNorm` (một phép dịch cộng thêm sau khi nhân hệ số khuếch đại, khôi phục một phần thành phần mà chuẩn hóa theo tầng từng có), rồi kiểm chứng rằng tệp do `save_parameters` ghi ra cho một mô hình chứa tầng này tăng thêm đúng mục tham số kỳ vọng. Sau đó hãy đặt tầng này ngay trước một tầng tuyến tính có trọng số $\mathbf{W}$ và hệ số điều chỉnh $\mathbf{c}$, rồi chứng minh rằng có thể gộp $\mathbf{b}$ vào $\mathbf{c}$ mà không làm thay đổi đầu ra. Hệ số điều chỉnh sau khi gộp có biểu thức là gì?

<!--en:6813322e-->
2. [code] **Hệ số điều chỉnh của RMSNorm.** Hãy thêm một hệ số điều chỉnh học được tùy chọn $\mathbf{b}$ vào `RMSNorm` (một phép dịch cộng thêm sau khi nhân hệ số khuếch đại, khôi phục một phần thành phần mà chuẩn hóa theo tầng từng có), rồi kiểm chứng rằng từ điển trạng thái (state dict) của một mô hình chứa tầng này tăng thêm đúng mục tham số kỳ vọng. Sau đó hãy đặt tầng này ngay trước một tầng tuyến tính có trọng số $\mathbf{W}$ và hệ số điều chỉnh $\mathbf{c}$, rồi chứng minh rằng có thể gộp $\mathbf{b}$ vào $\mathbf{c}$ mà không làm thay đổi đầu ra. Hệ số điều chỉnh sau khi gộp có biểu thức là gì?

<!--en:463044e2-->
2. [code] **Hệ số điều chỉnh của RMSNorm.** Hãy thêm một hệ số điều chỉnh học được tùy chọn $\mathbf{b}$ vào `RMSNorm` (một phép dịch cộng thêm sau khi nhân hệ số khuếch đại, khôi phục một phần thành phần mà chuẩn hóa theo tầng từng có), rồi kiểm chứng rằng kết quả `get_weights` trên một mô hình chứa tầng này tăng thêm đúng mục tham số kỳ vọng. Sau đó hãy đặt tầng này ngay trước một tầng tuyến tính có trọng số $\mathbf{W}$ và hệ số điều chỉnh $\mathbf{c}$, rồi chứng minh rằng có thể gộp $\mathbf{b}$ vào $\mathbf{c}$ mà không làm thay đổi đầu ra. Hệ số điều chỉnh sau khi gộp có biểu thức là gì?

<!--en:b70bb4ba-->
2. [code] **Hệ số điều chỉnh của RMSNorm.** Hãy thêm một hệ số điều chỉnh học được tùy chọn $\mathbf{b}$ vào `RMSNorm` (một phép dịch cộng thêm sau khi nhân hệ số khuếch đại, khôi phục một phần thành phần mà chuẩn hóa theo tầng từng có), rồi kiểm chứng rằng trạng thái tham số của một mô hình chứa tầng này tăng thêm đúng mục tham số kỳ vọng. Sau đó hãy đặt tầng này ngay trước một tầng tuyến tính có trọng số $\mathbf{W}$ và hệ số điều chỉnh $\mathbf{c}$, rồi chứng minh rằng có thể gộp $\mathbf{b}$ vào $\mathbf{c}$ mà không làm thay đổi đầu ra. Hệ số điều chỉnh sau khi gộp có biểu thức là gì?

<!--en:b0c1b606-->
3. [code] **Đặc trưng ngẫu nhiên xấp xỉ hàm hạt nhân.** Giả sử $\mathbf{w}$ có các phần tử chuẩn tắc độc lập và $b$ phân bố đều trên $[0, 2\pi]$.
    1. Sử dụng đẳng thức $\cos\alpha\cos\beta = \frac{1}{2}(\cos(\alpha - \beta) + \cos(\alpha + \beta))$ và $\mathbb{E}[\cos(\mathbf{w}^\top\mathbf{u})] = \exp(-\|\mathbf{u}\|^2/2)$, hãy chứng minh rằng các đặc trưng $\mathbf{z}(\mathbf{x})$ của `RandomFeatures` thỏa mãn $\mathbb{E}[\mathbf{z}(\mathbf{x})^\top \mathbf{z}(\mathbf{x}')] = \exp(-\|\mathbf{x} - \mathbf{x}'\|^2/2)$ với mọi số lượng đặc trưng $D$.
    1. Hãy kiểm tra bằng số kết quả này cho hai đầu vào cách nhau khoảng cách 1, lần lượt với $D = 10$, 100, 1000 rồi 10 000, lấy trung bình sai số qua nhiều tầng khởi tạo cho mỗi giá trị $D$. Sai số giảm theo quy luật nào khi $D$ tăng?
    1. Hãy lặp lại thí nghiệm khớp hàm $\sin(3x)$ trong mục này với $D = 5$ và $D = 50$ đặc trưng, cũng như với một mô hình tuyến tính chỉ dùng trực tiếp $x$ thay cho các đặc trưng ngẫu nhiên. Mỗi mô hình đạt mức sai số bao nhiêu, và vì sao?

    *Phỏng theo :cite:`Rahimi.Recht.2007`.*

<!--en:9b142d6a-->
4. [code] **Hàm kẹp ngưỡng với gradient tùy chỉnh.** Hãy lập trình một lớp `autograd.Function` có lượt truyền xuôi là `mnp.clip(X, lo, hi)` và có lượt truyền ngược chỉ cho gradient đi qua tại những vị trí đầu vào nằm hẳn bên trong khoảng kẹp ngưỡng; `forward` phải lưu `X` bằng `save_for_backward`. Hãy so sánh gradient của nó với gradient của hàm gốc `mnp.clip` đối với các đầu vào nằm bên trong, bên ngoài và nằm đúng trên biên. Hàm gốc sử dụng quy ước nào tại biên?

    *Phỏng theo tài liệu hướng dẫn PyTorch [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html) và notebook JAX [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:3d848a36-->
4. [code] **Hàm kẹp ngưỡng với gradient tùy chỉnh.** Hãy lập trình một lớp `autograd.Function` có lượt truyền xuôi là `X.clamp(lo, hi)` và có lượt truyền ngược chỉ cho gradient đi qua tại những vị trí đầu vào nằm hẳn bên trong khoảng kẹp ngưỡng. Hãy so sánh gradient của nó với gradient của hàm gốc `torch.clamp` đối với các đầu vào nằm bên trong, bên ngoài và nằm đúng trên biên. Hàm gốc sử dụng quy ước nào tại biên?

    *Phỏng theo tài liệu hướng dẫn PyTorch [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html) và notebook JAX [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:1c134af0-->
4. [code] **Hàm kẹp ngưỡng với gradient tùy chỉnh.** Hãy lập trình một hàm `@tf.custom_gradient` có lượt truyền xuôi là `tf.clip_by_value(X, lo, hi)` và có lượt truyền ngược chỉ cho gradient đi qua tại những vị trí đầu vào nằm hẳn bên trong khoảng kẹp ngưỡng; bao đóng tính gradient phải bắt giữ `X`. Hãy so sánh gradient của nó với gradient của hàm gốc `tf.clip_by_value` đối với các đầu vào nằm bên trong, bên ngoài và nằm đúng trên biên. Hàm gốc sử dụng quy ước nào tại biên?

    *Phỏng theo tài liệu hướng dẫn PyTorch [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html) và notebook JAX [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:a3f294e2-->
4. [code] **Hàm kẹp ngưỡng với gradient tùy chỉnh.** Hãy lập trình một hàm `custom_vjp` có lượt truyền xuôi là `jnp.clip(X, lo, hi)` và có lượt truyền ngược chỉ cho gradient đi qua tại những vị trí đầu vào nằm hẳn bên trong khoảng kẹp ngưỡng; quy tắc truyền xuôi phải lưu lại `X` làm phần dư. Hãy so sánh gradient của nó với gradient của hàm gốc `jnp.clip` đối với các đầu vào nằm bên trong, bên ngoài và nằm đúng trên biên. Hàm gốc sử dụng quy ước nào tại biên?

    *Phỏng theo tài liệu hướng dẫn PyTorch [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html) và notebook JAX [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:37513a18-->
[Thảo luận](https://d2l.discourse.group/t/36755)

<!--en:fe4d8bc5-->
Tầng và hàm tùy chỉnh<br>**mô-đun phi trạng thái · RMSNorm · RandomFeatures dùng bộ đệm cố định · truyền ngược tùy chỉnh và ước lượng truyền thẳng**

<!--en:ee5a19f5-->
::: {.slide title="Vì sao người làm thực hành luôn cần mở rộng thư viện"}

<!--en:7a8cd49a-->
[Vượt ra ngoài các phép toán dựng sẵn]{.kicker}

<!--en:15df0653-->
- **Độ trễ giữa nghiên cứu và thư viện:** *RMSNorm* được công bố năm 2019 và sử dụng rộng rãi trong Llama cùng Gopher, nhưng phải nhiều năm sau mới có mặt trong một số thư viện lớn.

<!--en:defb959a-->
- **Khả năng lắp ghép hạng nhất:** Tầng tùy chỉnh phải tự động cung cấp trọng số học được cho bộ tối ưu, tuần tự hóa bộ đệm vào checkpoint và di chuyển qua lại giữa các thiết bị.

<!--en:9ef66ea9-->
- **Phép toán truyền xuôi không khả vi:** Lượng tử hóa trọng số 4-bit $\text{round}(w)$ có đạo hàm bằng không hầu khắp nơi, đòi hỏi một lượt truyền ngược đại diện tùy chỉnh.

<!--en:44b0ab39-->
::: {.slide title="Tầng tùy chỉnh phi trạng thái: kế thừa mô-đun cơ sở"}

<!--en:f65941c9-->
[Tầng không có tham số]{.kicker}

<!--en:8160ffcd-->
- Một tầng không có trạng thái lưu giữ lâu dài (`CenteredLayer`) chỉ cần kế thừa mô-đun cơ sở và định nghĩa lượt truyền xuôi:

<!--en:be4ebf48-->
::: {.slide title="Tầng phi trạng thái kết hợp mượt mà trong bộ chứa tuần tự"}

<!--en:8d1d4d16-->
[Tích hợp vào bộ chứa]{.kicker}

<!--en:f8be3352-->
- Vì `CenteredLayer` kế thừa giao diện mô-đun chuẩn, nó lắp trực tiếp vào các chuỗi xử lý tuần tự (`|output.mean()| ≲ 10⁻⁸`):

<!--en:a7e87a17-->
::: {.slide title="RMSNorm: chuẩn hóa theo tầng bằng căn trung bình bình phương"}

<!--en:968fb60f-->
[Tầng tùy chỉnh có tham số]{.kicker}

<!--en:4ce1f4b3-->
- **Tính bất biến theo thang độ lớn:** Ánh xạ cả $(3, 4)$ lẫn $(300, 400)$ về $(0.849, 1.131)$ khi $\mathbf{g} = \mathbf{1}$.

<!--en:db13f357-->
- **Tinh gọn hóa LayerNorm:** Lược bỏ bước trừ trung bình và cộng hệ số điều chỉnh tại toàn bộ 65 vị trí chuẩn hóa trong Llama 3 8B.

<!--en:3adbd33c-->
::: {.slide title="Góc nhìn hình học của RMSNorm trong không gian hai chiều"}

<!--en:3a4e4bd7-->
[Bảo toàn hướng và co giãn theo trục]{.kicker}

<!--en:eb7a5f86-->
- **Phép chiếu lên mặt cầu:** Chia cho $\text{RMS}(\mathbf{x}) = \|\mathbf{x}\|_2 / \sqrt{d}$ chiếu mọi tia xuất phát từ gốc tọa độ lên mặt cầu bán kính $\sqrt{d}$ (bên trái), sau đó $\mathbf{g}$ kéo giãn mặt cầu thành một hình elipsoid căn chỉnh theo trục tọa độ (bên phải).

<!--en:2b4c5e4e-->
::: {.slide title="Lập trình RMSNorm bằng cách đăng ký tham số khuếch đại"}

<!--en:8bdb981e-->
[Mã lệnh RMSNorm]{.kicker}

<!--en:5c1ba3cc-->
::: {.slide title="Đăng ký tham số đảm bảo khả năng kết hợp đầu cuối"}

<!--en:2c265d8f-->
[Kiểm chứng tối ưu hóa và tuần tự hóa]{.kicker}

<!--en:67b158ea-->
- Một bước cập nhật SGD đẩy `gain` rời khỏi giá trị một; bản sao nạp lại từ trạng thái đã lưu tái hiện đầu ra khớp từng bit:

<!--en:a0bd0008-->
::: {.slide title="Đối chiếu tầng tùy chỉnh với bản lập trình gốc của thư viện" except="mxnet"}

<!--en:ff2af144-->
[Kiểm tra tính đúng đắn số học]{.kicker}

<!--en:e44bd121-->
- Kiểm tra các tầng tùy chỉnh đối chiếu với phiên bản gốc của framework bằng trọng số không tầm thường (`linspace(0.5, 1.5, 8)`):

<!--en:6e946c52-->
::: {.slide title="Kiểm tra tầng tùy chỉnh khi chưa có hàm gốc tương đương" only="mxnet"}

<!--en:ff2af144-2-->
[Kiểm tra tính đúng đắn số học]{.kicker}

<!--en:c8f365f4-->
- **Ba bước kiểm chứng cho bất kỳ tầng mới nào:**
  1. **Kiểm tra giải tích bằng tay:** Xác nhận tính bất biến tỷ lệ trên $(3, 4)$ và $(300, 400) \mapsto (0.849, 1.131)$ với hệ số khuếch đại đơn vị.
  2. **Dòng chảy gradient:** Xác nhận 1 bước tối ưu hóa cập nhật mọi tham số đã đăng ký dịch chuyển khỏi giá trị khởi tạo.
  3. **Chu trình lưu và nạp lại:** Lưu rồi nạp trạng thái vào một bản sao mới và xác nhận đầu ra bằng nhau tuyệt đối.

<!--en:f534a3d6-->
::: {.slide title="Tầng có trạng thái cố định: đặc trưng Fourier ngẫu nhiên"}

<!--en:6b0c034d-->
[Bộ đệm không huấn luyện trong tầng tùy chỉnh]{.kicker}

<!--en:2c2d5101-->
- **Xấp xỉ hạt nhân (Rahimi và Recht, 2007):** Các tensor cố định $\mathbf{W} \sim \mathcal{N}(0, 1)$ và $\mathbf{b} \sim \mathcal{U}(0, 2\pi)$ xấp xỉ hạt nhân RBF Gauss để một đầu tuyến tính khớp được các hàm mục tiêu phi tuyến.

<!--en:f4949bc0-->
- **Vì sao $\mathbf{W}, \mathbf{b}$ phải là bộ đệm:** Bộ tối ưu không bao giờ được sửa đổi chúng, nhưng các bản checkpoint bắt buộc phải lưu giữ chúng.

<!--en:4d52d0dc-->
::: {.slide title="Lập trình RandomFeatures với bộ đệm đã đăng ký"}

<!--en:02fa69c4-->
[Bộ đệm trong mã lệnh]{.kicker}

<!--en:47021609-->
Đăng ký `W` và `b` làm các bộ đệm không huấn luyện:

<!--en:b54a8aa1-->
::: {.slide title="Khớp hàm sin(3x) bằng 500 đặc trưng ngẫu nhiên cố định"}

<!--en:c4cbf17a-->
[Hồi quy tuyến tính trên đặc trưng phi tuyến]{.kicker}

<!--en:74c99878-->
Đặt một tầng tuyến tính khả huấn duy nhất (`500 -> 1`) lên trên `RandomFeatures(1, 500)` giúp khớp $y = \sin(3x)$ đạt MSE dưới $0.01$ trong khi Adam giữ nguyên không đụng tới các bộ đệm phép chiếu ngẫu nhiên:

<!--en:1845c3c9-->
::: {.slide title="Cạm bẫy: chỉ lưu đầu tuyến tính sẽ phá hỏng đường khớp"}

<!--en:95028879-->
[Vì sao bộ đệm phải được lưu vào checkpoint]{.kicker}

<!--en:7a0d7179-->
- Chỉ nạp lại đầu tuyến tính vào một tầng `RandomFeatures` mới (mang bộ $\mathbf{W}', \mathbf{b}'$ ngẫu nhiên khác) làm kết quả tệ đi hơn $100\times$, trong khi nạp toàn bộ trạng thái khôi phục đúng đường khớp đã huấn luyện:

<!--en:6d5ffbee-->
::: {.slide title="Khi đạo hàm thực thất bại: lượng tử hóa và làm tròn"}

<!--en:88299513-->
[Trở ngại gradient bằng không]{.kicker}

<!--en:78452938-->
- Vì $\text{round}(w)$ là hàm bậc thang, đạo hàm thực của nó bằng không tại mọi nơi ngoại trừ các điểm bán nguyên, làm đóng băng các trọng số đứng sau bước làm tròn:

<!--en:d1a5765a-->
::: {.slide title="Ước lượng truyền thẳng (STE)"}

<!--en:d4f8e439-->
[Lượt truyền ngược đại diện]{.kicker}

<!--en:12e71b1b-->
**Ước lượng truyền thẳng** (Bengio và cộng sự, 2013) tách rời lượt truyền xuôi và lượt truyền ngược:

<!--en:1634f248-->
- **Lượt truyền xuôi (rời rạc):** Tính chính xác hàm bậc thang lượng tử hóa $y = \text{round}(x)$.

<!--en:badd18b1-->
- **Lượt truyền ngược (đại diện đồng nhất):** Thay đạo hàm bằng không bằng đạo hàm của ánh xạ đồng nhất ($\frac{\partial y}{\partial x} \gets 1$), cho gradient từ tầng sau truyền qua nguyên vẹn:
  $$\nabla_{\mathbf{x}} L \gets \nabla_{\mathbf{y}} L$$

<!--en:c968979c-->
::: {.slide title="Định nghĩa hàm truyền ngược tùy chỉnh"}

<!--en:c2f221d6-->
[Phép toán autograd tùy chỉnh]{.kicker}

<!--en:5dfdc939-->
Khi quy tắc truyền ngược khác với đạo hàm của lượt truyền xuôi, ta định nghĩa tường minh cả hai chiều:

<!--en:a7e71c16-->
::: {.slide title="Huấn luyện trọng số lượng tử hóa bằng STE"}

<!--en:e50ed8dc-->
[Tối ưu hóa nhận biết lượng tử hóa]{.kicker}

<!--en:3513c4f8-->
Khớp một mô hình tuyến tính 8 trọng số có trọng số bị làm tròn nguyên ở mỗi lượt truyền xuôi (`w_true` phân bố đều trên $[-7, 7]$) cho thấy STE kéo mất mát xuống sát mức mất mát của trọng số thực đã làm tròn, trong khi làm tròn thuần túy bị kẹt cứng ngay từ bước 0:

<!--en:1b9fa3bd-->
- **Thủ thuật một dòng với chặn gradient:** Với hàm đại diện đồng nhất, biểu thức `X + stop_gradient(round(X) - X)` tính ra `round(X)` ở chiều xuôi và lấy đạo hàm qua `X` ở chiều ngược mà không cần viết lớp tùy chỉnh.

<!--en:d9fa4700-->
::: {.slide title="Đường tắt chặn gradient cho các hàm đại diện đồng nhất"}

<!--en:6adb7e79-->
[Lập trình STE trong một dòng]{.kicker}

<!--en:0976dd65-->
- Kiểm chứng rằng `X + stop_gradient(round(X) - X)` khớp với hàm `RoundSTE` tùy chỉnh ở cả đầu ra truyền xuôi lẫn gradient truyền ngược:

<!--en:a257c5e5-->
::: {.slide title="Kiểm tra khái niệm: tầng tùy chỉnh và gradient đại diện"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:f060d63d-->
Trả lời ba câu hỏi thiết kế sau:

<!--en:028570e3-->
1. Trong Llama 3 8B (32 khối, bề rộng ẩn $d = 4096$), mỗi khối có hai tầng `RMSNorm` cộng thêm một tầng `RMSNorm` cuối cùng trước đầu ra. Tổng cộng có bao nhiêu tham số thuộc về các vector khuếch đại của `RMSNorm`, và chúng chiếm tỷ lệ bao nhiêu trong mô hình 8B?

<!--en:4baf77c1-->
2. Nếu bạn lưu ma trận ngẫu nhiên `W` như một thuộc tính Python thông thường trên `RandomFeatures` thay vì đăng ký làm bộ đệm, hai lỗi nào sẽ xảy ra khi bạn lưu checkpoint và chuyển mô hình sang GPU?

<!--en:1165786c-->
3. Dưới phép làm tròn truyền thẳng `round_ste`, gradient của $L(\mathbf{w}) = \sum_i (\text{round\_ste}(w_i))^2$ tại $\mathbf{w} = (0.9, 1.4, 2.6)$ bằng bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:8917d87d-->
1. **$65 \times 4096 = 266{,}240$ tham số ($\approx 0.0033\%$ của 8B):** Rất nhỏ về dung lượng bộ nhớ nhưng đóng vai trò sống còn để ổn định mọi nhánh phần dư.

<!--en:3c243253-->
2. **Hỏng checkpoint và lỗi thiết bị trên GPU:** `W` bị bỏ sót khỏi trạng thái đã lưu (mô hình nạp lại sẽ rút một cơ sở ngẫu nhiên lệch hẳn) và vẫn nằm lại trên CPU khi mô hình chuyển sang GPU.

<!--en:334a130d-->
3. **$\nabla_{\mathbf{w}} L = 2\,\text{round}(\mathbf{w}) = (2, 2, 6)$:** Hàm bình phương bên ngoài dùng các giá trị truyền xuôi đã làm tròn $(1, 1, 3)$, trong khi STE thay $\text{round}'(w_i) = 0$ bằng $1$.

<!--en:e2ea0c8f-->
::: {.slide title="Tóm tắt: tầng và hàm tùy chỉnh"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:78ece916-->
- **Tầng phi trạng thái và tầng có tham số:** Kế thừa `Module` (`CenteredLayer`) và đăng ký các trọng số học được dưới dạng `Parameter` (`RMSNorm`).

<!--en:e65eab19-->
- **Bộ đệm trạng thái cố định:** Đăng ký các tensor không huấn luyện làm bộ đệm (`RandomFeatures`) để chúng được lưu trong checkpoint và chuyển sang GPU.

<!--en:c8590350-->
- **Gradient đại diện:** Lập trình quy tắc VJP tùy chỉnh (`RoundSTE`) hoặc công thức một dòng `X + stop_gradient(f(X) - X)` để huấn luyện xuyên qua các phép toán rời rạc.
