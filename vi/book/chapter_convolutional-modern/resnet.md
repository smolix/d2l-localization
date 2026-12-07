<!--en:63e3e111-->
# Mạng phần dư

<!--en:d871a8ba-->
Tính đến thời điểm này trên ImageNet, mạng sâu hơn luôn đồng nghĩa với độ chính xác cao hơn, từ 8 tầng của AlexNet lên 22 tầng của GoogLeNet, và chuẩn hóa theo batch (:numref:`sec_batch_norm`) dường như đã dẹp bỏ rào cản còn lại để tiếp tục tăng độ sâu. Lẽ tự nhiên, người ta kỳ vọng việc xếp chồng thêm nhiều tầng nữa sẽ tiếp tục hạ thấp lỗi huấn luyện, tệ nhất cũng chỉ đến khi quá khớp xuất hiện. Thế nhưng khi :citet:`He.Zhang.Ren.ea.2016` kiểm nghiệm trực giác đó bằng cách huấn luyện các chồng tích chập *tuần tự thuần túy* kiểu VGG kèm chuẩn hóa theo batch và ReLU ở độ sâu tăng dần, họ phát hiện điều hoàn toàn ngược lại. Trên CIFAR-10, một mạng tuần tự 56 tầng kết thúc với lỗi *huấn luyện* cao hơn đáng kể so với mạng 20 tầng. Vì mô hình khớp ngay cả tập huấn luyện cũng kém hơn, *vấn đề suy thoái* (degradation problem) này không phải quá khớp mà là thất bại của quá trình tối ưu hóa. Nghịch lý ở đây rất rõ: về nguyên tắc, mạng 56 tầng hoàn toàn có thể sao chép nghiệm của mạng 20 tầng rồi đóng vai trò ánh xạ đồng nhất trên 36 tầng còn lại, đảm bảo mất mát huấn luyện ít nhất cũng thấp ngang bằng. Vì sao SGD không tìm nổi nghiệm như vậy, và ta có thể thiết kế lại khối xây dựng thế nào để nó tìm được?

<!--en:9a2a4300-->
*Mạng phần dư* (residual network, ResNet) hóa giải nghịch lý trên bằng một phép tái tham số hóa tưởng chừng đơn giản đến bất ngờ. Thay vì bắt mỗi khối học toàn bộ phép biến đổi đầu ra từ con số không, khối phần dư cộng thêm một lượng hiệu chỉnh học được vào chính đầu vào của nó – nhờ vậy, chỉ cần đưa lượng hiệu chỉnh về 0 là lập tức thu lại ánh xạ đồng nhất. Chính nhánh tắt duy nhất ấy đã mở khóa những độ sâu chưa từng có: trên ImageNet, nơi mạng tuần tự 34 tầng thua kém mạng 18 tầng, ResNet 34 tầng vượt phiên bản 18 tầng gần 3 điểm phần trăm, và các mạng ResNet 152 tầng đã giành chiến thắng tại cuộc thi ImageNet năm 2015.

<!--en:d3cad837-->
Trong mục này, trước hết chúng ta đặt vấn đề độ sâu dưới góc nhìn các lớp hàm lồng nhau và thiết kế khối phần dư. Tiếp theo, ta tái hiện trực tiếp hiện tượng suy thoái trên Fashion-MNIST bằng cách huấn luyện song song các mạng tuần tự và mạng phần dư sâu 20 và 56 tầng, tận mắt quan sát sự suy thoái xuất hiện rồi biến mất. Sau đó ta lắp ráp và huấn luyện ResNet-18, rồi khép lại bằng hai hậu duệ có tầm ảnh hưởng lớn: *ResNeXt*, sử dụng tích chập theo nhóm để mở rộng khối ở cùng chi phí, và *DenseNet*, ghép nối các bản đồ đặc trưng thay vì cộng chúng lại.

<!--en:27aff704-->
## Lớp hàm và độ sâu

<!--en:2398692e-->
Xét *lớp hàm* $\mathcal{F}$ của một kiến trúc, tức tập hợp mọi ánh xạ đầu vào–đầu ra đạt được khi tham số của nó biến thiên. Khi nào một kiến trúc lớn hơn $\mathcal{F}'$ chắc chắn chứa một nghiệm có mất mát huấn luyện thấp ít nhất bằng nghiệm tốt nhất trong $\mathcal{F}$? Đó là bất cứ khi nào các lớp hàm *lồng nhau*, $\mathcal{F} \subseteq \mathcal{F}'$ (:numref:`fig_functionclasses`). Nếu $\mathcal{F} \not\subseteq \mathcal{F}'$, lớp hàm lớn hơn hoàn toàn có thể trôi ra xa hàm mục tiêu đích $f^*$.

<!--en:7724569d-->
![Các lớp hàm có kích thước tăng dần. Bên trái, các lớp hàm không lồng nhau: lớp lớn hơn không nhất thiết chứa các hàm của lớp nhỏ hơn và không chắc tiến gần hơn tới đích $f^*$. Bên phải, mỗi lớp đều chứa các lớp trước đó, nên hàm tốt nhất có thể chọn chỉ có thể tốt lên khi lớp hàm mở rộng.](../img/functionclasses.svg)

<!--en:9205c011-->
Việc thêm một tầng sẽ tạo ra các lớp hàm lồng nhau bất cứ khi nào tầng mới thêm có khả năng biểu diễn ánh xạ đồng nhất $f(\mathbf{x}) = \mathbf{x}$. Một khối tuần tự $\mathbf{x} \mapsto \textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x} + \mathbf{b}))$ *có thể* biểu diễn ánh xạ đồng nhất trên đầu vào không âm, nên các mạng tuần tự vốn đã nằm ở phần bên phải có tính lồng nhau của :numref:`fig_functionclasses` – sự suy thoái của chúng không phải do thiếu dung lượng biểu diễn mà là thất bại tối ưu hóa: SGD chật vật khi phải xấp xỉ ánh xạ đồng nhất xuyên qua hàng chục tầng phi tuyến. Khối phần dư tái tham số hóa tầng sao cho ánh xạ đồng nhất nằm ngay tại gốc tọa độ $g(\mathbf{x}) = 0$, nơi các trọng số của nhánh phần dư triệt tiêu.

<!--en:413d44c4-->
## Khối phần dư

<!--en:fc8e39f3-->
Thay vì học trực tiếp ánh xạ đích $f(\mathbf{x})$, một khối phần dư (:numref:`fig_residual_block`) học *phần dư* (residual) $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ rồi cộng ngược đầu vào qua một *kết nối tắt* (shortcut hoặc skip connection), xuất ra $\mathbf{x} + g(\mathbf{x})$. Để đưa cả khối về ánh xạ đồng nhất, chỉ cần triệt tiêu tầng cuối cùng của $g$ về 0.

<!--en:9c8f5f4b-->
![Một khối thông thường (trái) phải học trực tiếp ánh xạ $f(\mathbf{x})$. Một khối phần dư (phải) học ánh xạ phần dư $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ rồi cộng lại đầu vào, nên ánh xạ đồng nhất $f(\mathbf{x}) = \mathbf{x}$ tương ứng với $g(\mathbf{x}) = 0$.](../img/arch-residual-concept.svg)

<!--en:b6ceb837-->
Các kết nối tắt cũng làm thay đổi cách gradient lan truyền. Với hai khối xếp chồng $\mathbf{x}_1 = \mathbf{x}_0 + g_1(\mathbf{x}_0)$ và $\mathbf{x}_2 = \mathbf{x}_1 + g_2(\mathbf{x}_1)$, ma trận Jacobi $\partial \mathbf{x}_2 / \partial \mathbf{x}_0 = (\mathbf{I} + \partial g_2 / \partial \mathbf{x}_1)(\mathbf{I} + \partial g_1 / \partial \mathbf{x}_0)$ khai triển thành ma trận đơn vị $\mathbf{I}$ cộng các số hạng nhánh, nhờ đó gradient của mất mát truyền thẳng tới các khối đầu mạng mà không phải nhân xuyên qua mọi ma trận trọng số trung gian. (Dưới góc nhìn thời gian liên tục, $\mathbf{x}_{l+1} = \mathbf{x}_l + g_l(\mathbf{x}_l)$ chính là phép rời rạc hóa Euler bước đơn vị của phương trình vi phân thường ODE $\dot{\mathbf{x}} = g(\mathbf{x}, t)$, xem :numref:`sec_mdl-neural-odes-cnf`.)

<!--en:9d828a45-->
Người ta rất dễ vội kết luận rằng mạng tuần tự suy thoái vì tiêu biến gradient. Thực tế không phải vậy: :citet:`He.Zhang.Ren.ea.2016` đã kiểm chứng rằng các mạng tuần tự có chuẩn hóa theo batch vẫn duy trì chuẩn gradient lành mạnh ở mọi độ sâu. Thứ thất bại tinh vi hơn, và các nghiên cứu sau đó đưa ra hai lời giải thích bổ trợ nhau. Trong mạng tuần tự sâu, gradient tại các đầu vào lân cận mất dần tương quan khi độ sâu tăng cho đến khi trông giống nhiễu trắng, khiến SGD mất phương hướng nhất quán để đi theo, trong khi nhờ kết nối tắt độ tương quan ấy suy giảm chậm hơn nhiều :cite:`Balduzzi.Frean.Leary.ea.2017`. Nhìn từ không gian trọng số, bề mặt mất mát của mạng tuần tự sâu gồ ghề và hỗn loạn, còn kết nối tắt giữ cho bề mặt trơn tru quanh điểm cực tiểu :cite:`Li.Xu.Taylor.ea.2018`. Ma trận Jacobi ở trên gợi mở lý do. Khi khai triển qua $L$ khối, tích các nhân tử $\mathbf{I} + \partial g_l / \partial \mathbf{x}_{l-1}$ là tổng trên $2^L$ đường đi, và phần lớn gradient chảy qua những đường đi ngắn, nên một mạng ResNet huấn luyện giống như một tổ hợp gồm nhiều mạng khá nông :cite:`Veit.Wilber.Belongie.2016`. Bỏ đi một khối đơn lẻ khỏi tổ hợp ấy hầu như không gây hại gì – một thực tế được kỹ thuật độ sâu ngẫu nhiên trong :numref:`sec_training_recipes` biến thành công cụ điều chuẩn.

<!--en:d7c8289b-->
Cụ thể, khối `Residual` cơ bản của ResNet xếp chồng hai phép tích chập $3 \times 3$ không có hệ số điều chỉnh kèm chuẩn hóa theo batch và một hàm ReLU ở giữa, cộng đầu vào nhánh tắt $\mathbf{x}$ vào đầu ra của tầng chuẩn hóa theo batch thứ hai, rồi áp dụng hàm ReLU cuối cùng. Đặt $\gamma = \beta = 0$ ở tầng chuẩn hóa theo batch thứ hai sẽ triệt tiêu nhánh phần dư và thu lại $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$ trên đầu vào không âm. Các công thức quy mô lớn dùng chính tính chất này để khởi tạo: họ đặt $\gamma$ cuối cùng của mọi nhánh phần dư bằng 0 ngay từ đầu, để mỗi khối là ánh xạ đồng nhất ở bước đầu tiên và mạng sâu bắt đầu huấn luyện như một mạng nông với các nhánh lớn dần lên :cite:`Goyal.Dollar.Girshick.ea.2017,He.Zhang.Zhang.ea.2019`. Các mạng của ta đủ nông để huấn luyện tốt với giá trị mặc định $\gamma = 1$, nên ta giữ nguyên. Bất cứ khi nào `use_1x1conv=True` hoặc `strides != 1` làm thay đổi độ rộng kênh hay độ phân giải không gian, nhánh tắt sẽ áp dụng một phép tích chập $1 \times 1$ có cùng sải bước kèm chuẩn hóa theo batch để phép cộng xác định hợp lệ.

<!--en:6e7fd0da-->
Các tầng NNX cần biết số kênh đầu vào ngay lúc khởi tạo, nên lớp `Residual` bản JAX nhận thêm tham số `in_channels`, mặc định bằng `num_channels`.

<!--en:a886ef60-->
:numref:`fig_resnet_block` vẽ sơ đồ cả hai cấu hình; truyền `use_1x1conv=True` hoặc đặt sải bước lớn hơn 1 sẽ kích hoạt nhánh tắt chiếu ở bên phải.

<!--en:a7125e94-->
![Hai biến thể của khối ResNet: dùng nhánh tắt đồng nhất khi kích thước đầu vào và đầu ra khớp nhau (trái), và dùng tích chập $1 \times 1$ kèm chuẩn hóa theo batch trên nhánh tắt để điều chỉnh số kênh cùng độ phân giải sao cho phép cộng thực hiện được (phải).](../img/arch-resnet-block.svg)

<!--en:c74c34c3-->
Ta hãy kiểm tra kích thước đầu ra. Khi số kênh đầu vào và đầu ra bằng nhau cùng sải bước 1, khối giữ nguyên kích thước tensor `(4, 3, 6, 6)`.

<!--en:30a7a02f-->
Đặt `num_channels=6`, `use_1x1conv=True` và `strides=2` sẽ nhân đôi số kênh đồng thời giảm một nửa cả chiều cao lẫn chiều rộng – đúng là khối giảm mẫu mở đầu các giai đoạn 2, 3 và 4 của ResNet bên dưới.

<!--en:186dc197-->
## So sánh mạng tuần tự và mạng phần dư

<!--en:ca806a63-->
Liệu chúng ta có thể tái hiện trực tiếp hiện tượng suy thoái trên Fashion-MNIST và quan sát các kết nối tắt phần dư xóa bỏ nó? Để chạy một phép thử có kiểm soát thật sạch, ta xây dựng hai họ mạng *chỉ* khác nhau duy nhất ở việc có hay không có kết nối tắt. Việc điều chỉnh thiết kế trên CIFAR-10 của :citet:`He.Zhang.Ren.ea.2016` sang ảnh gốc $28 \times 28$ của Fashion-MNIST giúp huấn luyện mạng sâu rất nhanh. Một *khối tuần tự* sao chép từng tầng của `Residual` nhưng bỏ phép cộng vòng qua: gồm hai tích chập $3 \times 3$, theo sau mỗi tích chập là chuẩn hóa theo batch và ReLU.

<!--en:cac4eb24-->
Mỗi mạng bắt đầu bằng một tích chập $3 \times 3$ gồm 16 kênh, chuẩn hóa theo batch và ReLU, tiếp nối bởi ba giai đoạn gồm $n$ khối với độ rộng 16, 32 và 64 kênh (trong đó khối đầu tiên của giai đoạn 2 và 3 giảm mẫu với sải bước 2), rồi kết thúc bằng gộp trung bình toàn cục và bộ phân loại tuyến tính. Tính cả khối gốc, hai tích chập mỗi khối và đầu tuyến tính, tổng cộng có $6n + 2$ tầng: 20 tầng ứng với $n = 3$ và 56 tầng ứng với $n = 9$. Truyền `plain_block` hoặc `Residual` vào tham số `block` sẽ tạo ra cặp mạng đối ứng. Như trước, ta khởi tạo mọi trọng số bằng khởi tạo He (:numref:`subsec_he_init`) và huấn luyện với lịch `d2l.cosine_warmup` (:numref:`sec_alexnet`) có tốc độ học đỉnh 0.1 – mức tốc độ từng làm mất ổn định các mạng không chuẩn hóa trong :numref:`sec_blocks` nhưng nay huấn luyện trơn tru nhờ có chuẩn hóa theo batch sau mọi phép tích chập (:numref:`sec_batch_norm`).

<!--en:40b85248-->
`init.MSRAPrelu('in', 0)` là tên gọi khởi tạo He trong MXNet. Mạng được dựng từ các khối `HybridBlock`, và `hybridize()` biên dịch toàn mạng thành một đồ thị tính toán duy nhất giúp MXNet thực thi nhanh gấp nhiều lần so với chạy rời từng toán tử.

<!--en:18c9df80-->
Giống như với LeNet trong :numref:`sec_lenet`, bộ Trainer gọi `weight_init` của mô hình ngay khi minibatch đầu tiên cố định kích thước cho các tầng khởi tạo trễ. Phương thức này áp dụng khởi tạo He (`kaiming_normal_`) cho mọi tầng tích chập và tầng kết nối đầy đủ, kể cả các tầng nằm bên trong khối `Residual`.

<!--en:b98f6e97-->
`VarianceScaling(2.0, 'fan_in', 'untruncated_normal')` là khởi tạo He. Trong Keras, bộ khởi tạo không đặt hạt giống sẽ lặp lại cùng dãy giá trị nếu dùng chung một thực thể, nên mỗi tầng được cấp một thực thể riêng; lớp `Residual` cũng làm tương tự ở bên trong.

<!--en:4da82e81-->
Các tầng NNX rút trọng số ngay khi được khởi tạo, nên mọi tầng, kể cả bên trong `Residual`, đều nhận khởi tạo He (`variance_scaling(2.0, 'fan_in', 'normal')`) làm `kernel_init`.

<!--en:26832912-->
Ta huấn luyện cả bốn cấu hình (tuần tự so với phần dư ở độ sâu 20 và 56 tầng) trong 5 epoch với kích thước batch 128 và ghi lại toàn bộ lịch sử huấn luyện.

<!--en:dd7231ea-->
Ta hãy vẽ chồng cả bốn đường cong mất mát huấn luyện trên trục tung logarit (màu xanh lam cho 20 tầng, màu đỏ cho 56 tầng; nét đứt cho mạng tuần tự, nét liền cho mạng phần dư).

<!--en:5bed84df-->
Ta cũng kiểm tra `train_loss` và `val_acc` ở epoch cuối cùng được lưu trong `history` cho cả bốn cấu hình 20 và 56 tầng.

<!--en:734feddf-->
Hiện tượng suy thoái hiện lên không thể nhầm lẫn ở các mạng tuần tự. Mạng tuần tự 56 tầng kết thúc với mất mát huấn luyện quanh mức 0.25–0.30, cao hơn mức ~0.20 của mạng tuần tự 20 tầng, và nằm *cao hơn hẳn* đường cong nông hơn ở tất cả các epoch. Vì ngay cả mất mát huấn luyện cũng tệ hơn, khả năng quá khớp hoàn toàn bị loại trừ. Bật kết nối tắt phần dư đảo ngược hoàn toàn thứ tự: mạng phần dư 56 tầng hạ xuống khoảng 0.15–0.17, vượt qua cả hai mạng 20 tầng (vốn dừng gần mức 0.19 dù có hay không có kết nối tắt). Ở độ sâu 20 tầng, kết nối tắt hầu như chưa tạo khác biệt; ở độ sâu 56 tầng, chúng quyết định việc 36 tầng tăng thêm cản trở hay cải thiện quá trình tối ưu. Vì bốn lần chạy này chỉ thay đổi độ sâu và kết nối tắt, chính kết nối tắt là nhân tố chịu trách nhiệm rõ ràng. Độ chính xác kiểm định phản ánh xu hướng này một cách nhẹ nhàng hơn: mạng tuần tự 56 tầng tụt lại ở mức 88–90%, trong khi ba mạng còn lại tụm sát quanh mức 90.5–91.5% sau 5 epoch.

<!--en:3c0403d7-->
## ResNet-18

<!--en:d43a6c8c-->
### Khối gốc, các giai đoạn và đầu phân loại

<!--en:35145558-->
Ở quy mô ImageNet đầy đủ, ResNet áp dụng kiến trúc gốc–thân–đầu do GoogLeNet định hình (:numref:`sec_googlenet`). *Khối gốc* (stem) mở đầu bằng phép tích chập $7 \times 7$ sải bước 2 gồm 64 kênh, chuẩn hóa theo batch, ReLU và gộp cực đại $3 \times 3$ sải bước 2, giảm ngay kích thước không gian đi bốn lần. Dưới đây, `ResNet.stem` xây dựng mô-đun đầu vào này.

<!--en:77b9068d-->
*Phần thân* (body) gồm bốn *giai đoạn*, mỗi giai đoạn xếp chồng `num_residuals` khối phần dư ở độ rộng kênh cố định. Vì khối gốc đã giảm mẫu đầu vào bốn lần, giai đoạn 1 giữ nguyên độ phân giải và 64 kênh; mỗi giai đoạn tiếp theo mở đầu bằng một khối chiếu sải bước 2 giúp giảm một nửa chiều cao và chiều rộng đồng thời nhân đôi số kênh. Phương thức `stage` dựng một giai đoạn như vậy.

<!--en:8345e519-->
Khép lại mô hình, *đầu phân loại* (head) đi theo thiết kế của NiN và GoogLeNet: gộp trung bình toàn cục nối tiếp bởi một tầng phân loại tuyến tính duy nhất. Giống hệt `VGG`, đối số `arch` chỉ định cặp `(num_residuals, num_channels)` cho từng giai đoạn, mọi trọng số tích chập và tuyến tính đều dùng khởi tạo He, còn hệ số điều chỉnh duy nhất ở tầng đầu ra được khởi tạo bằng 0.

<!--en:4b5dad34-->
Đặt hai khối phần dư vào mỗi giai đoạn trong bốn giai đoạn sẽ tạo nên *ResNet-18*: bốn giai đoạn $\times$ bốn tích chập $3 \times 3$ (không tính các phép chiếu nhánh tắt $1 \times 1$) cộng với tích chập khối gốc $7 \times 7$ và tầng tuyến tính cuối cùng cho tổng cộng 18 tầng có tham số. ResNet-34 dùng `(3, 4, 6, 3)` khối mỗi giai đoạn, trong khi các thành viên sâu hơn (ResNet-50, -101 và -152) thay bằng các khối *cổ chai* ba tầng ($1 \times 1 \to 3 \times 3 \to 1 \times 1$), trùng với trường hợp một nhóm của khối ResNeXt giới thiệu ngay sau đây. :numref:`fig_resnet18` vẽ sơ đồ toàn bộ ResNet-18 từ đầu đến cuối.

<!--en:dbec9ebe-->
![ResNet-18: khối gốc tích chập $7\times 7$, bốn giai đoạn gồm hai khối phần dư mỗi giai đoạn (trong đó khối đầu tiên của các giai đoạn 2, 3 và 4 giảm một nửa độ phân giải và nhân đôi số kênh), cùng phần đầu gồm gộp trung bình toàn cục và một tầng kết nối đầy đủ. Kích thước hiển thị ứng với đầu vào $96 \times 96$.](../img/arch-resnet18.svg)

<!--en:6aafeea6-->
Ta hãy lần theo kích thước tensor của một ảnh đơn kênh $96 \times 96$ đi qua ResNet-18 khi độ phân giải hạ dần theo từng bậc và độ rộng kênh mở rộng tới tầng gộp trung bình toàn cục.

<!--en:70d292d9-->
### Huấn luyện

<!--en:ce91f088-->
Để huấn luyện `ResNet18`, trước hết ta gắn lịch SGD khởi động cosin của `DeepNet` thông qua `configure_optimizers`.

<!--en:b890539e-->
Bây giờ ta khớp `ResNet18` trên Fashion-MNIST đã đổi kích thước thành $96 \times 96$ trong 10 epoch với kích thước batch 128 và tốc độ học đỉnh `lr=0.1`.

<!--en:9974eeb8-->
Đọc phần tử cuối cùng của `trainer.history['val_acc']` cho ta độ chính xác kiểm định ở cuối lịch cosin 10 epoch.

<!--en:c451ee49-->
Sau 10 epoch, ResNet-18 đạt độ chính xác kiểm định xấp xỉ 93% (dao động chưa tới 1 điểm qua ba epoch cuối) – ngang ngửa mạng VGG độ rộng một phần tư trong :numref:`sec_blocks` dù chỉ dùng một phần tư số tham số và chạy trên ảnh $96 \times 96$ thay vì $224 \times 224$ điểm ảnh. Như thường lệ, ta cần thận trọng không diễn giải quá mức một phép so sánh chéo giữa hai họ mạng khi kiến trúc, phép chuẩn hóa và độ phân giải đầu vào đều thay đổi cùng lúc; bằng chứng rạch ròi cho giá trị của kết nối phần dư nằm ở thí nghiệm ghép cặp 20 so với 56 tầng trong :numref:`subsec_plain_residual`.

<!--en:2d188fba-->
Cũng hãy lưu ý một dấu hiệu quá khớp kinh điển: ResNet-18 ép mất mát huấn luyện xuống dưới 0.01 trong khi mất mát kiểm định chững lại quanh 0.27 chỉ sau vài epoch đầu. Với 11.2 triệu tham số huấn luyện trên 60 000 ảnh quần áo đa cấp xám, việc ghi nhớ thuộc lòng tập huấn luyện là quá dễ dàng; thu hẹp khoảng cách khái quát hóa ấy đòi hỏi tăng cường dữ liệu và điều chuẩn mạnh hơn, chủ đề ta sẽ giải quyết có hệ thống trong :numref:`sec_training_recipes`.

<!--en:6792a7b4-->
## ResNeXt và DenseNet

<!--en:b73dedb5-->
Các kết nối phần dư quy định *cách thức* một khối chuyển tiếp đầu vào của nó: cộng đầu vào vào phép biến đổi học được của khối. Hai hậu duệ nổi bật vẫn giữ nguyên tinh thần nối dây nhánh tắt nhưng cải biến bản thân cấu trúc khối: *ResNeXt* thiết kế lại các phép tích chập bên trong khối để tăng độ rộng kênh mà không làm tăng chi phí tính toán, trong khi *DenseNet* thay nhánh tắt cộng tính bằng phép ghép nối kênh. Chúng ta sẽ gặp lại khối ResNeXt khi khám phá không gian thiết kế mạng có hệ thống trong :numref:`sec_cnn-design`.

<!--en:6c893887-->
### ResNeXt

<!--en:a173d36b-->
Các tầng rộng hơn học được biểu diễn phong phú hơn, song chi phí của một phép tích chập tiêu chuẩn ánh xạ từ $c_\textrm{i}$ kênh sang $c_\textrm{o}$ kênh lại tăng theo tích $c_\textrm{i} c_\textrm{o}$ (:numref:`sec_channels`), nên nhân đôi độ rộng sẽ nhân bốn cả số trọng số lẫn khối lượng số học. *ResNeXt* :cite:`Xie.Girshick.Dollar.ea.2017` cải biên ý tưởng Inception đa nhánh của GoogLeNet (:numref:`sec_googlenet`) thành một cấu trúc đồng nhất hoàn toàn, nơi mọi nhánh đều có cùng một hình thái.

<!--en:8c7b6b5b-->
Cụ thể, phép *tích chập theo nhóm* (grouped convolution) chia $c_\textrm{i}$ kênh đầu vào thành $g$ nhóm rời nhau gồm $c_\textrm{i}/g$ kênh mỗi nhóm rồi chập độc lập từng nhóm sang $c_\textrm{o}/g$ kênh đầu ra (giả sử $g$ là ước chung của cả $c_\textrm{i}$ lẫn $c_\textrm{o}$). Mỗi nhóm cần một hạt nhân kích thước $(c_\textrm{i}/g) \times (c_\textrm{o}/g) \times k \times k$, nhờ đó giảm tổng số tham số và phép nhân-cộng trên toàn bộ $g$ nhóm đi $g$ lần, từ $c_\textrm{i} c_\textrm{o} k^2$ xuống còn $c_\textrm{i} c_\textrm{o} k^2 / g$. (Trong thực tế, mức tăng tốc thời gian thực thường nhỏ hơn $g$ vì lưu lượng truy cập bộ nhớ không giảm nhanh bằng khối lượng số học – điểm khác biệt ta phân tích kỹ trong :numref:`sec_efficient_cnns`.) Về mặt lịch sử, tích chập theo nhóm ra mắt lần đầu trong AlexNet :cite:`Krizhevsky.Sutskever.Hinton.2012`, khi ba trong năm tầng tích chập được chia làm hai nhóm để đặt vừa trên hai GPU.

<!--en:0cdd3ac3-->
Vì các nhóm độc lập không thể tự trao đổi thông tin với nhau, khối ResNeXt (:numref:`fig_resnext_block`) kẹp một phép tích chập theo nhóm cỡ $3 \times 3$ vào giữa hai phép tích chập đầy đủ cỡ $1 \times 1$: tầng đầu chiếu $c$ kênh đầu vào sang $b$ kênh *cổ chai*, và tầng sau chiếu ngược về $c$ kênh, trộn thông tin xuyên qua mọi nhóm. Hai tầng $1 \times 1$ dùng $2cb$ trọng số còn tầng $3 \times 3$ theo nhóm dùng $9b^2/g$ trọng số. Khi giảm mẫu, sải bước 2 được đặt ở phép tích chập $3 \times 3$ thay vì phép chiếu $1 \times 1$ đầu tiên, còn nhánh tắt giữ giống hệt `Residual`.

<!--en:d785bcfb-->
Để thấy rõ ý nghĩa bằng số của nguyên lý "rộng hơn ở cùng chi phí", hãy so sánh khối cổ chai tiêu chuẩn của ResNet-50 ($c = 256$, $b = 64$, $g = 1$) dùng $2 \cdot 256 \cdot 64 + 9 \cdot 64^2 = 69{,}632$ trọng số với khối ResNeXt trong :numref:`fig_resnext_block` ($b = 128$, $g = 32$) dùng $2 \cdot 256 \cdot 128 + 9 \cdot 128^2/32 = 70{,}144$ trọng số – nhân đôi độ rộng cổ chai bên trong mà chỉ tốn thêm chưa đầy 1% trọng số. Trên ImageNet, sự đánh đổi đơn giản này giúp hạ lỗi top-1 của ResNet-50 từ 23.9% xuống 22.2% :cite:`Xie.Girshick.Dollar.ea.2017`.

<!--en:b595fbd7-->
![Khối ResNeXt: phép tích chập theo nhóm cỡ $3 \times 3$ gồm $\mathit{g}$ nhóm nằm giữa hai phép tích chập cỡ $1 \times 1$ làm nhiệm vụ trộn thông tin qua các nhóm. Khối minh họa có $\mathit{c} = 256$ kênh, $\mathit{b} = 128$ kênh cổ chai và $\mathit{g} = 32$ nhóm gồm bốn kênh mỗi nhóm.](../img/arch-resnext-block.svg)

<!--en:f08337d9-->
Dưới đây, `ResNeXtBlock` nhận độ rộng đầu ra `num_channels` ($c$), số nhóm `groups` ($g$) và tỷ số cổ chai `bot_mul` ($b/c$). Giống hệt trong `Residual`, truyền `strides=2` sẽ giảm một nửa chiều cao và chiều rộng đồng thời tự động bật phép chiếu nhánh tắt $1 \times 1$.

<!--en:ce969008-->
Ta hãy kiểm tra xem một khối 32 kênh với 16 nhóm và `bot_mul=1` có giữ nguyên kích thước tensor đầu vào hay không.

<!--en:43536b51-->
### DenseNet

<!--en:307785f8-->
Trong khi khối phần dư cộng đầu ra vào đầu vào ($\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$), giữ cố định độ rộng kênh và hòa trộn đặc trưng cũ với mới, thì *DenseNet* (mạng tích chập kết nối dày đặc) :cite:`Huang.Liu.Van-Der-Maaten.ea.2017` lại *ghép nối* đầu ra của mỗi tầng vào đầu vào dọc theo chiều kênh:

<!--en:88f97c2c-->
trong đó $[\cdot, \cdot]$ ký hiệu phép ghép nối theo kênh. Không có thông tin nào bị ghi đè: $\mathbf{x}_k$ lưu giữ nguyên vẹn đầu vào ban đầu của khối cùng với đầu ra của tất cả $k$ tầng đứng trước, nối trực tiếp mọi tầng với mọi tầng trước nó trong khối. :numref:`fig_densenet_block` minh họa một khối DenseNet gồm hai tầng.

<!--en:0759dfd9-->
![Một khối DenseNet gồm hai tầng với tốc độ tăng trưởng 32. Mỗi tầng nối thêm 32 kênh đầu ra vào đầu vào của nó, nên đầu vào 64 kênh tăng lên 96 rồi 128 kênh, và mọi tầng đều nhìn thấy đầu ra của tất cả các tầng đứng trước.](../img/arch-densenet-block.svg)

<!--en:faec3e00-->
Bên trong một khối DenseNet, mỗi phép tích chập tuân theo thứ tự tiền kích hoạt (chuẩn hóa theo batch $\to$ ReLU $\to$ tích chập không hệ số điều chỉnh), cấu hình cũng được khảo sát cho ResNet ở phần bài tập bên dưới. Số lượng kênh mới được mỗi tầng nối thêm (bằng 32 trong :numref:`fig_densenet_block`) gọi là *tốc độ tăng trưởng* (growth rate). Vì độ rộng kênh tăng tuyến tính bên trong mỗi khối, DenseNet chèn một *tầng chuyển tiếp* (transition layer) giữa hai khối liên tiếp – áp dụng tích chập $1 \times 1$ để nén số kênh và gộp trung bình sải bước 2 để giảm một nửa chiều cao và chiều rộng. Một mạng DenseNet hoàn chỉnh xếp chồng bốn khối được ngăn cách bởi các tầng chuyển tiếp, phản chiếu bốn giai đoạn của ResNet-18 (Bài tập :exref:`ex_resnet-densenet` hướng dẫn xây dựng và huấn luyện một mạng như vậy).

<!--en:4ef70d83-->
DenseNet đạt độ chính xác trên ImageNet ngang ngửa ResNet với ít tham số hơn – thành quả được các tác giả quy cho khả năng tái sử dụng đặc trưng triệt để. Tuy nhiên, nhược điểm thực tế của nó nằm ở bộ nhớ kích hoạt. Mặc dù số lượng bản đồ đặc trưng *riêng biệt* chỉ tăng tuyến tính theo độ sâu của khối, cách lập trình trực tiếp lại cấp phát một tensor ghép nối mới rộng hơn (kèm bản sao đã chuẩn hóa của nó) ở mỗi tầng rồi lưu vào bộ nhớ đệm cho lan truyền ngược, khiến mức tiêu thụ bộ nhớ tăng *bậc hai* theo độ sâu trừ phi dùng các bản lập trình chuyên biệt tính lại tensor trung gian trong lượt truyền ngược :cite:`pleiss2017memory`. Nhánh tắt phần dư cộng tính tránh được hoàn toàn chi phí bộ nhớ phụ trội này – một lý do then chốt khiến kết nối tắt cộng tính trở thành lựa chọn mặc định phổ quát trong học sâu.

<!--en:c29e608b-->
Dẫu vậy, các kết nối tắt ghép nối vẫn giữ vai trò trung tâm trong một họ kiến trúc lớn: mạng *U-Net* :cite:`Ronneberger.Fischer.Brox.2015` cho phân vùng ảnh, vốn giảm mẫu ảnh qua từng giai đoạn rồi tăng mẫu ngược về độ phân giải đầy đủ, ghép nối mỗi bản đồ đặc trưng vừa tăng mẫu với bản đồ độ phân giải cao tương ứng từ nhánh mã hóa. Vì phép ghép nối chỉ diễn ra đúng một lần ở mỗi mức tỷ lệ không gian thay vì ở mọi tầng, dung lượng bộ nhớ vẫn rất vừa phải; chính mạng xương sống U-Net này về sau đã trở thành nền tảng cho các mô hình khuếch tán ảnh hiện đại (:numref:`sec_diffusion-images`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:6208eea3-->
Đáng ngạc nhiên là việc xếp chồng thêm nhiều tầng trong một mạng tuần tự có chuẩn hóa theo batch lại có thể làm *tăng* mất mát huấn luyện so với mô hình nông hơn, dù lớp hàm của kiến trúc sâu hơn chứa trọn lớp hàm của kiến trúc nông hơn. Khối phần dư giải quyết hiện tượng suy thoái này bằng cách học lượng hiệu chỉnh cộng tính $\mathbf{x} + g(\mathbf{x})$: ánh xạ đồng nhất nay nằm tại $g = 0$, và nhánh tắt giữ cho gradient nhất quán cùng bề mặt mất mát trơn tru khi độ sâu tăng lên. Trên Fashion-MNIST, mạng tuần tự 56 tầng huấn luyện kém hơn mạng 20 tầng, trái lại khi có nhánh tắt phần dư thì mô hình 56 tầng huấn luyện tốt hơn. Sắp xếp thành bốn giai đoạn kèm chuẩn hóa theo batch, các khối phần dư tạo nên ResNet-18 (đạt ~93% độ chính xác kiểm định trên Fashion-MNIST sau 10 epoch) và mở rộng trơn tru vượt mốc 150 tầng. ResNeXt mở rộng các khối cổ chai ở cùng chi phí nhờ tích chập theo nhóm, còn DenseNet đánh đổi nhánh tắt cộng tính lấy ghép nối đặc trưng với chi phí bộ nhớ cao hơn. Kể từ đó, kết nối phần dư đã trở thành xương sống không thể thiếu của hầu hết mọi kiến trúc hiện đại, bao gồm cả các mô hình Transformer trong :numref:`chap_transformers`.

<!--en:2294243a-->
## Bài tập

<!--en:1cfa2051-->
1. **Khối Inception so với khối phần dư.** Trong cấu hình `arch` của GoogLeNet (:numref:`sec_googlenet`), khối thứ hai của giai đoạn giữa có độ rộng các nhánh là $c_1 = 160$, $c_2 = (112, 224)$, $c_3 = (24, 64)$ và $c_4 = 64$, ánh xạ từ 512 kênh đầu vào sang 512 kênh đầu ra. Hãy so sánh khối này với một khối `Residual` 512 kênh dùng nhánh tắt đồng nhất:
    1. Hãy đếm số trọng số tích chập và số phép nhân-cộng trên mỗi điểm ảnh đầu ra của cả hai khối (bỏ qua hệ số điều chỉnh và tham số chuẩn hóa theo batch).
    1. Một khối `Residual` có nhánh phần dư xuất ra 0 sẽ tính ra ánh xạ đồng nhất trên đầu vào không âm (điều kiện luôn thỏa mãn mỗi khi khối đứng sau ReLU); hãy kiểm tra đầu ra của `bn2` ở chế độ huấn luyện và chế độ dự đoán khi `conv2` bị triệt tiêu về 0, đồng thời nêu rõ giá trị tham số nào của `bn2` biến khối thành ánh xạ đồng nhất chính xác ở cả hai chế độ. Liệu có cách chọn tham số nào giúp khối Inception bốn nhánh tính ra ánh xạ đồng nhất trên đầu vào không âm hay không?

<!--en:3d66c141-->
1. **Thứ tự tiền kích hoạt.** :citet:`He.Zhang.Ren.ea.2016*1` đưa chuẩn hóa theo batch và ReLU lên *trước* mỗi phép tích chập ($\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$) đồng thời bỏ ReLU sau phép cộng, nhờ đó mỗi khối tính $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$ với xa lộ đồng nhất hoàn toàn nguyên vẹn (cùng thứ tự được dùng bên trong các khối DenseNet ở :numref:`sec_densenet`).
    1. Với $K$ khối tiền kích hoạt xếp chồng, hãy biểu diễn $\mathbf{x}_K$ theo $\mathbf{x}_0$ cùng đầu ra của các nhánh, và chứng minh rằng ma trận Jacobi $\partial \mathbf{x}_K / \partial \mathbf{x}_0$ chứa đúng ma trận đơn vị $\mathbf{I}$ như một số hạng cộng tính.
    1. Với $K$ khối `Residual` hậu kích hoạt tiêu chuẩn (mỗi khối áp dụng một hàm ReLU sau phép cộng), nhân tử nào thay thế cho $\mathbf{I}$ trong $\partial \mathbf{x}_K / \partial \mathbf{x}_0$?

<!--en:75ba313b-->
1. [code] **Gradient của các mạng tuần tự.** ● :citet:`He.Zhang.Ren.ea.2016` nhận xét rằng các mạng tuần tự có chuẩn hóa theo batch không hề bị tiêu biến gradient dù vẫn suy thoái theo độ sâu. Hãy kiểm chứng nhận xét này trên bốn mạng 20 và 56 tầng của :numref:`subsec_plain_residual`:
    1. Tại thời điểm khởi tạo và sau 1 epoch huấn luyện, hãy tính gradient của mất mát trên một minibatch rồi vẽ chuẩn Frobenius của gradient trọng số ở từng tầng tích chập theo chỉ số tầng cho cả bốn mạng. Gradient của mạng tuần tự 56 tầng có bị tiêu biến khi lùi về phía đầu vào không?
    1. Hãy huấn luyện mạng tuần tự 56 tầng trong 20 epoch thay vì 5 epoch. Mất mát huấn luyện của nó có bắt kịp mạng tuần tự 20 tầng không?

<!--en:c8b7e14f-->
1. [code] **ResNet-34 và các khối cổ chai ResNet-50.** ● Bảng 1 của :citet:`He.Zhang.Ren.ea.2016` định nghĩa từ ResNet-18 đến ResNet-152 theo độ sâu các giai đoạn và loại khối.
    1. Hãy dựng ResNet-34 (`arch=((3, 64), (4, 128), (6, 256), (3, 512))`) bằng lớp `ResNet` và so sánh số lượng tham số của nó với `ResNet18`.
    1. ResNet-50 thay khối `Residual` hai tầng bằng khối cổ chai ba tầng (tầng $1 \times 1$ thu hẹp độ rộng $4\times$, tầng $3 \times 3$ và tầng $1 \times 1$ khôi phục độ rộng – lập trình bằng `ResNeXtBlock` với `groups=1, bot_mul=0.25`) ở các độ rộng đầu ra giai đoạn lớn gấp $4\times$ là `(256, 512, 1024, 2048)`. Hãy so sánh số tham số và số phép nhân-cộng của một khối cổ chai ResNet-50 có độ rộng $4c$ với một khối `Residual` của ResNet-34 có độ rộng $c$, sau đó ghi đè phương thức `stage` trong một lớp con của `ResNet` để dựng ResNet-50 và kiểm chứng tổng số tham số của nó.

<!--en:0bb65924-->
1. [code] **Nhánh tắt giảm mẫu ResNet-D.** Trong một khối `Residual` sải bước 2, phép tích chập nhánh tắt $1 \times 1$ sải bước 2 chỉ lấy mẫu một trong bốn vị trí không gian và bỏ đi ba vị trí còn lại. :citet:`He.Zhang.Zhang.ea.2019` thay nó bằng gộp trung bình $2 \times 2$ sải bước 2 nối tiếp bởi tích chập $1 \times 1$ sải bước 1 và chuẩn hóa theo batch. Hãy lập trình nhánh tắt ResNet-D này trong một lớp con của `Residual`, xác nhận rằng nó giữ nguyên kích thước đầu ra cũng như số tham số, rồi so sánh độ chính xác kiểm định sau 10 epoch trên Fashion-MNIST với `ResNet18` qua vài lần chạy.

<!--en:9e4e8c78-->
1. [code] **ResNet-18 tiền kích hoạt.** ● Hãy lập trình khối tiền kích hoạt của :citet:`He.Zhang.Ren.ea.2016*1` thành một biến thể của `Residual`, ghi đè `stage` trong một lớp con của `ResNet` để xếp chồng khối đó, và so sánh đường cong huấn luyện của nó với `ResNet18`.

<!--en:fecf63c0-->
1. [code] **DenseNet.** ● Hãy dựng và huấn luyện mạng DenseNet của :numref:`sec_densenet`, sau đó kiểm kê số tham số và bộ nhớ kích hoạt của nó.
    1. Hãy lập trình lớp `DenseBlock` áp dụng `num_convs` khối con $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{3\times 3}\text{ without bias})$ và ghép nối mỗi đầu ra gồm `growth_rate` kênh vào đầu vào dọc theo trục kênh, cùng với một tầng chuyển tiếp $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{1\times 1}\text{ without bias} \to \textrm{AvgPool}_{2\times 2, s=2})$. Hãy kiểm tra trên đầu vào 3 kênh rằng một khối DenseNet có 2 phép tích chập và tốc độ tăng trưởng 10 sẽ trả về $3 + 10 + 10 = 23$ kênh, và một tầng chuyển tiếp 10 kênh sẽ nén xuống 10 kênh đồng thời giảm một nửa chiều cao và chiều rộng.
    1. Hãy lắp ráp một mạng DenseNet từ khối gốc của `ResNet`, bốn khối DenseNet gồm 4 phép tích chập mỗi khối với tốc độ tăng trưởng 32, các tầng chuyển tiếp giảm một nửa số kênh giữa hai khối liên tiếp, và chuỗi $\textrm{BN} \to \textrm{ReLU}$ trước đầu phân loại của `ResNet`. Hãy huấn luyện mô hình trên Fashion-MNIST cỡ $96 \times 96$ rồi so sánh số tham số, độ chính xác kiểm định và thời gian chạy mỗi epoch với `ResNet18`.
    1. Xét một khối DenseNet có $n$ phép tích chập, mỗi phép sinh ra $r$ kênh trên đầu vào $c$ kênh, đặt cạnh $n$ khối `Residual` có độ rộng không đổi $c$. Trong cách lập trình ngây thơ giữ lại mọi tensor đầu vào đã ghép nối cho lượt truyền ngược, phép tích chập thứ $i$ tiêu thụ bao nhiêu kênh, và tổng số kênh đó lấy theo $i = 1, \ldots, n$ là bao nhiêu? Hãy so sánh tổng này với $2nc$ kênh mà $n$ khối phần dư giữ lại và $c + nr$ kênh riêng biệt được lưu theo :citet:`pleiss2017memory` tại $c = 64, r = 32, n = 6$.
   :exlabel:`ex_resnet-densenet`

<!--en:a60bc53b-->
[Thảo luận](https://d2l.discourse.group/t/85)

<!--en:3813142b-->
[Thảo luận](https://d2l.discourse.group/t/86)

<!--en:8ff75b28-->
[Thảo luận](https://d2l.discourse.group/t/8737)

<!--en:21ad2648-->
[Thảo luận](https://d2l.discourse.group/t/18006)

<!--en:b6e21988-->
Mạng phần dư: ResNet, ResNeXt và DenseNet<br>**nghịch lý suy thoái · lớp hàm lồng nhau · nhánh tắt cộng tính · ResNet-18 · tích chập theo nhóm và ghép nối**

<!--en:2270986f-->
::: {.slide title="Nghịch lý suy thoái trong các mạng sâu tuần tự"}

<!--en:0156804f-->
[Động lực và bài toán tối ưu hóa]{.kicker}

<!--en:2fdab455-->
- **Mạng tuần tự sâu hơn lại khớp dữ liệu huấn luyện kém hơn:** Mạng tích chập tuần tự 56 tầng kết thúc với mất mát *huấn luyện* cao hơn ($\approx 0.28$) so với mạng tuần tự 20 tầng ($0.20$), loại trừ khả năng quá khớp.

<!--en:0abde548-->
- **Chứng minh tồn tại mang tính kiến thiết:** Sao chép mạng 20 tầng và đặt 36 tầng còn lại thành ánh xạ đồng nhất $f(\mathbf{x}) = \mathbf{x}$ chứng tỏ tồn tại nghiệm sâu đạt mất mát $\le 0.20$ – chỉ là SGD không xấp xỉ nổi $f(\mathbf{x}) = \mathbf{x}$ qua các tầng phi tuyến tuần tự.

<!--en:312c253c-->
::: {.slide title="Lớp hàm lồng nhau đảm bảo cải thiện đơn điệu"}

<!--en:5e8a4952-->
[Khung lý thuyết]{.kicker}

<!--en:d926bdde-->
Xét một dãy các họ mô hình $\mathcal{F}_1, \mathcal{F}_2, \ldots, \mathcal{F}_K$ tìm cách xấp xỉ ánh xạ đích $f^*$:

<!--en:148e4bc2-->
- **Các lớp không lồng nhau ($\mathcal{F} \not\subseteq \mathcal{F}'$):** Mở rộng tầng mà không bảo toàn các ánh xạ hiện có có thể đẩy toàn bộ lớp hàm lệch xa khỏi $f^*$.

<!--en:e5cc70df-->
- **Các lớp lồng nhau ($\mathcal{F} \subseteq \mathcal{F}'$):** Đảm bảo mức mất mát tốt nhất có thể đạt được không bao giờ xấu đi khi tăng độ sâu:
  $$\mathcal{F} \subseteq \mathcal{F}' \implies \min_{f \in \mathcal{F}'} L(f) \le \min_{f \in \mathcal{F}} L(f)$$

<!--en:87f897b9-->
- **Khoảng trống tối ưu hóa:** Tầng tuần tự $\textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x}))$ *có thể* biểu diễn $\mathbf{x}$ trên miền $\mathbf{x} \ge 0$, nên về lý thuyết các lớp hàm tuần tự vẫn lồng nhau – nhưng ánh xạ đồng nhất lại nằm ở một cấu hình trọng số nội tại hiểm hóc mà SGD không vươn tới được.

<!--en:6d68295f-->
::: {.slide title="Khối phần dư: học lượng hiệu chỉnh quanh ánh xạ đồng nhất"}

<!--en:836521cf-->
[Khối phần dư]{.kicker}

<!--en:352c74d5-->
Thay vì ép khối xếp chồng tham số hóa trực tiếp ánh xạ mong muốn $f(\mathbf{x})$, khối phần dư học lượng hiệu chỉnh *phần dư* $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ rồi cộng ngược đầu vào qua kết nối tắt:

<!--en:cba7621a-->
- **Ánh xạ đồng nhất nằm ngay tại gốc tọa độ ($g(\mathbf{x}) = \mathbf{0}$):**
  $$f(\mathbf{x}) = \mathbf{x} + g(\mathbf{x})$$

<!--en:19a9f8bd-->
- **Đưa khối về đồng nhất cực kỳ dễ:** Để phép biến đổi của khối trở thành $\mathbf{x}$, chỉ cần đẩy các trọng số (hoặc cặp tham số BatchNorm cuối $\gamma_2, \beta_2$) của nhánh phần dư $g$ về 0.

<!--en:f107f1ae-->
- **Tiền điều kiện hóa quanh đồng nhất:** Ngay cả khi $g(\mathbf{x}) \neq \mathbf{0}$, việc học những tinh chỉnh nhiễu loạn nhỏ quanh $\mathbf{x}$ có điều kiện số tốt hơn hẳn so với học mới hoàn toàn một phép biến đổi tọa độ gần đồng nhất.

<!--en:ede30e22-->
::: {.slide title="Xa lộ gradient đồng nhất xuyên suốt chiều sâu"}

<!--en:45a1a20f-->
[Phân tích ma trận Jacobi lan truyền ngược]{.kicker}

<!--en:958253b1-->
- **Thành phần đơn vị cộng tính $\mathbf{I}$:** Khai triển $\mathbf{x}_L = \mathbf{x}_\ell + \sum g_k$, dẫn thẳng gradient ngược dòng $\partial L / \partial \mathbf{x}_L$ về các tầng đầu $\mathbf{x}_\ell$ mà không phải nhân qua chuỗi ma trận trọng số trung gian.

<!--en:dbc5ca70-->
::: {.slide title="Nhánh tắt đồng nhất so với nhánh tắt chiếu 1×1"}

<!--en:c92c7fa9-->
[Cấu trúc liên kết khối]{.kicker}

<!--en:5d018d98-->
Khối `Residual` cơ bản của ResNet xếp chồng hai phép tích chập $3\times 3$ không hệ số điều chỉnh kèm chuẩn hóa theo batch, cộng nhánh tắt trước hàm ReLU thứ hai, và dùng phép chiếu $1\times 1$ bất cứ khi nào kích thước thay đổi:

<!--en:e249fb2e-->
- **Nhánh tắt đồng nhất (trái, cùng kích thước):** Khi $c_{\textrm{o}} = c_{\textrm{i}}$ và sải bước $s = 1$, đầu vào $\mathbf{x}$ được cộng trực tiếp với **0 tham số tăng thêm**.

<!--en:d69c0764-->
- **Nhánh tắt chiếu (phải, giảm mẫu):** Khi $c_{\textrm{o}} \neq c_{\textrm{i}}$ hoặc sải bước $s = 2$, phép tích chập cỡ $1\times 1$ có sải bước $s$ kèm BatchNorm sẽ chiếu $\mathbf{x}$ cho khớp kích thước không gian và độ rộng kênh.

<!--en:878951c7-->
- **Điều kiện triệt tiêu nhánh:** Đặt $\gamma_2 = \beta_2 = 0$ ở tầng BatchNorm thứ hai sẽ triệt tiêu nhánh phần dư ở cả chế độ huấn luyện lẫn đánh giá, khôi phục $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$ với $\mathbf{x} \ge 0$.

<!--en:b75c468c-->
::: {.slide title="Lập trình khối phần dư" except="jax"}

<!--en:a4fbb6b9-->
[Lập trình mã nguồn]{.kicker}

<!--en:7238f9e5-->
Bật `use_1x1conv` hoặc `strides != 1` sẽ kích hoạt nhánh tắt chiếu $1\times 1$ gồm `conv3` + `bn3`:

<!--en:cb5c1623-->
::: {.slide title="Lập trình khối phần dư: các tầng tích chập" only="jax"}

<!--en:a4fbb6b9-2-->
[Lập trình mã nguồn]{.kicker}

<!--en:7238f9e5-2-->
Bật `use_1x1conv` hoặc `strides != 1` sẽ kích hoạt nhánh tắt chiếu $1\times 1$ gồm `conv3` + `bn3`:

<!--en:376dc88d-->
::: {.slide title="Lập trình khối phần dư: nhánh tắt và lượt truyền xuôi" only="jax"}

<!--en:fd54fe25-->
::: {.slide title="Kiểm chứng bảo toàn kích thước và giảm mẫu sải bước 2"}

<!--en:b1e57915-->
[Kiểm tra kích thước khối]{.kicker}

<!--en:f80f8026-->
::: {.slide title="Phép thử có kiểm soát: mạng tuần tự và ResNet 20 so với 56 tầng"}

<!--en:609d293c-->
[Tái hiện hiện tượng suy thoái]{.kicker}

<!--en:a6240732-->
Để kiểm tra sạch hiện tượng suy thoái trên Fashion-MNIST cỡ $28\times 28$, ta dựng `DeepNet` ($6n+2$ tầng: khối gốc $3\times 3$ gồm 16 kênh, ba giai đoạn gồm $n$ khối ở độ rộng 16, 32, 64 và đầu tuyến tính sau gộp) rồi đối chiếu `plain_block` với `Residual` tại $n=3$ (20 tầng) và $n=9$ (56 tầng):

<!--en:9489ec14-->
- **Mạng tuần tự bị suy thoái (mất mát $56 > 20$):** Mạng tuần tự 56 tầng (nét đứt đỏ) nằm *cao hơn hẳn* mạng tuần tự 20 tầng (nét đứt xanh) ở mọi epoch, kết thúc ở mức mất mát huấn luyện **$0.25\text{--}0.30$ so với $0.20$**.

<!--en:4b933554-->
- **Nhánh tắt phần dư đảo ngược thứ tự (mất mát $56 < 20$):** Thêm nhánh tắt mà không tốn thêm một tham số thân mạng nào giúp kéo ResNet 56 tầng (nét liền đỏ) xuống **$0.15\text{--}0.17$**, đánh bại cả hai mô hình 20 tầng ($\approx 0.19$).

<!--en:bd41cc28-->
::: {.slide title="Kiến trúc ResNet-18: khối gốc, bốn giai đoạn, đầu gộp"}

<!--en:1cb9acb5-->
[Kiến trúc ResNet-18]{.kicker}

<!--en:4d7d3831-->
Ở quy mô đầy đủ, ResNet đặt bốn giai đoạn phần dư bên trong khuôn mẫu gốc–thân–đầu của GoogLeNet:

<!--en:cb9e0c1b-->
- **Khối gốc giảm mẫu 4× (1 tầng trọng số):** Tích chập 64 kênh cỡ $7\times 7$ sải bước 2 ($p=3$) + BatchNorm + ReLU + gộp cực đại cỡ $3\times 3$ sải bước 2 ($p=1$) ánh xạ $96\times 96 \to 24\times 24$.

<!--en:7402d91d-->
- **Bốn giai đoạn phần dư (16 tầng trọng số):** Mỗi giai đoạn xếp chồng 2 khối `Residual` ở độ rộng $(64, 128, 256, 512)$. Giai đoạn 1 giữ kích thước $24\times 24$; các giai đoạn 2–4 mở đầu bằng khối chiếu sải bước 2 (hạ độ phân giải từ $24$ $\to$ $12$ $\to$ $6$ $\to$ $3$).

<!--en:f029ef7a-->
- **Đầu phân loại sau gộp (1 tầng trọng số):** Gộp trung bình toàn cục + tầng tuyến tính $512 \to 10$ ($1 + 16 + 1 = 18$ tầng, **11.18M tham số**).

<!--en:9bfa17c0-->
::: {.slide title="Xây dựng giai đoạn và vết kích thước trong ResNet-18" layout="tall-output"}

<!--en:a1b2534c-->
[Khuôn mẫu giai đoạn và kích thước]{.kicker}

<!--en:d50d524c-->
Trong `ResNet.stage`, khối đầu tiên của các giai đoạn 2, 3 và 4 (`not first_block`) giảm một nửa chiều cao và chiều rộng đồng thời nhân đôi số kênh:

<!--en:906819fe-->
::: {.slide title="Huấn luyện ResNet-18 trên Fashion-MNIST"}

<!--en:3078e51d-->
[Bằng chứng thực nghiệm]{.kicker}

<!--en:e48c6213-->
Vì chuẩn hóa theo batch đi sau mọi phép tích chập, ResNet-18 huấn luyện ổn định ở tốc độ học đỉnh $\eta_0 = 0.1$ qua 10 epoch trên Fashion-MNIST cỡ $96\times 96$:

<!--en:653412df-->
- **Độ chính xác cao với số trọng số ít hơn $4\times$ so với VGG:** Đạt độ chính xác kiểm định **$\approx 93\%$** với $11.2\text{M}$ tham số ($319\text{M}$ phép nhân-cộng ở cỡ $96\times 96$), ngang bằng VGG độ rộng một phần tư ($43.1\text{M}$ tham số ở cỡ $224\times 224$).

<!--en:de20ae78-->
- **Khoảng trống ghi nhớ khi thiếu điều chuẩn hiện đại:** ResNet-18 ép mất mát huấn luyện xuống dưới $0.01$ trong khi mất mát kiểm định chững quanh $0.27$, tạo động lực cho các công thức tăng cường dữ liệu và điều chuẩn của §{sec_training_recipes}.

<!--en:3f3fd74a-->
::: {.slide title="ResNeXt: mở rộng khối cổ chai nhờ tích chập theo nhóm"}

<!--en:ce700238-->
[ResNeXt và lực lượng nhóm]{.kicker}

<!--en:fb7cd37a-->
Nhân đôi độ rộng kênh làm chi phí tích chập đầy đủ tăng gấp bốn lần ($c_{\textrm{i}} c_{\textrm{o}} k^2$). *ResNeXt* (Xie và cộng sự, 2017) mở rộng cổ chai bên trong ở cùng chi phí bằng cách chia phép tích chập $3\times 3$ thành $g$ nhóm độc lập (*lực lượng nhóm*):

<!--en:63b8636d-->
- **Mức tiết kiệm của tích chập $3\times 3$ theo nhóm:** Chia $b$ kênh cổ chai thành $g$ nhóm gồm $b/g$ kênh giúp cắt giảm trọng số tầng $3\times 3$ đi $g$ lần, từ $9b^2$ xuống $9(b/g)^2 \cdot g = 9b^2/g$.

<!--en:dbeabe0f-->
- **Trộn toàn phần bằng tích chập $1\times 1$:** Kẹp tầng $3\times 3$ theo nhóm vào giữa hai tầng tích chập đầy đủ cỡ $1\times 1$ ($c \to b$ và $b \to c$, tốn $2cb$ trọng số) để các nhóm trao đổi thông tin ở mỗi khối.

<!--en:60e6ed72-->
- **Rộng hơn với chi phí tương đương:** ResNet-50 ($c=256, b=64, g=1$) dùng $2(256)(64) + 9(64^2) = 69{,}632$ trọng số; ResNeXt-50 ($b=128, g=32$) nhân đôi độ rộng cổ chai lên $128$ với $2(256)(128) + 9(128^2)/32 = 70{,}144$ trọng số (+0.7%), kéo lỗi top-1 trên ImageNet từ **23.9% xuống 22.2%**.

<!--en:498b2b8d-->
::: {.slide title="Lập trình khối ResNeXt" except="jax,tensorflow"}

<!--en:9b7d005a-->
[Mã nguồn ResNeXt]{.kicker}

<!--en:3a085d5d-->
`ResNeXtBlock` tổng quát hóa cả `Residual` lẫn khối cổ chai của ResNet-50 thành một mô-đun tái sử dụng duy nhất:

<!--en:ab635393-->
::: {.slide title="Lập trình khối ResNeXt: các tầng tích chập" only="jax"}

<!--en:9b7d005a-2-->
[Mã nguồn ResNeXt]{.kicker}

<!--en:3a085d5d-2-->
`ResNeXtBlock` tổng quát hóa cả `Residual` lẫn khối cổ chai của ResNet-50 thành một mô-đun tái sử dụng duy nhất:

<!--en:ff43aa48-->
::: {.slide title="Lập trình khối ResNeXt: nhánh tắt và lượt truyền xuôi" only="jax"}

<!--en:9bbd7673-->
::: {.slide title="Lập trình khối ResNeXt: các tầng tích chập" only="tensorflow"}

<!--en:9b7d005a-3-->
[Mã nguồn ResNeXt]{.kicker}

<!--en:3a085d5d-3-->
`ResNeXtBlock` tổng quát hóa cả `Residual` lẫn khối cổ chai của ResNet-50 thành một mô-đun tái sử dụng duy nhất:

<!--en:f2c5645c-->
::: {.slide title="Lập trình khối ResNeXt: nhánh tắt và lượt truyền xuôi" only="tensorflow"}

<!--en:d23096d6-->
::: {.slide title="DenseNet: ghép nối kênh so với bộ nhớ kích hoạt bậc hai"}

<!--en:f60f1971-->
[DenseNet và các kiểu nối tắt]{.kicker}

<!--en:8cd321fd-->
Thay vì cộng $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$, *DenseNet* (Huang và cộng sự, 2017) ghép nối đầu ra gồm $r$ kênh (*tốc độ tăng trưởng*) của mỗi tầng vào toàn bộ các bản đồ đặc trưng đứng trước:

<!--en:7394b097-->
- **Tái sử dụng đặc trưng tường minh:**
  $$\mathbf{x}_k = [\mathbf{x}_{k-1},\; f_k(\mathbf{x}_{k-1})]$$
  Sau $n$ tầng trên đầu vào $c$ kênh, tensor có $c + n r$ kênh, và các tầng chuyển tiếp (tích chập $1\times 1$ + gộp trung bình $2\times 2$) nén độ rộng giữa các khối DenseNet.

<!--en:074c3fd7-->
- **Vì sao nhánh tắt cộng tính thắng thế trong thực tế (cạm bẫy bộ nhớ):** Bản lập trình DenseNet ngây thơ cấp phát vùng đệm ghép nối mới có độ rộng $c + (i-1)r$ ở mỗi tầng $i=1,\ldots,n$ cho lan truyền ngược, tiêu tốn $\sum_{i=1}^n (c + (i-1)r) = nc + \frac{n(n-1)}{2}r = \Theta(n^2 r)$ bộ nhớ kích hoạt (ví dụ $10{,}368$ kênh so với $3{,}072$ của ResNet tại $n=24, c=64, r=32$).

<!--en:939e954f-->
::: {.slide title="ResNet tiền kích hoạt và kết nối tắt U-Net"}

<!--en:274d47c8-->
[Biến thể và mở rộng]{.kicker}

<!--en:80eceb16-->
- **ResNet tiền kích hoạt (He và cộng sự, 2016b):** Đưa chuỗi $\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$ vào trong $g(\mathbf{x})$ và bỏ ReLU sau phép cộng để thu được ma trận Jacobi đồng nhất chính xác $\mathbf{I}$ qua độ sâu tùy ý.

<!--en:c258091b-->
- **Nhánh tắt ResNet-D (He và cộng sự, 2019):** Đặt gộp trung bình $2 \times 2$ sải bước 2 trước tích chập $1 \times 1$ sải bước 1 để lấy mẫu 100% số điểm ảnh thay vì chỉ 25%.

<!--en:207e858a-->
::: {.slide title="Kiểm tra khái niệm: nhánh tắt, chi phí ResNeXt và bộ nhớ DenseNet"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:475a3a2c-->
Hãy thực hiện ba phép tính thiết kế dưới đây:

<!--en:2d7fb78f-->
1. **Cạm bẫy nhánh tắt sải bước 2 (ResNet-D):** Trong một khối `Residual` sải bước 2 trên bản đồ đặc trưng cỡ $24\times 24$, tầng `conv3` là phép tích chập cỡ $1\times 1$ với sải bước 2. Tầng `conv3` thực sự đọc bao nhiêu phần trong tổng số vị trí không gian $24\times 24$ của đầu vào, và ResNet-D khắc phục điều này ra sao?

<!--en:25b2759a-->
2. **FLOP của khối ResNet-50 so với ResNeXt-50:** Với $c = 512$, hãy kiểm chứng rằng khối cổ chai ResNet-50 ($b = 128, g = 1$) và khối ResNeXt-50 ($b = 256, g = 32$) có số lượng tham số gần như bằng hệt nhau.

<!--en:24782c56-->
3. **Tăng trưởng kênh trong DenseNet:** Một khối DenseNet nhận $c = 64$ kênh và chạy $n = 4$ tầng với tốc độ tăng trưởng $r = 32$. Có bao nhiêu kênh đầu ra được tạo thành, và tổng cộng bao nhiêu kênh đầu vào được đọc qua cả 4 phép tích chập?

<!--en:557b98b6-->
**Đáp án:**

<!--en:17dd4b9e-->
1. Hạt nhân $1\times 1$ sải bước 2 chỉ lấy mẫu các hàng chẵn và cột chẵn – tức **$1/4$ (25%) số điểm ảnh không gian**, bỏ phí $75\%$ còn lại. ResNet-D đặt thêm tầng gộp trung bình không tham số cỡ $2\times 2$ sải bước 2 trước tích chập $1\times 1$ sải bước 1 để mọi điểm ảnh đều đóng góp.

<!--en:f2aecbad-->
2. **ResNet-50:** $2(512)(128) + 9(128^2) = 131{,}072 + 147{,}456 = 278{,}528$ trọng số. **ResNeXt-50:** $2(512)(256) + 9(256^2)/32 = 262{,}144 + 18{,}432 = 280{,}576$ trọng số (chênh lệch $<0.8\%$ cho độ rộng cổ chai gấp $2\times$).

<!--en:c55fdc02-->
3. Độ rộng đầu ra là $64 + 4(32) = 192$ kênh. 4 tầng đọc tổng cộng $64 + 96 + 128 + 160 = 448$ kênh đầu vào đã ghép nối.

<!--en:3f4e4f9a-->
::: {.slide title="Tóm tắt: các ý chính về mạng phần dư"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:277a8607-->
- **ResNet ($\mathbf{x} + g(\mathbf{x})$):** Đặt ánh xạ đồng nhất tại $g=0$ ($\mathcal{F} \subseteq \mathcal{F}'$), khắc phục sự suy thoái ở mạng sâu tuần tự với bộ nhớ kích hoạt $O(n \cdot c)$.

<!--en:08978f77-->
- **ResNeXt ($g$ nhóm):** Giảm trọng số tầng $3 \times 3$ xuống $9b^2/g$, nhân đôi độ rộng cổ chai $b$ ở cùng số FLOP.

<!--en:7fab2417-->
- **DenseNet ($[\mathbf{x}, f(\mathbf{x})]$):** Ghép nối đặc trưng với tốc độ tăng trưởng $r$ nhưng tốn $O(n^2 r)$ bộ nhớ kích hoạt nếu lập trình ngây thơ.
