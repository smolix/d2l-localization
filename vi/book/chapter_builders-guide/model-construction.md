<!--en:986eb32f-->
# Mô-đun và xây dựng mô hình

<!--en:7d9b893f-->
Perceptron đa tầng trong :numref:`sec_mlp-implementation` chỉ có bốn mảng tham số, đủ nhỏ để tự quản lý thủ công. Các kiến trúc thực tế phức tạp hơn nhiều. Một mạng phần dư hiện đại cho thị giác máy tính xếp chồng hàng chục hoặc hàng trăm tầng, còn một mô hình ngôn ngữ như Llama 3 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024`, chứa 8 tỷ tham số trải qua 32 khối Transformer giống hệt nhau, phân bổ trọng số trên 291 mảng riêng biệt. Từng mảng một trong số đó đều phải được chuyển tới bộ tối ưu, ghi vào các bản checkpoint và đưa lên GPU. Tệ hơn nữa, việc bỏ sót một mảng không hề gây lỗi cú pháp: mảng đó chỉ âm thầm nằm yên không được huấn luyện hoặc không được lưu lại.

<!--en:bf206375-->
Các framework học sâu giải quyết bài toán quản lý sổ sách này bằng một khái niệm trừu tượng đệ quy duy nhất: *mô-đun* (module). Một mô-đun có thể biểu diễn một tầng đơn lẻ, một nhóm tầng hoặc toàn bộ mô hình. Nó sở hữu các tham số, sở hữu các mô-đun con và định nghĩa phép tính truyền xuôi ánh xạ đầu vào thành đầu ra. Vì các mô-đun lồng bên trong các mô-đun khác, mọi kiến trúc đều tạo thành một cây mô-đun (:numref:`fig_blocks`). Mọi framework đều tìm toàn bộ tham số bằng cách duyệt cây này, miễn là từng mô-đun con được *đăng ký* đúng cách với mô-đun cha của nó.

<!--en:7d26260e-->
Mục này mang tính thực hành, và bạn đọc nào đã từng tự xây dựng mô-đun tùy chỉnh có thể đọc lướt các phần cơ bản. Tuy nhiên, đừng bỏ qua cơ chế đăng ký mô-đun và cách nó gây lỗi âm thầm, bởi lỗi này cực kỳ dễ mắc phải. Chúng ta cũng sẽ xem cách viết các phép tính truyền xuôi tùy chỉnh (chẳng hạn như kết nối phần dư), cách khởi tạo trễ tự suy luận kích thước ngay khi chạy, và cách tách các siêu tham số kiến trúc vào một đối tượng cấu hình gọn nhẹ. Các mục tiếp theo sẽ tái sử dụng cùng phép duyệt cây đó để đếm tham số (:numref:`sec_parameters`), khởi tạo trọng số (:numref:`sec_init_param`), lưu checkpoint (:numref:`sec_read_write`) và đặt mô hình lên GPU (:numref:`sec_use_gpu`).

<!--en:3e7fa56c-->
![Cây mô-đun của MLP phần dư mà ta sẽ xây dựng ở cuối mục này. Mỗi cạnh mang tên mà mô-đun cha dùng để đăng ký mô-đun con, và đường dẫn tên từ gốc tới một tham số chính là tên của tham số đó, ở đây là `1.body.0.weight`. Các khối từ 2 đến 4 lặp lại cấu trúc của khối 1.](../img/bg-module-names.svg)

<!--en:cda27237-->
## Khái niệm trừu tượng mô-đun

<!--en:672f0b89-->
### Bộ chứa tuần tự và bảng đăng ký

<!--en:66d0b2e9-->
Mọi mô hình ta viết từ :numref:`sec_oo-design` tới nay đều là một mô-đun: `d2l.Module` kế thừa lớp mô-đun cơ sở của từng framework. Cách nhanh nhất để lắp ghép một chuỗi tầng nối tiếp là dùng *bộ chứa tuần tự* (sequential container), nối các mô-đun con lại lần lượt cái này sau cái kia. Dưới đây ta dựng một MLP gồm một tầng ẩn 256 nút ReLU và 10 đầu ra, khớp với :numref:`sec_mlp-implementation`, rồi truyền vào một minibatch gồm hai mẫu, mỗi mẫu có 20 đặc trưng.

<!--en:47fb3413-->
Trong Gluon, lớp cơ sở là `nn.Block`, `nn.Sequential` thêm các tầng qua `add`, và `initialize()` chuẩn bị tham số trước lần gọi đầu tiên (:numref:`sec_lazy_init`).

<!--en:ebd9ce5d-->
Trong PyTorch, lớp cơ sở là `nn.Module` và `nn.Sequential` nối chuỗi các tầng được truyền vào làm đối số.

<!--en:9a79a46c-->
Trong Keras, lớp cơ sở là `tf.keras.layers.Layer` (với các phương thức huấn luyện nằm trên `tf.keras.Model`) và `tf.keras.Sequential` nối chuỗi một danh sách các tầng.

<!--en:4b13f34e-->
Trong Flax NNX, lớp cơ sở là `nnx.Module`, `nnx.Sequential` nối chuỗi các đối số của nó, và các tầng cấp phát tham số ngay lúc khởi tạo bằng `rngs`.

<!--en:52e05fa0-->
Bên dưới hậu trường, bộ chứa lưu các mô-đun con trong một *bảng đăng ký* có thứ tự ánh xạ tên sang mô-đun con, và lượt truyền xuôi của nó duyệt qua bảng đó đúng theo thứ tự chèn vào.

<!--en:a044a938-->
In khối ra màn hình sẽ hiển thị các mô-đun con được đánh khóa theo chỉ số (`0`, `1`).

<!--en:57c6bea6-->
`named_children` trả về các cặp `(name, module)` (`'0'`, `'1'`, `'2'`).

<!--en:7b983492-->
Keras lưu các mô-đun con trong `net.layers` kèm tên được sinh tự động.

<!--en:9cca1e43-->
`nnx.state(net, nnx.Param)` liệt kê mọi tham số theo đường dẫn đi qua `layers`.

<!--en:f5a977e9-->
Mọi phép duyệt cây trên mô hình đều bắt đầu từ bảng đăng ký này. Việc thu thập tham số cho bộ tối ưu, tuần tự hóa trọng số xuống đĩa và chuyển tensor sang GPU đều đệ quy qua các mô-đun con đã đăng ký xuống tận từng tham số nút lá. Đối với các thao tác đó, một tầng chưa được đăng ký coi như không hề tồn tại.

<!--en:ada682c2-->
### Kế thừa lớp mô-đun

<!--en:89e15731-->
Bộ chứa tuần tự xử lý gọn gàng các chuỗi tuyến tính thẳng, nhưng nhiều kiến trúc lại rẽ nhánh, gộp nhánh hoặc tái sử dụng thành phần. Với bất kỳ cấu trúc nào vượt ra ngoài một chuỗi thẳng, ta kế thừa lớp mô-đun cơ sở của framework và lập trình hai phương thức: hàm tạo để khởi tạo các mô-đun con và phương thức truyền xuôi để quy định luồng dữ liệu đi qua chúng.

<!--en:46046445-->
Trong Gluon, phương thức truyền xuôi là `forward`.

<!--en:967a99bc-->
Trong PyTorch, phương thức truyền xuôi là `forward`.

<!--en:f2c88f80-->
Trong Keras, phương thức truyền xuôi là `call`.

<!--en:6c62ddea-->
Trong Flax NNX, phương thức truyền xuôi là `__call__`.

<!--en:0feda807-->
Dưới đây lại là mô hình MLP đó:

<!--en:1edf8555-->
Khởi tạo đối tượng `MLP` và gọi `net(X)` sẽ điều phối tới phương thức truyền xuôi tùy chỉnh của ta, ánh xạ batch đầu vào `X` cỡ $2 \times 20$ thành tensor đầu ra có kích thước `(2, 10)`:

<!--en:c1205484-->
Trong MXNet, `net.initialize()` tạo các tham số trước tiên.

<!--en:e0cdcdc2-->
Trong JAX, hàm tạo nhận một đối tượng `nnx.Rngs` tường minh.

<!--en:ca0193bc-->
Hai cơ chế ngầm đảm nhận phần việc nặng nhọc ở phía sau. Thứ nhất, phép gán `self.hidden = ...` không chỉ là lưu thuộc tính Python thông thường: lớp mô-đun cơ sở chặn phép gán qua `__setattr__`, nhận ra giá trị được gán là một mô-đun và đăng ký nó dưới tên thuộc tính (`hidden` và `out`). Chỉ riêng bước đăng ký tự động đó đã đủ để tham số của cả hai tầng đến được với bộ tối ưu. Thứ hai, ta không bao giờ phải tự viết phương thức truyền ngược: vi phân tự động (:numref:`sec_autograd`) tính sẵn gradient trực tiếp từ các phép toán đã thực hiện trong lượt truyền xuôi.

<!--en:1f2852f2-->
Hãy luôn gọi mô-đun dưới dạng `net(X)`.

<!--en:f865e868-->
Gọi trực tiếp `forward` sẽ bỏ qua các hook mà `__call__` thực thi (:numref:`sec_repro`).

<!--en:4e77c132-->
Gọi trực tiếp `call` sẽ bỏ qua `__call__`, vốn chịu trách nhiệm khởi tạo các biến trì hoãn ở lần gọi đầu tiên (:numref:`sec_lazy_init`).

<!--en:0f3eecde-->
## Bộ chứa mô-đun

<!--en:4bc16e58-->
### Viết một bộ chứa

<!--en:262ec370-->
Một bộ chứa tuần tự chỉ có đúng hai nhiệm vụ: đăng ký từng mô-đun con khi nó được thêm vào, và truyền đầu vào đi qua chúng theo đúng thứ tự. Tự lập trình một phiên bản tối giản giúp làm rõ chính xác cách cơ chế đăng ký vận hành – cũng như chỗ nào nó có thể gặp trục trặc.

<!--en:de02ee59-->
`register_child` thêm một khối vào bảng đăng ký (vốn chỉ lưu tham chiếu yếu, nên `self._layers` giữ cho các khối không bị thu hồi bộ nhớ).

<!--en:582c835a-->
`add_module` đăng ký từng mô-đun con bằng khóa chuỗi chỉ số, và `children()` duyệt qua bảng đăng ký theo thứ tự chèn vào.

<!--en:e82d118f-->
`__setattr__` của Keras tự động quét bên trong các danh sách, bộ và từ điển của Python, theo dõi mọi tầng trong `self.modules`.

<!--en:f4c97958-->
`nnx.List` bọc một dãy mô-đun thành bộ chứa được theo dõi trên đồ thị dưới thuộc tính `modules`.

<!--en:09aff31d-->
Lớp `MySequential` tự viết của ta hoạt động giống hệt bộ chứa tích hợp sẵn:

<!--en:daa9bfc9-->
### Đặt các tầng trong danh sách thuần

<!--en:324701e9-->
Điều gì xảy ra nếu ta lưu các tầng trong một `list` Python thông thường, giống như bất kỳ ai chưa quen với cơ chế đăng ký mô-đun vẫn hay làm? Lượt truyền xuôi vẫn lặp qua danh sách đó bình thường, nhưng một `list` thuần không phải là mô-đun. Liệu framework có còn tìm thấy các tầng nằm bên trong nó không?

<!--en:47823bc2-->
Khối dưới đây giữ các tầng trong một danh sách thuần. `net.initialize()` duyệt bảng đăng ký nên không thể chạm tới chúng; ta đành tự khởi tạo từng tầng bằng tay chỉ để chạy được lượt truyền xuôi:

<!--en:472bc7a3-->
Trong Keras, danh sách thuần lại là cách thông thường để giữ một chồng tầng, vì cơ chế quét thuộc tính nhìn vào bên trong danh sách:

<!--en:6b853614-->
Lượt truyền xuôi chạy thành công, nhưng `collect_params()` lại rỗng. Trong khi một từ điển tham số hoàn toàn rỗng khiến `Trainer` báo lỗi ngay lập tức, một mô hình chỉ được đăng ký *một phần* (các tầng ngoài gán làm thuộc tính còn các tầng trong nằm trong danh sách thuần) lại thất bại âm thầm suốt quá trình huấn luyện. Ta thử chạy một bước SGD trên mô hình như vậy và kiểm tra xem những trọng số nào thay đổi:

<!--en:07dcffb0-->
Lượt truyền xuôi chạy thành công, nhưng `net.parameters()` lại rỗng vì `__setattr__` xem một `list` Python thuần như thuộc tính thông thường chứ không phải bộ chứa mô-đun. Nguy hiểm hơn cả một mô hình hoàn toàn rỗng (vốn bị `torch.optim.SGD` từ chối ngay) là một mô hình đăng ký *một phần*, trong đó các tầng ngoài là thuộc tính còn các tầng trong nằm trong danh sách thuần. Ta thử thực hiện một bước SGD và kiểm tra xem những trọng số nào dịch chuyển:

<!--en:67d15464-->
Vì Keras quét vào bên trong các danh sách Python được gán cho thuộc tính, toàn bộ 7946 tham số ($20 \cdot 256 + 256 + 256 \cdot 10 + 10$) đều được theo dõi tự động. Thay vào đó, lỗi cấu trúc mà Keras nghiêm cấm là gắn thêm một tầng mới *sau khi* mô hình đã được dựng xong:

<!--en:f5bd1f24-->
NNX lập tức ném lỗi `ValueError` ngay lúc khởi tạo khi một danh sách Python thuần chứa mô-đun, đồng thời chỉ rõ cách sửa bằng `nnx.List` để không bao giờ tạo ra mô hình đăng ký một phần một cách âm thầm:

<!--en:1e4fd6f0-->
Để xem tầng nào thực sự thay đổi khi huấn luyện, ta chụp lại cả bốn ma trận trọng số của `PartlyRegisteredMLP` vào biến `before`, chạy một lượt truyền ngược trên `net(X).sum()` kèm một bước SGD, rồi so sánh trọng số của từng tầng với `before`:

<!--en:73876837-->
Chỉ các trọng số tầng ngoài được cập nhật. Lan truyền ngược vẫn đi qua `self.blocks` để tới `self.first`, nhưng `Trainer` chưa bao giờ nhận được tham số trong danh sách (dù `collect_params()` có in một cảnh báo). Đăng ký từng mô-đun con qua `register_child` sẽ khắc phục lỗi này:

<!--en:eda9f2e5-->
Chỉ các trọng số tầng ngoài được cập nhật mà không hề có lấy một cảnh báo hay thông báo lỗi nào. Lan truyền ngược vẫn đi xuyên qua `self.blocks` để tới `self.first`, nhưng bộ tối ưu không bao giờ nhìn thấy các tầng ở giữa. Bọc danh sách đó trong `nn.ModuleList` (hoặc `nn.ModuleDict` cho từ điển) sẽ đăng ký đầy đủ mọi mô-đun con:

<!--en:548bb7e4-->
Toàn bộ 7946 tham số nay đã được đăng ký. Trong Gluon, hãy đăng ký mô-đun con thông qua phép gán thuộc tính, `nn.Sequential` hoặc `register_child`.

<!--en:75ce9400-->
Toàn bộ 7946 tham số nay đã được đăng ký. Hãy dùng `nn.Sequential` cho các chuỗi nối tiếp thẳng, và dùng `nn.ModuleList` hoặc `nn.ModuleDict` bất cứ khi nào phương thức `forward` của bạn tự lặp hoặc truy cập chỉ số qua các mô-đun con.

<!--en:39321cce-->
Keras yêu cầu mọi tầng phải được gắn trong `__init__` hoặc `build`; bất kỳ tầng nào truy cập được từ một thuộc tính (kể cả nằm trong danh sách hay từ điển) đều được theo dõi tự động.

<!--en:864a3f69-->
Với `nnx.List` (hoặc `nnx.Dict` cho ánh xạ khóa–giá trị), toàn bộ 7946 tham số đều được đăng ký gọn gàng.

<!--en:d9a91000-->
## Tính toán truyền xuôi

<!--en:5922c9a1-->
Vì phương thức truyền xuôi của một mô-đun chỉ là mã Python thông thường, nó có thể gọi tùy ý các phép toán tensor, vòng lặp, câu lệnh điều kiện và đường tắt. Chúng ta tận dụng sự linh hoạt này để lập trình kết nối phần dư, rồi xem những ràng buộc nào phát sinh khi framework biên dịch bước huấn luyện.

<!--en:eac9140e-->
### Kết nối phần dư

<!--en:2a0a81d5-->
Kiến trúc phổ biến đơn giản nhất không đi theo chuỗi thẳng là *kết nối phần dư* (residual connection), cộng trực tiếp đầu vào của một khối vào đầu ra của nó :cite:`He.Zhang.Ren.ea.2016*1`. Ký hiệu $f$ cho *phần thân* của khối (ở đây gồm hai tầng kết nối đầy đủ kẹp một hàm ReLU ở giữa), khối này tính

<!--en:6e87a024-->
Bất cứ khi nào $f(\mathbf{x}) = \mathbf{0}$, khối rút gọn về ánh xạ đồng nhất, cho phép tín hiệu truyền nguyên vẹn qua các chồng tầng sâu trong khi mỗi khối chỉ cần học phần tinh chỉnh $f(\mathbf{x})$ thay vì xây dựng lại biểu diễn từ đầu. Các kiến trúc ResNet trong :numref:`sec_resnet` dựa trên khuôn mẫu này. Không framework nào cần một tầng tích hợp sẵn đặc biệt cho kết nối phần dư: trong một mô-đun tùy chỉnh, nó chỉ gói gọn trong một dòng `X + self.body(X)`:

<!--en:60de603c-->
![Một khối phần dư. Đầu vào tách thành hai đường: phần thân gồm Linear, ReLU, Linear và nhánh đồng nhất, rồi hai nhánh nhập lại bằng phép cộng.](../img/bg-residual-block.svg)

<!--en:3c8ec42d-->
:numref:`fig_bg_residual-block` minh họa sơ đồ đấu nối này. Phép cộng $\mathbf{x}$ và $f(\mathbf{x})$ đòi hỏi kích thước của chúng phải khớp nhau, nên khối phần dư chỉ nhận một độ rộng ẩn duy nhất `num_hiddens`.

<!--en:5a3453b6-->
Keras suy luận độ rộng đầu vào khi tầng được dựng, nên ràng buộc này đặt lên phía lời gọi: truyền vào đầu vào có số cột khác `num_hiddens` sẽ làm phép cộng báo lỗi.

<!--en:b3997517-->
Phương thức truyền xuôi cũng có thể phụ thuộc vào những giá trị vừa không phải đầu vào vừa không phải tham số huấn luyện được. Một hằng số vô hướng có thể lưu như thuộc tính Python thông thường, trong khi một tensor được theo dõi từ dữ liệu (chẳng hạn thống kê đầu vào trượt) phải được lưu vào checkpoint và chuyển qua lại giữa các thiết bị cùng mô hình mà không bị bộ tối ưu cập nhật. Chúng ta sẽ trình bày cách đăng ký các *bộ đệm* (buffer) không huấn luyện như vậy trong :numref:`subsec_params_buffers`.

<!--en:df0d8080-->
### Thực thi tức thời và thực thi biên dịch

<!--en:f4971e04-->
Từ đầu đến giờ các lượt truyền xuôi của ta đều chạy giống mã Python thông thường, thực hiện từng phép toán một. Tuy nhiên, để loại bỏ chi phí điều phối của Python và gộp các phép toán, các framework có thể truy vết phép tính một lần rồi phát lại đồ thị đã biên dịch trong những lần gọi sau. Mức tăng tốc đó đi kèm một sự đánh đổi: chế độ thực thi biên dịch hạn chế các luồng điều khiển Python phụ thuộc dữ liệu bên trong lượt truyền xuôi.

<!--en:0f653f04-->
Cả `Block` của Gluon lẫn `nn.Module` của PyTorch mặc định đều chạy *tức thời* (eager), thực thi từng câu lệnh Python theo thứ tự, nên luồng điều khiển phụ thuộc dữ liệu hoạt động giống hệt NumPy (chúng ta sẽ bàn về biên dịch đồ thị trong :numref:`chap_performance`).

<!--en:fecd9d53-->
Các lời gọi trực tiếp chạy tức thời, nhưng `d2l.Trainer` biên dịch bước huấn luyện bằng `tf.function` thông qua việc truy vết `call` một lần trên các tensor ký hiệu chưa mang giá trị cụ thể. Vì Keras không áp dụng AutoGraph bên trong `Layer.call`, vòng lặp `while` của Python có điều kiện phụ thuộc giá trị tensor sẽ báo lỗi trong lúc truy vết:

<!--en:dd8fde7b-->
Các lời gọi trực tiếp chạy tức thời, nhưng `d2l.Trainer` biên dịch bước huấn luyện bằng `nnx.jit` thông qua việc truy vết `__call__` một lần trên các đối tượng *tracer* trừu tượng chỉ mang kích thước và kiểu dữ liệu (dtype) chứ không mang giá trị cụ thể. Rẽ nhánh theo một tracer trong vòng lặp `while` của Python sẽ gây ra lỗi:

<!--en:0c994920-->
Thực thi tức thời chạy được vòng lặp phụ thuộc dữ liệu, trong khi quá trình truy vết từ chối ép kiểu một tensor ký hiệu hay tracer sang `bool` của Python (đòi hỏi phải dùng `tf.while_loop` hoặc `jax.lax.while_loop`). Ngược lại, các vòng lặp duyệt qua cấu trúc mô hình tĩnh, chẳng hạn lặp qua `self.modules`, vẫn được trải phẳng trơn tru ngay tại thời điểm truy vết.

<!--en:83ca1c82-->
## Khởi tạo trễ

<!--en:e4682de1-->
### Suy luận kích thước từ dữ liệu

<!--en:042109af-->
Nhiều thư viện tầng cho phép một tầng chỉ cần khai báo chiều đầu ra lúc khởi tạo đối tượng và tự suy luận độ rộng đầu vào từ minibatch đầu tiên.

<!--en:67665810-->
Trước lượt truyền xuôi đầu tiên, `nn.Dense(256)` tạo các chỗ giữ tham số với chiều đầu vào chưa biết `-1`:

<!--en:17f1dee5-->
Trước lượt truyền xuôi đầu tiên, `nn.LazyLinear(256)` giữ một `UninitializedParameter` chưa có kích thước:

<!--en:d7e74594-->
Trước lần gọi đầu tiên, `Dense(256)` thậm chí chưa cấp phát bất kỳ biến nào:

<!--en:0463f247-->
Các tầng NNX yêu cầu khai báo tường minh cả độ rộng đầu vào lẫn đầu ra và cấp phát tham số ngay lập tức trong `__init__`.

<!--en:58162174-->
Truyền minibatch đầu tiên `X` qua mạng sẽ lan truyền kích thước từ tầng này sang tầng kế tiếp và hiện thực hóa mọi tensor trọng số:

<!--en:ca5ee176-->
### Khởi tạo sau một lượt chạy thử

<!--en:c9e15c74-->
Các tầng khởi tạo trễ giải phóng ta khỏi việc phải tự tính và truyền chiều đầu vào từ tầng này sang tầng khác, một công việc rất dễ nhầm lẫn trong các mô hình sâu. Sự đánh đổi nằm ở chỗ các tham số chưa tồn tại cho tới khi dữ liệu thực sự chảy qua mạng: trước lượt truyền đầu tiên đó, ta chưa thể kiểm tra số lượng tham số hay chạy các bộ khởi tạo phụ thuộc kích thước như khởi tạo Xavier (:numref:`subsec_xavier`). Vì vậy, một mô hình khởi tạo trễ cần được ghi nhận bộ khởi tạo ngay từ đầu hoặc được áp dụng bộ khởi tạo sau một *lượt chạy thử* (dry run, tức một lượt truyền xuôi duy nhất trên minibatch giả có đầu ra bị bỏ đi) nhằm hiện thực hóa mọi kích thước.

<!--en:c69436d6-->
`net.initialize(init.Xavier())` ghi nhận sẵn bộ khởi tạo từ trước và tự động áp dụng nó ngay ở lượt truyền xuôi đầu tiên.

<!--en:9ed31f31-->
`d2l.Module.apply_init` chạy một lượt truyền xuôi không theo dõi gradient để hiện thực hóa các kích thước trễ, rồi áp dụng hàm gọi lại khởi tạo trên toàn cây mô-đun qua `self.apply`:

<!--en:bffe870b-->
Các tầng Keras nhận `kernel_initializer` ngay lúc tạo đối tượng và áp dụng nó khi `build` chạy (ở lần gọi dữ liệu đầu tiên hoặc qua `net.build((None, 20))`).

<!--en:76883333-->
`nnx.Linear` nhận `kernel_init` và lấy mẫu trọng số ngay lập tức trong hàm tạo.

<!--en:6df1d75e-->
`nn.Module.apply(fn)` gọi `fn` trên mọi mô-đun thuộc cây, đi từ mô-đun con trước rồi mới tới mô-đun cha: thêm một tác vụ nữa thực chất là phép duyệt cây. Dưới đây là `apply_init` đi kèm bộ khởi tạo đều Xavier:

<!--en:bb4f3193-->
Khi nào ta nên dùng tầng khởi tạo trễ và khi nào nên khai báo kích thước tường minh? Khi thử nghiệm nguyên mẫu nhanh trên các tập dữ liệu mới lạ, tầng khởi tạo trễ rất tiện lợi. Còn với các mô hình triển khai thực tế mà ta muốn đếm tham số, khởi tạo bằng mã lệnh hoặc dựng trực tiếp từ tệp cấu hình mà không cần dữ liệu giả, việc khai báo tường minh độ rộng đầu vào và đầu ra rõ ràng hơn hẳn, và đó cũng là quy ước ta áp dụng cho phần còn lại của chương này.

<!--en:7c2e446f-->
## Dựng mô hình từ cấu hình

<!--en:0109468f-->
### Cấu hình và hàm dựng

<!--en:8d31b8df-->
Liệu ta có thể khôi phục hoàn toàn một mô hình đã huấn luyện chỉ từ các tensor trọng số đã lưu không? Không hẳn. Một mô hình đã huấn luyện gồm cả các mảng số lẫn đoạn mã diễn giải chúng. Mọi độ rộng và độ sâu ta viết trước đó đều được gán cứng trực tiếp trong lời gọi hàm tạo; tệp trọng số chỉ phản ánh gián tiếp những lựa chọn ấy (kích thước tensor cho biết độ rộng từng tầng, nhưng không có gì trong các mảng số cho biết một lựa chọn không tham số như dùng ReLU hay tanh).

<!--en:7b055e8e-->
Do đó, các siêu tham số kiến trúc thay đổi qua từng thí nghiệm nên được đặt vào một đối tượng *cấu hình* (config) chuyên biệt để có thể ghi nhật ký kèm các chỉ số đánh giá và lưu cạnh bản checkpoint, trong khi bản thân cấu trúc liên kết (mỗi khối tính gì và các khối nối với nhau ra sao) nằm trong mã nguồn. Dưới đây, một `dataclass` của Python gom bốn trường kiến trúc, và hàm nhà máy `build` biến bất kỳ cấu hình nào thành một cây mô-đun hoàn chỉnh:

<!--en:e0efcad6-->
Một đối tượng cấu hình duy nhất đặc tả trọn vẹn một thể hiện của kiến trúc: phép chiếu đầu vào từ `num_inputs` sang `num_hiddens`, `num_blocks` khối phần dư và đầu ra dự đoán. Lưu ý rằng `blocks` ban đầu là một danh sách Python tạm thời, nhưng ở đây hoàn toàn an toàn vì thao tác giải nén nó vào bộ chứa tuần tự sẽ đăng ký ngay lập tức từng khối một. Nhờ mọi tầng đều khai báo rõ độ rộng đầu vào và đầu ra, ta có thể kiểm tra và đếm tham số ngay lập tức mà không cần chạy thử.

<!--en:53d792fa-->
Mô hình thu được ánh xạ một minibatch gồm các vector 784 chiều (chẳng hạn ảnh Fashion-MNIST đã trải phẳng) thành 10 logit đầu ra:

<!--en:5efeea02-->
### Đếm tham số

<!--en:ed901dd6-->
Đối tượng cấu hình cũng cho phép ta tính chính xác số lượng tham số của mô hình ngay trên giấy trước khi cấp phát bất kỳ vùng nhớ nào. Phép chiếu đầu vào có $784 \cdot 256 + 256 = 200{,}960$ tham số, mỗi khối phần dư chứa hai tầng kết nối đầy đủ với tổng cộng $2 \cdot (256 \cdot 256 + 256) = 131{,}584$ tham số, và tầng đầu ra cộng thêm $256 \cdot 10 + 10 = 2{,}570$, cho tổng số

<!--en:d6c17477-->
tham số cả thảy – phần lớn nằm ở các khối phần dư. Giờ đây, việc mở rộng quy mô của mô hình chỉ cần đổi hai trường cấu hình thay vì sửa mã nguồn mô hình, và phép duyệt cây tham số xác nhận phép tính tay của ta:

<!--en:00a3ae7f-->
Nhân đôi độ rộng ẩn làm tăng gấp bốn số tham số bên trong mỗi khối, và nhân đôi số khối lại nhân đôi tổng đó, khiến cấu hình lớn hơn chứa nhiều hơn gấp sáu lần số tham số. Các mô hình nền tảng ngoài thực tế cũng tuân theo đúng khuôn mẫu này: mô hình ngôn ngữ 8B của ta được đặc tả bởi một cấu hình gọn nhẹ (ví dụ: 32 khối, độ rộng ẩn 4096) đi cặp với mã dựng chịu trách nhiệm hiện thực hóa cây mô-đun.

<!--en:f818133d-->
Hãy nhớ rằng cấu hình chỉ lưu các siêu tham số chứ không lưu mã lập trình. Để khôi phục mô hình từ một bản checkpoint, ta cần đủ cả ba mảnh ghép: trọng số, cấu hình, cùng hàm `build` và định nghĩa các khối tương ứng. Trong :numref:`sec_read_write`, chúng ta sẽ lưu trọng số và cấu hình đi kèm nhau, còn hệ thống quản lý phiên bản sẽ đảm nhiệm phần mã nguồn.

<!--en:7bc672a3-->
Tới đây ta mới chỉ định vị và đếm các tham số chứ chưa mở ra xem bên trong chúng chứa gì. Trong :numref:`sec_parameters`, chúng ta sẽ mổ xẻ các tensor mà mô hình sở hữu, tính toán lượng bộ nhớ tiêu thụ khi huấn luyện và tìm hiểu cách chia sẻ hoặc đóng băng trọng số.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:132156e8-->
Ba ý tưởng cốt lõi làm nền tảng cho việc xây dựng mô hình. Thứ nhất, mọi mạng nơ-ron đều là một cây mô-đun, trong đó từng tham số được định danh duy nhất bằng đường dẫn từ gốc. Thứ hai, bộ tối ưu, cơ chế lưu checkpoint và thao tác chuyển thiết bị đều hoạt động bằng cách duyệt các mô-đun con đã đăng ký, nên việc giấu các tầng bên trong bộ chứa chưa đăng ký sẽ âm thầm loại chúng khỏi quá trình huấn luyện và lưu trữ. Thứ ba, tách các kích thước thay đổi được ra một đối tượng cấu hình gọn nhẹ đi cặp với hàm `build` giúp kiến trúc dễ ghi nhật ký, mở rộng quy mô và tái lập. Trên nền tảng đó, các phương thức truyền xuôi tùy chỉnh mang lại trọn vẹn sự linh hoạt của Python (kèm các ràng buộc truy vết khi thực thi biên dịch), còn các tầng khởi tạo trễ đem đến sự tiện lợi khi thử nghiệm nhanh với cái giá là trì hoãn việc tạo kích thước cho tới sau một lượt chạy thử.

<!--en:2294243a-->
## Bài tập

<!--en:41107b3c-->
1. [code] **Mô-đun chưa đăng ký.** Danh sách thuần trong `PlainListMLP` khiến các tầng của nó nằm ngoài `collect_params()`, `initialize()` và `save_parameters`, đồng thời `collect_params()` có in cảnh báo về điều đó. Hãy dự đoán rồi kiểm chứng xem hai thao tác tiếp theo dưới đây tác động thế nào lên mô hình.
    1. Truyền một batch qua `PlainListMLP` mới tạo, gọi `net.cast('float64')`, kiểm tra kiểu dữ liệu của `net.layers[0].weight.data()`, rồi truyền một batch `float64` qua mô hình.
    1. Phương thức `load_parameters` là phép nghịch đảo của `save_parameters`: nó đọc tệp tham số đã lưu nạp vào mô hình. Hãy chạy một lượt truyền xuôi qua `RegisteredListMLP`, lưu bằng `save_parameters`, rồi nạp tệp đó vào một `PlainListMLP` mới tạo bằng `load_parameters`.
    1. Lỗi nào trong số này xảy ra âm thầm và lỗi nào ném ngoại lệ? Hãy giải thích cả hai từ cùng nguyên nhân thiếu đăng ký.

<!--en:fc6800b8-->
1. [code] **Mô-đun chưa đăng ký.** Danh sách thuần trong `PlainListMLP` giữ các tầng của nó nằm ngoài `net.parameters()`, `net.to(device)` và `net.state_dict()`. Hãy dự đoán rồi kiểm chứng xem ba thao tác tiếp theo dưới đây tác động thế nào lên mô hình.
    1. Gọi `net.apply(init_xavier)` và kiểm tra xem trọng số của `net.layers[0]` có thay đổi không.
    1. Thêm `nn.Dropout(0.5)` vào ngay sau `nn.ReLU()` trong danh sách, gọi `net.eval()`, rồi truyền cùng một đầu vào qua mô hình hai lần.
    1. Phương thức `load_state_dict` là phép nghịch đảo của `state_dict`: nó sao chép từ điển các tensor đã lưu vào mô hình. Hãy gọi `net.load_state_dict(ModuleListMLP().state_dict())`.
    1. Lỗi nào trong số này xảy ra âm thầm và lỗi nào ném ngoại lệ? Hãy giải thích cả ba từ cùng nguyên nhân thiếu đăng ký.

<!--en:895beafc-->
1. [code] **Mô-đun chưa đăng ký.** Keras theo dõi một tầng được hàm tạo gán cho thuộc tính, nhưng không theo dõi tầng `Dense` được tạo *bên trong* `call`. Một mô hình như thế vẫn chạy mà không hề phàn nàn. Hãy viết mô hình đó, kiểm tra `len(net.trainable_variables)` sau khi gọi nó, giải thích xem bộ tối ưu sẽ huấn luyện những gì, và giải thích điều gì xảy ra với trọng số của tầng đó giữa hai lần gọi.

<!--en:8d744c06-->
1. [code] **Bộ chứa chưa đăng ký.** NNX từ chối danh sách Python thuần chứa mô-đun và gợi ý `nnx.List` cùng `nnx.data` làm cách sửa.
    1. Hãy viết lại `ListMLP` theo hai cách: một lần đặt hai tầng trong `nnx.Dict` với khóa `'hidden'` và `'out'`, và một lần bọc danh sách thuần trong `nnx.data`. Hãy kiểm chứng rằng toàn bộ 7946 tham số đều xuất hiện trong `nnx.state(net, nnx.Param)` ở cả hai phiên bản.
    1. Hãy so sánh đường dẫn tham số của hai phiên bản này với đường dẫn của `ListMLP`. Một bản checkpoint lưu trạng thái dưới dạng ánh xạ từ đường dẫn sang mảng. Cách viết lại nào trong hai cách trên có thể khôi phục bản checkpoint đã lưu từ `ListMLP`? Vì sao?

<!--en:04a352de-->
2. **Mở rộng độ rộng khối phần dư.** `ResidualBlock` yêu cầu độ rộng đầu vào và đầu ra phải bằng nhau. Giả sử một khối ánh xạ độ rộng $d$ sang độ rộng lớn hơn $d'$, nên phần thân của nó kết thúc bằng một tầng rộng $d'$ và nhánh tắt cũng phải tạo ra độ rộng $d'$. Hãy nêu một cách xây dựng nhánh tắt đó có dùng tham số và một cách không dùng tham số. Với mỗi cách, hãy đếm số tham số tăng thêm và cho biết những tọa độ đầu ra nào vẫn nhận đường đồng nhất.

<!--en:e4d31e2a-->
3. [code] **Tự viết mô-đun từ đầu.** ● Chỉ dùng Python thuần và NumPy mà không dựa vào lớp cơ sở của bất kỳ framework nào, hãy viết lớp `Parameter` bọc quanh một mảng và lớp `Module` tối giản có `__setattr__` đăng ký mọi `Parameter` hoặc `Module` được gán vào. Trang bị cho `Module` phương thức `parameters()` duyệt đệ quy qua các mô-đun con đã đăng ký. Hãy viết lớp con `Linear` kế thừa `Module` chứa một trọng số và một hệ số điều chỉnh, dựng một MLP hai tầng từ hai thể hiện của nó, và kiểm chứng rằng `parameters()` trả về đủ cả bốn mảng. Sau đó, hãy lưu hai tầng vào một danh sách thuần, kiểm tra kết quả của `parameters()`, rồi mở rộng `Module` sao cho phiên bản dùng danh sách cũng tìm thấy đủ cả bốn mảng.

    *Phỏng theo CMU 10-714, [Homework 2](https://github.com/dlsyscourse/hw2), Câu hỏi 2.*

<!--en:e7aab761-->
4. [code] **Độ rộng đầu vào trễ.** Hãy dựng một `nn.Sequential` chứa `nn.Dense(256, activation='relu')` và `nn.Dense(10)`, gọi `initialize()`, rồi truyền qua nó một batch có 20 đặc trưng, tiếp theo là một batch có 30 đặc trưng. Hãy giải thích kết quả dựa trên những gì lượt truyền xuôi đầu tiên đã làm với từng tầng. Sau đó, hãy mô tả một mô hình chấp nhận đầu vào ở cả hai độ rộng mà vẫn dùng chung mọi tầng sau tầng đầu tiên.

<!--en:f6963bdc-->
4. [code] **Độ rộng đầu vào trễ.** Hãy dựng `net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))` rồi truyền qua nó một batch có 20 đặc trưng, tiếp theo là một batch có 30 đặc trưng. Hãy giải thích kết quả dựa trên những gì lượt truyền xuôi đầu tiên đã làm với từng tầng. Sau đó, hãy mô tả một mô hình chấp nhận đầu vào ở cả hai độ rộng mà vẫn dùng chung mọi tầng sau tầng đầu tiên.

<!--en:e598fbeb-->
4. [code] **Độ rộng đầu vào trễ.** Hãy dựng một `tf.keras.Sequential` chứa `tf.keras.layers.Dense(256, activation='relu')` và `tf.keras.layers.Dense(10)`, rồi truyền qua nó một batch có 20 đặc trưng, tiếp theo là một batch có 30 đặc trưng. Hãy giải thích kết quả dựa trên những gì lượt truyền xuôi đầu tiên đã làm với từng tầng. Sau đó, hãy mô tả một mô hình chấp nhận đầu vào ở cả hai độ rộng mà vẫn dùng chung mọi tầng sau tầng đầu tiên.

<!--en:550b8fd7-->
4. [code] **Mô-đun con dùng chung.** Việc tái sử dụng cùng một mô-đun con tại nhiều vị trí biến cây mô-đun trong :numref:`fig_blocks` thành một đồ thị. Hãy dựng một mạng nhỏ sử dụng cùng một mô-đun con ở hai vị trí. Hãy dự đoán rồi kiểm chứng: tập tham số của mô-đun con dùng chung xuất hiện một lần hay hai lần trong `nnx.state(net, nnx.Param)`? Hàm `nnx.split(net)` tách một mô-đun thành định nghĩa đồ thị tĩnh và trạng thái của nó, còn `nnx.merge` dựng lại mô-đun từ hai phần đó. Sau một vòng tách rồi gộp lại như vậy, hai vị trí kia có còn trỏ tới cùng một đối tượng khi kiểm tra bằng `is` hay không?

<!--en:aa93c36f-->
[Thảo luận](https://d2l.discourse.group/t/36752)

<!--en:2f7264e4-->
Mô-đun và xây dựng mô hình<br>**cây mô-đun · đăng ký mô-đun con · bộ chứa · khối phần dư · suy luận kích thước trễ · cấu hình**

<!--en:b7c373ba-->
::: {.slide title="Vì sao mô hình cần một khái niệm quản lý đệ quy"}

<!--en:cd4a7eba-->
[Động lực và quy mô]{.kicker}

<!--en:e7fff520-->
- **Hàng trăm tensor trọng số phân tán:** Llama 3 8B xếp chồng 32 khối Transformer, mỗi khối 9 mảng tham số cùng 3 mảng bên ngoài, tổng cộng $32 \times 9 + 3 = 291$ tensor riêng biệt.

<!--en:71cac550-->
- **Vòng đời được ăn cả, ngã về không:** Mọi tensor đều phải được bộ tối ưu tìm thấy, tuần tự hóa vào checkpoint, khởi tạo và chuyển sang bộ nhớ GPU.

<!--en:62645375-->
- **Hiểm họa lỗi âm thầm:** Bỏ sót một mảng trọng số khỏi bảng đăng ký mô-đun không gây lỗi nào khi chạy truyền xuôi trên CPU – các trọng số đó chỉ đứng yên tại giá trị khởi tạo.

<!--en:4a2b54c0-->
::: {.slide title="Mô hình là một cây mô-đun được định danh theo đường dẫn"}

<!--en:5cb42080-->
[Cây mô-đun]{.kicker}

<!--en:0471553d-->
- **Mô-đun ở mọi cấp:** Mỗi tầng, khối hợp thành và toàn bộ mạng đều là một **mô-đun** sở hữu tham số, đăng ký mô-đun con và định nghĩa lượt truyền xuôi.

<!--en:d311ca34-->
- **Đường dẫn phân cấp:** Mỗi cạnh mang tên thuộc tính hoặc chỉ số mà mô-đun cha dùng để đăng ký mô-đun con, nên mọi tham số nút lá đều có tên duy nhất theo đường dẫn từ gốc (ví dụ: khối 1, tầng 0, trọng số).

<!--en:cf1e22e5-->
::: {.slide title="Bộ chứa tuần tự nối chuỗi các mô-đun con đã đăng ký"}

<!--en:4e6489ec-->
[Khái niệm trừu tượng mô-đun]{.kicker}

<!--en:1ea22477-->
Khi các tầng tạo thành một đường ống thẳng, bộ chứa tuần tự đăng ký từng mô-đun con theo chỉ số nguyên và truyền kích hoạt qua chúng đúng theo thứ tự chèn vào:

<!--en:0778c93d-->
::: {.slide title="Lớp con mô-đun tùy chỉnh tự đăng ký thuộc tính"}

<!--en:20141fff-->
[Kế thừa mô-đun cơ sở]{.kicker}

<!--en:0a1bc61c-->
- **Đăng ký tự động qua `__setattr__`:** Gán `self.hidden = ...` sẽ chèn mô-đun con vào bảng đăng ký của mô-đun cha; hãy luôn gọi `net(X)` để thực thi đầy đủ các hook và bước dựng.

<!--en:b4337564-->
::: {.slide title="Mọi thao tác toàn mô hình đều duyệt bảng đăng ký mô-đun"}

<!--en:3ce9c1fb-->
[Vì sao đăng ký lại quan trọng]{.kicker}

<!--en:885a4b19-->
- **Năm phép duyệt cây đệ quy:** Thiết lập bộ tối ưu, lưu checkpoint, chuyển thiết bị, khởi tạo và chuyển đổi chế độ/hook đều duyệt qua các mô-đun con đã đăng ký.

<!--en:58cac2e5-->
- **Hệ quả của một tầng chưa đăng ký:** Trọng số của nó không bao giờ cập nhật, bị bỏ sót khỏi checkpoint, bị bỏ lại khi mô hình chuyển sang GPU và giữ nguyên Dropout/BatchNorm ở chế độ huấn luyện ngay cả khi đánh giá.

<!--en:7523c68d-->
::: {.slide title="Bên trong bộ chứa tuần tự: đăng ký + vòng lặp" except="mxnet"}

<!--en:30c46ea7-->
[Xây dựng bộ chứa]{.kicker}

<!--en:01861dea-->
- Một bộ chứa tuần tự chỉ cần đăng ký các mô-đun con trong `__init__` rồi lặp qua chúng trong `forward`:

<!--en:d7538afc-->
::: {.slide title="Bên trong bộ chứa tuần tự: đăng ký + vòng lặp" only="mxnet"}

<!--en:30c46ea7-2-->
[Xây dựng bộ chứa]{.kicker}

<!--en:e0090283-->
- Một bộ chứa tuần tự chỉ cần đăng ký các mô-đun con trong `add` rồi lặp qua chúng trong `forward`.

<!--en:4ad2f89a-->
::: {.slide title="Mã nguồn bộ chứa tuần tự" only="mxnet"}

<!--en:30c46ea7-3-->
[Xây dựng bộ chứa]{.kicker}

<!--en:5c9d74f5-->
::: {.slide title="Cạm bẫy: danh sách Python thuần che khuất các tầng khỏi PyTorch" only="pytorch"}

<!--en:2676f33c-->
[Bẫy danh sách thuần]{.kicker}

<!--en:737ab418-->
- Lưu các tầng trong một `list` Python thông thường (`self.layers = [...]`) vẫn cho phép `forward` chạy, nhưng `net.parameters()` lại rỗng (`0` tham số thay vì `7,946`):

<!--en:b4dc338f-->
::: {.slide title="Cạm bẫy: danh sách Python thuần che khuất các tầng khỏi Gluon" only="mxnet"}

<!--en:2676f33c-2-->
[Bẫy danh sách thuần]{.kicker}

<!--en:2cc63625-->
- Các tầng nằm trong `list` Python thuần bị che khuất khỏi `net.initialize()` và `net.collect_params()` (`0` tham số chứ không phải `7,946`):

<!--en:5f768681-->
::: {.slide title="Mô hình đăng ký một phần âm thầm đóng băng các tầng bên trong" only="pytorch,mxnet"}

<!--en:a403ba1f-->
[Lỗi huấn luyện âm thầm]{.kicker}

<!--en:85d9f12b-->
Các tầng ngoài gán làm thuộc tính, các tầng giữa đặt trong danh sách thuần: bộ tối ưu chấp nhận mô hình mà không báo lỗi.

<!--en:587095de-->
- **Gradient vẫn truyền, trọng số vẫn đóng băng:** `self.first` được cập nhật (`True`), nhưng bộ tối ưu chưa từng nhận `self.blocks` nên trọng số của chúng không bao giờ đổi (`False, False`).

<!--en:60277e89-->
::: {.slide title="Keras quét các danh sách Python được gán cho thuộc tính" only="tensorflow"}

<!--en:b6fc425e-->
[Đăng ký bộ chứa trong Keras]{.kicker}

<!--en:b38d91c8-->
- `__setattr__` của Keras tự động kiểm tra các danh sách, bộ và từ điển Python được gán cho thuộc tính mô hình, theo dõi đủ cả $7{,}946$ tham số:

<!--en:4a6a0e66-->
::: {.slide title="Flax NNX từ chối danh sách thuần chứa mô-đun ngay lúc khởi tạo" only="jax"}

<!--en:a68cc404-->
[Đăng ký bộ chứa trong NNX]{.kicker}

<!--en:c5a46a49-->
- Flax NNX quét các thuộc tính trong `__init__` và lập tức ném `ValueError` nếu một danh sách Python thuần chứa `nnx.Module`:

<!--en:7de00c86-->
::: {.slide title="Khắc phục đăng ký danh sách bằng bộ chứa mô-đun" only="pytorch"}

<!--en:a299d511-->
[Bộ chứa tập hợp có đăng ký]{.kicker}

<!--en:f4064094-->
- Hãy bọc các tập hợp tầng động trong `nn.ModuleList` (hoặc `nn.ModuleDict`) để toàn bộ $7{,}946$ tham số được đăng ký vào cây mô-đun:

<!--en:5c23b3b7-->
::: {.slide title="Khắc phục đăng ký danh sách bằng register_child" only="mxnet"}

<!--en:a299d511-2-->
[Bộ chứa tập hợp có đăng ký]{.kicker}

<!--en:93884adb-->
- Hãy đăng ký từng khối trong danh sách Python qua `self.register_child(layer)` để toàn bộ $7{,}946$ tham số xuất hiện trong `net.collect_params()`:

<!--en:8a043e9c-->
::: {.slide title="Keras cấm gắn thêm tầng sau khi đã dựng mô hình" only="tensorflow"}

<!--en:daeb14b0-->
[Tính toàn vẹn cấu trúc trong Keras]{.kicker}

<!--en:7d1f0e4e-->
- Keras khóa cây mô-đun ngay khi các biến đã được dựng – gắn thêm tầng mới về sau sẽ lập tức ném lỗi `ValueError`:

<!--en:13947ed0-->
::: {.slide title="Khắc phục đăng ký danh sách bằng nnx.List" only="jax"}

<!--en:a299d511-3-->
[Bộ chứa tập hợp có đăng ký]{.kicker}

<!--en:7b7d3c1c-->
- Bọc dãy tầng trong `nnx.List` (hoặc `nnx.Dict`) sẽ đăng ký đầy đủ mọi mô-đun con vào `nnx.state(net, nnx.Param)`:

<!--en:248c6e17-->
::: {.slide title="Lượt truyền xuôi tùy chỉnh: kết nối phần dư"}

<!--en:cebd09f3-->
[Đấu nối phi tuần tự]{.kicker}

<!--en:3b4028d2-->
Phương thức truyền xuôi của mô-đun có thể biểu diễn tùy ý các nhánh rẽ và đường tắt, chẳng hạn một **khối phần dư** cộng trực tiếp đầu vào của nó vào phép biến đổi hai tầng $f(\mathbf{x})$:

<!--en:59ce64d9-->
- **Điểm tựa đồng nhất:** Khi $f(\mathbf{x}) = \mathbf{0}$, khối hoạt động như ánh xạ đồng nhất $\mathbf{y} = \mathbf{x}$, giúp các chồng tầng sâu học những bước tinh chỉnh tăng dần.

<!--en:d90e2711-->
- **Bất biến kích thước:** Phép cộng theo từng phần tử đòi hỏi $\mathbf{x}$ và $f(\mathbf{x})$ phải có cùng độ rộng đặc trưng `num_hiddens`.

<!--en:8fe76e64-->
::: {.slide title="Lập trình mô-đun ResidualBlock tái sử dụng được"}

<!--en:a7eba2f1-->
[Hàm truyền xuôi chỉ là Python]{.kicker}

<!--en:bdf52681-->
Không cần bất kỳ nguyên hàm đặc biệt nào của framework cho kết nối tắt – phương thức truyền xuôi chỉ đơn giản trả về `X + self.body(X)`:

<!--en:31234696-->
::: {.slide title="Thực thi tức thời và biên dịch: các ràng buộc khi truy vết" only="tensorflow,jax"}

<!--en:fa83dc38-->
[Giới hạn của biên dịch đồ thị]{.kicker}

<!--en:38f183d1-->
- `d2l.Trainer` biên dịch bước huấn luyện bằng cách truy vết `forward` một lần trên các tensor ký hiệu:

<!--en:ee85e00e-->
::: {.slide title="Thực thi tức thời so với truy vết đồ thị" only="pytorch,mxnet"}

<!--en:2c5d34c6-->
[Các chế độ thực thi truyền xuôi]{.kicker}

<!--en:dbc205ea-->
- **Thực thi tức thời (mặc định):** Chạy từng dòng lệnh trên giá trị cụ thể nên các nhánh `if`/`while` phụ thuộc dữ liệu và gỡ lỗi bằng `print` đều hoạt động trực tiếp.

<!--en:7a92b5da-->
- **Truy vết đồ thị biên dịch:** Vòng lặp tĩnh qua các mô-đun đã đăng ký (`for block in self.blocks:`) được trải phẳng gọn gàng, trong khi rẽ nhánh phụ thuộc dữ liệu đòi hỏi luồng điều khiển ký hiệu.

<!--en:bbf5b9e4-->
::: {.slide title="Tầng khởi tạo trễ suy luận kích thước đầu vào ở batch đầu tiên" except="jax"}

<!--en:b33592e8-->
[Suy luận kích thước trì hoãn]{.kicker}

<!--en:4e787cee-->
- Các tầng trễ chỉ khai báo độ rộng đầu ra lúc tạo đối tượng và hiện thực hóa ma trận trọng số ở lượt truyền xuôi đầu tiên:

<!--en:4ef4c689-->
::: {.slide title="Flax NNX cấp phát kích thước tường minh ngay lúc khởi tạo" only="jax"}

<!--en:a85c5454-->
[Cấp phát tham số tức thời]{.kicker}

<!--en:5e425922-->
- Các tầng Flax NNX yêu cầu cả độ rộng đầu vào lẫn đầu ra (`nnx.Linear(20, 256, rngs=rngs)`) và cấp phát trọng số ngay trong `__init__`:

<!--en:31e29cc0-->
::: {.slide title="Khởi tạo mô hình trễ sau một lượt chạy thử" except="jax"}

<!--en:ea9b63f7-->
[Hiện thực hóa kích thước trước khi huấn luyện]{.kicker}

<!--en:cf6054be-->
- Vì các bộ khởi tạo cân bằng phương sai phụ thuộc vào $n_{\text{in}}$ và $n_{\text{out}}$, các tầng trễ phải chạy một lượt truyền xuôi giả (**chạy thử**) trước khi áp dụng khởi tạo tùy chỉnh:

<!--en:081f8eff-->
::: {.slide title="Tách cấu hình kiến trúc khỏi mã dựng mô hình"}

<!--en:ee5e5887-->
[Cấu hình bằng dataclass]{.kicker}

<!--en:f23684f3-->
- Mã nguồn thực tế tách các siêu tham số vào một `@dataclass` tuần tự hóa được, đi cặp với hàm dựng `build`.

<!--en:fdacb501-->
::: {.slide title="Dựng mô hình từ đối tượng cấu hình"}

<!--en:ee5e5887-2-->
[Cấu hình bằng dataclass]{.kicker}

<!--en:6609d151-->
::: {.slide title="Kiểm toán chính xác số lượng tham số từ cấu hình"}

<!--en:1ae01bc5-->
[Tính giải tích đối chiếu duyệt cây]{.kicker}

<!--en:53383120-->
Với độ rộng tường minh trong `MLPConfig(num_inputs=784, num_hiddens=256, num_blocks=4, num_outputs=10)`, ta có thể tính chính xác số tham số trên giấy và kiểm chứng lại trên toàn cây mô-đun:

<!--en:b34552a3-->
| Thành phần mô-đun | Công thức kích thước ($W + b$) | Số lượng tham số |

<!--en:3bde9471-->
| **Phép chiếu đầu vào (`0`)** | $784 \times 256 + 256$ | $200{,}960$ |

<!--en:cf8e2b33-->
| **4 khối phần dư (`1..4`)** | $4 \times 2 \times (256 \times 256 + 256)$ | $526{,}336$ |

<!--en:b25b68da-->
| **Đầu ra dự đoán (`5`)** | $256 \times 10 + 10$ | $2{,}570$ |

<!--en:4353a49c-->
| **Toàn mạng** | **10 tầng Linear (20 tensor tham số)** | **$729{,}866$** |

<!--en:04f1ab25-->
::: {.slide title="Kiểm tra khái niệm: cây mô-đun và quy mô tham số"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:3fc4d349-->
Hãy giải cả hai câu hỏi dựa trên kiến trúc `MLPConfig` ($d_{\text{in}}=784$, $K$ khối phần dư độ rộng $d$, $d_{\text{out}}=10$):

<!--en:117f79b5-->
1. Giả sử lập trình viên lưu 4 khối phần dư (`d = 256`) trong một `list` Python thuần (trên framework không tự quét danh sách) trong khi gán tầng đầu vào và tầng đầu ra cho `self.first` và `self.last`. Bộ tối ưu nhận được bao nhiêu tham số, và chuyện gì xảy ra khi chạy trên GPU?

<!--en:87edfa2f-->
2. Vì sao nhân đôi đồng thời `num_hiddens` ($256 \to 512$) và `num_blocks` ($4 \to 8$) lại làm tổng số tham số tăng hơn $6\times$ ($729{,}866 \to 4{,}609{,}546$)?

<!--en:557b98b6-->
**Đáp án:**

<!--en:17c6a71a-->
1. **Chỉ $200{,}960 + 2{,}570 = 203{,}530$ tham số** đến được bộ tối ưu; $526{,}336$ tham số trong các khối bị đóng băng. Gọi `.to(gpu)` chỉ chuyển hai tầng ngoài lên GPU, làm lượt truyền xuôi đầu tiên sập ngay do lệch thiết bị CPU/GPU.

<!--en:c4164c9a-->
2. Trọng số trong mỗi khối phần dư tăng **bậc hai** theo độ rộng ($2 d^2$) và tuyến tính theo độ sâu ($K$), làm số tham số phần khối nhân lên $2^2 \times 2 = 8\times$ ($526{,}336 \to 4{,}202{,}496$).

<!--en:dd3ba2d2-->
::: {.slide title="Tóm tắt: mô-đun và xây dựng mô hình"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:d4235c82-->
| Khái niệm | Cơ chế / quy tắc | Ý nghĩa hệ thống thực tế |

<!--en:218dbe90-->
| **Cây mô-đun** | Phân cấp đệ quy các tầng/khối; các nút lá giữ tham số | Mọi tham số được định danh duy nhất bởi đường dẫn dấu chấm từ gốc tới lá |

<!--en:d70f46d6-->
| **Đăng ký** | `__setattr__` và các bộ chứa mô-đun có đăng ký | Danh sách thuần chưa đăng ký che khuất tầng khỏi bộ tối ưu, checkpoint và GPU |

<!--en:d32c19e2-->
| **Hàm `forward` tùy chỉnh** | Mã Python thao tác tensor tùy ý (ví dụ: $\mathbf{x} + f(\mathbf{x})$); gọi qua `net(X)` | Bước biên dịch cấm rẽ nhánh theo giá trị cụ thể của tensor |

<!--en:f3d500f0-->
| **Tầng khởi tạo trễ** | Suy luận $n_{\text{in}}$ ở minibatch đầu tiên; khởi tạo sau lượt chạy thử | Tiện khi dựng nguyên mẫu nhanh; mô hình thực tế ưu tiên khai báo độ rộng tường minh |

<!--en:fa2f20b7-->
| **Cấu hình + hàm dựng** | Siêu tham số trong `@dataclass` tuần tự hóa được + hàm nhà máy `build(cfg)` | Khôi phục mô hình cần đủ trọng số + cấu hình + mã dựng |
