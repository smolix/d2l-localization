<!--en:780fdc3f-->
# Tính tái lập và kiểm tra mô hình

<!--en:8d1c4c05-->
Giả sử bạn chỉnh một dòng duy nhất trong kịch bản huấn luyện và thấy độ chính xác kiểm định trên Fashion-MNIST nhích lên 0.3 điểm phần trăm. Trước khi ăn mừng, bạn cần biết hai lần chạy của chính kịch bản *chưa chỉnh sửa* vốn đã dao động bao nhiêu. Trong :numref:`subsec_seed_spread`, chúng ta chạy hồi quy softmax năm lần chỉ khác nhau ở hạt giống ngẫu nhiên và chứng kiến độ chính xác cuối cùng trải rộng từ một đến bốn điểm phần trăm chỉ do khác trọng số khởi tạo và thứ tự xáo trộn batch, nuốt chửng hoàn toàn mức tăng 0.3 điểm kia.

<!--en:413b2575-->
Gỡ lỗi một quá trình huấn luyện bị sập lại đặt ra bài toán đối xứng: nếu mất mát bùng nổ thành NaN sau hàng giờ huấn luyện, ta muốn tái hiện chính xác chuỗi bước dẫn tới sự cố đó rồi soi vào bên trong mạng đang chạy để chỉ đích danh tầng nào đã phát ra giá trị không hữu hạn đầu tiên.

<!--en:79b67299-->
Mục này giải quyết đồng thời cả hai nửa bài toán đó. Trước hết, ta làm cho các lần chạy có thể lặp lại bằng cách kiểm soát các bộ sinh số giả ngẫu nhiên (từ hạt giống toàn cục, đối tượng sinh số riêng cho đến các worker nạp dữ liệu song song), rồi xử lý tiếp rắc rối khó nhằn hơn trên GPU: tính không kết hợp của phép toán dấu phẩy động dưới các phép thu gọn nguyên tử song song. Tiếp theo, ta kiểm tra các mô hình đang chạy mà không cần sửa đổi mã nguồn của chúng bằng *hook* (và các cơ chế tương đương trong từng framework) để ghi nhật ký thang độ lớn kích hoạt, bắt tầng phát sinh NaN đầu tiên và giám sát chuẩn gradient. Hai nửa này bổ trợ chặt chẽ cho nhau: các chẩn đoán nội bộ chỉ có thể so sánh giữa hai phiên bản mã nguồn khi không có yếu tố nào khác thay đổi giữa các lần chạy. Ở lần đọc đầu tiên, bạn có thể đọc lướt các tiểu mục về đối tượng sinh số và worker nạp dữ liệu, rồi quay lại khi đường ống dữ liệu của bạn thực hiện các phép tăng cường dữ liệu ngẫu nhiên.

<!--en:b067c583-->
## Hạt giống và bộ sinh số ngẫu nhiên

<!--en:0127875f-->
Tính ngẫu nhiên len lỏi vào đường ống huấn luyện từ nhiều ngả hơn hầu hết người làm thực hành tưởng tượng: khởi tạo trọng số (:numref:`sec_init_param`), mặt nạ dropout ở mỗi bước, xáo trộn minibatch qua từng epoch, tăng cường dữ liệu ngẫu nhiên (cắt ảnh, lật ảnh, biến đổi màu sắc) và các tiến trình worker nạp dữ liệu song song. Mọi con số ngẫu nhiên đều xuất phát từ một *bộ sinh số giả ngẫu nhiên* (PRNG), một thuật toán tất định mà toàn bộ chuỗi đầu ra được xác định bởi *hạt giống* (seed) ban đầu của nó. Vì vậy, đặt hạt giống cho mọi bộ sinh mà đường ống chạm tới sẽ cố định mọi lượt rút số ngẫu nhiên.

<!--en:2ba98bfe-->
### Hạt giống toàn cục

<!--en:9d73e200-->
Các framework học sâu hoặc rút số ngẫu nhiên từ một bộ sinh toàn cục dùng chung, hoặc yêu cầu truyền tường minh trạng thái bộ sinh dưới dạng đối số. Dưới đây ta minh họa việc đặt hạt giống trên một vòng lặp huấn luyện nhỏ gồm năm bước, nơi cả trọng số lẫn đầu vào tổng hợp đều xuất phát từ cùng một nguồn đã đặt hạt giống.

<!--en:cf3ba6fc-->
`mnp.random.seed(k)` đặt hạt giống cho các bộ sinh toàn cục trên CPU và GPU của framework (lưu ý rằng `random` của Python và `np.random` của NumPy phải được đặt hạt giống riêng nếu có sử dụng).

<!--en:53506c71-->
`torch.manual_seed(k)` đặt hạt giống cho các bộ sinh toàn cục trên CPU và GPU của framework (lưu ý rằng `random` của Python và `np.random` của NumPy phải được đặt hạt giống riêng nếu có sử dụng).

<!--en:68f19a14-->
`tf.keras.utils.set_random_seed(k)` đặt hạt giống cho `random` của Python, bộ sinh ngẫu nhiên toàn cục của NumPy và bộ sinh toàn cục của TensorFlow chỉ trong một lời gọi.

<!--en:7fd5ff02-->
JAX không có bộ sinh ngẫu nhiên toàn cục: mọi hàm ngẫu nhiên đều nhận một *khóa* tường minh (`jax.random.key(seed)`), và tạo các luồng độc lập thông qua `jax.random.split`.

<!--en:057b4195-->
Cả hai lần chạy với `seed=0` đều khớp nhau *từng bit một* (mọi trọng số và mất mát cuối cùng giống hệt nhau) bởi trọng số khởi tạo, dữ liệu và số học tất định giống hệt nhau sẽ sinh ra gradient giống hệt nhau (ta sẽ xem xét thứ tự phép toán trong :numref:`subsec_deterministic_arithmetic`). Đổi hạt giống sang `1` sẽ tạo ra một quỹ đạo và giá trị mất mát khác hẳn.

<!--en:9c977d4e-->
Ta đã đặt lần chạy TensorFlow trên CPU. Trên GPU, cùng đoạn mã đã đặt hạt giống đó cho các giá trị mất mát bằng nhau nhưng trong một số lần chạy, các trọng số có thể khác nhau ở vài bit cuối cùng.

<!--en:6090b59f-->
### Đối tượng sinh số ngẫu nhiên

<!--en:793e7e1e-->
Phụ thuộc vào một PRNG toàn cục duy nhất sẽ làm ràng buộc mọi đoạn mã cùng rút số từ nó: chỉ cần thêm một tầng phụ hay một lệnh in số ngẫu nhiên tạm thời lúc gỡ lỗi cũng làm dịch chuyển toàn bộ luồng số phía sau, âm thầm làm thay đổi phép chia tập huấn luyện/kiểm định, khởi tạo trọng số và mặt nạ dropout cùng một lúc. Một *đối tượng sinh số* (generator object) riêng biệt sẽ cô lập một luồng ngẫu nhiên đằng sau hạt giống riêng của nó để các lượt rút không liên quan ở nơi khác không bao giờ làm nhiễu loạn nó.

<!--en:e1f6826f-->
Vì MXNet không có đối tượng sinh số riêng, ta đặt lại hạt giống ngay trước những lượt rút số cần giữ cố định:

<!--en:d9fa398e-->
`torch.Generator().manual_seed(42)` tạo ra một luồng PRNG cô lập không bị ảnh hưởng bởi các lượt rút toàn cục:

<!--en:30e176b6-->
`tf.random.Generator.from_seed(42)` tạo ra một luồng PRNG cô lập không bị ảnh hưởng bởi các lượt rút toàn cục:

<!--en:1987db8e-->
Mỗi khóa của JAX bản thân đã là một giá trị cô lập không trạng thái: các lượt rút bằng `key_other` không bao giờ ảnh hưởng đến `key_split`:

<!--en:819be5c3-->
### Worker nạp dữ liệu

<!--en:d0fdb1b0-->
Khi bộ nạp dữ liệu chuẩn bị các minibatch trong nhiều tiến trình *worker* song song, phép tăng cường dữ liệu ngẫu nhiên làm nảy sinh hai dạng lỗi âm thầm. Nếu các worker được tạo qua lệnh `fork` của hệ điều hành như những bản sao của tiến trình chính mà không đặt lại hạt giống, mọi worker đều kế thừa chính xác cùng một trạng thái bộ sinh và tạo ra các phép tăng cường "ngẫu nhiên" giống hệt nhau. Ngược lại, nếu mỗi worker tự khởi tạo từ nguồn entropy của hệ điều hành thì sẽ không có hai lần chạy nào khớp nhau được nữa.

<!--en:4c5a77d1-->
`DataLoader` của Gluon nhân bản các tiến trình worker với bản sao y hệt của trạng thái RNG toàn cục trong NumPy và không nhận `worker_init_fn`. Để tránh các lượt rút giống hệt nhau giữa các worker, hãy đặt hạt giống theo từng mẫu bằng `np.random.default_rng([seed, i])` bên trong `__getitem__` (đồng thời đặt `np.random.seed` cho thứ tự xáo trộn của bộ nạp):

<!--en:40c42393-->
`DataLoader` đặt hạt giống cho các RNG của PyTorch, `random` và NumPy toàn cục trên mỗi worker theo `base_seed + worker_id`, nhưng một thuộc tính riêng `np.random.default_rng()` gắn trên `Dataset` sẽ bị nhân bản giống hệt nhau qua các worker được phân nhánh trừ khi được đặt lại hạt giống thông qua `worker_init_fn` bằng `torch.utils.data.get_worker_info().seed`:

<!--en:ced52432-->
`tf.data` chạy các luồng song song bên trong cùng một tiến trình và nhận hạt giống tường minh (`Dataset.shuffle(buffer_size, seed=0)`), nhờ đó tránh được lỗi nhân bản RNG do phân nhánh tiến trình ngay từ thiết kế:

<!--en:366eae85-->
Trong JAX, các worker nhận khóa tường minh được dẫn xuất qua `jax.random.split(key, num_workers)` và `jax.random.fold_in(key, epoch)`, khiến việc vô tình chia sẻ trạng thái trở nên bất khả thi trừ khi hai worker được trao cùng một khóa.

<!--en:47ae25b0-->
Khi không đặt lại hạt giống theo từng worker hoặc từng mẫu, cả hai worker đều xuất ra những con số "ngẫu nhiên" giống hệt nhau ở dòng đầu tiên; đặt hạt giống đúng cách sẽ cho ra các lượt rút khác biệt và tái lập được ở dòng thứ hai.

<!--en:433648de-->
### Tính ngẫu nhiên như một giá trị

<!--en:abb71f5b-->
Mọi lỗi liên quan đến worker ở trên đều bắt nguồn từ việc trạng thái khả biến ẩn của bộ sinh bị sao chép hoặc chia sẻ ngầm ở hậu trường. Các API ngẫu nhiên theo hướng lập trình hàm loại bỏ trạng thái ẩn bằng cách xem tính ngẫu nhiên như một giá trị tường minh: mỗi lời gọi ngẫu nhiên nhận vào một khóa, gọi hai lần với cùng một khóa sẽ trả về những con số y hệt nhau, và các luồng độc lập thu được bằng cách tách khóa một cách tường minh. Dù bạn vẫn có thể vô tình dùng lại một khóa, sự tái sử dụng đó hiện diện rõ ràng ngay trên mã nguồn. Cái giá phải trả là phải luồn khóa qua mọi hàm ngẫu nhiên. Hạt giống toàn cục thực chất chỉ là cách viết tắt ngầm định cho cùng bản giao kèo đó, còn các đối tượng sinh số riêng giúp khôi phục sự cô lập tường minh ở bất cứ nơi nào cần thiết.

<!--en:79286e64-->
Mô-đun `jax.random` của JAX hoạt động theo cách này.

<!--en:5bfdcc53-->
### Độ phân tán giữa các hạt giống

<!--en:b09ee08c-->
Bây giờ ta đo phương sai giữa các hạt giống đã nhắc tới ở đầu mục. Dưới đây, chúng ta huấn luyện hồi quy softmax (:numref:`sec_softmax_concise`) trên Fashion-MNIST trong ba epoch trên GPU qua năm hạt giống (từ 0 đến 4), đặt hạt giống cho mọi bộ sinh có liên quan và trả về độ chính xác kiểm định cuối cùng và trọng số của mỗi lần chạy.

<!--en:0eba80b7-->
Mặc dù cả năm lần chạy đều thực thi mã nguồn và siêu tham số giống hệt nhau, độ chính xác cuối cùng của chúng vẫn trải rộng từ một đến bốn điểm phần trăm quanh mốc 81%, xác nhận rằng mức nhích lên 0.3 điểm từ một lần chạy đơn lẻ thuần túy chỉ là nhiễu. Các phép so sánh thực nghiệm chuẩn mực luôn báo cáo giá trị trung bình và độ phân tán qua nhiều hạt giống.

<!--en:dfccefef-->
Để kiểm chứng rằng chính lựa chọn hạt giống đã tạo ra những khác biệt đó, ta chạy lại `seed=0` rồi so sánh cả độ chính xác lẫn từng trọng số với lần chạy đầu tiên:

<!--en:22f03a31-->
Lần chạy lại khớp hoàn toàn với độ chính xác kiểm định của lần chạy đầu tiên. Còn việc liệu từng trọng số đơn lẻ có khớp đến tận bit cuối cùng hay không lại phụ thuộc vào việc GPU có cộng các số dấu phẩy động theo một thứ tự cố định hay không, điều mà bản thân hạt giống không kiểm soát được (:numref:`subsec_deterministic_arithmetic`).

<!--en:a3b12252-->
Trên GPU, phép thu gọn gradient hệ số điều chỉnh của TensorFlow cộng các số hạng theo thứ tự luồng không tất định, nên hai lần chạy GPU có cùng hạt giống vẫn có thể lệch nhau $\sim 10^{-6}$ ở các bit thấp nhất.

<!--en:b5c89c5b-->
## Số học tất định

<!--en:d65803ff-->
Đặt hạt giống chỉ cố định *những* con số ngẫu nhiên nào được rút ra trong một lần chạy, chứ không cố định *cách* số học dấu phẩy động kết hợp chúng. Vì mỗi phép cộng dấu phẩy động đều làm tròn về giá trị biểu diễn được gần nhất, phép cộng dấu phẩy động *không* có tính kết hợp: thay đổi thứ tự lấy tổng có thể làm thay đổi kết quả.

<!--en:8521042d-->
Chỉ ba số float32 là đủ làm hiệu ứng này hiện rõ không thể nhầm lẫn. Ở gần $10^8$, các số float32 liền kề cách nhau 8 đơn vị (:numref:`sec_numerics`), nên $-10^8 + 1$ bị làm tròn ngược ngay về $-10^8$:

<!--en:4b435b31-->
Chỉ cần dịch chuyển dấu ngoặc là đáp số đã đổi từ `1.0` sang `0.0`. Trong các phép thu gọn dài, sự sai khác tinh vi hơn nhưng xuất hiện khắp nơi: cộng một triệu số thực theo chiều xuôi so với chiều ngược thường xuyên lệch nhau ở các bit thấp nhất.

<!--en:53fd63a2-->
Trên CPU với số luồng cố định, thứ tự thu gọn thường giữ nguyên không đổi, nên các lần chạy đã đặt hạt giống lặp lại một cách gọn ghẽ. Trên GPU, hàng nghìn luồng chạy đua song song, và nhiều kernel tốc độ cao (bao gồm gradient của tầng embedding, phép cộng rải, một số lượt truyền ngược của phép tích chập và các phép thu gọn) tích lũy kết quả từng phần thông qua các *phép cộng nguyên tử* (atomic additions) ghi nhận theo bất kỳ thứ tự nào mà các luồng hoàn tất. Do đó, hai lần chạy có cùng hạt giống trên cùng một GPU vẫn có thể lệch nhau ở các bit thấp nhất, rồi qua các bước cập nhật gradient mang tính hỗn loạn sẽ dần bị khuếch đại thành những đường cong mất mát khác biệt rõ rệt. Mọi framework đều cung cấp chế độ tất định (hoặc kernel thay thế) nhằm ép buộc một thứ tự lấy tổng cố định, thường đổi lại bằng một chút chi phí tốc độ. Dưới đây ta quan sát trực tiếp hiện tượng này trên phép *cộng rải* (scatter-add) chạy bằng GPU, cộng một triệu số ngẫu nhiên vào mười thùng chứa hai lần liên tiếp.

<!--en:b25f296d-->
`MXNET_ENFORCE_DETERMINISM=1` giới hạn các thuật toán tích chập cuDNN nhưng vẫn để `npx.index_add` không tất định trên GPU; viết lại phép cộng rải dưới dạng phép nhân ma trận one-hot sẽ sử dụng phép thu gọn cuBLAS có thứ tự cố định:

<!--en:2fa8700c-->
`torch.use_deterministic_algorithms(True)` chuyển các phép toán như `index_add_` sang kernel tất định (hoặc phát sinh lỗi `RuntimeError` nếu không có kernel nào như vậy):

<!--en:382a8f91-->
`tf.config.experimental.enable_op_determinism()` ép sử dụng các kernel GPU tất định (chẳng hạn `tf.math.unsorted_segment_sum`) cho toàn bộ phần còn lại của tiến trình:

<!--en:3ca14d76-->
Truyền `compiler_options={'xla_gpu_deterministic_ops': True}` vào `jax.jit` (hoặc đặt `XLA_FLAGS=--xla_gpu_deterministic_ops=true`) sẽ ép buộc các phép thu gọn GPU tất định trong XLA:

<!--en:bd0d194f-->
Khi chưa bật chế độ tất định, hai phép cộng rải liên tiếp trên cùng dữ liệu GPU lệch nhau vài phần nghìn trên những tổng cỡ vài trăm; với kernel tất định, cả hai lời gọi khớp nhau từng bit một.

<!--en:eb43d523-->
Khi công tắc này được bật, các phép toán ngẫu nhiên bắt buộc phải có hạt giống, bởi một phép toán tự lấy hạt giống từ hệ điều hành cũng là không tất định. Ta có thể minh họa quy tắc này bằng cách xóa hạt giống toàn cục:

<!--en:b227241b-->
Hãy ghi nhớ phạm vi đúng đắn của tính tái lập từng bit: nó chỉ đảm bảo trên cùng một máy, cùng chồng phần mềm và cùng cấu hình phần cứng; không một framework nào cam kết các bit giống hệt nhau khi nâng cấp thư viện, đổi kiến trúc GPU hoặc chuyển giữa CPU và GPU. Tính tất định từng bit là một công cụ *gỡ lỗi* vô giá để khoanh vùng chính xác bước mà hai lần chạy bắt đầu rẽ nhánh. Tính tái lập khoa học vừa rộng hơn vừa chặt chẽ hơn: bất kỳ cải tiến thực thụ nào ("thay đổi kiến trúc này giúp tăng độ chính xác") đều phải đứng vững một cách ổn định qua nhiều hạt giống, được báo cáo kèm giá trị trung bình và độ phân tán giống như trong :numref:`subsec_seed_spread` (~81%, trải rộng 1–4 điểm). Cũng như với các định dạng 16-bit (:numref:`sec_numerics`), bất kỳ khẳng định nào đảo chiều chỉ vì đổi hạt giống mới hay vì làm tròn ở bit cuối đều cần bằng chứng thuyết phục hơn.

<!--en:7a4c3dc7-->
## Kiểm tra mô hình bằng hook

<!--en:1dab14a0-->
Tái hiện được lỗi một cách đáng tin cậy mới chỉ chứng minh lỗi đó có thật, chứ chưa chỉ ra nó phát sinh *ở đâu* bên trong mạng. Chèn các lệnh in vào phương thức `forward` của mọi tầng vừa cồng kềnh, vừa bất khả thi đối với các mô hình từ thư viện bên thứ ba mà bạn không muốn phân nhánh mã nguồn. Một *hook* giải quyết gọn gàng vấn đề này: đó là một hàm gọi lại được đăng ký từ bên ngoài mô hình để framework tự động triệu gọi trước hoặc sau khi một tầng thực thi.

<!--en:94e3a019-->
`block.register_forward_hook(f)` chạy `f(block, inputs, output)` bên trong `__call__` ngay sau `forward` (còn `register_forward_pre_hook` chạy trước đó).

<!--en:85a52851-->
`module.register_forward_hook(f)` chạy `f(module, inputs, output)` bên trong `__call__` ngay sau `forward` (và nếu trả về một tensor mới thì tensor đó sẽ thay thế đầu ra).

<!--en:0059043d-->
Keras không có API hook gắn từ bên ngoài; thay vào đó, ta hoặc dựng một `tf.keras.Model` thứ cấp phơi bày các tensor ký hiệu trung gian của đồ thị hàm, hoặc ghi nhật ký các tensor bên trong một hàm `call` tùy chỉnh.

<!--en:93fd9ace-->
`nnx.capture(net, nnx.Intermediate, method_outputs=nnx.Intermediate)(X)` thu lại giá trị trả về của mọi mô-đun con chỉ trong một lời gọi hàm duy nhất mà không cần sửa mã nguồn mô hình.

<!--en:110a38bd-->
![Trình bọc `__call__` như một đường ống: đầu vào đi qua các tiền hook, tới hàm truyền xuôi, rồi qua các hook để ra đầu ra, trong đó hai chặng hook được vẽ nét đứt màu cam nổi bật trên khối truyền xuôi nét liền màu xanh lam, cùng một mũi tên rẽ ngang từ chặng hook sang bộ quan sát có thể thu giữ, kiểm tra hoặc chỉnh sửa.](../img/bg-hooks.svg)

<!--en:eadf3c9b-->
Cho các ví dụ kiểm tra mô hình, ta xây dựng một chồng phần dư gồm tám khối có độ rộng 64 nằm giữa tầng đầu vào 20 chiều và tầng đầu ra 10 chiều (:numref:`sec_model_construction`), mỗi khối tính $\mathbf{h} = \mathbf{x} + \textrm{body}(\mathbf{x})$ với trọng số khởi tạo Xavier (:numref:`subsec_xavier`) và hệ số điều chỉnh bằng không. Ta chủ ý không đặt hạt giống cho mạng này để mỗi lần chạy rút một bộ trọng số ngẫu nhiên mới, đó là lý do các số đo chẩn đoán bên dưới được nêu dưới dạng khoảng giá trị điển hình.

<!--en:6c29c95f-->
Các lần chạy có đặt hạt giống ở trên đã để bộ sinh toàn cục của MXNet ở trạng thái cố định, vốn sẽ làm cố định luôn trọng số của mô hình này, nên ô mã trước tiên đặt lại hạt giống cho bộ sinh từ nguồn entropy của hệ điều hành.

<!--en:9337b795-->
Các lần chạy có đặt hạt giống ở trên đã để bộ sinh toàn cục của PyTorch ở trạng thái cố định, vốn sẽ làm cố định luôn trọng số của mô hình này, nên ô mã trước tiên đặt lại hạt giống cho bộ sinh từ nguồn entropy của hệ điều hành bằng `torch.seed()`.

<!--en:ea90c59f-->
### Thống kê kích hoạt

<!--en:17ec0ccf-->
Trong :numref:`sec_init_param`, ta đã phải viết vòng lặp thủ công qua từng khối để đo độ lệch chuẩn kích hoạt theo chiều sâu. Với hook, ta có thể thu thập đúng hồ sơ đó từ một mô hình không chỉnh sửa chỉ bằng vài dòng mã trên một minibatch gồm 256 đầu vào theo phân phối chuẩn tắc:

<!--en:1972d24e-->
Độ lệch chuẩn kích hoạt tăng đều theo chiều sâu, từ khoảng 0.7 ngay sau tầng đầu vào lên khoảng 3–4.5 sau khối thứ tám, bám rất sát lý thuyết. Khởi tạo Xavier cấp cho tầng đầu vào $20 \to 64$ phương sai trọng số bằng $2/84$, sinh ra phương sai đầu ra $20 \cdot 2/84 \approx 0.48$ (độ lệch chuẩn 0.69). Mỗi khối phần dư sau đó cộng thêm một đầu ra phần thân xấp xỉ không tương quan có phương sai bằng một nửa phương sai đầu vào của nó (tầng tuyến tính thứ nhất bảo toàn phương sai, ReLU làm giảm một nửa trung bình bình phương và tầng tuyến tính thứ hai bảo toàn giá trị đó), nhân tổng phương sai lên $1.5$ lần (và nhân độ lệch chuẩn lên $\sqrt{1.5} \approx 1.22$ lần) sau mỗi khối. Qua tám khối, $0.69 \times 1.5^4 \approx 3.5$, nằm ngay chính giữa khoảng giá trị đo được. Đây chính là phân tích tăng trưởng phương sai của :numref:`sec_init_param` (với hệ số $1.5$ ở đây thay vì $2$ dưới khởi tạo He), nhấn mạnh vì sao các nhánh phần dư sâu hưởng lợi từ việc thu nhỏ tỷ lệ các phép chiếu đầu ra.

<!--en:bed2233b-->
Hai quy tắc giúp hook không gây rò rỉ bộ nhớ: luôn gọi `.detach()` trên bất kỳ tensor nào được lưu lại bên trong hook (nếu không toàn bộ đồ thị autograd sẽ vẫn sống trong bộ nhớ qua các bước), và luôn gỡ bỏ thẻ điều khiển hook (`h.detach()`) ngay khi kiểm tra xong.

<!--en:9f53bf92-->
Hai quy tắc giúp hook không gây rò rỉ bộ nhớ: luôn gọi `.detach()` trên bất kỳ tensor nào được lưu lại bên trong hook (nếu không toàn bộ đồ thị autograd sẽ vẫn sống trong bộ nhớ qua các bước), và luôn gỡ bỏ thẻ điều khiển hook (`h.remove()`) ngay khi kiểm tra xong.

<!--en:839d6c17-->
`probe(X)` không gắn trạng thái bền vững nào vào mô hình, nên không cần tách hay gỡ bỏ gì sau khi chạy xong.

<!--en:d7b15839-->
`nnx.capture` không gắn trạng thái bền vững nào vào mô hình, nên không cần tách hay gỡ bỏ gì sau khi chạy xong.

<!--en:9070aa22-->
### Bộ dò tìm NaN

<!--en:2686433e-->
Khi mất mát huấn luyện đột ngột biến thành NaN ở bước 40 000, câu hỏi chẩn đoán đầu tiên của bạn là *tầng nào đã phát ra giá trị không hữu hạn đầu tiên?* Gắn một hook kiểm tra tính hữu hạn vào mọi tầng lá sẽ chỉ đích danh thủ phạm chỉ trong một lượt truyền xuôi duy nhất, bởi các hook thực thi theo đúng thứ tự truyền xuôi. Để kiểm nghiệm bộ phát hiện này, ta chủ ý tiêm một giá trị NaN vào một trọng số của khối phần dư thứ ba (chỉ số 3):

<!--en:bfe1cfc8-->
Hook lập tức nhận diện tầng bị hỏng trong khối 3 mà không cần thêm bất kỳ câu lệnh in nào vào bên trong các lớp định nghĩa tầng. Tất nhiên, bắt một giá trị NaN được cài sẵn là tình huống minh họa gọn gàng; trong một sự cố sập huấn luyện thực tế, bộ dò sẽ chỉ bạn tới *triệu chứng* đầu tiên, còn nguyên nhân sâu xa (chẳng hạn sự tăng trưởng kích hoạt mất kiểm soát dẫn tới tràn số trên) có thể đã khởi phát từ vài tầng trước đó.

<!--en:d4ae7e59-->
### Kiểm tra gradient

<!--en:7ae18d83-->
Chúng ta có thể giám sát lượt truyền ngược với cùng độ chính xác như vậy. Vì các kích hoạt truyền xuôi đã tăng dần qua tám khối phần dư, liệu gradient có tăng theo chiều ngược lại không? Sử dụng trung bình bình phương đầu ra trên 256 đầu vào phân phối chuẩn tắc làm hàm mất mát, ta ghi lại chuẩn gradient tại đầu ra của mỗi khối phần dư cùng với chuẩn gradient của trọng số và hệ số điều chỉnh ở tầng tuyến tính đầu tiên trong khối 3.

<!--en:e54545bf-->
Để kiểm tra các gradient đầu ra trung gian mà không cần hook truyền ngược, ta cộng một tensor không `Z` vào đầu ra của mỗi khối rồi lấy đạo hàm theo `Z`:

<!--en:d9dc6213-->
`module.register_full_backward_hook(f)` triệu gọi `f(module, grad_input, grad_output)` trong quá trình chạy `backward()` (kích hoạt theo thứ tự tô-pô đảo ngược, từ khối cuối cùng về khối đầu tiên):

<!--en:762f5296-->
`tape.gradient(loss, [acts[1:], net.trainable_variables])` tính gradient theo cả các đầu ra hàm trung gian lẫn các biến huấn luyện được chỉ trong một lời gọi:

<!--en:32df3dcf-->
Đọc ngược từ khối thứ tám về khối đầu tiên, chuẩn gradient đầu ra tăng khoảng $1.2\times$ đến $1.4\times$ qua mỗi khối (gấp năm đến sáu lần trên toàn chồng mạng), phản chiếu đúng mức tăng $1.22\times$ ở chiều truyền xuôi vì cùng một lý do: ở lượt truyền ngược, mỗi khối phần dư cộng thêm gradient nhánh phụ trở lại vào gradient của kết nối tắt. Các chuẩn gradient tham số đứng riêng lẻ tự thân không nói lên nhiều điều, nhưng so sánh chúng dọc theo chiều sâu hoặc theo dõi chúng qua các bước huấn luyện sẽ lập tức phơi bày động lực tiêu biến hay bùng nổ gradient (xem thêm ở phần bài tập).

<!--en:3580cd70-->
Hãy nhớ rõ những công cụ gỡ lỗi này giải quyết được gì và không giải quyết được gì: chúng không thể ép hai cỗ máy khác nhau khớp từng bit một, và một lần chạy đơn lẻ cũng không thể phân định liệu mức cải thiện thực nghiệm có phải là thật hay không (muốn vậy, hãy so sánh các phân phối qua nhiều hạt giống). Thế nhưng khi kết hợp với các bản lưu checkpoint có thể tiếp tục (:numref:`sec_read_write`), giờ đây bạn đã có đủ mọi mảnh ghép cần thiết để phát lại một tác vụ gặp lỗi tới sát thời điểm sập và gắn một hook chẩn đoán nhằm cô lập chính xác tầng gây lỗi.

<!--en:f37062da-->
Mô hình ngôn ngữ 8 tỷ tham số mở đầu chương này không hề nhỏ đi (nó vẫn nặng 32 GB ở fp32), nhưng cách các framework vận hành nó không còn điểm nào là hộp đen nữa. Xây dựng kiến trúc từ cấu hình, kiểm toán tham số và bộ đệm, khởi tạo các chồng mạng sâu, tạo tầng và gradient tùy chỉnh, huấn luyện với độ chính xác hỗn hợp, lưu checkpoint an toàn trước sự cố, quản lý bộ nhớ GPU và kiểm tra trực tiếp các lần chạy đều thao tác trên chính cùng một cây mô-đun duy nhất. Được trang bị bộ công cụ kỹ thuật này, chúng ta đã sẵn sàng bước sang các kiến trúc được thiết kế xoay quanh cấu trúc của dữ liệu thế giới thực, bắt đầu với mạng nơ-ron tích chập trong :numref:`chap_cnn`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:36926a5c-->
Mọi lựa chọn ngẫu nhiên trong huấn luyện (khởi tạo, xáo trộn dữ liệu, dropout và tăng cường dữ liệu) đều bắt nguồn từ các bộ sinh số giả ngẫu nhiên được điều khiển bởi hạt giống, trong đó các đối tượng sinh số riêng hoặc khóa tường minh giúp ngăn mã nguồn không liên quan làm nhiễu loạn luồng ngẫu nhiên. Vì phép cộng dấu phẩy động không có tính kết hợp và các phép toán nguyên tử song song trên GPU lấy tổng theo thứ tự luồng tùy ý, khả năng lặp lại khớp từng bit còn đòi hỏi các kernel tất định và chỉ giữ nguyên trên cùng một máy cùng chồng phần mềm; do đó tính tất định từng bit là công cụ gỡ lỗi, còn các kết luận khoa học phải đứng vững qua nhiều hạt giống. Cuối cùng, các hook truyền xuôi và truyền ngược (cùng cơ chế tương đương trong từng framework) cho phép ta kiểm tra thang độ lớn kích hoạt, chuẩn gradient và điểm xuất hiện NaN đầu tiên bên trong những mô hình không chỉnh sửa.

<!--en:2294243a-->
## Bài tập

<!--en:3d307450-->
1. [code] **Ngân sách phương sai phần dư.** Gọi $\mathbf{x}_k$, $\mathbf{b}_k$ và $\mathbf{h}_k$ lần lượt là đầu vào, đầu ra phần thân và đầu ra của khối $k$ trong `net`, với mỗi phương sai được tính trên toàn bộ phần tử. Trên một batch, hãy ghi lại cho mỗi `ResidualBlock` phương sai của $\mathbf{x}_k$ bằng `register_forward_pre_hook` (tiền hook nhận vào một bộ đối số, nên hãy giải nén nó), của $\mathbf{h}_k$ bằng `register_forward_hook`, và của $\mathbf{b}_k$ bằng một hook truyền xuôi gắn trên `body` của nó. Độ lệch chuẩn trong bảng ở :numref:`subsec_activation_stats` tăng lên vì mỗi khối cộng đầu ra phần thân của nó vào luồng chính. Hãy đo mức độ sát sao của đẳng thức

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   trên từng khối, và nêu tên số hạng mà phương trình này đã lược bỏ.

<!--en:25edcc03-->
2. [code] **Hạt giống và nạp dữ liệu.** ● Hãy mở rộng `train_once` để nạp dữ liệu qua `DataLoader` của Gluon với `shuffle=True` và `num_workers=4`, giữ nguyên lời gọi `mnp.random.seed(seed)` duy nhất ở đầu hàm. MXNet không có đối tượng sinh số riêng nên tập dữ liệu sử dụng NumPy: nó cộng thêm nhiễu vào từng mẫu bên trong `__getitem__`, rút từ đối tượng `np.random.default_rng()` được tạo trong hàm khởi tạo của tập dữ liệu.
    1. Hãy dự đoán xem hai lần chạy với cùng hạt giống có thống nhất về thứ tự xáo trộn và về nhiễu hay không, đồng thời bốn worker có rút ra cùng một nhiễu hay không. Hãy giải thích từng dự đoán dựa trên nguồn rút tính ngẫu nhiên đó, rồi kiểm chứng cả ba.
    1. Hãy đặt hạt giống cho nhiễu theo chỉ số của mẫu giống như trong mục này, cố định thứ tự xáo trộn và kiểm chứng rằng hai lần chạy nay đã thống nhất. Tuy nhiên khi đó mỗi mẫu lại nhận cùng một nhiễu ở mọi epoch, làm mất tác dụng của tăng cường dữ liệu. Hãy sửa cách đặt hạt giống để nhiễu thay đổi qua từng epoch nhưng vẫn lặp lại chính xác giữa các lần chạy.

<!--en:e3708223-->
3. [code] **Bộ giám sát phân kỳ.** ● Hãy biến phép kiểm tra tính hữu hạn trong :numref:`subsec_nan_finder` thành bộ giám sát huấn luyện theo từng bước. Hãy dựng lại `net` và huấn luyện bằng SGD với tốc độ học bằng 1 trên sai số bình phương trung bình giữa đầu ra của mạng và các mục tiêu phân phối chuẩn tắc, sử dụng một batch cố định gồm 256 đầu vào phân phối chuẩn tắc. Hãy báo cáo bước đầu tiên mà đầu ra của một tầng trở nên không hữu hạn cùng tầng đầu tiên như vậy theo chiều sâu. Hãy kiểm tra cả giá trị mất mát ở mọi bước và cho biết liệu mất mát có trở nên không hữu hạn trước bất kỳ đầu ra tầng nào hay không.

<!--en:c6c3cc80-->
4. [code] **Chuẩn gradient.** ● Hãy dựng lại `net`, nhân trọng số của mọi tầng `Dense` bên trong các khối phần dư với 3, và dùng trung bình bình phương đầu ra trên một batch cố định làm hàm mất mát.
    1. Hãy tính chuẩn gradient đầu ra của mỗi khối như trong mục này, đồng thời tính chuẩn gradient tham số của mỗi khối từ `net.collect_params()`. Hãy vẽ đồ thị cả hai họ chuẩn này theo chiều sâu.
    1. Hãy biểu diễn gradient trọng số của một tầng tuyến tính thông qua đầu vào và gradient đầu ra của tầng đó. Hãy dùng biểu thức này để giải thích vì sao hai hồ sơ theo chiều sâu lại khác nhau, và cho biết nên giám sát họ nào để phát hiện tín hiệu truyền ngược đang bùng nổ.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:495717cf-->
1. [code] **Ngân sách phương sai phần dư.** Gọi $\mathbf{x}_k$, $\mathbf{b}_k$ và $\mathbf{h}_k$ lần lượt là đầu vào, đầu ra phần thân và đầu ra của khối $k$, với mỗi phương sai được tính trên toàn bộ phần tử. Trên một batch, hãy ghi lại cho mỗi `ResidualBlock` phương sai của $\mathbf{x}_k$ bằng `register_forward_pre_hook` (tiền hook nhận vào một bộ đối số, nên hãy giải nén nó), của $\mathbf{h}_k$ bằng một hook truyền xuôi trên khối đó, và của $\mathbf{b}_k$ bằng một hook truyền xuôi gắn trên `body` của nó. Độ lệch chuẩn trong bảng ở :numref:`subsec_activation_stats` tăng lên vì mỗi khối cộng đầu ra phần thân của nó vào luồng chính. Hãy đo mức độ sát sao của đẳng thức

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   trên từng khối, và nêu tên số hạng mà phương trình này đã lược bỏ.

<!--en:3bf3b774-->
2. [code] **Hạt giống và nạp dữ liệu.** ● Hãy mở rộng `train_once` để nạp dữ liệu qua một `DataLoader` với `shuffle=True` và `num_workers=4`, giữ nguyên lời gọi `torch.manual_seed(seed)` duy nhất ở đầu hàm. Tập dữ liệu cộng thêm nhiễu vào từng mẫu bên trong `__getitem__`, rút từ đối tượng `np.random.default_rng()` được tạo trong hàm khởi tạo của tập dữ liệu. Hãy chạy mã dưới dạng một kịch bản độc lập, bởi các tiến trình worker được khởi chạy bằng `spawn` (mặc định trên macOS và Windows) không thể nhập một lớp tập dữ liệu định nghĩa bên trong notebook.
    1. Hãy dự đoán xem hai lần chạy với cùng hạt giống có thống nhất về thứ tự xáo trộn và về nhiễu hay không, đồng thời bốn worker có rút ra cùng một nhiễu hay không. Hãy giải thích từng dự đoán dựa trên nguồn rút tính ngẫu nhiên đó, rồi kiểm chứng cả ba.
    1. Hãy thêm `seed_worker` của mục này cùng một `generator` đã đặt hạt giống vào bộ nạp, rồi kiểm chứng rằng hai lần chạy nay đã thống nhất và các worker rút ra nhiễu khác nhau. Một mẫu dữ liệu có nhận cùng một nhiễu ở epoch thứ hai giống như ở epoch thứ nhất hay không? Hãy giải thích câu trả lời dựa vào thời điểm bộ nạp rút hạt giống cơ sở và gọi hàm khởi tạo worker.

    *Phỏng theo tài liệu PyTorch
    [Multi-process data loading](https://docs.pytorch.org/docs/stable/data.html#randomness-in-multi-process-data-loading).*

<!--en:e3708223-2-->
3. [code] **Bộ giám sát phân kỳ.** ● Hãy biến phép kiểm tra tính hữu hạn trong :numref:`subsec_nan_finder` thành bộ giám sát huấn luyện theo từng bước. Hãy dựng lại `net` và huấn luyện bằng SGD với tốc độ học bằng 1 trên sai số bình phương trung bình giữa đầu ra của mạng và các mục tiêu phân phối chuẩn tắc, sử dụng một batch cố định gồm 256 đầu vào phân phối chuẩn tắc. Hãy báo cáo bước đầu tiên mà đầu ra của một tầng trở nên không hữu hạn cùng tầng đầu tiên như vậy theo chiều sâu. Hãy kiểm tra cả giá trị mất mát ở mọi bước và cho biết liệu mất mát có trở nên không hữu hạn trước bất kỳ đầu ra tầng nào hay không.

<!--en:3edb5371-->
4. [code] **Chuẩn gradient.** ● Hãy dựng lại `net`, nhân trọng số của mọi tầng tuyến tính bên trong các khối phần dư với 3, và dùng trung bình bình phương đầu ra trên một batch cố định làm hàm mất mát.
    1. Hãy ghi lại chuẩn gradient đầu ra của mỗi khối như trong mục này. Sau lượt truyền ngược, hãy tính chuẩn gradient tham số của mỗi khối và vẽ đồ thị cả hai họ chuẩn theo chiều sâu.
    1. Hãy biểu diễn gradient trọng số của một tầng tuyến tính thông qua đầu vào và gradient đầu ra của tầng đó. Hãy dùng biểu thức này để giải thích vì sao hai hồ sơ theo chiều sâu lại khác nhau, và cho biết nên giám sát họ nào để phát hiện tín hiệu truyền ngược đang bùng nổ.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:1ef20436-->
1. [code] **Ngân sách phương sai phần dư.** Hãy ghi đè phương thức `call` trong `ResidualBlock` để lưu lại phương sai của đầu vào, của đầu ra phần thân và của đầu ra chính khối đó, rồi chạy một mô hình `Checked` mới dựng trên một batch. Gọi $\mathbf{x}_k$, $\mathbf{b}_k$ và $\mathbf{h}_k$ là ba tensor này ở khối $k$, với mỗi phương sai được tính trên toàn bộ phần tử. Độ lệch chuẩn trong bảng ở :numref:`subsec_activation_stats` tăng lên vì mỗi khối cộng đầu ra phần thân của nó vào luồng chính. Hãy đo mức độ sát sao của đẳng thức

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   trên từng khối, và nêu tên số hạng mà phương trình này đã lược bỏ.

<!--en:46d521a5-->
2. [code] **Hạt giống và nạp dữ liệu.** ● Hãy làm việc trong một tiến trình mới, vì mục này đã gọi `enable_op_determinism` và thiết lập đó không thể hoàn tác. Hãy dựng một đường ống `tf.data` trên `Dataset.range(64)` thực hiện xáo trộn bằng `shuffle(64, seed=0)` và cộng nhiễu vào từng phần tử trong `map` với `num_parallel_calls=4`, đồng thời bắt đầu mỗi lần chạy bằng `tf.keras.utils.set_random_seed(0)`.
    1. Hãy rút nhiễu từ bộ sinh toàn cục của NumPy thông qua `tf.numpy_function`. Hãy dự đoán xem hai lần chạy có gắn cùng một nhiễu cho cùng một phần tử dưới thiết lập mặc định `deterministic=True` hay không, và giải thích dự đoán dựa trên nguồn rút tính ngẫu nhiên. Hãy kiểm chứng qua năm lần chạy.
    1. Hãy lặp lại năm lần chạy đó thêm hai đợt nữa: một đợt có gọi `tf.config.experimental.enable_op_determinism()` ngay đầu chương trình, và một đợt không gọi hàm đó nhưng rút nhiễu bằng `tf.random.stateless_normal` với hạt giống lấy từ giá trị của phần tử. Hãy giải thích từng kết quả.

<!--en:8f0cfda3-->
3. [code] **Bộ giám sát phân kỳ.** ● Hãy biến phép kiểm tra tính hữu hạn trong :numref:`subsec_nan_finder` thành bộ giám sát huấn luyện theo từng bước. Hãy dựng lại mô hình `Checked` và huấn luyện bằng SGD với tốc độ học bằng 1 trên sai số bình phương trung bình giữa đầu ra của mạng và các mục tiêu phân phối chuẩn tắc, sử dụng một batch cố định gồm 256 đầu vào phân phối chuẩn tắc. Hãy báo cáo bước đầu tiên mà đầu ra của một tầng trở nên không hữu hạn cùng tầng đầu tiên như vậy theo chiều sâu. Hãy kiểm tra cả giá trị mất mát ở mọi bước và cho biết liệu mất mát có trở nên không hữu hạn trước bất kỳ đầu ra tầng nào hay không.

<!--en:8dcf6dd6-->
4. [code] **Chuẩn gradient.** ● Hãy dựng lại `net`, nhân ma trận trọng số của mọi tầng `Dense` bên trong các khối phần dư với 3, và dùng trung bình bình phương đầu ra trên một batch cố định làm hàm mất mát.
    1. Hãy tính chuẩn gradient đầu ra của mỗi khối như trong mục này, đồng thời tính chuẩn gradient tham số của mỗi khối từ gradient của các biến huấn luyện được. Hãy vẽ đồ thị cả hai họ chuẩn này theo chiều sâu.
    1. Hãy biểu diễn gradient ma trận trọng số của một tầng tuyến tính thông qua đầu vào và gradient đầu ra của tầng đó. Hãy dùng biểu thức này để giải thích vì sao hai biên dạng theo chiều sâu lại khác nhau, và cho biết nên giám sát họ nào để phát hiện tín hiệu truyền ngược đang bùng nổ.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:5da3ef2e-->
1. [code] **Ngân sách phương sai phần dư.** Gọi $\mathbf{x}_k$, $\mathbf{b}_k$ và $\mathbf{h}_k$ lần lượt là đầu vào, đầu ra phần thân và đầu ra của khối $k$, với mỗi phương sai được tính trên toàn bộ phần tử. Hãy thu thập đầu ra của mọi tầng và đầu ra của mọi phần thân từ một lời gọi `nnx.capture` với `method_outputs=nnx.Intermediate`. Đầu vào của khối $k$ chính là đầu ra của tầng ngay trước nó. Độ lệch chuẩn trong bảng ở :numref:`subsec_activation_stats` tăng lên vì mỗi khối cộng đầu ra phần thân của nó vào luồng chính. Hãy đo mức độ sát sao của đẳng thức

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   trên từng khối, và nêu tên số hạng mà phương trình này đã lược bỏ.

<!--en:58d803dc-->
2. [code] **Hạt giống và nạp dữ liệu.** ● Hãy mô phỏng đường ống đầu vào gồm bốn worker bằng Python thuần: chia tập dữ liệu 64 mẫu với 20 đặc trưng thành bốn mảnh, mỗi worker một mảnh, và cho mỗi worker cộng nhiễu Gauss vào các mẫu của mình bằng `jax.random.normal`.
    1. Hãy dẫn xuất các khóa nhiễu bằng cách tách một khóa cơ sở thành các khóa riêng cho từng worker qua `jax.random.split(key, 4)` rồi gộp chỉ số epoch vào từng khóa bằng `jax.random.fold_in`. Hãy kiểm chứng rằng hai lần chạy từ cùng khóa cơ sở sinh ra nhiễu giống hệt nhau. Sau đó hãy giảm số worker xuống còn hai và kiểm tra xem mỗi mẫu có còn nhận cùng nhiễu như trước hay không.
    1. Thay vào đó, hãy dẫn xuất khóa của từng mẫu bằng cách gộp chỉ số epoch vào khóa cơ sở rồi gộp tiếp chỉ số của mẫu. Hãy lặp lại cả hai phép kiểm tra trên và giải thích cách dẫn xuất nào giúp nhiễu của mỗi mẫu độc lập với cách phân bổ mẫu cho các worker.

<!--en:e3708223-3-->
3. [code] **Bộ giám sát phân kỳ.** ● Hãy biến phép kiểm tra tính hữu hạn trong :numref:`subsec_nan_finder` thành bộ giám sát huấn luyện theo từng bước. Hãy dựng lại `net` và huấn luyện bằng SGD với tốc độ học bằng 1 trên sai số bình phương trung bình giữa đầu ra của mạng và các mục tiêu phân phối chuẩn tắc, sử dụng một batch cố định gồm 256 đầu vào phân phối chuẩn tắc. Hãy báo cáo bước đầu tiên mà đầu ra của một tầng trở nên không hữu hạn cùng tầng đầu tiên như vậy theo chiều sâu. Hãy kiểm tra cả giá trị mất mát ở mọi bước và cho biết liệu mất mát có trở nên không hữu hạn trước bất kỳ đầu ra tầng nào hay không.

<!--en:3864c825-->
4. [code] **Chuẩn gradient.** ● Hãy dựng lại `net`, nhân ma trận trọng số của mọi tầng tuyến tính bên trong các khối phần dư với 3, và dùng trung bình bình phương đầu ra trên một batch cố định làm hàm mất mát.
    1. Hãy tính chuẩn gradient đầu ra của mỗi khối như trong mục này, đồng thời tính chuẩn gradient tham số của mỗi khối từ cây mà `nnx.grad` trả về. Hãy vẽ đồ thị cả hai họ chuẩn này theo chiều sâu.
    1. Hãy biểu diễn gradient ma trận trọng số của một tầng tuyến tính thông qua đầu vào và gradient đầu ra của tầng đó. Hãy dùng biểu thức này để giải thích vì sao hai biên dạng theo chiều sâu lại khác nhau, và cho biết nên giám sát họ nào để phát hiện tín hiệu truyền ngược đang bùng nổ.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:62210101-->
[Thảo luận](https://d2l.discourse.group/t/36759)

<!--en:85e9f461-->
Tính tái lập, gỡ lỗi và kiểm tra mô hình<br>**hạt giống và khóa PRNG · worker nạp dữ liệu · phép nguyên tử GPU không kết hợp · hook truyền xuôi và truyền ngược**

<!--en:8be70322-->
::: {.slide title="Vì sao tính tái lập và kiểm tra mô hình luôn song hành"}

<!--en:bd549f17-->
[Tính hợp lệ khoa học so với săn lỗi]{.kicker}

<!--en:4f5024a3-->
- **Mức tăng độ chính xác 0.3 điểm là thật hay chỉ là nhiễu ngẫu nhiên?** Năm lần chạy của *chính cùng* kịch bản huấn luyện Fashion-MNIST chỉ khác hạt giống ngẫu nhiên đã trải rộng $1\text{--}4$ điểm phần trăm.

<!--en:fdc66a5a-->
- **Vì sao mất mát biến thành `NaN` ở bước 40 000?** Gỡ lỗi các sự cố ở giai đoạn muộn đòi hỏi tái hiện chính xác quỹ đạo huấn luyện và kiểm tra kích hoạt/gradient của từng tầng qua các hook không xâm lấn.

<!--en:004f2dfe-->
::: {.slide title="Tính ngẫu nhiên xâm nhập vào đường ống học sâu từ đâu"}

<!--en:26be0852-->
[Năm điểm xâm nhập ngẫu nhiên]{.kicker}

<!--en:0f1d1f3b-->
- **Ngẫu nhiên ở mô hình và tầng:** Khởi tạo trọng số ($\mathbf{W}_0$) và các mặt nạ ngẫu nhiên ở lượt truyền xuôi (dropout $\boldsymbol{\xi}_j$).

<!--en:cd7f5dd4-->
- **Ngẫu nhiên ở dữ liệu và worker:** Xáo trộn minibatch mỗi epoch, tăng cường dữ liệu ngẫu nhiên và các worker nạp dữ liệu đa tiến trình được phân nhánh (vốn nhân bản cùng một trạng thái RNG của NumPy trừ khi được đặt lại hạt giống cho từng worker).

<!--en:84402ff4-->
::: {.slide title="Đặt hạt giống giúp lặp lại quỹ đạo huấn luyện khớp từng bit" except="tensorflow"}

<!--en:82b483f9-->
[Hạt giống toàn cục so với khóa tường minh]{.kicker}

<!--en:3fce1fb4-->
Khi ta đặt hạt giống cho mọi PRNG mà vòng lặp chạm tới, hai lần chạy với `seed=0` sinh ra mất mát và trọng số giống hệt nhau đến tận bit cuối cùng:

<!--en:466a80ed-->
- **Lưu ý về phạm vi bao phủ:** Hạt giống của framework **không** đặt hạt giống cho `random` của Python hay `np.random` của NumPy – nếu tập dữ liệu dùng NumPy, hãy đặt hạt giống tường minh cho cả nó nữa.

<!--en:18e48e18-->
::: {.slide title="Đặt hạt giống giúp lặp lại quỹ đạo huấn luyện khớp từng bit" only="tensorflow"}

<!--en:82b483f9-2-->
[Hạt giống toàn cục so với khóa tường minh]{.kicker}

<!--en:3fce1fb4-2-->
Khi ta đặt hạt giống cho mọi PRNG mà vòng lặp chạm tới, hai lần chạy với `seed=0` sinh ra mất mát và trọng số giống hệt nhau đến tận bit cuối cùng:

<!--en:e7c619d6-->
- **Lưu ý về phạm vi bao phủ:** `tf.keras.utils.set_random_seed` đặt hạt giống cho cả `random` của Python, `np.random` của NumPy và TensorFlow cùng lúc; còn `tf.random.set_seed` đơn lẻ chỉ bao phủ TensorFlow.

<!--en:b5aa835d-->
::: {.slide title="Đối tượng sinh số riêng ngăn hiện tượng ràng buộc luồng"}

<!--en:f364e56d-->
[Cô lập các luồng ngẫu nhiên]{.kicker}

<!--en:6f3d7085-->
- Một **đối tượng sinh số** riêng (hoặc một khóa đã tách) giúp cô lập luồng ngẫu nhiên để việc thêm một lời gọi gỡ lỗi không bao giờ làm dịch chuyển trọng số hay các batch phía sau:

<!--en:58685406-->
::: {.slide title="Lỗi fork trên DataLoader đa worker" only="pytorch,mxnet"}

<!--en:b4aa8ff4-->
[Vì sao các worker được fork lại lặp lại cùng lượt rút ngẫu nhiên]{.kicker}

<!--en:7301e811-->
Khi một `DataLoader` tạo ra `num_workers=2` tiến trình qua lệnh `fork` của hệ điều hành, mỗi worker kế thừa một bản sao giống hệt của bất kỳ thuộc tính `np.random.default_rng()` nào trên tập dữ liệu:

<!--en:afbee469-->
- **Các batch giống hệt nhau giữa các worker (dòng 1):** Khi không đặt lại hạt giống cho từng worker, worker 0 và worker 1 sinh ra những con số "ngẫu nhiên" y hệt nhau, nên hai batch ở dòng đầu tiên trùng khít nhau.

<!--en:6c6a6905-->
- **Cách khắc phục (dòng 2):** Đặt lại hạt giống cho bộ sinh của mỗi worker bên trong `worker_init_fn` bằng `get_worker_info().seed` (hoặc đặt hạt giống theo chỉ số mẫu `[base_seed, i]`).

<!--en:28be3484-->
::: {.slide title="Xáo trộn tất định trong đường ống dữ liệu đa luồng" only="tensorflow"}

<!--en:09dc5457-->
[Đặt hạt giống cho đường ống tf.data]{.kicker}

<!--en:a3ebe9f9-->
- Trong TensorFlow, `tf.data` chạy các luồng worker song song bên trong một tiến trình duy nhất và nhận đối số `seed=` tường minh trên `.shuffle(buffer_size, seed=0)`:

<!--en:d5aafd68-->
::: {.slide title="Khóa PRNG tường minh loại bỏ trạng thái ẩn ở worker" only="jax"}

<!--en:a41ade9b-->
[Tính ngẫu nhiên như một giá trị thuần khiết]{.kicker}

<!--en:16ad29af-->
- **Khóa hàm không trạng thái:** Trong JAX, `jax.random.normal(key, shape)` là một hàm tất định thuần khiết theo `key`.

<!--en:e9d84f5c-->
- **Các luồng worker độc lập:** Tách khóa cơ sở qua `jax.random.split(base_key, num_workers)` hoặc `jax.random.fold_in(base_key, idx)` khiến việc vô tình nhân bản luồng ngẫu nhiên trở nên bất khả thi.

<!--en:a26ddd2f-->
::: {.slide title="Đo phương sai giữa các hạt giống qua năm lần chạy"}

<!--en:866c5107-->
[Tính tái lập thống kê]{.kicker}

<!--en:fa09763d-->
Huấn luyện hồi quy softmax trên Fashion-MNIST trong 3 epoch qua năm hạt giống (`0..4`) với mã nguồn và siêu tham số giống hệt nhau phơi bày phương sai tự nhiên của tối ưu hóa ngẫu nhiên:

<!--en:ace2554f-->
- **Đừng bao giờ tin độ chênh lệch từ một hạt giống đơn lẻ:** Độ chính xác kiểm định cuối cùng trải rộng $1\text{--}4$ điểm phần trăm giữa các hạt giống; hãy luôn báo cáo **trung bình $\pm$ độ lệch chuẩn** qua nhiều hạt giống.

<!--en:f97b51cf-->
::: {.slide title="Vì sao phép cộng dấu phẩy động không có tính kết hợp"}

<!--en:227aefdc-->
[Rắc rối từ số học dấu phẩy động]{.kicker}

<!--en:41b09298-->
- Vì mỗi phép cộng dấu phẩy động đều làm tròn về giá trị biểu diễn được gần nhất, nên $(a + b) + c \neq a + (b + c)$:

<!--en:195b0ccd-->
- **Hiện tượng nuốt số ở $10^8$:** Ở gần $10^8$, các số `float32` liền kề cách nhau $8.0$ đơn vị, nên $10^8 + (-10^8 + 1.0) = 0.0$ trong khi $(10^8 - 10^8) + 1.0 = 1.0$.

<!--en:e40de096-->
::: {.slide title="Thu gọn nguyên tử trên GPU và công tắc kernel tất định"}

<!--en:7bf655ce-->
[Vì sao các lần chạy GPU đã đặt hạt giống vẫn lệch nhau]{.kicker}

<!--en:81fab9ba-->
Trên GPU, hàng nghìn luồng tích lũy các tổng thành phần vào các thùng chứa dùng chung (trong `scatter_add`, `index_add_`, lượt truyền ngược của embedding và phép tích chập) qua **các phép cộng nguyên tử** ghi nhận theo bất kỳ thứ tự nào mà các luồng hoàn tất:

<!--en:e52aa650-->
- **Bật tính tất định từng bit trên GPU:** Bật các kernel tất định sẽ áp đặt một cây thu gọn cố định để các lần chạy GPU liên tiếp khớp nhau từng bit một.

<!--en:8664cc57-->
::: {.slide title="Tính tất định từng bit so với tính tái lập khoa học"}

<!--en:ce624784-->
[Phạm vi của khả năng lặp lại từng bit]{.kicker}

<!--en:51ff27ba-->
- **Tính tất định từng bit là công cụ gỡ lỗi cục bộ:** Đảm bảo các bit giống hệt nhau trên **cùng một máy, một kiến trúc GPU và một phiên bản thư viện** để khoanh vùng chính xác bước xuất hiện lỗi hoặc `NaN`.

<!--en:9e71e198-->
- **Tính tái lập khoa học mang bản chất thống kê:** Những cải tiến mô hình thực sự phải đứng vững qua nhiều hạt giống ngẫu nhiên ($N \ge 5$) và không bị đảo ngược bởi những thay đổi thứ tự cộng dấu phẩy động nhỏ giữa các phần cứng.

<!--en:c48b7b58-->
::: {.slide title="Kiểm tra mô hình không xâm lấn bằng hook thực thi"}

<!--en:e00a8fa3-->
[Quan sát các tầng từ bên ngoài]{.kicker}

<!--en:45516778-->
Khi gỡ lỗi một mạng sâu hoặc mô hình thư viện bên thứ ba bị khóa, việc sửa phương thức `forward` của mọi tầng để chèn lệnh `print` rất cồng kềnh. **Hook** bọc `__call__` quanh quá trình thực thi của từng mô-đun con ngay từ bên ngoài:

<!--en:471c5590-->
- **Đường ống bao quanh `forward`:** Gọi `net(X)` sẽ chạy các tiền hook đã đăng ký, thực thi `forward(X)`, rồi truyền `(module, inputs, output)` cho các hook truyền xuôi đã đăng ký.

<!--en:a372e4ec-->
::: {.slide title="Xây dựng chồng phần dư 8 khối để kiểm tra"}

<!--en:e829c7c5-->
[Chồng phần dư Xavier chưa co giãn]{.kicker}

<!--en:eb11f34b-->
- Ta khởi tạo một mạng MLP phần dư 8 khối ($20 \to 64 \to 8\text{ blocks of width } 64 \to 10$) với trọng số đều Xavier và hệ số điều chỉnh bằng không.

<!--en:5fa35b14-->
::: {.slide title="Chồng phần dư 8 khối trong mã nguồn"}

<!--en:e829c7c5-2-->
[Chồng phần dư Xavier chưa co giãn]{.kicker}

<!--en:3a3c44c9-->
::: {.slide title="Đo hồ sơ độ lệch chuẩn kích hoạt theo chiều sâu"}

<!--en:c53f9012-->
[Chẩn đoán bằng hook truyền xuôi]{.kicker}

<!--en:2bbaf4b9-->
Gắn một hook truyền xuôi vào mọi mô-đun cấp cao nhất sẽ thu được hồ sơ tăng trưởng kích hoạt qua toàn bộ 10 tầng chỉ trong một lượt truyền xuôi trên 256 đầu vào phân phối chuẩn tắc:

<!--en:db1b7ed0-->
- **Tăng đều qua các khối:** Độ lệch chuẩn đầu ra bắt đầu từ $\approx 0.7$ sau tầng đầu vào $20 \to 64$ và tăng đều lên $\approx 3.2\text{--}4.5$ sau khối phần dư thứ tám.

<!--en:02967725-->
- **Không chỉnh sửa mô hình:** Thu giữ các đầu ra trung gian từ bên ngoài giúp ghi nhận thang độ lớn đầu ra của từng khối một cách gọn gàng mà không chạm vào định nghĩa tầng.

<!--en:6f6cf73d-->
::: {.slide title="Vì sao khối phần dư Xavier tăng √1.5 ≈ 1.22 mỗi khối"}

<!--en:3d6d2933-->
[Kiểm chứng giải tích các số đo từ hook]{.kicker}

<!--en:cdfc798c-->
- **Vì sao phần thân đóng góp $\frac{1}{2}\text{Var}[\mathbf{x}_k]$:** Tầng Xavier $64 \to 64$ đầu tiên bảo toàn phương sai ($1\times$), ReLU cắt một nửa trung bình bình phương ($\frac{1}{2}\times$) và tầng Xavier thứ hai bảo toàn một nửa đó ($\frac{1}{2}\times$).

<!--en:8f638193-->
- **Khớp chính xác với kết quả từ hook:** Xuất phát từ $\approx 0.69$, nhân với $\sqrt{1.5} \approx 1.225$ qua 8 khối cho dự đoán $0.69 \times 1.5^4 \approx 3.5$.

<!--en:37f9a4f5-->
::: {.slide title="Hai nguyên tắc vàng để dùng hook không rò rỉ bộ nhớ" only="pytorch,mxnet"}

<!--en:895e3c36-->
[Ngăn rò rỉ bộ nhớ autograd]{.kicker}

<!--en:7b218dd3-->
1. **Luôn gọi `.detach()` trên các tensor được lưu (hoặc trích xuất số vô hướng qua `.item()`):** Nối trực tiếp một tensor kích hoạt đang sống `output` vào danh sách Python sẽ giữ lại toàn bộ đồ thị tính toán ngược trong bộ nhớ GPU qua các bước.

<!--en:1bc33552-->
2. **Luôn gỡ thẻ điều khiển hook khi hoàn tất (`h.remove()` / `h.detach()`):** Hủy đăng ký các hàm gọi lại bên trong khối `finally` để chúng không tồn lưu sang các lượt truyền xuôi về sau.

<!--en:050aae61-->
::: {.slide title="Chỉ đích danh tầng phát sinh NaN đầu tiên trong một lượt truyền xuôi"}

<!--en:fc2b1478-->
[Bẫy NaN tự động]{.kicker}

<!--en:79a88a35-->
Vì các hook truyền xuôi kích hoạt theo đúng trình tự thực thi, việc gắn phép kiểm tra tính hữu hạn (`isfinite(output).all()`) vào mọi tầng lá sẽ lập tức dừng và chỉ tên tầng đầu tiên phát ra `inf` hoặc `NaN`:

<!--en:b284d278-->
::: {.slide title="Giám sát chuẩn gradient truyền ngược theo chiều sâu"}

<!--en:a287f550-->
[Hook truyền ngược và dòng chảy gradient]{.kicker}

<!--en:1cf206ab-->
Kiểm tra chuẩn gradient tại đầu ra của mỗi khối phần dư trong quá trình lan truyền ngược phơi bày hình ảnh phản chiếu chính xác của sự tăng trưởng kích hoạt truyền xuôi:

<!--en:5e0d0375-->
- **Khuếch đại theo chiều ngược ($\times 1.2\text{--}1.4$ mỗi khối):** Vì lượt truyền ngược của mỗi khối phần dư cộng ma trận Jacobi của nhánh phụ trở lại vào kết nối tắt, chuẩn gradient đầu ra tăng $5\text{--}6\times$ khi đi ngược từ khối 8 về khối 1.

<!--en:0ee8c46f-->
::: {.slide title="Kiểm tra khái niệm: tính tất định, tăng trưởng phương sai và hook"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:50a73e0a-->
Hãy kiểm tra kỹ năng chẩn đoán của bạn qua ba câu hỏi sau:

<!--en:1daec1f8-->
1. Một kịch bản huấn luyện đặt hạt giống `0` cho PRNG của framework ngay ở đầu tệp. Bên trong `__getitem__` của tập dữ liệu, kịch bản cộng thêm nhiễu Gauss bằng `self.rng = np.random.default_rng()` được tạo trong `__init__`. Hai lần chạy đơn tiến trình có khớp nhau không? Chuyện gì xảy ra khi dùng 4 worker nạp dữ liệu với `fork`?

<!--en:bcceb214-->
2. Trong chồng phần dư khởi tạo bằng Xavier, độ lệch chuẩn kích hoạt tăng theo hệ số $\sqrt{1.5} \approx 1.225$ qua mỗi khối. Sau bao nhiêu khối $k$ thì độ lệch chuẩn kích hoạt vượt quá $100\times$ giá trị ngay sau tầng đầu vào?

<!--en:86d9f588-->
3. Chuyện gì xảy ra với bộ nhớ GPU trong lúc huấn luyện nếu một hook truyền xuôi thực thi `history.append(output)` ở mọi bước mà không gọi `.detach()`?

<!--en:557b98b6-->
**Đáp án:**

<!--en:9de27530-->
1. **Các lần chạy đơn tiến trình khác nhau** vì `np.random.default_rng()` lấy nguồn entropy mới từ hệ điều hành, bỏ qua hạt giống của framework. **Với 4 worker được phân nhánh, cả 4 đều kế thừa bản sao y hệt** của `self.rng` và áp dụng cùng một nhiễu giống hệt nhau.

<!--en:b49f938b-->
2. **$1.5^{k/2} \ge 100 \implies k \ge \frac{2 \ln 100}{\ln 1.5} \approx 22.7$ (23 khối).**

<!--en:ac6ecb24-->
3. **Sập do tràn bộ nhớ (OOM):** Mỗi `output` giữ toàn bộ đồ thị autograd và các kích hoạt trung gian của nó sống mãi trong `history`.

<!--en:777330a2-->
::: {.slide title="Tóm tắt: tính tái lập, gỡ lỗi và kiểm tra mô hình"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:27af68a7-->
- **Đặt hạt giống PRNG và thống kê:** Đặt hạt giống cho framework, NumPy, `random` của Python và các worker nạp dữ liệu; báo cáo trung bình $\pm$ độ lệch chuẩn qua $N \ge 5$ hạt giống.

<!--en:84835d37-->
- **Tính tất định từng bit:** Bật các kernel GPU tất định để thay các phép cộng nguyên tử song song không kết hợp bằng các phép thu gọn có thứ tự cố định trong lúc khoanh vùng lỗi.

<!--en:3ea0da55-->
- **Hook thực thi:** Thu giữ kích hoạt truyền xuôi và gradient truyền ngược từ bên ngoài (tách các tensor được lưu và gỡ thẻ điều khiển khi xong) để đo thang độ lớn và bẫy tầng phát sinh `NaN` đầu tiên.
