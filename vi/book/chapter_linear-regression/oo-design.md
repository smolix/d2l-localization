<!--en:8386c2f6-->
# Thiết kế hướng đối tượng cho việc lập trình

<!--en:0b062db3-->
Trong :numref:`sec_linear_scratch`, chúng ta đã lập trình hồi quy tuyến tính từ các tensor thô và huấn luyện nó bằng một hàm `train` độc lập dài mười hai dòng kết nối trực tiếp với đúng một mô hình và một tập dữ liệu. Khi tiến sang perceptron đa tầng, mạng tích chập, mạng hồi tiếp và Transformer, việc viết đi viết lại bộ nạp dữ liệu, vòng lặp epoch, bộ tính trung bình thước đo và đồ thị trực tiếp ở mỗi mục sẽ chôn vùi các ý tưởng mới bên dưới lớp mã khung lặp lại nhàm chán.

<!--en:5bbb8438-->
Để giữ trọn sự tập trung vào việc xây dựng mô hình mà vẫn bảo đảm từng dòng trong bộ khung huấn luyện đều minh bạch và dễ sửa đổi, ta tổ chức thư viện `d2l` xoay quanh ba trừu tượng hóa hướng đối tượng gọn sạch (:numref:`fig_oo_design`), lấy cảm hứng từ các framework như PyTorch Lightning :cite:`Falcon.ea.2019`:

<!--en:2af4f292-->
1. **`Module` (mô hình):** Lưu giữ các tham số khả huấn luyện, định nghĩa lượt truyền xuôi `forward`, tính hàm mất mát `loss`, quy định `training_step` cùng `validation_step` và trả về bộ tối ưu hóa thông qua `configure_optimizers`.

<!--en:c0ea323f-->
2. **`DataModule` (dữ liệu):** Đóng gói việc tải tập dữ liệu, tiền xử lý và chia tập, cung cấp các bộ lặp `train_dataloader()` và `val_dataloader()`.

<!--en:7565dc6c-->
3. **`Trainer` (vòng lặp huấn luyện):** Kết nối bất kỳ `Module` nào với bất kỳ `DataModule` nào, điều phối các lượt duyệt minibatch huấn luyện và kiểm định qua từng epoch, tính trung bình các thước đo trên các batch và vẽ trực tiếp đường cong học trên `ProgressBoard`.

<!--en:d9bad7a4-->
![Ba lớp cốt lõi của bộ khung huấn luyện `d2l`: `DataModule` cung cấp các minibatch huấn luyện và kiểm định, `Module` định nghĩa mô hình, hàm mất mát cùng bộ tối ưu hóa, còn `Trainer` điều phối các vòng lặp huấn luyện và kiểm định.](../img/mdl-linreg-oo-classes.svg)

<!--en:e0ac1db6-->
## Tiện ích

<!--en:9605999e-->
Trước khi xây dựng ba lớp cốt lõi, ta giới thiệu hai tiện ích Python nhỏ giúp các định nghĩa trong notebook luôn dễ đọc và khép kín:

<!--en:1896af79-->
1. **`@add_to_class(Class)`:** Trong sách giáo trình hay trong một notebook, việc trình bày một lớp dài 60 dòng trong một khối mã khổng lồ duy nhất khiến việc giải thích từng phương thức ngay khi nó xuất hiện trở nên rất khó khăn. Bộ trang trí `@add_to_class(Class)` cho phép ta định nghĩa khung sườn của lớp trước rồi gắn dần các phương thức mới vào lớp đó ở những ô mã tiếp theo.

<!--en:96adce25-->
2. **`HyperParameters` (`save_hyperparameters()`):** Viết `self.a = a; self.b = b; ...` ở đầu mỗi phương thức `__init__` thuần túy chỉ là mã rập khuôn. Kế thừa từ `HyperParameters` và gọi `self.save_hyperparameters()` sẽ kiểm tra khung ngăn xếp của lời gọi và tự động gán mọi đối số của `__init__` (trừ những đối số liệt kê trong `ignore`) thành thuộc tính trên `self`.

<!--en:e994fee1-->
Ta hãy thử nghiệm tiện ích đầu tiên trên một lớp minh họa `A` cùng một đối tượng `a` đã được khởi tạo sẵn:

<!--en:edd11414-->
Bây giờ ta gắn thêm phương thức mới `do` ở một ô mã riêng. Vì Python phân giải phương thức trên lớp tại thời điểm gọi, thực thể `a` sẵn có lập tức gọi được `do`:

<!--en:54bd4e3f-->
Tiện ích thứ hai giúp loại bỏ mã rập khuôn trong hàm khởi tạo – nơi nếu không dùng sẽ đầy ắp các phép gán lặp đi lặp lại như `self.lr = lr` và `self.batch_size = batch_size`. Vì hầu hết đối số hàm khởi tạo trong học sâu đều là siêu tham số, ta kế thừa từ `d2l.HyperParameters` rồi gọi `self.save_hyperparameters()` để tự động gắn mọi đối số khởi tạo (trừ những tên nằm trong `ignore`) thành thuộc tính trên `self`. Ở bên dưới, tiện ích này tra cứu khung ngăn xếp của lời gọi thông qua mô-đun `inspect` của Python; mã lập trình chi tiết nằm ở :numref:`sec_utils`.

<!--en:a7b9d20c-->
Mọi lớp ta xây dựng trong đoạn còn lại của mục này đều kế thừa từ `HyperParameters`.

<!--en:0281e568-->
## Mô hình

<!--en:ce374478-->
Lớp `Module` là lớp cơ sở cho mọi mô hình mà chúng ta lập trình. Lớp này kế thừa đồng thời từ lớp chứa mạng nơ-ron gốc của từng framework và từ `d2l.HyperParameters`. Theo mặc định:

<!--en:7667c9ac-->
- Gọi `model(X)` sẽ thực thi `model.forward(X)`.

<!--en:8a22a3a6-->
- `training_step(batch)` đưa các đặc trưng `batch[:-1]` đi qua mô hình, đối chiếu dự đoán với nhãn `batch[-1]` và trả về mất mát trung bình của minibatch (các mô hình về sau có thể trả về một từ điển thước đo có chứa khóa `'loss'`).

<!--en:e03db1cb-->
- `validation_step(batch)` tính cùng hàm mất mát đó trên một minibatch dữ liệu kiểm định (và sang :numref:`sec_softmax_scratch`, lớp `Classifier` sẽ ghi đè `validation_step` để báo cáo cả `'loss'` lẫn `'acc'`).

<!--en:29615dca-->
- Hàm trợ giúp `as_metrics` chuẩn hóa mọi giá trị trả về dạng số vô hướng đơn lẻ hay từ điển về chung một từ điển thước đo để `Trainer` ghi nhận thống nhất mọi đại lượng có đặt tên.

<!--en:9d0d26c2-->
Trong MXNet, lớp chứa gốc là `nn.Block`.

<!--en:e5df3e7f-->
Trong PyTorch, lớp chứa gốc là `nn.Module`.

<!--en:81762897-->
Trong TensorFlow, lớp chứa gốc là `tf.keras.Model`.

<!--en:1ef8561b-->
Trong JAX, lớp chứa gốc là `nnx.Module` của Flax.

<!--en:1646ff34-->
Theo quy ước, mỗi minibatch là một bộ tuple mà phần tử cuối cùng là tensor nhãn còn các phần tử đứng trước là đầu vào của mô hình. Cả `training_step` lẫn `validation_step` đều mở gói `*batch[:-1]` truyền vào `self(...)`, tính mất mát so với `batch[-1]` rồi đơn thuần *trả về* kết quả – hoàn toàn không tự in ấn, vẽ đồ thị hay ghi nhật ký. Giữ cho mô hình tách biệt hẳn khỏi bộ huấn luyện là một chủ đích thiết kế rõ ràng: nhờ vậy bất kỳ vòng lặp tùy chỉnh nào cũng có thể huấn luyện hoặc đánh giá một `Module` mà không vướng hiệu ứng phụ ẩn.

<!--en:1973420a-->
Trong chương này, mỗi bước trả về một số vô hướng duy nhất là mất mát trung bình trên minibatch. Bắt đầu từ :numref:`sec_softmax_scratch`, các bước có thể trả về một từ điển ánh xạ tên thước đo sang giá trị trung bình trên minibatch (luôn bao gồm `'loss'`, song hành cùng những đại lượng như `'acc'`). Hàm trợ giúp gọn nhẹ `as_metrics` chuẩn hóa một giá trị mất mát vô hướng trần thành `{'loss': out}` để bộ huấn luyện xử lý đồng nhất cả hai trường hợp.

<!--en:af9c78fb-->
### Hồi quy tuyến tính dưới dạng một Module

<!--en:8be254f5-->
Để thấy cách `Module` vận hành thực tế trước khi chuyển sang dùng các tầng tích hợp sẵn của framework, ta hãy gói các tham số hồi quy tuyến tính tự viết $(\mathbf{w}, b)$, lượt truyền xuôi, hàm mất mát bình phương và bộ cập nhật `SGD` tự viết vào trong lớp `LinearRegressionScratch(d2l.Module)`:

<!--en:cda42036-->
Tiếp theo, ta gắn `forward` và `loss` – giống hệt hai hàm `linreg` và `squared_loss` từ :numref:`sec_linear_scratch`, chỉ khác là đọc trực tiếp `self.w` và `self.b` từ thực thể mô hình.

<!--en:a6686047-->
Kế tiếp, ta gói quy tắc cập nhật SGD theo minibatch tự viết vào một lớp tái sử dụng `SGD(d2l.HyperParameters)` và trả nó về từ `LinearRegressionScratch.configure_optimizers`:

<!--en:d89ef5f2-->
Cuối cùng, `configure_optimizers` kết nối mô hình với bộ tối ưu hóa `SGD` vừa tạo:

<!--en:69e3dc6d-->
Ta truyền cho `SGD` các mảng nền bên dưới thu được qua `.data()`, nơi thuộc tính `.grad` nhận giá trị gradient trong quá trình lan truyền ngược.

<!--en:864d49c6-->
## Dữ liệu

<!--en:44c6f214-->
Lớp cơ sở `DataModule` là đối trọng của `Module` dành cho các tập dữ liệu. Mỗi lớp con tập dữ liệu cụ thể sẽ lập trình `train_dataloader()` và `val_dataloader()` (thường ủy quyền cả hai cho `get_dataloader(train=True/False)`):

<!--en:618e6ee5-->
Ta hãy đóng gói bộ sinh dữ liệu hồi quy tổng hợp từ :numref:`sec_synthetic-regression-data` thành lớp `SyntheticRegressionData(d2l.DataModule)`. Lớp này sinh trước `num_train + num_val` mẫu (mặc định gồm 1000 mẫu huấn luyện và 1000 mẫu kiểm định) để `Trainer` có thể theo dõi đồng thời mất mát huấn luyện và mất mát kiểm định tách riêng sau mỗi epoch:

<!--en:0bf27647-->
### Bộ nạp cho từng epoch

<!--en:1be1b249-->
Bên trong `get_dataloader`, ta cần một đối tượng có thể lặp qua một lần trong mỗi epoch – tự động xáo trộn lại tập huấn luyện vào đầu mỗi epoch trong khi vẫn đọc tập kiểm định theo thứ tự tất định. Phương thức `get_tensorloader` dựng đối tượng đó từ các tensor của từng tập chia.

<!--en:906a7b29-->
Ta tự lập trình đối tượng này từ đầu dưới dạng lớp `ArrayLoader`, bọc lại logic hoán vị chỉ số và cắt lát từng đoạn từ :numref:`sec_linear_scratch`:

<!--en:3f5404da-->
`TensorDataset` gióng hàng các tensor dọc theo trục mẫu đầu tiên, còn `DataLoader` cắt chúng thành từng minibatch và tự động xáo trộn lại ở mỗi lượt duyệt bất cứ khi nào `shuffle=True`.

<!--en:f3d180ce-->
`from_tensor_slices` ghép cặp các mẫu giữa các tensor, `shuffle` lấy mẫu từ bộ đệm (dùng toàn bộ kích thước tập chia để xáo trộn đều khi huấn luyện và dùng `1` để giữ nguyên thứ tự khi kiểm định), còn `batch` gom chúng thành các minibatch.

<!--en:8a44c864-->
`get_tensorloader` cắt lát tập chia được yêu cầu rồi bọc các tensor vào trong một `ArrayLoader`.

<!--en:0c2236b3-->
`get_tensorloader` cắt lát tập chia được yêu cầu rồi bọc các tensor vào trong một `ArrayLoader` (khác với `DataLoader` của Gluon vốn lắp ghép minibatch theo từng mẫu lẻ, `ArrayLoader` trích xuất nguyên cả batch chỉ bằng một phép cắt lát vector hóa trên mỗi tensor).

<!--en:2fb4a44d-->
Giờ đây `SyntheticRegressionData.get_dataloader` chỉ còn vỏn vẹn hai dòng – cắt lát tập huấn luyện hoặc tập kiểm định rồi ủy quyền cho `get_tensorloader`:

<!--en:0e6b5e14-->
Ta hãy khởi tạo tập dữ liệu tổng hợp và lặp lại bài kiểm tra duyệt hai lượt từng làm hàm sinh thuần túy trước kia vấp lỗi:

<!--en:6b833440-->
Lần này, cả hai lượt duyệt đều trả về đủ $32$ minibatch (kết thúc bằng phần dư $8$ mẫu), và mỗi lượt duyệt đều bắt đầu theo một thứ tự ngẫu nhiên mới. Tiện lợi hơn nữa, ta có thể truy vấn trực tiếp `len(loader)` mà không cần duyệt qua tập dữ liệu:

<!--en:4723154f-->
## Huấn luyện

<!--en:0148ef68-->
### Vòng lặp huấn luyện và lịch sử theo dõi

<!--en:f912df6a-->
Bây giờ ta xây dựng `Trainer`, bộ máy kết nối một `Module` với một `DataModule`. Lời gọi `trainer.fit(model, data)` chuẩn bị các bộ nạp dữ liệu, gắn mô hình cùng bộ tối ưu hóa của nó và chạy `max_epochs` lượt duyệt. Trong mỗi epoch, `fit_epoch` quét qua các minibatch huấn luyện (cập nhật tham số và tính trung bình thước đo huấn luyện), sau đó gọi `validate` trên các minibatch kiểm định, ghi lại trung bình epoch vào `self.history` và cập nhật đồ thị trực tiếp `ProgressBoard`:

<!--en:7bbf9706-->
Để hỗ trợ các bộ lập lịch tốc độ học trong :numref:`sec_scheduler`, `prepare_optimizer` cũng mở gói bộ tuple tùy chọn `(optimizer, scheduler)` khi được trả về từ `configure_optimizers`.

<!--en:ff8d32c8-->
`prepare_model` tạo hai góc nhìn chia sẻ chung tham số của mô hình – một cho huấn luyện và một cho đánh giá – để những tầng như dropout và chuẩn hóa theo batch hoạt động đúng ở từng chế độ. `prepare_optimizer` bọc phép biến đổi gradient Optax trong `nnx.Optimizer`, lưu đệm cấu trúc biến đổi để các lần khớp lặp lại tái sử dụng được hạt nhân JIT đã biên dịch.

<!--en:14782a83-->
Phương thức `fit(model, data)` lập trình cùng vòng lặp ngoài như hàm `train` của :numref:`sec_linear_scratch`. Sau khi chạy ba bước thiết lập, nó lặp qua `max_epochs` epoch: ở mỗi epoch, `fit_epoch()` quét qua bộ nạp huấn luyện và trả về các thước đo huấn luyện trung bình, `validate()` đánh giá bộ nạp kiểm định (khi có mặt), còn `record()` ghi lại và vẽ đồ thị cho cả hai.

<!--en:31b6a56c-->
Lưu ý rằng `fit` lưu chỉ số epoch hiện hành trên `self.epoch` và không trả về giá trị trực tiếp – mọi đường cong đã ghi nhận đều nằm trong `trainer.history`, một từ điển chứa các danh sách đánh khóa theo tập chia và tên thước đo (`'train_loss'`, `'val_loss'` và về sau có thêm `'val_acc'`). Nhờ đó `trainer.history['val_loss'][-1]` truy xuất ngay giá trị mất mát kiểm định cuối cùng. Việc sắp xếp `'loss'` lên đầu giúp màu sắc các đường cong trên bảng tiến độ luôn nhất quán giữa các mô hình.

<!--en:05d75079-->
Hai đường cong không được vẽ tại cùng một hoành độ, và :numref:`fig_oo_epoch_timeline` giải thích lý do. Mất mát huấn luyện của epoch $e$ là trung bình trên toàn bộ các bước minibatch thuộc epoch đó, mỗi bước được tính tại một bộ tham số khác nhau, nên `fit` vẽ điểm này ở chính giữa epoch tại $e + \frac{1}{2}$. Ngược lại, mất mát kiểm định được tính một lần với bộ tham số khi kết thúc epoch nên được vẽ tại $e + 1$.

<!--en:632290d1-->
![Một epoch trên bảng tiến độ. Mất mát của từng minibatch riêng lẻ (màu xám) giảm dần khi tham số cải thiện; trung bình của chúng là mất mát huấn luyện, được vẽ tại $e + \frac{1}{2}$. Mất mát kiểm định được tính bằng bộ tham số ở cuối epoch và được vẽ tại $e + 1$.](../img/mdl-linreg-epoch-timeline.svg)

<!--en:2c64989a-->
### Trung bình trên mỗi epoch

<!--en:28577fae-->
Vì minibatch cuối cùng của một epoch thường nhỏ hơn `batch_size` (chẳng hạn $1{,}000 = 31 \times 32 + 8$), phép lấy trung bình không trọng số của các mất mát trung bình từng batch sẽ trao cho 8 mẫu ở batch cuối lá phiếu ngang bằng với 32 mẫu ở mỗi batch đứng trước. Lớp trợ giúp `Averager` của chúng ta cộng dồn thước đo của từng batch có nhân trọng số theo kích thước batch `n`, nên `avg.mean()` luôn trả về trung bình chính xác theo từng mẫu trên toàn bộ tập chia:

<!--en:b55ca022-->
### Lượt huấn luyện và lượt kiểm định

<!--en:58703ff3-->
Tiếp theo, `validate` và `fit_epoch` thực thi vòng lặp kiểm định và huấn luyện theo từng batch trên cả bốn framework (kèm tùy chọn gọt gradient `gradient_clip_val` sẵn sàng cho các mạng hồi tiếp trong :numref:`chap_rnn`):

<!--en:b1645821-->
Vì chính bộ huấn luyện này sẽ vận hành mọi mô hình xuyên suốt phần còn lại của cuốn sách, mã nguồn của nó dài hơn đôi chút so với mức tối thiểu mà hồi quy tuyến tính thuần túy cần – tuy vậy, lõi thuật toán bên trong vẫn đúng là chu trình SGD bốn bước của :numref:`fig_linreg_sgd_cycle` (truyền xuôi, tính mất mát, truyền ngược và cập nhật tham số), kèm thêm vài điểm móc dự phòng cho những chương sau hiện chưa kích hoạt tại đây.

<!--en:d6deb0fb-->
Hai khối lệnh `if` là các điểm móc dành cho gọt gradient và bộ lập lịch tốc độ học. Gọi `.detach()` trước khi đưa thước đo vào `Averager` giúp ngăn tổng mất mát tích lũy giữ lại đồ thị tính toán của mọi minibatch trong bộ nhớ, còn `model.train()`/`model.eval()` chuyển đổi trạng thái cho những tầng như dropout và chuẩn hóa theo batch khi ta giới thiệu chúng về sau.

<!--en:d3592d43-->
`self.optim.step(1)` truyền kích thước batch bằng `1` vì hàm mất mát của ta vốn đã là trung bình trên minibatch. Việc gọi `wait_to_read()` trên mất mát của batch trước giữ cho Python chỉ chạy trước nhân thực thi bất đồng bộ của MXNet tối đa một minibatch, giúp chặn dung lượng bộ nhớ tiêu thụ.

<!--en:afdeaf52-->
Vì việc thực thi tuần tự từng phép toán TensorFlow ở chế độ tức thời từ Python gây chi phí điều phối lớn, bản ghi đè `prepare_model` này chạy trước một lượt truyền xuôi giả (để Keras khởi tạo thực toàn bộ biến của các tầng) rồi bọc `train_step` cùng `val_step` bằng `tf.function` nhằm biên dịch chúng thành các đồ thị gộp tốc độ cao.

<!--en:28744b54-->
Trang trí `_trainer_train_step` và `_trainer_validation_step` bằng `@nnx.jit` giúp biên dịch lượt truyền xuôi, hàm mất mát, gradient và phép cập nhật bộ tối ưu hóa thành một phép tính XLA gộp duy nhất. Truyền `has_aux=True` cho phép `nnx.grad` lấy đạo hàm theo `out['loss']` đồng thời trả về trọn bộ từ điển thước đo đi kèm các gradient.

<!--en:7a93eb4e-->
### Bảng tiến độ trực quan

<!--en:66310bc6-->
Cuối cùng, `ProgressBoard` hiển thị trực tiếp các đường cong học theo từng epoch ngay trong lúc chạy notebook (và có thể tắt hiển thị qua `trainer.board.display = False` bất cứ khi nào cần chạy quét tham số ngầm):

<!--en:765b63c7-->
## Huấn luyện lại hồi quy tuyến tính

<!--en:cc6c6283-->
Ta hãy kiểm thử đầu cuối ba lớp `Module`, `DataModule` và `Trainer` vừa lắp ráp bằng cách huấn luyện `LinearRegressionScratch` trên `SyntheticRegressionData` trong 10 epoch rồi kiểm tra các tham số khôi phục được:

<!--en:577e31cd-->
Mất mát kiểm định vạch lại đúng quỹ đạo như trong :numref:`sec_linear_scratch`, lao xuống khoảng $7\times$ mỗi epoch cho tới khi chạm sàn nhiễu gần $5 \times 10^{-5}$, với đường huấn luyện nằm đè khít ngay phía trên (chỉ với $3$ tham số cho $1{,}000$ mẫu, mô hình hầu như không thể học thuộc chút nhiễu nhãn nào). Ta hãy kiểm chứng bằng con số cụ thể giá trị mất mát kiểm định cuối cùng và sai số khôi phục tham số:

<!--en:592cd636-->
Cả mất mát huấn luyện lẫn mất mát kiểm định đều hạ trơn tru xuống sàn nhiễu $0.00005$, còn các tham số khôi phục được khớp với $(\mathbf{w}^*, b^*)$ trong phạm vi khoảng một phần nghìn, xác nhận rằng bộ khung hướng đối tượng tái tạo chính xác vòng lặp tự viết độc lập đồng thời giải phóng các chương sau khỏi mã rập khuôn. Sang :numref:`sec_linear_concise`, ta tiến thêm bước tiếp theo khi thay các tensor viết tay, mất mát bình phương và lớp `SGD` bằng các tầng, hàm mất mát và bộ tối ưu hóa tích hợp sẵn của từng framework.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:9fc407f6-->
Để giúp các chương sau tập trung vào mô hình hóa thay vì mã khung huấn luyện lặp đi lặp lại, thư viện `d2l` tách biệt mô hình (`Module`), tập dữ liệu (`DataModule`) và vòng lặp tối ưu hóa (`Trainer`), được hỗ trợ bởi `@add_to_class`, `HyperParameters`, `Averager` và `ProgressBoard`. `DataModule` trả về các bộ nạp đa epoch tự động xáo trộn lại mẫu huấn luyện ở mỗi lượt duyệt mà không bị cạn sau một epoch, trong khi `Averager` đánh trọng số thước đo của từng minibatch theo đúng số lượng mẫu để các batch cuối chưa đầy không bao giờ làm lệch trung bình cả epoch. Nhờ `Module` cung cấp giao ước giá trị trả về gọn sạch (`training_step`, `validation_step` và `configure_optimizers`), mọi mô hình – dù được dựng từ tensor thô như `LinearRegressionScratch` hay từ các tầng của framework – đều huấn luyện và kiểm định qua cùng một lời gọi `trainer.fit(model, data)`.

<!--en:2294243a-->
## Bài tập

<!--en:6a4b1d05-->
1. **Đọc hiểu đường cong huấn luyện.** Bộ huấn luyện vẽ mất mát huấn luyện trung bình của mỗi epoch tại điểm giữa epoch và vẽ mất mát kiểm định tại điểm cuối epoch.
    1. Ở giai đoạn đầu huấn luyện, đường cong huấn luyện thường nằm cao hơn đường cong kiểm định, mặc dù cả hai tập mẫu đều rút từ cùng một phân phối. Hãy giải thích nguyên nhân dựa vào cách tính hai giá trị trung bình này.
    1. Giả sử `fit` tính mất mát huấn luyện giống hệt cách tính mất mát kiểm định, tức sử dụng bộ tham số ở cuối mỗi epoch. Cách làm đó tốn thêm chi phí bao nhiêu cho mỗi epoch, và khoảng chênh giữa hai đường cong khi ấy đo đại lượng gì?

<!--en:624bce41-->
1. [code] **Dừng sớm.** Huấn luyện với số epoch cố định có thể dừng quá sớm hoặc quá muộn. Hãy viết một lớp con của `d2l.Trainer` mà phương thức `fit` tự động kết thúc huấn luyện ngay khi mất mát kiểm định không giảm trong `patience` epoch liên tiếp, chỉ ra quyết định dựa trên `self.history`. Hãy giải thích vì sao không cần chỉnh sửa bất kỳ lớp mô hình hay lớp tập dữ liệu nào. Kiểm thử bộ huấn luyện vừa viết trên dữ liệu hồi quy tổng hợp với `max_epochs` đặt lớn.

<!--en:2d23c93c-->
1. [code] **Định luật Planck.** ● Cùng cặp `Module` và `Trainer` đó có thể khớp bất kỳ mô hình nào có hàm mất mát khả vi chứ không riêng mô hình tuyến tính. Hãy dùng [định luật Planck](https://en.wikipedia.org/wiki/Planck%27s_law) để xác định nhiệt độ của một vật đen tuyệt đối từ các phép đo độ chói phổ của nó tại nhiều bước sóng khác nhau. Độ chói phổ được cho bởi

    $$B(\lambda, T) = \frac{2 hc^2}{\lambda^5} \cdot \left(\exp \frac{h c}{\lambda k T} - 1\right)^{-1},$$

    trong đó $\lambda$ là bước sóng, $T$ là nhiệt độ, $c$ là tốc độ ánh sáng, $h$ là hằng số Planck và $k$ là hằng số Boltzmann. Hãy sinh dữ liệu đo tại một nhiệt độ $T$ đã biết, sau đó viết một lớp con của `d2l.Module` có `forward` tính $B(\lambda, T)$ với $T$ là tham số duy nhất rồi khớp mô hình bằng `d2l.Trainer`. Hãy chọn hệ đơn vị sao cho cả $B$ lẫn $T$ đều có bậc độ lớn cỡ một trước khi khớp.

<!--en:5d2b6e53-->
1. **Minibatch cuối chưa đầy.** Với 1000 mẫu mỗi tập chia và `batch_size=32`, mỗi bộ nạp kết thúc một lượt duyệt bằng một minibatch chưa đầy gồm 8 mẫu. `ArrayLoader` sẽ loại bỏ batch này khi truyền `drop_last=True`. Bộ nạp huấn luyện xáo trộn lại mỗi epoch, còn bộ nạp kiểm định đọc theo thứ tự cố định. Với từng bộ nạp, hãy cho biết việc loại bỏ minibatch cuối chưa đầy sẽ bỏ sót những mẫu nào qua nhiều epoch, và quyết định xem việc loại bỏ đó chấp nhận được đối với bộ nạp nào.

<!--en:33781f8f-->
1. **Minibatch cuối chưa đầy.** Với 1000 mẫu mỗi tập chia và `batch_size=32`, mỗi bộ nạp kết thúc một lượt duyệt bằng một minibatch chưa đầy gồm 8 mẫu. `DataLoader` sẽ loại bỏ batch này khi truyền `drop_last=True`. Bộ nạp huấn luyện xáo trộn lại mỗi epoch, còn bộ nạp kiểm định đọc theo thứ tự cố định. Với từng bộ nạp, hãy cho biết việc loại bỏ minibatch cuối chưa đầy sẽ bỏ sót những mẫu nào qua nhiều epoch, và quyết định xem việc loại bỏ đó chấp nhận được đối với bộ nạp nào.

<!--en:cce5d52f-->
1. **Minibatch cuối chưa đầy.** Với 1000 mẫu mỗi tập chia và `batch_size=32`, mỗi bộ nạp kết thúc một lượt duyệt bằng một minibatch chưa đầy gồm 8 mẫu. `Dataset.batch` sẽ loại bỏ batch này khi truyền `drop_remainder=True`. Bộ nạp huấn luyện xáo trộn lại mỗi epoch, còn bộ nạp kiểm định đọc theo thứ tự cố định. Với từng bộ nạp, hãy cho biết việc loại bỏ minibatch cuối chưa đầy sẽ bỏ sót những mẫu nào qua nhiều epoch, và quyết định xem việc loại bỏ đó chấp nhận được đối với bộ nạp nào.

<!--en:4b4306cb-->
1. **Minibatch cuối chưa đầy.** Với 1000 mẫu mỗi tập chia và `batch_size=32`, mỗi bộ nạp kết thúc một lượt duyệt bằng một minibatch chưa đầy gồm 8 mẫu. `ArrayLoader` sẽ loại bỏ batch này khi truyền `drop_last=True`.
    1. Bộ nạp huấn luyện xáo trộn lại mỗi epoch, còn bộ nạp kiểm định đọc theo thứ tự cố định. Với từng bộ nạp, hãy cho biết việc loại bỏ minibatch cuối chưa đầy sẽ bỏ sót những mẫu nào qua nhiều epoch, và quyết định xem việc loại bỏ đó chấp nhận được đối với bộ nạp nào.
    1. Một bước đã biên dịch phải biên dịch lại một lần cho mỗi kích thước đầu vào mới xuất hiện. Hãy đếm số lần biên dịch của bước huấn luyện và bước kiểm định phát sinh do giữ lại minibatch cuối chưa đầy trong suốt mười epoch, rồi so sánh chi phí đó với hệ quả của việc bỏ đi 8 mẫu ở mỗi epoch.

<!--en:3a961683-->
1. [code] **Sinh dữ liệu tức thời.** Hãy viết một lớp con `DataModule` không lưu trữ $\mathbf{X}$ hay $\mathbf{y}$. Thay vào đó, bộ nạp huấn luyện của nó rút mới hoàn toàn từng minibatch từ quá trình sinh dữ liệu ngay tại thời điểm minibatch được yêu cầu.
    1. Một dòng minibatch sinh mới liên tục không có điểm kết thúc tự nhiên, trong khi `Trainer` chỉ kết thúc một epoch khi lượt duyệt qua bộ nạp huấn luyện dừng lại. Hãy chọn số lượng minibatch mà một epoch sinh ra, buộc mỗi lượt duyệt dừng tại đó và lập trình `len` trả về đúng con số ấy.
    1. Hãy quyết định xem bộ nạp kiểm định có nên sinh mẫu mới ở mỗi lượt duyệt hay không và lập trình lựa chọn của bạn. Hãy bảo vệ quyết định đó dựa trên mục đích sử dụng của mất mát kiểm định.

<!--en:5dc98cd0-->
[Thảo luận](https://d2l.discourse.group/t/6645)

<!--en:739cd97c-->
[Thảo luận](https://d2l.discourse.group/t/6646)

<!--en:44c2b62f-->
[Thảo luận](https://d2l.discourse.group/t/6647)

<!--en:08edde1e-->
[Thảo luận](https://d2l.discourse.group/t/17974)

<!--en:e5b5c54b-->
Thiết kế hướng đối tượng cho học sâu<br>
**Module · DataModule · Trainer · bộ nạp dữ liệu tái sử dụng · trung bình epoch có trọng số kích thước**

<!--en:24b7cb33-->
::: {.slide title="Vì sao cần tách rời mô hình, tập dữ liệu và vòng lặp huấn luyện?"}

<!--en:2159915a-->
[Động lực kiến trúc phần mềm]{.kicker}

<!--en:d6119c66-->
- **Phân tách mối quan tâm:** Tách mọi thử nghiệm thành `DataModule`, `Module` và `Trainer` giúp thay thế $N \times M$ vòng lặp trùng lặp bằng một bộ khung tái sử dụng duy nhất.

<!--en:95f8802d-->
::: {.slide title="Ba trừu tượng hóa cốt lõi của bộ khung d2l"}

<!--en:3031be70-->
[Trách nhiệm và giao diện của các lớp]{.kicker}

<!--en:0015a5f9-->
- **`DataModule` (dữ liệu):** Quản lý các mảng/tệp thô và chỉ số chia tập, cung cấp `train_dataloader()` cùng `val_dataloader()`.

<!--en:e7624856-->
- **`Module` (mô hình):** Quản lý các tham số khả huấn luyện và các tầng mạng, định nghĩa `forward(X)`, `loss(y_hat, y)`, `training_step(batch)` và `configure_optimizers()`.

<!--en:bef8dc3f-->
- **`Trainer` (vòng lặp huấn luyện):** Kết nối mọi `Module` với mọi `DataModule` qua `fit(model, data)`, điều phối `fit_epoch()`, `validate()` và `ProgressBoard`.

<!--en:382a5a0c-->
::: {.slide title="Tiện ích cho notebook: add_to_class và HyperParameters"}

<!--en:bc5c4d5b-->
[Mã nguồn minh bạch, dễ đọc]{.kicker}

<!--en:102beca0-->
- **Gắn dần phương thức và tự động gán thuộc tính:** `@add_to_class(Class)` gắn thêm phương thức qua từng ô notebook, còn `self.save_hyperparameters()` tự động gán các đối số của `__init__` lên `self`.

<!--en:6c275772-->
::: {.slide title="Giao ước của lớp cơ sở Module"}

<!--en:b212bab0-->
[Trừu tượng hóa mô hình]{.kicker}

<!--en:d7992e53-->
- **Truyền xuôi và mất mát (`forward`, `loss`):** Mặc định `forward(X)` ủy quyền cho `self.net(X)`; `loss(y_hat, y)` tính hàm mục tiêu vô hướng trên từng minibatch.

<!--en:33b56be3-->
- **Các móc bước lặp (`training_step`, `validation_step`):** Mở gói `*batch[:-1]` cùng `batch[-1]` và trả về mất mát vô hướng hoặc từ điển thước đo (chuẩn hóa qua `as_metrics`).

<!--en:e5f12b1c-->
- **Không phụ thuộc vào bộ huấn luyện:** Mô hình không bao giờ trực tiếp in ấn, vẽ đồ thị hay thay đổi trạng thái của bộ huấn luyện.

<!--en:100fd718-->
::: {.slide title="Đóng gói hồi quy tuyến tính tự viết vào một Module"}

<!--en:7bdb6108-->
[LinearRegressionScratch]{.kicker}

<!--en:24303e99-->
- **Đăng ký tham số:** Đăng ký các tensor thô làm tham số của mô-đun giúp framework tự động nhận diện chúng khi tính gradient và chuyển thiết bị.

<!--en:68c31b57-->
::: {.slide title="Đóng gói quy tắc cập nhật SGD tự viết thành bộ tối ưu hóa"}

<!--en:5f6c4845-->
[Giao diện bộ tối ưu hóa]{.kicker}

<!--en:7e42a01e-->
::: {.slide title="DataModule và bộ nạp dữ liệu tái sử dụng qua nhiều epoch"}

<!--en:02d2af58-->
[Trừu tượng hóa luồng dữ liệu]{.kicker}

<!--en:e65b50a9-->
- **Vì sao bộ nạp tái sử dụng vượt trội hàm sinh thuần:** Hàm sinh `yield` của Python bị cạn sau epoch 1, trong khi bộ nạp trả về từ `get_tensorloader` tạo bộ lặp xáo trộn mới ở mỗi epoch và hỗ trợ `len(loader)` trong thời gian $O(1)$.

<!--en:faca8514-->
::: {.slide title="Kiểm chứng việc xáo trộn lại qua nhiều epoch trên dữ liệu tổng hợp"}

<!--en:d02844cd-->
[Hành vi của bộ nạp]{.kicker}

<!--en:a3a581aa-->
Gọi `data.train_dataloader()` trả về một bộ nạp tái sử dụng sinh đủ $32$ minibatch (kết thúc bằng phần dư $8$ mẫu) ở mọi lượt duyệt, bắt đầu bằng một hoán vị ngẫu nhiên mới trong từng epoch:

<!--en:bcb854fa-->
::: {.slide title="Cạm bẫy: trung bình batch không trọng số làm lệch trung bình epoch"}

<!--en:c009d88e-->
[Trung bình epoch có trọng số kích thước]{.kicker}

<!--en:fdb261a1-->
- **Đánh trọng số chính xác theo số mẫu:** Vì $1{,}000 = 31 \times 32 + 8$, trung bình không trọng số thổi phồng trọng số của 8 mẫu cuối lên $4\times$; `Averager` nhân trọng số mỗi batch theo đúng cỡ batch $n_b$.

<!--en:edffc034-->
::: {.slide title="Vòng lặp ngoài của Trainer và lịch sử theo từng epoch"}

<!--en:1de2fa9e-->
[Điều phối chu trình huấn luyện]{.kicker}

<!--en:b7167d82-->
::: {.slide title="Vị trí hoành độ của điểm huấn luyện và điểm kiểm định"}

<!--en:1de2fa9e-2-->
[Điều phối chu trình huấn luyện]{.kicker}

<!--en:302be3c1-->
- **Tọa độ giữa epoch so với cuối epoch:** `fit_epoch()` lấy trung bình mất mát huấn luyện qua các bước cập nhật và vẽ tại $x = \text{epoch} + 0.5$, trong khi `validate()` đánh giá bộ trọng số cuối epoch tại $x = \text{epoch} + 1.0$.

<!--en:2f1fd1ab-->
::: {.slide title="Bên trong fit_epoch và validate: lõi bốn bước" only="pytorch"}

<!--en:8a0d2cde-->
[Thực thi trên từng minibatch]{.kicker}

<!--en:6af99427-->
- **Tách khỏi đồ thị:** Gọi `.detach()` trên các thước đo ghi nhận giúp giải phóng ngay đồ thị autograd của từng batch.

<!--en:3d542247-->
::: {.slide title="Bên trong fit_epoch và validate: lõi bốn bước" only="tensorflow"}

<!--en:8a0d2cde-2-->
[Thực thi trên từng minibatch]{.kicker}

<!--en:cb8e9d7a-->
- **Bước lặp biên dịch:** `train_step` ghi lượt truyền xuôi dưới `tf.GradientTape`, tính gradient và áp dụng cập nhật; `prepare_model` bọc hàm trong `tf.function` để toàn bộ bước lặp chạy như một đồ thị biên dịch duy nhất.

<!--en:631dc0d5-->
- **Vòng lặp ngoài gọn nhẹ:** `fit_epoch` chỉ cấp các minibatch cho bước đã biên dịch và cộng từng thước đo trả về vào `Averager` có trọng số kích thước.

<!--en:5df5e3b0-->
::: {.slide title="Bên trong fit_epoch và validate: lõi bốn bước" only="jax"}

<!--en:8a0d2cde-3-->
[Thực thi trên từng minibatch]{.kicker}

<!--en:84f6b25e-->
- **Bước lặp biên dịch:** `_trainer_train_step` tính mất mát cùng gradient bằng `nnx.grad(..., has_aux=True)` và cập nhật bộ tối ưu hóa, tất cả gói gọn trong một phép tính XLA biên dịch bằng `@nnx.jit`.

<!--en:631dc0d5-2-->
- **Vòng lặp ngoài gọn nhẹ:** `fit_epoch` chỉ cấp các minibatch cho bước đã biên dịch và cộng từng thước đo trả về vào `Averager` có trọng số kích thước.

<!--en:a9f2a183-->
::: {.slide title="Bên trong fit_epoch và validate: lõi bốn bước" only="mxnet"}

<!--en:8a0d2cde-4-->
[Thực thi trên từng minibatch]{.kicker}

<!--en:38b18b6b-->
- **Bốn bước trên mỗi minibatch:** `fit_epoch` ghi lượt truyền xuôi và mất mát dưới `autograd.record()`, gọi `backward()` và áp dụng `self.optim.step(1)` (do mất mát đã là trung bình trên minibatch).

<!--en:af558fee-->
- **Giới hạn độ trễ bất đồng bộ:** Chờ giá trị mất mát của batch trước (`wait_to_read()`) giữ cho Python chỉ đi trước nhân thực thi bất đồng bộ của MXNet tối đa một minibatch.

<!--en:fcf6b2de-->
::: {.slide title="Giao diện vẽ đồ thị trực tiếp ProgressBoard"}

<!--en:6db02ea3-->
[Trực quan hóa tiến độ huấn luyện]{.kicker}

<!--en:32e1a467-->
`ProgressBoard` vẽ lại trực tiếp tại chỗ các đường cong huấn luyện và kiểm định:

<!--en:93e741a1-->
::: {.slide title="ProgressBoard: tọa độ vẽ và chế độ chạy ẩn"}

<!--en:6db02ea3-2-->
[Trực quan hóa tiến độ huấn luyện]{.kicker}

<!--en:08aecc6d-->
- **Huấn luyện giữa epoch so với kiểm định cuối epoch:** Vẽ `'train_loss'` tại $x = \text{epoch} + 0.5$ và `'val_loss'` tại $x = \text{epoch} + 1.0$ giúp gióng hàng mỗi đường cong đúng với thời điểm trung bình mà bộ tham số của nó được đánh giá.

<!--en:7ed3a992-->
- **Chế độ không giao diện / quét tham số:** Đặt `trainer.board.display = False` tắt việc dựng hình nhưng vẫn ghi đầy đủ `trainer.history` phục vụ quét siêu tham số.

<!--en:fa6aa5b5-->
::: {.slide title="Kiểm thử đầu cuối: huấn luyện LinearRegressionScratch"}

<!--en:967cbd68-->
[Tái tạo kết quả chuẩn tự viết]{.kicker}

<!--en:d9af4fa1-->
`Trainer(max_epochs=10)` chạy trên `LinearRegressionScratch(2, lr=0.03)` tái tạo đúng tốc độ hội tụ $7\times$ mỗi epoch và khôi phục tham số trong khoảng sai số $10^{-3}$:

<!--en:800146c7-->
- **Đường huấn luyện và kiểm định trùng khít:** Chỉ với $3$ tham số trên $1{,}000$ mẫu, việc học thuộc lòng là bất khả thi nên mất mát kiểm định bám sát mất mát huấn luyện xuống tận sàn $\sigma^2/2 = 5 \times 10^{-5}$.

<!--en:02706483-->
- **Sẵn sàng cho bản lập trình súc tích:** Mục tiếp theo thay thế bằng các tầng, hàm mất mát và bộ tối ưu hóa tích hợp sẵn mà không hề chạm tới `SyntheticRegressionData` hay `Trainer`.

<!--en:e68e959b-->
::: {.slide title="Kiểm tra khái niệm: toán học của Averager, thời điểm vẽ và thiết kế"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:3ae10682-->
Hãy kiểm tra mức độ nắm vững bộ khung huấn luyện hướng đối tượng qua ba câu hỏi sau:

<!--en:9e3959c9-->
1. **Phép tính `Averager` có trọng số kích thước:** Trên $1{,}000$ mẫu kiểm định chia theo minibatch cỡ $32$ ($31$ batch cỡ $32$ và $1$ batch cỡ $8$), giả sử cả $31$ batch đầy đều có mất mát trung bình $0.010$ còn batch cuối gồm $8$ mẫu có mất mát trung bình $0.050$. `Averager` báo cáo trung bình epoch bằng bao nhiêu, và trung bình không trọng số của $32$ giá trị trung bình batch sẽ báo cáo bao nhiêu?

<!--en:fba5f9f5-->
2. **Vì sao mất mát huấn luyện nằm cao hơn mất mát kiểm định ở giai đoạn đầu:** Trong epoch 1, vì sao mất mát huấn luyện trên đồ thị thường nằm *cao hơn* mất mát kiểm định ngay cả khi cả hai tập chia được sinh từ cùng một phân phối?

<!--en:47c1a7fb-->
3. **Mở rộng đúng chỗ:** Bạn cần chỉnh sửa lớp và phương thức nào để (a) báo cáo thêm độ chính xác phân loại bên cạnh mất mát, (b) chuyển từ SGD sang Adam, hoặc (c) bổ sung dừng sớm khi mất mát kiểm định đi ngang?

<!--en:557b98b6-->
**Đáp án:**

<!--en:e6257a93-->
1. `Averager` báo cáo $(992 \times 0.010 + 8 \times 0.050) / 1000 = 0.01032$. Trung bình không trọng số giữa các batch báo cáo $(31 \times 0.010 + 1 \times 0.050) / 32 = 0.01125$ – đánh giá vọt lên $9\%$ vì $8$ mẫu nhiễu ở cuối nhận trọng số gấp $4\times$ giá trị thực.

<!--en:f59e697a-->
2. `fit_epoch()` lấy trung bình mất mát huấn luyện dọc theo diễn tiến của epoch (bắt đầu từ mức mất mát khởi tạo rất cao ở bước 1, vẽ tại $x = 0.5$), trong khi `validate()` đánh giá mô hình *sau khi* cả $32$ bước cập nhật gradient của epoch đó đã kéo giảm mất mát (vẽ tại $x = 1.0$).

<!--en:4b7f4aae-->
3. (a) Ghi đè `Module.validation_step` để trả về `{'loss': ..., 'acc': ...}`; (b) đổi `Module.configure_optimizers`; (c) kế thừa `Trainer.fit` một lần để kiểm tra `self.history['val_loss']` – không cần thay đổi bất kỳ lớp mô hình hay tập dữ liệu nào.

<!--en:ba43a2dd-->
::: {.slide title="Tóm tắt và các ý chính"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:81abff0c-->
| Lớp / tiện ích | Trách nhiệm cốt lõi | Cạm bẫy chính được ngăn chặn | Giao ước với phần còn lại của sách |

<!--en:40fdfbb0-->
| **`@add_to_class` và `HyperParameters`** | Gắn phương thức tăng dần; tự động gán `self.<arg>` | Loại bỏ các ô mã nguyên khối dài 60 dòng và mã khởi tạo rập khuôn | Được kế thừa bởi mọi `Module`, `DataModule` và `Trainer` |

<!--en:259780c9-->
| **`d2l.Module`** | Giữ tham số, `forward`, `loss`, `training_step`, bộ tối ưu | Giao ước trả về thuần khiết (`as_metrics`) tách mô hình khỏi việc ghi nhật ký | Lớp cơ sở cho toàn bộ mạng nơ-ron trong sách |

<!--en:6c57f313-->
| **`d2l.DataModule`** | Đóng gói các tập chia và trả về bộ nạp đa epoch tái sử dụng | Ngăn lỗi bộ sinh một lượt âm thầm cạn kiệt sau epoch 1 | Lớp cơ sở cho dữ liệu tổng hợp, dạng bảng, thị giác và chuỗi |

<!--en:1ab03b7c-->
| **`d2l.Averager`** | Tích lũy $\sum_b n_b \bar{L}_b / \sum_b n_b$ ngay trên thiết bị | Ngăn các minibatch cuối chưa đầy ($n_B < |\mathcal{B}|$) làm lệch trung bình epoch | Dùng bên trong `fit_epoch` và `validate` ở mọi tác vụ |

<!--en:e5735b51-->
| **`d2l.Trainer`** | Chạy vòng lặp epoch, ghi `history` và `ProgressBoard` | Ngăn các thước đo đã ghi giữ lại đồ thị gradient của từng batch | Khớp mọi `Module` với mọi `DataModule` qua `trainer.fit(model, data)` |
