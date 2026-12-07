<!--en:a74121a0-->
# GPU, thiết bị và bộ nhớ

<!--en:916eade1-->
Kể từ :numref:`sec_oo-design`, lớp `Trainer` của ta đã nhận đối số `num_gpus` rồi lịch sự phớt lờ nó. Với những mô hình nhỏ ở các chương trước thì điều đó chẳng mấy quan trọng, bởi huấn luyện trên CPU cũng hoàn tất chỉ trong vài giây. Tuy nhiên, một khi mô hình mở rộng quy mô, việc đặt thiết bị tạo ra sự khác biệt giữa vài giây và hàng giờ đồng hồ: một GPU máy trạm hiện đại nhân hai ma trận kích thước $4096 \times 4096$ trong chưa đầy 2 mili-giây, trong khi CPU cần từ một phần mười giây trở lên (như ta sẽ đo kiểm chuẩn trong :numref:`subsec_async_dispatch`). Tốc độ thô ấy đi kèm một ràng buộc phần cứng nghiêm ngặt: GPU sở hữu bộ nhớ chuyên dụng riêng (chẳng hạn 24 GB trên một card máy bàn), và mọi tensor mà nó thao tác đều bắt buộc phải cư trú tại đó.

<!--en:50553a47-->
Liệu mô hình mục tiêu có nhét vừa bộ nhớ hay không? Mô hình 8 tỷ tham số xuyên suốt của ta cần 16 GB cho trọng số ở định dạng bf16, dễ dàng nằm gọn khi suy luận. Thế nhưng, huấn luyện mô hình này bằng Adam ở định dạng fp32 đòi hỏi tới 128 GB trạng thái tĩnh (:numref:`sec_parameters`) trước cả khi lưu bất kỳ một giá trị kích hoạt nào, vượt xa mọi card đơn lẻ 24 GB hay 80 GB. Việc một mô hình có vừa thiết bị hay không, cũng như việc GPU luôn bận rộn tính toán hay bị nghẽn chờ dữ liệu, suy cho cùng đều quy về câu hỏi: từng tensor nằm ở đâu và tiêu tốn bao nhiêu byte.

<!--en:c5e4f454-->
Trong mục này, ta trả lời ba câu hỏi cốt lõi: cách đặt và sao chép tensor cùng mô hình qua lại giữa CPU và GPU; cách cơ chế thực thi bất đồng bộ trên GPU vận hành (cũng như cách đo kiểm chuẩn kernel GPU chính xác); và những thành phần nào thực sự lấp đầy bộ nhớ GPU trong lúc huấn luyện, bao gồm cách kỹ thuật *checkpoint kích hoạt* (activation checkpointing) đánh đổi thêm tính toán để tiết kiệm bộ nhớ ngoạn mục. Sau đó ta kết nối mọi thứ vào lớp `Trainer` nhận biết thiết bị được dùng xuyên suốt phần còn lại của cuốn sách. Nếu như :numref:`sec_parameters` và :numref:`sec_numerics` đã kiểm kê số byte trên mỗi tham số và mỗi con số, thì tại đây ta đặt những byte đó lên phần cứng thực tế (phần huấn luyện đa GPU được để dành tới :numref:`chap_performance`). Mọi ô mã lệnh đều tự động chuyển mượt mà về CPU nếu máy không có GPU, giúp xác nhận tính đúng đắn ngay cả khi các con số đo thời gian cần tới GPU.

<!--en:55d9abc9-->
## Thiết bị và đặt dữ liệu

<!--en:d81f641b-->
### Đối tượng thiết bị

<!--en:b6c53d98-->
Mỗi tensor cư trú trên một *thiết bị* cụ thể: hoặc CPU đi kèm RAM máy chủ, hoặc một GPU riêng lẻ đi kèm bộ nhớ tích hợp trên card của nó. Chạy lệnh `nvidia-smi` trong cửa sổ dòng lệnh sẽ liệt kê mọi GPU NVIDIA trên máy, dung lượng bộ nhớ tổng cộng và đang sử dụng, cùng các tiến trình đang hoạt động. Dù mỗi framework đặt tên thiết bị hơi khác nhau đôi chút, cả bốn đều tuân theo một nguyên tắc chi phối duy nhất: một phép toán chỉ thực thi trên một thiết bị, nên toàn bộ các toán hạng của nó phải nằm trên cùng thiết bị đó.

<!--en:fd176641-->
`npx.cpu()` và `npx.gpu(i)` ký hiệu CPU và GPU thứ $i$ (được gọi là `ctx` trước phiên bản MXNet 2.0).

<!--en:50ad4bdc-->
`torch.device('cpu')` và `torch.device(f'cuda:{i}')` ký hiệu CPU và GPU thứ $i$.

<!--en:7dd4df34-->
`tf.device('/CPU:0')` và `tf.device(f'/GPU:{i}')` tạo ra các phạm vi đặt thiết bị.

<!--en:3b6b0920-->
`jax.devices('cpu')[0]` và `jax.devices('gpu')[i]` trả về các định danh thiết bị phần cứng.

<!--en:908bf274-->
Ta gói thao tác tra cứu thiết bị vào ba hàm bổ trợ nhỏ để phần còn lại của cuốn sách nhập vào sử dụng: một hàm cho CPU, một hàm cho GPU thứ $i$ và một hàm đếm số GPU hiện có.

<!--en:9e7663db-->
Việc khởi tạo một đối tượng thiết bị luôn thành công; sự tồn tại thực tế của phần cứng chỉ được kiểm tra khi ta đặt một tensor lên thiết bị đó.

<!--en:ff4f3abe-->
Theo mặc định, TensorFlow sử dụng cơ chế *đặt mềm* (soft placement), âm thầm quay về CPU nếu phạm vi GPU được yêu cầu không tồn tại.

<!--en:88afa312-->
`jax.devices('gpu')` truy vấn trực tiếp phần cứng đang hoạt động ngay lập tức và phát sinh lỗi khi không tìm thấy GPU nào.

<!--en:359a59a9-->
Dựa trên `num_gpus`, ta định nghĩa hai hàm bổ trợ dự phòng chọn GPU khi có sẵn và quay về CPU trong trường hợp ngược lại, cho phép cùng một đoạn mã notebook chạy nguyên vẹn trên cả máy tính xách tay lẫn máy chủ GPU.

<!--en:a3d4d8c0-->
Các bộ tăng tốc khác, chẳng hạn GPU Apple Silicon (`mps`) và Google TPU, sử dụng định danh thiết bị riêng của chúng, nhưng mọi nguyên tắc đặt dữ liệu dưới đây đều áp dụng hoàn toàn tương tự. Xuyên suốt cuốn sách này, ta tập trung vào CPU và GPU CUDA.

<!--en:0502bb7b-->
### Mảng dữ liệu trên thiết bị

<!--en:7783326f-->
Mỗi tensor đều cho biết vị trí lưu trữ của nó thông qua thuộc tính `device`:

<!--en:c5512ceb-->
Các tensor MXNet mặc định nằm trên CPU trừ phi truyền đối số `device=`.

<!--en:011cba51-->
Các tensor PyTorch mặc định nằm trên CPU trừ phi truyền đối số `device=`.

<!--en:0197a876-->
Các tensor TensorFlow mặc định nằm trên GPU đầu tiên khi có GPU (hoặc có thể đặt tường minh thông qua `with tf.device(...):`).

<!--en:cfd40027-->
Các mảng JAX mặc định nằm trên GPU đầu tiên khi có GPU (hoặc có thể đặt tường minh thông qua `jax.device_put`).

<!--en:2b5ccf37-->
Cấp phát trực tiếp ngay trên thiết bị đích giúp tránh một lượt sao chép thừa từ CPU sang GPU. Dưới đây ta đặt `X` trên GPU thứ nhất và `Y` trên GPU thứ hai (quay về CPU nếu có ít hơn hai GPU) rồi thử cộng chúng lại:

<!--en:d9fba4f3-->
Phép cộng hai tensor nằm trên hai thiết bị khác nhau lập tức báo lỗi, ngăn chặn các lượt truyền dữ liệu chéo thiết bị ngoài ý muốn.

<!--en:fb299e23-->
Ở ngoài phạm vi thiết bị tường minh, TensorFlow âm thầm sao chép các toán hạng lệch thiết bị về thiết bị mặc định (trừ phi bật `tf.config.experimental.set_device_policy('explicit')`).

<!--en:64b4456c-->
### Sao chép giữa các thiết bị

<!--en:0e64e58e-->
Di chuyển tensor qua lại giữa các thiết bị chậm hơn rất nhiều so với tính toán trên chúng (:numref:`subsec_async_dispatch` sẽ đo khoảng cách này), nên việc âm thầm sao chép các toán hạng lệch thiết bị sẽ che giấu những lỗi hiệu năng nghiêm trọng. Thay vào đó, ta sao chép tường minh `X` sang thiết bị của `Y` (:numref:`fig_copyto`) trước khi cộng chúng.

<!--en:10c2249b-->
![X nằm trên GPU 0 còn Y nằm trên GPU 1. Bản sao Z của X trên GPU 1 (nét đứt) giúp phép cộng Y + Z chạy hoàn toàn trên GPU 1.](../img/bg-copyto.svg)

<!--en:0d398bd5-->
Lúc này phép cộng thực thi thành công và đặt kết quả ngay trên GPU thứ hai cùng chỗ với hai toán hạng. Quy tắc thực hành rất đơn giản: chỉ truyền dữ liệu một lần tại ranh giới của phép tính (việc chuyển một tensor tới thiết bị mà nó đang cư trú thực chất không tốn thao tác nào) và giữ mọi phép toán trong vòng lặp bên trong nằm trọn trên thiết bị duy nhất đó.

<!--en:4481e7eb-->
Phương thức cho thao tác chuyển này là `to_device`, trả về chính mảng đó nếu nó đã nằm sẵn trên thiết bị đích; trong khi `copyto` luôn tạo bản sao mới.

<!--en:ceaed4ec-->
### Mô hình trên thiết bị

<!--en:e9a6ff47-->
Vì lượt truyền xuôi kết hợp dữ liệu đầu vào với các tham số mô hình, toàn bộ mô hình phải cư trú trên cùng thiết bị với các minibatch của nó. Nhờ cấu trúc cây mô-đun từ :numref:`sec_model_construction`, mọi framework đều di chuyển hoặc khởi tạo toàn bộ tham số chỉ bằng một lệnh gọi duy nhất.

<!--en:caa51f7c-->
Khi đầu vào và tham số đã cùng nằm trên một thiết bị, lượt truyền xuôi chạy ngay tại đó và trả về đầu ra trên chính thiết bị ấy.

<!--en:2d2aba5b-->
Hãy ghi nhớ hai quy tắc đặt mô hình: di chuyển hoặc khởi tạo mô hình trên thiết bị đích *trước khi* khởi tạo bộ tối ưu (để các moment của bộ tối ưu được cấp phát trên cùng thiết bị), và cấp phát mọi tensor mới sinh ra bên trong `forward` trên `X.device` thay vì để mặc định rơi về CPU.

<!--en:e4d81c1f-->
## Thực thi bất đồng bộ

<!--en:30ce4cc6-->
### Hàng đợi thực thi

<!--en:222b5f47-->
GPU không thực thi các phép toán một cách đồng bộ ngay lúc Python gọi chúng. Thay vào đó, Python đẩy từng lượt khởi chạy kernel vào hàng đợi lệnh của thiết bị rồi quay lại ngay lập tức, để CPU chuẩn bị công việc kế tiếp trong lúc GPU lần lượt xử lý hàng đợi theo thứ tự. Cơ chế đường ống này che giấu chi phí điều phối của Python, nhưng lại đi kèm một bẫy đo thời gian rất dễ mắc: đo thời gian chạy của một vòng lặp Python thực chất chỉ đo thời gian *xếp hàng*, chứ không phải thời gian *thực thi*. Dưới đây ta xếp hàng 32 phép nhân ma trận kích thước $4096 \times 4096$ và bấm đồng hồ hai lần: ngay sau khi Python xếp hàng xong và một lần nữa khi thiết bị thực sự tính xong.

<!--en:01664299-->
MXNet điều phối bất đồng bộ trên cả CPU lẫn GPU; `npx.waitall()` chặn tiến trình cho tới khi tính toán hoàn tất.

<!--en:91d24936-->
JAX điều phối bất đồng bộ trên cả CPU lẫn GPU; `B.block_until_ready()` chặn tiến trình cho tới khi tính toán hoàn tất.

<!--en:16430a33-->
Các kernel GPU chạy bất đồng bộ trong khi các phép toán CPU chạy đồng bộ; `torch.cuda.synchronize()` chờ toàn bộ công việc GPU trong hàng đợi hoàn tất.

<!--en:cf43f427-->
Các kernel GPU chạy bất đồng bộ trong khi các phép toán CPU chạy đồng bộ; `tf.test.experimental.sync_devices()` chờ toàn bộ công việc GPU trong hàng đợi hoàn tất.

<!--en:2525d7ad-->
Python xếp hàng xong cả 32 phép nhân ma trận chỉ trong một phần cực nhỏ so với thời gian tính toán thực tế. Vậy khi nào CPU thực sự dừng lại và chờ đợi? Chỉ khi Python cần lấy một giá trị cụ thể quay về máy chủ: in một tensor ra màn hình, ép kiểu một số vô hướng sang số thực dấu phẩy động của Python, chuyển sang mảng NumPy, hoặc rẽ nhánh theo giá trị tensor trong câu lệnh `if`. Mỗi *điểm đồng bộ hóa* (synchronization point) như vậy buộc Python phải dừng chờ cho tới khi GPU rút cạn hàng đợi đến giá trị đó, khiến GPU rơi vào trạng thái nhàn rỗi trong lúc chờ Python bắt kịp (:numref:`fig_bg_async_queue`). Việc ghi nhật ký hàm mất mát dưới dạng số Python sau mỗi minibatch sẽ chèn một khoảng nghẽn đồng bộ hóa vào mọi bước lặp; đó là lý do `Trainer` của ta giữ nguyên các giá trị mất mát ngay trên thiết bị bên trong `d2l.Averager` và chỉ chuyển chúng sang số thực Python mỗi epoch một lần (:numref:`sec_oo-design`).

<!--en:87df6748-->
![Python xếp hàng các phép toán từ op1 đến op4 rồi tiếp tục chạy trong khi GPU thực thi chúng theo đúng thứ tự. Thao tác đọc giá trị mất mát về số Python là một điểm đồng bộ hóa: CPU bị chặn cho tới khi GPU xử lý cạn hàng đợi; sau đó Python mới chạy tiếp và GPU phải nằm chờ cho tới khi nhận được công việc mới.](../img/bg-async-queue.svg)

<!--en:2dbb6705-->
Cơ chế điều phối bất đồng bộ cũng quy định bốn nguyên tắc bắt buộc để đo kiểm chuẩn GPU đáng tin cậy: (1) chạy các lượt khởi động trước để loại trừ chi phí cấp phát lần đầu, khởi tạo thư viện và biên dịch JIT; (2) đồng bộ hóa thiết bị ngay *trước khi* bấm giờ và ngay *trước khi* dừng đồng hồ; (3) lấy trung bình qua nhiều lần lặp lại; và (4) dùng `time.perf_counter` để đạt độ phân giải dưới mili-giây. (Ô minh họa phía trên đã khởi động và đồng bộ hóa nhưng báo cáo tổng thời gian của 32 phép nhân; lớp bổ trợ `Benchmark` dưới đây tự động hóa trọn vẹn cả bốn nguyên tắc cho chương này và các chương sau.)

<!--en:cd2324f3-->
JAX chờ trên từng mảng cụ thể thay vì chờ toàn bộ thiết bị, nên hàm được đo thời gian phải trả về kết quả mà nó tính ra, và `Benchmark` sẽ chờ trên giá trị trả về của lần gọi cuối cùng.

<!--en:0d29e549-->
Ta đưa `Benchmark` vào kiểm chứng ngay hai nhận định nêu ở đầu mục: GPU nhanh hơn CPU bao nhiêu lần trên các phép nhân ma trận lớn, và việc truyền dữ liệu từ máy chủ sang thiết bị đắt đỏ ra sao so với tính toán. Dưới đây ta đo thời gian nhân ma trận $4096 \times 4096$ trên CPU (fp32), trên GPU ở độ chính xác tf32 (:numref:`sec_numerics`) và 16-bit, đặt cạnh thời gian sao chép một ma trận $4096 \times 4096$ từ RAM của CPU sang GPU.

<!--en:193954e5-->
MXNet mặc định dùng tf32 cho các phép nhân ma trận fp32. Phép nhân ma trận của nó không nhận bf16, nên phép nhân 16-bit ở đây dùng fp16, chạy trên cùng các nhân Tensor Core với cùng tốc độ.

<!--en:c1a51f33-->
TensorFlow mặc định dùng tf32 cho các phép nhân ma trận fp32.

<!--en:3e6cfe6c-->
Độ chính xác nhân ma trận mặc định của JAX tự động chọn tf32 trên GPU này.

<!--en:ef8714f0-->
Trên một GPU hiện đại, phép nhân $4096 \times 4096$ hoàn tất trong chưa đầy 2 ms, trong khi CPU mất khoảng 100 ms đến 2 s (tức mức tăng tốc khoảng $100\times$ đến $1000\times$ tùy số nhân CPU). Giảm xuống độ chính xác 16-bit tiếp tục cắt giảm thêm khoảng một nửa thời gian trên GPU, mang lại đúng mức tăng tốc từ Tensor Core đã hứa hẹn trong :numref:`sec_numerics`.

<!--en:0155e3f0-->
Hãy đặc biệt lưu ý tới dòng kết quả cuối cùng: chỉ riêng thao tác *sao chép* ma trận từ bộ nhớ CPU sang GPU đã mất thời gian *lâu hơn* từ ba đến sáu lần so với phép nhân ma trận sau khi dữ liệu đã tới nơi, mặc dù phép nhân thực hiện tới 4096 phép nhân–cộng trên mỗi phần tử được sao chép. Các lượt sao chép chuẩn từ máy chủ trước hết phải trung chuyển dữ liệu qua một vùng bộ nhớ máy chủ *ghim cố định* (pinned, tức khóa trang) để bộ máy DMA của GPU kéo trực tiếp; việc ghim sẵn các batch giúp loại bỏ bước sao chép trung gian đó và cho phép gối chồng truyền dữ liệu với tính toán (:numref:`sec_hardware`).

<!--en:4a829697-->
## Bộ nhớ GPU

<!--en:d885ec77-->
### Ba góc nhìn về bộ nhớ

<!--en:dcae694e-->
Khi hỏi một kịch bản huấn luyện tiêu tốn bao nhiêu bộ nhớ GPU, bạn có thể nhận được ba con số khác nhau tùy thuộc vào tầng nào của ngăn xếp phần mềm được truy vấn. Việc xin cấp phát bộ nhớ trực tiếp từ trình điều khiển CUDA khá chậm, nên các framework vận hành một *bộ cấp phát có lưu đệm* (caching allocator) nội bộ chuyên lấy các khối bộ nhớ lớn từ trình điều khiển rồi chia nhỏ cho các tensor, đồng thời giữ lại những khối đã giải phóng để tái sử dụng thay vì trả lại ngay lập tức. Cơ chế này tạo ra ba góc nhìn bộ nhớ lồng nhau (:numref:`fig_bg_allocator`): số byte hiện đang bị chiếm giữ bởi các tensor còn sống, vùng dự trữ lớn hơn do bộ cấp phát của framework nắm giữ, và tổng bộ nhớ mà trình điều khiển CUDA gán cho tiến trình (con số hiển thị trên `nvidia-smi`).

<!--en:4a027632-->
![Ba góc nhìn bộ nhớ lồng vào nhau: vùng cấp phát của trình điều khiển cho tiến trình (do nvidia-smi báo cáo) bao chứa các khối dự trữ của bộ cấp phát, và các khối dự trữ này bao chứa các mảng đang sống.](../img/bg-allocator.svg)

<!--en:440bcbe9-->
`npx.gpu_memory_info(0)` truy vấn số byte trống/tổng trên toàn thiết bị từ trình điều khiển CUDA sau khi gọi `gpu().empty_cache()`.

<!--en:bf510a4a-->
`torch.cuda.memory_allocated()` báo cáo số byte của các tensor đang sống, trong khi `torch.cuda.memory_reserved()` báo cáo vùng bộ nhớ dự trữ của bộ cấp phát lưu đệm.

<!--en:57f94f2d-->
`tf.config.experimental.get_memory_info('GPU:0')` báo cáo số byte đang sống hiện tại (`'current'`) và mức đỉnh (`'peak'`) bên trong bộ cấp phát GPU của TensorFlow.

<!--en:ae4b5222-->
`gpu().memory_stats()` báo cáo `'bytes_in_use'` và `'peak_bytes_in_use'` bên trong vùng bộ nhớ GPU cấp phát sẵn của JAX.

<!--en:4f2a0a91-->
Ta cấp phát một tensor float32 dung lượng 1 GiB rồi xóa ngay lập tức để quan sát phản ứng của các bộ đếm này:

<!--en:27321a35-->
MXNet chỉ báo cáo mức sử dụng ở tầng trình điều khiển; con số này chỉ giảm xuống sau khi `empty_cache()` trả khối bộ nhớ về trình điều khiển.

<!--en:de4e0091-->
Xóa biến `big` giải phóng 1 GiB tensor đang sống, nhưng bộ cấp phát lưu đệm của framework vẫn giữ lại khối 1 GiB vừa giải phóng trong vùng dự trữ nên con số trên `nvidia-smi` không hề nhúc nhích. (Đừng bao giờ ép trả các khối bộ nhớ về trình điều khiển CUDA bên trong vòng lặp huấn luyện, vì việc đó làm phát sinh các lượt cấp phát chậm từ trình điều khiển ở mọi bước lặp.) Góc nhìn ngoài cùng của trình điều khiển quy định trần tràn bộ nhớ cứng, bởi trình điều khiển không thể cấp nhiều RAM hơn dung lượng vật lý trên card. Để chẩn đoán bộ nhớ thực sự đi *về đâu* bên trong mã lệnh, ta quan sát các bộ đếm số byte đang sống, đặc biệt là bộ nhớ *đỉnh* đạt tới trong một lệnh gọi – yếu tố quyết định một bước lặp chạy thành công hay bị dừng đột ngột vì tràn bộ nhớ (out of memory, OOM).

<!--en:08924997-->
`torch.cuda.reset_peak_memory_stats()` và `torch.cuda.max_memory_allocated()` đo chính xác mức chênh lệch bộ nhớ sống đạt đỉnh của bất kỳ lệnh gọi nào:

<!--en:a0ad8633-->
Vì XLA lên kế hoạch bộ nhớ tĩnh cho các hàm đã biên dịch, `compiled.memory_analysis().temp_size_in_bytes` báo cáo số byte vùng làm việc tạm thời và kích hoạt cần dùng thêm ngoài đầu vào và đầu ra:

<!--en:d52c9932-->
Bộ cấp phát lưu đệm C++ của MXNet không cung cấp bộ đếm tensor sống hay số byte đỉnh sang Python; hãy dùng `nvidia-smi` hoặc các công cụ đo vết của framework để kiểm tra bộ nhớ thiết bị.

<!--en:beaeb034-->
### Bộ nhớ trong quá trình huấn luyện

<!--en:a31fdc85-->
Trong :numref:`sec_parameters`, ta đã xác lập mức sàn bộ nhớ tĩnh cho huấn luyện Adam ở định dạng fp32: $16N$ byte cho $N$ tham số ($4N$ trọng số, $4N$ gradient và $8N$ cho hai moment của Adam). Trong một bước huấn luyện thực tế, có thêm thành phần thứ tư gia nhập: *các giá trị kích hoạt*. Thuật toán lan truyền ngược buộc phải giữ lại các đầu ra trung gian của lượt truyền xuôi cho tới khi lượt truyền ngược tiêu thụ xong chúng, và khác với mức tĩnh $16N$, bộ nhớ kích hoạt tăng tuyến tính theo kích thước minibatch và bề rộng tầng. Ta có thể nhẩm tính trước khi đo: xét một mạng MLP ba tầng ẩn có bề rộng 4096 nhận đầu vào 1024 chiều ($N \approx 3.8 \times 10^7$ tham số, nên $4N \approx 144$ MiB) với kích thước minibatch 4096. Ba đầu ra tầng ẩn đều là các tensor fp32 kích thước $4096 \times 4096$ nặng 64 MiB mỗi tensor (tổng cộng 192 MiB), lớn hơn cả bản thân các trọng số một phần ba.

<!--en:95436ba6-->
Vì MXNet không cung cấp bộ đếm số byte đang sống theo từng bước trong Python nên tiểu mục này không có mã MXNet; ngân sách giải tích gồm $16N$ cộng thêm các kích hoạt dưới đây vẫn áp dụng nguyên vẹn.

<!--en:6a1af672-->
Các con số đo được phác họa chính xác vòng đời của một bước huấn luyện: ban đầu trọng số ($4N$ byte) cùng đầu vào nằm trong bộ nhớ; lượt truyền xuôi cộng thêm các kích hoạt được lưu trữ (~192 MiB, vượt quá trọng số); lượt truyền ngược tiêu thụ và giải phóng dần các kích hoạt đó trong lúc cấp phát gradient ($4N$); và bước cập nhật tối ưu đầu tiên cấp phát hai moment của Adam ($8N$). :numref:`fig_bg_step-memory` vẽ bốn giai đoạn này không tính batch đầu vào 16 MiB. Từ bước thứ hai trở đi, bộ nhớ dâng lên rồi hạ xuống trong mỗi bước: lượt truyền xuôi lưu các kích hoạt chồng lên trên trọng số và các moment của Adam, sau đó lượt truyền ngược thay thế chúng bằng các gradient. Mức đỉnh tối đa bằng phần tĩnh $16N$ cộng với các kích hoạt. Mức đỉnh này sẽ thấp hơn tới $4N$ nếu vòng lặp giải phóng các gradient cũ trước khi bước vào lượt truyền xuôi kế tiếp. Giảm kích thước minibatch là đòn bẩy nhanh nhất khi kích hoạt đẩy bộ nhớ vượt ngưỡng, bởi cách này cắt giảm ngay dung lượng kích hoạt mà không làm thay đổi kiến trúc mạng. Ngược lại, nếu bộ nhớ tăng đều đặn *qua từng bước lặp*, hãy tìm lỗi rò rỉ đang giữ sống các đồ thị tính toán cũ – thủ phạm kinh điển nhất là nối trực tiếp các tensor mất mát thô vào một danh sách Python mà quên tách chúng khỏi đồ thị tính toán trước.

<!--en:0e0babbf-->
`optimizer.zero_grad()` mặc định giải phóng hoàn toàn vùng nhớ gradient (`set_to_none=True`), nên một vòng lặp gọi lệnh này trước lượt truyền xuôi chỉ giữ $12N$ byte chứ không phải $16N$ trong lúc lưu các kích hoạt.

<!--en:f6f79d8d-->
![Bộ nhớ đang sử dụng sau từng giai đoạn của bước huấn luyện đầu tiên đối với mạng MLP bề rộng 4096 ở kích thước minibatch 4096. Batch đầu vào không được tính gộp. Lượt truyền xuôi cộng thêm ba tensor kích hoạt lưu trữ vào phần trọng số ($4N$). Lượt truyền ngược giải phóng các kích hoạt và để lại các gradient ($4N$). Bước tối ưu hóa cộng thêm hai moment của Adam ($8N$).](../img/bg-step-memory.svg)

<!--en:d3e5e3e9-->
### Checkpoint kích hoạt

<!--en:7e8d23b1-->
Còn có một đòn bẩy thứ hai ở cấp kiến trúc dành cho bộ nhớ kích hoạt. Lan truyền ngược tiêu chuẩn lưu lại đầu ra trung gian của mọi tầng chỉ để đọc đúng một lần trong lượt quét ngược. Kỹ thuật *checkpoint kích hoạt* (còn gọi là *checkpoint gradient* hoặc *tái tạo kích hoạt* – rematerialization :cite:`Chen.Xu.Zhang.ea.2016`) vứt bỏ phần lớn các kích hoạt trung gian trong lượt truyền xuôi, chỉ giữ lại đầu vào tại ranh giới của các phân đoạn được chọn, rồi tính lại tức thời các kích hoạt nội bộ của từng phân đoạn trong lượt truyền ngược. (Dù dùng chung từ "checkpoint" trong tiếng Anh, kỹ thuật trong bộ nhớ này không liên quan tới việc lưu checkpoint ra ổ đĩa ở :numref:`sec_read_write`.)

<!--en:2a9e7017-->
Chia $K$ tầng đồng nhất thành các phân đoạn gồm $s$ tầng chỉ cần lưu $K/s$ ranh giới phân đoạn cộng với $s$ kích hoạt đang sống bên trong phân đoạn đang xử lý (khoảng $K/s + s$ tensor thay vì $K$). Chọn $s = \sqrt{K}$ giúp hạ bộ nhớ kích hoạt đỉnh từ $O(K)$ xuống $O(\sqrt{K})$. Cái giá đánh đổi là phải tính thêm một lượt truyền xuôi trên mỗi phân đoạn trong quá trình lan truyền ngược (:numref:`fig_bg_activation_checkpoint`). Vì lượt truyền ngược của một tầng tuyến tính thực hiện hai phép nhân ma trận (gradient theo đầu vào và gradient theo trọng số) trong khi lượt truyền xuôi thực hiện một phép nhân, việc cộng thêm một lượt truyền xuôi làm tổng khối lượng tính toán mỗi bước tăng từ khoảng 3 đơn vị truyền xuôi lên 4: tức cận trên ước tính chỉ tăng khoảng 33%, tùy thuộc phần cứng và cơ cấu các tầng.

<!--en:d5da1496-->
![(a) Lan truyền ngược tiêu chuẩn lưu lại kích hoạt của mọi tầng. (b) Checkpoint kích hoạt chỉ lưu đầu vào của các phân đoạn (tô đặc) và tính lại các kích hoạt bên trong từng phân đoạn (vòng rỗng) trong lượt truyền ngược. Với $K$ tầng được chia thành các phân đoạn dài $\sqrt{K}$ tầng, lượng kích hoạt lưu trữ giảm từ $O(K)$ xuống $O(\sqrt{K})$ với chi phí tính thêm một lượt truyền xuôi.](../img/bg-activation-checkpoint.svg)

<!--en:019550d8-->
Checkpoint kích hoạt phát huy hiệu quả rực rỡ trên các chồng sâu gồm những khối giống hệt nhau, chẳng hạn mạng MLP phần dư (:numref:`sec_model_construction`) và các mô hình Transformer hiện đại. Dưới đây ta định nghĩa `ResidualBlock` có trọng số $\mathcal{N}(0, 0.01^2)$ và hệ số điều chỉnh bằng không, cùng hàm bổ trợ `run_stack` gom nhóm các khối thành từng phân đoạn có tùy chọn bật checkpoint kích hoạt.

<!--en:b1c9c0f5-->
MXNet không cung cấp giao diện checkpoint kích hoạt theo từng phân đoạn trong Python (chỉ có cờ toàn tiến trình `MXNET_BACKWARD_DO_MIRROR=1` cho các đồ thị đã lai hóa), nên tiểu mục này không có mã MXNet.

<!--en:b4655b18-->
`torch.utils.checkpoint.checkpoint(segment, X, use_reentrant=False)` hủy các kích hoạt trung gian bên trong `segment`, lưu và khôi phục trạng thái bộ sinh số ngẫu nhiên (giữ cho dropout nhất quán), rồi chạy lại `segment` trong lúc thực thi `backward()`.

<!--en:6fe66306-->
`tf.recompute_grad(segment)` bọc `segment` để `GradientTape` chỉ giữ lại đầu vào tại ranh giới phân đoạn và tính lại các kích hoạt bên trong khi quét ngược.

<!--en:5130abfd-->
`jax.checkpoint` (hoặc `jax.remat`) biến đổi một hàm thuần khiết (thu được qua `nnx.split`) để `jax.grad` chỉ lưu các đầu vào tại ranh giới phân đoạn và tái tạo các kích hoạt bên trong khi lan truyền ngược.

<!--en:461e5fa6-->
Trước tiên là bước kiểm tra tính đúng đắn: việc tính lại các kích hoạt không bao giờ được phép làm sai lệch kết quả toán học. Ta kiểm chứng trên một chồng tám khối chia thành hai phân đoạn có bật checkpoint kích hoạt rằng mọi gradient đều khớp hoàn toàn với lan truyền ngược tiêu chuẩn.

<!--en:665d079e-->
Phép kiểm tra tính đúng đắn đó chạy được ở mọi nơi; để đo lường sự đánh đổi giữa bộ nhớ và tính toán, ta chuyển lên GPU với một chồng sâu hơn gồm 16 khối (bề rộng 1024, kích thước batch 8192) được gom thành các phân đoạn bốn khối, báo cáo cả *bộ nhớ bước lặp* (bộ nhớ đỉnh phát sinh thêm ngoài tham số và đầu vào) lẫn thời gian thực tế qua `Benchmark`.

<!--en:646ba6e9-->
Giống như mọi đoạn mã TensorFlow mà ta đo thời gian, bước lặp này được biên dịch bằng `tf.function`.

<!--en:71f477ab-->
Bộ nhớ bước lặp ở đây là lượng bộ nhớ mà bước đã biên dịch dự kiến dùng thêm ngoài các đầu vào: các mảng tạm thời (chủ yếu là kích hoạt) cộng với đầu ra của bước (các gradient). Bộ đếm `peak_bytes_in_use` không dùng được cho mục đích này vì JAX không cho đặt lại về không và các ô mã chạy trước đó đã đẩy mức đỉnh ấy lên cao.

<!--en:4c312377-->
Khi không bật checkpoint kích hoạt, lượt truyền ngược phải giữ đồng thời kích hoạt của cả 16 khối; khi gom thành các phân đoạn bốn khối, bộ nhớ chỉ giữ bốn ranh giới phân đoạn cộng với một phân đoạn đang hoạt động, cắt giảm bộ nhớ bước lặp từ khoảng 1.1 GiB xuống còn 0.4–0.5 GiB đổi lấy khoảng một phần tư thời gian tính toán tăng thêm (nằm gọn trong cận nhẩm tính 33% của ta). Sự đánh đổi đầy có lợi này biến checkpoint kích hoạt thành thông lệ tiêu chuẩn khi huấn luyện các mô hình Transformer lớn và các mô hình thị giác sâu.

<!--en:235e276d-->
## Bộ huấn luyện nhận biết thiết bị

<!--en:491c6993-->
Giờ đây ta đã có thể kết nối đối số `num_gpus` vào `d2l.Trainer`. Việc đưa các quy tắc đã học vào thực tế chỉ gồm đúng hai bước: đặt các tham số mô hình lên thiết bị đích trước khi quá trình huấn luyện bắt đầu, và chuyển từng minibatch sang thiết bị đó ngay ở đầu mỗi bước lặp.

<!--en:dd8b2c31-->
Biểu thức `min(num_gpus, d2l.num_gpus())` xem `num_gpus` là cận trên chứ không phải yêu cầu bắt buộc cứng nhắc: trên những máy chỉ có CPU, danh sách `self.gpus` rỗng và quá trình huấn luyện tự động chạy mượt mà trên CPU; đây chính là cơ chế dự phòng đứng đằng sau mọi lệnh gọi `Trainer(num_gpus=1)` trong suốt phần còn lại của cuốn sách.

<!--en:d2aef107-->
Trên thực tế, GPU huấn luyện một mô hình nhỏ nhanh hơn bao nhiêu lần? Mặc dù phép nhân ma trận $4096 \times 4096$ của ta tăng tốc xấp xỉ $100\times$ hoặc hơn, một vòng lặp huấn luyện đầu cuối còn bao gồm khâu nạp dữ liệu, điều phối Python và những tầng kích thước nhỏ hơn. Dưới đây ta đo một bộ phân loại Fashion-MNIST được ghép từ hai khối phần dư có bề rộng 256 (:numref:`subsec_activation_checkpointing`) với trọng số $\mathcal{N}(0, 0.01^2)$ và hệ số điều chỉnh bằng không.

<!--en:e49206c6-->
Vì phần trên không có mã checkpoint kích hoạt cho MXNet, ô mã này định nghĩa phiên bản Gluon của khối phần dư trong :numref:`sec_model_construction`; phương thức `initialize` của mô hình rút toàn bộ trọng số từ $\mathcal{N}(0, 0.01^2)$.

<!--en:f2de6b31-->
Ta so sánh một epoch sau bước khởi động trên Fashion-MNIST giữa `num_gpus=0` và `num_gpus=1`:

<!--en:f6b3a4c8-->
Hệ số tăng tốc thu được là một phép đối chiếu thực tế bổ ích: trên mạng Fashion-MNIST tí hon này, một epoch trên GPU chỉ chạy nhanh hơn CPU tối đa vài lần, còn cách rất xa mức tăng tốc $100\times$ của các phép nhân ma trận $4096 \times 4096$. Ở đây ma trận lớn nhất chỉ có kích thước $784 \times 256$, khiến GPU bị bỏ phí công suất trầm trọng trong khi thời gian nạp dữ liệu và chi phí khởi chạy kernel chiếm lĩnh đồng hồ. GPU chỉ thực sự phát huy giá trị khi các phép tích chập lớn, các đầu chú ý và những tầng tuyến tính rộng chiếm tỷ trọng chủ đạo trong khối lượng tính toán, như ta sẽ thấy ngay từ chương tiếp theo.

<!--en:8d88d85b-->
Nhìn từ góc độ bộ nhớ, mô hình nhỏ huấn luyện bằng SGD này nằm gọn gàng và còn dư hàng gigabyte. Tuy nhiên, hãy quay lại mô hình 8 tỷ tham số của ta: thu nhỏ kích thước batch và bật checkpoint kích hoạt giúp thuần hóa bộ nhớ kích hoạt, nhưng mức sàn tĩnh 128 GB của trọng số fp32, gradient và các moment Adam vẫn còn nguyên đó, và hãy nhớ rằng `Trainer` không thể cảnh báo trước cho bạn trước khi đụng trần OOM. Thói quen nhẩm tính ngân sách bộ nhớ vẫn luôn thiết yếu, và việc mở rộng vượt qua giới hạn bộ nhớ của một thiết bị đơn lẻ sẽ dẫn ta tới các kỹ thuật song song đa GPU trong :numref:`chap_performance`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:f3e5932f-->
Mọi tensor và tham số mô hình đều cư trú trên một thiết bị cụ thể, và mọi phép toán đều đòi hỏi các toán hạng của nó nằm trên cùng một thiết bị. Vì truyền dữ liệu giữa máy chủ và thiết bị chậm hơn tính toán trên GPU rất nhiều, hãy đặt mô hình lên thiết bị một lần ngay từ đầu, truyền từng batch tại ranh giới bước lặp và giữ các vòng lặp bên trong nằm trọn trên thiết bị. GPU thực thi bất đồng bộ từ một hàng đợi lệnh, nghĩa là Python chỉ dừng chờ tại các điểm đồng bộ hóa (chẳng hạn khi chuyển số vô hướng sang số thực Python hoặc chuyển đổi sang NumPy), do đó các phép đo kiểm chuẩn đáng tin cậy đòi hỏi bước khởi động, đồng bộ hóa tường minh và lặp lại nhiều lần. Bộ nhớ huấn luyện bao gồm trạng thái tĩnh của mô hình/bộ tối ưu cộng với các kích hoạt phụ thuộc vào kích thước batch; kỹ thuật checkpoint kích hoạt cắt giảm bộ nhớ kích hoạt từ $O(K)$ xuống $O(\sqrt{K})$ với cái giá xấp xỉ một lượt truyền xuôi tăng thêm. Cuối cùng, lớp `Trainer` nhận biết thiết bị của ta tự động hóa việc đặt mô hình lên một GPU đồng thời tự chuyển gọn gàng về CPU khi không có GPU.

<!--en:2294243a-->
## Bài tập

<!--en:848dadc6-->
1. [code] **Bộ nhớ đỉnh.** Xét một mạng MLP bốn tầng có các bề rộng 1024, 4096, 4096, 4096 và 10 đầu ra, được huấn luyện bằng Adam giống như trong :numref:`subsec_memory_during_training`. Sử dụng phép kiểm kê bộ nhớ của tiểu mục đó, hãy dự đoán bộ nhớ đỉnh của một bước huấn luyện tại các kích thước batch 64, 256 và 1024, tính gộp trọng số, gradient, trạng thái bộ tối ưu và các kích hoạt mà lượt truyền ngược giữ lại. Sau đó hãy đo mức đỉnh thực tế trên một GPU. Dự đoán bắt đầu lệch đi ở đâu, và phép tính nhẩm đã bỏ sót thành phần nào?

<!--en:517b9ee4-->
2. **Số học của checkpoint kích hoạt.** Hãy tính tay trên giấy lịch lưu trữ của :numref:`fig_bg_activation_checkpoint` cho một chồng gồm mười sáu khối `ResidualBlock` bề rộng 1024 ở kích thước batch 8192.
    1. Hãy kể tên các mảng bên trong một khối mà lượt truyền ngược buộc phải giữ lại và đếm số phần tử của chúng.
    1. Hãy tính bộ nhớ kích hoạt được giữ tại thời điểm đỉnh của lượt truyền ngược khi không bật checkpoint kích hoạt và khi chia thành các phân đoạn gồm một, hai, bốn và tám khối. Hãy nêu rõ khối lượng tính toán truyền xuôi mà mỗi lịch phải lặp lại.
    1. Bạn sẽ chọn kích thước phân đoạn nào cho bài toán này, và lựa chọn đó liên hệ ra sao với quy tắc chia phân đoạn dài khoảng $\sqrt{K}$ tầng trong :numref:`subsec_activation_checkpointing`?

<!--en:8157a5e5-->
3. [code] **Điều phối bất đồng bộ.** ● Hãy áp dụng các quy tắc đo thời gian ở :numref:`subsec_async_dispatch` cho cả hai ý dưới đây.
    1. Với $n$ chạy từ 256 đến 8192, hãy đo thời gian một chuyến khứ hồi chuyển ma trận kích thước $n \times n$ từ CPU sang GPU rồi quay về, đồng thời đo thời gian thực hiện một phép nhân ma trận kích thước $n \times n$ ngay trên thiết bị. Hãy tìm giá trị $n$ mà tại đó hai khoảng thời gian bằng nhau (ngoại suy từ quy luật tăng theo $n$ của từng đại lượng nếu chúng chưa cắt nhau trong dải trên). Hãy dự đoán điểm giao cắt này từ thông số băng thông máy chủ–thiết bị và thông lượng nhân ma trận công bố của GPU bạn dùng, rồi giải thích sự chênh lệch giữa dự đoán và thực đo.
    1. Nếu máy bạn có hai GPU, hãy đo thời gian thực thi 1000 phép nhân hai ma trận kích thước $4096 \times 4096$ trên một GPU, sau đó đo thời gian chạy 500 phép nhân trên mỗi GPU trong hai GPU được phát lệnh từ cùng một vòng lặp. Hãy đo hệ số tăng tốc, giải thích cách cơ chế điều phối bất đồng bộ cho phép Python giao việc đồng thời cho cả hai thiết bị, và chỉ ra các nguyên nhân gây lệch khỏi mức tăng tốc tuyến tính. Hãy bảo vệ thí nghiệm này bằng điều kiện kiểm tra `num_gpus() >= 2`.

<!--en:1fe84b97-->
4. [code] **Các điểm đồng bộ hóa.** ● Xét lượt chạy huấn luyện `ResMLPClassifier` trong :numref:`subsec_device_aware_trainer` trên một GPU.
    1. Hãy liệt kê mọi điểm đồng bộ hóa trong một bước huấn luyện bằng cách đọc mã của `Trainer.fit_epoch`, `Trainer.prepare_batch`, `Averager` cũng như mã của mô hình. Hãy phân loại từng điểm thành không thể tránh khỏi để vòng lặp chạy đúng hoặc phát sinh từ khâu đo đạc theo dõi có thể tránh được, và giải thích rõ từng cách phân loại.
    1. Giả sử vòng lặp đọc giá trị mất mát ra một số thực Python ngay sau mỗi bước. Từ danh sách của bạn, hãy dự đoán xem thao tác đọc này làm chậm mô hình `ResMLPClassifier` mặc định và mô hình `ResMLPClassifier(num_hiddens=2048, num_blocks=8)` đi bao nhiêu. Sau đó hãy đo thời gian một epoch của từng mô hình khi có và khi không có thao tác đọc đó, rồi giải thích bốn con số thời gian thu được.

    *Phỏng theo tài liệu PyTorch [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html).*

<!--en:aa598418-->
[Thảo luận](https://d2l.discourse.group/t/36758)

<!--en:6941aca3-->
GPU, thiết bị và ngân sách bộ nhớ<br>**đặt thiết bị · nút thắt sao chép PCIe · hàng đợi lệnh bất đồng bộ · 3 góc nhìn bộ nhớ · checkpoint kích hoạt $O(\sqrt{K})$**

<!--en:10b40618-->
::: {.slide title="Vì sao đặt thiết bị và ngân sách bộ nhớ chi phối khả năng mở rộng"}

<!--en:c98a85b9-->
[Thông lượng phần cứng so với dung lượng HBM]{.kicker}

<!--en:b739f97d-->
- **Bộ nhớ chuyên dụng trên card (HBM):** Mô hình 8B nằm vừa trên một GPU `24 GB` khi suy luận `bf16` (`16 GB` trọng số), nhưng huấn luyện Adam `fp32` đòi hỏi `128 GB` trạng thái tĩnh trước cả khi lưu bất kỳ giá trị kích hoạt nào.

<!--en:599a3e5f-->
- **Yêu cầu đặt cùng thiết bị:** Truyền dữ liệu qua PCIe giữa các thiết bị chậm hơn nhân ma trận $3\text{--}6\times$; mọi đầu vào, trọng số và bộ đệm phải nằm trên cùng một thiết bị.

<!--en:3251a36f-->
- **Hàng đợi lệnh bất đồng bộ:** Python xếp hàng các kernel GPU rồi trả về ngay; việc đọc số vô hướng về máy chủ ở mỗi bước lặp làm nghẽn đường ống thực thi.

<!--en:dc7f138f-->
::: {.slide title="Truy vấn thiết bị phần cứng kèm cơ chế tự chuyển về CPU"}

<!--en:6c00c008-->
[Trừu tượng hóa thiết bị]{.kicker}

<!--en:f836778e-->
Mỗi tensor cư trú trên một thiết bị cụ thể (`cpu()`, `gpu(i)`). Hàm bổ trợ `try_gpu(i)` chọn GPU `i` khi sẵn có và tự động quay về CPU một cách gọn gàng để notebook chạy nguyên vẹn ở mọi nơi:

<!--en:5e5af379-->
::: {.slide title="Phép toán từ chối toán hạng nằm lệch thiết bị" except="tensorflow"}

<!--en:7586b4ac-->
[Không âm thầm sao chép chéo thiết bị]{.kicker}

<!--en:88f388f3-->
- Đặt `X` trên GPU 0 và `Y` trên GPU 1 (hoặc CPU) rồi tính `X + Y` sẽ báo lỗi thời gian chạy ngay lập tức để các lượt sao chép PCIe ngầm không bao giờ làm đình trệ vòng lặp huấn luyện:

<!--en:6a1d23ef-->
::: {.slide title="Phạm vi thiết bị và sao chép ngầm trong TensorFlow" only="tensorflow"}

<!--en:b596db73-->
[Chính sách thiết bị trong TensorFlow]{.kicker}

<!--en:de09343c-->
- Bật `set_device_policy('explicit')` giúp từ chối các toán hạng lệch thiết bị để các lượt truyền PCIe ngầm không làm suy giảm hiệu năng vòng lặp bên trong:

<!--en:f58d36fd-->
::: {.slide title="Truyền thiết bị tường minh: chỉ sao chép một lần tại ranh giới"}

<!--en:5083407f-->
[Di chuyển tensor giữa các thiết bị]{.kicker}

<!--en:0744ea13-->
Để kết hợp các tensor từ những thiết bị khác nhau, hãy sao chép tường minh `X` sang thiết bị của `Y`:

<!--en:9e91418b-->
- **Kỷ luật truyền dữ liệu:** Chỉ chuyển dữ liệu một lần tại ranh giới vòng lặp và giữ toàn bộ các phép toán bên trong vòng lặp trên một thiết bị duy nhất.

<!--en:c54e3b79-->
::: {.slide title="Đặt toàn bộ cây mô hình lên thiết bị đích"}

<!--en:7c3225c8-->
[Đặt tham số và đầu vào cùng vị trí]{.kicker}

<!--en:5e36afea-->
- Di chuyển hoặc khởi tạo mô hình trên GPU đích **trước khi** tạo bộ tối ưu (để các moment của Adam được cấp phát trên GPU), và cấp phát các tensor mới bên trong `forward` trên `X.device`:

<!--en:91e04f59-->
::: {.slide title="Thực thi GPU bất đồng bộ: hàng đợi lệnh"}

<!--en:56be30d2-->
[Cách Python điều khiển GPU]{.kicker}

<!--en:3d59c9af-->
Python không dừng chờ `B = A @ A`: nó đẩy lệnh gọi nhân vào **hàng đợi thực thi** của GPU rồi chạy tiếp ngay:

<!--en:8a89ed54-->
- **Xếp hàng so với tính toán:** Xếp hàng 32 phép nhân ma trận $4096 \times 4096$ chỉ tốn vài mili-giây trên CPU, trong khi GPU mất hàng chục mili-giây để xử lý hết hàng đợi đó.

<!--en:9e3dcbdd-->
::: {.slide title="Điểm đồng bộ hóa làm nghẽn đường ống CPU–GPU"}

<!--en:1a664a18-->
[Đừng làm gãy đường ống]{.kicker}

<!--en:adce65fb-->
- **Những thao tác gây nghẽn đồng bộ hóa:** Gọi `loss.item()`, `float(loss)`, `print(tensor)`, `.numpy()` hoặc rẽ nhánh theo giá trị tensor (`if loss < best:`) đều buộc CPU phải dừng chờ cho tới khi GPU hoàn tất mọi công việc đã xếp hàng, bỏ mặc GPU nhàn rỗi trong lúc chờ Python bắt kịp.

<!--en:460adef1-->
- **Thực hành hệ thống tốt nhất:** Cộng dồn mất mát của từng bước ngay trong một tensor nằm trên thiết bị và chỉ chuyển sang số thực Python ở cuối mỗi epoch.

<!--en:e577977b-->
::: {.slide title="Bốn quy tắc đo kiểm chuẩn GPU chính xác"}

<!--en:7ad4674a-->
[Đo thời gian các nhân bất đồng bộ]{.kicker}

<!--en:0036085e-->
- **Khởi động + đồng bộ hóa kép:** Chạy các vòng lặp khởi động, đồng bộ hóa trước khi bắt đầu `perf_counter()` và đồng bộ hóa trước khi bấm dừng đồng hồ.

<!--en:25b23459-->
::: {.slide title="Hàm bổ trợ Benchmark tuân thủ đầy đủ quy tắc"}

<!--en:7ad4674a-2-->
[Đo thời gian các nhân bất đồng bộ]{.kicker}

<!--en:6d757652-->
::: {.slide title="Nhân ma trận 4096×4096 so với sao chép PCIe từ máy chủ sang thiết bị"}

<!--en:5dd66761-->
[Thông lượng tính toán so với băng thông bộ nhớ]{.kicker}

<!--en:e99b77dd-->
Đo thời gian phép nhân ma trận $4096 \times 4096$ trên CPU (`fp32`), trên GPU (`tf32` và 16-bit) cùng phép sao chép từ CPU sang GPU phơi bày nút thắt phần cứng cốt lõi của học sâu:

<!--en:c2094a41-->
- **Tính toán trên GPU nhanh hơn $100\text{--}1000\times$:** Các nhân Tensor Core hoàn tất $4096^3 \approx 6.9 \times 10^{10}$ phép nhân–cộng trong chưa tới `2 ms` (và độ chính xác 16-bit tiếp tục giảm một nửa thời gian đó).

<!--en:ae723c7d-->
- **Sao chép qua PCIe lâu hơn nhân ma trận $3\text{--}6\times$:** Sao chép $4096^2 \times 4\text{ B} = 64\text{ MiB}$ qua PCIe tốn nhiều thời gian hơn cả việc thực hiện $4096$ phép nhân–cộng trên mỗi phần tử một khi dữ liệu đã nằm trên GPU.

<!--en:d676be16-->
::: {.slide title="Ba góc nhìn lồng nhau về bộ nhớ GPU"}

<!--en:f9eac136-->
[Tensor đang sống so với bộ cấp phát lưu đệm so với trình điều khiển CUDA]{.kicker}

<!--en:617eb86b-->
Câu hỏi một tiến trình đang dùng bao nhiêu bộ nhớ GPU cho ra ba đáp án khác nhau tùy thuộc tầng phân cấp bộ nhớ mà bạn truy vấn:

<!--en:a1f202d1-->
- **Vì sao `del big` không làm đổi con số `nvidia-smi`:** Các framework sử dụng **bộ cấp phát lưu đệm** giữ lại những khối bộ nhớ GPU đã giải phóng trong vùng dự trữ để tái sử dụng tức thời mà không tốn lệnh gọi chậm tới trình điều khiển CUDA.

<!--en:8c4647a2-->
::: {.slide title="Mổ xẻ bộ nhớ qua một bước huấn luyện" except="mxnet"}

<!--en:5dd358e4-->
[Trọng số + kích hoạt + gradient + moment bộ tối ưu]{.kicker}

<!--en:91d9bccb-->
Theo dõi bộ nhớ GPU đang sống qua một bước huấn luyện của mạng MLP 3 tầng ẩn ($1024 \to 4096 \to 4096 \to 4096 \to 10$, trọng số $4N \approx 144\text{ MiB}$, kích thước batch $B = 4096$) cho thấy thời điểm xuất hiện của bốn thành phần bộ nhớ:

<!--en:0c208b2e-->
- **Kích hoạt vượt quá trọng số ($+192\text{ MiB}$):** Ba tensor đầu ra ẩn kích thước $4096 \times 4096$ ($3 \times 64\text{ MiB} = 192\text{ MiB}$) nằm trong bộ nhớ suốt lượt `forward` rồi được giải phóng dần trong `backward` khi gradient ($+144\text{ MiB}$) và các moment Adam ($+288\text{ MiB}$) xuất hiện.

<!--en:d4c2a4bf-->
::: {.slide title="Mổ xẻ bộ nhớ qua một bước huấn luyện" only="mxnet"}

<!--en:5dd358e4-2-->
[Trọng số + kích hoạt + gradient + moment bộ tối ưu]{.kicker}

<!--en:993006ea-->
- **Trạng thái tham số tĩnh ($16N \approx 576\text{ MiB}$):** Trọng số ($4N = 144\text{ MiB}$), gradient ($4N = 144\text{ MiB}$) và các moment của Adam ($8N = 288\text{ MiB}$).

<!--en:da7fdbe1-->
- **Kích hoạt truyền xuôi động ($\approx 192\text{ MiB}$):** Ba đầu ra ẩn `fp32` kích thước $4096 \times 4096$ ($3 \times 64\text{ MiB}$), đạt đỉnh ngay điểm chuyển giao truyền xuôi/truyền ngược.

<!--en:e0e66f5a-->
::: {.slide title="Mô hình 8B có nằm vừa trên GPU 24 GB hay 80 GB không?"}

<!--en:9a205237-->
[Ngân sách bộ nhớ tĩnh so với động]{.kicker}

<!--en:ac96ef2b-->
- **Suy luận (`16 GB` ở `bf16` so với `32 GB` ở `fp32`):** Bản `bf16` nằm vừa trên một GPU `24 GB` và vẫn còn dư `8 GB` cho bộ nhớ đệm KV cùng các kích hoạt.

<!--en:12aa9087-->
- **Huấn luyện (`38.3 GB` chỉ huấn luyện đầu ra so với `128 GB` Adam `fp32` toàn phần):** Tinh chỉnh riêng đầu ra nằm vừa trên một GPU `80 GB`; huấn luyện Adam `fp32` toàn phần đòi hỏi $\ge 2$ GPU.

<!--en:26cf7121-->
- **Tràn bộ nhớ do kích hoạt ($O(K \cdot B \cdot T \cdot d)$):** Hãy giảm một nửa kích thước micro-batch $B$ trước tiên, sau đó bật **checkpoint kích hoạt**.

<!--en:fa5d83dc-->
::: {.slide title="Checkpoint kích hoạt: bộ nhớ O(√K) chỉ với 1 lượt truyền thêm"}

<!--en:21644f0c-->
[Đánh đổi tính toán lấy bộ nhớ kích hoạt]{.kicker}

<!--en:4416c3b2-->
**Checkpoint kích hoạt** (Chen và cộng sự, 2016) chỉ lưu lại ranh giới các phân đoạn và tính lại phần còn lại trong lượt `backward`:

<!--en:d3aecc7b-->
- **Giảm kích hoạt đỉnh $O(K) \to O(\sqrt{K})$:** Chia $K$ tầng thành các phân đoạn cỡ $s$ chỉ giữ $K/s$ tensor ranh giới cộng $s$ tensor nội bộ đang sống (tổng $K/s + s$, đạt cực tiểu tại $s = \sqrt{K}$ với $2\sqrt{K}$ tensor).

<!--en:4d911c2f-->
- **Chi phí tính toán bị chặn:** Tính lại mỗi phân đoạn chỉ tốn thêm một lượt truyền xuôi (tăng khoảng $20\text{--}30\%$ thời gian mỗi bước).

<!--en:c0bc9a8d-->
::: {.slide title="Lập trình checkpoint kích hoạt theo phân đoạn" except="mxnet"}

<!--en:3577dafb-->
[Checkpoint kích hoạt cho chồng khối phần dư]{.kicker}

<!--en:21797b75-->
- Gom các mô-đun `ResidualBlock` thành từng phân đoạn có `segment_size = 4` rồi bọc mỗi phân đoạn bằng hàm checkpoint của framework cho ra gradient chính xác tuyệt đối chỉ trong bộ nhớ $O(\sqrt{K})$.

<!--en:ecff7885-->
::: {.slide title="Gradient khi bật checkpoint kích hoạt khớp với lan truyền ngược thông thường" except="mxnet"}

<!--en:3577dafb-2-->
[Checkpoint kích hoạt cho chồng khối phần dư]{.kicker}

<!--en:7b1a1e83-->
- Việc tính lại kích hoạt không bao giờ làm sai khác toán học: trên chồng tám khối chia thành hai phân đoạn, mọi gradient đều khớp hoàn toàn với lan truyền ngược tiêu chuẩn:

<!--en:04292743-->
::: {.slide title="Kết quả đo: giảm >50% bộ nhớ bước lặp đổi lấy ~25% thời gian" except="mxnet"}

<!--en:f5963e5e-->
[16 khối phần dư trên GPU]{.kicker}

<!--en:1b677c70-->
Trên chồng 16 khối phần dư ($d = 1024$, kích thước batch $B = 8192$, phân đoạn bốn khối), checkpoint kích hoạt cắt giảm bộ nhớ đỉnh của bước lặp từ $\sim 1.1\text{ GiB}$ xuống còn $\sim 0.45\text{--}0.5\text{ GiB}$:

<!--en:deaf5da7-->
::: {.slide title="Kiểm soát bộ nhớ kích hoạt khi không có API theo phân đoạn" only="mxnet"}

<!--en:d9b13bc2-->
[Kiểm soát dung lượng kích hoạt]{.kicker}

<!--en:74dac4f5-->
- **Co giãn tuyến tính theo kích thước batch (tích lũy gradient):** Giảm một nửa kích thước minibatch vật lý $B$ giúp giảm một nửa bộ nhớ kích hoạt trong khi tích lũy qua 2 nửa batch vẫn bảo toàn bước cập nhật hiệu dụng.

<!--en:65be1c3b-->
- **Quy tắc giải tích $\sqrt{K}$:** Chia $K = 16$ khối thành các phân đoạn dài $s = \sqrt{16} = 4$ khối cắt giảm số kích hoạt phải lưu từ $16$ xuống còn $16/4 + 4 = 8$ tensor.

<!--en:3638837e-->
::: {.slide title="Tích hợp đặt thiết bị tự động vào d2l.Trainer"}

<!--en:935f0267-->
[Bộ huấn luyện nhận biết thiết bị]{.kicker}

<!--en:f90988b2-->
- `d2l.Trainer` chuyển mô hình lên `self.gpus[0]` trong `prepare_model` và chuyển từng minibatch trong `prepare_batch`, tự động quay về CPU khi không có GPU.

<!--en:ba315cbc-->
::: {.slide title="Đo thời gian bộ huấn luyện nhận biết thiết bị trên CPU và GPU"}

<!--en:935f0267-2-->
[Bộ huấn luyện nhận biết thiết bị]{.kicker}

<!--en:6f6eea49-->
- **Vì sao mô hình nhỏ chỉ tăng tốc khiêm tốn trên GPU:** Trên mạng MLP Fashion-MNIST bề rộng 256, các ma trận tối đa chỉ cỡ $784 \times 256$ nên độ trễ nạp dữ liệu và gọi nhân từ Python chiếm ưu thế; GPU chỉ mang lại mức tăng tốc $100\times$ một khi các tầng rộng, tích chập và chú ý chi phối khối lượng tính toán.

<!--en:9e5865e3-->
::: {.slide title="Kiểm tra khái niệm: hàng đợi bất đồng bộ và bộ nhớ kích hoạt"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:7185e946-->
Kiểm tra trực giác hệ thống của bạn qua ba tình huống sau:

<!--en:4e5555d5-->
1. Một vòng lặp huấn luyện trên GPU thực thi câu lệnh `if loss < best_loss: best_loss = loss` ở mọi bước minibatch. Vì sao chỉ một câu lệnh `if` này lại làm giảm hiệu suất khai thác GPU, và bạn nên viết lại nó như thế nào?

<!--en:2588e01e-->
2. Một mô hình Transformer sâu xếp chồng $K = 36$ khối giống hệt nhau. Có bao nhiêu tensor kích hoạt đầu vào của khối được giữ tại thời điểm đỉnh của lượt truyền ngược khi không dùng checkpoint kích hoạt ($s = 36$), khi bật checkpoint kích hoạt ở mọi khối ($s = 1$) và khi dùng kích thước phân đoạn tối ưu $s = \sqrt{36} = 6$?

<!--en:4a47e46c-->
3. Khi bạn xóa một tensor GPU nặng `2 GiB`, bộ đếm bộ nhớ đã cấp phát của framework giảm đi `2 GiB`, nhưng `nvidia-smi` không thay đổi chút nào. Vì sao?

<!--en:557b98b6-->
**Đáp án:**

<!--en:b707bb8d-->
1. **Việc tính giá trị `bool` của Python (`loss < best_loss`) ép đồng bộ hóa CPU–GPU ở mọi bước**, rút cạn hàng đợi lệnh. Cách sửa: cập nhật `best_loss = minimum(best_loss, loss)` ngay trên thiết bị và chỉ đọc về máy chủ mỗi epoch một lần.

<!--en:98883d91-->
2. **Số kích hoạt khối lưu trữ ở mức đỉnh ($K/s + s$):** Không dùng checkpoint kích hoạt giữ $36$; chọn $s = 1$ giữ $36/1 + 1 = 37$; chọn tối ưu $s = 6$ chỉ giữ $36/6 + 6 = 12$ (giảm $3\times$).

<!--en:cb00f757-->
3. **Bộ cấp phát lưu đệm giữ lại các khối vừa giải phóng trong vùng dự trữ của nó** để cấp cho các tensor sau này mà không trả chúng về trình điều khiển CUDA (`nvidia-smi`).

<!--en:1cd6e238-->
::: {.slide title="Tóm tắt: GPU, thiết bị và ngân sách bộ nhớ"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:67063ea2-->
- **Đặt cùng thiết bị và hàng đợi bất đồng bộ:** Chuyển mô hình sang GPU trước khi khởi tạo bộ tối ưu, chỉ truyền từng batch một lần tại ranh giới, và tránh nghẽn đồng bộ hóa về máy chủ ở từng bước.

<!--en:2f51346d-->
- **Đo kiểm chuẩn và các góc nhìn bộ nhớ:** Luôn khởi động và đồng bộ hóa quanh đồng hồ đo GPU; phân biệt rõ số byte đang sống với vùng dự trữ của bộ cấp phát lưu đệm và `nvidia-smi`.

<!--en:99902994-->
- **Checkpoint kích hoạt:** Chia phân đoạn $K$ tầng theo $s = \sqrt{K}$ giúp cắt giảm bộ nhớ kích hoạt từ $O(K)$ xuống $O(\sqrt{K})$ đổi lấy $\sim 25\text{--}33\%$ tính toán tăng thêm.
