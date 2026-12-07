<!--en:412e09c0-->
# Song song dữ liệu trong thực tế

<!--en:0ee7f281-->
Trong :numref:`sec_multi_gpu`, vòng lặp song song dữ liệu tự viết của chúng ta đã làm LeNet chạy chậm hơn trên hai GPU vì hai lý do: một luồng Python duy nhất phát lệnh kernel tuần tự tới cả hai GPU, và phép allreduce phải đợi đến khi toàn bộ lượt truyền ngược kết thúc dù gradient của các tầng cuối đã sẵn sàng từ sớm hơn nhiều.

<!--en:b84b4541-->
Các công cụ song song dữ liệu trong thực tế sản xuất loại bỏ cả hai nút cổ chai này: chúng hoặc chạy một tiến trình máy chủ riêng cho mỗi GPU, hoặc biên dịch một chương trình phân mảnh duy nhất trải trên mọi GPU, đồng thời gom gradient vào các *bucket* để khởi chạy allreduce ngay khi từng bucket đầy lên trong lượt truyền ngược. Để kiểm tra bao nhiêu phần trao đổi gradient có thể ẩn đằng sau tính toán truyền ngược, ta chuyển từ LeNet sang ResNet-18 trên ảnh Fashion-MNIST cỡ $64 \times 64$ (2.2G phép nhân-cộng mỗi ảnh, khoảng 300 FLOP huấn luyện trên mỗi byte của khối gradient 45 MB, giữ một card RTX 4090 bận khoảng 100 ms cho mỗi bước 256 ảnh). Ta kiểm chứng chính xác những gì bước song song tính toán qua bài kiểm tra một bước, đồng thời đo độ mở rộng yếu và mở rộng mạnh trên một, hai và bốn GPU đối chiếu với mô hình chi phí.

<!--en:607aceb6-->
## Song song dữ liệu cấp sản xuất

<!--en:c7dc4357-->
### Mô hình thực thi

<!--en:ea6097a1-->
Mọi framework hiện đại đều điều khiển $k$ GPU theo một trong hai thiết kế *một chương trình, nhiều dữ liệu* (SPMD):

<!--en:88ca6568-->
1. **Đa tiến trình ($k$ bản sao + thư viện tập thể):** Trình khởi chạy bật $k$ tiến trình Python độc lập – mỗi GPU một tiến trình, mang *hạng* (rank) riêng thuộc $\{0, \ldots, k-1\}$ và luồng CPU riêng – đồng bộ hóa gradient qua NCCL. Bất kỳ mã Python nào cũng có thể chạy bên trong từng tiến trình.

<!--en:491cd6bd-->
2. **Một chương trình do trình biên dịch phân hoạch:** Người dùng viết bước huấn luyện như trên một thiết bị và chú thích cách phân mảnh đầu vào trên lưới thiết bị; trình biên dịch tự động phân hoạch tính toán cũng như chèn và lập lịch các phép toán tập thể :cite:`Xu.Lee.Chen.ea.2021`.

<!--en:ced4e3e3-->
PyTorch dùng thiết kế đa tiến trình: `torchrun` khởi chạy $k$ tiến trình và `DistributedDataParallel` (DDP) bọc quanh mô hình. Vì một notebook chỉ là một tiến trình đơn lẻ, hàm phụ trợ `torchrun` của ta ghi một kịch bản khép kín ra tệp tạm, chạy `torchrun --standalone --nproc-per-node=k`, rồi phân tích kết quả JSON của từng hạng.

<!--en:db9b0d11-->
JAX dùng thiết kế do trình biên dịch phân hoạch: `nnx.jit` biên dịch bước huấn luyện một thiết bị, và việc đặt tham số nhân bản (`P()`) cạnh đầu vào phân mảnh theo trục batch (`P('data')`) khiến bộ phân hoạch Shardy/GSPMD tự động chèn phép allreduce cho gradient.

<!--en:f7aad6d2-->
### Chồng lấp truyền thông với lượt truyền ngược

<!--en:d27667dd-->
Các framework sản xuất đóng gói gradient vào những *bucket* cỡ vài chục megabyte theo thứ tự tầng đảo ngược (đúng thứ tự mà lan truyền ngược sinh ra chúng) và phát lệnh allreduce bất đồng bộ cho từng bucket ngay khi gradient cuối cùng của bucket đó sẵn sàng :cite:`Li.Zhao.Varma.ea.2020` (:numref:`fig_ddp_overlap`).

<!--en:363b5d96-->
![Trên: phép allreduce chờ toàn bộ lượt truyền ngược hoàn tất. Dưới: gradient được gom thành các bucket, và allreduce của mỗi bucket bắt đầu ngay khi lượt truyền ngược vừa tính xong bucket đó. Chỉ còn bucket cuối cùng chạy sau khi lượt truyền ngược kết thúc, còn các bucket trước đó chỉ được che khuất hoàn toàn nếu mỗi phép allreduce hoàn tất trong lúc lượt truyền ngược vẫn đang chạy.](../img/mdl-perf-ddp-overlap.svg)

<!--en:05f02a8e-->
Kích thước bucket tạo ra sự đánh đổi giữa độ trễ mỗi lời gọi $\alpha$ và khả năng chồng lấp: bucket quá nhỏ phải trả chi phí $\alpha$ rất nhiều lần, còn một bucket khổng lồ duy nhất lại không thể bắt đầu trước khi lượt truyền ngược kết thúc. Theo *mô hình bucket* lý tưởng về chồng lấp (giả sử liên kết liên GPU đủ nhanh để truyền xong mỗi bucket trước khi bucket kế tiếp đầy và việc truyền thông không làm chậm các kernel truyền ngược chạy đồng thời), mọi bucket ngoại trừ bucket cuối cùng đều được ẩn đằng sau lượt truyền ngược.

<!--en:7d28b52b-->
DDP đóng bucket đầu tiên ở mức 1 MiB và các bucket tiếp theo ở mức 25 MiB (`bucket_cap_mb`). Với 45 MB gradient của ResNet-18, DDP tạo ba bucket cỡ khoảng 9, 26 và 9 MB (bucket 9 MB cuối cùng chứa các tầng đầu mạng vốn được tính sau cùng).

<!--en:3af6d37e-->
XLA gộp các phép allreduce gradient tới ngưỡng 30 MiB (`--xla_gpu_all_reduce_combine_threshold_bytes`), đóng gói 45 MB gradient của ResNet-18 thành hai cặp `all-reduce-start` / `all-reduce-done` bất đồng bộ được lập lịch chạy đồng thời với tính toán truyền ngược.

<!--en:c6d66c16-->
### Bước huấn luyện

<!--en:98c1ff7a-->
Ta định nghĩa mạng ResNet-18 cho ảnh nhỏ của :numref:`sec_resnet` (được đánh dấu `#@save` để dùng cho :numref:`chap_cv`) và đếm số byte gradient $S$ của nó (45 MB ở fp32):

<!--en:c4b82ea0-->
Tiếp theo, ta nạp Fashion-MNIST rồi tính số lượng tham số `num_params` cùng dung lượng gradient fp32 `S` của ResNet-18:

<!--en:3b6eb283-->
Ta cũng tính danh sách `buckets` chứa các bucket gradient 1 MiB và 25 MiB theo thứ tự ngược mà DDP đóng gói trước khi khởi chạy allreduce.

<!--en:2a8c1699-->
Bây giờ ta định nghĩa bước huấn luyện song song dữ liệu trên ảnh Fashion-MNIST cỡ $64 \times 64$:

<!--en:bbdb1767-->
`TRAIN_DDP` bọc `resnet18` trong `DDP` và đo thời gian `train_step` qua các tiến trình (hỗ trợ tùy chọn `model.no_sync()` và đo vết kernel).

<!--en:45b09c1b-->
`setup` nhân bản mô hình và tập dữ liệu trên lưới `'data'`, còn `train_step` chạy bước cập nhật SGD đã biên dịch JIT trên chỉ số minibatch phân mảnh `idx`.

<!--en:6b9ff784-->
### Kiểm tra một bước

<!--en:9588c6d3-->
Khác với LeNet, ResNet-18 chứa chuẩn hóa theo batch (:numref:`sec_batch_norm`), chuẩn hóa từng kênh theo kỳ vọng và phương sai trên minibatch của nó. Khi một minibatch gồm 256 mẫu được chia đôi qua hai GPU, mỗi GPU chuẩn hóa theo thống kê phân mảnh 128 mẫu của riêng nó (khớp với tích lũy gradient qua hai micro-batch 128 mẫu trên một GPU), hay hai GPU đồng bộ hóa thống kê toàn cục 256 mẫu qua các card? Ta hãy kiểm tra bước cập nhật hai GPU đối chiếu với cả hai mốc tham chiếu một GPU này.

<!--en:3f4081f7-->
Mặc định, PyTorch DDP chuẩn hóa phân mảnh của mỗi GPU bằng thống kê cục bộ trên phân mảnh đó – khớp với hai nửa tích lũy tới cỡ $10^{-7}$ nhưng lệch vài phần trăm so với thống kê toàn batch (chuyển sang `nn.SyncBatchNorm` sẽ đồng bộ hóa thống kê toàn cục với cái giá là thêm các phép toán tập thể; Bài tập :exref:`ex_mgp-syncbn`).

<!--en:e698ab3f-->
Vì trục batch được phân mảnh qua trục lưới `'data'` ở chế độ `Auto`, bộ phân hoạch của XLA tính kỳ vọng và phương sai chuẩn hóa theo batch trên phạm vi toàn cục khắp minibatch – khớp với bước 256 mẫu trên một GPU và chèn thêm các phép allreduce nhỏ cho thống kê chuẩn hóa theo batch từng kênh bên cạnh hai bộ đệm gradient lớn:

<!--en:18691108-->
Biên dịch `train_step` trên lưới đa GPU và áp dụng `allreduce_megabytes` cho thấy hai phép allreduce gradient lớn (`big`, với bộ đệm cuối ghi nhận là `last_bucket`) đi cùng các phép allreduce nhỏ theo từng kênh của chuẩn hóa theo batch:

<!--en:f42cdf9b-->
## Độ mở rộng trên bốn GPU

<!--en:273845bf-->
Bây giờ ta đo độ mở rộng yếu (256 mẫu mỗi GPU) và độ mở rộng mạnh (512 mẫu toàn cục) qua $k \in \{1, 2, 4\}$ GPU.

<!--en:f437de37-->
Trước tiên, ta đo $\beta_\textrm{link}$ trên một phép allreduce thuần 256 MB qua NCCL và so sánh hai dự đoán cho thời gian truyền thông lộ ra $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ dưới chế độ mở rộng yếu:

<!--en:e9dfabbd-->
1. **Không chồng lấp:** toàn bộ phép allreduce dạng vòng cho $S = 45$ MB đều lộ ra ($\frac{2(k-1)}{k} S \beta_\textrm{link}$).

<!--en:0fb0c95f-->
2. **Chồng lấp bucket hoàn toàn:** chỉ còn bucket/bộ đệm cuối cùng ($last\_bucket$) lộ ra sau khi lượt truyền ngược kết thúc.

<!--en:bf36961e-->
Gọi `allreduce_beta()` thu được chi phí liên kết đo thực tế `beta_link`, từ đó ta tính `exposed[k]` cho $k \in \{2, 4\}$ GPU theo cả hai mô hình không chồng lấp ($2(k-1)S\beta_\textrm{link}/k$) và chồng lấp hoàn toàn (`last_bucket`):

<!--en:b6403425-->
Ta tiến hành đo kiểm mở rộng yếu ở mức 256 mẫu mỗi GPU (`step_time(k, 256)`) qua $k \in \{1, 2, 4\}$ GPU và đối chiếu thông lượng đo được, hiệu suất mở rộng cùng chi phí lộ ra `weak[k] - weak[1]` với cả hai dự đoán:

<!--en:fabf84c6-->
Ở băng thông bus khoảng 2.4 GB/s, một phép allreduce không chồng lấp cỡ 45 MB mất khoảng 18 ms trên hai GPU và khoảng 28 ms trên bốn GPU. Trong các phép đo mở rộng yếu của ta, bốn GPU đạt thông lượng gấp $3.1\text{--}3.3\times$ một GPU (hiệu suất mở rộng 77–83%), bám sát dự đoán *không chồng lấp* và thấp hơn hẳn dự đoán chồng lấp hoàn toàn của mô hình bucket.

<!--en:8c2f51ca-->
Dưới chế độ mở rộng mạnh (cố định batch toàn cục 512 mẫu, nên mỗi GPU trong $k$ GPU xử lý $512/k$ mẫu trong khi dung lượng truyền thông giữ nguyên), hiệu suất còn giảm mạnh hơn nữa tại $k = 4$:

<!--en:b5d509d0-->
### Giả định của mô hình bucket

<!--en:4ca093b8-->
Vì sao chồng lấp lại che khuất được ít truyền thông đến vậy? Mô hình bucket giả định rằng (1) phép allreduce của mỗi bucket bắt đầu ngay trong lượt truyền ngược, (2) NCCL chạy đúng tốc độ đo kiểm thuần của nó và (3) các kernel tính toán truyền ngược không bị chậm đi khi NCCL chạy song hành. Đo vết GPU 0 qua ba cấu hình (1 GPU, 2 GPU không truyền thông và 2 GPU có truyền thông) sẽ kiểm tra cả ba giả định trên:

<!--en:beb7c03b-->
Chạy `profile_step` ở mức $b = 256$ mẫu mỗi GPU qua ba cấu hình (một GPU, hai GPU không đồng bộ hóa gradient và hai GPU có allreduce) giúp tách thời gian thực tế mỗi bước thành thời gian tính toán trên thiết bị và thời gian chạy kernel NCCL:

<!--en:6292a865-->
Hai GPU không truyền thông chạy từng bước nhanh đúng bằng một GPU, và các kernel của NCCL chạy mất 20–22 ms (khớp với mốc đo thuần 18 ms). Giả định bị phá vỡ chính là giả định thứ ba: **khi NCCL chạy đồng thời với lượt truyền ngược, bản thân các kernel tính toán bị chậm đi 8–13 ms**. Trên những GPU không có truy cập ngang hàng trực tiếp, NCCL sao chép dữ liệu qua bộ nhớ máy chủ bằng chính các kernel SM trên GPU của nó, chiếm dụng các bộ đa xử lý luồng (SM) và băng thông bộ nhớ mà đáng lẽ lượt truyền ngược được sử dụng.

<!--en:44901085-->
Một cờ NCCL không công bố trong tài liệu (`NCCL_SHM_USE_CUDA_MEMCPY=1`, có mặt ở NCCL 2.28–2.30) có thể chuyển các phép sao chép qua bộ nhớ máy chủ đó sang bộ máy sao chép DMA của GPU trong các bài đo vi mô thuần:

<!--en:deda2485-->
Chính cờ này lại gây treo cứng (deadlock) DDP khi các phép allreduce chồng lấp với tính toán truyền ngược.

<!--en:e5ef6ff2-->
Trên các GPU trung tâm dữ liệu nối bằng NVLink (450–900 GB/s mỗi chiều, :numref:`subsec_hw-interconnects`), phép allreduce 45 MB của ResNet-18 hoàn tất chưa tới một mili-giây và đạt độ mở rộng gần như tuyến tính. Tuy nhiên, ngay cả khi mở rộng lý tưởng, song song dữ liệu vẫn nhân bản toàn bộ $16N$ byte trạng thái tham số và bộ tối ưu trên mọi card; :numref:`sec_sharding` sẽ phân hoạch trạng thái đó qua các GPU.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:36948aa3-->
Song song dữ liệu cấp sản xuất điều khiển $k$ GPU thông qua $k$ tiến trình độc lập đồng bộ bằng NCCL hoặc thông qua một chương trình duy nhất do trình biên dịch phân hoạch, gom gradient vào các bucket 25–30 MiB để chồng lấp allreduce với lượt truyền ngược. Bài kiểm tra một bước đối chiếu với các mốc tham chiếu một GPU cho biết chuẩn hóa theo batch dùng thống kê trên từng phân mảnh hay thống kê toàn cục qua các phép toán tập thể bổ sung. Trên bốn card RTX 4090 của ta (truyền thông qua bộ nhớ máy chủ ở băng thông bus 2.4 GB/s), bốn GPU mang lại thông lượng gấp $3.1\text{--}3.3\times$ một GPU dưới mở rộng yếu, và đo vết kernel cho thấy sự tranh chấp SM từ các kernel NCCL trung chuyển qua máy chủ đã lấy lại phần lớn thời gian tiết kiệm được nhờ chồng lấp truyền thông với tính toán truyền ngược.

<!--en:2294243a-->
## Bài tập

<!--en:7e19e56e-->
1. [code] **Chia tách dữ liệu.** Trong `TRAIN_DDP`, hạng $r$ lấy lát cắt bắt đầu từ $(sk + r)b$ ở bước $s$ từ một hoán vị ngẫu nhiên dùng chung.
    1. Hãy bỏ `rank` khỏi độ lệch này để mọi tiến trình đều lấy cùng $b$ mẫu như nhau. Hãy dự đoán `step_time` tại $k = 2$ và gradient trung bình sẽ hành xử ra sao, rồi kiểm chứng bằng cách in tổng kiểm minibatch trên từng hạng.
    1. Hãy khôi phục độ lệch nhưng gán cho mỗi hạng một hạt giống ngẫu nhiên khác nhau. Tính chất nào của phép chia minibatch bị mất đi?
    1. Hãy đề xuất một phép kiểm tra khẳng định nhẹ lúc chạy nhằm bắt lỗi các hạng nhận phân mảnh dữ liệu trùng nhau ngay ở bước đầu tiên.

<!--en:3de9337c-->
1. [code] **Chia tách dữ liệu.** Trong `minibatches`, các chỉ số được đặt bằng `P('data')`.
    1. Hãy đặt chúng bằng `P()` để mọi GPU đều nhận toàn bộ chỉ số. Hãy dự đoán hàm `train_step` sau biên dịch chứa những phép toán tập thể nào và `step_time(2, 256)` so với `step_time(1, 256)` ra sao, rồi kiểm tra cả hai.
    1. Hãy khôi phục `P('data')` và bên trong `train_step` ép `X[idx]` theo `NamedSharding(mesh, P(None, 'data'))`, chia chiều cao ảnh qua các GPU. Các GPU lân cận phải trao đổi những giá trị biên nào cho phép tích chập cỡ $3 \times 3$, và phép toán tập thể nào xuất hiện trong mã HLO biên dịch?

<!--en:77f4c861-->
2. **Ngoại suy mở rộng yếu.** Giả sử một bước trên $k$ GPU tốn thời gian một GPU là $t_1$ cộng với phần truyền thông lộ ra tỷ lệ thuận với lưu lượng vòng $2(k-1)S/k$.
    1. Hãy biểu diễn hiệu suất mở rộng yếu $E(k) = t_1 / t_{\textrm{step}}(k)$ theo một hằng số duy nhất, hiệu chuẩn hằng số đó từ giá trị đo $E(2)$ rồi so sánh dự đoán cho $E(4)$ với giá trị đo được trong :numref:`subsec_mgp-scaling`.
    1. Khi tích lũy gradient qua $a$ micro-batch cỡ 256 mẫu mỗi GPU (chỉ truyền thông ở micro-batch cuối cùng), hãy tìm giá trị $a$ nhỏ nhất nâng được $E(4)$ lên 95% và nêu cách kích thước batch toàn cục thay đổi.

<!--en:553c3576-->
3. [code] **Kích thước bucket.** ● Hãy mô hình hóa chồng lấp bucket (:numref:`fig_ddp_overlap`) bằng cách giả sử lượt truyền ngược có thời lượng $t_b$ giải phóng $n$ bucket bằng nhau tại các thời điểm $i\,t_b/n$ ($i = 1, \ldots, n$), và phép allreduce của mỗi bucket chạy tuần tự hết $\alpha + \tau/n$, trong đó $\tau = S\,\beta_\textrm{link}$.
    1. Hãy chứng minh rằng phần truyền thông lộ ra sau khi lượt truyền ngược kết thúc là
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       và tìm $n$ tối ưu khi $\tau < t_b$ so với khi $\tau > t_b$.
    1. Hãy quét `bucket_cap_mb` trong `DDP` từ 1 MB đến 100 MB tại $k = 2$ và so sánh phần truyền thông lộ ra đo được với mô hình.
   :exlabel:`ex_mgp-buckets`

<!--en:bf6b432e-->
4. [code] **Chuẩn hóa theo batch đồng bộ.** ● Bài kiểm tra một bước ở :numref:`subsec_mgp-production` cho thấy DDP mặc định chuẩn hóa từng phân mảnh bằng thống kê cục bộ.
    1. Hãy chuyển đổi `model` trong `CHECK_DDP` bằng `nn.SyncBatchNorm.convert_sync_batchnorm` trước khi bọc trong `DDP` rồi lặp lại bài kiểm tra. Bây giờ kết quả khớp với mốc tham chiếu một GPU nào?
    1. Hãy đếm số phép toán tập thể tăng thêm mỗi bước do `SyncBatchNorm` tạo ra, đo `step_time` tại $k = 2$ và $k = 4$, rồi giải thích vì sao thời gian của chúng vượt xa tích giữa dung lượng byte với $\beta_\textrm{link}$.
   :exlabel:`ex_mgp-syncbn`

<!--en:8e21cfd8-->
3. [code] **Kích thước bucket.** ● Hãy mô hình hóa chồng lấp bucket (:numref:`fig_ddp_overlap`) bằng cách giả sử lượt truyền ngược có thời lượng $t_b$ giải phóng $n$ bucket bằng nhau tại các thời điểm $i\,t_b/n$ ($i = 1, \ldots, n$), và phép allreduce của mỗi bucket chạy tuần tự hết $\alpha + \tau/n$, trong đó $\tau = S\,\beta_\textrm{link}$.
    1. Hãy chứng minh rằng phần truyền thông lộ ra sau khi lượt truyền ngược kết thúc là
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       và tìm $n$ tối ưu khi $\tau < t_b$ so với khi $\tau > t_b$.
    1. Hãy quét `--xla_gpu_all_reduce_combine_threshold_bytes` từ 1 MB đến 100 MB trong các tiến trình mới, đếm số phép allreduce gradient thu được và so sánh phần truyền thông lộ ra đo được với mô hình.
   :exlabel:`ex_mgp-buckets`

<!--en:20d756af-->
4. [code] **Thống kê chuẩn hóa theo batch.** ● Dưới `nnx.jit` với các trục lưới `Auto`, chuẩn hóa theo batch tính thống kê toàn cục trên mọi GPU.
    1. Hãy giải trình con số 74 phép allreduce nhỏ trong `allreduce_megabytes(compiled)` dựa trên số tầng `BatchNorm` của `resnet18` cùng lượt truyền xuôi và truyền ngược.
    1. Hãy gọi `model.eval()` trước khi biên dịch để `BatchNorm` dùng trung bình trượt thay cho thống kê batch, kiểm chứng rằng các phép allreduce nhỏ biến mất và đo xem chúng tốn bao nhiêu thời gian bước tại $k = 1, 2, 4$.
   :exlabel:`ex_mgp-syncbn`

<!--en:423a7b67-->
[Thảo luận](https://d2l.discourse.group/t/36792)

<!--en:3f48dac5-->
Song song dữ liệu phân tán (DDP) trong thực tế: gom bucket và chồng lấp<br>**SPMD đa tiến trình so với trình biên dịch · gom bucket gradient · chồng lấp truyền ngược · ngữ nghĩa BatchNorm · mở rộng và tranh chấp SM**

<!--en:c39f4f82-->
::: {.slide title="Từ LeNet minh họa sang ResNet-18 nặng tính toán" only="pytorch"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:26271afe-->
- **Vì sao LeNet bị nghẽn ở §{sec_multi_gpu}:** Một luồng Python phát lệnh tuần tự tới cả hai GPU ($k \cdot h_{\textrm{step}}$), và allreduce phải chờ `backward()` chạy xong.

<!--en:766d3bf2-->
- **Cách khắc phục của DDP sản xuất:** Khởi tạo **1 tiến trình cho mỗi GPU** (`torchrun`), phát lệnh allreduce theo từng bucket *ngay trong* `backward()`.

<!--en:6fb6c76f-->
- **Bài đo ResNet-18 ($64 \times 64$, $b=256$):** Giữ mỗi card RTX 4090 bận $\sim 100\text{ ms/step}$ trên $11.2\text{M}$ tham số ($S = 45\text{ MB}$), bộc lộ rõ khả năng chồng lấp truyền thông thực tế.

<!--en:baf56e1b-->
::: {.slide title="Từ LeNet minh họa sang ResNet-18 nặng tính toán" only="jax"}

<!--en:e02fdbdc-2-->
[Động lực]{.kicker}

<!--en:26271afe-2-->
- **Vì sao LeNet bị nghẽn ở §{sec_multi_gpu}:** Một luồng Python phát lệnh tuần tự tới cả hai GPU ($k \cdot h_{\textrm{step}}$), và allreduce phải chờ `backward()` chạy xong.

<!--en:01ea7f28-->
- **Cách khắc phục song song dữ liệu biên dịch:** Biên dịch **1 chương trình đa GPU** (`jax.jit`) mà các phép allreduce do XLA chèn vào chạy *ngay trong* lượt truyền ngược.

<!--en:6fb6c76f-2-->
- **Bài đo ResNet-18 ($64 \times 64$, $b=256$):** Giữ mỗi card RTX 4090 bận $\sim 100\text{ ms/step}$ trên $11.2\text{M}$ tham số ($S = 45\text{ MB}$), bộc lộ rõ khả năng chồng lấp truyền thông thực tế.

<!--en:b26faf98-->
::: {.slide title="SPMD đa tiến trình: mỗi GPU một tiến trình Python" only="pytorch"}

<!--en:728ab2d9-->
[Mô hình thực thi]{.kicker}

<!--en:e8d87c33-->
- **SPMD đa tiến trình (`torchrun` + `DDP`):** Khởi tạo $k$ tiến trình Python độc lập (mỗi GPU 1 tiến trình); các hook autograd kích hoạt allreduce theo bucket bất đồng bộ qua NCCL ngay trong `backward()`.

<!--en:39fdb034-->
::: {.slide title="SPMD do trình biên dịch phân hoạch: một chương trình cho k GPU" only="jax"}

<!--en:728ab2d9-2-->
[Mô hình thực thi]{.kicker}

<!--en:104e3863-->
- **SPMD do trình biên dịch phân hoạch (`jax.jit` + `Mesh`):** Một tiến trình duy nhất truy vết hàm một thiết bị có chú thích `NamedSharding`; XLA (GSPMD/Shardy) tự chèn và chồng lấp các phép toán tập thể NCCL trong HLO.

<!--en:d99e3656-->
::: {.slide title="Cách DDP sản xuất khắc phục vòng lặp tự viết" only="pytorch"}

<!--en:88567b84-->
[PyTorch DDP]{.kicker}

<!--en:12285187-->
- **Phát lệnh song song từ máy chủ ($1 \cdot h_{\textrm{step}}$):** Mỗi hạng trong $k$ hạng `torchrun` điều khiển GPU riêng của nó đồng thời, xóa bỏ nút cổ chai một luồng $k \cdot h_{\textrm{step}}$.

<!--en:5ef8f6b9-->
- **Phép toán tập thể NCCL dạng vòng/cây:** Thay thế cơ chế gom/phát hình sao nghẽn tại nút trung tâm $O(kS)$ bằng phép toán tập thể NCCL tối ưu băng thông $\frac{2(k-1)}{k}S$.

<!--en:24610f06-->
- **Hook truyền ngược theo đường ống:** Kích hoạt allreduce bất đồng bộ trên các bucket $25\text{ MiB}$ theo thứ tự ngược trong lúc các tầng đầu mạng vẫn đang lan truyền ngược.

<!--en:227417f6-->
::: {.slide title="Cách phân hoạch của trình biên dịch tự động hóa song song dữ liệu" only="jax"}

<!--en:d7ab51d6-->
[JAX Sharded JIT]{.kicker}

<!--en:f007d007-->
- **Mã người dùng như trên một thiết bị:** Bạn viết hàm `train_step(model, opt, X, y, idx)` thông thường mà không cần gọi thủ công `shard_map`, `ravel_pytree` hay `lax.psum`.

<!--en:02f501bb-->
- **Tự động tổng hợp phép toán tập thể:** Đánh dấu trọng số nhân bản (`P()`) và chỉ số batch phân mảnh (`P('data')`) báo cho XLA tự động chèn các phép allreduce gradient.

<!--en:24644b2a-->
- **Gộp bất đồng bộ ngưỡng 30 MiB:** XLA hợp nhất các phép allreduce tới $30\text{ MiB}$ và lập lịch tính toán truyền ngược xen giữa `all-reduce-start` và `all-reduce-done`.

<!--en:51ec55b7-->
::: {.slide title="Mỗi GPU một tiến trình với torchrun và DDP" only="pytorch"}

<!--en:923104f1-->
[Quy trình đa tiến trình]{.kicker}

<!--en:dd16d8cb-->
`torchrun --standalone --nproc-per-node=k` khởi tạo $k$ tiến trình; mỗi tiến trình gắn với GPU được giao qua `LOCAL_RANK` và bọc mô hình trong `DDP`:

<!--en:43426f53-->
DDP phát quảng bá tham số và bộ đệm ban đầu từ hạng $0$ ngay lúc khởi tạo, đồng thời đăng ký các hook autograd lên mọi tham số để kích hoạt allreduce NCCL theo bucket trong `backward()`.

<!--en:627c56f7-->
::: {.slide title="Đặt dữ liệu khai báo trên lưới với NamedSharding" only="jax"}

<!--en:081419f0-->
[Quy trình phân mảnh trên lưới]{.kicker}

<!--en:966ce62e-->
Trong JAX, ta viết `train_step` hệt như cho một GPU đơn lẻ, nhân bản mô hình (`P()`) và phân mảnh chỉ số minibatch (`P('data')`) trên lưới `Auto`:

<!--en:ae45aa85-->
Vì `model` được nhân bản (`P()`) còn `idx` được phân mảnh (`P('data')`), việc lấy vi phân hàm mất mát trung bình trên `'data'` tự động đòi hỏi một phép allreduce qua `'data'` để giữ các tham số sau cập nhật tiếp tục được nhân bản.

<!--en:fe5a93a6-->
::: {.slide title="Chồng lấp allreduce theo bucket với lan truyền ngược"}

<!--en:be09af21-->
[Chồng lấp truyền thông]{.kicker}

<!--en:6fbdd9fc-->
- **Sinh gradient theo thứ tự ngược:** Lan truyền ngược tính gradient từ tầng đầu ra cuối cùng lùi dần về tầng đầu vào đầu tiên.

<!--en:49953467-->
- **Đường ống hóa truyền thông và tính toán:** Đóng gói gradient vào các **bucket** cỡ $25\text{--}30\text{ MiB}$ theo thứ tự tham số đảo ngược giúp phép allreduce của từng bucket chạy trên luồng truyền thông riêng trong khi các tầng phía trước vẫn đang lan truyền ngược.

<!--en:5efbf928-->
::: {.slide title="Đánh đổi kích thước bucket và mô hình bucket lý tưởng"}

<!--en:e65677b7-->
[Mô hình bucket]{.kicker}

<!--en:d9fba47b-->
- **Bucket cực nhỏ ($c \gg 1$) so với 1 bucket khổng lồ ($c = 1$):** Bucket nhỏ phải trả độ trễ $c\alpha$ hàng chục lần; một bucket khổng lồ phải đợi toàn bộ lượt truyền ngược kết thúc.

<!--en:1253f937-->
- **Điểm cân bằng 25–30 MiB:** Khi chồng lấp lý tưởng (liên kết nhanh, không tranh chấp SM), mọi bucket trừ bucket cuối cùng $S_{\textrm{last}}$ đều được ẩn sau lan truyền ngược.

<!--en:0ca0117e-->
::: {.slide title="Gom bucket theo thứ tự ngược trong PyTorch DDP (1 và 25 MiB)" only="pytorch"}

<!--en:976c295c-->
[Các bucket DDP]{.kicker}

<!--en:1a6f49c1-->
PyTorch DDP đóng bucket đầu tiên ở $1\text{ MiB}$ (để truyền thông bắt đầu gần như ngay lập tức) và các bucket tiếp theo ở `bucket_cap_mb = 25` ($25\text{ MiB} = 26.2\text{ MB}$):

<!--en:d6d59017-->
- **Bố cục bucket của ResNet-18 (tổng $S = 44.7\text{ MB}$):** Duyệt `reversed(list(net.parameters()))` tạo thành ba bucket cỡ **$9.5\text{ MB}$, $26.5\text{ MB}$ và $8.7\text{ MB}$** (riêng một tensor trọng số `Conv2d` giai đoạn cuối cỡ $9.4\text{ MB}$ đã vượt ngưỡng trần đầu tiên $1\text{ MiB}$).

<!--en:713a9638-->
- **Dự đoán chồng lấp lý tưởng:** Nếu hai bucket đầu ($9.5$ và $26.5\text{ MB}$) hoàn tất phía sau lan truyền ngược thì chỉ còn bucket cuối **$S_{\textrm{last}} = 8.7\text{ MB}$** (chứa các tầng đầu mạng, được tính sau cùng) lộ ra, cắt giảm truyền thông lộ ra tới **$5\times$**.

<!--en:d6ce97df-->
::: {.slide title="Gộp allreduce bất đồng bộ trong XLA (30 MiB)" only="jax"}

<!--en:d3936478-->
[Gộp phép toán tập thể XLA]{.kicker}

<!--en:22148851-->
Trong JAX, pha biên dịch `all-reduce-combiner` của XLA hợp nhất các phép allreduce gradient tới ngưỡng $30\text{ MiB}$ (`--xla_gpu_all_reduce_combine_threshold_bytes`):

<!--en:5c9d7cd5-->
- **Bố cục bộ đệm của ResNet-18 (tổng $S = 44.7\text{ MB}$):** XLA đóng gói gradient tham số thành hai cặp `all-reduce-start` / `all-reduce-done` bất đồng bộ cỡ **$25.8\text{ MB}$** và **$18.9\text{ MB}$**, lập lịch các phép tích chập truyền ngược xen giữa `start` và `done`.

<!--en:3db25691-->
- **Dự đoán chồng lấp lý tưởng:** Nếu bộ đệm $25.8\text{ MB}$ đầu tiên hoàn tất trong lúc các tầng đầu mạng lan truyền ngược thì chỉ còn bộ đệm cuối **$S_{\textrm{last}} = 18.9\text{ MB}$** lộ ra sau khi phần tính toán truyền ngược kết thúc.

<!--en:95737bc5-->
::: {.slide title="Kiểm tra một bước: BatchNorm theo phân mảnh trong PyTorch DDP" only="pytorch"}

<!--en:f43a71ed-->
[Ngữ nghĩa BatchNorm]{.kicker}

<!--en:59d1fba6-->
Khác với LeNet, ResNet-18 chứa các tầng `BatchNorm2d`. So sánh một bước DDP 2 GPU trên $256$ ảnh với (a) một GPU chạy cả $256$ ảnh và (b) một GPU tích lũy hai nửa $128$ ảnh sẽ cho thấy `BatchNorm2d` thực sự tính gì:

<!--en:2ee742e6-->
- **Mặc định dùng thống kê cục bộ theo phân mảnh:** PyTorch DDP chuẩn hóa phân mảnh $128$ ảnh của mỗi GPU bằng **kỳ vọng và phương sai cục bộ của riêng nó**, khớp với hai nửa tích lũy tới $10^{-7}$ nhưng lệch khỏi BatchNorm toàn cục 256 ảnh khoảng $\sim 6\%$ lượng cập nhật.

<!--en:fda4ab83-->
::: {.slide title="Kiểm tra một bước: BatchNorm toàn cục trên lưới Auto của JAX" only="jax"}

<!--en:f43a71ed-2-->
[Ngữ nghĩa BatchNorm]{.kicker}

<!--en:fdb3a971-->
So sánh một bước `nnx.jit` 2 GPU trên $256$ ảnh với (a) một GPU chạy cả $256$ ảnh và (b) một GPU tích lũy hai nửa $128$ ảnh sẽ cho thấy BatchNorm dùng thống kê nào:

<!--en:fcdbcc9f-->
- **Thống kê batch toàn cục dưới phân mảnh `Auto`:** Vì chiều batch được phân mảnh qua `'data'` ở chế độ `AxisType.Auto`, XLA phân hoạch phép rút gọn kỳ vọng và phương sai của BatchNorm trên **toàn bộ các GPU**, bám sát cập nhật 256 ảnh trên một GPU ($\sim 10^{-5}$, so với $1.7 \times 10^{-2}$ khi đối chiếu hai nửa độc lập).

<!--en:8271517a-->
::: {.slide title="Đánh đổi giữa BatchNorm cục bộ và SyncBatchNorm" only="pytorch"}

<!--en:6e5c7db9-->
[Đồng bộ hóa thống kê]{.kicker}

<!--en:42b5f2ad-->
Khi nào BatchNorm theo phân mảnh gây ảnh hưởng, và việc đồng bộ hóa nó tốn chi phí ra sao?

<!--en:75a578c3-->
- **Khi BatchNorm cục bộ hoạt động tốt:** Khi kích thước phân mảnh mỗi GPU $b = B/k$ đủ lớn ($b \ge 32\text{--}64$ ảnh/GPU), kỳ vọng và phương sai trên từng phân mảnh có phương sai ước lượng thấp và tránh được mọi rào chắn truyền thông ở lượt truyền xuôi.

<!--en:c08b1a43-->
- **Khi cần `nn.SyncBatchNorm`:** Trong phát hiện vật thể hoặc phân vùng ảnh với batch mỗi GPU rất nhỏ ($b = 1\text{--}4$ ảnh độ phân giải cao/GPU), thống kê cục bộ quá nhiễu; `nn.SyncBatchNorm.convert_sync_batchnorm(model)` chèn một phép allreduce tại **mọi tầng BatchNorm** trong cả lượt truyền xuôi lẫn truyền ngược (thêm hàng chục điểm đồng bộ bị giới hạn bởi độ trễ $\alpha$).

<!--en:4ce2697d-->
::: {.slide title="Kiểm tra các phép toán tập thể sinh ra trong mã HLO biên dịch" only="jax"}

<!--en:8b56306d-->
[Phép toán tập thể từ trình biên dịch]{.kicker}

<!--en:60128aae-->
Phân tích văn bản HLO đã biên dịch (`compiled.as_text()`) bằng `allreduce_megabytes` xác nhận cả hai bộ đệm gradient gộp lẫn các phép rút gọn BatchNorm toàn cục:

<!--en:fa62ed27-->
- **Hai bộ đệm lớn + 74 lời gọi nhỏ:** Hai phép allreduce lớn ($25.8\text{ MB}$ và $18.9\text{ MB}$) mang $44.7\text{ MB}$ gradient tham số; còn $74$ phép allreduce nhỏ (tổng cộng $0.10\text{ MB}$) đồng bộ hóa kỳ vọng, phương sai và gradient kích hoạt theo từng kênh qua toàn bộ 20 tầng BatchNorm ở cả lượt truyền xuôi lẫn truyền ngược.

<!--en:535d16b0-->
::: {.slide title="Các lỗi phân mảnh dữ liệu âm thầm trong huấn luyện phân tán"}

<!--en:aa8e1c30-->
[Cạm bẫy thực tế]{.kicker}

<!--en:155555e4-->
- **Lỗi 1 (các hạng nhận phân mảnh giống hệt nhau):** Bỏ quên `rank` trong độ lệch cắt lát (hoặc phân mảnh chỉ số bằng `P()`) khiến cả $k$ GPU cùng tính trên đúng $b$ mẫu y hệt nhau, lãng phí $k-1$ GPU.

<!--en:877cda21-->
- **Lỗi 2 (xáo trộn không đồng bộ hạt giống giữa các hạng):** Các phép hoán vị ngẫu nhiên độc lập sẽ lấy mẫu *có hoàn lại* giữa các hạng thay vì phân hoạch đều một epoch.

<!--en:1c7303e5-->
- **Chốt chặn ngay bước 1:** Kiểm tra khẳng định rằng tổng kiểm minibatch khác nhau giữa các hạng trong khi vẫn dùng chung hạt giống ngẫu nhiên của epoch.

<!--en:f9b47f8f-->
::: {.slide title="Chặn truyền thông lộ ra: không chồng lấp so với gom bucket"}

<!--en:f71d221d-->
[Dự đoán trên giấy]{.kicker}

<!--en:ac235475-->
Trước hết, ta đo $\beta_{\textrm{link}}$ trên phép allreduce NCCL thuần $256\text{ MB}$ (băng thông bus $\sim 2.4\text{ GB/s}$, tức $\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$) rồi tính hai cận lý thuyết cho thời gian truyền thông lộ ra $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ dưới mở rộng yếu:

<!--en:d5005e2e-->
- **Hai dự đoán tách biệt rõ:** Nếu không chồng lấp, truyền thông lộ ra sẽ khoảng **$\sim 18\text{ ms}$** ($k=2$) và **$\sim 28\text{ ms}$** ($k=4$); nếu chồng lấp bucket lý tưởng, chỉ còn bucket/bộ đệm cuối lộ ra (**$4\text{--}8\text{ ms}$** tại $k=2$, **$5\text{--}12\text{ ms}$** tại $k=4$).

<!--en:ff262940-->
::: {.slide title="Mở rộng yếu trên bốn GPU: thông lượng gấp 3.1–3.3×"}

<!--en:71a06e07-->
[Kết quả đo mở rộng yếu]{.kicker}

<!--en:0b28927f-->
Cố định kích thước batch mỗi GPU ở $b = 256$ ảnh/GPU qua $k \in \{1, 2, 4\}$ GPU giúp đo thông lượng mở rộng yếu và truyền thông lộ ra $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$:

<!--en:1a5b0948-->
Bốn GPU đạt **thông lượng gấp $3.1\text{--}3.3\times$ một GPU** (hiệu suất mở rộng $77\text{--}83\%$), và phần truyền thông lộ ra đo được khớp với **dự đoán không chồng lấp** ($\sim 18\text{ ms}$ ở $k=2$, $\sim 28\text{ ms}$ ở $k=4$) thay vì mô hình bucket lý tưởng.

<!--en:c8950dcf-->
::: {.slide title="Mở rộng mạnh trên bốn GPU: tỷ phần tính toán co lại"}

<!--en:e9389891-->
[Kết quả đo mở rộng mạnh]{.kicker}

<!--en:d16540a6-->
Mở rộng mạnh với batch toàn cục cố định $B = 512$ ($b = 512/k$ mỗi GPU), $k \in \{1, 2, 4\}$:

<!--en:d325cd8d-->
- **Vì sao mở rộng mạnh suy giảm nhanh hơn tại $k = 4$:** Ở $k = 4$, mỗi GPU chỉ xử lý $128$ ảnh (làm thời gian tính toán truyền ngược cục bộ giảm một nửa so với $b = 256$), trong khi dung lượng allreduce gradient $45\text{ MB}$ là $\frac{2(k-1)}{k}S = 1.5\,S$ vẫn giữ nguyên kích thước.

<!--en:b794134a-->
::: {.slide title="Vì sao chồng lấp che khuất được rất ít? Đo vết GPU 0"}

<!--en:c7cfc960-->
[Kiểm định giả định bucket]{.kicker}

<!--en:a25d5f46-->
Để tìm hiểu vì sao truyền thông lộ ra lại khớp công thức không chồng lấp dù các bucket đã khởi chạy trong `backward()`, ta đo vết GPU 0 qua ba lần chạy: (1) 1 GPU, (2) 2 GPU không truyền thông (`no_sync` / `shard_map`) và (3) 2 GPU có truyền thông đầy đủ:

<!--en:b7bbd273-->
**Giả định 3 của mô hình bucket đã sai:** Dù các kernel truyền thông của NCCL chồng lấp theo thời gian với lan truyền ngược, **các kernel tính toán truyền ngược chạy song hành cùng NCCL lại bị chậm đi $8\text{--}13\text{ ms}$**, lấy mất phần lớn thời gian tiết kiệm được nhờ chồng lấp.

<!--en:a6a406dd-->
::: {.slide title="Tranh chấp SM từ các kernel sao chép NCCL qua bộ nhớ máy chủ" only="pytorch"}

<!--en:f08d41f0-->
[Nút cổ chai truyền tải]{.kicker}

<!--en:338f8c3e-->
Vì sao chạy phép allreduce NCCL lại làm chậm các kernel tích chập đồng thời trên máy trạm của ta?

<!--en:2927e363-->
- **Cách NCCL chuyển dữ liệu khi không có ngang hàng (P2P):** Do các card RTX 4090 phổ thông không có NVLink lẫn PCIe P2P, NCCL trung chuyển từng khúc dữ liệu qua DRAM máy chủ dùng chung (`SHM`) bằng cách chạy **các kernel SM chuyên biệt trên GPU** để đọc/ghi qua PCIe và cộng các khúc ngay trên SM.

<!--en:b29c6dd8-->
- **Tranh chấp tài nguyên:** Các kernel SM đó của NCCL cạnh tranh trực tiếp với kernel tích chập truyền ngược và GEMM để giành **bộ đa xử lý luồng (SM)** và **băng thông bộ nhớ DRAM**.

<!--en:5f0a1604-->
Chuyển việc sao chép trung chuyển qua máy chủ sang bộ máy DMA (`NCCL_SHM_USE_CUDA_MEMCPY=1`) giúp tăng băng thông allreduce thuần lên $4\text{--}5\times$, nhưng lại gây treo cứng PyTorch DDP khi chồng lấp với tính toán truyền ngược; hãy luôn kiểm chứng cờ truyền tải ngay trên vòng lặp huấn luyện thực tế.

<!--en:ca762d90-->
::: {.slide title="Tranh chấp SM từ các kernel sao chép NCCL qua bộ nhớ máy chủ" only="jax"}

<!--en:f08d41f0-2-->
[Nút cổ chai truyền tải]{.kicker}

<!--en:338f8c3e-2-->
Vì sao chạy phép allreduce NCCL lại làm chậm các kernel tích chập đồng thời trên máy trạm của ta?

<!--en:2927e363-2-->
- **Cách NCCL chuyển dữ liệu khi không có ngang hàng (P2P):** Do các card RTX 4090 phổ thông không có NVLink lẫn PCIe P2P, NCCL trung chuyển từng khúc dữ liệu qua DRAM máy chủ dùng chung (`SHM`) bằng cách chạy **các kernel SM chuyên biệt trên GPU** để đọc/ghi qua PCIe và cộng các khúc ngay trên SM.

<!--en:b29c6dd8-2-->
- **Tranh chấp tài nguyên:** Các kernel SM đó của NCCL cạnh tranh trực tiếp với kernel tích chập truyền ngược và GEMM để giành **bộ đa xử lý luồng (SM)** và **băng thông bộ nhớ DRAM**.

<!--en:75df2a19-->
Chuyển việc sao chép trung chuyển qua máy chủ sang bộ máy DMA (`NCCL_SHM_USE_CUDA_MEMCPY=1`) giúp tăng băng thông allreduce thuần lên $4\text{--}5\times$, song một bài đo vi mô thuần túy chưa nói lên điều gì về vòng lặp huấn luyện có chồng lấp; hãy luôn kiểm chứng cờ truyền tải trên vòng lặp huấn luyện thực tế.

<!--en:f2f2fd7e-->
::: {.slide title="Trung chuyển PCIe qua máy chủ so với mạng kết nối NVLink"}

<!--en:0c8a12a8-->
[Tác động của liên kết]{.kicker}

<!--en:b31cad40-->
- **PCIe 4.0 phổ thông qua DRAM máy chủ (bus $\sim 2.4\text{ GB/s}$):** Phép allreduce $45\text{ MB}$ ở $k=4$ mất $\sim 28\text{ ms}$ và tranh chấp SM, cho hiệu suất mở rộng yếu $77\text{--}83\%$ ($3.1\text{--}3.3\times$).

<!--en:9e6c2e94-->
- **NVLink 4/5 trung tâm dữ liệu ($450\text{--}900\text{ GB/s}$):** Cùng phép allreduce $45\text{ MB}$ đó hoàn tất trong $< 0.2\text{ ms}$ qua các bộ máy kết nối chuyên dụng, đạt hiệu suất mở rộng $>99\%$ ($\approx 4.0\times$).

<!--en:7a261daa-->
- **Bức tường tiếp theo:** Ngay cả trên NVLink, DDP vẫn nhân bản toàn bộ $16N$ byte trạng thái trên mỗi GPU (§{sec_sharding}).

<!--en:94b9cc06-->
::: {.slide title="Kiểm tra khái niệm: gom bucket, BatchNorm và mở rộng" only="pytorch"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:1ee91468-->
Hãy kiểm tra mức độ nắm vững song song dữ liệu thực tế qua ba câu hỏi chẩn đoán:

<!--en:7284b3af-->
1. DDP đóng gói gradient vào các bucket theo thứ tự tham số nào, và vì sao đóng gói theo thứ tự tầng truyền xuôi ($1, 2, \ldots, L$) sẽ làm hỏng cơ chế chồng lấp truyền thông?

<!--en:4b6706f7-->
2. Trên bốn card RTX 4090 của ta, mở rộng yếu ở $b = 256$ ảnh/GPU đạt hiệu suất $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$ ($t_1 \approx 100\text{ ms}$ tính toán + $28\text{ ms}$ allreduce lộ ra). Nếu ta tích lũy gradient qua $a = 5$ micro-batch cỡ $256$ ảnh mỗi GPU trước khi chạy allreduce (`model.no_sync()` ở $4$ micro-batch đầu), hiệu suất mở rộng yếu $E(4)$ sẽ trở thành bao nhiêu?

<!--en:df806d12-->
3. Khi chạy bài kiểm tra một bước so sánh huấn luyện 2 GPU với 1 GPU trên mạng có `BatchNorm`, `DDP` mặc định khớp với mốc tham chiếu một GPU nào?

<!--en:557b98b6-->
**Đáp án:**

<!--en:71f82d96-->
1. **Thứ tự tham số đảo ngược ($L, L-1, \ldots, 1$):** Vì `backward()` sinh gradient từ tầng $L$ lùi về tầng $1$. Một bucket xếp theo chiều xuôi có chứa tầng $1$ sẽ không thể khởi chạy cho tới tận cuối `backward()`.

<!--en:518d6017-->
2. **$\mathbf{E(4) \approx 95\%}$:** Tính toán cục bộ tăng gấp $5\times$ lên $5 \times 100 = 500\text{ ms}$ trong khi phép allreduce duy nhất vẫn giữ ở $28\text{ ms}$, cho $E(4) = \frac{500}{500 + 28} \approx 94.7\%$ (đánh đổi bằng batch toàn cục lớn gấp $5\times$ là $B = 5 \times 4 \times 256 = 5{,}120$).

<!--en:eaf3cd9c-->
3. **`DDP`** mặc định dùng thống kê theo từng phân mảnh (khớp với **1 GPU tích lũy hai nửa $B/2$**).

<!--en:2de9da18-->
::: {.slide title="Kiểm tra khái niệm: gom bucket, BatchNorm và mở rộng" only="jax"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:1ee91468-2-->
Hãy kiểm tra mức độ nắm vững song song dữ liệu thực tế qua ba câu hỏi chẩn đoán:

<!--en:e624febf-->
1. Gradient nên được đóng gói vào các bucket theo thứ tự tham số nào, và vì sao đóng gói theo thứ tự tầng truyền xuôi ($1, 2, \ldots, L$) sẽ làm hỏng cơ chế chồng lấp truyền thông?

<!--en:a1825221-->
2. Trên bốn card RTX 4090 của ta, mở rộng yếu ở $b = 256$ ảnh/GPU đạt hiệu suất $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$ ($t_1 \approx 100\text{ ms}$ tính toán + $28\text{ ms}$ allreduce lộ ra). Nếu ta tích lũy gradient qua $a = 5$ micro-batch cỡ $256$ ảnh mỗi GPU trước khi chạy allreduce, hiệu suất mở rộng yếu $E(4)$ sẽ trở thành bao nhiêu?

<!--en:d91f24c3-->
3. Khi chạy bài kiểm tra một bước so sánh huấn luyện 2 GPU với 1 GPU trên mạng có `BatchNorm`, phân mảnh `Auto` khớp với mốc tham chiếu một GPU nào?

<!--en:557b98b6-2-->
**Đáp án:**

<!--en:71f82d96-2-->
1. **Thứ tự tham số đảo ngược ($L, L-1, \ldots, 1$):** Vì `backward()` sinh gradient từ tầng $L$ lùi về tầng $1$. Một bucket xếp theo chiều xuôi có chứa tầng $1$ sẽ không thể khởi chạy cho tới tận cuối `backward()`.

<!--en:518d6017-2-->
2. **$\mathbf{E(4) \approx 95\%}$:** Tính toán cục bộ tăng gấp $5\times$ lên $5 \times 100 = 500\text{ ms}$ trong khi phép allreduce duy nhất vẫn giữ ở $28\text{ ms}$, cho $E(4) = \frac{500}{500 + 28} \approx 94.7\%$ (đánh đổi bằng batch toàn cục lớn gấp $5\times$ là $B = 5 \times 4 \times 256 = 5{,}120$).

<!--en:a2264ab8-->
3. **Phân mảnh `Auto`** chèn các phép rút gọn xuyên GPU cho thống kê BatchNorm (khớp với **1 GPU chạy trên toàn bộ batch $B$**).

<!--en:41573c56-->
::: {.slide title="Tóm tắt: song song dữ liệu sản xuất và chồng lấp" only="pytorch"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:245fd9ed-->
- **Thực thi SPMD:** `torchrun` + `DDP` ($k$ tiến trình) loại bỏ nút cổ chai một luồng $k \cdot h_{\textrm{step}}$.

<!--en:6de04781-->
- **Gom bucket theo thứ tự ngược:** Đóng gói gradient vào các bucket $25\text{--}30\text{ MiB}$ theo thứ tự ngược giúp chạy đường ống allreduce NCCL song hành với lan truyền ngược.

<!--en:8854fcb2-->
- **Kiểm chứng và tranh chấp:** Hãy luôn chạy bài kiểm tra 1 bước (bắt lỗi BatchNorm và phân mảnh dữ liệu) đồng thời đo vết tranh chấp SM trên các liên kết PCIe trung chuyển qua máy chủ.

<!--en:d278285f-->
::: {.slide title="Tóm tắt: song song dữ liệu sản xuất và chồng lấp" only="jax"}

<!--en:c5a222f8-2-->
[Các ý chính]{.kicker}

<!--en:92c2b61f-->
- **Thực thi SPMD:** `jax.jit` + `NamedSharding` (1 chương trình biên dịch) loại bỏ nút cổ chai một luồng $k \cdot h_{\textrm{step}}$.

<!--en:6de04781-2-->
- **Gom bucket theo thứ tự ngược:** Đóng gói gradient vào các bucket $25\text{--}30\text{ MiB}$ theo thứ tự ngược giúp chạy đường ống allreduce NCCL song hành với lan truyền ngược.

<!--en:8854fcb2-2-->
- **Kiểm chứng và tranh chấp:** Hãy luôn chạy bài kiểm tra 1 bước (bắt lỗi BatchNorm và phân mảnh dữ liệu) đồng thời đo vết tranh chấp SM trên các liên kết PCIe trung chuyển qua máy chủ.
