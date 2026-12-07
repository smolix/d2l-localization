<!--en:7902ddfd-->
# Đọc thêm

<!--en:cfd5025b-->
Các mục của chương này giảng dạy một đại diện tiêu biểu cho mỗi ý tưởng: một đường trần roofline với một mức băng thông bộ nhớ, một GPU cùng các đường liên kết của nó, một trình biên dịch cho mỗi framework, ba cách tiết kiệm bộ nhớ trên một card, một thuật toán truyền thông tập thể, một cách phân chia trạng thái mô hình giữa các GPU và một mô hình Transformer được tăng tốc trên một máy duy nhất. Hai cuốn sách truy cập mở là bạn đồng hành tự nhiên cho toàn bộ chương này: [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) (Austin và cộng sự, 2025) triển khai chi tiết mô hình roofline, ký hiệu phân mảnh và chi phí truyền thông tập thể cho TPU và GPU, còn [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Hugging Face, 2025) khảo sát ngân sách bộ nhớ, song song dữ liệu, ZeRO và song song đa nút kèm theo các số đo thực nghiệm. Để có lời giới thiệu nhanh gọn về ba chế độ vận hành của :numref:`sec_perf_model`, hãy xem bài tiểu luận của Horace He :cite:`He.2022`.

<!--en:300df661-->
## Đo đạc và mô hình hóa

<!--en:f256a612-->
### Mô hình hiệu năng chi tiết hơn

<!--en:896b73c9-->
Mô hình roofline trong :numref:`sec_perf_model` :cite:`Williams.Waterman.Patterson.2009` có thể sai lệch theo cả hai chiều. Một số kernel chạy vượt lên trên trần băng thông của nó bởi các tensor nằm gọn trong bộ nhớ đệm L2 dung lượng 72 MB hoặc bộ nhớ chia sẻ được cấp dữ liệu nhanh hơn $\beta$. Mô hình roofline có xét bộ nhớ đệm :cite:`Ilic.Pratas.Sousa.2014` vẽ riêng một trần băng thông cho từng tầng của hệ thống phân cấp bộ nhớ, và :citet:`Yang.Wang.Farrell.ea.2020` đọc trực tiếp số byte ở từng tầng này từ các bộ đếm phần cứng cho các kernel học sâu. Ngược lại, một số kernel khác nằm thấp hơn đường trần vì giữ quá ít byte đang lưu chuyển đồng thời trên đường truyền (định luật Little, :numref:`subsec_hw-gpu`). :citet:`Volkov.2016` chỉ ra rằng các lệnh độc lập bên trong cùng một luồng có thể thay thế cho việc tăng thêm số warp, và rằng các mô hình hiệu năng GPU trước đó đã dự đoán sai thông lượng tới 1.7 lần do áp dụng chưa đúng định luật Little.

<!--en:12f50225-->
### Bộ đếm thời gian thiết bị và bộ đo vết hệ thống

<!--en:977e410a-->
`d2l.Benchmark` (:numref:`sec_perf_model`) xả cạn hàng đợi trước khi đọc đồng hồ, cách làm sẽ gây chậm nếu chèn vào vòng lặp huấn luyện đang chạy thực tế. Các sự kiện CUDA (`torch.cuda.Event`) ghi dấu thời gian ngay trên luồng của GPU mà không cần xả hàng đợi, dù khoảng thời gian giữa chúng vẫn bao gồm cả những khe hở mà GPU phải chờ máy chủ. Bộ đo vết của :numref:`subsec_perf-profiler` tách bạch thời gian bận khỏi thời gian nhàn rỗi cho một tiến trình và xuất tệp truy vết sang Perfetto. Nsight Systems của NVIDIA đặt các luồng hệ điều hành, thao tác sao chép bộ nhớ và lời gọi NCCL trên toàn bộ các tiến trình lên chung một trục thời gian, trong khi Nsight Compute đo đạc một kernel đơn lẻ đối chiếu trực tiếp với cả hai đường trần.

<!--en:e288fbfc-->
### Đường ống đầu vào

<!--en:e06cf234-->
Độc giả huấn luyện mô hình trên ảnh hoặc âm thanh thường đụng phải bộ nạp dữ liệu bị đói trước cả khi gặp chi phí điều phối của Python: GPU phải nằm chờ trong lúc CPU giải mã và tăng cường dữ liệu cho minibatch kế tiếp. Khi máy chủ có ít nhân CPU rảnh hơn mức GPU cần (:numref:`subsec_hw-cpu`), khâu giải mã có thể được chuyển lên GPU (chẳng hạn qua NVIDIA DALI). :citet:`Mohan.Phanishayee.Raniwala.ea.2021` phân tích hiện tượng nghẽn chờ dữ liệu qua nhiều tác vụ huấn luyện và loại bỏ phần lớn thời gian chờ nhờ bộ nhớ đệm nhận biết chu kỳ huấn luyện kết hợp chia sẻ tiền xử lý giữa các lượt quét siêu tham số.

<!--en:62ae0657-->
### Hiệu suất sử dụng và thời gian đạt mất mát mục tiêu

<!--en:f311bb68-->
Phép phân rã kernel khép lại nghiên cứu điển hình (:numref:`subsec_ft-account`) từng được :citet:`Ivanov.Dryden.Ben-Nun.ea.2021` thực hiện trên BERT, nơi các tác giả hợp nhất những kernel giới hạn băng thông nằm giữa các phép nhân ma trận để tăng tốc một tầng mã hóa lên $1.3\times$. Cột `MFU` trong nghiên cứu điển hình là thước đo tiêu chuẩn được báo cáo cho các đợt huấn luyện quy mô lớn :cite:`chowdhery2022palm`. *Hiệu suất sử dụng FLOP phần cứng* (HFU) đếm thêm cả các FLOP phải tính lại, nên khi bật lưu checkpoint kích hoạt thì HFU sẽ lớn hơn MFU :cite:`Korthikanti.Casper.Lym.ea.2022`; chỉ có MFU mới so sánh công bằng giữa các hệ thống vì nó chỉ ghi nhận phần công việc mà bản thân mô hình thực sự đòi hỏi.

<!--en:7ebe969a-->
Thông lượng tính bằng token mỗi giây tưởng thưởng cho bất kỳ thay đổi nào rút ngắn thời lượng một bước, kể cả thay đổi đòi hỏi nhiều bước hơn mới hội tụ. Bởi vậy, cuộc đua tốc độ modded-nanoGPT :cite:`Jordan.2024` xếp hạng các cải tiến theo thời gian thực để huấn luyện một mô hình GPT chạm tới mức mất mát kiểm định cố định trên tám GPU, kết hợp các kernel đã biên dịch và định dạng độ chính xác thấp với bộ tối ưu Muon (:numref:`sec_muon`).

<!--en:a2dc8fea-->
## Phần cứng và định dạng số

<!--en:a8b82c6f-->
### Thiết bị tăng tốc khác

<!--en:7cc73e82-->
Phép phân tích mô hình roofline vẫn áp dụng nguyên vẹn cho các bộ tăng tốc nằm ngoài :numref:`tab_gpu_specs`. Instinct MI355X của AMD, TPU7x của Google, Gaudi 3 của Intel và Trainium2 của AWS đều ghép bộ nhớ HBM xếp chồng với các khối tính toán ma trận. Điểm gờ bf16 của chúng trải từ khoảng 230 FLOP/byte (Trainium2) tới hơn 450 (Gaudi 3), cao gấp $1.4\times$ đến $3\times$ mức 164 FLOP/byte của RTX 4090, khiến việc hợp nhất toán tử và dùng định dạng số hẹp càng trở nên sống còn.

<!--en:11d5e0c1-->
### Bộ nhớ hợp nhất

<!--en:261372a5-->
Giải mã đơn luồng không thể chạy nhanh hơn băng thông bộ nhớ chia cho tổng số byte trọng số (:numref:`subsec_hw-two-workloads`), với điều kiện bộ trọng số nằm vừa trong bộ nhớ. Chip M3 Ultra của Apple dùng chung tới 512 GB bộ nhớ giữa CPU và GPU ở băng thông 819 GB/s. Một mô hình 70B ở định dạng 8 bit (~70 GB) không thể nhét vừa một chiếc card 24 GB, trong khi trên M3 Ultra cận băng thông cho phép giải mã khoảng một tá token mỗi giây. Những cỗ máy có bộ nhớ hợp nhất như vậy đánh đổi trần tính toán thấp hơn để lấy dung lượng lớn, phù hợp cho suy luận đơn luồng hơn là huấn luyện.

<!--en:12a312f2-->
### Chi tiết về các định dạng co giãn theo khối

<!--en:9ca89418-->
Các hệ số tỷ lệ theo khối trong :numref:`subsec_hw-gpu` chỉ cộng thêm một phần chi phí bit rất nhỏ. Trong các định dạng vi co giãn OCP :cite:`Rouhani.Zhao.More.ea.2023`, một hệ số tỷ lệ lũy thừa của hai dài 8-bit dùng chung cho 32 giá trị chỉ cộng thêm 0.25 bit trên mỗi giá trị. Định dạng NVFP4 của NVIDIA chia sẻ một hệ số tỷ lệ fp8 cho nhóm 16 giá trị (cộng thêm 0.5 bit mỗi giá trị) kèm một hệ số tỷ lệ fp32 cho toàn tensor, cho phép giá trị lớn nhất của mỗi khối ánh xạ sát tới mốc 6 (đỉnh dải biểu diễn của fp4) thay vì chỉ nằm trong phạm vi sai khác một thừa số hai. Dù theo cách nào, mỗi trọng số hay kích hoạt 4-bit cũng chỉ tiêu tốn tối đa 4.5 bit.

<!--en:4234eebd-->
## Trình biên dịch và kernel

<!--en:4246a638-->
### Viết kernel hợp nhất

<!--en:342bd9f6-->
Các trình biên dịch trong :numref:`sec_compilation` hợp nhất tốt các chuỗi phép toán theo từng phần tử và phép thu gọn (:cite:`Ansel.Yang.He.ea.2024` cho PyTorch 2), nhưng chúng không tự tìm ra được những cách viết lại thuật toán theo ô lát như FlashAttention. Triton :cite:`Tillet.Kung.Cox.2019` (cùng Pallas của JAX) lấy ô lát tensor làm đơn vị lập trình: tác giả chỉ định cách chia ô lát và lưu đệm trên chip, còn trình biên dịch tự quản lý luồng, tập lệnh vector và bộ nhớ chia sẻ. FlashAttention-2 :cite:`Dao.2024` song song hóa qua các ô lát truy vấn, còn FlashAttention-3 :cite:`Shah.Bikshandi.Zhang.ea.2024` chồng lấp việc di chuyển dữ liệu với các phép nhân trên Tensor Core và hàm mũ trên GPU Hopper đồng thời bổ sung hỗ trợ fp8.

<!--en:090623ed-->
### Thời gian biên dịch ở quy mô lớn

<!--en:d17843bc-->
Biên dịch một bước nhỏ (:numref:`subsec_comp-wholestep`) chỉ mất vài giây, trong khi biên dịch một mô hình lớn có thể tốn hàng phút cho mỗi tiến trình và mỗi kích thước. Biên dịch theo vùng giúp biên dịch một khối lặp lại (chẳng hạn một tầng Transformer) một lần duy nhất cho mọi bản sao của nó (`torch.compiler.nested_compile_region`), còn bộ nhớ đệm bền vững giúp chia sẻ kết quả biên dịch giữa các tiến trình (`torch.compiler.save_cache_artifacts`, `jax_compilation_cache_dir`). Tính năng tự động tinh chỉnh (`mode='max-autotune'` trong PyTorch; tích hợp sẵn trong XLA) đo chuẩn nhiều phương án chia ô lát nhân ma trận ngay lúc biên dịch, chấp nhận thời gian biên dịch ban đầu lâu hơn để đổi lấy các bước chạy nhanh hơn (:numref:`subsec_comp-wholestep`).

<!--en:6f6ab4d5-->
### Phát lại kernel trong huấn luyện

<!--en:578fa2da-->
Một đồ thị CUDA đã ghi nhận sẽ cố định cứng kích thước và địa chỉ bộ nhớ (:numref:`subsec_comp-overhead`). Các cây đồ thị CUDA đằng sau `mode='reduce-overhead'` ghi lại lượt truyền xuôi và truyền ngược một lần cho mỗi kích thước bên trong một vùng nhớ dùng chung. Những tensor được giữ lại qua các bước (chẳng hạn giá trị mất mát đem ghi nhật ký) sẽ bị ghi đè ở lần phát lại kế tiếp trừ khi được sao chép riêng, và khi hệ thống thời gian chạy không thể tự động phát hiện ranh giới bước thì `torch.compiler.cudagraph_mark_step_begin` dùng để đánh dấu tường minh ranh giới đó.

<!--en:f418163a-->
### Xuất đồ thị và các thiết kế đồ thị thế hệ trước

<!--en:5ae5488c-->
Một đồ thị đã thu giữ cũng có thể chạy bên ngoài môi trường Python: `torch.export` thu giữ nghiêm ngặt toàn bộ đồ thị không có điểm ngắt, còn một hàm JAX đã biên dịch JIT hạ cấp xuống StableHLO để triển khai trên thiết bị di động, trình duyệt web và các hệ thống phục vụ suy luận. Các framework thế hệ trước như Theano :cite:`Bergstra.Breuleux.Bastien.ea.2010` và TensorFlow 1 :cite:`Abadi.Barham.Chen.ea.2016` từng buộc người dùng phải tự xây dựng tường minh đồ thị ký hiệu tĩnh; các trình biên dịch dựa trên truy vết ngày nay khôi phục lại chính đồ thị toàn chương trình đó từ mã thực thi tức thì thông thường :cite:`Frostig.Johnson.Leary.2018`.

<!--en:243c0297-->
## Bộ nhớ

<!--en:ea815006-->
### Thu gọn trạng thái bộ tối ưu

<!--en:5899876d-->
Hai ước lượng mômen của Adam chiếm tới 8 trên tổng số 16 byte mỗi tham số trong :numref:`subsec_mp-anatomy`. Thay vì phân mảnh chúng qua nhiều GPU (:numref:`sec_sharding`), Adam 8-bit :cite:`Dettmers.Lewis.Shleifer.ea.2022` lượng tử hóa cả hai mômen theo từng khối xuống chỉ còn 2 byte mỗi tham số mà không làm giảm độ chính xác, trong khi Adafactor :cite:`Shazeer.Stern.2018` lược bỏ hẳn mômen bậc nhất và phân tích nhân tử mômen bậc hai thành các tổng theo hàng và theo cột.

<!--en:ed1ab25e-->
### Chuyển tải sang bộ nhớ máy chủ và ổ đĩa

<!--en:11df9f73-->
DRAM của máy chủ lớn hơn và rẻ hơn một bậc độ lớn so với bộ nhớ GPU. ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` giữ trọng số gốc fp32 cùng các mômen Adam trong bộ nhớ máy chủ và chạy bước cập nhật bộ tối ưu trên CPU, chỉ để lại trọng số và gradient 16-bit trên GPU; ZeRO-Infinity :cite:`Rajbhandari.Ruwase.Rasley.ea.2021` mở rộng tiếp việc chuyển tải xuống các ổ đĩa NVMe.

<!--en:f5658cf5-->
### Lựa chọn phần cần tính toán lại

<!--en:33201ec9-->
Chỉ lưu đầu vào của từng khối (:numref:`subsec_mp-checkpointing`, :cite:`Chen.Xu.Zhang.ea.2016`) mới là một điểm trên đường cong đánh đổi. Lưu checkpoint nhị thức :cite:`Griewank.Walther.2008` cực tiểu hóa chi phí tính lại cho một số lượng cố định các trạng thái được lưu trên chuỗi, còn Checkmate :cite:`Jain.Jain.Nrusimha.ea.2020` giải bài toán trên đồ thị tính toán tổng quát thông qua quy hoạch tuyến tính nguyên. Các trình biên dịch hiện đại cũng áp dụng tính toán lại có chọn lọc một cách tự động (bộ phân hoạch lát cắt cực tiểu của AOTAutograd trong PyTorch) hoặc thông qua các chính sách tường minh (`jax.checkpoint_policies` trong JAX).

<!--en:3062a30b-->
### Phân mảnh và cấp phát trước

<!--en:ef607908-->
Khi kích thước tensor biến thiên qua các bước, bộ cấp phát có lưu đệm của PyTorch có thể chia nhỏ vùng nhớ trống thành các mảnh không liền kề ("đã giữ chỗ nhưng chưa cấp phát"); thiết lập `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` cho phép các phân đoạn mở rộng ngay tại chỗ. Trong JAX, bộ cấp phát mặc định chiếm trước 75% bộ nhớ GPU ngay khi khởi động (`XLA_PYTHON_CLIENT_PREALLOCATE=false` dùng để tắt cấp phát trước, còn `XLA_PYTHON_CLIENT_ALLOCATOR=vmm` sử dụng cơ chế quản lý bộ nhớ ảo của CUDA).

<!--en:afbbe1cd-->
## Truyền thông và mở rộng quy mô

<!--en:850e4cd9-->
### Thuật toán tập thể vượt ra ngoài cấu trúc vòng

<!--en:7e0cc107-->
Thuật toán allreduce dạng vòng (:numref:`subsec_mg-ring`) cực tiểu hóa tổng số byte phải di chuyển nhưng cần tới $2(k-1)$ chặng nhảy tuần tự. Các thuật toán dạng cây giúp số chặng nhảy chỉ tăng theo $\log_2 k$, và NCCL ghép cặp hai cây nhị phân bù nhau để mỗi thiết bị vừa là nút lá ở cây này vừa là nút trong ở cây kia. Khi $k$ là lũy thừa của hai, thuật toán chia đôi và nhân đôi đệ quy đạt đúng tổng dung lượng byte tối ưu của cấu trúc vòng chỉ trong $2\log_2 k$ bước :cite:`Thakur.Rabenseifner.Gropp.2005`.

<!--en:5f7128b4-->
### Máy chủ tham số và cập nhật bất đồng bộ

<!--en:20c318c1-->
Trước khi các thư viện truyền thông tập thể trở thành tiêu chuẩn, huấn luyện phân tán tổng hợp gradient trên các máy chủ tham số :cite:`Dean.Corrado.Monga.ea.2012,Li.Andersen.Park.ea.2014`, hỗ trợ cập nhật bất đồng bộ và SGD cục bộ :cite:`Stich.2019`. Vì các gradient cũ làm biến đổi động lực tối ưu hóa, allreduce đồng bộ kết hợp ZeRO (:cite:`Li.Zhao.Varma.ea.2020,Rajbhandari.Rasley.Ruwase.ea.2020`) nay đã trở thành chuẩn mực cho các mô hình đặc, trong khi kiến trúc máy chủ tham số vẫn phổ biến đối với các bảng gợi ý thưa khổng lồ (:numref:`chap_recsys`).

<!--en:8defd137-->
### Giao diện song song hóa và mở rộng vượt khỏi một máy

<!--en:186506b2-->
PyTorch cung cấp từng chiến lược song song hóa qua một hệ API có thể ghép nối (`DistributedDataParallel`, `fully_shard`, `torch.distributed.tensor.parallel`, `torch.distributed.pipelining`) trên lưới thiết bị, trong khi JAX diễn đạt toàn bộ chúng theo lối khai báo thông qua cách đặt mảng trên lưới định danh được biên dịch bằng GSPMD / Shardy :cite:`Xu.Lee.Chen.ea.2021`. Song song tensor, song song đường ống và song song chuyên gia trên nhiều nút máy [(:numref:`chap_lm_parallelism`)]{.content-visible when-profile="staging"} :cite:`shoeybi2019megatron,Narayanan.Shoeybi.Casper.ea.2021,Lepikhin.Lee.Xu.ea.2021`, huấn luyện fp8 [(:numref:`sec_lm_low_precision`)]{.content-visible when-profile="staging"} :cite:`Micikevicius.Stosic.Burgess.ea.2022,Liu.Feng.Xue.ea.2024`, gom batch liên tục và PagedAttention [(:numref:`chap_lm_serving`)]{.content-visible when-profile="staging"} :cite:`Yu.Jeong.Kim.ea.2022,Kwon.Li.Zhuang.ea.2023`, cùng lượng tử hóa trọng số [(:numref:`chap_lm_compression`)]{.content-visible when-profile="staging"} là [chủ đề của phần Mô hình ngôn ngữ hiện đang được biên soạn]{.content-hidden when-profile="staging"}[những nội dung được phát triển trong phần Mô hình ngôn ngữ]{.content-visible when-profile="staging"}.

<!--en:191246a0-->
[Thảo luận](https://d2l.discourse.group/t/36854)
