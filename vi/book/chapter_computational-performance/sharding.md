<!--en:bd41d179-->
# Phân mảnh trạng thái huấn luyện

<!--en:4cf89bb8-->
Trong :numref:`sec_memory_precision`, chúng ta đã thấy rằng huấn luyện với Adam ở fp32 phải lưu 16 byte trên mỗi tham số – mỗi thành phần gồm trọng số, gradient của nó và hai ước lượng mômen của Adam đều chiếm bốn byte. Với mô hình GPT 18 khối, 1 tỷ tham số của ta, trạng thái cố định ấy đã chiếm 15.1 GiB trên card 24 GiB trước khi đọc bất kỳ token nào, và song song dữ liệu (:numref:`sec_multi_gpu`, :numref:`sec_multi_gpu_concise`) lại nhân bản đủ cả 16 byte đó trên mọi GPU. Nếu ta nhân đôi chiều sâu của GPT lên 36 khối (1.92 tỷ tham số, 28.6 GiB trạng thái), song song dữ liệu trên bốn GPU 24 GiB cũng không thể huấn luyện được mô hình này, chẳng khác gì khi chỉ có một GPU.

<!--en:f94066ad-->
Liệu $k$ GPU có thể huấn luyện một mô hình mà không card đơn lẻ nào chứa nổi hay không? Câu trả lời là có, bởi một GPU chỉ cần trọn bộ trọng số của một khối ngay trong lúc tính lượt truyền xuôi hoặc truyền ngược của khối đó, và nó không bao giờ cần trọn bộ gradient hay trọn bộ trạng thái bộ tối ưu cùng lúc. Do đó, mỗi GPU trong $k$ GPU có thể chỉ lưu $1/k$ trọng số, gradient và mômen bộ tối ưu, thu gom tức thời trọng số của từng khối ngay trước khi khối đó chạy, rồi thực hiện reduce-scatter các gradient của khối ngay khi chúng vừa được sinh ra.

<!--en:8cc4f943-->
Trước tiên, ta kiểm chứng trên thiết bị meta chỉ lưu kích thước rằng $16N$ byte trạng thái huấn luyện của GPT 36 khối vượt quá dung lượng 24 GiB của một card RTX 4090 đơn lẻ:

<!--en:4617892b-->
## Phân hoạch trạng thái bộ tối ưu, gradient và trọng số

<!--en:b6eaf86a-->
Trong song song dữ liệu thông dụng, cả $k$ GPU đều giữ các bản sao giống hệt nhau của ước lượng mômen Adam và thực hiện các bước cập nhật bộ tối ưu giống hệt nhau. Họ kỹ thuật *ZeRO* (*Zero Redundancy Optimizer*) :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` xóa bỏ sự dư thừa này qua ba giai đoạn tích lũy (:numref:`tab_mgp-zero`):

<!--en:c943fe60-->
* **ZeRO giai đoạn 1** chỉ phân hoạch trạng thái bộ tối ưu: mỗi GPU giữ hai mômen của Adam cho $1/k$ số tham số ($8 + 8/k$ byte/tham số). Thay vì gọi một phép allreduce ($=\text{reduce-scatter} + \text{all-gather}$, :numref:`subsec_mg-ring`), các GPU thực hiện reduce-scatter trên gradient để mỗi GPU nhận tổng gradient ứng với phân mảnh $1/k$ của mình, tự cập nhật các tham số thuộc quyền sở hữu rồi all-gather các trọng số đã cập nhật – di chuyển số lượng byte đúng bằng song song dữ liệu.

<!--en:2371aa8f-->
* **ZeRO giai đoạn 2** phân hoạch thêm cả gradient ($4 + 12/k$ byte/tham số): ngay khi từng bucket gradient đầy lên trong lượt truyền ngược, nó được reduce-scatter tức thì và $1 - 1/k$ phân mảnh gradient không thuộc quyền sở hữu được giải phóng ngay, cũng không tốn thêm một byte truyền thông nào so với song song dữ liệu.

<!--en:146dff2a-->
* **ZeRO giai đoạn 3**, hay *song song dữ liệu phân mảnh toàn phần* (fully sharded data parallelism), viết tắt là FSDP :cite:`Zhao.Gu.Varma.ea.2023`, phân mảnh luôn cả trọng số ($16/k$ byte/tham số). Trước khi một khối chạy trong lượt truyền xuôi hoặc truyền ngược, một phép all-gather ghép lại trọn bộ trọng số của khối; ngay sau khi khối chạy xong, các phân mảnh trọng số không thuộc quyền sở hữu được giải phóng và gradient của khối được reduce-scatter (:numref:`fig_fsdp_lifecycle`).

<!--en:d07e7ede-->
:Trạng thái huấn luyện trên mỗi GPU vào cuối lượt truyền ngược với Adam ở fp32 trên $k$ GPU, và giá trị cụ thể cho mô hình GPT 36 khối, 1.92 tỷ tham số tại $k = 2$.

<!--en:f160e345-->
| mỗi GPU lưu giữ | trọng số | gradient | trạng thái Adam | byte mỗi tham số | GPT, $k = 2$ |

<!--en:4978c5e7-->
| song song dữ liệu | toàn bộ | toàn bộ | toàn bộ | 16 | 28.6 GiB |

<!--en:6fb3025f-->
| ZeRO giai đoạn 1 | toàn bộ | toàn bộ | $1/k$ | $8 + 8/k$ | 21.4 GiB |

<!--en:654ca3e8-->
| ZeRO giai đoạn 2 | toàn bộ | $1/k$ | $1/k$ | $4 + 12/k$ | 17.9 GiB |

<!--en:6891dea4-->
| ZeRO giai đoạn 3 (FSDP) | $1/k$ | $1/k$ | $1/k$ | $16/k$ | 14.3 GiB |

<!--en:b6fcf1f3-->
![Vòng đời trọng số của một khối dưới FSDP trên một GPU. Giữa các lần dùng, khối được phân mảnh và mỗi GPU chỉ giữ $1/k$ khối đó; các khối khác vẫn ở dạng phân mảnh xuyên suốt. Một phép all-gather ghép lại toàn bộ khối cho lượt truyền xuôi, dùng xong giải phóng ngay. Phép all-gather thứ hai ghép lại khối cho lượt truyền ngược rồi lại giải phóng, đồng thời phép reduce-scatter để lại cho mỗi GPU phần gradient thuộc về nó.](../img/mdl-perf-fsdp-lifecycle.svg)

<!--en:da477b88-->
Vì FSDP thực hiện hai phép all-gather (chiều xuôi và chiều ngược) cùng một phép reduce-scatter trên $S = 4N$ byte mỗi bước – tức ba pha tập thể trong khi allreduce dạng vòng chỉ có hai pha – nên nó di chuyển **dung lượng truyền thông gấp $1.5\times$ so với song song dữ liệu**. :numref:`tab_collectives` tóm tắt bốn phép toán tập thể chủ đạo trong huấn luyện song song, và :numref:`fig_collectives` minh họa dữ liệu mà từng phép toán chuyển giữa hai GPU.

<!--en:51637ac0-->
![Bốn phép toán tập thể nhìn từ chuyển động dữ liệu giữa hai GPU trước và sau khi thực hiện. GPU 0 bắt đầu với hai khúc $a_0, a_1$ còn GPU 1 bắt đầu với $b_0, b_1$; riêng với all-gather, GPU $g$ chỉ bắt đầu với phân mảnh của chính nó là khúc $g$. Các khúc thô tô màu xanh dương và các khúc đã cộng tổng tô màu xanh lá.](../img/mdl-perf-collectives.svg)

<!--en:48924402-->
:Các phép toán tập thể đứng sau huấn luyện song song dữ liệu và huấn luyện phân mảnh.

<!--en:cf05ac75-->
| phép toán tập thể | kết quả mỗi GPU nhận được | nơi xuất hiện |

<!--en:e0ced2ce-->
| allreduce | tổng đầy đủ | gradient trong song song dữ liệu |

<!--en:3aa03358-->
| reduce-scatter | một phân mảnh $1/k$ của tổng | gradient trong ZeRO và FSDP |

<!--en:3fbf4ab3-->
| all-gather | toàn bộ các phân mảnh nối lại | trọng số trong ZeRO và FSDP |

<!--en:d1e3cb62-->
| all-to-all | một lát cắt riêng gửi từ từng GPU | định tuyến token trong hỗn hợp chuyên gia (:numref:`sec_moe`) |

<!--en:8c105a55-->
## Bộ nhớ và truyền thông

<!--en:4706d640-->
Ta hãy dự đoán bộ nhớ đỉnh và thời gian bước của mô hình GPT 36 khối dưới FSDP trên $k = 2$ GPU, chạy 2 chuỗi dài 1024 token mỗi GPU kèm lưu checkpoint kích hoạt theo từng khối (:numref:`subsec_mp-checkpointing`).

<!--en:3b593ca0-->
* **Bộ nhớ:** Trạng thái huấn luyện đã phân mảnh chiếm $16N/2 = 14.3$ GiB mỗi GPU. Kích hoạt có lưu checkpoint tốn khoảng 1 MiB/token (khoảng 2 GiB cho 2048 token), cộng với một hoặc hai khối đang được thu gom tạm thời (khoảng 0.2 GB mỗi khối) đưa bộ nhớ đỉnh lên tối đa **khoảng 17 GiB** mỗi GPU – nằm gọn dưới mức 24 GiB.

<!--en:fa979f07-->
* **Truyền thông:** Mỗi pha trong ba pha tập thể gửi $(k-1)S/k$ byte mỗi GPU, cho tổng thời gian truyền thông là

  $$
  t_\textrm{comm} = \frac{3(k-1)}{k}\,S\,\beta_\textrm{link}.
  $$
  :eqlabel:`eq_fsdp_comm`

  Hãy để ý tính chất mở rộng cốt lõi của FSDP: **thêm nhiều GPU giúp chia nhỏ bộ nhớ trạng thái mỗi GPU đi $k$ lần, nhưng số byte mỗi GPU phải gửi trong một bước lại tăng từ $1.5S$ (tại $k = 2$) tiến dần tới $3S$ (khi $k$ lớn)**. Chỉ có xử lý nhiều token hơn trên mỗi GPU hoặc dùng mạng liên kết nhanh hơn mới kéo giảm được tỷ phần truyền thông của một bước.

<!--en:c38baa04-->
Trước tiên, ta đo $\beta_\textrm{link}$ bằng một phép all-gather 256 MiB qua $k = 2$ GPU:

<!--en:e71ed503-->
Từ giá trị $\beta_\textrm{link}$ đo được cùng tốc độ đỉnh tf32 82.6 TFLOP/s của RTX 4090 (`peak_flops`), ta tính các dự đoán trên giấy cho bộ nhớ trạng thái mỗi GPU ($16N/k$), thời gian truyền thông ($3(k-1)S\beta_\textrm{link}/k$) và thời gian tính toán có lưu checkpoint ($8NbT/P$):

<!--en:d8e4559b-->
Ở băng thông bus khoảng 2.2 GB/s qua bộ nhớ máy chủ, di chuyển $1.5S = 11.5$ GB mỗi bước mất khoảng 5 giây, trong khi phần tính toán số học trên 2048 token chỉ mất khoảng 0.4 giây. Vì 0.4 giây tính toán không thể che khuất 5 giây truyền thông, cả bước huấn luyện sẽ mất khoảng 5 giây.

<!--en:ccdcccea-->
## Huấn luyện phân mảnh trên hai GPU

<!--en:33e0eb2b-->
Bây giờ ta chạy bước huấn luyện GPT 36 khối đã phân mảnh trên hai GPU, dựng mô hình sao cho không một GPU nào từng phải cấp phát trọn khối trạng thái 28.6 GiB cùng lúc.

<!--en:104ab75c-->
Trong PyTorch, ta dựng mô hình trên thiết bị `'meta'`, bọc từng khối đã lưu checkpoint cùng mô hình cấp cao nhất bằng `fully_shard` từ `torch.distributed.fsdp`, chỉ cấp phát vùng nhớ cho các phân mảnh thuộc hạng hiện tại qua `model.to_empty(device=device)` rồi khởi tạo tại chỗ.

<!--en:982e1a82-->
Tiếp đó, ta khởi chạy `TRAIN_FSDP` qua $k$ tiến trình bằng `d2l.torchrun` và thu thập bộ nhớ đỉnh đã cấp phát (`peak_bytes`), thời lượng bước (`times`) cùng thời gian truyền thông NCCL (`comm`) từ hạng 0:

<!--en:b010f490-->
Trong JAX, `fsdp_sharding` phân mảnh từng tensor tham số dọc theo trục đầu tiên chia hết cho $k$ (`P('data')`), và `create` áp đặt ràng buộc phân mảnh này để mỗi GPU chỉ khởi tạo đúng phần phân mảnh của riêng nó trong `model` và `opt`:

<!--en:f2a1ce6c-->
Tiếp theo, ta bọc từng khối trong `nnx.remat` để lưu checkpoint kích hoạt, ép đầu ra kích hoạt của mọi khối trong `loss_fn` giữ nguyên phân mảnh theo batch (`data`) nhằm để XLA tự động sinh các phép all-gather và reduce-scatter của FSDP, đồng thời hiến bộ đệm `model` và `opt` trong `train_step` để trạng thái mới ghi đè tại chỗ lên các phân mảnh cũ:

<!--en:abe6c0d1-->
Trước khi chạy bước tính, ta biên dịch `train_step` trên batch token đã phân mảnh `X` kích thước $(kb, T)$ và truy vấn `compiled.memory_analysis()` để kiểm tra dung lượng bộ nhớ trên mỗi GPU của trạng thái đã hiến cùng các bộ đệm tạm:

<!--en:e7939c2f-->
Để kiểm chứng rằng XLA đã sinh đúng các phép toán tập thể FSDP như kỳ vọng, `collective_megabytes` phân tích văn bản HLO biên dịch và cộng tổng số byte kết quả của từng loại phép toán tập thể trên mỗi GPU:

<!--en:273274b6-->
Kiểm đếm các phép toán tập thể trong `compiled` xác nhận rằng `all-gather` (hai lần mỗi bước) và `reduce-scatter` (một lần mỗi bước) di chuyển đúng dung lượng byte đã dự đoán:

<!--en:166f61d5-->
Bây giờ ta làm nóng `train_step`, bấm giờ ba lần lặp và đo vết bước chạy để ghi nhận thời gian truyền thông NCCL (`comm`) cùng bộ nhớ thiết bị đỉnh (`peak_bytes`):

<!--en:1148a2a5-->
Cuối cùng, ta báo cáo bộ nhớ đỉnh trên mỗi GPU đo được, thời lượng bước trung vị và thời gian nằm trong các kernel truyền thông NCCL trên GPU 0:

<!--en:a083b8f3-->
Cả hai GPU chứa gọn mô hình 36 khối ở mức đỉnh khoảng 16 GiB mỗi card (thấp hơn cận 17 GiB của ta), và mỗi bước mất khoảng 5.5 giây, trong đó GPU 0 dành hơn 90% thời gian bước bên trong các kernel truyền thông NCCL – lệch chưa tới một phần sáu so với mức dự đoán 5 giây trên giấy. Nếu chạy qua NVLink 5 (900 GB/s mỗi chiều), cùng 11.5 GB phép toán tập thể đó chỉ mất khoảng 13 ms, chưa bằng một phần ba mươi thời gian tính toán 0.4 giây.

<!--en:57aba994-->
Phép so sánh này cũng chỉ rõ *khi nào* nên phân mảnh: một mô hình mà trạng thái huấn luyện vừa gọn trên một GPU đi kèm micro-batch hợp lý (như mô hình GPT 18 khối của ta) sẽ huấn luyện nhanh hơn nhiều bằng song song dữ liệu kết hợp tích lũy gradient (chỉ truyền thông một lần cho mỗi bước toàn cục) so với dùng FSDP qua PCIe (phải thu gom lại trọng số hai lần ở mỗi micro-batch).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:d634531c-->
Song song dữ liệu nhân bản toàn bộ $16N$ byte trạng thái Adam ở fp32 trên mọi GPU. ZeRO phân hoạch trạng thái này qua $k$ GPU: giai đoạn 1 phân mảnh mômen bộ tối ưu ($8 + 8/k$ byte/tham số) và giai đoạn 2 phân mảnh thêm cả gradient ($4 + 12/k$ byte/tham số), cả hai đều di chuyển đúng $2(k-1)S/k$ byte mỗi bước y hệt allreduce dạng vòng. Giai đoạn 3 (FSDP) phân mảnh luôn cả trọng số ($16/k$ byte/tham số), thu gom trọng số từng khối cho lượt truyền xuôi cùng truyền ngược rồi reduce-scatter các gradient với dung lượng truyền thông gấp $1.5\times$ song song dữ liệu ($3(k-1)S/k$ byte mỗi GPU). Kỹ thuật phân mảnh giúp hai GPU 24 GiB huấn luyện được mô hình GPT 36 khối có trạng thái 28.6 GiB mà không card đơn lẻ nào chứa nổi.

<!--en:2294243a-->
## Bài tập

<!--en:93e21771-->
1. **Chi phí phân mảnh.** ● Hãy đếm lượng truyền thông trên mỗi GPU trong một bước theo đơn vị $S = 4N$, tức số byte của một bộ trọng số hoặc gradient fp32 đầy đủ.
    1. Một biến thể của ZeRO giai đoạn 3 giữ nguyên mọi khối đã thu gom trong bộ nhớ kể từ lượt truyền xuôi cho tới khi lượt truyền ngược của khối đó hoàn tất. Cách này loại bỏ được phép toán tập thể nào, và phải từ bỏ bao nhiêu phần tiết kiệm bộ nhớ so với :numref:`tab_mgp-zero`?
    1. FSDP độ chính xác hỗn hợp thực hiện all-gather trọng số ở bf16 và reduce-scatter gradient ở bf16, trong khi vẫn giữ các phân mảnh trọng số chính cùng Adam của mỗi GPU ở fp32. Hãy so sánh số byte truyền mỗi bước của nó với song song dữ liệu fp32, đồng thời so sánh bộ nhớ trên mỗi tham số với hàng cuối của :numref:`tab_mgp-zero`.
    1. Với mô hình GPT 36 khối trên $k = 2$ GPU tại mức $\beta_\textrm{link}$ đo được, một bước cần bao nhiêu token mỗi GPU để thời gian tính toán có lưu checkpoint ($8N$ FLOP/token ở tốc độ 83 TFLOP/s) ngang bằng thời gian truyền thông :eqref:`eq_fsdp_comm`? Lượng kích hoạt đó có vừa bộ nhớ card không, và vì sao tích lũy gradient không giúp ích gì khi FSDP thu gom lại trọng số ở mọi micro-batch?

<!--en:1f9dc34e-->
2. [extended] **Phân mảnh trạng thái bộ tối ưu.** ● Hãy tự lập trình ZeRO giai đoạn 1 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` xuất phát từ `TRAIN_DDP` (:numref:`sec_multi_gpu_concise`) với `torch.optim.Adam`.
    1. Hãy phân hoạch các tensor tham số qua các hạng sao cho mỗi hạng sở hữu xấp xỉ $1/k$ số tham số và chỉ chạy Adam trên những tensor thuộc quyền sở hữu của mình, sau đó quảng bá từng tensor đã cập nhật từ hạng sở hữu bằng `dist.broadcast`. Hãy kiểm chứng rằng tham số thu được khớp với DDP Adam đầy đủ sau vài bước, đồng thời so sánh với `torch.distributed.optim.ZeroRedundancyOptimizer`.
    1. Hãy đo bộ nhớ GPU đang cấp phát và bộ nhớ đỉnh tại $k = 2$ và $k = 4$ khi có và không có phân mảnh, rồi so sánh tổng số byte gửi bởi allreduce DDP cộng quảng bá từ chủ sở hữu với reduce-scatter cộng all-gather của giai đoạn 1.

<!--en:d13a5945-->
3. [code] **Song song tensor so với song song dữ liệu.** ● Xét khối MLP $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$ với $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$ và $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$ trải trên $k$ thiết bị. Song song tensor (:numref:`fig_splitting`, :cite:`shoeybi2019megatron`) chia $\mathbf{W}_1$ theo cột và $\mathbf{W}_2$ theo hàng.
    1. Hãy chứng minh rằng mỗi thiết bị có thể tính một tổng riêng phần đầu ra cỡ $n \times d$ mà không cần truyền thông, và cộng $k$ đầu ra riêng phần đó sẽ thu được $\mathbf{Y}$. Lượt truyền xuôi cần phép toán tập thể nào, và lượt truyền ngược cần phép toán tập thể nào cho $\nabla_{\mathbf{X}}$?
    1. Hãy so sánh số lượng giá trị gửi đi trên mỗi thiết bị trong một bước giữa song song tensor và song song dữ liệu, rồi tìm ngưỡng số token $n$ mà dưới mức đó song song tensor gửi ít dữ liệu hơn. Tuy vậy, vì sao song song tensor vẫn chỉ giới hạn trong các miền NVLink tốc độ cao nội bộ một nút máy?
    1. Sử dụng `parallelize_module` cùng `ColwiseParallel()` và `RowwiseParallel()` trên `DeviceMesh` 1 chiều, hãy đếm số phép toán tập thể chiều xuôi và chiều ngược bằng `CommDebugMode`.
   :exlabel:`ex_mgp-tensor`

<!--en:8f3c0a63-->
2. [extended] **Phân mảnh trạng thái bộ tối ưu.** ● Hãy lập trình ZeRO giai đoạn 1 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` theo lối khai báo xuất phát từ `train_step` (:numref:`sec_multi_gpu_concise`) với `optax.adam`. Hãy giữ tham số mô hình ở dạng nhân bản (`P()`) và đặt các nút lá của `nnx.state(opt)` theo `fsdp_sharding`.
    1. Hãy bảo đảm tham số vẫn được nhân bản ở cuối `train_step` thông qua `jax.sharding.reshard` nếu cần, và kiểm chứng rằng cập nhật tham số qua nhiều bước khớp với Adam nhân bản.
    1. Hãy kiểm tra bước đã biên dịch bằng `collective_megabytes` rồi đối chiếu các phép toán tập thể cùng bộ nhớ sống/bộ nhớ đỉnh tại $k = 2$ và $k = 4$ với :numref:`tab_mgp-zero`.

<!--en:7d3b57ef-->
3. [code] **Song song tensor so với song song dữ liệu.** ● Xét khối MLP $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$ với $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$ và $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$ trải trên $k$ thiết bị. Song song tensor (:numref:`fig_splitting`, :cite:`shoeybi2019megatron`) chia $\mathbf{W}_1$ theo cột (`P(None, 'data')`) và $\mathbf{W}_2$ theo hàng (`P('data', None)`).
    1. Hãy chứng minh rằng mỗi thiết bị có thể tính một tổng riêng phần đầu ra cỡ $n \times d$ mà không cần truyền thông, và cộng $k$ đầu ra riêng phần đó sẽ thu được $\mathbf{Y}$. Lượt truyền xuôi cần phép toán tập thể nào, và lượt truyền ngược cần phép toán tập thể nào cho $\nabla_{\mathbf{X}}$?
    1. Hãy so sánh số lượng giá trị gửi đi trên mỗi thiết bị trong một bước giữa song song tensor và song song dữ liệu, rồi tìm ngưỡng số token $n$ mà dưới mức đó song song tensor gửi ít dữ liệu hơn. Tuy vậy, vì sao song song tensor vẫn chỉ giới hạn trong các miền NVLink tốc độ cao nội bộ một nút máy?
    1. Hãy đặt $\mathbf{W}_1$ theo `P(None, 'data')`, $\mathbf{W}_2$ theo `P('data', None)` và $\mathbf{X}$ nhân bản trên lưới `Auto`, biên dịch JIT lượt truyền xuôi và truyền ngược rồi kiểm tra các phép toán tập thể được sinh ra.
   :exlabel:`ex_mgp-tensor`

<!--en:f98d8942-->
4. **Nạp trước khối kế tiếp.** Trong lượt truyền xuôi dưới FSDP, gọi $g$ là thời gian all-gather của một khối và $c$ là thời gian tính toán của khối đó. Khi không chồng lấp, $L$ khối mất thời gian $L(g + c)$; kỹ thuật nạp trước phát lệnh all-gather của khối $l + 1$ ngay trong lúc khối $l$ đang tính toán.
    1. Hãy chứng minh rằng nạp trước rút ngắn thời gian lượt truyền xuôi xuống còn $g + (L-1)\max(g, c) + c$, và giải thích vì sao không một lịch biểu nào có thể đạt tốt hơn $L\max(g, c)$.
    1. Hãy tính $g$ và $c$ cho một khối của mô hình GPT 36 khối ($50$M tham số, 2048 token/GPU, tốc độ 83 TFLOP/s) trên liên kết PCIe của ta so với NVLink 5 (900 GB/s), rồi nêu mức thời gian mà nạp trước tiết kiệm được trên từng loại liên kết.

<!--en:3ee51ae5-->
[Thảo luận](https://d2l.discourse.group/t/36886)

<!--en:214c5972-->
ZeRO và song song dữ liệu phân mảnh toàn phần (FSDP)<br>**nút cổ chai trạng thái 16N · ZeRO giai đoạn 1–3 · all-gather và reduce-scatter · vòng đời FSDP · truyền thông so với bộ nhớ**

<!--en:39dbafcc-->
::: {.slide title="Khi riêng trạng thái tham số 16N đã vượt quá bộ nhớ GPU"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:974ac1de-->
Nhân đôi mô hình GPT 1B tham số từ $18$ lên $36$ khối (độ rộng $d = 2048$) tạo ra mô hình $1.92\text{B}$ tham số mà trạng thái Adam `float32` ($16N$ byte) không còn vừa trên card RTX 4090 dung lượng $24\text{ GiB}$:

<!--en:842c633b-->
- **Vì sao song song dữ liệu bó tay:** DDP tiêu chuẩn nhân bản đủ cả $16\text{ B/param}$ ($28.6\text{ GiB}$) trên mọi GPU, nên bốn card $24\text{ GiB}$ cũng tràn bộ nhớ ngay trước khi xử lý token đầu tiên hệt như một card.

<!--en:05f1f61d-->
::: {.slide title="Vì sao nhân bản trạng thái qua k GPU là dư thừa"}

<!--en:5e1073f6-->
[Nhận xét cốt lõi]{.kicker}

<!--en:9cd5c2c2-->
- **Trọng số ($\mathbf{W}_\ell$, $4\text{ B/param}$):** Chỉ cần dùng trong lúc khối $\ell$ thực thi lượt truyền xuôi hoặc truyền ngược của nó.

<!--en:e8f295e3-->
- **Gradient ($\nabla\mathbf{W}_\ell$, $4\text{ B/param}$):** Chỉ cần giữ từ lượt truyền ngược của khối $\ell$ cho tới bước cập nhật bộ tối ưu.

<!--en:534d7df8-->
- **Mômen Adam ($\mathbf{m}, \mathbf{v}$, $8\text{ B/param}$):** Chỉ được chạm tới **duy nhất bên trong phép cập nhật Adam theo từng phần tử** ở cuối bước – mỗi GPU trong $k$ GPU chỉ cần sở hữu và cập nhật $1/k$ số tham số.

<!--en:5d82e95a-->
::: {.slide title="Ba giai đoạn ZeRO: bộ nhớ mỗi GPU theo từng giai đoạn"}

<!--en:8c793f18-->
[Phân loại ZeRO]{.kicker}

<!--en:fc8e69f6-->
- **ZeRO-1 ($8 + 8/k\text{ B/param}$):** Phân mảnh mômen Adam $\mathbf{m}, \mathbf{v}$ qua $k$ GPU ($21.4\text{ GiB}$ tại $k=2$ cho GPT $1.92\text{B}$).

<!--en:2f13cd68-->
- **ZeRO-2 ($4 + 12/k\text{ B/param}$):** Phân mảnh mômen + gradient ($17.9\text{ GiB}$ tại $k=2$) với cùng dung lượng truyền thông $2\,\frac{k-1}{k}S$ như DDP.

<!--en:cf1ff427-->
- **ZeRO-3 / FSDP ($16/k\text{ B/param}$):** Phân mảnh cả trọng số, gradient và mômen ($14.3\text{ GiB}$ tại $k=2$, chừa lại $\sim 10\text{ GiB}$ cho kích hoạt).

<!--en:40665bcf-->
::: {.slide title="Các nguyên thủy tập thể đứng sau huấn luyện phân mảnh"}

<!--en:67dff45d-->
[Phép toán tập thể]{.kicker}

<!--en:66919a60-->
- **Allreduce dạng vòng = Reduce-scatter + All-gather:** Phân rã phép cộng tổng dung lượng $\frac{2(k-1)}{k}S$ thành hai nửa phép toán tập thể cỡ $\frac{k-1}{k}S$ byte mỗi pha.

<!--en:cdd8936a-->
- **Reduce-scatter ($\text{Full } S \to \text{Summed } S/k$):** Cộng gradient qua các GPU và giao phân mảnh thứ $j$ về đúng GPU chủ sở hữu $j$.

<!--en:0cf1cef3-->
- **All-gather ($\text{Shard } S/k \to \text{Full } S$):** Khôi phục trọng số đầy đủ trên các GPU vừa đúng lúc tầng mạng cần chạy hoặc sau bước cập nhật bộ tối ưu phân mảnh.

<!--en:218963e7-->
::: {.slide title="ZeRO giai đoạn 1: phân mảnh mômen bộ tối ưu không tốn thêm truyền thông"}

<!--en:f2456114-->
[ZeRO giai đoạn 1]{.kicker}

<!--en:ae23fc50-->
- **Chèn Adam vào giữa hai nửa của allreduce:** (1) Reduce-scatter các gradient ($\frac{k-1}{k}S$), (2) cập nhật $1/k$ trọng số sở hữu bằng $1/k$ mômen Adam sở hữu, (3) all-gather các trọng số vừa cập nhật ($\frac{k-1}{k}S$).

<!--en:cea32378-->
- **Không phát sinh thêm byte truyền thông nào:** Tổng lưu lượng mỗi GPU vẫn là $\frac{2(k-1)}{k}S$, bằng hệt DDP tiêu chuẩn nhưng giảm $k\times$ bộ nhớ trạng thái Adam.

<!--en:f2093eb9-->
::: {.slide title="ZeRO giai đoạn 2: cuốn chiếu reduce-scatter các gradient"}

<!--en:8d7acada-->
[ZeRO giai đoạn 2]{.kicker}

<!--en:6c2247a7-->
Vì sao phải giữ toàn bộ $4N$ byte gradient tới tận cuối lượt truyền ngược nếu mỗi GPU chỉ cập nhật $1/k$ số tham số? **ZeRO giai đoạn 2** gộp luôn việc giải phóng gradient vào lượt truyền ngược:

<!--en:f90afe4c-->
- **Reduce-scatter theo bucket ngay trong `backward()`:** Ngay khi lan truyền ngược tính xong gradient của một khối hoặc một bucket, các GPU lập tức khởi chạy **reduce-scatter** trên bucket đó.

<!--en:9c3b5f14-->
- **Giải phóng tức thì các phân mảnh không sở hữu:** Mỗi GPU chỉ giữ lại lát cắt gradient tổng $1/k$ mà nó sở hữu và giải phóng ngay $(k-1)/k$ lát cắt còn lại trước khi khối truyền ngược kế tiếp chạy.

<!--en:27e2a04b-->
- **Cùng dung lượng truyền thông như DDP:** Tính gộp cả lượt truyền ngược và bước all-gather trọng số cuối bước, mỗi GPU vẫn chỉ truyền tổng cộng $\frac{2(k-1)}{k}S$ byte mà không bao giờ phải khởi tạo cùng lúc trọn tensor gradient $4N$.

<!--en:f3e5680d-->
::: {.slide title="ZeRO giai đoạn 3 (FSDP): thu gom và giải phóng trọng số theo khối"}

<!--en:939754cb-->
[Song song dữ liệu phân mảnh toàn phần]{.kicker}

<!--en:8f34fb2e-->
- **Phân mảnh trọng số (tổng trạng thái $16N/k$):** Giữa các lần sử dụng, mỗi GPU chỉ lưu $1/k$ trọng số của từng khối.

<!--en:ecf1f68b-->
- **Vòng đời theo từng khối:** Trước khi khối $\ell$ chạy ở **lượt truyền xuôi**, một phép **all-gather** ghép đủ trọng số của nó vào bộ đệm tạm rồi giải phóng ngay khi khối $\ell$ hoàn tất. Sang **lượt truyền ngược**, phép **all-gather** thứ hai ghép lại trọng số khối $\ell$, tiếp nối bởi **reduce-scatter** trên gradient khối $\ell$ và giải phóng trọng số ngay lập tức.

<!--en:f3069360-->
::: {.slide title="Chi phí truyền thông của FSDP: gấp 1.5× dung lượng song song dữ liệu"}

<!--en:cd44412f-->
[Mô hình truyền thông]{.kicker}

<!--en:84b3ef16-->
- **Lưu lượng gấp $1.5\times$ DDP:** Vì FSDP giải phóng trọng số đã gom ngay sau lượt truyền xuôi, nó phải trả thêm một phép all-gather trong lượt truyền ngược ($3$ pha tập thể so với $2$).

<!--en:bd6d5aef-->
- **Quy luật mở rộng khi $k$ tăng:** Thêm GPU giúp chia nhỏ bộ nhớ trạng thái tĩnh ($16N/k \downarrow$), trong khi truyền thông mỗi GPU tăng từ $1.5\,S$ ($k=2$) tiến tới $3S$ ($k \to \infty$).

<!--en:d3dd03aa-->
::: {.slide title="Đo băng thông all-gather trên hai card RTX 4090"}

<!--en:37794ebb-->
[Hiệu chuẩn liên kết]{.kicker}

<!--en:60816398-->
Trước khi chạy mô hình GPT 36 khối trên $k = 2$ GPU, ta hiệu chuẩn $\beta_{\textrm{link}}$ bằng phép all-gather $256\text{ MiB}$ giữa hai card RTX 4090:

<!--en:af7e39d8-->
- **Tốc độ liên kết qua máy chủ nhất quán:** Mỗi GPU gửi $(k-1)/k = 1/2$ đầu ra $256\text{ MiB}$ ($128\text{ MiB}$) ở băng thông bus $\sim 2.2\text{--}2.3\text{ GB/s}$ ($\beta_{\textrm{link}} \approx 0.43\text{--}0.45\text{ ns/B}$), khớp với tốc độ liên kết allreduce thuần ở §{sec_multi_gpu_concise}.

<!--en:378ce7de-->
::: {.slide title="Dự đoán bộ nhớ, truyền thông và tính toán cho GPT 1.9B"}

<!--en:649eb15a-->
[Dự đoán bước tính]{.kicker}

<!--en:d0078a9c-->
Bây giờ ta dự đoán bộ nhớ đỉnh, thời gian truyền thông và thời gian tính toán cho một bước FSDP của mô hình GPT 36 khối, $1.92\text{B}$ tham số ($S = 4N = 7.7\text{ GB}$) trên $k = 2$ GPU với $b = 2$ chuỗi dài $T = 1{,}024$ token mỗi GPU kèm lưu checkpoint kích hoạt theo khối:

<!--en:ffae7134-->
- **Dự đoán bộ nhớ ($\le 17\text{ GiB} < 24\text{ GiB}$):** Trạng thái phân mảnh $16N/2 = 14.3\text{ GiB}$ + kích hoạt đã lưu checkpoint ($\sim 1\text{ MiB/token} \times 2{,}048 \approx 2\text{ GiB}$) + 1–2 khối đang thu gom sống ($\sim 0.4\text{ GiB}$) $\approx 16.7\text{ GiB}$.

<!--en:061ae86e-->
- **Dự đoán thời gian ($\sim 5\text{ s}$ truyền thông so với $0.4\text{ s}$ tính toán):** Tại $k = 2$, mỗi GPU truyền $1.5\,S = 11.5\text{ GB}$ qua liên kết PCIe $2.2\text{ GB/s}$ ($\sim 5.0\text{ s}$), áp đảo hoàn toàn $0.4\text{ s}$ số học `tf32` ($8N$ FLOP/token khi có lưu checkpoint).

<!--en:297a373a-->
::: {.slide title="Khởi tạo trên thiết bị meta và fully_shard trong PyTorch" only="pytorch"}

<!--en:98bce545-->
[FSDP trong PyTorch]{.kicker}

<!--en:43f4b79d-->
Để không bao giờ cấp phát trọn trạng thái $28.6\text{ GiB}$ trên bất kỳ GPU đơn lẻ nào lúc khởi động, ta dựng mô hình trên thiết bị `'meta'` không tốn bộ nhớ, phân mảnh từng khối bằng `fully_shard` và chỉ cấp phát các phân mảnh cục bộ qua `to_empty`:

<!--en:9a4fa79a-->
- **Vì sao `fully_shard` bọc riêng từng khối:** Bọc tại ranh giới khối bảo đảm mỗi thời điểm chỉ có một khối $50\text{M}$ tham số ($\sim 200\text{ MB}$) được all-gather thay vì toàn bộ mô hình $1.92\text{B}$ tham số.

<!--en:a01b2fe4-->
::: {.slide title="Tránh tràn RAM máy chủ khi khởi động FSDP đa tiến trình" only="pytorch"}

<!--en:081c51a0-->
[Kỷ luật khởi tạo]{.kicker}

<!--en:e6288fc8-->
Khi `torchrun` bật $k$ tiến trình thợ trên cùng một máy chủ, cách khởi tạo mô hình ngây thơ có thể làm tràn RAM máy chủ hoặc VRAM GPU trước cả khi FSDP bắt đầu chạy:

<!--en:d6b2012a-->
- **Cạm bẫy 1 – Khởi tạo tường minh trên GPU trước `fully_shard`:** Gọi `d2l.GPT(**config).to(device)` trước `fully_shard` sẽ cấp phát $4N = 7.7\text{ GB}$ ngay trên card; với các mô hình lớn hơn ($7\text{B+}$), thao tác này gây lỗi tràn bộ nhớ CUDA tức thì.

<!--en:25bbfbd2-->
- **Cạm bẫy 2 – $k$ bản sao trong RAM máy chủ:** Nếu cả $k = 8$ tiến trình đồng thời dựng và khởi tạo một mô hình $30\text{ GB}$ trên RAM CPU, chúng sẽ ngốn $8 \times 30 = 240\text{ GB}$ DRAM máy chủ.

<!--en:9474ff4b-->
- **Mẫu chuẩn sản xuất:** Dựng trên `torch.device('meta')` $\to$ bọc `fully_shard` từng khối $\to$ cấp phát vùng nhớ GPU cục bộ $1/k$ bằng `model.to_empty(device=device)` $\to$ khởi tạo hoặc nạp luồng checkpoint thẳng vào các `DTensor` đã phân mảnh.

<!--en:bdf836d1-->
::: {.slide title="Phân mảnh khai báo tham số và kích hoạt trong JAX" only="jax"}

<!--en:4307d10f-->
[FSDP trong JAX]{.kicker}

<!--en:9256a6b5-->
Trong JAX, FSDP không đòi hỏi viết một dòng mã all-gather hay reduce-scatter thủ công nào: ta phân mảnh từng tensor tham số dọc theo trục đầu tiên chia hết cho $k$ (`fsdp_sharding`) và ép đầu ra kích hoạt của mỗi khối giữ nguyên phân mảnh theo batch (`P('data')`):

<!--en:d7362e20-->
- Vì trọng số khối được phân mảnh trên `'data'` và kích hoạt khối *cũng* được phân mảnh trên `'data'`, XLA tự động sinh phép all-gather trọng số của từng khối trước phép nhân ma trận và phép reduce-scatter gradient trọng số trong lượt truyền ngược.

<!--en:b42d90d7-->
- **Lưu lượng khớp chính xác:** Tính theo kích thước kết quả HLO (gấp $2 \times$ số byte gửi tại $k=2$), all-gather tạo ra $2S \approx 15.0\text{ GB}$ (gửi $S = 7.5\text{ GB}$) và reduce-scatter tạo ra $S/2 \approx 3.8\text{ GB}$ (gửi $3.8\text{ GB}$), tổng cộng gửi $11.3\text{ GB} \approx 1.5\,S$.

<!--en:c803ae9c-->
::: {.slide title="Kiểm tra kế hoạch bộ nhớ mỗi GPU và hiến bộ đệm của XLA" only="jax"}

<!--en:6be3765f-->
[Kế hoạch bộ nhớ trình biên dịch]{.kicker}

<!--en:4b51524b-->
Truy vấn `compiled.memory_analysis()` trước khi chạy bất kỳ bước nào xác nhận rằng kế hoạch bộ nhớ tĩnh của XLA nằm gọn thoải mái trong giới hạn $24\text{ GiB}$ mỗi GPU:

<!--en:30c55f2f-->
- **Hiến bộ đệm (`donate_argnums=(0, 1)`):** Đánh dấu các bộ đệm trọng số phân mảnh và mômen Adam cũ ($10.7\text{ GiB} = 12N/2$) để tái sử dụng tại chỗ cho trạng thái mới; nếu không hiến bộ đệm, việc giữ đồng thời cả trạng thái cũ lẫn mới trong bước cập nhật bộ tối ưu sẽ đòi hỏi $2 \times 10.7 = 21.4\text{ GiB}$ và gây tràn bộ nhớ.

<!--en:f7c44630-->
::: {.slide title="Đo bước FSDP: đỉnh 16 GiB, 90% thời gian là truyền thông"}

<!--en:dbb2c465-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:c62bb76c-->
Chạy một bước của mô hình GPT 36 khối, $1.92\text{B}$ tham số trên hai card RTX 4090 dung lượng $24\text{ GiB}$ xác nhận cả hai dự đoán về bộ nhớ lẫn thời gian:

<!--en:02b7140a-->
- **Vừa khít bộ nhớ:** Mỗi GPU đạt đỉnh ở **$\sim 16\text{ GiB}$** (dưới cận $17\text{ GiB}$ của ta), huấn luyện thành công mô hình có trạng thái $28.6\text{ GiB}$ mà không card đơn lẻ nào chứa nổi.

<!--en:8f6ea900-->
- **Truyền thông áp đảo trên PCIe:** Mỗi bước mất **$\sim 5.5\text{ s}$**, trong đó GPU 0 dành trên **$90\%$ thời gian bước ($\sim 5.0\text{ s}$) trong các kernel truyền thông NCCL** và chỉ khoảng $\sim 0.4\text{ s}$ cho phép tính số học.

<!--en:b31c925b-->
::: {.slide title="FSDP qua PCIe trung chuyển máy chủ so với mạng NVLink 5"}

<!--en:1c7e2089-->
[Độ nhạy theo liên kết]{.kicker}

<!--en:92c65c19-->
- **PCIe 4.0 trung chuyển máy chủ ($\sim 2.2\text{ GB/s}$):** Di chuyển $1.5\,S = 11.5\text{ GB}$ mất $\sim 5.0\text{ s}$ so với $0.40\text{ s}$ tính toán, khiến bước chạy bị nghẽn nặng ở liên kết (tỷ phần tính toán chỉ $\sim 7\%$).

<!--en:580b942d-->
- **NVLink 4/5 ($450\text{--}900\text{ GB/s}$):** Cùng khối lượng $11.5\text{ GB}$ đó hoàn tất trong $13\text{--}26\text{ ms}$, thấp hơn cả thời gian tính toán của toàn bước trên các GPU ấy ($14\text{--}32\text{ ms}$ ở tốc độ đỉnh `bf16` của B200/H100).

<!--en:5f61af62-->
- **Nạp trước theo khối:** Chồng lấp phép all-gather của khối $\ell+1$ với phần tính toán của khối $\ell$ sẽ che khuất hoàn toàn truyền thông khi $g \le c$.

<!--en:bd7a3f83-->
::: {.slide title="Khi nào nên phân mảnh so với nhân bản kèm tích lũy gradient"}

<!--en:69e9d074-->
[Hướng dẫn quyết định]{.kicker}

<!--en:4c286512-->
- **Khi $16N$ vừa bộ nhớ (ví dụ GPT 1B trên card $24\text{ GiB}$):** Hãy dùng **DDP + tích lũy gradient** – các GPU chỉ truyền thông **một lần cho mỗi bước toàn cục** sau khi cả $m$ micro-batch hoàn tất.

<!--en:9c457b05-->
- **Vì sao FSDP thua thiệt trên PCIe khi có tích lũy:** FSDP giải phóng trọng số sau mỗi khối, buộc nó phải thu gom lại toàn bộ trọng số **hai lần ở từng micro-batch** (tăng thêm $2m\times$ lưu lượng PCIe).

<!--en:a9e82535-->
- **Thang nâng cấp:** DDP $\to$ ZeRO-1/2 $\to$ ZeRO-3 (FSDP) chỉ khi nhu cầu bộ nhớ thực sự đòi hỏi.

<!--en:82d02841-->
::: {.slide title="Kiểm tra khái niệm: bộ nhớ ZeRO, lưu lượng FSDP và liên kết"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:dedd14db-->
Hãy giải ba tình huống phân mảnh sau ($S = 4N$: số byte của một bản sao `float32` đầy đủ của trọng số hoặc gradient):

<!--en:f15dc987-->
1. Với $N = 4 \times 10^9$ tham số ($16N = 64\text{ GB}$ trạng thái Adam `float32`) trên $k = 4$ GPU: mỗi GPU nắm giữ bao nhiêu GB trạng thái sau lượt truyền ngược dưới **DDP**, **ZeRO-1**, **ZeRO-2** và **ZeRO-3 (FSDP)**?

<!--en:f7419112-->
2. FSDP độ chính xác hỗn hợp giữ các phân mảnh ở `float32` nhưng thực hiện all-gather trọng số và reduce-scatter gradient ở `bfloat16` ($2\text{ B}$). Mỗi GPU truyền bao nhiêu byte mỗi bước so với DDP `float32`?

<!--en:a2522324-->
3. Khi mở rộng FSDP từ $k = 2$ GPU lên $k = 64$ GPU, bộ nhớ trạng thái mỗi GPU thay đổi theo hệ số nào, và dung lượng truyền thông mỗi GPU trong một bước thay đổi theo hệ số nào?

<!--en:557b98b6-->
**Đáp án:**

<!--en:3da1bef2-->
1. **DDP ($16N$):** $\mathbf{64\text{ GB}}$; **ZeRO-1 ($(8 + 8/k)N = 10N$):** $\mathbf{40\text{ GB}}$; **ZeRO-2 ($(4 + 12/k)N = 7N$):** $\mathbf{28\text{ GB}}$; **ZeRO-3 / FSDP ($16N/k = 4N$):** $\mathbf{16\text{ GB}}$ mỗi GPU.

<!--en:c582273f-->
2. **Ít lưu lượng hơn cả DDP `float32`:** Giảm nửa kiểu dữ liệu tập thể sang `bfloat16` làm giảm nửa $S_{\textrm{comm}}$ từ $4N \to 2N = S/2$, nên 3 pha FSDP di chuyển $\frac{3(k-1)}{k} \frac{S}{2} = \mathbf{1.5\,\frac{k-1}{k}S}$ byte (*ít hơn* $25\%$ so với $\frac{2(k-1)}{k}S$ của DDP `float32`).

<!--en:89b4cc07-->
3. **Bộ nhớ giảm đi $32\times$** ($16N/2 \to 16N/64$), trong khi **truyền thông mỗi GPU tăng gần $2\times$** (từ $3(1/2)S = 1.5\,S$ tại $k=2$ lên $3(63/64)S \approx 2.95\,S$ tại $k=64$).

<!--en:9a53155d-->
::: {.slide title="Tóm tắt: ZeRO giai đoạn 1–3 và các đánh đổi của FSDP"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:d851a9dd-->
| Chiến lược | Thành phần phân mảnh qua $k$ GPU | Bộ nhớ / tham số (Adam `fp32`) | Phép toán tập thể mỗi bước | Số byte gửi / GPU ($S = 4N$) |

<!--en:2e6299c4-->
| **DDP tiêu chuẩn** | Chỉ minibatch | $16\text{ B}$ | 1 allreduce | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:7123e5aa-->
| **ZeRO giai đoạn 1** | Mômen bộ tối ưu ($\mathbf{m}, \mathbf{v}$) | $8 + \frac{8}{k}\text{ B}$ | 1 reduce-scatter + 1 all-gather | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:62977595-->
| **ZeRO giai đoạn 2** | Mômen + gradient ($\nabla \mathbf{W}$) | $4 + \frac{12}{k}\text{ B}$ | Reduce-scatter theo bucket + 1 all-gather | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:4432a1a5-->
| **ZeRO giai đoạn 3 (FSDP)** | Mômen + gradient + trọng số ($\mathbf{W}$) | **$\frac{16}{k}\text{ B}$** | 2 all-gather + 1 reduce-scatter | **$\frac{3(k-1)}{k}S < 3S$** |

<!--en:7014f3c6-->
| **FSDP truyền `bf16`** | Toàn bộ trạng thái (phân mảnh chính ở `fp32`) | $\frac{16}{k}\text{ B}$ (+ khối sống) | 2 all-gather `bf16` + 1 RS `bf16` | $\frac{1.5(k-1)}{k}S < 1.5S$ |
