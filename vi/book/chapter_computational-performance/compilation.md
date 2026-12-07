<!--en:95e8cfb0-->
# Đồ thị tính toán và biên dịch

<!--en:44e0f922-->
Trong :numref:`sec_perf_model`, chuỗi hàm kích hoạt gồm tám phép toán `gelu_ish` chạy lâu gấp tám đến chín lần so với một phép cộng đơn lẻ trên cùng tensor đó: mỗi phép toán chạy như một kernel GPU riêng biệt phải đọc đầu vào từ DRAM rồi ghi đầu ra ngược trở lại (18 lượt truyền mảng thay vì 2). Trên một tensor nhỏ, cùng chuỗi đó còn chậm vì lý do thứ hai: mọi phép toán đều được điều phối từ Python, và máy chủ tốn thời gian khởi chạy từng kernel còn lâu hơn thời gian GPU thực thi nó.

<!--en:b6b2f57c-->
Cả hai chi phí đều bắt nguồn từ *thực thi tức thì* (eager execution), chế độ chạy từng phép toán một ngay khi Python đi tới chúng. Trao toàn bộ chương trình cho trình biên dịch trước khi thực thi sẽ giải quyết cả hai vấn đề: *hợp nhất phép toán* (operation fusion) gộp các chuỗi phép toán theo từng phần tử thành một kernel duy nhất chỉ đọc đầu vào một lần và ghi đầu ra một lần (khắc phục chi phí bị giới hạn bởi băng thông), còn *phát lại kernel* (kernel replay) ghi lại một chuỗi lệnh khởi chạy kernel rồi phát lại chúng chỉ bằng một lời gọi duy nhất từ máy chủ (khắc phục chi phí bị giới hạn bởi điều phối). Một phép nhân ma trận lớn bị giới hạn bởi tính toán tự thân không hưởng lợi từ cả hai kỹ thuật này, dù việc biên dịch các phép toán theo từng phần tử bao quanh nó vẫn mang lại hiệu quả rõ rệt.

<!--en:5a3b2d23-->
## Thu giữ đồ thị

<!--en:22dadb52-->
### Đồ thị tính toán

<!--en:55d99e6e-->
Các phép toán của một mạng nơ-ron tạo thành một *đồ thị tính toán* có hướng mà các đỉnh là những phép toán nguyên thủy và các cung mang các tensor (:numref:`fig_compute_graph`). Dù autograd tức thì (:numref:`sec_autograd`) cũng ghi lại một băng truyền ngược trong lượt truyền xuôi, bản ghi đó đến quá muộn để tối ưu hóa chính lượt truyền xuôi: vào thời điểm cuộn băng hình thành, mọi phép toán đều đã phải trả thời gian điều phối $h$ từ máy chủ và tự thực hiện chuyến khứ hồi riêng qua bộ nhớ GPU. Muốn tối ưu hóa chương trình, ta cần *thu giữ đồ thị* (graph capture), tức thu được đồ thị tính toán trước khi các phép toán thực thi.

<!--en:27d8c413-->
![Đồ thị tính toán của một mạng hai tầng kèm hàm mất mát. Vi phân tự động duyệt ngược đồ thị này; còn trình biên dịch nắm toàn bộ đồ thị trước lượt truyền xuôi có thể viết lại nó.](../img/mdl-perf-compute-graph.svg)

<!--en:aa47bc8e-->
### Truy vết

<!--en:7cb3ecc9-->
Các framework hiện đại thu giữ đồ thị bằng kỹ thuật *truy vết* (tracing): chạy hàm Python một lần trên các *phần tử giữ chỗ* (placeholders) ký hiệu chỉ mang kích thước và kiểu dữ liệu chứ không chứa giá trị số cụ thể (:numref:`fig_compile_pipelines`). Mọi phép toán tensor trên phần tử giữ chỗ được ghi nhận thành một đỉnh trong đồ thị, còn các luồng điều khiển Python thông thường chỉ phụ thuộc vào kích thước tĩnh hoặc cận vòng lặp tĩnh sẽ được trải phẳng ngay trong lúc truy vết. Sau đó trình biên dịch hạ cấp đồ thị vừa thu giữ thành các kernel GPU đã hợp nhất và lưu vào bộ nhớ đệm cho các lời gọi về sau có kích thước và kiểu dữ liệu đầu vào trùng khớp.

<!--en:1c591a15-->
![Thu giữ đồ thị. Lời gọi đầu tiên truy vết hàm trên các phần tử giữ chỗ; trình biên dịch biến đồ thị đã ghi nhận thành các kernel để những lời gọi sau có cùng kích thước và kiểu dữ liệu tái sử dụng. Nhánh rẽ phụ thuộc vào giá trị của tensor không thể ghi nhận trực tiếp, còn kích thước hoặc kiểu dữ liệu mới có thể kích hoạt một đợt thu giữ mới.](../img/mdl-perf-compile-pipelines.svg)

<!--en:8db0d260-->
Trong PyTorch, `torch.compile` chặn mã byte Python thông qua TorchDynamo :cite:`Ansel.Yang.He.ea.2024`, truy vết các phép toán tensor thành đồ thị, dùng AOTAutograd để thu giữ trước đồ thị truyền ngược, rồi biên dịch cả hai thành các kernel Triton và C++ hợp nhất thông qua Inductor. Dynamo gắn các *điều kiện canh* (guards) trên kích thước và kiểu dữ liệu đầu vào để các lời gọi kế tiếp nhảy thẳng tới kernel đã biên dịch mỗi khi thỏa mãn điều kiện canh.

<!--en:5d9858b6-->
Trong JAX, `jax.jit` truy vết hàm bằng các đối tượng tracer trừu tượng sang một biểu diễn trung gian có định kiểu (*jaxpr*, có thể kiểm tra qua `jax.make_jaxpr`) :cite:`Frostig.Johnson.Leary.2018`, sau đó trình biên dịch XLA hạ cấp biểu diễn này thành các kernel GPU hợp nhất được lưu đệm theo kích thước và kiểu dữ liệu đầu vào.

<!--en:cca46009-->
### Rẽ nhánh theo giá trị

<!--en:5be46261-->
Vì các phần tử giữ chỗ không mang giá trị số, bộ truy vết không thể định giá một nhánh rẽ Python phụ thuộc dữ liệu như `if x.sum() > 0:`. Một hệ thống thu giữ đồ thị có ba cách phản hồi khả dĩ:

<!--en:ac20f079-->
1. **Đóng băng** nhánh mà một đầu vào ví dụ cụ thể đi qua: chạy nhanh, nhưng âm thầm cho kết quả sai khi các đầu vào tương lai lẽ ra phải đi theo nhánh kia.

<!--en:dacbdbae-->
2. **Từ chối** kèm thông báo lỗi, yêu cầu lập trình viên diễn đạt nhánh rẽ bằng phép toán nguyên thủy của đồ thị: hoặc phép *chọn* (định giá cả hai nhánh rồi lấy một), hoặc *toán tử điều kiện*.

<!--en:d69e06ac-->
3. **Quay lui** về Python bằng cách chèn một *điểm ngắt đồ thị* (graph break): kết thúc đồ thị thứ nhất ngay tại điều kiện rẽ nhánh, để Python định giá nhánh rẽ trên giá trị đã hiện thực hóa, rồi tiếp tục trong đồ thị biên dịch thứ hai.

<!--en:a7fa1d29-->
Các nhánh rẽ dựa trên kích thước tĩnh của tensor (`if x.shape[0] > 4:`) đã được biết ngay tại thời điểm truy vết nên không cần xử lý đặc biệt. Hãy xem framework của chúng ta xử lý nhánh rẽ phụ thuộc dữ liệu như thế nào.

<!--en:a7adc669-->
Theo mặc định, `torch.compile` chèn một điểm ngắt đồ thị: đồ thị 1 tính `x * 2` và `x.sum() > 0`, trả quyền điều khiển về Python để định giá lệnh `if`, rồi điều phối đồ thị 2 ứng với nhánh được chọn. Truyền `fullgraph=True` (hoặc dùng `torch.export`) sẽ từ chối điểm ngắt đồ thị, trong khi viết lại nhánh rẽ bằng `torch.where(x.sum() > 0, x + 1, x - 1)` sẽ thu giữ trọn vẹn một đồ thị duy nhất. Công cụ cũ hơn là `torch.jit.trace` thì đóng băng cứng nhánh rẽ theo đầu vào ví dụ của nó.

<!--en:d59ca368-->
`jax.jit` từ chối bằng cách phát sinh lỗi `TracerBoolConversionError`. Thay lệnh `if` của Python bằng `jax.lax.select` (hoặc `jax.lax.cond` khi chỉ muốn định giá một trong hai nhánh) sẽ thu được một jaxpr duy nhất.

<!--en:91208d38-->
### Kích thước và biên dịch lại

<!--en:c72c3a61-->
Vì trình biên dịch chuyên biệt hóa kernel theo kích thước tensor (kích thước ô lát, cận vòng lặp, bố cục bộ nhớ), việc thay đổi kích thước đầu vào – chẳng hạn minibatch cuối cùng bị lẻ của một epoch hoặc độ dài chuỗi biến thiên – sẽ kích hoạt biên dịch lại trừ khi trình biên dịch khái quát hóa sang các chiều ký hiệu. Trong thực tế, ta hoặc đệm đầu vào về một tập nhỏ các khung kích thước cố định, hoặc đánh dấu các trục biến thiên là chiều động.

<!--en:f606d72a-->
Dynamo biên dịch ở lời gọi đầu tiên ($n = 8$), tái sử dụng đồ thị đó ở lời gọi thứ hai ($n = 8$), và khi gặp $n = 16$ thì biên dịch lại với một chiều ký hiệu (kiểu `SymInt` mang tên `s77`), nhờ vậy xử lý luôn được $n = 32$ mà không cần biên dịch thêm.

<!--en:913152c4-->
`jax.jit` chuyên biệt hóa nghiêm ngặt theo kích thước tĩnh: lệnh `print` của Python thực thi trong lúc truy vết cho các độ dài 8, 16 và 32 (ba lần truy vết cho bốn lời gọi), còn lời gọi thứ hai ở độ dài 8 lấy thẳng từ bộ nhớ đệm.

<!--en:7fbec394-->
## Hợp nhất phép toán

<!--en:287b41dd-->
### Đếm lưu lượng bộ nhớ

<!--en:83aba589-->
Ở chế độ thực thi tức thì, `gelu_ish(x)` chạy tám kernel theo từng phần tử (sáu phép toán một ngôi mà mỗi phép đọc một mảng và ghi một mảng, cộng với hai phép toán hai ngôi mà mỗi phép đọc hai mảng và ghi một mảng), di chuyển tổng cộng $10 + 8 = 18$ mảng có kích thước $nb$ byte. Một kernel hợp nhất chỉ đọc `x` một lần, giữ cả bảy giá trị trung gian trong thanh ghi và ghi đầu ra một lần (:numref:`fig_fusion`), giúp cắt giảm lưu lượng bộ nhớ theo tỷ số

<!--en:fffde429-->
Vì ngay cả kernel đã hợp nhất cũng chỉ thực hiện ~12 FLOP trên mỗi 8 byte ở fp32 ($I \approx 1.5 \ll 82$ FLOP/byte), cả hai phiên bản đều bị giới hạn bởi băng thông và việc hợp nhất được kỳ vọng tăng tốc `gelu_ish` khoảng $9\times$.

<!--en:86dc3a23-->
![Lưu lượng bộ nhớ của `gelu_ish`. Thực thi tức thì chạy tám kernel đọc mười mảng và ghi tám mảng; kernel hợp nhất đọc đầu vào một lần, giữ bảy kết quả trung gian trong thanh ghi và ghi kết quả cuối cùng một lần.](../img/mdl-perf-fusion.svg)

<!--en:d7d6149b-->
Cả hai phiên bản đều luân chuyển dữ liệu qua bộ nhớ ở tốc độ 0.6–0.9 TB/s, và phiên bản đã biên dịch chạy nhanh hơn từ $8\times$ đến $11\times$ – nằm ngay quanh mức dự đoán $9\times$ từ phép đếm byte – đơn giản nhờ loại bỏ 16 trên tổng số 18 lượt truyền DRAM.

<!--en:f853597c-->
Hợp nhất hàm kích hoạt có ý nghĩa lớn đến mức nào bên trong một khối Transformer? Trong mô hình GPT 1B tham số có độ rộng $d = 2048$ và độ rộng ẩn FFN $4d = 8192$ ở bf16, một hàm kích hoạt 8 phép toán chưa hợp nhất trên $M$ token di chuyển $18 \cdot 4dM \cdot 2 = 144\,dM$ byte, trong khi hai phép nhân ma trận FFN bao quanh nó thực hiện $2 \cdot 2 \cdot M \cdot d \cdot 4d = 16\,d^2M$ FLOP. Tỷ số thời gian giữa chúng độc lập với số lượng token $M$:

<!--en:5e925a0c-->
với $I^* = 164$ FLOP/byte và $d = 2048$. Khi chưa hợp nhất, hàm kích hoạt tốn thời gian bằng gần ba phần tư hai phép nhân ma trận; khi đã hợp nhất, con số này xuống dưới một phần mười.

<!--en:85242db0-->
### Khuôn mẫu hợp nhất

<!--en:e4d3ed11-->
Các trình biên dịch thường xuyên hợp nhất hai khuôn mẫu sau:

<!--en:df4e3d0d-->
* **Chuỗi phép toán theo từng phần tử** (hàm kích hoạt, phép cộng phần dư, mặt nạ dropout, bước cập nhật bộ tối ưu), nơi mỗi luồng tính phần tử thứ $i$ của đầu ra ngay trong thanh ghi.

<!--en:32cbb421-->
* **Phép thu gọn theo hàng** (softmax, LayerNorm, RMSNorm), nơi mỗi hàng nằm vừa trong SRAM trên chip để kernel chỉ đọc hàng đó một lần, thực hiện thu gọn và chuẩn hóa ngay trên chip rồi ghi đầu ra một lần.

<!--en:30a0468f-->
Trình biên dịch không tự phát minh ra thuật toán mới: chúng không thể tăng tốc một phép nhân ma trận vốn đã bị giới hạn bởi tính toán, cũng không thể tự tìm ra các thuật toán chia ô lát như FlashAttention (:numref:`sec_attention-at-scale`, :cite:`Dao.Fu.Ermon.ea.2022`), kỹ thuật tránh hiện thực hóa ma trận chú ý kích thước $T \times T$ nhờ co giãn lại softmax trực tuyến (được viết thủ công bằng CUDA hoặc Triton :cite:`Tillet.Kung.Cox.2019`).

<!--en:e0e5282d-->
## Biên dịch một bước huấn luyện

<!--en:cdb85962-->
Bây giờ chúng ta hãy biên dịch một bước huấn luyện hoàn chỉnh – gồm lượt truyền xuôi, mất mát bình phương, lượt truyền ngược và cập nhật SGD – cho mạng MLP 4 tầng có độ rộng 1024 với hàm kích hoạt `gelu_ish` trên một batch gồm 512 mẫu.

<!--en:108b545e-->
Hãy dự đoán thời gian chạy mỗi bước. Bốn phép nhân ma trận ở lượt truyền xuôi và bảy phép ở lượt truyền ngược (tầng đầu tiên không cần tính gradient đầu vào) thực hiện ~$11 \times 2
\cdot 512 \cdot 1024^2 \approx 1.2 \times 10^{10}$ FLOP (tốn 0.14 ms ở tốc độ 82.6 TFLOP/s trong chế độ tf32), trong khi việc đọc và cập nhật 16 MiB tham số di chuyển ~96 MiB dữ liệu (tốn 0.10 ms ở băng thông 1 TB/s), tổng cộng chỉ mất **~0.25 ms** công việc thực sự trên thiết bị. Thế nhưng chế độ thực thi tức thì lại phát đi hơn 100 phép toán riêng lẻ với độ trễ $h \ge 10$ µs mỗi phép (> 1 ms chi phí khởi chạy từ máy chủ), khiến bước chạy tức thì bị nghẽn bởi chi phí điều phối.

<!--en:6c0e6c27-->
Vì quá trình biên dịch tiêu tốn $t_\textrm{compile}$ ở lời gọi đầu tiên và tiết kiệm được $t_\textrm{eager} - t_\textrm{compiled}$ trên mỗi bước, nên nó đạt điểm hòa vốn sau

<!--en:39d3d2ee-->
bước.

<!--en:1ae65b56-->
`torch.compile` mặc định tăng tốc bước huấn luyện chưa tới $2\times$, vẫn cao hơn 5–10× so với mức 0.25 ms công việc thực tế trên thiết bị: `torch.autograd.grad` gây ra một điểm ngắt đồ thị giữa lượt truyền xuôi/truyền ngược với bước cập nhật tham số, đồng thời trình bọc do Inductor sinh ra vẫn khởi chạy từng kernel riêng lẻ từ Python.

<!--en:c9f8115f-->
`jax.jit` biên dịch trọn cả lượt truyền xuôi, lượt truyền ngược và bước cập nhật thành một chương trình XLA duy nhất được khởi chạy chỉ bằng một lời gọi, chạy trong ~0.25 ms – khớp đúng với ước tính trên giấy của ta và nhanh hơn ~$100\times$ so với JAX chưa qua biên dịch JIT.

<!--en:f58957fb-->
## Phát lại kernel

<!--en:769fb216-->
Hợp nhất toán tử không thể gộp các phép nhân ma trận lại với nhau, và khi các kernel còn lại đều ngắn thì chi phí khởi chạy từng kernel từ máy chủ sẽ chi phối thời gian mỗi bước. Hãy xét một chồng gồm 60 tầng tuyến tính không có hệ số điều chỉnh, độ rộng 256 kèm hàm kích hoạt $\tanh$ trên một batch 64 mẫu (120 phép toán mỗi lời gọi). Mỗi tầng chỉ thực hiện $8.4 \times 10^6$ FLOP và di chuyển 384 KiB (< 0.5 µs theo mô hình roofline, và ~4–5 µs thực thi thực tế trên thiết bị, tức cao hơn mức sàn khởi động kernel phần cứng ~1–3 µs mỗi kernel), trong khi thực thi tức thì phải trả chi phí $h$ cho từng phép toán (tổng cộng $120\,h$).

<!--en:a6caae63-->
Để loại bỏ chi phí điều phối từng kernel từ máy chủ, các GPU NVIDIA hỗ trợ *đồ thị CUDA* (CUDA graphs): hệ thống thời gian chạy ghi lại chuỗi lệnh khởi chạy kernel cùng các địa chỉ bộ đệm cố định của chúng một lần duy nhất, rồi phát lại toàn bộ chuỗi chỉ bằng một lệnh khởi chạy từ máy chủ. Vì địa chỉ bộ đệm và kích thước đã được đóng cứng vào bản ghi, dữ liệu đầu vào được chép vào các bộ đệm cố định trước khi phát lại và đầu ra sẽ bị ghi đè ở lần phát lại kế tiếp.

<!--en:4e6fc1af-->
![Trục thời gian của máy chủ và thiết bị đối với một chồng các kernel ngắn. Khi khởi chạy từng kernel một, GPU phải chờ máy chủ trước mỗi kernel và rơi vào trạng thái nhàn rỗi ở khoảng giữa. Đồ thị CUDA phát lại toàn bộ chuỗi chỉ sau một lần khởi chạy duy nhất, nhờ đó các kernel chạy nối tiếp sát nhau.](../img/mdl-perf-kernel-replay.svg)

<!--en:80357d2a-->
:numref:`fig_kernel_replay` đối chiếu hai trục thời gian này. Bản thân các kernel tốn thời gian thực thi như nhau ở cả hai trường hợp; thứ mà cơ chế phát lại loại bỏ chính là khoảng thời gian nhàn rỗi xen giữa chúng.

<!--en:9111087b-->
`torch.compile` mặc định (`fused`) hầu như không nhanh hơn thực thi tức thì là bao: vì Inductor ủy thác các phép nhân ma trận cho cuBLAS nên nó không thể hợp nhất $\tanh$ vào trong chúng, đồng thời vẫn khởi chạy lần lượt từng kernel từ Python (khiến GPU chỉ thực sự bận rộn trong ~15% thời gian lời gọi). Bật đồ thị CUDA qua `mode='reduce-overhead'` sẽ phát lại toàn bộ chuỗi chỉ trong một lần khởi chạy, cắt giảm thời gian gọi khoảng ~$7\times$ xuống sát mức ~0.3 ms thực thi thực tế của GPU.

<!--en:b71a7efd-->
Áp dụng `mode='reduce-overhead'` cho bước huấn luyện MLP ở :numref:`subsec_comp-wholestep` cũng tương tự cắt giảm thời gian mỗi bước xuống dưới một mili-giây, trong đó GPU bận đúng 0.25 ms như dự đoán còn phần thời gian dư ra nằm ở Python tại điểm ngắt đồ thị `autograd.grad`.

<!--en:460b5f69-->
`jax.jit` hợp nhất trực tiếp mỗi phép $\tanh$ vào phép nhân ma trận ngay sau nó và phát lại chuỗi đã biên dịch dưới dạng bộ đệm lệnh XLA (đồ thị CUDA), chạy nhanh hơn ~$30\times$ so với điều phối tức thì và giữ cho GPU bận rộn trong gần như trọn vẹn ~0.25 ms của lời gọi.

<!--en:70f26cee-->
## Giới hạn của biên dịch

<!--en:b55fbcfa-->
Biên dịch chỉ thực sự có lời khi chương trình chạy nhiều hơn $n^*$ bước và tiêu tốn đáng kể thời gian ở các chuỗi bị giới hạn bởi băng thông hoặc ở chi phí khởi chạy từ máy chủ. Hãy luôn ghi nhớ ba lưu ý thực tiễn sau:

<!--en:37625f26-->
* **Rẽ nhánh theo giá trị tensor:** Ghi nhật ký giá trị mất mát vô hướng, kiểm tra `if loss < 0.1:` hoặc truy xuất chỉ số phụ thuộc dữ liệu (`x[x > 0]`) đều gây ra điểm ngắt đồ thị hoặc lỗi biên dịch. Hãy đưa các thao tác đọc về máy chủ ra ngoài hàm đã biên dịch và diễn đạt các nhánh rẽ trong đồ thị bằng `where` / `select` hoặc `cond`.

<!--en:d85daa43-->
* **Kích thước thay đổi:** Độ dài chuỗi biến thiên hoặc minibatch cuối cùng bị ngắn trong một epoch có thể kích hoạt việc biên dịch lại liên tục. Hãy bỏ qua hoặc đệm minibatch cuối cùng, đồng thời gom khung kích thước cho các chuỗi có độ dài thay đổi.

<!--en:797b1e6a-->
* **Gỡ lỗi:** Các kernel đã biên dịch không thực thi theo từng dòng lệnh Python. Hãy kiểm chứng và gỡ lỗi ở chế độ thực thi tức thì trước, sau đó mới biên dịch.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:df5d929c-->
Thực thi tức thì chạy từng phép toán một, phải trả độ trễ điều phối từ máy chủ $h$ cho mỗi kernel và một chuyến khứ hồi DRAM cho mỗi phép toán theo từng phần tử. Kỹ thuật truy vết thu giữ đồ thị tính toán trên các phần tử giữ chỗ ký hiệu trước khi thực thi; các nhánh rẽ phụ thuộc dữ liệu phải được viết lại bằng toán tử chọn/điều kiện nếu không muốn chịu điểm ngắt đồ thị, và mọi thay đổi về kích thước đều kích hoạt biên dịch lại trừ khi các chiều được biểu diễn ký hiệu. Hợp nhất phép toán gộp các chuỗi phép toán theo từng phần tử cùng các phép thu gọn theo hàng trên chip vào một kernel duy nhất – cắt giảm lưu lượng bộ nhớ và thời gian chạy của `gelu_ish` xuống chín lần – trong khi phát lại đồ thị CUDA loại bỏ chi phí khởi chạy từng kernel từ máy chủ cho các mô hình và kích thước batch nhỏ.

<!--en:2294243a-->
## Bài tập

<!--en:762f77d9-->
1. [code] **Các nhánh rẽ phụ thuộc giá trị.** Hàm `f` trong :numref:`subsec_comp-capture` làm ngắt đồ thị ngay tại câu lệnh `if` của nó.
    1. Hãy biên dịch `f` với `fullgraph=True` và đọc thông báo lỗi. Hãy viết lại nhánh rẽ bằng `torch.cond`, kiểm chứng qua `torch._dynamo.explain` rằng nó thu giữ đúng một đồ thị duy nhất, rồi so sánh `torch.cond` với `torch.where`.
    1. Hãy đo thời gian của bản gốc đã biên dịch và bản dùng `torch.where` đã biên dịch bằng `d2l.Benchmark` trên đầu vào 8 phần tử và trên đầu vào kích thước $4000 \times 4000$, rồi giải thích sự khác biệt ở từng kích thước.
    1. Hãy mô tả một cặp nhánh rẽ mà tại đó `torch.where` (vốn định giá cả hai nhánh) tốn kém hơn cả việc chấp nhận một điểm ngắt đồ thị.

<!--en:0a7fd4f0-->
2. [code] **Thay đổi kích thước.** `torch.compile` đặt điều kiện canh trên kích thước đầu vào và biên dịch lại mỗi khi điều kiện canh không thỏa mãn (:numref:`subsec_comp-capture`).
    1. Hãy biên dịch `torch.tanh(x) * 2 + 1` với `recording_backend` rồi gọi hàm trên các vector có độ dài $8, 16, 32, \ldots, 8192$. Hãy đếm số lần biên dịch và kiểm tra lý do bằng `torch._logging.set_logs(recompiles=True)`.
    1. Hãy lặp lại thí nghiệm với `dynamic=False` và với `torch._dynamo.mark_dynamic(x, 0)` trước lời gọi đầu tiên. Có bao nhiêu lần biên dịch xảy ra trong mỗi trường hợp, và khi nào thì nên ưu tiên dùng `mark_dynamic`?

<!--en:a478c077-->
1. [code] **Các nhánh rẽ phụ thuộc giá trị.** Kỹ thuật truy vết thay thế các giá trị đối số bằng những phần tử giữ chỗ ký hiệu (:numref:`subsec_comp-capture`).
    1. Hãy viết lại nhánh rẽ của `f` bằng `jnp.where` và bằng `jax.lax.cond`, rồi kiểm tra cả hai biểu diễn jaxpr qua `jax.make_jaxpr`. Mỗi phiên bản thực thi những phép toán nào tại thời điểm chạy?
    1. Hãy áp dụng `jax.vmap` lên phiên bản dùng `jax.lax.cond` trên một batch các vector và kiểm tra jaxpr thu được. Phép điều kiện đã biến đổi thành gì và vì sao?
    1. Hãy biên dịch JIT một hàm rẽ nhánh theo điều kiện `x.shape[0] > 4` rồi gọi nó trên các vector có độ dài 3, 5 và 6. Vì sao lời gọi thành công, và hàm phải truy vết tất cả bao nhiêu lần?

<!--en:7fb6b456-->
2. [code] **Thay đổi kích thước.** Một hàm biên dịch bằng JIT chuyên biệt hóa theo kích thước đối số của nó (:numref:`subsec_comp-capture`).
    1. Hãy biên dịch JIT một hàm trả về `jnp.tanh(x).mean()` đồng thời tăng một biến đếm Python trong lúc truy vết. Hãy gọi hàm trên các vector có độ dài 100, 200 và 300 (mỗi độ dài gọi ba lần), rồi so sánh thời gian của lần gọi đầu tiên với các lần gọi lấy từ bộ nhớ đệm.
    1. Hãy đệm mọi đầu vào lên độ dài 512 và truyền kèm mặt nạ hoặc độ dài thực để chỉ một lần truy vết duy nhất vẫn tính ra giá trị trung bình chưa đệm chính xác cho cả ba độ dài.
    1. Hãy so sánh việc truyền độ dài dưới dạng một mảng được truy vết với việc đánh dấu nó bằng `static_argnums`.

<!--en:e7515bd3-->
3. [code] **Hợp nhất phía sau phép nhân ma trận.** ● Biên dịch giữ nguyên phép nhân ma trận lớn nhưng hợp nhất chuỗi phép toán theo từng phần tử ngay sau nó. Xét `gelu_ish(a @ a)` cho ma trận bf16 `a` kích thước $n \times n$ trên một GPU có hiệu năng đỉnh $P$, băng thông $\beta$ và điểm gờ $I^* = P/\beta$. Hãy mô hình hóa phép nhân ma trận là bị giới hạn bởi tính toán ($2n^3/P$ giây) còn chuỗi kích hoạt là bị giới hạn bởi băng thông ($m = 18$ mảng gồm $n^2$ phần tử kích thước $b = 2$ byte ở chế độ tức thì so với 2 mảng khi đã hợp nhất).
    1. Hãy suy ra cận tăng tốc $S(n)$ của thực thi biên dịch so với thực thi tức thì theo $n, m, b, I^*$, tính giá trị của nó trên RTX 4090 ($I^* \approx 164$) tại $n = 1024, 4096, 16384$, và tìm giá trị $n$ sao cho $S(n) = 1.1$.
    1. Hãy đo thời gian chạy tức thì và thời gian đã biên dịch của `gelu_ish(a @ a)` với $n = 256, 512, \ldots, 8192$, vẽ đồ thị hệ số tăng tốc đo được đối chiếu với $S(n)$ và giải thích những chỗ hai đường lệch nhau.

<!--en:54b376df-->
4. **Hợp nhất một phép thu gọn.** ● Phép softmax theo từng hàng ổn định số học trên ma trận fp32 kích thước $R \times d$ có thể viết thành năm phép toán tức thì: tìm cực đại hàng, trừ đi cực đại, lấy hàm mũ, tính tổng hàng và chia chuẩn hóa.
    1. Hãy đếm số lượt đọc và ghi DRAM (chỉ giữ các số hạng tỷ lệ với $Rd$) của năm kernel tức thì so với một kernel hợp nhất duy nhất giữ từng hàng trong SRAM, từ đó nêu hệ số tăng tốc khi bị giới hạn bởi băng thông.
    1. Khi một hàng vượt quá sức chứa SRAM, hãy tìm số lượt duyệt tối thiểu cho một kernel hợp nhất tính giá trị cực đại và tổng ở hai lượt tách rời so với phép thu gọn trực tuyến một lượt duy trì $m_j = \max(m_{j-1}, x_j)$ và $s_j = s_{j-1} e^{m_{j-1} - m_j} + e^{x_j - m_j}$. Hãy kiểm chứng rằng $s_d = \sum_{j=1}^d e^{x_j - m_d}$.

<!--en:1472d075-->
5. [code] **Biên dịch bộ tối ưu.** ● Hãy viết lại bước huấn luyện của :numref:`subsec_comp-wholestep` sử dụng `torch.optim.Adam` (`zero_grad`, `backward`, `step`).
    1. Hãy kiểm tra bước huấn luyện bằng `torch._dynamo.explain`: nó thu giữ bao nhiêu đồ thị và bị ngắt ở đâu?
    1. Hãy đếm số lượng tối thiểu các mảng có cùng kích thước tham số mà một bước cập nhật SGD đọc và ghi so với một bước cập nhật Adam (:numref:`sec_adam`), đo thời gian bước chạy tức thì và đã biên dịch cho cả hai bộ tối ưu, rồi giải thích vì sao biên dịch bước cập nhật lại mang lại lợi ích lớn hơn cho một bên so với bên kia.

<!--en:8e057904-->
5. [code] **Hằng số tại thời điểm truy vết.** Thân hàm Python của một hàm biên dịch JIT chỉ chạy trong lúc truy vết (:numref:`subsec_comp-capture`).
    1. Hãy biên dịch JIT một hàm trả về `x + np.random.randn()`, gọi nó hai lần, kiểm tra jaxpr và giải thích hai kết quả đầu ra.
    1. Giả sử một hàm dropout đã biên dịch JIT đọc khóa PRNG từ một biến toàn cục của Python. Hãy giải thích chuyện gì xảy ra qua các bước khi biến toàn cục đó được gán lại, và viết lại hàm để mỗi lời gọi đều rút một mặt nạ mới.

<!--en:56479ab6-->
6. [code] **Điểm giao cắt của chi phí điều phối.** ● Sử dụng chồng mạng 60 tầng trong :numref:`subsec_comp-overhead`, hãy khảo sát xem từ đâu thì phát lại kernel không còn tạo khác biệt đáng kể:
    1. Hãy đo thời gian thực thi tức thì và thực thi phát lại cho các độ sâu $L \in [10, 200]$ ở độ rộng 256, khớp đường thẳng $t(L) = c + sL$ và so sánh hệ số góc giữa hai chế độ.
    1. Hãy dự đoán từ phương trình $\max(\textrm{FLOPs}/P, \textrm{bytes}/\beta) = h$ độ rộng mà tại đó phép nhân ma trận của một tầng có thời gian thực thi ngang bằng thời gian khởi chạy. Sau đó hãy đo thời gian chạy tức thì và phát lại ở độ sâu 60 cho các độ rộng từ 64 đến 4096, rồi đối chiếu độ rộng giao cắt thực nghiệm với dự đoán của bạn.
    1. Hãy đo vết chồng mạng ở chế độ tức thì bằng `d2l.kernel_times` và `d2l.show_profile`, rồi so sánh tỷ phần thời gian thiết bị bận rộn cùng thời gian thực mỗi lần khởi chạy với kết quả đo vết của bản đã biên dịch.

<!--en:6c738e4b-->
[Thảo luận](https://d2l.discourse.group/t/36789)

<!--en:291b8372-->
Trình biên dịch, hợp nhất toán tử và thu giữ đồ thị<br>**thu giữ đồ thị và truy vết · rẽ nhánh theo giá trị và kích thước động · hợp nhất toán tử · biên dịch toàn bước · đồ thị CUDA**

<!--en:95a244b6-->
::: {.slide title="Vì sao hàm kích hoạt tám phép toán di chuyển gấp 9× lượng byte cần thiết"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:51b17eea-->
- **Các chuyến khứ hồi DRAM dư thừa:** Ở chế độ tức thì, chuỗi 8 phép toán `gelu_ish(x)` khởi chạy 8 kernel riêng lẻ đọc 10 mảng và ghi 8 mảng ($18 \times 61\text{ MiB} = 1.07\text{ GiB}$ so với mức tối thiểu $122\text{ MiB}$).

<!--en:325b12e9-->
- **Điều phối từ máy chủ cho từng kernel:** Trên các tensor nhỏ, Python phải trả độ trễ khởi chạy $h$ ($10\text{--}100\,\mu\text{s}$) cho từng kernel trong số 8 kernel đó.

<!--en:978513f3-->
- **Lời giải từ trình biên dịch:** Hợp nhất toán tử giữ các giá trị trung gian trong thanh ghi (giảm $9\times$ lưu lượng DRAM) và phát lại đồ thị CUDA gộp việc điều phối từ máy chủ về chỉ 1 lời gọi.

<!--en:e4292703-->
::: {.slide title="Autograd tức thì so với thu giữ đồ thị trước khi thực thi"}

<!--en:efcc5bd7-->
[Đồ thị tính toán]{.kicker}

<!--en:759545f6-->
- **Vì sao autograd tức thì đến quá muộn:** Chế độ tức thì dựng băng truyền ngược một cách linh hoạt *trong lúc* chạy lượt truyền xuôi – khi cuộn băng hình thành thì mọi phép toán truyền xuôi đều đã trả độ trễ khởi chạy $h$ và đẩy đầu ra xuống DRAM của GPU.

<!--en:7cf22f1d-->
- **Thu giữ đồ thị trước khi chạy:** Để hợp nhất `add` vào `relu` hoặc lập lịch tái sử dụng bộ nhớ, trình biên dịch phải thu giữ đồ thị tính toán xuôi và ngược *trước khi* thực thi các kernel.

<!--en:f7a1941e-->
::: {.slide title="Truy vết ký hiệu và đường ống biên dịch" only="pytorch"}

<!--en:97d34cad-->
[Truy vết trên phần tử giữ chỗ]{.kicker}

<!--en:edbaa7ac-->
- **Cách truy vết hoạt động:** Ở lời gọi đầu tiên, framework thực thi hàm Python bằng các **phần tử giữ chỗ** ký hiệu mang `shape` và `dtype` nhưng không có giá trị số, ghi nhận mọi phép toán tensor nguyên thủy vào đồ thị đồng thời trải phẳng các vòng lặp Python tĩnh.

<!--en:06427ed4-->
- **Hạ cấp và lưu đệm (`torch.compile`):** TorchDynamo chặn mã byte, AOTAutograd truy vết lượt truyền ngược và Inductor sinh ra các kernel Triton/C++ hợp nhất có điều kiện canh kiểm tra kích thước/kiểu dữ liệu.

<!--en:1629898a-->
::: {.slide title="Truy vết ký hiệu và đường ống biên dịch" only="jax"}

<!--en:97d34cad-2-->
[Truy vết trên phần tử giữ chỗ]{.kicker}

<!--en:edbaa7ac-2-->
- **Cách truy vết hoạt động:** Ở lời gọi đầu tiên, framework thực thi hàm Python bằng các **phần tử giữ chỗ** ký hiệu mang `shape` và `dtype` nhưng không có giá trị số, ghi nhận mọi phép toán tensor nguyên thủy vào đồ thị đồng thời trải phẳng các vòng lặp Python tĩnh.

<!--en:813d698d-->
- **Hạ cấp và lưu đệm (`jax.jit`):** `jax.jit` truy vết ra một `jaxpr` có định kiểu, sau đó XLA hạ cấp thành các kernel GPU hợp nhất được lưu đệm theo kích thước và kiểu dữ liệu đầu vào.

<!--en:2aaed29f-->
::: {.slide title="Ba cách bộ truy vết xử lý nhánh rẽ phụ thuộc dữ liệu" only="pytorch"}

<!--en:e9cfaa0d-->
[Luồng điều khiển]{.kicker}

<!--en:e2c608a3-->
- **1. Đóng băng (`torch.jit.trace`):** Chỉ ghi nhận nhánh mà một đầu vào ví dụ đi qua: nhanh, nhưng **âm thầm sai** khi đầu vào mới rẽ sang nhánh kia.

<!--en:099f78fb-->
- **2. Từ chối (`fullgraph=True`):** Phát sinh lỗi lúc truy vết và yêu cầu dùng các phép nguyên thủy đồ thị (`torch.where` hoặc `torch.cond`) bên trong một chương trình hợp nhất duy nhất.

<!--en:3e503c19-->
- **3. Quay lui (mặc định của `torch.compile`):** Chèn một **điểm ngắt đồ thị**, đồng bộ hóa GPU với Python để định giá lệnh `if` trước khi khởi chạy đồ thị 2.

<!--en:95539374-->
::: {.slide title="Ba cách bộ truy vết xử lý nhánh rẽ phụ thuộc dữ liệu" only="jax"}

<!--en:e9cfaa0d-2-->
[Luồng điều khiển]{.kicker}

<!--en:f0340d49-->
- **1. Đóng băng:** Chỉ ghi nhận nhánh mà một đầu vào ví dụ đi qua: nhanh, nhưng **âm thầm sai** khi đầu vào mới rẽ sang nhánh kia.

<!--en:aa74b647-->
- **2. Từ chối (`jax.jit`):** Phát sinh lỗi lúc truy vết và yêu cầu dùng các phép nguyên thủy đồ thị (`jnp.where`/`lax.select` hoặc `lax.cond`) bên trong một chương trình hợp nhất duy nhất.

<!--en:b94bcc63-->
- **3. Quay lui:** Chèn một **điểm ngắt đồ thị**, đồng bộ hóa GPU với Python để định giá lệnh `if` trước khi khởi chạy đồ thị 2.

<!--en:45eb0d3f-->
::: {.slide title="Điểm ngắt đồ thị so với torch.where trong torch.compile" only="pytorch" layout="tall-output"}

<!--en:30d41c86-->
[Rẽ nhánh theo giá trị trong PyTorch]{.kicker}

<!--en:43f98baa-->
Kiểm tra một hàm có lệnh rẽ nhánh phụ thuộc dữ liệu `if x.sum() > 0:` qua `torch._dynamo.explain` cho thấy cách TorchDynamo tách chương trình quanh nhánh rẽ:

<!--en:341b715a-->
- **Hai đồ thị, một điểm ngắt:** Đồ thị 1 tính `x * 2` và giá trị logic vô hướng `x.sum() > 0`; Python chờ thiết bị để đọc giá trị logic đó rồi điều phối đồ thị 2 (`x + 1` hoặc `x - 1`).

<!--en:893703c4-->
- **Viết lại thành một đồ thị:** Thay `if` bằng `torch.where(x.sum() > 0, x + 1, x - 1)` (hoặc `torch.cond`) giúp loại bỏ rào chắn đồng bộ máy chủ và thu giữ trọn một đồ thị duy nhất (`fullgraph=True`).

<!--en:1bd2b4f7-->
::: {.slide title="TracerBoolConversionError so với lax.select trong jax.jit" only="jax"}

<!--en:98a6e086-->
[Rẽ nhánh theo giá trị trong JAX]{.kicker}

<!--en:9d846b3c-->
Trong JAX, cố gắng chuyển một mảng logic đang truy vết `x.sum() > 0` sang kiểu `bool` của Python bên trong `jax.jit` sẽ lập tức phát sinh `TracerBoolConversionError`:

<!--en:e91d572f-->
- **`jax.lax.select` (hoặc `jnp.where`):** Định giá cả hai nhánh theo từng phần tử gọn nhẹ bên trong một `jaxpr` duy nhất và chọn đầu ra ngay trên thiết bị mà không cần đồng bộ với máy chủ.

<!--en:75921dac-->
- **`jax.lax.cond`:** Biên dịch một toán tử nguyên thủy điều kiện thực thụ khi chỉ nhánh được chọn mới nên thực thi (ví dụ để bỏ qua một phép tính đắt đỏ).

<!--en:bf151a78-->
::: {.slide title="Điều kiện canh kích thước và chiều ký hiệu trong Dynamo" only="pytorch"}

<!--en:38a5ae77-->
[Kích thước động]{.kicker}

<!--en:e01a3cba-->
Vì các kernel đã biên dịch chuyên biệt hóa kích thước ô lát và cận vòng lặp theo kích thước tensor, việc thay đổi độ dài đầu vào sẽ làm trượt điều kiện canh và kích hoạt biên dịch lại:

<!--en:1d1ebe6a-->
- **Tự động khái quát hóa ký hiệu:** Dynamo biên dịch một lần cho $n = 8$, tái sử dụng kernel lưu đệm ở lời gọi $n = 8$ thứ hai, và khi gặp $n = 16$ thì biên dịch lại với chiều số nguyên ký hiệu (kiểu `SymInt` mang tên `s77`) xử lý được luôn $n = 32$ mà không cần biên dịch thêm.

<!--en:c7d6ada6-->
::: {.slide title="Chuyên biệt hóa kích thước tĩnh và lưu đệm trong jax.jit" only="jax"}

<!--en:8b31df1d-->
[Kích thước tĩnh]{.kicker}

<!--en:5cbdc3cf-->
`jax.jit` lưu đệm các tệp thực thi XLA đã biên dịch theo khóa là `shape` và `dtype` tĩnh chính xác của mọi đối số:

<!--en:e59c6465-->
- **Hiệu ứng lề chỉ chạy trong lúc truy vết:** Lệnh `print` của Python chỉ thực thi ở lời gọi đầu tiên ứng với mỗi độ dài phân biệt ($8, 16, 32$), còn lời gọi thứ hai ở độ dài $8$ khớp thẳng vào bộ nhớ đệm đã biên dịch mà không chạy lại Python.

<!--en:122ef6af-->
::: {.slide title="Xử lý các chuỗi có độ dài không đều mà không phải biên dịch lại"}

<!--en:a8f5cb57-->
[Gom khung kích thước và đệm]{.kicker}

<!--en:2ca990ea-->
- **Độ dài lởm chởm chưa đệm ($100, 128, 75$):** Mỗi độ dài chuỗi mới lại kích hoạt một quãng dừng biên dịch kéo dài nhiều giây, làm trì trệ vòng lặp huấn luyện.

<!--en:c941a3ce-->
- **Gom khung theo lũy thừa của hai / bội số của 64:** Đệm các độ dài $100$ và $75$ bằng token có mặt nạ lên khung $128$ giúp chỉ phải biên dịch và lưu đệm **đúng 1 kernel**.

<!--en:17435d92-->
- **Các batch lẻ cuối epoch:** Luôn truyền `drop_last=True` (hoặc đệm cho batch cuối cùng) khi biên dịch với kích thước tĩnh hoặc khi phát lại đồ thị CUDA.

<!--en:8e7c1fad-->
::: {.slide title="Hợp nhất toán tử loại bỏ các chuyến khứ hồi DRAM ngoài chip"}

<!--en:abb92aa8-->
[Hợp nhất toán tử]{.kicker}

<!--en:df199337-->
- **Giá trị trung gian nằm ngay trong thanh ghi:** Kernel hợp nhất nạp mỗi phần tử $x_i$ từ DRAM một lần, tính cả $8$ phép toán của `gelu_ish` bên trong các thanh ghi trên chip rồi ghi kết quả cuối cùng ra DRAM một lần:
  $$\textrm{Traffic Reduction} \;=\; \frac{\textrm{bytes moved (eager)}}{\textrm{bytes moved (fused)}} \;=\; \frac{(10\textrm{ reads} + 8\textrm{ writes})\, n b}{(1\textrm{ read} + 1\textrm{ write})\, n b} \;=\; 9\times$$

<!--en:ecfacf5c-->
::: {.slide title="Hàm gelu_ish hợp nhất chạy nhanh gấp 9× đúng như dự đoán từ số byte"}

<!--en:6b0b22da-->
[Đo lường hiệu quả hợp nhất]{.kicker}

<!--en:7ec80de5-->
Ngay cả sau khi hợp nhất, `gelu_ish` cũng chỉ thực hiện $\sim 12\text{ FLOPs}$ trên mỗi $8\text{ B}$ ở `float32` ($I \approx 1.5 \ll 82\text{ FLOP/byte}$), nên cả bản tức thì lẫn bản đã biên dịch đều vẫn bị giới hạn bởi băng thông:

<!--en:9a5eef42-->
Hãy luôn kiểm chứng `allclose` trước tiên vì hợp nhất của trình biên dịch có thể đổi thứ tự các phép cộng dấu phẩy động. Cả hai phiên bản đều truyền dữ liệu ở mức $0.6\text{--}0.9\text{ TB/s}$, và kernel biên dịch chạy **nhanh hơn $8\text{--}11\times$**, khớp với tỷ số đếm byte $9\times$.

<!--en:f020f291-->
::: {.slide title="Tác động của hợp nhất hàm kích hoạt bên trong khối GPT 1B"}

<!--en:0f41375a-->
[Hợp nhất FFN trong Transformer]{.kicker}

<!--en:fb020f12-->
- **Độc lập với số lượng token $M$:** Trên $M = 8{,}192$ token ($d = 2048$, chiều ẩn $4d = 8192$), hai phép GEMM của FFN ở `bf16` mất $\sim 3.3\text{ ms}$ tại tốc độ $165\text{ TFLOP/s}$.

<!--en:fbf2ba05-->
- **Kích hoạt tức thì so với hợp nhất:** Chuỗi 8 phép toán `gelu_ish` chưa hợp nhất di chuyển $2.25\text{ GiB}$ ($\sim 2.4\text{ ms}$, bằng **$72\%$ thời gian GEMM**); hợp nhất cắt giảm lưu lượng $9\times$ xuống còn $256\text{ MiB}$ ($\sim 0.27\text{ ms}$, $< 8\%$ thời gian GEMM).

<!--en:b0aecc63-->
::: {.slide title="Những gì trình biên dịch hợp nhất được so với thuật toán kernel chia ô lát thủ công"}

<!--en:6f0bb91f-->
[Phạm vi của hợp nhất]{.kicker}

<!--en:8fcb6ff5-->
- **Được hợp nhất tự động:** Các chuỗi phép toán theo từng phần tử (kích hoạt, cộng phần dư, AdamW) và các phép thu gọn theo hàng nằm gọn trong SRAM (RMSNorm, softmax theo hàng) thu gọn về 1 lần đọc + 1 lần ghi.

<!--en:74389371-->
- **Ủy thác cho GEMM thư viện:** Các phép nhân ma trận đặc ($\mathbf{X}\mathbf{W}$) vốn đã chạy tiệm cận đỉnh $P$ thông qua các ô lát cuBLAS/CUTLASS, có thể tùy chọn hợp nhất thêm phần hậu xử lý cộng hệ số điều chỉnh/kích hoạt.

<!--en:54566e14-->
- **Đòi hỏi thuật toán chia ô lát chuyên biệt:** Muốn tránh ghi ma trận chú ý $T \times T$ ra DRAM thì phải dùng kỹ thuật co giãn lại softmax trực tuyến qua các ô lát K/V của FlashAttention.

<!--en:9b7a3c79-->
::: {.slide title="Hạch toán một bước huấn luyện MLP 4 tầng hoàn chỉnh"}

<!--en:50434989-->
[Dự đoán thời gian toàn bước]{.kicker}

<!--en:f84656f2-->
Xét một bước huấn luyện đầy đủ (truyền xuôi, mất mát MSE, truyền ngược và cập nhật SGD) cho mạng MLP 4 tầng có độ rộng $1024$ dùng kích hoạt `gelu_ish` trên batch $B = 512$ ở `float32` (Tensor Core `tf32`, $P = 82.6\text{ TFLOP/s}$):

<!--en:2211e57e-->
- **Mức sàn tính toán ($0.14\text{ ms}$):** Bốn phép nhân ma trận truyền xuôi và bảy phép truyền ngược (tầng đầu tiên không cần gradient theo đầu vào) thực hiện $11 \times 2 \cdot 512 \cdot 1024^2 \approx 1.18 \times 10^{10}\text{ FLOPs}$, tốn $0.14\text{ ms}$ ở tốc độ $82.6\text{ TFLOP/s}$.

<!--en:7c74e082-->
- **Mức sàn băng thông ($0.10\text{ ms}$):** Luân chuyển $16\text{ MiB}$ tham số và $2\text{ MiB}$ kích hoạt qua $\sim 6$ lượt di chuyển $\sim 96\text{ MiB}$, tốn $0.10\text{ ms}$ ở băng thông $1\text{ TB/s}$ (tổng khối lượng công việc thực tế trên thiết bị là $\sim \mathbf{0.25\text{ ms}}$).

<!--en:0aeeeb76-->
- **Mức sàn khởi chạy tức thì ($> 1.0\text{ ms}$):** Thực thi tức thì điều phối $> 100$ phép toán nhỏ với chi phí $h \ge 10\,\mu\text{s}$ mỗi phép, khiến bước chạy tức thì **bị giới hạn bởi chi phí điều phối** cao gấp $5\text{--}10\times$.

<!--en:330c08a8-->
::: {.slide title="Biên dịch bước huấn luyện: điểm ngắt đồ thị và lệnh khởi chạy" only="pytorch"}

<!--en:8600c8d3-->
[Biên dịch toàn bước]{.kicker}

<!--en:0741e018-->
Áp dụng `torch.compile(train_step)` mặc định lên bước huấn luyện MLP 4 tầng chỉ mang lại mức tăng tốc chưa tới $2\times$ so với thực thi tức thì, vẫn chậm hơn $5\text{--}10\times$ so với mức sàn thiết bị $0.25\text{ ms}$:

<!--en:df1727e7-->
- **Vì sao `torch.compile` mặc định vẫn bị nghẽn điều phối ở đây:** Gọi `torch.autograd.grad` bên trong `train_step` gây ra điểm ngắt đồ thị (`graphs: 2`), và trình bọc Python của Inductor vẫn phát từng kernel đã biên dịch một cách riêng lẻ từ CPU.

<!--en:9d21f68c-->
::: {.slide title="Biên dịch bước huấn luyện thành một chương trình XLA duy nhất" only="jax"}

<!--en:8600c8d3-2-->
[Biên dịch toàn bước]{.kicker}

<!--en:9533b79f-->
Áp dụng `jax.jit(train_step)` thu giữ lượt truyền xuôi, `jax.value_and_grad` và bước cập nhật SGD qua `jax.tree.map` vào một tệp thực thi XLA duy nhất được điều phối chỉ trong một lời gọi:

<!--en:d0322705-->
- **Khớp với ước tính trên giấy $0.25\text{ ms}$:** Bước huấn luyện đã biên dịch chạy trong $\sim 0.25\text{ ms}$ – **nhanh hơn khoảng $100\times$** so với điều phối JAX tức thì chưa qua JIT, hòa vốn chỉ sau vài trăm bước.

<!--en:7a6b5f11-->
::: {.slide title="Số bước hòa vốn biên dịch n*"}

<!--en:1daffbcc-->
[Khấu hao thời gian biên dịch]{.kicker}

<!--en:1e58277c-->
Vì thu giữ đồ thị, tối ưu hóa và sinh mã kernel tiêu tốn khoản thời gian thực trả trước $t_{\textrm{compile}}$ ngay ở bước đầu tiên, biên dịch chỉ bắt đầu có lãi sau $n^*$ bước:

<!--en:38972ab9-->
- **Ví dụ tính cụ thể:** Nếu biên dịch mất $t_{\textrm{compile}} = 30\text{ s}$ và tiết kiệm được $t_{\textrm{eager}} - t_{\textrm{compiled}} = 10\text{ ms/step}$, lần chạy sẽ hòa vốn tại $n^* = 3{,}000\text{ steps}$ – rất nhỏ so với một quá trình huấn luyện $100{,}000$ bước, nhưng lại là lỗ ròng cho một lần đánh giá nhanh $200$ bước.

<!--en:8f28f083-->
- **Bộ nhớ đệm biên dịch bền vững:** Trình biên dịch có thể lưu đệm các tệp nhị phân đã biên dịch xuống đĩa, rút ngắn $t_{\textrm{compile}}$ ở các lần chạy tiến trình về sau từ hàng chục giây xuống chỉ còn một phần nhỏ của giây.

<!--en:38d8e85d-->
::: {.slide title="Khi hợp nhất là chưa đủ: chi phí khởi chạy ở các tầng mỏng"}

<!--en:f9da750b-->
[Chế độ bị giới hạn bởi điều phối]{.kicker}

<!--en:1bd5f11e-->
Hợp nhất toán tử không thể gộp các phép nhân ma trận liên tiếp. Xét mạng 60 tầng gồm các tầng tuyến tính $256 \times 256$ và hàm kích hoạt $\tanh$ trên batch $B = 64$ ($120$ phép toán mỗi lượt truyền xuôi):

<!--en:2a0089e8-->
- **Công việc thiết bị trên mỗi tầng ($\sim 4\text{--}5\,\mu\text{s}$):** Mỗi tầng thực hiện $2 \cdot 64 \cdot 256^2 = 8.4 \times 10^6\text{ FLOPs}$ và di chuyển $384\text{ KiB}$ ($< 0.5\,\mu\text{s}$ theo đường trần roofline, nhưng tốn $\sim 1\text{--}3\,\mu\text{s}$ mỗi kernel cao hơn mức sàn khởi động phần cứng, với $2\text{--}3$ kernel mỗi tầng).

<!--en:2482d0b0-->
- **Chi phí khởi chạy từ máy chủ ($120\,h$):** Khởi chạy lần lượt $120\text{--}180$ kernel từ Python tiêu tốn $\gtrsim 2\text{ ms}$ thời gian máy chủ so với chỉ $\sim 0.3\text{ ms}$ công việc của GPU, khiến GPU nằm nhàn rỗi tới $\sim 85\%$ thời gian.

<!--en:3a052097-->
::: {.slide title="Đồ thị CUDA: ghi một lần, phát lại trong một lệnh khởi chạy từ máy chủ"}

<!--en:5f680546-->
[Phát lại kernel]{.kicker}

<!--en:e0b06ad8-->
- **Giai đoạn thu giữ:** Một lượt chạy khởi động trên luồng riêng ghi lại mọi bộ mô tả kernel, kích thước lưới và con trỏ bộ nhớ GPU chính xác vào một đồ thị tĩnh.

<!--en:857648b6-->
- **Giai đoạn phát lại (`cudaGraphLaunch`):** Chỉ một lời gọi từ CPU trao toàn bộ đồ thị hơn 60 kernel cho bộ lập lịch phần cứng của GPU, xóa bỏ chi phí Python/trình điều khiển $h$ trên từng kernel.

<!--en:fc774bb0-->
- **Giao kèo tĩnh:** Kích thước và địa chỉ bộ đệm đều được đóng cứng – không cho phép kích thước động hay rào chắn đồng bộ máy chủ (`item()`, `print`) bên trong đồ thị.

<!--en:c400a1d0-->
::: {.slide title="Phát lại đồ thị CUDA tăng tốc chồng mạng 60 tầng lên 7×" only="pytorch"}

<!--en:cdf86c15-->
[Đo lường hiệu quả phát lại]{.kicker}

<!--en:5ddde116-->
So sánh `eager`, `torch.compile` mặc định (`fused`) và `torch.compile(..., mode='reduce-overhead')` (`replayed`) trên chồng mạng 60 tầng giúp tách bạch hiệu quả hợp nhất khỏi phát lại lệnh khởi chạy:

<!--en:432b7d5a-->
`torch.compile` mặc định chỉ giữ GPU bận trong $\sim 15\%$ thời gian lời gọi vì Python vẫn khởi chạy từng kernel cuBLAS và Triton của mỗi tầng một cách tuần tự; `mode='reduce-overhead'` phát lại toàn bộ kernel chỉ trong một lần khởi chạy, cắt giảm thời gian gọi **$7\times$** xuống sát mức $\sim 0.3\text{ ms}$ thời gian bận thực sự của thiết bị.

<!--en:770dd06d-->
::: {.slide title="Bộ đệm lệnh XLA tăng tốc chồng mạng 60 tầng lên 30×" only="jax"}

<!--en:cdf86c15-2-->
[Đo lường hiệu quả phát lại]{.kicker}

<!--en:df320349-->
Trong JAX, `jax.jit` hợp nhất trực tiếp mỗi hàm $\tanh$ vào kernel nhân ma trận kế tiếp và phát lại chuỗi đã biên dịch thông qua bộ đệm lệnh XLA (đồ thị CUDA):

<!--en:48aed660-->
Một lời gọi Python duy nhất điều phối toàn bộ 60 tầng trong $0.25\text{ ms}$ ($\sim 2\,\mu\text{s}$ mỗi phép toán, giữ GPU bận tới $95\%$ thời gian lời gọi), **nhanh hơn khoảng $30\times$** so với điều phối tức thì theo từng tầng.

<!--en:ab0b7e60-->
::: {.slide title="Phát lại bước huấn luyện MLP dưới 1 mili-giây" only="pytorch"}

<!--en:8d056c00-->
[Phát lại bước huấn luyện]{.kicker}

<!--en:a4acdd5a-->
Áp dụng `mode='reduce-overhead'` cho bước huấn luyện MLP 4 tầng ghi lại các đồ thị CUDA cho đồ thị truyền xuôi/truyền ngược và đồ thị cập nhật, cắt giảm thời gian mỗi bước xuống dưới một mili-giây:

<!--en:3bf48f5a-->
- **Khoảng chênh lệch còn lại:** GPU bận đúng $0.25\text{ ms}$ như dự đoán, còn khoảng $\sim 0.5\text{ ms}$ dư ra nằm ở Python tại điểm ngắt đồ thị `autograd.grad` nối giữa hai đồ thị được phát lại.

<!--en:467c6b09-->
::: {.slide title="Khi nào không nên biên dịch: các dạng thất bại thực tiễn"}

<!--en:aa8e1c30-->
[Cạm bẫy thực tiễn]{.kicker}

<!--en:b933f104-->
Trước khi biên dịch một mô hình hay bước huấn luyện, hãy kiểm tra bốn dạng thất bại thực tiễn sau:

<!--en:572685f2-->
- **Lần chạy quá ngắn ($N_{\textrm{steps}} < n^*$):** Nếu kịch bản chỉ chạy vài chục batch đánh giá, thời gian biên dịch $t_{\textrm{compile}}$ sẽ lớn hơn tổng thời gian thực thi tiết kiệm được.

<!--en:d63c5674-->
- **Kích thước biến đổi liên tục qua từng bước:** Gọi hàm đã biên dịch trên một chuỗi dài thêm $1$ token ở mỗi bước sẽ kích hoạt biên dịch lại liên tục trừ khi được đệm vào các khung kích thước cố định.

<!--en:f94069f3-->
- **Đọc dữ liệu về máy chủ và ghi nhật ký ngay trong đồ thị:** Gọi `print(loss)` hoặc `if loss.item() < 0.1:` bên trong bước đã biên dịch sẽ buộc ngắt đồ thị hoặc gây lỗi truy vết; hãy giữ việc ghi nhật ký ở bên ngoài hàm bước đã biên dịch.

<!--en:1f035f14-->
- **Gỡ lỗi theo từng dòng lệnh:** Vết ngăn xếp và điểm dừng bên trong các kernel hợp nhất không ánh xạ từng dòng một với mã Python; hãy luôn gỡ lỗi tính đúng đắn số học ở chế độ tức thì trước.

<!--en:3add741d-->
::: {.slide title="Kiểm tra khái niệm: tăng tốc nhờ hợp nhất, phát lại và đệm"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:39d9d799-->
Hãy kiểm tra mức độ hiểu bài qua ba tình huống thiết kế trình biên dịch sau:

<!--en:f0114d27-->
1. Phép softmax theo từng hàng trên ma trận `float32` kích thước $R \times d$ chạy ở chế độ tức thì dưới dạng $5$ kernel: `m = max(x)` (1 lần đọc), `y = x - m` (1 lần đọc, 1 lần ghi), `e = exp(y)` (1 lần đọc, 1 lần ghi), `s = sum(e)` (1 lần đọc), `p = e / s` (1 lần đọc, 1 lần ghi). Giả sử mỗi hàng nằm vừa trong SRAM trên chip, hệ số tăng tốc theo lưu lượng bộ nhớ khi hợp nhất softmax vào 1 kernel là bao nhiêu?

<!--en:75bb7db9-->
2. Một bước khởi chạy $400$ kernel nhỏ với thời gian điều phối từ máy chủ là $h = 8\,\mu\text{s}$ mỗi kernel, trong khi tổng thời gian thực thi kernel trên GPU là $1.5\text{ ms}$. Chế độ giới hạn nào đang chi phối, và mức tăng tốc tối đa thu được từ phát lại đồ thị CUDA là bao nhiêu?

<!--en:975ef343-->
3. Một bước đơn lẻ chỉ gồm đúng một phép nhân ma trận `bfloat16` kích thước $8192 \times 8192$. Biên dịch bước này sẽ giúp tăng tốc bao nhiêu lần?

<!--en:557b98b6-->
**Đáp án:**

<!--en:e0349d1b-->
1. **Tăng tốc $\mathbf{4\times}$:** 5 kernel tức thì thực hiện $5\text{ reads} + 3\text{ writes} = 8 Rd$ lượt truyền (bỏ qua các vô hướng theo hàng cỡ $O(R)$); một phép thu gọn hợp nhất duy nhất trên SRAM chỉ thực hiện $1\text{ read} + 1\text{ write} = 2 Rd$ lượt truyền ($8/2 = 4\times$).

<!--en:51d80e70-->
2. **Bị giới hạn bởi chi phí điều phối:** Điều phối từ máy chủ mất $400 \times 8\,\mu\text{s} = 3.2\text{ ms} > 1.5\text{ ms}$. Phát lại đồ thị CUDA gộp điều phối máy chủ về một lần khởi chạy, rút ngắn thời gian bước từ $3.2\text{ ms} \to 1.5\text{ ms}$ (**tăng tốc $\approx 2.1\times$**).

<!--en:659f4fa9-->
3. **$1.0\times$ (không tăng tốc):** Phép GEMM kích thước $8192^2$ vốn đã bị giới hạn bởi tính toán ở sát ngưỡng $165\text{ TFLOP/s}$ bên trong một kernel cuBLAS duy nhất; không có lượt truyền theo từng phần tử nào để hợp nhất và cũng không có khoảng trống khởi chạy nào để che giấu.

<!--en:f4457fb8-->
::: {.slide title="Tóm tắt: thu giữ đồ thị, hợp nhất toán tử và phát lại" only="pytorch"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:563b900a-->
| Cơ chế trình biên dịch | Chế độ mục tiêu | Cách thức hoạt động | Điểm chuẩn cụ thể trong chương |

<!--en:8263733d-->
| **Truy vết ký hiệu** | Điều kiện tiên quyết | Chạy Python một lần trên các phần tử giữ chỗ kích thước/kiểu dữ liệu (`TorchDynamo`) | Thu giữ vòng lặp tĩnh; nhánh rẽ theo giá trị cần `torch.where` hoặc `torch.cond` |

<!--en:59a0788b-->
| **Chuyên biệt hóa kích thước** | Điều kiện tiên quyết | Chuyên biệt hóa kích thước ô lát theo kích thước đầu vào (điều kiện canh `SymInt`) | Chuỗi có độ dài lởm chởm cần được đệm/gom khung để tránh biên dịch lại |

<!--en:7daea1cf-->
| **Hợp nhất toán tử** | **Giới hạn băng thông** | Gộp các chuỗi theo từng phần tử và thu gọn hàng trên SRAM về 1 lần đọc + 1 lần ghi DRAM | Lưu lượng chuỗi 8 phép toán `gelu_ish` giảm từ $18 \to 2$ mảng (**tăng tốc $9\times$**) |

<!--en:dc4b89d7-->
| **Phát lại đồ thị CUDA** | **Giới hạn điều phối** | Ghi lại bộ mô tả khởi chạy kernel và con trỏ; phát lại tất cả trong 1 lời gọi máy chủ | Chồng mạng 60 tầng độ rộng 256 tăng tốc **$7\times$** |

<!--en:b65fbe32-->
| **Bước hòa vốn $n^*$** | Kiểm tra chi phí | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | Khấu hao chi phí biên dịch nhiều giây qua $> 10^3$ bước huấn luyện |

<!--en:6cd48167-->
::: {.slide title="Tóm tắt: thu giữ đồ thị, hợp nhất toán tử và phát lại" only="jax"}

<!--en:c5a222f8-2-->
[Các ý chính]{.kicker}

<!--en:563b900a-2-->
| Cơ chế trình biên dịch | Chế độ mục tiêu | Cách thức hoạt động | Điểm chuẩn cụ thể trong chương |

<!--en:b929d424-->
| **Truy vết ký hiệu** | Điều kiện tiên quyết | Chạy Python một lần trên các phần tử giữ chỗ kích thước/kiểu dữ liệu (`jaxpr`) | Thu giữ vòng lặp tĩnh; nhánh rẽ theo giá trị cần `lax.select` hoặc `lax.cond` |

<!--en:1d31f496-->
| **Chuyên biệt hóa kích thước** | Điều kiện tiên quyết | Chuyên biệt hóa kích thước ô lát theo kích thước đầu vào (bộ đệm kích thước tĩnh) | Chuỗi có độ dài lởm chởm cần được đệm/gom khung để tránh biên dịch lại |

<!--en:7daea1cf-2-->
| **Hợp nhất toán tử** | **Giới hạn băng thông** | Gộp các chuỗi theo từng phần tử và thu gọn hàng trên SRAM về 1 lần đọc + 1 lần ghi DRAM | Lưu lượng chuỗi 8 phép toán `gelu_ish` giảm từ $18 \to 2$ mảng (**tăng tốc $9\times$**) |

<!--en:d373e0ed-->
| **Phát lại đồ thị CUDA** | **Giới hạn điều phối** | Ghi lại bộ mô tả khởi chạy kernel và con trỏ; phát lại tất cả trong 1 lời gọi máy chủ | Chồng mạng 60 tầng độ rộng 256 tăng tốc **$30\times$** |

<!--en:b65fbe32-2-->
| **Bước hòa vốn $n^*$** | Kiểm tra chi phí | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | Khấu hao chi phí biên dịch nhiều giây qua $> 10^3$ bước huấn luyện |
