<!--en:89775820-->
# Hiệu năng tính toán

<!--en:549c6289-->
Cho đến nay, chúng ta vẫn huấn luyện mọi mô hình bằng cách viết mạng, khởi chạy vòng lặp huấn luyện rồi chờ đợi, coi thời gian mỗi bước và bộ nhớ là điều có sẵn. Cách làm đó không còn hiệu quả khi một lần chạy kéo dài hàng ngày, mô hình không vừa bộ nhớ card, hoặc gắn thêm GPU thứ hai lại làm quá trình huấn luyện chậm hơn. Xét mô hình GPT ở :numref:`sec_gpt`, được nhân đôi độ rộng để giao thêm việc cho GPU. Lấy khối lượng phép tính số học của một bước huấn luyện chia cho tốc độ đỉnh của GPU sẽ cho thời gian ngắn nhất mà bước đó có thể đạt được, thế nhưng thời gian đo thực tế lại dài gấp nhiều lần. Phần thời gian còn lại đã đi đâu?

<!--en:9065c484-->
Các nhà kiến trúc máy tính đã gặp câu hỏi này từ rất lâu trước khi học sâu xuất hiện. Đến thập niên 1990, tốc độ bộ xử lý đã vượt xa bộ nhớ tới mức nhiều chương trình dành phần lớn thời gian chỉ để chờ dữ liệu. Năm 2009, Williams, Waterman và Patterson đúc kết hệ quả này trong *mô hình roofline* :cite:`Williams.Waterman.Patterson.2009`: một chương trình không thể chạy nhanh hơn mức các khối số học cho phép, và cũng không thể nhanh hơn tốc độ bộ nhớ cấp phát số byte mà nó cần. Khi điều khiển GPU từ Python, xuất hiện thêm giới hạn thứ ba là chi phí máy chủ khi phát lệnh cho từng phép toán. Yếu tố nào trong ba giới hạn này kìm hãm một bước huấn luyện sẽ quyết định thay đổi nào giúp tăng tốc bước đó. Góc nhìn này giải thích những lựa chọn ở các chương trước, chẳng hạn dùng minibatch lớn và số 16-bit (:numref:`sec_numerics`), đồng thời đưa ra một phương pháp rõ ràng: đếm số phép tính và số byte của một bước, dự đoán thời gian chạy, đo thực nghiệm rồi giải thích sự chênh lệch.

<!--en:c6fc2e2b-->
Toàn bộ chương đặt nền tảng trên :numref:`sec_perf_model`, nơi giới thiệu *cường độ số học* (arithmetic intensity), tức số FLOP mà một phép toán thực hiện trên mỗi byte di chuyển, và đưa phương pháp trên vào thực hành. Phần cứng (:numref:`sec_hardware`) giải thích tốc độ tính toán đỉnh và băng thông đến từ đâu. Biên dịch (:numref:`sec_compilation`) cùng các kỹ thuật bộ nhớ ở :numref:`sec_memory_precision` là những công cụ trên một GPU mà người làm thực tế sử dụng hằng ngày. Ba mục tiếp theo bổ sung thêm nhiều GPU: song song dữ liệu từ những nguyên lý đầu tiên (:numref:`sec_multi_gpu`) và trong thực tế (:numref:`sec_multi_gpu_concise`), tiếp nối bằng kỹ thuật phân mảnh trọng số, gradient và trạng thái bộ tối ưu qua các card (:numref:`sec_sharding`) để huấn luyện được những mô hình lớn hơn bộ nhớ của bất kỳ GPU đơn lẻ nào. Cuối cùng, nghiên cứu điển hình (:numref:`sec_fast_transformer`) quay lại mô hình GPT nêu trên với một và bốn GPU, giải trình chi tiết thời gian từng bước tính bằng mili-giây.

<!--en:db7377ea-->
Chương này giả định bạn đã biết đo thời gian mã GPU và đọc mức bộ nhớ đỉnh (:numref:`sec_use_gpu`), nắm được bf16 và tf32 (:numref:`sec_numerics`), cũng như đã làm quen với GPT và bộ nhớ đệm KV của nó (:numref:`sec_gpt`, :numref:`sec_kv-cache`). Mọi số đo đều lấy từ một máy chủ gắn bốn card RTX 4090, chạy PyTorch 2.11 và JAX 0.12. Trên máy của bạn, thời gian cụ thể sẽ khác đi; nhưng số lượng FLOP và số byte thì không đổi, cũng như phương pháp biến chúng thành dự đoán vẫn giữ nguyên.

<!--en:d3fc9c8f-->
Hiệu năng tính toán: mô hình roofline, phần cứng, trình biên dịch và mở rộng đa GPU<br>**cường độ số học · giới hạn roofline và phát lệnh · bộ nhớ và độ chính xác · hợp nhất toán tử và đồ thị CUDA · phép toán tập thể và FSDP**

<!--en:9cfc653f-->
::: {.slide title="Bốn nút cổ chai chi phối thời gian huấn luyện và dung lượng"}

<!--en:acc8203e-->
[Bài toán trung tâm]{.kicker}

<!--en:83f99cd3-->
- **Tính toán ($P$) so với băng thông ($\beta$):** Các phép GEMM `bf16` cỡ $8192^2$ lớn làm bão hòa Tensor Core ở gần $165\text{ TFLOP/s}$, trong khi phép cộng theo từng phần tử ($I = 0.25$) chững lại ở $0.25\text{ TFLOP/s}$.

<!--en:c1bba8c6-->
- **Điều phối từ máy chủ ($h$):** Khởi chạy các kernel chế độ tức thì từ Python tốn $10\text{--}100\,\mu\text{s}$ mỗi phép toán, khiến GPU bị bỏ không giữa các lời gọi cỡ micro-giây.

<!--en:98072254-->
- **Dung lượng bộ nhớ ($C$):** Một mô hình GPT 1B dùng Adam `fp32` tiêu tốn $16N \approx 15.1\text{ GiB}$ trên card $24\text{ GiB}$ trước cả khi lưu kích hoạt của một token nào.

<!--en:d4347d14-->
::: {.slide title="Mô hình thời gian ba ngưỡng sàn và điểm gờ roofline"}

<!--en:fdea0be7-->
[Mô hình giải tích thống nhất]{.kicker}

<!--en:37d5a07f-->
- **Cường độ số học ($I = \textrm{FLOPs}/\textrm{bytes}$):** Đếm số phép toán thực hiện trên mỗi byte di chuyển giữa DRAM ngoài chip và thanh ghi/SRAM trên chip.

<!--en:f13f4db5-->
- **Điểm gờ ($I^* = P/\beta$):** Nơi trần băng thông $I\beta$ gặp trần tính toán $P$ ($I^* \approx 164\text{ FLOP/B}$ ở `bf16` trên RTX 4090; $\sim 295$ trên H100).

<!--en:81da9a50-->
- **Mở rộng đa GPU:** Phân tán qua $k$ GPU cộng thêm độ trễ tập thể và thời gian truyền $\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$.

<!--en:f822e7b2-->
::: {.slide title="Năm hằng số phần cứng đặc trưng cho máy chủ đo kiểm" only="pytorch"}

<!--en:58ad8689-->
[Máy tham chiếu]{.kicker}

<!--en:64333825-->
- **Tính toán và băng thông ($P, \beta, I^*$):** Bốn card RTX 4090 dung lượng $24\text{ GiB}$ cung cấp $P = 165.2\text{ TFLOP/s}$ (`bf16`) và băng thông DRAM $\beta = 1.01\text{ TB/s}$ ($I^* \approx 164\text{ FLOP/B}$).

<!--en:aa13136d-->
- **Khởi chạy từ máy chủ ($h$):** Phát lệnh một phép toán đơn lẻ tốn $\sim 13\,\mu\text{s}$.

<!--en:c64da95f-->
- **Liên kết liên GPU ($\beta_{\textrm{link}}$):** Các phép allreduce qua PCIe 4.0 trung chuyển ở bộ nhớ máy chủ chạy ở băng thông bus $\sim 2.4\text{ GB/s}$ ($0.42\text{ ns/B}$).

<!--en:07e28794-->
::: {.slide title="Năm hằng số phần cứng đặc trưng cho máy chủ đo kiểm" only="jax"}

<!--en:58ad8689-2-->
[Máy tham chiếu]{.kicker}

<!--en:64333825-2-->
- **Tính toán và băng thông ($P, \beta, I^*$):** Bốn card RTX 4090 dung lượng $24\text{ GiB}$ cung cấp $P = 165.2\text{ TFLOP/s}$ (`bf16`) và băng thông DRAM $\beta = 1.01\text{ TB/s}$ ($I^* \approx 164\text{ FLOP/B}$).

<!--en:8931d8c6-->
- **Khởi chạy từ máy chủ ($h$):** Phát lệnh một phép toán đơn lẻ chưa biên dịch JIT tốn $50\text{--}100\,\mu\text{s}$.

<!--en:c64da95f-2-->
- **Liên kết liên GPU ($\beta_{\textrm{link}}$):** Các phép allreduce qua PCIe 4.0 trung chuyển ở bộ nhớ máy chủ chạy ở băng thông bus $\sim 2.4\text{ GB/s}$ ($0.42\text{ ns/B}$).

<!--en:84b25b7f-->
::: {.slide title="Lộ trình kiến trúc của §{num:chap_performance}"}

<!--en:ddfd1d8f-->
[Cấu trúc chương]{.kicker}

<!--en:044ce76f-->
- **§{sec_perf_model}–§{num:sec_hardware} Roofline và phần cứng:** Cường độ số học, đo thời gian có đồng bộ, phân cấp bộ nhớ, SM, Tensor Core và bất biến quét $20\text{ ms}$.

<!--en:c521751c-->
- **§{sec_compilation}–§{num:sec_memory_precision} Trình biên dịch và bộ nhớ:** Truy vết ký hiệu, hợp nhất toán tử ($9\times$), đồ thị CUDA, trạng thái Adam $16N$, `bf16`, tái tính toán kích hoạt và tích lũy gradient.

<!--en:cfd0074a-->
- **§{sec_multi_gpu}–§{num:sec_fast_transformer} Đa GPU và nghiên cứu điển hình:** Allreduce dạng vòng, gom bucket trong DDP, phân mảnh ZeRO/FSDP và tăng tốc GPT từng bước lên $6\times$.

<!--en:83b000ef-->
::: {.slide title="Cách học chương này"}

<!--en:123f19cf-->
[Hướng dẫn học tập]{.kicker}

<!--en:e740867f-->
- **Luôn dự đoán trước khi đo:** Trước khi chạy bất kỳ ô đo kiểm nào, hãy viết ra số FLOP, số byte di chuyển và ngưỡng sàn dự đoán $\max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$. Khi kết quả đo lệch khỏi ước tính trên giấy, sự chênh lệch đó sẽ chỉ ra lượt truyền bộ nhớ chưa đếm, rào chắn ẩn ở máy chủ hoặc tranh chấp SM.

<!--en:51ab4ecd-->
- **Kiểm chứng tương đương số học trước tiên:** Một phép tối ưu âm thầm làm thay đổi gradient, thống kê chuẩn hóa theo batch hoặc mặt nạ nhân quả là lỗi chứ không phải tăng tốc. Mọi mục đều ghép cặp bài đo thời gian với bước kiểm tra gradient một bước (`allclose`) và chốt kiểm tra mất mát tập kiểm định đầu-cuối.

<!--en:6ba34608-->
**Tiếp theo (§{sec_perf_model} Mô hình hiệu năng):** Định nghĩa cường độ số học, xây dựng cận roofline, tránh bẫy đo thời gian bất đồng bộ và đo vết một bước huấn luyện MLP hoàn chỉnh.
