<!--en:9a8660c5-->
# Mô hình hiệu năng

<!--en:dfdf5910-->
Mọi mạng mà chúng ta đã huấn luyện từ đầu sách đến giờ đều dành phần lớn phép tính số học cho nhân ma trận, và ta vẫn ngầm giả định rằng GPU thực hiện chúng gần tốc độ đỉnh của nó. Giả định đó thường sai. Trên chiếc RTX 4090 dùng để chạy các notebook của cuốn sách này, tích bf16 của hai ma trận cỡ $8192 \times 8192$ đạt sát trong vòng vài phần trăm so với đỉnh phần cứng 165 TFLOP/s, trong khi tích cỡ $256 \times 256$ chưa đạt nổi hai phần trăm mức đỉnh ấy – cùng một phép toán, cùng một con chip, được đo thời gian đúng chuẩn. Một bước huấn luyện là chuỗi nối tiếp nhiều phép toán, trong đó không ít phép toán có kích thước nhỏ. Khi đa số chúng chỉ chạy ở một phần nhỏ tốc độ đỉnh, đổi sang GPU nhanh hơn hay gắn thêm card thứ hai cũng chẳng thay đổi được bao nhiêu, bởi thời gian trôi đi trong lúc chờ đợi chứ không phải lúc tính toán.

<!--en:9e3c7216-->
Mọi phép toán trên GPU đều bị giới hạn bởi một trong ba tài nguyên: các khối số học, băng thông bộ nhớ tiếp dữ liệu cho chúng, hoặc chi phí cố định ở máy chủ khi phát lệnh phép toán từ Python. Hai phép đếm trên giấy (số FLOP mà phép toán thực hiện và số byte mà nó di chuyển) sẽ phân định giữa hai giới hạn đầu tiên. Bổ sung thêm một hằng số đo thực nghiệm là thời gian máy chủ $h$ để phát một lời gọi sẽ giúp ta dự đoán luôn giới hạn thứ ba. Phương pháp xuyên suốt chương này của ta là đếm FLOP và số byte, dự đoán thời gian, đo thực tế rồi giải thích sự chênh lệch.

<!--en:cf8ca2bf-->
Trong PyTorch, ta cũng đặt độ chính xác nhân ma trận float32 thành `'high'` để các tích ma trận fp32 sử dụng Tensor Core tf32:

<!--en:b26d632e-->
JAX mặc định đã chạy các phép nhân ma trận fp32 trên Tensor Core tf32 đối với GPU NVIDIA.

<!--en:621580d5-->
## Cường độ số học và đường trần roofline

<!--en:a07f3c91-->
Trước khi bấm giờ bất cứ thứ gì, chỉ nhìn vào kích thước của một phép toán là ta đã có thể dự đoán tài nguyên nào giới hạn nó. Ta từng dùng ngắn gọn ý tưởng này ở :numref:`subsec_kv-cache-prefill-decode` để giải thích vì sao giai đoạn prefill xử lý token nhanh hơn hẳn giai đoạn giải mã tự hồi quy; tại đây ta sẽ phát triển đầy đủ mô hình đó.

<!--en:88ee42f5-->
### Đếm FLOP và số byte

<!--en:19d328b3-->
Mọi phép toán tensor đều đặt hai yêu cầu lên GPU: thực hiện số học, đếm bằng *phép toán dấu phẩy động* (FLOP, mỗi phép cộng hoặc phép nhân tính là một FLOP), và di chuyển các byte giữa bộ nhớ chính của GPU với các bộ xử lý nằm trên chip.

<!--en:789d5633-->
GPU có ngân sách riêng cho từng yêu cầu. Bộ nhớ chính của RTX 4090 cung cấp tối đa $\beta = 1.008 \times 10^{12}$ byte/s (khoảng 1 TB/s). Tốc độ số học đỉnh $P$ của nó phụ thuộc vào định dạng số và khối thực thi: nhân ma trận bf16 trên Tensor Core đạt $P = 165 \times 10^{12}$ FLOP/s, trong khi nhân ma trận tf32 và số học fp32 thông dụng chạy ở một nửa tốc độ đó (82.6 TFLOP/s) tại xung nhịp tăng cường danh định 2.52 GHz. Xung nhịp danh định chỉ là con số chuẩn: thực tế mỗi card chạy nhanh hoặc chậm hơn vài phần trăm tùy nhiệt độ và công suất tiêu thụ. Vì vậy, ta coi mọi tốc độ đo được nằm trong khoảng 5% quanh $P$ về cả hai phía là đã chạm trần.

<!--en:1c5e19c2-->
Ngân sách nào cạn trước phụ thuộc vào tỷ số giữa chúng, gọi là *cường độ số học*

<!--en:538f18c6-->
Xét tích ma trận $\mathbf{X}\mathbf{W}$ với $\mathbf{X} \in \mathbb{R}^{B \times D}$ và $\mathbf{W} \in \mathbb{R}^{D \times F}$, tức một tầng tuyến tính áp dụng lên batch gồm $B$ hàng. Phép tính này thực hiện $2BDF$ FLOP (mỗi số hạng tích trong gồm một phép nhân và một phép cộng), và trong trường hợp tốt nhất chỉ đọc $\mathbf{X}$ cùng $\mathbf{W}$ đúng một lần rồi ghi đầu ra một lần ($BD + DF + BF$ con số). Với $b$ byte cho mỗi con số, cường độ của nó là

<!--en:cd9c9bfe-->
Biểu thức ở giữa cho thấy giá trị nhỏ nhất trong $(B, D, F)$ chi phối cường độ số học. Khi kích thước batch $B$ nhỏ hơn nhiều so với kích thước tầng, cường độ tăng tuyến tính theo $B$ vì mỗi trọng số nạp từ bộ nhớ lên được tái sử dụng qua cả $B$ hàng.

<!--en:227bf092-->
Với mô hình GPT 1 tỷ tham số có độ rộng $D = F = 2048$ ở bf16 ($b = 2$), một minibatch huấn luyện gồm 8 chuỗi dài 1024 token có $B = 8192$ hàng, cho $I \approx 910$ FLOP/byte theo :eqref:`eq_matmul_intensity` (bị giới hạn bởi độ rộng $D$). Khi sinh tự hồi quy một chuỗi đơn lẻ, $B = 1$ và $I \approx 1$ FLOP/byte. Cùng một tầng mạng nhưng cường độ trải rộng gần ba bậc độ lớn giữa lúc huấn luyện và lúc giải mã. Ở tận cùng phía dưới là phép toán theo từng phần tử như $y_i = x_i + 1$, chỉ thực hiện 1 FLOP trên mỗi $2b$ byte di chuyển ($I = 0.25$ FLOP/byte ở bf16), bất kể kích thước tensor lớn đến đâu.

<!--en:acd2838d-->
### Mô hình roofline

<!--en:d862bfcd-->
*Mô hình roofline* :cite:`Williams.Waterman.Patterson.2009` biến cường độ số học thành một cận trên của thông lượng: một phép toán không thể chạy nhanh hơn trần tính toán $P$ và cũng không thể nhanh hơn tốc độ bộ nhớ cấp dữ liệu $I\beta$:

<!--en:a392fb84-->
Trên hệ trục log–log, cận này gồm một đường băng thông dốc đi lên gặp trần tính toán nằm ngang tại *điểm gờ* (ridge point) $I^* = P/\beta$ (:numref:`fig_roofline`). Phía dưới $I^*$, phép toán *bị giới hạn bởi băng thông*: bộ nhớ không kịp cấp dữ liệu cho các khối số học, nên thực hiện thêm phép tính trên dữ liệu đã nằm sẵn trong chip gần như không tốn thêm thời gian. Phía trên $I^*$, phép toán *bị giới hạn bởi tính toán*: các khối số học đã bão hòa, nên giảm số byte di chuyển cũng không làm nó chạy nhanh hơn. Xuyên suốt chương này, $\beta$ ký hiệu băng thông bộ nhớ chính (DRAM); các toán hạng đủ nhỏ để nằm gọn trong bộ nhớ đệm L2 72 MB trên chip có thể vượt qua đường trần này.

<!--en:71c501f1-->
![Đường trần roofline của RTX 4090. Thông lượng đạt được không vượt quá giá trị nhỏ hơn giữa trần tính toán $P$ và tích của cường độ số học với băng thông bộ nhớ $\beta$. Các điểm đánh dấu ba ví dụ trong bài: $x + 1$ ở bf16, một tầng tuyến tính độ rộng 2048 áp dụng cho một token, và cùng tầng đó áp dụng cho minibatch gồm 8192 token. Điểm gờ nằm gần mức 164 FLOP/byte.](../img/mdl-perf-roofline.svg)

<!--en:eab7f042-->
### Điểm gờ

<!--en:e9c96704-->
Đối với các phép Tensor Core bf16 trên RTX 4090, điểm gờ là $I^* = 165.2 / 1.008 \approx 164$ FLOP/byte; với phép nhân tf32 ($P = 82.6$ TFLOP/s), điểm gờ là $I^* \approx 82$ FLOP/byte. Các GPU trung tâm dữ liệu hiện đại còn có điểm gờ cao hơn nữa (khoảng 280–300 FLOP/byte) bởi tốc độ FLOP/s của Tensor Core đã tăng nhanh hơn băng thông HBM. Chỉ những phép nhân ma trận lớn mới vượt qua nổi các ngưỡng này; phép toán theo từng phần tử, chuẩn hóa và giải mã từng token đều nằm sâu bên dưới điểm gờ.

<!--en:e0804497-->
Với phép nhân hai ma trận vuông bf16 ($B = D = F = n$), ta có $I = n / 3$, nên mô hình roofline dự đoán mọi tích với $n \gtrsim 500$ đều bị giới hạn bởi tính toán. Muốn kiểm định dự đoán đó, ta cần đo thời gian GPU thật chuẩn xác.

<!--en:dda822cb-->
## Đo thời gian mã GPU

<!--en:20176669-->
Vì cơ chế phát lệnh GPU là bất đồng bộ (:numref:`subsec_async_dispatch`), Python chỉ đẩy các kernel vào hàng đợi rồi đi tiếp ngay lập tức. Đọc đồng hồ thực bọc quanh một lời gọi kernel mà không đồng bộ hóa thực chất chỉ đo thời gian Python xếp công việc vào hàng đợi, chứ không phải thời gian GPU thực thi công việc đó. Phép đo chuẩn xác phải làm nóng thiết bị, đồng bộ hóa trước khi bấm và dừng đồng hồ, rồi lấy trung bình qua nhiều lần lặp như `d2l.Benchmark` thực hiện.

<!--en:a16bb7f5-->
### Điểm đồng bộ hóa

<!--en:47308057-->
Python chỉ dừng chờ GPU khi nó yêu cầu một giá trị đang nằm trên thiết bị: ép tensor về số vô hướng Python hoặc mảng NumPy, in giá trị ra màn hình, rẽ nhánh theo nó (`if loss < 0.1:`), hoặc chạy phép toán có kích thước đầu ra phụ thuộc vào giá trị dữ liệu trong tensor (chẳng hạn tạo mặt nạ logic `x[x > 0]`).

<!--en:92032801-->
Nếu máy chủ mất thời gian $h$ để phát lệnh một bước và GPU mất $t_\textrm{dev}$ để thực thi, vòng lặp không đồng bộ hóa sẽ chồng lấp việc phát lệnh của máy chủ với quá trình chạy của thiết bị, trong khi đọc một số vô hướng ở mỗi bước sẽ tuần tự hóa hai việc này và cộng thêm độ trễ khứ hồi thiết bị–máy chủ $\sigma$:

<!--en:725cdca6-->
Ta so sánh hai vòng lặp 1000 bước cùng nhân một ma trận cỡ $1024 \times 1024$ với chính nó và cộng dồn tổng trên GPU: một vòng lặp ép tổng tích lũy sang `float` của Python ở mỗi bước, còn vòng lặp kia chỉ đọc kết quả một lần duy nhất ở cuối.

<!--en:4a1949db-->
Khi không đọc mỗi bước, ba lời gọi trong một bước mất khoảng 40 µs thời gian phát lệnh từ máy chủ (dài hơn khoảng 26 µs tính toán tf32 trên thiết bị), nên GPU chạy nối đuôi ngay sau máy chủ. Đọc `float(s)` ở mỗi bước buộc máy chủ và thiết bị phải thay phiên chờ nhau, làm vòng lặp chậm đi ~1.6×.

<!--en:27de2bbf-->
Khi không đọc mỗi bước, mỗi lời gọi đã biên dịch JIT mất khoảng 0.1 ms thời gian phát lệnh từ máy chủ. Đọc `float(s)` ở mỗi bước cộng thêm chuyến khứ hồi thiết bị–máy chủ $\sigma$ vào mọi vòng lặp, khiến vòng lặp chậm đi hơn ba lần.

<!--en:dcc891cf-->
Vì thế, các vòng lặp huấn luyện nên cộng dồn chỉ số đánh giá ngay trên thiết bị và chỉ đọc chúng về tại các mốc ghi nhật ký.

<!--en:e3edefcc-->
### Hàm phụ trợ đo kiểm

<!--en:78984368-->
Từ đây về sau, ta đo thời gian các phép toán bằng `d2l.Benchmark`, hàm sẽ chạy các lượt làm nóng trước để hấp thụ chi phí biên dịch và nạp kernel, sau đó bấm giờ `repeats` lời gọi nằm giữa hai rào chắn đồng bộ thiết bị. Để kiểm tra bước đầu, tích bf16 cỡ $4096 \times 4096$ có cường độ $I \approx 1365$ FLOP/byte, cao hơn hẳn điểm gờ, nên mô hình roofline dự đoán thời gian chạy là $2 \cdot 4096^3 / P \approx 0.83$ ms.

<!--en:2ac18b01-->
Thời gian đo thực tế nằm trong khoảng 10% quanh mức dự đoán 0.83 ms.

<!--en:6423eb8e-->
## Ba chế độ vận hành

<!--en:b317d80d-->
Thời gian thực tế của một chương trình GPU chia thành các kernel bị giới hạn bởi tính toán, các kernel bị giới hạn bởi băng thông và những khoảng trống nhàn rỗi khi thiết bị ngồi chờ máy chủ :cite:`He.2022`. Ba thí nghiệm dưới đây tách riêng từng chế độ.

<!--en:8bfe044d-->
### Trần băng thông và trần tính toán

<!--en:9a4cd0d8-->
Trước tiên, ta nhân ma trận kích hoạt gồm $B$ hàng với ma trận trọng số bf16 cỡ $d \times d$ với $d = 16{,}384$ (512 MiB). Theo :eqref:`eq_matmul_intensity`, cường độ của phép nhân xấp xỉ bằng $B$, cắt qua điểm gờ ở gần $B = 164$. Dưới điểm gờ, mỗi lời gọi đều phải tải trọn 512 MiB trọng số (khoảng 0.53 ms ở băng thông 1.008 TB/s) bất kể $B$ bằng bao nhiêu; trên điểm gờ, $2Bd^2$ FLOP sẽ quyết định thời gian chạy, tăng tuyến tính theo $B$ (0.83 ms tại $B = 256$, 3.32 ms tại $B = 1024$).

<!--en:a912d1a0-->
Chỉ một ma trận trọng số đã chạm tới cả hai đường trần: từ $B = 1$ đến $B = 128$, thời gian giữ phẳng quanh mức 0.6 ms dù lượng phép tính tăng gấp $128\times$, rồi từ $B = 256$ trở lên thời gian tăng tuyến tính theo $B$ bám sát trần tính toán. Phục vụ 1024 token cùng lúc thực hiện lượng số học gấp $1{,}024\times$ so với phục vụ một token nhưng mất chưa tới $6\times$ thời gian.

<!--en:8b8c8f75-->
### Phép toán theo từng phần tử

<!--en:9f21b610-->
Tiếp theo, ta ở sâu dưới điểm gờ và thay đổi số phép tính trên mỗi phần tử của một tensor fp32 cỡ $8192 \times 8192$ (256 MiB): cộng, nhân, sin và sigmoid. Mỗi phép toán đều đọc 256 MiB và ghi 256 MiB (tổng cộng 512 MiB, tương ứng 0.53 ms ở 1.008 TB/s).

<!--en:5e2a1a99-->
Cả bốn phép toán đều mất khoảng 0.6 ms, đạt băng thông bộ nhớ hiệu dụng khoảng 0.9 TB/s: vì lưu lượng bộ nhớ ấn định thời gian chạy, các phép tính siêu việt (`sin`, `sigmoid`) không tốn thêm thời gian so với `x + 1`.

<!--en:50f8c537-->
Trong chế độ thực thi tức thì, nối chuỗi nhiều phép toán theo từng phần tử làm nhân bội lưu lượng bộ nhớ này. Xấp xỉ tanh của GELU dưới đây (`gelu_ish`) nối chuỗi 8 phép toán theo từng phần tử. Sáu phép toán một ngôi mỗi phép đọc và ghi một tensor (12 tensor), còn hai phép toán hai ngôi (`x + 0.04 * x**3` và phép nhân cuối với `0.5 * x`) mỗi phép đọc hai tensor và ghi một tensor (6 tensor), tổng cộng di chuyển 18 tensor cỡ 256 MiB – gấp $9\times$ số byte của một phép cộng đơn lẻ.

<!--en:a6250733-->
Đúng như dự đoán, chuỗi chưa hợp nhất chạy lâu gấp $8\times$ đến $9\times$ so với `x + 1`. Kỹ thuật *hợp nhất kernel* (:numref:`sec_compilation`) gộp cả chuỗi thành một kernel duy nhất chỉ đọc `x` một lần và ghi đầu ra một lần.

<!--en:ebaa1b9d-->
### Nhân ma trận qua các kích thước

<!--en:656764b8-->
Liệu phép nhân ma trận vuông bf16 có chạm trần tính toán ngay khi $I = n / 3$ vượt mức 164 ở gần $n = 500$ hay không? Ta hãy quét $n$ từ 256 đến 8192.

<!--en:79ab6795-->
Ta vẽ tốc độ TFLOP/s thực đạt theo cường độ số học $n / 3$ bên cạnh cận roofline :eqref:`eq_roofline`.

<!--en:04a31947-->
In ra độ trễ chính xác mỗi lời gọi `t` (tính bằng micro-giây) và thông lượng `tf` ứng với từng kích thước ma trận `n` sẽ làm lộ rõ ngưỡng sàn thời gian phẳng ở vùng $n$ nhỏ:

<!--en:93d5fcbf-->
Tại $n = 4096$ và $8192$, phép nhân chạy ngay tại trần 165 TFLOP/s trong phạm vi dao động xung nhịp 5%. Thế nhưng ở kích thước nhỏ, các điểm đo lại nằm sâu dưới đường roofline và leo lên với hệ số góc log–log bằng 3 – dấu hiệu đặc trưng của thời gian mỗi lời gọi không đổi trong khi khối lượng tính toán tăng theo $n^3$. Từ $n = 256$ lên $1024$, khối lượng công việc tăng gấp $64\times$ nhưng thời gian mỗi lời gọi thay đổi chưa tới $2\times$.

<!--en:0e0869a9-->
Để biết khoảng thời gian hằng định đó tiêu tốn ở máy chủ hay trên thiết bị, ta bấm giờ phép nhân cỡ $256 \times 256$ song song với `x + 1` cùng kích thước, đồng thời dùng hàm phụ trợ đo vết `d2l.kernel_times` (sẽ xây dựng bên dưới tại :numref:`subsec_perf-profiler`) nhằm đo thời gian bản thân GPU thực sự bận trong mỗi lời gọi.

<!--en:21a340a2-->
Trong cả hai trường hợp, GPU chỉ làm việc vài micro-giây; phần còn lại chính là thời gian phát lệnh từ máy chủ $h$ (Python, framework và trình điều khiển). Với phép nhân ma trận cỡ $256 \times 256$, phần đắt đỏ nhất của phép toán lại chính là dòng mã Python yêu cầu thực hiện nó. Khi các lời gọi được xếp nối đuôi nhau vào hàng đợi, máy chủ và thiết bị chạy chồng lấp nên mỗi lời gọi tốn $\max(h, 2n^3/P)$. Ở $n$ nhỏ, thiết bị làm xong trước khi máy chủ kịp phát lời gọi kế tiếp, đặt chương trình vào chế độ *bị giới hạn bởi chi phí điều phối*. Điểm gãy nơi tính toán vượt lên trên chi phí phát lệnh nằm tại $n \approx (hP/2)^{1/3}$.

<!--en:6286e9f8-->
Với $h \approx 13$ µs, điểm gãy nằm gần $n = 1{,}000$.

<!--en:df6dc6e8-->
Phát lệnh một phép toán đơn lẻ tốn $h \approx 50\text{--}100$ µs (chỉ trả một lần cho toàn bộ bước huấn luyện đã biên dịch JIT), nên điểm gãy nằm gần $n = 1{,}600\text{--}2{,}000$.

<!--en:0d6e17db-->
Kết hợp cả ba ngưỡng sàn cho ta cận dưới thời gian cơ bản của một phép toán được phát lệnh đơn lẻ:

<!--en:91a6772b-->
Với $h = 10$ µs, mọi phép toán có ít hơn $hP \approx 1.6 \times 10^9$ FLOP và di chuyển ít hơn $h\beta \approx 10$ MB đều tốn đúng bằng thời gian khởi chạy nó. Hơn nữa, điểm gãy $n \approx (hP/2)^{1/3}$ tăng theo $P$: GPU càng nhanh càng đòi hỏi các phép toán lớn hơn để không bị rơi vào chế độ giới hạn bởi chi phí điều phối.

<!--en:bd6f952d-->
### Chẩn đoán và cách khắc phục

<!--en:f92155c2-->
Trong một bước huấn luyện hoàn chỉnh, cả ba chế độ pha trộn với nhau, và phần chiếm tỷ trọng áp đảo sẽ đặt tên cho chế độ của bước đó (:numref:`fig_regimes`). :numref:`tab_perf_regimes` tóm tắt triệu chứng cùng giải pháp thông dụng cho từng chế độ.

<!--en:147facc7-->
![Sơ đồ ba chế độ vận hành. Tỷ trọng thời gian của một bước phân bổ giữa các kernel giới hạn tính toán, các kernel giới hạn băng thông và khoảng nghỉ nhàn rỗi sẽ quyết định giải pháp nào phát huy tác dụng; mỗi thanh nêu một cách khắc phục điển hình.](../img/mdl-perf-regimes.svg)

<!--en:1ae3d8f8-->
:Triệu chứng và cách khắc phục thông dụng của ba chế độ vận hành.

<!--en:e3bb30ac-->
| chế độ | triệu chứng | cách khắc phục thông dụng |

<!--en:f7a75e80-->
| giới hạn bởi tính toán | thiết bị luôn bận; cường độ trên điểm gờ; thời gian tăng theo số FLOP | giảm phép tính số học; dùng định dạng có Tensor Core nhanh hơn; tăng số thiết bị |

<!--en:eba49ef1-->
| giới hạn bởi băng thông | thiết bị luôn bận; cường độ dưới điểm gờ; thời gian tăng theo số byte di chuyển | tăng kích thước batch để nâng cường độ các phép nhân; dùng định dạng hẹp hơn; hợp nhất toán tử; tính lại thay vì lưu trữ; dùng thuật toán tái sử dụng dữ liệu ngay trên chip |

<!--en:b7d24a65-->
| giới hạn bởi điều phối | thiết bị nhàn rỗi giữa các kernel; thời gian mỗi lời gọi không phụ thuộc kích thước | tăng kích thước batch để giảm số lời gọi trên mỗi mẫu; thu giữ toàn bộ chương trình rồi phát lại không qua Python |

<!--en:fd55bd6d-->
## Đo vết một bước huấn luyện

<!--en:f0375286-->
*Bộ đo vết* (profiler) ghi lại thời lượng của từng kernel GPU để ta đối chiếu thời gian thiết bị thực sự bận với thời gian đồng hồ thực, đồng thời phân rã thời gian thiết bị theo từng nhóm kernel. Trước khi đo vết, ta hãy dự đoán thời gian một bước SGD của mạng MLP ($4096 \to 4096 \to 4096 \to 10$) trên minibatch gồm 1024 mẫu ở fp32 sử dụng phép nhân ma trận tf32 ($P = 82.6$ TFLOP/s).

<!--en:c6a296af-->
### Dự đoán thời gian bước

<!--en:38133422-->
Mỗi tầng trong hai tầng cỡ $4096 \times 4096$ thực hiện $2 \cdot 1024 \cdot 4096^2 \approx 3.44 \times 10^{10}$ FLOP cho một phép nhân chiều xuôi. Một bước huấn luyện chạy năm phép nhân như vậy (hai chiều xuôi, hai tính gradient trọng số và một tính gradient đầu vào cho tầng ẩn thứ hai). Ở cường độ $I \approx 340$ FLOP/byte (cao hơn điểm gờ tf32 là 82), mỗi phép nhân mất $3.44 \times 10^{10} / (82.6 \times 10^{12}) \approx 0.42$ ms. Bước cập nhật SGD đọc từng trọng số trong 33.6M trọng số fp32 cùng gradient của nó rồi ghi trọng số mới ($12 \times 33.6 \times 10^6 \approx 0.40$ GB), tốn khoảng 0.40 ms ở băng thông 1 TB/s. Bỏ qua tầng cuối rất nhỏ và các hàm ReLU, bước huấn luyện này sẽ mất khoảng

<!--en:4aa48a5d-->
`kernel_times` chạy một hàm `steps` lần dưới bộ đo vết của framework và trả về số mili-giây thiết bị trung bình mỗi lần gọi cho mọi kernel được phát lệnh.

<!--en:670d6498-->
Bộ đo vết của framework cũng có thể xuất tệp vết dòng thời gian để mở xem trực quan tại <https://ui.perfetto.dev>.

<!--en:33c9ecc7-->
`prof.export_chrome_trace` ghi tệp vết của kết quả đo vết trong `kernel_times`.

<!--en:ba509a88-->
`jax.profiler.trace` ghi tệp vết vào thư mục chứa vết của nó.

<!--en:161ec600-->
### Đọc kết quả đo vết

<!--en:35a8955c-->
`show_profile` đối chiếu thời gian thiết bị bận với thời gian bước theo đồng hồ thực, tính tỷ phần dành cho các kernel nhân ma trận và liệt kê những kernel tốn nhiều thời gian nhất.

<!--en:8c644e58-->
Bây giờ ta áp dụng `show_profile` lên số đo thời gian kernel của bước huấn luyện MLP ba tầng (`kernel_times(step)`) và so sánh thời gian thiết bị bận với thời lượng đồng hồ thực đo được `1000 * wall`:

<!--en:46de3966-->
Bước tính đo được nằm trong khoảng 10% quanh mức dự đoán 2.5 ms, với GPU bận gần như trọn cả bước. Các phép nhân ma trận (kernel *gemm*) chiếm hơn ba phần tư thời gian thiết bị.

<!--en:24b833bb-->
Ba dòng `gemm` gộp năm phép nhân ma trận lớn, còn `multi_tensor_apply_kernel` là bước cập nhật SGD gom nhóm chạy đúng mức dự đoán 0.4 ms.

<!--en:39fb1ca7-->
Lưu ý rằng bước cập nhật bộ tối ưu chưa hợp nhất tốn một khoảng thời gian cố định không phụ thuộc kích thước batch: ở batch 128, năm phép nhân ma trận co xuống chỉ còn khoảng 0.07 ms mỗi phép (chúng chuyển sang giới hạn băng thông), khiến riêng bước cập nhật 0.4 ms đã dài hơn cả năm phép nhân cộng lại.

<!--en:844ba5af-->
XLA hợp nhất thẳng bước cập nhật SGD vào các phép nhân tính gradient trọng số (`gemm_fusion_dot`), trừ luôn gradient đã nhân tỷ lệ trước khi ghi trọng số mới ra ngoài, nhờ đó gradient không bao giờ phải đi một vòng khứ hồi riêng ra bộ nhớ.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:61a21e71-->
Một phép toán trên GPU bị chặn dưới bởi $t \gtrsim \max(h,\, \textrm{FLOPs}/P,\, \textrm{bytes}/\beta)$, trong đó $h$ là chi phí phát lệnh từ máy chủ, $P$ là thông lượng số học đỉnh và $\beta$ là băng thông bộ nhớ. Cường độ số học $I = \textrm{FLOPs}/\textrm{bytes}$ đặt hai đại lượng sau lên bàn cân: dưới điểm gờ $I^* = P/\beta$ (khoảng 164 FLOP/byte cho bf16 trên RTX 4090), phép toán bị giới hạn bởi băng thông; trên điểm gờ, phép toán bị giới hạn bởi tính toán. Với một tầng tuyến tính, cường độ tăng theo kích thước batch từ khoảng 1 FLOP/byte khi giải mã đơn token lên hàng trăm FLOP/byte khi huấn luyện. Đo kiểm chuẩn xác đòi hỏi đồng bộ hóa thiết bị bên ngoài vòng lặp cùng các lượt chạy làm nóng (`d2l.Benchmark`), trong khi `d2l.kernel_times` và `d2l.show_profile` giúp kiểm chứng dự đoán trên giấy tới từng kernel.

<!--en:2294243a-->
## Bài tập

<!--en:681f09d4-->
1. **Chiều nhỏ nhất.** Biểu thức chính xác cho cường độ của tích $\mathbf{X}\mathbf{W}$ trong :eqref:`eq_matmul_intensity`, trước khi áp dụng xấp xỉ $B \ll D, F$, đúng với mọi kích thước. Đặt $m = \min(B, D, F)$.
    1. Hãy chứng minh rằng cường độ nằm giữa $2m/(3b)$ và $2m/b$. Từ đó hãy suy ra rằng ở bf16, trên một GPU có điểm gờ 164 FLOP/byte, mọi phép nhân ma trận có một chiều nhỏ hơn 164 đều bị giới hạn bởi băng thông trong mô hình roofline.
    1. Hãy áp dụng cận trên cho ba phép nhân bf16: tầng cuối của mạng MLP ở :numref:`subsec_perf-profiler` ($4096 \to 10$ trên batch gồm 4096 mẫu); điểm chú ý $\mathbf{Q}\mathbf{K}^\top$ của một đầu với $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{T \times 64}$; và phép tích chập cỡ $1 \times 1$ (:numref:`subsec_1x1`) từ 64 sang 64 kênh trên batch gồm 128 ảnh cỡ $32 \times 32$ điểm ảnh. Những chiều nào cần tăng lên để mỗi phép tính trên chạm tới điểm gờ?
    1. Một tầng chú ý đa đầu tính điểm chú ý của toàn bộ các đầu trong một kernel theo batch duy nhất. Gom các đầu theo batch có làm thay đổi cường độ số học của phép tính điểm chú ý không?

<!--en:68357fd0-->
2. [code] **Kích thước batch và điểm gờ.** Xét tích $\mathbf{X}\mathbf{W}$ với $\mathbf{X} \in \mathbb{R}^{B \times 8192}$ và $\mathbf{W} \in \mathbb{R}^{8192 \times 8192}$ ở bf16.
    1. Sử dụng biểu thức chính xác trong :eqref:`eq_matmul_intensity`, hãy tìm kích thước batch mà tại đó phép nhân chạm tới điểm gờ trên GPU của bạn, rồi so sánh với kết quả xấp xỉ khi $B$ nhỏ.
    1. Dựa vào :eqref:`eq_perf-time`, hãy dự đoán thời gian chạy của phép nhân cho $B = 1$ và $B = 64$ chuỗi giải mã đồng thời, đo cả hai bằng `d2l.Benchmark`, và xác định tới kích thước batch bao nhiêu thì việc phục vụ thêm chuỗi hầu như không tốn thêm thời gian mỗi bước.

<!--en:08624ba7-->
3. [code] **Các rào chắn ẩn.** Mỗi dòng mã sau chạy một lần trong mỗi bước của vòng lặp huấn luyện, trong đó `x` và `g` là các tensor trên GPU còn `c` là một số thực dấu phẩy động Python: `x[x > 0].sum()`, `print(x.shape)`, `x.argmax()`, `if g.norm() > c: g *= c / g.norm()` và `x * torch.tensor(0.5, device=x.device)`.
    1. Hãy xác định những dòng nào buộc máy chủ phải dừng chờ thiết bị và giải thích từng trường hợp.
    1. Hãy viết lại mọi dòng gây đồng bộ hóa để vẫn tính ra cùng kết quả mà không tạo rào chắn ở máy chủ.
    1. Hãy kiểm tra đáp án của bạn bằng `torch.cuda.set_sync_debug_mode('warn')`.

<!--en:229fb9ef-->
3. [code] **Các rào chắn ẩn.** Mỗi dòng mã sau chạy một lần trong mỗi bước của vòng lặp huấn luyện, trong đó `x` và `g` là các mảng trên GPU còn `c` là một số thực dấu phẩy động Python: `x[x > 0].sum()`, `print(x.shape)`, `jnp.argmax(x)`, `if jnp.linalg.norm(g) > c: g = g * c / jnp.linalg.norm(g)` và `x * jnp.asarray(0.5)`.
    1. Hãy xác định những dòng nào buộc máy chủ phải dừng chờ thiết bị và giải thích từng trường hợp.
    1. Hãy viết lại mọi dòng gây đồng bộ hóa để vẫn tính ra cùng kết quả mà không tạo rào chắn ở máy chủ.
    1. Hãy kiểm tra đáp án của bạn bên trong khối `with jax.transfer_guard_device_to_host('disallow'):`.

<!--en:a344c0b2-->
4. **Chẩn đoán từ số đo thời gian.** Giả sử `d2l.Benchmark` báo cáo thời gian mỗi lần gọi cho bốn phép toán bf16 trên RTX 4090 ($P = 165$ TFLOP/s, $\beta = 1.008$ TB/s) như sau: Phép toán A nhân hai ma trận cỡ $8192 \times 8192$ mất 7.4 ms; Phép toán B áp dụng softmax theo từng hàng lên ma trận cỡ $8192 \times 8192$ mất 0.30 ms (khoảng 5 FLOP/phần tử, một lần đọc và một lần ghi); Phép toán C nhân hai ma trận cỡ $256 \times 256$ mất 10 µs; Phép toán D nhân hai ma trận cỡ $1536 \times 1536$ mất 0.10 ms.
    1. Với mỗi phép toán, hãy tính cường độ số học cùng tỷ phần của $P$ và $\beta$ mà nó đạt được. Hãy phân loại từng phép toán theo cường độ so với điểm gờ và theo đường trần mà nó tiệm cận. Ở trường hợp nào hai cách phân loại này bất đồng nhau?
    1. Với mỗi phép toán không nằm gần đường trần nào, hãy phân biệt giữa độ trễ phát lệnh máy chủ $h$ và việc không có đủ số ô khối luồng để lấp đầy mọi bộ đa xử lý luồng, đồng thời nêu rõ dòng thời gian trên bộ đo vết sẽ hiển thị gì cho từng trường hợp.

<!--en:cfefce55-->
5. [code] **Mô hình đường ống cho việc phát lệnh.** ● Hãy mô hình hóa một lời gọi GPU bằng ba khoảng thời lượng: thời gian máy chủ xếp hàng đợi $h$, thời gian thực thi trên thiết bị $t_\textrm{dev}$ và độ trễ rào chắn cuối cùng $\sigma$.
    1. Hãy chứng minh rằng $R$ lời gọi xếp hàng nối tiếp nhau kèm một rào chắn ở cuối sẽ tốn thời gian $R \max(h, t_\textrm{dev}) + \min(h, t_\textrm{dev}) + \sigma$. `d2l.Benchmark` sẽ báo cáo giá trị gì khi $t_\textrm{dev} < h$?
    1. Với các vòng lặp ở :numref:`subsec_perf-measuring`, hãy suy ra tỷ số thời gian giữa vòng lặp đọc mỗi bước và vòng lặp chỉ đọc một lần theo $h$, $t_\textrm{dev}$ và $\sigma$.
    1. Hãy chạy cả hai vòng lặp với cạnh ma trận $256, 512, 1024, 2048, 4096$, ước lượng $h$, $\sigma$ cùng $t_\textrm{dev}$, và xác định khi thời gian thiết bị mỗi bước vượt mức nào thì việc đọc một số vô hướng ở mỗi bước chỉ làm tăng chưa tới 10% chi phí.

<!--en:be94d524-->
6. [code] **Các ô và các đợt sóng.** ● Một GPU bao gồm $n_\textrm{SM}$ bộ đa xử lý luồng ($n_\textrm{SM} = 128$ trên RTX 4090). Giả sử một kernel nhân ma trận chia đầu ra cỡ $n \times n$ thành các ô cỡ $128 \times 128$, mỗi SM tính từng ô một ở tốc độ $P / n_\textrm{SM}$, và các ô chạy theo từng đợt sóng tối đa $n_\textrm{SM}$ ô cùng lúc.
    1. Hãy suy ra tỷ phần thông lượng đỉnh mà mô hình này cho phép dưới dạng hàm của $n$ và $n_\textrm{SM}$, rồi đối chiếu với kết quả quét thực nghiệm của bạn ở :numref:`subsec_perf-sweep`.
    1. Hãy dự đoán và đo tỷ phần tốc độ đỉnh tại $n = 2048, 2176, 2304,
       2432, 2560$ (các bội số liên tiếp của 128), đồng thời giải thích những chỗ số đo thực tế rời xa mô hình đợt sóng đơn giản này.
    1. Hãy mô tả hai cách mà một kernel có thể chia phép nhân cỡ $n = 512$ thành nhiều đơn vị công việc hơn để mọi SM đều tham gia tính toán, và nêu chi phí phụ trội mà mỗi cách gây ra.

<!--en:30a6603f-->
[Thảo luận](https://d2l.discourse.group/t/36787)

<!--en:55c4c1bd-->
Mô hình roofline: ba chế độ tính toán, băng thông và chi phí điều phối<br>**cường độ số học · cận roofline · điểm gờ · đo thời gian bất đồng bộ · đo vết kernel**

<!--en:a0f57dd4-->
::: {.slide title="Vì sao phép nhân ma trận lúc đạt 2%, lúc đạt 100% tốc độ đỉnh?"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:45eea63b-->
- **Tích ma trận vuông lớn ($8192 \times 8192$):** Duy trì gần $100\%$ tốc độ đỉnh `bfloat16` $165.2\text{ TFLOP/s}$ của RTX 4090.

<!--en:d376f65f-->
- **Tích ma trận vuông nhỏ ($256 \times 256$):** Đạt **chưa tới $2\%$ tốc độ đỉnh**, tức hiệu suất sử dụng thấp hơn trên $50\times$ ngay trên cùng một phép toán cơ sở.

<!--en:43afe09e-->
- **Ý nghĩa thực tế:** Đổi GPU nhanh hơn hay gắn card thứ hai chỉ có ích khi ta biết rõ **tính toán ($P$)**, **băng thông bộ nhớ ($\beta$)** hay **phát lệnh máy chủ ($h$)** đang thắt nút bước chạy.

<!--en:1a7692d0-->
::: {.slide title="Đếm FLOP, số byte và cường độ số học"}

<!--en:de2b3858-->
[Cường độ số học]{.kicker}

<!--en:38e385eb-->
- **Khoảng cách phần cứng:** Trong lúc chuyển $1\text{ B}$ từ DRAM mất $1/\beta \approx 1\text{ ps}$, Tensor Core có thể thực thi tới $P/\beta \approx 164\text{ FLOPs}$ ngay trong một pico-giây đó.

<!--en:0e1eaa35-->
- **Chuẩn đo theo từng phần tử ($y_i = x_i + 1$):** Thực hiện $1\text{ FLOP}$ mỗi phần tử nhưng phải đọc $2\text{ B}$ và ghi $2\text{ B}$ ở `bf16`, cho $I = 0.25\text{ FLOP/B}$ ở mọi kích thước.

<!--en:20fbc4d8-->
::: {.slide title="Cường độ số học của phép nhân ma trận trong tầng tuyến tính"}

<!--en:d03bbf68-->
[Nhân ma trận]{.kicker}

<!--en:55680adb-->
- **Chiều nhỏ nhất quyết định nút thắt:** Giá trị nhỏ nhất trong số token của batch $B$, độ rộng đầu vào $D$ và độ rộng đầu ra $F$ sẽ giới hạn mức độ tái sử dụng dữ liệu.

<!--en:3e19d291-->
- **Tái sử dụng trọng số theo batch:** Khi $B \ll D, F$, việc nạp $\mathbf{W}$ ($bDF$ byte) chi phối lưu lượng DRAM, và mỗi trọng số được dùng lại qua toàn bộ $B$ hàng của batch.

<!--en:25f52557-->
::: {.slide title="Một tầng GPT trải rộng gấp 1000 lần về cường độ số học"}

<!--en:6644cf3b-->
[Huấn luyện so với giải mã]{.kicker}

<!--en:21d67f0d-->
- **Giải mã đơn token ($B = 1$):** Tải $8.4\text{ MB}$ trọng số chỉ để dùng một lần ($I \approx 1.0\text{ FLOP/B}$, bị giới hạn nặng bởi băng thông).

<!--en:288741ad-->
- **Giải mã theo batch ($B = 64$):** Tái sử dụng trọng số qua $64$ luồng sinh ($I \approx 60\text{ FLOP/B}$), nâng thông lượng lên $\sim 60\times$ với cùng thời gian mỗi bước.

<!--en:607f77ec-->
- **Huấn luyện ($B = 8{,}192$):** Độ rộng tầng $D = 2048$ trở thành chiều nhỏ nhất ($I \approx 910 \gg I^* = 164$), làm bão hòa Tensor Core.

<!--en:55d8f406-->
::: {.slide title="Cận roofline và điểm gờ"}

<!--en:eacee862-->
[Mô hình roofline]{.kicker}

<!--en:119ec426-->
- Một phép toán có cường độ số học $I$ không chạy nhanh hơn tốc độ bộ nhớ cấp toán hạng ($I\beta$) và không nhanh hơn tốc độ khối tính toán thực thi số học ($P$):
  $$\textrm{Throughput} \;\leq\; \min(P,\; I \beta)$$

<!--en:8bb7fee2-->
- **Dưới điểm gờ ($I < I^*$):** Kernel **bị giới hạn bởi băng thông**; các khối số học phải chờ DRAM, nên hợp nhất thêm phép toán lên các thanh ghi đã nạp gần như miễn phí.

<!--en:f3d74edc-->
- **Trên điểm gờ ($I > I^*$):** Kernel **bị giới hạn bởi tính toán**; các khối số học đã bão hòa, chỉ có định dạng số nhanh hơn hoặc giảm số FLOP mới giúp tăng tốc.

<!--en:a5c4d808-->
::: {.slide title="Điểm gờ trên RTX 4090: 164 FLOP/byte ở bf16"}

<!--en:f6875d79-->
[Ngưỡng phần cứng]{.kicker}

<!--en:60d2d297-->
**Điểm gờ** $I^* = P/\beta$ là cường độ số học tối thiểu cần đạt để chạm tới thông lượng tính toán đỉnh:

<!--en:dd156e83-->
- **Các bộ tăng tốc trung tâm dữ liệu còn có điểm gờ cao hơn:** Trên H100 ($P = 989\text{ TFLOP/s}$, $\beta = 3.35\text{ TB/s}$), $I^* \approx 295\text{ FLOP/byte}$ vì tốc độ FLOP/s của Tensor Core tăng nhanh hơn băng thông HBM.

<!--en:7e57fa08-->
- **Nhân ma trận vuông ($B = D = F = n$ ở `bf16`):** Vì $I = \frac{2n^3}{2(3n^2)} = \frac{n}{3}$, mô hình roofline dự đoán phép nhân vuông bắt đầu bị giới hạn bởi tính toán khi $n \gtrsim 3 I^* \approx 500$.

<!--en:5ff51373-->
- **Lưu ý về bộ nhớ đệm:** Ở đây $\beta$ là băng thông DRAM ngoài chip; các toán hạng đủ nhỏ để nằm gọn trong bộ nhớ đệm L2 $72\text{ MB}$ trên đế chip có thể vượt trần băng thông DRAM.

<!--en:bb9e2b45-->
::: {.slide title="Phát lệnh bất đồng bộ và cái bẫy đo thời gian GPU"}

<!--en:1dd824ef-->
[Đo kiểm chuẩn xác]{.kicker}

<!--en:d1b9b025-->
- **Thực thi bất đồng bộ:** Python xếp các bản mô tả kernel vào hàng đợi trình điều khiển GPU rồi chuyển ngay sang câu lệnh Python kế tiếp trong lúc GPU âm thầm làm việc phía sau.

<!--en:3352965d-->
- **Vì sao đồng hồ ngây thơ báo sai:** Bấm và dừng `time.perf_counter()` quanh lời gọi kernel chưa đồng bộ chỉ đo thời gian CPU xếp hàng đợi $h$ ($\sim 10\,\mu\text{s}$) chứ không phải thời gian GPU thực thi $t_{\textrm{dev}}$.

<!--en:fd25c35b-->
::: {.slide title="Rào chắn máy chủ–thiết bị ẩn làm tuần tự hóa quá trình chạy"}

<!--en:c3c23369-->
[Hiểm họa đồng bộ hóa]{.kicker}

<!--en:bbf5afdb-->
Khi Python đòi đọc giá trị tensor đang nằm trên GPU, máy chủ bị chặn lại cho tới khi mọi kernel trong hàng đợi chạy xong, cộng thêm độ trễ truyền thiết bị–máy chủ $\sigma$ và phá hỏng sự chồng lấp giữa máy chủ với thiết bị:

<!--en:d1756fd0-->
**Các rào chắn ẩn trong vòng lặp huấn luyện:** `float(loss)`, `loss.item()`, `print(x)`, rẽ nhánh trên máy chủ `if loss < 0.1:` và kích thước phụ thuộc dữ liệu (`x[x > 0]`). Hãy luôn cộng dồn chỉ số trên GPU và chỉ đồng bộ tại các mốc ghi nhật ký.

<!--en:5e830498-->
::: {.slide title="Đo kiểm đúng chuẩn với bước làm nóng và rào chắn"}

<!--en:40595b68-->
[Kỷ luật đo kiểm]{.kicker}

<!--en:25919570-->
- `d2l.Benchmark` chạy **các vòng lặp làm nóng** trước tiên để hấp thụ chi phí biên dịch JIT, khởi tạo tay cầm cuBLAS và nạp kernel.

<!--en:9ce867ea-->
- Tiếp đó, hàm đặt **rào chắn thiết bị** tường minh ngay trước khi bấm giờ và trước khi dừng giờ qua `repeats` lần gọi.

<!--en:7019f73f-->
- **Kiểm chứng (nhân ma trận `bf16` cỡ $4096 \times 4096$):** Cường độ $I = 4096/3 \approx 1365 \gg 164$, nên roofline dự đoán $2 \cdot 4096^3 / P \approx 0.83\text{ ms}$, khớp số đo thực tế trong khoảng $\sim 10\%$.

<!--en:a49884c2-->
::: {.slide title="Vượt qua điểm gờ: một ma trận chạm tới cả hai đường trần"}

<!--en:d1125891-->
[Trần băng thông so với trần tính toán]{.kicker}

<!--en:3ce085b6-->
Nhân $B$ hàng kích hoạt với ma trận trọng số `bfloat16` cỡ $16384 \times 16384$ ($512\text{ MiB}$) cho cường độ $I \approx B$, cắt qua điểm gờ $I^* = 164$ ở khoảng giữa $B = 128$ và $B = 256$:

<!--en:622ad622-->
Từ $B = 1$ đến $B = 128$, thời gian thực thi giữ phẳng gần $0.6\text{ ms}$ (thời gian tải $512\text{ MiB}$ ở tốc độ $\sim 0.9\text{ TB/s}$) bất chấp lượng phép tính tăng $128\times$; vượt trên $B = 256$, thời gian tăng tuyến tính theo $B$ dọc theo trần tính toán.

<!--en:8ace8f34-->
::: {.slide title="Các kernel theo từng phần tử chạy ngay tại trần băng thông"}

<!--en:1210151a-->
[Chế độ giới hạn băng thông]{.kicker}

<!--en:a878f070-->
Trên ma trận `float32` cỡ $8192 \times 8192$ ($256\text{ MiB}$), các phép toán một ngôi (`x + 1`, `x * 1.5`, `sin(x)`, `sigmoid(x)`) đều đọc $256\text{ MiB}$ và ghi $256\text{ MiB}$ (tổng $512\text{ MiB}$, tức $0.53\text{ ms}$ ở $1.008\text{ TB/s}$):

<!--en:3011fd20-->
- **Phép tính số học gần như miễn phí dưới trần băng thông:** Vì $I \le 1 \ll 82\text{ FLOP/byte}$, các hàm siêu việt (`sin`, `sigmoid`) tốn đúng $\sim 0.6\text{ ms}$ ($\sim 0.9\text{ TB/s}$) y hệt phép cộng đơn giản.

<!--en:752373a8-->
::: {.slide title="Chuỗi phép toán tức thì theo từng phần tử nhân bội lưu lượng bộ nhớ"}

<!--en:fbe7a6e9-->
[Chuỗi chưa gộp]{.kicker}

<!--en:eaeac70e-->
Ở chế độ thực thi tức thì, mỗi phép toán trong xấp xỉ GELU 8 bước `gelu_ish` đều phát lệnh một kernel riêng biệt phải đọc đầu vào từ DRAM và ghi đầu ra ngược về DRAM:

<!--en:c512ce43-->
Sáu phép một ngôi di chuyển $6 \times 2 = 12$ tensor và hai phép hai ngôi di chuyển $2 \times 3 = 6$ tensor ($18$ lượt truyền mảng so với $2$ của `x + 1`), làm chuỗi tức thì **chậm hơn $8\text{--}9\times$** cho tới khi trình biên dịch hợp nhất nó thành một kernel duy nhất (§{sec_compilation}).

<!--en:e07742ae-->
::: {.slide title="Các phép nhân ma trận nhỏ tụt sâu xuống dưới đường roofline"}

<!--en:a570da7c-->
[Quét kích thước]{.kicker}

<!--en:0ca3d57e-->
- Quét các tích vuông `bfloat16` từ $n = 256$ đến $8192$ giúp kiểm tra liệu sự bão hòa tính toán có thực sự bắt đầu ngay tại ngưỡng trên giấy $n \approx 500$ ($I = n/3 = 164$) hay không.

<!--en:da8ed78c-->
- Tại $n = 4096$ và $8192$, thông lượng đo được tiệm cận trần $165\text{ TFLOP/s}$.

<!--en:15b862de-->
- Thế nhưng ở $n$ nhỏ, thông lượng tụt sâu dưới đường roofline và đi lên với **hệ số góc log–log bằng $3$** – dấu hiệu của thời gian mỗi lời gọi không đổi trong khi số FLOP tăng theo $2n^3$.

<!--en:baeee84b-->
::: {.slide title="Độ trễ phát lệnh từ máy chủ áp đảo các phép toán nhỏ"}

<!--en:64caa0c3-->
[Chế độ giới hạn điều phối]{.kicker}

<!--en:9f5664f3-->
So sánh thời gian thực mỗi lời gọi (`d2l.Benchmark`) với thời gian thực thi kernel thực sự trên GPU (`d2l.kernel_times`) cho tensor `bfloat16` cỡ $256 \times 256$ chỉ rõ khoảng thời gian cố định ấy nằm ở đâu:

<!--en:9784eace-->
GPU hoàn tất mỗi phép toán chỉ trong $1\text{--}4\,\mu\text{s}$; phần $10\text{--}100\,\mu\text{s}$ còn lại là **độ trễ phát lệnh máy chủ $h$** (trình thông dịch Python, bộ điều phối framework và khởi chạy trình điều khiển CUDA). Với phép nhân $256 \times 256$, phần đắt nhất chính là dòng lệnh Python gọi nó.

<!--en:bb99d80f-->
::: {.slide title="Cận thời gian ba ngưỡng sàn và điểm gãy giao cắt" only="pytorch"}

<!--en:2fc8e397-->
[Mô hình thời gian thống nhất]{.kicker}

<!--en:67141a66-->
- **Ngưỡng sàn lớn nhất đặt tên cho chế độ:** Giới hạn điều phối ($h$), giới hạn tính toán ($\textrm{FLOPs}/P$) hoặc giới hạn băng thông ($\textrm{bytes}/\beta$).

<!--en:3cab3273-->
- **Điểm gãy điều phối ($n^* \approx (hP/2)^{1/3}$):** Tính toán nhân ma trận vuông vượt qua chi phí khởi chạy máy chủ tại $n^* \approx 1{,}000$ ($h \approx 13\,\mu\text{s}$ mỗi phép toán).

<!--en:12741b2c-->
- **GPU nhanh hơn đòi hỏi ma trận rộng hơn:** Một GPU nhanh gấp $14\times$ sẽ đẩy $n^*$ tăng lên $14^{1/3} \approx 2.4\times$.

<!--en:c08eec94-->
::: {.slide title="Cận thời gian ba ngưỡng sàn và điểm gãy giao cắt" only="jax"}

<!--en:2fc8e397-2-->
[Mô hình thời gian thống nhất]{.kicker}

<!--en:67141a66-2-->
- **Ngưỡng sàn lớn nhất đặt tên cho chế độ:** Giới hạn điều phối ($h$), giới hạn tính toán ($\textrm{FLOPs}/P$) hoặc giới hạn băng thông ($\textrm{bytes}/\beta$).

<!--en:9f5d1c60-->
- **Điểm gãy điều phối ($n^* \approx (hP/2)^{1/3}$):** Tính toán nhân ma trận vuông vượt qua chi phí khởi chạy máy chủ tại $n^* \approx 1{,}800$ khi phát lệnh từng phép toán đơn ($h \approx 70\,\mu\text{s}$).

<!--en:12741b2c-2-->
- **GPU nhanh hơn đòi hỏi ma trận rộng hơn:** Một GPU nhanh gấp $14\times$ sẽ đẩy $n^*$ tăng lên $14^{1/3} \approx 2.4\times$.

<!--en:dbb1d5dd-->
::: {.slide title="Chẩn đoán và khắc phục ba chế độ hiệu năng"}

<!--en:3b07d39f-->
[Chẩn đoán và giải pháp]{.kicker}

<!--en:2e67c36c-->
| Chế độ | Triệu chứng đo vết và thời gian | Giải pháp hệ thống thông dụng |

<!--en:5620b02e-->
| **Giới hạn tính toán** | GPU bận $\approx 100\%$; $I > I^*$; thời gian $\propto \textrm{FLOPs}$ | Giảm độ rộng số (`bf16`/`fp8`), giảm số FLOP, thêm nhiều GPU |

<!--en:c7a9d01d-->
| **Giới hạn băng thông** | GPU bận $\approx 100\%$; $I < I^*$; thời gian $\propto \textrm{bytes}$ | Hợp nhất toán tử, tăng batch $B$, kiểu dữ liệu hẹp hơn, chia ô trên chip |

<!--en:da23afbf-->
| **Giới hạn điều phối** | GPU nhàn rỗi giữa các kernel; thời gian $\approx h$ không đổi theo cỡ | Biên dịch trọn bước tính, phát lại đồ thị CUDA, tăng kích thước batch |

<!--en:62f83cfc-->
::: {.slide title="Dự đoán và đo vết một bước huấn luyện MLP hoàn chỉnh"}

<!--en:3f240642-->
[Kiểm toán bước tính]{.kicker}

<!--en:44f325a6-->
Xét một bước SGD của mạng MLP 3 tầng ($4096 \to 4096 \to 4096 \to 10$) trên batch $B = 1024$ ở `float32` sử dụng Tensor Core `tf32` ($P = 82.6\text{ TFLOP/s}$, $I^* = 82\text{ FLOP/byte}$):

<!--en:5730e2a8-->
- **Dự đoán trên giấy ($2.5\text{ ms}$):** Năm phép nhân ma trận lớn cỡ $1024 \times 4096 \times 4096$ (2 truyền xuôi, 2 gradient trọng số, 1 gradient đầu vào) tại $I \approx 340 > 82$ mất $5 \times \frac{2 \cdot 1024 \cdot 4096^2}{82.6 \times 10^{12}} = 5 \times 0.42 = 2.1\text{ ms}$, cộng thêm $0.40\text{ ms}$ để tải/ghi $12\text{ B} \times 33.6\text{M} = 0.40\text{ GB}$ trong bước cập nhật SGD.

<!--en:967ba346-->
Kết quả đo vết khớp dự đoán $2.5\text{ ms}$ trên giấy trong phạm vi $10\%$: GPU bận gần như $100\%$ thời gian bước, và các kernel `gemm` chiếm $> 75\%$ thời gian thiết bị.

<!--en:d40a784f-->
::: {.slide title="Kiểm tra khái niệm: cận roofline và điểm gãy điều phối"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:ec5c0e37-->
Trên card RTX 4090 (đỉnh `bfloat16` là $P = 165\text{ TFLOP/s}$, băng thông $\beta = 1.0\text{ TB/s}$, điểm gờ $I^* = 164\text{ FLOP/byte}$, khởi chạy máy chủ $h = 10\,\mu\text{s}$), hãy dự đoán ngưỡng sàn chi phối và thời gian tối thiểu cho từng phép toán `bfloat16` sau:

<!--en:3e3c3a62-->
1. Phép cộng theo từng phần tử `x + 1` trên $10^8$ con số (đọc $200\text{ MB}$ + ghi $200\text{ MB}$).

<!--en:2d1090e2-->
2. Áp dụng một tầng tuyến tính cỡ $2048 \times 2048$ ($8.4\text{ MB}$ trọng số) cho một token đơn lẻ ($B = 1$).

<!--en:4d5bd2c6-->
3. Nhân hai ma trận cỡ $4096 \times 4096$ ($1.37 \times 10^{11}\text{ FLOPs}$, tổng lưu lượng $100\text{ MB}$).

<!--en:557b98b6-->
**Đáp án:**

<!--en:53873e0a-->
1. **Giới hạn băng thông ($I = 0.25 < 164$):** Di chuyển $4 \times 10^8\text{ B}$ ở $1.0\text{ TB/s}$ $\to$ **$t \ge 0.40\text{ ms}$** ($\gg h = 10\,\mu\text{s}$).

<!--en:b731650f-->
2. **Giới hạn điều phối ($h > \textrm{bytes}/\beta > \textrm{FLOPs}/P$):** Tải $8.4\text{ MB}$ mất $8.4\,\mu\text{s}$ và tính toán mất $0.05\,\mu\text{s}$, nên chi phí phát lệnh máy chủ $h$ quyết định cận dưới $\to$ **$t \ge 10\,\mu\text{s}$**.

<!--en:fa2e8759-->
3. **Giới hạn tính toán ($I = 1365 > 164$):** $1.37 \times 10^{11}\text{ FLOPs}$ ở tốc độ $165\text{ TFLOP/s}$ $\to$ **$t \ge 0.83\text{ ms}$** (so với sàn bộ nhớ $0.10\text{ ms}$).

<!--en:06869d16-->
::: {.slide title="Tóm tắt: mô hình roofline và ba chế độ vận hành"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:1c7d1f3f-->
| Khái niệm / đại lượng | Công thức / định nghĩa | Giá trị trên RTX 4090 | Vai trò hệ thống trong học sâu |

<!--en:54e5c391-->
| **Cường độ số học ($I$)** | $\textrm{FLOPs} / \textrm{bytes moved}$ | $0.25$ (cộng) đến $> 10^3$ (GEMM) | Phân tách phép toán đói bộ nhớ với phép toán bão hòa số học |

<!--en:68af5e41-->
| **Cường độ nhân ma trận ($\mathbf{X}\mathbf{W}$)** | $\approx 2B/b$ khi $B \ll D, F$ | $\sim 1$ ($B=1$) đến $910$ ($B=8192$) | Giải thích vì sao gom batch giúp tăng tốc các tầng tuyến tính |

<!--en:32ee85ff-->
| **Cận roofline** | $\textrm{Throughput} \le \min(P, I\beta)$ | $P = 165\text{ TF/s}$, $\beta = 1\text{ TB/s}$ | Cận trên của tốc độ FLOP/s đạt được tại cường độ $I$ |

<!--en:ba811457-->
| **Điểm gờ ($I^*$)** | $P / \beta$ | $164\text{ FLOP/B}$ (`bf16`), $82$ (`tf32`) | Cường độ tối thiểu cần có để làm bão hòa Tensor Core |

<!--en:75edda06-->
| **Cận bước ba ngưỡng sàn** | $t \gtrsim \max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$ | $h \approx 13\text{--}100\,\mu\text{s}$ | Chẩn đoán phép toán giới hạn bởi điều phối, tính toán hay băng thông |

<!--en:3c627904-->
| **Quy tắc đồng bộ hóa** | Làm nóng + đặt rào chắn ngoài vòng lặp | `d2l.Benchmark`, `kernel_times` | Tránh tuần tự hóa máy chủ–thiết bị và tránh chỉ đo thời gian xếp hàng đợi |
