<!--en:919572c4-->
# Nghiên cứu điển hình: tối ưu hóa mô hình Transformer

<!--en:10bac504-->
Mỗi mục trong chương này đã cô lập từng nguyên nhân khiến một bước huấn luyện bị chậm cùng thay đổi giúp loại bỏ nó: chi phí điều phối từ máy chủ, lưu lượng bộ nhớ từ các kernel nhỏ, định dạng số quá rộng và ranh giới của một GPU đơn lẻ. Một bước huấn luyện thực tế thường hứng chịu đồng thời nhiều nguyên nhân như vậy, và khi gỡ bỏ một nút thắt thì điểm nghẽn sẽ dịch chuyển sang các phần còn lại. Tại đây, chúng ta lấy một mô hình duy nhất giống như cách người làm thực hành vẫn làm, rồi đặt câu hỏi bước huấn luyện của nó có thể nhanh lên bao nhiêu lần và các thay đổi nên được áp dụng theo trình tự nào.

<!--en:5f655c8f-->
Mô hình được xét là mạng GPT của :numref:`sec_gpt` với độ rộng được nhân đôi lên 512 (19 triệu tham số). Một bước huấn luyện trên 64 cửa sổ dài 128 byte ($8{,}192$ token) thực hiện khoảng $6 \times 1.9 \times 10^{7} \times 8{,}192 \approx 9 \times 10^{11}$ FLOP: hai phép tính trên mỗi tham số và token ở lượt truyền xuôi cùng bốn phép tính ở lượt truyền ngược. Trên một GPU RTX 4090 ($165\text{ TFLOP/s}$ ở bf16), phần tính toán số học thuần túy cần chưa tới $6\text{ ms}$. Thế nhưng một bước fp32 thông thường với AdamW lại tốn khoảng $25\text{ ms}$. Riêng định dạng số đã giải thích khoảng $6\text{ ms}$ trong khoảng cách $19\text{ ms}$ đó (Tensor Core ở chế độ tf32 chạy bằng một nửa tốc độ bf16, nên cần $11\text{ ms}$); khoảng $13\text{ ms}$ còn lại là thời gian mà các Tensor Core chạy dưới công suất đỉnh hoặc nằm nhàn rỗi.

<!--en:372e98c0-->
Chúng ta tuân theo phương pháp của :numref:`sec_perf_model`: đếm, dự đoán, đo đạc và giải thích sự sai khác. Trước mỗi thay đổi, kết quả đo vết của bước trước đó đặt ra cận trên cho mức cải thiện mà thay đổi mới có thể đạt được; sau khi áp dụng, ta đối chiếu với kết quả thực tế. Mỗi thay đổi được đo tích lũy chồng lên các thay đổi đã giữ lại trước đó. Mục này khép lại bằng việc kiểm tra xem bước huấn luyện nhanh nhất có còn huấn luyện đúng mô hình hay không, đồng thời hạch toán xem phần thời gian còn lại đi về đâu.

<!--en:b189bb62-->
## Thiết lập thực nghiệm

<!--en:e48e6dae-->
Mọi thay đổi trong mục này đều được đánh giá bằng cùng một phép đo, vì vậy mô hình, dữ liệu và bài đo chuẩn thông lượng được giữ cố định xuyên suốt.

<!--en:7cd743b6-->
### Mô hình và dữ liệu

<!--en:22c84e42-->
Chúng ta huấn luyện `d2l.GPT` (:numref:`sec_gpt`): sáu khối chuẩn hóa trước với tám đầu chú ý mỗi khối, embedding vị trí quay, RMSNorm, SwiGLU và tầng embedding đầu vào gắn kết trọng số với tầng đầu ra. Dữ liệu là các cửa sổ 128 byte của WikiText-103 được lấy tại các vị trí lệch ngẫu nhiên trên bộ từ vựng 256 byte (`d2l.WikiText103`, :numref:`sec_test_models`).

<!--en:b619a793-->
Ta nhân đôi độ rộng từ 256 lên 512 để các phép nhân ma trận nằm vững trong chế độ bị giới hạn bởi tính toán (:numref:`sec_perf_model`). Nhân ma trận kích hoạt $n \times d$ với ma trận trọng số $d \times d'$ thực hiện $2ndd'$ FLOP và di chuyển $b(nd + dd' + nd')$ byte ($b$ byte mỗi phần tử). Với $n = 8{,}192$ token ở độ rộng $d = 512$, các phép chiếu trong khối đạt $125\text{--}185\text{ FLOP/byte}$ ở tf32 ($b = 4$) và $250\text{--}370\text{ FLOP/byte}$ ở bf16 ($b = 2$), vượt xa điểm gờ của RTX 4090 ($82\text{ FLOP/byte}$ cho tf32 và $164\text{ FLOP/byte}$ cho bf16). Nhờ vậy, chuyển sang định dạng số nhanh hơn sẽ rút ngắn trực tiếp thời gian chạy các phép nhân này. Ở độ rộng 256, chúng nằm vắt ngang điểm gờ (Bài tập :exref:`ex_ft-width`).

<!--en:88dd9141-->
Kho ngữ liệu huấn luyện nặng 270 MB nằm vừa gọn trong bộ nhớ GPU dưới dạng một mảng byte phẳng. Ô mã tiếp theo đặt kho ngữ liệu lên GPU, định nghĩa hàm `windows` để lấy mẫu các minibatch trực tiếp ngay trên thiết bị mà không cần truyền từ máy chủ, rồi khởi tạo mô hình.

<!--en:d3da2a04-->
Ở mức 16 byte trên mỗi tham số (gồm trọng số, gradient và hai mômen của Adam), trạng thái huấn luyện 19M tham số chỉ chiếm $0.3\text{ GiB}$, không cần tích lũy gradient hay phân mảnh trạng thái (:numref:`sec_memory_precision`, :numref:`sec_sharding`). Giữ toàn bộ kho ngữ liệu trên GPU cũng giúp cô lập bước huấn luyện khỏi đường ống nạp dữ liệu đầu vào (:numref:`sec_hardware`).

<!--en:48bb432b-->
### Đo thông lượng

<!--en:f2f7d6b5-->
Ta đo thông lượng huấn luyện đầu-cuối theo số token mỗi giây, bao gồm lấy mẫu minibatch, lượt truyền xuôi và truyền ngược cùng bước cập nhật của bộ tối ưu:

<!--en:dc883e31-->
| thiết lập | giá trị |

<!--en:8ce23b56-->
| phần cứng | 1 trong 4 GPU RTX 4090 (dùng 2 và 4 GPU cho song song dữ liệu) |

<!--en:23c950f8-->
| mô hình | `d2l.GPT`: 6 khối, độ rộng 512, 8 đầu, từ vựng byte, ngữ cảnh 128 |

<!--en:286470b8-->
| dữ liệu | các cửa sổ 128 byte ngẫu nhiên từ WikiText-103 rút trực tiếp trên GPU ở mỗi bước |

<!--en:cb5dd6bc-->
| bộ tối ưu | AdamW ($\text{lr} = 10^{-3}$, suy giảm trọng số $0.01$) |

<!--en:c1181ceb-->
| độ chính xác | fp32 kèm phép nhân ma trận tf32 cho đến khi chuyển sang bf16 |

<!--en:db43d119-->
| đo thời gian | `d2l.Benchmark`: 20 bước khởi động, tiếp theo là 3 cửa sổ đo gồm 50 bước giữa các rào chắn đồng bộ thiết bị |

<!--en:563919d3-->
| kết quả | trung vị số token/s qua 3 cửa sổ, tỷ số so với cấu hình giữ lại liền trước và độ phân tán tương đối giữa các cửa sổ |

<!--en:ba0fd0f2-->
`tokens_per_second` áp dụng các quy tắc này thông qua `d2l.Benchmark` (:numref:`sec_perf_model`). `record` lưu lại từng kết quả và in ra hệ số tăng tốc so với cấu hình giữ lại liền trước cùng độ phân tán tương đối qua ba cửa sổ đo ($\text{range} / \text{median}$). Những cấu hình được truyền kèm `kept=False` được lưu như các nhánh thử nghiệm mà các cấu hình kế tiếp không xếp chồng lên.

<!--en:0edb1c45-->
Những bước thực hiện nhiều công việc trên máy chủ rất nhạy cảm với hoạt động chạy nền của hệ thống và cho độ phân tán giữa các cửa sổ rộng hơn so với các bước đã biên dịch hoặc đã thu giữ đồ thị. Vì tải máy chủ giữa các thời điểm biến động lớn hơn giữa các cửa sổ liên tiếp trong cùng một lần chạy, ta chỉ đọc tỷ số tăng tốc tới một chữ số thập phân và chỉ tin những mức cải thiện nhỏ vài phần trăm khi kết quả đo vết kernel đã dự đoán trước chúng.

<!--en:64e136d2-->
## Trên một GPU đơn

<!--en:ac4893f1-->
Trước hết ta tối ưu hóa bước huấn luyện trên một GPU đơn lẻ, mỗi lần thay đổi đúng một yếu tố, xuất phát từ bản lập trình cơ sở trong :numref:`sec_gpt`.

<!--en:004cc0c6-->
### Mô hình cơ sở

<!--en:e2521df9-->
Mô hình cơ sở là bước huấn luyện tiêu chuẩn của :numref:`sec_gpt` dùng AdamW: lượt truyền xuôi, mất mát entropy chéo, lượt truyền ngược và cập nhật tham số.

<!--en:0cb5b086-->
Bước huấn luyện chạy ở chế độ tức thì: Python và autograd điều phối từng phép toán truyền xuôi và truyền ngược thành những lệnh khởi chạy kernel riêng lẻ, trong khi AdamW (`fused=True`) cập nhật toàn bộ tham số và các mômen chỉ bằng vài kernel hợp nhất. `make_step` đóng gói bước huấn luyện này; hai đối số `forward` và `bf16` của nó hỗ trợ các sửa đổi ở những tiểu mục tiếp theo.

<!--en:ca239df1-->
`train_step` được biên dịch bằng `nnx.jit` giống như trong `d2l.train_steps` (:numref:`sec_test_models`). Hàm nhận mô hình và bộ tối ưu làm đối số rồi tính mất mát entropy chéo từ các logit ở fp32.

<!--en:add6011f-->
Đúng như kỳ vọng, các cửa sổ đo của cấu hình cơ sở phân tán rộng gấp khoảng mười lần so với các cấu hình về sau do khối lượng công việc máy chủ ở mỗi bước. Để xem bước huấn luyện tiêu tốn thời gian vào đâu, `profile` ghi lại năm bước bằng `d2l.kernel_times`, hiển thị bảng phân rã qua `d2l.show_profile` (:numref:`subsec_perf-profiler`) (tổng thời gian kernel trên thiết bị so với thời gian thực của bước, tỷ phần của các phép nhân ma trận tính cả kernel chú ý hợp nhất, cùng danh sách các kernel tốn nhiều thời gian nhất), đồng thời lưu lại kết quả đo vết này để phục vụ bước hạch toán cuối mục.

<!--en:e7b580e3-->
Thiết bị chạy các kernel trong gần như trọn vẹn thời lượng của bước, trong đó các phép nhân ma trận chiếm khoảng hai phần ba thời gian. Vì máy chủ hầu như theo kịp tiến độ nên bước huấn luyện đang bị nghẽn bởi công việc trên thiết bị.

<!--en:4ee7e692-->
Một phần ba thời gian còn lại bên ngoài các phép nhân ma trận bị phân mảnh qua nhiều kernel ngắn (SwiGLU, embedding vị trí quay, phép cộng phần dư và RMSNorm), mỗi kernel đều đọc và ghi bộ nhớ thiết bị nên bị giới hạn bởi băng thông bộ nhớ (:numref:`subsec_comp-fusion`).

<!--en:4ffed5a8-->
Vì `nnx.jit` biên dịch toàn bộ bước huấn luyện, XLA đã hợp nhất sẵn các phép toán theo từng phần tử vào những kernel lân cận. Một phần ba thời gian thiết bị nằm ngoài các phép nhân ma trận thuộc về các kernel đã hợp nhất này, vốn vẫn bị giới hạn bởi lượng byte mà chúng phải di chuyển.

<!--en:6e21ac95-->
### Chi phí điều phối máy chủ và kernel nhỏ

<!--en:64ec4c6f-->
Có hai biện pháp nhắm vào khoảng thời gian nằm ngoài các phép nhân ma trận, và kết quả đo vết đặt ra cận trên cho lợi ích của từng biện pháp. Cận này chính là *định luật Amdahl* :cite:`Amdahl.1967`: nếu một thay đổi giúp tăng tốc tỷ phần $f$ của bước lên $s$ lần, thì toàn bộ bước tăng tốc theo hệ số $1/(1 - f + f/s)$, luôn nhỏ hơn $1/(1 - f)$ cho dù $s$ có lớn đến đâu. Áp dụng cho hai biện pháp trên:

<!--en:e9d55357-->
1. *Giảm chi phí điều phối máy chủ* nhắm vào các khoảng trống nhàn rỗi khi thiết bị phải chờ máy chủ (:numref:`sec_perf_model`); mức tăng tốc của nó bị chặn trên bởi tỷ phần thời gian nhàn rỗi của bước.

<!--en:b48edb4d-->
2. *Hợp nhất kernel* gộp các chuỗi kernel theo từng phần tử bị giới hạn bởi băng thông để các mảng trung gian nằm lại trên chip; mức tăng tốc của nó bị chặn trên bởi thời gian thiết bị chạy các phép toán ngoài nhân ma trận.

<!--en:50679eec-->
Mô hình cơ sở của ta nằm ở chế độ thứ hai: GPU chỉ nhàn rỗi vài phần trăm thời lượng bước, trong khi các kernel ngoài nhân ma trận ngốn $8.8\text{ ms}$ trên tổng số $24.5\text{ ms}$ thời gian thiết bị. Ngay cả khi việc biên dịch xóa bỏ hoàn toàn mọi kernel ngoài nhân ma trận cùng các khoảng trống nhàn rỗi, thời gian bước cũng chỉ co về mức $15.6\text{ ms}$ của các phép nhân ma trận – tối đa tăng tốc $1.6\times$. `torch.compile` (:numref:`sec_compilation`) hợp nhất các phép toán theo từng phần tử xuyên suốt lượt truyền xuôi và truyền ngược trong khi giữ nguyên các phép nhân ma trận và bước cập nhật bộ tối ưu đã hợp nhất. Truyền thêm `mode='reduce-overhead'` và `dynamic=False` sẽ thu giữ luôn các đồ thị CUDA kích thước tĩnh (:numref:`subsec_comp-overhead`), loại bỏ vài phần trăm thời gian chờ máy chủ ngay lúc này đồng thời ngăn điều phối máy chủ trở thành nút thắt cổ chai khi thời gian chạy trên thiết bị co nhỏ ở các bước sau. Trước tiên, ta kiểm chứng rằng mô hình đã biên dịch cho ra các logit khớp với chế độ thực thi tức thì.

<!--en:95653a90-->
Bước huấn luyện của ta vốn đã được XLA hợp nhất và GPU chỉ chờ máy chủ trong 2% thời lượng bước, nên giảm công việc máy chủ lúc này tối đa chỉ cải thiện được 2%. Tuy vậy ta vẫn loại bỏ nó ngay bây giờ bởi đây là chi phí cố định trên mỗi bước sẽ trồi lên thành điểm nghẽn một khi các tối ưu hóa tiếp theo rút ngắn thời gian thực thi trên thiết bị. Ở mỗi lời gọi, `nnx.jit` đều duyệt qua các đối tượng mô hình và bộ tối ưu trong Python để trích xuất và cập nhật các mảng của chúng. Dưới đây, ta đo chuẩn chi phí duyệt này trên một hàm rỗng bằng `nnx.jit` thuần, `nnx.jit(..., graph=False)` (chế độ cây) và `nnx.jit_partial(..., graph=False)` (ràng buộc trạng thái mô hình và bộ tối ưu một lần để mỗi bước chỉ cần truyền vào minibatch).

<!--en:efbe0e70-->
Các logit sau biên dịch khớp tới bốn chữ số có nghĩa (sai khác rất nhỏ sinh ra do thứ tự làm tròn fp32 thay đổi bên trong các kernel hợp nhất rồi được khuếch đại qua các phép nhân ma trận tf32). Thông lượng tăng hơn 10%, nằm gọn bên trong cận trên $1.6\times$.

<!--en:ef5be11b-->
Một lời gọi hàm rỗng đi qua `nnx.jit` tốn gần $9\text{ ms}$ thời gian máy chủ, hơn một phần ba thời gian thiết bị của cả bước. Chi phí đó chỉ tạm thời bị che khuất chừng nào máy chủ còn chạy trước thiết bị; chuyển sang chế độ duyệt cây loại bỏ được phần lớn chi phí này, và ràng buộc bằng `nnx.jit_partial` xóa sổ gần như toàn bộ phần còn lại. Tiếp theo, ta kiểm chứng rằng `nnx.jit_partial` cho ra giá trị mất mát và cập nhật trọng số giống hệt `nnx.jit`.

<!--en:806378e2-->
Các trọng số sau cập nhật trùng khớp tuyệt đối, và thông lượng tăng khoảng 1%, nằm trong giới hạn cận 2% cũng như biên độ nhiễu của cấu hình cơ sở.

<!--en:31c0eecb-->
Kết quả đo vết lần thứ hai cho thấy bước huấn luyện đã thay đổi ra sao:

<!--en:a3c71f7b-->
Thiết bị vẫn bận rộn trong gần như toàn bộ thời lượng bước, và các phép nhân ma trận nay chiếm khoảng hai phần ba hoặc hơn trong tổng thời gian thiết bị.

<!--en:9b24db13-->
Thời gian thiết bị mỗi bước giảm từ $24.5\text{ ms}$ xuống $22.3\text{ ms}$ và các khoảng trống giữa những kernel biến mất: hợp nhất của Inductor gọt bớt $2.2\text{ ms}$ (một phần tư thời gian ngoài nhân ma trận), còn phát lại đồ thị CUDA khép lại khoảng $1\text{ ms}$ khe hở khởi chạy từ máy chủ.

<!--en:87e85438-->
Thời gian chạy các kernel trên thiết bị không đổi vì `nnx.jit_partial` chỉ cắt giảm chi phí điều phối ở phía máy chủ.

<!--en:71b3041c-->
### Giảm độ chính xác số học

<!--en:7b0effe6-->
Khi GPU đã bận liên tục và các phép nhân ma trận chiếm phần lớn thời gian thiết bị, bước tiếp theo là tăng tốc chính các phép nhân ma trận đó. Chuyển từ tf32 sang bf16 giúp nhân đôi thông lượng đỉnh của Tensor Core trên RTX 4090 lên $165\text{ TFLOP/s}$ và giảm một nửa dung lượng bộ nhớ của các kích hoạt bf16 (:numref:`sec_memory_precision`). Nếu các phép nhân ma trận chiếm tỷ phần $f \in [2/3, 0.7]$ của bước và chỉ riêng chúng tăng gấp đôi tốc độ, thời gian bước sẽ co về $1 - f/2$ – tương ứng mức tăng tốc khoảng $1.5\times$ (và tiến dần tới $2\times$ nếu các kernel ngoài nhân ma trận cũng giảm được một nửa số byte di chuyển).

<!--en:42c8a73f-->
Ta áp dụng công thức độ chính xác hỗn hợp của :numref:`subsec_mp-mixed`: các phép nhân ma trận (bao gồm cơ chế chú ý) và các phép toán theo từng phần tử trung gian chạy ở bf16, trong khi trọng số gốc, gradient, các mômen Adam, các tầng chuẩn hóa, hàm mất mát và luồng phần dư vẫn giữ ở fp32 (giữ luồng phần dư ở fp32 giúp ngăn các lượng cập nhật nhỏ từ từng khối bị làm tròn mất trong phần trị có nghĩa 8-bit của bf16). Vì bf16 có cùng dải số mũ với fp32 nên không cần co giãn mất mát. Trước khi bấm giờ, ta kiểm chứng rằng lượt truyền xuôi bf16 khớp với các logit fp32 trong phạm vi sai số của bf16 (~1%).

<!--en:257a48f7-->
`torch.autocast` áp dụng độ chính xác hỗn hợp cho từng phép toán (:numref:`sec_numerics`), ép kiểu đầu vào của phép nhân ma trận và cơ chế chú ý sang bf16 trong khi vẫn giữ các tầng embedding, chuẩn hóa, luồng phần dư và softmax của hàm mất mát ở fp32.

<!--en:15fe7903-->
`d2l.to_bf16` (:numref:`subsec_mp-mixed`) đặt `dtype=jnp.bfloat16` trên các tầng tuyến tính trong khi giữ nguyên `param_dtype` cùng tất cả các tầng khác (embedding, chuẩn hóa và phép chiếu đầu ra gắn kết) ở fp32.

<!--en:b3a4b55f-->
Các logit bf16 khớp với fp32 trong phạm vi 1%.

<!--en:30c686b4-->
Thông lượng tăng khoảng $1.75\times$ – vượt mức dự đoán $1.55\times$ tính từ việc chỉ cắt giảm một nửa tỷ phần 71% của nhân ma trận, bởi các phép GEMM ở bf16 đạt hiệu suất sử dụng phần cứng cao hơn tf32 và các kernel hợp nhất trung gian chỉ phải di chuyển kích hoạt bf16 2 byte thay vì số thực 4 byte. Lưu ý rằng `F.scaled_dot_product_attention` vốn đã sử dụng kernel FlashAttention hợp nhất ngay từ cấu hình cơ sở.

<!--en:1e5b2b97-->
Thông lượng tăng $1.45\times$, thấp hơn một chút so với mức dự đoán $1.48\times$ khi chỉ cắt một nửa tỷ phần 65% của nhân ma trận, cho thấy các kernel ngoài nhân ma trận đã không nhanh lên. Một thủ phạm nằm ở cơ chế chú ý: theo mặc định, `jax.nn.dot_product_attention` dùng bản lập trình của XLA vốn hiện thực hóa toàn bộ ma trận chú ý ra bộ nhớ thiết bị (:numref:`sec_attention-at-scale`). Nay các kích hoạt đã ở độ chính xác 16-bit, ta có thể chuyển sang kernel FlashAttention hợp nhất của cuDNN (`implementation='cudnn'`) để giữ các điểm số chú ý nằm gọn trên chip.

<!--en:999eb9ad-->
Ta khởi tạo `model16` từ `FusedGPT` với cùng bộ tham số được chuyển sang bf16, kiểm chứng rằng các logit của nó vẫn khớp với mốc tham chiếu fp32 `high` trong phạm vi 1%, rồi đo chuẩn bước huấn luyện:

<!--en:a19098d0-->
Chuyển sang cơ chế chú ý hợp nhất của cuDNN giúp tăng thông lượng thêm một phần ba nữa trong khi vẫn giữ độ khớp logit trong mức 1%, đưa tổng mức tăng tốc kết hợp của bf16 + chú ý hợp nhất lên xấp xỉ $2\times$.

<!--en:6b78e7c5-->
### Tăng kích thước minibatch

<!--en:ec0b5f63-->
Tăng kích thước minibatch giúp khấu hao các chi phí cố định mỗi bước trên nhiều token hơn. Vì thiết bị vốn đã bận suốt cả bước, chỉ những phần việc trên thiết bị tỷ lệ theo số lượng tham số thay vì số lượng token mới có thể được khấu hao:

<!--en:a2b4f68a-->
- AdamW đọc trọng số, gradient và hai mômen, rồi ghi lại trọng số cùng hai mômen ($28\text{ bytes/param}$ ở fp32).

<!--en:811c3291-->
- Độ chính xác hỗn hợp ép kiểu trọng số gốc fp32 sang bf16 ở lượt truyền xuôi và ép kiểu gradient trọng số bf16 ngược về fp32 ở lượt truyền ngược ($12\text{ bytes/param}$).

<!--en:0daa2ff8-->
Gộp lại, hai phần việc này di chuyển $40\text{ bytes/param}$, tức $0.76\text{ GB/step}$. Ở băng thông bộ nhớ $1.0\text{ TB/s}$, khối lượng công việc cố định này mất khoảng $0.75\text{ ms}$ – xấp xỉ $1/16$ thời lượng bước bf16 dài $12\text{--}13\text{ ms}$ tại kích thước batch 64. Mở rộng minibatch gấp $8\times$ từ 64 lên 512 cửa sổ ($65{,}536$ token) sẽ khấu hao được $7/8$ chi phí cố định này, dự đoán mức tăng thông lượng khoảng 5%.

<!--en:e03485ba-->
Ngay cả một mức tăng khiêm tốn trên GPU đơn cũng rất đáng giá bởi song song dữ liệu chỉ mở rộng hiệu quả khi thời gian mỗi bước trên từng GPU dài hơn nhiều so với phép allreduce đồng bộ gradient (:numref:`subsec_ft-dp`). Tuy nhiên cần lưu ý rằng batch lớn hơn sẽ làm giảm hiệu quả sử dụng mẫu một khi vượt quá kích thước batch tới hạn (:numref:`sec_batch_size`, Bài tập :exref:`ex_ft-target`). Vì bộ nhớ kích hoạt tăng tuyến tính theo kích thước batch, ta cũng ghi nhận mức bộ nhớ đỉnh vượt lên trên phần trọng số và trạng thái bộ tối ưu (:numref:`subsec_mp-measuring`).

<!--en:a236c7f5-->
Ở kích thước batch 512, bộ nhớ kích hoạt sử dụng khoảng một phần ba trên tổng số $24\text{ GiB}$ của GPU, và thông lượng tăng thêm vài phần trăm (Bài tập :exref:`ex_ft-fixed` bóc tách chi phí cố định mỗi bước khỏi chi phí trên từng token qua nhiều kích thước batch). Kết quả đo vết lần thứ ba cho thấy cơ cấu thời gian ở kích thước batch 512:

<!--en:08549914-->
Thiết bị bận rộn trong trọn vẹn thời lượng bước: các phép nhân ma trận (tính cả chú ý hợp nhất) chiếm ngót nghét 60% thời gian, trong khi các kernel hợp nhất bị giới hạn bởi băng thông cho RMSNorm, SwiGLU, embedding vị trí quay và ép kiểu fp32/bf16 chiếm phần còn lại.

<!--en:d3e5e3e9-->
### Lưu checkpoint kích hoạt

<!--en:388405c0-->
Lưu checkpoint kích hoạt (:numref:`subsec_mp-checkpointing`) tiết kiệm bộ nhớ bằng cách chỉ lưu đầu vào của mỗi khối trong lượt truyền xuôi rồi tính lại các kích hoạt nội bộ của khối đó trong lượt truyền ngược. Vì kích thước batch 512 mới chỉ dùng một phần ba bộ nhớ GPU nên việc lưu checkpoint kích hoạt ở đây là không cần thiết và chỉ làm bước huấn luyện chậm đi. Ta có thể dự đoán mức suy giảm tốc độ theo hai cách:

<!--en:3a5cc03e-->
1. *Theo phép đếm FLOP*: tính lại lượt truyền xuôi làm tăng khối lượng số học mỗi khối trên từng token từ $6$ lên $8\text{ FLOPs/param}$, dự đoán thông lượng giữ được bằng $6/8 = 0.75$ so với khi không lưu checkpoint kích hoạt.

<!--en:aafccd39-->
2. *Theo thời gian chạy lượt truyền xuôi*: bên dưới, ta bấm giờ riêng một lượt truyền xuôi độc lập $t_{\text{fwd}}$ ở kích thước batch 512 rồi tính $1 / (1 + t_{\text{fwd}} / t_{\text{step}})$.

<!--en:37418439-->
So sánh `t_forward` với tổng thời lượng bước `t_step` ở kích thước batch 512 giúp dự đoán tỷ phần thông lượng `1 / (1 + t_forward / t_step)` còn giữ được khi lượt truyền xuôi của mọi khối đều phải chạy lặp lại:

<!--en:280ca79a-->
Cả hai ước tính đều thống nhất: lượt truyền xuôi chiếm khoảng một phần ba thời lượng bước, nên việc lặp lại nó sẽ giữ được ít nhất ba phần tư thông lượng (thực tế nhỉnh hơn một chút vì tầng embedding và phép chiếu đầu ra không bị tính lại). Bây giờ ta bọc mỗi khối trong `Checkpointed`, kiểm chứng sự trùng khớp của các logit, rồi đo cả thông lượng (`kept=False`) lẫn bộ nhớ kích hoạt.

<!--en:218b5197-->
`Checkpointed` gọi `torch.utils.checkpoint.checkpoint`.

<!--en:62cdf357-->
`Checkpointed` gọi `nnx.remat`.

<!--en:de8f8c35-->
Lưu checkpoint kích hoạt cắt giảm khoảng hai phần ba bộ nhớ kích hoạt trong khi vẫn giữ được mức thông lượng cao hơn so với dự đoán từ thời gian chạy lượt truyền xuôi độc lập.

<!--en:e5cedc44-->
Thông lượng giảm xuống mức $0.85\times$ (cao hơn cận $0.77\times$). Như bảng phân tách kernel cho thấy, việc tính lại các phép nhân ma trận trong khối cộng thêm $14\text{ ms}$ (sát với mức $17\text{ ms}$ của toàn bộ các tích truyền xuôi tính cả phép chiếu đầu ra), trong khi tính lại các kernel ngoài nhân ma trận chỉ cộng thêm $3\text{ ms}$ thay vì $13\text{ ms}$: Inductor hợp nhất trực tiếp các phép toán theo từng phần tử được tính lại vào ngay các kernel truyền ngược tiêu thụ chúng, khiến việc tính lại chúng gần như không tốn thêm lưu lượng bộ nhớ.

<!--en:89a12121-->
Thông lượng giảm xuống mức $0.79\times$ (cao hơn cận $0.76\times$) bởi XLA cũng tương tự hợp nhất phần tính toán lại theo từng phần tử vào lượt truyền ngược (Bài tập :exref:`ex_ft-remat`).

<!--en:42d40006-->
Lưu checkpoint kích hoạt là công cụ thiết yếu khi mô hình hoặc kích thước batch vượt quá bộ nhớ thiết bị, nhưng ở đây bộ nhớ còn rất dồi dào nên ta không đưa nó vào các cấu hình tiếp theo.

<!--en:51b150e0-->
## Song song dữ liệu

<!--en:2a9c3ff4-->
Bước huấn luyện trên một GPU đơn nhanh nhất của chúng ta vẫn để ba trong số bốn chiếc RTX 4090 của cỗ máy nằm nhàn rỗi. Trước khi chạy trên nhiều GPU, ta dùng mô hình chi phí ở :numref:`subsec_mg-accounting` để dự đoán hệ số tăng tốc của song song dữ liệu.

<!--en:88d16aaa-->
### Dự đoán mức tăng tốc

<!--en:bde51d0f-->
Trong song song dữ liệu (:numref:`sec_multi_gpu`), mỗi GPU trong số $k$ GPU giữ một bản sao của mô hình, tự tính gradient trên minibatch riêng của mình rồi cộng gộp gradient qua một phép allreduce có kích thước $S$ byte chia làm $c$ bucket:

<!--en:aed69938-->
Trên cỗ máy PCIe không hỗ trợ truy cập ngang hàng trực tiếp của chúng ta, dữ liệu truyền giữa các GPU phải trung chuyển qua bộ nhớ máy chủ với băng thông bus xấp xỉ $2.4\text{ GB/s}$ (:numref:`sec_multi_gpu_concise`), tương ứng $\beta_{\textrm{link}} \approx 0.42\text{ ns/byte}$. Dưới chế độ mở rộng yếu (giữ cố định kích thước batch trên từng GPU), độ trễ theo bucket $c\,\alpha$ chưa tới một mili-giây, không đáng kể so với hàng chục mili-giây thời gian bước, giúp rút gọn thời gian mỗi bước khi chưa chồng lấp truyền thông về:

<!--en:55ffa62c-->
tương ứng với hệ số nhân thông lượng bằng $k\, t_{\textrm{step}}(1) / (t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k))$. Bổ sung GPU thứ hai chỉ làm tăng thông lượng khi $t_{\textrm{allreduce}}(2) < t_{\textrm{step}}(1)$.

<!--en:1ec601a0-->
Đối với mô hình GPT 19M tham số của ta, các gradient fp32 chiếm $S = 76\text{ MB}$, cho ra $t_{\textrm{allreduce}}(2) \approx S\beta_{\textrm{link}} \approx 31\text{ ms}$ trên hai GPU và $t_{\textrm{allreduce}}(4) \approx 1.5\,S\beta_{\textrm{link}} \approx 47\text{ ms}$ trên bốn GPU:

<!--en:213a189d-->
- *Bản fp32 đã biên dịch ở batch 64 trên mỗi GPU* ($t_{\textrm{step}}(1) \approx 22\text{ ms}$): phép allreduce tốn nhiều thời gian hơn cả chính bước tính toán. :eqref:`eq_ft-dp` dự đoán sự *giảm tốc* trên 2 GPU ($\sim 0.85\times$) và chỉ đạt $\sim 1.3\times$ trên 4 GPU.

<!--en:6a721c0d-->
- *Bản bf16 đã biên dịch ở batch 512 trên mỗi GPU* ($t_{\textrm{step}}(1) \approx 90\text{--}100\text{ ms}$): thời lượng bước dài hơn nhiều so với phép allreduce, dự đoán đạt $\sim 1.5\times$ trên 2 GPU và $2.6\text{--}2.7\times$ trên 4 GPU.

<!--en:fce541e2-->
Vì các framework chồng lấp các bucket allreduce gradient với lượt truyền ngược (:numref:`fig_ddp_overlap`), :eqref:`eq_ft-dp` thường đóng vai trò là cận dưới của mức tăng tốc, và phần biên độ vượt lên trên nó đo lường bao nhiêu phần truyền thông đã được giấu đằng sau tính toán truyền ngược. Tuy nhiên cận dưới đó không phải lúc nào cũng được bảo toàn tuyệt đối: các kernel sao chép của NCCL cạnh tranh tài nguyên trên cùng GPU với lượt truyền ngược (:numref:`subsec_mgp-scaling`), và sự tranh chấp này có thể ăn mòn phần biên độ đó.

<!--en:6d8d56d0-->
### Mức tăng tốc đo được

<!--en:c0f81e82-->
`data_parallel(k, bf16, batch_size)` đo thông lượng huấn luyện trên $k$ GPU song song với thời gian chạy phép allreduce độc lập cho bộ đệm gradient $76\text{ MB}$ trên chính các GPU đó.

<!--en:602ec740-->
`DistributedDataParallel` chạy mỗi GPU một tiến trình thông qua `d2l.torchrun` (:numref:`sec_multi_gpu_concise`), chồng lấp các phép allreduce theo bucket với lượt truyền ngược. Cấu hình này biên dịch mà không dùng đồ thị CUDA (thời gian thực thi trên thiết bị đã đủ dài để che khuất điều phối máy chủ) và đo chuẩn $k = 1$ dưới điều kiện hoàn toàn tương đồng.

<!--en:e596b4bf-->
JAX điều khiển cả $k$ GPU từ một tiến trình duy nhất (:numref:`sec_multi_gpu_concise`), nhân bản mô hình, bộ tối ưu và kho ngữ liệu trên một lưới `Auto` đồng thời phân mảnh mỗi minibatch kích thước $k \times \text{batch\_size}$ dọc theo trục `'data'`. XLA tự động chèn phép allreduce gradient và chồng lấp nó với lượt truyền ngược thông qua bộ lập lịch che giấu độ trễ đã bật ở ô mã đầu tiên.

<!--en:be9d7406-->
Bây giờ ta chạy `data_parallel` cho cả bước fp32 ngắn (`batch_size=64`) lẫn bước bf16 dài (`batch_size=512`) qua $k \in \{1, 2, 4\}$ GPU, đối chiếu dự đoán không chồng lấp :eqref:`eq_ft-dp` với mức tăng tốc đo được:

<!--en:63110679-->
Phép allreduce độc lập mất $31\text{ ms}$ trên 2 GPU và $48\text{ ms}$ trên 4 GPU, khớp với ước tính tốc độ đường truyền của ta trong phạm vi một mili-giây. Cả hai dự đoán trái dấu đều đúng: ở kích thước batch 64, dùng 2 GPU chạy chậm hơn 1 GPU và 4 GPU tăng tốc chưa tới $1.5\times$; còn ở kích thước batch 512 với bf16, 4 GPU đạt xấp xỉ $3\times$ thông lượng của một GPU đơn (mức tăng tốc lớn nhất từ một thay đổi đơn lẻ trong toàn mục này), trong đó việc chồng lấp truyền thông đã đẩy mức tăng tốc thực tế vượt lên trên mức sàn không chồng lấp :eqref:`eq_ft-dp`. (Trên một máy có NVLink băng thông $900\text{ GB/s}$ mỗi chiều, phép allreduce $76\text{ MB}$ chỉ mất một phần nhỏ của mili-giây và mở rộng gần như tuyến tính ngay cả ở kích thước batch 64.)

<!--en:003645d0-->
## Kết quả

<!--en:252c39a3-->
Bây giờ chúng ta tổng hợp tất cả các tối ưu hóa trên một GPU đơn đặt cạnh nhau, kiểm chứng rằng bước huấn luyện cuối cùng vẫn huấn luyện mô hình đúng đắn, và hạch toán xem phần thời gian còn lại đi về đâu.

<!--en:2027c912-->
### So sánh tích lũy

<!--en:3e1a2793-->
Bảng dưới đây liệt kê theo thứ tự các cấu hình trên một GPU đơn. Mỗi tỷ số `step` được đo tương đối so với hàng ngay phía trên nó, `total` là mức tăng tốc tích lũy so với mô hình cơ sở, còn lưu checkpoint kích hoạt xuất hiện bên dưới vạch ngăn như một nhánh không giữ lại. Cột `TFLOP/s` quy đổi thông lượng sang tốc độ số học ở mức $6\text{ FLOPs}$ cho mỗi tham số và token, còn `MFU` chia con số đó cho đỉnh bf16 $165.2\text{ TFLOP/s}$ của RTX 4090 (*hiệu suất sử dụng FLOP của mô hình*, :citet:`chowdhery2022palm`; Bài tập :exref:`ex_ft-mfu` cộng thêm số FLOP của phép tính điểm chú ý).

<!--en:45c016b6-->
Tính tích lũy chung, các tối ưu hóa trên một GPU đơn giúp nhân đôi thông lượng huấn luyện, chạm ngưỡng xấp xỉ 50% hiệu năng đỉnh bf16 của RTX 4090. Hầu như toàn bộ mức tăng đến từ việc tăng tốc các phép nhân ma trận (nhờ bf16) và giảm lưu lượng bộ nhớ bao quanh chúng (nhờ hợp nhất kernel), trong khi việc loại bỏ chi phí điều phối máy chủ và mở rộng minibatch mỗi thứ chỉ đóng góp vài phần trăm, đúng như các kết quả đo vết đã dự đoán.

<!--en:2913e8a1-->
Lưu ý rằng từng tỷ số tăng tốc riêng lẻ phụ thuộc vào vị trí của nó trong chuỗi áp dụng (Bài tập :exref:`ex_ft-order`) cũng như sự cân bằng của phần cứng: trên một GPU nhanh hơn (hoặc với một mô hình nhỏ hơn), thời gian thực thi trên thiết bị ngắn hơn, khiến việc gỡ bỏ điều phối máy chủ mang lại tác động lớn hơn nhiều.

<!--en:e4b7c04f-->
### Kiểm tra quá trình huấn luyện

<!--en:9b5dbffe-->
Thông lượng cao hơn sẽ trở nên vô nghĩa nếu một tối ưu hóa âm thầm làm hỏng quá trình học. Ta kiểm chứng tính đúng đắn bằng cách huấn luyện hai mô hình được khởi tạo giống hệt nhau (một dùng bước cơ sở và một dùng bước bf16 đã biên dịch cuối cùng) trên cùng 200 minibatch gồm 512 cửa sổ ($\sim 13\text{M}$ token), sử dụng 50 bước khởi động tốc độ học tăng tuyến tính để ngăn các cú vọt mất mát muộn của AdamW (:numref:`sec_gpt`). Ta kiểm tra rằng cả hai mô hình khớp nhau trong phạm vi $0.15\text{ nats/byte}$ trên mất mát trung bình của 20 bước cuối cùng và trên mất mát kiểm định (`d2l.lm_perplexity`, :numref:`sec_test_models`), đồng thời cả hai đều vượt qua mốc cơ sở bigram $2.45\text{ nats/byte}$ của :numref:`sec_gpt`.

<!--en:f5256a3c-->
Bây giờ ta đối chiếu quỹ đạo mất mát huấn luyện tại các bước 1, 50, 100 và 200 cùng với trung bình 20 bước cuối (`late`) và log-perplexity trên tập kiểm định (`validation`), kiểm định rằng cả hai lần chạy đều vượt ngưỡng bigram $2.45\text{ nats/byte}$ và khớp nhau trong phạm vi $0.15\text{ nats/byte}$:

<!--en:93c33b05-->
Cả hai đường cong đều xuất phát từ $\log 256 \approx 5.55$, bám sát nhau suốt 200 bước và đạt mất mát kiểm định gần như trùng khít ở mức thấp hơn hẳn ngưỡng bigram. Tuy nhiên hãy để ý rằng 200 bước ở kích thước batch 512 ($13\text{M}$ token) kết thúc ở mức mất mát cao hơn so với 1000 bước suy giảm cosin ở kích thước batch 64 ($8\text{M}$ token) trong :numref:`sec_gpt`: thông lượng token thô không đồng nhất với thời gian đạt tới mức mất mát mục tiêu (Bài tập :exref:`ex_ft-target`).

<!--en:cc8329d4-->
### Hạch toán bước cuối cùng

<!--en:0ea6bf23-->
Cuối cùng, hàm `account` chuẩn hóa kết quả đo vết cơ sở và kết quả đo vết cuối cùng về đơn vị mili-giây trên mỗi $8{,}192$ token, đối chiếu tổng thời gian thực với thời gian số học đỉnh lý tưởng, thời gian kernel nhân ma trận thực tế và thời gian của các kernel ngoài nhân ma trận.

<!--en:4eba1428-->
Tính trên mỗi $8{,}192$ token, bước cuối cùng dành khoảng $7\text{ ms}$ cho các phép nhân ma trận (đạt trên 80% so với mốc lý tưởng $5.7\text{ ms}$ của bf16) và $5\text{ ms}$ cho các kernel giới hạn băng thông xen giữa chúng – một sự phân chia kinh điển trên mô hình roofline, nơi các phép co rút tensor thực hiện hơn 99% tổng số FLOP nhưng chỉ chiếm khoảng 60% thời gian :cite:`Ivanov.Dryden.Ben-Nun.ea.2021`. Vì chỉ riêng số học nhanh hơn (chẳng hạn dùng fp8) hay chỉ riêng việc xóa bỏ lưu lượng bộ nhớ ngoài nhân ma trận đều không thể cắt giảm một nửa thời gian của một bước đang chia theo tỷ lệ $7\text{ ms}$ và $5\text{ ms}$, nên muốn tăng tốc thêm $2\times$ nữa sẽ bắt buộc phải có cả hai.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:95040ba4-->
Một kết quả đo vết kernel giúp phân loại nút thắt cổ chai của bước huấn luyện và đặt cận trên cho mức lợi ích của từng phương án tối ưu hóa trước cả khi áp dụng nó: giảm điều phối máy chủ tiết kiệm tối đa bằng thời gian thiết bị nhàn rỗi, hợp nhất kernel tiết kiệm tối đa bằng thời gian thiết bị chạy ngoài nhân ma trận, còn nhân đôi thông lượng độ chính xác của Tensor Core mang lại mức tăng tốc nằm giữa $1/(1 - f/2)$ và $2$ khi các phép nhân ma trận chiếm tỷ phần $f$ của bước. Vì việc gỡ bỏ một nút thắt sẽ làm dịch chuyển tỷ trọng của các phần còn lại trong bước, mọi tối ưu hóa đều phải được kiểm chứng tương đương số học và đo đạc tích lũy. Trên một GPU RTX 4090 đơn lẻ, bước huấn luyện GPT 19M tham số của chúng ta đã tăng gấp đôi tốc độ để chạm mức 45–50% MFU, gần như hoàn toàn nhờ nhân ma trận bf16 và hợp nhất kernel, để lại bước cuối cùng phân chia xấp xỉ theo tỷ lệ 60/40 giữa các phép co rút ma trận chạy sát đỉnh và các kernel bị giới hạn băng thông. Cuối cùng, mô hình chi phí song song dữ liệu $t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k)$ đã dự đoán chính xác cả hiện tượng giảm tốc trên hai GPU đối với bước fp32 ngắn (bước dài $22\text{ ms}$ so với phép allreduce PCIe mất $31\text{ ms}$) lẫn mức tăng tốc khoảng $3\times$ trên bốn GPU đối với bước bf16 ở kích thước batch 512 (bước dài $90\text{--}100\text{ ms}$ so với phép allreduce mất $48\text{ ms}$).

<!--en:2294243a-->
## Bài tập

<!--en:94c0ab12-->
1. [code] **Hiệu suất sử dụng FLOP của mô hình.** Mạng GPT trong :numref:`subsec_ft-subject` có $L = 6$ khối với độ rộng $d = 512$ và độ dài ngữ cảnh $T = 128$. Bỏ qua sai lệch làm tròn của SwiGLU, mỗi khối nắm giữ $12d^2$ trọng số trong các phép nhân ma trận của nó, và quá trình huấn luyện tiêu tốn khoảng $6\text{ FLOPs}$ cho mỗi trọng số và token.
    1. Phép nhân điểm số chú ý $\mathbf{Q}\mathbf{K}^\top$ và phép tổng hợp giá trị là những phép nhân ma trận không mang trọng số. Hãy đếm số FLOP huấn luyện của chúng trên mỗi token và mỗi khối (lấy lượt truyền ngược bằng gấp đôi lượt truyền xuôi và tính cả các phần tử bị che mặt nạ). Hãy chứng minh rằng tỷ số giữa chúng với số FLOP gắn theo trọng số bằng $T/(6d)$, rồi tính giá trị tỷ số này tại $T = 128$ và $T = 1{,}024$.
    1. Hãy tính lại hai cột `TFLOP/s` và `MFU` của bảng tích lũy khi cộng thêm cả số FLOP của cơ chế chú ý, đồng thời tính tỷ phần đạt được so với đỉnh định dạng gốc của từng cấu hình ($165\text{ TFLOP/s}$ ở bf16, $83\text{ TFLOP/s}$ ở tf32).
    1. Hãy nêu tên hai cấu hình hoặc kernel trong :numref:`subsec_ft-rungs` mà tại đó số FLOP mô hình lý thuyết khác với số FLOP phần cứng thực sự thực thi, và chỉ rõ chiều hướng sai khác ở từng trường hợp.
   :exlabel:`ex_ft-mfu`

<!--en:060568ca-->
1. [code] **Chi phí cố định của một bước.** Hãy mô hình hóa thời gian bước bf16 ở kích thước batch $B$ cửa sổ dưới dạng $t(B) = a + bB$, với chi phí cố định mỗi bước $a$ và chi phí trên mỗi cửa sổ $b$.
    1. Hãy đo thời gian bước tại $B = 32, 64, 128, 256, 512$, khớp $a$ và $b$ bằng bình phương tối thiểu, rồi báo cáo tỷ phần thời gian của bước $B = 64$ do $a$ chiếm giữ.
    1. Nội dung bài học ước tính bước cập nhật AdamW cùng phép ép kiểu trọng số fp32/bf16 tốn $\sim 0.75\text{ ms/step}$. Khoản này giải thích được bao nhiêu phần của $a$? Hãy xác định các phần việc độc lập với $B$ khác và kiểm tra đối chiếu với kết quả đo vết tại $B = 32$.
    1. Hãy dùng đường thẳng vừa khớp để dự đoán thông lượng tại $B = 1{,}024$ và $B = 2{,}048$, kiểm tra xem chúng có nằm vừa trong $24\text{ GiB}$ bộ nhớ GPU hay không, và đo thực tế những cấu hình nằm vừa.
   :exlabel:`ex_ft-fixed`

<!--en:04793dfa-->
1. [code] **Chi phí tính toán lại.** Lưu checkpoint kích hoạt trong :numref:`subsec_ft-rungs` đã vượt qua cả ước tính theo phép đếm FLOP lẫn ước tính theo thời gian chạy lượt truyền xuôi độc lập.
    1. Hãy đo vết của lượt truyền xuôi độc lập và của bước có lưu checkpoint kích hoạt bằng `d2l.kernel_times`. Hãy đối chiếu các kernel tăng thêm do lưu checkpoint kích hoạt với các kernel truyền xuôi độc lập: những kernel nào xuất hiện lại nguyên vẹn, và những kernel nào đã được hợp nhất vào các kernel truyền ngược?
    1. Hãy bấm giờ riêng lượt truyền xuôi của sáu khối (không tính tầng embedding và tầng đầu ra) rồi tính lại cận dưới của thông lượng.
    1. Hãy chỉ lưu checkpoint kích hoạt cách quãng hai khối một lần: dự đoán thông lượng và mức bộ nhớ từ các số đo của bạn trước khi chạy, sau đó đo thực nghiệm và so sánh.
   :exlabel:`ex_ft-remat`

<!--en:83fc8f10-->
1. [code] **Cổng kiểm định tính nhân quả.** Giả sử một kernel chú ý bị lỗi âm thầm bỏ qua mặt nạ nhân quả.
    1. Hãy giải thích vì sao mất mát huấn luyện, mất mát cửa sổ kiểm định và ngưỡng bigram $2.45\text{ nats/byte}$ trong :numref:`subsec_ft-waterfall` đều sẽ không phát hiện ra lỗi này nếu cả mô hình cơ sở lẫn mô hình đối chứng cùng sử dụng kernel lỗi đó.
    1. Hãy viết một bài kiểm thử làm nhiễu loạn token đầu vào cuối cùng của mọi chuỗi trong một minibatch và kiểm chứng rằng các logit tại toàn bộ những vị trí đứng trước đó giữ nguyên không đổi trong phạm vi dung sai số học. Hãy chạy bài kiểm thử này trên `learner` và trên một bản sao mà cơ chế chú ý lược bỏ mặt nạ nhân quả.

<!--en:e4357aea-->
1. **Thông lượng so với thời gian đạt mục tiêu.** Mô hình trong :numref:`sec_batch_size` ước tính rằng huấn luyện ở kích thước batch $b$ đòi hỏi $E(b) = E_{\min}(1 + b / b_{\textrm{noise}})$ mẫu huấn luyện để chạm tới một mức mất mát mục tiêu, trong đó $b_{\textrm{noise}}$ là thang nhiễu gradient.
    1. Gọi $\rho > 1$ là tỷ số thông lượng của batch 512 so với batch 64. Hãy chứng minh rằng batch 512 chạm tới mức mất mát mục tiêu trong thời gian thực ngắn hơn khi và chỉ khi
       $$b_{\textrm{noise}} > \frac{512 - 64\rho}{\rho - 1},$$
       rồi tính giá trị ngưỡng này tại $\rho = 1.2$, $\rho = 1.7$ và tại giá trị $\rho$ đo được từ :numref:`subsec_ft-waterfall`.
    1. Hãy phân loại từng thay đổi trong :numref:`subsec_ft-rungs`, song song dữ liệu mở rộng yếu và việc chuyển sang bộ tối ưu Muon (:numref:`sec_muon`) theo tiêu chí thay đổi đó làm biến đổi $E(b)$, thông lượng token hay cả hai.
   :exlabel:`ex_ft-target`

<!--en:e2ef6486-->
1. [code] **Độ rộng 256.** Tại `num_hiddens=256`, `d2l.GPT` trùng khớp với kiến trúc đã huấn luyện trong :numref:`sec_gpt`.
    1. Đối với phép chiếu đầu ra $\mathbf{W}_o$ nhân ma trận $8{,}192 \times 256$ với $256 \times 256$, hãy tính cường độ số học ở tf32 4 byte và bf16 2 byte, đặt cả hai lên đường trần roofline của RTX 4090 (:numref:`fig_roofline`) và dự đoán mức tăng tốc bf16 cho phép nhân này.
    1. Hãy chạy cấu hình cơ sở cùng hai tối ưu hóa đầu tiên của :numref:`subsec_ft-rungs` tại `num_hiddens=256`, đo vết bằng `profile` và `account`, rồi đối chiếu mức tăng tốc nhân ma trận đo được với dự đoán từ mô hình roofline của bạn.
   :exlabel:`ex_ft-width`

<!--en:dcf15536-->
1. [code] **Thứ tự áp dụng các thay đổi.** Mỗi tỷ số tăng tốc trong bảng tích lũy đều phụ thuộc vào những tối ưu hóa đã áp dụng trước nó.
    1. Sử dụng kết quả đo vết cơ sở và công thức cận trong :numref:`subsec_ft-precision`, hãy dự đoán mức tăng tốc khi áp dụng trực tiếp bf16 lên mô hình cơ sở chưa biên dịch.
    1. Hãy đo mức tăng tốc đó rồi so sánh với dự đoán của bạn cũng như với dòng `+ bf16` trong bảng tích lũy. Sau đó hãy áp dụng biên dịch (dòng thứ hai của bảng) chồng lên trên bf16 và dùng các kết quả đo vết kernel để giải thích vì sao cả hai tỷ số lại dịch chuyển.
   :exlabel:`ex_ft-order`

<!--en:3fecd44e-->
[Thảo luận](https://d2l.discourse.group/t/36793)

<!--en:6367036c-->
Nghiên cứu điển hình: tăng tốc Transformer từng bước một<br>**cận Amdahl dẫn dắt bởi kết quả đo vết · hợp nhất và đồ thị CUDA · bf16 và FlashAttention · chọn cỡ batch · mở rộng đa GPU · MFU**

<!--en:4942df79-->
::: {.slide title="Một bước GPT chỉ cần 6 ms tính toán nhưng lại mất tới 25 ms"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:d8e61ac9-->
- **Giới hạn tốc độ phần cứng ($5.7\text{ ms}$):** Một bước của mạng GPT 6 khối, độ rộng 512 ($N = 19\text{M}$, $n = 8{,}192$ token) thực hiện $6Nn \approx 0.93\text{ TFLOP}$, chỉ cần $5.7\text{ ms}$ ở tốc độ $165.2\text{ TFLOP/s}$ (`bf16`).

<!--en:5f6a1f28-->
- **Mức cơ sở `fp32` đo được ($\sim 25\text{ ms}$):** Chạy chậm hơn $> 4\times$ so với mức sàn tính toán `bf16` ($\sim 23\%$ MFU).

<!--en:f5812e3c-->
- **Phân rã khoảng cách $19\text{ ms}$:** Khoảng $6\text{ ms}$ đến từ chênh lệch tốc độ Tensor Core giữa `tf32` và `bf16`; khoảng $\sim 13\text{ ms}$ còn lại đến từ các kernel bị giới hạn băng thông chưa hợp nhất và các khe hở điều phối.

<!--en:83e754d7-->
::: {.slide title="Chọn độ rộng mô hình 512: đặt các phép nhân ma trận cao hơn I*"}

<!--en:b5d4a230-->
[Định vị trên mô hình roofline]{.kicker}

<!--en:dc7dce8d-->
- **Vượt qua điểm gờ:** Ở $d = 512$ và $n = 8{,}192$ token, các phép chiếu khối đạt cường độ $I = 125\text{--}185\text{ FLOP/B}$ ở `tf32` ($> I^* = 82$) và $250\text{--}370\text{ FLOP/B}$ ở `bf16` ($> I^* = 164$).

<!--en:9f2dd1c3-->
- **Vì sao độ rộng 512 quan trọng:** Vì mọi phép GEMM đều nằm vững trên trần tính toán, nhân đôi hiệu năng đỉnh $P$ của Tensor Core từ `tf32` lên `bf16` sẽ cắt giảm trực tiếp một nửa thời gian chạy GEMM.

<!--en:7326e33b-->
::: {.slide title="Thiết lập thực nghiệm đầu-cuối và giao thức bấm giờ"}

<!--en:8bf89114-->
[Kỷ luật đo chuẩn]{.kicker}

<!--en:f8177a47-->
Để đảm bảo mọi tối ưu hóa được đánh giá trên cùng mặt bằng, bài đo chuẩn giữ cố định mô hình, đường ống dữ liệu và giao thức bấm giờ qua tất cả các bậc tối ưu:

<!--en:9e4b131a-->
- **Không nhiễu truyền dữ liệu từ máy chủ:** Toàn bộ kho ngữ liệu byte WikiText-103 nặng $270\text{ MB}$ nằm sẵn trong DRAM của GPU; mỗi bước lấy mẫu trực tiếp các cửa sổ ngẫu nhiên dài $128$ byte ngay trên thiết bị.

<!--en:8680a8c1-->
- **Trạng thái tham số gọn nhẹ:** Ở mức $16\text{ B/param}$, trạng thái AdamW của $19\text{M}$ tham số chỉ chiếm $0.3\text{ GiB}$, không cần tích lũy gradient hay phân mảnh FSDP.

<!--en:d5793cd5-->
- **Đo đa cửa sổ có đồng bộ (`tokens_per_second`):** Chạy $20$ bước khởi động tiếp nối bởi $3$ cửa sổ bấm giờ gồm $50$ bước nằm giữa các rào chắn đồng bộ thiết bị, báo cáo trung vị $\text{tokens/s}$, hệ số tăng tốc từng chặng và độ phân tán cửa sổ ($\textrm{range}/\textrm{median}$).

<!--en:685a067c-->
- **Cổng kiểm tra tính đúng đắn trước khi bấm giờ:** Mọi bậc tối ưu đều kiểm định sự tương đồng số học (`allclose` trên logit hoặc cập nhật trọng số) trước khi bước vào bài đo chuẩn.

<!--en:146c8788-->
::: {.slide title="Dùng kết quả đo vết trước để chặn trên mức tăng tốc kế tiếp"}

<!--en:82dd7802-->
[Phương pháp dự đoán]{.kicker}

<!--en:bbba3651-->
- **Cận điều phối máy chủ và hợp nhất:** Loại bỏ khe hở khởi chạy nhàn rỗi có mức tăng tốc bị chặn bởi $t_{\textrm{step}}/t_{\textrm{busy}}$, trong khi hợp nhất các kernel ngoài nhân ma trận ($t_{\textrm{other}}$) bị chặn bởi $t_{\textrm{step}}/t_{\textrm{products}}$.

<!--en:81b2f320-->
- **Độ chính xác (`tf32` $\to$ `bf16`):** Khi GEMM chiếm tỷ phần $f$ của bước, nhân đôi tốc độ GEMM mang lại mức tăng tốc $\ge \frac{1}{1 - f/2}$ (lên tới $2.0\times$ khi lưu lượng kích hoạt cũng giảm một nửa).

<!--en:28ab3e72-->
- **Chọn cỡ batch và tính lại kích hoạt:** Tăng $B \to 8B$ chỉ khấu hao phần công việc cố định $40\text{ B/param}$ ($\le 1.05\times$), trong khi tính lại kích hoạt tốn thêm $+2N\text{ FLOPs/tok}$ ($\ge 0.75\times$).

<!--en:fc6fa6e9-->
::: {.slide title="Bậc 0 (cơ sở): đo vết bước fp32 tức thì" only="pytorch"}

<!--en:0605a104-->
[Kết quả đo vết cơ sở]{.kicker}

<!--en:dda1a5a5-->
Đo vết cấu hình cơ sở `float32` tức thì (nhân ma trận `tf32`, AdamW hợp nhất) ở kích thước batch $64$ ($8{,}192$ token/bước) chỉ rõ $\sim 25\text{ ms}$ đã đi đâu:

<!--en:7fb32258-->
- **Chẩn đoán:** GPU bận gần như $100\%$ thời lượng bước $25\text{ ms}$ (không bị nghẽn bởi điều phối), với các phép nhân ma trận chiếm $\sim 64\%$ ($15.6\text{ ms}$) và các kernel chuẩn hóa/theo từng phần tử ngắn bị giới hạn băng thông chiếm $\sim 36\%$ còn lại ($8.8\text{ ms}$).

<!--en:a4a97a53-->
- **Cận Amdahl cho biên dịch:** Ngay cả khi hợp nhất và đồ thị CUDA xóa sạch *mọi* kernel ngoài nhân ma trận cùng khe hở khởi chạy, bước huấn luyện tối đa chỉ co được từ $25\text{ ms} \to 15.6\text{ ms}$ (**tăng tốc $\le 1.6\times$**).

<!--en:a3489b5a-->
::: {.slide title="Bậc 0 (cơ sở): đo vết bước fp32 đã biên dịch JIT" only="jax"}

<!--en:0605a104-2-->
[Kết quả đo vết cơ sở]{.kicker}

<!--en:91fc2468-->
Trong JAX, hàm `train_step` cơ sở vốn đã được biên dịch bằng `nnx.jit`, nên XLA đã hợp nhất sẵn các chuỗi theo từng phần tử:

<!--en:7e984dcb-->
- **Chẩn đoán:** GPU bận trong $98\%$ của bước dài $\sim 24\text{ ms}$, với các phép nhân ma trận chiếm $\sim 65\%$ còn các kernel hợp nhất của XLA (cộng với cơ chế chú ý XLA chưa hợp nhất) chiếm $\sim 35\%$.

<!--en:53786ec2-->
- **Cận Amdahl cho việc gỡ bỏ chi phí máy chủ:** Vì lúc này thiết bị chỉ chờ máy chủ trong $2\%$ thời lượng bước nên giảm công việc điều phối Python **tối đa chỉ tăng được $2\%$** ngay tại bậc này, dù việc loại bỏ nó giúp ngăn điều phối máy chủ làm nghẽn các bậc sau khi thời gian thiết bị co nhỏ.

<!--en:bab59cb4-->
::: {.slide title="Bậc 1: hợp nhất Inductor và phát lại đồ thị CUDA" only="pytorch"}

<!--en:30e3014a-->
[Trình biên dịch và phát lại]{.kicker}

<!--en:c5f8198c-->
Ta biên dịch mô hình bằng `torch.compile(model, dynamic=False, mode='reduce-overhead')`, kết hợp hợp nhất toán tử của Inductor với phát lại đồ thị CUDA kích thước tĩnh:

<!--en:b54fa128-->
- **Kết quả (tăng tốc $1.16\times$):** Các logit khớp tới mức $1.5 \times 10^{-5}$; hợp nhất gọt bớt $2.2\text{ ms}$ ở các kernel ngoài nhân ma trận ($24.5 \to 22.3\text{ ms}$) và đồ thị CUDA khép lại $\sim 1\text{ ms}$ khe hở khởi chạy giữa các kernel.

<!--en:10160fb3-->
::: {.slide title="Bậc 1: loại bỏ phép duyệt PyTree bằng jit_partial" only="jax"}

<!--en:3110f490-->
[Loại bỏ chi phí điều phối máy chủ]{.kicker}

<!--en:6cffac25-->
Bấm giờ một lời gọi rỗng qua `nnx.jit` cho thấy việc duyệt đồ thị tham chiếu Python của `nnx.Module` và `nnx.Optimizer` tốn gần **$9\text{ ms}$ thời gian CPU mỗi bước** – sở dĩ bị che khuất chỉ vì bước chạy trên GPU dài $24\text{ ms}$:

<!--en:768fbf32-->
- **`nnx.jit_partial(..., graph=False)`:** Ràng buộc trạng thái mô hình và bộ tối ưu một lần ở chế độ cây để mỗi bước chỉ truyền vào minibatch `(X, Y)`, cắt giảm điều phối máy chủ từ $\sim 9\text{ ms}$ xuống $0.23\text{ ms}$ (tăng $\sim 1\%$ thông lượng ngay lúc này và gỡ bỏ mức sàn máy chủ $9\text{ ms}$ cho mọi bậc kế tiếp).

<!--en:356278b0-->
::: {.slide title="Kết quả đo vết sau bậc 1: các phép nhân ma trận chiếm hai phần ba"}

<!--en:9dbfbf5d-->
[Lần đo vết thứ hai]{.kicker}

<!--en:9360717d-->
Đo vết bước huấn luyện sau bậc 1 cho thấy GPU bận $99\text{--}100\%$ thời lượng bước, với các phép nhân ma trận tiêu thụ $f \approx 65\text{--}71\%$ thời gian thiết bị:

<!--en:cc2e20e9-->
- **Dự đoán cho bậc 2 (độ chính xác hỗn hợp `bfloat16`):** Chuyển các phép GEMM trên Tensor Core từ `tf32` ($82.6\text{ TFLOP/s}$) sang `bfloat16` ($165.2\text{ TFLOP/s}$) giúp giảm một nửa thời gian nhân ma trận.

<!--en:6ef42472-->
- **Các cận lý thuyết:** Nếu *chỉ* riêng các phép nhân ma trận ($f \approx 0.68$) tăng gấp đôi tốc độ, mức tăng tốc là $\frac{1}{1 - f/2} \approx \mathbf{1.52\times}$; nếu các kernel ngoài nhân ma trận cũng giảm một nửa lưu lượng bộ nhớ nhờ di chuyển kích hoạt 2 byte, mức tăng tốc sẽ tiệm cận **$2.0\times$**.

<!--en:150996e3-->
::: {.slide title="Bậc 2: độ chính xác hỗn hợp bf16 tăng tốc bước chạy 1.75×" only="pytorch"}

<!--en:cdef7d8b-->
[Giảm độ chính xác]{.kicker}

<!--en:33aebc4e-->
Bật `torch.autocast('cuda', torch.bfloat16)` chạy các tầng tuyến tính và FlashAttention hợp nhất (`F.scaled_dot_product_attention`) ở `bfloat16` trong khi giữ trọng số gốc, các tầng chuẩn hóa, luồng phần dư và hàm mất mát ở `float32`:

<!--en:191eb09d-->
- **Vì sao $1.74\times$ nằm gọn trong khoảng $[1.55\times, 2.0\times]$:** Các logit khớp trong phạm vi $0.2\%$ (đạt cổng kiểm tra $< 1\%$). Mức tăng tốc vượt cận chỉ tính riêng nhân ma trận $1.55\times$ vì các phép GEMM ở `bfloat16` đạt hiệu suất Tensor Core cao hơn `tf32` và các kernel hợp nhất trung gian di chuyển tensor `bfloat16` 2 byte thay vì tensor `float32` 4 byte.

<!--en:ef455a2d-->
::: {.slide title="Vì sao bf16 vượt qua cận Amdahl nếu chỉ tính nhân ma trận" only="pytorch"}

<!--en:1b42d278-->
[Độ chính xác và băng thông]{.kicker}

<!--en:b257f906-->
Phân rã mức tăng tốc $1.75\times$ từ `torch.autocast('cuda', torch.bfloat16)` làm nổi bật cách giảm độ chính xác tăng tốc đồng thời cả hai chế độ trên mô hình roofline:

<!--en:f8ce5e5f-->
- **Kernel giới hạn bởi tính toán (GEMM và FlashAttention):** Thông lượng đỉnh Tensor Core tăng gấp đôi từ $82.6 \to 165.2\text{ TFLOP/s}$, đồng thời toán hạng 16-bit nhỏ hơn giúp giảm áp lực lên tệp thanh ghi và xung đột ngân hàng bộ nhớ chia sẻ.

<!--en:98cdb17f-->
- **Kernel giới hạn bởi băng thông (SwiGLU, embedding quay, thao tác khung nhìn):** Giảm một nửa kích thước phần tử kích hoạt từ $4\text{ B} \to 2\text{ B}$ cắt giảm một nửa lưu lượng đọc/ghi DRAM cho mọi tensor trung gian giữa các phép chiếu tuyến tính.

<!--en:31c9f879-->
- **Những phần giữ ở `float32` (ngăn đạt trọn $2.0\times$):** Trọng số gốc, gradient, các mômen AdamW ($28\text{ B/param}$), phép thu gọn RMSNorm, phép cộng luồng phần dư và xác suất logarit của entropy chéo vẫn giữ ở 32-bit để đảm bảo ổn định số học.

<!--en:b5d11595-->
::: {.slide title="Bậc 2a: độ chính xác hỗn hợp bf16 tăng tốc nhân ma trận 1.45×" only="jax"}

<!--en:cdef7d8b-2-->
[Giảm độ chính xác]{.kicker}

<!--en:d3d90e17-->
Áp dụng `d2l.to_bf16` đặt `dtype=jnp.bfloat16` trên toàn bộ các phép chiếu tuyến tính trong khi giữ tham số gốc, tầng chuẩn hóa, embedding và luồng phần dư ở `float32`:

<!--en:cac5dbca-->
- **Vì sao riêng `bf16` chỉ đạt $1.45\times$ (khớp cận chỉ tính nhân ma trận $1.48\times$):** `jax.nn.dot_product_attention` mặc định dùng bản lập trình XLA hiện thực hóa toàn bộ ma trận chú ý $T \times T$ ra DRAM.

<!--en:0815153d-->
::: {.slide title="Bậc 2b: FlashAttention hợp nhất của cuDNN cộng thêm 1.35×" only="jax"}

<!--en:a672c839-->
[Chú ý ngay trên chip]{.kicker}

<!--en:6cf45914-->
Khi Q, K và V đã ở dạng `bfloat16` 16-bit, ta có thể chuyển `jax.nn.dot_product_attention` sang kernel FlashAttention hợp nhất của cuDNN (`implementation='cudnn'`), chia ô lát phép chú ý ngay trong SRAM trên chip mà không ghi ma trận điểm số $T \times T$ ra DRAM:

<!--en:d7abde49-->
- **Tổng mức tăng kết hợp `bf16` + FlashAttention ($\approx 1.96\times$):** Xóa bỏ lưu lượng ma trận chú ý ngoài chip giúp tăng tốc bước chạy thêm **$1.35\times$**, đưa mức tăng tốc tích lũy của độ chính xác + chú ý lên gần $2\times$.

<!--en:25a9ab6c-->
::: {.slide title="Bậc 3: mở rộng minibatch lên 512 cửa sổ"}

<!--en:05d74ae3-->
[Khấu hao công việc cố định]{.kicker}

<!--en:baa2b45f-->
Vì GPU vốn đã bận $100\%$, việc tăng kích thước batch gấp $8\times$ từ $64 \to 512$ cửa sổ ($65{,}536$ token/bước) chỉ có thể khấu hao phần việc trên thiết bị tỷ lệ theo số lượng tham số $N = 19\text{M}$ thay vì số lượng token $n$:

<!--en:b31a5396-->
- **Lưu lượng bộ nhớ cố định mỗi bước ($40\text{ B/param} = 0.76\text{ GB}$):** AdamW hợp nhất đọc/ghi $28\text{ B/param}$ (trọng số, gradient và hai mômen ở `fp32`) còn độ chính xác hỗn hợp ép kiểu trọng số/gradient giữa `fp32` và `bf16` ($12\text{ B/param}$), tốn $\sim 0.75\text{ ms}$ ở băng thông $1\text{ TB/s}$ ($\sim 6\%$ của bước batch-64 dài $12.5\text{ ms}$).

<!--en:9f9bf690-->
- **Dự đoán (tăng $\le 5\%$):** Khấu hao $7/8$ của $0.75\text{ ms}$ dự đoán mức tăng thông lượng vài phần trăm, đồng thời kéo dài bước lên $\sim 95\text{ ms}$ để phép allreduce đa GPU có thể mở rộng hiệu quả.

<!--en:9c4a6f4d-->
::: {.slide title="Kết quả đo vết ở batch 512: 60% nhân ma trận, 40% lưu lượng bộ nhớ"}

<!--en:8f9e500b-->
[Lần đo vết thứ ba]{.kicker}

<!--en:d35547f2-->
Ở kích thước batch $512$, bộ nhớ kích hoạt tiêu thụ $\sim 8\text{ GiB}$ (vẫn để trống hai phần ba dung lượng GPU $24\text{ GiB}$), và kết quả đo vết thể hiện trạng thái cân bằng cuối cùng trên một GPU đơn:

<!--en:13bde0bc-->
- **Thời gian đi về đâu:** GPU bận suốt $100\%$ của bước dài $\sim 91\text{--}100\text{ ms}$; các phép nhân ma trận và chú ý hợp nhất chiếm **$\sim 57\text{--}60\%$** thời lượng bước, trong khi các kernel hợp nhất giới hạn băng thông (RMSNorm, SwiGLU, RoPE và ép kiểu `fp32`/`bf16`) chiếm **$\sim 40\%$** còn lại.

<!--en:eb46cc5a-->
::: {.slide title="Kiểm thử nhánh phụ: dự đoán chi phí lưu checkpoint kích hoạt"}

<!--en:af7c9de0-->
[Dự đoán lưu checkpoint kích hoạt]{.kicker}

<!--en:747a1da8-->
Dù kích thước batch $512$ nằm vừa dễ dàng trong $24\text{ GiB}$, chuyện gì sẽ xảy ra nếu ta bật lưu checkpoint kích hoạt theo từng khối (nhánh `kept=False`)? Ta có thể chặn tỷ lệ thông lượng giữ lại theo hai cách:

<!--en:bb2f7699-->
1. **Theo phép đếm FLOP:** Tính lại lượt truyền xuôi của mỗi khối trong quá trình lan truyền ngược làm tăng số học khối từ $6N \to 8N\text{ FLOPs/token}$, dự đoán giữ được $6/8 = \mathbf{0.75\times}$ thông lượng.

<!--en:1ec3079a-->
2. **Theo thời gian truyền xuôi độc lập ($t_{\textrm{fwd}}$):** Bấm giờ riêng lượt truyền xuôi dự đoán mức thông lượng $\frac{1}{1 + t_{\textrm{fwd}} / t_{\textrm{step}}} \approx \mathbf{0.76\text{--}0.77\times}$.

<!--en:5ddd43a2-->
::: {.slide title="Đo lưu checkpoint kích hoạt: tính lại có hợp nhất vượt mức sàn"}

<!--en:4e066523-->
[Kết quả đo lưu checkpoint kích hoạt]{.kicker}

<!--en:a8256335-->
Bọc cả 6 khối Transformer trong `Checkpointed` giúp cắt giảm hai phần ba bộ nhớ kích hoạt ($7\text{--}9\text{ GiB} \to 2.6\text{--}3.2\text{ GiB}$) trong khi vẫn giữ được **$0.79\text{--}0.85\times$** thông lượng – vượt cả cận FLOP $0.75\times$ lẫn cận bấm giờ truyền xuôi $0.77\times$:

<!--en:8560b614-->
- **Vì sao tính lại tốn ít chi phí hơn một lượt truyền xuôi độc lập:** Dù các phép nhân ma trận trong khối phải chạy lại toàn bộ ($+14\text{ ms}$), trình biên dịch đã hợp nhất trực tiếp các kernel theo từng phần tử được tính lại (SwiGLU, RoPE, chuẩn hóa) vào những kernel truyền ngược tiêu thụ chúng, tiết kiệm phần lớn khoản $13\text{ ms}$ lưu lượng DRAM độc lập.

<!--en:9f9d86d2-->
::: {.slide title="Thác tích lũy trên một GPU đơn: tăng tốc ~2×, đạt 45–50% MFU"}

<!--en:432b13ec-->
[Kết quả trên một GPU đơn]{.kicker}

<!--en:9b18928c-->
Tổng hợp tất cả các bậc tối ưu trên một GPU đơn đặt cạnh nhau giúp quy đổi thông lượng token sang số `TFLOP/s` đạt được ($6N\text{ FLOPs/token}$) và **hiệu suất sử dụng FLOP của mô hình** ($\textrm{MFU} = \textrm{achieved FLOP/s} / 165.2\text{ TFLOP/s}$):

<!--en:3188afaf-->
- **Kết luận chính:** Các tối ưu hóa tích lũy trên một GPU đơn **nhân đôi thông lượng ($\sim 2.0\text{--}2.1\times$)**, đạt **$\sim 45\text{--}50\%$ MFU** trên RTX 4090 – chủ yếu nhờ Tensor Core `bfloat16` cùng hợp nhất toán tử và cơ chế chú ý.

<!--en:cc46e389-->
::: {.slide title="Dự đoán khả năng mở rộng đa GPU từ thời gian bước và đường truyền"}

<!--en:d023c261-->
[Mô hình chi phí song song dữ liệu]{.kicker}

<!--en:fd3e0741-->
- **Chi phí allreduce cố định cho $76\text{ MB}$:** Qua bus PCIe trung chuyển máy chủ ($\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$), đồng bộ $19\text{M}$ gradient `fp32` tốn $31\text{ ms}$ ($k=2$) và $47\text{ ms}$ ($k=4$).

<!--en:06b282ed-->
- **Hai dự đoán trái dấu:** Ở batch $64$ ($t_{\textrm{step}}(1) \approx 22\text{ ms} < 31\text{ ms}$), $k=2$ **chạy chậm lại** ($\sim 0.85\times$); ở batch $512$ ($t_{\textrm{step}}(1) \approx 95\text{ ms}$), $k=4$ đạt **$\approx 2.6\text{--}2.7\times$**.

<!--en:13e31eb0-->
::: {.slide title="Độ mở rộng thực đo: batch 64 chịu lỗ, batch 512 chạm mốc 3×"}

<!--en:f5d70ecf-->
[Kết quả đo đa GPU]{.kicker}

<!--en:de0b14f3-->
Chạy song song dữ liệu thực tế trên $k = 1, 2, 4$ GPU giúp kiểm nghiệm cả hai dự đoán trái dấu:

<!--en:c787a631-->
**Cả hai dự đoán đều nghiệm đúng:** Phép allreduce độc lập cho $76\text{ MB}$ đo được $31\text{ ms}$ ($k=2$) và $48\text{ ms}$ ($k=4$). Ở batch $64$, thêm GPU thứ hai làm huấn luyện chậm đi ($\sim 0.85\text{--}0.95\times$); ở batch $512$ với `bfloat16`, $4$ GPU đạt **$\sim 2.9\text{--}3.2\times$ thông lượng của một GPU đơn** ($\sim 1.9\text{--}2.3\text{M tokens/s}$, tức **gấp $6\text{--}7\times$ mức cơ sở trên một GPU**), trong đó cơ chế chồng lấp bucket ở lượt truyền ngược tạo ra phần biên độ vượt lên trên mức sàn không chồng lấp.

<!--en:31f4b0f0-->
::: {.slide title="Cổng kiểm định huấn luyện đầu-cuối: khớp hội tụ với bản cơ sở"}

<!--en:1b718c47-->
[Kiểm chứng số học]{.kicker}

<!--en:b3724792-->
Một bước trên GPU đơn nhanh gấp $2\times$ chỉ có giá trị nếu nó học ra cùng biểu diễn như cấu hình cơ sở `float32`. Ta huấn luyện hai mô hình khởi tạo giống hệt nhau (một dùng `baseline` và một dùng `final`, tức `+ batch 512` ở `bf16`) trên chính cùng $200$ minibatch gồm $512$ cửa sổ ($\sim 13\text{M}$ token, kèm 50 bước khởi động tốc độ học tuyến tính):

<!--en:cc303f68-->
- **Vượt qua cổng kiểm định:** Cả hai đường cong đều bắt đầu ở $\ln 256 \approx 5.55$, bám sát nhau trong phạm vi $0.05\text{ nats/byte}$ suốt $200$ bước và hội tụ về cùng mức mất mát kiểm định ($1.5\text{--}1.6$, thấp hơn nhiều so với ngưỡng bigram $2.45$).

<!--en:f8e15f48-->
::: {.slide title="Thông lượng so với thời gian đạt mức mất mát mục tiêu"}

<!--en:0724e344-->
[Lưu ý về tối ưu hóa]{.kicker}

<!--en:1b2049e1-->
- **Kích thước batch tới hạn ($b_{\textrm{noise}}$):** Huấn luyện ở kích thước batch $b$ đòi hỏi tổng cộng $E(b) = E_{\min}(1 + b/b_{\textrm{noise}})$ token để chạm tới một mức mất mát kiểm định mục tiêu.

<!--en:5c9e839a-->
- **Lợi suất giảm dần khi vượt quá $b_{\textrm{noise}}$:** Khi $b \gg b_{\textrm{noise}}$, các ước lượng gradient sạch hơn gần như chỉ tạo ra cùng một mức tiến triển tham số mỗi bước như các batch nhỏ hơn, dẫn tới cần tổng số token lớn hơn.

<!--en:439dbb09-->
- **Quy tắc hệ thống:** Các cải tiến tăng tốc giữ nguyên cỡ batch (`compile`, `bf16`, FlashAttention, song song dữ liệu mở rộng mạnh) luôn rút ngắn thời gian chạm mất mát mục tiêu; còn các thay đổi làm phình cỡ batch chỉ có lợi chừng nào $b \lesssim b_{\textrm{noise}}$.

<!--en:996ef7e6-->
::: {.slide title="Hạch toán từng mili-giây của bước cuối cùng"}

<!--en:3f4b8d66-->
[Hạch toán cuối cùng]{.kicker}

<!--en:3d782c87-->
Chuẩn hóa các kết quả đo vết kernel về số mili-giây trên mỗi $8{,}192$ token giúp hạch toán từng mili-giây của bước cơ sở và bước cuối cùng đối chiếu với thời gian đỉnh lý tưởng của Tensor Core ($5.7\text{ ms}$ ở `bf16`, $11.3\text{ ms}$ ở `tf32`):

<!--en:b86ac196-->
- **Vì sao bước cuối cùng chạy ở $\sim 45\text{--}50\%$ MFU ($11.4\text{--}12.5\text{ ms}$ so với $5.7\text{ ms}$ lý tưởng):**
  - **Các phép nhân ma trận ($\sim 7\text{ ms}$):** Chạy ở mức **$> 80\%$ đỉnh phần cứng $5.7\text{ ms}$** trong khi gánh vác $> 99\%$ toàn bộ khối lượng số học.
  - **Các kernel giới hạn băng thông ($\sim 5\text{ ms}$):** Các tầng chuẩn hóa, SwiGLU, RoPE, ép kiểu và AdamW thực hiện $< 1\%$ số FLOP nhưng ngốn **$\sim 40\%$ thời gian bước** để di chuyển các byte qua DRAM.

<!--en:a2c01b60-->
::: {.slide title="Kiểm tra khái niệm: cận Amdahl, khả năng mở rộng và bước kế tiếp"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:fca6ba74-->
Hãy dùng bảng hạch toán mili-giây cuối cùng ($7\text{ ms}$ cho nhân ma trận sát đỉnh `bf16` + $5\text{ ms}$ cho các kernel ngoài nhân ma trận giới hạn băng thông $= 12\text{ ms}$ trên mỗi $8{,}192$ token) để trả lời ba câu hỏi:

<!--en:79c0bc38-->
1. Giả sử ta chuyển các phép nhân ma trận từ `bfloat16` ($165\text{ TFLOP/s}$) sang `fp8` ($330\text{ TFLOP/s}$), cắt giảm một nửa thời gian nhân ma trận từ $7\text{ ms} \to 3.5\text{ ms}$ trong khi giữ nguyên $5\text{ ms}$ của các kernel ngoài nhân ma trận. Hệ số tăng tốc của toàn bước là bao nhiêu?

<!--en:1e38a92b-->
2. Ngược lại, giả sử các siêu kernel viết tay chuyên biệt hợp nhất và xóa sạch *toàn bộ* $5\text{ ms}$ lưu lượng bộ nhớ ngoài nhân ma trận trong khi các phép nhân ma trận `bfloat16` vẫn giữ ở $7\text{ ms}$. Hệ số tăng tốc của toàn bước là bao nhiêu?

<!--en:3beb5653-->
3. Cần điều kiện gì để đạt thêm **mức tăng tốc $2\times$ nữa trên một GPU đơn** ($12\text{ ms} \to 6\text{ ms}$)?

<!--en:557b98b6-->
**Đáp án:**

<!--en:8315a2cc-->
1. **Chỉ dùng nhân ma trận `fp8`:** Thời gian bước giảm từ $12\text{ ms} \to 3.5 + 5.0 = 8.5\text{ ms}$, tức tăng tốc **$12 / 8.5 \approx 1.41\times$** (thấp hơn xa mức $2\times$).

<!--en:2c0988c6-->
2. **Chỉ xóa toàn bộ kernel ngoài nhân ma trận:** Thời gian bước giảm từ $12\text{ ms} \to 7.0\text{ ms}$, tức tăng tốc **$12 / 7.0 \approx 1.71\times$** (cũng chưa tới $2\times$).

<!--en:ef94fe5f-->
3. **Bắt buộc phải thực hiện đồng thời cả hai:** Vì bước $12\text{ ms}$ đang chia thành $58\%$ giới hạn tính toán ($7\text{ ms}$) và $42\%$ giới hạn băng thông ($5\text{ ms}$), muốn cắt một nửa xuống $6\text{ ms}$ thì cần **cả** nhân ma trận `fp8` nhanh hơn ($7 \to 3.5\text{ ms}$) **lẫn** lưu lượng bộ nhớ kích hoạt hẹp hơn/hợp nhất sâu hơn ($5 \to 2.5\text{ ms}$).

<!--en:b533abd1-->
::: {.slide title="Tóm tắt: tối ưu hóa Transformer từng bước" only="pytorch"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:4490ca8b-->
| Bậc tối ưu hóa | Nút thắt mục tiêu | Dự đoán Amdahl | Mức tăng đo được | Tăng tốc tích lũy / MFU |

<!--en:ae2491a1-->
| **0. Cơ sở (`fp32`/`tf32`)** | Tham chiếu ($26\text{ ms}$ / $8192$ tok) | — | $1.00\times$ | $1.00\times$ ($\sim 22\%$ MFU) |

<!--en:cc89345a-->
| **1. `torch.compile`** | Lưu lượng ngoài nhân ma trận và điều phối máy chủ | $\le 1.6\times$ | $1.16\times$ | $1.16\times$ ($\sim 25\%$ MFU) |

<!--en:b0f8332c-->
| **2. `bf16` (đã bật sẵn FlashAttention)** | GEMM trên Tensor Core | $1.5\text{--}2.0\times$ | $1.74\times$ | $\approx 2.0\times$ ($\sim 44\%$ MFU) |

<!--en:e2f24d11-->
| **3. Batch $64 \to 512$** | Công việc cố định $40\text{ B/param}$ mỗi bước ($0.75\text{ ms}$) | $\approx 1.05\times$ | $1.02\times$ | **$\approx 2.1\times$ ($\sim 45\%$ MFU)** |

<!--en:79ab3dbb-->
| **Nhánh phụ: lưu checkpoint kích hoạt** | Bộ nhớ kích hoạt ($8.6 \to 3.2\text{ GiB}$) | $\ge 0.77\times$ | $0.85\times$ | Tiết kiệm bộ nhớ (không giữ) |

<!--en:d097122b-->
| **4. Song song dữ liệu 4 GPU** | Trần một GPU ($48\text{ ms}$ allreduce) | $\approx 2.7\times$ (batch 512) | **$\approx 2.9\times$** so với 1 GPU | **$\approx 6\times$ so với cơ sở 1 GPU** |

<!--en:d26f54f7-->
::: {.slide title="Tóm tắt: tối ưu hóa Transformer từng bước" only="jax"}

<!--en:c5a222f8-2-->
[Các ý chính]{.kicker}

<!--en:4490ca8b-2-->
| Bậc tối ưu hóa | Nút thắt mục tiêu | Dự đoán Amdahl | Mức tăng đo được | Tăng tốc tích lũy / MFU |

<!--en:6ff94da4-->
| **0. Cơ sở (`fp32`/`tf32`)** | Tham chiếu ($24\text{ ms}$ / $8192$ tok) | — | $1.00\times$ | $1.00\times$ ($\sim 23\%$ MFU) |

<!--en:b76bb8c8-->
| **1. `jit_partial`** | Điều phối từ máy chủ | $1.02\times$ | $1.01\times$ | $1.01\times$ ($\sim 24\%$ MFU) |

<!--en:df8dda23-->
| **2. `bf16` + chú ý hợp nhất** | GEMM trên Tensor Core và chú ý $T \times T$ | $1.5\text{--}2.0\times$ | $1.45\times$, rồi $1.35\times$ | $\approx 2.0\times$ ($\sim 47\%$ MFU) |

<!--en:6c871822-->
| **3. Batch $64 \to 512$** | Công việc cố định $40\text{ B/param}$ mỗi bước ($0.75\text{ ms}$) | $\approx 1.05\times$ | $1.06\times$ | **$\approx 2.1\times$ ($\sim 50\%$ MFU)** |

<!--en:634cb76f-->
| **Nhánh phụ: lưu checkpoint kích hoạt** | Bộ nhớ kích hoạt ($7.4 \to 2.6\text{ GiB}$) | $\ge 0.76\times$ | $0.79\times$ | Tiết kiệm bộ nhớ (không giữ) |

<!--en:37d80bd8-->
| **4. Song song dữ liệu 4 GPU** | Trần một GPU ($48\text{ ms}$ allreduce) | $\approx 2.6\times$ (batch 512) | **$\approx 3.2\times$** so với 1 GPU | **$\approx 7\times$ so với cơ sở 1 GPU** |
