<!--en:6d566a4e-->
# Phục vụ mô hình

<!--en:d8564eaf-->
Các mô hình ngôn ngữ từ đầu sách tới giờ chỉ sinh văn bản bên trong notebook, xử lý từng prompt một cho đúng người vừa bấm chạy ô mã. Bây giờ hãy hình dung một trăm đồng nghiệp gửi yêu cầu truy vấn tới cùng mô hình ngôn ngữ đó bất cứ lúc nào họ muốn. Nếu GPU trả lời tuần tự từng người một với hai giây mỗi yêu cầu, người thứ một trăm sẽ phải đợi hơn ba phút. Điều gì cần thay đổi khi chuyển từ gọi thử một mô hình sang phục vụ mô hình đó như một dịch vụ?

<!--en:4b845d92-->
Phục vụ mô hình (model serving) buộc một bộ tăng tốc xử lý đồng thời nhiều yêu cầu cùng lúc. Quá trình sinh mỗi token đều phải đọc trọng số và bộ nhớ đệm KV từ bộ nhớ (:numref:`sec_hardware_buyers`). Vì mọi yêu cầu đều dùng chung bộ trọng số của mô hình, một động cơ suy luận tiến thêm một bước cho nhiều yêu cầu cùng lúc sẽ chỉ cần đọc bộ trọng số đúng một lần cho tất cả, miễn là bộ nhớ chứa đủ bộ nhớ đệm của mọi yêu cầu đang hoạt động. Ta sẽ khởi đầu từ các chỉ số độ trễ mà người dùng trực tiếp cảm nhận, khảo sát các động cơ cục bộ và máy chủ tính đến tháng 11 năm 2026, rồi giải thích những kỹ thuật cốt lõi giúp chúng đạt tốc độ cao.

<!--en:8e52e143-->
## Khối lượng công việc và các thước đo độ trễ

<!--en:94a4c9ff-->
Người dùng một trợ lý trò chuyện nhận thấy rõ hai khoảng trễ: thời gian chờ trước khi từ đầu tiên hiện ra và nhịp chảy của các từ nối tiếp theo sau. Khoảng trễ thứ nhất là **thời gian tới token đầu tiên** (TTFT), tính từ lúc yêu cầu vừa gửi tới. Trên một máy chủ đang rảnh, đại lượng này chủ yếu do giai đoạn *prefill* quyết định – xử lý song song toàn bộ các token của prompt và bị giới hạn bởi năng lực tính toán. Khoảng trễ thứ hai là **thời gian trên mỗi token đầu ra** (TPOT), do giai đoạn *giải mã* quyết định – mỗi bước sinh thêm một token cho từng chuỗi và bị giới hạn bởi băng thông bộ nhớ. Thông lượng tổng (tổng số token sinh ra mỗi giây gộp trên mọi người dùng) luôn đứng ở thế đánh đổi với cả hai chỉ số độ trễ này.

<!--en:776644ad-->
![Giai đoạn prefill prompt chạy song song và thường nặng về tính toán; giai đoạn giải mã tự hồi quy tiến từng token một trên mỗi chuỗi và gây áp lực lên tốc độ di chuyển dữ liệu trong bộ nhớ.](../img/tools-prefill-decode.svg)

<!--en:bb6f6412-->
Con số nào quan trọng hơn phụ thuộc vào đặc thù khối lượng công việc, và chính khối lượng công việc sẽ định đoạt công cụ phù hợp:

<!--en:112f3221-->
:Các dạng khối lượng công việc phục vụ mô hình và điểm khởi đầu gợi ý (tính đến tháng 11 năm 2026)

<!--en:8d76a1b1-->
| Khối lượng công việc | Mục tiêu tối ưu | Công cụ khởi đầu |

<!--en:763f96de-->
| Trợ lý cá nhân trên máy riêng | sự đơn giản, quyền riêng tư | Ollama / LM Studio (llama.cpp), MLX trên máy Mac |

<!--en:4f415ada-->
| Chấm điểm theo lô ngoại tuyến | thông lượng trên mỗi đô la | chế độ ngoại tuyến của vLLM |

<!--en:10d53be5-->
| API cho một ứng dụng đơn lẻ | dễ vận hành | vLLM đặt sau một proxy xác thực gọn nhẹ |

<!--en:72e8b470-->
| Dịch vụ đa người dùng / tác nhân | thông lượng hữu ích dưới ràng buộc SLO | vLLM hoặc SGLang, sau đó tới NVIDIA Dynamo khi mở rộng quy mô |

<!--en:1776ee70-->
| Thông lượng cực đại trên dàn GPU NVIDIA cố định | thông lượng trên mỗi GPU | TensorRT-LLM |

<!--en:179436d5-->
Mục tiêu mức dịch vụ (SLO) đặt ra ngưỡng độ trễ cam kết, chẳng hạn TTFT dưới 1 s. Khi vận hành thực tế, thước đo quyết định là *thông lượng hữu ích* (goodput) – tốc độ hoàn tất những yêu cầu đồng thời thỏa mãn ngưỡng độ trễ đề ra. Tình trạng quá tải có thể đẩy thông lượng thô lên cao trong khi thông lượng hữu ích sụp đổ về không, bởi các yêu cầu bị dồn ứ trong hàng đợi cho tới khi trễ hạn hàng loạt.

<!--en:f9145fc0-->
## Phục vụ cục bộ

<!--en:8aed1fd9-->
Trên máy tính xách tay hoặc máy trạm chỉ có một người dùng duy nhất, câu hỏi gói gọn ở việc mô hình có nhét vừa bộ nhớ không và trả lời nhanh tới mức nào. Phần lớn công cụ suy luận cục bộ dựa trên **llama.cpp** cùng định dạng tệp **GGUF** của nó, và các kho cộng đồng thường xuyên phát hành sẵn bản chuyển đổi GGUF của những mô hình trọng số mở. Người dùng thường tiếp cận llama.cpp thông qua một lớp bọc tiện lợi:

<!--en:aff32ff0-->
* **Ollama** xây dựng trên nền llama.cpp và tận dụng thêm cả MLX trên chip Apple silicon. Lệnh `ollama run qwen3:8b` tải về, lưu đệm và phục vụ mô hình ngay qua một API tương thích chuẩn OpenAI tại `http://localhost:11434/v1`.

<!--en:3137bd3e-->
* **LM Studio** đặt cùng các động cơ suy luận đó phía sau giao diện đồ họa trực quan, cho phép điều chỉnh chi tiết tỷ lệ phần mô hình được đẩy sang GPU.

<!--en:ea40b5fd-->
* **MLX** là framework mảng của Apple. Gói `mlx-lm` chạy và tinh chỉnh mô hình trực tiếp trên Apple silicon, cùng tổ chức `mlx-community` trên Hugging Face phát hành hàng nghìn mô hình đã chuyển đổi sẵn.

<!--en:7bed0d9f-->
Các mức lượng tử hóa GGUF thông dụng gồm `Q4_K_M` (khoảng 4.9 bit mỗi trọng số), `Q5_K_M` (khoảng 5.7) và `Q8_0` (khoảng 8.5). Với 8.2 tỷ tham số của Qwen3-8B, định dạng `Q4_K_M` chiếm $8.2 \times 10^9 \times 4.9 / 8
\approx 5.0$ GB, sát với dung lượng tải về 5.2 GB của gói `qwen3:8b` trên Ollama. Con số 4.9 bit được đo trên Llama 3.1 8B, bởi `Q4_K_M` giữ lại một tỷ lệ tensor nhất định (tùy kiến trúc mô hình) ở độ chính xác cao hơn. Bộ nhớ đệm cho ngữ cảnh đầy đủ 32 768 token ở định dạng bf16 sẽ tiêu tốn thêm một khoản dung lượng gần tương đương như thế nữa. Các định dạng nhiều bit hơn thường giữ chất lượng mô hình tốt hơn; hãy đo kiểm trực tiếp trên tác vụ của bạn. Vì tốc độ giải mã tối đa bằng băng thông bộ nhớ chia cho số byte đọc mỗi token, mỗi bit tăng thêm đều tiêu tốn cả tốc độ lẫn dung lượng nhớ. Quy tắc kinh nghiệm phổ biến là ưu tiên chọn mô hình lớn nhất mà trọng số sau lượng tử hóa vẫn nằm vừa bộ nhớ kèm khoảng trống cho bộ nhớ đệm, rồi mới nâng lên định dạng nhiều bit nhất còn nhét vừa.

<!--en:ba7a933e-->
## Động cơ máy chủ

<!--en:2dd63b8c-->
### Động cơ mã nguồn mở và động cơ của NVIDIA

<!--en:518ac29a-->
Một máy chủ dùng chung đòi hỏi động cơ biết lập lịch xử lý gộp các yêu cầu cùng nhau. Trong nhóm máy chủ GPU mã nguồn mở, **vLLM** tích hợp sẵn gom batch liên tục, quản lý bộ nhớ đệm KV phân trang, lưu đệm tiền tố, song song tensor, hỗ trợ mô hình lượng tử hóa và máy chủ tương thích OpenAI chỉ trong một dòng lệnh:

<!--en:4c2eaadf-->
**SGLang** là người anh em sát sườn nhất với vLLM. Cơ chế *RadixAttention* :cite:`Zheng.Yin.Xie.ea.2024` của nó lưu giữ các khóa và giá trị đã tính trong một cây cơ số (radix tree) dùng chung xuyên suốt các yêu cầu, phát huy hiệu quả vượt trội khi nhiều yêu cầu chia sẻ tiền tố dài: hội thoại chung một prompt hệ thống, truy vấn tăng cường trên cùng bộ tài liệu hoặc cây lời gọi phân nhánh của tác nhân. Cả hai dự án đều tiến hóa rất nhanh và hỗ trợ nhiều dòng bộ tăng tốc; hãy đo hiệu năng thực tế cả hai trên đúng phân phối độ dài prompt và mức đồng thời của hệ thống trước khi chốt lựa chọn.

<!--en:469cf17d-->
Bộ công cụ của NVIDIA đánh đổi tính khả chuyển đa nền tảng để lấy mức tối ưu hóa sát phần cứng. **TensorRT-LLM** chạy mô hình trên PyTorch với các kernel tinh chỉnh riêng cho kiến trúc NVIDIA, giúp nâng thông lượng trạng thái ổn định đổi lại khâu thiết lập phức tạp hơn. **Dynamo** điều phối qua nhiều GPU và nhiều nút mạng, sử dụng vLLM, SGLang hoặc TensorRT-LLM làm tầng thực thi phía dưới. Nó tách riêng giai đoạn prefill và giai đoạn giải mã sang hai nhóm GPU độc lập, đồng thời định tuyến từng yêu cầu dựa trên tải hiện tại của tiến trình thợ cũng như tỷ lệ tiền tố mà tiến trình thợ đó đang lưu đệm sẵn. Những công cụ này phát huy giá trị ở quy mô trung tâm dữ liệu; còn khi chỉ vận hành vài GPU thì dùng riêng vLLM hoặc SGLang sẽ gọn nhẹ hơn nhiều.

<!--en:70576e59-->
### Giao diện API trình khách thống nhất

<!--en:31d9815b-->
Một ứng dụng không nên phải viết lại mã nguồn khi chuyển từ máy tính xách tay lên máy chủ. Rất nhiều công cụ kể trên đều lập trình theo chuẩn API hoàn thành hội thoại (chat completions) của OpenAI, nhờ vậy cùng một đoạn mã trình khách có thể trỏ tới Ollama cục bộ, máy chủ vLLM tự dựng hoặc nhà cung cấp thương mại chỉ bằng cách đổi URL cơ sở và tên mô hình:

<!--en:9bc909dd-->
Tuy nhiên, các máy chủ cùng chấp nhận một khuôn dạng yêu cầu vẫn có thể trả về kết quả khác nhau: quy tắc tách token, tham số lấy mẫu mặc định, mức hỗ trợ đầu ra có cấu trúc, hành vi truyền phát luồng (streaming) và cách kiểm đếm token đều có thể chênh lệch. Hãy duy trì một bộ kiểm thử tương thích nhỏ và chạy lại mỗi khi chuẩn bị hoán đổi động cơ phục vụ.

<!--en:d7830a37-->
## Kỹ thuật cốt lõi trong động cơ phục vụ

<!--en:fd3ff5d4-->
Bốn kỹ thuật có thể ghép nối với nhau dưới đây giải thích phần lớn tốc độ ấn tượng của các động cơ hiện đại.

<!--en:a5e13069-->
**Gom batch liên tục (continuous batching).** Một batch tĩnh buộc mọi yêu cầu phải chờ thành viên chậm nhất chạy xong. Ngược lại, gom batch liên tục cho phép kết nạp yêu cầu mới và cho ra những yêu cầu vừa hoàn tất ngay giữa các bước giải mã, giữ cho batch luôn gần đầy:

<!--en:62053be5-->
![Hai khe batch phục vụ các yêu cầu dài 5, 2, 7 và 3 token đầu ra như trong bộ lập lịch minh họa bên dưới. Gom batch tĩnh phải đệm mỗi batch theo thành viên dài nhất; gom batch liên tục lấp đầy ngay khe vừa trống ở bước kế tiếp và hoàn tất sau 9 bước thay vì 12.](../img/tools-continuous-batching.svg)

<!--en:08e1a195-->
Bộ lập lịch minh họa dưới đây tóm gọn ý tưởng cốt lõi chỉ trong vài dòng mã. Bài tập :exref:`ex_model-serving-arrivals` sẽ mở rộng nó với thời điểm yêu cầu đến ngẫu nhiên cùng ngân sách bộ nhớ hữu hạn:

<!--en:142f2586-->
**Bộ nhớ đệm KV phân trang (paged KV cache).** Bộ nhớ đệm KV của mỗi chuỗi đang hoạt động phình dần theo độ dài chuỗi. Cơ chế PagedAttention của vLLM :cite:`Kwon.Li.Zhuang.ea.2023` cấp phát vùng đệm này theo từng khối kích thước cố định – tương tự bộ nhớ ảo của hệ điều hành – qua đó triệt tiêu gần như hoàn toàn hiện tượng phân mảnh bộ nhớ từng kìm hãm kích thước batch trước đây. Hệ quả trực tiếp cho bài toán quy hoạch dung lượng: bộ nhớ GPU phải chứa đủ bộ trọng số *cộng với* vùng đệm của tất cả các chuỗi đang chạy đồng thời. Vì vậy, một mô hình chạy đơn lẻ rất nhẹ nhàng vẫn có thể tràn bộ nhớ khi số lượng truy vấn đồng thời tăng cao.

<!--en:ce8ea209-->
**Lưu đệm tiền tố (prefix caching).** Khi hai yêu cầu có chung phần tiền tố sau tách token (cùng prompt hệ thống, cùng tài liệu tham chiếu), các khóa và giá trị đã lưu đệm của phần tiền tố ấy chỉ cần tính một lần rồi tái sử dụng ngay:

<!--en:fd767b0c-->
![Bộ nhớ đệm tiền tố chỉ tái sử dụng trạng thái KV khi chuỗi token tiền tố khớp hệt nhau, sau đó mới tính riêng phần hậu tố khác biệt của từng yêu cầu.](../img/tools-prefix-cache.svg)

<!--en:a9671e2b-->
Một số dịch vụ API thương mại tính đơn giá rẻ hơn hẳn cho các token đầu vào trúng bộ nhớ đệm theo quy định riêng của từng hãng. Do đó, đặt phần nội dung ổn định dùng chung lên trước phần biến đổi của prompt vừa giúp tiết kiệm chi phí vừa rút ngắn thời gian prefill.

<!--en:761e9843-->
**Giải mã suy đoán và lượng tử hóa.** Trong giải mã suy đoán, một mô hình nháp nhỏ gọn đề xuất liền một lúc vài token để mô hình đích kiểm chứng song song chỉ trong một lượt truyền duy nhất. Kỹ thuật này tăng tốc đáng kể khâu giải mã khi phần lớn đề xuất được chấp nhận mà vẫn bảo toàn chính xác phân phối xác suất đầu ra của mô hình đích. Song song đó, lượng tử hóa cắt giảm trực tiếp số byte phải đọc ở mỗi bước giải mã: ít byte hơn trên mỗi trọng số đồng nghĩa nhiều token sinh ra hơn mỗi giây, cho tới khi chất lượng suy giảm ở các độ rộng bit quá thấp. Các thế hệ Tensor Core NVIDIA gần đây hỗ trợ phần cứng FP8 (từ kiến trúc Hopper và Ada trở đi) cùng NVFP4 (từ Blackwell trở đi), đồng thời vLLM và SGLang cũng nạp trực tiếp trọng số AWQ 4-bit. Ở môi trường cục bộ, các định dạng GGUF đảm nhiệm vai trò tương tự.

<!--en:b10e1541-->
## Vận hành thực tế

<!--en:f5398fb9-->
Một động cơ suy luận mở cổng lắng nghe vẫn còn thiếu các chốt kiểm soát mà một dịch vụ dùng chung bắt buộc phải có. Hãy đặt tầng xác thực, TLS và giới hạn tần suất truy cập trong một proxy đứng chắn phía trước động cơ, tuyệt đối không phơi trực tiếp cổng nội bộ của động cơ ra ngoài. Khâu kiểm soát thu nhận phải từ chối hoặc xếp hàng yêu cầu *trước khi* cạn bộ nhớ chứ không phải đợi tới lúc sập vì tràn bộ nhớ. Hãy lan truyền tín hiệu hủy từ phía trình khách để những lượt sinh văn bản đã bị người dùng bỏ dở ngừng tiêu tốn tài nguyên tính toán ngay lập tức. Hãy đo TTFT, TPOT và độ trễ đầu-cuối theo phân vị p50 và p95 dưới luồng yêu cầu đến sát thực tế, thay vì chỉ lấy trung bình trong một vòng lặp khép kín các trình khách giả lập. Tránh ghi nhật ký toàn văn prompt thô theo mặc định. Cuối cùng, hãy ghim đồng bộ phiên bản mô hình, bộ tách token, cấu hình lượng tử hóa và động cơ phục vụ cùng nhau: một máy chủ chạy nhanh hơn nhưng trả lời khác trước thực chất là một hệ thống khác, nên mọi đợt triển khai nâng cấp đều phải qua cổng kiểm định chất lượng tác vụ song hành với kiểm định độ trễ.

<!--en:e0a2b9d7-->
Đến đây bạn đã biết cách ước lượng xem một mô hình cùng vùng nhớ đệm của tập người dùng có nằm vừa trên một card hay không, cũng như nên thử động cơ phục vụ nào trước tiên. Riêng bài toán máy chủ nên thu nhận và sắp thứ tự yêu cầu ra sao khi chịu tải cao vẫn còn để ngỏ; các trình mô phỏng trong phần bài tập dưới đây sẽ đi sâu khám phá câu hỏi đó.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:bcb43b23-->
Độ trễ phục vụ mô hình tách thành hai nửa: giai đoạn prefill bị giới hạn bởi tính toán ấn định thời gian tới token đầu tiên (TTFT), còn giai đoạn giải mã bị giới hạn bởi băng thông bộ nhớ ấn định thời gian trên mỗi token đầu ra (TPOT); hãy chọn động cơ khớp với đặc thù tải, từ Ollama, LM Studio hoặc MLX trên máy cá nhân đến vLLM hoặc SGLang cho dịch vụ dùng chung và TensorRT-LLM kết hợp Dynamo trên dàn GPU NVIDIA quy mô lớn. Lượng tử hóa theo định dạng GGUF ở cục bộ và AWQ, FP8 hoặc NVFP4 trên máy chủ biến số byte trọng số tiết kiệm được thành tốc độ sinh token cao hơn trực tiếp cho tới khi chất lượng suy giảm ở độ rộng bit quá thấp. Các động cơ hiện đại kết hợp chặt chẽ gom batch liên tục, bộ nhớ đệm KV phân trang, lưu đệm tiền tố và giải mã suy đoán, trong đó cách sắp xếp thứ tự thành phần trong prompt phía trình khách quyết định trực tiếp lượng trạng thái tiền tố tái sử dụng được. Mặc dù API hoàn thành hội thoại tương thích OpenAI giữ cho mã trình khách khả chuyển giữa máy cục bộ và đám mây, những khác biệt tinh tế về hành vi vẫn đòi hỏi một bộ kiểm thử tương thích nhỏ trước khi chuyển đổi động cơ. Cuối cùng, dung lượng bộ nhớ phải gánh đồng thời bộ trọng số mô hình lẫn bộ nhớ đệm KV của mọi người dùng đang hoạt động, và hệ thống vận hành thực tế luôn cần kiểm soát thu nhận, lan truyền hủy yêu cầu, giám sát độ trễ đuôi cùng quy trình ghim đồng bộ phiên bản mô hình và động cơ.

<!--en:2294243a-->
## Bài tập

<!--en:6088e58b-->
1. **Giới hạn kích thước batch.** Lệnh `vllm serve Qwen/Qwen3-8B` phục vụ một mô hình gồm $L = 36$ tầng và $H_\textrm{kv} = 8$ đầu khóa–giá trị có số chiều $d_h = 128$, với bộ trọng số bf16 chiếm $B_w = 16.4$ GB. Bộ nhớ đệm của mô hình cũng lưu ở định dạng bf16. Ta phục vụ mô hình này trên một GPU H100 SXM có băng thông bộ nhớ $\beta = 3.35$ TB/s và tốc độ tính toán bf16 dày đặc đạt 989 TFLOP/s (:numref:`tab_gpu_specs`). Mỗi bước giải mã đọc trọng số đúng một lần cho toàn bộ batch cùng vùng nhớ đệm của mọi chuỗi đang hoạt động. Với $b$ chuỗi mà mỗi chuỗi đang giữ $n$ token trong bộ nhớ đệm, thời gian thực hiện một bước – cũng chính là thời gian trên mỗi token đầu ra của từng chuỗi – xấp xỉ bằng

   $$t(b) = \frac{B_w + b\, n\, B_\textrm{kv}}{\beta},$$

   trong đó $B_\textrm{kv}$ là kích thước bộ nhớ đệm trên mỗi token.
    1. Mỗi tầng lưu một vector khóa và một vector giá trị cho từng đầu khóa–giá trị trên mỗi token, nên $B_\textrm{kv} = 2 \cdot L \cdot H_\textrm{kv} \cdot
       d_h \cdot (\textrm{bytes per element})$ (:numref:`sec_kv-cache`). Hãy tính $B_\textrm{kv}$, rồi tính TPOT và thông lượng $b / t(b)$ tại $n = 2048$ ứng với $b \in \{1, 8, 64, 256\}$. Khi $b$ tăng lớn, thông lượng tiến dần tới giá trị giới hạn nào và số hạng nào trong $t(b)$ ấn định giới hạn đó? Tính 2 FLOP cho mỗi tham số trên từng token đối với 8.2 tỷ tham số, hãy đối chiếu với tốc độ bf16 để kiểm tra rằng bước giải mã tại $b = 256$ vẫn đang bị giới hạn bởi lưu lượng bộ nhớ.
    1. Một dịch vụ tương tác cam kết giữ TPOT tối đa 20 ms. Kích thước batch lớn nhất mà dịch vụ đó chạy được là bao nhiêu? Ngược lại, tác vụ chấm điểm ngoại tuyến trong :numref:`tab_serving_workloads` sẽ chọn kích thước batch nào và vì sao?
    1. Giả sử động cơ dành 72 GB trên card cho trọng số cùng bộ nhớ đệm, và mỗi chuỗi giữ trung bình 2048 token. Trước khi có kỹ thuật đệm phân trang, máy chủ phải đặt chỗ trước một vùng nhớ liên tục theo độ dài tối đa cho từng yêu cầu. Có bao nhiêu chuỗi nhét vừa khi mỗi chuỗi giữ chỗ đủ `--max-model-len` là 32 768 token? Khi đó bao nhiêu phần trăm bộ nhớ đệm đã đặt chỗ thực sự chứa trạng thái token? :citet:`Kwon.Li.Zhuang.ea.2023` đo được tỷ lệ từ 20.4% đến 38.2% trên các hệ thống thực tế như vậy; vì sao tỷ lệ bạn tính ra còn thấp hơn? Khi bộ nhớ đệm được cấp phát theo từng khối 16 token thì nhét vừa bao nhiêu chuỗi? Hãy chặn trên lượng bộ nhớ bị lãng phí ở các khối mới điền dở dang.
    1. Dưới từng sơ đồ cấp phát trong hai sơ đồ trên, giới hạn nào là yếu tố kìm hãm kích thước batch của dịch vụ tương tác: dung lượng bộ nhớ hay mục tiêu TPOT?
   :exlabel:`ex_model-serving-batch-limits`

<!--en:20d06a0f-->
1. [code] **Kiểm thử tương thích.** :numref:`subsec_model-serving-contract` khuyến nghị chạy một bài kiểm thử tương thích nhỏ trước khi hoán đổi động cơ phục vụ.
    1. Hãy viết hàm `conformance(base_url, model)` sử dụng trình khách `openai` trong :numref:`subsec_model-serving-contract` để chạy bốn phép kiểm tra và báo cáo phép nào đạt. Mọi phép kiểm tra đều yêu cầu thêm trường `content` khác rỗng. Thứ nhất, hai yêu cầu y hệt nhau ở nhiệt độ 0 trả về cùng một văn bản. Thứ hai, một yêu cầu đặt `max_tokens=8` kết thúc với `finish_reason` bằng `"length"` và báo cáo tối đa 8 token hoàn thành trong `usage`. Thứ ba, yêu cầu bảo mô hình đếm từ 1 đến 20 kèm `stop=["7"]` trả về văn bản không chứa chữ số 7. Thứ tư, một yêu cầu truyền phát luồng ở nhiệt độ 0 với `stream_options={"include_usage": True}` trả về các mảnh có nội dung ghép lại và trường `usage` cuối cùng khớp hệt cùng yêu cầu đó khi không truyền phát. Hãy chạy bộ kiểm thử này trên Ollama với một mô hình nhỏ chạy được trên CPU như `qwen3:0.6b`, rồi chạy trên một máy chủ tương thích OpenAI thứ hai tùy bạn chọn. Những phép kiểm tra nào thất bại và vì sao?
    1. Trên máy chủ vLLM, phép kiểm tra thứ nhất luôn đạt khi máy chủ rảnh nhưng thỉnh thoảng lại thất bại khi có các trình khách khác đồng thời gửi yêu cầu tới. Ở nhiệt độ 0 hoàn toàn không có bước lấy mẫu ngẫu nhiên nào diễn ra; hãy giải thích nguyên nhân gây lỗi.
    1. Cả hai máy chủ cùng nạp một mô hình với cùng bộ tách token và nhận cùng danh sách thông điệp đầu vào, thế nhưng chúng lại báo cáo giá trị `usage.prompt_tokens` lệch nhau vài token. Hãy nêu hai nguyên nhân khả dĩ. Vì sao sự chênh lệch nhỏ này vẫn quan trọng đối với ứng dụng trình khách ngoài chuyện tính cước phí?

<!--en:269bd065-->
1. [code] **Bộ nhớ đệm tiền tố cho tác nhân.** Một tác nhân lập trình gọi mô hình tổng cộng 30 lần. Prompt đầu tiên chứa prompt hệ thống và ngữ cảnh kho mã dài 20 000 token. Mỗi prompt tiếp theo lặp lại nguyên văn prompt liền trước rồi nối thêm 1000 token gồm câu trả lời trước của mô hình và kết quả chạy công cụ.
    1. Động cơ phải prefill tổng cộng bao nhiêu token prompt qua 30 lần gọi nếu không lưu đệm tiền tố, và bao nhiêu nếu có bộ nhớ đệm giữ lại mọi prompt trước đó? Giả sử nhà cung cấp tính giá bằng một phần mười đơn giá đầu vào cho các token trúng đệm; hóa đơn đầu vào còn lại bằng bao nhiêu phần so với khi không có bộ nhớ đệm?
    1. vLLM chỉ lưu đệm các khối đã đầy và đánh khóa mỗi khối bằng mã băm kết hợp giữa khóa của khối đứng liền trước với dãy mã định danh token của chính khối đó. Hãy lập trình cơ chế này với kích thước khối 16 token thành hàm `prefill_tokens(cache, tokens)` trả về số token cần tính mới đồng thời thêm các khối đầy mới vào tập hợp `cache`. Hãy mô phỏng tác nhân bằng các mã định danh token ngẫu nhiên và đối chiếu kết quả với con số tính tay ở ý thứ nhất. Vì sao khóa của một khối bắt buộc phải gộp cả khóa của khối đứng liền trước?
    1. Framework tác nhân ghi thời gian hiện tại (tính tới từng giây) ngay vào dòng đầu tiên của prompt hệ thống. Hãy chạy lại mô phỏng. Lẽ ra nhãn thời gian đó nên đặt ở vị trí nào?
    1. Một ứng dụng truy xuất chèn ba trong số 50 tài liệu vào ngay sau prompt hệ thống dùng chung theo thứ tự độ liên quan giảm dần. Hai yêu cầu truy xuất đúng cùng ba tài liệu đó nhưng theo thứ tự khác nhau. Yêu cầu thứ hai tái sử dụng được những khối nào? Hãy đề xuất một cách sắp thứ tự giúp tăng tỷ lệ tái sử dụng và nêu rõ cách đó phải đánh đổi điều gì.

<!--en:59bb69c7-->
1. [code] **Luồng yêu cầu đến và ngân sách bộ nhớ.** ● Hãy mở rộng ô mã dựng `timeline` thành một trình mô phỏng trong đó thời gian tiến theo từng bước giải mã. Yêu cầu thứ $i$ đến tại bước $a_i$, có prompt dài $P_i$ token và cần sinh $T_i$ token, mỗi bước sinh một token tính từ bước được thu nhận vào batch. Máy chủ chạy đồng thời tối đa 64 chuỗi và chứa tối đa 32 768 token trong bộ nhớ đệm, trong đó mỗi chuỗi chiếm chỗ bằng độ dài prompt cộng số token đã sinh tới thời điểm hiện tại. Hãy rút thời điểm đến theo quá trình Poisson với tốc độ $\lambda$ yêu cầu mỗi bước, rút $P_i$ phân phối đều từ 100 đến 1000, và đặt $T_i$ bằng một cộng với một biến ngẫu nhiên mũ có kỳ vọng 200, làm tròn xuống rồi cắt trần ở `max_tokens = 1024`. Đo thời gian tới token đầu tiên theo số bước, tính từ lúc đến tới khi sinh ra token đầu tiên.
    1. Hãy thu nhận yêu cầu theo nguyên tắc đến trước phục vụ trước khi bộ nhớ đệm còn đủ chỗ chứa prompt cộng `max_tokens` (mức tối đa một yêu cầu có thể dùng tới). Từ chối ngay yêu cầu mới đến nếu hàng đợi đã có sẵn 50 yêu cầu đang chờ. Ứng với $\lambda \in \{0.05, 0.1, 0.15, 0.2\}$, hãy báo cáo số token sinh ra mỗi bước, phân vị p50 và p95 của TTFT cùng tỷ lệ yêu cầu bị từ chối.
    1. Bây giờ hãy đổi sang thu nhận yêu cầu ngay khi bộ nhớ đệm đủ chứa prompt cộng đúng một token. Mỗi khi tổng các chuỗi đang chạy phình vượt quá bộ nhớ đệm, hãy tạm thu hồi chuỗi vừa được thu nhận gần nhất, giải phóng vùng đệm của nó rồi đẩy ngược về đầu hàng đợi để tính lại bộ nhớ đệm khi được nhận vào lại. Hãy lặp lại các phép đo trên. Trình mô phỏng này đang tính thời gian prefill bằng không. Trên máy chủ thực, việc tính lại tiêu tốn tài nguyên nào, và nếu hoán chuyển vùng đệm sang bộ nhớ CPU thì sẽ tiêu tốn tài nguyên nào thay thế? Nếu tính đủ chi phí thời gian prefill thì phép so sánh với ý thứ nhất sẽ thay đổi ra sao?
    1. Hãy sắp xếp hàng đợi theo số token còn phải sinh tăng dần (ngắn nhất đi trước) rồi chạy cả hai quy tắc thu nhận tại $\lambda = 0.2$. Hãy so sánh thứ tự này với nguyên tắc đến trước phục vụ trước dựa trên p95 TTFT của toàn bộ yêu cầu và p95 TTFT của nhóm 5% yêu cầu có đầu ra dài nhất.
    1. Trên thực tế máy chủ chỉ biết `max_tokens` chứ không biết trước $T_i$. Nó có thể sắp thứ tự hàng đợi theo đại lượng nào thay thế, và bạn kỳ vọng giữ lại được bao nhiêu phần lợi ích của ý thứ ba?
   :exlabel:`ex_model-serving-arrivals`

<!--en:da8f655b-->
1. **Lấy mẫu suy đoán.** ● Trong thuật toán giải mã suy đoán của :citet:`Leviathan.Kalman.Matias.2023`, một mô hình nháp có phân phối token kế tiếp $q$ đề xuất một token $x \sim q$, rồi mô hình đích có phân phối token kế tiếp $p$ chấp nhận nó với xác suất $\min(1, p(x) / q(x))$. Nếu bị bác bỏ, token phát ra sẽ được rút thay thế từ phân phối phần dư

   $$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_{x'} \max(0, p(x') - q(x'))}.$$

    1. Hãy chứng minh rằng token thực sự phát ra tuân theo đúng phân phối $p$, và xác suất chấp nhận bằng $\beta = \sum_x \min(p(x), q(x))$.
    1. Trong mỗi vòng, mô hình nháp lần lượt đề xuất nối tiếp $\gamma$ token rồi một lượt chạy duy nhất của mô hình đích chấm điểm tất cả chúng. Mô hình đích phát ra dãy token được chấp nhận cho tới điểm bị bác bỏ đầu tiên kèm theo một token của riêng nó – rút từ $p'$ nếu có bác bỏ hoặc rút từ $p$ nếu cả $\gamma$ token đều được chấp nhận. Gọi $\alpha$ là trung bình của xác suất chấp nhận $\beta$ ở ý thứ nhất dọc theo các vị trí trong chuỗi, và giả sử mỗi token nháp được chấp nhận độc lập với xác suất $\alpha$. Hãy chứng minh rằng trung bình mỗi vòng phát ra $(1 - \alpha^{\gamma + 1}) / (1 - \alpha)$ token theo kỳ vọng. Biết một bước nháp tốn thời gian bằng tỷ lệ $c$ so với một bước đích và lượt chấm điểm tốn đúng một bước đích, hãy tìm công thức hệ số tăng tốc kỳ vọng so với giải mã thông thường và tìm $\gamma$ tối ưu cho $c = 0.05$ ứng với $\alpha \in \{0.6, 0.8, 0.9\}$.
    1. Lượt chấm điểm chỉ tốn thời gian bằng một bước đích chừng nào nó còn bị giới hạn bởi lưu lượng bộ nhớ. Giả sử máy chủ giải mã gộp $b$ chuỗi cùng lúc và mỗi chuỗi chấm điểm $\gamma + 1$ vị trí trong mỗi vòng. Bỏ qua bộ nhớ đệm, lưu trọng số ở bf16 và tính 2 FLOP cho mỗi tham số trên từng token. Với $\gamma = 4$, vượt quá ngưỡng $b$ bằng bao nhiêu thì lượt chấm điểm chuyển sang bị giới hạn bởi tính toán trên GPU H100 của bài tập :exref:`ex_model-serving-batch-limits`? Kết quả này hàm ý gì về hiệu quả của giải mã suy đoán trên một máy chủ đang đông khách so với khi phục vụ một người dùng đơn lẻ?

<!--en:5335d342-->
1. [extended] **Thông lượng hữu ích khi chịu tải.** ●● Hãy nâng cấp trình mô phỏng ở bài tập :exref:`ex_model-serving-arrivals` sang đồng hồ chạy theo giây thực tế thay vì đếm bước giải mã, áp dụng cho mô hình Qwen3-8B trên card H100 của bài tập :exref:`ex_model-serving-batch-limits` với 72 GB dành cho trọng số và bộ nhớ đệm phân trang. Mỗi bước xử lý $p$ token prompt cùng một token cho từng chuỗi trong số $b$ chuỗi đang giải mã (tổng cộng các chuỗi này đang giữ $K$ token trong bộ nhớ đệm). Với $N$ tham số, tốc độ bf16 dày đặc $F$ cùng các ký hiệu từ bài tập :exref:`ex_model-serving-batch-limits`, thời gian thực hiện một bước là

   $$t_\textrm{step} = \max\left(\frac{2N(p + b)}{F}, \frac{B_w + K B_\textrm{kv}}{\beta}\right),$$

   trong đó tạm bỏ qua số FLOP tính ma trận điểm chú ý. Yêu cầu đến theo quá trình Poisson với tốc độ $\lambda$ yêu cầu mỗi giây, độ dài prompt phân phối đều giữa 500 và 4000 token, còn độ dài đầu ra bằng một cộng với biến ngẫu nhiên mũ kỳ vọng 250, làm tròn xuống và cắt trần ở 2048. Một yêu cầu được tính vào thông lượng hữu ích khi có TTFT tối đa 1 s và TPOT (thời gian trung bình giữa các token đầu ra của nó) tối đa 50 ms.
    1. Trước hết hãy prefill trọn vẹn mỗi prompt vừa được thu nhận ngay trong một bước duy nhất. Hãy ước lượng tốc độ bão hòa từ công thức $t_\textrm{step}$ trước khi chạy mô phỏng. Sau đó quét $\lambda$ từ mức tải nhẹ tới vượt xa ngưỡng bão hòa, vẽ đồ thị thông lượng và thông lượng hữu ích tính theo số yêu cầu mỗi giây. Thông lượng hữu ích đạt đỉnh ở tốc độ đến nào và so với ước lượng tay ban đầu của bạn ra sao?
    1. Prefill nguyên khối một prompt dài làm trì hoãn token kế tiếp của mọi chuỗi đang giải mã dở. Hãy lập trình cơ chế prefill chia khúc :cite:`Agrawal.Kedia.Panwar.ea.2024`, giới hạn tổng số token xử lý trong mỗi bước (tính gộp cả các token giải mã) ở một ngân sách cố định và trải một prompt dài ra nhiều bước. Hãy lặp lại phép quét trên với các mức ngân sách 512, 2048 và 8192 token. Ngân sách nào cực đại hóa thông lượng hữu ích? Câu trả lời phụ thuộc thế nào vào hai ngưỡng SLO?
    1. Hãy bổ sung bộ kiểm soát thu nhận biết từ chối ngay yêu cầu nào chắc chắn không còn kịp đạt mục tiêu TTFT. Cơ chế này làm thay đổi đường cong thông lượng hữu ích ở vùng vượt ngưỡng bão hòa như thế nào? Hãy giải thích vì sao khi thiếu nó thì thông lượng hữu ích sụp đổ trong khi thông lượng thô vẫn giữ ở mức cao.
    1. Giả sử mọi trình khách đều bỏ cuộc sau 10 s chờ đợi rồi lập tức gửi lại yêu cầu thêm một lần nữa. Hãy so sánh thông lượng hữu ích giữa trường hợp máy chủ cứ tiếp tục sinh nốt các yêu cầu đã bị bỏ rơi và trường hợp máy chủ hủy chúng ngay lập tức.
    1. Hãy cho biết tốc độ yêu cầu đến lớn nhất mà tại đó ít nhất 90% tổng số yêu cầu gửi tới đạt đồng thời cả hai ngưỡng SLO (tính cả các yêu cầu bị từ chối là không đạt), cùng cấu hình hệ thống đạt được mức đó.

<!--en:75a07f82-->
[Thảo luận](https://d2l.discourse.group/t/36847)

<!--en:fbd44802-->
Phục vụ mô hình: prefill so với giải mã, gom batch liên tục, PagedAttention và SLO<br>**TTFT và TPOT · thông lượng hữu ích · GGUF và AWQ/FP8 · vLLM và SGLang · gom batch liên tục · PagedAttention · lưu đệm tiền tố · giải mã suy đoán**

<!--en:925423d1-->
::: {.slide title="Từ notebook một người dùng đến hệ thống phục vụ đa người dùng"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:bbb39ad7-->
- **Vì sao phục vụ tuần tự sụp đổ:** Xử lý nối đuôi nhau 100 yêu cầu dài hai giây khiến người dùng thứ 100 phải đợi **hơn 3 phút** trong khi GPU phải đọc đi đọc lại bộ trọng số 100 lần riêng rẽ ($98\%$ thời gian ALU bỏ không).

<!--en:f16e4aae-->
- **Vì sao gom batch động xoay chuyển khâu giải mã:** Tiến bước đồng thời cho $b$ người dùng chỉ đọc $16.4\text{ GB}$ trọng số mô hình **một lần duy nhất mỗi bước** cho cả $b$ người, nhân thông lượng lên gấp $30\text{--}50\times$.

<!--en:ce006152-->
::: {.slide title="Hai pha của quá trình sinh: prefill so với giải mã"}

<!--en:0a9c33e3-->
[Giải phẫu khối lượng công việc]{.kicker}

<!--en:5f8df57e-->
Mỗi yêu cầu sinh văn bản đều đi qua hai chế độ tính toán khác hẳn nhau về bản chất vật lý, ánh xạ trực tiếp sang hai thước đo độ trễ mà người dùng cảm nhận:

<!--en:0bd5a4e7-->
- **1. Prefill prompt $\to$ thời gian tới token đầu tiên (TTFT):**
  - Xử lý song song toàn bộ $p$ token của prompt để khởi tạo bộ nhớ đệm KV ban đầu.
  - Cường độ số học cao (**giới hạn bởi tính toán**); quyết định thời gian chờ trước khi từ đầu tiên xuất hiện.

<!--en:79e9d361-->
- **2. Giải mã tự hồi quy $\to$ thời gian mỗi token đầu ra (TPOT):**
  - Mỗi bước chỉ sinh thêm một token mới cho từng chuỗi đang hoạt động.
  - Cường độ số học thấp (**giới hạn bởi băng thông bộ nhớ**); quyết định nhịp đọc chữ chảy trên màn hình ($\text{tok/s} = 1/\text{TPOT}$).

<!--en:4e0e602c-->
::: {.slide title="Ngưỡng SLO độ trễ, thông lượng thô và thông lượng hữu ích"}

<!--en:bb40f9ca-->
[Thước đo vận hành thực tế]{.kicker}

<!--en:cc5cde65-->
- **Mục tiêu mức dịch vụ (SLO):** Chặn trên cả thời gian tới token đầu tiên (ví dụ $\text{TTFT} \le 1.0\text{ s}$) lẫn thời gian mỗi token đầu ra ($\text{TPOT} \le 50\text{ ms}$, tức $\ge 20\text{ tok/s}$ cho mỗi người dùng).

<!--en:b3ee6d35-->
- **Thông lượng hữu ích so với thông lượng thô:** Khi quá tải, hàng đợi phình to khiến **thông lượng hữu ích (số yêu cầu đạt SLO mỗi giây) sụp đổ về 0** ngay cả khi thông lượng token/giây thô vẫn ghim sát $100\%$ đỉnh.

<!--en:f211de96-->
::: {.slide title="Chọn ngăn xếp phục vụ khớp với khối lượng công việc (tháng 11 năm 2026)"}

<!--en:ec4fd786-->
[Bức tranh các động cơ phục vụ]{.kicker}

<!--en:8221a62b-->
- **Cục bộ và chạy lô ngoại tuyến:** Dùng **Ollama / LM Studio** (GGUF trên `llama.cpp`) hoặc **MLX** cho nhu cầu cá nhân riêng tư trên một máy, và dùng **chế độ ngoại tuyến của vLLM** để tối đa hóa số token trên mỗi đô la khi chấm điểm tập dữ liệu.

<!--en:ef593be1-->
- **API trực tuyến và dàn máy trung tâm dữ liệu:** Dùng **vLLM** hoặc **SGLang** (cây tiền tố RadixAttention) cho dịch vụ đa người dùng độ trễ thấp, và dùng **NVIDIA Dynamo + TensorRT-LLM** cho dàn máy đa nút tách rời prefill–giải mã.

<!--en:32def55e-->
::: {.slide title="Động cơ phục vụ cục bộ và lượng tử hóa GGUF"}

<!--en:faa801e1-->
[Suy luận một người dùng]{.kicker}

<!--en:472fe4f7-->
- **Dung lượng GGUF của Qwen3-8B ($8.2\text{B}$):** `Q4_K_M` ($\sim 4.9\text{ bits/w}$) chiếm $\sim 5.2\text{ GB}$, `Q5_K_M` chiếm $\sim 5.8\text{ GB}$ và `Q8_0` chiếm $\sim 8.7\text{ GB}$.

<!--en:73b8563b-->
- **Dung lượng + tốc độ + bộ nhớ đệm KV:** Trọng số 4-bit tăng gần gấp đôi tốc độ giải mã cỡ batch 1 so với bản 8-bit, đồng thời chừa đủ chỗ trên card 16 GB cho bộ nhớ đệm KV BF16 ngữ cảnh 32K ($\sim 4.8\text{ GB}$).

<!--en:1ee27c3c-->
::: {.slide title="Số học giải mã theo batch và mức trần TPOT"}

<!--en:240528a6-->
[Cận roofline đa người dùng]{.kicker}

<!--en:9ba668f9-->
- **Qwen3-8B (BF16) trên H100 ($\beta = 3.35\text{ TB/s}$, $n = 2{,}048$):** Tăng $b$ từ $1 \to 64$ chỉ làm TPOT tăng $2.1\times$ ($5.0 \to 10.7\text{ ms}$) nhưng nhân thông lượng lên tới **$30\times$** ($201 \to 6{,}000\text{ tok/s}$).

<!--en:fb596ed5-->
- **Trần SLO và trần bộ nhớ đệm KV:** Ngưỡng SLO TPOT $20\text{ ms}$ khóa kích thước batch tối đa ở $b_{\max} = 167$ ($8{,}350\text{ tok/s}$), tiệm cận trần băng thông đệm KV $\beta/(n B_{\text{kv}}) \approx 11{,}090\text{ tok/s}$.

<!--en:3e94836c-->
::: {.slide title="Động cơ máy chủ: vLLM, SGLang, TensorRT-LLM, Dynamo"}

<!--en:1951c28f-->
[Kiến trúc đa người dùng]{.kicker}

<!--en:b3d9f40a-->
- **vLLM và SGLang:** vLLM chuẩn hóa PagedAttention, gom batch liên tục và máy chủ tương thích OpenAI (`vllm serve`); **RadixAttention** của SGLang lưu đệm KV trong cây cơ số rất lợi cho tác nhân nhiều lượt.

<!--en:b040a898-->
- **TensorRT-LLM và NVIDIA Dynamo:** TensorRT-LLM biên dịch các kernel FP8/NVFP4 tối ưu riêng theo phần cứng, trong khi Dynamo tách rời **prefill và giải mã sang hai cụm GPU riêng** kèm định tuyến nhận biết tiền tố.

<!--en:56561445-->
::: {.slide title="Hợp đồng API chuẩn OpenAI và kiểm thử tương thích"}

<!--en:64d679f3-->
[Mã trình khách khả chuyển]{.kicker}

<!--en:8c938eaf-->
Nhờ các động cơ cục bộ lẫn máy chủ đều lập trình theo lược đồ OpenAI Chat Completions, ứng dụng trình khách chuyển từ Ollama trên máy xách tay sang cụm vLLM đám mây chỉ bằng cách thay `base_url` và `model`:

<!--en:2297e73e-->
- **Vì sao dùng chung lược đồ API vẫn cho hành vi khác biệt:**
  - Khác biệt khoảng trắng/token BOS trong mẫu hội thoại Jinja làm dịch chuyển `usage.prompt_tokens` và tiêu hao ngân sách ngữ cảnh khác nhau.
  - Cách gửi gói thống kê khi truyền phát (`stream_options`), cách cắt chuỗi `stop` và bộ kiểm tra văn phạm đầu ra có cấu trúc khác nhau tùy máy chủ.
  - **Tính bất tất định theo kích thước batch:** Ngay cả ở `temperature=0`, máy chủ vLLM đang bận vẫn gom yêu cầu vào các kích thước batch biến thiên, làm đổi thứ tự cộng dồn dấu phẩy động đủ để lật kết quả argmax ở những vị trí sít sao.

<!--en:651358c8-->
::: {.slide title="Gom batch liên tục: xóa bỏ lãng phí đệm tĩnh"}

<!--en:315be2e8-->
[Kỹ thuật động cơ 1]{.kicker}

<!--en:beca1164-->
Gom batch tĩnh khóa cứng $b$ yêu cầu đi cùng nhau cho tới khi chuỗi dài nhất sinh xong, làm bỏ phí các khe GPU mỗi khi những câu trả lời ngắn kết thúc sớm:

<!--en:e2374378-->
- **Lập lịch ở cấp vòng lặp (gom batch liên tục):**
  - Ngay cuối *mỗi bước giải mã đơn lẻ*, động cơ kiểm tra những chuỗi vừa phát `<eos>` hoặc chạm `max_tokens`.
  - Chuỗi hoàn tất rời batch ngay lập tức, trả lại các khối đệm KV để yêu cầu đang chờ trong hàng đợi thế chỗ ngay ở bước kế tiếp.

<!--en:f04035e4-->
- **Kết quả trên các yêu cầu dài `[5, 2, 7, 3]` token đầu ra qua 2 khe:** Gom batch liên tục hoàn tất cả bốn yêu cầu chỉ sau **9 bước giải mã thay vì 12** (giảm $25\%$ số bước; hiệu suất lấp đầy khe tăng từ $71\%$ lên $94\%$).

<!--en:9c345563-->
::: {.slide title="Mô phỏng bộ lập lịch gom batch liên tục bằng mã lệnh"}

<!--en:86fa69b7-->
[Bộ lập lịch thực thi được]{.kicker}

<!--en:956d53cb-->
Mười dòng mã Python nắm bắt trọn vẹn máy trạng thái cốt lõi của vòng lặp gom batch liên tục theo từng bước lặp:

<!--en:24d8be3d-->
- **Diễn biến lấp lại khe từng bước:**
  - Bước 1 khởi đầu với `(5, 2)`. Sau 2 bước, yêu cầu 2 token chạy xong (còn `(3,)`) và yêu cầu 7 token lập tức trám vào khe 2 thành `(3, 7)`.
  - Khi yêu cầu đầu tiên kết thúc ở bước 5, yêu cầu cuối dài 3 token ghép ngay cùng yêu cầu 7 token lúc này còn 4 token (`(4, 3)`), chỉ để lại đúng 1 bước đuôi chạy đơn lẻ ở cuối cùng.

<!--en:0a78e147-->
::: {.slide title="PagedAttention và quy hoạch dung lượng bộ nhớ đệm KV"}

<!--en:993f397d-->
[Kỹ thuật động cơ 2]{.kicker}

<!--en:e64996d6-->
- **Lãng phí do đặt chỗ liên tục (`max_len=32,768`):** Giữ cứng $4.83\text{ GB/seq}$ trong số $55.6\text{ GB}$ VRAM trống trên H100, chỉ nhét vừa **$b = 11$ chuỗi** trong khi bỏ trống tới $93.7\%$ vùng nhớ KV đã đặt chỗ ở độ dài trung bình $n = 2{,}048$.

<!--en:065fdfad-->
- **PagedAttention (khối ảo 16 token):** Cấp phát theo nhu cầu từng khối $2.36\text{ MB}$ (lãng phí nội bộ $< 0.7\%$), mở rộng sức chứa đồng thời gấp **$16.7\times$ lên $b = 184$ chuỗi** để ngưỡng SLO TPOT $20\text{ ms}$ ($b = 167$) trở thành ràng buộc chạm tới trước.

<!--en:ae76088e-->
::: {.slide title="Lưu đệm tiền tố và kỹ thuật thiết kế prompt tăng tỷ lệ trúng đệm"}

<!--en:8cc6044e-->
[Kỹ thuật động cơ 3]{.kicker}

<!--en:724274b8-->
Khi các yêu cầu có chung đoạn chuỗi token mở đầu y hệt nhau (chỉ dẫn hệ thống, ví dụ mẫu vài lượt hoặc ngữ cảnh kho mã), **lưu đệm tiền tố** tái sử dụng ngay các khối KV đã tính sẵn mà không cần chạy lại prefill:

<!--en:d13f2600-->
- **Băm khối móc xích:** Mỗi khối 16 token dùng khóa $\text{hash}(\text{parent\_block\_key}, \text{token\_ids})$ vì tự chú ý nhân quả khiến biểu diễn của một token phụ thuộc vào toàn bộ các token đứng trước nó.

<!--en:adcaf5c9-->
- **Tác nhân lập trình chạy 30 lượt (ngữ cảnh gốc $20\text{K}$ + nối thêm $1\text{K}$/lượt):**
  - Prefill không lưu đệm phải tính $\sum_{k=0}^{29} (20 + k)\text{K} = \mathbf{1{,}035{,}000\text{ tokens}}$.
  - Lưu đệm tiền tố chỉ phải tính $20\text{K} + 29 \times 1\text{K} = \mathbf{49{,}000\text{ tokens}}$ (**giảm $21\times$ khối lượng prefill**).

<!--en:ec27b42a-->
- **Quy tắc thiết kế prompt:** Tuyệt đối không đặt nhãn thời gian cập nhật từng giây ở dòng 1 của prompt hệ thống – làm vậy sẽ phá hỏng chuỗi băm ngay từ khối 0. Hãy đẩy siêu dữ liệu hay biến động xuống *cuối* prompt.

<!--en:a89d9df7-->
::: {.slide title="Giải mã suy đoán và lượng tử hóa trên máy chủ"}

<!--en:8f14c006-->
[Kỹ thuật động cơ 4]{.kicker}

<!--en:99ef6cb8-->
- **Đề xuất nháp và kiểm chứng song song:** Mô hình nháp nhỏ $q$ (chi phí $c \ll 1$) đề xuất $\gamma$ token; một lượt chạy mô hình đích $p$ kiểm chứng song song cả $\gamma+1$ token mà vẫn giữ nguyên phân phối đích chính xác (tăng tốc $2.80\times$ tại $\alpha=0.8, \gamma=4, c=0.05$).

<!--en:82cb739c-->
- **Lưu ý trên máy chủ đang tải nặng:** Kiểm chứng song song chỉ miễn phí khi còn ở vùng giới hạn bởi băng thông bộ nhớ; trên H100 ($I^* \approx 295$), mọi batch $b > 295/(\gamma+1) = 59$ sẽ chuyển sang giới hạn bởi tính toán.

<!--en:cd977368-->
::: {.slide title="Prefill chia khúc, kiểm soát thu nhận và vận hành thực tế"}

<!--en:804dd38b-->
[Độ tin cậy vận hành]{.kicker}

<!--en:b1542776-->
- **Prefill chia khúc:** Cắt các prompt dài 16K thành ngân sách cố định mỗi bước (ví dụ $2{,}048$ token/bước) rồi ghép chung các token giải mã đang chạy để các đợt prompt dài không làm vọt độ trễ TPOT.

<!--en:b4716b67-->
- **Kiểm soát thu nhận, hủy luồng và ghim đồng bộ:** Từ chối sớm yêu cầu mới khi độ sâu hàng đợi vượt ngưỡng SLO TTFT, hủy ngay các luồng HTTP đã ngắt kết nối, đặt proxy TLS/xác thực/giới hạn tần suất phía trước và ghim đồng bộ bộ tứ `(model_sha, tokenizer, quant, engine)`.

<!--en:d16e92a8-->
::: {.slide title="Kiểm tra khái niệm: bộ nhớ đệm KV, gom batch và tái sử dụng tiền tố"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:a2fc0fd0-->
Hãy kiểm tra số học hệ thống phục vụ mô hình qua ba tình huống sau:

<!--en:9a741ecd-->
1. Trong một dịch vụ sinh văn bản tăng cường truy xuất (RAG), sau prompt hệ thống dùng chung dài 2000 token là 3 tài liệu truy xuất từ kho 50 tài liệu. Yêu cầu 1 lấy ra `[Doc A, Doc B, Doc C]` còn Yêu cầu 2 lấy ra `[Doc B, Doc A, Doc C]`. Dưới cơ chế lưu đệm tiền tố băm theo khối, Yêu cầu 2 tái sử dụng được những khối KV nào, và làm sao để tăng tỷ lệ trúng đệm?

<!--en:040a11d1-->
2. Trên card H100 phục vụ Qwen3-8B (ngữ cảnh trung bình $n = 2{,}048$, ngân sách bộ nhớ $72\text{ GB}$), dịch vụ áp ngưỡng SLO $\text{TPOT} \le 20\text{ ms}$ ($b_{\max,\text{SLO}} = 167$). Giữa cách cấp phát liên tục `max_model_len=32768` ($b_{\max,\text{mem}} = 11$) và PagedAttention ($b_{\max,\text{mem}} = 184$), ràng buộc nào quyết định trần kích thước batch trong từng trường hợp?

<!--en:557b98b6-->
**Đáp án:**

<!--en:e857af46-->
1. Yêu cầu 2 **chỉ tái sử dụng được đúng 2000 token của prompt hệ thống**. Vì tại vị trí 2001 là `Doc B` thay vì `Doc A`, mọi mã băm khối từ token 2001 trở đi đều thay đổi. Sắp xếp các tài liệu truy xuất theo **thứ tự mã định danh chuẩn tắc** (`[Doc A, Doc B, Doc C]`) giúp tái sử dụng trọn vẹn tiền tố mỗi khi các tập con có chung tài liệu đứng đầu, đánh đổi lấy thiên kiến vị trí theo thứ tự độ liên quan.

<!--en:609faaad-->
2. Dưới **đặt chỗ liên tục**, **dung lượng bộ nhớ chạm trần trước** ($11 \ll 167$, bỏ đói GPU). Dưới **PagedAttention**, bộ nhớ chứa được tới $184$ chuỗi nên **ngưỡng SLO độ trễ TPOT $20\text{ ms}$ chạm trần trước** tại $b = 167$.

<!--en:a2cd1cc1-->
::: {.slide title="Kiểm tra khái niệm: bộ nhớ đệm KV, gom batch và tái sử dụng tiền tố (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:4b0228ef-->
3. Với giải mã suy đoán có chi phí mô hình nháp $c = 0.05$, tỷ lệ chấp nhận $\alpha = 0.8$ và $\gamma = 4$ token nháp mỗi vòng, hệ số tăng tốc kỳ vọng so với giải mã cỡ batch 1 thông thường là bao nhiêu?

<!--en:23db34b8-->
**Đáp án:**

<!--en:19f1302a-->
3. Số token kỳ vọng mỗi vòng $= (1 - 0.8^5) / (1 - 0.8)$ $= 0.67232 / 0.2 = \mathbf{3.362\text{ tokens}}$ trong khoảng thời gian $1 + 4(0.05) = \mathbf{1.20\text{ target steps}}$, mang lại **mức tăng tốc $\mathbf{2.80\times}$**.

<!--en:40b7a0d2-->
::: {.slide title="Tóm tắt: hệ thống phục vụ mô hình"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:9096ab99-->
| Thành phần phục vụ | Nguyên lý vật lý / thuật toán | Quy tắc kỹ thuật vận hành thực tế |

<!--en:986a80e3-->
| **Prefill so với giải mã** | Prefill chạy song song, giới hạn bởi tính toán (ấn định TTFT); giải mã chạy tuần tự, giới hạn bởi băng thông (ấn định TPOT) | Tối ưu prefill bằng Tensor Core và lưu đệm tiền tố; tối ưu giải mã bằng gom batch và lượng tử hóa |

<!--en:6c5590a7-->
| **Mở rộng giải mã theo batch** | $t(b) = (B_w + b \, n \, B_{\text{kv}}) / \beta$ | Gom batch khấu hao chi phí đọc trọng số $B_w$ cho tới khi băng thông đệm KV $b \, n \, B_{\text{kv}}$ hoặc ngưỡng SLO TPOT chặn trên $b$ |

<!--en:09713019-->
| **Gom batch liên tục** | Cho chuỗi xong rời đi và lấp chỗ trống ngay ở mỗi bước giải mã | Xóa bỏ khoảng trống đệm tĩnh và nâng cao hệ số lấp đầy khe GPU |

<!--en:e99d33b4-->
| **PagedAttention** | Cấp phát bộ nhớ đệm KV theo từng khối ảo 16 token khi cần | Triệt tiêu $\sim 90\%+$ lãng phí đặt chỗ liên tục, mở rộng sức chứa batch đồng thời $> 10\times$ |

<!--en:0f1b10f1-->
| **Lưu đệm tiền tố** | Tái sử dụng các khối KV qua chuỗi mã băm khối móc xích trùng khớp | Đặt prompt hệ thống tĩnh và ngữ cảnh chuẩn tắc *lên trước* nhãn thời gian động hoặc câu hỏi người dùng |

<!--en:f5d4a93f-->
| **Thông lượng hữu ích và thu nhận** | Quá tải làm phình hàng đợi khiến thông lượng hữu ích sụp đổ dù thông lượng thô vẫn cao | Dùng prefill chia khúc, kiểm soát thu nhận sớm dựa trên TTFT và lan truyền tín hiệu hủy từ trình khách |
