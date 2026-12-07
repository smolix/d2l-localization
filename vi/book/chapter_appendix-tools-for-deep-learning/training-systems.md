<!--en:c310ce27-->
# Huấn luyện mô hình phân tán

<!--en:31fbbddd-->
Các mục đa GPU trong :numref:`chap_performance` đã huấn luyện ResNet và GPT trên bốn GPU của cùng một máy bằng cách cấp cho mỗi GPU một bản sao đầy đủ của mô hình, đồng thời chỉ ra cách chia nhỏ trạng thái huấn luyện qua các GPU để dành chỗ cho những mô hình không một GPU đơn lẻ nào chứa vừa. Thế nhưng các mô hình được tinh chỉnh trong công việc thực tế thường còn lớn hơn thế nhiều. Một mô hình ngôn ngữ 7 tỷ tham số huấn luyện bằng Adam cần khoảng 112 GB chỉ riêng cho trọng số, gradient và trạng thái bộ tối ưu trước cả khi lưu bất kỳ một kích hoạt nào. Con số đó vượt quá mức 80 GB của một card H100, và nếu huấn luyện mô hình cỡ ấy từ đầu trên một GPU duy nhất thì sẽ mất hàng năm trời.

<!--en:b56d6631-->
Làm thế nào để trải đều trạng thái và khối lượng tính toán của một đợt huấn luyện ra nhiều bộ tăng tốc – thậm chí trải qua nhiều máy chủ – sao cho thu được cùng một kết quả trong thời gian ngắn hơn? Mọi lời giải đều phân hoạch một trục nào đó: chia batch dữ liệu, chia trạng thái huấn luyện, chia các tầng mạng hoặc chia chiều dài chuỗi. Mỗi phép phân hoạch đều làm phát sinh truyền thông, và mỗi nút thợ thêm vào lại là thêm một điểm có thể gặp sự cố làm gãy đợt chạy. Vì vậy, ta luôn xuất phát từ một đường cơ sở đơn thiết bị đã đo đạc kỹ lưỡng rồi chỉ bổ sung kỹ thuật đơn giản nhất giúp gỡ bỏ đúng giới hạn bộ nhớ hoặc thông lượng đang quan sát thấy. Dưới đây ta sắp thứ tự các kỹ thuật theo giới hạn mà từng kỹ thuật tháo gỡ, ánh xạ chúng tới các thư viện lập trình sẵn tính đến tháng 11 năm 2026, và khép lại bằng những quy tắc vận hành giúp duy trì sống sót một đợt huấn luyện kéo dài hàng tuần liền.

<!--en:088b5d9f-->
## Hình thức song song hóa

<!--en:0ff34f78-->
### Thang mở rộng quy mô

<!--en:d7bd8d9e-->
Mỗi kỹ thuật dưới đây tháo gỡ một giới hạn của bậc liền trước đồng thời làm tăng chi phí truyền thông, do đó ta áp dụng chúng tuần tự theo từng bậc của *thang mở rộng quy mô* (:numref:`fig_tools_training_ladder`).

<!--en:55fbf3be-->
![Một thang mở rộng quy mô thực tế tiến dần từ một bộ tăng tốc đơn lẻ sang nhân bản, phân mảnh trạng thái rồi mới tới kết hợp đa chiều song song.](../img/tools-training-ladder.svg)

<!--en:19311187-->
1. **Một bộ tăng tốc đơn lẻ** thiết lập mốc tham chiếu chuẩn: đường cong mất mát, số token hoặc mẫu mỗi giây, bộ nhớ đỉnh và một checkpoint đáng tin cậy.

<!--en:385fa20b-->
1. **Song song dữ liệu (DDP)** nhân bản mô hình lên mọi GPU, cấp cho mỗi GPU một lát cắt khác nhau của batch rồi lấy trung bình gradient sau mỗi lượt truyền ngược. Đây luôn là lựa chọn tối ưu chừng nào mô hình, gradient và trạng thái bộ tối ưu còn nằm vừa trên một thiết bị.

<!--en:e2839387-->
1. **Song song dữ liệu phân mảnh toàn phần (FSDP)** – tương ứng giai đoạn 3 của họ thuật toán ZeRO – phân mảnh tham số, gradient và trạng thái bộ tối ưu qua các GPU rồi chỉ gom từng tầng lại đúng vào lúc tầng đó đang tính toán (:numref:`subsec_mgp-fsdp`). Kỹ thuật này chia nhỏ bộ nhớ trạng thái trên mỗi thiết bị theo đúng số lượng GPU với lưu lượng truyền thông gấp khoảng 1.5 lần DDP.

<!--en:2d06d5b3-->
1. **Song song tensor, đường ống, ngữ cảnh và chuyên gia** lần lượt chia nhỏ từng tầng riêng lẻ, từng nhóm tầng liên tiếp, chiều dài chuỗi đầu vào và các chuyên gia trong mô hình hỗn hợp chuyên gia (:numref:`sec_moe`). Những hệ thống quy mô lớn thường phối hợp đồng thời nhiều chiều trong số này vì không một trục đơn lẻ nào tự mở rộng đủ xa.

<!--en:6c259180-->
Trong PyTorch, cả DDP lẫn FSDP đều cần một trình khởi chạy đi kèm một lớp bọc mô hình:

<!--en:4d947696-->
Bên trong `train.py`, `DistributedDataParallel(model)` kích hoạt DDP còn `fully_shard(model)` từ `torch.distributed.fsdp` kích hoạt FSDP. Giao diện API mới này – thường gọi là FSDP2 – biểu diễn mỗi tham số đã phân mảnh dưới dạng một `DTensor` và được PyTorch khuyến nghị thay cho lớp bọc `FullyShardedDataParallel` đời cũ. Trong JAX, các mảng mang thông tin phân bố `NamedSharding` trên một lưới thiết bị (device mesh) và `jax.jit` tự động biên dịch các phép truyền thông tập thể tương ứng (:numref:`sec_multi_gpu_concise`).

<!--en:9ffe9991-->
Song song tensor phải trao đổi kích hoạt ngay bên trong mỗi tầng, trong khi song song đường ống chỉ gửi kích hoạt tại ranh giới giữa các chặng. Trong tài liệu *Ultra-Scale Playbook* của Hugging Face đúc kết từ hơn 4000 lần chạy trên quy mô tới 512 GPU, việc kéo giãn song song tensor từ một nút 8 GPU sang hai nút thường làm sụt khoảng 43% thông lượng, trong khi kéo giãn song song đường ống theo cùng cách chỉ mất 14% ngay cả khi mỗi bước có ít microbatch. Hãy gói gọn song song tensor bên trong phạm vi một nút nơi có NVLink gánh lưu lượng, và luôn ánh xạ các phép truyền thông tập thể nặng nhất vào những đường liên kết nhanh nhất.

<!--en:a82e512b-->
Có một đẳng thức bất biến giữ nguyên giá trị ở mọi bậc thang. Kích thước batch mà bộ tối ưu thực sự nhìn thấy bằng

<!--en:00a1b670-->
kích thước batch trên mỗi thiết bị nhân với số tiến trình song song dữ liệu nhân với số microbatch tích lũy trong mỗi bước cập nhật của bộ tối ưu. Bởi vậy, thay đổi số lượng GPU mà không điều chỉnh lại kích thước batch mỗi thiết bị hoặc tốc độ học sẽ âm thầm làm thay đổi chính bài toán tối ưu hóa. Hai quy tắc sống còn khác nằm ở khâu dữ liệu: bộ lấy mẫu phân tán không được nhân đôi mẫu dữ liệu, và bước đánh giá phải cộng gộp tử số cùng mẫu số đúng quy cách. Vi phạm một trong hai điều này là thủ phạm quen thuộc khiến lần chạy đa GPU báo cáo độ chính xác lệch khỏi chạy đơn GPU.

<!--en:1b9865b8-->
### Bộ nhớ huấn luyện

<!--en:567a9a13-->
Phần lớn tác vụ vượt quá sức chứa một GPU là do trạng thái huấn luyện không còn nhét vừa, nên phép tính đầu tiên luôn là lập ngân sách bộ nhớ (:numref:`fig_tools_training_memory`).

<!--en:1d117875-->
![Phân mảnh, lưu checkpoint kích hoạt, tích lũy gradient và đẩy sang bộ nhớ ngoài giúp cắt giảm các số hạng bộ nhớ khác nhau đi kèm những chi phí đánh đổi khác nhau.](../img/tools-training-memory.svg)

<!--en:d6d93568-->
Bộ nhớ huấn luyện đỉnh bằng tổng của tham số, gradient, trạng thái bộ tối ưu, kích hoạt, vùng đệm truyền thông và phần phụ trội của bộ cấp phát. Với một mô hình 7 tỷ tham số huấn luyện ở BF16 bằng Adam, tham số và gradient mỗi phần chiếm 14 GB, còn hai mômen FP32 của Adam chiếm 56 GB. Bản sao tham số chính ở định dạng FP32 dùng trong huấn luyện độ chính xác hỗn hợp cộng thêm 28 GB nữa, nâng tổng trạng thái lên 112 GB, tức 16 byte trên mỗi tham số. Mô hình ước lượng minh họa dưới đây tạm lược bỏ bản sao chính 28 GB đó (còn lại $14 + 14 + 56 = 84\text{ GiB}$ trạng thái mô hình khi quy đổi gần đúng con số GB sang GiB), rồi cộng thêm 18 GiB kích hoạt cùng 5 GiB vùng đệm tạm (tổng cộng $107\text{ GiB}$). Tuy đơn giản hóa nhưng mô hình này xếp hạng hoàn toàn chính xác các chiến lược tiết kiệm bộ nhớ mà không cần tới GPU để chạy thử:

<!--en:c47bf712-->
Huấn luyện thuần túy cần 107 GiB, vượt quá mức 80 GB của một card H100. Kết hợp DDP với lưu checkpoint kích hoạt vẫn đòi tới 95 GiB trên mỗi GPU vì toàn bộ 84 GiB trạng thái bị nhân bản nguyên vẹn và chỉ có phần kích hoạt co lại. Chuyển sang FSDP kèm lưu checkpoint kích hoạt trên tám GPU chia trạng thái cho tám, kéo nhu cầu xuống chỉ còn 22 GiB trên mỗi thiết bị.

<!--en:f52d10b5-->
Mỗi kỹ thuật tiết kiệm bộ nhớ tiêu chuẩn tác động lên một số hạng khác nhau trong tổng trên với cái giá đánh đổi riêng. **Độ chính xác hỗn hợp** giảm số byte biểu diễn của các tensor và phép toán được chọn. **Tích lũy gradient** chạy microbatch nhỏ hơn ở mỗi bước con trong khi vẫn bảo toàn kích thước batch toàn cục của :eqref:`eq_global_batch`, nhờ đó cắt giảm bộ nhớ kích hoạt nhưng không làm giảm trạng thái mô hình. **Lưu checkpoint kích hoạt** tính toán lại các kích hoạt được chọn trong lượt lan truyền ngược; mức tiết kiệm bộ nhớ và chi phí tính toán tăng thêm phụ thuộc vào những kích hoạt nào được giữ lại. **Đẩy trạng thái sang CPU hoặc NVMe** (offload) – chẳng hạn ZeRO-Offload của DeepSpeed – chuyển trạng thái ra khỏi bộ nhớ thiết bị đổi lại chi phí truyền dữ liệu máy chủ–thiết bị ở mỗi bước. **LoRA và QLoRA** chỉ huấn luyện các ma trận bộ thích nghi hạng thấp nhỏ gọn thay vì toàn bộ trọng số, qua đó triệt tiêu gần hết gradient và trạng thái bộ tối ưu; QLoRA còn nén thêm trọng số gốc đóng băng xuống 4 bit để một mô hình 7B tinh chỉnh vừa vặn ngay trên một card 16 GB. Hãy phối hợp các kỹ thuật một cách có chủ đích: những tối ưu hóa rất hợp lý khi đứng riêng lẻ đôi khi lại xung đột với trình biên dịch, làm hỏng cơ chế chồng lấp truyền thông hoặc gây sai lệch số học khi ghép chung.

<!--en:259e3520-->
## Thư viện phần mềm

<!--en:7d406ca9-->
Khi vượt ra ngoài phạm vi một nút mạng, rất ít người tự viết tay các kỹ thuật phân tán trên từ đầu. Các thư viện đã lập trình sẵn chúng, và việc chọn thư viện nào chủ yếu đi theo quy mô của tác vụ. Những dự án liệt kê dưới đây đều đang được duy trì tích cực và sử dụng rộng rãi tính đến tháng 11 năm 2026; tầng công cụ này biến đổi rất nhanh, vì vậy hãy kiểm tra các bản phát hành gần nhất của dự án trước khi đưa vào sử dụng.

<!--en:33f5f6db-->
**Công cụ tích hợp sẵn trong PyTorch.** Bên cạnh DDP và FSDP2, PyTorch cung cấp các API song song tensor và song song ngữ cảnh xây dựng trên nền `DTensor` cùng API song song đường ống `torch.distributed.pipelining`. Tài liệu chính thức hiện vẫn gắn nhãn thử nghiệm hoặc alpha cho một số mô-đun này. Phần lớn các công cụ bậc cao bên dưới đều sinh lời gọi xuống chính những nguyên hàm nền tảng ấy.

<!--en:fe24493f-->
**Ngăn xếp Hugging Face.** Thư viện `accelerate` khởi chạy cùng một kịch bản huấn luyện trên DDP, FSDP2 hoặc DeepSpeed thông qua tệp cấu hình mà không cần sửa mã nguồn; `transformers.Trainer` đặt ngay trên nền đó; `peft` lập trình sẵn LoRA và QLoRA; còn `trl` cung cấp các bộ huấn luyện cho tinh chỉnh có giám sát, DPO và học tăng cường kiểu GRPO. Ngăn xếp này bao phủ hầu hết nhu cầu tinh chỉnh trên một nút hoặc cụm máy nhỏ.

<!--en:073dadb5-->
**DeepSpeed.** Cung cấp ZeRO các giai đoạn 1–3 (lần lượt phân mảnh trạng thái bộ tối ưu, tiếp đến gradient rồi tới tham số) kèm khả năng đẩy trạng thái sang CPU và ổ NVMe. Chính ZeRO đã khai sinh kỹ thuật phân mảnh mà nay FSDP2 tích hợp gốc trong PyTorch (bản thân FSDP2 cũng hỗ trợ đẩy trạng thái sang bộ nhớ CPU). DeepSpeed vẫn là lựa chọn quen thuộc khi tác vụ cần đẩy dữ liệu ra tới ổ NVMe hoặc khi một framework khác xây dựng trực tiếp trên nền nó.

<!--en:3ffc5da7-->
**Megatron Core và TorchTitan.** Đây là hai thư viện chuyên trị tiền huấn luyện quy mô lớn. Megatron Core của NVIDIA lập trình sẵn song song tensor, đường ống, ngữ cảnh và chuyên gia kèm huấn luyện FP8 và FP4; Megatron-LM là ngăn xếp huấn luyện tham chiếu của nó. TorchTitan là đối trọng thuần PyTorch: một ngăn xếp tham chiếu gọn gàng phối hợp FSDP2 với song song tensor, đường ống, ngữ cảnh và chuyên gia, đi kèm định nghĩa sẵn các mô hình như Llama 3 (405B) và DeepSeek-V3 cùng số đo hiệu năng công bố trên quy mô tới 512 GPU. Cả hai đều phù hợp cho những mô hình đòi hỏi kết hợp nhiều chiều song song cùng lúc.

<!--en:55007933-->
**Giao diện tinh chỉnh chuyên dụng.** Unsloth khởi đầu bằng việc tăng tốc mạnh LoRA và QLoRA đơn GPU nhờ các kernel hợp nhất (fused kernel), nay đã mở rộng sang tinh chỉnh toàn phần, GRPO và đa GPU; mức tăng tốc cụ thể phụ thuộc vào kiến trúc mô hình, độ dài chuỗi và phần cứng. Axolotl điều khiển cả tinh chỉnh toàn phần lẫn tinh chỉnh tiết kiệm tham số trên một hoặc nhiều nút chỉ từ một tệp cấu hình YAML duy nhất với tầng thực thi FSDP2 và DeepSpeed. LLaMA-Factory bao phủ dải tính năng tương tự kèm giao diện web trực quan. Riêng gói `torchtune` của nhóm PyTorch đã ngừng phát triển tích cực vào năm 2025.

<!--en:dc2faa5a-->
**JAX.** MaxText là ngăn xếp tham chiếu chuẩn cho tiền huấn luyện và hậu huấn luyện trên cả TPU lẫn GPU. Dự án Marin (huấn luyện bằng Levanter) ghi chép trọn vẹn toàn bộ các đợt chạy từ dữ liệu thô tới mô hình cuối cùng – kể cả những thí nghiệm thất bại – đồng thời công bố mở mã nguồn, đường ống dữ liệu và nhật ký để cộng đồng có thể tái lập đầy đủ.

<!--en:7c97c656-->
**Hậu huấn luyện bằng học tăng cường.** Thư viện veRL kết hợp khâu huấn luyện bằng FSDP, FSDP2 hoặc Megatron với khâu sinh quỹ đạo mẫu bằng vLLM hoặc SGLang. OpenRLHF xây dựng trên nền Ray, DeepSpeed và vLLM.

<!--en:d0d1298e-->
### Chọn công cụ theo quy mô

<!--en:9ff3d72f-->
:Công cụ huấn luyện phân theo quy mô (tính đến tháng 11 năm 2026)

<!--en:a4983b78-->
| Quy mô | Tác vụ điển hình | Công cụ nên dùng |

<!--en:c8af2005-->
| 1 GPU, ≥ 8 GB | tinh chỉnh LoRA/QLoRA ≤ 8B | Unsloth, hoặc PEFT + Trainer |

<!--en:991f291b-->
| 1 nút, 2–8 GPU | tinh chỉnh toàn phần tới ~30B, DDP/FSDP2 | Accelerate hoặc Axolotl |

<!--en:0a41747f-->
| vài nút | tinh chỉnh mô hình lớn, tiền huấn luyện nhỏ | FSDP2 + torchrun, DeepSpeed |

<!--en:ae7e196c-->
| nhiều nút | tiền huấn luyện quy mô lớn, MoE | Megatron Core, TorchTitan, MaxText |

<!--en:9bb29cd5-->
| hậu huấn luyện RL | đường ống GRPO/DPO | TRL (quy mô nhỏ), veRL/OpenRLHF (quy mô lớn) |

<!--en:25d603b1-->
Các ngưỡng kích thước mô hình trong bảng suy trực tiếp từ quy tắc 16 byte mỗi tham số khi tinh chỉnh toàn phần: tám GPU 80 GB chứa vừa trạng thái của khoảng 30B tham số mà vẫn còn dư chỗ cho kích hoạt. Hãy luôn chọn dòng đơn giản nhất đáp ứng được ràng buộc thực đo của bạn, bởi càng xuống các dòng bên dưới thì khối lượng cấu hình càng phức tạp.

<!--en:d6d63535-->
## Chịu lỗi trong các đợt chạy dài ngày

<!--en:154ed00e-->
Một đợt huấn luyện sập vào ngày thứ mười mà không thể khôi phục tiếp đồng nghĩa mười ngày chạy trắng tay. Khi số lượng máy thợ và thời lượng tác vụ cùng tăng lên, sự cố phần cứng, rớt mạng và lỗi phần mềm trở thành chuyện cơm bữa hằng ngày; do đó quy trình khôi phục phải được thiết kế và kiểm thử nghiêm túc không kém gì bản thân vòng lặp huấn luyện.

<!--en:4e6556dd-->
* **Lưu checkpoint đầy đủ và nguyên tử.** Một checkpoint có thể tiếp tục chạy chuẩn xác phải giữ trọn trạng thái mô hình và bộ tối ưu, lịch biểu tốc độ học cùng bộ đếm bước, vị trí hiện tại của bộ nạp dữ liệu và trạng thái bộ sinh số ngẫu nhiên (RNG). Hãy ghi dữ liệu ra đường dẫn tạm rồi mới đổi tên tệp khi hoàn tất để sự cố sập tiến trình giữa lúc đang ghi không bao giờ phá hỏng checkpoint hợp lệ liền trước; luôn giữ lại nhiều hơn một bản cho tới khi quy trình khôi phục đã được kiểm chứng. Lưu checkpoint phân mảnh theo từng tiến trình giúp tránh phải gom toàn bộ mô hình vượt quá bộ nhớ RAM của bất kỳ máy chủ đơn lẻ nào.

<!--en:f24f9752-->
* **Diễn tập khôi phục thực tế.** Hãy chủ động giết ngang tác vụ đang chạy, khôi phục lại trên các máy thợ mới tinh và kiểm tra xem giá trị mất mát, bộ đếm bước cùng vị trí dữ liệu có nối tiếp mượt mà như chưa hề có sự cố hay không. Bắt buộc phải kiểm thử khôi phục trước khi đặt niềm tin vào máy ảo giá rẻ dạng spot (:numref:`sec_cloud_instances`), nơi mọi khoản tiết kiệm chi phí đều tùy thuộc vào khả năng chạy tiếp trơn tru sau mỗi lần bị thu hồi máy.

<!--en:99bf43c1-->
* **Luôn cấp đủ dữ liệu cho bộ tăng tốc.** Hãy đo đạc hiệu năng khâu nạp dữ liệu tách riêng khỏi khâu tính toán: tốc độ đọc kho lưu trữ, giải mã và tăng cường dữ liệu, tách token và truyền từ máy chủ sang thiết bị. Một GPU phải ngồi chờ dữ liệu đầu vào sẽ tụt thê thảm thông lượng, và việc lắp thêm GPU vào một tác vụ đang nghẽn ở khâu dữ liệu chỉ làm tăng tranh chấp truy cập chứ không hề tăng tốc độ.

<!--en:7ec275cf-->
* **Giám sát song hành cả độ hội tụ lẫn tốc độ.** Tốc độ xử lý token cao chót vót không nói lên điều gì về việc hàm mất mát có giảm đúng hay không. Hãy ghi nhật ký cả hai đại lượng, cộng thêm thời gian tiêu tốn trong các phép truyền thông tập thể và thời gian ghi checkpoint. Khi gỡ lỗi phân tán, hãy cô lập và tái hiện lỗi trên một tiến trình trước, rồi lên một nút, sau cùng mới ra nhiều nút, đồng thời luôn in kèm mã tiến trình (rank) và tên máy chủ trên mọi dòng nhật ký.

<!--en:2ec91de0-->
Những nguyên tắc thực hành trên giúp đợt huấn luyện luôn khởi động lại được, song bản thân mỗi lần lưu checkpoint và mỗi lần khởi động lại đều tiêu tốn thời gian; các bài tập dưới đây sẽ tính toán chính xác cách chi phí đó ấn định chu kỳ lưu checkpoint tối ưu ứng với từng tần suất sự cố.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:dffc5f25-->
Huấn luyện phân tán phân hoạch batch dữ liệu, trạng thái huấn luyện, các tầng mạng hoặc chuỗi đầu vào qua nhiều máy thợ. Xuất phát từ đường cơ sở đơn GPU đã đo đạc, hãy dùng DDP chừng nào trạng thái mô hình còn nằm vừa trong bộ nhớ, chuyển sang FSDP hoặc ZeRO khi trạng thái tràn khỏi một thiết bị, và chỉ bổ sung song song tensor, đường ống, ngữ cảnh hoặc chuyên gia khi quy mô mô hình thực sự đòi hỏi – đồng thời giữ song song tensor nặng về truyền thông nằm gọn bên trong một nút NVLink. Vì bộ nhớ đỉnh là tổng của nhiều thành phần tách biệt, mỗi kỹ thuật từ phân mảnh trạng thái, lưu checkpoint kích hoạt, tích lũy gradient, đẩy ra bộ nhớ máy chủ cho tới LoRA đều thu nhỏ một số hạng cụ thể với chi phí đánh đổi dự đoán được về truyền thông, tính toán lại hoặc thời gian truyền dữ liệu. Tính đến tháng 11 năm 2026, các lựa chọn phổ biến gồm Unsloth hoặc PEFT trên một GPU, Accelerate hoặc Axolotl kết hợp FSDP2 trên một nút, Megatron Core, TorchTitan hoặc MaxText cho tiền huấn luyện đa nút, và TRL hoặc veRL cho hậu huấn luyện học tăng cường. Những đợt chạy kéo dài nhiều tuần chỉ về đích an toàn khi checkpoint được lưu đầy đủ và nguyên tử, kịch bản khôi phục được diễn tập từ trước, đường ống dữ liệu theo kịp tốc độ tính toán và chỉ số hội tụ luôn được giám sát song hành cùng thông lượng.

<!--en:2294243a-->
## Bài tập

<!--en:2c003954-->
1. **Kích thước batch toàn cục.** Một tác vụ tiền huấn luyện dùng các chuỗi dài 4096 token với kích thước batch toàn cục $2^{22} \approx 4.2$ triệu token, tức 1024 chuỗi trong mỗi bước cập nhật bộ tối ưu. Mỗi GPU chứa được tối đa 4 chuỗi trong một microbatch.
    1. Ứng với $N_{\textrm{ranks}} \in \{32, 64, 128, 256\}$, hãy chọn $B_{\textrm{device}}$ và $N_{\textrm{accumulation}}$ trong :eqref:`eq_global_batch` sao cho batch toàn cục giữ nguyên ở mức 1024 chuỗi với số bước tích lũy ít nhất có thể. Quy mô tổng số GPU lớn nhất có thể huấn luyện batch toàn cục này chỉ bằng song song dữ liệu thuần túy là bao nhiêu?
    1. Giả sử một microbatch 4 chuỗi tốn thời gian $t_{\textrm{mb}}$ và phép gom trung bình gradient ở cuối mỗi bước cập nhật bộ tối ưu tốn thời gian $t_{\textrm{ar}}$, không chồng lấp với tính toán. Hãy viết biểu thức thời gian cho mỗi bước bộ tối ưu và số token xử lý mỗi giây trên từng GPU theo hàm của $N_{\textrm{ranks}}$. Với $t_{\textrm{ar}} = 2t_{\textrm{mb}}$, tổng thời gian huấn luyện trên một số lượng token cố định giảm đi bao nhiêu lần khi nhân đôi số lượng GPU từ 32 lên 64, và từ 128 lên 256? Yếu tố nào chặn trần hệ số tăng tốc khi số lượng GPU tăng lớn?
    1. Một đồng nghiệp chuyển tác vụ từ 64 lên 128 GPU nhưng giữ nguyên cả $B_{\textrm{device}}$ lẫn $N_{\textrm{accumulation}}$. Khi đó kích thước batch toàn cục và tổng số bước cập nhật bộ tối ưu trên một ngân sách token cố định thay đổi như thế nào? Đối với các thuật toán thích nghi như Adam, :numref:`sec_batch_size` co giãn tốc độ học theo căn bậc hai của kích thước batch, $\eta(b) = \sqrt{b/b_0}\,\eta_0$, trong đó $\eta_0$ đã được tinh chỉnh tại cỡ batch $b_0$. Quy tắc này gợi ý mức tốc độ học mới bằng bao nhiêu nếu giữ nguyên batch lớn đó, và chuyện gì sẽ xảy ra với giai đoạn khởi động nếu lịch khởi động đang khai báo theo số bước?
   :exlabel:`ex_training-systems-global-batch`

<!--en:8a871c5d-->
1. [code] **Các phân mảnh đánh giá có đệm mẫu.** Một tập đánh giá gồm 10 001 mẫu được chấm trên 8 tiến trình, trong đó tiến trình $r$ duyệt qua `DistributedSampler(dataset, num_replicas=8, rank=r, shuffle=False)`. Nhờ `num_replicas` và `rank` được truyền tường minh, chỉ một tiến trình đơn lẻ cũng có thể khởi tạo bộ lấy mẫu của cả 8 tiến trình để khảo sát mà không cần bật nhóm tiến trình phân tán.
    1. Hãy thu thập danh sách chỉ số của cả 8 bộ lấy mẫu ứng với `dataset = list(range(10001))`. Tổng cộng có bao nhiêu chỉ số được sinh ra, những mẫu nào xuất hiện hai lần và các mẫu trùng lặp này có thể làm lệch độ chính xác đo được tối đa bao nhiêu điểm phần trăm?
    1. Hãy lặp lại thí nghiệm với `drop_last=True`. Khi đó những mẫu nào không bao giờ được đưa vào đánh giá?
    1. Hãy viết quy trình đánh giá chính xác tuyệt đối, trong đó các tiến trình phân hoạch tập 10 001 mẫu không đệm, mỗi tiến trình tự đếm số dự đoán đúng cùng tổng số mẫu của riêng mình rồi cộng gộp hai con đếm qua `torch.distributed.all_reduce`. Hãy kiểm thử phép gộp ngay trên một tiến trình bằng cách mô phỏng 8 tiến trình với dự đoán ngẫu nhiên và thay phép all-reduce bằng phép lấy tổng qua 8 tiến trình. Vì sao trung bình cộng đơn giản của 8 giá trị độ chính xác trên từng tiến trình lại không cho kết quả chính xác trên các phân mảnh này?
   :exlabel:`ex_training-systems-padded-evaluation`

<!--en:eb54014a-->
1. [code] **Tính tương đương khi khôi phục giữa chừng.** Một lần chạy khôi phục chỉ được coi là đúng đắn khi nó tính ra bộ tham số trùng khít với lần chạy liền mạch không gián đoạn. Hãy dựng một thí nghiệm nhỏ trên CPU: mạng MLP hai tầng có dropout, huấn luyện trên 1024 mẫu ngẫu nhiên gồm 20 đặc trưng bằng bộ tối ưu Adam kèm lịch khởi động `LambdaLR`. Dữ liệu đi qua một `DataLoader` có kích thước batch 32 và bật `shuffle=True`, trong đó thứ tự xáo trộn mỗi epoch nhận hạt giống từ một đối tượng `torch.Generator` riêng.
    1. Lần thứ nhất, hãy huấn luyện liền mạch 64 bước không nghỉ. Ở lần chạy thứ hai, hãy huấn luyện 40 bước, lưu checkpoint, khởi tạo mới hoàn toàn mô hình, bộ tối ưu, bộ lập lịch và bộ nạp dữ liệu từ một hạt giống khác, nạp khôi phục checkpoint rồi huấn luyện nốt 24 bước còn lại. Hãy làm cho tham số cuối cùng của hai lần chạy trùng khớp tới từng bit. Đối tượng nào trong thí nghiệm này nắm giữ từng mảnh trạng thái liệt kê trong :numref:`subsec_training_long_run`, và thao tác khôi phục làm cách nào để đưa bộ nạp dữ liệu tiếp tục đúng vào lưng chừng một epoch?
    1. Hãy lần lượt bỏ sót từng mảnh trạng thái khi khôi phục và báo cáo độ lệch tham số lớn nhất sau 64 bước. Những thiếu sót nào sẽ lộ diện ngay trên đường cong mất mát, và những thiếu sót nào âm thầm lọt qua không để lại dấu hiệu rõ ràng?
    1. Hãy mô phỏng sự cố sập máy ngay giữa lệnh `torch.save` bằng cách chỉ ghi một nửa đầu dãy byte của checkpoint ra đường dẫn đích rồi thử nạp tệp đó lên. Tiếp theo, hãy đổi sang quy trình ghi mỗi checkpoint ra tệp tạm nằm cùng thư mục rồi chuyển vào vị trí đích bằng `os.replace`. Vì sao dưới quy trình thứ hai, đường dẫn đích luôn chứa một checkpoint nguyên vẹn – hoặc bản cũ hoặc bản mới – bất kể tiến trình huấn luyện bị sập ở thời điểm nào? Sự cố mất điện đột ngột có thể kịp ghi thao tác đổi tên xuống đĩa trước cả nội dung dữ liệu của tệp. Quy trình trên cần gọi bổ sung những lệnh hệ thống nào để sống sót an toàn qua cả sự cố mất điện?
   :exlabel:`ex_training-systems-resume-parity`

<!--en:e5fa1b8d-->
1. **Đẩy bộ tối ưu sang bộ nhớ máy chủ.** ● ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` giữ tham số 16-bit trên GPU để chạy lượt truyền xuôi và truyền ngược, đồng thời đặt bản tham số chính FP32 cùng hai mômen của Adam trong bộ nhớ RAM máy chủ để CPU thực hiện phép cập nhật. Ở mỗi bước, hệ thống gửi gradient 16-bit lên máy chủ rồi nhận lại tham số 16-bit vừa cập nhật. Bài báo gốc dùng FP16 – có kích thước byte bằng hệt BF16. Xét một mô hình 7B chạy trên một GPU duy trì tốc độ thực tế 400 TFLOP/s, nối qua bus PCIe tốc độ 50 GB/s mỗi chiều tới một máy chủ có băng thông bộ nhớ RAM đạt 200 GB/s.
    1. Hãy tính tổng thời gian mỗi bước của hai lượt truyền dữ liệu qua PCIe khi chạy nối tiếp nhau.
    1. Bước cập nhật trên CPU bị giới hạn bởi băng thông truy cập RAM. Hãy đếm tổng số byte trên mỗi tham số mà một phép cập nhật Adam phải đọc và ghi trong cách bố trí dữ liệu này, từ đó ước lượng thời gian CPU chạy bước cập nhật.
    1. Một lượt truyền xuôi cộng truyền ngược tiêu tốn xấp xỉ $6N$ FLOP trên mỗi token cho mô hình $N$ tham số (:numref:`sec_scaling-laws`). Mỗi bước phải xử lý tối thiểu bao nhiêu token để tổng thời gian truyền PCIe và cập nhật CPU chiếm chưa tới 20% tổng thời gian bước khi chưa chồng lấp bất kỳ khâu nào?
    1. Cơ chế cập nhật tham số trễ một bước của ZeRO-Offload cho CPU tính phép cập nhật từ gradient của bước $k$ đồng thời trong lúc GPU chạy lượt truyền xuôi và truyền ngược của bước $k + 1$ bằng bộ tham số do gradient bước $k - 1$ tạo ra. Dưới điều kiện nào thì bước cập nhật trên CPU hoàn toàn không làm tốn thêm thời gian chờ? Độ trễ một bước đó làm thay đổi điều gì ở bài toán tối ưu hóa?
   :exlabel:`ex_training-systems-optimizer-offload`

<!--en:468cec61-->
1. **Khôi phục trên ít máy thợ hơn.** ● Một tác vụ đang huấn luyện bằng FSDP trên 64 tiến trình với $B_{\textrm{device}} = 4$ chuỗi và $N_{\textrm{accumulation}} = 4$, ghi checkpoint phân mảnh, nay buộc phải khôi phục chạy tiếp trên 48 tiến trình sau khi hỏng mất hai nút máy chủ.
    1. Hãy phân loại các thành phần bên trong một checkpoint khôi phục được – theo danh sách trong :numref:`subsec_training_long_run` – thành nhóm trạng thái giống hệt nhau trên mọi tiến trình và nhóm trạng thái khác nhau giữa các tiến trình. Với từng thành phần riêng theo tiến trình, hãy nêu rõ quy trình khôi phục phải xử lý ra sao khi tổng số tiến trình thay đổi.
    1. Hãy chỉ ra rằng trên 48 tiến trình, không tồn tại cặp số nguyên $B_{\textrm{device}}$ và $N_{\textrm{accumulation}}$ nào tái tạo lại đúng kích thước batch toàn cục 1024 chuỗi. Hãy so sánh hai cách xử lý – chấp nhận đổi kích thước batch toàn cục hoặc chia microbatch không đều nhau giữa các tiến trình – xét theo tác động lên động lực tối ưu hóa và yêu cầu điều chỉnh cách chuẩn hóa hàm mất mát của từng phương án.
    1. Hãy thiết kế một quy ước đánh thứ tự dữ liệu sao cho lần chạy khôi phục vẫn duyệt qua mọi mẫu còn lại của epoch đang dở đúng một lần duy nhất với bất kỳ số lượng tiến trình nào. Vì sao việc chỉ lưu vị trí cục bộ của từng tiến trình trong phân mảnh riêng của nó là không đủ?
   :exlabel:`ex_training-systems-elastic-resume`

<!--en:1f7c36d7-->
1. [extended] **Lịch biểu đường ống.** ●● Một đường ống gồm $p$ chặng huấn luyện trên $m$ microbatch trong mỗi bước bộ tối ưu. Lượt truyền xuôi của một microbatch đi qua một chặng mất thời gian $t_f$, còn lượt truyền ngược tương ứng mất $t_b = 2t_f$. Mỗi chặng chỉ được chạy lượt truyền xuôi của microbatch thứ $j$ sau khi chặng đứng liền trước đã chạy xong lượt xuôi đó, và chỉ chạy lượt truyền ngược của $j$ sau khi chặng đứng liền sau đã hoàn tất lượt ngược của $j$. Mỗi chặng phải giữ kích hoạt của microbatch $j$ trong bộ nhớ từ lúc chạy xong lượt xuôi cho tới khi chạy xong lượt ngược của chính nó. Lịch biểu GPipe :cite:`Huang.Cheng.Bapna.ea.2019` chạy toàn bộ các lượt xuôi rồi mới chạy toàn bộ các lượt ngược, trong khi lịch biểu 1F1B của :citet:`Narayanan.Shoeybi.Casper.ea.2021` chỉ chạy vài lượt xuôi khởi động rồi chuyển sang luân phiên một xuôi một ngược. Tỷ lệ khoảng trống của một lịch biểu được định nghĩa bằng thời gian hoàn tất bước trừ đi thời gian lý tưởng $m(t_f + t_b)$, tất cả chia cho thời gian lý tưởng.
    1. Hãy viết trình mô phỏng nhận đầu vào là thứ tự các phép toán trên từng chặng, kích hoạt mỗi phép toán ngay khi chặng đó rảnh và dữ liệu đầu vào đã sẵn sàng, rồi trả về tổng thời gian bước cùng số lượng microbatch lớn nhất mà từng chặng phải giữ kích hoạt đồng thời.
    1. Hãy sinh dãy thứ tự phép toán của GPipe và 1F1B cho $p$ và $m$ bất kỳ, trong đó xác định rõ số lượt truyền xuôi khởi động mà từng chặng của 1F1B cần chạy. Thực thi mô phỏng cho $p \in \{2, 4, 8\}$ và $m \in \{1, 4, 8, 32\}$. Từ kết quả thu được, hãy rút ra công thức tỷ lệ khoảng trống và mức bộ nhớ kích hoạt đỉnh của từng lịch biểu theo hàm của $p$ và $m$.
    1. Trong cách gán chặng đan xen của :citet:`Narayanan.Shoeybi.Casper.ea.2021`, mỗi thiết bị nắm giữ $v$ cụm tầng không liên tiếp nhau. Khi đó mỗi microbatch đi qua tổng cộng $pv$ chặng ảo và ghé thăm từng thiết bị $v$ lần, mỗi lần tốn chi phí tính toán bằng $1/v$ ban đầu. Hãy mô phỏng sơ đồ này cho $v \in \{1, 2, 4\}$ theo kiểu chạy hết toàn bộ lượt xuôi trước. Tỷ lệ khoảng trống và tổng số lượt truyền điểm-tới-điểm trong mỗi bước phụ thuộc vào $v$ như thế nào?
    1. Khi bọc thêm song song dữ liệu bậc $d$ bên ngoài đường ống với mỗi microbatch chứa $b$ chuỗi, kích thước batch toàn cục 1024 chuỗi của bài tập :exref:`ex_training-systems-global-batch` cho ta $m = 1024/(db)$. Với $p = 8$ và $b = 1$, hãy tính tỷ lệ khoảng trống của lịch 1F1B tại $d = 8$, 16 và 64. Yếu tố nào giới hạn bậc song song dữ liệu tối đa của một tác vụ dùng song song đường ống khi kích thước batch toàn cục cố định?
   :exlabel:`ex_training-systems-pipeline-schedules`

<!--en:27107f33-->
[Thảo luận](https://d2l.discourse.group/t/36846)

<!--en:4b9e61de-->
Huấn luyện mô hình phân tán: DDP, FSDP/ZeRO, song song 3D và khả năng chịu lỗi<br>**thang mở rộng quy mô · DDP so với FSDP2 · song song tensor và đường ống · bất biến batch toàn cục · phân mảnh bộ nhớ · ZeRO-Offload · checkpoint nguyên tử**

<!--en:4333579a-->
::: {.slide title="Vì sao huấn luyện trên một bộ tăng tốc duy nhất đụng tường"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:a10504d6-->
- **Bức tường bộ nhớ đơn GPU ở mô hình 7B ($112\text{ GB}$):** Adam độ chính xác hỗn hợp phải giữ trọng số BF16 ($14\text{ GB}$), gradient BF16 ($14\text{ GB}$), trọng số chính FP32 ($28\text{ GB}$) và hai mômen Adam FP32 là $m, v$ ($56\text{ GB}$) – vượt quá card H100 $80\text{ GB}$ trước cả khi tính tới kích hoạt.

<!--en:010aba3a-->
- **Bốn trục phân hoạch:** Chia batch (DDP), chia trạng thái huấn luyện (FSDP/ZeRO), chia ma trận trong tầng / chặng tầng (TP/PP) hoặc chia chuỗi / chuyên gia (CP/EP).

<!--en:12aa0b35-->
- **Nguyên tắc vàng:** Khởi đầu từ mốc cơ sở 1 GPU đã kiểm chứng rồi mới leo từng bậc thang một.

<!--en:7b517e9c-->
::: {.slide title="Thang mở rộng quy mô phân tán"}

<!--en:30faf367-->
[Mở rộng quy mô tuần tự]{.kicker}

<!--en:a69f9ac3-->
Leo từng bậc thang theo đúng thứ tự tăng dần khối lượng truyền thông và độ phức tạp kỹ thuật:

<!--en:bdd325e9-->
1. **Đường cơ sở một bộ tăng tốc:** Xác nhận hội tụ mất mát, thông lượng tok/s, bộ nhớ đỉnh và quy trình khôi phục checkpoint.

<!--en:049fa70e-->
2. **Song song dữ liệu (DDP):** Nhân bản mô hình lên mọi GPU, chia lát batch và `all_reduce` gradient mỗi bước một lần. Luôn ưu tiên DDP chừng nào trạng thái còn vừa trên một GPU.

<!--en:021cf049-->
3. **Song song dữ liệu phân mảnh toàn phần (FSDP / ZeRO-3):** Phân mảnh tham số, gradient và trạng thái bộ tối ưu qua $W$ GPU; gọi `all_gather` từng tầng ngay lúc cần tính (lưu lượng $\sim 1.5\times$ DDP).

<!--en:e65169f9-->
4. **Kết hợp song song 3D/4D (TP / PP / CP / EP):** Chia nhỏ từng tầng, chặng tầng, chiều dài chuỗi hoặc chuyên gia khi chỉ riêng một tầng hay kích hoạt đã vượt sức chứa thiết bị.

<!--en:7a5961de-->
::: {.slide title="Song song dữ liệu (DDP) so với FSDP2 / NamedSharding"}

<!--en:4fe76198-->
[Bậc thang 2 và 3]{.kicker}

<!--en:2b492f7e-->
- **Bậc 2: DDP (`DistributedDataParallel`):** Nhân bản toàn bộ trạng thái $16N$ lên mọi GPU rồi lấy trung bình gradient theo bucket qua `all_reduce` (lưu lượng $\approx 2S$); lựa chọn tốt nhất mỗi khi đủ bộ nhớ.

<!--en:8969e8c6-->
- **Bậc 3: FSDP2 (`fully_shard` / `DTensor` và `NamedSharding` của JAX):** Chia đều tham số, gradient cùng mômen Adam cho $W$ ($16N/W$), chồng lấp `all_gather` và `reduce_scatter` theo từng tầng (lưu lượng $\approx 3S = 1.5\times$ DDP).

<!--en:feb12591-->
::: {.slide title="Song song tensor, đường ống, ngữ cảnh và chuyên gia"}

<!--en:bc8ffa14-->
[Bậc 4: các trục mô hình và chuỗi]{.kicker}

<!--en:7dd7bf96-->
- **Chia nội tầng so với chia liên tầng:** Song song tensor (TP) cắt ma trận ngay bên trong mỗi khối (2 phép gom tập thể/tầng nằm thẳng trên đường găng), trong khi song song đường ống (PP) chỉ truyền kích hoạt điểm-tới-điểm tại ranh giới chặng.

<!--en:5faef273-->
- **Quy tắc khớp cấu trúc phần cứng (*Ultra-Scale Playbook*):** Giữ **TP tần suất cao gói gọn trong một nút NVLink 8 GPU** ($450\text{--}900\text{ GB/s}$; kéo TP qua hai nút làm mất $-43\%$), và mở rộng **PP + FSDP/DDP xuyên qua các nút**.

<!--en:83d4d72a-->
::: {.slide title="Lịch biểu đường ống: khoảng trống và bộ nhớ giữa GPipe và 1F1B"}

<!--en:b208fad1-->
[Cơ chế đường ống]{.kicker}

<!--en:a9bf4ba1-->
- **GPipe (chạy hết $m$ lượt xuôi rồi mới chạy $m$ lượt ngược):** Cần $m \gg p$ để thu nhỏ tỷ lệ khoảng trống nhàn rỗi, buộc chặng 1 phải giữ **cùng lúc toàn bộ kích hoạt của cả $m$ microbatch** (bộ nhớ $O(m)$).

<!--en:1d99dac9-->
- **Lịch biểu 1F1B:** Luân phiên 1 lượt truyền xuôi và 1 lượt truyền ngược ngay sau giai đoạn khởi động, đạt cùng tỷ lệ khoảng trống $(p-1)/m$ nhưng chặn trên số kích hoạt phải giữ đồng thời ở mức **$\le p$ microbatch**.

<!--en:3ce7aa9b-->
::: {.slide title="Bất biến kích thước batch toàn cục qua mọi bậc thang"}

<!--en:b7775888-->
[Ngữ nghĩa tối ưu hóa]{.kicker}

<!--en:d909aaf0-->
- **Bảo toàn động lực tối ưu hóa:** Tăng gấp đôi $N_{\text{ranks}}$ từ $64 \to 128$ mà quên giảm một nửa $N_{\text{accumulation}}$ sẽ âm thầm **nhân đôi $B_{\text{global}}$** và cắt đôi tổng số bước cập nhật bộ tối ưu.

<!--en:bcd952de-->
- **Khi chủ đích tăng $B_{\text{global}}$:** Nhân tốc độ học của Adam theo tỷ lệ $\sqrt{B/B_0}$ và quy định giai đoạn khởi động theo **số token** thay vì số bước.

<!--en:982da7b6-->
::: {.slide title="Bộ lấy mẫu phân tán và cộng gộp thước đo đánh giá chính xác"}

<!--en:ee33801a-->
[Bẫy sai lệch kết quả]{.kicker}

<!--en:b2201c61-->
- **Lỗi đệm mẫu của `DistributedSampler`:** Cơ chế đệm mặc định lặp lại các mẫu đầu tập để mọi tiến trình đều nhận đủ $\lceil N/W \rceil$ phần tử, làm méo số liệu tập kiểm định.

<!--en:d74770ad-->
- **Đánh giá phân tán chính xác tuyệt đối:** Chia tập mẫu không đệm, đếm cặp số nguyên cục bộ `(correct_r, count_r)` trên từng tiến trình rồi gọi `all_reduce(SUM)` một lần cho tử số và mẫu số riêng biệt.

<!--en:8b290817-->
::: {.slide title="Giải phẫu bộ nhớ huấn luyện đỉnh"}

<!--en:0531592f-->
[Ngân sách bộ nhớ]{.kicker}

<!--en:5cbb6d02-->
Bộ nhớ đỉnh trên mỗi GPU bằng tổng trạng thái mô hình, kích hoạt lưu lại, vùng đệm truyền thông tạm thời và phần phân mảnh của bộ cấp phát:

<!--en:c26dbe97-->
- **Trạng thái Adam độ chính xác hỗn hợp cho mô hình 7B ($16\text{ B/param} = 112\text{ GB}$):**
  - Tham số BF16: $2N = 14\text{ GB}$
  - Gradient BF16: $2N = 14\text{ GB}$
  - Tham số chính FP32: $4N = 28\text{ GB}$
  - Mômen bậc nhất và bậc hai FP32 của Adam ($m, v$): $8N = 56\text{ GB}$

<!--en:f825af10-->
- **Các số hạng động:** Kích hoạt tăng tuyến tính theo $B_{\text{device}} \times T$, trong khi vùng đệm trung chuyển cho truyền thông tập thể cộng thêm $4\text{--}8\text{ GiB}$.

<!--en:966b2c09-->
::: {.slide title="Mô hình hóa bộ nhớ mỗi thiết bị: DDP so với FSDP" layout="tight"}

<!--en:866d757c-->
[Mô hình bộ nhớ thực thi được]{.kicker}

<!--en:2786e9c1-->
Ngay cả khi bỏ qua bản sao trọng số chính $28\text{ GB}$ (còn $84\text{ GiB}$ trạng thái $+ 18\text{ GiB}$ kích hoạt $+ 5\text{ GiB}$ vùng đệm tạm), kịch bản định cỡ của ta vẫn cho thấy rõ vì sao DDP không thể nhét vừa tác vụ tinh chỉnh toàn phần 7B trên dàn GPU 80 GB:

<!--en:5c1dbd2b-->
- **1 GPU thuần túy ($107.0\text{ GiB}$):** Vượt quá sức chứa H100 $80\text{ GB}$.

<!--en:61b01a6c-->
- **DDP 8 GPU + lưu checkpoint kích hoạt ($95.3\text{ GiB/GPU}$):** Lưu checkpoint kéo kích hoạt từ $18\text{ GiB}$ xuống $6.3\text{ GiB}$, nhưng DDP **nhân bản nguyên vẹn cả $84\text{ GiB}$ trạng thái mô hình** trên mọi GPU – vẫn tràn bộ nhớ.

<!--en:fb57d3ee-->
- **FSDP 8 GPU + lưu checkpoint kích hoạt ($21.8\text{ GiB/GPU}$):** Phân mảnh trạng thái cho $8$ cắt trạng thái mỗi GPU xuống còn $10.5\text{ GiB}$, chừa tới gần $60\text{ GiB}$ dư địa để tăng kích thước microbatch.

<!--en:858b6f84-->
::: {.slide title="Mô hình hóa bộ nhớ mỗi thiết bị: DDP so với FSDP (mã nguồn)" layout="tight"}

<!--en:866d757c-2-->
[Mô hình bộ nhớ thực thi được]{.kicker}

<!--en:ed77d72f-->
::: {.slide title="Năm kỹ thuật giảm bộ nhớ trực giao nhau"}

<!--en:8e48918b-->
[Đánh đổi khi tối ưu bộ nhớ]{.kicker}

<!--en:ba6c0ae5-->
- **Phân mảnh và lưu checkpoint kích hoạt:** FSDP2/ZeRO chia trạng thái $16N$ cho $W$ ($\sim 1.5\times$ truyền thông), trong khi lưu checkpoint kích hoạt đánh đổi thêm $+25\text{--}33\%$ FLOP để chỉ giữ đầu vào mỗi khối (vẫn bậc $O(L)$ nhưng chỉ tốn $d$ giá trị mỗi token ở mỗi khối).

<!--en:b62044f9-->
- **Tích lũy, đẩy ra bộ nhớ ngoài và bộ thích nghi:** Tích lũy gradient thu nhỏ microbatch $B_{\text{device}}$, đẩy sang CPU chuyển trọng số chính/Adam qua bus PCIe, còn LoRA/QLoRA đóng băng trọng số gốc để cắt bỏ $>98\%$ trạng thái gradient/bộ tối ưu.

<!--en:1278d0c7-->
::: {.slide title="Số học của kỹ thuật đẩy bộ tối ưu sang CPU (ZeRO-Offload)"}

<!--en:3ab8c8de-->
[Cận roofline máy chủ–thiết bị]{.kicker}

<!--en:64d40f17-->
- **Chi phí đẩy mỗi bước ($1.54\text{ s}$ cho mô hình 7B):** Gửi $14\text{ GB}$ gradient BF16 lên và nhận về $14\text{ GB}$ trọng số BF16 qua PCIe $50\text{ GB/s}$ mất $0.56\text{ s}$, cộng thêm $0.98\text{ s}$ đọc ghi luồng $196\text{ GB}$ ($28\text{ B/param}$) qua RAM DDR của CPU ở băng thông $200\text{ GB/s}$.

<!--en:0fb8ac44-->
- **Khấu hao và cập nhật trễ:** Muốn giữ chi phí offload $< 20\%$ thời gian bước tại tốc độ $400\text{ TFLOP/s}$, mỗi bước cần chứa $\ge 58{,}700\text{ tok/step}$ (hoặc dùng cơ chế cập nhật CPU trễ 1 bước).

<!--en:04ff772f-->
::: {.slide title="Chọn công cụ đơn giản nhất vừa với quy mô của bạn (tháng 11 năm 2026)"}

<!--en:71e8c4d2-->
[Hệ sinh thái phần mềm]{.kicker}

<!--en:f3656b79-->
- **Từ 1 GPU đến 1 nút (2–8 GPU):** Dùng **Unsloth** hoặc **HF PEFT** cho LoRA/QLoRA đơn GPU, và dùng **HF Accelerate**, **Axolotl** hoặc **LLaMA-Factory** cho DDP/FSDP2 trên một nút.

<!--en:fe21b2ca-->
- **Đa nút và hậu huấn luyện RL:** Dùng **PyTorch FSDP2 (`fully_shard`)** hoặc **DeepSpeed** trên cụm vài nút, **TorchTitan / Megatron Core / MaxText** ở quy mô 64–512+ GPU, và **TRL / veRL / OpenRLHF** cho DPO/GRPO.

<!--en:27fd5c3f-->
::: {.slide title="Chịu lỗi: lưu checkpoint đầy đủ và nguyên tử"}

<!--en:9ae90677-->
[Sống sót qua sự cố phần cứng]{.kicker}

<!--en:99fcbc1a-->
- **Gói checkpoint đầy đủ tới từng bit:** Lưu trọn trọng số mô hình phân mảnh, mômen Adam, **trạng thái bộ lập lịch tốc độ học**, bộ đếm bước/token, **con trỏ vị trí dữ liệu** tất định và **trạng thái PRNG** riêng của từng tiến trình.

<!--en:79d99a8b-->
- **Đổi tên nguyên tử an toàn khi sập nguồn:** Tuyệt đối không ghi đè trực tiếp lên `ckpt`; hãy ghi vào `ckpt.tmp`, gọi `f.flush()` + `os.fsync()`, hoán đổi qua **`os.replace("ckpt.tmp", "ckpt")`** rồi gọi `fsync` trên thư mục chứa.

<!--en:4e319fc5-->
::: {.slide title="Kỷ luật vận hành cho các đợt huấn luyện phân tán dài ngày"}

<!--en:07746822-->
[Vận hành thực tế]{.kicker}

<!--en:34318867-->
Bốn thói quen vận hành dưới đây phân định ranh giới giữa những đợt huấn luyện nhiều tuần về đích an toàn với những đợt bị treo hoặc âm thầm phân kỳ:

<!--en:a5c1c392-->
- **1. Diễn tập khôi phục trước ngày khởi chạy đầu tiên:**
  - Chủ động giết tác vụ huấn luyện tại bước 40, khôi phục trên dàn máy thợ mới rồi kiểm tra rằng mất mát, chuẩn gradient và batch dữ liệu của bước 41 khớp từng bit với lần chạy không gián đoạn.
  - Thiết kế thứ tự dữ liệu toàn cục theo chỉ số mẫu để **khôi phục co giãn** vẫn chạy đúng ngay cả khi phải tiếp tục trên 48 GPU sau khi hỏng mất hai nút 8 GPU.

<!--en:ebca2309-->
- **2. Đo đạc đường ống nạp dữ liệu tách riêng khỏi tính toán GPU:**
  - Đo độc lập tốc độ đọc kho lưu trữ, giải mã ảnh/văn bản và chép từ máy chủ sang thiết bị; nhồi thêm GPU vào một tác vụ đang nghẽn I/O chỉ làm tăng tranh chấp ổ lưu trữ.

<!--en:d4c6663d-->
- **3. Giám sát độ hội tụ song hành với thông lượng hệ thống:**
  - Ghi nhật ký `(step, loss, grad_norm, tok/s, collective_ms, ckpt_ms)` đính kèm **mã tiến trình và tên máy chủ** trên mọi dòng nhật ký; khoanh vùng lỗi tăng dần từ $1\text{ process}$ $\to$ $1\text{ node}$ $\to$ $N\text{ nodes}$.

<!--en:0cbe457f-->
::: {.slide title="Kiểm tra khái niệm: phân mảnh, bất biến batch và khôi phục sự cố"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:82bb2da5-->
Hãy giải ba tình huống huấn luyện phân tán sau:

<!--en:5cf54973-->
1. Một tác vụ tiền huấn luyện duy trì kích thước batch toàn cục cố định $B_{\text{global}} = 1{,}024$ chuỗi (mỗi chuỗi dài 4096 token, tổng cộng $\approx 4.2\text{M}$ token), trong đó mỗi GPU giữ tối đa $B_{\text{device}} = 4$ chuỗi trong một microbatch. Hệ số tích lũy gradient tối thiểu $N_{\text{accumulation}}$ trên $N_{\text{ranks}} = 64$ GPU là bao nhiêu, và số lượng GPU tối đa có thể huấn luyện batch toàn cục này chỉ bằng song song dữ liệu thuần túy là bao nhiêu?

<!--en:a990bf3a-->
2. Khi khôi phục từ checkpoint, một đồng nghiệp nạp lại trọng số mô hình, mômen Adam và vị trí bộ nạp dữ liệu nhưng quên khôi phục trạng thái bộ lập lịch `LambdaLR`. Chuyện gì sẽ xảy ra với đợt huấn luyện và chương trình có quăng ngoại lệ báo lỗi không?

<!--en:4d68d2ac-->
3. Vì sao ở mỗi bước FSDP2 truyền thông lượng dữ liệu gấp khoảng $1.5\times$ so với DDP?

<!--en:ea89a84b-->
::: {.slide title="Kiểm tra khái niệm: phân mảnh, bất biến batch và khôi phục sự cố (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:9cf4ce3b-->
1. Trên 64 GPU với $B_{\text{device}} = 4$, ta cần $N_{\text{accumulation}} = 1024 / (64 \times 4) = \mathbf{4}$. Số lượng GPU song song dữ liệu thuần túy lớn nhất (ứng với $B_{\text{device}} = 1, N_{\text{accumulation}} = 1$) là **$N_{\text{ranks}} = 1{,}024$ GPU** (hoặc $256$ GPU nếu giữ $B_{\text{device}} = 4$).

<!--en:228b99e7-->
2. **Chương trình hoàn toàn không quăng ngoại lệ nào**, nhưng tốc độ học bị đặt lại về bước 0 (chạy lại giai đoạn khởi động hoặc nhảy vọt về đỉnh $\eta_{\max}$), **gây gai vọt hàm mất mát đột ngột hoặc âm thầm làm suy giảm độ chính xác cuối cùng**.

<!--en:f3292fb3-->
3. Với $N$ tham số có dung lượng $S = 2N$ byte, DDP chỉ chạy một phép `all_reduce` gradient (gửi/nhận $\approx 2S$ byte mỗi GPU). Ngược lại, FSDP phải chạy một phép `all_gather` trọng số ở lượt xuôi ($S$), thêm một phép `all_gather` trọng số ở lượt ngược ($S$) và một phép `reduce_scatter` gradient ($S$) – tổng cộng **$3S$ byte ($1.5\times$ so với DDP)**.

<!--en:5074c86a-->
::: {.slide title="Tóm tắt: hệ thống huấn luyện đa GPU và phân tán"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:c9292749-->
| Khía cạnh hệ thống | Quy tắc / phương trình cốt lõi | Hướng dẫn kỹ thuật thực hành |

<!--en:69072e13-->
| **Thang mở rộng quy mô** | 1 GPU $\to$ DDP $\to$ FSDP2 $\to$ TP + PP + CP/EP | Dùng DDP chừng nào còn đủ bộ nhớ; kế tiếp phân mảnh bằng FSDP2; giữ TP gói gọn trong một nút NVLink |

<!--en:af500e38-->
| **Kích thước batch toàn cục** | $B_{\text{global}} = B_{\text{device}} \cdot N_{\text{ranks}} \cdot N_{\text{accumulation}}$ | Điều chỉnh $N_{\text{accumulation}}$ hoặc $\eta(B)$ mỗi khi đổi số lượng GPU để giữ bất biến động lực tối ưu |

<!--en:7e8b7a09-->
| **Kiểm đếm bộ nhớ** | $M_{\text{state}} = 16N\text{ B}$ (trọng số/grad BF16 + bản chính/Adam FP32) | Phối hợp có chủ đích FSDP ($\div W$), lưu checkpoint kích hoạt và LoRA/QLoRA để vừa khít VRAM đích |

<!--en:02391c7e-->
| **Lập lịch đường ống** | Tỷ lệ khoảng trống $= (p - 1)/m$ | Dùng **1F1B** thay vì GPipe để chặn trên bộ nhớ kích hoạt đang bay ở mức $p$ microbatch |

<!--en:85329bb7-->
| **Đánh giá phân tán** | $\text{Acc} = (\sum_r c_r) / (\sum_r n_r)$ | Tránh nhân đôi mẫu do đệm trên tập đánh giá; gọi `all_reduce` riêng cho tử số và mẫu số |

<!--en:781c7364-->
| **Khả năng chịu lỗi** | Ghi nguyên tử: `tmp` $\to$ `fsync` $\to$ `os.replace` | Lưu đủ mô hình, bộ tối ưu, lịch tốc độ học, con trỏ dữ liệu và trạng thái RNG; diễn tập khôi phục trước đợt chạy dài/spot |
