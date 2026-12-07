<!--en:b8374a83-->
# Phần cứng

<!--en:6865db47-->
Phần lớn độc giả chạy các notebook của cuốn sách này trên bất kỳ GPU nào sẵn có: máy tính xách tay, notebook lưu trữ trực tuyến hoặc một card đi thuê. Sớm hay muộn họ cũng đặt câu hỏi có nên mua máy riêng hay không và nên mua máy nào. Giả sử bạn muốn tinh chỉnh một mô hình ngôn ngữ 8 tỷ tham số trên tập tài liệu của riêng mình. Bảng thông số kỹ thuật liệt kê hàng chục con số, và chiếc card trông có vẻ nhanh nhất chưa chắc đã chạy nổi mô hình của bạn.

<!--en:0521de38-->
Ba đại lượng quyết định hầu hết mọi lựa chọn như vậy: dung lượng bộ nhớ, băng thông bộ nhớ và thông lượng tính toán. :numref:`sec_hardware` đã giải thích cách ba đại lượng này định hình hành vi của một cỗ máy; mục này bàn về việc nên mua gì. Phương pháp rất rõ ràng: xác định đại lượng đang kìm hãm khối lượng công việc của bạn rồi mua thêm đúng đại lượng đó. Các cấu hình máy và mức giá dưới đây là ảnh chụp thị trường tính đến tháng 11 năm 2026 và chắc chắn sẽ thay đổi; còn phương pháp thì không.

<!--en:a13c92f0-->
**Dung lượng quyết định mô hình có chạy được hay không.** Quá trình huấn luyện phải giữ trong bộ nhớ cả trọng số, gradient và trạng thái bộ tối ưu – gấp nhiều lần kích thước bản thân mô hình – hoặc nhân bản trên từng GPU theo song song dữ liệu phân tán (DDP), hoặc phân mảnh qua các GPU theo song song dữ liệu phân mảnh toàn phần (FSDP) và bộ tối ưu triệt tiêu dư thừa (ZeRO), như ta sẽ thấy trong :numref:`sec_training_systems`. Một mô hình không nhét vừa bộ nhớ thì không thể chạy, dù chiếc card có nhanh đến đâu. **Băng thông quyết định tốc độ mô hình sinh văn bản.** Mỗi token mới đều đòi hỏi đọc toàn bộ các trọng số mà token đó sử dụng, cộng thêm bộ nhớ đệm KV gồm các khóa và giá trị mà cơ chế chú ý lưu giữ cho mọi token đi trước (:numref:`sec_kv-cache`, và ở quy mô phục vụ thực tế trong :numref:`sec_model_serving`). Do đó

<!--en:c85d2288-->
Sau khi mô hình 8B đã được tinh chỉnh và lượng tử hóa trọng số xuống 4 bit, nó đọc khoảng 4.5 GB cho mỗi token ở ngữ cảnh ngắn, nên một card truyền dữ liệu ở mức 900 GB/s sinh được tối đa khoảng 200 token mỗi giây. Ngược lại, khâu xử lý prompt (*prefill*) và quá trình huấn luyện thao tác trên nhiều token cùng lúc và tái sử dụng từng trọng số vừa đọc, nên thông lượng tính toán mới là yếu tố giới hạn chúng. Các dòng máy chênh nhau tới cả bậc độ lớn trên từng trục, thường theo chiều ngược nhau, vì vậy cỗ máy tốt nhất hoàn toàn phụ thuộc vào đặc thù công việc.

<!--en:561b64dc-->
## Yêu cầu từ khối lượng công việc

<!--en:74734a5c-->
Quyết định mua sắm phải bắt đầu từ khối lượng công việc chứ không phải từ chiếc card. Đối với huấn luyện, câu hỏi tiên quyết là liệu bộ nhớ đỉnh (:numref:`fig_tools_memory_fit`) có nằm gọn trong dung lượng máy hay không:

<!--en:d4d68ab5-->
![Bộ nhớ huấn luyện đỉnh vẽ xấp xỉ đúng tỷ lệ cho một mô hình 7B huấn luyện ở BF16 với Adam: gradient, trạng thái bộ tối ưu và kích hoạt chồng lên trên các tham số, và tổng cộng phải nằm gọn trong bộ nhớ bộ tăng tốc kèm khoảng dự phòng.](../img/tools-memory-fit.svg)

<!--en:efd6cea3-->
Tinh chỉnh toàn phần một mô hình 7B cần khoảng 86 GiB, vượt quá dung lượng của mọi dòng card tiêu dùng. QLoRA :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` đóng băng các trọng số gốc, lưu chúng ở định dạng 4 bit và chỉ huấn luyện các ma trận bộ thích nghi (adapter) nhỏ bên cạnh. Kỹ thuật này kéo trạng thái huấn luyện của cùng tác vụ đó từ 78 GiB xuống chỉ còn khoảng 4 GiB, nhờ vậy một số bài toán tinh chỉnh bộ thích nghi trên mô hình 7B chạy vừa trên card 16 GB. Đối với suy luận, ta áp dụng cận giải mã cho từng cỗ máy xét trong mục này:

<!--en:4dc23cbd-->
Tốc độ thực tế còn phụ thuộc vào độ tối ưu của các kernel, nhưng cận lý thuyết này thường dự đoán đúng thứ tự xếp hạng. Máy DGX Spark và một hộp máy Strix Halo có băng thông gần như ngang nhau nên tốc độ giải mã cũng tương đương nhau (:numref:`subsec_hardware-buyers-unified`), mặc dù Spark đắt gấp đôi và có năng lực tính toán vượt trội hơn hẳn.

<!--en:2df7f230-->
![GPU rời kết hợp dung lượng khiêm tốn với băng thông rất cao; máy bộ nhớ hợp nhất đảo ngược sự đánh đổi đó. Một GPU trung tâm dữ liệu đi thuê (H100) đứng đầu trục băng thông; không có lựa chọn nào chạm tới góc trên bên phải, nơi cả dung lượng lẫn băng thông đều cao.](../img/tools-hardware-menu.svg)

<!--en:ec19b250-->
:numref:`fig_tools_hardware_menu` đặt các hệ thống tiêu biểu lên hai trục này. Chúng chia thành hai họ rõ rệt: GPU rời – nhanh nhưng bộ nhớ nhỏ, và hệ thống bộ nhớ hợp nhất – bộ nhớ lớn nhưng chậm hơn. Dòng card máy trạm RTX PRO 6000 bắc cầu nối hai họ đó với mức giá rất cao.

<!--en:61b85b73-->
## GPU rời cho huấn luyện

<!--en:54a89667-->
Đối với phần lớn tác vụ huấn luyện và tinh chỉnh, một GPU rời của NVIDIA mang lại băng thông bộ nhớ cao cùng hệ sinh thái phần mềm rộng khắp, hỗ trợ đầy đủ các framework trong cuốn sách này, FlashAttention, các kernel lượng tử hóa và ngăn xếp CUDA quen thuộc trên máy thuê đám mây.

<!--en:dbe0cef6-->
### RTX 5070 Ti và RTX 3090 đã qua sử dụng

<!--en:af18ceb5-->
Đối với cỗ máy huấn luyện đầu tiên, dung lượng bộ nhớ đặt ra ngưỡng sàn tối thiểu. Card RTX 5070 Ti (16 GB GDDR7 ở băng thông 896 GB/s, 300 W) có giá niêm yết \$749 khi ra mắt và được bán thực tế quanh mức \$1100–1300 tính đến tháng 11 năm 2026. Mười sáu gigabyte chạy được mọi notebook đơn GPU trong cuốn sách này – những bài nặng nhất đạt đỉnh gần 13 GiB – đồng thời chứa vừa các tác vụ tinh chỉnh QLoRA cho mô hình 7–8B; ngược lại, card 12 GB loại bỏ nhiều cấu hình hơn hẳn. Giá bộ nhớ cũng định hình phần còn lại của bộ máy bàn: 64 GB RAM DDR5 tốn khoảng \$1000–1200, xấp xỉ ngang giá chiếc card. Card RTX 3090 đã qua sử dụng (24 GB ở mức 936 GB/s, giá khoảng \$1250–1450) có nhiều bộ nhớ hơn và băng thông tương đương, nhưng tiêu thụ 350 W, thiếu Tensor Core FP8 và FP4, không còn bảo hành và giá hàng cũ đã tăng dần suốt năm 2026.

<!--en:59ecdec3-->
### Máy trạm RTX 5090

<!--en:234f8576-->
Khi 16 hay 24 GB là chưa đủ, nấc kế tiếp trên máy bàn là 32 GB. Card RTX 5090 (32 GB GDDR7 ở mức 1.79 TB/s, 575 W) có giá niêm yết \$1999 nhưng giá bán mới thực tế vào khoảng \$6000–8000 tính đến tháng 11 năm 2026 do nguồn cung khan hiếm. Đây là chiếc card tiêu dùng nhanh nhất: băng thông bằng khoảng một nửa H100, có Tensor Core FP8 và FP4, cùng dung lượng bộ nhớ đủ để tinh chỉnh toàn phần mô hình tới khoảng 2B tham số và tinh chỉnh QLoRA tới khoảng 30B. NVIDIA khuyến nghị nguồn hệ thống 1000 W cho card này; thùng máy phải tản được 575 W nhiệt và đường điện trong phòng phải chịu tải nổi toàn bộ hệ thống. Một cấu hình cân đối (:numref:`fig_tools_workstation`) bổ sung CPU 16 nhân, 64–128 GB RAM và ổ lưu trữ NVMe tốc độ cao, đưa tổng chi phí lên khoảng \$8500–12 500.

<!--en:540e2451-->
![Một máy trạm cân đối cấp dữ liệu kịp cho GPU, lưu trữ dữ liệu cùng checkpoint, đồng thời duy trì nguồn điện và tản nhiệt ổn định khi chạy tải nặng.](../img/tools-workstation.svg)

<!--en:eccc9f6b-->
Các hệ thống tiêu dùng đa GPU – thường ghép từ hai đến bốn card 3090 cũ – giúp cộng dồn dung lượng bộ nhớ. Song song dữ liệu chạy tốt qua PCIe, nhưng bo mạch chủ phổ thông thường chỉ có một khe đạt đủ băng thông tối đa, nên người dựng máy phải tìm tới nền tảng Threadripper hoặc EPYC để có đủ làn PCIe và thường dùng tới hai bộ nguồn. Không dòng card tiêu dùng nào sau thời 3090 còn trang bị NVLink, nên song song tensor vốn nặng về truyền thông mở rộng rất kém. Hãy thuê ngắn hạn một nút đa GPU (:numref:`sec_cloud_instances`) để kiểm tra xem băng thông liên kết có kìm hãm công việc của bạn hay không trước khi quyết định mua.

<!--en:2fa5a551-->
## Máy bộ nhớ hợp nhất cho suy luận

<!--en:fce9a3be-->
![GPU rời phải chép dữ liệu qua lại giữa RAM hệ thống và VRAM; hệ thống bộ nhớ hợp nhất dùng chung một không gian địa chỉ, nhưng dung lượng và băng thông vẫn là hai ràng buộc tách biệt.](../img/tools-memory-path.svg)

<!--en:19b5f8b7-->
Họ máy thứ hai trả lời một câu hỏi khác: không phải bạn huấn luyện nhanh tới đâu, mà là bạn có thể *chạy* mô hình lớn tới mức nào ngay tại nhà. Những hệ thống này cho phép GPU truy cập trực tiếp vào một vùng nhớ LPDDR5X dung lượng lớn – loại bộ nhớ dùng trên máy tính xách tay và điện thoại – mang lại dung lượng dồi dào với băng thông chỉ bằng một phần nhỏ so với GDDR7 hay HBM (:numref:`fig_tools_memory_path`). Cận giải mã chỉ ra ngay sự đánh đổi: mô hình lớn nhét vừa bộ nhớ nhưng giải mã chậm. Riêng mô hình hỗn hợp chuyên gia (MoE) chỉ kích hoạt một vài mạng chuyên gia cho mỗi token, nên chỉ phải đọc phần tham số đang hoạt động và giải mã nhanh hơn hẳn mô hình dày đặc có cùng tổng kích thước.

<!--en:a22622f7-->
:Các dòng máy bộ nhớ hợp nhất cho suy luận cục bộ (tính đến tháng 11 năm 2026)

<!--en:ea79714a-->
| Hệ thống | Bộ nhớ | Băng thông | ≈ Giá | Ghi chú |

<!--en:f6e4ab01-->
| Mini-PC AMD Strix Halo (Ryzen AI Max+ 395) | 128 GB | 256 GB/s | \$3400–4400 | Framework, GMKtec, Minisforum, Beelink và các hãng khác; dùng ROCm hoặc Vulkan trên Linux |

<!--en:9908d388-->
| NVIDIA DGX Spark (GB10) | 64 hoặc 128 GB | 273 GB/s | \$5000 (64 GB, từ đối tác OEM), \$6950 (128 GB) | Kiến trúc Blackwell chạy CUDA gốc; prefill mạnh; ghép cụm tối đa bốn máy qua ConnectX-7 |

<!--en:b1f0ea9e-->
| Mac Studio M5 Max | tối đa 128 GB | 614 GB/s | từ \$2500 | Hệ sinh thái MLX; bản cơ sở có 36 GB ở mức 460 GB/s |

<!--en:59009e0d-->
| Mac Studio M5 Ultra | 96–512 GB | 1.2 TB/s | từ \$5500 | Dung lượng bộ nhớ và băng thông cao nhất trong phân khúc này |

<!--en:d759fe36-->
| MacBook Pro M5 Max | tối đa 128 GB | 614 GB/s | từ \$3600 | Chip M5 Max trong thân máy xách tay; bản cơ sở có 36 GB ở mức 460 GB/s |

<!--en:3d4ba3ed-->
Các số đo thực nghiệm từ cộng đồng bám khá sát thứ tự băng thông. Mô hình MoE gpt-oss-120b có tổng cộng 117B tham số nhưng chỉ dùng khoảng 5B tham số cho mỗi token. Trong các bài đo hiệu năng bằng llama.cpp, mô hình này sinh khoảng 60 token/giây trên DGX Spark và khoảng 50 token/giây trên Strix Halo, còn các bài đánh giá M5 Ultra ghi nhận khoảng 115–120 token/giây với Ollama và MLX. Ngược lại, một mô hình dày đặc 70B lượng tử hóa 4 bit phải đọc khoảng 40 GB mỗi token, nên chỉ riêng cận băng thông đã giữ tốc độ của nó dưới 7 token/giây trên Spark cùng Strix Halo và dưới 30 token/giây trên M5 Ultra. Sự chênh lệch giữa các máy bộc lộ rõ hơn ở khâu prefill: trong cùng bộ đo llama.cpp, các Tensor Core của Spark xử lý một prompt dài 2048 token nhanh gấp khoảng hai lần rưỡi so với Strix Halo. Ngăn xếp phần mềm cũng tạo khác biệt đáng kể (CUDA trên Spark, ROCm hoặc Vulkan trên Strix Halo, MLX trên máy Apple), vì vậy hãy đo trực tiếp trên những mô hình bạn thực sự quan tâm.

<!--en:bcf8a85c-->
## GPU máy trạm

<!--en:784737af-->
Người mua cần đồng thời cả dung lượng lớn lẫn băng thông cao – chẳng hạn để tinh chỉnh mô hình 70B ngay tại nhà – sẽ bước sang phân khúc máy trạm. Card RTX PRO 6000 Blackwell gói gọn 96 GB bộ nhớ GDDR7 ở cùng mức băng thông 1.79 TB/s của 5090. Sản phẩm ra mắt năm 2025 ở mức giá \$8565, và cửa hàng trực tuyến của NVIDIA niêm yết ở mức \$16 000 tính đến tháng 11 năm 2026. Phiên bản Max-Q công suất 300 W có cùng dung lượng bộ nhớ cho phép lắp bốn card trong một thùng máy duy nhất. Hai card gộp lại đạt 192 GB, đủ cho suy luận 70B không lượng tử hóa và tinh chỉnh LoRA 70B; bốn card đạt 384 GB, đủ chứa các mô hình MoE vài trăm tỷ tham số ở định dạng 4 bit. Tuy nhiên, dòng card máy trạm đã bỏ NVLink sau thế hệ Ampere, nên dữ liệu trao đổi giữa các card đi qua PCIe 5.0 với tốc độ khoảng 64 GB/s mỗi chiều – chậm hơn gần ba mươi lần so với bộ nhớ nội bộ trên từng card. Các tác vụ song song dữ liệu và song song đường ống chấp nhận được mức này, còn song song tensor sẽ bị chậm đi rõ rệt.

<!--en:5a61beab-->
Trước một ngân sách lớn như vậy, hãy tính giá phương án thay thế. Khoản tiền \$64 000 cho bốn chiếc card tương đương khoảng 32 000 giờ thuê H100 ở mức giá sàn giao dịch \$2 mỗi giờ (:numref:`tab_cloud_prices`). Mua máy chỉ hòa vốn sau khi tích lũy đủ số giờ làm việc hiệu quả mà chi phí đi thuê tương ứng ngang bằng giá mua:

<!--en:b6d80708-->
Nếu mỗi ngày máy chạy hiệu quả tám giờ thì 5250 giờ tương đương khoảng 1.8 năm, trong khi máy đặt tại nhà thường nhàn rỗi nhiều hơn chủ nhân hình dung. Tiền điện, giá trị thanh lý lại và chênh lệch tốc độ giữa hai hệ thống sẽ làm con số này thay đổi (:exref:`ex_hardware-break-even`). Ở chiều ngược lại, mua máy riêng mang lại quyền riêng tư dữ liệu, không phải xếp hàng chờ cấp phát và giá trị của phần cứng mà bạn toàn quyền tháo lắp, tinh chỉnh.

<!--en:bfd3061c-->
## Nguồn tra cứu số liệu cập nhật

<!--en:58cb0dc5-->
Các mức giá nêu trên sẽ thay đổi và mọi phép đo mới đều cần được kiểm tra chéo. Để tham khảo kinh nghiệm dựng máy và giá thị trường thực tế, hãy xem [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) (các chủ đề tổng hợp phần cứng) và [diễn đàn Level1Techs](https://forum.level1techs.com/) (nhật ký dựng máy đa GPU, ghi chú thực tế về Strix Halo); để đọc bài đánh giá chi tiết các hộp máy Strix Halo, DGX Spark và máy chủ cũ, xem [ServeTheHome](https://www.servethehome.com/); để đối chiếu số liệu đo chuẩn hóa, hãy xem các chuỗi thảo luận đo hiệu năng tại [llama.cpp discussions](https://github.com/ggml-org/llama.cpp/discussions), nơi cộng đồng chạy `llama-bench` trên cùng các tệp mô hình qua nhiều dòng máy khác nhau. [Bài hướng dẫn](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/) của Tim Dettmers (cập nhật lần cuối năm 2023) cung cấp phương pháp chọn GPU dựa trên khối lượng công việc thay vì gợi ý linh kiện hiện hành. Rất nhiều kết quả tìm kiếm về GPU trên mạng là các trang tổng hợp tự động trích dẫn số liệu ước đoán hoặc bịa đặt. Hãy chỉ tin vào bảng thông số chính hãng (datasheet), những người đánh giá có tên tuổi rõ ràng và những con số vượt qua bài kiểm tra cận băng thông giải mã.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:52a27664-->
Lựa chọn phần cứng luôn bắt đầu từ ràng buộc vật lý đang thắt cổ chai: dung lượng bộ nhớ quyết định mô hình có chạy được hay không, băng thông bộ nhớ ấn định tốc độ giải mã tự hồi quy (dự đoán tốc độ sinh token sai lệch trong phạm vi hai lần), còn thông lượng tính toán quyết định tốc độ huấn luyện và prefill prompt. Tính đến tháng 11 năm 2026, card RTX 5070 Ti 16 GB (khoảng \$1100–1300) đóng vai trò card rời khởi điểm cho huấn luyện, RTX 5090 32 GB (khoảng \$6000–8000) là trụ cột cho máy bàn cao cấp kèm yêu cầu khắt khe về nguồn điện và tản nhiệt, còn RTX 3090 cũ đánh đổi bảo hành và định dạng tensor đời mới để lấy 24 GB dung lượng. Các hệ thống bộ nhớ hợp nhất (Strix Halo, DGX Spark và Apple silicon) đảo ngược sự đánh đổi đó khi cung cấp dung lượng lớn ở băng thông thấp hơn, khiến các mô hình hỗn hợp chuyên gia thưa trở nên đặc biệt hấp dẫn trong khi khâu prefill prompt phân hóa rõ những cỗ máy có cùng băng thông. Dòng card máy trạm cỡ RTX PRO 6000 96 GB nối liền hai họ máy ở mức giá năm chữ số USD – khoản đầu tư luôn cần được đặt lên bàn cân so với số giờ thuê đám mây tương đương. Hãy luôn ghi kèm thời điểm cho mọi mức giá bạn tham chiếu, đồng thời kiểm tra chéo số liệu thực nghiệm với bảng thông số chính hãng và kết quả đo chuẩn từ cộng đồng thay vì các trang web tổng hợp tự động.

<!--en:2294243a-->
## Bài tập

<!--en:efe6896b-->
1. [code] **Bộ nhớ huấn luyện.** Hàm `training_memory_gib` tính cho mỗi tham số 2 byte trọng số, 2 byte gradient và 8 byte trạng thái bộ tối ưu, rồi cộng thêm các khoản cố định cho kích hoạt và vùng nhớ tạm.
    1. Huấn luyện độ chính xác hỗn hợp với Adam, theo cách đếm của :citet:`Rajbhandari.Rasley.Ruwase.ea.2020`, lưu giữ 16 byte trên mỗi tham số. Cấu hình mặc định của `training_memory_gib` đã lược bỏ tensor nào, và việc cộng thêm tensor đó làm thay đổi ước lượng cho mô hình 7B ra sao? Dưới cả hai cách đếm, hãy tìm kích thước mô hình lớn nhất có thể tinh chỉnh toàn phần trên các card 16, 24, 32 và 96 GB (coi GB của card xấp xỉ GiB).
    1. LoRA :cite:`Hu.Shen.Wallis.ea.2021` đóng băng trọng số tiền huấn luyện và chỉ huấn luyện các ma trận bộ thích nghi nhỏ bên cạnh. QLoRA :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` còn lưu trọng số đóng băng ở mức 4 bit cộng thêm 0.127 bit trên mỗi tham số cho hằng số lượng tử hóa. Hãy bổ sung vào `training_memory_gib` một đối số biểu diễn tỷ lệ tham số huấn luyện được: tham số đóng băng chỉ tốn số byte lưu trữ nó, còn tham số huấn luyện được vẫn tốn trọng số, gradient và trạng thái bộ tối ưu như trước. Hãy tính giá trị hàm cho mô hình 8B với 1% tham số huấn luyện được cùng các số hạng kích hoạt và vùng nhớ tạm mặc định, một lần cho LoRA với trọng số bf16 đóng băng và một lần cho QLoRA. Phương án tinh chỉnh nào trong hai phương án vừa với card 16 GB? Trong phương án chạy vừa, số hạng nào chiếm dung lượng lớn nhất?
    1. Số hạng kích hoạt thực chất không phải hằng số mà tăng theo số token xử lý trong mỗi bước. Khi bật lưu checkpoint kích hoạt theo từng khối (:numref:`subsec_mp-checkpointing`), mô hình chỉ giữ lại đầu vào của mỗi khối – gồm $d$ giá trị bf16 trên mỗi token – cộng với các kích hoạt bên trong một khối đang được tính lại (ý nhỏ này tạm bỏ qua phần tính lại đó). Hãy gán cho bài toán tinh chỉnh QLoRA ở ý thứ hai kích thước của Llama 3.1 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024`: 32 khối có độ rộng $d = 4096$ và từ vựng 128 256 token. Phần bộ nhớ mà card 16 GB còn chừa lại cho kích hoạt chứa được tối đa bao nhiêu token mỗi bước?
    1. Tầng đầu ra cũng phải giữ một logit bf16 cho mỗi mục từ vựng trên từng token để tính hàm mất mát. Khi tính cả phần logit này thì mỗi bước chứa được bao nhiêu token? Hãy so sánh số byte logit trên mỗi token với số byte đầu vào của các khối trên mỗi token.
   :exlabel:`ex_hardware-training-memory`

<!--en:d7cc792f-->
1. **Độ dài ngữ cảnh và giải mã.** Mỗi bước giải mã đều phải đọc bộ nhớ đệm KV của toàn bộ các token đi trước bên cạnh trọng số; đó là lý do đoạn mã định nghĩa `bandwidth_gbs` tính cho mô hình 8B ở mức 4 bit lưu lượng `active_gb = 4.5` GB mỗi token. Một mô hình gồm $L$ tầng và $H_\textrm{kv}$ đầu khóa-giá trị có số chiều $d_h$ sẽ lưu $2 L H_\textrm{kv} d_h$ giá trị trên mỗi token ngữ cảnh, gồm một khóa và một giá trị cho mỗi đầu ở mỗi tầng (:numref:`sec_kv-cache`). Llama 3.1 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` có 32 tầng và 8 đầu khóa-giá trị số chiều 128, lưu bộ nhớ đệm ở định dạng bf16.
    1. Hãy tính số byte bộ nhớ đệm trên mỗi token. Mức lưu lượng đệm 0.5 GB trong `active_gb` tương ứng với độ dài ngữ cảnh bao nhiêu?
    1. Hãy tính cận trên tốc độ giải mã trên RTX 5070 Ti và trên M5 Ultra ở các độ dài ngữ cảnh 4K, 32K và 128K token, đồng thời cho biết tỷ trọng của bộ nhớ đệm trong tổng số byte đọc mỗi token. Ở những độ dài ngữ cảnh nào trong số đó thì trọng số cùng bộ nhớ đệm vẫn nằm vừa trên card 16 GB?
    1. Lượng tử hóa trọng số từ bf16 xuống 4 bit giúp giảm số byte trọng số đi 4 lần. Thao tác này nâng cận tốc độ giải mã lên gấp bao nhiêu lần ở ngữ cảnh 4K token, và gấp bao nhiêu lần ở ngữ cảnh 128K token? Kết quả đó hàm ý điều gì cho người mua máy phục vụ các tác vụ ngữ cảnh dài?
   :exlabel:`ex_hardware-context-decode`

<!--en:e7e0de89-->
1. **Giải mã với hỗn hợp chuyên gia.** Một mô hình hỗn hợp chuyên gia (MoE) lưu trữ nhiều mạng chuyên gia nhưng chỉ chạy một vài chuyên gia trong số đó cho mỗi token, nên mỗi bước giải mã chỉ đọc các tham số *đang hoạt động*. Xét một mô hình 30B-A3B có tổng cộng 30 tỷ tham số trong đó 3 tỷ tham số hoạt động trên mỗi token, cùng một mô hình dày đặc 30B, cả hai đều dùng trọng số 4-bit. Bỏ qua bộ nhớ đệm KV.
    1. Hãy dùng :eqref:`eq_hardware-buyers-decode` để tính cận trên tốc độ giải mã của cả hai mô hình trên từng hệ thống trong :numref:`tab_unified_memory`. Những hệ thống nào giải mã từng mô hình nhanh hơn 20 token/giây – ngưỡng phổ biến cho trải nghiệm tương tác trực tiếp?
    1. Một mô hình dày đặc 3B ở mức 4 bit đọc số byte mỗi token đúng bằng mô hình MoE nói trên. Mô hình MoE đòi hỏi người mua phải trả thêm chi phí phần cứng gì mà mô hình dày đặc 3B không cần? Những card nào trong `bandwidth_gbs` chạy được mô hình MoE này?
    1. Thẻ mô hình của gpt-oss-120b :cite:`OpenAI.2025` thống kê 114.71B tham số nằm trong các chuyên gia của 36 tầng MoE, 0.96B tham số chú ý và 1.16B tham số trong hai ma trận embedding và đầu ra không buộc chung trọng số (hai ma trận này có kích thước bằng nhau). Mỗi tầng có 128 chuyên gia, trong đó mỗi token chọn dùng 4 chuyên gia. Các chuyên gia được lưu ở định dạng MXFP4 với 4.25 bit mỗi tham số, còn mọi trọng số khác lưu ở bf16. Hãy tính số byte mà một bước giải mã phải đọc, biết phép tra cứu embedding chỉ đọc đúng một hàng. Từ đó hãy chặn trên tốc độ giải mã trên DGX Spark và trên Strix Halo, rồi so sánh các cận này với tốc độ đo bằng llama.cpp được nêu trong :numref:`subsec_hardware-buyers-unified`.
    1. Tốc độ đo thực tế trên DGX Spark vượt quá cận bạn vừa tính. Tệp mô hình llama.cpp đứng sau phép đo đó chiếm 59.02 GiB cho 116.83B tham số. Dung lượng tệp này cho thấy điều gì về định dạng lưu trữ của các trọng số nằm ngoài khối chuyên gia? Hãy tính lại số byte trên mỗi bước giải mã và tỷ lệ phần trăm của từng cận mà tốc độ thực đo đạt tới. Phép so sánh giữa DGX Spark và Strix Halo nói lên điều gì về vai trò của băng thông trong việc dự đoán tốc độ giải mã?
   :exlabel:`ex_hardware-moe-decode`

<!--en:6ec7db4d-->
1. [code] **Điểm hòa vốn có tính chi phí vận hành.** Đoạn mã tính điểm hòa vốn chia `purchase` cho `rental_per_productive_hour`, tức giá thuê đám mây tương ứng với lượng công việc mà máy tự sở hữu hoàn thành trong một giờ chạy hiệu quả.
    1. Máy tự sở hữu còn tiêu thụ điện năng trong mỗi giờ chạy hiệu quả và có thể bán thanh lý lại sau đó. Hãy viết điều kiện hòa vốn theo giá mua $C$, giá trị thanh lý $R$, công suất tiêu thụ tại ổ cắm khi chạy tải $p$, đơn giá điện $e$ trên mỗi kWh và giá thuê $r$ trên mỗi giờ hiệu quả, rồi giải phương trình tìm số giờ chạy hiệu quả $H$.
    1. Hãy tính $H$ cho bộ máy bàn RTX 5070 Ti trong :numref:`subsec_hardware-buyers-training` có giá \$3000, giá trị thanh lý \$800 sau ba năm và tiêu thụ 450 W tại ổ cắm, đặt cạnh một card RTX 4090 thuê trên sàn giao dịch trong :numref:`tab_cloud_prices` giá \$0.35 mỗi giờ với giá điện \$0.20 mỗi kWh. Giả sử trong mỗi giờ card 5070 Ti hoàn thành 70% lượng công việc của một card 4090. Giá trị $H$ tìm được tương ứng với bao nhiêu năm nếu mỗi ngày máy chạy hiệu quả tám giờ?
    1. Đoạn mã trong bài so sánh một thùng máy 5090 với đơn giá thuê phân khúc H100 dưới giả định một giờ trên hai máy hoàn thành lượng công việc như nhau. Hãy dùng :numref:`tab_gpu_specs` để ước lượng xem trong một giờ H100 làm được gấp bao nhiêu lần công việc ở tác vụ huấn luyện bị giới hạn bởi tính toán và ở tác vụ giải mã bị giới hạn bởi băng thông. Hãy tính lại $H$ cho cả hai loại tác vụ với cấu hình máy 5090 trong :numref:`subsec_hardware-buyers-training` lấy ở điểm giữa khoảng giá, không tính giá trị thanh lý và tiêu thụ 900 W tại ổ cắm.
   :exlabel:`ex_hardware-break-even`

<!--en:f9e8b1f3-->
1. **Prefill so với giải mã.** ● Mỗi yêu cầu truy vấn trước hết phải xử lý toàn bộ prompt (prefill) rồi mới sinh câu trả lời từng token một (giải mã). :numref:`subsec_hardware-buyers-unified` cho biết gpt-oss-120b giải mã ở mức khoảng 60 token/giây trên DGX Spark và khoảng 50 token/giây trên Strix Halo. Giả sử khâu prefill chạy đạt 2400 token prompt/giây trên DGX Spark và 1000 token prompt/giây trên Strix Halo, đồng thời mọi câu trả lời đều dài 500 token.
    1. Hãy tính thời gian chờ tới token đầu tiên và tổng thời gian hoàn tất cho một yêu cầu trò chuyện có prompt 500 token và cho một yêu cầu tác nhân lập trình có prompt 30 000 token trên cả hai máy. DGX Spark nhanh hơn gấp bao nhiêu lần ở từng loại yêu cầu? Bản Spark 128 GB có giá cao gấp khoảng hai lần một hộp máy Strix Halo (:numref:`tab_unified_memory`). Với loại khối lượng công việc nào thì mức giá cao gấp đôi đó dễ thuyết phục hơn?
    1. Tính 2 FLOP cho mỗi tham số hoạt động trên từng token đối với 5.13B tham số hoạt động của gpt-oss-120b :cite:`OpenAI.2025`, và bỏ qua số FLOP tính điểm chú ý. Hãy quy đổi cả hai tốc độ prefill sang mức FLOP/s duy trì thực tế.
    1. Một quy trình prefill xử lý prompt theo từng khúc 512 token sẽ đọc mỗi trọng số được ít nhất một token trong khúc sử dụng đúng một lần cho cả khúc. Giả sử mỗi token chọn ngẫu nhiên đều 4 chuyên gia của một tầng trong số 128 chuyên gia, độc lập với các token khác. Trung bình một khúc phải đọc bao nhiêu chuyên gia phân biệt ở mỗi tầng? Hãy dùng cách kiểm đếm ở bài tập :exref:`ex_hardware-moe-decode`c để tính tổng số byte mà một khúc phải đọc, rồi chặn trên tốc độ prefill của từng máy theo băng thông bộ nhớ. Máy nào có thể chạm tới tốc độ prefill giả định ở trên với kích thước khúc 512 token? Điều này hàm ý gì về kích thước khúc trong phép đo trên DGX Spark?
    1. Cận băng thông đối với khâu prefill trên DGX Spark thay đổi ra sao khi tăng kích thước khúc lên 2048 token? Vì sao mô hình MoE cần khúc dài hơn so với mô hình dày đặc có cùng số tham số hoạt động trước khi khâu prefill của nó chuyển sang bị giới hạn bởi tính toán?

<!--en:128d9e88-->
1. [extended] **Hiệu chuẩn cận giải mã.** ●● Phần tóm tắt nhận định rằng :eqref:`eq_hardware-buyers-decode` dự đoán tốc độ sinh token sai lệch không quá hai lần. Hãy kiểm nghiệm nhận định này trên phần cứng bạn sẵn có và thay thế cận lý thuyết bằng một mô hình đã hiệu chuẩn. Chỉ cần CPU máy tính xách tay là đủ vì llama.cpp chạy tốt trên CPU.
    1. Hãy đo băng thông bộ nhớ thực tế mà máy của bạn duy trì được trên một phép chép luồng dữ liệu lớn, rồi đối chiếu với băng thông ghi trong bảng thông số kỹ thuật.
    1. Hãy dùng `llama-bench` của llama.cpp để đo tốc độ giải mã của ít nhất sáu cấu hình trải rộng về kích thước mô hình và định dạng trọng số, chẳng hạn các mô hình dày đặc 1B, 3B và 8B tham số ở mức 4 và 8 bit cùng một mô hình MoE. Hãy tính số byte mỗi cấu hình đọc trên từng token từ số lượng tham số và định dạng lưu trữ, rồi vẽ biểu đồ tốc độ thực đo theo cận lý thuyết.
    1. Hãy khớp mô hình $1/\textrm{rate} = t_0 + \textrm{bytes}/(\eta \beta)$, với $\beta$ là băng thông đo được ở ý đầu tiên, để ước lượng hiệu suất sử dụng băng thông $\eta$ mà quá trình giải mã đạt được cùng thời gian trễ cố định $t_0$ trên mỗi token. Những cấu hình nào lệch nhiều nhất khỏi đường khớp và vì sao?
    1. Hãy dự đoán tốc độ giải mã của một cấu hình không dùng khi khớp và của một cấu hình ở độ dài ngữ cảnh 16K token (cộng thêm số byte bộ nhớ đệm từ bài tập :exref:`ex_hardware-context-decode`). Hãy đo thực tế cả hai trường hợp, rồi so sánh sai số dự đoán của bạn với ngưỡng sai lệch hai lần nêu ở phần tóm tắt cũng như với một con số công bố cho phần cứng tương ứng từ các nguồn trong :numref:`subsec_hardware-buyers-current`.

<!--en:7c8acad0-->
[Thảo luận](https://d2l.discourse.group/t/36844)

<!--en:8b88de19-->
Phần cứng: dung lượng bộ nhớ, cận băng thông, bộ nhớ hợp nhất và tổng chi phí sở hữu<br>**ngân sách bộ nhớ huấn luyện · cận băng thông giải mã · GPU rời GDDR7 · LPDDR5X hợp nhất · số học MoE · điểm hòa vốn thuê so với mua**

<!--en:0d20903d-->
::: {.slide title="Ba đại lượng quyết định mọi lựa chọn mua phần cứng"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:3ed8c491-->
- **1. Dung lượng bộ nhớ (GB / GiB):** Quyết định **mô hình nào có thể chạy được** – nếu trạng thái huấn luyện $16N$ hoặc trọng số suy luận + bộ nhớ đệm KV vượt quá RAM/VRAM thì thông số FLOP/s trở nên vô nghĩa.

<!--en:7af44f31-->
- **2. Băng thông bộ nhớ (GB/s hoặc TB/s):** Quyết định **tốc độ mô hình sinh token** ($\text{tok/s} \lesssim \beta / B_{\text{active}}$).

<!--en:697327ff-->
- **3. Thông lượng tính toán (TFLOP/s):** Quyết định **tốc độ huấn luyện và prefill prompt**, nơi mỗi trọng số được tái sử dụng qua hàng trăm token.

<!--en:73de1c3a-->
::: {.slide title="Ràng buộc dung lượng bộ nhớ trong huấn luyện"}

<!--en:2167a76e-->
[Ngân sách dung lượng]{.kicker}

<!--en:d8aa6b42-->
Vì sao huấn luyện hoặc tinh chỉnh toàn phần đòi hỏi bộ nhớ gấp $4\times\text{--}8\times$ so với khi nạp cùng mô hình đó để suy luận?

<!--en:7c43d2bf-->
- **Trạng thái Adam độ chính xác hỗn hợp ($16\text{ B/param}$):**
  - Tham số BF16 ($2\text{ B}$) + gradient BF16 ($2\text{ B}$).
  - Trọng số chính FP32 ($4\text{ B}$) + hai mômen Adam FP32 là $m, v$ ($8\text{ B}$).
  - Ngay cả khi bỏ bản sao trọng số chính riêng ($12\text{ B/param}$), riêng trạng thái đã gấp $6\times$ kích thước mô hình BF16.

<!--en:0b2a764d-->
- **Kích hoạt và vùng nhớ tạm:** Các kích hoạt lượt truyền xuôi lưu lại cho lan truyền ngược (tăng theo batch $\times$ độ dài chuỗi) cộng với vùng nhớ tạm cuBLAS/cuDNN tiêu tốn thêm vài GiB nữa.

<!--en:c34d77f9-->
::: {.slide title="Ước lượng bộ nhớ huấn luyện đỉnh theo quy mô mô hình"}

<!--en:7c223d15-->
[Tinh chỉnh toàn phần so với QLoRA]{.kicker}

<!--en:c7d52f78-->
Hàm ước lượng dung lượng của ta cộng trạng thái tham số ($12\text{ B/param}$ khi không giữ trọng số chính, hoặc $16\text{ B/param}$ khi có) với phần phụ trội kích hoạt và vùng nhớ tạm:

<!--en:8264dac2-->
- **Tinh chỉnh toàn phần 7B ($\approx 86\text{--}112\text{ GiB}$):** Vượt quá mọi dòng GPU máy bàn tiêu dùng ($16\text{--}32\text{ GB}$).

<!--en:2c439d6f-->
- **Cách QLoRA đưa mô hình 7B–8B vừa vào card 16 GB:**
  - Đóng băng trọng số gốc ở định dạng NormalFloat 4-bit ($\sim 0.52\text{ B/param} \approx 4\text{ GiB}$ cho 8B).
  - Chỉ huấn luyện bộ thích nghi hạng thấp trên $\sim 1\%$ số tham số ($\approx 0.08\text{B} \times 12\text{ B} \approx 1\text{ GiB}$), chừa lại $\sim 11\text{ GiB}$ cho kích hoạt và logit.

<!--en:c9d41ea0-->
::: {.slide title="Cận băng thông giải mã tự hồi quy"}

<!--en:f7af5858-->
[Cận roofline khi suy luận]{.kicker}

<!--en:4beaeab1-->
- **Ví dụ tính cụ thể (mô hình dày đặc 8B ở 4 bit):** Đọc luồng $B_w = 4.0\text{ GB}$ trọng số cộng $B_{\text{kv}} \approx 0.5\text{ GB}$ bộ nhớ đệm KV BF16 ở ngữ cảnh 4K (tổng cộng $4.5\text{ GB/token}$).

<!--en:8eac1c58-->
- **Vì sao khối tính toán bị bỏ không:** Thực hiện $16\text{ GFLOPs}$ trên $4.5\text{ GB}$ chỉ đạt cường độ số học $I \approx 3.5\text{ FLOP/B}$ – thấp hơn điểm gờ của GPU tới $40\times\text{--}85\times$.

<!--en:11107663-->
::: {.slide title="Xếp hạng phần cứng theo cận băng thông giải mã"}

<!--en:4364a2e8-->
[Thứ tự theo băng thông]{.kicker}

<!--en:76672644-->
Áp dụng công thức $\beta / (4.5\text{ GB})$ trên các card rời tiêu dùng, máy bộ nhớ hợp nhất và H100 trung tâm dữ liệu giúp dự đoán tốc độ sinh token sai lệch không quá hai lần:

<!--en:d14e3189-->
- **Băng thông ấn định mức trần:**
  - H100 SXM ($3{,}350\text{ GB/s}$) chặn trên tốc độ giải mã ở mức $\le 744\text{ tok/s}$.
  - RTX 5090 hoặc PRO 6000 ($1{,}792\text{ GB/s}$) đạt $\le 398\text{ tok/s}$.
  - DGX Spark ($273\text{ GB/s}$) và Strix Halo ($256\text{ GB/s}$) cùng kịch trần quanh mức $\le 57\text{--}61\text{ tok/s}$, dù Spark đắt gấp đôi và có năng lực tính toán cao hơn rất nhiều.

<!--en:efe33c47-->
::: {.slide title="Ngữ cảnh dài dịch chuyển nút thắt sang bộ nhớ đệm KV như thế nào"}

<!--en:1053cc5f-->
[Số học ngữ cảnh dài]{.kicker}

<!--en:17d55b40-->
- **Llama 3.1 8B ($128\text{ KiB/token}$):** Bộ nhớ đệm KV tăng từ $0.5\text{ GB}$ ở ngữ cảnh $4\text{K}$ ($11\%$ lưu lượng) lên $4.0\text{ GB}$ ở $32\text{K}$ ($50\%$) và **$16.0\text{ GB}$ ở $128\text{K}$** ($80\%$ lưu lượng, tràn khỏi card 16 GB).

<!--en:87c1bf1a-->
- **Hiệu quả giảm dần khi chỉ lượng tử hóa trọng số:** Trọng số 4-bit giúp tăng tốc giải mã $3.6\times$ ở ngữ cảnh $4\text{K}$, nhưng chỉ còn $1.6\times$ ở $128\text{K}$ trừ khi bộ nhớ đệm KV cũng được lượng tử hóa.

<!--en:e850e799-->
::: {.slide title="Hai họ phần cứng cục bộ"}

<!--en:acf23fe9-->
[Bức tranh phần cứng]{.kicker}

<!--en:90a6d62c-->
Biểu diễn các hệ thống theo **dung lượng bộ nhớ** (trục ngang) và **băng thông bộ nhớ** (trục dọc) cho thấy sự phân nhánh kiến trúc rõ nét:

<!--en:e2215859-->
- **GPU rời tiêu dùng (góc trên bên trái):** Kết hợp GDDR6X/GDDR7 siêu nhanh ($896\text{--}1792\text{ GB/s}$) với dung lượng vừa phải ($16\text{--}32\text{ GB}$). Rất nhanh khi huấn luyện và chạy mô hình nhỏ/vừa.

<!--en:5af0f79e-->
- **Hệ thống bộ nhớ hợp nhất (góc dưới bên phải):** Kết hợp dung lượng LPDDR5X khổng lồ ($64\text{--}512\text{ GB}$) với băng thông thấp hơn ($256\text{--}1200\text{ GB/s}$). Chạy được mô hình rất lớn tại chỗ với tốc độ sinh token thấp hơn.

<!--en:a688785d-->
- **Card máy trạm và trung tâm dữ liệu (đỉnh trục băng thông):** RTX PRO 6000 ($96\text{ GB}$, $1.79\text{ TB/s}$) và H100 đi thuê ($80\text{ GB}$, $3.35\text{ TB/s}$) nhanh nhất ở mức dung lượng trung bình với giá năm chữ số USD; không thiết bị nào vươn tới góc trên bên phải.

<!--en:fd446b99-->
::: {.slide title="GPU rời khởi điểm cho huấn luyện: 5070 Ti so với 3090 cũ"}

<!--en:4823fc5d-->
[Card máy bàn 16 GB đến 24 GB]{.kicker}

<!--en:a7389bae-->
- **RTX 5070 Ti mới (16 GB GDDR7, $896\text{ GB/s}$):** Chạy tốt mọi notebook D2L đơn GPU ($< 13\text{ GiB}$), tinh chỉnh QLoRA 7B–8B và hỗ trợ Tensor Core Blackwell **FP8/FP4** gốc ở mức $300\text{ W}$ kèm bảo hành chính hãng.

<!--en:1c8e3ef7-->
- **RTX 3090 đã qua sử dụng (24 GB GDDR6X, $936\text{ GB/s}$):** Đánh đổi hỗ trợ FP8/FP4 đời mới và chế độ bảo hành để lấy **thêm $+8\text{ GB}$ VRAM** ở mức giá thị trường tương đương ($\sim\$1{,}250\text{--}1{,}450$).

<!--en:8dc096e7-->
::: {.slide title="Huấn luyện trên máy bàn cao cấp: máy trạm RTX 5090"}

<!--en:189c7d54-->
[Thiết kế hệ thống cân đối]{.kicker}

<!--en:f5392d9f-->
Nâng lên mức **32 GB GDDR7 ở băng thông $1.79\text{ TB/s}$** (RTX 5090, giá thị trường $\approx \$6{,}000\text{--}8{,}000$ vào tháng 11 năm 2026) hỗ trợ tinh chỉnh toàn phần mô hình tới $\sim 2\text{B}$ tham số và QLoRA tới $\sim 30\text{B}$:

<!--en:2f2789f5-->
- **Ngưỡng nhiệt và điện:** Riêng GPU tỏa nhiệt tới **$575\text{ W}$**; NVIDIA yêu cầu bộ nguồn **$1000\text{ W}$**, vỏ máy thông gió mạnh và đường điện âm tường đủ tải.

<!--en:410119ce-->
- **Cấp dữ liệu kịp cho GPU (tổng cấu hình $\approx \$8{,}500\text{--}12{,}500$):** Ghép cùng CPU 16 nhân, $64\text{--}128\text{ GB}$ RAM DDR5 và ổ SSD NVMe PCIe Gen4/5 tốc độ cao để khâu nạp dữ liệu và lưu checkpoint không làm nghẽn tính toán.

<!--en:6704ccdd-->
- **Giới hạn đa GPU tiêu dùng:** Không card tiêu dùng nào sau đời 3090 còn có NVLink, và bo mạch chủ máy bàn hiếm khi cung cấp nhiều khe PCIe đủ x16 làn nếu không lên nền tảng Threadripper/EPYC.

<!--en:b8f5cfba-->
::: {.slide title="Kiến trúc bộ nhớ hợp nhất: ưu tiên dung lượng hơn băng thông"}

<!--en:b2910723-->
[Suy luận mô hình lớn cục bộ]{.kicker}

<!--en:01d75594-->
Làm thế nào một chiếc mini-PC hay Mac Studio chạy được mô hình ngôn ngữ 70B hoặc 120B vốn không nhét vừa RTX 5090?

<!--en:1819b934-->
- **Loại bỏ nút thắt sao chép qua PCIe:** GPU rời phải chép tensor qua bus PCIe giữa RAM DDR5 của máy chủ và vùng VRAM GDDR7 nhỏ hàn chết trên card.

<!--en:24113e35-->
- **Vùng nhớ LPDDR5X dùng chung:** Hệ thống bộ nhớ hợp nhất nối trực tiếp cả nhân CPU lẫn GPU vào chung một vùng nhớ LPDDR5X bus rộng dung lượng lớn ($64\text{--}512\text{ GB}$).

<!--en:f705c159-->
- **Sự đánh đổi vật lý:** Bạn nhận được dung lượng bộ nhớ gấp $4\times\text{--}16\times$ một GPU máy bàn, đổi lại băng thông bộ nhớ chỉ bằng $15\%\text{--}65\%$ so với RTX 5090.

<!--en:45184d67-->
::: {.slide title="So sánh các hệ thống bộ nhớ hợp nhất (tháng 11 năm 2026)"}

<!--en:50b6ea44-->
[Danh mục máy bộ nhớ hợp nhất]{.kicker}

<!--en:59b11367-->
- **Phân khúc $256\text{--}273\text{ GB/s}$ (128 GB):** AMD Strix Halo ($\sim\$3.4\text{K--}4.4\text{K}$) là hộp máy 128 GB có chi phí thấp nhất, trong khi NVIDIA DGX Spark ($\$5\text{K--}7\text{K}$) bổ sung CUDA gốc và tốc độ prefill prompt nhanh gấp $2.4\times$.

<!--en:86065120-->
- **Phân khúc $614\text{--}1{,}200\text{ GB/s}$ (Apple Silicon):** Mac Studio / MacBook Pro M5 Max ($128\text{ GB}$, $614\text{ GB/s}$) và M5 Ultra (tối đa $512\text{ GB}$, $1.2\text{ TB/s}$) tăng gấp đôi đến gấp bốn băng thông giải mã trên bộ nhớ hợp nhất.

<!--en:b990f493-->
::: {.slide title="Vì sao hỗn hợp chuyên gia (MoE) tỏa sáng trên bộ nhớ hợp nhất"}

<!--en:5e8101e3-->
[Giải mã dày đặc so với thưa]{.kicker}

<!--en:1318e589-->
- **Mô hình dày đặc 70B (4-bit, đọc $\sim 40\text{ GB}$/token):** Nằm vừa trong 128 GB bộ nhớ hợp nhất, nhưng việc phải đọc $40\text{ GB}$ cho mỗi token khiến tốc độ lê bước ở mức $< 7\text{ tok/s}$ trên Strix Halo / Spark ($256\text{--}273\text{ GB/s}$).

<!--en:1a0f7bca-->
- **Mô hình MoE `gpt-oss-120b` (tổng 117B, hoạt động 5.1B/token):** Cần dung lượng $\sim 59\text{ GiB}$ để giữ toàn bộ chuyên gia, nhưng chỉ đọc **$\sim 3\text{--}3.5\text{ GB/token}$** – giải mã đạt **$50\text{--}60\text{ tok/s}$** trên Strix/Spark và **$115\text{--}120\text{ tok/s}$** trên M5 Ultra.

<!--en:aaa00cd1-->
::: {.slide title="Năng lực tính toán prefill phân hóa các máy có cùng băng thông"}

<!--en:7e7ae4eb-->
[Xử lý prompt so với giải mã]{.kicker}

<!--en:bedef404-->
- **Hội thoại ngắn (prompt 500 token + câu trả lời 500 token):** Băng thông giải mã chi phối, nên DGX Spark ($273\text{ GB/s}$) và Strix Halo ($256\text{ GB/s}$) hoàn tất trong thời gian xấp xỉ nhau ($8.5\text{ s}$ so với $10.5\text{ s}$).

<!--en:076e1300-->
- **Prompt 30 000 token của tác nhân lập trình:** Khâu prefill bị giới hạn bởi tính toán; Tensor Core Blackwell của Spark đạt tốc độ prefill $2{,}400\text{ tok/s}$ so với $1{,}000\text{ tok/s}$, kéo thời gian chờ token đầu tiên từ **$30.0\text{ s} \to 12.5\text{ s}$** (nhanh gấp $2.4\times$).

<!--en:71468c60-->
::: {.slide title="GPU máy trạm và điểm hòa vốn giữa thuê và mua"}

<!--en:ffcf5006-->
[Tổng chi phí sở hữu]{.kicker}

<!--en:db9875b4-->
Card **RTX PRO 6000 Blackwell** tích hợp **96 GB GDDR7 ở băng thông $1.79\text{ TB/s}$** ($\$16{,}000$, tháng 11 năm 2026); bốn card Max-Q 300 W gom $384\text{ GB}$ vào chung một thùng máy với giá $\$64{,}000$, nối qua PCIe 5.0 tốc độ $64\text{ GB/s}$. Khi nào mua máy lợi hơn đi thuê?

<!--en:b7e20bcd-->
- **Điểm hòa vốn đơn giản:** Chia chi phí máy trạm RTX 5090 giá $\$10{,}500$ cho đơn giá thuê H100 trên sàn giao dịch $\$2.00/\text{hr}$ cho ra **$5{,}250$ giờ chạy hiệu quả** ($\approx 1.8\text{ years}$ nếu chạy đều đặn $8\text{ hr/day}$ mỗi ngày).

<!--en:7c4810de-->
- **Điểm hòa vốn TCO đầy đủ có tính điện năng, giá thanh lý và tốc độ tương đối $s$:**
  $$H = \frac{C_{\text{buy}} - R_{\text{resale}}}{s \cdot r_{\text{cloud}} - p_{\text{kW}} \cdot e_{\text{kWh}}}$$
  Khi tính đến việc H100 hoàn thành lượng công việc mỗi giờ gấp khoảng $1.9\times$ (giải mã giới hạn bởi băng thông) đến $4.7\times$ (huấn luyện giới hạn bởi tính toán), cộng thêm tiền điện $0.9\text{ kW} \times \$0.20/\text{kWh}$, thời gian hòa vốn kéo dài lên **khoảng 4 năm** (giải mã) hoặc **khoảng 15 năm** (huấn luyện) ở mức $8\text{ hr/day}$. Hãy mua máy khi cần quyền riêng tư, truy cập tức thì và tự vọc phần cứng; hãy đi thuê khi cần mở rộng quy mô theo đợt.

<!--en:761c46b2-->
::: {.slide title="Kiểm chứng số liệu đo hiệu năng và lọc nhiễu tổng hợp"}

<!--en:1b250133-->
[Kỷ luật bằng chứng]{.kicker}

<!--en:6e8addc1-->
- **Kiểm tra hợp lý bằng vật lý:** Bất kỳ bài viết nào tuyên bố một chiếc card $900\text{ GB/s}$ giải mã mô hình dày đặc $35\text{ GB}$ ở tốc độ $45\text{ tok/s}$ ($1{,}575\text{ GB/s} > 900\text{ GB/s}$) đều vi phạm cận băng thông.

<!--en:af83594b-->
- **Mô hình affine hiệu chuẩn và nguồn sơ cấp:** Khớp độ trễ cố định mỗi token $t_0$ và hiệu suất bus $\eta \in [0.6, 0.85]$ từ các thảo luận `llama-bench` chuẩn hóa, bài đánh giá của ServeTheHome/Level1Techs và nhật ký thực nghiệm trên `r/LocalLLaMA`.

<!--en:5ea85b37-->
::: {.slide title="Kiểm tra khái niệm: định cỡ phần cứng và cận roofline"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:a1144914-->
Hãy thực hiện ba phép tính định cỡ phần cứng sau:

<!--en:ad4fd1ba-->
1. Bạn muốn tinh chỉnh Llama 3.1 8B bằng LoRA ($1\%$ tham số huấn luyện được, $6\text{ GiB}$ kích hoạt, $2\text{ GiB}$ vùng nhớ tạm) trên **RTX 5070 Ti 16 GB**. LoRA tiêu chuẩn (đóng băng trọng số gốc BF16) có nhét vừa không, hay bạn bắt buộc phải dùng QLoRA (đóng băng trọng số gốc 4-bit)?

<!--en:6b048553-->
2. So sánh mô hình dày đặc 30B và mô hình **MoE 30B-A3B** (tổng cộng $30\text{B}$ tham số, hoạt động $3\text{B}$ mỗi token), cả hai đều lượng tử hóa xuống 4 bit ($0.5\text{ B/param}$). Bỏ qua bộ nhớ đệm KV, cận băng thông giải mã trên Mac Studio M5 Max ($614\text{ GB/s}$) là bao nhiêu?

<!--en:825e5e16-->
3. Vì sao mô hình MoE 30B-A3B không chạy được trên RTX 5070 Ti 16 GB dù mỗi token nó chỉ đọc $1.5\text{ GB}$ trọng số?

<!--en:98b6bc76-->
::: {.slide title="Kiểm tra khái niệm: định cỡ phần cứng và cận roofline (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:b3c730e5-->
1. **LoRA BF16 tiêu chuẩn không nhét vừa:** Chỉ riêng trọng số BF16 đóng băng đã chiếm $8\text{B} \times 2\text{ B} \approx 14.9\text{ GiB}$, cộng $1\text{ GiB}$ trạng thái bộ thích nghi $+ 8\text{ GiB}$ kích hoạt/vùng nhớ tạm $\approx 23.9\text{ GiB} > 16\text{ GB}$. **QLoRA nằm vừa thoải mái:** trọng số gốc 4-bit chiếm $\approx 3.9\text{ GiB} + 0.9\text{ GiB}$ bộ thích nghi $+ 8\text{ GiB} \approx 12.8\text{ GiB} < 16\text{ GB}$.

<!--en:abdc26da-->
2. **Mô hình dày đặc 30B** đọc $15\text{ GB/tok}$ $\implies$ $614 / 15 \approx \mathbf{41\text{ tok/s}}$. **Mô hình MoE 30B-A3B** đọc $1.5\text{ GB/tok}$ $\implies$ $614 / 1.5 \approx \mathbf{409\text{ tok/s}}$ (nhanh gấp $10\times$).

<!--en:9896874a-->
3. **Dung lượng khác băng thông:** Toàn bộ $30\text{B}$ tham số ($\approx 15\text{ GB}$ cộng thêm bộ nhớ đệm KV và vùng đệm thời gian chạy $> 16\text{ GB}$) đều phải thường trú trong bộ nhớ vì bất kỳ chuyên gia nào cũng có thể được định tuyến ở token kế tiếp.

<!--en:798707f1-->
::: {.slide title="Tóm tắt: lựa chọn phần cứng dẫn dắt bởi khối lượng công việc"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:fcfb914c-->
| Hồ sơ khối lượng công việc | Ràng buộc vật lý quyết định | Phân khúc phần cứng khuyến nghị (tháng 11 năm 2026) |

<!--en:84b18e79-->
| **Notebook D2L và QLoRA 7B–8B** | $\ge 16\text{ GB}$ VRAM + ngăn xếp phần mềm CUDA | **RTX 5070 Ti (16 GB)** hoặc **RTX 3090 cũ (24 GB)** |

<!--en:debe0365-->
| **Huấn luyện máy bàn và QLoRA 30B** | $32\text{ GB}$ VRAM + băng thông GDDR7 cao ($1.79\text{ TB/s}$) | **Máy trạm RTX 5090** (nguồn $1000\text{ W}$, 64–128 GB RAM) |

<!--en:13b6df5b-->
| **Suy luận MoE 70B–120B cục bộ (trò chuyện)** | Dung lượng $64\text{--}128\text{ GB}$ với chi phí mua thấp | **AMD Strix Halo (128 GB)** hoặc **Mac Studio M5 Max** |

<!--en:2d99ba16-->
| **MoE 70B–120B cục bộ + tác nhân prompt dài** | Dung lượng $128\text{ GB+}$ + prefill nhanh / băng thông cao hơn | **NVIDIA DGX Spark (128 GB)** hoặc **Mac Studio M5 Ultra (tối đa 512 GB)** |

<!--en:e5621b75-->
| **LoRA 70B cục bộ / 70B không lượng tử hóa** | $96\text{--}384\text{ GB}$ ở toàn bộ băng thông $1.79\text{ TB/s}$ | **1–4$\times$ RTX PRO 6000 (96 GB)** (luôn tính toán đối chiếu với giờ thuê H100 trước) |

<!--en:2d28f0ee-->
| **Huấn luyện đa GPU song song tensor** | Liên kết GPU-tới-GPU tốc độ cao ($450+\text{ GB/s}$) | **Thuê nút đám mây có NVLink** (card tiêu dùng/máy trạm chỉ dùng PCIe $64\text{ GB/s}$) |
