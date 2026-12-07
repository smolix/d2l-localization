<!--en:48166296-->
# Điện toán đám mây

<!--en:f354a725-->
Phần lớn độc giả chạy các notebook của cuốn sách này trên máy tính xách tay, GPU máy bàn hoặc một dịch vụ lưu trữ trực tuyến như Colab (:numref:`sec_hosted_notebooks`). Sớm hay muộn, một dự án sẽ vượt quá khả năng của cả ba: khâu tiền xử lý chạy lâu hơn thời hạn của một phiên trực tuyến, mô hình cần tới 80 GB bộ nhớ bộ tăng tốc, hoặc một thí nghiệm đòi hỏi nhiều GPU cùng lúc. Giải pháp quen thuộc là thuê máy theo giờ, kéo theo hai câu hỏi. Ta nên thuê máy nào và chi phí cho một kết quả hoàn chỉnh là bao nhiêu? Và làm sao để làm việc trên một cỗ máy có thể biến mất bất cứ lúc nào?

<!--en:e15a7879-->
Giá thuê biến động hằng tháng, nên các con số dưới đây chỉ là ví dụ gắn với thời điểm cụ thể chứ không phải bảng báo giá cố định. Có hai nguyên tắc bền vững hơn bảng giá. Thứ nhất, ta chọn máy dựa trên chi phí cho mỗi kết quả hoàn thành chứ không chỉ nhìn vào đơn giá theo giờ; thứ hai, ta luôn coi máy ảo đi thuê là tài nguyên dùng rồi bỏ, sao chép mọi thứ quan trọng sang kho lưu trữ bền vững trước khi xóa máy. Bản thân các notebook của cuốn sách này chỉ cần phần cứng khiêm tốn: chúng được thực thi trên card RTX 4090 24 GB và phần lớn dùng chưa tới 8 GB, nên một máy thuê 24 GB chạy được mọi notebook đơn GPU. Chỉ các mục đa GPU trong :numref:`chap_performance` mới cần nhiều hơn một card.

<!--en:0b494136-->
## Thị trường cho thuê

<!--en:039d70c2-->
### Ba phân khúc nhà cung cấp

<!--en:30316478-->
Có ba nhóm công ty cung cấp dịch vụ cho thuê GPU; sự khác biệt giữa họ ít nằm ở bản thân phần cứng mà chủ yếu ở hệ sinh thái bao quanh và đơn vị vận hành nó (:numref:`fig_tools_cloud_spectrum`).

<!--en:f33c04bb-->
![Các lựa chọn đám mây đánh đổi giữa mức độ tích hợp quản lý và quản trị với độ phân tán giá cả và trách nhiệm tự vận hành.](../img/tools-cloud-spectrum.svg)

<!--en:6c780629-->
* **Nhà cung cấp đám mây siêu quy mô** (hyperscaler) như AWS, Google Cloud và Microsoft Azure bán GPU bên trong một nền tảng đám mây toàn diện: quản lý định danh, mạng ảo, lưu trữ có quản lý và mọi dịch vụ phụ trợ liền kề. Giá thuê GPU theo nhu cầu (on-demand) của họ cao nhất, và các máy lớn thường cần gửi yêu cầu cấp hạn ngạch hoặc liên hệ bộ phận kinh doanh. Nhóm này phù hợp khi dữ liệu đã nằm sẵn trên đám mây đó, khi công việc chịu yêu cầu tuân thủ quy định, hoặc khi việc huấn luyện là một phần của hệ thống lớn hơn được quản lý đồng bộ. Google cũng cho thuê TPU, chạy được mã JAX của cuốn sách này; một chip v5e có giá \$1.20 mỗi giờ tính đến tháng 11 năm 2026.

<!--en:0444c838-->
* **Nhà cung cấp chuyên biệt về GPU** như Lambda, Nebius, Voltage Park và CoreWeave cho thuê bộ tăng tốc với liên kết mạng tốc độ cao và ảnh hệ thống dựng sẵn cho học máy, gần như không kèm thêm dịch vụ rườm rà nào khác. Tính đến tháng 11 năm 2026, một GPU H100 ở phân khúc này có giá khoảng \$2–6 mỗi giờ GPU, và Lambda, Nebius cùng Voltage Park cho phép tài khoản mới khởi chạy ngay mà không cần liên hệ bộ phận kinh doanh. Phân khúc này phù hợp cho các đợt huấn luyện quy mô đáng kể không cần tới các dịch vụ phụ trợ của đám mây siêu quy mô.

<!--en:821cbf86-->
* **Sàn giao dịch GPU** (marketplace) như Vast.ai và RunPod gom máy từ nhiều đơn vị vận hành độc lập, bao gồm cả các dòng GPU tiêu dùng mà các đám mây lớn không cung cấp. Họ niêm yết mức giá theo giờ thấp nhất: tính đến tháng 11 năm 2026, một card RTX 4090 có giá \$0.30–0.50 mỗi giờ và H100 khởi điểm từ khoảng \$1.80. Chất lượng thay đổi tùy theo từng máy đăng cho thuê. Độ ổn định của máy chủ, tốc độ ổ cứng và chất lượng mạng khác nhau giữa các chủ máy, và mã của bạn chạy trên máy của người lạ. Điều này hoàn toàn ổn cho bài tập môn học và dữ liệu công khai, nhưng không phù hợp cho bất kỳ dữ liệu nhạy cảm nào trừ khi tác vụ chạy trên phân khúc trung tâm dữ liệu đã kiểm định như Secure Cloud của RunPod.

<!--en:e7ccf5d8-->
### Ảnh chụp mặt bằng giá theo thời điểm

<!--en:2a678855-->
Giá thuê thay đổi theo vùng địa lý, tình trạng sẵn có, cam kết sử dụng và chủ máy. :numref:`tab_cloud_prices` minh họa biên độ chênh lệch giữa các phân khúc; hãy kiểm tra báo giá hiện tại trước khi thuê.

<!--en:6a1855b9-->
:Ảnh chụp giá thuê GPU theo nhu cầu, tính trên mỗi GPU (tháng 11 năm 2026)

<!--en:03395bfe-->
| Nhà cung cấp (phân khúc) | Lựa chọn GPU giá rẻ | ≈ \$/giờ | 1× H100 80 GB ≈ \$/giờ |

<!--en:abed5e1b-->
| Vast.ai (sàn giao dịch) | RTX 4090 24 GB | 0.30–0.50 | 1.80–2.40 |

<!--en:55559b2c-->
| RunPod (sàn giao dịch) | RTX 4090 24 GB | 0.34–0.89 | 1.99–3.99 |

<!--en:a5ceef48-->
| Lambda (chuyên biệt) | A100 40 GB | 1.99 | 3.29–4.29 |

<!--en:59e0af8d-->
| Nebius (chuyên biệt) | RTX PRO 6000 96 GB | 1.80 | 4.50 |

<!--en:cd8e0177-->
| Voltage Park (chuyên biệt) | H100 80 GB (mức giá niêm yết duy nhất) | 1.99 | 1.99 |

<!--en:364ebbcb-->
| AWS (siêu quy mô) | L4 24 GB (g6.xlarge) | 0.80 | 6.88 (p5) |

<!--en:14e4eafc-->
| Azure (siêu quy mô) | T4 16 GB (NC4as T4 v3) | 0.53 | 6.98 (NC40ads H100 v5, 94 GB) |

<!--en:90ef12ac-->
| Google Cloud (siêu quy mô) | L4 24 GB (g2-standard-4) | 0.71 | ≈ 11 (máy A3 8 GPU) |

<!--en:4e94d595-->
Khoảng giá của RunPod trải dài từ máy chủ cộng đồng đến phân khúc trung tâm dữ liệu của hãng. Máy ảo đơn GPU H100 của Azure trang bị bản H100 NVL 94 GB. Google Cloud chỉ bán H100 theo nhu cầu dưới dạng máy 8 GPU, nhưng báo giá tính theo từng GPU.

<!--en:a6cce338-->
Có hai điểm lưu ý quan trọng. Thứ nhất, các nút đa GPU thường được định giá xấp xỉ tuyến tính theo số lượng GPU, nhưng liên kết truyền thông thì không: một cỗ máy 8×H100 nối bằng NVLink là công cụ hoàn toàn khác so với tám card gắn qua PCIe, và các tác vụ huấn luyện nặng về truyền thông (:numref:`sec_training_systems`) bộc lộ rõ sự khác biệt đó. Thứ hai, phần cứng mới hơn không phải lúc nào cũng rẻ hơn trên mỗi đơn vị công việc. Máy B200 có giá khoảng \$7–14 mỗi giờ GPU tính đến tháng 11 năm 2026 và chỉ đáng tiền khi tác vụ tận dụng hết bộ nhớ lớn hơn cùng thông lượng FP8/FP4 của chúng.

<!--en:3b626a76-->
### Chi phí cho mỗi kết quả hoàn thành

<!--en:af6755f3-->
Đơn giá theo giờ chỉ là phần dễ thấy nhất trong một tổng chi phí lớn hơn bao gồm cả thời gian thiết lập, thời gian máy chờ trong lúc bạn gỡ lỗi, dung lượng lưu trữ tiếp tục tính phí sau khi chạy xong, phí truyền dữ liệu ra ngoài (egress) và thời gian công sức của kỹ sư. Vì thế, một GPU nhanh hơn dù đắt hơn theo giờ vẫn có thể làm giảm tổng chi phí cho một thí nghiệm *hoàn thành*. Mô hình dưới đây xét xem trong ba dòng GPU trên sàn giao dịch, đâu là lựa chọn hoàn thành công việc rẻ nhất khi tác vụ mất tám giờ trên card chậm nhất. Hãy chạy lại với giả định của riêng bạn:

<!--en:d4185e1b-->
Hóa đơn đám mây lần lượt là \$5.40, \$8.60 và \$9.92, nên nếu chỉ xét hóa đơn thì card giá rẻ thắng thế. Cộng thêm nửa giờ công kỹ sư, tổng chi phí lên tới \$35.40, \$38.60 và \$39.92 – xích lại gần nhau hơn nhiều nhưng vẫn giữ nguyên thứ tự. Tuy nhiên, nếu card chậm khiến ta tốn thêm một vòng gỡ lỗi nửa giờ so với card nhanh, tổng chi phí của nó vượt quá \$65 và thứ tự lập tức đảo ngược; do đó số vòng gỡ lỗi cần được đưa vào mô hình chi phí không kém gì đơn giá theo giờ. Quy mô khối lượng công việc còn quan trọng hơn nữa: tinh chỉnh LoRA cho một mô hình 7B có thể chỉ mất vài giờ trên một GPU tiêu dùng, trong khi tiền huấn luyện một mô hình ngôn ngữ nhỏ có thể tiêu tốn hàng nghìn giờ GPU. Hãy ước lượng khối lượng công việc trước khi so đo những chênh lệch nhỏ về đơn giá theo giờ.

<!--en:89cb8cd2-->
Có hai khoản chi phí rất dễ bị bỏ sót:

<!--en:870a1ee4-->
* **Năng lực tính toán dạng spot và có thể bị thu hồi** thường được giảm giá từ một nửa trở lên, phù hợp với các tác vụ biết lưu checkpoint và khôi phục trơn tru (:numref:`sec_training_systems`), chứ không dành cho phiên làm việc tương tác hay các lần chạy không lưu checkpoint. AWS cảnh báo trước hai phút, Google Cloud mặc định cho phép thời gian tắt máy tối đa 30 giây, còn máy có thể bị gián đoạn trên Vast.ai sẽ dừng ngay lập tức và hủy tiến trình ngay khi bị trả giá cao hơn. Hãy kiểm thử quy trình khôi phục trước đợt chạy dài, đừng đợi đến giữa chừng.

<!--en:4031bbf8-->
* **Phí truyền dữ liệu ra ngoài.** Tính đến tháng 11 năm 2026, AWS và Azure thu khoảng \$0.09 cho mỗi GB dữ liệu gửi ra internet vượt quá 100 GB đầu tiên trong tháng. Tải một checkpoint 140 GB mỗi ngày suốt một tháng tốn khoảng \$370, đắt hơn cả việc thuê một card RTX 4090 trên sàn giao dịch chạy liên tục ngày đêm (720 giờ với giá \$0.44, khoảng \$320). Hãy đặt dữ liệu và máy tính toán trong cùng một vùng địa lý, đồng thời ưu tiên các nhà cung cấp không thu phí truyền dữ liệu ra ngoài – trong đó có RunPod – khi quy trình làm việc phải di chuyển nhiều tệp dung lượng lớn.

<!--en:a45e3f3e-->
## Làm việc trên máy đi thuê

<!--en:181ce5c9-->
### Thiết lập máy ảo và kiểm tra ban đầu

<!--en:444ebe16-->
Một máy ảo mới khởi tạo là một cỗ máy chưa rõ tình trạng, và vài phút đầu tiên trên đó quyết định liệu ta có thể tin cậy giao phó một đợt chạy dài hay không. Hãy bắt đầu từ ảnh hệ thống học sâu hiện hành của nhà cung cấp với trình điều khiển, CUDA và môi trường chạy container đã cài đặt sẵn; khởi tạo từ hệ điều hành trơn sẽ tốn công thiết lập mà về sau còn phải tái lập lại. Hãy kết nối bằng đường hầm SSH trong :numref:`sec_interactive_development` – hoạt động giống nhau trên mọi nhà cung cấp – hoặc bằng VS Code Remote SSH. Chạy các tác vụ dài dưới `tmux` để sự cố đứt kết nối SSH không làm dừng quá trình huấn luyện, và kiểm tra máy trước tiên:

<!--en:501c4493-->
Một bài kiểm thử khói ngắn – đẩy một batch qua mô hình rồi ghi và đọc lại một checkpoint – giúp phát hiện những trục trặc mà đèn báo trạng thái của nhà cung cấp bỏ lọt: trình điều khiển lỗi, ổ đĩa đầy, phân vùng gắn ở chế độ chỉ đọc và tập dữ liệu truyền quá chậm không đủ giữ cho GPU bận rộn.

<!--en:3be3f75a-->
### Máy ảo dùng rồi bỏ, kết quả bền vững

<!--en:58d2e1d2-->
Một máy ảo đi thuê có thể bị thu hồi, bị treo hoặc bị xóa nhầm, và công việc trên đó phải sống sót qua cả ba tình huống ấy.

<!--en:3c76535a-->
![Khởi tạo tài nguyên tính toán, kết nối an toàn, lưu checkpoint sang kho lưu trữ bền vững rồi xóa máy ảo; khôi phục từ kho lưu trữ đó trên một máy thay thế.](../img/tools-cloud-lifecycle.svg)

<!--en:1d06494e-->
Quy trình làm việc trong :numref:`fig_tools_cloud_lifecycle` tách rời vòng đời của cỗ máy khỏi vòng đời của công việc. Mã nguồn được lưu trên Git và sao chép xuống máy ảo. Dữ liệu cùng các checkpoint được chép sang kho lưu trữ đối tượng bền vững (S3, GCS hoặc dịch vụ ổ lưu trữ của nhà cung cấp) theo lịch do chính tác vụ điều khiển. Khi đó, mất máy ảo cùng lắm chỉ làm mất phần công việc tính từ checkpoint gần nhất, và một máy thay thế sẽ tiếp tục chạy từ kho lưu trữ.

<!--en:a4f4c885-->
Khi thí nghiệm kết thúc, hãy xóa mọi thứ phát sinh cước phí: máy ảo, ổ đĩa và các bản chụp nhanh của nó, địa chỉ IP đặt chỗ cùng các bucket lưu trữ không còn dùng. Hãy đặt cảnh báo cước phí ngay từ ngày đầu tiên. Một GPU để không vẫn tính tiền y như một GPU đang chạy hết công suất. Vì cảnh báo luôn trễ hơn mức tiêu thụ thực tế, hạn ngạch GPU của tài khoản mới là chốt chặn giới hạn thiệt hại khi lộ thông tin xác thực.

<!--en:ace9a186-->
Giờ đây chúng ta đã biết cách chọn máy thuê theo chi phí của một kết quả hoàn thành và bảo toàn công việc khi máy gặp sự cố. Tuy vậy, một GPU bận rộn hầu hết các ngày trong năm rốt cuộc sẽ tốn tiền thuê hơn tiền mua, và :numref:`sec_hardware_buyers` sẽ bàn về việc nên mua phần cứng nào.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:822c7fbc-->
Phần lớn các notebook của cuốn sách này dùng chưa tới 8 GB bộ nhớ GPU và mọi notebook đơn GPU đều chạy vừa trên một card 24 GB, nên hóa đơn thuê máy đáng kể chủ yếu phát sinh ở quy mô mô hình ngôn ngữ. Thị trường GPU đám mây trải rộng từ các đám mây siêu quy mô, nhà cung cấp chuyên biệt về GPU cho tới các sàn giao dịch, tạo ra mức chênh lệch giá gấp nhiều lần cho cùng một dòng chip đi kèm sự khác biệt rất lớn về mức độ tích hợp quản lý, độ ổn định và độ tin cậy vận hành. Hãy luôn so sánh các máy theo tổng chi phí cho mỗi kết quả hoàn thành thay vì đơn giá niêm yết theo giờ, tính đủ cả thời gian thiết lập, các vòng gỡ lỗi, lưu trữ bền vững, phí truyền dữ liệu ra ngoài và thời gian của kỹ sư. Năng lực tính toán dạng spot giúp cắt giảm hóa đơn tính toán cho những tác vụ có lưu checkpoint và khởi động lại được nhưng không phù hợp cho công việc tương tác hoặc không lưu checkpoint, còn phí truyền dữ liệu liên đám mây sẽ nhanh chóng đội lên nếu tải đi tải lại các checkpoint dung lượng lớn. Hãy coi mọi máy ảo đi thuê là tài nguyên dùng rồi bỏ: khởi động từ ảnh hệ thống dựng sẵn, kết nối qua đường hầm SSH bên trong `tmux`, đẩy checkpoint sang kho lưu trữ bền vững và xóa sạch mọi tài nguyên tính phí ngay khi lần chạy kết thúc.

<!--en:2294243a-->
## Bài tập

<!--en:c409e02e-->
1. [code] **Bộ nhớ đỉnh và kích thước batch.** Phần lớn các notebook của cuốn sách này dùng dưới 8 GB bộ nhớ GPU, nên một card 24 GB trong :numref:`tab_cloud_prices` vẫn còn dư chỗ cho kích thước batch lớn hơn. Hãy chạy bài tinh chỉnh bộ mã hóa ở [:numref:`sec_natural-language-inference-bert`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_bert`]{.content-visible when-profile="staging"} trên một GPU, chẳng hạn trong một notebook lưu trữ trực tuyến (:numref:`sec_hosted_notebooks`), một lần với kích thước batch mặc định và một lần với một nửa kích thước đó. Hãy ghi lại giá trị đỉnh của từng góc nhìn trong ba góc nhìn bộ nhớ GPU ở :numref:`fig_bg_allocator` cho cả hai lần chạy.
    1. Góc nhìn nào trong ba góc nhìn quyết định việc lần chạy có vừa với một card hay không, và vì sao?
    1. Hãy khớp giá trị đỉnh của góc nhìn đó theo hàm tuyến tính của kích thước batch, rồi dự đoán kích thước batch lớn nhất chạy vừa trên card 24 GB và trên card 80 GB. Hệ số chặn biểu diễn phần nào của bộ nhớ?
    1. Hãy chạy thử một kích thước batch nằm giữa hai lần chạy trên, hoặc mức dự đoán cho card 24 GB nếu có sẵn card như vậy, rồi so sánh đỉnh đo được với dự đoán tuyến tính.
   :exlabel:`ex_cloud-instances-peak-memory`

<!--en:b16ce611-->
1. **Ranh giới tin cậy.** Một tác vụ tinh chỉnh đọc dữ liệu huấn luyện từ kho lưu trữ đối tượng bằng khóa truy cập lưu trên máy ảo và ghi checkpoint xuống ổ đĩa cục bộ của máy ảo đó.
    1. Dữ liệu là một tập dữ liệu công khai và tác vụ chạy trên máy chủ thuộc sàn giao dịch. Ngoài tập dữ liệu, đơn vị vận hành máy chủ có thể đọc hoặc thay đổi những gì trong lúc tác vụ đang chạy? Hạng mục nào trong số đó vẫn quan trọng dù dữ liệu là công khai? Vì sao mã hóa ổ đĩa của máy ảo không bảo vệ được chúng khỏi đơn vị vận hành máy chủ?
    1. Dữ liệu là hồ sơ bệnh án của một bệnh viện và tác vụ được chuyển lên một đám mây siêu quy mô. Những bên nào vẫn có thể đọc dữ liệu và checkpoint trong lúc tác vụ chạy? Ngoài các biện pháp kiểm soát kỹ thuật, cần phải có thỏa thuận gì trước khi được phép tải hồ sơ lên?

<!--en:95619864-->
1. [code] **Thời gian kỹ sư trong mô hình chi phí.** Trong `#cloud-instances-cost-model`, cột `complete` cộng thêm `setup_hours * engineer_per_hour` vào hóa đơn.
    1. Hãy giải thích vì sao số hạng này không thể làm thay đổi việc GPU nào rẻ nhất, bất kể giá trị của `engineer_per_hour` là bao nhiêu, miễn là `setup_hours` như nhau cho cả ba GPU.
    1. Một kỹ sư ngồi chờ kết quả hoặc theo dõi lần chạy tiêu tốn một tỷ lệ $f$ của `wall_hours` cho nó. Hãy cộng khoảng thời gian này theo đơn giá `engineer_per_hour` vào `complete`, và tìm giá trị $f$ tại đó H100 và RTX 4090 có tổng chi phí bằng nhau. Giá trị này tương ứng với bao nhiêu phút chú ý trong suốt lần chạy 8 giờ trên RTX 4090?
    1. Hãy bỏ cả hai số hạng chi phí kỹ sư. H100 cần có `relative_speed` bằng bao nhiêu để ngang bằng RTX 4090 nếu chỉ tính riêng hóa đơn?
    1. Hãy lấy giá thuê theo nhu cầu hôm nay của ba dòng GPU trên từ một sàn giao dịch trong :numref:`tab_cloud_prices`, ghi rõ ngày tra cứu và tính lại tỷ lệ hòa vốn $f$. Giá trị này có xê dịch quá hai lần không?
   :exlabel:`ex_cloud-instances-engineering-time`

<!--en:47408d3e-->
1. [code] **Kịch bản kiểm thử khói.** Hãy viết một kịch bản mà mọi máy đi thuê đều phải vượt qua trước khi bước vào đợt chạy dài. Kịch bản huấn luyện một mô hình nhỏ tùy chọn trên `d2l.FashionMNIST` và thoát ngay kèm thông báo rõ ràng tại bước kiểm tra đầu tiên thất bại.
    1. Hãy lập trình bốn bước kiểm tra: bộ tăng tốc chỉ định trên dòng lệnh hiện diện và nhận diện được; thư mục lưu checkpoint còn trống tối thiểu một số byte cho trước; một bước huấn luyện chạy thành công trên bộ tăng tốc; và một checkpoint được ghi bằng `d2l.save_checkpoint` rồi đọc lại bằng `d2l.load_checkpoint` tái tạo chính xác từng tensor tham số và trạng thái bộ tối ưu.
    1. Hãy thêm bước kiểm tra thứ năm so sánh số batch mỗi giây mà bộ lặp dữ liệu cung cấp với số bước huấn luyện mỗi giây mà mô hình duy trì được trên một batch đã nằm sẵn trên thiết bị. Vì sao phải đo riêng hai tốc độ này?
    1. Hãy chủ động gây ra từng lỗi trên máy của bạn: yêu cầu dung lượng trống lớn hơn mức ổ đĩa hiện có, đặt thư mục checkpoint thành chỉ đọc và làm chậm bộ lặp bằng một lệnh `time.sleep` ở mỗi batch. Hãy chạy bài kiểm tra chỉ đọc bằng tài khoản người dùng thường (không phải root), vì root bỏ qua quyền thư mục. Nếu không có kịch bản này, từng lỗi trên sẽ bộc lộ vào thời điểm nào trong một đợt chạy 8 giờ ghi checkpoint mỗi giờ một lần? Lỗi nào sẽ không bao giờ làm dừng đợt chạy?
   :exlabel:`ex_cloud-instances-smoke-test`

<!--en:c4992092-->
1. **NVLink hay PCIe.** ● Hai nhà cung cấp cùng chào thuê tám GPU H100 với mức giá mỗi giờ GPU như nhau. Một nút kết nối các GPU bằng NVLink, nút kia chỉ nối qua PCIe 5.0. Một tác vụ song song dữ liệu huấn luyện mô hình transformer có $N$ tham số với gradient BF16, sao cho $S = 2N$ byte đi vào thời gian truyền thông (:numref:`sec_multi_gpu`). Mỗi GPU xử lý $b$ token mỗi bước, tiêu tốn $6Nb$ FLOP (:numref:`sec_scaling-laws`). Lấy băng thông bus $1/\beta_\textrm{link}$ bằng tốc độ danh định mỗi chiều – 450 GB/s cho NVLink và 64 GB/s cho PCIe – và giả sử cả hai nút đều duy trì 40% mức đỉnh 989 TFLOPS tính toán BF16 dày đặc của H100. Giả sử truyền thông không chồng lấp với tính toán.
    1. Với $N = 1.3 \times 10^9$, hãy tính thời gian mỗi bước trên từng nút tại $b = 16{,}384$ và tại $b = 4{,}096$. Giá thuê nút PCIe phải giảm đi bao nhiêu phần để ngang bằng nút NVLink về chi phí trên mỗi token?
    1. Tỷ số giữa thời gian truyền thông và thời gian tính toán không phụ thuộc vào $N$, vì cả hai khoảng thời gian đều tăng tỷ lệ thuận với đại lượng đó (:numref:`sec_hardware`). Trên mỗi nút, hãy tìm số token trên mỗi GPU trong mỗi bước để thời gian truyền thông đúng bằng thời gian tính toán.
    1. Tích lũy gradient (:numref:`subsec_mp-accumulation`) chỉ truyền thông một lần sau mỗi $N_{\textrm{accumulation}}$ microbatch. Kỹ thuật này làm thay đổi ngưỡng bạn vừa tìm được như thế nào, và nó làm thay đổi điều gì trong quá trình huấn luyện?

<!--en:5e51df06-->
1. **Khởi động lại trên máy spot.** ● Một tác vụ cần $T$ giờ tính toán. Trên năng lực tính toán dạng spot, các lần gián đoạn xuất hiện theo quá trình Poisson với thời gian trung bình giữa hai lần liên tiếp là $M$. Sau mỗi lần gián đoạn, một máy ảo thay thế mất $R$ giờ để khởi động và tác vụ phải chạy lại từ đầu. Giá thuê spot bằng một tỷ lệ $q$ so với giá theo nhu cầu, và thời gian khởi động lại cũng bị tính phí. Giả sử không có gián đoạn nào xảy ra trong lúc máy thay thế đang khởi động, khi đó kỳ vọng thời gian thực để hoàn tất là

   $$\mathbb{E}[T_{\textrm{wall}}] = \left(e^{T/M} - 1\right)(M + R).$$

   Bài tập :exref:`ex_hosted-notebooks-checkpoint-interval`b của :numref:`sec_hosted_notebooks` xây dựng công thức tương ứng cho trường hợp quá trình khôi phục cũng có thể bị gián đoạn. Khi đó thừa số $M + R$ trở thành $M e^{R/M}$.
    1. Với $T = 8$ giờ, $R = 0.25$ giờ và $q = 0.5$, hãy tính chi phí spot kỳ vọng theo tỷ lệ so với chi phí theo nhu cầu ứng với $M = 24$, $8$ và $4$ giờ.
    1. Cho $R \ll M$ và $q = 0.5$. Hãy chứng minh rằng thuê máy spot rẻ hơn theo kỳ vọng khi và chỉ khi $T$ nhỏ hơn một bội số cố định của $M$, và hãy tính bội số đó.
    1. Bây giờ giả sử tác vụ ghi một checkpoint sau mỗi $\tau = \sqrt{2 \delta
       M}$ giờ tính toán – chu kỳ của :citet:`Young.1974` từ bài tập :exref:`ex_hosted-notebooks-checkpoint-interval`a – trong đó mỗi lần ghi mất $\delta$ giờ. Một lần gián đoạn chỉ làm mất phần công việc tính từ checkpoint gần nhất. Hãy áp dụng công thức của $\mathbb{E}[T_{\textrm{wall}}]$ cho một chặng có độ dài $\tau + \delta$, và tìm giá trị $q$ lớn nhất mà tại đó máy spot vẫn rẻ hơn theo kỳ vọng với $\delta = 2$ phút, $R = 0.25$ giờ và $M = 24$, $8$, $4$, $2$ và $1$ giờ.
   :exlabel:`ex_cloud-instances-spot-restart`

<!--en:6f2f5d3a-->
[Thảo luận](https://d2l.discourse.group/t/36843)

<!--en:f2f65b97-->
Điện toán đám mây: phân khúc thuê GPU, chi phí cho mỗi kết quả hoàn thành và khả năng chịu lỗi trên máy spot<br>**siêu quy mô so với chuyên biệt so với sàn giao dịch · chi phí mỗi kết quả · NVLink so với PCIe · khởi động lại trên máy spot · phí truyền dữ liệu ra ngoài · máy ảo dùng rồi bỏ**

<!--en:de0a669e-->
::: {.slide title="Khi dự án vượt quá môi trường cục bộ và dịch vụ lưu trữ"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:734e2594-->
- **Ba rào cản buộc phải thuê đám mây:** (1) Thời gian huấn luyện vượt quá giới hạn phiên/hạn ngạch 12 giờ của dịch vụ lưu trữ; (2) tinh chỉnh toàn phần hoặc ngữ cảnh dài cần $80\text{--}96\text{ GB}$ HBM; (3) mở rộng đa GPU cần liên kết NVLink $450\text{--}900\text{ GB/s}$.

<!--en:e804ab1e-->
- **Hai nguyên tắc đám mây bền vững:** Chọn máy theo **tổng chi phí cho mỗi kết quả hoàn thành** (đừng chỉ nhìn giá niêm yết theo giờ), và coi mọi máy ảo đi thuê là tài nguyên **dùng rồi bỏ**.

<!--en:d723510d-->
::: {.slide title="Ba phân khúc nhà cung cấp bộ tăng tốc đám mây"}

<!--en:e2ad9d75-->
[Thị trường cho thuê]{.kicker}

<!--en:dd8c7c00-->
Các nhà cung cấp dịch vụ thuê GPU ít khác nhau ở bản thân chip bán dẫn mà khác ở dịch vụ quản lý đi kèm, biên độ phân tán giá và ranh giới tin cậy vận hành:

<!--en:e8ac7f97-->
- **Đám mây siêu quy mô (AWS, GCP, Azure):** Nền tảng doanh nghiệp toàn diện (IAM, VPC, tuân thủ, lưu trữ có quản lý, TPU của GCP ở mức $\sim\$1.20/\text{hr}$ cho v5e); giá GPU theo nhu cầu cao nhất và cần duyệt hạn ngạch.

<!--en:b59ef5fb-->
- **Nhà cung cấp chuyên biệt GPU (Lambda, Nebius, Voltage Park, CoreWeave):** Liên kết đa GPU tốc độ cao và ảnh hệ thống học máy dựng sẵn, tự khởi chạy ngay ($\sim\$2\text{--}6/\text{hr}$ mỗi H100).

<!--en:6c93e948-->
- **Sàn giao dịch (Vast.ai, RunPod):** Gom máy từ trung tâm dữ liệu và cộng đồng, gồm cả RTX 4090 tiêu dùng ($\sim\$0.30\text{--}0.89/\text{hr}$) và H100 từ $\sim\$1.80/\text{hr}$.

<!--en:10c7c72f-->
::: {.slide title="Ranh giới tin cậy, tuân thủ và cô lập máy chủ"}

<!--en:601ce421-->
[Kiến trúc bảo mật]{.kicker}

<!--en:7ecdfc55-->
- **Máy chủ cộng đồng trên sàn giao dịch:** Đơn vị vận hành bên thứ ba có quyền truy cập vật lý và quyền root trên trình ảo hóa; mã hóa ổ đĩa không thể giấu khóa hay trọng số vốn phải nằm ở dạng rõ trong RAM/VRAM lúc thực thi.

<!--en:a6d9c34a-->
- **Trung tâm dữ liệu kiểm định và đám mây siêu quy mô:** Dùng phân khúc đã kiểm định cùng token giới hạn phạm vi ngắn hạn cho trọng số độc quyền, và yêu cầu ký thỏa thuận pháp lý **BAA** (kèm kiểm soát VPC/KMS) trước khi tải lên dữ liệu chịu quản lý (HIPAA).

<!--en:0373268b-->
::: {.slide title="Ảnh chụp giá thuê GPU theo nhu cầu (tháng 11 năm 2026)"}

<!--en:bfe6f3da-->
[Biên độ thị trường]{.kicker}

<!--en:fb0600b7-->
- **Chênh lệch giá $3\times\text{--}5\times$ cho cùng một dòng chip:** Một card H100 80 GB có giá thuê $\$1.80\text{--}3.99/\text{hr}$ trên sàn giao dịch, $\$1.99\text{--}4.50/\text{hr}$ ở nhà cung cấp chuyên biệt GPU và $\$6.88\text{--}11.00/\text{hr}$ trên đám mây siêu quy mô.

<!--en:241a3eaf-->
- **Phân khúc khởi điểm 24 GB:** RTX 4090 trên sàn giao dịch ($\$0.30\text{--}0.89/\text{hr}$) và L4 trên đám mây siêu quy mô ($\$0.71\text{--}0.80/\text{hr}$) đáp ứng tốt tinh chỉnh và đánh giá đơn GPU với hóa đơn tối thiểu.

<!--en:e379b70b-->
::: {.slide title="Vì sao liên kết đa GPU không được định giá tuyến tính"}

<!--en:0090f05f-->
[Số học liên kết truyền thông]{.kicker}

<!--en:62986f88-->
- **NVLink ($450\text{ GB/s}$) so với PCIe 5.0 ($64\text{ GB/s}$) trên hệ thống $8\times\text{H100}$:** Ở mức duy trì $395.6\text{ TFLOP/s}$, thời gian truyền thông bằng thời gian tính toán tại $b_{\text{balance}} \approx 513$ token/GPU trên NVLink so với $3{,}606$ token/GPU trên PCIe ($W = 8$).

<!--en:a0b439f4-->
- **Tác động tại $b = 4{,}096$ token/GPU:** NVLink chỉ làm tăng thêm $\sim 13\%$ chi phí thời gian, trong khi PCIe làm tăng tới **$88\%$ chi phí thời gian** trừ khi được khấu hao bằng tích lũy gradient.

<!--en:5101a0ef-->
::: {.slide title="Tổng chi phí cho mỗi kết quả hoàn thành so với giá thuê theo giờ"}

<!--en:1bd8ba3a-->
[Kinh tế học thí nghiệm]{.kicker}

<!--en:448750b8-->
- **Hóa đơn đám mây trực tiếp:** Bao gồm thời gian chạy thực tế $T_{\text{wall}}$, số giờ thiết lập $T_{\text{setup}}$, lưu trữ bền vững $C_{\text{store}}$ (vẫn tính phí ngay cả khi dừng máy) và phí truyền dữ liệu ra ngoài $C_{\text{egress}}$.

<!--en:99a068aa-->
- **Thời gian kỹ sư ($p_{\text{eng}}$):** Các vòng thiết lập/gỡ lỗi cộng với phần thời gian chú ý chờ đợi $f \cdot T_{\text{wall}}$ thường vượt xa hóa đơn thuê GPU thuần túy.

<!--en:58f05932-->
::: {.slide title="Mô hình hóa chi phí thí nghiệm qua các phân khúc GPU" layout="tight"}

<!--en:0553b36a-->
[Mô hình chi phí thực thi được]{.kicker}

<!--en:0a3ed353-->
So sánh RTX 4090 trên sàn giao dịch ($\$0.40/\text{hr}$), A100 80 GB ($\$1.20/\text{hr}$) và H100 ($\$2.50/\text{hr}$) trên một tác vụ mất 8 giờ với card 4090:

<!--en:f724decc-->
- **Chỉ tính hóa đơn:** Card 4090 thắng ($\$5.40$ so với $\$8.60$ và $\$9.92$) vì mức giá theo giờ thấp hơn $6.25\times$ vượt qua mức tăng tốc $3\times$ của H100.

<!--en:ff31fbf0-->
- **Cộng 0.5 giờ thiết lập ở mức $\$60/\text{hr}$:** Tổng chi phí hội tụ về **$\$35.40$ so với $\$38.60$ so với $\$39.92$** – chi phí thiết lập cố định dịch chuyển cả ba như nhau, thu hẹp chênh lệch xuống dưới $\$5$.

<!--en:7b5ccff9-->
::: {.slide title="Mô hình hóa chi phí thí nghiệm qua các phân khúc GPU (mã nguồn)" layout="tight"}

<!--en:0553b36a-2-->
[Mô hình chi phí thực thi được]{.kicker}

<!--en:4cb1c5cb-->
::: {.slide title="Khi nào GPU đắt tiền hơn lại rẻ hơn tính trên tổng thể"}

<!--en:304bac5c-->
[Phân tích điểm hòa vốn]{.kicker}

<!--en:7ed72f16-->
- **1. Thêm một vòng gỡ lỗi 30 phút ($\$30+$):** Đẩy tổng chi phí lần chạy 8 giờ trên RTX 4090 từ $\$35.40$ lên trên $\$65$, khiến lần chạy 2.67 giờ trên H100 ($\$39.92$) rẻ hơn hẳn.

<!--en:8d7bb770-->
- **2. Ngưỡng chú ý 7 phút ($f \approx 1.4\%$):** Vì H100 tiết kiệm $5.33\text{ hours}$ thời gian thực chỉ với $\$4.52$ tăng thêm trên hóa đơn, nên nếu việc chờ đợi lần chạy 8 giờ tiêu tốn dù chỉ **$6.8\text{ minutes}$** công chú ý của kỹ sư ở mức $\$60/\text{hr}$, H100 sẽ thắng.

<!--en:5e0c7e77-->
::: {.slide title="Kinh tế học của năng lực tính toán spot và có thể bị thu hồi"}

<!--en:125427aa-->
[Tính toán có thể bị thu hồi]{.kicker}

<!--en:62cdd198-->
- **Bùng nổ hàm mũ khi không lưu checkpoint:** Nếu một lần chạy $8\text{ h}$ phải khởi động lại từ đầu sau các gián đoạn Poisson ($M = 4\text{ h}$, $R = 0.25\text{ h}$), thời gian thực kỳ vọng vọt lên tới $27.2\text{ h}$ – đắt gấp **$1.70\times$** so với thuê theo nhu cầu ngay cả khi được giảm giá spot $50\%$.

<!--en:99e13f47-->
- **Tuyệt đối không chạy tác vụ không lưu checkpoint hoặc phiên tương tác trực tiếp trên máy ảo spot.**

<!--en:e23b326e-->
::: {.slide title="Lưu checkpoint giúp máy spot sinh lời như thế nào"}

<!--en:1616a06c-->
[Chạy spot bền bỉ]{.kicker}

<!--en:2821b1ff-->
Khi kịch bản huấn luyện lưu một checkpoint bền vững mất thời lượng $\delta$ sau mỗi $\tau^* = \sqrt{2\delta M}$ giờ, mỗi lần gián đoạn chỉ làm mất tối đa $\tau^*$ tiến độ thay vì mất trắng toàn bộ lần chạy:

<!--en:f9c3bf53-->
- **Kỳ vọng thời gian thực của từng chặng:** Mỗi chặng có độ dài $\tau^* + \delta$ hoàn tất trong thời gian thực kỳ vọng:
  $$\mathbb{E}[T_{\text{seg}}] = \left(e^{(\tau^* + \delta)/M} - 1\right)(M + R)$$

<!--en:b419726d-->
- Vì $(\tau^* + \delta) / M \ll 1$, hiện tượng bùng nổ hàm mũ biến mất ($e^x - 1 \approx x + x^2/2$).

<!--en:ee9f3aaf-->
- **Tác động cụ thể ($T = 8\text{ h}$, $\delta = 2\text{ min}$, $R = 15\text{ min}$):**
  - Ngay cả khi gián đoạn xảy ra trung bình mỗi $M = 4\text{ hours}$, việc lưu checkpoint sau mỗi $\tau^* \approx 31\text{ minutes}$ vẫn giữ tổng chi phí phụ trội đủ nhỏ để máy spot rẻ hơn máy theo nhu cầu với mọi tỷ lệ giá $q \lesssim 0.80$.

<!--en:3159c391-->
::: {.slide title="Hóa đơn ẩn: phí truyền dữ liệu ra ngoài và lưu trữ nhàn rỗi"}

<!--en:ec6c7757-->
[Chi phí lưu trữ và mạng]{.kicker}

<!--en:e51e2639-->
- **Cú sốc phí truyền dữ liệu ra ngoài ($\sim\$0.09/\text{GB}$):** Tải về một checkpoint $140\text{ GB}$ mỗi ngày một lần suốt 30 ngày ($4.2\text{ TB}$) tiêu tốn **$\approx\$370$ phí truyền dữ liệu ra ngoài** – đắt hơn cả thuê một card RTX 4090 trên sàn giao dịch chạy 24/7 suốt cả tháng.

<!--en:6682e559-->
- **Ba nguyên tắc phòng vệ:** Đặt máy tính toán và kho lưu trữ đối tượng trong cùng một vùng đám mây, dùng kho lưu trữ miễn phí truyền ra (ví dụ R2 / RunPod) cho quy trình liên đám mây, và xóa ngay các ổ NVMe không còn gắn với máy ảo.

<!--en:95fc5039-->
::: {.slide title="Kiểm tra xác nhận phút đầu tiên và kiểm thử khói"}

<!--en:7012bfd8-->
[Tiếp nhận máy ảo mới]{.kicker}

<!--en:b73e2bc2-->
- **Kiểm tra khởi động và shell:** Bắt đầu bên trong `tmux new -s train`, chạy `nvidia-smi` và `df -h`, rồi xác nhận framework nhận diện được CUDA trước khi khởi chạy tác vụ dài.

<!--en:e6f83c1b-->
- **Kiểm thử khói tự động trong 60 giây:** Xác nhận (1) dung lượng VRAM trống trên GPU, (2) thư mục gắn kết lưu checkpoint có quyền ghi (phát hiện ổ chỉ đọc trước giờ thứ 1), (3) 1 bước truyền xuôi/truyền ngược + ghi và đọc lại checkpoint khớp từng bit, và (4) tốc độ bộ nạp dữ liệu tính theo batch/giây $>$ tốc độ GPU tính theo bước/giây.

<!--en:e96e2fdf-->
::: {.slide title="Máy tính toán dùng rồi bỏ, sản phẩm đầu ra bền vững"}

<!--en:9ff61899-->
[Vòng đời vận hành]{.kicker}

<!--en:d0c050b9-->
Tách biệt vòng đời nghiên cứu của bạn khỏi vòng đời của bất kỳ máy ảo đơn lẻ nào:

<!--en:bce3864c-->
- **Khởi tạo và sao chép mã:** Khởi động từ ảnh hệ thống học sâu tiêu chuẩn, kết nối qua đường hầm SSH và chạy `git clone` kho mã nguồn của bạn.

<!--en:2546d4b7-->
- **Đồng bộ checkpoint ra ngoài máy:** Định kỳ đẩy checkpoint và nhật ký lên kho lưu trữ đối tượng bền vững (S3, GCS, R2) để nếu mất máy ảo thì chỉ mất tối đa một chu kỳ lưu checkpoint.

<!--en:c36f99b1-->
- **Thu dọn và rào chắn an toàn:** Xóa ngay máy ảo, ổ đĩa tạm, bản chụp nhanh và địa chỉ IP đặt chỗ ngay khi hoàn tất. Thiết lập **cảnh báo cước phí** ngay từ ngày đầu, đồng thời giữ **hạn ngạch GPU của tài khoản** ở mức chặt để khóa API bị lộ không thể bật 100 GPU qua đêm.

<!--en:06f5b97a-->
::: {.slide title="Kiểm tra khái niệm: kinh tế đám mây và độ tin cậy"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:cd25949f-->
Hãy kiểm tra tư duy hệ thống đám mây của bạn qua ba bài toán sau:

<!--en:73127adc-->
1. Khi đo đạc bộ nhớ của quá trình tinh chỉnh BERT qua nhiều kích thước batch, bộ nhớ hoạt động đỉnh tuân theo $M(B) = 1.8\text{ GiB} + 0.15\text{ GiB} \cdot B$, trong khi vùng bộ nhớ đặt chỗ của bộ cấp phát có đệm cao hơn $10\%$. Hệ số chặn $1.8\text{ GiB}$ biểu diễn thành phần nào, và thước đo bộ nhớ nào quyết định việc lần chạy có bị tràn bộ nhớ OOM trên card 24 GB hay không?

<!--en:11def560-->
2. Nếu không chạy kiểm thử khói trước khi huấn luyện, khi nào một thư mục lưu checkpoint chỉ đọc (`/mnt/ckpt`) mới bộc lộ lỗi trong một lần chạy kéo dài 8 giờ lưu mỗi giờ một lần? Còn một ổ đĩa mạng chậm chỉ cấp được 2 batch/giây cho một GPU có khả năng chạy 10 bước/giây thì sao?

<!--en:bb8a30fa-->
3. Không tính thời gian của kỹ sư, H100 ($\$2.50/\text{hr}$) cần hệ số `relative_speed` bằng bao nhiêu trong `#cloud-instances-cost-model` để ngang bằng RTX 4090 ($\$0.40/\text{hr}$) nếu chỉ xét riêng hóa đơn đám mây?

<!--en:7babdaf6-->
::: {.slide title="Kiểm tra khái niệm: kinh tế đám mây và độ tin cậy (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:7b95968f-->
1. **Hệ số chặn $1.8\text{ GiB}$** là phần bộ nhớ không phụ thuộc vào batch (tham số, gradient, trạng thái bộ tối ưu và ngữ cảnh CUDA). **Bộ nhớ đặt chỗ của bộ cấp phát / bộ nhớ cấp phát đỉnh so với VRAM vật lý** mới là yếu tố quyết định lỗi tràn bộ nhớ OOM.

<!--en:45812d13-->
2. Thư mục chỉ đọc sẽ gây sập chương trình **sau 1 giờ chạy** ở lần lưu đầu tiên (lãng phí một giờ tính toán). Bộ nạp dữ liệu chậm **không bao giờ báo lỗi** – nó âm thầm bỏ đói GPU ở mức hiệu suất $20\%$, làm chi phí đội lên gấp $5\times$.

<!--en:068a3a0f-->
3. Để khớp với hóa đơn $\$5.40$ của card 4090 (gồm $\$3.40$ tiền tính toán GPU sau khi trừ $\$2.00$ tiền lưu trữ/truyền dữ liệu ra ngoài), ta cần $(8.0 / s + 0.5) \times 2.50 = 3.40$ $\implies$ $8.0 / s = 0.86$ $\implies$ **`relative_speed` đạt $\approx 9.3\times$**.

<!--en:7b4c9b7d-->
::: {.slide title="Tóm tắt: kỹ thuật vận hành bộ tăng tốc đám mây"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:42251f8e-->
| Hạng mục quyết định | Cách tiếp cận ngây thơ | Thực hành chuẩn hệ thống |

<!--en:ad38497f-->
| **Chọn phân khúc nhà cung cấp** | Luôn chọn máy có mức giá $\$/\text{hr}$ thấp nhất | Chọn phân khúc khớp ranh giới tin cậy: sàn giao dịch cho dữ liệu công khai, chuyên biệt/siêu quy mô cho dữ liệu riêng tư/chịu quản lý |

<!--en:5bfd6b42-->
| **Chọn nút đa GPU** | Thuê $8\times\text{H100}$ qua PCIe cùng mức giá với NVLink | Kiểm tra băng thông liên kết ($450\text{ GB/s}$ của NVLink so với $64\text{ GB/s}$ của PCIe) đối chiếu với số token mỗi bước $b$ |

<!--en:15399a0b-->
| **So sánh chi phí** | Chỉ so sánh đơn giá thuê GPU theo giờ $p_{\text{gpu}}$ | So sánh **chi phí cho mỗi kết quả hoàn thành** gồm thời gian thực, số vòng thiết lập/gỡ lỗi, lưu trữ, truyền dữ liệu ra ngoài và công kỹ sư |

<!--en:2db76214-->
| **Máy ảo spot / có thể thu hồi** | Chạy tác vụ dài hoặc phiên tương tác không lưu checkpoint | Chỉ dùng spot khi có lưu checkpoint tự động ($\tau^* = \sqrt{2\delta M}$) và kịch bản khôi phục đã kiểm thử |

<!--en:73eb592a-->
| **Truyền dữ liệu và checkpoint** | Tải lặp đi lặp lại các checkpoint trên 100 GB qua lại giữa các đám mây | Đặt máy tính toán và lưu trữ cùng một vùng hoặc dùng nhà cung cấp miễn phí truyền dữ liệu ra ngoài |

<!--en:ca8e9552-->
| **Vòng đời máy ảo** | Lưu mã nguồn và bản checkpoint duy nhất ngay trên ổ cục bộ của máy ảo | Coi máy ảo là tài nguyên dùng rồi bỏ: dùng Git cho mã nguồn, `tmux` + kiểm thử khói khi khởi động, đồng bộ lên lưu trữ đối tượng, xóa sạch tài nguyên khi xong |
