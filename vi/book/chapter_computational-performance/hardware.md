<!--en:b8374a83-->
# Phần cứng

<!--en:036ff085-->
Mục trước đã đặc trưng một GPU qua hai hằng số – tốc độ số học đỉnh $P$ và băng thông bộ nhớ $\beta$ – đồng thời chỉ ra rằng một phép toán thực hiện $I$ FLOP trên mỗi byte chạy tối đa ở tốc độ $\min(P, I\beta)$. Trên RTX 4090, $P = 165$ TFLOP/s đối với phép nhân ma trận bf16 và $\beta \approx 1$ TB/s: trong khoảng thời gian chiếc card đọc một byte từ bộ nhớ, nó có thể thực thi 165 phép toán dấu phẩy động. Hai con số này từ đâu mà có, và vì sao việc di chuyển một byte lại tốn nhiều thời gian hơn một phép tính FLOP đến vậy?

<!--en:8c1d525f-->
Hãy xét bài toán sinh văn bản từng token một bằng mô hình GPT 1B tham số (:numref:`sec_kv-cache`). Ở định dạng bf16, bộ trọng số của nó chiếm 2 GB, và mỗi token sinh ra đều phải đọc toàn bộ khối trọng số đó. Phần tính toán số học cho một token ($2 \times 10^9$ FLOP) chỉ tiêu tốn của các Tensor Core 12 µs, trong khi đọc 2 GB trọng số ở mức băng thông thực đạt 0.9 TB/s lại mất tới 2.2 ms. Vì thế một luồng đơn lẻ chỉ giải mã được tối đa ~450 token/s, bỏ mặc các khối số học nằm nhàn rỗi hơn 99% thời gian.

<!--en:e523b495-->
Ba thực tế vật lý giải thích cho khoảng cách này: dữ liệu phải vượt qua ranh giới giữa các con chip; dây dẫn ngoài chip thu nhỏ chậm hơn nhiều so với bóng bán dẫn trên chip; và di chuyển một byte tiêu thụ năng lượng lớn hơn hàng bậc độ lớn so với tính toán trên chính byte đó. Hợp lại, chúng lý giải vì sao điểm gờ $P/\beta$ nằm ở mức hàng trăm và ngày càng tăng qua các thế hệ phần cứng. Ví dụ thực tế xuyên suốt của chúng ta là trạm làm việc dùng để chạy các notebook của cuốn sách này (bốn GPU RTX 4090, cuối năm 2026); :citet:`Hennessy.Patterson.2011` trình bày sâu về kiến trúc máy tính, còn :numref:`sec_hardware_buyers` bàn về việc lựa chọn phần cứng.

<!--en:e4c07350-->
## Hệ thống phân cấp bộ nhớ

<!--en:27b5060f-->
Mọi byte mà chương trình chạm tới đều cư trú trong một hệ thống phân cấp các bộ nhớ đánh đổi dung lượng lấy tốc độ (:numref:`fig_memory_hierarchy`). Các thanh ghi trên đế chip và bộ nhớ đệm SRAM chỉ chứa ~0.1 GB nhưng cung cấp băng thông hàng chục TB/s. Bộ nhớ DRAM nằm ngoài đế của GPU – tức *bộ nhớ băng thông cao* (HBM) trên các dòng card trung tâm dữ liệu hoặc GDDR trên card phổ thông – chứa từ hàng chục đến hàng trăm GB ở tốc độ 1–8 TB/s. DRAM của máy chủ chứa hàng trăm GB ở tốc độ ~0.5 TB/s trên mỗi đế cắm CPU, ổ lưu trữ flash NVMe chứa hàng terabyte ở tốc độ ~14 GB/s, và lưu trữ qua mạng còn nằm xa hơn nữa.

<!--en:c4043676-->
![Hệ thống phân cấp bộ nhớ vào cuối năm 2026. Mỗi tầng đi xuống phía dưới lưu giữ nhiều hơn hàng bậc độ lớn số byte nhưng cũng truyền tải ít hơn hàng bậc độ lớn số byte mỗi giây.](../img/mdl-perf-memory-hierarchy.svg)

<!--en:2a80943d-->
### Băng thông và độ trễ

<!--en:46abf130-->
:numref:`fig_bandwidth_ladder` xếp hạng các đường truyền dữ liệu của một tác vụ huấn luyện trải rộng gần ba bậc độ lớn, từ 14 GB/s (NVMe) lên tới 8 TB/s (HBM của NVIDIA B200). Chỉ một quy tắc duy nhất giải thích mọi bậc thang: **băng thông bằng số dây dẫn dữ liệu nhân với tốc độ bit trên mỗi dây**. RTX 4090 truy cập bộ nhớ GDDR6X qua 384 dây ở tốc độ 21 Gb/s mỗi dây (~1 TB/s), trong khi khe cắm PCIe 4.0 ×16 của nó chỉ có 16 làn mỗi chiều ở tốc độ 16 Gb/s mỗi làn (32 GB/s) – tốc độ trên từng dây xấp xỉ ngang nhau, nhưng số dây ít hơn tới $24\times$.

<!--en:7e21786d-->
Khoảng cách vật lý quyết định số lượng dây dẫn. Các chồng HBM nằm ngay bên trong vỏ đóng gói GPU, chỉ cách đế chip vài mili-mét và được nối bằng hàng nghìn sợi dây ngắn; đường mạch trên bo mạch chủ hỗ trợ vài trăm dây, còn các khe cắm hay dây cáp chỉ còn vài chục làn. **Mỗi bước lùi xa khỏi đế chip lại cắt giảm số lượng dây dẫn, và kéo theo đó là băng thông, đi khoảng một bậc độ lớn.** Một GPU B200 đọc HBM ở tốc độ 8 TB/s, giao tiếp với các GPU ngang hàng qua NVLink 5 ở mức 0.9 TB/s (dùng ~36 làn với tốc độ 200 Gb/s mỗi làn), và nối về máy chủ qua PCIe 5.0 ở mức 64 GB/s.

<!--en:3450b9d9-->
![Băng thông của các đường truyền dữ liệu mà một tác vụ huấn luyện sử dụng, cuối năm 2026. Các liên kết được tính theo một chiều. Đường truyền bộ nhớ và liên kết máy chủ trên máy thử nghiệm được tô màu cam.](../img/mdl-perf-bandwidth-ladder.svg)

<!--en:48e46416-->
Băng thông chi phối lưu lượng ở trạng thái ổn định; còn *độ trễ* (latency) là thời gian để byte đầu tiên đi tới đích (:numref:`fig_latency_ladder`, kèm các số đo vi chuẩn trên RTX 4090 từ :citet:`Luo.Fan.Li.ea.2024`). Một phép toán tức thì được điều phối từ Python tốn 10–100 µs thời gian máy chủ (trong đó riêng lệnh khởi chạy kernel phần cứng mất 1–5 µs). Trong 10 µs, RTX 4090 đã kịp luân chuyển 10 MB dữ liệu, đó là lý do các phép toán nhỏ bị chi phối hoàn toàn bởi chi phí điều phối chứ không phải bởi bộ nhớ hay tính toán.

<!--en:55464b1b-->
![Độ trễ trên thang logarit. Mục được tô nổi bật là thời gian máy chủ của một phép toán framework được điều phối từ Python, mà lệnh khởi chạy kernel là một phần trong đó.](../img/mdl-perf-latency-ladder.svg)

<!--en:72a70315-->
Độ trễ và băng thông tương tác chặt chẽ qua *khuôn mẫu truy cập*. DRAM chỉ đạt mức băng thông danh định trên các địa chỉ tuần tự. Chúng ta hãy thử gom dữ liệu từ một vector fp32 dung lượng 1 GiB `x[idx]`, một lần với `idx` là hoán vị đồng nhất và một lần với hoán vị ngẫu nhiên. Bộ nhớ GPU truyền dữ liệu theo từng *cung từ* (sector) 32 byte, nên mỗi lượt đọc ngẫu nhiên 4 byte đều kéo về nguyên một sector 32 byte trong khi vector chỉ số và vector đầu ra vẫn truyền tuần tự (tổng lượng byte di chuyển tăng khoảng ~$3\times$).

<!--en:9e6597e0-->
Phép gom theo hoán vị đồng nhất luân chuyển dữ liệu ở mức ~0.9 TB/s, trong khi phép gom ngẫu nhiên mất tới ~37 ms (chậm hơn $8\text{--}11\times$) và chỉ đạt một phần ba băng thông đỉnh ngay cả khi đã tính hào phóng trọn một sector 32 byte cho mỗi lượt đọc. Xa hơn cấp độ sector 32 byte, DRAM phục vụ dữ liệu từ những *hàng* (rows) đang mở có kích thước vài kilobyte; các địa chỉ liên tiếp dùng chung một hàng đang mở, trong khi các địa chỉ ngẫu nhiên liên tục phải trả độ trễ mở hàng mới (đồng thời trượt bộ nhớ đệm dịch địa chỉ).

<!--en:3d6edfdb-->
Các phép nhân ma trận đặc và phép tra cứu embedding (vốn đọc các hàng liền kề dài hàng nghìn byte cho mỗi token) đều truyền dữ liệu rất hiệu quả. Ngược lại, các truy cập ngẫu nhiên hạt mịn (ma trận thưa, duyệt đồ thị, bảng băm) chỉ chạy được ở một phần nhỏ của $\beta$. Tổng quát hơn, truyền một khối liền kề gồm $n$ byte với độ trễ khởi động $\alpha$ mất thời gian $t(n) = \alpha + n/\beta$ và đạt một nửa băng thông đỉnh tại kích thước $n_{1/2} = \alpha\beta$ :cite:`Hockney.1994`. Đối với ổ đĩa NVMe ($\alpha \approx 50\text{--}100$ µs, $\beta = 14$ GB/s), $n_{1/2} \approx 1$ MB, đó là lý do các tập dữ liệu trên đĩa luôn được xáo trộn theo từng mảnh cỡ megabyte thay vì từng mẫu đơn lẻ.

<!--en:bb94955d-->
## Năng lực tính toán và băng thông bộ nhớ

<!--en:da2b5f00-->
### Diện tích và chu vi

<!--en:8aba480d-->
Các khối số học lấp đầy phần ruột bên trong của đế bán dẫn (tăng theo diện tích, $O(n^2)$), trong khi các chân đệm vào/ra lại xếp dọc theo chu vi, hay *đường bờ* (shoreline), đại lượng tăng theo chiều dài cạnh ($O(n)$, :numref:`fig_shoreline`). Thu nhỏ bóng bán dẫn cũng dẫn tới hệ quả tương tự: mật độ mạch logic tăng gấp bốn lần khi kích thước tiến trình giảm một nửa, trong khi khoảng cách chân hàn ở rìa đế chip co lại chậm hơn nhiều.

<!--en:8e1beade-->
![Tính toán tỷ lệ với diện tích, vào/ra tỷ lệ với chu vi. Nhân đôi cạnh của một đế chip giúp tăng gấp bốn lần năng lực tính toán nhưng chỉ nhân đôi không gian dành cho giao tiếp vào/ra.](../img/mdl-perf-shoreline.svg)

<!--en:930c1ef2-->
Các kiến trúc sư phần cứng giảm nhẹ nút thắt đường bờ theo hai cách:

<!--en:47d2f167-->
1. **Đặt HBM trên đế trung gian silicon:** Xếp chồng các đế DRAM theo chiều dọc ngay sát đế GPU giúp thay vài trăm đường mạch trên bo mạch bằng hàng nghìn sợi dây siêu ngắn và dày đặc trên đế trung gian (mang lại cho B200 băng thông 8 TB/s so với ~0.5 TB/s của một đế cắm CPU).

<!--en:eca8a252-->
2. **Đóng gói đa đế chip:** Vì công nghệ quang khắc giới hạn diện tích một đế đơn ở *giới hạn mặt nạ quang khắc* (~$858\,\textrm{mm}^2$), các bộ tăng tốc đầu bảng như B200 ghép hai đế chạm giới hạn quang khắc vào chung một vỏ đóng gói, nhân đôi chu vi để bố trí vừa tám chồng HBM.

<!--en:4fadae63-->
### Xu hướng qua các thế hệ

<!--en:5a052362-->
Xuyên suốt các thế hệ GPU trung tâm dữ liệu của NVIDIA từ V100 (2017) qua A100, H100 đến B200 (2024), số FLOP/s đặc 16-bit tăng khoảng ~$2.6\times$ sau mỗi thế hệ, băng thông bộ nhớ tăng ~$2.0\times$ và dung lượng tăng ~$1.8\times$ :cite:`Gholami.Yao.Kim.ea.2024`. Hệ quả là điểm gờ đã tăng gấp đôi từ 139 FLOP/byte trên V100 lên 295 trên H100 (281 trên B200): một phép toán có cường độ 200 FLOP/byte từng bị giới hạn bởi tính toán trên V100 nay lại trở thành bị giới hạn bởi băng thông trên H100 hay B200.

<!--en:56e34a57-->
### Năng lượng trên mỗi phép toán

<!--en:8a2d8354-->
Công suất tiêu thụ đặt ra chiếc trần cứng thứ hai lên băng thông. Trên tiến trình CMOS 45 nm (:numref:`fig_energy_ladder`, :citet:`Horowitz.2014`), một phép nhân fp32 tốn 3.7 pJ và một phép cộng số nguyên 8-bit chỉ tốn 0.03 pJ, trong khi đọc 64 bit từ DRAM ngoài chip tốn tới 1.3–2.6 nJ – xấp xỉ năng lượng của **500 phép nhân fp32**. Đọc SRAM trên chip nằm ở khoảng giữa (10–100 pJ tùy khoảng cách). Dù các tiến trình hiện đại kéo mọi con số tuyệt đối xuống thấp hơn, trật tự phân cấp vẫn giữ nguyên không đổi: di chuyển dữ liệu tiêu tốn năng lượng lớn hơn rất nhiều so với tính toán trên dữ liệu đó. Hợp nhất kernel, thu hẹp định dạng số và tính toán lại kích hoạt giúp tiết kiệm điện năng vì chính cùng lý do vật lý mà chúng giúp tiết kiệm thời gian.

<!--en:f095d206-->
![Năng lượng tiêu thụ cho mỗi phép toán trên tiến trình 45 nm. Một lượt đọc DRAM 64-bit tiêu tốn năng lượng ngang khoảng 500 phép nhân fp32.](../img/mdl-perf-energy-ladder.svg)

<!--en:cbaa3d48-->
## Kiến trúc GPU

<!--en:7a32f066-->
### Bộ đa xử lý luồng

<!--en:a146d685-->
Một GPU dành phần lớn diện tích đế bán dẫn của nó cho hàng nghìn khối số học được tổ chức thành các *bộ đa xử lý luồng* (streaming multiprocessor), viết tắt là SM (có 128 SM trên RTX 4090). Mỗi SM thực thi các luồng theo từng nhóm đồng bước gồm 32 luồng gọi là *warp*. Thay vì dựa vào các bộ nhớ đệm khổng lồ để che giấu độ trễ DRAM, mỗi SM chuyển đổi giữa các warp ngay ở từng chu kỳ xung nhịp để những warp khác tiếp tục tính toán trong lúc các warp bị nghẽn ngồi chờ dữ liệu từ bộ nhớ.

<!--en:3d5148b0-->
Theo định luật Little :cite:`Little.1961`, muốn lấp đầy ống dẫn bộ nhớ có băng thông $\beta = 1.0$ TB/s qua độ trễ 250 ns thì luôn cần duy trì $1.0\,\textrm{TB/s} \times 250\,\textrm{ns} \approx 250$ KB dữ liệu đang lưu chuyển trên đường truyền tại mọi thời điểm (~2 KB trên mỗi SM, tương đương 16 warp trên mỗi SM mà mỗi luồng đang chờ một lệnh nạp 4 byte). Những kernel phơi bày quá ít tính song song không đủ giữ 250 KB lưu chuyển đồng thời sẽ trở nên bị giới hạn bởi độ trễ thay vì bị giới hạn bởi băng thông.

<!--en:055566b3-->
### Tensor Core và định dạng số

<!--en:ae6bb8ee-->
*Tensor Core* thực hiện nhân và tích lũy các ô lát ma trận nhỏ chỉ trong một lệnh máy duy nhất, giúp khấu hao chi phí nạp và giải mã lệnh trên toàn bộ ô lát, rất giống mảng mạch đập trên TPU :cite:`Kung.1988,Jouppi.Young.Patil.ea.2017`. Trên H100, các Tensor Core bf16 đạt 989 TFLOP/s so với 67 TFLOP/s của fp32 vô hướng (gấp $15\times$); trên dòng card phổ thông RTX 4090, tỷ số này là $2\times$.

<!--en:9ac905a3-->
Ta có thể suy ra thông lượng đỉnh của RTX 4090 trực tiếp từ thông số kỹ thuật của nó: 128 SM $\times$ 128 khối fp32 $= 16{,}384$ khối, mỗi khối thực thi một phép nhân-cộng hợp nhất (2 FLOP) trong mỗi chu kỳ tại xung nhịp tăng cường 2.52 GHz:

<!--en:2e904c80-->
Các Tensor Core của nó chạy tf32 ở cùng mức 82.6 TFLOP/s, chạy bf16 (tích lũy ở fp32) tại tốc độ $2\times = 165.2$ TFLOP/s, và chạy fp8 danh định ở mức $4\times = 330.4$ TFLOP/s. Trong chương này ta đo trực tiếp tốc độ tf32 và bf16; còn tốc độ fp8 là con số danh định mà không đoạn mã nào của chương sử dụng tới.

<!--en:a4e9d5bf-->
![Các định dạng dấu phẩy động được vẽ chi tiết tới từng bit. fp32, tf32 và bf16 dùng chung số mũ 8-bit nên có cùng dải biểu diễn. tf32 là chế độ tính toán của các Tensor Core mà giá trị lưu trữ vẫn dài 32 bit; mọi bước giảm độ rộng khác đều cắt giảm một nửa số byte trên mỗi giá trị.](../img/mdl-perf-float-formats.svg)

<!--en:4632738e-->
Như :numref:`fig_float_formats` minh họa, việc thu hẹp định dạng số tạo ra hai tác động lên đường trần roofline:

<!--en:4684f3ff-->
1. **Giảm một nửa độ rộng giúp giảm một nửa số byte phải di chuyển** (tăng tốc các kernel giới hạn băng thông lên tới $2\times$ và giảm một nửa dung lượng lưu trữ trọng số), ngoại trừ tf32 vốn tính toán trên các giá trị 19-bit (phần định trị 10-bit) bên trong Tensor Core nhưng vẫn lưu số thực 32-bit trong bộ nhớ.

<!--en:710b060c-->
2. **Giảm một nửa độ rộng thường giúp nhân đôi trần tính toán $P$ của Tensor Core.**

<!--en:227b7338-->
Các định dạng từ 8 bit trở xuống đòi hỏi hệ số tỷ lệ tường minh. fp8 dùng E4M3 cho kích hoạt/trọng số lượt truyền xuôi và E5M2 cho gradient kèm các hệ số tỷ lệ theo từng tensor hoặc từng khối :cite:`Micikevicius.Stosic.Burgess.ea.2022`. Ở mức 4 bit (fp4 / E2M1, chỉ mã hóa đúng 15 giá trị từ $-6$ đến $6$), co giãn theo toàn tensor bị thất bại trước các giá trị ngoại lai, nên phần cứng áp dụng *vi co giãn* (microscaling) – dùng chung một hệ số tỷ lệ cho mỗi khối gồm 16 (NVFP4) hoặc 32 (OCP MX) phần tử :cite:`Rouhani.Zhao.More.ea.2023`.

<!--en:6cb67747-->
### Thông số kỹ thuật bộ tăng tốc

<!--en:d14e0128-->
:numref:`tab_gpu_specs` đối chiếu hai dòng GPU trung tâm dữ liệu với hai mẫu card phổ thông.

<!--en:03b7cff0-->
:Bốn dòng GPU được triển khai rộng rãi. Thông lượng Tensor Core đặc có tích lũy fp32 tại xung nhịp tăng cường, tính bằng TFLOP/s (TF). Các mục fp8 và fp4 của hai mẫu card phổ thông là giá trị danh định: fp8 bằng hai lần tốc độ bf16, còn mục fp4 của RTX 5090 lấy theo con số công bố của nhà sản xuất chứ không phải kết quả đo. Các liên kết được tính theo một chiều.

<!--en:e2ddb403-->
| | H100 SXM | B200 | RTX 4090 (máy này) | RTX 5090 |

<!--en:5048ecd2-->
| bộ nhớ $C$ | 80 GB HBM3 | 180 GB HBM3e | 24 GB GDDR6X | 32 GB GDDR7 |

<!--en:cc557107-->
| băng thông bộ nhớ $\beta$ | 3.35 TB/s | 8 TB/s | 1.0 TB/s | 1.8 TB/s |

<!--en:1551fc5e-->
| bf16 | 989 TF | 2250 TF | 165 TF | 210 TF |

<!--en:943efba4-->
| fp8 | 1979 TF | 4500 TF | 330 TF | 419 TF |

<!--en:a2858d50-->
| fp4 | — | 9000 TF | — | 1676 TF |

<!--en:b34b5278-->
| điểm gờ (bf16) | 295 FLOP/B | 281 FLOP/B | 164 FLOP/B | 117 FLOP/B |

<!--en:a65c09fa-->
| liên kết tới các GPU khác | NVLink 4, 450 GB/s | NVLink 5, 900 GB/s | PCIe 4.0 ×16 qua máy chủ, $\le 32$ GB/s | PCIe 5.0 ×16 qua máy chủ, $\le 64$ GB/s |

<!--en:4d30628a-->
| công suất | 700 W | 1000 W | 450 W | 575 W |

<!--en:9c5cd8ef-->
## Đường truyền dữ liệu bên ngoài GPU

<!--en:f4e34623-->
### Máy chủ

<!--en:766b1cca-->
Trong khi GPU gánh vác phần số học, CPU của máy chủ vẫn đảm nhiệm ba tác vụ có thể làm nghẽn quá trình huấn luyện: điều phối các kernel (tốn $h$ cho mỗi lời gọi), vận hành đường ống nạp và tiền xử lý dữ liệu, và trung chuyển các lượt truyền từ máy chủ sang thiết bị qua bus PCIe.

<!--en:8d1e251e-->
*Bộ máy sao chép* DMA của GPU chỉ có thể truyền dữ liệu qua PCIe song song đồng thời với quá trình tính toán của các SM khi nguồn dữ liệu nằm trong vùng nhớ máy chủ đã khóa trang (pinned). Các lượt truyền từ bộ nhớ *phân trang* (pageable) thông thường buộc phải được CPU chép tạm sang một vùng đệm trung chuyển đã ghim ở bên trong trước. Chúng ta hãy so sánh tốc độ truyền từ bộ nhớ phân trang và bộ nhớ ghim trên một mảng nặng 256 MiB.

<!--en:d65690a3-->
Lượt truyền từ bộ nhớ ghim đạt ~23 GB/s – bằng khoảng ba phần tư trần lý thuyết 32 GB/s của PCIe 4.0 ×16 và chậm hơn $40\times$ so với bộ nhớ GPU – trong khi lượt truyền từ bộ nhớ phân trang chậm hơn nữa do tốn thêm một lần sao chép trong bộ nhớ máy chủ. Những tập dữ liệu nằm vừa trong bộ nhớ GPU nên được giữ cố định ngay trên thiết bị; còn các minibatch truyền liên tục từ máy chủ lên nên dùng bộ nhớ máy chủ đã ghim kết hợp chồng lấp với tính toán.

<!--en:db32fa18-->
Một `DataLoader` đặt `pin_memory=True` sẽ chuẩn bị sẵn các minibatch của nó trong vùng nhớ ghim.

<!--en:b46f1c32-->
Các mảng được đặt với kiểu vùng nhớ `'pinned_host'` cư trú trong bộ nhớ ghim.

<!--en:22a7fd3a-->
### Liên kết giữa các GPU

<!--en:369927ea-->
Các GPU trung tâm dữ liệu giao tiếp qua mạng kết nối NVLink chuyên dụng (450 GB/s mỗi chiều trên H100, 900 GB/s trên B200). Dòng card phổ thông RTX 4090 không có cả NVLink lẫn quyền truy cập ngang hàng (P2P) qua PCIe: như :numref:`fig_pcie_topology` cho thấy, mọi byte trao đổi giữa các GPU trên trạm làm việc bốn GPU của ta đều phải đi ngược lên một nhánh PCIe 4.0, xuyên qua DRAM máy chủ rồi đi xuống nhánh kia, đóng trần tốc độ truyền GPU-tới-GPU ở mức sao chép ghim ~23 GB/s (chậm hơn $40\times$ so với NVLink 5).

<!--en:6391251c-->
![Hệ thống máy thử nghiệm theo báo cáo từ `nvidia-smi topo`: bốn chiếc RTX 4090 xếp thành từng cặp phía sau hai cầu nối máy chủ PCIe, không có truy cập ngang hàng và cũng không có NVLink. Đường tô nổi bật là lộ trình của mọi byte đi từ một GPU sang một GPU khác.](../img/mdl-perf-pcie-topology.svg)

<!--en:878b1873-->
Đối với mô hình GPT 1B tham số ($S = 4$ GB gradient ở fp32), chỉ riêng việc di chuyển bộ gradient một lần ở tốc độ 23 GB/s đã mất ít nhất 0.17 s trên trạm làm việc của ta so với mức < 5 ms qua NVLink 5 – chiếm hơn một nửa tổng thời gian tính toán 0.3 s của một bước 8192 token chạy ở thông lượng bf16 đỉnh.

<!--en:9c20bb79-->
## Tải công việc trên mô hình roofline

<!--en:9eaa867a-->
Suy luận mô hình ngôn ngữ trải qua hai chế độ vận hành rõ rệt (:numref:`subsec_kv-cache-prefill-decode`). Giai đoạn *prefill* xử lý song song một prompt dài $n$ token, đạt cường độ $I \approx n$ (tối đa tới độ rộng tầng) và chạy trên trần tính toán. Giai đoạn *giải mã* (decode) sinh từng token một ở mỗi bước, phải đọc toàn bộ $2N$ byte trọng số bf16 cộng thêm bộ nhớ đệm KV nên chỉ đạt cường độ $I \approx 1$ FLOP/byte.

<!--en:cda2d309-->
### Giải mã đơn luồng và giải mã theo batch

<!--en:a6d22476-->
Vì giải mã đơn luồng bị giới hạn bởi băng thông nên tốc độ sinh token của nó bị chặn trên bởi

<!--en:c819778b-->
Khi bộ trọng số của mô hình lấp đầy dung lượng bộ nhớ $C$ của một chiếc card, tốc độ giải mã đơn luồng tối đa chính là nghịch đảo của *thời gian quét trọn bộ nhớ* $C/\beta$: khoảng thời gian cần thiết để đọc qua mọi byte trong DRAM của GPU đúng một lần. Trên cả bốn dòng GPU trong :numref:`tab_gpu_specs`, dung lượng và băng thông chênh nhau tới $7\text{--}8\times$, thế nhưng tỷ số $C/\beta$ lại luôn nằm sát mức **20 ms** (24 ms trên H100 và RTX 4090, 22.5 ms trên B200, 18 ms trên RTX 5090). Do đó bất kỳ mô hình đặc nào lấp đầy bộ nhớ GPU của nó cũng đều giải mã một luồng đơn ở tốc độ xấp xỉ 40–55 token/s, cho dù chạy trên card phổ thông hay trên GPU trung tâm dữ liệu đầu bảng. Cận này giả định rằng mỗi token đều đọc mọi trọng số. Một mô hình hỗn hợp chuyên gia (:numref:`sec_moe`) chỉ đọc những chuyên gia được bộ định tuyến chọn cho từng token, nên có tốc độ giải mã nhanh hơn mức mà $C/\beta$ gợi ý.

<!--en:7695a731-->
Gom nhóm $B$ chuỗi chạy đồng thời vào một batch giúp khấu hao mỗi lượt đọc trọng số qua $B$ token, nâng cường độ số học theo trọng số lên $I \approx B$ FLOP/byte cho tới khi $B$ chạm điểm gờ (như đã đo trong :numref:`subsec_perf-roofline-test`), dù mỗi chuỗi vẫn phải tự đọc bộ nhớ đệm KV riêng của mình (:numref:`subsec_kv-cache-batching`).

<!--en:0d18d98a-->
### Quy tắc ước lượng nhanh

<!--en:6ddc5a12-->
:numref:`tab_rules_of_thumb` tóm tắt các hằng số phần cứng then chốt được sử dụng xuyên suốt phần còn lại của chương này.

<!--en:a97066dd-->
:Các quy tắc ước lượng nhanh: độ lớn đặc trưng trên những dòng GPU phổ biến của :numref:`tab_gpu_specs` (các linh kiện trung tâm dữ liệu mới nhất còn vượt lên trên cận trên), giá trị cụ thể trên máy thử nghiệm (bốn chiếc RTX 4090 không có truy cập ngang hàng), cùng ý nghĩa thực tiễn của từng đại lượng.

<!--en:4c142f60-->
| đại lượng | độ lớn điển hình | máy thử nghiệm | vì sao quan trọng |

<!--en:4194e0ec-->
| thời gian máy chủ mỗi lời gọi, $h$ | 10 µs đến 0.1 ms | 13–100 µs (:numref:`sec_perf_model`) | các phép toán nhỏ không thể giữ cho GPU luôn bận |

<!--en:b7ce8508-->
| tốc độ đỉnh bf16, $P$ | 0.17–2.3 PFLOP/s | 165 TFLOP/s | giới hạn tốc độ của các phép nhân ma trận lớn |

<!--en:6548fdf7-->
| băng thông bộ nhớ GPU, $\beta$ | 1–8 TB/s | ~0.9 TB/s (danh định 1.0) | giới hạn tốc độ của phép toán theo từng phần tử và giải mã |

<!--en:9b4c845f-->
| điểm gờ, $P/\beta$ | 120–300 FLOP/byte | 164 FLOP/byte | nằm dưới ngưỡng này thì băng thông bộ nhớ quyết định thời gian |

<!--en:6f1cf57e-->
| thời gian quét bộ nhớ, $C/\beta$ | ~20 ms | 24 ms | mô hình đặc lớn nhất nhét vừa card giải mã 1 luồng ở ~40–55 tok/s |

<!--en:e5f16b92-->
| máy chủ sang thiết bị, vùng nhớ ghim | 32–64 GB/s (PCIe 4/5) | ~23 GB/s | nên giữ dữ liệu huấn luyện trên thiết bị hoặc trong bộ nhớ ghim |

<!--en:98d11524-->
| GPU sang GPU | 450–900 GB/s (NVLink) | $\le 23$ GB/s qua máy chủ (:numref:`sec_multi_gpu`) | ấn định thời gian của mọi đợt trao đổi gradient |

<!--en:f1c3dc0f-->
| số byte mỗi tham số (Adam) | 16 (fp32), 18 (hỗn hợp) | 16–18 | quyết định kích thước mô hình nào nằm vừa bộ nhớ (:numref:`sec_memory_precision`) |

<!--en:a653e3ca-->
| số byte mỗi token khi giải mã | $2N$ + bộ nhớ đệm KV (bf16) | | số token/s $\lesssim \beta / \textrm{bytes per token}$ |

<!--en:30ac03ff-->
## Tóm tắt

<!--en:b1f04222-->
Băng thông bằng số lượng dây dẫn nhân với tốc độ truyền trên mỗi dây. Vì các dây dẫn đi ra khỏi đế bán dẫn dọc theo chu vi trong khi các khối số học lấp đầy diện tích bề mặt – đồng thời việc di chuyển dữ liệu ra ngoài chip tiêu tốn năng lượng gấp hàng trăm lần so với phép tính số học – nên điểm gờ $P/\beta$ nằm ở mức hàng trăm FLOP/byte và không ngừng tăng qua các thế hệ phần cứng. Bộ nhớ truyền dữ liệu theo từng sector 32 byte từ các hàng DRAM đang mở, do đó các lượt đọc ngẫu nhiên hạt mịn chỉ đạt một phần nhỏ của $\beta$, và muốn làm bão hòa $\beta$ cần duy trì $\beta \times \textrm{latency}$ byte lưu chuyển đồng thời trên các warp. Các định dạng số hẹp hơn giúp giảm một nửa lưu lượng bộ nhớ và thường nhân đôi đỉnh tính toán $P$. Cuối cùng, tốc độ giải mã đơn luồng bị chặn bởi $\beta / (2N + \textrm{KV bytes})$, và vì thời gian quét trọn bộ nhớ $C/\beta$ đều xấp xỉ ~20 ms trên khắp các dòng GPU hiện đại, nên mô hình đặc lớn nhất nằm vừa trên bất kỳ chiếc card nào cũng giải mã một luồng đơn ở tốc độ ~40–55 token/s.

<!--en:2294243a-->
## Bài tập

<!--en:2c201d4b-->
1. [code] **Đo đạc độ trễ và băng thông.** ● Mô hình truyền theo khối $t(n) = \alpha + n/\beta$ với $n_{1/2} = \alpha\beta$ (:numref:`subsec_hw-bytes`) mô tả một lời gọi đồng bộ đơn lẻ.
    1. Hãy dự đoán $n_{1/2}$ cho phép nhân theo từng phần tử `x * 1.5` trong :numref:`subsec_perf-regimes`, lấy $\alpha = h$ và $\beta$ từ các số đo của bạn ở :numref:`sec_perf_model`.
    1. Hãy bấm giờ `x * 1.5` cho các kích thước tensor từ 1 MB đến 2 GB, vẽ đồ thị băng thông đạt được theo kích thước trên hệ trục log–log, rồi liên hệ các vùng chuyển tiếp chế độ với :numref:`fig_latency_ladder` cùng dung lượng bộ nhớ đệm L2 trên đế chip trong :numref:`fig_memory_hierarchy`.
    1. Hãy lặp lại phép đo truyền từ máy chủ sang thiết bị của :numref:`subsec_hw-cpu` cho các kích thước truyền từ 4 KB đến 256 MB, rồi khớp giá trị $\alpha$ và băng thông tiệm cận.

<!--en:a983328c-->
2. **Dây dẫn và tốc độ truyền.** :numref:`subsec_hw-bytes` biểu diễn băng thông bằng số lượng dây dẫn nhân với tốc độ truyền trên mỗi dây.
    1. Một thanh RAM DDR5-6400 DIMM có 64 dây dữ liệu chạy ở tốc độ 6.4 Gb/s mỗi dây. Một chồng HBM3e có 1024 dây dữ liệu, và một GPU B200 mang tám chồng như vậy. Hãy tính băng thông của một thanh DIMM, số thanh DIMM cần thiết cho một đế cắm CPU đạt 0.5 TB/s, và tốc độ dữ liệu trên mỗi dây suy ra từ mức băng thông 8 TB/s của B200 trong :numref:`tab_gpu_specs`. Nhân tố nào giải thích khoảng cách giữa đế cắm CPU và B200?
    1. Mỗi đế trong hai đế của B200 nằm cạnh bốn trong số tám chồng HBM. Nếu các SM trên mỗi đế đọc cả hai nửa bộ nhớ với tần suất ngang nhau ở tổng băng thông kết hợp 8 TB/s, cầu nối ngay trên vỏ đóng gói phải tải mức băng thông bao nhiêu theo mỗi chiều?

<!--en:5079d506-->
3. **Đường ống đầu vào bị đói dữ liệu.** Giả sử phần tính toán GPU của một tác vụ huấn luyện có thể xử lý 2 GB/s ảnh đã giải mã. Mỗi worker trên CPU chạy tuần tự hai chặng: đọc ảnh JPEG nén từ ổ NVMe ở tốc độ 1 GB/s (tính theo dữ liệu nén) và giải mã chúng trên một nhân CPU ở tốc độ 0.3 GB/s (tính theo đầu ra đã giải mã, ứng với tỷ lệ nở dung lượng $8\times$). Sau đó vòng lặp huấn luyện sao chép đồng bộ từng batch đã giải mã từ bộ nhớ máy chủ phân trang sang GPU ở tốc độ 12 GB/s trước khi tính toán.
    1. Một worker cung cấp các batch ở tốc độ bao nhiêu (tính bằng số byte đã giải mã trên giây), và chặng nào là nút thắt giới hạn?
    1. Cần bao nhiêu tiến trình worker chạy song song để cấp đủ dữ liệu cho GPU?
    1. Thao tác sao chép đồng bộ từ bộ nhớ phân trang làm kéo dài mỗi bước thêm bao nhiêu phần, và việc chuyển sang sao chép bất đồng bộ từ bộ nhớ ghim ở tốc độ 24 GB/s làm thay đổi con số này như thế nào?

<!--en:22ca7d18-->
4. **Điểm gờ của một đường liên kết.** Điểm gờ $P/\beta$ áp dụng được cho bất kỳ đường truyền dữ liệu nào có băng thông $\beta$, đếm số FLOP mà thiết bị có thể thực thi trong lúc một byte đi qua đường truyền đó.
    1. Hãy tính $P/\beta$ ở bf16 cho một chiếc RTX 4090 đối với DRAM của chính nó và đối với đường truyền GPU-sang-GPU trung chuyển qua máy chủ ở tốc độ 23 GB/s, đồng thời tính cho một chiếc B200 đối với HBM của nó và đối với một chiều của NVLink 5 (900 GB/s).
    1. Trong huấn luyện song song dữ liệu (:numref:`sec_multi_gpu`), mỗi GPU giữ một mô hình gồm $N$ tham số, xử lý $T$ token mỗi bước với chi phí ~$6N$ FLOP trên mỗi token, rồi cộng gộp gradient bf16 qua một phép allreduce gửi đi ~$4N$ byte trên mỗi GPU. Khi không chồng lấp truyền thông, hãy chứng minh rằng truyền thông không tốn nhiều thời gian hơn tính toán khi và chỉ khi $T$ vượt quá một ngưỡng tỷ lệ thuận với điểm gờ của đường liên kết và độc lập với $N$.
    1. Hãy tính ngưỡng số lượng token này cho NVLink 5, cho tốc độ sao chép ghim 23 GB/s, và cho mức tốc độ thực đạt 2.4 GB/s của NCCL trung chuyển qua máy chủ mặc định trên máy trạm thử nghiệm (:numref:`sec_multi_gpu_concise`).

<!--en:de47107f-->
5. **Giải mã bị giới hạn bởi khởi chạy kernel.** Trong giải mã đơn luồng ở chế độ tức thì, CPU lần lượt khởi chạy mọi kernel của mọi khối trong lúc GPU đọc trọng số của khối đó. Giả sử mỗi khối trong $L$ khối có độ rộng $d$ nắm giữ $12d^2$ trọng số bf16 và khởi chạy $K = 12$ kernel cho mỗi token với chi phí thời gian máy chủ $h = 8$ µs cho mỗi kernel.
    1. Hãy chứng minh rằng việc thời gian khởi chạy từ máy chủ hay thời gian đọc trọng số trở thành nút thắt giới hạn là độc lập với $L$, đồng thời tìm độ rộng giao cắt $d^*$ trên RTX 4090 và trên B200.
    1. Hãy tính giá trị của cả hai cận cho mô hình GPT-2 bản nhỏ ($d = 768$, $L = 12$) trên RTX 4090. Cận nào đang giữ vai trò giới hạn?
    1. Sự dịch chuyển của $d^*$ khi đi từ RTX 4090 sang B200 hàm ý điều gì về tầm quan trọng của kỹ thuật thu giữ và phát lại đồ thị CUDA (:numref:`sec_compilation`) trên các dòng GPU nhanh hơn?

<!--en:da2d37bc-->
6. [code] **Phép gom xáo trộn theo khối.** ● Hãy lặp lại bài đo chuẩn phép gom dữ liệu trong :numref:`subsec_hw-bytes`, nhưng hoán vị các khối liền kề gồm $k$ phần tử với $k \in \{1, 2, 4, \ldots, 1024\}$ thay vì hoán vị từng phần tử riêng lẻ. Hãy vẽ đồ thị băng thông đạt được theo kích thước khối tính bằng byte, rồi so sánh kích thước giao cắt với kích thước sector 32 byte và quy mô cỡ kilobyte của một hàng DRAM.

<!--en:eed363c8-->
7. **Che giấu độ trễ.** ● Hãy vận dụng định luật Little (:numref:`subsec_hw-gpu`) vào bài toán che giấu độ trễ bộ nhớ:
    1. Hãy tính lượng byte đang lưu chuyển cần thiết để làm bão hòa băng thông HBM 8 TB/s của B200 ở độ trễ 250 ns, và so sánh với con số 250 KB của RTX 4090. Băng thông tăng khoảng ~$2\times$ sau mỗi thế hệ trong khi độ trễ DRAM gần như không đổi hàm ý điều gì đối với mức độ song song mà các kernel phải phơi bày?
    1. Trong thao tác lần theo chuỗi con trỏ, địa chỉ của mỗi lệnh nạp phụ thuộc vào kết quả của lệnh nạp ngay trước đó, nên mỗi chuỗi chỉ cho phép duy nhất một yêu cầu đang lưu chuyển tại một thời điểm. Trên một CPU có độ trễ DDR5 bằng 90 ns và dòng bộ nhớ đệm dài 64 byte, hãy tính băng thông của một chuỗi đơn lẻ và số lượng chuỗi độc lập cần thiết để làm bão hòa một đế cắm CPU có băng thông 0.5 TB/s.

<!--en:8886704a-->
[Thảo luận](https://d2l.discourse.group/t/36788)

<!--en:4eea747b-->
Giải phẫu phần cứng: CPU, GPU, Tensor Core và phân cấp bộ nhớ<br>**phân cấp bộ nhớ · số dây dẫn và đường bờ · truy cập theo sector · SM và Tensor Core · PCIe và NVLink · thời gian quét bộ nhớ khi giải mã**

<!--en:9faf768d-->
::: {.slide title="Vì sao GPU 165-TFLOP/s chỉ giải mã được 450 token/s"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:e9ec4f16-->
- **Thời gian số học ($12\,\mu\text{s}$):** Thực thi $2N = 2 \times 10^9\text{ FLOPs}$ mỗi token trên mạng GPT 1B chỉ mất $12\,\mu\text{s}$ ở tốc độ $165\text{ TFLOP/s}$.

<!--en:8349ac13-->
- **Thời gian truyền bộ nhớ ($2.2\text{ ms}$):** Luân chuyển toàn bộ $2\text{ GB}$ trọng số `bf16` từ GDDR6X ở tốc độ $0.9\text{ TB/s}$ mất $2.2\text{ ms}$ – **lâu hơn gần $200\times$**.

<!--en:646fa542-->
- **Trần thông lượng ($\sim 450\text{ tok/s}$):** Giải mã đơn luồng bỏ mặc các Tensor Core nhàn rỗi hơn $99\%$ thời gian.

<!--en:ceff8f2d-->
::: {.slide title="Hệ thống phân cấp bộ nhớ: đánh đổi dung lượng lấy băng thông"}

<!--en:9a868bb7-->
[Phân cấp bộ nhớ]{.kicker}

<!--en:ac361101-->
- **Thanh ghi và SRAM trên đế ($L_1$/chia sẻ, $L_2$):** Chứa $\sim 0.1\text{ GB}$ cách các khối ALU chỉ vài mili-mét và cung cấp băng thông hàng chục $\text{TB/s}$.

<!--en:7c70234a-->
- **DRAM ngoài đế của GPU (GDDR6X / HBM3e) và xa hơn:** Dung lượng tăng lên hàng bậc độ lớn ($24\text{--}180\text{ GB}$ DRAM $\to$ hàng trăm $\text{GB}$ RAM máy chủ $\to$ hàng $\text{TB}$ NVMe), trong khi băng thông sụt giảm hàng bậc độ lớn qua mỗi ranh giới.

<!--en:8acc2b43-->
::: {.slide title="Băng thông bằng số dây dẫn nhân tốc độ bit trên mỗi dây"}

<!--en:4b6b3fdf-->
[Băng thông vật lý]{.kicker}

<!--en:2597bfe4-->
- **Định luật dây dẫn:** $\text{BW} = N_{\text{wires}} \times r_{\text{wire}}$ (số lượng dây dẫn dữ liệu nhân với tốc độ bit trên mỗi dây).

<!--en:64fb383f-->
- **GDDR6X của RTX 4090 so với PCIe 4.0 $\times 16$:** Bộ nhớ dùng $384\text{ wires} \times 21\text{ Gb/s} \approx 1.0\text{ TB/s}$; PCIe dùng $16\text{ lanes} \times 16\text{ Gb/s} = 32\text{ GB/s}$ mỗi chiều – tốc độ mỗi dây tương đương, nhưng **ít hơn $24\times$ số dây**.

<!--en:7b5ca0d2-->
- **Khoảng cách quyết định số dây:** Mỗi bước lùi xa đế bán dẫn (đế trung gian HBM $\to$ mạch in PCB $\to$ khe cắm/cáp PCIe) làm giảm mật độ dây dẫn và băng thông đi khoảng $10\times$.

<!--en:1db0205f-->
::: {.slide title="Thang độ trễ: từ chu kỳ thanh ghi tới Python"}

<!--en:e0e9d590-->
[Độ trễ truy cập]{.kicker}

<!--en:669a3c23-->
- **Băng thông so với độ trễ:** Băng thông chi phối dòng chảy ổn định; độ trễ $\alpha$ là khoảng chờ trước khi byte đầu tiên tới đích.

<!--en:e33038c7-->
- **Trên chip so với ngoài chip:** Đọc thanh ghi/SRAM mất vài nano-giây ($10\text{--}30\text{ ns}$); đọc DRAM ngoài chip của GPU mất $\sim 250\text{ ns}$.

<!--en:211bd83a-->
- **Điều phối từ Python ($10\text{--}100\,\mu\text{s}$):** Khởi chạy một phép toán tức thì từ Python mất thời gian dài gấp $40\text{--}400\times$ một lượt đọc DRAM – đủ lâu để RTX 4090 truyền xong $10\text{ MB}$ dữ liệu.

<!--en:1236efd3-->
::: {.slide title="Truyền tuần tự so với đọc ngẫu nhiên các sector 32 byte"}

<!--en:861ebe13-->
[Khuôn mẫu truy cập]{.kicker}

<!--en:5fbe5e09-->
DRAM của GPU chỉ đạt băng thông danh định $\beta$ trên các địa chỉ tuần tự được gom gộp. Dưới đây, ta gom một mảng `float32` nặng $1\text{ GiB}$ `x[idx]` bằng hoán vị đồng nhất so với hoán vị ngẫu nhiên:

<!--en:12e94181-->
**Vì sao phép gom ngẫu nhiên mất $8\text{--}10\times$ tốc độ:** Giao dịch bộ nhớ luôn nạp nguyên **sector 32 byte** (lãng phí $28$ trên $32\text{ B}$ ở mỗi lượt đọc ngẫu nhiên 4 byte), đồng thời các địa chỉ ngẫu nhiên liên tục trượt khỏi **các hàng DRAM cỡ kilobyte** đang mở cũng như bộ nhớ đệm dịch địa chỉ.

<!--en:3253bb5b-->
::: {.slide title="Truyền theo khối và kích thước nửa băng thông n_1/2"}

<!--en:a9e4506f-->
[Mô hình truyền Hockney]{.kicker}

<!--en:4d6b3c77-->
- **Kích thước nửa hiệu năng ($n_{1/2} = \alpha\beta$):** Kích thước tải trọng mà tại đó thời gian truyền $n/\beta$ bằng đúng độ trễ khởi động $\alpha$, đạt $\frac{1}{2}\beta$.

<!--en:4d490071-->
- **Xáo trộn dữ liệu trên ổ NVMe ($\alpha \approx 70\,\mu\text{s}$, $\beta = 14\text{ GB/s}$):** $n_{1/2} \approx \mathbf{1\text{ MB}}$; các lượt đọc ngẫu nhiên $4\text{ KB}$ làm lãng phí $>99\%$ băng thông ổ đĩa, nên tập dữ liệu phải được lưu theo từng mảnh cỡ megabyte.

<!--en:2ca8ab27-->
::: {.slide title="Nút thắt đường bờ: tính toán là diện tích, vào/ra là cạnh viền"}

<!--en:88086dce-->
[Hình học silicon]{.kicker}

<!--en:b226c581-->
- **Quy luật mở rộng diện tích so với chu vi:** Các bóng bán dẫn logic lấp đầy phần ruột đế chip ($O(L^2)$), trong khi chân đệm vào/ra ngoài chip xếp dọc theo chu vi hay *đường bờ* của đế ($O(L)$).

<!--en:92b35be2-->
- **HBM trên đế trung gian silicon:** Xếp chồng các đế DRAM theo chiều dọc sát cạnh GPU qua hàng nghìn sợi dây đế trung gian cỡ micromet mang lại cho B200 băng thông $8\text{ TB/s}$ (so với $\sim 0.5\text{ TB/s}$ của các kênh DDR5 trên CPU).

<!--en:627a28cc-->
- **Đóng gói đa đế chip:** Ghép hai đế chạm giới hạn mặt nạ quang khắc (mỗi đế $\sim 858\text{ mm}^2$) giúp nhân đôi đường bờ để bố trí vừa tám chồng HBM.

<!--en:50e9371a-->
::: {.slide title="Mở rộng qua các thế hệ: tính toán tăng vượt tốc độ băng thông"}

<!--en:da7e4482-->
[Xu hướng phần cứng]{.kicker}

<!--en:afe26494-->
- **Tốc độ mở rộng lệch pha (2017–2024):** Qua chuỗi V100 $\to$ A100 $\to$ H100 $\to$ B200, đỉnh Tensor Core 16-bit $P$ tăng $18\times$ trong khi băng thông HBM $\beta$ chỉ tăng $8.9\times$.

<!--en:770f9622-->
- **Điểm gờ tăng gấp đôi ($I^* = P/\beta$):** Cường độ ngưỡng để bão hòa năng lực tính toán đã tăng từ $139\text{ FLOP/B}$ (V100) lên $281\text{--}295\text{ FLOP/B}$ (B200/H100).

<!--en:7ade6fe2-->
- **Hệ quả hệ thống:** Một phép toán ở cường độ $I = 200\text{ FLOP/B}$ từng bị giới hạn bởi tính toán trên V100 nay lại **bị giới hạn bởi băng thông** trên H100 và B200.

<!--en:575c0de0-->
::: {.slide title="Chi phí năng lượng của việc di chuyển byte so với tính toán số học"}

<!--en:b01d7338-->
[Công suất và năng lượng]{.kicker}

<!--en:1149fd5a-->
- **Bộ nhớ ngoài chip thống trị mức tiêu thụ điện:** Trên tiến trình CMOS $45\text{ nm}$ (Horowitz, 2014), một phép nhân `fp32` tốn $3.7\text{ pJ}$, trong khi đọc $64\text{ bits}$ từ DRAM ngoài chip tốn $1.3\text{--}2.6\text{ nJ}$ – ngang với khoảng **500 phép nhân `fp32`**.

<!--en:12144c91-->
- **SRAM trên chip rẻ hơn $20\text{--}100\times$** ($10\text{--}100\text{ pJ}$).

<!--en:344e9dd4-->
- **Công suất kìm hãm băng thông:** Mọi kỹ thuật tiết kiệm lưu lượng bộ nhớ (hợp nhất toán tử, thu hẹp định dạng số, chia ô lát trên chip) đều tiết kiệm số watt vì đúng cùng nguyên nhân vật lý mà chúng tiết kiệm từng mili-giây.

<!--en:b2e6fbc2-->
::: {.slide title="Bộ đa xử lý luồng và cơ chế che giấu độ trễ"}

<!--en:58dec86e-->
[Mô hình thực thi GPU]{.kicker}

<!--en:afaf00b8-->
- **Chuyển ngữ cảnh warp không tốn chi phí:** Mỗi SM trong số $128$ SM thực thi các luồng theo nhóm 32 luồng gọi là **warp**, chuyển đổi tức thì giữa các warp thường trú ở mỗi chu kỳ xung nhịp bất cứ khi nào một warp dừng chờ lượt nạp DRAM dài $250\text{ ns}$.

<!--en:36818245-->
- **Mức sàn lấp đầy theo định luật Little:** Duy trì băng thông $1.0\text{ TB/s}$ đòi hỏi $\ge 250\text{ KB}$ dữ liệu đang bay trên đường truyền ($\sim 16$ warp hoạt động trên mỗi SM cùng phát lệnh nạp 4 byte); các lưới luồng quá nhỏ không thể che giấu nổi độ trễ DRAM.

<!--en:6096c028-->
::: {.slide title="Suy ra số FLOP/s đỉnh từ số SM, xung nhịp và Tensor Core"}

<!--en:f9421e0b-->
[Tensor Core]{.kicker}

<!--en:2697ce8b-->
- **Bộ nhân ô lát mạch đập:** Tensor Core khấu hao chi phí nạp lệnh và truy cập thanh ghi trên toàn bộ ô lát ma trận chỉ trong một lệnh duy nhất với tích lũy ở `fp32`.

<!--en:3b6e2834-->
- **Tăng thông lượng theo độ chính xác:** `tf32` đạt $82.6\text{ TFLOP/s}$ ($1\times$), `bf16`/`fp16` nhân đôi lên $165.2\text{ TFLOP/s}$ ($2\times$), và `fp8` tăng gấp bốn lên $330.4\text{ TFLOP/s}$ ($4\times$).

<!--en:cd2f677f-->
::: {.slide title="Định dạng dấu phẩy động: dải số mũ và độ chính xác"}

<!--en:024af3ca-->
[Định dạng số]{.kicker}

<!--en:c8e7c385-->
- **Vì sao `bfloat16` thay thế `float16` trong huấn luyện:** `fp32`, `tf32` và `bf16` đều dùng chung **số mũ 8-bit** (dải động $\sim 10^{\pm 38}$), nên `bf16` không cần co giãn mất mát.

<!--en:48dc42ec-->
- **Lợi ích kép trên mô hình roofline:** Mỗi bậc giảm độ rộng bit (ngoại trừ `tf32` vốn vẫn lưu dưới dạng `fp32` 32-bit trong DRAM) vừa **cắt giảm một nửa số byte bộ nhớ di chuyển** vừa **nhân đôi đỉnh $P$ của Tensor Core**. Các định dạng dưới 8-bit (`fp8`, `fp4`) đòi hỏi vi co giãn theo từng tensor hoặc từng khối (16–32 phần tử).

<!--en:37ffb105-->
::: {.slide title="Thông số GPU trung tâm dữ liệu so với GPU phổ thông"}

<!--en:4c4e1fe3-->
[So sánh bộ tăng tốc]{.kicker}

<!--en:233e6669-->
Đối chiếu hai dòng GPU trung tâm dữ liệu đầu bảng với hai mẫu card phổ thông làm rõ những chỗ dòng card phổ thông đánh đổi dung lượng, băng thông và liên kết đa GPU:

<!--en:6fbf18ae-->
| Thông số kỹ thuật | H100 SXM | B200 | RTX 4090 (máy này) | RTX 5090 |

<!--en:698f600d-->
| **Dung lượng bộ nhớ ($C$)** | $80\text{ GB HBM3}$ | $180\text{ GB HBM3e}$ | $24\text{ GB GDDR6X}$ | $32\text{ GB GDDR7}$ |

<!--en:95c2cfb4-->
| **Băng thông bộ nhớ ($\beta$)** | $3.35\text{ TB/s}$ | $8.0\text{ TB/s}$ | $1.01\text{ TB/s}$ | $1.79\text{ TB/s}$ |

<!--en:ae6ba066-->
| **Tensor Core `bfloat16` ($P$)** | $989\text{ TFLOP/s}$ | $2{,}250\text{ TFLOP/s}$ | $165.2\text{ TFLOP/s}$ | $209.5\text{ TFLOP/s}$ |

<!--en:b06ec2af-->
| **Tensor Core `fp8` / `fp4`** | $1{,}979$ / — | $4{,}500$ / $9{,}000$ | $330.4$ / — | $419$ / $1{,}676$ |

<!--en:3e9fbb60-->
| **Điểm gờ ($I^*$, `bf16`)** | $295\text{ FLOP/B}$ | $281\text{ FLOP/B}$ | $164\text{ FLOP/B}$ | $117\text{ FLOP/B}$ |

<!--en:47d2578c-->
| **Liên kết giữa các GPU (1 chiều)** | NVLink 4 ($450\text{ GB/s}$) | NVLink 5 ($900\text{ GB/s}$) | PCIe 4.0 ($\le 32\text{ GB/s}$) | PCIe 5.0 ($\le 64\text{ GB/s}$) |

<!--en:4b9de433-->
::: {.slide title="Truyền từ máy chủ sang thiết bị: bộ nhớ phân trang so với bộ nhớ ghim"}

<!--en:59dc1eb4-->
[Đường dữ liệu máy chủ]{.kicker}

<!--en:7fe7216f-->
Các bộ máy sao chép DMA của GPU chỉ có thể luân chuyển các minibatch qua PCIe đồng thời với quá trình thực thi của SM nếu vùng đệm nguồn nằm trong RAM máy chủ đã khóa trang (**bộ nhớ ghim**):

<!--en:98d38aee-->
- **Vì sao bộ nhớ phân trang chậm hơn:** Hệ điều hành có thể hoán đổi các trang nhớ thường bất cứ lúc nào, buộc trình điều khiển phải dùng CPU chép các mảng phân trang sang một vùng đệm ghim trung chuyển riêng trước khi DMA bắt đầu.

<!--en:fdbf2ad1-->
- **Quy tắc hệ thống:** Giữ các tập dữ liệu nhỏ thường trú ngay trong DRAM của GPU; với tập dữ liệu phải nạp luồng liên tục, hãy cấp phát các batch trên máy chủ trong bộ nhớ ghim (`pin_memory=True` / `'pinned_host'`) và sao chép bất đồng bộ (`non_blocking=True`).

<!--en:017b8b3c-->
::: {.slide title="Liên kết giữa các GPU: mạng NVLink so với PCIe trung chuyển qua máy chủ"}

<!--en:6827c9e1-->
[Cấu trúc liên kết đa GPU]{.kicker}

<!--en:f0aa8e1a-->
- **Không có NVLink hay truy cập ngang hàng PCIe (P2P):** Như kết quả `nvidia-smi topo` chỉ ra, mọi byte trao đổi giữa các GPU trên trạm làm việc của ta phải đi lên một nhánh PCIe 4.0 $\times 16$, xuyên qua DRAM máy chủ rồi đi xuống nhánh kia ($\le 23\text{ GB/s}$, **chậm hơn gần $40\times$** so với mức $900\text{ GB/s}$ của NVLink 5).

<!--en:6c670de2-->
- **Tác động lên mô hình GPT 1B ($4\text{ GB}$ gradient `fp32`):** Riêng một lượt truyền gradient đã tốn $\ge 0.17\text{ s}$ qua PCIe trung chuyển máy chủ so với $< 5\text{ ms}$ qua NVLink 5.

<!--en:c434f3fb-->
::: {.slide title="Suy luận LLM trên mô hình roofline: prefill so với giải mã"}

<!--en:2881e5bb-->
[Phân tích tải công việc]{.kicker}

<!--en:4cb24938-->
Phục vụ suy luận mô hình ngôn ngữ tự hồi quy tách thành hai chế độ hoàn toàn khác biệt trên mô hình roofline đối với mô hình $N$ tham số lưu ở `bfloat16` ($2N$ byte):

<!--en:b668aa7a-->
- **Cận giải mã đơn luồng:** Vì sinh một token phải đọc toàn bộ $2N$ byte trọng số cộng thêm bộ nhớ đệm KV ở cường độ $I \approx 1 \ll I^*$, tốc độ sinh token bị chi phối chặt chẽ bởi băng thông bộ nhớ $\beta$:
  $$\textrm{tokens/s} \;\lesssim\; \frac{\beta}{\textrm{bytes moved per token}} \;=\; \frac{\beta}{2N + \textrm{KV bytes}}$$

<!--en:445aee07-->
- **GPT 1B trên RTX 4090 ($\beta \approx 0.9\text{ TB/s}$, $2N = 2\text{ GB}$):** Ở độ dài ngữ cảnh ngắn, $\textrm{tokens/s} \lesssim \frac{900\text{ GB/s}}{2\text{ GB}} \approx \mathbf{450\text{ tokens/s}}$.

<!--en:21c5f513-->
::: {.slide title="Thời gian quét bộ nhớ 20 ms và giải mã theo batch"}

<!--en:ffecd950-->
[Dung lượng và thời gian quét]{.kicker}

<!--en:353a2c75-->
- **Bất biến quét bộ nhớ phổ quát $\sim 20\text{ ms}$ ($C/\beta$):** Đọc trọn vẹn DRAM của một GPU một lần đều mất khoảng $18\text{--}24\text{ ms}$ trên cả RTX 4090, RTX 5090, H100 lẫn B200.

<!--en:ce62d29d-->
- **Trần 1 luồng khi lấp đầy card:** Bất kỳ mô hình nào có bộ trọng số lấp đầy dung lượng card đều giải mã một chuỗi đơn ở tốc độ $\beta/C \approx \mathbf{42\text{--}56\text{ tokens/s}}$.

<!--en:04c98d60-->
- **Giải mã theo batch ($B$ luồng):** Chia sẻ mỗi lượt đọc trọng số cho $B$ token ($I \approx B$), nhân tổng thông lượng tăng tuyến tính cho tới khi $B \approx I^*$.

<!--en:9809da66-->
::: {.slide title="Kiểm tra khái niệm: băng thông phần cứng, định dạng số và giải mã"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:394a8301-->
Hãy tính các ước lượng phần cứng sau trên RTX 4090 ($\beta_{\textrm{achieved}} \approx 0.9\text{ TB/s}$, đỉnh `bf16` $P = 165\text{ TFLOP/s}$, đỉnh `fp8` $330\text{ TFLOP/s}$, điểm gờ $I^* = 164\text{ FLOP/byte}$):

<!--en:d82f2004-->
1. Ta chuyển từ `bfloat16` sang `fp8` cho (a) một kernel theo từng phần tử có $I = 0.25\text{ FLOP/B}$ và (b) một phép nhân ma trận lớn có $I = 1{,}000\text{ FLOP/B}$. Mỗi trường hợp tăng tốc bao nhiêu lần, và vì sao không trường hợp nào đạt $4\times$?

<!--en:d62d1ae2-->
2. Một mô hình 8B tham số ở `bfloat16` ($16\text{ GB}$ trọng số, bỏ qua bộ nhớ đệm KV) chạy trên RTX 4090. Thông lượng token tối đa cho **1 luồng** ($B = 1$) và trên **64 luồng đồng thời** ($B = 64$) là bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:034b037c-->
1. **(a) Nhanh gấp $2\times$** (giới hạn băng thông: giảm một nửa số byte di chuyển); **(b) nhanh gấp $2\times$** (giới hạn tính toán: nhân đôi đỉnh $P$ của Tensor Core từ $165 \to 330\text{ TFLOP/s}$). Không trường hợp nào đạt $4\times$ bởi tại một thời điểm chỉ có duy nhất một mái giới hạn giữ vai trò chi phối.

<!--en:811a5b39-->
2. **1 luồng ($B = 1$):** Luân chuyển $16\text{ GB}$ ở tốc độ $0.9\text{ TB/s}$ mất $17.8\text{ ms/step}$ $\to$ **$\approx 56\text{ tokens/s}$**. **Batch $B = 64$:** Vẫn bị giới hạn bởi băng thông ($I \approx 64 < 164$), nên mỗi bước vẫn tốn $\sim 17.8\text{ ms}$ $\to$ tổng cộng đạt **$64 \times 56 \approx 3{,}600\text{ tokens/s}$**.

<!--en:a5e27904-->
::: {.slide title="Tóm tắt: các quy luật phần cứng và độ lớn đặc trưng"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:d1a2ffc6-->
| Nguyên lý / thông số phần cứng | Quy luật / công thức | RTX 4090 / trạm làm việc | Hệ quả hệ thống thực tiễn |

<!--en:e4f0c827-->
| **Định luật băng thông dây dẫn** | $\beta = \textrm{wires} \times \textrm{rate/wire}$ | $1.0\text{ TB/s}$ DRAM so với $23\text{ GB/s}$ PCIe | Mỗi chặng rời khỏi đế chip cắt giảm số dây và băng thông đi $\sim 10\text{--}40\times$ |

<!--en:f3d02f2e-->
| **Đường bờ và năng lượng** | Tính toán $\propto L^2$, vào/ra $\propto L$ | $1\text{ DRAM read} \approx 500\text{ FLOPs}$ | Điểm gờ ($117\text{--}295\text{ FLOP/B}$) tăng dần qua các thế hệ |

<!--en:140ff3fb-->
| **Truy cập theo sector và hàng** | $t(n) = \alpha + n/\beta$, sector 32 B | Gom ngẫu nhiên chậm hơn $\sim 10\times$ | Gộp liền kề các lượt đọc bộ nhớ; xáo trộn dữ liệu đĩa theo khối $\ge 1\text{ MB}$ |

<!--en:4d57db85-->
| **Định luật Little (SM)** | $\textrm{In-flight} = \beta \times \textrm{latency}$ | $\approx 250\text{ KB}$ ($128$ SM) | Kernel phải phơi bày đủ số warp để che giấu độ trễ DRAM $250\text{ ns}$ |

<!--en:ebf9d672-->
| **Thu hẹp độ chính xác** | $\textrm{Bytes} \div 2$, đỉnh Tensor Core $P \times 2$ | `tf32` $83\text{ TF/s} \to$ `bf16` $165\text{ TF/s}$ | Tăng tốc cả kernel giới hạn băng thông lẫn giới hạn tính toán |

<!--en:33127d6d-->
| **Giải mã và thời gian quét** | $\textrm{tok/s} \lesssim \beta / (2N + \textrm{KV})$ | $C/\beta \approx 24\text{ ms}$ ($\sim 42\text{ tok/s}$ khi đầy) | Giải mã đơn luồng bị nghẽn bộ nhớ; gom batch nâng cường độ $I \approx B$ |
