<!--en:166ede32-->
# AlexNet và biểu diễn ảnh học được

<!--en:9aae5d5b-->
Trong :numref:`sec_lenet`, LeNet đã huấn luyện đầu-cuối toàn bộ các giai đoạn của quy trình xử lý, từ các bộ lọc tích chập cho tới bộ phân loại cuối cùng, trực tiếp từ điểm ảnh thô. Thế nhưng suốt hai thập kỷ sau kết quả năm 1989 của LeCun, dòng chủ lưu trong thị giác máy tính lại tách rời bước trích xuất đặc trưng khỏi bước phân loại: các bộ mô tả thiết kế thủ công như SIFT :cite:`Lowe.2004`, SURF :cite:`Bay.Tuytelaars.Van-Gool.2006`, HOG :cite:`Dalal.Triggs.2005` và túi từ thị giác :cite:`Sivic.Zisserman.2003` ánh xạ điểm ảnh sang các vector đặc trưng cố định để đưa vào bộ phân loại tuyến tính hoặc bộ phân loại hàm hạt nhân. Vì hàm mất mát huấn luyện chỉ cập nhật bộ phân loại chứ không bao giờ cập nhật đặc trưng, mọi bước tiến đều phụ thuộc vào kỹ nghệ thiết kế đặc trưng của con người.

<!--en:40e28344-->
Bước ngoặt xuất hiện tại cuộc thi ImageNet năm 2012 (gồm 1000 danh mục vật thể đánh giá theo *lỗi top-5*, tức tỷ phần ảnh kiểm định có nhãn thật nằm ngoài năm dự đoán cao nhất của mô hình). *AlexNet* :cite:`Krizhevsky.Sutskever.Hinton.2012` huấn luyện đầu-cuối một mạng tích chập tám tầng trực tiếp trên điểm ảnh thô. Bài dự thi của nhóm, gồm tổ hợp bảy mạng như vậy, đã kéo lỗi top-5 từ 26.2% (của quy trình thiết kế thủ công tốt nhất) xuống còn 15.3% chỉ trong một bước nhảy vọt, và chỉ riêng một mạng đơn lẻ cũng đã đạt khoảng 18%. Xét về kiến trúc, AlexNet chính là LeNet được phóng lớn quy mô, nên thắng lợi đột ngột của nó chỉ thẳng vào ba chất xúc tác hội tụ vào năm 2012: một tập dữ liệu gán nhãn hàng triệu ảnh (ImageNet), các GPU đủ nhanh để huấn luyện hàng chục triệu trọng số trong vài ngày thay vì hàng tháng, cùng những kỹ thuật mô hình hóa then chốt (hàm kích hoạt ReLU, dropout và tăng cường dữ liệu) giúp mạng sâu huấn luyện được và chống lại hiện tượng học vẹt.

<!--en:b4c8f338-->
## Đặc trưng học được, dữ liệu và phần cứng

<!--en:fd231cf1-->
Lan truyền ngược đã khám phá ra điều gì trên ImageNet mà các bộ mô tả thủ công bỏ lỡ? :numref:`fig_filters` hiển thị 96 hạt nhân cỡ $11 \times 11$ học được ở tầng tích chập đầu tiên của AlexNet: các bộ phát hiện biên và tần số theo hướng xen lẫn những đốm đối kháng màu sắc, tìm ra hoàn toàn nhờ cực tiểu hóa mất mát phân loại rồi được các tầng sâu hơn tổ hợp dần thành kết cấu bề mặt, bộ phận và danh mục vật thể.

<!--en:32ac17c4-->
![96 hạt nhân ở tầng tích chập đầu tiên của AlexNet học được trên ImageNet. Hình tái bản với sự cho phép của :citet:`Krizhevsky.Sutskever.Hinton.2012`.](../img/filters.png)

<!--en:983bf7f9-->
### Dữ liệu và phần cứng

<!--en:dd27076e-->
Những mô hình có 60 triệu tham số sẽ nhanh chóng học thuộc lòng các tập chuẩn nhỏ như PASCAL VOC (khoảng $10^4$ ảnh). Tập huấn luyện ImageNet 2012 :cite:`Deng.Dong.Socher.ea.2009,russakovsky2015imagenet` cung cấp 1.2 triệu bức ảnh chụp có nhãn trải trên 1000 danh mục, và AlexNet còn nhân bội độ đa dạng mẫu hiệu dụng bằng tăng cường dữ liệu: trích các vùng cắt ngẫu nhiên cỡ $224 \times 224$ kèm phép lật ngang từ ảnh cỡ $256 \times 256$ (tạo tối đa $32 \cdot 32 \cdot 2 = 2{,}048$ góc nhìn cho mỗi bức ảnh).

<!--en:9cc6347b-->
Phần cứng đóng góp nửa còn lại của bước đột phá. Chập một bộ lọc qua mọi vị trí không gian và mọi kênh thực thi hàng triệu phép nhân-cộng độc lập – đúng kiểu tải công việc mà bộ xử lý đồ họa (GPU) được chế tạo để chạy song song trên hàng trăm nhân nối với bộ nhớ băng thông cao. Mỗi chiếc trong hai card GPU NVIDIA GTX 580 dùng cho AlexNet đạt khoảng 1.6 TFLOPS và băng thông bộ nhớ 192 GB/s, so với khoảng 0.2 TFLOPS và 20 GB/s của một CPU bốn nhân cùng thời. Một lượt truyền xuôi của AlexNet trên một ảnh RGB cỡ $224 \times 224$ tốn khoảng $10^9$ phép nhân-cộng; tính lượt truyền ngược gấp đôi lượt truyền xuôi và mỗi phép nhân-cộng gồm 2 FLOP, 90 epoch trên 1.2 triệu ảnh đòi hỏi

<!--en:9993a536-->
tức năm đến sáu ngày trên hai chiếc GTX 580 nhờ bộ kernel CUDA tùy biến của Krizhevsky ([cuda-convnet](https://code.google.com/archive/p/cuda-convnet/)), so với hơn một tháng trời nếu chạy trên CPU.

<!--en:d8a63500-->
## Kiến trúc AlexNet

<!--en:be22b458-->
:numref:`fig_alexnet` đặt LeNet (:numref:`sec_lenet`) cạnh biến thể AlexNet mà ta sẽ huấn luyện trên Fashion-MNIST bên dưới. Cả hai đều theo cùng một thiết kế tổng thể gồm chồng các giai đoạn tích chập nối vào một đầu phân loại kết nối đầy đủ, nhưng AlexNet mở rộng mọi chiều kích thước và hiện đại hóa ba thành phần quyết định: hàm kích hoạt, phép gộp và điều chuẩn.

<!--en:e76f9d90-->
![LeNet xây dựng ở :numref:`sec_lenet` (trái) và AlexNet xây dựng trong mục này (phải), cả hai đều dành cho ảnh Fashion-MNIST một kênh và mười lớp; đầu vào nằm ở phía dưới. AlexNet sâu và rộng hơn, dùng hàm kích hoạt ReLU cùng gộp cực đại, đồng thời điều chuẩn các tầng kết nối đầy đủ bằng dropout.](../img/arch-alexnet.svg)

<!--en:38ff34c9-->
### Độ sâu, độ rộng, ReLU và dropout

<!--en:01994f99-->
AlexNet mở rộng LeNet từ năm tầng có tham số lên tám tầng – gồm năm tầng tích chập và ba tầng kết nối đầy đủ (:numref:`fig_alexnet`). Vì đầu vào cỡ $224 \times 224$ rộng gấp tám lần ảnh nhỏ cỡ $28 \times 28$, tầng 1 dùng hạt nhân cỡ $11 \times 11$ với sải bước 4, tầng 2 dùng hạt nhân cỡ $5 \times 5$, và các tầng 3–5 dùng hạt nhân cỡ $3 \times 3$, kèm phép gộp cực đại chồng lấp cỡ $3 \times 3$ sải bước 2 đặt sau tầng tích chập thứ nhất, thứ hai và thứ năm. Số kênh tăng từ 96 lên 384 (so với 6 và 16 ở LeNet), còn hai tầng ẩn kết nối đầy đủ mở rộng lên 4096 nút mỗi tầng (so với 120 và 84). Bản lập trình của ta lược bỏ hai chi tiết lịch sử năm 2012: việc chia tầng qua hai GPU 3 GB và phép chuẩn hóa phản hồi cục bộ (vốn đã được chuẩn hóa theo batch ở :numref:`sec_batch_norm` thay thế).

<!--en:58e3b4f0-->
Ba lựa chọn mô hình hóa giúp mạng cỡ lớn này hoạt động hiệu quả. Hai lựa chọn đầu thuộc nguyên bản AlexNet; lựa chọn thứ ba là cập nhật hiện đại của chúng ta:

<!--en:1f8fbf30-->
1. **Hàm kích hoạt ReLU:** Thay các hàm sigmoid dễ bão hòa (có đạo hàm $\le 1/4$ làm suy giảm gradient sâu đi $4^{-K}$ lần) bằng $\textrm{ReLU}(x) = \max(x, 0)$ giữ đạo hàm bằng 1 trên các nút đang kích hoạt, nhờ đó đạt mức 25% lỗi huấn luyện trên CIFAR-10 nhanh gấp sáu lần so với $\tanh$ :cite:`Krizhevsky.Sutskever.Hinton.2012`.

<!--en:acd2e8d2-->
2. **Dropout:** Áp dụng dropout ($p = 0.5$, :numref:`sec_dropout`) sau cả hai tầng kết nối đầy đủ 4096 nút giúp ngăn phần đầu phân loại học thuộc lòng tập huấn luyện.

<!--en:8ce5e2f1-->
3. **Khởi tạo He:** Nguyên bản AlexNet lấy trọng số từ phân phối Gauss với độ lệch chuẩn cố định 0.01. Ta thay bằng phép khởi tạo mà :citet:`He.Zhang.Ren.ea.2015` dẫn xuất cho mạng ReLU ba năm sau đó. Vì ReLU triệt tiêu khoảng một nửa số đầu vào, ta lấy mẫu trọng số từ $\mathcal{N}(0, 2/n_{\textrm{in}})$ (:numref:`subsec_he_init`, với $n_{\textrm{in}} = c_{\textrm{i}} k^2$ cho tầng tích chập) và khởi tạo các hệ số điều chỉnh bằng không.

<!--en:04ec5e6e-->
`init.MSRAPrelu('in', 0)` sinh trọng số chuẩn có phương sai $2/n_\textrm{in}$, tức khởi tạo He cho ReLU (tương đương PReLU với độ dốc phần âm bằng 0). Mạng là một `HybridSequential`, và `hybridize()` biên dịch nó thành một đồ thị tính toán duy nhất.

<!--en:ef1062f1-->
Các tầng khởi tạo trễ chưa có trọng số cho tới khi minibatch đầu tiên ấn định kích thước của chúng. Giống như ở LeNet, `Trainer` sau đó sẽ gọi `weight_init` của mô hình lên mọi tầng.

<!--en:8a38b88f-->
Mỗi tầng nhận một bộ khởi tạo riêng, bởi bộ khởi tạo Keras không gắn hạt giống sẽ trả về cùng một dãy giá trị ở mọi lần gọi.

<!--en:b97d36cf-->
Các tầng NNX rút mẫu trọng số ngay trong hàm tạo, nên từng tầng đều nhận bộ khởi tạo này.

<!--en:b95a4310-->
Để kiểm chứng mã nguồn khớp với :numref:`fig_alexnet`, ta đưa một ảnh giả một kênh cỡ $224 \times 224$ đi qua `layer_summary` và kiểm tra kích thước tensor đầu ra ở từng tầng.

<!--en:caa71645-->
Mọi chiều kích thước đều khớp với công thức ở :numref:`sec_padding`. Phép tích chập đầu tiên với sải bước 4 ánh xạ 224 thành $\lfloor (224 - 11)/4 \rfloor + 1 = 54$, và mỗi tầng gộp cực đại chồng lấp cỡ $3 \times 3$ sải bước 2 ánh xạ cạnh $n$ thành $\lfloor (n - 3)/2 \rfloor + 1$ ($54 \to 26 \to 12 \to 5$). Vì các phép tích chập có đệm ở giữa bảo toàn kích thước không gian, giai đoạn tích chập cuối cùng trải phẳng thành một vector gồm $256 \times 5 \times 5 = 6400$ phần tử đi vào đầu phân loại kết nối đầy đủ.

<!--en:51e9e5ff-->
### Số lượng tham số và phép nhân-cộng

<!--en:5cfc6b21-->
Sau khi xác nhận kích thước các tầng, ta có thể kiểm đếm số tham số và chi phí số học giống hệt như đã làm với LeNet (:numref:`sec_lenet`): một tầng tích chập tái sử dụng từng trọng số trong $c_\textrm{i} c_\textrm{o} k^2$ trọng số của nó tại mọi vị trí không gian đầu ra, trong khi một tầng kết nối đầy đủ chỉ nhân mỗi trọng số đúng một lần cho mỗi mẫu. :numref:`tab_alexnet_cost` tổng hợp kết quả cho mô hình AlexNet một kênh, mười lớp của ta.

<!--en:565b1a22-->
:Số lượng tham số và phép nhân-cộng trên mỗi mẫu của các tầng trong AlexNet, tính cho một ảnh một kênh cỡ $224 \times 224$ và mười lớp. Các tầng gộp, kích hoạt và dropout không có tham số.

<!--en:ca5784dc-->
| tầng | đầu ra | tham số | phép nhân-cộng |

<!--en:26751744-->
| tích chập cỡ $11\times11$, 1 lên 96, sải bước 4 | 96@54×54 | $11{,}712$ | $33.9$M |

<!--en:be50f70f-->
| tích chập cỡ $5\times5$, 96 lên 256 | 256@26×26 | $614{,}656$ | $415.3$M |

<!--en:d3af0869-->
| tích chập cỡ $3\times3$, 256 lên 384 | 384@12×12 | $885{,}120$ | $127.4$M |

<!--en:011e42b9-->
| tích chập cỡ $3\times3$, 384 lên 384 | 384@12×12 | $1{,}327{,}488$ | $191.1$M |

<!--en:265c9f4b-->
| tích chập cỡ $3\times3$, 384 xuống 256 | 256@12×12 | $884{,}992$ | $127.4$M |

<!--en:73625dfb-->
| kết nối đầy đủ, 6400 xuống 4096 | 4096 | $26{,}218{,}496$ | $26.2$M |

<!--en:9ee71496-->
| kết nối đầy đủ, 4096 sang 4096 | 4096 | $16{,}781{,}312$ | $16.8$M |

<!--en:6b2a11c6-->
| kết nối đầy đủ, 4096 xuống 10 | 10 | $40{,}970$ | $0.04$M |

<!--en:651e3113-->
| tổng cộng | | $46{,}764{,}746$ | $938.1$M |

<!--en:942fa9c7-->
Sự phân bổ lệch pha giữa tham số và khối lượng tính toán ở đây còn rõ rệt hơn cả trong LeNet. Năm tầng tích chập chỉ chiếm 8% trong tổng số 47 triệu tham số của AlexNet nhưng lại gánh tới 95% số phép nhân-cộng. Ngược lại, ba tầng kết nối đầy đủ ngốn 92% số tham số (khoảng 170 MB ở dấu phẩy động 32-bit) nhưng chỉ thực hiện vẻn vẹn 5% lượng phép tính số học. So với 61 706 tham số và 416 520 phép nhân-cộng mỗi ảnh của LeNet, AlexNet tăng số tham số lên khoảng $760\times$ và tăng lượng tính toán lên $2{,}250\times$. Trên ImageNet (3 kênh RGB và 1000 lớp), mô hình đầy đủ chạm mức xấp xỉ 60 triệu tham số, vẫn tập trung nặng nề ở chính các tầng kết nối đầy đủ đó.

<!--en:f22fafe5-->
## Huấn luyện trên Fashion-MNIST

<!--en:b739f70b-->
Huấn luyện AlexNet trên ImageNet vẫn mất nhiều giờ trên một GPU hiện đại, đồng thời đòi hỏi tập dữ liệu khoảng 150 GB cùng đường ống nạp dữ liệu tốc độ cao để tiếp kịp cho GPU. Vì vậy, ta huấn luyện mạng trên Fashion-MNIST để giữ các thí nghiệm có tính tương tác nhanh. Do ảnh gốc cỡ $28 \times 28$ của Fashion-MNIST quá nhỏ để đi qua tầng đầu tiên cỡ $11 \times 11$ sải bước 4 cùng ba giai đoạn gộp, ta phóng mẫu chúng lên cỡ $224 \times 224$ thông qua đối số `resize` của `d2l.FashionMNIST`. Trong ứng dụng thực tế, phóng đại số điểm ảnh lên 64 lần không tạo thêm chút thông tin thị giác nào mà chỉ làm nhân bội chi phí tính toán; ở đây ta chấp nhận chi phí ấy đơn thuần để chạy nguyên vẹn kiến trúc AlexNet không chỉnh sửa.

<!--en:1e998ac0-->
Ta huấn luyện bằng SGD theo minibatch trong 10 epoch (bằng một phần ba so với 30 epoch của LeNet) với kích thước batch là 128. Nhờ hàm kích hoạt ReLU, gradient lan truyền không bị suy giảm bởi sigmoid, nên tốc độ học nhỏ hơn nhiều so với mức 2.0 của LeNet vẫn hội tụ gọn gàng.

<!--en:be465fee-->
### Lịch trình tốc độ học

<!--en:9a3afc3c-->
Một tốc độ học cố định hiếm khi tối ưu ở cả hai đầu quá trình huấn luyện. Ở giai đoạn đầu khi trọng số còn ngẫu nhiên, bước cập nhật quá mạnh dễ làm mất ổn định quá trình tối ưu; về cuối quá trình, bước cập nhật lớn lại khiến tham số nảy quanh điểm cực tiểu thay vì hội tụ êm vào đó. Các tác giả gốc của AlexNet đã giảm tốc độ học thủ công bằng cách chia cho 10 mỗi khi lỗi kiểm định chững lại. Thay vào đó, ta áp dụng một lịch trình trơn tự động vốn đã trở thành chuẩn mực hiện đại, và dùng lại đúng lịch trình này xuyên suốt phần còn lại của chương để so sánh công bằng mọi mô hình. Cụ thể, giai đoạn *khởi động* (warmup) tuyến tính nâng dần tốc độ học từ 0 lên mức đỉnh $\eta_0$ trong $t_\textrm{w}$ bước đầu tiên, theo sau là nhánh suy giảm nửa cosin đưa tốc độ học về lại 0 tại bước cuối cùng $T$:

<!--en:b960d7fa-->
Tại $t = t_\textrm{w}$, số hạng cosin bằng 1 nên $\eta_t = \eta_0$; đi được nửa chặng suy giảm thì tốc độ học hạ xuống $\eta_0/2$; và tại $t = T$ nó chạm mức 0. Khởi động nhẹ nhàng cho phép dùng tốc độ học đỉnh cao hơn mức an toàn nếu áp dụng ngay từ bước 1. Ở đây ta huấn luyện AlexNet với tốc độ đỉnh $\eta_0 = 0.03$ (mỗi kiến trúc trong :numref:`sec_blocks` cũng dùng tốc độ đỉnh cao nhất mà nó huấn luyện ổn định). Bên dưới, hàm `cosine_warmup` tính hệ số nhân lịch trình tại bước $t$; ta lưu hàm này vào `d2l` để dùng lại xuyên suốt chương và sẽ khảo sát có hệ thống các lịch trình tốc độ học ở :numref:`sec_scheduler`. :numref:`fig_cosine_warmup` minh họa dạng đường cong của lịch trình này.

<!--en:a3913f2f-->
![Lịch trình tốc độ học sử dụng xuyên suốt chương này. Giai đoạn khởi động tuyến tính nâng tốc độ học từ 0 lên mức đỉnh $\eta_0$ trong $t_\textrm{w}$ bước đầu tiên, ở đây là một phần mười tổng thời lượng huấn luyện. Nhánh nửa cosin của :eqref:`eq_cosine_warmup` sau đó hạ dần về 0 tại bước cuối $T$, đi qua mức $\eta_0/2$ ở giữa chặng suy giảm.](../img/arch-cosine-warmup.svg)

<!--en:5a96159f-->
`AlexNet` cập nhật lịch trình này sau mỗi minibatch: `num_steps` chỉ định tổng số bước $T$ của cả đợt chạy, và giai đoạn khởi động kéo dài trong một phần mười đầu tiên (một epoch trên mười epoch).

<!--en:6f605338-->
### So sánh với LeNet

<!--en:672d7973-->
Trước khi chạy vòng lặp huấn luyện, ta nên đặt kỳ vọng đúng mức. Fashion-MNIST không có quy mô dữ liệu cũng chẳng có độ phức tạp thị giác đủ để khai thác 47 triệu tham số của AlexNet, nên ta chỉ nên kỳ vọng mức tăng độ chính xác khiêm tốn so với LeNet – mục đích chính ở đây là kiểm chứng bản lập trình, quan sát hồ sơ tính toán và xem tầng đầu tiên học được gì. Để phục vụ việc quan sát đó, ta chụp lại 96 hạt nhân khởi tạo ở tầng đầu tiên ngay trước khi huấn luyện nhằm đo chính xác quá trình tối ưu đã biến đổi chúng ra sao.

<!--en:62f70a0f-->
Sau khi lưu các hạt nhân cỡ $11 \times 11$ ban đầu vào `K0`, bây giờ ta khớp `AlexNet` trên tập dữ liệu Fashion-MNIST đã đổi cỡ `data` trong 10 epoch.

<!--en:ec13376c-->
Sau 10 epoch, AlexNet đạt độ chính xác kiểm định khoảng 91%, với mất mát huấn luyện gần 0.22 và mất mát kiểm định gần 0.25. Vì lịch trình cosin hạ mượt tốc độ học về không ở các epoch cuối, độ chính xác dao động chưa tới một điểm phần trăm vào cuối đợt chạy, giúp kết quả epoch cuối phản ánh đáng tin cậy toàn bộ quá trình. So với mức khoảng 88–90% của LeNet sau 30 epoch, AlexNet vượt lên một đến hai điểm phần trăm chỉ trong một phần ba số epoch, với cái giá gấp $2{,}250\times$ lượng phép tính số học mỗi ảnh – và ngay cả mức cải thiện khiêm tốn ấy cũng đến từ hàm kích hoạt ReLU, khởi tạo He cùng lịch trình tốc độ học không kém gì từ sức chứa lớn hơn của mô hình.

<!--en:041edcb8-->
### Tầng đầu tiên học được gì

<!--en:438c0f44-->
Trong khi các hạt nhân cỡ $5 \times 5$ của LeNet quá nhỏ để đọc trực quan (:numref:`sec_lenet`), 96 hạt nhân kích thước $11 \times 11$ của AlexNet đủ lớn để diễn giải trực tiếp như những bức ảnh nhỏ, giống như ta đã thấy trên ImageNet ở :numref:`fig_filters`. Để xem mô hình đã học được gì trên Fashion-MNIST, ta lấy các hạt nhân tầng đầu sau huấn luyện trừ đi trọng số ngẫu nhiên ban đầu `K0`, rồi vẽ từng hiệu trọng số theo thang xám riêng của nó.

<!--en:54055dc7-->
Mười epoch chỉ làm dịch chuyển trọng số tầng đầu khoảng 4% so với độ lớn ban đầu, nên nếu vẽ thẳng các hạt nhân sau huấn luyện thì trông chúng phần lớn vẫn giống nhiễu ngẫu nhiên lúc khởi tạo. Thế nhưng bản thân các *lượng cập nhật trọng số* lại mang cấu trúc rất rõ nét: các dải chuyển sáng mượt và những thanh định hướng bản rộng – phiên bản tần số thấp tương ứng với các bộ lọc biên sắc nét trên ImageNet ở :numref:`fig_filters`. Cả hai yếu tố vắng bóng (biên tần số cao mảnh mai và đốm màu) đều bắt nguồn trực tiếp từ dữ liệu đầu vào: ảnh của ta là ảnh thang xám, và việc phóng mẫu lên tám lần theo mỗi chiều không tạo ra chi tiết thực nào mịn hơn khoảng tám điểm ảnh, thứ mà một hạt nhân cỡ $11 \times 11$ chỉ cảm nhận như một dải biến thiên êm. Tóm lại, tầng đầu tiên đã thích nghi trung thực với thống kê không gian của tập dữ liệu mà nó học.

<!--en:22605a92-->
Cuối cùng, hãy nhớ lại từ :numref:`tab_alexnet_cost` rằng 92% số tham số của AlexNet nằm ở phần đầu kết nối đầy đủ khổng lồ, nơi đóng góp rất ít phép tính số học nhưng lại đòi hỏi dropout mạnh để kìm hãm học vẹt. Trong mục tiếp theo, ta sẽ hỏi làm thế nào để xây dựng các kiến trúc sâu một cách có hệ thống từ những khối tái sử dụng được – và liệu phần đầu kết nối đầy đủ khổng lồ kia có thực sự cần thiết hay không.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:661ef86f-->
Các biểu diễn thị giác học đầu-cuối đã vượt qua những quy trình trích xuất đặc trưng thủ công khi ba yếu tố hội tụ vào năm 2012: tập dữ liệu gán nhãn quy mô lớn (ImageNet), các GPU song song cao độ đủ sức huấn luyện hàng chục triệu tham số trong vài ngày, và những thành phần huấn luyện hiện đại (hàm kích hoạt ReLU, dropout và tăng cường dữ liệu). Phóng lớn khuôn mẫu cơ bản của LeNet bằng những công cụ này, bài dự thi AlexNet đã cắt giảm lỗi top-5 trên ImageNet từ 26.2% xuống còn 15.3%. Kiểm toán từng tầng mạng cho thấy sự bất đối xứng gay gắt: phần thân tích chập thực thi 95% lượng tính toán trong khi phần đầu kết nối đầy đủ nắm giữ tới 92% số tham số. Trên Fashion-MNIST vốn không thể khai thác hết sức chứa đồ sộ ấy, AlexNet vượt LeNet từ một đến hai điểm phần trăm chỉ trong một phần ba số epoch, đổi lại bằng chi phí số học mỗi ảnh gấp khoảng $2{,}250\times$.

<!--en:2294243a-->
## Bài tập

<!--en:4665b383-->
1. **Sổ cái bộ nhớ và tính toán.** Hãy mở rộng :numref:`tab_alexnet_cost` sang lượng bộ nhớ mà `AlexNet` cần dùng ở dấu phẩy động 32-bit.
    1. Hãy tính số lượng giá trị kích hoạt mà lượt truyền xuôi của một ảnh cỡ $224 \times 224$ phải lưu theo từng tầng, đếm đầu ra của mọi tầng tích chập, tầng gộp và tầng kết nối đầy đủ. Bộ nhớ kích hoạt tập trung ở đâu, và bộ nhớ tham số tập trung ở đâu?
    1. Trong lúc huấn luyện, các tham số, gradient của chúng và kích hoạt lưu giữ cho toàn bộ minibatch đều phải nằm vừa trong bộ nhớ. Tại kích thước batch bao nhiêu thì bộ nhớ kích hoạt vượt quá bộ nhớ dành cho tham số và gradient?
    1. Hãy lặp lại phép đếm tham số ở :numref:`tab_alexnet_cost` cho phiên bản ImageNet (3 kênh đầu vào, 1000 lớp, đầu vào cỡ $227 \times 227$ để giai đoạn tích chập cuối cùng có kích thước $6 \times 6$ thay vì $5 \times 5$), rồi đối chiếu tổng số của bạn với con số 60 triệu tham số được báo cáo trong :citet:`Krizhevsky.Sutskever.Hinton.2012`.
   :exlabel:`ex_alexnet-memory-compute-ledger`

<!--en:41667d5b-->
1. **Vùng tiếp nhận của các tầng đầu.** Một chồng các tầng có kích thước hạt nhân $k_i$ và sải bước $s_i$ mang lại cho một nút ở đỉnh vùng tiếp nhận có cạnh $r = 1 + \sum_{i} (k_i - 1) \prod_{j<i} s_j$ (:numref:`sec_padding`). Tính cả mỗi tầng gộp cực đại với kích thước hạt nhân và sải bước riêng của nó, hãy tính vùng tiếp nhận của một nút ngay sau từng tầng trong năm tầng tích chập của `AlexNet`. Mỗi vùng tiếp nhận bao phủ bao nhiêu phần cạnh đầu vào cỡ $224 \times 224$, và có nút nào thuộc tầng tích chập nhìn thấy trọn cả bức ảnh hay không?

<!--en:9479cb04-->
1. **Cường độ số học.** ● *Cường độ số học* của một tầng là số phép nhân-cộng mà nó thực hiện trên mỗi byte tham số đọc từ bộ nhớ. Dựa vào :numref:`tab_alexnet_cost`:
    1. Hãy tính cường độ số học của mọi tầng trong `AlexNet` cho batch gồm 1 ảnh và cho batch gồm 128 ảnh (giả sử mỗi tham số chỉ đọc một lần cho mỗi batch).
    1. Xét một bộ tăng tốc thực hiện được 10 phép nhân-cộng trong khoảng thời gian đọc một byte từ bộ nhớ, trong đó thời gian chạy mỗi tầng bằng giá trị lớn hơn giữa thời gian tính toán và thời gian đọc tham số. Khi suy luận đơn ảnh ($B = 1$), nhân đôi thông lượng tính toán hay nhân đôi băng thông bộ nhớ giúp tăng tốc nhiều hơn? Còn khi huấn luyện ở $B = 128$, phương án nào tăng tốc nhiều hơn?

<!--en:2593248d-->
1. [code] **Kích thước batch, thông lượng và bộ nhớ.** ● Hãy huấn luyện `AlexNet` như trong mục này nhưng chỉ thay đổi kích thước batch.
    1. Dựa vào bài :exref:`ex_alexnet-memory-compute-ledger`, hãy dự đoán kích thước batch huấn luyện lớn nhất vừa với bộ nhớ GPU của bạn.
    1. Bắt đầu từ kích thước batch 32 rồi nhân đôi dần, hãy tìm kích thước batch lớn nhất huấn luyện được mà không tràn bộ nhớ và giải thích nguyên nhân chính gây ra chênh lệch so với dự đoán của bạn.
    1. Hãy đo thông lượng huấn luyện (số ảnh/giây) qua ít nhất bốn kích thước batch cho tới giới hạn trên. Vượt quá kích thước batch nào thì thông lượng bắt đầu đi ngang, và vì sao?

<!--en:96178d0b-->
[Thảo luận](https://d2l.discourse.group/t/75)

<!--en:e8b31413-->
[Thảo luận](https://d2l.discourse.group/t/76)

<!--en:85e75fe7-->
[Thảo luận](https://d2l.discourse.group/t/276)

<!--en:5de5d3ba-->
[Thảo luận](https://d2l.discourse.group/t/18001)

<!--en:84c209f6-->
AlexNet và biểu diễn ảnh học được<br>**đặc trưng đầu-cuối · dữ liệu và GPU · ReLU và dropout · sổ cái tham số so với tính toán · khởi động cosin**

<!--en:2c07535b-->
::: {.slide title="Quy trình thị giác thiết kế thủ công chững lại trên ImageNet"}

<!--en:00b15d4f-->
[Động lực và nút cổ chai lịch sử]{.kicker}

<!--en:0b37144d-->
- **Bộ mô tả tĩnh (thập niên 1990–2011):** SIFT/HOG + SVM chỉ cập nhật bộ phân loại tuyến tính, đóng băng đặc trưng và chững lại ở mức **26.2% lỗi top-5** trên ImageNet.

<!--en:f5026552-->
- **Đột phá AlexNet năm 2012:** Huấn luyện đầu-cuối 8 tầng từ điểm ảnh trên 1.2M bức ảnh, kéo lỗi top-5 xuống **15.3%** (tổ hợp bảy mạng; một mạng đơn lẻ $\approx 18\%$).

<!--en:fc35e159-->
- **Ba chất xúc tác:** Dữ liệu cỡ triệu ảnh, tính toán song song trên GPU và tối ưu hóa không bão hòa nhờ ReLU.

<!--en:80dfeb4e-->
::: {.slide title="Lan truyền ngược tự khám phá biên có hướng và đốm màu"}

<!--en:3d101cf0-->
[Biểu diễn học được]{.kicker}

<!--en:8e157bb0-->
Chỉ riêng việc cực tiểu hóa mất mát entropy chéo đã buộc các tầng tích chập đầu mạng học ra những bộ lọc không gian phản chiếu thị giác sinh học và sóng nhỏ cổ điển:

<!--en:c0d75130-->
- **Bộ lọc tầng đầu ($11\times 11$):** 96 hạt nhân học được tự nhiên tách thành các bộ phát hiện biên/tần số có hướng kiểu Gabor và các đốm đối kháng màu.

<!--en:a0d26948-->
- **Tổ hợp phân cấp:** Các tầng sâu hơn ghép những nguyên thủy cục bộ này thành kết cấu bề mặt (tầng 2), bộ phận vật thể (tầng 3–4) và khuôn mẫu toàn danh mục (tầng 5).

<!--en:8a5db882-->
- **Đặc trưng thích nghi theo tác vụ:** Khác với SIFT, mọi trọng số bộ lọc đều thích nghi đồng thời với bộ phân loại để phân tách ranh giới lớp đặc thù của tập dữ liệu.

<!--en:45db8300-->
::: {.slide title="Chất xúc tác 1: quy mô ImageNet và tăng cường dữ liệu tức thời"}

<!--en:cefd1cad-->
[Dữ liệu so với sức chứa]{.kicker}

<!--en:6dbc0cb9-->
- **Quy mô ILSVRC-2012:** $1.2 \times 10^6$ ảnh huấn luyện thuộc $1{,}000$ danh mục ($\sim 1{,}200$ ảnh mỗi lớp).

<!--en:adbb222c-->
- **Tăng cường hình học:** Cắt ngẫu nhiên cỡ $224 \times 224$ và lật ngang từ ảnh $256 \times 256$ sinh ra $32^2 \times 2 = 2{,}048$ góc nhìn mỗi ảnh.

<!--en:45dadd71-->
- **Nhiễu quang trắc PCA:** Làm lệch nhẹ cường độ RGB dọc theo các vector riêng của tập dữ liệu để đạt tính bất biến với điều kiện chiếu sáng.

<!--en:dad0ddf7-->
::: {.slide title="Chất xúc tác 2: thông lượng GPU và ngân sách số học"}

<!--en:ebc9fa4f-->
[Mở rộng phần cứng]{.kicker}

<!--en:54722b4a-->
- **Chi phí mỗi ảnh:** Một lượt truyền xuôi cỡ $224 \times 224$ thực thi $\approx 10^9$ phép MAC ($2 \times 10^9$ FLOP).

<!--en:17fc5dc9-->
- **Ngân sách huấn luyện 90 epoch:** Tính cả lượt truyền ngược (tổng cộng gấp $3\times$ truyền xuôi) trên $1.2\textrm{M}$ ảnh lên tới $\approx 6.5 \times 10^{17}$ FLOP.

<!--en:280a848f-->
- **CPU so với GPU:** Hai chiếc GPU GTX 580 ($1.6\textrm{ TFLOPS}$, $192\textrm{ GB/s}$ mỗi chiếc) rút ngắn đợt chạy hơn một tháng trên CPU ($\approx 38$ ngày ở tốc độ đỉnh) xuống chỉ còn **5–6 ngày**.

<!--en:120aaa9f-->
::: {.slide title="Đặt LeNet và AlexNet cạnh nhau để so sánh"}

<!--en:d3f1407c-->
[Kiến trúc vĩ mô]{.kicker}

<!--en:5b2044e8-->
AlexNet giữ nguyên khuôn mẫu vĩ mô của LeNet gồm phần thân trích xuất đặc trưng tích chập nối vào phần đầu phân loại kết nối đầy đủ, đồng thời phóng lớn độ sâu, độ rộng và độ phân giải đầu vào:

<!--en:0e31cc44-->
- **Giảm mẫu mạnh ngay từ đầu:** Vì đầu vào $224\times 224$ có số điểm ảnh gấp $64\times$ ảnh nhỏ $28\times 28$, tầng 1 dùng hạt nhân cỡ $11\times 11$ sải bước 4, theo sau là gộp cực đại cỡ $3\times 3$ sải bước 2.

<!--en:c467659f-->
- **Phần thân ba tích chập liên tiếp:** Một tầng tích chập cỡ $5\times 5$ cùng phép gộp cực đại thứ hai dẫn vào ba tầng tích chập có đệm cỡ $3\times 3$ liên tiếp (384 $\to$ 384 $\to$ 256 kênh) trước phép gộp cực đại cuối.

<!--en:0bede016-->
- **Đầu phân loại rộng:** Đặc trưng cỡ $256\times 5\times 5$ sau khi trải phẳng đi vào hai tầng kết nối đầy đủ 4096 nút có dropout ($p=0.5$).

<!--en:c661283a-->
::: {.slide title="LeNet so với AlexNet: đối chiếu kiến trúc"}

<!--en:5ee09b97-->
[Nâng cấp cấu trúc]{.kicker}

<!--en:3c73d9cc-->
- **Bước nhảy quy mô:** Độ phân giải đầu vào tăng $64\times$ ($28^2 \to 224^2$), số tham số tăng $760\times$ ($61.7\textrm{K} \to 46.8\textrm{M}$) và số MAC tăng $2{,}250\times$ ($0.42\textrm{M} \to 938\textrm{M}$).

<!--en:1d9e1095-->
- **Hiện đại hóa các khối cơ sở:** Gộp cực đại chồng lấp cỡ $3 \times 3$ sải bước 2 thay cho gộp trung bình; **ReLU** không bão hòa thay cho sigmoid; **Dropout ($p=0.5$)** điều chuẩn hai tầng kết nối đầy đủ 4096 nút.

<!--en:ea73def2-->
::: {.slide title="Chất xúc tác 3: ReLU và dropout, kết hợp khởi tạo He"}

<!--en:b93e3b0f-->
[Tối ưu hóa và điều chuẩn]{.kicker}

<!--en:948d8324-->
- **1. ReLU không bão hòa:** Hệ số góc miền kích hoạt $\textrm{ReLU}'(x) = 1$ với $x>0$ xóa bỏ sự suy giảm $4^{-K}$ của sigmoid (hội tụ nhanh gấp $6\times$).

<!--en:0fd172b3-->
- **2. Co giãn phương sai He (2015, cập nhật của sách):** $W \sim \mathcal{N}(0, 2/(c_\textrm{i} k^2))$ bù cho việc ReLU triệt tiêu một nửa số kích hoạt; nguyên bản AlexNet dùng $\mathcal{N}(0, 0.01^2)$.

<!--en:36bbc3db-->
- **3. Dropout ($p=0.5$):** Đưa một nửa trong 4096 nút kết nối đầy đủ về 0 lúc huấn luyện (nhân các nút còn giữ lại lên $2\times$).

<!--en:c799eb72-->
::: {.slide title="Lập trình AlexNet bằng mã nguồn"}

<!--en:c79b0487-->
[Định nghĩa mô hình]{.kicker}

<!--en:8257720e-->
Năm tầng tích chập, ba tầng gộp cực đại chồng lấp và hai tầng kết nối đầy đủ được điều chuẩn bằng dropout:

<!--en:b276ceb6-->
::: {.slide title="Truy vết kích thước không gian qua bộ mã hóa" layout="tall-output"}

<!--en:517b8f22-->
[Kiểm chứng kích thước]{.kicker}

<!--en:3194ce35-->
Cho một tensor giả cỡ $(1, 1, 224, 224)$ đi qua `layer_summary` xác nhận cách các chiều không gian thu hẹp dần trong khi số kênh mở rộng:

<!--en:4eeeaf0d-->
- **Khối gốc sải bước 4:** Ánh xạ $224 \to \lfloor(224 - 11)/4\rfloor + 1 = 54$, tạo ra $96 \times 54 \times 54$.

<!--en:702e7ebe-->
- **Gộp chồng lấp cỡ $3\times 3$ sải bước 2:** Mỗi phép gộp ánh xạ cạnh $n \to \lfloor(n - 3)/2\rfloor + 1$, hạ độ phân giải theo bậc $54$ $\to$ $26$ $\to$ $12$ $\to$ $5$.

<!--en:b287cb7b-->
- **Tích chập có đệm:** Đệm $p = (k-1)/2$ ($p=2$ cho $5\times 5$, $p=1$ cho $3\times 3$) giữ nguyên kích thước không gian giữa các tầng gộp.

<!--en:b5797e25-->
- **Ranh giới trải phẳng:** Bản đồ đặc trưng cuối cỡ $256 \times 5 \times 5$ trải phẳng thành $6{,}400$ đặc trưng mỗi ảnh.

<!--en:ed660c11-->
::: {.slide title="Sổ cái tham số và tính toán theo từng tầng"}

<!--en:e859c495-->
[Kiểm toán tài nguyên]{.kicker}

<!--en:cc83ab10-->
Một tầng tích chập tái sử dụng từng trọng số trong $c_{\textrm{i}} c_{\textrm{o}} k^2$ trọng số qua toàn bộ $h_{\textrm{o}} w_{\textrm{o}}$ điểm ảnh đầu ra, trong khi tầng kết nối đầy đủ chỉ dùng mỗi trọng số một lần trên mỗi ảnh:

<!--en:fab4af05-->
| Tầng | Kích thước đầu ra | Tham số ($c_{\textrm{i}} c_{\textrm{o}} k^2 + c_{\textrm{o}}$) | Phép nhân-cộng ($h_{\textrm{o}} w_{\textrm{o}} c_{\textrm{i}} c_{\textrm{o}} k^2$) |

<!--en:5b763994-->
| Conv1 ($11\times 11$, $1\to 96$, $s=4$) | $96 \times 54 \times 54$ | $11{,}712$ | $33.9\text{M}$ |

<!--en:09037f70-->
| Conv2 ($5\times 5$, $96\to 256$, $p=2$) | $256 \times 26 \times 26$ | $614{,}656$ | $415.3\text{M}$ |

<!--en:2d348c4f-->
| Conv3 ($3\times 3$, $256\to 384$, $p=1$) | $384 \times 12 \times 12$ | $885{,}120$ | $127.4\text{M}$ |

<!--en:6fa3c807-->
| Conv4 ($3\times 3$, $384\to 384$, $p=1$) | $384 \times 12 \times 12$ | $1{,}327{,}488$ | $191.1\text{M}$ |

<!--en:dd023610-->
| Conv5 ($3\times 3$, $384\to 256$, $p=1$) | $256 \times 12 \times 12$ | $884{,}992$ | $127.4\text{M}$ |

<!--en:09fc5a21-->
| Dense1 ($6400 \to 4096$) + Dense2 ($4096 \to 4096$) | $4096 \to 4096$ | $26.22\text{M} + 16.78\text{M}$ | $26.2\text{M} + 16.8\text{M}$ |

<!--en:5c071ebf-->
| Dense3 ($4096 \to 10$) | $10$ | $40{,}970$ | $0.04\text{M}$ |

<!--en:be16500f-->
| **Tổng cộng** | | **$46{,}764{,}746$** | **$938.1\text{M}$** |

<!--en:8a603cad-->
::: {.slide title="Bất đối xứng rõ rệt giữa tham số và tính toán"}

<!--en:2fc3255e-->
[Nút cổ chai hệ thống]{.kicker}

<!--en:f7aeca79-->
- **Tích chập (8% tham số, 95.4% MAC):** Năm tầng tích chập chỉ giữ $3.72\textrm{M}$ trọng số ($15\textrm{ MB}$) nhưng thực thi tới $895.1\textrm{M}$ phép MAC.

<!--en:bc6d642b-->
- **Đầu kết nối đầy đủ (92% tham số, 4.6% MAC):** Giữ $43.04\textrm{M}$ trọng số ($172\textrm{ MB}$) chỉ để chạy $43.0\textrm{M}$ phép MAC ($0.25$ MAC/byte tại $B=1$, bị giới hạn nặng bởi băng thông bộ nhớ).

<!--en:b6a88d6e-->
::: {.slide title="Lịch trình tốc độ học cosin có khởi động tuyến tính"}

<!--en:28b05c62-->
[Lịch trình tối ưu hóa]{.kicker}

<!--en:035dd722-->
- **Khởi động ($t < t_\textrm{w}$):** Tăng tuyến tính $0 \to \eta_0$ qua $T/10$ bước đầu.

<!--en:5c26eb66-->
- **Suy giảm nửa cosin:** Hạ mượt $\eta_t \to 0$ tại bước cuối $T$.

<!--en:bc018297-->
::: {.slide title="Cập nhật lịch trình theo từng minibatch"}

<!--en:455c6b5d-->
[Cấu hình bộ tối ưu]{.kicker}

<!--en:a874b7e2-->
Ta cập nhật $\eta_t$ sau mỗi bước minibatch ($T = 10 \times 469 = 4{,}690$ bước cho 10 epoch ở kích thước batch 128) với tốc độ học đỉnh $\eta_0 = 0.03$:

<!--en:6587f722-->
Vì ReLU tránh được mức suy giảm gradient $4^{-K}$ của các hàm sigmoid trong LeNet, AlexNet huấn luyện êm ái ở tốc độ đỉnh $\eta_0 = 0.03$ thay vì phải dùng mức $\eta = 2.0$ quyết liệt như LeNet.

<!--en:b49371ea-->
::: {.slide title="Huấn luyện AlexNet trên Fashion-MNIST đã phóng mẫu"}

<!--en:3078e51d-->
[Bằng chứng thực nghiệm]{.kicker}

<!--en:ff419ecc-->
Ta phóng mẫu ảnh Fashion-MNIST từ cỡ $28\times 28$ lên $224\times 224$ để chúng đi qua được khối gốc sải bước 4 cùng ba giai đoạn gộp, rồi huấn luyện trong 10 epoch:

<!--en:dd76aa9c-->
- **Hội tụ nhanh hơn LeNet:** AlexNet đạt độ chính xác kiểm định $\approx 91\%$ trong 10 epoch (một phần ba so với 30 epoch của LeNet), với mất mát huấn luyện $\approx 0.22$ và mất mát kiểm định $\approx 0.25$.

<!--en:567ddc7c-->
- **Vì sao phóng mẫu chỉ là tiện ích chẩn đoán:** Phóng mẫu $64\times$ không thêm thông tin thị giác nào nhưng nhân chi phí tính toán lên $2{,}250\times$ so với LeNet; trên tập dữ liệu 10 lớp đơn giản, lợi thế 1–2 điểm độ chính xác đến từ ReLU, khởi tạo He và suy giảm cosin không kém gì từ sức chứa mô hình.

<!--en:e398de76-->
::: {.slide title="Tầng đầu tiên đã học được gì trên Fashion-MNIST"}

<!--en:947e1e93-->
[Quan sát cập nhật trọng số]{.kicker}

<!--en:868db9c2-->
Trừ trọng số ngẫu nhiên ban đầu `K0` khỏi các bộ lọc tầng đầu cỡ $11\times 11$ sau huấn luyện cho thấy cách biểu diễn thích nghi với thống kê tập dữ liệu:

<!--en:365da7d2-->
- **Độ dịch chuyển tương đối nhỏ:** Mười epoch chỉ làm dịch chuyển trọng số tầng đầu khoảng $\approx 4\%$ so với độ lớn chuẩn He ban đầu, nên hình vẽ trọng số thô trông vẫn nhiều nhiễu.

<!--en:b4de2b17-->
- **Cập nhật tần số thấp có cấu trúc:** Hiệu số $\mathbf{K}_{\text{trained}} - \mathbf{K}_0$ tạo thành các dải chuyển sáng mượt và những thanh định hướng bản rộng.

<!--en:3b501b73-->
- **Độ phân giải phản ánh đúng dữ liệu:** Vì ảnh thang xám $28\times 28$ phóng mẫu $8\times$ mỗi chiều không chứa chi tiết thật nào mịn hơn 8 điểm ảnh, các bộ lọc cỡ $11\times 11$ học ra những dải biến thiên êm thay vì các biên sắc nét như trên ImageNet.

<!--en:cd77233b-->
::: {.slide title="Kiểm tra khái niệm: vùng tiếp nhận và sổ cái bộ nhớ"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:3aa51f18-->
Hãy giải hai câu hỏi về hệ thống và kiến trúc sau:

<!--en:f2645529-->
1. **Cường độ số học tầng đầu:** Conv1 có $11{,}712$ tham số float32 ($46.8\text{ KB}$) và thực hiện $33.9\text{M}$ phép nhân-cộng mỗi ảnh; Dense1 có $26.22\text{M}$ tham số float32 ($104.9\text{ MB}$) và thực hiện $26.22\text{M}$ phép nhân-cộng. Tỷ số phép nhân-cộng trên mỗi byte trọng số đọc vào của Conv1 so với Dense1 tại kích thước batch $B=1$ là bao nhiêu?

<!--en:544642c2-->
2. **Tính kích thước không gian đầu ra:** Nếu đưa một ảnh RGB cỡ $227\times 227$ (như trong AlexNet đầy đủ trên ImageNet) vào Conv1 ($11\times 11$, sải bước 4, đệm 0), lưới không gian đi vào tầng gộp cực đại đầu tiên có kích thước bao nhiêu, và kích thước vector trải phẳng sau tầng gộp cực đại thứ ba là bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:7a13a8ed-->
1. **Conv1:** $33.9\text{M} / 46.8\text{ KB} \approx 724$ MAC/byte (bị giới hạn mạnh bởi tính toán). **Dense1:** $26.22\text{M} / 104.9\text{ MB} = 0.25$ MAC/byte (cường độ số học thấp hơn gần $2{,}900\times$, bị giới hạn nặng bởi băng thông bộ nhớ).

<!--en:e0f3aa8d-->
2. Conv1 ánh xạ $227 \to \lfloor(227 - 11)/4\rfloor + 1 = 55$. Các tầng gộp cỡ $3\times 3$ sải bước 2 tiếp theo ánh xạ $55$ $\to$ $27$ $\to$ $13$ $\to$ $6$, nên bản đồ đặc trưng cuối cỡ $256\times 6\times 6$ trải phẳng thành $9{,}216$ nút (khiến Dense1 có $9216 \times 4096 = 37.7\text{M}$ trọng số).

<!--en:7f134bd0-->
::: {.slide title="Tóm tắt: các ý chính từ AlexNet"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:93d75aff-->
| Khái niệm / thành phần | Dạng toán học / cấu trúc | Vai trò và bài học hệ thống |

<!--en:b561cecf-->
| **Học biểu diễn đầu-cuối** | Lan truyền ngược cập nhật đồng thời Conv1–Conv5 cùng Dense1–3 | Bài dự thi AlexNet hạ lỗi top-5 ImageNet từ 26.2% xuống 15.3%, thay thế SIFT/HOG |

<!--en:bbacd6a5-->
| **ReLU kèm khởi tạo He (2015)** | $\max(x, 0)$ với $W \sim \mathcal{N}(0, 2/(c_{\textrm{i}}k^2))$ | Đạo hàm bằng $1$ trên các nút kích hoạt ngăn sự suy giảm gradient $4^{-K}$ của sigmoid |

<!--en:56d23347-->
| **Gộp cực đại chồng lấp** | Cửa sổ $3\times 3$, sải bước $2$: $n \mapsto \lfloor(n-3)/2\rfloor + 1$ | Giảm mẫu $224$ $\to$ $54$ $\to$ $26$ $\to$ $12$ $\to$ $5$ đồng thời giữ lại kích hoạt mạnh nhất |

<!--en:e1879c70-->
| **Phân bổ tính toán so với tham số** | Tích chập: 3.7M tham số (8%), 895M MAC (95%)<br>Đầu kết nối đầy đủ: 43.0M tham số (92%), 43M MAC (5%) | Tích chập tái sử dụng trọng số theo không gian; đầu kết nối đầy đủ phình bộ nhớ và cần Dropout($0.5$) |

<!--en:a6c4c949-->
| **Lịch trình khởi động cosin** | Tăng tuyến tính lên $\eta_0$ qua $t_{\textrm{w}}$, rồi $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | Ổn định trọng số ngẫu nhiên ban đầu và giúp các bước lặp cuối hội tụ êm |
