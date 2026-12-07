<!--en:dd7e5485-->
# Không gian thiết kế mạng tích chập

<!--en:85727b90-->
Phần lớn các mạng mà chúng ta xây dựng trong chương này đều được thiết kế thủ công bằng cách ấn định một tập nhỏ siêu tham số cấu trúc ở từng giai đoạn: xếp chồng bao nhiêu khối, mỗi giai đoạn xuất ra bao nhiêu kênh và dùng cấu trúc liên kết khối nào. Những con số ấy lấy từ đâu, và liệu có nguyên lý chung nào chi phối chúng hay không? Nhìn lại các mô hình đã học mang lại rất ít chỉ dẫn rõ ràng: ResNet-18 dùng $(2, 2, 2, 2)$ khối mỗi giai đoạn, ResNet-50 dùng $(3, 4, 6, 3)$, còn ConvNeXt-T dùng $(3, 3, 9, 3)$ – mượn từ Swin rồi kiểm chứng một lần. Khó hơn nữa, các tham số này ràng buộc chặt chẽ với nhau: dưới một ngân sách tính toán cố định, làm một giai đoạn sâu hơn buộc nó phải hẹp lại, trong khi tích chập theo nhóm lại giải phóng ngân sách tính toán để mở rộng số kênh. Tìm kiếm vét cạn là điều bất khả thi: với bốn con số mỗi giai đoạn qua bốn giai đoạn, chỉ riêng hai lựa chọn cho mỗi con số đã sinh ra $2^{16} = 65{,}536$ mạng khác nhau, mỗi mạng đòi hỏi một đợt huấn luyện riêng. Mà ngay cả khi dùng sức mạnh tính toán vét cạn tìm ra được một mạng chiến thắng, một ước lượng điểm đơn lẻ cũng không thể tiết lộ lựa chọn thiết kế *nào* thực sự quan trọng hay cách thích nghi chúng sang ngân sách tính toán hoặc khối xây dựng mới.

<!--en:b7db15b5-->
*Tìm kiếm kiến trúc nơ-ron* (neural architecture search, NAS) :cite:`zoph2016neural,liu2018darts`, phương pháp đã tạo ra EfficientNet (:numref:`sec_efficient_cnns`), tự động hóa khâu chọn một mô hình đơn lẻ, nhưng giống như kỹ nghệ thủ công, nó chỉ trả về một nghiệm điểm chứ không đem lại những quy tắc khoa học tái sử dụng được. :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` đã chọn một hướng đi khác hẳn về bản chất: so sánh toàn bộ các *không gian thiết kế* – tức cả quần thể mạng được sinh ra từ một khuôn mẫu chung cùng một tập nhỏ ràng buộc. Bằng cách lấy mẫu các mạng từ một không gian thiết kế, huấn luyện ngắn hạn từng mạng rồi kiểm tra xem ràng buộc đề xuất có cải thiện *phân phối lỗi* của toàn bộ quần thể hay không, nhóm tác giả đã chưng cất nên những quy tắc thiết kế đơn giản, có khả năng khái quát hóa để định hình họ *RegNet*. Bên dưới, ta lập trình khuôn mẫu AnyNet của họ, điểm qua bằng chứng quần thể trên ImageNet (500 mô hình cho mỗi không gian), tự tay kiểm nghiệm quy tắc mạnh nhất trên hai quần thể nhỏ ở Fashion-MNIST, rồi huấn luyện đối đầu trực tiếp một mô hình RegNet gọn nhẹ với ResNet-18.

<!--en:651c2162-->
## Không gian thiết kế AnyNet

<!--en:674b68e4-->
Xuyên suốt chương này, các mạng tích chập hiện đại đều hội tụ về khuôn mẫu ba phần gốc–thân–đầu giới thiệu từ :numref:`sec_googlenet`. Phần *gốc* xử lý điểm ảnh thô bằng một hoặc vài tầng tích chập và thường giảm mẫu ngay lập tức; phần *thân* gánh đại đa số khối lượng tính toán qua một chuỗi *giai đoạn* (stage), mỗi giai đoạn lặp lại một kiểu *khối* đồng nhất tại độ phân giải cố định đồng thời chia đôi kích thước không gian và mở rộng kênh ở mỗi ranh giới chuyển giai đoạn; cuối cùng phần *đầu* ánh xạ tensor đặc trưng cuối sang logit lớp thông qua gộp trung bình toàn cục và một tầng tuyến tính. Bốn giai đoạn của ResNet xuất đặc trưng tại $1/4$, $1/8$, $1/16$ và $1/32$ độ phân giải đầu vào – một tháp đa thang đo tồn tại bền bỉ tới tận ConvNeXt phần lớn nhờ việc các đầu phát hiện vật thể và phân vùng ảnh phía sau khai thác đồng thời cả bốn thang đo đó (:numref:`sec_multiscale-object-detection`).

<!--en:15d398df-->
### Tham số giai đoạn của các mạng thiết kế thủ công

<!--en:2705380d-->
:numref:`tab_hand_designed_stages` đặt bốn kiến trúc cột mốc trong chương này cạnh nhau. Dễ thấy rằng trong khi số kênh đều đặn nhân đôi qua từng giai đoạn ở mọi hàng thì chiều sâu các giai đoạn lại chẳng tuân theo quy luật rõ ràng nào.

<!--en:de7f42b3-->
:Chiều sâu và độ rộng từng giai đoạn của bốn mạng thiết kế thủ công (phiên bản ImageNet).

<!--en:f6b660ee-->
| Mạng | Số khối mỗi giai đoạn | Số kênh đầu ra mỗi giai đoạn | Cấu trúc khối |

<!--en:b851f020-->
| ResNet-18 (:numref:`sec_resnet`) | 2, 2, 2, 2 | 64, 128, 256, 512 | hai tích chập cỡ $3 \times 3$ |

<!--en:17d80dc6-->
| ResNet-50 :cite:`He.Zhang.Ren.ea.2016` | 3, 4, 6, 3 | 256, 512, 1024, 2048 | cổ chai $1 \times 1$, $3 \times 3$, $1 \times 1$ |

<!--en:2c183258-->
| ResNeXt-50 (:numref:`subsec_resnext`) | 3, 4, 6, 3 | 256, 512, 1024, 2048 | cổ chai chia 32 nhóm |

<!--en:d4ff45dc-->
| ConvNeXt-T (:numref:`sec_convnext`) | 3, 3, 9, 3 | 96, 192, 384, 768 | tích chập theo chiều sâu $7 \times 7$, cổ chai đảo ngược |

<!--en:147fcec6-->
Không gian thiết kế *AnyNet* của :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` khóa chặt khuôn mẫu vĩ mô này trong khi để tự do các siêu tham số giai đoạn (:numref:`fig_anynet_full`). Phần gốc của nó là một phép tích chập đơn cỡ $3 \times 3$ sải bước 2 xuất ra $c_0 = 32$ kênh, nối tiếp bởi chuẩn hóa theo batch và ReLU (đọc ảnh RGB trên ImageNet và một kênh thang xám duy nhất trên Fashion-MNIST). Phần thân gồm bốn giai đoạn, trong đó giai đoạn $i$ xếp chồng $d_i$ khối ResNeXt (:numref:`fig_resnext_block`): một phép tích chập cỡ $1 \times 1$ chiếu $c_i$ kênh xuống $c_i / b_i$, một phép tích chập theo nhóm cỡ $3 \times 3$ xử lý từng nhóm rộng $g_i$ kênh, và phép tích chập cỡ $1 \times 1$ thứ hai khôi phục lại $c_i$ kênh, kèm chuẩn hóa theo batch sau mọi tích chập và một nhánh tắt phần dư. (Lưu ý ký hiệu của bài báo: $b_i$ là *tỷ số nén cổ chai*, nên độ rộng cổ chai từng ký hiệu là $b$ ở :numref:`subsec_resnext` nay bằng $c_i / b_i$.) Khối mở đầu mỗi giai đoạn chia đôi độ phân giải không gian bằng sải bước 2 và chiếu nhánh tắt qua phép tích chập cỡ $1 \times 1$ sải bước 2. Phần đầu gồm gộp trung bình toàn cục và bộ phân loại tuyến tính.

<!--en:de87ac6d-->
![Không gian thiết kế AnyNet: gồm một phần gốc, phần thân bốn giai đoạn và một phần đầu. Giai đoạn $\mathit{i}$ lặp lại khối ResNeXt $\mathit{d_i}$ lần; khối đầu tiên của mỗi giai đoạn chia đôi độ phân giải. Các chú thích ghi số kênh và độ phân giải sau từng thành phần ứng với đầu vào cỡ $\mathit{r} \times \mathit{r}$; phần đầu xuất ra $\mathit{n}$ điểm số lớp. Bốn lựa chọn tự do ở mỗi giai đoạn là chiều sâu $\mathit{d_i}$, độ rộng $\mathit{c_i}$, độ rộng nhóm $\mathit{g_i}$ và tỷ số cổ chai $\mathit{b_i}$.](../img/arch-anynet.svg)

<!--en:543f804e-->
Như vậy mỗi giai đoạn mở ra bốn bậc tự do: chiều sâu $d_i$, độ rộng đầu ra $c_i$, tỷ số cổ chai $b_i \geq 1$ và *độ rộng nhóm* $g_i$ (số kênh trong mỗi nhóm; đừng nhầm với *số lượng nhóm* $g$ ở :numref:`subsec_resnext`, vốn vẫn là ý nghĩa của đối số `groups` trong `d2l.ResNeXtBlock`). Tính trên bốn giai đoạn, 16 con số tự do này (lấy mẫu chiều sâu tới 16, độ rộng tới 1024 theo bội số của 8, tỷ số cổ chai thuộc $\{1, 2, 4\}$ và độ rộng nhóm lũy thừa của hai tới 32) bao trùm xấp xỉ $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 2 \times 10^{18}$ kiến trúc ứng viên: không thể liệt kê vét cạn, nhưng lại cực kỳ dễ lấy mẫu ngẫu nhiên. Trên đầu vào ImageNet cỡ $224 \times 224$, phần gốc cùng bốn giai đoạn thực hiện năm lần chia đôi không gian, kết thúc tại $224 / 2^5 = 7 \times 7$.

<!--en:8c3a694a-->
### Lập trình AnyNet

<!--en:257d0a51-->
Để khám phá không gian này bằng mã nguồn, ta xây dựng hàm tạo `AnyNet` tổng quát điều khiển bằng danh sách bộ tham số giai đoạn, bắt đầu từ phần gốc ba tầng.

<!--en:0bd64da6-->
Mỗi giai đoạn xếp chồng `depth` thể hiện của `d2l.ResNeXtBlock` (:numref:`subsec_resnext`) tham số hóa bởi độ rộng đầu ra $c_i$, số lượng nhóm và `bot_mul` $= 1/b_i$ (sao cho độ rộng nhóm bằng $(c_i/b_i)/\text{groups}$), trong đó sải bước 2 chỉ áp dụng ở khối mở đầu giai đoạn.

<!--en:f1c5f25e-->
Lắp ghép phần gốc, các giai đoạn ứng với từng mục `(depth, num_channels, groups, bot_mul)` trong `arch` cùng phần đầu gộp toàn cục sẽ hoàn thiện `AnyNet`. Giống như ở :numref:`sec_resnet`, toàn bộ trọng số tích chập và tuyến tính dùng khởi tạo He (:numref:`subsec_he_init`), và các tầng tích chập đứng trước chuẩn hóa theo batch đều bỏ hệ số điều chỉnh.

<!--en:8b298540-->
Vì mọi mô hình lấy mẫu từ một không gian thiết kế đều phải được đánh giá dưới cùng một quy trình huấn luyện nghiêm ngặt, ta gắn trực tiếp bộ tối ưu vào `AnyNet` – bám sát quy trình của :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` (cũng là Công thức A ở :numref:`sec_training_recipes`): SGD có động lượng 0.9 (:numref:`sec_efficient_cnns`, :numref:`chap_optimization`), suy giảm trọng số gắn kèm (:numref:`sec_weight_decay`) và lịch trình dùng chung toàn chương `d2l.cosine_warmup` (:numref:`sec_alexnet`, khởi động trong 10% số bước đầu của `num_steps` lên `lr` rồi suy giảm nửa cosin về không). Trong khi bài báo đặt suy giảm trọng số bằng $5 \times 10^{-5}$ cho 100 epoch ImageNet, với các đợt chạy Fashion-MNIST ngắn hơn tại đây ta dùng $10^{-3}$, giá trị cho kết quả tinh chỉnh tốt nhất trên `RegNetX32` (:numref:`subsec_regnet`) đồng thời hoạt động tốt ngang ngửa trên `ResNet18`.

<!--en:6d5b44d4-->
Đối số `weight_decay` của bộ tối ưu Keras co trực tiếp trọng số bên ngoài bộ đệm động lượng. `CoupledSGD`, giống như ở :numref:`sec_training_recipes`, cộng thẳng số hạng suy giảm vào gradient.

<!--en:b1969d0f-->
## So sánh các không gian thiết kế

<!--en:14c71ec1-->
Làm thế nào để so sánh hai không gian thiết kế khổng lồ mà không cần tìm ra kiến trúc đơn lẻ tốt nhất trong bất kỳ không gian nào? :citet:`radosavovic2019network` dựa trên bốn giả định làm việc để một mẫu vừa phải gồm các mô hình huấn luyện ngắn hạn có thể đại diện trung thực cho cả không gian:

<!--en:be3dded9-->
1. **Nguyên lý tốt rất dồi dào.** Có rất nhiều mạng thỏa mãn các quy tắc thiết kế đúng đắn cùng đạt kết quả tốt (có nhiều cây kim tốt trong đống rơm), do đó tối ưu hóa cả một *phân phối* kiến trúc là việc hoàn toàn có ý nghĩa.

<!--en:a3a3da84-->
1. **Thứ hạng chạy ngắn hạn bảo toàn được sang dài hạn.** Độ chính xác kiểm định sau một đợt huấn luyện ngắn tương quan chặt với độ chính xác khi hội tụ hoàn toàn (cho phép dùng các lượt chạy 10 epoch trên ImageNet trong bài báo và 1 epoch trên Fashion-MNIST bên dưới).

<!--en:d4635cf1-->
1. **Phát hiện ở quy mô nhỏ ngoại suy được lên quy mô lớn.** Những quy tắc khám phá tại ngân sách tính toán thấp vẫn tiếp tục đúng khi phóng lớn lên mô hình quy mô lớn (được kiểm chứng ở quy mô lớn vào cuối quy trình).

<!--en:fe4e9df4-->
1. **Các nhân tố thiết kế gần như tách rời nhau.** Từng ràng buộc cấu trúc riêng lẻ có thể được đánh giá tuần tự mà không vướng tương tác ẩn nghiêm trọng.

<!--en:545673bb-->
Không giả định nào trong bốn giả định trên được bảo đảm đúng tiên nghiệm (giả định thứ hai và thứ ba đặc biệt mạnh), và phần bài tập cuối mục sẽ kiểm tra trực tiếp chúng ở quy mô nhỏ.

<!--en:76c030ba-->
Chấp nhận các giả định này, ta rút ngẫu nhiên $n$ mạng từ một không gian, huấn luyện ngắn hạn từng mạng rồi ghi lại lỗi kiểm định $e_1, \ldots, e_n$. *Hàm phân phối tích lũy thực nghiệm* (CDF) cho biết tại mỗi ngưỡng lỗi $e$, có bao nhiêu phần mô hình lấy mẫu đạt mức lỗi không vượt quá $e$:

<!--en:ddfa313d-->
Đường cong CDF càng vươn cao và dịch sang trái thì không gian đó càng giàu những mạng chính xác. Khi đường CDF của không gian này nằm cao hơn đồng đều so với không gian kia, một mô hình rút ngẫu nhiên từ không gian thứ nhất sẽ vượt qua mọi ngưỡng lỗi với xác suất cao hơn – ngay cả khi mô hình đơn lẻ tốt nhất của cả hai không gian tình cờ trùng nhau.

<!--en:1d6667d3-->
Qua lăng kính đó, :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` lấy mẫu 500 mạng mỗi không gian quanh mức 400 triệu phép nhân-cộng (400 MFLOP), huấn luyện từng mạng 10 epoch trên ImageNet và vẽ các đường CDF thu được ở :numref:`fig_regnet-fig`, siết chặt dần không gian tự do AnyNetX$_A$ từng quy tắc một. Dùng chung một tỷ số cổ chai $b$ qua cả bốn giai đoạn (AnyNetX$_B$) rồi dùng chung một độ rộng nhóm $g$ (AnyNetX$_C$) giữ nguyên phân phối lỗi (lỗi trung bình khoảng 49%) – tự thân điều này đã là thắng lợi lớn vì loại bỏ được 6 trong 16 siêu tham số tự do mà không mất chút độ chính xác nào. Bước đột phá ngoạn mục đến từ việc ràng buộc *độ rộng các giai đoạn*: yêu cầu độ rộng không giảm ($c_{i+1} \geq c_i$) cắt phăng lỗi trung bình quần thể đi trọn sáu điểm xuống còn khoảng 43%, trong khi giữ độ rộng hằng định hoặc giảm dần làm lỗi trung bình tụt xuống 56% và 63%. Yêu cầu thêm chiều sâu không giảm ($d_{i+1} \geq d_i$) gọt tiếp nửa điểm nữa trong khi chiều sâu hằng định hoặc giảm dần đều tụt lại phía sau.

<!--en:f3c273f3-->
![Hàm CDF lỗi của các không gian thiết kế, tái bản từ :citet:`Radosavovic.Kosaraju.Girshick.ea.2020`: lấy mẫu 500 mạng từ mỗi không gian, mỗi mạng huấn luyện 10 epoch trên ImageNet ở mức khoảng 400 triệu phép nhân-cộng. Chú giải ghi lỗi top-1 nhỏ nhất và trung bình tính theo phần trăm; $w_i$ là ký hiệu trong bài báo cho độ rộng $c_i$. Hàng trên: dùng chung một tỷ số cổ chai cho mọi giai đoạn (AnyNetX$_B$) so với không ràng buộc (AnyNetX$_A$), rồi dùng chung thêm cả độ rộng nhóm (AnyNetX$_C$). Hàng dưới: độ rộng tăng dần, giữ bằng nhau hoặc giảm dần qua các giai đoạn; sau đó xét chiều sâu biến thiên tương tự bên trong không gian có độ rộng tăng dần (AnyNetX$_D$).](../img/regnet-fig.png)

<!--en:01ed24d5-->
Vì các quy tắc thực nghiệm luôn phụ thuộc vào tập dữ liệu, ngân sách tính toán và kiểu khối, rất đáng để ta áp dụng đúng phương pháp luận quần thể này lên Fashion-MNIST cho quy tắc mạnh nhất: độ rộng tăng dần so với độ rộng giảm dần. Ta định nghĩa hai không gian hai giai đoạn dùng phần gốc 32 kênh và các khối ResNeXt ($b = 1$, độ rộng nhóm 16), lấy mẫu chiều sâu giai đoạn $d_i \in \{1, \ldots, 8\}$ cùng độ rộng $c_i \in \{16, 32, \ldots, 256\}$ thỏa $c_1 < c_2$ ở không gian thứ nhất và $c_1 > c_2$ ở không gian thứ hai. Giống hệt bài báo gốc, ta cân bằng ngân sách tính toán bằng cách kiểm đếm tổng số phép nhân-cộng qua phần gốc, mọi khối và mọi nhánh tắt có phép chiếu (:numref:`sec_alexnet`).

<!--en:a3bf3cf4-->
Để rút một mô hình ứng viên, ta lấy mẫu hai chiều sâu cùng hai độ rộng phân biệt, sắp xếp độ rộng theo ràng buộc của không gian đó, rồi chỉ chấp nhận mẫu nếu số phép nhân-cộng nằm trong phạm vi 20% quanh ngân sách 112M trên mỗi ảnh cỡ $96 \times 96$ (khớp với mô hình `RegNetX32` sẽ huấn luyện ở :numref:`subsec_regnet`).

<!--en:150c4d5a-->
Ở cùng ngân sách tính toán, các mô hình có độ rộng giảm dần dồn số kênh cho những bản đồ độ phân giải cao ở đầu mạng rồi thu hẹp lại ở phía đỉnh. Bên dưới, ta huấn luyện từng kiến trúc lấy mẫu được trong một epoch (bằng một phần mười đợt chạy đầy đủ ở :numref:`subsec_regnet`) bằng bộ tối ưu của `AnyNet` và ghi lại lỗi kiểm định.

<!--en:090eb88b-->
Ta lấy mẫu và huấn luyện 12 mô hình cho mỗi không gian (tổng cộng 24 lượt chạy một epoch).

<!--en:0a3a9764-->
Vẽ hàm CDF thực nghiệm :eqref:`eq_edf` tạo ra đường bậc thang nhảy từng bước $1/n$ tại mỗi giá trị lỗi kiểm định đã sắp xếp.

<!--en:bab61b88-->
Tại đây, hai đường CDF chồng lấp lên nhau phần lớn: qua các lần lấy mẫu lặp lại, lỗi trung bình xoay quanh mức 12% và chỉ chênh nhau chưa đầy một điểm phần trăm (thường nghiêng nhẹ về phía độ rộng tăng dần), trong khi những mô hình tốt nhất ở cả hai không gian đều đỗ quanh mức 11%. Một ràng buộc từng đem lại hai mươi điểm lỗi trung bình trọn vẹn trên ImageNet nay co lại chưa tới một điểm trên Fashion-MNIST – quá nhỏ để 12 mẫu mỗi không gian tách bạch rõ ràng. Đó là một kết quả tỉnh táo và giàu tính gợi mở: trên tập dữ liệu mười lớp đơn giản mà hầu như mạng tích chập hợp lý nào cũng chạm khoảng 88% ngay sau một epoch, các ràng buộc kiến trúc không còn nhiều dư địa để phân tách các quần thể. Quy tắc thiết kế không bao giờ là định luật vạn năng bất biến; biên độ tác động của chúng phụ thuộc trực tiếp vào độ phức tạp của bài toán nơi chúng được phát hiện.

<!--en:e3803591-->
## RegNet

<!--en:0fc767f0-->
### Nguyên tắc thiết kế

<!--en:c3b3c8cc-->
Kết hợp các ràng buộc trụ vững từ ImageNet sẽ định nghĩa không gian thiết kế gọn nhẹ AnyNetX$_E$:

<!--en:079fb53d-->
* dùng chung một tỷ số cổ chai $b$ duy nhất qua mọi giai đoạn;

<!--en:186bb35a-->
* dùng chung một độ rộng nhóm $g$ duy nhất qua mọi giai đoạn;

<!--en:bf4495e3-->
* độ rộng các giai đoạn không giảm, $c_{i} \leq c_{i+1}$;

<!--en:948823d2-->
* chiều sâu các giai đoạn không giảm, $d_{i} \leq d_{i+1}$.

<!--en:7612532d-->
Khảo sát nhóm mạng đạt hiệu quả cao nhất bên trong AnyNetX$_E$ hé lộ thêm một quy luật nổi bật nữa. Đánh chỉ số các khối nối tiếp nhau theo $j = 0, 1, \ldots$ từ dưới lên trên, độ rộng khối tối ưu bám theo một đường dốc tuyến tính đơn giản:

<!--en:76ca4139-->
được tham số hóa bởi độ rộng ban đầu $u_0$ và hệ số góc $a > 0$. Vì mọi khối nằm trong cùng một giai đoạn phải dùng chung một độ rộng, RegNet lượng tử hóa từng $u_j$ lên một lưới cấp số nhân (rất giống quy luật nhân đôi độ rộng ở các mạng thiết kế thủ công trong :numref:`tab_hand_designed_stages`), gom các khối liên tiếp cùng khớp vào một mức độ rộng lượng tử hóa thành một giai đoạn để tạo nên hình bậc thang gọn gàng. :numref:`fig_regnet_staircase` minh họa đường bậc thang của một mạng RegNet, và bài :exref:`ex_cnn-design-quantized-widths` mời bạn tự tính cho một mạng khác. Đáng ngạc nhiên là các tác giả cũng phát hiện rằng $b = 1$ (hoàn toàn không nén cổ chai nội bộ) nhất quán vượt qua cấu trúc cổ chai $b = 4$ của ResNet-50 và ResNeXt-50. Kết hợp độ rộng tuyến tính lượng tử hóa với $b = 1$ định hình nên họ *RegNetX*, thu gọn 16 thông số giai đoạn tùy ý xuống chỉ còn vài tham số dễ diễn giải ứng với mỗi mức ngân sách tính toán.

<!--en:622424c3-->
![Độ rộng tuyến tính lượng tử hóa của RegNetX-200MF gồm 13 khối. Độ rộng của từng khối trên đường dốc tuyến tính $u_j = u_0 + a j$ (các chấm tròn) được kéo khớp vào mức gần nhất trên lưới cấp số nhân $u_0, u_0 m, u_0 m^2, \ldots$ (các đường nét đứt), và những khối liên tiếp nằm cùng một mức hợp thành một giai đoạn. Với $u_0 = 24$, $a = 36.44$ và $m = 2.49$, quy tắc này sinh ra bốn giai đoạn có chiều sâu 1, 1, 4 và 7 với độ rộng lần lượt là 24, 56, 152 và 368 kênh sau khi làm tròn về bội số của 8.](../img/arch-regnet-staircase.svg)

<!--en:cd355eb5-->
### RegNetX32 trên Fashion-MNIST

<!--en:b4a7cf95-->
Bây giờ ta xây dựng một mạng gọn nhẹ theo phong cách RegNet tuân thủ đúng các quy tắc trên và đối chiếu trực tiếp với ResNet-18. Vì ảnh Fashion-MNIST cỡ $96 \times 96$ vốn được phóng mẫu từ ảnh nhỏ cỡ $28 \times 28$, chạy đủ bốn giai đoạn (năm lần chia đôi) sẽ bóp các giai đoạn cuối xuống lưới tí hon cỡ $6 \times 6$ và $3 \times 3$; do đó ta dùng hai giai đoạn vận hành tại $24 \times 24$ và $12 \times 12$ (bài :exref:`ex_cnn-design-four-stages` sẽ thử nghiệm bốn giai đoạn). Phía sau phần gốc 32 kênh, ta chọn chiều sâu và độ rộng tăng dần (giai đoạn 1 có $d_1 = 4$, $c_1 = 64$ và giai đoạn 2 có $d_2 = 6$, $c_2 = 160$) đi cùng $b = 1$ và độ rộng nhóm chung $g = 16$ (tạo $64/16 = 4$ nhóm và $160/16 = 10$ nhóm). Một tầng tích chập ở gốc, mười khối ba tầng và một bộ phân loại tuyến tính cộng lại vừa tròn 32 tầng, tạo nên `RegNetX32`.

<!--en:86f84044-->
Kiểm tra `layer_summary` xác nhận độ phân giải không gian hạ bậc gọn gàng theo $96 \to 48 \to 24 \to 12$ khi chiều sâu kênh mở rộng.

<!--en:3e8d7f3c-->
Kiểm đếm phép tính giống như ở :numref:`sec_alexnet`, `RegNetX32` thực thi 112 triệu phép nhân-cộng trên mỗi ảnh cỡ $96 \times 96$ – ít hơn gần ba lần so với 319 triệu của ResNet-18.

<!--en:5c0758b0-->
Ta hãy huấn luyện `RegNetX32` trên Fashion-MNIST cỡ $96 \times 96$ trong 10 epoch với kích thước batch 128 bằng bộ tối ưu SGD có động lượng của `AnyNet` ở tốc độ học đỉnh 0.1 (khởi động trong một epoch).

<!--en:8a4c475c-->
Ngay khi đợt huấn luyện 10 epoch hoàn tất, ta gọi `d2l.num_params(model)` để báo cáo tổng số tham số của `RegNetX32` bên cạnh độ chính xác kiểm định cuối cùng `trainer.history["val_acc"][-1]`.

<!--en:0be8cdc7-->
Để phép so sánh được kiểm soát chặt chẽ tuyệt đối, ta huấn luyện ResNet-18 dưới đúng bộ tối ưu `AnyNet` đó. Vì ResNet-18 chia sẻ cùng cấu trúc gốc–thân–đầu, ta chỉ việc kế thừa từ `AnyNet` rồi ghi đè `stem` và `stage` bằng `d2l.Residual` (:numref:`sec_resnet`), truyền `(depth, width, stride)` cho từng giai đoạn.

<!--en:a941e187-->
Bây giờ ta huấn luyện `ResNet18` trên đúng tập dữ liệu đó trong 10 epoch.

<!--en:85bd46bd-->
Như trên, ta in `d2l.num_params(model)` cùng độ chính xác kiểm định cuối cùng `trainer.history["val_acc"][-1]` để đối chiếu trực tiếp `ResNet18` với `RegNetX32`.

<!--en:f652903e-->
Cả hai kiến trúc đều cán đích gần 94% độ chính xác kiểm định (93.7–94.2% qua các lần chạy), thế nhưng `RegNetX32` chỉ dùng 519 658 tham số so với 11 175 370 của ResNet-18 – chưa tới 5% số trọng số và chỉ bằng một phần ba số phép nhân-cộng (112M so với 319M). Ba sắc thái thực tế giúp đặt kết quả này vào đúng bối cảnh:

<!--en:77157e85-->
1. **Sự gắn kết giữa kiến trúc và bộ tối ưu:** Dưới SGD thuần không có động lượng hay suy giảm trọng số (:numref:`sec_resnet`), `RegNetX32` tụt xuống khoảng 91% trong khi ResNet-18 vẫn đạt khoảng 93%; `RegNetX32` chỉ bắt kịp khi chạy đúng quy trình có động lượng và suy giảm trọng số mà không gian RegNet từng dùng để hiệu chuẩn.

<!--en:d62d4759-->
2. **Trần của tập dữ liệu:** Phóng lớn lên các mô hình RegNet bốn giai đoạn (RegNetX-400MF, -800MF, -1.6GF; 4.8–8.3M tham số) cũng chững lại ngay tại cùng bức trần 93–94% trên Fashion-MNIST.

<!--en:4c1a0c24-->
3. **Số phép tính số học so với độ trễ thực trên GPU:** Một epoch của `RegNetX32` chạy lâu gấp khoảng $1.5\times$ so với ResNet-18 dù chỉ thực hiện một phần ba số phép nhân-cộng. Số phép nhân-cộng chỉ đếm lượng số học chứ không đếm thời gian (:numref:`sec_efficient_cnns`): `RegNetX32` sâu gần gấp đôi, và hàng loạt tầng tích chập theo nhóm hẹp của nó ghi ra lượng kích hoạt mỗi ảnh nhiều gấp khoảng $2.5\times$, nên chính lưu lượng bộ nhớ chứ không phải số học mới ấn định nhịp độ chạy. Nhóm tác giả RegNet cũng ghi nhận điều tương tự trên ImageNet :cite:`Radosavovic.Kosaraju.Girshick.ea.2020`: thời gian chạy trên GPU bám theo tổng kích hoạt chặt hơn nhiều so với số phép nhân-cộng, các mô hình RegNetX huấn luyện và suy luận nhanh xấp xỉ những mạng ResNet có cùng lượng kích hoạt, và ở mức phép nhân-cộng tương đương thì RegNet chạy nhanh hơn tới $5\times$ so với EfficientNet (vốn có kích hoạt tăng tuyến tính theo phép nhân-cộng).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:8710da22-->
So sánh *các không gian thiết kế* chuyển trọng tâm phân tích kiến trúc từ những ước lượng điểm đơn lẻ sang phân phối lỗi trên cả quần thể lấy mẫu từ một khuôn mẫu tham số hóa (`AnyNet`). Qua 500 mẫu ImageNet huấn luyện ngắn hạn cho mỗi không gian, việc ràng buộc chung một tỷ số cổ chai $b$ và độ rộng nhóm $g$ xuyên suốt các giai đoạn không gây thiệt hại nào, trong khi áp đặt độ rộng giai đoạn không giảm ($u_j = u_0 + a j$ lượng tử hóa thành bậc thang) cùng chiều sâu không giảm kéo lỗi trung bình quần thể từ 49% xuống 43%, khai sinh họ RegNetX. Trên Fashion-MNIST, `RegNetX32` sánh ngang mức độ chính xác khoảng 94% của ResNet-18 với chưa đầy 5% số tham số và một phần ba số phép nhân-cộng. Khép lại toàn bộ chương, một tập nhỏ các nguyên thủy cấu trúc cốt lõi (khối lặp lại, chuẩn hóa kích hoạt và nhánh tắt phần dư) cùng kỷ luật tách bạch phần cải thiện nhờ kiến trúc khỏi phần cải thiện nhờ công thức huấn luyện đã tạo nên nền móng của mọi mạng khung xương sống thị giác hiện đại.

<!--en:2294243a-->
## Bài tập

<!--en:fc80b192-->
1. [code] **Bốn giai đoạn ở cùng ngân sách.** `RegNetX32` chỉ dùng hai giai đoạn trên Fashion-MNIST cỡ $96 \times 96$. Hãy mở rộng nó thành bốn giai đoạn như ở :numref:`fig_anynet_full`, giữ độ rộng và chiều sâu không giảm qua các giai đoạn đồng thời giữ tổng số tham số chênh lệch không quá 10% so với `RegNetX32`. Hãy so sánh độ chính xác kiểm định và thời gian mỗi epoch với `RegNetX32`, cũng như nêu rõ độ phân giải không gian của bản đồ đặc trưng tại từng giai đoạn trong bốn giai đoạn.
   :exlabel:`ex_cnn-design-four-stages`

<!--en:a971943b-->
1. **Độ rộng tuyến tính lượng tử hóa.** :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` tham số hóa độ rộng các khối của một mạng gồm $d$ khối theo đường dốc tuyến tính $u_j = u_0 + a\, j$ ($j = 0, \ldots, d-1$) ở :numref:`subsec_regnet`, sau đó kéo khớp từng khối vào lưới cấp số nhân có công bội $m$:
   $$s_j = \operatorname{round}\left(\frac{\log(u_j / u_0)}{\log m}\right), \qquad \tilde{u}_j = u_0\, m^{s_j},$$
   gom các khối có cùng $\tilde{u}_j$ thành một giai đoạn duy nhất.
    1. :numref:`fig_regnet_staircase` minh họa kết quả của RegNetX-200MF. Hãy lặp lại phép tính cho RegNetX-400MF có $d = 22$, $u_0 = 24$, $a = 24.48$ và $m = 2.54$ (ký hiệu $w_0, w_a, w_m$ trong bài báo): tính số lượng giai đoạn, chiều sâu $d_i$ của từng giai đoạn và độ rộng các giai đoạn sau khi làm tròn về bội số gần nhất của 8.
    1. Số lượng giai đoạn và xấp xỉ bậc thang $\tilde{u}_j \approx u_j$ biến đổi như thế nào khi $m \to 1$ so với khi $m$ trở nên rất lớn?
    1. Những độ rộng giai đoạn đã làm tròn nào ở câu (a) không chia hết cho độ rộng nhóm dùng chung $g = 16$, và cần điều chỉnh chúng ra sao?
   :exlabel:`ex_cnn-design-quantized-widths`

<!--en:ae53ac4a-->
1. [code] **RegNetY (bổ sung Squeeze-and-Excitation).** RegNetY chèn cổng nén-và-kích-thích `SE` (:numref:`subsec_se`, với tỷ số rút gọn $r = 4$) vào mọi `ResNeXtBlock` ngay sau phép tích chập theo nhóm cỡ $3 \times 3$ :cite:`Radosavovic.Kosaraju.Girshick.ea.2020`.
    1. Hãy xây dựng `RegNetY32` theo đúng cấu hình giai đoạn của `RegNetX32`. Hãy dự đoán số lượng tham số tăng thêm bằng công thức $2c^2/r$ rồi kiểm chứng với `d2l.num_params`.
    1. Hãy huấn luyện `RegNetY32` trên Fashion-MNIST cỡ $96 \times 96$ và so sánh độ chính xác kiểm định cùng thời gian mỗi epoch với `RegNetX32`. Vì sao `SE` làm tăng thời gian thực chạy đo được dù gần như không cộng thêm phép nhân-cộng nào?
   :exlabel:`ex_cnn-design-regnety`

<!--en:832b94b8-->
1. [code] **Phá vỡ các quy tắc RegNet.** ● Hãy lập trình ba biến thể của `RegNetX32` có tổng số tham số xấp xỉ tương đương, trong đó mỗi biến thể vi phạm đúng một quy tắc của AnyNetX$_E$ (:numref:`subsec_regnet`): (i) chiều sâu giai đoạn giảm dần ($d_1 > d_2$), (ii) độ rộng nhóm không bằng nhau giữa các giai đoạn, và (iii) tỷ số nén cổ chai $b_i > 1$ thay đổi giữa các giai đoạn. Hãy huấn luyện mỗi biến thể ba lần trên Fashion-MNIST, đối chiếu với `RegNetX32` và so sánh kết quả của bạn với các đường CDF quần thể ở :numref:`fig_regnet-fig`. Vì sao việc chỉ thử nghiệm một mạng chọn tay cho mỗi kiểu vi phạm lại cung cấp bằng chứng yếu hơn nhiều so với việc so sánh hai hàm CDF thực nghiệm?
   :exlabel:`ex_cnn-design-vionet`

<!--en:3c984cf9-->
1. [extended] **Không gian thiết kế ConvNeXt.** ● Hãy xây dựng một không gian thiết kế AnyNet hai giai đoạn sử dụng `ConvNeXtBlock` (:numref:`sec_convnext`, bổ sung tỷ số mở rộng $t \in \{2, 4\}$ làm đối số) đi cùng phần gốc và các tầng giảm mẫu của `ConvNeXt`, lấy mẫu chiều sâu giai đoạn $d_i \in \{1, 2, 4\}$ và độ rộng $c_i \in \{32, 64, 128\}$.
    1. Trong bốn bậc tự do mỗi giai đoạn của AnyNet ($d_i, c_i, g_i, b_i$), những tham số nào có đại lượng tương ứng trực tiếp trong `ConvNeXtBlock`, và những tham số nào đã bị cố định bởi tính tách biệt theo chiều sâu?
    1. Hãy lấy mẫu 16 mạng từ không gian không ràng buộc, 16 mạng dùng chung tỷ số mở rộng $t_1 = t_2$, và 16 mạng áp đặt $c_1 \le c_2$ cùng $d_1 \le d_2$. Hãy huấn luyện mỗi mạng 2 epoch trên Fashion-MNIST cỡ $96 \times 96$, vẽ ba đường CDF lỗi thực nghiệm :eqref:`eq_edf` và kiểm tra xem những nguyên tắc nào của RegNet vẫn chuyển giao sang khối ConvNeXt.
   :exlabel:`ex_cnn-design-convnext-space`

<!--en:31f866eb-->
[Thảo luận](https://d2l.discourse.group/t/7462)

<!--en:d418b2a7-->
[Thảo luận](https://d2l.discourse.group/t/7463)

<!--en:d1c5dfb3-->
[Thảo luận](https://d2l.discourse.group/t/8738)

<!--en:0e4642d5-->
[Thảo luận](https://d2l.discourse.group/t/18009)

<!--en:ab210935-->
Không gian thiết kế mạng tích chập (RegNet)<br>**khuôn mẫu AnyNet · CDF lỗi quần thể · tinh lọc không gian tuần tự · độ rộng tuyến tính lượng tử hóa · RegNetX32**

<!--en:31761307-->
::: {.slide title="Từ các mô hình thiết kế tay sang không gian thiết kế quần thể"}

<!--en:a5c18c67-->
[Động lực và giới hạn của tìm kiếm đơn mô hình]{.kicker}

<!--en:148aec12-->
- **Giới hạn của tìm kiếm điểm:** Tinh chỉnh tay và NAS mò tìm một mô hình đơn lẻ ở một mức ngân sách giữa đống rơm $1.8 \times 10^{18}$ cấu hình, đẻ ra những dãy độ sâu khó hiểu như $(3,4,6,3)$ hay $(3,3,9,3)$.

<!--en:87454ec3-->
- **Chưng cất không gian thiết kế (RegNet, Radosavovic và cộng sự, 2020):** Lấy mẫu $n=500$ mô hình cho mỗi không gian tham số hóa rồi đối chiếu các hàm CDF lỗi thực nghiệm $\hat{F}(e)$ nhằm tìm ra những quy tắc cấu trúc đơn giản khái quát hóa xuyên suốt mọi chế độ FLOP.

<!--en:275ed874-->
::: {.slide title="Không gian thiết kế AnyNet: 16 bậc tự do"}

<!--en:9610a108-->
[Khuôn mẫu không ràng buộc]{.kicker}

<!--en:5ae161b3-->
Khuôn mẫu *AnyNet* cố định bố cục vĩ mô gốc–thân–đầu trong khi để tự do bốn siêu tham số ở từng giai đoạn trong bốn giai đoạn $(i = 1, 2, 3, 4)$:

<!--en:5518916a-->
- **Cố định phần gốc và đầu:** Gốc cỡ $3\times 3$ sải bước 2 ($c_0 = 32$ kênh, BN, ReLU) và đầu gồm gộp trung bình toàn cục + tầng tuyến tính.

<!--en:8799cfe4-->
- **Bốn con số tự do mỗi giai đoạn ($d_i, c_i, b_i, g_i$):** Giai đoạn $i$ xếp chồng $d_i$ khối ResNeXt (§{sec_resnet}) với số kênh đầu ra $c_i$, tỷ số nén cổ chai $b_i \in \{1, 2, 4\}$ (nên độ rộng cổ chai là $c_i / b_i$) và *độ rộng nhóm* $g_i \in \{1, 2, \ldots, 32\}$ (nên số lượng nhóm là $(c_i / b_i)/g_i$).

<!--en:edc510e6-->
- **$1.8 \times 10^{18}$ mô hình ứng viên:** Lấy mẫu $d_i \le 16$ và $c_i \le 1024$ (bội số của 8) tạo ra $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 1.8 \times 10^{18}$ kiến trúc phân biệt.

<!--en:eed2b063-->
::: {.slide title="Lập trình khung xương sống tham số hóa AnyNet"}

<!--en:30e13891-->
[Khuôn mẫu mã nguồn mô-đun]{.kicker}

<!--en:82957f13-->
Trong `AnyNet`, mỗi giai đoạn được đặc tả bởi một bộ 4 phần tử `(depth, num_channels, groups, bot_mul)` với `bot_mul` $= 1/b_i$, và khối mở đầu của mỗi giai đoạn giảm mẫu bằng `strides=2`:

<!--en:9cf07d72-->
::: {.slide title="So sánh các không gian thiết kế qua hàm CDF lỗi thực nghiệm"}

<!--en:2c0f30e4-->
[Phương pháp luận thống kê]{.kicker}

<!--en:3f9ed38f-->
- **Trội ngẫu nhiên:** Nếu đường $\hat{F}_1(e)$ nằm phía trên và lệch về bên trái so với $\hat{F}_2(e)$ thì một mạng lấy ngẫu nhiên từ không gian 1 sẽ đạt lỗi thấp hơn bất kỳ ngưỡng $e$ nào với xác suất cao hơn.

<!--en:b12ae4d6-->
- **Góc nhìn quần thể:** Đánh giá toàn bộ phân phối của các kiến trúc hợp lệ thay vì chỉ nhìn những điểm cực trị đơn lẻ đầy nhiễu.

<!--en:d4f49cf3-->
::: {.slide title="Tinh lọc không gian thiết kế: từ AnyNetXA đến AnyNetXE"}

<!--en:f9f0dc24-->
[Bằng chứng quần thể trên ImageNet]{.kicker}

<!--en:1dcfb984-->
Lấy mẫu $n = 500$ mô hình mỗi không gian ở ngân sách $\approx 400\text{M}$ phép nhân-cộng (huấn luyện 10 epoch ImageNet) chưng cất ra bốn quy tắc cấu trúc:

<!--en:11e7c4b7-->
- **$\text{AnyNetX}_A \to \text{AnyNetX}_B$ (dùng chung $b_i = b$):** Ràng buộc chung một tỷ số cổ chai qua mọi giai đoạn giữ nguyên đường CDF (lỗi trung bình $49.0\% \to 49.2\%$), loại bỏ được 3 núm chỉnh.

<!--en:6b19ae37-->
- **$\text{AnyNetX}_B \to \text{AnyNetX}_C$ (dùng chung $g_i = g$):** Ràng buộc chung một độ rộng nhóm qua mọi giai đoạn cũng giữ nguyên đường CDF ($49.4\%$, loại tiếp 3 núm chỉnh nữa).

<!--en:f07e0462-->
- **$\text{AnyNetX}_C \to \text{AnyNetX}_D$ (độ rộng tăng dần $c_{i+1} \ge c_i$):** Cắt giảm lỗi trung bình tới **6 điểm xuống còn $43.2\%$** (độ rộng thu hẹp $c_{i+1} < c_i$ làm lỗi vọt lên $63.2\%$).

<!--en:2817b177-->
- **$\text{AnyNetX}_D \to \text{AnyNetX}_E$ (chiều sâu tăng dần $d_{i+1} \ge d_i$):** Kéo lỗi trung bình xuống tiếp còn **$42.7\%$** (rút $16 \to 10$ núm chỉnh giai đoạn có ràng buộc).

<!--en:ced90e17-->
::: {.slide title="Kiểm đếm phép nhân-cộng trên một thể hiện AnyNet"}

<!--en:8365710d-->
[Kiểm toán ngân sách FLOP]{.kicker}

<!--en:1aafb36f-->
- **Chi phí tích chập nhóm $3 \times 3$ tuyến tính theo kênh:** Với $b=1$ và độ rộng nhóm $g$, số nhóm $= c/g$, nên tích chập nhóm cỡ $3 \times 3$ có số MAC $= 9 r^2 g c$ mỗi khối.

<!--en:93056b14-->
::: {.slide title="Lấy mẫu các kiến trúc ứng viên có cùng ngân sách tính toán"}

<!--en:f4579ce1-->
[Lấy mẫu bác bỏ quanh mức 112M MAC]{.kicker}

<!--en:f3933ad9-->
Hàm `sample_arch` rút ngẫu nhiên chiều sâu $d_i \in \{1,\ldots,8\}$ cùng các độ rộng phân biệt $c_i \in \{16, 32, \ldots, 256\}$, sắp xếp độ rộng để áp đặt $c_1 < c_2$ (`increasing=True`) hoặc $c_1 > c_2$ (`increasing=False`), và chỉ nhận những mô hình nằm trong khoảng $\pm 20\%$ ngân sách $112\text{M}$ phép nhân-cộng:

<!--en:68553b1e-->
::: {.slide title="Kiểm định độ rộng tăng dần so với giảm dần trên Fashion-MNIST"}

<!--en:d8398283-->
[Thí nghiệm quần thể quy mô nhỏ]{.kicker}

<!--en:6743c5d1-->
Ta lấy mẫu $n = 12$ mạng hai giai đoạn có độ rộng tăng dần ($c_1 < c_2$) và $12$ mạng có độ rộng giảm dần ($c_1 > c_2$) ở ngân sách $112\text{M} \pm 20\%$ phép nhân-cộng, rồi huấn luyện mỗi mạng 1 epoch trên Fashion-MNIST cỡ $96\times 96$:

<!--en:e9af2c80-->
- **Độ nhạy theo độ phức tạp bài toán:** Trong khi ràng buộc $c_{i+1} \ge c_i$ tách biệt trung bình quần thể trên ImageNet tới **20 điểm phần trăm** ($43\%$ so với $63\%$), trên Fashion-MNIST 10 lớp hai đường CDF chỉ lệch nhau **chưa tới 1 điểm phần trăm** (lỗi trung bình $\approx 12\%$, tốt nhất $\approx 11\%$).

<!--en:b1c9f1bd-->
- **Bài học khoa học:** Trên tập ảnh thang xám đơn giản mà hầu như mạng tích chập hợp lý nào cũng đạt $\approx 88\%$ sau một epoch, việc dành nhiều kênh cho giai đoạn đầu độ phân giải cao không làm đói sức chứa ngữ nghĩa ở giai đoạn cuối. Quy tắc thiết kế không bao giờ tách rời khỏi độ phức tạp của dữ liệu.

<!--en:02e53641-->
::: {.slide title="Họ RegNetX: bậc thang độ rộng tuyến tính lượng tử hóa"}

<!--en:7a2d70e6-->
[Từ AnyNetXE tới RegNetX]{.kicker}

<!--en:81bd99ac-->
- **Bậc thang tuyến tính lượng tử hóa:** Độ rộng khối đi theo đường dốc tuyến tính $(u_0, a)$ rồi kéo khớp vào các giai đoạn cấp số nhân $s_j = \operatorname{round}(\log(u_j/u_0)/\log m)$.

<!--en:9d3a264c-->
- **Không nén cổ chai ($b = 1$):** Thu gọn 16 siêu tham số giai đoạn về bộ năm $(d, u_0, a, m, g)$.

<!--en:ecdf1c7f-->
::: {.slide title="Xây dựng RegNetX32 cho Fashion-MNIST"}

<!--en:9bafa7c7-->
[Lập trình RegNetX32]{.kicker}

<!--en:cc240e25-->
Tuân theo các quy tắc RegNetX ($b = 1$, độ rộng nhóm chung $g = 16$, chiều sâu tăng dần $d_1 < d_2$, độ rộng tăng dần $c_1 < c_2$), ta xây dựng mạng `RegNetX32` hai giai đoạn gồm 32 tầng ($1\text{ stem} + (4 + 6) \times 3\text{ block convs} + 1\text{ head} = 32\text{ layers}$):

<!--en:024e1392-->
::: {.slide title="Đo kiểm có đối chứng: RegNetX32 so với ResNet-18"}

<!--en:3078e51d-->
[Bằng chứng thực nghiệm]{.kicker}

<!--en:fa285b89-->
Ta huấn luyện cả `RegNetX32` lẫn `ResNet18` trong 10 epoch trên Fashion-MNIST cỡ $96\times 96$ dưới cùng bộ tối ưu `AnyNet` (SGD có động lượng $0.9$, suy giảm trọng số gắn kèm $10^{-3}$, khởi động tuyến tính 1 epoch lên $\eta_0 = 0.1$ + suy giảm cosin):

<!--en:5fe60df9-->
| Mô hình ($96^2$, 10 ep) | Tham số | Phép nhân-cộng | Độ chính xác kiểm định |

<!--en:b2c62a49-->
| **ResNet-18** (4 giai đoạn) | $11.18\text{M}$ | $319\text{M}$ | $\approx 94.0\%$ |

<!--en:a83336e5-->
| **RegNetX32** (2 giai đoạn) | **$0.52\text{M}$** | **$112\text{M}$** | **$\approx 94.0\%$** |

<!--en:bb08ea48-->
| **RegNetX-400MF..1.6GF** | $4.8\text{--}8.3\text{M}$ | $70\text{--}290\text{M}$ | $93\text{--}94\%$ |

<!--en:8eb721d8-->
- **Ít hơn $21\times$ trọng số, ít hơn $3\times$ MAC:** `RegNetX32` bắt kịp mức độ chính xác $\approx 94\%$ của ResNet-18 với $<5\%$ số tham số.

<!--en:2f9ee3e7-->
::: {.slide title="Kế thừa AnyNet để so sánh công bằng với ResNet-18"}

<!--en:78c9556c-->
[Đường cơ sở cùng quy trình]{.kicker}

<!--en:a0e85c98-->
Vì ResNet-18 dùng chung khuôn mẫu gốc–thân–đầu, ta kế thừa `AnyNet` và ghi đè `stem` cùng `stage` bằng `d2l.Residual` để cả hai mô hình thừa hưởng đúng cùng một bộ tối ưu SGD có động lượng + suy giảm trọng số:

<!--en:30ce10d1-->
::: {.slide title="Ba sắc thái thực tế: bộ tối ưu, trần dữ liệu và độ trễ"}

<!--en:d0da1ad0-->
[Cạm bẫy hệ thống và thực nghiệm]{.kicker}

<!--en:e35aadea-->
- **1. Gắn kết kiến trúc–bộ tối ưu:** Nếu bỏ động lượng và suy giảm trọng số, `RegNetX32` tụt xuống $\approx 91\%$ so với $\approx 93\%$ của ResNet-18.

<!--en:e64462a6-->
- **2. Trần tập dữ liệu:** Các mạng RegNet 4 giai đoạn lớn hơn cũng dừng lại ở cùng bức trần $\approx 94\%$ của Fashion-MNIST.

<!--en:c5af6b4e-->
- **3. Độ trễ trên GPU:** `RegNetX32` (32 tầng, chia nhóm) chạy mỗi epoch lâu gấp khoảng $1.5\times$ so với ResNet-18 (18 tầng, tích chập đầy đủ) dù chỉ tốn một phần ba số phép nhân-cộng: thời gian chạy bám theo lượng kích hoạt chứ không phải FLOP. Ở cùng mức FLOP, RegNet chạy **nhanh hơn tới $5\times$** so với EfficientNet.

<!--en:72e12ebf-->
::: {.slide title="Kiểm tra khái niệm: bậc thang lượng tử, số nhóm và hàm EDF"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:071b5283-->
Hãy kiểm tra mức độ hiểu của bạn về không gian thiết kế và cách tham số hóa RegNet:

<!--en:cb4d12bb-->
1. **Số lượng nhóm so với độ rộng nhóm:** Trong `RegNetX32`, giai đoạn 1 có độ rộng $c_1 = 64$ và giai đoạn 2 có độ rộng $c_2 = 160$, cả hai cùng dùng tỷ số cổ chai $b = 1$ và *độ rộng nhóm* chung $g = 16$. Phép tích chập cỡ $3\times 3$ sử dụng bao nhiêu nhóm (`groups = (c_i / b) // g`) ở giai đoạn 1 và ở giai đoạn 2?

<!--en:9cef72d6-->
2. **Bậc thang tuyến tính lượng tử hóa:** Giả sử một mạng RegNet có độ rộng ban đầu $u_0 = 24$, hệ số góc $a = 36$ và công bội bước nhảy $m = 2.5$. Tại khối $j = 2$, độ rộng tuyến tính chưa lượng tử hóa $u_2$ bằng bao nhiêu, khối được kéo khớp vào chỉ số giai đoạn $s_2 = \operatorname{round}(\log(u_2/u_0)/\log m)$ nào, và giá trị $\tilde{u}_2 = u_0 m^{s_2}$ bằng bao nhiêu?

<!--en:cb48bc48-->
3. **Đọc hàm CDF thực nghiệm:** Giả sử không gian $\mathcal{A}$ có một mô hình ngoại lai duy nhất đạt lỗi $18\%$ nhưng lỗi trung bình là $52\%$, trong khi không gian $\mathcal{B}$ có lỗi nhỏ nhất $19\%$ và lỗi trung bình $42\%$ với $\hat{F}_\mathcal{B}(e) > \hat{F}_\mathcal{A}(e)$ tại mọi $e > 20\%$. Vì sao phương pháp luận không gian thiết kế lại ưu tiên chọn $\mathcal{B}$?

<!--en:f0f4dccf-->
::: {.slide title="Kiểm tra khái niệm: bậc thang lượng tử, số nhóm và hàm EDF (đáp án)"}

<!--en:26a317d8-2-->
[Kiểm tra khái niệm]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:d3a65c3a-->
1. **Giai đoạn 1:** $64 / 16 = \mathbf{4\text{ groups}}$. **Giai đoạn 2:** $160 / 16 = \mathbf{10\text{ groups}}$. Giữ độ rộng nhóm $g = 16$ không đổi buộc số lượng nhóm song song tăng tỷ lệ thuận với độ rộng của giai đoạn.

<!--en:8b6e7bac-->
2. $u_2 = 24 + 36(2) = 96$. Vì $\log(96/24) / \log(2.5) = \log(4) / \log(2.5) \approx 1.386 / 0.916 \approx 1.513$, làm tròn cho chỉ số giai đoạn $s_2 = \mathbf{2}$ và độ rộng lượng tử hóa $\tilde{u}_2 = 24 \times 2.5^2 = \mathbf{150}$ (làm tròn tiếp về bội số của 8 là $152$).

<!--en:0f27bf18-->
3. Một mẫu điểm may mắn đơn lẻ rất nhiễu và không chuyển giao được qua các ngân sách tính toán khác; sự trội ngẫu nhiên đồng đều ($\hat{F}_\mathcal{B} > \hat{F}_\mathcal{A}$) chứng tỏ ràng buộc cấu trúc đã làm giàu có hệ thống toàn bộ phân phối các mạng hợp lệ.

<!--en:bcc25f39-->
::: {.slide title="Tóm tắt: các ý chính về không gian thiết kế mạng"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:d819240e-->
| Không gian / khái niệm | Ràng buộc / quy tắc toán học | Tác động lên quần thể và bài học rút ra |

<!--en:e0e705a5-->
| **AnyNet ($\text{AnyNetX}_A$)** | 4 giai đoạn $\times$ 4 số tự do $(d_i, c_i, b_i, g_i) \implies 16$ núm chỉnh | Trải trên $\sim 1.8 \times 10^{18}$ mạng kiểu ResNeXt; lỗi trung bình sau 10 epoch ImageNet là $49.0\%$ |

<!--en:f30c9ab7-->
| **CDF lỗi thực nghiệm** | $\hat{F}(e) = \frac{1}{n}\sum_{j=1}^n \mathbf{1}(e_j \le e)$ trên $n=500$ mô hình cùng FLOP | Đánh giá toàn bộ phân phối kiến trúc thay vì cực trị điểm đơn lẻ đầy nhiễu |

<!--en:d75d9eb7-->
| **Dùng chung $b$ và $g$ ($\text{AnyNetX}_C$)** | $b_i = b$ và $g_i = g$ trên cả 4 giai đoạn ($16 \to 10$ núm chỉnh) | **Không giảm độ chính xác** (lỗi trung bình $49.4\%$); cắt một nửa độ phức tạp tìm kiếm siêu tham số |

<!--en:218037fe-->
| **Giai đoạn đơn điệu ($\text{AnyNetX}_E$)** | Độ rộng không giảm $c_{i+1} \ge c_i$ và chiều sâu không giảm $d_{i+1} \ge d_i$ | Hạ lỗi trung bình ImageNet **khoảng 6 điểm** ($49\% \to 43\%$); chỉ chênh $<1$ điểm trên Fashion-MNIST dễ |

<!--en:f40fbf15-->
| **Họ RegNetX** | $b = 1$ (không cổ chai) + đường dốc tuyến tính lượng tử hóa $u_j = u_0 + a j$ | Rút gọn 16 thông số giai đoạn về $(d, u_0, a, m, g)$; `RegNetX32` ngang ResNet-18 ($\approx 94\%$) với trọng số ít hơn $21\times$ |
