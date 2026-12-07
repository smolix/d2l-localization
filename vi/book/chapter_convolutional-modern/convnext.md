<!--en:30d49f41-->
# ConvNeXt: hiện đại hóa ResNet từng bước

<!--en:c5cc31ab-->
Mọi kiến trúc trong chương này cho đến nay đều là mạng tích chập, và cho tới năm 2020 các mạng tích chập vẫn thống trị mọi bảng xếp hạng phân loại ảnh lớn. Thế rồi các kiến trúc xoay quanh cơ chế *chú ý* (attention), không hề dùng một phép tích chập không gian chồng lấp nào, đã vươn lên dẫn đầu. Mô hình Vision Transformer đầu tiên làm được điều đó vào cuối năm 2020 nhờ một tập tiền huấn luyện lớn hơn ImageNet rất nhiều. Đến năm 2021, *Swin Transformer* :cite:`liu2021swin` không còn cần trợ giúp như vậy nữa: chỉ huấn luyện trên ImageNet, mô hình này đạt độ chính xác top-1 là 81.3%, so với 76.1% của ResNet-50 có kích thước tương đương. Phải chăng chính cơ chế chú ý đã tạo nên bước nhảy vọt 5 điểm phần trăm đó, và nếu vậy thì mạng tích chập đã lỗi thời?

<!--en:b3b4f1d4-->
Ở đây chỉ cần phác thảo ngắn gọn về Vision Transformer (chúng ta sẽ xây dựng đầy đủ trong :numref:`chap_transformers`). Một *Vision Transformer* :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` chia ảnh thành một lưới các mảnh, nhúng mỗi mảnh thành một vector đặc trưng rồi xử lý chuỗi đó qua một chồng các khối giống hệt nhau. Mỗi khối gồm hai tầng con: một tầng *chú ý* cho phép mỗi mảnh tính trung bình có trọng số phụ thuộc dữ liệu trên các mảnh khác, tiếp nối bởi một MLP theo điểm áp dụng độc lập lên từng vector mảnh. Swin khôi phục cấu trúc phân cấp kiểu mạng tích chập bằng cách tính chú ý bên trong các cửa sổ cục bộ $7 \times 7$ và giảm mẫu giữa các giai đoạn.

<!--en:b3e0ff6f-->
Sau :numref:`sec_training_recipes`, chúng ta có lý do để hoài nghi ngay việc quy toàn bộ khoảng cách 5 điểm cho riêng cơ chế chú ý. Swin khác một ResNet đời 2015 ở ít nhất cả chục điểm ngoài cơ chế chú ý: mô hình được huấn luyện bằng công thức hiện đại dài 300 epoch, cắt ảnh bằng khối gốc chia mảnh, phân bổ độ sâu khác nhau qua các giai đoạn, đồng thời dùng hàm kích hoạt và phép chuẩn hóa khác. Để tách bạch các yếu tố này, :citet:`liu2022convnet` đã tiến hành một thí nghiệm có kiểm soát mang tính cột mốc: xuất phát từ ResNet-50 tiêu chuẩn, họ lần lượt đưa vào từng cải tiến lấy cảm hứng từ Swin, đo độ chính xác top-1 trên ImageNet sau mỗi thay đổi mà không hề thêm cơ chế chú ý. Mạng tích chập thuần túy thu được, *ConvNeXt*, đạt 82.0%, nhỉnh hơn Swin-T chỉ bằng những thành phần cơ bản ta đã xây dựng trong chương này: công thức huấn luyện hiện đại (:numref:`sec_training_recipes`), tích chập theo chiều sâu và khối cổ chai đảo ngược (:numref:`sec_efficient_cnns`), cùng chuẩn hóa theo tầng (:numref:`sec_batch_norm`). Vì mỗi dòng trong khảo sát cắt bỏ của họ đòi hỏi một lần huấn luyện đầy đủ trên ImageNet, ta sẽ lần lượt điểm qua lộ trình đã công bố của họ, lập trình ConvNeXt từ đầu, rồi tự thực hiện một lộ trình hiện đại hóa gọn nhẹ gồm ba bước trên Fashion-MNIST xuất phát từ một ResNet-18 có cùng số lượng tham số.

<!--en:2b70bd1e-->
## Lộ trình hiện đại hóa

<!--en:9e563797-->
:numref:`tab_convnext_roadmap` trình bày đúng trình tự các thay đổi được :citet:`liu2022convnet` kiểm nghiệm. Mỗi hàng tích lũy toàn bộ các sửa đổi phía trên nó trong khi neo chi phí tính toán quanh ngân sách của Swin-T là khoảng 4.5 tỷ phép nhân-cộng trên mỗi ảnh (được báo cáo là 4.5 GFLOPs trong bài báo).

<!--en:539829c1-->
:Lộ trình hiện đại hóa ConvNeXt :cite:`liu2022convnet`. Độ chính xác top-1 trên ImageNet của ResNet-50 khi các thay đổi thiết kế tích lũy dần; mỗi hàng bao gồm mọi hàng phía trên với chi phí xấp xỉ không đổi. Swin-T, một transformer có chi phí tương đương, đạt 81.3%.

<!--en:7514b4e5-->
| Thay đổi | Ý nghĩa | Top-1 |

<!--en:048500dc-->
| (điểm xuất phát) | ResNet-50 với công thức năm 2015 | 76.1% |

<!--en:ee1bdb96-->
| Công thức huấn luyện hiện đại | 300 epoch, AdamW, Mixup, làm mượt nhãn, độ sâu ngẫu nhiên (:numref:`sec_training_recipes`) | 78.8% |

<!--en:f7c6bf8e-->
| Tỷ lệ giai đoạn | số khối mỗi giai đoạn $(3, 4, 6, 3) \to (3, 3, 9, 3)$ | 79.4% |

<!--en:a1c9b63f-->
| Khối gốc chia mảnh | tích chập $7 \times 7$ sải bước 2 kèm gộp $\to$ một tích chập $4 \times 4$ sải bước 4 | 79.5% |

<!--en:ef74bc05-->
| Tích chập theo chiều sâu | tích chập $3 \times 3$ chuyển thành theo chiều sâu; độ rộng tăng từ 64 lên 96 kênh | 80.5% |

<!--en:89578dea-->
| Cổ chai đảo ngược | mở rộng $4\times$ bên trong khối thay vì nén | 80.6% |

<!--en:71f13a8d-->
| Hạt nhân lớn | đưa tích chập theo chiều sâu lên đầu khối và mở rộng lên $7 \times 7$ | 80.6% |

<!--en:aae0b946-->
| ReLU $\to$ GELU | hàm kích hoạt trơn, giống trong transformer | 80.6% |

<!--en:cd521e70-->
| Ít hàm kích hoạt hơn | một hàm kích hoạt mỗi khối thay vì ba | 81.3% |

<!--en:525058ea-->
| Ít phép chuẩn hóa hơn | một phép chuẩn hóa mỗi khối thay vì ba | 81.4% |

<!--en:34d162d0-->
| BN $\to$ LN | chuẩn hóa theo tầng dọc theo kênh tại mỗi vị trí | 81.5% |

<!--en:73b38d26-->
| Tầng giảm mẫu tách rời | một tầng LN kèm tích chập $2 \times 2$ sải bước 2 giữa các giai đoạn | 82.0% |

<!--en:45a10c81-->
Ngay lập tức, dòng đầu tiên đã mang lại bước nhảy đơn lẻ lớn nhất mà chưa hề chạm tới bất kỳ tầng nào của mạng. Đúng như tinh thần của :numref:`sec_training_recipes`, chỉ riêng việc nâng cấp công thức huấn luyện đã nâng ResNet-50 giữ nguyên kiến trúc thêm 2.7 điểm phần trăm. Trong tổng mức tăng 5.9 điểm ngăn cách ResNet-50 năm 2015 với ConvNeXt, 2.7 điểm đến từ huấn luyện và 3.2 điểm đến từ kiến trúc (theo thứ tự này), xác nhận rằng việc đem một transformer hiện đại so tài với ResNet dùng công thức năm 2015 đã trộn lẫn ảnh hưởng của công thức huấn luyện với kiến trúc.

<!--en:bba128fc-->
### Thiết kế vĩ mô

<!--en:831bbb6a-->
Hai dòng tiếp theo tái cấu trúc thiết kế vĩ mô của mạng. Swin-T phân bổ các khối qua bốn giai đoạn theo tỷ lệ $1{:}1{:}3{:}1$, tập trung độ sâu vào giai đoạn 3 nơi bản đồ đặc trưng đã gọn và chi phí tính toán thấp; chuyển bố cục $(3, 4, 6, 3)$ của ResNet-50 sang $(3, 3, 9, 3)$ giúp tăng thêm 0.6 điểm. Tiếp theo là khối gốc. Trong khi ResNet mở đầu bằng tích chập chồng lấp $7 \times 7$ sải bước 2 rồi gộp cực đại để giảm mẫu bốn lần, Vision Transformer lại cắt ảnh thành các mảnh rời nhau và chiếu từng mảnh qua một tầng tuyến tính dùng chung – về mặt đại số hoàn toàn đồng nhất với một phép tích chập không chồng lấp cỡ $4 \times 4$ với sải bước 4 (:numref:`sec_padding`). Thay bằng khối gốc *chia mảnh* (patchify) này vẫn giữ nguyên độ chính xác (79.5%) đồng thời sinh ra đúng một vector token cho mỗi mảnh $4 \times 4$, hệt như một transformer.

<!--en:e27dd1f8-->
### Tích chập theo chiều sâu và khối cổ chai đảo ngược

<!--en:6a1aeed8-->
Một khối transformer tách bạch phép tính thành hai công đoạn rõ ràng: cơ chế chú ý trộn thông tin *qua các vị trí không gian*, còn MLP trộn thông tin *qua các kênh* tại từng vị trí. Như ta đã thấy trong :numref:`sec_depthwise_separable`, mạng tích chập có thể thực hiện đúng phép phân tách ấy: phép tích chập *theo chiều sâu* trộn thông tin không gian trong từng kênh riêng lẻ, còn các phép tích chập $1 \times 1$ trộn thông tin giữa các kênh tại mỗi điểm ảnh. Thay tầng tích chập đầy đủ $3 \times 3$ trong khối cổ chai của ResNet bằng tích chập theo chiều sâu giúp cắt giảm chi phí tính toán đủ nhiều để mở rộng giai đoạn 1 từ 64 lên 96 kênh (khớp với Swin-T), đưa độ chính xác vọt lên 80.5%.

<!--en:cc700527-->
Một khi phép tích chập không gian đã là theo chiều sâu thay vì tích chập đầy đủ, chi phí của nó chỉ tăng tuyến tính thay vì bậc hai theo độ rộng kênh, xóa bỏ lý do phải nén kênh trước khi lọc. Vì thế, ConvNeXt áp dụng *khối cổ chai đảo ngược* của MobileNetV2 (:numref:`sec_efficient_cnns`), giữ luồng phần dư hẹp và mở rộng $4\times$ bên trong khối (cùng hình học $1\times \to 4\times \to 1\times$ như MLP của transformer), nhích độ chính xác lên 80.6%.

<!--en:818d022d-->
Khi bước lọc không gian đã nhẹ, kích thước hạt nhân cũng dễ dàng được phóng lớn. Trước hết, việc đưa tầng tích chập theo chiều sâu lên đầu khối để nó tác động lên $c$ kênh thay vì $4c$ làm giảm độ chính xác 0.7 điểm (xuống 79.9% – cú sụt duy nhất trên toàn lộ trình); mở rộng hạt nhân từ $3 \times 3$ lên $7 \times 7$ lập tức lấy lại phần đã mất. Bộ lọc $7 \times 7$ có cùng vùng tiếp nhận với ba tầng $3 \times 3$ xếp chồng (:numref:`sec_padding`). Nếu cả hai bao phủ cùng một cửa sổ, vì sao một hạt nhân lớn duy nhất lại có lợi? Khối xếp chồng bao phủ cửa sổ không đồng đều: có nhiều đường đi từ điểm ảnh trung tâm tới đầu ra hơn hẳn so với điểm ảnh ở viền, nên vùng tiếp nhận *hiệu dụng* của khối xếp chồng mang hình dáng xấp xỉ phân phối Gauss và nhỏ hơn nhiều so với kích thước danh nghĩa :cite:`Luo.Li.Urtasun.ea.2016`. Một hạt nhân $7 \times 7$ duy nhất có thể gán trọng số tùy ý học được cho mọi vị trí trong cửa sổ chỉ trong một tầng. Ở thời VGG (:numref:`sec_vgg`), các hạt nhân đầy đủ cỡ $7 \times 7$ đắt đỏ đến mức bất khả thi ($k^2 c_\textrm{i} c_\textrm{o}$); còn với hạt nhân theo chiều sâu ($k^2 c$), tăng từ $3 \times 3$ lên $7 \times 7$ chỉ nhân một phần rất nhỏ khối lượng tính toán của khối lên $49/9 \approx 5$ lần. Độ chính xác bão hòa ngay tại kích thước $7 \times 7$, khớp chính xác với kích thước cửa sổ chú ý cục bộ của Swin.

<!--en:b33cc02e-->
### Thiết kế vi mô

<!--en:98b3b5d6-->
Nhóm chỉnh sửa cuối cùng tinh chỉnh từng tầng bên trong khối. Đổi ReLU sang *GELU* :cite:`Hendrycks.Gimpel.2016`, hàm kích hoạt trơn được các transformer ưa chuộng, tự nó không làm thay đổi độ chính xác (80.6%). Thứ *thực sự* tạo khác biệt là cắt bớt *số lượng* hàm kích hoạt và phép chuẩn hóa. Một khối cổ chai ResNet kinh điển đặt một phép chuẩn hóa và một hàm kích hoạt sau cả ba tầng tích chập, trong khi một khối transformer chỉ dùng duy nhất một hàm kích hoạt bên trong MLP và ít phép chuẩn hóa hơn. Bỏ hai trong ba hàm GELU, chỉ giữ lại một hàm nằm giữa hai tầng $1 \times 1$, giúp độ chính xác tăng vọt 0.7 điểm – mức tăng thiết kế vi mô lớn nhất trong bảng. (Hiện vẫn chưa có chứng minh lý thuyết gọn gàng nào giải thích vì sao bỏ bớt hai phép phi tuyến lại cải thiện độ chính xác; tốt nhất nên xem đây là một phát hiện thực nghiệm rõ nét.) Cắt giảm từ ba phép chuẩn hóa xuống còn một giúp tăng thêm 0.1 điểm, và chuyển phép chuẩn hóa duy nhất đó từ chuẩn hóa theo batch sang *chuẩn hóa theo tầng* tính trên các kênh tại từng vị trí (:numref:`subsec_layer-normalization-in-bn`) mang lại thêm 0.1 điểm nữa (81.5%). :numref:`fig_resnet_vs_convnext_block` đối chiếu khối cổ chai ResNet gốc với khối ConvNeXt thu được (bao gồm cả hệ số tỷ lệ tầng học được theo từng kênh $\boldsymbol{\gamma}$ mô tả bên dưới).

<!--en:bf78d4e3-->
![Khối cổ chai ResNet-50 và khối ConvNeXt thu được sau lộ trình hiện đại hóa. Ba phép chuẩn hóa và ba hàm kích hoạt rút xuống chỉ còn một cho mỗi loại; khối cổ chai nén-xử lý-mở rộng chuyển thành khối cổ chai đảo ngược mở đầu bằng tích chập theo chiều sâu $7 \times 7$, và vector hệ số tỷ lệ tầng học được theo kênh $\boldsymbol{\gamma}$ nhân vào nhánh phần dư trước phép cộng.](../img/arch-resnet-vs-convnext-block.svg)

<!--en:42161037-->
Cuối cùng, trong khi ResNet giảm mẫu ngay bên trong khối mở đầu của mỗi giai đoạn bằng tích chập sải bước 2, Swin lại chèn các tầng gộp mảnh chuyên biệt giữa các giai đoạn. Việc áp dụng các tầng giảm mẫu tách rời (chuẩn hóa theo tầng tiếp nối bởi tích chập $2 \times 2$ sải bước 2 giữa các giai đoạn, cộng thêm chuẩn hóa sau khối gốc và trước đầu phân loại tuyến tính để ổn định huấn luyện) hoàn tất lộ trình ở mức 82.0%. :numref:`fig_convnext` minh họa mạng xương sống ConvNeXt-T hoàn chỉnh, xếp chồng $(3, 3, 9, 3)$ khối có độ rộng $(96, 192, 384, 768)$ theo bố cục gốc–thân–đầu kinh điển (:numref:`sec_googlenet`).

<!--en:c73b5217-->
![ConvNeXt-T. Khối gốc chia mảnh thay thế cặp tích chập kèm gộp; các giai đoạn gồm 3, 3, 9 và 3 khối được nối với nhau bằng các tầng giảm mẫu tách rời gồm LN và tích chập $2 \times 2$ sải bước 2; toàn bộ phần thân không dùng bất kỳ tầng gộp nào.](../img/arch-convnext.svg)

<!--en:fb705e5d-->
Với cùng ngân sách tính toán, ConvNeXt-T vượt qua Swin-T mà không cần một tầng chú ý nào. Bài học rút ra không phải là tích chập vốn dĩ ưu việt hơn chú ý, mà là khoảng cách độ chính xác năm 2021 bắt nguồn từ công thức huấn luyện và sự chỉn chu trong thiết kế kiến trúc chứ không chỉ từ riêng cơ chế chú ý: khi được tinh chỉnh ngang sức, cả hai hướng tiếp cận đều mở rộng quy mô tương đương nhau.

<!--en:50c31334-->
## Lập trình

<!--en:956d50c7-->
Vì lộ trình hiện đại hóa lược bỏ nhiều tầng hơn số tầng thêm vào, việc lập trình khối ConvNeXt hết sức gọn gàng.

<!--en:87a6e561-->
### Khối ConvNeXt

<!--en:fa3d9c60-->
Mỗi khối lần lượt áp dụng một tầng tích chập theo chiều sâu $7 \times 7$, chuẩn hóa theo tầng tại từng vị trí, phép mở rộng cỡ $1 \times 1$ ($c \to 4c$), hàm GELU và phép chiếu cỡ $1 \times 1$ ($4c \to c$), rồi cộng đầu vào phần dư. Đi kèm khối là hai cơ chế ổn định huấn luyện từ bài báo gốc. *Hệ số tỷ lệ tầng* (layer scale) :cite:`touvron2021cait` nhân nhánh phần dư với một vector học được theo từng kênh $\boldsymbol{\gamma}$ khởi tạo bằng $10^{-6}$ (khác với tham số tỷ lệ của chuẩn hóa theo batch), đảm bảo mọi khối khởi đầu gần như ánh xạ đồng nhất để quá trình tối ưu mạng sâu diễn ra trơn tru. Cơ chế này đóng vai trò đối với khối chuẩn hóa theo tầng giống như việc khởi tạo hệ số tỷ lệ chuẩn hóa theo batch cuối cùng của nhánh phần dư bằng 0 trong ResNet (:numref:`subsec_residual-blks`). *Độ sâu ngẫu nhiên* (stochastic depth) loại bỏ ngẫu nhiên toàn bộ nhánh phần dư trong lúc huấn luyện thông qua `d2l.drop_path` (:numref:`sec_training_recipes`).

<!--en:99c3d4f8-->
Vì chuẩn hóa theo tầng tác động lên vector kênh tại mỗi vị trí không gian, nên với tensor xếp kênh ở trục cuối `(batch, height, width, channels)`, đó chính là `LayerNorm` tiêu chuẩn trên trục cuối cùng, còn hai phép tích chập $1 \times 1$ chính là các tầng tuyến tính thông thường trên cùng trục ấy. Theo :citet:`liu2022convnet`, ta khởi tạo mọi trọng số tích chập và tuyến tính từ phân phối $\mathcal{N}(0, 0.02^2)$ với các hệ số điều chỉnh bằng 0.

<!--en:10cd6d69-->
Ảnh được lưu theo thứ tự kênh đứng trước, nên khối chuẩn hóa dọc theo `axis=1` và giữ nguyên hai phép tích chập $1 \times 1$ dưới dạng tầng tích chập.

<!--en:2a72720c-->
Ảnh được lưu theo thứ tự kênh đứng trước, nên `LayerNorm2d` hoán vị sang kênh đứng cuối để chuẩn hóa rồi hoán vị ngược lại, và khối cũng làm tương tự quanh hai tầng tuyến tính của nó.

<!--en:2e5c3cbe-->
Ảnh được lưu theo thứ tự kênh đứng cuối, nên khối dùng trực tiếp tầng chuẩn hóa theo tầng và các tầng kết nối đầy đủ có sẵn của thư viện.

<!--en:9076b3b8-->
### Mạng hoàn chỉnh

<!--en:d3acc2b1-->
Giống như trong VGG (:numref:`sec_vgg`), kiến trúc hoàn chỉnh duyệt qua một bộ các đặc tả giai đoạn `(depth, channels)`, mở đầu bằng khối gốc chia mảnh kèm chuẩn hóa theo tầng và chèn các tầng giảm mẫu chuyên biệt giữa các giai đoạn mà không dùng bất kỳ phép gộp không gian nào trong phần thân. Xác suất rơi của độ sâu ngẫu nhiên tăng tuyến tính từ 0 ở khối đầu tiên đến `drop_path_max` ở khối cuối cùng. Với Fashion-MNIST, chúng ta chọn cấu hình *ConvNeXt-atto* nhỏ gọn có độ rộng $(40, 80, 160, 320)$ và độ sâu các giai đoạn $(2, 2, 6, 2)$, giữ giai đoạn thứ ba sâu nhất hệt như ConvNeXt-T. Việc tách `norm` thành đối số và `stem` thành phương thức giúp ta hoán đổi chúng dễ dàng trong khảo sát cắt bỏ bên dưới.

<!--en:7ac5c063-->
Trên ảnh đầu vào Fashion-MNIST kích thước $64 \times 64$, khối gốc chia mảnh tạo ra lưới $16 \times 16$, rồi ba tầng giảm mẫu lần lượt hạ độ phân giải xuống $8 \times 8$, $4 \times 4$ và $2 \times 2$ trước bước gộp trung bình toàn cục. Ta hãy kiểm tra kích thước đầu ra và đếm số tham số huấn luyện được.

<!--en:2bad9a37-->
Mô hình ConvNeXt-atto của ta có đúng 3 376 450 tham số – xấp xỉ một phần ba so với mức 11.2 triệu của ResNet-18 (:numref:`sec_resnet`). Vì chỉ cần đặt sai một độ rộng kênh hay kích thước hạt nhân là con số này thay đổi ngay, việc đối chiếu khớp số lượng tham số là bước kiểm tra rất đáng tin cậy cho mọi bản lập trình lại.

<!--en:d5dc597f-->
## Lộ trình nhỏ trên Fashion-MNIST

<!--en:fb403840-->
Mọi lựa chọn trong :numref:`tab_convnext_roadmap` đều được kiểm chứng trên 1.3 triệu bức ảnh ImageNet kích thước $224 \times 224$. Liệu những quyết định kiến trúc ấy có còn hiệu quả trên ảnh quần áo đa cấp xám nhỏ cỡ $64 \times 64$? Để tìm câu trả lời, chúng ta tự chạy một lộ trình tích lũy gọn nhẹ: xuất phát từ một mô hình đối chứng có cùng ngân sách tham số là ResNet-18 thu hẹp độ rộng cơ sở từ 64 xuống 35 kênh (3.35M tham số), ta lần lượt áp dụng các sửa đổi của ConvNeXt qua ba bước tích lũy. Mọi mô hình đều huấn luyện trong 20 epoch trên toàn bộ Fashion-MNIST theo công thức hiện đại gọn nhẹ từ :numref:`sec_training_recipes` (AdamW với suy giảm trọng số tách rời, 10% khởi động tuyến tính kèm suy giảm cosin, làm mượt nhãn và Mixup; :numref:`chap_optimization` trình bày chi tiết về AdamW). Để cô lập thuần túy yếu tố kiến trúc, ta đặt tỷ lệ độ sâu ngẫu nhiên của ConvNeXt bằng 0 nhằm đảm bảo cả hai họ mô hình chịu cùng mức điều chuẩn.

<!--en:a3efe332-->
Việc đóng gói quy trình huấn luyện thành lớp trộn `ModernRecipe` cho phép mọi mô hình trong lộ trình kế thừa chính xác cùng một bộ tối ưu, lịch tốc độ học và bước huấn luyện trộn mẫu, trong khi vẫn giữ mất mát kiểm định là entropy chéo thuần túy.

<!--en:897adc24-->
Mô hình cơ sở `CompactResNet18` xếp chồng các khối `d2l.Residual` (:numref:`sec_resnet`) qua các độ rộng 35, 70, 140 và 280 phía sau khối gốc chuẩn của ResNet gồm tích chập $7 \times 7$ sải bước 2 và gộp cực đại.

<!--en:ae3af592-->
Ta gom các thay đổi của bài báo thành ba bước rõ ràng theo từng vùng kiến trúc: (1) thay các khối và giai đoạn của ResNet bằng khối cổ chai đảo ngược $7 \times 7$, tỷ lệ giai đoạn $(2, 2, 6, 2)$, một GELU/chuẩn hóa duy nhất, hệ số tỷ lệ tầng và giảm mẫu tách rời của ConvNeXt nhưng vẫn giữ khối gốc của ResNet cùng chuẩn hóa theo batch (bao quát tám dòng của :numref:`tab_convnext_roadmap`); (2) đổi chuẩn hóa theo batch sang chuẩn hóa theo tầng; và (3) thay khối gốc của ResNet bằng khối gốc chia mảnh $4 \times 4$ để thu được ConvNeXt hoàn chỉnh. (Dù bài báo gốc thay khối gốc sớm hơn, kiến trúc cuối cùng không phụ thuộc thứ tự thay đổi, ngay cả khi mức đóng góp quy cho từng bước riêng lẻ có thể xê dịch đôi chút.) Ghi đè phương thức `stem` trong `ResNetStemConvNeXt` và bật tắt `norm` giúp lập trình gọn ghẽ cả bốn mô hình.

<!--en:a96fac67-->
Ta hãy lần lượt huấn luyện cả bốn mô hình và ghi lại số lượng tham số cùng độ chính xác kiểm định cuối cùng của chúng.

<!--en:bdb0ba0d-->
Bây giờ ta duyệt qua `results` để hiển thị số lượng tham số và độ chính xác kiểm định sau 20 epoch ứng với từng bước trên `roadmap`.

<!--en:91750d9c-->
:Lộ trình của ta trên Fashion-MNIST đặt cạnh lộ trình của bài báo gốc. Cột cuối là độ chính xác kiểm định sau 20 epoch huấn luyện theo công thức hiện đại ở độ phân giải $64 \times 64$, được làm tròn theo độ ổn định qua nhiều lần chạy lặp lại; cột của bài báo cộng dồn mức tăng top-1 trên ImageNet của các dòng trong :numref:`tab_convnext_roadmap` mà mỗi bước bao phủ.

<!--en:dfbf7dc3-->
| Bước | Các dòng trong bài báo | Mức tăng trên ImageNet | Tham số | Độ chính xác kiểm định |

<!--en:569dbb99-->
| ResNet-18 thu gọn | (ResNet-50 với công thức hiện đại) | | 3.35M | ≈ 94% |

<!--en:da372328-->
| Khối và giai đoạn ConvNeXt, BN | từ tỷ lệ giai đoạn đến giảm số chuẩn hóa, giảm mẫu tách rời | +3.0 | 3.38M | ≈ 94% |

<!--en:bb2785fb-->
| BN $\to$ LN | BN $\to$ LN | +0.1 | 3.38M | ≈ 94% |

<!--en:7b866602-->
| Khối gốc chia mảnh (ConvNeXt của ta) | khối gốc chia mảnh | +0.1 | 3.38M | ≈ 92% |

<!--en:df64c61a-->
Kết quả trong :numref:`tab_convnext_local` chỉ rõ thành phần nào chuyển giao tốt sang Fashion-MNIST kích thước $64 \times 64$ và thành phần nào không. Khi giữ nguyên khối gốc chồng lấp của ResNet, các khối hiện đại hóa, tỷ lệ giai đoạn và chuẩn hóa theo tầng của ConvNeXt đạt kết quả ngang ngửa `CompactResNet18` có cùng số tham số (~94%, trong khoảng ~43–46M phép nhân-cộng mỗi ảnh). Toàn bộ mức sụt ~2 điểm xuống ~92% bắt nguồn từ đúng một bước vốn trung tính trên ảnh ImageNet cỡ $224 \times 224$: khối gốc chia mảnh không chồng lấp $4 \times 4$ sải bước 4, vốn nhảy thẳng xuống lưới thô $16 \times 16$ chỉ sau một phép chiếu tuyến tính. Những lựa chọn kiến trúc được tinh chỉnh ở độ phân giải ImageNet không thể áp dụng máy móc sang miền ảnh độ phân giải thấp, và một khảo sát cắt bỏ tích lũy sẽ chỉ ra ngay thành phần nào cần điều chỉnh.

<!--en:89c23ea2-->
## Giới hạn và các vấn đề mở

<!--en:445b387f-->
Dù ConvNeXt đã chứng minh rằng mạng tích chập thuần túy sánh ngang các Vision Transformer phân cấp trong bài toán phân loại có giám sát dưới cùng công thức huấn luyện, hai hướng nghiên cứu sôi động vẫn đang bỏ ngỏ:

<!--en:da5732b3-->
1. **Tiền huấn luyện tự giám sát che mặt nạ:** Loại bỏ ngẫu nhiên các mảnh ảnh như trong bộ tự mã hóa che mặt nạ :cite:`he2022masked` là thao tác rất tự nhiên đối với một chuỗi token mảnh, trong khi các phép tích chập trượt dày đặc lại làm lem thông tin qua các lỗ bị che. *ConvNeXt V2* :cite:`woo2023convnextv2` thu hẹp khoảng cách này bằng tích chập thưa và chuẩn hóa đáp ứng toàn cục (Bài tập :exref:`ex_convnext-global-response-normalization`).

<!--en:dacf6f37-->
2. **Ngữ cảnh toàn cục:** Ngay cả bộ lọc theo chiều sâu $7 \times 7$ vẫn mang tính cục bộ, để ngỏ câu hỏi các hạt nhân theo chiều sâu cực lớn :cite:`ding2022replknet`, tích chập biến dạng được và các kiến trúc lai tích chập–chú ý sẽ so kè ra sao ở quy mô tiên phong.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:1ca2bb4d-->
Xuất phát từ ResNet-50 tiêu chuẩn, ConvNeXt lần lượt áp dụng từng nâng cấp lấy cảm hứng từ Swin: công thức huấn luyện hiện đại 300 epoch (+2.7 điểm), tỷ lệ giai đoạn $1{:}1{:}3{:}1$, khối gốc chia mảnh cỡ $4 \times 4$ sải bước 4, tích chập theo chiều sâu cỡ $7 \times 7$ mở đầu khối cổ chai đảo ngược hệ số $4\times$, một GELU và một LayerNorm duy nhất cho mỗi khối, hệ số tỷ lệ tầng cùng các tầng giảm mẫu tách rời cỡ $2 \times 2$ sải bước 2. Kết hợp lại, các thay đổi này đạt 82.0% trên ImageNet mà không dùng cơ chế chú ý. Trên Fashion-MNIST kích thước $64 \times 64$, phần thân và LayerNorm của ConvNeXt đạt độ chính xác ngang ngửa ResNet-18 có cùng số tham số (~94%), trong khi khối gốc chia mảnh thô $4 \times 4$ làm mất ~2 điểm.

<!--en:2294243a-->
## Bài tập

<!--en:c936467e-->
1. **Số học của bước chuyển tích chập chiều sâu và mở rộng hạt nhân.** Trong :numref:`tab_convnext_roadmap`, ngay trước dòng "Hạt nhân lớn", mỗi khối mở rộng $c \to 4c$ bằng tích chập $1 \times 1$, lọc $4c$ kênh bằng tích chập theo chiều sâu $3 \times 3$, rồi chiếu $4c \to c$ bằng tích chập $1 \times 1$ thứ hai. Bước "Hạt nhân lớn" trước hết chuyển tích chập theo chiều sâu lên *đầu* khối (nơi nó tác động lên $c$ kênh thay vì $4c$) rồi mới mở rộng hạt nhân lên $7 \times 7$.
    1. Hãy đếm số phép nhân-cộng trên mỗi điểm ảnh không gian của tầng theo chiều sâu trước khi chuyển (hạt nhân $3 \times 3$ trên $4c$ kênh), sau khi chuyển (hạt nhân $3 \times 3$ trên $c$ kênh) và sau khi mở rộng lên cỡ $7 \times 7$ trên $c$ kênh. Hãy so sánh mức thay đổi ròng với chi phí nếu mở rộng trực tiếp lên $7 \times 7$ *ngay tại chỗ* trên $4c$ kênh.
    1. Tầng tích chập theo chiều sâu cỡ $7 \times 7$ chiếm bao nhiêu phần trong tổng số phép nhân-cộng trên mỗi điểm ảnh ($49c + 8c^2$) của toàn bộ khối `ConvNeXtBlock` tại $c = 96$ và tại $c = 384$?

<!--en:c3ea99ca-->
1. **Tham số nằm ở đâu trong ConvNeXt.**
    1. Với mô hình `ConvNeXt` trong mục này (có $3{,}376{,}450$ tham số), hãy tính tỷ phần tham số chính xác nằm ở (i) các tầng tích chập theo chiều sâu $7 \times 7$, (ii) các tầng mở rộng và chiếu $1 \times 1$, (iii) các vector chuẩn hóa và hệ số tỷ lệ tầng bên trong các khối, (iv) các tầng giảm mẫu và (v) khối gốc cùng đầu phân loại.
    1. Hãy biểu diễn số lượng tham số của một khối `ConvNeXtBlock` và một khối `Residual` hai tầng (:numref:`sec_resnet`, không có nhánh tắt $1 \times 1$) theo hàm của độ rộng $c$. Khi $c$ lớn, `ConvNeXtBlock` tiết kiệm tham số hơn theo hệ số tiệm cận nào, và lựa chọn thiết kế nào tạo ra hệ số đó?

<!--en:d1bd7ee0-->
1. [code] **Hệ số tỷ lệ tầng so với độ sâu ngẫu nhiên.** Theo công thức lộ trình trong :numref:`tab_convnext_local`, hãy huấn luyện `ConvNeXt` với khởi tạo hệ số tỷ lệ tầng $\gamma_0 = 10^{-6}$ (mặc định), với $\gamma_0 = 1$ và khi bỏ hẳn hệ số tỷ lệ tầng, rồi so sánh đường cong huấn luyện của chúng. Cả hệ số tỷ lệ tầng ở mức $10^{-6}$ lẫn độ sâu ngẫu nhiên (:numref:`sec_training_recipes`) đều làm mạng sâu trở nên nông hơn một cách hiệu dụng vào đầu quá trình huấn luyện: hãy đối chiếu cách thức hoạt động của từng cơ chế, thời điểm chúng phát huy tác dụng trong quá trình huấn luyện và liệu chúng có làm thay đổi mạng ở giai đoạn đánh giá hay không.

<!--en:cbfe078b-->
1. [code] **Chuẩn hóa đáp ứng toàn cục (ConvNeXt V2).** ConvNeXt V2 :cite:`woo2023convnextv2` loại bỏ hệ số tỷ lệ tầng và chèn chuẩn hóa đáp ứng toàn cục (GRN) ngay sau GELU bên trong mỗi khối. Với bản đồ đặc trưng $\mathbf{X}$ gồm $C$ kênh, gọi $g_c = \|\mathbf{X}_c\|_2$ là chuẩn $\ell_2$ không gian của kênh $c$ và $\bar{g} = \frac{1}{C}\sum_{c=1}^C g_c$. GRN co giãn lại từng kênh theo mức đáp ứng tương đối kèm biến đổi affine học được và nhánh phần dư:
   $$\mathrm{GRN}(\mathbf{X})_c = \gamma_c \frac{g_c}{\bar{g} + \epsilon} \mathbf{X}_c + \beta_c + \mathbf{X}_c,$$
   trong đó $\epsilon = 10^{-6}$ và $\boldsymbol{\gamma}, \boldsymbol{\beta}$ được khởi tạo bằng 0 để GRN bắt đầu như ánh xạ đồng nhất. Hãy lập trình GRN trong vài dòng mã, chèn nó vào `ConvNeXtBlock` thay cho hệ số tỷ lệ tầng, rồi so sánh độ chính xác kiểm định theo công thức lộ trình của :numref:`tab_convnext_local`.
   :exlabel:`ex_convnext-global-response-normalization`

<!--en:efc082d2-->
1. [code] **Quét kích thước hạt nhân theo chiều sâu.** ● Theo công thức của :numref:`tab_convnext_local`, hãy huấn luyện `ConvNeXt` với các hạt nhân theo chiều sâu cỡ $3 \times 3$, cỡ $7 \times 7$ và cỡ $11 \times 11$ (đệm tương ứng bằng 1, 3 và 5), rồi so sánh số tham số, số phép nhân-cộng, thời gian thực mỗi epoch và độ chính xác kiểm định. Vì sao thời gian thực mỗi epoch khi tăng từ cỡ $7 \times 7$ lên cỡ $11 \times 11$ lại tăng nhanh hơn nhiều so với mức dự báo từ tổng số phép nhân-cộng?

<!--en:f083bf2d-->
1. [code] **Khảo sát cắt bỏ 2×2 giữa kiến trúc và công thức huấn luyện.** ● Dòng đầu và dòng cuối của :numref:`tab_convnext_local` so sánh `CompactResNet18` và `ModernConvNeXt` dưới công thức hiện đại gồm AdamW/Mixup/làm mượt nhãn. Hãy hoàn thiện bảng cắt bỏ $2 \times 2$ bằng cách huấn luyện cả hai kiến trúc dưới Công thức A của :numref:`sec_training_recipes` (SGD có động lượng, giảm tốc độ học bậc thang, không dùng Mixup hay làm mượt nhãn, tinh chỉnh lại tốc độ học đỉnh). Công thức huấn luyện hiện đại có nâng kết quả của cả hai kiến trúc đồng đều như nhau không?

<!--en:edb361f4-->
[Thảo luận](https://d2l.discourse.group/t/36762)

<!--en:839b6fcc-->
ConvNeXt: hiện đại hóa ResNet từng bước<br>**khảo sát cắt bỏ có kiểm soát so với Swin-T · tích chập theo chiều sâu $7\times 7$ + cổ chai đảo ngược $4\times$ · một GELU/LayerNorm duy nhất · cạm bẫy khối gốc chia mảnh**

<!--en:a413214a-->
::: {.slide title="Tự chú ý có làm mạng tích chập lỗi thời vào năm 2021?"}

<!--en:b8129b07-->
[Động lực và thách thức từ Swin-T]{.kicker}

<!--en:745bfbf6-->
- **Thách thức Swin-T năm 2021:** Swin-T ($4.5\textrm{G}$ MAC) đạt **$81.3\%$** top-1 trên ImageNet so với **$76.1\%$** của ResNet-50 năm 2015.

<!--en:aa02b7da-->
- **Các biến số bị trộn lẫn:** Swin-T đồng thời thay đổi công thức AdamW 300 epoch, tỷ lệ giai đoạn, khối gốc, hình học cổ chai và tầng chuẩn hóa.

<!--en:b0d0a715-->
- **ConvNeXt (Liu và cộng sự, 2022):** Hiện đại hóa ResNet-50 từng bước đạt **$82.0\%$** mà *không dùng tầng chú ý nào*.

<!--en:18e6e279-->
::: {.slide title="Lộ trình 11 bước hiện đại hóa ConvNeXt"}

<!--en:df528262-->
[Khảo sát cắt bỏ tích lũy trên ImageNet]{.kicker}

<!--en:b2d2e4e6-->
- **Bước 1 – Công thức hiện đại 300 epoch (+2.7%):** Nâng ResNet-50 giữ nguyên kiến trúc từ $76.1\% \to 78.8\%$ (chiếm 46% tổng mức tăng).

<!--en:a72818cf-->
- **Bước 2–6 – Thiết kế vĩ mô và cổ chai đảo ngược $7 \times 7$ (+1.8%):** Các giai đoạn $(3,3,9,3)$, khối gốc chia mảnh $4 \times 4_{s4}$, tích chập theo chiều sâu $7 \times 7$ đặt đầu khối cổ chai đảo ngược hệ số $4\times$ ($80.6\%$).

<!--en:ce2447a8-->
- **Bước 7–11 – Tinh gọn vi mô (+1.4%):** 1 GELU, 1 LayerNorm, hệ số tỷ lệ tầng và tầng giảm mẫu tách rời $2 \times 2_{s2}$ (**$82.0\%$**).

<!--en:70abae3c-->
::: {.slide title="Thiết kế vĩ mô: công thức, tỷ lệ 1:1:3:1 và khối gốc chia mảnh"}

<!--en:971aa8b6-->
[Bước 1–3: cấu trúc vĩ mô]{.kicker}

<!--en:8e16de5b-->
- **Tỷ lệ giai đoạn $(3,4,6,3) \to (3,3,9,3)$ (+0.6%):** Tập trung 50% số khối vào giai đoạn 3 (độ phân giải $14 \times 14$).

<!--en:5433ef7d-->
- **Khối gốc chia mảnh (+0.1% ở ảnh $224^2$):** Thay tích chập chồng lấp $7 \times 7_{s2}$ + MaxPool bằng tích chập không chồng lấp cỡ $4 \times 4$ sải bước 4 (tương đương phép nhúng mảnh của ViT, dù quá thô cho ảnh nhỏ $64 \times 64$).

<!--en:0c3eb298-->
::: {.slide title="Hình học khối: tích chập theo chiều sâu + 1×1 phản chiếu Transformer"}

<!--en:c3eba31e-->
[Bước 4–6: phân tách và hạt nhân 7×7]{.kicker}

<!--en:90679531-->
- **Đưa tích chập theo chiều sâu lên đầu:** Đặt $\textrm{DWConv}_{7\times 7}$ *trước* bước mở rộng $c \to 4c$ giúp lọc trên $c$ kênh thay vì $4c$ ($49c$ so với $196c$ MAC/điểm ảnh).

<!--en:629e58bd-->
- **Hạt nhân không gian lớn chỉ chiếm $<6\%$ MAC của khối:** Tổng tính toán của khối là $49c + 8c^2$ trên mỗi điểm ảnh; tại $c=96$, bộ lọc không gian $7 \times 7$ chỉ chiếm **$6.0\%$** số MAC của khối ($1.6\%$ tại $c=384$).

<!--en:6d4d09ac-->
::: {.slide title="Thiết kế vi mô: vì sao ít kích hoạt và chuẩn hóa hơn lại thắng"}

<!--en:c52f312f-->
[Bước 7–11: tinh gọn khối]{.kicker}

<!--en:7f3fd738-->
So sánh khối cổ chai ResNet-50 với khối ConvNeXt thu được cho thấy việc lược bỏ các hàm kích hoạt và phép chuẩn hóa dư thừa đã nâng độ chính xác thêm $+1.4$ điểm như thế nào:

<!--en:92a62e2a-->
- **Một GELU mỗi khối ($+0.7\%$):** ResNet cổ điển đặt ReLU sau mọi tích chập (3 lần mỗi khối). Chỉ giữ lại *duy nhất* một GELU giữa hai tầng $1\times 1$ (giống MLP của Transformer) tạo nên bước nhảy vi mô lớn nhất trên lộ trình.

<!--en:7b1301e4-->
- **Một LayerNorm mỗi khối ($+0.2\%$):** Chỉ giữ một tầng `LayerNorm` theo kênh trên từng điểm ảnh ngay sau tầng tích chập theo chiều sâu cỡ $7\times 7$.

<!--en:2901ed94-->
- **Hệ số tỷ lệ tầng $\boldsymbol{\gamma} \in \mathbb{R}^c$ (khởi tạo $10^{-6}$):** Nhân vào nhánh phần dư trước phép cộng để các khối sâu bắt đầu sát ánh xạ đồng nhất.

<!--en:8de6e316-->
::: {.slide title="Tầng giảm mẫu tách rời và toàn bộ mạng ConvNeXt-T"}

<!--en:ca6f2a60-->
[Cấu trúc mạng xương sống hoàn chỉnh]{.kicker}

<!--en:c2f554c2-->
Trong khi ResNet giảm mẫu *ngay trong* khối phần dư đầu tiên của mỗi giai đoạn bằng tích chập sải bước 2, ConvNeXt đặt các tầng gộp mảnh chuyên biệt $\textrm{LayerNorm} + 2\times 2\text{ stride-2 conv}$ *giữa* các giai đoạn ($+0.5\%$):

<!--en:92f8dd11-->
- **Không dùng phép gộp trong thân mạng:** Toàn bộ việc giảm mẫu do các tầng tích chập không chồng lấp sải bước 4 (khối gốc $4\times 4$) và sải bước 2 ($2\times 2$ giữa các giai đoạn) đảm nhận.

<!--en:07569a9f-->
- **Các phép chuẩn hóa giữ ổn định:** Thêm `LayerNorm` trước mỗi tầng tích chập giảm mẫu cỡ $2\times 2$ sải bước 2, sau khối gốc và sau gộp trung bình toàn cục giúp ngăn biên độ kích hoạt tăng vọt khi các token không gian gộp lại.

<!--en:aef0235d-->
- **Kết quả cuối trên ImageNet:** **82.0%** (82.1% khi tinh chỉnh EMA), vượt mức 81.3% của Swin-T ở cùng số FLOP và thông lượng cao hơn.

<!--en:9525227f-->
::: {.slide title="Lập trình khối ConvNeXt"}

<!--en:a4fbb6b9-->
[Lập trình mã nguồn]{.kicker}

<!--en:79705590-->
::: {.slide title="Lắp ráp lớp đối tượng ConvNeXt hoàn chỉnh"}

<!--en:7fd9e4ea-->
[Lập trình mạng xương sống]{.kicker}

<!--en:cdf6505c-->
`ConvNeXt` giảm mẫu giữa các giai đoạn và tăng tuyến tính xác suất rơi nhánh qua các khối:

<!--en:979e2f41-->
::: {.slide title="Kiểm tra kích thước và số lượng tham số của ConvNeXt-Atto"}

<!--en:bfee07a2-->
[Kiểm tra nhanh: 3 376 450 tham số]{.kicker}

<!--en:48f0018e-->
- **Tháp đặc trưng Atto nhỏ gọn:** Độ sâu $(2, 2, 6, 2)$ và độ rộng $(40, 80, 160, 320)$ có tổng cộng $3.38\textrm{M}$ tham số (bằng $1/3$ của ResNet-18).

<!--en:cfd6719c-->
::: {.slide title="Lớp trộn ModernRecipe dùng chung để khảo sát công bằng"}

<!--en:d4c97741-->
[Quy trình huấn luyện có kiểm soát]{.kicker}

<!--en:442240ba-->
`ModernRecipe` cố định bộ tối ưu và mức điều chuẩn cho mọi bước trên lộ trình:

<!--en:52dc538f-->
::: {.slide title="Khảo sát cắt bỏ ba bước có kiểm soát trên Fashion-MNIST 64×64"}

<!--en:5b3f4289-->
[Lộ trình hiện đại hóa cục bộ]{.kicker}

<!--en:526101a8-->
Khi cố định `ModernRecipe`, ba bước sẽ biến `CompactResNet18` có cùng ngân sách tham số thành `ConvNeXt`:

<!--en:7baaece1-->
::: {.slide title="Khi lựa chọn thiết kế trên ImageNet gây hại cho bài toán ảnh nhỏ"}

<!--en:793b88f8-->
[Kết quả cắt bỏ và cạm bẫy độ phân giải]{.kicker}

<!--en:958965a4-->
- **Thân mạng + LN hòa ở mức $\approx 94.0\%$:** Ngang bằng `CompactResNet18` khi giữ lại khối gốc chồng lấp.

<!--en:b531a4ca-->
- **Cạm bẫy chia mảnh ($\approx -2$ điểm):** Khối gốc không chồng lấp cỡ $4 \times 4_{s4}$ quá thô trên ảnh nhỏ kích thước $64 \times 64$.

<!--en:32e76c34-->
::: {.slide title="Hướng mở: tiền huấn luyện che mặt nạ và chuẩn hóa đáp ứng toàn cục"}

<!--en:638a8d0c-->
[ConvNeXt V2 và các câu hỏi mở]{.kicker}

<!--en:b8c74fb7-->
- **Tiền huấn luyện MAE thưa:** Tích chập thưa trên đa tạp con ngăn hiện tượng rò rỉ số không qua vùng bị che.

<!--en:79e05660-->
- **Chuẩn hóa đáp ứng toàn cục (GRN):** Chuẩn hóa chuẩn L2 của từng kênh $g_c = \|\mathbf{X}_c\|_2$ theo trung bình toàn tầng $\bar{g}$ nhằm ngăn các kênh bị chết hoặc suy biến.

<!--en:a17b64a1-->
::: {.slide title="Kiểm tra khái niệm: FLOP của khối, tham số và hệ số tỷ lệ tầng"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:fef1ccdc-->
- **1. Phân bổ MAC trong khối ($c=96$):** Tích chập theo chiều sâu $7 \times 7$ tốn $49c = 4{,}704$ MAC/điểm ảnh (**chỉ 6.0%**) so với $8c^2 = 73{,}728$ của hai tầng $1 \times 1$.

<!--en:28079747-->
- **2. Vì sao đưa tích chập chiều sâu lên đầu:** Lọc trên $c$ kênh thay vì $4c$ giúp tiết kiệm $4\times$ ($49c$ so với $196c$).

<!--en:ec52d9fe-->
- **3. LayerScale so với DropPath:** LayerScale ($\gamma_0 = 10^{-6}$) là hệ số nhân tất định được giữ nguyên khi đánh giá; DropPath là cổng ngẫu nhiên được tắt ($b \equiv 1$) khi đánh giá.

<!--en:b818de07-->
::: {.slide title="Tóm tắt: các ý chính từ ConvNeXt"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:aca28f12-->
| Chiều thiết kế | ResNet-50 cổ điển (2015) | ConvNeXt-T hiện đại hóa (2022) | Tác động trên ImageNet và nguyên lý |

<!--en:fa318c3e-->
| **Công thức huấn luyện** | 90 epoch, SGD + giảm bậc thang, cắt/lật ảnh | 300 epoch, AdamW, Mixup/CutMix, làm mượt nhãn, EMA | **$+2.7\%$** ($76.1\% \to 78.8\%$); giải thích gần một nửa khoảng cách với ViT |

<!--en:c3a556f1-->
| **Tỷ lệ giai đoạn và khối gốc** | Giai đoạn $(3, 4, 6, 3)$; $7\times 7_{s2}$ + gộp cực đại | Giai đoạn $(3, 3, 9, 3)$; tích chập chia mảnh $4\times 4_{s4}$ | **$+0.7\%$** trên ImageNet cỡ $224^2$ (nhưng khối $4\times 4_{s4}$ mất $\approx 2\%$ trên ảnh nhỏ cỡ $64^2$) |

<!--en:7cb7faf6-->
| **Trộn không gian so với trộn kênh** | Tích chập đầy đủ $3\times 3$ trong cổ chai nén hệ số $4\times$ | Tích chập theo chiều sâu $7\times 7$ ở đầu + cổ chai đảo ngược hệ số $4\times$ | **$+1.1\%$**; chi phí theo chiều sâu $49c$ chỉ chiếm $\approx 6\%$ trong tổng số $49c + 8c^2$ MAC của khối tại $c=96$ |

<!--en:d29f0747-->
| **Kích hoạt và chuẩn hóa** | 3 ReLU và 3 BatchNorm mỗi khối | **1 GELU** và **1 LayerNorm theo điểm ảnh** mỗi khối | **$+0.9\%$**; chỉ riêng bỏ 2 phép phi tuyến mỗi khối đã tăng $+0.7\%$ |

<!--en:9cdffe32-->
| **Giảm mẫu và hệ số tỷ lệ** | Tích chập sải bước 2 trong khối 1 của giai đoạn | Tầng tách rời $\textrm{LN} + 2\times 2_{s2}$; hệ số tỷ lệ tầng $\boldsymbol{\gamma}=10^{-6}$ | **$+0.5\%$** (đạt **$82.0\%$** so với mức $81.3\%$ của Swin-T mà không cần chú ý) |
