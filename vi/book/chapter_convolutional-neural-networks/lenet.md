<!--en:6e254baa-->
# LeNet

<!--en:629af925-->
Giờ đây chúng ta đã nắm trong tay tất cả các khối xây dựng của một mạng nơ-ron tích chập: các tầng tích chập (:numref:`sec_conv_layer`), đệm và sải bước (:numref:`sec_padding`), đa kênh (:numref:`sec_channels`) cùng phép gộp (:numref:`sec_pooling`). Đã đến lúc lắp ghép chúng thành một bộ phân loại ảnh hoàn chỉnh và kiểm chứng các lập luận trước đó: liệu việc tôn trọng cấu trúc không gian hai chiều có thực sự vượt trội hơn một MLP tiêu chuẩn hay không?

<!--en:59500680-->
Mô hình cơ sở của chúng ta là MLP từ :numref:`sec_mlp-implementation`, đạt độ chính xác kiểm định khoảng 87% trên Fashion-MNIST sau 30 epoch. Trong khi MLP trải phẳng mỗi ảnh thành 784 con số không có thứ tự (:numref:`sec_why-conv`), một CNN bảo toàn lưới điểm ảnh và áp dụng các hạt nhân cục bộ dùng chung trên mọi vị trí không gian. Để so sánh công bằng hai kiến trúc, ta huấn luyện CNN với cùng hàm mất mát entropy chéo, bộ tối ưu hóa SGD và ngân sách 30 epoch. Vì một con số độ chính xác đơn lẻ không bao giờ kể hết toàn bộ câu chuyện, ta cũng sẽ kiểm tra các bộ lọc mà tầng tích chập đầu tiên học được và chạy một thí nghiệm có đối chứng trên các ảnh bị xáo trộn điểm ảnh để xác minh lợi thế của CNN bắt nguồn từ đâu.

<!--en:87a8f03e-->
Kiến trúc mà chúng ta lập trình là *LeNet*, được đặt theo tên Yann LeCun, người đã phát triển mạng này cùng các đồng nghiệp tại AT&T Bell Labs để nhận dạng chữ số viết tay :cite:`LeCun.Bottou.Bengio.ea.1998`. Công trình này đánh dấu đỉnh cao của một thập kỷ nghiên cứu bắt đầu từ một trong những mạng tích chập đầu-cuối đầu tiên được huấn luyện bằng lan truyền ngược :cite:`LeCun.Boser.Denker.ea.1989`. Đến năm 1998, LeNet-5 đã đạt tỷ lệ lỗi dưới 1% trên chữ số viết tay, sánh ngang với các máy vector hỗ trợ vốn thống trị học máy lúc bấy giờ, và các biến thể của nó đã được triển khai thương mại để đọc số tiền viết tay trên séc ngân hàng và phiếu gửi tiền ATM. LeNet đã cung cấp bằng chứng sớm và thuyết phục rằng một mạng học đầu-cuối có thể thay thế các quy trình thị giác được thiết kế thủ công tỉ mỉ.

<!--en:83a13027-->
## Kiến trúc LeNet

<!--en:3c5b9eb4-->
Ở mức tổng quan, LeNet chia tách rõ ràng thành hai giai đoạn như minh họa trong :numref:`img_lenet`: một *bộ mã hóa tích chập* (convolutional encoder) được xây dựng từ hai khối tích chập, theo sau là một *đầu phân loại kết nối đầy đủ* (dense classification head) gồm ba tầng kết nối đầy đủ.

<!--en:b734da0c-->
![Luồng dữ liệu trong LeNet trên một ảnh Fashion-MNIST cỡ $28\times28$, với các bản đồ đặc trưng được vẽ đúng tỷ lệ. Mỗi cửa sổ tô bóng tạo ra đơn vị sẫm màu mà nó trỏ tới ở tầng tiếp theo. Ba tầng kết nối đầy đủ có 120, 84 và 10 đầu ra.](../img/lenet.svg)

<!--en:9c8ccaf1-->
Mỗi khối tích chập ghép cặp một tầng tích chập cỡ $5\times5$ và hàm kích hoạt sigmoid với một tầng gộp trung bình cỡ $2\times2$ có sải bước 2. Tầng tích chập thứ nhất xuất ra 6 kênh và tầng thứ hai xuất ra 16 kênh.

<!--en:e1eac88f-->
Đầu ra của bộ mã hóa có kích thước ưu tiên kênh trước là `(batch_size, channels, height, width)`.

<!--en:faa798a0-->
Đầu ra của bộ mã hóa có kích thước ưu tiên kênh sau là `(batch_size, height, width, channels)`.

<!--en:2385e032-->
Để nối bộ mã hóa tích chập với khối kết nối đầy đủ, chúng ta trải phẳng các bản đồ đặc trưng không gian của mỗi mẫu thành một vector duy nhất, tạo ra một ma trận hai chiều với mỗi hàng ứng với một mẫu trong minibatch. Ba tầng kết nối đầy đủ sau đó chiếu vector này qua 120 và 84 đơn vị ẩn tới 10 logit đầu ra, mỗi logit cho một lớp, giống hệt như trong hồi quy softmax.

<!--en:918076a4-->
Lưu ý rằng đây là phiên bản sư phạm tiêu chuẩn của LeNet-5 chứ không phải bản sao lịch sử chính xác từng chi tiết. Phiên bản này giữ nguyên cấu trúc tích chập xen kẽ gộp cũng như độ rộng các tầng (6, 16, 120 và 84) của mạng năm 1998, đồng thời đơn giản hóa các chi tiết cũ hiếm khi còn dùng ngày nay (chẳng hạn như hàm kích hoạt $\tanh$ có hệ số tỷ lệ, hệ số tỷ lệ và hệ số điều chỉnh học được của tầng gộp, kết nối kênh thưa giữa hai tầng tích chập và các đơn vị đầu ra hàm cơ sở bán kính). Tuy nhiên, một chi tiết lịch sử vẫn hiện diện rõ trong mã nguồn của chúng ta: LeNet-5 nguyên bản nhận đầu vào cỡ $32\times32$. Các chữ số MNIST có cỡ $28\times28$, và bài báo năm 1998 đã bao quanh chúng bằng hai điểm ảnh nền ở mỗi phía để các nét viết gần mép chữ số vẫn nằm trọn trong vùng tiếp nhận của các bộ phát hiện đặc trưng ở tầng cao nhất. Hai điểm ảnh đệm ở tầng tích chập đầu tiên thực hiện đúng nhiệm vụ đó, giúp phép tích chập cỡ $5\times5$ đầu tiên một lần nữa tạo ra đầu ra cỡ $28\times28$.

<!--en:0d5281e2-->
Trước khi định nghĩa mạng, chúng ta viết hàm `init_cnn` để khởi tạo toàn bộ trọng số tích chập và tuyến tính bằng phương pháp khởi tạo đều Xavier (:numref:`subsec_xavier`).

<!--en:a66f8205-->
Với các framework học sâu hiện đại, việc lắp ghép `LeNet` chỉ đòi hỏi một khối `Sequential` duy nhất là `self.net` nối chuỗi hai giai đoạn tích chập–gộp với ba tầng kết nối đầy đủ, đồng thời đặt mọi hệ số điều chỉnh bằng số không.

<!--en:f459d050-->
## Kích thước các tầng

<!--en:b0274796-->
Vì chỉ một giá trị đệm lệch khớp hoặc một tầng trải phẳng bị bỏ quên cũng làm dịch chuyển mọi kích thước tensor phía sau, một thói quen tốt là kiểm tra các kích thước trung gian trước khi bắt đầu huấn luyện. :numref:`img_lenet_vert` sơ đồ hóa LeNet theo ký hiệu rút gọn kèm kích thước tensor kỳ vọng tại mỗi ranh giới. Để kiểm tra xem bản lập trình của chúng ta có khớp với sơ đồ này không, ta truyền một tensor giả một kênh cỡ $28 \times 28$ qua mô hình và in kích thước đầu ra sau mỗi tầng. Ta đóng gói bước chẩn đoán này thành phương thức `layer_summary` trên `d2l.Classifier` để có thể tái sử dụng cho các kiến trúc sâu hơn ở chương tiếp theo.

<!--en:1867a293-->
![Ký hiệu rút gọn cho LeNet. Bên cạnh mỗi mũi tên là kích thước của tensor mà nó mang theo, viết dưới dạng số_kênh@chiều_cao×chiều_rộng.](../img/lenet-vert.svg)

<!--en:2122c23a-->
Các kích thước được in ra khớp chính xác với :numref:`img_lenet_vert` và tuân theo các quy tắc tính kích thước đầu ra từ :numref:`sec_padding`. Một hạt nhân cỡ $5\times5$ không đệm làm giảm chiều cao và chiều rộng đi 4: tầng tích chập đầu tiên của chúng ta thêm 2 điểm ảnh đệm mỗi phía để bảo toàn độ phân giải $28\times28$, trong khi tầng thứ hai không dùng đệm và thu nhỏ từ $14\times14$ xuống $10\times10$. Mỗi tầng gộp trung bình cỡ $2\times2$ chia đôi cả hai chiều không gian ($28 \to 14$ và $10 \to 5$). Trong khi đó, chiều sâu kênh mở rộng từ 1 lên 6 rồi 16 khi bộ mã hóa đánh đổi độ phân giải không gian lấy các biểu diễn đặc trưng phong phú hơn. Việc trải phẳng tensor cuối cùng cỡ $16 \times 5 \times 5$ mang lại một vector 400 chiều, sau đó được khối kết nối đầy đủ nén dần xuống còn 10 logit lớp.

<!--en:f6e676b8-->
## Số tham số và phép nhân-cộng

<!--en:713fe72e-->
Sau khi đã xác minh kích thước đầu ra của mọi tầng, chúng ta có thể kiểm đếm cả bộ nhớ tham số lẫn chi phí số học. Nhắc lại từ :numref:`subsec_multi-output-channels` rằng một tầng tích chập có $c_\textrm{i}$ kênh đầu vào, $c_\textrm{o}$ kênh đầu ra và hạt nhân cỡ $k\times k$ lưu trữ $c_\textrm{i} c_\textrm{o} k^2$ trọng số cộng thêm $c_\textrm{o}$ hệ số điều chỉnh, đồng thời tái sử dụng mỗi trọng số một lần tại từng vị trí không gian đầu ra. Ngược lại, một tầng kết nối đầy đủ chỉ sử dụng mỗi trọng số đúng một lần cho mỗi mẫu. :numref:`tab_lenet_cost` phân tích chi tiết các con số này trên toàn bộ LeNet.

<!--en:2bc4477b-->
:Số tham số và số phép nhân-cộng trên mỗi mẫu của các tầng trong LeNet. Các tầng gộp và kích hoạt không có tham số.

<!--en:ca5784dc-->
| tầng | đầu ra | tham số | phép nhân-cộng |

<!--en:bc4602f5-->
| tích chập cỡ $5\times5$, 1 lên 6 kênh | 6@28×28 | $150 + 6 = 156$ | $150 \times 784 = 117{,}600$ |

<!--en:6c059c52-->
| tích chập cỡ $5\times5$, 6 lên 16 kênh | 16@10×10 | $2{,}400 + 16 = 2{,}416$ | $2{,}400 \times 100 = 240{,}000$ |

<!--en:8d330626-->
| kết nối đầy đủ, 400 xuống 120 | 120 | $48{,}000 + 120 = 48{,}120$ | $48{,}000$ |

<!--en:bcec0073-->
| kết nối đầy đủ, 120 xuống 84 | 84 | $10{,}080 + 84 = 10{,}164$ | $10{,}080$ |

<!--en:26c8e770-->
| kết nối đầy đủ, 84 xuống 10 | 10 | $840 + 10 = 850$ | $840$ |

<!--en:4dfec91a-->
| tổng cộng | | $61{,}706$ | $416{,}520$ |

<!--en:12fbcf12-->
Bảng phân tích làm nổi bật sự phân chia đáng chú ý giữa bộ nhớ và tính toán vốn lặp đi lặp lại trong thiết kế CNN. Hai tầng tích chập chỉ chiếm 4% số tham số của LeNet nhưng thực hiện tới 86% số phép nhân-cộng, bởi mỗi trọng số hạt nhân đều được tính trên toàn bộ lưới không gian. Ngược lại, riêng tầng kết nối đầy đủ đầu tiên đã nắm giữ 78% số tham số trong khi chỉ đóng góp 12% khối lượng số học. So với mô hình MLP cho Fashion-MNIST trước đó (203 530 tham số và khoảng 203 000 phép nhân-cộng mỗi ảnh), LeNet sử dụng chưa đầy một phần ba số tham số nhưng thực hiện khối lượng tính toán gấp khoảng hai lần.

<!--en:4723154f-->
## Huấn luyện

<!--en:775533ff-->
Giống như với MLP, chúng ta huấn luyện LeNet bằng cách cực tiểu hóa mất mát entropy chéo với SGD theo minibatch trong 30 epoch, sử dụng kích thước minibatch là 128 (bằng một nửa mức 256 của MLP). Tuy nhiên, một siêu tham số phải thay đổi đáng kể: tốc độ học. Vì đạo hàm của hàm kích hoạt sigmoid không bao giờ vượt quá $1/4$ (:numref:`subsec_activation-functions`), gradient truyền ngược về tầng tích chập đầu tiên bị suy giảm qua bốn hàm sigmoid liên tiếp. Ở tốc độ học 0.1 của MLP, quá trình huấn luyện diễn ra rất ì ạch: độ chính xác kiểm định loanh quanh mức đoán ngẫu nhiên trong hai đến bốn epoch đầu và chỉ leo lên khoảng 73% sau 10 epoch. Do đó, ta nâng tốc độ học lên 2.0 (hệ số gấp hai mươi lần được tinh chỉnh thực nghiệm, phản ánh thang độ gradient nhỏ hơn).

<!--en:ffc3de5f-->
Như trong :numref:`subsec_device_aware_trainer`, `d2l.Trainer` tự động chuyển quá trình huấn luyện sang GPU khi có sẵn.

<!--en:b2055964-->
Sau 30 epoch, LeNet đạt độ chính xác kiểm định khoảng 88–90%, cải thiện so với mức ~87% của MLP dù có chưa đầy một phần ba số tham số.

<!--en:225296ea-->
Hãy quan sát kỹ cả phần đầu của đường cong huấn luyện. Chỉ phụ thuộc vào khởi tạo ngẫu nhiên, đôi khi độ chính xác tăng lên ngay lập tức, trong khi ở các lần chạy khác nó lơ lửng quanh mức đoán ngẫu nhiên (10%) với hàm mất mát ghim gần $\ln 10 \approx 2.3$ suốt vài epoch trước khi bất ngờ bứt lên. Trong giai đoạn đi ngang ban đầu đó, mạng dự đoán các xác suất đều gần như hệt nhau cho mọi ảnh: sau khi đi qua bốn tầng sigmoid, các biến thiên phụ thuộc đầu vào trong logit ban đầu quá nhỏ để phân tách các lớp. Chúng ta sẽ định lượng hiệu ứng tiêu biến tín hiệu này trong một bài tập bên dưới, và sẽ thấy chính vùng đi ngang ấy xuất hiện trở lại trong thí nghiệm xáo trộn điểm ảnh.

<!--en:3b95e448-->
### Đặc trưng học được

<!--en:8652eca9-->
Đối với hồi quy softmax, chúng ta có thể trực quan hóa trực tiếp trọng số của từng lớp thành một ảnh mẫu cỡ $28\times28$ (:numref:`sec_softmax_scratch`), và tương tự mỗi đơn vị ẩn của MLP đánh trọng số lên các vị trí điểm ảnh cố định (:numref:`sec_mlp-implementation`). Ngược lại, một hạt nhân của tầng tích chập không gắn cố định với bất kỳ điểm ảnh cụ thể nào: nó chỉ là một mảnh trọng số cỡ $5\times5$ rất khó diễn giải nếu xét riêng lẻ. Để hiểu tầng tích chập đầu tiên đã khám phá ra điều gì, trước tiên ta lấy một chiếc giày thể thao (lớp 7) và một chiếc áo sơ mi (lớp 6) từ một minibatch kiểm định vào tensor hai ảnh `X`.

<!--en:eebfd86c-->
Tiếp theo, chúng ta truyền `X` qua tầng tích chập đầu tiên và hàm kích hoạt sigmoid của nó để trích xuất sáu bản đồ đặc trưng `maps` cỡ $28 \times 28$ cùng các hạt nhân `kernels` cỡ $5 \times 5$ đã học.

<!--en:2a6b26c1-->
Bây giờ chúng ta có thể hiển thị sáu hạt nhân `kernels` ở hàng trên cùng phía trên các ảnh đầu vào `images` và sáu bản đồ đặc trưng `maps` sau sigmoid của chúng, co giãn độc lập từng ô từ giá trị nhỏ nhất (đen) đến giá trị lớn nhất (trắng).

<!--en:84a317cb-->
Qua nhiều lần chạy huấn luyện, hai họ bản đồ đặc trưng riêng biệt luôn xuất hiện nhất quán. Một số kênh đóng vai trò như bộ phát hiện độ sáng cục bộ hoặc tiền cảnh, tái tạo hình bóng đặc của trang phục (sáng trên nền tối hoặc đảo ngược). Các kênh còn lại sáng lên có chọn lọc dọc theo đường viền trang phục, đặc biệt là biên trái hoặc biên phải. Kiểm tra các hạt nhân cỡ $5\times5$ của chúng cho thấy cách chúng thực hiện điều đó: các cột sáng nằm cạnh các cột tối, tạo thành những biến thể nhiều hàng học được của hạt nhân phát hiện biên dọc $(1, -1)$ thiết kế thủ công từ :numref:`subsec_edge_detection`. Trước đây, chúng ta phải cung cấp một bản đồ biên mục tiêu tường minh để hạ gradient học được bộ lọc biên; còn ở đây, chỉ được cung cấp điểm ảnh trang phục thô và nhãn lớp, LeNet tự khám phá ra rằng các biên và hình bóng là những khối xây dựng hữu ích cho phân loại thị giác. (Việc phân công vai trò cụ thể giữa sáu kênh thay đổi tùy theo từng lần chạy.)

<!--en:4a8cca01-->
### Điểm ảnh bị xáo trộn

<!--en:b6768043-->
Chúng ta nên đặt bao nhiêu niềm tin vào mức tăng 1–3 điểm phần trăm so với MLP? Nếu xét riêng lẻ, biên độ đó có thể bị nhiễu: độ chính xác kiểm định của MLP dao động khoảng một điểm qua từng epoch (:numref:`sec_mlp-implementation`), và LeNet còn khác biệt ở độ sâu, hàm kích hoạt lẫn tốc độ học. Một thí nghiệm có đối chứng chặt chẽ hơn sẽ loại bỏ mảnh thông tin duy nhất mà chỉ phép tích chập mới khai thác: tính kề cận không gian. Quay lại thí nghiệm tưởng tượng ở phần mở đầu chương, ta rút một phép hoán vị ngẫu nhiên cố định cho 784 vị trí điểm ảnh và áp dụng đúng thứ tự sắp xếp lại đó cho mọi ảnh huấn luyện và kiểm định.

<!--en:bfb39243-->
Bây giờ chúng ta áp dụng `shuffle_pixels` với phép hoán vị dùng chung `perm` này cho mọi ảnh trong tập huấn luyện và tập kiểm định của `data_shuffled`.

<!--en:fa4a499d-->
Trực quan hóa một minibatch kiểm định từ `data_shuffled` xác nhận rằng việc hoán vị 784 tọa độ điểm ảnh đã phá hủy mọi đường viền trang phục có thể nhận biết, chỉ để lại các mẫu trông như nhiễu tĩnh thuần túy đối với mắt người.

<!--en:ab4a5b04-->
Một MLP hoàn toàn không phân biệt được phép hoán vị này, và chúng ta thậm chí không cần huấn luyện lại để chứng minh lý do: việc hoán vị tọa độ đầu vào chỉ đơn thuần sắp xếp lại các hàng của ma trận trọng số đầu tiên $\mathbf{W}^{(1)}$. Vì mọi trọng số đều được khởi tạo độc lập và có cùng phân phối, việc huấn luyện trên các điểm ảnh xáo trộn đồng nhất về mặt thống kê với huấn luyện trên ảnh gốc, mang lại cùng độ chính xác ~87%. Tuy nhiên, đối với LeNet, việc xáo trộn phá hủy tính cục bộ không gian: mỗi hạt nhân cỡ $5\times5$ giờ đây đọc 25 điểm ảnh nằm rải rác ngẫu nhiên khắp trang phục gốc. Hãy huấn luyện lại LeNet với đúng các thiết lập đó trên tập dữ liệu đã xáo trộn và vẽ hai đường cong kiểm định cạnh nhau.

<!--en:8e6425cd-->
Trên các điểm ảnh bị xáo trộn, LeNet giảm vài điểm phần trăm xuống còn khoảng 85–86% trong một lần chạy điển hình, ngang bằng hoặc thấp hơn đôi chút so với MLP. Khi cấu trúc lân cận không gian bị phá hủy, lợi thế của LeNet biến mất, xác nhận rằng ưu thế của nó trước MLP đến trực tiếp từ thiên kiến quy nạp tích chập.

<!--en:313a1350-->
Lưu ý rằng vùng đi ngang ở mức đoán ngẫu nhiên ban đầu cũng có thể xuất hiện trở lại tại đây và khó đoán không kém. Trong khi trên ảnh có thứ tự hiện tượng này hiếm khi kéo dài quá vài epoch, trên ảnh bị xáo trộn một khởi tạo kém may mắn đôi lúc có thể khiến mô hình mắc kẹt gần mức ngẫu nhiên trong phần lớn 30 epoch, kéo độ chính xác cuối cùng xuống thấp hơn nữa. Sự bất ổn đó bắt nguồn từ việc xếp chồng bốn hàm kích hoạt sigmoid chứ không phải từ bản thân thứ tự điểm ảnh; ngay cả trong những lần chạy thoát khỏi vùng đi ngang ngay lập tức, LeNet trên điểm ảnh xáo trộn cũng không bao giờ vượt qua MLP.

<!--en:eab348fa-->
Cuối cùng, hãy kết nối LeNet trở lại với các nguyên lý đối xứng của :numref:`sec_why-conv`. Các bộ phân loại ảnh lý tưởng sẽ có các tầng đặc trưng đẳng biến tịnh tiến nghiêm ngặt và đầu ra bất biến tịnh tiến nghiêm ngặt, nhưng LeNet không đạt được chính xác cả hai tính chất này: các phép tích chập có đệm làm phá vỡ tính đẳng biến gần viền, phép gộp chỉ hấp thụ các dịch chuyển nằm gọn trong một khối gộp (:numref:`sec_pooling`), và việc trải phẳng các bản đồ cuối cùng cỡ $5\times5$ gán các trọng số kết nối đầy đủ riêng biệt cho từng ô không gian. Khả năng chịu dịch chuyển của LeNet vì thế chỉ mang tính từng phần: đủ cho Fashion-MNIST nơi mọi trang phục đều được căn giữa gọn gàng, nhưng chưa thỏa đáng cho các khung cảnh tự do không ràng buộc.

<!--en:783e6248-->
Tổng hợp lại, hai thí nghiệm của chúng ta chứng minh rằng một CNN có thể bắt kịp và vượt qua MLP khi dùng chưa đầy một phần ba số tham số, chính bởi cơ chế chia sẻ trọng số cho phép mỗi hạt nhân học một mẫu thị giác cục bộ một lần rồi phát hiện nó ở bất cứ đâu trên lưới. Trên các ảnh nhỏ cỡ $28\times28$, hiệu quả đó chỉ là một điểm cộng khiêm tốn; nhưng trên các bức ảnh hàng triệu điểm ảnh được bàn luận trong :numref:`sec_why-conv`, nơi một tầng kết nối đầy đủ đơn lẻ đòi hỏi tới một tỷ trọng số, chính nguyên lý này quyết định liệu mô hình có thể xây dựng được hay không. Việc làm cho các mạng tích chập sâu *dễ huấn luyện* ở quy mô lớn là thách thức tiếp theo, và sự hội tụ chậm chạp, thất thường của bốn tầng sigmoid trong LeNet đã sớm gợi mở vì sao các kiến trúc hiện đại phải tiến hóa vượt xa năm 1998.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:48f23353-->
LeNet ghép cặp một bộ mã hóa tích chập (đánh đổi dần độ phân giải không gian lấy các biểu diễn kênh sâu hơn) với một đầu phân loại kết nối đầy đủ gồm ba tầng. Các tầng tích chập của nó chỉ nắm giữ 4% số tham số nhưng thực hiện 86% số phép nhân-cộng, trong khi riêng tầng kết nối đầy đủ đầu tiên đã chiếm tới 78% số tham số. Được huấn luyện dưới cùng thiết lập SGD 30 epoch như MLP của :numref:`sec_mlp-implementation`, LeNet đạt độ chính xác kiểm định ~88–90% trên Fashion-MNIST (so với ~87% của MLP) với chưa đầy một phần ba số tham số, tự động học các bộ lọc hình bóng và biên dọc chỉ từ nhãn lớp. Việc xáo trộn vị trí điểm ảnh xóa sạch mức tăng đó, qua đó cô lập tính cục bộ không gian làm nguồn gốc của lợi thế này. Đồng thời, việc lan truyền gradient qua bốn tầng sigmoid buộc phải dùng tốc độ học lớn hơn nhiều (2.0 thay vì 0.1) và gây ra các giai đoạn đi ngang khó đoán ở đầu quá trình huấn luyện.

<!--en:c044f774-->
Mặc dù bản thiết kế tổng thể gồm bộ mã hóa cộng đầu phân loại vẫn giữ vai trò nền tảng, hầu như mọi thành phần riêng lẻ của LeNet đều đã được hiện đại hóa kể từ đó: ReLU thay thế sigmoid, gộp cực đại và tích chập có sải bước thay thế gộp trung bình, gộp trung bình toàn cục theo sau bởi một tầng tuyến tính duy nhất thay thế các đầu kết nối đầy đủ nặng nề, và các tầng chuẩn hóa giúp ổn định quá trình huấn luyện sâu. Trong chương tiếp theo, bắt đầu với AlexNet (:numref:`sec_alexnet`), chúng ta sẽ lần theo từng bước tiến kiến trúc này khi các mạng mở rộng về độ sâu, độ rộng và độ phân giải.

<!--en:2294243a-->
## Bài tập

<!--en:13b58d32-->
1. [code] **Các thành phần hiện đại.** Hãy huấn luyện lại `LeNet` với những thay đổi dưới đây, sử dụng các thiết lập huấn luyện của mục này, rồi so sánh độ chính xác kiểm định của từng biến thể sau 30 epoch với kết quả của `LeNet`.
    1. Hãy thay thế gộp trung bình bằng gộp cực đại.
    1. Hãy thay thế các hàm kích hoạt sigmoid bằng ReLU. Nếu hàm mất mát phân kỳ hoặc độ chính xác dậm chân ở mức đoán ngẫu nhiên, hãy giảm tốc độ học cho đến khi huấn luyện thành công và báo cáo tốc độ học bạn đã sử dụng.
    1. Hãy thực hiện đồng thời cả hai thay đổi trên và gọi mô hình thu được là LeNet hiện đại hóa. Thay đổi nào trong hai thay đổi đóng góp phần lớn sự khác biệt về độ chính xác?
    1. ● Với các trọng số của mô hình ngay khi bắt đầu huấn luyện, hãy đo cho cả `LeNet` và LeNet hiện đại hóa chuẩn của gradient hàm mất mát theo hạt nhân của tầng tích chập đầu tiên, cùng độ lệch chuẩn của các logit trên một minibatch. Phép suy dẫn khởi tạo Xavier trong :numref:`subsec_xavier` giả định đầu vào có trung bình bằng số không và không có phi tuyến. Hãy sử dụng kỳ vọng đầu ra của hàm sigmoid và độ dốc $\sigma'(0) = 1/4$ của nó để giải thích các số đo của bạn, tốc độ học mà `LeNet` cần và các epoch ở mức đoán ngẫu nhiên lúc bắt đầu huấn luyện.
   :exlabel:`ex_lenet-modern-components`

<!--en:01889a98-->
2. [code] **Tập MNIST gốc.** Hãy viết một lớp dữ liệu `MNIST` bằng cách điều chỉnh `d2l.FashionMNIST`, rồi huấn luyện cả `LeNet` và MLP của :numref:`sec_mlp-implementation` trên đó với các thiết lập mà mỗi mô hình sử dụng cho Fashion-MNIST. :citet:`LeCun.Bottou.Bengio.ea.1998` báo cáo tỷ lệ lỗi kiểm tra dưới 1% cho LeNet-5 trên MNIST.
    1. Hãy so sánh tỷ lệ lỗi kiểm định của `LeNet` với con số này. Cả hai được đo trên cùng một tập ảnh: giống như với Fashion-MNIST, tập kiểm định của chúng ta chính là tập kiểm tra chính thức của bộ dữ liệu.
    1. Với mỗi bộ dữ liệu, hãy tính hiệu và tỷ số giữa tỷ lệ lỗi kiểm định của hai mạng. :numref:`sec_fashion_mnist` nhận định rằng MNIST làm cho sự khác biệt giữa các lớp mô hình trở nên khó thấy hơn. Mỗi thước đo trong hai thước đo trên có ủng hộ nhận định này không?

<!--en:acca566c-->
3. [code] **Các bản đồ đặc trưng sâu hơn.** Phần nội dung bài học đã vẽ các bản đồ đặc trưng của tầng tích chập thứ nhất.
    1. Hãy hiển thị 16 bản đồ đặc trưng của tầng tích chập thứ hai của `LeNet` đã huấn luyện, ngay sau hàm sigmoid của nó, cho các ảnh kiểm định thuộc hai lớp dễ nhầm lẫn với nhau, ví dụ áo len chui đầu và áo khoác. Bạn còn có thể nói rõ một kênh phản ứng với đặc trưng gì không? Những kênh nào khác biệt nhiều nhất giữa hai lớp?
    1. Hãy huấn luyện LeNet hiện đại hóa của bài tập :exref:`ex_lenet-modern-components` và đo giá trị kích hoạt cực đại của mỗi tầng trong hai tầng tích chập, lấy sau hàm ReLU, trên các ảnh kiểm định Fashion-MNIST, trên các bức ảnh ngoài phân phối như ảnh mèo hoặc ô tô và trên nhiễu ngẫu nhiên đều. Hãy chuyển mỗi bức ảnh thành ảnh xám cỡ $28 \times 28$ và giữ mọi đầu vào trong đoạn $[0, 1]$, tức miền giá trị điểm ảnh của `d2l.FashionMNIST`. Các giá trị cực đại đối với ảnh chụp và nhiễu nằm bên trong hay nằm hẳn bên ngoài miền giá trị quan sát được trên các ảnh kiểm định?

<!--en:6490782e-->
4. [code] **Trang phục bị dịch chuyển.** Phần nội dung bài học đã lập luận rằng `LeNet` chỉ chịu được dịch chuyển một phần.
    1. Hãy dịch chuyển mọi ảnh kiểm định sang phải lần lượt một, hai và bốn điểm ảnh, điền số không vào các cột trống vừa tạo ra, rồi đo độ chính xác kiểm định của `LeNet` đã huấn luyện trên từng tập ảnh dịch chuyển. Mạng chịu được những mức dịch chuyển nào? Hãy liên hệ kết quả bạn tìm thấy với hai tầng gộp và với đầu kết nối đầy đủ.
    1. Hãy giải thích vì sao việc huấn luyện `LeNet` trên các bản sao tịnh tiến của ảnh huấn luyện có thể cải thiện độ chính xác trên ảnh kiểm định bị dịch chuyển, mặc dù các tầng tích chập của nó đã chia sẻ trọng số trên mọi vị trí.

    *Phỏng theo Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    Chương 6.*

<!--en:f636dc67-->
5. [code] **Đầu kết nối đầy đủ.** ● :numref:`tab_lenet_cost` cho thấy tầng kết nối đầy đủ đầu tiên nắm giữ 78% số tham số của LeNet.
    1. Hãy thay thế toàn bộ đầu kết nối đầy đủ, từ bước trải phẳng cho tới tầng đầu ra, bằng phép gộp trung bình toàn cục theo sau là một tầng tuyến tính duy nhất từ 16 xuống 10 đơn vị. Mạng giờ đây có bao nhiêu tham số? Trước khi huấn luyện, hãy dự đoán xem độ chính xác kiểm định có thay đổi quá một điểm phần trăm so với `LeNet` hay không; sau đó hãy huấn luyện lại và so sánh.
    1. Thay vào đó, hãy nối trực tiếp đầu ra tích chập 400 chiều đã trải phẳng tới một tầng đầu ra tuyến tính 10 lớp. Mạng này có bao nhiêu tham số? Hãy huấn luyện lại và so sánh độ chính xác của hai đầu phân loại rút gọn với nhau cũng như với dự đoán của bạn. Phép so sánh này cho thấy điều gì về nơi dung lượng của LeNet được sử dụng?

    *Phỏng theo Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    Chương 6.*

<!--en:882b13af-->
[Thảo luận](https://d2l.discourse.group/t/73)

<!--en:c3a0473c-->
[Thảo luận](https://d2l.discourse.group/t/74)

<!--en:5d436cd1-->
[Thảo luận](https://d2l.discourse.group/t/275)

<!--en:65c2bcd0-->
[Thảo luận](https://d2l.discourse.group/t/18000)

<!--en:d77a1722-->
Mạng nơ-ron tích chập (LeNet)<br>**bộ mã hóa tích chập · đầu kết nối đầy đủ · phân tách tham số so với FLOP · bộ lọc học được · phép kiểm tra xáo trộn điểm ảnh**

<!--en:492c0a27-->
::: {.slide title="Đặt CNN không gian đối đầu với MLP trải phẳng"}

<!--en:81cd2726-->
[Động lực và chuẩn đánh giá Fashion-MNIST]{.kicker}

<!--en:c4ed34fa-->
- **MLP ở §{num:chap_perceptrons} ($784 \to 256 \to 10$):** Trải phẳng ảnh cỡ $28 \times 28$, dùng **$203{,}530$ tham số** để đạt độ chính xác kiểm định $\approx 87\%$.

<!--en:b1c34e5d-->
- **CNN không gian LeNet-5:** Bảo toàn tính cục bộ 2D và chia sẻ hạt nhân cỡ $5 \times 5$ trên không gian, đạt **$\approx 88\text{--}90\%$** với **ít tham số hơn $3.3\times$** ($61{,}706$).

<!--en:8759dcc1-->
- **Phép kiểm tra có đối chứng:** Hoán vị toàn bộ 784 điểm ảnh để cô lập thiên kiến quy nạp không gian.

<!--en:e50f452a-->
::: {.slide title="Kiến trúc LeNet: bộ mã hóa cộng đầu kết nối đầy đủ"}

<!--en:c5f70411-->
[Hai khối tích chập theo sau bởi ba tầng kết nối đầy đủ]{.kicker}

<!--en:22a096cd-->
LeNet chia thành một **bộ mã hóa tích chập** (đánh đổi độ phân giải không gian $28 \to 14 \to 10 \to 5$ lấy chiều sâu kênh $1 \to 6 \to 16$) và một **đầu phân loại kết nối đầy đủ** ($400 \to 120 \to 84 \to 10$):

<!--en:bb36daae-->
- **Khối tích chập 1:** Tích chập cỡ $5 \times 5$ ($1 \to 6$ kênh, $p=2, s=1$) $\to$ Sigmoid $\to$ AvgPool cỡ $2 \times 2$ ($s=2$).

<!--en:04c80968-->
- **Khối tích chập 2:** Tích chập cỡ $5 \times 5$ ($6 \to 16$ kênh, $p=0, s=1$) $\to$ Sigmoid $\to$ AvgPool cỡ $2 \times 2$ ($s=2$).

<!--en:11db2e6e-->
- **Đầu kết nối đầy đủ:** Trải phẳng ($16 \times 5 \times 5 = 400$) $\to$ Kết nối đầy đủ ($120$) $\to$ Sigmoid $\to$ Kết nối đầy đủ ($84$) $\to$ Sigmoid $\to$ Kết nối đầy đủ ($10$).

<!--en:307e5639-->
::: {.slide title="LeNet-5 lịch sử (1998) so với LeNet sư phạm"}

<!--en:9b1af922-->
[Vì sao tầng đầu tiên dùng đệm p = 2 trên ảnh 28×28]{.kicker}

<!--en:fcb91f01-->
- **Đệm $p = 2$ ở Conv1:** Đệm ảnh Fashion-MNIST cỡ $28 \times 28$ lên $32 \times 32$ để khớp với lưới đầu vào cỡ $32 \times 32$ của bài báo năm 1998.

<!--en:7781f7c1-->
- **Các thành phần cơ bản được đơn giản hóa:** Dùng sigmoid chuẩn $\sigma(x)$, AvgPool cỡ $2 \times 2$ không tham số, kết nối toàn bộ $6 \to 16$ ở Conv2 và entropy chéo softmax tuyến tính thay vì các đơn vị RBF Euclid.

<!--en:bacd5e5b-->
::: {.slide title="Lập trình LeNet dưới dạng một mô-đun tuần tự"}

<!--en:e3a9c3b8-->
[Khởi tạo trọng số đều Xavier và chồng tầng tuần tự]{.kicker}

<!--en:e20fcc30-->
Khởi tạo Xavier cho mọi trọng số rồi xếp chồng bộ mã hóa cùng đầu kết nối đầy đủ trong một khối `Sequential`:

<!--en:b6da03f3-->
::: {.slide title="Truy vết kích thước tensor qua LeNet" layout="tall-output"}

<!--en:4f849f5f-->
[Thu hẹp không gian và mở rộng kênh qua từng tầng]{.kicker}

<!--en:dc839126-->
::: {.slide title="Nơi lưu trữ tham số so với nơi diễn ra FLOP"}

<!--en:6b0789e3-->
[Tính bất đối xứng cơ bản giữa bộ nhớ và tính toán của CNN]{.kicker}

<!--en:6fe2c2f9-->
- **Tích chập ($4.2\%$ tham số, $85.9\%$ MAC):** Conv1 ($156$ tham số) và Conv2 ($2{,}416$ tham số) tái sử dụng mỗi trọng số trên $784$ và $100$ vị trí không gian ($357{,}600$ MAC).

<!--en:b2f786a6-->
- **Đầu kết nối đầy đủ ($95.8\%$ tham số, $14.1\%$ MAC):** `Dense1` ($400 \to 120$) giữ **$78\%$ tổng số trọng số** ($48{,}120$) nhưng chỉ thực thi một lần mỗi ảnh.

<!--en:0cef38df-->
::: {.slide title="Cạm bẫy: bốn hàm sigmoid và tiêu biến gradient"}

<!--en:4f83174a-->
[Vì sao LeNet cần tốc độ học 2.0 thay vì 0.1 của MLP]{.kicker}

<!--en:e11c7a95-->
- **Trần đạo hàm $\sigma'(x) \le \tfrac{1}{4}$:** Gradient tại Conv1 mang bốn thừa số $\sigma'$, có tích tối đa là $(1/4)^4 = 1/256$.

<!--en:2080985e-->
- **Vùng đi ngang ban đầu tại $\ln 10 \approx 2.30$:** Các hàm sigmoid cụm lại gần $0.5$, làm triệt tiêu phương sai của logit khi bắt đầu huấn luyện.

<!--en:3ff26384-->
- **Bù trừ:** LeNet cổ điển đòi hỏi $\eta = 2.0$ (cao gấp $20\times$ so với mức $\eta = 0.1$ của MLP dùng ReLU).

<!--en:0a3764ba-->
::: {.slide title="Huấn luyện LeNet trên Fashion-MNIST"}

<!--en:07c0ec53-->
[30 epoch SGD theo minibatch (kích thước batch 128, lr = 2.0)]{.kicker}

<!--en:7679eaff-->
- **Quỹ đạo:** Sau một vùng đi ngang phụ thuộc khởi tạo tại $\mathcal{L} \approx 2.30$ (từ không có đến vài epoch), độ chính xác kiểm định đạt **$\approx 88\text{--}90\%$** (ít tham số hơn $3.3\times$ so với MLP).

<!--en:57cf3c2b-->
::: {.slide title="Trích xuất hạt nhân và bản đồ đặc trưng tầng đầu tiên"}

<!--en:b780b779-->
[Thăm dò Conv1 trên ảnh giày thể thao và áo sơ mi kiểm định]{.kicker}

<!--en:dbb9208b-->
Khác với các mẫu toàn cục cỡ $28 \times 28$ của tầng kết nối đầy đủ, Conv1 học sáu hạt nhân cục bộ cỡ $5 \times 5$. Để xem mỗi kênh phát hiện gì, ta trích xuất $6$ hạt nhân cỡ $5 \times 5$ đã học cùng các bản đồ đặc trưng cỡ $28 \times 28$ sau sigmoid trên ảnh một chiếc giày thể thao và một chiếc áo sơ mi:

<!--en:056731f1-->
::: {.slide title="Trực quan hóa bộ lọc biên và hình bóng mà LeNet học được"}

<!--en:22ed13d5-->
[Sự hình thành các bộ phát hiện biên có hướng chỉ từ nhãn lớp]{.kicker}

<!--en:443367df-->
::: {.slide title="Thí nghiệm có đối chứng: phép kiểm tra xáo trộn điểm ảnh"}

<!--en:942bfcb7-->
[Phá hủy tính kề cận không gian bằng một hoán vị ngẫu nhiên cố định]{.kicker}

<!--en:b2578795-->
- **Tính bất biến của MLP:** $(\mathbf{X}\mathbf{P})\mathbf{W}^{(1)} = \mathbf{X}(\mathbf{P}\mathbf{W}^{(1)})$ chỉ đơn thuần hoán vị các hàng khởi tạo độc lập cùng phân phối ($\approx 87\%$).

<!--en:710cd6d1-->
- **Phá vỡ tính cục bộ của CNN:** Mỗi cửa sổ cỡ $5 \times 5$ đọc 25 điểm ảnh nằm rải rác.

<!--en:4b2870ea-->
::: {.slide title="Trực quan hóa trang phục Fashion-MNIST bị xáo trộn điểm ảnh"}

<!--en:8561407b-->
[Cùng lượng thông tin, không còn hình học cục bộ]{.kicker}

<!--en:e6fdf370-->
Mỗi ảnh đã hoán vị vẫn chứa đúng 784 cường độ điểm ảnh theo một thứ tự tọa độ nhất quán, nhưng trông như nhiễu trắng thuần túy đối với thị giác con người:

<!--en:39c8f583-->
::: {.slide title="Điểm ảnh có thứ tự so với xáo trộn: tiên nghiệm không gian"}

<!--en:a08e4c47-->
[Huấn luyện lại LeNet trên Fashion-MNIST đã xáo trộn]{.kicker}

<!--en:8a230a85-->
::: {.slide title="Điểm ảnh có thứ tự so với xáo trộn: tiên nghiệm không gian (tiếp)"}

<!--en:a08e4c47-2-->
[Huấn luyện lại LeNet trên Fashion-MNIST đã xáo trộn]{.kicker}

<!--en:2338f6dd-->
- **Cô lập thiên kiến quy nạp:** Phá hủy tính cục bộ không gian 2D làm LeNet giảm $3\text{--}4$ điểm ($\approx 85\text{--}86\%$), xóa sạch lợi thế so với MLP.

<!--en:e114d365-->
::: {.slide title="Những điểm khiến LeNet chưa đạt tính bất biến dịch chuyển"}

<!--en:7de759d8-->
[Hiệu ứng viền ảnh, khối gộp cục bộ và đầu trải phẳng kết nối đầy đủ]{.kicker}

<!--en:66464491-->
- **1. Viền được đệm:** Dịch chuyển gần khung hình làm thay đổi số lượng số không trong Conv1 ($p=2$).

<!--en:98278698-->
- **2. Các khối gộp cục bộ:** AvgPool cỡ $2 \times 2$ nhảy bậc bất cứ khi nào một đỉnh vượt qua ranh giới khối.

<!--en:8b5d249d-->
- **3. Đầu kết nối đầy đủ trải phẳng ($400 \to 120$):** Gán các trọng số riêng biệt cho từng ô trong lưới không gian cỡ $5 \times 5$.

<!--en:a07c408a-->
::: {.slide title="Ba mươi năm tiến hóa: từ LeNet đến các CNN hiện đại"}

<!--en:68b00a4d-->
[Cùng bản thiết kế bộ mã hóa cộng đầu phân loại, các thành phần được hiện đại hóa]{.kicker}

<!--en:749d9fe0-->
- **Lan truyền tín hiệu:** Các CNN hiện đại thay Sigmoid + Xavier bằng **ReLU/GELU + khởi tạo He + BatchNorm/LayerNorm + kết nối tắt phần dư**, loại bỏ sự suy giảm gradient bậc $(1/4)^L$.

<!--en:f466586f-->
- **Giảm độ phân giải và đầu phân loại:** Tích chập sải bước 2 và **gộp trung bình toàn cục** thay thế phép gộp trung bình và đầu kết nối đầy đủ 3 tầng.

<!--en:65ec60bc-->
::: {.slide title="Kiểm tra khái niệm: kiến trúc và chi phí của LeNet"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:99d3198b-->
- **1. Đầu gộp trung bình toàn cục:** Thay `Flatten + 3 Dense` ($59{,}134$ tham số) bằng GAP ($16 \times 5 \times 5 \to 16$) cộng một tầng tuyến tính $16 \to 10$ ($170$ tham số) giúp cắt giảm tổng số tham số của LeNet đi $22.5\times$ ($61{,}706 \to 2{,}742$).

<!--en:16a674c6-->
- **2. Vì sao cần giảm tốc độ học khi dùng ReLU:** ReLU có độ dốc đơn vị ($\sigma' = 1$ với $x>0$), loại bỏ bốn thừa số $\sigma' \le \tfrac{1}{4}$, nên $\eta = 2.0$ sẽ làm bùng nổ gradient.

<!--en:de9914b4-->
::: {.slide title="Tóm tắt và các ý chính: MLP so với LeNet"}

<!--en:c686688d-->
[Tổng hợp mục và chương]{.kicker}

<!--en:f04be9cc-->
| Chỉ số / thành phần | MLP ở §{num:chap_perceptrons} ($784 \to 256 \to 10$) | LeNet cổ điển (bố cục 1998) | CNN hiện đại (xem trước §{num:chap_modern_cnn}) |

<!--en:57607b42-->
| **Số tham số** | $203{,}530$ ($98.6\%$ ở tầng 1) | **$61{,}706$** ($4.2\%$ tích chập, $95.8\%$ kết nối đầy đủ) | Khối cổ chai + đầu gộp trung bình toàn cục |

<!--en:9bb9d68b-->
| **Phép nhân-cộng / ảnh** | $\approx 203{,}000$ | **$416{,}520$** ($85.9\%$ ở các tầng tích chập) | Chiếm ưu thế bởi các tầng tích chập không gian |

<!--en:ba7a8c1b-->
| **Kích hoạt và tốc độ học** | ReLU, $\eta = 0.1$ | Sigmoid ($\sigma' \le 1/4$), $\eta = 2.0$ | ReLU / GELU + BatchNorm / LayerNorm |

<!--en:408688a4-->
| **Giảm mẫu và đầu phân loại** | Không có (trải phẳng đầu vào ngay từ đầu) | AvgPool cỡ $2 \times 2$ + đầu kết nối đầy đủ 3 tầng | Tích chập có sải bước / MaxPool + gộp trung bình toàn cục |

<!--en:dd2223d0-->
| **Fashion-MNIST (có thứ tự)** | $\approx 87\%$ | **$\approx 88\text{--}90\%$** (ít tham số hơn $3.3\times$) | $> 92\%$ với các giai đoạn phần dư sâu hơn |

<!--en:10033a07-->
| **Fashion-MNIST (xáo trộn)** | $\approx 87\%$ (bất biến hoán vị) | **$\approx 85\text{--}86\%$** (tính cục bộ bị phá hủy) | Giảm mạnh khi không còn lưới không gian |
