<!--en:d1b764e3-->
# Mạng tích chập hiệu quả

<!--en:a3a1ebfa-->
Các kiến trúc chúng ta nghiên cứu từ đầu chương đến giờ được thiết kế để chinh phục các bảng xếp hạng độ chính xác học thuật bằng GPU trong trung tâm dữ liệu. Thế nhưng khi triển khai ngoài thực tế, hàng loạt mạng tích chập phải chạy trên điện thoại thông minh, camera thông minh, xe tự hành và bo mạch nhúng, nơi độ trễ, dung lượng bộ nhớ và mức tiêu thụ pin là những ngân sách cứng: một mô hình vượt quá ngân sách đơn giản là không thể xuất xưởng, bất kể độ chính xác trên bộ chuẩn cao đến đâu. Hãy xét một chiếc điện thoại phân loại khung hình từ camera theo thời gian thực. VGG-16 cần 15.3 tỷ phép nhân-cộng cho một khung hình $224 \times 224$ duy nhất; ở tốc độ 30 khung hình mỗi giây, con số đó thành ra 460 tỷ phép nhân-cộng mỗi giây, trong khi 138 triệu tham số độ chính xác đơn của nó ngốn tới 550 MB RAM bên cạnh mọi ứng dụng khác trên thiết bị. Làm sao ta có thể thu nhỏ chi phí của mạng tích chập đi cả một bậc độ lớn, và sự đánh đổi về độ chính xác kéo theo là gì?

<!--en:c3fd22ce-->
Trong mục này, chúng ta khám phá ba ý tưởng lớn đằng sau thiết kế mạng tích chập hiệu quả. *Phân tách nhân tử* tách mỗi phép tích chập đầy đủ thành một bộ lọc không gian gọn nhẹ theo từng kênh đi kèm một tầng trộn kênh $1 \times 1$. *Mở rộng quy mô và tìm kiếm* cố định một khối xây dựng mạnh rồi tối ưu hóa có hệ thống độ sâu giai đoạn, độ rộng kênh và độ phân giải đầu vào. *Tái tham số hóa cấu trúc* huấn luyện kiến trúc đa nhánh để dễ tối ưu rồi hợp nhất đại số các nhánh đó thành một phép tích chập nhanh duy nhất khi triển khai. Xuyên suốt quá trình, ta đo kiểm trực tiếp phép phân tách nhân tử cả về độ chính xác lẫn thời gian chạy thực tế, qua đó rút ra một bài học đáng suy ngẫm: số lượng phép nhân-cộng lý thuyết hiếm khi phản ánh trọn vẹn tốc độ thực, và việc phân tách nhân tử có thắng được phương án đơn giản là thu hẹp một mô hình tích chập đầy đủ hay không phụ thuộc chặt chẽ vào quy mô bài toán.

<!--en:df769c4e-->
## Mạng tách biệt theo chiều sâu

<!--en:76f7fabc-->
Vì các phép tích chập không gian đầy đủ tiêu tốn phần lớn khối lượng số học của mạng tích chập, con đường trực tiếp nhất dẫn tới hiệu quả là phân tách ngay chính tầng tích chập.

<!--en:03abecf8-->
### Tích chập tách biệt theo chiều sâu

<!--en:0423d65d-->
Một phép tích chập đầy đủ tiêu chuẩn tăng chi phí theo $c_\textrm{i} c_\textrm{o}$ bởi mỗi kênh đầu ra đều đọc toàn bộ các kênh đầu vào qua bộ lọc không gian riêng của nó. Trong :numref:`subsec_resnext`, phép tích chập theo nhóm của ResNeXt đã phá vỡ liên kết toàn phần ấy bằng cách chia các kênh thành $g$ nhóm rời nhau, giới hạn mỗi nhóm đầu ra chỉ đọc nhóm đầu vào tương ứng và chia cả số trọng số lẫn số phép nhân-cộng cho $g$. Như minh họa trong :numref:`fig_conv_groups`, việc chia nhóm biến ma trận kết nối kênh dày đặc thành dạng đường chéo khối.

<!--en:644d83f5-->
![Các kênh đầu vào được mỗi kênh đầu ra đọc, với 8 kênh đầu vào và 8 kênh đầu ra. Mỗi ô tô đậm là một hạt nhân cỡ $k_\textrm{h}\times k_\textrm{w}$; chia thành $g$ nhóm chỉ giữ lại $1/g$ số ô.](../img/conv-groups.svg)

<!--en:768dd916-->
Bây giờ hãy đẩy việc chia nhóm tới tận giới hạn của nó: $g = c_\textrm{i} = c_\textrm{o}$, sao cho mỗi nhóm chỉ chứa đúng một kênh. Phép *tích chập theo chiều sâu* (depthwise convolution) này áp dụng độc lập một bộ lọc không gian $k\times k$ lên từng kênh đầu vào mà hoàn toàn không trộn giữa các kênh – đúng là phần bù của phép tích chập $1\times 1$ (:numref:`subsec_1x1`), vốn trộn mọi kênh tại từng điểm ảnh mà không có tương tác không gian. Nối tiếp một phép tích chập theo chiều sâu cỡ $k\times k$ với một phép tích chập *theo điểm* (pointwise) cỡ $1\times 1$ sẽ khôi phục cả bước lọc không gian lẫn bước trộn kênh qua hai bước rẻ tiền, tạo thành phép *tích chập tách biệt theo chiều sâu* (depthwise-separable convolution) :cite:`chollet2017xception,howard2017mobilenet`. :numref:`fig_conv_depthwise` đối chiếu cách phân tách hai bước này với phép tích chập đầy đủ mà nó thay thế.

<!--en:67555a41-->
![Ba kênh đầu vào và ba kênh đầu ra với các hạt nhân $3\times 3$. Phía trên: tích chập đầy đủ, trong đó mỗi kênh đầu ra đọc mọi kênh đầu vào qua một chồng hạt nhân riêng. Phía dưới: tích chập theo chiều sâu lọc riêng từng kênh một lần cho mọi kênh đầu ra, rồi tích chập theo điểm trộn các kênh bằng một chồng hạt nhân $1\times 1$ cho mỗi kênh đầu ra.](../img/arch-conv-depthwise.svg)

<!--en:43a201dd-->
Ta hãy định lượng mức tiết kiệm. Với đầu ra kích thước $h\times w$ và hạt nhân cỡ $k\times k$, tích chập đầy đủ cần $hw\cdot c_\textrm{i} c_\textrm{o} k^2$ phép nhân-cộng, trong khi cặp tách biệt theo chiều sâu chỉ cần $hw\cdot c_\textrm{i} k^2$ cho bước lọc không gian cộng với $hw\cdot c_\textrm{i} c_\textrm{o}$ cho bước trộn theo điểm. Tỷ số giữa chúng là

<!--en:b265e527-->
và đúng tỷ số này cũng áp dụng cho số lượng tham số. Trong :numref:`fig_conv_depthwise` ($c_\textrm{i} = c_\textrm{o} = k = 3$), tầng đầy đủ dùng $3 \cdot 27 = 81$ trọng số so với $27 + 9 = 36$ của cặp tách biệt (tỷ số $1/3 + 1/9 = 4/9$). Thêm một kênh đầu ra khiến tầng đầy đủ tốn thêm 27 trọng số mới, trong khi tầng tách biệt chỉ tốn thêm 3. Khi $c_\textrm{o}$ lớn và $k = 3$, tỷ số này tiến sát $1/9$: giảm gần chín lần cả về trọng số lẫn phép tính số học.

<!--en:363f2411-->
Dĩ nhiên, khoản tiết kiệm này không miễn phí mà đánh đổi bằng một ràng buộc cấu trúc trên tensor bộ lọc hiệu dụng. Vì cặp tách biệt áp dụng một bộ lọc không gian duy nhất $\mathbf{D}_c$ lên kênh đầu vào $c$ rồi tổ hợp tuyến tính các bản đồ đã lọc đó bằng các trọng số vô hướng theo điểm $P_{o,c}$, nó tương đương với một phép tích chập đầy đủ mà các hạt nhân bị ép vào dạng phân tách $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$. Mọi kênh đầu ra buộc phải dùng chung cùng một bộ lọc không gian trên kênh đầu vào $c$ (sai khác một hệ số nhân vô hướng), trong khi tích chập đầy đủ có thể học một bộ lọc $k\times k$ độc lập tùy ý cho từng cặp $(o, c)$. Các mạng hiệu quả chấp nhận ràng buộc hạng 1 này và tái đầu tư ngân sách tiết kiệm được vào các giai đoạn sâu hơn hoặc rộng hơn.

<!--en:d08249f7-->
Ta hãy kiểm chứng tỷ số tham số bằng mã nguồn cho một tầng $3\times 3$ không dùng hệ số điều chỉnh, ánh xạ từ 128 kênh sang 128 kênh, nơi :eqref:`eq_depthwise_sep_ratio` dự báo hệ số giảm là $(1/128 + 1/9)^{-1} \approx 8.4$.

<!--en:d3afba07-->
Các tầng Keras nhận đầu vào có kênh đứng cuối, nên tensor `X` dưới đây có kích thước $(1, 32, 32, c_\textrm{i})$.

<!--en:b1dd828c-->
Các tầng Flax nhận đầu vào có kênh đứng cuối, nên tensor `X` dưới đây có kích thước $(1, 32, 32, c_\textrm{i})$.

<!--en:9f0aa01c-->
Tầng đầy đủ dùng 147 456 trọng số so với 17 536 của cặp tách biệt – giảm đúng $8.4\times$.

<!--en:55a23717-->
Trong Gluon, `groups=c_i` biến `nn.Conv2D` thành phép tích chập theo chiều sâu.

<!--en:46aab459-->
Trong PyTorch, `groups=c_i` biến `nn.Conv2d` thành phép tích chập theo chiều sâu; bất kỳ giá trị `groups` nào là ước chung của số kênh đầu vào và đầu ra đều tạo thành phép tích chập theo nhóm.

<!--en:02da8b14-->
Keras có riêng tầng `DepthwiseConv2D`; tích chập theo nhóm dùng đối số `groups` của `Conv2D`.

<!--en:87f5ad0a-->
Trong Flax, `feature_group_count=c_i` biến `nnx.Conv` thành phép tích chập theo chiều sâu; đối số này chính là số nhóm $g$.

<!--en:692d2590-->
### MobileNet

<!--en:2e418b6b-->
*MobileNet* :cite:`howard2017mobilenet` đã mở rộng tích chập tách biệt theo chiều sâu thành một mạng xương sống hoàn chỉnh tầm di động. Sau một tầng tích chập đầy đủ duy nhất ở khối gốc, mọi tầng tiếp theo đều dùng khối trong :numref:`fig_dws_block`: một phép tích chập theo chiều sâu cỡ $3 \times 3$ nối tiếp bởi một phép tích chập theo điểm cỡ $1 \times 1$, mỗi phép đều đi kèm chuẩn hóa theo batch và ReLU. Việc giảm mẫu không gian được xử lý trực tiếp bằng các phép tích chập theo chiều sâu có sải bước 2 (tránh các tầng gộp riêng biệt), và mô hình kết thúc bằng gộp trung bình toàn cục kiểu NiN cùng một tầng tuyến tính duy nhất (:numref:`sec_nin`). Thành quả trên ImageNet thật ấn tượng: MobileNet bám sát VGG-16 trong vòng chưa đầy một điểm phần trăm (độ chính xác top-1 đạt 70.6% so với 71.5%) mà chỉ dùng 0.57 tỷ phép nhân-cộng và 4.2 triệu tham số – ít hơn $27\times$ phép tính số học và ít hơn $33\times$ tham số.

<!--en:7d025d59-->
![Khối tách biệt theo chiều sâu từ $c_\textrm{i}$ sang $c_\textrm{o}$ kênh. Phép tích chập theo chiều sâu cỡ $3 \times 3$ lọc riêng từng kênh đầu vào; phép tích chập theo điểm cỡ $1 \times 1$ trộn các kênh tại mỗi vị trí; chuẩn hóa theo batch và ReLU đi sau mỗi phép tích chập.](../img/arch-dws-block.svg)

<!--en:4e6314e8-->
### Khối cổ chai đảo ngược

<!--en:8f1af9d0-->
Hãy nhớ lại rằng khối cổ chai kinh điển của ResNet hay ResNeXt (:numref:`subsec_resnext`) *nén* số kênh trước bộ lọc không gian: một tầng $1 \times 1$ ép biểu diễn rộng vào không gian con hẹp để phép tích chập đầy đủ cỡ $3 \times 3$ đắt đỏ giữ được chi phí vừa phải, rồi tầng $1 \times 1$ thứ hai mới mở rộng trở lại. Tuy nhiên, khi tầng $3 \times 3$ là tích chập *theo chiều sâu*, logic ấy đảo ngược hoàn toàn. Tích chập theo chiều sâu vốn đã rẻ ngay cả trên bản đồ đặc trưng rộng, và vì mỗi kênh chỉ học đúng một bộ lọc không gian, nó thực sự hưởng lợi khi chạy ở độ rộng lớn.

<!--en:a8fa9a28-->
Do đó, *MobileNetV2* :cite:`sandler2018mobilenetv2` *đảo ngược* khối cổ chai. Luồng phần dư chính được giữ hẹp (chẳng hạn 24 kênh); bên trong khối, tầng mở rộng $1 \times 1$ nâng độ rộng lên sáu lần thành 144 kênh, tầng tích chập theo chiều sâu $3 \times 3$ lọc không gian đã mở rộng đó, rồi phép chiếu tuyến tính $1 \times 1$ nén ngược về 24 kênh. Điểm mấu chốt là phép chiếu cuối cùng bỏ hẳn ReLU: áp dụng ReLU lên một cổ chai rất hẹp sẽ triệt tiêu các tọa độ âm và làm mất vĩnh viễn thông tin mà các tầng sau không thể khôi phục. :numref:`fig_inverted_bottleneck` đặt khối cổ chai tiêu chuẩn và khối cổ chai đảo ngược cạnh nhau.

<!--en:e017f202-->
![Khối cổ chai ResNet (trái) và khối cổ chai đảo ngược MobileNetV2 (phải); đầu vào nằm ở dưới cùng. Khối cổ chai thu hẹp 256 kênh xuống 64 kênh cho phép tích chập đầy đủ $3 \times 3$ rồi mở rộng trở lại. Khối cổ chai đảo ngược mở rộng 24 kênh lên 144 kênh cho phép tích chập theo chiều sâu $3 \times 3$ (học một bộ lọc cho mỗi kênh), rồi chiếu về 24 kênh mà không dùng ReLU; kết nối phần dư nối hai đầu hẹp.](../img/arch-inverted-bottleneck.svg)

<!--en:9fe940b3-->
Vì nhánh tắt phần dư nối các đầu hẹp thay vì phần lõi rộng bên trong, chỉ những tensor gọn nhẹ mới cần lưu lại trong bộ nhớ giữa các khối – một lợi thế lớn trên vi xử lý di động, nơi RAM dành cho kích hoạt thường eo hẹp hơn cả bộ nhớ flash chứa trọng số. Ta sẽ gặp lại đúng hình học cổ chai đảo ngược này (với hạt nhân theo chiều sâu $7 \times 7$ lớn hơn được đưa lên đầu khối) trong ConvNeXt (:numref:`sec_convnext`).

<!--en:2137ad92-->
### Mô hình Mini-MobileNet

<!--en:92cf26f6-->
Để trực tiếp kiểm nghiệm phép phân tách theo chiều sâu trên Fashion-MNIST, chúng ta xây dựng một mạng gọn nhẹ theo phong cách MobileNetV1 dùng khối rõ ràng trong :numref:`fig_dws_block` nhằm đặt trọng tâm vào bản thân phép phân tách. Vì theo sau mọi phép tích chập đều là chuẩn hóa theo batch, tất cả các tầng tích chập đều bỏ hệ số điều chỉnh, còn toàn bộ trọng số tích chập và tuyến tính dùng khởi tạo He (:numref:`sec_numerical_stability`).

<!--en:27895821-->
Giống như trong VGG (:numref:`sec_vgg`), kiến trúc được đặc tả gọn gàng bằng một danh sách các cặp `(out_channels, stride)`. Khối gốc cỡ $3 \times 3$ sải bước 2 nâng đầu vào đơn kênh lên 32 kênh ở một nửa độ phân giải; bảy khối tách biệt theo chiều sâu tiếp theo nhân đôi số kênh và giảm một nửa độ phân giải không gian ba lần; cuối cùng, gộp trung bình toàn cục kèm đầu phân loại tuyến tính xuất ra mười logit ứng với mười lớp.

<!--en:2ce722e9-->
Tại đây ta cũng nâng cấp bộ tối ưu lên SGD với động lượng 0.9, tích lũy trung bình trượt có trọng số mũ của các gradient quá khứ để bước nhảy hiệu dụng có thể lớn gấp mười lần bước SGD thuần túy ở cùng tốc độ học (:numref:`sec_momentum`). Vì thay đổi bộ tối ưu này, đừng so sánh trực tiếp độ chính xác thô ở đây với các lần chạy ResNet-18 dùng SGD thuần túy trong :numref:`sec_resnet`. Như trước, tốc độ học giảm mượt về 0 theo nửa chu kỳ cosin (:numref:`sec_alexnet`) qua `num_steps` bước huấn luyện (4690 minibatch cho 10 epoch), sử dụng bộ lập lịch cosin tích hợp sẵn của từng framework mà không có giai đoạn khởi động.

<!--en:ba2d0b68-->
Ta hãy đếm số tham số huấn luyện được của `MiniMobileNet` và so sánh với phiên bản tích chập đầy đủ tương ứng; ta lưu hàm `num_params` vào `d2l` để tái sử dụng ở các mục sau.

<!--en:3fc40ed4-->
`MiniMobileNet` chứa 542 474 tham số huấn luyện được. Nếu thay mỗi khối tách biệt bằng một phép tích chập đầy đủ thông thường cỡ $3 \times 3$ giữa cùng các độ rộng kênh, riêng bảy khối đó đã cần tới $9 \sum_l c_{\textrm{i},l}\, c_{\textrm{o},l} = 4{,}663{,}296$ trọng số – gấp $8.8\times$ con số 530 528 trọng số của các tầng tách biệt, tiến sát ngưỡng trần tiệm cận $9\times$ khi độ rộng kênh đạt tới 512.

<!--en:99381c15-->
### Phép tính số học, độ chính xác và thời gian chạy

<!--en:e9057bcb-->
Phép phân tách nhân tử phải đánh đổi bao nhiêu độ chính xác, và thực sự mua lại được bao nhiêu tốc độ thời gian thực? Để tìm hiểu, trước hết ta xây dựng `VGGSmall`, một mạng tích chập đầy đủ kiểu VGG (:numref:`sec_vgg`) được khớp với *số lượng tham số* của `MiniMobileNet`. Vì mỗi tầng tích chập đầy đủ $3 \times 3$ dùng số trọng số gấp khoảng chín lần một khối tách biệt, việc giữ cùng ngân sách tham số giới hạn `VGGSmall` ở mức tối đa 128 kênh trong khi `MiniMobileNet` vươn tới 512 kênh. Cả hai mô hình đều dùng chung chuẩn hóa theo batch, khởi tạo He, đầu gộp trung bình toàn cục và đúng cùng một lịch huấn luyện. Lưu ý rằng khi khớp số lượng tham số, cả loại tầng lẫn độ rộng kênh đều thay đổi cùng lúc.

<!--en:42b473c7-->
Trước khi bắt đầu huấn luyện, ta hãy tính chính xác số phép nhân-cộng trên đầu vào $96 \times 96$. Với kiểu đệm giữ nguyên kích thước ("same") và sải bước $s$, đầu vào cỡ $h \times h$ ánh xạ sang cạnh dài $\lceil h/s \rceil$, và một phép tích chập theo nhóm cỡ $k \times k$ với $g$ nhóm tiêu tốn $k^2 c_\textrm{i} / g$ phép nhân-cộng trên mỗi phần tử đầu ra.

<!--en:9bb59df6-->
Mặc dù có số tham số tương đương, `VGGSmall` thực hiện tới 385 triệu phép nhân-cộng mỗi ảnh trong khi `MiniMobileNet` chỉ cần 50 triệu – ít hơn $7.7\times$ khối lượng số học. Khoảng cách đó phản ánh *vị trí* mỗi mô hình đặt trọng số: `VGGSmall` áp dụng các bộ lọc đầy đủ trên các bản đồ đặc trưng độ phân giải cao từ $96 \times 96$ đến $24 \times 24$, trái lại gần ba phần tư trọng số của `MiniMobileNet` nằm ở hai tầng theo điểm cuối cùng vốn chỉ tác động lên lưới nhỏ xíu $6 \times 6$.

<!--en:f0b54cc4-->
Tuy nhiên, trên phần cứng biên, phép so sánh quyết định phải đặt ở mức *ngang bằng số phép tính số học*. Để đưa `VGGSmall` xuống mức 50 triệu phép nhân-cộng của `MiniMobileNet`, ta co mọi độ rộng kênh đi khoảng ~2.8 lần thành `(11, 23, 46, 46)` (mô hình `narrow` ở trên), chỉ còn vỏn vẹn 76 000 tham số – bằng một phần bảy số trọng số của `MiniMobileNet`. Ta hãy huấn luyện cả ba mô hình trong 10 epoch trên Fashion-MNIST kích thước $96 \times 96$.

<!--en:5877a09f-->
Số lượng phép tính chỉ đo khối lượng số học chứ không đo thời gian trôi qua. Để xem số phép nhân-cộng chuyển thành độ trễ thực tế ra sao, ta đo thời gian lượt truyền xuôi suy luận trên các batch gồm 128 ảnh bằng GPU – chạy làm nóng một lần và đồng bộ hóa thiết bị trước khi đọc đồng hồ thời gian thực (:numref:`subsec_async_dispatch`).

<!--en:65b3d15b-->
:numref:`tab_dws_vs_dense` tóm tắt cả ba mô hình qua nhiều lần chạy lặp lại, báo cáo độ chính xác kiểm định bên cạnh độ trễ truyền xuôi của từng mô hình đã chuẩn hóa theo `MiniMobileNet`.

<!--en:afc4bc70-->
:So sánh Mini-MobileNet với mạng tích chập đầy đủ kiểu VGG có xấp xỉ cùng số tham số và phiên bản thu hẹp có xấp xỉ cùng số phép nhân-cộng (Fashion-MNIST ở độ phân giải $96 \times 96$, 10 epoch; độ chính xác kiểm định và tỷ số thời gian truyền xuôi qua các lần chạy lặp lại).

<!--en:3f3239aa-->
| Mô hình | Tham số | Phép nhân-cộng | Độ chính xác kiểm định | Thời gian truyền xuôi |

<!--en:5accfe08-->
| Mini-MobileNet | 542 474 | 50.3 triệu | 91–92% | 1 |

<!--en:84a10f56-->
| Kiểu VGG | 583 594 | 384.9 triệu | 93.5–94% | 2–3.5 |

<!--en:e0caa43a-->
| Kiểu VGG, thu hẹp | 75 854 | 49.1 triệu | 93% | 0.5–0.8 |

<!--en:a54a2084-->
Ba bài học nổi bật ngay từ :numref:`tab_dws_vs_dense`:

<!--en:47dec844-->
1. **Khớp số tham số không đồng nghĩa với khớp chi phí tính toán:** Ở mức ~550K tham số, `VGGSmall` vượt `MiniMobileNet` khoảng ~2 điểm phần trăm nhưng thực hiện nhiều hơn $7.7\times$ phép nhân-cộng (giữ nguyên độ phân giải $96 \times 96$ ở giai đoạn đầu và học các hạt nhân đầy đủ không bị ràng buộc).

<!--en:350d827e-->
2. **Khi ngang bằng khối lượng số học trên tập dữ liệu nhỏ, thu hẹp độ rộng thắng phân tách nhân tử:** Co `VGGSmall` xuống 50M phép nhân-cộng (`VGG-style, narrow`, 76K tham số) vừa vượt `MiniMobileNet` khoảng ~1 điểm *vừa* chạy nhanh hơn. Theo :eqref:`eq_depthwise_sep_ratio`, phân tách theo chiều sâu phát huy lợi thế mạnh nhất ở số kênh rộng (tiết kiệm $5\times$ tại $c = 11$ so với gần $9\times$ tại $c = 512$); bài toán Fashion-MNIST 10 lớp nằm gọn thoải mái trong các tầng đầy đủ hẹp, trong khi ImageNet 1000 lớp đòi hỏi các giai đoạn rộng nơi việc thu hẹp mạng tích chập đầy đủ sẽ làm thiếu hụt dung lượng biểu diễn.

<!--en:1e9eb4dd-->
3. **Số phép nhân-cộng là thước đo đại diện yếu cho độ trễ thời gian thực trên GPU:** Giảm $7.7\times$ khối lượng số học chỉ mang lại mức tăng tốc $2\text{--}3.5\times$ vì một tầng đầy đủ cỡ $3 \times 3$ thực hiện $9c_\textrm{o}$ phép nhân-cộng trên mỗi lần đọc đầu vào (cường độ số học cao), trong khi tầng theo chiều sâu cỡ $3 \times 3$ chỉ thực hiện vỏn vẹn 9 phép nhân-cộng trên mỗi lần đọc đầu vào, khiến GPU bị nghẽn bởi băng thông bộ nhớ.

<!--en:cd448cb3-->
## Mở rộng quy mô và tìm kiếm kiến trúc

<!--en:a3ca54f7-->
MobileNet cố định một khối xây dựng hiệu quả rồi chọn độ rộng các giai đoạn bằng tay. Hai câu hỏi tự nhiên lập tức nảy sinh: ta nên mở rộng một kiến trúc cơ sở lên như thế nào khi có thêm ngân sách tính toán, và liệu tối ưu hóa tự động có chọn được độ rộng, độ sâu giai đoạn cùng độ phân giải tốt hơn cách thử-sai thủ công của con người hay không?

<!--en:af2c2a66-->
### Phóng đại tổ hợp

<!--en:be09a483-->
Việc đếm khối lượng tính toán làm sáng tỏ ngay bài toán mở rộng quy mô: số phép tính số học của mạng tích chập tăng tuyến tính theo độ sâu, bậc hai theo độ rộng kênh (qua tích $c_\textrm{i} c_\textrm{o}$) và bậc hai theo độ phân giải đầu vào (qua tích $hw$). Nếu chỉ đẩy mạnh một chiều đơn lẻ sẽ sớm chạm ngưỡng lợi suất giảm dần: một mô hình rất sâu chạy trên ảnh thu nhỏ tí hon không có chi tiết tinh để phân tích, còn ảnh độ phân giải cao lại cần nhiều tầng hơn để vùng tiếp nhận bao quát hết vật thể lớn. *Phóng đại tổ hợp* (compound scaling) :cite:`tan2019efficientnet` mở rộng đồng bộ cả ba chiều: mỗi bậc phóng đại nhân độ sâu với 1.2, độ rộng với 1.1 và độ phân giải với 1.15, xấp xỉ nhân đôi tổng chi phí tính toán ($1.2 \cdot 1.1^2 \cdot 1.15^2 \approx 1.92$). Chỉ một núm chỉnh nguyên duy nhất nay sinh ra cả một họ mô hình: ba bậc phóng đại tạo ra mạng sâu hơn $1.7\times$, rộng hơn $1.3\times$ trên ảnh lớn hơn $1.5\times$ với chi phí tính toán gấp khoảng $7\times$.

<!--en:2c425c8f-->
### Tìm kiếm kiến trúc

<!--en:147c0036-->
Để thiết kế chính mạng cơ sở ban đầu, EfficientNet sử dụng *tìm kiếm kiến trúc nơ-ron* (neural architecture search, NAS) trên các chồng khối cổ chai đảo ngược, tối ưu hóa một hàm mục tiêu cân bằng giữa độ chính xác và số phép nhân-cộng. Như phép đo thời gian GPU vừa chứng minh, tối ưu số phép nhân-cộng lý thuyết có thể đánh lừa phần cứng thực tế. *EfficientNetV2* :cite:`tan2021efficientnetv2` đã thay số phép nhân-cộng bằng tốc độ huấn luyện đo thực tế và số tham số trong hàm mục tiêu tìm kiếm; đáng chú ý là thuật toán tìm kiếm đã tự động thay các khối theo chiều sâu ở những giai đoạn đầu có độ phân giải cao bằng tích chập đầy đủ tiêu chuẩn cỡ $3 \times 3$, vốn chạy nhanh hơn trên bộ tăng tốc dù thực hiện nhiều phép số học hơn. Ở cả hai thế hệ, kỹ thuật của con người thiết kế nên các khối nguyên thủy cốt lõi, còn tìm kiếm tự động phân bổ độ rộng, độ sâu và độ phân giải qua các giai đoạn.

<!--en:64310170-->
### Cổng nén-và-kích thích

<!--en:41fc5d22-->
Các khối cổ chai đảo ngược do EfficientNet tìm ra còn chứa thêm một mô-đun gọn nhẹ ngay sau phép tích chập theo chiều sâu: cổng *nén-và-kích thích* (squeeze-and-excitation, SE) :cite:`Hu.Shen.Sun.2018`. Trong khi phép tích chập chỉ gom thông tin trên cửa sổ không gian cục bộ, cổng SE cho phép mạng tự động đánh trọng số lại toàn bộ các kênh đặc trưng dựa trên ngữ cảnh toàn cục của ảnh. Nó *nén* mỗi kênh trong số $c$ kênh thành một số vô hướng duy nhất thông qua gộp trung bình toàn cục, đưa vector tóm tắt $c$ chiều đó qua một MLP cổ chai hai tầng tí hon (độ rộng ẩn $c/r$ với ReLU, độ rộng đầu ra $c$ với hàm sigmoid – bước *kích thích*), rồi nhân từng kênh của bản đồ đặc trưng với giá trị cổng dự đoán thuộc $(0, 1)$. Với tỷ số thu giảm $r$, MLP này chỉ thêm khoảng ~$2c^2/r$ tham số và chỉ tác động lên một vector duy nhất cho mỗi ảnh thay vì từng điểm ảnh, khiến chi phí số học không đáng kể. Về mặt ý niệm, SE hoạt động như một cơ chế chú ý đơn giản theo kênh, báo trước các tầng chú ý tổng quát của :numref:`chap_attention`.

<!--en:b40dde8f-->
Vì cổng SE mang lại mức tăng độ chính xác ổn định với chi phí tính toán gần như bằng 0, chúng xuất hiện xuyên suốt trong MobileNetV3 và RegNetY (:numref:`sec_cnn-design`, nơi Bài tập :exref:`ex_cnn-design-regnety` gắn thêm SE vào RegNet). Việc lập trình một khối SE chỉ tốn vài dòng mã: gộp toàn cục, hai tầng tuyến tính và phép nhân tỷ lệ theo từng kênh.

<!--en:d04b00ef-->
Với $c = 32$ và $r = 4$, mô-đun SE chỉ thêm đúng $2 \cdot 32^2 / 4 = 512$ trọng số và 40 hệ số điều chỉnh mà vẫn giữ nguyên kích thước tensor, cho phép lắp khít vào bất kỳ khối nào.

<!--en:3816b7ca-->
## Tái tham số hóa cấu trúc

<!--en:f5df6932-->
### Khối RepVGG

<!--en:a63a231f-->
ResNet (:numref:`sec_resnet`) đã khẳng định rằng các khối đa nhánh có nhánh tắt dễ tối ưu hóa hơn hẳn so với các chồng tầng tuần tự thuần túy. Tuy nhiên, khi suy luận, các nhánh song song lại gây chi phí hệ thống đáng kể: mỗi nhánh phải được khởi chạy riêng và giữ sống trong bộ nhớ cho tới điểm cộng gộp, làm giảm hiệu suất khai thác phần cứng. Ngược lại, một chồng tuần tự thuần túy gồm các tích chập $3 \times 3$ lại cực kỳ lý tưởng cho bộ tăng tốc: mỗi tầng chỉ có một hạt nhân đầy đủ đã được tối ưu hóa cao độ và một vùng đệm kích hoạt đang sống duy nhất. *RepVGG* :cite:`ding2021repvgg` gặt hái trọn vẹn ưu điểm của cả hai thế giới bằng cách tách rời cấu trúc lúc huấn luyện khỏi cấu trúc lúc suy luận. Trong quá trình huấn luyện, mỗi tầng cộng ba nhánh song song trước hàm ReLU: một tích chập $3 \times 3$, một tích chập $1 \times 1$ và một nhánh đồng nhất, mỗi nhánh đi kèm tầng chuẩn hóa theo batch riêng (:numref:`fig_repvgg_reparam`). Khi huấn luyện kết thúc, mọi nhánh đều hoàn toàn tuyến tính theo đầu vào, nên cả ba được *hợp nhất đại số thành một phép tích chập $3 \times 3$ duy nhất* tính ra chính xác cùng một hàm số. Ta huấn luyện một mạng phần dư đa nhánh và triển khai một chồng VGG tuần tự tốc độ cao.

<!--en:224c6169-->
![Tái tham số hóa cấu trúc. Lúc huấn luyện, mỗi tầng RepVGG cộng ba nhánh gồm tích chập $3 \times 3$, tích chập $1 \times 1$ và ánh xạ đồng nhất, mỗi nhánh có chuẩn hóa theo batch riêng. Khi suy luận, các nhánh được gộp lại thành một tích chập $3 \times 3$ duy nhất có hệ số điều chỉnh; hai mạng tính cùng một hàm số.](../img/arch-repvgg-reparam.svg)

<!--en:0eb460b2-->
### Hợp nhất các nhánh

<!--en:cb473a65-->
Thu gọn cả ba nhánh thành một phép tích chập chỉ đòi hỏi ba bước đại số tuyến tính đơn giản. Thứ nhất, ở chế độ suy luận, chuẩn hóa theo batch là một ánh xạ affine cố định theo từng kênh: trừ đi trung bình trượt $\mu_o$, chia cho $\sqrt{\sigma_o^2 + \epsilon}$, nhân với $\gamma_o$ rồi cộng $\beta_o$. Gộp trực tiếp ánh xạ affine này vào phép tích chập đứng ngay trước có hạt nhân $\mathbf{W}$ và hệ số điều chỉnh $b_o$ (đánh chỉ số theo kênh đầu ra $o$) cho ta hạt nhân và hệ số điều chỉnh hợp nhất tương đương:

<!--en:cde7613e-->
Hạt nhân của mỗi kênh đầu ra chỉ đơn giản được nhân với hệ số chuẩn hóa của kênh đó, trong khi hệ số điều chỉnh hợp nhất gom toàn bộ các độ dịch không phụ thuộc đầu vào (chẳng hạn, $\gamma_o = 2$, $\sigma_o^2 + \epsilon = 16$, $\mu_o = 1$, $\beta_o = 1$ và $b_o = 0$ cho $\hat{\mathbf{W}}_o = \mathbf{W}_o / 2$ và $\hat{b}_o = 1 - 0.5 = 0.5$). Vì các phép tích chập trong `RepVGGBlock` không có hệ số điều chỉnh, hàm `fuse_bn` bên dưới lập trình trường hợp $b_o = 0$. Lưu ý rằng kỹ thuật gộp BN này hoàn toàn tổng quát và được các trình biên dịch suy luận áp dụng thường xuyên cho mọi cặp `Conv + BN`.

<!--en:3a411048-->
Thứ hai, ta biểu diễn hai nhánh còn lại dưới dạng tích chập $3 \times 3$: một hạt nhân $1 \times 1$ chẳng qua là một hạt nhân $3 \times 3$ được đệm số không rộng một điểm ảnh quanh tâm, còn ánh xạ đồng nhất là phép tích chập $3 \times 3$ có hạt nhân $\mathbf{W}^{\textrm{id}}_{o,i}$ bằng 1 tại điểm chính giữa khi $i = o$ và bằng 0 ở mọi vị trí khác. Thứ ba, nhờ tính tuyến tính của phép tích chập, việc cộng đầu ra của ba phép tích chập song song trên cùng đầu vào hoàn toàn đồng nhất với một phép tích chập duy nhất có hạt nhân bằng tổng của ba hạt nhân đã gộp và hệ số điều chỉnh bằng tổng của ba hệ số điều chỉnh đã gộp (:numref:`fig_repvgg_kernels`).

<!--en:888fb74f-->
![Các hạt nhân của một kênh đầu ra $o$ áp dụng lên kênh đầu vào $i = o$ sau khi chuẩn hóa theo batch đã được gộp vào từng nhánh (giá trị minh họa; sau khi gộp, phần tử tâm của nhánh đồng nhất bằng $\gamma_o/\sqrt{\sigma_o^2+\epsilon}$ chứ không phải 1). Hạt nhân $1 \times 1$ đã đệm và hạt nhân đồng nhất chỉ khác 0 tại tâm, nên hạt nhân hợp nhất chỉ khác nhánh $3 \times 3$ ở đúng vị trí đó. Với $i \neq o$, hạt nhân đồng nhất bằng 0.](../img/arch-repvgg-kernels.svg)

<!--en:2359a2f7-->
Vì phép hợp nhất dựa trên các thống kê trượt ở chế độ suy luận, ta kiểm thử `fuse_block` thật chặt chẽ: trước tiên cho vài batch huấn luyện (trung bình 1, độ lệch chuẩn

<!--en:eefd35e9-->
2) đi qua `RepVGGBlock` để thống kê trượt của nó rời khỏi 0 và 1, ngẫu nhiên hóa $\gamma_o$ và $\beta_o$ để mọi số hạng trong :eqref:`eq_bn_fold` đều được kích hoạt, rồi so sánh sai khác tuyệt đối lớn nhất giữa khối đa nhánh ở chế độ suy luận và tầng tích chập hợp nhất duy nhất trên dữ liệu mới.

<!--en:bb4f4ead-->
Mặc định, TensorFlow chạy tích chập float32 trên các GPU NVIDIA đời mới ở định dạng giảm độ chính xác TF32 (:numref:`sec_numerics`). Ta tắt TF32 để phép kiểm tra đo đúng bước hợp nhất chứ không đo sai số làm tròn của phép tích chập.

<!--en:1dc72969-->
Sai khác lớn nhất chỉ cỡ $10^{-6}$ (thuần túy là sai số làm tròn dấu phẩy động độ chính xác đơn), xác nhận sự tương đương hàm chính xác. Tuy tổng số trọng số chỉ giảm một phần mười (từ $10c^2$ xuống $9c^2$), quá trình thực thi lúc chạy lại đơn giản hóa vượt bậc: một phép tích chập đầy đủ và một tensor kích hoạt sống duy nhất thay thế cho hai phép tích chập, ba phép chuẩn hóa, hai phép cộng cùng ba vùng đệm đặc trưng tồn tại đồng thời.

<!--en:29e6fc49-->
### Lượng tử hóa sau hợp nhất

<!--en:d7545c91-->
Việc triển khai thực tế làm nảy sinh một lưu ý tinh tế mà đại số dấu phẩy động chính xác bỏ sót. Để tiết kiệm năng lượng và băng thông bộ nhớ, các bộ tăng tốc biên thường lượng tử hóa trọng số và kích hoạt xuống số nguyên 8-bit, ánh xạ miền giá trị động của mỗi tensor lên vỏn vẹn 256 mức cách đều nhau. Vì hạt nhân hợp nhất của RepVGG cộng ba nhánh được chuẩn hóa theo batch độc lập mà hệ số tỷ lệ sau khi gộp có thể chênh nhau nhiều bậc độ lớn, trọng số và kích hoạt sau hợp nhất thường phát sinh phân phối đuôi nặng mà 256 mức rời rạc biểu diễn rất kém. Hậu quả có thể vô cùng nghiêm trọng: lượng tử hóa 8-bit ngây thơ sau huấn luyện làm độ chính xác top-1 trên ImageNet của RepVGG-B0 đã hợp nhất tụt thẳng từ 75.1% xuống 40.2%, trong khi ResNet tiêu chuẩn chỉ mất chưa tới một điểm phần trăm :cite:`chu2024qarepvgg`. Điều chuẩn hệ số tỷ lệ giữa các nhánh ngay trong lúc huấn luyện sẽ khắc phục được hiện tượng này, để lại một bài học kỹ thuật quan trọng: tương đương đại số chính xác ở FP32 không đảm bảo tương đương dưới phép lượng tử hóa độ chính xác thấp.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:50fe9e47-->
Các mạng tích chập hiệu quả nâng độ trễ, bộ nhớ và năng lượng lên thành những mục tiêu thiết kế hàng đầu sánh ngang độ chính xác. Tích chập tách biệt theo chiều sâu tách bước lọc không gian khỏi bước trộn kênh, kéo chi phí tầng xuống còn $1/c_\textrm{o} + 1/k^2$ so với tích chập đầy đủ, trong khi khối cổ chai đảo ngược của MobileNetV2 giữ luồng phần dư chính luôn hẹp để giảm thiểu đỉnh bộ nhớ kích hoạt. Trên Fashion-MNIST, `MiniMobileNet` kém mạng tích chập đầy đủ có cùng số tham số khoảng 2 điểm trong khi thực hiện ít hơn $7.7\times$ phép nhân-cộng, nhưng chỉ chạy nhanh hơn $2\text{--}3.5\times$ vì các tầng theo chiều sâu có cường độ số học thấp bị nghẽn bởi băng thông bộ nhớ; hơn nữa, việc thu hẹp mạng tích chập đầy đủ về cùng ngân sách số học lại vượt `MiniMobileNet` cả về độ chính xác lẫn tốc độ trên bài toán nhỏ này. Vượt ra ngoài phạm vi phân tách tầng, phóng đại tổ hợp và tìm kiếm kiến trúc có xét độ trễ phân bổ độ sâu, độ rộng và độ phân giải qua các giai đoạn, cổng nén-và-kích thích bổ sung cơ chế đánh trọng số lại kênh toàn cục với chi phí số học không đáng kể, còn tái tham số hóa cấu trúc huấn luyện các khối đa nhánh rồi gộp chúng thành những phép tích chập tuần tự nhanh gọn lúc suy luận (cần lưu ý xử lý khi lượng tử hóa sau hợp nhất). Sau khi khảo sát tính hiệu quả qua thiết kế thủ công và tìm kiếm đơn mô hình, tiếp theo ta chuyển sang các công thức huấn luyện, hiện đại hóa có hệ thống ResNet và không gian thiết kế kiến trúc ở cấp độ quần thể.

<!--en:2294243a-->
## Bài tập

<!--en:0e537f07-->
1. **Hoán vị kênh giữa các nhóm (ShuffleNet).** ● Các phép tích chập theo nhóm có thể trộn thông tin mà không cần trọng số đầy đủ cỡ $1 \times 1$ :cite:`Zhang.Zhou.Lin.ea.2018`. Hãy nối sau một phép tích chập theo nhóm cỡ $k \times k$ ($c_\textrm{i} \to c_\textrm{o}$ kênh, $g$ nhóm) một phép hoán vị cố định trên $c_\textrm{o}$ kênh trung gian và một phép tích chập theo nhóm thứ hai ($c_\textrm{o} \to c_\textrm{o}$, $g$ nhóm). Hãy tìm điều kiện đối với $g$ và $c_\textrm{o}$ để tồn tại một phép hoán vị giúp mọi kênh đầu ra của tầng thứ hai đều phụ thuộc vào tất cả $c_\textrm{i}$ kênh đầu vào, đồng thời xây dựng tường minh phép hoán vị đó.

<!--en:b8d1a2e9-->
1. [code] **Hệ số nhân độ rộng.** Hãy thêm hệ số nhân độ rộng $m$ vào `MiniMobileNet` để nhân số kênh của mọi giai đoạn với $m$ :cite:`howard2017mobilenet`. Hãy dự đoán số lượng tham số và số phép nhân-cộng thay đổi theo $m$ như thế nào, rồi kiểm chứng dự đoán tại $m = 0.5$ bằng `num_params` và `mobilenet_macs`.
   :exlabel:`ex_efficient-convnets-width-multiplier`

<!--en:25356823-->
1. [code] **Gộp chuẩn hóa theo batch khi có hệ số điều chỉnh.** Hãy mở rộng `fuse_bn` cho trường hợp tầng tích chập đứng trước có hệ số điều chỉnh khác không $b_o$ dựa theo :eqref:`eq_bn_fold`, và kiểm chứng bằng số rằng cặp `Conv + BN` ở chế độ suy luận khớp với phép tích chập đã gộp duy nhất trong sai số $10^{-6}$. Vì sao không một hạt nhân và hệ số điều chỉnh cố định nào có thể tái tạo đầu ra của `Conv + BN` khi chuẩn hóa theo batch chạy ở chế độ *huấn luyện*?

<!--en:9393b933-->
1. [code] **Khối cổ chai đảo ngược MobileNetV2.** ● MobileNetV2 :cite:`sandler2018mobilenetv2` thay khối trong :numref:`fig_dws_block` bằng khối cổ chai đảo ngược: tầng mở rộng cỡ $1 \times 1$ với hệ số $t = 6$, tầng tích chập theo chiều sâu cỡ $3 \times 3$, phép chiếu *tuyến tính* cỡ $1 \times 1$ (không có ReLU), cùng nhánh tắt phần dư mỗi khi kích thước đầu vào và đầu ra khớp nhau.
    1. Hãy lập trình khối cổ chai đảo ngược với $t = 6$ và thay các khối của `MiniMobileNet` bằng khối này, chọn độ rộng các giai đoạn sao cho tổng số tham số xấp xỉ 542 474. Hãy huấn luyện mô hình theo thiết lập của :numref:`tab_dws_vs_dense` rồi so sánh độ chính xác kiểm định và độ trễ truyền xuôi với `MiniMobileNet`.
    1. Hãy thêm một hàm ReLU sau phép chiếu $1 \times 1$ cuối cùng, huấn luyện cả biến thể tuyến tính lẫn biến thể có ReLU ba lần mỗi loại, và kiểm tra xem phép chiếu tuyến tính có vượt trội hơn phép chiếu có ReLU ở quy mô này hay không.
    1. Với đầu vào $96 \times 96$, hãy lập bảng số lượng phần tử của tensor đầu vào, đầu ra và tensor mở rộng bên trong ở từng khối. Hãy giải thích vì sao một bộ máy suy luận hợp nhất hoặc chia ô bước mở rộng và bước lọc theo chiều sâu theo từng kênh sẽ không bao giờ cần cấp phát toàn bộ tensor mở rộng trong RAM.

<!--en:0ed4abbf-->
1. [code] **Cường độ số học và kích thước batch.** ● `MiniMobileNet` thực hiện ít hơn $7.7\times$ phép nhân-cộng so với `VGGSmall`, thế nhưng lượt truyền xuôi trên GPU trong :numref:`tab_dws_vs_dense` chỉ nhanh hơn $2\text{--}3.5\times$.
    1. Hãy định nghĩa cường độ số học của một tầng bằng số phép nhân-cộng chia cho tổng số phần tử tensor mà nó đọc và ghi (trọng số + kích hoạt đầu vào + kích hoạt đầu ra). Hãy tính cường độ số học của phép tích chập theo chiều sâu, phép tích chập theo điểm và một phép tích chập đầy đủ $3 \times 3$ tương đương ở mọi giai đoạn của `MiniMobileNet`. Cường độ số học theo chiều sâu thấp nhất ở những giai đoạn nào, và điều đó giải thích ra sao việc EfficientNetV2 :cite:`tan2021efficientnetv2` thay các giai đoạn theo chiều sâu ở đầu mạng bằng tích chập đầy đủ?
    1. Hãy đo `forward_ms` của `MiniMobileNet` và `VGGSmall` qua các kích thước batch $B \in \{1, 16, 128, 512\}$ rồi vẽ đồ thị độ trễ trên mỗi ảnh theo $B$. Tỷ số tốc độ giữa hai mô hình thay đổi thế nào theo $B$, và vì sao?

<!--en:a8076f23-->
1. [code] **Huấn luyện và lượng tử hóa các khối RepVGG.** ● Vì sao phải huấn luyện `RepVGGBlock` ba nhánh nếu khi suy luận nó cũng hợp nhất thành một phép tích chập $3 \times 3$ duy nhất?
    1. Hãy mở rộng `RepVGGBlock` và `fuse_block` để hỗ trợ các khối giảm mẫu sải bước 2 có thay đổi độ rộng kênh (chỉ giữ nhánh $3 \times 3$ và nhánh $1 \times 1$ khi kích thước đầu vào và đầu ra khác nhau :cite:`ding2021repvgg`). Hãy xây dựng một mạng tích chập nhỏ từ các khối `RepVGGBlock` và một mạng tích chập tuần tự tương ứng chỉ giữ duy nhất nhánh $3 \times 3$ trong lúc huấn luyện. Hãy huấn luyện cả hai trên Fashion-MNIST, so sánh tốc độ hội tụ và kiểm chứng rằng việc hợp nhất mạng RepVGG đã huấn luyện không làm thay đổi độ chính xác kiểm định.
    1. Hãy gộp các tầng chuẩn hóa theo batch của mạng tuần tự bằng `fuse_bn`, rồi lượng tử hóa trọng số của cả hai mạng triển khai xuống số nguyên 8-bit bằng phép co giãn đối xứng trên toàn tensor ($\hat{w} = s \cdot \mathrm{round}(w / s)$ với $s = \max |w| / 127$). Hãy so sánh mức sụt giảm độ chính xác của mạng RepVGG đã hợp nhất với mạng tuần tự và liên hệ kết quả đó với phân tích phân phối trọng số của :citet:`chu2024qarepvgg`.

<!--en:2733dd2c-->
[Thảo luận](https://d2l.discourse.group/t/36760)

<!--en:1b9d3dea-->
Mạng tích chập hiệu quả<br>**phân tách theo chiều sâu · cổ chai đảo ngược · FLOP so với độ trễ · phóng đại tổ hợp · hợp nhất nhánh RepVGG**

<!--en:58314379-->
::: {.slide title="Ngân sách cứng ở thiết bị biên: vì sao 15 tỷ MAC không thể xuất xưởng"}

<!--en:f0e670cc-->
[Động lực và ràng buộc triển khai]{.kicker}

<!--en:62dd1f60-->
- **Trung tâm dữ liệu so với thiết bị biên:** VGG-16 đòi hỏi $15.3\textrm{B}$ MAC/khung hình và $550\textrm{ MB}$ trọng số fp32; MobileNetV1 đạt $70.6\%$ top-1 trên ImageNet ($-0.9\%$) với **ít hơn $27\times$ MAC** ($0.57\textrm{B}$) và **ít hơn $33\times$ trọng số** ($4.2\textrm{M}$).

<!--en:d96b6e16-->
- **Ba trụ cột:** Phân tách thành tích chập tách biệt theo chiều sâu, phóng đại tổ hợp + cổng SE, và hợp nhất nhánh từ huấn luyện sang suy luận kiểu RepVGG.

<!--en:1b0f625e-->
::: {.slide title="Từ tích chập theo nhóm đến giới hạn theo chiều sâu"}

<!--en:7aedd311-->
[Ma trận kết nối kênh]{.kicker}

<!--en:5e2de1a2-->
Một phép tích chập $k \times k$ tiêu chuẩn tăng chi phí bậc hai theo độ rộng ($c_{\textrm{i}} c_{\textrm{o}} k^2$) vì mỗi kênh đầu ra chập với mọi kênh đầu vào bằng một bộ lọc không gian độc lập:

<!--en:0b190196-->
- **Tích chập theo nhóm ($g$ nhóm):** Chia các kênh thành $g$ khối rời nhau $c_{\textrm{i}}/g \to c_{\textrm{o}}/g$, biến ma trận kết nối thành dạng đường chéo khối và giảm số trọng số cùng MAC xuống $c_{\textrm{i}} c_{\textrm{o}} k^2 / g$.

<!--en:7acb2031-->
- **Giới hạn theo chiều sâu ($g = c_{\textrm{i}} = c_{\textrm{o}}$):** Mỗi nhóm chỉ chứa **một kênh duy nhất**. Mỗi kênh trong số $c_{\textrm{i}}$ kênh được lọc bởi hạt nhân chuyên biệt cỡ $k \times k$ của riêng nó (tổng cộng $c_{\textrm{i}} k^2$ trọng số) mà không trộn giữa các kênh.

<!--en:5149dafa-->
::: {.slide title="Tích chập tách biệt theo chiều sâu: tách riêng không gian và kênh"}

<!--en:17304bef-->
[Phân tách hai bước]{.kicker}

<!--en:ad551ea1-->
Nối tiếp bộ lọc không gian theo chiều sâu cỡ $k \times k$ với tầng trộn kênh theo điểm cỡ $1 \times 1$ sẽ tách một phép tích chập đầy đủ thành hai bước gọn nhẹ:

<!--en:fdb7b3a7-->
- **Bước 1 – Theo chiều sâu (cỡ $k \times k$, với $g = c_{\textrm{i}}$):** Lọc các lân cận không gian độc lập trong từng kênh đầu vào: $h w c_{\textrm{i}} k^2$ phép nhân-cộng.

<!--en:415a4090-->
- **Bước 2 – Theo điểm (cỡ $1 \times 1$, từ $c_{\textrm{i}} \to c_{\textrm{o}}$):** Tổ hợp tuyến tính $c_{\textrm{i}}$ kênh đã lọc tại mỗi điểm ảnh: $h w c_{\textrm{i}} c_{\textrm{o}}$ phép nhân-cộng.

<!--en:5f6baf27-->
- **Hạn chế biểu diễn (phân tách hạt nhân hạng 1):** Tương đương với việc ép mỗi bộ lọc đầy đủ cỡ $k\times k$ của cặp $(o, c)$ vào dạng tích nhân tử $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$.

<!--en:d87a183c-->
::: {.slide title="Tỷ số FLOP và tham số của tích chập tách biệt theo chiều sâu"}

<!--en:aefbeeb4-->
[Mức tiết kiệm định lượng]{.kicker}

<!--en:c70202d8-->
Chia chi phí tách biệt hai bước cho chi phí tích chập đầy đủ tiêu chuẩn cho ta tỷ số giảm chính xác cho cả số tham số lẫn số phép nhân-cộng:

<!--en:1145c70e-->
- **Tăng tốc tiệm cận $k^2$ lần:** Khi $c_{\textrm{o}} \gg k^2$, số hạng $1/c_{\textrm{o}}$ trở nên không đáng kể và tầng tách biệt $3\times 3$ chỉ tốn **$\approx 1/9$** (rẻ hơn hệ số $8\text{--}9\times$) so với tầng đầy đủ $3\times 3$; tầng tách biệt $7\times 7$ (ConvNeXt) chỉ tốn $\approx 1/49$.

<!--en:d1fda345-->
- **Kiểm chứng tại $c_{\textrm{i}} = c_{\textrm{o}} = 128, k = 3$:** $(1/128 + 1/9)^{-1} = 147{,}456 / 17{,}536 \approx \mathbf{8.41\times}$ trọng số ít hơn:

<!--en:177d1957-->
::: {.slide title="MobileNetV1 và khối tách biệt theo chiều sâu"}

<!--en:9cb76810-->
[Kiến trúc MobileNet]{.kicker}

<!--en:599b5ec7-->
MobileNetV1 thay thế mọi tầng tích chập tiêu chuẩn sau khối gốc bằng khối `Depthwise 3×3 -> BN -> ReLU -> Pointwise 1×1 -> BN -> ReLU`:

<!--en:ab3a7868-->
- **Giảm mẫu bằng tích chập chiều sâu có sải bước:** Đặt `stride=2` ở phép tích chập theo chiều sâu $3\times 3$ giúp giảm một nửa độ phân giải mà không cần tầng gộp riêng.

<!--en:0e5df5cd-->
- **Mini-MobileNet trên Fashion-MNIST cỡ $96\times 96$:** Khối gốc $3\times 3$ sải bước 2 gồm 32 kênh theo sau bởi 7 khối tách biệt tăng dần lên 512 kênh chỉ dùng **$542{,}474$ tham số** (so với mức $4.66\text{M}$ trọng số nếu 7 khối đó là tích chập đầy đủ cỡ $3\times 3$ – giảm $8.8\times$).

<!--en:436878ba-->
::: {.slide title="Lập trình khối tách biệt theo chiều sâu bằng mã nguồn"}

<!--en:2e26dadc-->
[Khối Mini-MobileNet]{.kicker}

<!--en:0a4ee8f1-->
Tích chập theo chiều sâu $3\times 3$ (mỗi kênh một bộ lọc), tiếp nối bởi tầng trộn kênh theo điểm $1\times 1$:

<!--en:74fbe6b0-->
::: {.slide title="Lắp ráp Mini-MobileNet và đếm số tham số"}

<!--en:e7d7882e-->
[Mạng xương sống Mini-MobileNet]{.kicker}

<!--en:76763efd-->
::: {.slide title="MobileNetV2: khối cổ chai đảo ngược và phép chiếu tuyến tính"}

<!--en:3d34459c-->
[Khối cổ chai đảo ngược]{.kicker}

<!--en:3cc26e9d-->
Khi bộ lọc $3\times 3$ là theo chiều sâu thay vì đầy đủ, bản thân nó đã rất rẻ, và vì mỗi kênh chỉ học đúng một bộ lọc nên nó cần không gian kênh *rộng* để đủ sức biểu diễn:

<!--en:2f48a61d-->
- **Cổ chai ResNet cổ điển (trái):** Nén $256 \xrightarrow{1\times 1} 64$ $\to$ $\text{dense } 3\times 3$ $\to$ $64 \xrightarrow{1\times 1} 256$ để phép tích chập đầy đủ $3\times 3$ đắt đỏ chạy ở độ rộng hẹp.

<!--en:a093c0fc-->
- **Cổ chai đảo ngược (phải, MobileNetV2):** Giữ luồng phần dư mỏng ($24$ kênh), *mở rộng* hệ số $6\times$ qua tầng $1\times 1$ ($24 \to 144$), chạy tích chập theo chiều sâu cỡ $3\times 3$ ở mức $144$ kênh rồi chiếu $144 \to 24$.

<!--en:2d5c7a4c-->
- **Vì sao phép chiếu $1\times 1$ cuối cùng bỏ ReLU:** Áp dụng ReLU lên cổ chai 24 kênh số chiều thấp sẽ xóa sạch các tọa độ âm; giữ phép chiếu hẹp ở dạng *tuyến tính* giúp bảo toàn thông tin trong khi các nhánh tắt mỏng giảm thiểu lưu lượng SRAM giữa các khối.

<!--en:a19c00b2-->
::: {.slide title="Đo kiểm có kiểm soát: khớp tham số so với khớp FLOP"}

<!--en:fd01f7e0-->
[So sánh ba chiều]{.kicker}

<!--en:75e96104-->
Ta so sánh `MiniMobileNet` (có $542\text{K}$ tham số, $50.3\text{M}$ MAC) với hai mô hình cơ sở tích chập đầy đủ kiểu VGG trên Fashion-MNIST cỡ $96\times 96$: mô hình `VGGSmall` khớp theo *tham số* ($584\text{K}$ tham số, độ rộng tối đa 128) và `VGG-style, narrow` khớp theo *số phép nhân-cộng* ($49.1\text{M}$ MAC, độ rộng $\div 2.8$, gồm $76\text{K}$ tham số):

<!--en:95ae5244-->
::: {.slide title="Vì sao giảm 7.7× FLOP chỉ giúp GPU chạy nhanh hơn 2–3.5×"}

<!--en:4103de9d-->
[Phân tích hệ thống: cường độ số học]{.kicker}

<!--en:7362d81c-->
- **Khớp tham số (`VGGSmall`, 385M MAC):** Nhiều hơn $7.7\times$ MAC so với `MiniMobileNet` ($50.3\textrm{M}$), nhưng chỉ chậm hơn $2\text{--}3.5\times$ trên GPU (độ chính xác $93.8\%$ so với $91.5\%$).

<!--en:af9cadc9-->
- **Khớp FLOP (`VGG-style, narrow`, 49.1M MAC):** Vượt `MiniMobileNet` về độ chính xác ($93\%$) *đồng thời* chạy nhanh hơn (thời gian bằng $0.5\text{--}0.8\times$).

<!--en:2bed1aa9-->
- **Nút thắt Roofline:** Tích chập theo chiều sâu cỡ $3 \times 3$ chỉ thực hiện $9$ MAC/lần đọc, so với mức $9c_\textrm{o}$ của tích chập đầy đủ cỡ $3 \times 3$.

<!--en:f772c259-->
::: {.slide title="Phóng đại tổ hợp và tìm kiếm kiến trúc có xét độ trễ"}

<!--en:2f40a7f0-->
[EfficientNet và EfficientNetV2]{.kicker}

<!--en:4de6e61c-->
- **Phóng đại tổ hợp (Tan và Le, 2019):** Mỗi bậc $\phi$ nhân bộ $(d, w, r)$ theo $(1.2^\phi, 1.1^\phi, 1.15^\phi)$, làm chi phí tính toán tăng $\approx 1.92^\phi$.

<!--en:f77313f2-->
- **NAS có xét độ trễ (EfficientNetV2):** Thay các giai đoạn theo chiều sâu độ phân giải cao ở đầu mạng bằng tích chập đầy đủ $3 \times 3$ hợp nhất để đạt cường độ số học cao hơn trên GPU.

<!--en:43835e8c-->
::: {.slide title="Nén-và-kích thích (SE): chú ý kênh toàn cục"}

<!--en:4bc9f364-->
[Cổng nén-và-kích thích]{.kicker}

<!--en:bed3fb4c-->
- **Nén $\to$ kích thích $\to$ co giãn lại:** Gộp từ $(C, H, W) \to (C, 1, 1)$ rồi chạy MLP đóng mở cổng $C \to C/r \to C$ (hàm $\sigma$) với chưa tới $<0.03\%$ MAC tăng thêm.

<!--en:6359e329-->
::: {.slide title="RepVGG: huấn luyện đa nhánh, suy luận một đường thẳng"}

<!--en:86db09c5-->
[Tái tham số hóa cấu trúc]{.kicker}

<!--en:2bc40b68-->
Cấu trúc phần dư đa nhánh rất dễ tối ưu khi huấn luyện, trong khi chồng tầng $3\times 3$ một đường thẳng lại đạt hiệu suất bộ nhớ và tính toán cao nhất khi suy luận. *RepVGG* (Ding và cộng sự, 2021) nối liền hai thế giới nhờ hợp nhất đại số:

<!--en:d709b6fd-->
- **Khối lúc huấn luyện:** Cộng ba nhánh chuẩn hóa theo batch song song trước ReLU:
  $$\mathbf{Y} = \textrm{ReLU}\bigl(\textrm{BN}_3(\textrm{Conv}_{3\times 3}(\mathbf{X})) + \textrm{BN}_1(\textrm{Conv}_{1\times 1}(\mathbf{X})) + \textrm{BN}_0(\mathbf{X})\bigr)$$

<!--en:76e6755d-->
- **Hợp nhất lúc triển khai:** Vì cả ba nhánh bên trong $\textrm{ReLU}(\cdot)$ đều là toán tử tuyến tính khi suy luận, chúng gộp đại số thành **một tầng tích chập $3\times 3$ duy nhất có hệ số điều chỉnh**, loại bỏ hai nhánh và hai vùng đệm kích hoạt sống.

<!--en:b5dc86c5-->
::: {.slide title="Ba bước đại số tuyến tính để hợp nhất nhánh"}

<!--en:d4659533-->
[Gộp BN đại số và cộng hạt nhân]{.kicker}

<!--en:e6870553-->
Thu gọn một `RepVGGBlock` đã huấn luyện thành một tầng cỡ $3\times 3$ có tham số $(\hat{\mathbf{W}}, \hat{\mathbf{b}})$ cần ba phép biến đổi chính xác trên mỗi kênh đầu ra $o$:

<!--en:3cb97bb7-->
- **1. Gộp BatchNorm chế độ suy luận vào từng nhánh:** Với thống kê trượt đã đóng băng $(\mu_o, \sigma_o^2)$ cùng cặp tham số $(\gamma_o, \beta_o)$:
  $$\hat{\mathbf{W}}_o = \frac{\gamma_o}{\sqrt{\sigma_o^2 + \epsilon}}\,\mathbf{W}_o, \qquad \hat{b}_o = \beta_o + \frac{\gamma_o(b_o - \mu_o)}{\sqrt{\sigma_o^2 + \epsilon}}$$

<!--en:ba81a543-->
- **2. Nhúng nhánh $1\times 1$ và nhánh đồng nhất thành hạt nhân cỡ $3\times 3$:** Đệm số không rộng 1 điểm ảnh quanh mọi phía cho hạt nhân $1\times 1$; viết ánh xạ đồng nhất trên kênh $o$ thành hạt nhân $3\times 3$ có giá trị $1$ tại tâm $(i=o, 1, 1)$ và bằng $0$ ở mọi nơi khác.

<!--en:d66a0b6d-->
- **3. Cộng theo tính tuyến tính:** $\hat{\mathbf{W}}_{\text{fused}} = \hat{\mathbf{W}}^{(3)} + \hat{\mathbf{W}}^{(1)} + \hat{\mathbf{W}}^{(0)}$ và $\hat{\mathbf{b}}_{\text{fused}} = \hat{\mathbf{b}}^{(3)} + \hat{\mathbf{b}}^{(1)} + \hat{\mathbf{b}}^{(0)}$.

<!--en:486821bc-->
::: {.slide title="Lập trình hợp nhất nhánh (`fuse_bn` và `fuse_block`)"}

<!--en:880813c7-->
[Mã nguồn hợp nhất RepVGG]{.kicker}

<!--en:db01073f-->
Gộp BatchNorm của từng nhánh vào hạt nhân $3\times 3$, rồi cộng cả ba thành một phép tích chập duy nhất:

<!--en:1f50b2a3-->
::: {.slide title="Tương đương chính xác ở FP32 so với cạm bẫy lượng tử hóa INT8"}

<!--en:f02f2aab-->
[Kiểm chứng mã nguồn và cạm bẫy triển khai]{.kicker}

<!--en:24eda2a4-->
Ta lập trình `fuse_bn` và `fuse_block`, kiểm chứng sự tương đương chính xác ở `float32`, đồng thời nêu bật một rủi ro nghiêm trọng khi lượng tử hóa sau huấn luyện:

<!--en:b18025f2-->
- **Chính xác tới sai số làm tròn FP32 ($\sim 10^{-6}$):** Sau khi cập nhật thống kê trượt và ngẫu nhiên hóa $(\gamma, \beta)$, tầng $3\times 3$ hợp nhất khớp với khối 3 nhánh trong phạm vi $10^{-6}$.

<!--en:e72d5886-->
- **Cạm bẫy – tương đương FP32 $\neq$ tương đương INT8 (Chu và cộng sự, 2024):** Vì điểm chính giữa của $\hat{\mathbf{W}}_{\text{fused}}$ cộng ba nhánh chuẩn hóa độc lập có thang độ rất khác nhau ($\gamma_o / \sqrt{\sigma_o^2 + \epsilon}$), trọng số hợp nhất sinh ra các điểm ngoại lai đuôi nặng. Lượng tử hóa đều 8-bit ngây thơ (256 mức) làm RepVGG-B0 hợp nhất trên ImageNet tụt từ **$75.1\%$ xuống $40.2\%$** (khôi phục được nhờ QAT hoặc điều chuẩn hệ số tỷ lệ nhánh).

<!--en:09253856-->
::: {.slide title="Kiểm tra khái niệm: mức tiết kiệm tách biệt, chi phí SE và gộp BN"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:f9fb00e6-->
Hãy giải ba bài kiểm tra định lượng về hiệu quả dưới đây:

<!--en:f606a35e-->
1. **Mức tiết kiệm tách biệt $7\times 7$:** Trong ConvNeXt (§{sec_convnext}), một khối dùng tích chập theo chiều sâu cỡ $7\times 7$ nối tiếp bởi tích chập cỡ $1\times 1$ ở độ rộng $c_{\textrm{i}} = c_{\textrm{o}} = 96$. Cặp tách biệt theo chiều sâu này rẻ hơn bao nhiêu lần so với một phép tích chập đầy đủ $7\times 7$ tại $c = 96$?

<!--en:9b68d009-->
2. **Chi phí phụ trội của nén-và-kích thích:** Trên một giai đoạn có $c = 256$ kênh ở độ phân giải $14\times 14$, hãy so sánh số phép nhân-cộng của cổng SE ($r = 4$) với một phép tích chập đầy đủ cỡ $3\times 3$ (ánh xạ $256 \to 256$).

<!--en:c3c0d55f-->
3. **Gộp BN bằng tay:** Một kênh tích chập không có hệ số điều chỉnh ($b_o = 0$) có hạt nhân $\mathbf{W}_o$ đi kèm BatchNorm với trung bình trượt $\mu_o = 0.5$, phương sai trượt $\sigma_o^2 + \epsilon = 0.25$, hệ số tỷ lệ $\gamma_o = 1$ và độ dịch $\beta_o = 0$. Hạt nhân đã gộp $\hat{\mathbf{W}}_o$ và hệ số điều chỉnh $\hat{b}_o$ bằng bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:81bc8be9-->
1. Tỷ số giảm: $1/c_{\textrm{o}} + 1/k^2 = 1/96 + 1/49 \approx 0.0308$, tức **rẻ hơn $32.4\times$** (tiến dần tới $49\times$ khi $c_{\textrm{o}}$ tăng).

<!--en:968327b3-->
2. **Cổng SE:** $2 c^2 / r = 2(256^2)/4 = 32{,}768$ MAC (tác động lên vector đã gộp $1\times 1$). **Tích chập đầy đủ $3\times 3$:** $14^2 \cdot 9 \cdot 256^2 \approx 115.6\text{M}$ MAC. Cổng SE chỉ làm tăng vỏn vẹn **$0.028\%$** khối lượng số học.

<!--en:730748a7-->
3. Hệ số nhân tỷ lệ là $\gamma_o / \sqrt{\sigma_o^2 + \epsilon} = 1 / \sqrt{0.25} = 2$. Do đó $\hat{\mathbf{W}}_o = 2\mathbf{W}_o$ và $\hat{b}_o = 0 + 2(0 - 0.5) = -1$.

<!--en:75d81987-->
::: {.slide title="Tóm tắt: các ý chính về mạng tích chập hiệu quả"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:a8e09fc7-->
| Kỹ thuật | Dạng toán học / cấu trúc | Lợi ích hiệu quả và lưu ý thực tế |

<!--en:88758c7b-->
| **Tích chập tách biệt theo chiều sâu** | Theo chiều sâu cỡ $k\times k$ ($g=c_{\textrm{i}}$) + theo điểm cỡ $1\times 1$ ($c_{\textrm{i}}\to c_{\textrm{o}}$) | Giảm trọng số và MAC còn $1/c_{\textrm{o}} + 1/k^2$ ($\approx 1/9$ với cỡ $3\times 3$), nhưng bước theo chiều sâu có cường độ số học thấp ($9$ MAC/lần đọc) |

<!--en:5c41767d-->
| **Cổ chai đảo ngược (MBConv)** | Phần dư mỏng ($c$) $\to$ tầng $1\times 1$ ($tc$) $\to$ tầng $\text{DW } 3\times 3$ ($tc$) $\to$ tuyến tính $1\times 1$ ($c$) | Giữ tensor giữa các khối gọn trong SRAM; bỏ ReLU cuối để tránh suy giảm hạng ở cổ chai hẹp |

<!--en:256d7589-->
| **Phóng đại tổ hợp** | Nhân $(d, w, r) \leftarrow (\alpha^\phi d, \beta^\phi w, \gamma^\phi r)$ với $\alpha\beta^2\gamma^2 \approx 2$ | Cân bằng đồng thời vùng tiếp nhận, dung lượng đặc trưng và độ chi tiết ảnh (EfficientNet) |

<!--en:62f9a8b9-->
| **Nén-và-kích thích (SE)** | $\mathbf{X} \odot \sigma(\mathbf{W}_2\,\textrm{ReLU}(\mathbf{W}_1\,\textrm{GAP}(\mathbf{X})))$ | Chú ý kênh toàn cục chỉ với $2c^2/r$ trọng số và $<0.1\%$ FLOP |

<!--en:cd2f0df5-->
| **Tái tham số hóa RepVGG** | Gộp $\textrm{BN}$ vào các nhánh $3\times 3, 1\times 1, \mathbf{I}$ rồi cộng thành một tầng $3\times 3$ | Dễ huấn luyện đa nhánh + tốc độ suy luận FP32 một đường thẳng; cần kiểm soát tỷ lệ nhánh khi lượng tử hóa INT8 |
