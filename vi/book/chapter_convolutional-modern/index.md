<!--en:c3e528a8-->
# Mạng nơ-ron tích chập hiện đại

<!--en:fcbebf97-->
Nắm vững cơ chế của tầng tích chập và LeNet trong tay (:numref:`chap_cnn`), giờ đây chúng ta lần theo một thập kỷ thiết kế kiến trúc tích chập, từ bước đột phá ImageNet năm 2012 của AlexNet cho đến cuộc đối thoại đầu thập niên 2020 giữa mạng tích chập và Vision Transformer. Thay vì xem mỗi mô hình cột mốc như một tạo tác biệt lập, ta đặt câu hỏi nút thắt nào đã thúc đẩy từng bước thiết kế và tích lũy dần một bộ công cụ xuyên suốt cả chương.

<!--en:b5e7c447-->
Các mục mở đầu chuyển từ những tầng nối dây thủ công sang các khối xây dựng dạng mô-đun. AlexNet (:numref:`sec_alexnet`) cho thấy học đặc trưng đầu-cuối đã vượt qua các quy trình thị giác chế tác thủ công như thế nào một khi tập dữ liệu gán nhãn lớn và GPU hội tụ, đưa vào hàm kích hoạt ReLU, dropout, tăng cường dữ liệu và lịch tốc độ học khởi động kèm cosin được tái sử dụng xuyên suốt chương, đồng thời bộc lộ sự mất cân đối gay gắt giữa khối lượng tính toán ở phần tích chập và số lượng tham số ở phần đầu phân loại kết nối đầy đủ. VGG, Network in Network (NiN) và GoogLeNet (:numref:`sec_blocks`) giải quyết sự mất cân đối đó bằng cách tổ chức mạng thành các khối $3 \times 3$ lặp lại được, trộn kênh trên từng điểm ảnh bằng tích chập $1 \times 1$, thay các đầu kết nối đầy đủ khổng lồ bằng gộp trung bình toàn cục và kết hợp các nhánh đa tỷ lệ song song bên trong bố cục gốc–thân–đầu.

<!--en:4e79ff87-->
Các mục ở giữa mở rộng độ sâu và hiệu quả phần cứng. Các tầng chuẩn hóa (:numref:`sec_batch_norm`) chuẩn hóa các giá trị kích hoạt trung gian trên toàn minibatch hoặc trong từng mẫu riêng lẻ, giúp các tầng ẩn không còn nhạy với thang độ trọng số và nới rộng dải tốc độ học khả dụng thêm nhiều bậc độ lớn. Mạng phần dư (:numref:`sec_resnet`) giải quyết hiện tượng suy thoái tối ưu ở các chồng mạng sâu tuần tự thông qua các kết nối tắt cộng tính $\mathbf{x} + g(\mathbf{x})$ giữ ánh xạ đồng nhất tại $g = 0$, trước khi mở rộng khối qua tích chập theo nhóm (ResNeXt) và ghép nối đặc trưng (DenseNet). Các mạng tích chập hiệu quả (:numref:`sec_efficient_cnns`) đặt độ trễ, bộ nhớ và năng lượng ngang hàng với độ chính xác nhờ phân tách thành tích chập tách biệt theo chiều sâu, khối cổ chai đảo ngược, phóng đại tổ hợp, cổng nén-và-kích thích cùng tái tham số hóa cấu trúc, đồng thời chỉ ra vì sao số lượng phép tính thường lệch khỏi thời gian chạy thực tế trên GPU.

<!--en:e931cb7c-->
Các mục khép lại chương tách bạch phương pháp huấn luyện khỏi kiến trúc. Các công thức huấn luyện hiện đại (:numref:`sec_training_recipes`) cho thấy kỹ thuật tối ưu hóa và điều chuẩn đương đại – AdamW, khởi động cosin, làm mượt nhãn, Mixup, CutMix, độ sâu ngẫu nhiên và lấy trung bình trọng số – đóng góp tới vài điểm phần trăm độ chính xác trên ImageNet cho một mạng ResNet giữ nguyên kiến trúc. Giữ cố định công thức ấy, ConvNeXt (:numref:`sec_convnext`) hiện đại hóa ResNet từng bước một để sánh ngang các Vision Transformer phân cấp mà không cần cơ chế chú ý, còn không gian thiết kế tích chập (:numref:`sec_cnn-design`) so sánh phân phối lỗi thực nghiệm trên các quần thể mẫu nhằm chắt lọc ra những quy tắc cấu trúc đơn giản của họ mô hình RegNet.

<!--en:e0422d3d-->
Mạng nơ-ron tích chập hiện đại<br>**AlexNet · khối mô-đun · chuẩn hóa · nhánh tắt phần dư · mạng tích chập hiệu quả · công thức huấn luyện · ConvNeXt · RegNet**

<!--en:c9a3fb38-->
::: {.slide title="Vì sao xếp chồng thêm nhiều tầng kiểu LeNet lại thất bại trong thực tế"}

<!--en:acc8203e-->
[Bài toán trung tâm]{.kicker}

<!--en:8e2134cc-->
- **Trôi tín hiệu và suy thoái tối ưu:** Hàm sigmoid co nhỏ gradient theo tỷ lệ $\le 1/4^L$; ngay cả khi có ReLU + BN, mạng tuần tự 56 tầng vẫn huấn luyện kém hơn mạng 20 tầng (mất mát $\approx 0.28$ so với $0.20$).

<!--en:42c9fb0c-->
- **92% phình tham số ở đầu phân loại và FLOP so với độ trễ:** AlexNet/VGG dồn $>92\%$ trọng số vào phần đầu mạng; tích chập theo chiều sâu cắt giảm $8\times$ MAC nhưng vấp phải giới hạn băng thông bộ nhớ GPU.

<!--en:8dc95df8-->
- **Công thức huấn luyện bị trộn lẫn:** Chỉ riêng công thức hiện đại (LAMB, mất mát BCE, RandAugment/Mixup/CutMix, 600 epoch) đã cộng thêm $4.3$ điểm cho ResNet-50 giữ nguyên kiến trúc ($76.1\% \to 80.4\%$).

<!--en:38b564de-->
::: {.slide title="Bộ công cụ kiến trúc xuyên suốt chương"}

<!--en:99e0030a-->
[Lộ trình chương]{.kicker}

<!--en:a7bdbd8d-->
- **§§{sec_alexnet}–§{num:sec_blocks} (AlexNet, VGG, NiN, GoogLeNet):** ReLU, dropout, khối $3 \times 3$, cổ chai $1 \times 1$ và gộp trung bình toàn cục bên trong khuôn mẫu gốc–thân–đầu.

<!--en:c5d48b77-->
- **§§{sec_batch_norm}–§{num:sec_resnet} (Chuẩn hóa và phần dư):** BatchNorm, LayerNorm, GroupNorm, nhánh tắt cộng tính $\mathbf{x} + g(\mathbf{x})$, khối ResNeXt theo nhóm và ghép nối DenseNet.

<!--en:136cab62-->
- **§§{sec_efficient_cnns}–§{num:sec_cnn-design} (Hiệu quả, công thức, ConvNeXt, RegNet):** Phân tách theo chiều sâu, hợp nhất RepVGG, AdamW/Mixup/EMA, khối ConvNeXt $7 \times 7$ và hàm phân phối tích lũy lỗi của quần thể.

<!--en:a2a396a1-->
::: {.slide title="Ba bất biến thiết kế thống nhất"}

<!--en:acd261d6-->
[Mô hình tư duy cốt lõi]{.kicker}

<!--en:c98fd784-->
- **1. Vùng tiếp nhận trên mỗi FLOP và GAP:** Xếp chồng tích chập $3 \times 3$ bao phủ vùng $5 \times 5$ ($18c^2$ so với $25c^2$) hoặc vùng $7 \times 7$ ($27c^2$ so với $49c^2$) với nhiều phép phi tuyến hơn; GAP loại bỏ phần đầu nặng 43M tham số.

<!--en:b524125d-->
- **2. Bất biến thang độ và lớp hàm lồng nhau:** $\textrm{BN}(a\mathbf{w}^\top\mathbf{h}) = \textrm{BN}(\mathbf{w}^\top\mathbf{h})$, còn $\mathbf{x} + g(\mathbf{x})$ giữ ánh xạ đồng nhất tại $g=0$ ($\mathcal{F} \subseteq \mathcal{F}'$).

<!--en:7d7f0815-->
- **3. Phân tách nhân tử so với cường độ số học:** Tích chập tách biệt theo chiều sâu giảm MAC xuống $1/c_\textrm{o} + 1/k^2 \approx 1/9$, nhưng đọc bộ nhớ với mật độ chỉ $9$ thay vì $9c_\textrm{o}$ MAC/lần đọc.

<!--en:e47006f5-->
::: {.slide title="Đo kiểm xuyên suốt có kiểm soát trên Fashion-MNIST"}

<!--en:343fa0a9-->
[So sánh thực nghiệm]{.kicker}

<!--en:e8dd206b-->
- **AlexNet $\to$ Quarter-VGG / ResNet-18:** Độ chính xác tăng từ $91\%$ lên $93\text{--}94\%$ trong khi số tham số co từ $46.8\textrm{M}$ xuống $11.2\textrm{M}$ (hoặc $0.6\textrm{M}$ khi dùng GAP).

<!--en:9616121d-->
- **BNLeNet và ResNet-56:** BatchNorm nới rộng dải tốc độ học khả dụng lên $300\times$ ($\eta_0 \in [0.03, 10]$); nhánh tắt phần dư đảo ngược sự suy thoái ở mạng 56 tầng.

<!--en:684beff0-->
- **ConvNeXt và RegNetX32:** Ngang bằng ResNet-18 ($\approx 94\%$) chỉ với $3.38\textrm{M}$ và $0.52\textrm{M}$ tham số (nhỏ hơn $21\times$).
