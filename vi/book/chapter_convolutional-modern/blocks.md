<!--en:14015428-->
# Khối, cổ chai và nhánh song song: VGG, NiN, GoogLeNet

<!--en:734692bf-->
AlexNet (:numref:`sec_alexnet`) được gọt giũa thủ công từng tầng một: chỗ này đặt hạt nhân cỡ $11 \times 11$, chỗ kia chọn 384 kênh, rồi chèn gộp cực đại sau tầng tích chập thứ nhất, thứ hai và thứ năm. Tinh chỉnh tay từng tầng vẫn còn xoay xở được với mô hình tám tầng, nhưng muốn mở rộng lên hai mươi tầng hoặc hơn thì cần tới những quy tắc thiết kế có hệ thống. Đáng chú ý không kém, AlexNet dồn tới 92% trong tổng số 47 triệu tham số vào phần đầu phân loại kết nối đầy đủ – nơi chỉ đóng góp 5% phép tính số học và phải dựa vào dropout mạnh để không học thuộc lòng tập huấn luyện. Giai đoạn 2013–2014, ba kiến trúc cột mốc đã lần lượt giải quyết những nút thắt này. Dù ngày nay người làm thực tế hiếm khi triển khai nguyên bản ba mô hình ấy, các ý tưởng cấu trúc mà chúng khai sinh vẫn hiện diện trong hầu hết mọi mạng tích chập hiện đại.

<!--en:59f11b2c-->
Thứ nhất, *VGG* :cite:`Simonyan.Zisserman.2014` chuyển đơn vị thiết kế từ từng tầng rời rạc sang các *khối* lặp lại gồm những phép tích chập nhỏ cỡ $3 \times 3$ nối tiếp bởi tầng gộp, biến toàn bộ kiến trúc thành một danh sách gọn gàng các thông số khối. Thứ hai, *Network in Network* (NiN) :cite:`Lin.Chen.Yan.2013` loại bỏ hoàn toàn phần đầu kết nối đầy đủ cồng kềnh, trộn kênh tại từng điểm ảnh thông qua tích chập cỡ $1 \times 1$ và rút gọn trực tiếp các bản đồ đặc trưng cuối thành điểm số lớp bằng phép gộp trung bình toàn cục. Thứ ba, *GoogLeNet* :cite:`Szegedy.Liu.Jia.ea.2015` tránh phải cam kết vào một kích thước hạt nhân duy nhất bằng cách chạy song song nhiều cỡ bộ lọc ngay bên trong mỗi khối, giữ cho các phép tích chập lớn vẫn vừa túi tiền tính toán nhờ các tầng cổ chai giảm kênh cỡ $1 \times 1$. Bên dưới, ta xây dựng cả ba kiến trúc, đếm số tham số cùng số phép nhân-cộng giống như đã làm với AlexNet, rồi huấn luyện chúng trên Fashion-MNIST dưới cùng lịch trình cosin để đối chiếu trực tiếp cạnh nhau.

<!--en:debe1453-->
## VGG: lấy khối làm đơn vị thiết kế

<!--en:dd8fad6a-->
### Xếp chồng các phép tích chập cỡ $3 \times 3$

<!--en:3f6b9c8a-->
Nếu sau mọi tầng tích chập đều đặt một tầng gộp sải bước 2, đầu vào có độ rộng $d$ chỉ chịu được tối đa $\lfloor\log_2 d\rfloor$ tầng trước khi co sập về $1 \times 1$ ($224 \to 112 \to 56 \to 28 \to 14 \to 7 \to 3 \to 1$). Muốn đi sâu hơn, ta buộc phải xếp chồng nhiều phép tích chập sải bước 1 bảo toàn kích thước tại mỗi mức độ phân giải không gian trước khi giảm mẫu.

<!--en:71ea682c-->
VGG :cite:`Simonyan.Zisserman.2014` chuẩn hóa toàn bộ về hạt nhân cỡ $3 \times 3$ – bộ lọc đối xứng nhỏ nhất nắm bắt được các lân cận trái/phải và trên/dưới. Hai tầng cỡ $3 \times 3$ xếp chồng bao phủ cùng vùng tiếp nhận cỡ $5 \times 5$ như một tầng cỡ $5 \times 5$ nhưng chỉ dùng $2 \cdot 9c^2 = 18c^2$ trọng số thay vì $25c^2$; ba tầng cỡ $3 \times 3$ xếp chồng bao phủ cửa sổ cỡ $7 \times 7$ chỉ với $27c^2$ trọng số thay vì $49c^2$, đồng thời chèn được ba hàm phi tuyến ReLU thay vì một. Một *khối VGG* xếp chồng `num_convs` phép tích chập có đệm cỡ $3 \times 3$ đi kèm ReLU, theo sau là phép gộp cực đại cỡ $2 \times 2$ sải bước 2:

<!--en:0dbd5afd-->
### Mạng VGG

<!--en:76991338-->
Một mạng VGG hoàn chỉnh nối chuỗi một dãy các khối như vậy rồi gắn phần đầu phân loại kết nối đầy đủ của AlexNet – gồm hai tầng ẩn 4096 nút có dropout nối tiếp bởi tầng đầu ra. :numref:`fig_vgg` đặt VGG-11 đối chiếu với AlexNet. Năm giai đoạn gộp lần lượt chia đôi đầu vào cỡ $224 \times 224$ xuống còn $7 \times 7$, trong khi số kênh nhân đôi qua từng giai đoạn cho tới khi đạt 512.

<!--en:078f5220-->
![AlexNet (trái) và VGG-11 (phải) cho ảnh một kênh cỡ $224 \times 224$ và mười lớp; đầu vào nằm ở phía dưới. Các tầng của AlexNet được chọn rời rạc từng tầng một; VGG lặp lại cùng một kiểu khối gồm vài phép tích chập cỡ $3 \times 3$ nối tiếp bởi gộp cực đại với số kênh tăng dần.](../img/arch-vgg.svg)

<!--en:eb54da00-->
Vì mỗi khối VGG được xác định trọn vẹn bởi hai số nguyên (số phép tích chập và số kênh đầu ra), toàn bộ phần thân tích chập có thể truyền vào dưới dạng danh sách các bộ hai `(num_convs, out_channels)` (`arch`). Thay vì định nghĩa một kiến trúc cứng nhắc duy nhất, VGG định nghĩa cả một *họ kiến trúc tham số hóa*: VGG-11, VGG-16 và VGG-19 dùng chung đúng một lớp mã nguồn và chỉ khác nhau ở `arch`. Xem cấu trúc liên kết mạng như dữ liệu mô-đun hóa thay vì mã nguồn nối cứng thủ công chính là di sản bền bỉ nhất của VGG. Giống như ở :numref:`sec_alexnet`, ta khởi tạo mọi mạng trong mục này bằng trọng số chuẩn He và hệ số điều chỉnh bằng không.

<!--en:4da14f49-->
Giống như với AlexNet, các mạng được dựng từ bộ chứa `HybridSequential` cùng các `HybridBlock` rồi biên dịch thành một đồ thị duy nhất nhờ `hybridize()`. Tầng `Dense` của Gluon tự động trải phẳng đầu vào nên phần đầu mạng không cần tầng trải phẳng riêng.

<!--en:6bf815dd-->
Giống như với AlexNet, `Trainer` sẽ gọi `weight_init` trên mọi tầng ngay sau khi minibatch đầu tiên ấn định kích thước cho các tầng khởi tạo trễ.

<!--en:c38ad8f5-->
Hàm `he()` cấp cho mỗi tầng một bộ khởi tạo riêng, bởi bộ khởi tạo Keras không gắn hạt giống sẽ trả về cùng một dãy giá trị ở mọi lần gọi.

<!--en:29e469ea-->
Từ điển `init` chuyển bộ khởi tạo trọng số cùng các luồng số ngẫu nhiên tới từng tầng.

<!--en:211ab761-->
`VGG` nhận kích thước ảnh qua `input_shape`, bởi các tầng NNX cần biết kích thước đầu vào ngay lúc khởi tạo: tầng kết nối đầy đủ đầu tiên đọc $h w c$ con số ứng với bản đồ đặc trưng cuối có $h \times w$ điểm ảnh và $c$ kênh.

<!--en:ce5d79ce-->
VGG-11, biến thể nhỏ nhất trong bài báo gốc, xếp chồng năm khối có số tầng tích chập là (1, 1, 2, 2, 2) và số kênh là (64, 128, 256, 512, 512) – gồm tám tầng tích chập cộng ba tầng kết nối đầy đủ, tổng cộng 11 tầng có tham số. Ta hãy kiểm tra kích thước các tensor trung gian trên một ảnh đơn cỡ $224 \times 224$.

<!--en:c53876b3-->
Khối tích chập cuối cùng xuất ra tensor cỡ $512 \times 7 \times 7$, trải phẳng thành 25 088 đặc trưng đi vào đầu kết nối đầy đủ. Kiểm đếm từng tầng giống như ở AlexNet cho thấy VGG-11 chứa 128.8 triệu tham số và thực hiện 7.5 tỷ phép nhân-cộng mỗi ảnh – gấp tám lần chi phí tính toán của AlexNet. Một lần nữa, tham số và phép tính lại tập trung ở hai nơi hoàn toàn trái ngược nhau: phần đầu kết nối đầy đủ giữ 93% tổng trọng số, trong đó riêng ma trận đầu tiên cỡ $25{,}088 \times 4096$ đã chiếm 103 triệu tham số.

<!--en:70d292d9-->
### Huấn luyện

<!--en:7fb7b362-->
Vì chạy khối lượng tính toán gấp tám lần AlexNet là quá nặng không cần thiết cho bài minh họa trên Fashion-MNIST, ta huấn luyện phiên bản VGG-11 giảm tư độ rộng với số kênh 16, 32, 64, 128 và 128, thực hiện 512 triệu phép nhân-cộng mỗi ảnh – xấp xỉ một nửa so với 938 triệu của AlexNet. Mọi thiết lập huấn luyện còn lại đều giữ giống :numref:`sec_alexnet`: ảnh phóng mẫu lên $224 \times 224$, kích thước batch 128 và 10 epoch SGD dùng lịch trình khởi động kèm cosin của :numref:`sec_alexnet`, tái sử dụng `configure_optimizers` từ AlexNet.

<!--en:bec8842c-->
Siêu tham số duy nhất thay đổi giữa các mạng trong mục này là tốc độ học đỉnh. Tại mức đỉnh 0.1, vài kiến trúc chưa chuẩn hóa bên dưới nằm sát ngưỡng mất ổn định, đôi lúc phân kỳ hoặc dậm chân ở mức đoán mò; những mô hình đó được huấn luyện ở mức 0.03. Mạng VGG một phần tư độ rộng của ta huấn luyện êm ái ở 0.1 và đạt cao hơn từ 1.5 đến 2 điểm phần trăm so với mức 0.03, nên ta chạy nó tại 0.1.

<!--en:be5ef793-->
Sau khi gắn lịch trình khởi động cosin, ta huấn luyện `VGG` một phần tư độ rộng trên Fashion-MNIST cỡ $224 \times 224$ trong 10 epoch và lưu quỹ đạo kiểm định vào `val_acc['VGG']`.

<!--en:53d06342-->
Mạng VGG một phần tư độ rộng đạt độ chính xác kiểm định khoảng 93%, vượt trước AlexNet hai điểm phần trăm chỉ với khoảng một nửa lượng phép tính số học. Công bằng mà nói, phần lớn khoảng dẫn trước ấy đến từ tốc độ học cao hơn: khi chạy ở cùng tốc độ đỉnh 0.03 của AlexNet, chính mạng VGG này kết thúc ngay dưới 92%, như ta sẽ kiểm chứng ngay sau đây. Tuy nhiên, hãy để ý điều mà việc thu hẹp phần thân tích chập vẫn chưa khắc phục được: dù các tầng tích chập đã co lại chỉ còn 0.6 triệu tham số, phần đầu kết nối đầy đủ vẫn ánh xạ $128 \times 7 \times 7 = 6272$ kích hoạt sang 4096 nút ẩn, chiếm tới 42.5 triệu trên tổng số 43.1 triệu tham số của mô hình – con số đáng kinh ngạc là 99%. Kiến trúc theo khối đã quy củ hóa phần thân mạng, nhưng vẫn để mặc phần đầu phình to như cũ.

<!--en:bfb24bf3-->
## NiN: tích chập cỡ $1 \times 1$ và gộp trung bình toàn cục

<!--en:6abc2384-->
Đầu phân loại kết nối đầy đủ tiêu tốn hàng chục triệu tham số bởi nó gán một trọng số riêng nối từng tọa độ không gian của từng kênh tới từng nút ẩn. Toàn bộ sức chứa khổng lồ ấy chỉ phục vụ đúng một việc: tóm lược các bản đồ đặc trưng cuối thành logit của các lớp. *Network in Network* (NiN) đặt câu hỏi liệu ta có thể loại bỏ hoàn toàn đầu kết nối đầy đủ đó, đồng thời làm giàu thêm tính phi tuyến ngay bên trong mỗi khối tích chập hay không. Hãy nhớ rằng một phép tích chập thông thường đi kèm ReLU chỉ áp dụng một bộ lọc tuyến tính có cắt ngưỡng lên từng mảnh cục bộ. Để tính một hàm phi tuyến giàu sức biểu diễn hơn trên cùng cửa sổ không gian mà không cần phóng to hạt nhân, ta có thể xếp chồng các tầng trộn kênh tại từng điểm ảnh – chính là các phép tích chập cỡ $1 \times 1$ đã giới thiệu ở :numref:`subsec_1x1`.

<!--en:4831b688-->
### Khối NiN

<!--en:195f8123-->
Vì phép tích chập cỡ $1 \times 1$ áp dụng độc lập cùng một tầng kết nối đầy đủ tại mọi điểm ảnh, việc đặt hai phép tích chập cỡ $1 \times 1$ (mỗi phép đi kèm ReLU) nối tiếp ngay sau một phép tích chập không gian sẽ đặt một mạng MLP thu nhỏ có một tầng ẩn tại mọi vị trí không gian – từ đó có tên gọi *mạng lồng trong mạng* (network in network). :numref:`fig_nin` đối chiếu phần đầu kết nối đầy đủ của VGG với đoạn cuối của NiN.

<!--en:4eb38e1a-->
![Phần đầu của VGG (trái) và đoạn cuối của NiN (phải), cả hai cho bài toán mười lớp; đầu vào nằm ở phía dưới. VGG trải phẳng bản đồ đặc trưng cuối cùng đưa vào các tầng kết nối đầy đủ. Sau dropout, khối cuối của NiN gồm một phép tích chập cỡ $3 \times 3$ và hai phép tích chập cỡ $1 \times 1$ không đặt ReLU ở cuối sẽ xuất ra mỗi lớp một kênh, rồi gộp trung bình toàn cục biến từng kênh thành một điểm số.](../img/arch-nin.svg)

<!--en:7d7f64a2-->
### Gộp trung bình toàn cục

<!--en:84f24cf0-->
Ở phần khung xương sống, NiN mô phỏng lại kích thước hạt nhân và số kênh các giai đoạn đầu của AlexNet: các khối mở đầu bằng tích chập cỡ $11 \times 11$, $5 \times 5$ và $3 \times 3$ với độ rộng 96, 256 và 384, theo sau mỗi khối là gộp cực đại cỡ $3 \times 3$ sải bước 2. Tuy nhiên, ở đỉnh mạng, NiN rẽ lối dứt khoát khỏi AlexNet và VGG. Sau dropout, khối NiN thứ tư rộng 384 kênh kết thúc bằng một phép tích chập cỡ $1 \times 1$ có số kênh đầu ra đúng bằng số lớp phân loại (10 cho Fashion-MNIST), rồi *gộp trung bình toàn cục* (global average pooling) lấy trung bình từng bản đồ trong mười bản đồ đặc trưng đó trên toàn bộ tọa độ không gian để xuất trực tiếp mười logit lớp. Khi phần đầu gộp không chứa một tham số nào, bản thân khối cuối cùng buộc phải học cách tạo ra đáp ứng không gian trung bình cao ngay trên kênh ứng với lớp đúng.

<!--en:4b90a4d9-->
Hãy lưu ý một chi tiết lập trình rất quan trọng: khi truyền `num_classes` vào `nin_block`, phép tích chập cỡ $1 \times 1$ cuối cùng đó lược bỏ hàm kích hoạt ReLU vì đầu ra của nó là logit lớp thô. Đặt ReLU lên logit sẽ dẫn tới nguy cơ làm chết vĩnh viễn một lớp: nếu mọi vị trí không gian trên kênh của một lớp đồng loạt âm trên toàn tập dữ liệu thì logit và gradient của lớp đó sẽ triệt tiêu đồng nhất về 0, khiến SGD không bao giờ vực dậy được nữa.

<!--en:9700d406-->
Bên cạnh việc tiết kiệm tham số, gộp trung bình toàn cục còn đem lại một ưu điểm nguyên lý thứ hai. Vì tích chập có tính đẳng biến tịnh tiến còn phép lấy trung bình trên mọi tọa độ không gian bất biến với hoán vị vị trí, điểm số lớp thu được không phụ thuộc vào việc vật thể xuất hiện *ở đâu* trong ảnh (sai khác chỉ do hiệu ứng viền và sải bước). Ngược lại, một đầu kết nối đầy đủ sau trải phẳng gán trọng số riêng biệt cho từng ô không gian nên buộc phải học lại cùng một vật thể ở từng vị trí.

<!--en:c178d69b-->
Ta hãy truy vết kích thước tensor trên một đầu vào đơn cỡ $224 \times 224$.

<!--en:f99ca3ba-->
Giống hệt như ở AlexNet, kích thước không gian hạ bậc lần lượt từ 224 xuống 54, 26, 12 rồi 5, sau đó khối NiN cuối xuất ra mười bản đồ điểm số cỡ $5 \times 5$ được gộp trung bình toàn cục thu gọn thành mười logit. Loại bỏ phần đầu kết nối đầy đủ cắt phăng tổng số tham số xuống chỉ còn 3.4 triệu (vỏn vẹn 7% quy mô của AlexNet), trong khi tổng khối lượng số học vẫn tương đương ở mức 798 triệu phép nhân-cộng mỗi ảnh (so với 938 triệu của AlexNet), bởi các phép tích chập cỡ $1 \times 1$ tăng thêm đã chuyển trọng tâm tính toán vào phần thân tích chập.

<!--en:513da5f5-->
### Huấn luyện NiN

<!--en:def88d1b-->
Ta huấn luyện NiN bằng cùng lịch trình bộ tối ưu như VGG, chọn tốc độ học đỉnh 0.03 vì các lần chạy tại 0.1 đôi khi bị phân kỳ.

<!--en:385f30aa-->
Sau 10 epoch, NiN đạt độ chính xác kiểm định khoảng 89% – thấp hơn khoảng hai điểm so với AlexNet và bốn điểm so với VGG một phần tư độ rộng. Mất mát huấn luyện kết thúc gần 0.30 (so với khoảng 0.22 của AlexNet) với mất mát kiểm định bám rất sát, cho thấy trong 10 epoch NiN hơi dưới khớp chứ không hề quá khớp. Đứng độc lập như một kiến trúc hoàn chỉnh, kết quả của NiN khá khiêm tốn so với chi phí số học của nó; tầm ảnh hưởng lâu dài của mạng nằm ở hai khối cơ sở tái sử dụng mà nó phổ biến rộng rãi: tích chập trộn kênh cỡ $1 \times 1$ và đầu mạng dùng gộp trung bình toàn cục.

<!--en:e79ddcb0-->
### Đầu gộp cho VGG

<!--en:09a0e42f-->
Vì NiN thay đổi đồng thời cả phần thân tích chập lẫn phần đầu phân loại nên chỉ nhìn vào điểm số của nó chưa cho ta biết phần đầu kết nối đầy đủ thực chất đã đóng góp bao nhiêu. Để cô lập riêng phần đầu mạng, ta giữ nguyên phần thân VGG một phần tư độ rộng và chỉ ghi đè `VGG.head`. Trong `PooledVGG`, phép gộp trung bình toàn cục tóm lược 128 kênh đầu ra của khối cuối cùng, rồi một tầng tuyến tính duy nhất ánh xạ trực tiếp 128 đặc trưng đó sang mười lớp – cắt bỏ 42.5 triệu trong tổng số 43.1 triệu tham số của mạng (cùng đúng bấy nhiêu phép nhân-cộng).

<!--en:52776463-->
Vì `PooledVGG`, giống như `NiN`, có thể phân kỳ hoặc sụp đổ ở tốc độ học 0.1, ta huấn luyện cả `VGG` lẫn `PooledVGG` tại cùng mức tốc độ học đỉnh `lr=0.03` và lưu độ chính xác kiểm định cuối cùng vào `heads`.

<!--en:54984f27-->
`PooledVGG` kết thúc ở độ chính xác kiểm định 89–90%, thấp hơn khoảng hai điểm phần trăm so với `VGG` dùng đầu kết nối đầy đủ (91–92% ở cùng tốc độ đỉnh 0.03), với mất mát huấn luyện cao hơn (khoảng 0.25 so với khoảng 0.20). Như vậy, với phần thân tích chập hẹp này khi huấn luyện 10 epoch trên Fashion-MNIST, sức chứa tăng thêm của đầu kết nối đầy đủ đổi được khoảng hai điểm độ chính xác – nhưng phải trả giá bằng tới 99% số tham số của toàn mô hình.

<!--en:ad6b848c-->
## GoogLeNet: các khối đa nhánh

<!--en:91b674ce-->
Mọi kiến trúc từ đầu chương tới giờ đều buộc người thiết kế phải chọn một kích thước hạt nhân duy nhất tại mỗi tầng: cỡ $1 \times 1$ trộn kênh cục bộ, cỡ $3 \times 3$ bắt kết cấu mịn, còn cỡ $5 \times 5$ bao quát lân cận rộng hơn, trong khi vật thể trong ảnh chụp thực tế lại xuất hiện ở đủ mọi thang kích thước. GoogLeNet hóa giải luôn sự lựa chọn ấy: *khối Inception* của nó xử lý cùng một đầu vào qua nhiều kích thước hạt nhân song song rồi nối các đầu ra lại dọc theo trục kênh. Chạy đồng thời nhiều cỡ bộ lọc theo lối ngây thơ sẽ làm bùng nổ cả số tham số lẫn khối lượng tính toán, nên GoogLeNet mượn phép tích chập cỡ $1 \times 1$ của NiN làm tầng cổ chai giảm chiều đặt ngay trước mọi bộ lọc không gian đắt đỏ.

<!--en:c0b25dcc-->
### Khối Inception

<!--en:de521f68-->
Như minh họa trong :numref:`fig_inception`, mỗi khối Inception chia đầu vào qua bốn nhánh song song: (1) một phép tích chập cỡ $1 \times 1$; (2) một phép giảm kênh cỡ $1 \times 1$ nối tiếp bởi tích chập cỡ $3 \times 3$; (3) một phép giảm kênh cỡ $1 \times 1$ nối tiếp bởi tích chập cỡ $5 \times 5$; và (4) một tầng gộp cực đại cỡ $3 \times 3$ sải bước 1 nối tiếp bởi tích chập cỡ $1 \times 1$. Mọi nhánh đều đệm đầu vào để giữ nguyên chiều cao và chiều rộng không gian, nhờ đó bốn đầu ra nối ghép khít nhau dọc theo chiều kênh. Số lượng kênh ở từng nhánh đóng vai trò các núm điều chỉnh phân bổ sức chứa qua các thang không gian. (Tên gọi của khối là lời nháy mắt dí dỏm gửi tới bộ phim *Inception* cùng câu đùa nổi tiếng trong giới học sâu: "chúng ta cần đi sâu hơn nữa".)

<!--en:fd7b1972-->
![Khối Inception; đầu vào nằm ở phía dưới. Bốn nhánh song song đọc cùng một đầu vào với các kích thước hạt nhân khác nhau; tích chập cỡ $1 \times 1$ giảm số kênh trước các phép tích chập cỡ $3 \times 3$ và $5 \times 5$; đầu ra của các nhánh được nối lại dọc theo chiều kênh. Các kích thước ghi trên hình ứng với khối Inception đầu tiên của GoogLeNet trên đầu vào cỡ $224 \times 224$.](../img/arch-inception-block.svg)

<!--en:9c4879f5-->
Khối Inception đầu tiên của GoogLeNet minh họa sống động mức tiết kiệm nhờ giảm kênh cỡ $1 \times 1$. Trên đầu vào cỡ $224 \times 224$, khối nhận 192 kênh tại độ phân giải $28 \times 28$ (:numref:`fig_inception`). Với độ rộng các nhánh $c_1 = 64$, $c_2 = (96, 128)$, $c_3 = (16, 32)$ và $c_4 = 32$, khối xuất ra $64 + 128 + 32 + 32 = 256$ kênh ở cùng độ phân giải $28 \times 28$. Nếu áp dụng thẳng phép tích chập cỡ $5 \times 5$ từ 192 kênh sang 32 kênh thì sẽ cần tới $25 \cdot 192 \cdot 32 = 153{,}600$ trọng số. Trong khi đó, chiếu 192 kênh xuống 16 kênh trước chỉ tốn $192 \cdot 16 = 3{,}072$ trọng số cho bước giảm chiều cỡ $1 \times 1$ cộng với $25 \cdot 16 \cdot 32 = 12{,}800$ trọng số cho bộ lọc cỡ $5 \times 5$ – tổng cộng 15 872 trọng số, giảm gần mười lần cả số tham số lẫn số phép nhân-cộng. Đặt một phép chiếu hẹp cỡ $1 \times 1$ ngay trước phép tích chập không gian đắt đỏ được gọi là thiết kế *cổ chai* (bottleneck), và nó đã trở thành một trong những khối cơ sở phổ biến nhất của thị giác sâu, tái xuất hiện ở :numref:`subsec_resnext` và :numref:`sec_efficient_cnns`.

<!--en:95ddcd32-->
### Gốc, thân và đầu

<!--en:8fbced55-->
Ở cấp độ vĩ mô, GoogLeNet định hình bản thiết kế ba phần *gốc–thân–đầu* (stem–body–head) được hầu hết các mạng khung xương sống thị giác hiện đại kế thừa. Phần *gốc* tiếp nhận điểm ảnh thô qua một chồng ngắn các tầng tích chập và tầng gộp tiêu chuẩn (ở đây gồm ba tích chập và hai gộp cực đại), nhanh chóng hạ độ phân giải không gian đi tám lần đồng thời mở rộng lên 192 kênh. Phần *thân* nối chuỗi chín khối Inception xếp thành ba giai đoạn gồm hai, năm và hai khối, ngăn cách nhau bởi gộp cực đại sải bước 2. Cuối cùng, phần *đầu* áp dụng thiết kế gọn nhẹ của NiN: gộp trung bình toàn cục nối tiếp bởi một tầng phân loại tuyến tính duy nhất.

<!--en:e6d43d32-->
Độ rộng từng nhánh của chín khối Inception trong bài báo gốc được tinh chỉnh thủ công chứ không rút ra từ một công thức đơn giản. Giống như ở VGG, ta mã hóa toàn bộ bảng thông số này dưới dạng dữ liệu có cấu trúc – một bộ các giai đoạn, mỗi giai đoạn chứa các bộ cấu hình cho từng khối Inception:

<!--en:5edb9d08-->
Truyền `arch` vào `GoogLeNet` sẽ lắp ghép phần gốc, ba giai đoạn Inception ngăn cách bởi gộp cực đại và phần đầu gộp toàn cục.

<!--en:3e671361-->
Với tổng cộng năm bước giảm mẫu sải bước 2, gồm ba bước bên trong phần gốc (phép tích chập cỡ $7 \times 7$ đầu tiên cộng hai tầng gộp cực đại) và hai bước nằm giữa các giai đoạn Inception, GoogLeNet thu nhỏ độ phân giải không gian đi 32 lần. Để giữ tốc độ huấn luyện Fashion-MNIST nhanh gọn, ta đổi cỡ đầu vào về $96 \times 96$, sao cho ba giai đoạn Inception vận hành ở kích thước $12 \times 12$, $6 \times 6$ và $3 \times 3$ trong khi chiều sâu kênh tăng dần từ 192 sau phần gốc lên 480, 832 và 1024.

<!--en:a9a0d159-->
GoogLeNet bỏ xa các mạng khác trong mục này về chiều sâu, trải dài 22 tầng có tham số dọc theo đường đi dài nhất (ba tầng ở phần gốc, hai tầng cho mỗi khối trên chín khối Inception và một tầng tuyến tính ở phần đầu). Cũng như NiN, ta huấn luyện mạng ở tốc độ học đỉnh 0.03 vì một số lần chạy tại 0.1 bị kẹt ở mức đoán mò. Hãy lưu ý một chi tiết thực nghiệm khi xem bảng đối chiếu bên dưới: vì ta huấn luyện trên đầu vào cỡ $96 \times 96$ thay vì $224 \times 224$, bộ 6.0 triệu tham số của GoogLeNet chỉ đòi hỏi 276 triệu phép nhân-cộng mỗi ảnh.

<!--en:86c504cb-->
Sau 10 epoch, GoogLeNet cán đích gần mức 91% độ chính xác kiểm định, ngang bằng AlexNet ở cùng tốc độ học đỉnh, với mất mát huấn luyện thấp hơn đôi chút (ngay dưới 0.20) và mất mát kiểm định tương đương (khoảng 0.25).

<!--en:8c8caa4a-->
## So sánh các mạng

<!--en:76ffc31a-->
Vì lịch trình cosin hạ mượt tốc độ học về không, độ chính xác kiểm định ở epoch cuối rất ổn định trên cả bốn mô hình và cho phép đối chiếu trực tiếp chúng với nhau:

<!--en:ec6e9425-->
:numref:`tab_blocks_scoreboard` tập hợp LeNet, AlexNet cùng cả bốn kiến trúc trong mục này, liệt kê độ phân giải đầu vào, số lượng tham số, số phép nhân-cộng mỗi ảnh, tốc độ học đỉnh và độ chính xác kiểm định trên Fashion-MNIST.

<!--en:2bf8fec3-->
:Số lượng tham số, phép nhân-cộng và độ chính xác kiểm định Fashion-MNIST của các mạng ở :numref:`sec_lenet`, :numref:`sec_alexnet` và mục này. Số phép nhân-cộng tính trên một ảnh ở đúng kích thước đầu vào lúc huấn luyện. Độ chính xác ghi nhận sau 10 epoch tại tốc độ học đỉnh tương ứng, viết dưới dạng khoảng giá trị qua các lần chạy lặp lại; một con số đơn lẻ nghĩa là các lần chạy chênh nhau chưa tới nửa điểm. Riêng kết quả của LeNet ghi sau 30 epoch với tốc độ học hằng định.

<!--en:802f11e3-->
| mạng | đầu vào | tham số | phép nhân-cộng | tốc độ đỉnh | độ chính xác kiểm định |

<!--en:66e6fc81-->
| LeNet | $28 \times 28$ | 0.06M | 0.4M | 2.0 | 88–90% (30 epoch) |

<!--en:4595ffc4-->
| AlexNet | $224 \times 224$ | 46.8M | 938M | 0.03 | 91% |

<!--en:59c5d0fe-->
| VGG, một phần tư độ rộng | $224 \times 224$ | 43.1M | 512M | 0.1 | 93% |

<!--en:8209b159-->
| VGG, một phần tư độ rộng | $224 \times 224$ | 43.1M | 512M | 0.03 | 91–92% |

<!--en:fe2927cf-->
| VGG, một phần tư độ rộng, đầu gộp | $224 \times 224$ | 0.6M | 470M | 0.03 | 89–90% |

<!--en:addf48a5-->
| NiN | $224 \times 224$ | 3.4M | 798M | 0.03 | 89% |

<!--en:8b2c2564-->
| GoogLeNet | $96 \times 96$ | 6.0M | 276M | 0.03 | 91% |

<!--en:21d8f540-->
Ba bài học nổi bật từ :numref:`tab_blocks_scoreboard`:

<!--en:4ea9280a-->
1. **Khối lượng phép tính thô không quyết định độ chính xác:** VGG một phần tư độ rộng đạt độ chính xác cao nhất chỉ với một nửa số phép nhân-cộng của AlexNet, trong khi NiN tiêu tốn lượng tính toán gần bằng AlexNet nhưng lại thấp hơn hai điểm.

<!--en:0cf9f67e-->
2. **Tầng cổ chai và giảm mẫu ở phần gốc cắt giảm mạnh ngân sách tham số và điểm ảnh:** GoogLeNet sánh ngang mức độ chính xác 91% của AlexNet với số tham số ít hơn $8\times$ (6.0M so với 46.8M) trên đầu vào cỡ $96 \times 96$ (276M phép nhân-cộng, dù tại cỡ $224 \times 224$ GoogLeNet thực hiện khoảng 1.5B phép nhân-cộng).

<!--en:24622eca-->
3. **Gộp trung bình toàn cục đánh đổi một biên độ nhỏ về độ chính xác trên thân mạng hẹp để tiết kiệm khối lượng tham số khổng lồ:** Thay đầu kết nối đầy đủ của `VGG` bằng gộp trung bình toàn cục (`PooledVGG`) loại bỏ 99% số tham số (43.1M $\to$ 0.6M) với cái giá khoảng 2 điểm phần trăm trên Fashion-MNIST, trong khi trên ImageNet phần thân sâu hơn đi kèm đầu gộp của GoogLeNet đã đánh bại thuyết phục các mô hình VGG 144M tham số.

<!--en:af1f2655-->
Cũng hãy để ý một bức trần chung chặn cả bốn mạng trên: chưa mạng nào chuẩn hóa kích hoạt trung gian, chưa mạng nào vượt quá khoảng 22 tầng mà không cần đầu phụ trợ hay tiền huấn luyện theo từng giai đoạn, đồng thời cả NiN, `PooledVGG` lẫn GoogLeNet đều mất ổn định khi nâng tốc độ học đỉnh từ 0.03 lên 0.1. Trong :numref:`sec_batch_norm`, ta khắc phục trực diện sự mong manh về thang độ lớn này.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:87cbece4-->
Sau AlexNet, thị giác học sâu chuyển dịch từ thiết kế thủ công từng tầng riêng lẻ sang lắp ghép các khối mô-đun. VGG giới thiệu các chồng lặp lại gồm tích chập có đệm cỡ $3 \times 3$ đi kèm phép gộp, chứng minh rằng xếp chồng hạt nhân nhỏ nắm bắt được vùng tiếp nhận rộng với ít trọng số hơn và nhiều hàm phi tuyến hơn, đồng thời biến cấu trúc liên kết mạng thành dữ liệu cấu hình. NiN đưa vào phép trộn kênh tại từng điểm ảnh cỡ $1 \times 1$ và thay thế các đầu phân loại kết nối đầy đủ khổng lồ (vốn chiếm trên 90% trọng số của AlexNet và VGG) bằng phép gộp trung bình toàn cục không tốn tham số. GoogLeNet kết hợp các nhánh song song đa thang đo với tầng cổ chai cỡ $1 \times 1$ bên trong bố cục gốc–thân–đầu mạch lạc. Trên Fashion-MNIST dưới cùng lịch trình khởi động cosin, VGG một phần tư độ rộng dẫn đầu về độ chính xác, GoogLeNet sánh ngang AlexNet chỉ với một phần tám số tham số, còn đổi đầu kết nối đầy đủ của VGG sang gộp trung bình toàn cục giúp tiết kiệm 99% số tham số với mức giảm khoảng hai điểm phần trăm.

<!--en:2294243a-->
## Bài tập

<!--en:e377c9ef-->
1. **Tính thông số VGG-16 từ cấu hình.** VGG-16 xếp chồng 13 tầng tích chập trong năm khối theo `arch=((2, 64), (2, 128), (3, 256), (3, 512), (3, 512))` cùng ba tầng kết nối đầy đủ có 4096, 4096 và 1000 nút trên ảnh RGB cỡ $224 \times 224$.
    1. Hãy tự tính tay số lượng tham số và số phép nhân-cộng, tách riêng phần thân tích chập với phần đầu kết nối đầy đủ, rồi kiểm chứng tổng số với con số 138 triệu tham số do :citet:`Simonyan.Zisserman.2014` báo cáo.
    1. Tầng đơn lẻ nào nắm giữ nhiều tham số nhất? Những tầng nào thực hiện nhiều phép nhân-cộng nhất, và vì sao có nhiều tầng tích chập bằng nhau đúng con số đó?

<!--en:3e0b32bf-->
1. [code] **Độ phân giải gốc.** Ảnh Fashion-MNIST vốn có cỡ $28 \times 28$, nên phóng mẫu lên $224 \times 224$ chỉ tiêu tốn tính toán mà không thêm thông tin.
    1. Hãy huấn luyện `VGG` một phần tư độ rộng (`arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128))`, `lr=0.1`) trên ảnh đổi cỡ về $56 \times 56$ và $84 \times 84$. Hãy nêu kích thước không gian của bản đồ đặc trưng đi vào đầu kết nối đầy đủ tại mỗi độ phân giải, đồng thời so sánh độ chính xác kiểm định và thời gian mỗi epoch với lần chạy $224 \times 224$.
    1. `GoogLeNet` giữ nguyên mã nguồn vẫn nhận được đầu vào cỡ $28 \times 28$ vì mọi bước giảm mẫu sải bước 2 đều có đệm để chia đôi độ phân giải (làm tròn lên). Hãy tính độ phân giải không gian mà từng giai đoạn trong ba giai đoạn Inception vận hành khi đầu vào là $28 \times 28$. Tại giai đoạn cuối cùng, các nhánh cỡ $3 \times 3$ và $5 \times 5$ thực chất tính toán gì?

<!--en:f0cb83fb-->
1. **Nguồn gốc của sự tiết kiệm.** ● Dựa vào bảng đếm theo tầng trong mục này và :numref:`tab_alexnet_cost`:
    1. Với VGG-11, `NiN` và `GoogLeNet` trên ảnh một kênh cỡ $224 \times 224$ gồm 10 lớp, hãy tách số lượng tham số và số phép nhân-cộng giữa các tầng tích chập và phần đầu phân loại.
    1. So với VGG-11, `NiN` tiết kiệm nhiều tham số hơn ở phần thân hay ở phần đầu? Còn `GoogLeNet` thì sao? Hãy trả lời cùng câu hỏi đó cho số phép nhân-cộng và nêu đích danh lựa chọn thiết kế tạo nên từng khoản tiết kiệm.

<!--en:ab640df9-->
1. [code] **Cắt bỏ Inception về một nhánh đơn.** ● Hãy xây dựng một biến thể của `GoogLeNet` trong đó các khối Inception chỉ giữ lại duy nhất nhánh cỡ $3 \times 3$ cùng bước giảm chiều cỡ $1 \times 1$ đi trước nó: cho phép tích chập cỡ $3 \times 3$ xuất ra số kênh đúng bằng toàn khối bốn nhánh, và chọn độ rộng giảm chiều cỡ $1 \times 1$ sao cho số tham số của mỗi khối chênh lệch không quá 10% so với khối gốc. Hãy huấn luyện cả hai mạng trên Fashion-MNIST cỡ $96 \times 96$ và so sánh độ chính xác kiểm định. Kết quả thu được nói lên điều gì về việc phối hợp nhiều kích thước hạt nhân trong cùng một khối?

<!--en:432ec46c-->
[Thảo luận](https://d2l.discourse.group/t/77)

<!--en:0d4deb7f-->
[Thảo luận](https://d2l.discourse.group/t/78)

<!--en:f7aec69c-->
[Thảo luận](https://d2l.discourse.group/t/277)

<!--en:fbf2271e-->
[Thảo luận](https://d2l.discourse.group/t/18002)

<!--en:a4f10707-->
Khối, cổ chai và nhánh song song: VGG, NiN, GoogLeNet<br>**khối $3\times 3$ lặp lại · trộn kênh $1\times 1$ · gộp trung bình toàn cục · khối Inception đa nhánh**

<!--en:bd6fc5c8-->
::: {.slide title="Hai khiếm khuyết cấu trúc trong thiết kế từng tầng của AlexNet"}

<!--en:b8c6532e-->
[Động lực và nút thắt thiết kế]{.kicker}

<!--en:5399ca25-->
- **Danh sách tầng chắp vá:** Chọn hạt nhân cỡ $11 \times 11$, $5 \times 5$ rồi $3 \times 3$ rời rạc từng tầng không tạo ra khuôn mẫu hệ thống nào để mở rộng lên mạng trên 20 tầng.

<!--en:1829027e-->
- **Đầu kết nối đầy đủ 43M tham số:** Giữ 92% trọng số của AlexNet nhưng chỉ thực hiện 5% số phép MAC.

<!--en:0d7a223e-->
- **Ba lời giải:** **VGG** (khối $3 \times 3$), **NiN** (tích chập $1 \times 1$ + gộp trung bình toàn cục) và **GoogLeNet** (cổ chai $1 \times 1$ đa nhánh trong bố cục gốc–thân–đầu).

<!--en:58f86fd8-->
::: {.slide title="Vì sao nên xếp chồng tích chập hẹp 3×3 thay cho hạt nhân lớn?"}

<!--en:2a75b96a-->
[VGG: vùng tiếp nhận trên mỗi FLOP]{.kicker}

<!--en:19b10211-->
- **Cùng vùng tiếp nhận:** Hai tầng cỡ $3 \times 3$ bao phủ $5 \times 5$; ba tầng cỡ $3 \times 3$ bao phủ $7 \times 7$ ($r = 2k+1$).

<!--en:5394399f-->
- **Ít trọng số và MAC hơn:** Hai tầng $3 \times 3$ dùng $18c^2$ so với $25c^2$ (**ít hơn 28%**); ba tầng $3 \times 3$ dùng $27c^2$ so với $49c^2$ (**ít hơn 45%**).

<!--en:0eb07bd0-->
- **Phi tuyến giàu hơn:** Chèn được $k$ hàm kích hoạt ReLU thay vì chỉ 1.

<!--en:229acbd5-->
::: {.slide title="Lập trình khối VGG tái sử dụng được" except="tensorflow"}

<!--en:d80dad6b-->
[VGG: mã nguồn khối mô-đun]{.kicker}

<!--en:9808143d-->
Một khối VGG lặp lại `num_convs` phép tích chập có đệm cỡ $3\times 3$ ($p=1$, giữ nguyên chiều cao và chiều rộng), nối tiếp bởi gộp cực đại cỡ $2\times 2$ sải bước 2 giúp chia đôi kích thước không gian:

<!--en:59b4c445-->
::: {.slide title="Lập trình khối VGG tái sử dụng được" only="tensorflow"}

<!--en:d80dad6b-2-->
[VGG: mã nguồn khối mô-đun]{.kicker}

<!--en:1a7057c8-->
Một khối VGG lặp lại `num_convs` phép tích chập có đệm cỡ $3\times 3$ (`padding='same'`, giữ nguyên chiều cao và chiều rộng), nối tiếp bởi gộp cực đại cỡ $2\times 2$ sải bước 2 giúp chia đôi kích thước không gian:

<!--en:d51ddf7d-->
::: {.slide title="Cấu trúc mạng dưới dạng dữ liệu: họ mô hình VGG"}

<!--en:020c4f87-->
[VGG: kiến trúc tham số hóa]{.kicker}

<!--en:cbea8bf4-->
Vì mỗi khối VGG được xác định bởi bộ hai `(num_convs, out_channels)`, cả một họ kiến trúc được chỉ định gọn gàng bằng cách truyền danh sách `arch` vào cùng một lớp:

<!--en:3169cc16-->
- **Đặc tả VGG-11:** `arch = ((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))` (8 tầng tích chập + 3 tầng kết nối đầy đủ = 11 tầng).

<!--en:970c1bb9-->
- **Bất biến độ phân giải và độ rộng:** Năm tầng gộp sải bước 2 chia đôi dần $224$ $\to$ $112$ $\to$ $56$ $\to$ $28$ $\to$ $14$ $\to$ $7$ trong khi số kênh nhân đôi $64$ $\to$ $128$ $\to$ $256$ $\to$ $512$, giữ chi phí tính toán mỗi tầng $h w c^2$ xấp xỉ hằng số qua các giai đoạn.

<!--en:202e9168-->
- **VGG-16 và VGG-19:** Chỉ cần đổi `arch` sang các khối `(2, 2, 3, 3, 3)` hoặc `(2, 2, 4, 4, 4)` mà không phải sửa mã nguồn của lớp.

<!--en:8441c2d9-->
::: {.slide title="Kích thước VGG-11 và nút thắt đầu kết nối đầy đủ 103M tham số" layout="tall-output"}

<!--en:93979781-->
[VGG: sổ cái tài nguyên]{.kicker}

<!--en:d2880844-->
Kiểm tra VGG-11 trên đầu vào cỡ $224\times 224$ cho thấy việc mô-đun hóa phần thân tích chập vẫn để lại phần đầu phân loại phình to hơn cả AlexNet:

<!--en:b49e37da-->
- **Thân tích chập:** 8 tầng chỉ giữ $9.2\text{M}$ tham số (7%) nhưng thực thi tới $7.43\text{G}$ phép nhân-cộng (98% khối lượng tính toán – gấp $8\times$ AlexNet).

<!--en:73437086-->
- **Đầu kết nối đầy đủ sau trải phẳng:** Bản đồ cuối cỡ $512 \times 7 \times 7$ trải phẳng thành $25{,}088$ đặc trưng, làm ma trận kết nối đầy đủ đầu tiên có tới $25{,}088 \times 4096 = 102.8\text{M}$ trọng số ($119.6\text{M}$ tính trên cả ba tầng kết nối đầy đủ, tức **93% trong tổng số 128.8M tham số của VGG-11**).

<!--en:87522563-->
::: {.slide title="Huấn luyện VGG-11 một phần tư độ rộng trên Fashion-MNIST"}

<!--en:2483d5f2-->
[VGG: bằng chứng thực nghiệm]{.kicker}

<!--en:47015710-->
Thu hẹp số kênh đi bốn lần xuống `(16, 32, 64, 128, 128)` cắt giảm khối lượng tính toán còn $512\text{M}$ phép nhân-cộng (một nửa AlexNet) và huấn luyện ổn định ở tốc độ học đỉnh $\eta_0 = 0.1$:

<!--en:3ef4e79c-->
- **Độ chính xác so với tính toán:** VGG một phần tư độ rộng đạt độ chính xác kiểm định **$\approx 93\%$** sau 10 epoch – vượt AlexNet 2 điểm với một nửa phép tính (và đạt $91\text{--}92\%$ tại cùng mức $\eta_0 = 0.03$ của AlexNet).

<!--en:ff585b8a-->
- **Vấn đề ở phần đầu vẫn còn nguyên:** Thu nhỏ phần thân kéo trọng số tích chập xuống chỉ còn $0.6\text{M}$, nhưng đầu kết nối đầy đủ ($6272$ $\to$ $4096$ $\to$ $4096$ $\to$ $10$) vẫn ôm tới **$42.5\text{M}$ trên tổng $43.1\text{M}$ tham số (99%)**.

<!--en:ff1f6ff2-->
::: {.slide title="NiN: trộn kênh tại từng điểm ảnh bằng tích chập 1×1"}

<!--en:5f7fef73-->
[Network in Network (NiN)]{.kicker}

<!--en:c9b91b19-->
- **Mạng MLP dùng chung tại từng điểm ảnh:** Đặt hai phép tích chập cỡ $1 \times 1$ + ReLU trộn qua các kênh tại mọi tọa độ $(x, y)$ ngay sau mỗi phép tích chập không gian cỡ $k \times k$.

<!--en:a1d6cc2e-->
::: {.slide title="Gộp trung bình toàn cục xóa bỏ đầu mạng 43M tham số"}

<!--en:cdcf1228-->
[NiN: đầu phân loại không tham số]{.kicker}

<!--en:dd7c2fa2-->
Thay vì trải phẳng các bản đồ đặc trưng vào những tầng kết nối đầy đủ khổng lồ, NiN chiếu thẳng khối cuối sang $K$ kênh lớp rồi lấy trung bình không gian trên từng kênh:

<!--en:a30a4c7e-->
- **Tổng hợp không gian không tốn tham số:** Khối NiN cuối xuất ra một bản đồ đặc trưng cỡ $h \times w$ cho mỗi lớp ($K=10$), và *gộp trung bình toàn cục* tính trung bình cộng của từng bản đồ cỡ $5\times 5$ để thu trực tiếp $10$ logit lớp:
  $$z_k = \frac{1}{h w} \sum_{x=1}^h \sum_{y=1}^w X_{k, x, y}$$

<!--en:c3881a33-->
- **Tích hợp sẵn tính bất biến tịnh tiến:** Lấy trung bình qua mọi tọa độ $(x,y)$ giúp điểm số lớp không phụ thuộc vào vị trí xuất hiện của vật thể.

<!--en:a9d7a3bf-->
- **Giảm 14× số tham số:** Tổng tham số giảm từ $46.8\text{M}$ của AlexNet xuống chỉ còn **$3.4\text{M}$** ($798\text{M}$ MAC).

<!--en:05cae7ad-->
::: {.slide title="Cạm bẫy nghiêm trọng: đừng bao giờ đặt ReLU lên bản đồ logit cuối"}

<!--en:ae734a52-->
[NiN: cạm bẫy khi lập trình và huấn luyện]{.kicker}

<!--en:862014d0-->
Khi truyền `num_classes` vào `nin_block` cuối cùng, việc bỏ ReLU ngay sau phép tích chập cỡ $1\times 1$ cuối là điều kiện sống còn để mạng học được:

<!--en:e84c07b7-->
- **Chế độ hỏng chết lớp:** Nếu đặt ReLU sau tầng $1\times 1$ cuối, bất kỳ kênh lớp nào có toàn bộ các phần tử không gian cỡ $5\times 5$ rơi xuống giá trị âm sẽ bị kẹp cứng về $0$ ở mọi nơi, sinh ra logit $z_k = 0$ và gradient $\partial L / \partial W = 0$ đồng nhất – giết chết vĩnh viễn lớp đó.

<!--en:bd649a11-->
- **Huấn luyện NiN trên Fashion-MNIST:** Ở tốc độ học đỉnh $\eta_0 = 0.03$, NiN đạt độ chính xác kiểm định $\approx 89\%$ (mất mát huấn luyện $\approx 0.30$, hơi dưới khớp sau 10 epoch mà không quá khớp).

<!--en:d93000b9-->
::: {.slide title="Thí nghiệm cắt bỏ có kiểm soát: gộp trung bình toàn cục trên VGG"}

<!--en:b89d56ef-->
[Đối chiếu phần đầu: VGG so với PooledVGG]{.kicker}

<!--en:4895dc28-->
::: {.slide title="Thí nghiệm cắt bỏ có kiểm soát: gộp trung bình toàn cục trên VGG (tiếp)"}

<!--en:b89d56ef-2-->
[Đối chiếu phần đầu: VGG so với PooledVGG]{.kicker}

<!--en:69982f19-->
Huấn luyện `VGG` dùng đầu kết nối đầy đủ ở tốc độ đỉnh 0.03:

<!--en:c079cd65-->
::: {.slide title="Thí nghiệm cắt bỏ có kiểm soát: gộp trung bình toàn cục trên VGG (kết quả)"}

<!--en:b89d56ef-3-->
[Đối chiếu phần đầu: VGG so với PooledVGG]{.kicker}

<!--en:1953351b-->
Huấn luyện `PooledVGG` ở cùng tốc độ học, rồi in ra độ chính xác kiểm định cuối cùng của cả hai:

<!--en:8193bca6-->
::: {.slide title="GoogLeNet: các nhánh song song đa thang đo và cổ chai"}

<!--en:59573d68-->
[GoogLeNet và khối Inception]{.kicker}

<!--en:ef3a7052-->
Vật thể trong ảnh tự nhiên xuất hiện ở nhiều thang không gian rất khác nhau. Thay vì ép mỗi tầng chọn một kích thước hạt nhân duy nhất, *khối Inception* của GoogLeNet chạy song song bốn nhánh và nối các đầu ra dọc theo trục kênh:

<!--en:9026cd16-->
- **Bốn thang không gian song song:**
  1. Tích chập $1\times 1$ ($c_1$ kênh): đặc trưng kênh tại từng điểm ảnh.
  2. Giảm chiều $1\times 1$ $\to$ tích chập $3\times 3$ ($c_{2,1} \to c_{2,2}$ kênh).
  3. Giảm chiều $1\times 1$ $\to$ tích chập $5\times 5$ ($c_{3,1} \to c_{3,2}$ kênh).
  4. Gộp cực đại $3\times 3$ sải bước 1 $\to$ tích chập $1\times 1$ ($c_4$ kênh).

<!--en:87beead4-->
- **Cổ chai giảm chiều 1×1:** Ép số kênh đầu vào $c_{\textrm{i}}$ xuống không gian con trung gian hẹp trước khi đưa qua các bộ lọc $3\times 3$ và $5\times 5$ đắt đỏ.

<!--en:beedde80-->
::: {.slide title="Lập trình khối Inception bốn nhánh"}

<!--en:e93e07a5-->
[GoogLeNet: mã nguồn khối]{.kicker}

<!--en:39cf5573-->
Kiểu đệm "Same" giữ đầu ra của cả bốn nhánh có cùng kích thước không gian để nối kênh:

<!--en:2e7f69b8-->
::: {.slide title="Vì sao cổ chai 1×1 cắt giảm mười lần chi phí bộ lọc không gian"}

<!--en:28a40e4d-->
[GoogLeNet: số học tầng cổ chai]{.kicker}

<!--en:68a442e2-->
- **Nhánh $5 \times 5$ trực tiếp ($192 \to 32$):** Tốn $25 \cdot 192 \cdot 32 = 153{,}600$ trọng số ($120.4\textrm{M}$ MAC tại độ phân giải $28 \times 28$).

<!--en:5c6a6e7e-->
- **Có cổ chai $1 \times 1$ ($192 \to 16 \to 32$):** Chỉ tốn $3{,}072 + 12{,}800 = 15{,}872$ trọng số ($12.4\textrm{M}$ MAC) – **giảm $9.7\times$** cả số tham số lẫn khối lượng tính toán.

<!--en:174728c3-->
::: {.slide title="Bản thiết kế vĩ mô gốc–thân–đầu"}

<!--en:d2d1987e-->
[GoogLeNet: kiến trúc vĩ mô]{.kicker}

<!--en:764dd9cd-->
GoogLeNet định hình khuôn mẫu vĩ mô ba phần mà ResNet, MobileNet, ConvNeXt và RegNet đều kế thừa:

<!--en:4f9ebdce-->
- **Phần gốc giảm mẫu nhanh:** Gồm tích chập $7\times 7$ sải bước 2, gộp cực đại sải bước 2, tích chập $1\times 1$, tích chập $3\times 3$ và gộp cực đại sải bước 2 lần hai, thu nhỏ độ phân giải không gian $8\times$ đồng thời mở rộng lên 192 kênh.

<!--en:b3ed955f-->
- **Phần thân Inception ba giai đoạn:** Xếp chồng 2, 5 và 2 khối Inception ngăn cách bởi gộp cực đại sải bước 2 ($192$ $\to$ $480$ $\to$ $832$ $\to$ $1024$ kênh qua tổng cộng 22 tầng có trọng số).

<!--en:8bdd7497-->
- **Phần đầu gộp trung bình toàn cục:** Lấy trung bình $1024$ kênh cuối thành vector 1024 chiều đưa vào một tầng tuyến tính $1024 \to 10$.

<!--en:3ae062cf-->
::: {.slide title="Huấn luyện GoogLeNet và đối chiếu cả năm kiến trúc"}

<!--en:343fa0a9-->
[So sánh thực nghiệm]{.kicker}

<!--en:ca5a43d2-->
Huấn luyện trên Fashion-MNIST cỡ $96\times 96$ ở $\eta_0 = 0.03$, GoogLeNet bắt kịp độ chính xác kiểm định 91% của AlexNet với số tham số ít hơn $8\times$ ($6.0\text{M}$ so với $46.8\text{M}$):

<!--en:bb820883-->
| Mô hình | Đầu vào | Tham số | MAC | Đỉnh $\eta_0$ | Độ chính xác kiểm định |

<!--en:f35a92ba-->
| LeNet (30 ep) | $28^2$ | 0.06M | 0.4M | 2.0 | 88–90% |

<!--en:9ddbff60-->
| AlexNet | $224^2$ | 46.8M | 938M | 0.03 | 91% |

<!--en:ac4046db-->
| VGG một phần tư | $224^2$ | 43.1M | 512M | 0.1 / 0.03 | 93% / 91–92% |

<!--en:cda69361-->
| PooledVGG | $224^2$ | 0.6M | 470M | 0.03 | 89–90% |

<!--en:248691f0-->
| NiN | $224^2$ | 3.4M | 798M | 0.03 | 89% |

<!--en:a66d24a1-->
| GoogLeNet | $96^2$ | 6.0M | 276M | 0.03 | 91% |

<!--en:df4bc07a-->
::: {.slide title="Kiểm tra khái niệm: thiết kế khối và số học tầng cổ chai"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:4b021d66-->
Hãy kiểm tra mức độ hiểu của bạn về khối, tầng cổ chai và đầu mạng dùng phép gộp:

<!--en:fb2aa204-->
1. **Xếp chồng $3\times 3$ so với $7\times 7$:** Một giai đoạn vận hành ở $c = 256$ kênh. Xếp chồng ba phép tích chập cỡ $3\times 3$ cần bao nhiêu tham số so với một phép tích chập cỡ $7\times 7$ duy nhất (bỏ qua hệ số điều chỉnh), và vùng tiếp nhận của cả hai là bao nhiêu?

<!--en:b826971a-->
2. **Cổ chai $3\times 3$ trong Inception:** Ở khối Inception đầu tiên của GoogLeNet ($c_{\textrm{i}} = 192$), nhánh 2 giảm kênh $192 \to 96$ bằng tích chập cỡ $1\times 1$ trước khi đưa qua tích chập cỡ $3\times 3$ xuất ra $128$ kênh. Bước giảm chiều $1\times 1$ thu nhỏ số lượng trọng số của nhánh đi bao nhiêu lần so với tích chập trực tiếp cỡ $3\times 3$ từ $192 \to 128$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:fe0bdd62-->
1. Cả hai đều bao phủ **vùng tiếp nhận cỡ $7\times 7$**. Ba tầng cỡ $3\times 3$ dùng $3 \cdot 9 \cdot 256^2 = 1{,}769{,}472$ trọng số so với $49 \cdot 256^2 = 3{,}211{,}264$ của một tầng cỡ $7\times 7$ – tiết kiệm $1.44\text{M}$ trọng số ($45\%$) đồng thời thêm được hai hàm phi tuyến ReLU.

<!--en:51ab2409-->
2. Tích chập $3\times 3$ trực tiếp: $9 \cdot 192 \cdot 128 = 221{,}184$ trọng số. Khi có cổ chai $1\times 1$: $192 \cdot 96 + 9 \cdot 96 \cdot 128 = 18{,}432 + 110{,}592 = 129{,}024$ trọng số (**giảm $1.71\times$**).

<!--en:1c83799f-->
::: {.slide title="Tóm tắt: các ý chính từ VGG, NiN và GoogLeNet"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:6f02fc7f-->
- **VGG (khối $3 \times 3$):** Tham số hóa cấu trúc mạng qua danh sách bộ hai `(num_convs, c)` theo từng giai đoạn.

<!--en:7ca3dde1-->
- **NiN ($1 \times 1$ + GAP):** Trộn kênh tại từng điểm ảnh và xóa bỏ $>90\%$ trọng số nhờ thay đầu kết nối đầy đủ bằng gộp trung bình toàn cục.

<!--en:a3997cb8-->
- **GoogLeNet (gốc–thân–đầu):** Các nhánh Inception đa thang đo kèm cổ chai $1 \times 1$ đặt trong bố cục khung xương sống 3 phần phổ quát.
