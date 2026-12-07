<!--en:ef761b00-->
# Mạng nơ-ron tích chập

<!--en:029944cc-->
Mọi bộ phân loại ảnh chúng ta xây dựng cho đến nay đều bỏ qua hình học không gian của bức ảnh khi trải phẳng lưới điểm ảnh hai chiều thành vector một chiều. Mô hình MLP trong :numref:`chap_perceptrons` đối xử với bức ảnh Fashion-MNIST kích thước $28 \times 28$ như một danh sách không thứ tự gồm 784 con số: nếu áp dụng cùng một phép hoán vị ngẫu nhiên cố định lên các điểm ảnh của mọi bức ảnh rồi huấn luyện lại, MLP vẫn đạt chính xác cùng mức độ chính xác – mặc dù những bức ảnh bị xáo trộn trông chẳng khác nào nhiễu tivi trắng xóa trước mắt con người. Con người nhận ra một chiếc giày thể thao nhờ đường viền và kết cấu bề mặt, vốn là những mẫu hình tạo bởi các điểm ảnh *lân cận*, và một đường viền mang cùng một ý nghĩa dù xuất hiện ở bất kỳ đâu trong khung hình.

<!--en:9838d1c2-->
Khoa học thần kinh đã sớm gợi mở manh mối. Trong các thí nghiệm kinh điển trên mèo và khỉ, Hubel và Wiesel phát hiện ra rằng các nơ-ron ở vùng vỏ não thị giác sơ cấp phản ứng với các biên và vạch có hướng nằm trong những mảnh khu trú của trường nhìn – chính là *vùng tiếp nhận* của từng nơ-ron :cite:`Hubel.Wiesel.1959,Hubel.Wiesel.1962,Hubel.Wiesel.1968`. Sau đó, :citet:`Field.1987` đã mô hình hóa các đáp ứng này trên ảnh tự nhiên bằng một ngân hàng nhỏ các bộ lọc cục bộ quét qua mọi vị trí trên ảnh (:numref:`field_visual`).

<!--en:fb4f9a8d-->
![Sáu bộ lọc vùng tiếp nhận và đáp ứng của chúng trên một bức ảnh tự nhiên, phỏng theo :citet:`Field.1987`. Phần bên trái hiển thị các bộ lọc, phần ở giữa là ảnh đầu vào và phần bên phải là các đáp ứng sau lọc được lấy mẫu ở khoảng cách tỷ lệ thuận với kích thước từng bộ lọc. Các bộ lọc khác nhau phản ứng với các mẫu biên cục bộ khác nhau.](../img/field-visual.png)

<!--en:b6ce82d4-->
Lấy cảm hứng từ những phát hiện này, mạng Neocognitron của Fukushima :cite:`Fukushima.1980` đã tổ chức các bộ phát hiện cục bộ thành những tầng phân cấp lặp lại trên toàn không gian, rồi LeCun cùng các cộng sự chỉ ra cách huấn luyện đầu-cuối các kiến trúc như vậy bằng lan truyền ngược để nhận dạng mã bưu chính viết tay :cite:`LeCun.Boser.Denker.ea.1989,LeCun.Jackel.Bottou.ea.1995`. Các tầng sâu hơn của những mạng thị giác đã huấn luyện thậm chí còn bộc lộ sự tương đồng biểu diễn với các bậc cao hơn trên đường dẫn thị giác của linh trưởng :cite:`Kuzovkin.Vicente.Petton.ea.2018`, dù sinh học đóng vai trò nguồn cảm hứng kiến trúc hơn là bản thiết kế chi tiết cho tính toán trên chip bán dẫn.

<!--en:65cf35a0-->
Ở trung tâm của các kiến trúc này là *tầng tích chập* (convolutional layer), trượt một hạt nhân trọng số nhỏ dùng chung qua mọi lân cận của bức ảnh. Mỗi đơn vị đầu ra chỉ phụ thuộc vào các điểm ảnh gần kề, và dịch chuyển đầu vào đơn thuần làm dịch chuyển đầu ra tương ứng, nhờ đó đưa thẳng tính cục bộ và tính đẳng biến tịnh tiến vào mạng đồng thời cắt giảm số lượng tham số đi nhiều bậc độ lớn. Những *mạng nơ-ron tích chập* (convolutional neural network, CNN) này đã tạo nên bước ngoặt lịch sử trên ImageNet :cite:`Deng.Dong.Socher.ea.2009,Krizhevsky.Sutskever.Hinton.2012` và tiếp tục là nền tảng trụ cột của thị giác máy tính song hành cùng Vision Transformer (:numref:`chap_transformers`).

<!--en:d976ee85-->
Chương này suy dẫn và xây dựng CNN từ những nguyên lý đầu tiên qua ba bước. Ta bắt đầu bằng việc chứng minh rằng áp đặt tính cục bộ và tính đẳng biến tịnh tiến lên một tầng kết nối đầy đủ sẽ để lại phép tích chập làm lựa chọn tuyến tính duy nhất (:numref:`sec_why-conv`), sau đó lập trình tương quan chéo hai chiều, học hạt nhân phát hiện biên bằng hạ gradient, viết lại tích chập thành phép nhân ma trận (*im2col*) và khảo sát cách xếp chồng các tầng mở rộng vùng tiếp nhận (:numref:`sec_conv_layer`). Tiếp theo, ta kiểm soát độ phân giải không gian, tầm nhìn và dung lượng đặc trưng thông qua đệm, sải bước và độ giãn (:numref:`sec_padding`), ngân hàng bộ lọc đa kênh cùng khối cổ chai $1 \times 1$ (:numref:`sec_channels`), và phép gộp cục bộ lẫn toàn cục (:numref:`sec_pooling`). Cuối cùng, ta lắp ráp các mảnh ghép đó thành mạng LeNet (:numref:`sec_lenet`), so sánh với MLP trên Fashion-MNIST, kiểm tra các bộ lọc học được ở tầng đầu tiên và huấn luyện lại LeNet trên ảnh xáo trộn điểm ảnh (vốn theo tính đối xứng không làm thay đổi độ chính xác của MLP) nhằm cô lập đóng góp của thiên kiến quy nạp không gian. Các kiến trúc tích chập sâu hiện đại sẽ nối tiếp trong :numref:`chap_modern_cnn`.

<!--en:5dd576ec-->
## Tài liệu và đọc thêm {.unnumbered}

<!--en:a64691d2-->
Các tài liệu dưới đây đồng hành cùng các mục trong chương này; mỗi tài liệu đều ghi rõ mục tương ứng. Tất cả đều truy cập miễn phí trực tuyến trừ nơi có ghi chú riêng.

<!--en:f3e47eb0-->
**Sách**

<!--en:e68aa4cd-->
- [Deep Learning (Goodfellow, Bengio & Courville)](https://www.deeplearningbook.org/): bản HTML miễn phí; Chương 9 trình bày chi tiết về tương tác thưa, chia sẻ tham số và tính đẳng biến (:numref:`sec_why-conv`, :numref:`sec_pooling`).

<!--en:e398d41c-->
- [Understanding Deep Learning (Simon J. D. Prince)](https://udlbook.github.io/udlbook/): bản PDF miễn phí; Chương 10 trình bày tích chập, sải bước, độ giãn và vùng tiếp nhận với hình minh họa hình học trực quan (:numref:`sec_conv_layer`, :numref:`sec_padding`).

<!--en:2ca5481e-->
- [Neural Networks and Deep Learning (Michael Nielsen)](http://neuralnetworksanddeeplearning.com/chap6.html): bản trực tuyến miễn phí; Chương 6 giới thiệu tầng tích chập, chia sẻ trọng số và phép gộp từ những nguyên lý đầu tiên (:numref:`sec_conv_layer`, :numref:`sec_pooling`).

<!--en:51311a3d-->
**Khóa học và bài giảng video**

<!--en:3911fa8a-->
- [Stanford CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/convolutional-networks/): bài giảng miễn phí; học phần "Convolutional Networks" (số học tầng, đếm tham số, khuôn mẫu xếp tầng) là tài liệu đồng hành trực tuyến rất phổ biến cho chương này (:numref:`sec_padding`, :numref:`sec_channels`).

<!--en:ffafa570-->
- [Michigan EECS 498-007: Deep Learning for Computer Vision (Justin Johnson)](https://web.eecs.umich.edu/~justincj/teaching/eecs498/): chuỗi video bài giảng miễn phí đi qua số học tích chập và phép gộp ở đúng nhịp độ của chương này (:numref:`sec_conv_layer`, :numref:`sec_pooling`).

<!--en:b24c3731-->
**Hướng dẫn, bài viết và công cụ tương tác**

<!--en:40460908-->
- [A guide to convolution arithmetic for deep learning (Dumoulin & Visin, 2016)](https://arxiv.org/abs/1603.07285): miễn phí, kèm [ảnh động minh họa](https://github.com/vdumoulin/conv_arithmetic); tài liệu tham chiếu trực quan cho đệm, sải bước, độ giãn và tích chập chuyển vị (:numref:`sec_padding`).

<!--en:058c280d-->
- [CNN Explainer (Wang et al., Polo Club)](https://poloclub.github.io/cnn-explainer/): mạng tích chập tương tác ngay trên trình duyệt để quan sát giá trị kích hoạt, hạt nhân và vùng tiếp nhận (:numref:`sec_channels`, :numref:`sec_lenet`).

<!--en:a492243e-->
- [Computing Receptive Fields of Convolutional Neural Networks (Araujo, Norris & Sim, 2019, *Distill*)](https://distill.pub/2019/computing-receptive-fields/): suy dẫn công thức đóng cho số học vùng tiếp nhận được giới thiệu trong :numref:`sec_conv_layer`, bao gồm cả trường hợp có sải bước và đa nhánh.

<!--en:6e881d9e-->
- [Conv Nets: A Modular Perspective (Chris Olah)](https://colah.github.io/posts/2014-07-Conv-Nets-Modular/): bài viết kinh điển ngắn gọn xây dựng trực giác về tích chập như sự chia sẻ trọng số có cấu trúc (:numref:`sec_why-conv`).

<!--en:f65c5934-->
- [Image Kernels Explained Visually (Victor Powell)](https://setosa.io/ev/image-kernels/): công cụ tương tác cho phép trượt các hạt nhân thiết kế thủ công trên ảnh, bổ trợ cho :numref:`sec_conv_layer`.

<!--en:0c736337-->
- [Feature Visualization (Olah, Mordvintsev & Schubert, 2017, *Distill*)](https://distill.pub/2017/feature-visualization/): khám phá trực quan những mẫu hình mà các đơn vị trong mạng tích chập phản ứng mạnh, đồng hành cùng :numref:`sec_lenet`.

<!--en:d63f4e40-->
**Các bài báo nền tảng**

<!--en:d85d5677-->
- [Gradient-Based Learning Applied to Document Recognition (LeCun, Bottou, Bengio & Haffner, 1998, *Proc. IEEE*)](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf): bản PDF miễn phí; bài báo LeNet-5 đặt nền móng cho :numref:`sec_lenet`.

<!--en:d46d3469-->
- [Backpropagation Applied to Handwritten Zip Code Recognition (LeCun et al., 1989, *Neural Computation*)](https://doi.org/10.1162/neco.1989.1.4.541): mạng tích chập đầu tiên được huấn luyện đầu-cuối bằng lan truyền ngược (thu phí truy cập) (:numref:`sec_lenet`).

<!--en:9410a7b8-->
- [Neocognitron (Fukushima, 1980, *Biological Cybernetics*)](https://doi.org/10.1007/BF00344251): tiền thân trước thời lan truyền ngược của cấu trúc xen kẽ các giai đoạn tích chập và gộp (thu phí truy cập) (:numref:`sec_pooling`).

<!--en:fe39f3f3-->
- [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex (Hubel & Wiesel, 1962, *J. Physiology*)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1359523/): miễn phí (PMC); cội rễ sinh học của vùng tiếp nhận cục bộ và phát hiện đặc trưng phân cấp (:numref:`sec_why-conv`).

<!--en:49541e54-->
Mạng nơ-ron tích chập: các tầng thị giác tôn trọng hình học<br>**tính cục bộ · tính đẳng biến tịnh tiến · tương quan chéo · đệm · đa kênh · phép gộp · LeNet**

<!--en:67402ace-->
::: {.slide title="Trải phẳng ảnh phá hủy hình học không gian"}

<!--en:ae166c83-->
[Động lực và thiên kiến quy nạp]{.kicker}

<!--en:d1c67e2f-->
- **Mù hoán vị:** Xáo trộn toàn bộ 784 điểm ảnh của Fashion-MNIST bằng một phép hoán vị cố định không làm thay đổi độ chính xác của MLP ($\approx 87\%$).

<!--en:874a0bc3-->
- **Bùng nổ tham số ở quy mô lớn:** Một tầng kết nối đầy đủ cho ảnh RGB 1 megapixel cần $(3 \times 10^6)^2 = 9 \times 10^{12}$ trọng số (**36 TB** ở định dạng `float32`).

<!--en:bdbc2d1f-->
- **Tiên nghiệm hình học:** Áp đặt **tính cục bộ** và **tính đẳng biến tịnh tiến** thu gọn hàng nghìn tỷ trọng số thành một hạt nhân dùng chung chỉ vài trăm tham số.

<!--en:c2ffd101-->
::: {.slide title="Vùng tiếp nhận trong thị giác sinh học và trên chip bán dẫn"}

<!--en:3ae29bb0-->
[Từ vỏ não thị giác đến mạng tích chập]{.kicker}

<!--en:49025cdd-->
Hubel và Wiesel phát hiện rằng các nơ-ron vỏ não thị giác sơ cấp phản ứng với các biên có hướng trong những *vùng tiếp nhận* khu trú, khơi nguồn cho các ngân hàng bộ lọc phân cấp quét trên toàn không gian:

<!--en:02cc4043-->
- **Ngân hàng bộ lọc cục bộ (trái $\to$ phải):** Sáu bộ lọc biên có hướng chập với ảnh tự nhiên sinh ra các bản đồ kích hoạt thưa làm nổi bật đường viền cục bộ ở nhiều hướng và tỷ lệ khác nhau.

<!--en:1169bf6b-->
- **Học đầu-cuối:** Thay vì chế tác thủ công ngân hàng bộ lọc, mạng nơ-ron tích chập (CNN) học đồng thời trọng số hạt nhân qua tất cả các tầng bằng lan truyền ngược.

<!--en:39d2dfa9-->
::: {.slide title="Lộ trình toán học và kiến trúc của §{num:chap_cnn}"}

<!--en:00be04d1-->
[Cấu trúc toàn chương]{.kicker}

<!--en:6e6c72e3-->
- **§§{sec_why-conv}–§{num:sec_conv_layer} (Đối xứng và tầng tích chập):** Tính đẳng biến tịnh tiến và tính cục bộ dẫn tới phép tương quan chéo 2D $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$, thực thi qua GEMM `im2col`.

<!--en:e2d5e914-->
- **§§{sec_padding}–§{num:sec_channels} (Hình học và đa kênh):** Đệm $p$, sải bước $s$, độ giãn $d$, ngân hàng bộ lọc 4D cỡ $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$ và cổ chai $1 \times 1$.

<!--en:67976edf-->
- **§§{sec_pooling}–§{num:sec_lenet} (Phép gộp và LeNet):** Gộp không tham số và kiểm chứng đầu-cuối LeNet so với MLP.

<!--en:d8bc79ea-->
::: {.slide title="Mốc định lượng cụ thể xuyên suốt §{num:chap_cnn}"}

<!--en:418d9f93-->
[Các điểm neo định lượng]{.kicker}

<!--en:f9c20798-->
- **Trọng số độc lập độ phân giải:** Khối gốc $3 \times 3$ chuyển từ RGB sang 64 kênh chỉ dùng $1{,}792$ tham số ở mọi độ phân giải ảnh; cổ chai $1 \times 1$ giảm $8.5\times$ chi phí các tầng $3 \times 3$ sâu.

<!--en:f4667bb8-->
- **Tầm bao phủ hình học và sức chịu dịch chuyển:** Sải bước $(2,2,1)$ hoặc độ giãn $(1,2,4)$ tăng gấp đôi tầm nhìn 3 tầng từ $r=7$ lên $r=15$; gộp $2 \times 2$ hấp thụ $50\%$ các dịch chuyển 1 điểm ảnh.

<!--en:e3569e2a-->
- **Phân bổ tài nguyên trong LeNet:** Các tầng tích chập chỉ giữ $4.2\%$ trọng số nhưng thực hiện tới $85.9\%$ số MAC.

<!--en:2caa5954-->
::: {.slide title="Kiểm tra khái niệm và chiến lược học chương này"}

<!--en:6a3f295c-->
[Kiểm tra và tổng hợp]{.kicker}

<!--en:3ed99e5d-->
- **1. Nhân đôi độ phân giải ($224^2 \to 448^2$):** Số tham số, số MAC và RAM kích hoạt thay đổi thế nào khi chiều cao và chiều rộng tăng gấp đôi?

<!--en:81f49b72-->
- **2. Phép thử thiên kiến quy nạp:** Vì sao CNN thắng MLP trên ảnh tự nhiên nhưng lại đánh mất lợi thế đó dưới một phép hoán vị điểm ảnh ngẫu nhiên cố định?

<!--en:e6db9f74-->
- **Đáp án:** Số tham số giữ mức **$1\times$** (cố định theo $c_\textrm{o}, c_\textrm{i}, k$), trong khi số MAC và kích hoạt tăng **$4\times$** theo diện tích $H \times W$. Việc xáo trộn điểm ảnh phá hủy tính cục bộ 2D.
