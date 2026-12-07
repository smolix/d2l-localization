<!--en:daab1405-->
# Perceptron đa tầng

<!--en:e2e253a5-->
Trong chương này, chúng ta giới thiệu những mạng nơ-ron *sâu* đầu tiên của bạn. Ở :numref:`chap_classification`, hồi quy softmax gán một trọng số cố định cho từng điểm ảnh trong 784 điểm ảnh của bức ảnh trang phục Fashion-MNIST rồi cộng dồn bằng chứng lại, nên mỗi điểm ảnh đều bỏ cùng một lá phiếu cho một lớp bất kể vùng xung quanh nó là gì. Thế nhưng một điểm ảnh sáng có thể thuộc về tay áo, quai túi xách hay cổ áo, và chỉ những điểm lân cận mới phân định được điều đó. Ngay cả trên bốn điểm nhị phân, không một tầng tuyến tính đơn lẻ nào tính nổi phép hoặc loại trừ (XOR) của hai bit, chính là hạn chế mà Marvin Minsky và Seymour Papert đã chỉ rõ vào năm 1969 đối với mô hình *perceptron* một tầng của Frank Rosenblatt.

<!--en:92bec8c6-->
*Perceptron đa tầng* (MLP) vượt qua rào cản tuyến tính này bằng cách xếp chồng một hoặc nhiều *tầng ẩn* kết nối đầy đủ (mỗi tầng ghép một phép biến đổi affine với một hàm kích hoạt phi tuyến) phía trước tầng đầu ra, rồi huấn luyện đồng thời mọi tầng thông qua *lan truyền ngược* :cite:`Rumelhart.Hinton.Williams.ea.1988`. Ta mở đầu bằng cách chỉ ra vì sao các mô hình tuyến tính thất bại trước những tương tác đặc trưng như XOR, cách các tầng ẩn gấp không gian đầu vào thành số lượng miền tuyến tính tăng theo hàm mũ cùng độ sâu, và hành vi vi phân của các hàm kích hoạt phổ biến (ReLU, GELU, sigmoid và $\tanh$) (:numref:`sec_mlp`). Lập trình một mạng MLP dùng ReLU 256 đơn vị từ đầu cũng như theo cách súc tích trên Fashion-MNIST (:numref:`sec_mlp-implementation`) giúp loại bỏ khoảng một phần năm số lỗi phân loại của hồi quy softmax (độ chính xác $\sim 87\%$ so với $\sim 84\%$) với thời gian chạy mỗi epoch trên GPU gần như không đổi, thay thế các khuôn mẫu nguyên bộ trang phục nhòe mờ bằng những bộ dò tương phản cục bộ.

<!--en:774825a8-->
Bổ sung các tầng ẩn đồng thời đặt ra ba câu hỏi nền tảng của học sâu cho các mục còn lại của chương. Thứ nhất, :numref:`sec_backprop` suy dẫn ba quy tắc giải tích ma trận của vi phân chế độ ngược qua mạng MLP, đối chiếu chúng với vi phân tự động tới sát độ chính xác máy và hạch toán ngân sách bộ nhớ kích hoạt cùng số phép toán FLOP của quá trình huấn luyện. Thứ hai, :numref:`sec_numerical_stability` theo dõi phương sai tín hiệu và phương sai gradient qua $K$ tầng, suy dẫn khởi tạo *Xavier* và *He* nhằm ngăn chặn tiêu biến và bùng nổ gradient trong mạng MLP 10 tầng, đồng thời chỉ ra vì sao cần trọng số ngẫu nhiên để phá vỡ tính đối xứng giữa các đơn vị ẩn. Thứ ba, :numref:`sec_generalization_deep` và :numref:`sec_dropout` khảo sát vì sao các mạng dư tham số mạnh vẫn khái quát hóa tốt: bao gồm ghi nhớ nhãn ngẫu nhiên, hiện tượng hạ kép, thiên kiến ẩn của hạ gradient, dừng sớm và điều chuẩn bằng nhiễu nhân tính qua *dropout*, trước khi :numref:`sec_kaggle_house` đưa toàn bộ bộ công cụ vào vận hành trên bài toán kiểm chuẩn hồi quy giá nhà Ames Housing trên Kaggle.

<!--en:c34a1e9b-->
Perceptron đa tầng: phá vỡ rào cản tuyến tính<br>
**tầng ẩn · lan truyền ngược · khởi tạo bảo toàn phương sai · khái quát hóa · dropout · Kaggle**

<!--en:74015760-->
::: {.slide title="Vì sao bộ phân loại tuyến tính chạm trần trên các tác vụ thực tế"}

<!--en:acc8203e-->
[Bài toán trọng tâm]{.kicker}

<!--en:ef9c3705-->
- **Không nắm bắt được tương tác đặc trưng (XOR):** Đảo bit đầu vào $x_1$ trong phép hoặc loại trừ sẽ đảo ngược đầu ra tùy thuộc vào $x_2$; không một siêu phẳng đơn lẻ nào tách được cả bốn đỉnh của $\{0, 1\}^2$.

<!--en:32fb9b82-->
- **Trọng số điểm ảnh mù ngữ cảnh:** Trên Fashion-MNIST, một điểm ảnh sáng đóng góp đúng cùng một lá phiếu cho một lớp dù vùng lân cận của nó tạo thành cổ áo, tay áo hay quai túi xách, kìm độ chính xác tuyến tính ở mức $\sim 84\%$.

<!--en:ef3358bf-->
- **Lời giải của học sâu:** Chèn thêm các tầng ẩn $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$ học các tổ hợp đặc trưng phi tuyến đồng thời với bộ phân loại đầu ra (độ chính xác $\sim 87\%$).

<!--en:c494cd83-->
::: {.slide title="Ba thách thức căn bản của mạng sâu"}

<!--en:d70cdc74-->
[Những vấn đề nảy sinh từ chiều sâu]{.kicker}

<!--en:7a9116a5-->
1. **Tính toán gradient hiệu quả:** Sai phân hữu hạn sẽ đòi hỏi $203{,}530$ lượt lan truyền xuôi mỗi bước; *lan truyền ngược* tính đủ mọi gradient chỉ trong một lượt quét ngược nhờ lưu tạm các giá trị kích hoạt xuôi trong RAM của GPU.

<!--en:12095650-->
2. **Ổn định số học dọc theo chiều sâu:** Qua $K$ tầng, tín hiệu và gradient đi qua tích của $K$ ma trận trọng số và độ dốc, đòi hỏi khởi tạo *Xavier* và *He* bảo toàn phương sai.

<!--en:e95fbf07-->
3. **Khái quát hóa vượt ngưỡng nội suy:** Mạng MLP dư tham số có thể học thuộc nhiễu ngẫu nhiên nhưng vẫn khái quát hóa tốt trên dữ liệu thực nhờ thiên kiến ẩn của SGD, dừng sớm và *dropout*.

<!--en:4b951351-->
::: {.slide title="Bài toán kiểm chuẩn xuyên suốt: Fashion-MNIST qua toàn chương"}

<!--en:1e178678-->
[Ví dụ xuyên suốt]{.kicker}

<!--en:22a276e5-->
- **Đường cơ sở softmax ($784 \to 10$):** $7{,}850$ tham số ($0.8\textrm{ MB}$ kích hoạt tại $n = 256$) bão hòa quanh mức độ chính xác kiểm định $\sim 84\%$.

<!--en:2167195f-->
- **Các mạng MLP dùng ReLU có 1 và 2 tầng ẩn:** Mở rộng lên $203{,}530$–$269{,}322$ tham số và chạm độ chính xác $\sim 87\%$ với thời gian thực mỗi epoch trên GPU gần như y hệt.

<!--en:9c6db4fd-->
- **Kiểm thử độ sâu 10 tầng ($795{,}658$ tham số):** Đóng băng ở mức đoán ngẫu nhiên $10\%$ dưới khởi tạo $\mathcal{N}(0, 0.01^2)$, nhưng huấn luyện trơn tru lên $85\text{--}87\%$ dưới khởi tạo He ($\tau = \sqrt{2/n_{\textrm{in}}}$).

<!--en:4c503820-->
::: {.slide title="Lộ trình kiến trúc và toán học của chương"}

<!--en:99e0030a-->
[Lộ trình chương]{.kicker}

<!--en:390bf35c-->
- **Biểu diễn và đặc trưng:** Các hàm kích hoạt phi tuyến ngăn sự suy biến tuyến tính, gấp không gian thành $2^m$ mảnh theo chiều sâu và học các khuôn mẫu tương phản thay cho mẫu nguyên bộ trang phục.

<!--en:f5cb7a9d-->
- **Tối ưu hóa và tính ổn định:** Ba quy tắc VJP cục bộ ($\mathbf{X}^\top\mathbf{G}$, $\mathbf{G}\mathbf{W}^\top$, $\odot\,\phi'$) chạy trong $\sim 2\times$ FLOP lượt xuôi; đặt $h\tau^2\mathbb{E}[\phi'(z)^2] = 1$ ngăn các tích bị tiêu biến hoặc bùng nổ.

<!--en:f146a231-->
- **Khái quát hóa và học máy dữ liệu bảng:** Hiện tượng hạ kép, thiên kiến ẩn chuẩn cực tiểu, dropout nghịch đảo $h' = \xi h / (1 - p)$ và kiểm định chéo Kaggle 5 khối không rò rỉ dữ liệu.

<!--en:380a87fc-->
::: {.slide title="Kiểm tra khái niệm và hướng dẫn học tập cho chương"}

<!--en:6a3f295c-->
[Kiểm tra và tổng hợp]{.kicker}

<!--en:c04d3292-->
Trước khi đi sâu vào mục đầu tiên, hãy thử kiểm tra trực giác qua hai câu hỏi nền tảng kết nối các mục sắp tới:

<!--en:0d9160f3-->
1. **Suy biến tuyến tính:** Nếu ta xếp chồng 10 tầng kết nối đầy đủ có độ rộng $256$ mà không đặt hàm kích hoạt ($\phi(z) = z$), liệu mạng thu được có sức biểu diễn mạnh hơn một tầng tuyến tính đơn lẻ cỡ $784 \times 10$ hay không?

<!--en:c3236889-->
2. **Bộ nhớ so với tham số:** Khi huấn luyện một mạng sâu trên các minibatch cỡ $n = 256$, vì sao bộ nhớ kích hoạt dễ dàng vượt quá bộ nhớ tham số ngay cả khi mọi tầng ẩn đều hẹp hơn đầu vào?

<!--en:557b98b6-->
**Đáp án:**

<!--en:c9289f5b-->
1. **Không:** Biểu thức $(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}\cdots\mathbf{W}^{(10)}$ nhân gộp lại chỉ còn một ma trận duy nhất $\mathbf{X}\mathbf{W}$ có hạng tối đa $256$ (và tối đa $10$ tại đầu ra). Hàm kích hoạt phi tuyến là yếu tố bắt buộc để ngăn sự sụp đổ đại số này.

<!--en:58804622-->
2. **Mở rộng theo kích thước batch:** Một ma trận trọng số $\mathbf{W}^{(k)} \in \mathbb{R}^{h \times h}$ lưu $h^2$ số thực không phụ thuộc kích thước batch, trong khi giá trị kích hoạt xuôi lưu tạm $\mathbf{H}^{(k)} \in \mathbb{R}^{n \times h}$ tốn $nh$ số thực ở mỗi tầng, tăng tuyến tính theo cả kích thước batch $n$ lẫn độ sâu $K$.
