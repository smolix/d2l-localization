<!--en:afc72d25-->
# Lập trình

<!--en:ac1d7b3f-->
Trong :numref:`sec_mlp`, ta đã chọn tay trọng số của một mạng ReLU hai đơn vị để giải bài toán XOR. Bây giờ hãy để SGD theo minibatch tự học các đặc trưng ẩn trực tiếp từ ảnh Fashion-MNIST. Chèn một tầng ẩn duy nhất gồm $h = 256$ đơn vị ReLU vào giữa $d = 784$ điểm ảnh đầu vào và $q = 10$ logit lớp làm nhân số lượng tham số cùng số phép toán FLOP trên mỗi ảnh lên gấp 26 lần ($203{,}530$ tham số so với $7{,}850$ của hồi quy softmax).

<!--en:880fe95e-->
Trong mục này, ta lập trình mạng MLP hai tầng này cả từ đầu (`MLPScratch`) lẫn theo cách súc tích (`MLP`) bằng bộ chứa `Sequential` của framework, kiểm tra mạng chưa huấn luyện qua ba phép kiểm tra hợp lệ nhanh trước khi huấn luyện, so sánh đối đầu đường cong học và thời gian chạy mỗi epoch trên GPU với hồi quy softmax, đồng thời quan sát các khuôn mẫu trọng số mà các đơn vị ẩn học được trong $\mathbf{W}^{(1)}$.

<!--en:6275dcac-->
## Lập trình từ đầu

<!--en:c720f4d1-->
### Tham số và lượt lan truyền xuôi

<!--en:71f690af-->
Trải phẳng mỗi bức ảnh cỡ $28 \times 28$ thành $d = 784$ đặc trưng, một mạng MLP một tầng ẩn với $h = 256$ đơn vị ẩn và $q = 10$ đầu ra (:numref:`fig_mdl-mlp-arch`) cấp phát bốn tensor tham số:

<!--en:316e64bc-->
![Kiến trúc mạng MLP Fashion-MNIST của ta: một minibatch gồm $n$ bức ảnh được trải phẳng thành cỡ $n \times 784$, ánh xạ qua một tầng affine và ReLU sang biểu diễn ẩn $\mathbf{H}$ cỡ $n \times 256$, rồi chiếu sang các logit lớp $\mathbf{O}$ cỡ $n \times 10$.](../img/mdl-mlp-arch.svg)

<!--en:6ddb187d-->
Để giữ cho phép so sánh đối đầu với hồi quy softmax được kiểm soát chặt chẽ, ta khởi tạo cả hai ma trận trọng số từ $\mathcal{N}(0, 0.01^2)$ và cả hai vector hệ số điều chỉnh bằng $0$ (trong :numref:`sec_numerical_stability`, ta sẽ thấy vì sao khởi tạo ngẫu nhiên là bắt buộc nhằm phá vỡ tính đối xứng giữa các đơn vị ẩn, và cách khởi tạo He cải thiện hơn so với `std=0.01`):

<!--en:bb2849d0-->
Tiếp theo, ta tự lập trình hàm kích hoạt theo từng phần tử `relu(X)` từ đầu bằng cách nhân `X` với mặt nạ Boole `X > 0` để các phần tử dương đi qua nguyên vẹn còn các phần tử âm trở thành không:

<!--en:4514ddef-->
TensorFlow không cho nhân trực tiếp tensor số thực với tensor Boole, nên trước hết ta ép kiểu mặt nạ sang `X.dtype`.

<!--en:bf8bd2d7-->
Sau đó ta tách riêng tầng ẩn thành phương thức `hidden(self, X)` làm nhiệm vụ trải phẳng mỗi minibatch ảnh về kích thước `(-1, self.num_inputs)` và tính $\mathbf{H} = \mathrm{relu}(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$, nhờ vậy `forward(self, X)` chỉ việc trả về các logit lớp thô $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$ (được truyền trực tiếp vào `Classifier.loss`):

<!--en:c74c4a87-->
### Kiểm tra trước khi huấn luyện

<!--en:46264d0b-->
Trước khi khởi chạy một đợt huấn luyện dài, truyền một lát cắt nhỏ gồm 8 ảnh đi qua mạng *chưa huấn luyện* giúp xác minh ba bất biến chỉ trong vài mili-giây:

<!--en:2bb1d429-->
1. **Kích thước:** `H` có kích thước `(8, 256)` và `O` có kích thước `(8, 10)`.

<!--en:f11edd71-->
2. **Mất mát khởi tạo:** Các trọng số sát không sinh ra các logit sát không ($\hat{y}_j \approx 1/10$), nên mất mát entropy chéo ban đầu nằm ngay quanh $\log 10 \approx 2.303$.

<!--en:90efbaf9-->
3. **Tỷ phần ReLU hoạt động:** Với các hệ số điều chỉnh bằng không và trọng số đối xứng, xấp xỉ $50\%$ số giá trị tiền kích hoạt ẩn mang dấu dương.

<!--en:70d292d9-->
### Huấn luyện

<!--en:b7ccf386-->
Bây giờ ta huấn luyện `MLPScratch` trong $30$ epoch trên Fashion-MNIST với kích thước minibatch $256$ và tốc độ học $\eta = 0.1$ (truyền `num_gpus=1` để `Trainer` sử dụng GPU khi có sẵn):

<!--en:d52bb9d8-->
## Lập trình súc tích

<!--en:d76a6124-->
Sử dụng bộ chứa `Sequential` cùng các tầng tuyến tính và ReLU có sẵn của từng framework, ta có thể biểu diễn đúng cùng kiến trúc ấy chỉ trong vài dòng mã mà không cần tự quản lý các mảng tham số thủ công (vẫn khởi tạo trọng số từ $\mathcal{N}(0, 0.01^2)$ và hệ số điều chỉnh bằng $0$ để khớp với `MLPScratch`):

<!--en:ee350d94-->
## So sánh với hồi quy softmax

<!--en:04762695-->
### Độ chính xác

<!--en:607f56cb-->
Hãy huấn luyện cả mô hình súc tích `MLP` lẫn `d2l.SoftmaxRegression` trong $30$ epoch dưới cùng cấu hình y hệt nhau, ghi lại thời gian thực trung bình mỗi epoch của từng mô hình vào `seconds` và quỹ đạo độ chính xác kiểm định vào `curves`:

<!--en:b53d9f1c-->
Vẽ cả ba lịch sử độ chính xác kiểm định trong `curves` từ epoch 1 đến epoch 30 giúp đối chiếu trực tiếp hai bản mạng MLP tự viết và súc tích với đường cơ sở softmax tuyến tính:

<!--en:1fe7fd7f-->
Để làm mượt dao động kiểm định ở từng epoch đơn lẻ, ta in độ chính xác kiểm định trung bình trong năm epoch cuối (`acc[-5:]`) của từng mô hình bên cạnh độ chính xác trên tập huấn luyện của `MLPScratch`:

<!--en:60933eae-->
Hãy để ý hai hiện tượng giàu tính sư phạm trên các đường cong học:

<!--en:396b95c1-->
1. **Khởi động chậm do `std=0.01`:** Ở epoch 1, cả hai mạng MLP thực chất đều tụt lại phía sau hồi quy softmax. Vì cả $\mathbf{W}^{(1)}$ lẫn $\mathbf{W}^{(2)}$ đều bắt đầu với các phần tử cỡ $0.01$, giá trị kích hoạt ẩn $\mathbf{H}$ cũng như gradient lan truyền ngược về $\mathbf{W}^{(1)}$ đều bị nén nhỏ đi theo thừa số $0.01$ cho tới khi $\mathbf{W}^{(2)}$ lớn dần lên, một nút thắt cổ chai mà ta sẽ xóa bỏ bằng khởi tạo He trong :numref:`sec_numerical_stability`.

<!--en:7f86d6f6-->
2. **Cắt giảm một phần năm số lỗi phân loại:** Tới các epoch 26–30, hồi quy softmax chững lại quanh độ chính xác kiểm định $84\%$ (tỷ lệ lỗi $16\%$), trong khi cả hai mạng MLP đều chạm độ chính xác kiểm định $\sim 87\%$ (tỷ lệ lỗi $\sim 13\%$, cùng độ chính xác huấn luyện $87$–$90\%$), loại bỏ khoảng $20\%$ số sai lầm của hồi quy softmax.

<!--en:4ba51b55-->
Những lỗi nào vẫn còn sót lại? Trong :numref:`sec_fashion_mnist` ta đã thấy bốn lớp áo thân trên (áo phông, áo len chui đầu, áo khoác và áo sơ mi) có hình dáng rất giống nhau, nên chúng là những nghi phạm tự nhiên nhất. Với mỗi mô hình trong hai mô hình vừa huấn luyện, ta đếm tổng số lỗi kiểm định và xem bao nhiêu lỗi trong số đó là nhầm lẫn giữa các loại áo thân trên với nhau:

<!--en:0be159e8-->
Đối với cả hai mô hình, hơn một nửa tổng số lỗi là nhầm lẫn giữa hai loại áo thân trên. Mạng MLP mắc ít lỗi dạng này hơn hồi quy softmax, nhưng nhóm áo thân trên vẫn là phần khó nhất của Fashion-MNIST.

<!--en:3b95e448-->
### Đặc trưng học được

<!--en:a55c1deb-->
Trong :numref:`sec_softmax_scratch`, 10 cột trong ma trận trọng số $\mathbf{W}$ của hồi quy softmax buộc phải đóng vai trò làm các khuôn mẫu nguyên bộ trang phục. Để quan sát xem 256 đơn vị ẩn của mạng MLP đã học được gì để thay thế, ta trích xuất hai ma trận trọng số đã huấn luyện $\mathbf{W}^{(1)}$ và $\mathbf{W}^{(2)}$ sang mảng NumPy:

<!--en:8c834513-->
Ta hiển thị 10 đơn vị ẩn có chuẩn trọng số Euclid lớn nhất dưới dạng ảnh cỡ $28 \times 28$, gắn nhãn mỗi đơn vị theo lớp trang phục mà nó gán trọng số đi ra dương lớn nhất:

<!--en:d5a5f120-->
Những bức ảnh này không còn trông giống khuôn mẫu nguyên bộ trang phục nữa. Mỗi đơn vị ẩn có chuẩn lớn đánh trọng số dương (màu đỏ) cho một số vùng ảnh và trọng số âm (màu lam) cho các vùng kế cận, nghĩa là nó phản ứng với một **độ tương phản**: các điểm ảnh sáng ở một vùng đi kèm với các điểm ảnh tối ngay sát bên cạnh, chẳng hạn dọc theo bờ vai hoặc chạy dọc hai bên thân áo. Đa số các khuôn mẫu này vẫn trải rộng trên phần lớn trang phục nên ta không nên diễn giải chúng như các bộ phát hiện biên kích thước nhỏ. Tầng đầu ra tạo nên mười điểm số lớp bằng cách tổ hợp $256$ độ tương phản như vậy.

<!--en:e9f803dc-->
### Tham số, tính toán và thời gian

<!--en:a6e3d9a8-->
| Mô hình | Số tham số | Phép nhân–cộng / ảnh | Độ chính xác kiểm định (các epoch 26–30) |

<!--en:389a140e-->
| Hồi quy softmax | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |

<!--en:299ffad7-->
| MLP ($h = 256$ đơn vị ReLU) | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

<!--en:8ce67db2-->
Mặc dù mạng MLP thực hiện số phép nhân–cộng trên mỗi bức ảnh nhiều gấp 26 lần so với hồi quy softmax, hãy thử so sánh thời gian thực mỗi epoch của chúng:

<!--en:143eead1-->
Trên phần cứng hiện đại (đặc biệt là GPU), cả hai mô hình mất thời gian thực mỗi epoch gần như bằng nhau. Tại độ rộng $h = 256$, chi phí nạp dữ liệu cùng độ trễ vòng lặp Python hoặc khởi chạy nhân tính toán chi phối thời gian chạy, nên mức tăng 26 lần khối lượng số học ma trận kết nối đầy đủ hầu như không làm tăng thời gian thực (Bài tập :exref:`ex_mlp-implementation-width` khảo sát độ rộng mà từ đó phép nhân ma trận bắt đầu vượt qua chi phí nạp dữ liệu).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:29b0ad35-->
Trước khi khởi chạy huấn luyện, một lượt lan truyền xuôi duy nhất trên một batch nhỏ giúp xác minh kích thước các tensor trung gian và đầu ra, xác nhận mất mát entropy chéo ban đầu nằm gần $\log q \approx 2.30$ và kiểm tra xem khoảng một nửa số đơn vị ẩn ReLU có kích hoạt hay không. Trên Fashion-MNIST, việc chèn một tầng ẩn ReLU 256 đơn vị nâng độ chính xác kiểm định từ $\sim 84\%$ lên $\sim 87\%$, cắt giảm gần một phần năm tỷ lệ lỗi với thời gian thực mỗi epoch trên GPU gần như không đổi. Thay vì hình thành các khuôn mẫu nguyên bộ trang phục nhòe mờ, các đơn vị ẩn học những khuôn mẫu tương phản đánh trọng số trái dấu lên các vùng kế cận rồi tổ hợp lại ở tầng đầu ra.

<!--en:2294243a-->
## Bài tập

<!--en:9fee2929-->
1. [code] **Tầng ẩn không có hàm kích hoạt.** Hãy thay `relu` bằng ánh xạ đồng nhất trong `MLPScratch` và huấn luyện mô hình thu được giống như trong mục này.
    1. Hãy so sánh độ chính xác kiểm định sau 30 epoch của nó với mạng MLP chuẩn và với hồi quy softmax.
    1. Sau khi huấn luyện, hãy tính $\mathbf{W} = \mathbf{W}^{(1)}\mathbf{W}^{(2)}$ và $\mathbf{b} = \mathbf{W}^{(2)\top}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}$, rồi kiểm chứng trên một minibatch rằng $\mathbf{X}\mathbf{W} + \mathbf{b}$ tái tạo đúng các logit của mô hình.
    1. Bài tập :exref:`ex_mlp-linear-networks` đã chỉ ra rằng một mạng như vậy biểu diễn chính xác lớp các ánh xạ affine có ma trận trọng số mang hạng không vượt quá độ rộng tầng ẩn. Hãy giải thích vì sao ràng buộc hạng đó không gây thiệt thòi gì ở đây, và cho biết dưới ngưỡng độ rộng ẩn nào thì nó sẽ thu hẹp khả năng biểu diễn của mô hình trên Fashion-MNIST.

<!--en:e720c305-->
1. [code] **Một đơn vị ẩn duy nhất.** Hãy đặt `num_hiddens=1` trong `MLPScratch` để tầng ẩn chỉ có một đơn vị ReLU duy nhất với trọng số $\mathbf{w}^{(1)} \in \mathbb{R}^{784 \times 1}$ và hệ số điều chỉnh $b^{(1)} \in \mathbb{R}$. Khi đó mỗi đầu vào $\mathbf{x} \in \mathbb{R}^{1 \times 784}$ bị rút gọn về một số vô hướng $t = \operatorname{ReLU}(\mathbf{x}\mathbf{w}^{(1)} + b^{(1)}) \geq 0$, còn các logit có dạng $\mathbf{o} = t\, \mathbf{w}^{(2)} + \mathbf{b}^{(2)}$ với $\mathbf{w}^{(2)} \in \mathbb{R}^{1 \times 10}$ và $\mathbf{b}^{(2)} \in \mathbb{R}^{10}$.
    1. Hãy chứng minh rằng mỗi lớp chỉ được dự đoán trên tối đa một khoảng giá trị của $t$, và thứ tự của các khoảng này dọc theo trục $t$ do các phần tử của $\mathbf{w}^{(2)}$ cố định. Hãy mô tả các miền trong không gian đầu vào mà mô hình gán cho từng lớp, và nêu hệ quả của cấu trúc đó đối với khả năng phân tách mười lớp của Fashion-MNIST.
    1. Giả sử sau một bước cập nhật nào đó, bất đẳng thức $\mathbf{x}\mathbf{w}^{(1)} + b^{(1)} < 0$ xảy ra với mọi ví dụ huấn luyện. Kể từ thời điểm ấy trở đi những tham số nào còn nhận được gradient khác không, và mạng sẽ dự đoán ra sao? Vì sao cùng biến cố đó hầu như không gây hại gì khi nó chỉ xảy ra trên một đơn vị trong số 256 đơn vị ẩn của mục này?
    1. Hãy huấn luyện mô hình này năm lần, và ở mỗi lần chạy hãy báo cáo độ chính xác kiểm định cùng tỷ phần các ví dụ kiểm định có $t > 0$ lấy từ `model.hidden`. Hãy đối chiếu bất kỳ lần chạy nào có tỷ phần này bằng không với câu trả lời của bạn ở ý (b).

<!--en:1d66cb42-->
1. [code] **Độ rộng tầng ẩn.** Hãy huấn luyện `MLP` như trong mục này suốt 30 epoch tại tốc độ học 0.1 với các độ rộng ẩn $h \in \{16, 64, 256, 1024, 4096\}$, rồi ghi lại độ chính xác kiểm định cuối cùng và thời gian chạy mỗi epoch.
    1. Hãy vẽ cả hai đại lượng theo $h$ trên trục hoành logarit. Vượt qua độ rộng nào thì mức cải thiện độ chính xác không còn lớn hơn biên độ dao động tự nhiên giữa các epoch nữa?
    1. Số phép nhân–cộng tăng tỷ lệ thuận với $h$. Hãy bấm giờ một lượt duyệt qua tập huấn luyện chỉ đọc các minibatch mà không chạy mô hình nào, rồi dùng con số đó để giải thích phần đường cong thời gian không tăng theo $h$. Bắt đầu từ độ rộng nào thì số học ma trận trở thành yếu tố chi phối trên phần cứng của bạn?
    1. Hãy lặp lại huấn luyện tại hai độ rộng 64 và 1024 với các tốc độ học $\{0.03, 0.1, 0.3\}$. Tốc độ học tối ưu có phụ thuộc vào độ rộng tầng ẩn hay không?
   :exlabel:`ex_mlp-implementation-width`

<!--en:0df17ad9-->
[Thảo luận](https://d2l.discourse.group/t/92)

<!--en:3f951718-->
[Thảo luận](https://d2l.discourse.group/t/93)

<!--en:40276b30-->
[Thảo luận](https://d2l.discourse.group/t/227)

<!--en:54f2c178-->
[Thảo luận](https://d2l.discourse.group/t/17985)

<!--en:2f0e5344-->
Lập trình perceptron đa tầng trên Fashion-MNIST<br>**đăng ký tham số · kiểm tra trước huấn luyện · Sequential của framework · độ chính xác và đặc trưng học được**

<!--en:7a7ea72c-->
::: {.slide title="Từ mạng XOR chọn tay đến đặc trưng ảnh học tự động"}

<!--en:4c8c7a7a-->
[Câu hỏi thực nghiệm]{.kicker}

<!--en:0304f462-->
- **Đường cơ sở tuyến tính:** Hồi quy softmax dùng $784 \times 10 + 10 = 7{,}850$ tham số và chững lại quanh mức độ chính xác kiểm định $84\%$, hay nhầm lẫn các loại áo thân trên có phom dáng tương tự.

<!--en:1bbec3be-->
- **Mạng MLP dùng ReLU 256 đơn vị:** Chèn một tầng ẩn có độ rộng $h = 256$ nâng dung lượng lên $203{,}530$ tham số (lớn gấp $26\times$) và cắt giảm khoảng $\sim 20\%$ số lỗi phân loại (đạt độ chính xác $\sim 87\%$).

<!--en:636ba8cb-->
- **Bốn mục tiêu kỹ thuật:** Lập trình từ đầu và qua `Sequential`, kiểm chứng các bất biến trước huấn luyện, đo tốc độ trên GPU và trực quan hóa các bộ lọc $\mathbf{W}^{(1)}$ học được.

<!--en:f012420d-->
::: {.slide title="Kiến trúc và ngân sách tham số của mạng MLP"}

<!--en:6ff7077b-->
[Kiến trúc]{.kicker}

<!--en:9900729a-->
Trải phẳng từng ảnh cỡ $28 \times 28$ trong minibatch kích thước $n$ thành một hàng của $\mathbf{X} \in \mathbb{R}^{n \times 784}$, mạng MLP hai tầng của ta cấp phát bốn tensor tham số:

<!--en:8dc905f6-->
- **Tầng ẩn ($d = 784 \to h = 256$):** $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$ ($200{,}704$ trọng số) và $\mathbf{b}^{(1)} \in \mathbb{R}^{256}$, nắm giữ tới $98.7\%$ tổng số tham số.

<!--en:1f70d77a-->
- **Tầng đầu ra ($h = 256 \to q = 10$):** $\mathbf{W}^{(2)} \in \mathbb{R}^{256 \times 10}$ ($2{,}560$ trọng số) và $\mathbf{b}^{(2)} \in \mathbb{R}^{10}$.

<!--en:853981db-->
- **Tổng số lượng:** $785 \times 256 + 257 \times 10 = 203{,}530$ số thực khả huấn luyện ($\approx 0.81\textrm{ MB}$ ở định dạng `float32`).

<!--en:90b8de83-->
::: {.slide title="Vì sao trọng số phải khởi đầu nhỏ và ngẫu nhiên"}

<!--en:0d1326f7-->
[Các bất biến khởi tạo]{.kicker}

<!--en:f94f0700-->
- **Phá vỡ đối xứng đòi hỏi tính ngẫu nhiên:** Nếu mọi cột của $\mathbf{W}^{(1)}$ xuất phát bằng nhau, mọi đơn vị ẩn sẽ luôn tính ra cùng một giá trị kích hoạt và nhận đúng cùng một gradient mãi mãi, làm sụp đổ $256$ đơn vị về chỉ còn $1$.

<!--en:7d7c4c4d-->
- **Thang đo khởi tạo nhỏ ($\sigma = 0.01$):** Giữ các logit ban đầu gần $0$ để hàm softmax bắt đầu sát phân phối đều ($\hat{y}_j \approx 1/10$, mất mát $\approx \log 10 \approx 2.303$).

<!--en:48d04bd7-->
- **Lấy mẫu ngẫu nhiên độc lập:** Trọng số của từng tầng cần lượt rút ngẫu nhiên riêng để các tầng không lặp lại cùng một dãy giá trị ngẫu nhiên.

<!--en:c8136373-->
::: {.slide title="Cấp phát và đăng ký tham số từ đầu"}

<!--en:c8bf2621-->
[Lập trình từ đầu]{.kicker}

<!--en:161ca92f-->
Bọc từng mảng trong lớp tham số của framework sẽ đăng ký nó để bộ tối ưu hóa SGD của `Trainer` tự động tìm thấy và cập nhật cả bốn tensor:

<!--en:7ac04429-->
::: {.slide title="ReLU từng phần tử và lượt lan truyền xuôi hai dòng"}

<!--en:beb6cc59-->
[Lan truyền xuôi]{.kicker}

<!--en:7deedf5f-->
- Ta lập trình `relu(X)` thông qua phép nhân mặt nạ Boole `X * (X > 0)` và trả về các logit lớp thô $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$.

<!--en:b8c439bb-->
::: {.slide title="Ba phép kiểm tra hợp lệ trước huấn luyện trên tám bức ảnh"}

<!--en:b4dc3bb5-->
[Xác minh trước khi huấn luyện]{.kicker}

<!--en:d848e9ca-->
Trước khi chạy tác vụ huấn luyện kéo dài nhiều phút, truyền một lát cắt gồm $8$ bức ảnh qua mạng *chưa huấn luyện* giúp kiểm chứng ba bất biến chỉ trong vài mili-giây:

<!--en:94f91575-->
1. **Kích thước tensor:** `H` có kích thước `(8, 256)` và `O` có kích thước `(8, 10)`, bắt ngay lỗi chuyển vị nhầm ma trận trọng số hoặc quên gọi `Flatten`.

<!--en:5b7ca693-->
2. **Mất mát ban đầu gần $\log 10 \approx 2.303$:** Xác nhận các logit xuất phát gần $0$ và hàm mất mát entropy chéo đang nhận logit chưa chuẩn hóa chứ không phải xác suất.

<!--en:b680454d-->
3. **Tỷ phần ReLU hoạt động gần $0.50$:** Với hệ số điều chỉnh bằng không và trọng số Gauss đối xứng, khoảng một nửa số giá trị tiền kích hoạt ẩn $z_{ij}$ dương ngay tại bước $0$.

<!--en:4112bdfc-->
::: {.slide title="Huấn luyện MLPScratch trong 30 epoch trên Fashion-MNIST"}

<!--en:15f39798-->
[Đường cong huấn luyện]{.kicker}

<!--en:f7604670-->
Ta huấn luyện `MLPScratch` trong $30$ epoch với kích thước minibatch $n = 256$ và tốc độ học $\eta = 0.1$:

<!--en:a081ee93-->
- **Hội tụ mượt mà:** Mất mát huấn luyện giảm đều đặn từ $2.30$ xuống dưới $0.35$, trong khi độ chính xác huấn luyện tăng lên mức $87\text{--}90\%$.

<!--en:8509005b-->
- **Mức bão hòa kiểm định:** Độ chính xác trên tập tách riêng đạt $\sim 87\%$ (tăng từ mức $\sim 84\%$ của hồi quy softmax), dù một epoch riêng lẻ đôi khi có thể dao động thấp hơn vài điểm.

<!--en:dfe96a73-->
::: {.slide title="Lập trình súc tích với các tầng Sequential của framework"}

<!--en:05952cca-->
[Giao diện lập trình bậc cao]{.kicker}

<!--en:a648cfa2-->
Sử dụng bộ chứa `Sequential` cùng các tầng tuyến tính và ReLU tích hợp sẵn của từng framework giúp diễn đạt đúng kiến trúc đó chỉ trong vài dòng mà không cần khai báo mảng tham số thủ công:

<!--en:e880be00-->
::: {.slide title="Ghi đè cách khởi tạo trọng số mặc định"}

<!--en:bab693bc-->
[Mặc định của framework so với khởi tạo tường minh]{.kicker}

<!--en:e393d77f-->
- **Mặc định tích hợp sẵn:** Tầng kết nối đầy đủ của framework mặc định rút trọng số phân phối đều hoặc chuẩn co giãn theo số đầu vào, ứng với $\sigma \approx 0.02$–$0.04$ trong bài toán này.

<!--en:753ad2cb-->
- **So sánh có kiểm soát:** Chủ động đặt tường minh $\mathcal{N}(0, 0.01^2)$ và hệ số điều chỉnh bằng không đảm bảo `MLP` khớp sát từng quỹ đạo với `MLPScratch`.

<!--en:f23912b5-->
- **Hé lộ về ổn định số học:** Đối với các chồng mạng ReLU sâu, ta sẽ thay $\sigma = 0.01$ bằng khởi tạo He bảo toàn phương sai ($\sigma = \sqrt{2/n_{\textrm{in}}}$).

<!--en:a446d072-->
::: {.slide title="Đối đầu trực tiếp về độ chính xác: MLP so với hồi quy softmax"}

<!--en:343fa0a9-->
[So sánh thực nghiệm]{.kicker}

<!--en:d4082825-->
Huấn luyện cả hai bản MLP cùng hồi quy softmax trong $30$ epoch dưới cấu hình giống hệt nhau:

<!--en:1bd743af-->
- **Độ trễ ở epoch 1 do $\sigma = 0.01$:** Tại epoch 1, cả hai bản MLP đều thua hồi quy softmax (mất mát huấn luyện $\sim 1.04$ so với $\sim 0.79$) vì gradient lan truyền ngược về $\mathbf{W}^{(1)}$ bị nhân với $\mathbf{W}^{(2)} \sim 0.01$ cho tới khi $\mathbf{W}^{(2)}$ lớn lên.

<!--en:5898dc8a-->
- **Cắt giảm $20\%$ lỗi vào epoch 30:** Cả hai bản MLP đều hội tụ về độ chính xác kiểm định $\sim 87\%$ so với $\sim 84\%$ của hồi quy softmax, xóa bỏ gần một phần năm tổng số lỗi phân loại.

<!--en:755fdb8f-->
::: {.slide title="Độ chính xác kiểm định trung bình trong năm epoch cuối"}

<!--en:f2cb0bac-->
[Tổng kết định lượng]{.kicker}

<!--en:8609efb3-->
Lấy trung bình độ chính xác kiểm định qua các epoch 26–30 giúp làm mượt dao động SGD đơn lẻ và xác nhận rằng bản lập trình từ đầu khớp chặt với bản lập trình súc tích:

<!--en:d58a836d-->
Với độ chính xác huấn luyện $87\text{--}90\%$ và độ chính xác kiểm định $\sim 87\%$ trên $60{,}000$ bức ảnh, mạng MLP $203{,}530$ tham số chỉ bộc lộ khoảng cách khái quát khiêm tốn cỡ vài điểm phần trăm sau $30$ epoch.

<!--en:ee96356b-->
::: {.slide title="Tăng gấp 26× số FLOP mà gần như không tăng thời gian chạy GPU mỗi epoch"}

<!--en:4a0103de-->
[Hiệu năng hệ thống]{.kicker}

<!--en:d2f9f247-->
Đối chiếu số lượng tham số, số phép nhân–cộng trên mỗi ảnh và số giây thời gian thực mỗi epoch mang lại một bài học phần cứng then chốt:

<!--en:243d187d-->
| Mô hình | Số tham số | Phép nhân–cộng / ảnh | Độ chính xác kiểm định (các epoch 26–30) |

<!--en:681f2ffb-->
| Hồi quy softmax ($784 \to 10$) | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |

<!--en:eabb8e0e-->
| MLP ($784 \to 256 \to 10$) | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

<!--en:9487d631-->
Vì sao khối lượng số học ma trận tăng gấp $26\times$ mà gần như không tốn thêm thời gian thực trên GPU? Tại độ rộng $h = 256$, khâu nạp dữ liệu minibatch, vòng lặp Python và độ trễ khởi chạy nhân CUDA chi phối thời gian thực thi: các nhân tensor của GPU hoàn tất phép nhân ma trận cỡ $(256 \times 784) \times (784 \times 256)$ chỉ trong vài micro-giây.

<!--en:34a3772b-->
::: {.slide title="Đặc trưng học được: các khuôn mẫu tương phản"}

<!--en:58de2e79-->
[Trực quan hóa trọng số tầng thứ nhất]{.kicker}

<!--en:3c680729-->
Trong hồi quy softmax, $10$ cột trọng số buộc phải đóng vai trò các khuôn mẫu nguyên bộ trang phục nhòe mờ. Đổi kích thước $10$ cột có chuẩn lớn nhất của $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$ thành ảnh cỡ $28 \times 28$ cho thấy cách các đơn vị ẩn phối hợp với nhau:

<!--en:a12268b7-->
- **Khuôn mẫu tương phản:** Các vùng màu đỏ (dương/kích thích) và màu lam (âm/ức chế) nằm kề nhau khiến đơn vị ẩn phản ứng với vùng sáng đi liền vùng tối kế bên, chẳng hạn dọc theo bờ vai hoặc hai bên sườn áo.

<!--en:4e16e066-->
- **Tổ hợp tại tầng đầu ra:** Nhiều đơn vị ẩn có chuẩn lớn tập trung phục vụ bốn lớp áo thân trên dễ nhầm lẫn (áo sơ mi, áo phông, áo len chui đầu, áo khoác); tầng đầu ra tổ hợp $256$ độ tương phản như vậy thành mười điểm số lớp.

<!--en:6ffe8aba-->
::: {.slide title="Kiểm tra khái niệm: chẩn đoán trước huấn luyện và mở rộng quy mô"}

<!--en:ffcb46a8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:d13d104a-->
Hãy kiểm tra mức độ hiểu biết của bạn về lập trình và chẩn đoán mạng MLP:

<!--en:51a93b64-->
1. **Chẩn đoán lỗi khởi tạo:** Giả sử phép kiểm tra trước huấn luyện trên $8$ bức ảnh báo mất mát entropy chéo ban đầu lên tới $14.8$ thay vì $2.30$, trong khi tỷ phần ReLU hoạt động vẫn là $0.50$. Bạn nên nghi ngờ lỗi nào đầu tiên?

<!--en:e2b4ac5e-->
2. **Chẩn đoán tầng bị chết:** Điều gì đã xảy ra nếu mất mát ban đầu đúng bằng $2.30$, nhưng tỷ phần ReLU hoạt động lại bằng $0.00$ trên toàn bộ batch?

<!--en:551ab74c-->
3. **Mở rộng lên $h = 1{,}024$:** Nếu bạn mở rộng tầng ẩn từ $256$ lên $1{,}024$ đơn vị trên Fashion-MNIST, mạng MLP có tất cả bao nhiêu tham số và bao nhiêu phép nhân–cộng trên mỗi bức ảnh?

<!--en:557b98b6-->
**Đáp án:**

<!--en:289757b2-->
1. **Thang đo trọng số khởi tạo $\sigma$ quá lớn** (hoặc điểm ảnh `uint8` chưa chuẩn hóa trong $[0, 255]$ được truyền trực tiếp thay vì số thực trong $[0, 1]$), sinh ra các logit ban đầu khổng lồ gán xác suất gần bằng không cho lớp đúng.

<!--en:643e8e0f-->
2. **Hệ số điều chỉnh khởi tạo mang giá trị âm** (ví dụ $\mathbf{b}^{(1)}$ được khởi tạo bằng $-5$ thay vì $0$), đẩy mọi giá trị tiền kích hoạt $z_{ij} < 0$ khiến toàn bộ các đơn vị ReLU bị chết ngay từ bước $0$.

<!--en:db4085ec-->
3. **Mở rộng gấp 4×:** Có $785 \times 1024 + 1025 \times 10 = 814{,}090$ tham số và $784 \times 1024 + 1024 \times 10 = 813{,}056$ phép nhân–cộng (gấp $4\times$ mạng MLP 256 đơn vị và gấp $\sim 104\times$ hồi quy softmax).

<!--en:ab75e325-->
::: {.slide title="Tóm tắt: lập trình perceptron đa tầng"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:e69a50c4-->
- **Lập trình từ đầu và API súc tích:** Đăng ký $\mathbf{W}^{(k)} \sim \mathcal{N}(0, 0.01^2)$ cùng $\mathbf{b}^{(k)} = \mathbf{0}$ giúp phá vỡ đối xứng đơn vị ẩn và khớp hoàn toàn với `Sequential(Flatten, Linear(256), ReLU, Linear(10))`.

<!--en:dbf6d464-->
- **Xác minh trước huấn luyện:** Kiểm tra kích thước `(8, 256)` và `(8, 10)`, $\text{loss} \approx \log 10 \approx 2.303$ cùng $50\%$ đơn vị ReLU hoạt động trên $8$ bức ảnh giúp bắt lỗi chỉ trong $<1\textrm{ ms}$.

<!--en:3d3977d0-->
- **Hiệu năng và đặc trưng:** Số FLOP nhiều gấp $26\times$ vẫn chỉ tốn $\sim 1\times$ thời gian GPU mỗi epoch, trong khi các khuôn mẫu tương phản học được trong $\mathbf{W}^{(1)}$ nâng độ chính xác từ $84\%$ lên $87\%$.
