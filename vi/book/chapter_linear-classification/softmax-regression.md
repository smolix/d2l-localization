<!--en:135a254d-->
# Hồi quy softmax

<!--en:b3568888-->
Hồi quy là công cụ ta tìm đến khi cần trả lời các câu hỏi *bao nhiêu?*. Tuy nhiên, rất nhiều bài toán học có giám sát lại đặt câu hỏi *thuộc hạng mục nào?*: bộ lọc thư rác phân loại email vào hai lớp, công cụ hỗ trợ lâm sàng lựa chọn giữa các chẩn đoán ứng viên, còn mô hình ngôn ngữ dự đoán token tiếp theo từ một bộ từ vựng gồm hàng chục nghìn từ.

<!--en:d5763599-->
Giả sử một nhà bán lẻ trực tuyến muốn phân loại ảnh sản phẩm vào mười hạng mục trang phục: áo phông, quần dài, áo len chui đầu, váy liền, áo khoác, xăng-đan, áo sơ mi, giày thể thao, túi xách và bốt cổ thấp. Vì sao không đánh số các hạng mục đó từ $1$ đến $10$ rồi áp dụng trực tiếp hồi quy tuyến tính? Bởi các mã số nguyên gán cho những hạng mục không có thứ tự chỉ là tên gọi quy ước chứ không phải đại lượng số học: một dự đoán bằng $5.5$ sẽ đặt bức ảnh nằm lưng chừng giữa áo khoác và xăng-đan, còn sai số bình phương sẽ phạt lỗi nhầm áo phông ($1$) thành bốt cổ thấp ($10$) nặng gấp $81$ lần so với nhầm thành quần dài ($2$). Hơn nữa, ngay cả khi cuối cùng ta cần một *phép gán cứng* (chọn ra một hạng mục duy nhất), ta hầu như luôn muốn mô hình xuất ra các *phép gán mềm* (xác suất đã hiệu chuẩn cho từng lớp ứng viên) để các quyết định ở bước sau có thể cân nhắc giữa mức độ tự tin và chi phí của một sai lầm.

<!--en:398e0bfc-->
*Hồi quy softmax* (còn gọi là *hồi quy logistic đa thức*) giải quyết gọn gàng cả hai vấn đề: mô hình tính một điểm số affine cho mỗi lớp rồi ánh xạ các điểm số đó thành một phân phối xác suất hợp lệ thông qua toán tử softmax. Đi theo công thức ước lượng hợp lý cực đại của :numref:`sec_linear_regression`, việc cực tiểu hóa đối log hợp lý của các hạng mục quan sát được sẽ dẫn tới *hàm mất mát entropy chéo*.

<!--en:91e0cf09-->
## Mô hình

<!--en:6a6c23aa-->
### Nhãn lớp

<!--en:cd94455b-->
Ta hãy bắt đầu bằng một bài toán phân loại ảnh đa cấp xám cụ thể kích thước $2 \times 2$ với bốn đặc trưng điểm ảnh vô hướng $x_1, x_2, x_3, x_4$ và ba hạng mục: mèo ($1$), gà ($2$) và chó ($3$). Trong trường hợp tổng quát với $q$ lớp, nhãn của một mẫu là một số nguyên $y \in \{1, \ldots, q\}$.

<!--en:5d33f1c5-->
Để biểu diễn các hạng mục không có thứ tự mà không áp đặt một trật tự số học giả tạo, các nhà thống kê sử dụng *biểu diễn one-hot*: một vector $\mathbf{y} \in \{0, 1\}^q$ mang giá trị $1$ tại tọa độ của lớp thực ($y_y = 1$) và bằng $0$ tại mọi vị trí còn lại. Trong ví dụ ba lớp của chúng ta, mèo là $(1, 0, 0)$, gà là $(0, 1, 0)$ và chó là $(0, 0, 1)$. Khi đó mọi cặp lớp phân biệt đều cách nhau cùng một khoảng cách Euclid bằng $\sqrt{2}$, và bản thân $\mathbf{y}$ cũng là một phân phối xác suất hợp lệ (phân phối suy biến dồn toàn bộ khối lượng xác suất vào đúng lớp thực) mà ta có thể đem so sánh trực tiếp với phân phối dự đoán $\hat{\mathbf{y}}$ của mô hình. (Trong các phương trình, ta dùng chỉ số lớp $y$ tính từ $1$ và vector one-hot $\mathbf{y}$; trong mã Python, ta lưu trực tiếp chỉ số nguyên tính từ $0$.)

<!--en:b17f8902-->
### Điểm số tuyến tính

<!--en:9ef9269c-->
Để chấm điểm đồng thời cả $q$ lớp, hồi quy softmax gán cho mỗi lớp $j \in \{1, \ldots, q\}$ một hàm affine riêng theo các đặc trưng đầu vào. Ký hiệu $w_{kj}$ là trọng số nối đặc trưng $k$ tới lớp $j$ và $b_j$ là hệ số điều chỉnh của lớp $j$, bộ phân loại ảnh kích thước $2 \times 2$ của ta tính ra ba điểm số chưa chuẩn hóa (*logit*):

<!--en:4f63acd4-->
Nhìn dưới góc độ mạng nơ-ron (:numref:`fig_softmaxreg`), hồi quy softmax là một mạng kết nối đầy đủ một tầng gồm $d$ đầu vào và $q$ nút đầu ra ($d \cdot q$ trọng số và $q$ hệ số điều chỉnh).

<!--en:027d9525-->
![Hồi quy softmax dưới dạng mạng nơ-ron kết nối đầy đủ một tầng. Mỗi đầu vào $x_k$ kết nối tới mỗi logit đầu ra $o_j$ thông qua trọng số $w_{kj}$.](../img/softmaxreg.svg)

<!--en:c266ab95-->
Gom các trọng số thành ma trận $\mathbf{W} \in \mathbb{R}^{d \times q}$ (mỗi đặc trưng một hàng, mỗi lớp một cột $\mathbf{w}_j \in \mathbb{R}^d$) và các hệ số điều chỉnh thành $\mathbf{b} \in \mathbb{R}^q$, vector logit ứng với đầu vào $\mathbf{x} \in \mathbb{R}^d$ được viết gọn thành

<!--en:15a1670a-->
trong đó $o_j = \mathbf{w}_j^\top \mathbf{x} + b_j$. Trên các ảnh trang phục Fashion-MNIST kích thước $28 \times 28$ mà ta phân loại ở :numref:`sec_fashion_mnist`, ta có $d = 784$ và $q = 10$, tức $7{,}840$ trọng số và $10$ hệ số điều chỉnh.

<!--en:d9d9a684-->
### Toán tử softmax

<!--en:ea21d0bc-->
Giả sử tầng tuyến tính xuất ra bộ logit $\mathbf{o} = (1.0, 2.2, 0.3)$ lần lượt cho mèo, gà và chó. Lớp gà có điểm số cao nhất, nhưng các logit thô chưa phải là xác suất: tổng của chúng bằng $3.5$ chứ không phải $1$, và không có gì ngăn một điểm số affine nhận giá trị âm hoặc vượt quá $1$. Để biến đổi một vector thực bất kỳ $\mathbf{o} \in \mathbb{R}^q$ thành một phân phối xác suất hợp lệ $\hat{\mathbf{y}}$ (gồm $q$ số dương có tổng bằng $1$) mà vẫn giữ nguyên thứ hạng điểm số, hàm *softmax* lấy lũy thừa cơ số tự nhiên của từng logit rồi chia cho tổng của chúng:

<!--en:7b347046-->
Với $\mathbf{o} = (1.0, 2.2, 0.3)$, các giá trị hàm mũ là $(2.72, 9.03, 1.35)$ có tổng bằng $13.09$, cho ra $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$: xác suất dự đoán cho lớp gà đạt $69\%$. Vì hàm $\exp$ đồng biến ngặt, softmax bảo toàn thứ tự của các logit, nên lớp có xác suất cao nhất luôn là lớp có logit lớn nhất:

<!--en:80340f80-->
Ở bước suy luận, nếu chỉ cần hạng mục dự đoán đứng đầu, ta có thể bỏ qua hoàn toàn phép tính hàm mũ và lấy trực tiếp $\operatorname{argmax}_j o_j$.

<!--en:f3bed626-->
Vì sao lại dùng hàm mũ thay vì một hàm dương đồng biến nào khác? Bởi hàm mũ biến phép cộng thành phép nhân, mang lại cho hàm softmax ba tính chất nền tảng:

<!--en:b6f95ccb-->
1. **Tính bất biến với phép dịch (chỉ hiệu số giữa các logit mới quan trọng):** Cộng thêm một hằng số vô hướng $c$ bất kỳ vào mọi phần tử của $\mathbf{o}$ sẽ nhân cả tử số lẫn mẫu số của :eqref:`eq_softmax_y_and_o` với $\exp(c)$, giữ nguyên các xác suất: $\mathrm{softmax}(\mathbf{o} + c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$. Nói cách khác, hiệu giữa hai logit bất kỳ chính là tỷ số log-odds giữa hai xác suất dự đoán của chúng:
   $$o_i - o_j = \log \frac{\hat{y}_i}{\hat{y}_j}.$$
   Trong ví dụ trên, $o_2 - o_1 = 1.2$, nên gà có khả năng xảy ra cao gấp $e^{1.2} \approx 3.3$ lần so với mèo ($0.69 / 0.21$). Tính bất biến dịch này cũng cung cấp một chốt chặn số học thiết yếu (:numref:`sec_softmax_scratch`): trừ đi $o_{\max} = \max_k o_k$ trước khi lấy hàm mũ giúp ngăn tràn trên dấu phẩy động mà không làm thay đổi kết quả.

<!--en:929d9656-->
2. **Thu gọn về hồi quy logistic khi $q = 2$:** Với hai lớp, các xác suất chỉ phụ thuộc duy nhất vào hiệu số $o = o_1 - o_2$:
   $$\hat{y}_1 = \frac{\exp(o_1)}{\exp(o_1) + \exp(o_2)} = \frac{1}{1 + \exp(-o)} = \sigma(o),$$
   :eqlabel:`eq_softmax_to_sigmoid`
   trong đó $\sigma(o)$ là *hàm sigmoid logistic*. Nhờ đó, hồi quy softmax hai lớp trùng khít với *hồi quy logistic* kinh điển, và $o = \log(\hat{y}_1 / \hat{y}_2)$ chính là tỷ số log-odds – nguồn gốc lịch sử của thuật ngữ *logit*.

<!--en:6a5d56b2-->
3. **Gradient gọn sạch dưới ước lượng hợp lý cực đại:** Như ta sẽ chứng minh ngay bên dưới, hàm mũ trong softmax kết hợp ăn khớp với hàm logarit trong hàm hợp lý khiến gradient của mất mát rút gọn về đúng phần dư $\hat{\mathbf{y}} - \mathbf{y}$.

<!--en:5573628b-->
### Xử lý theo minibatch

<!--en:1b95bf4d-->
Để vector hóa trên một minibatch gồm $n$ mẫu với $d$ đặc trưng, ta xếp chồng các đầu vào thành $\mathbf{X} \in \mathbb{R}^{n \times d}$, trọng số thành $\mathbf{W} \in \mathbb{R}^{d \times q}$ và hệ số điều chỉnh thành $\mathbf{b} \in \mathbb{R}^{1 \times q}$:

<!--en:ddba6205-->
trong đó $\mathbf{b}$ được phát rộng qua $n$ hàng của $\mathbf{O} \in \mathbb{R}^{n \times q}$ và toán tử $\mathrm{softmax}$ được áp dụng *theo từng hàng* (lấy hàm mũ của $\mathbf{O}$ rồi chia mỗi hàng cho tổng của chính hàng đó).

<!--en:0b8f65ec-->
### Miền quyết định

<!--en:a53de328-->
Vì hàm softmax bảo toàn thứ tự của các logit affine $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$, hồi quy softmax phân hoạch không gian đầu vào $\mathbb{R}^d$ thành các khối đa diện lồi có mặt phẳng (:numref:`fig_mdl-clf-decision-regions`). Lớp $j$ giành phần thắng tại mọi nơi thỏa $o_j \geq o_k$ với mọi $k \neq j$, vốn là phần giao của $q - 1$ nửa không gian $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \geq 0$, và hai lớp lân cận tiếp giáp nhau dọc theo siêu phẳng nơi hai logit của chúng bằng nhau. Hệt như trong hồi quy tuyến tính, ranh giới giữa các lớp luôn là các siêu phẳng *phẳng*; muốn tạo ra các miền quyết định cong hoặc không lồi thì cần tới các tầng ẩn (:numref:`chap_perceptrons`).

<!--en:c4d2f670-->
![Các miền quyết định của hồi quy softmax trong $\mathbb{R}^2$. Trái: với ba lớp, mặt phẳng chia thành ba miền lồi gặp nhau dọc theo các đường thẳng nơi từng cặp logit bằng nhau. Phải: với hai lớp, các đường đồng mức xác suất không đổi $\hat{y}_1 = \sigma(o)$ là những đường thẳng song song vuông góc với $\mathbf{w}_1 - \mathbf{w}_2$, với ranh giới quyết định nằm tại $\hat{y}_1 = 1/2$.](../img/mdl-clf-decision-regions.svg)

<!--en:35de5731-->
Hãy luôn ghi nhớ giả định cấu trúc cốt lõi của chúng ta: mỗi mẫu thuộc về *đúng một* lớp duy nhất lấy từ một tập *không có thứ tự*. Khi nhiều nhãn có thể đồng thời áp dụng cho cùng một đầu vào (*phân loại đa nhãn*), người ta dùng một hàm sigmoid nhị phân độc lập cho từng nhãn thay vì một tầng softmax cạnh tranh nhau :cite:`Tsoumakas.Katakis.2007`; khi các lớp tuân theo một thứ bậc tự nhiên (*hồi quy thứ tự*), các mô hình ngưỡng chuyên biệt sẽ khai thác trật tự đó :cite:`Moon.Smola.Chang.ea.2010`.

<!--en:f85d63ca-->
## Hàm mất mát entropy chéo

<!--en:73a5f16e-->
### Ước lượng hợp lý cực đại

<!--en:bec5e510-->
Chúng ta nên đo độ sai lệch giữa phân phối xác suất dự đoán $\hat{\mathbf{y}}$ và nhãn quan sát được $y$ như thế nào? Tuân theo nguyên lý hợp lý cực đại của :numref:`sec_linear_regression`, ta diễn giải $\hat{y}_j = P(y = j \mid \mathbf{x})$ là xác suất có điều kiện của lớp $j$. Sử dụng vector one-hot $\mathbf{y} \in \{0, 1\}^q$, ta có thể viết xác suất gán cho lớp quan sát được $y$ dưới dạng

<!--en:b1575305-->
Trên $n$ mẫu huấn luyện độc lập, hàm đối log hợp lý là tổng các mất mát trên từng mẫu:

<!--en:dc041fe5-->
Hàm mục tiêu này chính là *hàm mất mát entropy chéo*. Hãy lưu ý cách nó vận hành:

<!--en:c4f1123c-->
- Vì $\hat{y}_y \in (0, 1)$ nên luôn có $l(\mathbf{y}, \hat{\mathbf{y}}) > 0$. Giá trị này tiến về $0$ khi $\hat{y}_y \to 1$ và phân kỳ ra $+\infty$ khi $\hat{y}_y \to 0$ (phạt rất nặng những sai lầm đầy tự tin).

<!--en:57d1ba10-->
- Trên bức ảnh có bộ logit $(1.0, 2.2, 0.3)$ và xác suất $(0.21, 0.69, 0.10)$, nếu nhãn thực là gà ($y = 2$), mất mát bằng $-\log 0.69 \approx 0.37$ nat; nếu bức ảnh thực chất là chó ($y = 3$), mất mát tăng vọt gấp sáu lần lên $-\log 0.10 \approx 2.30$ nat.

<!--en:699278a4-->
### Gradient

<!--en:1502b2dc-->
Ta hãy lấy đạo hàm của hàm mất mát entropy chéo theo các logit $\mathbf{o}$. Thay :eqref:`eq_softmax_y_and_o` vào :eqref:`eq_l_cross_entropy` và sử dụng tính chất $\sum_{j=1}^q y_j = 1$ giúp biểu diễn mất mát trực tiếp theo $\mathbf{o}$:

<!--en:7e4d9d6c-->
Số hạng thứ nhất, $\log \sum_{k=1}^q \exp(o_k)$, là hàm *log-sum-exp* – một cận trên lồi và trơn của $\max_k o_k$, vượt $\max_k o_k$ tối đa một lượng $\log q$ (Bài tập :exref:`ex_softmax-regression-realsoftmax`). Lấy đạo hàm theo $o_j$ cho ta

<!--en:416e2b45-->
Hệt như trong hồi quy tuyến tính dưới mất mát bình phương, **gradient theo các tham số tự nhiên $\mathbf{o}$ đơn giản chính là dự đoán trừ đi quan sát, $\hat{\mathbf{y}} - \mathbf{y}$** (một tính chất phổ quát của các mô hình tuyến tính tổng quát thuộc họ hàm mũ; xem :numref:`subsec_mdl-glm`). Trên bức ảnh con gà ($\mathbf{y} = (0, 1, 0)$), ta có $\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$: một bước hạ gradient sẽ đẩy logit của lớp gà tăng lên, đồng thời kéo logit của mèo và chó xuống theo đúng tỷ lệ khối lượng xác suất mà mỗi đối thủ đã chiếm nhầm. Theo quy tắc dây chuyền qua $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$, gradient trên minibatch theo $\mathbf{W}$ bằng $\frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}} - \mathbf{Y})$, và hàm mất mát *lồi* toàn cục theo $(\mathbf{W}, \mathbf{b})$ (ma trận Hesse của nó theo $\mathbf{o}$ chính là ma trận hiệp phương sai của một phép rút mẫu phạm trù từ $\hat{\mathbf{y}}$; xem Bài tập :exref:`ex_softmax-regression-hessian`).

<!--en:b7ba2bb7-->
| | Hồi quy tuyến tính | Hồi quy softmax |

<!--en:cff595fd-->
| **Mục tiêu** | giá trị liên tục $y \in \mathbb{R}$ | lớp $y \in \{1, \ldots, q\}$, one-hot $\mathbf{y}$ |

<!--en:7393411a-->
| **Dự đoán** | $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ | $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{W}^\top \mathbf{x} + \mathbf{b})$ |

<!--en:43f0cefc-->
| **Mô hình xác suất** | phân phối Gauss $\mathcal{N}(\hat{y}, \sigma^2)$ | phân phối phạm trù $\mathrm{Cat}(\hat{\mathbf{y}})$ |

<!--en:8b4b51c2-->
| **Hàm mất mát (NLL)** | $\frac{1}{2}(\hat{y} - y)^2$ | $-\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$ |

<!--en:18bf6173-->
| **Gradient** | $\hat{y} - y$ (theo $\hat{y}$) | $\hat{\mathbf{y}} - \mathbf{y}$ (theo $\mathbf{o}$) |

<!--en:f00586c1-->
### Entropy và entropy chéo

<!--en:d6790b02-->
Tên gọi *entropy chéo* bắt nguồn từ lý thuyết thông tin của Claude Shannon (:numref:`sec_mdl-information_theory`). Khi một kết cục có xác suất $p$ xảy ra, Shannon định nghĩa *độ bất ngờ* (lượng thông tin) của nó là $-\log p$ (đo bằng *nat* khi dùng logarit tự nhiên, hoặc bằng *bit* khi dùng $\log_2$, với $1\textrm{ nat} = 1/\log 2 \approx 1.44\textrm{ bits}$). Đối với một phân phối thực $\mathbf{p} = (p_1, \ldots, p_q)$ trên $q$ lớp, kỳ vọng của độ bất ngờ chính là *entropy* của phân phối đó:

<!--en:a40ac07f-->
nhận giá trị từ $0$ (khi một kết cục chắc chắn xảy ra) đến $\log q$ (khi cả $q$ kết cục đều đồng khả năng). Nếu người quan sát mã hóa các kết cục sinh từ $\mathbf{p}$ bằng bộ mã tối ưu hóa cho một phân phối mô hình $\hat{\mathbf{p}}$, chiều dài mã trung bình (độ bất ngờ kỳ vọng) sẽ là *entropy chéo*:

<!--en:b3653eaa-->
Theo *bất đẳng thức Gibbs*, $H(\mathbf{p}, \hat{\mathbf{p}}) \geq H(\mathbf{p})$ và dấu bằng xảy ra khi và chỉ khi $\hat{\mathbf{p}} = \mathbf{p}$ (độ chênh lệch giữa chúng là phân kỳ Kullback–Leibler $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = H(\mathbf{p}, \hat{\mathbf{p}}) - H(\mathbf{p}) \geq 0$). Đối chiếu $H(\mathbf{p}, \hat{\mathbf{p}})$ với :eqref:`eq_l_cross_entropy`, mất mát trên từng mẫu $l(\mathbf{y}, \hat{\mathbf{y}}) = H(\mathbf{y}, \hat{\mathbf{y}})$ theo đúng nghĩa đen là entropy chéo giữa phân phối nhãn thực nghiệm $\mathbf{y}$ và phân phối dự đoán $\hat{\mathbf{y}}$. Đáng quý hơn nữa, khi một đầu vào tự thân đã mơ hồ, chẳng hạn một bức ảnh mờ có $60\%$ khả năng là áo sơ mi và $40\%$ khả năng là áo phông, bất đẳng thức Gibbs bảo đảm rằng mất mát entropy chéo kỳ vọng đạt cực tiểu duy nhất khi mô hình báo cáo đúng xác suất đã hiệu chuẩn $(0.6, 0.4)$ thay vì đưa ra một phỏng đoán quá tự tin.

<!--en:59a25acf-->
## Độ chính xác và độ tự tin

<!--en:0fc2b5f0-->
### Tỷ lệ lỗi

<!--en:a41b981a-->
Mặc dù chúng ta đánh giá các bộ phân loại bằng *độ chính xác* (hoặc *tỷ lệ lỗi* $= 1 - \textrm{accuracy}$), ta không thể huấn luyện mô hình bằng cách lấy đạo hàm trực tiếp trên lỗi 0–1. Hãy định nghĩa *lề* (margin) phân loại của một mẫu là logit của lớp thực trừ đi logit cạnh tranh cao nhất:

<!--en:4897186e-->
Bộ phân loại mắc lỗi ($m < 0$) hoặc dự đoán đúng ($m > 0$) theo một hàm bậc thang gián đoạn của $m$ (:numref:`fig_mdl-clf-margin-losses`) có đạo hàm bằng không tại mọi điểm khả vi, làm triệt tiêu hoàn toàn tín hiệu học cho hạ gradient. Entropy chéo thay hàm bậc thang phẳng đó bằng một hàm đại diện lồi, trơn và nghịch biến ngặt ($\log(1 + e^{-m})$ khi $q = 2$), đóng vai trò cận trên của lỗi 0–1 (khi đo theo đơn vị bit bằng cách chia cho $\log 2$) và cung cấp gradient khác không cho mọi mẫu.

<!--en:80eca7e9-->
![Lỗi phân loại 0–1 và hàm mất mát entropy chéo hai lớp (tính bằng bit, $\log_2(1 + e^{-m})$) theo lề phân loại $m = o_y - \max_{j \neq y} o_j$.](../img/mdl-clf-margin-losses.svg)

<!--en:0ae5391e-->
### Hiệu chuẩn và nhiệt độ

<!--en:10acf908-->
Hãy lưu ý một hệ quả của đường cong trơn trong :numref:`fig_mdl-clf-margin-losses`: entropy chéo tiếp tục giảm ngay cả sau khi $m > 0$ và quyết định phân loại đã chính xác. Nếu tập dữ liệu huấn luyện *khả tách tuyến tính*, nghĩa là tồn tại bộ $(\mathbf{W}, \mathbf{b})$ phân loại đúng mọi mẫu huấn luyện ($m^{(i)} > 0$ với mọi $i$), thì việc nhân $(\mathbf{W}, \mathbf{b})$ với bất kỳ hệ số tỷ lệ $c > 1$ nào cũng nhân mọi biên phân loại lên $c$ lần và đẩy mất mát huấn luyện tiến dần về không mà không có điểm dừng (Bài tập :exref:`ex_softmax-regression-separable`), ép toàn bộ xác suất dự đoán sát về $0$ và $1$ dù ranh giới quyết định không hề xê dịch.

<!--en:6c19b57a-->
Tổng quát hơn, việc co giãn mọi logit theo nghịch đảo của một *nhiệt độ* dương $T > 0$ trước khi đưa qua softmax,

<!--en:26c6de6a-->
sẽ làm sắc nhọn phân phối về dạng one-hot argmax khi $T \to 0$ và làm phẳng nó về phân phối đều $(1/q, \ldots, 1/q)$ khi $T \to \infty$ (:numref:`fig_mdl-clf-temperature`), trong khi vẫn giữ nguyên thứ hạng các logit (và do đó giữ nguyên độ chính xác của bộ phân loại). Xác suất dự đoán của mô hình đã huấn luyện có khớp với độ chính xác thực nghiệm hay không (*hiệu chuẩn*) là một câu hỏi thực nghiệm mà ta sẽ kiểm chứng trên tập dữ liệu tách riêng trong :numref:`sec_classification`.

<!--en:fca0e31e-->
![Xác suất softmax ứng với bộ logit $\mathbf{o} = (1.0, 2.2, 0.3)$ tại ba mức nhiệt độ: $T = 0.25$ (nhọn), $T = 1$ (softmax tiêu chuẩn) và $T = 4$ (gần như phân phối đều).](../img/mdl-clf-temperature.svg)

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3462b89d-->
Hồi quy softmax dự đoán các hạng mục rời rạc không thứ tự bằng cách tính một logit affine cho mỗi lớp, $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$, rồi chuẩn hóa chúng thành các xác suất $\hat{y}_j = \exp(o_j)/\sum_k \exp(o_k)$, qua đó phân hoạch không gian đầu vào thành các miền quyết định đa diện lồi giới hạn bởi những siêu phẳng. Vì toán tử softmax chỉ phụ thuộc vào hiệu từng cặp logit $o_i - o_j = \log(\hat{y}_i/\hat{y}_j)$, nó bất biến trước mọi phép dịch đồng nhất trên $\mathbf{o}$ và thu gọn về hồi quy logistic nhị phân khi $q = 2$. Cực đại hóa hàm hợp lý phạm trù của các nhãn mục tiêu one-hot $\mathbf{y}$ dẫn đến hàm mất mát entropy chéo lồi $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$, một cận trên trơn của lỗi phân loại 0–1 mà gradient theo các logit rút gọn về phần dư $\hat{\mathbf{y}} - \mathbf{y}$. Chia các logit cho nhiệt độ $T > 0$ giúp điều chỉnh độ tự tin của dự đoán giữa phép chọn argmax tất định và phân phối đều mà không làm thay đổi thứ hạng lớp hay độ chính xác.

<!--en:2294243a-->
## Bài tập

<!--en:82caaca3-->
1. **Softmax và sigmoid.** Theo :eqref:`eq_softmax_to_sigmoid`, hồi quy logistic chính là hồi quy softmax với hai lớp sau khi lược bỏ một logit dư thừa. Một đồng nghiệp chuyển cho bạn mô hình logistic đã khớp $P(y = 1 \mid x) = \sigma(\hat\beta_0 + \hat\beta_1 x)$ với $\hat\beta_0 = 2$ và $\hat\beta_1 = -1$.
    1. Hãy đặc trưng hóa tất cả các bộ hệ số softmax hai lớp $(w_1, b_1)$ và $(w_2, b_2)$ cho dự đoán trùng khít với mô hình logistic trên với mọi $x$, đồng thời xác định cặp hệ số thỏa $o_2 \equiv 0$.
    1. Hãy chứng minh rằng thuật toán hạ gradient trên hàm mất mát entropy chéo của mô hình softmax hai lớp không bao giờ làm thay đổi $w_1 + w_2$ hay $b_1 + b_2$. Giả sử hạ gradient xuất phát từ $w_1 = w_2 = b_1 = b_2 = 0$ trên tập dữ liệu huấn luyện của người đồng nghiệp và hội tụ tới bộ hệ số tái tạo mô hình logistic đó. Hãy xác định cặp hệ số mà thuật toán hội tụ tới.

    *Phỏng theo James, Witten, Hastie và Tibshirani, [An Introduction to Statistical Learning](https://www.statlearning.com/), Bài tập 4.12.*

<!--en:727f8afa-->
1. **Ma trận Hesse của softmax.** Như trong :numref:`subsec_softmax_and_derivatives`, hãy viết hàm mất mát entropy chéo dưới dạng hàm theo các logit, $l(\mathbf{y}, \mathbf{o}) = g(\mathbf{o}) - \mathbf{y}^\top \mathbf{o}$ với $g(\mathbf{o}) = \log \sum_k \exp(o_k)$.
    1. Hãy tính ma trận Hesse $\partial^2_{\mathbf{o}}\, l(\mathbf{y}, \mathbf{o})$ và chứng minh rằng ma trận này không phụ thuộc vào $\mathbf{y}$.
    1. Gọi $\mathbf{e}_Y$ là vector one-hot của lớp $Y$ được rút từ phân phối $\mathrm{softmax}(\mathbf{o})$. Hãy tính ma trận hiệp phương sai của $\mathbf{e}_Y$ và chứng minh rằng nó bằng đúng ma trận Hesse ở bước trước.
    1. Từ đó hãy kết luận rằng $g$ là hàm lồi và hàm mất mát entropy chéo lồi theo các logit.
   :exlabel:`ex_softmax-regression-hessian`

<!--en:9bc244ce-->
1. **Mô hình Bradley–Terry.** [Mô hình Bradley–Terry](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model) :cite:`Bradley.Terry.1952` sử dụng mô hình logistic để nắm bắt thị hiếu lựa chọn. Một người dùng khi chọn giữa táo và cam sẽ chọn từng món với xác suất cho bởi hàm softmax của hai điểm số $o_{\textrm{apple}}$ và $o_{\textrm{orange}}$. Bây giờ ta thêm một lựa chọn mặc định là không chọn món nào, với điểm số cố định $o_{\textrm{none}} = 0$.
    1. Hãy xác định xem việc cộng cùng một hằng số vào $o_{\textrm{apple}}$ và $o_{\textrm{orange}}$ có làm thay đổi xác suất lựa chọn hay không, trước hết trong trường hợp không có lựa chọn mặc định rồi đến trường hợp có lựa chọn mặc định. Hãy kết luận những điểm số nào có thể được xác định từ các lựa chọn quan sát được trong từng mô hình.
    1. Hãy so sánh tỷ số $P(\textrm{apple}) / P(\textrm{orange})$ khi có và khi không có lựa chọn mặc định. Hãy mô tả một tình huống lựa chọn thực tế mà người dùng sẽ không giữ cố định tỷ số này.

<!--en:7e67f4b0-->
1. **Hàm log-sum-exp.** Hàm $\mathrm{lse}(a, b) = \log(\exp(a) + \exp(b))$ là hàm log-sum-exp trong :numref:`subsec_softmax_and_derivatives` với hai đối số, do đó gradient của nó chính là hàm softmax của $(a, b)$.
    1. Hãy chứng minh rằng
       $$\max(a, b) < \mathrm{lse}(a, b) \leq \max(a, b) + \log 2,$$
       với dấu bằng ở vế phải xảy ra khi và chỉ khi $a = b$, đồng thời chỉ ra rằng khoảng cách tới $\max(a, b)$ có thể nhỏ tùy ý. Gợi ý: không mất tính tổng quát, hãy đặt $b = 0$ và $a \geq 0$.
    1. Hãy chứng minh rằng với mọi $\lambda > 0$,
       $$\max(a, b) < \lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \leq \max(a, b) + \lambda^{-1} \log 2,$$
       và kết luận rằng $\lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \to \max(a, b)$ khi $\lambda \to \infty$.
    1. Hãy xây dựng một hàm cực tiểu trơn tương tự.
    1. Hãy mở rộng định nghĩa cùng cả hai cận cho $q$ số thực, chứng minh rằng khoảng cách tới $\max_i a_i$ không vượt quá $\log q$.
   :exlabel:`ex_softmax-regression-realsoftmax`

<!--en:d05ef142-->
1. **Nhiệt độ.** Đặt $P = \mathrm{softmax}(\mathbf{o})$ và gọi phân phối ở nhiệt độ $T$ là $\mathrm{softmax}(\mathbf{o}/T)$. Giả sử ta chọn một phân phối khác $Q$ thỏa $Q(i) \propto P(i)^\alpha$ với $\alpha > 0$.
    1. Giá trị $\alpha$ nào tương ứng với việc nhân đôi nhiệt độ? Giá trị nào tương ứng với việc giảm một nửa nhiệt độ?
    1. Giả sử có đúng $s$ logit trong số $q$ logit cùng đạt giá trị lớn nhất. Hãy tìm giới hạn của $\mathrm{softmax}(\mathbf{o}/T)$ khi $T \to 0$.
    1. Đặt $\bar{o} = \frac{1}{q}\sum_j o_j$ là trung bình cộng các logit. Hãy chứng minh rằng khi $T$ lớn,
       $$\mathrm{softmax}(\mathbf{o}/T)_i = \frac{1}{q} + \frac{o_i - \bar{o}}{qT} + O(T^{-2}).$$
    1. Kỹ thuật co giãn theo nhiệt độ khớp một tham số $T$ duy nhất bằng cách cực tiểu hóa entropy chéo trên một tập dữ liệu tách riêng trong khi giữ cố định các logit của bộ phân loại. Hãy chứng minh rằng entropy chéo này là hàm lồi theo $\beta = 1/T$, nhờ đó bài toán khớp tham số trở thành bài toán lồi một chiều. Gợi ý: sử dụng tính lồi của hàm $g$ trong Bài tập :exref:`ex_softmax-regression-hessian`.
   :exlabel:`ex_softmax-regression-temperature`

<!--en:16f1b8ea-->
1. **Dữ liệu khả tách.** ● Giả sử tồn tại bộ tham số $(\mathbf{W}, \mathbf{b})$ phân loại đúng mọi mẫu huấn luyện mà không có trường hợp hòa điểm: trên từng mẫu, logit của lớp thực lớn hơn ngặt mọi logit khác. Xét bộ tham số đã nhân tỷ lệ $(c\mathbf{W}, c\mathbf{b})$ với $c > 0$.
    1. Hãy chứng minh rằng mất mát entropy chéo của mọi mẫu huấn luyện giảm ngặt khi $c$ tăng và tiến về $0$ khi $c \to \infty$.
    1. Hãy kết luận rằng mất mát huấn luyện không có điểm cực tiểu và mọi dãy tham số có mất mát huấn luyện tiến về $0$ đều có chuẩn không bị chặn.
    1. Hãy cộng thêm số hạng phạt suy giảm trọng số của :numref:`sec_weight_decay`, áp dụng cho cả trọng số lẫn hệ số điều chỉnh là $\frac{\lambda}{2}(\|\mathbf{W}\|^2 + \|\mathbf{b}\|^2)$ với $\lambda > 0$, vào hàm mất mát huấn luyện. Hãy chứng minh rằng hàm mất mát có phạt này tồn tại điểm cực tiểu.
   :exlabel:`ex_softmax-regression-separable`

<!--en:8b1b1974-->
1. **Sai số bình phương trên xác suất.** Thay vì dùng entropy chéo, ta có thể khớp các xác suất dự đoán với nhãn one-hot bằng hàm mất mát bình phương $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|^2$.
    1. Hãy chứng minh rằng các đạo hàm riêng của hàm softmax có dạng $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}(j = k) - \hat{y}_j)$, rồi dùng chúng để tính gradient của mất mát bình phương theo các logit.
    1. Với bài toán hai lớp, hãy viết cả hai hàm mất mát theo lề phân loại $m$ và tính đạo hàm của chúng theo $m$. Hãy chỉ ra rằng khi $m \to -\infty$, tức đối với một sai lầm đầy tự tin, đạo hàm của mất mát bình phương tiến về 0 trong khi đạo hàm của entropy chéo tiến về $-1$.
    1. Hãy giải thích ý nghĩa của sự khác biệt này đối với một mô hình bắt đầu quá trình huấn luyện bằng những dự đoán sai nhưng rất tự tin.

<!--en:737c4e99-->
1. [code] **Thủ thuật Gumbel-max.** ● Giả sử một nhãn sinh ra bằng cách cộng nhiễu độc lập vào mọi logit rồi chọn lớp có điểm số sau nhiễu lớn nhất, $y = \operatorname*{argmax}_i \, (o_i + \gamma_i)$. Nhiễu Gauss dẫn tới mô hình probit mà xác suất các lớp không có dạng đóng; tuy nhiên có một phân phối nhiễu khác tái tạo chính xác xác suất softmax. Giả sử $\gamma_1, \ldots, \gamma_q$ được rút độc lập và cùng phân phối từ [phân phối Gumbel](https://en.wikipedia.org/wiki/Gumbel_distribution) chuẩn có hàm phân phối tích lũy $P(\gamma \leq z) = \exp(-\exp(-z))$.
    1. Hãy chứng minh rằng $P(o_k + \gamma_k \leq z) = \exp(-\exp(o_k)\exp(-z))$.
    1. Hãy chứng minh rằng $P\left(\operatorname{argmax}_i \, (o_i + \gamma_i) = k\right) = \mathrm{softmax}(\mathbf{o})_k$. Gợi ý: lấy điều kiện theo giá trị của $o_k + \gamma_k$ và đổi biến $u = \exp(-z)$.
    1. Hãy kết luận rằng phép co giãn nhiễu $\gamma_i \mapsto T\gamma_i$ sẽ lấy mẫu từ phân phối $\mathrm{softmax}(\mathbf{o}/T)$.
    1. Hãy kiểm chứng kết quả bằng thực nghiệm số: với $\mathbf{o} = (1.0, 2.2, 0.3)$ và $T \in \{0.25, 1, 4\}$, hãy rút $10^5$ mẫu của $\operatorname{argmax}_i (o_i + T\gamma_i)$ và xác nhận rằng tần suất xuất hiện các nhãn khớp với $\mathrm{softmax}(\mathbf{o}/T)$ trong phạm vi sai số Monte Carlo.
   :exlabel:`ex_softmax-regression-gumbel-max-trick`

<!--en:50084103-->
[Thảo luận](https://d2l.discourse.group/t/46)

<!--en:36f0b13e-->
Hồi quy softmax: mô hình tuyến tính cho xác suất phạm trù<br>**biểu diễn one-hot · logit affine · softmax · bất biến dịch · entropy chéo · gradient $\hat{\mathbf{y}} - \mathbf{y}$ · nhiệt độ**

<!--en:51e06648-->
::: {.slide title="Vì sao hồi quy vô hướng thất bại trên các hạng mục không thứ tự"}

<!--en:d152545d-->
[Động lực và cơ chế thất bại]{.kicker}

<!--en:030ddbb0-->
Phân loại ảnh trang phục vào $q = 10$ hạng mục không thứ tự bằng hồi quy vô hướng liên tục sẽ sụp đổ ngay lập tức:

<!--en:1e6a103a-->
- **Thứ tự khoảng cách tùy tiện:** Dự đoán $\hat{y} = 5.5$ đặt bức ảnh nằm giữa áo khoác ($5$) và xăng-đan ($6$), áp đặt một trật tự số học giả tạo.

<!--en:1f91e0b4-->
- **Mức phạt sai số bình phương bị méo mó:** Dưới hàm $\frac{1}{2}(\hat{y} - y)^2$, nhầm áo phông ($1$) thành bốt cổ thấp ($10$) chịu phạt gấp $(10 - 1)^2 = 81\times$ so với nhầm thành quần dài ($2$).

<!--en:f8880c0c-->
- **Nhu cầu về phân phối đã hiệu chuẩn:** Các quyết định ở bước sau đòi hỏi một vector xác suất đầy đủ $\hat{\mathbf{y}} \in \Delta^q$ trên toàn bộ $q$ lớp ứng viên.

<!--en:cf1d8eda-->
::: {.slide title="Biểu diễn one-hot mô tả các hạng mục như những phân phối"}

<!--en:6aeaf080-->
[Biểu diễn mục tiêu]{.kicker}

<!--en:7633bef6-->
Xét một ảnh đa cấp xám kích thước $2 \times 2$ gồm bốn đặc trưng điểm ảnh $(x_1, x_2, x_3, x_4)$ và $q = 3$ lớp gồm mèo ($1$), gà ($2$) và chó ($3$):

<!--en:8ff99205-->
- **Vector nhãn one-hot:** Mã hóa lớp $y \in \{1, \ldots, q\}$ thành $\mathbf{y} \in \{0, 1\}^q$ với $y_y = 1$ và bằng $0$ ở các vị trí khác: mèo $(1, 0, 0)$, gà $(0, 1, 0)$, chó $(0, 0, 1)$.

<!--en:4014c6b7-->
- **Các đỉnh đơn hình đối xứng:** Mọi cặp hạng mục phân biệt đều cách nhau đúng khoảng cách Euclid $\|\mathbf{e}_i - \mathbf{e}_j\|_2 = \sqrt{2}$, loại bỏ mọi thứ tự nhân tạo.

<!--en:4dc9e57d-->
- **Quy ước bộ nhớ:** Toán học viết vector one-hot $\mathbf{y} \in \{0, 1\}^q$; mã nguồn chỉ lưu chỉ số nguyên $y \in \{0, \ldots, q-1\}$ trong bộ nhớ $O(1)$.

<!--en:28932788-->
::: {.slide title="Một điểm số affine (logit) cho mỗi lớp ứng viên"}

<!--en:21279914-->
[Tầng tuyến tính]{.kicker}

<!--en:d750184d-->
Hồi quy softmax gán cho mỗi lớp $j \in \{1, \ldots, q\}$ một vector trọng số $\mathbf{w}_j \in \mathbb{R}^d$ và hệ số điều chỉnh $b_j \in \mathbb{R}$ riêng:

<!--en:a0a2f725-->
- **Điểm số lớp chưa chuẩn hóa (logit):** Với đầu vào $\mathbf{x} \in \mathbb{R}^d$, lớp $j$ nhận điểm số affine $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$.

<!--en:db0b14f8-->
- **Dạng ma trận:** Xếp các cột $\mathbf{w}_j$ thành $\mathbf{W} \in \mathbb{R}^{d \times q}$ và hệ số điều chỉnh thành $\mathbf{b} \in \mathbb{R}^q$ cho ta:
  $$\mathbf{o} = \mathbf{W}^\top \mathbf{x} + \mathbf{b}$$

<!--en:45cff44f-->
- **Số lượng tham số:** Ảnh kích thước $2\times 2$ ($d=4, q=3$) dùng $4\times 3 + 3 = 15$ tham số; ảnh Fashion-MNIST kích thước $28\times 28$ ($d=784, q=10$) dùng $7{,}840 + 10 = 7{,}850$ tham số.

<!--en:051da6b3-->
::: {.slide title="Toán tử softmax ánh xạ các logit sang xác suất"}

<!--en:2c199c46-->
[Chuẩn hóa xác suất]{.kicker}

<!--en:3cedb8df-->
Toán tử **softmax** lấy hàm mũ của từng logit rồi chia cho tổng phân hoạch của chúng:

<!--en:0b0aa5ec-->
- **Ví dụ tính cụ thể:** Bộ logit $\mathbf{o} = (1.0, 2.2, 0.3)$ qua hàm mũ thành $(2.72, 9.03, 1.35)$ (tổng $13.09$), cho ra $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$.

<!--en:16ee7dbc-->
- **Thuộc đơn hình hợp lệ và bảo toàn thứ tự:** Mọi $\hat{y}_j \in (0, 1)$, $\sum_j \hat{y}_j = 1$ và $\operatorname{argmax}_j \hat{y}_j = \operatorname{argmax}_j o_j$.

<!--en:e1392bd8-->
::: {.slide title="Tính bất biến dịch và tỷ số log-odds"}

<!--en:c0b4c506-->
[Tính chất cấu trúc của softmax]{.kicker}

<!--en:172408ed-->
Hàm mũ biến các phép dịch cộng tính thành một thừa số chung tự triệt tiêu:

<!--en:0af42c52-->
- **Hiệu hai logit là tỷ số log-odds:** $o_i - o_j = \log(\hat{y}_i / \hat{y}_j)$, nên gà ($2.2$) so với mèo ($1.0$) có tỷ lệ cược $e^{1.2} \approx 3.3\times$.

<!--en:830d2ff2-->
- **Chốt chặn chống tràn trên:** Trừ đi $c = \max_k o_k$ giữ mọi số mũ $\le 0$, ngăn lỗi tràn trên trong `float32` ($o > 88.7$).

<!--en:fc9c5e25-->
::: {.slide title="Softmax hai lớp thu gọn về hồi quy logistic"}

<!--en:59cb1be9-->
[Liên hệ với phân loại nhị phân]{.kicker}

<!--en:295d155f-->
Khi $q = 2$, tính bất biến dịch kéo theo hai xác suất chỉ phụ thuộc vào hiệu vô hướng $o = o_1 - o_2$:

<!--en:4cd53c4e-->
- **Tương đương với hàm sigmoid logistic:** Khi đó $\sigma(o) = (1 + e^{-o})^{-1}$ và $\hat{y}_2 = 1 - \hat{y}_1 = \sigma(-o)$.

<!--en:5e011d26-->
- **Tham số hóa dư thừa:** Các tham số $(\mathbf{w}_1, b_1), (\mathbf{w}_2, b_2)$ gộp lại thành một vector hiệu duy nhất $(\mathbf{w}_1 - \mathbf{w}_2, b_1 - b_2)$ với tỷ số log-odds $o = \log(\hat{y}_1 / \hat{y}_2)$.

<!--en:b9f2713f-->
::: {.slide title="Vector hóa softmax trên toàn bộ minibatch"}

<!--en:aea699a2-->
[Công thức ma trận theo batch]{.kicker}

<!--en:05d61d2a-->
Trong mã nguồn, ta xử lý một minibatch gồm $n$ mẫu với $d$ đặc trưng chỉ bằng một phép nhân GEMM duy nhất nối tiếp bởi softmax theo từng hàng:

<!--en:3db3eec2-->
- **Kích thước tensor:** $\mathbf{X} \in \mathbb{R}^{n \times d}$ nhân với $\mathbf{W} \in \mathbb{R}^{d \times q}$ cộng $\mathbf{b} \in \mathbb{R}^{1 \times q}$ phát rộng sinh ra $\mathbf{O} \in \mathbb{R}^{n \times q}$.

<!--en:40a5e5f4-->
- **Chuẩn hóa theo từng hàng:** Chia mỗi hàng $i$ cho tổng phân hoạch của riêng hàng đó $\sum_{k=1}^q \exp(O_{ik})$ (`axis=1, keepdims=True`).

<!--en:eca08435-->
::: {.slide title="Hình học của các miền quyết định softmax"}

<!--en:a376ac07-->
[Ranh giới quyết định tuyến tính]{.kicker}

<!--en:2387ae60-->
Vì softmax bảo toàn thứ tự logit nên lớp $j$ chiến thắng tại mọi nơi thỏa $o_j \ge o_k$ với mọi $k \neq j$:

<!--en:9a9bdfdf-->
- **Giao của các nửa không gian:** Điều kiện $o_j \ge o_k$ khai triển thành $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \ge 0$, nên mỗi miền quyết định là một **khối đa diện lồi** có mặt phẳng tạo bởi giao của $q - 1$ nửa không gian.

<!--en:fec20a2a-->
- **Ranh giới siêu phẳng theo từng cặp:** Hai lớp lân cận $j$ và $k$ tiếp giáp dọc theo siêu phẳng nơi hai logit bằng nhau ($o_j = o_k$).

<!--en:cf1fd0c7-->
- **Giả định phạm vi:** Các đầu ra softmax cạnh tranh nhau giả định các lớp *loại trừ lẫn nhau và không có thứ tự* (bài toán đa nhãn dùng các hàm sigmoid nhị phân độc lập cho từng nhãn).

<!--en:215f86e4-->
::: {.slide title="Ước lượng hợp lý cực đại dẫn tới hàm mất mát entropy chéo"}

<!--en:8661b186-->
[Thiết lập hàm mất mát xác suất]{.kicker}

<!--en:979f3d60-->
Đối log hợp lý của việc quan sát thấy lớp thực $y$ (vector one-hot $\mathbf{y} \in \{0, 1\}^q$) dưới mô hình $\hat{y}_j = P(y = j \mid \mathbf{x})$ chính là **hàm mất mát entropy chéo**:

<!--en:f5b7b7f0-->
- **Hành vi tại biên:** $l \to 0$ khi $\hat{y}_y \to 1$ và phân kỳ tới $+\infty$ khi $\hat{y}_y \to 0$, phạt nặng các sai lầm quá tự tin.

<!--en:e0363296-->
- **Ví dụ cụ thể trên $(0.21, 0.69, 0.10)$:** Nhãn thực là gà ($y = 2$) chịu mất mát $-\log 0.69 \approx 0.37\text{ nats}$; nhãn thực là chó ($y = 3$) nhảy vọt gấp sáu lần lên $-\log 0.10 \approx 2.30\text{ nats}$.

<!--en:53e48b49-->
::: {.slide title="Vì sao sai số bình phương thất bại trên xác suất softmax"}

<!--en:cf6aff1d-->
[Cạm bẫy tối ưu hóa: triệt tiêu gradient ở các sai lầm nghiêm trọng]{.kicker}

<!--en:c06df28a-->
Cực tiểu hóa sai số bình phương $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ trên đầu ra softmax bị đình trệ ngay tại những sai lầm đầy tự tin:

<!--en:430d20bf-->
- **Bão hòa ma trận Jacobi của softmax:** Vì $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}_{j=k} - \hat{y}_j)$ mang thừa số $\hat{y}_k$, bất kỳ lớp nào có $\hat{y}_y \to 0$ đều có đạo hàm theo logit tiến về không.

<!--en:0fe7cb75-->
- **Hàm log khử hàm exp trong entropy chéo:** Với lề hai lớp $m = o_y - o_{\text{other}} \ll 0$, gradient của mất mát bình phương $-2\sigma(m)(1-\sigma(m))^2 \to 0$, trong khi gradient của entropy chéo $-(1-\sigma(m)) \to -1$ duy trì trọn vẹn lực kéo phục hồi cỡ đơn vị.

<!--en:80ede376-->
::: {.slide title="Dạng log-sum-exp và gradient phần dư"}

<!--en:b583b4e5-->
[Biến đổi gradient chính xác]{.kicker}

<!--en:e005eb53-->
Viết trực tiếp entropy chéo theo các logit $\mathbf{o}$ thông qua hàm **log-sum-exp**:

<!--en:7c84373d-->
Lấy đạo hàm theo $o_j$ cho ra chính xác vector phần dư:

<!--en:9da05788-->
- **Dự đoán trừ quan sát:** Với $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$ và nhãn thực là gà $\mathbf{y} = (0, 1, 0)$, $\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$ đẩy điểm lớp gà tăng lên và dìm điểm các lớp đối thủ theo đúng tỷ lệ.

<!--en:6e109b2e-->
::: {.slide title="Gradient theo trọng số và tính lồi toàn cục"}

<!--en:65b1925a-->
[Quy tắc dây chuyền tới tham số]{.kicker}

<!--en:d907fa48-->
Lan truyền ngược qua $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ cho ta gradient tham số trên minibatch:

<!--en:690f32bf-->
- **Dịch chuyển khuôn mẫu:** Với một mẫu đơn lẻ $\mathbf{x}$, đại lượng $-\nabla_{\mathbf{w}_j} l = (y_j - \hat{y}_j)\mathbf{x}$ kéo khuôn mẫu của lớp thực $\mathbf{w}_y$ về phía $\mathbf{x}$ và đẩy các khuôn mẫu đối thủ $\mathbf{w}_{j \neq y}$ ra xa.

<!--en:6533be40-->
- **Tính lồi toàn cục:** Ma trận Hesse theo logit $\nabla^2_{\mathbf{o}}\, l = \mathrm{diag}(\hat{\mathbf{y}}) - \hat{\mathbf{y}}\hat{\mathbf{y}}^\top \succeq \mathbf{0}$ là một ma trận hiệp phương sai phạm trù, giúp $L(\mathbf{W}, \mathbf{b})$ lồi toàn cục.

<!--en:07b3daa1-->
::: {.slide title="Góc nhìn lý thuyết thông tin: độ bất ngờ, entropy và KL"}

<!--en:aada7e2a-->
[Vì sao gọi là entropy chéo]{.kicker}

<!--en:88616b71-->
Trong lý thuyết thông tin của Shannon, một biến cố có xác suất $p$ mang **độ bất ngờ** bằng $-\log p$:

<!--en:fa1a23c8-->
- **Phân rã thành entropy cộng phân kỳ KL:**
  $$H(\mathbf{p}, \hat{\mathbf{p}}) = -\sum_{j=1}^q p_j \log \hat{p}_j = H(\mathbf{p}) + D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}})$$

<!--en:6f00544a-->
- **Bất đẳng thức Gibbs ($D_{\mathrm{KL}} \ge 0$):** Vì $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = 0 \iff \hat{\mathbf{p}} = \mathbf{p}$, entropy chéo kỳ vọng đạt cực tiểu duy nhất khi xác suất dự đoán trùng khít phân phối có điều kiện thực $\hat{\mathbf{p}} = \mathbf{p}$ (quy tắc chấm điểm chuẩn xác).

<!--en:6dd172eb-->
::: {.slide title="Entropy chéo làm hàm đại diện trơn cho lỗi 0–1"}

<!--en:4912f6ba-->
[Độ chính xác so với huấn luyện khả vi]{.kicker}

<!--en:72cb2216-->
Định nghĩa **lề** phân loại của một mẫu là logit của lớp thực trừ đi logit cạnh tranh cao nhất, $m = o_y - \max_{j \neq y} o_j$:

<!--en:31c11dd5-->
- **Lỗi 0–1 không khả vi:** Bộ phân loại sai khi $m < 0$ và đúng khi $m > 0$. Hàm bậc thang này có đạo hàm bằng $0$ tại mọi nơi đạo hàm tồn tại, không cung cấp tín hiệu gradient.

<!--en:011d2bcb-->
- **Cận trên lồi:** Entropy chéo hai lớp tính theo bit, $\log_2(1 + e^{-m})$, là cận trên lồi, trơn và nghịch biến ngặt của lỗi $0\text{--}1$.

<!--en:950c63bb-->
- **Cận số lỗi:** Mỗi mẫu bị phân loại sai ($m \le 0$) phải chịu ít nhất $\log 2 \approx 0.693\text{ nats}$ ($1\text{ bit}$) mất mát entropy chéo.

<!--en:e9b79c77-->
::: {.slide title="Dữ liệu khả tách, trọng số không bị chặn và nhiệt độ"}

<!--en:e803cd61-->
[Độ tự tin so với ranh giới quyết định]{.kicker}

<!--en:00b8df06-->
Vì entropy chéo tiếp tục giảm khi $m > 0$, việc cực tiểu hóa nó đẩy xác suất dự đoán sát về $0$ và $1$ ngay cả khi mọi quyết định phân loại đều đã đúng:

<!--en:48caf8af-->
- **Trọng số tăng vọt trên dữ liệu khả tách tuyến tính:** Nếu $(\mathbf{W}, \mathbf{b})$ phân loại đúng mọi điểm huấn luyện ($m^{(i)} > 0$), phép nhân $(c\mathbf{W}, c\mathbf{b})$ với $c \to \infty$ kéo mất mát về $0$ không giới hạn trong khi ranh giới quyết định đứng yên; suy giảm trọng số ($\frac{\lambda}{2}\|\mathbf{W}\|_F^2$) khôi phục lại điểm cực tiểu hữu hạn.

<!--en:2ab1d826-->
- **Co giãn theo nhiệt độ:** Chia các logit cho $T > 0$ trước khi qua softmax:
  $$\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T)$$
  làm nhọn phân phối về argmax khi $T \to 0$ và làm phẳng về $(1/q, \ldots, 1/q)$ khi $T \to \infty$ mà không làm đổi $\operatorname{argmax}_j o_j$ hay độ chính xác.

<!--en:a7ef2c68-->
::: {.slide title="Kiểm tra khái niệm: tính bất biến của softmax và entropy chéo"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:289f582b-->
Hãy giải ba câu hỏi sau dựa trên các tính chất của softmax và entropy chéo:

<!--en:f8c9cf28-->
1. **Tính bất biến dịch:** Biết $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$ vì $e^2 \approx 7.39$, hỏi $\mathrm{softmax}(102, 100, 100)$ bằng bao nhiêu và lớp $1$ có xác suất cao gấp mấy lần lớp $2$?

<!--en:99d4cc00-->
2. **Hiệu chuẩn trung thực (bất đẳng thức Gibbs):** Đối với những bức ảnh mơ hồ có $60\%$ số lần là áo sơ mi và $40\%$ số lần là áo phông, dự báo hằng số nào đạt entropy chéo kỳ vọng thấp hơn: $(0.6, 0.4)$ hay $(0.9, 0.1)$?

<!--en:bd9181db-->
3. **Cận lỗi từ hàm đại diện:** Nếu bộ phân loại đạt mất mát entropy chéo trung bình bằng $0.10\text{ nats}$ trên $60{,}000$ ảnh huấn luyện, nó có thể phân loại sai tối đa bao nhiêu ảnh huấn luyện?

<!--en:19bc6c25-->
**Đáp án:** **(1)** Trừ $100$ ở mọi logit cho $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$, với tỷ số $e^{102-100} = e^2 \approx 7.39$. **(2)** Dự báo $(0.6, 0.4)$ đạt $H(\mathbf{p}) = -0.6\log 0.6 - 0.4\log 0.4 \approx 0.67\text{ nats}$, tốt hơn $(0.9, 0.1)$ ở mức $-0.6\log 0.9 - 0.4\log 0.1 \approx 0.98\text{ nats}$. **(3)** Tổng mất mát là $60{,}000 \times 0.10 = 6{,}000\text{ nats}$, mà mỗi sai lầm ($m \le 0$) tốn ít nhất $\log 2 \approx 0.693\text{ nats}$, nên có tối đa $6{,}000 / 0.693 \approx 8{,}656$ lỗi ($14.4\%$).

<!--en:a25aa511-->
::: {.slide title="Tóm tắt: các ý chính về hồi quy softmax"}

<!--en:27de615d-->
[Tóm tắt mục]{.kicker}

<!--en:4a627f54-->
| Khái niệm | Dạng toán học | Tính chất chính / vai trò thực tiễn |

<!--en:3096746b-->
| **Nhãn mục tiêu one-hot** | $\mathbf{y} \in \{0, 1\}^q,\; y_y = 1,\; \sum_j y_j = 1$ | Đặt mọi cặp lớp cách đều nhau một khoảng $\sqrt{2}$; phân phối phạm trù hợp lệ |

<!--en:e01156b6-->
| **Logit affine theo batch** | $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$ | $d \cdot q + q$ tham số ($7{,}850$ trên Fashion-MNIST); ranh giới là các siêu phẳng |

<!--en:d4656ee0-->
| **Toán tử softmax** | $\hat{y}_j = \exp(o_j) / \sum_{k=1}^q \exp(o_k)$ | Bảo toàn thứ tự ($\operatorname{argmax} \hat{y}_j = \operatorname{argmax} o_j$); bất biến dịch ($\mathrm{softmax}(\mathbf{o}+c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$) |

<!--en:7550af2d-->
| **Log-odds và giới hạn $q=2$** | $o_i - o_j = \log(\hat{y}_i / \hat{y}_j),\; \hat{y}_1 = \sigma(o_1 - o_2)$ | Hiệu hai logit là log-odds; softmax 2 lớp trùng với hồi quy logistic nhị phân |

<!--en:65d6bb54-->
| **Mất mát entropy chéo** | $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$ | Đối log hợp lý; lồi theo $(\mathbf{W}, \mathbf{b})$; chặn trên lỗi $0\text{--}1$ ($\ge \log 2$ khi dự đoán sai) |

<!--en:299a326f-->
| **Gradient logit và trọng số** | $\nabla_{\mathbf{o}} l = \hat{\mathbf{y}} - \mathbf{y},\; \nabla_{\mathbf{W}} L = \frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}}-\mathbf{Y})$ | Dự đoán trừ mục tiêu; không bị triệt tiêu ở các sai lầm tự tin (khác với sai số bình phương) |

<!--en:76b48bf1-->
| **Co giãn theo nhiệt độ** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T),\; T > 0$ | Điều chỉnh độ tự tin ($T \to 0$ argmax, $T \to \infty$ đều) mà không đổi nhãn dự đoán |
