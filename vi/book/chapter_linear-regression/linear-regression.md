<!--en:a44c40a3-->
# Hồi quy tuyến tính

<!--en:1fb08372-->
Giả sử bạn muốn ước tính giá bán của một ngôi nhà dựa vào diện tích sàn và tuổi công trình. Khác với phân loại vốn gán đầu vào cho một hạng mục rời rạc, *hồi quy* dự đoán một đại lượng số liên tục. Bài toán tìm quy tắc ánh xạ các đầu vào định lượng sang một đầu ra số học đã có lịch sử danh giá kéo dài hơn hai thế kỷ. Năm 1805, Adrien-Marie Legendre công bố *phương pháp bình phương tối thiểu* nhằm xác định quỹ đạo sao chổi từ các quan sát thiên văn có nhiễu :cite:`Legendre.1805`; bốn năm sau, Carl Friedrich Gauss đặt bình phương tối thiểu lên nền tảng lý thuyết xác suất khi đặt câu hỏi phân phối sai số đo đạc nào khiến nghiệm khớp bình phương tối thiểu trở thành nghiệm có khả năng xảy ra cao nhất, từ đó đi tới phân phối Gauss :cite:`Gauss.1809` (ông vốn đã dùng phương pháp này từ năm 1801 để định vị lại hành tinh lùn Ceres vừa mới phát hiện sau khi nó khuất sau ánh chói mặt trời).

<!--en:efe96852-->
Ngày nay, hồi quy vận hành mọi thứ từ chấm điểm rủi ro lâm sàng, dự báo nhu cầu cho tới nhánh dự đoán khung giới hạn trong các bộ phát hiện vật thể. Hơn thế nữa, *hồi quy tuyến tính* – nơi dự đoán là một tổ hợp affine của các đầu vào – giới thiệu hầu như mọi khái niệm cốt lõi của học sâu trong một bối cảnh đủ đơn giản để phân tích trọn vẹn bằng tay. Nhìn dưới dạng đồ thị tính toán, hồi quy tuyến tính là một nơ-ron nhân tạo đơn lẻ: một *tầng kết nối đầy đủ* có một nút đầu ra. Trong mục này, ta thiết lập mô hình cùng hàm mất mát bình phương, giải bài toán theo cả hướng giải tích qua hệ phương trình chuẩn lẫn hướng lặp qua *hạ gradient ngẫu nhiên theo minibatch* (bộ tối ưu hóa chủ lực của học sâu), đo chuẩn tốc độ các phép toán mảng vector hóa so với vòng lặp Python, đồng thời liên hệ hàm mất mát với ước lượng hợp lý cực đại dưới các phân phối nhiễu khác nhau.

<!--en:12b218dc-->
## Mô hình và hàm mất mát

<!--en:2d4aff8a-->
### Đặc trưng và nhãn

<!--en:aa614115-->
Để ước tính giá bán một ngôi nhà từ diện tích (tính bằng mét vuông) và tuổi nhà (tính bằng năm), ta thu thập một *tập dữ liệu huấn luyện* gồm các giao dịch trong quá khứ. Mỗi ngôi nhà trong hồ sơ đó là một *mẫu* (hay *điểm dữ liệu*). Đại lượng ta hướng tới dự đoán, ở đây là giá bán, được gọi là *nhãn* (hay *mục tiêu*), trong khi các thuộc tính đo đạc được làm căn cứ dự đoán (diện tích và tuổi nhà) được gọi là các *đặc trưng* (hay *hiệp biến*).

<!--en:09a4dd4d-->
Giả sử tập dữ liệu của chúng ta gồm $n$ mẫu. Ta đánh chỉ số chúng bởi $i \in \{1, \ldots, n\}$, ký hiệu $\mathbf{x}^{(i)} = (x_1^{(i)}, x_2^{(i)})^\top \in \mathbb{R}^2$ là vector đặc trưng của ngôi nhà $i^{\textrm{th}}$ và $y^{(i)} \in \mathbb{R}$ là giá bán quan sát được của ngôi nhà đó. Tổng quát hơn, khi mỗi mẫu được mô tả bởi $d$ đặc trưng thì $\mathbf{x}^{(i)} \in \mathbb{R}^d$, và toàn bộ tập dữ liệu là tập hợp các cặp $\{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$.

<!--en:80932ea8-->
### Mô hình tuyến tính

<!--en:c7eea090-->
Mọi phương pháp học có giám sát đều khởi đầu bằng một *lớp mô hình*: một họ hàm có tham số ánh xạ các đặc trưng sang dự đoán. Giả định tuyến tính đặt ra rằng đại lượng mục tiêu có thể xấp xỉ bằng tổng có trọng số của các đặc trưng cộng với một độ lệch hằng số:

<!--en:868111f1-->
Ở đây $w_{\textrm{area}}$ và $w_{\textrm{age}}$ là các *trọng số*, còn $b$ là *hệ số điều chỉnh* (bias, còn gọi là *hệ số dịch* hay *hệ số chặn*). Mỗi trọng số quy định mức ảnh hưởng cận biên của đặc trưng tương ứng – giá dự đoán thay đổi bao nhiêu khi tăng thêm một mét vuông diện tích sàn trong điều kiện giữ nguyên tuổi nhà – còn hệ số điều chỉnh $b$ neo giá trị dự đoán khi toàn bộ đặc trưng bằng không. Ngay cả khi không có ngôi nhà thực tế nào có diện tích bằng không, việc giữ lại $b$ vẫn hết sức thiết yếu: thiếu nó, mặt phẳng khớp buộc phải đi qua gốc tọa độ, thu hẹp nghiêm trọng họ hàm mà mô hình có thể biểu diễn. Nói chặt chẽ, :eqref:`eq_price-area` là một hàm *affine* theo các đặc trưng (một ánh xạ tuyến tính cộng với phép tịnh tiến hằng), dù cộng đồng học máy đều thống nhất gọi đây là mô hình tuyến tính.

<!--en:a2a0b3c9-->
Với $d$ đặc trưng, dự đoán $\hat{y}$ của mô hình (dấu mũ dùng để phân biệt giá trị ước lượng với nhãn quan sát thực tế $y$) có dạng

<!--en:0c9479d2-->
trong đó $\mathbf{w} = (w_1, \ldots, w_d)^\top \in \mathbb{R}^d$ gom toàn bộ trọng số thành một vector cột duy nhất. Bất cứ khi nào cần tính mô hình đồng loạt trên cả $n$ mẫu, ta xếp các vector đặc trưng $\mathbf{x}^{(i)}$ thành các hàng của *ma trận thiết kế* $\mathbf{X} \in \mathbb{R}^{n \times d}$ và xếp các dự đoán $\hat{y}^{(i)}$ thành vector cột $\hat{\mathbf{y}} \in \mathbb{R}^n$:

<!--en:4a372166-->
trong đó hệ số điều chỉnh vô hướng $b$ được cộng vào từng phần tử của $\mathbf{X}\mathbf{w}$ thông qua cơ chế lan truyền (:numref:`subsec_broadcasting`). :numref:`fig_linreg_design_matrix` minh họa kích thước của các thành phần tham gia. Việc tìm kiếm bộ dự đoán tuyến tính tốt nhất giờ đây quy về tìm bộ tham số $(\mathbf{w}, b) \in \mathbb{R}^d \times \mathbb{R}$ làm cho $\hat{\mathbf{y}}$ bám sát vector nhãn quan sát được $\mathbf{y} = (y^{(1)}, \ldots, y^{(n)})^\top$ nhất có thể. Ngay cả khi mối quan hệ thực sự giữa đặc trưng và nhãn chỉ xấp xỉ tuyến tính cũng như bị lẫn các yếu tố không đo được cùng nhiễu đo lường, mô hình tuyến tính vẫn thường xuyên mang lại một đường cơ sở nhanh, dễ diễn giải và cạnh tranh đáng ngạc nhiên.

<!--en:e6dfb56a-->
![Kích thước các thành phần trong $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, vẽ minh họa cho $n = 6$ mẫu và $d = 3$ đặc trưng. Mỗi hàng của $\mathbf{X}$ ứng với một mẫu và sinh ra một phần tử của $\hat{\mathbf{y}}$ (tô đậm); $\mathbf{w}$ chứa một trọng số cho mỗi cột, còn số vô hướng $b$ được lan truyền tới cả $n$ phần tử.](../img/mdl-linreg-design-matrix.svg)

<!--en:99405d98-->
### Hàm mất mát bình phương

<!--en:6bbf30e3-->
Trước khi có thể tìm bộ tham số tốt nhất, ta cần một thước đo định lượng cho biết bộ ứng viên $(\mathbf{w}, b)$ bất kỳ dự đoán lệch khỏi các nhãn quan sát tệ đến mức nào. Một *hàm mất mát* gán mức phạt không âm cho khoảng chênh lệch giữa dự đoán $\hat{y}$ và giá trị thực $y$, bằng không khi hai đại lượng trùng nhau. Đối với hồi quy, lựa chọn tiêu chuẩn là *sai số bình phương*:

<!--en:84734df4-->
Thừa số $\frac{1}{2}$ thuần túy mang tính tiện lợi hình thức: nó triệt tiêu thừa số $2$ rơi xuống khi lấy đạo hàm bậc hai, hoàn toàn không làm thay đổi vị trí điểm cực tiểu. Vì hiệu số $\hat{y}^{(i)} - y^{(i)}$ được bình phương lên, dự đoán cao hơn và thấp hơn có cùng độ lớn đều bị phạt đối xứng, trong khi các sai lệch lớn bị phạt nặng hơn hẳn các sai lệch nhỏ: dự đoán lệch đi $3$ đơn vị chịu mất mát gấp chín lần dự đoán lệch đi $1$ đơn vị. Về mặt hình học (:numref:`fig_fit_linreg`), mỗi phần dư $\hat{y}^{(i)} - y^{(i)}$ là khoảng cách thẳng đứng giữa điểm dữ liệu và đường hồi quy, còn $2\,l^{(i)}$ là diện tích hình vuông dựng trên đoạn thẳng đứng đó.

<!--en:be0f99a5-->
![Khớp một đường thẳng vào dữ liệu bằng cách cực tiểu hóa tổng bình phương các phần dư theo phương thẳng đứng.](../img/fit-linreg.svg)

<!--en:1f3914e9-->
Để chấm điểm $(\mathbf{w}, b)$ trên toàn bộ tập huấn luyện gồm $n$ mẫu, ta lấy trung bình cộng mất mát từng mẫu để lập nên *hàm mất mát* (hay *chi phí* / *hàm mục tiêu*) thực nghiệm:

<!--en:972a26e2-->
Việc chia cho $n$ đưa hàm mục tiêu về thang đo trên mỗi mẫu, nhờ đó khi nhân đôi quy mô tập dữ liệu thì độ lớn số học của mất mát cũng như gradient không bị nhân đôi theo. Huấn luyện mô hình đồng nghĩa với việc giải bài toán tối ưu hóa

<!--en:08c6aeae-->
Vì sai số bị bình phương lên, một dự đoán lệch đi $10$ chịu mức phạt gấp một trăm lần dự đoán lệch đi $1$, khiến chỉ một nhãn bị hỏng duy nhất cũng có thể chi phối toàn bộ nghiệm khớp. Để thấy mức độ nghiêm trọng của hiện tượng này, ta hãy đặt hai mươi điểm nằm trên đường thẳng $y = 2x$, làm hỏng một nhãn duy nhất thành $y^{(6)} = 10{,}000$ (giống như một lỗi gõ nhầm khi nhập liệu), rồi khớp đường thẳng đi qua gốc tọa độ $\hat{y} = wx$ theo hai cách: thứ nhất bằng nghiệm cực tiểu mất mát bình phương dạng đóng $w = \sum_i x^{(i)} y^{(i)} / \sum_i (x^{(i)})^2$, và thứ hai bằng cách cực tiểu hóa *sai số tuyệt đối trung bình* $\frac{1}{n}\sum_i |w x^{(i)} - y^{(i)}|$ trên một lưới mịn các hệ số góc ứng viên:

<!--en:5520ff09-->
Chỉ một điểm bị hỏng trong hai mươi điểm đã giật hệ số góc theo mất mát bình phương từ $2.00$ vọt thẳng lên $22.88$, trong khi hệ số góc theo sai số tuyệt đối không hề nhúc nhích khỏi $2.00$. Dưới mất mát bình phương, một sai số xấp xỉ $10{,}000$ áp đảo lực kéo gộp lại của toàn bộ mười chín điểm sạch; ngược lại, dưới sai số tuyệt đối, lực kéo của nó chỉ tăng tuyến tính nên mười chín điểm sạch dễ dàng thắng thế. Hành vi nào đáng mong muốn hơn còn tùy thuộc vào loại nhiễu ta dự kiến có mặt trong nhãn – câu hỏi mà ta sẽ giải đáp từ những nguyên lý cơ bản trong :numref:`subsec_normal_distribution_and_squared_loss`.

<!--en:c632279b-->
## Cực tiểu hóa hàm mất mát

<!--en:d165ae79-->
Làm thế nào để ta tìm được $(\mathbf{w}^*, b^*)$ khi có $d$ đặc trưng và $n$ mẫu? Hồi quy tuyến tính là một trong số rất ít mô hình trong học máy vừa có công thức nghiệm dạng đóng chính xác vừa có bộ tối ưu hóa lặp mở rộng được theo quy mô. Đặt hai phương pháp cạnh nhau sẽ cho thấy rõ vì sao học sâu gần như tuyệt đối ưu tiên các phương pháp lặp dựa trên gradient.

<!--en:e0f552db-->
### Hệ phương trình chuẩn

<!--en:336a4300-->
Trước hết, ta có thể gộp hệ số điều chỉnh vô hướng $b$ vào vector trọng số bằng cách ghép thêm một cột hằng gồm toàn giá trị $1$ vào ma trận thiết kế: mỗi đầu vào trở thành $(\mathbf{x}^{(i)}, 1)^\top \in \mathbb{R}^{d+1}$ và vector tham số trở thành $(\mathbf{w}, b)^\top \in \mathbb{R}^{d+1}$ (hoặc một cách tương đương, ta có thể quy tâm cả $\mathbf{X}$ lẫn $\mathbf{y}$ theo trung bình mẫu của chúng; xem Bài tập :exref:`ex_linear-regression-centering`). Viết $\mathbf{X}$ và $\mathbf{w}$ theo ký hiệu mở rộng này, hàm mất mát có dạng đơn giản là

<!--en:767b83e5-->
Ta có thể tìm điểm cực tiểu toàn cục của hàm này thuần túy bằng đại số thông qua phép tách bình phương mà không cần lấy đạo hàm, bất cứ khi nào $\mathbf{X}^\top\mathbf{X}$ khả nghịch (điều này xảy ra khi và chỉ khi các cột của $\mathbf{X}$ độc lập tuyến tính, đòi hỏi $n \geq d$). Đặt $\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$, sao cho $\mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}} = \mathbf{X}^\top\mathbf{y}$. Cộng và trừ $\mathbf{X}\hat{\mathbf{w}}$ bên trong chuẩn rồi khai triển bình phương cho ta

<!--en:3ea1556e-->
Hãy nhìn vào số hạng chéo ở cuối:

<!--en:9d1e0b82-->
Số hạng này triệt tiêu đồng nhất với *mọi* $\mathbf{w}$. Phần còn lại là tổng của hai bình phương chuẩn không âm. Số hạng thứ nhất, $\|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\|_2^2$, hoàn toàn không phụ thuộc vào $\mathbf{w}$; số hạng thứ hai, $\|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2$, bằng không khi và chỉ khi $\mathbf{w} = \hat{\mathbf{w}}$ (vì $\mathbf{X}$ đủ hạng cột). Do đó $\hat{\mathbf{w}}$ là nghiệm cực tiểu toàn cục duy nhất. Ta cũng có thể đi tới cùng phương trình này bằng giải tích khi cho gradient $\nabla_{\mathbf{w}} L(\mathbf{w}) = -\frac{1}{n}\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w})$ bằng không, thu được *hệ phương trình chuẩn* kinh điển:

<!--en:c69aa201-->
Khi các cột của $\mathbf{X}$ phụ thuộc tuyến tính (chẳng hạn khi hai đặc trưng bị dư thừa hoặc khi $d > n$), ma trận $\mathbf{X}^\top\mathbf{X}$ suy biến: nghiệm cực tiểu bình phương tối thiểu vẫn tồn tại, nhưng có vô số vector trọng số đạt cùng mức mất mát cực tiểu đó (Bài tập :exref:`ex_linear-regression-singular-design-matrix`).

<!--en:9b7f0e80-->
Trong mã nguồn, bạn hầu như không bao giờ nên lập tường minh $(\mathbf{X}^\top\mathbf{X})^{-1}$; các bộ giải bình phương tối thiểu chuyên dụng (`lstsq`) sử dụng phân rã QR hoặc SVD có độ ổn định số vượt trội với chi phí tương đương. Ta hãy kiểm chứng hệ phương trình chuẩn trên mô hình đường thẳng qua ba điểm từ :numref:`sec_calculus` với các đầu vào $0, 1, 2$, nhãn $1, 1, 0$ và các hàng mở rộng $(1, \textrm{input})$, sao cho $\hat{\mathbf{w}} = (w_1, w_2)^\top = (7/6, -1/2)^\top$ lưu hệ số chặn ở vị trí đầu và hệ số góc ở vị trí thứ hai. Ta cũng kiểm tra rằng vector phần dư $\mathbf{r} = \mathbf{X}\hat{\mathbf{w}} - \mathbf{y} = (1/6, -1/3, 1/6)^\top$ thỏa mãn $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$ tới độ chính xác `float32`:

<!--en:0e7c244a-->
### Bình phương tối thiểu dưới góc nhìn phép chiếu

<!--en:73ad7360-->
Vì sao hệ phương trình này được gọi là hệ phương trình *chuẩn* (pháp tuyến)? Đồng nhất thức :eqref:`eq_linreg-pythagoras` với số hạng chéo triệt tiêu chính là định lý Pythagoras trong $\mathbb{R}^n$ (:numref:`fig_linreg_projection`). Khi $\mathbf{w}$ quét qua toàn bộ $\mathbb{R}^d$, các vector dự đoán khả dĩ $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ quét nên một không gian con $d$ chiều của $\mathbb{R}^n$: không gian cột (hay bao tuyến tính) của $\mathbf{X}$. Thông thường, vector nhãn quan sát $\mathbf{y} \in \mathbb{R}^n$ không nằm trong không gian con đó, vì không tổ hợp tuyến tính nào của $d$ cột đặc trưng tái tạo nổi toàn bộ $n$ quan sát có nhiễu.

<!--en:86d49cf6-->
![Bình phương tối thiểu dưới góc nhìn phép chiếu trực giao trong $\mathbb{R}^n$. Không gian cột của $\mathbf{X}$ chứa mọi vector dự đoán $\mathbf{X}\mathbf{w}$; điểm gần $\mathbf{y}$ nhất là hình chiếu trực giao $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$, có phần dư $\mathbf{y} - \hat{\mathbf{y}}$ vuông góc (pháp tuyến) với mọi cột của $\mathbf{X}$.](../img/mdl-linreg-projection.svg)

<!--en:d6457e04-->
Cực tiểu hóa $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2$ đồng nghĩa với việc tìm điểm $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$ trong không gian cột của $\mathbf{X}$ nằm gần $\mathbf{y}$ nhất theo khoảng cách Euclid. Theo hình học sơ cấp, điểm gần nhất trên một không gian con phẳng chính là *hình chiếu trực giao* của $\mathbf{y}$ lên không gian con đó: điểm duy nhất mà vector hiệu $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ vuông góc (*pháp tuyến*) với mọi cột của $\mathbf{X}$. Điều kiện buộc $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ trực giao với tất cả các cột của $\mathbf{X}$ được viết thành $\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) = \mathbf{0}$, không gì khác chính là hệ phương trình chuẩn.

<!--en:f52725f6-->
### Hạ gradient ngẫu nhiên theo minibatch

<!--en:0732eeac-->
Nếu hồi quy tuyến tính đã có công thức giải tích gói gọn trong một dòng, vì sao ta không dừng lại tại đây? Có hai rào cản loại bỏ hoàn toàn nghiệm dạng đóng trong học sâu hiện đại:

<!--en:dc824a33-->
1. **Quy mô chi phí tính toán:** Việc lập ma trận $\mathbf{X}^\top\mathbf{X} \in \mathbb{R}^{d \times d}$ tốn $O(nd^2)$ phép toán và giải hệ $d \times d$ tốn $O(d^3)$ phép toán. Khi tập dữ liệu có hàng triệu mẫu còn mô hình có hàng triệu hoặc hàng tỷ tham số, việc lưu trữ hay nghịch đảo một ma trận kích thước $d \times d$ là hoàn toàn bất khả thi.

<!--en:8908cc97-->
2. **Tính phi tuyến:** Ngay khi ta thay mất mát bình phương bằng một hàm mục tiêu khác (như entropy chéo trong :numref:`chap_classification`) hoặc xếp chồng các tầng ẩn phi tuyến (:numref:`chap_perceptrons`), nghiệm dạng đóng hoàn toàn không còn tồn tại.

<!--en:e7daf21a-->
Thay vào đó, chúng ta huấn luyện hầu như mọi mô hình học sâu theo phương pháp lặp bằng *hạ gradient* cùng các biến thể ngẫu nhiên của nó. Hãy nhớ lại từ :numref:`sec_calculus` rằng gradient $\nabla L(\mathbf{w}, b)$ hướng theo chiều tăng dốc nhất của hàm mất mát. Bước đi theo chiều *ngược lại* sẽ làm giảm mất mát, thế nhưng việc tính gradient toàn phần $\nabla L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^n \nabla l^{(i)}(\mathbf{w}, b)$ đòi hỏi phải duyệt hết toàn bộ $n$ mẫu huấn luyện chỉ để thực hiện một bước cập nhật tham số duy nhất. Khi $n = 10^7$, hạ gradient toàn batch chậm chạp nặng nề và gây lãng phí về mặt thống kê, bởi gradient trung bình trên 100 mẫu chọn ngẫu nhiên đã là một ước lượng dùng tốt cho trung bình trên 10 triệu mẫu. Độ chính xác của ước lượng đó phụ thuộc vào kích thước mẫu rút ra chứ không phụ thuộc vào kích thước của tập dữ liệu gốc.

<!--en:78262fff-->
*Hạ gradient ngẫu nhiên theo minibatch* (SGD theo minibatch) khai thác chính sự dư thừa thống kê này. Tại mỗi bước $t$, ta rút ngẫu nhiên một *minibatch* nhỏ $\mathcal{B}_t \subset \{1, \ldots, n\}$ gồm $|\mathcal{B}|$ mẫu, lấy trung bình các gradient mất mát chỉ riêng trên $\mathcal{B}_t$, rồi cập nhật tham số với một *tốc độ học* (cỡ bước) dương $\eta > 0$:

<!--en:b6a9571e-->
Vì $\mathcal{B}_t$ được lấy mẫu đều từ tập huấn luyện, gradient minibatch là một *ước lượng không chệch* của gradient toàn batch thực sự, có sai số chuẩn suy giảm theo $1/\sqrt{|\mathcal{B}|}$. Với hồi quy tuyến tính dưới hàm mất mát bình phương :eqref:`eq_mse`, lấy đạo hàm tường minh $l^{(i)} = \frac{1}{2}(\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)})^2$ cho ta quy tắc cập nhật

<!--en:c4521f1e-->
Hãy quan sát vai trò của từng số hạng: giá trị vô hướng $\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)}$ là sai số dự đoán có dấu trên mẫu $i$. Nếu mô hình dự đoán cao hơn thực tế ($\hat{y}^{(i)} > y^{(i)}$), phép cập nhật sẽ trừ đi một bội số của $\mathbf{x}^{(i)}$ khỏi $\mathbf{w}$ và dịch nhẹ $b$ xuống dưới, kéo dự đoán ở lần sau xích lại gần $y^{(i)}$ hơn. Cũng cần lưu ý sự phân biệt về mặt khái niệm: $\mathbf{w}$ và $b$ là *các tham số mô hình* được học qua tối ưu hóa, trong khi kích thước minibatch $|\mathcal{B}|$ và tốc độ học $\eta$ là *các siêu tham số* được ấn định trước khi bắt đầu huấn luyện (và được tinh chỉnh trên dữ liệu kiểm định tách riêng, như ta sẽ bàn trong :numref:`sec_generalization_basics`).

<!--en:8d67b747-->
### Nhiễu gradient và tốc độ học

<!--en:949f19e0-->
Quỹ đạo của SGD theo minibatch khác với hạ gradient toàn batch như thế nào? Hãy xét các đường đồng mức của mất mát thực nghiệm $L(\mathbf{w})$ xung quanh nghiệm bình phương tối thiểu $\hat{\mathbf{w}}$ (:numref:`fig_linreg_gd_sgd`). Hạ gradient toàn batch tính gradient của $L$ trên toàn bộ $n$ mẫu ở mỗi bước, tiến bước trơn tru cắt qua các đường đồng mức hình elip để đi vào điểm cực tiểu $\hat{\mathbf{w}}$ (miễn là $\eta$ không lớn đến mức vọt lố và phân kỳ).

<!--en:3dcf5ae0-->
SGD theo minibatch đi theo một con đường khác. Ngay cả tại điểm cực tiểu toàn cục $\hat{\mathbf{w}}$ – nơi gradient trung bình trên toàn bộ $n$ mẫu bằng không – từng mẫu có nhiễu riêng lẻ vẫn mang phần dư khác không $\hat{y}^{(i)} - y^{(i)} \neq 0$. Một minibatch ngẫu nhiên $\mathcal{B}_t$ hầu như không bao giờ có các gradient từng mẫu tự triệt tiêu về đúng không. Hệ quả là, với tốc độ học hằng số $\eta$, SGD theo minibatch nhanh chóng hạ xuống một lân cận nhỏ quanh $\hat{\mathbf{w}}$ rồi dao động mãi bên trong một *hình cầu nhiễu* bao quanh $\hat{\mathbf{w}}$ có bình phương bán kính tỷ lệ với $\eta / |\mathcal{B}|$.

<!--en:2656cc7a-->
![Hạ gradient toàn batch (màu đen) tiến trơn tru dọc theo gradient của $L$ tới điểm cực tiểu $\hat{\mathbf{w}}$, tốn một lượt duyệt qua toàn bộ $n$ mẫu cho mỗi bước. SGD theo minibatch (màu) thực hiện $n/|\mathcal{B}|$ bước rẻ tiền trong mỗi lượt duyệt bằng các ước lượng gradient có nhiễu, nhanh chóng đi xuống một hình cầu nhiễu nhỏ quanh $\hat{\mathbf{w}}$; giảm tốc độ học đi bốn lần (hình phải) giúp thu nhỏ hình cầu này.](../img/mdl-linreg-gd-sgd.svg)

<!--en:d36fbf7d-->
Giảm một nửa $\eta$ hoặc nhân đôi $|\mathcal{B}|$ sẽ thu nhỏ hình cầu nhiễu dừng đó, còn việc giảm dần $\eta \to 0$ xuyên suốt quá trình huấn luyện cho phép dãy điểm lặp lắng đọng đúng tại $\hat{\mathbf{w}}$ (:numref:`chap_optimization`). Tuy nhiên trong thực tế, việc chạm tới đáy mất mát huấn luyện chính xác đến mười chữ số thập phân hiếm khi là điều đáng mong muốn: mục tiêu tối hậu của ta là đạt lỗi thấp trên dữ liệu *chưa từng gặp*, và bởi bản thân $\hat{\mathbf{w}}$ vốn đã lệch khỏi tham số quần thể thực sự một lượng sai số ước lượng thống kê cỡ $1/\sqrt{n}$, một chút rung lắc tối ưu hóa nằm gọn bên trong vùng bất định thống kê đó không làm suy giảm khả năng khái quát hóa chút nào.

<!--en:8723eb32-->
### Vector hóa để tăng tốc

<!--en:98621d3d-->
Khi lập trình bước cập nhật theo minibatch :eqref:`eq_linreg_batch_update`, bạn không bao giờ nên dùng vòng lặp duyệt từng mẫu $i \in \mathcal{B}_t$ một trong Python. Thay vào đó, ta *vector hóa* phép tính, diễn đạt toàn bộ lượt truyền xuôi và bước tính gradient của minibatch thành các phép toán mảng và ma trận được chuyển xuống thư viện C++/CUDA chạy song song trên các đơn vị vector SIMD hoặc nhân GPU.

<!--en:f02b9c5e-->
Để tận mắt thấy sự khác biệt, ta hãy đo thời gian dự đoán nhãn cho $n = 1{,}000$ mẫu với trọng số $\mathbf{w} = (2, -3.4)^\top$ và hệ số điều chỉnh $b = 4.2$: trước tiên tính từng mẫu một trong vòng lặp `for` của Python, sau đó tính đồng loạt cả $1{,}000$ mẫu chỉ bằng một tích ma trận `X @ w + b`:

<!--en:8ba88358-->
Hàm đo thời gian trợ giúp `seconds` của chúng ta chạy một lời gọi khởi động trước (nhằm hấp thụ chi phí thiết lập một lần và biên dịch JIT), đồng thời gọi `wait` trước khi bấm dừng đồng hồ, bởi các framework GPU và bộ tăng tốc điều phối phép toán bất đồng bộ nên có thể trả quyền điều khiển về Python trong lúc phần cứng vẫn đang tính toán.

<!--en:30075075-->
Mặc dù cả hai cách đều thực hiện cùng khối lượng số học, việc tính toàn bộ $1{,}000$ dự đoán trong một lời gọi vector hóa duy nhất nhanh hơn hàng trăm lần. Vòng lặp phải gánh chi phí thông dịch Python cùng độ trễ khởi chạy hạt nhân tính toán trên từng mẫu đơn lẻ, trong khi phép nhân ma trận chỉ trả chi phí đó đúng một lần rồi giao trọn cả batch cho một thủ tục đại số tuyến tính biên dịch sẵn. Xuyên suốt cuốn sách này, vector hóa trên các minibatch – biến $n$ tích vô hướng $\mathbf{w}^\top\mathbf{x}^{(i)}$ thành một phép nhân ma trận–vector $\mathbf{X}\mathbf{w}$ – là thói quen quan trọng bậc nhất để viết mã học sâu tốc độ cao.

<!--en:928a6b07-->
## Mất mát bình phương và nhiễu Gauss

<!--en:5060e633-->
Cho đến đây ta đã lý giải hàm mất mát sai số bình phương $\frac{1}{2}(\hat{y} - y)^2$ bằng sự thuận tiện hình học và đạo hàm gọn sạch. Bây giờ ta hãy đặt câu hỏi sâu sắc hơn của Gauss: *giả định xác suất nào về dữ liệu khiến việc cực tiểu hóa sai số bình phương trở thành lựa chọn tối ưu về mặt thống kê?*

<!--en:72bae4b6-->
### Phân phối chuẩn

<!--en:e56cf8da-->
Hãy nhớ lại phân phối chuẩn (hay phân phối Gauss) có kỳ vọng $\mu$ và phương sai $\sigma^2$ (độ lệch chuẩn $\sigma$), với hàm mật độ xác suất là

<!--en:2630cf8a-->
Hàm mật độ này tạo thành đường cong hình chuông đối xứng đặt tâm tại $\mu$, có độ rộng được quy định bởi độ lệch chuẩn $\sigma$ (khoảng 68% xác suất nằm trong phạm vi $\sigma$ quanh kỳ vọng và khoảng 95% nằm trong phạm vi $2\sigma$). Vì *bình phương* độ lệch $(x - \mu)^2$ nằm bên trong hàm mũ âm, các sai lệch cực đoan có xác suất nhỏ tới mức triệt tiêu: một giá trị cách kỳ vọng $5\sigma$ chỉ có mật độ bằng $e^{-12.5} \approx 4 \times 10^{-6}$ lần mật độ tại đỉnh. Ta viết $\epsilon \sim \mathcal{N}(\mu, \sigma^2)$ để ký hiệu một biến ngẫu nhiên tuân theo phân phối chuẩn. Bởi tổng của nhiều nhiễu loạn nhỏ độc lập hội tụ về phân phối chuẩn (:numref:`subsec_mdl-gaussian-clt`), phân phối Gauss là mô hình mặc định tự nhiên cho các sai số đo đạc hiền hòa.

<!--en:0bcbd8c4-->
Một cách hình thức, hồi quy tuyến tính với nhiễu Gauss cộng tính giả định rằng mọi nhãn quan sát được đều bằng tín hiệu tuyến tính cộng với một số hạng nhiễu chuẩn độc lập:

<!--en:2fefe4bb-->
Dưới mô hình này, kỳ vọng có điều kiện $\mathbb{E}[y \mid \mathbf{x}]$ quả thực bằng $\mathbf{w}^\top \mathbf{x} + b$ (khớp với :numref:`subsec_linear_model`), và các nhãn phân tán đối xứng quanh đường hồi quy với cùng thang đo nhiễu $\sigma$ tại mọi đầu vào $\mathbf{x}$ (:numref:`fig_linreg_gaussian_noise`).

<!--en:2201da38-->
![Mô hình nhiễu Gauss. Tại mọi đầu vào $x$, nhãn $y$ được rút từ hàm mật độ chuẩn $p(y \mid x)$ có tâm nằm trên đường thẳng $wx + b$ với độ rộng như nhau ở mọi nơi.](../img/mdl-linreg-gaussian-noise.svg)

<!--en:73a5f16e-->
### Ước lượng hợp lý cực đại

<!--en:bde000ad-->
Dưới mô hình nhiễu Gauss cộng tính này, khi biết đặc trưng $\mathbf{x}$, phân phối có điều kiện của nhãn quan sát $y$ là phân phối chuẩn có kỳ vọng $\mathbf{w}^\top\mathbf{x} + b$ và phương sai $\sigma^2$:

<!--en:9e960224-->
Theo nguyên lý *hợp lý cực đại*, ta cần chọn $(\mathbf{w}, b)$ sao cho cực đại hóa mật độ xác suất có điều kiện của việc quan sát thấy toàn bộ tập dữ liệu $\{y^{(1)}, \ldots, y^{(n)}\}$ khi biết $\{\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}\}$. Giả sử các mẫu được rút độc lập, hàm hợp lý trên tập dữ liệu tách thành tích $\prod_{i=1}^n P(y^{(i)} \mid \mathbf{x}^{(i)})$. Cực đại hóa một tích dương tương đương với cực tiểu hóa logarit âm của nó, tức *âm log hợp lý*:

<!--en:075e341c-->
Hãy quan sát kỹ hai số hạng ở vế phải. Số hạng thứ nhất, $\frac{n}{2}\log(2\pi\sigma^2)$, hoàn toàn không phụ thuộc vào $\mathbf{w}$ hay $b$. Số hạng thứ hai đơn giản là $\frac{n}{\sigma^2} L(\mathbf{w}, b)$, chính là hàm mất mát sai số bình phương trung bình nhân với hằng số dương $n/\sigma^2$. Vì vậy, cực tiểu hóa hàm mất mát sai số bình phương cho ta *ước lượng hợp lý cực đại* của $(\mathbf{w}, b)$ dưới nhiễu Gauss độc lập đồng phương sai, bất kể giá trị cụ thể của $\sigma^2$.

<!--en:994708f3-->
### Chọn hàm mất mát từ mô hình nhiễu

<!--en:d0a5fce2-->
Hàm mất mát bình phương thực sự ước lượng đại lượng nào khi nhiễu *không* phải là nhiễu Gauss? Câu trả lời hoàn toàn không cần tới hàm hợp lý. Hãy cố định đầu vào $\mathbf{x}$ và hỏi con số duy nhất $c$ nào cực tiểu hóa sai số bình phương kỳ vọng $\mathbb{E}[(y - c)^2 \mid \mathbf{x}]$. Cho đạo hàm $2(c - \mathbb{E}[y \mid \mathbf{x}])$ bằng không cho ta kỳ vọng có điều kiện $c = \mathbb{E}[y \mid \mathbf{x}]$, đúng với mọi phân phối nhiễu có phương sai hữu hạn. Ngược lại, sai số tuyệt đối kỳ vọng $\mathbb{E}[|y - c| \mid \mathbf{x}]$ đạt cực tiểu tại *trung vị* có điều kiện. Nếu làm nghiêng hàm phạt sao cho mỗi đơn vị dự đoán thấp hơn thực tế tốn chi phí $q$ còn mỗi đơn vị dự đoán cao hơn tốn chi phí $1 - q$, điểm cực tiểu sẽ trở thành phân vị mức $q$; giới dự báo – những người thường cần mức nhu cầu phân vị 90% hơn là giá trị trung bình – gọi đây là *hàm mất mát pinball*. Thí nghiệm làm hỏng nhãn trong :numref:`subsec_linear-regression-loss-function` đã phơi bày rõ sự khác biệt này: trung bình cộng chạy theo một giá trị khổng lồ đơn lẻ, trong khi trung vị làm ngơ nó. Vì thế, chọn một hàm mất mát đồng nghĩa với việc chọn đại lượng thống kê nào của $y$ mà mô hình sẽ dự đoán, bất kể nhiễu thực tế mang phân phối gì.

<!--en:5c0b6ed5-->
Mối liên hệ với ước lượng hợp lý cực đại bổ sung thêm một công thức bài bản để thiết kế hàm mất mát bất cứ khi nào nhiễu Gauss *không* phản ánh đúng thực tế (:numref:`fig_linreg-loss-menu`):

<!--en:0f1fd16e-->
| Kiểu đầu ra | Mô hình nhiễu | Hàm mất mát (âm log hợp lý) | Đại lượng thống kê dự đoán |

<!--en:63c4f684-->
| số thực, nhiễu hiền hòa | Gauss | sai số bình phương (mục này) | kỳ vọng của $y$ |

<!--en:bb73e177-->
| số thực, có ngoại lai hoặc đuôi nặng | Laplace | sai số tuyệt đối (Bài tập :exref:`ex_linear-regression-laplace-noise`) | trung vị của $y$ |

<!--en:58dcb058-->
| số dương, biến động nhân tính (giá cả) | Gauss trên $\log y$ | sai số bình phương trên $\log y$ (Bài tập :exref:`ex_linear-regression-beyond-gaussian-noise`) | kỳ vọng của $\log y$ |

<!--en:8dde0231-->
| số đếm (doanh số, lượt khách đến) | Poisson | $\nu(\mathbf{x}) - y \log \nu(\mathbf{x})$ (Bài tập :exref:`ex_linear-regression-counting-apples`) | kỳ vọng của $y$ |

<!--en:0c768553-->
- **Điểm ngoại lai đuôi nặng (nhiễu Laplace $\rightarrow$ mất mát $\ell_1$):** Nếu thỉnh thoảng có những phép đo lỗi sinh ra các điểm ngoại lai cực đoan, tốc độ tăng bậc hai của $(\hat{y} - y)^2$ sẽ để một điểm dữ liệu xấu duy nhất kéo lệch đường khớp về phía nó. Mô hình hóa nhiễu có đuôi hàm mũ nặng hơn qua phân phối Laplace $p(\epsilon) = \frac{1}{2\tau}\exp(-|\epsilon|/\tau)$ biến âm log hợp lý thành hàm mất mát *sai số tuyệt đối* ($\ell_1$) $|\hat{y} - y|$ (Bài tập :exref:`ex_linear-regression-laplace-noise`), có gradient mang độ lớn không đổi $\pm 1$ cho dù điểm ngoại lai nằm xa đến đâu.

<!--en:e2e5578b-->
- **Kết hợp điểm cực tiểu trơn với độ bền vững trước ngoại lai (mất mát Huber):** Vì $|\hat{y} - y|$ có góc nhọn tại không nơi đạo hàm nhảy bậc giữa $-1$ và $+1$, những người làm thực hành thường dùng *hàm mất mát Huber*, ghép trơn mặt bát bậc hai cho các phần dư nhỏ ($|\hat{y} - y| \leq \delta$) vào hai sườn tuyến tính cho các phần dư lớn ($|\hat{y} - y| > \delta$).

<!--en:dc8379fd-->
- **Dữ liệu đếm (nhiễu Poisson):** Khi mục tiêu $y \in \{0, 1, 2, \ldots\}$ là một số đếm rời rạc (chẳng hạn số lượt khách ghé cửa hàng mỗi ngày), hàm hợp lý Poisson dẫn tới hàm âm log hợp lý lồi tương ứng (Bài tập :exref:`ex_linear-regression-counting-apples`).

<!--en:76fe0f6d-->
![Ba hàm mất mát hồi quy (phải) và các hàm mật độ nhiễu $p(\epsilon) \propto \exp(-l(\epsilon))$ tương ứng với hai hàm đầu tiên dưới ước lượng hợp lý cực đại (trái): sai số bình phương (Gauss) và sai số tuyệt đối (Laplace), cùng hàm mất mát Huber nằm giữa chúng. Khung phóng nhỏ trên thang log cho thấy phần đuôi nặng hơn của phân phối Laplace.](../img/mdl-linreg-loss-menu.svg)

<!--en:f32be0ae-->
## Hồi quy tuyến tính dưới góc nhìn mạng nơ-ron

<!--en:795cd6b5-->
Để kết nối hồi quy tuyến tính với các kiến trúc sâu ở những chương sau, ta có thể vẽ nó dưới dạng một mạng nơ-ron một tầng (:numref:`fig_single_neuron`). Sơ đồ biểu diễn các đặc trưng đầu vào $x_1, \ldots, x_d$ như những nút thuộc *tầng đầu vào*, mỗi nút nối qua trọng số khớp thần kinh riêng $w_1, \ldots, w_d$ tới một đơn vị tính toán duy nhất $o_1$ ở *tầng đầu ra*; đơn vị này cộng tổng các đầu vào có trọng số, cộng thêm hệ số điều chỉnh $b$ và phát ra $\hat{y} = o_1$.

<!--en:886e9ec2-->
![Hồi quy tuyến tính là một mạng nơ-ron một tầng (một nơ-ron nhân tạo đơn lẻ).](../img/singleneuron.svg)

<!--en:a61d2166-->
Theo quy ước, ta chỉ đếm những tầng chứa tham số khả chỉnh, nên hồi quy tuyến tính là mạng *một tầng*. Vì mọi đặc trưng đầu vào đều kết nối tới nút đầu ra, tầng này được gọi là *tầng kết nối đầy đủ*. Các tế bào nơ-ron riêng lẻ trên vỏ não cũng tích hợp tín hiệu có trọng số từ hàng nghìn khớp thần kinh trên các nhánh đuôi gai của chúng – phép tương tự đã truyền cảm hứng cho những nhà tiên phong thời kỳ đầu như McCulloch và Pitts :cite:`McCulloch.Pitts.1943`, dù trọng tâm xuyên suốt cuốn sách này nằm ở toán học và kỹ thuật lắp ghép các tầng như vậy thành những mạng học sâu.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:e0306239-->
Hồi quy tuyến tính dự đoán một mục tiêu liên tục thông qua tổ hợp affine của các đặc trưng, $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, và đo độ sai lệch bằng sai số bình phương trung bình $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$. Về mặt hình học, hệ phương trình chuẩn dạng đóng $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ chiếu trực giao $\mathbf{y}$ lên không gian cột của $\mathbf{X}$, nhưng việc lập và giải hệ kích thước $d \times d$ đó tốn $O(nd^2 + d^3)$ phép toán cũng như không thể mở rộng sang các mạng phi tuyến. Thay vào đó, hạ gradient ngẫu nhiên theo minibatch cập nhật tham số bằng các phép toán ma trận vector hóa trên những batch ngẫu nhiên nhỏ $\mathcal{B}_t$, hạ nhanh với chi phí $O(|\mathcal{B}|d)$ mỗi bước xuống một hình cầu nhiễu nhỏ quanh điểm tối ưu. Về mặt thống kê, cực tiểu hóa sai số bình phương tương đương với ước lượng hợp lý cực đại dưới nhiễu Gauss cộng tính; thay mô hình Gauss bằng các phân phối có đuôi nặng hơn hoặc rời rạc sẽ dẫn tới những hàm mất mát thay thế như sai số tuyệt đối hay âm log hợp lý Poisson.

<!--en:2294243a-->
## Bài tập

<!--en:f495c64b-->
1. **Hệ số chặn và phép quy tâm.** Ghép thêm đặc trưng hằng $1$ vào mọi đầu vào sẽ biến mô hình affine $\mathbf{w}^\top \mathbf{x} + b$ thành mô hình tuyến tính theo $(\mathbf{x}, 1)$. Phép quy tâm dữ liệu loại bỏ hệ số điều chỉnh theo một cách khác. Gọi $\bar{\mathbf{x}}$ và $\bar{y}$ lần lượt là trung bình cộng của các đặc trưng và của các nhãn trên tập huấn luyện.
    1. Hãy chứng minh rằng mọi điểm cực tiểu $(\hat{\mathbf{w}}, \hat{b})$ của hàm mất mát bình phương đều thỏa mãn $\hat{b} = \bar{y} - \hat{\mathbf{w}}^\top \bar{\mathbf{x}}$, từ đó kết luận rằng tổng các sai số $\hat{y}^{(i)} - y^{(i)}$ của nghiệm bình phương tối thiểu có hệ số điều chỉnh luôn bằng không.
    1. Hãy chứng minh rằng $\hat{\mathbf{w}}$ chính là nghiệm khớp bình phương tối thiểu không có hệ số điều chỉnh trên dữ liệu đã quy tâm $(\mathbf{x}^{(i)} - \bar{\mathbf{x}},\, y^{(i)} - \bar{y})$.
   :exlabel:`ex_linear-regression-centering`

<!--en:9959b933-->
1. **Nhiễu Laplace.** Giả sử nhiễu cộng tính $\epsilon$ tuân theo phân phối Laplace có tham số thang đo bằng $1$ (xem :numref:`sec_mdl-distributions`), tức là $p(\epsilon) = \frac{1}{2} \exp(-|\epsilon|)$.
    1. Hãy viết tường minh hàm âm log hợp lý của dữ liệu dưới mô hình $-\log p(\mathbf y \mid \mathbf X)$.
    1. Hãy xác định xem nghiệm dạng đóng có tồn tại hay không.
    1. Hãy viết công thức cập nhật hạ gradient ngẫu nhiên theo minibatch cho $(\mathbf{w}, b)$ dưới hàm mất mát này theo dạng của :eqref:`eq_linreg_batch_update`, lấy giá trị $0$ tại nơi $|\cdot|$ không có đạo hàm (tại điểm không) và lấy hệ số góc $\operatorname{sign}(\cdot) = \pm 1$ tại các điểm còn lại. Đại lượng thay thế đạo hàm như vậy được gọi là *dưới gradient*. Hãy so sánh cách độ lớn đóng góp của từng mẫu phụ thuộc vào sai số của nó dưới hàm mất mát này so với dưới hàm mất mát bình phương.
    1. [code] Hãy áp dụng quy tắc cập nhật này lên dữ liệu có nhãn bị làm hỏng trong :numref:`subsec_linear-regression-loss-function` cho đường thẳng đi qua gốc tọa độ, dùng toàn bộ tập dữ liệu ở mỗi bước với tốc độ học 0.002 và chạy 2000 bước xuất phát từ $w = 0$. Điểm cực tiểu của sai số tuyệt đối bằng đúng $w = 2$. Dãy điểm lặp dừng lại ở đâu? Hãy giải thích vì sao chúng không hội tụ tĩnh tại điểm cực tiểu và đề xuất cách khắc phục.
   :exlabel:`ex_linear-regression-laplace-noise`

<!--en:d43e1c94-->
1. **Vượt ra ngoài nhiễu Gauss.** Giả sử bạn dùng hồi quy để ước tính giá nhà hoặc giá cổ phiếu.
    1. Mô hình hóa trực tiếp mức giá bởi $y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$ với $\epsilon \sim \mathcal{N}(0, \sigma^2)$ và lấy $\sigma = 100{,}000$ đô la. Hãy tính xác suất mà mô hình gán cho mức giá âm đối với một ngôi nhà có giá dự đoán là $50{,}000$ đô la. Hãy giải thích vì sao không một giá trị $\sigma$ cố định nào phù hợp đồng thời cho ngôi nhà này lẫn một ngôi nhà có giá dự đoán $5{,}000{,}000$ đô la.
    1. Bây giờ hãy thực hiện hồi quy trên logarit của giá, $\log \textrm{price} = \mathbf{w}^\top \mathbf{x} + b + \epsilon$, trong đó $\epsilon \sim \mathcal{N}(0, \sigma^2)$ tác động trên thang logarit. Hãy tính kỳ vọng có điều kiện và độ lệch chuẩn có điều kiện của mức giá, rồi chứng minh rằng tỷ số giữa chúng không phụ thuộc vào $\mathbf{x}$. Hãy xác định xem $\exp(\mathbf{w}^\top \mathbf{x} + b)$ có phải là dự đoán không chệch của mức giá hay không. Chính lựa chọn mô hình hóa này cũng là nền tảng của mô hình định giá quyền chọn Black–Scholes :cite:`Black.Scholes.1973`.
   :exlabel:`ex_linear-regression-beyond-gaussian-noise`

<!--en:dcaedd89-->
1. **Đếm số táo bán được.** Giả sử ta muốn dùng hồi quy để ước tính *số lượng* quả táo bán ra tại một cửa hàng tạp hóa.
    1. Hãy chỉ ra những bất cập khi dùng mô hình nhiễu cộng tính Gauss cho một đại lượng mục tiêu như vậy.
    1. [Phân phối Poisson](https://en.wikipedia.org/wiki/Poisson_distribution) mô hình hóa dữ liệu đếm theo công thức $p(k \mid \nu) = \nu^k e^{-\nu}/k!$, trong đó $\nu > 0$ là cường độ và $k \in \{0, 1, 2, \ldots\}$ là số đếm quan sát được. Hãy chứng minh rằng $\mathbb{E}[k] = \nu$.
    1. Hãy thiết lập hàm âm log hợp lý của số đếm $k$ dưới cường độ $\nu(\mathbf{x})$ phụ thuộc vào đặc trưng sau khi lược bỏ các số hạng không phụ thuộc vào tham số, rồi đối chiếu kết quả với bảng trong :numref:`subsec_linreg-loss-menu`.
    1. Hãy so sánh hai cách tham số hóa $\nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ và $\log \nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$. Với mỗi cách, hãy xác định xem điều kiện $\nu(\mathbf{x}) > 0$ có luôn thỏa mãn cho mọi đầu vào và tham số hay không, đồng thời nêu hệ quả đối với hàm mất mát ở câu (c). Hãy viết tường minh hàm mất mát đó theo $(\mathbf{w}, b)$ ứng với cách tham số hóa thứ hai.
   :exlabel:`ex_linear-regression-counting-apples`

<!--en:6eb7459c-->
1. [code] **Kích thước của hình cầu nhiễu.** Hãy sinh $n = 1{,}000$ mẫu có hai đặc trưng rút từ $\mathcal{N}(0, 1)$ cùng nhãn $y = \mathbf{x}^\top \mathbf{w}^* + \epsilon$, với $\mathbf{w}^* = (2, -3.4)$ và $\epsilon \sim \mathcal{N}(0, 1)$, rồi tính nghiệm bình phương tối thiểu $\hat{\mathbf{w}}$ bằng `lstsq`.
    1. Hãy chạy SGD theo minibatch không có hệ số điều chỉnh, xuất phát ngay từ $\hat{\mathbf{w}}$, với minibatch cỡ 10 và $\eta = 0.1$ trong 20 000 bước. Hãy ước lượng khoảng cách bình phương trung bình $\mathbb{E}\|\mathbf{w} - \hat{\mathbf{w}}\|^2$ từ các điểm lặp tới $\hat{\mathbf{w}}$.
    1. Hãy lặp lại thí nghiệm với $\eta \in \{0.05, 0.025\}$ và với kích thước minibatch bằng 20 và 40. Hãy kiểm tra rằng khoảng cách bình phương trung bình xấp xỉ tỷ lệ thuận với $\eta / |\mathcal{B}|$.
    1. Vì sao khoảng cách này không phụ thuộc vào việc $\hat{\mathbf{w}}$ cách $\mathbf{w}^*$ bao xa? Kết quả sẽ thay đổi thế nào nếu các nhãn hoàn toàn không có nhiễu?

<!--en:fbf14b38-->
1. **Ma trận thiết kế suy biến.** ● Điều kiện đủ hạng cột giúp nghiệm cực tiểu bình phương tối thiểu là duy nhất. Giả sử ngược lại rằng $\mathbf{X}^\top \mathbf{X}$ suy biến.
    1. Hãy chứng minh rằng điểm cực tiểu của $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2$ vẫn tồn tại và đặc trưng hóa tập hợp tất cả các điểm cực tiểu đó.
    1. Viết phân rã giá trị kỳ dị dưới dạng $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ với hai ma trận trực giao $\mathbf{U}$, $\mathbf{V}$ và ma trận đường chéo chữ nhật $\boldsymbol{\Sigma}$ gồm các giá trị kỳ dị không âm. Nghịch đảo giả Moore–Penrose được định nghĩa là

       $$\mathbf{X}^{\dagger} = \mathbf{V}\boldsymbol{\Sigma}^{\dagger}\mathbf{U}^\top,$$

       trong đó $\boldsymbol{\Sigma}^{\dagger}$ chuyển vị $\boldsymbol{\Sigma}$ và lấy nghịch đảo các phần tử khác không của nó. Hãy chứng minh rằng $\mathbf{X}^{\dagger}\mathbf{y}$ là nghiệm cực tiểu có chuẩn nhỏ nhất trong tập nghiệm ở câu (a).
    1. Xuất phát từ $\mathbf{w} = \mathbf{0}$, thuật toán hạ gradient sẽ hội tụ về nghiệm cực tiểu nào? Hãy cho biết câu trả lời có thay đổi đối với hạ gradient ngẫu nhiên theo minibatch hay không.
   :exlabel:`ex_linear-regression-singular-design-matrix`

<!--en:d3b799d2-->
[Thảo luận](https://d2l.discourse.group/t/40)

<!--en:d23194e9-->
[Thảo luận](https://d2l.discourse.group/t/258)

<!--en:6b5d1ed8-->
[Thảo luận](https://d2l.discourse.group/t/259)

<!--en:6a82bf78-->
[Thảo luận](https://d2l.discourse.group/t/17973)

<!--en:c362f1f2-->
Hồi quy tuyến tính: lý thuyết, hình học và tối ưu hóa ngẫu nhiên<br>
**mô hình affine · mất mát bình phương · phương trình chuẩn · phép chiếu trực giao · SGD theo minibatch · ước lượng hợp lý cực đại Gauss**

<!--en:a4930c50-->
::: {.slide title="Dự đoán đại lượng liên tục từ các đặc trưng"}

<!--en:c6ba802c-->
[Động lực và phát biểu bài toán]{.kicker}

<!--en:6a260407-->
Hồi quy dự đoán một đại lượng mục tiêu số liên tục từ các hiệp biến quan sát được:

<!--en:9c582b5e-->
- **Bài toán cụ thể:** Ước tính giá bán $y \in \mathbb{R}$ của một ngôi nhà ($150\text{ m}^2$, xây cách đây $20\text{ years}$) từ hồ sơ huấn luyện gồm $n$ giao dịch lịch sử $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$.

<!--en:1c298496-->
- **Đặc trưng và nhãn:** Mỗi mẫu $i$ được mô tả bởi một vector đặc trưng $\mathbf{x}^{(i)} = (x_1^{(i)}, \ldots, x_d^{(i)})^\top \in \mathbb{R}^d$ cùng giá trị mục tiêu vô hướng quan sát được $y^{(i)} \in \mathbb{R}$.

<!--en:74986b90-->
- **Giả định cốt lõi:** Tính trung bình, đại lượng mục tiêu biến thiên như một tổ hợp affine của các đặc trưng cộng với nhiễu đo lường không được mô hình hóa.

<!--en:b375a749-->
Khớp một mặt phẳng vào dữ liệu giao dịch lịch sử cho ta quy tắc định giá dạng đóng có thể khái quát hóa ngay cho bất kỳ ngôi nhà mới $\mathbf{x}$ nào chưa từng gặp.

<!--en:1eb82e9e-->
::: {.slide title="Mô hình affine: trọng số và hệ số điều chỉnh"}

<!--en:9a30ca2b-->
[Lớp mô hình]{.kicker}

<!--en:20d43693-->
- **Độ dốc cận biên ($\mathbf{w} \in \mathbb{R}^d$):** Với $w_{\textrm{area}} = 3{,}000\text{ \$/m}^2$ và $w_{\textrm{age}} = -1{,}000\text{ \$/yr}$, mỗi mét vuông tăng thêm cộng $\$3{,}000$ trong khi mỗi năm tuổi nhà trừ đi $\$1{,}000$.

<!--en:b367a0e9-->
- **Hệ số chặn / hệ số điều chỉnh ($b \in \mathbb{R}$):** Với $b = \$50{,}000$, ngôi nhà rộng $150\text{ m}^2$, $20$ năm tuổi được định giá $\$480{,}000$; việc giữ lại $b$ giải phóng siêu phẳng khỏi ràng buộc đi qua gốc tọa độ $\mathbf{x} = \mathbf{0}$.

<!--en:3ad7d4ac-->
::: {.slide title="Vector hóa trên toàn tập dữ liệu bằng ma trận thiết kế"}

<!--en:a276c29b-->
[Công thức ma trận]{.kicker}

<!--en:f6d5945c-->
- **Căn chỉnh kích thước:** Nhân ma trận thiết kế $\mathbf{X} \in \mathbb{R}^{n \times d}$ với vector cột $\mathbf{w} \in \mathbb{R}^{d \times 1}$ sinh ra $\mathbf{X}\mathbf{w}$ có kích thước $(n, 1)$, và cơ chế lan truyền cộng $b$ vào toàn bộ $n$ hàng.

<!--en:835ae5b7-->
- **Gộp hệ số điều chỉnh:** Ghép thêm cột toàn một $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$ giúp rút gọn ánh xạ affine về một tích ma trận duy nhất $\tilde{\mathbf{X}}\tilde{\mathbf{w}}$.

<!--en:1f79084f-->
::: {.slide title="Hàm mất mát sai số bình phương"}

<!--en:39883335-->
[Đo độ sai lệch]{.kicker}

<!--en:6fec90e6-->
Ta định lượng mức độ bám sát của các dự đoán $\hat{y}^{(i)}$ với mục tiêu quan sát $y^{(i)}$ bằng cách lấy trung bình một nửa bình phương phần dư thẳng đứng trên toàn tập huấn luyện:

<!--en:9373ca6a-->
- **Phần dư ($r^{(i)} = \hat{y}^{(i)} - y^{(i)}$):** Khoảng chênh thẳng đứng có dấu giữa điểm dự đoán trên đường hồi quy và điểm dữ liệu quan sát được.

<!--en:33aba9b8-->
- **Vì sao có thừa số $1/2$:** Thuần túy để thuận tiện đại số – nó khử thừa số $2$ rơi xuống khi lấy đạo hàm, giữ nguyên $\operatorname{argmin}_{\mathbf{w}, b} L(\mathbf{w}, b)$.

<!--en:9c1433cd-->
- **Vì sao chia cho $n$:** Chuẩn hóa theo cỡ mẫu giữ cho độ lớn số học của hàm mất mát và gradient bất biến khi quy mô tập dữ liệu thay đổi.

<!--en:07265484-->
::: {.slide title="Cạm bẫy: độ nhạy của mất mát bình phương trước điểm ngoại lai"}

<!--en:d1e48a27-->
[Chế độ thất bại thống kê]{.kicker}

<!--en:5d02493e-->
- **Lực kéo bậc hai so với phiếu bầu đơn vị:** Làm hỏng một nhãn duy nhất thành $10{,}000$ kéo giật hệ số góc bình phương tối thiểu từ $2.00$ lên $22.88$, trong khi sai số tuyệt đối trung bình ($\frac{1}{n}\sum_i |\hat{y}^{(i)} - y^{(i)}|$) chặn dưới gradient của mỗi điểm ngoại lai trong $\pm 1$ và giữ vững $w = 2.00$.

<!--en:426b58f6-->
::: {.slide title="Nghiệm dạng đóng: hệ phương trình chuẩn"}

<!--en:22c3b826-->
[Tối ưu hóa giải tích]{.kicker}

<!--en:dd62b50a-->
Trong ký hiệu mở rộng $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$, mất mát thực nghiệm là một mặt bát bậc hai lồi $L(\tilde{\mathbf{w}}) = \frac{1}{2n}\|\tilde{\mathbf{X}}\tilde{\mathbf{w}} - \mathbf{y}\|_2^2$:

<!--en:73692f61-->
- **Phân rã Pythagoras:** Với mọi ứng viên $\tilde{\mathbf{w}}$, khai triển $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ quanh nghiệm $\hat{\tilde{\mathbf{w}}}$ cho ra $\|\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}\|_2^2 + \|\tilde{\mathbf{X}}(\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}})\|_2^2$ vì số hạng chéo $(\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}})^\top\tilde{\mathbf{X}}$ triệt tiêu đồng nhất.

<!--en:97280049-->
- **Điều kiện nghiệm duy nhất:** Khi $d + 1$ cột của $\tilde{\mathbf{X}}$ độc lập tuyến tính (đòi hỏi $n \geq d + 1$), ma trận Gram $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ xác định dương ngặt và nghiệm $\hat{\tilde{\mathbf{w}}} = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}$ là duy nhất.

<!--en:e1970266-->
- **Hiện tượng cộng tuyến ($d > n$ hoặc trùng lặp đặc trưng):** Khi $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ suy biến, có vô số vector trọng số đạt cùng mức mất mát cực tiểu; hàm `lstsq` trả về nghiệm có chuẩn nhỏ nhất $\tilde{\mathbf{X}}^\dagger \mathbf{y}$ thông qua phân rã QR hoặc SVD.

<!--en:dd979125-->
::: {.slide title="Ví dụ minh họa và cạm bẫy số học khi nghịch đảo ma trận"}

<!--en:caa0b322-->
[Hệ phương trình chuẩn trong mã nguồn]{.kicker}

<!--en:1e14db6d-->
- **Vì sao không bao giờ lập `inv(X.T @ X)`:** Phép nhân $\mathbf{X}^\top\mathbf{X}$ làm bình phương số điều kiện $\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$; các bộ giải chuyên dụng (`lstsq`) phân rã trực tiếp $\mathbf{X}$ qua QR hoặc SVD với chi phí $O(nd^2)$ phép toán dấu phẩy động.

<!--en:b703ae1b-->
::: {.slide title="Góc nhìn hình học: bình phương tối thiểu là phép chiếu trực giao"}

<!--en:8117e0d0-->
[Vì sao được gọi là hệ phương trình "chuẩn"]{.kicker}

<!--en:edbc804a-->
Trong không gian quan sát $\mathbb{R}^n$, việc thay đổi $\tilde{\mathbf{w}} \in \mathbb{R}^{d+1}$ quét ra một không gian con phẳng $(d+1)$ chiều – tức không gian cột $\operatorname{col}(\tilde{\mathbf{X}})$:

<!--en:2e76abe9-->
- **Điểm gần nhất trên không gian con:** Vector có nhiễu $\mathbf{y} \in \mathbb{R}^n$ hầu như không bao giờ nằm trong $\operatorname{col}(\tilde{\mathbf{X}})$; cực tiểu hóa $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ chính là tìm điểm gần nhất $\hat{\mathbf{y}} = \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}$.

<!--en:29dceb9a-->
- **Tính trực giao của phần dư:** Đoạn thẳng ngắn nhất nối từ $\mathbf{y}$ tới không gian con phải vuông góc (*pháp tuyến*) với không gian con đó, nên $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$ thỏa mãn:
  $$\tilde{\mathbf{X}}^\top \mathbf{r} = \mathbf{0}$$

<!--en:fa193c3d-->
- **Tổng phần dư bằng không:** Vì cột hệ số điều chỉnh $\mathbf{1}$ nằm trong $\operatorname{col}(\tilde{\mathbf{X}})$, đẳng thức $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$ luôn nghiệm đúng cho mọi phép khớp bình phương tối thiểu có hệ số chặn.

<!--en:1037f102-->
::: {.slide title="Vì sao học sâu chuyển sang dùng SGD theo minibatch"}

<!--en:433872aa-->
[Từ nghiệm dạng đóng sang tối ưu hóa lặp]{.kicker}

<!--en:92d06aa5-->
- **Chi phí tăng bậc ba theo số tham số ($O(nd^2 + d^3)$):** Ở quy mô $d = 10^8$ tham số, riêng việc lưu ma trận Gram kích thước $d \times d$ đã đòi hỏi $40\text{ petabytes}$ bộ nhớ RAM.

<!--en:74092151-->
- **Sự dư thừa của tập dữ liệu ($n \gg |\mathcal{B}|$):** Hạ gradient toàn batch phải đọc hết $n = 10^7$ mẫu mới nhích được một bước, trong khi $|\mathcal{B}| = 64$ mẫu ngẫu nhiên đã chỉ gần đúng cùng hướng giảm đó.

<!--en:75bff399-->
- **Mô hình sâu không có nghiệm giải tích:** Entropy chéo và các tầng ẩn phi tuyến không tồn tại hệ phương trình chuẩn dạng đóng.

<!--en:ec5f0e38-->
::: {.slide title="Cơ chế hạ gradient ngẫu nhiên theo minibatch"}

<!--en:f067ead7-->
[Quy tắc cập nhật chủ lực]{.kicker}

<!--en:e9cb879b-->
- **Hiệu chỉnh dẫn dắt bởi sai số:** Mỗi mẫu $i \in \mathcal{B}_t$ kéo $\mathbf{w}$ dọc theo $-\mathbf{x}^{(i)}$ tỷ lệ thuận với phần dư $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$.

<!--en:92995534-->
- **Ước lượng không chệch:** Lấy mẫu đều cho $\mathbb{E}[\nabla L_{\mathcal{B}_t}] = \nabla L$ với sai số chuẩn $\propto 1/\sqrt{|\mathcal{B}|}$; $(\mathbf{w}, b)$ là *các tham số* học được còn $(\eta, |\mathcal{B}|)$ là *các siêu tham số*.

<!--en:aca87dd4-->
::: {.slide title="Hình cầu nhiễu gradient và quy luật co giãn theo tốc độ học"}

<!--en:ae9d4454-->
[Động lực học ngẫu nhiên]{.kicker}

<!--en:a0b4445f-->
Ngay tại điểm cực tiểu thực nghiệm chính xác $\hat{\mathbf{w}}$ nơi gradient toàn batch $\nabla L(\hat{\mathbf{w}}) = \mathbf{0}$, từng mẫu nhiễu riêng lẻ vẫn có phần dư khác không $r^{(i)} \neq 0$:

<!--en:36fdc64a-->
- **Hạ gradient toàn batch (màu đen):** Tính gradient chính xác trên toàn bộ $n$ mẫu mỗi bước, tiến trơn tru cắt qua các đường đồng mức elip vào $\hat{\mathbf{w}}$.

<!--en:bb83bc42-->
- **SGD theo minibatch (màu):** Hạ rất nhanh qua $n / |\mathcal{B}|$ bước rẻ tiền mỗi epoch, sau đó dao động liên tục bên trong một **hình cầu nhiễu** giới hạn quanh $\hat{\mathbf{w}}$:
  $$\mathbb{E}\bigl[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2\bigr] \propto \frac{\eta\,\sigma^2}{|\mathcal{B}|}$$

<!--en:2f1571a1-->
- **Kiểm soát bán kính:** Giảm $\eta$ đi bốn lần (ô bên phải) hoặc tăng $|\mathcal{B}|$ lên bốn lần sẽ giảm một nửa bán kính hình cầu nhiễu; giảm dần $\eta_t \to 0$ sẽ hội tụ về đúng $\hat{\mathbf{w}}$.

<!--en:93fa4585-->
::: {.slide title="Vector hóa: vòng lặp Python so với hạt nhân ma trận"}

<!--en:4a0103de-->
[Hiệu năng hệ thống]{.kicker}

<!--en:8e9180bf-->
- **Loại bỏ chi phí điều phối:** Lặp trong Python phải chịu độ trễ trình thông dịch và khởi chạy hạt nhân 1000 lần, trong khi `X @ w + b` chỉ gọi một hạt nhân BLAS/GPU đã biên dịch (lưu ý đồng bộ hóa luồng GPU bất đồng bộ khi đo thời gian).

<!--en:66f50582-->
::: {.slide title="Nền tảng xác suất: mô hình nhiễu Gauss"}

<!--en:e113601a-->
[Vì sao dùng sai số bình phương?]{.kicker}

<!--en:51d21ae0-->
Năm 1809, Gauss đặt câu hỏi phân phối xác suất nào của sai số đo đạc $\epsilon$ khiến bình phương tối thiểu trở thành ước lượng tham số có khả năng xảy ra cao nhất:

<!--en:4d9e2c78-->
- **Nhiễu Gauss cộng tính ($y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$ với $\epsilon \sim \mathcal{N}(0, \sigma^2)$):**
  $$p(y \mid \mathbf{x}; \mathbf{w}, b) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Bigl(-\frac{(y - \mathbf{w}^\top \mathbf{x} - b)^2}{2\sigma^2}\Bigr)$$

<!--en:4425bea4-->
- **Độ phân tán chuẩn đồng phương sai:** Mọi mật độ có điều kiện $p(y \mid \mathbf{x})$ đều là đường cong hình chuông Gauss đặt tâm trên đường hồi quy $\mathbf{w}^\top\mathbf{x} + b$ với độ lệch chuẩn không đổi $\sigma$.

<!--en:4f363537-->
- **Đuôi nhẹ bậc hai:** Vì $(y - \hat{y})^2$ nằm trong $\exp(-\cdot / 2\sigma^2)$, một phần dư lệch $5\sigma$ chỉ có mật độ bằng $e^{-12.5} \approx 4 \times 10^{-6}$ so với đỉnh.

<!--en:0c9d61a6-->
::: {.slide title="Ước lượng hợp lý cực đại Gauss dẫn tới bình phương tối thiểu"}

<!--en:7467c2a2-->
[Thiết lập thống kê]{.kicker}

<!--en:73e52668-->
Với $n$ quan sát độc lập $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$, hàm hợp lý có điều kiện trên toàn tập dữ liệu phân tích thành tích $\prod_{i=1}^n p(y^{(i)} \mid \mathbf{x}^{(i)}; \mathbf{w}, b)$. Cực đại hóa hàm hợp lý tương đương với cực tiểu hóa âm log hợp lý (NLL):

<!--en:707bbd16-->
- **Bất biến theo $\sigma^2$:** Số hạng thứ nhất $\frac{n}{2}\log(2\pi\sigma^2)$ là hằng số không phụ thuộc vào $(\mathbf{w}, b)$.

<!--en:7b598a7e-->
- **Tương đương tuyệt đối:** Số hạng thứ hai là $\frac{n}{\sigma^2} L(\mathbf{w}, b)$, tức chính hàm mất mát sai số bình phương thực nghiệm nhân với hằng số dương $n / \sigma^2$.

<!--en:6c234556-->
**Công thức thiết kế mất mát từ hợp lý cực đại:** Cực tiểu hóa mất mát sai số bình phương cho ra chính xác ước lượng hợp lý cực đại $(\hat{\mathbf{w}}_{\textrm{MLE}}, \hat{b}_{\textrm{MLE}})$ dưới nhiễu Gauss cộng tính đồng phương sai, bất kể giá trị phương sai nhiễu $\sigma^2$.

<!--en:c5f5b271-->
::: {.slide title="Thiết kế hàm mất mát từ các phân phối nhiễu thay thế"}

<!--en:dc6329d9-->
[Vượt ra ngoài nhiễu Gauss]{.kicker}

<!--en:efe7a1c2-->
Thay thế mật độ nhiễu Gauss $p(\epsilon) \propto \exp(-l(\epsilon))$ giúp suy ra một cách hệ thống các hàm mất mát hồi quy bền vững và chuyên biệt cho từng miền bài toán thông qua $-\log p(y \mid \mathbf{x})$:

<!--en:c7196f25-->
- **Nhiễu Laplace $\to$ sai số tuyệt đối $\ell_1$:** Đuôi hàm mũ nặng $p(\epsilon) = \frac{1}{2\tau}e^{-|\epsilon|/\tau}$ dẫn tới $l(\hat{y}, y) = |\hat{y} - y|$, có dưới gradient $\operatorname{sign}(\hat{y} - y) \in \{\pm 1\}$ giúp chặn lực kéo của mọi điểm ngoại lai.

<!--en:33325d51-->
- **Mất mát Huber (trơn và bền vững):** Ghép trơn mặt bát bậc hai $\frac{1}{2}r^2$ cho phần dư nhỏ ($|r| \leq \delta$) với sườn tuyến tính $\delta(|r| - \delta/2)$ cho phần dư lớn ($|r| > \delta$).

<!--en:094347f1-->
- **Dữ liệu đếm Poisson ($y \in \{0, 1, \ldots\}$):** Mô hình hóa cường độ $\log \nu(\mathbf{x}) = \mathbf{w}^\top\mathbf{x} + b$ dẫn tới NLL lồi $l = \nu(\mathbf{x}) - y\log\nu(\mathbf{x})$.

<!--en:b0e2814e-->
::: {.slide title="Hồi quy tuyến tính dưới dạng mạng nơ-ron một tầng"}

<!--en:5491dcb0-->
[Cầu nối sang học sâu]{.kicker}

<!--en:993159c2-->
Theo ngôn ngữ mạng nơ-ron, hồi quy tuyến tính là một nơ-ron nhân tạo đơn lẻ – một **tầng kết nối đầy đủ** gồm $d$ đầu vào và $1$ nút đầu ra tuyến tính:

<!--en:503cf8b6-->
- **Tầng đầu vào ($x_1, \ldots, x_d$):** Chứa $d$ tọa độ đặc trưng thô (không được tính vào độ sâu số tầng vì không chứa tham số khả chỉnh).

<!--en:4931dcb8-->
- **Trọng số khớp thần kinh và đầu ra ($o_1$):** Mọi nút đầu vào $x_j$ đều nối tới nút đầu ra $o_1$ qua trọng số $w_j$, thực hiện phép tính $o_1 = \sum_{j=1}^d w_j x_j + b$.

<!--en:b263a641-->
- **Vì sao về sau cần xếp chồng nhiều tầng:** Ghép nối tiếp nhiều tầng affine mà không có hàm phi tuyến sẽ suy biến về một ánh xạ affine duy nhất; chèn các hàm kích hoạt theo từng phần tử ở chương MLP sẽ mở khóa năng lực xấp xỉ vạn năng.

<!--en:bae3fa0a-->
::: {.slide title="Kiểm tra khái niệm: tính trực giao, hình cầu nhiễu và hàm hợp lý"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:bc0b0d8f-->
Hãy giải ba câu hỏi sau từ các nguyên lý cơ bản trước khi xem lời giải:

<!--en:28805c1b-->
1. **Tổng phần dư bằng không:** Vì sao các phần dư $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$ của *mọi* phép khớp bình phương tối thiểu có hệ số điều chỉnh $b$ đều thỏa mãn $\sum_{i=1}^n r^{(i)} = 0$?

<!--en:bc66f459-->
2. **Kích thước batch so với hình cầu nhiễu:** Nếu bạn tăng kích thước minibatch từ $|\mathcal{B}| = 32$ lên $|\mathcal{B}| = 128$ ở tốc độ học $\eta$ cố định, khoảng cách bình phương ở trạng thái dừng $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2]$ thay đổi thế nào và tốc độ học nào sẽ khôi phục hình cầu nhiễu ban đầu?

<!--en:179659b0-->
3. **Tỷ số hợp lý tại điểm ngoại lai:** Dưới nhiễu có thang đo đơn vị, một phần dư $\epsilon = 10$ ít khả năng xảy ra hơn $\epsilon = 1$ bao nhiêu lần dưới phân phối $\mathcal{N}(0, 1)$ so với phân phối Laplace $p(\epsilon) = \frac{1}{2}e^{-|\epsilon|}$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:e4ed34ca-->
1. Ma trận thiết kế mở rộng $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$ chứa cột toàn số một $\mathbf{1}$, nên hệ phương trình chuẩn $\tilde{\mathbf{X}}^\top\mathbf{r} = \mathbf{0}$ bắt buộc $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$.

<!--en:dbbab666-->
2. Vì $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2] \propto \eta / |\mathcal{B}|$, tăng $|\mathcal{B}|$ gấp bốn lần làm giảm khoảng cách bình phương đi $4\times$ (giảm một nửa bán kính hình cầu); tăng tuyến tính tốc độ học lên $4\eta$ sẽ khôi phục tỷ số $\eta / |\mathcal{B}|$ ban đầu.

<!--en:a007591a-->
3. Tỷ số dưới phân phối Gauss: $e^{-(10^2 - 1^2)/2} = e^{-49.5} \approx 3 \times 10^{-22}$ (gần như không thể xảy ra, buộc đường thẳng phải nghiêng theo). Tỷ số dưới phân phối Laplace: $e^{-(10 - 1)} = e^{-9} \approx 1.2 \times 10^{-4}$ (hiếm nhưng vẫn hợp lý, nên hệ số góc bỏ qua điểm ngoại lai).

<!--en:ba43a2dd-->
::: {.slide title="Tóm tắt và các ý chính"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:d8eae15c-->
| Khái niệm | Dạng toán học | Chi phí tính toán / quy luật mở rộng | Vai trò và ý chính thực tiễn |

<!--en:be3ea6ce-->
| **Mô hình affine** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b = \tilde{\mathbf{X}}\tilde{\mathbf{w}}$ | $O(nd)$ phép toán mỗi lượt duyệt toàn tập | Một tầng kết nối đầy đủ; hệ số điều chỉnh $b$ giải phóng siêu phẳng khỏi gốc tọa độ |

<!--en:efb15270-->
| **Mất mát sai số bình phương** | $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ | Phép rút gọn $O(n)$ trên các phần dư | MLE chính xác dưới nhiễu $\mathcal{N}(0, \sigma^2)$; nhạy cảm với điểm ngoại lai đuôi nặng |

<!--en:1d045464-->
| **Hệ phương trình chuẩn** | $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}} = \tilde{\mathbf{X}}^\top\mathbf{y}$ | $O(nd^2 + d^3)$ qua QR/SVD (`lstsq`) | Phép chiếu trực giao $\mathbf{y}$ lên $\operatorname{col}(\tilde{\mathbf{X}})$; bất khả thi khi $d$ lớn |

<!--en:f3d0a309-->
| **SGD theo minibatch** | $\tilde{\mathbf{w}} \leftarrow \tilde{\mathbf{w}} - \frac{\eta}{|\mathcal{B}|}\tilde{\mathbf{X}}_{\mathcal{B}}^\top(\tilde{\mathbf{X}}_{\mathcal{B}}\tilde{\mathbf{w}} - \mathbf{y}_{\mathcal{B}})$ | $O(|\mathcal{B}|d)$ phép toán mỗi bước, độc lập với $n$ | Gradient không chệch có phương sai $\propto 1/|\mathcal{B}|$; dừng trong hình cầu nhiễu $\propto \eta/|\mathcal{B}|$ |

<!--en:8d329c26-->
| **Các hàm thay thế bền vững** | $\ell_1$: $\|\hat{\mathbf{y}} - \mathbf{y}\|_1 / n$; Huber $l_\delta$ | $O(|\mathcal{B}|d)$ mỗi bước dưới gradient | Suy ra từ MLE Laplace; chặn đóng góp gradient của mỗi điểm ngoại lai trong $\pm 1$ |
