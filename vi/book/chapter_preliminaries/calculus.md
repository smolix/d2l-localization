<!--en:5ed86b2f-->
# Giải tích

<!--en:4220625a-->
Ở Hy Lạp cổ đại, Archimedes đã tính diện tích hình tròn bằng cách nội tiếp các đa giác đều với số cạnh tăng dần $n \to \infty$ (:numref:`fig_circle_area`): khi các tam giác hẹp dần lại, chiều cao của chúng tiến tới bán kính $r$ còn tổng cạnh đáy của chúng tiến tới chu vi $2\pi r$, cho diện tích $\frac{1}{2} r (2\pi r) = \pi r^2$. Tư tưởng xấp xỉ các đại lượng cong bằng những mảnh tuyến tính đơn giản ở giới hạn bước chia vô cùng nhỏ chính là cội rễ của cả phép tính tích phân lẫn *phép tính vi phân*.

<!--en:6972b253-->
![Các đa giác đều 4, 5, 6 và 8 cạnh nội tiếp trong một đường tròn. Khi số cạnh tăng lên, diện tích đa giác tiến dần tới diện tích hình tròn.](../img/polygon-circle.svg)

<!--en:4737c3fd-->
Trong học sâu, phép tính vi phân chính là động cơ của *tối ưu hóa*. Huấn luyện mô hình đồng nghĩa với việc điều chỉnh bộ tham số của nó nhằm cực tiểu hóa một hàm mất mát vô hướng đo mức độ sai lệch giữa mô hình và các mẫu huấn luyện. Với hàng triệu hoặc hàng tỷ tham số, việc dò thử từng tham số theo lối thử–sai sẽ đòi hỏi hàng triệu lượt truyền xuôi chỉ cho một lần cập nhật. Thay vào đó, *đạo hàm* cho biết tốc độ biến thiên tức thời của mất mát theo từng tham số; gom toàn bộ đạo hàm riêng thành vector *gradient* giúp xác định hướng tăng dốc nhất, và *quy tắc dây chuyền* lắp ghép gradient xuyên qua nhiều tầng lồng nhau chỉ trong một lượt truyền ngược duy nhất.

<!--en:5fdcc53c-->
Trong mục này, chúng ta xây dựng khái niệm đạo hàm, gradient và quy tắc dây chuyền trên một ví dụ hồi quy tuyến tính xuyên suốt đủ nhỏ để kiểm tra bằng tay từng con số. Sang :numref:`sec_autograd`, ta sẽ thấy cách các framework học sâu tự động hóa những phép tính ấy cho chương trình bất kỳ.

<!--en:da5733be-->
## Đạo hàm

<!--en:410f022f-->
### Đạo hàm dưới góc nhìn giới hạn

<!--en:c07f7586-->
Giả sử một mô hình một tham số luôn dự đoán giá trị hằng $w$ cho mọi mẫu, và ta đánh giá nó trên ba mẫu huấn luyện có nhãn lần lượt là $1$, $1$ và $0$. Lấy tổng bình phương sai số cho ta

<!--en:1f3f0fd4-->
Tại $w = 1$, giá trị mất mát là $L(1) = 1$:

<!--en:49143084-->
Để quan sát cách $L(w)$ phản ứng trước một nhiễu loạn nhỏ $h \neq 0$, ta tính tỷ sai phân $\frac{L(1+h) - L(1)}{h}$ khi $h$ co nhỏ dần từ $10^{-1}$ xuống $10^{-5}$:

<!--en:4dbac01b-->
Khai triển $L(1+h) = 1 + 2h + 3h^2$ cho thấy $\frac{L(1+h) - L(1)}{h} = 2 + 3h \to 2$ khi $h \to 0$. Phát biểu một cách hình thức, với hàm số $f: \mathbb{R} \rightarrow \mathbb{R}$, *đạo hàm* của $f$ tại $x$ là giới hạn

<!--en:8965ea4d-->
Về mặt hình học, tỷ sai phân là hệ số góc của *đường cát tuyến* đi qua hai điểm $P = (x, f(x))$ và $Q = (x+h, f(x+h))$; khi $h \to 0$, cát tuyến quay về trùng với *đường tiếp tuyến* tại $P$ có hệ số góc $f'(x)$ (:numref:`fig_calc_secant_tangent`).

<!--en:fc6c518d-->
![Tỷ sai phân $(f(x+h)-f(x))/h$ là hệ số góc của cát tuyến đi qua $P$ và $Q$. Khi $h \to 0$, điểm $Q$ trượt về sát $P$ và cát tuyến trở thành tiếp tuyến tại $P$ có hệ số góc là $f'(x)$.](../img/calculus-secant-tangent.svg)

<!--en:440f161e-->
Không phải hàm số nào cũng khả vi tại mọi nơi: hàm $|x|$ có điểm gãy góc nhọn tại $x = 0$ (hệ số góc bằng $-1$ từ bên trái nhưng bằng $+1$ từ bên phải). Tệ hơn nữa, độ chính xác phân loại rời rạc gần như phẳng hoàn toàn ở khắp nơi ($f'(x) = 0$) và nhảy bậc gián đoạn ngay tại ranh giới đổi nhãn dự đoán, không cung cấp chút tín hiệu gradient nào. Đó là lý do các bộ phân loại luôn được huấn luyện bằng cách cực tiểu hóa những hàm mất mát đại diện trơn như entropy chéo (:numref:`fig_calc_surrogate`).

<!--en:0c1ae89c-->
![Lỗi 0–1 (nhận giá trị $1$ khi dự đoán sai, $0$ khi dự đoán đúng) và một hàm mất mát đại diện trơn vẽ theo điểm số $z$ (dương khi bộ phân loại dự đoán đúng). Lỗi 0–1 nằm ngang phẳng lặng ở cả hai phía quanh điểm nhảy bậc nên hệ số góc của nó không cho biết điều gì. Hàm mất mát đại diện dốc xuống ở mọi nơi và chỉ rõ cho các tham số biết phải dịch chuyển theo chiều nào.](../img/calculus-surrogate-loss.svg)

<!--en:f6f622c0-->
### Quy tắc lấy đạo hàm

<!--en:7edc5a78-->
Khi $y = f(x)$, ta ký hiệu $f'(x) = y' = \frac{dy}{dx} = \frac{df}{dx} = \frac{d}{dx} f(x) = Df(x)$. Đạo hàm của một số hàm sơ cấp thông dụng là

<!--en:d202ca95-->
và các phép tổ hợp giữa hai hàm khả vi $f, g$ tuân theo

<!--en:91fc6fb9-->
:numref:`fig_calc_product_rule` minh họa hình học quy tắc đạo hàm của tích thông qua diện tích hình chữ nhật kích thước $f(x) \times g(x)$ (chứng minh đầy đủ có tại :numref:`sec_mdl-single_variable_calculus`). Áp dụng các quy tắc trên cho $L(w) = 3w^2 - 4w + 2$ cho ngay $L'(w) = 6w - 4$, suy ra $L'(1) = 2$.

<!--en:05e15158-->
![Quy tắc đạo hàm của tích nhìn qua diện tích hình chữ nhật. Khi $x$ tăng thêm $h$, hai cạnh $f(x)$ và $g(x)$ tăng thêm xấp xỉ $f'(x) h$ và $g'(x) h$, làm diện tích tăng thêm hai dải mỏng cùng một ô góc nhỏ diện tích $f'(x) g'(x) h^2$ – đại lượng không đáng kể khi $h$ nhỏ.](../img/calculus-product-rule.svg)

<!--en:aa98099f-->
### Xấp xỉ tuyến tính bậc nhất và điểm cực tiểu

<!--en:ecac162d-->
Nhân $\frac{f(x+h) - f(x)}{h} \approx f'(x)$ với $h$ cho ta *xấp xỉ tuyến tính bậc nhất*

<!--en:973eeb45-->
Vì $L'(1) = 2 > 0$, giảm $w$ sẽ làm giảm hàm mất mát. Bước ngược chiều đạo hàm theo quy tắc $w \leftarrow w - \eta L'(w)$ với kích thước bước $\eta = 0.1$ đưa $w$ từ $1$ về $1 - 0.1(2) = 0.8$ và kéo $L$ giảm từ $1$ xuống $L(0.8) = 0.72$, rất sát mức dự đoán của tiếp tuyến là $1 + 2(-0.2) = 0.60$ (khoảng chênh $0.12$ chính là số hạng độ cong bậc hai $3h^2$ bị lược bỏ). Tại bất kỳ điểm cực tiểu địa phương trơn nào, tiếp tuyến đều phải nằm ngang ($f'(x) = 0$); giải phương trình $L'(w) = 6w - 4 = 0$ cho điểm cực tiểu toàn cục duy nhất $w^* = 2/3$ – đúng bằng trung bình mẫu của ba nhãn $1, 1, 0$.

<!--en:4658ee63-->
## Đạo hàm riêng và gradient

<!--en:7133f178-->
### Đạo hàm riêng

<!--en:74b944d0-->
Bây giờ hãy bổ sung cho bài toán ba mẫu các đầu vào vô hướng $0$, $1$ và $2$ ghép cặp tương ứng với ba nhãn $1$, $1$ và $0$, rồi khớp đường thẳng affine $w_1 + w_2 \cdot \textrm{input}$:

<!--en:7dbf47ff-->
Đối với hàm nhiều biến $y = f(x_1, \ldots, x_n)$, *đạo hàm riêng* theo biến $x_i$ chỉ làm nhiễu loạn tọa độ thứ $i$ trong khi giữ cố định toàn bộ các biến còn lại:

<!--en:279daf91-->
Tại $(w_1, w_2) = (1, 0)$, giữ cố định $w_2 = 0$ cho $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$ nên $\frac{\partial L}{\partial w_1}(1, 0) = 2$; giữ cố định $w_1 = 1$ cho $L(1, w_2) = 5w_2^2 + 4w_2 + 1$ có đạo hàm $10w_2 + 4$, nên $\frac{\partial L}{\partial w_2}(1, 0) = 4$ (:numref:`fig_calc_partial_slices`).

<!--en:991c3fdd-->
![Bề mặt mất mát $L(w_1, w_2)$ của mô hình đường thẳng quanh $\mathbf{w} = (1, 0)$ (chấm đen). Giữ $w_2 = 0$ cắt ra đường cong màu cam (mất mát của mô hình hằng); giữ $w_1 = 1$ cắt ra đường cong màu xanh lá. Hai tiếp tuyến của chúng tại chấm đen (nét đứt) có hệ số góc $\partial L / \partial w_1 = 2$ và $\partial L / \partial w_2 = 4$.](../img/calculus-partial-slices.svg)

<!--en:4716713d-->
Viết dưới dạng ma trận–vector (:numref:`sec_linear-algebra`) bằng cách xếp mỗi mẫu thành một hàng $(1, \textrm{input}_i)$ của ma trận $\mathbf{X}$, ta có

<!--en:29578a16-->
Ta có thể kiểm chứng bằng số các đạo hàm riêng này bằng cách định nghĩa hàm `line_loss(w)` cùng hàm sai phân hữu hạn `numerical_gradient(f, w, h=1e-6)` – lần lượt làm nhiễu từng tọa độ của `w` một lượng $h = 10^{-6}$ ở độ chính xác `float64`:

<!--en:c3351956-->
Đánh giá `numerical_gradient(line_loss, w)` tại $\mathbf{w} = (1, 0)$ tái tạo lại đúng cặp đạo hàm riêng giải tích $(2, 4)$ trong phạm vi sai số cắt cụt $O(h) \approx 10^{-6}$:

<!--en:f69ccbce-->
Lưu ý rằng `numerical_gradient` đòi hỏi thêm $n$ lần đánh giá hàm $f$ cho $n$ tham số – mức chi phí trở nên bất khả thi khi $n = 10^8$.

<!--en:72af8e7f-->
### Giới hạn độ chính xác số của sai phân hữu hạn

<!--en:94c23282-->
Sai phân hữu hạn còn vấp phải hiện tượng triệt tiêu dấu phẩy động khi chọn $h$ quá nhỏ. Trong biểu diễn độ chính xác hữu hạn (epsilon máy $\epsilon \approx 2.2 \times 10^{-16}$ ở `float64`, $\epsilon \approx 1.2 \times 10^{-7}$ ở `float32`), phép trừ hai số gần bằng nhau $f(x+h) - f(x)$ làm triệt tiêu các chữ số có nghĩa ở đầu (*triệt tiêu thảm khốc*) rồi đem phần dư làm tròn cỡ $\sim \epsilon$ chia cho $h$. Vì vậy, *sai số cắt cụt* ($\propto h$) và *sai số làm tròn* ($\propto \epsilon / h$) giằng co ngược chiều nhau:

<!--en:950c97dc-->
Để so sánh số học NumPy 64-bit với định dạng dấu phẩy động 32-bit được dùng mặc định trong học sâu, ta ép kiểu lưới bước `h` sang tensor framework kiểu `float32` ký hiệu là `h32`:

<!--en:17a8b425-->
Bây giờ ta tính `quotient_error(loss, 1, 2, ...)` tại $w = 1$ (nơi đạo hàm chính xác là $L'(1) = 2$) qua cả $61$ kích thước bước ở hai định dạng `float64` (`h`) và `float32` (`h32`), vẽ đè thêm đường sai số cắt cụt $3h$ cùng đường tiệm cận làm tròn $\epsilon / h$ của `float32`:

<!--en:0937cbaa-->
Cân bằng hai thành phần $3h \approx \epsilon / h$ đặt kích thước bước tối ưu tại $h^* \approx \sqrt{\epsilon / 3}$, làm mất đứt một nửa số chữ số có nghĩa của định dạng số (sai số tốt nhất chỉ đạt $\sim 10^{-8}$ tại $h \approx 10^{-8}$ trong `float64`, và $\sim 10^{-4}$ tại $h \approx 10^{-4}$ trong `float32`). Phép lấy đạo hàm giải tích qua quy tắc dây chuyền tránh được cả chi phí $O(n)$ lẫn mức tổn hao độ chính xác $\sqrt{\epsilon}$, chỉ để dành sai phân hữu hạn `float64` cho các bài kiểm thử đơn vị đối chiếu gradient.

<!--en:4f6e3e89-->
### Gradient và hướng hạ dốc nhất

<!--en:14b6cb3a-->
Ghép nối toàn bộ $n$ đạo hàm riêng của hàm $f: \mathbb{R}^n \to \mathbb{R}$ tạo thành vector *gradient* $\nabla_{\mathbf{x}} f(\mathbf{x}) = (\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n})^\top$ (có cùng kích thước với $\mathbf{x}$), tổng quát hóa :eqref:`eq_calculus-linear-1d` cho nhiễu loạn đồng thời $\mathbf{h} \in \mathbb{R}^n$:

<!--en:5c5f70c8-->
Với một bước dịch chuyển $\mathbf{h} = t\mathbf{d}$ có độ dài $t > 0$ dọc theo vector đơn vị $\mathbf{d}$ ($\|\mathbf{d}\|_2 = 1$), :eqref:`eq_dot_cos` cho $f(\mathbf{x} + t\mathbf{d}) - f(\mathbf{x}) \approx t\,\|\nabla f(\mathbf{x})\|\cos\theta$. Như vậy, $\nabla f(\mathbf{x})$ chỉ theo hướng *tăng dốc nhất* ($\theta = 0^\circ$), $-\nabla f(\mathbf{x})$ chỉ theo hướng *hạ dốc nhất* ($\theta = 180^\circ$) và $\nabla f(\mathbf{x})$ luôn vuông góc với đường đồng mức đi qua $\mathbf{x}$ ($\theta = 90^\circ$) (:numref:`fig_calc_gradient_field`).

<!--en:b4eb400a-->
![Các đường đồng mức của hàm mất mát $L(w_1, w_2)$ trên mô hình đường thẳng. Các vector gradient (màu đỏ) vuông góc với đường đồng mức tại điểm gốc của chúng và hướng lên dốc. Xuất phát từ $\mathbf{w} = (1, 0)$ (chấm đen), hạ gradient với $\eta = 0.1$ (màu cam) bước dọc theo $-\nabla L$ – hướng không chỉ thẳng về điểm cực tiểu – nên đi zíc-zắc dần về đích.](../img/calculus-gradient-field.svg)

<!--en:5b0e695d-->
Tính chất này dẫn thẳng tới thuật toán *hạ gradient*, $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$: xuất phát từ $\mathbf{w} = (1, 0)$ với tốc độ học $\eta = 0.1$, một bước cập nhật đưa tham số tới $(1, 0) - 0.1(2, 4) = (0.8, -0.4)$, cắt giảm mất mát từ $1.0$ xuống $0.4$. Vì sao hướng hạ dốc nhất lại lắc zíc-zắc qua lại ngang thung lũng trong :numref:`fig_calc_gradient_field` thay vì nhắm thẳng tới điểm cực tiểu toàn cục $\mathbf{w}^* = (7/6, -1/2)$? Bởi "dốc nhất" được đo trên mỗi đơn vị độ dài bước Euclid $\|\mathbf{h}\|_2$, vốn phụ thuộc vào đơn vị đo của từng tọa độ: kéo giãn một trục đặc trưng sẽ làm dẹt các đường đồng mức và bẻ nghiêng $-\nabla L$ lệch khỏi điểm cực tiểu – đó là lý do chuẩn hóa đặc trưng (:numref:`sec_pandas`) và tiền điều kiện hóa độ cong (:numref:`chap_optimization`) đóng vai trò sống còn trong thực hành.

<!--en:dba3e234-->
### Đồng nhất thức giải tích ma trận

<!--en:48b96484-->
Ba đồng nhất thức gradient vector dưới đây (:numref:`sec_mdl-matrix-calculus`) cho phép lấy đạo hàm các biểu thức vector gọn gàng mà không cần viết bung từng tọa độ:

<!--en:43c872a0-->
Khai triển $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2 = \mathbf{w}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{w} - 2(\mathbf{X}^\top\mathbf{y})^\top\mathbf{w} + \mathbf{y}^\top\mathbf{y}$ rồi áp dụng các quy tắc trên cho ta

<!--en:67a5b0f2-->
Diễn đạt bằng lời, mỗi thành phần của gradient bằng hai lần tích vô hướng giữa cột đặc trưng tương ứng của $\mathbf{X}$ với vector phần dư $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$; tại điểm tối ưu $\nabla L(\mathbf{w}^*) = \mathbf{0}$, vector sai số dự đoán trực giao với mọi cột đặc trưng.

<!--en:ce6ecec8-->
## Quy tắc dây chuyền

<!--en:6f8e0b0d-->
Mạng học sâu ghép hợp nhiều tầng lồng nhau $y = f_L(f_{L-1}(\cdots f_1(\mathbf{x})\cdots))$; muốn lấy đạo hàm của các hàm hợp mà không phải nhân bung biểu thức, ta dựa vào *quy tắc dây chuyền*.

<!--en:ec5a11eb-->
Đối với các hàm vô hướng $z = f(u)$ và $u = g(x)$, tốc độ biến thiên nhân nối tiếp với nhau: $\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$. Tổng quát hơn, nếu $z = f(u_1, \ldots, u_m)$ trong đó mỗi $u_j = g_j(x_1, \ldots, x_n)$, tốc độ biến thiên nhân dọc theo từng đường đi $x_i \to u_j \to z$ rồi cộng gộp qua tất cả các đường đi song song:

<!--en:04b6fd58-->
trong đó $\mathbf{J} \in \mathbb{R}^{m \times n}$ là *ma trận Jacobi* của $\mathbf{u}$ theo $\mathbf{x}$ với các phần tử $J_{ji} = \frac{\partial u_j}{\partial x_i}$. Đối với ánh xạ affine $\mathbf{u} = \mathbf{A}\mathbf{x} - \mathbf{y}$, ma trận Jacobi đơn giản là $\mathbf{J} = \mathbf{A}$.

<!--en:c0949c8c-->
Rất đáng để tự giải tay một ví dụ nhỏ. Xét $z = u^2 + v$ với $u = x_1 x_2$ và $v = x_2^2$, tính tại $(x_1, x_2) = (1, 2)$. Đầu vào $x_2$ đi tới $z$ qua hai đường song song: một đường qua $u$ và một đường qua $v$ (:numref:`fig_calc_chain_paths`). Mỗi đường đóng góp tích các đạo hàm cục bộ trên đường đó, rồi hai phần đóng góp cộng lại với nhau: $\partial z / \partial x_2 = 4 \cdot 1 + 1 \cdot 4 = 8$.

<!--en:02554915-->
![Quy tắc dây chuyền cho $z = u^2 + v$ với $u = x_1 x_2$ và $v = x_2^2$ tại $(x_1, x_2) = (1, 2)$. Mỗi ô hiển thị giá trị của biến (màu đen) và đạo hàm của $z$ theo biến đó (màu đỏ), còn mỗi mũi tên đỏ mang đạo hàm cục bộ. Các đạo hàm nhân dọc theo từng đường và cộng lại tại nơi hai đường gặp nhau như ở nút $x_2$.](../img/calculus-parallel-dag.svg)

<!--en:f63a3677-->
Tách hàm mất mát đường thẳng $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ thành hai chặng gồm (1) phần dư bên trong $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ có ma trận Jacobi $\mathbf{J} = \mathbf{X}$ và (2) bình phương chuẩn bên ngoài $L = \|\mathbf{r}\|^2$ có gradient $\nabla_{\mathbf{r}} L = 2\mathbf{r}$, quy tắc dây chuyền nhiều biến khôi phục $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r})$ qua hai lượt tính:

<!--en:6936402f-->
*Lượt truyền xuôi* tính $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ và $L = \mathbf{r}^\top\mathbf{r}$; *lượt truyền ngược* (*lan truyền ngược*) nhân $2\mathbf{r}$ với $\mathbf{X}^\top$, tính ra gradient chính xác theo toàn bộ tham số với chi phí xấp xỉ chỉ bằng một lần đánh giá truyền xuôi. Sang :numref:`sec_autograd`, chúng ta sẽ bàn giao công đoạn truyền ngược cơ học này cho bộ máy vi phân tự động của framework.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:825f904e-->
Đạo hàm $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ cho biết hệ số góc của tiếp tuyến và phép xấp xỉ tuyến tính cục bộ $f(x+h) \approx f(x) + f'(x)h$. Đối với hàm nhiều biến $f: \mathbb{R}^n \to \mathbb{R}$, vector gradient $\nabla_{\mathbf{x}} f(\mathbf{x})$ tập hợp toàn bộ các đạo hàm riêng, thỏa mãn $f(\mathbf{x}+\mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}$ và chỉ theo hướng tăng dốc nhất (vuông góc với các đường đồng mức), tạo nền tảng cho thuật toán hạ gradient $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$. Không giống sai phân hữu hạn vốn tốn $O(n)$ lần đánh giá hàm và mất độ chính xác vì hiện tượng triệt tiêu thảm khốc ($\sim \sqrt{\epsilon}$), quy tắc dây chuyền nhiều biến $\nabla_{\mathbf{x}} z = \mathbf{J}^\top \nabla_{\mathbf{u}} z$ lan truyền ngược gradient chính xác từ hàm mất mát về mọi tham số chỉ trong một lượt truyền ngược duy nhất (*lan truyền ngược*).

<!--en:2294243a-->
## Bài tập

<!--en:11ffcb1a-->
1. **Lấy đạo hàm của $x^x$ khi cả cơ số lẫn số mũ cùng biến thiên.** Với $x > 0$, xét hàm số $f(x) = x^x$, trong đó biến $x$ xuất hiện ở cả cơ số lẫn số mũ.
    1. Hãy giải thích vì sao việc chỉ áp dụng quy tắc lũy thừa (coi số mũ là hằng số để ra $x \cdot x^{x-1} = x^x$) hoặc chỉ áp dụng quy tắc hàm mũ (coi cơ số là hằng số để ra $x^x \log x$) đều sai.
    1. Hãy viết lại $x^x = e^{x \log x}$ rồi áp dụng quy tắc dây chuyền và quy tắc tích để tìm $f'(x)$. Hãy để ý rằng đạo hàm đúng chính là *tổng* của hai kết quả ngây thơ ở câu 1; hãy giải thích hiện tượng này bằng quy tắc dây chuyền hai biến đặt lên hàm $g(u, v) = u^v$ dọc theo đường $u = x, v = x$.

<!--en:e70f34e9-->
1. **Vì sao sai số bình phương dẫn tới trung bình cộng còn sai số tuyệt đối dẫn tới trung vị.** Giả sử một mô hình một tham số dự đoán giá trị hằng $w \in \mathbb{R}$ cho $n$ mẫu huấn luyện có các nhãn vô hướng $y_1, \ldots, y_n$.
    1. Hãy lấy đạo hàm tổng bình phương sai số $L_2(w) = \sum_{i=1}^n (w - y_i)^2$ theo $w$, cho đạo hàm bằng không và chứng minh rằng điểm cực tiểu duy nhất chính là *trung bình cộng* mẫu $w^* = \frac{1}{n}\sum_{i=1}^n y_i$.
    1. Bây giờ xét tổng sai số tuyệt đối $L_1(w) = \sum_{i=1}^n |w - y_i|$. Hãy chứng minh rằng tại bất kỳ điểm $w$ nào không trùng với các nhãn $y_i$, đạo hàm $L_1'(w)$ bằng số lượng nhãn nhỏ hơn ngặt $w$ trừ đi số lượng nhãn lớn hơn ngặt $w$. Tại những giá trị $w$ nào thì $L_1'(w)$ không tồn tại? Từ đó kết luận rằng $L_1(w)$ đạt cực tiểu tại bất kỳ *trung vị* mẫu nào của tập $\{y_1, \ldots, y_n\}$.
    1. Với bốn nhãn $\{1, 1, 0, 10\}$, hãy tính điểm cực tiểu $L_2$ (trung bình cộng) và điểm cực tiểu $L_1$ (trung vị). Mỗi điểm cực tiểu thay đổi ra sao nếu nhãn ngoại lai $10$ bị nhiễu hỏng thành $100$?

<!--en:8d227e94-->
1. **Gradient của chuẩn Euclid.** Hãy tính gradient $\nabla_{\mathbf{x}} f(\mathbf{x})$ của chuẩn Euclid không bình phương $f(\mathbf{x}) = \|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2}$ tại vector khác không bất kỳ $\mathbf{x} \neq \mathbf{0}$, và kiểm chứng rằng $\|\nabla_{\mathbf{x}} f(\mathbf{x})\|_2 = 1$ tại mọi nơi gradient tồn tại. Chuyện gì xảy ra với gradient tại gốc tọa độ $\mathbf{x} = \mathbf{0}$, và vì sao?

<!--en:5253e0cf-->
1. **Tính ổn định kích thước bước của hạ gradient.** Xét bài toán cực tiểu hóa mặt parabol đẳng hướng $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$ bằng phép cập nhật hạ gradient $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$ với tốc độ học $\eta > 0$.
    1. Xuất phát từ $\mathbf{x}_0 = (1, 1)^\top$, hãy tính $\mathbf{x}_1$ và giá trị mục tiêu mới $f(\mathbf{x}_1)$ sau một bước duy nhất ứng với ba lựa chọn tốc độ học: $\eta = 0.1$, $\eta = 1.0$ và $\eta = 2.0$.
    1. Hãy viết công thức dạng đóng của $\mathbf{x}_{k+1}$ theo $\mathbf{x}_k$ và $\eta$. Với miền tốc độ học $\eta > 0$ nào thì một bước hạ gradient làm giảm ngặt $f(\mathbf{x})$ từ mọi điểm xuất phát khác không $\mathbf{x}_k \neq \mathbf{0}$? Giá trị đặc biệt nào của $\eta$ nhảy thẳng tới điểm cực tiểu toàn cục $\mathbf{x}^* = \mathbf{0}$ chỉ sau một bước, và chuyện gì xảy ra khi $\eta > 1$?
    1. Hãy xác định các điểm dừng $\mathbf{x}$ mà tại đó một bước hạ gradient giữ nguyên vector tham số không đổi ($\mathbf{x}_{k+1} = \mathbf{x}_k$), xét cho cả hàm $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$ lẫn một hàm mục tiêu khả vi tổng quát $f$.

<!--en:2aa487b4-->
1. [code] **Sai phân trung tâm so với sai phân tiến.** ● *Sai phân tiến* một phía $\frac{f(x+h) - f(x)}{h}$ phân tích trong mục này có sai số cắt cụt cỡ $O(h)$. *Sai phân trung tâm* đối xứng

   $$\frac{f(x+h) - f(x-h)}{2h}$$

   đánh giá $f$ tại cả $x+h$ lẫn $x-h$ để các số hạng bậc hai gây sai số cỡ $O(h)$ tự triệt tiêu nhau. Hãy viết phiên bản sai phân trung tâm cho hàm `quotient_error` và đánh giá nó trên lưới logarit của các giá trị $h$ ở định dạng `float64`:
    1. Với hàm mất mát bậc hai $L(w) = 3w^2 - 4w + 2$ tại $w = 1$, hãy vẽ đường cong sai số của sai phân tiến và sai phân trung tâm trên cùng hệ trục log–log. Vì sao sai số của sai phân trung tâm rơi thẳng xuống mức epsilon máy ($\sim 10^{-16}$) ngay cả ở bước lớn $h = 10^{-1}$ khi áp dụng trên hàm bậc hai?
    1. Bây giờ hãy lặp lại phép so sánh trên một hàm không phải bậc hai là $f(x) = e^x$ tại $x = 0$ (nơi $f'(0) = 1$). Hãy so sánh độ dốc của nhánh sai số cắt cụt khi $h$ lớn ở đường sai phân trung tâm với nhánh có hệ số góc bằng $1$ của sai phân tiến, tìm kích thước bước tối ưu $h^*$ cùng mức sai số nhỏ nhất đạt được của từng phương pháp, và giải thích cả hai dựa vào khai triển Taylor $e^{\pm h} = 1 \pm h + \frac{h^2}{2} \pm \frac{h^3}{6} + \cdots$.

<!--en:d457ddb3-->
1. [code] **Kiểm tra gradient trong `float64` so với `float32`.** ● Dù sai phân hữu hạn quá chậm để dùng khi huấn luyện, sai phân hữu hạn trung tâm lại là tiêu chuẩn vàng để viết kiểm thử đơn vị đối chiếu các công thức gradient tính tay hoặc hạt nhân tùy biến.
    1. Hãy viết hàm `central_gradient(f, x, h=1e-5)` ước lượng $\nabla f(\mathbf{x})$ cho $f: \mathbb{R}^n \to \mathbb{R}$ bằng sai phân trung tâm. Hãy chạy hàm ở định dạng `float64` để kiểm tra đồng nhất thức gradient dạng toàn phương $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ trên một ma trận *không đối xứng* ngẫu nhiên $\mathbf{A}$ cỡ $5 \times 5$ tại vector ngẫu nhiên $\mathbf{x} \in \mathbb{R}^5$, rồi báo cáo sai số tương đối lớn nhất qua năm tọa độ.
    1. Tiếp theo, hãy chạy cùng phép kiểm tra đó đối chiếu với công thức *sai* là $2\mathbf{A}\mathbf{x}$ (lỗi rất hay gặp khi quên rằng $\mathbf{A}$ không đối xứng). Lúc này sai số tương đối lớn đến mức nào?
    1. Cuối cùng, hãy lặp lại phép kiểm tra công thức đúng $(\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ ở định dạng 32-bit `float32` dùng tensor của framework qua $h \in \{10^{-1}, 10^{-2}, \ldots, 10^{-6}\}$. Giá trị $h$ nào đạt sai số tương đối nhỏ nhất trong `float32`, vì sao nó khác với bước tối ưu $h^* \approx 10^{-4}$ của sai phân tiến, và ngưỡng sai số tương đối nào phân tách rõ ràng một bản lập trình gradient đúng với một bản lập trình có lỗi trong `float32`?

<!--en:f162ccbe-->
[Thảo luận](https://d2l.discourse.group/t/32)

<!--en:c02ea5db-->
[Thảo luận](https://d2l.discourse.group/t/33)

<!--en:6e9d2b15-->
[Thảo luận](https://d2l.discourse.group/t/197)

<!--en:1575f8ea-->
[Thảo luận](https://d2l.discourse.group/t/17969)

<!--en:0cc0fd39-->
Giải tích vi phân: đạo hàm, gradient, ma trận Jacobi và quy tắc dây chuyền<br>**xấp xỉ tuyến tính cục bộ · hệ số góc tiếp tuyến · hạ dốc nhất · đồ thị tính toán DAG · giới hạn sai phân hữu hạn**

<!--en:9b0361c4-->
::: {.slide title="Vì sao giải tích dẫn đường cho việc học: chiếc la bàn của tối ưu hóa"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:b0b2ea51-->
- **Hàm mất mát đại diện trơn thay thế độ chính xác 0–1 phẳng:** Hàm lỗi bậc thang có độ dốc bằng không gần như ở khắp nơi; các hàm mất mát trơn (entropy chéo, MSE) cung cấp tiếp tuyến cục bộ $f(x+h) \approx f(x) + f'(x)h$.

<!--en:7233b752-->
- **Một vector gradient so với $d+1$ phép thăm dò mù:** Làm nhiễu từng trọng số một trên $d = 10^9$ trọng số tốn $10^9$ lượt truyền xuôi, trong khi $\nabla_{\mathbf{w}}\mathcal{L}$ chỉ ra hướng tăng trên cả $d$ tọa độ chỉ trong một lượt truyền ngược.

<!--en:83777c05-->
::: {.slide title="Từ hệ số góc cát tuyến đến đạo hàm"}

<!--en:bd012d73-->
[Giải tích một biến]{.kicker}

<!--en:fbf2101b-->
- **Đạo hàm** $f'(x)$ là tốc độ biến thiên tức thời – giới hạn của **hệ số góc cát tuyến** đi qua $(x, f(x))$ và $(x+h, f(x+h))$ khi $h \to 0$:
  $$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

<!--en:fd6e97a0-->
- Trên hàm $L(w) = 3w^2 - 4w + 2$ tại $w = 1$, khai triển $L(1+h) = 1 + 2h + 3h^2$ cho $\frac{L(1+h)-L(1)}{h} = 2 + 3h \to 2$:

<!--en:2de1039e-->
::: {.slide title="Trực quan hóa tiếp tuyến như một xấp xỉ tuyến tính cục bộ"}

<!--en:2e4fe053-->
[Tính tuyến tính cục bộ]{.kicker}

<!--en:9b1d2771-->
- **Khai triển Taylor bậc nhất quanh $a$:**
  $$f(x) \approx f(a) + f'(a)(x - a)$$
  Tại $w = 1$ ($L(1) = 1$, $L'(1) = 2$), đường tiếp tuyến là $T(w) = 1 + 2(w - 1) = 2w - 1$.

<!--en:53adeff8-->
- **Vì sao tính tuyến tính cục bộ bảo chứng cho hạ gradient:** Với bước dịch chuyển nhỏ $\Delta w = -\eta L'(w)$ và tốc độ học $\eta > 0$:
  $$L\big(w - \eta L'(w)\big) \approx L(w) - \eta \big[L'(w)\big]^2 < L(w)$$

<!--en:c87398d1-->
- Bước từ $w = 1$ với $\eta = 0.1$ cho $w = 1 - 0.1(2) = 0.8$, hạ $L$ từ $1.0$ xuống $0.72$ (dự đoán của tiếp tuyến: $0.60$). Giải $L'(w^*) = 6w^* - 4 = 0$ tìm được điểm cực tiểu toàn cục $w^* = 2/3$.

<!--en:d422adfc-->
::: {.slide title="Quy tắc đạo hàm sơ cấp và quy tắc đạo hàm của tích"}

<!--en:8761149c-->
[Đạo hàm giải tích]{.kicker}

<!--en:65cfcb23-->
| Hàm số | Đạo hàm $\frac{d}{dx}$ | Quy tắc | Công thức |

<!--en:3ae81821-->
| Hằng số $C$ | $0$ | **Tuyến tính** | $(\alpha u + \beta v)' = \alpha u' + \beta v'$ |

<!--en:48112488-->
| Lũy thừa $x^n$ | $n x^{n-1}$ | **Tích** | $(u\,v)' = u'v + u\,v'$ |

<!--en:3def97e7-->
| Hàm mũ $e^x$ | $e^x$ | **Thương** | $(u/v)' = (u'v - u\,v')/v^2$ |

<!--en:df4c84c5-->
| Logarit $\ln x$ | $1/x$ | **$3w^2 - 4w + 2$** | $3(2w) - 4(1) = 6w - 4$ |

<!--en:f94a93c3-->
- **Hình học quy tắc tích:** Mở rộng hình chữ nhật $f(x)g(x)$ thêm một lượng $h$ sẽ cộng thêm hai dải hẹp $g(x)f'(x)h + f(x)g'(x)h$ cùng một góc nhỏ cỡ $O(h^2)$ tiêu biến khi $h \to 0$.

<!--en:ef667715-->
::: {.slide title="Đạo hàm riêng: cắt lát một bề mặt nhiều biến"}

<!--en:a36b8745-->
[Giải tích nhiều biến]{.kicker}

<!--en:f0c122a0-->
- Với $f: \mathbb{R}^n \to \mathbb{R}$, **đạo hàm riêng** $\frac{\partial f}{\partial x_i}$ giữ cố định mọi tọa độ ngoại trừ $x_i$, đo hệ số góc của một lát cắt 1D:
  $$\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_n)}{h}$$

<!--en:9747374f-->
- Trên hàm mất mát đường thẳng $L(w_1, w_2) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ tại $\mathbf{w} = (1, 0)$, hai lát cắt là $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$ và $L(1, w_2) = 5w_2^2 + 4w_2 + 1$, cho $\frac{\partial L}{\partial w_1} = 2$ và $\frac{\partial L}{\partial w_2} = 4$:

<!--en:4ea1b61f-->
::: {.slide title="Vector gradient: hướng tăng dốc nhất, hạ dốc nhất và đường đồng mức"}

<!--en:3353e0e3-->
[Hình học gradient]{.kicker}

<!--en:74437d8b-->
- Xếp chồng cả $n$ đạo hàm riêng tạo nên vector **gradient** $\nabla_{\mathbf{x}} f(\mathbf{x}) = \big[\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n}\big]^\top \in \mathbb{R}^n$.

<!--en:0f24fd93-->
- Theo bất đẳng thức Cauchy–Schwarz, tốc độ biến thiên theo hướng vector đơn vị $\mathbf{u}$ hợp góc $\theta$ với $\nabla f(\mathbf{x})$ là $D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \mathbf{u} = \|\nabla f(\mathbf{x})\|_2 \cos\theta$:
  - **Tăng dốc nhất ($\theta = 0^\circ$):** $\nabla f(\mathbf{x})$ chỉ thẳng hướng lên dốc.
  - **Hạ dốc nhất ($\theta = 180^\circ$):** $-\nabla f(\mathbf{x})$ chỉ thẳng hướng xuống dốc.
  - **Vuông góc với đường đồng mức ($\theta = 90^\circ$):** $D_{\mathbf{u}} f = 0$ dọc theo các đường đồng mức $f(\mathbf{x}) = c$.

<!--en:17539517-->
::: {.slide title="Xấp xỉ tuyến tính nhiều biến và bước cập nhật hạ gradient"}

<!--en:106df48d-->
[Tối ưu hóa bậc nhất]{.kicker}

<!--en:8cf03165-->
Làm nhiễu đồng thời cả $n$ tọa độ một lượng $\boldsymbol{\epsilon} \in \mathbb{R}^n$ sẽ cộng tổng các lượng biến thiên tuyến tính trên từng trục:

<!--en:8a82567b-->
- **Bảo đảm giảm cục bộ:** Chọn bước hạ gradient $\boldsymbol{\epsilon} = -\eta \nabla_{\mathbf{x}} f(\mathbf{x})$ với tốc độ học nhỏ $\eta > 0$ cho ta:
  $$f\big(\mathbf{x} - \eta \nabla_{\mathbf{x}} f(\mathbf{x})\big) \approx f(\mathbf{x}) - \eta \big\|\nabla_{\mathbf{x}} f(\mathbf{x})\big\|_2^2 \le f(\mathbf{x})$$

<!--en:2421b398-->
- Chừng nào $\nabla_{\mathbf{x}} f(\mathbf{x}) \neq \mathbf{0}$ và $\eta$ đủ nhỏ để xấp xỉ tuyến tính còn hiệu lực thì mỗi bước đi đều làm $f$ giảm ngặt.

<!--en:623ff18a-->
- **Vì sao hạ gradient đi zíc-zắc:** Trên mô hình đường thẳng tại $\mathbf{w}_0 = [1, 0]^\top$, $\nabla L(\mathbf{w}_0) = [2, 4]^\top$. Một bước với $\eta = 0.1$ cập nhật:
  $$\mathbf{w}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix} - 0.1 \begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 0.8 \\ -0.4 \end{bmatrix}, \quad L(\mathbf{w}_1) = 0.40 < 1.0$$

<!--en:37669c17-->
- Vì $-\nabla L$ vuông góc với các đường đồng mức *hình elip* chứ không hướng thẳng về tâm $\mathbf{w}^* = [7/6, -1/2]^\top$, quỹ đạo đi zíc-zắc dọc xuống thung lũng.

<!--en:a3bdabb4-->
::: {.slide title="Quy tắc dây chuyền nhiều biến và đồ thị tính toán DAG"}

<!--en:f5f26c40-->
[Hàm hợp và đồ thị DAG]{.kicker}

<!--en:073f9d6b-->
- **Quy tắc dây chuyền một nhánh:** Khi $z = f(u)$ và $u = g(x)$, các độ nhạy cục bộ nhân với nhau dọc theo chuỗi cạnh $x \to u \to z$:
  $$\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$$

<!--en:c1ea5a0b-->
- **Quy tắc dây chuyền nhiều biến trên DAG:** Khi $y = f(\mathbf{u})$ phụ thuộc vào các nút trung gian $u_1, \ldots, u_m$ và mỗi $u_i = g_i(\mathbf{x})$ phụ thuộc vào đầu vào $x_1, \ldots, x_n$:
  $$\frac{\partial y}{\partial x_j} = \sum_{i=1}^m \frac{\partial y}{\partial u_i} \frac{\partial u_i}{\partial x_j} \quad \Longleftrightarrow \quad \nabla_{\mathbf{x}} y = \mathbf{J}^\top \nabla_{\mathbf{u}} y$$

<!--en:3f877869-->
- **Quy tắc trên đồ thị:** Nhân các trọng số cạnh (đạo hàm cục bộ) dọc theo từng đường đi có hướng từ $x_j$ tới $y$, sau đó **lấy tổng qua tất cả các đường đi song song**.

<!--en:ef967a43-->
::: {.slide title="Ví dụ giải chi tiết: cộng các đường đi song song trên đồ thị DAG"}

<!--en:554e0ed7-->
[Quy tắc dây chuyền nhiều biến trong thực hành]{.kicker}

<!--en:f5ceab83-->
Xét $z = u^2 + v$ với $u = x_1 x_2$ và $v = x_2^2$ tại $(x_1, x_2) = (1, 2)$:

<!--en:701e3104-->
- **Truyền xuôi (xanh dương):** $u = 2,\; v = 4 \implies z = 2^2 + 4 = 8$.

<!--en:0f568de6-->
- **Truyền ngược (đỏ):** Hai biến liên hợp thượng nguồn là $\frac{\partial z}{\partial u} = 2u = 4$ và $\frac{\partial z}{\partial v} = 1$:
  $$\frac{\partial z}{\partial x_1} = 4 \cdot 2 = 8, \quad \frac{\partial z}{\partial x_2} = 4(1) + 1(4) = 8$$

<!--en:6098f9b6-->
- Tái sử dụng giá trị số $\frac{\partial z}{\partial u} = 4$ giúp tránh việc phải khai triển đại số biểu thức $z(x_1, x_2)$.

<!--en:710b680e-->
::: {.slide title="Đồng nhất thức giải tích ma trận và ma trận Jacobi hàm vector"}

<!--en:08e5232d-->
[Giải tích vector và ma trận]{.kicker}

<!--en:ed87852b-->
| Biểu thức | Hàm số $f(\mathbf{x})$ | Gradient / ma trận Jacobi | Ứng dụng trong học sâu |

<!--en:f7baacb3-->
| **Dạng tuyến tính** | $\mathbf{a}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$ | Nơ-ron tuyến tính $\mathbf{w}^\top \mathbf{x} + b$ |

<!--en:0569b947-->
| **Dạng toàn phương** | $\mathbf{x}^\top \mathbf{A} \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ | Số hạng ma trận Hesse ($2\mathbf{A}\mathbf{x}$ nếu $\mathbf{A} = \mathbf{A}^\top$) |

<!--en:1cd38ae2-->
| **Bình phương chuẩn $L_2$** | $\|\mathbf{x}\|_2^2 = \mathbf{x}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}\|\mathbf{x}\|_2^2 = 2\mathbf{x}$ | Suy giảm trọng số và phần dư MSE |

<!--en:ad10c17c-->
| **Bình phương tối thiểu** | $\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ | $\nabla_{\mathbf{w}} L = 2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ | Gradient theo batch của hồi quy tuyến tính |

<!--en:441ef7f1-->
| **Ánh xạ vector** | $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n},\; (\mathbf{J}_{\mathbf{f}})_{ij} = \frac{\partial f_i}{\partial x_j}$ | Ghép nối tầng: $\mathbf{J}_{\mathbf{f} \circ \mathbf{g}} = \mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$ |

<!--en:4c9b0701-->
Với mọi ánh xạ affine $\mathbf{u} = \mathbf{A}\mathbf{x} + \mathbf{b}$, ta có $\mathbf{J}_{\mathbf{u}}(\mathbf{x}) = \mathbf{A}$, nên việc lan truyền ngược $\nabla_{\mathbf{u}} y$ chính là phép nhân với $\mathbf{A}^\top$: $\nabla_{\mathbf{x}} y = \mathbf{A}^\top \nabla_{\mathbf{u}} y$.

<!--en:dc5877d2-->
::: {.slide title="Từ quy tắc dây chuyền đến lan truyền ngược: tích vector–Jacobi"}

<!--en:37c3ee3d-->
[Lượt truyền xuôi và truyền ngược]{.kicker}

<!--en:abcf1fe8-->
- **Đồ thị hai chặng ($\mathbf{w} \to \mathbf{r} \to L$):** Lượt truyền xuôi tính $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ và $L = \|\mathbf{r}\|_2^2$.

<!--en:2c7c60c4-->
- **VJP truyền ngược:** Lan truyền $\nabla_{\mathbf{r}} L = 2\mathbf{r}$ thành $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r})$ chỉ tốn $O(mn)$ FLOP:

<!--en:67634904-->
::: {.slide title="Vì sao không dùng luôn sai phân hữu hạn bằng số?"}

<!--en:01e101ba-->
[Đạo hàm số so với đạo hàm giải tích]{.kicker}

<!--en:2a67ea66-->
Xấp xỉ $f'(x) \approx \frac{f(x+h) - f(x)}{h}$ vấp phải **hai nhược điểm chí tử** trong học sâu:

<!--en:45c0f3f8-->
1. **Đường cong sai số chữ V:**
   - **Chọn $h$ quá lớn:** Sai số cắt cụt Taylor tăng theo $O(h)$ (hoặc $O(h^2)$ với sai phân trung tâm).
   - **Chọn $h$ quá nhỏ:** Trừ hai số dấu phẩy động gần bằng nhau $f(x+h) - f(x)$ làm xóa sạch các bit phần định trị (**triệt tiêu thảm khốc**, sai số cỡ $\sim \epsilon / h$, giới hạn `float32` ở tối đa $\sim 4$ chữ số tin cậy).

<!--en:b6cf0bff-->
2. **Bùng nổ tính toán $O(d)$:** Làm nhiễu từng trọng số trên $d = 10^9$ trọng số đòi hỏi **$10^9 + 1$ lượt truyền xuôi** mỗi bước, trong khi AD chế độ ngược (§{sec_autograd}) chỉ cần **một lượt truyền ngược**.

<!--en:8e717126-->
::: {.slide title="Kiểm tra khái niệm: gradient, đường đồng mức và quy tắc dây chuyền"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:fc0740c9-->
1. **Hình học gradient:** Tại $\mathbf{x} = (1, 2)$, ta có $\nabla f(\mathbf{x}) = [3, -4]^\top$. Hãy tìm vector đơn vị $\mathbf{u}^*$ chỉ hướng **hạ dốc nhất**, tốc độ biến thiên $D_{\mathbf{u}^*} f(\mathbf{x})$ và một vector tiếp tuyến của đường đồng mức?

<!--en:db4a526f-->
2. **Bẫy giải tích ma trận:** Với ma trận không đối xứng $\mathbf{A} = [[1, 2], [0, 1]]$ và $\mathbf{x} = [1, 1]^\top$, giá trị của $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x})$ là bao nhiêu? Vì sao công thức $2\mathbf{A}\mathbf{x}$ bị sai?

<!--en:f068524e-->
3. **Mở rộng quy mô lên mạng sâu:** Với $d = 10^8$ tham số, sai phân trung tâm cần bao nhiêu lượt truyền xuôi trong mỗi bước so với lan truyền ngược?

<!--en:557b98b6-->
**Đáp án:**

<!--en:13e7aad7-->
1. $\|\nabla f\|_2 = 5 \implies \mathbf{u}^* = \mathbf{[-3/5,\, 4/5]^\top}$ với tốc độ biến thiên $-\|\nabla f\|_2 = \mathbf{-5}$. Vector tiếp tuyến đường đồng mức: $\mathbf{[4, 3]^\top}$ (vì $3(4) - 4(3) = 0$).

<!--en:c9c83500-->
2. $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x} = \mathbf{[4, 4]^\top}$ (do $\mathbf{A} \neq \mathbf{A}^\top$ nên công thức $2\mathbf{A}\mathbf{x} = [6, 2]^\top$ bỏ sót số hạng chuyển vị từ quy tắc tích).

<!--en:06c13fb1-->
3. Sai phân trung tâm cần tới **$2d = 2 \times 10^8$ lượt truyền xuôi**; lan truyền ngược chỉ cần **1 lượt truyền xuôi + 1 lượt truyền ngược** (tốn $\approx 2\text{--}3\times$ chi phí một lượt truyền xuôi).

<!--en:0ce49791-->
::: {.slide title="Tóm tắt: các đối tượng giải tích, kích thước, ý nghĩa hình học và vai trò tối ưu"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:4db68606-->
| Đối tượng giải tích | Công thức | Kích thước | Ý nghĩa hình học | Vai trò trong học sâu |

<!--en:3d998d7e-->
| **Đạo hàm** $f'(x)$ | $\lim_{h \to 0} \frac{f(x+h)-f(x)}{h}$ | `()` | Hệ số góc tiếp tuyến tại $x$ | Xấp xỉ tuyến tính 1D $f(x+h) \approx f(x) + f'(x)h$ |

<!--en:66674809-->
| **Đạo hàm riêng** $\frac{\partial f}{\partial x_i}$ | Đạo hàm khi giữ cố định $x_{j \neq i}$ | `()` | Hệ số góc lát cắt dọc trục $i$ | Độ nhạy của mất mát theo từng trọng số đơn $w_i$ |

<!--en:4d8c76bd-->
| **Gradient** $\nabla_{\mathbf{x}} f(\mathbf{x})$ | $[\partial f/\partial x_1, \ldots, \partial f/\partial x_n]^\top$ | **`(n,)`** | Hướng lên dốc $\perp$ đường đồng mức | Bước hạ $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla_{\mathbf{w}}\mathcal{L}$ |

<!--en:2d9a0cbf-->
| **Ma trận Jacobi** $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ | $(\mathbf{J}_{\mathbf{f}})_{ij} = \partial f_i / \partial x_j$ | **`(m, n)`** | Ánh xạ tuyến tính cục bộ $\mathbf{J}\mathbf{h}$ | Ma trận độ nhạy truyền giữa các tầng |

<!--en:8b4f33b9-->
| **Quy tắc dây chuyền (VJP)** | $\nabla_{\mathbf{x}} y = \mathbf{J}_{\mathbf{u}}(\mathbf{x})^\top \nabla_{\mathbf{u}} y$ | `(n,)` | Tổng trên mọi đường đi của DAG | Lan truyền ngược chế độ ngược (§{sec_autograd}) |

<!--en:bde749dc-->
| **Sai phân hữu hạn** | $\frac{f(x+h)-f(x-h)}{2h}$ | $2d$ lần tính | Hệ số góc cát tuyến trên $[x-h, x+h]$ | Kiểm thử đơn vị đối chiếu gradient trong `float64` |
