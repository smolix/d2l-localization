<!--en:5a7d784a-->
# Đại số tuyến tính

<!--en:a2ee5897-->
Chia một minibatch hình ảnh cho $255$ chỉ co giãn lại từng điểm ảnh một cách độc lập, trong khi một mô hình dự đoán phải kết hợp hàng trăm hoặc hàng nghìn đặc trưng đầu vào để đưa ra quyết định. *Đại số tuyến tính* là ngôn ngữ toán học của các tổ hợp có trọng số như vậy, cho phép ta biểu diễn lượt truyền xuôi của toàn bộ một tầng trên cả minibatch bằng một phương trình gọn nhẹ duy nhất, đồng thời xác định trước kích thước đầu ra cũng như chi phí tính toán dấu phẩy động của nó.

<!--en:461edbe0-->
Xét một bộ phân loại ảnh tuyến tính dùng để phân loại các ảnh trang phục đa cấp xám cỡ $28 \times 28$ (:numref:`chap_classification`) vào $10$ hạng mục. Trải phẳng mỗi bức ảnh sẽ cho $28 \times 28 = 784$ điểm ảnh. Khi xếp chồng một minibatch gồm $256$ ảnh đã trải phẳng thành các hàng của ma trận dữ liệu $\mathbf{X} \in \mathbb{R}^{256 \times 784}$, sắp xếp $784$ trọng số ứng với mỗi hạng mục trong $10$ hạng mục thành các cột của $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ và gom $10$ hệ số điều chỉnh của các hạng mục vào $\mathbf{b} \in \mathbb{R}^{10}$ (tổng cộng $7{,}850$ tham số), toàn bộ $256 \times 10 = 2{,}560$ điểm số hạng mục trên khắp minibatch được tính bởi

<!--en:81a6ff34-->
trong đó $\mathbf{b}$ được cộng vào từng hàng thông qua cơ chế lan truyền (:numref:`fig_la_matmul`).

<!--en:937a7676-->
![Điểm số của bộ phân loại tuyến tính cho một minibatch gồm 256 ảnh và 10 hạng mục. Hàng $i$ của $\mathbf{X}$ chứa ảnh $i$, cột $j$ của $\mathbf{W}$ chứa trọng số của hạng mục $j$ và hai thành phần này gặp nhau tại điểm số $o_{ij}$.](../img/linear-algebra-matmul.svg)

<!--en:d4361331-->
Trong mục này, chúng ta sẽ từng bước xây dựng tới công thức $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$, bắt đầu từ số vô hướng, vector, ma trận và tensor, đi qua các phép rút gọn, tích vô hướng và tích ma trận, rồi kết thúc bằng *chuẩn* và *trị riêng* (các quy ước ký hiệu được tóm tắt trong :numref:`chap_notation`).

<!--en:2a9f53fc-->
## Số vô hướng, vector, ma trận và tensor

<!--en:c7b8c99c-->
Ta đã tạo và đổi kích thước các mảng bậc $0^\textrm{th}$, $1^\textrm{st}$, $2^\textrm{nd}$ và $4^\textrm{th}$ trong :numref:`sec_ndarray`; tại đây ta gắn mỗi bậc (`ndim` trong mã nguồn) với tên gọi và ký hiệu toán học chuẩn của nó.

<!--en:3899e623-->
### Số vô hướng

<!--en:3968eed2-->
Các con số đơn lẻ được gọi là *số vô hướng*, ký hiệu bằng các chữ cái thường in nghiêng thông dụng ($x, y, z$). Viết $x \in \mathbb{R}$ có nghĩa là $x$ là một số thực. Trong mã nguồn, một số vô hướng là một tensor bậc $0^\textrm{th}$ có kích thước rỗng `()`:

<!--en:c5566523-->
### Vector

<!--en:051856e6-->
Một *vector* là một mảng 1D có độ dài cố định gồm các số vô hướng (được gọi là các *phần tử* hay *thành phần* của nó), ký hiệu bằng các chữ cái thường in đậm ($\mathbf{x}, \mathbf{y}, \mathbf{w}$). Ta viết $\mathbf{x} \in \mathbb{R}^n$ cho một vector thực $n$ chiều, mặc định được xem là một *vector cột*:

<!--en:51083aca-->
hoặc viết trên cùng dòng thành $\mathbf{x} = (x_1, \ldots, x_n)$. Trong mã nguồn, một vector là một tensor bậc $1^\textrm{st}$:

<!--en:ccce12fe-->
Trong khi ký hiệu toán học đánh chỉ số từ 1 ($x_1, \ldots, x_n$), Python lại đánh chỉ số từ 0, do đó thành phần thứ ba $x_3$ được truy cập thông qua `x[2]`:

<!--en:4a1cb6f9-->
*Số chiều* $n$ của một vector (số lượng thành phần của nó) được trả về bởi hàm tích hợp sẵn `len(x)` của Python hoặc là phần tử duy nhất trong bộ 1 phần tử biểu diễn kích thước `x.shape`:

<!--en:4d0ee512-->
Để tránh nhầm lẫn khi từ "chiều" được dùng theo lối thông thường, ta dành thuật ngữ *bậc* (`ndim`) cho số trục của một tensor và *số chiều* cho số lượng thành phần của một vector.

<!--en:ffb9bb37-->
### Ma trận

<!--en:12b176ce-->
*Ma trận* là các tensor bậc $2^\textrm{nd}$, ký hiệu bằng các chữ cái in hoa đậm ($\mathbf{A}, \mathbf{X}, \mathbf{W}$). Viết $\mathbf{A} \in \mathbb{R}^{m \times n}$ cho biết ma trận có $m$ hàng và $n$ cột (khi $m = n$, $\mathbf{A}$ được gọi là *ma trận vuông*), với phần tử $a_{ij}$ nằm ở hàng $i$ và cột $j$:

<!--en:5c7f3f90-->
Các ma trận dữ liệu dạng bảng và ma trận minibatch đã trải phẳng $\mathbf{X} \in \mathbb{R}^{n \times d}$ lưu mỗi mẫu trên một hàng và mỗi đặc trưng trên một cột. Dưới đây, ta khởi tạo một ma trận `A` cỡ $2 \times 3$:

<!--en:fd02dfe6-->
Đổi chỗ các hàng và các cột của một ma trận sẽ thu được *chuyển vị* của nó là $\mathbf{A}^\top \in \mathbb{R}^{n \times m}$, với $[\mathbf{A}^\top]_{ij} = a_{ji}$, được truy cập trong mã nguồn thông qua `.T`:

<!--en:ca183af4-->
Trong TensorFlow, hãy dùng `tf.transpose(A)`.

<!--en:1907be66-->
Một ma trận vuông được gọi là *đối xứng* nếu $\mathbf{S} = \mathbf{S}^\top$ ($s_{ij} = s_{ji}$ với mọi $i, j$):

<!--en:643e0fff-->
### Tensor bậc cao

<!--en:0a1e06b5-->
Các tensor có từ ba trục trở lên được ký hiệu bằng chữ cái in hoa không chân ($\mathsf{X}, \mathsf{Y}, \mathsf{Z}$). Dưới đây, ta sinh một minibatch ảnh 4D giả lập `images` có kích thước $(256, 1, 28, 28)$ với các phần tử thuộc đoạn $[0, 1]$ rồi trải phẳng từng ảnh để tạo thành ma trận 2D $\mathbf{X} \in \mathbb{R}^{256 \times 784}$:

<!--en:0311aff7-->
## Phép toán theo từng phần tử và phép rút gọn

<!--en:0c83abb3-->
### Phép toán theo từng phần tử và tích Hadamard

<!--en:cff3b51a-->
Tích theo từng phần tử của hai ma trận có cùng kích thước $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{m \times n}$ là *tích Hadamard* $\mathbf{A} \odot \mathbf{B}$ của chúng, với các phần tử $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$, được tính trong mã nguồn bằng toán tử `*`:

<!--en:73c269a9-->
### Rút gọn dọc theo các trục

<!--en:6efc58b8-->
Truyền `axis=0` vào `.sum()` sẽ tính tổng dọc theo các hàng để tạo ra vector gồm tổng của từng cột ($\sum_{i=1}^m a_{ij}$), trong khi `axis=1` tính tổng dọc theo các cột để tạo ra vector gồm tổng của từng hàng ($\sum_{j=1}^n a_{ij}$); nếu bỏ qua `axis`, hàm sẽ tính tổng tất cả các phần tử (:numref:`fig_la_reduce`):

<!--en:acbfb0a9-->
![Các phép rút gọn trên một ma trận $2 \times 3$. Tính tổng theo trục 0 để lại một tổng cho mỗi cột và tính tổng theo trục 1 để lại một tổng cho mỗi hàng; trục bị rút gọn biến mất khỏi kích thước. Với `keepdims=True`, tổng theo hàng giữ nguyên kích thước $(2, 1)$, nhờ đó cơ chế lan truyền trải chúng ra khắp ba cột và phép chia `A / sum_A` co giãn mọi hàng sao cho có tổng bằng 1.](../img/linear-algebra-reduce-axes.svg)

<!--en:474bb3c2-->
### Giữ lại trục rút gọn để lan truyền

<!--en:0e6ab631-->
Để chuẩn hóa từng hàng của `A` (kích thước `(2, 3)`) theo tổng hàng của nó, `A.sum(axis=1)` (kích thước `(2,)`) không thể lan truyền với `(2, 3)` vì hai chiều cuối $2$ và $3$ xung đột nhau. Truyền `keepdims=True` sẽ giữ lại trục bị rút gọn với độ dài $1$ để `sum_A` có kích thước `(2, 1)`:

<!--en:8140f768-->
PyTorch chấp nhận cả `dim`/`keepdim` lẫn các bí danh kiểu NumPy là `axis`/`keepdims`.

<!--en:7ffcb41b-->
Tensor của TensorFlow không có phương thức `.sum` hay `.mean`: hãy dùng `tf.reduce_sum(A, axis=1)` và `tf.reduce_mean(X, axis=1)` để thay thế.

<!--en:5519a55b-->
Vì `sum_A` có kích thước `(2, 1)`, phép chia `A / sum_A` lan truyền tổng của mỗi hàng ra cả ba cột sao cho mọi hàng của ma trận kết quả cỡ $2 \times 3$ đều có tổng bằng $1$:

<!--en:0e6774b4-->
Trên minibatch $\mathbf{X}$ cỡ $256 \times 784$ của ta, phép trừ trung bình cột theo từng điểm ảnh (`axis=0`, kích thước `(784,)`) tự động lan truyền trực tiếp, trong khi phép trừ trung bình hàng theo từng bức ảnh (`axis=1`) đòi hỏi `keepdims=True` (kích thước `(256, 1)`):

<!--en:f4df3712-->
Hãy cẩn thận: nếu $\mathbf{X}$ tình cờ là ma trận vuông ($784 \times 784$), việc bỏ quên `keepdims=True` trong `X - X.mean(axis=1)` sẽ không báo lỗi mà âm thầm lấy cột $j$ của mọi ảnh trừ đi giá trị trung bình của ảnh $j$ (Bài tập :exref:`ex_linear-algebra-shape-prediction`).

<!--en:a7d9b6e0-->
## Phép nhân

<!--en:e3d2789e-->
### Tích vô hướng

<!--en:7ffcd610-->
Cho hai vector $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$, *tích vô hướng* $\mathbf{x}^\top \mathbf{y}$ của chúng (còn viết là $\langle \mathbf{x}, \mathbf{y} \rangle$) bằng tổng các tích của những phần tử tương ứng:

<!--en:d52c7195-->
Trong mã nguồn, ta tính trực tiếp tích vô hướng của hai vector 1D `x` và `y` bằng hàm `dot` của framework:

<!--en:c060483d-->
TensorFlow tính tích này bằng `tf.tensordot(x, y, axes=1)`.

<!--en:0c4b0fe5-->
Một cách tương đương, ta có thể nhân từng phần tử `x * y` rồi lấy tổng các tích thu được bằng `sum` (trả về $\sum_i x_i = 0 + 1 + 2 = 3$ khi $\mathbf{y} = \mathbf{1}$):

<!--en:ca72f865-->
### Tích ma trận–vector

<!--en:d2aaa11d-->
Khi phân hoạch $\mathbf{A} \in \mathbb{R}^{m \times n}$ thành $m$ vector hàng $\mathbf{a}_1^\top, \ldots, \mathbf{a}_m^\top \in \mathbb{R}^n$, *tích ma trận–vector* $\mathbf{A}\mathbf{x}$ với $\mathbf{x} \in \mathbb{R}^n$ là vector $m$ chiều gồm các tích vô hướng theo từng hàng (:numref:`fig_la_matvec`):

<!--en:b9b0d86b-->
![Tích ma trận–vector $\mathbf{A}\mathbf{x}$ lấy một tích vô hướng trên mỗi hàng của $\mathbf{A}$, do đó một ma trận $2\times3$ ánh xạ một vector độ dài 3 sang một vector độ dài 2. Hàng đầu tiên cho $0 \cdot 0 + 1 \cdot 1 + 2 \cdot 2 = 5$.](../img/linear-algebra-matvec.svg)

<!--en:6932d4c5-->
Trong Python, toán tử trung tố `@` tính được cả tích ma trận–vector lẫn tích ma trận–ma trận:

<!--en:eae97a09-->
Trong TensorFlow, toán tử `@` yêu cầu các ma trận 2D, nên tích ma trận–vector sử dụng `tf.linalg.matvec(A, x)`:

<!--en:4376ef49-->
Nhìn theo từng cột, $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j (\mathbf{A}\mathbf{e}_j)$ là một tổ hợp tuyến tính của các cột trong $\mathbf{A}$, trong đó cột $j^\textrm{th}$ là $\mathbf{A}\mathbf{e}_j$, tức ảnh của vector cơ sở chuẩn $j^\textrm{th}$ ký hiệu $\mathbf{e}_j$. Trong $\mathbb{R}^2$, một ma trận $2 \times 2$ ánh xạ hình vuông đơn vị căng bởi $\mathbf{e}_1, \mathbf{e}_2$ thành hình bình hành căng bởi các cột của nó (:numref:`fig_la_maps`).

<!--en:329f7bbe-->
![Một ma trận $2 \times 2$ ánh xạ hình vuông đơn vị (nét đứt) thành hình bình hành căng bởi hai cột $\mathbf{A}\mathbf{e}_1$ và $\mathbf{A}\mathbf{e}_2$. Từ trái sang phải: phép quay góc $90^\circ$, phép co giãn hệ số 2 dọc theo $\mathbf{e}_1$ và hệ số $1/2$ dọc theo $\mathbf{e}_2$, cùng một phép trượt.](../img/mdl-prelim-linear-maps.svg)

<!--en:0ecd0b86-->
### Tích ma trận–ma trận

<!--en:9c0abb6f-->
Cho $\mathbf{A} \in \mathbb{R}^{m \times k}$ và $\mathbf{B} \in \mathbb{R}^{k \times n}$, tích ma trận $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$ của chúng có phần tử $(i, j)$ bằng tích vô hướng giữa hàng $i$ của $\mathbf{A}$ và cột $j$ của $\mathbf{B}$:

<!--en:32fdda9b-->
Giờ đây ta đã có thể tính bộ phân loại tuyến tính 10 lớp $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ trên minibatch `X` cỡ $256 \times 784$ và chọn hạng mục có điểm số cao nhất cho từng ảnh thông qua `argmax` dọc theo trục $1$:

<!--en:38effaa7-->
Nhân một ma trận $m \times k$ với một ma trận $k \times n$ cần tính $mn$ tích vô hướng độ dài $k$, tiêu tốn $\approx 2mkn$ FLOP ($2 \times 256 \times 784 \times 10 \approx 4 \times 10^6$ FLOP cho `X @ W`, hoặc $2n^3$ FLOP so với chỉ $3n^2$ phần tử bộ nhớ đối với hai ma trận $n \times n$; xem :numref:`chap_performance`). Hai ma trận vuông đặc biệt xuất hiện xuyên suốt đại số tuyến tính là: *ma trận đơn vị* $\mathbf{I} \in \mathbb{R}^{n \times n}$ (gồm các số $1$ trên đường chéo chính và các số $0$ ở mọi vị trí khác) giữ nguyên mọi vector ($\mathbf{I}\mathbf{x} = \mathbf{x}$), và *ma trận nghịch đảo* $\mathbf{A}^{-1}$ của một ma trận khả nghịch $\mathbf{A}$, được định nghĩa bởi $\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$ (:numref:`subsec_mdl-inverses`).

<!--en:7e144df5-->
Các mô hình về sau nhân cả một chồng ma trận cùng lúc, mỗi ma trận ứng với một mẫu trong minibatch. Toán tử `@` thực hiện việc này mà không cần vòng lặp: trên các tensor có nhiều hơn hai trục, nó nhân dọc theo hai trục cuối và lan truyền qua các trục đầu (:numref:`subsec_broadcasting`). Ở những chỗ `@` không phù hợp, `einsum` cho phép ta viết tường minh tổng trong :eqref:`eq_matmul` theo từng chỉ số. Chuỗi `'bil,lj->bij'` đặt tên các trục của từng thừa số và của kết quả; chỉ số nào vắng mặt ở kết quả, ở đây là `l`, sẽ được lấy tổng qua đó. Ta xếp chồng ba bội của `A` rồi nhân đồng loạt chúng với `B`:

<!--en:de5eb4a1-->
Kết quả lưu ba tích cỡ $2 \times 4$, mỗi tích ứng với một ma trận trong chồng, và `einsum` khớp với `@` ở mọi phần tử.

<!--en:5c071cc4-->
## Chuẩn

<!--en:9cdebe33-->
*Chuẩn* đo độ lớn của một vector hoặc ma trận, đóng vai trò trong học máy vừa là *hàm mất mát* (đo lỗi dự đoán $\hat{\mathbf{y}} - \mathbf{y}$) vừa là *số hạng phạt điều chuẩn* (ràng buộc độ lớn trọng số).

<!--en:5343bea0-->
### Độ dài Euclid và góc

<!--en:b17eba08-->
*Chuẩn $\ell_2$* (hay *chuẩn Euclid*) của $\mathbf{x} \in \mathbb{R}^n$ là

<!--en:fc956649-->
thường được viết tắt là $\|\mathbf{x}\|$. Đối với hai vector trên mặt phẳng $\mathbf{x}, \mathbf{y}$ tạo với nhau một góc $\theta$, việc cho định lý hàm cosin $\|\mathbf{x} - \mathbf{y}\|^2 = \|\mathbf{x}\|^2 + \|\mathbf{y}\|^2 - 2\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ bằng với khai triển song tuyến tính $(\mathbf{x} - \mathbf{y})^\top(\mathbf{x} - \mathbf{y}) = \|\mathbf{x}\|^2 - 2\mathbf{x}^\top\mathbf{y} + \|\mathbf{y}\|^2$ cho ta (:numref:`fig_la_dot`)

<!--en:9894b2b0-->
Trong không gian có số chiều $d$ bất kỳ, ta đọc ngược lại :eqref:`eq_dot_cos` để định nghĩa *độ tương đồng cosin* giữa hai vector khác không:

<!--en:a0f8c0a5-->
đại lượng này chỉ phụ thuộc vào hướng và nhận giá trị từ $+1$ (cùng hướng) qua $0$ (trực giao) đến $-1$ (ngược hướng) (:numref:`fig_la_cosine`).

<!--en:86550ed3-->
![Tích vô hướng $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ bằng độ dài của $\mathbf{x}$ nhân với độ dài có dấu $\|\mathbf{y}\|\cos\theta$ của hình chiếu của $\mathbf{y}$ lên đường thẳng đi qua $\mathbf{x}$.](../img/linear-algebra-dot.svg)

<!--en:c8ee7197-->
![Hai vector đơn vị hợp với nhau góc $\theta$: tích vô hướng của chúng bằng $\cos\theta$, trải từ $1$ (cùng hướng) qua $0$ (vuông góc) đến $-1$ (ngược hướng).](../img/mdl-prelim-cosine.svg)

<!--en:d016a4b3-->
*Bất đẳng thức Cauchy–Schwarz* đảm bảo rằng $|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|\|\mathbf{y}\|$ (do đó $\cos\theta \in [-1, 1]$): với hai vector đơn vị $\mathbf{u} = \mathbf{x}/\|\mathbf{x}\|$ và $\mathbf{v} = \mathbf{y}/\|\mathbf{y}\|$, khai triển $0 \leq \|\mathbf{u} \mp \mathbf{v}\|^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ suy ra $|\mathbf{u}^\top\mathbf{v}| \leq 1$.

<!--en:b97a9d32-->
### Chuẩn $\ell_1$, $\ell_p$ và Frobenius

<!--en:9ffe2932-->
*Chuẩn $\ell_1$* (hay *khoảng cách Manhattan*) lấy tổng giá trị tuyệt đối của các thành phần (:numref:`fig_la_norms`):

<!--en:1f37d52b-->
![Chuẩn $\ell_2$ của $\mathbf{x}$ là độ dài đường đi thẳng tới $\mathbf{x}$; chuẩn $\ell_1$ là độ dài đường đi dọc theo lưới tọa độ.](../img/linear-algebra-norms.svg)

<!--en:626727cd-->
Vì chuẩn $\ell_2$ bình phương các thành phần còn chuẩn $\ell_1$ thì không, hàm mất mát $\ell_1$ bền vững hơn trước các lỗi ngoại lai lớn, đồng thời số hạng phạt trọng số $\ell_1$ đẩy các trọng số về đúng bằng không (tính thưa). Cả hai đều thuộc họ *chuẩn $\ell_p$* được xác định bởi $\|\mathbf{x}\|_p = (\sum_{i=1}^n |x_i|^p)^{1/p}$ ($p \geq 1$), với $\|\mathbf{x}\|_\infty = \max_i |x_i|$ khi $p \to \infty$. Mọi chuẩn hợp lệ đều thỏa mãn (i) tính thuần nhất tuyệt đối $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$, (ii) bất đẳng thức tam giác $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$ và (iii) tính xác định dương ($\|\mathbf{x}\| > 0$ với mọi $\mathbf{x} \neq \mathbf{0}$).

<!--en:2913f1cb-->
Đối với một ma trận $\mathbf{A}$ cỡ $m \times n$, *chuẩn Frobenius* tính chuẩn $\ell_2$ trên toàn bộ $mn$ phần tử của nó:

<!--en:3f7ac19a-->
PyTorch tách riêng `torch.linalg.vector_norm` và `torch.linalg.matrix_norm`; hàm thứ hai xem một tensor 3D như một batch gồm các ma trận 2D.

<!--en:6149495a-->
## Vector riêng và trị riêng

<!--en:d5e0b636-->
Điều gì sẽ xảy ra khi một mạng 50 tầng nhân lặp đi lặp lại vector đầu vào $\mathbf{x}$ với các ma trận? Một vector khác không $\mathbf{v} \neq \mathbf{0}$ được gọi là *vector riêng* của $\mathbf{A} \in \mathbb{R}^{n \times n}$ ứng với *trị riêng* vô hướng $\lambda$ nếu phép nhân với $\mathbf{A}$ chỉ co giãn $\mathbf{v}$ mà không làm quay hướng của nó:

<!--en:e072f8c3-->
Đối với ma trận đối xứng $\mathbf{S} = \left[\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right]$ của ta, $(1, 1)$ là một vector riêng ứng với $\lambda = 3$ và $(-1, 1)$ là một vector riêng ứng với $\lambda = 1$ (:numref:`fig_la_eigen`).

<!--en:248b1828-->
![Trái: $\mathbf{S}$ ánh xạ đường tròn đơn vị (nét đứt) thành một hình elip có các trục là những vector riêng của nó, được kéo giãn theo hệ số $\lambda = 3$ và $\lambda = 1$, trong khi $\mathbf{e}_1$ bị xoay thành $\mathbf{S}\mathbf{e}_1 = (2, 1)$. Phải: hướng của $\mathbf{S}^k\mathbf{e}_1$ với $k = 0, \ldots, 4$ tiến dần về vector riêng $(1, 1)$ ứng với trị riêng lớn nhất.](../img/mdl-prelim-eigen.svg)

<!--en:d62cfc4f-->
Ta tính các trị riêng và vector riêng đơn vị của một ma trận thực đối xứng bằng `linalg.eigh`:

<!--en:ef21e9f5-->
Theo *định lý phổ* (:numref:`sec_mdl-eigendecompositions`), mọi ma trận thực đối xứng $\mathbf{A}$ cỡ $n \times n$ đều có $n$ trị riêng thực cùng một cơ sở trực chuẩn đầy đủ gồm các vector riêng $\mathbf{v}_1, \ldots, \mathbf{v}_n$. Khai triển một vector bất kỳ $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ (với $c_i = \mathbf{v}_i^\top \mathbf{x}$) cho ta

<!--en:9921cce4-->
Khi $k$ tăng lên, số hạng có $|\lambda_i|$ lớn nhất sẽ chiếm ưu thế: $\mathbf{A}^k\mathbf{x}$ gióng thẳng theo vector riêng trội và tăng trưởng theo hệ số $\max_i |\lambda_i|$ sau mỗi bước (*lặp lũy thừa*). Đối với ma trận đối xứng, tốc độ tăng trưởng này cũng chính là hệ số lớn nhất mà ma trận có thể kéo giãn một vector bất kỳ, tức *chuẩn phổ* $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|/\|\mathbf{x}\|$ của nó.

<!--en:3abbe95e-->
Quay lại thí nghiệm tưởng tượng 50 tầng của ta: xét $\mathbf{M} = \left[\begin{smallmatrix} 1 & 0.1 \\ 0.1 & 1 \end{smallmatrix}\right]$ có các trị riêng $\lambda_1 = 1.1$ và $\lambda_2 = 0.9$ chỉ lệch khỏi $1$ đúng $10\%$, việc nhân hai vector riêng đơn vị của nó với $\mathbf{M}$ liên tiếp $50$ lần sẽ khuếch đại vector thứ nhất lên $1.1^{50} \approx 117.4$ lần và làm co vector thứ hai xuống còn $0.9^{50} \approx 0.0052$:

<!--en:dd011050-->
Các ma trận trọng số của mạng nơ-ron không đối xứng, và phần lớn thậm chí còn không phải ma trận vuông. Liệu các trị riêng có còn cho ta biết một ma trận như vậy kéo giãn vector đi bao xa không? Câu trả lời là không. Cả hai trị riêng của $\mathbf{A} = \left[\begin{smallmatrix} 0 & 2 \\ 0 & 0 \end{smallmatrix}\right]$ đều bằng $0$ và $\mathbf{A}^2 = \mathbf{0}$, thế nhưng $\mathbf{A}$ lại ánh xạ $\mathbf{e}_2$ sang $2\mathbf{e}_1$, tức làm tăng gấp đôi độ dài của nó. Vì $\|\mathbf{A}\mathbf{x}\|_2^2 = \mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$, mức độ kéo giãn được chi phối bởi ma trận đối xứng $\mathbf{A}^\top\mathbf{A}$. Căn bậc hai của các trị riêng của ma trận này, $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$, được gọi là các *giá trị kỳ dị* của $\mathbf{A}$, và chúng tồn tại cho mọi ma trận dù vuông hay không. Ta tính chúng cho $\mathbf{S}$ và cho $\mathbf{A}$:

<!--en:01e9fe22-->
Đối với ma trận đối xứng $\mathbf{S}$, các giá trị kỳ dị là $3$ và $1$ (sai khác không đáng kể do làm tròn), tức đúng bằng độ lớn các trị riêng của nó: với ma trận đối xứng, hai khái niệm này trùng nhau. Đối với $\mathbf{A}$, chúng bằng $2$ và $0$, còn các trị riêng của $\mathbf{A}^\top\mathbf{A}$ cũng trả về hai giá trị tương ứng theo thứ tự tăng dần. Giá trị kỳ dị lớn nhất chính là chuẩn phổ của mọi ma trận. Số lượng giá trị kỳ dị khác không là *hạng* của ma trận, biểu thị số hướng độc lập còn tồn tại sau phép nhân, và với $\mathbf{A}$ thì hạng bằng một. Cả hai kết quả này đều suy ra từ phân rã giá trị kỳ dị (:numref:`sec_mdl-svd-low-rank`).

<!--en:4f7d783d-->
Trừ khi ma trận trọng số của mỗi tầng giữ độ dài vector xấp xỉ bằng $1$ theo trung bình, các giá trị kích hoạt và gradient sẽ *bùng nổ* hoặc *tiêu biến* theo hàm mũ cùng độ sâu của mạng (:numref:`sec_numerical_stability`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:2339a129-->
Đại số tuyến tính biểu diễn gọn gàng các mô hình trên toàn bộ minibatch: xếp chồng $256$ ảnh đã trải phẳng thành $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ giúp tính đồng loạt cả $2{,}560$ điểm số hạng mục thông qua $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$. Các phép rút gọn tổng hợp dữ liệu dọc theo những trục chỉ định (`keepdims=True` giữ lại trục đó với độ dài $1$ để phục vụ lan truyền). Tích vô hướng $\mathbf{x}^\top\mathbf{y} = \sum_i x_i y_i$ là nền tảng xây dựng tích ma trận–vector $\mathbf{A}\mathbf{x}$ và tích ma trận–ma trận $\mathbf{A}\mathbf{B}$ (tiêu tốn $\approx 2mkn$ FLOP). Các chuẩn ($\ell_2$, $\ell_1$, $\ell_p$, Frobenius và chuẩn phổ) đo độ lớn của vector và ma trận, tích vô hướng đã chuẩn hóa cho độ tương đồng cosin $\cos\theta = \mathbf{x}^\top\mathbf{y}/(\|\mathbf{x}\|\|\mathbf{y}\|)$, còn các vector riêng ($\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$) lý giải vì sao phép nhân ma trận lặp lại co giãn các thành phần theo $\lambda^k$. Đối với ma trận không đối xứng, các giá trị kỳ dị đo mức độ kéo giãn và giá trị lớn nhất trong số đó chính là chuẩn phổ.

<!--en:2294243a-->
## Bài tập

<!--en:e403b4d6-->
1. **Chuyển vị và tích ma trận.** Hãy chứng minh các đẳng thức đại số sau:
    1. Hãy chỉ ra rằng chuyển vị của một tích ma trận đảo ngược thứ tự các thừa số: $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$ bất cứ khi nào $\mathbf{A}\mathbf{B}$ xác định. (Hãy viết tường minh phần tử $(i, j)$ ở cả hai vế bằng :eqref:`eq_matmul`.)
    1. Hãy chỉ ra rằng với *mọi* ma trận chữ nhật $\mathbf{X} \in \mathbb{R}^{m \times n}$, tích $\mathbf{X}\mathbf{X}^\top$ luôn là ma trận vuông và đối xứng (tương tự cho $\mathbf{X}^\top\mathbf{X}$). Đối với minibatch ảnh $\mathbf{X}$ cỡ $256 \times 784$ của ta, kích thước của $\mathbf{X}\mathbf{X}^\top$ là bao nhiêu và phần tử $(i, j)$ của nó đo lường đại lượng gì?

<!--en:6a7bcb2e-->
2. [code] **Dự đoán kích thước khi rút gọn và lan truyền.** Không chạy bất kỳ đoạn mã nào, hãy dự đoán kích thước (hoặc lỗi) của từng biểu thức dưới đây đối với `images` có kích thước $(256, 1, 28, 28)$ và `X` có kích thước $(256, 784)$, sau đó kiểm chứng lại câu trả lời bằng mã nguồn:
    1. Biểu thức `len(images)` trả về giá trị gì? Kích thước của `images.sum(axis=(2, 3))` khi đặt `keepdims=False` so với `keepdims=True` là bao nhiêu? Kết quả nào trong hai trường hợp có thể dùng để chia trực tiếp `images` thông qua cơ chế lan truyền, và `images / images.sum(axis=(2, 3), keepdims=True)` tính đại lượng gì?
    1. Điều gì xảy ra khi bạn tính `X - X.mean(axis=1)` trên ma trận `X` cỡ $256 \times 784$ của ta, và `keepdims=True` khắc phục điều đó như thế nào?
    1. Bây giờ giả sử minibatch của bạn tình cờ chứa $n = 784$ ảnh sao cho `X` trở thành ma trận vuông $784 \times 784$. Hãy chỉ ra rằng `X - X.mean(axis=1)` thực thi *mà không phát sinh bất kỳ lỗi nào*. Hãy viết tường minh phần tử $(i, j)$ của `X - X.mean(axis=1)` thực sự đang tính gì theo các phần tử của `X`, đồng thời giải thích vì sao lỗi lan truyền âm thầm trên ma trận vuông lại nguy hiểm hơn nhiều so với lỗi lệch kích thước.
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:16b2fba5-->
2. [code] **Dự đoán kích thước khi rút gọn và lan truyền.** Không chạy bất kỳ đoạn mã nào, hãy dự đoán kích thước (hoặc lỗi) của từng biểu thức dưới đây đối với `images` có kích thước $(256, 1, 28, 28)$ (đã ép kiểu sang `float32`) và `X` có kích thước $(256, 784)$, sau đó kiểm chứng lại câu trả lời bằng mã nguồn:
    1. Biểu thức `len(images)` trả về giá trị gì? Kích thước của `tf.reduce_sum(images, axis=(2, 3))` khi đặt `keepdims=False` so với `keepdims=True` là bao nhiêu? Kết quả nào trong hai trường hợp có thể dùng để chia trực tiếp `images` thông qua cơ chế lan truyền, và `images / tf.reduce_sum(images, axis=(2, 3), keepdims=True)` tính đại lượng gì?
    1. Điều gì xảy ra khi bạn tính `X - tf.reduce_mean(X, axis=1)` trên ma trận `X` cỡ $256 \times 784$ của ta, và `keepdims=True` khắc phục điều đó như thế nào?
    1. Bây giờ giả sử minibatch của bạn tình cờ chứa $n = 784$ ảnh sao cho `X` trở thành ma trận vuông $784 \times 784$. Hãy chỉ ra rằng `X - tf.reduce_mean(X, axis=1)` thực thi *mà không phát sinh bất kỳ lỗi nào*. Hãy viết tường minh phần tử $(i, j)$ của `X - tf.reduce_mean(X, axis=1)` thực sự đang tính gì theo các phần tử của `X`, đồng thời giải thích vì sao lỗi lan truyền âm thầm trên ma trận vuông lại nguy hiểm hơn nhiều so với lỗi lệch kích thước.
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:ea2255e8-->
3. **Một tập các vector có thể tù đôi một đến mức nào?** Các câu hỏi sau đây khảo sát xem tất cả các tích vô hướng từng đôi giữa $k$ vector có thể đồng thời âm đến mức nào.
    1. Ba vector $\mathbf{u}, \mathbf{v}, \mathbf{w} \in \mathbb{R}^2$ trên mặt phẳng có thể đồng thời thỏa mãn $\mathbf{u}^\top\mathbf{v} < 0$, $\mathbf{v}^\top\mathbf{w} < 0$ và $\mathbf{u}^\top\mathbf{w} < 0$ hay không? Hãy đưa ra một ví dụ số cụ thể, hoặc chứng minh rằng không tồn tại bộ ba nào như vậy.
    1. Giả sử $k \geq 2$ vector đơn vị $\mathbf{u}_1, \ldots, \mathbf{u}_k \in \mathbb{R}^d$ ($d \geq k - 1$) được bố trí đối xứng sao cho mọi cặp phân biệt đều có cùng tích vô hướng $\mathbf{u}_i^\top\mathbf{u}_j = c$ với mọi $i \neq j$. Bằng cách khai triển $0 \leq \|\mathbf{u}_1 + \cdots + \mathbf{u}_k\|_2^2$, hãy chứng minh rằng $c \geq -\frac{1}{k - 1}$. Cận này hàm ý điều gì về độ tương đồng cosin từng đôi của $10$ vector mẫu lớp có độ dài đơn vị trong bộ phân loại 10 lớp khi cả $10$ mẫu đều cách đều nhau về góc?

    *Phỏng theo MIT 18.06, [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), Mục 1.2, Bài 28.*

<!--en:24c49717-->
1. [code] **Chuẩn trên nhiều tensor tham số.** Các hàm tính chuẩn vector giới thiệu trong mục này cũng có thể áp dụng cho các tensor bậc cao.
    1. Hãy tính chuẩn vector với các đối số mặc định trên một tensor 3D có kích thước $(2, 3, 4)$, phát biểu bằng lời công thức toán học mà hàm đang thực hiện và kiểm chứng kết quả bằng cách tự bình phương, lấy tổng rồi khai căn các phần tử.
    1. Một mạng nơ-ron sâu lưu các tham số học được của nó trong một danh sách gồm nhiều tensor trọng số và hệ số điều chỉnh có bậc và kích thước khác nhau. Khi theo dõi quá trình huấn luyện hoặc gọt gradient (:numref:`sec_rnn-scratch`), ta thường cần chuẩn $\ell_2$ toàn cục duy nhất của tất cả các tham số như thể chúng được nối thành một vector khổng lồ. Hãy biểu diễn chuẩn $\ell_2$ toàn cục này theo chuẩn của từng tensor riêng lẻ mà không cần trải phẳng hay ghép nối các tensor, rồi kiểm chứng công thức bằng mã nguồn trên ba tensor có kích thước $(3, 4)$, $(4,)$ và $(2, 3, 5)$.

<!--en:d06354fd-->
1. **Tính kết hợp của phép nhân ma trận và chi phí tính toán.** Dù phép nhân ma trận có tính kết hợp, tức về mặt toán học $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$, thứ tự đặt dấu ngoặc trong một chuỗi tích ma trận có thể làm thay đổi chi phí tính toán tới hàng bậc độ lớn. Cho $\mathbf{A} \in \mathbb{R}^{1000 \times 50000}$, $\mathbf{B} \in \mathbb{R}^{50000 \times 20}$ và $\mathbf{C} \in \mathbb{R}^{20 \times 10000}$, hãy tính tổng số FLOP cùng số lượng phần tử của ma trận tích trung gian theo cả hai cách tính $(\mathbf{A}\mathbf{B})\mathbf{C}$ và $\mathbf{A}(\mathbf{B}\mathbf{C})$. Hai thứ tự tính toán này chênh lệch nhau bao nhiêu lần về khối lượng phép tính số học và dung lượng bộ nhớ trung gian?

<!--en:561876fb-->
1. [code] **Ma trận khoảng cách Euclid giữa mọi cặp không dùng vòng lặp.** ● Cho hai tập hợp gồm $50$ vector trong $\mathbb{R}^8$ được xếp chồng thành các hàng của $\mathbf{X} \in \mathbb{R}^{50 \times 8}$ và $\mathbf{Y} \in \mathbb{R}^{50 \times 8}$, ta muốn tính ma trận $\mathbf{D}$ cỡ $50 \times 50$ chứa bình phương khoảng cách Euclid $D_{ij} = \|\mathbf{x}_i - \mathbf{y}_j\|_2^2$ mà không dùng vòng lặp Python:
    1. Trước hết, hãy tính $\mathbf{D}$ thông qua cơ chế lan truyền 3D: đổi kích thước $\mathbf{X}$ thành $(50, 1, 8)$ và $\mathbf{Y}$ thành $(1, 50, 8)$, thực hiện phép trừ, bình phương rồi tính tổng dọc theo trục cuối cùng. Thứ hai, hãy tính $\mathbf{D}$ thông qua khai triển bậc hai $\|\mathbf{x}_i - \mathbf{y}_j\|_2^2 = \|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$; cách này chỉ cần rút gọn chuẩn theo hàng, lan truyền 2D và một phép nhân ma trận duy nhất $\mathbf{X}\mathbf{Y}^\top$. Hãy kiểm chứng rằng hai kết quả khớp nhau tới độ chính xác dấu phẩy động.
    1. Khi mỗi ma trận $\mathbf{X}$ và $\mathbf{Y}$ chứa $10{,}000$ vector trong $\mathbb{R}^{128}$, phương pháp lan truyền 3D phải cấp phát bao nhiêu số dấu phẩy động trung gian so với phương pháp nhân ma trận? Ở quy mô lớn, bạn nên dùng phương pháp nào?
    1. Hãy giải thích vì sao sai số làm tròn dấu phẩy động trong biểu thức $\|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$ đôi khi có thể sinh ra những số âm rất nhỏ (chẳng hạn $-10^{-7}$) khi $\mathbf{x}_i = \mathbf{y}_j$, và trình bày cách kẹp ngưỡng đầu ra trước khi lấy căn bậc hai.

    *Phỏng theo Stanford CS231n, [Assignment 1](https://cs231n.github.io/assignments2026/assignment1/) (khoảng cách $k$ láng giềng gần nhất) và fast.ai, [Deep Learning from the Foundations](https://github.com/fastai/course-v3/blob/master/files/dl-2019/notes/notes-2-8.md), Bài 8.*

<!--en:ffed3a72-->
1. [code] **Lặp lũy thừa và tốc độ hội tụ.** ● Hãy lập trình thuật toán lặp lũy thừa có chuẩn hóa, cập nhật lặp đi lặp lại $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|_2$ xuất phát từ một vector đơn vị ngẫu nhiên $\mathbf{v}_0$, trên ma trận đối xứng $3 \times 3$ sau:

   $$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 0 & 4 \\ 3 & 4 & 5 \end{bmatrix}.$$

    1. Hãy ghi lại bước lặp đầu tiên $k$ mà tại đó giá trị tuyệt đối của độ tương đồng cosin $|\mathbf{v}_k^\top \mathbf{v}_{k-1}|$ giữa hai vector liên tiếp vượt quá $0.999$. Hãy so sánh vector hội tụ $\mathbf{v}_k$ của bạn với vector riêng trội trả về bởi `eigh(A)` và giải thích vì sao hai vector có thể sai khác nhau một dấu tổng thể $\pm 1$.
    1. Tại mỗi bước, hãy đo giá trị sin của góc giữa $\mathbf{v}_k$ và vector riêng trội thực sự $\mathbf{u}_{\max}$, tức $\sin\theta_k = \sqrt{1 - (\mathbf{v}_k^\top \mathbf{u}_{\max})^2}$, đồng thời tính tỷ số co lại sau mỗi bước $\sin\theta_{k+1} / \sin\theta_k$. Hãy biểu diễn tỷ số tiệm cận này theo các trị riêng của $\mathbf{A}$ bằng :eqref:`eq_matrix_power`, và dùng nó để giải thích vì sao lặp lũy thừa hội tụ chỉ sau rất ít bước.
    1. Bây giờ hãy chạy lặp lũy thừa trên ma trận đã dịch chuyển $\mathbf{B} = \mathbf{A} - 9\mathbf{I}$. Khi này thuật toán lặp lũy thừa hội tụ về trị riêng và vector riêng nào của $\mathbf{A}$, dấu của hai vector liên tiếp $\mathbf{v}_k$ và $\mathbf{v}_{k+1}$ thay đổi ra sao và vì sao?

    *Phỏng theo MIT 18.06, [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), Mục 2.1, Bài 29–30.*

<!--en:1743a7e9-->
[Thảo luận](https://d2l.discourse.group/t/30)

<!--en:d3a8635e-->
[Thảo luận](https://d2l.discourse.group/t/31)

<!--en:a8812ecb-->
[Thảo luận](https://d2l.discourse.group/t/196)

<!--en:cf6c98e6-->
[Thảo luận](https://d2l.discourse.group/t/17968)

<!--en:375e7c9a-->
Đại số tuyến tính: động cơ tính toán của học sâu<br>**tensor và tính đối xứng · rút gọn theo trục · phép chiếu và tích ma trận · chuẩn · động lực học phổ**

<!--en:e3ca9289-->
::: {.slide title="Vì sao đại số tuyến tính là nền tảng của học sâu"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:17e9bb10-->
- **Đan xen ánh xạ tuyến tính và phi tuyến:** Mọi tầng kết nối đầy đủ, tầng tích chập và tầng chú ý đều luân phiên giữa **các phép biến đổi tuyến tính** ($\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$) và **các hàm kích hoạt phi tuyến**.

<!--en:4d810f12-->
- **Từ vector đơn lẻ đến xử lý theo batch trên phần cứng:** Xếp chồng $256$ ảnh Fashion-MNIST đã trải phẳng thành $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ và $10$ mẫu lớp thành $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ giúp chạy $256$ phép tính như **một tích ma trận duy nhất** trên các nhân Tensor Core của GPU.

<!--en:3eae8dd3-->
- **Kích thước và chi phí dự đoán trước được:** Kích thước đầu ra $(256, 10)$ cùng khối lượng tính toán ($2 \times 256 \times 784 \times 10 \approx 4.0 \times 10^6\text{ FLOPs}$) đều được biết trước khi thực thi.

<!--en:5ee600cb-->
::: {.slide title="Số vô hướng, vector và số chiều so với bậc của tensor"}

<!--en:b47479c8-->
[Các thành phần cơ bản]{.kicker}

<!--en:3cca4604-->
- **Số vô hướng ($x \in \mathbb{R}$):** Các tensor bậc $0^\textrm{th}$ có kích thước rỗng `()` (ví dụ: hàm mất mát $\mathcal{L}$ hoặc tốc độ học $\eta$).

<!--en:a2ecb13e-->
- **Vector ($\mathbf{x} \in \mathbb{R}^d$):** Các tensor bậc $1^\textrm{st}$ có kích thước `(d,)`, về mặt toán học được xem là các vector cột $\mathbf{x} = [x_1, \ldots, x_d]^\top$.

<!--en:e6868c4a-->
- **Bẫy thuật ngữ:** **Số chiều** $d$ của một vector là độ dài của nó dọc theo trục 0 (`len(x)`), trong khi **bậc** của một tensor là số trục của nó (`ndim`). Một vector chiều $784$ là một tensor bậc $1^\textrm{st}$.

<!--en:b2da0c9f-->
::: {.slide title="Ma trận, phép chuyển vị và tính đối xứng"}

<!--en:a1481f02-->
[Biểu diễn 2D]{.kicker}

<!--en:1815c456-->
- **Ma trận thiết kế ($\mathbf{X} \in \mathbb{R}^{n \times d}$):** Lưu một mẫu trên mỗi hàng $i$ và một đặc trưng trên mỗi cột $j$.

<!--en:889ecfb2-->
- **Chuyển vị ($[\mathbf{A}^\top]_{ij} = a_{ji}$):** Phản chiếu các phần tử qua đường chéo chính, biến $(m, n) \to (n, m)$.

<!--en:daf1a779-->
- **Đối xứng ($\mathbf{S} = \mathbf{S}^\top$):** Ma trận hiệp phương sai $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ và ma trận Hesse $\nabla^2 \mathcal{L}$.

<!--en:36dfe6ca-->
::: {.slide title="Tensor bậc cao và số học theo từng phần tử (Hadamard)"}

<!--en:8b9aed76-->
[Tensor và tích Hadamard]{.kicker}

<!--en:52cb22fd-->
- **Tensor bậc cao:** Chuỗi token 3D cỡ `(B, T, d)` và ảnh 4D cỡ `(256, 1, 28, 28)` được trải thành ma trận 2D thông qua `reshape(256, -1)`.

<!--en:d579cab2-->
- **Tích Hadamard ($\mathbf{A} \odot \mathbf{B}$, `A * B`):** Nhân các phần tử tương ứng $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$ để đóng mở cổng (LSTM, SwiGLU), khác hẳn với tích ma trận `A @ B`.

<!--en:57b5e3d0-->
::: {.slide title="Rút gọn theo trục: thu gọn các chiều"}

<!--en:412006fb-->
[Phép rút gọn]{.kicker}

<!--en:5350aca3-->
- Các phép rút gọn (`.sum()`, `.mean()`) tổng hợp các phần tử dọc theo trục được chọn và **loại bỏ trục đó khỏi kích thước**:
  - **Mọi trục (`A.sum()`):** thu gọn `(2, 3) -> ()`, thành một số vô hướng.
  - **Dọc theo các hàng (`axis=0`):** $c_j = \sum_{i=1}^m a_{ij}$ để lại tổng các cột có kích thước **`(3,)`**.
  - **Ngang qua các cột (`axis=1`):** $r_i = \sum_{j=1}^n a_{ij}$ để lại tổng các hàng có kích thước **`(2,)`**.

<!--en:4d4b8410-->
::: {.slide title="Tổng không rút gọn (keepdims=True) và chuẩn hóa bằng lan truyền"}

<!--en:de5a2274-->
[Rút gọn + lan truyền]{.kicker}

<!--en:a3d926ef-->
- **Vì sao `A / A.sum(axis=1)` thất bại:** Chia `(2, 3)` cho `(2,)` sẽ căn phải thành `(2, 3)` so với `(1, 2)` – hai chiều cuối $3 \neq 2$ xung đột nhau.

<!--en:89e78bf5-->
- **`keepdims=True` giữ lại độ dài 1 (`(2, 1)`):** Khi đó `A / sum_A` lan truyền qua các cột để mỗi hàng có tổng bằng $1$ (**softmax**, **chú ý**).

<!--en:92140e49-->
- **Quy tâm $\mathbf{X} \in \mathbb{R}^{256 \times 784}$:** Trung bình theo từng điểm ảnh (`axis=0`, `(784,)`) lan truyền trực tiếp; trung bình theo từng ảnh (`axis=1`, `(256, 1)`) cần `keepdims=True` (**LayerNorm**).

<!--en:4a076fd7-->
::: {.slide title="Tích vô hướng: tổng có trọng số và phép chiếu hình học"}

<!--en:fc1c769f-->
[Tích vô hướng]{.kicker}

<!--en:7f04b0d4-->
- Cho $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$, **tích vô hướng** của chúng lấy tổng các tích của những tọa độ tương ứng:
  $$\mathbf{x}^\top \mathbf{y} = \langle \mathbf{x}, \mathbf{y} \rangle = \sum_{i=1}^{d} x_i y_i = \|\mathbf{x}\|_2 \|\mathbf{y}\|_2 \cos\theta$$

<!--en:57eda7b1-->
- **Vai trò trong học sâu:** Giá trị tiền kích hoạt $\mathbf{w}^\top \mathbf{x} + b$ của một nơ-ron đơn lẻ là tích vô hướng cộng hệ số điều chỉnh; khi $w_i \geq 0$ và $\sum_i w_i = 1$, biểu thức $\mathbf{w}^\top \mathbf{x}$ tính trung bình có trọng số lồi.

<!--en:a866b490-->
::: {.slide title="Độ tương đồng cosin và bất đẳng thức Cauchy–Schwarz"}

<!--en:3dda3eba-->
[Góc trong không gian nhiều chiều]{.kicker}

<!--en:5e1a83b4-->
- Chia cho độ dài Euclid giúp định nghĩa **độ tương đồng cosin** ở mọi số chiều $d$:
  $$\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} \in [-1, 1]$$

<!--en:3a97012c-->
- **Tính bất biến theo tỷ lệ:** Co giãn độ sáng hoặc độ lớn embedding (`2 * x`) không làm thay đổi $\cos\theta$, khiến nó trở thành thước đo độ tương đồng chủ lực cho các embedding của token, hình ảnh và truy hồi thông tin.

<!--en:2e7af27c-->
- **Cauchy–Schwarz ($|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|_2\|\mathbf{y}\|_2$):** Suy ra trực tiếp từ $0 \leq \|\mathbf{u} \mp \mathbf{v}\|_2^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ trên các vector đơn vị $\mathbf{u}, \mathbf{v}$.

<!--en:5361ae52-->
::: {.slide title="Tích ma trận–vector: ánh xạ tuyến tính trên không gian đặc trưng"}

<!--en:43ed7a0c-->
[Tích ma trận–vector]{.kicker}

<!--en:d0b78abd-->
- Một ma trận $\mathbf{A} \in \mathbb{R}^{m \times n}$ xác định một ánh xạ tuyến tính $\mathbb{R}^n \to \mathbb{R}^m$, với hai góc nhìn bổ trợ nhau:
  1. **Theo hàng ($m$ tích vô hướng song song):** $[\mathbf{A}\mathbf{x}]_i = \mathbf{a}_i^\top \mathbf{x}$ chiếu đầu vào $\mathbf{x}$ lên từng mẫu trong $m$ mẫu hàng của $\mathbf{A}$.
  2. **Theo cột (tổ hợp cơ sở):** $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_{:,j}$ tạo tổ hợp tuyến tính của các cột trong $\mathbf{A}$ với trọng số là các tọa độ của $\mathbf{x}$.

<!--en:c18351a7-->
::: {.slide title="Góc nhìn hình học: cách ma trận biến đổi không gian"}

<!--en:34234143-->
[Hình học tuyến tính]{.kicker}

<!--en:f40b1d19-->
- Vì $\mathbf{A}\mathbf{e}_j$ trích xuất cột $j^\textrm{th}$ của $\mathbf{A}$, các cột cho biết vị trí đích của các vector cơ sở chuẩn $\mathbf{e}_1, \mathbf{e}_2$:
  - **Các phép quay, co giãn theo trục và trượt** làm biến dạng hình vuông đơn vị nét đứt thành hình bình hành căng bởi $\mathbf{A}\mathbf{e}_1$ và $\mathbf{A}\mathbf{e}_2$.
  - Qua từng tầng của mạng nơ-ron, mỗi ma trận trọng số $\mathbf{W}$ quay, kéo giãn và chiếu không gian đặc trưng để các lớp đang xoắn quyện vào nhau trở nên tách biệt tuyến tính.

<!--en:5a5f4987-->
::: {.slide title="Nhân ma trận–ma trận: xử lý theo batch các tầng tuyến tính"}

<!--en:ec5e4916-->
[Tích ma trận–ma trận]{.kicker}

<!--en:44e5aac2-->
- Với $\mathbf{A} \in \mathbb{R}^{m \times k}$ và $\mathbf{B} \in \mathbb{R}^{k \times n}$, tích $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$ (`A @ B`) tính $mn$ tích vô hướng độ dài $k$:
  $$c_{ij} = \mathbf{a}_i^\top \mathbf{b}_{:,j} = \sum_{l=1}^{k} a_{il}\, b_{lj}$$

<!--en:14b7fe90-->
- **Quy tắc kích thước:** $(m, k) \times (k, n) \to (m, n)$ – hai chiều bên trong $k$ phải khớp nhau và triệt tiêu sau phép nhân.

<!--en:a67cd923-->
- **Xử lý theo batch bộ phân loại 10 lớp ($\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$):** `(256, 784) @ (784, 10) + (10,) -> (256, 10)` tính đồng loạt cả $2{,}560$ logit; `argmax` dọc theo trục 1 dự đoán lớp của từng ảnh:

<!--en:0bdf452c-->
::: {.slide title="Độ phức tạp tính toán và cường độ số học của phép nhân ma trận"}

<!--en:e7fe691c-->
[Hệ thống và FLOP]{.kicker}

<!--en:311c2dee-->
- **Số lượng FLOP:** Nhân $(m, k) \times (k, n)$ thực hiện $mn$ tích vô hướng độ dài $k$, tiêu tốn **$\approx 2mkn\text{ FLOPs}$**.

<!--en:8d62184e-->
- **$O(n^2)$ byte so với $O(n^3)$ FLOP:** Các phép toán theo từng phần tử ($0.33\text{ FLOP/el}$) và phép nhân ma trận với một vector đơn lẻ ($2\text{ FLOP/el}$) đều bị nghẽn bởi băng thông HBM.

<!--en:652c5047-->
- **Lý do xử lý theo batch:** Gom các vector thành phép nhân ma trận $\mathbf{X}\mathbf{W}$ nâng cường độ số học lên $O(n)$ ($2{,}730\text{ FLOP/el}$ tại $n=4096$), tận dụng tối đa các nhân Tensor Core trên GPU.

<!--en:8631da31-->
::: {.slide title="Kiểm tra khái niệm: dự đoán kích thước khi rút gọn, lan truyền và nhân ma trận"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:2d84dbac-->
Cho minibatch đã trải phẳng `X` có kích thước `(256, 784)` và ma trận trọng số `W_T` lưu theo hàng có kích thước `(10, 784)`:

<!--en:5fc52908-->
1. Vì sao `X @ W_T` thất bại, và biểu thức nào tính đúng ma trận logit kích thước `(256, 10)`?

<!--en:0788f94f-->
2. Kích thước của `X.sum(axis=0)` và `X.sum(axis=1, keepdims=True)` là gì?

<!--en:304dc4e8-->
3. Giả sử một minibatch tình cờ chứa $n = 784$ ảnh khiến `X` trở thành ma trận vuông `(784, 784)`. Điều gì xảy ra nếu tính `X - X.mean(axis=1)` mà *không có* `keepdims=True`?

<!--en:557b98b6-->
**Đáp án:**

<!--en:1039b8e9-->
1. Hai chiều bên trong $784 \neq 10$ không khớp; chuyển vị bằng **`X @ W_T.T`** sẽ gióng thẳng `(256, 784) @ (784, 10) -> (256, 10)`.

<!--en:e627917e-->
2. `X.sum(axis=0)` có kích thước **`(784,)`** (tổng theo từng điểm ảnh); `X.sum(axis=1, keepdims=True)` có kích thước **`(256, 1)`** (tổng theo từng ảnh).

<!--en:4c5a1955-->
3. **Lỗi lan truyền âm thầm:** `X.mean(axis=1)` có kích thước `(784,)`, tự căn phải thành `(1, 784)` rồi lấy *điểm ảnh $j$ của mọi bức ảnh trừ đi giá trị trung bình của ảnh $j$* mà không hề báo lỗi.

<!--en:7d06e264-->
::: {.slide title="Chuẩn vector và ma trận: đo lường độ lớn"}

<!--en:b39d105e-->
[Chuẩn]{.kicker}

<!--en:a19b37a7-->
- Mọi chuẩn $\|\cdot\|$ đều thỏa mãn $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$, $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$ và $\|\mathbf{x}\| > 0$ với $\mathbf{x} \neq \mathbf{0}$:
  - **Euclid ($\ell_2$):** $\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}$ (với $(3, -4)$, $\|\mathbf{x}\|_2 = 5$).
  - **Manhattan ($\ell_1$):** $\|\mathbf{x}\|_1 = \sum_i |x_i|$ (với $(3, -4)$, $\|\mathbf{x}\|_1 = 7$).
  - **$\ell_p$ và Frobenius:** $\|\mathbf{x}\|_p = (\sum_i |x_i|^p)^{1/p}$, $\|\mathbf{A}\|_\textrm{F} = \sqrt{\sum_{i,j} a_{ij}^2}$.

<!--en:e2f67264-->
::: {.slide title="Vì sao việc chọn chuẩn quan trọng: điểm ngoại lai, suy giảm trọng số và tính thưa"}

<!--en:e6689021-->
[Chuẩn trong học máy]{.kicker}

<!--en:25657f5a-->
- **Điểm ngoại lai (mất mát $\ell_2^2$ so với $\ell_1$):** Trên $\mathbf{r} = (1, -1, 1, -1, 10)$, chỉ riêng điểm ngoại lai $10$ đã chiếm tới **$96\%$** giá trị $\|\mathbf{r}\|_2^2$ (độ dốc $2r$), so với **$71\%$** của $\|\mathbf{r}\|_1$ (độ dốc bị chặn $\pm 1$).

<!--en:f2189057-->
- **Suy giảm trọng số ($\frac{\lambda}{2}\|\mathbf{W}\|_\textrm{F}^2$):** Hình cầu $\ell_2$ tròn trịa thu nhỏ mượt mà các trọng số về gần không.

<!--en:130d50e6-->
- **Tính thưa ($\lambda\|\mathbf{w}\|_1$):** Các góc nhọn nằm trên trục tọa độ của hình thoi $\ell_1$ đẩy các trọng số không liên quan về **đúng bằng không**.

<!--en:a04776c7-->
::: {.slide title="Phân rã trị riêng: các hướng bất biến và định lý phổ"}

<!--en:54cce930-->
[Phân rã trị riêng]{.kicker}

<!--en:1465fe79-->
- Một vector $\mathbf{v}$ khác không là **vector riêng** của $\mathbf{A} \in \mathbb{R}^{n \times n}$ ứng với **trị riêng** $\lambda$ nếu $\mathbf{A}\mathbf{v} = \lambda \mathbf{v} \Longrightarrow \mathbf{A}^k \mathbf{v} = \lambda^k \mathbf{v}$.

<!--en:d2bdf815-->
- **Định lý phổ:** Mọi ma trận thực đối xứng $\mathbf{S} = \mathbf{S}^\top$ đều có $n$ **trị riêng thực** và một **cơ sở riêng trực chuẩn** (`linalg.eigh`).

<!--en:8efc277b-->
::: {.slide title="Lặp lũy thừa và chuẩn phổ"}

<!--en:bfa75699-->
[Nhân ma trận lặp lại]{.kicker}

<!--en:5ef7357f-->
- Khai triển một đầu vào bất kỳ $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ trong cơ sở riêng trực chuẩn cho thấy cách phép nhân lặp tiến triển:
  $$\mathbf{A}^k \mathbf{x} = \sum_{i=1}^n c_i \lambda_i^k \mathbf{v}_i$$

<!--en:4bc6f80d-->
- **Lặp lũy thừa:** Khi $k$ tăng lên, số hạng có $|\lambda_i|$ lớn nhất sẽ chiếm ưu thế, gióng thẳng $\mathbf{A}^k\mathbf{x}$ theo vector riêng trội và kéo giãn chuẩn của nó theo hệ số $\max_i |\lambda_i|$ sau mỗi bước.

<!--en:345f04ce-->
- Đối với ma trận đối xứng $\mathbf{A}$, giá trị $\max_i |\lambda_i|$ bằng **chuẩn phổ** $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$ (hệ số kéo giãn cực đại).

<!--en:ca91fb4d-->
::: {.slide title="Động lực học phổ trong mạng sâu: tín hiệu bùng nổ và tiêu biến"}

<!--en:e4de5c27-->
[Vì sao khởi tạo và chuẩn hóa quan trọng]{.kicker}

<!--en:e5f6e025-->
- Qua $L = 50$ tầng, chỉ cần trị riêng lệch đi $10\%$ ($\lambda_1 = 1.1$, $\lambda_2 = 0.9$) cũng đủ khiến tín hiệu bùng nổ tới $1.1^{50} \approx \mathbf{117.4\times}$ hoặc tiêu biến xuống còn $0.9^{50} \approx \mathbf{0.0052\times}$.

<!--en:4e5674a7-->
- Nhu cầu giữ các hệ số kéo giãn của mỗi tầng (tức các giá trị kỳ dị của nó) gần bằng $1$ chính là động lực cho **khởi tạo Xavier/He**, **kết nối phần dư** và **LayerNorm**.

<!--en:dc9c827f-->
::: {.slide title="Tóm tắt: các phép toán đại số tuyến tính, kích thước và vai trò"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:78c9afef-->
| Phép toán | Biểu thức | Quy tắc kích thước | FLOP | Vai trò trong học sâu |

<!--en:34b7c196-->
| **Tích Hadamard** | $\mathbf{A} \odot \mathbf{B}$ (`A * B`) | $(m, n) \to (m, n)$ | $mn$ | Cơ chế cổng trong LSTM, SwiGLU, mặt nạ |

<!--en:df28d43e-->
| **Rút gọn theo trục** | `sum(axis=1, keepdims=True)` | $(m, n) \to (m, 1)$ | $mn$ | Chuẩn hóa softmax, LayerNorm |

<!--en:27eb2724-->
| **Tích vô hướng và cosin** | $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|_2\|\mathbf{y}\|_2\cos\theta$ | $(d,), (d,) \to ()$ | $2d$ | Logit của nơ-ron, độ tương đồng truy vấn–khóa |

<!--en:b49749e0-->
| **Ma trận–vector** | $\mathbf{A}\mathbf{x}$ (`A @ x`) | $(m, n) \times (n,) \to (m,)$ | $2mn$ | Ánh xạ tuyến tính cho một mẫu đơn lẻ |

<!--en:20ce1c9b-->
| **Ma trận–ma trận** | $\mathbf{C} = \mathbf{X}\mathbf{W}$ (`X @ W`) | $(n, k) \times (k, m) \to (n, m)$ | $2nkm$ | Tầng kết nối đầy đủ và tầng chú ý theo batch |

<!--en:2b77318a-->
| **Các chuẩn ($\ell_2, \ell_1, \textrm{F}$)** | $\|\mathbf{x}\|_2, \|\mathbf{x}\|_1, \|\mathbf{W}\|_\textrm{F}$ | Mọi tensor $\to ()$ | $2N$ | Mất mát MSE/MAE, suy giảm trọng số, gọt gradient |

<!--en:555bc743-->
| **Phân rã trị riêng** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v} \Rightarrow \mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}$ | $(n, n) \to (\lambda_i, \mathbf{v}_i)$ | $O(n^3)$ | Tín hiệu bùng nổ/tiêu biến, độ cong |
