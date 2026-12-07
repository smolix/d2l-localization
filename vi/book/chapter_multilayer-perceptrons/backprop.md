<!--en:dfe88535-->
# Lan truyền ngược

<!--en:93f840b7-->
Trong :numref:`sec_mlp-implementation`, ta đã huấn luyện toàn bộ $203{,}530$ tham số của mạng MLP trên Fashion-MNIST mà không phải viết tay một đạo hàm nào: vi phân tự động đã tính mọi gradient thay cho ta. Trong :numref:`sec_autograd`, ta đã thấy nguyên lý tổng quát: vi phân tự động chế độ ngược ghi lại lượt lan truyền xuôi dưới dạng đồ thị tính toán rồi áp dụng quy tắc dây chuyền đi ngược từ hàm mất mát vô hướng về đầu vào.

<!--en:3c8bfbcf-->
Trong mục này, ta mở chiếc hộp đen đó ra đối với perceptron đa tầng. Toàn bộ một mạng MLP chỉ cần đúng **ba quy tắc giải tích ma trận cục bộ**: nhân ma trận, cộng hệ số điều chỉnh phát rộng và hàm kích hoạt theo từng phần tử. Lần lượt đi qua ba quy tắc ấy sẽ giải đáp ba câu hỏi kỹ thuật cốt yếu:

<!--en:6130e6f7-->
1. Bằng cách nào chỉ một lượt lan truyền ngược duy nhất lại tính được hàng trăm nghìn đạo hàm riêng với chi phí số học không quá khoảng $2\times$ chi phí của một lượt lan truyền xuôi?

<!--en:68bc102c-->
2. Vì sao huấn luyện tiêu tốn bộ nhớ GPU nhiều hơn hẳn suy luận, và vì sao lượng bộ nhớ đó tăng tuyến tính theo cả kích thước minibatch $n$ lẫn độ sâu $K$?

<!--en:6ee47c78-->
3. Hiện tượng đơn vị ReLU bị chết cùng sự tiêu biến hoặc bùng nổ gradient phát sinh một cách cơ học như thế nào từ hệ thức truy hồi ngược?

<!--en:7c4f2d09-->
## Đồ thị tính toán

<!--en:f5edf441-->
### Đồ thị nhỏ

<!--en:113b7acd-->
Để ôn lại vi phân chế độ ngược ở dạng tinh giản nhất, hãy xét biểu thức ba biến vô hướng $e = (a + b)\,c$ tại $a = 2, b = 1, c = -3$ (:numref:`fig_mdl-mlp-backprop-small`). *Lượt lan truyền xuôi* (từ trái sang phải) tính $u = a + b = 3$ và $e = u\,c = -9$. *Lượt lan truyền ngược* (từ phải sang trái) gieo giá trị mầm $\partial e / \partial e = 1$ và áp dụng một đạo hàm cục bộ tại mỗi nút:

<!--en:02aae982-->
- Tại nút nhân $e = u\,c$: $\partial e / \partial u = c = -3$ và $\partial e / \partial c = u = 3$.

<!--en:34bcecc4-->
- Tại nút cộng $u = a + b$: $\partial u / \partial a = \partial u / \partial b = 1$, suy ra $\partial e / \partial a = \partial e / \partial b = -3$.

<!--en:d9319349-->
![Đồ thị tính toán của $e = (a + b)\,c$ tại $a = 2, b = 1, c = -3$, hiển thị các giá trị xuôi (màu đen) và đạo hàm chế độ ngược $\partial e / \partial (\cdot)$ (màu đỏ).](../img/mdl-mlp-backprop-small.svg)

<!--en:dc037565-->
Hãy để ý hai quy tắc phổ quát đã hiện diện rõ ngay tại đây: (i) nút cộng sao chép nguyên vẹn gradient đi vào cho từng số hạng, trong khi nút nhân lấy gradient đi vào nhân với thừa số *kia* (đòi hỏi lượt lan truyền xuôi phải lưu tạm $u$ và $c$); và (ii) lượt lan truyền ngược duyệt đồ thị theo *thứ tự tô-pô đảo ngược*.

<!--en:2abc79ed-->
### Đồ thị của một mạng MLP

<!--en:f1ab404a-->
Bây giờ hãy xét mạng MLP một tầng ẩn của ta (:numref:`fig_forward`) trên một minibatch $\mathbf{X} \in \mathbb{R}^{n \times d}$ với các tham số $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$, $\mathbf{b}^{(1)} \in \mathbb{R}^h$, $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$, $\mathbf{b}^{(2)} \in \mathbb{R}^q$ và lượng phạt suy giảm trọng số $\ell_2$ là $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$:

<!--en:0d0c3a5d-->
trong đó $L$ là mất mát entropy chéo trung bình trên minibatch và $\|\mathbf{W}\|_{\textrm{F}}^2 = \sum_{r,j} w_{rj}^2$ là bình phương chuẩn Frobenius.

<!--en:d0836c3f-->
![Đồ thị tính toán lượt lan truyền xuôi của mạng MLP một tầng ẩn kèm suy giảm trọng số ($d = 784, h = 256, q = 10$). Các nút tham số được tô bóng; mỗi ma trận trọng số đồng thời đi vào tầng affine của nó và đi vào lượng phạt điều chuẩn $s$.](../img/mdl-mlp-forward-graph.svg)

<!--en:17b008a9-->
## Lan truyền ngược qua mạng MLP

<!--en:798c3056-->
### Quy tắc cục bộ cho ma trận

<!--en:0f7bdb09-->
Với mọi ma trận $\mathbf{A}$, ta viết $\partial J / \partial \mathbf{A}$ để chỉ ma trận các đạo hàm riêng $(\partial J / \partial a_{ij})$ có *cùng kích thước chính xác* với $\mathbf{A}$. Ba quy tắc tích vector–Jacobi cục bộ (:numref:`subsec_mdl-layer-vjp`) xử lý trọn vẹn mọi tầng của mạng MLP:

<!--en:7fd937bb-->
1. **Phép nhân ma trận ($\mathbf{A} = \mathbf{X}\mathbf{W}$ với $\mathbf{X} \in \mathbb{R}^{n \times d}, \mathbf{W} \in \mathbb{R}^{d \times h}$):** Khi biết gradient từ tầng trên truyền về $\mathbf{G} = \partial J / \partial \mathbf{A} \in \mathbb{R}^{n \times h}$, vì $a_{ij} = \sum_r x_{ir} w_{rj}$, quy tắc dây chuyền cho ta $\partial J / \partial w_{rj} = \sum_i x_{ir} g_{ij}$ và $\partial J / \partial x_{ir} = \sum_j g_{ij} w_{rj}$, hay viết dưới dạng ma trận:
   $$
   \frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top \mathbf{G}, \qquad
   \frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\,\mathbf{W}^\top.
   $$
   :eqlabel:`eq_backprop-matmul`
   Hãy để ý cách các kích thước ăn khớp khít khao: $\mathbf{X}^\top\mathbf{G}$ có cỡ $(d \times n)(n \times h) = d \times h$ (khớp với $\mathbf{W}$), còn $\mathbf{G}\mathbf{W}^\top$ có cỡ $(n \times h)(h \times d) = n \times d$ (khớp với $\mathbf{X}$). Giống hệt phép nhân vô hướng, việc tính $\partial J / \partial \mathbf{W}$ cần đầu vào $\mathbf{X}$ đã lưu tạm từ lượt xuôi, trong khi việc tính $\partial J / \partial \mathbf{X}$ truyền ngược tín hiệu lỗi qua $\mathbf{W}^\top$.

<!--en:786b77d2-->
2. **Cộng hệ số điều chỉnh phát rộng ($\mathbf{Z} = \mathbf{A} + \mathbf{b}$ với $\mathbf{b} \in \mathbb{R}^h$):** Vì $b_j$ được cộng vào mọi hàng $i$ của cột $j$, đạo hàm $\partial J / \partial \mathbf{A} = \mathbf{G}$ đi thẳng qua không đổi, trong khi $\partial J / \partial \mathbf{b} = \mathbf{G}^\top\mathbf{1}_n$ lấy tổng của $\mathbf{G}$ dọc theo $n$ ví dụ (các hàng).

<!--en:32d98056-->
3. **Hàm kích hoạt theo từng phần tử ($\mathbf{H} = \phi(\mathbf{Z})$):** Vì $h_{ij} = \phi(z_{ij})$ chỉ phụ thuộc vào phần tử $(i, j)$, độ dốc kích hoạt cục bộ đóng mở gradient từ trên truyền xuống theo từng phần tử (tích Hadamard $\odot$):
   $$\frac{\partial J}{\partial \mathbf{Z}} = \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z}).$$

<!--en:e2e02f72-->
### Lượt lan truyền ngược

<!--en:a55b8c8b-->
Xuất phát từ $\partial J / \partial \mathbf{O} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$ (:numref:`subsec_softmax_and_derivatives`, trong đó $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{O})$ và $\mathbf{Y} \in \{0, 1\}^{n \times q}$ là ma trận nhãn one-hot) cùng $\partial s / \partial \mathbf{W}^{(k)} = \lambda \mathbf{W}^{(k)}$, áp dụng ba quy tắc trên theo thứ tự tô-pô đảo ngược từ đầu ra về đầu vào cho ta trọn vẹn lượt lan truyền ngược của MLP:

<!--en:aa31ea54-->
Đối với một mạng MLP tổng quát gồm $K$ tầng ($\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}, \mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$), mỗi tầng $k = K-1, \ldots, 1$ đều thực thi đúng cùng một mô-đun hai bước:

<!--en:7bf4dd3f-->
### Ví dụ giải chi tiết

<!--en:b248a355-->
Hãy tính tay theo :eqref:`eq_backprop-mlp` trên một mạng tí hon ($n = 1, d = h = 2, q = 1$, hàm kích hoạt ReLU, các hệ số điều chỉnh bằng không, $\lambda = 0$ và mất mát bình phương $L = \frac{1}{2}(o - y)^2$):

<!--en:46a61340-->
Ở lượt lan truyền xuôi (:numref:`fig_mdl-mlp-backprop-graph`), ta có $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} = \begin{bmatrix} -1 & 2 \end{bmatrix}$, $\mathbf{H} = \mathrm{ReLU}(\mathbf{Z}) = \begin{bmatrix} 0 & 2 \end{bmatrix}$ (đơn vị 1 không hoạt động), $o = \mathbf{H}\mathbf{W}^{(2)} = -2$ và $L = \frac{1}{2}(-2)^2 = 2$. Ở lượt lan truyền ngược, $\partial L / \partial o = o - y = -2$, và

<!--en:e83fafed-->
Hãy để ý rằng toàn bộ cột thứ nhất của $\partial L / \partial \mathbf{W}^{(1)}$ đều bằng không: vì $z_1 = -1 < 0$, giá trị $\phi'(z_1) = 0$ đã chặn hoàn toàn gradient phía trên $\partial L / \partial h_1 = -4$, không cho nó truyền tới bất kỳ trọng số nào đi vào đơn vị 1.

<!--en:2fd42c2f-->
![Các giá trị xuôi (màu đen) và gradient ngược (màu đỏ) của ví dụ giải chi tiết :eqref:`eq_backprop-example`. Vì $z_1 = -1 < 0$, cổng ReLU triệt tiêu $\partial L / \partial z_1$ cùng toàn bộ cột thứ nhất của $\partial L / \partial \mathbf{W}^{(1)}$.](../img/mdl-mlp-backprop-graph.svg)

<!--en:4f5d3d74-->
### Kiểm tra lượt lan truyền ngược trên một minibatch

<!--en:70adbda6-->
Hãy lập trình :eqref:`eq_backprop-mlp` trong hàm `mlp_backward` và kiểm chứng nó ở định dạng dấu phẩy động 64-bit đối chiếu với vi phân tự động của từng framework trên một minibatch ngẫu nhiên cỡ $256 \times 784$ ($h = 256, q = 10, \lambda = 10^{-3}$):

<!--en:118d7b60-->
Hãy sinh một minibatch ngẫu nhiên gồm 256 ví dụ với đúng kích thước và cách khởi tạo của :numref:`sec_mlp-implementation` cộng thêm $\lambda = 10^{-3}$, rồi so sánh `mlp_backward` với cơ chế vi phân tự động tích hợp sẵn của từng framework. Tuân theo thông lệ chuẩn khi kiểm tra gradient, ta chạy ở dấu phẩy động 64-bit (có ngưỡng làm tròn ~$10^{-16}$ giúp bắt gọn ngay cả những lỗi đại số rất nhỏ) và báo cáo sai lệch tương đối lớn nhất trên từng tensor tham số.

<!--en:b1140cd7-->
Mọi gradient tham số đều khớp với vi phân tự động trong phạm vi sai số tương đối $10^{-15}$, tức chỉ cỡ vài đơn vị của epsilon máy độ chính xác kép $2.2 \times 10^{-16}$.

<!--en:08580c55-->
## Bộ nhớ và tính toán

<!--en:7fa4ab64-->
### Giá trị kích hoạt lưu trữ so với bộ nhớ tham số

<!--en:9269bfbf-->
Nhìn vào :eqref:`eq_backprop-mlp`, việc tính $\partial J / \partial \mathbf{W}^{(2)}$ và $\partial J / \partial \mathbf{W}^{(1)}$ trong lượt lan truyền ngược đòi hỏi lượt lan truyền xuôi phải giữ lại $\mathbf{X}$, $\mathbf{H}$ (đối với ReLU cũng đồng thời mã hóa mặt nạ $\mathbf{Z} > 0$) và $\hat{\mathbf{Y}}$. Trên mạng MLP Fashion-MNIST của ta ($d = 784, h = 256, q = 10$) với kích thước minibatch $n = 256$, các tensor lưu tạm này chứa

<!--en:266b7ecd-->
vốn đã vượt quá $203{,}530$ tham số của mô hình ($\approx 0.8\textrm{ MB}$). Trong một mạng gồm $K$ tầng, bộ nhớ kích hoạt tăng tuyến tính theo *cả* kích thước batch $n$ lẫn độ sâu $K$, trong khi quá trình suy luận có thể hủy bỏ ngay giá trị kích hoạt của từng tầng ngay sau khi tính xong tầng kế tiếp.

<!--en:bb419b69-->
### Chi phí số học

<!--en:45c6d9f1-->
Ở lượt lan truyền xuôi, mỗi ví dụ thực hiện $d h + h q = 784 \times 256 + 256 \times 10 = 203{,}264$ phép nhân–cộng. Ở lượt lan truyền ngược, mỗi phép nhân ma trận tại tầng bên trong $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ đẻ ra *hai* phép nhân ma trận ngược có cùng kích thước ($\mathbf{H}^{(k-1)\top}\mathbf{G}$ cho trọng số và $\mathbf{G}\mathbf{W}^{(k)\top}$ cho kích hoạt tầng dưới), trong khi tầng đầu tiên chỉ cần $\mathbf{X}^\top\mathbf{G}_Z$ (vì không cần tính $\partial J / \partial \mathbf{X}$). Do đó, với mạng MLP hai tầng của ta, lượt lan truyền ngược tiêu tốn $d h + 2 h q = 205{,}824$ phép nhân–cộng, xấp xỉ ngang với lượt lan truyền xuôi: tầng thứ nhất chiếm gần hết khối lượng tính toán mà chỉ cần một phép nhân ngược duy nhất. Trong một mạng sâu, gần như mọi tầng đều là tầng bên trong nên lượt ngược tốn $\sim 2\times$ lượt xuôi và trọn một bước huấn luyện tốn xấp xỉ $3\times$ suy luận xuôi. Dù trong trường hợp nào, toàn bộ $203{,}530$ đạo hàm cũng chỉ tốn thêm tương đương một hoặc hai lượt lan truyền xuôi, trái ngược với sai phân hữu hạn một phía phải tiêu tốn thêm một lượt xuôi chỉ để tính cho *một* tham số vô hướng duy nhất.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:c3f7335d-->
Lan truyền ngược qua perceptron đa tầng rút gọn về ba quy tắc ma trận cục bộ được áp dụng theo thứ tự tô-pô đảo ngược: $\partial J / \partial \mathbf{W} = \mathbf{X}^\top\mathbf{G}$ và $\partial J / \partial \mathbf{X} = \mathbf{G}\mathbf{W}^\top$ đối với tích ma trận $\mathbf{A} = \mathbf{X}\mathbf{W}$, lấy tổng theo hàng $\mathbf{G}^\top\mathbf{1}$ đối với hệ số điều chỉnh phát rộng, và đóng mở từng phần tử $\mathbf{G} \odot \phi'(\mathbf{Z})$ đối với hàm kích hoạt, đồng thời cộng dồn các gradient đi vào bất cứ nơi nào tham số vừa đi vào mất mát dữ liệu vừa đi vào suy giảm trọng số. Vì $\mathbf{X}^\top\mathbf{G}$ phụ thuộc vào đầu vào lượt xuôi của từng tầng, quá trình huấn luyện buộc phải lưu tạm các giá trị kích hoạt trung gian suốt lượt quét xuôi, đòi hỏi dung lượng bộ nhớ $O(nKh)$ tăng tuyến tính theo kích thước batch và độ sâu. Đổi lại, chỉ một lượt quét ngược duy nhất đã tính đủ toàn bộ gradient tham số với số FLOP tối đa chỉ bằng khoảng hai lần một lượt lan truyền xuôi.

<!--en:2294243a-->
## Bài tập

<!--en:449eeca1-->
1. **Ma trận Jacobi của một tầng.** Gradient của đại lượng vô hướng $J$ theo $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ có cùng kích thước với $\mathbf{W}^{(2)}$. Đạo hàm của ma trận $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} \in \mathbb{R}^{n \times q}$ theo $\mathbf{W}^{(2)}$ là một đối tượng lớn hơn nhiều, gồm một phần tử $\partial o_{ij} / \partial w_{rt}$ cho từng tổ hợp của bốn chỉ số.
    1. Đối tượng $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ có tất cả bao nhiêu phần tử, và tối đa bao nhiêu phần tử trong số đó có thể khác không?
    1. Hãy khai triển quy tắc dây chuyền $\partial J / \partial w_{rt} = \sum_{i, j} (\partial J / \partial o_{ij})(\partial o_{ij} / \partial w_{rt})$ để khôi phục lại biểu thức $\mathbf{H}^\top \partial J / \partial \mathbf{O}$.
    1. Tensor $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ sẽ chiếm bao nhiêu bộ nhớ ở dấu phẩy động 32-bit đối với mạng MLP trong :numref:`sec_mlp-implementation` khi $n = 256$? Hãy giải thích vì sao lan truyền ngược không bao giờ tạo ra đối tượng này.

<!--en:808a22a0-->
1. **Bộ nhớ của mạng sâu hơn.** Xét một mạng MLP có $d$ đầu vào, $q$ đầu ra và $K$ tầng, trong đó $K - 1$ tầng ẩn là các tầng ReLU có độ rộng $h$, được huấn luyện trên các minibatch gồm $n$ ví dụ.
    1. Dựa vào công thức cho mạng $K$ tầng trong bài học, hãy liệt kê các giá trị mà lượt lan truyền ngược cần đọc và đếm số lượng của chúng. Hãy đếm tổng số tham số của mạng.
    1. Quá trình dự đoán có thể xóa từng giá trị ngay khi tầng kế tiếp đã sử dụng xong. Hãy đếm số lượng giá trị lớn nhất mà quá trình dự đoán phải giữ tại bất kỳ thời điểm nào.
    1. Với $d = 784$, $h = 256$ và $q = 10$, hãy tìm kích thước minibatch nhỏ nhất mà tại đó số lượng giá trị phải lưu trữ vượt quá số lượng tham số, ứng với $K = 2$ và ứng với $K = 11$.

<!--en:1db58f6f-->
1. [code] **Kiểm tra gradient.** Trước khi có vi phân tự động, một lượt lan truyền ngược viết tay luôn được kiểm tra đối chiếu với sai phân hữu hạn.
    1. Hãy chọn một phần tử $w$ của $\mathbf{W}^{(1)}$ và so sánh gradient của nó tính từ `mlp_backward` với sai phân trung tâm $\bigl(J(w + \epsilon) - J(w - \epsilon)\bigr) / (2\epsilon)$ ứng với $\epsilon = 10^{-1}, 10^{-2}, \ldots, 10^{-7}$, một lần ở dấu phẩy động 32-bit và một lần ở dấu phẩy động 64-bit. Hãy vẽ sai số tương đối theo $\epsilon$ trên hệ trục logarit.
    1. Hãy giải thích hình dạng của các đường cong thu được. Loại sai số nào giảm theo $\epsilon$, loại nào tăng lên, và chúng cân bằng nhau ở đâu trong từng mức độ chính xác số học?
    1. Phép kiểm tra này có thể báo lỗi dù gradient hoàn toàn đúng khi một giá trị tiền kích hoạt nằm trong phạm vi $\epsilon$ quanh điểm không. Hãy giải thích vì sao và nêu cách phòng tránh.

<!--en:5fc8b664-->
1. **Chế độ xuôi.** Lan truyền ngược gieo $\partial J / \partial J = 1$ tại đầu ra rồi quét ngược đồ thị. Vi phân chế độ xuôi thay vào đó gieo $\partial w / \partial w = 1$ tại một tham số vô hướng $w$ được chọn trước rồi quét xuôi: mỗi nút tính đạo hàm giá trị của nó theo $w$ từ đạo hàm của các đầu vào đi vào nút đó.
    1. Hãy dùng chế độ xuôi để tính lại $\partial L / \partial \mathbf{W}^{(1)}$ cho mạng trong :eqref:`eq_backprop-example`, mỗi lượt quét ứng với một phần tử của $\mathbf{W}^{(1)}$.
    1. Mỗi chế độ cần bao nhiêu lượt quét để thu đủ cả sáu gradient trọng số của mạng này? Những tích nào bị chế độ xuôi tính đi tính lại ở mọi lượt quét trong khi chế độ ngược chỉ tính đúng một lần?

    *Phỏng theo Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Bài tập 7.12 và 7.13.*

<!--en:346234ed-->
1. [extended] **Bộ máy autograd thu nhỏ.** ● Hãy tự xây dựng một bộ máy vi phân tự động thu nhỏ và dùng nó để tính lại gradient của mạng trong :eqref:`eq_backprop-example`.
    1. Hãy viết một lớp vô hướng `Value` ghi lại cho mỗi kết quả các đầu vào cùng phép toán đã tạo ra nó (đồ thị tính toán), hỗ trợ `+`, `*` và `relu`. (*Gợi ý:* hãy lập trình `__add__` và `__mul__` sao cho mỗi phương thức trả về một đối tượng `Value` mới giữ tham chiếu tới các nút cha cùng một hàm nhỏ truyền ngược gradient một bước.)
    1. Hãy lập trình `backward()`: sắp xếp tô-pô đồ thị, gieo gradient của nút đầu ra bằng $1$, rồi duyệt các nút theo thứ tự ngược để mỗi nút truyền gradient của mình về các nút cha. Hãy đảm bảo rằng gradient được *cộng dồn* (`+=` chứ không phải `=`) khi một giá trị được sử dụng nhiều hơn một lần.
    1. Hãy tính lại đồ thị trong :numref:`fig_mdl-mlp-backprop-small` cùng ví dụ giải chi tiết :eqref:`eq_backprop-example` bằng bộ máy của bạn (trải các phép nhân ma trận thành phép toán vô hướng), rồi đối chiếu các gradient với kết quả đã suy dẫn trong mục này.
    1. Xét chuỗi tính toán trong đó đầu vào vô hướng $x$ sinh ra $v_i = f_i(x)$ với $i = 1, 2, 3$, giá trị trung gian $m = v_1 + v_2 + v_3$, các giá trị $p_j = g_j(m)$ với $j = 1, 2, 3$ và hàm mất mát $L = p_1 + p_2 + p_3$. Đặt $\alpha_i = f_i'(x)$ và $\beta_j = g_j'(m)$. Quy tắc dây chuyền viết dưới dạng tổng theo mọi đường đi phải liệt kê $3 \times 3 = 9$ đường đi từ $x$ tới $L$, mỗi đường đóng góp tích $\alpha_i \beta_j$. Hãy chỉ ra rằng bộ máy của bạn thay vào đó tính $(\alpha_1 + \alpha_2 + \alpha_3)(\beta_1 + \beta_2 + \beta_3)$ nhờ cộng dồn gradient tại $m$ một lần duy nhất, và giải thích vì sao cơ chế chia sẻ này giữ cho lan truyền ngược khả thi về chi phí tính toán trong các mạng sâu.

    *Phỏng theo Andrej Karpathy, [micrograd](https://github.com/karpathy/micrograd), `micrograd/engine.py`.*
   :exlabel:`ex_backprop-autograd-engine`

<!--en:d24f2249-->
[Thảo luận](https://d2l.discourse.group/t/102)

<!--en:cefa09b6-->
Lan truyền ngược và đồ thị tính toán trong MLP<br>**đồ thị DAG chế độ ngược · quy tắc ma trận cục bộ · lượt ngược MLP 5 dòng · bộ nhớ kích hoạt và chi phí FLOP**

<!--en:ffe91e05-->
::: {.slide title="Vì sao một lượt lan truyền ngược tính đủ cả 203 530 gradient"}

<!--en:00b9344a-->
[Mở chiếc hộp đen]{.kicker}

<!--en:150ba285-->
- **Sai phân hữu hạn so với chế độ ngược:** Nhiễu loạn từng trọng số vô hướng $w \pm \epsilon$ đòi hỏi tới $203{,}530$ lượt lan truyền xuôi mỗi bước; vi phân chế độ ngược tính *toàn bộ* gradient tham số với **tối đa $\sim 2\times$ số FLOP của một lượt lan truyền xuôi**.

<!--en:7dad2e69-->
- **Tái sử dụng độ nhạy tầng trung gian:** Lan truyền ngược tính độ nhạy phía trên của mỗi tầng $\partial J / \partial \mathbf{Z}^{(k)}$ *đúng một lần* từ đỉnh xuống đáy rồi đọc ngay $\partial J / \partial \mathbf{W}^{(k)}$ chỉ bằng một phép nhân ma trận.

<!--en:dae56e1b-->
- **Cái giá bộ nhớ của huấn luyện:** Để nhân $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$, ta buộc phải lưu tạm giá trị kích hoạt xuôi của mọi tầng ẩn trong $O(nKh)$ bộ nhớ RAM trên GPU.

<!--en:80281870-->
::: {.slide title="Đồ thị tính toán ba nút: lan truyền xuôi và ngược"}

<!--en:c166b87e-->
[Đồ thị tính toán · giải phẫu vô hướng]{.kicker}

<!--en:f8e88bd0-->
Để quan sát vi phân chế độ ngược ở dạng tinh giản nhất, hãy lần theo $e = (a + b)\,c$ tại $a = 2, b = 1, c = -3$:

<!--en:1c1dfb36-->
- **Lượt lan truyền xuôi (trái sang phải):** Tính và lưu tạm các giá trị trung gian: $u = a + b = 3$, sau đó $e = u\,c = -9$.

<!--en:7d09f9a6-->
- **Lượt lan truyền ngược (phải sang trái):** Gieo giá trị mầm $\partial e / \partial e = 1$ và áp dụng một đạo hàm cục bộ tại mỗi nút theo thứ tự tô-pô đảo ngược:
  - **Nút nhân ($e = u\,c$):** Đổi chéo và nhân với đầu vào lưu tạm *còn lại*: $\partial e / \partial u = c = -3$ và $\partial e / \partial c = u = 3$.
  - **Nút cộng ($u = a + b$):** Truyền nguyên vẹn gradient đi vào sang cả hai nhánh: $\partial e / \partial a = \partial e / \partial b = -3$.

<!--en:31d7c373-->
::: {.slide title="Đồ thị tính toán của mạng MLP có điều chuẩn"}

<!--en:c632b454-->
[Đồ thị tính toán · DAG ma trận]{.kicker}

<!--en:eadc9beb-->
Trên minibatch $\mathbf{X} \in \mathbb{R}^{n \times d}$, mạng MLP một tầng ẩn kèm suy giảm trọng số $\ell_2$ là $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$ tạo thành một đồ thị có hướng không chu trình:

<!--en:5a589966-->
- **Chuỗi lan truyền xuôi:** $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ $\to$ $\mathbf{H} = \phi(\mathbf{Z})$ $\to$ $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$:
  $$J = L(\mathbf{O}, \mathbf{Y}) + s$$

<!--en:885d08d9-->
- **Các nút tham số rẽ nhánh (tô bóng):** Mỗi ma trận trọng số $\mathbf{W}^{(k)}$ đi vào *hai* nút con: tầng affine của nó và lượng phạt chuẩn Frobenius $s$.

<!--en:a7ab9a20-->
- **Quy tắc dây chuyền nhiều biến tại điểm rẽ nhánh:** Bất cứ khi nào một nút cấp đầu vào cho nhiều nhánh xuôi dòng, gradient ngược tại nút đó bằng **tổng** (`+=`) các gradient quay về dọc theo mọi cung đi ra.

<!--en:fb6750af-->
::: {.slide title="Quy tắc cục bộ 1: phép nhân ma trận A = XW"}

<!--en:304ee12b-->
[Giải tích ma trận cục bộ]{.kicker}

<!--en:0c4a8f41-->
- **Khai triển theo tọa độ:** Phần tử $w_{rj}$ tác động lên mọi ví dụ $i$ ở cột $j$ ($\sum_i x_{ir} g_{ij}$), trong khi phần tử $x_{ir}$ tác động lên mọi đơn vị đầu ra $j$ ở hàng $i$ ($\sum_j g_{ij} w_{rj}$).

<!--en:8f36b97e-->
- **Kiểm tra khớp kích thước:** $\mathbf{X}^\top\mathbf{G}$ là cách *duy nhất* để nhân hai ma trận cỡ $(n \times d)$ và $(n \times h)$ ra ma trận cỡ $(d \times h)$, đòi hỏi phải lưu tạm đầu vào lượt xuôi $\mathbf{X}$.

<!--en:00b8514b-->
::: {.slide title="Quy tắc cục bộ 2 và 3: hệ số điều chỉnh phát rộng và hàm kích hoạt"}

<!--en:304ee12b-2-->
[Giải tích ma trận cục bộ]{.kicker}

<!--en:e634be2f-->
- **Hệ số điều chỉnh phát rộng ($\mathbf{Z} = \mathbf{A} + \mathbf{b}$):** Sao chép nguyên vẹn $\mathbf{G}$ sang $\mathbf{A}$ và lấy tổng dọc theo trục batch (`G.sum(axis=0)`).

<!--en:93d29a19-->
- **Hàm kích hoạt từng phần tử ($\mathbf{H} = \phi(\mathbf{Z})$):** Đóng mở gradient truyền từ trên xuống theo từng vị trí (tích Hadamard $\odot$) bằng độ dốc cục bộ $\phi'(z_{ij})$.

<!--en:b68ad3e4-->
::: {.slide title="Trọn vẹn lượt lan truyền ngược năm dòng của mạng MLP"}

<!--en:f7d3012f-->
[Lắp ghép lượt quét ngược]{.kicker}

<!--en:f545a8c8-->
- **Phân bổ công trạng từ trên xuống:** Gieo $\mathbf{G}_{\mathbf{O}} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$ tại các logit softmax và đọc ngay $\nabla\mathbf{W}^{(2)} = \mathbf{H}^\top\mathbf{G}_{\mathbf{O}} + \lambda\mathbf{W}^{(2)}$.

<!--en:08e384b5-->
- **Định tuyến lỗi tầng ẩn:** Chiếu $\mathbf{G}_{\mathbf{O}}\mathbf{W}^{(2)\top}$ ngược về các đơn vị ẩn, đóng mở cổng qua $\odot\,\phi'(\mathbf{Z})$ rồi lập $\nabla\mathbf{W}^{(1)} = \mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} + \lambda\mathbf{W}^{(1)}$.

<!--en:21e3f219-->
::: {.slide title="Tổng quát hóa lên K tầng: hệ thức truy hồi ngược"}

<!--en:66910ece-->
[Hệ thức truy hồi MLP sâu]{.kicker}

<!--en:ae9382f3-->
- **Mô-đun tầng hai bước:** Mọi tầng ẩn $k = K - 1, \ldots, 1$ đều chiếu lỗi phía trên qua $\mathbf{W}^{(k+1)\top}$, đóng mở qua $\odot\,\phi'(\mathbf{Z}^{(k)})$ và tính ngay $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$.

<!--en:2140e1df-->
- **Chuỗi tích dọc theo chiều sâu:** Việc nhân lặp đi lặp lại với $\mathbf{W}^{(k)\top}$ và $\phi'(\mathbf{Z}^{(k)})$ giải thích trực tiếp vì sao gradient bị tiêu biến hoặc bùng nổ trong các mạng sâu.

<!--en:0fe6ad9f-->
::: {.slide title="Ví dụ số chi tiết: tính tay lượt xuôi và lượt ngược"}

<!--en:0a27393b-->
[Ví dụ giải chi tiết · con số]{.kicker}

<!--en:f5c368f1-->
- **Thiết lập (ReLU $2 \to 2 \to 1$):** $\mathbf{X} = [1, 2]$, $\mathbf{W}^{(1)} = \begin{bmatrix} 1 & 0 \\ -1 & 1 \end{bmatrix}$, $\mathbf{W}^{(2)} = [2, -1]^\top$, $y = 0$, $L = \frac{1}{2}(o - y)^2$.

<!--en:de1aec6c-->
- **Lượt xuôi:** $\mathbf{Z} = [-1, 2] \to \mathbf{H} = [0, 2] \to o = -2 \to L = 2$.

<!--en:ad645a55-->
- **Lượt ngược:** $\partial L/\partial o = -2 \implies \nabla\mathbf{H} = [-4, 2] \implies \nabla\mathbf{Z} = [-4, 2] \odot [0, 1] = [0, 2]$, triệt tiêu toàn bộ cột 1 của $\nabla\mathbf{W}^{(1)}$.

<!--en:a3be2b57-->
::: {.slide title="Trực quan hóa cổng ReLU bị chết trên đồ thị ngược"}

<!--en:b9fee103-->
[Ví dụ giải chi tiết · đồ thị]{.kicker}

<!--en:d8c8e724-->
Quan sát các giá trị xuôi (màu đen) và đạo hàm chế độ ngược (màu đỏ) trên đồ thị tính toán giúp giải thích cơ học cách một **đơn vị ReLU bị chết** đóng băng quá trình học:

<!--en:b0688692-->
- **Cột trọng số đi vào bị triệt tiêu:** Mặc dù đơn vị 1 có độ nhạy phía trên khá lớn $\partial L / \partial h_1 = -4$, giá trị tiền kích hoạt âm $z_1 = -1 < 0$ đã đặt độ dốc ReLU thành $\phi'(z_1) = 0$.

<!--en:63815ea4-->
- **Đình trệ vĩnh viễn nếu tắt trên toàn tập dữ liệu:** Phép chắn cổng $\partial L / \partial z_1 = 0$ xóa sạch toàn bộ cột thứ nhất của $\partial L / \partial \mathbf{W}^{(1)}$ ($\begin{bmatrix} 0 & 0 \end{bmatrix}^\top$), khiến cột 1 của $\mathbf{W}^{(1)}$ không bao giờ còn được cập nhật.

<!--en:550d1a10-->
::: {.slide title="Lập trình lượt lan truyền ngược năm dòng trong mã nguồn"}

<!--en:871c4e3e-->
[Kiểm chứng lan truyền ngược với autograd]{.kicker}

<!--en:7cd802aa-->
Ta chuyển trực tiếp năm phương trình ma trận thành hàm `mlp_backward(X, Y, W1, b1, W2, b2, lambd)`:

<!--en:ade79fab-->
Hãy để ý rằng với ReLU, chỉ cần lưu $\mathbf{H}$ (hoặc $\mathbf{Z}$) là đủ để tính mặt nạ nhị phân `(Z > 0)` ở dòng `G_Z = (G_O @ W2.T) * (Z > 0)`.

<!--en:5d96c8cb-->
::: {.slide title="Kiểm tra gradient float64: khớp autograd tới mức 10⁻¹⁵"}

<!--en:871c4e3e-2-->
[Kiểm chứng lan truyền ngược với autograd]{.kicker}

<!--en:25b33e0d-->
Chạy cả `mlp_backward` lẫn `autograd` của framework ở dấu phẩy động 64-bit (`float64`, epsilon máy $\approx 2.2 \times 10^{-16}$) trên một minibatch ngẫu nhiên cỡ $256 \times 784$ xác nhận công thức suy dẫn của ta khớp trong phạm vi sai số tương đối $10^{-15}$:

<!--en:14347382-->
::: {.slide title="Vì sao huấn luyện tốn nhiều bộ nhớ hơn suy luận"}

<!--en:24f0683f-->
[Chi phí hệ thống · bộ nhớ kích hoạt]{.kicker}

<!--en:cb40bdc7-->
- **Suy luận ($O(nh)$ RAM):** Ghi đè bộ đệm kích hoạt của từng tầng ngay sau khi tầng kế tiếp tính xong.

<!--en:b197aa82-->
- **Huấn luyện ($O(nKh)$ RAM):** Phải lưu tạm $\mathbf{X}$ ($0.80\textrm{ MB}$), $\mathbf{H}$ ($0.26\textrm{ MB}$) và $\hat{\mathbf{Y}}$ ($0.01\textrm{ MB}$) cho tới khi lượt ngược lập tích $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$.

<!--en:27d97f97-->
- **Mở rộng theo kích thước batch:** Ngay cả với mạng MLP có 1 tầng ẩn tại $n = 256$, bộ nhớ lưu tạm các giá trị kích hoạt ($1.08\textrm{ MB}$) đã vượt quá bộ nhớ lưu tham số mô hình ($0.81\textrm{ MB}$).

<!--en:c5d73f20-->
::: {.slide title="Chi phí số học: vì sao lượt ngược tốn ~2× lượt xuôi trong mạng sâu"}

<!--en:1848d3ca-->
[Chi phí hệ thống · FLOP]{.kicker}

<!--en:58a4b519-->
- **Lượt lan truyền xuôi ($203{,}264$ phép nhân–cộng / ảnh):** Thực hiện một phép nhân ma trận ở mỗi tầng ($\mathbf{X}\mathbf{W}^{(1)}$ và $\mathbf{H}\mathbf{W}^{(2)}$).

<!--en:92762c7a-->
- **Lượt lan truyền ngược ($205{,}824$ phép nhân–cộng / ảnh):** Mỗi phép nhân ma trận xuôi ở tầng bên trong $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ sinh ra **hai** phép nhân ma trận ngược có số FLOP y hệt ($\mathbf{H}^{(k-1)\top}\mathbf{G}$ và $\mathbf{G}\mathbf{W}^{(k)\top}$).

<!--en:799c3afa-->
- **Quy tắc kinh nghiệm 3×:** Trong mạng MLP 2 tầng, chi phí lượt ngược ≈ lượt xuôi (tầng đầu tiên bỏ qua $\partial J/\partial \mathbf{X}$); trong các chồng mạng sâu gần như mọi tầng đều là tầng bên trong, nên lượt ngược tốn $\approx 2\times$ FLOP lượt xuôi và trọn một bước huấn luyện tốn $\approx 3\times$ FLOP suy luận.

<!--en:043907fd-->
::: {.slide title="Chế độ ngược so với chế độ xuôi và sai phân hữu hạn"}

<!--en:9420b48e-->
[Chi phí hệ thống · so sánh thuật toán]{.kicker}

<!--en:54396114-->
Vì sao học sâu dựa vào lan truyền ngược chế độ ngược thay vì vi phân chế độ xuôi hay sai phân hữu hạn số học đối với hàm mất mát vô hướng $J: \mathbb{R}^P \to \mathbb{R}$ ($P = 203{,}530$)?

<!--en:01373feb-->
| Phương pháp lấy vi phân | Đại lượng tính được sau một lượt quét | Số lượt quét cần cho $\nabla J \in \mathbb{R}^P$ | Bộ nhớ kích hoạt | Tổng FLOP / bước ($P = 203{,}530$) |

<!--en:e3dcea2a-->
| **Sai phân hữu hạn** $\frac{J(w+\epsilon)-J(w-\epsilon)}{2\epsilon}$ | $1$ đạo hàm theo hướng vô hướng | $P$ (hoặc $2P$ nếu lấy trung tâm) | $O(nh)$ (không lưu tạm) | $\sim 203{,}530 \times$ lượt xuôi ($\sim 4 \times 10^{10}$) |

<!--en:c19f1d9c-->
| **Chế độ xuôi** (gieo $\dot{w}_i = 1$) | Tiếp tuyến $\partial (\cdot) / \partial w_i$ cho 1 trọng số | $P$ lượt quét xuôi | $O(nh)$ (không lưu tạm) | $\sim 203{,}530 \times$ lượt xuôi |

<!--en:ef868ba6-->
| **Chế độ ngược (lan truyền ngược)** (gieo $\bar{J} = 1$) | Liên hợp $\partial J / \partial (\cdot)$ cho **mọi** trọng số | **$1$ lượt quét ngược** | **Lưu tạm $O(nKh)$** | **$\sim 3 \times$ lượt xuôi ($\sim 6 \times 10^5$)** |

<!--en:f75f89af-->
Chế độ ngược chỉ cần $O(1)$ lượt quét đối với đầu ra vô hướng có rất nhiều đầu vào ($P \gg 1$), trong khi chế độ xuôi chỉ có lợi khi số lượng đầu ra lớn hơn nhiều số lượng đầu vào ($q \gg P$).

<!--en:b73cda75-->
::: {.slide title="Kiểm tra khái niệm: kích thước, bộ nhớ và ma trận Jacobi"}

<!--en:ffcb46a8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:4281f3c3-->
Hãy kiểm tra mức độ nắm vững cơ chế lan truyền ngược và quy luật mở rộng hệ thống của bạn:

<!--en:3b454001-->
1. **Tổng các tích ngoài:** Trong mạng MLP Fashion-MNIST với kích thước batch $n = 256$, tích $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}}$ có kích thước $(784, 256) \times (256, 256) = (784, 256)$. Khi viết thành tổng qua các ví dụ $i = 1, \ldots, 256$, mỗi ví dụ đóng góp ma trận hạng 1 nào?

<!--en:16d46932-->
2. **Bộ nhớ kích hoạt của mạng 10 tầng:** Nếu ta tăng độ sâu mạng MLP lên $10$ tầng ẩn có độ rộng $256$ ($n = 256$), quá trình huấn luyện phải lưu tạm bao nhiêu megabyte giá trị kích hoạt `float32` cho mỗi minibatch so với bộ nhớ tham số?

<!--en:e6a84cac-->
3. **Vì sao không lập toàn bộ ma trận Jacobi?** Tensor 4D đầy đủ $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ có kích thước $(n, q, h, q) = (256, 10, 256, 10)$ sẽ chiếm bao nhiêu bộ nhớ `float32` nếu được khởi tạo tường minh?

<!--en:557b98b6-->
**Đáp án:**

<!--en:53e1aa1d-->
1. **Tổng các tích ngoài:** $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} = \sum_{i=1}^{256} \mathbf{x}_i \mathbf{g}_{\mathbf{z}, i}^\top$, trong đó $\mathbf{x}_i \in \mathbb{R}^{784}$ là đầu vào của ví dụ $i$ và $\mathbf{g}_{\mathbf{z}, i} \in \mathbb{R}^{256}$ là gradient tiền kích hoạt tương ứng của nó.

<!--en:f3de1c92-->
2. **Bộ nhớ tại độ sâu 10:** $\mathbf{X}$ ($200{,}704$) + $10 \times \mathbf{H}^{(k)}$ ($10 \times 65{,}536$) + $\hat{\mathbf{Y}}$ ($2{,}560$) $= 858{,}624$ số thực $\approx 3.43\textrm{ MB}$ (vượt quá $795{,}658$ tham số $\approx 3.18\textrm{ MB}$).

<!--en:d32644ad-->
3. **Bùng nổ ma trận Jacobi đầy đủ:** $256 \times 10 \times 256 \times 10 \times 4\textrm{ B} \approx 26.2\textrm{ MB}$ chỉ riêng cho tầng đầu ra nhỏ gọn. Phép tích vector–Jacobi thu gọn trực tiếp $\mathbf{H}^\top\mathbf{G}_{\mathbf{O}}$ về kích thước $256 \times 10$ ($10\textrm{ KB}$).

<!--en:d95790c1-->
::: {.slide title="Tóm tắt: lan truyền ngược trong perceptron đa tầng"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:5df37c66-->
| Phép toán xuôi | Tensor lưu tạm | Gradient ngược theo tham số | Gradient ngược theo đầu vào | Chi phí FLOP / bộ nhớ |

<!--en:80ccfd86-->
| **Tuyến tính $\mathbf{A} = \mathbf{X}\mathbf{W}$** | $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W} \in \mathbb{R}^{d \times h}$ | $\frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top\mathbf{G}$ | $\frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\mathbf{W}^\top$ | $2 \times n d h$ phép nhân–cộng ngược |

<!--en:04c254f1-->
| **Hệ số điều chỉnh phát rộng $\mathbf{Z} = \mathbf{A} + \mathbf{b}$** | Không cần | $\frac{\partial J}{\partial \mathbf{b}} = \mathbf{G}^\top\mathbf{1}_n$ (tổng theo hàng) | $\frac{\partial J}{\partial \mathbf{A}} = \mathbf{G}$ | Tổng $O(nh)$; không tốn bộ nhớ lưu tạm |

<!--en:6abceaea-->
| **Kích hoạt $\mathbf{H} = \phi(\mathbf{Z})$** | $\mathbf{Z}$ (hoặc $\mathbf{H}$ với ReLU) | Không có | $\frac{\partial J}{\partial \mathbf{Z}} = \mathbf{G} \odot \phi'(\mathbf{Z})$ | Từng phần tử $O(nh)$; chết nếu $\phi' = 0$ |

<!--en:05c831e6-->
| **Suy giảm trọng số $s = \frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$** | $\mathbf{W}$ | Cộng thêm $+\lambda\mathbf{W}$ vào $\frac{\partial J}{\partial \mathbf{W}}$ | — | Điểm rẽ nhánh trên DAG cộng dồn gradient |

<!--en:382af61b-->
| **Quét trọn MLP gồm $K$ tầng** | $\mathbf{X}, \mathbf{H}^{(1 \dots K-1)}, \hat{\mathbf{Y}}$ | Mọi $\mathbf{W}^{(k)}, \mathbf{b}^{(k)}$ chỉ trong 1 lượt ngược | Lan truyền $\mathbf{G}\mathbf{W}^{(k)\top} \odot \phi'$ | $\sim 2\times$ FLOP lượt xuôi; $O(nKh)$ RAM |
