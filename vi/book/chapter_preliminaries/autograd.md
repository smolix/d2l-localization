<!--en:321a9f76-->
# Vi phân tự động

<!--en:c6fa9d57-->
Trong :numref:`sec_calculus`, việc tính tay gradient $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r}) = (2, 4)$ cho mô hình đường thẳng hai tham số rất đơn giản, nhưng nếu phải làm điều đó qua hàng chục tầng mạng với hàng tỷ tham số thì hoàn toàn vô vọng. Các framework học sâu hiện đại tự động hóa công việc này thông qua *vi phân tự động* (*autograd*): trong lúc chương trình tính giá trị mất mát vô hướng, framework ghi vết các phép toán sơ cấp thành một *đồ thị tính toán* rồi duyệt ngược đồ thị đó (*lan truyền ngược*) để áp dụng quy tắc dây chuyền một cách cơ học. Đáng kinh ngạc thay, dù mô hình chỉ có hai tham số hay một tỷ tham số, một lượt quét ngược duy nhất cũng tính ra gradient chính xác theo *tất cả* các tham số với chi phí chỉ gấp một hằng số nhỏ so với lượt truyền xuôi.

<!--en:cf8ffdd8-->
## Tính toán gradient

<!--en:9a7f0043-->
### Lượt truyền xuôi

<!--en:e1a73137-->
Trước hết ta thiết lập lại mô hình đường thẳng $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ tại $\mathbf{w} = (1, 0)$ từ :numref:`sec_calculus` bằng tensor của framework và chỉ viết duy nhất lượt truyền xuôi:

<!--en:24a843c5-->
Vì việc ghi nhận phép toán và lưu giữ các giá trị kích hoạt trung gian tiêu tốn bộ nhớ, framework chỉ theo dõi những phép toán phụ thuộc vào các tham số được đánh dấu tường minh là cần tính gradient.

<!--en:85210098-->
Lời gọi `w.attach_grad()` đánh dấu `w` cần theo dõi gradient và cấp phát vùng đệm gradient `w.grad` của nó (khởi tạo bằng các số không):

<!--en:4291d98a-->
Lời gọi `w.requires_grad_(True)` đánh dấu tại chỗ trên `w` để PyTorch theo dõi mọi phép toán liên quan tới `w` và lưu gradient thu được vào `w.grad`:

<!--en:c7aea1f1-->
Bọc `w` trong `tf.Variable` đánh dấu nó là một tham số huấn luyện được để các băng ghi gradient tự động theo dõi:

<!--en:117f3d1f-->
Bây giờ ta tính `L = loss(w)` bên trong khối `with autograd.record():` để MXNet ghi lại chuỗi phép toán nối từ `w` tới `L`:

<!--en:5a5f91b6-->
Bây giờ ta tính `L = loss(w)`, và PyTorch tự động ghi lại chuỗi phép toán nối từ `w` tới `L`:

<!--en:9c74c5e4-->
Bây giờ ta tính `L = loss(w)` bên trong khối `with tf.GradientTape() as t:` để TensorFlow ghi lại các phép toán nối từ `w` tới `L` vào băng ghi `t`:

<!--en:26ef09db-->
JAX đi theo hướng tiếp cận hàm thuần khiết: các mảng không mang vùng đệm gradient khả biến nào, nên gọi `loss(w)` riêng lẻ chỉ chạy số học mảng thông thường và trả về `1.0`. Thay vào đó, `jax.grad(loss)` sẽ lần vết hàm `loss` khi ta lấy đạo hàm ngay bên dưới:

<!--en:5bee0d8c-->
Hãy để ý thuộc tính `grad_fn=<SumBackward0>` gắn trên `L`, ghi nhận phép toán cuối cùng trong đồ thị tính toán.

<!--en:1dbba45a-->
Vết thực thi được ghi lại tạo nên *đồ thị tính toán* ở :numref:`fig_autograd_graph`, tách hàm mất mát thành bốn phép toán nguyên thủy: $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$, $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$, $\mathbf{s} = \mathbf{r} \odot \mathbf{r}$ và $L = \sum_i s_i$.

<!--en:77e38cac-->
![Đồ thị tính toán của $L = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ tại $\mathbf{w} = (1, 0)$, gồm một nút cho $\mathbf{w}$ và cho từng giá trị được tính từ nó; hai hằng số $\mathbf{X}$ và $\mathbf{y}$ không vẽ ra, còn $\mathbf{r} \odot \mathbf{r}$ là phép bình phương theo từng phần tử. Mỗi nút hiển thị giá trị của nó (màu đen) và gradient của $L$ theo nút đó (màu đỏ). Lượt truyền xuôi (màu xanh dương) chạy từ trái sang phải; lượt truyền ngược (màu đỏ) xuất phát từ $1$ tại $L$ và áp dụng quy tắc đạo hàm cục bộ của từng phép toán theo chiều từ phải sang trái.](../img/autograd-comp-graph.svg)

<!--en:e2e02f72-->
### Lượt truyền ngược

<!--en:cab06b1c-->
Kích hoạt lượt truyền ngược sẽ lan truyền độ nhạy từ $\partial L/\partial L = 1$ ở đầu ra lùi về $\mathbf{w}$ thông qua quy tắc đạo hàm cục bộ tại mỗi nút,

<!--en:687852ac-->
tái tạo đúng kết quả $(2, 4)$:

<!--en:1da3ec35-->
`L.backward()` thực thi lượt truyền ngược và lưu gradient vào `w.grad`.

<!--en:d81950c1-->
`t.gradient(L, w)` tính gradient của `L` theo `w` từ băng ghi `t`.

<!--en:2e8dce24-->
`jax.grad(loss)(w)` đánh giá hàm gradient tại `w`.

<!--en:dfdf2445-->
Bởi các quy tắc truyền ngược cục bộ cần dùng lại những giá trị kích hoạt trung gian từ lượt truyền xuôi (chẳng hạn $\mathbf{r}$ và $\mathbf{X}$), quá trình huấn luyện tiêu tốn nhiều bộ nhớ hơn đáng kể so với suy luận (:numref:`fig_autograd_memory`).

<!--en:67689383-->
![Bộ nhớ trong một lượt truyền xuôi qua bốn tầng có đầu ra $\mathbf{h}_1, \ldots, \mathbf{h}_4$. (a) Khi theo dõi gradient, mọi đầu ra trung gian đều phải giữ lại vì lượt truyền ngược (màu đỏ) sẽ cần tới chúng. (b) Khi không theo dõi gradient – như trong lúc suy luận – mỗi đầu ra có thể giải phóng ngay sau khi tầng kế tiếp sử dụng xong.](../img/autograd-activation-memory.svg)

<!--en:5bafdc1d-->
### Lặp lại nhiều lượt truyền ngược

<!--en:2fe9e585-->
Chuyện gì sẽ xảy ra khi ta tính gradient lần thứ hai tại cùng vector tham số $\mathbf{w}$?

<!--en:3a89e956-->
Vì `jax.grad(loss)(w)` là hàm thuần khiết luôn trả về một mảng mới trong mỗi lần gọi và không lưu trạng thái nào trên `w`, việc gọi lặp lại luôn trả về `(2, 4)` không kèm tác dụng phụ; muốn cộng dồn gradient qua nhiều micro-batch, bạn chỉ cần cộng tường minh các mảng trả về.

<!--en:93959838-->
Theo mặc định, MXNet ghi đè `w.grad` trong mỗi lượt truyền ngược mới nên vẫn trả về `(2, 4)`.

<!--en:8515fec6-->
Trong PyTorch, `w.grad` trở thành `(4, 8)` bởi mặc định PyTorch *cộng dồn* mỗi gradient mới vào `w.grad` – cơ chế rất tiện lợi khi cần cộng tổng gradient qua nhiều micro-batch hoặc nhiều số hạng mất mát. Trong vòng lặp huấn luyện tiêu chuẩn, hãy luôn xóa sạch vùng đệm trước bước kế tiếp bằng `w.grad.zero_()`.

<!--en:1a4fd689-->
`t.gradient(L, w)` trả về một tensor mới mà không lưu trạng thái trên `w`, nên tiếp tục cho kết quả `(2, 4)`; để tích lũy gradient qua nhiều micro-batch, hãy cộng tường minh các tensor trả về.

<!--en:ea810815-->
### Hàm nhận giá trị vector

<!--en:685fbefd-->
Khi một phép toán tạo ra vector gồm $m$ đầu ra $\mathbf{u} \in \mathbb{R}^m$ từ $n$ đầu vào $\mathbf{x} \in \mathbb{R}^n$ với ma trận Jacobi cỡ $m \times n$ là $\mathbf{J}$, một lượt truyền ngược khởi mầm bằng vector trọng số $\mathbf{v} \in \mathbb{R}^m$ sẽ tính *tích vector–Jacobi* chuyển vị $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{x}}(\mathbf{v}^\top \mathbf{u})$ mà không cần dựng tường minh ma trận $\mathbf{J}$. Truyền $\mathbf{v} = \mathbf{1}$ vào vector sai số bình phương theo từng mẫu $(r_1^2, r_2^2, r_3^2)$ sẽ lấy đạo hàm cho tổng của chúng:

<!--en:012c6d66-->
`losses.backward(v)` nhận đối số $\mathbf{v}$ (mặc định bằng $\mathbf{1}$ nếu bỏ trống).

<!--en:6202f257-->
Gọi `backward()` trên một tensor không vô hướng đòi hỏi phải truyền tường minh $\mathbf{v}$ qua `gradient=torch.ones(3)` (tương đương với `losses.sum().backward()`).

<!--en:c8b5621d-->
`t.gradient` nhận $\mathbf{v}$ thông qua tham số `output_gradients` (mặc định bằng $\mathbf{1}$ nếu bỏ trống).

<!--en:56f63dc5-->
`jax.vjp(losses, w)` trả về giá trị truyền xuôi kèm một hàm ánh xạ $\mathbf{v}$ sang bộ $(\mathbf{J}^\top\mathbf{v},)$.

<!--en:f5d36c16-->
## Kiểm soát đồ thị tính toán

<!--en:5054076c-->
### Tách rời giá trị khỏi đồ thị

<!--en:a12480a2-->
*Tách rời* (detaching) một tensor sẽ tạo ra một góc nhìn hoặc bản sao mang cùng giá trị số nhưng cắt đứt liên kết với các nút tổ tiên trong đồ thị tính toán, khiến lan truyền ngược xem nó như một hằng số. Xét $u = x^2$ và $z = u x$ trên $\mathbf{x} = (0, 1, 2, 3)$ (:numref:`fig_autograd_detach`): khi giữ $u$ gắn với đồ thị, gradient chảy qua cả hai nhánh cho $\partial z/\partial x = 3x^2$; khi tách $u$ thành $c$, việc lấy đạo hàm $z = c x$ coi $c$ là hằng số nên trả về $\partial z/\partial x = c = x^2$ (thao tác thiết yếu bất cứ khi nào mạng tự tính mục tiêu bootstrap của chính nó, chẳng hạn trong học Q sâu ở :numref:`sec_dqn`).

<!--en:1fe60a00-->
![Tích $z = ux$ với $u = x^2$ khi (a) gắn liền và (b) tách rời. Mũi tên xanh dương là các phép toán của lượt truyền xuôi; mũi tên đỏ biểu diễn lượt truyền ngược kèm nhãn đạo hàm cục bộ mà nó nhân vào. Tách rời $u$ tạo ra hằng số $c$ có cùng giá trị nhưng không còn nối với $x$.](../img/autograd-detach.svg)

<!--en:d370327f-->
`u.detach()` trả về một tensor dùng chung dữ liệu số với `u` nhưng đã xóa bỏ lịch sử tính toán.

<!--en:eded9e78-->
`tf.stop_gradient(u)` truyền giá trị `u` đi xuôi bình thường nhưng chặn dòng gradient truyền ngược.

<!--en:6537b7d4-->
`jax.lax.stop_gradient(u)` chặn dòng gradient bên trong một hàm đang được lấy đạo hàm.

<!--en:7d9d00fd-->
Ngược lại, nếu ta tính trực tiếp `z = u * x` mà không tách `u`, lan truyền ngược sẽ đi qua cả hai nhân tử của $z = x^3$ và trả về $\partial z / \partial x = 3x^2 = (0, 3, 12, 27)$:

<!--en:0b77f7b8-->
### Tắt theo dõi gradient

<!--en:44c4d108-->
Trong quá trình kiểm định, suy luận hoặc cập nhật tham số $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$, ta tắt chế độ theo dõi gradient để các phép toán ấy không bị ghi chèn vào đồ thị mất mát:

<!--en:c6ef6e53-->
Mã nằm ngoài `autograd.record()` chạy mà không bị ghi vết; `w[:] = ...` cập nhật `w` tại chỗ đồng thời giữ nguyên vùng đệm `w.grad`.

<!--en:3e99d3fa-->
`with torch.no_grad():` tắt theo dõi gradient (bắt buộc khi sửa giá trị tại chỗ trên một tensor lá có `requires_grad=True`).

<!--en:8f5847ed-->
Mã nằm ngoài `tf.GradientTape` chạy mà không bị ghi vết; `w.assign_sub(...)` cập nhật `w` tại chỗ.

<!--en:fd254edc-->
Bên ngoài `jax.grad`, các phép tính số học trên mảng chạy bình thường không bị lần vết.

<!--en:9fa8f97b-->
Giống hệt kết quả trong :numref:`sec_calculus`, một bước cập nhật với $\eta = 0.1$ dịch chuyển $\mathbf{w}$ từ $(1, 0)$ tới $(0.8, -0.4)$ và kéo hàm mất mát giảm từ $1$ xuống $0.4$.

<!--en:cde7bea8-->
## Lấy đạo hàm trên chương trình

<!--en:08cc83c2-->
### Luồng điều khiển

<!--en:6a4c84b4-->
Vì autograd ghi lại chuỗi các phép toán sơ cấp *thực sự được thực thi* trên một đầu vào cụ thể, nó lấy đạo hàm trực tiếp xuyên qua cả các hàm Python chứa vòng lặp `while` và nhánh `if`/`else` phụ thuộc dữ liệu:

<!--en:874ee0de-->
Với mọi số vô hướng khác không $a$ (tại $a = 0$ vòng lặp `while` sẽ chạy vô tận), `f(a)` thực hiện một số lượng cố định các phép nhân đôi với $2$ (và có thể nhân thêm $100$), nên `f(a) = k * a` là hàm tuyến tính từng khúc với hệ số góc cục bộ $k = f(a)/a$ (:numref:`fig_autograd_dynamic`). Cụ thể, $a = 0.3$ nhân đôi $12$ lần để đạt $0.3 \times 2^{12} = 1228.8 \ge 1000$ và rẽ vào nhánh dương ($k = 2^{12} = 4096$), trong khi $a = -0.75$ nhân đôi $11$ lần tới $-1536$ và rẽ vào nhánh `else` ($k = 100 \times 2^{11} = 204{,}800$). Autograd khôi phục chính xác cả hai hệ số góc đó:

<!--en:a609f90f-->
![Hai đồ thị do hàm `f` ghi lại ứng với hai đầu vào. Với $a = 0.3$, `f` nhân đôi $a$ đúng $12$ lần và chạy nhánh thứ nhất; với $a = -0.75$, nó nhân đôi $a$ đúng $11$ lần và chạy nhánh thứ hai. Mỗi đồ thị đều tuyến tính theo $a$ với hệ số góc riêng.](../img/autograd-dynamic.svg)

<!--en:d983e5f5-->
Hãy luôn nhớ rằng autograd lấy đạo hàm của *vết thực thi đã chạy* chứ không phải của hàm toán học trừu tượng: ngay tại điểm ngưỡng nơi số vòng lặp nhảy bậc, $f(a)$ gián đoạn nhưng autograd vẫn trả về hệ số góc của nhánh nào vừa được thực thi.

<!--en:8dcc7309-->
## Chế độ thuận và chế độ ngược

<!--en:ec4a3859-->
Đối với một ánh xạ $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^m$ có ma trận Jacobi cỡ $m \times n$ là $\mathbf{J}$, quy tắc dây chuyền có thể được duyệt theo một trong hai chiều (:numref:`fig_autograd_fwd_rev`; xem thêm :citet:`Wengert.1964,Linnainmaa.1970` và :numref:`sec_mdl-matrix-calculus-autodiff`):

<!--en:2a33f32d-->
* **Chế độ ngược (tích vector–Jacobi, VJP):** Một lượt quét ngược khởi mầm bằng $\mathbf{v} \in \mathbb{R}^m$ ở đầu ra sẽ tính $\mathbf{J}^\top \mathbf{v}$; khởi mầm bằng vector cơ sở chuẩn tắc $j^\textrm{th}$ là $\mathbf{v} = \mathbf{e}_j$ sẽ trích ra hàng thứ $j$ của $\mathbf{J}$ (tốn $m$ lượt quét cho toàn bộ ma trận Jacobi).

<!--en:66ded8ad-->
* **Chế độ thuận (tích Jacobi–vector, JVP):** Một lượt quét thuận khởi mầm bằng vector tiếp tuyến $\mathbf{d} \in \mathbb{R}^n$ ở đầu vào sẽ lan truyền đạo hàm đi xuôi song hành cùng giá trị hàm để tính $\mathbf{J}\mathbf{d}$; khởi mầm bằng $\mathbf{d} = \mathbf{e}_i$ sẽ trích ra cột thứ $i$ của $\mathbf{J}$ (tốn $n$ lượt quét cho toàn bộ ma trận Jacobi, với chi phí bộ nhớ chỉ gấp hằng số $2\times$).

<!--en:ffb242db-->
![Hai cách lấp đầy ma trận Jacobi $\mathbf{J}$ cỡ $m \times n$ của một hàm có $n$ đầu vào và $m$ đầu ra: (a) chế độ thuận, tổng cộng $n$ lượt quét; (b) chế độ ngược, tổng cộng $m$ lượt quét.](../img/autograd-fwd-vs-rev.svg)

<!--en:0a96d980-->
MXNet chỉ lập trình vi phân tự động chế độ ngược.

<!--en:2511c0e9-->
PyTorch cung cấp `torch.func.vjp`, `torch.func.jvp`, `torch.func.jacrev` và `torch.func.jacfwd`.

<!--en:34a5499e-->
TensorFlow cung cấp `GradientTape.jacobian` (chế độ ngược) và `tf.autodiff.ForwardAccumulator` (chế độ thuận).

<!--en:911ee726-->
JAX cung cấp `jax.vjp`, `jax.jvp`, `jax.jacrev` và `jax.jacfwd`.

<!--en:1621c5cb-->
Một hàm mất mát vô hướng chỉ có $m = 1$ đầu ra nhưng có tới $n$ tham số, nên ma trận Jacobi của nó là một hàng đơn lẻ $\nabla_{\mathbf{w}} L^\top$. Chế độ ngược (*lan truyền ngược*) tính trọn cả $n$ thành phần của gradient chỉ trong *một lượt quét*, trong khi chế độ thuận phải cần tới $n$ lượt quét – điều này giải thích vì sao chế độ ngược là chuẩn mực phổ quát để huấn luyện mạng học sâu.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:5af680dd-->
Vi phân tự động ghi vết các phép toán sơ cấp của lượt truyền xuôi thành đồ thị tính toán rồi áp dụng ngược các quy tắc đạo hàm cục bộ để tính gradient chính xác, khôi phục $\nabla_{\mathbf{w}} L = (2, 4)$ trên mô hình đường thẳng của ta mà không cần viết tay dòng mã đạo hàm nào. Tách rời một giá trị trung gian sẽ cắt đứt lịch sử của nó để lan truyền ngược coi nó là hằng số, trong khi tắt theo dõi gradient giữ cho các bước cập nhật tham số và lượt tính suy luận nằm ngoài đồ thị đồng thời tránh phải lưu đệm các kích hoạt truyền xuôi. Nhờ đồ thị chỉ ghi lại những phép toán thực sự chạy trên đầu vào đã cho, autograd lấy đạo hàm trơn tru xuyên qua các vòng lặp và câu lệnh điều kiện Python. Cuối cùng, mỗi lượt quét chế độ thuận tính một tích Jacobi–vector $\mathbf{J}\mathbf{d}$ (mỗi vector cơ sở cho một cột), còn mỗi lượt quét chế độ ngược tính một tích vector–Jacobi $\mathbf{J}^\top\mathbf{v}$ (mỗi vector cơ sở cho một hàng), nên đối với hàm mất mát vô hướng ($m = 1$) chỉ cần duy nhất một lượt quét ngược để thu trọn vector gradient gồm $n$ tham số.

<!--en:2294243a-->
## Bài tập

<!--en:46543801-->
1. [code] **Các biến trung gian bị tách rời.** Đặt `u = x * x` và `c = u.detach()`, rồi xét ba biểu thức `z = c * c`, `z = u * c` và `z = u * u`. Ứng với từng biểu thức `z`, hãy tính mới `u`, `c` và `z` bên trong phạm vi `autograd.record()` rồi gọi `z.backward()`. Trước khi chạy mã, hãy dự đoán kết quả của từng lời gọi bao gồm cả giá trị `x.grad` thu được. Hãy chạy mã kiểm tra dự đoán và giải thích tỷ số giữa hai gradient ứng với `z = u * c` và `z = u * u`.

<!--en:5ee70aef-->
2. [code] **Cập nhật tham số thủ công.** Hãy thực hiện bước cập nhật gradient của mục này bằng phép gán `w = w - 0.1 * w.grad` thay vì `w[:] = w - 0.1 * w.grad`, rồi kiểm tra `w.grad`. Hãy giải thích thao tác gắn lại tên biến đó đã tác động thế nào tới vùng đệm do `attach_grad` cấp phát, dự đoán chuyện gì xảy ra khi chạy tiếp lượt truyền xuôi thứ hai có ghi vết theo sau là `backward`, rồi kiểm tra bằng mã.

<!--en:ba97f06b-->
1. [code] **Các biến trung gian bị tách rời.** Đặt `u = x * x` và `c = u.detach()`, rồi xét ba biểu thức `z = c * c`, `z = u * c` và `z = u * u`. Ứng với từng biểu thức `z`, hãy tính lại `u` và `c`, đặt lại `x.grad` về không rồi gọi `backward` trên tổng các phần tử của `z`. Trước khi chạy mã, hãy dự đoán kết quả của từng lời gọi bao gồm cả `x.grad` thu được. Hãy kiểm tra dự đoán và giải thích tỷ số giữa hai gradient ứng với `z = u * c` và `z = u * u`.

<!--en:70f8818c-->
2. [code] **Cập nhật tham số thủ công.** Hãy thực hiện bước cập nhật gradient của mục này dưới dạng `w = w - 0.1 * w.grad` ở bên ngoài `torch.no_grad()`, rồi kiểm tra `w.requires_grad`, `w.grad_fn`, `w.is_leaf` và `w.grad`. Hãy giải thích bước cập nhật này đã làm gì với đồ thị tính toán, dự đoán giá trị còn lại trong `w.grad` sau lượt truyền xuôi và truyền ngược thứ hai, rồi chạy mã kiểm chứng.

<!--en:145bfcd7-->
1. [code] **Các biến trung gian bị tách rời.** Đặt `u = x * x` và `c = tf.stop_gradient(u)` bên trong một băng ghi bền vững `tf.GradientTape` ký hiệu là `t`. Trước khi chạy mã, hãy dự đoán kết quả `t.gradient(z, x)` cho từng trường hợp `z = c * c`, `z = u * c` và `z = u * u` (đều được tính bên trong `t`). Hãy kiểm tra dự đoán và giải thích tỷ số giữa hai kết quả của `z = u * c` và `z = u * u`.

<!--en:93468bd7-->
2. [code] **Cập nhật tham số thủ công.** Hãy thực hiện bước cập nhật gradient của mục này dưới dạng `w = w - 0.1 * g` (với `g` là gradient do băng ghi trả về) thay vì dùng `assign_sub`, rồi kiểm tra `type(w)`. Hãy dự đoán `gradient` trả về gì ở lượt truyền xuôi thứ hai dưới một băng ghi mới, chạy mã kiểm tra và giải thích vì sao vòng lặp huấn luyện phải cập nhật biến bằng `assign_sub`.

<!--en:d8691d1d-->
1. [code] **Các biến trung gian bị tách rời.** Hãy viết ba hàm theo `x` cùng tính `u = x * x` và `c = jax.lax.stop_gradient(u)` rồi lần lượt trả về `c * c`, `u * c` và `u * u`. Trước khi chạy mã, hãy dự đoán gradient theo `x` của tổng các phần tử ở từng kết quả. Hãy dùng `jax.grad` kiểm tra dự đoán và giải thích tỷ số giữa hai kết quả của `u * c` và `u * u`.

<!--en:8f79c6d8-->
2. [code] **Cập nhật tham số thủ công.** Đặt `w = jnp.arange(4.0)` và `g = lambda x: (w * x).sum()` (hàm đọc `w` từ phạm vi bao ngoài). Hãy dự đoán `jax.grad(g)(x)`, chạy mã kiểm tra và cho biết `jax.grad` đang lấy đạo hàm theo mảng nào. Sau đó hãy viết lại `g` sao cho `jax.grad` trả về gradient của `(w * x).sum()` theo `w`, dùng nó cập nhật `w` một bước với tốc độ học 0.1 và giải thích điều này đòi hỏi vòng lặp huấn luyện JAX phải truyền tham số vào hàm mất mát như thế nào.

<!--en:48f06460-->
3. [code] **Từ đầu vào vô hướng sang đầu vào vector.** Hãy thay đầu vào vô hướng `a` của hàm `f` định nghĩa tại :numref:`subsec_autograd_control_flow` bằng một vector ngẫu nhiên độ dài 5, rồi lấy đạo hàm tổng các phần tử của `fa = f(a)` theo `a`.
    1. Hãy biểu diễn `f(a)` theo `a`, viết ma trận Jacobi của `f` tại `a` cùng gradient của tổng các phần tử của `fa`.
    1. Hãy tính gradient này bằng vi phân tự động và kiểm tra xem nó có còn bằng `fa / a` theo từng phần tử nữa hay không.
    1. Hãy mô tả tập hợp các đầu vào `a` mà tại đó hàm `f` nhảy bậc gián đoạn. Phần nào của tập hợp này không có tương ứng ở trường hợp đầu vào vô hướng?

<!--en:8a45abd7-->
1. [code] **Chương trình so với hàm toán học.** Vi phân tự động lấy đạo hàm chuỗi phép toán mà chương trình thực thi chứ không lấy đạo hàm hàm số trừu tượng mà chương trình tính ra.
    1. Hai hàm số $|x|$ và $\sqrt{x^2}$ bằng nhau tại mọi nơi. Hãy tính đạo hàm của từng hàm tại $x = 0$ bằng vi phân tự động thông qua hàm giá trị tuyệt đối và hàm căn bậc hai của framework. Hãy giải thích cả hai kết quả dựa vào đạo hàm cục bộ của các phép toán thành phần. Về mặt toán học, không hàm nào khả vi tại $0$; trong hai kết quả trả về đó, kết quả nào gây hại nhiều hơn cho quá trình huấn luyện, và vì sao?
    1. Hãy viết một chương trình trả về đúng $x^2$ với mọi đầu vào $x$ nhưng lại có đạo hàm tự động tại $x = 0$ bằng $1$ thay vì bằng $0$. Hãy giải thích vì sao vi phân tự động không thể phát hiện ra sự khác biệt này.

<!--en:7827b2eb-->
1. **Chi phí tính đạo hàm bậc hai.** ● Lập luận đếm số lượt quét tại :numref:`subsec_autograd_fwd_rev` chỉ ra rằng chi phí tính gradient của một hàm mất mát vô hướng theo $n$ tham số là một lượt quét ngược. Hãy dùng cùng lập luận đó để ước lượng (tính theo đơn vị số lần đánh giá hàm) chi phí tính toàn bộ ma trận Hesse (ma trận đạo hàm bậc hai cỡ $n \times n$) và chi phí tính một tích Hesse–vector đơn lẻ. Hãy giải thích sự chênh lệch giữa hai mức chi phí này.

<!--en:a0062c88-->
[Thảo luận](https://d2l.discourse.group/t/34)

<!--en:c6310535-->
[Thảo luận](https://d2l.discourse.group/t/35)

<!--en:aace7e50-->
[Thảo luận](https://d2l.discourse.group/t/200)

<!--en:e6d9297e-->
[Thảo luận](https://d2l.discourse.group/t/17970)

<!--en:882c7fed-->
Vi phân tự động: đồ thị tính toán, AD chế độ ngược và chương trình động<br>**chế độ thuận và ngược · đồ thị tính toán · tích VJP · tách đồ thị và kiểm soát bộ nhớ · luồng điều khiển động**

<!--en:e9d67459-->
::: {.slide title="Ba cách lấy đạo hàm mã nguồn: vì sao học sâu cần autograd"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:402fd5d8-->
- **Đại số ký hiệu:** Biểu thức phình to theo hàm mũ; thất bại trước vòng lặp và câu lệnh rẽ nhánh Python.

<!--en:33486ca2-->
- **Sai phân hữu hạn số:** Tốn $O(n)$ lượt tính truyền xuôi ($10^9$ lượt mỗi bước) và đánh mất một nửa độ chính xác `float32` do triệt tiêu chữ số khi trừ.

<!--en:4a5e8037-->
- **Autograd chế độ ngược:** Áp dụng các quy tắc VJP cục bộ chính xác dọc theo vết thực thi để tính $\nabla_{\mathbf{w}} L \in \mathbb{R}^n$ chỉ trong **một lượt quét ngược**.

<!--en:0932e548-->
::: {.slide title="AD chế độ thuận so với chế độ ngược: sự bất đối xứng n ≫ m"}

<!--en:3141b480-->
[Ma trận Jacobi và các lượt quét]{.kicker}

<!--en:78720556-->
Với ánh xạ $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ có ma trận Jacobi cỡ $m \times n$ là $\mathbf{J}$ ($J_{ji} = \partial f_j / \partial x_i$):

<!--en:b0152040-->
- **Chế độ thuận (JVP, $\mathbf{d} \mapsto \mathbf{J}\mathbf{d}$):** Khởi mầm vector tiếp tuyến đầu vào $\dot{\mathbf{x}} = \mathbf{e}_i$ rồi lan truyền xuôi, tính được **một cột của $\mathbf{J}$** trong mỗi lượt quét (tổng $n$ lượt quét).

<!--en:5769e42a-->
- **Chế độ ngược (VJP, $\mathbf{v} \mapsto \mathbf{J}^\top \mathbf{v}$):** Khởi mầm biến liên hợp đầu ra $\bar{\mathbf{y}} = \mathbf{e}_j$ rồi lan truyền ngược, tính được **một hàng của $\mathbf{J}$** trong mỗi lượt quét (tổng $m$ lượt quét).

<!--en:2d5d550d-->
- **Vì sao lan truyền ngược mở rộng được lên quy mô lớn:** Hàm mất mát vô hướng có $m = 1 \ll n$, nên chế độ ngược tính trọn cả $n$ thành phần của $\nabla_{\mathbf{w}} L$ chỉ trong **một lượt truyền ngược**.

<!--en:99ec0250-->
::: {.slide title="Định nghĩa lượt truyền xuôi: từ công thức mất mát sang mã lệnh"}

<!--en:43bf2c56-->
[Vết truyền xuôi]{.kicker}

<!--en:f01bea4b-->
- Trong các framework học sâu, ta **chỉ viết lượt truyền xuôi**; không bao giờ có công thức đạo hàm viết tay nào xuất hiện trong mã mô hình.

<!--en:7363c44c-->
- **Ví dụ xuyên suốt (§{sec_calculus}):** Mô hình tuyến tính $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ với ma trận thiết kế $\mathbf{X} \in \mathbb{R}^{3 \times 2}$ và nhãn đích $\mathbf{y} = [1, 1, 0]^\top$, đánh giá tại $\mathbf{w} = [1, 0]^\top$.

<!--en:8b4f3a81-->
- Mỗi toán tử nguyên thủy trong `loss(w)` (nhân ma trận–vector, trừ, bình phương từng phần tử và lấy tổng) đều mang sẵn quy tắc VJP truyền ngược cục bộ của riêng mình.

<!--en:87558343-->
::: {.slide title="Đăng ký theo dõi gradient và ghi lại vết truyền xuôi" except="jax"}

<!--en:f39e2496-->
[Xây dựng đồ thị]{.kicker}

<!--en:41f766b6-->
- **Đăng ký tường minh giúp tiết kiệm VRAM:** Framework chỉ ghi các nút DAG cho những tham số được đánh dấu tường minh là cần theo dõi gradient.

<!--en:ef715e25-->
::: {.slide title="Lấy đạo hàm dạng hàm với jax.grad: hàm thuần khiết, không trạng thái khả biến" only="jax"}

<!--en:f39e2496-2-->
[Xây dựng đồ thị]{.kicker}

<!--en:d8b1a04f-->
- **Phép biến đổi hàm thuần khiết:** Mảng JAX không mang trạng thái `.grad`; `jax.grad(loss)` biến đổi `loss(w)` thành một hàm thuần khiết trả về $\nabla_{\mathbf{w}} L(\mathbf{w}) = [2, 4]^\top$.

<!--en:953fe067-->
::: {.slide title="Bên trong đồ thị tính toán: giá trị truyền xuôi và biến liên hợp truyền ngược"}

<!--en:71b62cf0-->
[Cơ chế vận hành của lan truyền ngược]{.kicker}

<!--en:905933a9-->
- **Lượt truyền xuôi (xanh dương, trái $\to$ phải):** Tính và lưu tạm các kích hoạt trung gian tại $\mathbf{w} = (1, 0)$:
  - $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} = (1,1,1)$, suy ra $\to$ phần dư $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y} = (0,0,1)$
  - $\mathbf{s} = \mathbf{r}^{\odot 2} = (0,0,1)$, suy ra $\to$ mất mát $L = \sum_i s_i = 1$

<!--en:dcc5557b-->
- **Lượt truyền ngược (đỏ, phải $\to$ trái):** Khởi mầm $\bar{L} = 1$ và áp dụng quy tắc VJP cục bộ tại từng nút:
  - $\bar{L}=1$ $\to$ $\bar{\mathbf{s}}=(1,1,1)$ $\to$ $\bar{\mathbf{r}} = 2\mathbf{r} \odot \bar{\mathbf{s}} = (0,0,2)$
  - $\bar{\hat{\mathbf{y}}} = \bar{\mathbf{r}} = (0,0,2)$ $\to$ $\bar{\mathbf{w}} = \mathbf{X}^\top \bar{\hat{\mathbf{y}}} = (2,4)$

<!--en:93808dc4-->
::: {.slide title="Thực thi lượt truyền ngược và kiểm chứng với gradient giải tích"}

<!--en:fe05ce94-->
[Lượt truyền ngược]{.kicker}

<!--en:a5b82d6f-->
- Kích hoạt lượt truyền ngược sẽ duyệt đồ thị theo thứ tự topo ngược và khôi phục chính xác gradient giải tích $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r}) = [2, 4]^\top$.

<!--en:e67a5f1a-->
- **Kiểm tra bằng tay tại $\mathbf{w} = [1, 0]^\top$:**
  - **Phần dư:** $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y} = [1, 1, 1]^\top - [1, 1, 0]^\top = [0, 0, 1]^\top$.
  - **VJP truyền ngược:** $\mathbf{X}^\top(2\mathbf{r}) = \begin{bmatrix} 1 & 1 & 1 \\ 0 & 1 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \\ 2 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \end{bmatrix}$.

<!--en:71a68ca1-->
::: {.slide title="Tích lũy gradient: vì sao PyTorch mặc định cộng dồn vào .grad" only="pytorch"}

<!--en:8dbd01f1-->
[Vùng đệm có trạng thái]{.kicker}

<!--en:7e78258e-->
- **Mặc định cộng dồn (`w.grad += g`):** Cho phép cộng tổng gradient qua nhiều micro-batch khi toàn bộ batch vượt quá bộ nhớ GPU.

<!--en:c723cd28-->
- **Lỗi kinh điển:** Quên gọi `w.grad.zero_()` trước bước kế tiếp khiến gradient mới cộng đè lên gradient cũ (`(2, 4) + (2, 4) = (4, 8)`).

<!--en:ecb7d932-->
::: {.slide title="Lượt truyền ngược thứ hai trả về gradient mới" only="tensorflow,mxnet"}

<!--en:7d59fdbd-->
[Gradient phi trạng thái]{.kicker}

<!--en:7d72253e-->
- **Không tự động cộng dồn:** Mỗi lượt truyền ngược chỉ trả về gradient của riêng hàm mất mát hiện tại, nên lượt gọi thứ hai vẫn cho $(2, 4)$ chứ không thành $(4, 8)$.

<!--en:32f3c2d5-->
- **Tích lũy qua các micro-batch** vì thế đồng nghĩa với việc bạn tự cộng tổng các gradient trả về.

<!--en:8431ea91-->
::: {.slide title="Tích lũy gradient so với gradient hàm thuần khiết trong JAX" only="jax"}

<!--en:7d59fdbd-2-->
[Gradient phi trạng thái]{.kicker}

<!--en:5375bb6c-->
- **Không lưu trạng thái gradient:** `jax.grad(loss)(w)` trả về một mảng mới trong mỗi lần gọi, nên không có vùng đệm nào cần xóa và không bao giờ có chuyện gradient cũ làm hỏng bước kế tiếp.

<!--en:ea5671d2-->
::: {.slide title="Truyền ngược cho đầu ra phi vô hướng: tích vector–Jacobi (VJP)"}

<!--en:a9ce307a-->
[Đầu ra vector]{.kicker}

<!--en:705dd6ac-->
- Lấy đạo hàm của $\mathbf{u}(\mathbf{w}) \in \mathbb{R}^m$ không bao giờ tạo ra ma trận Jacobi $m \times n$; một lượt truyền ngược khởi mầm bằng $\mathbf{v} \in \mathbb{R}^m$ sẽ tính $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{w}}(\mathbf{v}^\top \mathbf{u})$ (chọn $\mathbf{v} = \mathbf{1}$ sẽ lấy tổng gradient trên từng mẫu).

<!--en:ca293c24-->
::: {.slide title="Tách đồ thị con bằng detach và stop_gradient"}

<!--en:a5ae4216-->
[Phẫu thuật đồ thị]{.kicker}

<!--en:bbceca6c-->
- Xét $u = x^2$ và $z = u \cdot x = x^3$:
  - **Gắn liền (a):** Gradient chảy qua cả hai đường $\implies \frac{\partial z}{\partial x} = 2x^2 + x^2 = 3x^2$.
  - **Tách rời (b):** `c = u.detach()` (`stop_gradient(u)`) đóng băng $u$ thành hằng số $x^2 \implies \frac{\partial z}{\partial x}\big|_c = c = x^2$.

<!--en:2587f097-->
- **Ứng dụng trong học máy:** Mạng mục tiêu của DQN, nhánh mô hình thầy trong BYOL/SimSiam và bước cập nhật bộ phân biệt GAN.

<!--en:e4577fd5-->
::: {.slide title="Tách đồ thị trong mã lệnh: so sánh gradient gắn liền (3x²) và tách rời (x²)"}

<!--en:af80e978-->
[Thực hành tách đồ thị]{.kicker}

<!--en:45e0b126-->
- **Khi dùng `detach()` / `stop_gradient()` (`z = c * x`):**
  Tại $\mathbf{x} = [0, 1, 2, 3]^\top$, $c = \mathbf{x}^2 = [0, 1, 4, 9]^\top$ đóng vai trò hằng số, cho $\nabla_{\mathbf{x}} \sum_i z_i = \mathbf{x}^2 = [0, 1, 4, 9]^\top$:

<!--en:18959810-->
- **Khi không dùng `detach()` (`z = u * x`):**
  Cả hai đường đi từ $\mathbf{x}$ tới $\mathbf{z}$ đều truyền gradient, cho đạo hàm bậc ba đầy đủ $\nabla_{\mathbf{x}} \sum_i z_i = 3\mathbf{x}^2 = [0, 3, 12, 27]^\top$:

<!--en:ca039c3c-->
::: {.slide title="Bộ nhớ lưu kích hoạt và tắt theo dõi gradient"}

<!--en:7d907b49-->
[Bộ nhớ và suy luận]{.kicker}

<!--en:eeba108d-->
- **Huấn luyện phải lưu đệm $O(L)$ kích hoạt:** Các phép VJP truyền ngược cần kết quả trung gian của lượt xuôi ($\mathbf{r}$ để tính $2\mathbf{r}$, $\mathbf{X}$ để nhân $\mathbf{X}^\top$), ghim chặt kích hoạt của mọi tầng trong HBM cho tới khi lượt truyền ngược hoàn tất.

<!--en:506fd4e5-->
- **Suy luận khi tắt theo dõi:** Giải phóng vùng đệm từng tầng ngay lập tức (bộ nhớ theo độ sâu chỉ $O(1)$) và giữ cho các bước cập nhật SGD nằm ngoài băng ghi.

<!--en:978f2682-->
::: {.slide title="Luồng điều khiển động: lấy đạo hàm xuyên qua vòng lặp và nhánh rẽ Python"}

<!--en:90325ab6-->
[Chương trình khả vi]{.kicker}

<!--en:47ac8bfd-->
- **Lần vết định nghĩa khi chạy:** Mỗi lượt đánh giá truyền xuôi đều ghi lại chính xác chuỗi phép toán tensor nguyên thủy *thực sự đã chạy* trên đầu vào cụ thể đó.

<!--en:3d6dc927-->
- Xét hàm `f(a)`:
  1. Nhân đôi liên tiếp `b` bên trong vòng lặp `while` phụ thuộc dữ liệu cho tới khi $\|\mathbf{b}\|_2 \ge 1000$ (tổng cộng $k$ lần nhân đôi).
  2. Rẽ nhánh theo điều kiện `b.sum() > 0` để trả về `b` hoặc `100 * b`.

<!--en:a29efbab-->
- Với mọi đầu vào vô hướng $a \neq 0$, vết thực thi là một chuỗi phép nhân $f(a) = m \cdot 2^k \cdot a$ với $m \in \{1, 100\}$.

<!--en:43a07bc3-->
::: {.slide title="Mỗi vết thực thi tự dựng đồ thị riêng và khôi phục đúng hệ số góc"}

<!--en:5f712abd-->
[Vết thực thi so với hàm số]{.kicker}

<!--en:745298a1-->
- Vì $f(a) = k \cdot a$ tuyến tính từng khúc dọc theo mỗi đường thực thi, đạo hàm của nó bằng đúng hệ số góc $k = f(a) / a$:
  - $a = 0.3 > 0$: $12$ lần nhân đôi (nhánh `if`) $\implies k = 2^{12} = 4096$.
  - $a = -0.75 < 0$: $11$ lần nhân đôi (nhánh `else`) $\implies k = 100 \cdot 2^{11} = 204{,}800$.

<!--en:65b26457-->
- **Lưu ý:** Autograd lấy đạo hàm của *vết thực thi đã chạy* – tại các ngưỡng nhảy bậc nơi số vòng lặp thay đổi, nó trả về hệ số góc của nhánh vừa chạy.

<!--en:a215e57b-->
::: {.slide title="Kiểm tra khái niệm: bộ nhớ kích hoạt, detach và lỗi cộng dồn" only="pytorch"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:63b829c1-->
Hãy dự đoán hành vi và kết quả gradient trong từng tình huống sau:

<!--en:fc1ad2fb-->
1. **Quên xóa vùng đệm:** Bạn tính 3 micro-batch và gọi `L.backward()` trên từng micro-batch mà không gọi `w.grad.zero_()`. Khi ấy `w.grad` chứa giá trị gì?

<!--en:4d0ad23c-->
2. **Các nhánh bị tách rời:** Đặt `u = x * x` và `c = u.detach()` (hoặc `stop_gradient(u)`). Giá trị $\nabla_{\mathbf{x}} \sum_i z_i$ bằng bao nhiêu đối với (a) `z = u * u`, (b) `z = u * c` và (c) `z = c * c`?

<!--en:173df157-->
3. **Quét thuận so với quét ngược:** Một trình mô phỏng vật lý ánh xạ $n = 3$ tham số hình dáng cánh máy bay sang $m = 10^6$ giá trị áp suất trên lưới. Chế độ AD nào tính toàn bộ ma trận Jacobi cỡ $10^6 \times 3$ nhanh hơn, và chỉ cần bao nhiêu lượt quét?

<!--en:557b98b6-->
**Đáp án:**

<!--en:fac9efca-->
1. **Tổng gradient của cả 3 micro-batch** ($\sum_{b=1}^3 \nabla_{\mathbf{w}} L_b$). Đây là chủ đích nếu bạn muốn tích lũy gradient qua nhiều micro-batch; nhưng sẽ là lỗi nghiêm trọng nếu bạn đã cập nhật bộ tối ưu ngay sau micro-batch 1 và 2.

<!--en:1c7a1c21-->
2. (a) `z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**; (b) `z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$** (bằng một nửa của $4\mathbf{x}^3$ vì một nhân tử bị đóng băng); (c) `z = c * c` không còn đường dẫn hoạt động nào nối về `x` $\implies$ **$0$** (hoặc không có `grad_fn`).

<!--en:299ddd4c-->
3. **Chế độ thuận (JVP)** chỉ cần **$n = 3$ lượt quét** (mỗi cột một lượt), trong khi chế độ ngược phải cần tới $m = 10^6$ lượt quét (mỗi hàng một lượt).

<!--en:3f5bca23-->
::: {.slide title="Kiểm tra khái niệm: bộ nhớ kích hoạt, detach và lỗi cộng dồn" except="pytorch"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:63b829c1-2-->
Hãy dự đoán hành vi và kết quả gradient trong từng tình huống sau:

<!--en:8f5912e4-->
1. **Micro-batch:** Bạn chạy lượt truyền ngược liên tiếp trên 3 micro-batch. Kết quả gradient cuối cùng lưu giá trị gì, và làm thế nào để cộng dồn cả ba?

<!--en:4d0ad23c-2-->
2. **Các nhánh bị tách rời:** Đặt `u = x * x` và `c = u.detach()` (hoặc `stop_gradient(u)`). Giá trị $\nabla_{\mathbf{x}} \sum_i z_i$ bằng bao nhiêu đối với (a) `z = u * u`, (b) `z = u * c` và (c) `z = c * c`?

<!--en:173df157-2-->
3. **Quét thuận so với quét ngược:** Một trình mô phỏng vật lý ánh xạ $n = 3$ tham số hình dáng cánh máy bay sang $m = 10^6$ giá trị áp suất trên lưới. Chế độ AD nào tính toàn bộ ma trận Jacobi cỡ $10^6 \times 3$ nhanh hơn, và chỉ cần bao nhiêu lượt quét?

<!--en:557b98b6-2-->
**Đáp án:**

<!--en:b0a55fb5-->
1. **Chỉ giữ gradient của riêng micro-batch thứ ba** $\nabla_{\mathbf{w}} L_3$: không có gì tự động cộng vào kết quả trước đó, nên bạn phải tự cộng tổng ba gradient trả về.

<!--en:1c7a1c21-2-->
2. (a) `z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**; (b) `z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$** (bằng một nửa của $4\mathbf{x}^3$ vì một nhân tử bị đóng băng); (c) `z = c * c` không còn đường dẫn hoạt động nào nối về `x` $\implies$ **$0$** (hoặc không có `grad_fn`).

<!--en:299ddd4c-2-->
3. **Chế độ thuận (JVP)** chỉ cần **$n = 3$ lượt quét** (mỗi cột một lượt), trong khi chế độ ngược phải cần tới $m = 10^6$ lượt quét (mỗi hàng một lượt).

<!--en:50e899fb-->
::: {.slide title="Tóm tắt: các phép toán autograd, hiệu ứng bộ nhớ và ứng dụng học máy" only="pytorch"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:1d2b114b-->
| Thao tác / khái niệm | API | Hành vi đồ thị và bộ nhớ | Vai trò chính trong học sâu |

<!--en:5116f977-->
| **Đăng ký / ghi vết** | `w.requires_grad_(True)` | Lưu đệm kích hoạt lượt xuôi trong VRAM cho VJP truyền ngược | Huấn luyện mạng nơ-ron tiêu chuẩn (quét ngược $O(1)$) |

<!--en:10f45677-->
| **Quét ngược (VJP)** | `L.backward()` hoặc `u.backward(v)` | Giải phóng vùng đệm kích hoạt sau khi tính $\mathbf{J}^\top \mathbf{v}$ | Lan truyền ngược mất mát vô hướng ($m = 1$) hoặc vector thượng nguồn $\mathbf{v}$ |

<!--en:78a1bfc1-->
| **Xóa / tích lũy** | `w.grad.zero_()` (mặc định cộng `+=`) | Quyết định gradient mới cộng dồn vào hay thay thế gradient cũ | Tích lũy gradient qua micro-batch so với bước cập nhật mới |

<!--en:9e0f8049-->
| **Tách đồ thị con** | `u.detach()` | Góc nhìn hằng số không sao chép; cắt cạnh truyền ngược | Mạng mục tiêu RL, nhánh thầy BYOL/SimSiam, cập nhật GAN |

<!--en:666da2dd-->
| **Suy luận / tắt grad** | `with torch.no_grad():` | Bỏ qua dựng đồ thị và lưu đệm kích hoạt (giảm $3\text{--}10\times$ VRAM) | Vòng lặp kiểm định, suy luận sản xuất, cập nhật tham số |

<!--en:9c45af02-->
::: {.slide title="Tóm tắt: các phép toán autograd, hiệu ứng bộ nhớ và ứng dụng học máy" only="tensorflow"}

<!--en:c5a222f8-2-->
[Các ý chính]{.kicker}

<!--en:1d2b114b-2-->
| Thao tác / khái niệm | API | Hành vi đồ thị và bộ nhớ | Vai trò chính trong học sâu |

<!--en:dd331d1c-->
| **Đăng ký / ghi vết** | `tf.Variable` + `tf.GradientTape()` | Lưu đệm kích hoạt lượt xuôi trong VRAM cho VJP truyền ngược | Huấn luyện mạng nơ-ron tiêu chuẩn (quét ngược $O(1)$) |

<!--en:99837903-->
| **Quét ngược (VJP)** | `t.gradient(L, w)` hoặc `t.gradient(u, w, output_gradients=v)` | Giải phóng vùng đệm kích hoạt sau khi tính $\mathbf{J}^\top \mathbf{v}$ | Lan truyền ngược mất mát vô hướng ($m = 1$) hoặc vector thượng nguồn $\mathbf{v}$ |

<!--en:ddaaeaf3-->
| **Xóa / tích lũy** | Không cần: trả về tensor mới mỗi lần gọi | Quyết định gradient mới cộng dồn vào hay thay thế gradient cũ | Tích lũy gradient qua micro-batch so với bước cập nhật mới |

<!--en:e2ffcd7f-->
| **Tách đồ thị con** | `tf.stop_gradient(u)` | Góc nhìn hằng số không sao chép; cắt cạnh truyền ngược | Mạng mục tiêu RL, nhánh thầy BYOL/SimSiam, cập nhật GAN |

<!--en:523fca08-->
| **Suy luận / tắt grad** | Bên ngoài `GradientTape` | Bỏ qua dựng đồ thị và lưu đệm kích hoạt (giảm $3\text{--}10\times$ VRAM) | Vòng lặp kiểm định, suy luận sản xuất, cập nhật tham số |

<!--en:fc0d418a-->
::: {.slide title="Tóm tắt: các phép toán autograd, hiệu ứng bộ nhớ và ứng dụng học máy" only="jax"}

<!--en:c5a222f8-3-->
[Các ý chính]{.kicker}

<!--en:1d2b114b-3-->
| Thao tác / khái niệm | API | Hành vi đồ thị và bộ nhớ | Vai trò chính trong học sâu |

<!--en:ee184a57-->
| **Đăng ký / ghi vết** | `jax.grad(f)` | Lưu đệm kích hoạt lượt xuôi trong VRAM cho VJP truyền ngược | Huấn luyện mạng nơ-ron tiêu chuẩn (quét ngược $O(1)$) |

<!--en:295715f7-->
| **Quét ngược (VJP)** | `jax.grad(loss)(w)` hoặc `jax.vjp(f, w)` | Giải phóng vùng đệm kích hoạt sau khi tính $\mathbf{J}^\top \mathbf{v}$ | Lan truyền ngược mất mát vô hướng ($m = 1$) hoặc vector thượng nguồn $\mathbf{v}$ |

<!--en:06df609b-->
| **Xóa / tích lũy** | Không cần: trả về mảng mới mỗi lần gọi | Quyết định gradient mới cộng dồn vào hay thay thế gradient cũ | Tích lũy gradient qua micro-batch so với bước cập nhật mới |

<!--en:7ae527b9-->
| **Tách đồ thị con** | `jax.lax.stop_gradient(u)` | Góc nhìn hằng số không sao chép; cắt cạnh truyền ngược | Mạng mục tiêu RL, nhánh thầy BYOL/SimSiam, cập nhật GAN |

<!--en:cfb2ff22-->
| **Suy luận / tắt grad** | Bên ngoài `jax.grad` | Bỏ qua dựng đồ thị và lưu đệm kích hoạt (giảm $3\text{--}10\times$ VRAM) | Vòng lặp kiểm định, suy luận sản xuất, cập nhật tham số |

<!--en:0768ef12-->
::: {.slide title="Tóm tắt: các phép toán autograd, hiệu ứng bộ nhớ và ứng dụng học máy" only="mxnet"}

<!--en:c5a222f8-4-->
[Các ý chính]{.kicker}

<!--en:1d2b114b-4-->
| Thao tác / khái niệm | API | Hành vi đồ thị và bộ nhớ | Vai trò chính trong học sâu |

<!--en:4b2fa311-->
| **Đăng ký / ghi vết** | `w.attach_grad()` + `autograd.record()` | Lưu đệm kích hoạt lượt xuôi trong VRAM cho VJP truyền ngược | Huấn luyện mạng nơ-ron tiêu chuẩn (quét ngược $O(1)$) |

<!--en:10f45677-2-->
| **Quét ngược (VJP)** | `L.backward()` hoặc `u.backward(v)` | Giải phóng vùng đệm kích hoạt sau khi tính $\mathbf{J}^\top \mathbf{v}$ | Lan truyền ngược mất mát vô hướng ($m = 1$) hoặc vector thượng nguồn $\mathbf{v}$ |

<!--en:242c8227-->
| **Xóa / tích lũy** | Không cần: mặc định ghi đè `w.grad` | Quyết định gradient mới cộng dồn vào hay thay thế gradient cũ | Tích lũy gradient qua micro-batch so với bước cập nhật mới |

<!--en:9e0f8049-2-->
| **Tách đồ thị con** | `u.detach()` | Góc nhìn hằng số không sao chép; cắt cạnh truyền ngược | Mạng mục tiêu RL, nhánh thầy BYOL/SimSiam, cập nhật GAN |

<!--en:0bff2f9c-->
| **Suy luận / tắt grad** | Bên ngoài `autograd.record()` | Bỏ qua dựng đồ thị và lưu đệm kích hoạt (giảm $3\text{--}10\times$ VRAM) | Vòng lặp kiểm định, suy luận sản xuất, cập nhật tham số |
