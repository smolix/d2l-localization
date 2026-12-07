<!--en:cb1cc458-->
# Thao tác dữ liệu

<!--en:5632b2b2-->
Để làm được bất cứ việc gì trong học máy, ta cần một cách lưu trữ và thao tác dữ liệu hiệu quả trong bộ nhớ. Ta bắt đầu với các mảng $n$ chiều, vốn được gọi là *tensor* trong học sâu.

<!--en:b52a1394-->
Để thấy vì sao các cấu trúc chứa mảng chuyên dụng là không thể thiếu, hãy xét một *minibatch* đơn lẻ gồm $256$ bức ảnh đa cấp xám có độ phân giải $28 \times 28$ điểm ảnh, chứa $256 \times 28 \times 28 = 200{,}704$ con số. Các tệp ảnh lưu mỗi điểm ảnh dưới dạng một số nguyên trong $\{0, \ldots, 255\}$, và ta co giãn chúng về đoạn $[0, 1]$ bằng cách chia cho $255$. Trong Python thuần túy, ba vòng lặp lồng nhau sẽ phải thực thi $200{,}704$ phép chia vô hướng riêng rẽ trong trình thông dịch. Ngược lại, trong một thư viện tensor, chỉ một biểu thức duy nhất `images / 255` sẽ chuyển lời gọi xuống các nhân C++ hoặc CUDA đã biên dịch để chia song song toàn bộ $200{,}704$ con số trên CPU hoặc GPU. Xuyên suốt học sâu, ta luôn thao tác đồng loạt trên toàn bộ tensor thay vì duyệt qua từng phần tử vô hướng bằng vòng lặp Python.

<!--en:39c908fa-->
Trên tất cả các framework học sâu hiện đại, lớp tensor mô phỏng rất sát `ndarray` của NumPy :cite:`Harris.Millman.Walt.ea.2020`, nhưng có thêm hai bổ sung cốt lõi:

<!--en:123e4041-->
1. **Tăng tốc phần cứng:** tensor của các framework thực thi được trên GPU và các bộ tăng tốc AI chuyên dụng, trong khi NumPy chỉ chạy trên CPU.

<!--en:445a944f-->
2. **Vi phân tự động:** các framework theo dõi các phép tính trên tensor và tự động tính gradient thông qua lan truyền ngược (:numref:`sec_autograd`).

<!--en:83fa9602-->
Trong MXNet, lớp tensor là `ndarray`. Ta nhập mô-đun mảng tương thích NumPy của MXNet dưới tên `mnp` (giữ `np` cho NumPy tiêu chuẩn) cùng với `npx` (`numpy_extension`), rồi gọi `npx.set_np()` để kích hoạt ngữ nghĩa tensor tương thích NumPy.

<!--en:32babc1e-->
Trong PyTorch, lớp tensor là `torch.Tensor`. Ta nhập PyTorch (`torch`).

<!--en:c35bf960-->
Trong TensorFlow, lớp tensor là `tf.Tensor`. Ta nhập TensorFlow dưới bí danh quen thuộc `tf`.

<!--en:04efb4ec-->
Trong JAX, lớp tensor là `jax.Array`. Ta nhập `jax` cùng giao diện mảng tương thích NumPy của nó là `jax.numpy` dưới tên `jnp`.

<!--en:7c5d99a4-->
## Khởi tạo tensor

<!--en:f0c15e8f-->
### Kích thước

<!--en:0e43cefb-->
Một tensor sắp xếp các giá trị số dọc theo một hoặc nhiều *trục*. Một tensor có một trục là một *vector*, có hai trục là một *ma trận* và có $k > 2$ trục là một *tensor bậc* $k^\textrm{th}$ (số trục của nó được gọi là *bậc*, truy cập trong mã nguồn qua `ndim`). Minibatch ảnh đa cấp xám xuyên suốt ví dụ của ta là một tensor bậc $4^\textrm{th}$ có kích thước $(256, 1, 28, 28)$: trục $0$ đánh chỉ số bức ảnh trong batch, trục $1$ đánh chỉ số kênh màu ($1$ cho ảnh đa cấp xám, $3$ cho ảnh RGB), trục $2$ chỉ hàng điểm ảnh theo chiều dọc và trục $3$ chỉ cột điểm ảnh theo chiều ngang.

<!--en:c9c043b0-->
Gọi `arange(n)` sẽ tạo ra một vector 1D gồm các giá trị cách đều nhau từ $0$ (bao gồm) đến $n$ (không bao gồm). Theo mặc định, các tensor mới tạo nằm trong bộ nhớ chính để tính toán trên CPU; ở đây ta yêu cầu các giá trị dấu phẩy động 32-bit (`float32`):

<!--en:aad7421d-->
Trong TensorFlow, hàm này có tên là `tf.range`.

<!--en:06cf7339-->
Mỗi giá trị trong một tensor là một *phần tử*. Ta có thể truy vấn tổng số phần tử trong `x` (*cỡ* của nó):

<!--en:0f848b6d-->
Trong PyTorch, tổng số phần tử được trả về bởi `numel()`.

<!--en:81342bbc-->
Tiếp theo, ta kiểm tra bộ biểu diễn *kích thước* của tensor thông qua `x.shape`, nơi liệt kê độ dài dọc theo từng trục (ở đây là bộ 1 phần tử `(12,)` cho vector 12 phần tử của ta):

<!--en:406bcdec-->
:numref:`fig_ndarray_shapes` minh họa các tensor từ bậc $0$ đến bậc $3$. Một con số đơn lẻ (*số vô hướng*) là một tensor bậc $0^\textrm{th}$ có kích thước rỗng `()`. Đối với mọi tensor, tổng số phần tử bằng tích các độ dài trong bộ kích thước của nó ($256 \times 1 \times 28 \times 28 = 200{,}704$ đối với minibatch ảnh của ta).

<!--en:3c284b12-->
![Các tensor có không, một, hai và ba trục. Kích thước liệt kê độ dài của từng trục và tổng số phần tử bằng tích các độ dài đó: 1, 4, 12 và 24 phần tử.](../img/ndarray-rank-ladder.svg)

<!--en:3abedce3-->
### Kiểu dữ liệu

<!--en:38c45ac0-->
Mỗi tensor đều mang một *kiểu dữ liệu* (`dtype`) quy định cách biểu diễn nhị phân của từng phần tử. Các mô hình học sâu thực hiện phần lớn phép tính số học ở dạng dấu phẩy động 32-bit (`float32`, tốn $4$ byte cho mỗi phần tử, độ chính xác $\approx 7$ chữ số thập phân) hoặc các định dạng 16-bit (`float16` / `bfloat16`, tốn $2$ byte cho mỗi phần tử; xem :numref:`sec_numerics`). Điểm ảnh thô thường được lưu dưới dạng số nguyên không dấu 8-bit (`uint8`, tốn $1$ byte trên mỗi điểm ảnh cho miền $\{0, \ldots, 255\}$), do đó minibatch gồm $200{,}704$ điểm ảnh của ta chiếm $0.2\textrm{ MB}$ ở kiểu `uint8` và $0.8\textrm{ MB}$ ở kiểu `float32`.

<!--en:73e23848-->
MXNet mặc định dùng `float32`; ép kiểu bằng `x.astype('int32')`.

<!--en:a05aa3d4-->
`torch.arange` mặc định dùng `int64` trên các đối số nguyên; ép kiểu bằng `x.to(torch.int32)`.

<!--en:d7d18414-->
`tf.range` mặc định dùng `int32` trên các đối số nguyên; ép kiểu bằng `tf.cast(x, tf.int32)`.

<!--en:80509d43-->
`jnp.arange` mặc định dùng `int32` trên các đối số nguyên; ép kiểu bằng `x.astype(jnp.int32)`.

<!--en:a1451368-->
### Giá trị khởi tạo

<!--en:a73dab82-->
Hai hàm `zeros` và `ones` tạo ra một tensor có kích thước bất kỳ được điền toàn số $0$ hoặc toàn số $1$ (thường dùng cho các hệ số điều chỉnh hoặc vùng đệm):

<!--en:67eb9f20-->
Các trọng số của mạng nơ-ron thường được khởi tạo bằng cách lấy mẫu độc lập từng phần tử từ một phân phối xác suất (:numref:`sec_numerical_stability`). Dưới đây, ta rút mẫu một ma trận $3 \times 4$ từ phân phối Gauss chuẩn (trung bình $0$, độ lệch chuẩn $1$):

<!--en:9943c1e2-->
Các số ngẫu nhiên do máy tính sinh ra thực chất là *giả ngẫu nhiên*: một thuật toán tất định tính toán chúng từ một số nguyên gọi là *hạt giống*, nên nếu bắt đầu lại từ cùng một hạt giống, ta sẽ tái tạo chính xác cùng một chuỗi số (`a` và `c` dưới đây khớp nhau, trong khi `b` thì khác):

<!--en:f3a59237-->
MXNet đặt lại bộ sinh toàn cục thông qua `mnp.random.seed`.

<!--en:7c122650-->
PyTorch đặt lại bộ sinh toàn cục thông qua `torch.manual_seed`.

<!--en:019626e5-->
TensorFlow đặt lại bộ sinh toàn cục thông qua `tf.random.set_seed`.

<!--en:847f739a-->
JAX thuần hàm nên không có trạng thái ngẫu nhiên toàn cục: mọi hàm ngẫu nhiên đều nhận một *khóa* PRNG tường minh, còn `jax.random.split` dẫn xuất các khóa con độc lập mới một cách tất định. Dưới đây, `c` dùng lại `key_a` nên lặp lại đúng kết quả của `a`.

<!--en:2784729a-->
Khi biết trước chính xác các phần tử của một tensor nhỏ, ta có thể khởi tạo trực tiếp nó từ các danh sách Python lồng nhau (ở đây tạo một ma trận $3 \times 4$ mà danh sách ngoài quy định ba hàng và mỗi danh sách con bên trong cung cấp bốn cột):

<!--en:d5df7d75-->
Cuối cùng, ta khởi tạo minibatch giả lập xuyên suốt `images` có kích thước `(256, 1, 28, 28)` và kiểu `uint8`, chứa các số nguyên ngẫu nhiên trong $\{0, \ldots, 255\}$:

<!--en:61162d7f-->
## Đổi kích thước và đánh chỉ số

<!--en:78c24351-->
### Đổi kích thước

<!--en:09daef49-->
Gọi `reshape` sẽ cấu hình lại các trục của tensor trong khi vẫn giữ nguyên tổng số phần tử và thứ tự ưu tiên theo hàng trong bộ nhớ (:numref:`fig_ndarray_reshape`). Ở đây ta đổi kích thước vector 12 phần tử `x` thành ma trận `X` cỡ $3 \times 4$:

<!--en:d9ea25c5-->
![Đổi kích thước một vector 12 phần tử thành ma trận $3 \times 4$. Các phần tử giữ nguyên thứ tự và lấp đầy ma trận theo từng hàng một.](../img/ndarray-reshape.svg)

<!--en:b9d1a50b-->
Vì tổng số phần tử là cố định, truyền `-1` cho một chiều sẽ để framework tự động suy ra độ dài của chiều đó; chẳng hạn, ta có thể trải phẳng minibatch ảnh $(256, 1, 28, 28)$ thành một ma trận $(256, 784)$ với mỗi ảnh nằm trên một hàng:

<!--en:05c1e3a7-->
Trong TensorFlow, `reshape` là một hàm được gọi dưới dạng `tf.reshape(x, (-1, 4))`.

<!--en:ddcd8c3c-->
Đánh chỉ số với `None` sẽ chèn thêm một trục đơn có độ dài $1$ tại vị trí đó, còn `squeeze` sẽ loại bỏ trục có độ dài $1$:

<!--en:dae7f07d-->
Trong PyTorch, `image.unsqueeze(0)` cũng chèn một trục đơn tại vị trí `0`.

<!--en:fef7814a-->
Trong TensorFlow, `squeeze` được gọi dưới dạng `tf.squeeze`.

<!--en:5f2e805b-->
Phép đổi kích thước giữ nguyên thứ tự các phần tử và chỉ gom nhóm lại chúng, nên không bao giờ có thể hoán đổi hai trục cho nhau. Một số thư viện lại yêu cầu minibatch ảnh đặt trục kênh màu ở cuối, tức $(256, 28, 28, 1)$. Muốn chuyển từ minibatch $(256, 1, 28, 28)$ sang dạng đó, ta phải đưa trục $1$ ra cuối. Đây là phép *chuyển vị*: ta liệt kê các trục cũ theo thứ tự mới của chúng, ở đây là $(0, 2, 3, 1)$. Một ma trận chỉ có duy nhất một cách sắp xếp lại như vậy là đổi chỗ hàng và cột, viết là `X.T`. Ta hãy so sánh nó với phép đổi kích thước về cùng kích thước đó:

<!--en:7d9d078c-->
Trong PyTorch, phương thức sắp xếp lại toàn bộ các trục có tên là `permute`; còn `transpose(i, j)` chỉ hoán đổi hai trục `i` và `j`.

<!--en:d3fb23c4-->
Trong TensorFlow, `tf.transpose(x, perm)` nhận thứ tự trục mới qua đối số `perm`, còn `tf.transpose(X)` thay thế cho `X.T`.

<!--en:4cdf3ff5-->
Cả hai ma trận đều có cỡ $4 \times 3$, nhưng kết quả đổi kích thước vẫn đọc $0, 1, 2, \ldots$ dọc theo từng hàng, trong khi phép chuyển vị đã biến các hàng của `X` thành các cột. Vì kích thước hoàn toàn trùng khớp, nếu viết nhầm phép đổi kích thước ở chỗ lẽ ra phải dùng chuyển vị thì chương trình sẽ không báo lỗi nào cả; nó chỉ âm thầm chuyển đúng những con số đó sang tầng kế tiếp nhưng đặt sai vị trí.

<!--en:38f55b42-->
### Đánh chỉ số và cắt lát

<!--en:48cffdf7-->
Các phần tử và tensor con được truy cập bằng cách đánh chỉ số nguyên bắt đầu từ $0$ (chỉ số âm đếm ngược từ cuối lên) và các lát cắt nửa mở `start:stop` (bao gồm `start`, không bao gồm `stop`), phân tách nhau bằng dấu phẩy qua từng trục:

<!--en:9df70605-->
Hãy chú ý sự khác biệt về kích thước (:numref:`fig_ndarray_index`): một chỉ số nguyên (`X[-1]`) làm thu gọn trục đó và trả về vector kích thước `(4,)`, trong khi một lát cắt (`X[1:3]`) giữ nguyên trục đó và trả về ma trận kích thước `(2, 4)`.

<!--en:6db876ee-->
![Đánh chỉ số một ma trận $3 \times 4$. Chỉ số nguyên `X[-1]` chọn hàng cuối cùng và loại bỏ trục 0, để lại kích thước $(4,)$. Lát cắt `X[1:3]` chọn hàng 1 và 2 đồng thời giữ lại trục 0, để lại kích thước $(2, 4)$.](../img/ndarray-index-read.svg)

<!--en:2d211507-->
Trên minibatch ảnh có kích thước $(256, 1, 28, 28)$ của ta, `images[0]` trích xuất bức ảnh đầu tiên $(1, 28, 28)$, `images[:32]` cắt lấy $32$ ảnh đầu tiên $(32, 1, 28, 28)$ và `images[:, 0, 14, 14]` trích xuất điểm ảnh chính giữa trên toàn bộ $256$ bức ảnh $(256,)$:

<!--en:ed556481-->
Ta cũng có thể đánh chỉ số một tensor bằng *các tensor chỉ số nguyên* (*gom chọn*): truyền hai tensor số nguyên 1D là `rows = (0, 1, 2)` và `cols = (3, 0, 2)` sẽ chọn các phần tử tại vị trí `(0, 3)`, `(1, 0)` và `(2, 2)`:

<!--en:2d74d7e4-->
Trong TensorFlow, `tf.gather(X, cols, batch_dims=1)` gom chọn phần tử `cols[i]` từ mỗi hàng `i` của `X`:

<!--en:5937e24b-->
Tương tự, một phép so sánh theo từng phần tử tạo ra một *mặt nạ Boole* gồm các giá trị `True`/`False` (có thể kết hợp bằng `&`, `|`, `~`). Đánh chỉ số `X[mask]` sẽ trích xuất mọi phần tử tại nơi `mask` mang giá trị `True` thành một vector 1D trải phẳng:

<!--en:dcd81acb-->
Vì độ dài đầu ra của `X[mask]` phụ thuộc vào dữ liệu, cách đánh chỉ số bằng mặt nạ Boole chỉ hoạt động ở chế độ thực thi tức thời; bên trong các hàm biên dịch bằng `jax.jit`, hãy dùng `jnp.where`.

<!--en:bafd1481-->
Ngược lại, khi muốn giữ nguyên kích thước $3 \times 4$ của `X`, hàm `where(mask, X, 0)` sẽ chọn giá trị từ `X` tại mọi nơi `mask` là `True` và điền `0` vào tất cả các vị trí còn lại:

<!--en:f0185de3-->
:numref:`fig_ndarray_gather_mask` đặt ba cách chọn phần tử cạnh nhau. Chúng khác nhau ở kích thước trả về: các tensor chỉ số lấy một phần tử trên mỗi hàng, mặt nạ trả về một vector có độ dài phụ thuộc vào dữ liệu, còn `where` trả về một tensor có cùng kích thước với `X`.

<!--en:e717b5a8-->
![Chọn các phần tử của ma trận `X` cỡ $3 \times 4$. (a) Các tensor chỉ số `rows = (0, 1, 2)` và `cols = (3, 0, 2)` chọn một phần tử từ mỗi hàng. (b) Mặt nạ `(X > 2) & (X < 8)` trích xuất năm phần tử nằm giữa $2$ và $8$ thành một vector, trong khi `where` giữ nguyên kích thước của `X` và ghi $0$ vào mọi vị trí còn lại.](../img/ndarray-gather-mask.svg)

<!--en:57724fb4-->
### Ghi giá trị phần tử

<!--en:b6598b00-->
Việc một tensor có thể được ghi đè tại chỗ hay không phụ thuộc vào thiết kế của từng framework:

<!--en:50b5bbc2-->
Tensor của MXNet *có thể thay đổi*: `X[i, j] = val` ghi đè trực tiếp lên bộ nhớ tại chỗ. Ta gán `17` cho `X[1, 2]` (ứng với chỉ số phẳng $6$) rồi kiểm tra cả `X` lẫn `x`:

<!--en:0b9633b1-->
Tensor của PyTorch *có thể thay đổi*: `X[i, j] = val` ghi đè trực tiếp lên bộ nhớ tại chỗ. Hơn nữa, `reshape` trả về một *góc nhìn* không sao chép dùng chung vùng đệm gốc, nên việc sửa `X` cũng làm thay đổi `x`. Ta gán `17` cho `X[1, 2]` (ứng với chỉ số phẳng $6$) rồi kiểm tra cả `X` lẫn `x`:

<!--en:0488a7c8-->
Tensor của TensorFlow là *bất biến*. Các tham số học được nằm trong các cấu trúc chứa khả biến `tf.Variable` và được cập nhật thông qua `.assign()`:

<!--en:eebb9866-->
Mảng của JAX là *bất biến*. JAX cung cấp cú pháp cập nhật hàm `X.at[1, 2].set(17)`, trả về một mảng mới trong khi giữ nguyên `X`:

<!--en:11d7ab24-->
Trong MXNet, `x[6]` vẫn bằng `6.0` vì `reshape` đã cấp phát một bản sao riêng.

<!--en:77417afe-->
Trong PyTorch, `x[6]` đổi thành `17.` vì `reshape` đã trả về một góc nhìn dùng chung vùng lưu trữ với `x`.

<!--en:d835c242-->
Cắt lát ở vế trái phép gán cho phép gán giá trị đồng loạt cho cả một khối phần tử:

<!--en:b10e1541-->
## Phép toán

<!--en:8b8c8f75-->
### Phép toán theo từng phần tử

<!--en:6bbaa75f-->
Các toán tử số học hai ngôi tiêu chuẩn (`+`, `-`, `*`, `/`, `**`) mở rộng phép tính số học vô hướng để tác động độc lập lên từng cặp phần tử tương ứng của hai tensor có cùng kích thước `x` và `y`:

<!--en:c562e2d2-->
Các hàm toán học một ngôi như `exp` cũng áp dụng theo từng phần tử, tính $e^{x_i}$ cho mỗi phần tử của `x`:

<!--en:8ccf5103-->
Chia minibatch `images` kiểu `uint8` của ta cho `255` sẽ co giãn đồng loạt cả $200{,}704$ điểm ảnh và nâng kiểu kết quả lên `float32`:

<!--en:d729dbe7-->
Các toán tử quan hệ như `x == y` cũng hoạt động theo từng phần tử, trả về một tensor Boole mang giá trị `True` tại những vị trí mà `x` và `y` bằng nhau (ở đây chỉ có chỉ số $1$, nơi cả hai đều bằng `2.0`):

<!--en:7a68e3f5-->
Tính tổng một tensor qua `sum()` sẽ thu gọn toàn bộ các phần tử của nó thành một số vô hướng duy nhất ($1 + 2 + 4 + 8 = 15$ đối với `x`); vì `True` được tính là $1$ và `False` là $0$, việc lấy tổng mặt nạ Boole `(x == y).sum()` sẽ đếm số phần tử khớp nhau:

<!--en:b24309b1-->
Trong TensorFlow, hãy dùng `tf.reduce_sum` (ép kiểu các giá trị Boole bằng `tf.cast` trước).

<!--en:2b732c2e-->
### Cơ chế lan truyền

<!--en:3fe4c267-->
Ta thường xuyên kết hợp các tensor có kích thước *khác nhau*, chẳng hạn cộng một vector hệ số điều chỉnh 4 phần tử `v` vào mọi hàng của ma trận `X` cỡ $3 \times 4$:

<!--en:d3423cf8-->
Thay vì tạo ra các bản sao vật lý trong bộ nhớ, các thư viện tensor áp dụng quy tắc *lan truyền* gồm hai bước:

<!--en:caf27bbf-->
1. **Gióng hàng kích thước từ bên phải:** Điền thêm các số $1$ vào bên trái bộ kích thước của tensor có bậc thấp hơn cho đến khi hai bộ kích thước có cùng độ dài. Hai chiều đã gióng hàng là tương thích nếu chúng bằng nhau hoặc một trong hai chiều bằng $1$.

<!--en:7e123c16-->
2. **Kéo giãn các trục đơn:** Nhân bản ảo mọi trục có độ dài $1$ để khớp với độ dài $k > 1$ của tensor kia mà không sao chép bộ nhớ, rồi thực hiện phép toán theo từng phần tử.

<!--en:8b7c4d65-->
Để quan sát cả hai tensor cùng được kéo giãn đồng thời (:numref:`fig_ndarray_broadcasting`), ta hãy khởi tạo một vector cột `a` cỡ $3 \times 1$ và một vector hàng `b` cỡ $1 \times 2$:

<!--en:5a2b7ca2-->
![Cơ chế lan truyền kéo giãn các trục có độ dài 1. Cột `a` kích thước $(3, 1)$ và hàng `b` kích thước $(1, 2)$ đều được mở rộng thành kích thước $(3, 2)$ (nét đứt: các bản sao ảo) trước khi cộng theo từng phần tử.](../img/ndarray-broadcasting.svg)

<!--en:4a389b60-->
Phép cộng `a + b` nhân bản ảo `a` ra hai cột và `b` ra ba hàng để tạo thành ma trận $3 \times 2$ gồm mọi tổng từng đôi $a_{i0} + b_{0j}$:

<!--en:695f8011-->
Nếu có bất kỳ cặp chiều gióng hàng nào khác nhau mà không chiều nào bằng $1$ (chẳng hạn `(3, 2)` và `(2, 3)`), cơ chế lan truyền sẽ báo lỗi:

<!--en:76ab211e-->
Ta in dòng tóm tắt cuối cùng trong ngoại lệ của MXNet:

<!--en:72f2a96e-->
Ta in tên lớp ngoại lệ:

<!--en:feb6393f-->
Như vậy, phép trừ một ảnh trung bình cỡ $(28, 28)$ khỏi `images` có kích thước $(256, 1, 28, 28)$ sẽ lan truyền trơn tru dưới dạng $(1, 1, 28, 28)$, trong khi việc cộng một vector theo từng ảnh có kích thước $(256,)$ vào các ảnh đã trải phẳng $(256, 784)$ sẽ thất bại trừ khi được đổi kích thước thành vector cột $(256, 1)$.

<!--en:e3d748fe-->
Nhận được thông báo lỗi vẫn còn là điều may mắn. Lấy dự đoán có kích thước $(3, 1)$ trừ đi nhãn có kích thước $(3,)$ lại hoàn toàn hợp lệ theo đúng các quy tắc đó, và nó trả về một ma trận $3 \times 3$ chứa mọi hiệu từng đôi trong khi thứ ta cần chỉ là ba sai số (:numref:`fig_ndarray_broadcast_bug`). Giá trị mất mát lấy trung bình trên ma trận ấy vẫn là một con số đơn lẻ, nên mọi thứ trông có vẻ bình thường cho tới khi mô hình không thể học được.

<!--en:348de320-->
![Lan truyền không báo lỗi. (a) Dự đoán `y_hat` kích thước $(3, 1)$ trừ đi nhãn `y` kích thước $(3,)$ sinh ra cả chín hiệu từng đôi; chỉ đường chéo (nét liền) mới chứa ba sai số mà ta cần. (b) Khi `y` được đổi kích thước thành $(3, 1)$, cùng phép trừ đó chỉ trả về đúng ba sai số ấy mà không kèm gì khác.](../img/ndarray-broadcast-bug.svg)

<!--en:51414c62-->
### Ghép nối

<!--en:64c43707-->
`concatenate` (hoặc `cat` / `concat`) nối tiếp các tensor dọc theo một trục *hiện có* (mọi trục còn lại phải có độ dài khớp nhau): nối hai ma trận `X` và `Y` cỡ $3 \times 4$ dọc theo `axis=0` sẽ xếp chồng các hàng của chúng thành kích thước `(6, 4)`, còn dọc theo `axis=1` sẽ ghép các cột của chúng thành kích thước `(3, 8)`:

<!--en:a7c40ec8-->
Ngược lại, `stack` ghép các tensor có cùng kích thước dọc theo một trục *mới*, gom `X` và `Y` thành một tensor bậc $3^\textrm{rd}$ có kích thước `(2, 3, 4)` theo mặc định (`axis=0`) hoặc `(3, 4, 2)` khi xếp chồng dọc theo `axis=2`:

<!--en:b21e55fe-->
## Bộ nhớ và chuyển đổi kiểu đối tượng

<!--en:baec9e9b-->
### Cấp phát và cập nhật tại chỗ

<!--en:e06c866f-->
Các biểu thức quen thuộc như `Y = Y + X` cấp phát một vùng đệm mới rồi gắn lại tên `Y` vào địa chỉ mới đó, như có thể kiểm chứng bằng hàm `id()` của Python:

<!--en:8904224b-->
Đối với các mô hình có hàng gigabyte tham số, việc cấp phát không cần thiết gây lãng phí băng thông bộ nhớ và có thể khiến các tham chiếu khác vẫn trỏ tới vùng đệm cũ lỗi thời (tuy nhiên bên trong lượt truyền xuôi, bạn tuyệt đối không được ghi đè các giá trị kích hoạt vẫn còn cần cho vi phân tự động; xem :numref:`sec_autograd`).

<!--en:bf156b68-->
Trong MXNet và PyTorch, phép gán qua lát cắt `Z[:] = X + Y` ghi kết quả vào một vùng đệm `Z` đã cấp phát sẵn từ trước để `id(Z)` không bao giờ thay đổi:

<!--en:3e69c8f9-->
Trong TensorFlow, `Z.assign(X + Y)` cập nhật tại chỗ vùng đệm khả biến `tf.Variable` mang tên `Z` nên `id(Z)` được giữ nguyên:

<!--en:50bc6933-->
Trong JAX, các mảng là bất biến; việc tái sử dụng vùng đệm được trình biên dịch XLA tự động đảm nhiệm dưới `@jax.jit`.

<!--en:b07ca996-->
Khi giá trị cũ của `X` không còn cần dùng nữa, phép gán gộp `X += Y` yêu cầu ghi tổng trực tiếp vào chính `X`; `id(X)` cho biết liệu framework có thực hiện được điều đó tại chỗ hay không:

<!--en:b2f311d8-->
`id(X) == before` là `True`: `X` đã được cập nhật tại chỗ.

<!--en:e8b95dcd-->
Vì `X` là một tensor bất biến, `id(X) == before` là `False`.

<!--en:8a0a218d-->
### Chuyển đổi sang các đối tượng Python khác

<!--en:9a9b9877-->
Việc chuyển đổi qua lại giữa tensor của framework và mảng NumPy diễn ra thường xuyên ở ranh giới giao tiếp với các thư viện vẽ đồ thị hoặc xử lý dữ liệu, nhưng mỗi framework lại khác nhau ở việc phép chuyển đổi dùng chung bộ nhớ hay tạo bản sao:

<!--en:c84a8f6e-->
`X.asnumpy()` và `mnp.array(A)` đều cấp phát bản sao độc lập, do đó sau phép ghi dưới đây cả `X[0, 0]` lẫn `B[0, 0]` đều không đổi.

<!--en:9ea05b86-->
Trên CPU, `X.numpy()` và `torch.from_numpy(A)` **dùng chung chính xác cùng một vùng đệm bộ nhớ nền**, nên sửa đối tượng này tại chỗ sẽ lập tức làm thay đổi đối tượng kia: sau phép ghi dưới đây, cả `X[0, 0]` lẫn `B[0, 0]` đều đổi thành `100.0`.

<!--en:7c39c1e3-->
`X.numpy()` và `tf.constant(A)` đều cấp phát bản sao độc lập, do đó sau phép ghi dưới đây cả `X[0, 0]` lẫn `B[0, 0]` đều không đổi.

<!--en:4550f68d-->
`jax.device_get(X)` trả về một mảng NumPy chỉ đọc (có thể không cần sao chép trên CPU), còn `jax.device_put(A)` chuyển dữ liệu ngược trở lại. Vì góc nhìn NumPy này ở chế độ chỉ đọc, phép ghi dưới đây sẽ phát sinh `ValueError`.

<!--en:7712ee82-->
Ta có thể kiểm chứng liệu `A`, `B` và `X` có dùng chung bộ nhớ hay không bằng cách ghi đè `A[0, 0] = 100` trên mảng NumPy rồi kiểm tra `X[0, 0]` và `B[0, 0]`:

<!--en:bd861d87-->
Để trích xuất một tensor một phần tử (bậc $0^\textrm{th}$) sang kiểu `float` hoặc `int` của Python (chẳng hạn khi ghi nhật ký giá trị mất mát vô hướng), hãy gọi `.item()`, `float()` hoặc `int()`, đồng thời lưu ý rằng thao tác này buộc CPU phải đồng bộ hóa với mọi nhân GPU đang chờ thực thi:

<!--en:d3669e77-->
Để trích xuất một tensor một phần tử (bậc $0^\textrm{th}$) sang kiểu `float` hoặc `int` của Python (chẳng hạn khi ghi nhật ký giá trị mất mát vô hướng), hãy gọi `.numpy()`, `float()` hoặc `int()`, đồng thời lưu ý rằng thao tác này buộc CPU phải đồng bộ hóa với mọi nhân GPU đang chờ thực thi:

<!--en:dd106620-->
> **Mẹo: Khám phá API của framework.** Bất cứ khi nào gặp một mô-đun hoặc hàm lạ, hãy dùng `dir(obj)` (hoặc phím Tab tự hoàn tất) để liệt kê các thuộc tính hiện có, dùng `help(fn)` hoặc `fn?` trong Jupyter để xem chữ ký hàm và chuỗi tài liệu hướng dẫn (cùng `fn??` để xem mã nguồn Python của nó), rồi kiểm chứng cách hiểu của bạn bằng một đầu vào thử nghiệm thật nhỏ mà bạn có thể tự nhẩm trước đầu ra kỳ vọng.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:dbea8ceb-->
Tensor lưu trữ đầu vào, tham số, giá trị kích hoạt và gradient dưới dạng các mảng $n$ chiều được đặc trưng bởi `shape` và `dtype`. Mã nguồn học sâu diễn đạt các phép tính đồng loạt trên toàn bộ tensor, chẳng hạn co giãn cả $200{,}704$ điểm ảnh của một minibatch chỉ bằng một phép toán biên dịch duy nhất (`images / 255`). Ta cấu hình lại các trục bằng `reshape`, trích xuất hoặc chỉnh sửa tập con bằng chỉ số nguyên, lát cắt và mặt nạ Boole (`where`), ghép các tensor bằng `concatenate` và `stack`, đồng thời kết hợp những tensor khác kích thước thông qua *cơ chế lan truyền* (gióng hàng kích thước từ bên phải và kéo giãn các trục đơn). Cuối cùng, ở những nơi tensor khả biến, các phép cập nhật tại chỗ (`Z[:] = ...`, `X += Y`) giúp tái sử dụng bộ nhớ; nếu không, các cấu trúc chứa khả biến hoặc trình biên dịch sẽ đảm nhận vai trò đó.

<!--en:2294243a-->
## Bài tập

<!--en:04c3f832-->
1. [code] **Tự động suy luận trục khi đổi kích thước.** Giả sử một minibatch gồm $n$ ảnh đa cấp xám có độ phân giải $28 \times 28$ được đưa vào dưới dạng tensor kích thước $(n, 1, 28, 28)$ và mỗi ảnh cần được trải phẳng thành một vector hàng gồm $784$ giá trị điểm ảnh. Hãy kiểm chứng từng dự đoán dưới đây bằng mã nguồn:
    1. Hãy dự đoán kích thước đầu ra khi đổi kích thước minibatch thành `(-1, 784)` so với `(256, -1)`, trước tiên cho một minibatch đầy đủ gồm $n = 256$ ảnh và sau đó cho minibatch cuối cùng nhỏ hơn của một epoch gồm $n = 100$ ảnh. Kích thước đích nào trong hai cách trên hoạt động tin cậy với *mọi* kích thước batch $n$?
    1. Giả sử các bức ảnh vô tình được nạp ở định dạng RGB 3 kênh có kích thước $(n, 3, 28, 28)$. Điều gì sẽ xảy ra khi bạn đổi kích thước tensor đó thành `(-1, 784)`? Liệu `reshape(-1, 784)` có phát hiện được lỗi sai số lượng kênh không, hay nó sẽ âm thầm làm xáo trộn chiều batch?

<!--en:f62268d4-->
2. [code] **Kích thước lan truyền và lỗi âm thầm.** Cơ chế lan truyền gióng hàng hai bộ kích thước từ bên phải sang.
    1. Hãy khởi tạo hai tensor bậc $3^\textrm{rd}$ là `a` và `b` có kích thước khác nhau ở tất cả các trục nhưng vẫn tương thích để lan truyền. Hãy tự nhẩm kích thước của `a + b`, sau đó chạy mã nguồn để kiểm chứng dự đoán.
    1. Một mô hình hồi quy xuất ra một cột dự đoán `y_hat` có kích thước $(5, 1)$ cho năm mẫu mà nhãn mục tiêu thực tế `y` được lưu dưới dạng vector 1D kích thước $(5,)$. Hãy dự đoán kích thước của phần dư `y_hat - y`. Tiếp theo, cho `y` chứa `[0.0, 1.0, 2.0, 3.0, 4.0]` và đặt `y_hat = y.reshape(5, 1)` sao cho mọi dự đoán đều bằng đúng nhãn thực của nó. Hãy tính trung bình bình phương các phần tử của `y_hat - y`, giải thích vì sao "sai số bình phương trung bình" này lại khác không dù các dự đoán hoàn toàn chính xác, và chỉ ra cách đổi kích thước `y` (hoặc `y_hat`) để mỗi dự đoán chỉ được so sánh với đúng nhãn của chính nó.

<!--en:dee00484-->
2. [code] **Kích thước lan truyền và lỗi âm thầm.** Cơ chế lan truyền gióng hàng hai bộ kích thước từ bên phải sang.
    1. Hãy khởi tạo hai tensor bậc $3^\textrm{rd}$ là `a` và `b` có kích thước khác nhau ở tất cả các trục nhưng vẫn tương thích để lan truyền. Hãy tự nhẩm kích thước của `a + b`, sau đó chạy mã nguồn để kiểm chứng dự đoán.
    1. Một mô hình hồi quy xuất ra một cột dự đoán `y_hat` có kích thước $(5, 1)$ cho năm mẫu mà nhãn mục tiêu thực tế `y` được lưu dưới dạng vector 1D kích thước $(5,)$. Hãy dự đoán kích thước của phần dư `y_hat - y`. Tiếp theo, cho `y` chứa `[0.0, 1.0, 2.0, 3.0, 4.0]` và đặt `y_hat = tf.reshape(y, (5, 1))` sao cho mọi dự đoán đều bằng đúng nhãn thực của nó. Hãy tính trung bình bình phương các phần tử của `y_hat - y`, giải thích vì sao "sai số bình phương trung bình" này lại khác không dù các dự đoán hoàn toàn chính xác, và chỉ ra cách đổi kích thước `y` (hoặc `y_hat`) để mỗi dự đoán chỉ được so sánh với đúng nhãn của chính nó.

<!--en:7d1c39d7-->
3. [code] **Giới hạn số học của các kiểu dữ liệu.** Điểm ảnh thô trong `images` được lưu dưới dạng số nguyên không dấu 8-bit (`uint8`), trong khi các tầng mạng nơ-ron tính toán bằng số dấu phẩy động (`float32`).
    1. Hãy dự đoán kết quả số khi cộng `100` vào một phần tử tensor kiểu `uint8` đang giữ giá trị `200` và kiểm chứng dự đoán bằng mã nguồn. Hãy giải thích vì sao hiện tượng quay vòng số này xảy ra, đồng thời trình bày cách tăng độ sáng bức ảnh đầu tiên của `images` thêm $100$ mức cường độ (bằng cách kẹp ngưỡng hoặc nâng kiểu dữ liệu) mà không bị tràn số nguyên.
    1. Một số `float32` theo chuẩn IEEE 754 dành $24$ bit độ chính xác cho phần định trị (mantissa). Hãy giải thích vì sao `float32` có thể biểu diễn chính xác mọi số nguyên liên tiếp cho tới $2^{24} = 16{,}777{,}216$, và kiểm chứng bằng mã nguồn rằng biểu thức `float32(2**24) + float32(1)` giữ nguyên giá trị ở mức $16{,}777{,}216$. Nếu một vòng lặp huấn luyện cộng dồn tổng số mẫu hoặc token đã xử lý vào một bộ đếm vô hướng kiểu `float32` (mỗi lần tăng thêm $1$), thì sau bao nhiêu mẫu bộ đếm sẽ đứng yên hoàn toàn, và ta nên dùng kiểu dữ liệu nào để thay thế?

<!--en:b7e3d5e9-->
4. [code] **Hợp thành phép toán tại chỗ.** ● Hãy tính `(A + B) * (-A / 2)` cho hai tensor `float32` có cùng kích thước là `A` và `B` *mà không cấp phát bất kỳ tensor trung gian nào*, chỉ dùng các phương thức tại chỗ của PyTorch (`add_`, `div_`, `neg_`, `mul_`) hoặc đối số từ khóa `out=`. Hãy xác nhận rằng `A.data_ptr()` và `B.data_ptr()` không đổi và kết quả cuối cùng khớp với biểu thức không tại chỗ `(A + B) * (-A / 2)`. Hãy giải thích vì sao cách viết `A[:] = A + B` *không* thỏa mãn yêu cầu không cấp phát bộ nhớ tạm.

    *Phỏng theo Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), bài 35.*

<!--en:82846945-->
4. [code] **Hợp thành phép toán tại chỗ.** ● Hãy tính `(A + B) * (-A / 2)` cho hai mảng `float32` có cùng kích thước là `A` và `B` *mà không cấp phát bất kỳ mảng trung gian nào*, chỉ dùng các toán tử gán gộp tại chỗ `+=`, `*=` và `/=`. Hãy xác nhận rằng kết quả cuối cùng khớp với biểu thức không tại chỗ `(A + B) * (-A / 2)` và giải thích vì sao cách viết `A[:] = A + B` *không* thỏa mãn yêu cầu không cấp phát bộ nhớ tạm.

    *Phỏng theo Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), bài 35.*

<!--en:1c47aae5-->
4. [code] **Hợp thành phép toán tại chỗ.** ● Vì các tensor thông thường của TensorFlow là bất biến, mọi toán tử số học đều cấp phát một tensor mới. Hãy bọc hai tensor `float32` có cùng kích thước `A` và `B` trong các cấu trúc chứa `tf.Variable` rồi tính `(A + B) * (-A / 2)` sao cho kết quả cuối cùng được lưu bên trong một trong hai biến đó, sử dụng `assign`, `assign_add` và các phương thức biến liên quan. Hãy liệt kê từng bước tính toán, chỉ ra những bước nào vẫn cấp phát `Tensor` tạm ở chế độ thực thi tức thời và giải thích vì sao chế độ thực thi tức thời không thể loại bỏ các biến tạm đó nếu không biên dịch đồ thị bằng `@tf.function`.

    *Phỏng theo Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), bài 35.*

<!--en:75c3d141-->
4. [code] **Hợp thành phép toán tại chỗ và dung hợp trình biên dịch.** ● Vì các mảng JAX là bất biến, mọi phép toán số học ở chế độ thực thi tức thời đều cấp phát một mảng mới. Hãy viết `(A + B) * (-A / 2)` bên trong một hàm Python `f(A, B)` và đếm xem chế độ thực thi tức thời tạo ra bao nhiêu mảng trung gian. Sau đó hãy biên dịch `f` bằng `jax.jit(f)` và kiểm tra chương trình HLO mức thấp thông qua `jax.jit(f).lower(A, B).compile().as_text()` để xem còn lại bao nhiêu nhân đã dung hợp. Hãy so sánh quá trình thực thi đã biên dịch này với cách lập trình tại chỗ trên mảng NumPy khả biến ghi đè trực tiếp lên `A`: `jax.jit` tự động loại bỏ những lần cấp phát trung gian nào của chế độ thực thi tức thời, và khi nào hàm đã biên dịch vẫn phải cấp phát vùng đệm đầu ra (trừ khi chỉ định `donate_argnums`)?

    *Phỏng theo Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), bài 35.*

<!--en:3354eba6-->
5. [code] **Vòng lặp Python so với cơ chế lan truyền.** ● Cho một vector 1D `a` gồm $200$ phần tử và một vector 1D `b` gồm $300$ phần tử, ta muốn tính ma trận hiệu tuyệt đối từng đôi $D$ cỡ $200 \times 300$ với các phần tử $d_{ij} = |a_i - b_j|$.
    1. Trước hết hãy tính $D$ bằng hai vòng lặp `for` lồng nhau trong Python, sau đó tính bằng một phép trừ lan truyền duy nhất sau khi đổi kích thước `a` thành `(200, 1)` và `b` thành `(1, 300)`. Hãy kiểm chứng rằng hai ma trận khớp nhau về giá trị số, đo thời gian chạy thực tế của từng phương pháp và báo cáo hệ số tăng tốc.
    1. Dù cơ chế lan truyền tránh được việc sao chép hai đầu vào `a` và `b`, ma trận đầu ra $D$ vẫn phải được cấp phát thật trong bộ nhớ. Ma trận $D$ chiếm bao nhiêu megabyte ở kiểu `float32` nếu mỗi vector `a` và `b` chứa $10{,}000$ phần tử? Điều này rút ra bài học gì về mức tiêu thụ bộ nhớ đỉnh của các phép toán ngoài dùng cơ chế lan truyền?

<!--en:04aaf7ed-->
[Thảo luận](https://d2l.discourse.group/t/26)

<!--en:217ad141-->
[Thảo luận](https://d2l.discourse.group/t/27)

<!--en:effab0b9-->
[Thảo luận](https://d2l.discourse.group/t/187)

<!--en:0bdbb840-->
[Thảo luận](https://d2l.discourse.group/t/17966)

<!--en:b99fff1d-->
Tensor dưới góc nhìn bộ nhớ liên tiếp, góc nhìn hình học và tính toán song song<br>**vùng đệm lưu trữ · kích thước và kiểu dữ liệu · góc nhìn không sao chép · lan truyền · kiểm soát bộ nhớ**

<!--en:778c16ef-->
::: {.slide title="Vì sao cần tensor? Từ con trỏ Python đến các nhân song song"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:14675fec-->
- **Quy mô batch:** Một batch Fashion-MNIST gồm 256 ảnh ($28 \times 28$) chứa $200{,}704$ điểm ảnh; các mạng hiện đại cập nhật hàng tỷ tham số ở mỗi bước.

<!--en:a173f09f-->
- **Danh sách Python (`PyObject*`):** Việc lần theo các con trỏ 8 byte tới những ô nhớ heap 24 byte nằm rải rác gây trượt bộ nhớ đệm và tốn chi phí vòng lặp thông dịch.

<!--en:5d595ca8-->
- **Vùng đệm tensor liên tiếp:** Các giá trị không bọc hộp (`uint8`, `float32`, `bfloat16`) nằm nối tiếp nhau trong RAM/HBM, đưa thẳng vào một nhân CPU/GPU vector hóa kết hợp vi phân tự động.

<!--en:e0196559-->
::: {.slide title="Mô hình tư duy thống nhất: vùng đệm lưu trữ + phần đầu siêu dữ liệu"}

<!--en:c5ccffef-->
[Góc nhìn hệ thống]{.kicker}

<!--en:0b79e11b-->
Mọi tensor đều ghép đôi một **vùng đệm lưu trữ liên tiếp 1D** với một **phần đầu siêu dữ liệu** nhỏ gọn (`shape`, `strides`, `offset`, `dtype`):

<!--en:27b4502e-->
- **Các góc nhìn theo bước nhảy $O(1)$** (lát cắt `X[1:3]`, chuyển vị, lan truyền với $s_r = 0$ và `reshape` liên tiếp nơi hỗ trợ góc nhìn) chỉ tạo một phần đầu mới trỏ lên *cùng* vùng đệm đó.

<!--en:bba10d25-->
- **Các phép cấp phát $O(N)$** (`X + Y`, gom chọn, mặt nạ, `cat`) ghi ra một vùng đệm hoàn toàn mới.

<!--en:505a1df8-->
::: {.slide title="Trục, bậc (hạng) và kích thước"}

<!--en:d710c13a-->
[Hình học]{.kicker}

<!--en:649036ed-->
- **Bậc (hạng)** là số lượng trục; **kích thước** liệt kê độ dài từng trục; **tổng số phần tử** là tích các độ dài đó:
  - **Số vô hướng 0D `()`** (ví dụ: mất mát $\mathcal{L}$) $\;\to\;$ **vector 1D `(d,)`** (hệ số điều chỉnh $\mathbf{b}$) $\;\to\;$ **ma trận 2D `(n, d)`** (trọng số $\mathbf{W}$).
  - **Batch ảnh 4D `(N, C, H, W)`:** minibatch Fashion-MNIST xuyên suốt `(256, 1, 28, 28)` của ta chứa $256 \times 1 \times 28 \times 28 = 200{,}704$ điểm ảnh.

<!--en:0239f042-->
::: {.slide title="Khởi tạo tensor và kiểm tra siêu dữ liệu của nó"}

<!--en:e0590469-->
[Bắt đầu]{.kicker}

<!--en:78966a08-->
- `arange(n)` cấp phát một tensor 1D gồm $n$ giá trị tuần tự $[0, 1, \ldots, n-1]$ trong một vùng đệm liên tiếp duy nhất.

<!--en:d5a67abd-->
- Khi gỡ lỗi bất kỳ mô hình nào, hãy kiểm tra `.shape` (độ dài các trục) và số lượng phần tử (`.numel()` hoặc `.size`, luôn bằng $\prod_r d_r$).

<!--en:4bb85d14-->
::: {.slide title="Kiểu dữ liệu quyết định độ chính xác, miền giá trị và dung lượng bộ nhớ"}

<!--en:f7d5e909-->
[Kiểu dữ liệu]{.kicker}

<!--en:839cbf66-->
- **`float32` (4 B):** Mặc định cho trọng số chính, gradient và các phép rút gọn hàm mất mát ($4\text{ GB} / 10^9$ tham số).

<!--en:2b63bbe6-->
- **`bfloat16` (2 B):** Giữ nguyên phần mũ 8-bit của `float32` (**cùng dải động**, tránh tràn số) trong khi giảm một nửa lưu lượng HBM cho phép nhân ma trận trên Tensor Core.

<!--en:95e43866-->
- **`uint8` (1 B) và `int64` (8 B):** Lưu gọn điểm ảnh thô ($0\ldots 255$) và chỉ số lớp/token chính xác.

<!--en:c2465420-->
::: {.slide title="Khởi tạo tất định so với khởi tạo trọng số ngẫu nhiên"}

<!--en:1580e77b-->
[Khởi tạo]{.kicker}

<!--en:991cb1e8-->
- **Hằng số và giá trị tường minh:** `zeros` và `ones` cấp phát vùng đệm cố định cho hệ số điều chỉnh, mặt nạ đệm và biến tích lũy; danh sách Python dùng để dựng các bảng tra nhỏ.

<!--en:a87d0f07-->
- **Vì sao trọng số phải ngẫu nhiên:** Nếu mọi nơ-ron trong một tầng bắt đầu với trọng số giống hệt nhau, tất cả chúng sẽ tính ra cùng một giá trị kích hoạt và nhận về cùng một gradient. Lấy mẫu từ $\mathcal{N}(0, 1)$ (`randn`) giúp phá vỡ tính đối xứng đó.

<!--en:b4a8e734-->
::: {.slide title="Tính ngẫu nhiên có thể tái lập: hạt giống và trạng thái PRNG" except="jax"}

<!--en:0101bb1c-->
[Khả năng tái lập]{.kicker}

<!--en:f9f8aa19-->
- Quá trình huấn luyện dùng tính ngẫu nhiên ở khắp nơi: khởi tạo trọng số, xáo trộn minibatch, mặt nạ dropout và tăng cường dữ liệu.

<!--en:f73a242e-->
- Các bộ sinh số giả ngẫu nhiên (PRNG) là những máy trạng thái tất định: đặt lại **hạt giống** sẽ tái tạo chính xác chuỗi mẫu rút ra để thực nghiệm có thể lặp lại.

<!--en:3122909d-->
- **Trạng thái toàn cục:** Framework cập nhật một bộ sinh có trạng thái sau mỗi lần rút mẫu, nên một hạt giống sẽ cố định toàn bộ chuỗi kết quả theo sau.

<!--en:4a47b9ac-->
::: {.slide title="Tính ngẫu nhiên có thể tái lập: hạt giống và trạng thái PRNG" only="jax"}

<!--en:0101bb1c-2-->
[Khả năng tái lập]{.kicker}

<!--en:f9f8aa19-2-->
- Quá trình huấn luyện dùng tính ngẫu nhiên ở khắp nơi: khởi tạo trọng số, xáo trộn minibatch, mặt nạ dropout và tăng cường dữ liệu.

<!--en:f73a242e-2-->
- Các bộ sinh số giả ngẫu nhiên (PRNG) là những máy trạng thái tất định: đặt lại **hạt giống** sẽ tái tạo chính xác chuỗi mẫu rút ra để thực nghiệm có thể lặp lại.

<!--en:0a430843-->
- **Trạng thái tường minh:** JAX tách một `PRNGKey` tường minh thay vì cập nhật bộ sinh toàn cục, nhờ đó mã nguồn JIT song song luôn giữ được tính thuần hàm.

<!--en:7bd087ed-->
::: {.slide title="Đổi kích thước diễn giải lại các trục theo thứ tự ưu tiên hàng"}

<!--en:ceb57638-->
[Đổi kích thước]{.kicker}

<!--en:6b7323fd-->
- `x.reshape(3, 4)` thay kích thước `(12,)` bằng `(3, 4)` mà không di chuyển 12 phần tử (**thứ tự ưu tiên theo hàng**: bước nhảy cột là $1$, bước nhảy hàng là $4$).

<!--en:3e65fa0e-->
- Trên các tensor khả biến liên tiếp, `reshape` chỉ cập nhật siêu dữ liệu về kích thước/bước nhảy trong thời gian $O(1)$ (chỉ cấp phát bản sao khi bước nhảy không liên tiếp hoặc backend buộc phải sao chép).

<!--en:bdd8106a-->
::: {.slide title="Tự động suy luận chiều (-1) và các trục đơn"}

<!--en:d6fe8036-->
[Đổi kích thước trong quy trình dữ liệu]{.kicker}

<!--en:89bad67a-->
- **Trải phẳng với `-1`:** `images.reshape(256, -1)` suy ra độ dài hàng $\textrm{size}/256 = 784$; ngược lại `reshape(-1, 784)` suy ra kích thước batch nên vẫn hoạt động an toàn trên batch cuối cùng có ít mẫu hơn.

<!--en:7f97f90a-->
- **Các trục đơn (`None` / `squeeze`):** `None` chèn thêm một trục độ dài 1 để gom batch hoặc lan truyền; `squeeze` loại bỏ các trục độ dài 1.

<!--en:f77a7fcb-->
::: {.slide title="Đánh chỉ số so với cắt lát: giảm bậc so với bảo toàn bậc"}

<!--en:ba434d5c-->
[Trích chọn tập con]{.kicker}

<!--en:ed229995-->
- **Đánh chỉ số nguyên làm thu gọn một trục** (bậc giảm đi 1): `X[-1]` trả về hàng cuối cùng dưới dạng vector 1D `(4,)`; `images[0]` trả về một ảnh `(1, 28, 28)`.

<!--en:e04a7045-->
- **Cắt lát (`start:stop`) bảo toàn trục** (bậc không đổi): `X[1:3]` trả về hàng 1 và 2 dưới dạng góc nhìn ma trận `(2, 4)`; `images[:32]` lấy một batch con gồm 32 ảnh.

<!--en:0dfef9e5-->
::: {.slide title="Kiểm tra khái niệm: dự đoán kích thước và góc nhìn không sao chép"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:68661989-->
Cho `images` có kích thước `(256, 1, 28, 28)`, hãy dự đoán kích thước đầu ra và hành vi bộ nhớ của từng biểu thức:

<!--en:ed758382-->
1. `images[5]` so với `images[5:6]`

<!--en:d73dba95-->
3. `images.reshape(256, -1)` so với `images.reshape(-1, 784)` trên batch cuối cùng của epoch chỉ gồm 100 ảnh `(100, 1, 28, 28)`

<!--en:557b98b6-->
**Đáp án:**

<!--en:e6c6443f-->
1. `images[5]` có kích thước **`(1, 28, 28)`** (loại bỏ trục 0); `images[5:6]` có kích thước **`(1, 1, 28, 28)`** (giữ nguyên trục 0 với độ dài 1). Cả hai đều là góc nhìn không sao chép độ phức tạp $O(1)$.

<!--en:d23bfc02-->
2. **`(64, 1, 14, 14)`**: lấy 64 ảnh và cứ hai hàng/cột lấy một bằng cách nhân đôi bước nhảy không gian, vẫn là một lát cắt theo bước nhảy.

<!--en:3e40284d-->
3. `reshape(256, -1)` **phát sinh lỗi** ($100 \times 784$ không chia hết cho 256); `reshape(-1, 784)` suy ra an toàn **`(100, 784)`**.

<!--en:8232a43c-->
::: {.slide title="Gom chọn theo chỉ số nguyên và mặt nạ Boole trong học máy"}

<!--en:cd8888c4-->
[Đánh chỉ số chọn lọc]{.kicker}

<!--en:e50cf724-->
- **Gom chọn theo chỉ số nguyên:** Ghép cặp chỉ số hàng và cột, thường dùng trong hàm entropy chéo để trích điểm số của lớp đúng trên từng mẫu.

<!--en:be526d20-->
- **Mặt nạ so với `where`:** Đánh chỉ số bằng mặt nạ thu gọn các phần tử khớp điều kiện thành **vector 1D**, trong khi `where(mask, X, 0)` bảo toàn kích thước 2D cho ReLU và các mặt nạ chú ý.

<!--en:be62489c-->
::: {.slide title="Góc nhìn và tính khả biến: ghi xuyên qua một tensor đã đổi kích thước" only="pytorch"}

<!--en:d1c95dc0-->
[Góc nhìn và biến đổi tại chỗ]{.kicker}

<!--en:5a15ccae-->
- Vì `X = x.reshape(3, 4)` là một **góc nhìn** dùng chung vùng đệm lưu trữ của `x`, phép gán `X[1, 2] = 17` ghi tại chỗ vào độ dời $1 \times 4 + 2 = 6$, làm `x[6]` cũng đổi thành `17`.

<!--en:fb7c25e6-->
::: {.slide title="Phép gán tại chỗ trên các tensor khả biến" only="mxnet"}

<!--en:d1c95dc0-2-->
[Góc nhìn và biến đổi tại chỗ]{.kicker}

<!--en:a8143282-->
- Đánh chỉ số ở vế trái dấu `=` sẽ ghi đè trực tiếp các phần tử trong vùng đệm lưu trữ của `X` (`X[1, 2] = 17`, `X[:2, :] = 12`). Trong MXNet, `reshape` sao chép vùng đệm nên `x` không thay đổi.

<!--en:53369b52-->
::: {.slide title="Tính thuần hàm: mảng bất biến và .at[].set() trong JAX" only="jax"}

<!--en:d1c95dc0-3-->
[Góc nhìn và biến đổi tại chỗ]{.kicker}

<!--en:41758b1c-->
- Mảng của JAX là **bất biến** để XLA có thể dung hợp và lấy vi phân an toàn các hàm thuần khiết. Các phép cập nhật dùng `X.at[1, 2].set(17)` và `X.at[:2, :].set(12)` (được biên dịch thành tái sử dụng vùng đệm tại chỗ bên trong `@jax.jit`).

<!--en:52115b36-->
::: {.slide title="Tensor bất biến so với trạng thái tf.Variable khả biến" only="tensorflow"}

<!--en:d1c95dc0-4-->
[Góc nhìn và biến đổi tại chỗ]{.kicker}

<!--en:152e6e79-->
- Trong TensorFlow, các giá trị `tf.Tensor` là **bất biến**, còn các tham số huấn luyện được nằm trong các cấu trúc chứa khả biến **`tf.Variable`** và được cập nhật tại chỗ thông qua `.assign(...)`.

<!--en:8ab2a5ef-->
::: {.slide title="Phép toán vector hóa theo từng phần tử và nâng kiểu dữ liệu" except="tensorflow"}

<!--en:4823693b-->
[Tính toán theo từng phần tử]{.kicker}

<!--en:7fbbfad7-->
- Các toán tử vô hướng (`+`, `-`, `*`, `/`, `**`, `exp`) áp dụng lên từng phần tử một: $c_i = f(x_i, y_i)$. Lưu ý rằng `x * y` là **tích Hadamard** $\mathbf{x} \odot \mathbf{y}$ chứ không phải tích ma trận.

<!--en:286a156e-->
- **Nâng kiểu dữ liệu:** Chia các điểm ảnh kiểu `uint8` của `images` cho `255` sẽ nâng kiểu đầu ra lên `float32` trên đoạn $[0, 1]$ ($0.8\text{ MB}$), sẵn sàng cho việc tính gradient.

<!--en:74d3ac75-->
::: {.slide title="Phép toán vector hóa theo từng phần tử và nâng kiểu dữ liệu" only="tensorflow"}

<!--en:4823693b-2-->
[Tính toán theo từng phần tử]{.kicker}

<!--en:7fbbfad7-2-->
- Các toán tử vô hướng (`+`, `-`, `*`, `/`, `**`, `exp`) áp dụng lên từng phần tử một: $c_i = f(x_i, y_i)$. Lưu ý rằng `x * y` là **tích Hadamard** $\mathbf{x} \odot \mathbf{y}$ chứ không phải tích ma trận.

<!--en:947549d3-->
::: {.slide title="Phép toán vector hóa theo từng phần tử và nâng kiểu dữ liệu (tiếp)" only="tensorflow"}

<!--en:4823693b-3-->
[Tính toán theo từng phần tử]{.kicker}

<!--en:286a156e-2-->
- **Nâng kiểu dữ liệu:** Chia các điểm ảnh kiểu `uint8` của `images` cho `255` sẽ nâng kiểu đầu ra lên `float32` trên đoạn $[0, 1]$ ($0.8\text{ MB}$), sẵn sàng cho việc tính gradient.

<!--en:0324c883-->
::: {.slide title="Phép so sánh Boole và rút gọn theo trục"}

<!--en:e2594c05-->
[So sánh và rút gọn]{.kicker}

<!--en:7e7d5d4b-->
- **Các phép so sánh theo từng phần tử** (`x == y`, `x < y`, `x >= y`) trả về một tensor mặt nạ Boole có kích thước giống hệt đầu vào.

<!--en:c3244691-->
- **Các phép rút gọn** (`sum`, `mean`, `max`) tổng hợp dữ liệu qua một hoặc toàn bộ các trục; rút gọn qua mọi trục thu được một **tensor vô hướng 0D** có kích thước `()`.

<!--en:cb3e043e-->
- **Tính độ chính xác trên cả batch chỉ bằng một lời gọi:** Vì `True` được tính là `1` và `False` là `0`, biểu thức `(predictions == labels).sum()` đếm số dự đoán đúng mà không cần vòng lặp.

<!--en:0d66d82d-->
::: {.slide title="Lan truyền: nhân bản ảo không cần sao chép bộ nhớ"}

<!--en:f09f2998-->
[Cơ chế lan truyền]{.kicker}

<!--en:59a838df-->
Khi hai kích thước khác nhau, **cơ chế lan truyền** gióng hàng và mở rộng ảo các trục độ dài 1 qua hai bước:

<!--en:ae8e9fd0-->
1. **Gióng hàng kích thước từ bên phải** và điền thêm các trục độ dài `1` vào trước tensor có bậc thấp hơn: `(3, 4)` và `(4,)` được gióng thành `(3, 4)` và `(1, 4)`.

<!--en:f9ea115e-->
2. **Khớp hoặc kéo giãn:** Tại mỗi trục, hai độ dài phải bằng nhau hoặc một trong hai phải bằng `1`.

<!--en:d681743b-->
**Thủ thuật không sao chép:** Kéo giãn một trục độ dài 1 lên độ dài $n$ chỉ cần đặt **bước nhảy của nó bằng `0`**, nhờ đó nhân tính toán đọc lại cùng một địa chỉ bộ nhớ $n$ lần mà không sao chép dữ liệu.

<!--en:7233882f-->
::: {.slide title="Khi nào lan truyền báo lỗi và khi nào gây lỗi âm thầm"}

<!--en:bafd8aa9-->
[Cạm bẫy khi lan truyền]{.kicker}

<!--en:501f4648-->
- **Lỗi tường minh (`(3, 2)` + `(2, 3)`):** Hai trục cuối $2 \neq 3$ vừa không khớp nhau vừa không bằng `1`.

<!--en:ce8e1df9-->
- **Lỗi âm thầm (`(B, 1)` − `(B,)` $\to$ `(B, B)`):** Gióng hàng từ phải xem `y: (B,)` như `(1, B)`, biến `y_hat - y` thành toàn bộ $B^2$ hiệu từng đôi.

<!--en:3e6228b0-->
::: {.slide title="Kết hợp các tensor: ghép nối so với xếp chồng"}

<!--en:0fc2794e-->
[Kết hợp tensor]{.kicker}

<!--en:fb823954-->
- **`concatenate` / `cat` ghép dọc theo một trục *hiện có* của tensor** (bậc không đổi):
  - `axis=0` xếp chồng các hàng: $(3, 4) + (3, 4) \to (6, 4)$ (gộp các batch).
  - `axis=1` ghép các cột: $(3, 4) + (3, 4) \to (3, 8)$ (dung hợp đặc trưng).

<!--en:6017a4db-->
- **`stack` tạo ra một trục *mới* hoàn toàn** (bậc $+1$): xếp chồng hai ma trận $(3, 4)$ cho kích thước $(2, 3, 4)$ trên `axis=0` hoặc $(3, 4, 2)$ trên `axis=2`.

<!--en:64e7e7df-->
::: {.slide title="Kiểm soát cấp phát bộ nhớ: gắn lại tên so với cập nhật tại chỗ" except="jax,tensorflow"}

<!--en:19590d36-->
[Hiệu quả bộ nhớ]{.kicker}

<!--en:76991d5c-->
- **Gắn lại tên (`Y = Y + X`):** Tính `Y + X` vào một **vùng đệm mới** rồi gắn lại `Y` (`id(Y)` thay đổi; tiêu tốn $4\text{ GB}$ cho mỗi biến tạm trên $10^9$ tham số `float32`).

<!--en:f841321d-->
- **Tại chỗ (`Z[:] = X + Y` hoặc `X += Y`):** Ghi thẳng vào vùng đệm hiện có (`id` không đổi). Hãy dùng cho bước cập nhật của bộ tối ưu, tuyệt đối không dùng trên các giá trị kích hoạt còn cần để tính gradient ngược.

<!--en:071fb042-->
::: {.slide title="Kiểm soát cấp phát bộ nhớ: biến khả biến so với tensor bất biến" only="tensorflow"}

<!--en:19590d36-2-->
[Hiệu quả bộ nhớ]{.kicker}

<!--en:d8d48069-->
- **`tf.Tensor` bất biến (`Y = Y + X` hoặc `X += Y`):** Cấp phát vùng đệm mới và gắn lại tên biến Python (`id` thay đổi).

<!--en:a24d3272-->
- **`tf.Variable` khả biến (`Z.assign(X + Y)`):** Cập nhật tại chỗ vùng đệm tham số huấn luyện mà không cấp phát bản sao thứ hai.

<!--en:c2b4ad60-->
::: {.slide title="Kiểm soát cấp phát bộ nhớ: mảng bất biến và tái sử dụng vùng đệm XLA" only="jax"}

<!--en:19590d36-3-->
[Hiệu quả bộ nhớ]{.kicker}

<!--en:b0429661-->
- Ở chế độ thực thi tức thời trong Python, cả `Y = Y + X` lẫn `X += Y` đều cấp phát một mảng JAX mới và gắn lại tên biến (`id` thay đổi).

<!--en:eb305b4f-->
- Bên trong **`@jax.jit`**, trình biên dịch XLA dung hợp các phép toán và tự động **hiến tặng/tái sử dụng vùng đệm đầu vào** ngay khi giá trị cũ không còn được dùng nữa.

<!--en:70aaa0df-->
::: {.slide title="Tương tác không sao chép với NumPy và số vô hướng Python" only="pytorch"}

<!--en:401c0022-->
[Cầu nối hệ sinh thái]{.kicker}

<!--en:a0f317d9-->
- **Dùng chung vùng đệm CPU (`X.numpy()` / `torch.from_numpy(A)`):** Chia sẻ cùng một vùng đệm RAM liên tiếp (**không sao chép**), nên sửa `A` cũng làm thay đổi `X` và `B`.

<!--en:d54609f6-->
- **Trích xuất số vô hướng (`.item()`, `float()`):** Chuyển một tensor 1 phần tử sang số Python (kích hoạt rào đồng bộ GPU–CPU, vì vậy chỉ nên ghi nhật ký định kỳ).

<!--en:16897b32-->
::: {.slide title="Vượt qua ranh giới framework–NumPy và trích xuất số vô hướng" only="mxnet,tensorflow"}

<!--en:401c0022-2-->
[Cầu nối hệ sinh thái]{.kicker}

<!--en:064f5956-->
- **Chuyển sang NumPy (`X.asnumpy()` / `X.numpy()`):** Sao chép vùng đệm sang một `ndarray` độc lập của NumPy để vẽ đồ thị, dùng với pandas hoặc SciPy (sửa `A` không làm ảnh hưởng `X` và `B`).

<!--en:0d9ad65e-->
- **Trích xuất số vô hướng (`.item()`, `float()`, `int()`):** Đưa một tensor 1 phần tử về số vô hướng Python (chờ các nhân GPU đang xếp hàng hoàn tất).

<!--en:ab9b3cc5-->
::: {.slide title="Góc nhìn NumPy chỉ đọc không sao chép và trích xuất số vô hướng trong JAX" only="jax"}

<!--en:401c0022-3-->
[Cầu nối hệ sinh thái]{.kicker}

<!--en:5dedeced-->
- **`jax.device_get(X)` / `np.asarray(X)`:** Chuyển mảng JAX sang `ndarray` của NumPy. Trên CPU thao tác này có thể dùng chung bộ nhớ, nên JAX đánh dấu góc nhìn NumPy là **chỉ đọc** để bảo toàn tính bất biến.

<!--en:95f44065-->
- **Trích xuất số vô hướng (`.item()`, `float()`, `int()`):** Đưa một mảng 1 phần tử về số Python (đồng bộ hóa máy chủ và thiết bị).

<!--en:a3bc587f-->
::: {.slide title="Tóm tắt: góc nhìn siêu dữ liệu so với cấp phát bộ nhớ"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:821bd817-->
| Phép toán | Ví dụ | Kích thước đầu ra | Hành vi bộ nhớ | Vai trò chính trong học sâu |

<!--en:d027a570-->
| **Đổi kích thước / trải phẳng** | `images.reshape(-1, 784)` | `(256, 784)` | **Góc nhìn** ($O(1)$ nếu liên tiếp) hoặc sao chép | Nối tensor không gian 4D sang các tầng tuyến tính 2D |

<!--en:e68a7ecb-->
| **Cắt lát / bước nhảy** | `images[:32]`, `X[1:3]` | `(32, 1, 28, 28)` | **Góc nhìn không sao chép** ($O(1)$) | Chia micro-batch, cắt ảnh, lấy mẫu con theo bước nhảy |

<!--en:52cb6a1e-->
| **Lan truyền** | `X + b` (`(3, 4) + (4,)`) | `(3, 4)` | **Bước nhảy ảo $= 0$** | Hệ số điều chỉnh theo kênh, chuẩn hóa theo batch |

<!--en:3a95cfc1-->
| **Gom chọn / mặt nạ** | `X[rows, cols]`, `X[mask]` | `(3,)`, `(k,)` | **Vùng đệm mới** (sao chép $O(k)$) | Xác suất log mục tiêu trong entropy chéo, lọc dữ liệu |

<!--en:e4936183-->
| **Ghép nối / xếp chồng** | `cat([X, Y], 0)`, `stack` | `(6, 4)`, `(2, 3, 4)` | **Vùng đệm mới** (sao chép $O(N)$) | Dung hợp đặc trưng (`axis=1`), lắp ghép minibatch |

<!--en:32b5a32e-->
| **Cập nhật tại chỗ** | `X += Y`, `Z[:] = X + Y` | Không đổi | **Tái sử dụng vùng đệm** | Bước cập nhật tham số bộ tối ưu ($W \leftarrow W - \eta \nabla \mathcal{L}$) |
