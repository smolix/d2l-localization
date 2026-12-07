<!--en:619d9ce6-->
# Ổn định số học và khởi tạo tham số

<!--en:6b4ccaff-->
Trong :numref:`sec_mlp-implementation`, việc khởi tạo mạng MLP một tầng ẩn với trọng số $\mathcal{N}(0, 0.01^2)$ khiến epoch đầu tiên diễn ra chậm chạp, nhưng mạng vẫn phục hồi được và đạt độ chính xác $87\%$. Chuyện gì sẽ xảy ra nếu ta xếp chồng *mười* tầng ẩn có độ rộng $256$ với cùng cách khởi tạo $\mathcal{N}(0, 0.01^2)$ đó? Sau mười epoch, hàm mất mát không hề nhúc nhích khỏi mức $\log 10 \approx 2.30$ và độ chính xác dậm chân ở mức đoán mò ngẫu nhiên $10\%$. Ngược lại, nếu ta khởi tạo trọng số theo $\mathcal{N}(0, 1)$, các giá trị kích hoạt và gradient sẽ phình to đến mức khổng lồ, và chỉ một bước cập nhật SGD duy nhất đã đẩy trọng số đi xa đến mức lượt truyền xuôi tiếp theo tràn số thành `inf` và `NaN`.

<!--en:638f0ea2-->
Như ta đã thấy trong :numref:`sec_backprop`, các giá trị kích hoạt chiều xuôi và gradient chiều ngược đều đi qua tích của $K$ ma trận trọng số và độ dốc xuyên suốt mạng $K$ tầng. Trừ phi mỗi tầng bảo toàn được phương sai tín hiệu bằng cách giữ hệ số nhân của nó xấp xỉ $1$, tín hiệu sẽ hoặc *tiêu biến* theo hàm mũ về không, hoặc *bùng nổ* theo hàm mũ ra vô cùng. Trong mục này, chúng ta định lượng sự lan truyền phương sai qua từng tầng, suy ra phương pháp khởi tạo *Xavier* và *He*, kiểm chứng chúng trên mạng MLP 10 tầng với Fashion-MNIST, đồng thời chứng minh vì sao trọng số ban đầu bắt buộc phải *ngẫu nhiên* để phá vỡ tính đối xứng hoán vị giữa các đơn vị ẩn.

<!--en:599549e0-->
## Tiêu biến và bùng nổ gradient

<!--en:c29aeb4a-->
### Tích qua các tầng

<!--en:8a30052a-->
Trong mạng MLP $K$ tầng với các tầng ẩn $\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}$ và $\mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$ có độ rộng $h$, công thức truy hồi ngược từ :numref:`sec_backprop` lan truyền gradient kích hoạt lùi xuống một tầng qua biểu thức

<!--en:b878e592-->
Khai triển :eqref:`eq_grad-step` từ tầng ẩn trên cùng $K - 1$ xuống tới tầng $k$ giúp biểu diễn gradient tại tầng $k$ dưới dạng tích của $K - 1 - k$ nhân tử ma trận–độ dốc:

<!--en:cdfd896b-->
Xét một mẫu đơn lẻ có vector hàng gradient tầng trên $\mathbf{g}'$ và vector hàng gradient tầng dưới $\mathbf{g}$ đi qua một tầng độ rộng $h$ có các trọng số $w_{ij}$ được rút độc lập cùng phân phối với kỳ vọng $0$ và phương sai $\tau^2$; khi đó mỗi tọa độ $g_i = \sum_{j=1}^h w_{ij}\,\phi'(z_j)\,g'_j$ có bình phương kỳ vọng (coi trọng số, độ dốc và gradient tầng trên xấp xỉ độc lập tại thời điểm khởi tạo) bằng

<!--en:d2d46673-->
Đi qua $t$ tầng, trung bình bình phương của gradient được nhân với $\big(h\,\tau^2\,\mathbb{E}[\phi'(z)^2]\big)^t$. Với các tiền kích hoạt đối xứng và hàm ReLU, $\phi'(z) \in \{0, 1\}$ nhận giá trị $1$ trong một nửa thời gian, nên $\mathbb{E}[\phi'(z)^2] = 1/2$ và hệ số nhân mỗi tầng là $\frac{1}{2}h\tau^2$. Tại độ rộng $h = 256$:

<!--en:f73d5832-->
- Với $\tau = 0.01$: hệ số nhân là $256 \times 10^{-4} / 2 = 0.0128$, nên sau $9$ bước truyền sẽ làm co trung bình bình phương của gradient đi $0.0128^9 \approx 10^{-17}$ lần (**tiêu biến gradient**).

<!--en:3e2701a1-->
- Với $\tau = 1$: hệ số nhân là $256 \times 1 / 2 = 128$, nên sau $9$ bước truyền sẽ thổi phồng trung bình bình phương của gradient lên $128^9 \approx 10^{19}$ lần (**bùng nổ gradient**).

<!--en:e8d8a418-->
- Với hàm kích hoạt sigmoid ($\sigma'(z) \leq 1/4$, kéo theo $\mathbb{E}[\sigma'(z)^2] \leq 1/16$): ngay cả khi $h\tau^2 = 1$, mỗi tầng vẫn làm co trung bình bình phương của gradient ít nhất $16$ lần (:cite:`bengio1994learning`).

<!--en:ca9168f5-->
Hãy kiểm chứng trực tiếp ba dự đoán này trên một mạng 10 tầng có độ rộng 256 ngay tại thời điểm khởi tạo bằng hàm `moments`:

<!--en:137fee9b-->
Ta so sánh ba thiết lập: ReLU với $\tau = 0.01$ (như trong
:numref:`sec_mlp-implementation`), ReLU với $\tau = 1$, và sigmoid với
$\tau^2 = 1/256$ (để $h\tau^2 = 1$, tách riêng sự suy giảm thuần túy do hàm kích hoạt).

<!--en:f8e3de8f-->
Trên trục tung thang logarit, cả ba đường cong đều là những đường thẳng có độ dốc khớp với hệ số nhân giải tích :eqref:`eq_grad-factor` ($10^{-17}$, $10^{19}$ và $5 \times 10^{-12}$ tại tầng 1).

<!--en:0e079cbe-->
## Khởi tạo tham số

<!--en:5c833bd7-->
### Khởi tạo Xavier

<!--en:77cbf842-->
Làm thế nào để chọn phương sai trọng số ban đầu $\tau^2$ sao cho hệ số nhân của mọi tầng đều bằng $1$? Xét một tầng tuyến tính $o_j = \sum_{i=1}^{n_{\textrm{in}}} x_i w_{ij}$ có $n_{\textrm{in}}$ đầu vào (*số đầu vào* của tầng) và $n_{\textrm{out}}$ đầu ra (*số đầu ra* của tầng), trong đó các trọng số $w_{ij}$ độc lập cùng phân phối với kỳ vọng $0$ và phương sai $\tau^2$, còn các đầu vào $x_i$ không tương quan với kỳ vọng $0$ và phương sai $\gamma^2$. Ở lượt truyền xuôi, ta có $\mathbb{E}[o_j] = 0$ và

<!--en:e5af2726-->
Để bảo toàn phương sai chiều xuôi qua tầng, ta cần $n_{\textrm{in}}\tau^2 = 1$. Theo :eqref:`eq_grad-factor` với độ dốc đơn vị, để bảo toàn phương sai gradient chiều ngược, ta lại cần $n_{\textrm{out}}\tau^2 = 1$. Khi $n_{\textrm{in}} \neq n_{\textrm{out}}$, *khởi tạo Xavier* (còn gọi là *khởi tạo Glorot*, :cite:`Glorot.Bengio.2010`) lấy trung bình cộng của số đầu vào và số đầu ra:

<!--en:ef2affa7-->
rút trọng số từ phân phối chuẩn $\mathcal{N}\!\left(0, \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}\right)$ hoặc từ phân phối đều có cùng phương sai trên đoạn $U\!\left(-\sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}},\, \sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}}\right)$. Khởi tạo Xavier là lựa chọn tiêu chuẩn cho các tầng tuyến tính và các hàm kích hoạt đối xứng qua gốc có độ dốc đơn vị như $\tanh$.

<!--en:f236de38-->
### Khởi tạo He

<!--en:14da1bfc-->
Đối với các tầng ReLU, việc gán bằng không toàn bộ nửa âm của một tiền kích hoạt đối xứng có kỳ vọng bằng không $z$ làm cắt giảm một nửa trung bình bình phương của nó: $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$. Vì đẳng thức $\mathbb{E}[o_j^2] = n_{\textrm{in}}\tau^2\,\mathbb{E}[x_i^2]$ vẫn đúng cho các trọng số độc lập có kỳ vọng bằng không ngay cả khi đầu vào $x_i = \mathrm{ReLU}(z_i)$ mang kỳ vọng dương, nên trung bình bình phương kích hoạt $v^{(k)} = \mathbb{E}[(h_i^{(k)})^2]$ biến thiên qua một tầng ReLU theo quy luật

<!--en:bd4df883-->
Do đó, để giữ $v^{(k)} = v^{(k-1)}$ không đổi theo độ sâu, ta cần nhân đôi phương sai trọng số:

<!--en:edd302ce-->
Đây là *khởi tạo He* (hay *khởi tạo Kaiming*, :cite:`He.Zhang.Ren.ea.2015`), lựa chọn mặc định cho các mạng ReLU (lưu ý rằng các tầng tiêu chuẩn trong nhiều framework thường mặc định dùng phương sai $1/(3n_{\textrm{in}})$, $1/n_{\textrm{in}}$ hoặc Xavier trừ phi người dùng chỉ định tường minh khởi tạo He).

<!--en:982ea333-->
### Kích hoạt, gradient và quá trình huấn luyện theo độ sâu

<!--en:9c31edf9-->
Trước hết, ta so sánh $\mathcal{N}(0, 0.01^2)$, Xavier ($\tau^2 = 1/256$) và He ($\tau^2 = 2/256$) trên phép đo thăm dò mạng ReLU tổng hợp 10 tầng `moments(*relu, ...)`:

<!--en:17810156-->
Hãy để ý cách $\mathcal{N}(0, 0.01^2)$ đè bẹp các giá trị kích hoạt ở tầng 10 xuống cỡ $\sim 10^{-19}$ và Xavier làm giảm một nửa trung bình bình phương kích hoạt qua mỗi tầng ReLU (còn khoảng $\sim 2^{-10} \approx 10^{-3}$ tại tầng 10), trong khi khởi tạo He giữ cả giá trị kích hoạt lẫn gradient ở quanh cỡ $O(1)$. Để thấy sự lan truyền phương sai này chi phối quá trình huấn luyện thực tế ra sao, bây giờ ta định nghĩa bộ phân loại ReLU 10 tầng ẩn `DeepMLP` được tham số hóa theo quy tắc độ lệch chuẩn từng tầng `std(n_in, n_out)`:

<!--en:679f4878-->
Cả ba lần chạy đều dùng chung một kiến trúc và bộ siêu tham số y hệt nhau,
chỉ thay đổi hàm `std(n_in, n_out)`. Ta hãy so sánh các đường cong huấn luyện và
độ chính xác kiểm định cuối cùng của chúng.

<!--en:afdfdcfb-->
Hãy xem các đường cong huấn luyện qua 10 epoch bám sát phân tích phương sai của ta đến mức nào:

<!--en:2eb8e19b-->
- Dưới $\mathcal{N}(0, 0.01^2)$, các giá trị kích hoạt ở tầng 10 ($\sim 10^{-19}$) và gradient ở tầng 1 ($\sim 10^{-17}$) tiêu biến hoàn toàn, khiến mất mát huấn luyện đóng băng tại $\log 10 \approx 2.30$ và độ chính xác kiểm định dừng ở $10\%$.

<!--en:d6e96f7a-->
- Dưới khởi tạo Xavier, việc mất đi hệ số $2$ sau mỗi tầng ReLU làm co nhỏ tín hiệu đi $2^{-10} \approx 10^{-3}$ lần, gây ra epoch đầu tiên chậm hơn trước khi quá trình huấn luyện phục hồi lên mức độ chính xác trên $80\%$.

<!--en:77545992-->
- Dưới khởi tạo He, cả giá trị kích hoạt lẫn gradient đều duy trì quanh cỡ bậc $1$ qua cả 10 tầng và hàm mất mát huấn luyện giảm mượt mà ngay từ epoch đầu tiên.

<!--en:54c68d86-->
Tuy vậy, khởi tạo chưa phải là toàn bộ lời giải cho độ sâu. Lập luận phương sai ở trên chỉ mô tả mạng tại bước $0$: một khi SGD đã dịch chuyển các trọng số, không còn gì tự động giữ cho nhân tử mỗi tầng trong :eqref:`eq_grad-factor` nằm gần $1$ nữa. Vì thế, các mạng có hàng chục hay hàng trăm tầng phải dựa vào những cơ chế tác động xuyên suốt quá trình huấn luyện. Các tầng chuẩn hóa (:numref:`sec_batch_norm`) co giãn lại giá trị kích hoạt ở mỗi bước, các kết nối tắt phần dư (:numref:`sec_resnet`) mở cho tín hiệu và gradient một đường vòng qua từng tầng, còn kỹ thuật gọt gradient (:numref:`sec_rnn`) chặn trần những đợt bùng nổ gradient đột xuất. Một phép khởi tạo tốt giúp quá trình huấn luyện cất bước, còn những cơ chế trên giữ cho tín hiệu luôn ở thang đo hợp lý về sau.

<!--en:e65a6e87-->
## Tính đối xứng giữa các đơn vị ẩn

<!--en:44ae8e55-->
Vì sao trọng số ban đầu bắt buộc phải *ngẫu nhiên* thay vì gán mọi phần tử của $\mathbf{W}^{(1)}$ bằng hằng số tất định $c = \sqrt{2 / n_{\textrm{in}}}$? Lý do là các đơn vị ẩn trong cùng một tầng có tính đối xứng hoán vị: nếu tất cả các cột của $\mathbf{W}^{(1)}$ xuất phát giống hệt nhau (và tất cả các hàng của $\mathbf{W}^{(2)}$ cũng xuất phát giống hệt nhau), thì mọi đơn vị ẩn đều tính ra cùng một giá trị kích hoạt chiều xuôi, nhận về cùng một gradient chiều ngược và thực hiện cùng một bước cập nhật SGD mãi mãi, làm một tầng 256 đơn vị suy biến thành một nơ-ron hiệu dụng duy nhất. Ta hãy kiểm chứng trên một tầng 16 đơn vị rằng trọng số hằng được co giãn theo He cho ra các cột gradient giống hệt nhau (chênh lệch `0.00` giữa các đơn vị), trong khi trọng số ngẫu nhiên theo thang He mang lại cho mỗi đơn vị một hướng gradient riêng biệt:

<!--en:30ac03ff-->
## Tóm tắt

<!--en:a3dd97c5-->
Xuyên suốt mạng MLP $K$ tầng có độ rộng $h$ và phương sai trọng số ban đầu $\tau^2$, mỗi tầng nhân trung bình bình phương của kích hoạt và gradient với hệ số xấp xỉ $h\tau^2\,\mathbb{E}[\phi'(z)^2]$, khiến tín hiệu tiêu biến hoặc bùng nổ theo hàm mũ cùng độ sâu trừ phi hệ số đó nằm sát $1$. Khởi tạo Xavier đặt $\tau^2 = 2/(n_{\textrm{in}} + n_{\textrm{out}})$ để cân bằng phương sai chiều xuôi và chiều ngược trong các tầng tuyến tính và $\tanh$, trong khi khởi tạo He nhân đôi phương sai lên $\tau^2 = 2/n_{\textrm{in}}$ để bù lại việc hàm ReLU triệt tiêu nửa trục âm, cho phép các mạng ReLU sâu huấn luyện trơn tru ngay từ epoch đầu tiên. Vì các đơn vị ẩn trong cùng một tầng có tính đối xứng hoán vị, các trọng số cũng phải được rút ngẫu nhiên độc lập thay vì gán bằng hằng số; bằng không, mọi đơn vị sẽ nhận cùng gradient và cập nhật giống hệt nhau trong suốt quá trình huấn luyện. Sau bước $0$, các kiến trúc sâu hơn kết hợp khởi tạo bảo toàn phương sai với các tầng chuẩn hóa và kết nối tắt phần dư để giữ tín hiệu luôn có thang đo tốt khi trọng số thay đổi.

<!--en:2294243a-->
## Bài tập

<!--en:48c5c491-->
1. **Cận chuẩn phổ.** Với một mẫu đơn lẻ được viết dưới dạng vector
   cột, bước truyền :eqref:`eq_grad-step` nhân gradient
   $\mathbf{g}'$ phía trên tầng $k$ với ma trận
   $\mathbf{M}^{(k)} = \mathbf{W}^{(k)} \operatorname{diag}\bigl(\phi'(\mathbf{z}^{(k)})\bigr)$,
   trong đó $\operatorname{diag}(\cdot)$ đặt các phần tử của một vector lên đường
   chéo chính của một ma trận có các phần tử còn lại bằng không, nên gradient trong
   :eqref:`eq_grad-product` là tích của $K - 1 - k$ ma trận như vậy nhân với
   gradient ở tầng trên cùng. Chuẩn phổ (giá trị kỳ dị lớn nhất)
   có tính dưới nhân tính:
   $\|\mathbf{A}\mathbf{B}\|_2 \le \|\mathbf{A}\|_2 \|\mathbf{B}\|_2$.
    1. Hãy chứng minh tính dưới nhân tính từ định nghĩa
       $\|\mathbf{A}\|_2 = \max_{\mathbf{x} \neq 0} \|\mathbf{A}\mathbf{x}\| / \|\mathbf{x}\|$.
    1. Hãy dùng tính chất đó để chặn trên chuẩn của gradient theo chuẩn
       $\|\mathbf{M}^{(k)}\|_2$ của các nhân tử. Điều kiện nào trên các
       chuẩn này giữ cho cận trên không tăng theo cấp số nhân cùng độ sâu?
    1. Cận này chỉ là một cận trên. Hãy giải thích vì sao điều kiện ở
       ý trước loại trừ được hiện tượng bùng nổ gradient nhưng không ngăn được tiêu biến gradient,
       đồng thời chỉ ra hai ma trận cỡ $2 \times 2$ thỏa mãn dấu bằng của điều kiện
       nhưng tích của chúng lại có chuẩn phổ nhỏ hơn hẳn
       một.

<!--en:4e3099cf-->
1. **Các đối xứng khác.** Hoán vị các đơn vị ẩn không phải là phép đổi
   tham số duy nhất giữ nguyên hàm số của một mạng MLP. Xét một
   mạng MLP một tầng ẩn trong đó đơn vị ẩn $j$ có vector trọng số đi vào
   $\mathbf{w}_j$, hệ số điều chỉnh $b_j$ và vector trọng số đi ra $\mathbf{v}_j$.
    1. Hãy chứng minh rằng $\textrm{ReLU}(\alpha z) = \alpha\, \textrm{ReLU}(z)$ với
       $\alpha > 0$. Hãy dùng đồng nhất thức này để chỉ ra rằng việc thay
       $(\mathbf{w}_j, b_j, \mathbf{v}_j)$ bằng
       $(\alpha \mathbf{w}_j, \alpha b_j, \mathbf{v}_j / \alpha)$ giữ nguyên
       hàm số của mạng ReLU.
    1. Hãy tìm một phép biến đổi trên các tham số của một đơn vị ẩn đơn lẻ sao cho
       hàm số của mạng $\tanh$ không đổi.
    1. Các đơn vị ẩn giống hệt nhau là một điểm bất động của phép hoán vị, và
       thuật toán hạ gradient xuất phát tại điểm bất động đó sẽ ở nguyên tại đó. Hãy tìm bộ
       tham số của một đơn vị được giữ bất biến qua phép biến đổi ở ý trước.
       Sau đó hãy chứng minh rằng nếu toàn bộ trọng số và hệ số điều chỉnh của một
       mạng $\tanh$ đều được khởi tạo bằng không, thì hạ gradient chỉ làm thay đổi
       duy nhất hệ số điều chỉnh ở tầng đầu ra tại mọi bước.

    *Phỏng theo Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    các Bài toán 3.5, 4.3 và 7.15.*

<!--en:baee39dd-->
1. **Số đầu vào so với trung bình số đầu vào và đầu ra.** Theo
   :citet:`He.Zhang.Ren.ea.2015`, xét một mạng tuyến tính gồm $K$ tầng,
   trong đó tầng $k$ ánh xạ $n_{k-1}$ đầu vào sang $n_k$ đầu ra và rút
   trọng số với phương sai $\tau_k^2$. Theo phép tính tại
   :numref:`subsec_xavier`, tầng $k$ nhân phương sai tín hiệu chiều xuôi
   với $n_{k-1}\tau_k^2$ và phương sai tín hiệu chiều ngược với
   $n_k\tau_k^2$.
    1. Đặt $\tau_k^2 = 1/n_{k-1}$ ở mọi tầng. Hãy chứng minh rằng phương sai chiều xuôi
       được bảo toàn còn phương sai chiều ngược thay đổi theo
       hệ số tổng cộng $n_K / n_0$ ở mọi độ sâu.
    1. Giả sử độ rộng các tầng luân phiên theo dãy $100, 400, 100, 400, \ldots$ và dùng
       khởi tạo Xavier ở mọi tầng. Hãy tính hệ số mà một cặp tầng
       $100 \to 400 \to 100$ nhân vào phương sai chiều xuôi, cùng
       hệ số tổng cộng sau 50 cặp tầng như vậy.
    1. Trong hai quy tắc trên, quy tắc nào giữ được cả hai phương sai nằm trong một
       hệ số không phụ thuộc vào độ sâu so với giá trị ban đầu cho mọi dãy
       độ rộng?

<!--en:6086de9e-->
1. **Phương sai dưới hàm ReLU.** ● Phép biến đổi trong :numref:`subsec_he_init`
   theo dõi trung bình bình phương $\mathbb{E}[\textrm{ReLU}(z)^2]$ thay vì phương sai,
   bởi vì tiền kích hoạt của tầng kế tiếp $o = \sum_i x_i w_i$, với đầu vào $x_i = \textrm{ReLU}(z_i)$ và
   các trọng số độc lập có kỳ vọng bằng không, thỏa mãn
   $\textrm{Var}[o] = n_\textrm{in}\tau^2 \mathbb{E}[x_i^2]$ bất kể kỳ vọng của
   $x_i$ bằng bao nhiêu.
    1. Với $z \sim \mathcal{N}(0, \nu^2)$, hãy tính $\mathbb{E}[\textrm{ReLU}(z)]$ và
       $\textrm{Var}[\textrm{ReLU}(z)]$, rồi chứng minh rằng phương sai này bằng
       $\left(\tfrac{1}{2} - \tfrac{1}{2\pi}\right)\nu^2$ chứ không phải
       $\tfrac{1}{2}\nu^2$.
    1. Một lối tắt dễ mắc sai lầm là thay $\textrm{Var}[x_i]$ cho $\mathbb{E}[x_i^2]$ trong
       phép tính kiểu Xavier. Hãy chỉ ra rằng lối tắt này dẫn đến công thức
       $\tau^2 = 2 / \bigl(n_\textrm{in}(1 - 1/\pi)\bigr)$ thay vì
       $2/n_\textrm{in}$. Hãy tính hệ số thực sự mà mỗi tầng ReLU
       khởi tạo theo cách đó nhân vào trung bình bình phương, cùng tổng
       hệ số tích lũy qua năm mươi tầng.

<!--en:88cff96b-->
1. [code] **Mạng tanh.** ● Hãy lặp lại phép đo trong
   :numref:`subsec_variance_propagation` khi thay ReLU bằng $\tanh$, sử dụng
   khởi tạo Xavier với năm mươi tầng. Khi đó mỗi tầng ánh xạ trung bình bình phương
   $m$ của đầu vào sang $m' = \mathbb{E}[\tanh(z)^2]$, trong đó $z$ xấp xỉ tuân theo
   $\mathcal{N}(0, m)$.
    1. Hãy dùng xấp xỉ $\tanh(z)^2 \approx z^2 - \tfrac{2}{3}z^4$ khi $z$ nhỏ để chỉ ra
       rằng $m' \approx m - 2m^2$. Qua nhiều tầng, trung bình bình phương sẽ
       giữ nguyên không đổi, suy giảm theo cấp số nhân hay suy giảm chậm hơn? Hãy chứng minh rằng
       trung bình bình phương tại tầng $k$ xấp xỉ bằng $1/(2k)$ khi $k$ lớn.
    1. Hãy kiểm tra dự đoán trên bằng cách vẽ đồ thị trung bình bình phương đo được theo
       chỉ số tầng trên hai trục thang logarit. Chuyện gì xảy ra với gradient?

<!--en:8491e425-->
[Thảo luận](https://d2l.discourse.group/t/103)

<!--en:8a1e9085-->
[Thảo luận](https://d2l.discourse.group/t/104)

<!--en:343f3bc1-->
[Thảo luận](https://d2l.discourse.group/t/235)

<!--en:cf9d931e-->
[Thảo luận](https://d2l.discourse.group/t/17986)

<!--en:1e42f171-->
Ổn định số học và khởi tạo bảo toàn phương sai<br>**tích tiêu biến và bùng nổ · co giãn phương sai từng tầng · khởi tạo Xavier và He · phá vỡ đối xứng**

<!--en:36794125-->
::: {.slide title="Vì sao mạng MLP 10 tầng thất bại với N(0, 0.01²) hoặc N(0, 1)"}

<!--en:c58ff381-->
[Nút thắt theo độ sâu]{.kicker}

<!--en:34852d63-->
- **Quá nhỏ ($\mathcal{N}(0, 0.01^2)$):** Qua $9$ bước truyền ẩn có độ rộng $h = 256$, trung bình bình phương của gradient co lại $10^{-17}$ lần, khiến mất mát đóng băng tại $\log 10 \approx 2.30$ ($10\%$ đoán ngẫu nhiên).

<!--en:7f9873eb-->
- **Quá lớn ($\mathcal{N}(0, 1)$):** Qua $9$ bước truyền, trung bình bình phương của gradient bùng nổ tới $10^{19}$ lần; các mạng sâu hơn làm tràn kiểu `float32` vượt ngưỡng $3.4 \times 10^{38}$ thành `inf`/`NaN` ngay ở bước $1$.

<!--en:6afdc5ed-->
- **Nguyên lý bảo toàn phương sai:** Cả giá trị kích hoạt chiều xuôi lẫn gradient chiều ngược đều phải duy trì phương sai cỡ $O(1)$ qua mọi tầng ngay từ bước $0$.

<!--en:63fbf695-->
::: {.slide title="Gradient chiều ngược là tích của các ma trận qua từng tầng"}

<!--en:afa11a40-->
[Các tích tiêu biến và bùng nổ]{.kicker}

<!--en:28b55daf-->
- **Tích ma trận theo độ sâu:** Khai triển từ tầng $K-1$ xuống tầng $k$ nhân liên tiếp $t = K - 1 - k$ toán tử ma trận–độ dốc $\odot\,\phi'(\mathbf{Z}^{(l)})\mathbf{W}^{(l)\top}$.

<!--en:94c763b1-->
- **Độ nhạy hàm mũ:** Chỉ một độ lệch $10\%$ ở mỗi tầng khi tích lũy qua $50$ tầng cũng thành $0.9^{50} \approx 0.005$ (tiêu biến) hoặc $1.1^{50} \approx 117$ (bùng nổ).

<!--en:0a6509db-->
::: {.slide title="Hệ số nhân phương sai gradient mỗi tầng: hτ²𝔼[φ′(z)²]"}

<!--en:e56c9270-->
[Co giãn phương sai giải tích]{.kicker}

<!--en:7fd2d082-->
- **ReLU ($\mathbb{E}[\phi'(z)^2] = 1/2$):** Tại $h = 256$, chọn $\tau = 0.01$ sẽ nhân phương sai với $0.0128\times$ mỗi tầng ($10^{-17}$ sau $9$ bước truyền), còn $\tau = 1$ nhân với $128\times$ ($10^{19}$ sau $9$ bước truyền).

<!--en:220b0a96-->
- **Sigmoid ($\mathbb{E}[\sigma'(z)^2] \le 1/16$):** Ngay cả khi $h\tau^2 = 1$, phương sai vẫn co lại ít nhất $16\times$ mỗi tầng ($\le 1.5 \times 10^{-11}$ sau $9$ bước truyền).

<!--en:c5fffff4-->
::: {.slide title="Kiểm chứng thực nghiệm qua 10 tầng"}

<!--en:94c7300a-->
[Đo lường tiêu biến và bùng nổ gradient]{.kicker}

<!--en:af5e246f-->
- **Thiết lập:** Trung bình bình phương của kích hoạt và gradient trên mạng 10 tầng, độ rộng 256 tại thời điểm khởi tạo cho ba chế độ khảo sát.

<!--en:4a136dca-->
- **Đường hàm mũ chính xác trên trục log:** Mỗi tầng nhân trung bình bình phương với một hệ số hằng định, tạo thành các đường thẳng trên đồ thị bán logarit.

<!--en:f3871358-->
- **Dự đoán lý thuyết so với giá trị đo tại tầng 1:**
  - ReLU, $\tau = 0.01$: $\sim 10^{-17}$ (tiêu biến)
  - ReLU, $\tau = 1$: $\sim 10^{19}$ (bùng nổ)
  - Sigmoid, $\tau = 1/16$: $\sim 5 \times 10^{-12}$

<!--en:edaf5129-->
::: {.slide title="Vì sao sigmoid vẫn tiêu biến ngay cả khi đã co giãn trọng số"}

<!--en:9c46fa1f-->
[Cơ chế tiêu biến và bùng nổ]{.kicker}

<!--en:81af88af-->
- **Nghịch lý Catch-22 của sigmoid:** Vì $\sigma'(z) \le 1/4$, đặt $h\tau^2 = 1$ làm chia phương sai gradient cho $\ge 16$ ở mỗi tầng, còn nếu thổi phồng trọng số ($h\tau^2 \ge 16$) sẽ đẩy tiền kích hoạt $z$ ra hai đuôi bão hòa ($|z| \gg 3$), nơi $\sigma'(z) \to 0$ còn nhanh hơn nữa.

<!--en:5ba738db-->
- **Bùng nổ gradient phá hỏng điều kiện cỡ bước:** Khi gradient ở tầng 1 lớn gấp $10^9\times$ gradient ở tầng 10, không một tốc độ học $\eta$ đơn lẻ nào huấn luyện được đồng thời cả hai tầng.

<!--en:0cc72979-->
::: {.slide title="Cân bằng phương sai xuôi và ngược: khởi tạo Xavier"}

<!--en:76c01ec8-->
[Khởi tạo Xavier (Glorot)]{.kicker}

<!--en:2aecfc5e-->
- **Tiêu chuẩn bảo toàn kép:** Bảo toàn phương sai chiều xuôi đòi hỏi $n_{\textrm{in}}\tau^2 = 1$; bảo toàn phương sai gradient chiều ngược đòi hỏi $n_{\textrm{out}}\tau^2 = 1$.

<!--en:2cbfd82c-->
- **Thỏa hiệp Xavier (Glorot và Bengio, 2010):** Lấy trung bình cộng số đầu vào và số đầu ra $\frac{1}{2}(n_{\textrm{in}} + n_{\textrm{out}})\tau^2 = 1 \implies \tau^2 = \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$.

<!--en:ef375c98-->
::: {.slide title="Khởi tạo He (Kaiming) cho mạng ReLU"}

<!--en:c732d6f8-->
[Khởi tạo He]{.kicker}

<!--en:75161159-->
- **ReLU cắt đôi mômen bậc hai:** Triệt tiêu nửa âm của một tiền kích hoạt đối xứng có kỳ vọng bằng không $z$ cho ta $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$.

<!--en:c6f37b02-->
- **Quy tắc He / Kaiming (He và cộng sự, 2015):** Nhân đôi phương sai trọng số lên $\tau^2 = 2 / n_{\textrm{in}}$ để $\frac{1}{2}n_{\textrm{in}}\tau^2 = 1$ luôn thỏa mãn qua các khối ReLU sâu tùy ý.

<!--en:822722b9-->
::: {.slide title="Phương sai kích hoạt đo được qua 10 tầng ReLU"}

<!--en:df02c2d8-->
[Xavier so với He theo độ sâu]{.kicker}

<!--en:607b82f1-->
- **Thiết lập:** 10 tầng ReLU có độ rộng $h = 256$ dưới ba phép khởi tạo; Xavier và He chênh nhau một hệ số 2 ở mỗi tầng.

<!--en:178ca3f1-->
- **$\mathcal{N}(0, 0.01^2)$:** Sụp đổ xuống cỡ $\sim 10^{-19}$ tại tầng 10.

<!--en:3c42d7f9-->
- **Xavier ($\tau^2 = 1/h$):** Mất đi thừa số $1/2$ sau mỗi tầng ReLU, suy giảm $2^{-10} \approx 10^{-3}$ lần qua 10 tầng.

<!--en:998fed5d-->
- **He ($\tau^2 = 2/h$):** Giữ cả trung bình bình phương kích hoạt lẫn trung bình bình phương gradient chiều ngược quanh mức $1$, chỉ dao động trong khoảng hệ số $2$, xuyên suốt cả 10 tầng.

<!--en:b2b0a80f-->
::: {.slide title="Xây dựng mạng DeepMLP 10 tầng tham số hóa"}

<!--en:58b892f1-->
[Xây dựng mạng sâu]{.kicker}

<!--en:396523d9-->
Để kiểm tra xem thang trọng số ban đầu quyết định khả năng huấn luyện ra sao, lớp `DeepMLP(std, lr, depth=10, width=256)` xếp chồng $10$ tầng ẩn ReLU ($784 \to 256 \times 10 \to 10$) và khởi tạo trọng số mỗi tầng theo độ lệch chuẩn `std(n_in, n_out)`:

<!--en:0c33c1bf-->
::: {.slide title="Huấn luyện mạng MLP 10 tầng trên Fashion-MNIST"}

<!--en:e1f62e58-->
[Tác động lên huấn luyện thực tế]{.kicker}

<!--en:ff060616-->
- **Thiết lập:** Mạng `DeepMLP` ReLU 10 tầng ẩn ($784 \to 256 \times 10 \to 10$), huấn luyện 10 epoch trên Fashion-MNIST với $\eta = 0.05$.

<!--en:a37fd9a7-->
- **$\mathcal{N}(0, 0.01^2)$:** Hoàn toàn không thể huấn luyện – mất mát nằm ngang tại $\log 10 \approx 2.30$ ($10\%$ độ chính xác).

<!--en:e075bf74-->
- **Xavier:** Khởi đầu chậm ở epoch 1 (do suy giảm tín hiệu $2^{-10}$) trước khi phục hồi lên trên mức $80\%$ độ chính xác.

<!--en:da1becf4-->
- **Khởi tạo He:** Giảm mạnh mất mát huấn luyện ngay từ epoch 1 và đạt độ chính xác kiểm định $85$–$87\%$ một cách trơn tru.

<!--en:9cec53a9-->
::: {.slide title="Lưu ý: bộ khởi tạo mặc định của framework hiếm khi là He" only="pytorch"}

<!--en:81d0cf5f-->
[Cạm bẫy mặc định của framework]{.kicker}

<!--en:0b5ea8d0-->
Các tầng tuyến tính tiêu chuẩn của framework *không* mặc định dùng khởi tạo He – để nguyên cấu hình mặc định trong một khối ReLU thuần túy nhiều tầng sẽ gây suy giảm tín hiệu lũy tiến:

<!--en:70fe5b9b-->
| Tầng của framework | Phân phối mặc định tích hợp sẵn | Phương sai trọng số $\tau^2$ | Hệ số nhân ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:d41ca2ae-->
| **PyTorch** `nn.Linear` | $U(-1/\sqrt{n_{\textrm{in}}}, 1/\sqrt{n_{\textrm{in}}})$ | $\frac{1}{3 n_{\textrm{in}}}$ | $\frac{1}{6} \approx 0.167$ mỗi tầng |

<!--en:a176ba22-->
| **Chuẩn He tường minh** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ mỗi tầng** |

<!--en:af974185-->
::: {.slide title="Lưu ý: bộ khởi tạo mặc định của framework hiếm khi là He" only="tensorflow"}

<!--en:81d0cf5f-2-->
[Cạm bẫy mặc định của framework]{.kicker}

<!--en:0b5ea8d0-2-->
Các tầng tuyến tính tiêu chuẩn của framework *không* mặc định dùng khởi tạo He – để nguyên cấu hình mặc định trong một khối ReLU thuần túy nhiều tầng sẽ gây suy giảm tín hiệu lũy tiến:

<!--en:70fe5b9b-2-->
| Tầng của framework | Phân phối mặc định tích hợp sẵn | Phương sai trọng số $\tau^2$ | Hệ số nhân ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:99c8d8d8-->
| **TensorFlow** `Dense` | Phân phối đều Glorot ($n_{\textrm{in}} = n_{\textrm{out}} = h$) | $\frac{1}{n_{\textrm{in}}}$ | $\frac{1}{2} = 0.500$ mỗi tầng |

<!--en:a176ba22-2-->
| **Chuẩn He tường minh** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ mỗi tầng** |

<!--en:d45ea19f-->
::: {.slide title="Lưu ý: bộ khởi tạo mặc định của framework hiếm khi là He" only="jax"}

<!--en:81d0cf5f-3-->
[Cạm bẫy mặc định của framework]{.kicker}

<!--en:0b5ea8d0-3-->
Các tầng tuyến tính tiêu chuẩn của framework *không* mặc định dùng khởi tạo He – để nguyên cấu hình mặc định trong một khối ReLU thuần túy nhiều tầng sẽ gây suy giảm tín hiệu lũy tiến:

<!--en:70fe5b9b-3-->
| Tầng của framework | Phân phối mặc định tích hợp sẵn | Phương sai trọng số $\tau^2$ | Hệ số nhân ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:395606e2-->
| **JAX / Flax** `nnx.Linear` | Phân phối chuẩn LeCun $\mathcal{N}(0, 1/n_{\textrm{in}})$ | $\frac{1}{n_{\textrm{in}}}$ | $\frac{1}{2} = 0.500$ mỗi tầng |

<!--en:a176ba22-3-->
| **Chuẩn He tường minh** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ mỗi tầng** |

<!--en:7188d439-->
::: {.slide title="Lưu ý: bộ khởi tạo mặc định của framework hiếm khi là He" only="mxnet"}

<!--en:81d0cf5f-4-->
[Cạm bẫy mặc định của framework]{.kicker}

<!--en:0b5ea8d0-4-->
Các tầng tuyến tính tiêu chuẩn của framework *không* mặc định dùng khởi tạo He – để nguyên cấu hình mặc định trong một khối ReLU thuần túy nhiều tầng sẽ gây suy giảm tín hiệu lũy tiến:

<!--en:70fe5b9b-4-->
| Tầng của framework | Phân phối mặc định tích hợp sẵn | Phương sai trọng số $\tau^2$ | Hệ số nhân ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:5f412ff8-->
| **MXNet** `nn.Dense` | Phân phối đều $U(-0.07, 0.07)$ | $\frac{0.07^2}{3} \approx 0.00163$ | $\approx 0.209$ mỗi tầng |

<!--en:a176ba22-4-->
| **Chuẩn He tường minh** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ mỗi tầng** |

<!--en:51a32fc7-->
::: {.slide title="Phá vỡ đối xứng: vì sao trọng số không thể là hằng số"}

<!--en:2eb43f08-->
[Đối xứng hoán vị]{.kicker}

<!--en:68a045b5-->
Vì sao không khởi tạo tất định mọi phần tử của $\mathbf{W}^{(1)}$ bằng hằng số $c = \sqrt{2/n_{\textrm{in}}}$, vốn có trung bình bình phương khớp chính xác với quy tắc He là $c^2 = 2/n_{\textrm{in}}$?

<!--en:05f80feb-->
- **Bất biến hoán vị:** Đầu ra của mạng MLP không đổi nếu ta hoán vị các cột của $\mathbf{W}^{(1)}$ đồng thời với các hàng tương ứng của $\mathbf{W}^{(2)}$.

<!--en:cdd4e784-->
- **Điểm bất động tất định của SGD:** Nếu mọi cột của $\mathbf{W}^{(1)}$ xuất phát giống nhau ($c$) và mọi hàng của $\mathbf{W}^{(2)}$ xuất phát giống nhau ($c_{\textrm{out}}$), tất cả các đơn vị ẩn đều nhận cùng một gradient (độ lệch `0.00` ở trên) và mãi mãi giống hệt nhau, làm độ rộng $h$ suy biến chỉ còn $1$ đơn vị hiệu dụng.

<!--en:e0e6ac62-->
::: {.slide title="Những gì riêng khởi tạo không thể khắc phục trong lúc huấn luyện"}

<!--en:62517a61-->
[Giới hạn của khởi tạo]{.kicker}

<!--en:afea9464-->
- **Trôi tương quan sau bước 1:** Công thức $\mathrm{Var}[o_j] = n_{\textrm{in}}\tau^2\gamma^2$ giả định trọng số và đầu vào độc lập tại bước $0$; một khi SGD cập nhật $\mathbf{W}^{(k)}$, hệ số khuếch đại mỗi tầng có thể trôi xa khỏi $1$.

<!--en:5864a9b8-->
- **Đối xứng co giãn của ReLU:** Vì $\mathrm{ReLU}(\alpha z) = \alpha\,\mathrm{ReLU}(z)$ với $\alpha > 0$, nhân trọng số đi vào với $\alpha$ và trọng số đi ra với $1/\alpha$ giữ nguyên hàm số nhưng làm biến dạng chuẩn gradient.

<!--en:720b02ec-->
- **Các cơ chế ổn định kiến trúc sâu ($K \ge 50$):** Kết hợp khởi tạo He/Xavier với **BatchNorm / LayerNorm** và **kết nối tắt phần dư**.

<!--en:d3f14a32-->
::: {.slide title="Kiểm tra khái niệm: thang khởi tạo và tính đối xứng"}

<!--en:ffcb46a8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:603c9650-->
Hãy kiểm tra mức độ hiểu biết của bạn về sự lan truyền phương sai và cơ chế phá vỡ đối xứng:

<!--en:8f97d295-->
1. **Tính thang khởi tạo He:** Với tầng đầu tiên của mạng MLP dùng ReLU trên Fashion-MNIST ($n_{\textrm{in}} = 784 \to n_{\textrm{out}} = 256$), phương pháp Xavier và He quy định độ lệch chuẩn trọng số $\tau$ bằng bao nhiêu?

<!--en:0979bfea-->
2. **Khởi tạo cho Leaky ReLU:** Giả sử một tầng ẩn dùng Leaky ReLU $\phi(z) = \max(z, \alpha z)$ với $\alpha = 0.1$. Với tiền kích hoạt đối xứng có kỳ vọng bằng không $z$, giá trị $\mathbb{E}[\phi'(z)^2]$ bằng bao nhiêu và phương sai trọng số $\tau^2$ nào sẽ bảo toàn trung bình bình phương?

<!--en:b0dab5ba-->
3. **Phá vỡ đối xứng bằng hệ số điều chỉnh:** Nếu mọi trọng số đều xuất phát bằng không ($\mathbf{W}^{(1)} = \mathbf{0}, \mathbf{W}^{(2)} = \mathbf{0}$), liệu việc khởi tạo $\mathbf{b}^{(1)}$ bằng các số ngẫu nhiên phân biệt có phá vỡ được tính đối xứng giữa các đơn vị ẩn ở bước 1 hay không?

<!--en:557b98b6-->
**Đáp án:**

<!--en:9e4a8204-->
1. **Giá trị $\tau$ ở tầng thứ nhất:** Xavier cho $\tau = \sqrt{2/(784 + 256)} = \sqrt{2/1040} \approx 0.0439$; He cho $\tau = \sqrt{2/784} = 1/19.8 \approx 0.0505$ (lớn gấp $5\times$ so với $0.01$).

<!--en:5ea0a7f4-->
2. **Leaky ReLU:** Ta có $\phi'(z)^2 = 1$ khi $z > 0$ (xác suất $1/2$) và bằng $\alpha^2$ khi $z < 0$ (xác suất $1/2$), do đó $\mathbb{E}[\phi'(z)^2] = \frac{1 + \alpha^2}{2}$ và $\tau^2 = \frac{2}{(1 + \alpha^2)n_{\textrm{in}}}$.

<!--en:3e6d2b8c-->
3. **Trọng số bằng không:** Nếu $\mathbf{W}^{(2)} = \mathbf{0}$ thì $\partial L / \partial \mathbf{H} = (\partial L / \partial \mathbf{O})\mathbf{W}^{(2)\top} = \mathbf{0}$, kéo theo $\partial L / \partial \mathbf{W}^{(1)} = \mathbf{0}$ cho *mọi* đơn vị ẩn ở bước 1 bất kể $\mathbf{b}^{(1)}$ nhận giá trị gì. Khởi tạo trọng số ngẫu nhiên là điều bắt buộc.

<!--en:236a66ff-->
::: {.slide title="Tóm tắt: ổn định số học và khởi tạo tham số"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:07434fe5-->
| Phương pháp khởi tạo / chế độ | Phương sai trọng số $\tau^2$ | Hệ số nhân mỗi tầng ($\text{ReLU}$) | Độ co giãn tín hiệu qua 10 tầng | Vai trò và hành vi trong học sâu |

<!--en:13dee1ec-->
| **Cố định nhỏ $\mathcal{N}(0, 0.01^2)$** | $10^{-4}$ | $\frac{1}{2}h(10^{-4}) = 0.0128$ | $\sim 10^{-17}$ (tiêu biến) | Làm đóng băng các tầng đầu; mạng MLP 10 tầng kẹt tại $\log 10$ |

<!--en:ecd409c2-->
| **Cố định lớn $\mathcal{N}(0, 1)$** | $1$ | $\frac{1}{2}h(1) = 128$ | $\sim 10^{19}$ (bùng nổ) | Gây tràn kiểu `float32` thành `inf`/`NaN` hoặc làm mất ổn định SGD |

<!--en:a5df54e8-->
| **Sigmoid ($\sigma(z)$)** | $1/n_{\textrm{in}}$ | $\mathbb{E}[\sigma'(z)^2] \le 1/16$ | $\le 16^{-9} \approx 10^{-11}$ | Độ dốc $\le 1/4$ cộng thêm bão hòa đuôi gây tiêu biến gradient |

<!--en:334271e3-->
| **Xavier / Glorot** | $\frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$ | $\frac{1}{2}$ (với ReLU); $1$ (với $\tanh$) | $2^{-10} \approx 10^{-3}$ (với ReLU) | Tiêu chuẩn cho tầng tuyến tính, $\tanh$ và các tầng chiếu chú ý |

<!--en:f10688e3-->
| **He / Kaiming** | $\frac{2}{n_{\textrm{in}}}$ | $\frac{1}{2}n_{\textrm{in}}\bigl(\frac{2}{n_{\textrm{in}}}\bigr) = 1$ | $\approx 1.0$ qua mọi tầng | Tiêu chuẩn cho mạng ReLU/GELU; huấn luyện được ngay ở độ sâu lớn |

<!--en:9e2c6d60-->
| **Trọng số hằng ($w_{ij} = c$)** | $c^2 = 2/n_{\textrm{in}}$ | Bảo toàn chuẩn, hạng $1$ | Mọi cột giống hệt nhau | Không phá vỡ được đối xứng hoán vị; $h$ đơn vị hoạt động như $1$ |
