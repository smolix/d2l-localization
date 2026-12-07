<!--en:168ab129-->
# Ký hiệu

<!--en:dbaf2a9a-->
Hệ thống ký hiệu rõ ràng, nhất quán giúp kết nối các ý tưởng toán học với mã nguồn dễ dàng hơn rất nhiều trong một cuốn sách trải rộng từ đại số tuyến tính, giải tích, xác suất, tối ưu hóa cho đến các kiến trúc mạng nơ-ron hiện đại. Xuyên suốt cuốn sách này, chúng tôi tuân thủ một hệ phân cấp kiểu chữ thống nhất: chữ thường in nghiêng ($x$) ký hiệu số vô hướng, chữ thường in đậm ($\mathbf{x}$) ký hiệu vector, chữ hoa in đậm ($\mathbf{X}$) ký hiệu ma trận, chữ hoa không chân ($\mathsf{X}$) ký hiệu tensor bậc cao, chữ hoa kiểu viết tay ($\mathcal{X}$) ký hiệu tập hợp và chữ hoa in nghiêng ($X$) ký hiệu biến ngẫu nhiên.

<!--en:3a7674bd-->
Trong các danh mục tra cứu dưới đây, mô tả bắt đầu bằng *"một"* chỉ quy ước kiểu chữ tổng quát (chẳng hạn, "$x$: một số vô hướng" có nghĩa là chữ thường in nghiêng nói chung biểu diễn các số vô hướng), trong khi mô tả không có *"một"* chỉ một ký hiệu mang ý nghĩa cố định cụ thể, chẳng hạn "$\mathbb{R}$: tập hợp các số thực".

<!--en:38fc2576-->
Vì bảng chữ cái là hữu hạn, một vài chữ cái quen thuộc mang nhiều hơn một ý nghĩa giữa các phân ngành khác nhau. Trong mọi trường hợp, dạng cú pháp và ngữ cảnh xuất hiện sẽ giúp phân biệt rõ ký hiệu đó: chẳng hạn, hàm sigmoid $\sigma(\cdot)$ nhận đối số trong ngoặc đơn, độ lệch chuẩn $\sigma_X$ mang chỉ số dưới là một biến ngẫu nhiên, giá trị kỳ dị $\sigma_i(\mathbf{X})$ được đánh chỉ số và tác động lên một ma trận, còn lịch nhiễu $\sigma_t$ của mô hình khuếch tán được đánh chỉ số theo thời gian $t$. Chúng tôi ghi chú tường minh những chỗ dễ gây nhầm lẫn ở bên dưới. Các chương giới thiệu vốn thuật ngữ chuyên biệt lớn cũng mở đầu bằng một bảng ký hiệu riêng, bao gồm tối ưu hóa (:numref:`tab_mdl-opt-notation`), lý thuyết thông tin (:numref:`tab_mdl-it-notation`), động lực học (:numref:`tab_mdl-dyn-notation`), học tăng cường (:numref:`tab_rl_notation`), mạng đối kháng sinh (:numref:`tab_gan_notation`) và mô hình khuếch tán (:numref:`tab_diffusion-notation`). Các mục cuối của chương này tóm tắt hệ ký hiệu cốt lõi cho một số chủ đề nâng cao.

<!--en:b543a219-->
## Đối tượng số học

<!--en:1553b069-->
* $x$: một số vô hướng

<!--en:6f7adca9-->
* $\mathbf{x}$: một vector (mặc định là vector cột)

<!--en:9039f3bc-->
* $(x_1, \ldots, x_n)$: vector cột gồm các phần tử $x_1, \ldots, x_n$ khi viết trên cùng dòng văn bản; một hàng của ma trận cũng được viết theo cùng cách trong lời văn, chẳng hạn "các hàng $(0, 1, 2)$ và $(3, 4, 5)$"

<!--en:c4155746-->
* $\mathbf{X}$: một ma trận

<!--en:5382b6c0-->
* $\mathsf{X}$: một tensor có nhiều hơn hai trục

<!--en:a6b889b3-->
* $\mathbf{I}$: ma trận đơn vị có số chiều xác định theo ngữ cảnh (ma trận vuông có các phần tử trên đường chéo chính bằng $1$ và bằng $0$ ở mọi vị trí khác)

<!--en:8a2976ff-->
* $\mathbf{0}$, $\mathbf{1}$: các vector gồm toàn số không và toàn số một có số chiều xác định theo ngữ cảnh

<!--en:e6f5ea3a-->
* $x_i$: phần tử $i^\textrm{th}$ của vector $\mathbf{x}$

<!--en:fba12516-->
* $x_{ij}$, $[\mathbf{X}]_{i,j}$: phần tử của ma trận $\mathbf{X}$ tại hàng $i$ và cột $j$

<!--en:fcd1b3c7-->
## Lý thuyết tập hợp

<!--en:66d52d87-->
* $\mathcal{X}$: một tập hợp

<!--en:53f0b6d2-->
* $\mathbb{R}$: tập hợp các số thực

<!--en:0bb19b3c-->
* $\mathbb{R}^n$: tập hợp các vector thực $n$ chiều

<!--en:a77cb2f0-->
* $\mathbb{R}^{a\times b}$: tập hợp các ma trận thực gồm $a$ hàng và $b$ cột

<!--en:2af64644-->
* $|\mathcal{X}|$: lực lượng (số phần tử) của tập hợp $\mathcal{X}$

<!--en:add2aa69-->
* $\mathcal{A}\cup\mathcal{B}$: hợp của hai tập hợp $\mathcal{A}$ và $\mathcal{B}$

<!--en:288bba92-->
* $\mathcal{A}\cap\mathcal{B}$: giao của hai tập hợp $\mathcal{A}$ và $\mathcal{B}$

<!--en:b3f689c6-->
* $\mathcal{A}\setminus\mathcal{B}$: hiệu của hai tập hợp (các phần tử thuộc $\mathcal{A}$ nhưng không thuộc $\mathcal{B}$)

<!--en:c7827ae0-->
## Hàm số và toán tử

<!--en:fb5d3c14-->
* $f(\cdot)$: một hàm số

<!--en:e82af5d0-->
* $\log(\cdot)$: logarit tự nhiên (cơ số $e$)

<!--en:d1fa7655-->
* $\log_2(\cdot)$: logarit cơ số $2$

<!--en:102e2f62-->
* $\exp(\cdot)$: hàm mũ tự nhiên

<!--en:75fcc17d-->
* $\sigma(\cdot)$: hàm sigmoid logistic, $\sigma(x) = 1/(1 + e^{-x})$

<!--en:3108b61c-->
* $\mathrm{softmax}(\mathbf{o})$: vector softmax có các phần tử $\exp(o_i) / \sum_j \exp(o_j)$

<!--en:5be09752-->
* $\mathbf{1}(\cdot)$: hàm chỉ báo, bằng $1$ khi đối số logic của nó đúng và bằng $0$ trong trường hợp ngược lại (phân biệt với vector toàn số một $\mathbf{1}$ nhờ có đối số đi kèm)

<!--en:734d3617-->
* $\operatorname{argmax}_x f(x)$, $\operatorname{argmin}_x f(x)$: một giá trị của $x$ làm cực đại hóa hoặc cực tiểu hóa $f(x)$

<!--en:83e60b16-->
* $\sum$: tổng trên một tập hợp các phần tử

<!--en:06207a7e-->
* $\prod$: tích trên một tập hợp các phần tử

<!--en:dcdf5e98-->
* $O(\cdot)$: cận trên tiệm cận sai khác không quá một hằng số nhân, chẳng hạn chi phí tính toán gồm $O(n^2)$ phép toán

<!--en:6fe9b800-->
* $\propto$: tỷ lệ thuận với (hai vế chỉ sai khác nhau một thừa số hằng không phụ thuộc vào biến đang xét)

<!--en:1a4dc64e-->
* $\stackrel{\textrm{def}}{=}$: đẳng thức theo định nghĩa của ký hiệu ở vế trái

<!--en:24e95e8f-->
## Đại số tuyến tính

<!--en:2b69e940-->
* $(\cdot)^\top$: chuyển vị của một vector hoặc ma trận

<!--en:8e257c98-->
* $\mathbf{X}^{-1}$: ma trận nghịch đảo của ma trận vuông $\mathbf{X}$

<!--en:f758a663-->
* $\mathbf{X}^{+}$: giả nghịch đảo Moore–Penrose của ma trận $\mathbf{X}$

<!--en:8069dc7a-->
* $\langle \mathbf{x}, \mathbf{y} \rangle$: tích trong (tích vô hướng) của hai vector $\mathbf{x}$ và $\mathbf{y}$, cũng được viết là $\mathbf{x}^\top \mathbf{y}$

<!--en:cc0f7397-->
* $\odot$: tích Hadamard (nhân theo từng phần tử)

<!--en:2e0e7e5c-->
* $[\cdot, \cdot]$: phép ghép nối các vector hoặc ma trận

<!--en:f5af0971-->
* $\|\cdot\|_p$: chuẩn vector $\ell_p$

<!--en:b1629f49-->
* $\|\cdot\|$: chuẩn Euclid ($\ell_2$)

<!--en:b6102a93-->
* $\|\mathbf{X}\|_2$: chuẩn phổ (chuẩn toán tử) của ma trận $\mathbf{X}$, bằng giá trị kỳ dị lớn nhất của nó

<!--en:59374292-->
* $\|\mathbf{X}\|_F$: chuẩn Frobenius của ma trận $\mathbf{X}$, bằng chuẩn $\ell_2$ của toàn bộ các phần tử trong ma trận

<!--en:c08cca10-->
* $\|\mathbf{X}\|_*$: chuẩn hạt nhân (chuẩn vết) của ma trận $\mathbf{X}$, bằng tổng các giá trị kỳ dị của nó

<!--en:83a161a4-->
* $\operatorname{diag}(\mathbf{x})$: ma trận đường chéo có các phần tử của vector $\mathbf{x}$ nằm trên đường chéo chính

<!--en:67f2c341-->
* $\operatorname{rank}\mathbf{X}$, $\operatorname{tr}\mathbf{X}$, $\det\mathbf{X}$: hạng, vết và định thức của ma trận $\mathbf{X}$

<!--en:02170e28-->
* $\lambda_i$, $\lambda_{\max}(\mathbf{X})$: một trị riêng của ma trận vuông và trị riêng lớn nhất của ma trận đối xứng $\mathbf{X}$

<!--en:e198b385-->
* $\sigma_i(\mathbf{X})$: giá trị kỳ dị lớn $i^\textrm{th}$ của ma trận $\mathbf{X}$ (không nhầm với hàm sigmoid $\sigma(\cdot)$)

<!--en:26003fb6-->
* $\kappa(\mathbf{X})$: số điều kiện của ma trận $\mathbf{X}$, bằng tỷ số giữa giá trị kỳ dị lớn nhất và giá trị kỳ dị khác không nhỏ nhất của nó

<!--en:6381befc-->
* $\rho(\mathbf{X})$: bán kính phổ của ma trận vuông $\mathbf{X}$, bằng giá trị tuyệt đối (mô-đun) lớn nhất trong các trị riêng của nó (không nhầm với hệ số tương quan $\rho(X, Y)$ ở dưới)

<!--en:c322f183-->
* $\mathbf{X}\succeq 0$, $\mathbf{X}\succ 0$: ma trận đối xứng $\mathbf{X}$ là nửa xác định dương ($\mathbf{X}\succeq 0$) hoặc xác định dương ($\mathbf{X}\succ 0$)

<!--en:60cfb36d-->
## Giải tích

<!--en:bdb91049-->
* $\frac{dy}{dx}$, $f'(x)$: đạo hàm của $y$ theo $x$ và đạo hàm của $f$ tính tại $x$

<!--en:f952525c-->
* $\frac{\partial y}{\partial x}$: đạo hàm riêng của $y$ theo $x$

<!--en:dcee0dfb-->
* $\nabla_{\mathbf{x}} y$: gradient của đại lượng vô hướng $y$ theo vector $\mathbf{x}$

<!--en:33e03308-->
* $\mathbf{J}$, $\frac{\partial \mathbf{f}}{\partial \mathbf{x}}$: ma trận Jacobi của hàm nhận giá trị vector $\mathbf{f}$ theo $\mathbf{x}$

<!--en:fb49d508-->
* $\nabla^2 f$: ma trận Hesse của $f$, chứa các đạo hàm riêng bậc hai của nó

<!--en:36e0899e-->
* $\nabla \cdot \mathbf{f}$, $\Delta f$: độ phân kỳ của trường vector $\mathbf{f}$ và toán tử Laplace của hàm vô hướng $f$

<!--en:8785498d-->
* $\int_a^b f(x) \,dx$: tích phân xác định của $f$ từ $a$ đến $b$ theo biến $x$

<!--en:7704e7ef-->
* $\int f(x) \,dx$: tích phân bất định (nguyên hàm) của $f$ theo biến $x$

<!--en:41832806-->
## Xác suất và lý thuyết thông tin

<!--en:f4e1706c-->
* $X$: một biến ngẫu nhiên

<!--en:ff5c8c1d-->
* $P$: một phân phối xác suất

<!--en:7c064ec6-->
* $X \sim P$: biến ngẫu nhiên $X$ tuân theo phân phối $P$

<!--en:23431f0e-->
* $P(X=x)$: xác suất gán cho biến cố biến ngẫu nhiên $X$ nhận giá trị $x$

<!--en:3e1deb21-->
* $P(X \mid Y)$: phân phối xác suất có điều kiện của $X$ khi biết $Y$

<!--en:e56da4d5-->
* $p(\cdot)$: một hàm mật độ xác suất (PDF) hoặc hàm khối xác suất (PMF) gắn với phân phối $P$

<!--en:c24c492c-->
* $\mathbb{E}[X]$: kỳ vọng của biến ngẫu nhiên $X$

<!--en:ea850fe5-->
* $\mathbb{E}_{x \sim P}[f(x)]$: kỳ vọng của $f(x)$ khi $x$ được rút từ phân phối $P$

<!--en:cf0c9ffa-->
* $X \perp Y$: hai biến ngẫu nhiên $X$ và $Y$ độc lập thống kê

<!--en:a55dcb48-->
* $X \perp Y \mid Z$: hai biến ngẫu nhiên $X$ và $Y$ độc lập có điều kiện khi biết $Z$

<!--en:3fcde23b-->
* $\sigma$, $\sigma_X$: một độ lệch chuẩn nói chung và độ lệch chuẩn của biến ngẫu nhiên $X$ nói riêng

<!--en:ffbcd637-->
* $\textrm{Var}(X)$: phương sai của biến ngẫu nhiên $X$, bằng $\sigma^2_X$

<!--en:b0dc3197-->
* $\textrm{Cov}(X, Y)$: hiệp phương sai của hai biến ngẫu nhiên $X$ và $Y$

<!--en:c0c96095-->
* $\boldsymbol{\Sigma}$: một ma trận hiệp phương sai

<!--en:5956b357-->
* $\rho(X, Y)$: hệ số tương quan Pearson giữa $X$ và $Y$, bằng $\frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$

<!--en:c7936b1c-->
* $\mathcal{N}(\mu, \sigma^2)$: phân phối Gauss (phân phối chuẩn) một chiều có kỳ vọng $\mu$ và phương sai $\sigma^2$; ký hiệu $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ biểu thị dạng đa chiều của nó

<!--en:72798c23-->
* $H(X)$, $h(X)$: entropy Shannon của biến ngẫu nhiên rời rạc $X$ và entropy vi phân của biến ngẫu nhiên liên tục $X$

<!--en:b99715fd-->
* $I(X; Y)$: thông tin tương hỗ giữa hai biến ngẫu nhiên $X$ và $Y$

<!--en:0509fe36-->
* $D_{\textrm{KL}}(P\|Q)$: phân kỳ Kullback–Leibler (KL) (entropy tương đối) từ phân phối $P$ sang phân phối $Q$

<!--en:1927e1b8-->
## Dữ liệu, mô hình và huấn luyện

<!--en:a07a11bd-->
* $n$: số lượng mẫu trong một tập dữ liệu

<!--en:03fa9b0e-->
* $d$: số lượng đặc trưng đầu vào (số chiều của một mẫu)

<!--en:16ce3abd-->
* $\mathbf{x}^{(i)}$, $y^{(i)}$: vector đặc trưng và nhãn mục tiêu của mẫu $i^\textrm{th}$

<!--en:0107d01d-->
* $\mathcal{D}$: một tập dữ liệu, chẳng hạn $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$

<!--en:75138db0-->
* $\mathbf{X} \in \mathbb{R}^{n \times d}$: một ma trận thiết kế hoặc ma trận minibatch, được sắp xếp sao cho mỗi hàng là một mẫu

<!--en:7a656ac6-->
* $\mathcal{B}$: một minibatch các mẫu, có kích thước $|\mathcal{B}|$

<!--en:c096f8d5-->
* $\hat{y}$: dự đoán của một mô hình cho mục tiêu $y$

<!--en:63bf8d44-->
* $\mathbf{w}$, $b$: vector trọng số và hệ số điều chỉnh vô hướng của mô hình tuyến tính

<!--en:288190d2-->
* $\mathbf{W}^{(\ell)}$, $\mathbf{b}^{(\ell)}$: ma trận trọng số và vector hệ số điều chỉnh của tầng $\ell$, chẳng hạn $\mathbf{W}^{(1)}$

<!--en:18bbe889-->
* $\theta$, $\boldsymbol{\theta}$: các tham số của mô hình (viết in đậm $\boldsymbol{\theta}$ khi gom lại thành một vector duy nhất)

<!--en:e3d2f287-->
* $l$, $\ell$: một hàm mất mát tính trên từng mẫu

<!--en:c50e10e7-->
* $L$: mất mát thực nghiệm lấy trung bình trên tập dữ liệu hoặc minibatch

<!--en:bcd6dd8e-->
* $\eta$: tốc độ học (cỡ bước) của bộ tối ưu hóa dựa trên gradient

<!--en:08a8c7c8-->
* $\lambda$: cường độ điều chuẩn của số hạng phạt suy giảm trọng số $\ell_2$ là $\frac{\lambda}{2}\|\mathbf{w}\|^2$

<!--en:77407414-->
* $t$, $T$: một bước thời gian rời rạc hoặc liên tục $t$ và tổng độ dài $T$ của một chuỗi

<!--en:6bdec9b0-->
* $\mathbf{x}_t$, $\mathbf{h}_t$: đầu vào và trạng thái ẩn tại bước thời gian $t$

<!--en:8eac3302-->
## Cơ chế chú ý và Transformer

<!--en:f1492a82-->
Các ký hiệu này được giới thiệu trong :numref:`chap_attention` và sử dụng xuyên suốt :numref:`chap_transformers` cùng các chương phát triển dựa trên đó.

<!--en:e1817408-->
* $\mathbf{q}$, $\mathbf{k}_i$, $\mathbf{v}_i$: một vector truy vấn cùng các vector khóa và giá trị của phần tử thứ $i$ (:numref:`sec_queries-keys-values`)

<!--en:0dc2f7fe-->
* $a(\mathbf{q}, \mathbf{k})$: một hàm chấm điểm chú ý, chẳng hạn $\mathbf{q}^\top \mathbf{k} / \sqrt{d}$ đối với chú ý tích vô hướng có co giãn

<!--en:80c27aca-->
* $\alpha(\mathbf{q}, \mathbf{k}_i)$: trọng số chú ý gán cho khóa thứ $i$, thu được bằng cách áp dụng hàm softmax lên điểm số trên toàn bộ các khóa

<!--en:53bf7480-->
* $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$: các ma trận xếp chồng từ $n$ truy vấn, $m$ khóa và $m$ giá trị (mỗi hàng một vector), được cơ chế chú ý tích vô hướng có co giãn ánh xạ thành $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$ (:numref:`sec_attention-scoring-functions`)

<!--en:f54ed6a4-->
* $d$, $d_v$: số chiều (độ rộng) của truy vấn và khóa ($d$), cùng số chiều của giá trị ($d_v$)

<!--en:3c50e9f1-->
* $H$, $d_h$: số đầu chú ý và số chiều trên mỗi đầu, $d_h = d/H$ (:numref:`sec_multihead-attention`)

<!--en:c58b3d4a-->
## Mô hình không gian trạng thái

<!--en:a2a7e4cc-->
Các ký hiệu này được giới thiệu trong :numref:`chap_modern_rnn`.

<!--en:5c0964d0-->
* $\mathbf{A}$, $\mathbf{B}$, $\mathbf{C}$, $D$: ma trận chuyển trạng thái, phép chiếu đầu vào, phép đọc đầu ra và số hạng truyền thẳng (nhảy tắt) của mô hình không gian trạng thái (:numref:`subsec_state-space`)

<!--en:b0759425-->
* $N$: số chiều trạng thái tiềm ẩn trên mỗi kênh

<!--en:403dc13d-->
* $\lambda_n$: phần tử đường chéo $n^\textrm{th}$ (tốc độ) của ma trận trạng thái chéo, có thành phần trạng thái tương ứng suy giảm theo hệ số $e^{\Delta \lambda_n}$ sau mỗi bước

<!--en:e3625723-->
* $\Delta$, $\Delta_t$: cỡ bước rời rạc hóa (:numref:`subsec_zoh`) và phiên bản phụ thuộc đầu vào (có chọn lọc) tương ứng của nó trong Mamba (:numref:`sec_mamba`)

<!--en:c55e8f68-->
* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$: một trạng thái hồi tiếp dạng ma trận được cập nhật qua các tích ngoài $\mathbf{v}_t \mathbf{k}_t^\top$ và đọc ra bằng truy vấn $\mathbf{q}_t$ (:numref:`sec_matrix-state`); tại đây số chiều của khóa được viết là $d_k$ bên cạnh số chiều của giá trị $d_v$

<!--en:34b5c20e-->
* $\beta_t$: cường độ ghi (tốc độ học) của quy tắc cập nhật delta (:numref:`sec_deltanet`)

<!--en:cbe6efec-->
## Học tăng cường

<!--en:c96e7fff-->
Các ký hiệu này được sử dụng xuyên suốt :numref:`chap_reinforcement_learning` và :numref:`chap_deep_rl`; :numref:`tab_rl_notation` cung cấp bảng liệt kê đầy đủ kèm theo mục nơi từng ký hiệu được định nghĩa.

<!--en:599d1165-->
* $\mathcal{S}$, $\mathcal{A}$: không gian trạng thái và không gian hành động

<!--en:001349d1-->
* $s_t$, $a_t$, $r_t$: trạng thái, hành động và phần thưởng vô hướng tại bước thời gian $t$

<!--en:44054002-->
* $P(s' \mid s, a)$: hạt nhân chuyển trạng thái Markov cho biết xác suất chuyển sang trạng thái $s'$ từ trạng thái $s$ dưới hành động $a$

<!--en:06cd841a-->
* $r(s, a)$: phần thưởng tức thời kỳ vọng khi thực hiện hành động $a$ tại trạng thái $s$

<!--en:279ca80d-->
* $\gamma$: hệ số chiết khấu, $\gamma \in [0, 1)$

<!--en:21544d8c-->
* $\tau$, $R(\tau)$: một quỹ đạo $(s_0, a_0, r_0, s_1, \ldots)$ và lợi tức chiết khấu của nó $R(\tau) = \sum_t \gamma^t r_t$

<!--en:ac408b2c-->
* $\pi(a \mid s)$: một chính sách ngẫu nhiên cho biết xác suất chọn hành động $a$ tại trạng thái $s$; đối với chính sách tất định, $\pi(s)$ ký hiệu hành động được chọn

<!--en:5f6b338a-->
* $\pi_\theta$, $J(\theta)$: một chính sách được tham số hóa bởi bộ tham số $\theta$ và lợi tức chiết khấu kỳ vọng của nó

<!--en:2e31653a-->
* $V^\pi(s)$, $Q^\pi(s, a)$: hàm giá trị trạng thái và hàm giá trị hành động dưới chính sách $\pi$ (lợi tức kỳ vọng khi xuất phát từ trạng thái $s$, và khi xuất phát từ trạng thái $s$ sau khi thực hiện hành động $a$)

<!--en:a7e33bab-->
* $V^*$, $Q^*$: hàm giá trị trạng thái tối ưu và hàm giá trị hành động tối ưu

<!--en:32e96a75-->
* $A^\pi(s, a)$: hàm lợi thế, $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$

<!--en:dc80fa03-->
* $\delta_t$: sai số sai phân thời gian (TD) tại bước $t$

<!--en:c3a2bb6c-->
* $\epsilon$: xác suất thăm dò trong chiến lược chọn hành động $\epsilon$-tham lam

<!--en:f351aaeb-->
## Mạng đối kháng sinh

<!--en:f1166b6a-->
Các ký hiệu này thuộc về :numref:`chap_gans`; :numref:`tab_gan_notation` liệt kê mọi ký hiệu kèm theo mục định nghĩa và các cách viết thay thế phổ biến trong tài liệu chuyên ngành.

<!--en:4bbfd87f-->
* $p$, $q$, $m$: mật độ dữ liệu thực, mật độ mô hình của bộ sinh và hỗn hợp đều của chúng $m = \tfrac12(p + q)$

<!--en:823ac510-->
* $x \sim p$, $x' \sim q$: một mẫu thực rút từ phân phối dữ liệu và một mẫu tổng hợp rút từ bộ sinh

<!--en:4d71ce16-->
* $y$: nhãn nguồn nhị phân của một mẫu ($y = 1$ cho dữ liệu thực và $y = 0$ cho mẫu sinh ra)

<!--en:e87417c0-->
* $z$, $G$: biến nhiễu tiềm ẩn và mạng bộ sinh tạo ra $x' = G(z)$

<!--en:36103bee-->
* $D$: logit độ chân thực của critic (hoặc bộ phân biệt), sao cho $\sigma(D(x))$ biểu diễn xác suất ước lượng rằng mẫu $x$ là dữ liệu thực

<!--en:08d42f7f-->
* $V$: hàm giá trị của trò chơi minimax mất mát logarit

<!--en:e8ec8891-->
* $\rho = p/q$, $\lambda = \log \rho$: tỷ số hợp lý (tỷ số mật độ) và logarit tỷ số mật độ

<!--en:20f2df45-->
* $\eta = p/(p + q)$: xác suất hậu nghiệm lớp tối ưu theo Bayes rằng một mẫu là dữ liệu thực (lưu ý rằng bên trong :numref:`chap_gans`, cỡ bước của bộ tối ưu hóa được viết là $h$ thay vì $\eta$)

<!--en:180c1813-->
* $f$, $D_f$: một hàm phân kỳ và phân kỳ $f$ tương ứng của nó

<!--en:2d61659e-->
* $\Phi$, $d_{\mathrm{Rp}}$: hàm mục tiêu ghép cặp (tương đối tính) và giá trị của nó tại critic tối ưu

<!--en:f0ad3ecb-->
* $\gamma$, $R_1$, $R_2$: trọng số phạt gradient và các số hạng phạt gradient tâm không tính trên dữ liệu thực ($R_1$) và trên mẫu sinh ra ($R_2$)

<!--en:29b79ea9-->
* $c$: một biến điều kiện, chẳng hạn nhãn lớp hoặc một prompt văn bản

<!--en:f23c6307-->
## Mô hình khuếch tán

<!--en:03ec2647-->
Các ký hiệu này thuộc về :numref:`chap_diffusion` và khớp với quy ước của :numref:`chap_mdl-dynamics` (:numref:`tab_mdl-dyn-notation`). Xuyên suốt cuốn sách này, chúng tôi sử dụng một chiều thời gian thống nhất duy nhất: dữ liệu sạch nằm tại $t = 0$, nhiễu thuần túy nằm tại $t = 1$ và các bộ lấy mẫu tạo sinh tích phân ngược từ $t = 1$ về $t = 0$. (Lưu ý rằng một số bài báo về khớp dòng đảo ngược quy ước này; xem :numref:`sec_diffusion-gaussian-paths`.) Chương này tổng hợp toàn bộ các ký hiệu cùng những cách viết tương ứng trong các bài báo tại :numref:`tab_diffusion-notation`.

<!--en:4467f835-->
* $\mathbf{x}_0$, $\boldsymbol{\epsilon}$: một điểm dữ liệu sạch và một vector nhiễu Gauss chuẩn tắc độc lập, $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$

<!--en:e2a8f576-->
* $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$: trạng thái nhiễu tại thời điểm $t \in [0, 1]$ dọc theo một đường dẫn xác suất Gauss

<!--en:cafaa6cb-->
* $\alpha_t$, $\sigma_t$: hệ số lịch tín hiệu và hệ số lịch nhiễu dọc theo đường dẫn (phân biệt với tốc độ học hay độ lệch chuẩn của dữ liệu)

<!--en:65ffe1b2-->
* $\bar\alpha_t = \alpha_t^2$, $\beta(t)$: hệ số tín hiệu bình phương của đường dẫn bảo toàn phương sai và tốc độ của nó (:numref:`sec_diffusion-gaussian-paths`)

<!--en:fe3627af-->
* $k$, $T$, $\beta_k$: một bước của chuỗi DDPM, tổng số bước và lượng phương sai cộng thêm tại bước $k$ (:numref:`sec_diffusion-gaussian-paths`)

<!--en:1806198a-->
* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$: logarit tỷ số tín hiệu trên nhiễu (log-SNR), giảm đơn điệu từ $+\infty$ tại dữ liệu sạch ($t=0$) xuống $-\infty$ tại nhiễu thuần túy ($t=1$)

<!--en:83b101f7-->
* $p_t$, $\nabla \log p_t$: mật độ biên của $\mathbf{x}_t$ tại thời điểm $t$ và hàm điểm của nó

<!--en:871a4b2a-->
* $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol{\epsilon}}$: các kỳ vọng hậu nghiệm $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ và $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ do mạng khử nhiễu dự đoán

<!--en:3d2c85b6-->
* $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol{\theta}}$, $\hat{\mathbf{u}}$: trường vận tốc dòng xác suất vận chuyển các mẫu dọc theo đường dẫn, một mạng nơ-ron có tham số $\boldsymbol{\theta}$ được huấn luyện để xấp xỉ trường đó, và vận tốc dự đoán của mạng ấy

<!--en:1a3753de-->
* $\bar{\mathbf{x}} = \mathbf{x}_t / \alpha_t$, $\bar\sigma = \sigma_t / \alpha_t$: hệ tọa độ trong đó mọi đường dẫn Gauss đều có dạng $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma \boldsymbol{\epsilon}$ và các bộ lấy mẫu thực hiện bước nhảy (:numref:`sec_diffusion-integration`); ở đây dấu gạch ngang trên đầu biểu thị phép chia cho $\alpha_t$, chứ không phải phép bình phương như trong $\bar\alpha_t = \alpha_t^2$

<!--en:90803d42-->
* $\mathbf{v} = \alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0$: vector mục tiêu trong phương pháp dự đoán $\mathbf{v}$ (:numref:`sec_diffusion-gaussian-paths`)

<!--en:ee4944bd-->
* $\tilde{\mathbf{u}}$: trường vận tốc có dẫn hướng không cần bộ phân loại (:numref:`subsec_diffusion-images-guided`)

<!--en:853446e5-->
* $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$, $\mathbf{u}_{\textrm{ref}}$: vận tốc trung bình giữa hai thời điểm $t$ và $s$, cùng vận tốc tham chiếu (hoặc dự đoán $\hat{\mathbf{u}}$ của mô hình thầy, hoặc vận tốc có điều kiện $\boldsymbol{\epsilon} - \mathbf{x}_0$) được dùng trong các hàm mất mát chưng cất ít bước (:numref:`sec_diffusion-few-step`)

<!--en:0c6982e3-->
* $c$, $\gamma$: một tín hiệu điều kiện và hệ số dẫn hướng (:numref:`subsec_diffusion-images-guided`)

<!--en:75498650-->
[Thảo luận](https://d2l.discourse.group/t/25)
