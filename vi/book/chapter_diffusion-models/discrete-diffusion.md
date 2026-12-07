<!--en:17747603-->
# Khuếch tán rời rạc

<!--en:9859e393-->
Mọi mô hình trong các mục trước đều dựa trên việc cộng nhiễu Gauss vào các vector liên tục: điểm trong $\mathbb{R}^2$, cường độ điểm ảnh hoặc biến tiềm ẩn của bộ tự mã hóa. Các chuỗi rời rạc như token văn bản, mã nguồn hay token ảnh lượng tử hóa không thể làm nhiễu bằng cách cộng thêm những số thực nhỏ. Trong khi các mô hình tự hồi quy (:numref:`sec_gpt`) sinh $L$ token qua $L$ lượt lan truyền xuôi tuần tự từ trái sang phải, mô hình khuếch tán rời rạc sinh song song nhiều token trong mỗi lần gọi mạng với ngữ cảnh hai chiều.

<!--en:26a59434-->
Để định nghĩa quá trình khuếch tán trên bộ từ vựng hữu hạn, :citet:`Hoogeboom.Nielsen.Jaini.ea.2021` và :citet:`Austin.Johnson.Ho.ea.2021` đã thay nhiễu loạn Gauss bằng chuỗi Markov trạng thái rời rạc điều khiển bởi các ma trận chuyển trạng thái $\mathbf{Q}_t$. Trên văn bản và mã rời rạc, quá trình làm nhiễu hiệu quả nhất là *hạt nhân hấp thụ (che mặt nạ)*, lần lượt thay thế độc lập từng token bằng ký hiệu mặt nạ $[\textrm{M}]$ cho tới khi toàn bộ chuỗi bị xóa trắng. Dưới chuỗi hấp thụ này, cận dưới biến phân ở :numref:`sec_diffusion-design-space` rút gọn thành hàm mục tiêu entropy chéo che mặt nạ có trọng số :cite:`Sahoo.Arriola.Schiff.ea.2024,Shi.Han.Wang.ea.2024`. Trong mục này, ta suy ra chuỗi Markov hấp thụ cùng cận biến phân của nó, phân tích sai số độc lập phát sinh khi mở mặt nạ song song nhiều token trên phiên bản lượng tử hóa hai token của hỗn hợp ba mode cũng như trên ảnh Fashion-MNIST nhị phân, rồi kết nối khuếch tán che mặt nạ với các mô hình ngôn ngữ tự hồi quy và mô hình ngôn ngữ che mặt nạ (:numref:`sec_transformer` và :numref:`sec_gpt`).

<!--en:a18c4881-->
## Làm nhiễu token

<!--en:6038689a-->
Ta đòi hỏi ở quá trình thuận cho token đúng những tính chất mà chuỗi Gauss ở :numref:`sec_diffusion-gaussian-paths` từng cung cấp: phân phối biên và phân phối hậu nghiệm đều có dạng đóng, cùng một trạng thái cuối không còn mang thông tin nào về dữ liệu gốc.

<!--en:965725d3-->
### Ma trận chuyển trạng thái

<!--en:71b55519-->
Trước hết là một thay đổi nhỏ về ký hiệu. Để khớp với các bài báo về khuếch tán rời rạc, $t = 1, \ldots, T$ giờ là số nguyên đếm bước – vai trò trước đây do $k$ đảm nhiệm ở chuỗi Gauss. Mạng nơ-ron vẫn nhận đầu vào là $t/T$, tức thời gian chuẩn hóa theo đồng hồ chung của chương.

<!--en:cd5d66ac-->
Giả sử mỗi token nhận một trong $K$ giá trị, được biểu diễn thành vector hàng one-hot $\mathbf{x} \in \{0, 1\}^K$. Nhiễu đối với một token là sự thay đổi ngẫu nhiên giá trị của nó, quy định bởi các *ma trận chuyển trạng thái* $\mathbf{Q}_t \in [0, 1]^{K \times K}$ có tổng mỗi hàng bằng một: phần tử $[\mathbf{Q}_t]_{ij}$ là xác suất chuyển từ giá trị $i$ sang giá trị $j$ ở bước $t$. Đây chính là các ma trận ngẫu nhiên theo hàng trong Monte Carlo chuỗi Markov (:numref:`sec_mdl-bayes-mcmc`): một phân phối xác suất là một vector hàng và được nhân với $\mathbf{Q}_t$ ở bên phải. Do đó,

<!--en:3c1676ba-->
trong đó $\mathrm{Cat}(\mathbf{x}; \mathbf{p})$ là phân phối phạm trù có vector xác suất $\mathbf{p}$ – ở đây chính là hàng của $\mathbf{Q}_t$ được chọn bởi giá trị hiện tại. Một chuỗi gồm $L$ token được làm nhiễu bằng cách chạy độc lập chuỗi Markov này tại từng vị trí. Hợp của hai bước chuyển tương ứng với phép nhân hai ma trận chuyển, nên bằng quy nạp theo $t$, phân phối biên sau $t$ bước là

<!--en:94675da4-->
Phân phối hậu nghiệm của một bước khi biết cả hai đầu mút suy ra từ quy tắc Bayes và tính chất Markov:

<!--en:5ec85c22-->
trong đó $\odot$ ký hiệu phép nhân theo từng phần tử: mỗi trạng thái liền trước khả dĩ được nhân trọng số bởi xác suất xuất phát từ đầu chuỗi tới nó và xác suất để từ nó bước tiếp sang trạng thái $\mathbf{x}_t$ quan sát được.

<!--en:a6ee19f1-->
Một token nhị phân lật giá trị với xác suất $0.1$ ở mỗi bước sẽ minh họa trực tiếp công thức hậu nghiệm này. Ở đây $\mathbf{Q}_1 = \mathbf{Q}_2 = \left(\begin{smallmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{smallmatrix}\right)$. Xuất phát từ giá trị thứ nhất $\mathbf{x}_0 = (1, 0)$, giả sử sau hai bước token mang giá trị thứ hai $\mathbf{x}_2 = (0, 1)$. Biến cố này xảy ra với xác suất $0.9 \cdot 0.1 + 0.1 \cdot 0.9 = 0.18$, chính là mẫu số. Đối với trạng thái trung gian ở giữa, ta có $\mathbf{x}_2 \mathbf{Q}_2^\top = (0.1, 0.9)$ và $\mathbf{x}_0 \bar{\mathbf{Q}}_1 = (0.9, 0.1)$. Tích theo từng phần tử của chúng bằng $(0.09, 0.09)$, chia cho $0.18$ cho ra $(1/2, 1/2)$. Token đã lật đúng một lần, và khi biết hai đầu mút thì cú lật đó có khả năng xảy ra ở bước thứ nhất hay bước thứ hai ngang bằng nhau.

<!--en:2d2af037-->
### Hạt nhân hấp thụ

<!--en:51bd260e-->
Cận biến phân cần biểu thức dạng đóng cho $\bar{\mathbf{Q}}_t$, còn bộ lấy mẫu cần một trạng thái khởi phát đã biết phân phối. *Hạt nhân hấp thụ* (absorbing kernel) của :citet:`Austin.Johnson.Ho.ea.2021` đáp ứng trọn vẹn cả hai. Nó mở rộng bộ từ vựng thêm một giá trị là ký hiệu *mặt nạ* $[\textrm{M}]$, rồi ở bước $t$ chuyển mỗi token vào trạng thái mặt nạ đó với xác suất $\beta_t$; token đã bị che mặt nạ sẽ giữ nguyên trạng thái mặt nạ mãi mãi:

<!--en:4758fb21-->
với $\mathbf{1}$ là vector cột gồm toàn số một và $\mathbf{e}_{\textrm{M}}$ là vector cột one-hot của ký hiệu mặt nạ, sao cho mọi hàng của $\mathbf{1} \mathbf{e}_{\textrm{M}}^\top$ đều dồn toàn bộ khối lượng xác suất vào mặt nạ.

<!--en:ce437910-->
Tích của những ma trận dạng này thu gọn rất đẹp. Đặt $\mathbf{P} = \mathbf{1} \mathbf{e}_{\textrm{M}}^\top$. Vì $\mathbf{e}_{\textrm{M}}^\top \mathbf{1} = 1$ nên $\mathbf{P}^2 = \mathbf{P}$, kéo theo $(a\mathbf{I} + b\mathbf{P})(c\mathbf{I} + d\mathbf{P}) = ac\, \mathbf{I} + (ad + bc + bd)\, \mathbf{P}$. Khi $a + b = c + d = 1$, hệ số thứ hai bằng đúng $1 - ac$, nghĩa là hệ số đi kèm $\mathbf{I}$ chỉ đơn giản nhân dồn dọc theo chuỗi. Đặt $\bar{\alpha}_t = \prod_{s \leq t} (1 - \beta_s)$ – giống hệt tích trong chuỗi Gauss ở :numref:`sec_diffusion-gaussian-paths`. Ở chuỗi Gauss đó là bình phương hệ số của điểm sạch, còn ở đây nó mang ý nghĩa trực tiếp hơn nhiều: xác suất để một token sống sót qua $t$ bước mà chưa bị che mặt nạ. Khi đó

<!--en:1cf6454b-->
Chuỗi này không bao giờ đánh tráo token này sang token khác; nó chỉ xóa đi mà thôi. Một lịch nhiễu thỏa mãn $\bar{\alpha}_T = 0$ sẽ kết thúc tại chuỗi bị che kín hoàn toàn (:numref:`fig_diffusion-masking`), không còn lưu giữ chút thông tin nào về dữ liệu, tương tự như chuỗi Gauss kết thúc tại nhiễu thuần túy. Lựa chọn phổ biến còn lại là *hạt nhân đều* (uniform kernel), lấy mẫu lại token theo phân phối đều trên toàn bộ từ vựng :cite:`Hoogeboom.Nielsen.Jaini.ea.2021` (Bài tập :exref:`ex_discrete-diffusion-uniform-kernel`).

<!--en:b888af41-->
![Chuỗi hấp thụ trên chín token. Ở chiều thuận, mỗi token độc lập bị thay bằng mặt nạ (vẽ bằng dấu ?) với xác suất $\beta_t$ mỗi bước và giữ nguyên trạng thái bị che; sau $T$ bước mọi token đều bị che mặt nạ. Ở chiều ngược, mô hình dự đoán các token đang bị che từ chuỗi che một phần, và token nào đã lộ ra sẽ không bao giờ bị sửa lại.](../img/mdl-diffusion-masking.svg)

<!--en:69e1ef78-->
Từ đây về sau ta cố định dùng hạt nhân hấp thụ. Trong các so sánh thực nghiệm của Austin và cộng sự trên văn bản, nó đạt độ hợp lý tốt nhất, đồng thời phân phối hậu nghiệm của nó đơn giản tới mức tối đa. Đổi lại, nó cũng hy sinh một khả năng: ở chiều ngược chuỗi chỉ mở dần mặt nạ ra, nên bộ lấy mẫu buộc phải cam kết vĩnh viễn với mọi token đã ghi xuống hệt như mô hình sinh từ trái sang phải. Những chuỗi có lấy mẫu lại giá trị token như hạt nhân đều, hoặc những bộ lấy mẫu cho phép che mặt nạ lại các token đã mở như ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025`, có thể sửa lại sai lầm ở các bước sớm (:numref:`sec_diffusion-further-reading`).

<!--en:76511b7f-->
## Cận biến phân che mặt nạ

<!--en:288b968e-->
Để huấn luyện chuỗi ngược ta cần một hàm mất mát, và cận biến phân ở :numref:`sec_diffusion-design-space` cung cấp sẵn công cụ đó.

<!--en:ff7849fa-->
### Cùng một cận, khác biến mục tiêu

<!--en:3118e594-->
Mô hình ngược là một chuỗi Markov $p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ bắt đầu từ chuỗi toàn mặt nạ. :numref:`sec_diffusion-design-space` đã chặn trên âm log-hợp lý của một chuỗi như vậy bởi

<!--en:e85c4b9b-->
Đây là giá trị đối của cận dưới bằng chứng trong :numref:`sec_mdl-latent-em-elbo` khi chọn chuỗi thuận làm phân phối biến phân. Toàn bộ phép suy dẫn cận này chỉ dùng tính chất Markov và quy tắc Bayes, nên biểu thức giữ nguyên hiệu lực cho dữ liệu token.

<!--en:a633538f-->
Điểm thay đổi nằm ở biến mục tiêu mà mạng dự đoán. Đối với nhiễu Gauss, mạng dự đoán nhiễu, vận tốc hoặc điểm sạch – tất cả đều là hàm affine của cùng một kỳ vọng hậu nghiệm $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ (:numref:`sec_diffusion-denoising`). Đối với một token biểu diễn one-hot, kỳ vọng hậu nghiệm đó chính là vector xác suất của các giá trị mà token sạch có thể nhận, nên dự đoán phân phối xác suất này chính là phiên bản rời rạc của bộ khử nhiễu mà chương mở đầu đã xây dựng. Theo cách tiếp cận của :citet:`Austin.Johnson.Ho.ea.2021`, tại mỗi vị trí $i$, mạng xuất ra phân phối $p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ trên các giá trị sạch khi quan sát toàn bộ chuỗi đã làm nhiễu, rồi bước chuyển ngược lấy trung bình hậu nghiệm thực theo phân phối dự đoán này:

<!--en:fd2a5c6e-->
tính độc lập trên từng vị trí, trong đó dự đoán tại vị trí không bị che mặt nạ được gán thẳng bằng token đang quan sát thấy. Nếu chuỗi chỉ có một token duy nhất, dự đoán hoàn hảo sẽ biến công thức trên thành bước chuyển ngược chính xác (Bài tập :exref:`ex_discrete-diffusion-two-forms`a). Nhưng đối với chuỗi nhiều token, công thức trên hụt mất một khía cạnh: các vị trí cùng mở mặt nạ trong một bước được lấy mẫu độc lập với nhau, trong khi bước chuyển ngược thực sự phải lấy mẫu đồng thời chúng. Phần lớn dung lượng còn lại của mục này dành để đo xem sự thiếu hụt tính đồng thời đó gây tổn thất gì.

<!--en:3042d67f-->
### Phân phối hậu nghiệm của chuỗi hấp thụ

<!--en:44d7502f-->
**Mệnh đề (hậu nghiệm của chuỗi hấp thụ).** *Dưới hạt nhân hấp thụ có $\beta_1 > 0$ sao cho $\bar{\alpha}_t < 1$ với mọi $t \geq 1$, xét một vị trí có giá trị sạch $\mathbf{x}_0 \neq [\textrm{M}]$. Nếu $\mathbf{x}_t = \mathbf{x}_0$ thì $\mathbf{x}_{t-1} = \mathbf{x}_0$ với xác suất bằng một. Nếu $\mathbf{x}_t = [\textrm{M}]$ thì*

<!--en:1acf3433-->
*và không còn giá trị nào khác có xác suất dương.*

<!--en:990f78fb-->
**Chứng minh.** Thay :eqref:`eq_diffusion-absorbing-kernel` và :eqref:`eq_diffusion-discrete-qbar` vào :eqref:`eq_diffusion-discrete-posterior`. Vector $\mathbf{x}_0 \bar{\mathbf{Q}}_{t-1}$ đặt khối lượng xác suất $\bar{\alpha}_{t-1}$ lên $\mathbf{x}_0$ và $1 - \bar{\alpha}_{t-1}$ lên mặt nạ, nên chỉ có hai trạng thái liền trước này là khả dĩ. Nếu $\mathbf{x}_t = \mathbf{x}_0$, vector $\mathbf{x}_t \mathbf{Q}_t^\top$ có phần tử bằng $1 - \beta_t$ tại $\mathbf{x}_0$ và bằng $0$ tại mặt nạ (vì mặt nạ không bao giờ quay ngược lại thành token thường), nên hậu nghiệm suy biến thành một khối lượng điểm. Nếu $\mathbf{x}_t = [\textrm{M}]$, hai phần tử tương ứng là $\beta_t$ tại $\mathbf{x}_0$ và $1$ tại mặt nạ, nên hậu nghiệm chưa chuẩn hóa gán $\bar{\alpha}_{t-1}\beta_t$ cho $\mathbf{x}_0$ và $1 - \bar{\alpha}_{t-1}$ cho mặt nạ. Tổng của hai số hạng này bằng $1 - \bar{\alpha}_{t-1}(1 - \beta_t) = 1 - \bar{\alpha}_t$, chính là mẫu số $q(\mathbf{x}_t = [\textrm{M}] \mid \mathbf{x}_0)$, đồng thời $\bar{\alpha}_{t-1}\beta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$. $\blacksquare$

<!--en:c12e5b76-->
Như vậy khi lùi lại một bước, một token đang bị che hoặc tiếp tục giữ mặt nạ, hoặc khôi phục thẳng về giá trị sạch ban đầu. Do đó, mô hình ngược :eqref:`eq_diffusion-x0-parameterization` giữ nguyên các vị trí chưa bị che của $\mathbf{x}_t$ và thay thế độc lập từng vị trí đang bị che bằng một mẫu lấy từ $p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ theo xác suất mở mặt nạ tương ứng.

<!--en:8d1277d7-->
### Entropy chéo có trọng số

<!--en:48424cae-->
Vì mô hình ngược chép nguyên phần đang nhìn thấy và chỉ điền vào các ô mặt nạ, nên chỉ các vị trí bị che mặt nạ mới đóng góp chi phí vào cận biến phân. Kết quả tiếp theo – được tìm ra dưới dạng gọn này bởi :citet:`Sahoo.Arriola.Schiff.ea.2024` và :citet:`Shi.Han.Wang.ea.2024` – là định lý trung tâm của mục này: chi phí tại các ô bị che đơn giản chỉ là hàm entropy chéo.

<!--en:bf6e837c-->
**Mệnh đề (cận khuếch tán che mặt nạ).** *Đối với hạt nhân hấp thụ có $\bar{\alpha}_0 = 1$, $\bar{\alpha}_t < 1$ với mọi $t \geq 1$ và $\bar{\alpha}_T = 0$, cùng mô hình ngược vừa mô tả ở trên,*

<!--en:5fb06c66-->
**Chứng minh.** Số hạng tiên nghiệm triệt tiêu: $\bar{\alpha}_T = 0$ biến $q(\mathbf{x}_T \mid \mathbf{x}_0)$ thành khối lượng điểm tập trung tại chuỗi toàn mặt nạ, trùng khít với $p(\mathbf{x}_T)$. Cả $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ lẫn $p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ đều phân tích thành tích theo từng vị trí, nên mỗi phân kỳ KL tách thành tổng các phân kỳ trên từng vị trí. Tại vị trí không bị che, cả hai phân phối đều là cùng một khối lượng điểm nên phân kỳ bằng không. Tại vị trí bị che, đặt $w_t = (\bar{\alpha}_{t-1} - \bar{\alpha}_t) / (1 - \bar{\alpha}_t)$. Hậu nghiệm thực đặt xác suất $1 - w_t$ vào mặt nạ và $w_t$ vào $\mathbf{x}_0^i$; mô hình đặt $1 - w_t$ vào mặt nạ và $w_t\, p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ lên các token từ vựng; do đó

<!--en:f437fce7-->
Biểu thức trên tính cho các bước $t = 2, \ldots, T$. Còn số hạng tái tạo là $\mathbb{E}[-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0 \mid \mathbf{x}_1)]$. Vì $w_1 = (1 - \bar{\alpha}_1)/(1 - \bar{\alpha}_1) = 1$, ở bước cuối mô hình thay thế mọi vị trí còn bị che tại bước $1$ bằng mẫu lấy từ $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_1)$ và giữ nguyên phần còn lại; bởi vậy số hạng tái tạo đúng bằng tổng của $-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_1)$ trên các vị trí bị che, tức khớp chính xác với số hạng ứng với $t = 1$ của tổng chung. $\blacksquare$

<!--en:e834479c-->
Đây chính là hàm mất mát của mô hình ngôn ngữ che mặt nạ với hai điểm điều chỉnh: tỷ lệ che quét qua toàn bộ mọi mức từ không che gì đến che sạch thay vì cố định ở một con số duy nhất, và mỗi mức che mang một trọng số riêng. Khi chia cho $\log 2$ và chia cho tổng số token, giá trị cận biểu diễn độ dài mã trung bình tính bằng bit trên mỗi token (:numref:`sec_mdl-coding-compression`) – đơn vị ta sẽ dùng để đọc kết quả trên ảnh.

<!--en:94dcb8ab-->
Dưới *lịch tuyến tính* $\bar{\alpha}_t = 1 - t/T$, trung bình một tỷ lệ $t/T$ số token bị che tại bước $t$, kéo theo trọng số $w_t = (1/T)/(t/T) = 1/t$. Cùng một lỗi dự đoán nhưng xảy ra trên chuỗi bị che dày đặc sẽ bị phạt nhẹ hơn so với trên chuỗi chỉ bị che thưa thớt. Vì số lượng vị trí bị che tăng tỷ lệ thuận với $t$, số lượng vị trí bị che có trọng số kỳ vọng luôn không đổi ở mọi bước và luôn bằng $L/T$ đối với chuỗi dài $L$ token; các bước chỉ khác nhau ở độ khó khi đoán những token đang bị che.

<!--en:1c449fd9-->
Tổng trên cũng là một tổng Riemann. Ký hiệu $\ell(\mathbf{x}_0, \mathbf{x})$ cho tổng entropy chéo tính trên các vị trí bị che của $\mathbf{x}$ (tức tổng bên trong của :eqref:`eq_diffusion-masked-loss`), rồi cho $T \to \infty$ với $\bar{\alpha}_t = \bar{\alpha}(t/T)$ theo một hàm nghịch biến trên đồng hồ thời gian của chương (dữ liệu sạch ở thời điểm $0$ và chuỗi toàn mặt nạ ở thời điểm $1$). Vì $t$ đang dùng để đếm bước nguyên nên ta viết $\tau = t/T$ cho biến thời gian liên tục. Khi đó $w_t \approx -\bar{\alpha}'(\tau)/(T(1 - \bar{\alpha}(\tau)))$. Thừa số $1/T$ chính là bề rộng $d\tau$ của một bước chia, nên cận hội tụ về

<!--en:9dfab90c-->
Bây giờ thực hiện phép đổi biến sang xác suất che mặt nạ $u = 1 - \bar{\alpha}(\tau)$ (lưu ý trong mục này $u$ ký hiệu xác suất chứ không phải vận tốc). Vì $du = -\bar{\alpha}'(\tau)\, d\tau$, tích phân rút gọn thành

<!--en:13dd5814-->
trong đó $\mathbb{E}_u$ che độc lập từng token với xác suất $u$. Đối với một mạng nhận đầu vào là xác suất che thay vì thời gian, giới hạn liên tục này hoàn toàn không phụ thuộc vào lịch che – đối trọng rời rạc của tính bất biến theo lịch nhiễu ở cận Gauss (:numref:`sec_diffusion-design-space`) :cite:`Kingma.Salimans.Poole.ea.2021`.

<!--en:60bfca58-->
Thậm chí mạng tối ưu còn không cần biết cả hai thông tin đó. Việc những vị trí nào bị che được quyết định bởi những lần tung đồng xu độc lập không hề nhìn vào giá trị của các token. Một khi đầu vào đã phơi bày rõ vị trí nào đang mang mặt nạ và những vị trí còn lại mang chữ gì, biến thời gian không cung cấp thêm bất kỳ thông tin nào về các token đang bị ẩn. Do đó, dự đoán tốt nhất tại mỗi vị trí bị che – tức phân phối có điều kiện của token đó khi biết các token lộ diện – hoàn toàn không phụ thuộc vào thời gian :cite:`Ou.Nie.Xue.ea.2025` (Bài tập :exref:`ex_discrete-diffusion-time-agnostic`).

<!--en:e87b8afb-->
Độc giả theo dõi các bài báo gần đây sẽ bắt gặp giới hạn liên tục này dưới một diện mạo khác: *chuỗi Markov thời gian liên tục* che mỗi token còn sống sót với tốc độ tức thời $-\bar{\alpha}'(\tau)/\bar{\alpha}(\tau)$ :cite:`Campbell.Benton.DeBortoli.ea.2022`, rồi đảo ngược quá trình thông qua tỷ số xác suất giữa các chuỗi chỉ khác nhau ở một vị trí token :cite:`Lou.Meng.Ermon.2024`. Đối với hạt nhân hấp thụ, tỷ số xác suất đó chỉ là tích của một hàm thời gian đã biết với phân phối sạch có điều kiện mà mạng của ta dự đoán :cite:`Ou.Nie.Xue.ea.2025`, nên hai góc nhìn thực chất cùng huấn luyện một đối tượng toán học duy nhất.

<!--en:8f35283e-->
Hàm `masked_loss` ước lượng cận biến phân bằng cách lấy ngẫu nhiên một bước $t$ cho mỗi chuỗi, dựa trên lịch `alpha_bar` (mảng chứa các giá trị $\bar{\alpha}_0, \ldots, \bar{\alpha}_T$) và chỉ số mặt nạ `mask_id`; hệ số nhân $T$ giúp một bước lấy mẫu đều trở thành ước lượng không chệch cho tổng trên toàn bộ các bước. Phép lấy tổng gộp qua mọi trục nằm sau trục batch đầu tiên, nên cả thí nghiệm cặp hai token lẫn thí nghiệm ảnh đều dùng chung hàm này. Các mạng của ta vẫn nhận thêm $t/T$ để giữ đồng nhất giao diện hàm xuyên suốt cả chương; Bài tập :exref:`ex_discrete-diffusion-time-agnostic` sẽ đo xem mô hình huấn luyện trên cặp token thực sự dùng tới đầu vào thời gian đó ít ỏi đến mức nào.

<!--en:abad2af4-->
## Lấy mẫu bằng cách mở mặt nạ

<!--en:4906586e-->
Mạng đã huấn luyện cung cấp một phân phối xác suất tại mọi vị trí đang bị che mặt nạ. Quá trình sinh mẫu phải quyết định điền những vị trí nào và điền vào lúc nào.

<!--en:abd82a27-->
### Mở song song và sai số độc lập

<!--en:b91d9d37-->
Quá trình sinh bắt đầu từ chuỗi toàn mặt nạ. Ở bước $t$, một lượt lan truyền xuôi cho ra $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ tại mọi vị trí đang bị che; mỗi vị trí bị che lấy mẫu một token ứng viên và chấp nhận mở ra với xác suất $w_t$. Cũng giống các bộ lấy mẫu Gauss ở :numref:`sec_diffusion-samplers`, ta không muốn tiêu tốn đủ $T$ lần gọi mạng, nên chọn một dãy mức thô hơn $T = t_0 > t_1 > \cdots > t_S = 0$ và nhảy thẳng giữa chúng. Bỏ qua các mức trung gian tương đương với nhân gộp các hạt nhân chuyển, mà theo tính chất thu gọn ở trên thì tích của các hạt nhân hấp thụ lại là một hạt nhân hấp thụ. Bởi vậy, chuỗi thô vẫn giữ nguyên các phân phối biên :eqref:`eq_diffusion-discrete-qbar` tại các mốc của nó và mệnh đề hậu nghiệm áp dụng nguyên vẹn: hàm `unmask` nhảy từ $t_k$ sang $t_{k+1}$ bằng cách mở mỗi token đang bị che với xác suất $(\bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}) / (1 - \bar{\alpha}_{t_k})$.

<!--en:0a499ed3-->
Các quyết định mở vị trí nào hoàn toàn không nhìn vào đầu ra của mạng, nên ta có thể tính trước thời điểm mỗi token xuất hiện. Xác suất tiếp tục nằm dưới mặt nạ $(1 - \bar{\alpha}_{t_{k+1}})/(1 - \bar{\alpha}_{t_k})$ nhân dồn qua các bước nhảy và giản ước lồng nhau: tại mốc $t_k$, một token vẫn còn bị che với xác suất $1 - \bar{\alpha}_{t_k}$ giống hệt như dưới chuỗi thuận. Suy ra nó được mở ra ở bước nhảy thứ $k$ (với $k = 0, \ldots, S - 1$) với xác suất $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$, độc lập với tất cả các vị trí còn lại.

<!--en:3b3d2d0f-->
Dự đoán của mạng tại một bước là phân phối tích trên các vị trí. Do đó, những token cùng mở ra trong một bước nhảy được lấy mẫu độc lập với nhau từ phân phối dự đoán riêng của từng vị trí, trong khi những token mở ra ở các bước nhảy khác nhau được lấy mẫu nối tiếp nhau, token sau lấy điều kiện trên những token đã lộ diện trước đó. Giả thiết độc lập trong cùng một bước nhảy gây thiệt hại bao nhiêu? Ta hãy xét trường hợp nhỏ nhất mà sai số này có thể xuất hiện: chuỗi gồm đúng hai token.

<!--en:4ce8897c-->
Ví dụ xuyên suốt của chương cung cấp ngay bài toán hai token đó. Đó là hỗn hợp ba phân phối Gauss trên mặt phẳng có kỳ vọng $(-2.5, -1.5)$, $(2.5, -1.5)$ và $(0, 2.5)$, trọng số $0.5$, $0.3$ và $0.2$, cùng độ lệch chuẩn $0.5$ (:numref:`sec_diffusion-denoising`). Lượng tử hóa mặt phẳng lên lưới $32 \times 32$ trên miền $[-5, 5]^2$ biến mỗi điểm mẫu thành một cặp token là hai chỉ số ô dọc theo hai trục tọa độ. Bảng xác suất đồng thời $p$ của cặp token gồm ba đốm sáng ứng với ba mode. Hai phân phối biên $p^1$ và $p^2$ có ba gò dọc theo trục thứ nhất nhưng chỉ có hai gò dọc theo trục thứ hai vì hai mode dưới có cùng tung độ. Phân phối tích của hai biên $p^1 \otimes p^2$ lấy mẫu hai token độc lập nhau nên đặt đốm xác suất tại mọi giao điểm giữa gò của trục này với gò của trục kia: tạo thành sáu đốm tất cả, trong đó có ba đốm ma nằm ở nơi hoàn toàn không có dữ liệu thực.

<!--en:9229e90e-->
Bây giờ giả sử ta có một mạng *chính xác tuyệt đối*, luôn xuất ra đúng phân phối có điều kiện thực của mỗi token đang bị che khi biết các token đã mở. Với $S$ bước nhảy chia đều dưới lịch tuyến tính, ta có $\Delta_k = 1/S$ ở mọi bước nhảy, nên biến cố cả hai token cùng mở ra trong một bước nhảy xảy ra với xác suất $S \cdot (1/S)^2 = 1/S$, và khi ấy cặp token được sinh ra từ phân phối tích $p^1 \otimes p^2$. Trong mọi trường hợp còn lại, một token được lấy mẫu trước từ phân phối biên rồi token kia lấy mẫu ở bước sau từ phân phối có điều kiện, nên cặp token tuân theo đúng phân phối thực $p$. Tóm lại, bộ lấy mẫu sinh dữ liệu từ phân phối hỗn hợp

<!--en:98d9a40f-->
Đo theo khoảng cách biến thiên toàn phần (bằng một nửa tổng trị tuyệt đối hiệu của hai bảng xác suất), hỗn hợp này nằm cách $p$ một khoảng đúng bằng $\mathrm{TV}(p^1 \otimes p^2, p)/S$. Sai số giảm tỷ lệ nghịch với số bước lấy mẫu và tăng theo mức độ phụ thuộc lẫn nhau giữa các token.

<!--en:aa78435a-->
Ta có thể nhẩm ngay sai số của bộ lấy mẫu một bước trước khi chạy mã. Ba đốm ma của phân phối tích chiếm tổng khối lượng xác suất là $0.5 \cdot 0.2 + 0.3 \cdot 0.2 + 0.2 \cdot 0.8 = 0.32$, và nếu các đốm không chồng lấn lên nhau thì đây chính là khoảng cách biến thiên toàn phần. Vì xác suất trên từng ô lưới tách thành tích hai tích phân Gauss một chiều, ô mã dưới đây tính chính xác bảng $p$ cùng entropy, thông tin tương hỗ giữa hai token và sai số của bộ lấy mẫu dùng mạng lý tưởng ở bốn mức số bước.

<!--en:62cb2dd9-->
Bộ lấy mẫu một bước đặt sai chỗ $0.314$ khối lượng xác suất – thấp hơn mức dự đoán $0.32$ một chút do các đốm lân cận có phần đuôi chồng nhẹ lên nhau – và khi tăng lên ba mươi hai bước thì sai số giảm xuống chỉ còn $0.010$.

<!--en:bee37495-->
### Mở mặt nạ theo thứ tự độ tự tin

<!--en:9db219f4-->
Nhiều bộ lấy mẫu thực tế không mở mặt nạ theo thứ tự ngẫu nhiên. MaskGIT :cite:`Chang.Zhang.Jiang.ea.2022` và mô hình ngôn ngữ khuếch tán LLaDA :cite:`Nie.Zhu.You.ea.2025` lấy mẫu ứng viên tại mọi vị trí đang bị che, giữ lại những ứng viên có xác suất cao nhất dưới chính phân phối dự đoán của chúng, rồi đắp mặt nạ trở lại cho các vị trí còn lại. Cơ chế *che lại theo độ tự tin* (confidence remasking) này quyết định mở vị trí nào dựa trên chính giá trị vừa bốc được. Liệu làm vậy có tốt hơn thứ tự ngẫu nhiên không? Bảng xác suất hai token trả lời dứt khoát câu hỏi này mà không cần huấn luyện mạng nào. Với hai token, cơ chế che lại theo độ tự tin lấy mẫu đồng thời hai biến từ hai phân phối biên $A \sim p^1$ và $B \sim p^2$, giữ lại giá trị nào có xác suất biên cao hơn, rồi lấy mẫu lại biến kia từ phân phối có điều kiện khi biết biến đã giữ. Bảng phân phối đầu ra của nó có dạng

<!--en:2dd998ac-->
trong đó số hạng thứ nhất ứng với trường hợp giữ mẫu $a$ của token đầu và số hạng thứ hai ứng với trường hợp giữ mẫu $b$ của token thứ hai. Ô mã dưới đây so sánh bảng phân phối này với kết quả của lấy mẫu một bước, hai bước nhảy ngẫu nhiên và thứ tự cố định (lấy token đầu từ phân phối biên rồi lấy token thứ hai từ phân phối có điều kiện).

<!--en:1d3c8edf-->
Khi có phân phối có điều kiện chính xác, bất kỳ thứ tự nào được ấn định trước khi bốc giá trị token – dù từ trái sang phải hay chọn ngẫu nhiên – đều sinh mẫu chính xác tuyệt đối miễn là mỗi bước chỉ mở một token, đúng như hàng thứ tự cố định xác nhận. Hai bước nhảy ngẫu nhiên làm cả hai token mở trùng bước trong một nửa số lần chạy nên cắt đôi sai số của lấy mẫu một bước. Đáng ngạc nhiên là cơ chế che lại theo độ tự tin – dù cũng chỉ mở đúng một token mỗi bước nhưng chọn thứ tự dựa trên giá trị vừa bốc – lại lệch khỏi $p$ xa hơn cả hai bước nhảy ngẫu nhiên, với khoảng cách $0.179$ so với $0.157$. Công thức giải tích chỉ rõ nguyên nhân. Một mẫu rơi vào mode nhỏ sẽ có xác suất biên nhỏ, nên thường thua trong phép so sánh độ tự tin và bị bốc lại từ phân phối có điều kiện theo kẻ thắng – vốn hiếm khi dẫn ngược về mode nhỏ ban đầu. Bộ lấy mẫu này có thiên hướng tìm về các mode lớn: trọng số của mode nhỏ nhất sụt từ $0.2$ xuống chỉ còn khoảng $0.07$, và entropy tụt từ $4.84$ xuống $4.41$ nat. Trên dữ liệu văn bản, entropy thấp hơn thường tạo cảm giác câu chữ trôi chảy hơn, và khi mạng dự đoán chưa hoàn hảo thì việc điền các vị trí dễ trước có thể mang lại lợi ích thực dụng. Tuy nhiên, cận biến phân không hề mô tả bộ lấy mẫu theo độ tự tin này và không thể phát hiện ra độ chệch của nó: cận biến phân chấm điểm dự đoán dưới mặt nạ ngẫu nhiên, tức mô tả bộ lấy mẫu theo thứ tự ngẫu nhiên.

<!--en:87124d53-->
## Bộ khử nhiễu học bằng mạng

<!--en:dca92cf6-->
Cho tới đây mọi con số đều được tính từ bảng phân phối chính xác. Bây giờ ta huấn luyện mạng nơ-ron – trước hết trên bài toán cặp hai token nơi mọi nguồn sai số đều quy kết được rạch ròi, sau đó trên dữ liệu ảnh.

<!--en:cefbc8a2-->
### Hỗn hợp lượng tử hóa

<!--en:68f906cf-->
Mạng cho bài toán cặp nhận đầu vào là mã hóa one-hot của cả hai token (trong đó mặt nạ là giá trị thứ ba mươi ba nằm ở chỉ số $K$) ghép cùng thời gian chuẩn hóa $t/T$, rồi xuất ra các logit trên $32$ giá trị sạch tại từng vị trí. Lịch che là lịch tuyến tính gồm $T = 32$ bước.

<!--en:7c0e1ab8-->
Ta huấn luyện mạng bằng hàm `d2l.train_regression` (:numref:`sec_diffusion-denoising`) trên các mẫu sinh mới liên tục từ hỗn hợp, mỗi batch gồm 512 cặp với bước thời gian lấy mẫu đều cho từng cặp, cùng tốc độ học suy giảm theo hàm cosin qua 6000 lần cập nhật.

<!--en:bd4e1baf-->
Vì chỉ có hai vị trí nên kỳ vọng trong cận biến phân có thể tính chính xác tuyệt đối. Tại mỗi bước thời gian, có ba kiểu mẫu mặt nạ chứa ít nhất một mặt nạ. Một mẫu chứa $m$ mặt nạ xuất hiện với xác suất $u^m (1 - u)^{2 - m}$ trong đó $u = 1 - \bar{\alpha}_t$, còn 1024 cặp giá trị sạch được gia quyền theo bảng xác suất gốc. Trung bình này không bao giờ xuống thấp hơn entropy của bảng – mức âm log-hợp lý trung bình nhỏ nhất mà bất kỳ mô hình nào có thể đạt tới (:numref:`sec_mdl-information_theory`). Vậy một mạng nơ-ron tiến sát giới hạn đó được đến mức nào?

<!--en:06450b94-->
Ta hãy giải tích trước cho một mạng chính xác lý tưởng, ký hiệu $X^1$ và $X^2$ là hai token của một cặp lấy từ bảng. Cận biến phân chấm điểm mỗi token ngay tại bước mà chuỗi ngược mở mặt nạ nó ra: tích giữa trọng số $w_t$ và xác suất $1 - \bar{\alpha}_t$ để token đang bị che ở bước $t$ bằng đúng $\bar{\alpha}_{t-1} - \bar{\alpha}_t$, tức xác suất để chuỗi ngược mở token đó ở bước $t$. Khi hai token được mở ở hai bước khác nhau, token mở trước được dự đoán từ phân phối biên còn token mở sau được dự đoán từ phân phối có điều kiện khi đã biết token trước; tổng chi phí của chúng bằng $H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$, không dư chút nào. Ngược lại, hai token cùng mở trong một bước phải dự đoán độc lập từ hai phân phối biên nên tốn chi phí $H(X^1) + H(X^2)$ thay vì $H(X^1, X^2)$, tức dư ra một lượng đúng bằng thông tin tương hỗ $I(X^1; X^2)$ (:numref:`sec_mdl-mutual-information`). Dưới lịch tuyến tính, mỗi token có xác suất mở tại một bước cố định là $1/T$, nên xác suất cả hai cùng mở chung một bước bằng $T \cdot (1/T)^2 = 1/T$, và mạng chính xác đạt mức cận

<!--en:7304284a-->
(Bài tập :exref:`ex_discrete-diffusion-revealed-together` biến lập luận này thành phép chứng minh chặt chẽ cho mọi lịch che). Không một mạng nào dự đoán độc lập giữa các vị trí có thể xuống thấp hơn mức sàn $4.840 + 0.479/32 \approx 4.855$ nat này. Khi $T \to \infty$, không còn cặp token nào mở trùng bước nữa và mức sàn hạ về đúng bằng entropy.

<!--en:e0b5d0a8-->
Giá trị cận đo được chỉ nằm cao hơn entropy chưa tới hai phần trăm nat: mô hình đã học chuẩn xác phân phối biên của từng token cũng như phân phối có điều kiện khi biết token kia. Hầu như toàn bộ khoảng cách nhỏ đó chính là mức sàn lý thuyết; phần dư riêng do bản thân mạng xấp xỉ chỉ vào cỡ một phần nghìn nat. Mức sàn này không đơn thuần là độ lỏng của phép chặn bất đẳng thức: bộ lấy mẫu ba mươi hai bước dùng mạng chính xác thực sự sinh dữ liệu từ $(1 - 1/32)\, p + (1/32)\, p^1 \otimes p^2$ thay vì từ $p$. Cả cận biến phân lẫn bộ lấy mẫu đều thống nhất về lượng thông tin bị thất thoát.

<!--en:9c2e5bc8-->
Bộ lấy mẫu dùng mạng đã huấn luyện có chịu đúng mức thất thoát như vậy không? Với bài toán hai token, bảng phân phối đầu ra của bộ lấy mẫu có thể tính bằng phép lấy tổng chính xác thay vì mô phỏng lấy mẫu. Mỗi token mở ra ở bước nhảy thứ $k$ với xác suất $\Delta_k$ (biến `pi` trong mã), độc lập với token kia. Hai token mở cùng lúc được bốc từ hai phân phối biên mà mạng dự đoán tại mức đó, còn token mở sau được bốc từ phân phối có điều kiện khi biết giá trị token mở trước. Hàm `conditionals` trích xuất các bảng dự đoán này từ mô hình cặp, và `sampler_table` lấy tổng qua mọi tổ hợp bước nhảy; nếu truyền vào phân phối biên và phân phối có điều kiện thực, hàm phải tái hiện khớp các con số sai số của mạng chính xác đã in ở mục trước.

<!--en:5e326cb0-->
Khi nhận một hàm `cond` có cùng chữ ký với `conditionals`, `sampler_table` lấy tổng qua toàn bộ tổ hợp bước nhảy để lập bảng phân phối đầu ra chính xác của bộ lấy mẫu mở mặt nạ $S$ bước, giúp ta đối chiếu với bảng đồng thời thực `table` cho cả `pair_model` lẫn `exact` qua các mức $S \in \{32, 8, 2, 1\}$:

<!--en:387b6941-->
Cột mạng chính xác tái hiện đúng quy luật $0.314/S$, và bộ lấy mẫu dùng mạng huấn luyện bám sát quy luật đó ở mọi số bước. Sai số riêng của mạng – tức khoảng cách giữa bảng của mạng huấn luyện và bảng của mạng chính xác – giữ ở mức khoảng $0.01$ với mọi $S$. Ở mức ba mươi hai bước, phần sai số mạng này làm tổng khoảng cách tăng gấp đôi từ $0.010$ lên $0.020$, nhưng ở mức một hay hai bước thì nó hầu như không đáng kể. Tăng thêm số bước lấy mẫu không thể xóa bỏ phần sai số này; chỉ một mạng tốt hơn mới giảm được nó.

<!--en:96a67ca5-->
Các ô hình dưới đây hiển thị 2000 cặp dữ liệu gốc đặt cạnh 2000 cặp sinh từ từng bộ lấy mẫu qua hàm `unmask` (mỗi điểm được đặt ngẫu nhiên bên trong ô lưới của nó). Bộ lấy mẫu một bước lấp đầy cả ba đốm ma tại giao điểm giữa cột của mode này với hàng của mode khác.

<!--en:5eee50d2-->
### Ảnh dưới dạng các token nhị phân

<!--en:a21e47ef-->
Hai token phơi bày cơ chế cốt lõi; một bức ảnh cho thấy cơ chế đó vận hành ở quy mô lớn. Khuếch tán che mặt nạ cho ảnh thường hoạt động trên các mã rời rạc của một bộ tách token học được :cite:`Chang.Zhang.Jiang.ea.2022`. Ở đây các điểm ảnh nhị phân đóng vai trò thay thế cho những mã đó vì không cần huấn luyện bộ tách token riêng. Phân ngưỡng Fashion-MNIST tại mức nửa cường độ biến mỗi điểm ảnh thành một token nhận hai giá trị, cộng thêm trạng thái mặt nạ là giá trị thứ ba. Khi ấy mỗi bức ảnh là một chuỗi gồm 784 token sắp trên lưới hai chiều, nên ta có thể dùng ngay kiến trúc U-Net của chương (:numref:`sec_diffusion-images`): mạng nhận mã hóa one-hot gồm ba kênh đầu vào và trả về logit của điểm ảnh sạch trên hai kênh đầu ra. Hàm mất mát và bộ lấy mẫu dùng lại nguyên vẹn từ bài toán cặp token, với lịch tuyến tính $T = 100$ bước và ký hiệu mặt nạ đặt ở chỉ số 2.

<!--en:f8b0eec9-->
Quá trình huấn luyện thực hiện 6000 lần cập nhật trên các batch gồm 128 ảnh với tốc độ học hằng số, kèm trung bình trượt trọng số có chu kỳ bán rã 1000 lần cập nhật.

<!--en:35b02d21-->
Ta ước lượng cận biến phân trên 1000 ảnh kiểm tra tách riêng (mỗi ảnh và mỗi mức dùng một mẫu mặt nạ ngẫu nhiên), rồi đem so với entropy chéo của mô hình xem các điểm ảnh độc lập nhau dựa trên tần suất điểm trắng tại từng tọa độ trong tập huấn luyện.

<!--en:72143753-->
Cận biến phân đạt khoảng 0.17 bit trên mỗi điểm ảnh, so với khoảng 0.70 bit của mô hình điểm ảnh độc lập: quy ra độ dài mã nén, mỗi bức ảnh trang phục kiểm tra chỉ tốn khoảng 135 bit thay vì khoảng 550 bit. Phải thừa nhận rằng mô hình điểm ảnh độc lập là một mốc so sánh yếu, bởi hầu như bất kỳ mô hình nào có nhìn sang các điểm ảnh lân cận đều vượt xa nó. Điều lượt chạy này khẳng định là độ lớn của khoảng cách tiết kiệm được: mô hình hóa sự phụ thuộc giữa các điểm ảnh cắt giảm ít nhất ba phần tư độ dài mã so với giả thiết độc lập, và mạng đã học đủ cấu trúc phụ thuộc đó để đạt mức nén trên. Đối thủ công bằng hơn phải là một mô hình cùng kích thước lần lượt mở từng điểm ảnh một theo thứ tự quét dòng. Ta không huấn luyện mô hình đó ở đây; :numref:`subsec_diffusion-autoregression` sẽ tổng hợp kết quả so sánh giữa khuếch tán che mặt nạ và mô hình sinh từ trái sang phải trên văn bản.

<!--en:26ba011e-->
Bộ lấy mẫu sinh 1000 bức ảnh trong một trăm bước; lưới hình dưới đây hiển thị 48 ảnh đầu tiên.

<!--en:adc0cdf4-->
Phần lớn mẫu sinh ra là hình trang phục nhị phân nhận diện được rõ, tuy thô ráp hơn các mẫu thang xám ở những mục trước; cứ khoảng năm ảnh thì có một ảnh bị vỡ mảnh hoặc gần như trống trơn. Sáu nghìn bước cập nhật khiến mạng U-Net vẫn còn non huấn luyện, nhưng điều đó hoàn toàn chấp nhận được ở đây vì thí nghiệm nhắm vào cận biến phân và ảnh hưởng của số bước nhảy chứ không nhắm tới bức ảnh đẹp nhất. Mỗi bước trong một trăm bước nhảy mở ra trung bình khoảng tám điểm ảnh, lấy mẫu từ những dự đoán đã quan sát toàn bộ các điểm ảnh mở ở các bước nhảy trước. Lưới hình tiếp theo chỉ dùng bốn bước nhảy, mỗi bước mở khoảng 200 điểm ảnh cùng lúc.

<!--en:dd641660-->
Không còn món trang phục nguyên vẹn nào sống sót. Bước nhảy đầu tiên bốc các điểm ảnh độc lập nhau từ dự đoán ứng với ảnh toàn mặt nạ – vốn chỉ biết vùng nào thường có quần áo xuất hiện – rồi mọi bước nhảy kế tiếp lại lấy điều kiện dựa trên đám nhiễu đó. Thứ còn sót lại chỉ là bóng mờ đường viền trang phục (thường giống hình trung bình cộng hơn là một món đồ cụ thể) lốm đốm họa tiết nhiễu bên trong.

<!--en:423a8961-->
Để định lượng tổn thất khi rút xuống bốn bước, ta đếm các *đốm nhiễu lẻ* (speckles) – những điểm ảnh có màu ngược hẳn với cả bốn điểm láng giềng cạnh bên – trên 1000 ảnh của mỗi phương thức, rồi in tỷ lệ kèm sai số chuẩn tính trên 1000 ảnh đó. Lô thứ ba thực hiện tới 784 bước nhảy (trung bình mở đúng một điểm ảnh mỗi bước) nhằm bóc tách xem mức một trăm bước vẫn còn đánh mất điều gì. Lịch một trăm mức gốc của chuỗi không thể chứa đủ ngần ấy bước nhảy: hàm `unmask` làm tròn các mốc về lưới của chuỗi, mà bước nhảy giữa hai mức bằng nhau thì không mở thêm điểm ảnh nào. Do đó, lô này chạy trên một lịch tuyến tính riêng gồm 784 mức. Phần lớn các thời điểm $k/784$ của nó rơi vào khoảng giữa một trăm mốc thời gian mà mạng từng gặp lúc huấn luyện (bảy mốc cuối cùng nằm thấp hơn mốc nhỏ nhất), và đằng nào số lượng điểm ảnh đang bị che cũng đã cho mạng biết chính xác tiến độ thời gian rồi.

<!--en:630b8e2c-->
Dữ liệu thật chỉ có khoảng bốn đốm nhiễu lẻ trên mỗi một nghìn điểm ảnh bên trong, trong khi mẫu sinh bốn bước có mật độ đốm cao gấp khoảng chín lần: đây chính là hiện tượng đốm ma của bài toán cặp một bước khi phóng lên quy mô ảnh. Mẫu sinh một trăm bước có mật độ đốm gấp khoảng hai lần dữ liệu thật, nơi hai nguyên nhân trộn lẫn vào nhau: mỗi bước nhảy vẫn mở đồng thời khoảng tám điểm ảnh, cộng thêm bản thân mạng chưa hoàn hảo sau 6000 lần cập nhật. Hàng kết quả 784 bước tách bạch hai nguyên nhân đó ra. Tăng số bước nhảy làm co nhỏ sai số độc lập nhưng giữ nguyên sai số nội tại của mạng (giống hệt trên bài toán cặp token), và việc giảm xuống trung bình một điểm ảnh mỗi bước nhảy đã xóa bỏ từ hai phần ba đến ba phần tư lượng đốm dư thừa của mẫu một trăm bước. Liệu sự sụt giảm đó có thể chỉ do ngẫu nhiên khi lấy mẫu ảnh không? Cả hai hàng đều sinh từ cùng một mạng duy nhất, nên 1000 bức ảnh của mỗi hàng là nguồn ngẫu nhiên duy nhất trong phép so sánh. Mỗi con số là trung bình trên các ảnh độc lập có sai số chuẩn từ 0.00016 đến 0.0002, nên hiệu hai trung bình có sai số chuẩn khoảng 0.00026; mức giảm đo được lớn gấp khoảng mười lần sai số chuẩn đó. Như vậy, phần lớn tổn thất ở mức một trăm bước đến từ sai số độc lập song song chứ không phải do mạng yếu. Phần dư còn lại – khiến mẫu 784 bước vẫn có mật độ đốm gấp khoảng 1.3 lần dữ liệu thật (cao hơn dữ liệu khoảng bốn lần sai số chuẩn của hiệu) – là tổng của sai số bản thân mạng với chút ít sai số độc lập sót lại khi thỉnh thoảng một điểm ảnh vẫn mở trùng bước với láng giềng của nó; Bài tập :exref:`ex_discrete-diffusion-pairs-revealed`e sẽ tách riêng hai phần nhỏ này.

<!--en:e449282d-->
## Các mô hình lân cận và nhìn lại toàn chương

<!--en:ebfe418b-->
Mục này từ đầu tới giờ khảo sát khuếch tán che mặt nạ như một phương pháp độc lập. Những người láng giềng gần gũi của nó trong sách là các mô hình ngôn ngữ ở :numref:`sec_gpt` và :numref:`sec_transformer`, còn tiền thân của nó là các mục trước của chính chương này.

<!--en:3e62b17a-->
### Khuếch tán và tự hồi quy

<!--en:c39c2aeb-->
Độc giả từng huấn luyện mô hình ngôn ngữ ở :numref:`sec_gpt` hẳn sẽ muốn biết nó liên hệ thế nào với mô hình vừa học. Các bảng xác suất hai token giải đáp ngay điều đó một khi ta phân loại các bộ lấy mẫu theo số lượng token mở ra ở mỗi bước.

<!--en:ab02578d-->
Nếu mở đúng một token mỗi bước theo thứ tự cố định từ trái sang phải, bộ lấy mẫu mang đúng hình thức của mô hình ngôn ngữ trong :numref:`sec_gpt`. Các phân phối có điều kiện của nó là dự đoán của mạng trên những đầu vào có phần tiền tố đã mở và phần đuôi phía sau bị che mặt nạ. Trên bài toán cặp hai token, đây chính là hàng thứ tự cố định trong bảng so sánh bốn chiến lược mở, có khoảng cách $0.000$ tới $p$: khi có phân phối có điều kiện chính xác, chuỗi mở từng token một là chính xác tuyệt đối và hàm mất mát của nó bằng đúng entropy.

<!--en:2e15e121-->
Nếu mở một token mỗi bước theo thứ tự ngẫu nhiên đều, bộ lấy mẫu trở thành *mô hình tự hồi quy bất biến thứ tự* :cite:`Uria.Murray.Larochelle.2014`, có hàm mất mát là trung bình âm log-hợp lý trên mọi thứ tự hoán vị. :citet:`Hoogeboom.Gritsenko.Bastings.ea.2022` chứng minh rằng hàm mất mát trung bình này trùng khít với cận thời gian liên tục ở :numref:`subsec_diffusion-masked-ce` đối với một mạng bỏ qua đầu vào thời gian (Bài tập :exref:`ex_discrete-diffusion-order-agnostic` suy ra đồng nhất thức này qua tích phân Beta), còn :citet:`Ou.Nie.Xue.ea.2025` chỉ ra rằng việc bỏ qua thời gian không làm mất mát gì vì dự đoán tốt nhất cho một token bị che chỉ phụ thuộc vào những token đã mở. Như vậy, huấn luyện mô hình khuếch tán che mặt nạ chính là huấn luyện mô hình ngôn ngữ trên mọi thứ tự sinh cùng một lúc. Đối với mạng lý tưởng, mọi thứ tự đều cho cùng độ hợp lý đồng thời bằng đúng entropy của dữ liệu, nên cận thời gian liên tục hoàn toàn chặt. Đó chính là ý nghĩa của mức sàn trên cặp hai token khi nhìn từ góc độ thứ tự mở: khi $T \to \infty$, không còn hai token nào bị mở trùng bước nên lượng dư $I/T$ triệt tiêu.

<!--en:302980fc-->
Khi mở nhiều token cùng lúc trong một bước, bộ lấy mẫu phải trả giá bằng sai số độc lập: trên bài toán cặp, $S$ bước nhảy kéo một tỷ phần $1/S$ khối lượng xác suất rơi sang tích các phân phối biên, và cận $T$ bước dâng cao thêm $I/T$. Đổi lại, chỉ cần $S$ lần gọi mạng để sinh trọn $L$ token, trong khi mô hình sinh từ trái sang phải bắt buộc phải gọi $L$ lần.

<!--en:6510aee3-->
Tuy nhiên, chi phí của một lần gọi mạng ở hai bên không bằng nhau. Mô hình sinh từ trái sang phải có lưu bộ nhớ đệm khóa và giá trị (:numref:`sec_kv-cache`) nên mỗi bước chỉ xử lý đúng một token mới. Ngược lại, bộ khử nhiễu hai chiều không có mặt nạ nhân quả, nên mỗi khi một token mới lộ diện là kích hoạt tại mọi vị trí đều thay đổi theo, không thể tận dụng bộ nhớ đệm và mỗi lần gọi mạng là một lượt tính đầy đủ qua toàn bộ $L$ vị trí. Đếm theo số lượt đi qua từng vị trí token, tổng khối lượng tính toán là khoảng $L$ so với $S L$. Bởi vậy, giải mã song song tiết kiệm số bước tuần tự – qua đó giảm độ trễ thời gian thực – nhưng tổng số phép tính số học thường lại cao hơn. Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` gỡ lại một phần chi phí này bằng cách tái sử dụng bộ nhớ đệm xấp xỉ qua các bước, còn khuếch tán theo khối :cite:`Arriola.Gokaslan.Chiu.ea.2025` giải mã lần lượt từng khối một kèm bộ nhớ đệm chính xác trên những khối đã hoàn tất.

<!--en:5ca15a75-->
Ở đầu cực bên kia là BERT :cite:`Devlin.Chang.Lee.ea.2018`, mô hình giấu đi 15% số token của văn bản rồi dự đoán chúng từ ngữ cảnh hai phía; mô hình ngôn ngữ che mặt nạ trong :numref:`sec_transformer` cũng làm y như vậy khi che từng byte với xác suất 15%. Nếu thu hẹp về đúng một mức che duy nhất đó, hàm mất mát :eqref:`eq_diffusion-masked-loss` trở thành hàm mục tiêu dự đoán token bị che – tức tổng âm log-hợp lý của các token bị ẩn – sai khác chi tiết nhỏ là BERT thay một số mặt nạ bằng token ngẫu nhiên hoặc giữ nguyên token gốc. Nói cách khác, mô hình ngôn ngữ che mặt nạ chính là mô hình khuếch tán rời rạc chỉ có một bước :cite:`Austin.Johnson.Ho.ea.2021`, nhưng là mô hình mới chỉ nhìn thấy một tỷ lệ che cố định; nếu cho bộ lấy mẫu xuất phát từ chuỗi toàn mặt nạ, mạng sẽ gặp những đầu vào khác xa mọi dữ liệu nó từng được học.

<!--en:969f7786-->
Nằm giữa hai thái cực đó là các mô hình ngôn ngữ khuếch tán hiện đại, sử dụng bộ khử nhiễu là mạng transformer bỏ mặt nạ nhân quả, mở rộng từ vựng thêm một mục cho $[\textrm{M}]$ và không truyền đầu vào thời gian :cite:`Nie.Zhu.You.ea.2025`. Chúng mang lại lợi thế gì? Không phải lợi thế về độ hợp lý khi dữ liệu dồi dào: nếu luôn có dữ liệu mới suốt quá trình học, khuếch tán che mặt nạ tốn chi phí tính toán gấp một hằng số lần so với mô hình tự hồi quy để chạm tới cùng mức mất mát :cite:`Nie.Zhu.Du.ea.2025`. Nhưng khi dữ liệu khan hiếm và phải lặp lại nhiều vòng, khuếch tán che mặt nạ lại có thể vượt lên :cite:`Prabhudesai.Wu.Zadeh.ea.2025` – hiện tượng được nhóm tác giả lý giải là nhờ các mặt nạ ngẫu nhiên đóng vai trò tăng cường dữ liệu tự nhiên. Lý lẽ thuyết phục nhất cho dòng mô hình này nằm ở khả năng giải mã song song (ghi nhiều token trong mỗi lần gọi mạng nên giảm số bước tuần tự) và khả năng điền khuyết tự nhiên khi cần lấy điều kiện đồng thời trên văn bản ở cả hai phía khoảng trống.

<!--en:f855e60b-->
### Nhìn lại các mô hình khuếch tán

<!--en:e235f60e-->
Không kể mục đọc thêm, chương học kết thúc tại đây và khép lại luôn phần Chủ đề nâng cao của cuốn sách, vì vậy chúng ta hãy cùng nhìn lại toàn cảnh một lần. Một ý tưởng xuyên suốt đã nâng đỡ mọi mục trong chương: một mạng biết dự đoán điểm dữ liệu sạch từ điểm bị nhiễu ở mọi mức nhiễu chính là một mô hình sinh, và bộ lấy mẫu biến chuỗi dự đoán đó thành dữ liệu mới thông qua phép tích phân. Đối với token rời rạc, điểm nhiễu trở thành chuỗi bị xóa một phần, dự đoán trở thành phân phối xác suất trên các giá trị bị xóa và phép tích phân trở thành chuỗi bước mở mặt nạ; toàn bộ cấu trúc cận biến phân chuyển sang nguyên vẹn không đổi.

<!--en:63601d02-->
Mỗi mảnh ghép trong lời giải đó đều đi kèm một nhược điểm riêng mà người làm thực hành nào cũng sẽ chạm mặt. Mật độ xác suất chỉ thu được dưới dạng cận biến phân, và hàm trọng số cho cận chặt nhất lại không phải hàm trọng số cho mẫu sinh đẹp nhất (:numref:`sec_diffusion-design-space`). Bài toán hồi quy đơn giản thay thế được trò chơi đối kháng đỏng đảnh ở :numref:`chap_gans`, nhưng đổi lại quá trình lấy mẫu phải gọi mạng lặp đi lặp lại rất nhiều lần: một nghìn lần cho chuỗi DDPM nguyên thủy, vài chục lần khi có bộ giải ODE tốt (:numref:`sec_diffusion-samplers`), và chỉ rút xuống vài lần sau một đợt huấn luyện thứ hai nhằm chưng cất sang mạng trò (:numref:`sec_diffusion-few-step`). Không gian tiềm ẩn giúp xử lý ảnh lớn với chi phí khả thi nhưng buộc phải gánh thêm mô hình thứ hai là bộ tự mã hóa được huấn luyện trước rồi đóng băng (:numref:`sec_diffusion-latent`). Còn trên văn bản, sinh nhiều token trong một lần gọi mạng làm phát sinh sai số độc lập, đồng thời bộ lấy mẫu hấp thụ không thể rút lại những chữ đã trót viết ra.

<!--en:55fcb1bb-->
Nhiều câu hỏi lớn vẫn đang bỏ ngỏ. Các mạng trò ít bước huấn luyện dọc theo quỹ đạo của mạng thầy vẫn còn thua nhẹ so với thầy. Những mạng trò bắt kịp hoặc vượt qua thầy đều phải bổ sung thêm một bộ phê bình vào bài toán khớp phân phối, chấp nhận từ bỏ ánh xạ tất định từ nhiễu sang mẫu (:numref:`sec_diffusion-few-step`). Hiện cũng chưa ai tìm ra một hàm trọng số duy nhất đồng thời tối ưu cả độ hợp lý lẫn chất lượng mẫu sinh. Câu hỏi liệu khoảng cách chi phí tính toán giữa khuếch tán che mặt nạ và tự hồi quy trên văn bản có còn tồn tại ở những quy mô khổng lồ nhất hay không đang được phân định bởi những thí nghiệm lớn hơn rất nhiều so với phạm vi cuốn sách này[; phần Mô hình ngôn ngữ sẽ quay lại các mô hình ngôn ngữ khuếch tán trong số những kiến trúc được khảo sát (:numref:`sec_lm_architectures_fr`)]{.content-visible when-profile="staging"}.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:149affee-->
Khuếch tán rời rạc làm nhiễu các token phạm trù thông qua các ma trận chuyển trạng thái ngẫu nhiên theo hàng $\mathbf{Q}_t$; dưới hạt nhân hấp thụ, mỗi token sống sót qua $t$ bước với xác suất $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$ và nếu không sẽ bị thay bằng mặt nạ $[\textrm{M}]$. Cận biến phân trên âm log-hợp lý rút gọn thành tổng có trọng số của các hàm entropy chéo trên những vị trí bị che với trọng số $w_t = (\bar\alpha_{t-1} - \bar\alpha_t)/(1 - \bar\alpha_t)$ (bằng $1/t$ dưới lịch tuyến tính) và có giới hạn thời gian liên tục là $\int_0^1 \frac{1}{u}\, \mathbb{E}_u[\ell]\, du$, nơi cơ chế che độc lập làm cho phân phối dự đoán token sạch tối ưu tại mỗi ô bị che không còn phụ thuộc vào thời gian. Vì mô hình ngược phân tích thành tích độc lập qua các vị trí trong từng bước, việc mở mặt nạ đồng thời nhiều token gây ra sai số độc lập: trên phân phối hai token $p$, $S$ bước nhảy tuyến tính chia đều lấy mẫu từ $(1 - 1/S)p + (1/S)p^1 \otimes p^2$ với sai số biến thiên toàn phần tỷ lệ thuận với $1/S$, đồng thời mức sàn của cận $T$ bước cao hơn entropy $H(X^1, X^2)$ một lượng $I(X^1; X^2)/T$. Nhìn qua lăng kính lịch mở mặt nạ, khuếch tán che mặt nạ kết nối tự nhiên các mô hình chuỗi kinh điển: mở từng token một từ trái sang phải thu lại mô hình tự hồi quy (:numref:`sec_gpt`), mở từng token một theo thứ tự ngẫu nhiên thu lại tự hồi quy bất biến thứ tự, và chỉ huấn luyện tại một tỷ lệ che cố định $u = 0.15$ thu lại BERT (:numref:`sec_transformer`).

<!--en:2294243a-->
## Bài tập

<!--en:26f0478c-->
1. **Hạt nhân đều.** Giả sử chuỗi thuận sử dụng hạt nhân đều
   $\mathbf{Q}_t = (1 - \beta_t)\, \mathbf{I} + \beta_t\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$
   với $\beta_t > 0$ ở mọi bước.
    1. Hãy chứng minh rằng
       $\bar{\mathbf{Q}}_t = \bar{\alpha}_t\, \mathbf{I} + (1 - \bar{\alpha}_t)\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$
       và $\mathbf{x}_t = \mathbf{x}_0$ xảy ra với xác suất
       $\bar{\alpha}_t + (1 - \bar{\alpha}_t)/K$. Vì vậy, một token mang giá trị cụ thể ở
       bước $t$ vẫn có thể là kết quả đã bị lấy mẫu lại. Câu hỏi nào
       về mọi vị trí trong chuỗi mà mạng bắt buộc phải trả lời dưới hạt nhân này
       nhưng không cần trả lời dưới hạt nhân hấp thụ?
    1. Hãy suy ra phân phối hậu nghiệm
       $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ từ
       :eqref:`eq_diffusion-discrete-posterior` bằng cách xét riêng hai trường hợp
       $\mathbf{x}_t = \mathbf{x}_0$ và $\mathbf{x}_t \neq \mathbf{x}_0$.
       Hãy chứng minh rằng với $t \geq 2$, toàn bộ $K$ giá trị trong từ vựng
       đều có xác suất hậu nghiệm dương, khác hẳn hậu nghiệm hai điểm
       :eqref:`eq_diffusion-masked-posterior`.
    1. Các số hạng phân kỳ trong cận biến phân so sánh hậu nghiệm này với
       mô hình ngược tại mọi vị trí trong chuỗi. Vì sao chúng tốn kém chi phí tính toán
       hơn so với biểu thức lấy tổng trong :eqref:`eq_diffusion-masked-loss`?
   :exlabel:`ex_discrete-diffusion-uniform-kernel`

<!--en:5c2cb4c8-->
1. [code] **Các cặp mở mặt nạ cùng lúc.** Giả sử bộ lấy mẫu sử dụng dãy mức
   $T = t_0 > t_1 > \cdots > t_S = 0$ dưới một lịch che thỏa mãn
   $\bar{\alpha}_0 = 1$ và $\bar{\alpha}_T = 0$, đồng thời ký hiệu
   $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$ là độ tăng của
   $\bar{\alpha}$ ở bước nhảy thứ $k$ với $k = 0, \ldots, S - 1$.
    1. Trên chuỗi thô đi qua các mức $t_k$, mỗi token được
       mở mặt nạ ở bước nhảy $k$ với xác suất $\Delta_k$, độc lập với
       các vị trí khác. Hãy chứng minh rằng hai token bất kỳ cùng mở mặt nạ trong một
       bước nhảy với xác suất $\rho = \sum_k \Delta_k^2$, và trong số mọi bộ
       $S$ số gia có tổng bằng một thì các số gia bằng nhau
       $\Delta_k = 1/S$ làm cực tiểu hóa $\rho$.
    1. Hãy chứng minh rằng khi dùng mạng chính xác, bộ lấy mẫu sinh cặp hai token
       của hỗn hợp lượng tử hóa theo phân phối
       $(1 - \rho)\, p + \rho\, p^1 \otimes p^2$.
    1. Đối với chuỗi dài $L$ token và các số gia bằng nhau, hãy tính
       số lượng cặp token kỳ vọng bị mở mặt nạ trùng bước nhảy. Cần bao nhiêu
       bước để giữ con số kỳ vọng đó nhỏ hơn một khi $L = 1024$? Vì sao phép đếm tất cả các cặp như vậy
       lại phóng đại quá mức sai số thực tế của bộ lấy mẫu trên dữ liệu văn bản?
    1. Một bước nhảy không mở thêm được token nào sẽ giữ nguyên đầu vào của bước nhảy
       kế tiếp. Do đó, một bộ lấy mẫu dùng mạng bỏ qua đầu vào thời gian – giống như mạng chính xác
       theo Bài tập :exref:`ex_discrete-diffusion-time-agnostic`a –
       có thể bốc trước toàn bộ quyết định mở mặt nạ rồi chỉ gọi mạng
       ở những bước nhảy thực sự mở ít nhất một token. Hãy chứng minh rằng
       với $S$ bước nhảy chia đều dưới lịch tuyến tính, số lần gọi mạng kỳ vọng
       bằng $S\, (1 - (1 - 1/S)^L)$ cho chuỗi $L$ token. Hãy tính giá trị số
       cho bài toán cặp với $S = 32$, cho ảnh nhị phân với $S = 100$
       và $S = 784$, cũng như cho $L = S = 1024$.
    1. Các mẫu sinh 784 bước ở :numref:`subsec_diffusion-binary-images`
       vẫn giữ lại từ một phần tư đến một phần ba lượng đốm nhiễu dư thừa của mẫu một trăm bước.
       Hãy chứng minh rằng với $S$ bước nhảy chia đều, một điểm ảnh bên trong mở trùng bước nhảy
       với ít nhất một trong bốn láng giềng cạnh bên của nó với xác suất
       $1 - (1 - 1/S)^4$, rồi tính giá trị cho $S = 4$, $100$ và $784$.
       Sau đó hãy huấn luyện `unet` với số lần cập nhật gấp đôi rồi đếm lại mật độ đốm nhiễu
       ở 100 và 784 bước nhảy. Con số nào giảm xuống, và điều đó cho biết
       bao nhiêu phần trong lượng đốm dư thừa còn lại là lỗi của bản thân mạng?
   :exlabel:`ex_discrete-diffusion-pairs-revealed`

<!--en:33f94ad5-->
1. **Hai cách tham số hóa chuỗi ngược.** ● Mô hình ngược
   :eqref:`eq_diffusion-x0-parameterization` lấy trung bình hậu nghiệm trực tiếp theo
   phân phối dự đoán của mạng. Thay vào đó, :citet:`Austin.Johnson.Ho.ea.2021`
   đặt

   $$p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \propto \sum_{\hat{\mathbf{x}}_0} q(\mathbf{x}_{t-1}, \mathbf{x}_t \mid \hat{\mathbf{x}}_0)\, \tilde{p}_{\boldsymbol{\theta}}(\hat{\mathbf{x}}_0 \mid \mathbf{x}_t)$$

   ứng với đầu ra mạng $\tilde{p}_{\boldsymbol{\theta}}$, tức nhân lại trọng số mỗi
   ứng viên theo $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$.
   Đối với hầu hết hạt nhân làm nhiễu, hai dạng này khác nhau.
   Ký hiệu $q(\mathbf{x}_0 \mid \mathbf{x}_t)$ và
   $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ là các phân phối có điều kiện của
   quá trình thuận khởi phát từ phân phối dữ liệu thực.
    1. Xét trường hợp một token duy nhất. Hãy chứng minh rằng nếu dự đoán trong
       :eqref:`eq_diffusion-x0-parameterization` bằng đúng
       $q(\mathbf{x}_0 \mid \mathbf{x}_t)$ thì mô hình ngược trùng với bước chuyển ngược
       thực sự $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ đối với
       mọi hạt nhân chuyển.
    1. Hãy chứng minh rằng dưới hạt nhân hấp thụ, trọng số
       $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$ có cùng giá trị cho mọi
       ứng viên sạch tại một vị trí đang bị che, nhờ đó hai cách tham số hóa hoàn toàn trùng nhau.
   :exlabel:`ex_discrete-diffusion-two-forms`

<!--en:cca70f0f-->
1. [code] **Dự đoán không phụ thuộc thời gian.** ● Mục này đã lập luận rằng dưới
   hạt nhân hấp thụ, dự đoán tối ưu tại một vị trí bị che không phụ thuộc
   vào bước thời gian $t$ :cite:`Ou.Nie.Xue.ea.2025`.
    1. Hãy trình bày lập luận đó thành một chứng minh ngắn gọn. Chứng minh sử dụng tính chất nào của
       quá trình thuận hấp thụ? Kết luận tương tự có còn đúng cho
       hạt nhân đều hay không?
    1. Mô hình ngôn ngữ che mặt nạ ở :numref:`sec_transformer` che độc lập từng
       token với xác suất 15%. Theo câu (a), các dự đoán chính xác của nó
       cũng chính là dự đoán mà bộ lấy mẫu khuếch tán cần tại những mẫu mặt nạ có
       mật độ che tương đương. Với chuỗi dài $L = 512$ token, hãy tìm khoảng biến thiên của
       tỷ lệ token bị che mà mô hình đó thường gặp lúc huấn luyện (chẳng hạn trong phạm vi
       ba độ lệch chuẩn quanh mức 15%). Trong một lượt sinh bắt đầu từ chuỗi toàn mặt nạ
       qua $S = 512$ mức chia đều dưới lịch tuyến tính, có bao nhiêu phần trăm số bước đưa vào
       mạng một tỷ lệ che nằm trong khoảng quen thuộc đó?
    1. Mạng `MaskedMLP` vẫn nhận thời gian làm đầu vào. Hãy cố định mẫu mặt nạ mà ở đó
       token thứ nhất bị che còn token thứ hai lộ diện, rồi tính
       dự đoán của `pair_model` cho cả 32 giá trị của token thứ hai
       tại $t \in \{1, 16, 31\}$, tức tại các đầu vào thời gian $t/32$. Sau đó
       hãy tính hai loại phân kỳ Kullback–Leibler (đều lấy trung bình theo
       phân phối biên của token thứ hai): phân kỳ của dự đoán tại
       $t = 16$ và tại $t = 31$ so với dự đoán tại $t = 1$, cùng phân kỳ của
       dự đoán tại từng mốc $t$ so với phân phối có điều kiện chính xác từ `table`
       (kẹp dưới xác suất ở $10^{-12}$). Độ lớn tương đối giữa hai loại phân kỳ này
       cho thấy mạng đã huấn luyện sử dụng đầu vào thời gian tới mức nào?
   :exlabel:`ex_discrete-diffusion-time-agnostic`

<!--en:833e0253-->
1. [code] **Mức sàn của mạng chính xác.** ● Xét một lịch che có
   $\bar{\alpha}_0 = 1$, $\bar{\alpha}_T = 0$ với các số gia
   $\Delta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$, và xét cặp hai
   token của hỗn hợp lượng tử hóa.
    1. Hãy chứng minh rằng giá trị cận :eqref:`eq_diffusion-masked-loss` của mạng chính xác,
       lấy trung bình trên bảng phân phối thực, bằng

       $$H(X^1, X^2) + I(X^1; X^2) \sum_{t=1}^{T} \Delta_t^2.$$

       Hãy viết tường minh số hạng ở bước $t$ qua ba mẫu mặt nạ cùng xác suất tương ứng;
       tổng lồng nhau của $(1 - \bar{\alpha}_t)^2$ sẽ rút gọn tổng theo $t$.
       Hãy kiểm tra rằng lịch tuyến tính cho ra
       $H(X^1, X^2) + I(X^1; X^2)/T$.
    1. Hãy tính tổng trên dưới dạng đóng và tính giá trị số tại $T = 32$ cho lịch bậc hai $\bar{\alpha}_t = 1 - (t/T)^2$,
       rồi so sánh mức sàn thu được với mức sàn của
       lịch tuyến tính. Vì sao cách chọn lịch không còn quan trọng nữa khi
       $T \to \infty$?
    1. Hãy viết một hàm có cùng giao diện lời gọi như `MaskedMLP` trả về
       logarit của các phân phối có điều kiện chính xác tính từ
       `table`, và trả về logarit phân phối biên khi cả hai token đều bị che (kẹp dưới
       xác suất ở $10^{-12}$). Hãy truyền hàm này vào `exact_bound` lần lượt với từng
       lịch trong hai lịch trên làm đối số `alpha_bar`.
    1. Hãy huấn luyện `MaskedMLP` bằng `masked_loss` dưới lịch ở câu (b)
       với cùng bộ siêu tham số đã dùng cho `pair_model`, rồi so sánh cận chính xác của nó
       với mức sàn tương ứng cũng như với cận chính xác của `pair_model`.
   :exlabel:`ex_discrete-diffusion-revealed-together`

<!--en:9baa5984-->
1. **Cận tự hồi quy bất biến thứ tự.** ● Giả sử mạng không phụ thuộc thời gian giống như
   mạng chính xác ở Bài tập
   :exref:`ex_discrete-diffusion-time-agnostic`a, và ký hiệu
   $\ell(i, U) = -\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_0^U)$
   là mất mát tại vị trí $i$ khi tập hợp các vị trí đang mở mặt nạ đúng bằng $U$.
   Khi ấy, giới hạn thời gian liên tục của cận biến phân trong
   :numref:`subsec_diffusion-masked-ce` – viết dưới dạng tích phân theo
   xác suất che $u$ – trở thành tổng có trọng số của các mất mát
   $\ell(i, U)$ với $i \notin U$.
   :citet:`Hoogeboom.Gritsenko.Bastings.ea.2022` và
   :citet:`Ou.Nie.Xue.ea.2025` chứng minh rằng tích phân đó đúng bằng âm log-hợp lý kỳ vọng của mô hình tự hồi quy
   bất biến thứ tự :cite:`Uria.Murray.Larochelle.2014`,

   $$\mathbb{E}_{\sigma} \Big[ \sum_{k=1}^{L} -\log p_{\boldsymbol{\theta}}\big(\mathbf{x}_0^{\sigma(k)} \mid \mathbf{x}_0^{\sigma(1)}, \ldots, \mathbf{x}_0^{\sigma(k-1)}\big) \Big],$$

   trong đó $\sigma$ là một hoán vị ngẫu nhiên đều của $L$ vị trí.
    1. Hãy tìm trọng số đứng trước $\ell(i, U)$ trong tích phân khi
       $|U| = L - m$. Tích phân Beta
       $\int_0^1 u^{m-1} (1 - u)^{L-m}\, du = (m-1)!\, (L-m)! / L!$
       cho phép tính gọn trọng số này.
    1. Hãy tìm xác suất để một thứ tự hoán vị ngẫu nhiên mở toàn bộ các vị trí thuộc
       $U$ trước rồi mở tiếp đúng vị trí $i$ ngay sau đó, từ đó kết luận hai
       biểu thức hoàn toàn bằng nhau.
    1. Đối với mạng chính xác, mọi thứ tự hoán vị đều cho cùng một giá trị. Giá trị đó
       là đại lượng nào? Hãy đối chiếu với Bài tập
       :exref:`ex_discrete-diffusion-revealed-together`a khi
       $T \to \infty$.
    1. Hãy dùng bất đẳng thức Jensen để chứng minh rằng biểu thức trên cũng là cận trên cho
       âm log-hợp lý của mô hình sinh bằng cách chọn ngẫu nhiên đều một thứ tự hoán vị
       rồi lấy mẫu lần lượt các token theo thứ tự đó.
   :exlabel:`ex_discrete-diffusion-order-agnostic`

<!--en:330b9b57-->
1. [extended] **Mô hình ngôn ngữ khuếch tán che mặt nạ.** ●●
   :citet:`Prabhudesai.Wu.Zadeh.ea.2025` ghi nhận rằng các mô hình khuếch tán che mặt nạ
   khai thác dữ liệu lặp lại nhiều vòng hiệu quả hơn các mô hình tự hồi quy.
   Bài tập này chủ đích lặp lại dữ liệu huấn luyện để kiểm chứng. Hãy dùng các cửa sổ mức ký tự
   `d2l.TimeMachine(batch_size=64, num_steps=128,
   tokenization='char', num_train=100000, num_val=3000)` trong
   :numref:`sec_text-sequence`, nơi 100 000 cửa sổ huấn luyện bắt đầu tại
   100 000 vị trí đầu tiên của tác phẩm *The Time Machine*; 2000 bước cập nhật trên
   các minibatch gồm 64 cửa sổ dài 128 ký tự sẽ quét qua các vị trí
   này khoảng 160 lần.
    1. Hãy huấn luyện mô hình `GPT` của :numref:`sec_gpt` trên các cửa sổ này trong 2000
       bước cập nhật bằng công thức chuẩn `LMOptimizer`, ghi lại mất mát huấn luyện và
       mất mát kiểm định sau mỗi 200 bước. Mất mát kiểm định đạt cực tiểu ở bước cập nhật nào,
       và hai đường mất mát diễn biến ra sao sau mốc đó?
    1. Hãy xây dựng bộ khử nhiễu dưới dạng lớp con của `d2l.GPT` với `vocab_size + 1`
       token (token cuối cùng là mặt nạ) cùng hàm lan truyền xuôi nhận đối số
       thời gian nhưng bỏ qua không dùng, đúng như lập luận lý thuyết trong mục cho phép. (Gợi ý: để
       gỡ bỏ mặt nạ nhân quả, hãy ghi đè lớp lồng bên trong `CausalAttention`
       và gọi hàm chú ý gộp của framework mà không truyền mặt nạ.) Hãy huấn luyện
       mô hình bằng `masked_loss` với lịch tuyến tính `alpha_bar` gồm $T = 128$ bước
       trong 2000 lần cập nhật.
    1. Cứ sau mỗi 200 lần cập nhật, hãy ước lượng cận biến phân theo đơn vị bit trên mỗi ký tự trên tập
       cửa sổ kiểm định bằng cách lấy trung bình vài mẫu mặt nạ cho mỗi cửa sổ. Hãy vẽ đường cong này đặt cạnh
       mất mát kiểm định của `GPT` quy đổi sang bit trên mỗi ký tự. Hãy so sánh
       giá trị tốt nhất của mỗi đường cũng như bước cập nhật đạt giá trị đó.
       Hãy lưu ý rằng cận của bộ khử nhiễu sẽ nằm cao hơn rõ rệt so với mất mát của `GPT`
       ở mọi bước trước khi `GPT` bắt đầu quá khớp: khoảng chênh đó chính là
       hệ số chi phí tính toán mà các nghiên cứu quy mô lớn đã đo được chứ không phải lỗi lập trình.
    1. Hãy tiếp tục huấn luyện bộ khử nhiễu lên tới 8000 bước cập nhật nếu tại mốc 2000 bước cận của nó
       vẫn đang giảm. Mô hình nào bắt đầu quá khớp muộn hơn? Việc huấn luyện trên
       các cửa sổ bị đục lỗ ngẫu nhiên làm thay đổi khả năng học vẹt một cửa sổ lặp lại nhiều lần
       của bộ khử nhiễu như thế nào?
    1. Hãy sinh các đoạn văn bản mẫu với $S \in \{128, 32, 8\}$ bước và đối chiếu
       với mẫu sinh từ `GPT`. Các mẫu sinh ít bước bộc lộ lỗi ở đâu? Hãy liên hệ
       những lỗi đó với kết quả của Bài tập
       :exref:`ex_discrete-diffusion-pairs-revealed`c.
   :exlabel:`ex_discrete-diffusion-language-model`

<!--en:f3582890-->
[Thảo luận](https://d2l.discourse.group/t/36825)

<!--en:c85731cf-->
Mô hình khuếch tán rời rạc và che mặt nạ<br>**ma trận chuyển trạng thái Q_t · hạt nhân hấp thụ (che mặt nạ) · ELBO entropy chéo có trọng số · mở mặt nạ song song và sai số độc lập · BERT so với GPT**

<!--en:53c2d012-->
::: {.slide title="Vì sao token rời rạc cần cơ chế làm nhiễu phi Gauss"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:ea924ed9-->
- **Không thể cộng vector liên tục:** Cộng $0.3\,\boldsymbol\epsilon$ vào chỉ số token `412` (*"cat"*) là vô nghĩa – các định danh phạm trù không mang cấu trúc mêtric Euclid.

<!--en:43a97739-->
- **Nút thắt tuần tự của GPT:** Giải mã tự hồi quy chuỗi dài $L = 1{,}024$ token đòi hỏi $1{,}024$ lời gọi mạng nối tiếp nhau, mỗi lượt chỉ sinh thêm đúng một token mới nhờ bộ nhớ đệm.

<!--en:eacbfd40-->
- **Khuếch tán rời rạc (Austin và cộng sự, 2021; Sahoo và cộng sự, 2024):** Xóa dần token thành mặt nạ $[\textrm{M}]$ qua chuỗi Markov rồi huấn luyện bộ khử nhiễu hai chiều để mở mặt nạ song song nhiều token cùng lúc.

<!--en:22bea60c-->
::: {.slide title="Chuỗi thuận rời rạc qua ma trận chuyển trạng thái"}

<!--en:cb4c730e-->
[Chuỗi Markov trên bộ từ vựng hữu hạn]{.kicker}

<!--en:f7f2f967-->
- **Ma trận chuyển ngẫu nhiên theo hàng:** Với vector hàng one-hot $\mathbf{x} \in \{0, 1\}^K$, phần tử $[\mathbf{Q}_t]_{ij} = P(i \to j)$ làm nhiễu độc lập từng vị trí.

<!--en:434d3343-->
- **Hậu nghiệm Bayes chính xác:** Khi biết hai đầu $(\mathbf{x}_0, \mathbf{x}_t)$, phân phối của trạng thái liền trước là tích từng phần tử ($\odot$) giữa xác suất lùi và xác suất tiến:
  $$q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \mathrm{Cat}\!\left(\frac{\mathbf{x}_t\mathbf{Q}_t^\top \odot \mathbf{x}_0\bar{\mathbf{Q}}_{t-1}}{\mathbf{x}_0\bar{\mathbf{Q}}_t\mathbf{x}_t^\top}\right)$$

<!--en:96d89b4e-->
::: {.slide title="Ví dụ minh họa: hậu nghiệm lật bit nhị phân qua hai bước"}

<!--en:174040a0-->
[Tính tay hậu nghiệm thuận rời rạc]{.kicker}

<!--en:cd136347-->
- **Phép lật nhị phân đối xứng $10\%$ ($\mathbf{Q}_1 = \mathbf{Q}_2$):** Xuất phát từ $\mathbf{x}_0 = (1, 0)$ và quan sát thấy $\mathbf{x}_2 = (0, 1)$ sau hai bước nghĩa là đã xảy ra đúng một lần lật.

<!--en:9e8d65bd-->
- **Tiên nghiệm thuận $\odot$ hợp lý ngược:** $\mathbf{x}_0\bar{\mathbf{Q}}_1 = (0.9, 0.1)$ và $\mathbf{x}_2\mathbf{Q}_2^\top = (0.1, 0.9)$ nhân từng phần tử cho $(0.09, 0.09)$ với bằng chứng biên bằng $0.18$.

<!--en:206ab350-->
- **Hậu nghiệm đã chuẩn hóa $(0.50, 0.50)$:** Cú lật duy nhất có xác suất xảy ra ở bước 1 ($\mathbf{x}_1 = 1$) hoặc bước 2 ($\mathbf{x}_1 = 0$) ngang bằng nhau.

<!--en:71994719-->
::: {.slide title="Hạt nhân hấp thụ (che mặt nạ)"}

<!--en:f4ef5b82-->
[Nhiễu dưới dạng xóa token]{.kicker}

<!--en:aea72c22-->
Trên văn bản và mã ảnh rời rạc, **hạt nhân hấp thụ** (Austin và cộng sự, 2021) bổ sung token mặt nạ $[\textrm{M}]$ (chỉ số $K$) vào từ vựng. Ở bước $t$, mỗi token chưa bị che độc lập chuyển sang $[\textrm{M}]$ với xác suất $\beta_t$, còn token đã che giữ nguyên mặt nạ mãi mãi:

<!--en:7fe8f4fe-->
- **Thu gọn lũy đẳng:** Vì $\mathbf{P} = \mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ thỏa mãn $\mathbf{P}^2 = \mathbf{P}$, tích $t$ bước $\bar{\mathbf{Q}}_t$ thu gọn giải tích theo xác suất sống sót $\bar\alpha_t = \prod_{s=1}^t (1 - \beta_s)$:
  $$\bar{\mathbf{Q}}_t = \bar\alpha_t\,\mathbf{I} + (1 - \bar\alpha_t)\,\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$$

<!--en:d387f2db-->
- **Trạng thái cuối toàn mặt nạ ($\bar\alpha_T = 0$):** Tại $t = T$, mọi token đều trở thành $[\textrm{M}]$ với xác suất bằng $1$.

<!--en:66e82968-->
::: {.slide title="Hậu nghiệm hai điểm của chuỗi hấp thụ"}

<!--en:f42bf360-->
[Vì sao các token đang lộ diện không bao giờ đổi ở chiều ngược]{.kicker}

<!--en:e89b2c21-->
- **Nếu $\mathbf{x}_t^i \neq [\textrm{M}]$ (đang lộ diện):** Chưa từng bị làm nhiễu, nên $\mathbf{x}_{t-1}^i = \mathbf{x}_t^i$ với xác suất $1$ (token đã mở không bao giờ bị sửa lại).

<!--en:e263eff7-->
- **Nếu $\mathbf{x}_t^i = [\textrm{M}]$ (đang bị che):** Chỉ có hai khả năng liền trước – giữ nguyên $[\textrm{M}]$ với xác suất $1 - w_t$, hoặc mở mặt nạ $\mathbf{x}_{t-1}^i \sim p_{\boldsymbol\theta}(\cdot \mid \mathbf{x}_t)$ với xác suất $w_t$.

<!--en:a89f84ff-->
::: {.slide title="ELBO khuếch tán che mặt nạ chính là entropy chéo có trọng số"}

<!--en:faec8a59-->
[Rút gọn cận biến phân (Sahoo và cộng sự, 2024; Shi và cộng sự, 2024)]{.kicker}

<!--en:d966aef1-->
- **Triệt tiêu chính xác bên trong $D_{\textrm{KL}}$:** Phân kỳ tại các vị trí chưa che bằng $0$, còn $(1-w_t)\log\frac{1-w_t}{1-w_t} = 0$ chỉ để lại $-w_t\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ trên các vị trí bị che.

<!--en:8c567823-->
- **Lịch tuyến tính ($\bar\alpha_t = 1 - t/T$):** Tỷ lệ $t/T$ số token bị che đi kèm trọng số $w_t = 1/t$, tạo ra tổng số mặt nạ nhân trọng số kỳ vọng không đổi bằng $L/T$ ở mọi bước.

<!--en:0d053d2c-->
::: {.slide title="Tính bất biến theo lịch che và tính tối ưu độc lập thời gian"}

<!--en:b4f5a2ac-->
[Giới hạn CTMC thời gian liên tục (T → ∞)]{.kicker}

<!--en:2344b8b3-->
- **Bất biến theo lịch che:** Đổi biến sang tỷ lệ che mặt nạ $u(\tau) = 1 - \bar\alpha(\tau) \in [0, 1]$ làm triệt tiêu hoàn toàn hàm lịch $\bar\alpha(\tau)$.

<!--en:917a2d17-->
- **Tính tối ưu không phụ thuộc thời gian (Ou và cộng sự, 2025):** Một khi $\mathbf{x}_t$ đã cho biết rõ những vị trí nào bị che, chỉ số bước $t$ không mang thêm chút thông tin nào về $\mathbf{x}_0$, nên $p^\star(\mathbf{x}_0^i \mid \mathbf{x}_t)$ không cần dùng tới $t$.

<!--en:3b26966a-->
::: {.slide title="Lập trình hàm mất mát và bộ lấy mẫu khuếch tán che mặt nạ"}

<!--en:a894be85-->
[Entropy chéo vector hóa và mở mặt nạ nhảy bước]{.kicker}

<!--en:701ab880-->
Vì hợp của các hạt nhân hấp thụ lại là một hạt nhân hấp thụ, hàm `unmask` có thể nhảy qua bất kỳ lưới thô nào $T = t_0 > t_1 > \cdots > t_S = 0$ chỉ trong $S$ lần gọi mạng bằng cách mở mỗi token đang che với xác suất $(\bar\alpha_s - \bar\alpha_t)/(1 - \bar\alpha_t)$:

<!--en:f3044103-->
- **Xác suất mở thu gọn lồng nhau:** Qua $S$ bước nhảy, mỗi vị trí $i$ được mở mặt nạ ở bước nhảy thứ $k$ với xác suất $\Delta_k = \bar\alpha_{t_{k+1}} - \bar\alpha_{t_k}$ (bằng $1/S$ trên lưới tuyến tính chia đều), độc lập với mọi vị trí khác.

<!--en:58d1967e-->
::: {.slide title="Sai số độc lập song song trên bài toán hai token"}

<!--en:2a91c572-->
[Suy dẫn giải tích trên hỗn hợp lượng tử hóa 32×32]{.kicker}

<!--en:15cd2517-->
- **Mở tuần tự (xác suất $1 - 1/S$):** $X^1$ và $X^2$ mở mặt nạ ở hai bước nhảy khác nhau (một biến theo phân phối biên rồi biến kia theo phân phối có điều kiện), sinh ra mẫu chính xác từ $p$.

<!--en:16d3d4b0-->
- **Va chạm mở đồng thời (xác suất $S \cdot (1/S)^2 = 1/S$):** Cả hai cùng mở mặt nạ trong một bước nhảy từ $([\textrm{M}], [\textrm{M}])$, lấy mẫu độc lập từ $p^1 \otimes p^2$ và tạo ra các mode ma.

<!--en:373870c1-->
::: {.slide title="Các mode ma trong phân phối tích của hai biên"}

<!--en:924b514e-->
[Kiểm chứng quy luật biến thiên toàn phần 0.314 / S]{.kicker}

<!--en:e147bd47-->
Vì hai trong ba mode Gauss có cùng tung độ kỳ vọng ($y = -1.5$), phân phối biên $p^1$ có $3$ đỉnh trong khi $p^2$ chỉ có $2$ đỉnh – khiến tích độc lập $p^1 \otimes p^2$ tạo ra **$3 \times 2 = 6$ đốm** ($3$ mode thật + $3$ mode ma chiếm $0.32$ tổng khối lượng xác suất):

<!--en:e459aa63-->
::: {.slide title="Thứ tự ngẫu nhiên so với che lại theo độ tự tin"}

<!--en:e35b5032-->
[Vì sao sắp thứ tự tự tin kiểu MaskGIT / LLaDA tìm về các mode lớn]{.kicker}

<!--en:7d38edcc-->
Trong thực tế, MaskGIT (Chang và cộng sự, 2022) và LLaDA (Nie và cộng sự, 2025) lấy mẫu ứng viên tại mọi ô mặt nạ rồi **giữ lại mẫu tự tin nhất** (có xác suất biên dự đoán cao nhất) và che lại phần còn lại. Kiểm tra trên bảng 2 token chính xác làm lộ ra một độ chệch ẩn:

<!--en:5949ac13-->
- **Thứ tự cố định (1 token/bước):** Không có sai số độc lập ($\mathrm{TV} = 0.000$), khôi phục chính xác entropy $4.840$ nat và trọng số mode $[0.500, 0.300, 0.200]$.

<!--en:92531e14-->
- **Che lại theo độ tự tin ($\mathrm{TV} = 0.179$, tệ hơn cả 2 bước nhảy ngẫu nhiên ở mức $0.157$):** Vì mẫu thuộc mode nhẹ nhất ($\pi_3 = 0.20$) có xác suất biên thấp hơn nên thường thua cuộc đua độ tự tin và bị ghi đè – đánh sập trọng số mode 3 từ **$0.200$ xuống $0.072$** và kéo entropy tụt xuống $4.41$ nat.

<!--en:bd6f9a4b-->
::: {.slide title="Mức sàn ELBO của mọi bộ khử nhiễu phân tích nhân tử"}

<!--en:15da59d1-->
[Vì sao ELBO rời rạc với T hữu hạn luôn cao hơn entropy thực một lượng I / T]{.kicker}

<!--en:60809271-->
Ta huấn luyện `MaskedMLP` ($K = 32, T = 32$) trong $6{,}000$ lần cập nhật trên các cặp hỗn hợp lượng tử hóa và tính chính xác ELBO rời rạc lấy tổng qua toàn bộ $T = 32$ bước cùng mọi kiểu mặt nạ:

<!--en:08ed2835-->
- **Suy dẫn giải tích cho mức sàn $H(X^1, X^2) + I(X^1; X^2)/T$:**
  - Khi $X^1$ và $X^2$ mở mặt nạ ở hai bước khác nhau (xác suất $1 - 1/T$), entropy chéo kỳ vọng bằng $H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$.
  - Khi cả hai mở mặt nạ trong cùng một bước (xác suất $1/T$), dự đoán độc lập từ $([\textrm{M}], [\textrm{M}])$ tốn chi phí $H(X^1) + H(X^2) = H(X^1, X^2) + I(X^1; X^2)$.
  - Do đó không mạng ngược phân tích nhân tử nào đạt điểm dưới $H + I/T = 4.840 + 0.479/32 = \mathbf{4.855\text{ nats}}$ (mạng MLP của ta đạt **$4.856\text{ nats}$**, chỉ cách sàn lý thuyết $0.001$ nat).

<!--en:677a48fe-->
::: {.slide title="Mở mặt nạ bằng mạng huấn luyện so với bảng chính xác theo ngân sách bước"}

<!--en:8ed4ec7d-->
[Tách sai số độc lập song song khỏi sai số xấp xỉ của mạng]{.kicker}

<!--en:d34b9134-->
Tính tổng chính xác phân phối đầu ra của `unmask` cho mạng `pair_model` đã huấn luyện so với bảng lý tưởng qua $S \in \{32, 8, 2, 1\}$ bước giúp tách riêng sai số song song tỷ lệ $1/S$ khỏi sai số xấp xỉ của mạng:

<!--en:235d36ff-->
- **1 bước ($\mathrm{TV} = 0.315$):** Bị chi phối hoàn toàn bởi sai số độc lập song song ($0.314$); biểu đồ phân tán đổ đầy mẫu vào **ba mode ma** nơi các hàng và cột của mode thật giao nhau.

<!--en:cc067256-->
- **32 bước ($\mathrm{TV} = 0.020$):** Sai số song song giảm $32\times$ xuống $0.010$, để lộ phần sai số xấp xỉ cố định $\approx 0.010$ của mạng.

<!--en:9b06ac2f-->
::: {.slide title="Mở rộng lên ảnh trang phục Fashion-MNIST nhị phân 784 token"}

<!--en:f0e47f31-->
[Cận số bit trên mỗi điểm ảnh và mở mặt nạ 100 bước]{.kicker}

<!--en:c3601525-->
Phân ngưỡng Fashion-MNIST thành điểm ảnh nhị phân $\{0, 1\}$ kèm token mặt nạ $[\textrm{M}] = 2$ biến mỗi ảnh thành $L = 784$ token. Ta huấn luyện `MaskedUNet` 3 kênh vào, 2 kênh ra ($T = 100$) trong $6{,}000$ lần cập nhật:

<!--en:cb636943-->
- **Nén tốt gấp $4\times$ so với điểm ảnh độc lập:** Cận biến phân đạt **$\approx 0.170\text{ bits/pixel}$** ($\approx 133$ bit mỗi ảnh trang phục) so với $0.702\text{ bits/pixel}$ ($\approx 550$ bit) của mô hình phân phối biên độc lập từng điểm ảnh.

<!--en:e84840d5-->
- **Sinh mẫu 100 bước (mở $\approx 8$ điểm ảnh mỗi bước nhảy):** Tạo ra hình dáng trang phục nhị phân mạch lạc.

<!--en:cf3d13f3-->
::: {.slide title="Chẩn đoán sự đổ vỡ khi mở mặt nạ song song quá nhanh trên ảnh"}

<!--en:d54de35c-->
[Vì sao 4 bước nhảy làm vỡ vụn trang phục thành đốm nhiễu]{.kicker}

<!--en:683a6c2f-->
Mở mặt nạ $L = 784$ điểm ảnh nhị phân trong $S = 4$ bước nhảy ($\approx 196$ điểm/bước) so với $S = 100$ hoặc $784$ bước nhảy ($\approx 1$ điểm/bước):

<!--en:91d6d9fa-->
- **4 bước (nhiều đốm nhiễu gấp $9\times$ dữ liệu thật):** Ở bước nhảy 1, $\approx 196$ điểm ảnh được bốc độc lập từ phân phối biên toàn mặt nạ, tạo ra nhiễu muối tiêu không tương quan mà các bước sau không thể xóa lại.

<!--en:02fa7647-->
- **100 so với 784 bước (giảm đốm nhiễu hơn $10\,\mathrm{SE}$):** Tinh chỉnh từ $100$ lên $784$ bước loại bỏ $70\%$ lượng đốm nhiễu dư thừa trên *cùng một mạng U-Net duy nhất* – chứng minh khuyết tật ở 100 bước là sai số độc lập song song.

<!--en:a725fb6c-->
::: {.slide title="Hợp nhất GPT, tự hồi quy bất biến thứ tự và BERT"}

<!--en:94a88708-->
[Các mô hình chuỗi dưới góc nhìn trường hợp riêng của khuếch tán che mặt nạ]{.kicker}

<!--en:c7de0916-->
- **Tự hồi quy (GPT) và AR bất biến thứ tự:** Mở $1$ token/lần gọi (tổng cộng $L$ lần gọi, $\mathrm{TV} = 0$) dọc theo tiền tố nhân quả trái sang phải hoặc theo hoán vị ngẫu nhiên $\sigma$ huấn luyện trên $u \sim U(0, 1)$ với trọng số $1/u$.

<!--en:432211d9-->
- **Mô hình ngôn ngữ khuếch tán che mặt nạ (MDLM / LLaDA):** Huấn luyện trên $u \sim U(0, 1)$ với trọng số $1/u$, nhưng mở song song $\approx L/S$ token/lần gọi – đánh đổi sai số độc lập $\propto 1/S$ để giảm $L/S\times$ số bước gọi tuần tự (mỗi lần gọi vẫn duyệt toàn bộ $L$ vị trí, không có bộ nhớ đệm KV).

<!--en:b2116ba3-->
- **Mô hình ngôn ngữ che mặt nạ (BERT):** Chỉ học tại một lát cắt tỷ lệ che cố định $u = 0.15$; không thể sinh chuỗi mới xuất phát từ trạng thái toàn mặt nạ $u = 1.0$.

<!--en:0510fd7c-->
::: {.slide title="Nhìn lại §{num:chap_diffusion}: điểm mạnh và các hướng mở"}

<!--en:8fe36042-->
[So sánh các mô hình khuếch tán và dòng trên toàn không gian thiết kế]{.kicker}

<!--en:ca65da3f-->
Xuyên suốt chín mục của chương, một nguyên lý duy nhất dẫn dắt mọi mô hình sinh liên tục lẫn rời rạc – **hồi quy về điểm dữ liệu sạch qua mọi mức làm nhiễu, rồi tích phân ngược từ nhiễu/mặt nạ thuần túy**:

<!--en:75b92111-->
| Năng lực sinh | Cách khuếch tán / khớp dòng thực hiện | Đánh đổi kỹ thuật cố hữu và hướng nghiên cứu mở |

<!--en:116280d5-->
| **Huấn luyện ổn định một mạng** | Hồi quy bình phương tối thiểu về $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \mathbf{u}_t$, hoặc $\log p(\mathbf{x}_0^i \mid \mathbf{x}_t)$ | Xóa bỏ mất ổn định cực tiểu – cực đại của GAN, nhưng cần tích phân nhiều bước lúc suy luận |

<!--en:3bf226d6-->
| **Độ hợp lý chính xác và bao phủ mode** | ELBO liên tục ($w(\lambda) \equiv 1$) và đổi biến ODE | Trọng số tối ưu cho độ hợp lý ($w \equiv 1$) khác với trọng số tối ưu cho chất lượng thị giác ($e^{-\lambda/2}$) |

<!--en:1e557e9c-->
| **Lấy mẫu ODE nhanh $20$–$50$ bước** | DDIM tất định, Heun bậc 2 và các bộ giải đa bước | Vẫn chậm hơn $20$–$50\times$ so với mô hình sinh 1 bước nếu không chưng cất ánh xạ dòng thứ cấp |

<!--en:4cacbd64-->
| **Mở rộng độ phân giải cao ($512^2+$)** | Khuếch tán tiềm ẩn (VAE) + Diffusion Transformer `adaLN-Zero` | Phát sinh quy trình hai giai đoạn, trong đó tính dễ mô hình hóa của bộ tự mã hóa giới hạn FD |

<!--en:ee3a1a0a-->
| **Sinh song song token rời rạc** | Khuếch tán che mặt nạ hấp thụ ($w_t = (\bar\alpha_{t-1}-\bar\alpha_t)/(1-\bar\alpha_t)$) | Mở đồng thời chịu sai số độc lập $\propto 1/S$ và không thể sửa lại các token đã chốt |

<!--en:a9b7773e-->
::: {.slide title="Kiểm tra khái niệm: hậu nghiệm hấp thụ và sai số song song"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:7b309179-->
Kiểm tra mức độ nắm vững cơ chế khuếch tán rời rạc và che mặt nạ:

<!--en:09b9ac8e-->
1. **Tính khả kiến dưới hạt nhân hấp thụ so với hạt nhân đều:** Dưới hạt nhân làm nhiễu đều $\mathbf{Q}_t = (1 - \beta_t)\mathbf{I} + (\beta_t/K)\mathbf{1}\mathbf{1}^\top$, mọi giá trị token đều có xác suất hậu nghiệm dương ngay cả tại các vị trí không mang mặt nạ. Câu hỏi nào mà mạng bắt buộc phải trả lời tại mọi token đang lộ diện dưới hạt nhân đều nhưng không bao giờ phải trả lời dưới hạt nhân hấp thụ?

<!--en:8bd11106-->
2. **Trọng số ELBO dưới lịch tuyến tính:** Đối với cặp hai token ($L = 2$) dưới lịch tuyến tính $\bar\alpha_t = 1 - t/T$ gồm $T = 32$ bước, hai trọng số bước $w_1$ và $w_{32}$ bằng bao nhiêu, và số lượng token bị che nhân trọng số có kỳ vọng bằng bao nhiêu tại bước $t$ bất kỳ?

<!--en:557b98b6-->
**Đáp án:**

<!--en:2c954566-->
1. Dưới hạt nhân đều, mạng phải suy luận **xem mỗi token đang nhìn thấy là dữ liệu sạch thật sự hay là giá trị do nhiễu vừa lấy mẫu lại ngẫu nhiên**; ngược lại dưới hạt nhân hấp thụ, bất kỳ token nào đang lộ diện ($\neq [\textrm{M}]$) đều chắc chắn $100\%$ là dữ liệu sạch.

<!--en:af7e3e43-->
2. Vì $w_t = 1/t$, ta có **$w_1 = 1$** và **$w_{32} = 1/32$**. Tại bước $t$, số lượng token bị che kỳ vọng là $L(t/T) = 2t/32$, nên tổng số mặt nạ có trọng số kỳ vọng bằng $(2t/32) \cdot (1/t) = \mathbf{1/16 = L/T}$ không đổi tại mọi bước $t$.

<!--en:215bece6-->
::: {.slide title="Kiểm tra khái niệm: hậu nghiệm hấp thụ và sai số song song (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:1a1cd0da-->
3. **Tách sai số song song khỏi sai số mạng:** Trên cặp hỗn hợp lượng tử hóa, bộ lấy mẫu dùng bảng lý tưởng có sai số biến thiên toàn phần $0.314 / S$, còn mạng `pair_model` đã huấn luyện đạt $\mathrm{TV} = 0.020$ ở $S = 32$ bước. Liệu việc tăng ngân sách bộ lấy mẫu lên $S = 1{,}024$ bước có kéo sai số TV của mạng huấn luyện xuống dưới $0.005$ được không?

<!--en:23db34b8-->
**Đáp án:**

<!--en:0e8da30b-->
3. **Không:** Tại $S = 32$, sai số độc lập song song là $0.314/32 \approx 0.010$ và sai số xấp xỉ phân phối có điều kiện của bản thân mạng huấn luyện cũng vào khoảng $\approx 0.010$. Tăng lên $S = 1{,}024$ bước làm triệt tiêu số hạng $0.314/S$, nhưng sai số mạng $\approx 0.010$ vẫn giữ nguyên bất kể dùng bao nhiêu bước.

<!--en:67572005-->
::: {.slide title="Tóm tắt: mô hình khuếch tán rời rạc và che mặt nạ"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:faf9cb35-->
| Khái niệm / công thức | Biểu thức toán học | Tính chất chính / quy luật | Vai trò trong khuếch tán rời rạc |

<!--en:affff6b7-->
| **Chuỗi thuận hấp thụ** | $\bar{\mathbf{Q}}_t = \bar\alpha_t\mathbf{I} + (1 - \bar\alpha_t)\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ | Token sống sót qua $t$ bước với xác suất $\bar\alpha_t = \prod_{s \le t}(1-\beta_s)$ | Đưa mọi chuỗi về trạng thái toàn mặt nạ $[\textrm{M}]^L$ khi $\bar\alpha_T = 0$ |

<!--en:cd2431a4-->
| **Hậu nghiệm bước hấp thụ** | $q(\mathbf{x}_{t-1} = \mathbf{x}_0 \mid [\textrm{M}], \mathbf{x}_0) = w_t = \frac{\bar\alpha_{t-1}-\bar\alpha_t}{1-\bar\alpha_t}$ | Token chưa che giữ nguyên ($\mathbf{x}_t$); mặt nạ mở với xác suất $w_t$ | Tập trung toàn bộ phân kỳ KL vào các vị trí đang bị che |

<!--en:a767ec5a-->
| **ELBO khuếch tán che mặt nạ** | $\sum_{t=1}^T w_t\,\mathbb{E}_q\!\big[\sum_{i:\mathbf{x}_t^i=[\textrm{M}]} -\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)\big]$ | Giới hạn liên tục $\int_0^1 \frac{1}{u}\mathbb{E}_u[\ell]\,du$; $w_t = 1/t$ nếu tuyến tính | Cận bất biến theo lịch; bộ dự đoán tối ưu không phụ thuộc thời gian |

<!--en:c94ca324-->
| **Sàn ELBO phân tích nhân tử** | $H(X^1, X^2) + \frac{1}{T}I(X^1; X^2)$ | Lượng dư trên entropy triệt tiêu khi $1/T \to 0$ | Mạng MLP 2 token khớp sàn lý thuyết trong phạm vi $0.001$ nat |

<!--en:6dc120df-->
| **Sai số độc lập song song** | $q_S = (1 - \frac{1}{S})p + \frac{1}{S}p^1 \otimes p^2$ | $\mathrm{TV}(q_S, p) = \mathrm{TV}(p^1 \otimes p^2, p)/S \propto 1/S$ | Mở đồng thời lấy mẫu từ tích các phân phối biên (đốm nhiễu / mode ma) |
