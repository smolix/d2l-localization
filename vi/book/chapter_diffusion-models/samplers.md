<!--en:158dbceb-->
# Bộ lấy mẫu, nghịch đảo và chỉnh sửa ảnh

<!--en:acaeef46-->
Mỗi bước của một bộ lấy mẫu khuếch tán đều đánh giá mạng hàm điểm hoặc mạng vận tốc một lần, nên chi phí tính toán để sinh một bức ảnh tăng tuyến tính theo số bước. Trong :numref:`sec_diffusion-images`, 50 bước Euler của ODE dòng xác suất đã tiệm cận khoảng cách Fréchet (FD) của chuỗi tổ tiên 1000 bước chỉ với một phần hai mươi chi phí. Bởi bài toán hồi quy huấn luyện ở :numref:`sec_diffusion-gaussian-paths` chỉ phụ thuộc vào phân phối biên của $\mathbf{x}_t$ tại từng thời điểm đơn lẻ $t$ chứ không phụ thuộc vào phân phối đồng thời qua nhiều bước, một mạng đã huấn luyện duy nhất có thể phục vụ cả một họ liên tục gồm các quá trình ngược ngẫu nhiên và tất định :cite:`Song.Meng.Ermon.2020`.

<!--en:78243f30-->
Trong mục này, ta xây dựng họ *mô hình ẩn khuếch tán khử nhiễu* (DDIM), chứng minh rằng thành viên tất định của họ này ($\eta = 0$) trùng khít với phương pháp Euler trên ODE dòng xác suất trong hệ tọa độ $(\bar{\mathbf{x}}, \bar\sigma)$, đồng thời so sánh các bộ giải bậc nhất (Euler/DDIM), bậc hai (Heun) và đa bước (Adams–Bashforth / DPM-Solver++) qua nhiều ngân sách bước và lưới thời gian khác nhau. Cuối cùng, ta khai thác tính khả nghịch của ODE tất định cho các tác vụ nghịch đảo ảnh sang nhiễu, nội suy tiềm ẩn, chỉnh sửa bằng nhiễu hóa một phần và tô điền khuyết không cần huấn luyện lại.

<!--en:ca9307f2-->
## Bộ lấy mẫu tất định và ngẫu nhiên

<!--en:1b424c95-->
Hai bộ lấy mẫu ở :numref:`sec_diffusion-integration` – chuỗi tổ tiên và phương pháp Euler – đều đọc mạng theo cùng một cách, dù một bên cộng thêm nhiễu mới ở mỗi bước còn bên kia thì không. Tại một điểm $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ trên đường đi Gauss, mạng cung cấp ước lượng $\hat{\mathbf{x}}_0$ của điểm sạch và ước lượng $\hat{\boldsymbol\epsilon}$ của nhiễu, trong đó đại lượng này xác định đại lượng kia:

<!--en:c68879b7-->
Bất kể mạng ban đầu được huấn luyện để dự đoán mục tiêu nào, hàm `d2l.make_pred` của :numref:`sec_diffusion-integration` đều biến nó thành một hàm `pred(x, alpha, sigma)` trả về đúng cặp ước lượng trên tại mọi mức nhiễu, và tất cả các bộ lấy mẫu trong mục này không cần đọc thêm bất cứ thông tin nào khác.

<!--en:215a7914-->
### Họ DDIM và phương pháp Euler

<!--en:e9438683-->
Xét thời điểm $t$ và một thời điểm sớm hơn $s < t$. Một bước lấy mẫu từ $t$ về $s$ phải biến một điểm có phân phối như $\mathbf{x}_t$ thành một điểm có phân phối như $\mathbf{x}_s$; bài toán hồi quy không áp đặt thêm ràng buộc nào khác. Viết $\mathbf{x}_t
= \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$, chọn một độ lớn nhiễu $\tilde\sigma$ nằm giữa $0$ và $\sigma_s$, rồi đặt

<!--en:7072320c-->
với $\boldsymbol\xi$ độc lập với $\boldsymbol\epsilon$. Tổng phương sai của hai thành phần nhiễu bằng đúng $\sigma_s^2$, nên khi biết $\mathbf{x}_0$ thì điểm $\mathbf{x}_s$ có đúng phân phối biên mong muốn với mọi $\tilde\sigma$; đồng thời vì $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t \mathbf{x}_0) /
\sigma_t$, mỗi giá trị $\tilde\sigma$ xác định một quy tắc bước từ $\mathbf{x}_t$ về $\mathbf{x}_s$. Bộ lấy mẫu thay thế $\mathbf{x}_0$ và $\boldsymbol\epsilon$ chưa biết bằng cặp ước lượng của mạng:

<!--en:2b3153c0-->
Bước cập nhật này đưa điểm sạch dự đoán về mức $s$ cùng với nhiễu dự đoán, đồng thời thay thế một phần lượng nhiễu đó bằng nhiễu mới. :citet:`Song.Meng.Ermon.2020` đo tỷ phần nhiễu mới thông qua cường độ ngẫu nhiên $\eta \geq 0$:

<!--en:ffb608c3-->
Ở đây $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s < 1$, với $\mathrm{SNR} =
\alpha^2 / \sigma^2$. Tại $\eta = 1$, $\tilde\sigma^2$ đúng bằng phương sai của $\mathbf{x}_s$ khi biết $\mathbf{x}_t$ và $\mathbf{x}_0$ dưới chuỗi nhiễu hóa thuận của :numref:`sec_diffusion-gaussian-paths` (Bài tập :exref:`ex_samplers-forward-step`). Khi ấy bước cập nhật lấy mẫu từ phân phối hậu nghiệm của chuỗi đó với các ước lượng thế chỗ cho giá trị thật. Tại $\eta = 0$, không có nhiễu mới nào đi vào và bước cập nhật hoàn toàn tất định. Đây chính là *mô hình ẩn khuếch tán khử nhiễu* (DDIM) – gọi là ẩn vì nó xác định mẫu sinh thông qua một ánh xạ tất định từ nhiễu thay vì qua một chuỗi các mật độ chuyển tiếp.

<!--en:0b73c700-->
Hàm `ddim_sample` chạy họ DDIM trên lưới thời gian `path.grid` với bộ dự đoán bất kỳ `pred(x, alpha, sigma) -> (x0, eps)`, dừng tại `t_end` (mặc định là đầu dữ liệu) để vòng lặp bên ngoài có thể can thiệp vào mẫu ở khoảng giữa các mức nhiễu.

<!--en:461df87b-->
Một bước nhảy tất định dài gây ra sai số lớn đến mức nào? Hãy xét dữ liệu mà bản thân nó đã là phân phối Gauss chuẩn tắc trên đường đi bảo toàn phương sai. Khi ấy $\mathbf{x}_t$ có phân phối Gauss chuẩn tắc tại mọi thời điểm, nên bộ lấy mẫu chính xác lẽ ra không được dịch chuyển điểm nào. Hai ước lượng chính xác là $\hat{\mathbf{x}}_0 = \alpha_t
\mathbf{x}_t$ và $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x}_t$, thế nhưng một bước nhảy tất định duy nhất từ $t = 1$ về $t = 0$ lại trả về $\hat{\mathbf{x}}_0
= \alpha_1 \mathbf{x}_1$: với $\alpha_1 \approx 0.0066$, toàn bộ đám mây co sập về kỳ vọng của nó. Nguyên nhân là bước nhảy giữ cố định ước lượng nhiễu suốt cả chặng dài, trong khi dọc theo quỹ đạo chính xác thì đại lượng này liên tục biến thiên.

<!--en:27c57093-->
Tại $\eta = 0$, bước cập nhật trở thành $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 +
\sigma_s \hat{\boldsymbol\epsilon}$, trùng với bước mà `ode_sample` thực hiện ở :numref:`sec_diffusion-integration`. Trong hệ tọa độ $\bar{\mathbf{x}} =
\mathbf{x} / \alpha_t$ và $\bar\sigma_t = \sigma_t / \alpha_t$ được xây dựng ở đó, công thức có dạng

<!--en:bc0b235f-->
tức đúng một bước Euler của ODE dòng xác suất $d\bar{\mathbf{x}} / d\bar\sigma =
\hat{\boldsymbol\epsilon}$, còn tỷ số $\kappa$ ở trên đơn giản là $\bar\sigma_s / \bar\sigma_t$. Như vậy trên mọi đường đi Gauss, DDIM chính là phương pháp Euler, và khi $\eta = 0$ thì `ddim_sample` cùng `ode_sample` chạy trên cùng danh sách mức nhiễu sẽ tính đúng một hàm toán học duy nhất trong hai hệ tọa độ khác nhau. :numref:`sec_mdl-ddim-guidance` chứng minh sự tương đương này cùng với hai trường hợp cực đoan: dữ liệu chỉ gồm một điểm đơn lẻ được tích phân không chút sai số với bước nhảy dài tùy ý vì $\hat{\boldsymbol\epsilon}$ hằng dọc mỗi quỹ đạo, còn dữ liệu Gauss thì bị co hẹp lại ở mỗi bước nhảy (:numref:`fig_mdl-dyn-ddim-strides`).

<!--en:548b0480-->
### Nhiễu mới và các bước nhảy dài

<!--en:840ca763-->
Nếu một mạng duy nhất phục vụ được mọi giá trị $\eta$, ta nên chọn cường độ nào? Đặt $f = \tilde\sigma^2 / \sigma_s^2$, bước cập nhật :eqref:`eq_diffusion-ddim-step` viết lại thành

<!--en:7cb0f626-->
Mọi thành viên trong họ đều đặt ước lượng điểm sạch xuống mức $s$ theo cùng một cách; chỉ khác là một tỷ phần $f$ của phương sai nhiễu đi kèm được thay bằng nhiễu mới. Trên lưới mịn, $f$ rất nhỏ ngay cả khi $\eta = 1$; ngược lại trên lưới thô mười bước, bộ lấy mẫu $\eta = 1$ thay mới phần lớn lượng nhiễu ở mỗi bước.

<!--en:b0ca4de4-->
Có một lý lẽ rất thuyết phục ủng hộ việc bơm nhiễu mới. Bước tổ tiên ở :numref:`sec_diffusion-integration`, khi khai triển đến bậc nhất, tách thành một bước Langevin (giữ nguyên phân phối hiện tại $p_t$ và kéo các điểm lạc quay về nó) cộng với một bước Euler của ODE dòng xác suất; mọi quá trình ngược có bơm nhiễu mà vẫn bảo toàn phân phối biên đều tách theo đúng cơ chế đó (:numref:`sec_mdl-time-reversal`). Do đó, bộ lấy mẫu ngẫu nhiên liên tục kéo trạng thái của nó về phía phân phối của mô hình, giúp sai số mắc phải ở bước trước có cơ hội được xóa nhòa một phần ở bước sau. Ngược lại, bộ lấy mẫu tất định mang theo mọi sai số đi tới tận đích.

<!--en:fa20a712-->
Nhưng cũng có một lý lẽ thuyết phục không kém phản đối việc bơm nhiễu. Lực kéo hồi phục Langevin vốn là một khẳng định chỉ đúng cho các bước ngắn. Qua một bước nhảy dài, phân phối chuyển tiếp ngược chính xác khác rất xa phân phối Gauss (Bài tập :exref:`ex_gaussian-paths-gaussian-reversal` của :numref:`sec_diffusion-integration`), nên một bước ngẫu nhiên dài tự nó lại đẻ thêm sai số riêng. Vì thế bộ lấy mẫu tất định được kỳ vọng sẽ thắng ở ngân sách ít bước; còn liệu bộ lấy mẫu ngẫu nhiên có vượt lên khi bước đủ ngắn hay không, ta sẽ đo trực tiếp trên ảnh tại :numref:`subsec_diffusion-samplers-quality`. :numref:`fig_diffusion-two-samplers` minh họa hai đầu mút của họ DDIM trên mô hình hỗn hợp.

<!--en:3536d68d-->
![Hai đầu mút của họ DDIM trên mô hình hỗn hợp ba mode với bộ dự đoán chính xác, chạy 200 bước trên đường đi bảo toàn phương sai từ ba điểm khởi đầu tại $t = 1$ (hình tròn) về $t = 0$ (dấu nhân); dữ liệu huấn luyện tô màu xám. (a) Tại $\eta = 0$, mỗi điểm khởi đầu đi theo một đường cong trơn vào một mode. (b) Tại $\eta = 1$, các quỹ đạo gấp khúc răng cưa và hai trong ba điểm kết thúc ở mode khác so với phần (a); nửa đầu của mỗi đường đi – nơi nhiễu chiếm ưu thế – được vẽ mờ hơn. Cả hai đều sinh ra cùng một phân phối tại $t = 0$.](../img/mdl-diffusion-two-samplers.svg)

<!--en:bff31552-->
Cần phân biệt rạch ròi hai bộ lấy mẫu ngẫu nhiên với nhau. Chuỗi tổ tiên cộng phương sai của bước thuận $\sigma_t^2 - (\alpha_t / \alpha_s)^2
\sigma_s^2$, trong khi thành viên $\eta = 1$ cộng phương sai hậu nghiệm – nhỏ hơn một hệ số $\sigma_s^2 / \sigma_t^2$. Cả hai cùng dịch chuyển về một kỳ vọng như nhau. Do đó, chuỗi tổ tiên không thuộc họ DDIM: phần nhiễu nó giữ lại và phần nhiễu nó cộng thêm có tổng phương sai lớn hơn $\sigma_s^2$. Vậy phương sai nào mới đúng? Xét tổng quát thì chẳng phương sai nào đúng hoàn toàn. Phương sai hậu nghiệm chính xác khi dữ liệu chỉ gồm một điểm duy nhất (vì khi ấy $\mathbf{x}_t$ không còn chút bất định nào về $\mathbf{x}_0$), còn phương sai bước thuận chính xác khi dữ liệu là phân phối Gauss chuẩn tắc trên đường đi bảo toàn phương sai. Với dữ liệu hẹp hơn nhiễu (phương sai trên mỗi tọa độ nhỏ hơn một), phương sai Gauss tốt nhất nằm ở khoảng giữa hai giá trị trên; còn với dữ liệu rộng hơn nhiễu, nó thậm chí có thể vượt cả phương sai bước thuận (Bài tập :exref:`ex_samplers-optimal-variance`). Trên lưới một nghìn bước, tỷ số giữa hai phương sai xấp xỉ một ở hầu hết các bước trừ vài bước cuối cùng – nơi cả hai phương sai đều cực nhỏ – nên lựa chọn nào cũng hầu như không tạo khác biệt; nhưng trên lưới năm mươi bước thì sự khác biệt là rất rõ rệt.

<!--en:4539a4a9-->
## Giảm số bước lấy mẫu

<!--en:4970bfe2-->
Một phương pháp bậc nhất mắc sai số tỷ lệ thuận với kích thước bước, nên việc nhảy cóc qua các bước làm giảm độ chính xác theo quy luật hoàn toàn dự đoán được. Trước hết ta đo mức suy giảm ấy ở nơi có thể tính chính xác, rồi hỏi các phương pháp bậc cao hơn cùng cách bố trí bước khôn ngoan hơn sẽ thu hồi được bao nhiêu phần. Xin lưu ý trước một điều: những con số cụ thể tìm được trên ảnh dưới đây thuộc về một mô hình nhỏ và sẽ không giữ nguyên khi sang mô hình khác, nhưng quy trình thực nghiệm dùng để tìm ra chúng thì hoàn toàn áp dụng chung được.

<!--en:e0621817-->
### Nhảy bước trên ví dụ xuyên suốt

<!--en:724835e1-->
Ta quay lại mô hình hỗn hợp ba mode `mix` của :numref:`sec_diffusion-denoising`, nơi kỳ vọng hậu nghiệm – và kéo theo là cặp ước lượng chính xác $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ – có thể tính giải tích ở mọi mức nhiễu; hàm `pred_exact` gói cặp giá trị này theo đúng giao diện của các bộ lấy mẫu. Ta rút 20 000 điểm khởi đầu cùng bấy nhiêu điểm dữ liệu thật, rồi in ra *độ trải* (spread) của dữ liệu – bình phương khoảng cách trung bình từ một điểm tới tâm mode gần nhất (:numref:`sec_diffusion-denoising`). Mỗi mode có phương sai $0.25$ trên từng tọa độ, nên độ trải thấp hơn $0.5$ một chút.

<!--en:5d8e08cc-->
Khi dùng bộ dự đoán chính xác, mọi khác biệt giữa mẫu mười bước và mẫu một nghìn bước xuất phát từ cùng điểm khởi đầu đều thuần túy là sai số của các bước nhảy thô, và đối với phương pháp bậc nhất thì sai số này phải giảm một nửa mỗi khi số bước tăng gấp đôi. Ta chạy DDIM trên lưới bảo toàn phương sai từ 5 đến 1000 bước, rồi in khoảng cách trung bình so với mẫu một nghìn bước kèm độ trải; bên cạnh độ trải của $\eta = 0$ là độ trải của $\eta = 1$ và của chuỗi tổ tiên xuất phát từ cùng các điểm khởi đầu.

<!--en:11c8d4a0-->
Khoảng cách giảm đi một nửa mỗi khi số bước tăng gấp đôi đúng như dự đoán: khoảng 0.4 ở năm bước, 0.2 ở mười bước và 0.04 ở năm mươi bước, trên thang đo mà các tâm mode cách nhau khoảng năm đơn vị. Sai số này còn mang hướng rõ rệt. Ở mức mười bước, độ trải của các mẫu tất định chỉ đạt khoảng 0.38 so với mức 0.47 đến 0.48 của dữ liệu thật, và các đám mây điểm ở hình bên trái co cụm chặt hơn hẳn nền dữ liệu phía sau. Một bước nhảy dài giữ nguyên ước lượng nhiễu tại giá trị ở đầu bước – điều mà trên dữ liệu Gauss luôn dẫn tới việc bóc đi quá nhiều nhiễu (Bài tập :exref:`ex_samplers-gaussian-data`) – và một khi nhiễu đã đủ nhỏ để phân biệt ba mode, từng mode của hỗn hợp hành xử hệt như dữ liệu Gauss có phương sai $0.25$ trên mỗi tọa độ.

<!--en:01a4c406-->
Các bộ lấy mẫu ngẫu nhiên lại chệch theo cả hai chiều. Với mười bước, $\eta = 1$ còn ép các mode co hẹp hơn nữa xuống độ trải khoảng 0.32, trong khi chuỗi tổ tiên làm chúng phình ra khoảng 0.52, vượt quá dữ liệu thật. Thoạt nghe thật lạ khi $\eta = 1$ (có cộng thêm nhiễu) lại tạo mẫu co cụm chặt hơn cả $\eta = 0$ (không cộng chút nhiễu nào). Lý do là mọi thành viên trong họ DDIM đều chia cùng một ngân sách phương sai $\sigma_s^2$ cho phần nhiễu giữ lại và phần nhiễu mới. Trên dữ liệu Gauss, ước lượng điểm sạch và ước lượng nhiễu đều là bội dương của $\mathbf{x}_t$, nên phần nhiễu giữ lại gióng cùng chiều với ước lượng điểm sạch và cộng thêm vào độ trải thông qua số hạng tích chéo dương. Ngược lại, nhiễu mới độc lập với cả hai nên chỉ đóng góp đúng phương sai riêng của nó chứ không có số hạng chéo. Vì thế, việc chuyển ngân sách từ nhiễu giữ lại sang nhiễu mới – như $\eta = 1$ thực hiện trên lưới thô – làm mẫu sinh bị co hẹp lại (Bài tập :exref:`ex_samplers-gaussian-data` chứng minh điều này). Chuỗi tổ tiên giữ lại lượng nhiễu y như $\eta = 1$ nhưng cộng thêm nhiễu mới vượt quá ngân sách, mà phần dôi ra ấy chỉ hợp với dữ liệu rộng ngang nhiễu chứ không hợp với một mode hẹp hơn nhiễu. Trên các lưới mịn, cả ba bộ lấy mẫu đều hội tụ về đúng độ trải của dữ liệu. Một thống kê có thể sai lệch theo cả hai phía không thể dùng giá trị lớn nhỏ để xếp hạng bộ lấy mẫu, nên trên dữ liệu ảnh ta chuyển sang một thước đo phạt sai lệch theo bất kỳ hướng nào.

<!--en:0d6b50b6-->
### Phương pháp bậc hai và lưới bước

<!--en:cf3519d3-->
Phương pháp Euler giữ nguyên hệ số góc suốt cả bước nên sai số toàn cục trên cả chặng tích phân chỉ giảm tuyến tính theo kích thước bước. Phương pháp Heun (:numref:`sec_mdl-euler-runge-kutta`) dùng bước Euler làm bước thử, tính lại hệ số góc tại điểm thử đó rồi dịch chuyển theo trung bình cộng của hai hệ số góc:

<!--en:aba03f99-->
Sai số của phương pháp này giảm theo bình phương kích thước bước với chi phí hai lần đánh giá mạng cho mỗi bước. Đối với dữ liệu Gauss chuẩn tắc, ước lượng nhiễu bằng $\hat{\boldsymbol\epsilon} = \bar\sigma \bar{\mathbf{x}} / (1 +
\bar\sigma^2)$ và dòng chính xác nhân $\bar{\mathbf{x}}$ với hệ số $\sqrt{(1 + \bar\sigma_s^2) / (1 + \bar\sigma_t^2)}$. Đi từ $\bar\sigma_t =
1$ về $\bar\sigma_s = 0.5$, hệ số chính xác là $0.791$; bước Euler cho $0.75$ còn Heun cho $0.80$ – sai số tương ứng là $0.041$ và $0.009$, tức giảm còn khoảng một phần tư sai số khi tốn gấp đôi số lần đánh giá. Riêng hai bước ở hai đầu mút không thể lấy hệ số góc thứ hai: tại $\bar\sigma = 0$ không còn nhiễu để ước lượng, còn bước xuất phát từ $\bar\sigma = \infty$ có độ dài vô hạn nên chỉ viết được dưới dạng $\hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$. Do đó bước cuối cùng về $\bar\sigma = 0$ và bước đầu tiên từ $\bar\sigma = \infty$ đều dùng bước Euler, nên hàm `heun_sample` tiêu tốn $2n - 1$ lần đánh giá cho $n$ bước, hoặc $2n - 2$ lần khi xuất phát từ nhiễu thuần túy trên đường đi tuyến tính.

<!--en:c31e1113-->
Liệu lần đánh giá thứ hai có đáng giá hay không lại phụ thuộc vào vị trí đặt các bước. Trên mô hình hỗn hợp một chiều với trường chính xác, phương pháp Heun trên lưới chia đều thua phương pháp Euler khi ngân sách dưới khoảng bốn mươi lần đánh giá, nhưng trên lưới dồn dày về phía dữ liệu thì Heun thắng ở mọi ngân sách – trong khi chính cách dồn bước ấy lại làm sai số của Euler tăng gấp hơn hai lần (:numref:`sec_mdl-sampling-learned-dynamics`). :citet:`Karras.Aittala.Aila.ea.2022` đã tách rạch ròi hai quyết định mà các bộ lấy mẫu trước đó thường gộp làm một – bậc của phương pháp giải và cách bố trí lưới bước – đồng thời dồn mật độ bước bằng cách chia đều theo $\bar\sigma^{1/\rho}$:

<!--en:7a98d71a-->
theo sau là bước cuối về $\bar\sigma = 0$, với $\bar\sigma_{\max} = 80$, $\bar\sigma_{\min} = 0.002$ và $\rho = 7$ cho dữ liệu ảnh trên $[-1, 1]$. Lưới bước là lựa chọn riêng của bộ lấy mẫu, hoàn toàn độc lập với đường đi lúc huấn luyện vì `make_pred` tự quy đổi mọi mức nhiễu sang thời gian riêng của mạng. Hàm `edm_grid` trả về danh sách mức nhiễu này và `heun_sample` thực hiện các bước Heun qua bất kỳ danh sách mức nhiễu nào. Ta in thử lưới mười bước của ba lựa chọn: chia đều theo thời gian trên đường đi bảo toàn phương sai, chia đều theo thời gian trên đường đi tuyến tính và lưới của Karras cùng cộng sự – được ta gọi là lưới EDM theo tên bài báo *Elucidating the Design Space of Diffusion-Based Generative Models*.

<!--en:7c7180ce-->
Những lưới chia đều theo thời gian lại trông khác hẳn nhau khi nhìn trên trục $\bar\sigma$. Lưới bảo toàn phương sai tiêu mất bốn trong mười bước vào khoảng giữa $152$ và $6.1$, rồi nhảy thẳng về dữ liệu từ mức $0.34$. Lưới tuyến tính gộp toàn bộ miền trên $9$ vào một bước nhảy duy nhất từ vô cùng và dành bảy bước cho khoảng từ $4$ xuống $0.11$. Lưới EDM xuất phát tại $80$, cũng dùng bốn bước ở miền trên $4$ nhưng dồn ba mức cuối cùng xuống dưới $0.12$. Cách phân bổ nào hợp với một mô hình không thể chỉ nhìn dãy số mà đoán được; ta sẽ đo trực tiếp trên ảnh ngay bên dưới.

<!--en:298b0b39-->
### Bộ tích phân hàm mũ và bộ giải đa bước

<!--en:536b5947-->
Phương pháp Heun tốn thêm lần đánh giá thứ hai ở mỗi bước để đạt bậc hai. Có một hướng đi rẻ hơn xuất phát ngay từ hệ tọa độ mà ta vẫn dùng suốt từ đầu tới giờ. Trong tọa độ gốc $\mathbf{x}$, ODE dòng xác suất chứa một phần tuyến tính theo $\mathbf{x}$ không hề phụ thuộc vào mạng nơ-ron: chẳng hạn trên đường đi bảo toàn phương sai, thành phần trôi co $\mathbf{x}$ lại với tốc độ $\tfrac12\beta(t)$ bất kể hàm điểm bằng bao nhiêu, trong đó $\beta(t)$ là tốc độ của lịch nhiễu. Nghiệm chính xác của phần tuyến tính này là một hàm suy giảm mũ – ở đây chính là thừa số $\alpha_t$ – và phép chia cho $\alpha_t$ khử trọn phần đó. Phương trình còn lại, $d\bar{\mathbf{x}} /
d\bar\sigma = \hat{\boldsymbol\epsilon}$, chỉ còn chứa duy nhất đầu ra của mạng. Tích phân chính xác phần tuyến tính và chỉ xấp xỉ số hạng phi tuyến của mạng chính là tư tưởng cốt lõi của *bộ tích phân hàm mũ* (exponential integrator) :cite:`Zhang.Chen.2023,Lu.Zhou.Bao.ea.2022`. DDIM giữ $\hat{\boldsymbol\epsilon}$ không đổi trên toàn bước nên là thành viên bậc nhất của họ này; phép đổi tọa độ biến DDIM thành phương pháp Euler thực chất chính là ý tưởng chủ đạo của các bộ giải đó. Các thành viên bậc cao hơn chỉ khác nhau ở cách chúng cho phép $\hat{\boldsymbol\epsilon}$ biến thiên trong phạm vi một bước. DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022` đánh giá mạng lần thứ hai tại trung điểm của bước tính trên trục $\log \bar\sigma$ (Bài tập :exref:`ex_samplers-dpm-solver`).

<!--en:779a3e66-->
Ta thậm chí có thể tránh luôn lần đánh giá thứ hai đó. Bước liền trước vốn đã tính $\hat{\boldsymbol\epsilon}$ tại mức nhiễu vừa đi qua, và một phương pháp *đa bước* (multistep) tận dụng lại ngay kết quả ấy: nó ngoại suy tuyến tính $\hat{\boldsymbol\epsilon}$ từ hai ước lượng gần nhất tới trung điểm của bước hiện tại. Ký hiệu $\Delta = \bar\sigma_s - \bar\sigma_t$ cho bước hiện tại, $\Delta'$ cho bước liền trước, cùng $\hat{\boldsymbol\epsilon}_t$, $\hat{\boldsymbol\epsilon}'$ là ước lượng ở đầu mỗi bước tương ứng, công thức bước Adams–Bashforth bậc hai có dạng

<!--en:cbc435ea-->
Khi ước lượng nhiễu không đổi giữa hai bước liên tiếp, công thức rút gọn về DDIM; khi nó thay đổi, số hạng hiệu chỉnh bám theo tốc độ biến thiên đó mà chỉ tốn đúng một lần đánh giá mạng mỗi bước. Bước đầu tiên chưa có ước lượng trước đó nên dùng bước Euler, và bước ngay sau điểm xuất phát $\bar\sigma = \infty$ (nơi $\Delta'$ vô hạn) cũng vậy. DPM-Solver++(2M) :cite:`Lu.Zhou.Bao.ea.2025` áp dụng cùng ý tưởng này lên ước lượng ảnh sạch và ngoại suy theo biến $\log \bar\sigma$; thuật toán này cùng các biến thể họ hàng của nó là lựa chọn thông dụng nhất ở ngân sách từ mười đến hai mươi lăm lần đánh giá. Hàm `multistep_sample` thực hiện bước cập nhật nêu trên qua bất kỳ danh sách mức nhiễu nào.

<!--en:e2465226-->
### Chất lượng mẫu theo số lần đánh giá trên ảnh

<!--en:f5619541-->
Trên dữ liệu ảnh, trường vận tốc phải học từ dữ liệu. Ta huấn luyện mạng U-Net có điều kiện theo lớp của :numref:`sec_diffusion-images` (khoảng 1.2 triệu tham số) trên mục tiêu vận tốc của đường đi tuyến tính trong mười nghìn bước cập nhật – chỉ mất vài phút trên một GPU. Một phần mười số nhãn được thay bằng nhãn rỗng và ta lấy mẫu từ trung bình trượt của bộ trọng số. Mạng duy nhất này phục vụ toàn bộ phần còn lại của mục. Các bộ lấy mẫu không dẫn hướng ($\gamma = 1$ bên dưới) yêu cầu đều khắp mọi lớp (mẫu thứ $i$ gán lớp $i$ mod 10), các bộ lấy mẫu có dẫn hướng ($\gamma > 1$) đánh giá thêm nhãn rỗng, còn phần nghịch đảo và chỉnh sửa gán cho mỗi ảnh đúng nhãn riêng của nó.

<!--en:604989db-->
Ta chấm điểm 1000 mẫu sinh bằng khoảng cách Fréchet (FD) so với 1000 ảnh kiểm tra trên không gian đặc trưng `d2l.FeatureCNN` (:numref:`sec_diffusion-images`). Ở kích thước mẫu này, bản thân hai tập ảnh thật rời nhau đã có FD xấp xỉ dưới 1 một chút và điểm số dao động từ 0.15 đến 0.2 giữa các lần rút ảnh (:numref:`subsec_diffusion-fd-reference`). Vì vậy, mọi phép đo đều được lặp lại trên ba tập gồm 1000 ảnh nhiễu dùng chung cho tất cả bộ lấy mẫu để đảm bảo so sánh ghép cặp, rồi báo cáo dưới dạng trung bình cộng trừ một nửa khoảng biến thiên; mức sàn đối chiếu tập ảnh kiểm tra với ba tập ảnh thật khác. Mọi chênh lệch nằm gọn trong nửa khoảng biến thiên đều không có ý nghĩa thống kê. Hàm `fd_runs` nhận thêm hệ số dẫn hướng $\gamma$ phục vụ tiểu mục kế tiếp; $\gamma = 1$ ứng với trường có điều kiện thuần túy.

<!--en:2e1878d0-->
Mức sàn đạt khoảng 0.9. Bảng đầu tiên giải quyết câu hỏi còn bỏ ngỏ ở trên khi chạy trên đường đi bảo toàn phương sai với lưới chia đều theo thời gian – tức DDIM với $\eta = 0$ chính là phương pháp Euler trên lưới đầu tiên vừa in ra. Nếu nhiễu mới thực sự sửa được những sai số mà bộ lấy mẫu tất định mang theo tới cuối chặng, thì $\eta = 1$ và chuỗi tổ tiên phải thu hẹp dần khoảng cách với $\eta = 0$ khi bước ngắn lại rồi vượt lên trước mốc một nghìn bước.

<!--en:fe584eee-->
Thực tế chúng chỉ tiến lại gần chứ không bao giờ vượt qua được. Từ mười cho tới hai trăm bước, $\eta = 0$ luôn đạt FD thấp hơn $\eta = 1$ từ một phần ba đến gần một nửa ở mọi ngân sách, vượt xa biên dao động ngẫu nhiên; tới một nghìn bước, cả ba mới hội tụ trong khoảng 0.2 quanh nhau (từ khoảng 1.3 đến 1.5). Trên mô hình này, việc bơm nhiễu mới không hề giúp ích: không ở ngân sách nào bộ lấy mẫu ngẫu nhiên thắng được $\eta = 0$ vượt quá nửa khoảng biến thiên, và ngay ở một nghìn bước chuỗi tổ tiên cũng chỉ hòa. Ở miền từ một trăm bước trở xuống, chuỗi tổ tiên thua nặng nhất: FD từ 8 đến 11 ở năm mươi bước, tệ hơn cả DDIM ở mười bước (nhỉnh hơn 5 một chút). Phương sai bước thuận của nó hợp với dữ liệu rộng ngang nhiễu, trong khi hình dáng món trang phục gần như đã an bài khi nhiễu xuống thấp, khiến phần phương sai dư thừa lộ ra thành hạt nhiễu lấm tấm – các hàng ảnh ở cuối tiểu mục kế tiếp sẽ cho thấy rõ hiện tượng này. Bản thân DDIM chỉ nhích khoảng một phần mười điểm FD sau mốc một trăm bước, và ngay tại năm mươi bước nó đã nằm trong khoảng một phần ba điểm so với chuỗi một nghìn bước dù chỉ tốn một phần hai mươi số lần đánh giá – đây chính là kết quả trung tâm của :citet:`Song.Meng.Ermon.2020`.

<!--en:2c9aa0fb-->
Kết luận về nhiễu mới ở đây thuộc về mô hình nhỏ này và không nên vội khái quát hóa sang các mô hình lớn. Trên ImageNet độ phân giải $64 \times 64$ điểm ảnh, :citet:`Karras.Aittala.Aila.ea.2022` nhận thấy việc bơm một lượng nhiễu nhỏ đã tinh chỉnh trước mỗi bước Heun giúp vượt qua bộ lấy mẫu tất định; các bộ lấy mẫu dự đoán – hiệu chỉnh của :citet:`song2021score` chèn các bước Langevin xen giữa các bước giải ODE cũng mang lại hiệu quả tương tự; còn kỹ thuật lấy mẫu Restart :cite:`Xu.Deng.Cheng.ea.2023` thu lợi rõ nhất ở ngân sách bước lớn. Cơ chế đằng sau vẫn là lực kéo Langevin đã phân tích ở trên: mô hình lớn trên dữ liệu phức tạp mắc những lỗi xấp xỉ mà nhiễu ở các bước sau vẫn còn sửa được, và khi có đủ nhiều bước thì lợi ích hiệu chỉnh vượt qua lượng phương sai do nhiễu cộng thêm.

<!--en:687bfc98-->
Bảng thứ hai đếm số lần đánh giá mạng thay vì đếm số bước, bởi đó mới là chi phí thực sự để sinh một mẫu. Bảng chạy phương pháp Euler, phương pháp Heun và bộ lấy mẫu đa bước ở ngân sách khoảng 10 đến 100 lần đánh giá trên ba loại lưới: lưới tuyến tính, lưới EDM của Karras và cộng sự với $\rho = 7$ và lưới EDM với $\rho = 3$ (dịch bớt các mức nhiễu từ đầu dữ liệu về phía nhiễu cao). Phương pháp Heun đi số bước bằng khoảng một nửa, và trên các lưới EDM – vốn xuất phát từ mức nhiễu hữu hạn – tốn ít hơn ngân sách danh nghĩa một lần đánh giá.

<!--en:91c99e59-->
Hai bảng kết quả gặp nhau ở đâu? Đồ thị dưới đây đặt chung các bộ lấy mẫu của bảng thứ nhất cùng ba bộ giải trên lưới tuyến tính lên một trục hoành duy nhất là số lần đánh giá mạng.

<!--en:a1410a17-->
Các phương pháp bậc hai chạm tới vùng bình nguyên FD tiệm cận của mô hình ($\approx 1.1$–$1.3$, cao hơn mức sàn mẫu hữu hạn khoảng $0.3$) sớm nhất: phương pháp Heun trên lưới tuyến tính đạt $\approx 1.2$–$1.3$ ngay ở 20 lần đánh giá hàm, bộ giải đa bước bậc hai đạt tới đó ở mốc 50, còn phương pháp Euler cần từ 50 đến 100 lần.

<!--en:29e9efbe-->
Cách bố trí bước quan trọng không kém gì bậc của bộ giải. Tại 10 lần đánh giá, phương pháp Euler đạt $\approx 3.2$ trên lưới tuyến tính, $\approx 5$ trên lưới VP và $\approx 6.5$ trên lưới EDM ($\rho = 7$), trong khi phương pháp Heun đạt $\approx 1.6$ trên lưới tuyến tính so với mức $12$–$15$ trên lưới EDM. Hạ $\rho$ xuống $3$ (chuyển bớt bước từ đầu dữ liệu sang miền nhiễu cao) còn làm kết quả ở 10 và 20 lần đánh giá xấu đi hơn nữa. Ở miền $\bar\sigma \approx 4$ trở lên (gấp nhiều lần độ lệch chuẩn điểm ảnh $\approx 0.7$), bức ảnh nhiễu gần như là nhiễu Gauss thuần túy nên quỹ đạo hầu như thẳng tắp; lưới tuyến tính băng qua miền $\bar\sigma > 4$ chỉ trong hai bước ($\infty \to 9 \to 4$), trái lại lưới EDM 10 bước tiêu tốn tới bốn bước ở đó và để lại quá ít bước cho dải trung gian nơi cấu trúc trang phục thực sự hình thành.

<!--en:c41b2359-->
### Sai số tích phân, dẫn hướng và cách chọn bộ lấy mẫu

<!--en:55bf586a-->
Cho tới lúc này mới chỉ có một mình thước đo FD cầm cân nảy mực, mà FD chỉ chấm điểm cả một tập mẫu gộp chung. Nó không cho biết từng mẫu riêng lẻ nằm cách bao xa so với điểm đích mà phép tích phân chính xác trường vận tốc sẽ đi tới từ cùng bức ảnh nhiễu đó. Để thấy bộ giải đánh mất những gì nằm ngoài tầm nhìn của FD, ta tích phân từng ảnh nhiễu bằng 200 lần đánh giá của phương pháp Heun làm nghiệm tham chiếu, rồi đo khoảng cách căn trung bình bình phương trên mỗi điểm ảnh của từng bộ giải tới nghiệm tham chiếu ấy.

<!--en:b4bcbdb1-->
Ta thực hiện phép đo này cho hai trường vận tốc, bởi dẫn hướng làm thay đổi chính trường vector đang được tích phân. Dẫn hướng không cần bộ phân loại (:numref:`subsec_diffusion-images-guided`) ngoại suy từ dự đoán không nhãn sang dự đoán có nhãn theo $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing +
\gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$, nên $\gamma = 1$ là trường có điều kiện thông thường còn mỗi lần đánh giá có dẫn hướng tốn hai lượt chạy mạng. Một trường ngoại suy vượt ra ngoài cả hai thành phần cấu tạo nên nó hẳn phải biến thiên nhanh hơn dọc quỹ đạo, do đó ta dự đoán mọi bộ giải đều cần nhiều lần đánh giá hơn để bám theo trường tại $\gamma = 2$.

<!--en:6d2cdeba-->
Hai thước đo cho kết quả trái chiều nhau, và chính sự trái chiều ấy dạy ta một bài học sâu sắc về FD. Tại mười lần đánh giá không dẫn hướng, mẫu của Heun nằm cách nghiệm tham chiếu xa hơn mẫu của Euler (khoảng cách 0.12 đến 0.13 so với khoảng 0.1), thế nhưng FD của Heun lại tốt gấp đôi Euler (khoảng 1.6 so với khoảng 3.2). FD chấm điểm phân phối chung của cả tập mẫu chứ không chấm sai số quỹ đạo của từng mẫu riêng lẻ: một bộ giải có thể vẽ nhầm sang chiếc áo khác cho một ảnh nhiễu cụ thể mà vẫn tạo ra một tập ảnh sinh chân thực.

<!--en:d80aa3e6-->
Dẫn hướng quả nhiên khiến trường vận tốc khó bám theo hơn đúng như dự đoán. Tại $\gamma = 2$, bản thân nghiệm tham chiếu đạt FD khoảng 2.1 đến 2.3 vì dẫn hướng đánh đổi tính chân thực toàn phân phối lấy độ khớp lớp. Ở hai mươi lần đánh giá, mọi bộ giải vẫn còn cao hơn nghiệm tham chiếu từ 0.4 đến 1 điểm; tới năm mươi lần đánh giá, bộ lấy mẫu đa bước đã chạm vào vùng giá trị (hoặc mép vùng) của nghiệm tham chiếu, trong khi phương pháp Heun vẫn cao hơn từ 0.15 đến 0.2 và Euler cao hơn khoảng 0.3. Tuy nhiên khoảng cách quỹ đạo chỉ xác nhận một phần dự đoán: tại hai mươi lần đánh giá, khoảng cách của Heun tới nghiệm tham chiếu tăng thêm từ một phần ba đến một nửa so với khi không dẫn hướng, nhưng khoảng cách của Euler và của bộ lấy mẫu đa bước chỉ nhích tối đa một phần sáu; đồng thời ở cả mười lẫn hai mươi lần đánh giá, bộ lấy mẫu đa bước luôn bám sát nghiệm tham chiếu nhất trong ba phương pháp. Như vậy khi có dẫn hướng, chỉ duy nhất bộ lấy mẫu đa bước chạm tới vùng bình nguyên ở năm mươi lần đánh giá (tương đương một trăm lượt chạy mạng); cả Heun lẫn Euler đều cần nhiều hơn thế mà bảng số liệu chưa cho biết là bao nhiêu.

<!--en:4d59de78-->
Sai số tích phân cũng có thể quan sát trực tiếp bằng mắt thường. Dưới đây là tám bức ảnh sinh từ bốn bộ lấy mẫu trên cùng tám ảnh nhiễu khởi tạo và nhãn lớp: chuỗi tổ tiên 50 bước, DDIM 10 bước, DDIM 50 bước và phương pháp Heun trên lưới tuyến tính với 20 lần đánh giá.

<!--en:b293731e-->
Ba hàng tất định khớp nhau từng cột một vì các bộ lấy mẫu tất định cùng xấp xỉ một ánh xạ duy nhất từ nhiễu sang ảnh; ở mức mười bước, các chi tiết nhỏ như họa tiết in và đường biên bị làm nhẵn mất, trong khi năm mươi bước DDIM và phương pháp Heun thống nhất rõ nét trên các chi tiết đó. Hàng của chuỗi tổ tiên trông lợn cợn hạt với nền và bề mặt vải lấm tấm đốm nhiễu – đó chính là lượng phương sai dư thừa ở bảng đầu tiên hiện hình trên ảnh.

<!--en:5bfc1105-->
Vậy khi đứng trước một mô hình mới chưa từng đo đạc, ta nên chọn bộ lấy mẫu theo quy trình nào? Hãy cố định một tập ảnh nhiễu và một thước đo chất lượng, bắt đầu bằng một bộ giải tất định ngay trên lưới của đường đi huấn luyện gốc, rồi nhân đôi dần số lần đánh giá cho tới khi điểm số biến thiên nhỏ hơn biên dao động giữa các lần gieo hạt giống. Phần sai số còn lại khi ấy là lỗi của bản thân mô hình; điều tốt nhất một bộ lấy mẫu có thể làm là ngừng cộng thêm lỗi của riêng nó. Trên mô hình của mục này, quy trình dừng lại ngay nơi các đường cong trên đồ thị đi ngang – khoảng hai mươi lần đánh giá với phương pháp Heun – và nhiễu mới không bao giờ có lợi. Khi bật dẫn hướng, điểm dừng lùi xuống khoảng năm mươi lần đánh giá của bộ lấy mẫu đa bước; với chi phí chỉ một lần đánh giá mỗi bước kèm sai số tích phân nhỏ nhất, đây là lựa chọn mặc định tốt hơn cho chế độ có dẫn hướng. Bất kỳ lưới bước nào mượn từ bài báo khác cũng phải vượt qua đúng bài kiểm tra này trước khi được phép thay thế lưới huấn luyện gốc. Ở mức mười lần đánh giá, chưa bộ giải nào chạm tới bình nguyên chất lượng, và muốn đạt tới đó chỉ trong một hoặc hai bước thì ta cần một kiểu mô hình khác hẳn (:numref:`sec_diffusion-few-step`).

<!--en:93fd633d-->
## Nghịch đảo và chỉnh sửa ảnh

<!--en:c51fb937-->
Một bộ lấy mẫu tất định tích phân một phương trình vi phân, mà phương trình vi phân thì có thể chạy theo bất kỳ chiều nào. Chạy ngược phương trình từ ảnh lên nhiễu sẽ gán cho mỗi bức ảnh một ảnh nhiễu tương ứng – gọi là *mã* (code) của bức ảnh – mà từ đó bộ lấy mẫu tái tạo lại được bức ảnh ban đầu. Các mã này cho phép nội suy mượt giữa hai bức ảnh. Cũng chính bộ lấy mẫu ấy, khi xuất phát từ một bức ảnh được nhiễu hóa một phần hoặc bị ràng buộc ở từng bước, sẽ thực hiện chỉnh sửa và tô điền khuyết mà hoàn toàn không cần huấn luyện lại.

<!--en:5a1fee50-->
### Mã tiềm ẩn

<!--en:676102e7-->
Hàm `ddim_invert` chạy bộ lấy mẫu tất định theo chiều đi lên, từ bức ảnh tại $t = 0$ hướng về nhiễu. Mỗi bước đi từ mức $t$ lên mức kế tiếp $t' > t$ bằng bước Euler

<!--en:79434d1b-->
với ước lượng nhiễu được đọc tại đầu dưới – điểm duy nhất mà bộ mã hóa hiện có trong tay. Riêng bước đầu tiên tại $\bar\sigma = 0$ (nơi bộ dự đoán chưa xác định) đọc bức ảnh tại mức nhiễu của nấc kế tiếp.

<!--en:0c6b723d-->
Ở chiều về, bộ giải mã bước ngược xuống bằng $\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_{t'}, \bar\sigma_{t'})$ đọc tại đầu trên. Hai ước lượng ở hai chiều lệch nhau đúng bằng lượng biến thiên của $\hat{\boldsymbol\epsilon}$ qua một bước, nên hành trình khứ hồi không hoàn toàn chính xác ngay cả khi dùng trường chính xác, và sai số khứ hồi sẽ co nhỏ theo kích thước bước giống như mọi sai số bậc nhất. Vì cả chiều đi lẫn chiều về đều tích phân trên cùng một trường vector, sai số khứ hồi thuần túy là sai số rời rạc hóa trên trường đó bất kể bản thân trường có khớp phân phối thật hay không. Điều duy nhất mà trường học được có thể gây thêm là biến thiên gắt hơn dọc quỹ đạo so với trường chính xác, khiến hành trình khứ hồi hội tụ chậm hơn. Ta mã hóa rồi giải mã 100 ảnh kiểm tra (mỗi ảnh kèm nhãn thật của nó) với từ 10 đến 200 bước trên đường đi tuyến tính, đồng thời đưa 20 000 điểm của mô hình hỗn hợp qua cùng hành trình khứ hồi với trường chính xác.

<!--en:871a1a0f-->
Cả hai hành trình khứ hồi đều có sai số và cả hai sai số đều giảm đều đặn: khi tăng từ mười lên một trăm bước, sai số căn trung bình bình phương giảm khoảng sáu lần ở cả hai bài toán (thấp hơn mức giảm mười lần lý thuyết của sai số bậc nhất), và từ mốc năm mươi bước trở đi sai số trên ảnh giảm nhanh ít nhất ngang với trên mô hình hỗn hợp. Như vậy trường học được không hề gồ ghề hơn trường chính xác dọc theo các quỹ đạo của nó, và phần sai số còn lại hoàn toàn là sai số bước chia. Ở năm mươi bước, sai số đạt 0.05 đến 0.06 trên mỗi điểm ảnh (trên thang từ $-1$ đến $1$) và hàng ảnh thứ ba rất sát ảnh gốc; ở mười bước, sai số vào khoảng 0.19 và hàng thứ hai đánh mất các chi tiết mịn như họa tiết kẻ ca-rô trên chiếc áo sơ mi cuối cùng.

<!--en:38a37ed3-->
Bản thân các mã thu được lại kém mỹ mãn hơn. Độ lệch chuẩn của chúng chỉ đạt khoảng 0.7 ở mười bước và vẫn dưới 0.9 ở hai trăm bước, nghĩa là một mã tái tạo đúng bức ảnh gốc có biên độ hẹp hơn nhiễu chuẩn tắc mà bộ lấy mẫu vốn được thiết kế để xuất phát. Nói cách khác, mã nghịch đảo không phải là một mẫu điển hình của nhiễu Gauss chuẩn tắc, nên ta phải hết sức cẩn trọng mỗi khi nội suy giữa các mã hoặc rút mẫu mới ở lân cận chúng.

<!--en:65e47e36-->
Các phương pháp chỉnh sửa ảnh chụp thực tế thông qua mã nghịch đảo còn vấp phải một trở ngại thứ hai tách biệt. Phép nghịch đảo đi theo quỹ đạo của một trường vận tốc, trong khi bộ lấy mẫu có dẫn hướng lại tích phân một trường khác hẳn, nên khi lấy mẫu có dẫn hướng từ mã vừa tìm được, quỹ đạo sẽ rẽ sang hướng khác và không còn trả về bức ảnh gốc nữa. Kỹ thuật nghịch đảo văn bản rỗng :cite:`Mokady.Hertz.Aberman.ea.2023` khắc phục điều này bằng cách tối ưu vector embedding nhãn rỗng ở từng bước cho tới khi bộ lấy mẫu có dẫn hướng tái tạo khớp bức ảnh từ mã của nó.

<!--en:7c9f7278-->
Vì bộ lấy mẫu là hàm liên tục theo mã đầu vào, ta có thể chuyển dịch dần giữa hai bức ảnh bằng cách nội suy giữa hai mã của chúng. Tuy nhiên đoạn thẳng nối trực tiếp lại là một đường đi tồi. Tại trung điểm giữa hai mã có cùng chuẩn $r$ hợp với nhau góc $\omega$, chuẩn vector chỉ còn $r \cos(\omega/2)$ – nhỏ hơn một thừa số xấp xỉ $\sqrt{2}$ khi hai mã gần như trực giao (như hai ảnh nhiễu độc lập trong không gian nhiều chiều) – mà bộ giải mã chưa bao giờ được khởi động từ một mã ngắn như thế. Thay vào đó, nội suy cầu di chuyển dọc theo cung tròn lớn nối hai mã:

<!--en:52a5422e-->
giúp bảo toàn chuẩn của hai đầu mút. Ta giải mã tám điểm nằm trên cung nối mã 50 bước của hai chiếc bốt cổ ngắn trong tập kiểm tra; việc chọn cùng một lớp cho cả hàng cho phép bộ giải mã dùng chung một nhãn duy nhất.

<!--en:875825fc-->
Hình dáng chuyển đổi từ từ từ chiếc bốt này sang chiếc bốt kia, nhưng các khung hình ở giữa trông giống hai chiếc bốt chồng mờ lên nhau hơn là một chiếc bốt thứ ba hoàn chỉnh. Nội suy cầu giữ cho các mã có đúng chuẩn độ dài, nhưng không có cơ chế nào buộc bộ giải mã phải ánh xạ mọi điểm nằm giữa hai chiếc bốt thành một chiếc bốt thứ ba.

<!--en:e3c292ab-->
### Chỉnh sửa bằng nhiễu hóa một phần

<!--en:9490ddbf-->
Phép nghịch đảo tìm nhiễu tái tạo lại nguyên xi bức ảnh. Để chỉnh sửa ảnh, ta lại muốn điều ngược lại: một điểm xuất phát quên đi các chi tiết vụn của đầu vào nhưng giữ lại bố cục tổng thể. Vì vậy, :citet:`Meng.He.Song.ea.2022` làm nhiễu trực tiếp một đầu vào phác thảo thô $\mathbf{y}$ (chẳng hạn nét vẽ tay hoặc ảnh cắt ghép sơ sài) bằng nhiễu mới tới thời điểm trung gian $t_0$ theo $\mathbf{x}_{t_0} = \alpha_{t_0}
\mathbf{y} + \sigma_{t_0} \boldsymbol\epsilon$, rồi chạy bộ lấy mẫu từ $t_0$ ngược về đầu dữ liệu. Nhiễu che khuất những chi tiết giả tạo không có ở ảnh thật, bộ lấy mẫu thay thế chúng bằng chi tiết chân thực, trong khi bố cục thô vẫn sống sót. Thời điểm $t_0$ điều chỉnh cán cân giữa độ trung thành với đầu vào và tính chân thực của ảnh đầu ra. Cán cân ấy có thể tốt đến mức nào?

<!--en:86d978e1-->
Đầu vào thô của ta là mười bức ảnh trung bình lớp – những bóng mờ nhòe nhoẹt chẳng giống bất kỳ món trang phục thật nào – mỗi ảnh được làm nhiễu một trăm lần tới $t_0 \in \{0.3,
0.5, 0.7, 1\}$ rồi tích phân ngược về dữ liệu bằng 25 bước DDIM dưới nhãn lớp tương ứng. Ta in bình phương khoảng cách trung bình trên mỗi điểm ảnh so với đầu vào (độ trung thành) cùng FD của 1000 ảnh đầu ra (tính chân thực); hàng $t_0 = 0$ hiển thị chính các ảnh đầu vào.

<!--en:c3e8b8ef-->
Bản thân các ảnh đầu vào có FD từ 85 đến 87; khi $t_0$ tăng, khoảng cách tới đầu vào tăng lên còn FD giảm xuống. Tại $t_0 = 0.3$, ảnh đầu ra sắc hơn ảnh trung bình nhưng loang lổ, với FD khoảng 30 – ngang chuỗi tổ tiên mười bước và thua xa mọi bộ lấy mẫu tất định. Tại $0.5$, ảnh đã ra dáng trang phục nhưng mang kết cấu kỳ dị (FD từ 11 đến 12). Phải tới $0.7$ thì FD (khoảng 4) mới tiệm cận các bộ lấy mẫu tất định mười bước, và lúc này chỉ còn đường viền cùng tư thế của đầu vào được giữ lại. Tại $t_0 = 1$, đầu vào biến mất hoàn toàn: mỗi đầu ra là một mẫu sinh mới tinh của lớp tương ứng với FD dưới 2; và vì hai hàng xuất phát từ cùng các ảnh nhiễu nên hàng $0.7$ và hàng $1$ trông khá giống nhau ở nhiều cột. Đối với một đầu vào thô sơ như ảnh trung bình lớp, tính chân thực chỉ xuất hiện ở mức $t_0$ đã xóa gần hết dấu vết đầu vào.

<!--en:d8ef96b5-->
### Tô điền khuyết

<!--en:6eeabbd8-->
Giả sử ta biết trước một phần bức ảnh – chẳng hạn nửa trên – và muốn mô hình tự điền nốt phần còn lại. Ký hiệu $\mathbf{m}$ là mặt nạ nhận giá trị một trên các điểm ảnh đã biết và $\mathbf{y}$ là giá trị của chúng. Ở mọi mức nhiễu, ta đều biết các điểm ảnh đã biết của $\mathbf{x}_s$ phải có phân phối như thế nào: bằng $\alpha_s
\mathbf{y}$ cộng thêm nhiễu ở thang đo $\sigma_s$. Vì thế, kỹ thuật tô điền khuyết bằng thay thế :cite:`song2021score,Lugmayr.Danelljan.Romero.ea.2022` thực hiện từng bước lấy mẫu như bình thường rồi ghi đè vùng điểm ảnh đã biết bằng một bản sao nhiễu hóa mới của $\mathbf{y}$ tại mức nhiễu mới:

<!--en:cfa8c511-->
Phép thay thế này chỉ là một xấp xỉ. Mỗi bước dịch chuyển toàn bộ điểm ảnh như thể vùng đã biết cũng tự do biến đổi, rồi bất ngờ ghi đè vùng đã biết bằng nhiễu mới chẳng hề hay biết bước vừa rồi đã đưa chúng đi đâu. Các điểm ảnh chưa biết chỉ kịp nhận thông tin về vùng đã biết ở lần mạng nhìn vào bức ảnh nhiễu ở bước kế tiếp, nên bộ lấy mẫu không rút mẫu chính xác từ phân phối có điều kiện theo các điểm ảnh đã biết. Hàm `inpaint` chạy bộ lấy mẫu từng bước một để chừa chỗ cho thao tác ghi đè này.

<!--en:15bf8d07-->
Ta giữ lại nửa trên của tám ảnh kiểm tra và yêu cầu sinh ba phương án điền khuyết cho mỗi ảnh từ các nhiễu khác nhau dưới nhãn lớp của ảnh đó. Các hàng lần lượt hiển thị nửa ảnh đã biết, ba phương án hoàn thiện và ảnh gốc ban đầu.

<!--en:a08b45c5-->
Hầu hết các phương án hoàn thiện đều nối tiếp nửa ảnh đã biết thành một món trang phục hợp lý thuộc đúng lớp, đồng thời ba phương án của cùng một ảnh có hình dáng đa dạng rõ rệt. Tuy nhiên tính chất xấp xỉ lộ ra ngay tại đường giáp ranh: ở vài ảnh hoàn thiện – rõ nhất là các mẫu áo sơ mi – nửa dưới mang kết cấu hoặc sắc độ sáng tối lệch hẳn nửa trên (Bài tập :exref:`ex_samplers-repaint` đo đạc và khắc phục hiện tượng này).

<!--en:89226247-->
Mọi bộ lấy mẫu trong mục này đều tích phân cùng một trường vận tốc đã huấn luyện và chỉ khác nhau ở thuật toán tích phân. Bản thân trường vận tốc đó từ đầu tới giờ vẫn được ta mặc nhiên tin dùng: nó sinh ra từ hàm mất mát sai số bình phương không trọng số trên một mục tiêu do ta chọn. Mục tiếp theo sẽ đặt câu hỏi vì sao hàm mất mát ấy là lựa chọn đúng đắn, cũng như việc thay đổi mục tiêu, đường đi và trọng số sẽ làm thay đổi những gì.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:6469307d-->
Vì quá trình huấn luyện chỉ phụ thuộc vào phân phối biên của $\mathbf{x}_t$ tại từng thời điểm $t$, một mạng đã huấn luyện duy nhất có thể phục vụ toàn bộ họ bộ lấy mẫu DDIM được tham số hóa bởi cường độ ngẫu nhiên $\eta \ge 0$. Tại $\eta = 0$, DDIM hoàn toàn tất định và trùng khít với phương pháp Euler trên ODE dòng xác suất $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ trong hệ tọa độ co giãn $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha_t, \sigma_t/\alpha_t)$. Trên mô hình Fashion-MNIST của ta, các bộ giải ODE tất định luôn vượt trội so với các bộ lấy mẫu ngẫu nhiên ($\eta = 1$ và chuỗi tổ tiên) ở ngân sách nhỏ và trung bình: phương pháp bậc hai của Heun trên lưới tuyến tính chạm bình nguyên FD của mô hình chỉ sau khoảng 20 lần đánh giá, trong khi bộ giải đa bước Adams–Bashforth bậc hai chạm bình nguyên có dẫn hướng ở mốc 50 lần đánh giá với chi phí một lần đánh giá mỗi bước. Chạy ngược ODE tất định (`ddim_invert`) ánh xạ bất kỳ bức ảnh nào sang một mã nhiễu tiềm ẩn, hỗ trợ nội suy cầu tiềm ẩn, chỉnh sửa ảnh bằng nhiễu hóa một phần và tô điền khuyết thay thế mà không cần huấn luyện lại.

<!--en:2294243a-->
## Bài tập

<!--en:9856a47d-->
1. **Bước thuận và thành viên Markov.** ● Khi biết $\mathbf{x}_0$, hãy rút $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t
       \boldsymbol\epsilon$ và $\mathbf{x}_s$ từ :eqref:`eq_diffusion-ddim-family` với cùng vector nhiễu $\boldsymbol\epsilon$.
    1. Hãy tính kỳ vọng và ma trận hiệp phương sai của $\mathbf{x}_t$ khi biết $\mathbf{x}_s$ và $\mathbf{x}_0$ bằng cách lấy điều kiện trên phân phối Gauss đồng thời.
    1. Hãy chứng minh rằng kỳ vọng này phụ thuộc vào $\mathbf{x}_0$ trừ phi $\tilde\sigma$ nhận giá trị ứng với $\eta = 1$, và khi đó phân phối có điều kiện trở thành bước thuận $\mathbf{x}_t = (\alpha_t / \alpha_s) \mathbf{x}_s +
       \sqrt{\sigma_t^2 - (\alpha_t / \alpha_s)^2 \sigma_s^2}\,
       \boldsymbol\nu$ của chuỗi nhiễu hóa trong :numref:`sec_diffusion-gaussian-paths`; từ đó kết luận rằng chuỗi này là thành viên duy nhất trong họ có quá trình thuận mang tính Markov.
    1. Hãy chỉ ra rằng khi $\tilde\sigma = 0$ ở mọi bước, quá trình thuận có dạng $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t
       \boldsymbol\epsilon$ với một vector $\boldsymbol\epsilon$ duy nhất dùng chung cho mọi thời điểm. Vì sao bài toán hồi quy không thể phân biệt các quá trình thuận này với nhau?
   :exlabel:`ex_samplers-forward-step`

<!--en:3dd5c07c-->
1. **Dữ liệu Gauss.** Xét dữ liệu một chiều tuân theo phân phối $\mathcal{N}(0, v)$.
    1. Trong hệ tọa độ $(\bar x, \bar\sigma)$, hãy chứng minh rằng ước lượng nhiễu chính xác là $\hat\epsilon = \bar\sigma \bar x / (v + \bar\sigma^2)$, một bước nhảy tất định từ $\bar\sigma$ về $\bar\sigma'$ nhân $\bar x$ với thừa số $(v + \bar\sigma \bar\sigma') / (v +
       \bar\sigma^2)$, trong khi dòng chính xác nhân nó với $\sqrt{(v +
       \bar\sigma'^2) / (v + \bar\sigma^2)}$.
    1. Hãy chứng minh rằng thừa số của bước nhảy tất định không bao giờ vượt quá thừa số chính xác, và dấu bằng chỉ xảy ra khi $\bar\sigma' = \bar\sigma$. Điều này hàm ý gì về phương sai của các mẫu tất định sinh ra trên dữ liệu Gauss đối với bất kỳ lưới bước nào?
    1. Bây giờ xét một thành viên bất kỳ của họ :eqref:`eq_diffusion-ddim-step` với $0 \leq \eta \leq 1$ và các ước lượng chính xác. Hãy viết phương sai của $x_s$ sau một bước xuất phát từ $x_t \sim \mathcal{N}(0, \alpha_t^2 v +
       \sigma_t^2)$ dưới dạng hàm của $c = \sqrt{\sigma_s^2 -
       \tilde\sigma^2}$, rồi dùng bất đẳng thức Cauchy–Schwarz để chứng minh rằng phương sai này luôn nhỏ hơn giá trị chính xác $\alpha_s^2 v + \sigma_s^2$ và giảm dần khi $\eta$ tăng. Kết quả này giải thích hiện tượng nào trong các giá trị độ trải đã in ra ở mục này?
    1. Lấy $v = 0.25$ – phương sai trên một tọa độ của mỗi mode trong `mix`. Hãy tính độ lệch chuẩn $s$ của các mẫu tất định xuất phát từ $x_1
       \sim \mathcal{N}(0, 1)$ trên các lưới bảo toàn phương sai gồm 200, 50, 20, 10 và 5 bước. Hãy so sánh $2s^2$ (độ trải của đám mây hai chiều có độ lệch chuẩn này trên mỗi tọa độ) với mức $0.5$ của dữ liệu và với các giá trị độ trải đã in trong mục này. Mô hình một mode Gauss dự đoán đúng mức độ co hẹp của hỗn hợp, dự đoán co nhiều hơn hay co ít hơn?
   :exlabel:`ex_samplers-gaussian-data`

<!--en:934801a8-->
1. [extended] **Bộ lấy mẫu bậc hai theo log-SNR.** ●● DPM-Solver-2 :cite:`Lu.Zhou.Bao.ea.2022` thực hiện bước đi từ $\bar\sigma$ về $\bar\sigma'$ qua hai lần đánh giá, trong đó lần thứ hai đặt tại trung điểm $\bar\sigma_m = \sqrt{\bar\sigma \bar\sigma'}$ trên trục $\log \bar\sigma$: $\bar{\mathbf{x}}_m = \bar{\mathbf{x}} + (\bar\sigma_m - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ và $\bar{\mathbf{x}}' = \bar{\mathbf{x}} + (\bar\sigma' - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_m, \bar\sigma_m)$.
    1. Đặt $h = \log(\bar\sigma / \bar\sigma')$. Hãy viết độ biến thiên chính xác của $\bar{\mathbf{x}}$ qua bước đi dưới dạng tích phân của $\hat{\boldsymbol\epsilon}$ dọc theo quỹ đạo, rồi chứng minh rằng sai số cục bộ của công thức cập nhật trên có bậc $O(\bar\sigma h^3)$ trong khi sai số cục bộ của bước Euler là $O(\bar\sigma h^2)$. Giả thiết rằng $\hat{\boldsymbol\epsilon}$ là hàm trơn theo $\log \bar\sigma$ dọc quỹ đạo và thỏa điều kiện Lipschitz theo $\mathbf{x} =
       \bar{\mathbf{x}} / \sqrt{1 + \bar\sigma^2}$ (tức có hằng số Lipschitz cỡ $1/\bar\sigma$ theo biến $\bar{\mathbf{x}}$ khi $\bar\sigma$ lớn).
    1. Hãy lập trình công thức cập nhật này theo giao diện `pred(x, alpha, sigma)` bằng cách dùng $\alpha = 1 / \sqrt{1 + \bar\sigma^2}$ và $\sigma = \bar\sigma
       \alpha$, đồng thời thực hiện bước cuối về $\bar\sigma = 0$ bằng phương pháp Euler. Hãy so sánh nó với `ode_sample`, `heun_sample` và `multistep_sample` ở khoảng 11, 21 và 51 lần đánh giá – trên mô hình hỗn hợp với `pred_exact` qua khoảng cách tới nghiệm tham chiếu 1000 bước, và trên dữ liệu ảnh qua FD.
    1. Hãy lặp lại thí nghiệm với các mức nhiễu chia đều trên trục $\log \bar\sigma$ từ 80 xuống 0.002. Tổ hợp phương pháp và lưới nào tốt nhất ở từng mức ngân sách?
   :exlabel:`ex_samplers-dpm-solver`

<!--en:512c2a12-->
1. **Phương sai ngược tối ưu.** ● Một bước ngẫu nhiên từ $t$ về $s$ dịch chuyển tới kỳ vọng hậu nghiệm $\alpha_s \hat{\mathbf{x}}_0 + \sigma_s \kappa
   \hat{\boldsymbol\epsilon}$ rồi cộng nhiễu Gauss có phương sai $v$ trên mỗi tọa độ. :citet:`ho2020denoising` đã thử cả phương sai bước thuận lẫn phương sai hậu nghiệm; :citet:`Bao.Li.Zhu.ea.2022` tìm ra giá trị $v$ tối ưu cho phân phối dữ liệu bất kỳ. Giả sử các ước lượng là chính xác và ký hiệu $\bar e_t =
   \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 / d$ là sai số bình phương trung bình trên mỗi tọa độ của ước lượng nhiễu chính xác tại thời điểm $t$ trong không gian $d$ chiều.
    1. Bài tập :exref:`ex_gaussian-paths-gaussian-reversal` câu (a) của :numref:`sec_diffusion-integration` chỉ ra rằng phân phối chuyển tiếp ngược thật $q(\mathbf{x}_s \mid \mathbf{x}_t)$ có hiệp phương sai $\tau^2
       \mathbf{I} + c^2 \textrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)$, trong đó $c$ là hệ số của $\mathbf{x}_0$ trong kỳ vọng của $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$. Hãy viết kỳ vọng đó dưới dạng $\alpha_s \mathbf{x}_0 + \sigma_s \kappa \boldsymbol\epsilon$ với $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t
       \mathbf{x}_0)/\sigma_t$, rồi suy ra $\tau^2 = \tilde\sigma^2$ (phương sai hậu nghiệm) và $c = k = \alpha_s - \sigma_s \kappa\,
       \alpha_t / \sigma_t$. Kỳ vọng của phân phối chuyển tiếp ngược thật bằng bao nhiêu?
    1. Hãy chứng minh rằng giá trị $v$ cực tiểu hóa kỳ vọng phân kỳ KL từ $q(\mathbf{x}_s \mid \mathbf{x}_t)$ sang bước chuyển Gauss là $v^\star = \tilde\sigma^2 + k^2 \bar\sigma_t^2 \bar e_t$, đồng thời $\bar e_t = 1 - \sigma_t^2\, \mathbb{E}\|\nabla \log
       p_t(\mathbf{x}_t)\|^2 / d$, nghĩa là $v^\star$ được xác định hoàn toàn chỉ từ hàm điểm.
    1. Hãy chứng minh rằng $v^\star$ trùng với phương sai hậu nghiệm khi dữ liệu chỉ gồm một điểm duy nhất, và trùng với phương sai bước thuận khi dữ liệu có phân phối Gauss chuẩn tắc trên đường đi bảo toàn phương sai.
    1. (Tùy chọn, lập trình.) Hãy ước lượng $\bar e_t$ trên mô hình hỗn hợp với `pred_exact` dọc lưới bảo toàn phương sai 50 bước, rồi so sánh độ trải của 20 000 mẫu sinh từ bước ngẫu nhiên ứng với ba lựa chọn phương sai trên.
   :exlabel:`ex_samplers-optimal-variance`

<!--en:cbf31aa2-->
1. [code] **Tô điền khuyết có điều hòa biên.** ● Các phương án hoàn thiện của hàm `inpaint` có thể lệch tông với nửa ảnh đã biết dọc theo đường ranh giới.
    1. Hãy đo độ gắt của đường nối: hiệu tuyệt đối trung bình giữa hàng điểm ảnh 13 và hàng 14 trên các ảnh hoàn thiện, đối chiếu với cùng đại lượng đó trên ảnh kiểm tra thật.
    1. Thuật toán RePaint :cite:`Lugmayr.Danelljan.Romero.ea.2022` cho phép hai nửa bức ảnh trao đổi thông tin với nhau: sau mỗi bước lùi từ $t$ về $s$, nó nhiễu hóa kết quả ngược trở lên mức $t$ bằng bước thuận rồi lặp lại bước lùi đó $r$ lần ở mỗi mức nhiễu. Hãy lập trình RePaint với $r \in \{1, 5, 10\}$ trên lưới 50 mức nhiễu và đo lại độ gắt đường nối. Mỗi lần lặp cộng thêm chi phí bao nhiêu?
    1. Hãy rút năm phương án hoàn thiện cho cùng một ảnh kiểm tra ứng với từng giá trị $r$. Mức độ đa dạng giữa năm phương án thay đổi ra sao?
   :exlabel:`ex_samplers-repaint`

<!--en:ec7506f3-->
1. [code] **Chỉnh sửa hướng sang lớp khác.** Hãy dùng mô hình có điều kiện theo lớp của mục này và điều khiển quá trình sinh bằng `d2l.make_pred(d2l.cfg(ema, c, gamma), lin, 'velocity')`, trong đó `c` lưu một nhãn đích cho mỗi ảnh.
    1. Hãy làm nhiễu 100 ảnh kiểm tra thuộc lớp quần dài tới $t_0 \in \{0.3, 0.5, 0.7, 0.9\}$ rồi tích phân ngược về dữ liệu bằng 25 bước DDIM hướng sang nhãn lớp váy liền tại $\gamma = 1$ và $\gamma = 2$. Hãy báo cáo tỷ lệ ảnh đầu ra được `cnn` phân loại là váy liền cùng bình phương khoảng cách trung bình trên mỗi điểm ảnh so với đầu vào, giống như ở ô mã chỉnh sửa trong bài.
    1. Xuất phát từ nhiễu thuần túy, hãy lấy mẫu với nhãn quần dài và $\gamma = 1$ từ $t = 1$ xuống tới $t^*$, sau đó đổi sang nhãn váy liền với hai hệ số dẫn hướng của câu (a) đi tiếp về $t = 0$ (hàm `ddim_sample` nhận tham số `t_start` và `t_end`) cho $t^* \in \{0.3, 0.5, 0.7, 0.9\}$. Hãy vẽ đồ thị tỷ lệ ảnh được phân loại là váy liền theo $t^*$ đặt cạnh đường cong ở câu (a) theo $t_0$, rồi đối chiếu cả hai với thời điểm cam kết mode trong Bài tập :exref:`ex_gaussian-paths-commitment-time` của :numref:`sec_diffusion-integration` trên mô hình hỗn hợp.
    1. Hãy chứng minh rằng nếu mạng là chính xác tuyệt đối thì hai thí nghiệm tại cùng giá trị $\gamma$ và $t_0 = t^*$ phải sinh ra các đầu ra có cùng phân phối xác suất. Những điểm khác biệt nào giữa hai đường cong thực nghiệm vẫn còn tồn tại, và chúng bắt nguồn từ đâu?

    *Câu (a) phỏng theo Berkeley CS180/280A, [Project 5A](https://cal-cs180.github.io/fa25/hw/proj5/parta.html) (Fall 2025), Section 1.7.3.*
   :exlabel:`ex_samplers-class-edit`

<!--en:98daaf49-->
[Thảo luận](https://d2l.discourse.group/t/36890)

<!--en:98ceeff4-->
Bộ lấy mẫu khuếch tán nhanh, nghịch đảo và chỉnh sửa ảnh<br>**họ DDIM (η) · bộ giải ODE Heun và đa bước · bố trí lưới bước · nghịch đảo ODE và slerp · chỉnh sửa nhiễu hóa một phần · tô điền khuyết**

<!--en:83d68880-->
::: {.slide title="Vì sao một mạng đã huấn luyện hỗ trợ nhiều bộ lấy mẫu"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:ee74887b-->
- **Huấn luyện chỉ phụ thuộc vào phân phối biên đơn thời điểm $p_t(\mathbf{x}_t)$:** Hàm mất mát hồi quy không bao giờ phụ thuộc vào xác suất chuyển tiếp đồng thời $q(\mathbf{x}_s, \mathbf{x}_t \mid \mathbf{x}_0)$ giữa hai mức nhiễu $s < t$.

<!--en:4a488913-->
- **Họ quá trình ngược phi Markov (Song, Meng và Ermon, 2020):** Mọi phép chuyển tiếp từ $t \to s$ bảo toàn phân phối biên $\mathcal{N}(\alpha_s\mathbf{x}_0, \sigma_s^2\mathbf{I})$ đều tương thích với bộ dự đoán đã huấn luyện $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$.

<!--en:bd3829ad-->
- **Ba đòn bẩy để lấy mẫu nhanh:** Cường độ ngẫu nhiên $\eta$, bộ giải ODE bậc cao (Heun / đa bước) và cách bố trí lưới bước ($\bar\sigma_i$).

<!--en:927163f2-->
::: {.slide title="Họ DDIM: phân chia ngân sách phương sai nhiễu"}

<!--en:b72e0277-->
[Các bước ngược bảo toàn phân phối biên]{.kicker}

<!--en:b973674d-->
- **Bảo toàn phân phối biên với mọi $\tilde\sigma \in [0, \sigma_s]$:** Khi biết $\mathbf{x}_0$, hai thành phần nhiễu giữ lại và nhiễu mới trực giao có tổng phương sai $(\sigma_s^2 - \tilde\sigma^2) + \tilde\sigma^2 = \sigma_s^2$.

<!--en:d9e6501c-->
- **Tham số ngẫu nhiên DDIM $\eta \ge 0$:** Co giãn $\tilde\sigma$ theo độ lệch chuẩn hậu nghiệm chiều thuận thông qua tỷ số $\kappa = \bar\sigma_s/\bar\sigma_t < 1$.

<!--en:e231c8f4-->
::: {.slide title="So sánh DDIM (η = 0, 1) và chuỗi tổ tiên"}

<!--en:7b41db4e-->
[ODE tất định so với các chuỗi ngẫu nhiên]{.kicker}

<!--en:0891a3fa-->
Đặt $\eta = 0$, $\eta = 1$ hoặc dùng phương sai tổ tiên của Ho và cộng sự sẽ xác định ba quá trình ngược khác hẳn nhau từ chính cùng một cặp dự đoán $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ của mạng:

<!--en:23630098-->
- **$\eta = 0$ (DDIM tất định = ODE Euler):** $\tilde\sigma = 0$, nên $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$, hay $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}$ – đúng một bước Euler của $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$.

<!--en:90054787-->
- **$\eta = 1$ (DDIM phương sai hậu nghiệm):** $\tilde\sigma^2 = \sigma_s^2(1 - \kappa^2)$ là phương sai có điều kiện chính xác của $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ (chính xác tuyệt đối khi dữ liệu là một điểm duy nhất).

<!--en:e45ea57b-->
- **Chuỗi tổ tiên:** Dùng phương sai bước thuận lớn hơn $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$ (chính xác cho dữ liệu $\mathcal{N}(\mathbf{0}, \mathbf{I})$ trên đường đi VP).

<!--en:06b4d705-->
::: {.slide title="Sai số bước nhảy bậc nhất trên hỗn hợp 2D" layout="tight"}

<!--en:b3f03045-->
[Bộ dự đoán chính xác qua các ngân sách bước]{.kicker}

<!--en:3d5ba352-->
Chạy DDIM ($\eta = 0, 1$) và chuỗi tổ tiên cùng bộ dự đoán hỗn hợp chính xác `pred_exact` từ $20{,}000$ điểm khởi đầu qua $N \in \{5, 10, 20, 50, 200, 1000\}$ bước giúp cô lập thuần túy sai số rời rạc hóa:

<!--en:a7467eb7-->
- **Hội tụ bậc nhất cỡ $O(1/N)$:** Khoảng cách $L_2$ trung bình từ mẫu $\eta = 0$ tới quỹ đạo 1000 bước giảm một nửa mỗi khi $N$ tăng gấp đôi ($0.40$ ở $5$ bước, giảm $\to$ mức $0.21$ ở $10$ bước, rồi $\to$ mức $0.04$ ở $50$ bước).

<!--en:e13a16b0-->
- **Co hẹp mode có hệ thống khi bước thô:** Tại $N = 10$ bước, DDIM tất định ($\eta = 0$) làm co độ trải nội mode xuống **$0.38$** (so với $0.48$ của dữ liệu thật) vì việc giữ cố định $\hat{\boldsymbol\epsilon}$ suốt một bước nhảy dài bóc đi quá nhiều nhiễu.

<!--en:a93e9303-->
::: {.slide title="Sai số bước nhảy bậc nhất trên hỗn hợp 2D (tiếp)" layout="tight"}

<!--en:b3f03045-2-->
[Bộ dự đoán chính xác qua các ngân sách bước]{.kicker}

<!--en:f0d504a6-->
- **Vì sao $\eta = 1$ còn co hẹp mạnh hơn ($0.32$):** Thay nhiễu giữ lại $\hat{\boldsymbol\epsilon}$ có tương quan bằng nhiễu mới trực giao $\boldsymbol\xi$ làm mất số hạng tích chéo dương với $\hat{\mathbf{x}}_0$, trong khi chuỗi tổ tiên lại thổi phồng độ trải lên **$0.52$**.

<!--en:03f24b62-->
::: {.slide title="Tích phân bậc hai: dự đoán–hiệu chỉnh Heun"}

<!--en:b7783c2c-->
[Cắt giảm sai số rời rạc hóa từ O(h) xuống O(h²)]{.kicker}

<!--en:540d9aaa-->
- **Lấy trung bình hệ số góc hình thang:** Đi một bước thử Euler tới $\bar{\mathbf{x}}'$ rồi lấy trung bình hệ số góc đầu bước và cuối bước ($2$ NFE/bước), giảm sai số cục bộ từ $O(\Delta^2)$ xuống $O(\Delta^3)$.

<!--en:c81a22c5-->
- **Kiểm tra định lượng trên $\mathcal{N}(\mathbf{0}, \mathbf{I})$ ($\bar\sigma: 1 \to 0.5$):** Hệ số chính xác là $0.7906$; Euler cho $0.7500$ (sai số $-0.0406$), trong khi Heun cho $0.8000$ (sai số nhỏ hơn $4.3\times$, chỉ $+0.0094$).

<!--en:df160eb3-->
::: {.slide title="Bộ tích phân hàm mũ và bộ giải đa bước"}

<!--en:9d90d635-->
[Độ chính xác bậc hai chỉ với một lần đánh giá mỗi bước]{.kicker}

<!--en:f3b32664-->
- **Tọa độ bộ tích phân hàm mũ ($\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$):** Tích phân giải tích thành phần trôi tuyến tính, để lại phương trình $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ hoàn toàn do mạng nơ-ron điều khiển.

<!--en:fa9977c7-->
- **Adams–Bashforth bậc 2 (`multistep_sample` / DPM-Solver++):** Tái sử dụng hệ số góc đã lưu $\hat{\boldsymbol\epsilon}'$ từ bước trước $\Delta'$ để ngoại suy tuyến tính tới trung điểm với chi phí chỉ **1 NFE mỗi bước**.

<!--en:7d1a2af9-->
::: {.slide title="Bố trí lưới bước: lưới tuyến tính so với VP và EDM"}

<!--en:e636bdeb-->
[Bộ giải nên phân bổ ngân sách đánh giá vào đâu?]{.kicker}

<!--en:d014ea05-->
Karras và cộng sự (2022) tách rời **lưới bước lấy mẫu** $\{\bar\sigma_0, \ldots, \bar\sigma_N\}$ khỏi lịch huấn luyện, đề xuất **lưới EDM** đa thức chia đều theo $\bar\sigma^{1/\rho}$ ($\bar\sigma_{\max} = 80, \bar\sigma_{\min} = 0.002, \rho = 7$):

<!--en:221b167d-->
- **Đối lập trong phân bổ $\bar\sigma = \sigma/\alpha$:** Với ngân sách 10 bước, lưới VP và EDM tiêu tốn $4$ bước ở vùng nhiễu rất cao ($\bar\sigma > 4$, nơi ảnh gần như là nhiễu Gauss thuần túy và quỹ đạo gần thẳng), trong khi lưới tuyến tính nhảy $\infty \to 9 \to 4$ và đặt **$7$ trong $10$ bước vào dải hình thành cấu trúc trọng yếu $\bar\sigma \in [0.11, 4.0]$**.

<!--en:479480f9-->
::: {.slide title="Bộ lấy mẫu tất định so với ngẫu nhiên trên ảnh trang phục"}

<!--en:f61326be-->
[Đối chuẩn thực nghiệm qua các mức số bước]{.kicker}

<!--en:3a9c6776-->
Trên mạng U-Net Fashion-MNIST có điều kiện theo lớp đã huấn luyện, ta đánh giá FD 1000 mẫu qua ba lần rút nhiễu ghép cặp (trung bình $\pm$ nửa khoảng biến thiên; sàn ảnh thật so với ảnh thật khoảng $0.9$, nửa khoảng biến thiên $0.15$–$0.2$):

<!--en:de1648c2-->
- **DDIM tất định ($\eta = 0$) áp đảo ở mọi ngân sách $\le 200$ bước:** Đạt FD thấp hơn $\eta = 1$ từ một phần ba đến gần một nửa trên toàn dải $10$–$200$ bước, và ngay tại $50$ bước ($\approx 1.7$–$1.8$) đã tiệm cận bình nguyên $1{,}000$ bước ($\approx 1.3$).

<!--en:9ec3b90f-->
- **Vì sao chuỗi tổ tiên thất bại ở $\le 100$ bước:** Phương sai bước thuận $\sigma_t^2(1 - \kappa^2)$ bơm quá nhiều nhiễu cho ảnh trên lưới thô, khiến $\mathrm{FD} \approx 8$–$11$ tại $50$ bước (tệ hơn cả DDIM 10 bước ở mức khoảng $5.4$) và chỉ bắt kịp $\eta = 0$ ở $1{,}000$ bước.

<!--en:b62e53aa-->
::: {.slide title="Bậc của bộ giải so với lưới bước tại cùng số lần đánh giá"}

<!--en:46fccc65-->
[Đối chuẩn các bộ giải Euler, Heun và đa bước]{.kicker}

<!--en:6c65ad2f-->
So sánh Euler, Heun ($2$ NFE/bước) và đa bước Adams–Bashforth bậc 2 ($1$ NFE/bước) tại cùng **số lần đánh giá hàm mạng (NFE)** trên ba loại lưới cho thấy cách đặt lưới và bậc của bộ giải tương tác chặt chẽ với nhau:

<!--en:287de2eb-->
::: {.slide title="Hội tụ FD theo số lần đánh giá hàm mạng"}

<!--en:fbaeacd5-->
[Chạm tới bình nguyên tiệm cận của mô hình]{.kicker}

<!--en:cd0329d5-->
Vẽ FD theo tổng số lần đánh giá mạng trên trục log–log cho thấy tốc độ mỗi bộ giải chạm tới trần chất lượng tiệm cận của mô hình ($\mathrm{FD} \approx 1.15$–$1.30$):

<!--en:0e455f05-->
- **20 lần đánh giá là đủ với Heun bậc 2:** Trên lưới tuyến tính, Heun đạt $\mathrm{FD} \approx 1.2$–$1.3$ chỉ với $20$ lần đánh giá ($11$ bước) – ngang ngửa $1{,}000$ bước tổ tiên chỉ với **$1/50\text{th}$ chi phí tính toán**.

<!--en:0f6bc60d-->
- **50 lần đánh giá cho đa bước, 50 đến 100 cho Euler:** Bộ giải đa bước đạt $\approx 1.2$–$1.3$ ở mốc $50$ lần đánh giá trên lưới tuyến tính; tại đó Euler vẫn còn ở $\approx 1.4$–$1.5$.

<!--en:c9a3263b-->
- **Vì sao lưới EDM tụt lại ở $10$–$20$ NFE trên bài toán này:** Dành $40\%$ số bước cho miền $\bar\sigma > 4$ làm thiếu hụt bước ở dải trung gian nơi trang phục $28 \times 28$ thành hình.

<!--en:b6849935-->
::: {.slide title="Sai số quỹ đạo so với FD khi có dẫn hướng (γ = 1, 2)"}

<!--en:a684a361-->
[Đối chiếu các bộ giải với nghiệm tham chiếu 200-NFE]{.kicker}

<!--en:d5c4a253-->
Liệu FD thấp hơn có luôn đồng nghĩa với sai số tích phân ODE trên từng ảnh nhỏ hơn? Ta đo khoảng cách RMS trên mỗi điểm ảnh so với nghiệm tham chiếu Heun 200-NFE song song với FD tại $\gamma = 1$ (có điều kiện không dẫn hướng) và $\gamma = 2$ (CFG):

<!--en:f9e1a285-->
- **FD phân phối so với độ chính xác quỹ đạo theo từng điểm:** Tại $10$ NFE ($\gamma = 1$), Heun có sai số RMS từng điểm *lớn hơn* Euler ($0.12$–$0.13$ so với khoảng $0.1$) nhưng lại đạt **FD thấp bằng một nửa** (khoảng $1.6$ so với khoảng $3.2$): Euler làm nhòe ảnh về phía kỳ vọng, còn Heun vẽ trang phục sắc nét dù hơi vọt qua quỹ đạo chính xác.

<!--en:66920238-->
- **Khi bật dẫn hướng ($\gamma = 2$), bộ giải đa bước chiến thắng:** Phép ngoại suy $(1-\gamma)\mathbf{u}_\varnothing + \gamma\mathbf{u}_c$ làm phương trình ODE cứng hơn; bộ giải đa bước bậc 2 vừa đạt sai số quỹ đạo RMS thấp nhất vừa chạm bình nguyên FD của $\gamma = 2$ ở $50$ lần đánh giá.

<!--en:fead584f-->
::: {.slide title="Trực quan hóa nhiễu giả của bộ lấy mẫu từ cùng nhiễu khởi tạo"}

<!--en:36b77850-->
[Hội tụ tất định so với đốm hạt của chuỗi tổ tiên]{.kicker}

<!--en:6b03ffdb-->
Sinh tám trang phục từ đúng cùng nhiễu khởi tạo $\mathbf{z}$ và nhãn lớp trên bốn bộ lấy mẫu giúp nhìn thấy ngay bảng kết quả định lượng bằng mắt thường:

<!--en:4c0fab78-->
- **Hàng 1 (tổ tiên, 50 bước):** Phương sai bước thuận dư thừa để lại nhiễu hạt muối tiêu rõ rệt trên nền và bề mặt vải.

<!--en:07fdb450-->
- **Hàng 2 (DDIM, 10 bước):** Làm nhẵn mất họa tiết in nhỏ và biên cổ áo.

<!--en:83d39a60-->
- **Hàng 3 và 4 (DDIM 50 so với Heun 20 NFE):** Khớp nhau từng cột về tư thế, độ đổ bóng và chi tiết sắc nét – xác nhận cả hai cùng hội tụ về một ánh xạ ODE tất định duy nhất.

<!--en:56d0473d-->
::: {.slide title="Quy trình thực hành để chọn bộ lấy mẫu"}

<!--en:ddfced43-->
[Cách tinh chỉnh lấy mẫu cho một mô hình mới]{.kicker}

<!--en:1e410eda-->
Vì số bước tối ưu phụ thuộc vào độ phân giải ảnh, lịch huấn luyện và hệ số dẫn hướng $\gamma$, hãy áp dụng quy trình nhân đôi ghép cặp mỗi khi triển khai mô hình mới:

<!--en:88b1ce0e-->
1. **Cố định hạt giống nhiễu ghép cặp và thước đo đã hiệu chuẩn:** Rút một tensor nhiễu kiểm định cố định $\mathbf{Z}$ ($n \ge 1{,}000$) và đo FD đối chiếu với sàn tham chiếu ảnh thật so với ảnh thật ở cùng kích thước $n$.

<!--en:c9793c4d-->
2. **Bắt đầu bằng bộ giải tất định trên lưới huấn luyện gốc của mô hình:** Dùng Heun bậc 2 (cho $\gamma = 1$) hoặc đa bước bậc 2 / DPM-Solver++(2M) (cho sinh có dẫn hướng $\gamma > 1$) trên lưới của đường đi huấn luyện.

<!--en:d0b27102-->
3. **Nhân đôi NFE cho tới khi mức thay đổi FD nhỏ hơn độ lệch giữa các lần chạy:** Một khi việc nhân đôi số lần đánh giá ($10 \to 20 \to 50 \to 100$) làm FD dịch chuyển ít hơn khoảng biến thiên đa hạt giống, sai số rời rạc hóa của bộ giải đã không còn đáng kể – phần khoảng cách còn lại tới sàn ảnh thật là do dung lượng mô hình hoặc sai số huấn luyện.

<!--en:3b9842a6-->
::: {.slide title="Nghịch đảo ODE tất định: từ ảnh sang mã tiềm ẩn"}

<!--en:95218bad-->
[Chạy ODE dòng xác suất theo chiều thuận]{.kicker}

<!--en:2b3bfc29-->
Vì ODE dòng xác suất có tính tất định và khả nghịch, chạy các bước Euler đi lên từ $t = 0$ tới $1$ (`ddim_invert`) sẽ mã hóa bất kỳ ảnh thật $\mathbf{x}_0$ nào thành một mã nhiễu tiềm ẩn $\mathbf{z} = \mathbf{x}_1$:

<!--en:35d96e43-->
::: {.slide title="Phân tích sai số nghịch đảo khứ hồi và chuẩn của mã"}

<!--en:27f9d156-->
[Vì sao mã nghịch đảo hẹp hơn phân phối N(0, I)]{.kicker}

<!--en:b6a4250b-->
- **Lệch hệ số góc cục bộ:** Euler chiều thuận ($t \to t'$) tính $\hat{\boldsymbol\epsilon}$ ở đầu dưới $t$, trong khi Euler chiều ngược ($t' \to t$) tính $\hat{\boldsymbol\epsilon}$ ở đầu trên $t'$.

<!--en:b4cb1a1f-->
- **Sai số rời rạc hóa chứ không phải độ gồ ghề của trường:** Khi số bước tăng $10 \to 50 \to 200$, MSE khứ hồi giảm hơn $100\times$ ($\approx 0.035 \to \approx 0.003 \to 0.0002$) giống hệt nhau trên cả mạng U-Net lẫn bộ tiên tri 2D chính xác.

<!--en:54f5ad84-->
- **Co chuẩn mã (`std` $\approx 0.7$–$0.85 < 1$):** Euler chiều thuận khuếch đại thiếu phương sai trên các đường đi cong.

<!--en:05f31c43-->
::: {.slide title="Nội suy cầu (Slerp) trong không gian tiềm ẩn"}

<!--en:919a23ac-->
[Di chuyển liên tục giữa hai bức ảnh thật]{.kicker}

<!--en:c3acfe97-->
Vì sao ta không thể nội suy tuyến tính ($(1 - u)\mathbf{z}_0 + u\mathbf{z}_1$) giữa hai mã nhiễu nghịch đảo $\mathbf{z}_0, \mathbf{z}_1 \in \mathbb{R}^{784}$?

<!--en:50f414de-->
- **Nguy cơ sụp chuẩn trong không gian nhiều chiều:** Hai vector Gauss độc lập trong không gian $d = 784$ chiều gần như trực giao ($\omega \approx \pi/2$) với chuẩn $r \approx \sqrt{d}$. Trung điểm tuyến tính $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ chỉ có chuẩn $r / \sqrt{2} \approx 0.71\,r$ – rơi hẳn ra ngoài lớp vỏ cầu $\mathcal{N}(\mathbf{0}, \mathbf{I})$ nơi mạng khử nhiễu được huấn luyện.

<!--en:583f37ca-->
- **Nội suy tuyến tính mặt cầu (Slerp):** Quay dọc theo cung tròn lớn có bán kính không đổi $r$ nối $\mathbf{z}_0$ và $\mathbf{z}_1$ với góc $\cos\omega = \frac{\mathbf{z}_0^\top \mathbf{z}_1}{\|\mathbf{z}_0\|\|\mathbf{z}_1\|}$:
  $$\mathbf{z}_u = \frac{\sin\big((1 - u)\omega\big)\,\mathbf{z}_0 + \sin(u\omega)\,\mathbf{z}_1}{\sin\omega}, \qquad u \in [0, 1]$$

<!--en:a65a007d-->
::: {.slide title="Chỉnh sửa bằng nhiễu hóa một phần (SDEdit)" layout="tight"}

<!--en:817483fd-->
[Đánh đổi độ trung thành đầu vào lấy tính chân thực của mẫu]{.kicker}

<!--en:b5bc8d8d-->
Cho một phác thảo thô hoặc ảnh ghép mờ $\mathbf{y}$ của người dùng (ở đây là 10 bóng mờ trung bình lớp, $\mathrm{FD} \approx 87$), **SDEdit** (Meng và cộng sự, 2022) làm nhiễu $\mathbf{y}$ tới thời điểm trung gian $t_0 \in (0, 1]$ rồi tích phân ngược từ $t_0$ về $0$:

<!--en:cc6d139e-->
- **$t_0 = 0.3$ nhỏ (trung thành cao, chân thực kém):** Giữ MSE điểm ảnh so với đầu vào nhỏ ($\approx 0.02$), nhưng nhiễu quá yếu để xóa vết nhòe thiếu tự nhiên ($\mathrm{FD} \approx 30$).

<!--en:e0d7ade2-->
- **Điểm cân bằng $t_0 = 0.7$:** Nhiễu xóa sạch độ nhòe tần số cao trong khi $\alpha_{0.7} = 0.3$ giữ lại tư thế và phom dáng thô, tổng hợp nên kết cấu sắc nét ($\mathrm{FD} \approx 4$).

<!--en:6a14dc9b-->
- **Nhiễu toàn phần $t_0 = 1.0$:** Quên sạch $\mathbf{y}$ ($\mathrm{FD}$ dưới $2$).

<!--en:cf2dca5a-->
::: {.slide title="Chỉnh sửa bằng nhiễu hóa một phần (SDEdit) (tiếp)"}

<!--en:817483fd-2-->
[Đánh đổi độ trung thành đầu vào lấy tính chân thực của mẫu]{.kicker}

<!--en:7e58945b-->
Khi $t_0$ tăng, khoảng cách tới đầu vào $\mathbf{y}$ tăng dần trong khi FD giảm xuống:

<!--en:53c32f85-->
::: {.slide title="Tô điền khuyết thay thế không cần huấn luyện lại"}

<!--en:96b81cd3-->
[Điều kiện hóa trên quan sát điểm ảnh một phần]{.kicker}

<!--en:0a69ec22-->
Khi biết các điểm ảnh $\mathbf{y}$ trên mặt nạ nhị phân $\mathbf{m} \in \{0, 1\}^{28 \times 28}$ (ở đây là nửa trên của bức ảnh), **tô điền khuyết thay thế** (Song và cộng sự, 2021) chạy các bước DDIM tiêu chuẩn và ghi đè vùng mặt nạ ở mọi mức nhiễu $s$ bằng bản sao nhiễu hóa mới của $\mathbf{y}$:

<!--en:45c76bff-->
- **Không cần huấn luyện lại (0 bước huấn luyện phụ):** Các phương án hoàn thiện nửa dưới đa dạng tự động xuất hiện từ các mẫu nhiễu khởi tạo khác nhau.

<!--en:42d2eda1-->
- **Hạn chế ở đường giáp ranh:** Vì bước cập nhật vùng trống và thao tác ghi đè diễn ra tách rời, sự lệch tông kết cấu có thể lộ ra ở đường nối hàng 14 (được khắc phục bằng các bước lấy mẫu lặp tiến–lùi của RePaint; Lugmayr và cộng sự, 2022).

<!--en:567c26bf-->
::: {.slide title="Kiểm tra khái niệm: hình học DDIM, Heun và Slerp"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:6b539ce5-->
Hãy kiểm tra mức độ hiểu bài về các bộ giải khuếch tán nhanh và phép nghịch đảo tất định:

<!--en:8ef7ae23-->
1. **Tỷ phần thay mới nhiễu tại $\eta = 1$:** Trên lưới VP 10 bước, bước đầu tiên hạ từ $\bar\sigma_t = 152$ xuống $\bar\sigma_s = 59$. Vì $\mathrm{SNR} = 1/\bar\sigma^2$, bao nhiêu phần $f = 1 - \mathrm{SNR}_t/\mathrm{SNR}_s$ phương sai nhiễu tại mức $s$ được thay bằng nhiễu mới $\boldsymbol\xi$ khi $\eta = 1$?

<!--en:5ccbe724-->
2. **Vì sao lấy mẫu tổ tiên bị lốm đốm hạt ở 50 bước:** Vì sao chuỗi tổ tiên 50 bước tạo ảnh lợn cợn hạt ($\mathrm{FD} \approx 8$–$11$) trong khi DDIM 50 bước ($\eta = 0$) lại sắc nét ($\mathrm{FD} \approx 1.7$–$1.8$), dù cả hai ngang nhau ở $1{,}000$ bước?

<!--en:7b1b1db8-->
3. **Khi nào nghịch đảo khứ hồi DDIM chính xác tuyệt đối?** Với bộ tiên tri vận tốc chính xác, phân phối dữ liệu nào giúp `ddim_sample(ddim_invert(x0))` chính xác chỉ sau $1$ bước, và vì sao nội suy tuyến tính giữa hai mã $\mathbf{z}_0, \mathbf{z}_1$ lại thất bại?

<!--en:557b98b6-->
**Đáp án:**

<!--en:bf7b2738-->
1. $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s = (\bar\sigma_s / \bar\sigma_t)^2 = (59 / 152)^2 \approx 0.151$, nên $f = 1 - \kappa^2 \approx \mathbf{84.9\%}$ phương sai nhiễu được thay bằng nhiễu mới.

<!--en:e459bb30-->
2. Chuỗi tổ tiên bơm phương sai bước thuận $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$. Trên lưới 50 bước ở vùng nhiễu thấp, $\sigma_t^2/\sigma_s^2 \gg 1$ nên bơm lượng nhiễu quá lớn khi hình dáng trang phục gần như đã cố định; ở $1{,}000$ bước thì $\sigma_t^2/\sigma_s^2 \approx 1$.

<!--en:b916dd2e-->
3. Nghịch đảo chính xác sau 1 bước khi $\hat{\boldsymbol\epsilon}$ hằng dọc mọi quỹ đạo (dữ liệu chỉ gồm một điểm duy nhất). Với hai mã trực giao cùng chuẩn $r$, trung điểm tuyến tính $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ bị co chuẩn xuống còn $r/\sqrt{2} \approx 0.71r$, rơi ra ngoài lớp vỏ cầu Gauss đơn vị.

<!--en:077f6107-->
::: {.slide title="Tóm tắt: bộ lấy mẫu nhanh, nghịch đảo và chỉnh sửa ảnh"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:2749fff8-->
| Phương pháp / công cụ | Quy tắc cập nhật trong $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha, \sigma/\alpha)$ | Bậc và chi phí mỗi bước | Kết quả thực nghiệm và vai trò chính |

<!--en:3b9db009-->
| **DDIM ($\eta = 0$)** | $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}_t$ | Bậc 1 ($O(h)$), 1 NFE | Euler chính xác trên ODE dòng; cần $50$–$100$ NFE để chạm bình nguyên |

<!--en:b2f79ceb-->
| **DDIM ngẫu nhiên ($\eta > 0$)** | $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\hat{\boldsymbol\epsilon} + \tilde\sigma\boldsymbol\xi$ | SDE bậc 1, 1 NFE | $\eta = 1$ dùng phương sai hậu nghiệm; kém hơn $\eta = 0$ ở $\le 200$ bước |

<!--en:dd654f99-->
| **Phương pháp Heun** | Trung bình hệ số góc đầu bước Euler và điểm thử | Bậc 2 ($O(h^2)$), 2 NFE | Chạm bình nguyên FD tiệm cận chỉ sau **$20$ NFE** trên lưới tuyến tính |

<!--en:ab614edd-->
| **Đa bước (AB2 / DPM++)** | $\bar{\mathbf{x}}_t + \Delta\big(\hat{\boldsymbol\epsilon}_t + \frac{\Delta}{2\Delta'}(\hat{\boldsymbol\epsilon}_t - \hat{\boldsymbol\epsilon}')\big)$ | Bậc 2 ($O(h^2)$), 1 NFE | Tái sử dụng hệ số góc bước trước; bộ giải tốt nhất dưới CFG ($\gamma = 2$) |

<!--en:8689de0c-->
| **Nghịch đảo DDIM và Slerp** | Euler chiều thuận $t: 0 \to 1$; cung tròn lớn | Sai số khứ hồi cỡ $O(h)$ | Mã hóa ảnh thật sang mã nhiễu $\mathbf{z}$ đồng thời bảo toàn $\|\mathbf{z}\|$ |

<!--en:4258547b-->
| **SDEdit và tô điền khuyết** | Xuất phát tại $t_0 \in (0, 1)$ hoặc ghi đè mặt nạ $\mathbf{m}$ | Không cần huấn luyện lại | $t_0$ đánh đổi độ trung thành với độ chân thực; ghi đè mặt nạ điền vùng khuyết |
