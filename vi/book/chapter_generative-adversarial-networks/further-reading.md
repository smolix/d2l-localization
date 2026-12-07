<!--en:7902ddfd-->
# Đọc thêm

<!--en:34c6c7c0-->
Mục này kết nối các khái niệm cốt lõi của chương (ước lượng tỷ số mật độ, công thức phân kỳ, hàm mục tiêu tương đối tính, lượng phạt gradient và hậu huấn luyện đối kháng) với các công trình nghiên cứu rộng hơn cùng các kho mã nguồn mở.

<!--en:2683e95e-->
## Tài liệu khởi đầu và mã nguồn gợi ý

<!--en:e2cac79e-->
1. **Hội tụ cục bộ và lượng phạt gradient:** :citet:`Mescheder.Geiger.Nowozin.2018` chứng minh định lý hội tụ cục bộ được trích dẫn trong :numref:`sec_gan_convergence`, chỉ ra rằng các lượng phạt gradient tâm không ($R_1$ và $R_2$) làm ổn định cập nhật gradient luân phiên gần điểm cân bằng, nơi cắt xén trọng số và lượng phạt tâm một (WGAN-GP) thất bại. Kho mã [GAN stability repository](https://github.com/LMescheder/GAN_stability) của nhóm tác giả có sẵn bản lập trình Dirac-GAN cùng các bộ điều chuẩn $R_1$/$R_2$.

<!--en:16e9e296-->
2. **Mô hình cơ sở GAN hiện đại hóa (R3GAN):** :citet:`Huang.Gokaslan.Kuleshov.ea.2024` kết hợp hàm mất mát ghép cặp tương đối tính với lượng phạt $R_1 + R_2$ và các khối tích chập hiện đại, cho thấy một hàm mục tiêu được điều chuẩn tốt giúp loại bỏ nhiều cơ chế ổn định kiến trúc tình thế của các thế hệ GAN trước ([official R3GAN repository](https://github.com/brownvc/R3GAN)).

<!--en:971361fe-->
3. **Thước đo đánh giá (precision, recall, FID, KID):** :citet:`Kynkaanniemi.Karras.Laine.ea.2019` giới thiệu hai thước đo precision và recall dựa trên $k$-NN trong :numref:`subsec_gan_precision_recall`, tách bạch độ trung thực của mẫu với độ phủ mode. Kho mã [StyleGAN3 repository](https://github.com/NVlabs/stylegan3) :cite:`Karras.Aittala.Laine.ea.2021` cung cấp bản lập trình tham chiếu quy mô đầy đủ cho FID, KID, precision và recall.

<!--en:fda0b759-->
4. **Chưng cất khuếch tán đối kháng:** DMD2 :cite:`Yin.Gharbi.Park.ea.2024` kết hợp chưng cất điểm khớp phân phối với bộ phân biệt huấn luyện trên ảnh thật, giúp bộ sinh học trò một bước vượt qua cả mô hình khuếch tán thầy nhiều bước.

<!--en:e9b7586f-->
5. **Trực quan hóa tương tác và tổng quan lịch sử:** Tài liệu [NIPS 2016 tutorial](https://arxiv.org/abs/1701.00160) :cite:`Goodfellow.2016` và danh sách [ganhacks checklist](https://github.com/soumith/ganhacks) tổng hợp những kinh nghiệm huấn luyện GAN thời kỳ đầu, trong khi [GAN Lab](https://poloclub.github.io/ganlab/) :cite:`Kahng.Thorat.Chau.ea.2018` trực quan hóa động lực 2D của bộ sinh và bộ phân biệt ngay trên trình duyệt. Trong một nghiên cứu so sánh quy mô lớn, :citet:`Lucic.Kurach.Michalski.ea.2018` cho thấy nhiều hàm mục tiêu đối kháng (:numref:`sec_gan_objectives`) đạt mức FID tương đương nhau khi được cấp cùng ngân sách tinh chỉnh siêu tham số.

<!--en:9a32726f-->
## Hàm mục tiêu và động lực minimax

<!--en:0ad069d1-->
- **Sơ đồ mã hóa nhãn của GAN bình phương tối thiểu (LSGAN):** :numref:`sec_gan_objectives` đã chỉ ra rằng bộ phân biệt bình phương tối thiểu nhãn 0–1 ước lượng $\tfrac14 \chi^2(p \,\|\, m)$. :citet:`Mao.Li.Xie.ea.2017` phân tích các nhãn mục tiêu tổng quát $b$ (thật), $a$ (giả) và $c$ (mục tiêu của bộ sinh), chứng minh rằng tại bộ phê bình tối ưu, hàm mục tiêu của bộ sinh rút gọn thành $\tfrac14 (a + b - 2c)^2 + \tfrac14 (b - a)^2 \chi^2(p \,\|\, m)$ – tức một bội dương của cùng phân kỳ $\chi^2$ với mọi $b \neq a$.

<!--en:66c091ce-->
- **Hàm kích hoạt đầu ra cho $f$-GAN:** Để bảo đảm đầu ra $t$ của bộ phê bình nằm trong miền mà liên hợp lồi $f^*(t)$ hữu hạn (:numref:`sec_gan_objectives`), :citet:`Nowozin.Cseke.Tomioka.2016` áp dụng các hàm kích hoạt đầu ra $t(v)$ phù hợp từng miền lên đầu ra mạng thô $v$: hàm đồng nhất cho KL thuận, $-e^{-v}$ cho KL nghịch ($t < 0$) và $\log 2 - \mathrm{softplus}(-v)$ cho Jensen–Shannon ($t < \log 2$).

<!--en:5d940e57-->
- **Phân kỳ tương đối tính tổng quát:** :citet:`Jolicoeur-Martineau.2020` chứng minh rằng giá trị tối ưu đã hiệu chuẩn của hàm mục tiêu ghép cặp tương đối tính (:numref:`sec_gan_relativistic`) xác định một phân kỳ hợp lệ đối với mọi hàm thưởng lõm $\ell$ thỏa mãn $\ell(0) = 0$, $\ell'(0) \neq 0$ và $\sup_{t > 0} \ell(t) > 0$.

<!--en:83ff3113-->
- **Thuật toán tối ưu cho bài toán minimax song tuyến tính:** Trên bài toán song tuyến tính $\min_\theta \max_\psi \theta\psi$, hạ gradient đồng thời với cỡ bước $h$ khuếch đại khoảng cách tới gốc tọa độ lên $\sqrt{1 + h^2}$ sau mỗi bước. Phương pháp *extragradient* :cite:`Korpelevich.1976` tính gradient tại một điểm thử nhìn trước, giúp co khoảng cách theo hệ số $\sqrt{1 - h^2 + h^4} < 1$ với $0 < h < 1$. *Hạ gradient lạc quan* :cite:`Daskalakis.Ilyas.Syrgkanis.ea.2018` xấp xỉ bước nhìn trước bằng gradient của bước liền trước, còn quán tính âm :cite:`Gidel.Askari-Hemmat.Pezeshki.ea.2019` làm ổn định cập nhật luân phiên. Trong khi các phương pháp trên sửa đổi bộ tối ưu, các mô hình GAN sinh ảnh quy mô lớn lại sửa đổi trực tiếp hàm mục tiêu thông qua lượng phạt gradient $R_1$/$R_2$ (:numref:`sec_gan_convergence`).

<!--en:6dbea5a1-->
## Độ sai khác cố định so với độ sai khác học được

<!--en:cef17807-->
Liệu có thể huấn luyện trực tiếp bộ sinh theo một khoảng cách hai mẫu cố định mà không cần bộ phê bình hay không? Mạng khớp mômen sinh (Generative Moment Matching Networks) :cite:`Li.Swersky.Zemel.2015` cực tiểu hóa MMD với hàm hạt nhân cố định (:numref:`sec_gan_objectives`), ước lượng hợp lý cực đại ẩn (IMLE) :cite:`Li.Malik.2018` ghép mỗi mẫu thật với mẫu sinh gần nhất để ngăn bỏ sót mode, còn các bộ sinh Sliced Wasserstein :cite:`Deshpande.Zhang.Schwing.2018` lấy trung bình khoảng cách vận chuyển tối ưu 1D trên các phép chiếu ngẫu nhiên. Tuy nhiên, trên ảnh tự nhiên, các hàm hạt nhân cố định trên không gian điểm ảnh và các phép chiếu ngẫu nhiên khó nắm bắt sự khác biệt về mặt thị giác, từ đó thúc đẩy hướng học hàm hạt nhân đối kháng trong MMD-GAN :cite:`Li.Chang.Cheng.ea.2017,Binkowski.Sutherland.Arbel.ea.2018`.

<!--en:acd8039a-->
## Kiến trúc, không gian đặc trưng và hiệu quả dữ liệu

<!--en:cff84a2d-->
- **Tiến hóa kiến trúc (2015–2021):** Giữa DCGAN :cite:`Radford.Metz.Chintala.2015` và R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`, hàng loạt cải tiến kiến trúc đã giải quyết bài toán ổn định huấn luyện và tổng hợp độ phân giải cao: tăng trưởng lũy tiến :cite:`Karras.Aila.Laine.ea.2017`, chuẩn hóa phổ và tự chú ý trong SAGAN cùng BigGAN :cite:`Miyato.Kataoka.Koyama.ea.2018,Zhang.Goodfellow.Metaxas.ea.2019,Brock.Donahue.Simonyan.2019`, cũng như mạng ánh xạ tiềm ẩn, điều biến/giải điều biến phong cách và lấy mẫu lại khử răng cưa của StyleGAN :cite:`Karras.Laine.Aila.2019,Karras.Laine.Aittala.ea.2020,Karras.Aittala.Laine.ea.2021`.

<!--en:65c9d879-->
- **Không gian đặc trưng và cạm bẫy thước đo:** :citet:`Kynkaanniemi.Karras.Aittala.ea.2023` chỉ ra rằng đặc trưng Inception-v3 chịu chi phối mạnh bởi ranh giới phân lớp của ImageNet, trong khi đặc trưng tự giám sát DINOv2 phù hợp hơn với đánh giá thị giác của con người :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Karras.Aittala.Kynkaanniemi.ea.2024`. Ngoài ra, đổi cỡ ảnh bị răng cưa có thể làm sai lệch FID :cite:`Parmar.Zhang.Zhu.2022`, và độ chệch mẫu hữu hạn của FID giảm theo $O(1/n)$ với hệ số góc phụ thuộc từng mô hình :cite:`Chong.Forsyth.2020`.

<!--en:4d1bda5c-->
- **Đặc trưng tiền huấn luyện trong bộ phê bình:** Projected GAN :cite:`Sauer.Chitta.Muller.ea.2021` và StyleGAN-T :cite:`Sauer.Karras.Laine.ea.2023` đặt các đầu phân biệt gọn nhẹ lên trên các mạng khung thị giác tiền huấn luyện đóng băng để tăng tốc hội tụ; khi làm vậy, khâu đánh giá luôn phải dùng một bộ trích xuất đặc trưng độc lập.

<!--en:caecb887-->
- **Khấu hao chi phí phạt gradient:** Vì $R_1$ và $R_2$ đòi hỏi lan truyền ngược bậc hai qua bộ phê bình, StyleGAN2 chỉ tính lượng phạt mỗi 16 minibatch một lần (*điều chuẩn lười*, :citet:`Karras.Laine.Aittala.ea.2020`), còn hậu huấn luyện các mô hình khuếch tán video cỡ lớn xấp xỉ $R_1$ bằng sai phân hữu hạn dưới nhiễu loạn đầu vào Gauss nhỏ :cite:`Lin.Xia.Ren.ea.2025`.

<!--en:42142a37-->
- **Tăng cường dữ liệu không rò rỉ:** Trên các tập dữ liệu nhỏ, bộ phê bình nhanh chóng học thuộc lòng ảnh huấn luyện (:numref:`sec_dcgan`). Tăng cường bộ phân biệt thích ứng (ADA) :cite:`Karras.Aittala.Hellsten.ea.2020` và DiffAugment :cite:`Zhao.Liu.Lin.ea.2020` áp dụng các phép biến đổi khả nghịch, *không rò rỉ* lên cả ảnh thật lẫn ảnh sinh bên trong đường truyền gradient, ngăn quá khớp bộ phê bình mà không làm sai lệch phân phối đích.

<!--en:84f41cf8-->
## Điều kiện hóa, dịch ảnh và các hệ thống lai hiện đại

<!--en:2a5e6f9e-->
- **Các tầng điều biến đặc trưng:** Phép điều biến affine theo kênh $a(c) \odot h + b(c)$ trong :numref:`sec_gan_conditional` xuất hiện dưới dạng chuẩn hóa theo batch có điều kiện :cite:`De-Vries.Strub.Mary.ea.2017`, FiLM :cite:`Perez.Strub.De-Vries.ea.2018`, chuẩn hóa thực thể thích ứng (AdaIN) cho chuyển đổi phong cách :cite:`Huang.Belongie.2017` và SPADE biến thiên theo không gian cho tổng hợp ảnh ngữ nghĩa :cite:`Park.Liu.Wang.ea.2019`.

<!--en:d13d9eec-->
- **Dịch ảnh sang ảnh có cặp và không cặp:** Pix2pix :cite:`Isola.Zhu.Zhou.ea.2017` kết hợp bộ sinh U-Net với bộ phân biệt cấp độ mảnh (PatchGAN) để làm sắc nét ảnh tái tạo $L_1$. CycleGAN :cite:`Zhu.Park.Isola.ea.2017` mở rộng bài toán dịch ảnh sang các miền không có cặp bằng ràng buộc nhất quán chu trình ($F(G(x)) \approx x$), dù các ánh xạ nhất quán chu trình có thể giấu thông tin nguồn dưới dạng nhiễu giấu tin tần số cao khi hai miền chênh lệch entropy :cite:`Chu.Zhmoginov.Sandler.2017`.

<!--en:900beb96-->
- **Bộ tách token, chưng cất ít bước và bộ tổng hợp tiếng nói:** Trong các bộ tách token thị giác (VQGAN, ViTok), mất mát đối kháng ở bộ giải mã đánh đổi PSNR từng điểm ảnh để lấy chất lượng tái tạo cảm nhận thị giác :cite:`Esser.Rombach.Ommer.2021,Hansen-Estruch.Yan.Chung.ea.2025,Hansen-Estruch.Chen.Ramanujan.ea.2026`. Trong chưng cất khuếch tán, LADD :cite:`Sauer.Boesel.Dockhorn.ea.2024` (dùng trong FLUX.1-schnell, :citet:`BlackForestLabs.2024`) và SDXL-Lightning :cite:`Lin.Wang.Yang.2024` đặt bộ phân biệt trực tiếp trên không gian tiềm ẩn hoặc không gian mảnh, trong khi MeanFlow :cite:`Geng.Deng.Bai.ea.2025` và các mô hình nhất quán thời gian liên tục :cite:`Lu.Song.2025` khảo sát các hàm mục tiêu hồi quy ít bước không cần bộ phê bình. Trong tổng hợp tiếng nói, RAF :cite:`Lee.Choi.2026` nâng cấp BigVGAN :cite:`Lee.Ping.Ginsburg.ea.2023` bằng hàm mục tiêu ghép cặp tương đối tính của :numref:`sec_gan_relativistic`.

<!--en:d598dcf4-->
- **Mô hình hợp lý trong vai trò bộ phê bình ẩn (DDO):** Tối ưu phân biệt trực tiếp (Direct Discriminative Optimization) :cite:`Zheng.Chen.Chen.ea.2025` tinh chỉnh một mô hình hợp lý hoặc mô hình khuếch tán $q_\theta$ đối chiếu với bản sao tham chiếu đóng băng $q_{\textrm{ref}}$ bằng cách tham số hóa ngay bộ phê bình thành log tỷ số hợp lý $D_\theta(x) = \beta \log(q_\theta(x) / q_{\textrm{ref}}(x))$, loại bỏ nhu cầu dùng mạng phân biệt riêng (Bài tập :exref:`ex_adversarial-losses-ddo-plays-log-loss`).

<!--en:78ea4de4-->
[Thảo luận](https://d2l.discourse.group/t/36874)
