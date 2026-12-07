<!--en:459023a5-->
# Hàm mất mát đối kháng ngoài phạm vi GAN

<!--en:406dbd51-->
Khi dự đoán một đại lượng vô hướng đơn lẻ như giá nhà, cực tiểu hóa sai số bình phương trung bình (hàm mất mát $L_2$) là cách làm tiêu chuẩn. Tuy nhiên, trên các bài toán sinh ảnh có điều kiện – chẳng hạn siêu phân giải (ánh xạ ảnh thu nhỏ độ phân giải thấp $c$ sang ảnh độ phân giải cao $x$) hoặc chuyển đổi phác thảo sang ảnh chụp (pix2pix, :citet:`Isola.Zhu.Zhou.ea.2017`) – các hàm mất mát hồi quy $L_2$ và $L_1$ theo từng điểm ảnh lại tạo ra đầu ra nhòe mờ. Rất nhiều kết cấu tần số cao khác nhau cùng tương thích với một đầu vào độ phân giải thấp, nên việc cực tiểu hóa sai số bình phương theo từng điểm ảnh buộc mạng phải xuất ra trung bình có điều kiện của chúng là $\mathbb{E}[x \mid c]$ – một bức ảnh nhòe không thuộc về bất kỳ phương án sắc nét hợp lý nào. Kết hợp hàm mất mát hồi quy với một bộ phân biệt $D(x, c)$ chuyên chấm điểm xem đầu ra có phải là bức ảnh chân thực ứng với điều kiện $c$ hay không sẽ khôi phục lại các chi tiết tần số cao sắc nét.

<!--en:dcf38e64-->
Cơ chế này giải thích vì sao các hàm mất mát đối kháng vẫn được sử dụng rộng rãi ngay cả khi các mô hình khuếch tán và khớp dòng (:numref:`chap_diffusion`) đã thay thế GAN độc lập trong bài toán tổng hợp ảnh tổng quát. Một bộ phân biệt học từ dữ liệu vẫn đóng vai trò huấn luyện các bộ sinh một bước được chưng cất từ mô hình khuếch tán nhiều bước, các bộ tự mã hóa ảnh (bộ tách token) làm nền cho khuếch tán tiềm ẩn và các bộ tổng hợp tiếng nói nơ-ron tái tạo dạng sóng tiếng nói từ ảnh phổ. Dưới đây, ta phân tích hiệu ứng lấy trung bình có điều kiện trên một bài toán hồi quy hai mode tối giản, chỉ ra vì sao chưng cất một bước từ mô hình thầy khử nhiễu ở mức nhiễu cao lại co sập về kỳ vọng có điều kiện nếu thiếu bộ phân biệt, đồng thời tổng kết những vị trí mà hàm mất mát đối kháng đang đảm nhận trong các dây chuyền sinh hiện đại.

<!--en:0682ddb2-->
## Kỳ vọng có điều kiện và mục tiêu đa mode

<!--en:b39714c3-->
### Phân rã trực giao quanh kỳ vọng có điều kiện

<!--en:2feda223-->
Gọi $g(c)$ là bộ dự đoán tất định cho $x$ khi biết điều kiện $c$, và đặt $\mu(c) = \mathbb{E}[x \mid c]$ là kỳ vọng có điều kiện. Cộng và trừ $\mu(c)$ bên trong $\mathbb{E}[\|x - g(c)\|^2]$ sẽ triệt tiêu số hạng tích chéo $2\,\mathbb{E}[\langle x - \mu(c), \mu(c) - g(c) \rangle] = 0$ (nhờ lấy kỳ vọng lặp theo điều kiện $c$), để lại phép phân rã trực giao:

<!--en:f8046c22-->
Số hạng thứ nhất là phương sai có điều kiện bất khả quy $\operatorname{Var}(x \mid c)$, còn số hạng thứ hai là bình phương khoảng cách giữa $g(c)$ và $\mu(c)$. Do đó, sai số bình phương đạt cực tiểu duy nhất tại kỳ vọng có điều kiện $g^\star(c) = \mu(c)$. Khi $p(x \mid c)$ đơn mode và tập trung hẹp, $\mu(c)$ là mục tiêu đại diện tốt; nhưng khi $p(x \mid c)$ đa mode, $\mu(c)$ lại rơi vào vùng mật độ thấp nằm giữa các mode. Thay hàm mất mát $L_2$ bằng $L_1$, $\mathbb{E}[|x - g(c)|]$, chỉ đơn thuần thay kỳ vọng có điều kiện bằng trung vị có điều kiện theo từng tọa độ (Bài tập :exref:`ex_adversarial-losses-mean-and-median`) – điểm này cũng nằm ngoài miền giá trị của một phân phối hai mode đối xứng.

<!--en:edaf0e92-->
### Bài toán chuẩn hai dải dữ liệu

<!--en:2ee4f377-->
Xét một phân phối có điều kiện một chiều với $c \sim \textrm{Uniform}[-1, 1]$ và hai dải dữ liệu song song ngăn cách nhau bởi một hành lang trống:

<!--en:e642bce1-->
Kỳ vọng có điều kiện $\mu(c) = c$ chạy dọc theo chính giữa hành lang trống ngăn cách hai dải $x = c \pm 1$, đạt $\mathbb{E}[(x - \mu(c))^2] = 1 + 0.05^2 = 1.0025$. Ngược lại, một bộ dự đoán cam kết chọn hẳn dải trên $g(c) = c + 1$ lại chịu sai số bình phương $\tfrac12(0) + \tfrac12(2^2) + 0.05^2 = 2.0025$ – lớn gấp đôi. Như vậy, sai số bình phương trừng phạt chính hành động cam kết đi vào một mode dữ liệu hợp lệ.

<!--en:0c1f6341-->
Trái lại, bộ phân biệt có điều kiện $D(x, c)$ ước lượng tỷ số mật độ log (:numref:`sec_gan_conditional`):

<!--en:9f2cb398-->
Trong hành lang trống nơi $p(x, c) \approx 0$, giá trị $D^\star(x, c)$ âm rất mạnh, nên việc cực tiểu hóa hàm mất mát đối kháng không bão hòa $-\log \sigma(D(\hat x, c))$ buộc bộ dự đoán $\hat x = g(c)$ phải nhảy lên một trong hai dải dữ liệu có mật độ cao.

<!--en:4b6ff38c-->
Ta kiểm chứng điều này bằng cách huấn luyện hai mạng MLP $\tanh$ có 2 tầng ẩn giống hệt nhau (`g_mse` và `g_adv`) từ cùng bộ trọng số khởi tạo: `g_mse` cực tiểu hóa sai số bình phương, còn `g_adv` huấn luyện đối kháng với một bộ phân biệt leaky-ReLU $D(x, c)$ thông qua `d2l.gan_loss_D` và `d2l.gan_loss_G` (:numref:`sec_gan_convergence`).

<!--en:72917b8c-->
Mô hình học trò thứ nhất cực tiểu hóa sai số bình phương bằng Adam với tốc độ học suy giảm theo hàm cosin từ 0.01 về không qua 2000 bước. Chẳng cần chạy thí nghiệm cũng biết trước điểm dừng của nó: theo :eqref:`eq_beyond_condmean`, nó phải bám dọc đường thẳng $x = c$, cách mỗi dải đúng một đơn vị. Mô hình này đóng vai trò đối chứng cho mô hình học trò thứ hai.

<!--en:d37088af-->
Mô hình học trò thứ hai tham gia trò chơi mất mát log với hai hàm `d2l.gan_loss_D` và `d2l.gan_loss_G` của :numref:`sec_gan_convergence`. Ở mỗi bước, bộ phê bình thực hiện một bước hồi quy logistic phân biệt cặp thật $(x, c)$ với cặp dự đoán $(\hat x, c)$, sau đó mô hình học trò thực hiện một bước giảm $-\log \sigma\big(D(\hat x, c)\big)$ trước bộ phê bình vừa cập nhật. Dự đoán được đưa vào trò chơi kèm nhiễu quan sát của dữ liệu, $\hat x = g(c) + 0.05\,\xi'$ với nhiễu mới $\xi' \sim \mathcal{N}(0, 1)$, để hai phân phối chỉ khác nhau ở vị trí đặt khối lượng xác suất chứ không khác nhau về độ trơn. Trò chơi hai người hội tụ chậm hơn hồi quy trực tiếp nên mô hình học trò này được cấp 8000 bước; mô hình sai số bình phương đã chạm nghiệm tối ưu ngay sau mốc 2000, và chạy thêm cũng không dịch chuyển nữa.

<!--en:9e6ab311-->
Ba con số tóm tắt hành vi của mỗi mô hình học trò trên lưới gồm 201 đầu vào: khoảng cách trung bình từ đường cong của nó tới dải gần hơn, khoảng cách trung bình tới kỳ vọng có điều kiện $x = c$ và tỷ lệ đầu vào mà tại đó đường cong nằm cách cả hai dải quá 0.25.

<!--en:b4bb506a-->
Vẽ cả hai đường cong học được trong `curves` chồng lên mẫu huấn luyện `(c_data, x_data)` cùng đường nét đứt biểu diễn kỳ vọng có điều kiện $x = c$ làm lộ rõ ngay sự khác biệt giữa huấn luyện hồi quy và huấn luyện đối kháng:

<!--en:c38bd3ff-->
Đúng như dự đoán, mô hình sai số bình phương `g_mse` bám sát kỳ vọng có điều kiện $\mu(c) = c$ dọc giữa hành lang trống (cách mỗi dải khoảng một đơn vị, với $100\%$ dự đoán nằm ngoài hai dải). Ngược lại, mô hình đối kháng `g_adv` cam kết bám vào các dải dữ liệu hợp lệ (trung bình chỉ cách dải gần nhất vài phần trăm đơn vị, với tối đa $2\%$ số điểm băng ngang hành lang khi chuyển nhánh).

<!--en:331c5c23-->
Hãy lưu ý sự đánh đổi nền tảng giữa tri giác và độ méo :cite:`Blau.Michaeli.2017`: ngay cả một bộ lấy mẫu ngẫu nhiên lý tưởng $\hat x \sim p(x \mid c)$ cũng chịu kỳ vọng sai số bình phương bằng $2\,\operatorname{Var}(x \mid c)$ – cao gấp đôi MSE (hay thấp hơn $3\text{ dB}$ theo chỉ số PSNR) so với kỳ vọng có điều kiện nhòe mờ $\mu(c)$ (Bài tập :exref:`ex_adversarial-losses-perfect-sampler`). Hơn nữa, vì một hàm tất định $g(c)$ chỉ xuất được duy nhất một giá trị cho mỗi đầu vào $c$, muốn bao phủ đồng thời *cả hai* dải dữ liệu thì bắt buộc phải truyền thêm biến tiềm ẩn ngẫu nhiên $z$ đi kèm với $c$: $\hat x = g(c, z)$ (Bài tập :exref:`ex_adversarial-losses-latent-bit`).

<!--en:e69310a1-->
## Bộ phân biệt trong chưng cất khuếch tán

<!--en:938213a4-->
### Bộ khử nhiễu dưới góc nhìn kỳ vọng có điều kiện

<!--en:7d7322b2-->
Các mô hình khuếch tán và khớp dòng (:numref:`chap_diffusion`) huấn luyện mạng khử nhiễu bằng sai số bình phương để dự đoán dữ liệu sạch $x_0$ từ đầu vào nhiễu $x_\tau = x_0 + \tau\xi$ ($\xi \sim \mathcal{N}(0, I)$). Theo :eqref:`eq_beyond_condmean`, bộ khử nhiễu tối ưu tính kỳ vọng có điều kiện hậu nghiệm $\mathbb{E}[x_0 \mid x_\tau]$ (:numref:`sec_diffusion-denoising`). Ở các mức nhiễu lớn $\tau$, có rất nhiều bức ảnh sạch cùng tương thích với $x_\tau$ nên $\mathbb{E}[x_0 \mid x_\tau]$ là một bức ảnh trung bình nhòe mờ; các bộ lấy mẫu nhiều bước tránh trả về ảnh nhòe này bằng cách đi từng bước nhỏ từ nhiễu cao hạ dần về $\tau \to 0$.

<!--en:0b297d0a-->
Khi *chưng cất* một mô hình thầy khuếch tán nhiều bước thành bộ sinh học trò một bước tốc độ cao (:numref:`sec_diffusion-few-step`), một hướng tiếp cận phổ biến là cộng nhiễu $\tau\xi$ vào đầu ra $\hat x$ của học trò rồi hồi quy $\hat x$ hướng về ước lượng khử nhiễu của mô hình thầy đóng băng $\mathbb{E}[x_0 \mid \hat x + \tau\xi]$. Thế nhưng ở mức nhiễu cao $\tau$, bản thân mục tiêu khử nhiễu của mô hình thầy lại chính là một kỳ vọng có điều kiện – nó sẽ kéo bộ sinh học trò một bước trôi tuột về bức ảnh trung bình nhòe mờ trừ phi có thêm một bộ phê bình đối kháng đi kèm.

<!--en:e4f571a9-->
### Chưng cất dạng đóng trên bài toán chuẩn hai dải

<!--en:99930088-->
Trên bài toán hai dải :eqref:`eq_beyond_twoband`, mô hình thầy khử nhiễu tối ưu Bayes tại mức nhiễu $\tau$ có công thức dạng đóng. Khi quan sát điểm nhiễu $\tilde x = x + \tau\xi$ sinh ra từ một điểm thuộc dải $b \in \{-1, +1\}$, ta có $\tilde x \mid c, b \sim \mathcal{N}(c + b, \tau^2 + 0.05^2)$. Theo quy tắc Bayes, log tỷ số cược hậu nghiệm giữa $b = +1$ và $b = -1$ bằng $2(\tilde x - c)/(\tau^2 + 0.05^2)$, cho kỳ vọng hậu nghiệm của tâm dải là:

<!--en:4e6b54b8-->
Bây giờ ta trang bị cho mỗi mô hình học trò $g(c, z)$ một biến tiềm ẩn Gauss một chiều $z \sim \mathcal{N}(0, 1)$ để nó đủ khả năng bao phủ cả hai dải, rồi so sánh ba mục tiêu huấn luyện tại mức nhiễu mô hình thầy $\tau = 2$:

<!--en:6d009697-->
1. *Chỉ hồi quy*: cực tiểu hóa $\|\hat x - \operatorname{stop\_grad}(\text{teacher}(\hat x + \tau\xi, c, \tau))\|^2$. Vì đạo hàm của :eqref:`eq_beyond_teacher` theo $\tilde x$ không vượt quá $(\tau^2 + 0.05^2)^{-1} \approx \tfrac14 < 1$ tại $\tau = 2$, phương trình điểm bất động $u = \mathbb{E}_\xi[\tanh((u + \sqrt{\tau^2 + 0.05^2}\,\xi)/(\tau^2 + 0.05^2))]$ cho độ lệch $u = g(c, z) - c$ có nghiệm điểm bất động co duy nhất là $u = 0$ (tức hành lang trống).

<!--en:0df62ab1-->
2. *Chỉ bộ phê bình*: huấn luyện $g(c, z)$ đối kháng với bộ phân biệt có điều kiện $D(x, c)$ bằng `d2l.gan_loss_D` và `d2l.gan_loss_G`.

<!--en:6cfad6c8-->
3. *Bộ phê bình + hồi quy*: cộng hàm mất mát đối kháng và hàm mất mát hồi quy theo mô hình thầy với trọng số bằng nhau (giống như trong chưng cất khuếch tán đối kháng, ADD, :citet:`Sauer.Lorenz.Blattmann.ea.2023`).

<!--en:f689ab33-->
Lúc này mỗi mô hình học trò tạo ra cả một phân phối đầu ra tại từng giá trị $c$. Hàm `band_shares` đánh giá mô hình trên 201 đầu vào của thí nghiệm đầu tiên nhân với 64 mức phân vị chia đều của biến tiềm ẩn, rồi trả về khoảng cách trung bình tới dải gần hơn cùng tỷ phần đầu ra nằm trong bán kính 0.25 quanh dải trên và quanh dải dưới.

<!--en:caa1cc83-->
Mỗi cấu hình học trò được huấn luyện từ ba hạt giống ngẫu nhiên. Trong cùng một hạt giống, cả ba mô hình học trò đều xuất phát từ một bộ trọng số như nhau và nhìn thấy cùng một chuỗi dữ liệu.

<!--en:b2ba4445-->
Kết quả qua ba hạt giống xác nhận trọn vẹn phân tích điểm bất động ở trên:

<!--en:7663dd9c-->
- *Hồi quy thuần túy theo mô hình thầy nhiễu cao* ép $100\%$ đầu ra co sập vào hành lang trống (cách mỗi dải khoảng một đơn vị) và phớt lờ hoàn toàn biến tiềm ẩn $z$.

<!--en:2cb0e85b-->
- *Chỉ bộ phê bình* và *Bộ phê bình + hồi quy* đều đặt $98\text{--}99\%$ đầu ra nằm ngay trên hai dải dữ liệu (khoảng cách trung bình chỉ vài phần trăm đơn vị, luôn dưới $0.1$), đồng thời chia đều khối lượng xác suất ($\sim 49\% / 49\%$) giữa dải trên và dải dưới thông qua biến tiềm ẩn $z$. Vì hai dải có bề rộng hẹp $\sigma = 0.05$, hệ số góc kéo hồi phục của bộ phê bình tối ưu ($\delta / 0.05^2 = 400\delta$) dễ dàng áp đảo lực kéo nhẹ vào trong của mô hình thầy nhiễu cao.

<!--en:5b6daf8c-->
### Chưng cất, bộ tự mã hóa và bộ tổng hợp tiếng nói ở quy mô lớn

<!--en:ae959f06-->
Sự kết hợp giữa một mỏ neo hồi quy hoặc tri giác với một bộ phân biệt đối kháng xuất hiện xuyên suốt ba lớp hệ thống sinh hiện đại chủ chốt:

<!--en:f2960c5f-->
1. **Chưng cất khuếch tán đối kháng (ADD và DMD2):** ADD :cite:`Sauer.Lorenz.Blattmann.ea.2023` huấn luyện bộ sinh ảnh một bước bằng cách kết hợp mất mát hồi quy theo mô hình thầy khử nhiễu với bộ phân biệt đặt trên các đặc trưng DINOv2 đóng băng, thu được đúng thứ tự chất lượng như thí nghiệm của ta ở trên (chỉ hồi quy theo thầy cho ảnh nhòe, còn thêm bộ phân biệt cho mẫu sinh một bước sắc nét). Chưng cất khớp phân phối (DMD, :citet:`Yin.Gharbi.Zhang.ea.2024`) dùng hiệu giữa hàm điểm của mô hình thầy đóng băng $\nabla_x \log p_\tau$ và hàm điểm của mô hình khuếch tán khớp trên phân phối giả $\nabla_x \log q_\tau$ để hạ theo phân kỳ $D_{\textrm{KL}}(q_\tau \,\|\, p_\tau)$. Ta từng gặp hiệu số này trước đây: $\nabla_x \log p_\tau - \nabla_x \log q_\tau = \nabla_x \lambda_\tau$ chính là gradient theo đầu vào của bộ phê bình tối ưu $\lambda_\tau = \log(p_\tau/q_\tau)$ giữa hai phân phối đã nhiễu hóa. Do đó, bước cập nhật bộ sinh của DMD chính là bước cập nhật KL ngược không trọng số ($w = 1$) ở Bài tập :exref:`ex_gan-generator-weight-divergences`, trong đó độ dốc của bộ phê bình được cung cấp bởi hai mạng hàm điểm thay vì một mạng phân biệt. Vì cả hai phân phối đều đã cộng nhiễu nên miền giá trị của chúng chồng lấn nhau ở mọi mức nhiễu $\tau > 0$ – chính là cơ chế nhiễu mẫu của :numref:`subsec_gan_disjoint_supports`. DMD2 :cite:`Yin.Gharbi.Park.ea.2024` bổ sung thêm bộ phân biệt đối kháng trực tiếp với ảnh thật để mô hình học trò một bước có thể vượt qua cả chất lượng của mô hình thầy.

<!--en:f4fd6c32-->
2. **Bộ tự mã hóa ảnh tiềm ẩn (bộ tách token):** Các mô hình khuếch tán tiềm ẩn (:numref:`sec_diffusion-latent`) nén ảnh vào không gian tiềm ẩn ít chiều hơn nhờ bộ tự mã hóa (chẳng hạn VQGAN hoặc VAE của Stable Diffusion, :citet:`Esser.Rombach.Ommer.2021,Rombach.Blattmann.Lorenz.ea.2022`). Bởi mã tiềm ẩn đã nén không xác định duy nhất kết cấu cục bộ chi tiết, quá trình huấn luyện bộ giải mã bằng hàm mất mát điểm ảnh $L_1/L_2$ và mất mát tri giác (LPIPS) luôn được tăng cường thêm một bộ phân biệt cấp mảnh ảnh (PatchGAN) nhằm đảm bảo kết cấu tần số cao sắc sảo.

<!--en:5984b9f1-->
3. **Bộ tổng hợp tiếng nói nơ-ron:** Các dây chuyền tổng hợp tiếng nói từ văn bản thường dự đoán ảnh phổ mel (chỉ định biên độ tần số theo từng khung nhưng bỏ qua thông tin pha) rồi dùng một bộ tổng hợp tiếng nói như HiFi-GAN :cite:`Kong.Kim.Bae.2020` để nghịch đảo ảnh phổ thành dạng sóng âm thanh. Bởi kỳ vọng của một sóng hình sin $\sin(\omega n + \vartheta)$ lấy theo pha chưa biết $\vartheta \sim \textrm{Uniform}[-a, a]$ bị suy giảm biên độ theo thừa số $\sin(a)/a$ (và triệt tiêu hoàn toàn khi $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$, Bài tập :exref:`ex_adversarial-losses-phase`), phép hồi quy trực tiếp trên dạng sóng sẽ sụp đổ về sự im lặng; thay vào đó, HiFi-GAN kết hợp mất mát $L_1$ trên ảnh phổ mel và mất mát khớp đặc trưng trên kích hoạt của bộ phân biệt với các bộ phân biệt dạng sóng đa chu kỳ và đa tỷ lệ.

<!--en:75054aad-->
## So sánh các hàm mục tiêu đối kháng trong chương này

<!--en:6f0e4e44-->
:numref:`tab_gan_games` tổng hợp sáu cách phát biểu đối kháng đã khảo sát xuyên suốt chương này theo ba trục: đại lượng mà bộ phê bình tối ưu ước lượng, quy tắc chấm điểm đầu vào và cách điều chuẩn lớp hàm của bộ phê bình.

<!--en:f65f7f1c-->
:Tóm tắt các hàm mục tiêu đối kháng được phân tích trong chương này.

<!--en:8d2e8696-->
| hàm mục tiêu | ước lượng bộ phê bình tối ưu | quy tắc chấm điểm | ràng buộc / điều chuẩn bộ phê bình | hành vi khi giá tách rời (tại bộ phê bình tối ưu) |

<!--en:3cf54432-->
| mất mát log / $f$-GAN (:numref:`sec_basic_gan`, :numref:`sec_gan_objectives`) | $\log(p/q)$, hoặc $f'(p/q)$ | phân loại từng mẫu đơn | không ràng buộc | bão hòa |

<!--en:46b71a03-->
| mất mát bản lề (:numref:`sec_gan_objectives`) | $\operatorname{sign}\log(p/q)$ | phân loại có lề | không ràng buộc (hoặc chuẩn phổ) | bão hòa (tuyến tính tới $2/\kappa$ với bộ phê bình $\kappa$-Lipschitz) |

<!--en:77c406fa-->
| MMD (:numref:`sec_gan_objectives`) | hiệu $p - q$ làm trơn bằng hạt nhân (hàm chứng) | hiệu hai kỳ vọng | hình cầu đơn vị RKHS | gradient khác không trong bề rộng hạt nhân $s$ |

<!--en:b5b7d8b0-->
| Wasserstein-1 (:numref:`sec_gan_objectives`) | thế vị Kantorovich | hiệu hai kỳ vọng | hình cầu 1-Lipschitz (ví dụ WGAN-GP) | độ dốc đơn vị ở mọi khoảng cách |

<!--en:6bbbfc5b-->
| RpGAN (:numref:`sec_gan_relativistic`) | $\log(p/q) + c$ | xếp hạng cặp Bradley–Terry | không ràng buộc | bão hòa |

<!--en:b5da4a4c-->
| R3GAN: RpGAN + $R_1 + R_2$ (:numref:`sec_gan_convergence`) | $\log(p/q)$ lọc thông thấp dưới thang $2\sqrt{\gamma}$ | xếp hạng cặp Bradley–Terry | phạt gradient đầu vào tâm không trên $p$ và $q$ | nội suy trơn qua khoảng trống nhờ mạng có phạt |

<!--en:e6bc5681-->
So với các mô hình khuếch tán và dòng lặp (:numref:`chap_diffusion`), các bộ sinh đối kháng mang lại khả năng suy luận chỉ trong một lượt truyền xuôi cùng đầu ra sắc nét trên các bài toán ngược thiếu điều kiện, đổi lại bốn thách thức cố hữu: (i) không đánh giá được hợp lý tường minh, (ii) động lực học minimax ghép cặp hai mạng đòi hỏi tinh chỉnh kỹ hệ số phạt gradient, (iii) lực phạt nội tại yếu đối với hiện tượng rớt mode (:numref:`subsec_gan_mode_dropping`) và (iv) nguy cơ mất ổn định huấn luyện ở quy mô lớn :cite:`Brock.Donahue.Simonyan.2019`. Sang chương tiếp theo (:numref:`chap_diffusion`), ta chuyển sang các mô hình khuếch tán và khớp dòng – hướng tiếp cận thay thế huấn luyện minimax bằng quá trình khử nhiễu lặp nhiều bước.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:1481ad4d-->
Cực tiểu hóa sai số bình phương $\mathbb{E}[\|x - g(c)\|^2]$ kéo bộ dự đoán về kỳ vọng có điều kiện $\mu(c) = \mathbb{E}[x \mid c]$ (:eqref:`eq_beyond_condmean`), vốn lấy trung bình ngang qua các mode riêng biệt bất cứ khi nào mục tiêu $x$ còn nhập nhằng theo $c$. Kết hợp bộ dự đoán với bộ phân biệt có điều kiện $D(x, c)$ ước lượng $\log(p(x, c)/q(x, c))$ sẽ phạt nặng các dự đoán rơi vào hành lang mật độ thấp giữa các mode và ép đầu ra bám lên đa tạp dữ liệu, đánh đổi mức tăng tối đa gấp đôi ở MSE ($3\text{ dB}$ theo PSNR) lấy tính chân thực tri giác :cite:`Blau.Michaeli.2017`. Bởi bộ khử nhiễu trong mô hình khuếch tán cũng tính kỳ vọng hậu nghiệm $\mathbb{E}[x_0 \mid x_\tau]$, việc chưng cất bộ sinh một bước bằng cách hồi quy trực tiếp lên bộ khử nhiễu ở mức nhiễu cao sẽ kéo dự đoán co về bức ảnh trung bình nhòe mờ nếu thiếu bộ phê bình đối kháng. Vì cùng lý do đó, các bộ phân biệt đối kháng vẫn là thành phần thiết yếu trong bộ tự mã hóa ảnh tiềm ẩn, bộ tổng hợp tiếng nói nơ-ron và bộ sinh khuếch tán chưng cất một bước.

<!--en:2294243a-->
## Bài tập

<!--en:83b06ae0-->
1. **Đánh đổi tri giác–độ méo của bộ lấy mẫu lý tưởng.** Giả sử $\hat x \sim p(x \mid c)$ được rút độc lập với $x$ khi biết $c$, sao cho bộ dự đoán khớp hoàn toàn với phân phối có điều kiện thật $p(x \mid c)$ :cite:`Blau.Michaeli.2017`.
    1. Hãy dùng :eqref:`eq_beyond_condmean` để chứng minh rằng $\mathbb{E}\big[(x - \hat x)^2\big] = 2\, \mathbb{E}\big[(x - \mu(c))^2\big]$. Bộ lấy mẫu chính xác mất bao nhiêu decibel chỉ số PSNR ($10 \log_{10}(x_{\max}^2 / \text{MSE})$) so với kỳ vọng có điều kiện $\mu(c)$?
    1. Trên phân phối hai dải :eqref:`eq_beyond_twoband`, hãy so sánh kỳ vọng sai số bình phương của bộ lấy mẫu chính xác với $\mu(c) = c$ ($1.0025$) và với bộ dự đoán một dải $g(c) = c + 1$ ($2.0025$). Trong ba bộ dự đoán này, bộ nào không thể bị phân biệt với dữ liệu thật bởi bộ phê bình tối ưu $D(x, c)$?
    1. Xét $x \sim \mathcal{N}(0, 1)$ và $c = x + \tau\xi$ với $\xi \sim \mathcal{N}(0, 1)$ độc lập. Hãy chứng minh rằng bộ dự đoán tuyến tính tất định $\hat x = c / \sqrt{1 + \tau^2}$ khớp đúng phân phối biên $\mathcal{N}(0, 1)$ của $x$, đồng thời tính tỷ số MSE của nó so với kỳ vọng có điều kiện $\mathbb{E}[x \mid c]$ tại $\tau \in \{0.1, 1, 10\}$.
   :exlabel:`ex_adversarial-losses-perfect-sampler`

<!--en:b3aa28dc-->
1. [code] **Kỳ vọng có điều kiện so với trung vị có điều kiện ($L_2$ so với $L_1$).** Cực tiểu hóa sai số tuyệt đối $\mathbb{E}[|x - g(c)|]$ cho nghiệm là trung vị có điều kiện $x_{\textrm{med}}(c)$ thỏa mãn $P(x \leq x_{\textrm{med}}(c) \mid c) = \tfrac12$.
    1. Nếu độ dịch $b$ trong :eqref:`eq_beyond_twoband` nhận ba giá trị $(-1, 0, +1)$ với xác suất $(\tfrac13, \tfrac13, \tfrac13)$ hoặc $(\tfrac14, \tfrac14, \tfrac12)$, hãy tìm kỳ vọng có điều kiện và trung vị có điều kiện trong từng trường hợp, đồng thời cho biết mỗi đại lượng có nằm trên một dải dữ liệu hay không.
    1. Trên bài toán hai dải với tiên nghiệm bất đối xứng $P(b = +1) = r$, hãy tính kỳ vọng có điều kiện theo hàm của $r$, chứng minh rằng tại $r = \tfrac34$ trung vị có điều kiện nằm trên dải trên, và mô tả hàm rủi ro $L_1$ dọc khắp hành lang $g(c) - c \in (-1, 1)$ khi $r = \tfrac12$.
    1. Hãy huấn luyện một bản sao của `g_mse` dùng mất mát $L_1$ trên các thiết lập ở câu (a) và (b), rồi so sánh các đường cong học được với dự đoán giải tích của bạn.
   :exlabel:`ex_adversarial-losses-mean-and-median`

<!--en:66b6e921-->
1. [code] **Bổ sung biến tiềm ẩn nhị phân.** ● Hãy mở rộng mô hình học trò ở :numref:`subsec_gan_beyond_capacity` bằng cách đưa thêm biến tiềm ẩn nhị phân đều độc lập $z \in \{-1, +1\}$ để $\hat x = g(c, z)$, trong khi bộ phê bình vẫn chấm điểm các cặp $(x, c)$.
    1. Hãy huấn luyện một học trò bằng sai số bình phương và một học trò bằng mất mát đối kháng, rồi kiểm tra xem $z = -1$ và $z = +1$ ánh xạ tới dải nào. Vì sao học trò sai số bình phương lại phớt lờ $z$?
    1. Ước lượng hợp lý cực đại ẩn (IMLE, :citet:`Li.Malik.2018`) cực tiểu hóa $\mathbb{E}_{(c, x)}[\min_{z \in \{-1, +1\}} (g(c, z) - x)^2]$ mà không cần bộ phê bình. Hãy huấn luyện một học trò với hàm mất mát này và giải thích vì sao thao tác lấy giá trị nhỏ nhất theo $z$ trên từng điểm dữ liệu buộc cả hai trạng thái tiềm ẩn phải bao phủ hai dải tách biệt.
   :exlabel:`ex_adversarial-losses-latent-bit`

<!--en:8ff341bf-->
1. **Tối ưu phân biệt trực tiếp (DDO).** DDO :cite:`Zheng.Chen.Chen.ea.2025` tinh chỉnh một mô hình hợp lý $q_\theta$ đối chiếu với bản sao tham chiếu đóng băng $q_{\textrm{ref}}$ bằng cách tham số hóa trực tiếp bộ phê bình thành log tỷ số hợp lý $D_\theta(x) = \log(q_\theta(x) / q_{\textrm{ref}}(x))$ và cực tiểu hóa mất mát phân biệt logistic $J(\theta) = -\mathbb{E}_{x \sim p}[\log \sigma(D_\theta(x))] - \mathbb{E}_{x \sim q_{\textrm{ref}}}[\log \sigma(-D_\theta(x))]$ xuất phát từ $\theta = \theta_{\textrm{ref}}$.
    1. Hãy chứng minh rằng nếu $q_\theta = p$ thì $D_\theta(x)$ bằng đúng bộ phê bình tối ưu $D^\star(x)$ giữa $p$ và $q_{\textrm{ref}}$.
    1. Áp dụng tính chất $\mathbb{E}_{x \sim q_\theta}[\nabla_\theta \log q_\theta(x)] = 0$, hãy chứng minh rằng tại thời điểm khởi tạo ($\theta = \theta_{\textrm{ref}}$, nơi $D_\theta(x) = 0$), gradient $\nabla_\theta J(\theta)$ bằng đúng $\tfrac12$ lần gradient đối log-hợp lý $-\nabla_\theta \mathbb{E}_{x \sim p}[\log q_\theta(x)]$.
   :exlabel:`ex_adversarial-losses-ddo-plays-log-loss`

<!--en:0463b050-->
1. **Nhập nhằng pha và hiện tượng triệt tiêu dạng sóng trung bình trong bộ tổng hợp tiếng nói.** Hãy mô hình hóa một khung âm thanh độ dài $N$ bằng sóng hình sin $x_n = \sin(\omega n + \vartheta)$ với $n = 0, \ldots, N - 1$, trong đó tần số $\omega$ đã biết từ ảnh phổ còn pha $\vartheta \sim \textrm{Uniform}[-a, a]$ ($0 < a \leq \pi$) không quan sát được.
    1. Hãy chứng minh rằng dạng sóng kỳ vọng có điều kiện $\mathbb{E}_\vartheta[x_n] = \frac{\sin a}{a}\sin(\omega n)$ bị suy giảm biên độ theo thừa số $\frac{\sin a}{a}$ (và triệt tiêu về im lặng hoàn toàn khi $a = \pi$).
    1. Với $\omega = 2\pi k / N$ ($0 < k < N/2$), hãy chứng minh rằng biên độ biến đổi Fourier rời rạc $|\hat x_m|$ không phụ thuộc vào pha $\vartheta$.
    1. Nếu hai khung liền kề được sinh ra với hai pha độc lập $\vartheta_1 \neq \vartheta_2$, hàm mất mát biên độ DFT tính riêng trên từng khung đều bằng không. Nhiễu giả nào sẽ xuất hiện tại ranh giới giữa hai khung, và vì sao bộ phân biệt dạng sóng trên miền thời gian phát hiện được nó?
   :exlabel:`ex_adversarial-losses-phase`

<!--en:58234517-->
[Thảo luận](https://d2l.discourse.group/t/36814)

<!--en:17e6e862-->
Hàm mất mát đối kháng ngoài GAN độc lập<br>**làm nhòe do kỳ vọng có điều kiện · đánh đổi tri giác–độ méo · chưng cất khuếch tán (ADD và DMD2) · bộ phê bình mảnh VQGAN · bộ tổng hợp tiếng nói HiFi-GAN**

<!--en:6090b2ea-->
::: {.slide title="Vì sao hồi quy theo điểm ảnh làm nhòe mục tiêu đa mode"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:4cb40cad-->
- **Thất bại lấy trung bình của mất mát theo từng điểm:** Trên các bài toán có nhiều đầu ra hợp lý $x$ ứng với cùng điều kiện $c$ (siêu phân giải, tô điền khuyết, nghịch đảo ảnh phổ), cực tiểu hóa $L_2$ hoặc $L_1$ theo điểm ảnh buộc bộ dự đoán $g(c)$ phải xuất ra **kỳ vọng có điều kiện** hoặc trung vị – một vùng nhòe không thuộc về mode nào cả.

<!--en:bf221b7d-->
- **Những nơi bộ phê bình đối kháng vẫn không thể thiếu hiện nay:** (1) Chưng cất khuếch tán một bước (ADD / SDXL-Turbo, DMD2), (2) bộ tự mã hóa ảnh tiềm ẩn (VQGAN, VAE của Stable Diffusion) và (3) bộ tổng hợp tiếng nói nơ-ron (HiFi-GAN).

<!--en:06099f1c-->
::: {.slide title="Phân rã trực giao quanh kỳ vọng có điều kiện"}

<!--en:b0b2c77d-->
[Vì sao L₂ lấy trung bình trên sự nhập nhằng]{.kicker}

<!--en:d2dd9303-->
- **Điểm cực tiểu $L_2$ duy nhất:** Cộng và trừ $\mu(c) = \mathbb{E}[x \mid c]$ làm triệt tiêu số hạng tích chéo nhờ kỳ vọng lặp, chứng minh $g^\star(c) = \mu(c)$ trên từng điểm ảnh.

<!--en:450633a9-->
- **Khoảng trống đa mode:** Khi $p(x \mid c)$ có hai mode, cả kỳ vọng có điều kiện $\mu(c)$ ($L_2$) lẫn trung vị có điều kiện ($L_1$) đều nằm lọt trong khoảng trống mật độ thấp giữa các mode.

<!--en:a1298380-->
::: {.slide title="Bài toán chuẩn hai dải dữ liệu"}

<!--en:ee6baa3f-->
[Bài toán chuẩn giải tích tối giản]{.kicker}

<!--en:9fe79ca6-->
- **Kỳ vọng có điều kiện $\mu(c) = c$ (hành lang trống):** Nằm cách mọi điểm dữ liệu tới $20\sigma$, nhưng lại đạt mức MSE nhỏ nhất có thể là **$1.0025$**.

<!--en:233bdf6d-->
- **Bộ dự đoán bám dải $g(c) = c + 1$:** Luôn đáp trúng dữ liệu hợp lệ nhưng phải chịu MSE bằng **$2.0025$** (lớn gấp $2\times$).

<!--en:c4dcf445-->
- **Bộ phê bình đối kháng $D(x, c)$:** Phạt nặng hành lang trống ($D^\star = \log(p/q) \ll 0$) và đẩy dự đoán lên một dải hợp lệ.

<!--en:4d33cce4-->
::: {.slide title="Huấn luyện bộ dự đoán sai số bình phương so với đối kháng" only="pytorch"}

<!--en:ab269957-->
[So sánh mã có kiểm soát]{.kicker}

<!--en:1b7a5132-->
Ta huấn luyện hai mạng MLP $\tanh$ có 2 tầng ẩn giống hệt nhau (`g_mse` và `g_adv`, $1 \to 32 \to 32 \to 1$) từ cùng trọng số khởi tạo. `g_adv` cộng thêm nhiễu quan sát của dữ liệu $0.05\,\xi'$ và huấn luyện đối kháng với bộ phê bình leaky-ReLU $D(x, c)$ qua `gan_loss_D` và `gan_loss_G`:

<!--en:54069185-->
::: {.slide title="Huấn luyện bộ dự đoán sai số bình phương so với đối kháng" only="jax"}

<!--en:ab269957-2-->
[So sánh mã có kiểm soát]{.kicker}

<!--en:1b7a5132-2-->
Ta huấn luyện hai mạng MLP $\tanh$ có 2 tầng ẩn giống hệt nhau (`g_mse` và `g_adv`, $1 \to 32 \to 32 \to 1$) từ cùng trọng số khởi tạo. `g_adv` cộng thêm nhiễu quan sát của dữ liệu $0.05\,\xi'$ và huấn luyện đối kháng với bộ phê bình leaky-ReLU $D(x, c)$ qua `gan_loss_D` và `gan_loss_G`:

<!--en:dd8e650d-->
::: {.slide title="Huấn luyện bộ dự đoán sai số bình phương so với đối kháng (tiếp)" only="jax"}

<!--en:ab269957-3-->
[So sánh mã có kiểm soát]{.kicker}

<!--en:22c8e2db-->
Ngược lại, `g_adv` huấn luyện đối kháng với bộ phê bình – mỗi batch gồm một bước `gan_loss_D` và một bước `gan_loss_G`:

<!--en:fbd0cff8-->
::: {.slide title="Kết quả hai dải: hành lang trống so với cam kết mode"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:14420d0a-->
Đánh giá cả hai bộ dự đoán đã huấn luyện trên $201$ đầu vào $c \in [-1, 1]$ xác nhận dự đoán giải tích của ta:

<!--en:3b845f42-->
- **Học trò sai số bình phương (`g_mse`):** Bám theo kỳ vọng có điều kiện $x = c$ dọc hành lang trống (cách mỗi dải khoảng một đơn vị; $100\%$ dự đoán nằm ngoài các dải).

<!--en:0a78c00c-->
- **Học trò đối kháng (`g_adv`):** Cam kết bám vào một dải dữ liệu hợp lệ (trung bình chỉ cách dải gần hơn vài phần trăm đơn vị; tối đa $2\%$ điểm rời dải tại nơi đường cong liên tục chuyển nhánh).

<!--en:8539f679-->
::: {.slide title="Đánh đổi giữa tri giác và độ méo"}

<!--en:01e6b853-->
[Định lý Blau và Michaeli]{.kicker}

<!--en:a85af4e7-->
- **Hệ số nhân đúng bằng 2 trên MSE:** Với một bộ lấy mẫu ngẫu nhiên lý tưởng $\hat{x} \sim p(x \mid c)$ khớp hoàn hảo phân phối dữ liệu có điều kiện ($q = p$), kỳ vọng sai số bình phương cao **gấp đôi** kỳ vọng có điều kiện $\mu(c)$ ($2.0050$ so với $1.0025$).

<!--en:602c76fe-->
- **Thiệt hại 3 dB PSNR (Blau và Michaeli, 2018):** Tính chân thực tri giác hoàn hảo tự thân phải trả giá tối đa $10\log_{10} 2 \approx 3.01\text{ dB}$ chỉ số PSNR so với kỳ vọng có điều kiện nhòe mờ.

<!--en:f1f165ff-->
::: {.slide title="Sự nhập nhằng mục tiêu so với dung lượng mô hình"}

<!--en:f59cc544-->
[Vì sao bắt buộc phải có biến tiềm ẩn]{.kicker}

<!--en:b3045020-->
- **1. Nhập nhằng mục tiêu (bất định ngẫu nhiên nội tại):** Vì $c$ không mang chút bit thông tin nào về dấu của dải $b \in \{-1, +1\}$, *không một* hàm tất định $g(c)$ nào – dù rộng hay sâu tới đâu – có thể bao phủ cả hai dải tại cùng một giá trị $c$.

<!--en:201aae48-->
- **2. Giới hạn dung lượng mô hình:** Ngay cả khi tồn tại một ánh xạ tất định (như ODE khuếch tán), một mạng 1 bước cỡ nhỏ vẫn lấy trung bình qua các bước nhảy gắt khi chịu hồi quy $L_2$.

<!--en:c75a42b1-->
- **Định tuyến qua biến tiềm ẩn ngẫu nhiên:** Trang bị thêm $z \sim \mathcal{N}(0, 1)$ cho phép $\hat{x} = g(c, z)$ phân luồng đều hai miền $z > 0$ và $z < 0$ về hai dải dữ liệu.

<!--en:949d1c4f-->
::: {.slide title="Bộ khử nhiễu khuếch tán và chưng cất một bước"}

<!--en:1df56169-->
[Vì sao mô hình thầy ở mức nhiễu cao làm nhòe ảnh]{.kicker}

<!--en:c4d150e9-->
- **Nhiễu thấp ($\tau \ll 1$) so với nhiễu cao ($\tau \gg 1$):** Ở nhiễu thấp, $x_\tau = x_0 + \tau\xi$ ghim chặt $x_0$ nên $\mathbb{E}[x_0 \mid x_\tau]$ sắc nét; ở nhiễu cao, nhiều ảnh sạch cùng khớp $x_\tau$ nên $\mathbb{E}[x_0 \mid x_\tau]$ trở thành ảnh trung bình nhòe.

<!--en:266be1fa-->
- **Nguy cơ khi chưng cất một bước:** Hồi quy trực tiếp học trò 1 bước $\hat{x} = g(c, z)$ lên mô hình thầy nhiễu cao đóng băng $\mathbb{E}[x_0 \mid \hat{x} + \tau\xi]$ sẽ kéo thẳng học trò về kỳ vọng có điều kiện.

<!--en:feb446c3-->
::: {.slide title="Mô hình thầy khử nhiễu dạng đóng trên bài toán hai dải"}

<!--en:f3d2431d-->
[Mô hình chưng cất giải tích]{.kicker}

<!--en:e29d8ef3-->
- **Mô hình thầy hậu nghiệm chính xác:** Theo quy tắc Bayes trên $\tilde{x} = x + \tau\xi$, bộ khử nhiễu tối ưu áp dụng hàm $\tanh$ với độ dốc $(\tau^2 + 0.05^2)^{-1}$.

<!--en:672be39e-->
- **Co về hành lang trống tại $\tau = 2$:** Vì độ dốc $\le (4.0025)^{-1} \approx 0.25 < 1$ ở mọi nơi, phương trình điểm bất động $u = \mathbb{E}_\xi[\tanh(\frac{u + \sqrt{\tau^2 + 0.05^2}\xi}{\tau^2 + 0.05^2})]$ ép mọi biến tiềm ẩn $z$ co về điểm bất động duy nhất $u^\star = 0$ (hành lang trống).

<!--en:c430154b-->
::: {.slide title="Lập trình chưng cất một bước có bộ phê bình" only="pytorch"}

<!--en:29b545ed-->
[Thí nghiệm mã nguồn]{.kicker}

<!--en:c3a96431-->
Hàm `train_student` huấn luyện mô hình học trò ngẫu nhiên $g(c, z)$ ($z \sim \mathcal{N}(0, 1)$) dùng riêng mất mát hồi quy theo thầy khử nhiễu đóng băng ($\tau = 2.0$), dùng riêng bộ phê bình đối kháng $D(x, c)$, hoặc kết hợp cả hai (`critic + regression`):

<!--en:b59b0c70-->
::: {.slide title="Lập trình chưng cất một bước có bộ phê bình (tiếp)" only="pytorch"}

<!--en:29b545ed-2-->
[Thí nghiệm mã nguồn]{.kicker}

<!--en:d9e5a56b-->
Mỗi bước cập nhật bộ phê bình (nếu có), sau đó dịch chuyển học trò theo hướng bộ phê bình và hướng về ước lượng cố định của thầy:

<!--en:1d14a85a-->
::: {.slide title="Lập trình chưng cất một bước có bộ phê bình" only="jax"}

<!--en:29b545ed-3-->
[Thí nghiệm mã nguồn]{.kicker}

<!--en:c3a96431-2-->
Hàm `train_student` huấn luyện mô hình học trò ngẫu nhiên $g(c, z)$ ($z \sim \mathcal{N}(0, 1)$) dùng riêng mất mát hồi quy theo thầy khử nhiễu đóng băng ($\tau = 2.0$), dùng riêng bộ phê bình đối kháng $D(x, c)$, hoặc kết hợp cả hai (`critic + regression`):

<!--en:4f28f33a-->
::: {.slide title="Lập trình chưng cất một bước có bộ phê bình (tiếp)" only="jax"}

<!--en:29b545ed-4-->
[Thí nghiệm mã nguồn]{.kicker}

<!--en:020c80e4-->
Hàm mất mát của học trò cộng số hạng của bộ phê bình với $\lambda$ lần sai số bình phương hướng về ước lượng cố định của thầy:

<!--en:584ea3e5-->
::: {.slide title="Kết quả chưng cất: bộ phê bình khôi phục cả hai dải"}

<!--en:e0a190f8-->
[So sánh trên ba hạt giống]{.kicker}

<!--en:843bf78e-->
Đánh giá cả ba cấu hình học trò trên $201$ đầu vào $c$ và $64$ mức phân vị tiềm ẩn $z$ qua ba hạt giống ngẫu nhiên xác nhận phân tích điểm bất động của ta:

<!--en:a45a6e16-->
- **1. Chỉ hồi quy theo mô hình thầy:** Làm $100\%$ đầu ra co sập vào hành lang trống (cách mỗi dải khoảng một đơn vị), phớt lờ $z$.

<!--en:85381cda-->
- **2. Chỉ bộ phê bình và Bộ phê bình + hồi quy:** Cả hai đều đặt **$98\text{--}99\%$** đầu ra nằm ngay trên hai dải dữ liệu (chỉ lệch vài phần trăm đơn vị), chia đều khối lượng xác suất ($\sim 49\% / 49\%$) giữa dải trên và dải dưới thông qua $z$. Vì bề rộng dải là $\sigma = 0.05$, lực kéo hồi phục sắc bén của bộ phê bình ($\sim \delta / 0.05^2 = 400\delta$) dễ dàng áp đảo lực kéo nhẹ vào trong của thầy nhiễu cao ($\delta \approx 0.008$).

<!--en:afb0ad76-->
::: {.slide title="Chưng cất khuếch tán đối kháng (ADD và DMD2)"}

<!--en:687b319b-->
[Chưng cất mô hình nền tảng một bước]{.kicker}

<!--en:931595da-->
- **ADD / SDXL-Turbo (Sauer và cộng sự, 2023):** Kết hợp hồi quy sai số bình phương hướng về ước lượng khử nhiễu của mô hình thầy khuếch tán đóng băng với bộ phân biệt có điều kiện đặt trên đặc trưng thị giác **DINOv2** đóng băng.

<!--en:8b8239cf-->
- **DMD và DMD2 (Yin và cộng sự, 2024):** DMD lấy hàm điểm của thầy đóng băng $\nabla_x \log p_\tau$ trừ hàm điểm phân phối giả $\nabla_x \log q_\tau$ để dịch chuyển mẫu học trò dọc theo $\nabla_x \log(p_\tau/q_\tau)$ (đúng bằng gradient đầu vào của bộ phê bình mất mát log tối ưu), còn DMD2 bổ sung thêm bộ phê bình GAN trên ảnh thật để ngăn rớt mode.

<!--en:db65c1d0-->
::: {.slide title="Bộ tách token ảnh tiềm ẩn (VQGAN) và PatchGAN"}

<!--en:8ca7697f-->
[Bộ tự mã hóa cho khuếch tán tiềm ẩn]{.kicker}

<!--en:9edad0bb-->
- **Nén tiềm ẩn không gian 8×:** Các mô hình khuếch tán tiềm ẩn (Stable Diffusion, Flux) nén ảnh $H \times W \times 3$ thành lưới tiềm ẩn gọn nhẹ qua bộ tự mã hóa (VQGAN hoặc KL-VAE; Esser và cộng sự, 2021; Rombach và cộng sự, 2022).

<!--en:c36c9bf1-->
- **Ba hàm mất mát bổ trợ cho bộ giải mã:**
  1. **$L_1$/$L_2$ theo điểm ảnh** neo màu sắc và bố cục tần số thấp.
  2. **LPIPS tri giác** khớp thống kê đặc trưng VGG tầm trung.
  3. **Bộ phê bình PatchGAN** chấm điểm từng mảnh cục bộ cỡ $N \times N$ để ép tạo kết cấu tần số cao sắc nét.

<!--en:7218a351-->
::: {.slide title="Bộ tổng hợp tiếng nói (HiFi-GAN) và sự nhập nhằng pha"}

<!--en:d4eded27-->
[Vì sao hồi quy dạng sóng suy sập về sự im lặng]{.kicker}

<!--en:23e647dd-->
- **Vì sao hồi quy dạng sóng $L_2$ trên miền thời gian thất bại:** Ảnh phổ mel chỉ định biên độ tần số $\omega$ nhưng bỏ qua pha $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$ ($a = \pi$), nên dạng sóng kỳ vọng có điều kiện là **sự im lặng hoàn toàn** ($\frac{\sin\pi}{\pi} = 0$).

<!--en:27d20fce-->
- **HiFi-GAN (Kong và cộng sự, 2020):** Kết hợp mất mát $L_1$ trên ảnh phổ mel với các bộ phê bình dạng sóng miền thời gian đa chu kỳ và đa tỷ lệ để ép pha liên kết mạch lạc qua các khung.

<!--en:ae8c7044-->
::: {.slide title="Tổng hợp: mọi trò chơi đối kháng trong §{num:chap_gans}"}

<!--en:cb8a9aab-->
[So sánh sáu cách phát biểu]{.kicker}

<!--en:6de1bfa1-->
| Cách phát biểu đối kháng | Ước lượng bộ phê bình tối ưu | Cơ chế chấm điểm | Ràng buộc / phạt trên bộ phê bình | Gradient khi giá tách rời (tại $D^\star$) |

<!--en:df74f260-->
| **Logistic / $f$-GAN (§{sec_basic_gan}–§{num:sec_gan_objectives})** | $\log(p/q)$ hoặc $f'(p/q)$ | Phân loại từng mẫu đơn | Không ràng buộc | Bão hòa ($\mathrm{JS} = \log 2$) |

<!--en:d4917dfe-->
| **Hinge (§{sec_gan_objectives})** | $\operatorname{sign}(\log(p/q))$ | Phân loại lề | Không ràng buộc hoặc chuẩn phổ | Bão hòa (tuyến tính tới $2/\kappa$ với $\kappa$-Lip) |

<!--en:0f68cdd7-->
| **MMD (§{sec_gan_objectives})** | Hiệu $p - q$ làm trơn bằng hạt nhân | Hiệu hai kỳ vọng | Hình cầu đơn vị RKHS (không cần bộ phê bình) | Khác không trong bề rộng hạt nhân $s$ |

<!--en:bab1d83b-->
| **Wasserstein-1 (§{sec_gan_objectives})** | Thế vị Kantorovich | Hiệu hai kỳ vọng | Hình cầu 1-Lipschitz (WGAN-GP) | Độ dốc đơn vị hằng ở mọi khoảng cách |

<!--en:4b844a0e-->
| **RpGAN (§{sec_gan_relativistic})** | $\log(p/q) + c$ | Xếp hạng cặp Bradley–Terry | Không ràng buộc | Bão hòa ($d_{\mathrm{Rp}} = \log 2$) |

<!--en:7be209f3-->
| **R3GAN (§{sec_gan_convergence}–§{num:sec_gan_conditional})** | $\log(p/q)$ lọc thông thấp dưới ngưỡng $2\sqrt{\gamma}$ | Xếp hạng cặp Bradley–Terry | Phạt $R_1 + R_2$ tâm không trên $p, q$ | Nội suy trơn qua bộ phê bình có giảm chấn |

<!--en:e7534d5d-->
::: {.slide title="Kiểm tra khái niệm: làm nhòe, chưng cất và pha"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:2456dca4-->
Hãy kiểm tra mức độ hiểu bài về hiện tượng làm nhòe do kỳ vọng có điều kiện và vai trò của hàm mất mát đối kháng trong các dây chuyền sinh hiện đại:

<!--en:bb6e08c1-->
1. **Cái giá PSNR của việc lấy mẫu chính xác:** Dùng đồng nhất thức của Blau và Michaeli $\mathbb{E}[\|x - \hat{x}\|^2] = 2\,\mathbb{E}[\|x - \mu(c)\|^2]$ cho bộ lấy mẫu lý tưởng $\hat{x} \sim p(x \mid c)$, một bộ sinh chân thực hoàn hảo phải chịu mất bao nhiêu decibel theo tỷ số tín hiệu đỉnh trên nhiễu ($\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$) so với kỳ vọng có điều kiện nhòe mờ $\mu(c)$?

<!--en:dcc5edb1-->
2. **Bất định pha một phần trong bộ tổng hợp tiếng nói:** Trong mô hình khung âm thanh hình sin $x_n = \sin(\omega n + \vartheta)$ với pha $\vartheta \sim \textrm{Uniform}[-\pi/2, \pi/2]$, phép hồi quy dạng sóng $L_2$ làm co biên độ tín hiệu xuống còn bao nhiêu phần biên độ thật? Nhiễu giả nào sẽ xuất hiện nếu bộ tổng hợp tiếng nói chỉ cực tiểu hóa sai số biên độ DFT trên từng khung mà không có bộ phê bình dạng sóng miền thời gian?

<!--en:557b98b6-->
**Đáp án:**

<!--en:b8ddbd7a-->
1. MSE tăng gấp đôi làm giảm $\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$ đi một lượng $10\log_{10}(2) \approx \mathbf{3.01\text{ dB}}$.

<!--en:23bd1023-->
2. Tại $a = \pi / 2$, biên độ co lại theo thừa số $\frac{\sin(\pi/2)}{\pi/2} = \mathbf{\frac{2}{\pi} \approx 0.637}$. Nếu chỉ cực tiểu hóa sai số biên độ DFT theo từng khung, pha $\vartheta_k$ của mỗi khung vẫn độc lập với nhau, gây ra **tiếng lách cách đứt gãy pha** tại mọi ranh giới khung mà bộ phân biệt dạng sóng miền thời gian sẽ lập tức phát hiện và trừng phạt.

<!--en:ef20a051-->
::: {.slide title="Kiểm tra khái niệm: làm nhòe, chưng cất và pha (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:ac121b30-->
3. **Chọn đúng mô thức huấn luyện:** Giữa ba tác vụ (a) tiền huấn luyện từ đầu một mô hình nền tảng sinh ảnh từ văn bản tổng quát, (b) chưng cất mô hình khuếch tán 50 bước thành bộ sinh 1 bước và (c) huấn luyện bộ giải mã cho bộ tách token ảnh của khuếch tán tiềm ẩn, những tác vụ nào hiện nay sử dụng bộ phê bình đối kháng?

<!--en:23db34b8-->
**Đáp án:**

<!--en:e49cd810-->
3. Tác vụ **(a)** dùng hồi quy khuếch tán / dòng nhiều bước (để đảm bảo độ bao phủ phân phối rộng và mở rộng quy mô ổn định), trong khi **(b)** chưng cất khuếch tán một bước (ADD/DMD2) và **(c)** bộ giải mã của bộ tự mã hóa tiềm ẩn (VQGAN/SD-VAE) đều kết hợp mỏ neo hồi quy / tri giác với một **bộ phê bình đối kháng** nhằm ngăn hiện tượng làm nhòe về kỳ vọng có điều kiện.

<!--en:ef74c836-->
::: {.slide title="Tóm tắt: hàm mất mát đối kháng ngoài phạm vi GAN"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:1c43dba2-->
| Ứng dụng / khái niệm | Đồng nhất thức toán học cốt lõi | Vì sao chỉ hồi quy sẽ thất bại | Vai trò của bộ phê bình đối kháng |

<!--en:116309ae-->
| **Phân rã kỳ vọng có điều kiện** | $\mathbb{E}[(x - g(c))^2] = \mathrm{Var}(x \mid c)$ $+ \mathbb{E}[(\mu(c) - g(c))^2]$ | Điểm cực tiểu $L_2$ duy nhất $\mu(c) = \mathbb{E}[x \mid c]$ lấy trung bình ngang qua các mode | Phạt các hành lang mật độ thấp ($D^\star = \log\frac{p}{q} \ll 0$) để buộc cam kết vào mode |

<!--en:7e9007a9-->
| **Đánh đổi tri giác–độ méo** | $\mathrm{MSE}(\hat{x} \sim p(\cdot \mid c)) = 2\,\mathrm{MSE}(\mu(c))$ | Tối ưu PSNR/MSE ($-3\text{ dB}$ cho mẫu chính xác) tưởng thưởng ảnh trung bình nhòe | Đánh đổi độ méo từng điểm lấy tính chân thực phân phối ($q(x \mid c) = p(x \mid c)$) |

<!--en:e4173a6e-->
| **Chưng cất khuếch tán một bước** | $D_\tau^\star(x_\tau) = \mathbb{E}[x_0 \mid x_\tau]$ (kỳ vọng hậu nghiệm của thầy) | Mục tiêu thầy ở nhiễu cao ép học trò một bước co về kỳ vọng có điều kiện | ADD và DMD2 ghép hồi quy thầy/hàm điểm với bộ phê bình đặc trưng trên ảnh thật |

<!--en:7be03784-->
| **Bộ tách token ảnh (VQGAN / VAE)** | $\mathcal{L}_{L_1} + \lambda_{\textrm{perc}}\mathcal{L}_{\textrm{LPIPS}}$ $+ \lambda_{\textrm{adv}}\mathcal{L}_{\textrm{PatchGAN}}$ | Cổ chai tiềm ẩn nén $8\times$ để ngỏ kết cấu cục bộ mịn dưới $L_1$/LPIPS | Bộ phê bình PatchGAN ép tạo kết cấu tần số cao sắc nét trên từng mảnh cục bộ |

<!--en:8bc862a1-->
| **Bộ tổng hợp tiếng nói (HiFi-GAN)** | $\mathbb{E}_\vartheta[\sin(\omega n + \vartheta)] = \frac{\sin a}{a}\sin(\omega n)$ | Pha chưa biết ($a = \pi$) làm dự đoán dạng sóng $L_2$ sụp về im lặng ($0$) | Bộ phê bình dạng sóng đa chu kỳ và đa tỷ lệ ép biên độ và tính liên tục của pha |
