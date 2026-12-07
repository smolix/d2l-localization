<!--en:98cdb6cb-->
# Mô hình khuếch tán

<!--en:ae2dba21-->
Các bộ sinh đối kháng trong :numref:`chap_gans` đòi hỏi một mạng thứ hai – bộ phân biệt hay bộ phê bình – bởi bộ sinh ánh xạ trực tiếp từ nhiễu sang dữ liệu không có mục tiêu hồi quy trực tiếp. Các mô hình khuếch tán và khớp dòng kiến tạo mục tiêu hồi quy bằng cách làm nhiễu dần từng mẫu huấn luyện bằng nhiễu Gauss. Để đảo ngược một bước nhiễu Gauss nhỏ, ta chỉ cần ước lượng kỳ vọng có điều kiện của dữ liệu sạch khi biết quan sát nhiễu.

<!--en:0904a9bc-->
Góc nhìn này thống nhất ba hướng nghiên cứu: nhiệt động lực học phi cân bằng và mô hình xác suất khuếch tán khử nhiễu (DDPM) :cite:`sohl2015deep,ho2020denoising`, mô hình sinh dựa trên hàm điểm :cite:`song2019generative,song2021score`, cùng *khớp dòng* (flow matching) hay nội suy ngẫu nhiên :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023`. Trong cả ba cách phát biểu, một mạng nơ-ron duy nhất học cách dự đoán dữ liệu sạch (hoặc tương đương là nhiễu được cộng vào, hàm điểm $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$ hay vận tốc dọc theo đường đi) tại mọi mức nhiễu $t \in [0, 1]$, rồi một bộ lấy mẫu số tích phân các dự đoán đó từ nhiễu thuần túy tại $t = 1$ ngược về dữ liệu tại $t = 0$.

<!--en:d29c91cc-->
Thay thế mục tiêu minimax đối kháng bằng bài toán hồi quy giúp giải quyết ba hạn chế của GAN: quá trình huấn luyện chỉ cần một mạng duy nhất tối ưu bằng sai số bình phương, hàm mất mát hồi quy có trọng số cung cấp một cận biến phân trên log-hợp lý (và cho log-hợp lý chính xác thông qua ODE dòng xác suất), đồng thời mục tiêu hợp lý phạt nặng việc bỏ sót mode. Xuyên suốt chương này, cách phát biểu mặc định của ta hồi quy vận tốc dọc theo đường đi tuyến tính $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ :cite:`Esser.Kulal.Blattmann.ea.2024`, song hành cùng bộ dự đoán nhiễu của DDPM trên đường đi bảo toàn phương sai.

<!--en:bcfb3e03-->
Ba mục đầu tiên phát triển trọn vẹn phần cốt lõi toán học và thuật toán trên mô hình hỗn hợp ba phân phối Gauss trong không gian hai chiều, nơi mật độ thật, hàm điểm, kỳ vọng hậu nghiệm và trường vận tốc đều có công thức dạng đóng. :numref:`sec_diffusion-images` chuyển sang ảnh Fashion-MNIST, giới thiệu mạng U-Net có điều kiện theo thời gian, đánh giá bằng khoảng cách Fréchet và dẫn hướng không cần bộ phân loại. Bốn mục tiếp theo lần lượt khảo sát bộ lấy mẫu (:numref:`sec_diffusion-samplers`), cận hợp lý và không gian thiết kế (:numref:`sec_diffusion-design-space`), khuếch tán tiềm ẩn và mạng khung transformer (:numref:`sec_diffusion-latent`), cùng chưng cất ít bước qua ánh xạ dòng (:numref:`sec_diffusion-few-step`). Cuối cùng, :numref:`sec_diffusion-discrete` mở rộng khuếch tán sang token rời rạc bằng cách thay nhiễu Gauss bằng thao tác che token. Các chứng minh toán học dài hơn được trình bày ở :numref:`chap_mdl-dynamics`, còn tài liệu hướng dẫn, khóa học và mã nguồn tham khảo bên ngoài được tập hợp tại :numref:`sec_diffusion-further-reading`.

<!--en:ff904380-->
Mô hình sinh dựa trên khuếch tán và dòng<br>**khử nhiễu và hàm điểm · đường đi xác suất Gauss · tích phân ODE và SDE · U-Net và DiT · bộ lấy mẫu nhanh · che token rời rạc**

<!--en:76656029-->
::: {.slide title="Vì sao khuếch tán thay thế trò chơi minimax đối kháng"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:14851172-->
Một bộ sinh ánh xạ nhiễu ngẫu nhiên sang dữ liệu không có mục tiêu giám sát trực tiếp – buộc GAN phải huấn luyện một bộ phân biệt đối kháng. Quá trình làm nhiễu Gauss tăng dần tạo ra mục tiêu hồi quy tường minh tại mọi mức nhiễu:

<!--en:69e4cf4b-->
- **Hồi quy một mạng duy nhất:** Làm nhiễu mẫu huấn luyện $\mathbf{x}_0$ thành $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ cho phép một mạng hồi quy trực tiếp lên điểm sạch, nhiễu cộng thêm, hàm điểm hoặc vận tốc bằng sai số bình phương.

<!--en:d614b1a5-->
- **Hợp lý chính xác và cận biến phân:** Hàm mất mát khử nhiễu có trọng số chặn trên đối log-hợp lý $-\log p_{\boldsymbol\theta}(\mathbf{x}_0)$, trong khi ODE dòng xác suất tất định cho mật độ log chính xác thông qua phép đổi biến.

<!--en:9b7f684b-->
- **Đảm bảo bao phủ mode:** Cực tiểu hóa kỳ vọng đối log-hợp lý $\mathbb{E}_p[-\log p_{\boldsymbol\theta}] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$ phạt rất nặng việc bỏ sót bất kỳ mode dữ liệu nào.

<!--en:62dbfe0d-->
::: {.slide title="Đường đi Gauss và đồng hồ log-SNR chung"}

<!--en:7dd17f06-->
[Nhiễu hóa chiều thuận và quy ước thời gian]{.kicker}

<!--en:3958f321-->
Mọi mô hình liên tục trong chương này đều nội suy giữa dữ liệu sạch tại $t = 0$ và nhiễu Gauss chuẩn tắc $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ tại $t = 1$:

<!--en:4e3aa045-->
- **Đường đi tuyến tính (mặc định của khớp dòng):** $\alpha_t = 1 - t$ và $\sigma_t = t$, di chuyển mỗi cặp huấn luyện với vận tốc có điều kiện không đổi $\dot{\mathbf{x}}_t = \boldsymbol\epsilon - \mathbf{x}_0$.

<!--en:e712d695-->
- **Đường đi bảo toàn phương sai (VP) (DDPM):** $\alpha_t^2 + \sigma_t^2 = 1$, bảo toàn phương sai đơn vị qua $T = 1{,}000$ bước thuận rời rạc.

<!--en:46f3992f-->
- **Đồng hồ log-SNR chính tắc:** $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ giảm từ $+\infty$ tại $t = 0$ xuống $-\infty$ tại $t = 1$; các bộ lấy mẫu luôn tích phân ngược từ $t = 1$ về $t = 0$.

<!--en:172b8637-->
::: {.slide title="Một kỳ vọng hậu nghiệm thống nhất bốn mục tiêu hồi quy"}

<!--en:75ce520f-->
[Cốt lõi toán học]{.kicker}

<!--en:552bed7f-->
Vì sai số bình phương đạt cực tiểu tại kỳ vọng có điều kiện theo đầu vào, việc huấn luyện trên các mục tiêu theo từng mẫu sẽ khôi phục kỳ vọng hậu nghiệm $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$:

<!--en:0c6810e1-->
- **Đồng nhất thức Tweedie:** Kỳ vọng hậu nghiệm của điểm sạch và kỳ vọng hậu nghiệm của nhiễu $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ xác định hàm điểm của mật độ biên $p_t$:
  $$\nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t) = -\frac{\hat{\boldsymbol\epsilon}(\mathbf{x}_t)}{\sigma_t}$$

<!--en:e7977c67-->
- **Tương đương mục tiêu affine:** Vì $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$, nên dự đoán điểm sạch $\hat{\mathbf{x}}_0$, nhiễu $\hat{\boldsymbol\epsilon}$, hàm điểm $\nabla \log p_t$ và vận tốc biên $\mathbf{u}_t = \dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$ đều là các phép tái tham số hóa affine của nhau.

<!--en:e8d2cc35-->
- **Tích phân ngược thời gian:** Bộ giải số ODE hoặc SDE tích phân $\mathbf{u}_t(\mathbf{x})$ từ $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ ngược về $\mathbf{x}_0$.

<!--en:9f3d2260-->
::: {.slide title="Chuyển đổi quy ước thời gian giữa các tài liệu"}

<!--en:7c962db8-->
[Đọc bài báo khuếch tán và khớp dòng]{.kicker}

<!--en:19cde150-->
Các bài báo khuếch tán đặt dữ liệu sạch tại $t = 0$, trong khi nhiều bài báo khớp dòng đảo ngược đồng hồ và đặt nhiễu tại $t = 0$:

<!--en:9dc1a6ff-->
- **Quy ước của sách (chuẩn khuếch tán):** Dữ liệu sạch nằm tại $t = 0$ ($\mathbf{x}_0$), nhiễu thuần túy nằm tại $t = 1$ ($\mathbf{x}_1 = \boldsymbol\epsilon$) và quá trình sinh tích phân từ $t = 1$ xuống $t = 0$.

<!--en:9df74f98-->
- **Quy đổi bài báo khớp dòng:** Thay thời gian $t_{\textrm{FM}}$ của họ bằng $1 - t$, ánh xạ nhiễu khởi tạo $\mathbf{x}_0^{\textrm{FM}}$ sang $\boldsymbol\epsilon$ và dữ liệu đích $\mathbf{x}_1^{\textrm{FM}}$ sang $\mathbf{x}_0$, đồng thời đổi dấu mọi vector vận tốc ($\mathbf{v}_t^{\textrm{FM}} = -\mathbf{u}_{1-t}$).

<!--en:c84ca325-->
- **Kiểm tra nhanh qua log-SNR:** Luôn xác minh xem mốc $t = 0.8$ trong bài báo ứng với SNR cao ($\lambda > 0$, chủ yếu là dữ liệu) hay SNR thấp ($\lambda < 0$, chủ yếu là nhiễu).

<!--en:7818f8e3-->
::: {.slide title="Các bài toán chuẩn xuyên suốt trong §{num:chap_diffusion}"}

<!--en:f3f40f68-->
[Nền tảng thực nghiệm]{.kicker}

<!--en:12d83417-->
Mọi khẳng định lý thuyết và lựa chọn kiến trúc đều được kiểm nghiệm trên các bài toán chuẩn có kiểm soát, nơi có sẵn nghiệm tham chiếu chính xác hoặc thước đo đặc trưng đã hiệu chuẩn:

<!--en:675e2b20-->
- **Hỗn hợp Gauss ba mode 2D (§{sec_diffusion-denoising}–§{num:sec_diffusion-integration}, §{sec_diffusion-design-space}, §{sec_diffusion-few-step}):** Trọng số $(0.5, 0.3, 0.2)$ và bề rộng $s = 0.5$, nơi mật độ chính xác, hàm điểm, kỳ vọng hậu nghiệm, vận tốc và entropy ($\approx 2.5$ nat) đều có công thức dạng đóng.

<!--en:8cfbe205-->
- **Điểm ảnh và biến tiềm ẩn Fashion-MNIST (§{sec_diffusion-images}–§{num:sec_diffusion-few-step}):** Ảnh cỡ $28 \times 28$ trên $[-1, 1]$ và biến tiềm ẩn VAE cỡ $7 \times 7 \times 4$, được đánh giá bằng khoảng cách Fréchet (FD) đối chiếu với sàn tham chiếu mẫu hữu hạn giữa hai tập ảnh thật.

<!--en:086ba720-->
- **Chuỗi token rời rạc (§{sec_diffusion-discrete}):** Các cặp lưới lượng tử hóa cỡ $32 \times 32$ và ảnh trang phục nhị phân 784 token bị làm nhiễu bằng thao tác che token $[\textrm{M}]$.

<!--en:abec5550-->
::: {.slide title="Lộ trình trong §{num:chap_diffusion}: từ khớp hàm điểm đến token"}

<!--en:123f19cf-->
[Hướng dẫn học tập]{.kicker}

<!--en:61afbee2-->
- **§§{sec_diffusion-denoising}–§{num:sec_diffusion-integration} Lý thuyết cốt lõi:** Khớp hàm điểm qua khử nhiễu, công thức Tweedie, đường đi Gauss ($\lambda_t$) và vận chuyển ngược ODE/SDE (mạng MLP đã huấn luyện khớp trọng số bộ tiên tri 2D chính xác trong phạm vi $0.004$).

<!--en:a2ad194e-->
- **§§{sec_diffusion-images}–§{num:sec_diffusion-design-space} Ảnh, bộ giải nhanh và không gian thiết kế:** U-Net + CFG ($\approx 90\%$ độ khớp lớp), bộ giải Heun và đa bước 20-NFE, ELBO liên tục ($w(\lambda) \equiv 1$) và tiền điều kiện EDM.

<!--en:1d327088-->
- **§§{sec_diffusion-latent}–§{num:sec_diffusion-discrete} Không gian tiềm ẩn, ít bước và token rời rạc:** Bộ tự mã hóa KL + DiT `adaLN-Zero` (giảm $>10\times$ FLOP), chưng cất ánh xạ dòng hai thời điểm ($2$ bước nhảy ngang $15$ bước Euler) và khuếch tán che hấp thụ ($0.17$ bpp).
