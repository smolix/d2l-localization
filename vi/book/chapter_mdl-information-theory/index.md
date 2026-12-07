<!--en:e436e849-->
# Lý thuyết thông tin và phân kỳ

<!--en:6ef8edf1-->
Hầu hết các mô hình trong cuốn sách này đều được huấn luyện bằng cách cực tiểu hóa hàm mất mát entropy chéo: nó biến mục tiêu định tính là gán xác suất cao cho các kết quả quan sát được thành một hàm mục tiêu trơn cho hạ gradient. Thế nhưng con số mất mát ấy thực sự đo lường đại lượng gì? Khi một mô hình ngôn ngữ báo cáo 1.2 nat trên mỗi ký tự, giá trị đó có thể giảm thấp nhất tới mức nào, và ta đang so sánh điều gì khi thay entropy chéo bằng số hạng phạt KL của bộ tự mã hóa biến phân hay critic của mạng đối kháng sinh?

<!--en:666cb776-->
Claude Shannon đã trả lời những câu hỏi đó vào năm 1948 khi tìm hiểu xem một thông điệp có thể truyền qua đường dây nhiễu hiệu quả đến mức nào. Thước đo tính bất định của ông, *entropy*, đặt ra ngưỡng sàn cứng mà không entropy chéo của mô hình nào xuống thấp hơn được (:numref:`subsec_info_theory_basics`). Ba hệ quả của nó xuyên suốt toàn bộ học sâu. Thứ nhất, entropy chéo vượt entropy dữ liệu đúng bằng *phân kỳ KL* từ dữ liệu tới mô hình và chỉ bằng không khi hai phân phối trùng khít. Thứ hai, tổng mất mát tính theo bit của mô hình theo đúng nghĩa đen là kích thước tệp nén sai khác tối đa hai bit phụ trội, mang lại ý nghĩa vận hành trực tiếp cho perplexity của mô hình ngôn ngữ (:numref:`subsec_perplexity`). Thứ ba, các critic học từ dữ liệu chỉ cung cấp cận dưới cho phân kỳ và thông tin tương hỗ: trong học tương phản, việc nhận diện đúng một cặp khớp giữa $N$ ứng viên chỉ chứng nhận tối đa $\log N$ nat, còn các critic đối kháng yếu (:numref:`sec_gan_objectives`) có thể khiến hai phân phối rất xa nhau trông như gần nhau.

<!--en:75196a36-->
Chương này mở ra theo ba phần. Phần đầu xây dựng entropy và entropy chéo (:numref:`sec_mdl-information_theory`), rồi kết nối trực tiếp mất mát log với nén không mất mát và perplexity (:numref:`sec_mdl-coding-compression`). Phần thứ hai giải quyết một thất bại nghiêm trọng của các phân kỳ dựa trên tỷ số mật độ (:numref:`sec_mdl-divergences-distances`): bất cứ khi nào mẫu sinh từ mô hình không chồng lấp với dữ liệu, phân kỳ KL ra vô cùng còn các phân kỳ $f$ bị chặn thì bão hòa với gradient bằng không. So sánh kỳ vọng của các hàm kiểm thử trơn hoặc chi phí vận chuyển tối ưu (:numref:`sec_mdl-test-functions-transport`) giúp khôi phục gradient giàu thông tin, trong khi khớp độ dốc mật độ log (:numref:`sec_mdl-scores`) cho phép so sánh các mô hình chưa chuẩn hóa mà không cần tính hàm phân hoạch bất khả thi. Phần thứ ba nghiên cứu các cặp biến ngẫu nhiên thông qua thông tin tương hỗ, bất đẳng thức xử lý dữ liệu, bất đẳng thức Fano và nút thắt thông tin (:numref:`sec_mdl-mutual-information`), khép lại bằng các phương pháp ước lượng từ mẫu và InfoNCE (:numref:`sec_mdl-mi-estimation`); hai mục cuối này hoàn toàn độc lập ngay sau :numref:`sec_mdl-information_theory` nếu bạn muốn để dành vận chuyển tối ưu và hàm điểm tới khi đọc :numref:`chap_gans` và :numref:`chap_diffusion`.

<!--en:6168ab04-->
Chúng ta giả định bạn đọc đã quen với bất đẳng thức Jensen (:numref:`chap_mdl-optimization`), phân phối có điều kiện và ước lượng hợp lý cực đại (:numref:`chap_mdl-probability-statistics`). Mã sửa lỗi, độ phức tạp Kolmogorov và hình học thông tin được điểm qua trong :numref:`sec_mdl-information-theory-further-reading`.

<!--en:bb63df72-->
Lý thuyết thông tin và phân kỳ<br>**entropy · entropy chéo · mã hóa nguồn · phân kỳ f · vận chuyển tối ưu · hàm điểm · thông tin tương hỗ**

<!--en:a1b635eb-->
::: {.slide title="Vì sao ta huấn luyện mô hình bằng entropy chéo?"}

<!--en:d19f72f6-->
[Câu hỏi trọng tâm của chương số §{num:chap_mdl-information-theory}]{.kicker}

<!--en:4220ee9e-->
- **Con số mất mát đo điều gì?** Mọi mất mát entropy chéo đều tách thành ngưỡng sàn dữ liệu không giảm được cộng với độ lệch phân kỳ không âm: $\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q) \ge H(P)$.

<!--en:f8366967-->
- **Vì sao mất mát log chính là kích thước tệp?** Mã hóa số học nén $n$ ký hiệu theo $q(x_i \mid x_{<i})$ thành $n\,\textrm{CE}_2(P, Q) + 2$ bit.

<!--en:0ba6ec15-->
- **Làm gì khi KL bùng nổ?** Vận chuyển tối ưu ($W_1$), MMD hạt nhân và khớp hàm điểm so sánh các phân phối chỉ từ mẫu hoặc độ dốc mật độ log.

<!--en:7eb76565-->
::: {.slide title="Ba định lý cốt lõi mọi người làm thực hành cần nắm"}

<!--en:787799c2-->
[Các trụ cột toán học cốt lõi]{.kicker}

<!--en:5e149f89-->
- **Bất đẳng thức Gibbs (§{sec_mdl-information_theory}):** $D_{\textrm{KL}}(P \| Q) \ge 0$ ($= 0 \iff P = Q$), nên không bộ phân loại nào vượt qua được entropy nhãn có điều kiện $H(Y \mid X)$.

<!--en:5c3a99c4-->
- **Mã hóa nguồn (§{sec_mdl-coding-compression}):** Bất đẳng thức Kraft ($\sum_i 2^{-\ell_i} \le 1$) và mã hóa số học biến mọi LLM nhân quả thành bộ nén không mất mát.

<!--en:efa94483-->
- **Critic biến phân (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-mi-estimation}):** $f$-GAN và InfoNCE chặn dưới các phân kỳ và MI từ mẫu; cận InfoNCE không vượt quá $\log N$ nat với kích thước batch $N$.

<!--en:6045bd7e-->
::: {.slide title="Lộ trình chương số §{num:chap_mdl-information-theory}: bảy mục gắn kết"}

<!--en:00be04d1-->
[Cấu trúc chương]{.kicker}

<!--en:466fc526-->
- **Nhánh 1: mất mát log, mã hóa và perplexity (§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}):** Lượng tin bất ngờ, entropy Shannon, ngưỡng sàn Gibbs, làm mượt nhãn, chưng cất, bất đẳng thức Kraft, mã hóa số học, MDL, AEP và perplexity.

<!--en:c2ba23fe-->
- **Nhánh 2: phân kỳ, vận chuyển và hàm điểm (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}):** Phân kỳ $f$, bất đẳng thức Pinsker, $f$-GAN, IPM, MMD hạt nhân, Wasserstein $W_1$, OT Sinkhorn, đồng nhất thức Stein, khớp hàm điểm và KSD.

<!--en:69a456db-->
- **Nhánh 3: sự phụ thuộc và các cận tương phản (§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}):** Thông tin tương hỗ, DPI, bất đẳng thức Fano, nút thắt thông tin, láng giềng KSG, trần McAllester–Stratos và InfoNCE.

<!--en:c98d44c1-->
::: {.slide title="Chọn phép so sánh phân phối theo hình thức truy cập"}

<!--en:34675d55-->
[Hướng dẫn quyết định thực hành]{.kicker}

<!--en:03a980b7-->
- **Mật độ đã chuẩn hóa $q_{\boldsymbol{\theta}}(\mathbf{x}) > 0$:** Cực tiểu hóa **KL thuận** $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ qua hợp lý cực đại (bao phủ đỉnh).

<!--en:98fc89e4-->
- **Mục tiêu chưa chuẩn hóa $\tilde{p}(\mathbf{z}, \mathbf{x})$ với $q_{\boldsymbol{\theta}}$ tính được:** Cực tiểu hóa **KL nghịch** $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$ qua suy luận biến phân / ELBO (tìm kiếm đỉnh).

<!--en:c8340f17-->
- **Bộ sinh mẫu ẩn hoặc EBM:** Dùng **MMD hạt nhân** / **Wasserstein $W_1$** khi chỉ có mẫu sinh, hoặc **phân kỳ Fisher** / **KSD** khi chỉ tính được hàm điểm $-\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}$.

<!--en:0abd062d-->
::: {.slide title="Các bài toán chuẩn xuyên suốt và lộ trình đọc"}

<!--en:2aa2f8db-->
[Cách theo dõi chương này]{.kicker}

<!--en:8e50e6b0-->
Mọi cận lý thuyết trong chương đều được kiểm chứng trên các bài toán chuẩn cụ thể, tái lập được:

<!--en:7076359f-->
- **Bài toán chuẩn rời rạc:** Nguồn lũy thừa nhị phân $(\tfrac12, \tfrac14, \tfrac18, \tfrac18)$, cặp bất đối xứng $P = (0.6, 0.3, 0.1)$ so với $Q = (0.2, 0.5, 0.3)$, kênh lật bit ($\delta = 0.1$) và nén mức ký tự tác phẩm *The Time Machine*.

<!--en:3fb67706-->
- **Bài toán chuẩn liên tục:** Cặp phân phối Gauss dịch tâm và đổi phương sai $\mathcal{N}(0, 1)$ so với $\mathcal{N}(d, \sigma^2)$, hỗn hợp Gauss hai đỉnh (tỷ lệ $70/30$) và cặp Gauss hai biến tương quan tại $\rho = 0.9$ cùng $\rho = 0.99$.

<!--en:832e47e3-->
- **Ba lộ trình độc lập:**
  1. **Mất mát log và mô hình ngôn ngữ (§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}):** Đọc liền mạch cho học có giám sát và perplexity.
  2. **So sánh trong mô hình sinh (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}):** Nền tảng thiết yếu cho GAN, khớp dòng và mô hình khuếch tán.
  3. **Sự phụ thuộc và học tương phản (§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}):** Tự khép kín sau §{sec_mdl-information_theory}; đọc trực tiếp cho VAE, SimCLR và CLIP.
