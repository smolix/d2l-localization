<!--en:42325983-->
# Xác suất và học thống kê

<!--en:cb182177-->
Xuyên suốt phần chính của cuốn sách, chúng ta huấn luyện các mô hình hồi quy bằng sai số bình phương và các bộ phân loại bằng entropy chéo (:numref:`sec_linear_regression`, :numref:`sec_softmax`), báo cáo độ chính xác trên những tập kiểm tra hữu hạn, rồi chọn mô hình bằng cách so sánh điểm kiểm định (:numref:`sec_generalization_basics`). Mỗi bước như vậy đều rút ra suy luận từ một mẫu hữu hạn. Hãy xét một đồng xu tung $13$ lần ra mặt ngửa $9$ lần: tỷ lệ thực nghiệm của nó là $9/13 \approx 0.69$, thế nhưng ngay cả một đồng xu cân bằng cũng cho ít nhất chín mặt ngửa với xác suất hơn một phần tám. Độ chính xác kiểm tra chính là đồng xu ấy được tung một lần trên từng mẫu kiểm tra, và chương này xây dựng nền tảng toán học giải thích khi nào các mẫu hữu hạn nâng đỡ được kết luận đáng tin cậy và khi nào chúng đánh lừa ta.

<!--en:529dfcd4-->
Để phân định rõ độ bất định của mẫu, ta dựa trên bốn khái niệm tách biệt: một *phân phối* mô tả cách kết quả biến thiên; một *ước lượng* ánh xạ mẫu quan sát thành con số, có độ phân tán qua các mẫu giả định khác hẳn với một *phân phối hậu nghiệm* lấy điều kiện trên mẫu duy nhất đang có trước mắt; và một *cận khái quát* chứng nhận khi nào lỗi thấp trên mẫu hữu hạn bảo đảm lỗi thấp trên dữ liệu mới.

<!--en:1003eeff-->
Ta lần lượt đi qua bốn khái niệm này theo đúng thứ tự. Trước hết, ta thiết lập hàm mật độ liên tục (:numref:`sec_mdl-random_variables`), phân phối đồng thời cùng phép biến đổi ma trận Jacobi (:numref:`sec_mdl-joint-distributions`), các phân phối có tên thông dụng (:numref:`sec_mdl-distributions`) và sự thống nhất của chúng trong họ phân phối mũ (:numref:`sec_mdl-exponential-family`) – lời giải thích vì sao hồi quy tuyến tính, logistic và softmax đều chia sẻ chung dạng gradient "dự đoán trừ quan sát". Tiếp theo, :numref:`sec_mdl-statistics` phát triển thanh sai số, kiểm định giả thuyết, khoảng tin cậy và bootstrap, trong khi :numref:`sec_mdl-maximum_likelihood` dẫn xuất các hàm mất mát huấn luyện từ nguyên lý hợp lý cực đại và gắn phương sai tham số với độ cong Fisher. Các biến ẩn tạo động lực cho cận dưới bằng chứng cùng thuật toán cực đại hóa kỳ vọng (:numref:`sec_mdl-latent-em-elbo`), nối tiếp bởi các xấp xỉ Laplace, Monte Carlo, Monte Carlo chuỗi Markov và biến phân khi phân phối hậu nghiệm không có dạng đóng (:numref:`sec_mdl-bayesian-computation`). Cuối cùng, :numref:`sec_mdl-concentration-generalization` chứng minh các cận đuôi mẫu hữu hạn và hiện tượng tập trung trên vỏ cầu nhiều chiều, :numref:`sec_mdl-generalization-bounds` mở rộng chúng sang hội tụ đều hậu tuyển chọn (:numref:`chap_classification_generalization`), còn :numref:`sec_mdl-naive_bayes` đưa các phân phối, kỹ thuật làm trơn và hiệu chuẩn vào bài toán phân loại ảnh thực tế.

<!--en:97b2c763-->
Bạn đọc đã quen với :numref:`sec_prob` có thể đọc lướt phần đại số mômen mở đầu, đồng thời có thể bỏ qua :numref:`sec_mdl-bayesian-computation` và :numref:`sec_mdl-naive_bayes` trong lần đọc đầu mà không làm đứt mạch các chương sau. Toàn bộ lý thuyết entropy và phân kỳ được phát triển tiếp trong :numref:`chap_mdl-information-theory`, còn lý thuyết độ đo, chuỗi thời gian và các mở rộng phi tham số được điểm qua trong :numref:`sec_mdl-probability-statistics-further-reading`.

<!--en:cc62f985-->
Xác suất và học thống kê: nền tảng suy luận dưới sự bất định<br>**mật độ và ma trận Jacobi · họ phân phối mũ · ước lượng và kiểm định · MLE và ELBO · tính toán Bayes · tập trung và khái quát hóa**

<!--en:08c18ba1-->
::: {.slide title="Vì sao học sâu cần nền tảng thống kê"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:8d7c7f89-->
- **Đồng xu minh họa ($9$ ngửa trong $13$ lần tung):** $\hat{\theta} = 9/13 \approx 0.692$, nhưng một đồng xu cân bằng ($\theta = 0.5$) vẫn cho $\ge 9$ mặt ngửa trong $13.3\%$ số lần, giống hệt độ chính xác kiểm tra trên tập tách riêng hữu hạn.

<!--en:94bc2259-->
- **Suy luận thuận so với suy luận ngược:** *Xác suất* (§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}) đi từ mô hình đã biết sang tần suất kết quả; *thống kê* (§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation}) đi ngược từ dữ liệu hữu hạn về các ước lượng, thanh sai số và phân phối hậu nghiệm.

<!--en:f4b9d48f-->
- **Đảm bảo hậu tuyển chọn (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-generalization-bounds}):** Chọn mô hình tốt nhất qua nhiều lượt kiểm định thực chất là kiểm định bội trá hình và đòi hỏi các cận hội tụ đều.

<!--en:2246f51c-->
::: {.slide title="Bốn trụ cột của học xác suất"}

<!--en:00be04d1-->
[Kiến trúc chương]{.kicker}

<!--en:499c9244-->
- **1. Phân phối và dạng thống nhất (§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}):** Hàm mật độ, ma trận Jacobi, các phân phối có tên và họ phân phối mũ $h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})}$.

<!--en:ab9f460e-->
- **2. Ước lượng, kiểm định và hợp lý (§{sec_mdl-statistics}–§{num:sec_mdl-maximum_likelihood}):** Đánh đổi độ chệch–phương sai, trị số $p$, khoảng tin cậy, MLE như phép chiếu KL và thông tin Fisher.

<!--en:f71e27f4-->
- **3. Mô hình biến tiềm ẩn và hậu nghiệm (§{sec_mdl-latent-em-elbo}–§{num:sec_mdl-bayesian-computation}):** Hàm hợp lý biên $\log p(\mathbf{x})$, bất đẳng thức Jensen, ELBO, EM, xấp xỉ Laplace, VI và MCMC.

<!--en:374da574-->
- **4. Tập trung và khái quát hóa (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes}):** Cận Chernoff/Hoeffding, hình học vỏ cầu chiều cao $d$, độ phức tạp Rademacher và Bayes ngây thơ.

<!--en:4311b0a9-->
::: {.slide title="Lộ trình: từ phân phối tới hậu nghiệm (§{sec_mdl-random_variables}–§{num:sec_mdl-bayesian-computation})"}

<!--en:d623abd2-->
[Hướng dẫn các mục (phần I)]{.kicker}

<!--en:e65eaf49-->
- **§{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions} (giải tích liên tục):** $F'(x) = p(x)$, lấy mẫu biến đổi ngược $X = F^{-1}(U)$, luật Eve và hệ số co giãn thể tích Jacobi $|\det J_g|^{-1}$.

<!--en:3b5ddc86-->
- **§{sec_mdl-distributions}–§{num:sec_mdl-exponential-family} (danh mục phân phối và họ phân phối mũ):** Giới hạn nhị thức sang Poisson và CLT, điều kiện hóa Gauss qua phần bù Schur, đạo hàm của hàm log phân hoạch $\nabla A = \mathbb{E}[T]$ và cập nhật liên hợp.

<!--en:baaec0ef-->
- **§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation} (suy luận và biến tiềm ẩn):** $\mathrm{MSE} = \mathrm{Bias}^2 + \mathrm{Var}$, kiểm định ghép cặp, bootstrap, độ cong Fisher $nI(\theta)$, EM qua ELBO và hậu nghiệm MCMC/VI.

<!--en:a3fcca6b-->
::: {.slide title="Lộ trình: đảm bảo lý thuyết và tổng hợp (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes})"}

<!--en:1bfcc6b1-->
[Hướng dẫn các mục (phần II)]{.kicker}

<!--en:f75f0a61-->
- **§{sec_mdl-concentration-generalization} bất đẳng thức tập trung:** Nâng cấp cận $1/(n\varepsilon^2)$ của Chebyshev lên suy giảm mũ $\exp(-2n\varepsilon^2)$ nhờ Chernoff/Hoeffding và chứng minh vì sao phân phối Gauss chiều cao $d$ tập trung trên vỏ cầu mỏng bán kính $\sqrt{d}$.

<!--en:0a4c09c1-->
- **§{sec_mdl-generalization-bounds} cận khái quát:** Chặn lỗi khái quát trường hợp xấu nhất $\sup_{h \in \mathcal{H}} |R(h) - \hat{R}_n(h)|$ xuyên suốt quá trình tìm kiếm mô hình qua cận hợp, độ phức tạp Rademacher và hiện tượng quá khớp lành tính.

<!--en:72e02ec4-->
- **§{sec_mdl-naive_bayes} bộ phân loại Bayes ngây thơ:** Kết hợp hàm hợp lý hạng mục/Bernoulli cùng làm trơn cộng một Laplace thành bộ phân loại ảnh sinh đầu–cuối.

<!--en:c8eafc5f-->
::: {.slide title="Cách định hướng trong §{num:chap_mdl-probability-statistics}"}

<!--en:123f19cf-->
[Hướng dẫn học tập]{.kicker}

<!--en:988773de-->
- **Trục lý thuyết cốt lõi:** Đọc lần lượt **§{sec_mdl-random_variables}–§{num:sec_mdl-maximum_likelihood}** để thấy cách mật độ liên tục và họ phân phối mũ thống nhất mọi hàm mất mát có giám sát cùng các thanh sai số thống kê trong phần chính.

<!--en:6ec8a3b2-->
- **Lộ trình rút gọn:** Nếu đã nắm vững §{sec_prob} (xác suất rời rạc cơ sở), hãy lướt nhanh đại số mômen cơ bản ở §{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions} và tập trung vào lấy mẫu biến đổi ngược, luật Eve, định thức Jacobi cùng phép lấy điều kiện Gauss.

<!--en:9024af89-->
- **Chuyên đề nâng cao độc lập:** **§{sec_mdl-bayesian-computation} (tính toán Bayes)** và **§{sec_mdl-naive_bayes} (Bayes ngây thơ)** được trình bày khép kín và có thể bỏ qua ở lượt đọc đầu mà không ảnh hưởng tới các phần sau.

<!--en:d64cd66b-->
- **Liên kết với các chương toán khác:** Phổ đại số tuyến tính và tính xác định dương lấy từ **§{num:chap_mdl-linear-algebra}**, ma trận Jacobi nhiều biến và tính lồi lấy từ **§{num:chap_mdl-calculus}–§{num:chap_mdl-optimization}**, còn lý thuyết đầy đủ về entropy/KL tiếp nối ở **§{num:chap_mdl-information-theory}**.

<!--en:c9e005f9-->
**Tiếp theo (§{sec_mdl-random_variables} biến ngẫu nhiên):** Vì sao biến liên tục có xác suất tại từng điểm bằng không, hàm mật độ và CDF liên hệ qua $F'(x) = p(x)$ như thế nào, và vì sao đuôi nặng phá vỡ trung bình mẫu.
