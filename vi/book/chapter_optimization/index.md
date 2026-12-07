<!--en:5ef9f633-->
# Thuật toán tối ưu hóa

<!--en:267e3a3d-->
Mọi mạng sâu trong các chương trước đều được huấn luyện theo một công thức quen thuộc – chẳng hạn SGD theo minibatch kèm động lượng $0.9$, hoặc AdamW kèm khởi động tuyến tính và suy giảm cosin (:numref:`sec_training_recipes`). Khi lượt huấn luyện phân kỳ ra `nan`, ta hạ tốc độ học; khi tiến độ chững lại, ta chỉnh lịch tốc độ học hoặc kích thước batch. Chương này mở hộp đen của bộ tối ưu để giải đáp ba câu hỏi thiết thực: yếu tố nào quyết định tốc độ học an toàn lớn nhất cũng như tốc độ hội tụ bên dưới ngưỡng đó, từng thành phần trong công thức huấn luyện hiện đại nhào nặn lại bước cập nhật ra sao, và các siêu tham số ấy phải co giãn thế nào khi mô hình cùng kích thước batch phình to?

<!--en:a1cfb999-->
Bản thân thuật toán hạ gradient ra đời trước cả máy tính hiện đại: Augustin-Louis Cauchy đề xuất nó vào năm 1847 để tính quỹ đạo hành tinh, và tới năm 1951 Herbert Robbins cùng Sutton Monro phân tích bài toán tìm nghiệm dưới các quan sát có nhiễu bằng kích thước bước giảm dần. Xuyên suốt cả bối cảnh cổ điển lẫn hiện đại, hai trở ngại căn bản luôn kìm hãm mọi bộ tối ưu dựa trên gradient:

<!--en:20853ff6-->
1. **Tính kém điều kiện (độ cong không đồng đều):** Khi bề mặt mất mát uốn cong gắt theo một số phương nhưng lại thoai thoải theo những phương khác, một tốc độ học đủ nhỏ để giữ ổn định dọc theo phương dốc nhất sẽ chỉ nhích chậm chạp một cách khổ sở dọc theo các phương thoải nhất.

<!--en:6d77785d-->
2. **Nhiễu gradient:** Vì gradient được ước lượng từ các minibatch hữu hạn thay vì toàn bộ tập dữ liệu, mỗi bước cập nhật đều mang phương sai lấy mẫu khiến chuỗi điểm lặp với kích thước bước hằng số không bao giờ đậu yên tại điểm cực tiểu.

<!--en:7f987165-->
![Hai trở ngại trên một thung lũng có độ cong theo chiều ngang lớn gấp $20$ lần chiều dọc ($\kappa = 20$). Trái: hạ gradient đi dích dắc qua lại ngang vách dốc và bò chậm dọc đáy thoải. Phải: với gradient có nhiễu và kích thước bước hằng số, các điểm lặp tiến tới vùng cực tiểu nhưng không bao giờ đậu yên mà lang thang bên trong một quả cầu nhiễu (đường elip nét đứt: hai độ lệch chuẩn).](../img/mdl-opt-two-obstacles.svg)

<!--en:2eb95fef-->
:numref:`fig_opt_two_obstacles` minh họa cả hai trở ngại trên cùng một thung lũng hai chiều. Mọi lựa chọn thiết kế trong một bộ tối ưu hiện đại đều nhắm vào một trong hai trở ngại đó thông qua ba đòn bẩy:

<!--en:02b01f48-->
* **Hướng bước đi:** Động lượng (:numref:`sec_momentum`), các phương pháp thích nghi theo từng tọa độ như Adam và AdamW (:numref:`sec_adam`) cùng các phương pháp trực giao hóa cấp ma trận như Muon (:numref:`sec_muon`) thay gradient thô bằng một hướng đã tiền điều kiện hoặc làm trơn để băng nhanh hơn dọc các thung lũng kém điều kiện.

<!--en:26068e71-->
* **Lịch kích thước bước:** Khởi động tốc độ học, suy giảm cosin hay tuyến tính và lịch khởi động – ổn định – suy giảm (WSD, :numref:`sec_scheduler`) hóa giải sự đánh đổi giữa tốc độ di chuyển nhanh ở đầu kỳ và mức nhiễu thấp ở cuối kỳ.

<!--en:52fc5741-->
* **Kích thước minibatch và mở rộng quy mô:** Kích thước batch tới hạn (:numref:`sec_batch_size`) xác định thời điểm mà việc tăng thêm cỡ minibatch ngừng giúp cắt giảm số bước tối ưu hóa, trong khi tham số hóa cập nhật cực đại ($\mu\text{P}$, :numref:`sec_scaling`) cho phép chuyển giao trực tiếp tốc độ học đã tinh chỉnh trên mô hình đại diện nhỏ sang các mạng rộng hơn rất nhiều.

<!--en:30161f0b-->
Chúng ta phát triển từng phương pháp bằng cách ghép đôi một mô hình giải tích (thung lũng bậc hai hai chiều có số điều kiện $\kappa = 20$) với các phép đo thực nghiệm có hệ thống trên hai bài chuẩn mạng nơ-ron giới thiệu ở :numref:`sec_test_models`: mạng tích chập phân loại ảnh `FashionCNN` và mô hình ngôn ngữ Transformer mức byte `TinyLM`. Cuối cùng, :numref:`sec_practice` kết hợp gọt gradient, lấy trung bình trọng số và co giãn siêu tham số thành một quy trình đầu–cuối để cấu hình và chẩn đoán các đợt huấn luyện quy mô lớn.

<!--en:4583ac54-->
Chương này giả định người đọc đã quen với gradient, trị riêng của ma trận đối xứng và thuật toán SGD theo minibatch cơ bản (:numref:`subsec_linear-regression-minibatch-sgd`). Ta trình bày gọn các bước suy dẫn tại những nơi chúng chỉ dẫn trực tiếp cho việc chọn siêu tham số, và dành các phép chứng minh toán học dài hơn cho :numref:`chap_mdl-optimization`. Danh mục tài liệu chú giải gồm giáo trình, bài báo gốc và cẩm nang thực hành được tập hợp tại :numref:`sec_optimization-further-reading`.

<!--en:544e580a-->
Thuật toán tối ưu hóa: hình học, tính ngẫu nhiên và mở rộng quy mô<br>**tính kém điều kiện · nhiễu gradient · động lượng · AdamW và Muon · lịch tốc độ học · kích thước batch tới hạn · μP**

<!--en:1ff56a59-->
::: {.slide title="Hai trở ngại giới hạn mọi bộ tối ưu học sâu"}

<!--en:acc8203e-->
[Bài toán trung tâm]{.kicker}

<!--en:b9b351be-->
- **Trở ngại 1 – Tính kém điều kiện ($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$):**
  - Trên $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4, \kappa = 20$), ổn định dọc $x_2$ khóa trần $\eta < 2/\lambda_2 = 0.5$, buộc $x_1$ chỉ co $<10\%$ mỗi bước (mất $47$ bước để đạt sai số $1\%$).

<!--en:550499f4-->
- **Trở ngại 2 – Nhiễu gradient từ minibatch ($\operatorname{tr}(\boldsymbol{\Sigma})/b$):**
  - Lấy mẫu $b$ điểm dữ liệu nhốt các điểm lặp tốc độ học hằng số bên trong một **quả cầu nhiễu** dừng có phương sai $\eta\sigma^2 / (2\lambda b)$.

<!--en:26dd0777-->
- **Luận điểm toàn chương:** Mọi đòn bẩy của bộ tối ưu hiện đại đều tấn công vào một trong hai nút thắt này.

<!--en:bdab91cc-->
::: {.slide title="Ba đòn bẩy thiết kế của công thức huấn luyện hiện đại"}

<!--en:49387932-->
[Khung kiến trúc tổng thể]{.kicker}

<!--en:80315afc-->
- **1. Hướng bước đi và tiền điều kiện (§§{sec_momentum}–§{num:sec_muon}):**
  - Thay $-\nabla f(\mathbf{x})$ bằng vận tốc động lượng ($\mathbf{v}_t$), chuẩn hóa RMS theo tọa độ (AdamW) hoặc trực giao hóa phổ ($\mathbf{U}\mathbf{V}^\top$, Muon).

<!--en:d4d47dfd-->
- **2. Lịch kích thước bước $\eta_t$ (§{sec_scheduler}):**
  - Nâng dần $\eta_t$ trong giai đoạn khởi động để lái quỹ đạo dưới trần $2/\eta_0$, giữ ngân sách di chuyển cao $B_T = \sum_t \eta_t$ rồi hạ $\eta_T \to 0$.

<!--en:347a23e7-->
- **3. Kích thước batch, mở rộng độ rộng và cơ chế bảo vệ (§§{sec_batch_size}–§{num:sec_practice}):**
  - Khớp $b$ với $b_{\text{noise}}$, chuyển giao tốc độ học qua các độ rộng bằng $\mu\text{P}$ ($\eta/m$), đồng thời bảo vệ bằng gọt chuẩn toàn cục và EMA trọng số.

<!--en:af68ee7b-->
::: {.slide title="Từ mô hình giải tích chính xác tới bài chuẩn mạng nơ-ron"}

<!--en:b7a658bf-->
[Phương pháp sư phạm]{.kicker}

<!--en:be94bbbe-->
- **Mô hình bậc hai giải tích và dữ liệu tuyến tính (§§{sec_gd}–§{num:sec_sgd}):**
  - Giải chính xác trần ổn định, giảm chấn tới hạn $\sqrt{\kappa}$ và mất mát dư $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ trên thung lũng $\kappa=20$ cùng tập dữ liệu cánh khí động NASA ($n=1{,}500, d=6$).

<!--en:8cabdac7-->
- **Hai mạng nơ-ron bổ trợ nhau (§§{sec_test_models}–§{num:sec_practice}):**
  - **`FashionCNN` ($421\text{K}$ tham số):** Phân loại ảnh nhiều epoch ($8.5$ epoch trong $2{,}000$ bước tại $b = 256$) đo độ chính xác kiểm tra.
  - **`TinyLM` ($471\text{K}$ / $3.3\text{M}$ tham số):** Transformer mức byte duyệt một lượt trên WikiText-103 (chênh lệch gradient $40\times$ giữa các tầng).

<!--en:5ce1636c-->
::: {.slide title="Lộ trình chương số §{num:chap_optimization}: các mục và bất biến cốt lõi"}

<!--en:d1861b99-->
[Bản đồ chương]{.kicker}

<!--en:6dc634f1-->
- **Nền tảng và bài chuẩn (§§{sec_gd}–§{num:sec_test_models}):**
  - Ổn định $\eta < 2/\lambda_{\max}$, ngưỡng ổn định $\lambda_{\max} \approx 2/\eta$, quả cầu nhiễu $\frac{\eta\sigma^2}{2\lambda b}$, mốc cơ sở tần suất và ngưỡng đa hạt giống $3\times$.

<!--en:46a6adb8-->
- **Các hướng đi đã tiền điều kiện (§§{sec_momentum}–§{num:sec_muon}):**
  - Động lượng $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$ ($O(\sqrt{\kappa})$), thang thời gian AdamW $\tau = \frac{1}{\eta\lambda}$ và trực giao hóa Newton–Schulz 5 bước của Muon $-\eta\mathbf{U}\mathbf{V}^\top$.

<!--en:4f271e46-->
- **Lịch tốc độ học, mở rộng quy mô và vận hành (§§{sec_scheduler}–§{num:sec_practice}):**
  - Khởi động + ngân sách WSD/cosin $B_T$, kích thước batch tới hạn $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$, tốc độ học ẩn $\mu\text{P}$ là $\eta/m$, gọt gradient ($\theta=1$) và EMA trọng số.

<!--en:223f6751-->
::: {.slide title="Cách theo dõi chương số §{num:chap_optimization} và phần toán học bổ trợ"}

<!--en:123f19cf-->
[Hướng dẫn học tập]{.kicker}

<!--en:70b0b512-->
- **Trình tự cốt lõi cho thực hành (§{sec_gd}–§{sec_adam}, §{sec_scheduler}–§{sec_batch_size}, §{sec_practice}):**
  - Nắm vững hai nút thắt (**§{sec_gd}–§{sec_sgd}**), thiết kế bài chuẩn thực nghiệm (**§{sec_test_models}**), động lượng và AdamW (**§{sec_momentum}–§{sec_adam}**), lịch tốc độ học (**§{sec_scheduler}**), kích thước batch tới hạn (**§{sec_batch_size}**) và chẩn đoán vận hành (**§{sec_practice}**).

<!--en:3da22afa-->
- **Mở rộng quy mô nâng cao và phương pháp ma trận (§{sec_muon}, §{sec_scaling}):**
  - Học **§{sec_muon} (Muon)** về hạ dốc nhất theo chuẩn phổ qua đa thức Newton–Schulz và **§{sec_scaling} (Mở rộng quy mô)** về chuyển giao tốc độ học không cần tinh chỉnh lại qua các độ rộng bằng $\mu\text{P}$.

<!--en:5b1bf5f3-->
- **Kết nối với các chương sau và phần chứng minh:**
  - `TinyLM`, bộ nạp byte WikiText-103 và khung thực nghiệm AdamW/lịch tốc độ học sẽ quay lại trong các chương về chú ý, Transformer, mô hình không gian trạng thái và hiệu năng.
  - Các suy dẫn ngắn gọn phục vụ trực tiếp việc chọn siêu tham số nằm ngay trong bài; toàn bộ chứng minh hội tụ đầy đủ và giải tích lồi nằm ở **chương số §{num:chap_mdl-optimization} (*Toán cho học sâu: tối ưu hóa*)**.

<!--en:f508964c-->
**Tiếp theo (§{sec_gd} Bề mặt mất mát và hạ gradient):** Cách độ cong theo phương và số điều kiện $\kappa = \lambda_{\max}/\lambda_{\min}$ ấn định kích thước bước ổn định cực đại cùng ngưỡng ổn định.
