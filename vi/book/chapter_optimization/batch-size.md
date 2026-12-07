<!--en:cadd2e6d-->
# Kích thước batch

<!--en:2bacf06e-->
Trong thực tế, kích thước minibatch $b$ thường được chọn sao cho lấp đầy bộ nhớ thiết bị tăng tốc rồi giữ nguyên không đụng tới nữa. Thế nhưng ngay khi mở rộng huấn luyện ra nhiều GPU, hoặc cân đối giữa thời gian chạy thực tế trên đồng hồ và tổng chi phí tính toán FLOP, ta lập tức đối mặt với một câu hỏi cốt lõi: nếu nhân đôi kích thước minibatch $b$ (nhân đôi khối lượng tính toán song song ở mỗi bước), liệu lượt chạy có chạm mức mất mát mục tiêu chỉ với một nửa số bước hay không?

<!--en:169b74b1-->
Trong :numref:`sec_sgd`, ta đã thấy một minibatch gồm $b$ mẫu làm giảm phương sai lấy mẫu của gradient xuống còn $\operatorname{tr}(\boldsymbol{\Sigma})/b$. Điều này dẫn tới hai chế độ vận hành tách biệt:

<!--en:62d29a2a-->
1. **Chế độ batch nhỏ (nhiễu chi phối):** Khi nhiễu lấy mẫu lớn hơn gradient thực, nhân đôi $b$ sẽ cắt một nửa phương sai nhiễu, cho phép dùng tốc độ học lớn hơn để giảm một nửa số bước cần thiết $S(b)$ trong khi giữ nguyên tổng số mẫu phải xử lý $E(b) = b\,S(b)$ (*mở rộng tuyến tính hoàn hảo*).

<!--en:1c4d282c-->
2. **Chế độ batch lớn (độ cong chi phối):** Một khi $b$ đã đủ lớn để gradient minibatch xấp xỉ sát gradient toàn tập, việc tiếp tục tăng $b$ chỉ giúp giảm rất ít số bước $S(b)$ trong khi làm tổng chi phí dữ liệu và tính toán $E(b)$ phình lên tuyến tính.

<!--en:754e990d-->
:citet:`McCandlish.Kaplan.Amodei.ea.2018` chỉ ra rằng ranh giới chuyển tiếp giữa hai chế độ này nằm tại **kích thước batch tới hạn** $b_{\text{crit}}$, đại lượng do **thang nhiễu gradient** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ dự báo. Trong mục này, chúng ta xây dựng ước lượng hai cỡ batch cho $b_{\text{noise}}$, suy ra đường biên đánh đổi giữa số bước và lượng dữ liệu cùng quy tắc co giãn tốc độ học cho SGD ($\eta \propto b$) và Adam ($\eta \propto \sqrt{b}$), rồi kiểm chứng cả hai dự đoán trên `TinyLM` và `FashionCNN`.

<!--en:0bfe3da5-->
## Thang nhiễu gradient

<!--en:dd283bf6-->
### Tín hiệu, nhiễu và ước lượng hai cỡ batch

<!--en:a7bb4e29-->
Gọi $\nabla f(\mathbf{x})$ là gradient chính xác trên toàn tập dữ liệu và $\hat{\mathbf{g}}_b$ là gradient minibatch lấy trung bình trên $b$ mẫu độc lập có ma trận hiệp phương sai gradient từng mẫu là $\boldsymbol{\Sigma}$. Vì $\mathbb{E}[\hat{\mathbf{g}}_b] = \nabla f$ và $\mathbb{E}[\|\hat{\mathbf{g}}_b - \nabla f\|^2] = \operatorname{tr}(\boldsymbol{\Sigma})/b$, kỳ vọng bình phương chuẩn của gradient minibatch tách thành tổng của công suất tín hiệu $\|\nabla f\|^2$ và công suất nhiễu $\operatorname{tr}(\boldsymbol{\Sigma})/b$:

<!--en:d8fc180b-->
Công suất tín hiệu và công suất nhiễu cân bằng nhau tại **thang nhiễu gradient đơn giản** :cite:`McCandlish.Kaplan.Amodei.ea.2018`:

<!--en:c165652c-->
Ta có thể ước lượng đồng thời cả $\operatorname{tr}\boldsymbol{\Sigma}$ lẫn $\|\nabla f\|^2$ mà không cần quét hết tập dữ liệu bằng cách đo trung bình bình phương chuẩn gradient $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ tại hai kích thước batch $b_{\text{s}} < b_{\text{l}}$ rồi giải hệ tuyến tính hai ẩn từ :eqref:`eq_sqnorm-bias`:

<!--en:829be3bc-->
Trước hết ta nạp WikiText-103 và Fashion-MNIST lên thiết bị tăng tốc rồi định nghĩa hai hàm lấy mẫu minibatch ngẫu nhiên `sample_fashion(b)` và `sample_lm(b)`:

<!--en:395800a5-->
Sử dụng hai bộ lấy mẫu này, ta lưu hàm phụ trợ entropy chéo `ce_loss`, hàm tính bình phương chuẩn gradient toàn mô hình `grad_sq_norm` và ước lượng hai cỡ batch `noise_scale` vào `d2l`:

<!--en:4249b65b-->
Bây giờ ta tính `noise_scale` trên `TinyLM` ($b_{\text{s}} = 8, b_{\text{l}} = 256$) ngay lúc khởi tạo và đo lại sau $500$ bước huấn luyện bằng Adam ($\eta = 3 \times 10^{-3}$):

<!--en:1fd356fa-->
Liệu thang nhiễu của mạng tích chập trên dữ liệu ảnh có tăng lên theo cùng kiểu đó không? Ta lặp lại phép đo trên `FashionCNN` với cấu hình mặc định $b_{\text{s}} = 16$ và $b_{\text{l}} = 2{,}048$ ảnh tại thời điểm khởi tạo và sau $200$ bước Adam ($\eta = 0.004$ – tốc độ học mà phép quét dưới đây sử dụng tại $b = 256$):

<!--en:9c4ab989-->
Trên `TinyLM` lúc mới khởi tạo, mọi cửa sổ văn bản đều đòi hỏi cùng một phép hiệu chỉnh tần suất đơn âm thô như nhau, nên tín hiệu $\|\nabla f\|^2$ rất lớn và $b_{\text{noise}} \approx 2$ chuỗi. Một khi thống kê byte phổ biến đã học xong (tới bước $500$), $\|\nabla f\|^2$ sụt mạnh trong khi phương sai giữa các chuỗi $\operatorname{tr}\boldsymbol{\Sigma}$ vẫn tồn tại, khiến $b_{\text{noise}}$ tăng vọt hơn mười lần lên mức $\sim 50\text{--}150$ chuỗi.

<!--en:47ce57dd-->
`FashionCNN` lại vận hành khác hẳn. Mười lớp đối tượng của nó cân bằng nhau, nên một mạng chưa huấn luyện không tìm thấy hướng điều chỉnh chung nào mà mọi bức ảnh đều đồng thuận, khiến thang nhiễu nằm sẵn ở cỡ $100$ ảnh ngay từ bước đầu tiên. Xuyên suốt $200$ bước sau đó, giá trị ước lượng xê dịch chưa tới hai lần theo chiều tăng hoặc giảm tùy lượt chạy và vẫn giữ ở cỡ $100$ ảnh.

<!--en:5183c8d4-->
## Kích thước batch, hiệu quả bước đi và co giãn tốc độ học

<!--en:33ca62ec-->
### Kích thước bước tối ưu và đường biên hiệu quả

<!--en:c4201e54-->
Lấy kỳ vọng hai vế của cận giảm $L$-trơn $f(\mathbf{x} - \eta\hat{\mathbf{g}}_b) - f(\mathbf{x}) \le -\eta\nabla f^\top \hat{\mathbf{g}}_b + \frac{L}{2}\eta^2\|\hat{\mathbf{g}}_b\|^2$ rồi thay :eqref:`eq_sqnorm-bias` vào cho ta

<!--en:9dfd9547-->
Cực tiểu hóa vế phải theo $\eta$ thu được kích thước bước tối ưu $\eta_{\text{opt}}(b)$ cùng mức giảm mất mát bảo đảm sau một bước:

<!--en:2485581c-->
*(Nếu thay cận trơn vô hướng $L\mathbf{I}$ bằng ma trận Hesse cục bộ $\mathbf{H}$, ta thu được biểu thức y hệt với thang nhiễu có trọng số độ cong $\operatorname{tr}(\mathbf{H}\boldsymbol{\Sigma}) / (\nabla f^\top\mathbf{H}\nabla f)$ :cite:`McCandlish.Kaplan.Amodei.ea.2018`, mà $b_{\text{noise}}$ trong :eqref:`eq_noise-scale` chính là đại lượng xấp xỉ không cần tính ma trận Hesse.)*

<!--en:b16a653f-->
Vì mỗi bước đi ở kích thước batch $b$ tạo ra phần tiến triển bằng $(1 + b_{\text{noise}}/b)^{-1}$ so với một bước gradient chính xác toàn tập, để chạm tới mức mất mát mục tiêu vốn cần $S_{\min}$ bước toàn tập, ta phải tốn $S(b)$ bước cập nhật và tổng cộng $E(b) = b\,S(b)$ mẫu huấn luyện:

<!--en:9f953a45-->
trong đó $E_{\min} = b_{\text{noise}} S_{\min}$ là ngân sách dữ liệu tối thiểu đạt được ở giới hạn batch nhỏ $b \ll b_{\text{noise}}$. Ngay tại **kích thước batch tới hạn** $b_{\text{crit}} = b_{\text{noise}}$, cả số bước cập nhật lẫn tổng số mẫu xử lý đều bằng đúng hai lần mức tối thiểu lý thuyết ($S = 2S_{\min}, E = 2E_{\min}$), đánh dấu điểm gối của đường biên Pareto $((E/E_{\min} - 1)(S/S_{\min} - 1) = 1$).

<!--en:f2fe8d67-->
### Co giãn tốc độ học tuyến tính so với căn bậc hai

<!--en:dcf4be1b-->
Khi tăng kích thước batch từ $b_0$ lên $b$ trong chế độ nhiễu chi phối ($b_0, b \ll b_{\text{noise}}$), tốc độ học $\eta$ phải co giãn theo quy luật nào?

<!--en:2d22cced-->
* **SGD và động lượng (co giãn tuyến tính):** Từ :eqref:`eq_best-step`, khi $b \ll b_{\text{noise}}$ thì $\eta_{\text{opt}}(b) \approx \frac{b}{L b_{\text{noise}}} \propto b$. Nói cách khác, $k$ bước kích thước $\eta_0$ với cỡ batch $b_0$ tương đương một bước kích thước $k\eta_0$ với cỡ batch $k b_0$ đồng thời bảo toàn sàn nhiễu dừng $\propto \eta / b$ :cite:`Goyal.Dollar.Girshick.ea.2017,Smith.Kindermans.Ying.ea.2018`.

<!--en:720c7ef6-->
* **Adam và AdamW (co giãn căn bậc hai):** Trong chế độ nhiễu chi phối, xét một tọa độ có gradient mang kỳ vọng $\bar{g}$ và độ lệch chuẩn $\sigma / \sqrt{b}$; Adam chuẩn hóa gradient theo thang RMS $\sqrt{\hat{v}_t} \approx \sigma / \sqrt{b}$, tạo ra độ trôi một bước $-\eta(\sqrt{b}/\sigma)\bar{g}$ kèm nhiễu bước $-\eta z$ ($z \sim \mathcal{N}(0, 1)$). Vì bản thân mẫu số $\sigma/\sqrt{b}$ đã nhân sẵn một thừa số $\sqrt{b/b_0}$, muốn khớp đồng thời cả tổng độ trôi lẫn phương sai tích lũy của $k = b/b_0$ bước nhỏ chỉ bằng một bước lớn duy nhất, ta phải co giãn $\eta$ theo $\sqrt{b/b_0}$ :cite:`Malladi.Lyu.Panigrahi.ea.2022`:

<!--en:8470d842-->
Một khi $b$ vượt qua $b_{\text{crit}}$, nhiễu gradient không còn áp đảo mẫu số nữa và tốc độ học tối ưu bão hòa tại giới hạn độ cong tất định thay vì tiếp tục tăng mãi theo $b$ :cite:`Shallue.Lee.Antognini.ea.2019`.

<!--en:62c64e47-->
## Kiểm chứng thực nghiệm: số bước tới mục tiêu và quy tắc co giãn

<!--en:9e42aae0-->
Để đo số bước $S(b)$ cần thiết nhằm chạm một ngưỡng mất mát kiểm định cố định, trước hết ta định nghĩa `eval_loss` để tính `ce_loss` trên các tensor kiểm định theo từng khúc $4{,}096$ mẫu:

<!--en:85cfdc94-->
Hàm khung dừng sớm `train_to_target` kiểm tra `eval_loss` sau mỗi `eval_every` bước bên trong `d2l.train_steps` và trả về số bước tại thời điểm chạm `target` (hoặc trả về `inf` nếu chạy hết `max_steps`):

<!--en:e0019e25-->
Trước tiên ta chạy `train_to_target` trên `TinyLM` (mất mát kiểm định mục tiêu $1.9$ nat/byte) qua các cỡ batch $b \in \{4, 16, 64, 256\}$ chuỗi từ cùng bộ trọng số khởi tạo, co giãn tốc độ học Adam theo công thức $\eta = 0.003\sqrt{b / 64}$:

<!--en:6937fccb-->
Ta lặp lại phép quét số bước tới mục tiêu trên `FashionCNN` (mất mát mục tiêu $0.35$) qua $b \in \{8, 32, 128, 512, 2048\}$ ảnh, co giãn $\eta = 0.004\sqrt{\min(b, 512)/256}$ cho tới mốc $b = 512$:

<!--en:ab6caecc-->
Vì $S(b) = S_{\min}(1 + b_{\text{crit}}/b)$ là hàm bậc nhất theo $1/b$, hàm `fit_steps` trích xuất trực tiếp sàn bước tiệm cận $S_{\min}$ và kích thước batch tới hạn thực nghiệm $b_{\text{crit}}$ cho cả hai mô hình bằng bình phương tối thiểu có trọng số:

<!--en:e9818edb-->
Chuẩn hóa tổng số mẫu $E(b) = b\,S(b)$ của mỗi lượt chạy theo $E_{\min} = b_{\text{crit}} S_{\min}$ và chuẩn hóa số bước theo $S_{\min}$ cho phép đặt cả hai mô hình lên cùng đường biên Pareto phổ quát :eqref:`eq_steps-examples`:

<!--en:f7017527-->
Cả hai kiến trúc đều bám sát đường cong phổ quát $(E/E_{\min} - 1)(S/S_{\min} - 1) = 1$ (những điểm nằm gần $E = E_{\min}$ rơi vào nhánh vách dựng đứng của đường cong, nơi một sai số đo số bước rất nhỏ cũng đẩy điểm dịch lên hay tụt xuống một quãng dài), với kích thước batch tới hạn khớp được là $b_{\text{crit}} \sim 100$ chuỗi cho `TinyLM` và $b_{\text{crit}} \sim 200\text{--}400$ ảnh cho `FashionCNN`. Đối với `TinyLM`, giá trị khớp này phù hợp chặt với ước lượng hai cỡ batch $b_{\text{noise}}$ đo ở trên (nhỉnh dưới $100$ chuỗi). Đối với `FashionCNN`, giá trị thực nghiệm gấp từ hai đến bốn lần con số ước lượng khoảng $100$ ảnh. Thang nhiễu đơn giản bỏ qua ma trận độ cong nên chỉ cho biết đúng bậc độ lớn của $b_{\text{crit}}$ chứ không ấn định chính xác con số tuyệt đối.

<!--en:dbd79c7e-->
Cuối cùng, ta kiểm chứng trực tiếp quy tắc co giãn tốc độ học tuyến tính ($\eta \propto b$) so với căn bậc hai ($\eta \propto \sqrt{b}$) trong :eqref:`eq_lr-rules` trên `FashionCNN` với ngân sách dữ liệu cố định là $12{,}800$ ảnh ($1/5$ epoch). Hàm phụ trợ `final_loss_at` chạy `d2l.lr_sweep` trong `num_examples // b` bước tại cỡ batch `b` và trả về mất mát cuối kỳ lấy trung bình trên một phần tư chặng cuối của mỗi lượt chạy:

<!--en:898e4ff2-->
Dưới SGD kèm động lượng ($\beta = 0.9$), việc tăng kích thước batch gấp $8\times$ từ $b = 8$ lên $b = 64$ trên lưới `sgd_lrs` làm dịch điểm tốc độ học tối ưu sang phải từ $4\text{--}8\times$ (tại $b = 64$, mất mát cuối gần như phẳng giữa $\eta = 0.05$ và $0.1$):

<!--en:cf749ca5-->
Ngược lại, tăng kích thước batch gấp $64\times$ từ $b = 2$ lên $b = 128$ dưới Adam trên lưới `adam_lrs` chỉ làm dịch tốc độ học tối ưu khoảng $4\text{--}8\times$ (tức từ $2$ đến $3$ nấc lưới nhân $2\times$), khớp với $\sqrt{64} = 8\times$ chứ không phải $64\times$:

<!--en:439f8d23-->
### Quy trình thực hành để chọn kích thước batch

<!--en:de13f5a4-->
1. **Bão hòa năng lực số học phần cứng trước tiên:** Hãy tăng $b$ ít nhất cho tới khi thời gian thực thi mỗi bước bắt đầu tăng tuyến tính theo $b$ (:numref:`sec_sgd`).

<!--en:23ea1577-->
2. **Ước lượng $b_{\text{noise}}$ sau giai đoạn khởi động:** Hãy đo `noise_scale` sau đợt sụt giảm mất mát ban đầu (chẳng hạn sau vài trăm bước huấn luyện), bởi $b_{\text{noise}}$ có thể xuất phát rất nhỏ lúc mới khởi tạo rồi tăng thêm $1\text{--}2$ bậc độ lớn trong quá trình học giống như trên `TinyLM` (đây cũng là lý do các đợt tiền huấn luyện lớn như GPT-3 :cite:`brown2020language` dùng lịch tăng dần kích thước batch).

<!--en:e9f0228a-->
3. **Đặt $b$ tương quan với $b_{\text{crit}} \approx b_{\text{noise}}$:** Khi chi phí tính toán hoặc lượng dữ liệu là nút thắt cổ chai, hãy chọn $b \lesssim 0.3\,b_{\text{crit}}$; khi thời gian chạy thực tế trên dàn thiết bị song song là nút thắt, hãy chọn $b \approx b_{\text{crit}}$ (nơi $S = 2S_{\min}$ và $E = 2E_{\min}$), và tránh đẩy lên $b \gg b_{\text{crit}}$.

<!--en:01eccfbd-->
4. **Co giãn $\eta$ theo :eqref:`eq_lr-rules`:** Co giãn $\eta \propto b$ đối với SGD/động lượng và $\eta \propto \sqrt{b}$ đối với AdamW cho tới ngưỡng $b_{\text{crit}}$, kết hợp cùng khởi động tốc độ học tuyến tính (:numref:`subsec_scheduler-warmup`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3bc7148b-->
**Thang nhiễu gradient** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ đánh dấu kích thước batch mà tại đó công suất nhiễu lấy mẫu cân bằng với công suất tín hiệu, đồng thời có thể ước lượng trực tuyến không cần duyệt toàn tập dữ liệu từ bình phương chuẩn gradient đo tại hai cỡ batch $b_{\text{s}} < b_{\text{l}}$ (:eqref:`eq_sqnorm-bias`). Khi tốc độ học được tinh chỉnh tối ưu, số bước $S(b)$ và tổng số mẫu $E(b) = b\,S(b)$ cần thiết để chạm ngưỡng mất mát mục tiêu tuân theo quy luật đánh đổi hypebol $S(b)/S_{\min} = 1 + b_{\text{crit}}/b$ và $E(b)/E_{\min} = 1 + b/b_{\text{crit}}$ xoay quanh điểm gối $b_{\text{crit}} \approx b_{\text{noise}}$, phân tách chế độ batch nhỏ tiết kiệm dữ liệu ($b \ll b_{\text{crit}}$) với chế độ batch lớn bão hòa số bước ($b \gg b_{\text{crit}}$). Ở vùng dưới $b_{\text{crit}}$, tốc độ học tối ưu co giãn tuyến tính ($\eta \propto b$) đối với SGD và động lượng, co giãn theo căn bậc hai ($\eta \propto \sqrt{b}$) đối với Adam và AdamW, rồi đi ngang một khi $b$ vượt qua $b_{\text{crit}}$.

<!--en:2294243a-->
## Bài tập

<!--en:788c2e66-->
1. **Tăng kích thước batch nhưng giữ nguyên tốc độ học.** Dựa vào :eqref:`eq_noisy-step` và :eqref:`eq_best-step`, hãy chứng minh rằng nếu giữ cố định $\eta$ tại $\eta_0 = \eta_{\text{opt}}(b_0)$ trong khi tăng kích thước batch lên $b > b_0$, thì mức giảm mất mát bảo đảm sau một bước chỉ cải thiện theo hệ số $2 - (1 + b_{\text{noise}}/b)/(1 + b_{\text{noise}}/b_0) < 2$, tức không bao giờ tăng quá hai lần ngay cả khi $b \to \infty$.
   :exlabel:`ex_batch-size-fixed-rate`

<!--en:6bb1aa02-->
1. **Kích thước batch tối ưu về thời gian so với tối ưu về tính toán.** Nếu một bước cập nhật ở cỡ batch $b$ tốn thời gian thực $t(b) = t_0(1 + b/b_{\text{sat}})$, hãy dùng :eqref:`eq_steps-examples` để suy ra kích thước batch $b^\star$ cực tiểu hóa tổng thời gian huấn luyện $T(b) = t(b)S(b)$ và tính tỷ lệ chi phí dữ liệu dôi thêm $E(b^\star)/E_{\min}$.
   :exlabel:`ex_batch-size-time-optimal-compute-optimal`

<!--en:6b6b083c-->
1. [code] **Diễn biến của tín hiệu và nhiễu xuyên suốt quá trình huấn luyện.** Hãy sửa hàm `noise_scale` để trả về riêng rẽ $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$ và tỷ số $b_{\text{noise}}$ của chúng, theo dõi cả ba đại lượng trên `TinyLM` tại các bước $0, 25, 50, 100, 200, 500, 1000, 2000, 3000$, rồi kiểm chứng rằng mức tăng $100\times$ của $b_{\text{noise}}$ chủ yếu bắt nguồn từ sự sụt giảm của tín hiệu $\|\nabla f\|^2$ chứ không phải do $\operatorname{tr}\boldsymbol{\Sigma}$ tăng lên.
   :exlabel:`ex_batch-size-noise-scale-over-training`

<!--en:718b1d9a-->
1. [code] **Co giãn vượt quá kích thước batch tới hạn.** Hãy mở rộng phép quét số bước tới mục tiêu trên `TinyLM` ở :numref:`subsec_batch-size-steps` lên tới $b = 1{,}024$ dưới quy tắc căn bậc hai $\eta \propto \sqrt{b}$ đối chiếu với phương án kẹp trần $\eta$ tại giá trị ứng với $b = 256$, đồng thời giải thích vì sao tiếp tục tăng $\eta$ khi đã vượt $b_{\text{crit}}$ lại làm suy giảm tốc độ hội tụ.
   :exlabel:`ex_batch-size-past-elbow`

<!--en:27eaf5d4-->
[Thảo luận](https://d2l.discourse.group/t/36765)

<!--en:d8dc56bb-->
Kích thước batch, thang nhiễu gradient và kích thước batch tới hạn<br>**công suất tín hiệu so với nhiễu · ước lượng hai cỡ batch · biên Pareto bước–mẫu · kích thước batch tới hạn · quy tắc tốc độ học tuyến tính và √b**

<!--en:b719757b-->
::: {.slide title="Khi nào nhân đôi kích thước batch giúp giảm một nửa số bước?"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:ad38c601-->
- **Batch nhỏ ($b: 4 \to 16$, $4\times$):** Nhiễu chi phối; lấy trung bình cắt giảm phương sai lấy mẫu $\operatorname{tr}(\boldsymbol{\Sigma})/b$, đem lại **số bước ít hơn $\approx 3\times$** với chi phí dữ liệu gần như không đổi ($\approx 1.1\text{--}1.3\times E(4)$).

<!--en:43fbae7a-->
- **Batch lớn ($b: 64 \to 256$, $4\times$):** Độ cong chi phối; gradient minibatch đã sát $\nabla f$, chỉ giảm được **$\approx 2\times$ số bước** trong khi làm tăng gấp đôi chi phí dữ liệu và FLOP.

<!--en:96eb71f5-->
- **Điểm gối ($b_{\text{crit}} \approx b_{\text{noise}}$):** Do thang nhiễu gradient quyết định: $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ (McCandlish và cộng sự, 2018).

<!--en:263794ad-->
::: {.slide title="Công suất tín hiệu, công suất nhiễu và thang nhiễu gradient"}

<!--en:797916de-->
[Tỷ số tín hiệu trên nhiễu của một minibatch]{.kicker}

<!--en:4195f4ab-->
- **Phân rã kỳ vọng bình phương chuẩn:**
  $$\mathbb{E}\big[\|\hat{\mathbf{g}}_b\|^2\big] = \underbrace{\|\nabla f\|^2}_{\text{Signal power}} + \underbrace{\frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}}_{\text{Noise power}}$$

<!--en:fe05393a-->
- **Thang nhiễu gradient đơn giản:** Kích thước batch mà tại đó công suất nhiễu bằng đúng công suất tín hiệu:
  $$b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$$

<!--en:743d8572-->
- Khi $b \ll b_{\text{noise}}$, $\hat{\mathbf{g}}_b$ chủ yếu là nhiễu lấy mẫu; khi $b \gg b_{\text{noise}}$, $\hat{\mathbf{g}}_b \approx \nabla f$.

<!--en:07aa677e-->
::: {.slide title="Ước lượng hai cỡ batch cho b_noise không cần quét toàn tập"}

<!--en:027e1295-->
[Ước lượng thang nhiễu trực tuyến]{.kicker}

<!--en:19b86129-->
- Tính trực tiếp $\|\nabla f\|^2$ sẽ đòi hỏi một lượt duyệt qua toàn bộ tập dữ liệu.

<!--en:754f274c-->
- Thay vào đó, đo trung bình bình phương chuẩn gradient $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ tại hai cỡ minibatch $b_{\text{s}} < b_{\text{l}}$ và giải hệ tuyến tính $2 \times 2$ có dạng $N_b = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$:
  $$\operatorname{tr}\boldsymbol{\Sigma} \approx \frac{N_{b_{\text{s}}} - N_{b_{\text{l}}}}{1/b_{\text{s}} - 1/b_{\text{l}}}$$

<!--en:add7615f-->
- Bình phương chuẩn tín hiệu khi đó là $\|\nabla f\|^2 \approx \frac{b_{\text{l}} N_{b_{\text{l}}} - b_{\text{s}} N_{b_{\text{s}}}}{b_{\text{l}} - b_{\text{s}}}$. Chẳng hạn nếu $N_{16} = 0.50$ và $N_{2048} = 0.103$, thì $\operatorname{tr}\boldsymbol{\Sigma} \approx 6.4$, $\|\nabla f\|^2 \approx 0.10$ và $b_{\text{noise}} \approx 64$.

<!--en:713ef73f-->
::: {.slide title="Sự gia tăng của b_noise trong quá trình huấn luyện TinyLM"}

<!--en:1494161b-->
[Tiến hóa động của thang nhiễu]{.kicker}

<!--en:cb84686c-->
- Đo `noise_scale` trên `TinyLM` ($b_{\text{s}} = 8, b_{\text{l}} = 256$ chuỗi) trước và sau $500$ bước Adam ($\eta = 3 \times 10^{-3}$):
  - **Lúc khởi tạo (bước 0):** $b_{\text{noise}} \approx 2$ chuỗi. Vì mọi cửa sổ chưa huấn luyện đều đòi hỏi cùng một phép dịch tần suất byte toàn cục, tín hiệu đồng pha $\|\nabla f\|^2$ rất lớn.
  - **Sau 500 bước:** $b_{\text{noise}}$ tăng vọt **$>30\times$ lên $\sim 50\text{--}150$ chuỗi** khi $\|\nabla f\|^2$ hạ xuống trong khi bất đồng giữa các chuỗi $\operatorname{tr}\boldsymbol{\Sigma}$ vẫn duy trì.

<!--en:aa9de17e-->
::: {.slide title="Kích thước bước tối ưu và tiến triển một bước dưới nhiễu"}

<!--en:8d7a0212-->
[Cận giảm có nhiễu]{.kicker}

<!--en:0088a06a-->
- **Cận giảm $L$-trơn dưới nhiễu lấy mẫu:**
  $$\mathbb{E}[f(\mathbf{x} - \eta\hat{\mathbf{g}}_b)] - f(\mathbf{x}) \le -\eta\|\nabla f\|^2 + \frac{L}{2}\eta^2\|\nabla f\|^2\Big(1 + \frac{b_{\text{noise}}}{b}\Big)$$

<!--en:622e330d-->
- **Kích thước bước tối ưu và mức giảm một bước:**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)}, \quad \Delta f_{\text{opt}}(b) = \frac{\|\nabla f\|^2}{2L\,(1 + b_{\text{noise}}/b)}$$

<!--en:f02ba678-->
- Tại $b = b_{\text{noise}}$, cả $\eta_{\text{opt}}$ lẫn $\Delta f_{\text{opt}}$ đều bằng **đúng một nửa** giá trị toàn tập ($b \to \infty$) của chúng.

<!--en:f3a41488-->
::: {.slide title="Đường biên Pareto bước–dữ liệu và kích thước batch tới hạn"}

<!--en:7bcf4b44-->
[Quy luật đánh đổi phổ quát]{.kicker}

<!--en:b548adb0-->
- **Số bước $S(b)$ so với tổng số mẫu $E(b) = b\,S(b)$ ($E_{\min} = b_{\text{crit}}S_{\min}$):**
  $$\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}, \qquad \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$$

<!--en:b8c8314d-->
- **Batch nhỏ ($b = 0.1\,b_{\text{crit}}$):** Tốn $11\,S_{\min}$ bước nhưng chỉ mất $1.10\,E_{\min}$ dữ liệu.

<!--en:4d16c020-->
- **Điểm gối tới hạn ($b = b_{\text{crit}}$):** Cân bằng ở **$2\,S_{\min}$ bước và $2\,E_{\min}$ dữ liệu**.

<!--en:13532b42-->
- **Quá lớn ($b = 10\,b_{\text{crit}}$):** Chỉ tiết kiệm $<50\%$ số bước so với $b_{\text{crit}}$ nhưng hóa đơn dữ liệu đắt gấp $5.5\times$ ($11\,E_{\min}$).

<!--en:cfd6e915-->
::: {.slide title="Vì sao SGD co giãn tốc độ học tuyến tính (η ∝ b) dưới b_crit"}

<!--en:7a9e2359-->
[Quy tắc co giãn tuyến tính cho bộ tối ưu không chuẩn hóa]{.kicker}

<!--en:59405d5a-->
- **Giới hạn batch nhỏ ($b \ll b_{\text{noise}}$):**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)} \approx \frac{b}{L\,b_{\text{noise}}} \implies \eta(b) = \frac{b}{b_0}\eta_0$$

<!--en:31a689fa-->
- **Tương đương quỹ đạo và sàn nhiễu (Goyal và cộng sự, 2017):** $k = b/b_0$ bước nhỏ tại $(\eta_0, b_0)$ tương đương một bước tại $(k\eta_0, kb_0)$ đồng thời giữ nguyên tỷ số $\eta/b$ (và mất mát dư $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$).

<!--en:f36d7d5d-->
- **Bão hòa sau $b_{\text{crit}}$:** Khi $b \gg b_{\text{crit}}$, $\eta_{\text{opt}} \to 1/L$; tiếp tục co giãn tuyến tính vượt quá $b_{\text{crit}}$ sẽ vi phạm điều kiện ổn định $\eta < 2/L$.

<!--en:75643f1f-->
::: {.slide title="Vì sao Adam co giãn căn bậc hai (η ∝ √b) dưới b_crit"}

<!--en:03b6e839-->
[Quy tắc co giãn căn bậc hai cho bộ tối ưu thích nghi]{.kicker}

<!--en:d2a0edf1-->
Vì sao **Adam / AdamW** lại đòi hỏi **co giãn căn bậc hai** $\eta(b) = \sqrt{b/b_0}\,\eta_0$ thay vì co giãn tuyến tính trong chế độ nhiễu chi phối (Malladi và cộng sự, 2022)?

<!--en:253ba539-->
- Xét một tọa độ có gradient minibatch mang kỳ vọng thực $\bar{g}$ và nhiễu lấy mẫu $z\,\frac{\sigma}{\sqrt{b}}$ ($z \sim \mathcal{N}(0, 1)$) với $\frac{\sigma}{\sqrt{b}} \gg |\bar{g}|$.

<!--en:d16b6c14-->
- **Mẫu số của Adam đã tự co giãn theo $\sqrt{b}$:** Vì $\sqrt{\hat{v}_t} \approx \sqrt{\bar{g}^2 + \sigma^2/b} \approx \frac{\sigma}{\sqrt{b}}$, phép chia cho $\sqrt{\hat{v}_t}$ tự động khuếch đại độ trôi tín hiệu lên $\sqrt{b}$ lần:
  $$\Delta x_t \approx -\eta\,\frac{\bar{g} + z\,\sigma/\sqrt{b}}{\sigma/\sqrt{b}} = \underbrace{-\eta\,\frac{\sqrt{b}}{\sigma}\,\bar{g}}_{\text{Deterministic drift}} \;-\; \underbrace{\eta\,z}_{\text{Unit-variance step noise}}$$

<!--en:d180120e-->
- **Khớp $k = b/b_0$ bước nhỏ trong $1$ bước lớn:** Qua $k$ bước nhỏ tại $(\eta_0, b_0)$, tổng độ trôi là $k \cdot \eta_0\frac{\sqrt{b_0}}{\sigma}\bar{g}$ và phương sai nhiễu tích lũy là $k\,\eta_0^2$. Một bước duy nhất tại cỡ batch $b = k b_0$ khớp **đồng thời** cả tổng độ trôi lẫn phương sai tích lũy khi:
  $$\eta(b) = \sqrt{k}\,\eta_0 = \sqrt{\frac{b}{b_0}}\;\eta_0$$

<!--en:5ffde008-->
::: {.slide title="Thực nghiệm số bước tới mục tiêu trên TinyLM"}

<!--en:ea2b44d4-->
[Quét cỡ batch trên mô hình ngôn ngữ]{.kicker}

<!--en:5814ab3c-->
- Huấn luyện `TinyLM` bằng Adam ($\eta = 0.003\sqrt{b/64}$) tới ngưỡng mất mát kiểm định $1.9$ nat qua $b \in \{4, 16, 64, 256\}$ chuỗi:
  - **$b = 4 \to 16$ ($4\times$):** Số bước giảm khoảng **$3\times$** ($\approx 4{,}000 \to 1{,}200$), bám sát đường nét đứt co giãn hoàn hảo ($S \propto 1/b$).
  - **$b = 64 \to 256$ ($4\times$):** Số bước chỉ giảm khoảng **$2\times$** ($\approx 430 \to 215$), làm tăng gấp đôi tổng số chuỗi phải xử lý ($\approx 27{,}000 \to 55{,}000$) khi $b$ vượt qua $b_{\text{crit}} \sim 100$.

<!--en:0946aceb-->
::: {.slide title="Thực nghiệm số bước tới mục tiêu trên FashionCNN"}

<!--en:e864ea36-->
[Quét cỡ batch trên mạng phân loại ảnh]{.kicker}

<!--en:2a3e27f0-->
- Huấn luyện `FashionCNN` bằng Adam tới mất mát $0.35$ qua $b \in \{8, 32, 128, 512, 2048\}$ ảnh:
  - **$b = 8 \to 32 \to 128$:** Số bước giảm gần tuyến tính (từ $2{,}300\text{--}3{,}000$ bước xuống khoảng $700$ rồi khoảng $240$) với tổng lượng mẫu xử lý chỉ nhích nhẹ ($\sim 19{,}000\text{--}32{,}000$ ảnh).
  - **$b = 512 \to 2{,}048$ ($4\times$):** Chỉ tiết kiệm khoảng một phần ba số bước ($\approx 120 \to 80$) nhưng làm hóa đơn dữ liệu phình gần gấp ba lên tới $163{,}840$ ảnh.

<!--en:252d2a8d-->
::: {.slide title="Khớp S_min và b_crit bằng bình phương tối thiểu theo 1/b"}

<!--en:cafa72dc-->
[Trích xuất kích thước batch tới hạn]{.kicker}

<!--en:353e1abf-->
- Vì $S(b) = S_{\min}\!\left(1 + \frac{b_{\text{crit}}}{b}\right) = S_{\min} + (S_{\min}b_{\text{crit}})\frac{1}{b}$ tuyến tính theo $1/b$, hồi quy tuyến tính có trọng số trích xuất trực tiếp cả hai tiệm cận từ số bước đo được:
  - **Hệ số chặn:** Sàn bước tối thiểu toàn tập $S_{\min}$.
  - **Hệ số góc / hệ số chặn:** Kích thước batch tới hạn thực nghiệm $b_{\text{crit}}$.

<!--en:af54f005-->
- Các giá trị khớp được ($b_{\text{crit}} \sim 80\text{--}110$ chuỗi trên `TinyLM` và $b_{\text{crit}} \sim 200\text{--}350$ ảnh trên `FashionCNN`) khớp đúng bậc độ lớn với ước lượng nhiễu gradient hai cỡ batch $b_{\text{noise}}$.

<!--en:8f8f847c-->
::: {.slide title="Hội tụ về đường cong Pareto chuẩn hóa phổ quát"}

<!--en:0bdf4442-->
[Đường biên số bước so với số mẫu]{.kicker}

<!--en:6714c7de-->
- Khử tỷ số $b / b_{\text{crit}}$ giữa $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}$ và $\frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ (với $E_{\min} = b_{\text{crit}}S_{\min}$) cho ra đường hypebol độc lập với kiến trúc mạng:
  $$\left(\frac{E}{E_{\min}} - 1\right)\left(\frac{S}{S_{\min}} - 1\right) = 1$$

<!--en:242f807a-->
- Co giãn lại kết quả của `TinyLM` và `FashionCNN` theo cặp $(S_{\min}, E_{\min})$ đã khớp sẽ gom cả hai mô hình nằm đè lên đường cong duy nhất này:
  - **Nhánh trên bên trái ($b \ll b_{\text{crit}}$):** Tiết kiệm dữ liệu ($E \approx E_{\min}$), tốn nhiều bước tuần tự.
  - **Điểm gối ($b = b_{\text{crit}}$):** $(2E_{\min}, 2S_{\min})$.
  - **Nhánh dưới bên phải ($b \gg b_{\text{crit}}$):** Số bước bão hòa ($S \approx S_{\min}$) trong khi chi phí dữ liệu bùng nổ.

<!--en:2f9104b8-->
::: {.slide title="Kiểm chứng quy tắc co giãn tuyến tính (η ∝ b) cho SGD"}

<!--en:e4d53194-->
[SGD kèm động lượng trên FashionCNN]{.kicker}

<!--en:dd7a785c-->
- Với ngân sách dữ liệu cố định $E = 12{,}800$ ảnh ($1/5$ epoch), ta quét SGD kèm động lượng ($\beta = 0.9$) trên lưới tốc độ học bội số $2$ tại $b = 8$ ($1{,}600$ bước) và $b = 64$ ($200$ bước):
  - Tăng kích thước batch gấp **$8\times$ ($8 \to 64$)** làm dịch chuyển đường cong mất mát hình chữ U cùng tốc độ học tối ưu sang phải từ **$4\text{--}8\times$** ($0.0125 \to 0.05\text{--}0.10$).
  - Giữ nguyên không co giãn $\eta$ tại $0.0125$ khi chuyển sang $b = 64$ khiến lượt chạy $200$ bước bị thiếu hụt bước tiến nghiêm trọng.

<!--en:4739626c-->
::: {.slide title="Kiểm chứng quy tắc căn bậc hai (η ∝ √b) cho Adam"}

<!--en:83198386-->
[Adam trên FashionCNN khi tăng kích thước batch 64×]{.kicker}

<!--en:362b9bed-->
- Với cùng ngân sách $12{,}800$ ảnh, ta tăng kích thước batch gấp **$64\times$ ($b = 2 \to 128$)** dưới Adam trên lưới $13$ điểm bội số $2$:
  - **Không co giãn ($1\times$):** $\eta$ nhỏ hơn mức tối ưu từ $4\text{--}8\times$ tại $b = 128$, chịu thiệt khoảng $0.1$ nat.
  - **Quy tắc căn bậc hai ($\sqrt{64} = 8\times = 2^3$, $+3$ nấc lưới):** Đáp trúng điểm tối ưu thực nghiệm ($\eta = 0.0064$) hoặc chỉ lệch tối đa một nấc lưới.
  - **Quy tắc tuyến tính ($64\times = 2^6$, $+6$ nấc lưới):** Vọt lố sang vách bất ổn bên phải: mất mát tệ nhất trong ba cách, và ngay tại tốc độ này hoặc cao hơn một nấc lưới, mất mát đứng im ở $\log 10 \approx 2.3$, tức mạng không học được gì.

<!--en:c8d6d134-->
::: {.slide title="Tăng dần kích thước batch động và quy trình chọn thực hành"}

<!--en:f3151170-->
[Cẩm nang kỹ thuật]{.kicker}

<!--en:edf89931-->
- **Vì sao nên tăng dần $b$ trong lúc huấn luyện?** Vì $b_{\text{noise}}$ có thể tăng $10\text{--}100\times$ từ bước 0 tới giữa quá trình học, các đợt huấn luyện quy mô lớn thường nâng dần $b$ động theo thời gian (ví dụ Llama 3: $4\text{M} \to 16\text{M}$ token).

<!--en:0ab6a809-->
- **Quy trình chọn bốn bước:**
  1. Đặt $b \ge b_{\text{sat}}$ để bão hòa các nhân tensor của GPU.
  2. Đo $b_{\text{noise}}$ sau giai đoạn khởi động tại bước $300\text{--}500$.
  3. Chọn $b \lesssim 0.3\,b_{\text{crit}}$ (bị chặn bởi tính toán) hoặc $b \approx b_{\text{crit}}$ (bị chặn bởi thời gian thực).
  4. Co giãn $\eta \propto b$ (SGD) hoặc $\eta \propto \sqrt{b}$ (AdamW) kèm khởi động tốc độ học tuyến tính.

<!--en:7427cffb-->
::: {.slide title="Kiểm tra khái niệm: ước lượng hai cỡ batch và quy tắc co giãn"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:c6382487-->
Tính các dự đoán định lượng cho từng tình huống kích thước batch sau:

<!--en:644e8189-->
1. **Ước lượng hai cỡ batch:** Tại bước $500$, đo trung bình bình phương chuẩn gradient ở $b_{\text{s}} = 10$ và $b_{\text{l}} = 100$ thu được $N_{10} = 1.0$ và $N_{100} = 0.19$. Hãy tìm $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$ và $b_{\text{noise}}$?

<!--en:ce4492b4-->
2. **Thêm GPU ở gần $b_{\text{crit}}$:** `TinyLM` huấn luyện bằng AdamW tại $b = 64$ và $\eta = 3 \times 10^{-3}$ ở chế độ có $b_{\text{crit}} = 100$. Nếu bạn nhân đôi kích thước batch lên $b = 128$ trải trên hai GPU, quy tắc căn bậc hai khuyến nghị tốc độ học bằng bao nhiêu, số bước $S(b)$ giảm đi mấy lần và tổng dữ liệu $E(b)$ tăng lên mấy lần?

<!--en:3e4d835d-->
3. **Vì sao bắt buộc phải khởi động tốc độ học khi $b$ lớn:** Nếu giữa quá trình học có $b_{\text{crit}} = 256$, vì sao ta không thể áp ngay tốc độ học đã nhân $\sqrt{256/16} = 4\times$ ngay tại bước $t = 1$ mà không qua giai đoạn khởi động?

<!--en:557b98b6-->
**Đáp án:**

<!--en:1fcd5d43-->
1. $\operatorname{tr}\boldsymbol{\Sigma} = \frac{1.0 - 0.19}{1/10 - 1/100} = \frac{0.81}{0.09} =$ **$9.0$**; $\|\nabla f\|^2 = 0.19 - \frac{9.0}{100} =$ **$0.10$**; và **$b_{\text{noise}} = \frac{9.0}{0.10} = 90$**.

<!--en:1f81038b-->
2. Co giãn căn bậc hai cho **$\eta = \sqrt{2} \times 3 \times 10^{-3} \approx 4.24 \times 10^{-3}$**. Số bước giảm đi $\frac{1 + 100/64}{1 + 100/128} = \frac{2.5625}{1.78125} \approx$ **$1.44\times$** (chỉ tốn $69\%$ thời gian thực trên 2 GPU), trong khi tổng lượng dữ liệu xử lý tăng thêm $\frac{1 + 128/100}{1 + 64/100} = \frac{2.28}{1.64} \approx$ **$1.39\times$ ($+39\%$ dữ liệu)**.

<!--en:b41602a6-->
3. Ngay tại bước $t = 0$, $b_{\text{noise}}(0) \approx 2 \ll 256$, nên $b = 256$ lúc đầu nằm sâu trong chế độ do độ cong chi phối ($b \gg b_{\text{noise}}(0)$), nơi tốc độ học phóng lên $4\times$ vượt quá trần ổn định ban đầu.

<!--en:c660a564-->
::: {.slide title="Tóm tắt: thang nhiễu gradient và kích thước batch tới hạn"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:70ad3065-->
| Đại lượng / quy luật | Công thức toán học | Chế độ / hành vi co giãn | Ý nghĩa thực hành |

<!--en:0802a335-->
| **Bình phương chuẩn minibatch** | $\mathbb{E}\|\hat{\mathbf{g}}_b\|^2 = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$ | Công suất tín hiệu $+\; 1/b$ công suất nhiễu | Cho phép ước lượng $\operatorname{tr}\boldsymbol{\Sigma}$ và $\|\nabla f\|^2$ từ hai cỡ batch $b_{\text{s}} < b_{\text{l}}$ |

<!--en:69e5acbb-->
| **Thang nhiễu gradient** | $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$ | Có thể tăng $10\text{--}100\times$ trong lúc học khi $\|\nabla f\|^2$ giảm | Chỉ báo không cần ma trận Hesse cho kích thước batch tới hạn $b_{\text{crit}}$ |

<!--en:0110c915-->
| **Đường cong Pareto bước–dữ liệu** | $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b},\; \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ | Hypebol phổ quát $(E/E_{\min}-1)(S/S_{\min}-1) = 1$ | Tại $b = b_{\text{crit}}$, $S = 2S_{\min}$ và $E = 2E_{\min}$; hiệu suất giảm dần khi vượt $b_{\text{crit}}$ |

<!--en:ed60f0a8-->
| **Co giãn tốc độ học SGD** | $\eta(b) = \frac{b}{b_0}\,\eta_0$ ($b \ll b_{\text{crit}}$) | Tăng tuyến tính tới $b_{\text{crit}}$, sau đó bão hòa ở $1/L$ | Khớp $k$ bước nhỏ với $1$ bước lớn tại cùng sàn nhiễu $\eta/b$ |

<!--en:9dab49bd-->
| **Co giãn tốc độ học AdamW** | $\eta(b) = \sqrt{\frac{b}{b_0}}\,\eta_0$ ($b \ll b_{\text{crit}}$) | Tăng theo căn bậc hai vì $\sqrt{\hat{v}_t} \approx \sigma/\sqrt{b}$ đã cấp sẵn $\sqrt{b}$ | Kết hợp khởi động tuyến tính (hoặc tăng dần cỡ batch) để xử lý $b_{\text{noise}}(0)$ nhỏ lúc đầu |
