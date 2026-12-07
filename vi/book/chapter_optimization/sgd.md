<!--en:8fd1c5f0-->
# Hạ gradient ngẫu nhiên và theo minibatch

<!--en:f655d9b5-->
Ở :numref:`sec_gd`, mỗi bước cập nhật tham số đều dùng gradient chính xác của hàm mục tiêu, đòi hỏi phải tính mất mát trên toàn bộ tập huấn luyện ở từng bước một. Trong học sâu, hạ gradient toàn tập tốn kém tới mức bất khả thi: huấn luyện ResNet-50 trên $1.28$ triệu ảnh ImageNet trong $90$ epoch với minibatch gồm $256$ ảnh cần $450{,}000$ bước cập nhật :cite:`Goyal.Dollar.Girshick.ea.2017`, trong khi $450{,}000$ bước toàn tập sẽ đòi hỏi quét trọn tập dữ liệu tới $450{,}000$ lần – tức khối lượng tính toán lớn gấp $5{,}000$ lần.

<!--en:446ef162-->
Thay vào đó, **hạ gradient ngẫu nhiên** (SGD) ước lượng gradient chỉ từ một mẫu chọn ngẫu nhiên hoặc từ một **minibatch** nhỏ gồm $b$ mẫu (:numref:`subsec_linear-regression-minibatch-sgd`). Ước lượng này không chệch và có phương sai giảm tỷ lệ với $1/b$, song nhiễu lấy mẫu làm thay đổi tận gốc hành vi cuối kỳ của quá trình tối ưu: với tốc độ học hằng số $\eta$, các điểm lặp không hội tụ về một điểm cực tiểu duy nhất mà dao động liên tục bên trong một **quả cầu nhiễu** dừng.

<!--en:a96a3133-->
Trong mục này, chúng ta kết hợp nhiễu gradient với độ cong không đồng đều. Sử dụng thung lũng hai chiều ở :numref:`sec_optimization-intro`, ta suy ra phương sai dừng của SGD bước hằng dọc theo từng phương độ cong, kiểm định dự đoán mất mát dư thu được trên một tập dữ liệu hồi quy thực tế, phân tích cách phép lấy mẫu không hoàn lại và tính song song phần cứng định hình việc chọn cỡ minibatch, qua đó tạo động lực cho lịch tốc độ học (:numref:`sec_scheduler`) cũng như phương pháp động lượng (:numref:`sec_momentum`).

<!--en:726e1d90-->
## Hạ gradient ngẫu nhiên

<!--en:09ceefe5-->
### Gradient lấy mẫu và quỹ đạo trên thung lũng

<!--en:70986b6a-->
Đối với rủi ro thực nghiệm $f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n f_i(\mathbf{x})$ tính trên $n$ mẫu huấn luyện, gradient chính xác là trung bình cộng gradient của từng mẫu:

<!--en:8670e650-->
SGD một mẫu rút ngẫu nhiên đều một chỉ số $i \in \{1, \ldots, n\}$ ở mỗi bước rồi cập nhật

<!--en:6acd284e-->
Vì $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$, gradient ngẫu nhiên tách được thành $\nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x}) + \boldsymbol{\xi}$, trong đó nhiễu gradient $\boldsymbol{\xi}$ có kỳ vọng bằng không.

<!--en:baf9cd19-->
Để quan sát sự tương tác giữa $\boldsymbol{\xi}$ và độ cong, trước tiên ta định nghĩa `sgd_2d` cộng thêm nhiễu Gauss độc lập có trung bình bằng không và phương sai đơn vị vào cả hai tọa độ gradient:

<!--en:48ddbe2b-->
Sau đó ta chạy $300$ bước `sgd_2d` trên thung lũng $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ (:numref:`sec_optimization-intro`) tại $\eta = 0.1$ xuất phát từ $(-5, -2)$:

<!--en:445a78a4-->
Trong $\sim 100$ bước đầu tiên, thành phần gradient tất định chiếm ưu thế và kéo điểm lặp tiến về gốc tọa độ. Một khi đã tới gần gốc tọa độ, $\|\nabla f(\mathbf{x})\|$ trở nên rất nhỏ trong khi biên độ nhiễu vẫn giữ nguyên không đổi, giam điểm lặp bên trong một đám mây kéo dài dọc theo trục thoải $x_1$.

<!--en:1f96e2a1-->
### Quả cầu nhiễu

<!--en:53bc1bf4-->
Ta tính được kích thước đám mây này bằng giải tích. Dọc theo một vector riêng có độ cong $\lambda > 0$ kèm nhiễu gradient độc lập trung bình không $\xi_t$ mang phương sai $\sigma^2$, một bước SGD tiến triển theo hệ thức

<!--en:270b04d1-->
Bình phương hai vế rồi lấy kỳ vọng (sử dụng $\mathbb{E}[x_t \xi_t] = 0$) cho ta truy hồi mômen bậc hai

<!--en:1bbcbfde-->
Với mọi kích thước bước ổn định $0 < \eta < 2/\lambda$, kỳ vọng $\mathbb{E}[x_t]$ suy giảm về không còn mômen bậc hai hội tụ về phương sai dừng – nơi sự co rút tất định cân bằng với lượng nhiễu bơm vào, $\mathbb{E}[x_\infty^2] = (1 - \eta\lambda)^2 \mathbb{E}[x_\infty^2] + \eta^2 \sigma^2$:

<!--en:c8f86ee2-->
Biểu thức :eqref:`eq_sgd-noise-ball` đặc trưng hoàn toàn cho **quả cầu nhiễu** (:numref:`subsec_mdl-stochastic-gradients` suy dẫn quỹ đạo thời gian hữu hạn đầy đủ):

<!--en:d5b94bb6-->
1. **Bảo toàn trần ổn định:** Khi $\eta \to 2/\lambda$, mẫu số $(2 - \eta\lambda) \to 0$ và phương sai phân kỳ ra vô cùng.

<!--en:130b7049-->
2. **Tỷ lệ nghịch với độ cong:** Phương sai dừng tỷ lệ nghịch với độ cong $\lambda$. Trên thung lũng tại $\eta = 0.1$ với $\sigma^2 = 1$, phương sai dừng bằng $0.1 / (0.2 \times 1.98) \approx 0.2525$ dọc tọa độ thoải $x_1$ ($\text{std} \approx 0.50$) và bằng $0.1 / (4 \times 1.6) \approx 0.0156$ dọc tọa độ dốc $x_2$ ($\text{std} \approx 0.125$). Các phương thoải chịu thiệt thòi kép: vừa hội tụ chậm chạp ở pha quá độ, vừa dao động rộng ở trạng thái dừng.

<!--en:fc91a634-->
3. **Tỷ lệ tuyến tính với kích thước bước:** Khi $\eta\lambda \ll 1$, giảm một nửa tốc độ học $\eta$ sẽ cắt giảm một nửa phương sai dừng dọc mọi phương, đúng như xác nhận qua mô phỏng $10{,}000$ quỹ đạo độc lập dưới đây:

<!--en:0affc5da-->
### Giảm dần tốc độ học

<!--en:0ee29bdd-->
SGD kích thước bước hằng số vấp phải một sự đánh đổi căn bản: tốc độ học $\eta$ nhỏ hơn giúp thu hẹp quả cầu nhiễu theo $\propto \eta$ nhưng lại làm chậm tốc độ hội tụ ban đầu do giảm tỷ lệ co mỗi bước $\eta\lambda$. Muốn triệt tiêu hoàn toàn sàn nhiễu, bắt buộc phải giảm dần tốc độ học $\eta_t$ theo thời gian. :citet:`Robbins.Monro.1951` chứng minh rằng đối với các hàm mục tiêu trơn, lồi mạnh và có phương sai gradient bị chặn, SGD hội tụ về đúng điểm cực tiểu chính xác nếu dãy kích thước bước thỏa mãn

<!--en:8f847d8f-->
Điều kiện thứ nhất bảo đảm tổng ngân sách bước đi là vô hạn để điểm lặp vươn tới được điểm tối ưu từ mọi khởi tạo, còn điều kiện thứ hai bảo đảm tổng phương sai nhiễu tích lũy bơm vào $\propto \sum_t \eta_t^2$ luôn hữu hạn. Các lịch đa thức dạng $\eta_t = c / (t + t_0)$ với $c > 1/(2\lambda_{\min})$ thỏa mãn cả hai điều kiện và kéo giảm kỳ vọng bình phương sai số với tốc độ $\mathbb{E}[\|\mathbf{x}_t - \mathbf{x}^\star\|^2] = O(1/t)$ (:numref:`subsec_mdl-step-size-decay`; Bài tập :exref:`ex_sgd-one-over-t`). Trên ngân sách huấn luyện cố định gồm $T$ bước, học sâu thực hành thay các lịch tiệm cận $1/t$ bằng lịch cosin, tuyến tính hoặc khởi động – ổn định – suy giảm (:numref:`sec_scheduler`).

<!--en:a300530f-->
## Minibatch

<!--en:1232eb14-->
### Phương sai gradient và kích thước batch

<!--en:d3b8bee2-->
Thay vì chỉ dùng một mẫu đơn lẻ, SGD theo minibatch lấy trung bình gradient trên một tập con ngẫu nhiên $\mathcal{B}_t$ gồm $b$ mẫu:

<!--en:179c1b29-->
Ký hiệu $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ là ma trận hiệp phương sai gradient từng mẫu, có vết $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$ bằng tổng phương sai gradient của một mẫu. Khi rút độc lập có hoàn lại $b$ mẫu, phép lấy trung bình chia ma trận hiệp phương sai cho $b$:

<!--en:cddb18dc-->
Thay $\sigma^2 \leftarrow \sigma^2 / b$ vào :eqref:`eq_sgd-noise-ball` cho ta phương sai dừng theo minibatch dọc theo phương có độ cong $\lambda$:

<!--en:7feea5a7-->
Trong chế độ bước nhỏ $\eta\lambda \ll 1$, tốc độ học và kích thước batch chi phối quả cầu nhiễu dừng duy nhất thông qua tỷ số **$\eta / b$**: nhân đôi kích thước batch $b$ đem lại tác dụng hạ sàn nhiễu giống hệt như giảm một nửa tốc độ học $\eta$.

<!--en:480d07a3-->
### Mất mát dư trên dữ liệu thực

<!--en:b3dd1a58-->
Sự dao động bên trong quả cầu nhiễu đẩy mất mát huấn luyện dâng cao hơn giá trị cực tiểu $f(\mathbf{x}^\star)$ bao nhiêu? Dọc theo vector riêng thứ $k$ của ma trận Hesse $\mathbf{H}$ (ứng với trị riêng $\lambda_k$ và phương sai gradient từng mẫu $\sigma_k^2$), một độ lệch ở trạng thái dừng có phương sai $v_k \approx \frac{\eta \sigma_k^2}{2 \lambda_k b}$ đóng góp lượng $\frac{1}{2}\lambda_k v_k$ vào kỳ vọng mất mát bậc hai:

<!--en:6c3053f2-->
Hãy lưu ý rằng độ cong $\lambda_k$ tự giản ước sạch: các phương thoải dao động trên bán kính rộng hơn ($\propto 1/\lambda_k$), nhưng mỗi đơn vị dịch chuyển dọc phương thoải lại làm tăng hàm mất mát ít hơn ($\propto \lambda_k$). Lấy tổng qua toàn bộ $d$ vector riêng trực giao ($\sum_{k=1}^d \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$) thu được **mất mát dư** ở trạng thái dừng:

<!--en:9671d8be-->
Chúng ta kiểm nghiệm :eqref:`eq_sgd-excess-loss` trên tập dữ liệu hồi quy tiếng ồn tự sinh của cánh khí động NASA ($n = 1{,}500$ phép đo hầm gió với $5$ đặc trưng đã chuẩn hóa và $1$ biến mục tiêu áp suất âm thanh đã chuẩn hóa):

<!--en:ff97bc25-->
Đối với hồi quy tuyến tính dùng mất mát bình phương (biểu diễn hệ số điều chỉnh như trọng số thứ $6$ gắn với đặc trưng hằng số), ta tính chính xác ma trận Hesse $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$, nghiệm cực tiểu dạng đóng $\mathbf{w}^\star$, độ cong lớn nhất $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$ và phương sai gradient từng mẫu $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$:

<!--en:db43ec2e-->
Để đo mất mát dư thực nghiệm đối chiếu với dự đoán trên, hàm `sgd_runs` mô phỏng `num_runs=400` quỹ đạo SGD theo minibatch vector hóa lấy mẫu có hoàn lại, còn hàm `excess_loss` tính $\frac{1}{2}(\mathbf{w} - \mathbf{w}^\star)^\top \mathbf{H} (\mathbf{w} - \mathbf{w}^\star)$:

<!--en:e0c003da-->
Xuất phát ngay tại $\mathbf{w}^\star$ với kích thước batch $b = 10$, ta lấy trung bình `excess_loss` trên suốt epoch thứ ba ($150$ bước) tại $\eta \in \{0.05, 0.025\}$ rồi so sánh với $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$:

<!--en:836db8ca-->
Tại $b = 10$, các mức mất mát dư đo được (khoảng $0.004$ ở $\eta = 0.05$ và $0.002$ ở $\eta = 0.025$) khớp sát dự đoán lý thuyết $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$. Hãy để ý điều xảy ra trong **chế độ nội suy**, nơi mô hình đủ dung lượng để khớp chính xác từng mẫu huấn luyện sao cho $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ với mọi $i$: ở giới hạn đó, $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$, quả cầu nhiễu tự co về không khi điểm lặp tiến sát $\mathbf{x}^\star$, và SGD bước hằng hội tụ theo cấp số nhân về đúng điểm cực tiểu. Các bộ phân loại dư tham số huấn luyện qua nhiều epoch tiến gần chế độ nội suy này, trong khi các mô hình ngôn ngữ lớn chỉ duyệt một lượt qua kho văn bản khổng lồ luôn nằm trong chế độ bị giới hạn bởi nhiễu với $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$.

<!--en:197bb3a8-->
### Lấy mẫu không hoàn lại

<!--en:48966da6-->
Trong thực tế, các bộ nạp dữ liệu không bốc minibatch độc lập có hoàn lại; thay vào đó, chúng hoán vị ngẫu nhiên toàn tập dữ liệu ở đầu mỗi epoch rồi cắt thành các minibatch rời nhau có kích thước $b$. Rút $b$ mẫu phân biệt không hoàn lại từ một quần thể hữu hạn cỡ $n$ tạo ra tương quan âm giữa sai số gradient của các mẫu (do $\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$), nhân phương sai gradient minibatch ở :eqref:`eq_sgd-variance` với thừa số hiệu chỉnh quần thể hữu hạn (Bài tập :exref:`ex_sgd-finite-population`):

<!--en:d40c0ffd-->
Khi $b \ll n$ ($10$ mẫu trên $1{,}500$), thừa số này xấp xỉ một ($0.994$); khi $b = n$, phương sai triệt tiêu đúng như yêu cầu của hạ gradient toàn tập. Xét trọn một epoch, phép xáo trộn ngẫu nhiên lại mỗi epoch còn ép các sai số gradient minibatch qua $n/b$ bước của epoch phải tự triệt tiêu tới bậc nhất, tạo ra sai số dừng nhỏ hơn cả lấy mẫu có hoàn lại ở vùng tốc độ học nhỏ :cite:`Mishchenko.Khaled.Richtarik.2020`.

<!--en:beedd71c-->
### Kích thước batch và thông lượng phần cứng

<!--en:9ac2de5a-->
Khi $\eta\lambda \ll 1$ và giữ cố định tỷ số $\eta / b$, một bước cập nhật trên minibatch cỡ $b$ với tốc độ học $\eta$ làm co sai số kỳ vọng đi thừa số $(1 - \eta\lambda)$ và đáp vào cùng quả cầu nhiễu như $b$ bước đơn mẫu dùng tốc độ học $\eta / b$, bởi $(1 - \eta\lambda / b)^b \approx 1 - \eta\lambda$. Nếu chỉ đếm thuần túy theo tổng số lần tính gradient từng mẫu, việc tăng $b$ bên trong miền tuyến tính này không làm việc học nhanh hơn mà cũng chẳng chậm đi.

<!--en:d3283d1c-->
Thứ biến minibatch thành yếu tố sống còn chính là **khấu hao chi phí phần cứng**. Mỗi lần cập nhật tham số đều gánh chi phí điều phối Python và khởi chạy nhân tính toán cố định không phụ thuộc vào $b$, đồng thời các bộ xử lý vector (CPU và GPU) tính song song cả $b$ mẫu trong khi chỉ cần đọc bộ trọng số mô hình từ bộ nhớ đúng một lần (:numref:`chap_performance`). Để đo cả thời gian chạy thực mỗi epoch lẫn đường cong mất mát theo số mẫu đã xử lý trên tập dữ liệu cánh khí động, hàm `train_sgd` chạy SGD theo minibatch cho hồi quy tuyến tính xuất phát từ $\mathbf{w} = \mathbf{0}$ và trả về mất mát toàn tập sau mỗi bước cập nhật cùng số giây trên mỗi epoch:

<!--en:6ab9e743-->
Bây giờ ta chạy `train_sgd` qua $b \in \{1, 10, 100\}$ tại tỷ số cố định $\eta / b = 0.005$, đặt cạnh hạ gradient toàn tập ($b = 1{,}500$ tại $\eta = 0.9 < 2/L \approx 0.95$):

<!--en:70bea9ba-->
Vẽ đồ thị mất mát huấn luyện theo tổng số mẫu đã xử lý ($b \times \text{updates}$) đặt chồng khít hiệu quả mẫu của cả bốn kích thước batch lên nhau:

<!--en:3d53bde8-->
Một bước cập nhật trên $b = 100$ mẫu tốn thời gian thực xấp xỉ một bước cập nhật trên $b = 1$ mẫu, giúp mỗi epoch ở $b = 100$ chạy nhanh gấp gần $50\text{--}100\times$ trong khi vẫn bám khít cùng đường cong mất mát tính trên mỗi mẫu đã xử lý. Cũng hãy lưu ý ngưỡng mà quy tắc co giãn tuyến tính $\eta \propto b$ bắt đầu gãy vỡ: giữ $\eta / b = 0.005$ đẩy tốc độ học tại $b = 100$ lên $\eta = 0.5$, nơi $\eta L = 0.5 \times 2.10 = 1.05$ không còn nhỏ so với $2$ nữa (làm phình mẫu số $(2 - \eta\lambda)^{-1}$ trong :eqref:`eq_sgd-noise-ball`), và bất kỳ kích thước batch nào vượt quá $b \approx 190$ sẽ vi phạm trần ổn định $\eta < 2/L \approx 0.95$. Chúng ta phân tích có hệ thống sự chuyển tiếp kích thước batch tới hạn này tại :numref:`sec_batch_size`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:73a77c60-->
SGD theo minibatch ước lượng gradient từ $b$ mẫu, kéo phương sai lấy mẫu giảm xuống $\operatorname{tr}(\boldsymbol{\Sigma})/b$ (nhân thêm $(n-b)/(n-1)$ khi lấy mẫu không hoàn lại) đồng thời khấu hao chi phí điều phối và băng thông bộ nhớ mỗi bước trên cả minibatch. Dưới tốc độ học hằng số $\eta$, chuỗi điểm lặp hội tụ về một **quả cầu nhiễu** dừng có phương sai tọa độ dọc theo độ cong $\lambda$ bằng $\frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$, trải rộng nhất dọc các phương thoải nhất. Khi cộng gộp đóng góp mất mát bậc hai trên mọi mode, độ cong $\lambda$ tự giản ước, để lại kỳ vọng **mất mát dư** ở trạng thái dừng bằng $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$, đại lượng này chỉ triệt tiêu khi mô hình nội suy khớp khít mọi mẫu huấn luyện tại điểm tối ưu. Chừng nào $\eta L \ll 1$, cả tốc độ tiến triển quá độ tính trên mỗi mẫu lẫn sàn nhiễu dừng đều chỉ phụ thuộc vào $\eta$ và $b$ thông qua tỷ số $\eta/b$, cho tới khi việc tăng $b$ đi kèm $\eta \propto b$ tiến sát trần độ cong tất định $\eta < 2/L$.

<!--en:2294243a-->
## Bài tập

<!--en:62bf73a2-->
1. **Diễn giải nhiễu như một tập dữ liệu ngẫu nhiên.** Hãy chứng minh rằng chạy `sgd_2d` trên hàm $f(\mathbf{x}) = 0.1 x_1^2 + 2x_2^2$ với nhiễu gradient Gauss phương sai đơn vị hoàn toàn tương đương với chạy SGD một mẫu trên hàm $f(\mathbf{x}, \mathbf{w}) = 0.1 (x_1 - w_1)^2 + 2 (x_2 - w_2)^2$ với $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{C})$, và hãy xác định ma trận hiệp phương sai $\mathbf{C}$.
   :exlabel:`ex_sgd-noise-dataset`

<!--en:7a1d1555-->
1. [code] **Hằng số của lịch $1/t$.** ● Xét hàm bậc hai 1D có độ cong $\lambda$ dưới nhiễu gradient phương sai $\sigma^2$ và lịch tốc độ học $\eta_t = c / (t + t_0)$:
   :exlabel:`ex_sgd-one-over-t`
    1. Hãy viết hệ thức truy hồi chính xác cho $e_t = \mathbb{E}[x_t^2]$ và thay dạng tiệm cận $e_t \approx A/t$ vào để chứng minh rằng $A = c^2 \sigma^2 / (2 c \lambda - 1)$ bất cứ khi nào $c > 1/(2\lambda)$. Giá trị nào của $c$ cực tiểu hóa $A$?
    1. Hãy lặp trực tiếp hệ thức truy hồi tất định của $e_t$ với $\lambda = 0.2, \sigma = 1$ xuất phát từ $e_0 = 25$, $t_0 = 20$ và $c \in \{1, 2.5, 5, 10\}$ lên tới $t = 10^6$, vẽ $t\,e_t$ theo $t$ trên hệ trục log–log, rồi giải thích vì sao không một hằng số $c$ đơn lẻ nào đồng thời đạt tối ưu cho cả $\lambda_1 = 0.2$ lẫn $\lambda_2 = 4$.

<!--en:f290484c-->
1. [code] **Thừa số quần thể hữu hạn và phép xáo trộn lại mỗi epoch.**
    1. Đặt $\mathbf{e}_i = \nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})$. Sử dụng đẳng thức $\sum_{i=1}^n \mathbf{e}_i = \mathbf{0}$, hãy chứng minh $\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\operatorname{tr}\boldsymbol{\Sigma}/(n - 1)$ và suy ra :eqref:`eq_sgd-finite-population`. Hãy kiểm chứng thực nghiệm công thức này trên tập các gradient từng mẫu `G` của dữ liệu cánh khí động với $b \in \{10, 100, 500, 1000\}$ khi rút mẫu có hoàn lại và không hoàn lại.
       :exlabel:`ex_sgd-finite-population`
    1. Hãy lấy mẫu $n = 100$ vector $\mathbf{w}_i$ từ phân phối ở Bài tập :exref:`ex_sgd-noise-dataset` rồi so sánh các quỹ đạo SGD chạy 20 epoch giữa phương thức lấy mẫu có hoàn lại và phương thức xáo trộn lại mỗi epoch tại $\eta \in \{0.1, 0.01\}$.
       :exlabel:`ex_sgd-reshuffling`

<!--en:2ed4333a-->
1. [code] **Phương sai gradient trong quá trình huấn luyện.** ●
   :exlabel:`ex_sgd-variance-training`
    1. Trên mô hình tuyến tính cánh khí động, hãy so sánh $\operatorname{tr}\boldsymbol{\Sigma}$ tại điểm khởi tạo $\mathbf{w} = \mathbf{0}$ với tại điểm cực tiểu $\mathbf{w} = \mathbf{w}^\star$.
    1. Hãy huấn luyện một mạng MLP ReLU hai tầng ($64$ nút ẩn) trên dữ liệu cánh khí động trong $10$ epoch ($b = 10, \eta = 0.05$) và so sánh $\operatorname{tr}\boldsymbol{\Sigma}$ (tách riêng theo `W1`, `b1`, `W2`, `b2`) lúc mới khởi tạo so với sau khi huấn luyện xong.

<!--en:9477e62a-->
1. [code] **Kích thước batch và quy tắc co giãn tốc độ học.** ● Cố định mốc $\eta = 0.05$ tại $b = 10$ trên mô hình hồi quy tuyến tính cánh khí động, rồi thử nghiệm $b \in \{1, 10, 100, 1500\}$ dưới cả quy tắc co giãn tuyến tính ($\eta \propto b$) lẫn co giãn căn bậc hai ($\eta \propto \sqrt{b}$). Hãy dùng $L = 2.10$ để giải thích cấu hình nào bị phân kỳ, đồng thời tính chính xác mất mát dư dừng cộng qua cả $6$ vector riêng của `H` bằng :eqref:`eq_sgd-noise-ball` nhằm giải thích vì sao cấu hình $b = 100, \eta = 0.5$ lại có mức sàn nhỉnh cao hơn một chút so với $b = 10, \eta = 0.05$.
   :exlabel:`ex_sgd-batch-lr`

<!--en:4f71e3ad-->
[Thảo luận](https://d2l.discourse.group/t/497)

<!--en:57b439c6-->
[Thảo luận](https://d2l.discourse.group/t/1067)

<!--en:b0d9b1a2-->
Hạ gradient ngẫu nhiên và theo minibatch<br>**gradient lấy mẫu · quả cầu nhiễu dừng · suy giảm Robbins–Monro · phương sai minibatch · mất mát dư · thông lượng phần cứng**

<!--en:f7d80d4e-->
::: {.slide title="Vì sao hạ gradient toàn tập quá đắt đỏ"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:ecfa25ed-->
- **Chi phí toàn tập bùng nổ:** Tính $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$ trên toàn bộ ImageNet ($n = 1.28\text{M}$) cho $450{,}000$ bước cập nhật sẽ đòi hỏi duyệt toàn tập dữ liệu $450{,}000$ lần (tốn tính toán gấp $5{,}000\times$ so với $90$ epoch ở $b = 256$).

<!--en:62baf0b6-->
- **Hiệu quả của minibatch ($b = 256$):** Ước lượng hướng đi xuống dốc chỉ với $1/5{,}000$ chi phí mỗi bước.

<!--en:bb8d9199-->
- **Sự đánh đổi cốt lõi:** Chỉ lấy mẫu $b \ll n$ điểm dữ liệu sẽ bơm **nhiễu gradient** giam giữ các điểm lặp tốc độ hằng trong quả cầu nhiễu dừng.

<!--en:4d9a9224-->
::: {.slide title="Gradient lấy mẫu không chệch và phân rã nhiễu"}

<!--en:46ec1b9c-->
[Gradient ngẫu nhiên]{.kicker}

<!--en:b20edfdf-->
- **Ước lượng không chệch:** Bốc $i \sim \text{Uniform}\{1, \ldots, n\}$ cho $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$.

<!--en:4961d2a9-->
- **Phân rã tín hiệu cộng nhiễu:**
  $$\nabla f_i(\mathbf{x}_t) = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t, \qquad \mathbb{E}[\boldsymbol{\xi}_t \mid \mathbf{x}_t] = \mathbf{0}$$

<!--en:36725e0a-->
- **Nhiễu không tự triệt tiêu tại $\mathbf{x}^\star$:** Ngay cả nơi $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, từng gradient cá thể $\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$ chừng nào các mẫu còn bất đồng với nhau, liên tục hích điểm lặp tốc độ hằng văng khỏi $\mathbf{x}^\star$.

<!--en:9e8359a3-->
::: {.slide title="SGD trên thung lũng: hạ nhanh quá độ rồi lọt vào đám mây nhiễu"}

<!--en:b6f5ea38-->
[Mô phỏng trên thung lũng]{.kicker}

<!--en:d2043201-->
- Cộng nhiễu Gauss độc lập phương sai đơn vị $\xi_1, \xi_2 \sim \mathcal{N}(0, 1)$ vào thung lũng $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4.0$) tại $\eta = 0.1$ qua $300$ bước bộc lộ rõ hai pha:
  1. **Pha quá độ (bước 1–100):** Gradient tất định $\|\nabla f(\mathbf{x})\|$ áp đảo $\boldsymbol{\xi}$ và kéo điểm lặp đi từ $(-5, -2)$ về gần $(0, 0)$.
  2. **Pha dừng (từ bước 100 trở đi):** Ở gần gốc tọa độ, $\|\nabla f(\mathbf{x})\|$ co nhỏ xuống ngang mức nhiễu, nhốt điểm lặp trong đám mây kéo dẹt dọc theo trục thoải $x_1$.

<!--en:267e1984-->
::: {.slide title="Suy ra phương sai dừng của quả cầu nhiễu"}

<!--en:d187213b-->
[Truy hồi mômen bậc hai]{.kicker}

<!--en:8dfc6501-->
- **Tiến hóa 1D có nhiễu ($x_{t+1} = (1 - \eta\lambda)x_t - \eta\xi_t$):** Bình phương và lấy kỳ vọng ($\mathbb{E}[x_t\xi_t] = 0$) tách riêng phần co tất định với phần bơm nhiễu:
  $$\mathbb{E}\big[x_{t+1}^2\big] = (1 - \eta\lambda)^2\,\mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2$$

<!--en:d0335cd1-->
- **Cân bằng dừng ($0 < \eta < 2/\lambda$):** Đặt $\mathbb{E}[x_{t+1}^2] = \mathbb{E}[x_t^2] = \mathbb{E}[x_\infty^2]$ thu được **quả cầu nhiễu**:
  $$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\,\sigma^2}{\lambda\,(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$

<!--en:0f26254b-->
::: {.slide title="Ba quy luật chi phối quả cầu nhiễu dừng"}

<!--en:f3086122-->
[Diễn giải hình học]{.kicker}

<!--en:ebec19d4-->
- **1. Bảo toàn trần ổn định:** $(2 - \eta\lambda) \to 0$ khi $\eta \to 2/\lambda$; phương sai nổ tung ngay tại giới hạn tất định ($\eta < 0.5$ trên thung lũng).

<!--en:df1a209b-->
- **2. Tỷ lệ nghịch với độ cong ($\propto 1/\lambda$):** Phương thoải vừa suy giảm quá độ chậm hơn ($\eta\lambda$), vừa chịu dao động dừng rộng hơn (phương sai dọc $\lambda_1 = 0.2$ cao gấp $16\times$ so với dọc $\lambda_2 = 4.0$).

<!--en:48aa7909-->
- **3. Co giãn tuyến tính theo $\eta/b$:** Khi $\eta\lambda \ll 1$, phương sai dừng tỷ lệ với $\frac{\eta\sigma^2}{2\lambda b}$; giảm một nửa $\eta$ hoặc nhân đôi $b$ đều cắt một nửa quả cầu nhiễu.

<!--en:bfa50525-->
::: {.slide title="Mô phỏng 10 000 lượt chạy xác nhận công thức quả cầu nhiễu"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:2c6eef42-->
- Mô phỏng $10{,}000$ quỹ đạo SGD độc lập trên thung lũng ($\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$) trong $2{,}000$ bước tại $\eta = 0.1$ và $\eta = 0.05$:
  - Tại $\eta = 0.1$: phương sai đo được khớp với $\frac{\eta}{\lambda(2-\eta\lambda)} = (0.2525, 0.0156)$ trong sai số $1\%$.
  - Tại $\eta = 0.05$: phương sai phương thoải giảm một nửa về $0.1256$, còn phương sai phương dốc giảm hơn một nửa một chút ($0.0156 \to 0.0069$) do $2 - \eta\lambda_2$ tăng từ $1.6 \to 1.8$.

<!--en:b85b14de-->
::: {.slide title="Xóa bỏ sàn nhiễu: điều kiện Robbins–Monro"}

<!--en:1ce1ae4f-->
[Kích thước bước giảm dần]{.kicker}

<!--en:ca14110b-->
- **Điều kiện Robbins–Monro (1951)** để hội tụ chính xác $\mathbf{x}_t \to \mathbf{x}^\star$ dưới nhiễu:
  $$\sum_{t=1}^{\infty} \eta_t = \infty \qquad \text{and} \qquad \sum_{t=1}^{\infty} \eta_t^2 < \infty$$

<!--en:95f182c6-->
- **Ngân sách di chuyển vô hạn ($\sum \eta_t = \infty$):** Vươn tới $\mathbf{x}^\star$ từ mọi khởi tạo (bị vi phạm bởi suy giảm cấp số nhân $\eta_0\gamma^t$ vốn đóng băng sớm).

<!--en:fc1a40a4-->
- **Nhiễu tích lũy hữu hạn ($\sum \eta_t^2 < \infty$):** Co phương sai đuôi về không (đạt được nhờ $\eta_t = \frac{c}{t+t_0}$ với MSE giảm theo $O(1/t)$).

<!--en:f20670c4-->
::: {.slide title="Lấy trung bình minibatch và quy luật giảm phương sai 1/b"}

<!--en:9c96161c-->
[SGD theo minibatch]{.kicker}

<!--en:198e994a-->
SGD theo minibatch lấy trung bình gradient qua $b$ mẫu $\mathcal{B}_t$ rút ở bước $t$:

<!--en:147ba75f-->
- **Hiệp phương sai gradient từng mẫu:** Đặt $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ có tổng phương sai $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$.

<!--en:9688de18-->
- **Phương sai co giãn theo $1/b$:** Với $b$ lần rút độc lập có hoàn lại, hiệp phương sai giảm đi $b$ lần:
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}_t)}{b}$$

<!--en:d8e155e8-->
- **Bất biến quả cầu nhiễu theo $\eta / b$:** Thay $\sigma^2 \leftarrow \sigma^2 / b$ vào công thức quả cầu nhiễu cho $\mathbb{E}[x_\infty^2] \approx \frac{\eta}{b}\cdot\frac{\sigma^2}{2\lambda}$ khi $\eta\lambda \ll 1$: **nhân đôi $b$ và giảm một nửa $\eta$ sinh ra đúng cùng một quả cầu nhiễu dừng**.

<!--en:87dbd50d-->
::: {.slide title="Mất mát dư ở trạng thái dừng: vì sao độ cong tự giản ước"}

<!--en:423e5cf1-->
[Ngưỡng chững lại của quá trình học]{.kicker}

<!--en:7f25f273-->
- **Phương sai tọa độ so với độ cong mất mát:** Dọc vector riêng $k$ (độ cong $\lambda_k$, phương sai nhiễu $\sigma_k^2$), phương sai tham số dừng là $v_k \approx \frac{\eta\sigma_k^2}{2\lambda_k b}$.

<!--en:50224b03-->
- **Giản ước chính xác $\lambda_k$:** Nhân với $\frac{1}{2}\lambda_k$ trong mất mát bậc hai làm triệt tiêu $\lambda_k$ ở mọi mode: $\frac{1}{2}\lambda_k v_k = \frac{\eta\sigma_k^2}{4b}$.

<!--en:015bf6a1-->
- **Tổng mất mát dư không phụ thuộc độ cong:** Lấy tổng qua cả $d$ mode ($\sum_k \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$) cho ta:
  $$\mathbb{E}\big[f(\mathbf{x}_\infty)\big] - f(\mathbf{x}^\star) \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$$

<!--en:ffc1f205-->
::: {.slide title="Kiểm định mất mát dư trên tập dữ liệu cánh khí động NASA"}

<!--en:c4757c7b-->
[Phép đo chính xác trên dữ liệu thực]{.kicker}

<!--en:c6d27dc6-->
- Trên tập dữ liệu chuẩn hóa tiếng ồn cánh khí động NASA ($n = 1{,}500$ mẫu hầm gió, $5$ đặc trưng $+ 1$ hệ số điều chỉnh $= 6$ trọng số), hồi quy tuyến tính mất mát bình phương có ma trận Hesse và nghiệm cực tiểu $\mathbf{w}^\star$ dạng đóng chính xác:
  $$\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$$

<!--en:df5be1be-->
- Trị riêng lớn nhất là $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$, và tính toàn bộ $1{,}500$ gradient từng mẫu $\mathbf{g}_i = (\mathbf{x}_i^\top\mathbf{w}^\star - y_i)\mathbf{x}_i$ tại $\mathbf{w}^\star$ cho $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$.

<!--en:4d263c37-->
::: {.slide title="Mất mát dư đo được khớp với η tr Σ / (4b) trên dữ liệu"}

<!--en:1915288f-->
[Lý thuyết đối chiếu thực nghiệm]{.kicker}

<!--en:42cb59b7-->
- Ở kích thước batch $b = 10$ với $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) = 3.24$, công thức của ta dự báo:
  - Tại $\eta = 0.05$: cao hơn $f(\mathbf{w}^\star) \approx 0.242$ một lượng $\frac{0.05 \times 3.24}{4 \times 10} \approx 0.0041$.
  - Tại $\eta = 0.025$: $\frac{0.025 \times 3.24}{4 \times 10} \approx 0.0020$.

<!--en:6ae7b80d-->
- Lấy trung bình qua $400$ lượt chạy SGD theo minibatch độc lập trong suốt epoch thứ ba xác nhận độ khớp sát trong phạm vi $2 \times 10^{-4}$.

<!--en:c57986b6-->
::: {.slide title="Chế độ nội suy so với chế độ bị giới hạn bởi nhiễu"}

<!--en:e1123082-->
[Khi nào quả cầu nhiễu tự biến mất?]{.kicker}

<!--en:85d7b249-->
Công thức mất mát dư $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ vạch rõ hai chế độ huấn luyện khác nhau về bản chất tùy thuộc các mẫu có đồng thuận tại $\mathbf{x}^\star$ hay không:

<!--en:bf8da6ba-->
| Chế độ huấn luyện | Gradient từng mẫu tại $\mathbf{x}^\star$ | Vết nhiễu $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | Hành vi SGD tốc độ hằng | Ví dụ trong học sâu |

<!--en:6dc0a6f1-->
| **Thiếu tham số / nhãn có nhiễu** | Các mẫu bất đồng ($\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$, chỉ có $\frac{1}{n}\sum_i \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$) | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ | Chững ở mất mát dư $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$; **bắt buộc hạ $\eta_t \to 0$** | Hồi quy cánh khí động; tiền huấn luyện LLM duyệt một lượt trên kho dữ liệu lớn |

<!--en:e7b9fa1b-->
| **Chế độ nội suy** | Mô hình khớp khít mọi mẫu huấn luyện ($\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ với mọi $i$) | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ | Quả cầu nhiễu tự co rỗng khi $\mathbf{x}_t \to \mathbf{x}^\star$; **hội tụ cấp số nhân** | Mạng phân loại dư tham số huấn luyện nhiều epoch về mất mát không |

<!--en:a7f174fd-->
::: {.slide title="Lấy mẫu không hoàn lại và xáo trộn ngẫu nhiên mỗi epoch"}

<!--en:dfb30e84-->
[Bộ nạp dữ liệu trong thực tế]{.kicker}

<!--en:ac1fa555-->
Các bộ nạp dữ liệu thực tế không rút minibatch có hoàn lại; chúng hoán vị ngẫu nhiên $n$ mẫu ở mỗi epoch rồi cắt thành các minibatch rời nhau cỡ $b$:

<!--en:e094aaa5-->
- **Hiệu chỉnh phương sai quần thể hữu hạn:** Vì tổng $n$ sai số gradient từng mẫu bằng không ($\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$), các mẫu phân biệt trong cùng minibatch mang tương quan âm nhẹ ($\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\frac{\operatorname{tr}\boldsymbol{\Sigma}}{n-1}$), nhân phương sai với thừa số:
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\cdot\frac{n - b}{n - 1}$$

<!--en:db5bdb52-->
- **Kiểm tra hai đầu giới hạn:** Tại $b = 10, n = 1{,}500$, thừa số bằng $0.994 \approx 1$; tại $b = n$, phương sai triệt tiêu ($0$) đúng như hạ gradient toàn tập.

<!--en:107558b7-->
- **Triệt tiêu cấp epoch:** Xuyên suốt một lượt duyệt gồm $n/b$ bước, xáo trộn lại ngẫu nhiên buộc tổng sai số gradient bậc nhất trên cả epoch bằng không, tiếp tục thu hẹp quả cầu nhiễu dừng khi $\eta$ nhỏ (Mishchenko và cộng sự, 2020).

<!--en:d3382b4a-->
::: {.slide title="Khấu hao phần cứng: xử lý 100 mẫu tốn thời gian ngang 1 mẫu"}

<!--en:c3911eda-->
[Đo thông lượng thực thi]{.kicker}

<!--en:90a213a1-->
- Mỗi lượt cập nhật bộ tối ưu đều phải trả chi phí cố định cho điều phối Python, đồ thị autograd, khởi chạy nhân tính toán và đọc bộ nhớ trọng số không phụ thuộc vào $b$.

<!--en:af3a9895-->
- Trên tập cánh khí động $1{,}500$ mẫu ở tỷ số cố định $\eta / b = 0.005$:
  - $b = 1$ ($1{,}500$ cập nhật/epoch) và $b = 100$ ($15$ cập nhật/epoch) đều mất khoảng một mili-giây *cho mỗi lượt cập nhật*, giúp $b = 100$ **nhanh gấp $50\text{--}100\times$ mỗi epoch**.

<!--en:7298dff2-->
::: {.slide title="Hiệu quả mẫu và ngưỡng gãy vỡ của co giãn tuyến tính η ∝ b"}

<!--en:f1f4a44f-->
[Tiến triển tính trên mỗi mẫu]{.kicker}

<!--en:ac28137c-->
- **Vì sao các đường cong batch nhỏ chồng khít nhau:** Ở tỷ số cố định $\eta / b = 0.005$ và $\eta\lambda \ll 1$, $b$ bước với tốc độ $\eta/b$ co lại theo $(1 - \eta\lambda/b)^b \approx 1 - \eta\lambda$, khớp đúng một bước kích thước $\eta$ khi quy về số mẫu đã xử lý.

<!--en:bc88d1be-->
- **Gãy vỡ khi tiến gần trần độ cong $2/L$:**
  - Tại $b = 100$, $\eta = 0.5$ cho $\eta L = 0.5 \times 2.10 = 1.05$, làm phình mẫu số quả cầu nhiễu $(2 - \eta L)^{-1}$ và đẩy mất mát epoch cuối nhích tăng ($0.248$ so với $0.246$).
  - Vượt quá $b_{\max} = \frac{2/L}{0.005} \approx 190$, co giãn tuyến tính vi phạm $\eta < 2/L \approx 0.95$ và phân kỳ.

<!--en:de4be7ab-->
::: {.slide title="Kiểm tra khái niệm: quả cầu nhiễu, mất mát dư và kích thước batch"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:fdbfa154-->
Tính kết quả trong từng tình huống SGD theo minibatch sau:

<!--en:31577dd3-->
1. **Tăng gấp bốn kích thước batch:** Trong chế độ bước nhỏ ($\eta\lambda \ll 1$), nếu tăng kích thước batch từ $b = 16$ lên $b = 64$ mà giữ cố định $\eta$, mất mát dư dừng thay đổi theo thừa số nào? Còn nếu bạn đồng thời nhân $\eta$ lên $4\times$ thì sao?

<!--en:f0898de7-->
2. **Quả cầu nhiễu dị hướng so với mất mát dư đẳng hướng:** Trên thung lũng ($\lambda_1 = 0.2, \lambda_2 = 4.0$) có phương sai nhiễu gradient bằng nhau $\sigma_1^2 = \sigma_2^2 = 1$, tỷ số phương sai tọa độ dừng $\mathbb{E}[x_{\infty,1}^2] / \mathbb{E}[x_{\infty,2}^2]$ khi $\eta$ nhỏ bằng bao nhiêu, và tỷ số đóng góp của hai trục vào mất mát dư bằng bao nhiêu?

<!--en:9fba46c1-->
3. **Trần co giãn tuyến tính:** Nếu bề mặt mất mát có độ cong cực đại $L = 5.0$ và bạn tinh chỉnh được $\eta = 0.02$ tại $b = 8$ ($\eta/b = 0.0025$), tại kích thước batch $b$ bằng bao nhiêu thì quy tắc co giãn tuyến tính $\eta = 0.0025\,b$ chạm giới hạn ổn định tất định $2/L$?

<!--en:7715016c-->
::: {.slide title="Kiểm tra khái niệm: quả cầu nhiễu, mất mát dư và kích thước batch (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:3122394b-->
1. Giữ cố định $\eta$ làm mất mát dư $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ giảm đi **$4\times$**; nhân $\eta$ lên $4\times$ giữ tỷ số $\eta / b$ không đổi nên mất mát dư **giữ nguyên** (nhưng chạm tới mức sàn chỉ với ít hơn $4\times$ số bước cập nhật).

<!--en:e619d524-->
2. Phương sai tọa độ tỷ lệ với $1/\lambda$, nên $\mathbb{E}[x_{\infty,1}^2]/\mathbb{E}[x_{\infty,2}^2] \approx 4.0 / 0.2 =$ **rộng gấp $20\times$** dọc trục $x_1$; sang biểu thức mất mát dư $\frac{1}{2}\lambda_k \mathbb{E}[x_{\infty,k}^2] \approx \frac{\eta\sigma_k^2}{4b}$, $\lambda_k$ giản ước sạch nên hai trục đóng góp **ngang bằng nhau ($1:1$)**.

<!--en:4cecfc85-->
3. Giới hạn ổn định là $2/L = 2/5.0 = 0.4$, do đó quy tắc co giãn tuyến tính chạm trần tại **$b = 0.4 / 0.0025 = 160$ mẫu**.

<!--en:faf2dff9-->
::: {.slide title="Tóm tắt: hạ gradient ngẫu nhiên và theo minibatch"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:65666ad7-->
| Đại lượng / quy luật | Công thức toán học | Sự phụ thuộc theo quy mô | Ý nghĩa thực hành |

<!--en:c779ed4a-->
| **Phương sai gradient minibatch** | $\mathbb{E}\|\mathbf{g}_t - \nabla f\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\frac{n-b}{n-1}$ | Phương sai $\propto 1/b$; độ lệch chuẩn $\propto 1/\sqrt{b}$ | Tăng batch lên $100\times$ cắt độ lệch chuẩn sai số gradient đi $10\times$ |

<!--en:190a72fa-->
| **Quả cầu nhiễu dừng** | $\mathbb{E}[x_\infty^2] = \frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$ | Tỷ lệ thuận với $\eta/b$ và tỷ lệ nghịch với độ cong $\lambda$ | Các phương thoải dao động trên bán kính tham số rộng nhất |

<!--en:4f616e47-->
| **Mất mát dư dừng** | $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ | Độ cong $\lambda_k$ tự giản ước; tỷ lệ với $\eta/b$ và $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | Triệt tiêu ở mô hình nội suy ($\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)=0$); ngoài ra cần giảm tốc độ học |

<!--en:fb727913-->
| **Điều kiện Robbins–Monro** | $\sum_t \eta_t = \infty,\; \sum_t \eta_t^2 < \infty$ | $\eta_t = c/(t+t_0)$ cho $\mathbb{E}\|\mathbf{x}_t - \mathbf{x}^\star\|^2 = O(1/t)$ | Ngân sách di chuyển vô hạn + phương sai nhiễu tích lũy hữu hạn |

<!--en:1bb7e23e-->
| **Chế độ co giãn tuyến tính** | $\eta(b) \propto b$ khi $\eta L \ll 2$ | Cùng tiến độ mỗi mẫu và cùng sàn nhiễu khi giữ cố định $\eta/b$ | Khấu hao chi phí mỗi bước trên phần cứng song song tới ngưỡng $b_{\text{crit}}$ (§{sec_batch_size}) |
