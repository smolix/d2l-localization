<!--en:a8637903-->
# Adam và AdamW

<!--en:ef5fe0e6-->
Trong :numref:`sec_test_models`, SGD theo minibatch thuần túy đòi hỏi tốc độ học $\eta = 0.5$ trên `TinyLM` để đạt mức mất mát khoảng $2.1$ nat/byte. Trong khi đó, Adam với $\eta = 3 \times 10^{-3}$ – tốc độ học danh nghĩa nhỏ hơn gấp trăm lần – lại xuống tới $1.59$ nat/byte trong cùng $2{,}000$ bước, như ta sẽ đo trực tiếp dưới đây. Vì sao một bộ tối ưu có tốc độ học danh nghĩa nhỏ hơn hàng trăm lần lại huấn luyện nhanh hơn, và vì sao nó trở thành lựa chọn mặc định phổ quát cho mạng Transformer?

<!--en:894e3ede-->
Phương pháp động lượng (:numref:`sec_momentum`) lấy trung bình gradient theo thời gian nhưng vẫn áp chung một kích thước bước vô hướng duy nhất cho mọi tham số. Thế nhưng trong các mạng sâu, đặc biệt là mạng Transformer, độ lớn gradient chênh lệch nhau hàng bậc độ lớn giữa các bảng embedding, phép chiếu chú ý, các tầng MLP và tham số chuẩn hóa. **Adam** (*Adaptive Moment Estimation* – ước lượng mômen thích nghi, :citet:`Kingma.Ba.2014`) kết hợp động lượng với bộ tiền điều kiện căn trung bình bình phương (RMS) của gradient theo từng tọa độ, được phát triển nối tiếp từ **AdaGrad** :cite:`Duchi.Hazan.Singer.2011` và **RMSProp** :cite:`Tieleman.Hinton.2012`. Việc chia lượng cập nhật của mỗi tọa độ cho chính thang độ lớn gradient lịch sử của nó biến tốc độ học $\eta$ thành độ dài bước đi trực tiếp trong không gian tham số thay vì chỉ là hệ số nhân lên gradient thô.

<!--en:8315c05e-->
Tuy nhiên, chính phép chia theo từng tọa độ ấy lại làm hỏng điều chuẩn $\ell_2$ thông thường: cộng thêm $\frac{\lambda}{2}\|\mathbf{x}\|^2$ vào hàm mất mát khiến tốc độ suy giảm của mỗi trọng số bị co giãn ngược theo thang gradient của tọa độ đó. :citet:`Loshchilov.Hutter.2019` khắc phục triệt để điểm này bằng cách tách rời suy giảm trọng số khỏi bộ tiền điều kiện thích nghi, tạo nên **AdamW**. Trong mục này, chúng ta lần theo chặng phát triển từ AdaGrad và RMSProp tới Adam, đo thang độ lớn gradient theo tọa độ và đối chiếu Adam với SGD kèm động lượng trên `TinyLM`, suy ra công thức AdamW cùng thang thời gian suy giảm trọng số $\tau = 1/(\eta\lambda)$ và chuẩn cân bằng của nó, đồng thời chỉ rõ những nhóm tham số nào bắt buộc phải miễn suy giảm trọng số.

<!--en:8056206f-->
## Tốc độ học thích nghi theo từng tọa độ

<!--en:a42d48be-->
### AdaGrad và RMSProp

<!--en:1ba631ca-->
Trong các mô hình có đặc trưng thưa hoặc không đồng nhất (chẳng hạn bảng embedding của token, nơi các token phổ biến xuất hiện trong mọi minibatch còn các token hiếm chỉ thỉnh thoảng mới góp mặt), một tốc độ học toàn cục duy nhất không thể phục vụ tốt mọi tọa độ. **AdaGrad** :cite:`Duchi.Hazan.Singer.2011` tích lũy tổng cộng dồn bình phương gradient $\mathbf{s}_t$ theo từng phần tử và co giãn bước đi của mỗi tọa độ tỷ lệ nghịch với $\sqrt{\mathbf{s}_t + \epsilon}$:

<!--en:f0633bad-->
trong đó $\mathbf{s}_0 = \mathbf{0}$ và $\epsilon > 0$ giúp tránh phép chia cho số không. Trên một thung lũng song song với các trục tọa độ, việc co giãn từng tọa độ theo độ lớn gradient của riêng nó tự động triệt tiêu sự chênh lệch độ cong giữa các phương, đóng vai trò phép xấp xỉ chỉ dùng gradient cho bộ tiền điều kiện đường chéo ở :numref:`subsec_gd-preconditioning` (:numref:`subsec_mdl-per-coordinate`).

<!--en:0a169e47-->
Vì $\mathbf{s}_t$ cộng dồn bình phương gradient đơn điệu không bị chặn trên, kích thước bước hiệu dụng của AdaGrad suy giảm theo $O(t^{-1/2})$ dưới dòng gradient ngẫu nhiên kéo dài, rốt cuộc làm ngưng trệ quá trình học trên các mạng sâu phi lồi. **RMSProp** :cite:`Tieleman.Hinton.2012` thay tổng tích lũy bằng trung bình trượt hàm mũ (EMA) $\mathbf{v}_t$ của bình phương gradient trên cửa sổ $\sim 1/(1-\beta_2)$ bước:

<!--en:7ba73e1a-->
*(Lưu ý: theo ký hiệu tối ưu hóa thông dụng, $\mathbf{v}_t$ ở đây chỉ trung bình bình phương gradient bậc hai chứ không phải vector vận tốc ở :numref:`sec_momentum`.)* Nhờ quên dần các gradient quá cũ, RMSProp duy trì được kích thước bước không tiệm cận về không ngay cả với tốc độ học vừa phải $\eta = 0.4$:

<!--en:7913f864-->
Ta nhận thấy hai tính chất quan trọng của :eqref:`eq_rmsprop`:

<!--en:246c077e-->
1. **Khuếch đại bước đi ban đầu khi thiếu hiệu chỉnh độ chệch:** Vì $\mathbf{v}_0 = \mathbf{0}$, bước đầu tiên có $\mathbf{v}_1 = (1 - \beta_2)\mathbf{g}_1^2$, gây ra một cú nhảy khởi đầu quá cỡ có độ lớn $\eta/\sqrt{1-\beta_2} \approx 3.16\,\eta$ tại $\beta_2 = 0.9$ (và lên tới $31.6\,\eta$ tại $\beta_2 = 0.999$).

<!--en:a4103cec-->
2. **Độ dài bước đã chuẩn hóa:** Bất cứ khi nào gradient của một tọa độ có độ lớn tương đối ổn định, $\sqrt{v_t} \approx |g_t|$ và lượng cập nhật có độ lớn $\approx \eta$ bất kể $|g_t|$ nhỏ tới mức nào. Do đó, ở gần điểm cực tiểu, phương pháp thích nghi với tốc độ học hằng số sẽ dao động quanh một lân cận cỡ $O(\eta)$ cho tới khi $\eta$ được giảm dần theo lịch tốc độ học (:numref:`sec_scheduler`).

<!--en:7d762b3b-->
### Adam và hiệu chỉnh độ chệch

<!--en:d91eeacc-->
**Adam** :cite:`Kingma.Ba.2014` kết hợp trung bình trượt hàm mũ của mômen bậc nhất (động lượng, $\mathbf{m}_t$) với trung bình trượt hàm mũ của mômen bậc hai không quy tâm ($\mathbf{v}_t$), đồng thời áp dụng **hiệu chỉnh độ chệch** chính xác cho cả hai ước lượng. Khai triển $\mathbf{v}_t = (1-\beta_2)\sum_{s=1}^t \beta_2^{t-s}\mathbf{g}_s^2$ từ $\mathbf{v}_0 = \mathbf{0}$ cho thấy tổng các trọng số chỉ bằng $1 - \beta_2^t$ chứ không bằng $1$. Chia lần lượt cho $1 - \beta_1^t$ và $1 - \beta_2^t$ cho ta hai ước lượng mômen không chệch $\hat{\mathbf{m}}_t$ và $\hat{\mathbf{v}}_t$:

<!--en:7a1252af-->
Bước cập nhật tham số chia mômen bậc nhất đã hiệu chỉnh độ chệch cho thang RMS theo từng tọa độ $\sqrt{\hat{\mathbf{v}}_t}$:

<!--en:5c2b5f66-->
Các giá trị mặc định thông dụng là $\beta_1 = 0.9$, $\beta_2 = 0.999$ (hoặc $\beta_2 = 0.95$ khi huấn luyện mô hình ngôn ngữ lớn :cite:`brown2020language`) và $\epsilon = 10^{-8}$. Tại $t = 1$, $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ và $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, nên bước đi đầu tiên bằng đúng $-\eta\,\operatorname{sign}(\mathbf{g}_1)$.

<!--en:e2a17231-->
Tổng quát hơn, việc co giãn bất kỳ tọa độ nào của hàm mục tiêu với một hằng số dương $c > 0$ sẽ nhân cả $\hat{m}_{t,i}$ lẫn $\sqrt{\hat{v}_{t,i}}$ với $c$, giữ nguyên tỷ số giữa chúng (khi $\epsilon \to 0$). Vì vậy, **dưới bộ tối ưu Adam, $\eta$ quy định trực tiếp độ dài bước đi theo tọa độ trong không gian tham số**: một tọa độ có dấu gradient nhất quán sẽ dịch chuyển $\approx \eta$ mỗi bước, trong khi một tọa độ bị chi phối bởi nhiễu có kỳ vọng bằng không chỉ dịch chuyển $\approx \eta\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23\,\eta$.

<!--en:bf6d195e-->
Khi lập trình Adam từ đầu, ta cần duy trì bộ đếm bước $t$ cùng cặp bộ đệm $(\mathbf{m}, \mathbf{v})$ cho từng tensor tham số:

<!--en:bf97666a-->
## Adam trên mô hình ngôn ngữ

<!--en:0b5e2a05-->
### Thang độ lớn gradient và so sánh với SGD trên `TinyLM`

<!--en:55d22636-->
Vì sao co giãn theo từng tọa độ lại sống còn đối với mạng Transformer? Để đo thang độ lớn gradient trên khắp các thành phần của `TinyLM` (:numref:`subsec_tinylm`), trước hết ta nạp tập dữ liệu `WikiText103` ($b = 64$, độ dài cửa sổ $64$):

<!--en:cf723051-->
Tiếp theo, ta định nghĩa `gradients(model, data)` để tính độ lớn gradient căn trung bình bình phương (RMS) của từng tensor tham số qua $10$ minibatch, hàm `snapshot(model)` để sao lưu giá trị tham số, và khởi tạo một mô hình `TinyLM` đi kèm Adam ($\eta = 3 \times 10^{-3}$):

<!--en:a9ff1c09-->
Gom các tensor thành $8$ nhóm tham số theo chức năng bằng `rms_by_kind`, ta đối chiếu độ lớn gradient RMS của chúng tại bước $0$ và bước $500$ đặt cạnh độ dài bước Adam đã chuẩn hóa $\|\Delta\mathbf{x}\|_{\text{RMS}} / \eta$:

<!--en:4bbed372-->
Độ lớn gradient thô trải rộng tới **dải $40\times$** ngay lúc khởi tạo (từ $\sim 2 \times 10^{-4}$ ở bảng embedding của token lên tới $\sim 7 \times 10^{-3}$ ở các hệ số điều chỉnh) và vẫn giữ **dải $15\times$** tại bước $500$. Dưới SGD, một tốc độ học vô hướng duy nhất khiến các nhóm có gradient lớn nhất (hệ số điều chỉnh, LayerNorm, đầu ra dự đoán) dịch chuyển nhanh gấp $15\text{--}40\times$ so với bảng embedding; ngược lại dưới Adam, kích thước bước chuẩn hóa trên cả tám nhóm tham số nằm gọn trong một dải hẹp chỉ $2\times$ ($0.1\eta\text{--}0.3\eta$, sát với tỷ số nhiễu thuần túy $\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23$).

<!--en:9fc21fb7-->
Vì thang độ lớn gradient trong `TinyLM` nằm quanh $10^{-4}\text{--}10^{-2}$ và EMA của Adam nhân thêm hệ số $(1-\beta_1) = 0.1$, Adam tại $\eta \sim 3 \times 10^{-3}$ tạo ra các bước cập nhật tham số có độ lớn tương đương SGD kèm động lượng $0.9$ tại $\eta \sim 0.3$. Để so sánh công bằng hai bộ tối ưu qua $3$ hạt giống dùng chung, trước tiên ta thiết lập các hàm đóng tạo mô hình và bộ tối ưu `make_lm`, `make_sgd` và `make_adam`:

<!--en:b105798f-->
Sau đó ta quét SGD kèm động lượng qua $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ và quét Adam qua $\eta \in \{3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}\}$ xuất phát từ cùng bộ trọng số khởi tạo cho mỗi hạt giống:

<!--en:60a250e9-->
Tổng hợp kết quả của từng bộ tối ưu tại tốc độ học tốt nhất của nó (`best_rate`), ta so sánh miền tốc độ học dùng được (nằm trong khoảng $0.15$ nat so với mức tối ưu), số bước cần để chạm mốc $1.8$ nat, biên độ vọt mất mát lớn nhất trong một bước và đường cong mất mát làm trơn:

<!--en:7102bfae-->
Trên `TinyLM`, Adam chạm ngưỡng mất mát mục tiêu $1.8$ nat chỉ với gần một nửa số bước so với SGD kèm động lượng ($650\text{--}800$ so với $1{,}100\text{--}1{,}500$), kết thúc ở mức mất mát cuối thấp hơn, vận hành tốt trên cửa sổ tốc độ học rộng gấp $10\times$ (từ $10^{-3}$ đến $10^{-2}$) và vẫn giữ giá trị hữu hạn ngay cả tại $\eta = 3 \times 10^{-2}$ nhờ độ dài cập nhật chuẩn hóa luôn bị chặn bởi $\eta$. Ngược lại, tốc độ học tốt nhất của SGD là $\eta = 0.3$ nằm ngay sát dưới ngưỡng phân kỳ đúng một nấc lưới: các cú vọt mất mát một bước tệ nhất của nó cao gấp nhiều lần Adam, và sang tới $\eta = 0.5$ thì hầu hết các lượt chạy đều phân kỳ ra `inf`. Trên các mạng Transformer lớn hơn dùng từ vựng từ con, khoảng cách này còn nới rộng hơn nữa do tính không đồng nhất của ma trận Hesse giữa các khối :cite:`Zhang.Chen.Ding.ea.2024` và phân phối tần suất token đuôi nặng :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`.

<!--en:333a8557-->
Trong lượt chạy này, một cú vọt mất mát đã đẩy lùi một hạt giống của SGD xa tới mức nó không bao giờ chạm được mốc $1.8$.

<!--en:f11b62d5-->
### Vai trò của $\epsilon$ và giới hạn của ước lượng mômen bậc hai

<!--en:6dbe2a5b-->
Trong :eqref:`eq_adam-update`, hằng số $\epsilon$ chặn trần tốc độ học hiệu dụng tối đa của mỗi tọa độ tại $\eta / \epsilon$; ở giới hạn $\epsilon \gg \sqrt{\hat{v}_{t,i}}$, Adam suy biến về SGD kèm động lượng với kích thước bước $(1-\beta_1)\eta/\epsilon$. Ngược lại, khi $\beta_2$ quá nhỏ, ước lượng mômen bậc hai có trí nhớ ngắn sẽ đánh trọng số các gradient nhỏ xuất hiện dày đặc nặng hơn những gradient lớn ngược chiều thỉnh thoảng mới xuất hiện – hiện tượng được :citet:`Reddi.Kale.Kumar.2019` khai thác để dựng nên phản ví dụ lồi tuần hoàn nhân tạo ($+4, -1, -1$) khiến Adam với $\beta_2$ nhỏ không hội tụ (:numref:`subsec_mdl-adam-counterexample`; Bài tập :exref:`ex_adam-two-repairs-variance-estimate`). Trong thực hành, giữ $\beta_2 \in [0.95, 0.999]$ sẽ ngăn chặn bệnh lý này mà không cần tới phép lấy cực đại tích lũy đơn điệu (AMSGrad).

<!--en:faf73fbb-->
## Suy giảm trọng số tách rời (AdamW)

<!--en:7b574ad8-->
### Điều chuẩn $\ell_2$ gắn kết so với suy giảm trọng số tách rời

<!--en:6529a6bf-->
Dưới SGD thuần túy (:numref:`sec_weight_decay`), cộng thêm số hạng phạt $\ell_2$ bằng $\frac{\lambda}{2}\|\mathbf{x}\|^2$ vào hàm mục tiêu sẽ cộng $\lambda\mathbf{x}_t$ vào gradient, về mặt toán học hoàn toàn đồng nhất với phép co trọng số đi một thừa số $(1 - \eta\lambda)$ trước mỗi bước cập nhật:

<!--en:52fe8f24-->
Thế nhưng khi đưa gradient đã cộng phạt $\mathbf{g}_t + \lambda\mathbf{x}_t$ vào Adam, số hạng phạt cũng bị đem chia cho bộ tiền điều kiện theo tọa độ $\sqrt{\hat{v}_{t,i}} + \epsilon$:

<!--en:35729dec-->
Dưới điều chuẩn $\ell_2$ gắn kết này, những trọng số có gradient mất mát nhỏ bị suy giảm gắt hơn tới $10^3\times$ so với những trọng số có gradient lớn – hoặc khi $\lambda|x_{t,i}|$ áp đảo gradient mất mát, Adam tự chuẩn hóa số hạng phạt bằng chính độ lớn của nó và kéo trọng số lao về không với tốc độ $\eta$ mỗi bước cho tới khi $\lambda|x| \sim |g_{\text{loss}}|$.

<!--en:0d7dd9bb-->
:citet:`Loshchilov.Hutter.2019` đề xuất **AdamW**, tách rời hoàn toàn bước suy giảm trọng số khỏi bước cập nhật gradient thích nghi:

<!--en:3744beaf-->
trong đó $\hat{\mathbf{m}}_t$ và $\hat{\mathbf{v}}_t$ chỉ được tính thuần túy từ gradient mất mát dữ liệu $\mathbf{g}_t$.

<!--en:1d103323-->
Để đối chiếu ba cấu hình gồm không suy giảm, `Adam + l2` gắn kết và `AdamW` tách rời trên `TinyLM`, trước hết ta định nghĩa `matrix_rms` nhằm đo RMS theo từng phần tử của các ma trận trọng số 2D không phải bảng embedding, cùng `train_tracked` để ghi lại cả mất mát theo bước lẫn giá trị RMS ma trận sau mỗi $250$ bước:

<!--en:7b802673-->
Chạy cả ba cấu hình trong $1{,}000$ bước tại $\eta = 3 \times 10^{-3}$ và $\lambda = 0.1$ từ chung một hạt giống cho thấy sự khác biệt một trời một vực giữa phạt $\ell_2$ gắn kết và suy giảm trọng số tách rời:

<!--en:8f23c06c-->
Cấu hình `Adam + l2` gắn kết tại $\lambda = 0.1$ làm sụp đổ các ma trận trọng số ẩn từ mức RMS khởi tạo $0.045$ xuống $< 0.003$, phá hủy khả năng biểu diễn của mạng và mắc kẹt ở mức entropy tần suất byte đơn âm ($\sim 3.2$ nat/byte). Ngược lại, `AdamW` tách rời huấn luyện mượt mà ngang đường cơ sở không điều chuẩn trong khi vẫn chặn gọn đà phình to của trọng số.

<!--en:c41f0208-->
### Thang thời gian suy giảm và chuẩn cân bằng

<!--en:3d808424-->
Viết $\mathbf{u}_t = \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ cho hướng cập nhật đã chuẩn hóa của Adam và khai triển :eqref:`eq_adamw` qua $t$ bước cho ta

<!--en:b2eb197f-->
Như vậy, AdamW biểu diễn bộ tham số $\mathbf{x}_t$ dưới dạng trung bình trượt có trọng số mũ của các bước cập nhật trong quá khứ với hệ số suy giảm $1 - \eta\lambda \approx e^{-\eta\lambda}$ và **thang thời gian suy giảm** đặc trưng là

<!--en:b9b66ece-->
bước :cite:`Wang.Aitchison.2025`. Tại $\eta = 3 \times 10^{-3}$ và $\lambda = 0.1$, thang thời gian suy giảm là $\tau = 1 / 0.0003 \approx 3{,}333$ bước. Xuyên suốt một lượt huấn luyện dài $T$ bước, suy giảm trọng số tác động qua $T / \tau = T\eta\lambda$ thang thời gian.

<!--en:6c1dcbd9-->
Trên những lượt chạy dài hơn $\tau = 1/(\eta\lambda)$, bộ trọng số khởi tạo ban đầu phai nhạt dần và mỗi tọa độ $x_{t,i}$ tiến tới một **chuẩn cân bằng** ngẫu nhiên, nơi lượng co mỗi bước $\eta\lambda x_{t,i}$ cân bằng với lượng bơm từ các cập nhật chuẩn hóa $-\eta n_{t,i}$ (với $n_{t,i} = g_{t,i}/\sqrt{\hat{v}_{t,i}}$ có trung bình bình phương đơn vị $\sigma^2 \approx 1$). Theo đúng hệ thức truy hồi phương sai như quả cầu nhiễu của SGD (:numref:`sec_sgd`) khi thay độ cong bằng $\lambda_{\text{decay}}$:

<!--en:fc419ecd-->
Việc neo ổn định độ lớn trọng số RMS quanh $\text{RMS}(\mathbf{x}_\infty) \propto \sqrt{\eta / (2\lambda)}$ giúp ổn định **tốc độ cập nhật góc tương đối** của các ma trận trọng số đứng trước tầng chuẩn hóa ở mức $\eta / \text{RMS}(\mathbf{x}_\infty) \propto \sqrt{2\eta\lambda}$ (*cân bằng quay*, :citet:`Kosson.Messmer.Jaggi.2024`), ngăn không cho trọng số không điều chuẩn phình lên tự do theo bước đi ngẫu nhiên $\sqrt{t}$ – vốn sẽ làm kích thước bước góc hiệu dụng suy giảm theo $1/\sqrt{t}$ trong các đợt tiền huấn luyện dài :cite:`DAngelo.Andriushchenko.Varre.ea.2024`. Khi quét tìm $\eta$, việc giữ cố định tỷ lệ co mỗi bước $s = \eta\lambda$ (và kéo theo giữ cố định thang thời gian $\tau = 1/s$) giúp tách rời bài toán tìm tốc độ học khỏi thang thời gian suy giảm :cite:`Loshchilov.Hutter.2019,Wang.Aitchison.2025,Bergsma.Dey.Gosal.ea.2025b`.

<!--en:04ee3719-->
### Tham số miễn suy giảm trọng số và bộ nhớ trạng thái bộ tối ưu

<!--en:6842756a-->
Các quy trình huấn luyện Transformer tiêu chuẩn chỉ áp dụng suy giảm trọng số tách rời lên các ma trận trọng số và miễn trừ cho hệ số điều chỉnh cùng các tham số chuẩn hóa. Mô hình OLMo 2 miễn trừ thêm cả các bảng embedding, và ta áp dụng lựa chọn đó tại đây. Khi ấy, suy giảm trọng số **chỉ tác động lên các ma trận chiếu 2D nội bộ** (chiếm $90\%$ số tham số của `TinyLM`), trong khi hai nhóm tham số sau được miễn trừ ($\lambda = 0$):

<!--en:834db49d-->
1. **Các hệ số điều chỉnh 1D cùng vector hệ số nhân và độ dịch của LayerNorm/RMSNorm:** Các hệ số co giãn của tầng chuẩn hóa khởi tạo quanh $1$ và điều khiển trực tiếp phương sai đặc trưng; kéo chúng suy giảm về không chỉ làm biến dạng kích hoạt của tầng chứ không giúp điều tiết tốc độ cập nhật góc.

<!--en:9fba5b40-->
2. **Các bảng embedding của token và vị trí (quy tắc miễn trừ của OLMo 2):** Mỗi hàng embedding của token chỉ nhận gradient khi token đó xuất hiện trong minibatch, trong khi suy giảm tách rời lại co mọi hàng ở mọi bước, làm sụp đổ biểu diễn của các token hiếm và thổi phồng gradient LayerNorm ở các tầng phía sau :cite:`OLMo.2025`.

<!--en:ef05da27-->
### Bộ nhớ trạng thái bộ tối ưu

<!--en:22924577-->
Cuối cùng, việc duy trì hai bộ đệm $(\mathbf{m}_t, \mathbf{v}_t)$ trên từng tham số làm tăng gấp đôi dung lượng bộ nhớ tĩnh dành cho tham số. Ở định dạng dấu phẩy động 32-bit ($4$ byte cho mỗi số vô hướng), mỗi tham số huấn luyện được tiêu tốn **$16$ byte** bộ nhớ thiết bị: $4$ byte cho tham số $\mathbf{x}$, $4$ byte cho gradient $\mathbf{g}$ và $8$ byte cho trạng thái AdamW $(\mathbf{m}, \mathbf{v})$ (:numref:`sec_memory_precision`). Với một mô hình $10^9$ tham số, riêng trạng thái của bộ tối ưu đã ngốn $8\text{ GB}$ trước cả khi lưu bất kỳ giá trị kích hoạt nào. Đóng băng tham số (loại khỏi danh sách cập nhật của bộ tối ưu) hoặc lượng tử hóa / phân tích nhân tử $(\mathbf{m}, \mathbf{v})$ sẽ trực tiếp triệt tiêu hoặc nén phần chi phí $8$ byte trên mỗi tham số này.

<!--en:d7363093-->
Trong khi AdamW chuẩn hóa độc lập từng phần tử trọng số đơn lẻ, các ma trận trọng số 2D thực chất vận hành như những toán tử tuyến tính tác động lên vector kích hoạt. :numref:`sec_muon` đặt câu hỏi liệu ta có thể làm tốt hơn nữa bằng cách chuẩn hóa lượng cập nhật của mỗi ma trận trọng số 2D như một toán tử chỉnh thể thay vì chuẩn hóa rời rạc từng phần tử một.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:45a7a112-->
**AdaGrad** co giãn mỗi tọa độ tỷ lệ nghịch với căn bậc hai tổng tích lũy bình phương gradient của nó, **RMSProp** thay tổng không bị chặn đó bằng trung bình trượt hàm mũ có rò rỉ $\mathbf{v}_t$, còn **Adam** bổ sung động lượng mômen bậc nhất $\mathbf{m}_t$ đi kèm hai thừa số hiệu chỉnh độ chệch $1 - \beta_1^t$ và $1 - \beta_2^t$. Phép chia $\hat{\mathbf{m}}_t$ cho $\sqrt{\hat{\mathbf{v}}_t}$ giúp Adam bất biến trước mọi phép co giãn đường chéo của gradient, biến $\eta$ thành độ dài bước tọa độ trực tiếp trong không gian tham số và san bằng độ lớn cập nhật giữa các nhóm tham số của Transformer vốn có gradient thô chênh nhau tới $15\text{--}40\times$. **AdamW** tách rời suy giảm trọng số $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t}+\epsilon)$ khỏi bộ tiền điều kiện thích nghi, thiết lập thang thời gian suy giảm đồng đều $\tau = 1/(\eta\lambda)$, mức RMS trọng số cân bằng tỷ lệ với $\sqrt{\eta/(2\lambda)}$ và bước quay góc tương đối ổn định tỷ lệ với $\sqrt{2\eta\lambda}$. Các quy trình tiêu chuẩn chỉ áp dụng suy giảm lên ma trận trọng số 2D trong khi miễn trừ hệ số điều chỉnh 1D cùng tham số chuẩn hóa (và miễn cả bảng embedding theo OLMo 2), với cặp bộ đệm $(\mathbf{m}_t, \mathbf{v}_t)$ chiếm $8$ trên tổng số $16$ byte cho mỗi tham số huấn luyện ở định dạng `float32`.

<!--en:2294243a-->
## Bài tập

<!--en:8a807910-->
1. [code] **Phép quay hệ tọa độ so với bất biến thang đo đường chéo.**
    1. Hãy kiểm chứng bằng `adam_2d` trên `d2l.f_valley` rằng Adam bất biến khi nhân hàm mục tiêu với hằng số $c > 0$ (với $c \gg \epsilon$) cũng như khi đổi $\lambda_2$ từ $4$ lên $400$.
    1. Hãy xoay thung lũng đi góc $45^\circ$ thông qua hàm $f(\mathbf{x}) = 0.05(x_1 + x_2)^2 + (x_1 - x_2)^2$. Hãy chạy `adagrad_2d`, `rmsprop_2d` và `adam_2d` tại $\eta = 0.4$ trong $2{,}000$ bước trên cả thung lũng chưa xoay lẫn đã xoay (kèm trường hợp $\lambda_2 = 400$), rồi giải thích vì sao việc xoay cơ sở vector riêng lệch khỏi các trục tọa độ lại làm tái xuất tính kém điều kiện đối với mọi bộ tiền điều kiện đường chéo.
   :exlabel:`ex_adam-rotation`

<!--en:5dab189c-->
1. [code] **Chu trình giới hạn tốc độ học hằng số và AMSGrad.** ●
    1. Hãy chứng minh rằng nếu một tọa độ 1D dao động đan dấu dạng $x_t = (-1)^t a$ trên hàm $f(x) = \frac{\lambda}{2}x^2$ dưới Adam, thì biên độ dao động của nó bằng $a = \frac{1-\beta_1}{1+\beta_1}\frac{\eta}{2}$ và hoàn toàn độc lập với $\lambda$.
    1. Hãy chạy `adam_2d` trên `f_valley` trong $20{,}000$ bước và giải thích vì sao điểm lặp tiến sát gốc tọa độ tới phạm vi $10^{-40}$ chừng nào $\hat{v}_t$ còn nhớ các gradient ban đầu, rồi bất ngờ bị bật văng ra ngay khi $\hat{v}_t$ suy giảm xuống dưới ngưỡng ổn định động lượng. Hãy kiểm chứng rằng việc thay $\hat{v}_t$ bằng $\max_{s \le t} \hat{v}_s$ (AMSGrad) ngăn chặn được hiện tượng bật văng này.
   :exlabel:`ex_adam-constant-rate`

<!--en:661a48c7-->
1. [extended] **Token phổ biến, token hiếm và tốc độ học theo từng nhóm.**
    1. Theo hướng của :citet:`Kunstner.Yadav.Milligan.ea.2024`, hãy chia $256$ giá trị byte của `WikiText103` thành nhóm token phổ biến ($\ge 0.1\%$) và nhóm token hiếm ($< 0.1\%$), rồi so sánh mất mát kiểm định trên từng nhóm dưới SGD kèm động lượng đã tinh chỉnh, Adam và phép hạ theo dấu kèm động lượng ($\eta\,\operatorname{sign}(\mathbf{m}_t)$).
       :exlabel:`ex_adam-frequent-and-rare-tokens`
    1. Hãy gán tốc độ học riêng cho từng nhóm trong ba nhóm tham số của `TinyLM` (bảng embedding, ma trận 2D, vector 1D) dưới SGD kèm động lượng, và đo xem co giãn ở cấp độ nhóm thu hẹp được bao nhiêu phần khoảng cách SGD–Adam so với co giãn ở cấp độ từng tọa độ.
       :exlabel:`ex_adam-per-group-learning-rates`

<!--en:0765ea34-->
1. [code] **Gradient tuần hoàn đối kháng và các biện pháp sửa ước lượng mômen bậc hai.** Trên dãy hàm tuần hoàn chu kỳ 3 gồm $f_t(x) = 4x$ (khi $t \equiv 1 \pmod 3$) và $f_t(x) = -x$ trong các trường hợp còn lại trên miền $x \in [-1, 1]$ :cite:`Reddi.Kale.Kumar.2019`, hãy chạy Adam với $\beta_1 = 0, \beta_2 = 1/17, \eta_t = 0.5/\sqrt{t}$ và so sánh kết quả với AMSGrad cùng Yogi :cite:`Zaheer.Reddi.Sachan.ea.2018`.
   :exlabel:`ex_adam-two-repairs-variance-estimate`

<!--en:dc804bc8-->
1. **Hai giới hạn của AdamW và trạng thái cân bằng quay.**
   :exlabel:`ex_adamw-two-limits`
    1. Xét phương trình truy hồi $x_{t+1} = (1 - \eta\lambda)x_t - \eta n_t$, hãy suy ra điểm cân bằng tất định $|x_\infty| = 1/\lambda$ khi $n_t = -1$ là hằng số, trạng thái cân bằng nhiễu trung bình không $\mathbb{E}[x_\infty^2] \approx \eta/(2\lambda)$ khi $n_t$ độc lập cùng phân phối có $\mathbb{E}[n_t]=0, \mathbb{E}[n_t^2]=1$, và cân bằng hỗn hợp $\mathbb{E}[x_\infty^2] \approx \bar{n}^2/\lambda^2 + \eta/(2\lambda)$ khi $n_t = \bar{n} + \xi_t$.
    1. Hãy mô phỏng $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\mathbf{u}_t$ trong $\mathbb{R}^{1000}$ với $\mathbf{u}_t \perp \mathbf{x}_t$ :cite:`Kosson.Messmer.Jaggi.2024` để kiểm chứng rằng RMS ở trạng thái cân bằng khớp với $\sqrt{\eta/(2\lambda)}$ và góc quay mỗi bước khớp với $\sqrt{2\eta\lambda}$.

<!--en:6ca9574e-->
1. [code] **Tìm kiếm đồng thời $(\eta, \lambda)$ và miễn trừ nhóm tham số.** ●
    1. Hãy huấn luyện `TinyLM` trên $8{,}000$ cửa sổ chồng lấp của `d2l.TimeMachine` trong $800$ bước qua lưới $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ và $\lambda$, đối chiếu cách tham số hóa trực tiếp theo $\lambda$ với cách tham số hóa theo tỷ lệ co mỗi bước $s = \eta\lambda$.
       :exlabel:`ex_adamw-joint-search`
    1. Hãy so sánh perplexity kiểm định trên `WikiText103` tại $\lambda \in \{0.5, 1.0\}$ giữa trường hợp áp dụng suy giảm lên toàn bộ tham số và trường hợp chỉ suy giảm các ma trận trọng số 2D (:numref:`subsec_adamw-what-not-to-decay`), đồng thời xác định xem việc miễn trừ bảng embedding hay miễn trừ các vector 1D đóng góp phần lớn mức cải thiện.
       :exlabel:`ex_adamw-exemptions`

<!--en:0b71c54f-->
[Thảo luận](https://d2l.discourse.group/t/1078)

<!--en:d5ba59f0-->
[Thảo luận](https://d2l.discourse.group/t/1079)

<!--en:2ecbc1b4-->
Phương pháp tốc độ học thích nghi: AdaGrad, RMSProp, Adam và AdamW<br>**co giãn RMS theo từng tọa độ · hiệu chỉnh độ chệch · bất biến độ dài bước · suy giảm trọng số tách rời · thang thời gian và chuẩn cân bằng**

<!--en:97a0d94f-->
::: {.slide title="Vì sao Transformer cần tốc độ học theo từng tọa độ"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:08656d77-->
- **Chênh lệch gradient 40× giữa các tầng:** Trong mạng Transformer, độ lớn gradient thô chênh nhau $15\text{--}40\times$ giữa embedding của token, phép chiếu chú ý, các tầng MLP và tham số LayerNorm – làm bảng embedding bị bỏ đói dưới bất kỳ bước nhảy SGD vô hướng nào.

<!--en:93b5e1ac-->
- **Tiền điều kiện RMS thích nghi:** Chia lượng cập nhật của mỗi tọa độ cho thang gradient RMS lịch sử biến $\eta$ thành **độ dài bước tọa độ trực tiếp trong không gian tham số** ($\eta^\star \approx 3 \times 10^{-3}$ so với $0.5$ của SGD) và đòi hỏi **tách rời suy giảm trọng số** (AdamW).

<!--en:3b357688-->
::: {.slide title="AdaGrad: tiền điều kiện bằng tổng tích lũy bình phương gradient"}

<!--en:a292733c-->
[Co giãn theo từng tọa độ]{.kicker}

<!--en:b6dc4e9f-->
**AdaGrad** (Duchi và cộng sự, 2011) tích lũy tổng cộng dồn bình phương gradient theo từng phần tử $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2$ từ $\mathbf{s}_0 = \mathbf{0}$ và co giãn mỗi tọa độ tỷ lệ nghịch với $\sqrt{\mathbf{s}_t + \epsilon}$:

<!--en:765af9e7-->
- **Đặc trưng hiếm so với đặc trưng phổ biến:** Các tọa độ ít được cập nhật (ví dụ embedding của token hiếm) giữ mẫu số $\sqrt{s_{t,i}}$ nhỏ và bước trọn vẹn mỗi khi đặc trưng đó xuất hiện.

<!--en:78de294a-->
- **Tự động tiền điều kiện dọc theo trục:** Vì $|g_i| = \lambda_i |x_i|$ tỷ lệ thuận với độ cong, phép chia cho $\sqrt{s_{t,i}}$ triệt tiêu chênh lệch $\kappa = 20$ giữa $x_1$ và $x_2$ trên thung lũng.

<!--en:876d2768-->
::: {.slide title="RMSProp: trung bình trượt có rò rỉ của bình phương gradient"}

<!--en:dd0f2e3d-->
[Quên các gradient quá cũ]{.kicker}

<!--en:0e4e33d1-->
- **Vì sao AdaGrad chững lại trên mạng sâu:** Vì $\mathbf{s}_t = \sum_{s=1}^t \mathbf{g}_s^2$ tăng đơn điệu không bị chặn ($\mathbf{s}_t \propto t$), kích thước bước hiệu dụng của AdaGrad suy giảm theo $O(t^{-1/2})$ và làm việc học dừng quá sớm.

<!--en:147142ef-->
- **RMSProp** (Tieleman và Hinton, 2012) thay tổng tích lũy bằng trung bình trượt hàm mũ (EMA) trên cửa sổ nhớ $\tau_2 = \frac{1}{1-\beta_2}$ bước:
  $$\mathbf{v}_t = \beta_2\,\mathbf{v}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t^2$$

<!--en:b6acf52a-->
- Nhờ quên các gradient cũ ($\beta_2 = 0.9 \implies 10$ bước cửa sổ nhớ), RMSProp duy trì kích thước bước không tắt dần và hội tụ nhanh trên thung lũng tại $\eta = 0.4$.

<!--en:06425692-->
::: {.slide title="Hai hệ quả của chuẩn hóa RMS chưa hiệu chỉnh độ chệch"}

<!--en:e6a92478-->
[Bước nhảy đầu quá lớn và dao động cuối kỳ]{.kicker}

<!--en:88ac056d-->
- **1. Khuếch đại bước đi lúc khởi động lạnh:** Từ $\mathbf{v}_0 = \mathbf{0}$, bước 1 tính $\mathbf{v}_1 = (1-\beta_2)\mathbf{g}_1^2$, tạo ra cú nhảy quá cỡ $|\Delta x_{1,i}| = \frac{\eta}{\sqrt{1-\beta_2}}$ ($3.16\,\eta$ tại $\beta_2=0.9$; **$31.6\,\eta$** tại $\beta_2=0.999$).

<!--en:cca5b714-->
- **2. Bước đi cuối kỳ không tự tắt dần:** Gần điểm cực tiểu nơi $|g_t|$ ổn định cục bộ, $\sqrt{v_t} \approx |g_t|$ khiến cập nhật trở thành $-\eta\,\operatorname{sign}(g_t)$ có độ dài cố định $\eta$, nhảy qua lại trong miền $\pm\eta/2$ cho tới khi $\eta_t \to 0$ (§{sec_scheduler}).

<!--en:24d3e5ec-->
::: {.slide title="Adam: mômen bậc nhất và bậc hai có hiệu chỉnh độ chệch"}

<!--en:f96f640d-->
[Ước lượng mômen thích nghi]{.kicker}

<!--en:c1f6dae8-->
- **Hai trung bình trượt song hành ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$):**
  $$\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$$

<!--en:4943e33f-->
- **Cập nhật đã hiệu chỉnh độ chệch:**
  $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$$

<!--en:229f5793-->
- Chia cho $1 - \beta^t$ giúp chuẩn hóa tổng trọng số cấp số nhân tại mọi bước $t \ge 1$ (mặc định: $\beta_1 = 0.9, \beta_2 \in \{0.95, 0.999\}, \epsilon = 10^{-8}$).

<!--en:d42b4cf0-->
::: {.slide title="Bất biến thang đo: η là độ dài bước tọa độ trực tiếp"}

<!--en:ec0cc5fe-->
[Hình học của Adam]{.kicker}

<!--en:5d1ad436-->
- **Độ lớn chính xác ở bước 1:** Tại $t = 1$, $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ và $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, nên với $\sqrt{\hat{v}_{1,i}} \gg \epsilon$:
  $$\Delta x_{1,i} = -\eta\,\frac{g_{1,i}}{|g_{1,i}|} = -\eta\,\operatorname{sign}(g_{1,i})$$
  Mọi tọa độ đều dịch chuyển đúng **$\pm\eta$** ở bước 1 (đi theo đường chéo $45^\circ$ trên thung lũng).

<!--en:e58d319f-->
- **Bất biến co giãn đường chéo:** Nhân hàm mất mát hoặc co giãn tọa độ $i$ với $c > 0$ sẽ kéo theo $g_{t,i} \to c\,g_{t,i}$, $\hat{m}_{t,i} \to c\,\hat{m}_{t,i}$ và $\sqrt{\hat{v}_{t,i}} \to c\sqrt{\hat{v}_{t,i}}$, giản ước hoàn toàn $c$ khỏi tỷ số.

<!--en:1dadfca4-->
- **Cận độ dài bước:** Gradient bền bỉ cùng chiều bước $\approx \eta$; nhiễu có kỳ vọng bằng không bước $\approx \eta\sqrt{\frac{1-\beta_1}{1+\beta_1}} \approx 0.23\,\eta$.

<!--en:f8055ce6-->
::: {.slide title="Lập trình Adam từ đầu"}

<!--en:a4fbb6b9-->
[Lập trình mã nguồn]{.kicker}

<!--en:ff77a51e-->
Mỗi tensor tham số huấn luyện được lưu một bộ đếm bước $t$ cùng hai bộ đệm $(\mathbf{m}, \mathbf{v})$ có cùng kích thước với nó:

<!--en:645d6589-->
::: {.slide title="Chênh lệch gradient 40× so với chênh lệch bước Adam 2×"}

<!--en:b4ea92bb-->
[Thang độ lớn gradient trong TinyLM]{.kicker}

<!--en:d0ff0f1d-->
- Đo độ lớn gradient RMS qua $10$ minibatch cho cả $8$ nhóm tham số chức năng của `TinyLM` phơi bày lý do SGD dùng một tốc độ học vô hướng gặp khó khăn:
  - **Tại bước 0:** Gradient RMS thô trải trên **dải $40\times$** (từ $2 \times 10^{-4}$ ở `token_emb` lên tới $7 \times 10^{-3}$ ở `biases`).
  - **Tại bước 500:** Gradient RMS vẫn trải rộng **dải $15\times$**.

<!--en:7d8bb88a-->
- **Sự san bằng của Adam:** Chia cho $\sqrt{\hat{\mathbf{v}}_t}$ nén lượng cập nhật tham số RMS thực tế $\|\Delta\mathbf{x}\|_{\text{RMS}}/\eta$ trên cả $8$ nhóm vào một **dải hẹp $2\times$ ($0.12\text{--}0.28\,\eta$)**.

<!--en:500c43fe-->
::: {.slide title="Quét tốc độ học: Adam so với SGD kèm động lượng" layout="tall-output"}

<!--en:529d752a-->
[So sánh trên lưới 3 hạt giống]{.kicker}

<!--en:2cf95604-->
- Quét SGD kèm động lượng ($\beta = 0.9$) trên $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ và Adam trên $\eta \in \{3{\times}10^{-4}, 10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}\}$ qua $3$ hạt giống ($2{,}000$ bước trên `TinyLM`):
  - **Dịch chuyển thang danh nghĩa 100×:** Tốc độ học tốt nhất của SGD là $\eta = 0.3$, còn của Adam là $\eta = 3 \times 10^{-3}$ ($\approx 0.1 \times \frac{0.3}{\text{scale}}$).
  - **Suy giảm êm ở tốc độ học cao:** SGD hầu hết phân kỳ ra `inf` ngay tại $\eta = 0.5$ (chưa đầy $2\times$ trên mức tối ưu), trong khi Adam vẫn hữu hạn ngay cả ở $\eta = 3 \times 10^{-2}$ ($10\times$ trên mức tối ưu) nhờ độ dài bước bị chặn bởi $\eta$.

<!--en:4c7a976b-->
::: {.slide title="Adam đạt mất mát mục tiêu chỉ với nửa số bước của SGD"}

<!--en:511a36d4-->
[Tốc độ, miền ổn định và độ bền]{.kicker}

<!--en:9a0443fd-->
- Đối chiếu $3$ lượt chạy tại tốc độ học tốt nhất của mỗi bộ tối ưu cho thấy ba ưu thế rõ rệt của Adam trên `TinyLM`:
  1. **Tốc độ hội tụ:** Chạm mốc $1.8$ nat sau **$650\text{--}775$ bước** so với $1{,}125\text{--}1{,}550+$ bước của SGD kèm động lượng.
  2. **Miền tốc độ học dùng được (trong phạm vi $+0.15$ nat):** **Dải rộng $10\times$** ($10^{-3}$ đến $10^{-2}$) so với chỉ một hoặc hai điểm lưới ($0.1$--$0.3$) của SGD.
  3. **Khả năng chịu vọt mất mát:** Mức tăng mất mát một bước tệ nhất chỉ quanh $0.2$ nat dưới Adam ở mọi lượt chạy, so với mức lên tới $1\text{--}1.7$ nat dưới SGD.

<!--en:9003682e-->
::: {.slide title="Hạ theo dấu, vai trò của ε và bệnh lý khi β₂ nhỏ"}

<!--en:6b3e6a18-->
[Cơ chế và các trường hợp biên]{.kicker}

<!--en:2bef4448-->
- **Adam như phép hạ theo dấu có làm trơn:** Đặt $\beta_1 = \beta_2 = 0, \epsilon = 0$ cho $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\operatorname{sign}(\mathbf{g}_t)$; thêm động lượng vào phép hạ theo dấu tái hiện đúng ưu thế của Adam trước SGD trên Transformer (Kunstner và cộng sự, 2023).

<!--en:2a04100f-->
- **$\epsilon$ đóng vai trò trần tốc độ học:** $\frac{\eta}{\sqrt{\hat{v}_{t,i}} + \epsilon} \le \frac{\eta}{\epsilon}$; khi $\epsilon \gg \sqrt{\hat{v}_{t,i}}$, Adam trở về SGD kèm động lượng với tốc độ học $(1-\beta_1)\eta/\epsilon$.

<!--en:99be6189-->
- **Vì sao $\beta_2$ không được quá nhỏ (Reddi và cộng sự, 2018):** $\beta_2$ có trí nhớ ngắn để các gradient lớn thưa thớt thổi phồng $\sqrt{v_t}$ trong khi các gradient nhỏ ngược chiều lại bước đi xa hơn; giữ $\beta_2 \in [0.95, 0.999]$ ngăn chặn hiện tượng này.

<!--en:7907a72e-->
::: {.slide title="Vì sao điều chuẩn ℓ₂ thông thường thất bại dưới Adam"}

<!--en:03107fc6-->
[Suy giảm gắn kết so với tách rời]{.kicker}

<!--en:c893ee44-->
- **Phạt $\ell_2$ gắn kết bên trong Adam ($\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{x}_t$):** Chia số hạng phạt suy giảm cho bộ tiền điều kiện của từng tọa độ:
  $$\Delta x_{t,i}^{\text{decay}} = -\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; x_{t,i}$$

<!--en:fa580a0d-->
- **Bệnh lý:** Các trọng số có gradient mất mát nhỏ bị suy giảm mạnh hơn tới $10^3\times$ so với các trọng số đang hoạt động mạnh – hoặc tự chuẩn hóa số hạng phạt bằng chính nó để ép $x_{t,i} \to 0$ với tốc độ $\eta$/bước.

<!--en:6271520a-->
::: {.slide title="AdamW: tách rời suy giảm trọng số khỏi bộ tiền điều kiện"}

<!--en:f660ab7a-->
[Loshchilov và Hutter (2019)]{.kicker}

<!--en:9cc0fb60-->
**AdamW** tính $\hat{\mathbf{m}}_t$ và $\hat{\mathbf{v}}_t$ thuần túy từ gradient mất mát dữ liệu $\mathbf{g}_t$ rồi nhân trực tiếp hệ số co đồng đều $(1 - \eta\lambda)$ lên bộ trọng số:

<!--en:cc222010-->
::: {.slide title="Điều chuẩn ℓ₂ gắn kết làm sụp ma trận trọng số; AdamW huấn luyện tốt"}

<!--en:009ce442-->
[So sánh 1000 bước tại λ = 0.1]{.kicker}

<!--en:7dc766a7-->
- Huấn luyện `TinyLM` trong $1{,}000$ bước tại $\eta = 3 \times 10^{-3}$ và $\lambda = 0.1$ từ cùng bộ trọng số khởi tạo (RMS ma trận ban đầu $= 0.0447$):
  - **Không suy giảm ($\lambda = 0$):** Mất mát cuối **$\approx 1.74$ nat**; RMS ma trận tăng lên $0.108\text{--}0.110$.
  - **Tách rời `AdamW` ($\lambda = 0.1$):** Mất mát cuối **$1.72\text{--}1.74$ nat**; RMS ma trận được kìm gọn ở $0.097\text{--}0.100$.
  - **Gắn kết `Adam + ℓ2` ($\lambda = 0.1$):** Đánh sụp RMS ma trận tới $16\times$ xuống chỉ còn **$0.0027\text{--}0.0028$**, xóa sạch biểu diễn nội bộ khiến mô hình kẹt cứng ở **$3.15\text{--}3.16$ nat** (entropy tần suất byte đơn âm $3.18$).

<!--en:0c147f33-->
::: {.slide title="Khai triển AdamW: thang thời gian suy giảm τ = 1/(ηλ)"}

<!--en:fee52234-->
[Trọng số là EMA của chuỗi cập nhật]{.kicker}

<!--en:868cda0b-->
- **EMA khai triển của các bước cập nhật chuẩn hóa $\mathbf{u}_s = \frac{\hat{\mathbf{m}}_s}{\sqrt{\hat{\mathbf{v}}_s}+\epsilon}$ (Wang và Aitchison, 2025):**
  $$\mathbf{x}_t = (1 - \eta\lambda)^t\,\mathbf{x}_0 - \eta\sum_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\,\mathbf{u}_s$$

<!--en:6e56b88b-->
- **Thang thời gian suy giảm trọng số:** $\tau = \frac{1}{\eta\lambda}$ bước ($3{,}333$ bước tại $\eta = 3 \times 10^{-3}, \lambda = 0.1$).

<!--en:57162f92-->
- **Tách rời siêu tham số:** Khi quét $\eta$, giữ cố định tỷ lệ co mỗi bước $s = \eta\lambda = 1/\tau$ ($\lambda = s/\eta$).

<!--en:97489e78-->
::: {.slide title="Chuẩn trọng số cân bằng và cân bằng quay"}

<!--en:0c89e46d-->
[Động lực trọng số ở trạng thái dừng]{.kicker}

<!--en:05498d7d-->
- **Cân bằng chuẩn ngẫu nhiên ($t \gtrsim 2\tau$):** Cân bằng giữa phép co $(1-\eta\lambda)x_t$ và bước nhảy có RMS đơn vị $-\eta n_t$ cho ta:
  $$\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}}$$

<!--en:6f0e8879-->
- **Vì sao $\lambda = 0$ làm chậm việc học theo góc:** Khi không suy giảm, $\text{RMS}(\mathbf{x}_t) \propto \eta\sqrt{t}$ phình lên theo bước đi ngẫu nhiên, làm bước góc tương đối qua các tầng con LayerNorm bất biến thang đo co lại theo $1/\sqrt{t}$.

<!--en:1bac190d-->
- **Cân bằng quay (Kosson và cộng sự, 2024):** Dưới AdamW, $\frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ giữ giá trị hằng định qua các tầng.

<!--en:b124f4ce-->
::: {.slide title="Các tham số miễn suy giảm trọng số và bộ nhớ trạng thái"}

<!--en:e0039170-->
[Nhóm tham số và dung lượng 16 byte]{.kicker}

<!--en:a1eb5ac6-->
- **Chỉ suy giảm các ma trận chiếu 2D nội bộ ($90\%$ của `TinyLM`):** nhóm miễn trừ đầu là thông lệ chuẩn, nhóm thứ hai theo OLMo 2.
  - **Miễn trừ hệ số điều chỉnh 1D và hệ số nhân/dịch LayerNorm ($\lambda = 0$):** Hệ số nhân LayerNorm điều khiển trực tiếp phương sai đặc trưng quanh $1.0$; làm suy giảm chúng sẽ gây méo kích hoạt.
  - **Miễn trừ bảng embedding của token và vị trí ($\lambda = 0$):** Các hàng token hiếm chỉ nhận gradient khi được lấy mẫu, nên suy giảm ở mọi bước sẽ đánh sụp embedding hiếm và thổi phồng gradient LayerNorm phía sau (OLMo 2, 2025).

<!--en:9a600dad-->
- **16 byte mỗi tham số ở `float32`:** Trọng số ($4\text{ B}$) $+$ gradient ($4\text{ B}$) $+$ trạng thái AdamW $\mathbf{m}, \mathbf{v}$ ($8\text{ B}$) $= 16\text{ B}$ (riêng trạng thái bộ tối ưu đã chiếm $8\text{ GB}$ cho mô hình $1\text{B}$ tham số).

<!--en:c011b1f1-->
::: {.slide title="Kiểm tra khái niệm: hiệu chỉnh độ chệch, thang thời gian và VRAM"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:4ef5ca81-->
Kiểm tra mức độ nắm bài qua ba phép tính cụ thể:

<!--en:bf140907-->
1. **Thiếu hiệu chỉnh độ chệch:** Nếu chạy Adam với $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 10^{-3}$ mà *bỏ* bước hiệu chỉnh độ chệch, độ lớn cập nhật tham số $|\Delta x_{1,i}|$ ngay tại bước $t = 1$ bằng bao nhiêu khi so với Adam có hiệu chỉnh?

<!--en:090372a6-->
2. **Bất biến thang thời gian và bước góc tương đối:** Một lượt chạy dùng AdamW tại $\eta = 3 \times 10^{-3}$ và $\lambda = 0.5$. Nếu bạn giảm một nửa tốc độ học xuống $\eta = 1.5 \times 10^{-3}$ đồng thời nhân đôi suy giảm trọng số lên $\lambda = 1.0$, thì thang thời gian suy giảm $\tau$, mức RMS trọng số cân bằng và bước góc tương đối $\eta / \text{RMS}$ thay đổi ra sao?

<!--en:14df45e0-->
3. **Tính toán VRAM:** Bạn huấn luyện một mạng Transformer $7$ tỷ tham số bằng AdamW với trọng số chính, gradient và $(\mathbf{m}, \mathbf{v})$ đều lưu ở `float32`. Các bộ đệm tĩnh này chiếm bao nhiêu gigabyte trước khi tính tới bộ nhớ kích hoạt?

<!--en:557b98b6-->
**Đáp án:**

<!--en:977d5435-->
1. Khi không hiệu chỉnh độ chệch, $|\Delta x_{1,i}| = \eta\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} = \eta\frac{0.1}{\sqrt{0.001}} \approx$ **$3.16\,\eta = 3.16 \times 10^{-3}$** (lớn gấp $3.16\times$ so với độ dài bước chính xác $\eta = 10^{-3}$ của Adam có hiệu chỉnh).

<!--en:692bef24-->
2. Vì tích $\eta\lambda = 1.5 \times 10^{-3}$ không đổi, cả **thang thời gian $\tau = \frac{1}{\eta\lambda} \approx 667$ bước** lẫn **bước góc tương đối $\sqrt{2\eta\lambda} \approx 0.055$** đều **giữ nguyên**, trong khi chuẩn cân bằng $\sqrt{\eta/(2\lambda)}$ **giảm một nửa** (điều mà các tầng con LayerNorm bất biến thang đo hoàn toàn không bị ảnh hưởng).

<!--en:a16c6e5f-->
3. Với $16\text{ bytes/parameter}$, bộ nhớ tĩnh bằng $7 \times 10^9 \times 16\text{ B} =$ **$112\text{ GB}$**, trong đó **$56\text{ GB}$ ($50\%$)** là trạng thái AdamW $(\mathbf{m}, \mathbf{v})$.

<!--en:08a2fded-->
::: {.slide title="Tóm tắt: các phương pháp tọa độ thích nghi và AdamW"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:4d246ed8-->
| Bộ tối ưu / khái niệm | Công thức cập nhật / đại lượng bất biến | Bộ nhớ và thang thời gian | Vai trò trong học sâu |

<!--en:4cda9446-->
| **AdaGrad** | $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,\; \Delta\mathbf{x}_t = -\frac{\eta}{\sqrt{\mathbf{s}_t+\epsilon}}\odot\mathbf{g}_t$ | $1$ bộ đệm ($4\text{ B}$/tham số); bước giảm theo $O(t^{-1/2})$ | Đặc trưng thưa lồi; chững lại trên mạng sâu phi lồi |

<!--en:94c79ca8-->
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | $1$ bộ đệm; cửa sổ thang đo $\tau_2 = \frac{1}{1-\beta_2}$ | Bước thích nghi không tắt dần; thiếu động lượng và hiệu chỉnh độ chệch |

<!--en:4d3c4bd8-->
| **Adam** | $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t},\; \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t},\; \Delta\mathbf{x}_t = -\eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | $2$ bộ đệm ($8\text{ B}$/tham số); $\tau_1 = 10, \tau_2 = 1{,}000$ | Bất biến co giãn đường chéo; san bằng độ lệch gradient $40\times$ giữa các tầng |

<!--en:38b6f7c4-->
| **AdamW** | $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | Thang thời gian suy giảm $\tau = \frac{1}{\eta\lambda}$ | Đi vòng qua phép chia $\sqrt{\hat{v}_t}$; chỉ suy giảm ma trận trọng số 2D |

<!--en:b1d54e68-->
| **Chuẩn cân bằng** | $\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}},\quad \frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ | Ổn định sau $\sim 2\tau = \frac{2}{\eta\lambda}$ bước | Ngăn trọng số phình theo $\sqrt{t}$ và tốc độ học góc giảm theo $1/\sqrt{t}$ |
