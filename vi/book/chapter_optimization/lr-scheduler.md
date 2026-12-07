<!--en:5710f2e9-->
# Lịch tốc độ học

<!--en:4abce262-->
Xuyên suốt các mục trước, ta luôn giữ cố định tốc độ học $\eta$ trong cả quá trình huấn luyện – và đã hai lần chứng kiến vì sao kích thước bước cố định không đạt tối ưu. Dưới SGD theo minibatch (:numref:`sec_sgd`), tốc độ học hằng số giam điểm lặp trong một quả cầu nhiễu dừng có phương sai $O(\eta\sigma^2 / \lambda)$: giảm một nửa $\eta$ giúp giảm một nửa sàn nhiễu nhưng lại làm tăng gấp đôi số bước quá độ cần để tiến tới đó. Dưới các bộ tối ưu chuẩn hóa như AdamW (:numref:`sec_adam`) và Muon (:numref:`sec_muon`), độ lớn mỗi bước cập nhật luôn giữ ở cỡ $O(\eta)$ ngay cả khi gradient đã tiến sát về không, ngăn không cho điểm lặp đậu xuống cực tiểu chừng nào $\eta$ chưa được hạ thấp.

<!--en:d8330be0-->
Các quy trình huấn luyện hiện đại hóa giải sự đánh đổi này bằng một **lịch tốc độ học** $\eta_t$ biến thiên qua từng bước $t = 0, \ldots, T-1$. Hầu như mọi lịch đương đại đều ghép hai pha: một đoạn dốc **khởi động** ở đầu kỳ nâng dần từ không lên tốc độ học đỉnh $\eta_0$, nối tiếp bởi một pha **suy giảm** hướng về không. Trong mục này, trước hết chúng ta phân tích quá trình giảm tốc độ học trên thung lũng bậc hai có nhiễu thông qua hai đại lượng – **ngân sách tốc độ học tích lũy** $B_T = \sum_{t=0}^{T-1}\eta_t$ và **tốc độ học cuối kỳ** $\eta_T$. Sau đó ta đối chiếu các lịch hằng số, cosin và khởi động – ổn định – suy giảm (WSD) trên `TinyLM`, chứng minh vì sao khởi động tuyến tính ngăn chặn mất ổn định ở những bước đầu khi tốc độ học đỉnh cao, và chỉ ra cách rẽ nhánh các pha hạ nhiệt ngắn từ một vùng đi ngang tốc độ hằng để thu được những điểm lưu cạnh tranh ở nhiều chân trời huấn luyện khác nhau.

<!--en:3164e2fa-->
## Giảm tốc độ học trên thung lũng có nhiễu

<!--en:a753909b-->
Xét một tọa độ đơn lẻ của thung lũng bậc hai có độ cong $\lambda > 0$ và nhiễu gradient trung bình không $\xi_t$ phương sai $\sigma^2$ dưới kích thước bước biến thiên theo thời gian $\eta_t$:

<!--en:189ec525-->
Qua $t$ bước, kỳ vọng tất định co lại theo thừa số $\prod_{s < t}(1 - \eta_s\lambda) \approx e^{-\lambda B_t}$, trong đó

<!--en:479420d8-->
là **ngân sách tốc độ học tích lũy** (diện tích nằm dưới đường cong tốc độ học tính tới bước $t$). Miễn là $\eta_t$ biến thiên đủ chậm trên cửa sổ hồi phục cục bộ $1/(\eta_t\lambda)$, phương sai sẽ bám theo quả cầu nhiễu tức thời $\eta_t\sigma^2 / (2\lambda)$, cho ra phân rã sai số bình phương trung bình

<!--en:43f5eb09-->
Biểu thức :eqref:`eq_scheduler-bias-noise` làm nổi bật hai yêu cầu bắt buộc đối với bất kỳ lịch chân trời hữu hạn nào kéo dài $T$ bước:

<!--en:486172f7-->
1. **Đủ ngân sách tích lũy $B_T$:** Tổng ngân sách $B_T = \sum_{t=0}^{T-1}\eta_t$ phải đủ lớn để độ chệch ban đầu $e^{-2\lambda_{\min} B_T} x_0^2$ tắt hẳn dọc theo phương thoải nhất.

<!--en:37db9dbb-->
2. **Tốc độ học cuối kỳ $\eta_T$ nhỏ kèm đủ ngân sách còn lại:** Tốc độ cuối kỳ $\eta_T$ phải giảm về không đủ chậm để lượng nhiễu bơm vào ở các bước trung gian $s$ kịp bị co nhỏ bởi phần ngân sách còn lại $R_s = \sum_{u=s}^{T-1}\eta_u \gtrsim 1/\lambda_{\min}$.

<!--en:239590c3-->
Ba họ lịch tham số cổ điển là suy giảm hằng từng khúc (theo bậc), suy giảm hàm mũ và suy giảm đa thức:

<!--en:e01b7652-->
với hệ số suy giảm $\gamma \in (0, 1)$, thang thời gian $\tau > 0$ và số mũ $\alpha > 0$. Mô phỏng $1{,}000$ lượt chạy SGD độc lập trên thung lũng $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ qua $T = 3{,}000$ bước minh họa rõ cách ngân sách tích lũy $B_T$ cùng tốc độ cuối kỳ $\eta_T$ chi phối sự hội tụ – cũng như lý do vì sao suy giảm hàm mũ quá nhanh lại làm đóng băng nhiễu:

<!--en:4f317f74-->
Tốc độ học hằng số ($\eta = 0.1$) đi ngang tại quả cầu nhiễu dừng của nó ($0.25 + 0.016 \approx 0.27$). Suy giảm đa thức với $\alpha = 1/2$ ($\eta_T \approx 0.036$) và $\alpha = 1$ ($\eta_T \approx 0.0033$) bám sát :eqref:`eq_scheduler-bias-noise` xuống tới $0.09\text{--}0.10$ và $0.011\text{--}0.012$. Trái lại, suy giảm hàm mũ ($\gamma = 0.98$) có tốc độ học cuối kỳ nhỏ tới $10^{-27}$ nhưng lại đóng băng ở sai số bình phương trung bình $0.12\text{--}0.13$: vì phần ngân sách còn lại sau bước $s$ chỉ vỏn vẹn $R_s \approx \eta_s / (1-\gamma) = 50\eta_s$, mọi nhiễu bơm vào từ lúc $\eta_s \lesssim 0.1$ ($R_s \lambda_1 \lesssim 1$) không bao giờ còn được co rút nữa, để lại phương sai đóng băng bằng $(1-\gamma)\sigma^2 / (4\lambda_1^2) = 0.125$ (Bài tập :exref:`ex_scheduler-frozen-noise`).

<!--en:e3170ea4-->
## Hình dạng đường cong suy giảm trên mô hình ngôn ngữ

<!--en:6259c3db-->
Trên một ngân sách bước cố định $T$, hai dạng đường cong suy giảm thống trị học sâu hiện đại là:

<!--en:45f3cabb-->
* **Suy giảm cosin** :cite:`Loshchilov.Hutter.2016`, đi theo nửa chu kỳ sóng cosin từ tốc độ đỉnh $\eta_0$ tại $t = 0$ xuống tốc độ cuối kỳ $\eta_T$ tại $t = T$:
  $$
  \eta_t = \eta_T + \frac{\eta_0 - \eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right).
  $$
  :eqlabel:`eq_scheduler-cosine`
  Khi $\eta_T = 0$, suy giảm cosin có ngân sách tích lũy $B_T = \frac{1}{2}\eta_0 T$ (bằng đúng một nửa ngân sách của tốc độ hằng $\eta_0$).

<!--en:0c893ccf-->
* **Ổn định rồi suy giảm (suy giảm tuyến tính cuối kỳ)**, giữ cố định tốc độ đỉnh $\eta_0$ cho tới bước $t_{\text{decay}}$ (ở đây là $0.8\,T = 1{,}600$) rồi giảm tuyến tính về $0$ trong $20\%$ quãng cuối của quá trình huấn luyện, bảo toàn tới $90\%$ ngân sách của tốc độ hằng ($B_T = 0.9\,\eta_0 T$) mà vẫn kết thúc tại $\eta_T = 0$.

<!--en:5d67e08d-->
Để đối chiếu ba lịch gồm hằng số, cosin và ổn định rồi suy giảm ($\eta_0 = 3 \times 10^{-3}, T = 2{,}000$) dùng AdamW ($\lambda = 0$) trên `TinyLM`, trước hết ta nạp `WikiText103` và định nghĩa hàm tạo mô hình `tiny_lm(seed)` cùng hàm bọc bộ tối ưu có gắn lịch `adamw(model, schedule)`:

<!--en:a5249acd-->
Tiếp theo ta định nghĩa các hàm lịch `constant`, `cosine` và `stable_decay` (giữ $\eta_0$ cho tới `decay_start=1600` trước khi giảm tuyến tính về không tại $T = 2{,}000$), cùng hàm bọc dốc tăng tuyến tính `warmup`:

<!--en:ad966520-->
Bây giờ ta huấn luyện `TinyLM` dưới từng dạng đường cong suy giảm qua hai hạt giống, ghi lại ngân sách tích lũy $B_T$ cùng mất mát kiểm định tại bước $1{,}500$ (trước khi pha suy giảm muộn bắt đầu) và bước $2{,}000$:

<!--en:1cc804ed-->
Tại bước $1{,}500$, suy giảm cosin tạm dẫn trước vì tốc độ học của nó lúc này đã hạ xuống còn $15\%$ mức đỉnh, giúp dập tắt dao động tần số cao. Tuy nhiên, trong quãng từ bước $1{,}600$ đến $2{,}000$, khi `stable_decay` kéo tuyến tính $\eta_t \to 0$, mất mát của nó sụt mạnh $\sim 0.10$ nat – cán đích thấp hơn lịch hằng số từ $0.05\text{--}0.06$ nat và vượt trước suy giảm cosin $\sim 0.05$ nat do lịch cosin chỉ có một nửa ngân sách di chuyển tích lũy ($B_T = 3.0$ so với $5.4$). Lưu ý rằng việc so sánh các điểm lưu trước khi pha giảm tốc độ học hoàn tất rất dễ đảo ngược thứ hạng thực sự ở cuối quá trình huấn luyện :cite:`Wen.Hall.Ma.ea.2025`.

<!--en:efe37dc7-->
## Khởi động tốc độ học

<!--en:856a410f-->
Trong khi pha suy giảm giúp điểm lặp lắng đọng ở cuối kỳ huấn luyện, **khởi động tốc độ học** ổn định những bước mở đầu bằng cách nâng $\eta_t$ tuyến tính từ $0$ lên $\eta_0$ qua $W$ bước đầu tiên (thường chiếm $1\%\text{--}5\%$ của $T$).

<!--en:97a923be-->
Vì sao cần phải khởi động tốc độ học? Thứ nhất, dưới Adam (:numref:`sec_adam`), bước $1$ dịch chuyển mọi tọa độ đi $\pm\eta_0$ chỉ dựa trên một minibatch duy nhất trước khi trung bình động lượng $\mathbf{m}_t$ và trung bình mômen bậc hai $\mathbf{v}_t$ kịp tích lũy thống kê qua nhiều batch. Trên `TinyLM`, nơi các ma trận trọng số tuyến tính khởi tạo có $\text{RMS}(\mathbf{W}_0) \approx 0.045$, khởi động lạnh ngay tại $\eta_0 = 0.03$ làm biến đổi mọi trọng số tới $\sim 67\%$ độ lớn ban đầu ngay ở bước $1$, làm hỏng cấu trúc khởi tạo và khiến lượt chạy kẹt lại quanh $2.8$ nat. Thứ hai, như đã chỉ ra tại :numref:`subsec_gd-edge-of-stability`, việc nâng dần $\eta_t$ sẽ hạ thấp dần trần độ nhọn ($2/\eta_t$ đối với hạ gradient, khoảng $38/\eta_t$ trên độ nhọn đã tiền điều kiện đối với Adam), dẫn dắt mạng tiến vào vùng đủ phẳng để chịu được tốc độ học đỉnh :cite:`Goyal.Dollar.Girshick.ea.2017,Kalra.Barkeshli.2024`.

<!--en:5d7ef394-->
Chỉ cần thêm một đoạn dốc tuyến tính dài $20$ bước (`warmup(peak, 20)`, vỏn vẹn $1\%$ của lượt chạy $2{,}000$ bước) đã kìm mức biến thiên trọng số tương đối ban đầu xuống quanh $10\%$ và cứu sống lượt huấn luyện tại $\eta_0 = 0.03$, kéo mất mát kiểm định cuối kỳ giảm xuống khoảng trọn một nat. Để đo mức biến thiên trọng số từng bước, hàm `linear_weights` trích xuất các ma trận trọng số 2D không phải bảng embedding của `TinyLM`:

<!--en:e5bf3f66-->
Dùng `relative_change` để tính $\|\Delta\mathbf{W}\|_{\text{RMS}} / \|\mathbf{W}\|_{\text{RMS}}$ tại các bước $1, 5, 20,$ và $100$, ta đối chiếu khởi động lạnh ở $\eta_0 = 0.03$ với khởi động tuyến tính $20$ bước xuyên suốt $2{,}000$ bước:

<!--en:8b0d4a42-->
## Lịch khởi động – ổn định – suy giảm (WSD) và rẽ nhánh điểm lưu

<!--en:d22546de-->
Suy giảm cosin :eqref:`eq_scheduler-cosine` đòi hỏi phải ấn định cứng tổng chân trời bước $T$ ngay trước bước $1$: các điểm lưu trung gian vẫn đang ở tốc độ học cao, còn muốn nối dài huấn luyện vượt quá $T$ thì buộc phải khởi động lại hoặc ghép chắp lịch. Việc kết hợp một pha khởi động ngắn với vùng đi ngang giữ nguyên tốc độ đỉnh và một pha suy giảm ngắn ở cuối kỳ tạo nên lịch **khởi động – ổn định – suy giảm (WSD)** :cite:`Hu.Tu.Han.ea.2024,Hagele.Bakouch.Kosson.ea.2024`.

<!--en:44746d67-->
Về mặt hình học, :citet:`Wen.Li.Wang.ea.2024` mô hình hóa quỹ đạo WSD bằng bề mặt **thung lũng dòng sông** (:numref:`fig_opt_river_valley`): suốt giai đoạn đi ngang tốc độ học cao, điểm lặp dao động ngang qua lại giữa hai vách dốc trong khi tiến rất nhanh xuôi dọc lòng sông thoải; pha suy giảm ngắn ở cuối kỳ dập tắt các dao động ngang (vốn có độ cong lớn $\lambda_{\text{steep}}$ nên chỉ cần ngân sách còn lại nhỏ $R \gtrsim 1/\lambda_{\text{steep}}$) và hạ điểm lặp đáp thẳng xuống đáy thung lũng.

<!--en:a21ee9d1-->
![Hình học thung lũng dòng sông của lịch khởi động – ổn định – suy giảm (WSD): vùng đi ngang ở tốc độ học cao tiến nhanh xuôi dòng trong khi dao động ngang qua hai vách dốc, rồi một nhánh suy giảm ngắn nhanh chóng đưa điểm lặp lắng xuống đáy thung lũng.](../img/mdl-opt-river-valley.svg)

<!--en:95837b38-->
### Rẽ nhánh từ vùng tốc độ hằng

<!--en:925a34f3-->
Vì pha đi ngang không hề phụ thuộc vào chân trời đích $T$, ta có thể duy trì một lượt chạy tốc độ hằng liên tục duy nhất rồi **rẽ nhánh** một đợt hạ nhiệt tuyến tính ngắn ($250$ bước) từ bất kỳ điểm lưu nào. Trước tiên, hàm `branch(model, optimizer, schedule)` nhân bản cả trọng số mô hình lẫn hai bộ đệm mômen $(\mathbf{m}_t, \mathbf{v}_t)$ của AdamW để chạy tiếp dưới lịch hạ nhiệt `schedule`:

<!--en:f004487e-->
Bây giờ ta chạy một vùng phẳng tốc độ hằng dài $2{,}000$ bước trên `TinyLM`, tách các nhánh suy giảm tuyến tính dài $250$ bước tại các mốc bước $500, 1{,}000,$ và $1{,}500$, đồng thời đối chiếu nhánh $1{,}000 \to 1{,}250$ với một lượt chạy chuyên biệt dài $1{,}250$ bước được lên lịch trọn gói từ đầu:

<!--en:ae937b7c-->
Mỗi nhánh hạ nhiệt đều kéo mất mát kiểm định sụt mạnh xuống dưới đường đi ngang đang tiếp diễn ($0.05\text{--}0.06$ nat tại các mốc bước $1{,}250$ và $1{,}750$), và nhánh rẽ tại bước $1{,}000 \to 1{,}250$ đạt kết quả ngang ngửa lượt chạy $1{,}250$ bước chuyên biệt lên kế hoạch từ đầu – mang lại ba mô hình hoàn chỉnh ở ba chân trời huấn luyện khác nhau chỉ với tổng cộng $2{,}250$ bước thay vì $3{,}750$ bước.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:96185357-->
Hành vi của lịch tốc độ học $\eta_t$ do hai đại lượng quyết định: **ngân sách tốc độ học tích lũy** $B_T = \sum_{t=0}^{T-1}\eta_t$ – ấn định quãng đường điểm lặp đi được dọc các phương thoải – và **tốc độ học cuối kỳ** $\eta_T$ – quyết định sàn nhiễu cuối cùng miễn là ngân sách còn lại $R_s \gtrsim 1/\lambda$ giảm đủ chậm để gột sạch nhiễu đã bơm vào trước đó. Trên `TinyLM`, kéo tốc độ học giảm về không ở cuối quá trình huấn luyện giúp xóa bỏ rung lắc bước cỡ $O(\eta)$ của AdamW tốc độ hằng và hạ mất mát kiểm định xuống $0.05\text{--}0.06$ nat. **Khởi động tuyến tính** trong $1\%\text{--}5\%$ số bước đầu tiên ngăn ngừa các cú nhảy Adam ban đầu quá cỡ khi $(\mathbf{m}_t, \mathbf{v}_t)$ chưa ổn định, đồng thời lái quỹ đạo luồn dưới trần độ nhọn. Cuối cùng, **khởi động – ổn định – suy giảm (WSD)** giữ $\eta_0$ không đổi sau khi khởi động và chỉ hạ nhiệt trong $10\%\text{--}20\%$ số bước cuối, bảo toàn xấp xỉ $90\%$ ngân sách di chuyển và cho phép tách các nhánh hạ nhiệt ngắn từ bất kỳ điểm lưu trung gian nào.

<!--en:2294243a-->
## Bài tập

<!--en:e4d528b8-->
1. [code] **Nhiễu đóng băng dưới suy giảm hàm mũ.** Dưới lịch $\eta_s = \eta_0\gamma^s$ có ngân sách còn lại $R_s \approx \eta_s/(1-\gamma)$, hãy xấp xỉ tích phân cho tổng $\sum_{s} \eta_s^2 \sigma^2 e^{-2\lambda R_s}$ để chứng minh rằng phương sai đóng băng tiệm cận dọc theo phương có độ cong $\lambda$ bằng $(1-\gamma)\sigma^2 / (4\lambda^2)$ khi $2\lambda\eta_0 \gg 1-\gamma$. Hãy kiểm chứng dự đoán này bằng `sgd_valley` với $\gamma \in \{0.98, 0.99, 0.995\}$.
   :exlabel:`ex_scheduler-frozen-noise`

<!--en:b48ecab0-->
1. [code] **Suy giảm theo bậc hằng từng khúc.** Hãy dùng :eqref:`eq_scheduler-bias-noise` để thiết kế một lịch hằng từng khúc $3$ chặng kéo dài $3{,}000$ bước trên `sgd_valley` và so sánh khoảng cách bình phương trung bình cuối kỳ của nó với suy giảm đa thức $\alpha = 1$ (khoảng $0.01$).
   :exlabel:`ex_scheduler-step-decay`

<!--en:e52cc944-->
1. [code] **Các lịch có cùng ngân sách tích lũy $B_T$ và cùng tốc độ cuối $\eta_T$.** ● Hãy so sánh suy giảm tuyến tính toàn chân trời $\eta_t = \eta_0(1 - t/T)$ với suy giảm cosin :eqref:`eq_scheduler-cosine` có $\eta_T = 0$ (cả hai đều có $B_T = \eta_0 T / 2$ và $\eta_T = 0$) trên `sgd_valley` ($\eta_0 = 0.4, T = 3{,}000$), đồng thời giải thích vì sao suy giảm cosin kết thúc ở khoảng cách cuối thấp hơn thông qua việc đối chiếu ngân sách còn lại $R_t$ của chúng ở vùng $t \approx T$.
   :exlabel:`ex_scheduler-same-two-numbers`

<!--en:f989084b-->
1. [code] **Thời lượng khởi động và tốc độ đỉnh chịu được tối đa.** ● Trên `TinyLM`, hãy thay đổi độ dài khởi động tuyến tính qua $W \in \{2, 5, 10, 20, 50\}$ bước tại $\eta_0 = 0.03$, đối chiếu độ dài khởi động ổn định tối thiểu với cửa sổ mômen bậc nhất của Adam $1/(1-\beta_1) = 10$, và tìm xem khởi động $20$ bước nâng tốc độ học đỉnh huấn luyện được tối đa $\eta_0$ lên bao nhiêu lần.
   :exlabel:`ex_scheduler-warmup-length`

<!--en:f1e21689-->
[Thảo luận](https://d2l.discourse.group/t/1080)

<!--en:88321651-->
[Thảo luận](https://d2l.discourse.group/t/1081)

<!--en:f7595d76-->
Lịch tốc độ học: khởi động, suy giảm cosin và WSD<br>**ngân sách tích lũy B_T và tốc độ cuối η_T · nhiễu đóng băng · khởi động tuyến tính · suy giảm cosin · khởi động–ổn định–suy giảm và rẽ nhánh**

<!--en:af70dffc-->
::: {.slide title="Vì sao tốc độ học phải tăng ở đầu kỳ và giảm ở cuối kỳ"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:5b00265b-->
- **Rủi ro mở màn ($t = 1..W$):** Khi khởi động lạnh AdamW, bước 1 dịch mọi tọa độ đi $\pm\eta_0$ chỉ từ một minibatch nhiễu trước khi $(\mathbf{m}_t, \mathbf{v}_t)$ đầy thống kê và trước khi đi vào lòng chảo phẳng ($\lambda_{\max} \le 2/\eta_0$).

<!--en:2ee9820c-->
- **Rủi ro cuối kỳ ($t \to T$):** $\eta_0$ hằng định nhốt SGD trong quả cầu nhiễu $\frac{\eta\sigma^2}{2\lambda b}$ và buộc AdamW/Muon tiếp tục bước những bước cỡ $O(\eta_0)$.

<!--en:3738bb95-->
- **Giải pháp từ lịch tốc độ học:** Tăng tuyến tính $0 \to \eta_0$, giữ vùng phẳng di chuyển cao $B_T$ rồi hạ $\eta_T \to 0$.

<!--en:315c4ec0-->
::: {.slide title="Phân rã độ chệch – phương sai dưới lịch tốc độ học η_t"}

<!--en:61faab46-->
[Mô hình giải tích trên thung lũng có nhiễu]{.kicker}

<!--en:2c7a5d93-->
- **Truy hồi bậc hai có nhiễu biến thiên theo thời gian:**
  $$\mathbb{E}\big[x_t^2\big] \approx \underbrace{e^{-2\lambda B_t}\,x_0^2}_{\text{Travel term}} + \underbrace{\frac{\eta_t\,\sigma^2}{2\lambda}}_{\text{Noise ball}}, \quad B_t = \sum_{s=0}^{t-1} \eta_s$$

<!--en:929499f2-->
- **Ngân sách tích lũy $B_T = \sum_{t<T} \eta_t$:** Diện tích dưới đường cong tốc độ học xóa độ chệch ban đầu theo hàm mũ $e^{-2\lambda B_T}$.

<!--en:a39bd6bc-->
- **Tốc độ cuối kỳ $\eta_T$:** Ấn định sàn nhiễu cuối $\frac{\eta_T\sigma^2}{2\lambda}$ miễn là $\eta_t$ giảm đủ chậm ($R_s \gtrsim 1/\lambda_{\min}$).

<!--en:254fb9ec-->
::: {.slide title="Các họ suy giảm tham số cổ điển và ngân sách của chúng"}

<!--en:55a6f810-->
[Bốn lịch tốc độ học trên thung lũng]{.kicker}

<!--en:569ed923-->
- So sánh bốn lịch qua $T = 3{,}000$ bước trên thung lũng nhiễu ($\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$):
  - **Hằng số ($\eta_t = 0.1$):** Ngân sách rất lớn ($B = 300$), chững lại ở quả cầu nhiễu dừng ($\approx 0.27\text{--}0.29$).
  - **Đa thức $\alpha = 1/2$ và $\alpha = 1$:** Ngân sách $200.2$ và $48.2$; bám gọn quả cầu nhiễu tức thời xuống $\approx 0.09\text{--}0.10$ và $\approx 0.011\text{--}0.012$.
  - **Hàm mũ ($0.4 \times 0.98^t$):** Ngân sách hữu hạn $B_\infty = 20$ xóa được $x_0$, nhưng **đóng băng ở phương sai $0.125$** bất chấp $\eta_T \approx 10^{-27}$.

<!--en:473862e5-->
::: {.slide title="1000 lượt chạy trên thung lũng: vì sao suy giảm hàm mũ đóng băng"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:3cf3bcee-->
- Lấy trung bình $1{,}000$ quỹ đạo thung lũng nhiễu độc lập qua $T = 3{,}000$ bước:
  - **Hằng số ($\eta = 0.1$):** Đi ngang tại quả cầu nhiễu dừng ($\approx 0.27\text{--}0.29$).
  - **Đa thức $\alpha = 1/2$ và $\alpha = 1$:** Bám sát quả cầu nhiễu tức thời xuống lần lượt $0.09\text{--}0.10$ và $0.011\text{--}0.012$.
  - **Hàm mũ ($\gamma = 0.98$):** Dù chạm tới $\eta_T \approx 10^{-27}$, điểm lặp **đóng băng ở khoảng cách bình phương trung bình $0.12\text{--}0.13$** ngay từ bước $250$ trở đi.

<!--en:1a7e2b85-->
::: {.slide title="Chỉ phần ngân sách còn ở phía trước (R_s) mới gột bỏ được nhiễu"}

<!--en:6ddd2ffc-->
[Cơ chế nhiễu đóng băng]{.kicker}

<!--en:6ac2ad2e-->
- **Ngân sách còn lại sau bước $s$ ($R_s = \sum_{u > s} \eta_u$):**
  $$\mathbb{E}\big[x_T^2\big] \approx e^{-2\lambda B_T}x_0^2 + \sigma^2 \sum_{s=0}^{T-1} \eta_s^2\,e^{-2\lambda R_s}$$

<!--en:4438107c-->
- **Cạn kiệt phần đuôi cấp số nhân:** Với $\eta_s = \eta_0\gamma^s$, $R_s \approx \frac{\eta_s}{1-\gamma}$. Ngay khi $\eta_s < \frac{1-\gamma}{2\lambda_1} = 0.05$, ta có $2\lambda_1 R_s < 1$ và mọi sự co rút về sau đều ngừng hẳn.

<!--en:bf3910cf-->
- **Phương sai đóng băng chính xác:** $\mathbb{E}[x_\infty^2]_{\text{exp}} \approx \frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$.

<!--en:9fd7eee3-->
::: {.slide title="Các dạng lịch chân trời hữu hạn hiện đại"}

<!--en:7461345e-->
[Hằng số, cosin và suy giảm muộn]{.kicker}

<!--en:8fa51742-->
Trên ngân sách cố định $T = 2{,}000$ bước với tốc độ học đỉnh $\eta_0 = 3 \times 10^{-3}$, ta đối chiếu ba dạng lịch chân trời hữu hạn:

<!--en:08ea7d1d-->
- **1. Hằng số ($\eta_t = \eta_0$):** Diện tích hình chữ nhật $B_T = \eta_0 T = 6.0$, tốc độ cuối $\eta_T = 3 \times 10^{-3}$.

<!--en:2892d3d6-->
- **2. Suy giảm cosin (Loshchilov và Hutter, 2016):**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi t}{T}\right)$$
  Nửa sóng đối xứng có **một nửa ngân sách** ($B_T = 0.5\,\eta_0 T = 3.0$) và $\eta_T = 0$.

<!--en:64c730b8-->
- **3. Ổn định rồi suy giảm (suy giảm tuyến tính muộn):** Giữ $\eta_0$ tới $t_{\text{decay}} = 0.8\,T = 1{,}600$ rồi giảm tuyến tính về $0$ (**$90\%$ ngân sách $B_T = 5.4$**, $\eta_T = 0$).

<!--en:80ba28d4-->
::: {.slide title="Đánh giá các dạng lịch suy giảm trên TinyLM"}

<!--en:d23f395d-->
[Bước 1500 so với bước 2000]{.kicker}

<!--en:ae322feb-->
- Huấn luyện `TinyLM` bằng AdamW ($\lambda = 0$) qua hai hạt giống và đo mất mát kiểm định tại bước $1{,}500$ cùng bước $2{,}000$:
  - **Tại bước $1{,}500$ (trước khi suy giảm muộn bắt đầu):** Suy giảm cosin dẫn trước ($1.58\text{--}1.59$ so với $1.61$) vì $\eta_{1500}$ đã giảm xuống còn $15\%$ của $\eta_0$, giúp dập nhiễu bước đi.
  - **Tại bước $2{,}000$ (sau khi suy giảm muộn hoàn tất):** Giữa bước $1{,}600$ và $2{,}000$, `stable_decay` sụt mạnh **$\sim 0.10$ nat** xuống **$1.51$ nat**, thắng lịch hằng số $0.05\text{--}0.06$ nat và thắng suy giảm cosin $\sim 0.05$ nat.

<!--en:a16c1b99-->
::: {.slide title="Vì sao suy giảm muộn thắng thế và so sánh giữa chừng dễ gây ngộ nhận"}

<!--en:d6f81460-->
[Ngân sách di chuyển so với sàn nhiễu]{.kicker}

<!--en:d56e7c9d-->
- **Vì sao suy giảm muộn thắng cosin khi bị giới hạn tính toán:** Giữ $\eta_0$ suốt $80\%$ số bước giúp bảo toàn **$90\%$ ngân sách di chuyển** ($B_T = 5.4$ so với $3.0$ của cosin) mà vẫn cán đích tại $\eta_T = 0$ ($1.51$ so với $1.56$ nat).

<!--en:774d3b15-->
- **Không xếp hạng các lịch ở giữa chừng trước khi hạ nhiệt:** Tại bước $1{,}500$, bộ trọng số trên vùng đi ngang chưa hạ nhiệt còn mang rung lắc bước cỡ $O(\eta_0)$, phần rung lắc này biến mất ngay khi $400$ bước hạ nhiệt tuyến tính kéo $\eta_t \to 0$ (Wen và cộng sự, 2025).

<!--en:e9c3974e-->
::: {.slide title="Vì sao tốc độ đỉnh cao thất bại khi khởi động lạnh: bước đầu của Adam"}

<!--en:926a4d22-->
[Cơ chế khởi động tốc độ học]{.kicker}

<!--en:8887e1df-->
- **Cú nhảy dấu bước 1 chưa lấy trung bình:** Tại $t = 1$, Adam dịch mọi trọng số đi $\pm\eta_0$ chỉ từ một batch đơn lẻ. Trên `TinyLM` ($\text{RMS}(\mathbf{W}_0) \approx 0.045$), chạy lạnh $\eta_0 = 0.03$ nhảy vọt tới **$67\%$ độ lớn trọng số ban đầu** ngay ở bước 1.

<!--en:3952423e-->
- **Dốc tuyến tính 20 bước ($\eta_t = \eta_0\min(1, \frac{t+1}{W})$):** Khởi đầu tại $\eta_0/20 = 0.0015$ (bước $3.3\%$), cho phép $\mathbf{m}_t, \mathbf{v}_t$ tích lũy đầy qua $\tau_1 = 10$ bước đồng thời lái quỹ đạo dưới trần $2/\eta_t$.

<!--en:179a0eb8-->
::: {.slide title="Khởi động 20 bước cứu sống quá trình huấn luyện tại η₀ = 0.03"}

<!--en:12b6631c-->
[Khởi động lạnh so với dốc tuyến tính]{.kicker}

<!--en:9690755e-->
- Đối chiếu khởi động lạnh với khởi động tuyến tính $20$ bước ($1\%$ của $2{,}000$ bước) tại $\eta_0 = 0.03$ từ cùng trọng số ban đầu:
  - **Khởi động lạnh:** Độ biến thiên trọng số tương đối $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$ vọt lên **$0.67$ ($67\%$)** ở bước 1; mạng kẹt lại quanh $2.8\text{--}2.9$ nat.
  - **Dốc tuyến tính 20 bước:** Kìm biến thiên trọng số tương đối ở **$0.03$** tại bước 1 và $\le 0.10$ suốt các bước 5–20, hạ mất mát kiểm định cuối kỳ xuống **hơn một nat trọn vẹn** ($\approx 1.77$ nat).

<!--en:fa30c425-->
::: {.slide title="Quy tắc thực hành cho độ dài khởi động và tinh chỉnh tốc độ đỉnh"}

<!--en:0a2dcd86-->
[Cấu hình đoạn dốc mở đầu]{.kicker}

<!--en:a5089bb1-->
Khởi động cứu tốc độ học đỉnh cao $\eta_0 = 0.03$ khỏi thất bại khởi động lạnh, song lưu ý rằng $\eta_0 = 0.03$ có khởi động ($\approx 1.77$ nat) vẫn kết thúc cao hơn $\eta_0 = 0.003$ ($1.56$ nat):

<!--en:b9362f4f-->
| Tham số thiết kế | Quy tắc ngón tay cái | Cơ sở định lượng |

<!--en:1cd838aa-->
| **Thời lượng khởi động $W$** | **$1\%\text{--}5\%$ tổng số bước $T$** (và luôn giữ $W \ge \frac{2}{1-\beta_1} = 20$ bước) | Đủ thời gian cho bộ đệm mômen bậc nhất $\mathbf{m}_t$ ($\tau_1 = 10$) và thang mômen bậc hai đầu kỳ $\mathbf{v}_t$ của Adam tích lũy thống kê nhiều batch |

<!--en:d5740d9c-->
| **Ngân sách nhường cho khởi động** | $\Delta B = \frac{W}{2}\,\eta_0$ (**$<0.5\%\text{--}2.5\%$ của $B_T$**) | Với $W = 20, T = 2{,}000, \eta_0 = 0.03$, phần thiếu hụt hình tam giác chỉ là $9.5\eta_0 = 0.285$ trên tổng $B_T = 60$ ($0.48\%$) |

<!--en:25736e5f-->
| **Tốc độ học đỉnh $\eta_0$** | Quét $\eta_0$ theo bội số $2\text{--}3\times$ **khi đã bật khởi động** | Giá trị tối ưu $\eta_0^\star$ thường nằm thấp hơn $3\text{--}10\times$ so với mức cao nhất mà khởi động còn giữ ổn định được |

<!--en:543e5d39-->
::: {.slide title="Suy giảm cosin so với khởi động – ổn định – suy giảm (WSD)"}

<!--en:703321c6-->
[Chân trời cố định so với dừng linh hoạt mọi lúc]{.kicker}

<!--en:9ea1a362-->
- **Suy giảm cosin buộc chốt cứng $T$ ngay từ bước 0:** Chỉ dùng $50\%$ ngân sách di chuyển đỉnh ($B_T = 0.5\eta_0 T$) và không thể kéo dài thêm nếu không hâm nóng lại tốc độ học.

<!--en:2b870512-->
- **Khởi động – ổn định – suy giảm (WSD, Hu và cộng sự, 2024):**
  - Giữ vùng đi ngang hằng định $\eta_0$ (**không phụ thuộc chân trời**, đạt $85\text{--}90\%$ ngân sách di chuyển).
  - Rẽ một nhánh hạ nhiệt ngắn $10\text{--}20\%$ từ **bất kỳ** điểm lưu nào trên vùng phẳng để thu được các mô hình hoàn chỉnh ở nhiều ngân sách token chỉ từ một lượt chạy chính.

<!--en:4a12d68c-->
::: {.slide title="Hình học thung lũng dòng sông của khởi động – ổn định – suy giảm"}

<!--en:6c8fe828-->
[Diễn giải trên bề mặt mất mát]{.kicker}

<!--en:81b7439a-->
- Wen và cộng sự (2024) lý giải hiệu quả của WSD qua **bề mặt mất mát dạng thung lũng dòng sông**:
  - **Vùng phẳng tốc độ cao ($\eta_t = \eta_0$):** Điểm lặp dao động nhanh qua lại giữa hai vách ngang dốc đứng ($\lambda_{\text{steep}}$) trong lúc trôi nhanh xuôi theo lòng sông dọc thoai thoải ($\lambda_{\text{flat}} \ll \lambda_{\text{steep}}$).
  - **Nhánh hạ nhiệt ngắn ($\eta_t \to 0$):** Vì các dao động ngang nằm trên những phương có độ cong lớn ($\lambda_{\text{steep}} \gg 1$), chúng chỉ cần một ngân sách còn lại rất nhỏ $R \gtrsim 1/\lambda_{\text{steep}}$ ($10\text{--}20\%$ của $T$) để tắt hẳn và đáp gọn xuống đáy thung lũng.

<!--en:d707a0b9-->
::: {.slide title="Lập trình rẽ nhánh điểm lưu: sao lưu trạng thái của Adam"}

<!--en:d1bca0b8-->
[Bảo toàn các mômen của bộ tối ưu]{.kicker}

<!--en:3a6abe98-->
Khi rẽ một nhánh hạ nhiệt ngắn từ điểm lưu trên vùng tốc độ hằng ở bước $s$, bắt buộc phải sao chép **cả tham số mô hình lẫn trạng thái bộ tối ưu $(\mathbf{m}_s, \mathbf{v}_s, s)$**:

<!--en:855e2efc-->
**Lỗi điểm lưu thường gặp:** Khởi chạy nhánh hạ nhiệt bằng một bộ tối ưu `AdamW` tạo mới ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$) sẽ kích hoạt các cú nhảy dấu bước 1 chưa lấy trung bình $\pm\eta_s$, làm hỏng bộ trọng số đã học trên vùng phẳng.

<!--en:a48e070c-->
::: {.slide title="Thu nhiều mô hình đa chân trời chỉ từ một lượt chạy nền"}

<!--en:1291916d-->
[Kiểm chứng hạ nhiệt linh hoạt]{.kicker}

<!--en:848cff4a-->
- Chạy một vùng phẳng tốc độ hằng duy nhất dài $2{,}000$ bước ($\eta_0 = 3 \times 10^{-3}$) trên `TinyLM` và tách các nhánh hạ nhiệt tuyến tính $250$ bước tại các bước $500, 1{,}000,$ và $1{,}500$:
  - Mọi nhánh hạ nhiệt $250$ bước đều kéo mất mát kiểm định sụt mạnh xuống dưới đường phẳng tiếp diễn ($0.05\text{--}0.06$ nat tại bước $1{,}250$ và $1{,}750$).
  - Nhánh $1{,}000 \to 1{,}250$ ($1.58\text{--}1.60$ nat) khớp sát lượt chạy $1{,}250$ bước lên lịch từ bước 0 trong sai số $<0.01$ nat, tạo ra $3$ mô hình hoàn chỉnh chỉ với $2{,}250$ bước thay vì $3{,}750$ bước.

<!--en:49a2aadc-->
::: {.slide title="Kiểm tra khái niệm: nhiễu đóng băng, khởi động và rẽ nhánh WSD"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:e11b553d-->
Giải định lượng từng câu hỏi thiết kế lịch tốc độ học sau:

<!--en:7dabf4dd-->
1. **Nhiễu đóng băng dưới suy giảm hàm mũ:** Trên hàm bậc hai 1D có độ cong $\lambda = 0.2$ và phương sai nhiễu $\sigma^2 = 1$, suy giảm hàm mũ $\eta_t = 0.4 \times \gamma^t$ với $\gamma = 0.98$ bị đóng băng ở phương sai $\frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$. Phương sai đóng băng thay đổi thế nào nếu ta làm chậm tốc độ giảm thành $\gamma = 0.995$?

<!--en:cc099a97-->
2. **Cosin so với suy giảm muộn trên hàm bậc hai hội tụ nhanh:** Trên `TinyLM` ($2{,}000$ bước), suy giảm tuyến tính muộn thắng suy giảm cosin vì `TinyLM` cần thêm ngân sách di chuyển ($B_T = 5.4$ so với $3.0$). Lịch nào sẽ kết thúc thấp hơn trên một hàm bậc hai 1D có nhiễu vốn đã chạm tới quả cầu nhiễu chỉ sau $20$ bước?

<!--en:94c739e9-->
3. **Tiết kiệm tính toán nhờ rẽ nhánh WSD:** Bạn muốn có các điểm lưu đã hạ nhiệt hoàn chỉnh tại ba chân trời $T_1 = 1{,}000$, $T_2 = 2{,}000$ và $T_3 = 3{,}000$ bước, mỗi điểm lưu kết thúc bằng $300$ bước hạ nhiệt tuyến tính. Ba lượt chạy cosin riêng rẽ tốn tổng cộng bao nhiêu bước huấn luyện so với một đường phẳng WSD kèm ba nhánh rẽ?

<!--en:a6be1d16-->
::: {.slide title="Kiểm tra khái niệm: nhiễu đóng băng, khởi động và rẽ nhánh WSD (đáp án)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:e10b28bf-->
1. Tại $\gamma = 0.995$, $1 - \gamma = 0.005$ (nhỏ hơn $4\times$ so với $0.02$), nên phương sai đóng băng tiệm cận giảm **$4\times$ xuống còn $\frac{0.005}{4 \times 0.04} = 0.03125$**.

<!--en:ffb88dd0-->
2. **Suy giảm cosin.** Một khi độ chệch ban đầu $e^{-2\lambda B_t}x_0^2$ đã tắt sạch (sau $20$ bước), chỉ còn việc dập nhiễu cuối kỳ là quan trọng, mà suy giảm cosin thì dành nhiều bước ở tốc độ học nhỏ gần cuối lượt chạy hơn hẳn.

<!--en:c4cfe229-->
3. Ba lượt chạy cosin riêng rẽ tốn $1{,}000 + 2{,}000 + 3{,}000 =$ **$6{,}000$ bước**; một đường phẳng WSD chạy tới bước $2{,}700$ cộng ba nhánh hạ nhiệt $300$ bước tách tại các bước $700, 1{,}700, 2{,}700$ chỉ tốn $2{,}700 + 3 \times 300 =$ **$3{,}600$ bước (tiết kiệm $40\%$ tính toán)**.

<!--en:e8a96859-->
::: {.slide title="Tóm tắt: lịch tốc độ học, khởi động và WSD"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:074a75b9-->
| Khái niệm lịch | Dạng toán học / bất biến | Hành vi ngân sách và cuối kỳ | Chỉ dẫn thực hành |

<!--en:7201e3a0-->
| **Phân rã độ chệch – nhiễu** | $\mathbb{E}[x_t^2] \approx e^{-2\lambda B_t}x_0^2 + \frac{\eta_t\sigma^2}{2\lambda}$ | Ngân sách $B_t = \sum_{s<t}\eta_s$ xóa điểm đầu; $\eta_T$ đặt sàn | Cần đồng thời $B_T$ lớn và giảm đủ chậm ($R_s \gtrsim 1/\lambda$) |

<!--en:6d793563-->
| **Bẫy suy giảm hàm mũ** | $\eta_t = \eta_0\gamma^t,\quad R_s \approx \frac{\eta_s}{1-\gamma}$ | Đóng băng nhiễu tại $\frac{(1-\gamma)\sigma^2}{4\lambda^2}$ khi $\eta_s \lesssim \frac{1-\gamma}{2\lambda}$ | Tránh giảm cấp số nhân nhanh mà không có mức sàn hay đuôi đa thức |

<!--en:6c3f84c5-->
| **Khởi động tuyến tính** | $\eta_t = \eta_0\min\!\left(1, \frac{t+1}{W}\right)$ | Ngăn cú nhảy trọng số $67\%$ ở bước 1 dưới AdamW | Tăng dần qua $W \sim 1\%\text{--}5\%$ tổng bước (luôn $\ge \frac{2}{1-\beta_1} = 20$) |

<!--en:03f95063-->
| **Suy giảm cosin** | $\eta_t = \eta_T + \frac{\eta_0-\eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right)$ | Ngân sách $B_T = 0.5\,\eta_0 T$ (khi $\eta_T = 0$) | Lựa chọn chuẩn cho lượt chạy cố định chân trời đã biết trước $T$ |

<!--en:5d43ef22-->
| **Khởi động – ổn định – suy giảm (WSD)** | Đi ngang hằng số $\eta_0$, sau đó hạ nhiệt tuyến tính/cosin | Ngân sách $B_T \approx 0.9\,\eta_0 T$; hỗ trợ rẽ nhánh mọi lúc | Tách nhánh hạ nhiệt $10\text{--}20\%$ (sao chép trọng số + $\mathbf{m}, \mathbf{v}$) |
