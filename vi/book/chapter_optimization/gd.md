<!--en:ebe0b943-->
# Bề mặt mất mát và hạ gradient

<!--en:c74a46d7-->
Ẩn sau những khác biệt về động lượng, tiền điều kiện thích nghi hay lịch tốc độ học, mọi bộ tối ưu học sâu thông dụng đều lặp đi lặp lại cùng một thao tác căn bản: tính gradient của hàm mất mát rồi bước ngược chiều gradient đó. Vì sao bước đi ấy lại tiến nhanh như gió trên hàm mục tiêu này nhưng lại bò chậm chạp trên hàm mục tiêu khác, và vì sao tăng tốc độ học vượt quá một ngưỡng nhất định lại gây phân kỳ đột ngột?

<!--en:8d6f7d34-->
Một mạng nơ-ron gồm $d$ tham số xác định hàm rủi ro thực nghiệm $f: \mathbb{R}^d \to \mathbb{R}$ trên vector tham số $d$ chiều $\mathbf{x}$. Dù khả năng khái quát hóa sau cùng phụ thuộc vào rủi ro kỳ vọng trên dữ liệu chưa gặp (:numref:`subsec_empirical-risk-and-risk`), nhiệm vụ trước hết của thuật toán tối ưu là kéo giảm hàm mục tiêu thực nghiệm $f(\mathbf{x})$ nhanh và tin cậy nhất có thể. Các tài liệu tối ưu hóa phi lồi truyền thống thường nhấn mạnh nguy cơ bị mắc kẹt trong những cực tiểu địa phương tồi. Tuy nhiên, trong mạng nơ-ron nhiều chiều, hai đặc trưng hình học khác mới thực sự chi phối động lực huấn luyện: **tính kém điều kiện** (sự chênh lệch độ cong rất lớn giữa các phương khác nhau) và **điểm yên ngựa**.

<!--en:134ffc29-->
Trong mục này, trước tiên chúng ta phân tích phép hạ gradient trên một thung lũng bậc hai hai chiều kém điều kiện để thiết lập mối liên hệ chính xác giữa độ cong, tốc độ học ổn định cực đại và số bước lặp cần thiết. Tiếp đó, ta khảo sát điểm tới hạn, điểm yên ngựa và vùng phẳng trên bề mặt mất mát nhiều chiều, chứng minh bảo đảm giảm tổng quát cho hàm trơn, chỉ rõ cách tốc độ học sàng lọc các cực tiểu địa phương theo độ nhọn của chúng (dẫn tới chế độ *ngưỡng ổn định* trong huấn luyện mạng nơ-ron) và giới thiệu *tiền điều kiện hóa* như liều thuốc khắc phục tính kém điều kiện.

<!--en:c523e94a-->
## Bề mặt tối ưu hóa và số điều kiện

<!--en:85c9be8f-->
Để tách riêng tác động của độ cong không đồng đều, xét hàm mục tiêu bậc hai trong không gian hai chiều

<!--en:83fb3963-->
có điểm cực tiểu duy nhất nằm tại gốc tọa độ. Đạo hàm bậc hai (độ cong) bằng $\lambda_1 = 0.2$ dọc theo trục thoải $x_1$ và bằng $\lambda_2 = 4$ dọc theo trục dốc $x_2$, tạo nên các đường đồng mức hình elip kéo dẹt thành một thung lũng hẹp.

<!--en:2efd081f-->
Hạ gradient với tốc độ học $\eta > 0$ cập nhật điểm lặp theo quy tắc $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$. Vì $\nabla f(\mathbf{x}) = (0.2 x_1, 4 x_2)$, hai tọa độ tách rời nhau và biến đổi theo cấp số nhân ở mỗi bước:

<!--en:4f80d4cf-->
Mỗi tọa độ áp đặt một ràng buộc trái chiều nhau lên $\eta$:

<!--en:d505b673-->
* **Trần ổn định (phương dốc):** Tọa độ dốc $x_2$ co lại khi và chỉ khi $|1 - 4\eta| < 1$, áp đặt trần ổn định cứng $\eta < 0.5$.

<!--en:140eeafb-->
* **Nhịp hội tụ (phương thoải):** Với mọi kích thước bước ổn định $\eta < 0.5$, hệ số co trên phương thoải thỏa mãn $1 - 0.2\eta > 0.9$, nghĩa là mỗi bước chỉ gọt đi được chưa đầy $10\%$ sai số còn lại dọc theo $x_1$.

<!--en:949b3a7e-->
Ta lưu hàm mục tiêu thung lũng `f_valley`, hàm gradient `valley_grad`, trình chạy quỹ đạo hai chiều `train_2d` xuất phát từ $(-5, -2)$ và bước hạ gradient thuần túy `gd_2d` vào `d2l` để các mục tiếp theo có thể đối chuẩn mọi bộ tối ưu trên đúng cùng bề mặt này.

<!--en:d2765e7d-->
Tại $\eta = 0.45$, ngay sát dưới trần ổn định, hệ số nhân trên phương dốc là $1 - 4(0.45) = -0.8$, khiến $x_2$ nhảy vọt qua đáy thung lũng và đổi dấu ở mọi bước trong khi biên độ co lại $20\%$ mỗi bước. Trong lúc đó, hệ số nhân trên phương thoải là $1 - 0.2(0.45) = 0.91$, nên sau $30$ bước xuất phát từ $(-5, -2)$, tọa độ thoải vẫn còn nằm quanh $-5 \times 0.91^{30} \approx -0.3$.

<!--en:dd2480cb-->
Quét $\eta$ trên khoảng $(0, 0.5]$ cho thấy thời gian hội tụ tổng thể (đo bằng số bước cần để đưa cả hai tọa độ vào trong phạm vi $1\%$ khoảng cách ban đầu tính tới gốc tọa độ) phụ thuộc vào việc cân bằng hai thừa số co này ra sao:

<!--en:03ac74cf-->
Kích thước bước tối ưu san bằng độ lớn của hai thừa số co thoải và dốc, $1 - 0.2\eta = -(1 - 4\eta)$, cho ra $\eta^\star = 2 / 4.2 \approx 0.476$; tại đó cả hai thừa số đều có độ lớn $0.905$ và quá trình hội tụ về ngưỡng $1\%$ mất $47$ bước. Lưu ý sự bất đối xứng sắc lẹm ngay sát ngưỡng ổn định: lùi nhẹ xuống dưới $\eta^\star$ tại $\eta = 0.45$ chỉ tốn thêm hai bước ($49$), trong khi nhích nhẹ lên trên tới $\eta = 0.49$ làm số bước tăng hơn gấp đôi ($113$).

<!--en:33000aa0-->
Phân tích trên mở rộng tức thời cho mọi hàm bậc hai xác định dương $d$ chiều $f(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{H} \mathbf{x}$ có ma trận Hesse đối xứng $\mathbf{H} \succ \mathbf{0}$. Khai triển $\mathbf{x} = \sum_{i=1}^d c_i \mathbf{v}_i$ trong cơ sở trực chuẩn các vector riêng của $\mathbf{H}$ (nơi $\mathbf{H}\mathbf{v}_i = \lambda_i \mathbf{v}_i$ và $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max}$) sẽ tách rời bước hạ gradient dọc theo từng vector riêng:

<!--en:0f957214-->
Tính ổn định đòi hỏi $|1 - \eta\lambda_i| < 1$ với mọi $i$, điều kiện này bị chi phối bởi trị riêng lớn nhất:

<!--en:15c7183b-->
Dưới trần ổn định đó, tốc độ tiến triển dọc theo vector riêng thoải nhất $\mathbf{v}_1$ chỉ phụ thuộc vào **số điều kiện**

<!--en:521a64a5-->
Việc nhân toàn bộ hàm mục tiêu $f$ với một hằng số $c > 0$ sẽ nhân mọi trị riêng với $c$ đồng thời chia tốc độ học ổn định cho $c$, giữ nguyên bất biến quỹ đạo lặp; tỷ số không thứ nguyên $\kappa$ nắm bắt đúng độ khó hình học nội tại của bề mặt. Cân bằng hai hệ số co ở hai đầu mút phổ $1 - \eta\lambda_{\min} = -(1 - \eta\lambda_{\max})$ cho ta tốc độ học hằng tối ưu $\eta^\star = 2 / (\lambda_{\min} + \lambda_{\max})$ cùng hệ số co mỗi bước trong trường hợp xấu nhất là $(\kappa - 1)/(\kappa + 1) \approx 1 - 2/\kappa$ (:numref:`subsec_mdl-quadratic-model`). Do đó, muốn kéo giảm sai số đi một thừa số $\epsilon$ cần khoảng

<!--en:ee1ae004-->
bước. Trên thung lũng của ta ($\kappa = 4 / 0.2 = 20$, $\epsilon = 0.01$), công thức này dự báo $10 \log 100 \approx 46$ bước, khớp khít với $47$ bước quan sát được ở trên. Vì số bước $t$ tăng tuyến tính theo $\kappa$, không một tốc độ học vô hướng nào khắc phục được tính kém điều kiện; muốn tăng tốc hội tụ, bắt buộc phải thay đổi chính hướng cập nhật.

<!--en:7515d192-->
## Điểm tới hạn, điểm yên ngựa và vùng phẳng

<!--en:47e4b056-->
Khác với lòng chảo bậc hai lồi, bề mặt mất mát của mạng nơ-ron là phi lồi và chứa rất nhiều **điểm tới hạn** nơi $\nabla f(\mathbf{x}) = \mathbf{0}$, cũng như các **vùng phẳng** nơi $\|\nabla f(\mathbf{x})\|$ nhỏ gần như triệt tiêu. Tại bất kỳ điểm tới hạn nào của hàm khả vi hai lần $f: \mathbb{R}^d \to \mathbb{R}$, các trị riêng của ma trận Hesse $\mathbf{H} = \nabla^2 f(\mathbf{x})$ phân loại hình học cục bộ thành:

<!--en:5c047447-->
* **Cực tiểu địa phương:** toàn bộ $d$ trị riêng đều dương ngặt ($\mathbf{H} \succ \mathbf{0}$).

<!--en:10bfbbf9-->
* **Cực đại địa phương:** toàn bộ $d$ trị riêng đều âm ngặt ($\mathbf{H} \prec \mathbf{0}$).

<!--en:c852b5d9-->
* **Điểm yên ngựa:** $\mathbf{H}$ có cả trị riêng dương lẫn trị riêng âm, uốn cong lên dọc theo một số vector riêng và uốn cong xuống dọc theo các vector riêng khác, như minh họa bởi hàm $f(x, y) = x^2 - y^2$ tại gốc tọa độ (:numref:`fig_mdl-opt-saddle`).

<!--en:4f246c5d-->
* **Điểm tới hạn suy biến:** $\mathbf{H}$ có trị riêng bằng không và không có cặp trị riêng nào trái dấu, nên các đạo hàm bậc cao hơn sẽ quyết định điểm đó là cực trị (như $x^4$) hay điểm uốn (như $x^3$).

<!--en:7b36a4b4-->
![Mặt yên ngựa $z=x^2-y^2$ đạt cực tiểu dọc theo trục $x$ và cực đại dọc theo trục $y$ (trái), thể hiện rõ qua hai lát cắt đi qua gốc tọa độ (phải).](../img/mdl-opt-saddle.svg)

<!--en:a7df9d17-->
Trong không gian nhiều chiều, số lượng điểm yên ngựa áp đảo hoàn toàn số cực tiểu địa phương. Để một điểm tới hạn là cực tiểu địa phương, cả $d$ trị riêng của ma trận Hesse đều phải dương; theo ước lượng tung đồng xu dấu ngẫu nhiên đơn giản, xác suất cả $d$ trị riêng cùng dương chỉ là $2^{-d}$ (và lý thuyết ma trận ngẫu nhiên xác nhận rằng các ma trận ngẫu nhiên đối xứng có phổ trị riêng chia đều hai phía quanh số không cho tới khi mức mất mát nền xuống rất thấp; xem Bài tập :exref:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`). Các phép đo thực nghiệm phổ Hesse trên mạng nơ-ron khẳng định rằng những điểm tới hạn ở vùng mất mát cao hầu hết là điểm yên ngựa mang nhiều trị riêng âm, còn tỷ lệ trị riêng âm chỉ tụt dần về không ở vùng mất mát thấp :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`.

<!--en:7a9b13c5-->
Điều cốt yếu là các **điểm yên ngựa chặt** (những điểm tới hạn có ít nhất một trị riêng âm $\lambda < 0$) không làm mắc kẹt thuật toán hạ gradient. Dọc theo một vector riêng uốn cong xuống có độ cong $-\mu < 0$, mỗi bước gradient khuếch đại độ lệch đi một thừa số $(1 + \eta\mu) > 1$. Đa tạp ổn định gồm các điểm khởi tạo hội tụ thẳng vào điểm yên ngựa chặt có độ đo bằng không, nên hạ gradient xuất phát từ khởi tạo ngẫu nhiên sẽ thoát khỏi điểm yên ngựa với xác suất bằng một :cite:`Lee.Simchowitz.Jordan.ea.2016`. Khởi hành ở khoảng cách $\delta$ tính từ sống yên ngựa, để vươn ra tới khoảng cách $1$ dọc theo phương bất ổn chỉ mất $\log(1/\delta)/\log(1 + \eta\mu) \approx \log(1/\delta)/(\eta\mu)$ bước – tăng theo hàm logarit của $\delta$, dù tỷ lệ nghịch với độ lớn độ cong âm $\mu$. Hơn nữa, nhiễu gradient từ minibatch còn chủ động hích điểm lặp văng khỏi sống yên ngựa ngay cả khi $\delta = 0$ (Bài tập :exref:`ex_optimization-intro-saddle-escape-time`).

<!--en:663c7e0f-->
![Cực tiểu hóa hàm $f(x)=\tanh x$ xuất phát từ $x=4$ bị chững lại trên vùng phẳng bão hòa kích hoạt nơi $f'(4) \approx 0.0013$ dù không hề có điểm tới hạn nào.](../img/mdl-opt-tanh-flat.svg)

<!--en:88102d7b-->
Ngược lại, **vùng phẳng** xuất hiện ngay cả khi không có điểm tới hạn nào mỗi khi đạo hàm của hàm kích hoạt bị bão hòa, chẳng hạn với $f(x) = \tanh(x)$ tại $x = 4$ (:numref:`fig_mdl-opt-tanh-flat`), nơi $f'(4) = 1 - \tanh^2(4) \approx 0.0013$ khiến hạ gradient với $\eta = 1$ phải bò suốt $370$ bước mới đi được từ $x = 4$ về $x = 2$. Trong các mạng sâu hiện đại, hiện tượng tiêu biến gradient như vậy (:numref:`sec_numerical_stability`) được loại bỏ chủ yếu nhờ thiết kế kiến trúc: hàm kích hoạt không bão hòa (:numref:`subsec_activation-functions`), các tầng chuẩn hóa (:numref:`sec_batch_norm`) và kết nối phần dư (:numref:`sec_resnet`), để lại tính kém điều kiện làm thách thức trọng tâm cho bộ tối ưu.

<!--en:756fffb4-->
Dù hàm mất mát của mạng nơ-ron phi lồi trên toàn cục (chẳng hạn hoán vị $d$ nút ẩn của một tầng tạo ra $d!$ vector tham số phân biệt có cùng giá trị mất mát, nhưng trung bình cộng của chúng lại suy biến thành mạng một nút ẩn có mất mát cao hơn; Bài tập :exref:`ex_optimization-intro-permutation-symmetric-minima`), hình học cục bộ quanh bất kỳ điểm lặp nào vẫn chịu sự chi phối của phổ ma trận Hesse tại đó. Phổ thực nghiệm của mạng sâu luôn bộc lộ một khối dày đặc các trị riêng nằm sát số không bên cạnh một vài trị riêng dương ngoại lai rất lớn :cite:`Ghorbani.Krishnan.Xiao.2019`. Trị riêng lớn nhất – gọi là **độ nhọn** $\lambda_{\max}$ – chặn trần tốc độ học ổn định, trong khi khối phẳng khổng lồ chỉ nhích từng chút với tốc độ $\eta\lambda_i \ll 1$, tái hiện đúng nút thắt thung lũng hẹp trong không gian nhiều chiều.

<!--en:9c9f1231-->
## Bảo đảm giảm và tính ổn định của các cực tiểu

<!--en:0e58b42f-->
Trên hàm mục tiêu không phải bậc hai, độ cong biến thiên từ điểm này sang điểm khác. Vì sao quy tắc $2/\lambda_{\max}$ vẫn tiếp tục chi phối tính ổn định của kích thước bước?

<!--en:70f552e9-->
Theo khai triển Taylor bậc nhất $f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x})$ cùng bất đẳng thức Cauchy–Schwarz, hướng âm gradient $-\nabla f(\mathbf{x})$ là phương giảm cục bộ dốc nhất. Để bảo đảm một bước hữu hạn $\mathbf{x} - \eta \nabla f(\mathbf{x})$ thực sự làm giảm giá trị $f$, giả sử $f$ là hàm **$L$-trơn**, nghĩa là gradient của nó liên tục Lipschitz với hằng số $L$ (trong trường hợp một biến, $|f'(y) - f'(x)| \le L|y - x|$, hay $|f''(x)| \le L$). Lấy tích phân hiệu hệ số góc dọc theo bước dịch chuyển $\epsilon$ giúp chặn trên $f$ bằng một parabol tiếp xúc có độ cong $L$:

<!--en:c89c9e7f-->
Thay bước nhảy gradient $\epsilon = -\eta f'(x)$ (hoặc $\boldsymbol{\epsilon} = -\eta \nabla f(\mathbf{x})$ trong không gian $d$ chiều với $\|\nabla^2 f(\mathbf{x})\|_2 \le L$; :numref:`subsec_mdl-gd-smoothness`) cho ta **bổ đề giảm**:

<!--en:19f11827-->
Bất cứ khi nào $0 < \eta < 2/L$, mọi bước gradient đều làm giảm ngặt $f$ tại mọi điểm không phải điểm tới hạn, trong đó mức giảm một bước bảo đảm lớn nhất bằng $\|\nabla f(\mathbf{x})\|^2 / (2L)$ đạt được tại $\eta = 1/L$.

<!--en:7e01987e-->
Bây giờ hãy đảo ngược góc nhìn: giữ cố định tốc độ học $\eta$ trên một bề mặt mất mát có nhiều cực tiểu địa phương mang độ cong khác nhau. Ở lân cận một cực tiểu địa phương $x^\star$ có độ cong $\lambda = f''(x^\star) > 0$, một bước gradient nhân độ lệch nhỏ $x - x^\star$ với thừa số $1 - \eta\lambda$. Hệ quả là:

<!--en:71382c94-->
* Nếu $\lambda < 2/\eta$ thì $|1 - \eta\lambda| < 1$ và điểm cực tiểu đó **ổn định tuyến tính** (hút các điểm lặp lân cận vào).

<!--en:1720bba9-->
* Nếu $\lambda > 2/\eta$ thì $1 - \eta\lambda < -1$ và điểm cực tiểu đó **bất ổn** (đẩy bật mọi điểm lặp không rơi trúng khít lên $x^\star$).

<!--en:c2b5109c-->
Như vậy, tốc độ học $\eta$ đóng vai trò bộ lọc các cực tiểu địa phương theo **độ nhọn** chứ không phải theo độ sâu của chúng: hạ gradient chỉ có thể hội tụ về những cực tiểu có độ nhọn thỏa mãn $\lambda_{\max} \le 2/\eta$. Ta có thể quan sát trực tiếp cơ chế chọn lọc này trên hàm $f(x) = x\cos(0.15\pi x)$, vốn có một cực tiểu sâu nhưng nhọn hơn ở gần $x = 7.27$ ($f'' \approx 1.81$) và một cực tiểu nông nhưng phẳng hơn ở gần $x = -1.83$ ($f'' \approx 0.98$), như tóm tắt trong :numref:`tab_gd-minima-factors`.

<!--en:83c657aa-->
:Độ cong cục bộ $f''$ và hệ số nhân độ lệch mỗi bước $1 - \eta f''$ tại hai điểm cực tiểu của $f(x) = x \cos(0.15\pi x)$.

<!--en:ead7e82f-->
| Cực tiểu | Độ cong $f''$ | Hệ số nhân tại $\eta = 0.5$ | Hệ số nhân tại $\eta = 2$ |

<!--en:3b521c87-->
| Sâu ($x = 7.27$) | $1.81$ | $0.09$ (ổn định) | $-2.62$ (bất ổn) |

<!--en:2bedc04a-->
| Nông ($x = -1.83$) | $0.98$ | $0.51$ (ổn định) | $-0.96$ (ổn định) |

<!--en:e8267423-->
Trước tiên ta định nghĩa hàm chạy hạ gradient 1D `gd` cùng hàm vẽ quỹ đạo `show_trace`:

<!--en:23790a13-->
Tiếp theo ta định nghĩa hàm $f(x) = x\cos(0.15\pi x)$ cùng đạo hàm bậc nhất `f_cos_grad` và đạo hàm bậc hai `f_cos_hess`:

<!--en:daa4da53-->
Tính `f_cos_hess` tại hai cực tiểu địa phương rồi chạy `gd` xuất phát từ $x = 10$ với $\eta \in \{0.5, 2\}$ minh họa rõ cách trần ổn định $2/\eta$ lựa chọn giữa cực tiểu sâu nhọn và cực tiểu nông phẳng:

<!--en:65595e50-->
Xuất phát từ $x = 10$, lượt chạy với $\eta = 0.5$ ($2/\eta = 4 > 1.81$) hội tụ nhanh chóng xuống cực tiểu sâu tại $x = 7.269$. Sang tới $\eta = 2$ ($2/\eta = 1 < 1.81$), cực tiểu sâu trở nên bất ổn ($1 - \eta f'' = -2.62$) nên điểm lặp bị bật ra và dừng lại ở cực tiểu phẳng hơn gần $x = -1.83$, nơi $f'' = 0.98 < 2/\eta$.

<!--en:bcc1ee4c-->
## Ngưỡng ổn định

<!--en:6f3a90a7-->
Trong huấn luyện mạng nơ-ron, mối quan hệ giữa độ nhọn $\lambda_{\max}$ và giới hạn ổn định $2/\eta$ trở thành một quá trình động. :citet:`Cohen.Kaur.Li.ea.2021` chỉ ra rằng dưới phép hạ gradient toàn tập, độ nhọn Hesse $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ tăng đều đặn khi hàm mất mát giảm xuống (**tăng độ nhọn dần**) cho tới khi chạm ngưỡng ổn định $2/\eta$. Thay vì phân kỳ, độ nhọn sau đó dao động quanh mốc $2/\eta$ trong suốt phần còn lại của quá trình huấn luyện trong khi hàm mất mát tiếp tục giảm một cách không đơn điệu. Chế độ vận hành này được gọi là **ngưỡng ổn định** (edge of stability).

<!--en:98db8fe3-->
Ta có thể đo trực tiếp hiện tượng này trên một mạng $\tanh$ một tầng ẩn gồm 25 tham số khớp $16$ điểm dữ liệu của hàm $y = \sin(3x)$ trên đoạn $[-2, 2]$. Vì $d = 25$, ta tính được chính xác ma trận Hesse $25 \times 25$ cùng trị riêng lớn nhất $\lambda_{\max}$ của nó sau mỗi $500$ bước qua $10$ khởi tạo ngẫu nhiên ứng với $\eta = 0.4$ ($2/\eta = 5$) và $\eta = 0.25$ ($2/\eta = 8$).

<!--en:0dbea375-->
Chạy `gd_sharpness` từ mười điểm khởi tạo dùng chung `P0` tại $\eta = 0.4$ ($2/\eta = 5$) và $\eta = 0.25$ ($2/\eta = 8$) giúp lập bảng độ nhọn đầu kỳ, độ nhọn cuối kỳ, mất mát cuối cùng và tỷ lệ các bước cuối kỳ mà tại đó mất mát tăng lên:

<!--en:476ad81c-->
Vẽ đồ thị độ nhọn đã chuẩn hóa theo ngưỡng ổn định $\lambda_{\max} / (2/\eta)$ xuyên suốt $20{,}000$ bước cho thấy độ nhọn leo dần tới ngưỡng ổn định tại mốc $1$ ở cả hai tốc độ học:

<!--en:3e5078ba-->
Xuất phát từ đúng cùng những bộ trọng số khởi tạo, độ nhọn chuẩn hóa $\lambda_{\max} / (2/\eta)$ leo lên tới $1$ rồi đi ngang tại đó: các lượt chạy với $\eta = 0.4$ dừng ở độ nhọn $\lambda_{\max} \approx 5.0$, trong khi hầu hết các lượt chạy với $\eta = 0.25$ leo tiếp lên tới $\lambda_{\max} \approx 8.0$. Không phải mọi lượt chạy đều chạm tới trần: tại $\eta = 0.25$, một vài khởi tạo khớp xong dữ liệu trước khi độ nhọn kịp chạm mốc $8$, nằm ngay dưới ngưỡng và giảm mượt mà hầu như không có bước nào tăng mất mát. Đối với các lượt chạy chạm ngưỡng $2/\eta$, mất mát thường nhích tăng ở khoảng $50\%$ số bước khi điểm lặp dao động dọc theo vector riêng nhọn nhất ($1 - \eta\lambda_{\max} \approx -1$) trong lúc vẫn tiếp tục đi xuống dọc theo $24$ phương thoải hơn còn lại. Mỗi khi $\lambda_{\max}$ tạm thời vượt quá $2/\eta$, biên độ dao động lớn dần dọc theo vector riêng nhọn nhất ghép cặp với đạo hàm bậc ba của hàm mất mát để sinh ra một độ trôi phục hồi đẩy điểm lặp về vùng phẳng hơn, kìm giữ $\lambda_{\max}$ ổn định quanh $2/\eta$ :cite:`Damian.Nichani.Lee.2023`. Cơ chế tự ổn định này cũng giải thích vì sao việc nâng dần $\eta$ ở đầu quá trình huấn luyện (*khởi động tốc độ học*, :numref:`sec_scheduler`) giúp lái mạng đi vào vùng đủ phẳng để chịu được tốc độ học đỉnh :cite:`Kalra.Barkeshli.2024`.

<!--en:d08779fa-->
Thí nghiệm trên dùng hạ gradient toàn tập, trong khi phần còn lại của chương huấn luyện với động lượng, Adam và minibatch. Hiện tượng ngưỡng ổn định vẫn hiện diện ở cả ba trường hợp, chỉ thay đổi giá trị ngưỡng tương ứng. Động lượng quả cầu nặng với hệ số $\beta$ (:numref:`sec_momentum`) nâng giới hạn ổn định từ $\eta\lambda_{\max} < 2$ lên $\eta\lambda_{\max} < 2(1 + \beta)$, kéo theo độ nhọn dừng quanh $2(1 + \beta)/\eta$ :cite:`Cohen.Kaur.Li.ea.2021`. Adam (:numref:`sec_adam`) chia mỗi tọa độ của bước nhảy cho thang gradient riêng của nó, nên đại lượng đi ngang lúc này là độ nhọn của ma trận Hesse sau cùng phép co giãn ấy – tức *độ nhọn đã tiền điều kiện*. Với hệ số động lượng thông dụng $\beta_1 = 0.9$ của Adam, ngưỡng này nằm quanh $38/\eta$ :cite:`Cohen.Ghorbani.Krishnan.ea.2022`. Khi dùng gradient minibatch, độ nhọn ngừng tăng ngay phía dưới $2/\eta$, và kích thước batch càng nhỏ thì nó dừng càng sớm. Trong mọi trường hợp, tốc độ học lớn hơn luôn đồng nghĩa với trần độ nhọn thấp hơn, nên lập luận về khởi động tốc độ học vẫn áp dụng nguyên vẹn cho mọi bộ tối ưu mà ta sử dụng từ đây trở đi.

<!--en:e8d4eee5-->
## Phương pháp Newton và tiền điều kiện hóa

<!--en:ec1d3e77-->
### Bước cập nhật bậc hai và phương pháp Newton

<!--en:f517e9d9-->
Vì sao hạ gradient lại chật vật trên thung lũng :eqref:`eq_opt-intro-valley`? Tại $(-5, -2)$, vector âm gradient $(1, 8)$ chĩa gần như vuông góc ngang qua vách dốc thay vì hướng về gốc tọa độ $(0, 0)$. Tọa độ dốc $x_2$ cần $\eta = 1/4 = 0.25$ để đáp xuống đáy thung lũng sau một bước, trong khi tọa độ thoải $x_1$ lại cần $\eta = 1/0.2 = 5$.

<!--en:1e595d30-->
**Phương pháp Newton** cung cấp cho mỗi phương đúng nghịch đảo độ cong cục bộ của riêng phương đó bằng cách cực tiểu hóa xấp xỉ Taylor bậc hai quanh $\mathbf{x}$:

<!--en:d6c8fd3b-->
Cho gradient theo $\boldsymbol{\epsilon}$ bằng không thu được quy tắc cập nhật Newton:

<!--en:cd95b0ad-->
Trên mọi hàm bậc hai xác định dương, khai triển bậc hai là chính xác tuyệt đối và chỉ một bước Newton duy nhất đã chạm thẳng tới điểm cực tiểu bất chấp số điều kiện $\kappa$ lớn bao nhiêu. Ở lân cận một cực tiểu địa phương chính quy của hàm trơn tổng quát, phương pháp Newton đạt *hội tụ bậc hai*, nhân đôi số chữ số chính xác sau mỗi bước lặp (:numref:`sec_mdl-curvature-methods`).

<!--en:3d9d55e9-->
Dù hội tụ cục bộ cực nhanh như vậy, bước Newton chính xác vẫn không thực tế cho mạng nơ-ron sâu vì ba lý do:

<!--en:938d161e-->
1. **Chi phí tính toán:** Ngay cả khi dùng tích Hesse–vector (:numref:`subsec_mdl-hvp`) để tránh phải lưu trữ ma trận Hesse cỡ $d \times d$ ($10^{18}$ phần tử khi $d = 10^9$), việc giải lặp hệ $\mathbf{H}\boldsymbol{\epsilon} = -\nabla f(\mathbf{x})$ vẫn ngốn hàng chục lượt lan truyền ngược cho mỗi lần cập nhật tham số.

<!--en:cde0ae3e-->
2. **Độ cong âm:** Vì $\mathbf{H}$ tác động đối xứng lên mọi loại điểm tới hạn, các trị riêng âm sẽ đảo ngược chiều bước đi và đẩy điểm lặp leo ngược lên điểm yên ngựa hoặc cực đại địa phương nếu không được sửa đổi bằng giảm chấn hay phép chiếu phổ trị tuyệt đối (:numref:`subsec_mdl-why-not-newton`).

<!--en:328b7123-->
3. **Nhạy cảm với nhiễu minibatch:** Phép nghịch đảo các ước lượng độ cong bị nhiễu nằm sát số không sẽ khuếch đại nhiễu lấy mẫu lên mức thảm họa.

<!--en:f2476681-->
### Tiền điều kiện đường chéo

<!--en:7ade00dd-->
Thay vì nghịch đảo toàn bộ ma trận Hesse, các bộ tối ưu học sâu thực dụng giữ lại phần cốt lõi vừa túi tiền của phương pháp bậc hai: co giãn từng tọa độ (hoặc từng ma trận tầng) bằng một ước lượng độ cong rẻ tiền. Tổng quát, mọi phép cập nhật có dạng $\mathbf{x} \leftarrow \mathbf{x} - \eta \mathbf{P}^{-1} \nabla f(\mathbf{x})$ đều được gọi là **hạ gradient có tiền điều kiện**, trong đó **bộ tiền điều kiện** $\mathbf{P}$ làm giảm số điều kiện hiệu dụng của ma trận $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$.

<!--en:024afb21-->
Lựa chọn đơn giản nhất là **bộ tiền điều kiện đường chéo** $\mathbf{P} = \operatorname{diag}(\mathbf{H})$, chia từng tọa độ của gradient cho chính đạo hàm bậc hai theo tọa độ ấy:

<!--en:cecab97c-->
Trên thung lũng song song với trục tọa độ nơi $\operatorname{diag}(\mathbf{H}) = (0.2, 4)$, phép cập nhật :eqref:`eq_gd-diag-precond` co cả hai tọa độ theo cùng thừa số $1 - \eta$ ở mỗi bước, kéo số điều kiện hiệu dụng từ $\kappa = 20$ về $1$. Tại $\eta = 0.5$, cả hai tọa độ đều tụt xuống dưới $1\%$ giá trị ban đầu chỉ sau $7$ bước ($0.5^7 \approx 0.0078$) thay vì $47$ bước:

<!--en:1cc82bdf-->
Trong mạng sâu, ta không được cho sẵn $\operatorname{diag}(\mathbf{H})$, mà các phương độ cong chính cũng không nằm song song với hệ trục tọa độ (xoay thung lũng đi góc $45^\circ$ khiến các phần tử đường chéo của $\mathbf{H}$ bằng nhau và làm tiền điều kiện đường chéo mất tác dụng; Bài tập :exref:`ex_gd-diagonal-preconditioning`). Các mục tiếp theo sẽ giải quyết lần lượt cả hai hạn chế này: Adam (:numref:`sec_adam`) ước lượng trực tuyến thang đo từng tọa độ từ bình phương gradient, còn động lượng (:numref:`sec_momentum`) và Muon (:numref:`sec_muon`) tăng tốc tiến triển dọc theo các phương lệch trục tọa độ. Tuy nhiên trước hết, ta hãy xem điều gì xảy ra khi gradient chính xác bị thay bằng các ước lượng minibatch có nhiễu (:numref:`sec_sgd`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:ec32a070-->
Trên hàm bậc hai xác định dương có các trị riêng Hesse $\lambda_{\min} \le \cdots \le \lambda_{\max}$, hạ gradient ổn định khi và chỉ khi $\eta < 2/\lambda_{\max}$, và để đạt độ chính xác tương đối $\epsilon$ tại kích thước bước hằng tối ưu $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ cần $t \approx (\kappa/2)\log(1/\epsilon)$ bước với số điều kiện $\kappa = \lambda_{\max}/\lambda_{\min}$. Trên bề mặt phi lồi nhiều chiều, các điểm tới hạn ở vùng mất mát cao chủ yếu là điểm yên ngựa chặt mà hạ gradient tự thoát ra dọc theo những vector riêng mang độ cong âm, còn vùng phẳng kích hoạt phần lớn đã được ngăn chặn nhờ hàm kích hoạt hiện đại, các tầng chuẩn hóa và kết nối tắt. Với mọi hàm mục tiêu $L$-trơn, bổ đề giảm bảo đảm hàm giảm đơn điệu chừng nào $0 < \eta < 2/L$; ở chiều ngược lại, tốc độ học cố định $\eta$ làm mất ổn định mọi cực tiểu nhọn hơn $2/\eta$, và huấn luyện mạng nơ-ron toàn tập tăng dần độ nhọn cho tới khi $\lambda_{\max}$ dao động ngay quanh *ngưỡng ổn định* $2/\eta$ này. Co giãn gradient bằng bộ tiền điều kiện độ cong giúp hạ thấp số điều kiện hiệu dụng, trong đó tiền điều kiện đường chéo xóa bỏ tính kém điều kiện dọc trục chỉ với bộ nhớ $O(d)$, tạo động lực trực tiếp cho các phương pháp thích nghi theo tọa độ ở :numref:`sec_adam`.

<!--en:2294243a-->
## Bài tập

<!--en:66808e51-->
1. [code] **Thời gian thoát khỏi điểm yên ngựa.** Xét mặt yên ngựa $f(x, y) = x^2 - \mu y^2$ với $\mu > 0$ (độ cong hướng xuống bằng $2\mu$), và chạy hạ gradient với tốc độ học $\eta$ xuất phát từ $(1, \delta)$.
    1. Hãy chứng minh rằng số bước cần thiết cho tới khi $|y| \geq 1$ xấp xỉ bằng $\log(1/\delta)/(2\eta\mu)$ khi $\eta\mu$ nhỏ. Hãy kiểm chứng bằng tính toán số ước lượng này cho $\mu \in \{1, 0.01\}$ tại $\delta = 10^{-2}$ và $\eta = 0.1$, đồng thời đối chiếu với số bước cần để co một tọa độ có độ cong dương $2\mu$ giảm đi thừa số $\delta$.
    1. Hãy đặt $\mu = 1$ và $\delta = 0$, cộng thêm nhiễu Gauss trung bình không có độ lệch chuẩn $\sigma \in \{10^{-3}, 10^{-1}\}$ vào mỗi lần tính gradient rồi đo thời gian thoát. Hãy đối chiếu kết quả thu được với tính chất đa tạp ổn định có độ đo bằng không ở :numref:`subsec_opt-intro-saddles`.
   :exlabel:`ex_optimization-intro-saddle-escape-time`

<!--en:c64c26be-->
1. [code] **Tốc độ học và độ nhọn.** Một mạng tuyến tính vô hướng hai tầng dự đoán tích $ab$ trên đầu vào $1$ với hàm mất mát bình phương $\ell(a, b) = \frac{1}{2}(ab - 1)^2$, sao cho mọi điểm nằm trên đường hypebol $ab = 1$ đều là điểm cực tiểu toàn cục.
    1. Hãy chứng minh rằng ma trận Hesse tại điểm cực tiểu $(a, b)$ trên $ab = 1$ có trị riêng lớn nhất bằng $\lambda_{\max} = a^2 + b^2$. Những điểm cực tiểu nào là phẳng nhất?
    1. Hãy chạy $200$ bước hạ gradient xuất phát từ $(a, b) = (4, 0.1)$ tại $\eta \in \{0.05, 0.1, 0.15, 0.2\}$ và so sánh độ nhọn cuối kỳ $\lambda_{\max}$ với ngưỡng ổn định $2/\eta$.
   :exlabel:`ex_optimization-intro-learning-rate-sharpness`

<!--en:c83dc797-->
1. **Các cực tiểu đối xứng hoán vị và tính phi lồi.** ● Giả sử $\boldsymbol{\theta}^\star$ là một điểm cực tiểu địa phương của mạng MLP một tầng ẩn có $d \ge 2$ nút ẩn mà tại đó không có hai nút ẩn nào mang bộ trọng số đi vào trùng hệt nhau.
    1. Hãy chỉ ra rằng phép hoán vị các nút ẩn tạo ra $d!$ vector tham số phân biệt có cùng giá trị mất mát, và chứng minh rằng nếu hàm mất mát là hàm lồi thì trung bình cộng của chúng cũng phải là cực tiểu toàn cục tương đương với một mạng chỉ có một nút ẩn duy nhất.
    1. Với hàm kích hoạt $\tanh$, hãy xác định phép đối xứng đổi dấu của từng nút ẩn và nêu tổng số điểm cực tiểu tương đương thu được.
   :exlabel:`ex_optimization-intro-permutation-symmetric-minima`

<!--en:6a1d80b4-->
1. **Trị riêng của ma trận ngẫu nhiên đối xứng.** ● Cho $\mathbf{M}$ là ma trận ngẫu nhiên đối xứng cỡ $k \times k$ có các phần tử độc lập $M_{ij} = M_{ji}$ ($i \le j$) lấy mẫu từ những phân phối đối xứng $p_{ij}(x) = p_{ij}(-x)$ :cite:`Wigner.1958`.
    1. Hãy chứng minh rằng một trị riêng $\lambda$ chọn ngẫu nhiên đều của $\mathbf{M}$ thỏa mãn $P(\lambda > 0) = P(\lambda < 0)$, và dùng luật nửa đường tròn Wigner trên đoạn $[-2\sigma, 2\sigma]$ để nêu tỷ lệ giới hạn của các trị riêng âm trong một thể hiện lớn đơn lẻ của $\mathbf{M}/\sqrt{k}$.
    1. Với $k = 2$ có $M_{ii} \sim \mathcal{N}(0, 1)$ và $M_{12} \sim \mathcal{N}(0, 1/2)$, hãy tính xác suất chính xác để cả hai trị riêng cùng dương và so sánh với ước lượng tung đồng xu độc lập $2^{-2}$.
   :exlabel:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`

<!--en:aa3677ed-->
1. **Bảo đảm giảm qua nhiều bước.** Cho $f$ là hàm $L$-trơn bị chặn dưới bởi $f^\star$, và chạy hạ gradient với $\eta = 1/L$ xuất phát từ $\mathbf{x}_0$.
    1. Hãy lấy tổng :eqref:`gd-guarantee` qua $T$ bước để chứng minh rằng $\min_{0 \le t < T} \|\nabla f(\mathbf{x}_t)\|^2 \le 2L\,(f(\mathbf{x}_0) - f^\star)/T$. Cận trên này có đòi hỏi tính lồi hay không?
    1. Trên thung lũng xuất phát từ $(-5, -2)$ tại $T = 100$, hãy so sánh cận trên này với bình phương chuẩn gradient thực tế mà điểm lặp đạt tới.
   :exlabel:`ex_gd-guarantee-long-run`

<!--en:12e58a20-->
1. [code] **Các cực tiểu trong tầm với và vận hành dưới ngưỡng ổn định.**
    1. Hãy xác định bốn điểm cực tiểu địa phương của $f(x) = x\cos(0.15\pi x)$ trên khoảng $(-20, 30)$, tính $f''$ cùng ngưỡng ổn định $2/f''$ tại từng điểm, rồi thử nghiệm hạ gradient khởi tạo cách mỗi cực tiểu một khoảng $0.01$ tại tốc độ học bằng $0.9\times$ và $1.1\times$ ngưỡng của nó.
       :exlabel:`ex_gd-minima-within-reach`
    1. Trên mạng 25 tham số ở :numref:`subsec_gd-edge-of-stability`, hãy dự đoán độ nhọn cuối kỳ của `gd_sharpness(0.5, P0)` trước khi chạy mã, sau đó thử $\eta = 0.1$ trong $50{,}000$ bước ($2/\eta = 20$) và giải thích vì sao những lượt chạy khớp xong dữ liệu trước khi chạm tới $2/\eta$ vẫn giữ tính giảm đơn điệu (`rising = 0%`).
       :exlabel:`ex_gd-below-the-edge`

<!--en:aca2846c-->
1. [code] **Tiền điều kiện đường chéo dưới phép quay và bậc hội tụ của phương pháp Newton.** ●
    1. Hãy xoay thung lũng đi góc $\theta$ thông qua $\mathbf{H}_\theta = \mathbf{R}_\theta \operatorname{diag}(0.2, 4)\mathbf{R}_\theta^\top$. Hãy tính số điều kiện của ma trận Hesse đã tiền điều kiện đường chéo $\mathbf{D}^{-1/2}\mathbf{H}_\theta\mathbf{D}^{-1/2}$ (với $\mathbf{D} = \operatorname{diag}(\mathbf{H}_\theta)$) dưới dạng hàm theo $\theta$, và kiểm chứng bằng số tại $\theta = 45^\circ$ rằng tiền điều kiện đường chéo khi ấy chỉ còn tương đương việc đổi tốc độ học vô hướng với $\kappa = 20$.
       :exlabel:`ex_gd-diagonal-preconditioning`
    1. Hãy chạy phương pháp Newton 1D $x_{t+1} = x_t - f'(x_t)/f''(x_t)$ trên hàm $f(x) = \cosh(0.5x)$ từ $x_0 = 10$, ước lượng bậc hội tụ cục bộ $p$ trong quan hệ $|x_{t+1}| \approx C|x_t|^p$ gần $0$, rồi suy ra $p = 3$ từ khai triển Taylor của $x - 2\tanh(0.5x)$.
       :exlabel:`ex_gd-newton-order`

<!--en:29170301-->
[Thảo luận](https://d2l.discourse.group/t/351)

<!--en:4001df12-->
Bề mặt mất mát và hạ gradient<br>**thung lũng kém điều kiện · số điều kiện κ · điểm yên ngựa và vùng phẳng · bổ đề giảm · ngưỡng ổn định · tiền điều kiện hóa**

<!--en:95a80165-->
::: {.slide title="Vì sao hạ gradient bò chậm chạp hoặc bất ngờ phân kỳ"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:b528e02e-->
- **Cực tiểu hóa rủi ro thực nghiệm:** Phép cập nhật $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$ trong không gian nhiều chiều ($d \gg 10^6$) không bị chi phối bởi các cực tiểu địa phương xấu mà bởi ba tính chất hình học:

<!--en:173f3909-->
- **1. Tính kém điều kiện ($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$):** Tỷ số độ cong lớn chặn trần bước đi ổn định $\eta < 2/\lambda_{\max}$ và làm đói các phương thoải.

<!--en:47e0f47f-->
- **2. Điểm yên ngựa nhiều chiều và tăng độ nhọn dần:** Các điểm tới hạn ở mất mát cao hầu hết là điểm yên ngựa, còn độ nhọn $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ leo dần động cho tới khi dừng lại ở $2/\eta$.

<!--en:79117233-->
::: {.slide title="Thung lũng bậc hai: độ cong 0.2 và 4.0"}

<!--en:805524a0-->
[Mô hình bậc hai]{.kicker}

<!--en:0c66987e-->
Xét thung lũng song song trục tọa độ $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ có gradient $\nabla f(\mathbf{x}) = (0.2x_1, 4x_2)$ cùng hai độ cong $\lambda_1 = 0.2, \lambda_2 = 4.0$:

<!--en:91bab1ba-->
- **Cập nhật nhân tách rời từng tọa độ:**
  $$x_i \leftarrow (1 - \lambda_i \eta)\, x_i$$

<!--en:35a21bd3-->
- **Trần ổn định ($x_2$, $\lambda_2 = 4$):** Muốn co lại $|1 - 4\eta| < 1$ bắt buộc phải có **$\eta < 0.5$**.

<!--en:ce115c2a-->
- **Nhịp hội tụ ($x_1$, $\lambda_1 = 0.2$):** Với mọi $\eta < 0.5$ ổn định, hệ số nhân phương thoải thỏa mãn $1 - 0.2\eta > 0.9$, chỉ gọt được $<10\%$ sai số theo $x_1$ mỗi bước.

<!--en:bec8f0c0-->
::: {.slide title="Động lực tại η = 0.45: dao động vách dốc và bò chậm đáy thoải"}

<!--en:06892055-->
[Quỹ đạo trên thung lũng]{.kicker}

<!--en:3558836f-->
- Tại $\eta = 0.45$ (ngay dưới trần ổn định $2/\lambda_2 = 0.5$), hai tọa độ tiến triển với tốc độ khác biệt một trời một vực từ $(-5, -2)$:
  - **Vách dốc ($x_2$):** Hệ số nhân $1 - 4(0.45) = -0.80$ đổi dấu ở mọi bước, vọt qua đáy thung lũng trong khi biên độ co lại $20\%$ mỗi bước.
  - **Đáy thoải ($x_1$):** Hệ số nhân $1 - 0.2(0.45) = 0.91$ bò đơn điệu không đổi dấu; sau $30$ bước, $x_1 \approx -5 \times 0.91^{30} \approx -0.30$.

<!--en:231a1261-->
- Vector âm gradient $(1, 8)$ tại $(-5, -2)$ gần như chĩa thẳng ngang qua vách dốc chứ không hướng về gốc tọa độ.

<!--en:cddce95a-->
::: {.slide title="Cân bằng hai trục: kích thước bước tối ưu η* = 0.476"}

<!--en:9a07be39-->
[Quét kích thước bước]{.kicker}

<!--en:e9e5fc20-->
- Sự hội tụ đòi hỏi *cả hai* tọa độ cùng co xuống dưới $1\%$ khoảng cách ban đầu:
  $$1 - \lambda_1 \eta^\star = -(1 - \lambda_2 \eta^\star)$$

<!--en:9dcbfe02-->
- Giải phương trình cho $\eta^\star = \frac{2}{\lambda_1 + \lambda_2} = \frac{2}{4.2} \approx 0.476$, nơi cả hai hệ số nhân có cùng độ lớn $0.905$ và chạm mốc $1\%$ sau **$47$ bước**.

<!--en:520e0613-->
- **Vách dựng đứng phía trên $\eta^\star$:** Hạ nhẹ xuống $\eta = 0.45$ chỉ tốn thêm $2$ bước ($49$), trong khi nhích nhẹ lên $\eta = 0.49$ làm số bước tăng hơn gấp đôi ($113$ bước).

<!--en:9c5f5f8e-->
::: {.slide title="Hàm bậc hai tổng quát và số điều kiện κ"}

<!--en:369fb24d-->
[Phân tích theo cơ sở vector riêng]{.kicker}

<!--en:018a23dd-->
- **Các mode riêng tách rời:** Với $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{H}\mathbf{x}$ có các trị riêng $0 < \lambda_{\min} \le \cdots \le \lambda_{\max}$, mỗi vector riêng $\mathbf{v}_i$ co độc lập theo $(1 - \eta\lambda_i)^t$.

<!--en:64bd6682-->
- **Trần ổn định toàn cục:** Để mọi mode cùng co lại phải có $|1 - \eta\lambda_i| < 1$, bị thắt cổ chai bởi mode nhọn nhất: **$\eta < 2/\lambda_{\max}$**.

<!--en:b546660e-->
- **Số điều kiện $\kappa = \lambda_{\max}/\lambda_{\min}$:** Tại $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$, hệ số co xấu nhất là $\frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$, cần **$t \approx \frac{\kappa}{2}\ln\frac{1}{\epsilon}$** bước.

<!--en:3ba3d9ca-->
::: {.slide title="Điểm tới hạn: vì sao điểm yên ngựa áp đảo khi d lớn"}

<!--en:a864f85b-->
[Hình học phi lồi]{.kicker}

<!--en:de5f0258-->
Tại mọi điểm tới hạn ($\nabla f(\mathbf{x}) = \mathbf{0}$), phổ trị riêng của ma trận Hesse $\mathbf{H} = \nabla^2 f(\mathbf{x})$ phân loại hình học cục bộ:

<!--en:7cd7cdfc-->
- **Cực tiểu địa phương ($\mathbf{H} \succ \mathbf{0}$):** Toàn bộ $d$ trị riêng đều dương ngặt.

<!--en:bbb81a1a-->
- **Cực đại địa phương ($\mathbf{H} \prec \mathbf{0}$):** Toàn bộ $d$ trị riêng đều âm ngặt.

<!--en:99b4182e-->
- **Điểm yên ngựa:** Có cả trị riêng dương và âm (ví dụ $z = x^2 - y^2$).

<!--en:694c6396-->
- **Sự hiếm hoi tổ hợp của cực tiểu ở mất mát cao:** Nếu dấu trị riêng ở vùng mất mát cao phân bố xấp xỉ đối xứng quanh số không, xác suất cả $d$ trị riêng cùng dương cỡ $\sim 2^{-d}$, nên điểm tới hạn ở mất mát cao áp đảo là **điểm yên ngựa**.

<!--en:7d69cbdc-->
::: {.slide title="Vì sao điểm yên ngựa chặt không bẫy được hạ gradient"}

<!--en:2254ea91-->
[Thoát khỏi điểm yên ngựa]{.kicker}

<!--en:51809a55-->
- **Lực đẩy hàm mũ dọc theo các mode bất ổn:** Tại điểm yên ngựa chặt có trị riêng âm $\lambda = -\mu < 0$, mỗi bước gradient khuếch đại độ lệch $c_t$:
  $$c_{t+1} = (1 + \eta\mu)\, c_t$$

<!--en:f614500b-->
- **Đa tạp ổn định có độ đo bằng không:** Khởi tạo ngẫu nhiên luôn có hình chiếu khác không lên phương bất ổn với xác suất bằng $1$ (Lee và cộng sự, 2016).

<!--en:70cc3e66-->
- **Thời gian thoát logarit:** Thoát từ độ lệch ban đầu $\delta > 0$ ra khoảng cách $1$ chỉ mất $t \approx \frac{\ln(1/\delta)}{\eta\mu}$ bước – và nhiễu minibatch còn hích điểm lặp khỏi sống yên ngựa ngay cả khi $\delta = 0$.

<!--en:600960cb-->
::: {.slide title="Vùng phẳng kích hoạt so với phổ Hesse khối nền – ngoại lai"}

<!--en:74fc93cd-->
[Vùng phẳng và phổ mạng nơ-ron]{.kicker}

<!--en:53449900-->
- **Vùng phẳng kích hoạt:** Dù không có điểm tới hạn nào, hàm phi tuyến bão hòa vẫn tạo ra miền phẳng mênh mông – trên $f(x) = \tanh(x)$ tại $x = 4$, $f'(4) = 1 - \tanh^2(4) \approx 0.0013$ khiến hạ gradient với $\eta = 1$ mất $370$ bước chỉ để nhích từ $x = 4$ về $x = 2$.

<!--en:a5a6c253-->
- **Khắc phục bằng kiến trúc:** Mạng hiện đại xóa bỏ vùng phẳng bão hòa nhờ hàm kích hoạt ReLU/GELU, LayerNorm/BatchNorm và kết nối tắt.

<!--en:b5f2df5e-->
- **Phổ Hesse thực nghiệm:** Thứ còn lại là **tính kém điều kiện** gay gắt: một khối lớn trị riêng nằm sát số không đi kèm vài trị riêng dương ngoại lai lớn mà cực đại của chúng (**độ nhọn** $\lambda_{\max}$) khóa trần $\eta < 2/\lambda_{\max}$.

<!--en:2567003f-->
::: {.slide title="Tính L-trơn và bổ đề giảm"}

<!--en:93d69e5c-->
[Bảo đảm cho hàm phi bậc hai]{.kicker}

<!--en:b83f2c8f-->
- **Cận trên bậc hai (tính $L$-trơn):** Nếu $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ ở khắp nơi thì $f(\mathbf{x}+\boldsymbol{\epsilon}) \le f(\mathbf{x}) + \boldsymbol{\epsilon}^\top\nabla f(\mathbf{x}) + \frac{L}{2}\|\boldsymbol{\epsilon}\|^2$.

<!--en:47ef1e19-->
- **Bổ đề giảm ($\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x})$):**
  $$f(\mathbf{x} - \eta\nabla f(\mathbf{x})) \le f(\mathbf{x}) - \eta\Big(1 - \frac{\eta L}{2}\Big)\|\nabla f(\mathbf{x})\|^2$$

<!--en:f6b484df-->
- **Bảo đảm giảm:** Mọi $0 < \eta < 2/L$ đều làm giảm ngặt $f$, đạt mức giảm bảo đảm một bước lớn nhất bằng $\frac{\|\nabla f\|^2}{2L}$ tại $\eta = 1/L$.

<!--en:086e89cd-->
::: {.slide title="Cách tốc độ học sàng lọc các cực tiểu theo độ nhọn"}

<!--en:787edb90-->
[Tính ổn định tuyến tính của cực tiểu]{.kicker}

<!--en:7cc06f81-->
- **Bộ lọc độ cong:** Gần cực tiểu $x^\star$ có độ cong $\lambda = f''(x^\star) > 0$, mỗi bước nhân độ lệch $x - x^\star$ với $1 - \eta\lambda$:
  - **Ổn định ($\lambda < 2/\eta$):** $|1 - \eta\lambda| < 1$ hút các điểm lặp vào $x^\star$.
  - **Bất ổn ($\lambda > 2/\eta$):** $1 - \eta\lambda < -1$ hất điểm lặp văng khỏi lòng chảo.

<!--en:b20f8be8-->
- **Trên $f(x) = x\cos(0.15\pi x)$:** Tại $\eta = 0.5$ ($2/\eta = 4$), cả cực tiểu sâu nhọn ($f'' = 1.81$) lẫn cực tiểu nông phẳng ($f'' = 0.98$) đều ổn định; nâng lên $\eta = 2.0$ ($2/\eta = 1$) làm mất ổn định cực tiểu sâu ($-2.62$) và ép hội tụ sang cực tiểu phẳng.

<!--en:5230d79b-->
::: {.slide title="Sàng lọc độ nhọn trong thực tế: η = 0.5 so với η = 2.0"}

<!--en:acde40e1-->
[Minh họa thực nghiệm]{.kicker}

<!--en:d7a6b308-->
- Xuất phát từ $x_0 = 10$ trên hàm $f(x) = x\cos(0.15\pi x)$:
  - **$\eta = 0.5$ ($2/\eta = 4 > 1.81$):** Hội tụ nhanh xuống cực tiểu sâu nhưng nhọn hơn tại $x = 7.269$.
  - **$\eta = 2.0$ ($2/\eta = 1 < 1.81$):** Cực tiểu sâu trở nên bất ổn ($1 - \eta f'' = -2.62$), hất văng điểm lặp khỏi lòng chảo sâu để đáp xuống cực tiểu nông nhưng phẳng hơn ở gần $x = -1.83$ ($f'' = 0.98 < 1$).

<!--en:998dde88-->
- **Nguyên lý cốt lõi:** Tốc độ học $\eta$ sàng lọc nghiệm theo **độ cong ($\lambda_{\max} \le 2/\eta$)** chứ không theo độ sâu mất mát.

<!--en:a8e66899-->
::: {.slide title="Tăng độ nhọn dần và ngưỡng ổn định"}

<!--en:da8a976d-->
[Động lực học mạng nơ-ron]{.kicker}

<!--en:f98549cb-->
- Trong mạng nơ-ron huấn luyện bằng hạ gradient toàn tập, độ nhọn Hesse $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ không đứng yên – nó **tăng đều đặn** khi mất mát giảm xuống (**tăng độ nhọn dần**, Cohen và cộng sự, 2021).

<!--en:e5230551-->
- Trên mạng MLP $\tanh$ 25 tham số khớp $y = \sin(3x)$, ta tính ma trận Hesse $25 \times 25$ chính xác sau mỗi $500$ bước qua $10$ khởi tạo ngẫu nhiên:
  - Độ nhọn chuẩn hóa $\frac{\lambda_{\max}}{2/\eta}$ leo dần cho tới khi chạm **$1.0$** ($\lambda_{\max} \approx 2/\eta$) rồi đi ngang tại đó suốt phần còn lại của quá trình huấn luyện.

<!--en:2c875903-->
::: {.slide title="Tại ngưỡng ổn định: quá trình giảm không đơn điệu" layout="tall-output"}

<!--en:b892d649-->
[Tự ổn định quanh 2/η]{.kicker}

<!--en:621b785e-->
- **Trên cả $10$ khởi tạo ngẫu nhiên:** các lượt chạy ở $\eta = 0.4$ dừng tại độ nhọn $\lambda_{\max} \approx 5.0 = 2/0.4$; hầu hết các lượt chạy ở $\eta = 0.25$ leo cao hơn tới $\lambda_{\max} \approx 8.0 = 2/0.25$ (một vài lượt khớp xong dữ liệu trước nên nằm ngay dưới ngưỡng, có số bước tăng mất mát $\approx 0\%$).

<!--en:61634499-->
- **Vì sao lượt chạy không phân kỳ?** Ngay khi $\lambda_{\max}$ tạm vượt $2/\eta$, dao động phình lớn dọc vector riêng nhọn nhất ($1 - \eta\lambda_{\max} \approx -1$, khiến mất mát tăng ở $\sim 50\%$ số bước) ghép với đạo hàm bậc ba của mất mát đẩy điểm lặp dạt sang vùng phẳng hơn (Damian và cộng sự, 2023).

<!--en:f1709aa0-->
::: {.slide title="Phương pháp Newton và lý do nghịch đảo Hesse chính xác thất bại"}

<!--en:f20fdef3-->
[Tối ưu hóa bậc hai]{.kicker}

<!--en:2102cae4-->
- **Bước Newton ($\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1}\nabla f(\mathbf{x})$):** Co giãn từng phương riêng theo $1/\lambda_i$, ép $\kappa \to 1$ và giải mọi hàm bậc hai xác định dương chỉ trong $1$ bước.

<!--en:e2201d53-->
- **Vì sao bước Newton chính xác bất khả thi trong học sâu:**
  1. **Lưu trữ $O(d^2)$ và nghịch đảo $O(d^3)$:** $\mathbf{H}$ có tới $10^{18}$ phần tử khi $d = 10^9$.
  2. **Hút vào điểm yên ngựa:** Trị riêng âm $\lambda_i < 0$ làm đảo dấu bước nhảy và kéo điểm lặp *leo ngược dốc* về phía điểm yên ngựa hoặc cực đại.
  3. **Khuếch đại nhiễu:** Nghịch đảo các ước lượng độ cong nhỏ bị nhiễu làm bùng nổ phương sai minibatch.

<!--en:6c1d068c-->
::: {.slide title="Tiền điều kiện đường chéo: co giãn từng tọa độ"}

<!--en:5e0396e7-->
[Co giãn độ cong chi phí thấp]{.kicker}

<!--en:bf70c3dc-->
- **Hạ gradient có tiền điều kiện** $\mathbf{x} \leftarrow \mathbf{x} - \eta\mathbf{P}^{-1}\nabla f(\mathbf{x})$ thay $\mathbf{H}$ bằng xấp xỉ $\mathbf{P}$ rẻ tiền cỡ $O(d)$ nhằm hạ số điều kiện hiệu dụng của $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$.

<!--en:1312c5d0-->
- **Tiền điều kiện đường chéo ($\mathbf{P} = \operatorname{diag}(\mathbf{H})$):**
  $$x_i \leftarrow x_i - \eta\,\frac{\partial_i f(\mathbf{x})}{H_{ii}}$$

<!--en:8248b32e-->
- Trên thung lũng song song trục ($\operatorname{diag}(\mathbf{H}) = (0.2, 4)$), cả hai tọa độ đều co theo $1 - \eta$, ép $\kappa = 20 \to 1$ và đạt sai số $1\%$ chỉ sau **$7$ bước** tại $\eta = 0.5$ ($0.5^7 \approx 0.0078$) thay vì $47$ bước.

<!--en:e97a3476-->
::: {.slide title="Kiểm tra khái niệm: số điều kiện, ổn định và độ nhọn"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:14696181-->
Tính kết quả số chính xác cho từng tình huống dưới đây:

<!--en:e48c33c7-->
1. **Số điều kiện và số bước lặp:** Một hàm mục tiêu bậc hai có trị riêng trải từ $\lambda_{\min} = 0.05$ đến $\lambda_{\max} = 10$. Hãy tìm tốc độ học ổn định cực đại $\eta_{\max}$, số điều kiện $\kappa$ và số bước xấp xỉ $t \approx \frac{\kappa}{2}\ln(1/\epsilon)$ để đạt sai số $\epsilon = e^{-4} \approx 1.8\%$ tại $\eta^\star$?

<!--en:f64231bc-->
2. **Dự đoán ngưỡng ổn định:** Trên mạng $\tanh$ 25 tham số, nếu chạy hạ gradient toàn tập tại $\eta = 0.5$, quá trình tăng độ nhọn dần sẽ đi ngang tại độ nhọn Hesse $\lambda_{\max}$ bằng bao nhiêu?

<!--en:351a2bed-->
3. **Cạm bẫy khi xoay thung lũng:** Nếu xoay hàm $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ đi góc $45^\circ$, hai phần tử đường chéo $H_{11}, H_{22}$ của ma trận Hesse sau khi xoay bằng bao nhiêu, và số điều kiện sau khi tiền điều kiện đường chéo bằng bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:babefb6b-->
1. **$\eta_{\max} = 2/\lambda_{\max} = 0.2$**; **$\kappa = 10 / 0.05 = 200$**; và **$t \approx \frac{200}{2} \times 4 = 400$ bước**.

<!--en:03562ec1-->
2. Độ nhọn dừng lại ngay tại trần ổn định **$\lambda_{\max} \approx 2/\eta = 2/0.5 = 4.0$**.

<!--en:a57d0640-->
3. Tại góc xoay $45^\circ$, $H_{11} = H_{22} = \frac{0.2 + 4.0}{2} = 2.1$ bằng hệt nhau. Chia cho $\operatorname{diag}(\mathbf{H})$ lúc này chỉ tương đương co giãn $\eta$ đi $1/2.1$, giữ **$\kappa = 20$ không đổi**, thúc đẩy sự ra đời của động lượng (§{sec_momentum}) và tiền điều kiện toàn ma trận (§{sec_muon}).

<!--en:780920cf-->
::: {.slide title="Tóm tắt: bề mặt mất mát, số điều kiện và hạ gradient"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:75261ab7-->
| Khái niệm / hiện tượng | Công thức toán học | Hành vi co giãn và ổn định | Ý nghĩa thực hành |

<!--en:ace98ed6-->
| **Trần ổn định bậc hai** | $\eta < \frac{2}{\lambda_{\max}}$ | Vector riêng dốc nhất đổi dấu và phân kỳ nếu $\eta\lambda_{\max} \ge 2$ | Trị riêng Hesse ngoại lai nhọn nhất chặn trần tốc độ học toàn cục |

<!--en:74069387-->
| **Số điều kiện $\kappa$** | $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} \ge 1$ | Số bước đạt độ chính xác $\epsilon$ tăng theo $t \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ tại $\eta^\star = \frac{2}{\lambda_{\min}+\lambda_{\max}}$ | Không tốc độ học vô hướng $\eta$ nào tăng tốc được thung lũng kém điều kiện ($\kappa \gg 1$) |

<!--en:e241f550-->
| **Thoát điểm yên ngựa chặt** | $c_{t+1} = (1 + \eta\mu)c_t$ ($\lambda = -\mu < 0$) | Thoát sau $O(\frac{1}{\eta\mu}\log\frac{1}{\delta})$ bước từ khởi tạo ngẫu nhiên | Điểm yên ngựa nhiều chiều không bẫy được hạ gradient |

<!--en:7fa69be4-->
| **Bổ đề giảm $L$-trơn** | $\Delta f \le -\eta(1 - \frac{\eta L}{2})\|\nabla f\|^2$ | Giảm ngặt với $0 < \eta < 2/L$; bước bảo đảm tối ưu $\eta = 1/L$ | Chặn tiến triển một bước khi $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ |

<!--en:8fdf881b-->
| **Ngưỡng ổn định** | $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t)) \to \frac{2}{\eta}$ | Tăng độ nhọn dần dừng tại $2/\eta$ kèm các bước không đơn điệu | $\eta$ lớn chọn lòng chảo phẳng hơn; khởi động tốc độ học dẫn vào vùng phẳng |

<!--en:4e0e3516-->
| **Tiền điều kiện đường chéo** | $\mathbf{x} \leftarrow \mathbf{x} - \eta\,\operatorname{diag}(\mathbf{H})^{-1}\nabla f(\mathbf{x})$ | Ép $\kappa \to 1$ dọc trục với bộ nhớ $O(d)$ ($47 \to 7$ bước) | Động lực cho co giãn tọa độ trực tuyến trong AdaGrad, RMSProp và Adam |
