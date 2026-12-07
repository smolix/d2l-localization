<!--en:15e3bac5-->
# Phương pháp độ cong: Newton, tựa Newton và miền tin cậy

<!--en:01b52458-->
Thuật toán hạ gradient không bao giờ đo độ cong của hàm mà nó cực tiểu hóa; nó chỉ cam chịu độ cong ấy. Phương dốc nhất kìm chặt cỡ bước, kéo theo phương thoải nhất phải bò từng chút một, làm số vòng lặp tăng tỷ lệ với số điều kiện $\kappa$ – hoặc với $\sqrt\kappa$ khi bổ sung động lượng (:numref:`subsec_mdl-momentum-acceleration`). Trên ví dụ xuyên suốt $\tfrac12(x_1^2 + 1000\,x_2^2)$, hạ gradient phải mất tới $6{,}908$ bước, hay $315$ bước khi có động lượng. Thế nhưng bất kỳ ai nhìn qua bài toán này cũng giải nhẩm được ngay: chỉ cần chia từng tọa độ của gradient cho độ cong tương ứng của nó ($1$ hoặc $1000$) là đúng một bước nhảy đã đáp thẳng xuống điểm cực tiểu. Vậy một bộ tối ưu có thể đạt được gì nếu chủ động tính đến độ cong thay vì chỉ gồng mình chịu đựng nó?

<!--en:151ea6bb-->
Câu trả lời kinh điển là phương pháp Newton, ra đời sớm hơn hạ gradient tới một thế kỷ rưỡi. Tại mỗi điểm lặp, phương pháp khớp một xấp xỉ bậc hai cho hàm mục tiêu rồi nhảy thẳng tới điểm cực tiểu của mô hình bậc hai đó. Trong mục này, chúng ta khảo sát xem bước nhảy ấy hội tụ nhanh tới đâu, tiêu tốn chi phí bao nhiêu, sụp đổ ở chỗ nào, và có thể khôi phục được bao nhiêu phần thông tin độ cong chỉ từ các gradient khi không tính được đạo hàm cấp hai. Ở gần điểm cực tiểu, phương pháp Newton nhanh đáng kinh ngạc; tuy nhiên đối với mạng nơ-ron, việc lập ma trận Hesse quá đắt đỏ, còn trên các hàm không lồi thì phương pháp lại bị hút về điểm yên ngựa dễ dàng chẳng kém gì về điểm cực tiểu. Vì thế tiếp theo ta chuyển sang hai biện pháp khắc phục: các phương pháp tựa Newton tái tạo dần độ cong từ hiệu các gradient liên tiếp, và các phương pháp miền tin cậy bó hẹp mỗi bước nhảy trong một lân cận nơi mô hình bậc hai thực sự phản ánh đúng hàm mục tiêu.

<!--en:f655f1b2-->
Khi huấn luyện mạng học sâu, những phương pháp cổ điển này ít được dùng trực tiếp hơn nhiều so với các bộ tối ưu bậc nhất, và ta nên nhìn thẳng vào lý do: ma trận Hesse đầy đủ quá khổng lồ không thể lưu trữ, còn nhiễu minibatch làm hỏng các ước lượng độ cong dựa trên hiệu hai gradient. Dẫu vậy, những tư tưởng nền tảng của chúng vẫn hiện diện khắp nơi trong học sâu: phép co giãn theo từng tọa độ của Adam đóng vai trò xấp xỉ đường chéo thay cho nghịch đảo ma trận Hesse của Newton (:numref:`sec_mdl-adaptive-stochastic-methods`), còn số hạng giảm chấn cộng thêm vào các ma trận độ cong giữ đúng vai trò ổn định hóa như một miền tin cậy. Kết quả trung tâm cần ghi nhớ là tốc độ hội tụ bậc hai của phương pháp Newton ở :eqref:`eq_mdl-opt-newton-error`; tiểu mục bàn về các phương pháp tựa Newton có thể bỏ qua trong lần đọc đầu tiên. Từ :numref:`sec_mdl-gradient-based-optimization`, ta mang sang đây hai công cụ quen thuộc: điều kiện Armijo cho tìm kiếm theo tia quay lui và hàm thử $\tfrac12 x^2 + \cos y$ có điểm yên ngựa từng làm hạ gradient chững lại.

<!--en:5e0e312d-->
## Phương pháp Newton

<!--en:d80462f5-->
Hạ gradient dựng một xấp xỉ tuyến tính cho $f$ tại điểm hiện tại. Vì hàm tuyến tính không có cực tiểu, thuật toán không thể tự chọn độ dài bước nhảy mà phải cậy nhờ một tốc độ học đưa từ ngoài vào. Trái lại, một xấp xỉ bậc hai luôn có cực tiểu duy nhất bất cứ khi nào nó uốn cong hướng lên trên, trao cho ta một bước nhảy có độ dài được hình học cục bộ tự động ấn định.

<!--en:7cce7f9c-->
### Bước Newton

<!--en:90912a05-->
Phương pháp Newton để cho độ cong cục bộ quyết định đồng thời cả hướng lẫn độ dài bước nhảy (:numref:`subsec_gd-newton`). Viết $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$, ta xấp xỉ $f$ quanh $\mathbf{x}_k$ bằng khai triển Taylor bậc hai theo vector dịch chuyển $\mathbf{p}$:

<!--en:d7c7cc92-->
Khi ma trận Hesse $\nabla^2 f(\mathbf{x}_k)$ xác định dương, mô hình $m_k$ là một mặt chảo lồi ngặt có điểm cực tiểu duy nhất tìm được bằng cách giải $\nabla m_k(\mathbf{p}) = \mathbf{g}_k + \nabla^2 f(\mathbf{x}_k)\,\mathbf{p} = \mathbf{0}$. Giải phương trình này theo $\mathbf{p}$ rồi dịch chuyển thẳng tới đó cho ta **phương pháp Newton**:

<!--en:fe5c3358-->
![Một bước Newton trên hàm $f(x) = \tfrac14 x^4 + \tfrac12 x^2$ xuất phát từ $x_k = 1$. Mô hình bậc hai $m_k$ (nét đứt) có cùng giá trị, độ dốc và độ cong với $f$ tại $x_k$, và bước nhảy $p$ đưa điểm lặp tới cực tiểu của mô hình là $x_{k+1} = \tfrac12$. Điểm cực tiểu thực của $f$ là $x^\star = 0$.](../img/mdl-opt-newton-model.svg)

<!--en:6ac405c8-->
:numref:`fig_mdl-opt-newton-model` minh họa một bước như vậy trong không gian một chiều. Hãy lưu ý rằng trong :eqref:`eq_mdl-opt-newton-step` không hề có tham số cỡ bước nào: ma trận Hesse nghịch đảo đã tự co giãn từng phương theo đúng độ cong của phương đó. Nhìn rộng hơn, hướng Newton thuộc họ các bước nhảy có tiền điều kiện $\mathbf{d} = -\mathbf{P}^{-1}\nabla f$ với ma trận xác định dương $\mathbf{P}$ (ở đây $\mathbf{P} = \nabla^2 f$). Mọi hướng thuộc họ này đều là hướng giảm vì $\nabla f^\top \mathbf{d} = -\nabla f^\top \mathbf{P}^{-1}\nabla f < 0$. Thực chất, hướng Newton chính là hướng dốc xuống nhanh nhất khi độ dài bước nhảy được đo bằng chuẩn cảm sinh bởi ma trận Hesse thay vì chuẩn Euclid (Bài tập :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`).

<!--en:d5358fc2-->
Trên hàm bậc hai xác định dương $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, mô hình Taylor khớp chính xác hàm gốc, nên chỉ một bước Newton duy nhất đã đáp ngay xuống điểm cực tiểu: $\mathbf{x}_1 = \mathbf{x}_0 - \mathbf{A}^{-1}\mathbf{A}\mathbf{x}_0 = \mathbf{0}$, bất kể số điều kiện $\kappa$ lớn tới đâu. Nguyên nhân sâu xa không chỉ nằm ở phép giản ước ma trận: phương pháp Newton có tính **bất biến affine**, nghĩa là quỹ đạo của nó không phụ thuộc vào cách chọn hệ tọa độ. Dưới mọi phép đổi biến tuyến tính khả nghịch $\mathbf{x} = \mathbf{T}\mathbf{y}$, chạy phương pháp Newton trên $f(\mathbf{T}\mathbf{y})$ sinh ra dãy điểm lặp là ảnh chính xác qua ánh xạ đó của dãy lặp Newton trên $f$. Ngược lại, hạ gradient bị đổi đường đi dưới mọi ma trận không trực giao $\mathbf{T}$, còn nhân ma trận trực giao với một hằng số vô hướng thì tương đương co giãn lại cỡ bước hiệu dụng (Bài tập :exref:`ex_mdl-gradient-based-optimization-newton-show-that-any`). Bởi luôn tồn tại phép biến đổi tuyến tính biến một hàm bậc hai xác định dương bất kỳ thành mặt cầu hoàn hảo, số điều kiện không thể tác động tới phương pháp Newton. Dưới con mắt của phương pháp Newton, một thung lũng hẹp kéo dài chẳng qua chỉ là chiếc bát tròn vẽ trên tờ giấy bị kéo giãn.

<!--en:ba1c9b52-->
### Hội tụ bậc hai

<!--en:33bcb181-->
Đối với hàm mục tiêu phi bậc hai tổng quát, mô hình Taylor chỉ là xấp xỉ cục bộ nên một bước không còn đủ để về đích. Thứ còn giữ lại được là tốc độ hội tụ cực nhanh. Một khi điểm lặp lọt vào lân cận của điểm cực tiểu, phương pháp Newton hội tụ nhanh hơn hẳn cấp số nhân, và phép chứng minh gần như chỉ cần định lý cơ bản của giải tích. Ký hiệu $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ là sai số ở vòng lặp thứ $k$.

<!--en:6e300e8f-->
**Mệnh đề (hội tụ bậc hai).** *Giả sử $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, và trên một hình cầu tâm $\mathbf{x}^\star$ ma trận Hesse thỏa mãn $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ cùng $\|\nabla^2 f(\mathbf{x}) - \nabla^2 f(\mathbf{y})\| \le L_2\|\mathbf{x} - \mathbf{y}\|$. Nếu $\mathbf{x}_k$ nằm trong hình cầu đó, thì*

<!--en:191178d2-->
**Chứng minh.** Viết tắt $\nabla^2 f_k = \nabla^2 f(\mathbf{x}_k)$. Vì $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, trừ hai vế của công thức cập nhật Newton cho $\mathbf{x}^\star$ ta được $\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\big[\nabla^2 f_k\,\mathbf{e}_k - (\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star))\big]$. Áp dụng định lý cơ bản của giải tích dọc theo đoạn thẳng nối từ $\mathbf{x}^\star$ tới $\mathbf{x}_k$ giúp biểu diễn hiệu hai gradient thành $\int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$, biến biểu thức trong ngoặc vuông thành $\int_0^1 \big[\nabla^2 f_k - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$. Do hai điểm $\mathbf{x}_k$ và $\mathbf{x}^\star + t\mathbf{e}_k$ cách nhau một đoạn $(1 - t)\mathbf{e}_k$, điều kiện Lipschitz trên ma trận Hesse chặn chuẩn của tích phân này không vượt quá $\int_0^1 L_2(1 - t)\|\mathbf{e}_k\|^2\,dt = \tfrac{L_2}{2}\|\mathbf{e}_k\|^2$. Kết hợp thêm cận $\|(\nabla^2 f_k)^{-1}\| \le 1/\mu$ ta hoàn tất chứng minh. $\blacksquare$

<!--en:058a3289-->
Để thấy rõ ý nghĩa của :eqref:`eq_mdl-opt-newton-error`, hãy nhân cả hai vế với $L_2/(2\mu)$: $\tfrac{L_2}{2\mu}\|\mathbf{e}_{k+1}\| \le \big(\tfrac{L_2}{2\mu}\|\mathbf{e}_k\|\big)^2$. Sai số sau khi đổi thang được bình phương ở mỗi bước. Nếu giá trị này khởi đầu nhỏ hơn $1$, nó sẽ giảm đơn điệu và mọi điểm lặp tiếp theo đều nằm gọn trong hình cầu hội tụ. Ngay khi sai số xuống dưới $0.1$, nó lao dốc qua $10^{-2}$, $10^{-4}$, $10^{-8}$ – tức tăng gần gấp đôi số chữ số thập phân chính xác sau mỗi vòng lặp. Hãy đặt tốc độ ấy cạnh hạ gradient trên ví dụ xuyên suốt vốn phải mất khoảng $1{,}150$ bước mới kiếm thêm được một chữ số chính xác. Điểm đánh đổi nằm ngay trong giả thiết của mệnh đề: tốc độ hội tụ bậc hai này chỉ mang tính cục bộ và không bảo đảm điều gì chừng nào điểm lặp chưa tiến lại đủ gần $\mathbf{x}^\star$.

<!--en:00daebf2-->
Khi còn ở xa $\mathbf{x}^\star$, bước Newton thuần túy có thể vọt lố ngay cả khi ma trận Hesse xác định dương. Biện pháp an toàn tiêu chuẩn là **giảm chấn**: cập nhật theo $\mathbf{x}_k + \alpha_k\mathbf{p}_k$ dọc theo hướng Newton $\mathbf{p}_k = -(\nabla^2 f(\mathbf{x}_k))^{-1}\mathbf{g}_k$, chọn $\alpha_k \le 1$ bằng cách quay lui cho tới khi thỏa mãn điều kiện Armijo $f(\mathbf{x}_k + \alpha\mathbf{p}_k) \le f(\mathbf{x}_k) + c\,\alpha\,\mathbf{g}_k^\top\mathbf{p}_k$ (dạng tổng quát cho hướng giảm bất kỳ của quy tắc Armijo trong :numref:`sec_mdl-gradient-based-optimization`). Khi đã vào gần điểm cực tiểu có ma trận Hesse xác định dương, bước đầy đủ $\alpha = 1$ tự động vượt qua phép kiểm tra này với mọi $c < \tfrac12$, nên khâu giảm chấn không gây thêm chi phí nào một khi pha hội tụ bậc hai bắt đầu.

<!--en:7040e56b-->
Để kiểm tra các dự đoán trên bằng mã nguồn, ta xét bài toán hồi quy logistic có điều chuẩn $\ell_2$ trên $n = 200$ mẫu tổng hợp trong không gian $d = 5$ chiều:

<!--en:bfbfcef0-->
với nhãn nhị phân $y_i = \pm 1$ lấy mẫu từ mô hình logistic (ta ký hiệu $\nu$ cho hệ số suy giảm trọng số để dành chữ $\lambda$ cho các trị riêng). Ô mã thiết lập bên dưới đồng thời tính sẵn nghiệm tối ưu tham chiếu $\mathbf{w}^\star$ bằng $4{,}000$ bước hạ gradient cỡ $\eta = 0.5$ – nằm an toàn bên dưới ngưỡng $2/L$ vì $L = \lambda_{\max}(\mathbf{X}^\top\mathbf{X})/(4n) + \nu$ ở đây chỉ khoảng $0.4$ (Bài tập :exref:`ex_mdl-gradient-based-optimization-smoothness-constants`).

<!--en:8280cebb-->
Giờ ta kiểm tra trực tiếp cả hai dự đoán. Trên hàm bậc hai xuyên suốt $\mathrm{diag}(1, 1000)$, một bước Newton duy nhất sẽ thay thế cho $\log 10^6/\log(1001/999) \approx 6{,}908$ bước của hạ gradient ở cỡ bước cố định tối ưu (:numref:`subsec_mdl-momentum-acceleration`). Còn trên hàm mất mát logistic phi bậc hai, số mũ âm của chuẩn gradient sẽ tăng xấp xỉ gấp đôi sau mỗi vòng lặp ngay khi bước vào pha hội tụ cục bộ.

<!--en:37274c65-->
Cả hai dự đoán đều nghiệm đúng. Trên hàm bậc hai, chỉ một bước Newton đã đưa sai số thẳng về không, trong khi hạ gradient bước cố định tối ưu chỉ co được theo hệ số $0.998$ mỗi bước và đòi hỏi tới $6{,}908$ vòng lặp. Trên mất mát logistic, chuẩn gradient khởi đầu ở mức vài phần mười rồi lao xuống dưới $10^{-8}$ ngay ở vòng lặp thứ năm, với bậc độ lớn tăng gần gấp đôi sau mỗi bước khi đã đủ nhỏ. Chỉ sau sáu vòng lặp, nghiệm của Newton đã khớp với nghiệm tham chiếu tới khoảng $10^{-15}$, chạm đúng giới hạn chính xác của bản thân nghiệm tham chiếu. Sáu lần giải hệ phương trình tuyến tính đã hoàn thành công việc của $4{,}000$ bước hạ gradient.

<!--en:1313a13d-->
### Chi phí của một bước nhảy

<!--en:28ecbc48-->
Đáng tiếc là nếu chỉ đếm số vòng lặp thì ta đã quá ưu ái phương pháp Newton. Ma trận Hesse chứa $d^2$ phần tử, và giải hệ phương trình tuyến tính trong :eqref:`eq_mdl-opt-newton-step` nói chung tiêu tốn $O(d^3)$ phép toán ở mỗi bước. Với $d = 5$ chi phí ấy không đáng kể, nhưng với một mạng nơ-ron chỉ ở quy mô vừa phải gồm $10^8$ tham số, ma trận Hesse đã có tới $10^{16}$ phần tử – loại phương pháp Newton chính xác ra khỏi vòng chiến ngay từ trước khi kịp bước bước đầu tiên (:numref:`subsec_gd-newton`). Các giải pháp thay thế khả thi hoặc xấp xỉ ma trận Hesse từ lịch sử gradient như họ phương pháp tựa Newton dưới đây, hoặc dùng các bộ tiền điều kiện đường chéo và có cấu trúc rẻ tiền (:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:fc55be48-->
### Điểm yên ngựa

<!--en:af739f3f-->
Chi phí tính toán chưa phải nhược điểm duy nhất của phương pháp Newton, và cũng chưa phải nhược điểm giàu tính gợi mở nhất. Bởi bước Newton chỉ đơn thuần giải phương trình $\nabla m_k = \mathbf{0}$, nó nhảy thẳng tới điểm dừng của mô hình bậc hai bất kể điểm dừng đó là cực tiểu, cực đại hay điểm yên ngựa. Hãy quay lại hàm $f(x, y) = \tfrac12 x^2 + \cos y$ trong :numref:`sec_mdl-gradient-based-optimization` – hàm có điểm yên ngựa tại gốc tọa độ và điểm cực tiểu bằng $-1$ tại $(0, \pi)$ – rồi khởi hành từ $(0.5, 0.3)$. Tại đây gradient bằng $(0.5, -\sin 0.3) = (0.5, -0.296)$, còn ma trận Hesse $\mathrm{diag}(1, -\cos 0.3) = \mathrm{diag}(1, -0.955)$ không xác định dấu: bề mặt cong lên theo phương $x$ nhưng lại úp xuống theo phương $y$. Xuất phát từ điểm này, một bước Newton sẽ đẩy tọa độ $y$ đi theo chiều nào nếu đem so với một bước hạ gradient thông thường có $\eta = 1$?

<!--en:22e08fab-->
Bước Newton đầu tiên đưa thẳng $x$ về $0$ và đưa $y$ về $0.3 - \tan 0.3 = -0.0093$; bước thứ hai đẩy $y$ tới $2.7 \times 10^{-7}$. Ta đang chứng kiến tận mắt tốc độ hội tụ cục bộ cực nhanh của Newton (ở đây thậm chí đạt bậc ba vì $y - \tan y \approx -y^3/3$), nhưng lại lao thẳng điểm lặp vào điểm yên ngựa $(0, 0)$ có giá trị $f = 1$. Ngược lại, hạ gradient đẩy $y$ đi theo chiều đối diện qua các mốc $0.60$, $1.16$, $2.07$, $2.95$, $3.140$ rồi $3.1416$, chạm tới đúng điểm cực tiểu $(0, \pi)$ có $f = -1$. Mô hình cục bộ tinh vi hơn lại dẫn tới nghiệm tệ hơn. Vì độ cong dọc theo trục $y$ mang dấu âm, điểm dừng của mô hình bậc hai là một điểm yên ngựa, mà phương pháp Newton thì hoàn toàn mù trước sự khác biệt giữa điểm yên ngựa và điểm cực tiểu. Phương pháp miền tin cậy (:numref:`subsec_mdl-trust-region`) sẽ khắc phục triệt để khuyết điểm này.

<!--en:600a83e4-->
## Phương pháp tựa Newton

<!--en:ac09dcdb-->
Phương pháp Newton đòi hỏi đạo hàm cấp hai tường minh. Liệu ta có thể suy ra độ cong ngay từ những gradient mà đằng nào ta cũng đang tính hay không? Khi gradient biến thiên mạnh dọc theo một bước nhảy, chắc chắn hàm mục tiêu có độ cong lớn theo phương đó. Một bộ tối ưu biết ghi chép lại những biến thiên ấy có thể lắp ghép dần mô hình xấp xỉ ma trận Hesse mà không cần tính đạo hàm cấp hai lần nào.

<!--en:32d76912-->
### Phương pháp dây cung

<!--en:e901e2b9-->
Trong không gian một chiều, ý tưởng hiện ra ngay lập tức: hệ số góc của dây cung nối hai giá trị gradient gần nhất cho ta ước lượng của $f''$:

<!--en:cd360d48-->
Đây là **phương pháp dây cung**, chẳng qua là bước Newton khi thay $f''(x_k)$ bằng tỷ sai phân hữu hạn của gradient. Xét hàm $f(x) = e^x - 2x$ có điểm cực tiểu tại $\log 2 \approx 0.6931$, xuất phát từ $x_0 = 0$ và $x_1 = 1$. Hệ số góc dây cung đầu tiên là $h_1 = (e - 2) - (1 - 2) = e - 1 \approx 1.718$, cho $x_2 = 1 - (e - 2)/1.718 \approx 0.582$. Từ đó trở đi sai số co nhỏ lần lượt qua $1.1 \times 10^{-1}$, $1.6 \times 10^{-2}$, $9.3 \times 10^{-4}$, $7.7 \times 10^{-6}$ rồi $3.6 \times 10^{-9}$. Mỗi sai số xấp xỉ bằng một nửa tích của hai sai số ngay trước nó (thừa số một phần hai đến từ tỷ số $f'''/(2f'')$ tại điểm cực tiểu), nên số chữ số chính xác tăng lên theo hệ số tiệm cận $1.6$ ở mỗi bước. Tốc độ này chỉ chậm hơn đôi chút so với hệ số $2$ của Newton, trong khi mỗi vòng lặp chỉ tốn duy nhất một lần tính gradient và không cần đạo hàm cấp hai. Trên hàm bậc hai một chiều $\tfrac{\lambda}{2}x^2$, hệ số góc dây cung bằng đúng $\lambda$, nên bước nhảy từ $x_1$ đáp trúng điểm cực tiểu ngay lập tức.

<!--en:41130dd9-->
Sang không gian $d$ chiều, điều kiện dây cung tương tự chỉ là một phương trình vector đơn lẻ, còn quá thiếu để xác định duy nhất một ma trận cỡ $d \times d$: một bước dịch chuyển chỉ hé lộ độ cong dọc theo đúng một phương vừa đi qua. Ta cần một nguyên tắc có cơ sở chặt chẽ để điền nốt thông tin trên các phương còn lại.

<!--en:84a54ba0-->
### BFGS

<!--en:84c00ad4-->
Một phương pháp **tựa Newton** duy trì ma trận xấp xỉ $\mathbf{M}_k$ cho nghịch đảo ma trận Hesse và cập nhật nó sau mỗi bước dựa trên độ biến thiên gradient vừa quan sát. Sau khi dịch chuyển từ $\mathbf{x}_k$ sang $\mathbf{x}_{k+1}$, ta lưu lại cặp vector dây cung

<!--en:f143abb1-->
Trên hàm bậc hai $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, hiệu hai gradient thỏa mãn $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$, nên nghịch đảo ma trận Hesse thực sự sẽ ánh xạ ngược $\mathbf{y}_k$ về $\mathbf{s}_k$. Vì vậy ta yêu cầu ma trận xấp xỉ mới $\mathbf{M}_{k+1}$ cũng phải tuân theo cùng **phương trình dây cung** đó:

<!--en:5d315373-->
Trong tất cả các ma trận đối xứng thỏa mãn :eqref:`eq_mdl-opt-secant`, thuật toán **BFGS** (đặt theo tên Broyden, Fletcher, Goldfarb và Shanno) chọn ma trận nằm gần ước lượng trước đó $\mathbf{M}_k$ nhất theo một chuẩn Frobenius có trọng số thích hợp:

<!--en:93da3cbe-->
Ngay cả khi không chứng minh chi tiết công thức ở :eqref:`eq_mdl-opt-bfgs`, ta vẫn đọc được ngay cơ chế hoạt động của nó (tạm lược bỏ chỉ số $k$ trên cặp vector cho gọn). Nhân tử bên phải $\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top$ triệt tiêu $\mathbf{y}$ về không vì $\gamma\,\mathbf{s}^\top\mathbf{y} = 1$, đồng thời giữ nguyên mọi vector trực giao với $\mathbf{s}$. Như vậy số hạng thứ nhất xóa bỏ dự đoán cũ của $\mathbf{M}_k$ dọc theo $\mathbf{y}$, còn số hạng thứ hai ghi thông tin quan sát mới vào đúng chỗ đó: $\mathbf{M}_{k+1}\mathbf{y} = \gamma\,\mathbf{s}\,(\mathbf{s}^\top\mathbf{y}) = \mathbf{s}$, thỏa mãn chính xác phương trình dây cung.

<!--en:b0eff1b1-->
Quan trọng không kém, phép cập nhật này bảo toàn tính xác định dương, giúp hướng tìm kiếm kế tiếp $-\mathbf{M}_{k+1}\nabla f(\mathbf{x}_{k+1})$ chắc chắn vẫn là hướng giảm. Thật vậy, với mọi vector khác không $\mathbf{z}$, đặt $\mathbf{w} = (\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top)\mathbf{z}$ để có $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + \gamma(\mathbf{s}^\top\mathbf{z})^2$. Khi $\mathbf{M}_k \succ 0$ và $\gamma > 0$, cả hai số hạng đều không âm và không thể đồng thời bằng không: nếu $\mathbf{w} = \mathbf{0}$ thì buộc $\mathbf{z} = \gamma(\mathbf{s}^\top\mathbf{z})\,\mathbf{y}$, kéo theo $\mathbf{s}^\top\mathbf{z} \neq 0$. Yêu cầu $\gamma > 0$ chính là **điều kiện độ cong** $\mathbf{y}_k^\top\mathbf{s}_k > 0$, có ý nghĩa hình học là độ dốc theo hướng đi đã tăng lên dọc bước nhảy. Điều kiện này tự động nghiệm đúng trên mọi hàm mục tiêu lồi ngặt; còn trên hàm tổng quát, thuật toán tìm kiếm theo tia cưỡng bức nó thông qua tiêu chuẩn kiểm tra thứ hai gọi là điều kiện Wolfe :cite:`Nocedal.Wright.2006`.

<!--en:96d48c84-->
Các cặp dây cung tái tạo độ cong thực nhanh đến mức nào? Chúng ta hãy chạy BFGS xuất phát từ $(1, 1)$ trên hàm bậc hai hai chiều $\mathrm{diag}(1, 10)$, khởi tạo $\mathbf{M}_0 = \mathbf{I}$ kèm tìm kiếm theo tia chính xác $\alpha = -\mathbf{g}^\top\mathbf{p}/(\mathbf{p}^\top\mathbf{A}\mathbf{p})$, rồi quan sát cả $\mathbf{x}$ lẫn $\mathbf{M}$ sau từng bước.

<!--en:cd58327d-->
Chỉ sau một bước, $\mathbf{M}_1 \approx \mathrm{diag}(1.009, 0.100)$ đã khớp rất sát $\mathbf{A}^{-1}$ dọc theo phương dốc mà nó vừa thăm dò. Sau bước thứ hai, $\mathbf{M}_2 = \mathbf{A}^{-1}$ chính xác tới ngưỡng làm tròn dấu phẩy động và $\mathbf{x}_2 = \mathbf{0}$. Hành vi trong không gian hai chiều này tổng quát hóa trọn vẹn lên không gian nhiều chiều: trên mọi hàm bậc hai xác định dương $d$ chiều dùng tìm kiếm theo tia chính xác, mỗi phương trình dây cung đã thỏa mãn tiếp tục được bảo toàn qua các bước cập nhật về sau, đồng thời các bước nhảy đôi một $\mathbf{A}$-liên hợp với nhau ($\mathbf{s}_i^\top\mathbf{A}\mathbf{s}_j = 0$ với mọi $i \neq j$). Sau đúng $d$ bước, $\mathbf{M}_d\mathbf{A} = \mathbf{I}$ và BFGS chạm trúng điểm cực tiểu chính xác (Bài tập :exref:`ex_mdl-gradient-based-optimization-bfgs-quadratic`).

<!--en:ffc8f0b3-->
Tuy nhiên, tính chất kết thúc sau hữu hạn bước chỉ đúng riêng cho hàm bậc hai đi kèm tìm kiếm theo tia chính xác chứ không phải bảo đảm tổng quát. Trên các hàm mục tiêu phi bậc hai, tìm kiếm theo tia chỉ gần đúng, ma trận Hesse thực sự biến đổi từ bước này sang bước khác, và gradient ngẫu nhiên làm nhiễu loạn $\mathbf{y}_k$: hiệu giữa hai gradient minibatch thường bị thống trị bởi nhiễu lấy mẫu hơn là tín hiệu độ cong thực. Hơn nữa, BFGS đầy đủ vẫn phải lưu một ma trận dày đặc cỡ $d \times d$. Thuật toán **L-BFGS** tháo gỡ gánh nặng bộ nhớ đó bằng cách chỉ giữ lại $m$ cặp dây cung gần nhất rồi tính trực tiếp tích ma trận Hesse nghịch đảo xấp xỉ (tương đương ma trận đơn vị co giãn cộng phần hiệu chỉnh có hạng tối đa $2m$) chỉ trong thời gian và bộ nhớ $O(md)$ :cite:`Liu.Nocedal.1989`. Phương pháp này hoạt động cực kỳ hiệu quả trên các bài toán tất định quy mô vừa, nhưng vẫn gặp nhiều trở ngại khi nhiễu minibatch mới liên tục làm méo hiệu số gradient.

<!--en:7422edf9-->
## Miền tin cậy

<!--en:68dacd73-->
Phương pháp Newton đi lạc tại $(0.5, 0.3)$ là bởi nó đặt trọn niềm tin vào mô hình bậc hai cục bộ trên toàn bộ không gian. Mô hình ấy được dựng từ các đạo hàm tại một điểm duy nhất nên chỉ phản ánh trung thực hàm $f$ ở lân cận gần đó. Phương pháp miền tin cậy cụ thể hóa trực tiếp giới hạn này: giữ nguyên toàn bộ thông tin độ cong – bao gồm cả những phương có độ cong âm – nhưng khóa chặt bước nhảy bên trong một miền nơi mô hình còn đáng tin.

<!--en:241c8585-->
### Bài toán con

<!--en:1764bdfd-->
Tại $(0.5, 0.3)$, mô hình bậc hai của hàm $\tfrac12 x^2 + \cos y$ có độ cong $-0.955$ dọc theo trục $y$. Vì bề mặt mô hình chúc xuống không bị chặn dưới, việc đi tìm cực tiểu không ràng buộc của nó hoàn toàn vô nghĩa. Thay vào đó, **phương pháp miền tin cậy** cực tiểu hóa mô hình bậc hai bên trong một hình cầu bán kính $\Delta_k$ đại diện cho phạm vi mà ta tin tưởng xấp xỉ còn hiệu lực:

<!--en:304c8522-->
Ở đây $\mathbf{B}_k$ là ma trận Hesse chính xác hoặc một xấp xỉ đối xứng của nó. Giới hạn $\mathbf{p}$ trong hình cầu đóng bảo đảm bài toán luôn có điểm cực tiểu ngay cả khi $\mathbf{B}_k$ có trị riêng âm, bởi mọi hàm liên tục đều đạt cực tiểu trên tập compact. Tuyệt vời hơn nữa, nghiệm chính xác của bài toán tối ưu có ràng buộc này có một đặc trưng đại số rất sáng sủa.

<!--en:30837a6e-->
**Mệnh đề (nghiệm của bài toán con).** *Một bước nhảy $\mathbf{p}$ thỏa mãn $\|\mathbf{p}\| \le \Delta$ giải bài toán ở :eqref:`eq_mdl-opt-trust-region` khi và chỉ khi tồn tại số thực $\tau \ge 0$ sao cho*

<!--en:ec7fd0da-->
Kết quả này là Định lý 4.1 của :citet:`Nocedal.Wright.2006`; Bài tập :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` chứng minh chiều điều kiện đủ của hệ trên. Nhìn theo hình học, miền tin cậy cộng thêm một lượng dịch chuyển đồng đều $\tau$ vào mọi trị riêng của $\mathbf{B}$, vừa đủ để biến dạng bậc hai sau khi dịch chuyển thành hàm lồi. Có hai trường hợp xảy ra. Khi $\mathbf{B}$ xác định dương và bản thân bước Newton không ràng buộc đã nằm lọt bên trong hình cầu, ta có $\tau = 0$ và thực hiện nguyên bước Newton. Ngược lại, nghiệm bắt buộc nằm trên mặt cầu biên $\|\mathbf{p}\| = \Delta$, và $\tau$ là nghiệm duy nhất của phương trình vô hướng $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ trên miền $\tau > -\lambda_{\min}(\mathbf{B})$ nơi vế trái là hàm giảm nghiêm ngặt khi $\tau$ tăng.

<!--en:004edda7-->
Phương trình vô hướng này chỉ mất nghiệm trong *trường hợp suy biến khó* khi $\mathbf{g}$ tình cờ trực giao với toàn bộ không gian con riêng ứng với trị riêng nhỏ nhất của $\mathbf{B}$ (được khảo sát ở câu d của Bài tập :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle`). Như ta sẽ gặp lại trong :numref:`sec_mdl-constrained-optimization-duality`, độ dịch $\tau$ thực chất chính là nhân tử Lagrange gắn với ràng buộc $\tfrac12\|\mathbf{p}\|^2 \le \tfrac12\Delta^2$.

<!--en:4b290ee5-->
Qua từng vòng lặp, bán kính $\Delta_k$ tự động co giãn tùy theo mức độ chính xác mà mô hình bậc hai dự báo mức giảm thực tế của $f$. Sau khi giải bài toán ở :eqref:`eq_mdl-opt-trust-region`, ta lập tỷ số giữa mức giảm thực tế và mức giảm dự báo:

<!--en:eada3770-->
Tỷ số nằm sát $1$ cho biết mô hình bậc hai khớp rất tốt với hàm mục tiêu. Trong đoạn mã lập trình dưới đây, ta chấp nhận bước nhảy bất cứ khi nào $r_k > 0.1$. Độc lập với quyết định đó, ta thu nhỏ bán kính về $\Delta \leftarrow \Delta/4$ khi $r_k < \tfrac14$, và nhân đôi bán kính khi $r_k > \tfrac34$ đồng thời bước nhảy chạm biên $\|\mathbf{p}_k\| = \Delta_k$.

<!--en:0cb55930-->
### Bước miền tin cậy tại điểm yên ngựa

<!--en:e8888092-->
Chúng ta hãy giải tay một bước miền tin cậy tại $(0.5, 0.3)$ với bán kính $\Delta = 0.5$. Tại điểm này $\mathbf{g} = (0.5, -0.296)$ và $\mathbf{B} = \mathrm{diag}(1, -0.955)$. Để $\mathbf{B} + \tau\mathbf{I}$ nửa xác định dương, điều kiện bắt buộc là $\tau \ge 0.955$, nên không thể có $\tau = 0$ và bước nhảy chắc chắn phải nằm trên mặt biên hình cầu. Hệ phương trình tối ưu cho $(1 + \tau)p_1 = -0.5$ và $(\tau - 0.955)p_2 = 0.296$ kèm ràng buộc $p_1^2 + p_2^2 = 0.25$, giải ra được $\tau \approx 1.60$ và $\mathbf{p} \approx (-0.19, 0.46)$. Dịch chuyển tới $(0.31, 0.76)$ giúp hạ $f$ từ $1.080$ xuống $0.771$. Do mô hình dự báo mức giảm $0.316$ còn mức giảm thực tế đạt $0.309$, tỷ số khớp là $r = 0.98$, nên bước nhảy được chấp nhận và bán kính được nhân đôi. Điểm mấu chốt nằm ở chỗ bước miền tin cậy đi *ra xa* khỏi điểm yên ngựa dọc theo phương có độ cong âm nơi mô hình dốc xuống, trái ngược hoàn toàn với bước Newton không ràng buộc $(-0.5, -0.31)$ vốn lao thẳng vào yên ngựa.

<!--en:c3ed8ad5-->
Để quan sát hành trình tiếp theo qua nhiều vòng lặp, trước tiên ta lập trình hàm `tr_step(g, B, Delta)` trả về bước Newton không ràng buộc khi $\mathbf{B} \succ \mathbf{0}$ và $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$, còn trong các trường hợp khác dùng phương pháp chia đôi tìm $\tau$ cho tới khi $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$:

<!--en:d307f7bd-->
Xuất phát từ $\mathbf{x} = (0.5, 0.3)$ với $\Delta = 0.5$, bây giờ ta chạy sáu vòng lặp miền tin cậy trên $f_s$, in ra tọa độ lặp, giá trị hàm mục tiêu, độ dài bước $\|\mathbf{p}\|$, độ dịch $\tau$, tỷ số khớp $r$ và bán kính $\Delta$ ở từng bước:

<!--en:11ee997e-->
Hàng đầu tiên trùng khít với phép tính tay vừa rồi. Bán kính nhân đôi từ $0.5$ lên $1$ rồi lên $2$, trong khi bước thứ ba (với tỷ số $0.41$) được chấp nhận mà giữ nguyên bán kính. Tới điểm lặp thứ ba là $(0.18, 1.75)$, thuật toán đã tiến vào lòng chảo nơi ma trận Hesse xác định dương. Kể từ vòng lặp kế tiếp trở đi, bước Newton không ràng buộc nằm gọn bên trong hình cầu miền tin cậy với $\tau = 0$, nên thuật toán chuyển mượt mà thành phương pháp Newton thuần túy và hội tụ bậc hai về cực tiểu $(0, \pi)$ có $f = -1$. Vỏn vẹn sáu vòng lặp là hoàn tất; :numref:`fig_mdl-opt-trust-region-saddle` đặt đối sánh hai quỹ đạo cạnh nhau.

<!--en:e65c793e-->
![Phương pháp Newton và phương pháp miền tin cậy xuất phát từ $(0.5,0.3)$ trên hàm $\tfrac12 x^2 + \cos y$, nơi ma trận Hesse bằng $\mathrm{diag}(1,-0.96)$. (a) Mô hình bậc hai cục bộ có hình mặt yên ngựa: bước Newton nhảy tới điểm dừng của mô hình, trong khi cực tiểu hóa mô hình trên hình cầu bán kính $\Delta = 0.5$ đi xuôi theo phương độ cong âm để rời xa yên ngựa. (b) Phương pháp Newton hội tụ bậc hai vào điểm yên ngựa $(0,0)$ có $f = 1$, trong khi phương pháp miền tin cậy (hiển thị kèm hình cầu bán kính ban đầu) về tới điểm cực tiểu $(0,\pi)$ có $f = -1$ sau sáu bước khi bán kính nới rộng qua $0.5, 1, 2$.](../img/mdl-opt-trust-region-saddle.svg)

<!--en:03fa4ae5-->
Giải chính xác bài toán con miền tin cậy đòi hỏi phân tích nhân tử ma trận $\mathbf{B}_k + \tau\mathbf{I}$ ứng với mỗi giá trị thử của $\tau$. Thay vào đó, các bản lập trình quy mô lớn giải xấp xỉ bài toán con thông qua các phép tính tích Hesse–vector vốn chỉ tốn chi phí ngang ngửa một lần tính gradient (:numref:`sec_mdl-matrix-calculus-autodiff`). Tuy nhiên ngay cả khi có cải tiến tốc độ ấy, cả BFGS lẫn phương pháp miền tin cậy đều không thay thế được hạ gradient ngẫu nhiên trên các hàm mục tiêu học sâu vừa khổng lồ vừa nhiều nhiễu.

<!--en:9d50f73c-->
Điểm yên ngựa của hàm $\tfrac12 x^2 + \cos y$ tới nay đã đánh bẫy hai bộ tối ưu: hạ gradient bị kẹt đứng trên đó nếu xuất phát trên đường thẳng $y = 0$, còn phương pháp Newton thì lao thẳng vào đó ngay từ một điểm khởi tạo tổng quát. Phương pháp miền tin cậy thoát ra được, nhưng phải nhờ liên tục kiểm định từng mô hình cục bộ với hàm mục tiêu thực. Thế nhưng tồn tại cả một lớp hàm rộng lớn mà trên đó không cần bất kỳ biện pháp đề phòng nào kể trên: những hàm không có điểm yên ngựa, không có lòng chảo giả, và mọi điểm dừng đều chắc chắn là cực tiểu toàn cục. Nhận diện lớp hàm đó chính là chủ đề của :numref:`sec_mdl-convexity`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:0300390b-->
Phương pháp Newton cực tiểu hóa một mô hình bậc hai cục bộ của $f$ tại mỗi điểm lặp. Phương pháp giải chính xác mọi hàm bậc hai xác định dương chỉ trong một bước bất kể số điều kiện, và ở lân cận điểm cực tiểu có ma trận Hesse xác định dương và liên tục Lipschitz thì nó bình phương sai số sau mỗi vòng lặp. Tốc độ đó đi kèm hai rào cản lớn: mỗi bước đòi hỏi bộ nhớ $O(d^2)$ cùng $O(d^3)$ phép toán – vượt xa khả năng chi trả của mạng nơ-ron – đồng thời bước nhảy không ràng buộc bị hút về điểm yên ngựa mạnh không kém gì về điểm cực tiểu. BFGS tránh tính đạo hàm cấp hai tường minh bằng cách tái tạo nghịch đảo ma trận Hesse từ hiệu các bước nhảy và gradient trong quá khứ, khôi phục trọn vẹn ma trận này sau đúng $d$ bước trên hàm bậc hai $d$ chiều. Các phương pháp miền tin cậy giúp mọi mô hình bậc hai trở nên an toàn khi sử dụng bằng cách giam mỗi bước nhảy trong một hình cầu, đối chiếu mức giảm dự báo với mức giảm thực tế của $f$ để mở rộng hoặc co nhỏ hình cầu tương ứng.

<!--en:2294243a-->
## Bài tập

<!--en:0cf47e1b-->
1. **Tái tham số hóa và tiền điều kiện.** Cho ma trận khả nghịch $\mathbf{T}$ và đặt $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$ sao cho $\mathbf{x} = \mathbf{T}\mathbf{y}$ là một phép đổi tọa độ.
    1. Hãy biểu diễn $\nabla h$ và $\nabla^2 h$ qua các đạo hàm của $f$. Hãy chứng minh dãy điểm lặp Newton ở :eqref:`eq_mdl-opt-newton-step` áp dụng trên $h$ xuất phát từ $\mathbf{y}_0 = \mathbf{T}^{-1}\mathbf{x}_0$ thỏa mãn $\mathbf{y}_k = \mathbf{T}^{-1}\mathbf{x}_k$, trong đó $\mathbf{x}_k$ là dãy điểm lặp Newton trên $f$.
    1. Hãy chạy hạ gradient với bước $\eta$ trên hàm $h$ rồi ánh xạ từng điểm lặp trở lại qua $\mathbf{x}_k = \mathbf{T}\mathbf{y}_k$. Hãy chứng minh dãy điểm sau ánh xạ tuân theo quy tắc $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{P}^{-1} \nabla f(\mathbf{x}_k)$ với một ma trận xác định dương $\mathbf{P}$, và tìm biểu thức của $\mathbf{P}$. Theo Bài tập :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b, hướng này là hướng dốc xuống nhanh nhất dưới chuẩn $\|\cdot\|_{\mathbf{P}}$. Biểu thức của $\|\mathbf{x}\|_{\mathbf{P}}$ viết trong tọa độ $\mathbf{y}$ là gì?
    1. Với $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top \mathbf{A}\,\mathbf{x}$ và $\mathbf{A} = \mathrm{diag}(1, 1000)$ – hàm bậc hai có $\kappa = 1000$ trong tiểu mục Newton – hãy tìm ma trận đường chéo $\mathbf{T}$ sao cho hạ gradient trên $h$ với $\eta = 1$ chạm tới điểm cực tiểu chỉ sau một bước. Đối với ma trận xác định dương tổng quát $\mathbf{A}$, việc xây dựng một ma trận $\mathbf{T}$ như vậy đòi hỏi phép tính gì?
   :exlabel:`ex_mdl-gradient-based-optimization-newton-show-that-any`

<!--en:69a8e86d-->
1. [code] **BFGS trên hàm bậc hai.** ● Xét $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} - \mathbf{b}^\top\mathbf{x}$ với $\mathbf{A}$ xác định dương, và chạy BFGS ở :eqref:`eq_mdl-opt-bfgs` kèm tìm kiếm theo tia chính xác khởi đầu từ $\mathbf{M}_0 = \mathbf{I}$.
    1. Hãy chứng minh tìm kiếm theo tia chính xác dọc theo $\mathbf{p}_k$ đảm bảo $\nabla f(\mathbf{x}_{k+1})^\top\mathbf{p}_k = 0$, và $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$.
    1. Hãy chứng minh tính chất di truyền: nếu $\mathbf{M}_k\mathbf{y}_j = \mathbf{s}_j$ với mọi $j < k$ và các bước dịch chuyển $\mathbf{s}_0, \ldots, \mathbf{s}_{k-1}$, $\mathbf{s}_k$ đôi một $\mathbf{A}$-liên hợp, thì $\mathbf{M}_{k+1}\mathbf{y}_j = \mathbf{s}_j$ với mọi $j \le k$. (Gợi ý: $\mathbf{s}_j^\top\mathbf{y}_k = \mathbf{s}_j^\top\mathbf{A}\mathbf{s}_k = 0$ khi $j < k$.) Từ đó hãy kết luận rằng sau $d$ bước độc lập tuyến tính ta có $\mathbf{M}_d\mathbf{A} = \mathbf{I}$.
    1. Hãy chạy vòng lặp BFGS trong bài ở không gian $d = 6$ chiều trên một hàm bậc hai quay ngẫu nhiên có các trị riêng trải từ $1$ đến $1000$. Hãy in $\max_{j \le k}\|\mathbf{M}_{k+1}\mathbf{y}_j - \mathbf{s}_j\|$ sau mỗi bước để xác nhận sai lệch luôn ở mức làm tròn dấu phẩy động và $\mathbf{M}_6 = \mathbf{A}^{-1}$. Với cùng ngân sách sáu lần tính gradient đó, hạ gradient dùng bước cố định tối ưu còn cách điểm cực tiểu bao xa?
    1. Quy tắc cập nhật đối xứng hạng một $\mathbf{M}_{k+1} = \mathbf{M}_k + \frac{(\mathbf{s} - \mathbf{M}_k\mathbf{y})(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top}{(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top\mathbf{y}}$ cũng thỏa mãn phương trình dây cung. Hãy đưa ra một phản ví dụ cỡ $2 \times 2$ cho thấy ma trận cập nhật không nhất thiết giữ được tính xác định dương ngay cả khi $\mathbf{y}^\top\mathbf{s} > 0$, và chỉ ra điều kiện nào trong hai kiểm tra nêu trong bài bị vi phạm.
   :exlabel:`ex_mdl-gradient-based-optimization-bfgs-quadratic`

<!--en:d83e27a0-->
1. [code] **Miền tin cậy tại điểm yên ngựa.** ● Xét mô hình bậc hai $m(\mathbf{p}) = \mathbf{g}^\top\mathbf{p} + \tfrac12\mathbf{p}^\top\mathbf{B}\mathbf{p}$ với $\mathbf{B} = \mathrm{diag}(1, -1)$ và $\mathbf{g} = (\tfrac12, -\tfrac{3}{10})$.
    1. Hãy chứng minh $m$ không bị chặn dưới trên $\mathbb{R}^2$ và điểm Newton $-\mathbf{B}^{-1}\mathbf{g} = (-\tfrac12, -\tfrac{3}{10})$ là điểm yên ngựa chứ không phải điểm cực tiểu của $m$.
    1. Hãy chứng minh các điều kiện trong mệnh đề bài toán con là điều kiện đủ: nếu $(\mathbf{B} + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}$ với $\tau \ge 0$, $\mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0}$ và $\tau(\Delta - \|\mathbf{p}\|) = 0$, thì mọi vector thỏa mãn $\|\mathbf{q}\| \le \Delta$ đều có $m(\mathbf{q}) \ge m(\mathbf{p}) + \tfrac{\tau}{2}(\|\mathbf{p}\|^2 - \|\mathbf{q}\|^2) \ge m(\mathbf{p})$. (Gợi ý: khai triển $m(\mathbf{q}) - m(\mathbf{p})$ quanh $\mathbf{p}$ và thay $\mathbf{g} = -(\mathbf{B} + \tau\mathbf{I})\mathbf{p}$.)
    1. Với $\Delta = \tfrac12$, hãy tìm $\tau \ge 1$ bằng phương pháp chia đôi trên phương trình $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ (đáp số là $\tau \approx 1.65$, $\mathbf{p} \approx (-0.19, 0.46)$), và kiểm tra rằng bước nhảy này làm tăng tọa độ mang độ cong âm trong khi bước Newton lại làm giảm nó.
    1. Hãy thay $\mathbf{g}$ bằng $(\tfrac12, 0)$. Hãy chứng minh $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \tfrac12/(1 + \tau) \le \tfrac14$ với mọi $\tau > 1$, khiến phương trình biên vô nghiệm trên miền $\tau > 1$. Hãy tìm trực tiếp các điểm cực tiểu trên hình cầu (chúng ứng với $\tau = 1$ và $p_2 = \pm\sqrt{\Delta^2 - p_1^2}$), đồng thời giải thích gọn trong một câu cách hình cầu xử lý một phương có độ cong âm mà gradient không nhìn thấy.
   :exlabel:`ex_mdl-gradient-based-optimization-trust-region-saddle`

<!--en:72a34797-->
[Thảo luận](https://d2l.discourse.group/t/36879)

<!--en:171a968a-->
Phương pháp độ cong: Newton, tựa Newton và miền tin cậy<br>**bước Newton · tính bất biến affine · hội tụ bậc hai · BFGS · bài toán con miền tin cậy**

<!--en:3cdc8bb0-->
::: {.slide title="Chịu đựng độ cong so với mô hình hóa độ cong"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:2d402d5c-->
Trên $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ từ $(1, 1)$, việc mô hình hóa độ cong làm thay đổi hẳn số vòng lặp:

<!--en:46a3c113-->
- **Hạ gradient ($6{,}908$ bước):** Chỉ dùng một trần vô hướng duy nhất $L = 1000$, nên trục dốc kìm hãm $\eta < 2/L$ làm trục thoải lê bước chậm chạp.

<!--en:0db2f273-->
- **Động lượng quả cầu nặng ($315$ bước):** Khai thác $\mu = 1, L = 1000$ để cân bằng tốc độ tắt dần của các mode về cỡ $\sqrt{\kappa}$.

<!--en:ead6e19d-->
- **Phương pháp Newton ($1$ bước):** Dùng toàn bộ ma trận Hesse $\nabla^2 f = \mathrm{diag}(1, 1000)$ để co giãn từng tọa độ theo đúng độ cong chính xác của nó.

<!--en:b06b5fe4-->
::: {.slide title="Mô hình Taylor bậc hai và bước Newton"}

<!--en:e5b15e13-->
[Phương pháp Newton]{.kicker}

<!--en:073b4e08-->
**Phương pháp Newton** cực tiểu hóa xấp xỉ Taylor bậc hai cục bộ $m_k(\mathbf{p})$ quanh $\mathbf{x}_k$:

<!--en:8e8c69f3-->
- **Đáy chảo duy nhất:** Khi $\nabla^2 f(\mathbf{x}_k) \succ \mathbf{0}$, giải $\nabla m_k(\mathbf{p}) = \mathbf{0}$ cho ta $\mathbf{x}_{k+1} = \mathbf{x}_k - (\nabla^2 f(\mathbf{x}_k))^{-1}\nabla f(\mathbf{x}_k)$.

<!--en:166bbdf5-->
- **Bước đơn vị tự nhiên:** Nghịch đảo ma trận Hesse tự động ấn định cả phương lẫn thứ nguyên vật lý của bước nhảy ($\eta = 1$).

<!--en:e55b00e6-->
::: {.slide title="Hạ dốc nhanh nhất có tiền điều kiện và hình học"}

<!--en:e5b15e13-2-->
[Phương pháp Newton]{.kicker}

<!--en:0e7a74c4-->
Với mọi ma trận tiền điều kiện đối xứng xác định dương $\mathbf{P} \succ \mathbf{0}$, bước nhảy $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ là hướng dốc xuống nhanh nhất dưới chuẩn Mahalanobis $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\mathbf{d}}$:

<!--en:40cefbac-->
- **Thống nhất các họ thuật toán tối ưu:** $\mathbf{P} = \mathbf{I}$ thu lại GD; $\mathbf{P}$ đường chéo cho AdaGrad và Adam; $\mathbf{P} = \nabla^2 f(\mathbf{x}_k)$ cho phương pháp Newton.

<!--en:a8ecd584-->
::: {.slide title="Tính bất biến affine triệt tiêu số điều kiện"}

<!--en:e5b15e13-3-->
[Phương pháp Newton]{.kicker}

<!--en:40d8837e-->
Dưới mọi phép đổi tọa độ khả nghịch $\mathbf{x} = \mathbf{T}\mathbf{y}$ với $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$, gradient và ma trận Hesse biến đổi theo quy luật $\nabla h = \mathbf{T}^\top \nabla f$ và $\nabla^2 h = \mathbf{T}^\top \nabla^2 f\,\mathbf{T}$, do đó:

<!--en:92314ebd-->
- **Hoàn toàn bất biến với $\kappa$:** Vì $\mathbf{T} = \mathbf{A}^{-1/2}$ biến mọi thung lũng bậc hai kéo dài $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ thành mặt cầu đẳng hướng ($\kappa = 1$), quỹ đạo của Newton hoàn toàn không bị ảnh hưởng bởi số điều kiện.

<!--en:0fe5252c-->
::: {.slide title="Hội tụ bậc hai cục bộ: phân tách sai số"}

<!--en:92320639-->
[Chứng minh hội tụ]{.kicker}

<!--en:ff9d50c3-->
Ở lân cận điểm cực tiểu phi bậc hai $\mathbf{x}^\star$ nơi $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, sai số $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ co nhỏ nhanh tới mức nào?

<!--en:7b2701b3-->
- **Bước 1: biểu diễn sai số mới qua ma trận Hesse tại $\mathbf{x}_k$:** Trừ $\mathbf{x}^\star$ khỏi quy tắc cập nhật Newton và đặt nhân tử chung $(\nabla^2 f_k)^{-1}$:
  $$\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\Big[\nabla^2 f_k\,\mathbf{e}_k - \big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\Big]$$

<!--en:ea1e47b4-->
- **Bước 2: áp dụng định lý cơ bản của giải tích:** Viết hiệu hai gradient dưới dạng tích phân của ma trận Hesse dọc theo đoạn thẳng $\mathbf{x}^\star + t\mathbf{e}_k$:
  $$\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$$

<!--en:0d5d7ed3-->
- **Bước 3: gộp chung vào dưới dấu tích phân:** Phần dư trong ngoặc vuông bằng $\int_0^1 \big[\nabla^2 f(\mathbf{x}_k) - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$.

<!--en:dd09816c-->
::: {.slide title="Hội tụ bậc hai cục bộ: nhân đôi số chữ số chính xác"}

<!--en:92320639-2-->
[Chứng minh hội tụ]{.kicker}

<!--en:8b88cef0-->
Khi $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ và $\nabla^2 f$ liên tục $L_2$-Lipschitz quanh $\mathbf{x}^\star$, phần dư tích phân bị chặn tối đa bởi $\tfrac{L_2}{2}\|\mathbf{e}_k\|^2$:

<!--en:d82b1cf1-->
- **Nhân đôi số chữ số chính xác:** Một khi sai số đổi thang $\frac{L_2}{2\mu}\|\mathbf{e}_k\| < 10^{-1}$, mỗi bước Newton bình phương sai số ($10^{-1} \to 10^{-2} \to 10^{-4} \to 10^{-8} \to 10^{-16}$).

<!--en:6597604e-->
- **Newton có giảm chấn:** Khi còn xa $\mathbf{x}^\star$, tìm kiếm quay lui Armijo dọc theo $\mathbf{p}_k$ bảo đảm hàm giảm và tự động chấp nhận bước đầy đủ $\alpha_k = 1$ khi vào gần $\mathbf{x}^\star$.

<!--en:d6437345-->
::: {.slide title="Phương pháp Newton trên thung lũng bậc hai và mất mát logistic"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:0451e1a4-->
Ta thử nghiệm phương pháp Newton trên hàm bậc hai có $\kappa = 1000$ là $\mathrm{diag}(1, 1000)$ và trên hồi quy logistic có điều chuẩn $\ell_2$ ($n = 200$ mẫu, $d = 5$ trọng số, $\nu = 0.1$):

<!--en:09fd8e35-->
- Trên thung lũng $\kappa = 1000$, chỉ $1$ bước Newton đã thay thế $6{,}908$ bước hạ gradient.

<!--en:df6d91a3-->
- Trên hàm mất mát logistic phi bậc hai, $\|\nabla f\|$ bình phương sau mỗi bước ($10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-3}$ $\to$ $10^{-6}$ $\to$ $10^{-11}$ $\to$ $10^{-17}$), đạt độ chính xác tương đương $4{,}000$ bước hạ gradient chỉ sau $6$ lần giải hệ tuyến tính.

<!--en:9313d397-->
::: {.slide title="Vì sao Newton chính xác thất bại ở quy mô học sâu"}

<!--en:bd602953-->
[Chi phí tính toán]{.kicker}

<!--en:fe17f1b1-->
- **Bộ nhớ bậc hai và tính toán bậc ba:** Lưu trữ $\nabla^2 f(\mathbf{x}_k)$ tốn bộ nhớ $O(d^2)$ và giải hệ $(\nabla^2 f_k)\mathbf{p}_k = -\mathbf{g}_k$ tốn $O(d^3)$ FLOP mỗi bước.

<!--en:99761b6d-->
- **Bức tường quy mô:** Còn xoay xở được với tầng tuyến tính $d = 10^4$ ($400\text{ MB}$), nhưng mạng ConvNet/ViT cỡ $d = 10^8$ đòi hỏi tới $40\text{ PB}$ và mô hình LLM cỡ $d = 10^{11}$ cần $10^{33}\text{ FLOPs}$.

<!--en:f41441c1-->
- **Hướng khắc phục:** Các phép cập nhật tựa Newton tiết kiệm bộ nhớ (L-BFGS) cùng các bộ tiền điều kiện đường chéo hoặc tích Kronecker.

<!--en:4c7e7f6a-->
::: {.slide title="Lực hút vào điểm yên ngựa trên bề mặt không lồi"}

<!--en:4585c242-->
[Cạm bẫy không lồi]{.kicker}

<!--en:c1828f25-->
Vì Newton nhảy thẳng tới nghiệm của $\nabla m_k(\mathbf{p}) = \mathbf{0}$, nó bị hút về các điểm yên ngựa và cực đại bất cứ khi nào $\nabla^2 f$ có trị riêng âm:

<!--en:9852ee79-->
- **Bước nhảy ngược chiều:** Trên $f(x,y) = \tfrac12 x^2 + \cos y$ tại $(0.5, 0.3)$, phép chia $-\sin y$ cho $f_{yy} = -\cos y < 0$ làm lật dấu cập nhật và kéo ngược Newton leo dốc vào điểm yên ngựa $(0, 0)$.

<!--en:89279411-->
::: {.slide title="Newton so với hạ gradient ở gần điểm yên ngựa"}

<!--en:4585c242-2-->
[Cạm bẫy không lồi]{.kicker}

<!--en:561ee039-->
Khởi hành cả hai phương pháp từ $(0.5, 0.3)$ trên $f(x, y) = \tfrac12 x^2 + \cos y$ cho thấy một mô hình cục bộ giàu thông tin hơn vẫn có thể hội tụ về điểm dừng tệ hơn:

<!--en:a6534960-->
Phương pháp Newton bị hút chặt vào điểm yên ngựa $(0, 0)$ với $f = 1$ chỉ sau ba bước, trong khi hạ gradient ($\eta = 1$) đi xuôi theo âm gradient xuống tới cực tiểu toàn cục $(0, \pi)$ với $f = -1$.

<!--en:96f4d0c5-->
::: {.slide title="Suy ra độ cong từ gradient: quy tắc dây cung"}

<!--en:0666593d-->
[Phương pháp tựa Newton]{.kicker}

<!--en:8d95ab26-->
Trong không gian 1D, **phương pháp dây cung** ước lượng $f''(x_k)$ từ hai gradient gần nhất:

<!--en:5edd0033-->
- **Hội tụ siêu tuyến tính:** Sai số tuân theo $e_{k+1} \approx C e_k e_{k-1}$, nhân số chữ số chính xác lên theo tỷ lệ vàng $\approx 1.618$ ở mỗi bước mà chỉ dùng đạo hàm bậc nhất.

<!--en:cc0e7763-->
::: {.slide title="Phương trình dây cung đa biến và BFGS"}

<!--en:0666593d-2-->
[Phương pháp tựa Newton]{.kicker}

<!--en:bd38ed44-->
Trong không gian $d$ chiều, **phương pháp tựa Newton** duy trì một ma trận đối xứng xác định dương $\mathbf{M}_k \approx (\nabla^2 f(\mathbf{x}_k))^{-1}$ và cập nhật nó từ bước dịch chuyển cùng hiệu số gradient vừa quan sát:

<!--en:d1377c59-->
- **Phương trình dây cung:** Trên hàm bậc hai $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, ta có $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$, nên ta yêu cầu $\mathbf{M}_{k+1}$ ánh xạ ngược $\mathbf{y}_k$ về $\mathbf{s}_k$:
  $$\mathbf{M}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k$$

<!--en:b4415e0d-->
- **Quy tắc cập nhật BFGS:** Vì $d$ phương trình không đủ xác định duy nhất một ma trận đối xứng cỡ $d \times d$, **BFGS** chọn ma trận đối xứng nằm gần $\mathbf{M}_k$ nhất (theo chuẩn Frobenius có trọng số) thỏa mãn $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$:
  $$\mathbf{M}_{k+1} = \big(\mathbf{I} - \gamma_k\mathbf{s}_k\mathbf{y}_k^\top\big)\,\mathbf{M}_k\,\big(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top\big) + \gamma_k\mathbf{s}_k\mathbf{s}_k^\top, \qquad \gamma_k = \frac{1}{\mathbf{y}_k^\top \mathbf{s}_k}$$

<!--en:03b83d92-->
::: {.slide title="Cách BFGS bảo toàn tính xác định dương"}

<!--en:0666593d-3-->
[Phương pháp tựa Newton]{.kicker}

<!--en:d7345a7e-->
Đặt $\mathbf{w} = (\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)\mathbf{z}$ với $\gamma_k = 1/(\mathbf{y}_k^\top\mathbf{s}_k)$, dạng toàn phương của BFGS có biểu thức:

<!--en:cd00b45e-->
- **Xóa cũ ghi mới:** Thừa số $(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)$ xóa thông tin dọc theo $\mathbf{y}_k$, còn $+\gamma_k\mathbf{s}_k\mathbf{s}_k^\top$ ghi đè quan hệ mới $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$.

<!--en:b9af28c9-->
- **Điều kiện độ cong:** Bất cứ khi nào $\mathbf{M}_k \succ \mathbf{0}$ và $\mathbf{y}_k^\top\mathbf{s}_k > 0$ (nhờ tìm kiếm theo tia Wolfe bảo đảm), tính xác định dương $\mathbf{M}_{k+1} \succ \mathbf{0}$ luôn được giữ vững.

<!--en:fd7c2ef7-->
::: {.slide title="BFGS khôi phục chính xác ma trận Hesse nghịch đảo sau d bước"}

<!--en:0666593d-4-->
[Phương pháp tựa Newton]{.kicker}

<!--en:cc93c9a1-->
Trên $\mathbf{A} = \mathrm{diag}(1, 10)$ từ $(1, 1)$ với $\mathbf{M}_0 = \mathbf{I}$ và tìm kiếm theo tia chính xác, BFGS thăm dò phương dốc ở bước 1 và khôi phục chính xác $\mathbf{A}^{-1} = \mathrm{diag}(1, 0.1)$ ngay ở bước $d = 2$:

<!--en:85c20af9-->
- **L-BFGS khi $d$ lớn:** Lưu ma trận dày đặc cỡ $d \times d$ là $\mathbf{M}_k$ vẫn tốn bộ nhớ $O(d^2)$. **L-BFGS** chỉ lưu $m$ cặp gần nhất $\{(\mathbf{s}_j, \mathbf{y}_j)\}$ và tính tích $\mathbf{M}_k\mathbf{g}_k$ trong thời gian cùng bộ nhớ $O(md)$ – lý tưởng cho bài toán tất định nhưng nhạy cảm với nhiễu minibatch trong $\mathbf{y}_k$.

<!--en:7ec0f921-->
::: {.slide title="Phương pháp miền tin cậy: chặn bán kính mô hình"}

<!--en:7e615035-->
[Miền tin cậy]{.kicker}

<!--en:780aac47-->
Phương pháp Newton lao vào điểm yên ngựa của $\tfrac12 x^2 + \cos y$ vì nó tin tưởng xấp xỉ Taylor cục bộ trên toàn bộ $\mathbb{R}^d$. **Phương pháp miền tin cậy** giữ nguyên mô hình bậc hai đầy đủ – kể cả các phương có độ cong âm – nhưng giới hạn bước nhảy $\mathbf{p}$ trong hình cầu bán kính $\Delta_k$:

<!--en:64d48c32-->
- **Luôn đặt chỉnh:** Vì hình cầu đóng $\{\mathbf{p} : \|\mathbf{p}\| \le \Delta_k\}$ compact và $m_k$ liên tục nên điểm cực tiểu toàn cục của bài toán con luôn tồn tại, ngay cả khi $\mathbf{B}_k = \nabla^2 f(\mathbf{x}_k)$ không xác định dấu hoặc xác định âm.

<!--en:7321c6b9-->
- **Thoát khỏi điểm yên ngựa:** Dọc theo mọi vector riêng ứng với trị riêng âm của $\mathbf{B}_k$, mô hình bậc hai chúc xuống dưới, nên cực tiểu hóa $m_k$ trong hình cầu tự động đẩy $\mathbf{p}$ ra tận mặt biên $\|\mathbf{p}\| = \Delta_k$ để rời xa yên ngựa.

<!--en:1c175282-->
::: {.slide title="Điều kiện tối ưu trên hình cầu miền tin cậy"}

<!--en:7e615035-2-->
[Miền tin cậy]{.kicker}

<!--en:f761d83d-->
Một vector thỏa mãn $\|\mathbf{p}\| \le \Delta$ đạt cực tiểu toàn cục của $m_k(\mathbf{p})$ bên trong hình cầu khi và chỉ khi tồn tại $\tau \ge 0$ thỏa mãn:

<!--en:e254b72c-->
- **Nghiệm trong ($\tau = 0$):** Khi $\mathbf{B} \succ \mathbf{0}$ và $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$, thực hiện nguyên bước Newton thuần túy.

<!--en:88b4d0f1-->
- **Nghiệm biên ($\tau > -\lambda_{\min}(\mathbf{B})$):** Dịch đồng loạt các trị riêng lên cho tới khi $\mathbf{B} + \tau\mathbf{I} \succ \mathbf{0}$ và $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$, giúp đảo chiều các phương độ cong âm để thoát khỏi yên ngựa.

<!--en:2b44a7b4-->
::: {.slide title="Thoát khỏi điểm yên ngựa bằng bước miền tin cậy"}

<!--en:7e615035-3-->
[Miền tin cậy]{.kicker}

<!--en:8d156676-->
Hãy giải tay bài toán con miền tin cậy tại $\mathbf{x}_0 = (0.5, 0.3)$ trên hàm $f(x,y) = \tfrac12 x^2 + \cos y$ với bán kính $\Delta = 0.5$:

<!--en:d5e5b3dc-->
- **Các đạo hàm cục bộ:** $\mathbf{g} = (0.5, -0.296)$ và $\mathbf{B} = \mathrm{diag}(1, -0.955)$.

<!--en:f8fa9537-->
- **Ngưỡng xác định dương:** Yêu cầu $\mathbf{B} + \tau\mathbf{I} = \mathrm{diag}(1 + \tau,\, \tau - 0.955) \succeq \mathbf{0}$ buộc $\tau \ge 0.955 > 0$, nên bước nhảy phải nằm trên mặt biên $\|\mathbf{p}\| = 0.5$.

<!--en:80912560-->
- **Hệ phương trình trên biên:** Giải $(1 + \tau)p_1 = -0.5$ và $(\tau - 0.955)p_2 = 0.296$ kèm điều kiện $p_1^2 + p_2^2 = 0.25$:
  $$\tau \approx 1.60, \qquad \mathbf{p} \approx (-0.19,\, +0.46), \qquad \mathbf{x}_1 = \mathbf{x}_0 + \mathbf{p} \approx (0.31,\, 0.76)$$

<!--en:72787237-->
- **Đối chiếu với Newton:** Bước Newton không ràng buộc nhảy tới $(-0.5, -0.31)$ *hướng vào* điểm yên ngựa $(0, 0)$, trong khi ma trận dịch chuyển $(\mathbf{B} + \tau\mathbf{I}) \succ \mathbf{0}$ đảo dấu $p_2$ và bước *ra xa* khỏi yên ngựa, hạ $f$ từ $1.080$ xuống $0.771$.

<!--en:d23d7de4-->
::: {.slide title="Điều khiển bán kính thích nghi qua tỷ số khớp mô hình"}

<!--en:7e615035-4-->
[Miền tin cậy]{.kicker}

<!--en:1124b561-->
Sau khi tính bước nhảy ứng viên $\mathbf{p}_k$, thuật toán so sánh mức giảm mất mát thực tế với mức giảm do mô hình bậc hai dự báo:

<!--en:01c8610b-->
- Khi $r_k > 0.75$ ngay trên mặt biên, $\Delta_k$ nhân đôi ($0.5 \to 1 \to 2$); một khi bước Newton nằm lọt vào trong hình cầu ($k \ge 3$), $\tau = 0$ và phương pháp trở thành Newton thuần túy, về tới $(0, \pi)$ sau $6$ bước.

<!--en:be2f2547-->
::: {.slide title="So sánh quỹ đạo: Newton so với miền tin cậy"}

<!--en:7e615035-5-->
[Miền tin cậy]{.kicker}

<!--en:ce0b7a3d-->
- **Phần (a): mặt yên ngựa cục bộ:** Tại $(0.5, 0.3)$, mô hình bậc hai $m_0(\mathbf{p})$ là một mặt yên ngựa hyperbolic. Newton thuần túy nhảy vào điểm dừng ở gốc tọa độ, trong khi cực tiểu hóa $m_0$ trong hình cầu $\|\mathbf{p}\| \le 0.5$ đi xuôi theo trục $y$ đang dốc xuống.

<!--en:fc66f655-->
- **Phần (b): quỹ đạo toàn cục:** Miền tin cậy thoát khỏi vùng không xác định dấu chỉ sau hai bước, mở rộng $\Delta$, thực hiện các bước Newton thuần túy ($\tau = 0$) từ bước thứ tư trở đi và hội tụ bậc hai về cực tiểu toàn cục $(0, \pi)$.

<!--en:a4e42d60-->
::: {.slide title="Kiểm tra khái niệm: độ cong, chi phí và giảm chấn"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:ab3740d8-->
Hãy tự kiểm tra mức độ nắm vững về các phương pháp bậc hai và tựa Newton:

<!--en:e7825b8e-->
1. Giả sử phương pháp Newton đã bước vào vùng hội tụ bậc hai với sai số đổi thang $\frac{L_2}{2\mu}\|\mathbf{e}_k\| = 10^{-1}$. Cần bao nhiêu bước Newton để đạt mức $10^{-8}$, nếu so với hạ gradient khi $\kappa = 10^3$?

<!--en:2a2faf18-->
2. Trong bài toán con miền tin cậy với $\mathbf{B} = \mathrm{diag}(1, 4)$, $\mathbf{g} = (1, 4)$ và bán kính $\Delta = 2$, nhân tử tối ưu $\tau$ và bước nhảy $\mathbf{p}$ bằng bao nhiêu?

<!--en:1358f6eb-->
3. Vì sao thuật toán BFGS đòi hỏi điều kiện độ cong $\mathbf{y}_k^\top \mathbf{s}_k > 0$?

<!--en:a1c61764-->
**Đáp án:** **(1) 3 bước Newton:** Sai số đổi thang bình phương sau mỗi bước ($10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-4}$ $\to$ $10^{-8}$). Hạ gradient ở $\kappa = 10^3$ cần $\approx 1{,}150$ bước cho mỗi chữ số thập phân, tức khoảng **$8{,}050$ bước** cho bảy chữ số. **(2) $\tau = 0$ và $\mathbf{p} = (-1, -1)$:** Ở đây $\mathbf{B} \succ \mathbf{0}$ và bước Newton không ràng buộc $-\mathbf{B}^{-1}\mathbf{g} = (-1, -1)$ có chuẩn $\sqrt{2} \approx 1.414 < \Delta = 2$, nên nằm lọt hẳn bên trong hình cầu. **(3) Để giữ $\mathbf{M}_{k+1} \succ \mathbf{0}$:** Trong dạng toàn phương $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + (\mathbf{s}_k^\top\mathbf{z})^2 / (\mathbf{y}_k^\top\mathbf{s}_k)$, tính xác định dương được bảo toàn khi và chỉ khi $\mathbf{y}_k^\top\mathbf{s}_k > 0$.

<!--en:9526d5ca-->
::: {.slide title="Tóm tắt: phương pháp bậc hai và phương pháp độ cong"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:250c6568-->
| Phương pháp | Bước nhảy / bài toán con | Tốc độ hội tụ | Bộ nhớ và tính toán mỗi bước | Vai trò và giới hạn trong học sâu |

<!--en:92089457-->
| **Newton thuần túy** | $\mathbf{p}_k = -(\nabla^2 f_k)^{-1}\mathbf{g}_k$ | Bậc hai ($\|\mathbf{e}_{k+1}\| \le \frac{L_2}{2\mu}\|\mathbf{e}_k\|^2$), bất biến affine | Bộ nhớ $O(d^2)$, giải hệ $O(d^3)$ | Quá đắt khi $d$ lớn; bị hút vào điểm yên ngựa |

<!--en:18679a90-->
| **Newton có giảm chấn** | $\mathbf{x}_k + \alpha_k \mathbf{p}_k$ qua tìm kiếm tia Armijo | Giảm toàn cục khi $\nabla^2 f_k \succ \mathbf{0}$; bậc hai cục bộ ($\alpha_k = 1$) | Bộ nhớ $O(d^2)$, giải hệ $O(d^3)$ | Ngăn vọt lố khi xa $\mathbf{x}^\star$, vẫn cần $\nabla^2 f_k \succ \mathbf{0}$ |

<!--en:052258c2-->
| **BFGS / L-BFGS** | Cập nhật hạng 2 giải $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ | Siêu tuyến tính ($d$ bước trên hàm bậc hai $d$ chiều) | BFGS: $O(d^2)$; L-BFGS: $O(md)$ | Chuẩn mực cho bài toán tất định cỡ vừa; nhạy cảm với nhiễu minibatch |

<!--en:f6373c9a-->
| **Miền tin cậy** | $\min_{\|\mathbf{p}\| \le \Delta_k} m_k(\mathbf{p})$ $\iff$ $(\mathbf{B}_k + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}_k$ | Thoát khỏi yên ngựa có độ cong âm; bậc hai cục bộ | Giải bài toán con mỗi bước | Nguồn cảm hứng cho giảm chấn phổ ($\mathbf{B} + \tau\mathbf{I}$) trong các bộ tiền điều kiện bậc hai |
