<!--en:df8214b0-->
# Hạ gradient và độ cong

<!--en:384ebabe-->
Trong thực tế, tốc độ học thường được chọn bằng cách thử và sai: chọn đại một giá trị, theo dõi hàm mất mát rồi vặn nhỏ lại nếu quá trình huấn luyện bùng nổ. Vì mọi bước cập nhật đều đi ngược hướng gradient của hàm mất mát, bản thân gradient đã ấn định hướng đi, còn tốc độ học chỉ quyết định quãng đường dịch chuyển. Thế nhưng chọn sai quãng đường ấy sẽ biến việc huấn luyện thành một quá trình hoặc lê thê đau đớn hoặc mất ổn định. Ta có thể tin tưởng bước đi dọc theo gradient tới khoảng cách bao xa, và giới hạn đó ép ta phải thực hiện tối thiểu bao nhiêu vòng lặp?

<!--en:3cda0bea-->
Chỉ một hàm hai biến đã phơi bày trọn vẹn khó khăn này. Xét mặt chảo hình elip $f(x, y) = \tfrac12(x^2 + 10\,y^2)$, uốn cong theo trục $y$ gắt gấp mười lần so với trục $x$, và khởi hành từ $(2, 1)$ nơi $f = 7$ và $\nabla f = (2, 10)$. Thực hiện một bước cỡ $\eta$ ngược chiều gradient sẽ đưa điểm lặp tới $(2 - 2\eta,\, 1 - 10\eta)$. Với $\eta = 0.01$, hàm mất mát hầu như chẳng suy suyển, chỉ hạ xuống $6.01$. Với $\eta = 0.1$, nó giảm mạnh xuống $1.62$. Còn với $\eta = 0.25$, nó lại *tăng vọt* lên $12.4$. Cả ba bước đều nhắm đúng hướng xuống dốc; chỉ có độ dài bước nhảy thay đổi.

<!--en:ab4f8d17-->
Thủ phạm chính là độ cong. Một bước đủ ngắn để giữ an toàn dọc theo trục $y$ dốc đứng sẽ chỉ bò nhích từng tí dọc theo trục $x$ bằng phẳng. Ngay cả tốc độ học cố định tốt nhất cũng cần tới $69$ vòng lặp để kéo sai số giảm đi $10^6$ lần (tức đạt sáu chữ số thập phân chính xác). Nếu kéo giãn tỷ số độ cong lên thành $1000$ như ví dụ xuyên suốt chương là $\tfrac12(x_1^2 + 1000\,x_2^2)$, hạ gradient phải mất tới $6{,}908$ bước. Bổ sung động lượng kéo con số đó tụt xuống chỉ còn $315$ bước. Chúng ta sẽ tính tay trên mặt chảo thoai thoải có ma trận Hesse $\mathrm{diag}(1, 10)$ để mọi con số đều dễ dàng kiểm tra, đồng thời trích dẫn số bước tương ứng trên ví dụ xuyên suốt có độ cứng cao hơn.

<!--en:8bf0f06f-->
Phép phân tích được xây dựng qua ba chặng. Trước hết, ta hình thức hóa khái niệm độ trơn nhằm nâng cấp xấp xỉ tuyến tính cục bộ của :numref:`sec_mdl-multivariable_calculus` thành bảo đảm toán học cho các bước nhảy hữu hạn, thu được bổ đề giảm ở :eqref:`eq_mdl-opt-descent-lemma`. Tiếp theo, ta giải chính xác hạ gradient trên hàm bậc hai, nơi tỷ số các độ cong xuất hiện dưới tên gọi số điều kiện và ấn định bước nhảy tối ưu ở :eqref:`eq_mdl-opt-optimal-step`. Cuối cùng, ta đưa vào cơ chế động lượng và thiết lập quy luật hội tụ $\sqrt\kappa$ ở :eqref:`eq_mdl-opt-hb-rate`. Xuyên suốt mục này, các phương pháp chỉ tôn trọng giới hạn của độ cong chứ chưa mô hình hóa nó; những phương pháp mô hình hóa trực tiếp độ cong như phương pháp Newton sẽ xuất hiện trong :numref:`sec_mdl-curvature-methods`. Tại đây ta cũng giả thiết tính được gradient chính xác, để dành trường hợp gradient có nhiễu khi huấn luyện theo minibatch cho :numref:`sec_mdl-stochastic-gradient-methods`. Toàn bộ mã nguồn bên dưới viết bằng NumPy thuần để bạn đọc đối chiếu trực tiếp từng dòng cập nhật với công thức toán học.

<!--en:7ad2277a-->
## Hướng giảm và tính trơn

<!--en:c6f64149-->
Mỗi bước hạ gradient phải giải quyết hai câu hỏi: đi theo hướng nào và bước bao xa. Câu hỏi thứ nhất có ngay lời giải từ khai triển Taylor bậc nhất. Câu hỏi thứ hai đòi hỏi phải biết bản thân gradient có thể thay đổi nhanh tới mức nào – một giả thiết giúp biến xấp xỉ tuyến tính cục bộ thành bảo đảm vững chắc cho các bước nhảy có độ dài hữu hạn.

<!--en:2badfefb-->
### Hướng dốc nhất

<!--en:ffdb048f-->
Trong ví dụ mở đầu, ta bước thẳng theo hướng $-\nabla f$ mà chưa tự hỏi liệu có hướng nào khác tốt hơn không. Để thấy vì sao âm gradient là lựa chọn tự nhiên nhất, hãy khai triển hàm $f : \mathbb{R}^d \to \mathbb{R}$ tới bậc nhất. Một bước nhỏ cỡ $\eta > 0$ theo hướng $\mathbf{d}$ làm giá trị hàm thay đổi một lượng

<!--en:085324e4-->
Tính tới bậc nhất, độ biến thiên chỉ đơn giản bằng $\eta$ nhân với đạo hàm theo hướng $\nabla f(\mathbf{x})^\top \mathbf{d}$. Ta gọi $\mathbf{d}$ là một **hướng giảm** tại $\mathbf{x}$ bất cứ khi nào $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$.

<!--en:f16c6ba1-->
**Mệnh đề (các hướng giảm và hướng dốc nhất).** *Giả sử $f$ khả vi tại $\mathbf{x}$ với $\nabla f(\mathbf{x}) \neq \mathbf{0}$.*

<!--en:f51e7d57-->
1. *Nếu $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$, thì $f(\mathbf{x} + \eta\,\mathbf{d}) < f(\mathbf{x})$ với mọi $\eta > 0$ đủ nhỏ.*

<!--en:915e23af-->
2. *Trong tất cả các vector đơn vị, đạo hàm theo hướng đạt cực tiểu duy nhất tại vector âm gradient đã chuẩn hóa:*

<!--en:9fda6ef0-->
**Chứng minh.** Với khẳng định thứ nhất, xét hàm một biến $\varphi(\eta) = f(\mathbf{x} + \eta\,\mathbf{d})$. Theo quy tắc dây chuyền, $\varphi'(0) = \nabla f(\mathbf{x})^\top \mathbf{d} < 0$, nên tỷ sai phân $(\varphi(\eta) - \varphi(0))/\eta$ âm nghiêm ngặt với mọi $\eta > 0$ đủ nhỏ; suy ra $\varphi(\eta) < \varphi(0)$. Với khẳng định thứ hai, bất đẳng thức Cauchy–Schwarz cho $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|\,\|\mathbf{d}\| = -\|\nabla f(\mathbf{x})\|$ trên mọi vector đơn vị $\mathbf{d}$, và dấu bằng xảy ra khi và chỉ khi $\mathbf{d}$ là bội vô hướng âm của $\nabla f(\mathbf{x})$. Vector đơn vị duy nhất thỏa mãn điều đó là $-\nabla f(\mathbf{x})/\|\nabla f(\mathbf{x})\|$, và nó đạt đúng cận dưới trên. $\blacksquare$

<!--en:11b66a64-->
Trên mặt chảo mở đầu bài, hướng đơn vị dốc nhất tại $(2, 1)$ là $-(2, 10)/\sqrt{104} = (-0.196, -0.981)$ với độ dốc $-\|\nabla f\| = -10.198$. Hướng trục tọa độ $(-1, 0)$ cũng đi xuống dốc nhưng thoải hơn nhiều với độ dốc chỉ bằng $-2$. Thực tế, tập hợp các hướng giảm lấp đầy toàn bộ nửa không gian mở gồm những vector hợp với $-\nabla f$ một góc nhọn; âm gradient chỉ đơn giản chọn ra hướng dốc đứng nhất trong số đó. Vì kết quả trên chỉ chi phối độ dốc tức thời (ở giới hạn bước nhảy ngắn vô cùng bé), tiếp theo ta kiểm tra xem các độ dốc ấy dự báo sát tới đâu mức giảm thực tế trên một bước hữu hạn nhỏ $\eta = 0.01$ qua bốn hướng đơn vị khác nhau.

<!--en:ca1de743-->
Tại $\eta = 0.01$, mọi độ biến thiên thực tế đều khớp với tích của $\eta$ và độ dốc theo hướng trong phạm vi một phần trăm, chứng tỏ mô hình bậc nhất là kim chỉ nam rất đáng tin cho các bước ngắn. Tuy nhiên tính khả vi không hứa hẹn gì xa hơn thế: nó chỉ bảo đảm hàm giảm khi bước nhảy đủ nhỏ. Nhỏ tới mức nào mới gọi là "đủ nhỏ" chính là câu hỏi ta giải quyết ngay sau đây.

<!--en:9cc17f4a-->
### Độ trơn và bổ đề giảm

<!--en:da9c59ce-->
**Hạ gradient** lặp đi lặp lại bước hạ dốc nhanh nhất với một **cỡ bước** (hay tốc độ học) cố định $\eta > 0$:

<!--en:7a5226f7-->
Xuyên suốt mục này, chỉ số $k$ đếm các vòng lặp và ta viết tắt $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$. Khai triển Taylor bậc nhất đã biện minh cho việc chọn hướng $-\mathbf{g}_k$, nhưng hoàn toàn im lặng trước câu hỏi nên đi theo hướng đó bao xa: một khi điểm lặp đi đủ xa khiến gradient xoay đổi đáng kể, $\mathbf{g}_k$ không còn mô tả đúng hàm $f$ nữa. Muốn cấp chứng nhận an toàn cho một cỡ bước hữu hạn, ta cần chặn trên tốc độ biến thiên của gradient.

<!--en:6293e642-->
**Định nghĩa (tính $L$-trơn).** Một hàm khả vi $f$ được gọi là **$L$-trơn** nếu gradient của nó thay đổi tối đa $L$ lần trên mỗi đơn vị khoảng cách:

<!--en:c415e265-->
Khi $f$ khả vi liên tục hai lần, tính $L$-trơn tương đương với yêu cầu mọi trị riêng của ma trận Hesse đều nằm trong đoạn $[-L, L]$. Các trị riêng bị chặn suy ra :eqref:`eq_mdl-opt-smoothness` nhờ tích phân ma trận Hesse dọc theo đoạn thẳng nối từ $\mathbf{y}$ tới $\mathbf{x}$, còn chiều ngược lại suy từ giới hạn tỷ sai phân (Bài tập :exref:`ex_mdl-gradient-based-optimization-smoothness-constants`a). Nói gọn lại, hằng số $L$ đóng trần độ cong theo mọi phương. Mặt chảo mở đầu bài có ma trận Hesse hằng $\mathrm{diag}(1, 10)$ nên $L = 10$. Ngược lại, những hàm có độ cong tăng không bị chặn sẽ không có hằng số trơn toàn cục: hàm $\tfrac14 x^4$ có $f''(x) = 3x^2$, nên không tồn tại giá trị $L$ hữu hạn toàn cục nào. Lát nữa ta sẽ xử lý trường hợp này bằng tìm kiếm theo tia quay lui.

<!--en:71281cbf-->
Tính trơn nâng cấp mặt phẳng tiếp diện cục bộ thành một cận trên đúng trên toàn không gian – một trần bậc hai:

<!--en:3edee3cc-->
Về mặt hình học, đồ thị của $f$ không bao giờ nhô cao quá mặt phẳng tiếp diện tại $\mathbf{x}$ một lượng vượt quá $\tfrac{L}{2}$ nhân với bình phương khoảng cách. Trước khi chứng minh bất đẳng thức này, hãy thử thay bước hạ gradient $\mathbf{y} = \mathbf{x} - \eta\,\mathbf{g}$ vào và quan sát sự cạnh tranh giữa hai số hạng. Mức giảm bậc nhất tuyến tính $\eta\,\|\mathbf{g}\|^2$ tăng tỷ lệ thuận với $\eta$, trong khi phần phạt độ cong bậc hai $\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ tăng theo $\eta^2$. Khi $\eta$ nhỏ, mức giảm tuyến tính thắng thế; tới $\eta = 2/L$, hai số hạng triệt tiêu nhau vừa khít.

<!--en:018bd01e-->
**Mệnh đề (bổ đề giảm).** *Nếu $f$ là hàm $L$-trơn, thì bước hạ gradient ở :eqref:`eq_mdl-opt-gd-step` thỏa mãn*

<!--en:0e55d43e-->
*Đặc biệt, $f$ giảm nghiêm ngặt bất cứ khi nào $0 < \eta < 2/L$ và $\mathbf{g}_k \neq \mathbf{0}$. Mức giảm được bảo đảm đạt cực đại tại $\eta = 1/L$, nơi $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$.*

<!--en:ef0294e1-->
**Chứng minh.** Trước tiên ta thiết lập trần bậc hai ở :eqref:`eq_mdl-opt-quadratic-ceiling`. Thu hẹp $f$ lên đoạn thẳng nối giữa $\mathbf{x}$ và $\mathbf{y}$ qua hàm $\psi(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$ với $t \in [0, 1]$, có đạo hàm $\psi'(t) = \nabla f(\mathbf{x} + t(\mathbf{y}-\mathbf{x}))^\top (\mathbf{y} - \mathbf{x})$. Áp dụng định lý cơ bản của giải tích, bất đẳng thức Cauchy–Schwarz và điều kiện Lipschitz ở :eqref:`eq_mdl-opt-smoothness` cho ta

<!--en:6ce317e1-->
Thay bước hạ gradient $\mathbf{y} = \mathbf{x}_k - \eta\,\mathbf{g}_k$ vào bất đẳng thức vừa tìm được:

<!--en:97b8ac03-->
Thừa số $\eta(1 - L\eta/2)$ dương nghiêm ngặt khi và chỉ khi $0 < \eta < 2/L$, và đạt giá trị lớn nhất tại $\eta = 1/L$. $\blacksquare$

<!--en:21f0cd1a-->
Hãy lưu ý rằng chứng minh trên chỉ so sánh các gradient giữa $\mathbf{x}_k$ và những điểm nằm trên đoạn thẳng nối tới $\mathbf{x}_{k+1}$, nên chỉ cần $\nabla f$ thỏa mãn $L$-Lipschitz trên riêng đoạn thẳng đó là đủ. Hãy thử nghiệm bổ đề ngay trên mặt chảo mở đầu bài nơi $\|\mathbf{g}\|^2 = 104$ và $L = 10$. Tại $\eta = 1/L = 0.1$, cận trên bảo đảm $f \le 7 - 104/20 = 1.8$. Tại $\eta = 0.01$, nó bảo đảm $f \le 7 - 104 \cdot 0.01 \cdot 0.95 = 6.012$. Tại $\eta = 0.25 > 2/L$, thừa số $1 - L\eta/2$ đổi sang âm làm cận trên vọt cao hơn cả giá trị xuất phát, không còn bảo đảm giảm được nữa. Các cận này chặt tới đâu khi đem so với giá trị thực tế mà ba bước nhảy đạt tới?

<!--en:509e9a9b-->
Ở hai bước nhảy ổn định, cận trên chặt đáng ngạc nhiên: $6.0102$ nằm ngay sát dưới $6.012$, và $1.62$ nằm gọn dưới $1.8$. Tại $\eta = 0.25$, cận trên $13.5$ cao hơn hẳn giá trị đầu $f = 7$, và thực tế bước nhảy quả nhiên vọt lố lên tới $12.375$. :numref:`fig_mdl-opt-descent-lemma-slice` vẽ cả hai đường cong theo biến $\eta$. Dọc theo hướng tìm kiếm, ta có $\mathbf{g}^\top\mathrm{diag}(1, 10)\,\mathbf{g} = 1004$, nên hàm mục tiêu thực là parabol $7 - 104\,\eta + 502\,\eta^2$, trong khi trần bậc hai là parabol $7 - 104\,\eta + 520\,\eta^2$. Sở dĩ hai đường parabol ôm sát nhau đến vậy là vì gradient tại điểm này gần như hướng dọc theo trục cứng, nơi độ cong theo hướng xấp xỉ bằng $L$.

<!--en:9a138444-->
![Bổ đề giảm trên ví dụ mở đầu. Dọc theo $-\mathbf{g}$ từ $(2,1)$, hàm mục tiêu thực là parabol bên dưới còn trần bậc hai $f-\eta\|\mathbf{g}\|^2+\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ là parabol bên trên, tiếp xúc nhau tại $\eta=0$. Cực tiểu hóa trần tại $\eta=1/L=0.1$ bảo đảm $f\le 1.8$ và bước thực tế đạt $1.62$. Vượt quá $2/L=0.2$, đường trần nhô cao hơn giá trị ban đầu nên không còn hứa hẹn điều gì; tại $\eta=0.25$ hàm mục tiêu leo lên tới $12.4$.](../img/mdl-opt-descent-lemma-slice.svg)

<!--en:34f134c7-->
Tóm lại, cỡ bước $\eta = 1/L$ cực tiểu hóa trần bậc hai, trong khi hàm mục tiêu $f$ được bảo đảm luôn nằm bên dưới trần đó. :numref:`sec_mdl-single_variable_calculus` trình bày cùng lập luận hình học này cho trường hợp hàm một biến.

<!--en:c7df1c87-->
### Điểm dừng khi không có tính lồi

<!--en:190a3f20-->
Đáng ngạc nhiên là chỉ riêng bổ đề giảm – không cần bất kỳ giả thiết lồi nào – đã áp đặt một giới hạn định lượng lên hành vi dài hạn của thuật toán: chuẩn gradient không thể giữ mãi ở mức lớn.

<!--en:340e8d12-->
**Mệnh đề (hạ gradient tìm được điểm dừng xấp xỉ).** *Giả sử $f$ là hàm $L$-trơn và bị chặn dưới bởi $f_{\mathrm{low}}$; chạy thuật toán ở :eqref:`eq_mdl-opt-gd-step` với $\eta = 1/L$. Khi đó với mọi $K \ge 1$,*

<!--en:03e6b2b2-->
**Chứng minh.** Tại $\eta = 1/L$, chuyển vế bổ đề giảm cho ta $\|\mathbf{g}_k\|^2 \le 2L\,(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1}))$. Cộng theo $k = 0, \ldots, K-1$, vế phải rút gọn nối tiếp thành $2L\,(f(\mathbf{x}_0) - f(\mathbf{x}_K)) \le 2L\,(f(\mathbf{x}_0) - f_{\mathrm{low}})$. Vì số nhỏ nhất trong $K$ số không bao giờ vượt quá trung bình cộng của chúng, chia hai vế cho $K$ cho ngay điều phải chứng minh. $\blacksquare$

<!--en:15085452-->
Như vậy trong $K$ điểm lặp đầu tiên, chắc chắn có ít nhất một điểm có bình phương chuẩn gradient cỡ $O(1/K)$, chỉ dùng giả thiết $f$ bị chặn dưới và có hằng số trơn. Tất nhiên kết quả này giả định tồn tại hằng số $L$ toàn cục; mạng dùng hàm kích hoạt ReLU không trơn nên đối với chúng, cận này đóng vai trò mô hình lý tưởng hóa hơn là bảo đảm hình thức nghiêm ngặt.

<!--en:80db5be2-->
Tuy nhiên gradient nhỏ chưa chắc đã báo hiệu một điểm cực tiểu. Xét hàm $f(x, y) = \tfrac12 x^2 + \cos y$, bị chặn dưới bởi $-1$ và là hàm $1$-trơn (ma trận Hesse $\mathrm{diag}(1, -\cos y)$ có các trị riêng nằm trong $[-1, 1]$). Khởi hành hạ gradient với $\eta = 1$ tại $(1, 0)$ đưa thẳng $x$ về $0$ ngay sau một bước và không bao giờ làm xê dịch $y$, bởi $\partial f/\partial y = -\sin y$ triệt tiêu tại $y = 0$. Thuật toán đứng khựng lại tại $(0, 0)$ với $f = 1$ – một điểm yên ngựa nơi $f$ cong lên theo trục $x$ nhưng úp xuống theo trục $y$, cách rất xa giá trị cực tiểu thực sự là $-1$ tại $(0, \pi)$. Mệnh đề trên vẫn hoàn toàn đúng vì gradient quả thực bằng không tại điểm yên ngựa, song nó không thể phân biệt ta đã chạm tới loại điểm dừng nào. Sự kẹt cứng vừa thấy thực ra chỉ là tai nạn do chọn điểm đầu quá đặc biệt: nếu khởi hành tại $(1, y_0)$ với bất kỳ độ lệch nhỏ $y_0 \neq 0$ nào, mỗi bước cập nhật $y \leftarrow y + \eta \sin y$ sẽ đẩy $y$ rời xa $0$ cho tới khi hội tụ yên ổn vào một điểm cực tiểu. Tổng quát, tập hợp các điểm xuất phát khiến hạ gradient hội tụ vào điểm yên ngựa có phương độ cong âm chỉ có độ đo không (:numref:`subsec_opt-intro-saddles`), nên khởi tạo ngẫu nhiên sẽ tránh được nó dù quỹ đạo vẫn có thể nấn ná rất lâu ở vùng lân cận. Riêng với hàm mục tiêu lồi thì băn khoăn này không bao giờ nảy sinh: mọi điểm dừng tự động là điểm cực tiểu toàn cục (:numref:`sec_mdl-convexity`).

<!--en:0e939d12-->
### Tìm kiếm theo tia quay lui

<!--en:4462ad16-->
Muốn đặt $\eta = 1/L$ thì trước tiên phải biết $L$. Trong thực tế hiếm khi ta biết trước hằng số này, và ngay cả khi tồn tại $L$ toàn cục thì độ cong cục bộ vẫn biến thiên mạnh trên khắp bề mặt mất mát, khiến việc dùng chung một hằng số toàn cục trở nên quá dè dặt. Thuật toán **tìm kiếm theo tia** tự điều chỉnh cỡ bước ngay trong lúc chạy. Với bước thử ứng viên $\eta$, nó chỉ chấp nhận bước nhảy nếu mức giảm thực tế đạt ít nhất một tỷ lệ cố định $c \in (0, 1)$ so với mức giảm do mô hình bậc nhất dự báo – tức **điều kiện Armijo** (hay điều kiện giảm đủ) :cite:`Armijo.1966`:

<!--en:dc35ef3d-->
Vế phải đơn giản là dự báo Taylor tuyến tính nhưng đã chiết khấu độ dốc đi hệ số $c$. Phép **quay lui** bắt đầu từ một bước thử lạc quan $\eta_0$ rồi liên tục chia đôi $\eta$ cho tới khi thỏa mãn :eqref:`eq_mdl-opt-armijo`. Theo bổ đề giảm, phép kiểm tra chắc chắn vượt qua ngay khi $1 - L\eta/2 \ge c$, hay tương đương $\eta \le 2(1-c)/L$. Nhờ đó vòng lặp luôn kết thúc sau hữu hạn lần chia đôi và trả về bước nhảy thỏa mãn $\eta \ge \min\big(\eta_0,\, (1-c)/L\big)$ – nằm trong phạm vi hệ số hai quanh ngưỡng lý thuyết – mà không hề cần biết trước $L$.

<!--en:f8be104c-->
Tuyệt hơn nữa, bảo đảm này chỉ cần hằng số $L$ hữu hạn trên miền không gian mà dãy lặp thực sự ghé qua. Xét hàm bậc bốn $f(x) = \tfrac14 x^4$ vốn không có $L$ toàn cục, xuất phát tại $x_0 = 3$ với $c = \tfrac12$. Vì phép quay lui không bao giờ làm tăng $f$, mọi điểm lặp đều nằm gọn trong đoạn $[-3, 3]$, nơi $f''(x) = 3x^2 \le 27$. Một bước thử với $\eta \le 1/27$ đưa $x$ tới $x(1 - \eta x^2)$ nằm giữa $\tfrac23 x$ và $x$, giữ toàn bộ đoạn nối bên trong $[-3, 3]$ nên hằng số cục bộ $L = 27$ là hoàn toàn đủ. Bởi độ cong của hàm bậc bốn rất lớn khi ở xa gốc nhưng lại triệt tiêu khi tiến sát điểm không, không một cỡ bước cố định nào phù hợp cho cả hành trình. Hãy đặt hai chiến lược lên bàn cân xuất phát từ $x_0 = 3$: bước cố định $\eta = 0.3$ (vốn rất an toàn khi đã ở gần gốc) so với phép quay lui khởi đầu từ $\eta_0 = 1$.

<!--en:b9516343-->
Bước cố định bùng nổ ngay tức khắc: chỉ sau sáu vòng lặp, $|x_6| \approx 6.5 \times 10^{103}$. Do quy tắc cập nhật $x \mapsto x(1 - \eta x^2)$ làm co $|x|$ khi và chỉ khi $\eta x^2 < 2$, bước cố định từ $x_0 = 3$ hội tụ khi $\eta < 2/9 \approx 0.22$ và phân kỳ khi vượt quá mốc đó. Hãy để ý rằng ngưỡng ổn định thực tế ở đây là $2/9$ chứ không phải $2/f''(x_0) = 2/27$; công thức $2/f''(x_0)$ là quy tắc của riêng hàm bậc hai. Một bước nhảy hướng về gốc tọa độ cảm nhận giá trị trung bình của $f''$ trên đoạn từ $0$ đến $x$ (bằng $x^2$) chứ không phải giá trị đỉnh $3x^2$ ở đầu mút. Bổ đề giảm buộc phải phòng thủ trước độ cong xấu nhất trên cả đoạn thẳng nên chỉ chứng nhận được một phần ba miền an toàn thực sự.

<!--en:8bbb6eb0-->
Trái lại, thuật toán quay lui chọn bước $0.031$ ở ngay vòng đầu tiên. Bước thử liền trước đó là $0.0625$ không vượt qua kiểm định Armijo – vốn trên hàm bậc bốn này nghiệm đúng khi và chỉ khi $\eta x^2 \le 0.456$ (tức khoảng $\eta \le 0.05$ tại $x_0 = 3$). Khi điểm lặp tiến dần về gốc tọa độ và bề mặt thoải dần, các bước nhảy được chấp nhận tự động nới rộng ra ($0.0625, 0.125, 0.25, 0.5, 1.0$, mỗi bước đều xấp xỉ $0.3/x^2$) nhờ phép tìm kiếm theo tia liên tục thăm dò độ cong cục bộ dọc đường. Huấn luyện học sâu hiếm khi dùng quay lui vì mất mát trên minibatch quá nhiễu để so sánh đáng tin cậy hai bước thử, chưa kể mỗi lần thử lại tốn thêm một lượt truyền xuôi. Thay vào đó, người ta thường ấn định trước lộ trình thay đổi cỡ bước thông qua một bộ lập lịch (:numref:`sec_scheduler`).

<!--en:c2afc66a-->
### Độ trơn nới lỏng và gọt gradient

<!--en:74d2d8d9-->
Một lịch tốc độ học định sẵn không thể kịp phản ứng khi điểm lặp bất ngờ lọt vào vùng có độ cong vọt cao. Chốt chặn an toàn mà học sâu dùng cho tình huống này là gọt gradient, và hàm bậc bốn giải thích rất rõ vì sao kỹ thuật đó hiệu nghiệm. Độ cong $f''(x) = 3x^2$ tuy không bị chặn trên toàn trục thực, nhưng nó chỉ lớn tại những nơi bản thân gradient $f'(x) = x^3$ cũng lớn: $3x^2 \le 4 + |x|^3$ với mọi $x$. Một hàm khả vi hai lần được gọi là **$(L_0, L_1)$-trơn** nếu độ cong của nó bị chặn theo chuẩn gradient đúng theo dạng này :cite:`Zhang.He.Sra.ea.2020`:

<!--en:a264463f-->
trong đó chuẩn ở vế trái là trị tuyệt đối lớn nhất của các trị riêng ma trận Hesse. Đặt $L_1 = 0$ thu lại tính $L$-trơn cổ điển, còn hàm bậc bốn thỏa mãn định nghĩa mới với $L_0 = 4$ và $L_1 = 1$. Dưới điều kiện này, cỡ bước mà bổ đề giảm chứng nhận được không còn là hằng số $1/L$ nữa mà có bậc $1/(L_0 + L_1\|\mathbf{g}\|)$: tương đương giữ cố định hệ số bước khi gradient nhỏ, và giữ cố định *quãng đường* dịch chuyển $\eta\,\|\mathbf{g}\|$ ở cỡ $1/L_1$ khi gradient lớn. Phép gọt gradient – thay $\mathbf{g}$ bằng $\min(1, c/\|\mathbf{g}\|)\,\mathbf{g}$ ứng với ngưỡng cắt $c$ – tạo ra đúng dạng bước nhảy ấy mà không tốn thêm bất kỳ lượt tính hàm nào. Ngay trên hàm bậc bốn với $c = 1$, cỡ bước $\eta = 0.3$ từng nổ tung lúc nãy nay chỉ dịch chuyển $x$ đều đặn một đoạn $0.3$ ở mỗi vòng lặp cho tới khi $|x| \le 1$, rồi hội tụ êm thấm từ đó về gốc (Bài tập :exref:`ex_mdl-gradient-based-optimization-relaxed-smoothness`).

<!--en:544a7560-->
## Mô hình bậc hai và số điều kiện

<!--en:59dcafc2-->
Ở phần mở đầu, chúng ta đã hứa sẽ giải thích vì sao một mặt chảo chỉ cần $69$ bước trong khi mặt chảo kia ngốn tới $6{,}908$ bước. Cả hai hàm mục tiêu đều có dạng bậc hai, mà trên hàm bậc hai thì ta giải được tường minh quỹ đạo hạ gradient ở dạng đóng. Thú vị thay, tổng số vòng lặp rút gọn về duy nhất một đại lượng: tỷ số giữa độ cong lớn nhất và độ cong nhỏ nhất.

<!--en:0ecb335e-->
### Thung lũng có điều kiện xấu

<!--en:17992a6e-->
Trước khi viết ra bất kỳ biến đổi đại số nào, hãy nhìn vào :numref:`fig_mdl-opt-gd-bowl-vs-valley` đối chiếu hạ gradient trên hai hàm bậc hai. Trên mặt chảo tròn đều, dãy điểm lặp tiến gần như thẳng tắp về tâm cực tiểu. Ngược lại, trong một thung lũng hẹp kéo dài, hai vách hai bên dốc đứng trong khi đáy thung lũng lại phẳng lặng: bất kỳ bước nhảy nào đặt gần trần ổn định của vách dốc đều sẽ vọt lố qua bên kia thung lũng và bật nảy qua lại từ vách này sang vách kia, trong khi chỉ nhích được từng li dọc theo đáy. Kết quả là quỹ đạo dích dắc kinh điển. (Thung lũng trên hình dùng ma trận $\mathrm{diag}(1, 20)$ với $\eta = 0.097$ nằm ngay dưới trần ổn định $0.1$, tạo ra hai hệ số co ghi trong chú thích hình.)

<!--en:4d3bf1db-->
![Hạ gradient trên hai hàm bậc hai $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$. Trái: trên mặt chảo có điều kiện tốt, các điểm lặp đi gần như thẳng về điểm cực tiểu. Phải: trong thung lũng có điều kiện xấu, cỡ bước đặt sát trần ổn định làm mode dốc vọt lố và đan dấu (hệ số $-0.94$) trong khi trục chậm chỉ co được theo hệ số $0.90$ sau mỗi bước.](../img/mdl-opt-gd-bowl-vs-valley.svg)

<!--en:5aed6a80-->
Họ hàm bậc hai xứng đáng được phân tích thấu đáo bởi mọi hàm trơn đều trông giống hàm bậc hai ở lân cận điểm cực tiểu chặt. Quanh điểm cực tiểu $\mathbf{x}^\star$ có ma trận Hesse xác định dương $\mathbf{A}$, khai triển Taylor bậc hai xấp xỉ $f$ bằng $f(\mathbf{x}^\star) + \tfrac12 (\mathbf{x}-\mathbf{x}^\star)^\top \mathbf{A}\, (\mathbf{x}-\mathbf{x}^\star)$. Tịnh tiến điểm cực tiểu về gốc tọa độ và bỏ đi hằng số cộng, ta thu được bài toán mẫu:

<!--en:41e611fb-->
Gradient của hàm này là $\mathbf{A}\mathbf{x}$ và ma trận Hesse là $\mathbf{A}$, nên hằng số trơn đơn giản bằng $L = \lambda_{\max}$. Tỷ số giữa độ cong lớn nhất và độ cong nhỏ nhất,

<!--en:ac051a53-->
được gọi là **số điều kiện** của bài toán. Đại lượng này bằng $10$ cho mặt chảo mở đầu $\mathrm{diag}(1, 10)$ và bằng $10^3$ cho ví dụ xuyên suốt chương. Do $\mathbf{A}$ đối xứng xác định dương, $\kappa$ trùng khít với tỷ số giá trị suy biến $\kappa(\mathbf{A})$ đã giới thiệu trong :numref:`subsec_mdl-condition-number`.

<!--en:b2a1dc71-->
### Độ co theo từng mode và trần ổn định

<!--en:2a04ace3-->
Chuyển động dích dắc trên :numref:`fig_mdl-opt-gd-bowl-vs-valley` bắt nguồn trực tiếp từ trần cỡ bước do phương dốc nhất áp đặt. Để xác định chính xác ngưỡng trần đó và thấy rõ nó kìm hãm phương thoải nặng nề tới mức nào, ta hãy giải chính xác hạ gradient trên hàm bậc hai – bắt đầu như thường lệ từ trường hợp một biến.

<!--en:d3250905-->
Xét $f(u) = \tfrac{\lambda}{2} u^2$ với $\lambda > 0$. Một bước hạ gradient đưa $u_k$ sang $u_{k+1} = u_k - \eta\lambda u_k$, do đó

<!--en:82e5f3fd-->
Mỗi vòng lặp chỉ đơn thuần nhân sai số với cùng một hệ số vô hướng $1 - \eta\lambda$. Sự hội tụ xảy ra khi và chỉ khi $|1 - \eta\lambda| < 1$, tức là $0 < \eta < 2/\lambda$. Tại điểm ngọt $\eta = 1/\lambda$, điểm lặp đáp trúng $0$ chỉ sau đúng một bước. Trên khoảng $1/\lambda < \eta < 2/\lambda$, hệ số nhân mang dấu âm nên $u_k$ đan dấu ở từng bước trong khi co dần về không. Chẳng hạn với $\lambda = 10$, chọn $\eta = 0.1$ cho hệ số $0$, chọn $\eta = 0.19$ cho $-0.9$, còn chọn $\eta = 0.21$ cho $-1.1$ gây phân kỳ.

<!--en:99c3e351-->
Hàm bậc hai $d$ chiều giữ nguyên cấu trúc ấy. Vì $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$, phép cập nhật ở :eqref:`eq_mdl-opt-gd-step` trở thành

<!--en:3b20366c-->
Mỗi bước đều tác động cùng một toán tử tuyến tính, nên sau $k$ bước ta có $\mathbf{x}_k = (\mathbf{I} - \eta\mathbf{A})^k\mathbf{x}_0$. Vì $\mathbf{A}$ là ma trận đối xứng, nó có một cơ sở trực chuẩn gồm các vector riêng (:numref:`sec_mdl-eigendecompositions`). Biểu diễn $\mathbf{x}_k$ trong cơ sở riêng này với các tọa độ $u_i^{(k)}$: do ma trận $\mathbf{I} - \eta\mathbf{A}$ có chung hệ vector riêng đi kèm các trị riêng $1 - \eta\lambda_i$, các tọa độ tách rời hoàn toàn và tiến triển độc lập với nhau:

<!--en:fde67aa1-->
Như vậy, hạ gradient trên hàm bậc hai $d$ chiều chẳng qua chỉ là $d$ bản sao độc lập của công thức truy hồi một biến – mỗi trị riêng ứng với một bản sao, hay một **mode**. Từ các hệ số nhân $1 - \eta\lambda_i$, ta rút ra ngay hai hệ quả:

<!--en:e66e3b1a-->
* **Tính hội tụ** đòi hỏi $|1 - \eta \lambda_i| < 1$ ở mọi mode, rút gọn về điều kiện $0 < \eta < 2/\lambda_{\max} = 2/L$. Ngưỡng này gọi là **trần ổn định**. Trên hàm bậc hai, cận $2/L$ mà bổ đề giảm chứng nhận là điều kiện đủ đồng thời cũng là điều kiện cần nghiêm ngặt. Hễ đẩy $\eta$ vượt qua ngưỡng đó, hệ số của mode cứng nhất sẽ tụt xuống dưới $-1$: tọa độ ấy dao động với biên độ ngày càng phình to ngay cả khi toàn bộ các mode còn lại vẫn đang tắt dần êm ả.

<!--en:83bb6276-->
* **Tốc độ hội tụ** bị quyết định bởi mode chậm nhất. Chuẩn sai số tắt dần theo $\rho(\eta)^k$, trong đó $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ là **bán kính phổ** của $\mathbf{I} - \eta\mathbf{A}$ – tức độ lớn trị riêng cực đại.

<!--en:368941cf-->
Trên $\mathbf{A} = \mathrm{diag}(1, 10)$, trần ổn định là $\eta = 0.2$. Trước khi chạy lượt quét bên dưới, bạn hãy đoán xem cỡ bước nào để lại sai số nhỏ nhất sau $60$ bước xuất phát từ $(1, 1)$: mức thận trọng $0.02$, lựa chọn ưa thích của bổ đề giảm $0.1 = 1/L$, hay một giá trị nằm sát trần ổn định hơn?

<!--en:253a9101-->
Bước thận trọng $\eta = 0.02$ an toàn nhưng ì ạch ($\rho = 0.98$, vẫn còn sai số $0.3$ sau $60$ bước). Tại $\eta = 0.1$, mode cứng biến mất ngay sau một bước, nhưng mode chậm vẫn kìm tốc độ chung ở mức $\rho = 0.9$. Khá thú vị là $\eta = 0.19$ có cùng tốc độ $\rho = 0.9$ nhưng vì lý do ngược lại: lúc này mode cứng dao động đan dấu với hệ số $-0.9$. Nằm ở khoảng giữa, $\eta = 2/11 \approx 0.182$ cân bằng cả hai đầu mút và vượt xa mọi lựa chọn khác tới hai bậc độ lớn ($\rho = 0.818$, sai số còn $8.3 \times 10^{-6}$). Ngay tại trần $\eta = 0.2$, mode cứng có hệ số $-1$, lật dấu giữa $\pm 1$ mãi mãi khiến $\|\mathbf{x}_{60}\| = 1.0$. Chỉ nhích quá trần một chút lên $\eta = 0.21$, sáu mươi vòng lặp đã thổi phồng sai số lên tới $3 \times 10^{2}$.

<!--en:6d5bee82-->
### Bước nhảy tối ưu

<!--en:4ae17cd2-->
Bên trong miền ổn định, cỡ bước cố định $\eta$ nào hội tụ nhanh nhất? Lượt quét vừa rồi đã chỉ thẳng tới đáp án: hãy cân bằng hai mode ở hai đầu mút phổ. Khi cố định $\eta$, hàm số $\lambda \mapsto |1 - \eta\lambda|$ có đồ thị hình chữ V với đỉnh đặt tại $\lambda = 1/\eta$. Trên đoạn $[\lambda_{\min}, \lambda_{\max}]$, một hàm hình chữ V luôn đạt cực đại tại một trong hai đầu mút, nên $\rho(\eta) = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$. Một khi $\eta$ vượt qua $1/\lambda_{\max}$, việc tăng nó thêm nữa sẽ giúp tăng tốc mode chậm tại $\lambda_{\min}$ nhưng lại làm xấu đi mode cứng tại $\lambda_{\max}$.

<!--en:4f4ad9d4-->
**Mệnh đề (bước cố định tối ưu trên hàm bậc hai).** *Đối với $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$, hệ số hội tụ $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ đạt cực tiểu tại*

<!--en:865c33dc-->
**Chứng minh.** Với mọi $\eta$, ta có $\rho(\eta) \ge \max(1 - \eta\lambda_{\min},\, \eta\lambda_{\max} - 1)$, mà số lớn nhất trong hai số luôn lớn hơn hoặc bằng mọi tổ hợp lồi của hai số đó. Chọn cặp trọng số $\lambda_{\max}/(\lambda_{\min}+\lambda_{\max})$ và $\lambda_{\min}/(\lambda_{\min}+\lambda_{\max})$ giúp các số hạng chứa $\eta$ tự triệt tiêu sạch sẽ:

<!--en:2b9d00d6-->
Dấu bằng chỉ có thể xảy ra khi hai số hạng bằng nhau, $1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1$, giải ra được $\eta = \eta^\star$. Tại $\eta^\star$, giá trị ở cả hai đầu mút cùng bằng $(\kappa - 1)/(\kappa + 1)$, và hình chữ V giữ mọi trị riêng nằm giữa thấp hơn độ cao đó, nên cận dưới thực sự đạt được. $\blacksquare$

<!--en:03a7eea2-->
:numref:`fig_mdl-opt-eta-tent` minh họa trực quan chứng minh này trên $\mathrm{diag}(1, 10)$: chữ V tối ưu là chữ V có hai đầu mút nằm ngang bằng độ cao với nhau. Ở đây $\eta^\star = 2/11$ và $\rho = 9/11 = 0.818$, nên muốn thu được sáu chữ số chính xác cần $\log 10^6/\log(11/9) \approx 69$ bước. Trên ví dụ xuyên suốt chương ($\kappa = 1000$), $\rho = 999/1001$, và cùng sáu chữ số đó đòi hỏi tới $6{,}908$ bước.

<!--en:6c436804-->
![Các hệ số co theo từng mode $|1-\eta\lambda|$ tạo thành đường gấp khúc chữ V có đỉnh tại $\lambda = 1/\eta$, và hệ số hội tụ $\rho(\eta)$ là giá trị lớn hơn tại hai trị riêng biên $\lambda_{\min} = 1$ và $\lambda_{\max} = 10$. Chọn $\eta = 0.1$ xóa sổ ngay mode cứng nhưng để mặc mode chậm co với tốc độ $0.9$; bước tối ưu $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ san bằng cả hai đầu mút ở mức $(\kappa-1)/(\kappa+1) = 9/11$. Hạ thấp đầu mút nào cũng đều làm đầu mút kia nhô cao hơn.](../img/mdl-opt-eta-tent.svg)

<!--en:65536caa-->
Khi $\kappa = 1$ (mặt chảo tròn hoàn hảo), $\rho = 0$ nên đúng một bước nhảy đã đáp trúng điểm cực tiểu. Khi $\kappa$ lớn, $(\kappa-1)/(\kappa+1) \approx 1 - 2/\kappa$, suy ra $\log(1/\rho) \approx 2/\kappa$, và để co sai số đi một tỷ lệ $\epsilon$ cần khoảng $\tfrac{\kappa}{2}\log\tfrac1\epsilon$ vòng lặp: **số vòng lặp của hạ gradient tăng tuyến tính theo số điều kiện**. Nút thắt cổ chai gói gọn trong đúng một câu: yêu cầu ổn định ép bước nhảy phải chiều theo mode cứng nhất là $\eta \lesssim 2/\lambda_{\max}$, khiến mode thoải nhất chỉ tiến được vỏn vẹn $\eta\,\lambda_{\min} \approx 2/\kappa$ sau mỗi vòng lặp.

<!--en:31255647-->
Tại $\eta^\star$, hệ số $\rho$ thậm chí còn mạnh hơn một tốc độ tiệm cận. Trên $\mathrm{diag}(1, 10)$, hai hệ số theo từng mode là $+9/11$ và $-9/11$ (ứng với hàng $\eta = 2/11$ trong bảng quét): mode chậm co đơn điệu trong khi mode cứng đan dấu. Vì cả hai tọa độ cùng co lại theo đúng một tỷ lệ độ lớn như nhau, chuẩn $\|\mathbf{x}_k\|$ giảm đi hệ số $(\kappa-1)/(\kappa+1)$ ở *từng bước đơn lẻ* chứ không chỉ tính trung bình.

<!--en:44b82a2f-->
### Ngưỡng rìa ổn định

<!--en:2d254bb2-->
Trần ổn định gợi ý một quy tắc đơn giản cho mạng nơ-ron: tính **độ nhọn** – tức trị riêng lớn nhất của ma trận Hesse $\lambda_{\max}(\nabla^2 f)$ – rồi đặt $\eta < 2/\lambda_{\max}$. Thế nhưng thực tế huấn luyện mạng nơ-ron không diễn ra êm xuôi như vậy vì ma trận Hesse liên tục biến đổi dọc theo quỹ đạo. Khi chạy hạ gradient toàn batch, độ nhọn thường leo dần lên cho tới khi chạm xấp xỉ ngưỡng $2/\eta$ rồi lơ lửng ngay quanh ngưỡng ấy; trong lúc đó hàm mất mát vẫn giảm về dài hạn mặc dù liên tục nhảy vọt lên ở nhiều bước riêng lẻ :cite:`Cohen.Kaur.Li.ea.2021`. :numref:`subsec_gd-edge-of-stability` chạy trực tiếp thí nghiệm này trên một mạng $\tanh$ nhỏ và mổ xẻ chi tiết hiện tượng đó. Tại đây ta chỉ đặt một câu hỏi hẹp hơn: mô hình bậc hai của ta giải thích được bao nhiêu phần hành vi ấy?

<!--en:6f4c89ba-->
Khoảng một nửa. Trong cơ sở riêng của ma trận Hesse, hệ số nhân của mode lớn nhất là $1 - \eta\lambda_{\max}$, tụt xuống dưới $-1$ đúng vào lúc $\lambda_{\max} > 2/\eta$. Tọa độ đó lập tức đan dấu với biên độ tăng dần, giải thích vì sao một đường cong mất mát đang có xu hướng đi xuống vẫn liên tục xuất hiện những gai nhọn vọt lên ở từng bước lẻ. Tuy nhiên nếu ma trận bậc hai đứng cố định thì dao động ấy sẽ nổ tung ra vô cùng. Lực kéo độ nhọn hạ trở lại nằm ngoài phạm vi xấp xỉ bậc hai: số hạng Taylor bậc ba – phần bị mô hình bậc hai bỏ qua – ghép nối dao động đan dấu đó với sự biến thiên độ cong để lái điểm lặp trôi dần sang những vùng phẳng hơn có độ nhọn thấp hơn :cite:`Damian.Nichani.Lee.2023`. Bài tập :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum` chỉ ra rằng khi thêm động lượng, ngưỡng ổn định này dịch chuyển tới $(2 + 2\beta)/\eta$.

<!--en:8dcf4f5e-->
### Từ hàm bậc hai đến hàm lồi

<!--en:1e769f29-->
Quy luật bảo toàn được khi bước ra khỏi lớp hàm bậc hai là sự phụ thuộc tuyến tính vào $\kappa$. Một hàm khả vi là hàm lồi nếu đồ thị luôn nằm trên hoặc chạm các mặt phẳng tiếp diện của nó, và là hàm $\mu$-lồi mạnh nếu nó vượt cao hơn mọi mặt phẳng tiếp diện một biên độ bậc hai $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y} - \mathbf{x}\|^2$ với mọi $\mathbf{x}, \mathbf{y}$; :numref:`sec_mdl-convexity` phát triển đầy đủ cả hai khái niệm. Nếu $f$ vừa $L$-trơn vừa $\mu$-lồi mạnh, thì tại mọi điểm nó đều bị kẹp giữa hai mặt parabol có độ cong $\mu$ và $L$. Tỷ số $\kappa = L/\mu$ thay thế cho $\lambda_{\max}/\lambda_{\min}$, và hạ gradient với $\eta = 1/L$ thỏa mãn

<!--en:733f0037-->
một lần nữa đòi hỏi $O(\kappa\log\tfrac1\epsilon)$ vòng lặp. Nếu $f$ trơn và lồi nhưng không lồi mạnh, hạ gradient vẫn hội tụ về cực tiểu toàn cục nhưng với tốc độ dưới tuyến tính chậm hơn là $O(1/k)$; còn nếu bỏ luôn tính lồi thì chỉ còn lại cận điểm dừng ở :eqref:`eq_mdl-opt-stationarity-rate`. Các phép chứng minh đều dựa vào tính lồi và sẽ được thiết lập trong :numref:`subsec_mdl-convergence-rates`, nơi ta cũng so sánh các cận tổng quát này với tốc độ sắc hơn đạt được riêng trên hàm bậc hai.

<!--en:49d722bd-->
## Động lượng và tăng tốc

<!--en:a30d1252-->
Hạ gradient phải mất $O(\kappa)$ vòng lặp vì một cỡ bước đơn lẻ buộc phải chiều lòng đồng thời cả mode cứng nhất lẫn mode thoải nhất. Cơ chế động lượng vẫn chỉ tính đúng một gradient mỗi bước, nhưng sửa lại quy tắc cập nhật để cả hai mode có thể co nhỏ với cùng một tốc độ.

<!--en:3d92a1fc-->
### Động lượng quả cầu nặng

<!--en:5b5bdcfc-->
Hình học của thung lũng gợi ý ngay điều cần thay đổi. Dọc theo hai vách dốc, các gradient liên tiếp trỏ ngược chiều nhau (quỹ đạo dích dắc trên :numref:`fig_mdl-opt-gd-bowl-vs-valley`), nên lấy trung bình các gradient gần đây sẽ triệt tiêu dao động ngang. Dọc theo đáy thung lũng phẳng, các gradient liên tiếp tuy nhỏ nhưng luôn chỉ cùng một hướng, nên tích lũy chúng lại sẽ giúp lấy đà tăng tốc. Chỉ một cơ chế đơn giản làm trọn cả hai việc: trang bị cho điểm lặp một vận tốc có trí nhớ. **Động lượng quả cầu nặng** :cite:`Polyak.1964` thay bước gradient đơn thuần bằng hệ quy tắc

<!--en:c166b355-->
trong đó $\beta \in [0, 1)$ là hệ số động lượng. Vận tốc $\mathbf{v}_k$ là tổng suy giảm theo hàm mũ của các gradient trong quá khứ. Vì $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$, khử biến trung gian $\mathbf{v}$ cho ta dạng hai bước tương đương:

<!--en:a6ffccb9-->
Mỗi phép cập nhật thực hiện một bước hạ gradient rồi cộng thêm $\beta$ lần vector dịch chuyển ngay trước đó; đặt $\beta = 0$ sẽ quay về hạ gradient thông thường.

<!--en:72aeae36-->
Trên hàm bậc hai, các mode riêng lại một lần nữa tách rời nhau. Xét riêng một mode có gradient $\lambda u_k$, quy tắc cập nhật hai bước có dạng $u_{k+1} = (1 + \beta - \eta\lambda)\, u_k - \beta\, u_{k-1}$, nghĩa là mỗi điểm lặp phụ thuộc vào hai điểm liền trước nó. Hệ thức truy hồi cấp hai dạng này chính là phiên bản rời rạc của một dao động tử điều hòa tắt dần – hình ảnh quả cầu nặng lăn trong lòng chảo có hệ số ma sát $1 - \beta$ – trong đó $\beta$ điều chỉnh mức cản tắt dần.

<!--en:3e27f3a6-->
:numref:`fig_mdl-opt-momentum-damping` minh họa ba chế độ chuyển động sinh ra trên $\mathrm{diag}(1, 10)$ khi cả ba cùng dùng cỡ bước tối ưu của hạ gradient là $\eta = 2/11$. Khi động lượng quá nhỏ, đường đi vẫn dích dắc không khác mấy hạ gradient thuần túy. Khi chọn động lượng vừa khít, quỹ đạo lắng êm xuống cực tiểu chỉ sau một nhịp vọt nhẹ duy nhất. Còn khi động lượng quá lớn, quả cầu mang dư quán tính nên xoắn vòng quanh điểm cực tiểu. Ngay sau đây, ta sẽ gắn tốc độ hội tụ chính xác cho cả ba chế độ – và phát hiện ra rằng muốn đạt tốc độ nhanh nhất có thể thì cần đồng thời nới lớn cả cỡ bước.

<!--en:551c4325-->
![Quả cầu nặng trên thung lũng $\kappa=10$ là $\tfrac12(x^2+10y^2)$, cả ba lượt chạy cùng dùng bước nhảy của hạ gradient $\eta=2/11$. Động lượng quá nhỏ vẫn nhảy dích dắc như hạ gradient (hệ số của mode cứng $1+\beta-\eta\lambda_{\max}$ âm nên sinh ra nghiệm thực âm); giá trị $\beta$ tắt dần tới hạn ứng với bước nhảy này hội tụ nhanh nhất; động lượng quá lớn tạo đường xoắn ốc quanh điểm cực tiểu. Muốn đạt tốc độ tối ưu $\sqrt\kappa$ bằng $0.52$ cần bước nhảy lớn hơn $\eta_{\mathrm{HB}}$ của :eqref:`eq_mdl-opt-hb-tuning` – mức mà tại đó $\beta=0.05$ sẽ bị phân kỳ.](../img/mdl-opt-momentum-damping.svg)

<!--en:05b2d0a1-->
### Quy luật $\sqrt{\kappa}$

<!--en:dbe43576-->
Bây giờ chúng ta chứng minh rằng nếu chọn đúng cặp tham số $(\eta, \beta)$, mọi mode đều co lại với tốc độ giống hệt nhau là $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$. Với $\kappa = 10$, cặp tối ưu này là $\beta^\star \approx 0.27$ và $\eta_{\mathrm{HB}} \approx 0.23$, kéo hệ số co từ mức $0.82$ của hạ gradient xuống $0.52$ – đạt sáu chữ số chính xác chỉ sau $27$ bước thay vì $69$ bước. Đáng ngạc nhiên là toàn bộ kết quả này suy ra chỉ từ một nhận xét đại số duy nhất trên một mode đơn lẻ.

<!--en:9f2c41b3-->
**Mệnh đề (quả cầu nặng làm co mọi mode với tốc độ $\sqrt\beta$).** *Cho $0 < \beta < 1$. Trên $f(u) = \tfrac{\lambda}{2}u^2$, dãy lặp quả cầu nặng tuân theo $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$. Bất cứ khi nào $(1 - \sqrt\beta)^2 \le \eta\lambda \le (1 + \sqrt\beta)^2$, cả hai nghiệm của đa thức đặc trưng đều có mô-đun bằng $\sqrt\beta$, và $|u_k| \le C\,k\,\beta^{k/2}$ với mọi $k \ge 1$ cùng hằng số $C$ phụ thuộc vào $u_0$, $u_1$ và $\eta\lambda$. Nhân tử tuyến tính $k$ chỉ cần thiết tại đúng hai đầu mút của đoạn, nơi phương trình có nghiệm kép.*

<!--en:85b2d681-->
**Chứng minh.** Thay nghiệm thử $u_k = z^k$ vào hệ thức truy hồi rồi chia hai vế cho $z^{k-1}$, ta thu được phương trình đặc trưng

<!--en:07bb9106-->
Tích của hai nghiệm luôn bằng $\beta$. Chúng tạo thành một cặp số phức liên hợp bất cứ khi nào biệt thức $(1 + \beta - \eta\lambda)^2 - 4\beta$ âm, tức là khi $|1 + \beta - \eta\lambda| < 2\sqrt\beta$, biến đổi tương đương thành $(1 - \sqrt\beta)^2 < \eta\lambda < (1 + \sqrt\beta)^2$. Vì hai số phức liên hợp $z, \bar z$ thỏa mãn $|z|^2 = z\bar z = \beta$, cả hai nghiệm đều có mô-đun bằng đúng $\sqrt\beta$ bất kể giá trị $\lambda$, và nghiệm tổng quát $u_k = a z^k + b \bar z^k$ thỏa mãn $|u_k| \le (|a| + |b|)\beta^{k/2}$. Tại hai đầu mút của đoạn, biệt thức triệt tiêu cho nghiệm kép thực $(1 + \beta - \eta\lambda)/2 = \pm\sqrt\beta$. Một nghiệm kép $z$ sinh ra nghiệm tổng quát dạng $u_k = (a + bk)z^k$, giải thích sự xuất hiện của thừa số phụ $k$. $\blacksquare$

<!--en:035c2353-->
**Hệ quả (cách chọn tham số tối ưu).** Hãy đặt hai mode ở hai đầu phổ nằm khít vào hai đầu mút của đoạn nghiệm phức: $\eta\lambda_{\min} = (1 - \sqrt\beta)^2$ và $\eta\lambda_{\max} = (1 + \sqrt\beta)^2$. Khi đó mọi trị riêng trung gian đều lọt vào bên trong đoạn này, nên tất cả các mode đều có mô-đun nghiệm bằng $\sqrt\beta$. Khai căn hai đẳng thức cho ta $\sqrt{\eta\lambda_{\max}} - \sqrt{\eta\lambda_{\min}} = 2\sqrt\beta$ và $\sqrt{\eta\lambda_{\max}} + \sqrt{\eta\lambda_{\min}} = 2$. Giải phương trình thứ hai tìm $\eta$ và chia phương trình thứ nhất cho phương trình thứ hai cho ngay $\sqrt\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$. Như vậy với cách chỉnh tham số

<!--en:0d2ce7d5-->
phương pháp quả cầu nặng làm co mọi mode ở cùng tốc độ

<!--en:a3abe1f7-->
Hãy đặt công thức này cạnh :eqref:`eq_mdl-opt-optimal-step`: động lượng đã thay thế $\kappa$ bằng $\sqrt\kappa$, cắt giảm mạnh độ phức tạp vòng lặp từ $O(\kappa \log \tfrac1\epsilon)$ xuống còn $O(\sqrt{\kappa} \log \tfrac1\epsilon)$ :cite:`Polyak.1964`. Ở số bước hữu hạn $k$, nghiệm kép tại hai mode biên cộng thêm một chi phí phụ nhỏ bậc logarit: sai số tỷ lệ với $k\rho^k$, nên khi $\log(1/\rho) \approx 2/\sqrt\kappa$, điều kiện đạt ngưỡng chính xác $\epsilon$ dẫn tới phương trình $k \approx \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$ – tức quy luật tiệm cận cộng thêm số hạng hiệu chỉnh cỡ $\sqrt\kappa\log\kappa$.

<!--en:e297c5dc-->
:numref:`fig_mdl-opt-hb-eigenvalues` trực quan hóa chứng minh này tại $\kappa = 10$. Ở hình bên trái, mô-đun của nghiệm trội nằm phẳng ngang ở mức $\sqrt\beta$ trên toàn bộ đoạn nghiệm phức. Ở hình bên phải trên mặt phẳng phức, mọi cặp nghiệm của các mode đều nằm gọn trên đường tròn bán kính $\sqrt{\beta^\star} = 0.52$, trong khi các hệ số nhân thực của hạ gradient trải dài tới tận $\pm 0.82$. Nhờ cho phép các nghiệm tách rời khỏi trục thực để bước ra mặt phẳng phức, động lượng giúp mode cứng và mode thoải chia sẻ chung một mô-đun nhỏ thay vì bắt mode thoải phải lê bước ở tốc độ $1 - 2/\kappa$.

<!--en:edabf38e-->
Mệnh đề trên cũng giải thích chính xác tốc độ của cả ba quỹ đạo trong :numref:`fig_mdl-opt-momentum-damping`, nơi $\eta = 2/11$ đặt hai mode vào vị trí $\eta\lambda = 0.18$ và $1.82$. Tại $\beta = 0.85$, cả hai mode đều lọt hẳn vào trong đoạn nghiệm phức: tốc độ co bằng $\sqrt{0.85} = 0.92$, và các nghiệm phức tạo ra quỹ đạo xoắn vọt lố. Giá trị $\beta$ nhỏ nhất mà đoạn nghiệm phức của nó vẫn kịp ôm lấy mode chậm là $\beta = (1 - \sqrt{2/11})^2 \approx 0.33$, cho lựa chọn nhanh nhất ứng với cỡ bước này với tốc độ co $0.57$. Còn tại $\beta = 0.05$, đoạn nghiệm phức $[0.60, 1.50]$ bỏ lọt cả hai mode ra ngoài: mode chậm nhận nghiệm thực $0.81$, trong khi mode cứng nhận nghiệm thực âm làm lật dấu ở từng bước – kiểu dao động đan dấu mà một dao động tử vật lý thời gian liên tục không bao giờ tạo ra.

<!--en:60006109-->
![Quả cầu nặng với bộ tham số của :eqref:`eq_mdl-opt-hb-tuning` trên ví dụ $\kappa=10$. (a) Khi cố định $\beta$, mô-đun của nghiệm lớn hơn nằm phẳng ở mức $\sqrt\beta$ trên toàn miền nghiệm phức; cách chỉnh tối ưu đặt hai mode cực trị vào đúng hai mút của đoạn phẳng đó. (b) Trên mặt phẳng phức, mọi cặp nghiệm của các mode (gắn nhãn theo trị riêng $\lambda$) đều nằm trên đường tròn bán kính $\sqrt{\beta^\star}=0.52$, trong khi các hệ số của hạ gradient trải trên đoạn thực $[-0.82,0.82]$. Hai mode biên là nghiệm kép nên làm xuất hiện thừa số $k$ trong sai số.](../img/mdl-opt-hb-eigenvalues.svg)

<!--en:3134804e-->
Cần lưu ý rằng định lý $\sqrt\kappa$ cho quả cầu nặng chỉ đúng nghiêm ngặt trên hàm bậc hai. :citet:`Lessard.Recht.Packard.2016` đã dựng được một hàm một biến trơn và lồi mạnh mà trên đó phương pháp quả cầu nặng dùng bộ tham số ở :eqref:`eq_mdl-opt-hb-tuning` không hội tụ từ một số điểm khởi tạo, giam dãy điểm lặp vào một chu trình giới hạn tuần hoàn ổn định (Bài tập :exref:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`). Vì vậy, việc động lượng quả cầu nặng được sử dụng rộng rãi trong học sâu :cite:`Sutskever.Martens.Dahl.ea.2013` dựa trên bức tranh xấp xỉ bậc hai cục bộ và hiệu quả thực nghiệm hơn là một định lý hội tụ toàn cục.

<!--en:a3c89752-->
### Bước nhìn trước của Nesterov

<!--en:80323b27-->
Chỉ một sửa đổi nhỏ đã khôi phục hoàn toàn bảo đảm hội tụ toàn cục: đừng tính gradient tại vị trí đang đứng $\mathbf{x}_k$, mà hãy tính tại điểm nhìn trước $\mathbf{x}_k + \beta\,\mathbf{v}_k$ nơi đà động lượng sắp sửa đưa ta tới. **Gradient tăng tốc Nesterov** :cite:`Nesterov.1983` cập nhật theo quy tắc

<!--en:bfc4090c-->
Phép dịch điểm tính gradient ấy là khác biệt duy nhất so với quả cầu nặng. Về mặt trực giác, nếu đà quán tính sắp đẩy điểm lặp vọt qua điểm cực tiểu để leo ngược lên sườn bên kia, thì gradient đo tại điểm nhìn trước đã kịp trỏ ngược xuống dốc và rà phanh hãm lại *trước khi* cú vọt lố thực sự xảy ra.

<!--en:87987171-->
**Mệnh đề (Nesterov trên hàm bậc hai).** *Đặt $\kappa = L/\mu$. Với $\eta = 1/L$ và $\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$, mọi mode của hàm bậc hai có trị riêng thuộc đoạn $[\mu, L]$ đều có các nghiệm đặc trưng mang mô-đun không vượt quá $1 - 1/\sqrt\kappa$, với nghiệm kép đặt tại mode chậm $\lambda = \mu$. Hệ quả là sai số bị chặn bởi $C\,k\,(1 - 1/\sqrt\kappa)^k$.*

<!--en:2e92f57f-->
**Chứng minh.** Xét riêng một mode ứng với trị riêng $\lambda$, đặt $a = 1 - \eta\lambda \in [0, 1 - 1/\kappa]$. Phép cập nhật vận tốc trở thành $v_{k+1} = a\beta v_k - \eta\lambda u_k$, suy ra $u_{k+1} = a u_k + a\beta v_k$. Thay $v_k = u_k - u_{k-1}$ dẫn tới hệ thức truy hồi $u_{k+1} = (1 + \beta)a\,u_k - \beta a\,u_{k-1}$ có đa thức đặc trưng $z^2 - (1 + \beta)a\,z + \beta a$ mang biệt thức $a\,[(1 + \beta)^2 a - 4\beta]$. Với giá trị $\beta$ đã chọn, $(1 + \beta)^2 = 4\kappa/(\sqrt\kappa + 1)^2$. Tại mode chậm $a = (\kappa - 1)/\kappa$, biểu thức trong ngoặc vuông bằng $4(\kappa - 1)/(\sqrt\kappa + 1)^2 - 4\beta = 4\beta - 4\beta = 0$, sinh ra nghiệm kép tại $(1 + \beta)a/2 = (\sqrt\kappa - 1)/\sqrt\kappa = 1 - 1/\sqrt\kappa$. Mọi mode cứng hơn đều có $a$ nhỏ hơn, làm ngoặc vuông âm nghiêm ngặt và sinh ra cặp nghiệm phức (hoặc nghiệm bằng $0$ khi $a = 0$) có mô-đun $\sqrt{\beta a} < \sqrt{\beta(1 - 1/\kappa)} = 1 - 1/\sqrt\kappa$. $\blacksquare$

<!--en:82d7778b-->
Trên hàm bậc hai, hệ số co của Nesterov lần lượt bằng $0.684$ khi $\kappa = 10$, bằng $0.900$ khi $\kappa = 100$ và bằng $0.968$ khi $\kappa = 1000$ – chậm hơn đôi chút so với các mức $0.519$, $0.818$ và $0.939$ của quả cầu nặng, nhưng vẫn giữ trọn quy luật co giãn theo $\sqrt\kappa$. Điều then chốt là khác với quả cầu nặng, phương pháp Nesterov bảo toàn nguyên vẹn các cam kết hội tụ khi bước ra ngoài hàm bậc hai – kết quả mà ta trích dẫn không chứng minh :cite:`Nesterov.2018`. Trên mọi hàm $\mu$-lồi mạnh và $L$-trơn, phép cập nhật Nesterov dùng cùng hằng số $\beta$ ở trên thỏa mãn $f(\mathbf{x}_k) - f^\star \le C\,(1 - 1/\sqrt\kappa)^k$. (Hãy để ý thứ nguyên: bất đẳng thức này chặn độ hụt giá trị hàm $f - f^\star$ vốn tỷ lệ với bình phương khoảng cách, nên hệ số co ở đây tương ứng với bình phương mô-đun nghiệm trong mệnh đề bậc hai.) Trên các hàm lồi trơn không lồi mạnh, một lịch tăng dần $\beta_k \to 1$ đạt tốc độ $f(\mathbf{x}_k) - f^\star = O(1/k^2)$, vượt xa mức $O(1/k)$ của hạ gradient. Hơn thế nữa, không thuật toán nào có thể vượt qua tốc độ này trong trường hợp tổng quát: mọi phương pháp chỉ xây dựng điểm lặp từ tổ hợp các gradient trong quá khứ đều không thể đánh bại ngưỡng $O(1/k^2)$ hay quy luật $\sqrt\kappa$ trong trường hợp xấu nhất khi số chiều không gian đủ lớn so với số bước lặp :cite:`Nemirovski.Yudin.1983`. Bài tập :exref:`ex_mdl-gradient-based-optimization-first-order-lower-bound` kiến thiết tường minh hàm mục tiêu trường hợp xấu nhất chứng minh giới hạn cơ bản này.

<!--en:b3f46b77-->
Bây giờ chúng ta hãy kiểm chứng trực tiếp những con số vòng lặp đã nêu ở đầu mục. Trên $\mathrm{diag}(1, \kappa)$ khởi hành từ $(1, 1)$, việc thu được sáu chữ số chính xác sẽ tiêu tốn của hạ gradient khoảng $\tfrac{\kappa}{2}\log 10^6 \approx 6.9\,\kappa$ bước, và của quả cầu nặng nhỉnh hơn $6.9\sqrt\kappa$ bước một chút.

<!--en:e88f2e82-->
Bảng kết quả xác nhận từng dự đoán. Số bước của hạ gradient sau khi chia cho $\kappa$ giữ cố định ở mức $6.9$, chạm mốc $6{,}908$ vòng lặp tại $\kappa = 1000$, trong khi quả cầu nặng về đích chỉ sau $315$ bước. Hãy để ý rằng tỷ số $k/\sqrt\kappa$ của quả cầu nặng nhích nhẹ lên dần ($8.5$, $9.3$, $10.0$) do mỗi mode biên đều có nghiệm kép: ma trận lặp cỡ $2\times 2$ của nó tạo thành một khối Jordan – trị riêng bội nhưng chỉ có một vector riêng duy nhất (:numref:`subsec_mdl-jordan`) – nên lũy thừa bậc $k$ của ma trận làm xuất hiện thêm nhân tử $k$. Công thức dự báo tinh chỉnh $k \approx \tfrac{\sqrt\kappa}{2}(\log 10^6 + \log k)$ khớp rất sát ($8.6$, $9.2$, $9.8$), và tại $\kappa = 10^4$ quả cầu nặng cần $1{,}056$ bước ứng với tỷ số $10.6$ (Bài tập :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`). Con số $508$ vòng lặp của Nesterov tại $\kappa = 1000$ nằm gọn giữa hai phương pháp trên, phản ánh đúng tương quan giữa hệ số co $0.968$ của nó với $0.939$ của quả cầu nặng. Vì cả ba thuật toán đều chỉ tính đúng một gradient ở mỗi bước, toàn bộ gia tốc của động lượng hoàn toàn miễn phí về số lần tính gradient. Tuy vậy, $\sqrt\kappa$ cũng là giới hạn trần của những gì thông tin bậc nhất làm được: theo cận dưới bậc nhất, không phương pháp nào chỉ dựa vào các gradient quá khứ có thể vượt qua nó trong không gian nhiều chiều. Muốn xóa bỏ hoàn toàn sự phụ thuộc vào $\kappa$, ta bắt buộc phải chuyển sang những bước nhảy trực tiếp mô hình hóa độ cong (:numref:`sec_mdl-curvature-methods`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:f3afa704-->
Tính trơn giới hạn mức độ tin cậy của một bước gradient: trên một hàm mục tiêu $L$-trơn, sự giảm giá trị hàm được đảm bảo cho đến $\eta = 2/L$. Trên hàm bậc hai, cỡ bước cố định tốt nhất làm co sai số theo hệ số $(\kappa - 1)/(\kappa + 1)$ sau mỗi vòng lặp, buộc số bước phải tăng tuyến tính theo số điều kiện $\kappa$ vì tính ổn định bị chi phối bởi mode cứng nhất trong khi tốc độ tiến triển lại bị quyết định bởi mode phẳng nhất. Động lượng cân bằng mọi mode ở cùng một tốc độ co chung là $\sqrt\beta$, và hệ số đã tinh chỉnh $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ giúp cắt giảm số vòng lặp từ $O(\kappa)$ xuống $O(\sqrt\kappa)$ mà không tốn thêm chi phí tính gradient. Trên mạng nơ-ron, độ nhọn tăng lên chạm ngưỡng trần ổn định $2/\eta$ của cỡ bước đã chọn, một hiện tượng mà mô hình bậc hai chỉ giải thích được một phần. Ba câu hỏi vẫn còn bỏ ngỏ: bộ tối ưu hóa có thể đạt được gì khi mô hình hóa trực tiếp độ cong (:numref:`sec_mdl-curvature-methods`), khi nào một điểm dừng được đảm bảo là cực tiểu toàn cục (:numref:`sec_mdl-convexity`) và điều gì sẽ thay đổi khi gradient có nhiễu (:numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:2294243a-->
## Bài tập

<!--en:460959d6-->
1. **Hướng giảm tiền điều kiện.** Mệnh đề trong :numref:`subsec_mdl-descent-directions` đo độ dài của một hướng bằng chuẩn Euclid. Chọn một chuẩn khác sẽ tạo ra một hướng hạ dốc nhanh nhất khác.
    1. Hãy chứng minh rằng $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ là một hướng giảm với mọi ma trận xác định dương $\mathbf{P}$.
    1. Hãy đo độ dài bằng $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$. Hãy chứng minh rằng nghiệm cực tiểu hóa $\nabla f(\mathbf{x})^\top \mathbf{d}$ trên tập $\|\mathbf{d}\|_{\mathbf{P}} = 1$ tỷ lệ thuận với $-\mathbf{P}^{-1}\nabla f(\mathbf{x})$, đồng thời xác định ma trận $\mathbf{P}$ giúp thu lại hướng Newton $-\big(\nabla^2 f(\mathbf{x})\big)^{-1}\nabla f(\mathbf{x})$, chủ đề của :numref:`sec_mdl-curvature-methods`. Phép đổi biến $\mathbf{u} = \mathbf{P}^{1/2}\mathbf{d}$ sẽ đưa bài toán về trường hợp chuẩn Euclid.
   :exlabel:`ex_mdl-gradient-based-optimization-show-that-is-de`

<!--en:3a1f2474-->
1. [code] **Hằng số trơn.** Hằng số trơn $L$ trong :eqref:`eq_mdl-opt-smoothness` chặn độ cong của hàm $f$, và đối với hàm mất mát logistic, hằng số này có thể được tính trực tiếp từ dữ liệu.
    1. Giả sử $f$ khả vi liên tục cấp hai và $L$-trơn. Hãy chứng minh rằng $\|\nabla^2 f(\mathbf{x})\,\mathbf{v}\| \le L\,\|\mathbf{v}\|$ với mọi $\mathbf{x}$ và $\mathbf{v}$, từ đó suy ra mọi trị riêng của ma trận Hesse đều nằm trong đoạn $[-L, L]$. Kết quả này thiết lập chiều đảo của quan hệ tương đương được nêu sau :eqref:`eq_mdl-opt-smoothness`.
    1. Hãy xét hàm

       $$
       f(\mathbf{w}) = \frac1n \sum_{i=1}^n \log\big(1 + \exp(-y_i\, \mathbf{x}_i^\top \mathbf{w})\big) + \frac{\nu}{2}\|\mathbf{w}\|^2
       $$

       với các nhãn $y_i = \pm 1$ và $\nu = 0.1$ – đây là hàm `loss` mà ta sẽ dùng trong ô dữ liệu của :numref:`subsec_mdl-why-not-newton`, trong đó $\mathbf{x}_i^\top$ là hàng thứ $i$ của ma trận $\mathbf{X} \in \mathbb{R}^{n \times d}$ (với $n = 200$, $d = 5$ gồm các phần tử phân phối Gauss chuẩn độc lập). Hãy chứng minh rằng $L = \lambda_{\max}(\mathbf{X}^\top \mathbf{X})/(4n) + \nu$ là một hằng số trơn hợp lệ và ma trận Hesse đạt tới cận này tại $\mathbf{w} = \mathbf{0}$.
    1. Hãy tính giá trị $L$ này cho ma trận $\mathbf{X}$ cỡ $200 \times 5$ gồm các phần tử phân phối Gauss chuẩn và các nhãn $y_i \in \{\pm 1\}$ được lấy mẫu theo $P(y_i = 1) = 1/(1 + \exp(-\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}}))$ với $\mathbf{w}_{\mathrm{true}} = (1, -2, 1.5, 0, 2)$. Kết quả thu được luôn xấp xỉ $0.4$ trong mọi lần lấy mẫu; hãy giải thích lý do bằng cách sử dụng xấp xỉ $\lambda_{\max}(\mathbf{X}^\top\mathbf{X})/n \approx (1 + \sqrt{d/n})^2$ cho các phần tử phân phối Gauss chuẩn. Hãy đếm số bước mà $\eta = 0.5$ (cỡ bước tham chiếu) và $\eta = 1/L$ lần lượt cần khi xuất phát từ $\mathbf{w} = \mathbf{0}$ để đạt $\|\nabla f(\mathbf{w})\| \le 10^{-10}$. Cỡ bước nào hội tụ nhanh hơn, và liệu $\eta = 0.5$ có nằm dưới ngưỡng $2/L$ không?
   :exlabel:`ex_mdl-gradient-based-optimization-smoothness-constants`

<!--en:93c3beac-->
1. [code] **Gọt gradient trên hàm bậc bốn.** Hãy xét $f(x) = \tfrac14 x^4$ và phép cập nhật có gọt gradient $x \leftarrow x - \eta \min(1, c/|g|)\, g$ với $g = x^3$.
    1. Hãy chứng minh rằng $3x^2 \le 4 + |x|^3$ với mọi $x$, dấu bằng xảy ra tại $|x| = 2$, để suy ra $f$ thỏa mãn :eqref:`eq_mdl-opt-relaxed-smoothness` với $L_0 = 4$ và $L_1 = 1$. Hãy chứng minh thêm rằng không có giá trị $L_0$ nào thỏa mãn khi $L_1 = 0$.
    1. Hãy chạy phép cập nhật có gọt gradient từ $x_0 = 3$ với $\eta = 0.3$ và $c = 1$, tức cỡ bước mà tại đó vòng lặp không gọt đã vọt lên tới $6.5 \times 10^{103}$ chỉ sau sáu bước. Có bao nhiêu bước bị gọt, và mỗi bước đó dịch chuyển $x$ đi một đoạn bao xa?
    1. Hãy chứng minh rằng phép cập nhật có gọt gradient làm giảm $|x|$ ở mọi bước, từ mọi điểm khởi đầu $x_0 \neq 0$, bất cứ khi nào $\eta\, c^{2/3} < 2$. Hãy xét riêng trường hợp bị gọt $|x| > c^{1/3}$ và trường hợp không bị gọt. Tại sao không một cỡ bước cố định nào khi không gọt gradient lại có được tính chất này?
   :exlabel:`ex_mdl-gradient-based-optimization-relaxed-smoothness`

<!--en:b1602e0b-->
1. **Hạ dốc nhanh nhất theo các chuẩn khác.** ● Ý :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b đo độ dài bằng chuẩn $\|\cdot\|_{\mathbf{P}}$ cảm sinh từ một tích vô hướng. Các chuẩn không xuất phát từ tích vô hướng sẽ tạo ra những hướng dốc nhất có dạng rất khác.
    1. Hãy tìm các nghiệm cực tiểu hóa $\nabla f(\mathbf{x})^\top \mathbf{d}$ trên tập $\|\mathbf{d}\|_\infty = 1$ và trên tập $\|\mathbf{d}\|_1 = 1$ cùng với độ dốc cực tiểu tương ứng, đồng thời nêu điều kiện để mỗi nghiệm cực tiểu là duy nhất.
    1. Giả sử tham số là một ma trận có gradient $\mathbf{G}$ với phân tích SVD rút gọn $\mathbf{G} = \mathbf{U}\, \mathrm{diag}(\sigma_i)\, \mathbf{V}^\top$, độ dốc theo hướng của $\mathbf{D}$ là $\operatorname{tr}(\mathbf{G}^\top \mathbf{D})$ và độ dài được đo bằng chuẩn phổ $\|\mathbf{D}\|_2$. Hãy chứng minh rằng độ dốc cực tiểu trên tập $\|\mathbf{D}\|_2 \le 1$ bằng $-\sum_i \sigma_i$, đạt được tại $\mathbf{D} = -\mathbf{U} \mathbf{V}^\top$ – nhân tử cực mà thuật toán Muon áp dụng lên ma trận động lượng của nó (:numref:`sec_muon`). Viết $\operatorname{tr}(\mathbf{G}^\top \mathbf{D}) = \sum_i \sigma_i\, \mathbf{u}_i^\top \mathbf{D}\, \mathbf{v}_i$ là bước khởi đầu hữu ích. Đây là góc nhìn hạ dốc nhanh nhất của :citet:`Bernstein.Newhouse.2024`.
   :exlabel:`ex_mdl-gradient-based-optimization-steepest-other-norms`

<!--en:a6a20331-->
1. [code] **Phương pháp quả cầu nặng: nghiệm kép và thừa số $k$.** ● Hãy áp dụng phương pháp quả cầu nặng ở :eqref:`eq_mdl-opt-heavy-ball` cho hàm $f(u) = \tfrac{\lambda}{2} u^2$.
    1. Hãy biểu diễn một vòng lặp dưới dạng ánh xạ tuyến tính trên trạng thái $(u_k, u_{k-1})$ và chứng minh rằng đa thức đặc trưng của ma trận cỡ $2 \times 2$ tương ứng chính là :eqref:`eq_mdl-opt-hb-char-poly`.
    1. Với cách chọn tham số ở :eqref:`eq_mdl-opt-hb-tuning`, hai mode biên có các trị riêng kép là $\sqrt{\beta^\star}$ và $-\sqrt{\beta^\star}$. Hãy chứng minh rằng khi đó ma trận chỉ có duy nhất một vector riêng, và lũy thừa bậc $k$ của khối Jordan $\left(\begin{smallmatrix}\rho&1\\0&\rho\end{smallmatrix}\right)$ có phần tử nằm phía trên đường chéo chính bằng $k\rho^{k-1}$.
    1. Với $\|\mathbf{e}_k\| \approx k\rho^k$ và $\log(1/\rho) \approx 2/\sqrt\kappa$, hãy giải số phương trình $k = \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$ cho $\epsilon = 10^{-6}$ và $\kappa \in \{10, 100, 1000\}$, rồi so sánh tỷ số $k/\sqrt\kappa$ với các giá trị $8.5$, $9.3$ và $10.0$ trong cột của ô mã động lượng.
    1. Hãy chạy phương pháp quả cầu nặng trong ô mã động lượng tại $\kappa = 10^4$ và so sánh số bước thực tế với dự đoán của bạn. Hãy giải thích tại sao tỷ số $k/\sqrt\kappa$ không bao giờ hội tụ về một hằng số khi $\kappa$ tăng.
   :exlabel:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`

<!--en:743268cd-->
1. [code] **Phương pháp quả cầu nặng ngoài phạm vi hàm bậc hai.** ● :citet:`Lessard.Recht.Packard.2016` định nghĩa một hàm một chiều thông qua gradient của nó:

   $$
   \nabla f(x) = \begin{cases} 25x, & x < 1, \\ x + 24, & 1 \le x < 2, \\ 25x - 24, & x \ge 2. \end{cases}
   $$

    1. Hãy chứng minh rằng $f$ là hàm $\mu$-lồi mạnh với $\mu = 1$ và $L$-trơn với $L = 25$.
    1. Hãy chạy phương pháp quả cầu nặng với bộ tham số ở :eqref:`eq_mdl-opt-hb-tuning` trong $300$ bước từ $x_0 = 3.3$ với vận tốc ban đầu bằng không, đồng thời chạy phương pháp Nesterov ở :eqref:`eq_mdl-opt-nesterov` với $\eta = 1/L$ và $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ từ cùng điểm xuất phát, trong đó $\kappa = L/\mu$. Hãy vẽ đồ thị $x_k$ theo $k$ cho cả hai phương pháp.
    1. Các điểm lặp của phương pháp quả cầu nặng tiến dần tới một chu trình chu kỳ ba đi qua đoạn $x < 1$ hai lần và đoạn $x \ge 2$ một lần. Hãy biểu diễn phép cập nhật quả cầu nặng qua các đoạn này thành một hệ phương trình tuyến tính cho ba điểm của chu trình, giải hệ đó và so sánh nghiệm tìm được với kết quả mô phỏng.
    1. Hãy lặp lại phép chạy quả cầu nặng từ một lưới các điểm khởi đầu trên đoạn $[-6, 6]$ và cho biết tỷ lệ điểm rơi vào chu trình trên. Mỗi đoạn của $f$ đều là một hàm bậc hai có độ cong nằm trong $[\mu, L]$; tại sao phân tích theo từng mode đằng sau :eqref:`eq_mdl-opt-hb-rate` lại không áp dụng được cho hàm $f$?
   :exlabel:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`

<!--en:f6efc0e8-->
1. [code] **Cận dưới cho các phương pháp bậc nhất.** ● Bài toán này thiết lập phần $O(1/k^2)$ trong cận của :citet:`Nemirovski.Yudin.1983` được trích dẫn tại :numref:`subsec_mdl-momentum-acceleration` (trường hợp hàm lồi và trơn), theo cách dựng của :citet:`Nesterov.2018`. Ở đây, một phương pháp bậc nhất là bất kỳ thuật toán nào có các điểm lặp thỏa mãn $\mathbf{x}_k \in \mathbf{x}_0 + \mathrm{span}\{\nabla f(\mathbf{x}_0), \ldots, \nabla f(\mathbf{x}_{k-1})\}$; ta chọn $\mathbf{x}_0 = \mathbf{0}$. Với $p \le d$, gọi $\mathbf{A}_p \in \mathbb{R}^{d \times d}$ là ma trận bằng không ngoại trừ khối đầu kích thước $p \times p$ là ma trận ba đường chéo có giá trị $2$ trên đường chéo chính và $-1$ trên hai đường chéo phụ, rồi định nghĩa

   $$
   f_p(\mathbf{x}) = \frac{L}{4} \left( \tfrac12\, \mathbf{x}^\top \mathbf{A}_p\, \mathbf{x} - x_1 \right).
   $$

    1. Hãy chứng minh rằng $f_p$ lồi và $L$-trơn.
    1. Hãy chứng minh rằng nếu $\mathbf{x}$ chỉ khác không trên $j$ tọa độ đầu tiên thì $\nabla f_p(\mathbf{x})$ chỉ khác không trên $j + 1$ tọa độ đầu tiên. Từ đó suy ra điểm lặp thứ $k$ của mọi phương pháp bậc nhất chỉ khác không trên $k$ tọa độ đầu tiên.
    1. Hãy chứng minh rằng điểm cực tiểu của $f_p$ có các phần tử $x_i^\star = 1 - i/(p+1)$ với $i \le p$ và bằng không ở các tọa độ còn lại, giá trị cực tiểu bằng $-\frac{L}{8}\big(1 - \frac{1}{p+1}\big)$, đồng thời $\|\mathbf{x}^\star\|^2 \le (p+1)/3$.
    1. Giả sử $2k + 1 \le d$. Hai hàm $f_{2k+1}$ và $f_k$ trùng nhau trên mọi vector chỉ khác không ở $k$ tọa độ đầu tiên. Hãy dùng nhận xét này để chứng minh rằng mọi phương pháp bậc nhất khi áp dụng cho $f_{2k+1}$, với $\mathbf{x}^\star$ là điểm cực tiểu của $f_{2k+1}$, đều thỏa mãn

       $$
       f_{2k+1}(\mathbf{x}_k) - \min f_{2k+1} \;\ge\; \frac{3L\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{32\,(k+1)^2}.
       $$

       Vì cách dựng này đòi hỏi $d \ge 2k + 1$, cận dưới trên chi phối khoảng $d/2$ vòng lặp đầu tiên. Với số chiều cố định, các quá trình chạy dài hạn về mặt tiệm cận có thể đạt kết quả tốt hơn, nhưng đối với mạng nơ-ron có $d$ lên tới hàng triệu thì ràng buộc này hầu như không bao giờ gây cản trở.
    1. Với $k \in \{5, 10, 25, 50, 100, 200, 400\}$, hãy chạy $k$ bước hạ gradient với $\eta = 1/L$ và cập nhật Nesterov ở :eqref:`eq_mdl-opt-nesterov` với $\eta = 1/L$ cùng $\beta_j = (j-1)/(j+2)$ tại bước $j = 1, 2, \ldots$ trên hàm $f_{2k+1}$ có $d = 2k + 1$, rồi chia mỗi độ lệch dưới tối ưu cho cận dưới nói trên. Tỷ số của phương pháp nào vẫn bị chặn khi $k$ tăng?
   :exlabel:`ex_mdl-gradient-based-optimization-first-order-lower-bound`

<!--en:c7a7842b-->
1. [code] **Ngưỡng rìa ổn định khi có động lượng.** ●● :citet:`Cohen.Kaur.Li.ea.2021` cho thấy khi bổ sung động lượng, độ nhọn sẽ ổn định quanh một ngưỡng khác với $2/\eta$.
    1. Hãy sử dụng ma trận lặp từ ý :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`a để chứng minh rằng phương pháp quả cầu nặng ở :eqref:`eq_mdl-opt-heavy-ball` trên hàm $f(x) = \tfrac{\lambda}{2} x^2$ với $0 \le \beta < 1$ hội tụ khi và chỉ khi $0 < \eta\lambda < 2 + 2\beta$. Hãy thiết lập khoảng ổn định tương ứng cho phép cập nhật Nesterov ở :eqref:`eq_mdl-opt-nesterov`.
    1. Hãy sửa đổi thí nghiệm ngưỡng rìa ổn định trong :numref:`subsec_gd-edge-of-stability` để huấn luyện bằng phương pháp quả cầu nặng và phép cập nhật Nesterov với $\beta \in \{0.25, 0.5\}$, trong đó ở mỗi lần chạy hãy chọn một cỡ bước sao cho ngưỡng dự đoán nằm trong khoảng từ $5$ đến $12$. Hãy theo dõi độ nhọn so với cả $2/\eta$ lẫn ngưỡng bạn tìm được ở câu (a).
    1. Độ nhọn ổn định quanh ngưỡng nào? Điều này mang lại hàm ý gì cho việc chọn $\eta$ dựa trên độ nhọn đo tại thời điểm khởi tạo khi huấn luyện có động lượng?
   :exlabel:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`

<!--en:5e70b3c6-->
[Thảo luận](https://d2l.discourse.group/t/36828)

<!--en:5b12aebe-->
Hạ gradient và độ cong<br>**hạ dốc nhanh nhất · tính L-trơn · bổ đề giảm · số điều kiện · động lượng quả cầu nặng và Nesterov**

<!--en:8adc0246-->
::: {.slide title="Một hướng xuống dốc, ba độ dài bước nhảy"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:9d674010-->
Trên $f(x, y) = \tfrac12(x^2 + 10y^2)$ từ $\mathbf{x}_0 = (2, 1)$ ($f = 7, \nabla f = (2, 10)$), $-\nabla f$ ấn định hướng đi còn $\eta$ quyết định độ dài bước nhảy:

<!--en:f335525c-->
- **Quá rụt rè ($\eta = 0.01$):** Nhích tới $(1.98, 0.90)$ với $f = 6.01$ – an toàn nhưng cực kỳ chậm chạp.

<!--en:54bcab67-->
- **Vừa khít ($\eta = 0.10 = 1/L$):** Triệt tiêu ngay mode dốc theo trục $y$ sau một bước ($f = 1.62$), trong khi mode thoải theo trục $x$ co dần $0.9\times$ mỗi bước.

<!--en:d07795f0-->
- **Quá liều lĩnh ($\eta = 0.25 > 2/L$):** Vọt lố qua vách dốc sang $(1.50, -1.50)$ ($f = 12.38$) và phân kỳ.

<!--en:785823e8-->
::: {.slide title="Mô hình Taylor bậc nhất và các hướng giảm"}

<!--en:1558a39d-->
[Hạ dốc nhanh nhất]{.kicker}

<!--en:4ad15dd3-->
Khai triển $f$ quanh $\mathbf{x}$ dọc theo vector đơn vị $\|\mathbf{d}\| = 1$ với bước nhỏ $\eta > 0$:

<!--en:b83b23ef-->
- **Nửa không gian hướng giảm:** Mọi hướng có $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$ đều làm giảm $f$ khi $\eta > 0$ đủ nhỏ.

<!--en:0a446eeb-->
- **Tối ưu Cauchy–Schwarz:** $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|$, đạt dấu bằng duy nhất tại $\mathbf{d}^\star = -\nabla f(\mathbf{x}) / \|\nabla f(\mathbf{x})\|$.

<!--en:295b0f85-->
::: {.slide title="So sánh độ dốc theo hướng trên bước nhảy hữu hạn"}

<!--en:1558a39d-2-->
[Hạ dốc nhanh nhất]{.kicker}

<!--en:d5a70980-->
Trên $f(x, y) = \tfrac12(x^2 + 10y^2)$ tại $(2, 1)$, vector âm gradient chuẩn hóa là $(-0.196, -0.981)$ có độ dốc theo hướng $-\|\nabla f\| = -10.198$. Trên bước ngắn $\eta = 0.01$, độ giảm mất mát thực tế bám sát $\eta \nabla f^\top \mathbf{d}$ trong phạm vi $1\%$:

<!--en:03f82dcf-->
Chỉ riêng tính khả vi mới bảo đảm giảm cho những bước *vô cùng bé*. Muốn chứng nhận một cỡ bước hữu hạn $\eta > 0$, ta bắt buộc phải chặn tốc độ thay đổi của bản thân gradient dọc theo bước đi.

<!--en:134dbb59-->
::: {.slide title="Tính L-trơn và cận trên bậc hai toàn cục"}

<!--en:b16fe7c7-->
[Độ trơn]{.kicker}

<!--en:622308cc-->
Hàm khả vi $f$ được gọi là **$L$-trơn** nếu gradient của nó liên tục $L$-Lipschitz ($\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$):

<!--en:65229589-->
- **Tiêu chuẩn qua ma trận Hesse:** Với hàm lớp $C^2$, tính $L$-trơn tương đương việc mọi trị riêng của $\nabla^2 f(\mathbf{x})$ đều nằm trong $[-L, L]$.

<!--en:fa0b58ec-->
- **Bảo đảm hình học:** Đồ thị của $f$ không bao giờ nhô lên trên mặt phẳng tiếp diện quá parabol đẳng hướng $\tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$.

<!--en:f63f3e6b-->
::: {.slide title="Bổ đề giảm và trần cỡ bước 2/L"}

<!--en:b16fe7c7-2-->
[Độ trơn]{.kicker}

<!--en:32fa87b0-->
Thay phép cập nhật hạ gradient $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\mathbf{g}_k$ (với $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$) vào trần bậc hai đem lại **bổ đề giảm**:

<!--en:52f4830a-->
- **Lợi ích tuyến tính so với phạt độ cong:** Mức giảm bậc nhất $-\eta\|\mathbf{g}_k\|^2$ chiếm ưu thế khi $\eta$ nhỏ, trong khi lượng phạt độ cong xấu nhất $+\tfrac{L}{2}\eta^2\|\mathbf{g}_k\|^2$ tăng bậc hai theo $\eta$.

<!--en:d348b669-->
- **Cửa sổ giảm nghiêm ngặt:** Thừa số $\eta(1 - L\eta/2)$ dương nghiêm ngặt khi và chỉ khi $0 < \eta < 2/L$. Tại $\eta = 2/L$, phần giảm tuyến tính và lượng phạt độ cong triệt tiêu nhau hoàn toàn.

<!--en:f670969c-->
- **Bước tối ưu cho trường hợp xấu nhất:** Cực tiểu hóa trần bậc hai chọn ra $\eta = 1/L$, chứng nhận mức giảm mỗi bước tối thiểu đạt $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$.

<!--en:3cb4d066-->
::: {.slide title="Minh họa cận trên bậc hai dọc theo bước nhảy"}

<!--en:b16fe7c7-3-->
[Độ trơn]{.kicker}

<!--en:9803d732-->
Trên $f(x,y) = \tfrac12(x^2 + 10y^2)$ từ $(2, 1)$, ta có $L = 10$ và $\|\mathbf{g}_0\|^2 = 104$:

<!--en:f4683ca5-->
- Tại $\eta = 1/L = 0.1$, đường trần bảo đảm $f \le 1.8$ và bước thực tế đạt $1.62$.

<!--en:91263d23-->
- Vượt quá $2/L = 0.2$, đường trần vượt lên trên $f(\mathbf{x}_0) = 7$, và tại $\eta = 0.25$ giá trị mất mát thực tế tăng lên $12.375$.

<!--en:d608d0b7-->
::: {.slide title="Tìm điểm dừng khi không có tính lồi"}

<!--en:1f829d82-->
[Bảo đảm trên hàm không lồi]{.kicker}

<!--en:1b650644-->
Ngay cả trên bề mặt không lồi, chỉ riêng bổ đề giảm đã ngăn không cho chuẩn gradient giữ mức lớn mãi mãi một khi $f$ bị chặn dưới bởi $f_{\mathrm{low}}$:

<!--en:f6d74da4-->
- **Tổng rút gọn các mức giảm từng bước:** Tại $\eta = 1/L$, viết lại bổ đề giảm thành $\|\mathbf{g}_k\|^2 \le 2L\big(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1})\big)$ rồi lấy tổng qua $k = 0, \ldots, K-1$:
  $$\sum_{k=0}^{K-1} \|\nabla f(\mathbf{x}_k)\|^2 \le 2L\big(f(\mathbf{x}_0) - f(\mathbf{x}_K)\big) \le 2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)$$

<!--en:0f81be53-->
- **Tốc độ hội tụ dưới tuyến tính về điểm dừng:** Vì giá trị nhỏ nhất qua $K$ bước không vượt quá trung bình cộng,
  $$\min_{0 \le k < K} \|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)}{K}$$

<!--en:e7121176-->
Trong $K$ điểm lặp đầu tiên, luôn có ít nhất một điểm đạt chuẩn gradient $\|\nabla f(\mathbf{x}_k)\| = O(1/\sqrt{K})$, chỉ cần giả thiết $L$-trơn và hàm mục tiêu bị chặn dưới.

<!--en:164aba61-->
::: {.slide title="Vì sao điểm dừng không bảo đảm là điểm cực tiểu"}

<!--en:4585c242-->
[Cạm bẫy không lồi]{.kicker}

<!--en:877ea37d-->
Khi thiếu tính lồi, phương trình $\nabla f(\mathbf{x}) = \mathbf{0}$ không phân biệt được điểm cực tiểu với điểm yên ngựa:

<!--en:3287f79a-->
- **Bẫy yên ngựa:** $f(x, y) = \tfrac12 x^2 + \cos y$ bị chặn dưới bởi $-1$ và $1$-trơn toàn cục ($\nabla^2 f = \mathrm{diag}(1, -\cos y)$).

<!--en:da125a4d-->
- **Dừng hẳn sau một bước:** Từ $(1, 0)$ với $\eta = 1/L = 1$, hạ gradient nhảy thẳng tới $(0, 0)$ nơi $\nabla f(0, 0) = \mathbf{0}$.

<!--en:8f60dbb2-->
- **Mắc kẹt dưới tối ưu:** GD đứng yên vĩnh viễn tại yên ngựa $f(0, 0) = +1$, cao hơn hai đơn vị so với cực tiểu toàn cục $f(0, \pi) = -1$.

<!--en:0e41449b-->
- **Tai nạn có độ đo không:** Chỉ những điểm đầu nằm đúng trên đường $y = 0$ mới dừng ở đây; từ bất kỳ độ lệch nhỏ $y_0 \neq 0$ nào, GD đều thoát ra tới cực tiểu.

<!--en:aa97340c-->
::: {.slide title="Tìm kiếm theo tia quay lui và quy tắc Armijo"}

<!--en:f4b57e7c-->
[Cỡ bước thích nghi]{.kicker}

<!--en:a65dfbd5-->
Khi chưa biết $L$ hoặc độ cong thay đổi cục bộ (chẳng hạn $f(x) = \tfrac14 x^4$), **tìm kiếm theo tia quay lui** chia đôi bước thử $\eta \leftarrow \eta/2$ cho tới khi thỏa mãn điều kiện Armijo ($c \in (0, 1)$):

<!--en:510cf596-->
- **Mức giảm đủ:** Chấp nhận $\eta$ ngay khi độ giảm mất mát thực tế đạt tối thiểu tỷ lệ $c$ của mức giảm Taylor tuyến tính.

<!--en:3554e19a-->
- **Tự động dừng:** Bảo đảm vượt qua kiểm tra ngay khi $\eta \le 2(1-c)/L_{\mathrm{loc}}$, trả về $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$ mà không cần biết $L_{\mathrm{loc}}$.

<!--en:5397076d-->
::: {.slide title="Tìm kiếm quay lui so với bước cố định trên mặt chảo bậc bốn"}

<!--en:f4b57e7c-2-->
[Cỡ bước thích nghi]{.kicker}

<!--en:9d711c29-->
Trên $f(x) = \tfrac14 x^4$ từ $x_0 = 3$ với $c = \tfrac12$, phép cập nhật $x \mapsto x(1 - \eta x^2)$ làm co $|x|$ khi và chỉ khi $\eta x_0^2 < 2$ ($\eta < 2/9 \approx 0.22$), trong khi độ cong cục bộ tại $x_0 = 3$ lên tới $f''(3) = 27$:

<!--en:86185a52-->
Bước cố định $\eta = 0.3$ (an toàn khi gần gốc) bùng nổ lên $6.5 \times 10^{103}$ sau $6$ bước khi đi từ $x_0 = 3$. Ngược lại, phép quay lui khởi đầu ở $\eta = 0.031 < 1/27$ rồi tự động nhân đôi dần $\eta$ khi điểm lặp tiến vào vùng phẳng hơn quanh điểm không.

<!--en:46e40197-->
::: {.slide title="Mô hình bậc hai và số điều kiện"}

<!--en:d5f2d7c0-->
[Hình học bậc hai]{.kicker}

<!--en:2ce7919d-->
Ở lân cận mọi điểm cực tiểu cục bộ ngặt $\mathbf{x}^\star$ có ma trận Hesse xác định dương $\mathbf{A} = \nabla^2 f(\mathbf{x}^\star) \succ \mathbf{0}$, tịnh tiến $\mathbf{x}^\star$ về gốc tọa độ cho ta mô hình bậc hai chính tắc:

<!--en:c5c1f4de-->
- **Phổ trị riêng:** $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max} = L$.

<!--en:5d5cf9bd-->
- **Số điều kiện:** $\kappa = \lambda_{\max} / \lambda_{\min} \ge 1$ đo tỷ số giữa độ cong dốc nhất và thoải nhất ($\kappa = 10$ trên mặt chảo nhẹ đầu bài, $\kappa = 1000$ trên bài toán chuẩn của chương).

<!--en:7a6770fd-->
::: {.slide title="Tách phổ thành các hệ thức truy hồi vô hướng"}

<!--en:d5f2d7c0-2-->
[Hình học bậc hai]{.kicker}

<!--en:b3282647-->
Vì $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$, hạ gradient tác động toán tử tuyến tính $\mathbf{x}_{k+1} = (\mathbf{I} - \eta\mathbf{A})\mathbf{x}_k$. Khai triển $\mathbf{x}_k$ trong cơ sở riêng trực chuẩn của $\mathbf{A}$ với các tọa độ $u_i^{(k)}$ giúp tách rời hoàn toàn $d$ biến số:

<!--en:655459b9-->
- **Trần ổn định chính xác:** Mọi mode đều co lại khi và chỉ khi $|1 - \eta\lambda_i| < 1$ với mọi $i$, tức đòi hỏi $0 < \eta < 2/\lambda_{\max} = 2/L$. Như vậy ngưỡng đủ $2/L$ của bổ đề giảm đồng thời là *điều kiện cần nghiêm ngặt* trên hàm bậc hai.

<!--en:380f7444-->
- **Bán kính phổ quyết định tốc độ:** Chuẩn sai số trường hợp xấu nhất tắt dần theo $\rho(\eta)^k$, trong đó $\rho(\eta) = \max_i |1 - \eta\lambda_i| = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$ hoàn toàn do hai trị riêng ở hai đầu mút quyết định.

<!--en:c47d427b-->
::: {.slide title="Quét cỡ bước qua giới hạn ổn định"}

<!--en:d5f2d7c0-3-->
[Hình học bậc hai]{.kicker}

<!--en:2d4d976f-->
Trên $\mathbf{A} = \mathrm{diag}(1, 10)$ từ $\mathbf{x}_0 = (1, 1)$, trần ổn định bằng $2/\lambda_{\max} = 0.20$:

<!--en:0f2f8d0d-->
- Tại $\eta = 0.10 = 1/L$, mode cứng biến mất sau $1$ bước ($1 - 10\eta = 0$), nhưng mode chậm chỉ bò với hệ số $1 - \eta = 0.90$.

<!--en:7acf753a-->
- Tại $\eta = 2/11 \approx 0.182$, cả hai mode cùng co theo độ lớn $9/11 \approx 0.818$ ($+9/11$ và $-9/11$), cắt giảm sai số sau $60$ bước đi hai bậc độ lớn.

<!--en:e19e9cb5-->
::: {.slide title="Bước cố định tối ưu cân bằng hai mode cực trị"}

<!--en:d5f2d7c0-4-->
[Hình học bậc hai]{.kicker}

<!--en:d1d8cfda-->
Vì hàm $\lambda \mapsto |1 - \eta\lambda|$ có hình chữ V trên đoạn $[\lambda_{\min}, \lambda_{\max}]$, bán kính phổ $\rho(\eta)$ đạt cực tiểu khi san bằng độ lớn hệ số co ở hai đầu mút:

<!--en:e2cebd80-->
- **Tốc độ co tối ưu:**
  $$\rho(\eta^\star) = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$$

<!--en:2f34e9ee-->
- **Độ phức tạp vòng lặp tuyến tính:** Để đạt $\|\mathbf{x}_k\| \le \epsilon\|\mathbf{x}_0\|$ cần $k \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ bước ($69$ bước khi $\kappa=10$, $6{,}908$ bước khi $\kappa=1000$).

<!--en:db51c521-->
::: {.slide title="Huấn luyện mạng nơ-ron tại ngưỡng rìa ổn định"}

<!--en:1977ae3e-->
[Động lực học học sâu]{.kicker}

<!--en:db920d74-->
- **Tăng dần độ nhọn:** Khi chạy GD toàn batch trên mạng sâu, độ nhọn lớn nhất của ma trận Hesse $\lambda_{\max}(\nabla^2 f(\mathbf{x}_k))$ leo dần lên cho tới khi chạm giới hạn ổn định $2/\eta$ rồi dao động quanh ngưỡng đó.

<!--en:87430ab3-->
- **Vì sao xuất hiện gai mất mát:** Khi $\lambda_{\max} > 2/\eta$, hệ số nhân của mode đầu bảng $1 - \eta\lambda_{\max} < -1$ gây dao động đan dấu với biên độ tăng dần.

<!--en:995af7ff-->
- **Tự ổn định nhờ bậc cao:** Các số hạng Taylor bậc ba ghép dao động đan dấu với biến thiên độ cong, lái điểm lặp trôi sang các vùng phẳng hơn nơi $\lambda_{\max} \approx 2/\eta$.

<!--en:d5878e84-->
::: {.slide title="Tính lồi nâng cấp bảo đảm hội tụ như thế nào"}

<!--en:612a075e-->
[Phân cấp tốc độ hội tụ]{.kicker}

<!--en:94274138-->
Bổ sung các giả thiết cấu trúc lên $f$ nâng cấp hạ gradient ($\eta = 1/L$) từ tìm điểm dừng cục bộ lên tối ưu toàn cục và hội tụ cấp số nhân:

<!--en:7b13f436-->
| Lớp hàm mục tiêu | Giả thiết toán học | Tốc độ bảo đảm tại $\eta = 1/L$ | Số bước đạt độ chính xác $\epsilon$ |

<!--en:c1468507-->
| **Trơn không lồi** | $\nabla f$ là $L$-Lipschitz, $f \ge f_{\mathrm{low}}$ | $\min_{k < K}\|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L(f_0 - f_{\mathrm{low}})}{K}$ | $O(1/\epsilon^2)$ để đạt $\|\nabla f\| \le \epsilon$ |

<!--en:b5cf2347-->
| **Lồi trơn** | $L$-trơn và $\nabla^2 f(\mathbf{x}) \succeq \mathbf{0}$ | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | $O(1/\epsilon)$ để đạt $f - f^\star \le \epsilon$ |

<!--en:71e414ea-->
| **Lồi mạnh** | $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$ ($\kappa = L/\mu$) | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | $O(\kappa \log(1/\epsilon))$ |

<!--en:8e11488b-->
| **Hàm bậc hai tại $\eta^\star$** | $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, $\eta^\star = \frac{2}{\mu + L}$ | $f(\mathbf{x}_k) - f^\star \le \bigl(\frac{\kappa - 1}{\kappa + 1}\bigr)^{2k}(f_0 - f^\star)$ | $\approx \frac{\kappa}{4}\log(1/\epsilon)$ cho $f - f^\star$ |

<!--en:b81f2fe0-->
::: {.slide title="Động lượng quả cầu nặng: vận tốc có trí nhớ"}

<!--en:331a968b-->
[Động lượng]{.kicker}

<!--en:e24ed384-->
Hạ gradient tốn $O(\kappa)$ bước vì bước nhảy không có trí nhớ không thể dập tắt dao động trên vách dốc mà không bỏ đói phương phẳng. **Động lượng quả cầu nặng** của Polyak duy trì vector vận tốc trung bình mũ $\mathbf{v}_k$ và cập nhật $\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1}$:

<!--en:faff339e-->
- **Truy hồi hai bước:** Khử $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$ cho dạng $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla f(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$.

<!--en:48d9cbf3-->
- **Tác động kép:** Các gradient ngược chiều nhau trên vách dốc tự triệt tiêu; các gradient cùng chiều dọc theo đáy phẳng cộng dồn để tăng tốc.

<!--en:87de0bb8-->
::: {.slide title="Đa thức đặc trưng của một mode động lượng"}

<!--en:e4b5ea71-->
[Phân tích động lượng]{.kicker}

<!--en:918df085-->
Trong cơ sở riêng của hàm bậc hai $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, mỗi mode $u_k$ ứng với trị riêng $\lambda$ tuân theo hệ thức truy hồi tuyến tính cấp hai $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$. Thế nghiệm thử $u_k = z^k$ dẫn tới phương trình đặc trưng:

<!--en:7c0f438d-->
- **Miền nghiệm phức liên hợp:** Biệt thức $(1 + \beta - \eta\lambda)^2 - 4\beta$ không dương bất cứ khi nào:
  $$(1 - \sqrt{\beta})^2 \le \eta\lambda \le (1 + \sqrt{\beta})^2$$

<!--en:0d95b1e5-->
- **San bằng mô-đun các nghiệm:** Khi hai nghiệm $z, \bar{z}$ là cặp phức liên hợp, tích của chúng bằng hệ số tự do $z\bar{z} = |z|^2 = \beta$, nên **cả hai nghiệm đều có mô-đun $|z| = \sqrt{\beta}$ bất kể giá trị $\lambda$**.

<!--en:fbc84172-->
- **Nghiệm kép ở hai đầu mút:** Tại hai biên $\eta\lambda = (1 \pm \sqrt{\beta})^2$, nghiệm thực bội hai $z = \pm\sqrt{\beta}$ làm xuất hiện thừa số tuyến tính $|u_k| \le C\,k\,\beta^{k/2}$.

<!--en:276c8073-->
::: {.slide title="Chỉnh tham số tối ưu cho quả cầu nặng và quy luật √κ"}

<!--en:e4b5ea71-2-->
[Phân tích động lượng]{.kicker}

<!--en:532cab75-->
Đặt hai trị riêng biên $\lambda_{\min}$ và $\lambda_{\max}$ nằm khít vào hai đầu mút của đoạn nghiệm phức là $\eta\lambda_{\min} = (1 - \sqrt{\beta})^2$ và $\eta\lambda_{\max} = (1 + \sqrt{\beta})^2$ sẽ gom toàn bộ các mode lên đường tròn bán kính $\sqrt{\beta^\star}$ với cỡ bước $\eta_{\mathrm{HB}} = 4 / (\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}})^2$:

<!--en:f57e51b6-->
- **Tốc độ co tăng tốc:** Mọi mode đều co với cùng tốc độ
  $$\rho_{\mathrm{HB}} = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$$

<!--en:ffa67498-->
- **Mức tăng tốc:** Độ phức tạp vòng lặp giảm mạnh từ $O(\kappa\log\tfrac{1}{\epsilon})$ xuống $O(\sqrt{\kappa}\log\tfrac{1}{\epsilon})$.

<!--en:7b77af16-->
::: {.slide title="Tăng tốc Nesterov và bảo đảm hội tụ toàn cục"}

<!--en:fbc4ca8c-->
[Phương pháp tăng tốc]{.kicker}

<!--en:9d86986d-->
**Gradient tăng tốc Nesterov** đánh giá $\nabla f$ tại điểm nhìn trước $\tilde{\mathbf{x}}_k = \mathbf{x}_k + \beta\mathbf{v}_k$:

<!--en:52deeb4f-->
- **Hãm phanh sớm nhờ nhìn trước:** Nếu đà quán tính sắp đẩy điểm lặp leo ngược lên dốc, $\nabla f(\tilde{\mathbf{x}}_k)$ đã hướng ngược lại để phanh kịp thời *trước khi* vọt lố.

<!--en:6fbfbee4-->
- **Tốc độ tối ưu minimax:** Đạt tốc độ toàn cục $O(\sqrt{\kappa}\log(1/\epsilon))$ trên mọi hàm $L$-trơn, $\mu$-lồi mạnh và đạt $O(1/k^2)$ trên mọi hàm lồi trơn (chạm đúng cận dưới Nemirovski–Yudin).

<!--en:9f8aa561-->
::: {.slide title="Đo kiểm quy luật tăng số vòng lặp theo κ"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:58a88bb3-->
Đo số vòng lặp chính xác cần thiết để đạt $\|\mathbf{x}_k\| \le 10^{-6}\|\mathbf{x}_0\|$ trên $\mathrm{diag}(1, \kappa)$ từ $(1, 1)$ xác nhận rõ hai quy luật tuyến tính theo $\kappa$ và theo $\sqrt{\kappa}$:

<!--en:68e0af14-->
- **Hạ gradient** giữ cố định tỷ số $k/\kappa \approx 6.9$ ($6{,}908$ bước tại $\kappa = 1000$).

<!--en:349bfd98-->
- **Quả cầu nặng** hoàn tất sau $315$ bước tại $\kappa = 1000$; tỷ số $k/\sqrt{\kappa}$ nhích nhẹ ($8.5$ $\to$ $10.0$) do thừa số nghiệm kép khối Jordan $k\rho_{\mathrm{HB}}^k$, khớp sát phương trình $k \approx \frac{\sqrt{\kappa}}{2}(\log 10^6 + \log k)$.

<!--en:feabfc93-->
::: {.slide title="Kiểm tra khái niệm: cỡ bước và tốc độ của động lượng"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:500bb39c-->
Xét hàm mục tiêu bậc hai $f(x_1, x_2) = \tfrac12(x_1^2 + 100\,x_2^2)$ có các trị riêng $\lambda_{\min} = 1$, $\lambda_{\max} = 100$ ($\kappa = 100$):

<!--en:afa3b209-->
1. Tốc độ học ổn định lớn nhất của hạ gradient, bước cố định tối ưu $\eta^\star$ và hệ số co mỗi bước $\rho(\eta^\star)$ lần lượt bằng bao nhiêu?

<!--en:3abbe8ed-->
2. Cần khoảng bao nhiêu bước hạ gradient để thu nhỏ $\|\mathbf{x}_k\|$ đi $10^{-6}$ lần?

<!--en:78cc9e20-->
3. Động lượng quả cầu nặng chỉnh tối ưu đạt hệ số co $\rho_{\mathrm{HB}}$ bằng bao nhiêu, và cần khoảng bao nhiêu bước (tính cả số hạng logarit do nghiệm kép)?

<!--en:fa08144f-->
**Đáp án:** **(1)** Trần ổn định: $2/L = 0.02$. Bước tối ưu: $\eta^\star = 2/(1 + 100) = 2/101 \approx 0.0198$. Hệ số co: $\rho(\eta^\star) = 99/101 \approx 0.9802$. **(2)** $\log(10^6)/\log(101/99) \approx \frac{100}{2}\ln(10^6) \approx 691$ bước. **(3)** Với $\sqrt{\kappa} = 10$, $\rho_{\mathrm{HB}} = (10 - 1)/(10 + 1) = 9/11 \approx 0.818$. Suy giảm cấp số nhân thuần túy dự báo $69$ bước, và nhân tử nghiệm kép $k\rho_{\mathrm{HB}}^k$ cộng thêm $\frac{\sqrt{\kappa}}{2}\ln k \approx 24$ bước, khớp khít với con số thực đo $93$ bước.

<!--en:fdd970e4-->
::: {.slide title="Tóm tắt: các phương pháp bậc nhất và độ cong"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:96a945e3-->
| Phương pháp / khái niệm | Quy tắc bước / công thức | Hệ số co / bảo đảm | Ý cốt lõi |

<!--en:0a0b4b5e-->
| **Bổ đề giảm** | $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$, $0 < \eta < 2/L$ | $\Delta f \le -\eta(1 - L\eta/2)\|\mathbf{g}_k\|^2$ | Độ cong gắt nhất $L$ chặn trần bước an toàn ở $2/L$ |

<!--en:af29671f-->
| **Quay lui (Armijo)** | Chia đôi $\eta$ tới khi $f(\mathbf{x} - \eta\mathbf{g}) \le f(\mathbf{x}) - c\eta\|\mathbf{g}\|^2$ | Tìm được $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$ | Thích nghi theo độ cong cục bộ mà không cần biết $L$ |

<!--en:afbea15c-->
| **GD bước cố định tối ưu** | $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$ | $\rho_{\mathrm{GD}} = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$ | Số vòng lặp tăng tuyến tính theo $\kappa = L/\mu$ |

<!--en:e05fbbf9-->
| **Động lượng quả cầu nặng** | $\mathbf{v}_{k+1} = \beta^\star\mathbf{v}_k - \eta_{\mathrm{HB}}\mathbf{g}_k$ | $\rho_{\mathrm{HB}} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$ | Nghiệm phức san bằng mọi mode về cùng mô-đun $\sqrt{\beta^\star}$ |

<!--en:f12bf86d-->
| **Nhìn trước Nesterov** | $\mathbf{v}_{k+1} = \beta\mathbf{v}_k - \frac{1}{L}\nabla f(\mathbf{x}_k + \beta\mathbf{v}_k)$ | $\rho_{\mathrm{NAG}} = 1 - \frac{1}{\sqrt{\kappa}}$ ($O(1/k^2)$ nếu $\mu=0$) | Đạt bậc tối ưu toàn cục $O(\sqrt{\kappa})$ vượt ra ngoài hàm bậc hai |
