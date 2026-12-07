<!--en:9042de8d-->
# Giải tích nhiều biến

<!--en:d665c952-->
Trong mục trước, chúng ta đã khảo sát hàm mất mát như hàm của một trọng số đơn lẻ khi giữ cố định tất cả các trọng số còn lại. Huấn luyện thực tế không bao giờ diễn ra theo cách đó. Mỗi bước của hạ gradient đều dịch nhẹ toàn bộ các trọng số cùng một lúc, nên ta cần biết hàm mất mát phản ứng ra sao trước một bước dịch chuyển đồng thời, và bước dịch chuyển đồng thời nào kéo mất mát giảm nhanh nhất. Chỉ nắm trong tay một triệu hệ số góc rời rạc, mỗi trọng số một con số, tự nó chưa trả lời được câu hỏi nào trong hai câu hỏi ấy.

<!--en:9609d42b-->
Thế nhưng dưới một giả thiết rất vừa phải, chính các hệ số góc đó trả lời trọn vẹn cả hai. Khi hàm mất mát khả vi, vector chứa các hệ số góc, gọi là *gradient*, dự đoán tác động bậc nhất của mọi bước dịch chuyển đồng thời nhỏ và chỉ thẳng theo hướng tăng nhanh nhất. Muốn đi xa hơn để phân biệt điểm cực tiểu địa phương với điểm yên ngựa, ta cần bảng đối xứng chứa các đạo hàm bậc hai, tức *ma trận Hesse*, đo cách mặt cong uốn cong. Mục này phát triển những điều hai đối tượng đó cho biết về hàm nhiều biến. Còn việc một chương trình máy tính thực sự tính gradient cho mạng lớn bằng cách nào là bài toán riêng biệt mà :numref:`sec_mdl-chain-rule-graphs` sẽ tiếp nối ngay sau đây.

<!--en:e339dc63-->
:numref:`sec_calculus` đã phát biểu các quy tắc lấy đạo hàm và đưa gradient vào sử dụng. Ở đây chúng ta cung cấp phần nền tảng, giống như cách :numref:`sec_mdl-single_variable_calculus` đã làm cho trường hợp một biến: chứng minh khi nào xấp xỉ tuyến tính nghiệm đúng và cách các đạo hàm bậc hai phân loại điểm tới hạn. Hai kết quả gánh vác toàn bộ mục: mô hình tuyến tính nhiều biến và tiêu chuẩn đạo hàm bậc hai. Tiểu mục ngắn về mặt phẳng tiếp diện và nội dung khép lại về nhân tử Lagrange hoàn toàn có thể bỏ qua trong lần đọc đầu. Xuyên suốt mục, ta kiểm nghiệm từng ý tưởng trên một ví dụ duy nhất: hàm log-sum-exp hai biến $f(x, y) = \log(e^x + e^y)$ tính tại $(0, \log 2)$. Gradient của nó hóa ra chính là hàm softmax quen thuộc.

<!--en:b50c0c6c-->
## Đạo hàm riêng và gradient

<!--en:7133f178-->
### Đạo hàm riêng

<!--en:5dc90f87-->
Nếu đóng băng mọi trọng số ngoại trừ $w_1$, hàm mất mát trở thành hàm của một biến duy nhất. Đạo hàm thông thường của nó chính là *đạo hàm riêng* $\partial\ell/\partial w_1$ từ :numref:`sec_calculus`: về mặt hình học, đó là hệ số góc của lát cắt một chiều trên đồ thị của $\ell$ thu được khi chỉ cho $w_1$ thay đổi. Hệt như trong giải tích một biến, hệ số góc này dự đoán tác động của một biến thiên nhỏ $\epsilon_1$ trên riêng $w_1$:

<!--en:75602cac-->
Hãy tính các đạo hàm riêng cho ví dụ xuyên suốt $f(x, y) = \log(e^x + e^y)$. Giữ $y$ cố định và lấy đạo hàm theo $x$ cho $\partial f/\partial x = e^x/(e^x+e^y)$, và nhờ tính đối xứng ta có $\partial f/\partial y = e^y/(e^x+e^y)$. Tại điểm $(0, \log 2)$, ta có $e^x = 1$ và $e^y = 2$, nên $f(0, \log 2) = \log 3 \approx 1.0986$, $\partial f/\partial x = \tfrac13$ và $\partial f/\partial y = \tfrac23$. Nói cách khác, dịch nhẹ riêng $y$ làm $f$ tăng nhanh gấp đôi so với dịch nhẹ riêng $x$.

<!--en:7a74358f-->
### Tính khả vi và gradient

<!--en:21c17cf5-->
Các đạo hàm riêng cho biết độ dốc dọc theo từng trục tọa độ khi xét riêng rẽ từng trục một. Chúng không tự khắc cho biết chuyện gì xảy ra khi mọi tọa độ cùng dịch chuyển đồng thời, chẳng hạn khi ta bước từ $(0, \log 2)$ thêm một vector $\boldsymbol{\epsilon} = (0.01, -0.03)$. Rất dễ đoán rằng hai lượng biến thiên theo từng trục đơn giản cộng lại với nhau, cho $\tfrac13 \cdot 0.01 + \tfrac23 \cdot (-0.03)$. Thực chất dự đoán ấy là một khẳng định mạnh về hành vi của $f$ quanh điểm đang xét và đòi hỏi một giả thiết rõ ràng.

<!--en:5cf303bd-->
Giả thiết đó là ở gần $\mathbf{w}$, hàm $\ell$ có dáng điệu tuyến tính sai khác một phần dư tiêu biến nhanh hơn cỡ bước. Phát biểu chặt chẽ, ta nói $\ell$ *khả vi* tại $\mathbf{w}$ nếu tồn tại ánh xạ tuyến tính $\Lambda$ sao cho

<!--en:866dcc0f-->
trong đó $o(\|\boldsymbol{\epsilon}\|)$ ký hiệu phần dư bất kỳ mà khi chia cho $\|\boldsymbol{\epsilon}\|$ sẽ tiến về không khi $\boldsymbol{\epsilon} \to \mathbf{0}$.

<!--en:5f3438e4-->
Bất cứ khi nào ánh xạ tuyến tính $\Lambda$ như thế tồn tại, các đạo hàm riêng xác định hoàn toàn nó. Đặt $\boldsymbol{\epsilon} = h\mathbf{e}_i$ vào :eqref:`eq_mdl-differentiable`, chia cả hai vế cho $h$ rồi cho $h \to 0$ sẽ buộc $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$. Vì $\Lambda$ tuyến tính nên tác động của nó lên bước dịch chuyển đồng thời bất kỳ $\boldsymbol{\epsilon}$ được ấn định duy nhất:

<!--en:9f29497a-->
Ta gọi vector cột $\nabla_{\mathbf{w}}\ell$ gồm các đạo hàm riêng này là *gradient* của $\ell$. Thế ngược trở lại :eqref:`eq_mdl-differentiable` cho ta xấp xỉ tuyến tính nhiều biến:

<!--en:036a5e0b-->
Hãy so sánh công thức này với xấp xỉ một biến $f(x+\epsilon) \approx f(x) + \epsilon f'(x)$: hình thức hoàn toàn giống hệt, chỉ thay hệ số góc vô hướng bằng một vector và thay phép nhân thông thường bằng tích vô hướng. Gradient là vector duy nhất mà tích vô hướng của nó với bước dịch chuyển cho biến thiên bậc nhất của $\ell$. Giữa muôn vàn cách hình dung về gradient, đây là cách đáng ghi nhớ nhất. Xuyên suốt cuốn sách này, chúng ta luôn quy ước gradient là vector cột.

<!--en:9064f264-->
Quay lại ví dụ xuyên suốt tại $(0, \log 2)$, ta có $\nabla f = [\tfrac13, \tfrac23]^\top$. Thay $\boldsymbol{\epsilon} = (0.01, -0.03)$ vào :eqref:`eq_mdl-nabla_use` dự đoán $f(0.01, \log 2 - 0.03) \approx \log 3 + \tfrac13 \cdot 0.01 - \tfrac23 \cdot 0.03 \approx 1.081946$. Hãy để ý rằng tại *mọi* điểm $(x, y)$, hai tọa độ của $\nabla f$ đều dương và có tổng bằng một: gradient của hàm log-sum-exp chính là hàm softmax $\mathbf{p} = \operatorname{softmax}(x, y)$, với hai phần tử $e^x/(e^x+e^y)$ và $e^y/(e^x+e^y)$.

<!--en:95cb5786-->
Rất đáng dừng lại đôi chút để thấy vì sao tính khả vi đòi hỏi nhiều hơn sự tồn tại đơn thuần của các đạo hàm riêng. Hãy xét $f(x, y) = 2xy/(x^2+y^2)$ với $f(0, 0) = 0$. Dọc theo cả hai trục tọa độ, $f$ triệt tiêu đồng nhất nên cả hai đạo hàm riêng tại gốc tọa độ đều bằng $0$, khiến hàm hằng $0$ trở thành mô hình tuyến tính khả dĩ duy nhất. Thế nhưng dọc theo đường chéo $x = y \neq 0$, ta luôn có $f(x, x) = 1$ cho dù tiến sát gốc tọa độ đến đâu, nên không xấp xỉ tuyến tính nào nghiệm đúng tại đó. Ở đây $f$ thậm chí không liên tục tại gốc tọa độ, và bài tập :exref:`ex_mdl-multivariable-calculus-no-gradient` còn chỉ ra rằng ngay cả một hàm liên tục có đủ mọi đạo hàm riêng vẫn có thể không khả vi.

<!--en:4bb642c6-->
May mắn thay, hiếm khi ta phải kiểm tra trực tiếp :eqref:`eq_mdl-differentiable`. Một điều kiện đủ rất tiện lợi là mọi đạo hàm riêng đều tồn tại trong một lân cận của $\mathbf{w}$ và liên tục tại $\mathbf{w}$ :cite:`Rudin.1976`. Vì các đạo hàm riêng của hàm log-sum-exp liên tục ở mọi nơi nên hàm này khả vi ở mọi nơi.

<!--en:00caad63-->
Định nghĩa tính khả vi mới chỉ cam kết sai số xấp xỉ thuộc bậc $o(\|\boldsymbol{\epsilon}\|)$, tức co nhỏ nhanh hơn $\|\boldsymbol{\epsilon}\|$. Trong thực tế nó co nhỏ nhanh hơn bao nhiêu? Trước khi chạy ô mã tiếp theo, hãy thử đoán sai số của mô hình tuyến tính giảm đi bao nhiêu lần khi ta thu nhỏ bước $\boldsymbol{\epsilon} = (0.01, -0.03)$ đi mười lần. Thí nghiệm dưới đây dùng NumPy thuần để kiểm tra.

<!--en:e161ad41-->
Tại $\|\boldsymbol{\epsilon}\| \approx 0.03$, mô hình tuyến tính lệch khỏi giá trị thực một lượng $1.79 \times 10^{-4}$ (chỉ xuất hiện ở chữ số thập phân thứ tư), và mỗi lần giảm bước đi mười lần lại thu hẹp khoảng lệch đi một trăm lần. Điều đó có nghĩa sai số có bậc hai theo cỡ bước, chặt hơn đáng kể so với những gì tính khả vi đơn thuần đảm bảo. Chẳng bao lâu nữa, ma trận Hesse sẽ giúp ta dự đoán chính xác khoảng lệch này (:numref:`subsec_mdl-second-order-taylor`).

<!--en:f2122ebd-->
### Đạo hàm theo hướng

<!--en:fab1b612-->
Từ đầu mục đến giờ, ta dùng gradient để dự đoán các bước dịch chuyển nhỏ. Nó cũng cho biết chính xác độ dốc tức thời dọc theo bất kỳ hướng nào chứ không riêng dọc theo các trục tọa độ. Lấy một vector đơn vị bất kỳ $\mathbf{u}$, thay $\boldsymbol{\epsilon} = h\mathbf{u}$ vào :eqref:`eq_mdl-nabla_use`, chia cho $h$ rồi cho $h \to 0$. Phần dư $o(\|h\mathbf{u}\|)$ tiêu biến, để lại

<!--en:66f78010-->
Giới hạn ở vế trái là *đạo hàm theo hướng* (directional derivative) của $\ell$ dọc theo $\mathbf{u}$; vế phải khẳng định nó đơn giản là hình chiếu của gradient lên $\mathbf{u}$. Như vậy chỉ một vector duy nhất đã mã hóa đồng thời độ dốc theo mọi hướng có thể.

<!--en:5d5cd1b1-->
Ba hướng thử trên ví dụ xuyên suốt tại $(0, \log 2)$ minh họa trọn vẹn dải hành vi này. Dọc theo đường chéo $\mathbf{u} = (1, 1)/\sqrt{2}$, độ dốc bằng $(\tfrac13 + \tfrac23)/\sqrt{2} = 1/\sqrt{2} \approx 0.707$. Thực ra độ dốc này không đổi tại *mọi* điểm, bởi $f(x+t, y+t) = \log\bigl(e^t(e^x+e^y)\bigr) = f(x, y) + t$: đi một quãng $\sqrt{2}\,t$ dọc theo đường chéo luôn làm $f$ tăng đúng bằng $t$. Ngược thẳng hướng gradient, dọc theo $\mathbf{u} = -(1, 2)/\sqrt{5}$, độ dốc đạt $-(\tfrac13 + \tfrac43)/\sqrt{5} = -\sqrt{5}/3 \approx -0.745$. Cuối cùng, dọc theo $\mathbf{u} = (2, -1)/\sqrt{5}$, độ dốc bằng $(\tfrac23 - \tfrac23)/\sqrt{5} = 0$, nên tới xấp xỉ bậc nhất thì $f$ hoàn toàn không đổi theo hướng đó.

<!--en:a4ad7a20-->
## Hình học của gradient

<!--en:500b6622-->
### Hướng giảm dốc nhất

<!--en:d27dcf6d-->
Hạ gradient (:numref:`sec_linear_regression`) dịch nhẹ bộ tham số một quãng ngắn theo hướng mà hàm mất mát sụt giảm nhanh nhất. Theo :eqref:`eq_mdl-directional-derivative`, ta đang tìm vector đơn vị $\mathbf{v}$ sao cho hình chiếu $\mathbf{v}\cdot\nabla\ell$ âm nhất có thể. :numref:`sec_calculus` đã nhận diện hướng này từ cosin góc hợp bởi $\mathbf{v}$ và gradient; bất đẳng thức Cauchy–Schwarz còn đem lại chứng minh gọn hơn và khẳng định hướng ấy là duy nhất.

<!--en:e8815def-->
**Mệnh đề (hướng tăng dốc nhất và giảm dốc nhất).** *Tại mọi điểm nơi $\nabla \ell \neq \mathbf{0}$, trong tất cả các vector đơn vị $\mathbf{v}$, đạo hàm theo hướng $\mathbf{v}\cdot\nabla \ell$ đạt cực đại tại $\mathbf{v} = \nabla\ell/\|\nabla\ell\|$ và đạt cực tiểu tại $\mathbf{v} = -\nabla\ell/\|\nabla\ell\|$. Như vậy $+\nabla \ell$ là hướng tăng dốc nhất và $-\nabla \ell$ là hướng giảm dốc nhất.*

<!--en:d5b6b0f0-->
**Chứng minh.** Bất đẳng thức Cauchy–Schwarz (:numref:`sec_mdl-geometry-linear-algebraic-ops`) khẳng định $|\mathbf{v}\cdot\mathbf{g}| \le \|\mathbf{v}\|\|\mathbf{g}\|$, dấu bằng xảy ra khi và chỉ khi $\mathbf{v}$ và $\mathbf{g}$ cùng phương. Với vector đơn vị $\mathbf{v}$ và $\mathbf{g} = \nabla \ell$, bất đẳng thức trở thành

<!--en:e1cca1c3-->
Mỗi cận đạt được duy nhất tại một vector đơn vị cùng phương với $\nabla \ell$: cận trên đạt tại $\mathbf{v} = \nabla \ell/\|\nabla \ell\|$ và cận dưới đạt tại $\mathbf{v} = -\nabla \ell/\|\nabla \ell\|$. $\blacksquare$

<!--en:46f8d59e-->
Trong ví dụ xuyên suốt tại $(0, \log 2)$, hướng giảm dốc nhất là $-(1, 2)/\sqrt{5}$, với độ dốc $-\|\nabla f\| = -\sqrt{5}/3 \approx -0.745$, âm nhất trong ba độ dốc ta vừa tính lúc nãy. Bước một bước dọc theo $-\nabla_{\mathbf{w}} \ell$ cho quy tắc cập nhật hạ gradient quen thuộc:

<!--en:20cbf4ef-->
Hãy để ý rằng công thức cập nhật không chuẩn hóa gradient về độ dài đơn vị. Độ dài bước nhảy thực tế là $\eta\|\nabla\ell\|$, tự động co nhỏ dần khi gradient nhỏ lại gần điểm cực tiểu.

<!--en:5472a183-->
Người ta rất dễ bỏ qua chi tiết rằng chữ "đơn vị" trong mệnh đề có nghĩa là độ dài *Euclid* bằng một, và đây là lựa chọn mô hình hóa chứ không phải quy luật tự nhiên bất biến. Nếu thay vào đó ta ràng buộc mỗi tọa độ của bước nhảy có độ lớn tối đa bằng một, bước giảm dốc nhất trở thành $-\operatorname{sign}(\nabla \ell)$ áp dụng trên từng tọa độ. Tại $(0, \log 2)$, bước đó là $(-1, -1)$ với độ dốc $-(\tfrac13 + \tfrac23) = -1$. Các bộ tối ưu hóa thích nghi như Adam, vốn chia từng tọa độ của bước cập nhật cho ước lượng trượt về thang độ lớn của nó (:numref:`chap_optimization`), hành xử giống bước lấy dấu này hơn nhiều so với hướng giảm dốc nhất theo chuẩn Euclid. Bài tập :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` khảo sát hướng giảm dốc nhất dưới các chuẩn khác.

<!--en:73afaf3f-->
### Gradient và tập mức

<!--en:7da5b9ec-->
Ta cũng có thể đọc trực tiếp hướng của gradient từ bản đồ đường đồng mức mà không cần nhắc tới bước nhảy nào. Một *tập mức* (level set) của $\ell$ là tập hợp tất cả các điểm nơi $\ell$ nhận cùng một giá trị cố định $c$. Vì di chuyển dọc theo tập mức giữ $\ell$ không đổi, đạo hàm theo hướng dọc theo mọi phương tiếp tuyến của tập mức phải triệt tiêu.

<!--en:dde884f0-->
**Mệnh đề (gradient vuông góc với tập mức).** *Giả sử $\ell$ khả vi tại $\mathbf{x}$. Khi đó $\nabla \ell(\mathbf{x})$ trực giao với mọi hướng tiếp tuyến tại $\mathbf{x}$ của tập mức $\{\mathbf{x}' : \ell(\mathbf{x}') = c\}$ đi qua $\mathbf{x}$.*

<!--en:2e27f53d-->
**Chứng minh.** Một vector $\mathbf{v}$ được gọi là *tiếp tuyến* với tập mức tại $\mathbf{x}$ nếu $\mathbf{v} = \boldsymbol{\gamma}'(0)$ với một đường cong khả vi $\boldsymbol{\gamma}(t)$ nào đó nằm trọn trong tập mức và thỏa mãn $\boldsymbol{\gamma}(0) = \mathbf{x}$. Dọc theo đường cong như vậy, $\ell(\boldsymbol{\gamma}(t)) = c$ với mọi $t$, nên đạo hàm của hàm $t \mapsto \ell(\boldsymbol{\gamma}(t))$ tại $t = 0$ phải bằng không. Tới bậc nhất, $\boldsymbol{\gamma}(t) = \mathbf{x} + t\mathbf{v} + o(t)$, nên :eqref:`eq_mdl-nabla_use` cho biết đạo hàm ấy đúng bằng $\mathbf{v}\cdot\nabla \ell(\mathbf{x})$. Suy ra $\mathbf{v}\cdot\nabla \ell(\mathbf{x}) = 0$. $\blacksquare$

<!--en:5183af45-->
Hãy kiểm tra điều này trên ví dụ xuyên suốt của chúng ta. Tập mức của $f$ đi qua $(0, \log 2)$ là đường cong $e^x + e^y = 3$. Lấy vi phân dọc theo đường cong cho $e^x\,dx + e^y\,dy = 0$, nên phương tiếp tuyến tại $(0, \log 2)$ là $(e^y, -e^x) = (2, -1)$. Lấy tích vô hướng với gradient xác nhận $(2, -1)\cdot(\tfrac13, \tfrac23) = 0$, đúng là hướng có độ dốc bằng không ta đã tìm ở trên.

<!--en:af3ecb54-->
Do đó, trên bản đồ đường đồng mức, gradient cắt vuông góc mọi đường đồng mức và hướng về phía có giá trị cao hơn. Hơn nữa, nếu hai đường đồng mức lân cận chênh nhau $\Delta c$ và cách nhau khoảng cách $d$, độ dốc ngang qua chúng xấp xỉ $\Delta c/d$, nên vector gradient dài nhất tại nơi các đường đồng mức xếp sít nhau nhất (:numref:`fig_mdl-cal-gradient-field`).

<!--en:6bb54c29-->
![Các đường đồng mức của hàm mất mát $\ell$ (màu xám) cùng vector $\nabla \ell$ tại một số điểm. Mỗi gradient đều vuông góc với đường đồng mức đi qua nó, hướng về phía giá trị lớn hơn và dài nhất ở nơi các đường đồng mức xếp dày đặc nhất.](../img/mdl-cal-gradient-field.svg)

<!--en:52d86457-->
### Mặt phẳng tiếp diện

<!--en:e52694e6-->
Nếu bỏ số hạng sai số khỏi xấp xỉ tuyến tính :eqref:`eq_mdl-nabla_use` và ký hiệu độ cao dự đoán là $z$, ta thu được *mặt phẳng tiếp diện* (tangent plane) của đồ thị hàm $f$ tại $\mathbf{x}_0$:

<!--en:08cb7848-->
Với ví dụ xuyên suốt tại $(0, \log 2)$, mặt phẳng này có phương trình $z = \log 3 + \tfrac13 x + \tfrac23 (y - \log 2)$. Viết lại :eqref:`eq_mdl-tangent_plane` thành $\nabla f(\mathbf{x}_0)\cdot(\mathbf{x}-\mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$ cho thấy ngay vector $[\nabla f(\mathbf{x}_0), -1]^\top$ vuông góc với mặt phẳng tiếp diện trong không gian $(\mathbf{x}, z)$. Bỏ tọa độ chiều cao đi sẽ còn lại $\nabla f(\mathbf{x}_0)$, chính là vector pháp tuyến của đường đồng mức trên mặt phẳng đáy (:numref:`fig_mdl-tangent-plane`).

<!--en:ae25551e-->
![Mặt cong $z = f(\mathbf{x})$ (màu xanh) cùng mặt phẳng tiếp diện tại một điểm (màu cam). Vector $[-\nabla f, 1]$, đối của $[\nabla f, -1]$, vuông góc với mặt phẳng tiếp diện (mũi tên đen). Bỏ tọa độ chiều cao đi còn lại một bội của $\nabla f$, trên mặt phẳng đáy (mũi tên cam) vuông góc với đường đồng mức đi qua điểm đó (nét đen).](../img/mdl-cal-tangent-plane.svg)

<!--en:bba23847-->
### Điểm tới hạn

<!--en:786f5445-->
Các hàm mất mát trong học sâu quá phức tạp để cực tiểu hóa dưới dạng đóng, nhưng mô hình tuyến tính vẫn cung cấp một điều kiện cần mà mọi điểm cực tiểu đều phải tuân theo, và hạ gradient dừng lại ngay tại nơi điều kiện này thỏa mãn. Xuyên suốt phần thảo luận dưới đây, giả sử $f$ xác định trên toàn bộ $\mathbb{R}^n$ và khả vi tại $\mathbf{x}_0$.

<!--en:063e4186-->
Nếu $\nabla f(\mathbf{x}_0) \neq \mathbf{0}$, ta có thể bước ngược hướng nó bằng cách đặt $\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x}_0)$ với $\eta > 0$. Theo :eqref:`eq_mdl-nabla_use`, lượng biến thiên tương ứng của $f$ bằng $-\eta\|\nabla f(\mathbf{x}_0)\|^2 + o(\eta)$, âm nghiêm ngặt với mọi $\eta$ đủ nhỏ. Vì thế $\mathbf{x}_0$ không thể là điểm cực tiểu địa phương; lặp lại lập luận với $+\eta$ cho thấy nó cũng không thể là điểm cực đại địa phương. Do đó, **tại mọi điểm cực tiểu hoặc cực đại địa phương, $\nabla f(\mathbf{x}_0) = \mathbf{0}$.** Những điểm nơi gradient triệt tiêu được gọi là *điểm tới hạn* (critical point). Điều kiện bậc nhất này chỉ là điều kiện cần chứ chưa phải điều kiện đủ, và ví dụ kế tiếp cho thấy ta cần thêm điều gì để chắc chắn tìm được cực trị toàn cục.

<!--en:547e3db0-->
Hãy xét $\psi(x, y) = x e^{-x^2-y^2}$, một mặt cong có gò dương ở miền $x > 0$ và hố âm đối xứng ở miền $x < 0$. Hai đạo hàm riêng của nó là

<!--en:7971326b-->
Cho đạo hàm riêng thứ hai bằng không buộc $x = 0$ hoặc $y = 0$. Vì $x = 0$ làm đạo hàm riêng thứ nhất bằng $e^{-y^2} \neq 0$, ta bắt buộc phải có $y = 0$, và khi đó $1 - 2x^2 = 0$ cho $x = \pm 1/\sqrt{2}$. Hai điểm tới hạn nhận giá trị $\psi(\mp 1/\sqrt{2}, 0) = \mp e^{-1/2}/\sqrt{2} \approx \mp 0.4289$.

<!--en:04843eea-->
Tuy nhiên, muốn kết luận $(-1/\sqrt{2}, 0)$ là điểm cực tiểu *toàn cục*, ta còn cần biết chắc rằng cực tiểu toàn cục thực sự tồn tại. Bên ngoài hình tròn bán kính $R = 2$, tốc độ suy giảm hàm mũ ép $|\psi| \le R e^{-R^2} < 0.04$, trong khi bên trong hình tròn ta đã có $\psi(-1/\sqrt{2}, 0) \approx -0.43$. Vì $\psi$ liên tục nên nó đạt giá trị nhỏ nhất trên hình tròn đóng; do giá trị nhỏ nhất ấy thấp hơn $-0.04$, nó không thể nằm trên đường biên mà phải là điểm cực tiểu toàn cục của $\psi$ trên toàn $\mathbb{R}^2$, và bởi vậy phải là một điểm tới hạn. So sánh hai ứng viên giúp xác định $(-1/\sqrt{2}, 0)$ là cực tiểu toàn cục, và lập luận tương tự xác định $(+1/\sqrt{2}, 0)$ là cực đại toàn cục. Nếu bỏ qua bước kiểm tra sự tồn tại, toàn bộ lập luận sẽ sụp đổ: hàm $x^3$ có duy nhất một điểm tới hạn nhưng không hề có cực tiểu ở bất cứ đâu.

<!--en:1bd324ae-->
Đồng thời hãy để ý giới hạn của thông tin bậc nhất: cả điểm cực tiểu lẫn điểm cực đại đều có gradient bằng không, nên một mình gradient không thể phân biệt chúng. Để làm việc đó, chúng ta chuyển sang các đạo hàm bậc hai (:numref:`subsec_mdl-second-derivative-test`).

<!--en:02e03698-->
## Ma trận Hesse

<!--en:2afa2b9f-->
### Tính đối xứng của ma trận Hesse

<!--en:b49b02b8-->
Mô hình tuyến tính chỉ nắm bắt hành vi bậc nhất. Một điểm tới hạn là cực tiểu, cực đại hay không phải cả hai phụ thuộc vào cách mặt cong uốn lệch khỏi mặt phẳng tiếp diện, mà độ cong lại được đo bằng các đạo hàm bậc hai. Hàm của $n$ biến có $n^2$ đạo hàm riêng cấp hai:

<!--en:0c3bccd8-->
được chúng ta gom vào ma trận *Hesse*

<!--en:82a7531b-->
Phần tử $(i, j)$ đo tốc độ biến thiên của độ dốc thứ $j$ khi ta di chuyển dọc theo tọa độ $x_i$. Ma trận Hesse còn được ký hiệu là $\nabla^2 f$, và khi hàm số cùng điểm xét đã rõ theo ngữ cảnh, ta viết gọn là $\mathbf{H}$.

<!--en:134409d4-->
Với hàm log-sum-exp, hãy viết $(x_1, x_2) = (x, y)$ và lấy đạo hàm thêm một lần nữa các phần tử softmax $p_i = e^{x_i}/(e^{x_1}+e^{x_2})$. Áp dụng quy tắc đạo hàm thương cho $\partial p_i/\partial x_j = p_i\delta_{ij} - p_ip_j$, trong đó $\delta_{ij}$ bằng $1$ khi $i = j$ và bằng $0$ khi ngược lại. Viết dưới dạng ma trận:

<!--en:75497027-->
Ma trận kích thước $2 \times 2$ này có trị riêng $0$ dọc theo $(1, 1)$ và trị riêng $\tfrac49$ dọc theo $(1, -1)$. Trị riêng bằng không khớp đúng với điều ta đã quan sát: dọc theo đường chéo $(1, 1)$, hàm $f(x+t, y+t) = f(x, y) + t$ hoàn toàn tuyến tính nên không hề có độ cong. Chúng ta sẽ gặp lại ma trận Hesse bán xác định dương và suy biến này trong tiêu chuẩn đạo hàm bậc hai.

<!--en:92ea69bb-->
Các phần tử trong $n^2$ phần tử của ma trận Hesse không độc lập với nhau. Bất cứ khi nào $f$ khả vi liên tục cấp hai, thứ tự lấy đạo hàm không làm thay đổi kết quả và ma trận Hesse đối xứng, một kết quả cổ điển mang tên định lý Clairaut–Schwarz :cite:`Rudin.1976`. Tính đối xứng ấy đóng vai trò sống còn: nó đảm bảo các trị riêng đều là số thực và các vector riêng trực giao với nhau theo định lý phổ (:numref:`sec_mdl-eigendecompositions`), tạo tiền đề cho tiêu chuẩn đạo hàm bậc hai.

<!--en:103ee04b-->
**Mệnh đề (tính đối xứng của ma trận Hesse; Clairaut–Schwarz).** *Giả sử các đạo hàm riêng cấp một của $f$ cùng hai đạo hàm riêng hỗn hợp $\frac{\partial^2 f}{\partial x_i \partial x_j}$ và $\frac{\partial^2 f}{\partial x_j \partial x_i}$ tồn tại quanh $\mathbf{x}$, đồng thời hai đạo hàm riêng hỗn hợp liên tục tại $\mathbf{x}$. Khi đó*

<!--en:ee15da65-->
*Khi đẳng thức này đúng với mọi cặp $i, j$, ma trận Hesse đối xứng: $\mathbf{H}_f = \mathbf{H}_f^\top$.*

<!--en:e3e96e43-->
**Chứng minh.** Ý tưởng là biểu diễn cả hai đạo hàm riêng hỗn hợp thành giới hạn của *cùng một* đại lượng, đó là sai phân cấp hai đối xứng

<!--en:c6a7b59c-->
vốn hiển nhiên không đổi nếu ta hoán vị $i$ và $j$. Nhiệm vụ của ta là viết $\Delta_h$ thành một đạo hàm riêng hỗn hợp tính tại một điểm lân cận. Xét hàm một biến $\varphi(t) = f(\mathbf{x}+t\mathbf{e}_i+h\mathbf{e}_j) - f(\mathbf{x}+t\mathbf{e}_i)$, sao cho $h^2\Delta_h = \varphi(h)-\varphi(0)$. Áp dụng định lý giá trị trung bình (:numref:`sec_mdl-mvt`) hai lần, trước hết cho $\varphi$ rồi sau đó dọc theo biến $x_j$ cho hiệu hai đạo hàm riêng cấp một bên trong $\varphi'$, ta tìm được hai số $\tau$ và $\sigma$ nằm giữa $0$ và $h$ sao cho

<!--en:272b6d9c-->
Như vậy $\Delta_h = \frac{\partial^2 f}{\partial x_j \partial x_i}(\boldsymbol{\xi}_h)$ tại một điểm $\boldsymbol{\xi}_h$ nằm bên trong hình vuông có hai đỉnh đối diện là $\mathbf{x}$ và $\mathbf{x} + h\mathbf{e}_i + h\mathbf{e}_j$, cách $\mathbf{x}$ tối đa $\sqrt{2}\,|h|$. Đổi vai trò của $i$ và $j$ giữ nguyên $\Delta_h$ và cho $\Delta_h = \frac{\partial^2 f}{\partial x_i \partial x_j}(\boldsymbol{\xi}'_h)$ tại một điểm khác cũng thuộc hình vuông đó. Cho $h \to 0$, tính liên tục của các đạo hàm riêng hỗn hợp tại $\mathbf{x}$ đưa hai biểu thức về đúng hai đạo hàm riêng hỗn hợp tại $\mathbf{x}$. Vì chúng bằng nhau với mọi $h$, giới hạn của chúng cũng phải bằng nhau. $\blacksquare$

<!--en:11f2dc33-->
Giả thiết liên tục là thực sự cần thiết: tồn tại những hàm số có các đạo hàm riêng hỗn hợp ở mọi nơi nhưng không liên tục tại gốc tọa độ, và tại đó hai đạo hàm hỗn hợp nhận giá trị khác nhau.

<!--en:1dff931d-->
### Xấp xỉ Taylor bậc hai

<!--en:c69bc4fe-->
Hệt như gradient cung cấp xấp xỉ tuyến tính tốt nhất cho $f$, ma trận Hesse cung cấp xấp xỉ *bậc hai* tốt nhất. Để thấy các hệ số xuất hiện từ đâu, trước tiên hãy đọc chúng trực tiếp trên một đa thức bậc hai chính xác. Xét $f(x_1, x_2) = a + b_1x_1 + b_2x_2 + c_{11}x_1^{2} + c_{12}x_1x_2 + c_{22}x_2^{2}$. Tính giá trị hàm, gradient và ma trận Hesse :eqref:`eq_mdl-hess_def` tại gốc tọa độ cho ta

<!--en:07fb403d-->
và ghép các thành phần này lại sẽ khôi phục chính xác đa thức ban đầu: $f(\mathbf{x}) = f(\mathbf{0}) + \nabla f(\mathbf{0}) \cdot \mathbf{x} + \tfrac12\mathbf{x}^\top \mathbf{H}_f(\mathbf{0})\, \mathbf{x}$. Hệ số $\tfrac12$ đơn giản triệt tiêu thừa số $2$ sinh ra khi lấy đạo hàm của bình phương.

<!--en:16751e39-->
Với hàm tổng quát $f$, biểu thức bậc hai này không còn trùng khít tuyệt đối, nhưng việc thu hẹp $f$ lên một đoạn thẳng cho thấy mức độ chính xác của nó. Giả sử $f$ khả vi liên tục cấp hai quanh đoạn thẳng nối $\mathbf{x}_0$ tới $\mathbf{x}$. Đặt vector dịch chuyển là $\boldsymbol{\delta} = \mathbf{x} - \mathbf{x}_0$ và xét lát cắt một biến $\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$. Theo mô hình tuyến tính :eqref:`eq_mdl-nabla_use`, đạo hàm bậc nhất của nó là $\varphi'(t) = \sum_i \frac{\partial f}{\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i$. Vì mỗi đạo hàm riêng trong tổng này tự nó cũng khả vi, áp dụng thêm một lần nữa cùng bước biến đổi ấy cho ta đạo hàm bậc hai: $\varphi''(t) = \sum_{i,j} \delta_j\frac{\partial^2 f}{\partial x_j\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i = \boldsymbol{\delta}^\top \mathbf{H}_f(\mathbf{x}_0 + t\boldsymbol{\delta})\,\boldsymbol{\delta}$.

<!--en:ef94d952-->
Bây giờ áp dụng định lý Taylor một biến kèm phần dư Lagrange (:numref:`subsec_mdl-taylor-series`) bậc một cho $\varphi$ giữa $0$ và $1$: tồn tại $\tau \in (0, 1)$ sao cho $\varphi(1) = \varphi(0) + \varphi'(0) + \tfrac12\varphi''(\tau)$. Chuyển ngược về hàm $f$ cho ta

<!--en:a0630ce3-->
Đồng nhất thức này đúng chính xác, đổi lại ma trận Hesse phải tính tại một điểm trung gian chưa biết $\boldsymbol{\xi}$ trên đoạn nối chứ không phải tại $\mathbf{x}_0$. Vì các đạo hàm riêng cấp hai liên tục, việc thay $\mathbf{H}_f(\boldsymbol{\xi})$ bằng $\mathbf{H}_f(\mathbf{x}_0)$ làm thay đổi số hạng bậc hai tối đa một lượng $\tfrac12\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}_f(\mathbf{x}_0)\|\,\|\boldsymbol{\delta}\|^2 = o(\|\boldsymbol{\delta}\|^2)$. Từ đó ta thu được *xấp xỉ Taylor bậc hai*:

<!--en:e7499c49-->
Mô hình bậc hai này chỉ lệch khỏi $f$ một sai số tiêu biến nhanh hơn bình phương cỡ bước, và đây là đa thức bậc hai duy nhất có tính chất đó. Bất cứ khi nào $f$ có các đạo hàm cấp ba liên tục, sai số có bậc ba theo cỡ bước.

<!--en:90c65b03-->
Dọc theo một hướng đơn lẻ bất kỳ $\mathbf{v}$, bước dịch $t\mathbf{v}$ sinh ra số hạng bậc hai $\tfrac{t^2}{2}\mathbf{v}^\top\mathbf{H}\mathbf{v}$. Đại lượng vô hướng $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \tfrac{d^2}{dt^2}f(\mathbf{x}_0 + t\mathbf{v})\big|_{t=0}$ là *đạo hàm theo hướng cấp hai*: nó đo độ cong của lát cắt hàm $f$ dọc theo hướng $\mathbf{v}$.

<!--en:7e6611aa-->
Giờ ta đã có thể giải thích khoảng lệch mà mô hình tuyến tính để lại trong ô mã đầu tiên. Với bước $\boldsymbol{\epsilon} = (0.01, -0.03)$ xuất phát từ $(0, \log 2)$, ma trận Hesse :eqref:`eq_mdl-lse-hessian` dự đoán số hạng hiệu chỉnh bậc hai bằng $\tfrac12\boldsymbol{\epsilon}^\top\mathbf{H}\boldsymbol{\epsilon} = \tfrac19(\epsilon_1 - \epsilon_2)^2 = \tfrac19 (0.04)^2 \approx 1.78 \times 10^{-4}$, bám rất sát khoảng lệch đo được là $1.786 \times 10^{-4}$. Hãy kiểm chứng cả các trị riêng của $\mathbf{H}$ lẫn những khoảng lệch dự đoán này bằng mã nguồn.

<!--en:8acdc02d-->
Cả ma trận lẫn hai trị riêng $0$ và $\tfrac49$ đều khớp với :eqref:`eq_mdl-lse-hessian`. Hai khoảng lệch dự đoán $1.7778 \times 10^{-4}$ và $1.7778 \times 10^{-6}$ khớp với giá trị đo thực tế $1.786 \times 10^{-4}$ và $1.779 \times 10^{-6}$ tới hai hoặc ba chữ số có nghĩa. Phần chênh nhỏ xíu cỡ $10^{-6}$ ở khoảng lệch đầu tiên đến từ số hạng bậc ba, và khi bước dịch giảm mười lần thì phần chênh đó sụt xấp xỉ một nghìn lần, biến mất dưới ngưỡng chữ số in ra.

<!--en:bb925f99-->
Trong ví dụ log-sum-exp, có một hướng hoàn toàn phẳng. Hãy quan sát một hàm uốn cong theo cả hai hướng: $\psi(x, y) = xe^{-x^2-y^2}$ tại điểm gốc khai triển $\mathbf{x}_0 = (-1, 0)$. Từ các đạo hàm riêng đã tính trước đó, $\psi(-1, 0) = -e^{-1}$ và $\nabla \psi(-1, 0) = (-e^{-1}, 0)$, còn lấy đạo hàm thêm một lần nữa cho $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$. Thay các giá trị này vào :eqref:`eq_mdl-second_taylor` thu được mô hình bậc hai $q(x, y) = e^{-1}\bigl(-1 - (x+1) + (x+1)^2 + y^2\bigr)$. Như :numref:`fig_mdl-taylor-quadratic` minh họa, mặt cong và xấp xỉ bậc hai của nó gần như không thể phân biệt ở lân cận $(-1, 0)$ trước khi tách dần ra ở xa hơn.

<!--en:6b6b4742-->
![Mặt cong $z = xe^{-x^2-y^2}$ (màu xanh) cùng mặt bậc hai Taylor tại điểm mốc $(-1, 0)$ (màu cam). Hai mặt trùng nhau về giá trị, độ dốc và độ cong tại điểm mốc nên hầu như không thể phân biệt ở gần đó và chỉ tách xa dần khi đi ra ngoài.](../img/mdl-cal-taylor-quadratic.svg)

<!--en:c8a7b475-->
Nếu sai số của mô hình bậc hai này quả thực có bậc ba, việc nhân đôi cỡ bước sẽ nhân khoảng lệch lên xấp xỉ tám lần. Ô mã tiếp theo tính $\psi$ và $q$ tại các bước dịch $d$ trên mỗi tọa độ tính từ $(-1, 0)$ để kiểm tra.

<!--en:db07343c-->
Đúng như kỳ vọng, khoảng lệch bằng không tại điểm mốc, và nhân đôi bước dịch từ $0.05$ lên $0.1$ làm khoảng lệch tăng gần tám lần (từ $0.000119$ lên $0.000921$), khớp với phần dư bậc ba. Khớp mô hình bậc hai cục bộ này rồi nhảy thẳng tới điểm cực tiểu của *chính nó* ở mỗi bước là phương pháp Newton, được :numref:`subsec_mdl-newton` giới thiệu cho hàm một biến và được :numref:`subsec_gd-newton` phát triển thành bộ tối ưu hóa nhiều biến.

<!--en:9c91f467-->
### Tiêu chuẩn đạo hàm bậc hai

<!--en:dc9e1acd-->
Tại một điểm tới hạn $\mathbf{x}_0$, số hạng tuyến tính trong :eqref:`eq_mdl-second_taylor` triệt tiêu. Do đó ở gần $\mathbf{x}_0$, hàm số hành xử giống số hạng bậc hai sai khác phần dư $o(\|\mathbf{x} - \mathbf{x}_0\|^2)$, nên việc $f$ tăng hay giảm khi rời điểm đó theo hướng $\mathbf{v}$ do dấu của $\mathbf{v}^\top\mathbf{H}\mathbf{v}$ quyết định, miễn là độ cong theo hướng ấy khác không.

<!--en:c8fc0703-->
Các trị riêng của $\mathbf{H}$ sắp xếp những dấu này một cách hết sức gọn gàng. Vì $\mathbf{H}$ đối xứng, định lý phổ (:numref:`sec_mdl-eigendecompositions`) đảm bảo tồn tại một cơ sở trực chuẩn gồm các vector riêng $\mathbf{q}_i$ đi kèm các trị riêng thực $\lambda_i$. Khai triển theo cơ sở này, dạng toàn phương trở thành tổng có trọng số của các bình phương:

<!--en:17c69ad4-->
Từ công thức này ta đọc được ngay hình học cục bộ chỉ trong nháy mắt. Nếu mọi $\lambda_i > 0$, độ cong dương nghiêm ngặt theo mọi hướng và lớn hơn hoặc bằng $\lambda_{\min}\|\mathbf{v}\|^2$. Nếu các trị riêng mang dấu trái nhau, mặt cong uốn lên dọc theo một số vector riêng và uốn xuống dọc theo một số vector riêng khác.

<!--en:d90e5c7f-->
**Mệnh đề (điều kiện tối ưu bậc hai).** *Giả sử $f$ khả vi liên tục cấp hai quanh điểm tới hạn $\mathbf{x}_0$, và ký hiệu $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$.*

<!--en:e2a9cbcb-->
1. *Nếu $\mathbf{x}_0$ là điểm cực tiểu địa phương, thì $\mathbf{H} \succeq 0$ (mọi trị riêng đều $\ge 0$).*

<!--en:cb1fc083-->
2. *Nếu $\mathbf{H} \succ 0$ (mọi trị riêng đều $> 0$), thì $\mathbf{x}_0$ là điểm cực tiểu địa phương chặt.*

<!--en:6bd2b7a4-->
3. *Nếu $\mathbf{H}$ có các trị riêng mang cả hai dấu, thì $\mathbf{x}_0$ không phải cực tiểu địa phương cũng không phải cực đại địa phương, bất kể có trị riêng bằng không nào hay không: đó là một điểm yên ngựa.*

<!--en:c7980fe2-->
*Các phát biểu tương ứng cho điểm cực đại suy ra bằng cách áp dụng mệnh đề cho $-f$. Khi $\mathbf{H}$ suy biến và bán xác định, cả trường hợp 2 lẫn trường hợp 3 đều không áp dụng được, và tiêu chuẩn đạo hàm bậc hai không đưa ra được kết luận.*

<!--en:e74fe08c-->
**Chứng minh.** (1) Giả sử phản chứng rằng $\mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$ theo một hướng $\mathbf{v}$ nào đó. Lát cắt một biến $\varphi(t) = f(\mathbf{x}_0 + t\mathbf{v})$ có $\varphi'(0) = \nabla f(\mathbf{x}_0)\cdot\mathbf{v} = 0$ và $\varphi''(0) = \mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$. Theo tiêu chuẩn đạo hàm bậc hai cho hàm một biến, $\varphi$ đạt cực đại địa phương chặt tại $t = 0$, nên $f$ nhận các giá trị nhỏ hơn nghiêm ngặt $f(\mathbf{x}_0)$ ở gần $\mathbf{x}_0$ tùy ý, mâu thuẫn với giả thiết $\mathbf{x}_0$ là cực tiểu địa phương.

<!--en:268cc3ef-->
(2) Đây là bước đòi hỏi sự chặt chẽ, bởi ta phải kiểm soát phần dư đều theo mọi hướng cùng lúc. Dùng đồng nhất thức Taylor chính xác kết hợp với $\nabla f(\mathbf{x}_0) = \mathbf{0}$, ta có $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) = \tfrac12 \boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$ tại một điểm $\boldsymbol{\xi}$ nào đó trên đoạn nối từ $\mathbf{x}_0$ tới $\mathbf{x}_0 + \boldsymbol{\delta}$. Tách ma trận Hesse thành $\mathbf{H}_f(\boldsymbol{\xi}) = \mathbf{H} + \bigl(\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\bigr)$. Theo :eqref:`eq_mdl-quadform-eig`, số hạng chính thỏa mãn $\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta} \ge \lambda_{\min}\|\boldsymbol{\delta}\|^2$. Nhờ tính liên tục của các đạo hàm riêng cấp hai, $\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\| \le \tfrac12\lambda_{\min}$ với mọi $\boldsymbol{\delta}$ đủ nhỏ. Kết hợp hai đánh giá cho ta $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac12\bigl(\lambda_{\min} - \tfrac12\lambda_{\min}\bigr)\|\boldsymbol{\delta}\|^2 = \tfrac14\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$ với mọi $\boldsymbol{\delta} \neq \mathbf{0}$ đủ nhỏ.

<!--en:982c362b-->
(3) Dọc theo vector riêng ứng với $\lambda > 0$, lát cắt $\varphi$ thỏa mãn $\varphi'(0) = 0$ và $\varphi''(0) = \lambda > 0$, nên $f$ nhận các giá trị lớn hơn nghiêm ngặt $f(\mathbf{x}_0)$ ở gần $\mathbf{x}_0$ tùy ý. Dọc theo vector riêng ứng với $\lambda < 0$, hàm nhận các giá trị nhỏ hơn nghiêm ngặt. $\blacksquare$

<!--en:38887e85-->
Trong ba khẳng định trên, khẳng định thứ hai là điều cần ghi nhớ nhất và cũng là khẳng định duy nhất đòi hỏi chứng minh thực chất. Cũng cần lưu ý rằng trường hợp không kết luận được không chỉ là chú thích lý thuyết bên lề: dọc theo một vector riêng ứng với trị riêng bằng 0, mô hình bậc hai hoàn toàn phẳng, nhường quyền quyết định cho các số hạng bậc cao hơn. Chẳng hạn, $x^2 + y^4$ và $x^2 - y^4$ có cùng ma trận Hesse $\operatorname{diag}(2, 0)$ tại gốc tọa độ, nhưng hàm đầu đạt cực tiểu chặt tại đó còn hàm sau có điểm yên ngựa (bài tập :exref:`ex_mdl-multivariable-calculus-flat` đào sâu hiện tượng này xa hơn nữa). :numref:`fig_mdl-cal-second-derivative-test` minh họa cả bốn trường hợp trên các mô hình bậc hai trích từ những ví dụ xuyên suốt của chúng ta.

<!--en:c2d40d5c-->
![Các đường đồng mức của mô hình bậc hai $\tfrac12\mathbf{v}^\top\mathbf{H}\mathbf{v}$ (màu xám), phương các vector riêng kèm trị riêng tương ứng (nét đứt) và các mũi tên hướng giảm $-\mathbf{H}\mathbf{v}$ (màu đỏ). (a) $\mathbf{H}\succ 0$: điểm cực tiểu, mọi mũi tên giảm đều chụm vào trong. (b) $\mathbf{H}\prec 0$: điểm cực đại. (c) Không xác định dấu: điểm yên ngựa; dòng giảm chảy vào dọc theo một vector riêng và tỏa ra dọc theo vector riêng kia. (d) Suy biến và bán xác định: mô hình bậc hai phẳng dọc theo vector riêng ứng với trị riêng bằng 0 nên thông tin bậc hai không đủ kết luận.](../img/mdl-cal-second-derivative-test.svg)

<!--en:70d2d1a3-->
Trong :numref:`fig_mdl-cal-second-derivative-test`, phần (a) biểu diễn ma trận Hesse của $\psi$ tại $(-1/\sqrt{2}, 0)$, bằng $e^{-1/2}\operatorname{diag}(2\sqrt{2}, \sqrt{2})$, còn phần (b) biểu diễn ma trận đối của nó tại $(+1/\sqrt{2}, 0)$. Phần (c) biểu diễn gốc tọa độ của hàm $x^4 + y^4 - 4xy$, nơi ma trận Hesse bằng $\left(\begin{smallmatrix} 0 & -4 \\ -4 & 0 \end{smallmatrix}\right)$. Phần (d) mượn lại ma trận Hesse của hàm log-sum-exp :eqref:`eq_mdl-lse-hessian` thuần túy làm ma trận minh họa: bản thân hàm log-sum-exp không có điểm tới hạn nào vì gradient của nó là vector softmax không bao giờ triệt tiêu.

<!--en:668d5c21-->
Điều gì xảy ra khi ta lập trình tiêu chuẩn đạo hàm bậc hai bằng phương pháp số rồi chạy nó trên một hướng phẳng? Ma trận Hesse dựng từ sai phân hữu hạn hầu như không bao giờ cho trị riêng bằng không tuyệt đối, nên ta phải chọn một ngưỡng dung sai mà dưới ngưỡng đó trị riêng được xem như bằng không. Trong ô mã tiếp theo, sai phân hỗn hợp trung tâm `fxy` chính là sai phân cấp hai :eqref:`eq_mdl-second-difference` với cỡ bước $2h$ đặt mốc tại $(x-h, y-h)$.

<!--en:b10167e7-->
Tại $(-1/\sqrt{2}, 0)$, hai trị riêng tính ra bằng $0.858$ và $1.716$ (khớp với $\sqrt{2}e^{-1/2}$ và $2\sqrt{2}e^{-1/2}$), xác nhận điểm cực tiểu toàn cục đã tìm trước đó. Tại $(+1/\sqrt{2}, 0)$, cả hai trị riêng đổi dấu, xác nhận điểm cực đại. Tại gốc tọa độ của $x^4 + y^4 - 4xy$, các trị riêng bằng $\pm 4$, cho điểm yên ngựa có hai hướng tăng và giảm là $(1, -1)$ và $(1, 1)$, xoay lệch khỏi hai trục tọa độ. Điểm thứ tư mới mang lại bài học thú vị nhất. Tại gốc tọa độ của $x^2 + y^4$, sai phân hữu hạn trả về $2h^2 = 2 \times 10^{-8}$ dọc theo hướng phẳng; vì con số này nằm dưới ngưỡng dung sai đã chọn nên chương trình báo đúng trạng thái "không kết luận được" dù gốc tọa độ thực chất là cực tiểu chặt. Thông tin bậc hai đơn giản không thể nhìn thấy độ tăng bậc bốn, và chỉ nhờ ngưỡng dung sai mà phép kiểm tra số không kết luận bừa.

<!--en:f99c801e-->
### Điểm yên ngựa ở không gian nhiều chiều

<!--en:fd6c0cb3-->
Trong không gian $n$ chiều, một điểm cực tiểu địa phương đòi hỏi cả $n$ trị riêng của ma trận Hesse đều không âm, còn cực tiểu không suy biến đòi hỏi cả $n$ trị riêng đều dương nghiêm ngặt. Nếu dấu của từng trị riêng tại một điểm tới hạn ngẫu nhiên hành xử độc lập như những lần tung đồng xu, xác suất để cả $n$ trị riêng cùng dương sẽ là $2^{-n}$, vốn đã nhỏ đến mức tiệm cận không khi $n$ lớn.

<!--en:f6774257-->
Đáng ngạc nhiên thay, ước tính tung đồng xu này thực chất còn *đánh giá quá cao* cơ hội bắt gặp điểm cực tiểu. Hãy xét các ma trận đối xứng ngẫu nhiên rút từ quần tập trực giao Gauss, trong đó các phần tử trên đường chéo có phương sai gấp đôi các phần tử ngoài đường chéo. Ngay ở $n = 2$, xác suất chính xác để cả hai trị riêng cùng dương đã là $(1 - 1/\sqrt{2})/2 \approx 0.146$ chứ không phải $0.25$ (bài tập :exref:`ex_mdl-multivariable-calculus-random-hessians`). Khi $n$ lớn, xác suất này suy giảm nhanh hơn hàm mũ rất nhiều, theo quy luật $\exp\bigl(-\tfrac{\ln 3}{4}n^2\bigr)$ :cite:`Dean.Majumdar.2006`, bởi các trị riêng của ma trận đối xứng ngẫu nhiên đẩy nhau nên hầu như không bao giờ dồn cả về một phía của điểm không.

<!--en:f3f27090-->
Vì vậy trong các cảnh quan ngẫu nhiên nhiều chiều, những điểm tới hạn ứng với giá trị hàm điển hình (cao) áp đảo tuyệt đối là điểm yên ngựa. Chỉ tại vùng giá trị hàm thấp, phổ của ma trận Hesse mới dịch chuyển sang miền trị riêng dương để các điểm cực tiểu bắt đầu chiếm ưu thế :cite:`Bray.Dean.2007`. Mạng nơ-ron thể hiện đúng hành vi tương tự: khi dùng phương pháp Newton dò tìm các điểm tới hạn trên mặt mất mát của những mạng nhỏ, các điểm tới hạn có mất mát cao đều là điểm yên ngựa :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`. Xét về mặt thực hành, khi bộ tối ưu hóa chững lại ở mức mất mát cao, việc bị kẹt trong một cực tiểu địa phương tồi là lời giải thích ít khả năng xảy ra nhất. Bộ tối ưu hóa có thể đang nấn ná gần một điểm yên ngựa, hoặc thường gặp hơn nữa là đang băng qua một vùng có điều kiện xấu nơi bản thân gradient hoàn toàn không hề nhỏ.

<!--en:74573f56-->
## Tối ưu hóa có ràng buộc và nhân tử Lagrange

<!--en:92f59f8e-->
Từ đầu mục đến giờ, các biến của chúng ta được tự do dịch chuyển theo mọi hướng. Ngược lại, nhiều bài toán học máy ép các tham số phải nằm trên một mặt cong: vector trọng số chuẩn hóa về độ dài đơn vị, các xác suất ràng buộc phải có tổng bằng một hoặc bài toán tìm điểm trên một đường cong nằm gần gốc tọa độ nhất. Trong tất cả những tình huống ấy, ta muốn cực tiểu hóa $f(\mathbf{x})$ thỏa mãn ràng buộc $g(\mathbf{x}) = c$. Điều kiện không ràng buộc $\nabla f = \mathbf{0}$ không còn đúng nữa, bởi tại điểm chấp nhận được tốt nhất, $\nabla f$ không nhất thiết triệt tiêu; nó chỉ cần không tạo ra độ giảm bậc nhất nào dọc theo những dịch chuyển vẫn nằm lại trên mặt ràng buộc. Đáng chú ý là điều kiện thay thế cho $\nabla f = \mathbf{0}$ suy thẳng từ hình học của tập mức mà chưa cần tới bất kỳ đạo hàm bậc hai nào.

<!--en:20b5305b-->
Giả sử $f$ và $g$ khả vi. Tại một điểm chấp nhận được, những bước dịch chuyển vô cùng bé hợp lệ chính là các hướng $\mathbf{v}$ tiếp tuyến với mặt ràng buộc $\{g = c\}$. Tại điểm cực tiểu địa phương có ràng buộc $\mathbf{x}^\star$, không bước dịch hợp lệ nào có thể làm giảm $f$ ở bậc nhất, nên $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star) \ge 0$ với mọi hướng tiếp tuyến $\mathbf{v}$. Vì $-\mathbf{v}$ cũng là hướng tiếp tuyến, dấu bằng bắt buộc phải xảy ra: $\nabla f(\mathbf{x}^\star)$ trực giao với mọi hướng tiếp tuyến. Theo mệnh đề về tập mức, $\nabla g(\mathbf{x}^\star)$ cũng trực giao với mọi hướng tiếp tuyến, buộc hai vector gradient phải cùng phương.

<!--en:af1fec9d-->
**Mệnh đề (điều kiện Lagrange).** *Giả sử $\mathbf{x}^\star$ là điểm cực tiểu địa phương của $f$ trên tập $\{\mathbf{x} : g(\mathbf{x}) = c\}$. Giả sử $f$ khả vi tại $\mathbf{x}^\star$, $g$ khả vi liên tục quanh $\mathbf{x}^\star$ và $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$. Khi đó tồn tại số vô hướng $\mu$, gọi là nhân tử Lagrange, sao cho*

<!--en:f5ce028e-->
**Chứng minh.** Phép chứng minh dựa trên một kết quả hình học về tập ràng buộc. Dưới hai giả thiết cuối, $\{g = c\}$ là một mặt trơn quanh $\mathbf{x}^\star$, và mọi vector $\mathbf{v}$ thỏa mãn $\nabla g(\mathbf{x}^\star)\cdot\mathbf{v} = 0$ đều là vận tốc $\boldsymbol{\gamma}'(0)$ của một đường cong khả vi $\boldsymbol{\gamma}$ nằm trong $\{g = c\}$ với $\boldsymbol{\gamma}(0) = \mathbf{x}^\star$ :cite:`Rudin.1976`. Dọc theo đường cong như thế, hàm một biến $t \mapsto f(\boldsymbol{\gamma}(t))$ đạt cực tiểu địa phương tại $t = 0$, nên đạo hàm của nó tại đó phải triệt tiêu. Hệt như trong chứng minh mệnh đề tập mức, đạo hàm này bằng $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star)$. Hệ quả là $\nabla f(\mathbf{x}^\star)$ trực giao với toàn bộ siêu phẳng gồm các vector $\mathbf{v}$ trực giao với $\nabla g(\mathbf{x}^\star)$. Những vector duy nhất trực giao với siêu phẳng ấy là các bội vô hướng của $\nabla g(\mathbf{x}^\star)$, suy ra $\nabla f(\mathbf{x}^\star) = \mu\nabla g(\mathbf{x}^\star)$. $\blacksquare$

<!--en:2568b0a5-->
Về mặt hình học, tại điểm tối ưu có ràng buộc, gradient của $f$ và của $g$ song song với nhau, nghĩa là tập mức của $f$ đi qua $\mathbf{x}^\star$ tiếp xúc với mặt ràng buộc. Về mặt đại số, ghép $n$ phương trình của :eqref:`eq_mdl-lagrange-condition` với ràng buộc $g(\mathbf{x}) = c$ cho ta hệ $n + 1$ phương trình theo $n + 1$ ẩn số gồm $\mathbf{x}$ và $\mu$.

<!--en:6f721060-->
Làm ví dụ cụ thể, hãy tìm các điểm trên đường hyperbol $xy = 1$ nằm gần gốc tọa độ nhất: ta muốn cực tiểu hóa $f(x, y) = x^2 + y^2$ thỏa mãn $g(x, y) = xy = 1$. Hai gradient là $\nabla f = (2x, 2y)$ và $\nabla g = (y, x)$, trong đó $\nabla g \neq \mathbf{0}$ tại mọi điểm trên hyperbol. Điều kiện Lagrange cho $2x = \mu y$ và $2y = \mu x$. Thế phương trình thứ hai vào phương trình thứ nhất được $4x = \mu^2 x$, hay $x(4 - \mu^2) = 0$. Vì $x = 0$ không thể xảy ra trên $xy = 1$, ta bắt buộc có $\mu = \pm 2$. Chọn $\mu = -2$ dẫn đến $y = -x$ và do đó $xy = -x^2 = 1$, vô nghiệm thực. Vậy chỉ còn $\mu = 2$ và $x = y$, cho hai điểm ứng viên $(1, 1)$ và $(-1, -1)$ cùng nhận giá trị $f = 2$. Vì $f = x^2 + 1/x^2$ tăng ra vô cùng khi $x \to 0$ hoặc $|x| \to \infty$ trên mỗi nhánh, cực tiểu toàn cục chắc chắn tồn tại, nên hai điểm vừa tìm quả thực là hai điểm gần gốc nhất. Tại $(1, 1)$, đường tròn $x^2 + y^2 = 2$ tiếp xúc vừa khít với hyperbol, và $\nabla f = (2, 2) = 2\,\nabla g$ (:numref:`fig_mdl-lagrange-tangency`).

<!--en:4fce73a6-->
![Điểm trên $xy = 1$ gần gốc tọa độ nhất. Tại $(1, 1)$, đường tròn $x^2+y^2=2$ tiếp xúc với đường hyperbol và $\nabla f = (2,2) = 2\nabla g$, ứng với $\mu = 2$; nghiệm đối xứng $(-1,-1)$ nằm ngoài khung hình. Tại một điểm chấp nhận được nhưng chưa tối ưu, hai gradient chỉ theo hai hướng khác nhau và $\nabla f$ vẫn còn thành phần chiếu dọc theo đường ràng buộc.](../img/mdl-cal-lagrange-tangency.svg)

<!--en:a8a6a271-->
Đường hyperbol giúp bức tranh hình học dễ vẽ, nhưng chính công cụ này cũng đưa ta quay thẳng về ví dụ xuyên suốt của mục. Hãy xét bài toán cực đại hóa $\mathbf{z}\cdot\mathbf{p} - \sum_i p_i\log p_i$ trên các vector xác suất $\mathbf{p}$ thỏa mãn ràng buộc $\sum_i p_i = 1$. Viết điều kiện Lagrange cho từng tọa độ $i$ ta được $z_i - \log p_i - 1 = \mu$, kéo theo $p_i \propto e^{z_i}$. Phân phối tối ưu vì thế chính là phân phối softmax, và giá trị cực đại đạt được chính là hàm log-sum-exp (:numref:`sec_mdl-lagrangian-duality`).

<!--en:d64b21bc-->
Giả thiết chính quy $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$ không thể lược bỏ: nếu thiếu nó, nhân tử Lagrange thậm chí có thể không tồn tại (bài tập :exref:`ex_mdl-multivariable-calculus-rayleigh` đưa ra một phản ví dụ rất gọn). Ở các chương sau, :numref:`sec_mdl-constrained-optimization-duality` mở rộng điều kiện này sang ràng buộc bất đẳng thức thông qua điều kiện KKT, còn :numref:`sec_mdl-lagrangian-duality` phát triển bài toán đối ngẫu.

<!--en:f272a6fc-->
Mọi kết quả trong mục này đều xem như đã có sẵn gradient. Với công thức hai biến viết trên bảng phấn, tính đạo hàm bằng tay nhẹ nhàng chẳng tốn chút sức nào. Nhưng với một mạng nơ-ron hàng triệu trọng số, làm sao thu được gradient thật hiệu quả mới là phần việc khó khăn.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:c5a25a9a-->
Một hàm khả vi biến thiên, ở bậc nhất, bằng tích vô hướng giữa vector bước dịch và gradient của nó; chỉ có các đạo hàm riêng thôi thì chưa đảm bảo được điều này. Về mặt hình học, vector đối của gradient chỉ theo hướng giảm dốc nhất, còn bản thân gradient đứng vuông góc với mọi tập mức. Lên một bậc cao hơn, ma trận Hesse đối xứng xác định xấp xỉ bậc hai cục bộ: tại một điểm tới hạn, dấu của các trị riêng giúp phân biệt cực tiểu, cực đại và điểm yên ngựa, trong khi ma trận Hesse bán xác định suy biến khiến tiêu chuẩn bậc hai không kết luận được. Khi các biến bị giới hạn trên mặt ràng buộc $g(\mathbf{x}) = c$, hình học của các tập mức thay thế điều kiện $\nabla f = \mathbf{0}$ bằng điều kiện Lagrange $\nabla f = \mu\nabla g$.

<!--en:2294243a-->
## Bài tập

<!--en:9541909e-->
1. **Có đạo hàm theo mọi hướng nhưng không có gradient.** Xét $f(x, y) = x^2 y / (x^2 + y^2)$ với $(x, y) \neq (0, 0)$ và $f(0, 0) = 0$.
    1. Hãy chứng minh $f$ liên tục tại gốc tọa độ.
    1. Hãy tính hai đạo hàm riêng của $f$ tại gốc tọa độ cùng đạo hàm theo hướng tại đó dọc theo mọi vector đơn vị $\mathbf{u} = [\cos\theta, \sin\theta]^\top$.
    1. Hãy chứng minh không tồn tại vector $\mathbf{g}$ nào biểu diễn được các đạo hàm theo hướng đó dưới dạng $\mathbf{u}\cdot\mathbf{g}$, do vậy $f$ không khả vi tại gốc tọa độ. Giả thiết nào của điều kiện đủ cho tính khả vi trong :numref:`subsec_mdl-gradient` bị vi phạm? Hàm số này minh họa thêm điều gì mà phản ví dụ $2xy/(x^2+y^2)$ ở mục đó chưa thể hiện?
   :exlabel:`ex_mdl-multivariable-calculus-no-gradient`

<!--en:472b9572-->
1. **Gradient trên lòng chảo kéo dãn.** Xét $f(x, y) = x^2 + \kappa y^2$ với $\kappa \ge 1$. Điểm cực tiểu của hàm là gốc tọa độ, và $\kappa$ đo mức độ $f$ uốn cong dọc theo trục $y$ mạnh hơn bao nhiêu lần so với dọc theo trục $x$.
    1. Hãy tìm một vector tiếp tuyến với đường đồng mức của $f$ đi qua $(1, 1)$, kiểm tra rằng nó trực giao với $\nabla f(1, 1)$, rồi tính góc giữa $-\nabla f(1, 1)$ và hướng $-[1, 1]^\top$ trỏ từ $(1, 1)$ thẳng về điểm cực tiểu. Tại những điểm $(x, y) \neq (0, 0)$ nào thì vector đối của gradient chỉ thẳng về điểm cực tiểu?
    1. Hãy tìm giá trị nhỏ nhất của cosin góc đó trên mọi điểm $(x, y) \neq (0, 0)$ cùng các điểm đạt giá trị ấy. (Gợi ý: đặt $\rho = y/x$ rồi cực tiểu hóa theo $\rho$.) Hãy tính giá trị này khi $\kappa = 10$. Kết quả hàm ý điều gì đối với bước cập nhật hạ gradient trên hàm mất mát dạng này khi $\kappa$ tăng lớn?

<!--en:01af43f9-->
1. **Các hướng phẳng.**
    1. Hãy nêu ba hàm theo $(x, y)$ cùng nhận gốc tọa độ làm điểm tới hạn với ma trận Hesse $\operatorname{diag}(2, 0)$ tại đó: một hàm đạt cực tiểu địa phương chặt, một hàm đạt cực tiểu địa phương nhưng không chặt và một hàm không đạt cực tiểu địa phương.
    1. Hàm $f(x, y) = (x - y^2)(x - 2y^2)$ cũng có ma trận Hesse $\operatorname{diag}(2, 0)$ tại gốc tọa độ. Hãy chứng minh rằng thu hẹp của hàm lên mọi đường thẳng đi qua gốc tọa độ đều đạt cực tiểu địa phương chặt tại gốc. Hãy phác họa miền trên mặt phẳng nơi $f < 0$ và chứng minh rằng dù vậy gốc tọa độ vẫn không phải điểm cực tiểu địa phương của $f$. Điều này hàm ý gì về việc kiểm tra một điểm tới hạn bằng cách thăm dò hàm mất mát dọc theo một vài hướng đường thẳng?
    1. *Yên ngựa khỉ* $f(x, y) = x^3 - 3xy^2$ có điểm tới hạn tại gốc tọa độ. Hãy tính ma trận Hesse tại đó, viết $f$ trong hệ tọa độ cực và tìm các hướng mà dọc theo đó $f$ giảm. Độ lớn $\|\nabla f\|$ tỷ lệ thế nào theo khoảng cách tới gốc tọa độ khi so với yên ngựa bậc hai $x^2 - y^2$? Điều này hàm ý gì cho thuật toán hạ gradient khởi tạo gần mỗi loại điểm yên ngựa?
   :exlabel:`ex_mdl-multivariable-calculus-flat`

<!--en:31a5798a-->
1. [code] **Ma trận Hesse ngẫu nhiên.** ● Một cực tiểu địa phương đòi hỏi cả $n$ trị riêng của ma trận Hesse đều không âm, còn cực tiểu không suy biến đòi hỏi tất cả chúng đều dương; ước tính tung đồng xu trong mục dự đoán xác suất vế sau là $2^{-n}$. Hãy kiểm nghiệm ước tính đó trên các ma trận đối xứng ngẫu nhiên $\mathbf{A} = (\mathbf{G} + \mathbf{G}^\top)/\sqrt{2}$, trong đó ma trận $\mathbf{G}$ kích thước $n \times n$ có các phần tử chuẩn tắc độc lập.
    1. Với $n = 2$, hãy chứng minh $s = (a_{11} + a_{22})/2$, $d = (a_{11} - a_{22})/2$ và $a_{12}$ là ba biến ngẫu nhiên chuẩn tắc độc lập, đồng thời $\mathbf{A} \succ 0$ khi và chỉ khi $s > \sqrt{d^2 + a_{12}^2}$. Hãy dùng tính đối xứng quay của phân phối chuẩn tắc trong không gian ba chiều để tính chính xác $P(\mathbf{A} \succ 0)$ rồi so sánh với $2^{-2}$.
    1. Hãy ước lượng $P(\mathbf{A} \succ 0)$ bằng Monte Carlo cho $n = 1, \ldots, 6$, dùng $10^6$ mẫu với $n \le 5$ và $10^7$ mẫu sinh theo từng lô với $n = 6$. Hãy vẽ đồ thị $\log P$ theo $n$ cùng đường $\log 2^{-n}$, rồi khớp một đa thức bậc hai theo $n$ lên các ước lượng thu được. :citet:`Dean.Majumdar.2006` chứng minh rằng $\log P \approx -\tfrac{\ln 3}{4} n^2$ khi $n$ lớn. Hãy so sánh hệ số lý thuyết này với hệ số bậc hai từ phép khớp của bạn. Quy tắc tung đồng xu đánh giá quá cao hay quá thấp xác suất gặp cực tiểu, và nó đã bỏ qua tính chất nào của các trị riêng?
    1. Khi $n$ lớn, trị riêng nhỏ nhất của $\mathbf{A}$ nằm gần $-2\sqrt{n}$. Với $n = 5, 10, 20$, hãy tìm độ dịch $\beta$ sao cho một nửa số ma trận $\mathbf{A} + \beta\mathbf{I}$ xác định dương, rồi so sánh giá trị đó với $2\sqrt{n}$. Trong các cảnh quan ngẫu nhiên của :citet:`Bray.Dean.2007`, ma trận Hesse tại điểm tới hạn hành xử giống một ma trận dịch chuyển như thế, với độ dịch tăng lên khi giá trị của hàm ngẫu nhiên tại điểm tới hạn giảm xuống. Kết quả của bạn gợi ý điều gì về các điểm tới hạn có mất mát thấp?
   :exlabel:`ex_mdl-multivariable-calculus-random-hessians`

<!--en:c1f37814-->
1. [extended] **Điểm yên ngựa của mạng tuyến tính.** ●● Giả sử $\mathbf{A}$ là ma trận đối xứng kích thước $n \times n$ có các trị riêng $\lambda_1 > \lambda_2 > \cdots > \lambda_n > 0$ và các vector riêng trực chuẩn $\mathbf{q}_1, \ldots, \mathbf{q}_n$. Một mạng tuyến tính có một nút ẩn, vector trọng số đầu vào $\mathbf{v}$ và vector trọng số đầu ra $\mathbf{u}$ ánh xạ $\mathbf{x}$ thành $\mathbf{u}\mathbf{v}^\top\mathbf{x}$. Khi huấn luyện trên đầu vào đã làm trắng ($\mathbb{E}[\mathbf{x}\mathbf{x}^\top] = \mathbf{I}$) với mục tiêu $\mathbf{A}\mathbf{x}$, một nửa sai số bình phương kỳ vọng của mạng bằng

   $$\ell(\mathbf{u}, \mathbf{v}) = \tfrac12 \|\mathbf{A} - \mathbf{u}\mathbf{v}^\top\|_F^2.$$

   :citet:`Baldi.Hornik.1989` đã chứng minh mọi cực tiểu địa phương của những mạng tuyến tính như vậy đều là cực tiểu toàn cục. Bài toán này tìm trọn bộ tập điểm tới hạn và đối chiếu nó với quan hệ giữa giá trị mất mát và chỉ số yên ngựa mà :citet:`Dauphin.Pascanu.Gulcehre.ea.2014` đo được trên mạng phi tuyến; *chỉ số* của một điểm tới hạn là tỷ lệ trị riêng âm trong ma trận Hesse của nó.
    1. Hãy tính $\nabla_{\mathbf{u}} \ell$ và $\nabla_{\mathbf{v}} \ell$. Hãy chứng minh các điểm tới hạn gồm gốc tọa độ cùng những điểm có dạng $\mathbf{u} = \alpha\mathbf{q}_i$, $\mathbf{v} = (\lambda_i / \alpha)\mathbf{q}_i$ với $\alpha \neq 0$, và tính giá trị $\ell$ tại từng điểm.
    1. Hãy tính các trị riêng của ma trận Hesse kích thước $2n \times 2n$ tại điểm cân bằng $\mathbf{u} = \mathbf{v} = \sqrt{\lambda_i}\,\mathbf{q}_i$ cũng như tại gốc tọa độ. (Trong cơ sở vector riêng, ma trận Hesse tách thành các khối cỡ $2 \times 2$, mỗi khối ứng với cặp tọa độ dọc theo $\mathbf{q}_j$ trong $\mathbf{u}$ và trong $\mathbf{v}$.) Có bao nhiêu trị riêng âm tại mỗi điểm tới hạn? Hãy giải thích trị riêng bằng không từ một phép đối xứng của $\ell$, rồi kết luận rằng mọi cực tiểu địa phương đều là cực tiểu toàn cục.
    1. Chọn $n = 4$, $(\lambda_1, \ldots, \lambda_4) = (4, 3, 2, 1)$ và một cơ sở trực chuẩn ngẫu nhiên làm các vector riêng. Hãy chạy phương pháp Newton xuất phát từ nhiều điểm khởi tạo ngẫu nhiên ở các thang độ lớn khác nhau, ghi lại mất mát và chỉ số của mọi điểm tới hạn mà thuật toán hội tụ về. Vì ma trận Hesse suy biến tại mọi điểm tới hạn khác gốc tọa độ, hãy giải từng bước Newton bằng bình phương tối thiểu. Hãy vẽ đồ thị mất mát theo chỉ số như Hình 1 của :citet:`Dauphin.Pascanu.Gulcehre.ea.2014`. Phương pháp Newton dừng lại ở từng loại điểm tới hạn với tần suất ra sao, và hạ gradient xuất phát từ khởi tạo ngẫu nhiên nhỏ hội tụ về đâu?
    1. Hãy thay $\mathbf{u}\mathbf{v}^\top$ bằng $\mathbf{U}\mathbf{V}^\top$ ứng với hai nút ẩn, sao cho $\mathbf{U}$ và $\mathbf{V}$ là các ma trận kích thước $4 \times 2$. Hãy dự đoán giá trị mất mát tại các điểm tới hạn từ phân tích hạng một ở trên rồi kiểm chứng lại bằng phương pháp Newton. Ma trận Hesse có bao nhiêu trị riêng bằng không tại các điểm tới hạn, và tính đối xứng nào giải thích chúng? Chỉ số có còn là hàm đơn điệu của mất mát hay không?

<!--en:477fa8f6-->
1. **Nhân tử Lagrange và thương Rayleigh.** Giả sử $\mathbf{A}$ là ma trận đối xứng kích thước $n \times n$. Xét bài toán cực đại hóa $f(\mathbf{x}) =
   \mathbf{x}^\top\mathbf{A}\mathbf{x}$ thỏa mãn ràng buộc $g(\mathbf{x}) =
   \|\mathbf{x}\|^2 = 1$.
    1. Hãy viết điều kiện Lagrange và chỉ ra rằng nó thu về dạng $\mathbf{A}\mathbf{x} = \mu\mathbf{x}$: mọi điểm tới hạn có ràng buộc đều là vector riêng đơn vị và nhân tử tương ứng chính là trị riêng.
    1. Hãy chứng minh $f(\mathbf{x}) = \mu$ tại mọi điểm tới hạn có ràng buộc. Vì sao giá trị cực đại có ràng buộc chắc chắn tồn tại? Từ đó hãy kết luận giá trị cực đại bằng $\lambda_{\max}(\mathbf{A})$ và giá trị cực tiểu bằng $\lambda_{\min}(\mathbf{A})$.
    1. Với $\mathbf{A} = \left(\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right)$, hãy tìm các điểm đạt cực đại, các điểm đạt cực tiểu cùng giá trị tương ứng, và kiểm tra tại một điểm cực đại rằng tập mức của $f$ đi qua nó tiếp xúc với đường tròn đơn vị.
    1. Hàm $g(\mathbf{x}) = \|\mathbf{x}\|^2$ thỏa mãn giả thiết nào của mệnh đề Lagrange tại mọi điểm thuộc mặt cầu đơn vị? Bây giờ hãy cực tiểu hóa hàm tuyến tính $\mathbf{c}^\top\mathbf{x}$ với $\mathbf{c} \neq \mathbf{0}$ dưới ràng buộc $\|\mathbf{x}\|^2 = 0$. Điểm cực tiểu là điểm nào, và vì sao tại đó không tồn tại nhân tử $\mu$ nào thỏa mãn $\nabla f = \mu\nabla g$?
   :exlabel:`ex_mdl-multivariable-calculus-rayleigh`

<!--en:a8c7d176-->
[Thảo luận](https://d2l.discourse.group/t/413)

<!--en:1ac47d7c-->
[Thảo luận](https://d2l.discourse.group/t/1090)

<!--en:f7019250-->
[Thảo luận](https://d2l.discourse.group/t/1091)

<!--en:f7019250-2-->
[Thảo luận](https://d2l.discourse.group/t/1091)

<!--en:f2a77a06-->
Giải tích nhiều biến<br>**đạo hàm riêng · gradient · đạo hàm theo hướng · tập mức · ma trận Hesse · điểm tới hạn · nhân tử Lagrange**

<!--en:deb05fe5-->
::: {.slide title="Bước dịch chuyển tham số đồng thời trên hàng triệu trọng số"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:f565375c-->
- **Từ lát cắt đơn lẻ đến bước đồng thời:** Hạ gradient cập nhật đồng thời toàn bộ $N = 10^6$ trọng số thêm một vector $\boldsymbol{\epsilon} \in \mathbb{R}^N$.

<!--en:6b5f5e37-->
- **Một vector cho mọi độ dốc bậc nhất:** Vector cột **gradient** $\nabla_{\mathbf{w}}\ell$ dự đoán mọi bước dịch chuyển đồng thời nhỏ qua $\boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell$ và chỉ theo hướng tăng dốc nhất.

<!--en:720887e0-->
- **Một ma trận cho độ cong mặt mất mát:** **Ma trận Hesse** đối xứng $\mathbf{H}_\ell$ nắm bắt độ uốn cong theo từng hướng và phân loại điểm cực tiểu với điểm yên ngựa.

<!--en:242317d8-->
::: {.slide title="Đạo hàm riêng và bài toán chuẩn log-sum-exp"}

<!--en:965259cb-->
[Lát cắt theo trục tọa độ]{.kicker}

<!--en:57a9f6f1-->
- **Đạo hàm trên lát cắt tọa độ:** Đóng băng mọi tọa độ trừ $w_i$ xác định đạo hàm riêng $\partial\ell/\partial w_i$.

<!--en:cf40847b-->
- **Hàm log-sum-exp $f(x, y) = \log(e^x + e^y)$:** Hai đạo hàm riêng $\frac{\partial f}{\partial x} = \frac{e^x}{e^x+e^y}$ và $\frac{\partial f}{\partial y} = \frac{e^y}{e^x+e^y}$ hợp thành vector xác suất $\mathbf{p} = \operatorname{softmax}(x, y)$.

<!--en:34153e63-->
- **Tại $(0, \log 2)$:** $f = \log 3$ và $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$.

<!--en:619a6ab1-->
::: {.slide title="Tính khả vi nhiều biến và gradient"}

<!--en:2e3fe40a-->
[Mô hình tuyến tính bậc nhất]{.kicker}

<!--en:e28c9c4b-->
- **Tính khả vi nhiều biến:** $\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$.

<!--en:980d5a1e-->
- **Vì sao đạo hàm riêng ấn định ánh xạ tuyến tính:** Thăm dò dọc theo $\boldsymbol{\epsilon} = h\mathbf{e}_i$ buộc $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$, suy ra $\Lambda(\boldsymbol{\epsilon}) = \sum_i \epsilon_i \frac{\partial\ell}{\partial w_i}$.

<!--en:0f527002-->
- **Dự đoán bước đồng thời tại $(0, \log 2)$:** Bước dịch $\boldsymbol{\epsilon} = (0.01, -0.03)$ dự đoán $\Delta f \approx \tfrac{1}{3}(0.01) + \tfrac{2}{3}(-0.03) = -0.01667$.

<!--en:2ed3f7f0-->
::: {.slide title="Vì sao chỉ có các đạo hàm riêng thôi là chưa đủ"}

<!--en:2287b2d2-->
[Cạm bẫy tính khả vi]{.kicker}

<!--en:31485fc9-->
- **Sống núi bệnh lý $f(x, y) = \frac{2xy}{x^2+y^2}$ ($f(0,0)=0$):** Triệt tiêu đồng nhất trên cả hai trục tọa độ ($\partial_x f(0,0) = \partial_y f(0,0) = 0$), nhưng lại bằng $1$ dọc theo đường chéo $y = x \neq 0$.

<!--en:9897e685-->
- **Điều kiện đủ lớp $C^1$:** Nếu mọi đạo hàm riêng đều tồn tại trong một lân cận của $\mathbf{w}$ và **liên tục** tại $\mathbf{w}$, thì $\ell$ chắc chắn khả vi tại $\mathbf{w}$.

<!--en:041912a5-->
::: {.slide title="Kiểm tra thực nghiệm: sai số tuyến tính co nhỏ theo O(‖ε‖²)"}

<!--en:1b718c47-->
[Kiểm chứng số]{.kicker}

<!--en:68524fd6-->
Tính khả vi chỉ hứa hẹn sai số xấp xỉ tuyến tính thuộc bậc $o(\|\boldsymbol{\epsilon}\|)$, nhưng với các hàm trơn như log-sum-exp, giảm bước dịch $\boldsymbol{\epsilon} = (0.01, -0.03)$ đi mười lần làm khoảng lệch co nhỏ đi một trăm lần:

<!--en:6487f384-->
Tại $\|\boldsymbol{\epsilon}\| = 3.2 \times 10^{-2}$, mô hình tuyến tính lệch $1.786 \times 10^{-4}$; thu nhỏ $\|\boldsymbol{\epsilon}\|$ đi $10\times$ và $100\times$ kéo khoảng lệch xuống $1.779 \times 10^{-6}$ rồi $1.778 \times 10^{-8}$, minh chứng tốc độ suy giảm sai số bậc hai $O(\|\boldsymbol{\epsilon}\|^2)$.

<!--en:c81fbf5f-->
::: {.slide title="Đạo hàm theo hướng: độ dốc dọc theo tia bất kỳ"}

<!--en:4d2b930e-->
[Hình chiếu của gradient]{.kicker}

<!--en:3328504c-->
- **Công thức đạo hàm theo hướng:** Với mọi vector đơn vị $\mathbf{u}$ ($\|\mathbf{u}\|_2 = 1$), ta có $D_{\mathbf{u}}\ell(\mathbf{w}) = \lim_{h \to 0}\frac{\ell(\mathbf{w}+h\mathbf{u})-\ell(\mathbf{w})}{h} = \mathbf{u}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w})$.

<!--en:47c9c10f-->
- **Ba tia xuất phát từ $(0, \log 2)$ với $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$:**
  - Tia tịnh tiến $(1, 1)/\sqrt{2}$ cho $+1/\sqrt{2} \approx +0.707$.
  - Hướng giảm dốc nhất $-(1, 2)/\sqrt{5}$ cho $-\sqrt{5}/3 \approx -0.745$.
  - Tiếp tuyến đường đồng mức $(2, -1)/\sqrt{5}$ cho $0$.

<!--en:2b09798f-->
::: {.slide title="Hướng giảm dốc nhất qua bất đẳng thức Cauchy–Schwarz"}

<!--en:106df48d-->
[Tối ưu hóa bậc nhất]{.kicker}

<!--en:f33723a9-->
- **Cận Cauchy–Schwarz trên độ dốc theo hướng:** Với mọi vector đơn vị $\mathbf{v}$ ($\|\mathbf{v}\|_2 = 1$),
  $$-\|\nabla \ell\|_2 \le \mathbf{v} \cdot \nabla \ell \le \|\nabla \ell\|_2$$

<!--en:c5c10359-->
- **Hai hướng dốc nhất duy nhất:** Cận trên đạt duy nhất tại $\mathbf{v} = +\nabla \ell / \|\nabla \ell\|_2$ (tăng dốc nhất) và cận dưới đạt duy nhất tại $\mathbf{v} = -\nabla \ell / \|\nabla \ell\|_2$ (giảm dốc nhất).

<!--en:650d5635-->
- **Sự phụ thuộc vào chuẩn (SGD so với Adam):** Khái niệm "dốc nhất" phụ thuộc vào chuẩn ràng buộc bước đi: dưới ràng buộc hình hộp chuẩn $\ell_\infty$ là $\|\mathbf{v}\|_\infty \le 1$, bước giảm dốc nhất theo từng tọa độ là $-\operatorname{sign}(\nabla \ell)$, rất gần với bước cập nhật chuẩn hóa của Adam.

<!--en:180fe76d-->
::: {.slide title="Gradient vuông góc với các tập mức"}

<!--en:33e43f76-->
[Hình học đường đồng mức]{.kicker}

<!--en:a4a0c32b-->
- **Chứng minh qua đường cong trên tập mức:** Với mọi đường cong $\boldsymbol{\gamma}(t)$ nằm trong $\{\ell(\mathbf{x}) = c\}$ thỏa mãn $\boldsymbol{\gamma}(0) = \mathbf{x}$ và vận tốc $\mathbf{v} = \boldsymbol{\gamma}'(0)$, lấy đạo hàm $\ell(\boldsymbol{\gamma}(t)) = c$ cho $0 = \mathbf{v}\cdot\nabla\ell(\mathbf{x})$.

<!--en:5a4c17df-->
- **Kiểm tra trên LSE tại $(0, \log 2)$:** Đường đồng mức $e^x + e^y = 3$ có tiếp tuyến $\mathbf{v} = (e^y, -e^x) = (2, -1)$, trực giao với $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$.

<!--en:ad11918a-->
::: {.slide title="Mặt phẳng tiếp diện của mặt mất mát"}

<!--en:d3267e4f-->
[Tuyến tính hóa mặt cong]{.kicker}

<!--en:5c66016f-->
- **Đồ thị của xấp xỉ tuyến tính:** Bỏ phần dư $o(\|\mathbf{x} - \mathbf{x}_0\|)$ khỏi khai triển bậc nhất xác định **mặt phẳng tiếp diện** của mặt cong $z = f(\mathbf{x})$ tại $\mathbf{x}_0$:
  $$z = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0)$$

<!--en:7fcb4898-->
- **Pháp tuyến mặt cong 3 chiều so với pháp tuyến đường đồng mức 2 chiều:** Viết lại phương trình mặt phẳng thành $\nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$ cho thấy $[\nabla f(\mathbf{x}_0), -1]^\top$ (hoặc $[-\nabla f(\mathbf{x}_0), 1]^\top$) là vector pháp tuyến của mặt phẳng tiếp diện trong không gian $(\mathbf{x}, z)$.

<!--en:fa432f02-->
- **Lát cắt nằm ngang:** Chiếu vector pháp tuyến 3 chiều đó xuống mặt phẳng đáy sẽ bỏ đi thành phần tọa độ $z$, để lại $\nabla f(\mathbf{x}_0)$ vuông góc với đường đồng mức.

<!--en:b49993f4-->
::: {.slide title="Điểm tới hạn và bước kiểm tra sự tồn tại cực trị toàn cục"}

<!--en:1bcd4dc3-->
[Điều kiện tối ưu bậc nhất]{.kicker}

<!--en:753637cc-->
- **Điểm tới hạn ($\nabla f(\mathbf{x}_0) = \mathbf{0}$):** Với $\psi(x, y) = x e^{-x^2 - y^2}$, đặt $\nabla\psi = \mathbf{0}$ buộc $y = 0$ và $x = \pm 1/\sqrt{2}$ ($\psi \approx \mp 0.4289$).

<!--en:20d50000-->
- **Vì sao kiểm tra toàn cục là bắt buộc:** Riêng điều kiện $\nabla f = \mathbf{0}$ không chứng minh được cực tiểu tồn tại (như $x^3$ tại $0$).

<!--en:b841664c-->
- **Chặn ngoài hình tròn compact:** Bên ngoài bán kính $R = 2$, ta có $|\psi| \le 2e^{-4} < 0.04$, nên định lý giá trị cực trị chứng nhận $(-1/\sqrt{2}, 0)$ là điểm cực tiểu toàn cục.

<!--en:dad70a1a-->
::: {.slide title="Ma trận Hesse và độ cong của hàm log-sum-exp"}

<!--en:c0496c30-->
[Đạo hàm riêng cấp hai]{.kicker}

<!--en:3e5b35a0-->
- **Phần tử ma trận Hesse:** $[\mathbf{H}_f(\mathbf{x})]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x})$ đo tốc độ biến thiên của độ dốc thứ $j$ khi đi dọc theo trục thứ $i$.

<!--en:135dcc7e-->
- **Ma trận Hesse của log-sum-exp:** Lấy đạo hàm $p_i = e^{x_i}/\sum_k e^{x_k}$ cho $\mathbf{H}_f(\mathbf{x}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$.

<!--en:b190d2df-->
- **Phổ tại $(0, \log 2)$:** Trị riêng $0$ dọc theo $(1, 1)^\top$ (tia tịnh tiến phẳng) và $\tfrac{4}{9}$ dọc theo $(1, -1)^\top$.

<!--en:02a899d7-->
::: {.slide title="Tính đối xứng của ma trận Hesse: định lý Clairaut–Schwarz"}

<!--en:eb70e62e-->
[Đạo hàm riêng hỗn hợp]{.kicker}

<!--en:4f61e472-->
- **Định lý Clairaut–Schwarz:** Khi hai đạo hàm riêng hỗn hợp $\partial^2_{ij}f$ và $\partial^2_{ji}f$ liên tục tại $\mathbf{x}$ thì chúng bằng nhau, nên $\mathbf{H}_f(\mathbf{x}) = \mathbf{H}_f(\mathbf{x})^\top$.

<!--en:e775a1aa-->
- **Chứng minh qua sai phân cấp hai đối xứng:** Cả hai thứ tự đạo hàm đều là giới hạn của cùng một tỷ số bốn góc $\Delta_h$ đối xứng giữa $i \leftrightarrow j$.

<!--en:57e24984-->
- **Hệ quả từ định lý phổ:** Mọi ma trận Hesse của hàm lớp $C^2$ đều có các trị riêng thực và cơ sở riêng trực chuẩn.

<!--en:eb0abae3-->
::: {.slide title="Khai triển Taylor bậc hai cho hàm nhiều biến"}

<!--en:88aa9790-->
[Xấp xỉ bậc hai]{.kicker}

<!--en:3d4f3430-->
- **Đưa về lát cắt một chiều ($\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$):** $\varphi'(t) = \nabla f\cdot\boldsymbol{\delta}$ và $\varphi''(t) = \boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$.

<!--en:82879b0a-->
- **Dạng Lagrange chính xác:** $f(\mathbf{x}_0 + \boldsymbol{\delta}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$ với $\boldsymbol{\xi}$ nằm trên đoạn nối.

<!--en:8fe5c80c-->
- **Lòng chảo bậc hai cục bộ:** Thay $\mathbf{H}_f(\boldsymbol{\xi})$ bằng $\mathbf{H}_f(\mathbf{x}_0)$ để lại phần dư bậc $o(\|\boldsymbol{\delta}\|^2)$ (và bậc $O(\|\boldsymbol{\delta}\|^3)$ khi hàm thuộc lớp $C^3$).

<!--en:9b515222-->
::: {.slide title="Dự đoán khoảng lệch của mô hình tuyến tính nhờ ma trận Hesse"}

<!--en:fc917b85-->
[Độ chính xác bậc hai]{.kicker}

<!--en:63962d6f-->
Với hàm log-sum-exp tại $(0, \log 2)$ và bước dịch $\boldsymbol{\epsilon} = (0.01, -0.03)$, số hạng bậc hai $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon} = \tfrac{1}{9}(\epsilon_1 - \epsilon_2)^2$ $= \tfrac{1}{9}(0.04)^2$ $\approx 1.7778 \times 10^{-4}$ dự đoán khoảng lệch đo được $1.786 \times 10^{-4}$ chính xác tới hai chữ số (sai khác trong vòng 0.5%):

<!--en:0c325ce8-->
Phần chênh dư nhỏ xíu ($\approx 8 \times 10^{-7}$) giữa khoảng lệch thực và $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon}$ chính là số hạng Taylor bậc ba $O(\|\boldsymbol{\epsilon}\|^3)$, giảm đi một nghìn lần mỗi khi $\|\boldsymbol{\epsilon}\|$ co nhỏ mười lần.

<!--en:a055ef9d-->
::: {.slide title="Trực quan hóa mặt cong và lòng chảo Taylor bậc hai"}

<!--en:a5996e51-->
[Khớp bậc hai trong không gian 3 chiều]{.kicker}

<!--en:208711af-->
- **Mô hình bậc hai của $\psi(x, y) = x e^{-x^2 - y^2}$ tại $(-1, 0)$:** Với $\psi(-1, 0) = -e^{-1}$, $\nabla \psi(-1, 0) = (-e^{-1}, 0)^\top$ và $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$, đa thức Taylor bậc hai có dạng:
  $$q(x, y) = e^{-1}\bigl(-1 - (x + 1) + (x + 1)^2 + y^2\bigr)$$

<!--en:e4142b94-->
- **Sự trùng khớp hình học:** Ở gần $(-1, 0)$, mặt cong $z = \psi(x, y)$ (màu xanh) và paraboloid Taylor $z = q(x, y)$ (màu cam) trùng nhau cả về giá trị, gradient lẫn độ cong.

<!--en:568bfc03-->
::: {.slide title="Kiểm chứng quy luật phần dư bậc ba của lòng chảo Taylor"}

<!--en:8283c3dc-->
[Phần dư bậc ba]{.kicker}

<!--en:06e1dc4b-->
Tính $\psi(x, y)$ cùng xấp xỉ bậc hai $q(x, y)$ tại các điểm $(-1 + d, d)$ dịch khỏi $(-1, 0)$ xác nhận rằng phần dư tỷ lệ theo $O(d^3)$:

<!--en:e8bd4623-->
Nhân đôi bước dịch tọa độ $d$ từ $0.05$ lên $0.10$ làm khoảng lệch $|\psi - q|$ tăng gần $8 = 2^3$ lần ($0.000119 \to 0.000921$). Nhảy thẳng tới điểm cực tiểu của mô hình bậc hai cục bộ này ở mỗi bước lặp chính là phương pháp Newton nhiều biến.

<!--en:2b9d7c63-->
::: {.slide title="Tiêu chuẩn đạo hàm bậc hai qua các trị riêng"}

<!--en:4115ea21-->
[Phân loại điểm tới hạn]{.kicker}

<!--en:df1d8a8c-->
Tại điểm tới hạn $\nabla f(\mathbf{x}_0) = \mathbf{0}$, khai triển $\mathbf{v}$ theo cơ sở riêng trực chuẩn $\{(\lambda_i, \mathbf{q}_i)\}$ của ma trận Hesse đối xứng $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$ sẽ chéo hóa dạng toàn phương:

<!--en:b6fb7f74-->
**Mệnh đề (điều kiện tối ưu bậc hai tại $\nabla f(\mathbf{x}_0) = \mathbf{0}$):**

<!--en:f1a17e96-->
1. **Điều kiện cần cho cực tiểu địa phương:** Nếu $\mathbf{x}_0$ là cực tiểu địa phương, thì $\mathbf{H} \succeq 0$ (mọi $\lambda_i \ge 0$).

<!--en:5437e4c3-->
2. **Điều kiện đủ cho cực tiểu địa phương chặt:** Nếu $\mathbf{H} \succ 0$ (mọi $\lambda_i > 0$), thì với $\boldsymbol{\delta} \ne \mathbf{0}$ đủ nhỏ, $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac{1}{4}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$, nên $\mathbf{x}_0$ là cực tiểu địa phương chặt (và nếu $\mathbf{H} \prec 0$ thì là cực đại địa phương chặt).

<!--en:050c2b4f-->
3. **Điểm yên ngựa:** Nếu $\mathbf{H}$ có cả trị riêng dương nghiêm ngặt lẫn trị riêng âm nghiêm ngặt, $f$ tăng dọc theo các vector riêng dương và giảm dọc theo các vector riêng âm, nên $\mathbf{x}_0$ là **điểm yên ngựa**.

<!--en:e1914550-->
::: {.slide title="Bốn chế độ độ cong tại điểm tới hạn"}

<!--en:b8d63b39-->
[Phân loại hình học]{.kicker}

<!--en:bf2979a1-->
- **(a) $\mathbf{H} \succ 0$ (cực tiểu địa phương):** Mọi trị riêng đều dương ($\psi$ tại $(-1/\sqrt{2}, 0)$); đường đồng mức là các elip khép kín và $-\mathbf{H}\mathbf{v}$ chụm vào tâm.

<!--en:9688b44b-->
- **(b) $\mathbf{H} \prec 0$ (cực đại địa phương):** Mọi trị riêng đều âm ($\psi$ tại $(+1/\sqrt{2}, 0)$); mặt cong uốn xuống theo mọi hướng.

<!--en:cc85f50d-->
- **(c) $\mathbf{H}$ không xác định dấu (điểm yên ngựa):** Trị riêng trái dấu ($\lambda = \pm 4$ trên $x^4 + y^4 - 4xy$ tại $\mathbf{0}$); các đường đồng mức hyperbol chảy vào theo một trục và tỏa ra theo trục kia.

<!--en:92161b68-->
- **(d) $\mathbf{H}$ bán xác định suy biến (không kết luận được):** Trị riêng bằng không nhường quyền chi phối cho các số hạng bậc cao ($x^2 + y^4$ là cực tiểu, $x^2 - y^4$ là yên ngựa, dù cả hai đều có $\mathbf{H}(\mathbf{0}) = \operatorname{diag}(2, 0)$).

<!--en:2ab5fd70-->
::: {.slide title="Phân loại bằng số và cạm bẫy hướng phẳng"}

<!--en:de9e7a8c-->
[Ma trận Hesse sai phân hữu hạn]{.kicker}

<!--en:c3d2a13b-->
Tính ma trận Hesse kích thước $2 \times 2$ từ sai phân trung tâm cấp hai và phân loại điểm tới hạn theo trị riêng đòi hỏi ngưỡng dung sai dương `tol` để sai số cắt cụt của sai phân hữu hạn dọc theo các hướng phẳng bậc bốn không bị nhận nhầm là độ cong thực sự:

<!--en:27a54583-->
Trên rãnh $x^2 + y^4$ tại $(0, 0)$, đạo hàm riêng cấp hai thực $\partial_{yy} f(0, 0)$ bằng $0$, nhưng sai phân hữu hạn với bước $h = 10^{-4}$ lại trả về $2h^2 = 2 \times 10^{-8} > 0$. Đặt `tol=1e-6` giúp gắn nhãn chính xác phép thử bậc hai là **không kết luận được**.

<!--en:22b609ce-->
::: {.slide title="Vì sao điểm yên ngựa thống trị cảnh quan nhiều chiều"}

<!--en:35911c1c-->
[Lý thuyết ma trận ngẫu nhiên]{.kicker}

<!--en:4684577f-->
- **Lực đẩy giữa các trị riêng trong ma trận Hesse ngẫu nhiên:** Trong không gian $n$ chiều, cực tiểu địa phương đòi hỏi cả $n$ trị riêng cùng dương. Với ma trận đối xứng ngẫu nhiên GOE, $P(\mathbf{H} \succ 0) \sim \exp(-\frac{\ln 3}{4}n^2) \ll 2^{-n}$.

<!--en:2c53a462-->
- **Mất mát so với chỉ số yên ngựa (Dauphin và cộng sự, 2014):** Các điểm tới hạn có mất mát cao áp đảo là điểm yên ngựa (tỷ lệ $\lambda_i$ âm lớn), trong khi các cực tiểu địa phương tập trung sát sàn mất mát cực tiểu toàn cục.

<!--en:4cd049ec-->
::: {.slide title="Tối ưu hóa có ràng buộc và nhân tử Lagrange"}

<!--en:ef374ef9-->
[Mặt ràng buộc]{.kicker}

<!--en:3dc97455-->
- **Thu hẹp $\mathbf{x}$ trên $\{g(\mathbf{x}) = c\}$:** Tại điểm tối ưu địa phương có ràng buộc $\mathbf{x}^\star$, mọi dịch chuyển $\mathbf{v}$ tiếp tuyến với mặt ràng buộc đều không được làm thay đổi $f$ ở bậc nhất, nên $\mathbf{v} \cdot \nabla f(\mathbf{x}^\star) = 0$.

<!--en:289f71f3-->
- **Hai gradient song hành tại điểm tiếp xúc:** Vì $\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$ vuông góc với mặt ràng buộc, mọi vector trực giao với $\nabla g(\mathbf{x}^\star)$ cũng trực giao với $\nabla f(\mathbf{x}^\star)$, buộc thỏa mãn **điều kiện Lagrange**:
  $$\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$$

<!--en:319f81f9-->
- **Ví dụ minh họa ($\min x^2 + y^2$ trên $xy = 1$):** Hệ $(2x, 2y) = \mu(y, x)$ kèm $xy = 1$ cho $\mu = 2$ và hai điểm gần gốc nhất $\pm(1, 1)$ với bình phương khoảng cách bằng $2$.

<!--en:ba3d41c5-->
::: {.slide title="Kiểm tra khái niệm: giải tích nhiều biến"}

<!--en:b6d9a92f-->
[Ôn tập và thực hành]{.kicker}

<!--en:2102d872-->
Hãy kiểm tra mức độ nắm vững đạo hàm theo hướng, trị riêng ma trận Hesse và nhân tử Lagrange:

<!--en:f9c4ee5f-->
1. **Đạo hàm theo hướng và tập mức:** Tại $(0, \log 2)$, hàm log-sum-exp có $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$. Giá trị lớn nhất có thể của đạo hàm theo hướng $D_{\mathbf{u}}f$ trên mọi vector đơn vị $\mathbf{u}$ bằng bao nhiêu, và đạt được dọc theo vector đơn vị $\mathbf{u}$ nào?

<!--en:44261c89-->
2. **Phân loại bằng ma trận Hesse:** Giả sử $\nabla f(\mathbf{x}_0) = \mathbf{0}$ và $\mathbf{H}_f(\mathbf{x}_0) = \begin{bmatrix} 1 & 3 \\ 3 & 1 \end{bmatrix}$. Điểm $\mathbf{x}_0$ là cực tiểu địa phương, cực đại địa phương hay điểm yên ngựa?

<!--en:37c65462-->
3. **Nhân tử Lagrange cho bài toán entropy cực đại:** Cực đại hóa $\mathbf{z} \cdot \mathbf{p} - \sum_i p_i \log p_i$ dưới ràng buộc $g(\mathbf{p}) = \sum_i p_i = 1$ dẫn tới điều kiện $z_i - \log p_i - 1 = \mu$. Phân phối xác suất $\mathbf{p}^\star$ nào là nghiệm của bài toán?

<!--en:557b98b6-->
**Đáp án:**

<!--en:d4e69fb7-->
1. Theo bất đẳng thức Cauchy–Schwarz, đạo hàm theo hướng lớn nhất bằng $\|\nabla f\|_2 = \sqrt{(1/3)^2 + (2/3)^2} = \sqrt{5}/3 \approx 0.745$, đạt được dọc theo $\mathbf{u} = \nabla f / \|\nabla f\|_2 = \frac{1}{\sqrt{5}}(1, 2)^\top$.

<!--en:a0acc007-->
2. Ma trận $\mathbf{H}_f(\mathbf{x}_0)$ có vết bằng $2$ và định thức bằng $1 - 9 = -8 < 0$ (hai trị riêng là $\lambda_1 = 4 > 0$ dọc theo $(1,1)^\top$ và $\lambda_2 = -2 < 0$ dọc theo $(1,-1)^\top$). Vì hai trị riêng trái dấu, $\mathbf{x}_0$ là **điểm yên ngựa** bất chấp các phần tử trên đường chéo đều dương.

<!--en:53acb240-->
3. Giải $z_i - \log p_i - 1 = \mu$ cho $p_i = e^{z_i - 1 - \mu} \propto e^{z_i}$; chuẩn hóa theo điều kiện $\sum_i p_i = 1$ thu được phân phối **softmax** là $p_i^\star = e^{z_i} / \sum_k e^{z_k}$.

<!--en:7555a790-->
::: {.slide title="Tóm tắt: bộ công cụ giải tích nhiều biến"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:3eff081a-->
| Đối tượng / quy tắc toán học | Công thức và điều kiện | Ý nghĩa hình học và học sâu |

<!--en:23f07d28-->
| **Mô hình tuyến tính nhiều biến** | $\ell(\mathbf{w}+\boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$ | Nghiệm đúng khi các đạo hàm riêng liên tục ($C^1$); dự đoán bước dịch trọng số đồng thời |

<!--en:1b16d638-->
| **Đạo hàm theo hướng** | $D_{\mathbf{u}}\ell(\mathbf{w}) = \mathbf{u} \cdot \nabla_{\mathbf{w}}\ell(\mathbf{w})$ ($\|\mathbf{u}\|_2 = 1$) | Độ dốc tức thời dọc theo tia $\mathbf{u}$; bị chặn trong $[-\|\nabla\ell\|_2, +\|\nabla\ell\|_2]$ |

<!--en:68cf66de-->
| **Giảm dốc nhất và đồng mức** | $\mathbf{u}^\star = -\nabla\ell / \|\nabla\ell\|_2$; $\mathbf{v}_{\text{tangent}} \cdot \nabla\ell = 0$ | $-\nabla\ell$ hướng xuống dốc và vuông góc với các tập mức $\{\ell = c\}$ |

<!--en:5ccef131-->
| **Ma trận Hesse đối xứng $\mathbf{H}_f$** | $[\mathbf{H}_f]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial^2 f}{\partial x_j \partial x_i}$ | Nắm bắt độ cong mặt hàm; với log-sum-exp thì $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ |

<!--en:d9329394-->
| **Mô hình Taylor bậc hai** | $f(\mathbf{x}_0+\boldsymbol{\delta}) \approx f(\mathbf{x}_0) + \nabla f\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$ | Lòng chảo bậc hai cục bộ; giải thích khoảng lệch $O(\|\boldsymbol{\delta}\|^2)$ của mặt phẳng tiếp diện |

<!--en:0045b466-->
| **Tiêu chuẩn đạo hàm bậc hai** | $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \sum_i \lambda_i (\mathbf{q}_i^\top\mathbf{v})^2$ tại $\nabla f(\mathbf{x}_0)=\mathbf{0}$ | $\lambda_i > 0 \Rightarrow$ cực tiểu chặt; $\lambda_i < 0 \Rightarrow$ cực đại chặt; trái dấu $\Rightarrow$ yên ngựa |

<!--en:5a5a07b6-->
| **Nhân tử Lagrange** | $\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$ trên $g(\mathbf{x}) = c$ | Tập mức của $f$ tiếp xúc mặt ràng buộc ($\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$) |
