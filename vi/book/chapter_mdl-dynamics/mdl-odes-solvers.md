<!--en:ac979613-->
# Phương trình vi phân thường

<!--en:bd4e339e-->
Một bước hạ gradient, một khối phần dư và một bước của bộ lấy mẫu khuếch tán đều có điểm chung như phần mở đầu chương đã nêu: mỗi phép cập nhật là một bước dịch chuyển ngắn dọc theo mũi tên cho biết tốc độ biến thiên của trạng thái. Mục tiếp theo sẽ hỏi những bước rời rạc đó chính xác tới đâu. Còn mục này hỏi: chúng là các bước xấp xỉ *của đối tượng nào*? Giả sử tại mọi điểm trong không gian đều gắn sẵn một vận tốc – giống như gió trên bản đồ thời tiết – rồi ta thả một quả khinh khí cầu vào đó. Quỹ đạo của nó có hoàn toàn xác định không? Hai quả khinh khí cầu thả từ cùng một vị trí có thể tách rời nhau không? Ta có suy ngược được vị trí của nó cách đây một giờ không? Và cuối cùng nó sẽ đi về đâu?

<!--en:0ee53314-->
Các định luật Newton năm 1687 thuộc đúng kiểu quy luật này: chúng cho biết trạng thái của vật thể biến thiên ra sao chứ không cho sẵn vị trí tương lai của vật. Tính duy nhất nghiệm của một quy luật như vậy không hề hiển nhiên. Định lý bảo đảm điều đó – do Picard và Lindelöf chứng minh vào thập niên 1890 – đòi hỏi vận tốc không thay đổi quá đột ngột từ điểm này sang điểm kế cận, và lát nữa ta sẽ gặp một quy luật trông rất vô hại nhưng lại vi phạm điều kiện ấy.

<!--en:ae83bcd0-->
Các mô hình học sâu cần đến định lý này. Khi mạng nơ-ron cung cấp trường vận tốc còn đầu ra của mô hình là vị trí đích mà chuyển động đưa đầu vào tới, tính duy nhất nghiệm bảo đảm đầu ra là một hàm số xác định của đầu vào, và chạy ngược chuyển động sẽ cho ánh xạ ngược của hàm đó – điều mà một dòng sinh dữ liệu bắt buộc phải có. Với quy luật tuyến tính, ta còn làm được nhiều hơn thế và viết ra thẳng nghiệm tường minh. Các trị riêng của ma trận hệ số cho biết chuyển động tắt dần, phình to hay quay vòng; khả năng ghi nhớ của mô hình không gian trạng thái (:numref:`sec_ssm`) cũng như sự hội tụ của một quá trình huấn luyện đều đọc được từ các trị riêng này.

<!--en:e1e96b0c-->
Chúng ta bắt đầu bằng hai chuyển động giải được bằng tay, chứng minh định lý tồn tại và duy nhất, rồi giải trọn vẹn hệ phương trình tuyến tính. Mọi nội dung về sau đều tựa trên hai kết quả cốt lõi: một quy luật vận tốc biến thiên êm ái có duy nhất một quỹ đạo đi qua mỗi điểm, và phần thực của các trị riêng trong quy luật tuyến tính quyết định chuyển động có tắt dần hay không. Hai tiểu mục cuối – bàn về một hệ tắt dần nhưng lại phình to tạm thời trước khi tắt hẳn và về con lắc đơn – có thể bỏ qua trong lần đọc đầu tiên.

<!--en:599e8650-->
## Trường vector và dòng

<!--en:2f9a9cca-->
### Suy giảm, phép quay và xoắn ốc

<!--en:8b01ff8c-->
Chuyển động đơn giản nhất là *suy giảm*. Quy luật "tiến về điểm không với tốc độ tỷ lệ thuận với khoảng cách" viết thành phương trình $\dot x=-x$, trong đó dấu chấm trên đầu ký hiệu đạo hàm theo thời gian. Nghiệm của nó xuất phát từ $x(0)=x_0$ là

<!--en:a9000deb-->
như có thể kiểm tra ngay bằng cách lấy đạo hàm: $\dot x=-e^{-t}x_0=-x$. Sau mỗi đơn vị thời gian, khoảng cách tới gốc tọa độ nhân thêm hệ số $e^{-1}\approx0.37$.

<!--en:667375d6-->
Tiếp theo là *phép quay*. Trên mặt phẳng, hãy đặt vận tốc bằng chính vector vị trí quay đi một góc vuông:

<!--en:f7768700-->
tức là $\dot x_1=-x_2$ và $\dot x_2=x_1$. Vector vận tốc vuông góc với vector vị trí vì $\mathbf x^\top\mathbf K\mathbf x=-x_1x_2+x_2x_1=0$, nên độ dài của $\mathbf x$ không bao giờ thay đổi:

<!--en:9ea145aa-->
Điểm trạng thái chuyển động trên một đường tròn, và vì tốc độ dài $\|\mathbf K\mathbf x\|$ bằng đúng bán kính $\|\mathbf x\|$, nó quay được một radian trong mỗi đơn vị thời gian: đi trọn một vòng mất thời gian $2\pi$.

<!--en:966ce3da-->
Cộng một nửa tốc độ suy giảm vào phép quay tạo ra phương trình làm ví dụ xuyên suốt cho mục này và hai mục kế tiếp:

<!--en:2ec604b3-->
Thành phần quay không làm đổi độ dài còn thành phần suy giảm kéo nó co lại: $\tfrac{d}{dt}\|\mathbf x\|^2=2\mathbf x^\top\mathbf A\mathbf x
=-\|\mathbf x\|^2$. Đây lại là phương trình suy giảm nhưng áp dụng cho bình phương độ dài, nên $\|\mathbf x(t)\|^2=e^{-t}\|\mathbf x_0\|^2$ và $\|\mathbf x(t)\|=e^{-t/2}\|\mathbf x_0\|$. Điểm trạng thái giảm độ dài với tốc độ $\tfrac12$ trong khi vẫn quay với tốc độ góc đơn vị: nó xoắn dần vào gốc tọa độ (:numref:`fig_mdl-dyn-ode-field`). Các trị riêng của $\mathbf A$ là $-0.5\pm\mathrm i$. Phần thực $-\tfrac12$ cho tốc độ suy giảm còn phần ảo $\pm1$ cho tốc độ góc. Điều này không phải sự trùng hợp: :numref:`sec_mdl-linear-odes-stability` sẽ chỉ ra rằng mọi hệ phương trình tuyến tính thuộc dạng này đều là tổng của các thành phần suy giảm, tăng trưởng và quay vòng, mỗi trị riêng ứng với một thành phần.

<!--en:f91522e7-->
![ODE dưới góc nhìn trường vận tốc. Các mũi tên mờ trên lưới biểu diễn trường $\mathbf{f}(\mathbf{x})=\mathbf{A}\mathbf{x}$ với $\mathbf{A}=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$ và các trị riêng $-0.5\pm\mathrm{i}$. Hai đường cong màu là hai quỹ đạo: mỗi đường đi theo mũi tên cục bộ tại mọi thời điểm và xoắn vào gốc tọa độ – điểm duy nhất nơi trường triệt tiêu (điểm bất động).](../img/mdl-dyn-ode-field.svg)

<!--en:8473b749-->
### Bài toán giá trị đầu

<!--en:d8a01198-->
Phần lớn quy luật chuyển động không tuyến tính, nên ta cần một dạng tổng quát bao quát tất cả. Bài toán tổng quát cho trước một quy luật vận tốc và một điểm xuất phát:

<!--en:2370ac69-->
Ở đây $\mathbf x(t)\in\mathbb R^d$ là vector trạng thái. Hàm $\mathbf f:\mathbb R^d\times\mathbb R\to\mathbb R^d$ là một **trường vector**: nó gắn một mũi tên vào mỗi điểm tại mỗi thời điểm. Một **quỹ đạo** là đường cong khả vi có tiếp tuyến tại mỗi thời điểm trùng với mũi tên tại vị trí hiện tại của nó.

<!--en:bc7cc0b4-->
Vector $\mathbf x_0$ là **giá trị đầu**, và :eqref:`eq_mdl-ode-ivp` được gọi là **bài toán giá trị đầu**. Khi $\mathbf f$ không phụ thuộc vào $t$, hệ được gọi là **tự trị**: các mũi tên đứng yên và chỉ có trạng thái di chuyển. Chuyển động suy giảm, phép quay và xoắn ốc lần lượt là các trường tự trị $\mathbf f(\mathbf x)=-\mathbf x$, $\mathbf K\mathbf x$ và $\mathbf A\mathbf x$. Bản đồ thời tiết thì không tự trị, bởi gió đổi chiều ngay trong lúc khinh khí cầu đang bay.

<!--en:b719a2ba-->
Lấy tích phân hai vế từ $0$ đến $t$ (:numref:`sec_mdl-integral_calculus`) cho ta **dạng tích phân** tương đương:

<!--en:63fe6b33-->
Nghiệm bằng điểm xuất phát cộng với vận tốc tích lũy dọc đường. Đường đi chưa biết xuất hiện ở cả hai vế nên đây vẫn là một phương trình chứ chưa phải công thức nghiệm tường minh, nhưng phép chứng minh tồn tại nghiệm bên dưới sẽ làm việc trực tiếp trên dạng này.

<!--en:35f1e2e1-->
### Tính tồn tại và duy nhất

<!--en:a76ea117-->
Liệu mọi bài toán giá trị đầu có luôn có nghiệm và chỉ một nghiệm duy nhất không? Không phải lúc nào cũng vậy. Xét $\dot x=\sqrt{|x|}$ xuất phát từ $x_0=0$. Đường hằng $x\equiv0$ là một nghiệm. Nhưng với mọi thời gian chờ $c\ge0$, hàm số sau cũng là nghiệm:

<!--en:278b3773-->
vì $\dot x_c=(t-c)/2=\sqrt{x_c}$ với mọi $t>c$. Một chất điểm đang đứng yên có thể rời gốc tọa độ vào bất kỳ lúc nào. Họ các nghiệm xòe ra từ trục hoành, mỗi thời điểm khởi hành cho một nhánh (phần (a) của :numref:`fig_mdl-dyn-uniqueness-fan`), và ta sẽ gọi hình ảnh này là *chùm quạt*. Một mô hình định nghĩa bởi trường này sẽ không gán một đầu ra duy nhất cho đầu vào của nó. Thủ phạm là đạo hàm của $\sqrt{|x|}$ không bị chặn tại $0$: một độ lệch nhỏ $x$ lại sinh ra vận tốc $\sqrt{|x|}$ lớn hơn rất nhiều lần.

<!--en:f5768a72-->
![Hai trường vector nằm ngoài phạm vi của định lý bên dưới. (a) Các nghiệm của $\dot{x} = \sqrt{|x|}$ đi qua $x(0) = 0$: nghiệm hằng $x \equiv 0$ cùng một nghiệm parabol $x_c(t) = (t-c)^2/4$ ứng với mỗi thời điểm rời gốc $c$. Độ dốc của $\sqrt{|x|}$ không bị chặn tại gốc tọa độ nên không có hằng số nào chặn được tốc độ biến thiên của vận tốc quanh đó (vi phạm điều kiện Lipschitz của định lý), khiến nghiệm không duy nhất. (b) Các nghiệm của $\dot x = x^2$ xuất phát từ $x_0 = 2$, $1$ và $1/2$ (các chấm tròn). Ở đây độ dốc của trường bị chặn quanh từng điểm nhưng không bị chặn chung bởi một hằng số trên toàn bộ $x$, và mỗi nghiệm $x_0/(1 - x_0 t)$ chỉ tồn tại tới thời điểm hữu hạn $t = 1/x_0$ (đường nét đứt) nơi nó tiến ra vô cùng.](../img/mdl-dyn-uniqueness-fan.svg)

<!--en:9d595415-->
Với một trường đủ tốt, ta có thể dựng nghiệm bằng cách lặp trực tiếp dạng tích phân :eqref:`eq_mdl-ode-integral-form`: đoán một đường đi, đọc các vận tốc mà trường quy định dọc theo đường đó, tích phân chúng từ điểm xuất phát để thu được đường đi mới rồi lặp lại. Quy trình này gọi là **phép lặp Picard**. Với $\dot x=x$ và $x_0=1$, xuất phát từ đường hằng $\varphi_0\equiv1$ rồi đặt $\varphi_{k+1}(t)=1+\int_0^t\varphi_k(s)\,ds$:

<!--en:7e12dc24-->
Dãy hàm lặp hội tụ về nghiệm $e^t$. Trong ví dụ này, mỗi bước lặp cộng thêm đúng một số hạng Taylor của $e^t$; với các trường khác các hàm lặp có dạng khác, nhưng chúng vẫn hội tụ miễn là trường vector không thay đổi quá đột ngột từ điểm này sang điểm khác. Định lý sau đây định nghĩa chính xác thế nào là "quá đột ngột".

<!--en:cb1256c8-->
**Định lý (Picard–Lindelöf).** *Giả sử $\mathbf{f}(\mathbf{x}, t)$ liên tục theo $t$ và liên tục Lipschitz toàn cục theo $\mathbf{x}$: tồn tại hằng số $L$ sao cho*

<!--en:62a8e952-->
*Khi đó bài toán giá trị đầu :eqref:`eq_mdl-ode-ivp` có duy nhất một nghiệm trên đoạn $[0, T]$, với mọi $\mathbf{x}_0$ và mọi $T>0$* :cite:`Coddington.Levinson.1955`.

<!--en:46993648-->
Đây chính là định lý cho phép ta định nghĩa một mô hình bằng trường vector. Hằng số $L$ chặn tốc độ biến thiên tối đa của các mũi tên khi dịch chuyển trong không gian. Trường suy giảm có $L=1$, còn trường tuyến tính $\mathbf A\mathbf x$ có $L=\|\mathbf A\|$, trong đó chuẩn của ma trận ở đây và xuyên suốt cả mục là chuẩn phổ: hệ số kéo giãn vector lớn nhất của ma trận đó (:numref:`subsec_mdl-normal-matrices`). Chùm quạt ở trên là hiện tượng xảy ra khi không tồn tại hằng số $L$ nào như vậy quanh điểm $0$. Phép chứng minh dưới đây chỉ ra rằng dãy lặp Picard hội tụ, và hội tụ về nghiệm duy nhất của bài toán.

<!--en:28dd6e72-->
**Chứng minh.** Một đường cong liên tục $\boldsymbol\varphi$ trên $[0,\delta]$ giải bài toán khi và chỉ khi nó là điểm bất động của **toán tử Picard**

<!--en:f0293896-->
Nói bằng lời, $P$ thực hiện đúng một vòng lặp Picard: đọc vận tốc dọc theo đường đi dự đoán rồi tích lũy từ điểm đầu. (Mọi nghiệm đều thỏa mãn dạng tích phân; ngược lại, theo định lý cơ bản của giải tích, một điểm bất động liên tục sẽ khả vi với đúng đạo hàm và đúng giá trị đầu.)

<!--en:4055bcbd-->
Bước then chốt của chứng minh là đưa cận Lipschitz vào dưới dấu tích phân. Với hai đường đi trên $[0,\delta]$, ký hiệu khoảng cách $d(\boldsymbol\varphi,\boldsymbol\psi)=\max_{t\le\delta}\|\boldsymbol\varphi(t)-\boldsymbol\psi(t)\|$. Khi đó với mọi $t\le\delta$,

<!--en:d089a3c2-->
Chọn $\delta=1/(2L)$, mỗi lần tác động toán tử $P$ sẽ làm giảm một nửa khoảng cách giữa hai đường đi ứng viên bất kỳ.

<!--en:9df1fa46-->
Xuất phát từ đường hằng $\boldsymbol\varphi_0\equiv\mathbf x_0$ và đặt $\boldsymbol\varphi_{k+1}=P\boldsymbol\varphi_k$. Khi đó hai đường lặp liên tiếp lệch nhau tối đa $2^{-k}d(\boldsymbol\varphi_1,\boldsymbol\varphi_0)$, và các độ lệch này cộng lại như một cấp số nhân hội tụ. Vì vậy dãy hàm lặp hội tụ theo khoảng cách $d$ – tức hội tụ đều trên $[0,\delta]$ – về một đường đi giới hạn $\boldsymbol\varphi$. Ở đây ta công nhận một kết quả cơ bản của giải tích: giới hạn đều của dãy hàm liên tục là hàm liên tục. Do $d(P\boldsymbol\varphi_k,P\boldsymbol\varphi)\le\tfrac12d(\boldsymbol\varphi_k,\boldsymbol\varphi)\to0$, dãy đường đi $P\boldsymbol\varphi_k=\boldsymbol\varphi_{k+1}$ vừa hội tụ về $P\boldsymbol\varphi$ vừa hội tụ về $\boldsymbol\varphi$. Suy ra $\boldsymbol\varphi=P\boldsymbol\varphi$: giới hạn thu được là một nghiệm. Nếu có hai nghiệm $\boldsymbol\varphi,\boldsymbol\psi$ thì $d(\boldsymbol\varphi,\boldsymbol\psi)=d(P\boldsymbol\varphi,P\boldsymbol\psi)\le\tfrac12d(\boldsymbol\varphi,\boldsymbol\psi)$, buộc chúng phải trùng nhau.

<!--en:fc07dcde-->
Cuối cùng, ta khởi động lại bài toán tại $t=\delta$ xuất phát từ $\boldsymbol\varphi(\delta)$. Độ dài mỗi chặng $1/(2L)$ không phụ thuộc vào vị trí hiện tại của nghiệm vì hằng số $L$ giữ nguyên ở mọi nơi; do đó chỉ cần ghép $\lceil 2LT\rceil$ mảnh có độ dài này là phủ kín đoạn $[0,T]$ với nghiệm duy nhất trên từng mảnh. $\blacksquare$

<!--en:75ec1886-->
Định lý đòi hỏi hai điều: phải có cận Lipschitz và cận đó phải đúng toàn cục; mỗi yêu cầu ngăn chặn một kiểu đổ vỡ khác nhau. Ví dụ chùm quạt cho thấy hậu quả khi thiếu cận Lipschitz. Còn khi thiếu tính toàn cục của cận, nghiệm có thể bùng nổ ra vô cùng. Trường $\dot x=x^2$ rất trơn và giải được ngay bằng tay. Vì $\tfrac{d}{dt}(-1/x)=\dot x/x^2=1$, đại lượng $-1/x$ tăng đều với tốc độ đơn vị: $-1/x(t)=t-1/x_0$, suy ra

<!--en:d2b4e5c3-->
nghiệm này khi xuất phát từ $x_0>0$ sẽ chạm vô cùng ngay tại thời điểm hữu hạn $t=1/x_0$ (phần (b) của :numref:`fig_mdl-dyn-uniqueness-fan`). Bước cuối cùng của chứng minh giải thích vì sao định lý không bao hàm trường hợp này. Trên đoạn bị chặn $|x|\le\rho$, trường thỏa mãn điều kiện Lipschitz với $L=2\rho$ do $|x^2-y^2|=|x+y|\,|x-y|$. Thế nhưng độ dài mỗi chặng khởi động lại $1/(2L)=1/(4\rho)$ bị co ngắn dần khi nghiệm phình lớn, khiến tổng vô hạn chặng vẫn có thể dừng ở một thời điểm hữu hạn. Một trường chỉ Lipschitz trên các tập bị chặn chỉ bảo đảm sự tồn tại nghiệm trong một khoảng thời gian ngắn.

<!--en:0c163fe6-->
### Ánh xạ dòng

<!--en:7936817d-->
Một mô hình sinh dịch chuyển đồng thời cả một đám mây điểm xuất phát, nên bây giờ ta cố định trường vector và cho điểm đầu thay đổi. Trước hết hãy xét trường hợp đơn giản khi trường không đổi theo thời gian; bài toán ngọn gió thay đổi theo giờ sẽ quay lại ở cuối tiểu mục. Với một trường tự trị và liên tục Lipschitz toàn cục, ta viết

<!--en:ab63f527-->
để chỉ trạng thái tại thời điểm $t$ của quỹ đạo duy nhất xuất phát từ $\mathbf x_0$. **Ánh xạ dòng** $\Phi_t:\mathbb R^d\to\mathbb R^d$ này đẩy toàn bộ không gian tiến thêm một khoảng thời gian $t$ dọc theo các mũi tên.

<!--en:1d1c4ba7-->
Với phương trình suy giảm, ánh xạ dòng là $\Phi_t(x)=e^{-t}x$. Trôi theo dòng trong thời gian $s$ rồi trôi tiếp thời gian $t$ cho $\Phi_t(\Phi_s(x))=e^{-t}e^{-s}x=e^{-(t+s)}x=\Phi_{t+s}(x)$, và $\Phi_{-t}(x)=e^{t}x$ hoàn tác $\Phi_t$. Quy luật hợp thành này đúng cho mọi trường tự trị:

<!--en:c7637be7-->
Lý do là các mũi tên không đổi theo thời gian: đường cong $\tau\mapsto\mathbf x(s+\tau)$ xuất phát tại $\Phi_s(\mathbf x_0)$ và đi theo cùng hệ mũi tên đó, nên nhờ tính duy nhất nghiệm nó buộc phải trùng với quỹ đạo khởi hành từ điểm ấy. Ví dụ suy giảm gợi ý rằng quy luật trên vẫn đúng cho cả thời gian âm. Quả thực như vậy, vì chạy ngược một trường vector chẳng qua là áp dụng cùng định lý trên cho trường đối dấu.

<!--en:f53277a2-->
**Hệ quả (ánh xạ dòng là một song ánh).** *Giả sử $\mathbf f(\mathbf x)$ tự trị và liên tục Lipschitz toàn cục. Khi đó $\Phi_t$ tồn tại với mọi $t\in\mathbb R$, và mỗi $\Phi_t$ là một song ánh trên $\mathbb R^d$ có ánh xạ ngược là $\Phi_{-t}$. Nếu $\mathbf f(\mathbf x,t)$ phụ thuộc thời gian và thỏa mãn các giả thiết của định lý, thì với mọi $T>0$, ánh xạ đưa trạng thái tại thời điểm $0$ tới trạng thái tại thời điểm $T$ là một song ánh trên $\mathbb R^d$.*

<!--en:e3cd9d92-->
**Chứng minh.** Trường đảo chiều $\mathbf g(\mathbf y)=-\mathbf f(\mathbf y)$ cũng liên tục Lipschitz với cùng hằng số $L$. Đường cong $\mathbf x(t)$ giải $\dot{\mathbf x}=\mathbf f$ trên $[-T,0]$ khi và chỉ khi $\mathbf y(s)=\mathbf x(-s)$ giải $\dot{\mathbf y}=\mathbf g$ trên $[0,T]$, bởi $\dot{\mathbf y}(s)=-\dot{\mathbf x}(-s)=-\mathbf f(\mathbf y(s))$. Áp dụng định lý cho $\mathbf g$ ta thu được nghiệm duy nhất theo chiều thời gian ngược cho mọi điểm đầu, nên $\Phi_t$ xác định với mọi số thực $t$. Luật hợp thành :eqref:`eq_mdl-ode-flow-group` – vốn có chứng minh không phụ thuộc dấu của $s$ hay $t$ – lập tức suy ra $\Phi_{-t}\circ\Phi_t=\Phi_t\circ\Phi_{-t}=\Phi_0=\mathrm{id}$.

<!--en:94db6126-->
Phép đảo ngược thời gian thậm chí không cần các mũi tên đứng yên. Với trường phụ thuộc thời gian, ta chỉ việc tua ngược cuộn phim từ thời điểm $T$: đường đi $\mathbf x(t)$ giải $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ trên $[0,T]$ khi và chỉ khi $\mathbf y(s)=\mathbf x(T-s)$ giải $\dot{\mathbf y}=\mathbf g(\mathbf y,s)$ với $\mathbf g(\mathbf y,s)=-\mathbf f(\mathbf y,T-s)$. Trường $\mathbf g$ này lại liên tục theo thời gian và Lipschitz với cùng hằng số $L$, nên theo định lý có duy nhất một đường tua ngược rời khỏi mỗi điểm $\mathbf z$. Đọc xuôi chiều thời gian, đó là quỹ đạo duy nhất kết thúc tại $\mathbf z$ ở thời điểm $T$: mọi trạng thái cuối đều xuất phát từ đúng một trạng thái đầu duy nhất. $\blacksquare$

<!--en:c26b9f7b-->
Khi trường thay đổi theo thời gian, quy luật :eqref:`eq_mdl-ode-flow-group` chỉ mất đi dạng viết một tham số mà thôi. Một giờ gió thổi tính từ giữa trưa và một giờ tính từ nửa đêm tạo ra hai ánh xạ khác nhau, nên ánh xạ phụ thuộc vào cả thời điểm bắt đầu lẫn khoảng thời gian trôi. Ký hiệu $\Phi_{s\to t}(\mathbf x)$ là trạng thái ở thời điểm $t$ của quỹ đạo đi qua $\mathbf x$ tại thời điểm $s$. Đi từ $s$ đến $r$ rồi đi tiếp từ $r$ đến $t$ cũng chính là đi từ $s$ đến $t$, theo đúng lập luận duy nhất nghiệm như trước:

<!--en:1e330f49-->
Ba mốc thời gian có thể sắp theo bất kỳ thứ tự nào, nên $\Phi_{t\to s}$ là ánh xạ ngược của $\Phi_{s\to t}$. Với trường tự trị thì $\Phi_{s\to t}=\Phi_{t-s}$, và :eqref:`eq_mdl-ode-two-time-flow` quay về luật cũ. Ta vẫn giữ ký hiệu gọn $\Phi_t$ cho cả trường phụ thuộc thời gian để viết tắt cho $\Phi_{0\to t}$. Luật dòng hai thời điểm hoàn toàn không phải hình thức thuần túy: các bộ lấy mẫu ít bước trong :numref:`sec_diffusion-few-step` huấn luyện mạng nơ-ron bắt chước trực tiếp ánh xạ $\Phi_{s\to t}$, và một số phương pháp dùng chính đẳng thức hợp thành này làm tín hiệu huấn luyện: hai bước nhảy ngắn của mạng ghép lại phải khớp với bước nhảy dài của nó.

<!--en:d7a7c3a9-->
Một hệ quả trực tiếp là hai quỹ đạo phân biệt không bao giờ có mặt tại cùng một điểm vào cùng một thời điểm: nếu tua ngược từ điểm gặp nhau đó, định lý chỉ cho phép duy nhất một đường đi. Đối với trường gió Lipschitz, kết quả này giải đáp trọn vẹn ba câu hỏi đầu tiên ở phần mở đầu: đường bay của khinh khí cầu hoàn toàn xác định, hai quả khinh khí cầu thả cùng chỗ sẽ bay trùng nhau mãi mãi, và tua ngược bản đồ thời tiết sẽ chỉ ra chính xác vị trí của chúng một giờ trước.

<!--en:bcd2fcda-->
Một ánh xạ khả nghịch biến nhiễu thành dữ liệu kèm khả năng tính được ánh xạ ngược chính là điều một dòng sinh cần có, và trường vector do nhiều mạng nơ-ron tạo ra đáp ứng trọn vẹn điều kiện đó. Một trường ghép từ các ánh xạ tuyến tính và hàm kích hoạt Lipschitz, chẳng hạn $\mathbf f(\mathbf x)=\mathbf W_2\tanh(\mathbf W_1\mathbf x+\mathbf b_1)+\mathbf b_2$, liên tục Lipschitz toàn cục với hằng số $L$ không vượt quá tích các chuẩn ma trận trọng số nhân với hằng số Lipschitz của hàm kích hoạt (ở đây là $\|\mathbf W_2\|\,\|\mathbf W_1\|$). Do đó mô hình của :numref:`sec_mdl-neural-odes-cnf` – kể cả khi trường phụ thuộc thêm vào thời gian – là bài toán đặt chỉnh, và theo hệ quả trên thì ánh xạ từ đầu vào sang đầu ra của nó là một song ánh.

<!--en:446f45d2-->
## ODE tuyến tính và tính ổn định

<!--en:2595a71a-->
Câu hỏi cuối cùng ở phần mở đầu – chuyển động sẽ đi về đâu – có lời giải trọn vẹn cho một họ phương trình. Các trường tuyến tính giải được ở dạng đóng, đồng thời mô tả tốt hầu hết các trường phi tuyến ở lân cận điểm mà trường triệt tiêu.

<!--en:7281cc67-->
### Hàm mũ ma trận

<!--en:345cfc3f-->
Phương trình vô hướng $\dot x=ax$ có nghiệm $x(t)=e^{at}x_0$. Đối với hệ tuyến tính

<!--en:ae3221f4-->
chúng ta tìm nghiệm có cùng biểu thức nhưng thay số mũ bằng ma trận. Với mọi ma trận vuông $\mathbf C$, ta định nghĩa **hàm mũ ma trận** thông qua chính chuỗi lũy thừa định nghĩa $e^z$:

<!--en:1b352714-->
Chuỗi này hội tụ với mọi ma trận vuông. Kéo giãn liên tiếp qua hai ma trận chỉ làm độ dài tăng tối đa bằng tích hai hệ số giãn, $\|\mathbf C\mathbf D\|\le\|\mathbf C\|\,\|\mathbf D\|$, nên $\|\mathbf C^k\| \le \|\mathbf C\|^k$; nhờ vậy từng số hạng của chuỗi đều bị chặn trên bởi chuỗi vô hướng hội tụ của $e^{\|\mathbf C\|}$.

<!--en:43a6e932-->
**Mệnh đề (hàm mũ ma trận giải hệ ODE tuyến tính).** *$\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ là nghiệm duy nhất của bài toán $\dot{\mathbf{x}} = \mathbf A\mathbf{x}$, $\mathbf{x}(0) = \mathbf{x}_0$.*

<!--en:ee7a9e8c-->
**Chứng minh.** Lấy đạo hàm từng số hạng chuỗi :eqref:`eq_mdl-ode-matrix-exp-series` với $\mathbf C = \mathbf At$ (hợp lệ vì trên mọi khoảng bị chặn theo $t$, chuỗi đạo hàm vẫn hội tụ đều nhờ cùng phép chặn trên đó):

<!--en:9e9b1908-->
Như vậy $\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ thỏa mãn ODE, và tại $t = 0$ chuỗi rút gọn về $\mathbf I$ nên $\mathbf{x}(0) = \mathbf{x}_0$. Tính duy nhất suy từ định lý Picard–Lindelöf vì trường $\mathbf{x} \mapsto \mathbf A\mathbf{x}$ liên tục Lipschitz với $L = \|\mathbf A\|$. $\blacksquare$

<!--en:bc952285-->
Một chuỗi vô hạn các lũy thừa ma trận vẫn chưa phải công thức dễ đọc trực quan. Phép phân rã trị riêng sẽ biến nó thành $d$ hàm mũ vô hướng rời nhau. Nhắc lại từ :numref:`sec_mdl-eigendecompositions` rằng nếu $\mathbf A$ có $d$ vector riêng độc lập tuyến tính $\mathbf v_j$ thỏa mãn $\mathbf A\mathbf v_j=\lambda_j\mathbf v_j$, thì khi đặt $\mathbf V=(\mathbf v_1,\ldots,\mathbf v_d)$ và $\boldsymbol\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_d)$ ta có $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$.

<!--en:e4f797a5-->
Khi đó các lũy thừa rút gọn nối tiếp thành $(\mathbf At)^k = \mathbf V (\boldsymbol\Lambda t)^k \mathbf V^{-1}$ do các cặp $\mathbf V^{-1} \mathbf V$ kề nhau tự triệt tiêu, và lấy tổng chuỗi :eqref:`eq_mdl-ode-matrix-exp-series` cho ta

<!--en:77e474f4-->
Mục bàn về trị riêng trước đây đã trích dẫn công thức này và để dành phần thiết lập cho chúng ta. Công thức nói rằng hệ phương trình tách rời hoàn toàn thành các thành phần độc lập. Khai triển trạng thái đầu theo cơ sở riêng $\mathbf{x}_0 = \sum_j c_j \mathbf{v}_j$, ta thu được

<!--en:bd858bd3-->
Dọc theo từng phương riêng, hệ thu gọn về phương trình vô hướng $\dot{x} = \lambda_j x$ tiến triển độc lập với các phương còn lại. Mỗi số hạng $c_je^{\lambda_jt}\mathbf v_j$ được gọi là một **mode** của hệ.

<!--en:dbce9cfe-->
Riêng với trường xoắn ốc, ta còn tính được gọn hơn cả công thức tổng quát. Ma trận của nó là một tổng $\mathbf A=-\tfrac12\mathbf I+\mathbf K$, và ta muốn tách hàm mũ giống như $e^{p+q}=e^pe^q$ đối với số thực. Với ma trận, quy tắc $e^{\mathbf P+\mathbf Q}=e^{\mathbf P}e^{\mathbf Q}$ đúng khi $\mathbf P\mathbf Q=\mathbf Q\mathbf P$, bởi khi đó $(\mathbf P+\mathbf Q)^k$ khai triển được theo nhị thức Newton y như số thông thường. Ma trận đơn vị giao hoán với mọi ma trận nên $e^{\mathbf At}=e^{-t/2}e^{\mathbf Kt}$. Lại vì $\mathbf K^2=-\mathbf I$, các lũy thừa của $\mathbf K$ xoay vòng qua bốn giá trị $\mathbf I,\mathbf K,-\mathbf I,-\mathbf K$, giúp chuỗi của $e^{\mathbf Kt}$ tách thành phần chẵn và phần lẻ – đúng bằng chuỗi Taylor của $\cos t$ và $\sin t$:

<!--en:df743f23-->
Dòng co bán kính theo hệ số $e^{-t/2}$ và quay đi góc $t$ radian, khớp hoàn toàn với kết quả suy trực tiếp từ trường vector trước đó. Xuất phát từ $\mathbf x_0=(2,0)$, tại $t=2$ trạng thái đạt $e^{-1}(2\cos2,\,2\sin2)=(-0.306,\,0.669)$ với độ dài $2e^{-1}=0.736$. Với ma trận $\mathbf A$ này, các vector riêng cùng cặp trị riêng $-0.5\pm\mathrm i$ đều là số phức, nhưng tích $\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ luôn là ma trận thực.

<!--en:bea92a39-->
Cần lưu ý một điều: khi hai ma trận không giao hoán, phép tách hàm mũ không còn đúng. Chẳng hạn với $\mathbf P=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ và $\mathbf Q=\mathbf P^\top$ – cả hai đều có bình phương bằng không – tích hai hàm mũ là $e^{\mathbf P}e^{\mathbf Q}=(\mathbf I+\mathbf P)(\mathbf I+\mathbf Q)
=\left(\begin{smallmatrix}2&1\\1&1\end{smallmatrix}\right)$, trong khi $e^{\mathbf P+\mathbf Q}$ lại có cả hai phần tử đường chéo bằng $\cosh1\approx1.54$.

<!--en:0efa22f7-->
Còn có con đường thứ ba dẫn tới $e^{\mathbf At}$ không cần dùng chuỗi vô hạn lẫn vector riêng: giới hạn lãi kép $(\mathbf I+t\mathbf A/n)^n$ khi $n\to\infty$. Mỗi nhân tử đẩy trạng thái đi theo trường vector trong khoảng thời gian ngắn $t/n$. Giới hạn này hội tụ nhanh tới mức nào? Trong cơ sở riêng, tích đó có dạng $\mathbf V\,\mathrm{diag}\bigl((1+\lambda_jt/n)^n\bigr)\mathbf V^{-1}$, nên chỉ cần xét trên một trị riêng là đủ. Do $\log(1+z)=z-z^2/2+\cdots$,

<!--en:cfd8262b-->
nên mỗi biểu thức $(1+\lambda_jt/n)^n$ tiến tới $e^{\lambda_jt}$ và hụt đi một tỷ lệ $|\lambda_jt|^2/(2n)$ so với độ lớn của nó. Với xoắn ốc tại $t=2$, tỷ lệ sai lệch này bằng $2.5/n$ cho cả hai trị riêng, và $|e^{\lambda t}|=e^{-1}$, cho phép dự đoán sai số cỡ khoảng $0.9/n$. Ô mã bên dưới tính $e^{\mathbf At}$ từ phân rã trị riêng rồi đem so với công thức ghép lãi tại ba giá trị của $n$.

<!--en:8fe34dd5-->
Trạng thái $(-0.3062,\,0.6690)$ và độ dài $0.735759$ khớp khít với kết quả tính tay. Công thức ghép lãi hội tụ theo đúng tốc độ đã dự đoán chứ không nhanh hơn: phần tử lớn nhất của sai số sau khi nhân với $n$ giữ nguyên ở mức $0.90$ suốt từ $n=2^{10}$ lên tới $n=2^{24}$. Đây là bài toán lãi kép với lãi suất ma trận: nó dùng để định nghĩa hàm mũ thì rất đẹp nhưng dùng để tính số thì rất dở. Sau gần mười bảy triệu kỳ ghép lãi, sai số vẫn còn ở mức $5\times10^{-8}$.

<!--en:306500e0-->
### Xét tính ổn định từ trị riêng

<!--en:0aca417e-->
Dạng tách mode cho ta biết ngay trong nháy mắt liệu một hệ tuyến tính có lắng về trạng thái cân bằng hay không. Viết mỗi trị riêng dưới dạng $\lambda_j = a_j + \mathrm i\, b_j$. Mode tương ứng có biên độ $|e^{\lambda_j t}| = e^{a_j t}$ vì $e^{\mathrm i b_jt}=\cos b_jt+\mathrm i\sin b_jt$ có mô-đun bằng một. Phần thực quyết định tăng trưởng hay suy giảm; phần ảo quyết định chuyển động quay. Với ma trận chéo hóa được $\mathbf A$, ta có bảng phân loại sau đây.

<!--en:d3a7b15d-->
* Nếu $\operatorname{Re}\lambda_j < 0$ với mọi $j$, tất cả các mode đều tắt dần và $\mathbf{x}(t) \to \mathbf{0}$ từ mọi điểm xuất phát: gốc tọa độ **ổn định tiệm cận**. Mode chậm nhất ấn định tốc độ suy giảm $-\max_j \operatorname{Re}\lambda_j$.

<!--en:99178dfa-->
* Nếu $\operatorname{Re}\lambda_j > 0$ với một chỉ số $j$ nào đó, mode ấy phình to theo hàm mũ và mọi điểm xuất phát có thành phần dọc theo $\mathbf v_j$ đều trôi ra xa vô cùng: gốc tọa độ **mất ổn định**.

<!--en:97cb202f-->
* Nằm ở ranh giới giữa hai trường hợp trên, mode có $\operatorname{Re}\lambda_j=0$ không phình to mà cũng chẳng tắt dần. Nó đứng yên hoặc quay vòng mãi mãi giống như phép quay thuần túy ở đầu bài.

<!--en:a85812f1-->
Một cặp trị riêng phức liên hợp $a\pm\mathrm ib$ chính là xoắn ốc với tốc độ tổng quát: phép quay ở tốc độ góc $b$ kết hợp tắt dần hoặc phình to tùy theo dấu của $a$. Để thấy rõ điều đó, viết vector riêng ứng với $\lambda=a+\mathrm ib$ thành $\mathbf v=\mathbf p+\mathrm i\mathbf q$ với $\mathbf p,\mathbf q$ thực (độc lập tuyến tính vì $b\ne0$). Tách phần thực và phần ảo của đẳng thức $\mathbf A\mathbf v=(a+\mathrm ib)\mathbf v$ cho ta

<!--en:577c02aa-->
Như vậy $\mathbf A$ ánh xạ mặt phẳng sinh bởi $\mathbf p$ và $\mathbf q$ vào chính nó, và trong cơ sở $(\mathbf q,\mathbf p)$ ma trận biểu diễn chính là $a\mathbf I+b\mathbf K$. Lặp lại phép tính của xoắn ốc ở trên cho ngay

<!--en:bf71c9cc-->
tức phép co giãn theo hệ số $e^{at}$ hợp thành với phép quay góc $bt$. Cùng khối ma trận này khi lặp trong thời gian rời rạc thay vì trôi liên tục đã xuất hiện trong :numref:`subsec_mdl-complex-rotation`.

<!--en:89cabb74-->
Trong không gian hai chiều, phân loại trên tạo ra sáu bức tranh hình học, và :numref:`fig_mdl-dyn-phase-portraits` vẽ một trường đại diện cho từng loại. Khi các trị riêng là số thực, gốc tọa độ là **nút ổn định** (cả hai cùng âm), **nút mất ổn định** (cả hai cùng dương) hoặc **điểm yên ngựa** (hai trị riêng trái dấu). Khi có cặp trị riêng phức liên hợp, gốc tọa độ là **xoắn ốc ổn định**, **xoắn ốc mất ổn định**, hoặc khi phần thực bằng không là **tâm**. (Trường hợp trị riêng bằng không được để riêng vì nó tạo ra cả một đường thẳng gồm các điểm đứng yên.) Xoắn ốc ổn định chính là ví dụ xuyên suốt của chúng ta.

<!--en:e6d676d3-->
![Sáu hệ tuyến tính phẳng điển hình. Hàng trên ứng với các trị riêng thực: nút ổn định (cùng âm), nút mất ổn định (cùng dương) và điểm yên ngựa (trái dấu), với các phương riêng vẽ bằng nét đứt nơi quỹ đạo đi vào hoặc rời ra. Hàng dưới ứng với cặp trị riêng phức $a\pm\mathrm{i}b$: xoắn ốc ổn định ($a<0$), xoắn ốc mất ổn định ($a>0$) và tâm ($a=0$, các quỹ đạo khép kín).](../img/mdl-dyn-phase-portraits.svg)

<!--en:7f1b4832-->
Trong quá trình huấn luyện mạng, ta thường xuyên bắt gặp ba hình ở hàng trên nhất. Hạ gradient trong thời gian liên tục trên hàm mất mát bậc hai $\tfrac12\mathbf x^\top\mathbf H\mathbf x$ tạo ra trường tuyến tính $\dot{\mathbf x}=-\mathbf H\mathbf x$; vì ma trận đối xứng $\mathbf H$ chỉ có trị riêng thực nên bề mặt mất mát dạng này chỉ sinh ra các nút và điểm yên ngựa. Muốn có chuyển động quay, trường vector phải không phải là trường gradient – chẳng hạn trò chơi hai người chơi trong mạng GAN nhỏ nhất, nơi hai người chơi quay vòng quanh điểm cân bằng tạo thành một tâm (:numref:`sec_gan_convergence`).

<!--en:cf9a38ab-->
Khi $\mathbf A$ không có đủ vector riêng để chéo hóa, các mode có thêm nhân tử đa thức $t^ke^{\lambda t}$. Nhân tử đa thức chỉ làm thay đổi kết luận ổn định đối với những trị riêng nằm ngay trên trục ảo, và bài tập :exref:`ex_mdl-odes-solvers-repeated-eigenvalue` sẽ giải chi tiết trường hợp nhỏ nhất.

<!--en:abbd8d90-->
### Hệ tuyến tính có đầu vào

<!--en:5d616bcb-->
Từ đầu bài tới giờ chưa có tác động nào đẩy hệ thống từ bên ngoài. Trạng thái của một mô hình không gian trạng thái dùng để đọc chuỗi dữ liệu (:numref:`sec_ssm`) tuân theo phương trình tuyến tính có tín hiệu đầu vào $\mathbf u(t)$ đi vào trạng thái thông qua ma trận $\mathbf B$:

<!--en:f5cf7235-->
Hàm mũ ma trận cũng giải được phương trình này, và chỉ cần một nhận xét nhỏ là tìm ra nghiệm. Khi không có đầu vào, đại lượng $e^{-\mathbf At}\mathbf x(t)$ đứng yên tại $\mathbf x_0$: đó chính là trạng thái được kéo ngược về thời điểm $0$ dọc theo chuyển động tự do. Khi có đầu vào, đại lượng này chỉ dịch chuyển nhanh đúng bằng mức mà đầu vào đẩy nó đi. Thật vậy, vì $\tfrac{d}{dt}e^{-\mathbf At}=-e^{-\mathbf At}\mathbf A$, quy tắc đạo hàm của tích cho $\tfrac{d}{dt}\bigl(e^{-\mathbf At}\mathbf x\bigr)
=e^{-\mathbf At}(\dot{\mathbf x}-\mathbf A\mathbf x)
=e^{-\mathbf At}\mathbf B\mathbf u$, với vế phải không còn chứa $\mathbf x$. Lấy tích phân từ $0$ đến $t$ rồi nhân hai vế với $e^{\mathbf At}$ thu được

<!--en:31f4da8a-->
Đây là công thức **biến thiên hằng số**, mang tên gọi như vậy vì hằng số $\mathbf x_0$ trong nghiệm tự do $e^{\mathbf At}\mathbf x_0$ nay được phép biến thiên theo thời gian. Trạng thái hiện tại bằng trạng thái đầu đã suy giảm cộng với toàn bộ các đầu vào trong quá khứ, mỗi đầu vào suy giảm tương ứng với khoảng thời gian kể từ lúc nó đi vào hệ.

<!--en:cfb77810-->
Một mô hình chuỗi nhận đầu vào từng mẫu rời rạc ở mỗi bước chứ không nhận liên tục tại mọi thời điểm. Vì thế ta chia thời gian thành các bước độ dài $h$ với các mốc lưới $t_n=nh$ và trạng thái trên lưới $\mathbf x_n=\mathbf x(t_n)$, đồng thời giả sử đầu vào giữ giá trị hằng trong suốt mỗi bước: $\mathbf u(s)=\mathbf u_n$ với $s\in[t_n,t_n+h)$. Cơ chế này gọi là *giữ bậc không*. Áp dụng :eqref:`eq_mdl-ode-variation-of-constants` cho một bước xuất phát từ $\mathbf x_n$ tại thời điểm $t_n$: hằng số $\mathbf u_n$ đưa được ra ngoài dấu tích phân, và đổi biến $\tau=t_{n+1}-s$ chỉ để lại $\int_0^he^{\mathbf A\tau}d\tau$, một ma trận cố định như nhau cho mọi bước. Nhờ vậy các trạng thái trên lưới tuân theo một hệ thức truy hồi tuyến tính hoàn toàn chính xác, không hề có xấp xỉ:

<!--en:c336ec23-->
trong đó biểu thức viết cuối cùng cần giả thiết $\mathbf A$ khả nghịch. Ở trường hợp một chiều, hai hệ số trên là $\bar a=e^{h\lambda}$ và $\bar b=(e^{h\lambda}-1)\,b/\lambda$, chính là cặp hệ số làm nền tảng cho các mô hình không gian trạng thái trong :numref:`subsec_zoh` (ở mục đó kích thước bước ký hiệu là $\Delta$ còn trạng thái ký hiệu là $h$).

<!--en:52c33c5b-->
Điểm mấu chốt cần nhớ là $|e^{h\lambda}|=e^{h\operatorname{Re}\lambda}<1$ với mọi kích thước bước $h>0$ miễn là $\operatorname{Re}\lambda<0$: hệ thức truy hồi chính xác luôn ổn định bất cứ khi nào phương trình liên tục ổn định. Hãy đem nó so với hệ số $1+h\lambda$ của một kỳ ghép lãi – tức đi thẳng theo trường vector trong khoảng thời gian $h$ mà không nhìn lại. Trên $\dot x=-50x$ với $h=0.05$, hệ số chính xác là $e^{-2.5}=0.08$, trong khi $1+h\lambda=-1.5$ làm lật dấu trạng thái và phóng đại nó lên. Bước theo trường vector theo kiểu thô sơ ấy chính là phương pháp Euler, và :numref:`sec_mdl-euler-runge-kutta` sẽ chỉ rõ hệ số $-1.5$ gây hậu quả gì cho một lượt huấn luyện.

<!--en:099e5971-->
Hệ thức truy hồi chỉ hoàn toàn chính xác chừng nào đầu vào thực sự không đổi trên từng bước, trong khi mô hình chuỗi lại đọc các mẫu rời rạc của một tín hiệu vẫn biến thiên xen giữa hai lần lấy mẫu. Khi đó giả định giữ bậc không làm phát sinh sai số bao nhiêu? Ô mã bên dưới chạy công thức truy hồi vô hướng trên phương trình $\dot x=\lambda x+\sin t$ từ $x(0)=1$ đến $T=2$ với đầu vào được giữ nguyên ở giá trị đầu mỗi bước, rồi đối chiếu với nghiệm dạng đóng. Thí nghiệm chạy cho cả tốc độ chậm $\lambda=-1$ lẫn tốc độ nhanh $\lambda=-50$, đồng thời in hệ số $1+h\lambda$ đặt cạnh hệ số chính xác $e^{h\lambda}$.

<!--en:7c3dea74-->
Bản thân phần truy hồi trạng thái không xấp xỉ gì cả, nên nguồn sai số duy nhất đến từ khâu giữ bậc không vốn giả vờ rằng sóng sin đứng yên trong suốt mỗi bước. Sai số này giảm gần như tỷ lệ bậc nhất theo kích thước bước: với $\lambda=-1$, sai số lần lượt là $0.068$, $0.0097$ và $0.0018$ tại $h=0.5$, $0.1$ và $0.02$. Hàng đáng chú ý nhất là $\lambda=-50$ đi với $h=0.5$ – một bước nhảy dài gấp hai mươi lăm lần hằng số thời gian quên $1/|\lambda|$ của trạng thái. Tại đó hệ số chính xác là $1.4\times10^{-11}$ và sai số chỉ là $0.0016$, trong khi hệ số xấp xỉ tuyến tính $1+h\lambda=-24$ hẳn đã làm trạng thái nổ tung từ lâu. Các mô hình trong :numref:`subsec_zoh` đứng vững chính nhờ tính chất này: chừng nào các tốc độ riêng còn giữ dấu âm, không một kích thước bước nào mà quá trình huấn luyện chọn ra có thể làm công thức truy hồi phát tán.

<!--en:dd19c715-->
### Tăng trưởng quá độ

<!--en:30c707b9-->
Ta vẫn còn nợ một lưu ý quan trọng đối với phán quyết ổn định dựa trên trị riêng. Khi mọi mode đều tắt dần thì trạng thái chắc chắn tiến về không, nhưng độ dài $\|\mathbf x(t)\|$ không nhất thiết phải giảm đơn điệu suốt dọc đường. Chỉ một ma trận tam giác đơn giản đã cho thấy điều đó:

<!--en:9bc15eb9-->
có hai trị riêng $-1$ và $-2$ đều âm. Hàng thứ hai chỉ chứa $x_2$ nên $x_2(t)=e^{-2t}$. Thay vào hàng thứ nhất ta được $\dot x_1=-x_1+10e^{-2t}$, một phương trình suy giảm có tín hiệu đầu vào, và :eqref:`eq_mdl-ode-variation-of-constants` cho ngay

<!--en:e086a4b3-->
Tọa độ thứ nhất xuất phát từ $0$ rồi tăng lên cho tới khi đạo hàm của nó là $10(2e^{-2t}-e^{-t})$ triệt tiêu tại $e^{-t}=\tfrac12$. Tại thời điểm đó, tức $t=\log2\approx0.69$, nó đạt $10(\tfrac12-\tfrac14)=2.5$ còn $x_2=\tfrac14$; vậy một trạng thái khởi đầu với độ dài bằng $1$ nay đã vọt lên độ dài $\sqrt{2.5^2+0.25^2}\approx2.51$. Kể từ mốc ấy trở đi $x_1$ mới tắt dần, về dài hạn giảm theo $10e^{-t}$, đúng tốc độ của mode chậm hơn (:numref:`fig_mdl-dyn-nonnormal-transient`).

<!--en:d21267ac-->
![Độ dài $\|\mathbf x(t)\|$ của trạng thái hệ tam giác xuất phát từ $\mathbf x_0=(0,1)$ vẽ trên trục logarit. Độ dài tăng lên tới $2.51$ tại $t=\log 2$ trước khi suy giảm theo quy luật $10e^{-t}$. Đường nét đứt: $\|e^{\boldsymbol\Lambda t}\|_2=e^{-t}$ ứng với $\boldsymbol\Lambda=\mathrm{diag}(-1,-2)$, độ dài lớn nhất mà một trạng thái đầu đơn vị có thể có tại thời điểm $t$ dưới ma trận đường chéo có cùng cặp trị riêng. Hai đường cong chỉ kết thúc với cùng hệ số góc tiệm cận – điều duy nhất mà các trị riêng quyết định.](../img/mdl-dyn-nonnormal-transient.svg)

<!--en:c485631a-->
Nguyên nhân giống hệt như trong :numref:`subsec_mdl-transient-growth` nơi trường hợp thời gian rời rạc được khảo sát đầy đủ: hai vector riêng $\mathbf v_1=(1,0)$ và $\mathbf v_2=(0.995,\,-0.0995)$ chỉ lệch nhau một góc $5.7^\circ$, khiến vector ngắn $\mathbf x_0=10.0\,\mathbf v_1-10.05\,\mathbf v_2$ phải biểu diễn thành hiệu của hai thành phần rất dài. Hai thành phần đó tắt dần với hai tốc độ khác nhau, làm sự triệt tiêu lẫn nhau bị phá vỡ trước khi cả hai kịp lụi tàn. Các trị riêng chỉ cho biết tốc độ suy giảm tiệm cận chứ không kiểm soát biên độ vọt lên trong giai đoạn quá độ. Rất đáng nhớ điều này khi nhìn vào đường cong huấn luyện: một lượt chạy có động lượng hoàn toàn hội tụ vẫn có thể phình lớn trong vài bước đầu tiên (bài tập :exref:`ex_mdl-odes-solvers-transient-growth`).

<!--en:ae06ad0c-->
### Tuyến tính hóa tại điểm bất động

<!--en:4fd8dcc1-->
Rất ít trường phi tuyến có nghiệm dạng đóng, nhưng ở lân cận điểm nơi trường triệt tiêu, chúng hành xử giống hệt trường tuyến tính. Một **điểm bất động** của trường tự trị là trạng thái $\mathbf x^\star$ thỏa mãn $\mathbf f(\mathbf x^\star)=\mathbf 0$: chất điểm đặt tại đó sẽ đứng yên mãi mãi. Với $\mathbf f$ khả vi liên tục và độ lệch nhỏ $\boldsymbol\delta(t)=\mathbf x(t)-\mathbf x^\star$, định lý Taylor (:numref:`sec_mdl-multivariable_calculus`) cho ta

<!--en:a98974d9-->
Ở gần điểm bất động, trường vector xấp xỉ bằng trường tuyến tính xác định bởi ma trận Jacobi $\mathbf J$, sai khác một phần dư tiến về không nhanh hơn chính độ lệch. Liệu ta có được phép bỏ qua phần dư đó không? Trong đa số trường hợp là được. Điểm bất động được gọi là **hyperbolic** nếu không có trị riêng nào của $\mathbf J$ có phần thực bằng không. Với điểm bất động hyperbolic, định lý Hartman–Grobman :cite:`Hartman.1960,Grobman.1959` (ta trích dẫn không chứng minh) khẳng định rằng ở lân cận $\mathbf x^\star$, họ quỹ đạo của trường phi tuyến giống hệt họ quỹ đạo của hệ tuyến tính $\dot{\boldsymbol\delta}=\mathbf J\boldsymbol\delta$ sai khác một phép đổi tọa độ liên tục. Nhờ vậy các trị riêng của ma trận Jacobi quyết định trọn vẹn tính ổn định cục bộ theo đúng bảng phân loại ở trên.

<!--en:0dff507b-->
Đối với hạ gradient trong thời gian liên tục $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$, kết quả trên chỉ là một nhận định quen thuộc được phát biểu bằng ngôn ngữ mới. Các điểm bất động chính là các điểm dừng của hàm mất mát, còn ma trận Jacobi là $-\mathbf H$, tức âm của ma trận Hesse. Do đó một điểm cực tiểu có độ cong dương theo mọi phương là một nút ổn định, còn điểm yên ngựa của hàm mất mát chính là điểm yên ngựa của dòng.

<!--en:e3d2063f-->
Con lắc có lực cản là trường phi tuyến duy nhất ta giải chi tiết trong bài. Chọn đơn vị thời gian sao cho tỷ số $g/\ell$ giữa gia tốc trọng trường và chiều dài dây bằng một, góc lệch $\phi$ tính từ vị trí thẳng đứng dưới tuân theo phương trình $\ddot\phi=-\sin\phi-c\dot\phi$ với hệ số cản $c\ge0$. Đặt vận tốc góc $\omega=\dot\phi$, phương trình chuyển thành hệ cấp một viết kèm ma trận Jacobi như sau:

<!--en:24a31142-->
Các điểm bất động thỏa mãn $\omega=0$ và $\sin\phi=0$: ứng với con lắc buông thõng ở đáy $\phi=0$ và dựng đứng thăng bằng ở đỉnh $\phi=\pi$.

<!--en:60785559-->
* Tại vị trí đáy, $\mathbf J$ có đa thức đặc trưng $\lambda^2+c\lambda+1$ với hai nghiệm $\lambda=-c/2\pm\mathrm i\sqrt{1-c^2/4}$ khi $c<2$. Tại $c=0.5$, hai trị riêng là $-0.25\pm0.97\,\mathrm i$, ứng với xoắn ốc ổn định. Đây là dao động tắt dần khi thả nhẹ con lắc: nó đung đưa với chu kỳ khoảng $2\pi/0.97$ trong khi biên độ giảm dần theo $e^{-t/4}$.

<!--en:cc525fe9-->
* Tại vị trí đỉnh, đa thức đặc trưng là $\lambda^2+c\lambda-1$ có hai nghiệm $(-c\pm\sqrt{c^2+4})/2$ mang tích bằng $-1$, nên luôn có một nghiệm dương và một nghiệm âm với mọi $c$. Tại $c=0.5$, hai trị riêng là $0.78$ và $-1.28$: một điểm yên ngựa. Chỉ những trạng thái đầu nằm đúng trên một đường cong duy nhất mới tiến lên tới đỉnh – ứng với cú hất con lắc lên vừa khít vận tốc để nó dừng lại thăng bằng chênh vênh như cây bút chì dựng trên mũi nhọn.

<!--en:366728f2-->
Cùng quy trình tính ma trận Jacobi và tìm trị riêng đó phân loại được điểm bất động của mọi trường trơn, chỉ trừ một ngoại lệ. Khi không có trị riêng nào mang phần thực dương nhưng lại có trị riêng nằm trên trục ảo, phép tuyến tính hóa không đủ để kết luận tính ổn định. Hai trường $\dot x=-x^3$ và $\dot x=x^3$ đều có đạo hàm Jacobi bằng $0$ tại gốc tọa độ. Thế nhưng trường thứ nhất ổn định với nghiệm $x(t)=x_0/\sqrt{1+2x_0^2t}\to0$, còn trường thứ hai thoát ra vô cùng tại thời điểm $t=1/(2x_0^2)$.

<!--en:c4e36fcf-->
Sở dĩ ta phân biệt được hai trường trên là vì ta giải được tường minh nghiệm của chúng. Ý tưởng năm 1892 của Lyapunov cho phép phân xử những trường hợp như vậy mà không cần tìm nghiệm: hãy tìm một đại lượng chỉ có thể giảm dọc theo chuyển động. Một **hàm Lyapunov** cho điểm bất động $\mathbf x^\star$ là hàm khả vi liên tục $V$ theo trạng thái thỏa mãn $V(\mathbf x^\star)=0$ và $V(\mathbf x)>0$ tại mọi điểm lân cận khác, đồng thời giá trị của nó không bao giờ tăng dọc theo bất kỳ quỹ đạo nào:

<!--en:876dacfc-->
Biểu thức ở giữa suy từ quy tắc dây chuyền, chỉ cần biết bản thân trường vector chứ không cần giải tìm quỹ đạo. Một trạng thái xuất phát ở vùng có $V$ nhỏ không bao giờ đi tới được vùng có $V$ lớn hơn, nên buộc phải ở lại gần $\mathbf x^\star$: điểm bất động ổn định. Nếu bất đẳng thức ngặt tại mọi điểm khác $\mathbf x^\star$, các trạng thái lân cận sẽ hội tụ thẳng về điểm đó. Với hai trường bậc ba ở trên, chọn $V(x)=x^2$ có đạo hàm theo thời gian là $2x\dot x$. Dưới trường $\dot x=-x^3$, đạo hàm này bằng $-2x^4$ nên gốc tọa độ ổn định. Dưới trường $\dot x=x^3$, đạo hàm bằng $+2x^4$: lúc này $x^2$ tăng dọc theo mọi quỹ đạo khác không, nên gốc tọa độ mất ổn định.

<!--en:6b03b1f3-->
Thực ra chúng ta đã ngầm dùng ý tưởng này từ trước. Với xoắn ốc, bình phương độ dài $V=\|\mathbf x\|^2$ thỏa mãn $\dot V=-V$. Với hạ gradient trong thời gian liên tục, độ chênh của hàm mất mát so với giá trị tại một cực tiểu cô lập chính là hàm Lyapunov quanh cực tiểu đó, bởi $\tfrac{d}{dt}\mathcal L=\nabla\mathcal L^\top\dot{\mathbf x}=-\|\nabla\mathcal L\|^2$ (bài tập :exref:`ex_mdl-odes-solvers-gradient-flow-orbits`). Còn con lắc có cơ năng $E=\tfrac12\omega^2+1-\cos\phi$ gồm động năng cộng thế năng, triệt tiêu ở đáy và biến thiên với tốc độ

<!--en:7ad57f3f-->
Lực cản chỉ có thể rút bớt năng lượng khỏi hệ. Đẳng thức trên đúng cho dao động lớn tùy ý, ở rất xa vị trí đáy nơi ma trận Jacobi cục bộ không còn tiếng nói. Bất đẳng thức này chưa ngặt ở mọi nơi vì cơ năng tạm dừng giảm trong tích tắc tại mỗi điểm đổi chiều nơi $\omega=0$; để kết luận chặt chẽ rằng con lắc có cản cuối cùng vẫn dừng hẳn cần thêm một bước lập luận nhỏ mà ta lược qua. Phép tính Jacobi có sẵn quy trình cơ học, còn hàm Lyapunov thì không: ta phải khéo đoán ra nó, và năng lượng hay hàm mất mát luôn là dự đoán đầu tiên tự nhiên nhất.

<!--en:2f244db9-->
Từ đầu bài tới đây, các công thức giải tích đã gánh vác toàn bộ công việc. Nhưng khi trường vector được cho bởi một mạng nơ-ron thì không còn công thức nghiệm nào nữa, và máy tính chỉ có thể bước từng bước nhỏ: đọc mũi tên, nhích một chút, rồi lại đọc mũi tên mới. Những bước rời rạc ấy trôi lệch bao xa khỏi quỹ đạo liên tục mà chúng bắt chước, và liệu chúng có thể thất bại ngay ở nơi bản thân phương trình vi phân hoàn toàn ổn định hay không?

<!--en:30ac03ff-->
## Tóm tắt

<!--en:6323980f-->
Một phương trình vi phân thường quy định vận tốc tại mọi điểm trong không gian, và câu hỏi đầu tiên là liệu quy luật ấy có xác định duy nhất một chuyển động hay không. Khi trường vector liên tục Lipschitz toàn cục thì câu trả lời là có: qua mỗi điểm chỉ có duy nhất một quỹ đạo đi tới và đi lùi, nhờ đó ánh xạ dòng là một song ánh và ta có thể dùng trường vector để định nghĩa mô hình. Các hệ tuyến tính giải được tường minh nhờ $e^{\mathbf At}=\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$: phần thực của trị riêng quyết định sự tắt dần, còn phần ảo quyết định chuyển động quay. Khi giữ tín hiệu đầu vào không đổi trên từng bước, phương trình liên tục chuyển thành hệ thức truy hồi hoàn toàn chính xác và luôn ổn định ở mọi kích thước bước chừng nào hệ liên tục ổn định. Các trị riêng cho biết tốc độ tắt dần về dài hạn chứ không chặn biên độ vọt lên trong giai đoạn quá độ, đồng thời tại điểm bất động hyperbolic chúng phân loại trường phi tuyến thông qua ma trận Jacobi của nó. Ở nơi ma trận Jacobi chưa phân xử được hoặc khi độ lệch khỏi điểm cân bằng đã lớn, hàm Lyapunov sẽ đảm nhận vai trò đó: một đại lượng như năng lượng hay hàm mất mát mà không quỹ đạo nào có thể làm tăng lên. Tuy nhiên, tất cả những công cụ lý thuyết trên vẫn chưa trực tiếp tính ra quỹ đạo số khi bài toán không có công thức nghiệm dạng đóng.

<!--en:2294243a-->
## Bài tập

<!--en:9dc8c524-->
1. **Một số mũ, hai kiểu thất bại.** Xét phương trình $\dot x=|x|^\alpha$ với $\alpha>0$.
    1. Với $0<\alpha<1$, hãy tìm tất cả các nghiệm thỏa mãn $x(0)=0$, và kiểm tra rằng $\alpha=\tfrac12$ cho lại đúng chùm quạt trong :numref:`fig_mdl-dyn-uniqueness-fan`. Giả thiết nào của định lý Picard–Lindelöf bị vi phạm, và vi phạm tại điểm nào?
    1. Với $\alpha=1$, định lý áp dụng được. Hằng số $L$ bằng bao nhiêu, và nghiệm xuất phát từ $x(0)=0$ là gì?
    1. Với $\alpha>1$ và $x_0>0$, hãy giải phương trình theo cách bài học đã giải $\dot x=x^2$ (lấy đạo hàm $x^{1-\alpha}$) và tìm thời điểm nghiệm chạm vô cùng. Lúc này giả thiết nào bị vi phạm? Hãy chứng minh rằng dù vậy nghiệm xuất phát từ $x(0)=0$ vẫn là duy nhất. (Hai nghiệm bất kỳ đều nằm trong đoạn $|x|\le1$ trong một khoảng thời gian ngắn mà ở đó trường thỏa mãn Lipschitz với hằng số $\alpha$; hãy áp dụng bước chứng minh tính duy nhất trên một đoạn ngắn rồi nối tiếp.)
    1. Đảo ngược chiều thời gian trong trường hợp $\alpha=\tfrac12$. Phương trình $\dot x=-\sqrt x$ với $x\ge0$, trong hệ đơn vị thích hợp, mô tả mực nước trong một chiếc xô đang tháo cạn qua lỗ thủng ở đáy (định luật Torricelli). Hãy chứng minh mọi nghiệm đều chạm giá trị $0$ trong thời gian hữu hạn rồi nằm yên tại đó. Nhìn một chiếc xô cạn khô không thể biết nó đã cạn từ lúc nào: khẳng định nào trong hệ quả về ánh xạ dòng không còn đúng ở đây?
   :exlabel:`ex_mdl-odes-solvers-uniqueness-exponent`

<!--en:c275d724-->
1. **Độ tách rời giữa hai quỹ đạo.** Xét trường vector có dạng $\mathbf{f}(\mathbf{x}) = \mathbf W_2 \tanh(\mathbf W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$, đúng dạng trường mà một ODE nơ-ron tích phân (:numref:`sec_mdl-neural-odes-cnf`).
    1. Hãy chứng minh $\mathbf{f}$ liên tục Lipschitz với hằng số $L = \|\mathbf W_2\|\,\|\mathbf W_1\|$ theo chuẩn phổ. Chứng minh đó sử dụng tính chất nào của hàm $\tanh$? Cận này có thay đổi không nếu thay $\tanh$ bằng ReLU?
    1. Giả sử $\mathbf{x}(t)$ và $\mathbf{y}(t)$ là hai quỹ đạo của một trường tự trị có hằng số Lipschitz $L$. Hãy lấy đạo hàm $\|\mathbf{x}(t) - \mathbf{y}(t)\|^2$ để chứng minh rằng

       $$
       e^{-Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\|
       \le \|\mathbf{x}(t) - \mathbf{y}(t)\|
       \le e^{Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\| .
       $$

       Cận dưới nói lên điều gì đối với hai quỹ đạo xuất phát từ hai điểm phân biệt? Hai cận trên và dưới cho biết điều gì về hằng số Lipschitz của $\Phi_T$ và của ánh xạ ngược của nó?
   :exlabel:`ex_mdl-odes-solvers-trajectory-separation`

<!--en:7a64e5f0-->
1. **Trị riêng bội.** Ma trận $\mathbf A=\left(\begin{smallmatrix}\lambda&1\\0&\lambda\end{smallmatrix}\right)$ với $\lambda$ thực chỉ có một trị riêng duy nhất và một phương riêng duy nhất, nên :eqref:`eq_mdl-ode-matrix-exp-eig` không áp dụng được.
    1. Hãy viết $\mathbf A=\lambda\mathbf I+\mathbf N$ và sử dụng $\mathbf N^2=\mathbf 0$ để chứng minh $e^{\mathbf At}=e^{\lambda t}\left(\begin{smallmatrix}1&t\\0&1\end{smallmatrix}\right)$. Vì sao ở đây được phép tách hàm mũ ma trận?
    1. Xuất phát từ $\mathbf x_0=(0,1)$, tọa độ thứ nhất có dạng $te^{\lambda t}$. Với $\lambda<0$, hãy tìm giá trị cực đại của nó và thời điểm đạt cực đại. Với giá trị nào của $\lambda$ thì nhân tử $t$ làm đảo ngược kết luận ổn định nếu chỉ nhìn vào dấu của $\lambda$?
    1. Cho hai trị riêng của ma trận trong :numref:`subsec_mdl-ode-transient-growth` tiến lại sát nhau. Với ma trận $\left(\begin{smallmatrix}-1&10\\0&-1-\varepsilon\end{smallmatrix}\right)$ và $\mathbf x_0=(0,1)$, hãy tính $x_1(t)$ cùng giới hạn của nó khi $\varepsilon\to0$. Góc giữa hai phương riêng thay đổi thế nào ở giới hạn này, và điều đó gợi ra trực giác gì về một ma trận không chéo hóa được?
   :exlabel:`ex_mdl-odes-solvers-repeated-eigenvalue`

<!--en:6c7425ef-->
1. [code] **Khâu giữ bậc không.** Xét phương trình vô hướng $\dot x=\lambda x+b\,u(t)$ với $\lambda<0$. (Bài tập về các quy tắc rời rạc hóa trong :numref:`sec_ssm` đối chiếu phép giữ bậc không này với ba cách khác để chuyển phương trình trên thành hệ thức truy hồi.)
    1. Hãy cụ thể hóa :eqref:`eq_mdl-ode-zoh` về trường hợp một chiều để thu được $\bar a=e^{h\lambda}$ và $\bar b=(e^{h\lambda}-1)\,b/\lambda$, rồi tìm giới hạn của $\bar b$ khi $\lambda\to0$. Hãy chứng minh khi đầu vào là hằng số thì hệ thức truy hồi và phương trình vi phân hội tụ về cùng một giá trị dừng.
    1. Trên dãy mẫu $u(t_n)$ của một đầu vào biến thiên liên tục, hệ thức truy hồi giải chính xác phương trình vi phân chịu tác động bởi tín hiệu hình bậc thang. Hãy lập luận rằng trung bình thì tín hiệu bậc thang chính là tín hiệu đầu vào bị trễ đi một khoảng $h/2$, từ đó suy ra tới bậc nhất theo $h$ thì sai số tại thời điểm $T$ có độ lớn $\tfrac h2\bigl|\int_0^Te^{\lambda(T-s)}\,b\,u'(s)\,ds\bigr|$. Hãy tính giá trị biểu thức này cho $\lambda=-1$, $b=1$, $u=\sin$ và $T=2$. Kết quả sát tới mức nào so với ba sai số mà ô mã trong :numref:`subsec_mdl-ode-driven-linear` đã in ra cho $\lambda=-1$?
    1. Hãy sửa ô mã của tiểu mục đó để lấy mẫu đầu vào tại điểm giữa của mỗi bước nhảy, tức $u(t_n+h/2)$. Khi đó sai số ứng với $\lambda=-1$ giảm theo $h$ với bậc nào, và vì sao?
   :exlabel:`ex_mdl-odes-solvers-zero-order-hold`

<!--en:af708a52-->
1. [code] **Tăng trưởng quá độ và tính phi chuẩn tắc.** ● Bài học đã chỉ ra một ma trận có hiện tượng tăng trưởng quá độ. Bài tập này khảo sát sự phụ thuộc của mức tăng trưởng vào góc giữa các vector riêng, rồi bắt gặp lại đúng hiện tượng ấy trong thuật toán động lượng.
    1. Với $\mathbf A_\nu=\left(\begin{smallmatrix}-1&\nu\\0&-2\end{smallmatrix}\right)$ và $\mathbf x_0=(0,1)$, hãy chứng minh $x_1(t)=\nu(e^{-t}-e^{-2t})$, đồng thời tìm giá trị đỉnh của $x_1$ và thời điểm đạt đỉnh. Hãy tìm bằng phương pháp số giá trị $\nu$ nhỏ nhất để chuẩn $\|\mathbf x(t)\|$ có lúc vượt quá $\|\mathbf x_0\|$.
    1. Hãy tính góc giữa hai vector riêng của $\mathbf A_\nu$ theo hàm của $\nu$, biểu diễn $\mathbf x_0$ trong cơ sở riêng và giải thích đợt tăng trưởng quá độ như sự lệch pha triệt tiêu giữa hai thành phần lớn.
    1. Hãy tính bằng số $\max_t\|e^{\mathbf A_\nu t}\|_2$ cho $\nu=1,5,10,20$ và so sánh với đỉnh của quỹ đạo xuất phát từ $(0,1)$. Vì sao đại lượng thứ nhất không bao giờ nhỏ hơn đại lượng thứ hai?
    1. Động lượng quả cầu nặng trên hàm $\mathcal L(x)=\tfrac\lambda2x^2$ tuân theo hệ thức truy hồi $x_{k+1}=(1+\beta-\eta\lambda)x_k-\beta x_{k-1}$, vốn được bài tập :exref:`ex_mdl-odes-solvers-heavy-ball-ode` trong :numref:`sec_mdl-euler-runge-kutta` thiết lập từ dao động tử tắt dần. Đó là ánh xạ tuyến tính $(x_{k+1},x_k)=\mathbf M(x_k,x_{k-1})$ với $\mathbf M=\left(\begin{smallmatrix}1+\beta-\eta\lambda&-\beta\\1&0\end{smallmatrix}\right)$. Hãy chứng minh $\mathbf M$ không chuẩn tắc, tức là $\mathbf M\mathbf M^\top\ne\mathbf M^\top\mathbf M$ (các ma trận chuẩn tắc có hệ vector riêng trực giao nên không bao giờ tăng trưởng quá độ, xem :numref:`subsec_mdl-transient-growth`). Với $\beta=0.9$, hãy tính các trị riêng tại $\eta\lambda=0.1$ và tại $\eta\lambda=3$, rồi kiểm tra rằng mô-đun của chúng đều bằng $\sqrt\beta\approx0.95$ ở cả hai trường hợp. Hãy chạy cả hai cấu hình từ trạng thái đứng yên $x_0=x_{-1}=1$. Ở lượt chạy nào thì $\|(x_{k+1},x_k)\|$ tăng lên trước khi tắt dần, tăng trong bao nhiêu bước, đạt đỉnh bằng bao nhiêu, và hàm mất mát thay đổi thế nào ngay ở bước đầu tiên? Kết quả này nhắc nhở điều gì khi ta thấy vài vòng lặp đầu của thuật toán động lượng tăng vọt rồi vội kết luận thuật toán phân kỳ?
   :exlabel:`ex_mdl-odes-solvers-transient-growth`

<!--en:8c220ea4-->
1. **Dòng gradient không thể chạy thành vòng khép kín.** Giả sử $\mathcal L$ khả vi liên tục hai lần và bị chặn dưới, đồng thời xét dòng gradient $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$.
    1. Hãy chứng minh $\tfrac{d}{dt}\mathcal L(\mathbf x(t))=-\|\nabla\mathcal L(\mathbf x(t))\|^2$. Từ đó hãy kết luận không có quỹ đạo nào quay trở lại điểm mà nó đã rời đi, nghĩa là dòng gradient không thể có quỹ đạo đóng và không thể có tâm.
    1. Hãy lấy tích phân đồng nhất thức trên từ $0$ đến $T$ để chứng minh $\min_{t\le T}\|\nabla\mathcal L(\mathbf x(t))\|^2\le(\mathcal L(\mathbf x_0)-\inf\mathcal L)/T$. Cận trên này không cần đến những giả thiết quen thuộc nào về hàm mất mát?
    1. Trò chơi $\min_{x_1}\max_{x_2}x_1x_2$, trong đó $x_1$ hạ xuống còn $x_2$ leo lên theo giá trị $x_1x_2$, tạo ra trường vector $\dot x_1=-x_2$, $\dot x_2=x_1$: chính là phép quay $\mathbf K$. Hãy chứng minh trường này không phải là âm gradient của bất kỳ hàm vô hướng nào. (Hãy so sánh $\partial f_1/\partial x_2$ với $\partial f_2/\partial x_1$.) Khi đó kết quả câu (a) cho thấy sự khác biệt căn bản nào giữa việc tối ưu một hàm mất mát duy nhất và việc huấn luyện hai người chơi đối kháng nhau?
   :exlabel:`ex_mdl-odes-solvers-gradient-flow-orbits`

<!--en:08d9d6ed-->
1. **Giới hạn của phép tuyến tính hóa.**
    1. Trường $\dot x=x^2$ có đạo hàm Jacobi bằng $0$ tại gốc tọa độ, giống hai trường bậc ba trong bài. Nghiệm tổng quát tìm được trong :numref:`sec_mdl-ode-existence-uniqueness` áp dụng cho mọi điểm đầu $x_0$. Hãy tìm tập hợp các điểm đầu mà từ đó trạng thái tiến về gốc tọa độ. Gốc tọa độ ổn định, mất ổn định, hay chỉ ổn định từ một phía? Định lý Hartman–Grobman phát biểu gì về cả ba trường phi tuyến này?
    1. Đối với con lắc có lực cản, hãy tìm hệ số cản $c$ mà tại đó điểm cân bằng đáy chuyển từ xoắn ốc sang nút. Hãy phác họa chân dung pha quanh vị trí đáy ứng với $c=0.5$, $c=2$ và $c=4$, đồng thời mô tả chuyển động của con lắc khi được thả ra trong từng trường hợp.
    1. Hàm mất mát $\mathcal L(w_1,w_2)=\tfrac12(w_1w_2-1)^2$ là mất mát của mạng tuyến tính sâu nhỏ nhất – tích của hai trọng số được khớp vào mục tiêu $1$. Hãy viết tường minh dòng gradient $\dot{\mathbf w}=-\nabla\mathcal L(\mathbf w)$, tìm tất cả các điểm bất động và phân loại gốc tọa độ. Hãy chứng minh tại mọi điểm nằm trên đường cong $w_1w_2=1$, ma trận Jacobi có hai trị riêng là $0$ và $-(w_1^2+w_2^2)$. Vì sao không một điểm nào nằm trên cả một đường cong gồm toàn điểm bất động có thể là điểm hyperbolic, và trị riêng âm còn lại vẫn cho bạn biết thông tin hình học gì?
   :exlabel:`ex_mdl-odes-solvers-linearization-limits`

<!--en:da2ea984-->
[Thảo luận](https://d2l.discourse.group/t/36837)

<!--en:e7f22f91-->
Phương trình vi phân thường, chân dung pha và dòng<br>**trường vector · tính duy nhất Picard–Lindelöf · song ánh dòng · hàm mũ ma trận · chân dung pha**

<!--en:4e05de68-->
::: {.slide title="Khi nào trường vận tốc xác định một chuyển động duy nhất?"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:654a794b-->
- **Lipschitz toàn cục ($\dot{x} = -x, x_0 = 1$):** Nghiệm duy nhất $x(t) = e^{-t}$ trên mọi đoạn $[0, T]$, xác định dòng khả nghịch $\Phi_t(x_0) = e^{-t}x_0$.

<!--en:1979111b-->
- **Không Lipschitz ($\dot{x} = \sqrt{|x|}, x_0 = 0$):** Vô số nghiệm $x_c(t) = (t-c)^2/4$ rẽ nhánh từ điểm $0$, phá vỡ tính duy nhất và tính khả nghịch.

<!--en:90374138-->
- **Chỉ Lipschitz cục bộ ($\dot{x} = x^2, x_0 > 0$):** Duy nhất cục bộ, nhưng bùng nổ ra $\infty$ tại thời điểm hữu hạn $t^\star = 1/x_0$.

<!--en:09fd35c3-->
::: {.slide title="Chuyển động sơ cấp: suy giảm hàm mũ và phép quay"}

<!--en:b47479c8-->
[Khối cơ sở]{.kicker}

<!--en:b2ec6167-->
- **Suy giảm hướng tâm ($\dot{x} = -x$):** Vận tốc hướng vào tâm tỷ lệ với khoảng cách, co độ lớn theo $|x(t)| = e^{-t}|x_0|$.

<!--en:942c478a-->
- **Phép quay trực giao ($\dot{\mathbf{x}} = \mathbf{K}\mathbf{x}$ với $\mathbf{K} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$):** Vì $\mathbf{x}^\top\mathbf{K}\mathbf{x} = 0$, vận tốc luôn vuông góc với vị trí, bảo toàn độ dài $\frac{d}{dt}\|\mathbf{x}\|^2 = 0$ ở tốc độ góc đơn vị.

<!--en:c054243a-->
- **Xoắn ốc phẳng tổ hợp ($\mathbf{A} = -\tfrac12\mathbf{I} + \mathbf{K}$):** Các trị riêng $\lambda = -0.5 \pm \mathrm{i}$ suy giảm theo $e^{-t/2}$ trong khi quay với tốc độ $1\text{ rad/s}$.

<!--en:d33fce0d-->
::: {.slide title="Ví dụ xuyên suốt: suy giảm cộng phép quay tạo thành xoắn ốc"}

<!--en:884f9431-->
[Trường vector]{.kicker}

<!--en:49299a46-->
Kết hợp nửa tốc độ suy giảm với phép quay đơn vị tạo thành hệ phẳng xuyên suốt của ta $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$:

<!--en:da3aab77-->
- **Ma trận hệ thống:** $\mathbf{A} = -\tfrac{1}{2}\mathbf{I} + \mathbf{K} = \left(\begin{smallmatrix}-0.5 & -1 \\ 1 & -0.5\end{smallmatrix}\right)$.

<!--en:9e1a3119-->
- **Tiến triển độ dài:** Số hạng quay $\mathbf{K}$ bảo toàn độ dài trong khi $-\tfrac{1}{2}\mathbf{I}$ làm co nó lại:
  $$\frac{d}{dt}\|\mathbf{x}\|^2 = 2\,\mathbf{x}^\top \mathbf{A}\mathbf{x} = -\|\mathbf{x}\|^2$$

<!--en:7fa8a8fd-->
- **Quỹ đạo xoắn ốc:** Chuẩn suy giảm theo $\|\mathbf{x}(t)\| = e^{-t/2}\|\mathbf{x}_0\|$ đồng thời quay với tốc độ $1$ rad/s vào điểm bất động $\mathbf{x}^\star = \mathbf{0}$.

<!--en:baba7de1-->
- **Dấu ấn trị riêng:** $\mathbf{A}$ có cặp trị riêng phức $\lambda = -0.5 \pm \mathrm{i}$ (phần thực $=$ tốc độ suy giảm $-\tfrac{1}{2}$, phần ảo $=$ tốc độ góc $\pm 1$).

<!--en:65c8ab99-->
::: {.slide title="Bài toán giá trị đầu và dạng tích phân tương đương"}

<!--en:b2ddf5af-->
[Định nghĩa hình thức]{.kicker}

<!--en:b21552be-->
Phương trình vi phân thường cấp một tổng quát ấn định một vector vận tốc tại mọi điểm và mọi thời điểm, đi kèm một trạng thái xuất phát:

<!--en:8e5d6e64-->
- **Trường vector ($\mathbf{f}: \mathbb{R}^d \times \mathbb{R} \to \mathbb{R}^d$):** Gán mũi tên vận tốc $\mathbf{f}(\mathbf{x}, t)$ cho từng vị trí $\mathbf{x}$ ở thời điểm $t$. Hệ là **tự trị** khi $\mathbf{f}(\mathbf{x})$ không phụ thuộc $t$ (mũi tên đứng yên trong khi chất điểm chuyển động).

<!--en:b783c574-->
- **Quỹ đạo ($\mathbf{x}(t)$):** Đường cong khả vi đi qua $\mathbf{x}_0$ có tiếp tuyến $\dot{\mathbf{x}}(t)$ trùng khớp mũi tên cục bộ $\mathbf{f}(\mathbf{x}(t), t)$ tại mọi thời điểm.

<!--en:fee421ef-->
- **Dạng tích phân tương đương:** Tích phân hai vế từ $0$ đến $t$ theo định lý cơ bản của giải tích biểu diễn trạng thái bằng giá trị đầu cộng với vận tốc tích lũy:
  $$\mathbf{x}(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\mathbf{x}(s), s)\,ds$$

<!--en:f4144cab-->
::: {.slide title="Khi tính duy nhất thất bại: rẽ nhánh phi Lipschitz"}

<!--en:db490683-->
[Phản ví dụ]{.kicker}

<!--en:2d395cab-->
Nếu vận tốc biến thiên quá đột ngột quanh một điểm, một điều kiện đầu duy nhất có thể sinh ra vô số quỹ đạo hợp lệ:

<!--en:2e5e7f0d-->
- **Phương trình chùm quạt:** Xét $\dot{x} = \sqrt{|x|}$ khởi hành từ trạng thái đứng yên ($x_0 = 0$).

<!--en:5a1fcc94-->
- **Vô số nghiệm:** Ngoài $x(t) \equiv 0$, chất điểm có thể nằm chờ tại $0$ tới bất kỳ thời điểm khởi hành $c \ge 0$ nào rồi mới rời đi theo nhánh parabol:
  $$x_c(t) = \begin{cases} 0, & t \le c \\ (t - c)^2 / 4, & t > c \end{cases}$$

<!--en:1693e18f-->
- **Nguyên nhân gốc rễ:** Đạo hàm $\frac{d}{dx}\sqrt{x} = \frac{1}{2\sqrt{x}} \to \infty$ khi $x \to 0^+$. Không hằng số tuyến tính $L$ nào chặn được $|f(x) - f(0)| \le L|x - 0|$ quanh gốc tọa độ.

<!--en:4f4bfefe-->
::: {.slide title="Phép lặp Picard: xây dựng nghiệm bằng tích phân"}

<!--en:76c65690-->
[Tính tồn tại kiến thiết]{.kicker}

<!--en:0417702b-->
**Toán tử tích phân Picard** $P$ ánh xạ mỗi đường đi liên tục $\boldsymbol{\varphi}$ thành một đường đi tinh chỉnh hơn:

<!--en:3501dffe-->
- **Tương đương điểm bất động:** $\boldsymbol{\varphi} = P\boldsymbol{\varphi}$ khi và chỉ khi $\boldsymbol{\varphi}$ là nghiệm của ODE.

<!--en:83949e4d-->
- **Ánh xạ co Banach:** Khi $\mathbf{f}$ liên tục Lipschitz toàn cục với hằng số $L$, chọn $\delta = 1/(2L)$ giúp giảm một nửa khoảng cách giữa các đường đi sau mỗi bước lặp, và $\lceil 2LT \rceil$ lần nối chặng đều nhau sẽ phủ kín mọi chân trời $[0, T]$.

<!--en:2cda6d9c-->
::: {.slide title="Định lý tồn tại và duy nhất nghiệm Picard–Lindelöf"}

<!--en:0fcbf466-->
[Định lý cốt lõi]{.kicker}

<!--en:f041125c-->
Một cận toàn cục chặn tốc độ biến thiên của trường vector từ điểm này sang điểm khác biến toán tử Picard $P$ thành ánh xạ co nghiêm ngặt:

<!--en:e5fa8317-->
**Định lý (Picard–Lindelöf):** Nếu $\mathbf{f}(\mathbf{x}, t)$ liên tục theo $t$ và **$L$-Lipschitz toàn cục** theo $\mathbf{x}$,
$$\|\mathbf{f}(\mathbf{x}, t) - \mathbf{f}(\mathbf{y}, t)\| \le L\,\|\mathbf{x} - \mathbf{y}\| \qquad \text{for all } \mathbf{x}, \mathbf{y} \in \mathbb{R}^d,\; t \in [0, T],$$
thì bài toán $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$, $\mathbf{x}(0) = \mathbf{x}_0$ có **duy nhất một** nghiệm trên $[0, T]$ với mọi $\mathbf{x}_0$ và mọi $T > 0$.

<!--en:3667f4ce-->
- **Tính co trên khoảng ngắn:** Đo khoảng cách giữa hai đường đi bằng $d(\boldsymbol{\varphi}, \boldsymbol{\psi}) = \max_{t \le \delta}\|\boldsymbol{\varphi}(t) - \boldsymbol{\psi}(t)\|$, đưa hằng số Lipschitz qua dấu tích phân cho ta:
  $$d(P\boldsymbol{\varphi}, P\boldsymbol{\psi}) \le \int_0^\delta L\,\|\boldsymbol{\varphi}(s) - \boldsymbol{\psi}(s)\|\,ds \le L\delta\,d(\boldsymbol{\varphi}, \boldsymbol{\psi})$$

<!--en:468633f8-->
- **Mở rộng toàn cục:** Chọn $\delta = \frac{1}{2L}$ làm giảm một nửa khoảng cách sau mỗi bước Picard, bảo đảm hội tụ và duy nhất trên $[0, \delta]$. Vì $L$ là hằng số toàn cục nên $\delta$ không phụ thuộc vào trạng thái, nhờ đó $\lceil 2LT \rceil$ lần khởi động lại phủ trọn đoạn $[0, T]$.

<!--en:80952ad5-->
::: {.slide title="Lipschitz cục bộ không có cận toàn cục: bùng nổ hữu hạn"}

<!--en:49c0f019-->
[Giới hạn của định lý]{.kicker}

<!--en:43a03770-->
Khi $f(x) = x^2$ chỉ thỏa mãn Lipschitz *cục bộ* ($L_\rho = 2\rho$ trên miền $|x| \le \rho$), nghiệm thoát ra $+\infty$ trong thời gian hữu hạn:

<!--en:036df52c-->
- **Vì sao định lý dừng tác dụng:** Khi $x(t)$ lớn dần, bước Picard an toàn $\delta_\rho = 1/(2L_\rho) = 1/(4\rho)$ co nhỏ lại, khiến tổng các chặng khởi động lại có thể hội tụ về một thời điểm hữu hạn. Chúng chỉ bảo đảm nghiệm tồn tại trong chốc lát; thời điểm bùng nổ $t^\star = 1/x_0$ đọc được ngay từ công thức nghiệm.

<!--en:f72b3a4b-->
::: {.slide title="Ánh xạ dòng là một song ánh trơn của không gian"}

<!--en:be301acf-->
[Ánh xạ dòng và tính khả nghịch]{.kicker}

<!--en:83aadfbc-->
Cố định một trường vector Lipschitz toàn cục và thay đổi $\mathbf{x}_0$ xác định **ánh xạ dòng** $\Phi_t(\mathbf{x}_0) = \mathbf{x}(t)$:

<!--en:7c5b9f23-->
- **Song ánh và không cắt nhau:** Đảo ngược thời gian ($\dot{\mathbf{y}} = -\mathbf{f}(\mathbf{y}, T-s)$) vẫn giữ nguyên tính $L$-Lipschitz toàn cục, nên hai quỹ đạo phân biệt không bao giờ cắt nhau trong không-thời gian và $\Phi_T : \mathbb{R}^d \to \mathbb{R}^d$ là một song ánh trơn.

<!--en:f1777f28-->
::: {.slide title="Hệ tuyến tính và chuỗi hàm mũ ma trận"}

<!--en:9b37e004-->
[ODE tuyến tính]{.kicker}

<!--en:68508eaa-->
Giống hệt như $\dot{x} = ax$ có nghiệm $x(t) = e^{at}x_0$, hệ tuyến tính $d$ chiều $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ được giải bằng chuỗi lũy thừa **hàm mũ ma trận**:

<!--en:006ccca1-->
- **Hội tụ mọi nơi:** Tính dưới nhân của chuẩn phổ ($\|\mathbf{A}^k\| \le \|\mathbf{A}\|^k$) bảo đảm từng số hạng của chuỗi bị chặn bởi chuỗi mũ vô hướng hội tụ $e^{\|\mathbf{A}\||t|}$.

<!--en:927b1c1b-->
- **Lấy đạo hàm từng số hạng:** Đạo hàm chuỗi lũy thừa cho thấy $\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0$ là nghiệm Picard–Lindelöf duy nhất ($L = \|\mathbf{A}\|_2$):
  $$\frac{d}{dt}e^{\mathbf{A}t} = \sum_{k=1}^\infty \frac{\mathbf{A}^k t^{k-1}}{(k-1)!} = \mathbf{A}\sum_{j=0}^\infty \frac{(\mathbf{A}t)^j}{j!} = \mathbf{A}e^{\mathbf{A}t}$$

<!--en:367e8dea-->
::: {.slide title="Tách phổ thành các mode riêng độc lập"}

<!--en:54cce930-->
[Phân rã trị riêng]{.kicker}

<!--en:5e432331-->
Chéo hóa $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ giúp rút gọn lũy thừa $(\mathbf{A}t)^k = \mathbf{V}(\boldsymbol{\Lambda}t)^k\mathbf{V}^{-1}$ và tách rời hàm mũ ma trận:

<!--en:18568d64-->
- **Chồng chập các mode:** Khai triển $\mathbf{x}_0 = \sum_{j=1}^d c_j\mathbf{v}_j$ tách hệ thành $d$ hàm mũ vô hướng độc lập $\mathbf{x}(t) = \sum_{j=1}^d c_j e^{\lambda_j t}\mathbf{v}_j$.

<!--en:ecdd5b1d-->
::: {.slide title="Hàm mũ ma trận dạng đóng cho xoắn ốc phẳng"}

<!--en:0b66c979-->
[Ma trận giao hoán]{.kicker}

<!--en:5529fb2b-->
Vì $-\tfrac12\mathbf{I}$ và $\mathbf{K}$ giao hoán với nhau, $e^{(-\frac12\mathbf{I} + \mathbf{K})t} = e^{-t/2\mathbf{I}}e^{\mathbf{K}t}$:

<!--en:c79b4d08-->
- **Lũy thừa tuần hoàn của $\mathbf{K}$:** Do $\mathbf{K}^2 = -\mathbf{I}$, các lũy thừa chẵn cộng lại thành $\cos t\,\mathbf{I}$ và các lũy thừa lẻ cộng lại thành $\sin t\,\mathbf{K}$.

<!--en:9e1dfab1-->
- **Cảnh báo khi không giao hoán:** Khi $\mathbf{P}\mathbf{Q} \neq \mathbf{Q}\mathbf{P}$, ta có $e^{\mathbf{P}+\mathbf{Q}} \neq e^{\mathbf{P}}e^{\mathbf{Q}}$.

<!--en:8426aec9-->
::: {.slide title="Lãi kép ma trận chỉ hội tụ với tốc độ O(1/n)"}

<!--en:1b718c47-->
[Kiểm chứng số]{.kicker}

<!--en:15235b60-->
Đi $n$ bước ngắn độ dài $t/n$ dọc theo trường tuyến tính cho xấp xỉ lãi kép $(\mathbf{I} + t\mathbf{A}/n)^n \approx e^{\mathbf{A}t}$, với sai số trên từng trị riêng bị chi phối bởi khai triển $\log(1 + z) = z - z^2/2 + \cdots$:

<!--en:afbe814b-->
::: {.slide title="Phổ trị riêng và chân dung pha trên mặt phẳng"}

<!--en:72437262-->
[Phân loại tính ổn định]{.kicker}

<!--en:81a2caed-->
Viết mỗi trị riêng thành $\lambda_j = a_j + \mathrm{i}\,b_j$, biên độ của mode co giãn theo $|e^{\lambda_j t}| = e^{a_j t}$ trong khi quay với tốc độ góc $b_j$:

<!--en:1043917c-->
- **Ổn định tiệm cận ($\max_j a_j < 0$):** Mọi mode đều suy giảm về $\mathbf{0}$ với tốc độ bị ấn định bởi trị riêng chậm nhất $-\max_j \operatorname{Re}\lambda_j$.

<!--en:57be10ce-->
- **Mất ổn định ($\max_j a_j > 0$):** Mọi trạng thái đầu có thành phần dọc theo vector riêng giãn $\mathbf{v}_j$ đều thoát ra xa theo hàm mũ.

<!--en:53ba49e5-->
- **Dòng gradient so với trò chơi đối kháng:** Hạ gradient liên tục $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ có ma trận Hesse đối xứng $\mathbf{H}$ mang trị riêng thuần thực (chỉ tạo ra nút và yên ngựa ở hàng trên); các trò chơi cực tiểu – cực đại như GAN có trị riêng phức tạo quỹ đạo quay quanh tâm hoặc xoắn ốc (hàng dưới).

<!--en:a09199eb-->
::: {.slide title="Hệ tuyến tính có kích thích ngoài và biến thiên hằng số"}

<!--en:6f1aa65e-->
[Mô hình không gian trạng thái]{.kicker}

<!--en:9477a65c-->
Trong mô hình không gian trạng thái (SSM) thời gian liên tục, chuỗi tín hiệu đầu vào $\mathbf{u}(t)$ điều khiển trạng thái ẩn thông qua ma trận đầu vào $\mathbf{B}$:

<!--en:98b5fe48-->
- **Thừa số tích phân ($e^{-\mathbf{A}t}$):** Kéo trạng thái ngược về $t = 0$ dọc theo chuyển động tự do giúp triệt tiêu số hạng $\mathbf{A}\mathbf{x}$ nhờ quy tắc đạo hàm của tích:
  $$\frac{d}{dt}\left(e^{-\mathbf{A}t}\mathbf{x}(t)\right) = e^{-\mathbf{A}t}\big(\dot{\mathbf{x}}(t) - \mathbf{A}\mathbf{x}(t)\big) = e^{-\mathbf{A}t}\mathbf{B}\mathbf{u}(t)$$

<!--en:7e4e36fb-->
- **Công thức biến thiên hằng số:** Tích phân từ $0$ đến $t$ rồi nhân với $e^{\mathbf{A}t}$ biểu diễn trạng thái bằng giá trị đầu suy giảm cộng với tích chập trên toàn bộ lịch sử đầu vào:
  $$\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0 + \int_0^t e^{\mathbf{A}(t-s)}\,\mathbf{B}\mathbf{u}(s)\,ds$$

<!--en:80628228-->
::: {.slide title="Giữ bậc không: rời rạc hóa chính xác cho SSM"}

<!--en:8b924e9f-->
[Truy hồi chính xác]{.kicker}

<!--en:f4f354e6-->
Giữ đầu vào không đổi trên từng bước ($\mathbf{u}(s) = \mathbf{u}_n$ trên $[t_n, t_n + h)$) đem lại **công thức truy hồi ZOH chính xác** cho các mô hình không gian trạng thái (S4, Mamba):

<!--en:6d0092e4-->
- **Ổn định vô điều kiện:** Bất cứ khi nào $\operatorname{Re}\lambda < 0$, ta luôn có $|\bar{a}| = e^{h\operatorname{Re}\lambda} < 1$ với *mọi* kích thước bước $h > 0$ (tại $\lambda = -50, h = 0.05$, $\bar{a} = e^{-2.5} \approx 0.082$, trong khi hệ số Euler $1 + h\lambda = -1.5$ bùng nổ).

<!--en:1e1623a0-->
::: {.slide title="Đo kiểm khâu giữ bậc không trên mode nhanh và mode chậm"}

<!--en:f473cea7-->
[Thí nghiệm số]{.kicker}

<!--en:7969fa86-->
Tích phân $\dot{x} = \lambda x + \sin t$ tới $T = 2$ với đầu vào giữ hằng trên từng bước chỉ gây sai số giữ bậc $O(h)$ trên sóng sin đang biến thiên chứ không bao giờ mất ổn định – ngay cả khi $h|\lambda| = 25$:

<!--en:47f3c515-->
Tại $\lambda = -50$ và $h = 0.5$, bước nhảy dài gấp $25\times$ thời gian hồi phục $1/|\lambda|$, vậy mà truy hồi ZOH vẫn hoàn toàn vững chắc ($e^{h\lambda} = 1.4 \times 10^{-11}$, sai số $1.6 \times 10^{-3}$) trong khi $1 + h\lambda = -24$ bùng nổ.

<!--en:212a1247-->
::: {.slide title="Ma trận phi chuẩn tắc và tăng trưởng quá độ trước khi tắt dần"}

<!--en:c11ee6eb-->
[Động lực học quá độ]{.kicker}

<!--en:fa2e9b03-->
Khi $\mathbf{A}\mathbf{A}^\top \neq \mathbf{A}^\top\mathbf{A}$, các vector riêng gần song song có thể gây ra đợt tăng trưởng quá độ đáng kể trước khi suy giảm tiệm cận:

<!--en:bc1fe4fc-->
- **Đỉnh chuẩn tăng vọt $2.5\times$:** Mặc dù $\lambda_1 = -1, \lambda_2 = -2 < 0$, hai vector riêng chỉ cách nhau góc $5.7^\circ$, làm $\|\mathbf{x}(t)\|$ leo lên $2.51$ tại $t = \log 2$ rồi mới tắt dần (giải thích hiện tượng vọt biên độ ở những bước đầu khi dùng động lượng).

<!--en:06620a31-->
::: {.slide title="Tuyến tính hóa cục bộ tại các điểm bất động hyperbolic"}

<!--en:8f51ad16-->
[Hệ phi tuyến]{.kicker}

<!--en:8e2928ec-->
Ở lân cận điểm bất động $\mathbf{f}(\mathbf{x}^\star) = \mathbf{0}$, một ODE phi tuyến trơn hành xử giống dạng tuyến tính hóa Jacobi $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta}$:

<!--en:4a1c5a2d-->
- **Định lý Hartman–Grobman:** Nếu $\mathbf{x}^\star$ là điểm **hyperbolic** ($\operatorname{Re}\lambda_j \neq 0$ với mọi $j$), dòng phi tuyến cục bộ liên hợp tô-pô với hệ tuyến tính $\dot{\boldsymbol{\delta}} = \mathbf{J}\boldsymbol{\delta}$.

<!--en:2dec53fc-->
- **Con lắc có cản ($\ddot{\phi} + 0.5\dot{\phi} + \sin\phi = 0$):** Vị trí đáy buông thõng $(0, 0)$ có $\lambda = -0.25 \pm 0.97\mathrm{i}$ (xoắn ốc ổn định); vị trí đỉnh dựng đứng $(\pi, 0)$ có $\lambda = +0.78, -1.28$ (điểm yên ngựa mất ổn định).

<!--en:2a22073e-->
::: {.slide title="Kiểm tra khái niệm: tính duy nhất, phổ và rời rạc hóa"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:807395a5-->
Hãy tự kiểm tra mức độ hiểu bài về trường vector, hàm mũ ma trận và tính ổn định cục bộ:

<!--en:9936dd28-->
1. **Tồn tại và duy nhất toàn cục:** Trong ba trường vô hướng $\dot{x} = \tanh(x)$, $\dot{x} = x^3$ và $\dot{x} = |x|^{1/3}$, trường nào bảo đảm quỹ đạo duy nhất trên $[0, T]$ từ mọi điểm xuất phát $x_0 \in \mathbb{R}$?

<!--en:4d0972e1-->
2. **Chân dung pha của dòng gradient:** Hạ gradient thời gian liên tục $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$ trên hàm mất mát khả vi hai lần $\mathcal{L}$ có bao giờ quay xoắn ốc quanh một điểm dừng $\mathbf{x}^\star$ được không?

<!--en:c1574285-->
3. **Tính ổn định bước nhảy của SSM:** Với $\dot{x} = -100x + u(t)$ rời rạc hóa ở bước $h = 0.1$, hãy so sánh hệ số nhân trạng thái ZOH chính xác $\bar{a}$ với hệ số nhân tuyến tính ngây thơ $1 + h\lambda$.

<!--en:557b98b6-->
**Đáp án:**

<!--en:812de3bd-->
1. Chỉ có $\dot{x} = \tanh(x)$ (liên tục Lipschitz toàn cục với $L = \max \operatorname{sech}^2(x) = 1$). Trường $x^3$ bùng nổ trong thời gian hữu hạn với mọi $x_0 \ne 0$, còn $|x|^{1/3}$ vi phạm tính duy nhất Lipschitz tại $x_0 = 0$.

<!--en:6e02cb6f-->
2. **Không:** Tại mọi điểm dừng, ma trận Jacobi của $-\nabla\mathcal{L}$ bằng âm ma trận Hesse đối xứng $-\mathbf{H}(\mathbf{x}^\star)$ vốn chỉ có trị riêng thuần thực ($\mathrm{i}b_j = 0$). Dòng gradient chỉ tạo ra nút và điểm yên ngựa, không bao giờ tạo ra xoắn ốc hay tâm.

<!--en:484476c9-->
3. ZOH chính xác cho $\bar{a} = e^{-10} \approx 4.5 \times 10^{-5}$ (co ổn định), trong khi $1 + h\lambda = 1 - 10 = -9$ bùng nổ gấp $9\times$ sau mỗi bước.

<!--en:277fad9d-->
::: {.slide title="Tóm tắt: phương trình vi phân thường và dòng"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:a9beea2b-->
| Khái niệm | Biểu thức toán học | Vai trò trong học sâu và hệ thống |

<!--en:6e7a2e03-->
| **Định lý Picard–Lindelöf** | $\|\mathbf{f}(\mathbf{x},t) - \mathbf{f}(\mathbf{y},t)\| \le L\|\mathbf{x} - \mathbf{y}\|$ | Bảo đảm các quỹ đạo duy nhất, không cắt nhau trên $[0, T]$ |

<!--en:9944859b-->
| **Ánh xạ dòng song ánh** | $\Phi_T(\mathbf{x}_0) = \mathbf{x}(T)$, $\Phi_T^{-1} = \Phi_{-T}$ | Giúp ODE nơ-ron và dòng chuẩn hóa liên tục có tính khả nghịch |

<!--en:3dcc1f3b-->
| **Hàm mũ ma trận** | $e^{\mathbf{A}t} = \mathbf{V}\mathrm{diag}(e^{\lambda_1 t}, \ldots, e^{\lambda_d t})\mathbf{V}^{-1}$ | Tách hệ động lực tuyến tính thành $d$ mode riêng độc lập |

<!--en:5638d654-->
| **Tính ổn định qua trị riêng** | $\lambda_j = a_j + \mathrm{i}b_j \implies |e^{\lambda_j t}| = e^{a_j t}$ | Phần thực $a_j < 0$ ấn định tốc độ tắt dần; phần ảo $b_j$ ấn định tốc độ quay |

<!--en:3bf046c9-->
| **Giữ bậc không (ZOH)** | $\mathbf{x}_{n+1} = e^{\mathbf{A}h}\mathbf{x}_n + \mathbf{A}^{-1}(e^{\mathbf{A}h}-\mathbf{I})\mathbf{B}\mathbf{u}_n$ | Hệ thức truy hồi chính xác, ổn định vô điều kiện cho mô hình không gian trạng thái |

<!--en:50dcccbc-->
| **Tuyến tính hóa Jacobi** | $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$ | Phân loại các điểm bất động (cực tiểu so với điểm yên ngựa trong dòng gradient) |
