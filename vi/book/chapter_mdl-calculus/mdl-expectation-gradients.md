<!--en:3f1a15d6-->
# Kỳ vọng và gradient của kỳ vọng

<!--en:d285a975-->
Hầu hết mọi hàm mất mát ta cực tiểu hóa từ đầu sách đến giờ đều có dạng trung bình: trung bình trên một minibatch mẫu, trên các mặt nạ dropout ngẫu nhiên hoặc trên nhiễu cộng vào đầu vào. Chừng nào nguồn ngẫu nhiên không phụ thuộc vào tham số mô hình, việc lấy đạo hàm một trung bình như thế hoàn toàn đơn giản. Đạo hàm của trung bình bằng trung bình của các đạo hàm, nên hạ gradient theo minibatch tính trực tiếp đại lượng này mà không cần thêm công cụ nào khác. Khó khăn chỉ nảy sinh khi chính các tham số điều khiển phân phối xác suất. Bộ tự mã hóa biến phân rút mã tiềm ẩn từ một phân phối có kỳ vọng và phương sai do bộ mã hóa sinh ra; tác nhân gradient chính sách (:numref:`sec_policygradient`) lấy mẫu hành động từ chính chính sách mà nó đang cố cải thiện. Trong cả hai trường hợp, hàm mục tiêu là kỳ vọng trên các mẫu có phân phối dịch chuyển theo tham số, thế nhưng một mẫu khi đã rút ra chỉ còn là một con số. Nó không lưu giữ ký ức nào về tham số đã sinh ra nó.

<!--en:0e647f2b-->
Hãy xét bài toán đơn giản nhất thuộc loại này. Giả sử $X\sim\mathcal N(\theta,1)$ là biến ngẫu nhiên chuẩn có kỳ vọng $\theta$ và phương sai đơn vị, đồng thời xét mất mát bình phương kỳ vọng

<!--en:70bed0aa-->
Biểu thức dạng đóng suy ra ngay bằng cách viết $X=\theta+Z$ với $Z$ tuân theo phân phối chuẩn tắc: $\mathbb{E}[(\theta+Z)^2]=\theta^2+2\theta\,\mathbb{E}[Z]+\mathbb{E}[Z^2]$, trong đó $\mathbb{E}[Z]=0$ do tính đối xứng và $\mathbb{E}[Z^2]=1$ (:numref:`subsec_mdl-integration-by-parts`). Tại $\theta=1.5$, đạo hàm chính xác là $\ell'(1.5)=3$. Tuy nhiên trong thực tế, mô hình có thể rút các mẫu của $X$ nhưng không thể tính $\ell(\theta)$ dưới dạng đóng. Vậy làm thế nào ta ước lượng được $\ell'(\theta)$ chỉ từ các mẫu?

<!--en:b1d3ee51-->
Giải tích đưa ra hai câu trả lời khác nhau tận gốc. Cả hai đều biểu diễn kỳ vọng dưới dạng tích phân (:numref:`sec_mdl-integral_calculus`) rồi đưa phép lấy đạo hàm vào bên trong dấu tích phân. Từ điểm đó hai hướng tách nhánh: bộ ước lượng *hàm điểm* (score-function estimator) lấy đạo hàm của hàm mật độ xác suất trong khi giữ nguyên các mẫu, còn bộ ước lượng *theo đường đi* (pathwise estimator) lấy đạo hàm của các mẫu trong khi giữ nguyên mật độ nhiễu. Không phương pháp nào vượt trội tuyệt đối trong mọi bối cảnh, và việc so sánh chúng (:numref:`subsec_mdl-stochastic-gradient-estimators`) là mục tiêu trọng tâm của mục này. Trước hết, chúng ta nhắc lại ngắn gọn cách viết kỳ vọng dưới dạng tích phân và xác lập điều kiện hợp lệ để đưa đạo hàm vào dưới dấu tích phân, bởi chính bước đó là nơi những sai sót tinh vi dễ lẻn vào.

<!--en:9338789b-->
## Kỳ vọng dưới dạng tích phân

<!--en:3b603a20-->
Trước khi lấy đạo hàm bất cứ đại lượng nào, hãy cố định ký hiệu cho hàm mật độ và kỳ vọng. Chương xác suất phát triển chi tiết cả hai khái niệm này (:numref:`sec_mdl-random_variables`); ở đây chúng ta phát biểu lại chúng bằng ngôn ngữ tích phân của mục trước. Một hàm **mật độ** xác suất trên miền $\mathcal X$ là một hàm không âm có tích phân toàn phần bằng $1$:

<!--en:373ce6f4-->
Xác suất để biến ngẫu nhiên $X$ có mật độ $p$ rơi vào đoạn $[a, b]$ bằng diện tích dưới đường cong $p$ trên đoạn đó, $P(a\le X\le b)=\int_a^b p(x)\,dx$ (:numref:`sec_mdl-random_variables`). Vì hàm mật độ đo xác suất trên mỗi đơn vị độ dài chứ không phải bản thân xác suất, giá trị của nó có thể lớn hơn $1$; chẳng hạn, mật độ đều trên $[0,\tfrac12]$ bằng $2$ ở mọi nơi trên miền giá của nó. Ví dụ xuyên suốt chính của chúng ta là **phân phối chuẩn tắc** $\mathcal N(0,1)$, có hàm mật độ $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ được chuẩn hóa nhờ tích phân Gauss ở :numref:`sec_mdl-integral_calculus`.

<!--en:d0ccdf79-->
**Kỳ vọng** tính trung bình có trọng số của $X$, hoặc của một hàm $g(X)$, bằng cách gán trọng số cho mỗi kết quả theo mật độ xác suất của nó:

<!--en:8826562a-->
Kỳ vọng $\mathbb{E}[g(X)]$ xác định tốt bất cứ khi nào tích phân hội tụ tuyệt đối, tức $\int_{\mathcal X}|g(x)|\,p(x)\,dx<\infty$. Các phân phối đuôi nặng có thể vi phạm điều kiện này; chẳng hạn, mật độ Cauchy trong bài tập :exref:`ex_mdl-integral-calculus-heavy-tails` không có kỳ vọng hữu hạn.

<!--en:8228c5e8-->
Trong học sâu, kỳ vọng hiếm khi có biểu thức dạng đóng và thường nằm trong không gian hàng nghìn chiều, nơi phép cầu phương số trên lưới điểm là điều không tưởng. Thay vào đó, ta rút các mẫu độc lập $x_1,\ldots,x_n$ từ $p$ và lập trung bình mẫu $\frac1n\sum_{i=1}^n g(x_i)$, gọi là ước lượng *Monte Carlo*. Nếu một mẫu đơn lẻ $g(X)$ có độ lệch chuẩn $\sigma$, thì trung bình Monte Carlo có sai số căn trung bình bình phương bằng $\sigma/\sqrt n$, bất kể số chiều (:numref:`subsec_mdl-monte-carlo`). Cả hai bộ ước lượng gradient trong mục này đều là trung bình Monte Carlo có dạng như vậy. Vì cả hai đều không chệch đối với cùng một gradient thực, chúng chỉ khác nhau ở độ phân tán của một mẫu đơn lẻ, khiến độ lệch chuẩn đơn mẫu $\sigma$ trở thành thước đo tự nhiên để so sánh chúng.

<!--en:e20f990a-->
## Vi phân dưới dấu tích phân

<!--en:1477f52a-->
### Phép hoán đổi

<!--en:b5602bf7-->
Hàm mất mát minh họa $\ell(\theta)=\mathbb{E}[X^2]$ của chúng ta là một tích phân biến thiên theo tham số $\theta$. Tổng quát hơn, tham số có thể tác động lên tích phân ở hai vị trí: qua các cận tích phân, phần được định lý cơ bản của giải tích (:numref:`sec_mdl-integral_calculus`) xử lý, hoặc qua chính hàm dưới dấu tích phân.

<!--en:56d252b2-->
Khi các cận tích phân cố định và chỉ có hàm dưới dấu tích phân phụ thuộc vào $\theta$, ta lấy đạo hàm bằng cách đưa toán tử đạo hàm vào bên trong dấu tích phân:

<!--en:fdc5a885-->
Về mặt hình học, tốc độ biến thiên của tổng diện tích bằng tích phân của tốc độ biến thiên từng điểm của chiều cao. Ta sẽ gọi phép đổi chỗ giữa đạo hàm và tích phân này là *phép hoán đổi*; cả hai bộ ước lượng gradient đều dựa trên nó. Thoạt nhìn đồng nhất thức này có vẻ vô hại, bởi đạo hàm là giới hạn của các thương sai phân, tích phân là giới hạn của các tổng, còn tổng hữu hạn và hiệu hữu hạn thì luôn giao hoán. Thế nhưng việc đổi chỗ hai phép lấy giới hạn không bao giờ là hiển nhiên mà đòi hỏi các điều kiện chính quy. Trên một đoạn bị chặn của $x$, tính liên tục của $\partial_\theta f$ theo cả hai biến là đủ. Trên miền không bị chặn, ta cần thêm một hàm khả tích theo $x$ chặn trên $|\partial_\theta f(x,\theta')|$ với mọi $\theta'$ đủ gần $\theta$ (hệ quả trực tiếp của định lý hội tụ bị chặn, trích dẫn không chứng minh từ :cite:`Folland.1999`). Đối với ví dụ xuyên suốt $f(x,\theta)=x^2p_\theta(x)$ đi cùng mật độ chuẩn, hàm chặn trên khả tích như vậy luôn tồn tại vì đuôi Gauss suy giảm nhanh hơn tốc độ tăng của bất kỳ đa thức nào.

<!--en:a40c20bc-->
### Quy tắc Leibniz

<!--en:e93e67ef-->
Khi các cận tích phân cũng dịch chuyển theo $\theta$, phép hoán đổi thuần túy là chưa đầy đủ và cho kết quả sai. Quy tắc Leibniz bổ sung các số hạng biên còn thiếu: biến thiên bên trong miền và phần quét của hai biên đơn giản cộng lại với nhau (:numref:`fig_mdl-leibniz-boundary`).

<!--en:fe9a187b-->
**Mệnh đề (Quy tắc Leibniz).** *Giả sử $f$ và $\partial_\theta f$ liên tục trên một miền chứa $\{(x,\theta):x\in[a(\theta),b(\theta)]\}$ với $\theta$ thuộc một khoảng mở, đồng thời $a$ và $b$ khả vi. Khi đó*

<!--en:169bec48-->
**Chứng minh.** Đặt $H(\alpha,\beta,\theta)=\int_\alpha^\beta f(x,\theta)\,dx$. Theo định lý cơ bản của giải tích, $\partial_\beta H=f(\beta,\theta)$ và $\partial_\alpha H=-f(\alpha,\theta)$, trong khi phép hoán đổi trên đoạn bị chặn $[\alpha,\beta]$ cho $\partial_\theta H=\int_\alpha^\beta\partial_\theta f\,dx$. Vì cả ba đạo hàm riêng đều liên tục, quy tắc dây chuyền nhiều biến (:numref:`sec_mdl-chain-rule-graphs`) áp dụng được cho hàm hợp $\theta\mapsto H(a(\theta),b(\theta),\theta)$ và kết hợp ba số hạng với các trọng số tương ứng $a'(\theta)$, $b'(\theta)$ và $1$. $\blacksquare$

<!--en:c19a50dc-->
![Quy tắc Leibniz cho $f(x,\theta)=x/\theta$ trên $[0,\theta]$, ví dụ phân phối đều. Khi $\theta$ tăng thêm $d\theta$, đường cong dưới dấu tích phân dịch sang $f(\cdot,\theta+d\theta)$ (nét đứt; ở đây đường cong hạ xuống nên vùng gạch chéo biểu thị diện tích mất đi), trong khi biên phải dịch ra ngoài và quét thêm một dải có chiều cao $f(b,\theta)$ và bề rộng $b'\,d\theta$.](../img/mdl-cal-leibniz-boundary.svg)

<!--en:247352ce-->
Bỏ qua số hạng biên không phải là sai lệch nhỏ; nó có thể làm đảo dấu đạo hàm. Giả sử $X$ có phân phối đều trên $[0,\theta]$, với mật độ $1/\theta$ trên đoạn đó. Kỳ vọng của nó là $\mathbb{E}[X]=\int_0^\theta\frac x\theta\,dx=\frac\theta2$, có đạo hàm bằng $+\tfrac12$. Nếu chỉ lấy đạo hàm hàm dưới dấu tích phân thì ta thu được $\int_0^\theta-\frac{x}{\theta^2}\,dx=-\tfrac12$, mang dấu sai. Cộng thêm đóng góp của biên trên $f(\theta,\theta)\,b'(\theta)=\frac\theta\theta\cdot1=1$ sẽ khôi phục đúng đạo hàm thực, $-\tfrac12+1=+\tfrac12$. Bất cứ khi nào miền giá của phân phối phụ thuộc vào tham số, một mình phép hoán đổi thuần túy đều không hợp lệ (bài tập :exref:`ex_mdl-integral-calculus-moving-support` giải chi tiết trường hợp $\mathbb{E}[X^2]$).

<!--en:32f61b8d-->
### Hàm log-tích phân-mũ

<!--en:0c269f13-->
Phép hoán đổi cũng tạo ra phiên bản liên tục tương ứng với hàm log-sum-exp. Áp dụng quy tắc dây chuyền và :eqref:`eq_mdl-diff-under-integral` cho $\log\int e^{\theta x}p(x)\,dx$ thu được

<!--en:e600e67b-->
Vế phải chính là kỳ vọng của $x$ dưới mật độ *nghiêng mũ* tỷ lệ với $e^{\theta x}p(x)$. Với mật độ chuẩn tắc, phép thêm bớt bình phương đủ $\theta z-\tfrac12z^2=\tfrac12\theta^2-\tfrac12(z-\theta)^2$ cho thấy mật độ nghiêng này là $\mathcal N(\theta,1)$ và $\log\mathbb{E}[e^{\theta Z}]=\theta^2/2$, có đạo hàm $\theta$ quả thực trùng với kỳ vọng của phân phối nghiêng. Hệt như gradient của log-sum-exp là vector softmax, gradient của log-tích phân-mũ là một kỳ vọng. Chúng ta sẽ gặp lại đồng nhất thức này dưới dạng đạo hàm $A'(\eta)$ của hàm log-phân hoạch trong :numref:`sec_mdl-exponential-family`.

<!--en:1b3e03ee-->
## Gradient hàm điểm và gradient theo đường đi

<!--en:94ff0dca-->
Áp dụng phép hoán đổi cho kỳ vọng mất mát dẫn đến tích phân $\int g(x)\,\partial_\theta p_\theta(x)\,dx$. Đáng tiếc là ta không thể ước lượng trực tiếp tích phân này bằng lấy mẫu Monte Carlo: $\partial_\theta p_\theta$ không phải hàm mật độ xác suất (nó nhận cả giá trị dương lẫn giá trị âm và có tích phân bằng không), nên ta không thể rút mẫu từ nó. Hai đồng nhất thức đơn giản dưới đây viết lại tích phân này trở về dạng kỳ vọng mà các mẫu có thể ước lượng được.

<!--en:19b0f589-->
### Bộ ước lượng hàm điểm

<!--en:1dc30004-->
Giả sử $p_{\boldsymbol\theta}$ là hàm mật độ tham số hóa theo $\boldsymbol\theta$. Áp dụng quy tắc dây chuyền cho $\log p_{\boldsymbol\theta}(x)$ cho ta **đồng nhất thức đạo hàm logarit**:

<!--en:56acc4b3-->
Diễn đạt bằng lời, gradient của hàm mật độ bằng chính hàm mật độ nhân với gradient của logarit của nó, một vector được gọi là **hàm điểm** (score) $\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}$. Bất cứ khi nào phép hoán đổi hợp lệ và miền giá của $p_{\boldsymbol\theta}$ không dịch chuyển theo $\boldsymbol\theta$, hàm điểm đều có kỳ vọng bằng không: $\mathbb{E}[\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\int\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}\int p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}1=\mathbf 0$. Mật độ đều trên $[0,\theta]$ cho thấy vì sao miền giá cố định là điều kiện cốt yếu: hàm điểm của nó bằng $\partial_\theta\log(1/\theta)=-1/\theta$, có kỳ vọng là $-1/\theta\ne0$, bởi khi lấy đạo hàm của $\int_0^\theta p_\theta(x)\,dx=1$ còn xuất hiện thêm số hạng biên $p_\theta(\theta)=1/\theta$. Tính chất kỳ vọng bằng không của hàm điểm cũng là điểm xuất phát của thông tin Fisher (:numref:`sec_mdl-maximum_likelihood`).

<!--en:07bc2d7f-->
Nhân :eqref:`eq_mdl-log-derivative` với một hàm $g(x)$ không phụ thuộc vào $\boldsymbol\theta$ rồi lấy tích phân sẽ cho **đồng nhất thức hàm điểm**:

<!--en:4a3fd967-->
Đồng nhất thức này biến gradient của kỳ vọng mất mát trở lại thành một kỳ vọng dưới phân phối $p_{\boldsymbol\theta}$: mất mát $g(x)$ của mỗi mẫu được nhân trọng số theo mức độ mà $\boldsymbol\theta$ làm tăng log-xác suất của mẫu đó. Để ước lượng bằng Monte Carlo, ta rút các mẫu $x_i\sim p_{\boldsymbol\theta}$ rồi lấy trung bình các giá trị $g(x_i)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x_i)$. Trong học tăng cường, đây chính là bộ ước lượng REINFORCE của các phương pháp gradient chính sách (:numref:`sec_policygradient`) :cite:`Williams.1992`. (Nếu $g$ cũng phụ thuộc trực tiếp vào $\boldsymbol\theta$, quy tắc đạo hàm tích chỉ đơn giản cộng thêm số hạng $\mathbb{E}[\nabla_{\boldsymbol\theta}g(X,\boldsymbol\theta)]$.)

<!--en:20003492-->
Vì hàm điểm có kỳ vọng bằng không, ta có thể trừ đi bất kỳ **đường cơ sở** hằng số $b$ nào (độc lập với $x$) khỏi $g(X)$ mà không gây chệch cho bộ ước lượng (:numref:`sec_baselines`): $\mathbb{E}[(g(X)-b)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\mathbb{E}[g(X)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]$. Chọn $b$ khéo léo có thể giảm đáng kể phương sai của ước lượng.

<!--en:973453ba-->
### Bộ ước lượng theo đường đi

<!--en:bccdef04-->
Đồng nhất thức thứ hai khôi phục ký ức của mẫu về $\boldsymbol\theta$. Trong nhiều trường hợp, một mẫu từ $p_{\boldsymbol\theta}$ có thể được sinh ra bằng cách áp dụng phép biến đổi tất định $x=T_{\boldsymbol\theta}(\mathbf z)$ lên biến nhiễu phụ trợ $\mathbf z\sim q$ có phân phối không phụ thuộc vào $\boldsymbol\theta$. Chẳng hạn, biến ngẫu nhiên chuẩn $\mathcal N(\mu,\sigma^2)$ đơn giản là $\mu+\sigma z$ với $z\sim\mathcal N(0,1)$. Viết lại kỳ vọng thành tích phân theo $\mathbf z$ sẽ loại bỏ hoàn toàn $\boldsymbol\theta$ khỏi hàm mật độ, nên phép hoán đổi cho ta **đồng nhất thức theo đường đi**:

<!--en:aeefe2e5-->
Thay vì lấy đạo hàm hàm mật độ, bộ ước lượng này lấy đạo hàm xuyên thẳng qua mẫu: vi phân tự động lần theo đường đi từ $\boldsymbol\theta$ qua $T_{\boldsymbol\theta}$ vào tới $g$. Được biết đến dưới tên gọi *thủ thuật tái tham số hóa* (reparameterization trick), đây chính là cách bộ tự mã hóa biến phân lan truyền ngược qua các biến tiềm ẩn Gauss :cite:`Kingma.Welling.2014,rezende2014stochastic`. Bản thân bộ ước lượng này ra đời sớm hơn nhiều: tài liệu mô phỏng từ lâu đã sử dụng nó dưới tên gọi đạo hàm theo đường đi và đạo hàm nhiễu loạn vô cùng bé :cite:`Mohamed.Rosca.Figurnov.ea.2020`. Để áp dụng hợp lệ, $T_{\boldsymbol\theta}$ phải khả vi theo $\boldsymbol\theta$, $g$ phải khả vi dọc theo đường đi (hàm $g$ liên tục Lipschitz là đủ khi $X$ có mật độ liên tục), đồng thời tồn tại cận chặn trên khả tích cho phép hoán đổi. Hãy lưu ý rằng không bao giờ xuất hiện số hạng biên, ngay cả khi miền giá của $X$ dịch chuyển theo $\boldsymbol\theta$, bởi tích phân được lấy theo $\mathbf z$ có mật độ $q$ giữ cố định.

<!--en:a7c17d2f-->
Yêu cầu khả vi đối với $g$ không phải là chi tiết kỹ thuật có thể bỏ qua. Hãy xét hàm bậc thang $g(x)=\mathbf{1}(x>0)$, nhận giá trị $1$ khi $x$ dương và $0$ trong trường hợp ngược lại, với $X=\theta+z$. Kỳ vọng thực $\mathbb{E}[g(X)]=P(z>-\theta)$ có đạo hàm là $\varphi(\theta)=e^{-\theta^2/2}/\sqrt{2\pi}$, xấp xỉ $0.13$ tại $\theta=1.5$. Thế nhưng mẫu theo đường đi $\partial_\theta\mathbf{1}(\theta+z>0)$ lại bằng $0$ với mọi $z$ ngoại trừ duy nhất điểm $z=-\theta$ (biến cố có xác suất bằng không), nên bộ ước lượng theo đường đi trả về $0$ với xác suất bằng $1$. Ngược lại, mẫu hàm điểm $\mathbf{1}(x>0)\,z$ có kỳ vọng $\int_{-\theta}^\infty z\,\varphi(z)\,dz=\bigl[-\varphi(z)\bigr]_{-\theta}^\infty=\varphi(\theta)$, thu lại đúng đạo hàm chính xác. Vì bộ ước lượng hàm điểm không bao giờ lấy đạo hàm xuyên qua $g$ hay bước lấy mẫu, nó áp dụng tốt như nhau cho hàm mất mát gián đoạn và cho các phân phối rời rạc như lựa chọn Bernoulli hay phân phối hạng mục, nơi không tồn tại đường đi khả vi nào nối từ $\boldsymbol\theta$ tới mẫu.

<!--en:083e36f9-->
### So sánh hai bộ ước lượng

<!--en:1ad6927b-->
Đến đây ta đã có hai bộ ước lượng không chệch cho cùng một đạo hàm, và ví dụ xuyên suốt $\ell(\theta)=\mathbb{E}[X^2]$ với $X=\theta+z$ đủ đơn giản để tính tay phương sai của cả hai. Với bộ ước lượng theo đường đi, một mẫu đơn lẻ đóng góp $\partial_\theta(\theta+z)^2 = 2X$, có phương sai là $\textrm{Var}(2X)=4$. Với bộ ước lượng hàm điểm, hàm điểm của họ phân phối chuẩn tịnh tiến là $\partial_\theta\log p_\theta(X)=X-\theta=z$, nên mỗi mẫu đóng góp $X^2z$, hoặc $(X^2-b)z$ khi dùng đường cơ sở $b$. Để tìm phương sai của $X^2z$, ta dùng các mômen chuẩn tắc $\mathbb{E}[z^2]=1$, $\mathbb{E}[z^4]=3$ và $\mathbb{E}[z^6]=15$, tất cả đều suy ra từ đồng nhất thức Stein $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$ (:numref:`subsec_mdl-integration-by-parts`). Do tính đối xứng, mọi lũy thừa bậc lẻ của $z$ đều triệt tiêu trong mômen bậc hai:

<!--en:e07e4c80-->
Trừ đi bình phương kỳ vọng $(2\theta)^2$ còn lại phương sai $\theta^4+14\theta^2+15$. Đường cơ sở hằng cực tiểu hóa phương sai hóa ra bằng $b^\star=\theta^2+3$, giúp hạ phương sai xuống còn $8\theta^2+6$ (bài tập :exref:`ex_mdl-integral-calculus-quartic-estimators`). Tại $\theta=1.5$, ba độ lệch chuẩn đơn mẫu lần lượt bằng $2$ với bộ ước lượng theo đường đi, $7.18$ với bộ ước lượng hàm điểm thuần túy và $4.90$ với bộ ước lượng hàm điểm kèm đường cơ sở tối ưu. Dù đường cơ sở cải thiện rõ rệt, nó vẫn không thể san lấp khoảng cách cho hàm mất mát này vì $8\theta^2+6>4$ với mọi $\theta$.

<!--en:ebeef0a1-->
Hãy kiểm tra cả ba dự đoán dạng đóng trong một mô phỏng Monte Carlo duy nhất. Vì đạo hàm theo đường đi đơn giản là $2x_i$, ở đây ta thậm chí không cần tới vi phân tự động. Nếu phép biến đổi đại số của chúng ta đúng, ba độ lệch chuẩn mẫu phải rơi gần $2$, $7.18$ và $4.90$, còn mỗi trung bình mẫu phải nằm trong phạm vi vài sai số chuẩn $\mathrm{sd}/\sqrt n$ quanh đạo hàm thực là $3$.

<!--en:e2d6216f-->
Trong các lượt chạy điển hình, cả ba trung bình mẫu đều nằm trong khoảng đôi ba sai số chuẩn quanh giá trị $3$, còn độ lệch chuẩn thực nghiệm khớp với dự đoán dạng đóng trong phạm vi vài phần trăm. Với cùng ngân sách mẫu cố định, ước lượng theo đường đi chính xác hơn khoảng $3.6$ lần so với ước lượng hàm điểm thuần túy; nói cách khác, bộ ước lượng hàm điểm thuần túy cần xấp xỉ mười ba lần số mẫu để đạt cùng độ chính xác.

<!--en:725435cb-->
Tuy nhiên, sẽ là sai lầm nếu kết luận rằng bộ ước lượng theo đường đi lúc nào cũng có phương sai thấp hơn. Hãy xét hàm mất mát dao động $g(x)=\sin(\omega x)$, có đạo hàm thực của kỳ vọng bằng $\omega\cos(\omega\theta)e^{-\omega^2/2}$. Mẫu theo đường đi $\omega\cos(\omega X)$ tỷ lệ với tần số $\omega$ và có độ lệch chuẩn xấp xỉ $\omega/\sqrt2$, trong khi mẫu hàm điểm $\sin(\omega X)\,z$ có độ lệch chuẩn tối đa bằng $\sqrt{\mathbb{E}[z^2]}=1$ vì $|\sin|\le1$. Bất cứ khi nào hàm dưới dấu tích phân dao động nhanh, đạo hàm của nó có thể rất lớn ngay cả khi giá trị hàm vẫn bị chặn. Hãy so sánh hai bộ ước lượng tại $\omega=1$ và $\omega=3$, tái sử dụng các mẫu đã rút.

<!--en:c418b70d-->
Ngay từ $\omega=1$, bộ ước lượng hàm điểm đã có độ phân tán nhỏ hơn (khoảng $0.5$ so với $0.7$), và tại $\omega=3$ nó thắng gấp ba lần (khoảng $0.7$ so với $2.1$). Cả hai trung bình mẫu đều khớp với đạo hàm chính xác trong phạm vi vài sai số chuẩn.

<!--en:c9dee437-->
Không bộ ước lượng nào chiếm ưu thế tuyệt đối trong mọi bài toán. Bộ ước lượng theo đường đi lấy đạo hàm của $g$, nên phương sai của nó tăng lên bất cứ khi nào $g'$ lớn; bộ ước lượng hàm điểm nhân $g$ với hàm điểm, nên phương sai của nó tăng lên bất cứ khi nào bản thân $g$ lớn. Trong cả hai trường hợp, độ lệch chuẩn đơn mẫu $\sigma$ quyết định số lượng mẫu cần thiết cho một mức độ chính xác cho trước. Vì $\sigma$ còn phụ thuộc vào phân phối mà từ đó ta rút mẫu, việc chọn một phân phối đề xuất giúp làm nhỏ $\sigma$ dẫn thẳng tới kỹ thuật lấy mẫu trọng số, chủ đề chúng ta sẽ bàn trong :numref:`sec_mdl-bayesian-computation`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:d111d520-->
Khi tham số của mô hình chi phối phân phối của các mẫu, gradient của kỳ vọng mất mát phải được viết lại thành một kỳ vọng trước khi lấy mẫu Monte Carlo có thể ước lượng nó. Cả hai cách thực hiện đều đưa phép lấy đạo hàm vào bên trong dấu tích phân, một bước đòi hỏi cận chặn trên khả tích và, bất cứ khi nào các cận tích phân dịch chuyển theo tham số, phải cộng thêm các số hạng biên của quy tắc Leibniz. Đồng nhất thức hàm điểm lấy đạo hàm của log-mật độ; nó hoạt động cho hàm mất mát $g$ tùy ý và biến ngẫu nhiên rời rạc, dù mỗi mẫu tỷ lệ với độ lớn của $g$ nên có thể nhiều nhiễu nếu thiếu đường cơ sở tốt. Đồng nhất thức theo đường đi lấy đạo hàm xuyên qua mẫu đã tái tham số hóa; nó đòi hỏi $g$ khả vi và thường, dù không phải luôn luôn, đạt phương sai thấp hơn nhiều. Vì cả hai bộ ước lượng đều có sai số căn trung bình bình phương bằng $\sigma/\sqrt n$ (:numref:`subsec_mdl-monte-carlo`), độ lệch chuẩn đơn mẫu $\sigma$ là yếu tố quyết định phương pháp nào đáng chọn hơn cho từng bài toán cụ thể.

<!--en:2294243a-->
## Bài tập

<!--en:dff04ff2-->
1. **Miền giá dịch chuyển.** Giả sử $X$ có phân phối đều trên $[0,\theta]$ với $\theta>0$, sao cho $\ell(\theta)=\mathbb{E}[X^2]=\int_0^\theta \tfrac{x^2}{\theta}\,dx=\tfrac{\theta^2}{3}$ và $\ell'(\theta)=\tfrac{2\theta}{3}$.
    1. Hãy lấy đạo hàm của $\ell$ bằng quy tắc Leibniz :eqref:`eq_mdl-leibniz`. Phép hoán đổi thuần túy :eqref:`eq_mdl-diff-under-integral` sinh ra phần nào của kết quả và bỏ sót phần nào?
    1. Trên miền giá, $\log p_\theta(x)=-\log\theta$. Hãy tính kỳ vọng của bộ ước lượng hàm điểm $X^2\,\partial_\theta\log p_\theta(X)$ trong :eqref:`eq_mdl-score-function-gradient`. Tiếp theo, giả sử $g$ liên tục trên $[0,\infty)$. Hãy chứng minh rằng kỳ vọng của $g(X)\,\partial_\theta\log p_\theta(X)$ đúng bằng phép hoán đổi thuần túy :eqref:`eq_mdl-diff-under-integral` áp dụng cho $\mathbb{E}[g(X)]=\int_0^\theta g(x)\,p_\theta(x)\,dx$. Độ chệch của nó khi dùng làm ước lượng cho $\frac{d}{d\theta}\mathbb{E}[g(X)]$ bằng bao nhiêu tính theo $g(\theta)$ và $\theta$?
    1. Hãy viết $X=\theta U$ với $U$ phân phối đều trên $[0,1]$ và tính kỳ vọng của bộ ước lượng theo đường đi trong :eqref:`eq_mdl-pathwise-gradient`. Vì sao nó không cần số hạng biên dù miền giá của $X$ dịch chuyển theo $\theta$?
   :exlabel:`ex_mdl-integral-calculus-moving-support`

<!--en:65cfcb7c-->
1. [code] **Phương sai bộ ước lượng cho hàm bậc bốn.** ● Giả sử $X\sim\mathcal N(\theta,1)$, viết $X=\theta+z$ và đặt $s(X)=\partial_\theta\log p_\theta(X)=z$ là hàm điểm.
    1. Chọn $g(X)=X^4$, sao cho $\frac{d}{d\theta}\mathbb{E}[X^4]=4\theta^3+12\theta$. Hãy suy ra bộ ước lượng đơn mẫu theo đường đi từ :eqref:`eq_mdl-pathwise-gradient` và bộ ước lượng đơn mẫu hàm điểm từ :eqref:`eq_mdl-score-function-gradient`. Hãy dùng đồng nhất thức ở bài tập :exref:`ex_mdl-integral-calculus-gaussian-normalizers` (b) để chứng minh cả hai đều có kỳ vọng bằng $4\theta^3+12\theta$.
    1. Với đường cơ sở hằng số $b$, hãy chứng minh phương sai của $(g(X)-b)\,s(X)$ đạt cực tiểu tại $b^\star=\mathbb{E}[g(X)s(X)^2]/\mathbb{E}[s(X)^2]$. Với $g(X)=X^2$, hãy chứng minh $b^\star=\theta^2+3$, rồi dùng $\mathbb{E}[z^2]=1$, $\mathbb{E}[z^4]=3$ và $\mathbb{E}[z^6]=15$ để suy ra ba phương sai $4$, $\theta^4+14\theta^2+15$ và $8\theta^2+6$ đã nêu trong bài.
    1. Hãy tính $b^\star$ cho $g(X)=X^4$. Với $10^6$ mẫu tại $\theta\in\{0,1,2\}$, hãy ước lượng độ lệch chuẩn của bộ ước lượng theo đường đi, bộ ước lượng hàm điểm và bộ ước lượng hàm điểm kèm đường cơ sở. Tại giá trị $\theta$ nào thì mức cải thiện nhờ đường cơ sở lớn nhất, và liệu nó có bao giờ san lấp được khoảng cách tới bộ ước lượng theo đường đi không? Hãy giải thích thứ tự lớn nhỏ từ độ lớn của $g'$ và của $g$.
    1. Chọn $g(x)=\mathbf{1}(x>0)$ tại $\theta=1.5$. Nội dung bài học đã chỉ ra rằng bộ ước lượng theo đường đi bằng $0$ trên hầu hết các mẫu, trong khi bộ ước lượng hàm điểm $\mathbf{1}(x>0)\,z$ có đúng kỳ vọng $\varphi(\theta)=0.1295$. Hãy kiểm chứng cả hai khẳng định bằng mô phỏng.
   :exlabel:`ex_mdl-integral-calculus-quartic-estimators`

<!--en:912fec6b-->
1. [extended] **Gradient qua phép tung đồng xu.** ●● Khi $x$ là một lựa chọn rời rạc, không có đường đi khả vi nào nối từ $\theta$ tới mẫu, nên bộ ước lượng theo đường đi không tồn tại. Các phép nới lỏng liên tục như Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` tạo ra một biến thay thế khả vi, còn bộ ước lượng truyền thẳng :cite:`Bengio.Leonard.Courville.2013` dùng mẫu cứng ở lượt lan truyền xuôi và biến thay thế ở lượt lan truyền ngược; cả hai đều chệch đối với hàm mục tiêu ban đầu. Bài tập này đo độ chệch đó. :citet:`Tucker.Mnih.Maddison.ea.2017` minh họa hiện tượng này trên một bài toán nhỏ. Biến Bernoulli đơn lẻ $b\in\{0,1\}$ có $P(b=1)=\sigma(\theta)$ với logit $\theta$, và hàm mục tiêu là $\ell(\theta)=\mathbb{E}[(b-t)^2]$ với đích $t=0.45$. Giả sử $U$ phân phối đều trên $(0,1)$, đặt $\zeta=\log U-\log(1-U)$, và với nhiệt độ $\tau>0$, đặt $z=\sigma\bigl((\theta+\zeta)/\tau\bigr)$, tức trường hợp hai lớp của phép nới lỏng Gumbel-softmax.
    1. Hãy tính $\ell(\theta)$ và $\ell'(\theta)$ dưới dạng đóng. Xác suất $\sigma(\theta)$ nào cực tiểu hóa $\ell$, và có tồn tại giá trị $\theta$ hữu hạn nào đạt được cực tiểu đó không?
    1. Hãy chứng minh $b=\mathbf{1}(z>\tfrac12)$ thỏa mãn $P(b=1)=\sigma(\theta)$ với mọi $\tau$.
    1. Hãy lập trình ba bộ ước lượng đơn mẫu cho $\ell'(\theta)$: REINFORCE :eqref:`eq_mdl-score-function-gradient` với đường cơ sở $\ell(\theta)$; bộ ước lượng nới lỏng $\frac{d}{d\theta}(z-t)^2$; và bộ ước lượng truyền thẳng $2(b-t)\frac{dz}{d\theta}$, sử dụng mẫu cứng trong hàm mất mát và mẫu nới lỏng trong đạo hàm. Hãy lập bảng kỳ vọng và độ lệch chuẩn của từng bộ ước lượng đối chiếu với $\ell'(\theta)$ tại $\theta\in\{-2,0,2\}$ và $\tau\in\{1,0.5,0.1\}$. Độ chệch của mỗi bộ ước lượng phụ thuộc vào $\theta$ và $\tau$ như thế nào?
    1. Hãy chạy hạ gradient ngẫu nhiên trên $\theta$ xuất phát từ $\theta=0$ với cỡ bước $1$ trong $5000$ bước cho REINFORCE cũng như cho hai bộ ước lượng nới lỏng và truyền thẳng ở từng giá trị $\tau$, trong đó thay đường cơ sở của REINFORCE bằng trung bình trượt mũ của các mất mát trước đó. Hãy vẽ đồ thị $\ell(\theta)$ dọc theo từng lượt chạy. Hãy tính hàm mục tiêu nới lỏng $R_\tau(\theta)=\mathbb{E}[(z-t)^2]$ bằng cầu phương số theo $U$, rồi so sánh điểm cực tiểu của nó với giá trị $\theta$ mà các lượt chạy nới lỏng hội tụ về. Giảm $\tau$ sẽ đánh đổi giữa độ chệch và phương sai của bộ ước lượng nới lỏng ra sao?
   :exlabel:`ex_mdl-integral-calculus-coin-flip`

<!--en:bc62d015-->
[Thảo luận](https://d2l.discourse.group/t/36878)

<!--en:bc41bda6-->
Kỳ vọng và gradient của kỳ vọng<br>**vi phân dưới dấu tích phân · quy tắc Leibniz · hàm điểm (REINFORCE) · tái tham số hóa theo đường đi · đánh đổi phương sai**

<!--en:7bf6c776-->
::: {.slide title="Khi tham số chi phối phân phối lấy mẫu"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:ddd904f1-->
- **Nơi xuất hiện phép lấy mẫu có tham số:** VAE lấy mẫu mã tiềm ẩn $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}_{\boldsymbol{\theta}}, \operatorname{diag}(\boldsymbol{\sigma}_{\boldsymbol{\theta}}^2))$ và chính sách học tăng cường lấy mẫu hành động $a \sim \pi_{\boldsymbol{\theta}}(a \mid s)$.

<!--en:d5c84a15-->
- **Trở ngại đứt đồ thị tính toán:** Một mẫu thô $x_i \sim p_{\boldsymbol{\theta}}$ chỉ là một con số không có đồ thị tính toán nào nối nó với $\boldsymbol{\theta}$.

<!--en:c2bd7d0a-->
- **Bài toán chuẩn xuyên suốt:** Với $X \sim \mathcal{N}(\theta, 1)$ và $\ell(\theta) = \mathbb{E}[X^2] = \theta^2 + 1$, độ dốc thực tại $\theta = 1.5$ là $\ell'(1.5) = 2\theta = 3$.

<!--en:9d932056-->
::: {.slide title="Kỳ vọng dưới dạng tích phân và sai số Monte Carlo"}

<!--en:c645f0a9-->
[Nền tảng]{.kicker}

<!--en:57ff7198-->
- **Kỳ vọng viết thành tích phân:** $\mathbb{E}_{X \sim p}[g(X)] = \int_{\mathcal{X}} g(x)p(x)\,dx$, xấp xỉ bằng $\hat{\mu}_n = \frac{1}{n}\sum_{i=1}^n g(x_i)$.

<!--en:e33e26cd-->
- **Sai số RMSE không phụ thuộc số chiều ($\sigma/\sqrt{n}$):** Sai số căn trung bình bình phương giảm theo tỷ lệ $\sigma/\sqrt{n}$ bất kể số chiều $d$.

<!--en:b0ca989b-->
- **Thước đo so sánh:** Hiệu quả mẫu của mọi bộ ước lượng gradient không chệch đều do độ lệch chuẩn đơn mẫu $\sigma$ quyết định.

<!--en:7ecd8cca-->
::: {.slide title="Vi phân dưới dấu tích phân: phép hoán đổi"}

<!--en:cd018cc7-->
[Đổi chỗ giới hạn]{.kicker}

<!--en:cf13888c-->
- **Phép hoán đổi phần trong:** Trên miền giá cố định $\mathcal{X}$, ta có $\frac{d}{d\theta}\int_{\mathcal{X}} f(x, \theta)\,dx = \int_{\mathcal{X}} \frac{\partial f}{\partial\theta}(x, \theta)\,dx$.

<!--en:2a64fffd-->
- **Điều kiện chính quy:** Tính liên tục đồng thời của $\partial_\theta f$ trên đoạn bị chặn $[a, b]$, cộng thêm cận chặn trên khả tích $|\partial_\theta f(x, \theta')| \le M(x)$ trên miền không bị chặn $\mathbb{R}$ (được đuôi phân phối Gauss thỏa mãn).

<!--en:a816b28d-->
::: {.slide title="Hàm log-tích phân-mũ và phép nghiêng họ mũ"}

<!--en:995312ec-->
[Softmax liên tục]{.kicker}

<!--en:30a12eb6-->
- **Đạo hàm hàm log-phân hoạch:** Lấy đạo hàm $\log\int e^{\theta x}p(x)\,dx$ nhờ phép hoán đổi cho kỳ vọng nghiêng $\mathbb{E}_{X \sim \tilde{p}_\theta}[X]$ dưới phân phối $\tilde{p}_\theta(x) \propto e^{\theta x}p(x)$.

<!--en:e84b7451-->
- **Kiểm tra với phân phối chuẩn tắc:** Với $Z \sim \mathcal{N}(0, 1)$, hàm $\log\mathbb{E}[e^{\theta Z}] = \tfrac{1}{2}\theta^2$ có đạo hàm là $\theta$, khớp với kỳ vọng của $\tilde{p}_\theta = \mathcal{N}(\theta, 1)$.

<!--en:d1c13cdb-->
::: {.slide title="Quy tắc Leibniz: cận tích phân dịch chuyển"}

<!--en:9f17d24d-->
[Miền giá dịch chuyển]{.kicker}

<!--en:8e640428-->
- **Biến thiên phần trong cộng biên quét:** Khi $a(\theta)$ và $b(\theta)$ dịch chuyển theo $\theta$, tổng diện tích thay đổi vừa do đường cong dưới dấu tích phân dịch theo phương thẳng đứng ($\int_a^b \partial_\theta f\,dx$) vừa do hai đầu mút quét theo phương ngang ($f(b,\theta)b' - f(a,\theta)a'$).

<!--en:1ebebf63-->
- **Chứng minh qua quy tắc dây chuyền nhiều biến (§{sec_mdl-chain-rule-graphs}):** Đặt $H(\alpha, \beta, \theta) = \int_\alpha^\beta f(x, \theta)\,dx$. Theo định lý cơ bản của giải tích, $\partial_\beta H = f(\beta, \theta)$ và $\partial_\alpha H = -f(\alpha, \theta)$, còn phép hoán đổi trên đoạn bị chặn cho $\partial_\theta H = \int_\alpha^\beta \partial_\theta f\,dx$. Tính $\frac{d}{d\theta}H(a(\theta), b(\theta), \theta)$ sẽ cộng cả ba tích đường đi.

<!--en:dc8fa72c-->
::: {.slide title="Vì sao bỏ qua số hạng biên làm đảo dấu đạo hàm"}

<!--en:66bdb56c-->
[Bẫy miền giá dịch chuyển]{.kicker}

<!--en:d003adf3-->
- **Kỳ vọng của Uniform$(0, \theta)$:** $\mathbb{E}[X] = \int_0^\theta \frac{x}{\theta}\,dx = \frac{\theta}{2}$ có đạo hàm thực bằng $+\frac{1}{2}$.

<!--en:be336091-->
- **Hoán đổi ngây thơ cho dấu sai:** Chỉ lấy đạo hàm bên trong dấu tích phân cho $\int_0^\theta -\frac{x}{\theta^2}\,dx = -\frac{1}{2}$.

<!--en:31bec4da-->
- **Số hạng biên Leibniz:** Cộng thêm phần quét của biên trên $f(\theta, \theta)b'(\theta) = 1 \cdot 1 = +1$ khôi phục đúng $-\frac{1}{2} + 1 = +\frac{1}{2}$.

<!--en:fd48abe7-->
::: {.slide title="Vì sao không thể lấy mẫu trực tiếp từ đạo hàm hàm mật độ"}

<!--en:c0dd27ee-->
[Trở ngại Monte Carlo]{.kicker}

<!--en:ba7c2eb4-->
- **$\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)$ không phải hàm mật độ:** Trong tích phân $\int g(x)\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)\,dx$, đại lượng $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}$ nhận cả giá trị âm và có tích phân bằng $\mathbf{0}$.

<!--en:053f5925-->
- **Hai lối thoát đưa trở lại dạng kỳ vọng:**
  1. *Hàm điểm:* Nhân và chia cho $p_{\boldsymbol{\theta}}(x)$ để xuất hiện $\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$.
  2. *Theo đường đi:* Đổi biến sang $X = T_{\boldsymbol{\theta}}(\mathbf{z})$ với $\mathbf{z} \sim q(\mathbf{z})$.

<!--en:7e2b12f1-->
::: {.slide title="Thủ thuật đạo hàm logarit và hàm điểm"}

<!--en:72fb7940-->
[Đồng nhất thức hàm điểm]{.kicker}

<!--en:7a4b0e9f-->
- **Đồng nhất thức REINFORCE:** Dùng $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}}\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$ cho ta $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)]$.

<!--en:9189fde2-->
- **Hàm điểm có kỳ vọng bằng không:** Trên miền giá cố định, $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ (với $\mathcal{N}(\theta, 1)$ thì $s_\theta(X) = X - \theta = Z$).

<!--en:45f7cbbd-->
- **Tính tổng quát:** Không bao giờ lấy đạo hàm của $g(x)$, nên áp dụng được cho hành động rời rạc và phần thưởng hộp đen.

<!--en:b6c73342-->
::: {.slide title="Giảm phương sai bằng đường cơ sở biến kiểm soát"}

<!--en:f3d2f84c-->
[Phép trừ đường cơ sở]{.kicker}

<!--en:18cf286f-->
- **Trừ đường cơ sở vẫn không chệch:** Vì $\mathbb{E}[s_\theta(X)] = 0$, việc thay $g(X)$ bằng $g(X) - b$ giữ nguyên kỳ vọng với mọi hằng số $b$.

<!--en:25e62144-->
- **Đường cơ sở hằng tối ưu:** $b^\star = \frac{\mathbb{E}[g(X)s_\theta(X)^2]}{\mathbb{E}[s_\theta(X)^2]}$ ($= \theta^2 + 3$ khi $g(X) = X^2$), cắt giảm phương sai từ $O(\theta^4)$ xuống còn $8\theta^2 + 6 = O(\theta^2)$.

<!--en:137c921f-->
::: {.slide title="Bộ ước lượng theo đường đi (tái tham số hóa)"}

<!--en:73f03067-->
[Vi phân xuyên qua mẫu]{.kicker}

<!--en:a38b4a2f-->
- **Tái tham số hóa ($X = T_{\boldsymbol{\theta}}(\mathbf{z})$, $\mathbf{z} \sim q$):** Đổi biến sang nhiễu không chứa tham số $\mathbf{z}$ cho $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z} \sim q}[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))]$.

<!--en:cb4c414d-->
- **Quy tắc dây chuyền trực tiếp qua $g$:** Với $\mathbf{x} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z}$, lan truyền ngược lấy đạo hàm trực tiếp của $g(\boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z})$ với phương sai thấp.

<!--en:43e28602-->
::: {.slide title="Khi ước lượng theo đường đi thất bại: mất mát bậc thang và lựa chọn rời rạc"}

<!--en:ff8d5f64-->
[Ranh giới khả vi]{.kicker}

<!--en:acea94ab-->
- **Mất mát bậc thang $g(x) = \mathbf{1}(x > 0)$ tại $\theta = 1.5$:** Đạo hàm thực của $\Phi(\theta)$ là $\varphi(1.5) \approx 0.1295$.

<!--en:be87e9a8-->
- **Ước lượng theo đường đi trả về $0$ hầu chắc chắn:** Hàm bậc thang $\theta \mapsto \mathbf{1}(\theta + z > 0)$ phẳng ở mọi nơi trừ điểm nhảy xác suất bằng không $z = -\theta$.

<!--en:9012c708-->
- **Bộ ước lượng hàm điểm thành công:** $\mathbb{E}[\mathbf{1}(\theta + Z > 0)Z] = \varphi(\theta) \approx 0.1295$.

<!--en:e220ec5d-->
::: {.slide title="So sánh phương sai giải tích trên E[X²]"}

<!--en:e8a496ed-->
[Tính mômen chính xác]{.kicker}

<!--en:4f532f01-->
- **Phương sai chính xác cho $\ell(\theta) = \mathbb{E}[X^2]$ tại $\theta = 1.5$:**
  - *Theo đường đi ($2X$):* $\operatorname{Var} = 4 \implies \sigma = 2.000$.
  - *Hàm điểm kèm đường cơ sở ($b^\star = \theta^2+3$):* $\operatorname{Var} = 8\theta^2+6 \implies \sigma = 4.899$.
  - *REINFORCE thuần túy ($X^2 Z$):* $\operatorname{Var} = \theta^4+14\theta^2+15 \implies \sigma = 7.181$ (phương sai cao hơn gấp $12.9\times$).

<!--en:86fef3fb-->
::: {.slide title="Kiểm chứng Monte Carlo: ước lượng theo đường đi so với REINFORCE"}

<!--en:a55ebaca-->
[Đối chuẩn thực nghiệm]{.kicker}

<!--en:026d42ef-->
Rút $n = 200{,}000$ mẫu tại $\theta = 1.5$ xác nhận rằng cả ba bộ ước lượng đều không chệch đối với $\ell'(1.5) = 3.0000$ và tái hiện đúng các độ lệch chuẩn lý thuyết $2.000$, $7.181$ và $4.899$:

<!--en:038e4738-->
::: {.slide title="Khi hàm điểm vượt ước lượng theo đường đi: mất mát dao động nhanh"}

<!--en:a0923fa5-->
[Chế độ tần số cao]{.kicker}

<!--en:bdacecc5-->
Bộ ước lượng theo đường đi có phải lúc nào cũng đạt phương sai thấp hơn bộ ước lượng hàm điểm không? **Không.** Hãy xét mất mát dao động $g(x) = \sin(\omega x)$, với $\frac{d}{d\theta}\mathbb{E}[\sin(\omega X)] = \omega\cos(\omega\theta)e^{-\omega^2/2}$:

<!--en:164bbae1-->
- **Phương sai theo đường đi tăng theo $|g'|^2 = O(\omega^2)$:** Mỗi mẫu theo đường đi là $\omega\cos(\omega X)$, có độ lệch chuẩn tăng tuyến tính theo tần số cỡ $\approx \omega/\sqrt{2}$.

<!--en:6e3c9384-->
- **Phương sai hàm điểm bị chặn bởi $|g|^2 \le 1$:** Mỗi mẫu hàm điểm là $\sin(\omega X)\,Z$; vì $|\sin(\omega X)| \le 1$, mômen bậc hai của nó tối đa bằng $\mathbb{E}[Z^2] = 1$ cho dù $\omega$ tăng lớn đến đâu.

<!--en:2376a307-->
::: {.slide title="Hướng dẫn lựa chọn: chọn bộ ước lượng gradient"}

<!--en:5d233c39-->
[Đánh đổi thiết kế]{.kicker}

<!--en:0498280d-->
| Đặc tính / yêu cầu | Hàm điểm (REINFORCE) | Theo đường đi (tái tham số hóa) | Nới lỏng / truyền thẳng (ví dụ Gumbel-Softmax) |

<!--en:e17bf90c-->
| **Công thức cốt lõi** | $g(X)\,\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)$ | $\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))$ $= \mathbf{J}_{T}^\top \nabla_x g$ | Lấy vi phân hàm thay thế trơn $z_\tau = \sigma((\theta+\zeta)/\tau)$ |

<!--en:f363d4a4-->
| **Yêu cầu $g$ khả vi?** | **Không** (chạy được trên hàm bậc thang và phần thưởng hộp đen) | **Có** ($g$ phải khả vi hoặc Lipschitz) | **Có** (hàm mất mát thay thế phải khả vi) |

<!--en:7d373e79-->
| **Xử lý được $X$ rời rạc?** | **Có** (hành động Bernoulli, hạng mục) | **Không** (không có đường đi liên tục $T_{\boldsymbol{\theta}}(\mathbf{z})$) | **Có** (xấp xỉ lựa chọn rời rạc ở nhiệt độ $\tau$) |

<!--en:3c989dd4-->
| **Độ chệch** | **Không chệch** (trên miền giá cố định) | **Không chệch** (với hàm $g$ trơn) | **Chệch** (độ chệch giảm khi $\tau \to 0$, nhưng phương sai bùng nổ) |

<!--en:30aea8c3-->
| **Phương sai đơn mẫu** | Tỷ lệ với $\|g(X)\|^2$ (cần đường cơ sở $b$) | Tỷ lệ với $\|\nabla_x g(X)\|^2$ (thấp khi $g$ trơn) | Điều khiển bởi nhiệt độ $\tau$ (đánh đổi độ chệch–phương sai) |

<!--en:62658bfe-->
::: {.slide title="Kiểm tra khái niệm: lấy vi phân kỳ vọng"}

<!--en:b6d9a92f-->
[Ôn tập và thực hành]{.kicker}

<!--en:02d1b095-->
Hãy giải ba câu hỏi sau về quy tắc Leibniz, hàm điểm và bộ ước lượng theo đường đi:

<!--en:14ca7ad6-->
1. **Độ chệch do miền giá dịch chuyển:** Với $X \sim \mathrm{Uniform}(0, \theta)$ có mật độ $p_\theta(x) = 1/\theta$ trên $[0, \theta]$, hàm điểm là $\partial_\theta \log(1/\theta) = -1/\theta$. Bộ ước lượng hàm điểm $X^2 \partial_\theta \log p_\theta(X)$ cho kỳ vọng bằng bao nhiêu đối với $\ell(\theta) = \mathbb{E}[X^2] = \theta^2/3$, và vì sao nó bỏ sót giá trị đúng $\ell'(\theta) = 2\theta/3$?

<!--en:fae67e1c-->
2. **Tái tham số hóa Uniform$(0, \theta)$:** Làm thế nào để tái tham số hóa $X \sim \mathrm{Uniform}(0, \theta)$ qua $U \sim \mathrm{Uniform}(0, 1)$ sao cho bộ ước lượng theo đường đi cho đúng đạo hàm không chệch $\ell'(\theta) = 2\theta/3$ mà không cần số hạng biên?

<!--en:5999e77b-->
3. **So sánh phương sai ở số chiều cao:** Nếu $g(\mathbf{x}) = \|\mathbf{x}\|_2^2$ với $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\theta}, \mathbf{I}_d)$, độ lớn của $g(\mathbf{X})$ (đi vào REINFORCE) và của $\nabla_{\mathbf{x}} g(\mathbf{X}) = 2\mathbf{X}$ (đi vào ước lượng theo đường đi) tăng theo số chiều $d$ như thế nào?

<!--en:b908ffa6-->
::: {.slide title="Kiểm tra khái niệm: lấy vi phân kỳ vọng (tiếp)"}

<!--en:b6d9a92f-2-->
[Ôn tập và thực hành]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:9f92ab87-->
1. $\mathbb{E}[X^2(-1/\theta)] = -\frac{1}{\theta}\frac{\theta^2}{3} = -\frac{\theta}{3}$, đúng bằng phép hoán đổi phần trong ngây thơ $\int_0^\theta x^2 \partial_\theta(1/\theta)\,dx$ và bỏ sót số hạng biên trên của Leibniz $f(\theta, \theta)b'(\theta) = \theta^2(1/\theta)(1) = +\theta$ ($-\frac{\theta}{3} + \theta = +\frac{2\theta}{3}$).

<!--en:06a74c08-->
2. Viết $X = T_\theta(U) = \theta U$ trên miền giá cố định $U \in [0, 1]$: bộ ước lượng theo đường đi là $\partial_\theta(\theta U)^2 = 2\theta U^2$, có kỳ vọng bằng $2\theta\mathbb{E}[U^2] = 2\theta(\tfrac{1}{3}) = \frac{2\theta}{3}$.

<!--en:0bc27b7f-->
3. Hàm mất mát vô hướng $g(\mathbf{X}) = \sum_{j=1}^d X_j^2 = O(d)$ nhân vào cả $d$ tọa độ của vector hàm điểm, khiến phương sai REINFORCE tăng theo $O(d^2)$ (hoặc $O(d)$ khi có đường cơ sở), trong khi đạo hàm theo đường đi ở tọa độ thứ $k$ chỉ là $2X_k$ với phương sai $O(1)$ không phụ thuộc vào $d$.

<!--en:f477f248-->
::: {.slide title="Tóm tắt: bộ công cụ gradient của kỳ vọng"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:b61503d9-->
| Quy tắc / bộ ước lượng | Đồng nhất thức toán học | Điều kiện và đặc trưng phương sai |

<!--en:ed8ed366-->
| **Phép hoán đổi phần trong** | $\frac{d}{d\theta}\int f(x,\theta)\,dx = \int \frac{\partial f}{\partial \theta}(x,\theta)\,dx$ | Cận cố định; $\partial_\theta f$ liên tục cộng cận chặn trên khả tích |

<!--en:03bb6f7f-->
| **Quy tắc biên Leibniz** | $\frac{d}{d\theta}\int_{a(\theta)}^{b(\theta)} f\,dx = \int_a^b \partial_\theta f\,dx + f(b,\theta)b' - f(a,\theta)a'$ | Bắt buộc dùng mỗi khi cận tích phân / miền giá dịch chuyển theo $\theta$ |

<!--en:165e5227-->
| **Hàm log-tích phân-mũ** | $\frac{d}{d\theta}\log\int e^{\theta x}p(x)\,dx = \mathbb{E}_{\tilde{p}_\theta}[X]$ ($\tilde{p}_\theta \propto e^{\theta x}p$) | Tương ứng liên tục của $\nabla\operatorname{LSE}(\mathbf{z}) = \operatorname{softmax}(\mathbf{z})$ |

<!--en:e8962950-->
| **Hàm điểm (REINFORCE)** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}\bigl[(g(X)-b)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)\bigr]$ | Dùng được cho $g$ gián đoạn và $X$ rời rạc; phương sai tỷ lệ với $\|g-b\|^2$ |

<!--en:0fd2db34-->
| **Đường cơ sở tối ưu $b^\star$** | $b^\star = \mathbb{E}[g(X)s_\theta(X)^2] / \mathbb{E}[s_\theta(X)^2]$ | Không chệch vì $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ trên miền giá cố định |

<!--en:763f7804-->
| **Theo đường đi (tái tham số hóa)** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z}\sim q}\bigl[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))\bigr]$ | Đòi hỏi $g$ trơn và $X = T_{\boldsymbol{\theta}}(\mathbf{z})$ liên tục; phương sai tỷ lệ với $\|\nabla g\|^2$ |
