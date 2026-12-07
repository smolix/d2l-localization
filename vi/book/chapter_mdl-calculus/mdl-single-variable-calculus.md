<!--en:29e87049-->
# Giải tích một biến

<!--en:0e6811d7-->
Mọi mô hình trong phần Cơ bản đều được huấn luyện bằng hạ gradient. Ở mỗi bước, bộ tối ưu hóa tính giá trị hàm mất mát cùng hệ số góc của nó tại bộ trọng số hiện tại, dịch chuyển các trọng số đi một chút theo hướng dốc xuống rồi lặp lại. Vì không bao giờ khảo sát hàm mất mát ở bất kỳ nơi nào khác, mỗi bước đều dựa trên một dự đoán cục bộ: hệ số góc tại điểm hiện tại được giả định là mô tả đúng hàm mất mát ở một khoảng cách ngắn quanh đó. Dự đoán ấy chính xác đến mức nào, và nó có thể hỗ trợ an toàn một bước nhảy lớn bao nhiêu?

<!--en:18aef9f4-->
Chỉ cần xét một trọng số duy nhất cũng đã thấy rõ hình dáng của câu trả lời. Xét một mẫu huấn luyện, một trọng số vô hướng $w$ và hàm mất mát logistic $\ell(w)=\log(1+e^{-w})$. Tại $w=0$, giá trị mất mát là $0.693147$ và hệ số góc là $-\tfrac12$. Nếu ta dịch chuyển trọng số đến $w=0.1$, đường thẳng đi qua $w=0$ với hệ số góc đó dự đoán mức mất mát là $0.693147-0.05=0.643147$. Giá trị mất mát thực tế là $0.644397$, nên dự đoán tuyến tính chỉ lệch $0.00125$. Đáng chú ý là độ lệch nhỏ ấy có cấu trúc rất đơn giản: tính đến các chữ số được hiển thị, nó bằng $\tfrac12\cdot\tfrac14\cdot0.1^2$, trong đó thừa số $\tfrac14$ đo mức độ uốn cong của đồ thị hàm $\ell$ tại $w=0$. Hệ số góc đưa ra dự đoán, còn độ uốn cong cho biết dự đoán đó trệch đi nhanh đến mức nào khi kích thước bước tăng lên. Ta sẽ suy ra cả hai hằng số này ngay sau đây khi đã nắm trong tay các quy tắc tính đạo hàm.

<!--en:388165f1-->
Mục này xây dựng mô hình đường thẳng cục bộ từ đạo hàm bậc nhất và mở rộng nó, nhờ đạo hàm bậc hai, thành một đường parabol nắm bắt được cả độ uốn cong. Ba kết quả đóng vai trò trụ cột cho toàn bộ trình bày: định lý giá trị trung bình kết nối hệ số góc tại từng điểm với độ biến thiên trên cả khoảng; phần dư Lagrange chặn sai số của cả đường thẳng lẫn parabol; và bổ đề giảm biến một cận trên của độ cong thành kích thước bước an toàn được bảo đảm cho hạ gradient. Ta cũng sẽ gặp phương pháp Newton cùng điểm gãy góc của $\mathrm{ReLU}$, nơi không tồn tại tiếp tuyến nhưng lan truyền ngược vẫn phải trả về một con số. Ở đây ta nghiên cứu tất cả các ý tưởng này với một biến; lý thuyết tối ưu hóa nhiều biến tương ứng thuộc về :numref:`chap_mdl-optimization`.

<!--en:983f1702-->
Trước đó, :numref:`sec_calculus` đã giới thiệu đạo hàm, liệt kê các quy tắc tính đạo hàm và sử dụng vi phân tự động như một công cụ thực hành. Tại đây chúng ta ôn lại ngắn gọn các quy tắc đó và tập trung vào chứng minh, trực giác hình học cùng các cận sai số. Nếu bạn đã nắm vững các quy tắc tính đạo hàm, bạn có thể chuyển thẳng sang :numref:`sec_mdl-mvt`. Trường hợp một biến là điểm xuất phát tự nhiên vì mọi hàm mất mát nhiều biến đều chứa nó: giữ cố định tất cả các trọng số của $\ell(w_1,\ldots,w_n)$ ngoại trừ $w_i$ sẽ tạo ra một lát cắt một chiều, và giải tích một biến chính là việc nghiên cứu các lát cắt như vậy.

<!--en:2a77d3bc-->
Ví dụ xuyên suốt mục này là hàm *softplus*, ký hiệu $s(x)=\log(1+e^{x})$. Đây là lát cắt một biến $\log(e^0+e^x)$ của hàm log-sum-exp được dùng trong toàn chương, và hàm mất mát logistic ở trên đơn giản là $\ell(w)=s(-w)$.

<!--en:b08e5552-->
## Đạo hàm

<!--en:5e2b1fe9-->
### Tỷ sai phân

<!--en:af2dbbe1-->
Nếu phóng to đủ gần đồ thị của một hàm trơn $f$ lân cận điểm $x$, đường cong sẽ trở nên không thể phân biệt được với một đường thẳng (:numref:`fig_mdl-zoom-sequence`). Hệ số góc của đường thẳng đó chính là đạo hàm.

<!--en:5a188680-->
![Đường cong $\sin(x^x)$ gần $x_0=2$, hiển thị trong các cửa sổ có nửa độ rộng $0.6$, $0.06$ và $0.006$. Khi cửa sổ thu nhỏ dần, đường cong (nét liền) trở nên không thể phân biệt được với tiếp tuyến của nó (nét đứt).](../img/mdl-cal-zoom-sequence.svg)

<!--en:05e03581-->
Để biểu diễn hệ số góc đó bằng đại số, chúng ta theo cách làm ở :numref:`sec_calculus` và bắt đầu từ đường *cát tuyến* đi qua $(x, f(x))$ và $(x+\epsilon, f(x+\epsilon))$. Hệ số góc của nó là *tỷ sai phân* $\bigl(f(x+\epsilon)-f(x)\bigr)/\epsilon$. Khi $\epsilon$ co dần về số không, cát tuyến xoay dần về phía tiếp tuyến (:numref:`fig_mdl-secant-to-tangent`).

<!--en:19e73bf2-->
![Tỷ sai phân là hệ số góc của cát tuyến đi qua $(x, f(x))$ và $(x+\epsilon, f(x+\epsilon))$. Khi $\epsilon \to 0$, hệ số góc này tiến tới hệ số góc tiếp tuyến $f'(x)$.](../img/mdl-cal-secant-to-tangent.svg)

<!--en:35157219-->
Giá trị $\epsilon$ phải nhỏ đến mức nào thì hệ số góc cát tuyến mới là xấp xỉ đáng tin cậy cho hệ số góc tiếp tuyến? Đáng tiếc là không có một ngưỡng phổ quát nào cả: điều này phụ thuộc hoàn toàn vào hàm số đang xét. Hãy xét đa thức $f(x) = x^2 + 1701(x-4)^3$ có hệ số góc thực tại $x=4$ bằng $8$, và quan sát xem hệ số góc cát tuyến hội tụ chậm đến mức nào khi $\epsilon$ giảm dần.

<!--en:46ce501a-->
Tại $\epsilon=0.1$, hệ số góc cát tuyến bằng $25.11$, gấp hơn ba lần giới hạn thực, và các giá trị in ra chỉ ổn định quanh $8$ khi $\epsilon$ giảm xuống tới $0.001$. Khai triển $f(4+\epsilon)-f(4)=8\epsilon+\epsilon^2+1701\epsilon^3$ cho thấy lý do: tỷ sai phân bằng $8+\epsilon+1701\epsilon^2$, nên số hạng bậc ba cộng thêm $17$ tại $\epsilon=0.1$ nhưng chỉ còn $1.7\times10^{-7}$ tại $\epsilon=10^{-5}$. Hệ số lớn làm chậm quá trình tiến tới giới hạn mà không làm thay đổi giá trị giới hạn đó. Vi phân tự động tránh hoàn toàn vấn đề này: nó không bao giờ chọn một giá trị $\epsilon$, mà áp dụng trực tiếp các quy tắc tính đạo hàm (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:6ce719b2-->
### Đạo hàm và xấp xỉ tuyến tính

<!--en:93c5ea4e-->
**Đạo hàm** của hàm $f$ tại điểm $x$ là giới hạn của hệ số góc các cát tuyến,

<!--en:24672212-->
khi giới hạn này tồn tại; trong trường hợp đó ta nói hàm $f$ *khả vi* tại $x$. Với đa thức bậc ba ở trên, $f'(4)=8$. Ta viết $f'$ hoặc $\frac{df}{dx}$, và dùng $\frac{d}{dx}[\ldots]$ khi lấy đạo hàm một biểu thức cồng kềnh. Giới hạn này cũng có thể không tồn tại, chẳng hạn như hàm $|x|$ tại $0$; ta sẽ quay lại các điểm gãy góc như vậy trong :numref:`sec_mdl-tangent-fails`.

<!--en:314fa8f1-->
Sắp xếp lại định nghĩa này sẽ mang lại góc nhìn rất bổ ích. Đặt $r(\epsilon)=f(x+\epsilon)-f(x)-\epsilon f'(x)$ là sai số của dự đoán đường thẳng; giới hạn :eqref:`eq_mdl-der_def` cho biết $r(\epsilon)/\epsilon\to0$. Ký hiệu $o(\epsilon)$ cho bất kỳ đại lượng $r(\epsilon)$ nào thỏa mãn $r(\epsilon)/\epsilon\to0$ khi $\epsilon\to0$, ta thu được **xấp xỉ tuyến tính**

<!--en:37f67a74-->
Nói một cách dễ hiểu, một bước dịch chuyển nhỏ $\epsilon$ làm đầu ra thay đổi một lượng $\epsilon f'(x)$, sai khác một sai số tiêu biến nhanh hơn $\epsilon$. Chiều ngược lại cũng đúng: nếu $f(x+\epsilon)=f(x)+a\epsilon+o(\epsilon)$ với một hằng số $a$ nào đó, thì chia cho $\epsilon$ rồi cho $\epsilon\to0$ sẽ chứng minh được hàm $f$ khả vi tại $x$ với $f'(x)=a$. Do đó, khai triển :eqref:`eq_mdl-small_change` và giới hạn :eqref:`eq_mdl-der_def` mang cùng một lượng thông tin, và các chứng minh quy tắc tổng cùng quy tắc dây chuyền của ta sẽ dựa trên sự tương đương này.

<!--en:c510820e-->
Khi vẽ theo biến $x+\epsilon$, đường thẳng $f(x)+\epsilon f'(x)$ chính là *tiếp tuyến* của đồ thị tại $x$, tức giới hạn của các cát tuyến xoay quanh điểm đó. Đây là đường thẳng đã dự đoán mất mát logistic tại $w=0.1$, còn độ lệch $0.00125$ chính là phần dư $o(\epsilon)$ của nó. Tự thân ký hiệu $o(\epsilon)$ hứa hẹn rất ít: một sai số bậc $o(\epsilon)$ có thể chỉ co lại nhanh hơn $\epsilon$ đôi chút. Tuy nhiên, trong ví dụ trên độ lệch lại co lại theo bậc $\epsilon^2$, và như ta sẽ thấy ở :numref:`subsec_mdl-taylor-series`, tốc độ suy giảm sai số bậc hai là quy luật chung cho mọi hàm khả vi hai lần.

<!--en:253cc5ce-->
## Tính đạo hàm

<!--en:4ab56f4d-->
Trong thực tế, không ai tính đạo hàm bằng cách lấy giới hạn trực tiếp. Thay vào đó, giống như ở :numref:`sec_calculus`, chúng ta kết hợp một bảng ngắn các đạo hàm sơ cấp với các quy tắc cho tổng, tích và hàm hợp. Tại đây ta chứng minh từng quy tắc trực tiếp từ xấp xỉ tuyến tính. Trong số các công thức của bảng, ta sẽ suy ra đạo hàm của hàm mũ, hàm logarit và quy tắc lũy thừa; riêng đạo hàm của sin và cosin, cùng sự tồn tại của một cơ số mà hàm mũ có hệ số góc bằng $1$ tại $0$, được xem là đã biết từ học phần giải tích nhập môn.

<!--en:24de15c9-->
### Bảng các đạo hàm thường gặp

<!--en:d440fdad-->
Các công thức dưới đây đúng tại mọi nơi vế phải xác định: quy tắc lũy thừa đúng với mọi số thực $n$ khi $x>0$ và với mọi số nguyên $n$ tại nơi $x^n$ xác định, còn hàm logarit đúng với $x>0$.

<!--en:b1b3a2e8-->
* **Đạo hàm của hằng số.** $\frac{d}{dx}c = 0$.

<!--en:fa15ae50-->
* **Đạo hàm của hàm tuyến tính.** $\frac{d}{dx}(ax) = a$.

<!--en:e4eb0ccb-->
* **Quy tắc lũy thừa.** $\frac{d}{dx}x^n = nx^{n-1}$.

<!--en:6755a5da-->
* **Đạo hàm của hàm mũ.** $\frac{d}{dx}e^x = e^x$.

<!--en:c10bac87-->
* **Đạo hàm của hàm logarit.** $\frac{d}{dx}\log(x) = \frac{1}{x}$.

<!--en:0e7c9f1f-->
* **Đạo hàm của hàm sin.** $\frac{d}{dx}\sin(x) = \cos(x)$.

<!--en:f37cb09c-->
* **Đạo hàm của hàm cosin.** $\frac{d}{dx}\cos(x) = -\sin(x)$.

<!--en:fb8b2403-->
Công thức cho hàm mũ dựa trên một nhận xét chỉ dài một dòng nhưng đồng thời hé lộ điều làm nên tính đặc biệt của cơ số $e$. Với mọi $a>0$, tỷ sai phân của $a^x$ phân tích gọn thành

<!--en:b70945e6-->
trong đó thừa số thứ hai đơn giản là tỷ sai phân tại điểm $0$. Vì vậy, nếu $a^x$ khả vi tại $0$ với hệ số góc $c_a$, thì $\frac{d}{dx}a^x=c_a\,a^x$ với mọi $x$: hệ số góc của hàm mũ luôn tỷ lệ thuận với độ cao của chính nó, với một hằng số tỷ lệ duy nhất cho mỗi cơ số. Tính bằng số tại $\epsilon=10^{-6}$, ta tìm được $(2^\epsilon-1)/\epsilon=0.69315$ cho cơ số $2$ và $(10^\epsilon-1)/\epsilon=2.30259$ cho cơ số $10$. Số $e$ được định nghĩa là cơ số duy nhất có hằng số tỷ lệ này bằng $1$, từ đó suy ra ngay $\frac{d}{dx}e^x=e^x$. Khi đã có đạo hàm của hàm logarit, quy tắc dây chuyền sẽ xác định giá trị $c_a$ cho mọi cơ số khác.

<!--en:41076900-->
### Quy tắc kết hợp đạo hàm

<!--en:cb555c1f-->
Một hàm mất mát được xây dựng từ bảng trên thông qua các phép cộng, nhân, chia và hợp hàm. Giả sử hai hàm $g$ và $h$ khả vi tại $x$ (với quy tắc dây chuyền, giả sử $h$ khả vi tại $x$ còn $g$ khả vi tại $h(x)$). Khi đó:

<!--en:33d9b5f5-->
* **Quy tắc tổng.** $\frac{d}{dx}\bigl(g(x) + h(x)\bigr) = g'(x) + h'(x)$.

<!--en:891a5a0e-->
* **Quy tắc tích.** $\frac{d}{dx}\bigl(g(x)\, h(x)\bigr) = g(x)h'(x) + g'(x)h(x)$.

<!--en:2c86d27a-->
* **Quy tắc thương.** $\frac{d}{dx}\frac{g(x)}{h(x)} = \frac{g'(x)h(x) - g(x)h'(x)}{h(x)^2}$, trong đó $h(x)\neq 0$.

<!--en:e1d50dcb-->
* **Quy tắc dây chuyền.** $\frac{d}{dx}g(h(x)) = g'(h(x))\, h'(x)$.

<!--en:5906e947-->
Quy tắc tổng và quy tắc tích khá quen thuộc; chỉ có quy tắc dây chuyền là đòi hỏi sự cẩn trọng thực sự, bởi lập luận ngây thơ sẽ chia cho $h(x+\epsilon)-h(x)$, một đại lượng có thể triệt tiêu ngay cả khi $\epsilon\neq 0$. Các chứng minh đều dựa trên một tính chất cơ bản: **một hàm khả vi tại $x$ thì liên tục tại $x$**, vì $g(x+\epsilon)-g(x)=\epsilon\cdot\frac{g(x+\epsilon)-g(x)}{\epsilon}$ tiến tới $0\cdot g'(x)=0$ khi $\epsilon\to 0$.

<!--en:042af5eb-->
**Quy tắc tổng.** Cộng hai xấp xỉ tuyến tính của $g$ và $h$ cho ta

<!--en:515deedf-->
vì tổng của hai đại lượng tiêu biến nhanh hơn $\epsilon$ cũng tiêu biến nhanh hơn $\epsilon$. Theo chiều đảo của xấp xỉ tuyến tính, hệ số đi với $\epsilon$ chính là đạo hàm: các biến thiên bậc nhất đơn giản là cộng lại với nhau. $\blacksquare$

<!--en:88994f30-->
**Quy tắc tích.** Cộng và trừ đại lượng $g(x+\epsilon)h(x)$ ở tử số sẽ tách tỷ sai phân của tích thành hai thương mà ta đã biết:

<!--en:3770ad18-->
Khi $\epsilon\to0$, tính liên tục cho $g(x+\epsilon)\to g(x)$, nên vế phải hội tụ về $g(x)h'(x)+h(x)g'(x)$. $\blacksquare$

<!--en:8806c50a-->
**Quy tắc dây chuyền.** Thay vì chia cho $h(x+\epsilon)-h(x)$, chúng ta đưa trực tiếp độ biến thiên của hàm bên trong vào xấp xỉ tuyến tính của hàm bên ngoài. Vì $g$ khả vi tại $h(x)$, tỷ số sai số $\rho(t)=\frac{g(h(x)+t)-g(h(x))}{t}-g'(h(x))$ với $t\neq0$, mở rộng thêm $\rho(0)=0$, sẽ tiến tới $0$ khi $t\to0$. Do đó, với mọi $t$ kể cả $t=0$, ta đều có thể viết

<!--en:544fba74-->
Bây giờ đặt $t=h(x+\epsilon)-h(x)=\epsilon h'(x)+o(\epsilon)$. Nhờ tính liên tục của hàm $h$, ta có $t\to0$ khi $\epsilon\to0$, kéo theo $\rho(t)\to0$. Thay biểu thức $t$ này vào sẽ thu được

<!--en:1dac4534-->
bởi mọi số hạng ngoài $g'(h(x))\,\epsilon h'(x)$ đều chứa một thừa số tiêu biến nhanh hơn $\epsilon$. Áp dụng chiều đảo của xấp xỉ tuyến tính sẽ hoàn tất phép chứng minh. $\blacksquare$

<!--en:2a9c5998-->
Tốc độ biến thiên nhân với nhau dọc theo phép hợp hàm. Khi áp dụng qua từng tầng của một mạng nơ-ron, quy tắc dây chuyền tạo ra tích của các hệ số góc cục bộ, và tính tích đó một cách hiệu quả chính là công việc của lan truyền ngược. Quy tắc thương suy ra ngay bằng cách áp dụng quy tắc tích và quy tắc dây chuyền cho $g\cdot h^{-1}$.

<!--en:7ccbafce-->
### Hàm ngược

<!--en:656b577f-->
Quy tắc dây chuyền cũng giúp tính đạo hàm của một hàm hoàn tác một hàm khác. Một hàm $g$ thỏa mãn $g(f(x))=x$ với mọi $x$ gần một điểm được gọi là *hàm ngược* của $f$ tại lân cận đó. Giả sử tồn tại một hàm $g$ như vậy và khả vi tại $f(x)$; theo định lý hàm ngược :cite:`Rudin.1976` mà ta sử dụng không chứng minh, cả hai điều kiện này đều thỏa mãn bất cứ khi nào $f'$ liên tục và khác không gần $x$. Lấy đạo hàm hai vế của $g(f(x))=x$ bằng quy tắc dây chuyền cho ta

<!--en:65f326dc-->
Nói cách khác, hệ số góc của hàm ngược là nghịch đảo hệ số góc của hàm $f$, tính tại điểm tương ứng. Về mặt hình học, đồ thị của $g$ là đồ thị của $f$ lấy đối xứng qua đường phân giác, và phép đối xứng một đường thẳng qua đường phân giác sẽ lật ngược tỷ số giữa độ tăng tung độ và độ tăng hoành độ.

<!--en:ad47d45a-->
Vì hàm logarit hoàn tác hàm $e^x$, quy tắc này cho $\log'(y)=1/e^{\log y}=1/y$, tức công thức thứ năm trong bảng của chúng ta. Lưu ý rằng điều kiện $f'(x)\neq0$ là tối cần thiết. Với $f(x)=x^3$, ta có $f'(0)=0$ nên công thức không còn áp dụng được tại $y=0$; quả vậy, hàm ngược $x^{1/3}$ không khả vi tại $0$, bởi tỷ sai phân $\epsilon^{1/3}/\epsilon=\epsilon^{-2/3}$ tăng không bị chặn và đồ thị có tiếp tuyến thẳng đứng tại đó.

<!--en:3179a34a-->
Khi đã có đạo hàm của logarit, quy tắc dây chuyền giải quyết nốt hai công thức còn lại trong bảng. Viết $a^x=e^{x\log a}$ cho ta $\frac{d}{dx}a^x=(\log a)\,a^x$, qua đó xác định hằng số $c_a=\log a$; quả thực, $\log 2=0.69315$ và $\log 10=2.30259$ chính là hai hằng số ta đã đo bằng số ở trên. Tương tự, viết $x^n=e^{n\log x}$ cho $x>0$ dẫn tới $\frac{d}{dx}x^n=e^{n\log x}\cdot\frac{n}{x}=nx^{n-1}$ với mọi số thực $n$.

<!--en:09a05b26-->
### Hàm softplus, sigmoid và logit

<!--en:00dfccbc-->
Bây giờ chúng ta có thể áp dụng các quy tắc trên cho hàm ví dụ xuyên suốt là $s(x)=\log(1+e^x)$. Dùng quy tắc dây chuyền với hàm ngoài $\log$ và hàm trong $1+e^x$ cho ta

<!--en:0763d7d4-->
như vậy đạo hàm của hàm softplus chính là hàm *sigmoid*, ký hiệu $\sigma$. Áp dụng quy tắc dây chuyền lần thứ hai cho $\sigma(x)=(1+e^{-x})^{-1}$, với hàm ngoài $u^{-1}$ và hàm trong $1+e^{-x}$ có hệ số góc $-e^{-x}$, ta thu được

<!--en:7d261c14-->
vì $1-\sigma(x)=e^{-x}/(1+e^{-x})$. Do tích $p(1-p)$ đạt cực đại tại $p=\tfrac12$, hàm sigmoid có độ dốc lớn nhất tại gốc tọa độ, nơi $\sigma(0)=\tfrac12$ và $\sigma'(0)=\tfrac14$. Hàm ngược của $\sigma$ là hàm *logit* $\mathrm{logit}(p)=\log\frac{p}{1-p}$, và quy tắc đạo hàm hàm ngược cho ngay $\mathrm{logit}'(p)=1/\sigma'(\mathrm{logit}\,p)=\frac{1}{p(1-p)}$. Tại $p=\tfrac12$, giá trị này bằng $4=1/\tfrac14$, khớp với nghịch đảo hệ số góc của hàm sigmoid.

<!--en:2e93abc8-->
Giờ ta có thể kiểm chứng hai hằng số trong ví dụ mở đầu về mất mát logistic. Vì $\ell(w)=s(-w)$, quy tắc dây chuyền cho $\ell'(w)=-\sigma(-w)$, suy ra $\ell'(0)=-\tfrac12$. Lấy đạo hàm thêm một lần nữa được $\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)$ và do đó $\ell''(0)=\tfrac14$, chính là độ cong tại gốc tọa độ. Ta hãy kiểm tra bằng số xem độ lệch giữa $\ell(\epsilon)$ và xấp xỉ tuyến tính $\ell(0)-\tfrac12\epsilon$ có thực sự co lại theo $\epsilon^2$ với hằng số dẫn đầu $\tfrac12\ell''(0)=\tfrac18$ hay không.

<!--en:e2bbc221-->
Đúng như dự đoán, độ lệch giảm đi một trăm lần mỗi khi ta chia $\epsilon$ đi mười lần, và tỷ số $\text{gap}/\epsilon^2$ hội tụ về $0.125=\tfrac12\ell''(0)$. Sai số của xấp xỉ tuyến tính quả thực có bậc hai, với hằng số dẫn đầu do độ cong quyết định. Cũng lưu ý rằng dòng đầu tiên in ra $0.1249$ chứ không phải $0.1250$: độ lệch không hoàn toàn bằng $\epsilon^2/8$, và :numref:`subsec_mdl-taylor-series` sẽ chỉ ra số hạng bậc cao hơn gây nên chênh lệch nhỏ đó.

<!--en:71a2fedb-->
Cho đến lúc này, mọi phép tính đều diễn ra trong một lân cận vô cùng bé của một điểm duy nhất. Hỏi xem hệ số góc cho ta biết điều gì về hành vi của hàm số trên toàn bộ một khoảng lại là một câu hỏi thuộc bản chất khác.

<!--en:72edb73a-->
## Định lý giá trị trung bình

<!--en:c50150f1-->
Trong tối ưu hóa, chúng ta thường xuyên hành động dựa trên hai trực giác: hệ số góc dương nghĩa là hàm số đang đi lên, còn điểm tại đó hệ số góc triệt tiêu là một ứng viên cực tiểu. Hạ gradient dựa vào cả hai trực giác này. Thế nhưng mỗi khẳng định đều suy diễn hành vi của hàm $f$ trên một khoảng từ đạo hàm của nó tại từng điểm riêng lẻ, và không khẳng định nào có sẵn ngay trong định nghĩa đạo hàm. Ta chứng minh khẳng định thứ hai trước vì nó đơn giản hơn.

<!--en:66f1e951-->
**Bổ đề (Fermat).** *Nếu hàm $f$ đạt cực đại địa phương hoặc cực tiểu địa phương tại một điểm trong $\xi$ của một khoảng và khả vi tại $\xi$, thì $f'(\xi)=0$.*

<!--en:1101632f-->
**Chứng minh.** Tại một điểm cực đại địa phương, $f(\xi + \epsilon) - f(\xi) \le 0$ với mọi $\epsilon$ đủ nhỏ mang dấu bất kỳ. Do đó, tỷ sai phân $\le 0$ khi $\epsilon > 0$ và $\ge 0$ khi $\epsilon < 0$. Vì $f$ khả vi tại $\xi$, cả hai giới hạn một phía đều phải bằng $f'(\xi)$, mà con số duy nhất vừa $\le 0$ vừa $\ge 0$ là số không. Trường hợp cực tiểu địa phương suy ra hoàn toàn tương tự bằng cách đảo chiều các bất đẳng thức. $\blacksquare$

<!--en:d2e325ce-->
Trực giác thứ nhất cần đến một công cụ sâu sắc hơn: định lý giá trị trung bình. Mọi cận sai số ở các tiểu mục còn lại của mục này đều thu được bằng cách áp dụng định lý đó cho một hàm phụ trợ được chọn khéo léo. Về mặt hình học (:numref:`fig_mdl-mvt`), định lý phát biểu rằng dây cung nối hai đầu mút của đồ thị trên đoạn $[a,b]$ song song với tiếp tuyến tại một điểm trong nào đó.

<!--en:987cf67a-->
![Trên khoảng từ $a$ đến $b$, dây cung cát tuyến đi qua hai đầu mút có hệ số góc bằng tốc độ biến thiên trung bình; định lý giá trị trung bình bảo đảm tồn tại một điểm trong $\xi$ có tiếp tuyến mang cùng hệ số góc đó, tức song song với dây cung.](../img/mdl-cal-mvt.svg)

<!--en:960c50e5-->
Trên một ví dụ đơn giản như $f(x)=x^2$ xét trên đoạn $[0,2]$, dây cung có hệ số góc $(4-0)/2=2$, và hệ số góc tiếp tuyến $f'(\xi)=2\xi$ khớp với giá trị đó tại trung điểm $\xi=1$. Tuy nhiên, lưu ý rằng định lý thực sự đòi hỏi tính khả vi tại mọi điểm trong. Hàm giá trị tuyệt đối $|x|$ trên đoạn $[-1,1]$ thỏa mãn $f(-1)=f(1)$ nên dây cung nằm ngang, nhưng không có điểm trong nào có hệ số góc bằng $0$: hệ số góc bằng $-1$ ở bên trái, $+1$ ở bên phải và không xác định tại $0$.

<!--en:a559f814-->
**Mệnh đề (định lý giá trị trung bình).** *Nếu hàm $f$ liên tục trên $[a,b]$ và khả vi trên $(a,b)$, thì tồn tại một điểm $\xi \in (a,b)$ sao cho*

<!--en:4bbc1d15-->
**Chứng minh.** Trước hết xét trường hợp hai đầu mút bằng nhau $f(a) = f(b)$, thường gọi là định lý Rolle. Chúng ta viện dẫn một kết quả nền tảng của giải tích thực là **định lý giá trị cực trị**: một hàm liên tục trên một đoạn đóng luôn đạt cả giá trị lớn nhất lẫn giá trị nhỏ nhất :cite:`Rudin.1976`. Nếu cả hai cực trị đều rơi vào hai đầu mút thì $f$ là hàm hằng và $f' \equiv 0$ tại mọi điểm bên trong. Ngược lại, ít nhất một cực trị đạt được tại điểm trong $\xi$, nơi $f'(\xi)=0$ theo bổ đề Fermat.

<!--en:c2455f66-->
Với trường hợp tổng quát, ta trừ đi đường dây cung để san phẳng hai đầu mút. Định nghĩa hàm nghiêng $\tilde f(x) = f(x) - \frac{f(b)-f(a)}{b-a}(x - a)$. Vì $\tilde f(a) = \tilde f(b) = f(a)$, định lý Rolle bảo đảm tồn tại một điểm trong $\xi$ thỏa mãn $\tilde f'(\xi) = 0$, biến đổi trực tiếp thành :eqref:`eq_mdl-mvt`. $\blacksquare$

<!--en:4ccf1fe5-->
Diễn đạt bằng lời, tốc độ biến thiên trung bình trên một khoảng luôn được hiện thực hóa thành tốc độ biến thiên tức thời tại một điểm nào đó bên trong khoảng ấy. Hai hệ quả sau sẽ xuất hiện lặp đi lặp lại trong suốt chương này:

<!--en:69e0c45d-->
1. *Nếu $f'>0$ trên một khoảng thì $f$ đồng biến ngặt trên khoảng đó.* Với mọi $x_1<x_2$ thuộc khoảng, :eqref:`eq_mdl-mvt` cho $f(x_2)-f(x_1)=f'(\xi)(x_2-x_1)>0$ tại một điểm $\xi$ nào đó nằm giữa hai điểm này. Hoàn toàn tương tự, $f'<0$ kéo theo $f$ nghịch biến ngặt, còn $f'=0$ kéo theo $f$ là hàm hằng.

<!--en:9db76619-->
2. *Nếu $f'<0$ trên $(x_0-\delta,x_0)$ và $f'>0$ trên $(x_0,x_0+\delta)$ với một $\delta>0$ nào đó, đồng thời $f$ liên tục tại $x_0$, thì $x_0$ là một điểm cực tiểu địa phương ngặt.* Áp dụng hệ quả thứ nhất cho từng phía cho thấy hàm $f$ giảm dần khi tiến vào $x_0$ từ bên trái và tăng dần khi rời khỏi điểm đó sang bên phải.

<!--en:c6869431-->
Quay lại hàm ví dụ xuyên suốt của chúng ta, $s'=\sigma>0$ tại mọi nơi, nên hàm softplus đồng biến ngặt trên toàn bộ $\mathbb R$.

<!--en:695cb818-->
## Hạ gradient một biến

<!--en:6d3aae13-->
### Bước cập nhật hạ gradient

<!--en:614f0fa7-->
Xấp xỉ tuyến tính dự đoán cách hàm $f$ phản ứng trước bất kỳ bước dịch chuyển nhỏ $\epsilon$ nào: $f(x+\epsilon)\approx f(x)+\epsilon f'(x)$. Để làm giảm giá trị $f$, chúng ta nên chọn $\epsilon$ mang dấu ngược với hệ số góc. Đặt $\epsilon=-\eta f'(x)$ với *kích thước bước* dương $\eta>0$, mô hình tuyến tính dự đoán độ biến thiên

<!--en:077e7236-->
luôn âm ngặt bất cứ khi nào $f'(x)\neq0$. Bất kể hệ số góc dương hay âm, bước đi ngược chiều hệ số góc luôn làm giảm giá trị của mô hình tuyến tính một lượng tỷ lệ thuận với bình phương hệ số góc (:numref:`fig_mdl-gd-step`).

<!--en:701cb6a7-->
![Một bước hạ gradient trên mặt lõm 1-D. Tại $x$, tiếp tuyến có hệ số góc $f'(x)$; bước $-\eta f'(x)$ dịch chuyển ngược chiều hệ số góc và đáp xuống $x - \eta f'(x)$ thấp hơn trên đường cong, với mức giảm xấp xỉ bậc nhất bằng $\eta f'(x)^2$.](../img/mdl-cal-gd-step.svg)

<!--en:14aca6f3-->
Lặp lại phép cập nhật này cho ta thuật toán **hạ gradient** một chiều:

<!--en:f2cd3b8b-->
Mỗi bước đi ngược chiều hệ số góc cục bộ, và quá trình lặp dừng lại tại một *điểm dừng*, nơi $f'(x_t)=0$. Trong mạng nơ-ron, từng tọa độ của phép cập nhật trọng số $w_i\leftarrow w_i-\eta\,\partial\ell/\partial w_i$ đều có dạng này, với mọi tọa độ được cập nhật đồng thời. Trên hàm mất mát logistic xuất phát từ $w=0$, hệ số góc là $\ell'(0)=-\tfrac12$, nên một bước có kích thước $\eta$ sẽ dịch chuyển trọng số một lượng $\epsilon=\eta/2$ và dự đoán mức giảm mất mát bằng $\eta/4$.

<!--en:cd600299-->
Hãy để ý một hạn chế lộ rõ của mô hình tuyến tính: độ biến thiên dự đoán $-\eta f'(x)^2$ luôn âm với mọi $\eta > 0$, dù lớn đến đâu đi nữa. Trên thực tế, một bước quá lớn có thể nhảy vọt qua điểm cực tiểu và đáp xuống vị trí còn cao hơn nơi xuất phát. Tiếp tuyến không thể cảnh báo ta về nguy cơ này vì nó không hề biết đường cong uốn như thế nào. Mặt lõm đơn giản nhất là $f(x)=x^2$ đã bộc lộ rõ nơi dự đoán tuyến tính sụp đổ.

<!--en:623fecc3-->
### Trường hợp hàm bậc hai

<!--en:78333258-->
Với $f(x)=x^2$, hệ số góc là $f'(x)=2x$, nên phép cập nhật hạ gradient rút gọn thành

<!--en:46b38a21-->
Mỗi bước đều nhân điểm lặp hiện tại với cùng một hệ số $1-2\eta$, cho nghiệm dạng đóng $x_t=(1-2\eta)^t x_0$. Do đó dãy điểm lặp hội tụ về điểm cực tiểu $x = 0$ khi và chỉ khi $|1 - 2\eta| < 1$, tức là $0 < \eta < 1$. Bên trong miền hội tụ này, $\eta$ nhỏ sẽ nhích đơn điệu về $0$, $\eta = \tfrac12$ nhảy trúng điểm cực tiểu chỉ sau một bước duy nhất, còn $\tfrac12 < \eta < 1$ sẽ vọt lố rồi dao động tắt dần vào trong. Ngay tại biên $\eta = 1$, các điểm lặp nảy qua lại mãi mãi giữa $+x_0$ và $-x_0$, còn khi $\eta > 1$ chúng phân kỳ ra vô cùng.

<!--en:86cb8db4-->
Chúng ta hãy chạy mười bước xuất phát từ $x_0=1$ với năm kích thước bước đại diện cho năm chế độ trên để quan sát các quỹ đạo song hành cùng nhau.

<!--en:e6f7804e-->
Các giá trị in ra khớp với lũy thừa dạng đóng $(1-2\eta)^{10}$: bước thận trọng $\eta=0.05$ mới chỉ nhích xuống tới $0.349$, bước $\eta=0.9$ đi dích dắc xuống $0.107$, bước $\eta=1$ quay trở lại đúng $1$, còn bước $\eta=1.1$ đã phân kỳ lên tới $6.19$. Lưu ý rằng ngưỡng ổn định $\eta=1$ đúng bằng $2/f''$, vì $f''\equiv2$ đối với hàm $x^2$. Như ta sẽ thấy trong :numref:`subsec_mdl-descent-lemma`, đây không phải là sự trùng hợp: bất kỳ cận trên $L$ nào của độ cong cũng cho ngưỡng kích thước bước an toàn $2/L$ đối với mọi hàm trơn.

<!--en:e257ac00-->
## Độ cong và chuỗi Taylor

<!--en:ac0ef235-->
Chúng ta có thể tin cậy xấp xỉ tuyến tính đến khoảng cách bao xa, và kích thước bước lớn đến đâu vẫn còn an toàn? Cả hai câu hỏi đều phụ thuộc vào tốc độ biến thiên của chính hệ số góc.

<!--en:85cfe629-->
### Đạo hàm bậc hai

<!--en:64e5738d-->
Vì bản thân $f'$ cũng là một hàm theo biến $x$, ta có thể lấy đạo hàm của nó thêm một lần nữa. Kết quả là *đạo hàm bậc hai*, ký hiệu $f''=\frac{d^2f}{dx^2}=\frac{d}{dx}\bigl(\frac{df}{dx}\bigr)$, dùng để đo tốc độ biến thiên của hệ số góc. Lặp lại quá trình này $n$ lần sẽ cho đạo hàm cấp $n$,

<!--en:43706672-->
Về mặt hình học, $f''>0$ nghĩa là hệ số góc đang tăng nên đồ thị uốn cong hướng lên như hình cái bát; còn $f''<0$ nghĩa là hệ số góc đang giảm nên đồ thị uốn cong hướng xuống như mái vòm. Tại một điểm dừng, dấu của đạo hàm bậc hai giúp phân biệt cực tiểu địa phương với cực đại địa phương.

<!--en:f6955fbe-->
**Mệnh đề (tiêu chuẩn đạo hàm bậc hai).** *Giả sử $f'(x_0)=0$ và $f''(x_0)$ tồn tại. Nếu $f''(x_0)>0$ thì $x_0$ là điểm cực tiểu địa phương ngặt; nếu $f''(x_0)<0$ thì đó là điểm cực đại địa phương ngặt.*

<!--en:181a40a8-->
**Chứng minh.** Vì $f'(x_0)=0$, định nghĩa của $f''(x_0)$ rút gọn thành $f''(x_0)=\lim_{\epsilon\to0}f'(x_0+\epsilon)/\epsilon$. Nếu giới hạn này dương thì thương số $f'(x_0+\epsilon)/\epsilon$ phải dương với mọi $\epsilon\neq0$ đủ nhỏ. Suy ra $f'(x_0+\epsilon)$ cùng dấu với $\epsilon$: mang dấu âm ngay phía bên trái $x_0$ và mang dấu dương ngay phía bên phải. Theo hệ quả thứ hai của định lý giá trị trung bình, $x_0$ là một điểm cực tiểu địa phương ngặt. Trường hợp $f''(x_0)<0$ được chứng minh hoàn toàn tương tự bằng cách đảo ngược tất cả các dấu. $\blacksquare$

<!--en:a3a17861-->
Hãy lưu ý nơi phần việc then chốt diễn ra trong chứng minh trên: để biến quy luật dấu cục bộ của $f'$ thành tính cực tiểu trên một khoảng, ta bắt buộc phải dùng định lý giá trị trung bình. Cũng cần lưu ý rằng tiêu chuẩn này chỉ chứng nhận tính chất trong một lân cận của $x_0$ chứ không phải trên toàn miền xác định. Khi chuyển sang không gian nhiều biến, dấu các trị riêng của ma trận đạo hàm bậc hai sẽ đóng đúng vai trò tương tự.

<!--en:62c75d6e-->
![Tiêu chuẩn đạo hàm bậc hai. Các hàng: $f''(0)>0$ (hình bát, cực tiểu), $f''(0)<0$ (hình vòm, cực đại) và $f''(0)=0$, nơi ba hàm $x^3$, $x^4$ và $-x^4$ có cùng $f'(0)=f''(0)=0$ nhưng lần lượt có điểm uốn, cực tiểu và cực đại tại $0$. Các cột: $f''$, $f'$, $f$.](../img/mdl-cal-second-derivative-1d.svg)

<!--en:e12571e4-->
Khi $f''(x_0)=0$ tại một điểm dừng, tiêu chuẩn trên không đưa ra kết luận (:numref:`fig_mdl-second-derivative-test`, hàng dưới): các hàm $x^3$, $x^4$ và $-x^4$ đều thỏa mãn $f'(0)=f''(0)=0$, nhưng điểm $0$ là điểm uốn của hàm thứ nhất, cực tiểu của hàm thứ hai và cực đại của hàm thứ ba; các đạo hàm cấp cao hơn sẽ quyết định bản chất của những điểm dừng phẳng như vậy.

<!--en:be472720-->
### Đa thức Taylor

<!--en:dc8cff66-->
Tiếp tuyến khớp giá trị và hệ số góc của hàm $f$ tại điểm gốc $x_0$. Để nắm bắt thêm cả độ uốn cong, ta có thể khớp một đường parabol. Một tam thức bậc hai tổng quát $q(x)=ax^2+bx+c$ có các đạo hàm

<!--en:817a7b36-->
nên độ cong của nó là hằng số $2a$. Khớp độ cong của hàm $f$ tại $x_0$ sẽ ấn định $a=f''(x_0)/2$, còn khớp giá trị và hệ số góc sẽ xác định $b$ và $c$. Đối với $f(x) = \sin(x)$, trong đó $\sin'=\cos$ và $\sin''=-\sin$, đường parabol khớp tốt nhất tại $x_0$ là

<!--en:9c1bdaba-->
Vì parabol này uốn theo đường cong sin, nó duy trì độ chính xác trên một khoảng rộng hơn hẳn so với tiếp tuyến (:numref:`fig_mdl-best-parabola`, được vẽ tại một điểm gốc có $\sin x_0\neq0$ để parabol có độ cong khác không).

<!--en:d2daa1d7-->
![Đường cong sin cùng hai mô hình cục bộ tại $x_0$: tiếp tuyến khớp giá trị và hệ số góc, trong khi parabol khớp tốt nhất khớp thêm cả độ cong nên giữ được độ chính xác trên một khoảng rộng hơn.](../img/mdl-cal-best-parabola.svg)

<!--en:e8260767-->
Đối với hàm ví dụ xuyên suốt tại $x_0=0$, các giá trị $s(0)=\log2$, $s'(0)=\tfrac12$ và $s''(0)=\tfrac14$ tạo nên parabol khớp tốt nhất là $\log2+\tfrac{x}{2}+\tfrac{x^2}{8}$. Hệ số bậc hai $\tfrac18$ chính là hằng số mà tỷ số $\text{gap}/\epsilon^2$ đã hội tụ tới đối với hàm mất mát logistic $\ell(w)=s(-w)$.

<!--en:810c233e-->
Cùng ý tưởng đó mở rộng được cho bậc $n$ bất kỳ. **Đa thức Taylor** bậc $n$ của hàm $f$ tại $x_0$ là

<!--en:461077b1-->
đây là đa thức duy nhất có bậc không quá $n$ mà giá trị cùng $n$ đạo hàm đầu tiên trùng với hàm $f$ tại $x_0$. Các giai thừa xuất hiện vì khi lấy đạo hàm biểu thức $(x-x_0)^i$ đúng $i$ lần tại $x_0$ ta thu được $i!$, trong khi mọi số hạng khác đều triệt tiêu. Theo ký hiệu này, $P_1$ là tiếp tuyến còn $P_2$ là parabol khớp tốt nhất. Với hàm $e^x$ tại $x_0=0$, nơi mọi đạo hàm đều bằng $1$, ta thu được $P_n(x)=\sum_{i=0}^n x^i/i!$, và mỗi số hạng mới giúp đa thức ôm sát đường cong hàm mũ thêm một quãng xa hơn tính từ gốc tọa độ. Để biết ta có thể tin cậy $P_n$ xa đến đâu và sai số của nó tăng nhanh thế nào khi vượt ra ngoài phạm vi đó, ta cần một công thức tường minh cho phần dư.

<!--en:3a895ef2-->
### Phần dư Lagrange

<!--en:d8f641d1-->
Định lý giá trị trung bình đem lại một công thức chính xác cho sai số của $P_n$, biểu diễn qua một điểm trong chưa biết duy nhất. Đây là kết quả trung tâm của mục này: cả bổ đề giảm lẫn tốc độ hội tụ bậc hai của phương pháp Newton đều suy ra trực tiếp từ trường hợp $n=1$ của nó.

<!--en:a737bd70-->
**Mệnh đề (phần dư Lagrange).** *Nếu hàm $f$ khả vi $(n+1)$ lần trên một khoảng mở chứa $x_0$ và $x$, với $x\neq x_0$, thì*

<!--en:c8c93c52-->
*tại một điểm $\xi$ nào đó nằm ngặt giữa $x_0$ và $x$. Lưu ý rằng trường hợp $n = 0$ cho lại đúng định lý giá trị trung bình, $f(x) = f(x_0) + f'(\xi)(x - x_0)$.*

<!--en:0dbffda6-->
**Chứng minh.** Bước khéo léo duy nhất là chọn đúng hàm phụ trợ; mọi việc sau đó chỉ là tính đạo hàm thông thường. Cố định $x$ và xem điểm gốc $t$ là biến số: với $t$ nằm giữa $x_0$ và $x$, ta định nghĩa

<!--en:9606649a-->
tức là sai số tại $x$ của đa thức Taylor đặt tâm tại $t$, trừ đi một số hạng mang đúng dạng mà ta kỳ vọng sai số đó sẽ nhận. Chọn hằng số $M$ sao cho $G(x_0)=0$. Phép chứng minh hoàn tất sau ba bước.

<!--en:96a69a50-->
Thứ nhất, hàm $G$ triệt tiêu tại cả hai đầu mút. Cách chọn $M$ bảo đảm $G(x_0)=0$, còn $G(x)=0$ vì mọi lũy thừa dương của $(x-t)$ đều bằng không tại $t=x$ và số hạng ứng với $k=0$ còn lại $f(x)-f(x)=0$. Do đó định lý Rolle bảo đảm tồn tại một điểm $\xi$ nằm ngặt giữa $x_0$ và $x$ sao cho $G'(\xi)=0$.

<!--en:b09aec8f-->
Thứ hai, lấy đạo hàm $G(t)$ theo biến $t$. Theo quy tắc tích, mỗi số hạng trong tổng với $k\geq1$ đóng góp

<!--en:664954c3-->
vào $G'(t)$, trong khi số hạng ứng với $k=0$ đóng góp $-f'(t)$. Các số hạng liền kề triệt tiêu nhau từng đôi một (tổng rút gọn dạng viễn vọng), chỉ để lại đạo hàm cấp cao nhất cùng đạo hàm của số hạng chứa $M$:

<!--en:b18a25d9-->
Thứ ba, tính giá trị tại $t=\xi$. Vì $\xi$ nằm ngặt giữa $x_0$ và $x$, ta có $(x-\xi)^n\neq0$, nên $G'(\xi)=0$ buộc $M=f^{(n+1)}(\xi)$. Thay giá trị này ngược lại vào đẳng thức $G(x_0)=0$ sẽ thu được :eqref:`eq_mdl-lagrange`. $\blacksquare$

<!--en:0c4020b7-->
Phần dư trông giống hệt số hạng tiếp theo của đa thức Taylor, chỉ khác ở chỗ đạo hàm cấp $(n+1)$ được tính tại một điểm trong chưa biết $\xi$ thay vì tại $x_0$. Bất cứ khi nào $f^{(n+1)}$ bị chặn quanh $x_0$, sai số sẽ tỷ lệ theo $|x-x_0|^{n+1}$: mỗi đạo hàm được khớp thêm sẽ nâng bậc chính xác lên một đơn vị.

<!--en:2854117f-->
Ta hãy kiểm nghiệm điều này trên hàm ví dụ xuyên suốt. Với hàm softplus, đạo hàm cấp ba $s'''=\sigma(1-\sigma)(1-2\sigma)$ triệt tiêu tại $0$ và $s''''(0)=-\tfrac18$, cho đa thức bậc bốn

<!--en:9b5ef4e3-->
Tại $x=0.5$, đa thức này nhận giá trị $0.974072$ so với giá trị thực $s(0.5)=0.974077$, tức sai số chỉ là $5\times10^{-6}$. Thực ra sai số này còn nhỏ hơn cả ước lượng cỡ $x^5$, bởi $s(x)-\tfrac{x}{2}=\log\bigl(2\cosh\tfrac{x}{2}\bigr)$ là một hàm chẵn nên mọi số hạng bậc lẻ cao hơn đều triệt tiêu và số hạng khác không kế tiếp thuộc bậc sáu. Số hạng bậc bốn đó cũng giải thích vì sao đoạn mã trước đây in ra $0.1249$ thay vì $0.1250$ tại $\epsilon=0.1$: khi ấy ta đang quan sát giá trị $\tfrac18-\tfrac{\epsilon^2}{192}=0.12495$.

<!--en:76b8aaa6-->
Ta có thể kiểm tra trực tiếp quy luật tỷ lệ $h^{n+1}$ bằng mã lệnh. Nếu sai số trường hợp xấu nhất của $P_n$ trên cửa sổ $|x|\le h$ biến thiên theo $h^{n+1}$, thì chia đôi $h$ sẽ chia sai số cực đại cho $2^{n+1}$: chia cho $4$ đối với tiếp tuyến, cho $8$ đối với parabol và cho $16$ đối với đa thức bậc ba. Hãy kiểm chứng dự đoán này trên hàm $e^x$ tại $x_0=0$.

<!--en:be6252a3-->
Các tỷ số đo được quả thực nằm sát $4$, $8$ và $16$, còn trên đồ thị log–log ba đường cong sai số hiện lên thành các đường thẳng có hệ số góc $2$, $3$ và $4$, khớp đúng với $n+1$. Các tỷ số hơi vượt nhẹ giá trị lý thuyết trên những cửa sổ rộng hơn vì thừa số $e^{\xi}$ trong phần dư nhận giá trị lớn hơn ở đó.

<!--en:7aaf925c-->
Phần dư Lagrange cũng trả lời câu hỏi khi nào chuỗi Taylor vô hạn tái tạo đúng bản thân hàm số. Với hàm $e^x$, mọi đạo hàm đều bằng $e^x$, nên :eqref:`eq_mdl-lagrange` quanh $x_0=0$ cho ta

<!--en:5449b527-->
Với bất kỳ giá trị $x$ cố định nào, vế phải tiến về không khi $n\to\infty$ vì giai thừa về sau tăng nhanh hơn lũy thừa. Suy ra

<!--en:bb1df70a-->
trên toàn bộ $\mathbb R$. Tuy nhiên cần thận trọng: việc có vô số đạo hàm không bảo đảm rằng một hàm số sẽ bằng chuỗi Taylor của nó. Với hàm $f(x) = e^{-1/x^2}$ (mở rộng bởi $f(0) = 0$), mọi đạo hàm ở mọi cấp đều triệt tiêu tại $0$, nên chuỗi Taylor của nó tại gốc tọa độ đồng nhất bằng không và chỉ trùng với $f$ tại duy nhất điểm $x=0$ (:numref:`fig_mdl-smooth-not-analytic`). May mắn thay, không có kết quả nào về sau của ta phụ thuộc vào chuỗi vô hạn: ta chỉ làm việc hoàn toàn với các đa thức Taylor hữu hạn $P_n$, mà sai số đã được :eqref:`eq_mdl-lagrange` chặn trực tiếp.

<!--en:4f2faf4a-->
![Hàm trơn $f(x) = e^{-1/x^2}$ có mọi đạo hàm bằng số không tại gốc tọa độ, nên chuỗi Taylor của nó tại đó đồng nhất bằng không. Chuỗi hội tụ tại mọi nơi nhưng chỉ trùng với $f$ tại $x = 0$: tính trơn không kéo theo tính giải tích.](../img/mdl-cal-smooth-not-analytic.svg)

<!--en:66f81886-->
### Bổ đề giảm

<!--en:e4631a26-->
Liệu một cận trên của độ cong có bảo đảm rằng hạ gradient sẽ làm giảm giá trị của bất kỳ hàm trơn nào, giống hệt như với $x^2$ hay không? Phần dư Lagrange với $n=1$ trả lời là có. Trong tất cả các kết quả của mục này, đây là kết quả được lý thuyết tối ưu hóa sử dụng nhiều nhất.

<!--en:814e3ddb-->
**Mệnh đề (bổ đề giảm).** *Giả sử hàm $f$ khả vi hai lần trên một khoảng mở $I$ chứa $x$ và $x-\eta f'(x)$, thỏa mãn $|f''|\le L$ trên $I$. Khi đó*

<!--en:32e8fa39-->
*Đặc biệt, giá trị $f$ giảm ngặt bất cứ khi nào $0 < \eta < 2/L$ và $f'(x) \neq 0$, đồng thời mức giảm được bảo đảm đạt cực đại tại $\eta = 1/L$, với giá trị bằng $f'(x)^2/(2L)$.*

<!--en:990c587d-->
**Chứng minh.** Với bước dịch chuyển $u$ bất kỳ, phần dư Lagrange ứng với $n=1$ cho $f(x+u)=f(x)+f'(x)u+\tfrac12f''(\xi)u^2\le f(x)+f'(x)u+\tfrac L2u^2$. Đặt $u=-\eta f'(x)$ biến vế phải thành $f(x)-\eta(1-L\eta/2)f'(x)^2$. Thừa số $1-L\eta/2$ dương mỗi khi $\eta<2/L$, và tam thức bậc hai $\eta(1-L\eta/2)$ đạt giá trị lớn nhất tại $\eta=1/L$. $\blacksquare$

<!--en:851c6b1b-->
Về mặt hình học, bổ đề thay độ cong cục bộ chưa biết $f''(\xi)$ bằng cận xấu nhất $L$. Hàm bậc hai thu được $f(x)+f'(x)u+\tfrac L2u^2$ đóng vai trò một parabol chặn trên tiếp xúc với $f$ tại $x$ và nằm phía trên đồ thị của nó trên toàn khoảng $I$. Bước $\eta=1/L$ đơn giản là nhảy thẳng tới điểm cực tiểu chính xác của parabol trần này (:numref:`fig_mdl-descent-lemma`). Bất đẳng thức chặn này là công cụ chủ lực của tối ưu hóa trơn :cite:`Nesterov.2018`. Thực tế, nó thậm chí không cần đến đạo hàm bậc hai: kết quả vẫn đúng bất cứ khi nào $f'$ thỏa mãn điều kiện *$L$-Lipschitz*, nghĩa là hệ số góc tại hai điểm bất kỳ chênh nhau không quá $L$ lần khoảng cách giữa chúng, $|f'(u)-f'(v)|\le L|u-v|$. Đó là dạng được dùng trong tối ưu hóa nhiều biến (:numref:`sec_mdl-gradient-based-optimization`), và :exref:`ex_mdl-single-variable-calculus-logistic-smoothness` sẽ chứng minh điều này cho trường hợp một biến.

<!--en:129d3cee-->
![Khi $|f''|\le L$, biểu thức $f(x) + f'(x)u + \frac{L}{2}u^2$ là một cận trên bậc hai theo bước $u$ có giá trị bằng $f$ tại điểm gốc. Bước gradient với $\eta = 1/L$ cực tiểu hóa cận trên này và bảo đảm mức giảm ít nhất là $\frac{1}{2L}f'(x)^2$. Ở đây $f(x) = \sin(2x)$ với $L = 4$, và mức giảm thực tế vượt xa mức bảo đảm trong trường hợp xấu nhất.](../img/mdl-cal-descent-lemma.svg)

<!--en:e076e487-->
Ta hãy kiểm tra bổ đề trên hai hàm quen thuộc. Với hàm $x^2$, ta có $L=2$, nên $2/L=1$ khôi phục đúng ngưỡng ổn định chính xác đã tìm thấy từ nghiệm dạng đóng. Với hàm mất mát logistic, $\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)\le\tfrac14$ và đạt dấu bằng tại $w=0$, nên $L=\tfrac14$ và mọi kích thước bước $\eta<8$ đều được bảo đảm làm giảm $\ell$ từ bất kỳ trọng số khởi tạo nào. Xuất phát từ $w=0$ với $\eta=1$ sẽ dịch chuyển tới $w_1=0.5$: cận trên bảo đảm mức mất mát không vượt quá $0.693147-(1-\tfrac18)\cdot\tfrac14=0.4744$, còn giá trị thực tế là $\ell(0.5)=0.4741$. Cận này gần như chặt ở đây vì độ cong vẫn nằm sát mức cực đại $L$ trên bước ngắn đó. Với bước lớn hơn $\eta=4=1/L$, cận trên cam kết mức $0.1931$ trong khi mất mát thực tế giảm sâu xuống tận $\ell(2)=0.1269$: càng xa gốc tọa độ thì độ cong càng duỗi phẳng, nên đường cong hạ xuống còn thấp hơn nhiều so với dự đoán từ parabol trần trường hợp xấu nhất.

<!--en:af725eeb-->
### Phương pháp Newton

<!--en:9995d277-->
Bổ đề giảm xây dựng mô hình bậc hai từ độ cong trường hợp xấu nhất toàn cục $L$. Nếu thay vào đó ta sử dụng độ cong cục bộ thực tế $f''(x_t)$ tại điểm lặp hiện tại, ta sẽ thu được một bước nhảy cực tiểu hóa bất kỳ hàm bậc hai nào chỉ sau một lần cập nhật. Mô hình cục bộ tại $x_t$ chính là đa thức Taylor bậc hai $P_2$,

<!--en:8ed9abca-->
Bất cứ khi nào $f''(x_t)>0$, đường parabol này mở hướng lên trên và có điểm cực tiểu duy nhất. Đặt $q'(x) = f'(x_t) + f''(x_t)(x - x_t) = 0$ rồi giải theo $x$ sẽ cho công thức cập nhật của **phương pháp Newton**:

<!--en:7326a227-->
Đây là một bước gradient với kích thước bước cục bộ thích nghi $1/f''(x_t)$, và trên bất kỳ parabol mở lên nào nó cũng đáp trúng điểm cực tiểu chính xác chỉ sau một bước. :numref:`fig_mdl-newton-step` minh họa một bước cập nhật trên hàm $f(x)=x^4/4-x$ có điểm cực tiểu tại $x^\star=1$. Tại $x_t=2$, ta có $f(2)=2$, $f'(2)=7$ và $f''(2)=12$, nên điểm cực tiểu của parabol nằm tại $x_{t+1}=2-7/12=1.4167$.

<!--en:4d0e4fda-->
![Một bước Newton trên hàm $f(x)=x^4/4-x$ xuất phát từ $x_t=2$. Parabol $q$ khớp giá trị, hệ số góc và độ cong của hàm $f$ tại $x_t$; điểm cực tiểu của nó là điểm lặp kế tiếp $x_{t+1}=x_t-f'(x_t)/f''(x_t)=2-7/12$, tiến gần hơn tới điểm cực tiểu thực $x^\star=1$.](../img/mdl-cal-newton-step.svg)

<!--en:d72c84d8-->
Ta hãy xem phương pháp Newton hội tụ nhanh đến mức nào trên hàm $x^4/4-x$ khi xuất phát từ $x_0=2$, đồng thời thử nghiệm chuyện gì xảy ra trên hàm thứ hai là $x\arctan x-\tfrac12\log(1+x^2)$ khi khởi tạo từ $x_0=1.4$ và $x_0=1.3$. Ta sẽ phân tích ví dụ thứ hai ngay sau khi quan sát các con số.

<!--en:118f3835-->
Trên hàm $x^4/4-x$, sai số lao dốc qua các mức $1.0$, $0.42$, $0.11$, $1.1\times10^{-2}$, $1.1\times10^{-4}$ và $1.2\times10^{-8}$: một khi đã ở gần điểm cực tiểu, mỗi bước đều bình phương sai số của bước trước và làm tăng gấp đôi xấp xỉ số chữ số chính xác. Ngược lại, hạ gradient trên hàm $x^2$ chỉ co sai số theo một hệ số không đổi $|1-2\eta|$ sau mỗi bước, tức chỉ thu thêm một số lượng cố định chữ số chính xác ở mỗi vòng lặp.

<!--en:21994308-->
Phần dư Lagrange giải thích vì sao sai số lại được bình phương. Gọi $x^\star$ là một điểm dừng và đặt $e_t=x_t-x^\star$ là sai số ở bước $t$. Áp dụng :eqref:`eq_mdl-lagrange` với $n=1$ cho đạo hàm $f'$ quanh điểm gốc $x_t$ rồi tính tại $x^\star$ cho ta $0=f'(x_t)-f''(x_t)\,e_t+\tfrac12f'''(\xi_t)\,e_t^2$. Chia hai vế cho $f''(x_t)\neq0$ và thay công thức cập nhật Newton :eqref:`eq_mdl-newton` vào, ta còn lại

<!--en:40852cc7-->
với một điểm $\xi_t$ nào đó nằm giữa $x_t$ và $x^\star$, miễn là hàm $f$ khả vi ba lần. Đối với hàm $x^4/4-x$, hệ số đứng trước hội tụ về $f'''(1)/(2f''(1))=6/(2\cdot3)=1$, và các sai số in ra quả thực cho tỷ số $e_{t+1}/e_t^2\approx0.42$, $0.64$, $0.87$ và $0.99$. Định lý tổng quát cho trường hợp nhiều biến, khẳng định tốc độ hội tụ bậc hai từ mọi điểm khởi tạo đủ gần một điểm cực tiểu có độ cong dương, sẽ xuất hiện trong :numref:`sec_mdl-curvature-methods`.

<!--en:bdfb2ead-->
Điều kiện rào đón "đủ gần" ấy là tối quan trọng, ngay cả đối với một hàm lồi ngặt. Xét hàm $f(x)=x\arctan x-\tfrac12\log(1+x^2)$ có $f'(x)=\arctan x$ và $f''(x)=1/(1+x^2)>0$, nên đây là hàm lồi ngặt với điểm cực tiểu toàn cục duy nhất tại $0$. Khi xuất phát từ $x_0=1.4$, vòng lặp thứ hai ở trên in ra $-1.41, 1.45, -1.55, 1.85, -2.89, 8.71$: phương pháp Newton phân kỳ dữ dội. Chỉ cần xuất phát gần hơn một chút tại $x_0=1.3$, thuật toán lại hội tụ êm ả ($-1.16$, $0.86$, $-0.37$, $0.03$, …), với ngưỡng ranh giới giữa hội tụ và phân kỳ nằm quanh $x_0\approx1.39$.

<!--en:bc982c8c-->
Đường parabol cục bộ lý giải điều gì đã trục trặc. Khi ở xa gốc tọa độ, độ cong $1/(1+x^2)$ trở nên rất nhỏ, khiến parabol xấp xỉ $q$ gần như phẳng bẹt và đẩy điểm cực tiểu của nó vọt ra rất xa quá bên kia $x^\star$. Cách khắc phục tiêu chuẩn là thu nhỏ bước nhảy theo một hệ số được chọn sao cho giá trị $f$ thực sự giảm xuống, một kỹ thuật gọi là *giảm chấn*. Ta sẽ xây dựng các bước Newton có giảm chấn và khảo sát chi phí tính toán chúng trong không gian nhiều chiều ở :numref:`subsec_mdl-why-not-newton`.

<!--en:355856d9-->
## Điểm không khả vi

<!--en:78ec9c2c-->
Mọi mạng dùng $\mathrm{ReLU}$ đều chứa đầy các điểm gãy góc: hàm $\mathrm{ReLU}(x)=\max(0,x)$ không có đạo hàm tại $0$. Thế nhưng lan truyền ngược vẫn trả về một con số tại đó. Nó chọn con số nào, và theo nghĩa nào thì con số ấy là một hệ số góc hợp lệ?

<!--en:65a5eb8f-->
### Đạo hàm một phía

<!--en:c941889c-->
Tỷ sai phân :eqref:`eq_mdl-der_def` phơi bày vấn đề ngay lập tức. Với hàm $f(x) = |x|$ tại $x = 0$,

<!--en:66f0f691-->
Thương số này là hằng số ở mỗi phía của điểm $0$, nhưng hai hằng số đó không khớp nhau. Khi tiến lại từ bên phải, đồ thị đi lên với hệ số góc $+1$; khi tiến lại từ bên trái, đồ thị đi xuống với hệ số góc $-1$. Hai giới hạn này là các **đạo hàm một phía**, $f'_+(0) = +1$ và $f'_-(0) = -1$, và đạo hàm thông thường chỉ tồn tại khi cả hai bằng nhau. Phép tính tương tự cho hàm $\mathrm{ReLU}$ tại $0$ cho $f'_-(0) = 0$ ở nhánh phẳng bên trái và $f'_+(0) = 1$ ở bên phải. Không tồn tại hệ số góc tiếp tuyến tại các điểm gãy góc này, nhưng bộ máy vi phân tự động vẫn bắt buộc phải trả về một con số. Hãy kiểm tra xem vi phân tự động thực sự trả về giá trị nào.

<!--en:be3cabe4-->
Đối với $\mathrm{ReLU}'(0)$, autograd trả về $0$, tức hệ số góc phía bên trái. Đối với $\frac{d}{dx}|x|$ tại $0$, nó trả về một giá trị cố định được chọn theo quy ước.

<!--en:f5dcc217-->
Tại đây chương trình trả về $0$, tuân theo quy ước $\operatorname{sign}(0)=0$.

<!--en:58bdab3b-->
JAX trả về $1$, tức hệ số góc phía bên phải.

<!--en:d09bfb56-->
### Dưới gradient và điều kiện tối ưu

<!--en:be926880-->
Mặc dù một điểm gãy góc không có tiếp tuyến duy nhất, nó lại có cả một họ đường thẳng đi qua điểm góc đó mà không bao giờ vượt lên phía trên đồ thị. Đối với một hàm *lồi*, tức hàm mà mọi dây cung đều nằm trên hoặc trùng với đồ thị của nó (:numref:`sec_mdl-convexity`), các đường thẳng nâng đỡ này sẽ đảm nhận vai trò của tiếp tuyến. Một số $g$ được gọi là **dưới gradient** của hàm lồi $f$ tại điểm $x$ nếu

<!--en:cda96e2a-->
nghĩa là đường thẳng đi qua $(x, f(x))$ với hệ số góc $g$ luôn nằm từ đồ thị của $f$ trở xuống tại mọi nơi. Tập hợp tất cả các dưới gradient tại $x$ được gọi là **dưới vi phân**, ký hiệu $\partial f(x)$ :cite:`Rockafellar.1970`. Tại bất kỳ điểm nào mà hàm $f$ khả vi, tập $\partial f(x)$ chỉ gồm một phần tử duy nhất là $f'(x)$. Tại một điểm gãy góc, nó mở rộng thành đoạn đóng nằm giữa hai đạo hàm một phía, tương ứng với chùm đường thẳng nâng đỡ trong :numref:`fig_mdl-relu-corner`:

<!--en:134d1b8e-->
Mọi giá trị mà autograd trả về ở trên đều nằm bên trong đoạn tương ứng.

<!--en:8049d886-->
![Hai điểm gãy góc và dưới vi phân của chúng: chùm đường thẳng nâng đỡ đi qua gốc tọa độ của hàm $|x|$ (trái) và của hàm $\mathrm{ReLU}$ (phải), với hệ số góc quét qua tập $\partial|x|(0)$ và tập $\partial\,\mathrm{ReLU}(0)$ tương ứng. Ngoài mỗi điểm góc chỉ có một tiếp tuyến duy nhất nên dưới vi phân thu gọn về đạo hàm thông thường.](../img/mdl-cal-relu-corner.svg)

<!--en:24482ece-->
Hàm ví dụ xuyên suốt của chúng ta cho thấy một cách trực quan đoạn giá trị này xuất phát từ đâu. Hàm softplus làm sắc $\mathrm{softplus}_\beta(x)=\tfrac1\beta s(\beta x)$ hội tụ về $\mathrm{ReLU}(x)$ khi $\beta\to\infty$, và đạo hàm của nó là $\sigma(\beta x)$ (:numref:`fig_mdl-softplus-relu`). Tại $x=\pm0.1$, hệ số góc nhận giá trị $0.40$ và $0.60$ khi $\beta=4$, rồi vát sắc thành $0.17$ và $0.83$ khi $\beta=16$. Dưới vi phân $[0,1]$ chính là tập hợp các hệ số góc mà những xấp xỉ trơn này tiến tới khi cho $\beta\to\infty$ và $x\to0$ đồng thời.

<!--en:340448b2-->
![Làm trơn điểm gãy góc. Trái: hàm $\mathrm{softplus}_\beta(x)=\frac1\beta\log(1+e^{\beta x})$ tiến dần về $\mathrm{ReLU}$ khi $\beta$ tăng. Phải: hệ số góc $\sigma(\beta x)$ của nó dốc dần thành bước nhảy từ $0$ lên $1$; gần $x=0$, hệ số góc của các hàm lân cận trơn lấp đầy đoạn $[0,1]$, chính là dưới vi phân của $\mathrm{ReLU}$ tại điểm góc.](../img/mdl-cal-softplus-relu.svg)

<!--en:ad5bda0b-->
Dưới gradient cũng mang lại một tiêu chuẩn tối ưu gọn gàng. Đặt $g=0$ vào :eqref:`eq_mdl-subgrad` cho ta $f(y)\ge f(x)$ với mọi $y$, nên điểm $x$ là điểm cực tiểu toàn cục của hàm lồi $f$ khi và chỉ khi

<!--en:165cda7d-->
Cả hai chiều của phép tương đương đều suy ra tức thì chỉ từ một dòng đó. Đối với hàm $|x|$, quan hệ thuộc $0 \in [-1,1]$ chứng nhận gốc tọa độ là điểm cực tiểu toàn cục dù tại đó không tồn tại đạo hàm. Ngược lại, nếu không có tính lồi thì $f'(x)=0$ chỉ là điều kiện cần (bổ đề Fermat): hàm $x^3$ thỏa mãn $f'(0)=0$ nhưng không hề có cực tiểu.

<!--en:918a5c38-->
Chúng ta sẽ mở rộng dưới gradient sang trường hợp nhiều biến trong :numref:`sec_mdl-convexity`, nhưng có một lưu ý quan trọng cần nêu ngay tại đây: khác với bước đi theo gradient thực sự, một bước đi theo dưới gradient không được bảo đảm sẽ làm giảm hàm mục tiêu. Ngay tại điểm cực tiểu của $|x|$, số $g = \tfrac12$ là một dưới gradient hợp lệ, thế nhưng bước tới $x=-\eta/2$ thực chất lại làm tăng $|x|$. Vì lẽ đó, các phương pháp dưới gradient hội tụ nhờ giảm dần kích thước bước thay vì bảo đảm tiến bộ ở từng bước riêng lẻ :cite:`Nesterov.2018`.

<!--en:ccdc6f82-->
### Điểm gãy trong mạng nơ-ron

<!--en:b48aa6cb-->
Mỗi điểm gãy trong mạng nơ-ron đều bắt nguồn từ một khối thành phần lồi đơn giản như $|x|$, $\mathrm{ReLU}$ hoặc hàm mất mát bản lề. Tại điểm gãy, autograd chọn cố định một phần tử thuộc dưới vi phân của khối đó (ví dụ $\mathrm{ReLU}'(0)=0$) rồi lan truyền nó qua phép hợp hàm bao quanh bằng quy tắc dây chuyền. Đáng tiếc là việc ghép nối các dưới gradient hợp lệ của từng thành phần riêng lẻ lại có thể tạo ra một con số không hề là dưới gradient của hàm hợp. Phản ví dụ đơn giản nhất là hàm đồng nhất được viết theo lối vòng vo:

<!--en:cc1d3d46-->
Vì $\varphi(x)=x$ tại mọi nơi, hệ số góc thực duy nhất của nó tại $0$ bằng $1$. Thế nhưng áp dụng máy móc quy tắc dây chuyền lại cho $\varphi'(x) = \mathrm{ReLU}'(x) + \mathrm{ReLU}'(-x)$, biểu thức này bằng $1$ tại mọi điểm ngoại trừ $x=0$, nơi quy ước $\mathrm{ReLU}'(0)=0$ trả về $0 + 0 = 0$. Ta hãy kiểm chứng rằng vi phân tự động thực sự làm đúng như vậy.

<!--en:f156c889-->
Đúng như dự đoán, autograd báo cáo hệ số góc bằng $0$ cho hàm đồng nhất.

<!--en:83908fe4-->
Để kích hoạt một sai lệch như vậy, giá trị tiền kích hoạt phải rơi trúng điểm $0$ một cách chính xác. Trong số học thực chính xác, khi dữ liệu và trọng số khởi tạo được lấy mẫu từ các phân phối liên tục, biến cố này xảy ra với xác suất bằng không tại bất kỳ bước cố định nào. Tuy nhiên, trong số học dấu phẩy động hữu hạn, các giá trị đúng bằng 0 vẫn xuất hiện. :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` đã đo tần suất xảy ra hiện tượng này trên một mạng có các tầng kết nối đầy đủ cỡ nhỏ. Chúng ta trích dẫn số liệu từ bản đính chính năm 2023 của nhóm tác giả (phiên bản arXiv đã hiệu đính của bài báo), trong đó sửa một lỗi lập trình trong các thí nghiệm đã công bố và đảo ngược một số kết luận ban đầu. Lan truyền ngược dùng $\mathrm{ReLU}'(0)=0$ và dùng $\mathrm{ReLU}'(0)=1$ tạo ra gradient khác nhau trên ít nhất một minibatch ở mọi lần khởi tạo với độ chính xác 16-bit, ở gần một nửa số lần khởi tạo với độ chính xác 32-bit và không xảy ra lần nào với độ chính xác 64-bit.

<!--en:6a637d3a-->
Những khác biệt đó có ảnh hưởng đến quá trình huấn luyện hay không lại là một câu hỏi riêng, và câu trả lời rất đáng yên tâm: trên thực tế hầu như không ảnh hưởng gì cả. Trong số học 32-bit, chỉ vài minibatch trong một triệu minibatch bị tác động, và ngay cả trên những minibatch đó hai gradient cũng chỉ lệch nhau một lượng tương đối khoảng $10^{-3}$. Trong các thí nghiệm đã hiệu đính, mọi cách chọn $\mathrm{ReLU}'(0)$ trong đoạn $[0,1]$ đều cho mất mát huấn luyện và độ chính xác kiểm tra gần như giống hệt nhau; việc huấn luyện chỉ suy giảm trước những lựa chọn cực đoan như $\mathrm{ReLU}'(0)=10^4$, và ngay cả khi đó chuẩn hóa theo batch cùng bộ tối ưu hóa Adam vẫn chế ngự được chúng. Vì vậy, quy ước tại điểm gãy đúng là nguồn gốc thực sự gây ra những khác biệt số nhỏ giữa các lần chạy, nhưng hoàn toàn vô hại. :exref:`ex_mdl-single-variable-calculus-chained-subgradients` sẽ khảo sát hành vi này ở quy mô nhỏ.

<!--en:bb2fdc59-->
Mọi nội dung trong mục này mới chỉ xét một trọng số vô hướng duy nhất. Một mạng nơ-ron có hàng triệu trọng số cùng dịch chuyển đồng thời: hướng kết hợp nào làm giảm mất mát và độ cong mang ý nghĩa gì trong không gian nhiều chiều sẽ là chủ đề của :numref:`sec_mdl-multivariable_calculus`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:85f1e1aa-->
Đạo hàm $f'(x)$ là hệ số góc của xấp xỉ tuyến tính $f(x+\epsilon)=f(x)+\epsilon f'(x)+o(\epsilon)$. Được chứng minh trực tiếp từ xấp xỉ này, các quy tắc tổng, tích và dây chuyền cho phép ta tính đạo hàm mọi hàm hợp xây dựng từ một bảng ngắn các hàm sơ cấp, chẳng hạn $s'=\sigma$ đối với hàm softplus. Để đi từ hệ số góc tại từng điểm riêng lẻ đến các bảo đảm trên toàn khoảng, chúng ta dựa vào định lý giá trị trung bình và mở rộng bậc cao của nó là phần dư Lagrange, công cụ chặn sai số của đa thức Taylor bậc $n$ bởi một bội của $|x-x_0|^{n+1}$ bất cứ khi nào $f^{(n+1)}$ bị chặn.

<!--en:967cdbf6-->
Khi áp dụng ở bậc $n=1$, phần dư Lagrange cho ta bổ đề giảm: nếu $|f''|\le L$ trên khoảng bước nhảy và $f'(x)\neq0$, mọi bước gradient với $0<\eta<2/L$ đều làm giảm ngặt giá trị $f$. Thay cận toàn cục $L$ bằng độ cong cục bộ $f''(x_t)$ sẽ dẫn tới bước Newton $-f'/f''$, giúp bình phương sai số khi ở gần điểm cực tiểu có $f''>0$ nhưng có thể phân kỳ khi ở xa điểm đó, ngay cả trên hàm lồi ngặt. Cuối cùng, tại các điểm gãy góc không khả vi của hàm lồi, dưới vi phân $\partial f(x)$ thay thế cho đạo hàm và điều kiện $0\in\partial f(x)$ đặc trưng cho cực tiểu toàn cục; autograd chọn cố định một phần tử tại mỗi điểm gãy, và dù việc ghép nối các lựa chọn ấy theo dây chuyền có thể không sinh ra dưới gradient thực sự trong số học dấu phẩy động, tác động lên quá trình huấn luyện là không đáng kể.

<!--en:2294243a-->
## Bài tập

<!--en:f54af9d8-->
1. **Độ trơn của hàm mất mát logistic.** Bổ đề giảm :eqref:`eq_mdl-descent` đòi hỏi một cận trên $L$ của độ cong.
    1. Hãy dùng định lý giá trị trung bình :eqref:`eq_mdl-mvt` để chứng minh rằng nếu $|f''| \le L$ trên một khoảng thì $f'$ thỏa mãn điều kiện $L$-Lipschitz trên khoảng đó. Ngược lại, hãy chứng minh từ định nghĩa :eqref:`eq_mdl-der_def` rằng một hàm $f$ khả vi hai lần có đạo hàm $f'$ thỏa mãn $L$-Lipschitz sẽ thỏa mãn $|f''| \le L$.
    1. Hồi quy logistic với một trọng số $w$, các đầu vào $a_i \in \mathbb{R}$ và các nhãn $y_i \in \{-1, 1\}$ cực tiểu hóa

       $$\ell(w) = \frac{1}{n}\sum_{i=1}^{n} \log\bigl(1 + e^{-y_i a_i w}\bigr).$$

       Hãy biểu diễn $\ell''$ theo $\sigma$. Hãy tìm hằng số $L$ nhỏ nhất để $\ell'$ thỏa mãn $L$-Lipschitz trên toàn bộ $\mathbb{R}$, cùng các kích thước bước mà :eqref:`eq_mdl-descent` bảo đảm làm giảm hàm mất mát từ mọi điểm khởi tạo.
    1. Hãy chứng minh bổ đề giảm khi hàm $f$ chỉ khả vi một lần và $f'$ thỏa mãn $L$-Lipschitz trên khoảng của bước nhảy. Với $u=-\eta f'(x)$, đặt $\psi(t)=f(x+tu)-f(x)-tf'(x)u-\tfrac L2t^2u^2$. Hãy chỉ ra rằng $\psi(0)=0$ và $\psi'(t)=u\,\bigl(f'(x+tu)-f'(x)\bigr)-Ltu^2\le0$ với mọi $t\in[0,1]$, từ đó kết luận $\psi(1)\le0$ nhờ định lý giá trị trung bình. Đây là dạng bổ đề được lý thuyết tối ưu hóa sử dụng cho hàm nhiều biến.
   :exlabel:`ex_mdl-single-variable-calculus-logistic-smoothness`

<!--en:3385ce11-->
1. **Cực trị của entropy.** Entropy nhị phân của một đồng xu xuất hiện mặt ngửa với xác suất $p$ là

   $$H(p) = -p\log p - (1-p)\log(1-p), \qquad 0 < p < 1.$$

    1. Hãy tìm giá trị nhỏ nhất của hàm $f(x) = x\log x$ trên miền $x \ge 0$, trong đó $f(0) = 0$ là giá trị giới hạn. Vì sao điểm cực tiểu không nằm tại biên $x = 0$?
    1. Hãy chứng minh rằng $H'(p) = -\log\frac{p}{1-p}$, tức đối số của hàm logit tại $p$. Hãy xác định điểm dừng của $H$ và phân loại điểm đó bằng tiêu chuẩn đạo hàm bậc hai.
    1. Hãy tìm giới hạn của $H'(p)$ khi $p \to 0$. Sau đó tham số hóa đồng xu bằng logit $z$ của nó sao cho $p = \sigma(z)$, rồi tính $\frac{d}{dz}H(\sigma(z))$. Trong hai cách tham số hóa trên, ở cách nào thì hệ số góc của $H$ thỏa mãn Lipschitz trên toàn miền xác định để :eqref:`eq_mdl-descent` chứng nhận được một kích thước bước hạ gradient chung trên $-H$ cho mọi điểm khởi tạo?

<!--en:213fb566-->
1. **Phương pháp Newton tại điểm cực tiểu suy biến.** Với $p > 1$, hàm số $f_p(x) = |x|^p/p$ là hàm lồi có điểm cực tiểu duy nhất tại $x = 0$.
    1. Hãy chứng minh rằng $f_p$ khả vi tại mọi nơi, kể cả tại $0$, với $f_p'(x) = \operatorname{sign}(x)\,|x|^{p-1}$, đồng thời tính $f_p''(x)$ với $x \neq 0$. Với những giá trị $p$ nào thì $f_p''(0)$ tồn tại, và giá trị của nó bằng bao nhiêu?
    1. Hãy chứng minh rằng phương pháp Newton :eqref:`eq_mdl-newton` ánh xạ mọi điểm $x_t \neq 0$ sang $x_{t+1} = \frac{p-2}{p-1}\,x_t$. Với những giá trị $p$ nào thì quá trình lặp hội tụ? Khi $p = 4$, tốc độ hội tụ nhanh như thế nào?
    1. Giả thiết nào trong mệnh đề hội tụ cục bộ ở :numref:`subsec_mdl-newton` bị vi phạm khi $p = 4/3$, và giả thiết nào bị vi phạm khi $p = 4$?
    1. Với $p = 4/3$, công thức cập nhật có giảm chấn $x_{t+1} = x_t - \alpha f_p'(x_t)/f_p''(x_t)$ thu ngắn bước Newton theo hệ số $\alpha > 0$. Với những giá trị $\alpha$ nào thì dãy lặp hội tụ từ mọi điểm khởi tạo $x_0$, và hội tụ với tốc độ ra sao?

    *Phỏng theo MIT 18.01SC,
    [Session 33 problems](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/resources/mit18_01scf10_ex33prb/),
    "Cube Root of x".*
   :exlabel:`ex_mdl-single-variable-calculus-newton-degenerate`

<!--en:2906fcd7-->
1. [code] **Điểm cực tiểu tại điểm gãy.** Một máy vector hỗ trợ với một trọng số $x$, hệ số suy giảm trọng số $\lambda > 0$ và một mẫu huấn luyện duy nhất có tích giữa nhãn và đầu vào bằng $1$ sẽ cực tiểu hóa

   $$F(x) = \max(0, 1 - x) + \frac{\lambda}{2}x^2.$$

    1. Hãy tính dưới vi phân của hàm mất mát bản lề $\max(0, 1-x)$ tại mọi điểm $x$ từ định nghĩa :eqref:`eq_mdl-subgrad`.
    1. Công nhận tính chất rằng cộng thêm một hàm lồi khả vi $q$ vào một hàm lồi $h$ sẽ cộng thêm $q'$ vào mọi dưới gradient, tức $\partial(q + h)(x) = q'(x) + \partial h(x)$. Hãy dùng điều kiện tối ưu :eqref:`eq_mdl-subopt` để tìm điểm cực tiểu của $F$ với mọi $\lambda > 0$. Với những giá trị $\lambda$ nào thì điểm cực tiểu nằm ngay tại điểm gãy?
    1. Chọn $\lambda = 1/2$ và hãy chạy phương pháp dưới gradient $x_{t+1} = x_t - \eta_t g_t$ xuất phát từ $x_0 = 0$ trong $10^4$ bước, trong đó $g_t$ là giá trị mà autograd trả về cho $F'(x_t)$ khi hàm mất mát bản lề được viết dưới dạng $\mathrm{ReLU}(1-x)$. Hãy so sánh các kích thước bước hằng số $\eta_t = 0.1$ và $\eta_t = 0.01$ với lịch giảm dần $\eta_t = 0.5/\sqrt{t+1}$. Khoảng cách cuối cùng tới điểm cực tiểu phụ thuộc vào lịch tốc độ học như thế nào?
    1. Điểm gãy $\{x = 1\}$ chỉ là một điểm đơn lẻ mà một lần lấy mẫu từ hàm mật độ sẽ rơi trúng với xác suất bằng không. Kết quả ở ý (b) và (c) hàm ý điều gì đối với lập luận trong :numref:`subsec_mdl-nonsmooth-training` rằng quá trình huấn luyện hiếm khi chạm tới điểm gãy?

<!--en:b3beeda4-->
1. [code] **Ghép nối dưới gradient.** Autograd trả về $\mathrm{ReLU}'(0) = 0$ và ghép nối giá trị này qua mọi biểu thức theo dây chuyền, như đã trình bày trong :numref:`subsec_mdl-nonsmooth-training`.
    1. Giả sử $f_1$ và $f_2$ là hai hàm lồi, $g_1 \in \partial f_1(x)$, $g_2 \in \partial f_2(x)$ và $c_1, c_2 \ge 0$. Hãy chứng minh từ :eqref:`eq_mdl-subgrad` rằng $c_1 g_1 + c_2 g_2 \in \partial (c_1 f_1 + c_2 f_2)(x)$. Vì sao lập luận này không áp dụng được cho $\mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$?
    1. Hãy chứng minh rằng với mọi số thực $c$,

       $$k_c(x) = \mathrm{ReLU}(x) + \mathrm{ReLU}(-x) + c\,\bigl(x - \mathrm{ReLU}(x) + \mathrm{ReLU}(-x)\bigr) = |x|.$$

       Hãy dự đoán giá trị mà autograd trả về cho $k_c'(0)$, rồi kiểm tra dự đoán đó với $c = 0$, $1$ và $5$. Với những giá trị $c$ nào thì con số trả về là một dưới gradient hợp lệ của $|x|$ tại $0$?
    1. Hãy chạy hạ gradient sử dụng đạo hàm lấy từ autograd trên hàm $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$ trong $10$ bước xuất phát từ $x_0 = 0.5$, một lần với $\eta = 0.125$ và một lần với $\eta = 0.1$. Chuyện gì xảy ra ở mỗi lần chạy? Vì sao hai kích thước bước lại ứng xử khác nhau? Sự khác biệt đó có ý nghĩa gì đối với lập luận xác suất bằng không của :numref:`subsec_mdl-nonsmooth-training` trong số học dấu phẩy động?
   :exlabel:`ex_mdl-single-variable-calculus-chained-subgradients`

<!--en:9eb40e47-->
1. **Hạ gradient trên hàm bậc bốn.** ● Điểm cực tiểu của hàm $f(x) = x^4/4$ rất phẳng vì $f''(0) = 0$. Thuật toán hạ gradient :eqref:`eq_mdl-gd-loop` trên hàm $f$ có dạng $x_{t+1} = x_t - \eta x_t^3$.
    1. Sử dụng bài tập :exref:`ex_mdl-single-variable-calculus-logistic-smoothness`a, hãy tìm hằng số $L$ nhỏ nhất để $f'$ thỏa mãn điều kiện $L$-Lipschitz trên đoạn $[-R, R]$. Với một giá trị $\eta$ cho trước, bổ đề giảm :eqref:`eq_mdl-descent` bao phủ được những điểm khởi tạo $x_0$ nào? Vì sao không có giá trị $\eta$ cố định nào bao phủ được mọi điểm khởi tạo?
    1. Hãy chứng minh rằng dãy điểm lặp hội tụ về $0$ nếu $\eta x_0^2 < 2$ và phân kỳ nếu $\eta x_0^2 > 2$. Điều gì xảy ra tại biên $\eta x_0^2 = 2$? Hãy so sánh ngưỡng này với tập các điểm khởi tạo được bao phủ ở ý (a).
    1. Hãy chứng minh rằng $1/x_{t+1}^2 = 1/x_t^2 + 2\eta + O(x_t^2)$, từ đó kết luận $x_t^2 \approx 1/(x_0^{-2} + 2\eta t)$. Hãy kiểm tra dự đoán này với $\eta = 0.1$ và $x_0 = 1$ tại $t = 10$, $100$ và $1000$. Tốc độ hội tụ này so sánh thế nào với hạ gradient trên hàm $x^2$, và với phương pháp Newton trên hàm $x^4/4$ ở bài tập :exref:`ex_mdl-single-variable-calculus-newton-degenerate`b?
   :exlabel:`ex_mdl-single-variable-calculus-quartic-descent`

<!--en:f8c7e56a-->
1. [code] **Sai phân trung tâm.** ● Sai phân tiến $D_+f(x)=\frac{f(x+\epsilon)-f(x)}{\epsilon}$ và sai phân trung tâm $D_0f(x)=\frac{f(x+\epsilon)-f(x-\epsilon)}{2\epsilon}$ đều xấp xỉ cho $f'(x)$.
    1. Hãy dùng phần dư Lagrange :eqref:`eq_mdl-lagrange` để chứng minh $D_+f(x)-f'(x)=\tfrac12f''(\xi)\,\epsilon$ và $D_0f(x)-f'(x)=\tfrac16f'''(\xi')\,\epsilon^2$ với các điểm $\xi$, $\xi'$ nào đó gần $x$, trong đó hàm $f$ khả vi liên tục ba lần (tính liên tục của $f'''$ cho phép gộp hai điểm phần dư thành một điểm). Hãy khai triển $f(x\pm\epsilon)$ tới bậc cần thiết rồi trừ hai vế cho nhau.
    1. Với hàm $f(x)=x^2+1701(x-4)^3$ tại $x=4$, hãy chỉ ra rằng hai sai số lần lượt là $\epsilon+1701\epsilon^2$ và $1701\epsilon^2$. Tại $\epsilon=0.1$, hai giá trị này bằng $17.11$ và $17.01$, gần như ngang nhau. Sai phân trung tâm nâng bậc của sai số lên, nhưng điều này chỉ phát huy tác dụng khi $\epsilon$ đủ nhỏ. Tại giá trị $\epsilon$ nào thì sai số trung tâm nhỏ hơn sai số tiến đúng một trăm lần?

   Trong số học dấu phẩy động, sai số làm tròn đặt ra một ngưỡng sàn dưới cho $\epsilon$. Bài tập kiểm tra gradient trong :numref:`sec_mdl-chain-rule-graphs` sẽ cân bằng sai số làm tròn này với sai số cắt cụt ở ý (a).
   :exlabel:`ex_mdl-single-variable-calculus-central-differences`

<!--en:149f6a72-->
1. [code] **Hạ gradient vượt ngưỡng $2/L$.** ●● Trên hàm $f(x) = x^2$, mọi kích thước bước $\eta > 2/L$ đều phân kỳ. Trên các hàm khác, hạ gradient vượt qua ngưỡng này lại có thể ổn định vào một dao động tuần hoàn :cite:`Chen.Bruna.2023`, tức phiên bản một chiều của hiện tượng biên ổn định :cite:`Cohen.Kaur.Li.ea.2021`. Giả sử $x^\star$ là điểm cực tiểu địa phương của hàm $f$ khả vi liên tục bốn lần thỏa mãn $f''(x^\star) > 0$, và ký hiệu $T(x) = x - \eta f'(x)$ cho một bước cập nhật của :eqref:`eq_mdl-gd-loop`.
    1. Hãy dùng :eqref:`eq_mdl-mvt` để chứng minh rằng các điểm lặp khởi tạo đủ gần $x^\star$ sẽ hội tụ về đó nếu $\eta < 2/f''(x^\star)$. Hãy chỉ ra rằng nếu $\eta > 2/f''(x^\star)$, mọi điểm lặp trong một lân cận nào đó của $x^\star$ (ngoại trừ chính $x^\star$) đều có điểm lặp kế tiếp nằm xa $x^\star$ hơn.
    1. Một quỹ đạo chu kỳ 2 là một cặp $a \neq b$ thỏa mãn $T(a) = b$ và $T(b) = a$. Hãy chứng minh rằng với mọi quỹ đạo chu kỳ 2, luôn tồn tại một điểm $\xi$ nằm ngặt giữa $a$ và $b$ sao cho $f''(\xi) = 2/\eta$.
    1. Đặt $\eta = (1 + \delta)\,2/f''(x^\star)$ với $\delta > 0$ nhỏ. Hãy khai triển $T(T(x))$ quanh $x^\star$ đến bậc ba, và chứng minh rằng một quỹ đạo chu kỳ 2 gần $x^\star$ tồn tại và hút các điểm lặp lân cận nếu

       $$3 f'''(x^\star)^2 - f''(x^\star)\, f''''(x^\star) > 0.$$

       Hãy suy ra nửa bề rộng $|a - b|/2$ của quỹ đạo này tới bậc dẫn đầu theo $\delta$.
    1. Hãy chạy hạ gradient trên hàm giếng đôi $f(x) = \tfrac14 (x^2 - 1)^2$ xuất phát từ $x_0 = 0.5$ trong $5000$ bước ứng với từng kích thước bước $\eta \in [0.9, 1.5]$, rồi vẽ $100$ điểm lặp cuối cùng theo biến $\eta$. Hãy so sánh nửa bề rộng của quỹ đạo gần $\eta = 1$ với kết quả ở ý (c). Hãy đối chiếu khoảng giá trị $\eta$ có quỹ đạo chu kỳ 2 ổn định với khoảng $1 < \eta < \sqrt{4.5} - 1$ nơi :citet:`Chen.Bruna.2023` chứng minh sự hội tụ về quỹ đạo này từ hầu khắp điểm khởi tạo $0 < x_0 < 1$.
    1. Từ ý (c), hãy dự đoán hành vi của hạ gradient với $\eta = 2.02$ trên hai hàm $\log\cosh x$ và $x^2/2 + x^4/4$, biết cả hai đều có $x^\star = 0$ và $f''(x^\star) = 1$. Hãy kiểm chứng dự đoán bằng cách chạy cả hai hàm từ $x_0 = 0.01$ trong $500$ bước.

<!--en:ae90a31b-->
[Thảo luận](https://d2l.discourse.group/t/412)

<!--en:9f4b9bd3-->
[Thảo luận](https://d2l.discourse.group/t/1088)

<!--en:415a90a4-->
[Thảo luận](https://d2l.discourse.group/t/1089)

<!--en:415a90a4-2-->
[Thảo luận](https://d2l.discourse.group/t/1089)

<!--en:3787f670-->
Giải tích một biến<br>**xấp xỉ tuyến tính · quy tắc tính đạo hàm · định lý giá trị trung bình · phần dư Taylor · bổ đề giảm · phương pháp Newton · dưới gradient**

<!--en:878a47c1-->
::: {.slide title="Dự đoán hệ số góc cục bộ và độ trôi do độ cong"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:2fdd81d5-->
- **Chuẩn đối chiếu mất mát logistic 1D:** Hàm $\ell(w) = \log(1 + e^{-w}) = s(-w)$ tại $w = 0$ có $\ell(0) = \log 2 \approx 0.693147$ và hệ số góc $\ell'(0) = -\tfrac{1}{2}$.

<!--en:f5a905ad-->
- **Dự đoán bậc nhất:** Bước tới $w = 0.1$ dọc theo tiếp tuyến dự đoán giá trị $0.693147 - 0.05 = 0.643147$.

<!--en:64689552-->
- **Độ lệch độ cong bậc hai:** Giá trị mất mát thực $\ell(0.1) \approx 0.644397$ chênh lệch một lượng $0.001250 = \tfrac{1}{2}\ell''(0)(0.1)^2$ (với $\ell''(0) = 1/4$).

<!--en:4accdc2e-->
::: {.slide title="Phóng to: đường cong trơn phẳng dần thành tiếp tuyến"}

<!--en:9914b045-->
[Trực giác hình học]{.kicker}

<!--en:db1414f0-->
- **Tính tuyến tính cục bộ:** Khi phóng đại đồ thị của một hàm trơn $f(x)$ quanh điểm gốc $x_0$, đường cong phẳng dần cho đến khi mắt thường không còn phân biệt được với một đường thẳng.

<!--en:5c406c92-->
- **Thu hẹp cửa sổ quan sát:** Với $f(x) = \sin(x^x)$ gần $x_0 = 2$, giảm nửa độ rộng cửa sổ đi mười lần từ $0.6$ xuống $0.06$ rồi $0.006$ khiến đồ thị cong (nét liền) chập sát vào tiếp tuyến của nó (nét đứt).

<!--en:bd04062e-->
- **Câu hỏi cốt lõi của tối ưu hóa:** Đạo hàm là hệ số góc của đường thẳng giới hạn này, còn đạo hàm bậc hai đo tốc độ đường cong uốn tách khỏi nó khi cửa sổ mở rộng.

<!--en:56712c14-->
::: {.slide title="Từ tỷ sai phân cát tuyến đến tiếp tuyến"}

<!--en:a8bb29fe-->
[Đạo hàm]{.kicker}

<!--en:3f749b9b-->
- **Hệ số góc cát tuyến (tỷ sai phân):** Đường thẳng nối $(x, f(x))$ và $(x+\epsilon, f(x+\epsilon))$ có hệ số góc:
  $$\frac{f(x+\epsilon) - f(x)}{\epsilon}$$

<!--en:5ae918a8-->
- **Chuyển sang giới hạn:** Khi $\epsilon \to 0$, cát tuyến xoay dần thành tiếp tuyến, và hệ số góc giới hạn của nó định nghĩa **đạo hàm** $f'(x) = \frac{df}{dx}(x)$.

<!--en:06a32e4d-->
- **Khi giới hạn tồn tại:** Ta nói hàm $f$ *khả vi* tại $x$; nếu giới hạn cát tuyến bên trái và bên phải không khớp nhau (như với $|x|$ tại $x = 0$), tiếp tuyến không tồn tại.

<!--en:dbc0a3e5-->
::: {.slide title="Vì sao kích thước bước sai phân hữu hạn dễ sai lệch"}

<!--en:a6dc8563-->
[Cạm bẫy tính toán số]{.kicker}

<!--en:61f07584-->
Giá trị $\epsilon$ phải nhỏ đến mức nào thì sai phân hữu hạn $(f(x+\epsilon)-f(x))/\epsilon$ mới ước lượng chính xác $f'(x)$? Không có ngưỡng phổ quát nào vì các số hạng bậc cao có thể lấn át ở những kích thước bước vừa phải:

<!--en:9e03d052-->
- **Một đa thức có độ cong lớn:** Xét $f(x) = x^2 + 1701(x-4)^3$ tại $x = 4$, nơi đạo hàm thực là $f'(4) = 2(4) = 8$.

<!--en:b598fc10-->
- **Tỷ sai phân chính xác:** Khai triển $f(4+\epsilon) - f(4) = 8\epsilon + \epsilon^2 + 1701\epsilon^3$ cho hệ số góc cát tuyến bằng $8 + \epsilon + 1701\epsilon^2$.

<!--en:79ecf355-->
- **Hội tụ bị trì hoãn:** Tại $\epsilon = 0.1$, số hạng bậc ba cộng thêm $17.01$, cho ra $25.11$ (lớn hơn $3\times$ hệ số góc thực). Vi phân tự động tránh hoàn toàn việc chọn $\epsilon$ bằng cách lan truyền các quy tắc đạo hàm chính xác.

<!--en:a075bd49-->
::: {.slide title="Xấp xỉ tuyến tính và phần dư vô cùng bé bậc cao"}

<!--en:d7ff38ac-->
[Mô hình bậc nhất]{.kicker}

<!--en:84bed6ed-->
- **Tính tương đương của xấp xỉ tuyến tính:** Hàm $f$ khả vi tại $x$ với đạo hàm $f'(x)$ khi và chỉ khi $f(x + \epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$, trong đó $\lim_{\epsilon \to 0} r(\epsilon)/\epsilon = 0$.

<!--en:dfbcc6ff-->
- **Chứng minh:** Chia $r(\epsilon) = f(x+\epsilon) - f(x) - \epsilon a$ cho $\epsilon$ cho thấy $r(\epsilon)/\epsilon \to 0 \iff (f(x+\epsilon)-f(x))/\epsilon \to a = f'(x)$.

<!--en:ca911025-->
- **Tính liên tục:** $f(x+\epsilon) - f(x) = \epsilon f'(x) + o(\epsilon) \to 0$.

<!--en:de0f7cad-->
::: {.slide title="Đạo hàm sơ cấp và vì sao cơ số e đặc biệt"}

<!--en:e1f0e5a2-->
[Quy tắc tính đạo hàm]{.kicker}

<!--en:fe3a86b1-->
- **Các hàm nguyên thủy dạng đóng:** Vi phân tự động phân rã mọi hàm mất mát thành hằng số, lũy thừa ($nx^{n-1}$), hàm mũ ($e^x$), logarit ($1/x$) và các hàm lượng giác.

<!--en:9afb68f7-->
- **Vì sao cơ số $e$ là duy nhất:** Phân tích $(a^{x+\epsilon}-a^x)/\epsilon = a^x(a^\epsilon-1)/\epsilon \to (\log a)a^x$ cho thấy $e$ là cơ số duy nhất có hệ số góc đơn vị tại $x = 0$.

<!--en:9f72001b-->
::: {.slide title="Chứng minh cục bộ quy tắc tổng, tích và dây chuyền"}

<!--en:ec9e5f24-->
[Đại số các đạo hàm]{.kicker}

<!--en:38416a1c-->
- **Quy tắc tổng $(g+h)' = g' + h'$:** Cộng hai mô hình tuyến tính sẽ gộp hai phần dư bậc $o(\epsilon)$ thành một phần dư $o(\epsilon)$.

<!--en:5e9e1d6c-->
- **Quy tắc tích $(gh)' = gh' + g'h$:** Nhân hai mô hình tuyến tính làm số hạng chéo $\epsilon^2 g'h' = o(\epsilon)$ tiêu biến.

<!--en:e3076e2b-->
- **Quy tắc dây chuyền $(g \circ h)'(x) = g'(h(x))h'(x)$:** Phép hợp hàm nhân các hệ số góc cục bộ: $\Delta g \approx g'(h(x))\Delta h \approx \epsilon g'(h(x))h'(x)$.

<!--en:e51900fc-->
::: {.slide title="Hàm ngược, softplus, sigmoid và logit"}

<!--en:1e178678-->
[Ví dụ xuyên suốt]{.kicker}

<!--en:c203bec8-->
- **Softplus $\to$ sigmoid:** Lấy đạo hàm $s(x) = \log(1 + e^x)$ thu được $s'(x) = \frac{e^x}{1+e^x} = \frac{1}{1+e^{-x}} = \sigma(x)$.

<!--en:d0be923e-->
- **Độ cong của sigmoid:** $\sigma'(x) = \sigma(x)(1 - \sigma(x)) \le \tfrac{1}{4}$ (đạt đỉnh tại $x = 0$).

<!--en:2631420d-->
- **Hàm ngược logit ($\sigma^{-1}(p) = \log\frac{p}{1-p}$):** Theo công thức $g'(y) = 1/f'(g(y))$, ta có $\mathrm{logit}'(p) = \frac{1}{p(1-p)}$ ($= 4$ tại $p = 1/2$).

<!--en:9ff52901-->
::: {.slide title="Kiểm chứng bằng số tốc độ suy giảm sai số bậc hai"}

<!--en:7484a6ca-->
[Kiểm tra thực nghiệm]{.kicker}

<!--en:c72ef711-->
Với hàm mất mát logistic $\ell(w) = s(-w) = \log(1+e^{-w})$, quy tắc dây chuyền cho $\ell'(0) = -\sigma(0) = -\tfrac{1}{2}$ và độ cong $\ell''(0) = \sigma(0)(1-\sigma(0)) = \tfrac{1}{4}$. Giảm $\epsilon$ đi mười lần làm độ lệch của mô hình tuyến tính giảm đi một trăm lần:

<!--en:f96fca0b-->
Tỷ số $\text{gap}/\epsilon^2$ hội tụ về $\tfrac{1}{2}\ell''(0) = \tfrac{1}{8} = 0.1250$. Chênh lệch nhỏ $0.1249$ tại $\epsilon = 0.1$ xuất phát từ số hạng Taylor bậc bốn $-\epsilon^4/192$.

<!--en:0b82647a-->
::: {.slide title="Bổ đề Fermat và định lý giá trị trung bình"}

<!--en:28b4e129-->
[Từ điểm đến khoảng]{.kicker}

<!--en:09901f36-->
Để suy ra hành vi của hàm số trên toàn bộ đoạn $[a, b]$ từ đạo hàm tại từng điểm, giải tích dựa vào bổ đề Fermat và định lý giá trị trung bình (MVT):

<!--en:3997496a-->
- **Bổ đề Fermat:** Nếu hàm $f$ đạt cực trị địa phương tại điểm trong $\xi$ và khả vi tại đó, các tỷ sai phân bên trái và bên phải mang dấu trái nhau, buộc $f'(\xi) = 0$.

<!--en:59f447b2-->
- **Định lý giá trị trung bình:** Nếu hàm $f$ liên tục trên $[a,b]$ và khả vi trên $(a,b)$, trừ đi dây cung cát tuyến rồi áp dụng định lý Rolle sẽ cho một điểm trong $\xi \in (a,b)$ nơi tiếp tuyến song song với dây cung:
  $$f'(\xi) = \frac{f(b) - f(a)}{b - a}$$

<!--en:bcea6079-->
- **Tính khả vi tại mọi điểm trong là thiết yếu:** Trên đoạn $[-1,1]$, hàm $|x|$ có dây cung nằm ngang ($|-1|=|1|$), nhưng không có điểm nào có hệ số góc bằng $0$.

<!--en:698c4c59-->
::: {.slide title="Hệ quả của MVT và hạ gradient 1D"}

<!--en:106df48d-->
[Tối ưu hóa bậc nhất]{.kicker}

<!--en:dfc583bd-->
- **Các bảo đảm trên khoảng từ MVT:** Vì $f(x_2) - f(x_1) = f'(\xi)(x_2 - x_1)$, điều kiện $f' > 0$ trên một khoảng kéo theo $f$ đồng biến ngặt, $f' < 0$ kéo theo nghịch biến ngặt, còn sự đổi dấu của $f'$ từ $-$ sang $+$ khi đi qua $x_0$ chứng nhận một điểm cực tiểu địa phương ngặt.

<!--en:6efd2909-->
- **Cập nhật hạ gradient 1D:** Bước ngược chiều hệ số góc một lượng $\epsilon = -\eta f'(x_t)$ với tốc độ học $\eta > 0$ cho ta:
  $$x_{t+1} = x_t - \eta\, f'(x_t)$$

<!--en:1ce7d571-->
- **Mức giảm bậc nhất so với vọt lố:** Mô hình tuyến tính dự đoán $f(x - \eta f'(x)) - f(x) \approx -\eta f'(x)^2 < 0$, nhưng vì đường thẳng bỏ qua độ cong nên $\eta$ quá lớn sẽ nhảy vọt qua đáy thung lũng.

<!--en:a4371cea-->
::: {.slide title="Năm chế độ kích thước bước trên mặt lõm bậc hai"}

<!--en:1e95c4dc-->
[Ngưỡng ổn định]{.kicker}

<!--en:4fc2dcc6-->
Trên hàm $f(x) = x^2$ có $f'(x) = 2x$ và độ cong $f''(x) \equiv 2$, hạ gradient tuân theo hệ thức truy hồi chính xác $x_{t+1} = (1 - 2\eta)x_t = (1 - 2\eta)^{t+1}x_0$, hội tụ khi và chỉ khi $|1 - 2\eta| < 1$ (tức $0 < \eta < 1 = 2/f''$):

<!--en:02cd92ed-->
- **$0 < \eta < \tfrac{1}{2}$ (đơn điệu thận trọng):** Tại $\eta = 0.05$, các điểm lặp trườn chậm xuống một sườn của mặt lõm ($x_{10} = 0.349$).

<!--en:fc0c0d59-->
- **$\eta = \tfrac{1}{2} = 1/f''$ (chính xác sau một bước):** Đáp ngay xuống $x_1 = 0$.

<!--en:83fea6e5-->
- **$\tfrac{1}{2} < \eta < 1$ (dao động tắt dần):** Tại $\eta = 0.9$, các điểm lặp nhảy qua lại hai bên thung lũng rồi co dần ($x_{10} = 0.107$).

<!--en:8a4cd993-->
- **$\eta = 1 = 2/f''$ so với $\eta > 1$:** Tại $\eta = 1$, điểm lặp nảy mãi mãi giữa $\pm x_0$; tại $\eta = 1.1$, chúng bùng nổ ($x_{10} = +6.19$).

<!--en:fb24896d-->
::: {.slide title="Độ cong và tiêu chuẩn đạo hàm bậc hai"}

<!--en:5dac73e9-->
[Hình học bậc hai]{.kicker}

<!--en:fddd8c7b-->
- **Đạo hàm bậc hai $f'' = \frac{d^2 f}{dx^2}$:** Đo tốc độ biến thiên của hệ số góc $f'$.

<!--en:6d99243a-->
- **Cực tiểu địa phương ngặt ($f'(x_0)=0, f''(x_0)>0$):** Vì $\lim_{\epsilon \to 0} f'(x_0+\epsilon)/\epsilon > 0$, hệ số góc $f'$ âm ngay bên trái $x_0$ và dương ngay bên phải; theo MVT, hàm $f$ đi xuống vào $x_0$ rồi đi lên ra khỏi đó (hàng trên: hình bát).

<!--en:49723cd0-->
- **Cực đại địa phương ngặt ($f'(x_0)=0, f''(x_0)<0$):** Hệ số góc $f'$ đổi từ $+$ sang $-$ (hàng giữa: hình vòm).

<!--en:ede60566-->
- **Trường hợp phẳng chưa thể kết luận ($f''(x_0)=0$):** Tại $x_0 = 0$, các hàm $x^3$ (điểm uốn), $x^4$ (cực tiểu) và $-x^4$ (cực đại) đều có $f'(0) = f''(0) = 0$ (hàng dưới).

<!--en:7f381acd-->
::: {.slide title="Mô hình cục bộ bậc cao: đa thức Taylor"}

<!--en:ae4c2bd3-->
[Khai triển Taylor]{.kicker}

<!--en:1d818021-->
- **Khớp $n$ đạo hàm tại $x_0$:** Đa thức bậc $n$ duy nhất có giá trị và $n$ đạo hàm đầu tiên trùng với hàm $f$ tại $x_0$ là **đa thức Taylor**:
  $$P_n(x) = \sum_{i=0}^{n} \frac{f^{(i)}(x_0)}{i!}(x - x_0)^i$$

<!--en:154621db-->
- **Tiếp tuyến ($P_1$) so với parabol khớp tốt nhất ($P_2$):** Với hàm $\sin x$, đa thức $P_2(x) = \sin x_0 + \cos x_0(x-x_0) - \tfrac{1}{2}\sin x_0(x-x_0)^2$ bám sát độ uốn cong trên cửa sổ rộng hơn hẳn $P_1$.

<!--en:778b4bd4-->
- **Hàm softplus tại $x_0 = 0$:** Vì $s'''(0) = 0$ và $s^{(4)}(0) = -\tfrac{1}{8}$, ta có $P_4(x) = \log 2 + \tfrac{x}{2} + \tfrac{x^2}{8} - \tfrac{x^4}{192}$, khớp với $s(0.5)$ tới sai số $5 \times 10^{-6}$.

<!--en:56c1305b-->
::: {.slide title="Phần dư Lagrange: sai số chính xác qua định lý Rolle"}

<!--en:58d604fe-->
[Cận sai số]{.kicker}

<!--en:df3257e9-->
- **Phần dư Lagrange chính xác:** Với hàm $f$ khả vi $(n+1)$ lần, $f(x) = P_n(x) + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x - x_0)^{n+1}$ tại một điểm $\xi$ nằm ngặt giữa $x_0$ và $x$.

<!--en:ca3d749c-->
- **Chứng minh tổng rút gọn:** Cho điểm gốc $t$ biến thiên trong hàm $G(t)$ rồi áp dụng định lý Rolle ($G'(\xi) = 0$) sẽ triệt tiêu từng cặp số hạng liền kề nhờ quy tắc tích.

<!--en:9d0498fa-->
- **Các trường hợp đặc biệt cốt lõi:** Khi $n = 0$ ta thu lại MVT; khi $n = 1$ ta được $f(x_0) + f'(x_0)u + \tfrac{1}{2}f''(\xi)u^2$.

<!--en:d5f338b8-->
::: {.slide title="Kiểm chứng quy luật tỷ lệ phần dư Taylor trên trục log-log"}

<!--en:078a4810-->
[Bậc chính xác]{.kicker}

<!--en:875989cc-->
Khi $|f^{(n+1)}|$ bị chặn quanh $x_0$, sai số trường hợp xấu nhất của $P_n$ trên miền $|x - x_0| \le h$ tỷ lệ theo $O(h^{n+1})$, nên chia đôi cửa sổ $h$ sẽ chia sai số cho $2^{n+1}$ (chia cho $4$ với $P_1$, cho $8$ với $P_2$ và cho $16$ với $P_3$):

<!--en:b33fd3b7-->
- **Thử nghiệm hàm $e^x$ quanh $x_0 = 0$:** Ở đây $P_n(x) = \sum_{k=0}^n x^k/k!$ và $|e^x - P_n(x)| = \frac{e^\xi |x|^{n+1}}{(n+1)!}$.

<!--en:ba7a84bb-->
- **Tỷ số khi chia đôi liên tiếp:** Qua các cửa sổ $h \in \{0.4, 0.2, 0.1, 0.05\}$, tỷ số sai số liên tiếp tiến dần tới $2^{n+1} = 4, 8, 16$.

<!--en:8067869d-->
- **Hệ số góc log-log:** Trên hệ trục log-log, quan hệ $\log(\text{error}) \approx (n+1)\log h + c$ tạo thành các đường thẳng có hệ số góc $2$, $3$ và $4$.

<!--en:1e1bb12e-->
::: {.slide title="Hàm giải tích và hàm trơn: khi chuỗi thất bại"}

<!--en:f57e5ef5-->
[Cạm bẫy tính giải tích]{.kicker}

<!--en:449271c6-->
- **Khi chuỗi vô hạn hội tụ về hàm $f$:** Với hàm $e^x$, ta có $|R_n(x)| \le \frac{e^{|x|}|x|^{n+1}}{(n+1)!}$ $\to$ $0$ khi $n \to \infty$ với mọi $x \in \mathbb{R}$ vì giai thừa tăng nhanh hơn lũy thừa, chứng minh rằng $e^x = \sum_{n=0}^\infty x^n/n!$.

<!--en:0c75fe6a-->
- **Trơn ($C^\infty$) không kéo theo giải tích:** Hàm thung lũng phẳng $f(x) = e^{-1/x^2}$ (với $f(0) = 0$) khả vi vô hạn lần tại mọi điểm, nhưng $f^{(n)}(0) = 0$ với mọi $n \ge 0$.

<!--en:50400f0f-->
- **Vì sao tối ưu hóa dùng $P_n$ hữu hạn:** Chuỗi Taylor của hàm trên tại $0$ đồng nhất bằng $0$, chỉ khớp với $f$ tại đúng $x = 0$. Do đó mọi chứng minh tối ưu hóa đều sử dụng $P_1$ hoặc $P_2$ hữu hạn kèm phần dư Lagrange chính xác $R_n$.

<!--en:50ab973e-->
::: {.slide title="Bổ đề giảm và kích thước bước an toàn"}

<!--en:5f0f884a-->
[Bảo đảm tối ưu hóa]{.kicker}

<!--en:6bddbf95-->
Áp dụng phần dư Lagrange bậc $n = 1$ giúp chuyển một cận trên $L$ của độ cong ($|f''| \le L$, hoặc gradient $L$-Lipschitz thỏa mãn $|f'(u)-f'(v)| \le L|u-v|$) thành kích thước bước an toàn được bảo đảm cho hạ gradient:

<!--en:5eaf58c5-->
- **Parabol trần bậc hai:** Vì $f''(\xi) \le L$, mọi bước $u$ đều tuân theo $f(x+u) \le f(x) + f'(x)u + \tfrac{L}{2}u^2$.

<!--en:b30ad441-->
- **Thay $u = -\eta f'(x)$:**
  $$f\bigl(x - \eta f'(x)\bigr) \le f(x) - \eta\Bigl(1 - \frac{L\eta}{2}\Bigr)f'(x)^2$$

<!--en:e691d3e9-->
- **Miền an toàn và bước tối ưu:** Giá trị mất mát giảm ngặt bất cứ khi nào $0 < \eta < 2/L$ và $f'(x) \ne 0$. Mức giảm được bảo đảm đạt cực đại tại $\eta = 1/L$ (đỉnh của parabol trần), đem lại mức giảm ít nhất là $f'(x)^2/(2L)$.

<!--en:2380a225-->
- **Kiểm tra trên mất mát logistic:** Vì $\ell''(w) \le \tfrac{1}{4} = L$, mọi $\eta < 8$ đều an toàn toàn cục và $\eta = 1/L = 4$ là tối ưu.

<!--en:8dabf973-->
::: {.slide title="Phương pháp Newton: nhảy tới cực tiểu của parabol"}

<!--en:f20fdef3-->
[Tối ưu hóa bậc hai]{.kicker}

<!--en:794223b4-->
- **Dùng độ cong cục bộ $f''(x_t)$ thay cho cận toàn cục $L$:** Khớp parabol Taylor cục bộ $q(x) = f(x_t) + f'(x_t)(x-x_t) + \tfrac{1}{2}f''(x_t)(x-x_t)^2$.

<!--en:e9803d8e-->
- **Cực tiểu hóa $q(x)$ khi $f''(x_t) > 0$:** Đặt $q'(x) = f'(x_t) + f''(x_t)(x-x_t) = 0$ cho **cập nhật Newton**:
  $$x_{t+1} = x_t - \frac{f'(x_t)}{f''(x_t)}$$

<!--en:48fabfc6-->
- **Hội tụ bậc hai gần $x^\star$:** Khai triển $0 = f'(x^\star)$ quanh $x_t$ đến bậc nhất kèm phần dư Lagrange cho hệ thức truy hồi sai số $e_{t+1} = \frac{f'''(\xi_t)}{2f''(x_t)}e_t^2$, bình phương sai số sau mỗi bước.

<!--en:5ca578e5-->
::: {.slide title="Hội tụ bậc hai của Newton so với sự phân kỳ ở xa"}

<!--en:09c20191-->
[Miền hút]{.kicker}

<!--en:ad81c0e9-->
Gần điểm cực tiểu có $f''(x^\star) > 0$, phương pháp Newton nhân đôi số chữ số chính xác sau mỗi bước, nhưng khi ở xa $x^\star$, độ cong cục bộ nhỏ khiến parabol gần như phẳng và hất các điểm lặp văng ra khỏi miền hút:

<!--en:eb3b5d8a-->
Trên hàm lồi ngặt $f(x) = x\arctan x - \tfrac{1}{2}\log(1+x^2)$, nơi $f'(x)=\arctan x$ và $f''(x)=1/(1+x^2)$, phương pháp Newton hội tụ từ $x_0 = 1.3$ nhưng phân kỳ dữ dội từ $x_0 = 1.4$ ($|x_0| \gtrsim 1.39$) trừ khi bước cập nhật được **giảm chấn**.

<!--en:5b2be2af-->
::: {.slide title="Điểm gãy góc không khả vi và dưới vi phân"}

<!--en:5be85ade-->
[Giải tích không trơn]{.kicker}

<!--en:850c7493-->
- **Hệ số góc một phía bất đồng:** Tại $x = 0$, hàm $|x|$ có $f'_-(0) = -1$ và $f'_+(0) = +1$, trong khi $\mathrm{ReLU}(x) = \max(0, x)$ có $f'_-(0) = 0$ và $f'_+(0) = +1$.

<!--en:2ae52d58-->
- **Dưới gradient của hàm lồi:** Một hệ số góc $g$ là **dưới gradient** của hàm lồi $f$ tại $x$ nếu đường thẳng tương ứng nâng đỡ đồ thị từ phía dưới với mọi $y$:
  $$f(y) \ge f(x) + g\,(y - x)$$

<!--en:b82f3a28-->
- **Dưới vi phân $\partial f(x)$:** Tại một điểm gãy góc, các hệ số góc nâng đỡ tạo thành đoạn đóng $[f'_-(x), f'_+(x)]$, do đó $\partial |x|(0) = [-1, 1]$ và $\partial\,\mathrm{ReLU}(0) = [0, 1]$.

<!--en:090f45e8-->
- **Điều kiện tối ưu lồi:** Điểm $x^\star$ là cực tiểu toàn cục của hàm lồi $f$ khi và chỉ khi $0 \in \partial f(x^\star)$.

<!--en:a573186c-->
::: {.slide title="Làm trơn ReLU giải thích đoạn dưới vi phân"}

<!--en:e8c42aee-->
[Hệ số góc giới hạn]{.kicker}

<!--en:ce1f4a5d-->
- **Xấp xỉ bằng softplus làm sắc:** Hàm trơn $\mathrm{softplus}_\beta(x) = \frac{1}{\beta}\log(1 + e^{\beta x})$ hội tụ đều về $\mathrm{ReLU}(x)$ khi $\beta \to \infty$.

<!--en:e90169fc-->
- **Hệ số góc lấp đầy đoạn $[0, 1]$ gần điểm gãy:** Đạo hàm của nó là $\sigma(\beta x)$, chuyển tiếp trơn từ $0$ lên $1$ trên một cửa sổ có bề rộng cỡ $O(1/\beta)$ quanh gốc tọa độ.

<!--en:f1699632-->
- **Quy ước của các framework tại $x = 0$:** Ngay tại điểm góc $x = 0$, các framework trả về một giá trị cố định thuộc $\partial f(0)$ theo quy ước:

<!--en:d674449a-->
::: {.slide title="Hệ lụy ghép nối dưới gradient trong số học dấu phẩy động"}

<!--en:e757f247-->
[Vi phân tự động tại điểm gãy]{.kicker}

<!--en:5b545aba-->
Ghép nối các quy ước dưới gradient cố định qua một đồ thị hàm hợp có thể sinh ra một giá trị không phải là dưới gradient hợp lệ của hàm hợp đó:

<!--en:b319c840-->
- **Hàm đồng nhất viết bằng hai điểm gãy:** Với $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x) = x$, đạo hàm thực bằng $1$ tại mọi nơi, thế nhưng tại $x = 0$ phép ghép dây chuyền máy móc với quy ước $\mathrm{ReLU}'(0) = 0$ lại trả về $0 + 0 = 0$:

<!--en:3adad43a-->
**Vì sao huấn luyện bằng hạ gradient ngẫu nhiên không bị ảnh hưởng (Bertoin và cộng sự, 2021, theo bản đính chính năm 2023):** Để kích hoạt sai lệch này, giá trị tiền kích hoạt phải rơi đúng vào $0.0$. Trong số học `float32` 32-bit, thay đổi $\mathrm{ReLU}'(0)$ trong đoạn $[0, 1]$ chỉ làm lệch gradient ở vài minibatch trên mỗi triệu minibatch một lượng cỡ $\sim 10^{-3}$, cho độ chính xác huấn luyện và kiểm tra như nhau.

<!--en:4f9b1c6d-->
::: {.slide title="Kiểm tra khái niệm: giải tích một biến"}

<!--en:b6d9a92f-->
[Ôn tập và thực hành]{.kicker}

<!--en:8ea0808f-->
Hãy giải ba câu hỏi dưới đây bằng cách sử dụng phần dư Taylor, bổ đề giảm và định nghĩa dưới vi phân:

<!--en:64d55e76-->
1. **Quy luật tỷ lệ sai số Taylor:** Với một hàm trơn có đạo hàm cấp bốn bị chặn, sai số trường hợp xấu nhất của đa thức Taylor bậc ba $P_3(x)$ trên miền $|x - x_0| \le h$ giảm đi bao nhiêu lần khi $h$ giảm đi $3$ lần?

<!--en:db97c316-->
2. **Tốc độ học an toàn:** Giả sử hàm mất mát $\ell(w)$ thỏa mãn $|\ell''(w)| \le L = 10$ tại mọi nơi. Những kích thước bước $\eta$ nào được bổ đề giảm bảo đảm làm giảm $\ell$, và giá trị $\eta$ nào cực đại hóa mức giảm được bảo đảm sau một bước?

<!--en:d5a5683c-->
3. **Điều kiện tối ưu dưới gradient:** Với hàm $F(x) = |x| + \frac{1}{2}(x - 1)^2$, hãy dùng $\partial F(0) = \partial|x|(0) + (0 - 1)$ để kiểm tra xem $x = 0$ có phải là điểm cực tiểu toàn cục hay không.

<!--en:557b98b6-->
**Đáp án:**

<!--en:472ef86f-->
1. Theo phần dư Lagrange, $|R_3(x)| \le \frac{\max|f^{(4)}|}{4!}h^4$, nên chia $h$ cho $3$ làm cận sai số giảm đi $3^4 = 81$ lần.

<!--en:a747b200-->
2. Mọi kích thước bước $0 < \eta < 2/L = 0.2$ đều được bảo đảm làm giảm $\ell$, và $\eta^\star = 1/L = 0.1$ cực đại hóa mức giảm được bảo đảm $\ell'(w)^2 / (2L) = \ell'(w)^2 / 20$.

<!--en:8bc001c2-->
3. Tại $x = 0$, ta có $\partial F(0) = [-1, 1] - 1 = [-2, 0]$. Vì $0 \in [-2, 0]$, điều kiện tối ưu $0 \in \partial F(0)$ được thỏa mãn nên $x = 0$ là điểm cực tiểu toàn cục duy nhất.

<!--en:4f4afb25-->
::: {.slide title="Tóm tắt: bộ công cụ giải tích một biến"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:9554c097-->
| Khái niệm / định lý | Công thức toán học | Vai trò trong học sâu và tối ưu hóa |

<!--en:f7a7c904-->
| **Xấp xỉ tuyến tính** | $f(x+\epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$ | Mô hình hệ số góc cục bộ; dùng chứng minh quy tắc tổng, tích và dây chuyền |

<!--en:c5d14e95-->
| **Softplus và sigmoid** | $s(x)=\log(1+e^x)$, $s'=\sigma$, $s''=\sigma(1-\sigma) \le \tfrac{1}{4}$ | Bản đối ứng trơn của $\mathrm{ReLU}$; xác định độ cong của mất mát logistic nhị phân |

<!--en:4ada72eb-->
| **Định lý giá trị trung bình** | $f'(\xi) = \frac{f(b)-f(a)}{b-a}$ với một $\xi \in (a,b)$ | Kết nối đạo hàm tại từng điểm với tính đơn điệu trên khoảng |

<!--en:ee9929c2-->
| **Đa thức Taylor và phần dư Lagrange $R_n$** | $f(x) = \sum_{i=0}^n \frac{f^{(i)}(x_0)}{i!}(x-x_0)^i + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x-x_0)^{n+1}$ | Định lượng sai số cắt cụt $O(h^{n+1})$ của các mô hình cục bộ bậc $n$ |

<!--en:270489d6-->
| **Bổ đề giảm** | $f(x-\eta f'(x)) \le f(x) - \eta(1 - \frac{L\eta}{2})f'(x)^2$ | Chứng nhận tốc độ học an toàn $0 < \eta < 2/L$ và bước tối ưu $\eta = 1/L$ |

<!--en:1157889c-->
| **Phương pháp Newton** | $x_{t+1} = x_t - f'(x_t)/f''(x_t)$, $e_{t+1} \approx \frac{f'''(x^\star)}{2f''(x^\star)}e_t^2$ | Cực tiểu hóa parabol cục bộ $P_2$; hội tụ cục bộ bậc hai |

<!--en:3cde1152-->
| **Dưới vi phân** | $\partial f(x) = \{g : f(y) \ge f(x) + g(y-x)\ \forall y\}$ | Xử lý điểm gãy của $\mathrm{ReLU}$ và $\|x\|$; đạt cực tiểu toàn cục khi và chỉ khi $0 \in \partial f(x)$ |
