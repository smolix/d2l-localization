<!--en:81957c7e-->
# Giải tích tích phân

<!--en:73387004-->
Các chương trước đã sử dụng biến ngẫu nhiên liên tục mà chưa hỏi xác suất của chúng được tính như thế nào. Chúng ta mô tả phân phối chuẩn qua hàm mật độ của nó (:numref:`subsec_normal_distribution_and_squared_loss`), viết kỳ vọng mất mát dưới dạng trung bình theo mật độ ấy và xem cả hai như điều đã cho sẵn. Trong mục này, ta đặt câu hỏi làm thế nào để cộng gộp một đại lượng trải liên tục trên một khoảng.

<!--en:5dd8cefa-->
Phân phối chuẩn tắc, đường cong hình chuông quen thuộc, cho thấy vì sao phép cộng liên tục đòi hỏi sự cẩn trọng. Biến ngẫu nhiên chuẩn tắc $Z$ có hàm mật độ $p(z)=e^{-z^2/2}/\sqrt{2\pi}$. Tại $z=0$, đường cong đạt độ cao $p(0)\approx 0.40$, thế nhưng xác suất rơi đúng vào số không lại là $P(Z=0)=0$, và điều tương tự đúng với mọi điểm đơn lẻ khác. Ngược lại, các khoảng thì mang xác suất dương: $P(-1\le Z\le 1)\approx 0.68$. Về mặt hình học, con số đó là diện tích dưới đường cong $p$ giữa $-1$ và $1$, còn $1/\sqrt{2\pi}$ là hằng số giúp tổng diện tích dưới toàn bộ đường cong bằng $1$. Đại lượng $\sqrt{2\pi}$ đến từ đâu, và làm sao ta tính được con số $0.68$?

<!--en:e7ee3c58-->
Những câu hỏi này vươn xa hơn nhiều so với đường cong hình chuông. Mọi xác suất và mọi kỳ vọng mất mát trên biến liên tục đều là một diện tích thuộc dạng này. Huấn luyện mô hình thông qua lấy mẫu ngẫu nhiên, như cách bộ tự mã hóa biến phân và các phương pháp gradient chính sách thực hiện, còn đòi hỏi phải lấy đạo hàm của diện tích ấy theo tham số mô hình.

<!--en:c8aae28d-->
Chiến lược của chúng ta rất đơn giản: cắt vùng diện tích thành những lát mỏng, cộng diện tích các lát lại rồi cho bề rộng của chúng co về không. Giới hạn thu được chính là tích phân. Định lý cơ bản của giải tích sau đó thay phép cộng vô hạn này bằng phép toán ngược của đạo hàm, giúp giải quyết hầu hết các tích phân chỉ trong một dòng. Tuy nhiên nó không giải quyết được đường cong hình chuông, nơi hằng số chuẩn hóa $\sqrt{2\pi}$ đòi hỏi một bước vòng sang không gian hai chiều. Ba kết quả làm điểm tựa cho toàn mục: định lý cơ bản :eqref:`eq_mdl-ftc`, công thức đổi biến nhiều biến :eqref:`eq_mdl-change_var_nd` và tích phân Gauss :eqref:`eq_mdl-gaussian-integral`. Nếu bạn đã nắm vững giải tích năm thứ nhất, bạn có thể đọc lướt tới :numref:`subsec_mdl-improper-integrals`. Phép lấy đạo hàm của tích phân theo tham số dựa trên toàn bộ những công cụ này và được dành riêng một mục tại :numref:`sec_mdl-expectation-gradients`. Chương này lược bỏ lý thuyết độ đo và tích phân Lebesgue; bạn đọc quan tâm có thể xem thêm tại :numref:`sec_mdl-calculus-further-reading`.

<!--en:2211b404-->
## Tích phân xác định

<!--en:af6782fc-->
### Tổng Riemann

<!--en:967307db-->
Hàm mật độ xác suất cho biết xác suất trên mỗi đơn vị độ dài, nên trên một khoảng ngắn có bề rộng $\epsilon$, xác suất xấp xỉ bằng mật độ nhân với bề rộng. Trên một khoảng dài hơn, ta cắt khoảng đó thành những lát mỏng, lấy chiều cao nhân bề rộng trên từng lát rồi cộng các kết quả lại. Không có điều gì trong ý tưởng này bó hẹp ở hàm mật độ: cùng một công thức áp dụng được cho bất kỳ hàm số nào.

<!--en:0ade4caf-->
Hãy bắt đầu từ một trường hợp có thể tính trọn vẹn bằng tay. Xét $f(x)=x^2$ trên $[0,1]$ và chia đoạn này thành $N$ lát có bề rộng bằng nhau $\epsilon=1/N$. Trên lát thứ $i$ là $[i/N,(i+1)/N]$, ta xấp xỉ diện tích bằng một hình chữ nhật có chiều cao bằng giá trị của $f$ tại đầu mút trái, tức $(i/N)^2$. Cộng tất cả $N$ hình chữ nhật cho ta

<!--en:93004c0d-->
trong đó bước giữa sử dụng hằng đẳng thức cổ điển $\sum_{i=0}^{N-1}i^2=(N-1)N(2N-1)/6$. Khi $N$ tăng lên, tổng diện tích các hình chữ nhật hội tụ về $\tfrac13$, hụt so với giới hạn một lượng xấp xỉ $\tfrac1{2N}$, tức sai số bậc nhất theo bề rộng lát cắt $\epsilon$.

<!--en:2e9ddb04-->
Hàm phụ trợ `left_sum` lập trình **quy tắc đầu mút trái** này cho hàm $f$ bất kỳ: chia $[a,b]$ thành các lát có bề rộng $\epsilon$ và tính giá trị $f$ tại đầu mút trái của mỗi lát, như minh họa ở :numref:`fig_mdl-riemann`. Chúng ta sẽ dùng `left_sum` cho mọi tổng trên lưới trong mục này, bắt đầu bằng phép kiểm tra nhanh trên hàm $x^2$.

<!--en:e08dedd3-->
Các tổng số học khớp với công thức dạng đóng tới từng chữ số được in ra.

<!--en:a9584cc3-->
**Định nghĩa.** Cách dựng trên không hề bắt buộc các lát phải có bề rộng bằng nhau hay phải chọn đầu mút trái. Tổng quát hơn, một *phân hoạch* $P:a=x_0<x_1<\cdots<x_N=b$ cắt $[a,b]$ thành các đoạn con, một *điểm đánh dấu* $\xi_i\in[x_{i-1},x_i]$ chọn một điểm mẫu bên trong mỗi lát và *độ mịn* $\|P\|=\max_i(x_i-x_{i-1})$ đo bề rộng của lát rộng nhất. Một hàm bị chặn $f$ được gọi là **khả tích Riemann** trên $[a,b]$ nếu tồn tại duy nhất một số $I$ mà mọi tổng gắn điểm đánh dấu đều tiến tới khi độ mịn co về không, bất kể các điểm đánh dấu được chọn ra sao:

<!--en:8e16c1b6-->
Nói ngắn gọn, tích phân xác định là giới hạn chung của tổng các lát cắt khi những lát ấy trở nên mỏng tùy ý. Phép tính tay ở trên xác lập rằng $\int_0^1x^2\,dx=\tfrac13$. Mọi hàm liên tục trên $[a,b]$ đều khả tích Riemann, và mọi hàm bị chặn chỉ có hữu hạn điểm gián đoạn bước nhảy cũng vậy :cite:`Rudin.1976`. Một số hàm bị chặn bệnh lý, chẳng hạn hàm chỉ báo của tập số hữu tỷ, không có tích phân Riemann; tích phân Lebesgue (:numref:`sec_mdl-calculus-further-reading`) mở rộng phép lấy tích phân sang các hàm đó đồng thời trùng với tích phân Riemann bất cứ khi nào tích phân Riemann tồn tại.

<!--en:4ff489cd-->
Hai tính chất sơ cấp suy thẳng từ định nghĩa và sẽ làm động lực cho các chứng minh bên dưới. Thứ nhất, tích phân có **tính đơn điệu**: nếu $f\le g$ ở mọi nơi trên $[a,b]$, thì mọi tổng gắn điểm đánh dấu của $f$ đều không vượt quá tổng tương ứng của $g$, và phép qua giới hạn bảo toàn bất đẳng thức đó, cho $\int_a^b f\,dx\le\int_a^b g\,dx$. Thứ hai, tích phân có **tính cộng tính trên các đoạn con**: với mọi $a\le b\le c$, ta có $\int_a^c f\,dx=\int_a^b f\,dx+\int_b^c f\,dx$, bởi bất kỳ phân hoạch nào chứa điểm $b$ đều tách gọn thành một phân hoạch của $[a,b]$ và một phân hoạch của $[b,c]$.

<!--en:2bba8b76-->
**Ví dụ xuyên suốt.** Cho tới khi chạm đến tích phân Gauss, chúng ta sẽ mang theo một ví dụ cụ thể xuyên suốt mục này:

<!--en:776f4223-->
Ta sẽ thấy vì sao giá trị của nó bằng $\tfrac12\log5$ ngay sau khi thiết lập quy tắc tính tích phân :eqref:`eq_mdl-ftc-eval`. :numref:`fig_mdl-riemann` minh họa các hình chữ nhật đầu mút trái bên dưới đường cong này ứng với ba bề rộng lát cắt khác nhau.

<!--en:d4d913a1-->
![Các hình chữ nhật đầu mút trái bên dưới đường cong $f(x)=x/(1+x^2)$ trên $[0,2]$ ứng với bề rộng lát cắt $\epsilon=0.5$, $0.2$ và $0.05$. Mỗi lát lấy chiều cao của $f$ tại đầu mút trái, và tổng diện tích các hình chữ nhật tiến dần tới diện tích $\tfrac12\log 5$ khi $\epsilon\to0$.](../img/mdl-cal-riemann.svg)

<!--en:33d74fb0-->
Các tổng đầu mút trái hội tụ về $\tfrac12\log5$ nhanh đến mức nào? Với $x^2$ trên $[0,1]$, sai số là $\tfrac1{2N}=\tfrac\epsilon2$. Nếu hội tụ bậc nhất là hiện tượng điển hình, việc làm mỏng lát cắt đi mười lần sẽ giảm sai số đi mười lần. Hãy kiểm tra bằng cách in sai số song song với $0.2\,\epsilon$.

<!--en:2246bccb-->
Mỗi lần $\epsilon$ co nhỏ đi mười lần thì sai số cũng giảm đi mười lần, và mọi tổng đều nằm thấp hơn giá trị thực. Hằng số $0.2$ tình cờ bằng đúng một nửa của $f(2)-f(0)=0.4$. Đây không phải sự trùng hợp ngẫu nhiên; chúng ta sẽ suy ra công thức đứng sau nó ngay khi định lý cơ bản được thiết lập.

<!--en:20ce65d1-->
### Diện tích có dấu

<!--en:42f8d280-->
Các hình chữ nhật nằm dưới trục hoành có chiều cao âm $f(\xi_i)<0$ và đi vào tổng Riemann kèm dấu trừ. Do đó, tích phân đo diện tích *có dấu*: những miền nơi $f<0$ đóng góp giá trị âm, chẳng hạn $\int_0^1(-1)\,dx=-1$. Theo quy ước, lấy tích phân từ phải sang trái cũng đổi dấu kết quả, $\int_b^a f\,dx=-\int_a^b f\,dx$. Quy ước này đảm bảo tính cộng tính luôn đúng bất kể thứ tự sắp xếp của $a$, $b$ và $c$. :numref:`fig_mdl-signed-area` minh họa cả hai quy ước trên cùng một đường cong.

<!--en:dd655c43-->
![Diện tích có dấu. Các thùy nằm phía trên trục hoành tính dương còn thùy nằm phía dưới tính âm, nên $\int_a^b f$ cộng gộp các miền tô đậm kèm theo dấu của chúng; đảo ngược hai cận sẽ duyệt cùng vùng diện tích từ phải sang trái và làm đổi dấu tổng.](../img/mdl-cal-signed-area.svg)

<!--en:3e4441c9-->
## Định lý cơ bản

<!--en:8b88b7d2-->
### Nội dung định lý

<!--en:2b543337-->
Phép cộng các lát cắt chỉ cho ra $\tfrac13$ đối với $x^2$ vì tình cờ $\sum i^2$ có công thức dạng đóng. Với ví dụ xuyên suốt của chúng ta, tổng đầu mút trái là $\sum_i\epsilon\cdot i\epsilon/(1+i^2\epsilon^2)$ và không có hằng đẳng thức đại số nào thu gọn được nó. Ta cần một cách tính tích phân mà không hề phải cộng các lát cắt.

<!--en:cb3d5695-->
Bước đột phá đến từ việc xem cận trên như một biến số. Cố định mốc $a$ và định nghĩa **hàm diện tích tích lũy**

<!--en:e90860c0-->
ghi lại diện tích có dấu tích lũy từ $a$ ra tới $x$. Chỉ riêng hàm số này đã mã hóa mọi tích phân xác định của $f$: nhờ tính cộng tính, diện tích trên bất kỳ đoạn $[x_1,x_2]$ nào đơn giản là hiệu của hai diện tích tích lũy,

<!--en:0cad1a8f-->
như minh họa ở :numref:`fig_mdl-area-subtract`. Do đó, tìm được $F$ là giải quyết trọn vẹn bài toán.

<!--en:fff7de60-->
![Diện tích dưới đường cong $f$ từ $x_1$ đến $x_2$ bằng hiệu của hai diện tích tích lũy tính từ mốc $a$ ở mép trái đồ thị: $\int_{x_1}^{x_2} f\,dx=\int_a^{x_2} f\,dx-\int_a^{x_1} f\,dx$.](../img/mdl-cal-sub-area.svg)

<!--en:28ae0544-->
Hàm $F$ thay đổi ra sao khi ta dịch nhẹ $x$ sang phải? :numref:`fig_mdl-ftc-sliver` cho thấy diện tích tích lũy tính tới $x$ đặt cạnh dải mỏng bề rộng $\epsilon$ được cộng thêm khi tiến tới $x+\epsilon$. Dải mỏng đó gần như một hình chữ nhật có chiều cao $f(x)$, nên $F(x+\epsilon)-F(x)\approx\epsilon f(x)$. Chia hai vế cho $\epsilon$ gợi ý rằng $F'(x)=f(x)$.

<!--en:235afbdb-->
![Diện tích tích lũy $F(x)$ dưới đường cong $f(y)=y/(1+y^2)$ từ $a=0$ đến $x=1.2$ (màu nhạt) và dải hẹp cộng thêm khi tiến tới $x+\epsilon$ (màu đậm). Dải hẹp xấp xỉ hình chữ nhật nét đứt có chiều cao $f(x)$, nên $F(x+\epsilon)-F(x)\approx\epsilon f(x)$.](../img/mdl-cal-ftc-sliver.svg)

<!--en:e11e10e8-->
**Định lý (Định lý cơ bản của giải tích).** *Giả sử $f$ khả tích Riemann trên $[a,b]$, đặt $F(x)=\int_a^x f(y)\,dy$ và giả sử $f$ liên tục tại điểm $x\in(a,b)$. Khi đó $F$ khả vi tại $x$ và*

<!--en:168c283b-->
*Diễn đạt bằng lời, tốc độ tích lũy diện tích đúng bằng độ cao hiện tại của đường cong.*

<!--en:e2549c0c-->
**Chứng minh.** Dịch $x$ thêm một lượng $\epsilon>0$ và xét phần diện tích tăng thêm. Theo :eqref:`eq_mdl-area-fn` cùng tính cộng tính, lượng biến thiên chỉ là một dải hẹp duy nhất,

<!--en:bd2f9058-->
Đặt $m_\epsilon = \inf_{[x,x+\epsilon]} f$ và $M_\epsilon = \sup_{[x,x+\epsilon]} f$ là hai cận hằng chặt nhất của $f$ trên dải hẹp này; cả hai đều hữu hạn vì hàm khả tích thì bị chặn. Do $m_\epsilon\le f\le M_\epsilon$ trên toàn đoạn $[x,x+\epsilon]$, tính đơn điệu của tích phân kẹp diện tích dải hẹp giữa hai hình chữ nhật có bề rộng $\epsilon$:

<!--en:54357a0c-->
Bây giờ chia các vế cho $\epsilon$. Vì $f$ liên tục tại $x$, với mọi $\delta>0$, toàn bộ đoạn $[x,x+\epsilon]$ cuối cùng đều nằm trọn trong miền nơi $|f(y)-f(x)|<\delta$. Do đó cả $m_\epsilon$ lẫn $M_\epsilon$ đều hội tụ về $f(x)$ khi $\epsilon \to 0$, và nguyên lý kẹp buộc $\lim_{\epsilon\to 0}\frac{F(x+\epsilon)-F(x)}{\epsilon}=f(x)$. Khi $\epsilon<0$, dải hẹp nằm về bên trái $x$, và các cận tương tự vẫn đúng sau khi hai lần đổi dấu triệt tiêu nhau trong thương sai phân. Giới hạn đó chính là $F'(x)$. $\blacksquare$

<!--en:c0757783-->
Hãy lưu ý rằng phép chứng minh chỉ dùng đúng tính đơn điệu và tính cộng tính, hai tính chất ta đọc trực tiếp từ định nghĩa. Định lý này biến bài toán tìm diện tích thành bài toán tìm một **nguyên hàm**, tức hàm $G$ thỏa mãn $G'=f$, mà ta thường có thể tra ngay từ bảng đạo hàm ở :numref:`sec_mdl-derivative_table`. Bất kỳ nguyên hàm nào cũng cho giá trị tích phân xác định thông qua **quy tắc tính tích phân**: *nếu $f$ liên tục trên $[a,b]$ và $G'=f$ trên toàn bộ $[a,b]$, thì*

<!--en:b85506ac-->
Vì sao nguyên hàm nào cũng dùng được chứ không riêng gì $F$? Bởi vì $F$ và $G$ có cùng đạo hàm $f$ trên $(a,b)$, nên hiệu $G-F$ của chúng có đạo hàm bằng không và phải là hằng số theo định lý giá trị trung bình (:numref:`sec_mdl-mvt`). Hằng số cộng đó tự triệt tiêu trong hiệu $G(b)-G(a)=F(b)-F(a)=\int_a^b f\,dx$.

<!--en:8d02e0d5-->
Điều kiện "trên toàn bộ $[a,b]$" là tối quan trọng. Vì $(-1/x)'=x^{-2}$, nếu áp dụng mù quáng quy tắc trên sẽ ra $\int_{-1}^1x^{-2}\,dx=[-1/x]_{-1}^1=-2$, một đáp số âm cho hàm dưới dấu tích phân dương nghiêm ngặt. Quy tắc không áp dụng được ở đây vì đẳng thức $G'=f$ đổ vỡ tại $x=0$, nơi cả hai hàm đều không xác định; thực tế tích phân này phân kỳ (:numref:`subsec_mdl-improper-integrals`).

<!--en:7a88cc9f-->
Đọc theo chiều ngược lại, mỗi công thức đạo hàm đều trở thành một công thức tích phân: $(y^3)'=3y^2$ cho $\int_0^1y^2\,dy=\tfrac13$ mà không cần chia một lát cắt nào, còn $(e^t)'=e^t$ cho $\int_0^xe^t\,dt=e^x-1$. Với ví dụ xuyên suốt của chúng ta, hãy thử $G(x)=\tfrac12\log(1+x^2)$. Theo quy tắc dây chuyền, $G'(x)=\tfrac12\cdot\frac{2x}{1+x^2}=\frac{x}{1+x^2}$, suy ra

<!--en:dda8efd9-->
xác nhận giới hạn mà các tổng Riemann của chúng ta tiến tới.

<!--en:300688aa-->
**Sai số của quy tắc đầu mút trái.** Quy tắc tính tích phân cũng giải thích hằng số $0.2$ trong sai số của tổng đầu mút trái đến từ đâu. Trên lát cắt bắt đầu tại $x_i$, khai triển bậc nhất cho $f(x)\approx f(x_i)+f'(x_i)(x-x_i)$. Lấy tích phân trên $[x_i,x_i+\epsilon]$ cho thấy diện tích thực của lát cắt vượt diện tích hình chữ nhật $\epsilon f(x_i)$ một lượng xấp xỉ $\tfrac{\epsilon^2}2f'(x_i)$. Cộng các phần tam giác dôi ra này trên mọi lát cắt cho $\tfrac\epsilon2$ nhân với tổng đầu mút trái của $f'$, xấp xỉ bằng $\tfrac\epsilon2\int_a^bf'\,dx=\tfrac\epsilon2(f(b)-f(a))$. Tới bậc nhất theo $\epsilon$,

<!--en:31ed91a8-->
Với $x^2$ trên $[0,1]$, công thức này cho $-\tfrac\epsilon2=-\tfrac1{2N}$, khớp với số hạng sai số bậc cao nhất ta đã tìm bằng tay. Với ví dụ xuyên suốt, $f(0)=0$ và $f(2)=0.4$ cho $-0.2\,\epsilon$. Đánh giá này thuộc về giải tích số hơn là giải tích thuần túy, nhưng nó lý giải phần sai số dư trong ba thí nghiệm nữa của mục này và đóng vai trò chuẩn đối chiếu để đánh giá phương pháp lấy mẫu ngẫu nhiên trong :numref:`subsec_mdl-monte-carlo`.

<!--en:d1600935-->
Thực ra định lý cơ bản còn cho biết nhiều hơn đẳng thức $\int_0^2f=G(2)-G(0)$: hàm diện tích tích lũy $F(x)$ phải bằng $G(x)-G(0)$ tại mọi điểm $x$. Hãy kiểm chứng điều này bằng cách tính $F$ dưới dạng tổng đầu mút trái tích lũy dọc theo $[0,2]$ rồi so sánh với $G(x)-G(0)$ tại mọi nút lưới. Hai đại lượng sẽ không trùng khít tới độ chính xác máy, vì tổng đầu mút trái trên $[0,x]$ mang độ chệch $\tfrac\epsilon2\bigl(f(0)-f(x)\bigr)$. Độ chệch đó lớn nhất tại nơi $f$ đạt đỉnh, tức tại $x=1$ với $f(1)=\tfrac12$, nên độ lệch lớn nhất trên toàn đoạn phải bằng $\tfrac\epsilon4$.

<!--en:771398f4-->
Ở mọi bề rộng lát cắt, độ lệch lớn nhất đều bằng $\tfrac\epsilon4$, đúng như dự đoán. Tổng tích lũy bám sát nguyên hàm trên toàn bộ đoạn chứ không riêng tại đầu mút phải $x=2$.

<!--en:8e74dd3a-->
### Tích phân suy rộng

<!--en:6eadbc44-->
Mật độ chuẩn, mật độ mũ và nhiều hàm mật độ xác suất khác xác định trên miền không bị chặn, trong khi :eqref:`eq_mdl-riemann` mới chỉ định nghĩa tích phân trên đoạn hữu hạn $[a,b]$. Ta mở rộng định nghĩa theo đúng cách đã xây dựng nó: lấy giới hạn. **Tích phân suy rộng** trên $[a,\infty)$ là

<!--en:5dc23f38-->
tức diện tích tích lũy ra tới $b$ khi cho $b$ tiến ra vô cùng. Nếu giới hạn này tồn tại và hữu hạn thì tích phân *hội tụ*; ngược lại thì nó *phân kỳ*. Để lấy tích phân trên toàn trục thực, ta tách $\int_{-\infty}^\infty f\,dx$ tại một điểm thuận tiện bất kỳ thành hai tích phân suy rộng một phía, và *cả hai* phải hội tụ độc lập với nhau. Chỉ riêng giới hạn đối xứng là không đủ: $\int_{-b}^b x\,dx=0$ với mọi $b$, nhưng $\int_0^\infty x\,dx=\infty$, nên $\int_{-\infty}^\infty
x\,dx$ không tồn tại.

<!--en:9cf0fe3f-->
Hàm lũy thừa $x^{-s}$ (với số mũ $s>0$) là thước đo chuẩn để phán đoán xem phần đuôi có suy giảm đủ nhanh nhằm bao phủ diện tích hữu hạn hay không. Áp dụng quy tắc tính tích phân trên $[1,b]$ rồi cho $b\to\infty$ ta được

<!--en:32554d86-->
(Tại $s=1$, biểu thức có dạng vô định $0/0$; tích phân xác định khi đó là $\log b$, trùng với giới hạn của công thức khi $s\to 1$ và phân kỳ khi $b\to\infty$.) Như vậy $\int_1^\infty x^{-2}\,dx=1$ trong khi $\int_1^\infty x^{-1}\,dx=\infty$: ranh giới phân định giữa diện tích hữu hạn và diện tích vô hạn nằm ngay tại $s=1$.

<!--en:e894816c-->
Các hàm lũy thừa là nguyên mẫu kinh điển của phân phối **đuôi nặng** (:numref:`sec_mdl-random_variables`, mục cũng khảo sát tác động của đuôi nặng lên trung bình mẫu). Với hàm mật độ có đuôi $p(x)\propto x^{-s}$, hằng số chuẩn hóa chỉ hữu hạn khi $s>1$, còn kỳ vọng, được kiểm tra bằng cách áp dụng cùng tiêu chuẩn cho $x\cdot x^{-s}=x^{1-s}$, chỉ hữu hạn khi $s>2$.

<!--en:f39f6695-->
Cùng công cụ lấy giới hạn đó xử lý được hàm dưới dấu tích phân bùng nổ ra vô cùng tại một đầu mút: $\int_0^1 f\,dx=\lim_{a\to0^+}\int_a^1 f\,dx$. Đối với hàm lũy thừa $x^{-s}$, điều kiện hội tụ đảo chiều:

<!--en:702f2a49-->
trong khi tích phân phân kỳ khi $s\ge1$. Chẳng hạn tại $s=\tfrac12$, hàm $x^{-1/2}$ vọt lên vô cùng tại $0$, thế nhưng diện tích bên dưới nó chỉ bằng $2$. Ở gần vô cùng, hàm lũy thừa phải giảm nhanh hơn $1/x$ mới có diện tích hữu hạn; ở gần điểm không, nó phải tăng chậm hơn $1/x$.

<!--en:b26a8fb9-->
Khi xấp xỉ số một tích phân suy rộng, hai nguồn sai số tách biệt cùng xuất hiện: ta cắt cụt miền lấy tích phân tại một cận hữu hạn $b$ và cộng các lát cắt có bề rộng hữu hạn $\epsilon$. Với $\int_0^\infty e^{-x}\,dx = 1$, ta có thể tách bạch hai nguồn sai số này. Dưới đây chúng ta in tích phân từng phần chính xác $\int_0^b e^{-x}\,dx = 1-e^{-b}$ (từ nguyên hàm $-e^{-x}$) đặt cạnh tổng đầu mút trái với $\epsilon = 10^{-3}$.

<!--en:c1435161-->
Các tích phân trên đoạn hữu hạn chính xác hội tụ rất nhanh về $1$: *sai số cắt cụt* do dừng lại ở $b$ bằng $e^{-b}$, đã nhỏ hơn chữ số thập phân thứ sáu ngay tại $b=20$. Thế nhưng các tổng đầu mút trái lại dừng quanh $1.0005$ chứ không phải $1$. Phần lệch còn lại đó là *sai số rời rạc hóa*, chính là độ chệch của quy tắc đầu mút trái $\tfrac{\epsilon}{2}\bigl(f(0)-f(b)\bigr)\to\tfrac{\epsilon}{2}=0.0005$. Ở bậc xấp xỉ đầu, hai sai số đơn giản cộng gộp vào nhau: đẩy $b$ lên cao loại bỏ sai số cắt cụt, còn thu nhỏ $\epsilon$ loại bỏ sai số rời rạc hóa.

<!--en:4c957a4a-->
### Tích phân từng phần

<!--en:6b0f29d6-->
Mỗi quy tắc lấy đạo hàm, khi đọc ngược qua quy tắc tính tích phân, đều sinh ra một quy tắc lấy tích phân tương ứng. Quy tắc đạo hàm tích trở thành công thức tích phân từng phần.

<!--en:27a6f6bf-->
Với hai hàm khả vi liên tục $u$ và $v$ trên $[a,b]$,

<!--en:ad961390-->
trong đó $[\,h(x)\,]_a^b$ là ký hiệu viết gọn cho $h(b)-h(a)$. Chứng minh chỉ gói gọn trong một dòng: theo quy tắc đạo hàm tích, $uv$ là một nguyên hàm của $u'v + uv'$, nên :eqref:`eq_mdl-ftc-eval` cho $\int_a^b (u'v + uv')\,dx = [\,u(x)v(x)\,]_a^b$, rồi trừ hai vế cho $\int_a^b u'v\,dx$ sẽ thu được :eqref:`eq_mdl-parts`.

<!--en:7e7f1d5d-->
Tác dụng của công thức này là chuyển đạo hàm từ nhân tử này sang nhân tử kia với cái giá là một số hạng biên. Cách làm này có lợi bất cứ khi nào biểu thức mới dưới dấu tích phân $u'v$ đơn giản hơn $uv'$. Chọn $u(x)=x$ và $v'(x)=e^{-x}$ (suy ra $u'=1$ và $v=-e^{-x}$), áp dụng :eqref:`eq_mdl-parts` trên $[0,b]$ rồi cho $b\to\infty$ ta được

<!--en:818d9f3f-->
Số hạng biên triệt tiêu vì $x e^{-x}\to 0$ tại cả hai đầu mút, để lại đúng tích phân suy rộng ta vừa tính ở trên. Tích phân này chính là kỳ vọng của phân phối mũ (:numref:`sec_mdl-distributions`).

<!--en:7d820ae9-->
Vì kỳ vọng là tích phân của tích hai hàm, một thủ thuật lặp đi lặp lại trong xác suất và học máy là chuyển đạo hàm khỏi nhân tử khó tính sang nhân tử dễ tính. Đường cong hình chuông phô diễn kỹ thuật này ở dạng trong sáng nhất. Hãy xét trọng số hình chuông chưa chuẩn hóa $w(z)=e^{-z^2/2}$, thỏa mãn $w'(z)=-z\,w(z)$. Giả sử $g$ khả vi liên tục sao cho $g(z)w(z)\to0$ khi $z\to\pm\infty$ và hai tích phân dưới đây cùng hội tụ. Lấy tích phân từng phần trên $[-a,b]$ rồi cho $a\to\infty$ và $b\to\infty$ độc lập nhau cho ta

<!--en:49d13c7a-->
Dưới trọng số hình chuông, phép nhân với $z$ có cùng hiệu lực như lấy đạo hàm của $g$. Cả hai giả thiết đều thỏa mãn với mọi đa thức $g$. Chọn $g(z)=z$ cho $\int z^2 w\,dz=\int w\,dz$: trung bình của $z^2$ dưới trọng số hình chuông bằng $1$, bất kể hằng số chuẩn hóa $\int w\,dz$ bằng bao nhiêu (chúng ta sẽ chứng minh nó bằng $\sqrt{2\pi}$ tại :eqref:`eq_mdl-normal-normalizer`). Chọn $g(z)=z^3$ cho $\int z^4 w\,dz=3\int z^2 w\,dz=3\int w\,dz$, nên trung bình của $z^4$ bằng $3$. Một khi chuẩn hóa $w$ thành mật độ chuẩn tắc $p=w/\sqrt{2\pi}$, đẳng thức trên trở thành $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$, được gọi là đồng nhất thức Stein cho phân phối chuẩn tắc. Chuyển đạo hàm từ nhân tử chưa biết sang nhân tử đã biết cũng là bước then chốt đứng sau phương pháp khớp hàm điểm (:numref:`sec_mdl-score-matching-diffusion-flow`, :cite:`Hyvarinen.2005`). Trong $\mathbb{R}^d$, quy tắc tương ứng dịch chuyển toán tử phân kỳ thay vì đạo hàm một chiều; :numref:`sec_mdl-dyn-vector-calculus` sẽ giới thiệu toán tử phân kỳ, toán tử Laplace và đồng nhất thức nhiều biến đó ngay tại nơi chúng lần đầu cần dùng tới.

<!--en:de0b02a1-->
### Phép đổi biến

<!--en:abb50eeb-->
Đọc ngược quy tắc dây chuyền qua quy tắc tính tích phân sinh ra quy tắc đổi biến. Giả sử $u$ khả vi liên tục trên $[a,b]$ và $f$ liên tục trên một khoảng chứa $u([a,b])$ với nguyên hàm $G$. Theo quy tắc dây chuyền, $(G\circ u)'(x)=f(u(x))\,u'(x)$, do đó

<!--en:b05fe747-->
Đọc từ phải sang trái, đây chính là **công thức đổi biến**

<!--en:ae4e6292-->
Diễn đạt bằng lời, một tích phân theo biến $y$ có thể viết lại thành tích phân theo biến $x$ miễn là ta nhân hàm dưới dấu tích phân với hệ số co giãn cục bộ $du/dx$. Lưu ý rằng $u$ thậm chí không cần đơn điệu.

<!--en:3389df6d-->
Xét một lát cắt mỏng duy nhất sẽ làm hệ số co giãn này trở nên hoàn toàn sáng tỏ. Chia $[a,b]$ thành các lát bề rộng $\epsilon$. Ánh xạ $u$ đưa lát cắt tại $x$ thành lát cắt có bề rộng xấp xỉ $\epsilon\,u'(x)$ tại $y=u(x)$, nơi đường cong có chiều cao $f(y)=f(u(x))$. Vì vậy diện tích của lát ảnh là $f(u(x))\,u'(x)\,\epsilon$, đúng bằng đại lượng mà tích phân theo $x$ cộng gộp (:numref:`fig_mdl-rect-transform`).

<!--en:6d9d886b-->
![Một dải hẹp qua phép đổi biến $y=u(x)$. Bên trái là phía biến $x$ (vế phải của công thức): dải hẹp bề rộng $\epsilon$ tại $x$ và chiều cao $f(u(x))$. Bên phải là phía biến $y$: ảnh của nó, có bề rộng $\epsilon\,u'(x)$ và cùng chiều cao. Để khớp hai diện tích cần nhân thêm hệ số $du/dx$.](../img/mdl-cal-rect-trans.svg)

<!--en:f8f236fc-->
Trong thực hành, phép đổi biến vận hành bằng cách nhận diện mẫu $f(u(x))\,u'(x)$ bên trong biểu thức dưới dấu tích phân. Trong $\int_0^1 x\,e^{-x^2}\,dx$, đặt $u(x)=x^2$ để có $u'(x)=2x$: hàm dưới dấu tích phân trở thành $\tfrac12 e^{-u(x)}u'(x)$, và

<!--en:a7c9b2bc-->
Ở đây nhân tử $x$ đã cung cấp đúng phần $u'(x)$ mà phép đổi biến cần. Nếu bỏ nhân tử $x$ ấy đi, ta còn lại $\int e^{-x^2}\,dx$, tích phân không có nguyên hàm sơ cấp và chính là tích phân đứng sau hằng số chuẩn hóa $1/\sqrt{2\pi}$ của đường cong hình chuông. Để tính nó ở :eqref:`eq_mdl-gaussian-integral`, chúng ta sẽ kiếm nhân tử còn thiếu bằng cách bước sang không gian hai chiều và chuyển sang tọa độ cực.

<!--en:ba1369f1-->
## Tích phân bội

<!--en:8734f6e5-->
Từ điểm này trở đi, chúng ta trích dẫn không chứng minh hai định lý chuẩn mực lấy từ :cite:`Folland.1999`: định lý Fubini và công thức đổi biến nhiều biến.

<!--en:09f7dd6b-->
### Tích phân kép và định lý Fubini

<!--en:ee8a7b57-->
Vì con đường tính $\int e^{-x^2}\,dx$ đi vòng qua không gian hai chiều, trước tiên chúng ta mở rộng phép lấy tích phân từ các đoạn thẳng sang các miền trên mặt phẳng. Hãy xét mặt chuông hai chiều $f(x,y)=e^{-x^2-y^2}$ trên hình vuông $[-2,2]^2$, bao bọc một khối thể tích phía trên mặt phẳng đáy. Ta xấp xỉ thể tích ấy theo đúng cách đã xấp xỉ diện tích: lát mặt đáy bằng các ô vuông $\epsilon\times\epsilon$, dựng trên mỗi ô vuông một cột hình hộp có chiều cao $f$, rồi cộng thể tích các cột lại (:numref:`fig_mdl-bell-surface`). Với hàm $f$ trên hình chữ nhật $R=[a,b]\times[c,d]$, giới hạn của các tổng hình hộp này khi $\epsilon\to0$ là **tích phân kép** $\iint_R f(x,y)\,dx\,dy$, tức thể tích có dấu bên dưới mặt cong.

<!--en:499ce3ba-->
![Mặt chuông $z=e^{-x^2-y^2}$ trên hình vuông $[-2,2]^2$. Lát mặt đáy bằng các ô vuông $\epsilon\times\epsilon$ ($\epsilon=0.5$) và đặt lên mỗi ô một hình hộp chiều cao $f$ giúp xấp xỉ thể tích dưới mặt cong; dãy hình hộp tô nổi ứng với một giá trị $x$ cố định tương ứng với một tổng bên trong của định lý Fubini.](../img/mdl-cal-bell-surface.svg)

<!--en:6d0f838b-->
Làm sao tính được thể tích như vậy chỉ bằng các công cụ một chiều đã có? Bất kỳ tổng hữu hạn nào cũng có thể cộng gộp theo thứ tự tùy thích. Đánh chỉ số các ô lưới bằng $i$ dọc theo trục $x$ và $j$ dọc theo trục $y$, ta có thể cộng các hình hộp theo từng cột (:numref:`fig_mdl-sum-order`):

<!--en:3a56b328-->
Tổng bên trong chính là xấp xỉ đầu mút trái của $\int_c^d f(a+\epsilon i,y)\,dy$, diện tích thiết diện ngang của mặt cong tại $x=a+\epsilon i$ (cột được tô nổi trong :numref:`fig_mdl-bell-surface`), còn tổng bên ngoài lấy tích phân diện tích lát cắt đó dọc theo biến $x$.

<!--en:e74d833f-->
![Cộng gộp lưới gồm các ô $\epsilon\times\epsilon$ có góc tại $(a,c)$, đánh chỉ số bởi $i$ theo trục $x$ và $j$ theo trục $y$. (1) Cộng từng cột, với $i$ cố định, chạy theo $j$. (2) Cộng tổng của các cột từ trái sang phải. Đổi thứ tự một tổng hữu hạn không làm thay đổi kết quả; sự kiện rời rạc này là nền tảng của tích phân lặp.](../img/mdl-cal-sum-order.svg)

<!--en:30e9bdcd-->
Đổi thứ tự một tổng hữu hạn trên lưới là điều sơ cấp, nhưng để đảm bảo đẳng thức đó vẫn giữ nguyên sau phép qua giới hạn $\epsilon\to0$ thì cần một định lý kèm điều kiện đi cùng. **Định lý Fubini** phát biểu rằng nếu $f$ **khả tích tuyệt đối** trên $R$, nghĩa là $\iint_R|f(x,y)|\,dx\,dy<\infty$, thì tích phân kép bằng một trong hai tích phân lặp:

<!--en:efd8535c-->
Diễn đạt theo ngôn ngữ hình học, thể tích có thể tính theo từng lát cắt dọc theo chiều nào cũng được. Khi $f\ge0$, đẳng thức tương tự đúng mà không cần kiểm tra điều kiện khả tích nào cả, cho phép cả ba vế cùng bằng $+\infty$ (*định lý Tonelli*). Nhờ vậy các hàm mật độ xác suất, mất mát bình phương và những hàm không âm khác dưới dấu tích phân không cần bước kiểm tra này; tuy nhiên, với hàm có dấu đổi chiều, ta bắt buộc phải kiểm tra $\iint|f|<\infty$ trước tiên. Định lý Fubini luôn hiện diện mỗi khi ta lấy biên một biến ra khỏi mật độ đồng thời hoặc hoán đổi kỳ vọng với một tích phân khác.

<!--en:aaaf16c2-->
Trường hợp riêng gặp thường xuyên nhất là hàm dưới dấu tích phân có dạng tích $f(x,y)=g(x)h(y)$. Vì $g(x)$ là hằng số đối với biến $y$, nó đưa thẳng ra ngoài tích phân trong, $\int_c^d g(x)h(y)\,dy=g(x)\int_c^d h(y)\,dy$, để lại

<!--en:94765d32-->
Một hàm dưới dấu tích phân có dạng tích được lấy tích phân tách riêng từng nhân tử. Điều then chốt là mặt chuông hai chiều tách được đúng theo cách này, $e^{-x^2-y^2}=e^{-x^2}e^{-y^2}$, và phép tính tích phân Gauss bên dưới dựa trên nhận xét đó.

<!--en:662d6769-->
Giả thiết khả tích tuyệt đối không phải thủ tục hình thức suông. Hãy xét $f(x,y)=(x^2-y^2)/(x^2+y^2)^2$ trên $[0,1]^2$. Lấy đạo hàm nhanh cho thấy $\partial_y\bigl(y/(x^2+y^2)\bigr)=f(x,y)$, nên quy tắc tính tích phân cho $\int_0^1 f(x,y)\,dy=\frac1{1+x^2}$ với $x>0$, rồi lấy tích phân theo $x$ thu được $\int_0^1\frac{dx}{1+x^2}=\arctan 1=\frac\pi4$. Thế nhưng $f(x,y)=-f(y,x)$, nên lấy tích phân theo thứ tự ngược lại cho $-\frac\pi4$. Hai thứ tự bất đồng vì $\iint|f|=\infty$: gần gốc tọa độ, $|f|$ tăng như nghịch đảo bình phương khoảng cách nên tổng thể tích phân kỳ.

<!--en:2242680f-->
Khi miền $D$ không phải hình chữ nhật, $\int_D f(\mathbf x)\,d\mathbf x$ được định nghĩa nhờ *mở rộng bằng không*: đặt $f$ bằng $0$ bên ngoài $D$ rồi lấy tích phân trên một hình chữ nhật bất kỳ chứa $D$.

<!--en:58d9221d-->
### Đổi biến trong không gian nhiều chiều

<!--en:5ead0ade-->
Hệ số co giãn một chiều $du/dx$ mở rộng tự nhiên lên số chiều cao hơn, và các ánh xạ tuyến tính đã cho thấy ngay hình thái mà nó phải mang. Một ánh xạ tuyến tính co giãn mọi diện tích hay thể tích theo giá trị tuyệt đối của định thức của nó (:numref:`sec_mdl-linear-maps`), trong khi dấu của định thức chỉ phản ánh định hướng. Chẳng hạn, ánh xạ $\boldsymbol\phi(u,v)=(au,bv)$ với $a,b>0$ có định thức $ab$ và kéo giãn hình tròn đơn vị (diện tích $\pi$) thành hình elip $x^2/a^2+y^2/b^2\le1$, có diện tích vì thế bằng $\pi ab$.

<!--en:5cd0035a-->
Về mặt cục bộ, một ánh xạ phi tuyến trơn trông giống ánh xạ tuyến tính, với ma trận Jacobi đóng vai trò xấp xỉ tuyến tính; hệ số co giãn thể tích chỉ đơn giản biến thiên từ điểm này sang điểm khác. Giả sử $\Omega\subseteq\mathbb{R}^n$ là tập mở và $\boldsymbol{\phi}:\Omega\to\mathbb{R}^n$ là một **vi đồng phôi lớp $C^1$** lên ảnh của nó: $\boldsymbol{\phi}$ khả vi liên tục, đơn ánh và ma trận Jacobi $\mathbf J_{\boldsymbol\phi}$ (ma trận các đạo hàm riêng từ :numref:`sec_mdl-matrix-calculus`) thỏa mãn $\det\mathbf J_{\boldsymbol\phi}(\mathbf{x})\neq 0$ ở mọi nơi trên $\Omega$. Tính đơn ánh ngăn ánh xạ gấp không gian chồng lên chính nó, còn định thức khác không ngăn nó ép dẹt một miền xuống số chiều thấp hơn. Dưới các điều kiện này, với mọi hàm khả tích tuyệt đối $f$,

<!--en:584659ed-->
Một hình lập phương vô cùng bé thể tích $d\mathbf x$ tại $\mathbf x$ được ánh xạ thành một hình hộp xiên vô cùng bé có thể tích $|\det\mathbf J_{\boldsymbol\phi}(\mathbf x)|\,d\mathbf x$ tại $\mathbf y=\boldsymbol\phi(\mathbf x)$, và định thức Jacobi hiệu chỉnh hàm dưới dấu tích phân theo độ biến dạng cục bộ đó. :numref:`fig_mdl-cov-jacobian` đặt hai bức tranh một chiều và hai chiều cạnh nhau.

<!--en:6c4f198b-->
![Trái: phép đổi biến một chiều co giãn đoạn thẳng độ dài $\epsilon$ theo hệ số $u'(x)$. Phải: trong không gian hai chiều, ánh xạ tuyến tính $\boldsymbol\phi$ biến hình vuông đơn vị thành hình bình hành có diện tích bằng hệ số thể tích $|\det\mathbf J_{\boldsymbol\phi}|$.](../img/mdl-cal-cov-jacobian.svg)

<!--en:df3cacee-->
Vì sao :eqref:`eq_mdl-change_var_nd` mang dấu giá trị tuyệt đối $|\det\mathbf J_{\boldsymbol\phi}|$ thay vì $\det\mathbf J_{\boldsymbol\phi}$? Bởi vì vế trái lấy tích phân trên một tập hợp không định hướng chứ không phải giữa hai đầu mút có thứ tự. Trong không gian một chiều, thứ tự của hai cận mang thông tin về dấu: nếu $u$ nghịch biến thì hai cận trong :eqref:`eq_mdl-change_var` chạy ngược chiều trong khi $u'<0$, nên hai dấu trừ triệt tiêu nhau và ta có thể tương đương lấy tích phân trên đoạn ảnh kèm $|u'|$. Các miền trong $\mathbb R^n$ không có thứ tự tự nhiên nào như vậy, nên chỉ dạng không dấu này mới tổng quát hóa được.

<!--en:040fad8b-->
Khi $f$ là hàm mật độ xác suất, :eqref:`eq_mdl-change_var_nd` cho biết hàm mật độ biến đổi thế nào qua một ánh xạ khả nghịch trơn, và đó chính là cách dòng chuẩn hóa tính mật độ đầu ra của nó (:numref:`sec_mdl-joint-distributions`).

<!--en:b84cc57e-->
### Tích phân Gauss

<!--en:5186e4a4-->
Hằng số chuẩn hóa $1/\sqrt{2\pi}$ của đường cong hình chuông xuất phát từ tích phân một chiều $\int_{-\infty}^\infty e^{-x^2}\,dx$. Ở đây định lý cơ bản không thể đem lại biểu thức dạng đóng: nguyên hàm chắc chắn tồn tại vì $e^{-x^2}$ liên tục, nhưng đó là một hàm mới về bản chất, không thể viết qua các hàm sơ cấp. Đáng ngạc nhiên thay, tích phân trên toàn trục thực vẫn tính được dưới dạng đóng nhờ đi vòng qua không gian hai chiều. Lập luận chỉ gồm ba bước và là phép tính thanh thoát nhất trong toàn mục. (Sau khi chuẩn hóa, nguyên hàm đó chính là **hàm sai số** $\operatorname{erf}(x)=\frac2{\sqrt\pi}\int_0^x
e^{-t^2}\,dt$, tiến về $1$ khi $x\to\infty$ theo kết quả ta sắp chứng minh; các thư viện chuẩn cung cấp hàm này dưới tên `math.erf`.)

<!--en:33d9b2c8-->
**I. Bình phương và tách nhân tử.** Trên hình vuông $[-b,b]^2$, quy tắc tích :eqref:`eq_mdl-fubini-product` cho $\iint_{[-b,b]^2}e^{-x^2-y^2}\,dx\,dy=\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2$. Cho $b\to\infty$ ở cả hai vế thu được

<!--en:bc724c0e-->
Bình phương của tích phân một chiều cần tính đơn giản là thể tích bên dưới mặt chuông hai chiều, và mặt cong ấy đối xứng quay quanh gốc tọa độ.

<!--en:fcdfe0e2-->
**II. Tọa độ cực.** Tính đối xứng quay gợi mở phép đổi sang tọa độ cực $\boldsymbol{\phi}(r,\theta)=(r\cos\theta, r\sin\theta)$ trên tập mở $\Omega=(0,\infty)\times(0,2\pi)$, nơi ánh xạ là đơn ánh. Định thức Jacobi của nó bằng

<!--en:e5f62053-->
Về mặt hình học, một ô tọa độ cực có cạnh xuyên tâm $dr$ và độ dài cung $r\,d\theta$ mang diện tích xấp xỉ $r\,dr\,d\theta$ (:numref:`fig_mdl-polar-cell`), phản ánh thực tế rằng các ô nằm xa gốc tọa độ hơn thì mở rộng hơn. Điểm mấu chốt là nhân tử $r$ này cung cấp đúng nhân tử $x$ còn thiếu trong ví dụ đổi biến $\int_0^1 x\,e^{-x^2}\,dx$ trước đó.

<!--en:6f513685-->
![Lưới tọa độ cực với một ô được tô đậm: cạnh xuyên tâm $dr$ và cạnh cung tròn $r\,d\theta$, cho diện tích xấp xỉ $r\,dr\,d\theta$. Chuyển sang tọa độ cực nhân biểu thức dưới dấu tích phân với $|\det\mathbf J_{\boldsymbol\phi}|=r$.](../img/mdl-cal-polar-cell.svg)

<!--en:22ad8e1d-->
**III. Lấy tích phân.** Áp dụng :eqref:`eq_mdl-change_var_nd` và dùng nguyên hàm $-\tfrac12 e^{-r^2}$ của $r e^{-r^2}$, ta thu được

<!--en:5952535a-->
Lấy căn bậc hai dương của :eqref:`eq_mdl-gauss-square` cho ta

<!--en:d9296166-->
Như vậy tổng diện tích bên dưới đường cong $e^{-x^2}$ bằng $\sqrt\pi\approx 1.7725$.

<!--en:678379d4-->
Ba điểm kỹ thuật làm cho lập luận trên hoàn toàn chặt chẽ. Thứ nhất, vì hàm dưới dấu tích phân không âm, tích phân trên các hình vuông mở rộng dần và trên các hình tròn mở rộng dần hội tụ về cùng một giới hạn: mỗi hình tròn đều nằm lọt trong một hình vuông nào đó và mỗi hình vuông đều nằm lọt trong một hình tròn nào đó, nên hình dạng của miền mở rộng không làm thay đổi giới hạn. Thứ hai, ánh xạ tọa độ cực bỏ sót tia không âm $\theta=0$, vốn có diện tích bằng không nên không đóng góp gì vào tích phân. Thứ ba, ta áp dụng công thức đổi biến trên các hình chữ nhật bị chặn $(0,b)\times(0,2\pi)$, nơi hàm dưới dấu tích phân bị chặn và liên tục, rồi mới cho $b\to\infty$ sau cùng.

<!--en:f5bd54cd-->
Hằng số chuẩn hóa của phân phối chuẩn tắc giờ suy ra ngay chỉ bằng một phép đổi biến duy nhất. Đặt $z=\sqrt2\,x$ trong :eqref:`eq_mdl-change_var` cho ta

<!--en:5177a623-->
Chia hàm hình chuông $e^{-z^2/2}$ cho $\sqrt{2\pi}\approx 2.5066$ sẽ chuẩn hóa tổng diện tích của nó về $1$, và đó chính là nguồn gốc của hằng số trong mật độ chuẩn tắc.

<!--en:f6e8e65f-->
Hãy kiểm tra bước I bằng tính toán số: liệu các hình vuông mở rộng $[-b,b]^2$ có thực sự phủ kín mặt phẳng và hội tụ về $\pi$ hay không? Đoạn mã dưới đây tính tổng trên lưới hai chiều phủ $[-b,b]^2$ tại $\epsilon=0.01$ đặt cạnh thể tích hình vuông chính xác $\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2=\pi\operatorname{erf}(b)^2$ và giá trị giới hạn $\pi$.

<!--en:a54b9382-->
Các tổng trên lưới bám sát $\pi\operatorname{erf}(b)^2$ và tiến lên tới $\pi$; ngay ở $b=3$, phần thể tích còn sót lại bên ngoài hình vuông chỉ khoảng $10^{-4}$. Sự trùng khớp tới bốn chữ số thập phân hoặc hơn ngay tại $\epsilon=0.01$ có lời giải thích rất đơn giản: với hàm chẵn trên khoảng đối xứng, độ chệch bậc nhất của quy tắc đầu mút trái $\tfrac\epsilon2\bigl(f(-b)-f(b)\bigr)$ triệt tiêu đồng nhất.

<!--en:62dbbb81-->
Giờ ta cũng tính được ngay xác suất chuẩn tắc $P(-1\le Z\le1)\approx0.68$. Đổi biến $z=\sqrt2\,t$ biến diện tích dưới đường cong $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ thành giá trị của hàm sai số:

<!--en:90ddfaba-->
Cả hai câu hỏi đặt ra từ đầu về đường cong hình chuông đến đây đã có lời giải, và nghịch lý bề ngoài rằng $p(0)\approx 0.40$ trong khi $P(Z=0)=0$ cũng tan biến: hàm mật độ đo xác suất trên một đơn vị độ dài, còn một điểm đơn lẻ là khoảng có độ dài bằng không.

<!--en:2db71535-->
Chỉ còn một câu hỏi từ phần mở đầu vẫn để ngỏ. Huấn luyện mô hình thông qua lấy mẫu ngẫu nhiên đòi hỏi phải biết một diện tích thuộc dạng này thay đổi ra sao khi tham số của hàm mật độ dịch chuyển, và để làm điều đó ta cần lấy đạo hàm của tích phân.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:c5d3a035-->
Tích phân xác định là giới hạn của tổng các lát cắt mỏng, đo diện tích có dấu dưới một đường cong. Định lý cơ bản của giải tích thay thế giới hạn đó bằng phép tìm nguyên hàm: vì hàm diện tích tích lũy thỏa mãn $F'=f$, bất kỳ nguyên hàm $G$ nào cũng cho $\int_a^b f\,dx=G(b)-G(a)$. Tích phân từng phần và phép đổi biến lần lượt là quy tắc đạo hàm tích và quy tắc dây chuyền đọc theo chiều ngược lại. Trong không gian nhiều chiều, định lý Fubini đưa tích phân thể tích về các tích phân một chiều lặp, còn hệ số co giãn khi đổi biến trở thành $|\det\mathbf J_{\boldsymbol\phi}|$, tức độ biến dạng thể tích cục bộ; kết hợp với tọa độ cực, công thức này cho $\int_{-\infty}^\infty e^{-x^2}\,dx=\sqrt\pi$ và hằng số chuẩn hóa $\sqrt{2\pi}$ của phân phối chuẩn tắc.

<!--en:2294243a-->
## Bài tập

<!--en:70d37b4c-->
1. **Hàm kích hoạt dưới dạng diện tích tích lũy.** Gọi $H$ là hàm bậc thang đơn vị, với $H(t)=1$ khi $t>0$ và $H(t)=0$ khi $t\le 0$. Gọi $\phi(t)=e^{-t^2/2}/\sqrt{2\pi}$ là mật độ Gauss chuẩn tắc và $\Phi(x)=\int_{-\infty}^x \phi(t)\,dt$ là hàm phân phối của nó.
    1. Hãy chứng minh rằng $\int_{-\infty}^{x} H(t)\,dt=\mathrm{ReLU}(x)$. Giả thiết nào của định lý cơ bản :eqref:`eq_mdl-ftc` không thỏa mãn tại $x=0$? Hai đạo hàm một phía của tích phân tại điểm đó bằng bao nhiêu?
    1. Hãy viết $\Phi(x)=\Phi(0)+\int_0^x \phi(t)\,dt$ để kết luận rằng $\Phi'=\phi$. Sau đó hãy đổi biến $t=\sqrt2\,s$ để chứng minh $\Phi(x)=\tfrac12\bigl(1+\operatorname{erf}(x/\sqrt2)\bigr)$.
    1. Hàm kích hoạt GELU ở :numref:`sec_mlp` là $x\Phi(x)$. Hãy suy ra đạo hàm của nó, tìm các điểm nơi đạo hàm đạt giá trị lớn nhất và nhỏ nhất, rồi tính giá trị tại đó bằng `math.erf`. Hệ số góc của GELU nằm trong khoảng nào, và khoảng đó so với hai hệ số góc $0$ và $1$ của ReLU ra sao?
   :exlabel:`ex_mdl-integral-calculus-activation-areas`

<!--en:06b2d838-->
1. **Đuôi nặng.** *Mật độ Pareto* với chỉ số đuôi $\alpha>0$ là $p(x)=\alpha x^{-\alpha-1}$ khi $x\ge 1$ và $p(x)=0$ trong trường hợp ngược lại. *Mật độ Cauchy* là $p(x)=\tfrac{1}{\pi(1+x^2)}$ trên $\mathbb R$.
    1. Hãy chứng minh mật độ Pareto được chuẩn hóa với mọi $\alpha>0$. Với những giá trị $\alpha$ nào thì $\mathbb{E}[X]$ và $\mathbb{E}[X^2]$ hữu hạn? Hãy tính $\mathbb{E}[X]$ khi nó hữu hạn.
    1. Hãy chứng minh mật độ Cauchy được chuẩn hóa bằng cách dùng nguyên hàm $\arctan x$ của $\tfrac{1}{1+x^2}$.
    1. Hãy chứng minh $\int_{-b}^{b} x\,p(x)\,dx=0$ đối với mật độ Cauchy và mọi $b>0$. Vì sao mật độ Cauchy vẫn không có kỳ vọng theo định nghĩa của $\int_{-\infty}^{\infty}$ ngay sau :eqref:`eq_mdl-improper`? Đại lượng $\int_0^b x\,p(x)\,dx$ tăng nhanh như thế nào theo $b$?
   :exlabel:`ex_mdl-integral-calculus-heavy-tails`

<!--en:2abfc861-->
1. **Hàm Gamma qua tích phân từng phần.** *Hàm Gamma* được định nghĩa là $\Gamma(t)=\int_0^\infty u^{t-1}e^{-u}\,du$. Khi $t<1$, hàm dưới dấu tích phân không bị chặn tại $u=0$, và tích phân gần $0$ được định nghĩa qua giới hạn $\int_0^1=\lim_{a\to 0^+}\int_a^1$, như trong :numref:`subsec_mdl-improper-integrals`.
    1. Với những giá trị $t$ nào thì tích phân hội tụ tại $u=0$? Hãy đối chiếu điều kiện này với tiêu chuẩn hội tụ của $\int_0^1x^{-s}\,dx$ trong :numref:`subsec_mdl-improper-integrals`.
    1. Hãy lấy tích phân từng phần :eqref:`eq_mdl-parts` với $t>0$ tổng quát để chứng minh $\Gamma(t+1)=t\,\Gamma(t)$, rồi suy ra $\Gamma(n+1)=n!$ với mọi số nguyên $n\ge 0$. Lập luận đã dùng điều kiện $t>0$ ở chỗ nào? Hãy vận dụng kết quả này để tính phương sai của mật độ mũ $e^{-u}$ trên $u\ge 0$, phân phối mà kỳ vọng đã được tính trong :numref:`subsec_mdl-integration-by-parts`.
    1. Hãy đổi biến $u=x^2$ và dùng tích phân Gauss :eqref:`eq_mdl-gaussian-integral` để tính $\Gamma(\tfrac12)$.
    1. Áp dụng quy tắc tích :eqref:`eq_mdl-fubini-product` liên tiếp $d$ lần cho $\int_{\mathbb R^d}e^{-\|\mathbf x\|^2}\,d\mathbf x=\pi^{d/2}$. Ở dạng tọa độ cầu, cùng tích phân ấy bằng $S_{d-1}\int_0^\infty r^{d-1}e^{-r^2}\,dr$, trong đó $S_{d-1}$ là diện tích mặt cầu đơn vị trong $\mathbb R^d$. Hãy chứng minh tích phân theo bán kính bằng $\tfrac12\Gamma(d/2)$ và suy ra $S_{d-1}=2\pi^{d/2}/\Gamma(d/2)$. Hãy lấy tích phân $S_{d-1}r^{d-1}$ theo $r\in[0,1]$ để chứng minh hình cầu đơn vị có thể tích $V_d=\pi^{d/2}/\Gamma(d/2+1)$. Hãy tính $V_d$ với $d\in\{1,2,3,5,10,20\}$ và giải thích vì sao $V_d\to0$. Một lưới điểm giữa gồm ba điểm trên mỗi trục của hình lập phương $[-1,1]^{10}$ có $3^{10}$ điểm; bao nhiêu phần trong số đó nằm bên trong hình cầu đơn vị, và điều ấy nói lên gì về các lưới điểm ở số chiều cao?
   :exlabel:`ex_mdl-integral-calculus-gamma-function`

<!--en:f960e2d3-->
1. **Hoán đổi thứ tự lấy tích phân.** Định lý Fubini :eqref:`eq_mdl-fubini`, kết hợp với phép mở rộng bằng không cho những miền không phải hình chữ nhật, cho phép ta chọn thứ tự lấy tích phân.
    1. Tích phân bên trong của $\int_0^1\bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ không có nguyên hàm sơ cấp. Hãy phác họa miền tam giác lấy tích phân, đảo thứ tự lấy tích phân và tính giá trị dưới dạng đóng.
    1. Giả sử $X\ge 0$ có hàm mật độ $p$. Hãy viết $x=\int_0^x dt$ bên trong $\mathbb{E}[X]=\int_0^\infty x\,p(x)\,dx$ rồi hoán đổi hai tích phân để chứng minh $\mathbb{E}[X]=\int_0^\infty P(X>t)\,dt$. Vì sao phép hoán đổi vẫn hợp lệ ngay cả khi $\mathbb{E}[X]=\infty$? Hãy kiểm tra công thức trên mật độ $\lambda e^{-\lambda x}$ với $x\ge 0$.
   :exlabel:`ex_mdl-integral-calculus-order-of-integration`

<!--en:b46b3b27-->
1. **Hằng số chuẩn hóa và mômen phân phối Gauss.** Nội dung bài học đã chuẩn hóa phân phối chuẩn tắc và tính các mômen của nó nhờ đồng nhất thức Stein :eqref:`eq_mdl-stein-1d` cho trọng số hình chuông. Xét $p(x)=\tfrac{1}{\sqrt{2\pi\sigma^2}}\exp\bigl(-\tfrac{(x-\mu)^2}{2\sigma^2}\bigr)$ với $\sigma>0$.
    1. Hãy đổi biến $x=\mu+\sigma z$ và dùng :eqref:`eq_mdl-normal-normalizer` để chứng minh $p$ đã được chuẩn hóa. Mật độ $\tfrac{1}{\sqrt\pi}e^{-x^2}$ ứng với các giá trị $\mu$ và $\sigma^2$ nào?
    1. Giả sử $X$ có mật độ $p$, và giả sử $g$ khả vi liên tục sao cho $g(x)\,p(x)\to 0$ khi $x\to\pm\infty$. Hãy dùng đẳng thức $p'(x)=-\tfrac{x-\mu}{\sigma^2}\,p(x)$ cùng tích phân từng phần để chứng minh rằng

       $$\mathbb{E}\bigl[(X-\mu)\,g(X)\bigr]=\sigma^2\,\mathbb{E}\bigl[g'(X)\bigr].$$

       Từ đó hãy suy ra $\mathbb{E}[(X-\mu)^2]=\sigma^2$ và $\mathbb{E}[(X-\mu)^4]=3\sigma^4$.
    1. Giả sử $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ là ma trận hiệp phương sai kích thước $d\times d$ với $\mathbf L$ khả nghịch. Hãy dùng phép đổi biến $\mathbf x=\mathbf L\mathbf z$ trong :eqref:`eq_mdl-change_var_nd` cùng quy tắc tích :eqref:`eq_mdl-fubini-product` để chứng minh rằng

       $$\int_{\mathbb R^d}\exp\bigl(-\tfrac12\mathbf x^\top\boldsymbol\Sigma^{-1}\mathbf x\bigr)\,d\mathbf x=(2\pi)^{d/2}\,(\det\boldsymbol\Sigma)^{1/2}.$$
   :exlabel:`ex_mdl-integral-calculus-gaussian-normalizers`

<!--en:f9848e28-->
[Thảo luận](https://d2l.discourse.group/t/414)

<!--en:ef7207b9-->
[Thảo luận](https://d2l.discourse.group/t/1092)

<!--en:575bcd2a-->
[Thảo luận](https://d2l.discourse.group/t/1093)

<!--en:575bcd2a-2-->
[Thảo luận](https://d2l.discourse.group/t/1093)

<!--en:27621000-->
Giải tích tích phân<br>**tổng Riemann · định lý cơ bản · tích phân suy rộng · tích phân từng phần và đổi biến · định lý Fubini · định thức Jacobi · tích phân Gauss**

<!--en:edca331b-->
::: {.slide title="Vì sao xác suất liên tục đòi hỏi phép lấy tích phân"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:48151c5e-->
- **Nghịch lý phân phối chuẩn tắc:** Với $Z \sim \mathcal{N}(0, 1)$, chiều cao mật độ đạt đỉnh tại $p(0) \approx 0.40$, nhưng xác suất tại một điểm đơn lẻ lại bằng $P(Z = 0) = 0$; chỉ các khoảng mới mang diện tích dương ($P(-1 \le Z \le 1) = \int_{-1}^1 p(z)\,dz \approx 0.683$).

<!--en:75e695cd-->
- **Hai câu hỏi nền tảng:** Làm thế nào để tính tích phân xác định qua nguyên hàm, và vì sao $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi}$?

<!--en:36944eab-->
::: {.slide title="Tổng Riemann: cắt diện tích thành các hình chữ nhật mỏng"}

<!--en:7bf231b4-->
[Tích phân xác định]{.kicker}

<!--en:8ff882e6-->
- **Hình chữ nhật đầu mút trái cho $f(x) = x^2$ trên $[0, 1]$:** Chia $[0, 1]$ thành $N$ lát có bề rộng $\epsilon = 1/N$ cho tổng dạng đóng chính xác:
  $$\sum_{i=0}^{N-1} \frac{1}{N}\left(\frac{i}{N}\right)^2 = \frac{1}{3} - \frac{1}{2N} + \frac{1}{6N^2}$$
  hội tụ về $\tfrac{1}{3}$ với sai số bậc nhất $\approx \tfrac{1}{2N} = \tfrac{\epsilon}{2}$.

<!--en:caa36b8e-->
- **Tích phân Riemann tổng quát:** Hàm bị chặn $f$ **khả tích Riemann** trên $[a, b]$ nếu mọi tổng phân hoạch gắn điểm đánh dấu $\sum_{i=1}^N f(\xi_i)(x_i - x_{i-1})$ đều hội tụ về cùng giới hạn $\int_a^b f(x)\,dx$ khi bề rộng lát lớn nhất $\|P\| \to 0$.

<!--en:dfb5bd3a-->
::: {.slide title="Sai số rời rạc hóa bậc nhất của tổng đầu mút trái"}

<!--en:2659a6a2-->
[Tốc độ hội tụ]{.kicker}

<!--en:fcb33cec-->
Trên tích phân xuyên suốt $\int_0^2 \frac{x}{1 + x^2}\,dx = \tfrac{1}{2}\log 5 \approx 0.804719$, giảm bề rộng lát cắt $\epsilon$ đi mười lần cũng làm giảm sai số tổng đầu mút trái đi mười lần:

<!--en:f234c9c0-->
**Vì sao sai số bằng $\tfrac{\epsilon}{2}(f(a) - f(b)) = -0.2\epsilon$:** Cộng phần tam giác dôi ra $\tfrac{\epsilon^2}{2}f'(x_i)$ phía trên mỗi hình chữ nhật đầu mút trái cho $\tfrac{\epsilon}{2}\int_a^b f'(x)\,dx = \tfrac{\epsilon}{2}(f(b) - f(a))$.

<!--en:3780589b-->
::: {.slide title="Diện tích có dấu và tính đơn điệu của tích phân"}

<!--en:0f14c9c2-->
[Tính chất tích phân]{.kicker}

<!--en:ee3352e6-->
- **Diện tích có dấu phía trên và phía dưới trục hoành:** Các thùy nằm dưới trục hoành ($f(\xi_i) < 0$) đi vào tổng Riemann với chiều cao âm và trừ bớt vào tổng diện tích.

<!--en:e11b39e4-->
- **Cận có định hướng:** Lấy tích phân từ phải sang trái làm đổi dấu bề rộng lát cắt, nên $\int_b^a f(x)\,dx = -\int_a^b f(x)\,dx$.

<!--en:ec2341a2-->
- **Tính đơn điệu:** Nếu $f(x) \le g(x)$ ở mọi nơi trên $[a, b]$ thì mọi tổng gắn điểm đánh dấu của $f$ đều bị chặn bởi tổng của $g$, do đó $\int_a^b f(x)\,dx \le \int_a^b g(x)\,dx$.

<!--en:c52ad75a-->
::: {.slide title="Tính cộng tính trên khoảng và hàm diện tích tích lũy"}

<!--en:a70c85ab-->
[Diện tích tích lũy]{.kicker}

<!--en:af432810-->
- **Cộng tính trên các đoạn con:** Mọi phân hoạch chứa $b \in [a, c]$ đều tách thành phân hoạch của $[a, b]$ và $[b, c]$, cho $\int_a^c f\,dx = \int_a^b f\,dx + \int_b^c f\,dx$.

<!--en:d359362d-->
- **Hàm diện tích tích lũy $F(x)$:** Cố định mốc $a$ và xem cận trên $x$ là biến số:
  $$F(x) = \int_a^x f(y)\,dy$$

<!--en:64049371-->
- **Mọi tích phân đều là hiệu của $F$:** Nhờ tính cộng tính, diện tích trên $[x_1, x_2]$ đơn giản là $\int_{x_1}^{x_2} f(x)\,dx = F(x_2) - F(x_1)$.

<!--en:43974c66-->
::: {.slide title="Định lý cơ bản của giải tích (FTC)"}

<!--en:9cf82324-->
[Tốc độ tích lũy diện tích]{.kicker}

<!--en:c5b466c7-->
- **Định lý (FTC phần 1):** Giả sử $f$ khả tích Riemann trên $[a, b]$ và đặt $F(x) = \int_a^x f(y)\,dy$. Tại mọi điểm trong $x \in (a, b)$ nơi $f$ liên tục, hàm $F$ khả vi và
  $$\frac{dF}{dx}(x) = f(x)$$

<!--en:cce2750c-->
- **Chứng minh kẹp nhờ tính đơn điệu và cộng tính:** Dịch nhẹ $x \mapsto x+\epsilon$ (với $\epsilon > 0$) cộng thêm một dải hẹp $F(x+\epsilon) - F(x) = \int_x^{x+\epsilon} f(y)\,dy$. Đặt $m_\epsilon = \inf_{[x, x+\epsilon]} f$ và $M_\epsilon = \sup_{[x, x+\epsilon]} f$, tính đơn điệu kẹp dải hẹp này giữa hai hình chữ nhật:
  $$m_\epsilon \le \frac{F(x+\epsilon) - F(x)}{\epsilon} \le M_\epsilon$$
  Do $f$ liên tục tại $x$, cả hai cận đều thỏa mãn $m_\epsilon, M_\epsilon \to f(x)$ khi $\epsilon \to 0$.

<!--en:26aad0cf-->
::: {.slide title="Quy tắc tính tích phân và cạm bẫy nguyên hàm kỳ dị"}

<!--en:08418c91-->
[Tính tích phân]{.kicker}

<!--en:a4e99498-->
- **Quy tắc tính (FTC phần 2):** Nếu $f$ liên tục trên $[a, b]$ và $G'(x) = f(x)$ với **mọi** $x \in [a, b]$, thì $\int_a^b f(x)\,dx = G(b) - G(a)$.

<!--en:da638df0-->
- **Ví dụ xuyên suốt:** $\int_0^2 \frac{x}{1+x^2}\,dx = [\tfrac{1}{2}\log(1+x^2)]_0^2 = \tfrac{1}{2}\log 5$.

<!--en:8afaec73-->
- **Bẫy nguyên hàm kỳ dị:** Viết $\int_{-1}^1 x^{-2}\,dx = [-1/x]_{-1}^1 = -2$ là sai vì $-1/x$ bùng nổ ra vô cùng tại $x = 0 \in [-1, 1]$.

<!--en:fbd21dda-->
::: {.slide title="Kiểm chứng hàm diện tích tích lũy trên đoạn [0, 2]"}

<!--en:2997b726-->
[Kiểm tra số]{.kicker}

<!--en:8f470d3b-->
Đối chiếu tổng đầu mút trái tích lũy $F(x) = \int_0^x \frac{y}{1+y^2}\,dy$ với $G(x) - G(0) = \tfrac{1}{2}\log(1+x^2)$ trên toàn bộ lưới $[0, 2]$ xác nhận rằng khoảng lệch lớn nhất nằm tại $x = 1$ (nơi $f(1) = \tfrac{1}{2}$ đạt đỉnh) và bằng $\tfrac{\epsilon}{2}f(1) = \tfrac{\epsilon}{4}$:

<!--en:df5925d0-->
::: {.slide title="Tích phân suy rộng và luật lũy thừa đuôi nặng"}

<!--en:7306033f-->
[Miền không bị chặn và điểm bùng nổ]{.kicker}

<!--en:5b390940-->
- **Ngưỡng hội tụ của luật lũy thừa:**
  - Đuôi không bị chặn $\int_1^\infty x^{-s}\,dx = \frac{1}{s-1}$ hội tụ khi và chỉ khi $s > 1$.
  - Điểm bùng nổ ở đầu mút $\int_0^1 x^{-s}\,dx = \frac{1}{1-s}$ hội tụ khi và chỉ khi $s < 1$.

<!--en:103ddd8a-->
- **Sự tồn tại mômen của phân phối đuôi nặng ($p(x) \propto x^{-s}$):** Chuẩn hóa được khi $s > 1$, có kỳ vọng hữu hạn khi $s > 2$ và có phương sai hữu hạn khi $s > 3$.

<!--en:b3cacb68-->
::: {.slide title="Sai số cắt cụt so với sai số rời rạc hóa"}

<!--en:524a4b8f-->
[Cạm bẫy cầu phương số]{.kicker}

<!--en:554f5dda-->
Xấp xỉ tích phân suy rộng $\int_0^\infty e^{-x}\,dx = 1$ trên lưới hữu hạn $[0, b]$ với bề rộng lát cắt $\epsilon = 10^{-3}$ đưa vào hai nguồn sai số độc lập: **sai số cắt cụt** miền lấy tích phân $e^{-b}$ và **sai số rời rạc hóa** lát cắt $\tfrac{\epsilon}{2} = 0.0005$:

<!--en:ef5683e2-->
Tăng cận cắt $b$ từ $1$ lên $20$ kéo sai số cắt cụt $e^{-b}$ xuống dưới $10^{-8}$, nhưng tổng đầu mút trái lại đi ngang ở $1.000500$: việc đẩy $b \to \infty$ không bao giờ làm giảm độ chệch rời rạc hóa $\tfrac{\epsilon}{2}(f(0) - 0) = 0.0005$.

<!--en:47fefa9b-->
::: {.slide title="Tích phân từng phần và đồng nhất thức Stein"}

<!--en:56883621-->
[Đảo ngược quy tắc đạo hàm tích]{.kicker}

<!--en:34809084-->
- **Tích phân từng phần:** $\int_a^b u(x)v'(x)\,dx = [u(x)v(x)]_a^b - \int_a^b u'(x)v(x)\,dx$.

<!--en:35b43f13-->
- **Đồng nhất thức Stein cho $w(z) = e^{-z^2/2}$ ($w' = -zw$):** Lấy tích phân từng phần biểu thức $g'(z)w(z)$ cho $\mathbb{E}[Z\,g(Z)] = \mathbb{E}[g'(Z)]$ với $Z \sim \mathcal{N}(0, 1)$, từ đó suy ra $\mathbb{E}[Z^2] = 1$ và $\mathbb{E}[Z^4] = 3$ mà không cần tìm nguyên hàm.

<!--en:404c679e-->
::: {.slide title="Đổi biến trong không gian một chiều"}

<!--en:4d85c067-->
[Đảo ngược quy tắc dây chuyền]{.kicker}

<!--en:93faff63-->
- **Quy tắc dây chuyền đọc ngược:** Nếu $G' = f$ thì $(G \circ u)'(x) = f(u(x))\,u'(x)$, nên quy tắc tính tích phân cho **công thức đổi biến một chiều**:
  $$\int_{u(a)}^{u(b)} f(y)\,dy = \int_a^b f(u(x))\,\frac{du}{dx}\,dx$$

<!--en:e4d8fa37-->
- **Hệ số co giãn hình học $du/dx$:** Lát cắt bề rộng $\epsilon$ tại $x$ ánh xạ thành lát ảnh tại $y = u(x)$ có bề rộng $\Delta y \approx u'(x)\epsilon$ và chiều cao $f(u(x))$.

<!--en:d3a0c459-->
- **Ví dụ minh họa:** Trong $\int_0^1 x e^{-x^2}\,dx$, đặt $y = u(x) = x^2$ ($dy = 2x\,dx$) cung cấp đúng nhân tử đạo hàm $u'(x)$ và cho kết quả $\tfrac{1}{2}\int_0^1 e^{-y}\,dy = \tfrac{1 - e^{-1}}{2} \approx 0.316$.

<!--en:727073f3-->
::: {.slide title="Tích phân kép và thể tích dưới mặt cong"}

<!--en:63c272e7-->
[Tích phân bội]{.kicker}

<!--en:8a433bfe-->
- **Từ đoạn thẳng sang hình chữ nhật $R = [a, b] \times [c, d]$:** Lát mặt phẳng đáy bằng các ô vuông $\epsilon \times \epsilon$ có diện tích $\epsilon^2$, dựng trên mỗi ô một cột thẳng đứng chiều cao $f(x_i, y_j)$ rồi lấy giới hạn khi $\epsilon \to 0$:
  $$\iint_R f(x, y)\,dx\,dy = \lim_{\epsilon \to 0} \sum_{i, j} \epsilon^2 f(x_i, y_j)$$

<!--en:0f081fb1-->
- **Thể tích có dấu:** Giống như trường hợp một chiều, miền có $f(x, y) > 0$ đóng góp thể tích dương và miền có $f(x, y) < 0$ đóng góp thể tích âm.

<!--en:b1b7e542-->
- **Mặt chuông Gauss hai chiều:** Mặt cong $z = e^{-x^2 - y^2}$ trên $[-2, 2]^2$ có tính đối xứng quay và phân tích được thành tích $e^{-x^2}e^{-y^2}$.

<!--en:08014634-->
::: {.slide title="Định lý Fubini và phân tích tích phân dạng tích"}

<!--en:a29e0d06-->
[Tích phân lặp]{.kicker}

<!--en:e2809f9b-->
- **Định lý Fubini:** Nếu $f$ **khả tích tuyệt đối** trên $R$ ($\iint_R |f| < \infty$), hoặc nếu $f \ge 0$ ở mọi nơi (**định lý Tonelli**), ta có thể tính tích phân kép bằng cách cắt lát theo bất kỳ thứ tự nào:
  $$\iint_R f(x,y)\,dx\,dy = \int_a^b\!\left(\int_c^d f(x,y)\,dy\right)dx$$

<!--en:c53c604c-->
- **Hàm dạng tích tách đôi hoàn toàn:** Khi $f(x, y) = g(x)h(y)$, nhân tử ngoài đưa ra khỏi tích phân trong nên $\iint_R g(x)h(y)\,dx\,dy = \bigl(\int_a^b g\,dx\bigr)\bigl(\int_c^d h\,dy\bigr)$.

<!--en:b9a1eaee-->
- **Vì sao điều kiện $\iint |f| < \infty$ quan trọng:** Với $f(x,y) = \frac{x^2-y^2}{(x^2+y^2)^2}$ trên $[0,1]^2$, tích phân $\iint |f| = \infty$ và hai thứ tự lấy tích phân cho hai giá trị trái ngược nhau ($+\frac{\pi}{4}$ so với $-\frac{\pi}{4}$).

<!--en:26d649a0-->
::: {.slide title="Đổi biến nhiều biến và định thức ma trận Jacobi"}

<!--en:665ad500-->
[Biến dạng thể tích trong R^n]{.kicker}

<!--en:a3a7cdc0-->
- **Từ hệ số co giãn một chiều $|u'(x)|$ đến hệ số thể tích $n$ chiều $|\det \mathbf{J}_{\boldsymbol{\phi}}|$:** Giả sử $\boldsymbol{\phi} : \Omega \to \mathbb{R}^n$ là một vi đồng phôi lớp $C^1$ (khả vi liên tục, đơn ánh, với $\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x}) \ne 0$ khắp nơi trên tập mở $\Omega$).

<!--en:d4ebffcd-->
- **Định lý đổi biến:** Với mọi hàm khả tích tuyệt đối $f$,
  $$\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_{\Omega} f(\boldsymbol{\phi}(\mathbf{x}))\,\bigl|\det \mathbf{J}_{\boldsymbol{\phi}}\bigr|\,d\mathbf{x}$$

<!--en:b8bcabae-->
- **Ý nghĩa hình học:** Về mặt cục bộ, $\boldsymbol{\phi}$ hành xử như ma trận Jacobi $\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})$ của nó, biến hình lập phương vô cùng bé thể tích $d\mathbf{x}$ thành hình hộp xiên có thể tích $|\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|\,d\mathbf{x}$.

<!--en:47376c4d-->
::: {.slide title="Biến đổi hàm mật độ trong dòng chuẩn hóa"}

<!--en:4eaa37a6-->
[Mô hình sinh sâu]{.kicker}

<!--en:7015dbbc-->
- **Bảo toàn khối lượng xác suất ($\mathbf{Y} = \boldsymbol{\phi}(\mathbf{X})$):** Đẳng thức $P(\mathbf{Y} \in \boldsymbol{\phi}(\Omega)) = P(\mathbf{X} \in \Omega)$ buộc $p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x}))\,|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})| = p_{\mathbf{X}}(\mathbf{x})$.

<!--en:9f20ada0-->
- **Công thức log-hợp lý chính xác:** $\log p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x})) = \log p_{\mathbf{X}}(\mathbf{x}) - \log|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|$.

<!--en:9c46888b-->
- **Hệ quả kiến trúc:** Các tầng dòng tam giác hoặc tầng ghép tính $\log|\det\mathbf{J}_{\boldsymbol{\phi}}|$ trong thời gian $O(n)$ thay vì $O(n^3)$.

<!--en:513e765a-->
::: {.slide title="Tính tích phân Gauss bằng tọa độ cực"}

<!--en:dfb5f10c-->
[Hằng số chuẩn hóa √(2π)]{.kicker}

<!--en:b29c4bfb-->
Vì $e^{-x^2}$ không có nguyên hàm sơ cấp, ta tính $I = \int_{-\infty}^\infty e^{-x^2}\,dx$ bằng cách bình phương nó thành tích phân hai chiều rồi đổi sang tọa độ cực $\boldsymbol{\phi}(r, \theta) = (r\cos\theta, r\sin\theta)$:

<!--en:4676b943-->
- **1. Bình phương và gộp nhân tử (Fubini):** $I^2 = \iint_{\mathbb{R}^2} e^{-x^2-y^2}\,dx\,dy$.

<!--en:d53f6f0f-->
- **2. Định thức Jacobi tọa độ cực:** Một ô cực có các cạnh $dr$ và $r\,d\theta$ mang hệ số thể tích $|\det \mathbf{J}_{\boldsymbol{\phi}}(r, \theta)| = r(\cos^2\theta + \sin^2\theta) = r$.

<!--en:42689474-->
- **3. Lấy tích phân nhờ nhân tử $r$ vừa xuất hiện:**
  $$I^2 = \int_0^{2\pi}\!\!\int_0^\infty r e^{-r^2}\,dr\,d\theta = 2\pi \cdot \frac{1}{2} = \pi$$
  Lấy căn bậc hai cho $I = \sqrt{\pi} \approx 1.7725$.

<!--en:963c915f-->
::: {.slide title="Phủ kín mặt phẳng và xác suất chuẩn tắc"}

<!--en:f989df99-->
[Kiểm chứng bằng mã]{.kicker}

<!--en:29733ffb-->
Đổi biến $z = \sqrt{2}\,x$ ($dz = \sqrt{2}\,dx$) trong $\int_{-\infty}^\infty e^{-x^2}\,dx = \sqrt{\pi}$ cho hằng số chuẩn hóa chuẩn tắc $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi} \approx 2.5066$ và $P(-1 \le Z \le 1) = \operatorname{erf}(1/\sqrt{2}) \approx 0.6827$:

<!--en:c6ff3f56-->
Vì sao tổng lưới hai chiều trên $[-b, b]^2$ tại $\epsilon = 0.01$ lại khớp với $\pi\operatorname{erf}(b)^2$ tới 6 chữ số dù quy tắc đầu mút trái thông thường có sai số $O(\epsilon)$? Với hàm chẵn trên đoạn đối xứng $[-b, b]$, độ chệch bậc nhất $\tfrac{\epsilon}{2}(f(-b) - f(b))$ triệt tiêu đồng nhất về không.

<!--en:a165e868-->
::: {.slide title="Kiểm tra khái niệm: giải tích tích phân"}

<!--en:b6d9a92f-->
[Ôn tập và thực hành]{.kicker}

<!--en:f1702164-->
Hãy kiểm tra mức độ nắm vững định lý cơ bản, công thức đổi biến và mômen phân phối Gauss:

<!--en:d7287dae-->
1. **GELU và ReLU dưới dạng tích phân:** Đặt $\phi(t) = \frac{1}{\sqrt{2\pi}}e^{-t^2/2}$ là mật độ chuẩn tắc và $\Phi(x) = \int_{-\infty}^x \phi(t)\,dt$ là hàm phân phối tích lũy của nó. Dùng định lý cơ bản và quy tắc đạo hàm tích, đạo hàm của hàm kích hoạt $\mathrm{GELU}$ với $\mathrm{GELU}(x) = x\Phi(x)$ bằng bao nhiêu?

<!--en:6cc9f463-->
2. **Đổi thứ tự lấy tích phân (Fubini):** Tích phân bên trong của $\int_0^1 \bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ không có nguyên hàm sơ cấp. Hãy đảo thứ tự lấy tích phân trên miền tam giác $0 \le y \le x \le 1$ và tính giá trị dạng đóng của nó.

<!--en:bec54e73-->
3. **Hằng số chuẩn hóa Gauss nhiều chiều:** Với ma trận hiệp phương sai $d$ chiều $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$ ($\det \mathbf{L} > 0$), hãy dùng phép đổi biến $\mathbf{x} = \mathbf{L}\mathbf{z}$ để tính $\int_{\mathbb{R}^d} \exp(-\tfrac{1}{2}\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x})\,d\mathbf{x}$.

<!--en:557b98b6-->
**Đáp án:**

<!--en:8f1e644c-->
1. Theo định lý cơ bản, $\Phi'(x) = \phi(x)$, nên quy tắc đạo hàm tích cho $\mathrm{GELU}'(x) = \Phi(x) + x\phi(x)$.

<!--en:6ef9a3ae-->
2. Miền tam giác $0 \le y \le x \le 1$ khi cắt lát theo phương thẳng đứng trở thành $0 \le x \le 1$ và $0 \le y \le x$: $\int_0^1 \bigl(\int_0^x e^{-x^2}\,dy\bigr)\,dx = \int_0^1 x e^{-x^2}\,dx = \tfrac{1}{2}(1 - e^{-1})$, vì tích phân trong theo biến $y$ cung cấp đúng nhân tử $x$ còn thiếu.

<!--en:292d4801-->
3. Dưới phép đổi biến $\mathbf{x} = \mathbf{L}\mathbf{z}$, ta có $|\det \mathbf{J}| = |\det \mathbf{L}| = (\det \boldsymbol{\Sigma})^{1/2}$ và $\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x} = \|\mathbf{z}\|_2^2$, nên định lý Fubini tách tích phân thành $(\det \boldsymbol{\Sigma})^{1/2}\prod_{i=1}^d \int_{-\infty}^\infty e^{-z_i^2/2}\,dz_i = (2\pi)^{d/2}(\det \boldsymbol{\Sigma})^{1/2}$.

<!--en:89076e84-->
::: {.slide title="Tóm tắt: bộ công cụ giải tích tích phân"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:9e71216e-->
| Định lý / kỹ thuật | Công thức toán học | Vai trò trong xác suất và học sâu |

<!--en:082cdf91-->
| **Tích phân xác định và độ chệch** | $\int_a^b f(x)\,dx = \lim_{\|P\|\to 0}\sum_i f(\xi_i)\Delta x_i$ | Độ chệch tổng đầu mút trái là $\tfrac{\epsilon}{2}(f(a)-f(b))$; triệt tiêu trên mặt chuông đối xứng |

<!--en:7954d658-->
| **Định lý cơ bản (FTC)** | $\frac{d}{dx}\int_a^x f(y)\,dy = f(x)$; $\int_a^b f(x)\,dx = G(b)-G(a)$ | Thay phép cộng lát cắt bằng tìm nguyên hàm ($G'=f$ trên $[a,b]$) |

<!--en:ba75b645-->
| **Tiêu chuẩn lũy thừa suy rộng** | $\int_1^\infty x^{-s}dx = \frac{1}{s-1}$ ($s>1$); $\int_0^1 x^{-s}dx = \frac{1}{1-s}$ ($s<1$) | Quy định khi nào phân phối đuôi nặng có kỳ vọng / phương sai hữu hạn |

<!--en:8c9a0c3b-->
| **Tích phân từng phần và Stein** | $\int_a^b u v'\,dx = [uv]_a^b - \int_a^b u'v\,dx$; $\mathbb{E}[g'(Z)] = \mathbb{E}[Z g(Z)]$ | Chuyển đạo hàm khỏi mật độ chưa biết (khớp hàm điểm, tính mômen) |

<!--en:5cb74a5b-->
| **Định lý Fubini** | $\iint_R f\,dx\,dy = \int_a^b(\int_c^d f\,dy)dx$ ($\iint\|f\|<\infty$ hoặc $f\ge 0$) | Lấy biên mật độ đồng thời; tách tích phân của các nhân tử độc lập |

<!--en:5083570e-->
| **Đổi biến $n$ chiều** | $\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_\Omega f(\boldsymbol{\phi}(\mathbf{x}))\|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})\|\,d\mathbf{x}$ | Hiệu chỉnh mật độ bằng $\log\|\det\mathbf{J}_{\boldsymbol{\phi}}\|$ trong dòng chuẩn hóa |

<!--en:b34ba343-->
| **Tích phân Gauss** | $\int_{-\infty}^\infty e^{-x^2}dx = \sqrt{\pi}$ $\implies$ $\int_{-\infty}^\infty e^{-z^2/2}dz = \sqrt{2\pi}$ | Chứng minh qua tọa độ cực 2 chiều ($\|\det\mathbf{J}\| = r$); chuẩn hóa $\mathcal{N}(0,1)$ |
