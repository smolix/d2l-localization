<!--en:546b4f5c-->
# Bộ giải số

<!--en:e43f4612-->
Bất cứ ai từng huấn luyện mạng nơ-ron hẳn đều đã chứng kiến một lượt chạy bùng nổ vì tốc độ học quá lớn. Ta rất dễ đổ lỗi cho bề mặt mất mát đầy những thung lũng dốc đứng và các vùng cao nguyên phẳng. Thế nhưng hiện tượng y hệt lại xảy ra ngay trên hàm mất mát đơn giản nhất có thể. Hạ gradient trên mặt chảo $\mathcal L(x)=25x^2$ thực hiện bước nhảy $x\leftarrow x-\eta\cdot 50x$, và với mọi tốc độ học vượt quá $\eta=0.04$, dãy điểm lặp tăng vọt không giới hạn dù mặt chảo chỉ có duy nhất một cực tiểu và chẳng có gì phức tạp. Nếu bản thân hàm mất mát không phải thủ phạm, thì vấn đề nằm ở đâu?

<!--en:91530045-->
Câu trả lời đến từ một lĩnh vực lâu đời hơn. Hạ gradient thực chất là cách giải từng bước phương trình vi phân $\dot x=-50x$, phương trình phát biểu rằng: hãy đi xuống dốc với tốc độ tỷ lệ thuận với độ dốc. Đây chính là phương trình suy giảm đã giải trong :numref:`sec_mdl-odes-solvers` nhưng nhanh gấp năm mươi lần, và nghiệm chính xác $x(t)=e^{-50t}x_0$ của nó tiến về không từ mọi điểm xuất phát. Vào năm 1768, Euler đề xuất giải phương trình như vậy bằng cách đi theo mũi tên vận tốc trong một khoảng thời gian ngắn $h$ rồi đọc lại mũi tên mới, và tốc độ học đóng đúng vai trò của $h$. Mỗi bước nhân $x$ với $1-50h$. Với $h=0.01$, hệ số nhân là $0.5$, nên nghiệm tính được tắt dần giống nghiệm thực. Với $h=0.05$, hệ số nhân là $-1.5$ trong khi hệ số chính xác là $e^{-2.5}=0.08$, khiến nghiệm tính được đổi dấu liên tục và phình ra. Bản thân phương trình hoàn toàn ổn định; các bước rời rạc mới bất ổn định. Ở mục trước, các trị riêng của phương trình cho biết chuyển động chính xác của hệ. Ở mục này, chính các trị riêng đó quyết định một bước nhảy được phép dài bao nhiêu khi bám theo chuyển động ấy.

<!--en:fa89fc08-->
Học sâu bắt gặp khoảng cách giữa phương trình liên tục và các bước rời rạc ở mọi nơi có bước lặp: trong hạ gradient (:numref:`sec_gd`), qua các tầng của mạng phần dư (:numref:`sec_resnet`), và trong các bộ lấy mẫu của mô hình khuếch tán lẫn khớp dòng (:numref:`sec_diffusion-samplers`). Mỗi bước của bộ lấy mẫu phải chạy mạng một hoặc hai lần, nên số bước quyết định trực tiếp chi phí sinh ra một bức ảnh.

<!--en:38fc6e00-->
Ba câu hỏi quyết định giá trị của một phương pháp giải từng bước. Nó đi chệch khỏi nghiệm thực bao xa? Làm sao để giảm độ lệch đó với cùng khối lượng tính toán? Và bước nhảy được phép dài tới đâu trước khi sai số phình to thay vì tắt dần? Hóa ra chỉ một đối tượng duy nhất trả lời trọn cả ba câu hỏi: hệ số mà mỗi bước nhân vào nghiệm – với Euler trên mặt chảo ở trên là $1-50h$. Cuối bài, chúng ta sẽ quay lại thuật toán hạ gradient để xem một bộ giải tốt hơn có đem lại lợi ích gì cho việc huấn luyện hay không.

<!--en:645cb1c5-->
## Euler tiến

<!--en:5d44593e-->
Một quỹ đạo bằng điểm xuất phát cộng với vận tốc tích lũy dọc đường. Trên một bước thời gian ngắn, đề xuất của Euler là xấp xỉ thô sơ nhất có thể: giả vờ rằng vận tốc giữ nguyên giá trị ở đầu bước trong suốt cả bước đó. Trước hết chúng ta hãy xem cách làm này cho kết quả thế nào trên một phương trình đã biết trước đáp số.

<!--en:0f030a11-->
Xét $\dot x=x$ từ $x_0=1$ đến $T=1$, bài toán có đáp số chính xác là $e=2.718$. Chia đoạn thời gian thành $n$ bước có độ dài $h=1/n$, và ở mỗi bước di chuyển theo vận tốc tại đầu bước: $x\leftarrow x+hx=(1+1/n)x$. Sau $n$ bước, $x_n=(1+1/n)^n$. Đây chính là giá trị của một đô la gửi lãi suất 100% một năm ghép lãi $n$ kỳ trong năm:

<!--en:de84b685-->
| sai số | 0.718 | 0.468 | 0.277 | 0.153 | 0.080 | 0.041 | 0.0037 |

<!--en:ef86f06a-->
Tỷ số giữa các sai số liên tiếp là $1.53,1.69,1.82,1.90,1.95$: tăng gấp đôi số bước ngày càng tiệm cận việc giảm một nửa sai số. Ngay cả khi ghép lãi hằng ngày, số tiền thu được vẫn thiếu hơn một phần ba xu so với $e$ đô la.

<!--en:e1d340b7-->
Ta đã từng gặp giới hạn hội tụ chậm chạp này. Biểu thức ghép lãi $(\mathbf I+t\mathbf A/n)^n$ trong :numref:`sec_mdl-odes-solvers` chính là phương pháp Euler trước khi được đặt tên: $n$ bước độ dài $t/n$ dọc theo một trường tuyến tính. Khai triển tìm được ở đó, $(1+\lambda t/n)^n\approx e^{\lambda t}\bigl(1-\tfrac{(\lambda t)^2}{2n}\bigr)$, cho ngay sai số của bài toán một đô la khi thay $\lambda t=1$: xấp xỉ $e/(2n)=1.36\,h$. Sai số tỷ lệ bậc nhất với $h$ được gọi là hội tụ bậc một.

<!--en:82b26256-->
Đối với trường tổng quát $\mathbf f(\mathbf x,t)$, với kích thước bước $h$ và lưới thời gian $t_n = nh$ (từ đây trở đi $n$ đếm số bước đã thực hiện), phương pháp **Euler tiến** có dạng

<!--en:6aeaa37c-->
Phương pháp này đi theo mũi tên tại điểm hiện tại trong khoảng thời gian $h$, sau đó mới đọc lại trường vector. Tương đương, đây là khai triển Taylor của nghiệm thực bị cắt cụt ngay sau số hạng tuyến tính, và sai số của một bước chính là số hạng đầu tiên bị bỏ đi. Nếu $\|\ddot{\mathbf{x}}(t)\| \le M$ dọc theo nghiệm thực, thì

<!--en:bc4a5936-->
Phần dư $\mathbf r_n$ gọi là **sai số cục bộ**: phần sai lệch mà một bước đơn lẻ đánh mất khi xuất phát đúng trên nghiệm thực. Thứ ta thực sự cần biết là **sai số toàn cục**, tức khoảng cách tới nghiệm thực sau khi đi hết toàn bộ các bước đến chân trời cố định $T$. Sai số cục bộ cỡ $h^2$ không đem lại sai số toàn cục cỡ $h^2$. Để đi tới $T$ cần $T/h$ bước; các sai số cục bộ cộng dồn lại, và mỗi bước sau còn có thể khuếch đại sai số đã mắc phải từ trước. Kết quả là mất đi một bậc của $h$. Chứng minh rất ngắn gọn, và cấu trúc của nó quan trọng hơn hằng số cụ thể.

<!--en:81759ae2-->
**Mệnh đề (Euler hội tụ bậc 1).** *Giả sử $\mathbf{f}$ liên tục Lipschitz theo $\mathbf{x}$ với hằng số $L$, tức là $\|\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)\|\le L\|\mathbf x-\mathbf y\|$ với mọi $\mathbf x$, $\mathbf y$ và $t$, đồng thời nghiệm của $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ xuất phát từ $\mathbf x(0)=\mathbf x_0$ thỏa mãn $\|\ddot{\mathbf{x}}(t)\| \le M$ trên $[0, T]$. Khi đó dãy lặp Euler :eqref:`eq_mdl-ode-euler-update` từ cùng điểm đầu thỏa mãn*

<!--en:b42bdd0e-->
**Chứng minh.** Đặt $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$, rồi lấy quy tắc cập nhật :eqref:`eq_mdl-ode-euler-update` trừ đi đồng nhất thức Taylor ở trên:

<!--en:d1761ff8-->
Mỗi bước nhân sai số hiện có với tối đa $1 + hL$ và cộng thêm tối đa $Mh^2/2$. Mở rộng công thức truy hồi từ $\varepsilon_0 = 0$ dẫn tới tổng của một cấp số nhân:

<!--en:9a66f6c6-->
sử dụng bất đẳng thức $(1 + hL)^n \le e^{nhL} \le e^{LT}$. $\blacksquare$

<!--en:9273439c-->
Với $\dot x=x$ trên $[0,1]$, ta có $M=\max|\ddot x|=e$ và $L=1$, nên cận trên là $\tfrac e2(e-1)h=2.3\,h$, so với sai số thực $1.36\,h$: đúng bậc hội tụ nhưng hằng số hơi bi quan. Cấu trúc của cận này lặp lại cho mọi bộ giải. Sai số cục bộ cỡ $h^{p+1}$ trên mỗi bước sẽ tích lũy thành sai số toàn cục cỡ $h^p$ sau $T/h$ bước, bị thổi phồng thêm bởi hệ số $e^{LT}$ đo mức độ hệ động lực khuếch đại các sai lầm cũ. Một phương pháp có sai số toàn cục cỡ $h^p$ được gọi là có **bậc** $p$; phương pháp Euler có bậc $1$.

<!--en:019c23f2-->
Hệ số $e^{LT}$ là phần ước lượng thô của cận trên. Hằng số $L$ chỉ ghi nhận độ dốc lớn nhất của trường chứ không phân biệt trường nghiêng về phía nào, nên cận này không phân biệt được một trường đẩy các quỹ đạo ra xa nhau với một trường kéo chúng xích lại gần nhau. Với phương trình mặt chảo $\dot x=-50x$ trên $[0,1]$, hệ số đó lên tới $e^{50}\approx5\times10^{21}$, vô dụng ở mọi kích thước bước mà máy tính có thể thực hiện, mặc dù các bước đủ nhỏ vẫn bám sát quá trình suy giảm rất tốt. Một trường co cần phép phân tích riêng, và ta sẽ quay lại vấn đề này ngay sau khi nâng bậc hội tụ của bộ giải.

<!--en:60d9f9de-->
## Phương pháp Runge–Kutta

<!--en:276d4a4e-->
Phương pháp Euler phó mặc hoàn toàn cho độ dốc ở đầu bước trong khi quỹ đạo thực đã uốn cong khỏi hướng đó. Họ phương pháp Runge–Kutta đo độ dốc tại nhiều điểm bên trong bước nhảy rồi tổ hợp các kết quả đo lại. :numref:`fig_mdl-dyn-solver-geometry` minh họa một bước cỡ $h=1$ trên phương trình $\dot x=x$ xuất phát từ $x=1$.

<!--en:7a3f026f-->
![Một bước cỡ $h=1$ trên $\dot x=x$ từ $x=1$. (a) Euler đi theo độ dốc ban đầu và dừng tại $2$. (b) Phương pháp điểm giữa đi thử nửa bước chỉ để đo độ dốc tại đó là $1.5$, rồi dừng tại $2.5$. (c) RK4 đo bốn độ dốc là $1$, $1.5$, $1.75$ và $2.75$, lấy trung bình có trọng số $\tfrac16(1,2,2,1)$ và dừng tại $2.708$; giá trị chính xác là $e=2.718$.](../img/mdl-dyn-solver-geometry.svg)

<!--en:30fba58b-->
### Điểm giữa, Heun và RK4

<!--en:3fb3d4fc-->
Cải tiến đơn giản nhất là **phương pháp điểm giữa**: đi thử nửa bước Euler chỉ để đo độ dốc tại đó, rồi dùng độ dốc vừa đo để thực hiện bước nhảy thật từ đầu bước. Viết $\mathbf f(\mathbf x)$ cho trường không phụ thuộc tường minh vào thời gian, công thức cập nhật là $\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \tfrac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$. Chỉ một dòng khai triển Taylor trong không gian một chiều đã cho thấy vì sao cách này hiệu quả:

<!--en:9ac2361f-->
Khai triển của nghiệm thực là $x(t+h) = x + h\dot{x} + \tfrac{h^2}{2}\ddot{x} + O(h^3)$ với $\ddot{x} = \tfrac{d}{dt} f(x(t)) = f' f$, nên số hạng bậc $h^2$ nay đã khớp chính xác thay vì bị bỏ sót. Sai số cục bộ còn $O(h^3)$ và bậc hội tụ toàn cục đạt bậc $2$, đổi lấy hai lần tính trường mỗi bước.

<!--en:e7c79286-->
Phương pháp điểm giữa dành lần tính trường đầu tiên cho nửa bước nhảy. **Phương pháp Heun** thay vào đó đi thử trọn một bước Euler rồi lấy trung bình cộng độ dốc ở hai đầu mút của bước:

<!--en:da5f42f5-->
Nếu phương pháp điểm giữa tương ứng với quy tắc điểm giữa cho tích phân xác định, thì đây chính là quy tắc hình thang. Cùng một dòng khai triển Taylor cho thấy phương pháp này cũng đạt bậc $2$ với đúng hai lần tính trường mỗi bước. Trong hai phương pháp bậc hai, Heun là cái tên đáng nhớ hơn cả vì nhiều bộ lấy mẫu khuếch tán sử dụng trực tiếp nó (:numref:`sec_diffusion-samplers`).

<!--en:7943ba0a-->
Bốn lần đo độ dốc đem lại phương pháp đa dụng kinh điển của tính toán khoa học, **Runge–Kutta bậc bốn cổ điển (RK4)**, do Kutta đề xuất từ năm 1901:

<!--en:e6175620-->
Phép cập nhật này lấy trung bình bốn phép đo độ dốc, trong đó hai phép đo ở điểm giữa có trọng số gấp đôi. Đây chính là bộ trọng số của quy tắc Simpson, $\int_a^b g \approx \tfrac{b-a}{6}\bigl(g(a) + 4g(\tfrac{a+b}{2}) + g(b)\bigr)$ vốn tính chính xác tích phân của mọi đa thức bậc ba, với phần đóng góp ở điểm giữa được chia đều cho hai lần đo liên tiếp.

<!--en:811dac54-->
### Hàm ổn định

<!--en:0f1418a3-->
Vì sao RK4 đạt bậc $4$? Trên trường tuyến tính, câu trả lời chỉ gói gọn trong một phép tính. Xét phương trình vô hướng $\dot y=\lambda y$ với $\lambda$ thực hoặc phức. Phương trình này được gọi là *phương trình thử*, đại diện đồng thời cho mọi trường tuyến tính: từng mode riêng của $\dot{\mathbf x}=\mathbf A\mathbf x$ đều tuân theo nó với $\lambda$ là một trị riêng của $\mathbf A$ (:numref:`sec_mdl-odes-solvers`). Sau khoảng thời gian $h$, nghiệm thực nhân thêm hệ số $e^{h\lambda}$. Mỗi phương pháp số lại nhân $y$ với một hàm cố định theo biến $z=h\lambda$ sau mỗi bước, và ta có thể đem hàm đó so trực tiếp với $e^z$.

<!--en:c529b63f-->
**Mệnh đề (các hàm ổn định).** *Trên phương trình thử với $z=h\lambda$, một bước của từng phương pháp nhân $y$ với **hàm ổn định** $R(z)$ tương ứng của nó:*

<!--en:e2bd3ed2-->
**Chứng minh.** Với RK4, bốn phép đo lần lượt là $k_1=\lambda y$, $k_2=\lambda y(1+\tfrac z2)$, $k_3=\lambda y(1+\tfrac z2+\tfrac{z^2}4)$ và $k_4=\lambda y(1+z+\tfrac{z^2}2+\tfrac{z^3}4)$, mỗi giá trị thu được bằng cách thay giá trị ngay trước vào. Phép cập nhật cho $y+\tfrac z6\left(6+3z+z^2+\tfrac{z^3}4\right)y$, chính là đa thức đã nêu nhân với $y$. Với Euler, kết quả là $y+zy$. Với phương pháp điểm giữa là $y+h\lambda(y+\tfrac z2y)$, còn với Heun là $y+\tfrac z2(y+(1+z)y)$; cả hai đều bằng $(1+z+\tfrac{z^2}2)y$. $\blacksquare$

<!--en:606372e4-->
Mỗi hàm $R$ chính là đa thức Taylor của hệ số chính xác $e^z$ cắt cụt tại bậc của phương pháp. Với RK4, $e^z-R_{\textrm{RK4}}(z)=z^5/120+O(z^6)$, nên trên phương trình thử một bước chỉ lệch $O(h^5)$ và $T/h$ bước lệch $O(h^4)$. Đối với các trường phi tuyến khả vi liên tục bốn lần và Lipschitz theo $\mathbf x$, phép đối sánh khai triển Taylor dài hơn cũng cho cùng bậc hội tụ: điểm giữa và Heun có bậc $2$, còn RK4 có bậc $4$ :cite:`Hairer.Norsett.Wanner.1993`. Ta không chứng minh chi tiết điều này vì khai triển bốn tầng hàm lồng nhau trải dài hàng trang giấy mà không mang lại thêm trực giác mới. Hàm ổn định là khái niệm cốt lõi cần giữ lại từ mục này: mức độ nó bám sát $e^z$ quanh $z=0$ cho biết độ chính xác của phương pháp, còn độ lớn của nó khi đi xa điểm không sẽ quyết định những kích thước bước nào giữ được tính ổn định.

<!--en:f6b8e29a-->
### Bậc hội tụ ở cùng chi phí

<!--en:4b9f8926-->
Bước còn lại là đo thực nghiệm các bậc hội tụ và so sánh các phương pháp khi dùng cùng tổng số lần tính trường vector. Trong mã nguồn, hai đại diện ở hai đầu họ phương pháp này chỉ tốn vài dòng cho một trường `f` không phụ thuộc thời gian.

<!--en:565e2302-->
Trên hệ trục log–log, $\textrm{error} \approx C h^p$ là đường thẳng có hệ số góc $p$, nên hai hệ số góc đo được phải xấp xỉ $1$ và $4$. Ta kiểm tra điều này trên trường xoắn ốc $\dot{\mathbf x}=\mathbf A\mathbf x$ của :numref:`fig_mdl-dyn-ode-field` có các trị riêng $-0.5\pm\mathrm i$. Một điểm trên xoắn ốc giảm độ dài với tốc độ $\tfrac12$ trong khi quay với tốc độ góc đơn vị, nên xuất phát từ $\mathbf x_0=(2,0)$, trạng thái chính xác tại $T=2$ là $e^{-1}(2\cos 2,\,2\sin 2)=(-0.306,\,0.669)$ có độ dài $0.736$ (:numref:`sec_mdl-odes-solvers`).

<!--en:2a614077-->
Trên trường tuyến tính, ta dự đoán trước được cả hằng số tỷ lệ lẫn hệ số góc. Với xoắn ốc, mỗi bước của cả hai bộ giải đều là một phép quay kết hợp co giãn độ dài, giống hệt chuyển động thực. Do đó, bộ giải nào có hệ số nhân ở mỗi mode lệch đi một tỷ lệ bao nhiêu thì cũng lệch bấy nhiêu phần của độ dài điểm cuối thực $0.736$. Với Euler, tỷ lệ sai lệch chính là biểu thức tìm được trong bài toán lãi kép: $|\lambda T|^2/(2n)$. Ở đây $|\lambda T|^2=5$, nên Euler sẽ lệch $2.5/n$ độ dài điểm cuối, tức $1.84/n$.

<!--en:ada0ab01-->
Với RK4, tỷ lệ sai lệch suy thẳng từ hàm ổn định. Một bước lệch một tỷ lệ $|z|^5/120$ với $|z|=|\lambda T|/n=\sqrt5/n$, và sai số qua $n$ bước cộng dồn lại thành $5^{5/2}/(120\,n^4)$ lần độ dài, tức $0.343/n^4$. Ô mã bên dưới chia đôi kích thước bước sáu lần liên tiếp, từ $8$ bước lên $512$ bước.

<!--en:182a4789-->
Hai hệ số góc khớp được là $1.04$ và $4.02$, nhỉnh hơn $1$ và $4$ đôi chút vì phép khớp bao gồm cả những bước khá thô như $h=0.25$, nơi các số hạng bậc tiếp theo trong khai triển vẫn còn đáng kể. Tại $512$ bước, hai sai số là $3.6\times10^{-3}$ và $5.0\times10^{-12}$, khớp sát dự đoán từ $1.84/n$ và $0.343/n^4$. Tuy nhiên, chỉ nhìn hệ số góc sẽ che khuất chi phí tính toán. RK4 phải đọc trường bốn lần mỗi bước, nên phép so sánh công bằng chỉ cấp cho nó một phần tư số bước. Với cùng ngân sách $512$ lần tính trường – tức $128$ bước RK4 – sai số của RK4 đạt $1.3\times10^{-9}$, nhỏ hơn Euler sáu bậc độ lớn. Để đạt độ chính xác tương đương, quy luật $1.84/n$ của Euler đòi hỏi hơn một tỷ bước. Tổng quát, để đạt ngưỡng sai số $\varepsilon$, một phương pháp bậc $p$ cần số bước tỷ lệ với $\varepsilon^{-1/p}$.

<!--en:55edef41-->
Các bộ giải thực tế còn tự động chọn kích thước bước ngay trong lúc chạy. Một *cặp nhúng* như Dormand–Prince tính đồng thời hai nghiệm bậc $4$ và bậc $5$ từ cùng các lần đánh giá trường rồi lấy hiệu của chúng làm ước lượng sai số cục bộ :cite:`Dormand.Prince.1980`. Nhờ đó bộ giải tự thu ngắn bước ở vùng sai số ước lượng lớn và nới dài bước ở vùng sai số nhỏ. Bài tập :exref:`ex_mdl-odes-solvers-adaptive-steps` xây dựng bộ điều khiển đơn giản nhất theo nguyên lý này.

<!--en:6207ca76-->
Tất cả các phương pháp trên đều bắt đầu mỗi bước hoàn toàn mới và vứt bỏ những độ dốc đã đo ở bước trước. Phương pháp *đa bước* thì giữ chúng lại. Đại diện đơn giản nhất là **phương pháp Adams–Bashforth** hai bước: chỉ đọc trường một lần mỗi bước và ngoại suy từ hai lần đọc gần nhất:

<!--en:8f796d9e-->
Biểu thức trong ngoặc là $\mathbf f(\mathbf x_n)+\tfrac12[\mathbf f(\mathbf x_n)-\mathbf f(\mathbf x_{n-1})]$, tức đường thẳng nối hai lần đo gần nhất được kéo dài thêm nửa bước nữa. Đó là ước lượng độ dốc tại chính giữa bước sắp tới, nên phương pháp này thực chất là phương pháp điểm giữa nhưng lấy độ dốc điểm giữa từ bộ nhớ thay vì tốn lần tính trường thứ hai: đạt bậc $2$ với chi phí ngang Euler. Đổi lại ta mất hai điều: bước đầu tiên chưa có lịch sử nên phải khởi động bằng phương pháp một bước, và cặp trọng số $\tfrac32$ cùng $-\tfrac12$ chỉ đúng khi các bước bằng nhau nên phải tính lại mỗi khi đổi kích thước bước. Khi mỗi lần tính trường là một lượt chạy qua mạng nơ-ron lớn, phần chi phí tiết kiệm được vượt xa hai bất tiện đó, và các bộ lấy mẫu đa bước trong :numref:`sec_diffusion-samplers` đều được xây dựng dựa trên bước cập nhật này.

<!--en:eaa695e8-->
## Tính cứng và phương pháp ẩn

<!--en:eb60392d-->
Bậc hội tụ đo độ chính xác của bước nhảy khi kích thước bước đã nhỏ. Tính ổn định lại đặt một câu hỏi khác: liệu sai số qua nhiều bước sẽ tắt dần hay tích tụ bùng nổ. Đối với Euler tiến và RK4, câu trả lời áp đặt một trần cứng lên kích thước bước, cho dù ta cần độ chính xác thấp đến đâu đi nữa.

<!--en:ad8c863b-->
Hệ nhỏ nhất bộc lộ hiện tượng này gồm hai mode tách rời nhau, $\dot{\mathbf x}=\mathrm{diag}(-50,-1)\,\mathbf x$ xuất phát từ $(1,1)$ và theo dõi tới $T=1$. Khi đó mode nhanh đã tắt xuống còn $e^{-50}\approx10^{-22}$ trong khi mode chậm vẫn ở mức $e^{-1}=0.368$. Sau $t\approx0.1$ chỉ còn lại mode chậm, và các bước $h=0.1$ lẽ ra đã đủ để bám theo nó rất tốt. Thế nhưng tọa độ nhanh chính là phương trình mở đầu bài $\dot x=-50x$, nên Euler vẫn nhân nó với $1-50h$ ở từng bước suốt toàn bộ thời gian tích phân. Một hệ được gọi là **cứng** khi một số trị riêng của ma trận Jacobi có phần thực âm rất lớn so với tốc độ biến thiên của nghiệm mà ta quan tâm: một mode đã tắt từ lâu vẫn cầm quyền ấn định kích thước bước.

<!--en:10b3cea0-->
Những kích thước bước nào được phép dùng? Hàm ổn định cho câu trả lời ngay. Trên phương trình thử $\dot y=\lambda y$ – có nghiệm thực tắt dần khi và chỉ khi $\operatorname{Re}\lambda<0$ – bộ giải biến $y_0$ thành $R(z)^ny_0$ sau $n$ bước. Vì vậy mode tính được tắt dần khi và chỉ khi $|R(z)|<1$. Với Euler tiến, điều kiện này là $|1+z|<1$; khi $\lambda<0$ là số thực thì tương đương $-2<h\lambda<0$, hay

<!--en:05b129df-->
Với mặt chảo ở đầu bài, $2/|\lambda|=2/50=0.04$ chính là ngưỡng tốc độ học mà vượt qua đó dãy điểm lặp bùng nổ.

<!--en:e55b4c44-->
Khi giữ bước nhảy dưới ngưỡng này, ta đồng thời thu được điều còn thiếu trong cận sai số tổng quát của phương pháp Euler: một phân tích riêng cho trường co. Mỗi bước lúc này nhân sai số cũ với $|1+h\lambda|<1$, thay vì cận thô $1+hL$ trong chứng minh tổng quát. Với $h\le1/|\lambda|$, tổng cấp số nhân trong chứng minh đó luôn nhỏ hơn $1/(h|\lambda|)$, giúp cận sai số rút gọn thành $Mh/(2|\lambda|)$: chính là cận cũ nhưng đã trút bỏ được thừa số hàm mũ. Áp dụng cho phương trình mặt chảo từ $x_0=1$ với $M=2500$, cận này cho $25\,h$, chỉ gấp chưa đầy ba lần sai số thực.

<!--en:19b1ec62-->
### Euler lùi

<!--en:31d5282a-->
Giảm nhỏ bước nhảy là một lối thoát. Lối thoát kia thoạt nhìn khá kỳ lạ: thực hiện bước Euler nhưng dùng độ dốc ở *cuối* bước nhảy,

<!--en:06eda6da-->
Đây là phương pháp **Euler lùi**. Ẩn số $\mathbf x_{n+1}$ xuất hiện ở cả hai vế – một sự phiền toái mà ta tạm gác lại cho tới khi thấy rõ phương pháp này làm được gì.

<!--en:1b9fb10a-->
**Mệnh đề (Euler lùi ổn định với mọi kích thước bước).** *Trên phương trình thử với $\operatorname{Re}\lambda<0$, Euler lùi có hàm ổn định $R(z)=1/(1-z)$, và $|R(z)|<1$ với mọi bước $h>0$.*

<!--en:a485a3d3-->
**Chứng minh.** Một bước cập nhật thỏa mãn $y_{n+1}=y_n+h\lambda y_{n+1}$, suy ra $y_{n+1}=y_n/(1-z)$, mà $|1-z|\ge\operatorname{Re}(1-z)=1-\operatorname{Re}z>1$ bất cứ khi nào $\operatorname{Re}z<0$. $\blacksquare$

<!--en:37d55f17-->
Ta có thể hiểu trực giác của kết quả này mà không cần biến đổi đại số. Euler tiến ngoại suy bằng độ dốc tại điểm đang đứng, nên trên một mode dốc đứng, việc giữ nguyên độ dốc đó suốt một bước dài sẽ phóng vọt qua điểm không. Ngược lại, Euler lùi đi tìm điểm đích sao cho độ dốc tại chính điểm đích đó dẫn ngược về vị trí hiện tại. Một điểm nằm sát trạng thái tắt hẳn thì độ dốc gần như bằng không, nên dù bước dài đến mấy cũng không thể vọt lố qua điểm không.

<!--en:6a77b7b3-->
Giờ ta quay lại sự phiền toái vừa gác lại: trường vector được tính tại điểm chưa biết, nên mỗi bước nhảy trở thành một phương trình cần giải – một hệ phương trình tuyến tính nếu trường tuyến tính, hoặc vài bước lặp Newton trong trường hợp tổng quát (bài tập :exref:`ex_mdl-odes-solvers-stiff-newton`). Những phương pháp như vậy gọi là phương pháp *ẩn*; ngược lại, Euler tiến và RK4 tính thẳng trạng thái mới bằng công thức tường minh nên gọi là phương pháp *hiện*. Chi phí giải phương trình của bước ẩn hoàn toàn xứng đáng khi chính tính ổn định – chứ không phải độ chính xác – mới là rào cản bó hẹp kích thước bước của phương pháp hiện.

<!--en:dfc130dd-->
Bây giờ ta chạy cả hai phương pháp trên hệ hai mode ở năm kích thước bước khác nhau, trong đó Euler lùi giải một hệ tuyến tính mỗi bước. Bạn đọc có thể tự nhẩm trước hàng đầu tiên: tại $h=0.1$, Euler tiến nhân tọa độ nhanh với $1-5=-4$ mười lần liên tiếp.

<!--en:1efc0272-->
Tại $h=0.1$, cả hai phương pháp đều tính mode chậm sai lệch trong khoảng $5\%$ so với nghiệm thực ($0.349$ và $0.386$ so với $0.368$), đủ chính xác cho nhiều nhu cầu thực tế. Thế nhưng Euler tiến lại trả về $4^{10}\approx10^6$ ở thành phần nhanh vốn có giá trị thực là $10^{-22}$. Tại $h=0.05$, hệ số nhân là $-1.5$ như ở đầu bài, lặp lại hai mươi lần. Tại $h=0.04$, hệ số nhân bằng $-1$, khiến thành phần nhanh đổi dấu ở mọi bước mà không bao giờ co lại. (Giá trị bằng không ở hàng $h=0.02$ là chính xác tuyệt đối: tại đó $1-50h=0$, nên chỉ một bước đã xóa sổ hoàn toàn mode nhanh.) Euler tiến đòi hỏi $h<0.04$, tức kích thước bước mà ở đó mode chậm đã chính xác tới khoảng $2\%$. Ta chỉ cần sai số $5\%$, nhưng yêu cầu ổn định đã ép ta phải tính tới mức $2\%$.

<!--en:ae40c71a-->
Euler lùi ổn định ở mọi kích thước bước. Sai số trên mode chậm của nó vẫn là sai số $O(h)$ của một phương pháp bậc nhất, nghĩa là tính ổn định không tự khắc mang lại độ chính xác cao hơn.

<!--en:fded8e25-->
### Miền ổn định

<!--en:c5efb513-->
Euler tiến bị giới hạn kích thước bước còn Euler lùi thì không. Các phương pháp khác nằm ở đâu? Một đồ thị trên mặt phẳng phức $z$ sẽ cho thấy tất cả cùng lúc. **Miền ổn định** của một phương pháp là tập hợp $\{z:|R(z)|<1\}$ nơi phép cập nhật làm nghiệm tắt dần. Một phương pháp được gọi là **ổn định A** nếu miền ổn định của nó chứa trọn nửa mặt phẳng mở bên trái $\operatorname{Re}z<0$: nó làm mọi mode suy giảm đều tắt dần bất kể kích thước bước :cite:`Dahlquist.1963`. Euler lùi đạt ổn định A vì miền ổn định của nó là toàn bộ phần nằm ngoài hình tròn đóng bán kính đơn vị tâm tại $+1$.

<!--en:a0efdaf4-->
:numref:`fig_mdl-dyn-stability-regions` đánh dấu các ví dụ đã gặp. Bước $h=0.05$ ở đầu bài trên $\dot x=-50x$ ứng với điểm $z=-2.5$ nằm ngoài hình tròn Euler, còn $h=0.01$ ứng với $z=-0.5$ nằm bên trong. Trường xoắn ốc có $\lambda=-0.5\pm\mathrm i$ cho $|1+z|^2=(1-h/2)^2+h^2$, nhỏ hơn $1$ khi và chỉ khi $h<0.8$; tại $h=0.8$, hai điểm $-0.4\pm0.8\,\mathrm i$ nằm ngay trên đường tròn biên. Phép quay thuần túy đặt $z$ lên trục ảo – đường thẳng chỉ tiếp xúc với hình tròn Euler đúng tại gốc tọa độ – nên Euler tiến làm mọi dao động không tắt dần bị phình biên độ ở bất kỳ kích thước bước nào (bài tập :exref:`ex_mdl-odes-solvers-rotating-modes` và :exref:`ex_mdl-odes-solvers-symplectic-euler`). Hệ số bước chính xác $e^{z}$ của :numref:`subsec_mdl-ode-driven-linear` có mô-đun nhỏ hơn một trên toàn bộ nửa mặt phẳng trái; đó là hành vi mà Euler lùi mô phỏng đúng còn Euler tiến thì không.

<!--en:88e11a72-->
![Miền ổn định trên mặt phẳng phức của $z = h\lambda$ cho phương trình thử $\dot{y} = \lambda y$; một mode tắt dần nằm ở nửa mặt phẳng trái. Euler tiến chỉ tắt dần bên trong hình tròn $\lvert 1 + z \rvert < 1$ có lát cắt thực $-2 < h\lambda < 0$; RK4 mở rộng miền này thành hình có thùy vươn tới $\approx -2.79$ trên trục thực; Euler lùi ổn định ở mọi nơi ngoại trừ hình tròn quanh $+1$, đặc biệt bao phủ toàn bộ nửa mặt phẳng trái, tức ổn định A. Các điểm đánh dấu ứng với bước $h=0.05$ và $h=0.01$ ở đầu bài cùng xoắn ốc tại $h=0.8$ nằm ngay trên biên hình tròn Euler.](../img/mdl-dyn-stability-regions.svg)

<!--en:16211bed-->
Không một phương pháp Runge–Kutta hiện nào đạt ổn định A, dù có bao nhiêu giai đoạn đi nữa. Hàm $R$ của phương pháp hiện luôn là đa thức (bài tập :exref:`ex_mdl-odes-solvers-rotating-modes`), mà mọi đa thức khác hằng số đều tăng không bị chặn khi $z$ chạy ra xa vô cùng dọc theo tia thực âm. Do đó, tăng bậc hội tụ không chữa được tính cứng. Miền ổn định của RK4 kết thúc trên trục thực tại $z=-2.79$, nghiệm âm của phương trình $R_{\textrm{RK4}}(z)=1$. Trên phương trình mặt chảo, RK4 chỉ cho phép $h<2.79/50=0.056$ so với $0.04$ của Euler, trong khi phải đọc trường bốn lần mỗi bước. Đây là lý do các phương pháp ẩn được dành riêng cho trường cứng, còn phương pháp hiện là lựa chọn mặc định cho mọi trường hợp khác. Trường cứng mà bạn đọc cuốn sách này gặp thường xuyên nhất chính là gradient của hàm mất mát có độ cong rất lớn theo một số phương nhưng rất nhỏ theo những phương khác.

<!--en:cfd6ef4d-->
## Hạ gradient dưới góc nhìn bộ giải

<!--en:b47892d7-->
Ví dụ mở đầu chỉ xét một tọa độ. Khi có nhiều tọa độ, cùng hệ số nhân đó xuất hiện một lần cho từng trị riêng của ma trận Hesse. Chuyển động xuống dốc liên tục trên hàm mất mát $\mathcal L$, luôn hướng theo âm gradient, tạo thành **dòng gradient**

<!--en:9553715e-->
một trường vector triệt tiêu tại các điểm dừng của $\mathcal L$ và làm hàm mất mát chỉ có thể giảm dọc theo mọi quỹ đạo: $\tfrac{d}{dt}\mathcal L(\mathbf{x}(t)) = \nabla \mathcal L^\top \dot{\mathbf{x}} = -\|\nabla \mathcal L\|^2 \le 0$. Thuật toán hạ gradient với tốc độ học $\eta$, $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla \mathcal L(\mathbf{x}_k)$, chính là Euler tiến :eqref:`eq_mdl-ode-euler-update` áp dụng trên dòng này với $h = \eta$.

<!--en:851035c2-->
:numref:`sec_mdl-gradient-based-optimization` đã thiết lập trần tốc độ học $\eta<2/\lambda_{\max}(\mathbf H)$ trên hàm bậc hai có ma trận Hesse $\mathbf H$ và khảo sát tốc độ hội tụ bên dưới ngưỡng đó. Ta không lặp lại phần khảo sát tốc độ, nhưng sẽ suy ra lại ngưỡng trần chỉ qua ba bước suy luận ngắn, bởi chính con đường suy diễn này là góc nhìn mới mà lý thuyết bộ giải đóng góp. Đặt $\boldsymbol\delta=\mathbf x-\mathbf x^\star$ là độ dịch chuyển khỏi điểm cực tiểu $\mathbf x^\star$ có ma trận Hesse $\mathbf H$. Ở lân cận cực tiểu, dòng được tuyến tính hóa và mỗi trị riêng $\lambda_i$ của $\mathbf H$ trở thành một mode tắt dần với tốc độ $-\lambda_i$, tức một bản sao của phương trình thử:

<!--en:f96333d6-->
Như vậy, trần tốc độ học chính là biên của hình tròn ổn định Euler, nơi mode dốc nhất chạm biên tại $z=-\eta\lambda_{\max}=-2$. Mũi tên suy diễn đầu tiên giữ cố định ma trận Hesse, nên ngưỡng trần này là phát biểu dành cho hàm bậc hai. Trên mạng nơ-ron, ma trận Hesse dịch chuyển trong suốt quá trình huấn luyện, và một lượt chạy vượt quá ngưỡng trần thường không bùng nổ: trị riêng lớn nhất tự lùi về quanh mức $2/\eta$, còn hàm mất mát vẫn tiếp tục giảm về dài hạn dù không giảm đơn điệu ở từng bước (:numref:`subsec_mdl-edge-of-stability`).

<!--en:71f04f56-->
Nếu cách diễn giải này đúng thì ngưỡng trần xuất phát từ phương pháp Euler, và đổi sang bộ giải khác ắt phải tạo ra ngưỡng trần khác. Chúng ta hãy kiểm tra dự đoán đó ngay trên thung lũng dùng để quét tốc độ học trong :numref:`sec_mdl-gradient-based-optimization`, $\mathcal L(\mathbf x)=\tfrac12\mathbf x^\top\mathbf H\mathbf x$ với $\mathbf H=\mathrm{diag}(10,1)$ (mục đó viết tọa độ thoải trước). Dòng gradient $\dot{\mathbf x}=-\mathbf H\mathbf x$ có một mode dốc với tốc độ $-10$ và một mode thoải với tốc độ $-1$. Xuất phát từ $(1,1)$, ta thực hiện $100$ bước cỡ $\eta$ bằng ba bộ giải. Euler tiến chính là hạ gradient với ngưỡng trần tại $2/10=0.2$. RK4 đọc gradient bốn lần mỗi bước, và vì miền ổn định của nó vươn tới $-2.79$ trên trục thực (:numref:`fig_mdl-dyn-stability-regions`), ngưỡng trần của nó phải là $0.279$. Euler lùi, $\mathbf x_{k+1}=(\mathbf I+\eta\mathbf H)^{-1}\mathbf x_k$, sẽ không có ngưỡng trần nào. Ở mỗi lượt chạy, ô mã in ra hai hệ số nhân mà một bước tác động lên hai mode là $R(-10\eta)$ và $R(-\eta)$, cùng độ dài của vector lặp sau $100$ bước. Các hệ số nhân được đo trực tiếp bằng cách tác động một bước bộ giải lên ma trận đơn vị.

<!--en:fc2b09ff-->
Mỗi bộ giải quả thực có ngưỡng trần riêng đúng tại biên miền ổn định của nó. Euler tiến hội tụ tại $\eta=0.19$ với hệ số mode dốc bằng $-0.9$, và phân kỳ tại $\eta=0.21$ với hệ số $-1.1$. RK4 vẫn hội tụ tại $\eta=0.27$ và phân kỳ tại $0.29$. Euler lùi hội tụ tại $\eta=0.25$ – vượt quá trần của hạ gradient – và hội tụ ngay cả tại $\eta=25$, cao hơn hẳn cả hai bộ giải hiện, nơi hai hệ số nhân là $0.004$ và $0.038$ khiến sau một trăm bước điểm lặp không còn độ lớn nào đo đếm được. Đoạn mở đầu đã hỏi vấn đề nằm ở đâu nếu không phải tại hàm mất mát. Câu trả lời là: trần tốc độ học là một thương số. Hàm mất mát cung cấp mẫu số $\lambda_{\max}$, còn bộ giải cung cấp tử số – bằng $2$ với Euler tiến và $2.79$ với RK4. Riêng Euler lùi không có ngưỡng trần nào.

<!--en:ff23c38a-->
Vậy ta có nên huấn luyện mạng bằng RK4 không? Không. Ngưỡng trần của nó chỉ cao gấp $1.4$ lần trong khi mỗi bước tốn bốn lần tính gradient, nên trung bình mỗi lần tính gradient chỉ đẩy dòng tiến thêm tối đa $0.07$ đơn vị thời gian, kém xa mức $0.2$ của hạ gradient. Ba lần tính gradient tăng thêm chỉ phục vụ mục đích bám sát đường cong của dòng gradient, trong khi bài toán tối ưu hóa không cần bản thân đường đi mà chỉ cần điểm đích nơi đường đi kết thúc. Hơn nữa, chệch khỏi đường đi liên tục không hẳn chỉ là sai số có hại. Tính tới bậc hai theo $\eta$, dãy điểm lặp của hạ gradient bám theo dòng của một hàm mất mát hiệu chỉnh có phạt các vùng gradient lớn, nghĩa là sai số rời rạc hóa mà Euler mắc phải dưới góc độ bộ giải lại đóng vai trò như một bộ điều chuẩn (bài tập :exref:`ex_mdl-odes-solvers-implicit-gradient-regularization`).

<!--en:07317821-->
Hai phương pháp cũng thất bại theo hai kiểu hoàn toàn khác nhau. Hệ số mode dốc của Euler rời khỏi khoảng ổn định qua mốc $-1$, làm điểm lặp nhảy vọt qua đáy thung lũng sang sườn bên kia cao hơn sau mỗi bước. Ngược lại, hệ số của RK4 luôn dương trên toàn trục thực và rời miền ổn định qua mốc $+1$: tại $\eta=0.29$, hệ số này bằng $1.187$, khiến điểm lặp lầm lũi đi ngược lên dốc ra xa cực tiểu mà không một lần đổi dấu. Ngay cả chuyển động dích dắc quen thuộc cũng là dấu ấn riêng của phương pháp Euler. Động lượng – liều thuốc quen thuộc để trị hiện tượng dích dắc đó – thực chất giải một phương trình vi phân khác hẳn: phương pháp quả cầu nặng của Polyak rời rạc hóa phương trình $m\ddot{\mathbf x}+c\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$, tức phương trình chuyển động của quả cầu có khối lượng và ma sát :cite:`Polyak.1964` (bài tập :exref:`ex_mdl-odes-solvers-heavy-ball-ode`).

<!--en:59ac732b-->
Euler lùi chỉ càng hiệu quả hơn khi bước nhảy lớn dần vì các hệ số co $1/(1+\eta\lambda_i)$ càng nhỏ đi. Điểm vướng mắc nằm ở khâu giải phương trình ẩn. Bước cập nhật $\mathbf x_{k+1}=\mathbf x_k-\eta\nabla\mathcal L(\mathbf x_{k+1})$ đồng nghĩa với việc gradient của $\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$ triệt tiêu tại $\mathbf x_{k+1}$; với hàm mất mát lồi, đây chính là bước toán tử gần kề $\mathrm{prox}_{\eta\mathcal L}(\mathbf x_k)$ trong :numref:`subsec_mdl-proximal-operators` áp dụng trực tiếp lên hàm mất mát. Trên hàm bậc hai của ta, đó chỉ là một hệ phương trình tuyến tính. Nhưng trên mạng nơ-ron, mỗi bước như vậy lại là cả một bài toán tối ưu hóa riêng, và khi $\eta$ lớn thì nó khó chẳng kém bài toán gốc mà ta đang muốn giải.

<!--en:326727c5-->
Thung lũng bậc hai ở trên chính là hệ cứng của :numref:`sec_mdl-stiffness-implicit` ở dạng nhẹ hơn, với hai tốc độ $10$ và $1$ thay cho $50$ và $1$, còn $\eta$ thay cho $h$. Với mọi $\eta<0.2$, hệ số co theo phương thoải $1-\eta$ của hạ gradient luôn lớn hơn $0.8$ (bảng kết quả in $0.81$ tại $\eta=0.19$), nên phương thoải giảm chưa đầy một phần năm độ dài ở mỗi bước bất kể phương dốc hội tụ tốt đến đâu. Tổng quát, độ dài theo phương thoải giảm ít hơn tỷ lệ $2\lambda_{\min}/\lambda_{\max}$, tức chưa tới một phần năm trăm khi số điều kiện bằng $1000$. Điều kiện ổn định khóa chặt $\eta$ thông qua $\lambda_{\max}$, rồi $\lambda_{\min}$ ấn định tốc độ hội tụ thực tế; vì thế số điều kiện của ma trận Hesse chính là tính cứng của dòng gradient. Trên hàm bậc hai, tốc độ học bị phân kỳ chẳng qua là sự mất ổn định của bộ giải số.

<!--en:6a75e3de-->
Trong suốt mục này, ta đều biết trước các trị riêng của mọi trường vector trước khi bước chân đầu tiên, bởi chính tay ta viết ra phương trình của trường đó. Một trường được biểu diễn bằng mạng nơ-ron thì không đi kèm danh sách trị riêng nào như vậy. :numref:`sec_mdl-neural-odes-cnf` lấy bản thân trường vector học được làm mô hình – với các tầng mạng đóng vai trò các bước Euler – và tìm hiểu cách huấn luyện mô hình ấy cũng như cách nó làm biến đổi một mật độ xác suất.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3d6884e8-->
Một bộ giải số thay thế quỹ đạo liên tục bằng các bước nhảy rời rạc, và được đánh giá qua hai thuộc tính. Bậc hội tụ $p$ cho biết sai số giảm nhanh thế nào theo kích thước bước: sai số cục bộ $O(h^{p+1})$ tích lũy thành sai số toàn cục $O(h^p)$, với $p=1$ cho Euler và $p=4$ cho RK4. Miền ổn định cho biết những kích thước bước nào không bị bùng nổ: Euler tiến đòi hỏi $|1+h\lambda|<1$, Euler lùi ổn định trên toàn bộ nửa mặt phẳng phức bên trái đổi lại phải giải phương trình ở mỗi bước, còn hệ được gọi là cứng khi một mode nhanh đã tắt từ lâu vẫn kìm hãm kích thước bước. Trên trường tuyến tính, cả hai thuộc tính đều đọc được trực tiếp từ hàm ổn định $R(h\lambda)$, hệ số mà một bước nhân vào từng mode riêng. Hạ gradient chính là Euler tiến trên $\dot{\mathbf x}=-\nabla\mathcal L$, vì vậy ngưỡng trần $\eta<2/\lambda_{\max}(\mathbf H)$ là biên miền ổn định của Euler, và tình trạng kém điều kiện chính là tính cứng.

<!--en:2294243a-->
## Bài tập

<!--en:34455f45-->
1. [code] **Kích thước bước thích nghi.** ● Một cặp nhúng ước lượng sai số cục bộ từ hai phương pháp có bậc khác nhau. Cặp đơn giản nhất dùng ngay hai giai đoạn $\mathbf{k}_1 = \mathbf{f}(\mathbf{x})$ và $\mathbf{k}_2 = \mathbf{f}(\mathbf{x} + h\mathbf{k}_1)$ của phương pháp Heun: giá trị Euler $\mathbf{x} + h\mathbf{k}_1$ và giá trị Heun $\mathbf{x} + \tfrac{h}{2}(\mathbf{k}_1 + \mathbf{k}_2)$ lệch nhau một lượng $\Delta = \tfrac{h}{2}\|\mathbf{k}_2 - \mathbf{k}_1\|$. Bộ điều khiển chấp nhận bước nhảy (giữ lại giá trị Heun) khi $\Delta \le \texttt{tol}$, và trong cả hai trường hợp đều tiếp tục với kích thước bước

   $$
   h \leftarrow h \min\!\Big(2,\ \max\!\big(0.2,\ 0.9\sqrt{\texttt{tol}/\Delta}\,\big)\Big).
   $$

    1. Số mũ $1/2$ giả định sai số cục bộ có bậc bằng bao nhiêu?
    1. Hãy lập trình bộ điều khiển trên, khởi đầu từ $h = 0.1$ và thu ngắn bước cuối cùng để kết thúc đúng tại $T$. Hãy tích phân trường xoắn ốc `f` từ `x0` đến $T = 2$ ứng với $\texttt{tol} = 10^{-2}, 10^{-3}, \ldots, 10^{-6}$. Hãy đếm tổng số lần tính trường (kể cả ở những bước bị từ chối) và so sánh sai số với điểm cuối chính xác `x_true`. Số lần tính trường thay đổi theo $\texttt{tol}$ theo quy luật nào?
    1. Hãy tích phân trường của `A_stiff` từ $(1, 1)$ đến $T = 10$ với $\texttt{tol} = 10^{-3}$ và vẽ đồ thị các kích thước bước được chấp nhận theo thời gian. Sau khi mode nhanh đã tắt hẳn, kích thước bước dừng quanh giá trị nào? Hãy giải thích giá trị đó dựa vào hàm ổn định của Heun $1 + z + z^2/2$ trong :eqref:`eq_mdl-ode-stability-function`.
   :exlabel:`ex_mdl-odes-solvers-adaptive-steps`

<!--en:2313d4b8-->
1. **Mode quay.** ● Ví dụ hệ cứng trong bài có các trị riêng thực. Một trị riêng phức $\lambda$ đi vào bài toán qua biến $z = h\lambda$, tức tọa độ trên :numref:`fig_mdl-dyn-stability-regions`, và phần ảo của nó có thể quyết định bước nhảy có ổn định hay không.
    1. Với trường xoắn ốc của :numref:`fig_mdl-dyn-ode-field` có các trị riêng $-0.5 \pm \mathrm i$, bài học đã tìm ra Euler tiến tắt dần khi $h < 0.8$. Hãy tìm kích thước bước lớn nhất tương ứng cho phương pháp Heun từ hàm ổn định trong :eqref:`eq_mdl-ode-stability-function` (điều kiện dẫn tới phương trình bậc ba theo $h$; hãy giải bằng số), và cho RK4. Phương pháp Heun đọc trường hai lần mỗi bước còn RK4 đọc bốn lần. Trong ba phương pháp, phương pháp nào đi được khoảng thời gian dài nhất trên mỗi lần tính trường mà không bị phình biên độ?
    1. Với trường quay thuần túy $\dot{\mathbf{x}} = \left(\begin{smallmatrix}0&-b\\b&0\end{smallmatrix}\right)\mathbf{x}$, hãy chứng minh Euler tiến nhân $\|\mathbf{x}\|$ với $\sqrt{1 + h^2 b^2}$ sau mỗi bước, còn Euler lùi chia đại lượng đó cho đúng hệ số ấy. Qua trọn một vòng quay, tức $2\pi/(hb)$ bước, mỗi phương pháp làm thay đổi $\|\mathbf{x}\|$ bao nhiêu lần khi $hb = 0.1$?
    1. Hàm ổn định của RK4 là biểu thức cuối trong :eqref:`eq_mdl-ode-stability-function`, và bình phương mô-đun của nó trên trục ảo quyết định hành vi của phép quay. Hãy chứng minh $|R(\mathrm iy)|^2 = 1 - y^6/72 + y^8/576$ với mọi $y$ thực, từ đó tìm miền giá trị của $hb$ để RK4 không khuếch đại chuyển động quay.
    1. Một phương pháp Runge–Kutta hiện gồm $s$ giai đoạn tính $\mathbf{k}_i = \mathbf{f}\big(\mathbf{x}_n + h\sum_{j<i} a_{ij}\mathbf{k}_j\big)$ với $i = 1, \ldots, s$ và $\mathbf{x}_{n+1} = \mathbf{x}_n + h\sum_{i} b_i\mathbf{k}_i$, giống như RK4 trong :eqref:`eq_mdl-ode-rk4-update`. Hãy chứng minh hàm ổn định của nó là một đa thức theo $z$ có bậc tối đa $s$. Vì sao tính chất này loại trừ khả năng ổn định A đối với mọi phương pháp hiện?
   :exlabel:`ex_mdl-odes-solvers-rotating-modes`

<!--en:26e4fb3e-->
1. [code] **Bước ẩn trên trường phi tuyến cứng.** ● Hệ cứng trong bài là hệ tuyến tính đường chéo nên mỗi bước Euler lùi chỉ là một phép giải tuyến tính. Bây giờ hãy xét con lắc tắt dần $\dot\phi=\omega$, $\dot\omega=-\sin\phi-c\,\omega$ trong :numref:`subsec_mdl-ode-linearization` với hệ số cản rất lớn $c=50$, xuất phát từ $(\phi,\omega)=(1,0)$ tới $T=2$.
    1. Hãy tính các trị riêng của ma trận Jacobi $\mathbf J(\phi,\omega)=\left(\begin{smallmatrix}0&1\\-\cos\phi&-c\end{smallmatrix}\right)$ tại vị trí cân bằng đáy $(0,0)$, cùng giới hạn kích thước bước mà chúng áp đặt lên Euler tiến và RK4.
    1. Hãy chứng minh rằng sau giai đoạn quá độ nhanh ban đầu, chuyển động gần như thỏa mãn $\dot\phi=-\sin\phi/c$, và tính $\phi(2)$ từ phương trình một chiều này.
    1. Một bước Euler lùi giải phương trình $\mathbf g(\mathbf y)=\mathbf y-\mathbf x_n-h\mathbf f(\mathbf y)=\mathbf 0$ theo ẩn $\mathbf y=\mathbf x_{n+1}$. Hãy viết công thức lặp Newton $\mathbf y\leftarrow\mathbf y-(\mathbf I-h\mathbf J(\mathbf y))^{-1}\mathbf g(\mathbf y)$ cho hệ này, và lập trình Euler lùi với ba bước lặp Newton mỗi bước thời gian, khởi tạo từ $\mathbf x_n$.
    1. Hãy chạy Euler tiến, RK4 và Euler lùi với $n=20$, $33$, $36$ và $100$ bước đều nhau ($h=0.1$, $0.061$, $0.056$ và $0.02$), đối chiếu với nghiệm tham chiếu tính bằng `rk4` ở $2^{16}$ bước. Những lượt chạy nào bị bùng nổ, và các ngưỡng ở câu a có dự đoán đúng chúng không? Sau đó, với mỗi phương pháp hãy tìm giá trị $n$ nhỏ nhất đạt sai số điểm cuối dưới $10^{-4}$, đồng thời đếm tổng số lần tính trường và ma trận Jacobi cần dùng. Với phương pháp nào thì độ chính xác – và với phương pháp nào thì tính ổn định – là yếu tố quyết định $n$?
   :exlabel:`ex_mdl-odes-solvers-stiff-newton`

<!--en:b151aa68-->
1. [code] **Euler symplectic và tách toán tử.** ● Dao động tử điều hòa $\dot q=p$, $\dot p=-q$ bảo toàn đại lượng $q^2+p^2$. Euler tiến xoắn dần ra khỏi các quỹ đạo tròn còn Euler lùi xoắn dần vào tâm. Phép cập nhật *Euler symplectic* tiến biến $q$ bằng $p$ cũ rồi cập nhật $p$ bằng $q$ mới: $q_{n+1}=q_n+hp_n$, $p_{n+1}=p_n-hq_{n+1}$.
    1. Hãy viết phép cập nhật dưới dạng ma trận $\mathbf S_h$ tác động lên $(q,p)$ và chứng minh $\det\mathbf S_h=1$ với mọi $h$, nghĩa là phép cập nhật bảo toàn diện tích giống hệt dòng chính xác, trong khi ma trận của Euler tiến có định thức $1+h^2$.
    1. Hãy chứng minh các trị riêng của $\mathbf S_h$ phân biệt và nằm trên đường tròn đơn vị khi và chỉ khi $0<h<2$. Điều gì xảy ra tại $h=2$ và khi $h>2$?
    1. Hãy chứng minh dạng toàn phương $q^2+p^2+hqp$ được phép cập nhật bảo toàn chính xác. Tập mức của nó đi qua $(1,0)$ có hình dạng gì, và quỹ đạo tính được có thể đi xa gốc tọa độ tối đa bao nhiêu tại $h=0.5$ và tại $h=1$? (Gợi ý: độ dài các trục của dạng toàn phương này có tỷ số $\sqrt{(2+h)/(2-h)}$.)
    1. Hãy tích phân từ $(1,0)$ đến $T=200$ bằng Euler tiến, Euler lùi và Euler symplectic tại $h=0.1$ và $h=1$, rồi báo cáo giá trị lớn nhất và nhỏ nhất của $\|(q,p)\|$ dọc theo mỗi lượt chạy.
    1. Phép cập nhật trên chính là dòng chính xác của $\dot q=p$ khi đóng băng $p$ trong thời gian $h$, nối tiếp bởi dòng chính xác của $\dot p=-q$ khi đóng băng $q$. Hãy viết hai toán tử sinh $\mathbf P$ và $\mathbf Q$ có tổng bằng ma trận của dao động tử, tính $e^{h\mathbf P}$, $e^{h\mathbf Q}$ và $e^{h(\mathbf P+\mathbf Q)}$, rồi chứng minh $e^{h\mathbf Q}e^{h\mathbf P}=\mathbf S_h$ chỉ lệch khỏi $e^{h(\mathbf P+\mathbf Q)}$ bởi các số hạng bậc $h^2$. Công thức dạng đóng của xoắn ốc trong :numref:`sec_mdl-odes-solvers` từng tách hàm mũ ma trận mà không hề sinh ra sai số. Tính chất nào dùng được ở đó lại không còn đúng ở đây? Phép tách đối xứng $e^{h\mathbf Q/2}e^{h\mathbf P}e^{h\mathbf Q/2}$ chính là bộ tích phân *nhảy cóc* của phương pháp Monte Carlo Hamilton :cite:`Neal.2011`; bậc hội tụ của nó bằng bao nhiêu?
   :exlabel:`ex_mdl-odes-solvers-symplectic-euler`

<!--en:2302f9cb-->
1. [code] **Điều chuẩn gradient ngầm.** ●● Hạ gradient là phương pháp Euler tiến trên dòng gradient (:numref:`sec_mdl-gd-as-solver`), nên mỗi bước rời khỏi dòng của $\mathcal L$ một lượng $O(\eta^2)$. Phân tích sai số ngược đi tìm một trường hiệu chỉnh $\tilde{\mathbf{f}} = \mathbf{f} + \eta\mathbf{f}_1$ sao cho dòng chính xác sau thời gian $\eta$ của nó khớp với một bước Euler tới tận bậc $O(\eta^3)$. :citet:`Barrett.Dherin.2021` chỉ ra rằng đối với hạ gradient, trường hiệu chỉnh này lại là một trường gradient của hàm mất mát hiệu chỉnh

   $$
   \tilde{\mathcal L}(\mathbf{x}) = \mathcal L(\mathbf{x}) + \frac{\eta}{4}\|\nabla \mathcal L(\mathbf{x})\|^2 .
   $$

    1. Hãy khai triển dòng chính xác của $\tilde{\mathbf{f}}$ sau thời gian $\eta$ tới bậc hai và chứng minh $\mathbf{f}_1 = -\tfrac12(\partial\mathbf{f}/\partial\mathbf{x})\,\mathbf{f}$. Từ đó hãy suy ra $\tilde{\mathcal L}$ khi $\mathbf{f} = -\nabla \mathcal L$. Số hạng cộng thêm phạt những vùng nào của không gian tham số?
    1. Với $\mathcal L(x) = \tfrac{\lambda}{2}x^2$ và $0 < \eta\lambda < 1$, hãy chứng minh các điểm lặp của hạ gradient nằm chính xác trên dòng gradient của hàm $\tfrac{\tilde{\lambda}}{2}x^2$ với $\tilde{\lambda} = -\log(1 - \eta\lambda)/\eta$. Hãy khai triển $\tilde{\lambda}$ theo $\eta$ và so sánh với độ cong của $\tilde{\mathcal L}$.
    1. Hạ gradient trên hàm bậc hai này vẫn hội tụ khi $1 < \eta\lambda < 2$, nhưng các điểm lặp đan dấu nhau. Quỹ đạo của một trường vô hướng tự trị Lipschitz không thể cắt nhau, nên ánh xạ sau thời gian $\eta$ của trường đó luôn bảo toàn thứ tự. Hãy kết luận rằng không tồn tại trường nào như vậy đi qua các giá trị của dãy lặp tại các thời điểm $k\eta$. Đối với hàm bậc hai có ma trận Hesse $\mathbf H$ trong không gian $d$ chiều, hãy chứng minh với mọi điểm xuất phát có thành phần khác không dọc theo vector riêng lớn nhất, dãy lặp không thể nằm trên dòng của bất kỳ trường gradient $-\nabla\big(\tfrac12\mathbf{x}^\top\tilde{\mathbf H}\mathbf{x}\big)$ nào một khi $\eta \ge 1/\lambda_{\max}(\mathbf H)$.
    1. Với $\mathcal L(x) = x^4/4 + x^2/2$ và $x_0 = 1.5$, hãy chạy hạ gradient tới $T = 1$ với $\eta = 0.1, 0.05, 0.025, 0.0125$. Hãy tính dòng gradient của $\mathcal L$ và của $\tilde{\mathcal L}$ tới $T = 1$ bằng `rk4` với thật nhiều bước (trong đó dòng thứ hai được tính riêng cho từng giá trị $\eta$). Hãy khớp hệ số góc cho hai sai số điểm cuối của hạ gradient theo $\eta$.
   :exlabel:`ex_mdl-odes-solvers-implicit-gradient-regularization`

<!--en:de4ebfaa-->
1. **Quả cầu nặng như một ODE rời rạc hóa.** ● Động lượng quả cầu nặng $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla \mathcal L(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$ rời rạc hóa phương trình $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x})$ của một quả cầu có khối lượng $m$ và hệ số ma sát $c$.
    1. Hãy thay $\ddot{\mathbf{x}}(t_k)$ bằng sai phân trung tâm $(\mathbf{x}_{k+1} - 2\mathbf{x}_k + \mathbf{x}_{k-1})/h^2$ và thay $\dot{\mathbf{x}}(t_k)$ bằng sai phân lùi $(\mathbf{x}_k - \mathbf{x}_{k-1})/h$. Hãy chứng minh kết quả thu được chính là quy tắc cập nhật quả cầu nặng, đồng thời biểu diễn $\eta$ và $\beta$ theo $m$, $c$ và $h$.
    1. Với $\mathcal L(x) = \tfrac{\lambda}{2}x^2$, ODE trên là dao động tử tắt dần và đạt trạng thái tắt dần tới hạn tại $c = 2\sqrt{m\lambda}$. Hãy biểu diễn điều kiện này qua $\eta$, $\beta$ và $\lambda$. Hệ thức truy hồi quả cầu nặng đạt tắt dần tới hạn khi đa thức đặc trưng $z^2 - (1 + \beta - \eta\lambda)z + \beta$ có nghiệm kép. Hãy tìm $\beta$ tương ứng và so sánh hai điều kiện khi $\eta\lambda$ nhỏ.
    1. Hệ thức truy hồi quả cầu nặng trên hàm bậc hai này hội tụ khi và chỉ khi $0 < \eta\lambda < 2(1 + \beta)$ với $0 \le \beta < 1$ (bài tập :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`a trong :numref:`sec_mdl-gradient-based-optimization` yêu cầu chứng minh điều này). Hãy chuyển điều kiện đó sang điều kiện theo $h$, $m$, $c$ và $\lambda$. Bản thân ODE tắt dần với mọi $\lambda > 0$, nhưng dạng rời rạc hóa của nó thì không. Kích thước bước ổn định lớn nhất $h$ khi $c \to 0$ bằng bao nhiêu nếu tính theo tần số góc $\sqrt{\lambda/m}$ của dao động tử? Trị riêng nào của ma trận Hesse trên hàm bậc hai kém điều kiện sẽ ấn định giới hạn bước nhảy?
   :exlabel:`ex_mdl-odes-solvers-heavy-ball-ode`

<!--en:c211ac20-->
[Thảo luận](https://d2l.discourse.group/t/36897)

<!--en:bbb83c9e-->
Bộ giải số cho ODE: độ chính xác, tính cứng và tối ưu hóa<br>**Euler và Runge–Kutta · sai số cục bộ và toàn cục · hàm ổn định R(z) · tính cứng và ổn định A · hạ gradient**

<!--en:ba7c2bbb-->
::: {.slide title="Vì sao hạ gradient bùng nổ ngay trên một mặt chảo đơn giản"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:7ea217b6-->
Khi quá trình huấn luyện phân kỳ ở tốc độ học lớn $\eta$, ta dễ đổ lỗi cho bề mặt mất mát phức tạp. Thế nhưng sự phân kỳ xảy ra ngay trên parabol lồi đơn giản nhất $\mathcal{L}(x) = 25x^2$:

<!--en:0d986400-->
- **Hạ gradient chính là phương pháp Euler:** Phép cập nhật $x_{k+1} = x_k - \eta \cdot 50x_k = (1 - 50\eta)x_k$ là một bước Euler tiến cỡ $h = \eta$ trên ODE dòng gradient $\dot{x} = -50x$.

<!--en:908210d3-->
- **Dòng chính xác so với bước rời rạc:** Quỹ đạo liên tục thực $x(t) = e^{-50t}x_0$ giảm đơn điệu về số không từ mọi điểm xuất phát.

<!--en:bb99b826-->
- **Mất ổn định do kích thước bước:** Tại $h = 0.01$, Euler nhân với $1 - 50(0.01) = 0.5$ và hội tụ; tại $h = 0.05$, dòng chính xác co lại theo $e^{-2.5} \approx 0.082$, nhưng Euler lại nhân với $1 - 50(0.05) = -1.5$, làm đổi dấu và bùng nổ.

<!--en:a82f52d0-->
Phương trình vi phân $\dot{x} = -50x$ hoàn toàn ổn định – chính **các bước số học** bị mất ổn định bất cứ khi nào $h > 2/50 = 0.04$.

<!--en:07faf183-->
::: {.slide title="Euler tiến như bài toán lãi kép trên trường vector"}

<!--en:b9a796ef-->
[Bộ giải bậc nhất]{.kicker}

<!--en:5c8283f8-->
Với kích thước bước $h = T/n$ và các mốc lưới $t_n = nh$, **Euler tiến** đóng băng mũi tên vận tốc tại đầu mỗi bước:

<!--en:478ff266-->
- **Lãi kép trên $\dot{x} = x$ ($x_0 = 1, T = 1$):** $n$ bước tính ra $x_n = (1 + 1/n)^n \to e \approx 2.7183$.

<!--en:9f2059d6-->
- **Độ chính xác bậc nhất ($p = 1$):** Nhân đôi $n$ làm giảm một nửa sai số điểm cuối $|x_n - e| \approx \frac{e}{2n} \approx 1.36\,h$.

<!--en:2f40e769-->
::: {.slide title="Sai số cụt cục bộ và sự tích lũy sai số toàn cục"}

<!--en:44a9369d-->
[Phân tích sai số I]{.kicker}

<!--en:740bea4f-->
- **Sai số cụt cục bộ ($\|\mathbf{r}_n\| \le \frac12 M h^2$):** Một bước Euler đơn lẻ xuất phát trên quỹ đạo thực sai lệch cỡ $O(h^2)$.

<!--en:c04dd962-->
- **Truy hồi sai số một bước:** Với trường $L$-Lipschitz, sai số toàn cục $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$ thỏa mãn $\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac12 M h^2$.

<!--en:1c341ff4-->
- **Vì sao mất một lũy thừa của $h$:** Cộng dồn $n = T/h$ bước làm xuất hiện phép chia cho $h$, dẫn tới bậc toàn cục $p = 1$: $\varepsilon_n \le \frac{Mh}{2L}(e^{LT} - 1) = O(h)$.

<!--en:81157bf2-->
::: {.slide title="Chứng minh hội tụ toàn cục bậc 1 cho Euler tiến"}

<!--en:0c621399-->
[Phân tích sai số II]{.kicker}

<!--en:40db3060-->
Mở rộng hệ thức truy hồi $\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac{1}{2}Mh^2$ từ $\varepsilon_0 = 0$ qua $n \le T/h$ bước đưa về tổng một cấp số nhân:

<!--en:7ffe9e99-->
- **Nơi một lũy thừa của $h$ mất đi:** Tích lũy $T/h$ sai số cục bộ cỡ $O(h^{p+1})$ tương đương chia cho $h$, tạo ra sai số toàn cục **bậc $p$** ($O(h^p)$).

<!--en:23a774b8-->
- **Khi nào $e^{LT}$ chặt và khi nào bi quan:** Trên trường giãn $\dot{x} = x$ ($L=1, M=e$), cận cho $2.3h$ so với sai số thực $1.36h$. Trên trường co $\dot{x} = -50x$, $L = 50$ bỏ qua dấu của độ dốc nên dự đoán $e^{50} \approx 5 \times 10^{21}$, trong khi các bước ổn định thực chất làm co sai số cũ theo hệ số $|1 - 50h| < 1$.

<!--en:4fedd32f-->
::: {.slide title="Thăm dò độ dốc bên trong bước nhảy: hình học Runge–Kutta"}

<!--en:571d3e30-->
[Bộ giải bậc cao]{.kicker}

<!--en:9cdbaa4a-->
Euler tiến gắn chặt vào độ dốc ban đầu trong khi quỹ đạo thực uốn cong đi hướng khác. **Các phương pháp Runge–Kutta** thăm dò trường vector tại các điểm trung gian bên trong bước nhảy để triệt tiêu các số hạng Taylor bậc cao:

<!--en:79046679-->
Trên $\dot{x} = x$ từ $x_0 = 1$ chỉ với một bước lớn $h = 1$ (giá trị đúng $e \approx 2.718$): Euler đạt $2.0$, phương pháp điểm giữa đạt $2.5$ và RK4 gồm 4 giai đoạn đạt $2.708$ (sai lệch dưới $0.4\%$).

<!--en:72a7c90f-->
::: {.slide title="Bộ giải bậc hai: phương pháp điểm giữa và phương pháp Heun"}

<!--en:48cdf035-->
[Phương pháp bậc 2]{.kicker}

<!--en:0cc698ad-->
Tính trường vector **hai lần mỗi bước** giúp khớp số hạng đạo hàm cấp hai $O(h^2)$ là $\ddot{x} = f'(x)f(x)$ trong khai triển Taylor thực, chỉ để lại sai số cục bộ $O(h^3)$ và sai số toàn cục **bậc $p = 2$**:

<!--en:c2c62708-->
- **Phương pháp điểm giữa hiện:** Đi thử nửa bước Euler để lấy mẫu độ dốc tại điểm giữa $t_n + h/2$:
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \frac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$$

<!--en:40551695-->
- **Kiểm chứng Taylor (1D):**
  $$x + h f\!\left(x + \tfrac{h}{2}f\right) = x + hf + \tfrac{h^2}{2}f'f + O(h^3)$$

<!--en:7ff0d111-->
- **Phương pháp Heun (quy tắc hình thang hiện):** Đi thử trọn một bước Euler rồi lấy trung bình cộng độ dốc ở đầu bước và cuối bước:
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + \frac{h}{2}\Big[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}\big(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n)\big)\Big]$$

<!--en:d264344f-->
- **Vai trò trong mô hình khuếch tán:** Các bộ lấy mẫu khuếch tán và khớp dòng hiện đại (như EDM) dùng phương pháp Heun để cắt giảm mạnh số bước lấy mẫu.

<!--en:283822c8-->
::: {.slide title="Phương pháp Runge–Kutta bậc bốn cổ điển (RK4)"}

<!--en:bfe7f948-->
[Bộ giải chủ lực]{.kicker}

<!--en:a70a245a-->
**RK4 cổ điển** thăm dò bốn độ dốc mỗi bước (điểm đầu $\mathbf{k}_1$, hai điểm giữa $\mathbf{k}_2, \mathbf{k}_3$ và điểm cuối $\mathbf{k}_4$) rồi tổ hợp bằng trọng số Simpson:

<!--en:a5848813-->
- **Độ chính xác bậc bốn ($O(h^4)$):** Giảm một nửa $h$ giúp co nhỏ sai số toàn cục đi $2^4 = 16\times$ (so với $2\times$ của Euler và $4\times$ của Heun) với chi phí $4$ lần tính trường mỗi bước.

<!--en:82dc0d4a-->
::: {.slide title="Hàm ổn định R(z) trên phương trình thử"}

<!--en:06e0b45b-->
[Đa thức thống nhất]{.kicker}

<!--en:6ac81d98-->
Trên một mode riêng vô hướng $\dot{y} = \lambda y$ ($z = h\lambda$), một bước của bộ giải nhân trạng thái với **hàm ổn định** $y_{n+1} = R(z)y_n$:

<!--en:80c84f4e-->
- **Các đa thức Taylor hiện:** Euler có $R(z) = 1 + z$ ($p=1$); điểm giữa và Heun có $R(z) = 1 + z + \tfrac12 z^2$ ($p=2$); RK4 cắt cụt chuỗi $e^z$ tới hết số hạng $\frac{1}{24}z^4$ ($p=4$).

<!--en:d4573137-->
- **Hai vai trò của $R(z)$:** Mức độ khớp $e^z$ quanh $z = 0$ ấn định **bậc chính xác** $p$; miền $\{|R(z)| < 1\}$ ấn định **tính ổn định số**.

<!--en:1436ad64-->
::: {.slide title="Lập trình Euler tiến và RK4"}

<!--en:a5a60910-->
[Lập trình gọn gàng]{.kicker}

<!--en:28680d2e-->
Cả hai bộ giải hiện đều chỉ cần một vòng lặp qua $n$ bước cỡ $h = T/n$ cùng các lời gọi hàm tính trường vector `f(x)`:

<!--en:fd9db6c2-->
::: {.slide title="Bậc chính xác ở cùng khối lượng tính toán"}

<!--en:1cf1469e-->
[Đo kiểm trên xoắn ốc]{.kicker}

<!--en:47a8e1a0-->
Trên xoắn ốc phẳng $\mathbf{A} = -\frac{1}{2}\mathbf{I} + \mathbf{K}$ ($\lambda = -0.5 \pm \mathrm{i}$, $|\lambda T|^2 = 5$ tại $T = 2$), $R(z)$ dự đoán sai số toàn cục là $1.84/n$ cho Euler và $0.343/n^4$ cho RK4:

<!--en:d9f8dd70-->
- **Hệ số góc log–log đo được:** Hồi quy tuyến tính xác nhận bậc $1.04$ cho Euler và $4.02$ cho RK4.

<!--en:f15f84e0-->
- **Cùng ngân sách (512 lần tính trường):** $512$ bước Euler cho sai số $3.6 \times 10^{-3}$, trong khi $128$ bước RK4 ($4 \times 128 = 512$ lần tính trường) đạt $1.3 \times 10^{-9}$ – chính xác hơn sáu bậc độ lớn.

<!--en:31451ab8-->
- **Chi phí để Euler bắt kịp RK4:** Muốn đạt $1.3 \times 10^{-9}$ bằng Euler cần tới $n \approx 1.4 \times 10^9$ lần tính trường.

<!--en:f28a6094-->
::: {.slide title="Kích thước bước thích nghi và bộ tích phân symplectic"}

<!--en:31657a86-->
[Bộ giải chuyên biệt]{.kicker}

<!--en:7a5786de-->
- **Điều khiển bước thích nghi (Dormand–Prince RK45):** So sánh hai bậc nhúng $p$ và $p+1$ trên cùng các giai đoạn ($\Delta = \|\hat{\mathbf{x}} - \mathbf{x}\|$) rồi co giãn $h \leftarrow 0.9\,h(\text{tol}/\Delta)^{1/(p+1)}$.

<!--en:f2c8eea6-->
- **Euler symplectic và nhảy cóc (HMC):** Cập nhật $q_{n+1} = q_n + h p_n$ rồi $p_{n+1} = p_n - h q_{n+1}$ trên dao động tử Hamilton bảo toàn chính xác diện tích không gian pha ($\det\mathbf{S}_h = 1$) ở mọi $h$ và giữ quỹ đạo bị chặn với mọi $h < 2$.

<!--en:f4bd28f2-->
::: {.slide title="Tính cứng: các mode nhanh đã tắt vẫn kìm hãm kích thước bước"}

<!--en:6d547161-->
[Nút thắt tính cứng]{.kicker}

<!--en:b76babdd-->
Một hệ được gọi là **cứng** khi một mode tắt dần rất nhanh vẫn ép bộ giải hiện phải đi bước cực nhỏ từ lâu sau khi mode đó đã biến mất:

<!--en:9e46467c-->
- **Bẫy ổn định:** Tới $t = 0.1$, thành phần $x_1(t) = e^{-50t}$ đã tắt hẳn và bước $h = 0.1$ bám theo $e^{-t}$ trong khoảng sai số $5\%$. Thế nhưng Euler tiến vẫn nhân $x_1$ với $1 - 50(0.1) = -4$ mỗi bước, bùng nổ trừ phi $h < 2/50 = 0.04$.

<!--en:8994408e-->
::: {.slide title="Euler lùi và tính ổn định A vô điều kiện"}

<!--en:82949b24-->
[Bộ giải ẩn]{.kicker}

<!--en:dabc3368-->
**Euler lùi** đánh giá mũi tên vận tốc tại *điểm cuối* của bước nhảy:

<!--en:b2d6b740-->
- **Ổn định A vô điều kiện:** $|(1 - z)^{-1}| < 1$ trên toàn bộ nửa mặt phẳng phức bên trái $\operatorname{Re}z < 0$ (tại $h = 0.1, \lambda = -50$, nó dập tắt biên độ đi $1/6$ mỗi bước thay vì bùng nổ).

<!--en:24e4a138-->
- **Đánh đổi tính toán:** Đòi hỏi giải một hệ tuyến tính hoặc lặp Newton ở mỗi bước.

<!--en:9cb54836-->
::: {.slide title="Đo lường tính cứng: bước hiện so với bước ẩn"}

<!--en:f473cea7-->
[Thí nghiệm số]{.kicker}

<!--en:82d1b9fa-->
So sánh Euler tiến và Euler lùi trên $\dot{\mathbf{x}} = \mathrm{diag}(-50, -1)\mathbf{x}$ tại $T = 1$ qua các kích thước bước $h \in [0.01, 0.10]$:

<!--en:6b79e2f9-->
Tại $h = 0.10$, cả hai bộ giải đều bám theo mode chậm $e^{-1} \approx 0.3679$ trong phạm vi $5\%$ ($0.3487$ và $0.3855$), nhưng Euler tiến làm mode nhanh bùng nổ lên $1.0 \times 10^6$ trong khi Euler lùi dập nó xuống $1.7 \times 10^{-8}$.

<!--en:830cd541-->
::: {.slide title="Miền ổn định trong mặt phẳng phức z = hλ"}

<!--en:d317149d-->
[Tính ổn định A]{.kicker}

<!--en:456894ca-->
**Miền ổn định** $\{z \in \mathbb{C} : |R(z)| < 1\}$ của bộ giải cho biết những tổ hợp nào giữa kích thước bước $h$ và trị riêng $\lambda$ sẽ tắt dần:

<!--en:136fe23c-->
- **Hình tròn Euler tiến ($|1 + z| < 1$):** Hình tròn đơn vị tâm tại $-1$, vươn tới $z = -2$ trên trục thực. Phép quay không tắt dần ($z = \mathrm{i}hb$) nằm ngoài hình tròn nên xoắn ra xa ở mọi $h > 0$.

<!--en:bac227e0-->
- **Miền có thùy của RK4:** Vươn tới $z \approx -2.79$ trên tia thực âm và phủ được một đoạn trên trục ảo.

<!--en:0c16df45-->
- **Không phương pháp RK hiện nào ổn định A:** Mọi phương pháp Runge–Kutta hiện $s$ giai đoạn đều có $R(z)$ là đa thức bậc $\le s$, buộc phải phân kỳ khi $|z| \to \infty$. Chỉ các bộ giải ẩn như Euler lùi mới phủ trọn nửa mặt phẳng trái $\operatorname{Re}z < 0$ (**tính ổn định A**).

<!--en:85195b7e-->
::: {.slide title="Hạ gradient là Euler tiến trên dòng gradient"}

<!--en:1c4ce518-->
[Tối ưu hóa như hệ động lực]{.kicker}

<!--en:5ee043f2-->
Đi xuống dốc liên tục nhanh nhất trên hàm mất mát $\mathcal{L}(\mathbf{x})$ xác định **dòng gradient** $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$, dọc theo đó $\frac{d}{dt}\mathcal{L}(\mathbf{x}(t)) = -\|\nabla\mathcal{L}\|^2 \le 0$. Hạ gradient với tốc độ học $\eta$ chính là Euler tiến với $h = \eta$:

<!--en:0d3a0a16-->
- **Trần tốc độ học:** Mỗi trị riêng $\lambda_i > 0$ của ma trận Hesse $\mathbf{H}$ tiến triển với $z_i = -\eta\lambda_i$. Điều kiện ổn định $|1 - \eta\lambda_i| < 1$ cho mọi mode đòi hỏi:
  $$\eta < \frac{2}{\lambda_{\max}(\mathbf{H})}$$

<!--en:f57ab85f-->
- **Kém điều kiện chính là tính cứng:** Khi $\eta$ bị kìm hãm bởi độ cong gắt nhất $\lambda_{\max}$, phương thoải nhất $\lambda_{\min}$ chỉ co được tối đa $2\lambda_{\min}/\lambda_{\max} = 2/\kappa$ sau mỗi bước.

<!--en:c16e7de7-->
::: {.slide title="Ba bộ giải trên thung lũng bậc hai kém điều kiện"}

<!--en:f473cea7-2-->
[Thí nghiệm số]{.kicker}

<!--en:45d0e585-->
Tích phân dòng gradient $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ trên $\mathcal{L}(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top\mathrm{diag}(10, 1)\mathbf{x}$ qua $100$ bước cỡ $\eta$:

<!--en:d0323da4-->
**Ngưỡng trần là một thương số:** Ma trận Hesse của hàm mất mát cung cấp mẫu số $\lambda_{\max} = 10$, trong khi biên ổn định thực của bộ giải cung cấp tử số ($2 / 10 = 0.20$ với Euler, $2.79 / 10 = 0.279$ với RK4 và $\infty$ với Euler lùi).

<!--en:411d1ff6-->
::: {.slide title="Vì sao các bộ tối ưu học sâu dùng Euler (và động lượng)"}

<!--en:a723b9bd-->
[Đánh đổi hệ thống]{.kicker}

<!--en:735171b8-->
- **Thời gian dòng tối đa trên mỗi gradient:** Với $\lambda_{\max} = 10$, Euler tiến được $0.200$ đơn vị thời gian dòng cho mỗi lần tính gradient, trong khi RK4 4 giai đoạn chỉ tiến được $0.279/4 = 0.070$ đơn vị trên mỗi gradient.

<!--en:54eb5147-->
- **Điểm cuối quan trọng hơn đường đi:** Tối ưu hóa chỉ cần chạm tới $\mathbf{x}^\star$, và sai số ngược của Euler còn ngầm điều chuẩn $\mathcal{L}(\mathbf{x}) + \frac{\eta}{4}\|\nabla\mathcal{L}(\mathbf{x})\|^2$.

<!--en:97d1095f-->
- **Động lượng đổi sang ODE khác:** Động lượng quả cầu nặng rời rạc hóa dao động tử tắt dần bậc hai $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla\mathcal{L}$ để đạt tốc độ tỷ lệ với $\sqrt{\kappa}$ mà chỉ tốn $1$ gradient mỗi bước.

<!--en:397ebff9-->
::: {.slide title="Kiểm tra khái niệm: bậc hội tụ, tính cứng và miền ổn định"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:1e5981e1-->
Hãy giải ba câu hỏi sau về bộ giải số:

<!--en:1b0cb434-->
1. **Tốc độ giảm sai số so với chi phí:** Bạn chia đôi kích thước bước $h \to h/2$ trên một ODE trơn. Sai số toàn cục giảm đi bao nhiêu lần đối với **phương pháp Heun** và đối với **RK4**?

<!--en:250cae3c-->
2. **Trần kích thước bước trên xoắn ốc:** Với xoắn ốc phẳng có trị riêng $\lambda = -0.5 \pm \mathrm{i}$, Euler tiến có $|1 + h\lambda|^2 = (1 - 0.5h)^2 + h^2$. Kích thước bước $h$ lớn nhất để dãy lặp Euler tắt dần là bao nhiêu?

<!--en:c41a9a82-->
3. **Hình thái phân kỳ:** Khi $\eta$ vừa vượt quá trần ổn định trên $\dot{x} = -10x$, sự phân kỳ của **Euler** tại $\eta = 0.21$ khác về mặt trực quan như thế nào so với sự phân kỳ của **RK4** tại $\eta = 0.29$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:65ad4bbd-->
1. Heun (bậc 2) giảm $2^2 = 4\times$; RK4 (bậc 4) giảm $2^4 = 16\times$.

<!--en:cd9ec00d-->
3. Hệ số nhân của Euler $R(-2.1) = 1 - 2.1 = -1.1 < -1$ mang dấu âm, nên các điểm lặp **nhảy dích dắc** qua lại đáy thung lũng với biên độ tăng dần. Đa thức của RK4 cho $R(-2.9) = +1.187 > 1$ mang dấu dương, nên các điểm lặp **leo đơn điệu lên dốc** ở một bên sườn mà không đổi dấu.

<!--en:5ec6dc14-->
::: {.slide title="Tóm tắt: bộ giải số và tính ổn định"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:dd344759-->
| Bộ giải / khái niệm | Công thức cập nhật | Bậc $p$ | Điều kiện ổn định ($z = h\lambda$) | Vai trò trong học sâu |

<!--en:6c7f95b6-->
| **Euler tiến** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n, t_n)$ | $1$ ($O(h)$) | $\|1 + z\| < 1$ ($h < 2/\|\lambda\|$) | Hạ gradient, khối ResNet, DDIM |

<!--en:eced7ecc-->
| **Phương pháp Heun** | $\mathbf{x}_n + \frac{h}{2}[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n))]$ | $2$ ($O(h^2)$) | $\|1 + z + \frac{1}{2}z^2\| < 1$ | Bộ lấy mẫu khuếch tán và khớp dòng 2 giai đoạn |

<!--en:fe10109e-->
| **RK4 cổ điển** | $\mathbf{x}_n + \frac{h}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)$ | $4$ ($O(h^4)$) | $\|1 + z + \frac{z^2}{2} + \frac{z^3}{6} + \frac{z^4}{24}\| < 1$ | Dòng chuẩn hóa liên tục độ chính xác cao |

<!--en:b5539711-->
| **Euler lùi** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_{n+1}, t_{n+1})$ | $1$ ($O(h)$) | $\|(1 - z)^{-1}\| < 1$ (ổn định A trên $\operatorname{Re}z < 0$) | Hệ cứng và tối ưu hóa toán tử gần kề |

<!--en:5c013ba7-->
| **Dòng gradient** | $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$, $\mathbf{J} = -\mathbf{H}$ | – | $\eta < 2/\lambda_{\max}(\mathbf{H})$ dưới Euler | Giải thích bùng nổ tốc độ học và số điều kiện $\kappa$ |
