<!--en:321a9f76-->
# Vi phân tự động

<!--en:0648fb11-->
Xuyên suốt Phần Cơ bản của cuốn sách này, mọi gradient đều đến từ một lời gọi duy nhất tới bộ máy vi phân tự động của framework. Mục trước đã chỉ ra lời gọi đó tính đại lượng toán học gì: đạo hàm của mạng nơ-ron là tích các ma trận Jacobi, mỗi tầng một ma trận, và thứ tự nhân các ma trận ấy quyết định chi phí tính toán. Tuy nhiên, một chương trình thực tế không phải danh sách ma trận xếp gọn gàng; nó là chuỗi các phép cộng, phép nhân và lời gọi hàm. Làm thế nào một framework trích xuất các nhân tử ấy từ mã nguồn thông thường, và làm thế nào nó nhân chúng theo thứ tự rẻ nhất?

<!--en:1631e647-->
Mức tiết kiệm của thứ tự nhân rẻ lộ rõ không thể nhầm lẫn trên một mạng hiện đại. Hãy xét một mô hình có $10^8$ tham số và xuất ra một mất mát vô hướng duy nhất $\ell$. Mỗi bước huấn luyện cần đạo hàm của $\ell$ theo cả $10^8$ tham số. Cách sai phân hữu hạn trực tiếp dịch nhẹ từng tham số một, chạy lại mạng rồi chia độ biến thiên của $\ell$ cho lượng dịch chuyển. Cách đó đòi hỏi $10^8$ lần chạy cho mỗi bước. Với tốc độ 10 ms mỗi lần chạy, tính riêng một gradient sẽ mất $10^6$ giây, tức gần mười hai ngày, mà việc chọn cỡ bước vẫn đưa thêm sai số cắt cụt và sai số làm tròn. Lan truyền ngược trả về toàn bộ $10^8$ đạo hàm, chính xác tới giới hạn làm tròn dấu phẩy động, chỉ với chi phí xấp xỉ ba lần chạy xuôi, tức khoảng 30 ms. Mục này giải thích thừa số $10^8$ đó đã biến đi đâu.

<!--en:ed16a9dd-->
Ý tưởng cốt lõi đơn giản đến bất ngờ: tích các ma trận Jacobi có thể được tính từ một trong hai đầu. Nếu bắt đầu từ đầu vào, mỗi lượt duyệt lan truyền một hướng đầu vào về phía trước, nên $10^8$ đầu vào đòi hỏi $10^8$ lượt duyệt. Nếu bắt đầu từ phía hàm mất mát, mỗi lượt duyệt lan truyền một hướng đầu ra ngược về sau, mà hàm mất mát vô hướng thì chỉ có duy nhất một đầu ra.

<!--en:625eb165-->
Trong :numref:`sec_autograd`, chúng ta đã thấy cách gọi cả hai chế độ trong một framework học sâu. Ở đây ta mở nắp bộ máy bên trong: tự xây dựng chế độ xuôi và chế độ ngược từ đầu chỉ trong vài chục dòng mã Python, chứng minh chúng trả về đúng đạo hàm thực, lần theo một lượt lan truyền ngược bằng tay và đo chi phí của từng chế độ. Sau đó ta ghép hợp hai chế độ để tính độ cong bậc hai dọc theo một hướng và để lấy đạo hàm nghiệm của một phương trình mà không cần lấy đạo hàm xuyên qua chính bộ giải. Hai kết luận quan trọng nhất nổi bật lên trên hết: tính giá trị một chương trình trên *số kép* sẽ tự động cho đạo hàm (mệnh đề duy nhất của mục), và mỗi lượt quét chỉ tốn một bội số nhỏ của một lần chạy chương trình, trong đó chế độ xuôi cần một lượt quét cho mỗi hướng đầu vào còn chế độ ngược cần một lượt quét cho mỗi hướng đầu ra. Bạn đọc trong lần đọc đầu có thể để dành :numref:`subsec_mdl-composing-products` cho lần đọc thứ hai.

<!--en:1f40d413-->
Ba ví dụ nhỏ xuyên suốt sẽ làm điểm tựa cho toàn bộ thảo luận: hàm log-sum-exp của chương là $\ell(\mathbf x)=\log\sum_j e^{x_j}$, có gradient là hàm softmax; ánh xạ phẳng $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ từ mục trước; và biểu thức đa thức $y=(uv+u)^2$, đủ nhỏ để lần theo trọn vẹn bằng tay.

<!--en:857f9054-->
Chúng ta sử dụng các câu lệnh nhập thư viện sau xuyên suốt mục này.

<!--en:7286bb23-->
## Chế độ xuôi và số kép

<!--en:12712f02-->
### Số kép

<!--en:c9c7c82f-->
Chúng ta muốn thu được cả giá trị của chương trình lẫn đạo hàm của nó chỉ từ một lần chạy duy nhất, không cần tinh chỉnh cỡ bước và không cần viết sẵn công thức ký hiệu nào cho $f'$. Thủ thuật nằm ở một mở rộng cực kỳ nhỏ của trường số thực. Ta bổ sung một ký hiệu mới $\varepsilon$ khác không nhưng có bình phương triệt tiêu:

<!--en:227df8ba-->
Chỉ với một quy tắc duy nhất này, ta tính toán trên các biểu thức có dạng $a+b\varepsilon$, gọi là *số kép* (dual number), bằng những quy tắc đại số thông thường. Mọi quy tắc lấy đạo hàm trong :numref:`sec_mdl-single_variable_calculus` đều vận hành bằng cách bỏ đi các số hạng bậc hai, và việc đặt $\varepsilon^2=0$ đưa thẳng thao tác lược bỏ ấy vào ngay trong số học.

<!--en:0b154256-->
Hãy xem điều gì xảy ra khi áp dụng quy tắc này cho $3+\varepsilon$. Bình phương và lập phương biểu thức đó cho ta

<!--en:fb75e3df-->
Hãy nhìn vào hệ số của $\varepsilon$: hai số $6$ và $27$ chính là đạo hàm của $x^2$ và $x^3$ tại $x=3$. Ta không hề viện dẫn quy tắc đạo hàm nào; các đạo hàm tự khắc rơi ra từ phép nhân. Điều tương tự đúng cho bất kỳ tích nào. Nhân hai số kép và bỏ số hạng chứa $\varepsilon^2$ cho ta

<!--en:197effbc-->
Nếu $b$ và $d$ là đạo hàm của hai đại lượng có giá trị lần lượt là $a$ và $c$, thì $ad+bc$ chính là đạo hàm của tích hai đại lượng ấy. Phép nhân số kép đơn giản chính là quy tắc đạo hàm tích.

<!--en:37da98d4-->
Một độc giả hoài nghi có thể phản biện rằng không con số nào khác không mà bình phương lại bằng không được. Dĩ nhiên không số thực nào làm được điều đó, nhưng ma trận thì dễ dàng làm được. Hãy chọn $\varepsilon=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$. Khi đó $\varepsilon^2=\mathbf 0$, số kép $a+b\varepsilon$ trở thành ma trận kích thước $2\times2$ là $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)$, và phép nhân ma trận thông thường $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)\left(\begin{smallmatrix}c&d\\0&c\end{smallmatrix}\right)=\left(\begin{smallmatrix}ac&ad+bc\\0&ac\end{smallmatrix}\right)$ tái tạo đúng :eqref:`eq_mdl-dual-mul`. Số kép cụ thể chẳng kém gì các ma trận $2\times2$, giống hệt như số phức cụ thể chẳng kém gì các phép quay và co giãn trên mặt phẳng.

<!--en:741a785b-->
Các chương trình thực tế còn gọi những hàm sơ cấp như $\sin$, $\exp$ và $\log$. Với hàm $\varphi$ biểu diễn bởi chuỗi Taylor quanh $a$, thay $a+b\varepsilon$ vào chuỗi sẽ triệt tiêu mọi số hạng từ $(b\varepsilon)^2$ trở đi, chỉ để lại xấp xỉ tuyến tính:

<!--en:ca831bcd-->
Nhờ vậy $e^{a+b\varepsilon}=e^a+e^a b\,\varepsilon$ và $\sin(a+b\varepsilon)=\sin a+(\cos a)\,b\,\varepsilon$ là hệ quả bắt buộc từ chính cấu trúc đại số. Đối với một phép toán nguyên thủy chỉ khả vi tại $a$ chứ không giải tích, ta lấy công thức trên làm định nghĩa cho tác động của nó lên số kép. Trong cả hai trường hợp, thành phần đi với $\varepsilon$ đều tuân theo quy tắc dây chuyền: đạo hàm đầu vào $b$ của đối số được nhân với đạo hàm cục bộ $\varphi'(a)$.

<!--en:6b5f4848-->
**Mệnh đề (số kép tính đạo hàm).** *Giả sử $f$ là biểu thức được xây dựng từ các hằng số, phép đồng nhất, phép cộng, phép nhân và các hàm nguyên thủy $\varphi$ (chẳng hạn $\sin$, $\exp$, $\log$). Giả sử mỗi hàm nguyên thủy đều khả vi tại đối số mà nó nhận khi tính $f$ tại $x$ (với $\log$ là đối số dương). Khi đó việc tính cùng biểu thức ấy trên số kép $x+\varepsilon$ cho kết quả*

<!--en:e49bb84e-->
**Chứng minh.** Ta chứng minh bằng quy nạp cấu trúc trên biểu thức. Hằng số $c$ được biểu diễn là $c+0\varepsilon$ và hàm đồng nhất là $x+1\varepsilon$, nên thành phần $\varepsilon$ của chúng lần lượt là đạo hàm tương ứng, $0$ và $1$. Bây giờ giả sử hai biểu thức con thỏa mãn $g(x+\varepsilon)=g(x)+g'(x)\varepsilon$ và $h(x+\varepsilon)=h(x)+h'(x)\varepsilon$. Tổng của chúng có thành phần $\varepsilon$ là $g'+h'=(g+h)'$. Theo :eqref:`eq_mdl-dual-mul`, tích của chúng có thành phần $\varepsilon$ là $g'h+gh'=(gh)'$. Cuối cùng, tác động hàm nguyên thủy $\varphi$ lên $g$ sinh ra, theo quy tắc ở trên với $a=g(x)$ và $b=g'(x)$, thành phần $\varepsilon$ bằng $\varphi'(g(x))\,g'(x)=(\varphi\circ g)'(x)$. Mọi phép kết hợp các biểu thức con đều bảo toàn tính chất này, nên biểu thức đầy đủ thỏa mãn :eqref:`eq_mdl-dual-eval`. $\blacksquare$

<!--en:6948668f-->
Do đó, để lấy đạo hàm một chương trình, ta chỉ việc chạy nó trên $x+\varepsilon$ rồi đọc thành phần $\varepsilon$ ở đầu ra. Chương trình có vòng lặp và rẽ nhánh cũng được xử lý hoàn toàn tự động: với bất kỳ đầu vào cố định nào, chương trình thực thi một dãy cụ thể các phép toán sơ cấp, tức một biểu thức có đúng dạng trên, và lượt chạy số kép lấy đạo hàm của nhánh thực thi đó (:numref:`subsec_autograd_control_flow` minh họa điều này trên các framework). Tuy nhiên cần lưu ý rằng kết quả thu được là đạo hàm của nhánh thực thi đã chạy, chỉ bằng $f'(x)$ nếu mọi đầu vào lân cận đều đi theo cùng các nhánh ấy. Một chương trình trả về `x` nếu `x != 0` và `0.0` nếu ngược lại thực chất tính hàm đồng nhất, thế nhưng tại $x=0$ nó chạy nhánh hằng số nên lượt chạy số kép báo hệ số góc bằng $0$. Đây chính là hiện tượng ta đã gặp với $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$ trong :numref:`subsec_mdl-nonsmooth-training`. Thành phần $\varepsilon$ của đầu vào, ở đây bằng $1$, được gọi là *hạt giống* (seed). Không biểu thức ký hiệu nào cho $f'$ từng được dựng lên và cũng không cần chọn cỡ bước nào; sai số duy nhất là làm tròn dấu phẩy động.

<!--en:eacd806e-->
### Bộ máy chế độ xuôi

<!--en:7d348b44-->
Nạp chồng toán tử biến thẳng cấu trúc đại số này thành mã nguồn. Lớp `Dual` dưới đây lưu giá trị $a$ cùng phần đạo hàm $b$ của nó, mà ta gọi là *tiếp tuyến* (tangent) và ký hiệu là $\dot v$ cho đại lượng $v$. Lớp này lập trình :eqref:`eq_mdl-dual-mul` cho toán tử `*` và trang bị quy tắc hàm nguyên thủy cho `sin`, `exp` cùng `log`. Biến đếm cấp lớp `ops` ghi nhận số phép toán nguyên thủy đã thực thi, dùng để đo chi phí trong :numref:`subsec_mdl-cost-asymmetry`.

<!--en:574827a6-->
Hãy kiểm tra lớp `Dual` trên hàm $f(x)=\sin(x^2)+e^x$ tại $x=1.3$ bằng cách truyền vào $1.3+\varepsilon$, rồi đối chiếu thành phần $\varepsilon$ của kết quả với đạo hàm tính tay $f'(x)=2x\cos(x^2)+e^x$:

<!--en:a240c9e2-->
Chỉ một lần chạy duy nhất trả về cả giá trị hàm $4.6622$ lẫn đạo hàm $3.360101$, khớp với công thức giải tích tới từng chữ số được in ra.

<!--en:90a10706-->
Tuy nhiên, ví dụ một biến che khuất hạn chế lớn nhất của chế độ xuôi. Hãy xét hàm log-sum-exp tại đầu vào ba chiều $\mathbf x=(1,-0.5,2)$, có gradient là vector softmax $\partial\ell/\partial x_j=e^{x_j}/\sum_k e^{x_k}=p_j$. Chế độ xuôi cần bao nhiêu lượt chạy để thu được toàn bộ gradient này? Khởi tạo hạt giống của đầu vào thứ $j$ bằng $1$ và mọi đầu vào khác bằng $0$ chỉ cho duy nhất một đạo hàm riêng $\partial\ell/\partial x_j$ trong thành phần $\varepsilon$ ở đầu ra, ngoài ra không có gì thêm.

<!--en:4f9c4181-->
Phải mất ba lượt chạy. Mỗi lượt đều tính lại cùng giá trị $2.371539$ và chỉ thu về đúng một tọa độ softmax: $0.253716$, $0.056612$ hoặc $0.689672$. Tổng quát hơn, gradient theo $n$ đầu vào đòi hỏi $n$ lượt chạy. Đối với mạng $10^8$ tham số ở đầu mục, con số đó đưa ta quay trở lại đúng $10^8$ lần chạy chương trình. Chế độ xuôi loại bỏ được cỡ bước sai phân hữu hạn, nhưng không giảm được số lần chạy.

<!--en:63962663-->
### Tiếp tuyến vector và các cột ma trận Jacobi

<!--en:7c11e887-->
Bây giờ hãy xét ánh xạ nhận giá trị vector $\mathbf f:\mathbb R^n\to\mathbb R^m$ có ma trận Jacobi kích thước $m\times n$ là $\mathbf J$. Một lượt lan truyền xuôi đơn lẻ tính ra đại lượng gì? Giả sử ta gieo hạt giống cho các đầu vào theo hướng tùy ý $\mathbf v$, đặt đầu vào thứ $j$ thành $x_j+v_j\varepsilon$. Áp dụng mệnh đề cho lát cắt một chiều $t\mapsto f_i(\mathbf x+t\mathbf v)$ cho thấy đầu ra thứ $i$ có dạng $f_i(\mathbf x)+(\nabla f_i\cdot\mathbf v)\,\varepsilon$. Do đó, gom các thành phần $\varepsilon$ trên cả $m$ đầu ra sẽ tạo thành vector $\mathbf J\mathbf v$, gọi là *tích ma trận Jacobi–vector* (JVP). Khi $\mathbf v$ là vector cơ sở chuẩn thứ $j$ ký hiệu $\mathbf e_j$, phép nhân JVP trích ra đúng cột thứ $j$ của $\mathbf J$. Một lượt lan truyền xuôi đẩy một hướng đầu vào đi xuyên qua toàn bộ ánh xạ.

<!--en:cc2575ea-->
Hãy kiểm chứng điều này trên ánh xạ phẳng $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ tại $(0.5,0.5)$. Ma trận Jacobi của nó, nơi hàng thứ $i$ chứa các đạo hàm riêng của đầu ra thứ $i$, bằng

<!--en:7c90f53d-->
Hai lượt lan truyền xuôi, khởi tạo hạt giống lần lượt bằng $\mathbf e_1$ rồi $\mathbf e_2$, khôi phục trọn vẹn hai cột của ma trận đó.

<!--en:df092509-->
Hãy để ý rằng không có gì trong lớp `Dual` ép buộc tiếp tuyến phải là số vô hướng. Nếu ta gán cho $x$ tiếp tuyến vector $(1,0)$ và gán cho $y$ tiếp tuyến vector $(0,1)$, mỗi phép toán sẽ lan truyền đồng thời cả hai hướng đầu vào, và tiếp tuyến của đầu ra thứ $i$ trở thành hàng thứ $i$ của $\mathbf J$. Liệu một lượt chạy duy nhất có khôi phục được toàn bộ ma trận không?

<!--en:5da44a95-->
Nó làm được, nhưng khoản tiết kiệm ấy chỉ là ảo giác. Mọi phép toán tiếp tuyến giờ đây tác động lên các mảng độ dài $n$, nên một lượt chạy đó thực hiện khối lượng phép tính số học gấp xấp xỉ $n$ lần một lượt chạy vô hướng. Đếm số lượt chạy và đếm số phép tính số học không phải là một, và chúng ta sẽ đo trực tiếp số phép tính số học trong :numref:`subsec_mdl-cost-asymmetry`. Với hàm mất mát vô hướng có $10^8$ đầu vào, chế độ xuôi đòi hỏi hoặc $10^8$ lượt chạy vô hướng, hoặc một lượt chạy mang theo các tiếp tuyến độ dài $10^8$. Dù theo cách nào, tổng khối lượng tính toán vẫn tăng tỷ lệ với $n$ lần chạy chương trình.

<!--en:bc687f26-->
## Chế độ ngược và băng ghi

<!--en:85c480ff-->
### Hai thứ tự nhân của cùng một tích

<!--en:3c0d36da-->
Để loại bỏ thừa số $n$, chúng ta phải nhân chuỗi đạo hàm theo chiều ngược lại. Trong :numref:`sec_mdl-matrix-calculus`, ta đã biết ma trận Jacobi của chương trình gồm $K$ bước $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$ bằng tích các ma trận Jacobi của từng bước,

<!--en:eaba6426-->
và cách đặt ngoặc trên tích này quyết định chi phí của nó: với ba tầng có độ rộng $1000$ nhân với một vector hàng ở bên trái, kết hợp từ trái sang tốn $3\times10^6$ phép nhân, trong khi kết hợp từ phải sang tốn tới $2\times10^9$ phép nhân (:numref:`fig_mdl-cal-jacobian-chain-order`). Một bộ máy vi phân tự động không bao giờ dựng tường minh các ma trận Jacobi này. Thay vào đó, nó lan truyền một vector hạt giống đi qua lần lượt từng bước. Chế độ xuôi nhân vector cột chỉ hướng $\mathbf v$ từ bên phải vào; chế độ ngược nhân vector hàng $\mathbf u^\top$ từ bên trái vào:

<!--en:3e2a583c-->
Vì vector hạt giống có mặt ngay từ đầu, mọi bước đều là tích ma trận–vector chứ không bao giờ là tích ma trận–ma trận. Ở phía trái, hướng đầu vào đi xuôi về trước để sinh ra tích JVP là $\mathbf J\mathbf v$. Ở phía phải, hướng đầu ra đi ngược về sau để sinh ra *tích vector–ma trận Jacobi* (VJP) là $\mathbf u^\top\mathbf J$, một tổ hợp tuyến tính các hàng của $\mathbf J$ với trọng số $\mathbf u$. Đặt $\mathbf u=\mathbf e_i$ sẽ trích ra hàng thứ $i$ của $\mathbf J$.

<!--en:5f2e9d3f-->
Từ tính đối xứng này xuất hiện quy tắc chi phí cơ bản của vi phân tự động. Chế độ xuôi cần một lượt quét cho mỗi hướng đầu vào, còn chế độ ngược cần một lượt quét cho mỗi hướng đầu ra, và mỗi lượt quét chỉ tốn một bội số hằng nhỏ so với một lần tính giá trị chương trình. Đối với các chương trình xây dựng từ $+,-,\times,\div$, Baur và Strassen đã chứng minh rằng việc tính đồng thời mọi đạo hàm riêng tốn tối đa một bội số cố định của số phép toán trong chính chương trình đó, nằm trong khoảng từ ba đến năm tùy theo những phép toán nào được đếm :cite:`Baur.Strassen.1983`. Hàm mất mát vô hướng có ma trận Jacobi kích thước $1\times n$, chỉ gồm một hàng duy nhất, nên một lượt quét ngược với hạt giống bằng $1$ trả về toàn bộ gradient ngay lập tức. :numref:`fig_mdl-cal-jacobian-shapes` minh họa quy tắc này qua kích thước ma trận.

<!--en:2081d8d7-->
![Kích thước ma trận Jacobi quyết định chế độ nào rẻ hơn. Hàm mất mát vô hướng có ma trận Jacobi cỡ $1\times n$: một hàng, một phép VJP, một lượt lan truyền ngược. Ánh xạ có một đầu vào có ma trận Jacobi cỡ $m\times 1$: một cột, một phép JVP, một lượt lan truyền xuôi. Toàn bộ ma trận Jacobi cỡ $m\times n$ tốn $\min(m,n)$ lượt chạy nếu dùng chế độ rẻ hơn.](../img/mdl-cal-jacobian-shapes.svg)

<!--en:256bd843-->
Hai chế độ tính đúng cùng một tích ma trận nhưng từ hai đầu đối diện. Đầu nào thắng hoàn toàn phụ thuộc vào kích thước của $\mathbf J$: chế độ rẻ hơn là chế độ có số lượng hạt giống khớp với cạnh ngắn hơn. Hàm mất mát của mạng nơ-ron, với một đầu ra vô hướng duy nhất và hàng triệu hay hàng tỷ tham số, sở hữu ma trận Jacobi lệch chiều bậc nhất mà ta có thể hình dung.

<!--en:4d903979-->
### Băng ghi

<!--en:f2777096-->
Chế độ xuôi và chế độ ngược lan truyền hai đại lượng khác nhau về bản chất. Trong chương trình biến đầu vào $x$ thành đầu ra $y$, tiếp tuyến $\dot v$ của biến trung gian $v$ đo tốc độ thay đổi của $v$ khi đầu vào dịch chuyển theo hướng $\dot x$. Ngược lại, *biến liên hợp* $\bar v$ được giới thiệu ở :numref:`sec_mdl-chain-rule-graphs` là đạo hàm toàn phần của đầu ra cuối $y$ theo $v$, lấy tổng trên mọi đường đi từ $v$ tới $y$. Tiếp tuyến chỉ phụ thuộc vào các bước *trước* $v$, trong khi biến liên hợp phụ thuộc vào các bước *sau* $v$. Chẳng hạn trong $y=v^2$ với $v=3x$, ta có $\dot v=3\dot x$ truyền từ dưới lên và $\bar v=2v$ truyền từ trên xuống.

<!--en:96343d67-->
Sự bất đối xứng này quy định cách thực thi của từng chế độ (:numref:`fig_mdl-cal-fwd-vs-rev`). Vì tiếp tuyến di chuyển cùng chiều với giá trị hàm, chế độ xuôi hoàn tất ngay trong một lượt chạy song hành với chính chương trình; lớp `Dual` không bao giờ cần ghi nhớ các giá trị trung gian trước đó. Ngược lại, biến liên hợp đi ngược dòng thực thi: muốn tính biến liên hợp của một nút phải có biến liên hợp của mọi nút tiêu thụ nó, mà những giá trị ấy chỉ tồn tại sau khi chương trình đã chạy tới đầu ra. Do đó, chế độ ngược chạy theo hai pha. Trước hết nó chạy xuôi chương trình đồng thời ghi lại từng phép toán sơ cấp; sau đó nó phát lại bản ghi ấy theo chiều ngược lại. Bản ghi đó được gọi là *băng ghi* (tape), hay danh sách Wengert, đặt theo danh sách các phép toán sơ cấp mà :citet:`Wengert.1964` đưa ra cho chế độ xuôi; đảo ngược danh sách này sẽ cho chế độ ngược do :citet:`Linnainmaa.1970` giới thiệu.

<!--en:a626b35d-->
![Chế độ xuôi và chế độ ngược trên chuỗi $x\to a\to b\to\ell$. Cả hai đều tính giá trị chuỗi từ trái sang phải (màu xám). Chế độ xuôi (trên) mang các tiếp tuyến $\dot v$ đi cùng giá trị, mỗi lượt quét một hướng đầu vào. Chế độ ngược (dưới) chạy chuỗi trước rồi mang các biến liên hợp $\bar v$, tức đạo hàm toàn phần của $\ell$ theo $v$, đi ngược từ hạt giống $\bar\ell=1$, mỗi lượt quét một hướng đầu ra; với mất mát vô hướng thì một lượt quét đã là toàn bộ gradient.](../img/mdl-cal-fwd-vs-rev.svg)

<!--en:6767a7ab-->
Ta có thể xây dựng một bộ máy chế độ ngược hoạt động hoàn chỉnh chỉ trong khoảng bốn mươi dòng mã Python. Mỗi nút trên băng ghi lưu giá trị xuôi, các nút cha và một bao đóng ngược nhỏ. Khi nhận biến liên hợp $g$ của chính nút đó, bao đóng cộng phần đóng góp của nút vào biến liên hợp của từng nút cha: với $c=a+b$, nó cộng $g$ vào cả hai nút cha, còn với $c=ab$, nó cộng $b\,g$ vào $\bar a$ và cộng $a\,g$ vào $\bar b$. Hàm `backprop` sắp xếp tô-pô đồ thị sao cho mọi nút đều đứng sau các nút cha của nó, khởi tạo biến liên hợp đầu ra bằng $1$ rồi gọi các bao đóng theo thứ tự ngược lại. Giống như `Dual`, lớp này duy trì bộ đếm `ops` xuyên suốt cả bước xuôi lẫn bước ngược.

<!--en:02af19cd-->
Mặc dù `Var` chỉ lập trình hai phép toán `+` và `*`, chừng đó đã đủ cho ví dụ xuyên suốt thứ ba của chúng ta là $y=(uv+u)^2$. Trước khi chạy mã, hãy lần theo toàn bộ lượt quét ngược bằng tay tại $u=2$, $v=-3$. Lượt lan truyền xuôi ghi lại ba phép toán sơ cấp: $t=uv=-6$, tiếp theo $r=t+u=-4$ và cuối cùng $y=r\cdot r=16$. Lượt quét ngược duyệt các nút theo một thứ tự tô-pô ngược chẳng hạn $y,r,t,u,v$, đảm bảo mỗi nút chỉ được xử lý sau tất cả các nút phụ thuộc vào nó (hàm `backprop` tình cờ duyệt $v$ trước $u$, hoàn toàn hợp lệ như nhau). Mỗi biến liên hợp là tổng các đóng góp đi tới dọc theo những cạnh đi ra khỏi nút đó, trong đó mỗi đóng góp lấy biến liên hợp của nút tiêu thụ nhân với đạo hàm cục bộ:

<!--en:c7df6e3e-->
| nút | các cạnh đi ra và đóng góp tương ứng | biến liên hợp |

<!--en:c12abaa9-->
| $y$ | không có: nút hạt giống | $\bar y=1$ |

<!--en:bc60dad5-->
| $r$ | cả hai đối số của $y=r\cdot r$: $\bar y\,r+\bar y\,r$ | $\bar r=-8$ |

<!--en:5029bc4a-->
| $u$ | $r=t+u$ và $t=uv$: $\bar r\cdot1+\bar t\cdot v$ | $\bar u=-8+24=16$ |

<!--en:965a9a41-->
Lấy đạo hàm trực tiếp của $y=(uv+u)^2$ xác nhận cả hai đáp số: $\partial y/\partial u=2(uv+u)(v+1)=2(-4)(-2)=16$ và $\partial y/\partial v=2(uv+u)\,u=2(-4)(2)=-16$. Hãy chú ý phép cộng dồn đóng vai trò sống còn tại hai vị trí trên đồ thị: $r$ đi vào cả hai đối số của tích cuối cùng, còn $u$ đi vào cả $t$ lẫn $r$ (:numref:`fig_mdl-cal-tape-dag`). Nếu ghi đè thay vì cộng dồn sẽ để lại $\bar r=-4$, và ngay cả khi sửa đúng $\bar r$ thì $\bar u$ cũng sẽ chỉ nhận $-8$ hoặc $24$ tùy xem bao đóng nào chạy sau cùng. Vì biến liên hợp lấy tổng trên mọi cạnh đi ra (tổng theo đường đi của quy tắc dây chuyền), mọi bao đóng ngược bắt buộc phải cộng dồn bằng `+=`.

<!--en:e64de405-->
![Băng ghi của $y=(uv+u)^2$ tại $u=2$, $v=-3$. Mỗi ô hiển thị giá trị xuôi của nút; nhãn màu cam hiển thị biến liên hợp, tức đạo hàm của $y$ theo nút đó. Đồ thị có hình thoi chứ không phải chuỗi thẳng: $u$ đi vào cả $t=uv$ lẫn $r=t+u$, còn $r$ đi vào cả hai đối số của $y=r\cdot r$, nên biến liên hợp của $r$ và $u$ đều là tổng của hai đóng góp.](../img/mdl-cal-tape-dag.svg)

<!--en:ab1c3beb-->
Ghi lại cùng biểu thức đó bằng `Var` và chạy một lượt quét ngược duy nhất cho ta:

<!--en:20528c20-->
Kết quả khớp hoàn toàn với $\bar u$ và $\bar v$ trong phép tính tay của chúng ta. Một framework học sâu thực tế chạy đúng thuật toán ấy ở quy mô tensor và cho ra cùng hai đạo hàm:

<!--en:78224e75-->
Một framework thực tế khác với bộ máy `Var` minh họa của chúng ta ở ba phương diện thực hành, nhưng không phương diện nào làm thay đổi thuật toán cốt lõi bên dưới. Thứ nhất, mỗi nút lưu nguyên cả tensor thay vì số vô hướng, nên mỗi bao đóng ngược lập trình phép nhân VJP của trọn một phép toán tensor, chẳng hạn $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ và $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$ (:numref:`subsec_mdl-layer-vjp`) cho phép nhân ma trận. Thứ hai, thư viện phép toán nguyên thủy của nó đồ sộ hơn nhiều, mỗi phép toán đều đi kèm một quy tắc VJP tinh chỉnh thủ công. Thứ ba, các framework dựng đồ thị tính toán theo một trong hai cách. *Băng ghi tức thời* (eager tape) ghi động các phép toán ngay khi chương trình thực thi, hệt như cách `Var` làm. Ngược lại, *bộ truy vết* (tracer) chạy chương trình một lần trên các đầu vào giữ chỗ trừu tượng để thu lại dãy phép toán, dựng quy tắc chế độ xuôi tuyến tính hóa cho từng bước, rồi chuyển vị và đảo ngược dãy đó. Cả hai con đường đều tạo ra cùng một lượt quét ngược như nhau. Khi áp dụng cho mạng nơ-ron, lượt quét chế độ ngược này chính là thuật toán mà học sâu gọi là *lan truyền ngược* :cite:`Rumelhart.Hinton.Williams.ea.1988`.

<!--en:7e8a283f-->
PyTorch ghi tức thời: mỗi phép toán trên tensor có `requires_grad=True` nối thêm một nút vào đồ thị, và `backward()` phát lại các nút đó theo chiều ngược.

<!--en:a7dafd20-->
MXNet ghi tức thời bên trong ngữ cảnh `autograd.record()`, và `backward()` phát lại đồ thị đã ghi theo chiều ngược.

<!--en:f1393209-->
TensorFlow ghi tức thời bên trong ngữ cảnh `GradientTape`, và `tape.gradient` phát lại băng ghi theo chiều ngược.

<!--en:96ec8a30-->
JAX là bộ truy vết: `jax.grad` truy vết hàm số và trả về một hàm Python mới thực thi lượt quét ngược đã chuyển vị.

<!--en:3e2fc1b5-->
Các framework cũng kế thừa giả thiết của mệnh đề số kép: mỗi phép toán nguyên thủy phải khả vi tại đối số mà nó nhận vào. Thao tác che mặt nạ là nơi giả thiết này dễ bị vi phạm nhất trong thực tế. Giả sử ta tính tổng $\log x_i$ trên các phần tử thực của một vector có đệm và dùng `where` để gán các vị trí đệm về không. Hàm `where` chọn giữa hai nhánh sau khi cả hai đều đã được tính giá trị, nên $\log$ vẫn chạy trên phần đệm, ở đây là $x_2=0$. Lượt lan truyền xuôi không hề hấn gì: giá trị $-\infty$ bị loại bỏ và mất mát bằng $\log 2\approx0.6931$. Tuy nhiên ở lượt quét ngược, `where` truyền biến liên hợp $0$ vào nhánh bị loại, và quy tắc VJP của $\log$ nhân nó với đạo hàm cục bộ $1/0=\infty$. Trong số học dấu phẩy động, $0\cdot\infty$ không bằng $0$ mà ra NaN.

<!--en:8de4e867-->
Dòng đầu tiên báo gradient là $(0.5, \textrm{NaN})$, mặc dù hàm mất mát hoàn toàn không phụ thuộc vào phần tử đệm và đạo hàm thực tại đó bằng $0$. Một giá trị NaN đơn lẻ không dừng lại ở vết xước cục bộ: mọi tham số ngược dòng phía trước $x_2$ đều nhận nó. Dòng thứ hai trình bày cách khắc phục tiêu chuẩn, gọi là *lệnh điều kiện kép* (double where). Một lệnh `where` bên trong thay các phần tử bị che bằng một giá trị vô hại, ở đây là $1$, trước khi hàm nguyên thủy nhìn thấy chúng, nhờ đó không bao giờ xuất hiện đạo hàm cục bộ vô hạn và gradient thu được đúng bằng $(0.5, 0)$. Kẹp đối số tách khỏi biên của miền xác định cũng phục vụ cùng mục đích. Đúng cái bẫy ấy đang rình sẵn với $\sqrt{x}$ tại $0$, và kéo theo là chuẩn tính bởi $\sqrt{\sum_i x_i^2}$ tại $\mathbf x=\mathbf 0$.

<!--en:ed05ecae-->
### Gradient theo tham số

<!--en:97c95277-->
Từ đầu mục đến giờ, tích ma trận Jacobi :eqref:`eq_mdl-ad-jacobian-product` mới theo dõi đạo hàm theo đầu vào của mạng, trong khi việc huấn luyện lại cần đạo hàm theo các trọng số. May mắn thay, gradient theo trọng số rơi ra từ chính lượt quét ngược đó thông qua quy tắc VJP của tầng (:numref:`subsec_mdl-layer-vjp`). Với tầng tuyến tính $\mathbf h_k=\mathbf W_k\mathbf h_{k-1}$ có ma trận trọng số $\mathbf W_k$ kích thước $d_k\times d_{k-1}$, quy tắc đó có dạng

<!--en:c4e74c98-->
tức tích ngoài giữa biến liên hợp truyền từ tầng trên xuống và kích hoạt được lưu từ tầng dưới lên. Về mặt trực giác, mức độ quan trọng của một trọng số tỷ lệ thuận với cả cường độ đầu ra của nó tác động lên mất mát lẫn độ lớn của kích hoạt đầu vào đi vào nó. Điều quan trọng cho phân tích chi phí của chúng ta là quy tắc này tốn bao nhiêu phép tính số học.

<!--en:a6a36849-->
Lập tích ngoài $\bar{\mathbf h}_k\,\mathbf h_{k-1}^\top$ tốn $d_kd_{k-1}$ phép nhân, đúng bằng số phép nhân của tích ma trận–vector chiều xuôi $\mathbf W_k\mathbf h_{k-1}$. Truyền biến liên hợp xuống tầng liền trước, $\bar{\mathbf h}_{k-1}^\top=\bar{\mathbf h}_k^\top\mathbf W_k$, tốn thêm $d_kd_{k-1}$ phép nhân nữa. Tính theo số phép nhân, lượt quét ngược vì thế tốn xấp xỉ gấp đôi một lượt lan truyền xuôi, nên một lượt lan truyền xuôi cộng một lượt quét ngược tốn khoảng ba lượt lan truyền xuôi, khớp với con số 30 ms ở đầu mục. Ngược lại, chế độ xuôi sẽ buộc phải xem từng trọng số riêng lẻ là một hướng đầu vào độc lập, đòi hỏi tới $d_kd_{k-1}$ lượt chạy chỉ cho riêng một tầng. Đó là lý do không framework nào huấn luyện mạng nơ-ron bằng chế độ xuôi.

<!--en:5f7e7738-->
### Chi phí của hai chế độ

<!--en:8998dd7d-->
Vì đã tự tay xây dựng cả hai bộ máy, chúng ta có thể đo trực tiếp số phép toán của chúng thay vì chỉ dựa vào lập luận tiệm cận. Hãy xét $f(\mathbf x)=(\sum_j x_j^2)^2$ trên $n=200$ đầu vào $x_j=0.01\,j$ với $j=1,\ldots,200$. Ta chọn một đa thức chỉ gồm $+$ và $\times$ để `Var` ghi lại được ngay mà không cần bổ sung bao đóng cho `exp` và `log` (vốn chỉ lặp lại tương tự các phương thức của `Dual`). Gradient của hàm là $\nabla f=4\bigl(\sum_jx_j^2\bigr)\mathbf x$, và một lần tính giá trị thông thường thực hiện $2n+1=401$ phép toán nguyên thủy: $n$ phép bình phương, $n$ phép cộng và một phép bình phương cuối cùng. Rõ ràng chế độ xuôi sẽ cần $200$ lượt chạy, mỗi lượt $401$ phép toán. Trước khi đọc kết quả bên dưới, hãy tạm dừng và đoán xem chế độ ngược sẽ cần bao nhiêu phép toán.

<!--en:7964c23b-->
Chế độ xuôi đã thực hiện $80{,}200=n(2n+1)$ phép toán, trong khi chế độ ngược chỉ thực hiện $802=2(2n+1)$ phép toán: $401$ phép ghi trong lượt lan truyền xuôi và $401$ bao đóng ngược trong lượt quét ngược. Tỷ số là $100=n/2$, và hai gradient trùng khít tới từng chữ số in ra. Trên hai bộ máy này, số lượt chạy chênh nhau theo thừa số $n$ và số phép toán chênh nhau theo thừa số $n/2$; tại $n=10^8$, kết quả đó tái hiện đúng hệ số ở đầu mục sai khác một hằng số nhỏ.

<!--en:8e277217-->
Thoạt nhìn, hệ số gấp đôi đo được có vẻ mâu thuẫn với hệ số gấp ba ta nêu trước đó. Thực chất không có mâu thuẫn nào: `Var.ops` đếm mỗi bao đóng ngược là một phép toán đơn lẻ, dù bao đóng của phép nhân tự nó thực hiện hai phép nhân bên trong. Nếu đếm trực tiếp các phép nhân vô hướng thì lượt quét ngược thực hiện $402$ phép nhân so với $201$ phép nhân ở lượt lan truyền xuôi, nên tính cả giá trị hàm lẫn gradient tốn gấp ba lần tính riêng giá trị hàm, giống hệt như ở tầng tuyến tính. Nếu tính luôn cả các phép cộng tích lũy biến liên hợp thì lượt quét ngược lên tới $1204$ phép toán và hệ số tổng cộng là bốn, vẫn nằm gọn trong cận Baur–Strassen.

<!--en:2a0a7821-->
Chế độ ngược đánh đổi bộ nhớ để lấy tốc độ này. Băng ghi phải giữ sống toàn bộ $401$ giá trị trung gian đã ghi cho tới khi lượt quét ngược tiêu thụ chúng, trong khi chế độ xuôi, giống chương trình gốc, chỉ giữ các giá trị hiện hành cùng tiếp tuyến tương ứng.

<!--en:bddf54f6-->
### Đánh dấu trạng thái gradient

<!--en:d69166c9-->
Một phép tính gồm $T$ bước ghi lại trên băng phải giữ $T$ giá trị trung gian tồn tại trong bộ nhớ cho tới khi lượt quét ngược chạm tới chúng. Trong mạng nơ-ron sâu, các giá trị ấy chính là kích hoạt của mọi tầng ứng với mọi mẫu trong batch, và chính bộ nhớ lưu kích hoạt chứ không phải tốc độ tính toán số học thường là yếu tố giới hạn kích thước batch hoặc chiều sâu mạng.

<!--en:0ef3f644-->
Cách khắc phục đơn giản nhất chia băng ghi thành các phân đoạn dài $s$ bước. Trong lượt lan truyền xuôi, ta chỉ lưu mỗi giá trị ở bước bội số của $s$, tức $T/s$ *điểm đánh dấu* (checkpoint), và hủy bỏ mọi giá trị nằm giữa chúng. Khi lượt quét ngược lùi tới một phân đoạn, nó tính lại $s$ bước của phân đoạn ấy từ điểm đánh dấu đã lưu vào một băng ghi tạm, quét ngược băng ghi ngắn đó rồi giải phóng ngay lập tức. Tại bất kỳ thời điểm nào, bộ nhớ chỉ giữ $T/s$ điểm đánh dấu cộng thêm một phân đoạn đang hoạt động có độ dài $s$. Chọn $s$ cân bằng hai số hạng này sẽ cực tiểu hóa đỉnh bộ nhớ:

<!--en:00293899-->
Giá trị cực tiểu suy ra bằng cách giải $M'(s)=1-T/s^2=0$ hoặc trực tiếp từ bất đẳng thức trung bình cộng – trung bình nhân $T/s+s\ge2\sqrt T$. Đỉnh bộ nhớ giờ đây chỉ tăng theo căn bậc hai của độ dài phép tính thay vì tăng tuyến tính. Vì mỗi bước chỉ phải tính lại một lần, chi phí tính toán tăng thêm chỉ đúng bằng một lượt lan truyền xuôi phụ trợ. Với $T=400$, các độ dài phân đoạn $s=1,5,10,20,100,400$ lần lượt cho đỉnh bộ nhớ $M=401,85,50,40,104,401$, đạt cực tiểu tại $s=20=\sqrt{400}$. Ở $T=10^4$, các phân đoạn độ dài $s=100$ chỉ cần lưu $200$ giá trị thay vì $10{,}000$ :cite:`Chen.Xu.Zhang.ea.2016`. :numref:`fig_mdl-cal-checkpointing` minh họa lịch lưu trữ này.

<!--en:52736240-->
![Đánh dấu trạng thái gradient trên băng ghi $T$ bước. Chế độ ngược thuần túy (trên) giữ toàn bộ $T$ giá trị cho đến khi lượt quét ngược dùng tới chúng. Đánh dấu trạng thái (dưới) chỉ giữ mỗi giá trị cách quãng $s$ bước; khi lượt quét ngược lùi tới một phân đoạn, phân đoạn đó được tính lại từ điểm đánh dấu rồi mới quét ngược. Bộ nhớ cần dùng là $T/s+s$, đạt $2\sqrt T$ tại $s=\sqrt T$, đổi lại thêm một lượt lan truyền xuôi.](../img/mdl-cal-checkpointing.svg)

<!--en:e8451f9d-->
Điểm quan trọng là kỹ thuật đánh dấu trạng thái chỉ làm thay đổi thời gian và bộ nhớ mà không hề làm thay đổi gradient, miễn là bước tính lại mang tính tất định: khi đó các giá trị trung gian tính lại giống hệt ban đầu, nên đạo hàm thu được khớp từng bit với chế độ ngược thuần túy. Các framework học sâu cung cấp sự đánh đổi này ở cấp độ khối mạng, chỉ lưu đầu vào của khối được đánh dấu rồi chạy lại khối đó trong quá trình lan truyền ngược. Tại đây điều kiện tất định đòi hỏi sự cẩn trọng. Một khối chạy lại sẽ rút mặt nạ dropout mới trừ khi trạng thái bộ sinh số ngẫu nhiên được khôi phục, chuẩn hóa theo batch sẽ cập nhật thống kê trượt thêm lần thứ hai và các nhân GPU không tất định chưa chắc tái tạo đúng từng bit của lần chạy đầu. Áp dụng đệ quy cùng ý tưởng đó bên trong từng phân đoạn sẽ kéo bộ nhớ xuống tận $O(\log T)$ với chi phí tính lại $O(T\log T)$.

<!--en:86307fa2-->
## Ghép hợp các tích ma trận Jacobi

<!--en:c3a4f568-->
Vi phân tự động cung cấp cả hai toán tử tuyến tính mà hai bộ máy minh họa của chúng ta vừa xây dựng: phép nhân JVP chế độ xuôi $\mathbf J\mathbf v$ và phép nhân VJP chế độ ngược $\mathbf u^\top\mathbf J$. Một khi cả hai đều sẵn có dưới dạng các phép toán nguyên thủy ghép hợp được, ta có thể tính độ cong theo hướng, lấy đạo hàm xuyên qua các bộ giải số hoặc lắp ghép toàn bộ ma trận Jacobi khi cần.

<!--en:2b19da33-->
Mô-đun autograd của MXNet chỉ cung cấp phép nhân VJP chế độ ngược, nên đoạn mã MXNet bên dưới xử lý vòng qua việc thiếu phép nhân JVP.

<!--en:4ecc4658-->
### Tích ma trận Jacobi–vector và tích vector–ma trận Jacobi

<!--en:df07a826-->
Trong :numref:`subsec_autograd_fwd_rev`, chúng ta đã làm quen với API của các framework cho cả hai phép nhân này. Hãy tính chúng trên ánh xạ phẳng tại $(0.5,0.5)$ với $\mathbf v=\mathbf u=(1,2)$. Dựa vào ma trận Jacobi đã tính trước đó bằng `Dual`, ta kỳ vọng $\mathbf J\mathbf v=(1+2\cdot0.8776,\ 0.5+2)=(2.7552,\ 2.5)$ và $\mathbf u^\top\mathbf J=(1+2\cdot0.5,\ 0.8776+2)=(2,\ 2.8776)$, và các lời gọi trên framework khớp trực tiếp với những giá trị này.

<!--en:8ee9d5d7-->
Mô-đun autograd của MXNet chỉ hỗ trợ chế độ ngược. Thẻ này dựng $\mathbf J$ từ hai phép nhân VJP, mỗi hàng một phép, rồi nhân nó với $\mathbf v$; trên ánh xạ kích thước $2\times2$, chi phí này không vượt quá hai phép nhân JVP.

<!--en:a3e400f4-->
Cả JVP lẫn VJP đều chỉ tốn một lượt quét và chỉ lan truyền một vector thông tin đạo hàm, dù VJP còn phải giữ các giá trị trung gian xuôi trên băng ghi của nó. Lắp ghép một ma trận Jacobi dày đặc kích thước $m\times n$ tốn $\min(m,n)$ lượt quét ở chế độ rẻ hơn cộng với bộ nhớ lưu $mn$ con số. Dựng tường minh toàn bộ ma trận là lựa chọn hợp lý khi $n$ nhỏ, như trong ví dụ kích thước $2\times2$ này, hoặc khi thuật toán cần định thức của nó, chẳng hạn trong các dòng chuẩn hóa biến đổi mật độ xác suất theo hệ số $|\det\mathbf J|$.

<!--en:ef532a0e-->
### Tích ma trận Hesse–vector

<!--en:a7fa6dbb-->
Với một mô hình có $n=10^6$ tham số, ma trận Hesse có $10^{12}$ phần tử, chiếm tới 4 TB ở định dạng float32. Thế nhưng các phương pháp tối ưu hóa bậc hai hiếm khi cần tới bản thân ma trận ấy. Phương pháp Newton chỉ dùng ma trận Hesse để giải hệ $\mathbf H\mathbf d=-\nabla\ell$ tìm bước cập nhật $\mathbf d$, còn Newton–CG (hay Newton cắt cụt) giải hệ tuyến tính đó bằng gradient liên hợp, một bộ giải lặp chỉ truy cập $\mathbf H$ thông qua các tích ma trận–vector $\mathbf H\mathbf v$ :cite:`Nocedal.Wright.2006,Martens.2010`. Liệu ta có thể tính $\mathbf H\mathbf v$ mà không bao giờ phải lập $\mathbf H$ không?

<!--en:63508c37-->
Câu trả lời là có, bằng cách ghép hợp chế độ ngược với chế độ xuôi. Vì ma trận Hesse là ma trận Jacobi của ánh xạ gradient $\nabla\ell$, tích $\mathbf H\mathbf v$ đơn giản là một phép nhân JVP của gradient, đo tốc độ biến thiên của gradient dọc theo hướng $\mathbf v$:

<!--en:f447f6eb-->
Một lượt quét ngược tính ra $\nabla\ell$, rồi một lượt chạy chế độ xuôi đi xuyên qua phép tính gradient đó, gieo hạt giống bằng tiếp tuyến $\mathbf v$, sẽ lấy đạo hàm của nó theo hướng $\mathbf v$. Phép ghép hợp này được gọi là *xuôi trên ngược* (forward over reverse) :cite:`Pearlmutter.1994`. Bất kể số chiều $n$ lớn bao nhiêu, chi phí của nó chỉ bằng một bội số hằng nhỏ so với việc tính một gradient đơn lẻ.

<!--en:0e4d455a-->
Hàm log-sum-exp đem lại cho ta một bài kiểm tra gọn gàng có sẵn đáp số dạng đóng. Gradient của nó là vector softmax $\mathbf p$, nên ma trận Hesse của nó chính là ma trận Jacobi của softmax (:numref:`sec_mdl-matrix-calculus`, tương đương với ma trận hiệp phương sai của vector one-hot $\mathbf e_J$ khi $J$ rút từ phân phối $\mathbf p$). Do đó,

<!--en:874d19b5-->
trong đó $\odot$ ký hiệu phép nhân theo từng phần tử. Tính vế phải chỉ cần $3n$ phép nhân và không bao giờ dựng ma trận kích thước $n\times n$. Tại $\mathbf x=(1,-0.5,2)$ và $\mathbf v=(1,0.5,-1)$, ta có $\mathbf p=(0.2537,0.0566,0.6897)$ và $\mathbf p^\top\mathbf v=-0.4077$, suy ra

<!--en:90ad5fe4-->
Hãy lưu ý rằng đây là phép kiểm tra thực chất, khác hẳn việc thử trên dạng toàn phương $\tfrac12\mathbf x^\top\mathbf A\mathbf x$. Đối với dạng toàn phương, gradient tại $\mathbf v$ tình cờ trùng khít với $\mathbf H\mathbf v$, nên một bản lập trình còn lỗi vẫn có thể vượt qua bài kiểm tra; đối với hàm log-sum-exp, $\mathbf H$ thay đổi theo $\mathbf x$, và gradient tại $\mathbf v$ là $\operatorname{softmax}(\mathbf v)=(0.574,0.348,0.078)$, khác xa giá trị $\mathbf H\mathbf v$.

<!--en:b9dd75ad-->
Khi cả hai chế độ đều sẵn có, phép ghép xuôi trên ngược chỉ gói gọn trong một dòng mã.

<!--en:0b19e3fd-->
MXNet không có chế độ xuôi, và vi phân tự động bậc hai của nó không bao phủ hàm `exp`. Vì vậy thẻ này tính trực tiếp :eqref:`eq_mdl-hvp` bằng sai phân trung tâm của gradient chế độ ngược với bước $h=10^{-4}$ ở định dạng float64, khớp công thức giải tích tới khoảng tám chữ số.

<!--en:86cf1417-->
Các tích tính được khớp với :eqref:`eq_mdl-ad-lse-hessian` tới toàn bộ độ chính xác hiển thị mà không bao giờ lập ma trận Hesse kích thước $3\times3$. Trong bài tập :exref:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product`, bạn sẽ tự dựng trực tiếp tích này từ hai lớp `Dual` và `Var` rồi so sánh xuôi-trên-ngược với ngược-trên-ngược.

<!--en:7c3fde0d-->
### Vi phân hàm ẩn

<!--en:4c2a45a6-->
Không phải đại lượng nào ta quan tâm cũng đến từ một công thức tường minh. Nhiều đại lượng được xác định ngầm dưới dạng nghiệm của một phương trình và được tìm bằng bộ giải lặp: điểm bất động của hệ thức truy hồi, trạng thái cân bằng của hệ vật lý hoặc điểm cực tiểu của một bài toán tối ưu bên trong. Ghi lại hai mươi bước lặp Newton lên băng ghi rồi lan truyền ngược qua toàn bộ chúng tuy vẫn chạy được, nhưng cách đó phải lưu mọi điểm lặp trung gian và thực chất lấy đạo hàm theo quỹ đạo cụ thể mà bộ giải tình cờ đi qua. Liệu ta có thể suy ra đạo hàm chỉ từ riêng phương trình định nghĩa nghiệm hay không?

<!--en:0e8cd33d-->
Hãy bắt đầu với trường hợp đơn giản nhất có thể: một phương trình một ẩn $g(x,\theta)=x^2-\theta=0$, có nghiệm $x^\star=\sqrt\theta$. Thay vì lấy đạo hàm biểu thức dạng đóng, hãy lấy đạo hàm trực tiếp đồng nhất thức $x^\star(\theta)^2-\theta\equiv0$ theo biến $\theta$. Ta thu được $2x^\star\,dx^\star/d\theta-1=0$, và giải theo đạo hàm cho ra

<!--en:ebcdcd34-->
đúng là đạo hàm của $\sqrt\theta$ (bằng $0.25$ tại $\theta=4$). Điểm mấu chốt là ta chưa từng dùng công thức tường minh nào của $x^\star$, mà chỉ dùng phương trình $g(x,\theta)=0$ cùng giá trị của chính nghiệm đó.

<!--en:efbb7563-->
Kết quả tổng quát chính là *định lý hàm ẩn* :cite:`Rudin.1976`, được chúng ta phát biểu không chứng minh. Giả sử $\mathbf g(\mathbf x,\boldsymbol\theta)$ ánh xạ từ $\mathbb R^d\times\mathbb R^p$ vào $\mathbb R^d$, giả sử $\mathbf g$ khả vi liên tục trong lân cận một nghiệm $(\mathbf x^\star,\boldsymbol\theta)$ của $\mathbf g=\mathbf 0$, và giả sử ma trận Jacobi $\partial\mathbf g/\partial\mathbf x$ khả nghịch tại đó. Khi ấy, trong một lân cận của $\boldsymbol\theta$, nghiệm là một hàm khả vi $\mathbf x^\star(\boldsymbol\theta)$. Áp dụng quy tắc dây chuyền cho đồng nhất thức $\mathbf g(\mathbf x^\star(\boldsymbol\theta),\boldsymbol\theta)\equiv\mathbf 0$ cho ta $\frac{\partial\mathbf g}{\partial\mathbf x}\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta}
+\frac{\partial\mathbf g}{\partial\boldsymbol\theta}=\mathbf 0$, và do đó

<!--en:87c3eecb-->
Cả hai ma trận Jacobi ở vế phải đều chỉ tính tại nghiệm $(\mathbf x^\star,\boldsymbol\theta)$. Để tính toàn bộ ma trận đạo hàm, ta chỉ cần giải một hệ tuyến tính với $\partial\mathbf g/\partial\mathbf x$ cho mỗi tham số, bất kể bộ giải đã chạy bao nhiêu bước lặp. Tuyệt vời hơn nữa, ở dạng VJP, ta chỉ cần giải duy nhất một hệ tuyến tính cho tất cả các tham số gộp chung: $\mathbf u^\top\partial\mathbf x^\star/\partial\boldsymbol\theta
=-\mathbf a^\top\partial\mathbf g/\partial\boldsymbol\theta$, trong đó vector biến liên hợp $\mathbf a$ là nghiệm của hệ $(\partial\mathbf g/\partial\mathbf x)^\top\mathbf a=\mathbf u$.

<!--en:5d2f2aea-->
Cùng nguyên lý này vận hành nhiều kỹ thuật lớn trong học máy: phương pháp liên hợp để lấy đạo hàm qua bộ giải phương trình vi phân thường (:numref:`sec_mdl-adjoint-method`), các mô hình cân bằng sâu :cite:`Bai.Kolter.Koltun.2019` định nghĩa trọn một tầng như điểm bất động $\mathbf z^\star=\mathbf f(\mathbf z^\star,\boldsymbol\theta)$ và huấn luyện nó nhờ :eqref:`eq_mdl-implicit-grad`, cùng kỹ thuật tinh chỉnh siêu tham số dựa trên gradient xuyên qua một bài toán cực tiểu hóa bên trong.

<!--en:7e035981-->
Hãy kiểm tra :eqref:`eq_mdl-implicit-grad` trên hệ phi tuyến kích thước $2\times2$ gồm $g_1=x_1^2+\theta x_2-2=0$ và $g_2=x_1x_2+\theta-1=0$, được giải bằng hai mươi bước Newton, rồi đối chiếu gradient hàm ẩn với sai phân trung tâm tính trên đầu ra của bộ giải.

<!--en:c1d8902e-->
Hai vector khớp nhau tới toàn bộ độ chính xác của sai phân hữu hạn, trong khi không bước nào trong hai mươi bước lặp Newton xuất hiện trong công thức hàm ẩn. Vì đạo hàm chỉ phụ thuộc vào $\mathbf g$ và nghiệm $\mathbf x^\star$, bất kỳ bộ giải nào hội tụ về cùng nghiệm ấy đều cho ra cùng một gradient.

<!--en:1ec136f4-->
Giống như mọi định lý, định lý hàm ẩn có hai ranh giới áp dụng rõ ràng, và cả hai đều dễ quan sát trong thực hành. Thứ nhất, $\partial\mathbf g/\partial\mathbf x$ phải khả nghịch tại nghiệm. Trong ví dụ vô hướng $x^2=\theta$, tại $\theta=0$ ta có $\partial g/\partial x=2x^\star=0$, nên công thức gặp phép chia cho không, phản ánh tiếp tuyến thẳng đứng của $\sqrt\theta$ tại gốc tọa độ. Thứ hai, công thức giả định bộ giải đã thực sự hội tụ. Để thấy chuyện gì xảy ra khi bộ giải chưa hội tụ, hãy chạy phương pháp Newton trên $x^2=4$ xuất phát từ $x=1$ và dừng sớm sau $k=1,2,3$ bước, so sánh công thức hàm ẩn $1/(2\tilde x_k)$ tính tại điểm lặp chưa hội tụ $\tilde x_k$ với đạo hàm của chính bộ giải trải phẳng $k$ bước (ước lượng bằng sai phân trung tâm theo $\theta$).

<!--en:15e7b68c-->
Sau một, hai và ba bước, phương pháp Newton lần lượt đạt $2.5$, $2.05$ và $2.00061$. So với đạo hàm thực $0.25$, công thức hàm ẩn trả về $0.2000$, $0.2439$ và $0.2499$, trong khi đạo hàm trải phẳng cho $0.5000$, $0.2900$ và $0.2509$. Cả hai đều thiếu chính xác trước khi hội tụ: công thức hàm ẩn kế thừa sai số dư của bộ giải, còn đạo hàm trải phẳng, vốn lấy vi phân dọc theo quỹ đạo lặp bị cắt ngắn, thậm chí còn lệch xa hơn trong ví dụ này. Cách khắc phục rất trực diện: hãy để bộ giải hội tụ trước đã.

<!--en:88dbf7c8-->
Vẫn còn một vấn đề căn bản chưa khép lại. Vi phân tự động tính tích $\mathbf J_K\cdots\mathbf J_1$ chính xác tới sai số làm tròn dấu phẩy động, nhưng nó không thể thay đổi giá trị của bản thân tích đó. Đi qua nhiều tầng, một tích dài các ma trận Jacobi vẫn có thể co nhỏ hoặc bùng nổ theo cấp số nhân (:numref:`sec_mdl-matrix-calculus`), và một gradient chính xác bằng $10^{-20}$ thì cũng chẳng hữu ích cho việc huấn luyện hơn con số không là bao. Kiểm soát hiện tượng triệt tiêu và bùng nổ gradient đòi hỏi lựa chọn khởi tạo và kiến trúc cẩn trọng, chủ đề chúng ta sẽ bắt đầu khảo sát từ :numref:`sec_numerical_stability`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:9533ec94-->
Đạo hàm của một chương trình là tích các ma trận Jacobi của những bước sơ cấp cấu thành nó, và vi phân tự động tính tích đó tác động lên một vector hạt giống sao cho mỗi bước đều là tích ma trận–vector thay vì tích ma trận–ma trận. Chế độ xuôi chạy chương trình trên số kép để tính một tích ma trận Jacobi–vector (một hướng đầu vào) trong mỗi lượt chạy; chế độ ngược ghi lại một băng ghi trong lượt lan truyền xuôi rồi phát lại theo chiều ngược để tính một tích vector–ma trận Jacobi (một hướng đầu ra) trong mỗi lượt chạy. Kích thước của ma trận Jacobi quyết định chế độ nào rẻ hơn. Vì hàm mất mát vô hướng chỉ có một đầu ra duy nhất, một lượt quét ngược trả về toàn bộ gradient theo tham số với chi phí xấp xỉ ba lần tính giá trị hàm mất mát. Trên hàm $(\sum_j x_j^2)^2$ với $n=200$ đầu vào, chế độ ngược chỉ tốn $802$ phép toán so với $80{,}200$ phép toán của chế độ xuôi. Bộ nhớ băng ghi tăng tuyến tính theo độ dài phép tính $T$, và đánh dấu trạng thái gradient hạ đỉnh bộ nhớ xuống $2\sqrt T$ với chi phí thêm một lượt lan truyền xuôi. Cuối cùng, phép ghép chế độ xuôi trên chế độ ngược tính tích ma trận Hesse–vector chỉ với một bội số hằng nhỏ của một lần tính gradient, còn định lý hàm ẩn lấy đạo hàm đầu ra của bộ giải chỉ bằng một lần giải hệ tuyến tính duy nhất tại nghiệm đã hội tụ.

<!--en:2294243a-->
## Bài tập

<!--en:a52fb2b6-->
1. [code] **Bước số kép và bước số phức.** Xét ánh xạ $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ tại $\mathbf x_0=(0.5,0.5)$ cùng cột thứ hai $\mathbf J\mathbf e_2=(\cos0.5,\ 1)$ của ma trận Jacobi tương ứng. Sai phân trung tâm $(\mathbf f(\mathbf x_0+t\mathbf e_2)-\mathbf f(\mathbf x_0-t\mathbf e_2))/(2t)$ có sai số cỡ $t^2$ do cắt cụt cộng với sai số cỡ $u/t$ do làm tròn, trong đó $u\approx10^{-16}$ là đơn vị làm tròn của float64.
    1. Hãy dự đoán cỡ bước tốt nhất và sai số nhỏ nhất, rồi kiểm tra dự đoán đó với $t=10^{-1},10^{-2},\ldots,10^{-12}$ (bạn sẽ thu được sai số khoảng $2\times10^{-11}$ gần $t=10^{-5}$). Hãy so sánh với một lượt chạy `Dual` gieo hạt giống bằng $\mathbf e_2$. Vì sao không có cỡ bước nào đi vào phép tính số kép?
    1. Hãy lặp lại ý (a) cho cột thứ nhất $\mathbf J\mathbf e_1$ và giải thích vì sao sai phân trung tâm tại đó chính xác với mọi $t$, sai khác chỉ do làm tròn. (Gợi ý: $\mathbf f$ là đa thức bậc hai theo biến $x$.)
    1. Thay $\varepsilon$ bằng đơn vị ảo $i$ cho ta ước lượng bước phức $\operatorname{Im}\mathbf f(\mathbf x_0+it\mathbf e_2)/t$ :cite:`Squire.Trapp.1998`, hợp lệ cho những ánh xạ $\mathbf f$ thác triển giải tích được sang đối số phức như hàm đang xét. Hãy khai triển $\mathbf f(\mathbf x_0+it\mathbf e_2)$ tới bậc ba theo $t$ và chứng minh sai số của ước lượng này có bậc $O(t^2)$. Vì sao ước lượng này không gặp phép trừ hai số xấp xỉ bằng nhau?
    1. Hãy tính ước lượng bước phức bằng số học phức của NumPy với $t=10^{-1},10^{-2},\ldots,10^{-20}$ và so sánh sai số của nó với kết quả ở ý (a). Khác biệt nào giữa $\varepsilon^2=0$ và $i^2=-1$ gây ra sai số $O(t^2)$ của bước phức?

<!--en:170a9bf5-->
1. [code] **Gradient theo siêu tham số.** Hồi quy ridge với một hệ số phạt riêng $\lambda_j>0$ cho mỗi đặc trưng khớp nghiệm

   $$\mathbf w^\star(\boldsymbol\lambda)=\operatorname*{argmin}_{\mathbf w}\ \|\mathbf X\mathbf w-\mathbf y\|^2+\sum_{j=1}^d\lambda_jw_j^2$$

   trên tập huấn luyện $(\mathbf X,\mathbf y)$, và mất mát kiểm định trên tập $(\mathbf X_{\text{v}},\mathbf y_{\text{v}})$ là $V(\boldsymbol\lambda)=\|\mathbf X_{\text{v}}\mathbf w^\star(\boldsymbol\lambda)-\mathbf y_{\text{v}}\|^2$.
    1. Hãy chứng minh $\mathbf w^\star$ là nghiệm của phương trình $\mathbf g(\mathbf w,\boldsymbol\lambda)=(\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda))\,\mathbf w-\mathbf X^\top\mathbf y=\mathbf 0$, rồi dùng :eqref:`eq_mdl-implicit-grad` để suy ra $\partial\mathbf w^\star/\partial\boldsymbol\lambda$.
    1. Hãy chứng minh $\nabla_{\boldsymbol\lambda}V=-\mathbf a\odot\mathbf w^\star$, trong đó $\mathbf a$ là nghiệm của một hệ tuyến tính với ma trận $\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda)$, và chỉ rõ vế phải của hệ đó. Con đường xuôi đi qua $\partial\mathbf w^\star/\partial\boldsymbol\lambda$ cần giải bao nhiêu hệ tuyến tính cho $d$ hệ số phạt, và con đường liên hợp này cần bao nhiêu?
    1. Hãy lập trình hàm $V$ và gradient liên hợp trong NumPy trên dữ liệu ngẫu nhiên gồm $50$ mẫu huấn luyện, $50$ mẫu kiểm định và $d=10$ đặc trưng. Hãy kiểm tra gradient thu được bằng cách đối chiếu với sai phân trung tâm của $V$.

    *Phỏng theo Alan Edelman và Steven G. Johnson, [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf), MIT 18.S096, IAP 2023, Bài toán 1.*

<!--en:00f5d7af-->
1. [code] **Tích ma trận Hesse–vector.** ● Hàm $f(\mathbf x)=\bigl(\sum_j x_j^2\bigr)^2$ trong :numref:`subsec_mdl-cost-asymmetry`, tính tại đầu vào `xs0` với $n=200$, chỉ xây dựng từ phép cộng và phép nhân nên cả `Dual` lẫn `Var` đều tính được nó.
    1. Hãy suy ra $\nabla f$ cùng ma trận Hesse $\mathbf H$ của $f$, và viết $\mathbf H\mathbf v$ dưới dạng không bao giờ phải dựng $\mathbf H$.
    1. Hãy rút một hướng ngẫu nhiên $\mathbf v$, bọc từng đầu vào $x_j$ thành `Var(Dual(x_j, v_j))` rồi chạy `backprop`. Hãy chứng minh phần giá trị của các biến liên hợp thu được hợp thành $\nabla f$ còn phần hệ số $\varepsilon$ của chúng hợp thành $\mathbf H\mathbf v$, đồng thời đối chiếu cả hai với kết quả ở ý (a) cũng như tích ma trận Hesse–vector trong :numref:`subsec_mdl-hvp` áp dụng cho cùng hàm $f$. Những phép toán nào trong các bao đóng ngược chạy bằng số học số kép, và vì sao điều đó làm cho phép tính trở thành xuôi trên ngược theo nghĩa của :eqref:`eq_mdl-hvp`?
    1. Ngược lại, hãy lồng băng ghi vào chính nó. Hãy bọc từng đầu vào thành `Var(Var(x_j))` rồi chạy `backprop`; khi đó các biến liên hợp là những đối tượng `Var`. Hãy lập $\sum_j(\nabla f)_jv_j$ từ chúng rồi chạy `backprop` trên tổng đó để thu $\mathbf H\mathbf v$ theo kiểu ngược trên ngược. Hãy đếm số đối tượng `Var` mà mỗi phương pháp tạo ra, chẳng hạn bằng một bộ đếm đặt trong `Var.__init__`, và so sánh hai con số ấy với số đối tượng của một lần tính gradient thông thường. Phương pháp nào phải ghi lại cả lượt lan truyền ngược, và điều đó tiêu tốn bộ nhớ ra sao?
   :exlabel:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product`

<!--en:f3e2a5f3-->
1. [code] **Đánh dấu trạng thái trên băng ghi.** ● Xét dãy truy hồi $x_k=x_{k-1}-0.01\,x_{k-1}^2$ với $k=1,\ldots,T$, trong đó $T=400$ và $x_0=1$, rồi lấy đạo hàm của $x_T$ theo $x_0$. Lớp `Var` chưa có phép trừ, nên hãy ghi mỗi bước dưới dạng `x + (-0.01) * x * x`.
    1. Hãy ghi lại toàn bộ chuỗi trên băng ghi bằng `backprop` thuần túy và đếm số nút mà băng ghi lưu giữ ngay khi lượt quét ngược bắt đầu.
    1. Hàm `backprop` hiện khởi tạo biến liên hợp đầu ra bằng $1$. Hãy tổng quát hóa nó để nhận hạt giống bất kỳ. Hãy chứng minh rằng việc ghi lại một phân đoạn $x_i\mapsto x_j$ từ một nút lá mới đại diện cho $x_i$ rồi chạy `backprop` tổng quát hóa xuất phát từ $x_j$ với hạt giống $\partial x_T/\partial x_j$ sẽ trả về $\partial x_T/\partial x_i$ trong biến liên hợp của nút lá đó.
    1. Hãy lập trình lịch lưu trữ ở :numref:`fig_mdl-cal-checkpointing` với các phân đoạn dài $s$ bước: một lượt lan truyền xuôi trên số thực thông thường chỉ lưu $x_0,x_s,x_{2s},\ldots$, nối tiếp bởi một lượt lan truyền ngược ghi lại từng phân đoạn một, lùi từ đoạn cuối về đoạn đầu, rồi áp dụng ý (b). Hãy kiểm tra rằng kết quả thu được đúng bằng gradient ở ý (a).
    1. Với $s\in\{1,5,10,20,100,400\}$, hãy báo cáo số điểm đánh dấu đã lưu, kích thước băng ghi lớn nhất tính theo số bước và tổng số lần tính bước $x\mapsto x-0.01x^2$ kể cả lượt lan truyền xuôi đầu tiên. Hãy xác nhận công thức bộ nhớ $T/s+s$ của :eqref:`eq_mdl-ad-checkpoint-memory`, tức các giá trị $401,85,50,40,104,401$, cùng điểm cực tiểu $s=\sqrt T=20$. Hãy lặp lại khảo sát cho $T=100$ và $T=1600$ trên các ước số $s\le800$ của $T$ (một phân đoạn đơn lẻ dài $1600$ bước vượt quá giới hạn đệ quy mặc định của Python trong `backprop`). Giá trị $s$ tối ưu tăng theo $T$ theo quy luật nào, và lịch lưu trữ tốt nhất cần bao nhiêu lần tính bước cơ sở?

<!--en:6fe9c6e5-->
1. [extended] **Tầng cân bằng.** ●● Một tầng cân bằng sâu :cite:`Bai.Kolter.Koltun.2019` xuất ra điểm bất động

   $$\mathbf z^\star=\tanh(\mathbf W\mathbf z^\star+\mathbf c),$$

   trong đó $\mathbf c$ phụ thuộc vào đầu vào của tầng. Đặt hàm mất mát là $\ell=\tfrac12\|\mathbf z^\star-\mathbf y\|^2$ và viết $\mathbf D=\operatorname{diag}\bigl(1-(z^\star_1)^2,\ldots,1-(z^\star_d)^2\bigr)$ cho đạo hàm của $\tanh$ tại điểm bất động.
    1. Hãy chứng minh ánh xạ $\mathbf z\mapsto\tanh(\mathbf W\mathbf z+\mathbf c)$ là ánh xạ co khi $\|\mathbf W\|_2<1$, nhờ đó điểm bất động tồn tại duy nhất và $\mathbf I-\mathbf D\mathbf W$ khả nghịch. Hãy dùng :eqref:`eq_mdl-implicit-grad` để suy ra $\nabla_{\mathbf W}\ell$ và chứng minh nó bằng $(\mathbf D\mathbf a)(\mathbf z^\star)^\top$, với biến liên hợp $\mathbf a$ là nghiệm của hệ $(\mathbf I-\mathbf D\mathbf W)^\top\mathbf a=\mathbf z^\star-\mathbf y$.
    1. Chọn $d=20$, ma trận chuẩn tắc $\mathbf G\in\mathbb R^{d\times d}$, đặt $\mathbf S=\mathbf G+\mathbf G^\top$ và $\mathbf W=\rho\,\mathbf S/\|\mathbf S\|_2$ với $\rho\in\{0.5,0.9,0.99\}$, đồng thời rút độc lập các phần tử của $\mathbf c$ và $\mathbf y$ từ $\mathcal N(0,0.1^2)$. Trong NumPy, hãy tìm $\mathbf z^\star$ bằng phép lặp điểm bất động và tính gradient ở ý (a) chỉ với một lần giải hệ tuyến tính. Hãy đối chiếu vài phần tử của gradient với sai phân trung tâm của $\ell$.
    1. Vi phân trải phẳng chạy $K$ bước lặp xuất phát từ $\mathbf z_0=\mathbf 0$ rồi lan truyền ngược qua toàn bộ các bước đó. Hãy tự lập trình lượt quét ngược này, mỗi bước lặp một phép nhân VJP. Hãy vẽ đồ thị theo $K$ của sai số giữa gradient trải phẳng và gradient ở ý (b), đặt cùng sai số chiều xuôi $\|\mathbf z_K-\mathbf z^\star\|$. Hãy so sánh tốc độ suy giảm của cả hai sai số với bán kính phổ của $\mathbf D\mathbf W$. Tỷ số giữa hai sai số ứng xử ra sao khi $K$ tăng lên và vì sao? Bộ nhớ cần dùng của mỗi cách tính gradient tăng theo $K$ như thế nào?
    1. Hãy thay phép giải hệ tuyến tính bằng $m$ bước lặp $\mathbf a\leftarrow(\mathbf z^\star-\mathbf y)+(\mathbf D\mathbf W)^\top\mathbf a$ xuất phát từ $\mathbf a=\mathbf 0$, tức chuỗi Neumann cắt cụt mà :citet:`Geng.Zhang.Bai.ea.2021` dùng làm *gradient ma*. Hãy chứng minh biến liên hợp cắt cụt này cho cùng gradient như khi lan truyền ngược qua $m$ bước lặp xuất phát ngay từ $\mathbf z^\star$. Hãy vẽ đồ thị cosin góc giữa gradient cắt cụt và gradient chính xác theo $m$ ứng với từng giá trị $\rho$. Gradient tại $m=1$ không cần giải hệ tuyến tính nào và chính là lan truyền ngược không ma trận Jacobi của :citet:`Fung.Heaton.Li.ea.2022`. Liệu nó có còn là hướng giảm của $\ell$ hay không?

<!--en:0fb82e53-->
1. [code] **Tính đạo hàm bậc hai trong một lượt lan truyền xuôi.** Bổ sung phần tử $\varepsilon$ thỏa mãn $\varepsilon^3=0$ (nhưng $\varepsilon^2\neq0$) và biểu diễn $a+b\varepsilon+c\varepsilon^2$ thành bộ ba $(a,b,c)$.
    1. Hãy suy ra quy tắc nhân $(a,b,c)(a',b',c')=(aa',\ ab'+ba',\ ac'+bb'+ca')$, đồng thời chứng minh rằng với hàm giải tích $\varphi$, ta có $\varphi(a+b\varepsilon+c\varepsilon^2)=\varphi(a)+\varphi'(a)\,b\,\varepsilon+\bigl(\varphi'(a)\,c+\tfrac12\varphi''(a)\,b^2\bigr)\varepsilon^2$.
    1. Hãy lập trình lớp `Dual2` gồm `__add__`, `__mul__`, `sin` và `exp`, rồi tính $f(x)=\sin(x^2)+e^x$ trên bộ ba $(1.3,1,0)$. Hãy chỉ ra rằng kết quả có dạng $(f(1.3),\ f'(1.3),\ \tfrac12f''(1.3))$ và kiểm tra giá trị $f''(1.3)\approx-3.2806$ đối chiếu với công thức tính tay $f''(x)=2\cos x^2-4x^2\sin x^2+e^x$.
    1. Với hàm $\ell:\mathbb R^n\to\mathbb R$ khi các đầu vào được gieo hạt giống theo hướng $\mathbf v$, thành phần $\varepsilon^2$ trả về đại lượng gì? (Đáp số: số vô hướng $\tfrac12\mathbf v^\top\mathbf H\mathbf v$.) Cần bao nhiêu lượt chạy như vậy để khôi phục vector $\mathbf H\mathbf v$ qua đồng nhất thức phân cực, so với chỉ một lượt chạy xuôi-trên-ngược?
    1. Hãy biểu diễn $\varepsilon$ bằng một ma trận kích thước $3\times3$ thỏa mãn $\varepsilon^3=\mathbf 0$ và kiểm chứng lại quy tắc nhân ở ý (a) thông qua phép nhân ma trận.

<!--en:d09b7bf1-->
[Thảo luận](https://d2l.discourse.group/t/36827)

<!--en:7cb316d6-->
Vi phân tự động<br>**số kép và chế độ xuôi · chế độ ngược và băng ghi · gradient tham số · đánh dấu trạng thái · tích HVP · vi phân hàm ẩn**

<!--en:bbc05a5a-->
::: {.slide title="12 ngày so với 30 mili-giây: khoảng cách của 10⁸ tham số"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:651d8fa2-->
- **Sai phân hữu hạn ($10^8$ lượt chạy):** Dịch nhẹ lần lượt $10^8$ tham số với tốc độ 10 ms mỗi lượt tốn ~11.6 ngày cho một bước cập nhật.

<!--en:c0a65159-->
- **Vi phân tự động chế độ ngược (1 lượt quét):** Trả về toàn bộ $10^8$ đạo hàm riêng chính xác chỉ trong thời gian xấp xỉ ~3 lượt chạy xuôi (~30 ms).

<!--en:ae40f438-->
- **Cột so với hàng của $\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$:** Chế độ xuôi lan truyền 1 cột đầu vào mỗi lượt; chế độ ngược lan truyền 1 hàng đầu ra.

<!--en:2610faa3-->
::: {.slide title="Số kép: cắt cụt chuỗi Taylor bằng đại số"}

<!--en:332313f5-->
[Đại số chế độ xuôi]{.kicker}

<!--en:4f28132f-->
- **Số học số kép ($a + b\varepsilon$ với $\varepsilon^2 = 0$):** $(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon$ tự động mã hóa quy tắc đạo hàm tích.

<!--en:6b04d306-->
- **Lũy thừa chính xác tại $x = 3$:** $(3 + \varepsilon)^2 = 9 + 6\varepsilon$ và $(3 + \varepsilon)^3 = 27 + 27\varepsilon$ không hề có sai số cỡ bước.

<!--en:f06cbc23-->
- **Đẳng cấu ma trận kích thước $2 \times 2$:** $a + b\varepsilon \leftrightarrow \left(\begin{smallmatrix}a & b \\ 0 & a\end{smallmatrix}\right)$.

<!--en:8c27ac44-->
::: {.slide title="Chứng minh phép tính trên số kép trả về đạo hàm chính xác"}

<!--en:9dbe3b2b-->
[Quy nạp cấu trúc]{.kicker}

<!--en:095e02f6-->
- **Nạp chồng hàm nguyên thủy:** Định nghĩa $\varphi(a + b\varepsilon) = \varphi(a) + \varphi'(a)b\varepsilon$ đảm bảo $f(x + 1\varepsilon) = f(x) + f'(x)\varepsilon$ cho mọi chương trình hợp hàm.

<!--en:41439316-->
- **Chứng minh bằng quy nạp cấu trúc:** Bước cơ sở ($c + 0\varepsilon$, $x + 1\varepsilon$) và bước quy nạp ($+$, $\times$, $\varphi \circ g$) bảo toàn đạo hàm chính xác của nhánh thực thi qua cả vòng lặp và rẽ nhánh.

<!--en:ef769299-->
::: {.slide title="Lập trình số kép bằng nạp chồng toán tử"}

<!--en:19b3043c-->
[Bộ máy chế độ xuôi]{.kicker}

<!--en:b58b88bd-->
Trong Python, lớp ngắn gọn `Dual(a, b)` nạp chồng `+`, `*`, `sin`, `exp` và `log` để lan truyền song hành giá trị `a` cùng tiếp tuyến `b` ($\dot{v}$). Tính $f(x) = \sin(x^2) + e^x$ tại `Dual(1.3, 1.0)` trả về cả $f(1.3)$ lẫn $f'(1.3) = 2x\cos(x^2) + e^x$ chỉ trong một lời gọi:

<!--en:76955e2d-->
Cả giá trị hàm $4.6622$ lẫn đạo hàm $3.360101$ đều khớp công thức giải tích tới từng chữ số in ra mà không cần chỉnh cỡ bước.

<!--en:fb520941-->
::: {.slide title="Chế độ xuôi trên hàm log-sum-exp: mỗi đầu vào một lượt chạy"}

<!--en:c192c596-->
[Nút cổ chai O(n)]{.kicker}

<!--en:4786f646-->
- **Mỗi lần chạy một đạo hàm riêng:** Gieo hạt giống cho đầu vào thứ $j$ bằng `Dual(x_j, 1.0)` chỉ trích xuất được $\partial\ell/\partial x_j = p_j$, đòi hỏi $n$ lượt chạy cho $n$ đầu vào.

<!--en:0e36160e-->
::: {.slide title="Tích ma trận Jacobi–vector (JVP) và tiếp tuyến vector"}

<!--en:a9290b1c-->
[Cột ma trận và chi phí số học]{.kicker}

<!--en:40fe3780-->
- **JVP theo hướng:** Gieo hạt giống đầu vào bằng $\mathbf{x} + \mathbf{v}\varepsilon$ tính được $\mathbf{f}(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$ trong một lượt chạy.

<!--en:549b80fc-->
- **Ảo giác tiếp tuyến vector:** Truyền các mảng tiếp tuyến độ dài $n$ từ ma trận đơn vị $\mathbf{I}_n$ chỉ tốn một lời gọi Python nhưng vẫn thực hiện cùng khối lượng số học vector $O(n)$ tại mỗi phép toán nguyên thủy.

<!--en:a7b8faee-->
::: {.slide title="Hai thứ tự kết hợp: JVP (từ phải) so với VJP (từ trái)"}

<!--en:6eb31bba-->
[Quy tắc độ phức tạp]{.kicker}

<!--en:2a8139a2-->
- **Không bao giờ dựng tường minh các ma trận Jacobi trung gian:** Bộ máy vi phân tự động nhân vector hạt giống qua chuỗi $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$ từng bước một, theo chiều xuôi ($\mathbf{J}\mathbf{v} = \mathbf{J}_K(\cdots(\mathbf{J}_1\mathbf{v}))$) hoặc theo chiều ngược:
  $$\mathbf{u}^\top\mathbf{J} = \bigl((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1}\cdots\bigr)\mathbf{J}_1$$

<!--en:6452ac3f-->
- **Chọn chế độ khớp với chiều ngắn hơn của $\mathbf{J} \in \mathbb{R}^{m \times n}$:**
  - **Chế độ xuôi:** $1$ lượt quét cho mỗi hướng đầu vào ($n$ lượt quét cho toàn bộ $\mathbf{J}$; lý tưởng khi $n \ll m$).
  - **Chế độ ngược:** $1$ lượt quét cho mỗi hướng đầu ra ($m$ lượt quét cho toàn bộ $\mathbf{J}$; với mất mát vô hướng $m = 1$, chỉ **một lượt quét** cho toàn bộ gradient).

<!--en:1d7d183c-->
::: {.slide title="Vì sao chế độ ngược cần băng ghi (danh sách Wengert)"}

<!--en:b5685e3f-->
[Bất đối xứng thực thi]{.kicker}

<!--en:2ee9baee-->
- **Tiếp tuyến ($\dot{v}$) so với biến liên hợp ($\bar{v}$):**
  - Tiếp tuyến $\dot{v} = \frac{\mathrm{d}v}{\mathrm{d}x}$ chỉ phụ thuộc vào các phép toán **trước** $v$ và chảy xuôi cùng giá trị mà không cần lưu lịch sử.
  - Biến liên hợp $\bar{v} = \frac{\mathrm{d}\ell}{\mathrm{d}v}$ phụ thuộc vào mọi nút tiêu thụ **sau** $v$ ($\bar{v} = \sum_c \bar{c}\frac{\partial c}{\partial v}$) và chảy ngược chiều thực thi.

<!--en:71f2c2b4-->
- **Thực thi hai pha (Wengert, 1964; Linnainmaa, 1970):** Chế độ ngược trước hết phải chạy xuôi chương trình đồng thời ghi mọi phép toán và giá trị trung gian lên **băng ghi**, rồi phát lại băng ghi đó theo thứ tự tô-pô ngược xuất phát từ $\bar{\ell} = 1$.

<!--en:147356e1-->
::: {.slide title="Giải phẫu bộ máy băng ghi chế độ ngược dài 40 dòng"}

<!--en:4676a2d3-->
[Bộ máy chế độ ngược]{.kicker}

<!--en:cc945a28-->
- **1. Nút đồ thị DAG (`Var`):** Lưu `.value`, `.grad` (khởi tạo bằng `0.0`), `._parents` và bao đóng `._backward(g)`.

<!--en:56ae4a61-->
- **2. Bao đóng VJP cục bộ:** Phép cộng cộng `g` vào cả hai nút cha; phép nhân lấy `g` nhân với `.value` xuôi của nút cha *còn lại*.

<!--en:46eb9ca7-->
- **3. Sắp xếp tô-pô hậu thứ tự:** Phát lại `reversed(order)` từ `node.grad = 1.0` đảm bảo biến liên hợp của mọi nút con đều được tích lũy xong trước khi `v._backward(v.grad)` chạy.

<!--en:6ad7674e-->
::: {.slide title="Lần tay trên băng ghi hình thoi: vì sao bắt buộc dùng +="}

<!--en:96013fee-->
[Nút có nhiều nhánh tiêu thụ]{.kicker}

<!--en:dff78b7e-->
- **Băng ghi xuôi của $y = (uv + u)^2$ tại $(2, -3)$:** Ghi lại $t = uv = -6$, $r = t + u = -4$ và $y = r \cdot r = 16$.

<!--en:373f8058-->
- **Lượt quét ngược từ $\bar{y} = 1$:**
  - Nút $r$ đi vào **cả hai** nhân tử của $y = r \cdot r$, nên $\bar{r} = \bar{y}r + \bar{y}r = -4 + (-4) = -8$ và $\bar{t} = \bar{r}(1) = -8$.
  - Đầu vào $u$ đi vào **cả** $r = t+u$ lẫn $t = uv$, nên $\bar{u} = \bar{r}(1) + \bar{t}(v) = -8 + (-8)(-3) = 16$, trong khi $\bar{v} = \bar{t}(u) = -16$.

<!--en:0da59514-->
- **Vì sao `+=` là bắt buộc:** Ghi đè bằng `=` tại các nút rẽ nhánh $r$ và $u$ sẽ làm rơi mất các đường đi song song.

<!--en:74423e35-->
::: {.slide title="Băng ghi minh họa so với autograd của framework thực tế"}

<!--en:f989df99-->
[Kiểm chứng bằng mã]{.kicker}

<!--en:5d0bb75e-->
Cả băng ghi `Var` dài 40 dòng của chúng ta lẫn autograd trên framework thực tế (mở rộng `Var` lên các phép nhân VJP mức tensor) đều trả về $\partial y/\partial u = 16$ và $\partial y/\partial v = -16$:

<!--en:1e6d563a-->
::: {.slide title="Vì sao gradient tham số tốn xấp xỉ ~3 lượt lan truyền xuôi"}

<!--en:37a84155-->
[Ngân sách số học]{.kicker}

<!--en:525f526d-->
- **Ba phép nhân ma trận ở mỗi tầng ($\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$):**
  1. Lượt lan truyền xuôi: $\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$ ($d_k d_{k-1}$ phép nhân, lưu $\mathbf{h}_{k-1}$).
  2. Gradient trọng số: $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k\mathbf{h}_{k-1}^\top$ ($d_k d_{k-1}$ phép nhân).
  3. Truyền biến liên hợp xuống dưới: $\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top\bar{\mathbf{h}}_k$ ($d_k d_{k-1}$ phép nhân).

<!--en:b99048fe-->
- **Tổng chi phí:** Gấp $3\times$ một lượt lan truyền xuôi (nằm trong cận Baur–Strassen $3\text{--}5\times$).

<!--en:6c3ac6bf-->
::: {.slide title="Đo chênh lệch số phép toán: 80 200 so với 802"}

<!--en:a55ebaca-->
[Đối chuẩn thực nghiệm]{.kicker}

<!--en:80cf68d6-->
- **Bài toán chuẩn $f(\mathbf{x}) = (\sum_{j=1}^{200} x_j^2)^2$ ($2n+1 = 401$ phép toán):** Chế độ xuôi tốn $200 \times 401 = 80{,}200$ phép toán; chế độ ngược chỉ tốn $2 \times 401 = 802$ phép toán (tăng tốc gấp $100\times$).

<!--en:4f0b3537-->
::: {.slide title="Nút cổ chai bộ nhớ và đánh dấu trạng thái kích hoạt"}

<!--en:c67bfd6a-->
[Đánh đổi bộ nhớ – tính toán]{.kicker}

<!--en:8d42df11-->
- **Vì sao chế độ ngược bị giới hạn bởi bộ nhớ:** Phép tính $T$ bước phải lưu toàn bộ $T$ kích hoạt trung gian trên băng ghi cho đến khi lượt quét ngược tiêu thụ chúng.

<!--en:dd199fef-->
- **Đánh dấu mỗi bước thứ $s$ (Chen và cộng sự, 2016):** Chỉ lưu $T/s$ điểm đánh dấu trong lượt lan truyền xuôi; trong lượt quét ngược, tính lại từng phân đoạn độ dài $s$ từ điểm đánh dấu của nó lên băng ghi cục bộ cỡ $s$.

<!--en:ce0e78af-->
- **Độ dài phân đoạn tối ưu $s^\star = \sqrt{T}$:** Đỉnh bộ nhớ là
  $$M(s) = \frac{T}{s} + s \ge 2\sqrt{T}$$
  Tại $T = 400$ ($s^\star = 20$), đỉnh bộ nhớ giảm $10\times$ ($401 \to 40$) với chi phí chỉ **thêm một lượt lan truyền xuôi**.

<!--en:8ef60dce-->
::: {.slide title="Phép toán nguyên thủy ghép hợp được: JVP và VJP trong framework" only="pytorch,tensorflow,jax"}

<!--en:3c39c8b8-->
[API của framework]{.kicker}

<!--en:77f637f8-->
Các framework hiện đại cung cấp cả hai toán tử tuyến tính, `jvp` chế độ xuôi ($\mathbf{J}\mathbf{v}$) và `vjp` chế độ ngược ($\mathbf{u}^\top\mathbf{J}$), dưới dạng các phép biến đổi bậc cao ghép hợp được. Trên $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ tại $(0.5, 0.5)^\top$ với $\mathbf{v} = \mathbf{u} = (1, 2)^\top$:

<!--en:4be003e2-->
Cả $\mathbf{J}\mathbf{v} = (2.7552, 2.5)^\top$ lẫn $\mathbf{u}^\top\mathbf{J} = (2.0, 2.8776)$ đều chỉ cần một lượt quét duy nhất và không bao giờ cấp phát ma trận kích thước $m \times n$. Chỉ nên dựng tường minh ma trận Jacobi dày đặc $\mathbf{J}$ khi $\min(m, n)$ nhỏ hoặc khi cần $\det \mathbf{J}$ (chẳng hạn trong dòng chuẩn hóa).

<!--en:f154ddaf-->
::: {.slide title="Phép toán nguyên thủy ghép hợp được: JVP và VJP trong framework" only="mxnet"}

<!--en:3c39c8b8-2-->
[API của framework]{.kicker}

<!--en:176a8091-->
Chế độ xuôi cho $\mathbf{J}\mathbf{v}$ và chế độ ngược cho $\mathbf{u}^\top\mathbf{J}$. Trên $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ tại $(0.5, 0.5)^\top$ với $\mathbf{v} = \mathbf{u} = (1, 2)^\top$:

<!--en:2da4ced5-->
Mô-đun autograd của MXNet chỉ hỗ trợ chế độ ngược. Thẻ này dựng $\mathbf{J}$ từ hai phép nhân VJP, mỗi hàng một phép, rồi nhân với $\mathbf{v}$; trên ánh xạ kích thước $2\times2$, chi phí này không vượt quá hai phép nhân JVP. Chỉ nên dựng tường minh ma trận Jacobi dày đặc $\mathbf{J}$ khi $\min(m, n)$ nhỏ hoặc khi cần $\det \mathbf{J}$ (chẳng hạn trong dòng chuẩn hóa).

<!--en:7e9d2325-->
::: {.slide title="Tích ma trận Hesse–vector (HVP) không cần dựng H"}

<!--en:5591a93f-->
[Vi phân tự động bậc hai]{.kicker}

<!--en:2ef33b9a-->
- **Tránh ma trận Hesse 4 TB ($n = 10^6$):** Các phương pháp bậc hai chỉ cần $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}(\mathbf{x})\mathbf{v} = \left.\frac{d}{dt}\nabla\ell(\mathbf{x} + t\mathbf{v})\right|_{t=0}$.

<!--en:2a7f9002-->
- **Thủ thuật xuôi-trên-ngược của Pearlmutter:** Chạy một phép nhân JVP chế độ xuôi (gieo hạt giống bằng tiếp tuyến $\mathbf{v}$) xuyên qua phép tính gradient chế độ ngược giúp tính $\mathbf{H}\mathbf{v}$ trong thời gian và bộ nhớ $O(n)$ mà không phải ghi thêm băng ghi thứ hai.

<!--en:85b08e80-->
::: {.slide title="Kiểm chứng HVP xuôi-trên-ngược trên hàm log-sum-exp" only="pytorch,tensorflow,jax"}

<!--en:f5176dd2-->
[Đối chiếu dạng đóng]{.kicker}

<!--en:8f7befdf-->
Với hàm log-sum-exp $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$, gradient là $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$ và ma trận Hesse là $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$, nên $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ chỉ cần $3n$ phép nhân vô hướng:

<!--en:3a726c4f-->
Tại $\mathbf{x} = (1, -0.5, 2)^\top$ và $\mathbf{v} = (1, 0.5, -1)^\top$, phép ghép xuôi-trên-ngược trả về $(0.3571, 0.0514, -0.4085)^\top$, khớp với $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ tới từng chữ số mà không cần dựng ma trận kích thước $3 \times 3$.

<!--en:78e43d13-->
::: {.slide title="Kiểm chứng HVP trên hàm log-sum-exp" only="mxnet"}

<!--en:f5176dd2-2-->
[Đối chiếu dạng đóng]{.kicker}

<!--en:8f7befdf-2-->
Với hàm log-sum-exp $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$, gradient là $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$ và ma trận Hesse là $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$, nên $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ chỉ cần $3n$ phép nhân vô hướng:

<!--en:b6f0d506-->
MXNet không có chế độ xuôi, và vi phân tự động bậc hai của nó không bao phủ hàm `exp`. Do đó thẻ này tính $\mathbf{H}\mathbf{v}$ bằng sai phân trung tâm của gradient chế độ ngược với bước $h=10^{-4}$ ở định dạng float64: tại $\mathbf{x} = (1, -0.5, 2)^\top$ và $\mathbf{v} = (1, 0.5, -1)^\top$, nó trả về $(0.3571, 0.0514, -0.4085)^\top$, khớp với $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ mà không cần dựng ma trận kích thước $3 \times 3$.

<!--en:8d284edf-->
::: {.slide title="Vi phân hàm ẩn xuyên qua các bộ giải lặp"}

<!--en:e6863620-->
[Định lý hàm ẩn]{.kicker}

<!--en:fc9c9162-->
- **Các tầng cân bằng ($\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta}) = \mathbf{0}$):** Lấy vi phân ngay tại nghiệm cho $\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^{-1}\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ với bộ nhớ $O(1)$ (không cần băng ghi trải phẳng bộ giải).

<!--en:9cd03012-->
- **Giải một hệ tuyến tính liên hợp duy nhất:** Giải hệ $\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^\top\mathbf{a} = \mathbf{u}$ một lần để tìm $\mathbf{a} \in \mathbb{R}^d$, rồi lập $\mathbf{u}^\top\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$.

<!--en:0a39f007-->
::: {.slide title="Gradient hàm ẩn so với trải phẳng 20 bước Newton"}

<!--en:c43b303c-->
[Gradient độc lập với bộ giải]{.kicker}

<!--en:4d2a6e25-->
Trên hệ phi tuyến kích thước $2 \times 2$ gồm $g_1(x, \theta) = x_1^2 + \theta x_2 - 2 = 0$, $g_2(x, \theta) = x_1 x_2 + \theta - 1 = 0$ tại $\theta = 0.3$, việc giải $-\bigl(\frac{\partial \mathbf{g}}{\partial \mathbf{x}}\bigr)^{-1}\frac{\partial \mathbf{g}}{\partial \theta}$ một lần tại nghiệm đã hội tụ $\mathbf{x}^\star$ khớp tới 8 chữ số với sai phân trung tâm của bộ giải Newton 20 bước:

<!--en:7063b21f-->
Chi phí bộ nhớ là $O(1)$ theo số bước lặp $K$ của bộ giải, và bất kỳ bộ giải nào (Newton, tăng tốc Anderson, lặp điểm bất động) hội tụ tới $\mathbf{x}^\star$ đều cho ra đúng cùng một gradient hàm ẩn.

<!--en:7bc07111-->
::: {.slide title="Hai tình huống thất bại của vi phân hàm ẩn"}

<!--en:de8134d3-->
[Điều kiện biên]{.kicker}

<!--en:b8430f07-->
- **1. Ma trận Jacobi suy biến ($\partial g/\partial x = 0$):** Tại $\theta = 0$ trên phương trình $x^2 - \theta = 0$, biểu thức $1/(2x^\star)$ gặp phép chia cho không.

<!--en:b573b9d4-->
- **2. Bộ giải chưa hội tụ ($\tilde{x}_k \not\to x^\star$):** Tại $k = 1$ ứng với $\theta = 4$, cả công thức hàm ẩn ($0.20$) lẫn trải phẳng ($0.50$) đều lệch khỏi $0.25$ cho tới khi $k \ge 3$.

<!--en:7ad5fa4d-->
::: {.slide title="Điều vi phân tự động không thể cứu: tích ma trận có điều kiện xấu"}

<!--en:9b2d7c33-->
[Triển vọng kiến trúc]{.kicker}

<!--en:eedf1d6a-->
- **Tính chính xác một con số tiệm cận không:** Nếu mỗi tầng trong 50 tầng làm co kích hoạt đi $0.5\times$, vi phân tự động chế độ ngược tính rất nhanh và chính xác $0.5^{50} \approx 8.9 \times 10^{-16}$, nhưng quá trình huấn luyện vẫn đình trệ.

<!--en:d0f98d52-->
- **Biện pháp kiến trúc:** Để giữ các giá trị suy biến của $\mathbf{J}_K \cdots \mathbf{J}_1$ quanh mức $1$, cần tới khởi tạo Xavier/He, chuẩn hóa theo tầng hoặc theo batch, cùng các kết nối tắt phần dư.

<!--en:6ba822ce-->
::: {.slide title="Kiểm tra khái niệm: vi phân tự động"}

<!--en:b6d9a92f-->
[Ôn tập và thực hành]{.kicker}

<!--en:2fa9c400-->
Hãy kiểm tra mức độ nắm vững chế độ xuôi so với chế độ ngược, đánh dấu trạng thái và vi phân hàm ẩn:

<!--en:247cb8b0-->
1. **Chọn chế độ rẻ hơn:** Giả sử bộ mã hóa $\mathbf{f} : \mathbb{R}^{3} \to \mathbb{R}^{1000}$ ánh xạ 3 tham số tư thế máy ảnh sang một cột kết xuất 1000 điểm ảnh, và ta cần toàn bộ ma trận Jacobi $\mathbf{J}$ kích thước $1000 \times 3$. Chế độ xuôi cần bao nhiêu lượt quét so với chế độ ngược?

<!--en:b1d28632-->
2. **Ngân sách đánh dấu trạng thái kích hoạt:** Một mạng hồi tiếp sâu được trải phẳng qua $T = 10{,}000$ bước thời gian. Chế độ ngược thuần túy phải lưu bao nhiêu trạng thái trung gian, và đỉnh bộ nhớ tối thiểu $2\sqrt{T}$ đạt được nhờ đánh dấu trạng thái một cấp tối ưu bằng bao nhiêu?

<!--en:d1992386-->
3. **Giải hệ liên hợp hàm ẩn:** Trong hồi quy ridge tìm $\mathbf{w}^\star(\boldsymbol{\lambda})$ với $d = 5000$ hệ số phạt điều chuẩn $\lambda_j$, tính trực tiếp $\partial\mathbf{w}^\star/\partial\boldsymbol{\lambda}$ cần giải $5000$ hệ tuyến tính. Con đường liên hợp VJP cần giải bao nhiêu hệ tuyến tính để tính gradient của mất mát kiểm định vô hướng $V(\mathbf{w}^\star(\boldsymbol{\lambda}))$ theo toàn bộ $5000$ hệ số phạt?

<!--en:27050d7c-->
::: {.slide title="Kiểm tra khái niệm: vi phân tự động (tiếp)"}

<!--en:b6d9a92f-2-->
[Ôn tập và thực hành]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:98a9757b-->
1. Ở đây $n = 3 \ll m = 1000$: **chế độ xuôi chỉ cần $3$ lượt quét JVP** (mỗi cột đầu vào $\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3$ một lượt và không tốn bộ nhớ băng ghi), trong khi chế độ ngược phải tốn tới $1000$ lượt quét VJP.

<!--en:25ded5b3-->
2. Chế độ ngược thuần túy phải lưu toàn bộ $10{,}000$ trạng thái; đánh dấu mỗi $s^\star = \sqrt{10{,}000} = 100$ bước chỉ giữ tối đa $T/s + s = 100 + 100 = 200$ trạng thái trong bộ nhớ (**giảm bộ nhớ gấp $50\times$** với chi phí chỉ thêm một lượt lan truyền xuôi).

<!--en:0bf63e8e-->
3. **Chỉ $1$ hệ tuyến tính duy nhất:** giải $(\partial\mathbf{g}/\partial\mathbf{w})^\top \mathbf{a} = \nabla_{\mathbf{w}} V$ một lần để tìm vector biến liên hợp $\mathbf{a} \in \mathbb{R}^{5000}$ sẽ cho toàn bộ $5000$ đạo hàm theo siêu tham số thông qua $-\mathbf{a}^\top(\partial\mathbf{g}/\partial\boldsymbol{\lambda})$.

<!--en:f38cfc42-->
::: {.slide title="Tóm tắt: các chế độ và chi phí của vi phân tự động"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:060e1ce6-->
| Phương pháp / kỹ thuật | Cơ chế toán học | Độ phức tạp và hồ sơ bộ nhớ |

<!--en:93e98a4f-->
| **Chế độ xuôi (JVP)** | Số kép $f(\mathbf{x}+\mathbf{v}\varepsilon) = f(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$ ($\varepsilon^2=0$) | $1$ lượt chạy mỗi hạt giống đầu vào ($n$ lượt cho $\mathbb{R}^n \to \mathbb{R}^m$); bộ nhớ phụ $O(1)$ |

<!--en:7d67e925-->
| **Chế độ ngược (VJP)** | Băng ghi xuôi + quét ngược $\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$ | $1$ lượt quét mỗi hạt giống đầu ra ($1$ lượt cho mất mát vô hướng, $\sim 3\times$ FLOP xuôi); bộ nhớ băng ghi $O(T)$ |

<!--en:8ee8d5ac-->
| **Gradient trọng số tầng** | $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k \mathbf{h}_{k-1}^\top$, $\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top \bar{\mathbf{h}}_k$ | $2 d_k d_{k-1}$ phép nhân chiều ngược so với $1 d_k d_{k-1}$ phép nhân chiều xuôi |

<!--en:644e5d60-->
| **Đánh dấu trạng thái gradient** | Lưu mỗi bước thứ $s$; tính lại các đoạn dài $s$ | Giảm bộ nhớ băng ghi từ $T$ xuống $T/s + s = 2\sqrt{T}$ tại $s = \sqrt{T}$ (+1 lượt xuôi) |

<!--en:4107acde-->
| **HVP xuôi-trên-ngược** | $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}\mathbf{v} = \frac{d}{dt}\nabla\ell(\mathbf{x}+t\mathbf{v})\big|_{t=0}$ | Tích ma trận Hesse–vector chính xác trong $O(1)$ lượt quét, không tốn bộ nhớ ma trận Hesse $O(n^2)$ |

<!--en:4e8aa0fe-->
| **Vi phân hàm ẩn** | $\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta})=\mathbf{0}$ $\Rightarrow$ $(\frac{\partial\mathbf{g}}{\partial\mathbf{x}})^\top\mathbf{a} = \mathbf{u}$, $\nabla_{\boldsymbol{\theta}}\ell = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ | Lấy đạo hàm nghiệm đã hội tụ chỉ với $1$ lần giải hệ tuyến tính và bộ nhớ $O(1)$ |
