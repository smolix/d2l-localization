<!--en:f4c72ea5-->
# Giải tích ma trận

<!--en:73790c9f-->
Trong hai mục vừa qua, chúng ta đều xem hàm mất mát là hàm của các biến vô hướng. Ở :numref:`sec_mdl-multivariable_calculus`, ta ghép các đạo hàm riêng thành một vector cột gradient, và ở :numref:`sec_mdl-chain-rule-graphs`, ta tính cột đó bằng một lượt lan truyền ngược qua đồ thị có mỗi nút là một con số. Tuy nhiên, mạng nơ-ron không được viết bằng các biến vô hướng rời rạc: mỗi tầng ánh xạ một vector sang một vector và các trọng số của nó hợp thành một ma trận. Đạo hàm của hàm mất mát theo một vector hay một ma trận là gì, và làm thế nào ta tính được nó cho trọn một tầng cùng lúc?

<!--en:a9950bb3-->
Một mạng đủ nhỏ để tính trọn bằng tay sẽ cho thấy ngay những gì cần có. Hãy xét mạng gồm hai đầu vào, hai nút ẩn ReLU và một đầu ra:

<!--en:3d87584d-->
trong đó $\boldsymbol\varphi$ tác động hàm $\max(0,\cdot)$ lên từng phần tử. Tại $\mathbf x=(1,1)$, vector tiền kích hoạt là $\mathbf W_1\mathbf x+\mathbf b=(3,-2)$, nên nút ẩn thứ hai tắt, vector ẩn bằng $(3,0)$ và đầu ra là $g=6$. Một bước huấn luyện đặt ra ba câu hỏi xoay quanh đầu ra này. Thứ nhất, nếu đầu vào dịch chuyển một lượng nhỏ $\boldsymbol\delta$, đầu ra thay đổi một lượng $2\delta_1+4\delta_2$, ứng với một hàng gồm hai số chính là chuyển vị của cột gradient. Thứ hai, nếu ma trận trọng số dịch chuyển một lượng $\Delta\mathbf W_1$, đầu ra thay đổi một lượng $2\,\Delta W_{11}+2\,\Delta W_{12}$ và hoàn toàn không phụ thuộc vào hàng thứ hai, nên đạo hàm theo ma trận tự nó cũng là một ma trận, $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$. Thứ ba, tầng ẩn $\mathbf x\mapsto\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ ánh xạ từ vector sang vector. Không một hệ số góc vô hướng hay vector gradient đơn lẻ nào mô tả nổi đạo hàm của nó, thế nhưng đầu ra lại chỉ phụ thuộc vào $\mathbf W_1$ thông qua tầng ấy.

<!--en:9896c009-->
Những đạo hàm kiểu này dễ tính nhầm bằng tay đến bất ngờ. Nếu bạn bỏ quên dấu chuyển vị trên một ma trận trọng số vuông, kích thước các chiều vẫn khớp, không có lỗi nào được báo ra và quá trình huấn luyện cứ thế đi chệch hướng. Các bảng tra cứu đạo hàm ma trận dài tới hàng trăm mục, nhưng việc tra công thức hầu như chẳng giúp tránh khỏi kiểu sơ suất đó.

<!--en:1fb10f31-->
Mục này giải đáp cả ba câu hỏi chỉ bằng một đối tượng duy nhất và một nguyên lý duy nhất. Đạo hàm của ánh xạ nhận giá trị vector là một ma trận, gọi là *ma trận Jacobi*, được định nghĩa như xấp xỉ tuyến tính tốt nhất của ánh xạ đó. Hợp nối các ánh xạ tương ứng với nhân các ma trận Jacobi của chúng, nhờ vậy đạo hàm của cả mạng trở thành tích các ma trận, mỗi tầng một nhân tử. Mọi gradient mà một tầng cần tới (dạng tuyến tính, dạng toàn phương, bình phương tối thiểu, tích ma trận và hàm softmax) khi ấy đều suy ra từ một phương pháp chung: viết biến thiên bậc nhất của hàm số rồi đọc ngay gradient ở vị trí hệ số đi kèm. Chính phương pháp ấy sinh ra quy tắc lan truyền ngược của từng tầng sử dụng trong :numref:`sec_backprop`, cũng như biểu thức $\mathbf p-\mathbf y$, tức gradient của bộ phân loại trong :numref:`subsec_softmax_and_derivatives`.

<!--en:da468fe6-->
Ba kết quả đặc biệt đáng nhớ: tích các ma trận Jacobi :eqref:`eq_mdl-jacobian-product`, quy tắc rằng gradient luôn có cùng kích thước với biến lấy đạo hàm và quy tắc lan truyền ngược :eqref:`eq_mdl-matmul-vjp` cho tích hai ma trận. Trong lần đọc đầu, bạn có thể bỏ qua chứng minh quy tắc dây chuyền, nhưng đừng bỏ qua phương pháp vi phân (:numref:`subsec_mdl-differential-method`), bởi mọi nội dung phía sau đều dựa trên nó.

<!--en:857f9054-->
Chúng ta sử dụng các câu lệnh nhập thư viện sau xuyên suốt mục này.

<!--en:85828374-->
## Ma trận Jacobi

<!--en:034d0cbc-->
### Xấp xỉ tuyến tính tốt nhất

<!--en:e8b70472-->
Ở lân cận $\mathbf x=(1,1)$, tầng ẩn trong mạng của chúng ta là ánh xạ affine, nên xấp xỉ tuyến tính tại đó trùng khít tuyệt đối và không để lại phần dư nào để khảo sát. Vì thế hãy mở đầu bằng một ánh xạ cong mà ta sẽ tái sử dụng làm ví dụ xuyên suốt cả ở mục này lẫn mục kế tiếp, rồi quay lại mạng nơ-ron ngay khi định nghĩa đã sẵn sàng:

<!--en:57c9a288-->
Tại $\mathbf x_0$, ánh xạ nhận giá trị $\mathbf f(\mathbf x_0)=(0.9794,\ 0.6250)$. Mỗi đầu ra trong hai đầu ra có hai đạo hàm riêng: $\partial f_1/\partial x=1$, $\partial f_1/\partial y=\cos y=0.8776$, $\partial f_2/\partial x=x=0.5$ và $\partial f_2/\partial y=1$. Ta sắp bốn con số này vào một ma trận gồm mỗi hàng cho một đầu ra và mỗi cột cho một đầu vào:

<!--en:fec0a449-->
Cột thứ $j$ ghi lại cách cả hai đầu ra phản ứng khi đầu vào thứ $j$ dịch chuyển. Ma trận này là đạo hàm của $\mathbf f$ tại $\mathbf x_0$, theo nghĩa $\mathbf f(\mathbf x_0+\boldsymbol\delta)\approx\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$ với $\boldsymbol\delta$ nhỏ, và không ma trận nào khác xấp xỉ $\mathbf f$ sát hơn nó.

<!--en:5b6eb18a-->
Với hàm một biến, đạo hàm là hệ số góc của đường thẳng khớp cục bộ tốt nhất, $f(x+\delta)\approx f(x)+f'(x)\,\delta$. Phép tổng quát hóa sang hàm nhận giá trị vector dựa trên đúng xấp xỉ cục bộ ấy. Ta nói $\mathbf f:\mathbb R^n\to\mathbb R^m$ *khả vi* tại $\mathbf x$ nếu tồn tại ma trận $\mathbf J\in\mathbb R^{m\times n}$ sao cho

<!--en:d2d1660b-->
nghĩa là sai số của mô hình tuyến tính $\mathbf f(\mathbf x)+\mathbf J\boldsymbol\delta$ đem chia cho $\|\boldsymbol\delta\|$ tiến về không khi $\boldsymbol\delta\to\mathbf 0$. Bất cứ khi nào ma trận như vậy tồn tại thì nó là duy nhất. Ta gọi nó là *ma trận Jacobi* $\mathbf J_{\mathbf f}(\mathbf x)$, và các phần tử của nó đơn giản là những đạo hàm riêng:

<!--en:03a5d172-->
Để thấy lý do, hãy thay nhiễu loạn $\boldsymbol\delta=t\,\mathbf e_j$ (một bước nhỏ dọc theo trục tọa độ thứ $j$) vào :eqref:`eq_mdl-jacobian-linearization` và xét thành phần thứ $i$. Chia cho $t$ rồi cho $t\to0$ sẽ để lại đúng $\partial f_i/\partial x_j$ ở vị trí $(i,j)$, bất kể ta xuất phát từ ma trận $\mathbf J$ nào. Như vậy các đạo hàm riêng cung cấp giá trị từng phần tử của $\mathbf J$, còn xấp xỉ tuyến tính mới là điều định nghĩa nó.

<!--en:5c101401-->
Chỉ riêng sự tồn tại của các đạo hàm riêng không đủ đảm bảo tính khả vi. Hãy xét lại hàm $f(x,y)=2xy/(x^2+y^2)$ với $f(0,0)=0$ từ :numref:`subsec_mdl-gradient`: cả hai đạo hàm riêng đều bằng $0$ tại gốc tọa độ, thế nhưng $f$ lại bằng $1$ khắp nơi dọc theo đường chéo $x=y$. Ứng viên ma trận Jacobi duy nhất là vector hàng không, nhưng sai số xấp xỉ của nó dọc theo đường chéo vẫn bằng $1$ cho dù $\boldsymbol\delta$ nhỏ đến đâu, nên $f$ không có ma trận Jacobi tại gốc tọa độ. Tính liên tục của các đạo hàm riêng là điều kiện đủ để loại trừ hiện tượng này: nếu mọi đạo hàm riêng $\partial f_i/\partial x_j$ đều tồn tại trong một lân cận của $\mathbf x$ và liên tục tại $\mathbf x$, thì $\mathbf f$ khả vi tại $\mathbf x$ :cite:`Rudin.1976`.

<!--en:d6346454-->
:numref:`fig_mdl-cal-jacobian-ellipse` minh họa định nghĩa này bằng hình học: ở gần $\mathbf x_0$, ánh xạ hành xử giống như ma trận Jacobi của nó. Đường tròn bán kính $r$ quanh $\mathbf x_0$ được ánh xạ gần khít lên đường elip $\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$ ($\|\boldsymbol\delta\|=r$), có các bán trục bằng $r$ nhân với các giá trị suy biến của $\mathbf J$ (như đã chỉ ra trong :numref:`sec_mdl-svd-low-rank`, mọi ma trận đều biến đường tròn đơn vị thành hình elip có các bán trục như thế). Ở đây hai giá trị suy biến là $1.706$ và $0.329$, nên đường tròn bán kính $0.35$ biến thành elip có hai bán trục $0.60$ và $0.12$. Khoảng lệch lớn nhất giữa ảnh thực và hình elip là $0.061$ tại $r=0.35$ và giảm xuống $0.015$ tại $r=0.175$: giảm một nửa bán kính làm khoảng lệch co nhỏ đi bốn lần.

<!--en:6e36b754-->
![Một ánh xạ khả vi xét cục bộ chính là ma trận Jacobi của nó. Hai đường tròn bán kính $0.35$ và $0.175$ quanh $\mathbf x_0=(0.5,0.5)$ (trái) cùng ảnh của chúng qua $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ (phải, nét liền màu xanh) đặt cạnh hai đường elip $\mathbf f(\mathbf x_0)+\mathbf J(\mathbf x_0)\boldsymbol\delta$ (màu cam, nét đứt). Các bán trục của mỗi elip bằng bán kính nhân với các giá trị suy biến $1.71$ và $0.33$ của $\mathbf J$. Giảm một nửa bán kính làm khoảng lệch lớn nhất giữa ảnh thực và elip giảm từ $0.061$ xuống $0.015$, minh chứng phần dư $o(\|\boldsymbol\delta\|)$.](../img/mdl-cal-jacobian-ellipse.svg)

<!--en:52fa1559-->
Định nghĩa đảm bảo rằng sai số của mô hình tuyến tính chia cho $\|\boldsymbol\delta\|$ tiến về không, nhưng không nói rõ tốc độ tiến nhanh đến đâu. Hãy lần lượt co nhỏ nhiễu loạn đi mười lần mỗi bước và quan sát tỷ số ấy.

<!--en:c916787b-->
Tỷ số giảm lần lượt từ $0.09$ xuống $0.009$, $0.0009$ và $0.00009$. Nó tiến về không, xác nhận phần dư $o(\|\boldsymbol\delta\|)$ trong định nghĩa. Hãy để ý rằng tỷ số này cũng giảm mười lần mỗi khi $\|\boldsymbol\delta\|$ giảm mười lần, nghĩa là bản thân sai số giảm một trăm lần và có bậc $O(\|\boldsymbol\delta\|^2)$. Định nghĩa chỉ cam kết tính chất đầu tiên; tốc độ suy giảm bậc hai nhanh hơn đạt được là nhờ $\mathbf f$ có các đạo hàm bậc hai liên tục.

<!--en:aaee95f0-->
### Gradient, ma trận Hesse và kích thước của đạo hàm

<!--en:99eab6cd-->
Cả gradient lẫn ma trận Hesse ở :numref:`sec_mdl-multivariable_calculus` đều là trường hợp riêng của ma trận Jacobi. Nhìn nhận chúng theo cách này giúp giải quyết dứt điểm câu hỏi về kích thước vốn luôn nảy sinh trong mọi phép biến đổi tay: đạo hàm nên viết thành vector hàng hay vector cột, và đạo hàm theo biến ma trận cần sắp xếp ra sao.

<!--en:3c0fda6b-->
Với hàm nhận giá trị vô hướng $f:\mathbb R^n\to\mathbb R$ ($m=1$), ma trận Jacobi chỉ gồm một hàng duy nhất, $\partial f/\partial\mathbf x=[\partial f/\partial x_1,\ldots,\partial f/\partial x_n]$, và :eqref:`eq_mdl-jacobian-linearization` trở thành khai triển bậc nhất $f(\mathbf x+\boldsymbol\delta)\approx f(\mathbf x)+(\partial f/\partial\mathbf x)\,\boldsymbol\delta$. Trong :numref:`sec_mdl-multivariable_calculus`, ta lại viết gradient dưới dạng vector cột. Hai đại lượng đơn giản là chuyển vị của nhau,

<!--en:a2b3c086-->
và cuốn sách này sử dụng cả hai, mỗi dạng cho đúng vai trò của nó. Ma trận Jacobi của ánh xạ nhận giá trị vector có kích thước $m\times n$, mỗi đầu ra một hàng, để quy tắc dây chuyền ngay bên dưới ghép nhân gọn gàng mà không vướng dấu chuyển vị. Gradient của hàm vô hướng là vector cột $\nabla_{\mathbf x}f$, mang cùng kích thước với $\mathbf x$ để bộ tối ưu hóa có thể trừ trực tiếp. Trên mạng mở đầu mục của chúng ta, $\partial g/\partial\mathbf x=(2,\ 4)$ là ma trận Jacobi kích thước $1\times2$, còn $\nabla_{\mathbf x}g=(2,4)^\top$ là vector cột gradient.

<!--en:09191df4-->
Hàm vô hướng của một biến ma trận $\mathbf W\in\mathbb R^{p\times q}$ cần thêm một quy ước nữa. Ta định nghĩa gradient $\nabla_{\mathbf W}f$ là ma trận kích thước $p\times q$ có các phần tử $\partial f/\partial W_{ij}$, khớp đúng kích thước của $\mathbf W$. Khi đó khai triển bậc nhất có dạng

<!--en:6ed0c8ac-->
trong đó tích vô hướng $\langle\cdot,\cdot\rangle$ nhân từng phần tử tương ứng của hai ma trận cùng kích thước rồi cộng tất cả lại, hệt như tích vô hướng thông thường khi trải phẳng hai ma trận thành vector. Diễn đạt bằng lời, biến thiên bậc nhất của $f$ bằng tổng trên mọi phần tử của tích "độ nhạy nhân với độ dịch". Trong ví dụ mở đầu, $\nabla_{\mathbf W_1}g$ là ma trận kích thước $2\times2$ bằng $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$, và $\langle\nabla_{\mathbf W_1}g,\Delta\mathbf W_1\rangle=2\,\Delta W_{11}+2\,\Delta W_{12}$ thu lại đúng độ biến thiên ta đã tìm trước đó. Quy ước này đem lại một phép kiểm tra hợp lý duy nhất cho mọi công thức trong mục: gradient luôn có cùng kích thước với biến của nó. Nếu gradient suy ra không khớp kích thước biến, chắc chắn đã thiếu một phép chuyển vị.

<!--en:485f2187-->
Lấy đạo hàm thêm lần nữa sẽ xuất hiện ma trận Hesse. Bản thân trường gradient $\nabla f:\mathbb R^n\to\mathbb R^n$ là một ánh xạ nhận giá trị vector, và ma trận Jacobi của nó là ma trận các đạo hàm riêng cấp hai, tức ma trận Hesse $\mathbf H_f$ với các phần tử $[\mathbf H_f]_{ij}=\partial^2 f/\partial x_i\partial x_j$. Xét thật chặt chẽ thì $[\mathbf J_{\nabla f}]_{ij}=\partial^2 f/\partial x_j\partial x_i$ lấy hai đạo hàm theo thứ tự ngược lại, nhưng hai giá trị bằng nhau và $\mathbf H_f$ đối xứng bất cứ khi nào các đạo hàm riêng hỗn hợp liên tục (định lý Clairaut–Schwarz trong :numref:`sec_mdl-multivariable_calculus`).

<!--en:c2908534-->
## Quy tắc dây chuyền cho ma trận Jacobi

<!--en:97899d81-->
Một mạng nơ-ron là phép hợp của nhiều tầng. Trên đồ thị các biến vô hướng, quy tắc dây chuyền lấy tổng tích các đạo hàm trên mọi đường đi từ đầu vào tới đầu ra (:numref:`subsec_mdl-chain-rule-paths`). Khi các tầng là những ánh xạ nhận giá trị vector, tổng theo đường đi đó trở thành một tích ma trận.

<!--en:98da1538-->
### Phép hợp hàm dưới dạng tích ma trận

<!--en:58801f19-->
**Mệnh đề (quy tắc dây chuyền).** *Nếu $\mathbf f:\mathbb R^n\to\mathbb R^p$ khả vi tại $\mathbf x$ và $\mathbf g:\mathbb R^p\to\mathbb R^m$ khả vi tại $\mathbf f(\mathbf x)$, thì $\mathbf g\circ\mathbf f$ khả vi tại $\mathbf x$ và*

<!--en:70d285b2-->
**Chứng minh.** Đặt $\mathbf y=\mathbf f(\mathbf x)$, $\mathbf A=\mathbf
J_{\mathbf f}(\mathbf x)$ và $\mathbf B=\mathbf J_{\mathbf g}(\mathbf y)$. Ý tưởng chỉ đơn giản là thế mô hình tuyến tính của $\mathbf f$ vào mô hình tuyến tính của $\mathbf g$. Theo :eqref:`eq_mdl-jacobian-linearization`, $\mathbf f(\mathbf x+\boldsymbol\delta)=\mathbf y+\mathbf A\boldsymbol\delta
+o(\|\boldsymbol\delta\|)$. Gọi độ dịch chuyển đó là $\boldsymbol\eta=\mathbf A\boldsymbol\delta+o(\|\boldsymbol\delta\|)$ rồi đưa vào $\mathbf g$ ta được

<!--en:f9e388d4-->
Đẳng thức thứ hai dựa trên hai nhận xét. Thứ nhất, nhân phần dư bậc $o(\|\boldsymbol\delta\|)$ với ma trận cố định $\mathbf B$ vẫn giữ nó ở bậc $o(\|\boldsymbol\delta\|)$. Thứ hai, vì $\|\boldsymbol\eta\|\le\|\mathbf A\|\,\|\boldsymbol\delta\|+o(\|\boldsymbol\delta\|)$ bị chặn bởi một bội hằng của $\|\boldsymbol\delta\|$, nên phần dư $o(\|\boldsymbol\eta\|)$ sinh ra từ $\mathbf g$ cũng thuộc bậc $o(\|\boldsymbol\delta\|)$; đây là bước duy nhất không thuần túy đại số. Hệ số đi với $\boldsymbol\delta$ vì thế là một ma trận thỏa mãn :eqref:`eq_mdl-jacobian-linearization`, và nhờ tính duy nhất, nó chính là ma trận Jacobi của hàm hợp: $\mathbf J_{\mathbf g\circ\mathbf f}=\mathbf B\mathbf A$. $\blacksquare$

<!--en:45fafdb2-->
Nhìn vào từng phần tử riêng lẻ của tích sẽ thu lại công thức tổng theo đường đi vô hướng: $[\mathbf B\mathbf A]_{ik}=\sum_j (\partial g_i/\partial y_j)(\partial f_j/\partial x_k)$ lấy tổng, trên mọi biến trung gian $y_j$, của tích các đạo hàm dọc theo từng đường đi từ $x_k$ tới $g_i$.

<!--en:8b504874-->
### Ma trận Jacobi của một mạng nơ-ron

<!--en:68938a3f-->
Quay lại mạng mở đầu mục, ta có thể xem nó là phép hợp của ba ánh xạ: phép biến đổi affine $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$, hàm kích hoạt ReLU $\mathbf h=\boldsymbol\varphi(\mathbf a)$ và đầu ra tuyến tính $g=\mathbf w_2^\top\mathbf h$. Ánh xạ đầu tiên vốn đã là affine nên ma trận Jacobi của nó bằng $\mathbf W_1$; hệ số điều chỉnh chỉ tịnh tiến giá trị mà không làm đổi độ dốc. Hàm ReLU tác động độc lập lên từng phần tử, có hệ số góc bằng $1$ nơi $a_i>0$ và bằng $0$ nơi $a_i<0$, nên ma trận Jacobi của nó là ma trận đường chéo $\operatorname{diag}(\mathbf m)$ lập từ *mặt nạ* $\mathbf m$ chứa các hệ số góc đó. Cuối cùng, ánh xạ đầu ra có ma trận Jacobi là $\mathbf w_2^\top$. Tại $\mathbf x=(1,1)$, nơi $\mathbf a=(3,-2)$ và $\mathbf m=(1,0)$, quy tắc dây chuyền nhân ba nhân tử lại:

<!--en:1ead6a0f-->
Mặt nạ xóa phần tử thứ hai của $\mathbf w_2^\top$ về không, khiến hàng thứ hai của $\mathbf W_1$ không bao giờ chạm tới đầu ra: các trọng số của một nút ẩn không hoạt động không đóng góp gì vào đạo hàm (:numref:`fig_mdl-cal-relu-net-jacobian`). Vector hàng thu được $(2,4)$ khớp với biến thiên $2\delta_1+4\delta_2$ ở đầu mục. Tại một đầu vào khác, mặt nạ thay đổi kéo theo ma trận Jacobi thay đổi. Chẳng hạn tại $\mathbf x=(2,-3)$, tiền kích hoạt là $(-4,5)$, mặt nạ lật sang $(0,1)$ và $\mathbf J_g=(0,\ -1)\,\mathbf W_1=(-3,\ 1)$. Vì ReLU tuyến tính từng khúc, sai phân hữu hạn dọc theo mỗi trục tọa độ tái tạo chính xác tuyệt đối các phần tử này với mọi cỡ bước đủ nhỏ để giữ mặt nạ không đổi (bài tập :exref:`ex_mdl-matrix-calculus-relu-jacobian`).

<!--en:e51639d5-->
![Ma trận Jacobi của mạng ReLU 2-2-1 tại $\mathbf x=(1,1)$ là tích của ba ma trận. Tiền kích hoạt của nút ẩn thứ hai bằng $-2$, nên phần tử mặt nạ tương ứng bằng $0$ và hàng thứ hai của $\mathbf W_1$ không bao giờ truyền tới đầu ra: $\mathbf J_g=\mathbf w_2^\top\operatorname{diag}(1,0)\,\mathbf W_1=(2,\ 4)$.](../img/mdl-cal-relu-net-jacobian.svg)

<!--en:20bd6e44-->
Mọi perceptron đa tầng đều được lắp ghép từ đúng hai loại nhân tử ấy. Một tầng kết nối đầy đủ $\mathbf x\mapsto\mathbf W\mathbf x$ có ma trận Jacobi là $\mathbf W$. Một hàm kích hoạt theo từng phần tử $\boldsymbol\varphi(\mathbf x)=(\varphi(x_1),\ldots,\varphi(x_n))$ không trộn lẫn các tọa độ khác nhau, nên ma trận Jacobi của nó có dạng đường chéo: $\mathbf J_{\boldsymbol\varphi}(\mathbf x)=\operatorname{diag}\bigl(\varphi'(x_1),\ldots,\varphi'(x_n)\bigr)$. Công thức này giả định $\varphi$ khả vi tại mọi $x_i$; hàm ReLU không có đạo hàm tại $0$, nơi các framework gán một giá trị cố định theo quy ước (:numref:`sec_mdl-tangent-fails`). Một mạng có chiều sâu $K$ là phép hợp $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$, và việc lặp lại :eqref:`eq_mdl-jacobian-chain` biến đạo hàm của nó thành một tích duy nhất:

<!--en:407c25d6-->
trong đó mỗi nhân tử được tính tại đầu vào của chính tầng tương ứng. Với các tầng kết nối đầy đủ xen kẽ cùng hàm kích hoạt, tích này trở thành $\mathbf J=\operatorname{diag}(\boldsymbol\varphi_K')\,\mathbf W_K\cdots
\operatorname{diag}(\boldsymbol\varphi_1')\,\mathbf W_1$: các ma trận trọng số đan xen với những ma trận đường chéo. Vì nhân một vector với ma trận đường chéo chỉ đơn thuần co giãn từng phần tử, mỗi nhân tử kích hoạt chỉ tốn $O(n)$ phép toán thay vì $O(n^2)$.

<!--en:d9a0f71e-->
Bây giờ hãy định nghĩa mạng 2-2-1 bằng mã nguồn để tái sử dụng ở đoạn sau của mục, đồng thời đối chiếu tích $\mathbf w_2^\top\operatorname{diag}(\mathbf m)\mathbf W_1$ với gradient do vi phân tự động trả về.

<!--en:d7a68f3f-->
Cả hai dòng đều in ra $(2,4)$, đúng như kỳ vọng.

<!--en:2baa70c8-->
Tích :eqref:`eq_mdl-jacobian-product` cũng cho biết đạo hàm có thể phình to hay co nhỏ tới mức nào khi đi qua một mạng sâu. Khi mọi nhân tử đều là cùng một ma trận $\mathbf W$ (như trong mạng hồi tiếp áp dụng lặp lại một ma trận trọng số ở mọi bước, tạm bỏ qua hàm kích hoạt), tích rút gọn thành $\mathbf W^K$. Với ma trận chéo hóa được $\mathbf W=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$, ta có $\mathbf W^K=\mathbf V\boldsymbol\Lambda^K\mathbf V^{-1}$, nên khi $K$ lớn, chuẩn của nó tăng hoặc giảm theo $|\lambda_{\max}|^K$, với $\lambda_{\max}$ là trị riêng có mô-đun lớn nhất: $0.9^{50}\approx0.005$, trong khi $1.1^{50}\approx117$. Sự co giãn theo hàm mũ này chính là bài toán triệt tiêu và bùng nổ gradient trong mạng sâu và mạng hồi tiếp (:numref:`sec_numerical_stability`, :numref:`sec_bptt`). Hãy lưu ý rằng $|\lambda_{\max}|^K$ chỉ mô tả tốc độ dài hạn. Khi các vector riêng trong $\mathbf V$ lệch xa tính trực giao, tích có thể tăng lên qua nhiều bước trước khi suy giảm về sau (:numref:`subsec_mdl-transient-growth`), còn tích của những nhân tử khác nhau thì chịu sự chi phối của các giá trị suy biến thay vì trị riêng (:numref:`subsec_mdl-jacobian-products`).

<!--en:9b2e77ec-->
Tuy nhiên, hãy để ý một giới hạn quan trọng của :eqref:`eq_mdl-jacobian-product` đối với việc huấn luyện: công thức này cho đạo hàm theo *đầu vào*. Các ma trận trọng số $\mathbf W_k$ xuất hiện trong đó như những nhân tử cố định chứ chưa phải biến số, nên nó chưa cho ta biết đầu ra thay đổi thế nào khi trọng số thay đổi. Muốn tính gradient theo trọng số cần thêm một quy tắc nữa cho mỗi tầng, nội dung sẽ được :numref:`subsec_mdl-layer-vjp` suy ra và áp dụng lên chính mạng này.

<!--en:79443745-->
### Thứ tự nhân ma trận

<!--en:a3fdaf4e-->
Vì phép nhân ma trận có tính kết hợp, ta có thể đặt ngoặc cho tích :eqref:`eq_mdl-jacobian-product` theo bất kỳ thứ tự nào mà vẫn thu được đúng cùng một ma trận kết quả. Thế nhưng các cách đặt ngoặc khác nhau lại chênh lệch chi phí một trời một vực, theo hệ số tăng dần cùng độ rộng của mạng. Khi huấn luyện, ta cần gradient của hàm mất mát vô hướng $\ell$, nên chuỗi tích bắt đầu ở phía trái bằng một vector hàng: ma trận Jacobi kích thước $1\times h$ là $\mathbf u^\top=\partial\ell/\partial\mathbf h_K$ của mất mát theo đầu ra tầng cuối $\mathbf h_K$. Nhân từ trái sang giữ cho mọi kết quả trung gian luôn là vector hàng, nên mỗi bước đều chỉ là tích ma trận–vector. Ngược lại, nhân từ phải sang sẽ lập các tích ma trận–ma trận đắt đỏ suốt dọc chuỗi cho đến tận bước cuối cùng khi vector hàng mới nhập cuộc. Thứ tự rẻ chính là thứ tự giữ cho mọi bước đều là tích ma trận–vector.

<!--en:4106138b-->
Đếm nhanh số phép toán sẽ làm khoảng cách này hiện rõ. Hãy xét $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ với các kích thước lần lượt $1\times h$, $h\times h$, $h\times h$ và $h\times n$, chọn $h=n=1000$ và nhớ rằng nhân ma trận cỡ $p\times q$ với ma trận cỡ $q\times r$ tốn $pqr$ phép nhân. Nhân từ trái sang, ta thực hiện ba tích ma trận–vector với tổng cộng $h^2+h^2+hn=3\times10^6$ phép nhân. Nhân từ phải sang, việc lập $\mathbf J_2\mathbf J_1$ rồi $\mathbf J_3(\mathbf J_2\mathbf J_1)$ tốn $h^2n=10^9$ phép nhân cho mỗi bước, cộng thêm tích cuối cùng với $\mathbf u^\top$ tốn $hn=10^6$ phép nhân, tổng cộng lên tới $2.001\times10^9$ phép nhân. Ba triệu so với hai tỷ là chênh lệch khoảng $670$ lần, tức xấp xỉ $2h/3$ (:numref:`fig_mdl-cal-jacobian-chain-order`).

<!--en:c504c6ba-->
![Hai thứ tự nhân cho $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ với $h=n=1000$. Nhân từ trái sang giữ mọi kết quả trung gian là vector hàng cỡ $1\times h$ và mọi bước đều là tích ma trận–vector: tốn $3\times10^6$ phép nhân. Nhân từ phải sang biến hai bước đầu thành tích ma trận–ma trận, mỗi bước tốn $10^9$ phép nhân. Chính kích thước chứ không phải chiều sâu quyết định chi phí.](../img/mdl-cal-jacobian-chain-order.svg)

<!--en:c4f1a8a7-->
Hai thứ tự nhân này tương ứng với hai chiều di chuyển xuyên qua mạng. Nhân từ trái sang lan truyền độ nhạy của đầu ra ngược qua các tầng, với chi phí chỉ một tích ma trận–vector cho mỗi tầng. Nhân từ phải sang lại là thứ tự rẻ khi có một vector cột $\mathbf v$ đứng sẵn ở đầu bên phải chuỗi: nó lan truyền một hướng đầu vào đơn lẻ đi xuôi về trước và cho ra $\mathbf J\mathbf v$. Các thuật toán tự động hóa hai thứ tự nhân này chính là vi phân tự động chế độ ngược và chế độ xuôi (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:38e2c0b9-->
Phép đếm ở trên giả định các tầng có cùng độ rộng. Khi các nhân tử có kích thước biến thiên, chưa chắc thứ tự nhân một mạch từ đầu này sang đầu kia đã là tối ưu. Đối với một chuỗi thẳng, cách đặt ngoặc rẻ nhất có thể tìm bằng quy hoạch động (bài tập :exref:`ex_mdl-matrix-calculus-chain-order`); đối với đồ thị tính toán tổng quát, bài toán này là NP-đầy đủ :cite:`Naumann.2008`.

<!--en:0029658b-->
## Đạo hàm theo vector và ma trận

<!--en:3de79ba0-->
Huấn luyện một tầng mạng đòi hỏi gradient của hàm mất mát vô hướng theo cả vector lẫn ma trận: đầu vào, ma trận trọng số và hệ số điều chỉnh của tầng đó. Trong mục này, chúng ta suy dẫn mọi gradient cần thiết bằng một phương pháp duy nhất, tự động trả về từng kết quả đúng theo kích thước của biến tương ứng.

<!--en:43032a0d-->
### Phương pháp vi phân

<!--en:0fef6d9f-->
Ta viết $d\mathbf x$ cho nhiễu loạn nhỏ của biến và $df$ cho phần biến thiên kéo theo của $f$ tuyến tính theo $d\mathbf x$, tức đơn giản là số hạng $\mathbf J\boldsymbol\delta$ trong :eqref:`eq_mdl-jacobian-linearization` với $\boldsymbol\delta$ đổi tên thành $d\mathbf x$. Theo :eqref:`eq_mdl-jacobian-linearization` và :eqref:`eq_mdl-matrix-gradient`, phần tuyến tính này là tích vô hướng với gradient:

<!--en:039cd052-->
đúng cho cả biến vector ($\langle\mathbf a,\mathbf b\rangle=\mathbf a^\top\mathbf b$) lẫn biến ma trận. Ta có thể đọc :eqref:`eq_mdl-differential-rule` theo hai chiều. Khi đã biết gradient, đẳng thức cho biết $f$ phản ứng thế nào trước một dịch chuyển nhỏ. Khi cho trước $f$, đẳng thức cung cấp quy trình trực tiếp để tìm gradient: tính $df$ bằng các quy tắc lấy vi phân thông thường, sắp xếp lại về dạng $\langle\mathbf M,\,d\mathbf x\rangle$ rồi đọc ngay $\nabla f=\mathbf M$. Cách đọc này hoàn toàn không nhập nhằng vì một phiếm hàm tuyến tính theo $d\mathbf x$ chỉ có thể viết dưới dạng $\langle\mathbf M,d\mathbf x\rangle$ với duy nhất một ma trận $\mathbf M$: chọn $d\mathbf x$ là ma trận chỉ có đúng một số $1$ tại vị trí $(i,j)$ và bằng không ở mọi vị trí khác sẽ cô lập được $M_{ij}$.

<!--en:d7cf8408-->
Chỉ bốn quy tắc quen thuộc là đủ để tính $df$. Thứ nhất, toán tử vi phân có tính tuyến tính. Thứ hai, nó tuân theo quy tắc tích $d(\mathbf A\mathbf B)=d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$, vì khi khai triển $(\mathbf A+d\mathbf A)(\mathbf B+d\mathbf B)$ thì biểu thức chỉ khác $\mathbf A\mathbf B+d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$ ở số hạng bậc hai $d\mathbf A\,d\mathbf B$. Thứ ba, nó giao hoán với phép chuyển vị, $d(\mathbf A^\top)=(d\mathbf A)^\top$. Thứ tư, hàm vô hướng tác động lên từng phần tử tuân theo quy tắc dây chuyền vô hướng tại mỗi phần tử, $d\varphi(\mathbf X)=\varphi'(\mathbf X)\odot d\mathbf X$, trong đó $\odot$ ký hiệu phép nhân theo từng phần tử.

<!--en:4c3fabeb-->
Để sắp xếp $df$ về dạng $\langle\mathbf M,d\mathbf x\rangle$, ta chỉ cần thêm đúng một công cụ nữa. *Quy tắc chuyển vế* đưa nhân tử đứng cạnh $d\mathbf x$ sang vế bên kia của tích vô hướng:

<!--en:61e38222-->
suy thẳng từ tính chất hoán vị vòng quanh của vết ma trận, $\operatorname{tr}(\mathbf X\mathbf Y)=\operatorname{tr}(\mathbf Y\mathbf X)$: $\operatorname{tr}(\mathbf A^\top\mathbf B\mathbf C)=\operatorname{tr}\bigl((\mathbf B^\top\mathbf A)^\top\mathbf C\bigr)
=\operatorname{tr}(\mathbf C\mathbf A^\top\mathbf B)=\operatorname{tr}\bigl((\mathbf A\mathbf C^\top)^\top\mathbf B\bigr)$. Diễn đạt bằng lời, nhân tử đứng bên trái biến khi chuyển sang vế kia trở thành chuyển vị đứng ở bên trái, còn nhân tử đứng bên phải biến khi chuyển sang vế kia trở thành chuyển vị đứng ở bên phải. Nhân tử theo từng phần tử chuyển vế giữ nguyên không đổi, $\langle\mathbf A,\mathbf B\odot\mathbf C\rangle=\langle\mathbf A\odot\mathbf B,\mathbf C\rangle$, vì cả hai vế đều bằng $\sum_{ij}A_{ij}B_{ij}C_{ij}$.

<!--en:e93aad74-->
Hai trường hợp đơn giản nhất mỗi trường hợp chỉ mất một dòng. Với dạng tuyến tính, $d(\mathbf a^\top\mathbf x)=\mathbf a^\top d\mathbf x=\langle\mathbf a,d\mathbf x\rangle$, nên $\nabla_{\mathbf x}\,\mathbf a^\top\mathbf x=\mathbf a$. Với dạng toàn phương, quy tắc tích tác động vào cả hai bản sao của $\mathbf x$:

<!--en:5ebf0cf9-->
Ở đẳng thức thứ hai ta đã lấy chuyển vị của một ma trận kích thước $1\times1$: đại lượng $d\mathbf x^\top\mathbf A\mathbf x$ là số vô hướng nên bằng chính chuyển vị của nó là $\mathbf x^\top\mathbf A^\top d\mathbf x$. Đọc hệ số đi kèm cho ta $\nabla_{\mathbf x}\,\mathbf x^\top\mathbf A\mathbf x=(\mathbf A+\mathbf A^\top)\mathbf x$, rút gọn thành $2\mathbf A\mathbf x$ bất cứ khi nào $\mathbf A$ đối xứng.

<!--en:259581d6-->
Viết tường minh theo chỉ số đem lại con đường thứ hai. Tính trên từng tọa độ, cùng đạo hàm ấy là $\partial\bigl(\sum_{ij}x_iA_{ij}x_j\bigr)/\partial x_k=\sum_jA_{kj}x_j+\sum_ix_iA_{ik}$, thu lại đúng phần tử thứ $k$ của $(\mathbf A+\mathbf A^\top)\mathbf x$. Cách biến đổi theo chỉ số tuy dài hơn nhưng xóa sạch mọi nghi ngờ về dấu chuyển vị; :numref:`sec_backprop` sử dụng cách này để chứng minh quy tắc đạo hàm của tích ma trận.

<!--en:a9834374-->
Một cách kiểm tra hợp lý rất nhanh cho bất kỳ đồng nhất thức ma trận nào là đặt mọi ma trận về kích thước $1\times1$; khi ấy công thức bắt buộc phải thu về quy tắc vô hướng quen thuộc. Gradient dạng toàn phương của chúng ta vượt qua phép thử này vì $\frac{d}{dx}(ax^2)=2ax=(a+a)x$. *Phép kiểm tra $1\times1$* này bắt rất nhạy lỗi sai hệ số hoặc thiếu số hạng, nhưng lại mù trước lỗi chuyển vị và thứ tự nhân tử bởi các ma trận $1\times1$ luôn giao hoán và bằng chính chuyển vị của chúng. Quy tắc kích thước bắt được phần lớn lỗi chuyển vị, song đáng tiếc lại bó tay khi nhân tử là ma trận vuông, đúng cái bẫy ta đã cảnh báo ở đầu mục. Với nhân tử vuông, chỉ có kiểm tra số mới phát hiện được sai sót. Hãy lấy $\mathbf A=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ và $\mathbf x=(1,2)$. Khi đó $\mathbf x^\top\mathbf A\mathbf x=x_1x_2$, có gradient thực là $(x_2,x_1)=(2,1)$, bằng đúng $(\mathbf A+\mathbf A^\top)\mathbf x$. Phỏng đoán ngây thơ $2\mathbf A\mathbf x=(4,0)$ gợi ra từ công thức vô hướng $2ax$ vượt qua phép kiểm tra $1\times1$, có đúng kích thước nhưng vẫn sai.

<!--en:67c6a4bd-->
Phương pháp vi phân xử lý biến ma trận mà không tốn thêm công sức nào. Với hàm mất mát bình phương tối thiểu $\ell=\|\mathbf W\mathbf x-\mathbf y\|^2$ có phần dư $\mathbf r=\mathbf W\mathbf x-\mathbf y$, cho $\mathbf W$ biến thiên ta được $d\mathbf r=d\mathbf W\,\mathbf x$, rồi quy tắc chuyển vế đưa $\mathbf x$ sang phía bên kia: $d\ell=2\mathbf r^\top d\mathbf r=\langle 2\mathbf r,\ d\mathbf W\,\mathbf x\rangle
=\langle2\mathbf r\mathbf x^\top,\ d\mathbf W\rangle$. Do đó,

<!--en:714d5ea5-->
tức tích ngoài hạng một giữa phần dư và đầu vào, tự động mang đúng kích thước của $\mathbf W$. Ngược lại khi $\mathbf x$ biến thiên, $d\mathbf r=\mathbf W\,d\mathbf x$ và $\nabla_{\mathbf x}\ell=2\mathbf W^\top\mathbf r$. Trong cả hai trường hợp, gradient đều bằng hai lần phần dư nhân với chuyển vị của nhân tử nào đứng nhân với biến đang xét.

<!--en:8706aec4-->
### Quy tắc lan truyền ngược của một tầng

<!--en:fa1d68a4-->
Bên trong mạng nơ-ron, một tầng $\mathbf Y=\mathbf F(\mathbf X)$ là một mắt xích trong chuỗi tính toán dài kết thúc ở hàm mất mát vô hướng $\ell$. Dựng toàn bộ ma trận Jacobi của tầng là điều không tưởng: ma trận trọng số kích thước $1000\times1000$ áp dụng lên minibatch gồm $1000$ mẫu tạo ra $10^6$ đầu ra từ $10^6$ trọng số, nên ma trận Jacobi của đầu ra theo trọng số sẽ chứa tới $10^{12}$ phần tử. May mắn thay, lan truyền ngược cần ít hơn thế rất nhiều. Toàn bộ nhiệm vụ của một tầng chỉ là biến gradient của hàm mất mát theo đầu ra của nó thành gradient theo đầu vào và trọng số của nó. Theo ký hiệu ở :numref:`subsec_mdl-backpropagation`, ta viết $\bar{\mathbf Y}=\nabla_{\mathbf Y}\ell$ cho biến liên hợp của $\mathbf Y$, giờ đây là một ma trận có cùng kích thước với $\mathbf Y$ chứa đạo hàm toàn phần của mất mát theo từng phần tử của $\mathbf Y$.

<!--en:04dfef0b-->
**Mệnh đề (quy tắc lan truyền ngược của một tầng).** *Giả sử $\mathbf Y=\mathbf F(\mathbf X)$ khả vi tại $\mathbf X$ và $\ell$ là hàm vô hướng khả vi của $\mathbf Y$. Khi đó biến liên hợp $\bar{\mathbf X}$ của hàm hợp $\ell(\mathbf F(\mathbf X))$ là ma trận duy nhất thỏa mãn*

<!--en:601c1b10-->
*trong đó $d\mathbf Y$ là biến thiên bậc nhất của $\mathbf F$ gây ra bởi $d\mathbf X$.*

<!--en:4c2f99ea-->
**Chứng minh.** Theo quy tắc dây chuyền :eqref:`eq_mdl-jacobian-chain` (khi xem các ma trận như những vector trải phẳng), phần tuyến tính của hàm hợp bằng phần tuyến tính của $\ell$ tác động lên phần tuyến tính của $\mathbf F$: $d\ell=\langle\bar{\mathbf Y},d\mathbf Y\rangle$. Vì $d\mathbf Y$ tuyến tính theo $d\mathbf X$ nên $d\ell$ cũng vậy, nghĩa là nó biểu diễn được dưới dạng $\langle\mathbf M,d\mathbf X\rangle$ với duy nhất một ma trận $\mathbf M$. Theo :eqref:`eq_mdl-differential-rule`, $\mathbf M=\bar{\mathbf X}$. $\blacksquare$

<!--en:cafb61c0-->
Trong thực hành, vận dụng mệnh đề này quy trọn về áp dụng quy tắc chuyển vế. Với một tầng vector thỏa mãn $d\mathbf y=\mathbf J\,d\mathbf x$, ta có $\langle\bar{\mathbf y},\mathbf J\,d\mathbf x\rangle=\langle\mathbf J^\top\bar{\mathbf y},d\mathbf x\rangle$, suy ra $\bar{\mathbf x}=\mathbf J^\top\bar{\mathbf y}$: quy tắc lan truyền ngược của một tầng đơn giản là chuyển vị của ánh xạ tuyến tính hóa của nó. Phép chuyển vị của ánh xạ tuyến tính còn được gọi là toán tử liên hợp của nó, và tên gọi biến liên hợp cũng bắt nguồn từ đây. Nếu viết dưới dạng hàng $\bar{\mathbf x}^\top=\bar{\mathbf y}^\top\mathbf J$, đây chính là một bước của thứ tự nhân từ trái sang phải trong :eqref:`eq_mdl-jacobian-product`. Tích của một vector hàng với ma trận Jacobi được gọi là *tích vector–ma trận Jacobi*. Mệnh đề trên cho phép ta tính tích ấy cho cả biến ma trận mà không bao giờ phải lập ma trận Jacobi tường minh.

<!--en:0eaf380a-->
Đạo hàm xuất hiện thường xuyên nhất trong toàn bộ học sâu là đạo hàm của tích hai ma trận. Tùy theo ta xử lý cả minibatch hay một vector đơn lẻ, ma trận trọng số sẽ đứng bên phải hoặc bên trái dữ liệu, nên hãy suy ra đồng thời cả hai bố cục. Một minibatch $\mathbf X\in\mathbb R^{n\times d}$ với mỗi hàng là một mẫu (quy ước xuyên suốt các chương chính) nhân với ma trận trọng số $\mathbf W\in\mathbb R^{d\times q}$ tạo ra $\mathbf Y=\mathbf X\mathbf W$. Quy tắc tích cho $d\mathbf Y=d\mathbf X\,\mathbf W+\mathbf X\,d\mathbf W$, rồi quy tắc chuyển vế tách tích vô hướng thành hai số hạng ứng với hai biến: $\langle\bar{\mathbf Y},d\mathbf X\,\mathbf W\rangle+\langle\bar{\mathbf Y},\mathbf X\,d\mathbf W\rangle
=\langle\bar{\mathbf Y}\mathbf W^\top,d\mathbf X\rangle+\langle\mathbf X^\top\bar{\mathbf Y},d\mathbf W\rangle$. Đọc hai hệ số tương ứng cho ta

<!--en:7b52796b-->
Đối với một mẫu đơn lẻ viết thành vector cột, $\mathbf y=\mathbf W\mathbf x$, phép tính hệt như trên cho

<!--en:77b78cc0-->
khớp với khuôn mẫu của :eqref:`eq_mdl-lstsq-grad`: gradient theo trọng số là tích ngoài giữa biến liên hợp đầu ra và vector đầu vào. Hai bố cục đơn giản là chuyển vị của nhau. Nếu $\mathbf x_i^\top$ và $\bar{\mathbf y}_i^\top$ lần lượt là các hàng của $\mathbf X$ và $\bar{\mathbf Y}$, công thức theo minibatch $\mathbf X^\top\bar{\mathbf Y}=\sum_i\mathbf x_i\bar{\mathbf y}_i^\top$ cộng gộp đúng một tích ngoài như thế cho từng mẫu.

<!--en:7309c379-->
Do đó, lượt lan truyền ngược của một tầng tuyến tính gồm hai phép nhân ma trận, mỗi phép nhân có cùng quy mô như phép nhân ở lượt lan truyền xuôi: lượt xuôi tốn $ndq$ phép nhân còn lượt ngược tốn $2ndq$ phép nhân. Kiểm tra kích thước xác nhận ngay cả hai dấu chuyển vị: $\bar{\mathbf Y}\mathbf W^\top$ có kích thước $n\times d$ giống $\mathbf X$, còn $\mathbf X^\top\bar{\mathbf Y}$ có kích thước $d\times q$ giống $\mathbf W$. Quy tắc lan truyền ngược cho các phép toán ma trận phức tạp hơn (nghịch đảo, định thức và các phép phân rã ma trận) cũng suy ra từ chính phương pháp này :cite:`Giles.2008b`.

<!--en:b65c8f43-->
Thêm hai tầng nữa là hoàn chỉnh một perceptron đa tầng. Hàm kích hoạt theo từng phần tử $\mathbf Y=\boldsymbol\varphi(\mathbf X)$ có $d\mathbf Y=\varphi'(\mathbf X)\odot d\mathbf X$, nên chuyển $\varphi'(\mathbf X)$ sang vế bên kia của tích vô hướng cho $\bar{\mathbf X}=\varphi'(\mathbf X)\odot\bar{\mathbf Y}$, chính là ma trận Jacobi đường chéo lúc trước được áp trực tiếp như một mặt nạ. Phép cộng hệ số điều chỉnh $\mathbf y=\mathbf z+\mathbf b$ có $d\mathbf y=d\mathbf b$ nên $\bar{\mathbf b}=\bar{\mathbf y}$. Trên một minibatch, hệ số điều chỉnh được phát rộng qua các hàng theo $\mathbf Z=\mathbf X\mathbf W+\mathbf 1\mathbf b^\top$, vốn lại là một tích ma trận nữa nên cho $\bar{\mathbf b}=\bar{\mathbf Z}^\top\mathbf 1$, tức lấy tổng biến liên hợp trên tất cả các mẫu. Ba quy tắc cục bộ này là những viên gạch cơ sở để :numref:`sec_backprop` lắp ghép nên toàn bộ lượt lan truyền ngược của perceptron đa tầng.

<!--en:416a7444-->
Chúng cũng cho phép ta suy ra ngay ma trận gradient trọng số ở đầu mục. Chạy ngược mạng ở :numref:`fig_mdl-cal-relu-net-jacobian` xuất phát từ $\bar g=1$, lần lượt từng tầng tại $\mathbf x=(1,1)$:

<!--en:039dbbd0-->
1. Tầng đầu ra $g=\mathbf w_2^\top\mathbf h$ cho $\bar{\mathbf h}=\mathbf w_2=(2,-1)$ và $\bar{\mathbf w}_2=\mathbf h=(3,0)$.

<!--en:f0ee916a-->
2. Hàm ReLU cho $\bar{\mathbf a}=\mathbf m\odot\bar{\mathbf h}=(2,0)$, còn hệ số điều chỉnh cho $\bar{\mathbf b}=\bar{\mathbf a}=(2,0)$.

<!--en:032d0326-->
3. Ánh xạ affine $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$ cho $\bar{\mathbf W}_1=\bar{\mathbf a}\,\mathbf x^\top=\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$ và $\bar{\mathbf x}=\mathbf W_1^\top\bar{\mathbf a}=(2,4)$.

<!--en:f6f4346c-->
Hãy để ý rằng $\bar{\mathbf x}$ là chuyển vị của hàng ma trận Jacobi $(2,4)$ đã tìm trước đó, còn $\bar{\mathbf W}_1$ đúng là ma trận ta thu được ở đầu mục khi dịch nhẹ từng trọng số. Lấy đạo hàm của `g` theo $\mathbf W_1$, $\mathbf b$ và $\mathbf w_2$ bằng mã nguồn xác nhận cả ba mảng này.

<!--en:c07086a7-->
Cũng rất đáng lưu ý vị trí xuất hiện các số không. Nút ẩn đang tắt để lại ba chỗ bằng không: một hàng bằng 0 trong $\bar{\mathbf W}_1$, một phần tử bằng 0 trong $\bar{\mathbf b}$ và một phần tử bằng 0 trong $\bar{\mathbf w}_2$ (vì đầu ra $h_2=0$ của nó là nhân tử đi với $w_{2,2}$). Một bước huấn luyện trên đầu vào này giữ nguyên hoàn toàn cả bốn tham số gắn với nút ẩn đó.

<!--en:ab481cff-->
Chúng ta vẫn còn nợ bài kiểm tra số giúp bắt lỗi đặt sai chuyển vị trên nhân tử ma trận vuông. Một bài kiểm tra không bao giờ báo lỗi thì chẳng chứng minh được gì, nên ta thiết kế bài kiểm tra này để phơi bày sai lầm: mọi nhân tử dưới đây đều là ma trận vuông ngẫu nhiên (do đó bất đối xứng), và ta in từng công thức đúng đặt cạnh một phỏng đoán sai nghe rất hợp lý có cùng kích thước. Ta thử trên cả dạng toàn phương lẫn tích hai ma trận. Với tích hai ma trận, ta lấy đạo hàm đại lượng vô hướng $\langle\bar{\mathbf Y},\mathbf X\mathbf W\rangle$ ứng với $\bar{\mathbf Y}$ ngẫu nhiên; theo mệnh đề quy tắc ngược, gradient của đại lượng đó theo $\mathbf X$ và $\mathbf W$ chính là $\bar{\mathbf X}$ và $\bar{\mathbf W}$.

<!--en:74ac018c-->
Các công thức suy dẫn đúng đều in `True`, còn những phỏng đoán sai đều in `False`. Ở đây cách thiết kế phép thử còn quan trọng hơn cả kết quả in ra. Nếu dùng các nhân tử chữ nhật, chẳng hạn $\mathbf X$ kích thước $3\times4$ và $\mathbf W$ kích thước $4\times2$, hai phỏng đoán sai cho tích ma trận thậm chí còn không chạy nổi: đặt nhầm dấu chuyển vị sẽ kích hoạt lỗi lệch kích thước ngay trước khi so sánh bất kỳ con số nào, tức quy tắc kích thước đã tự làm tròn nhiệm vụ. Tương tự, nếu chọn $\mathbf A$ đối xứng thì phỏng đoán sai $2\mathbf A\mathbf x$ đã trùng khít với gradient thực và lọt lưới kiểm tra. Trường hợp hiểm hóc nhất chính là nhân tử vuông nhưng bất đối xứng, nên đó là dữ liệu mà phép kiểm tra số bắt buộc phải sinh ra.

<!--en:d0ceddc4-->
Quy tắc đạo hàm tích ma trận cũng xử lý nhẹ nhàng không kém các hàm mất mát mà cả hai nhân tử của tích đều là ẩn số, chẳng hạn mất mát phân rã ma trận $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ trong bài tập :exref:`ex_mdl-matrix-calculus-matmul-rules`. Trong mọi trường hợp, quy tắc lan truyền ngược đều lấy biến liên hợp truyền tới nhân với chuyển vị của bất cứ nhân tử nào đã nhân với biến đó ở lượt xuôi. Đồng thời hãy lưu ý những giá trị xuôi nào mỗi quy tắc đòi hỏi: $\mathbf X$ và $\mathbf W$ cho tích hai ma trận, $\varphi'(\mathbf X)$ cho hàm kích hoạt và không cần lưu gì cả cho hệ số điều chỉnh. Lượt lan truyền ngược bắt buộc phải giữ lại các giá trị trung gian ấy từ lượt xuôi, tạo nên chi phí bộ nhớ mà :numref:`sec_mdl-matrix-calculus-autodiff` đo lường trực tiếp.

<!--en:5acc5c1a-->
### Hàm softmax và mất mát entropy chéo

<!--en:d092ce06-->
Đạo hàm mà một bộ phân loại phải tính thường xuyên nhất là đạo hàm của hàm softmax hợp với mất mát entropy chéo. Hàm softmax biến vector điểm số $\mathbf z$, tức các *logit*, thành vector xác suất: đặt $S=\sum_k e^{z_k}$, ta có $p_i=e^{z_i}/S$. Cùng quy tắc đạo hàm thương từng cho ma trận Hesse của log-sum-exp ở :numref:`sec_mdl-multivariable_calculus` cho hai logit nay cho ta ma trận Jacobi của softmax với số lớp bất kỳ. Viết $\delta_{ij}=1$ nếu $i=j$ và $0$ nếu ngược lại,

<!--en:3d2707f7-->
Diễn đạt bằng lời, tăng logit thứ $i$ làm tăng $p_i$ với tốc độ $p_i(1-p_i)$ và làm giảm mọi xác suất khác $p_j$ với tốc độ $p_ip_j$. Kiểm tra nhanh, ta thấy $\mathbf J\mathbf 1=\mathbf p-\mathbf p(\mathbf p^\top\mathbf 1)=\mathbf 0$ vì tổng các xác suất bằng một. Đẳng thức này bắt buộc phải đúng, bởi cộng cùng một hằng số vào mọi logit giữ nguyên vector $\mathbf p$; hệ quả là ma trận Jacobi của softmax luôn suy biến.

<!--en:9bcc8f9a-->
Hãy để ý rằng $\mathbf J_{\operatorname{softmax}}$ còn đối xứng, một tính chất mà ma trận Jacobi bất kỳ không nhất thiết có. Lý do là thực chất nó chính là một ma trận Hesse: hàm softmax là gradient của hàm log-sum-exp $\operatorname{LSE}(\mathbf z)=\log\sum_k e^{z_k}$, ví dụ xuyên suốt chương này, bởi $\partial\operatorname{LSE}/\partial z_i=e^{z_i}/S=p_i$, mà ma trận Jacobi của gradient chính là ma trận Hesse. Điều :eqref:`eq_mdl-softmax-jacobian` bổ sung thêm so với công thức hai logit trước đây là một cách diễn giải thống kê rất sáng sủa cho ma trận này. Nó là ma trận hiệp phương sai của vector one-hot rút theo phân phối xác suất $\mathbf p$, nên với mọi $\mathbf z$ và mọi vector $\mathbf v$, dạng toàn phương $\mathbf v^\top\mathbf J\mathbf v=\sum_ip_iv_i^2-\bigl(\sum_ip_iv_i\bigr)^2$ chính là phương sai của các tọa độ trong $\mathbf v$ dưới phân phối $\mathbf p$. Vì phương sai không bao giờ âm, ma trận Hesse này bán xác định dương ở mọi nơi, chứng minh rằng hàm log-sum-exp là hàm lồi. Một vector hằng $\mathbf v$ có phương sai bằng không, một lần nữa khôi phục lại vector thuộc không gian hạt nhân $\mathbf 1$.

<!--en:a37d3975-->
Bây giờ hãy ghép hợp softmax với mất mát entropy chéo $\ell=-\sum_i y_i\log p_i$ đối chiếu với phân phối mục tiêu $\mathbf y$. Quy tắc dây chuyền nhân vector hàng $\partial\ell/\partial\mathbf p=(-y_i/p_i)_i$ với :eqref:`eq_mdl-softmax-jacobian`, và các biểu thức đại số triệt tiêu gọn đến ngoạn mục:

<!--en:d8179c49-->
Gradient theo các logit đơn giản bằng xác suất dự đoán trừ đi mục tiêu, công thức từng viết là $\hat{\mathbf y}-\mathbf y$ trong :numref:`subsec_softmax_and_derivatives`. Vì bước cuối chỉ dùng duy nhất điều kiện $\sum_iy_i=1$, kết quả này đúng cho mọi vector xác suất $\mathbf y$ chứ không riêng nhãn one-hot; nhờ đó kỹ thuật làm trơn nhãn và các nhãn đích chưng cất tri thức đều tuân theo đúng cùng một công thức. Nếu vector mục tiêu có tổng khác một, gradient trở thành $(\sum_iy_i)\,\mathbf p-\mathbf y$. Chẳng hạn tại $\mathbf z=(1,-0.5,2)$, ta có $\mathbf p=(0.254,\ 0.057,\ 0.690)$; khi lớp thứ hai là nhãn mục tiêu, gradient bằng $(0.254,\ -0.943,\ 0.690)$.

<!--en:14f97036-->
Trong thực tế, các thư viện gộp chung softmax và entropy chéo thành một phép toán nguyên thủy duy nhất nhằm đảm bảo ổn định số (:numref:`subsec_softmax-implementation-revisited`, :numref:`subsec_mdl-stable-softmax`). Dưới đây, chúng ta tính ma trận Jacobi của softmax tại $\mathbf z$ bằng vi phân tự động và in các trị riêng của nó, mà theo lập luận phương sai ở trên phải không âm và có một trị riêng bằng không. Tiếp đó ta lấy đạo hàm hàm mất mát gộp cho cả mục tiêu one-hot ở trên lẫn mục tiêu two-hot $\mathbf y=(1,1,0)$ có tổng các phần tử khác một.

<!--en:45ba0539-->
Các trị riêng thu được là $0$, $0.079$ và $0.378$: một giá trị bằng không ứng với hướng $\mathbf 1$ và hai giá trị dương. Với mục tiêu one-hot, gradient của mất mát gộp là $\mathbf p-\mathbf y=(0.2537,-0.9434,0.6897)$, khớp với phép tính tay của chúng ta. Tuy nhiên với mục tiêu two-hot, hàm trả về $(-0.4926,-0.8868,1.3793)$, tức bằng $2\mathbf p-\mathbf y$ chứ không phải $\mathbf p-\mathbf y$ in bên cạnh. Quy tắc "dự đoán trừ mục tiêu" là tính chất của những vector mục tiêu có tổng bằng một, không phải tính chất vô điều kiện của riêng hàm mất mát.

<!--en:2673f521-->
Ở đây chúng ta mới nhân tay chuỗi $\mathbf J_K\cdots\mathbf J_1$ cho một mạng ba tầng thẳng đơn giản. Trong thực tế, một chương trình phải xử lý những đồ thị tính toán rẽ nhánh và hợp nhánh tùy ý, giữ lại đúng các giá trị xuôi mà từng quy tắc ngược cần tới, đồng thời tính toàn bộ gradient với chi phí chỉ bằng một bội hằng nhỏ của một lần tính giá trị mạng bất kể mô hình có bao nhiêu tham số. Chương trình đó chính là vi phân tự động, chủ đề của :numref:`sec_mdl-matrix-calculus-autodiff`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:e9db935f-->
Ma trận Jacobi của ánh xạ $\mathbf f:\mathbb R^n\to\mathbb R^m$ là ma trận kích thước $m\times n$ biểu diễn xấp xỉ tuyến tính tốt nhất của nó, với các phần tử $[\mathbf J_{\mathbf f}]_{ij}=\partial f_i/\partial x_j$; cả gradient (một hàng duy nhất, viết dựng thành cột) lẫn ma trận Hesse (ma trận Jacobi của gradient) đều là trường hợp riêng của nó. Đạo hàm của mạng nơ-ron theo đầu vào là tích các ma trận Jacobi của từng tầng, $\mathbf J_K\cdots\mathbf J_1$, và thứ tự nhân quyết định chi phí: ba triệu so với hai tỷ phép nhân cho ba tầng có độ rộng $1000$. Quy tắc vi phân $df=\langle\nabla f,d\mathbf x\rangle$ giúp suy ra tự động mọi gradient mà một tầng cần tới đúng theo kích thước của biến tương ứng, bao gồm hai quy tắc ngược của tích ma trận $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ và $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$, cũng như sự rút gọn của hàm softmax ghép với entropy chéo về $\mathbf p-\mathbf y$. Dù quy tắc kích thước và phép kiểm tra $1\times1$ bắt được hầu hết sơ suất khi biến đổi tay, lỗi đặt nhầm dấu chuyển vị trên một nhân tử vuông vẫn lọt qua cả hai và đòi hỏi kiểm tra số trên ma trận bất đối xứng.

<!--en:2294243a-->
## Bài tập

<!--en:ccf39f10-->
1. **Ma trận Jacobi của mạng ReLU.** Xét $\mathbf g(\mathbf x)=\mathbf W_2\,\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ với $\mathbf W_1\in\mathbb R^{h\times n}$, $\mathbf b\in\mathbb R^h$, $\mathbf W_2\in\mathbb R^{m\times h}$ và hàm ReLU theo từng phần tử $\boldsymbol\varphi$. Giả sử không có tọa độ nào của vector tiền kích hoạt $\mathbf W_1\mathbf x+\mathbf b$ bằng không. Theo :eqref:`eq_mdl-jacobian-chain`, $\mathbf J_{\mathbf g}(\mathbf x)=\mathbf W_2\mathbf M(\mathbf x)\mathbf W_1$, trong đó ma trận đường chéo $\mathbf M(\mathbf x)$ nhận phần tử $1$ ứng với mỗi nút ẩn đang bật và $0$ ứng với mỗi nút ẩn đang tắt.
    1. Hãy chứng minh đẳng thức $\mathbf g(\mathbf x+\boldsymbol\delta)=\mathbf g(\mathbf x)+\mathbf J_{\mathbf g}(\mathbf x)\,\boldsymbol\delta$ đúng chính xác với mọi $\boldsymbol\delta$ đủ nhỏ, sao cho phần dư trong :eqref:`eq_mdl-jacobian-linearization` triệt tiêu đồng nhất. Với mạng 2-2-1 của mục này tại $\mathbf x=(1,1)$, hãy tìm giá trị $r$ lớn nhất để đẳng thức trên đúng với mọi $\boldsymbol\delta$ thỏa mãn $\|\boldsymbol\delta\|_\infty<r$. Khi $n=m=2$, ảnh của một đường tròn nhỏ qua $\mathbf g$ khác gì so với hình ảnh trong :numref:`fig_mdl-cal-jacobian-ellipse`?
    1. Giả sử có $k$ nút ẩn đang bật tại $\mathbf x$. Hãy chứng minh $\operatorname{rank}\mathbf J_{\mathbf g}(\mathbf x)\le k$. Khi $n=m=2$ và $k=1$, ảnh của một đường tròn nhỏ quanh $\mathbf x$ có hình dạng gì?
    1. Hãy mô tả tập hợp các đầu vào tại đó có ít nhất một tiền kích hoạt bằng không. Điều gì xảy ra với $\mathbf J_{\mathbf g}$ khi $\mathbf x$ băng qua tập hợp này?
   :exlabel:`ex_mdl-matrix-calculus-relu-jacobian`

<!--en:2d87440b-->
1. [code] **Thứ tự nhân chuỗi rẻ nhất.** ● Theo :eqref:`eq_mdl-jacobian-product`, ma trận Jacobi của chuỗi hợp gồm $K$ ánh xạ là $\mathbf J_K\cdots\mathbf J_1$ với $\mathbf J_k\in\mathbb R^{d_k\times d_{k-1}}$. Nhân ma trận cỡ $p\times q$ với ma trận cỡ $q\times r$ tốn $pqr$ phép nhân.
    1. Hãy viết chi phí của thứ tự xuôi (nhân từ bên phải sang) và của thứ tự ngược (nhân từ bên trái sang) theo các chiều $d_0,\ldots,d_K$. Hãy tính cả hai chi phí ứng với $(d_0,\ldots,d_4)=(1000,10,1000,10,1000)$, một ánh xạ có các tầng đan xen giữa rộng và hẹp, rồi so sánh với phép đếm trong bài cho chuỗi $(1\times h)(h\times h)(h\times h)(h\times n)$.
    1. Hãy viết thuật toán quy hoạch động trên các chuỗi con $\mathbf J_j\cdots\mathbf J_i$ để tìm cách đặt ngoặc rẻ nhất và chạy nó trên bộ kích thước ở ý (a). Thuật toán chọn thứ tự nào, và thứ tự đó rẻ hơn bao nhiêu lần so với phương án tốt hơn trong hai thứ tự ở ý (a)?
    1. Với đầu ra vô hướng $d_K=1$, hãy so sánh chi phí tối ưu với thứ tự ngược trên vài nghìn vector kích thước ngẫu nhiên, với $K$ nằm từ $2$ đến $6$ và mỗi chiều $d_0,\ldots,d_{K-1}$ rút đều từ $\{1,\ldots,10\}$. Hãy đặc trưng hóa những vector kích thước mà tại đó tồn tại một thứ tự khác rẻ hơn thứ tự ngược.
   :exlabel:`ex_mdl-matrix-calculus-chain-order`

<!--en:9ab95190-->
3. [code] **Quy tắc lan truyền ngược của tích hai ma trận.**
    1. Với $\mathbf Y=\mathbf X\mathbf W$, hãy suy ra :eqref:`eq_mdl-matmul-vjp` bằng phương pháp vi phân, rồi suy dẫn lại một lần nữa bằng chỉ số để xác nhận các dấu chuyển vị.
    1. Hãy kiểm chứng cả hai quy tắc bằng phép nhân vector–ma trận Jacobi `backward(head_grad)` trên $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ cùng biến liên hợp ngẫu nhiên $\bar{\mathbf Y}$. Hãy đếm số phép nhân của tích chiều xuôi và của hai tích chiều ngược.
    1. Với hàm mất mát phân rã ma trận $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ và phần dư $\mathbf R=\mathbf X-\mathbf U\mathbf V$, hãy kiểm tra bằng số hai công thức $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ và $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. Sau đó hãy viết bước bình phương tối thiểu luân phiên đặt một gradient bằng không khi giữ cố định nhân tử còn lại, và chỉ ra rằng mỗi bước quy về giải một hệ tuyến tính.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:099dd688-->
3. [code] **Quy tắc lan truyền ngược của tích hai ma trận.**
    1. Với $\mathbf Y=\mathbf X\mathbf W$, hãy suy ra :eqref:`eq_mdl-matmul-vjp` bằng phương pháp vi phân, rồi suy dẫn lại một lần nữa bằng chỉ số để xác nhận các dấu chuyển vị.
    1. Hãy kiểm chứng cả hai quy tắc bằng phép nhân vector–ma trận Jacobi `torch.func.vjp` trên $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ cùng biến liên hợp ngẫu nhiên $\bar{\mathbf Y}$. Hãy đếm số phép nhân của tích chiều xuôi và của hai tích chiều ngược.
    1. Với hàm mất mát phân rã ma trận $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ và phần dư $\mathbf R=\mathbf X-\mathbf U\mathbf V$, hãy kiểm tra bằng số hai công thức $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ và $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. Sau đó hãy viết bước bình phương tối thiểu luân phiên đặt một gradient bằng không khi giữ cố định nhân tử còn lại, và chỉ ra rằng mỗi bước quy về giải một hệ tuyến tính.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c364a51f-->
3. [code] **Quy tắc lan truyền ngược của tích hai ma trận.**
    1. Với $\mathbf Y=\mathbf X\mathbf W$, hãy suy ra :eqref:`eq_mdl-matmul-vjp` bằng phương pháp vi phân, rồi suy dẫn lại một lần nữa bằng chỉ số để xác nhận các dấu chuyển vị.
    1. Hãy kiểm chứng cả hai quy tắc bằng phép nhân vector–ma trận Jacobi `tape.gradient(..., output_gradients=...)` trên $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ cùng biến liên hợp ngẫu nhiên $\bar{\mathbf Y}$. Hãy đếm số phép nhân của tích chiều xuôi và của hai tích chiều ngược.
    1. Với hàm mất mát phân rã ma trận $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ và phần dư $\mathbf R=\mathbf X-\mathbf U\mathbf V$, hãy kiểm tra bằng số hai công thức $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ và $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. Sau đó hãy viết bước bình phương tối thiểu luân phiên đặt một gradient bằng không khi giữ cố định nhân tử còn lại, và chỉ ra rằng mỗi bước quy về giải một hệ tuyến tính.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c0ec462d-->
3. [code] **Quy tắc lan truyền ngược của tích hai ma trận.**
    1. Với $\mathbf Y=\mathbf X\mathbf W$, hãy suy ra :eqref:`eq_mdl-matmul-vjp` bằng phương pháp vi phân, rồi suy dẫn lại một lần nữa bằng chỉ số để xác nhận các dấu chuyển vị.
    1. Hãy kiểm chứng cả hai quy tắc bằng phép nhân vector–ma trận Jacobi `jax.vjp` trên $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ cùng biến liên hợp ngẫu nhiên $\bar{\mathbf Y}$. Hãy đếm số phép nhân của tích chiều xuôi và của hai tích chiều ngược.
    1. Với hàm mất mát phân rã ma trận $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ và phần dư $\mathbf R=\mathbf X-\mathbf U\mathbf V$, hãy kiểm tra bằng số hai công thức $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ và $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. Sau đó hãy viết bước bình phương tối thiểu luân phiên đặt một gradient bằng không khi giữ cố định nhân tử còn lại, và chỉ ra rằng mỗi bước quy về giải một hệ tuyến tính.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:871cc9b3-->
4. **Tích vector–ma trận Jacobi của softmax.** Một lượt lan truyền ngược không bao giờ dựng tường minh ma trận Jacobi của softmax :eqref:`eq_mdl-softmax-jacobian`. Nó ánh xạ trực tiếp biến liên hợp $\mathbf u=\bar{\mathbf p}$ của xác suất sang biến liên hợp $\bar{\mathbf z}=\mathbf J_{\operatorname{softmax}}^\top\mathbf u$ của logit.
    1. Hãy chứng minh $\mathbf J_{\operatorname{softmax}}^\top\mathbf u=\mathbf p\odot\bigl(\mathbf u-(\mathbf p^\top\mathbf u)\,\mathbf 1\bigr)$, trong đó $\odot$ là tích theo từng phần tử. Với $n$ lớp, hãy đếm số phép toán của công thức này và so sánh với việc dựng $\mathbf J_{\operatorname{softmax}}$ rồi nhân với $\mathbf u$.
    1. Cơ chế tự chú ý áp dụng softmax lên từng hàng của ma trận điểm số $\mathbf S$ kích thước $n\times n$ để tạo ra ma trận trọng số $\mathbf P$. Ma trận Jacobi của $\mathbf P$ theo $\mathbf S$ có tất cả bao nhiêu phần tử, và tối đa bao nhiêu phần tử trong số đó khác không? Với $n=4096$ token ở định dạng float32, hãy so sánh dung lượng bộ nhớ của toàn bộ ma trận Jacobi, của các phần tử khác không và của biến liên hợp theo $\mathbf S$ mà công thức ở ý (a) trả về khi áp dụng trên từng hàng.

<!--en:cefb1804-->
1. [code] **Ma trận Jacobi của chuẩn hóa theo tầng.** Chuẩn hóa theo tầng :cite:`Ba.Kiros.Hinton.2016` ánh xạ $\mathbf x\in\mathbb R^n$ sang $\hat{\mathbf x}=(\mathbf x-\mu\mathbf 1)/\sigma$ với $\mu=\frac1n\sum_ix_i$ và $\sigma^2=\frac1n\sum_i(x_i-\mu)^2>0$ (bỏ qua hệ số tỷ lệ học được và hằng số $\epsilon$).
    1. Bằng phương pháp vi phân, hãy chứng minh rằng $\mathbf J=\frac1\sigma\bigl(\mathbf I-\frac1n\mathbf 1\mathbf 1^\top-\frac1n\hat{\mathbf x}\hat{\mathbf x}^\top\bigr)$. *Gợi ý:* $d\mu=\frac1n\mathbf 1^\top d\mathbf x$ và $d\sigma=\frac1n\hat{\mathbf x}^\top d\mathbf x$.
    1. Hãy chứng minh $\mathbf 1$ và $\hat{\mathbf x}$ trực giao với nhau và $\|\hat{\mathbf x}\|^2=n$. Từ đó hãy kết luận rằng $\sigma\mathbf J$ là phép chiếu trực giao lên phần bù trực giao của $\operatorname{span}\{\mathbf 1,\hat{\mathbf x}\}$ và $\operatorname{rank}\mathbf J=n-2$ với $n\ge2$. Hai kiểu biến đổi nào của đầu vào mà LayerNorm không thể nhận thấy, và vì sao?
    1. Hãy kiểm tra công thức ở ý (a) cùng hai vector thuộc không gian hạt nhân bằng cách đối chiếu với ma trận Jacobi tính bởi vi phân tự động tại một vector ngẫu nhiên $\mathbf x\in\mathbb R^5$, đồng thời in các trị riêng của $\mathbf J$.

<!--en:d89dd310-->
1. **Gradient của log-định thức.** ● Một dòng chuẩn hóa :cite:`rezende2015variational` đưa vector ngẫu nhiên $\mathbf X$ đi qua các tầng khả nghịch. Xét một tầng $\mathbf Y=\mathbf g(\mathbf X)$, log-mật độ của $\mathbf Y$ tại $\mathbf g(\mathbf x)$ bằng $\log p_{\mathbf X}(\mathbf x)-\log|\det\mathbf J_{\mathbf g}(\mathbf x)|$ theo công thức đổi biến cho hàm mật độ. Với tầng tuyến tính $\mathbf x\mapsto\mathbf A\mathbf x$, số hạng hiệu chỉnh là $-\log|\det\mathbf A|$, nên quá trình huấn luyện hợp lý cực đại phải lấy đạo hàm của $\log|\det\mathbf A|$ theo $\mathbf A$.
    1. Hãy khai triển $\det(\mathbf I+t\mathbf M)$ tới bậc nhất theo $t$ và dùng đẳng thức $\det(\mathbf A+d\mathbf A)=\det\mathbf A\,\det(\mathbf I+\mathbf A^{-1}d\mathbf A)$ để suy ra công thức Jacobi $d\det\mathbf A=\det\mathbf A\,\operatorname{tr}(\mathbf A^{-1}d\mathbf A)$ cho ma trận khả nghịch $\mathbf A$. Kết hợp với :eqref:`eq_mdl-differential-rule`, hãy suy ra $\nabla_{\mathbf A}\log|\det\mathbf A|=\mathbf A^{-\top}$. Vì sao dấu của $\det\mathbf A$ không làm thay đổi kết quả?
    1. Hãy kiểm tra đồng nhất thức này trên một ma trận khả nghịch ngẫu nhiên cỡ $3\times3$ bằng sai phân trung tâm của `np.linalg.slogdet`.
    1. Chuẩn của gradient ứng xử ra sao khi $\mathbf A$ tiến gần tới một ma trận suy biến? Điều đó hàm ý gì đối với một tầng dòng có ma trận trọng số gần suy biến?

<!--en:7e8e86cf-->
1. **Gradient của chuẩn phổ.** ● Kỹ thuật chuẩn hóa phổ :cite:`Miyato.Kataoka.Koyama.ea.2018` chia mỗi ma trận trọng số $\mathbf W$ trong mạng cho giá trị suy biến lớn nhất $\sigma_1(\mathbf W)$ của nó, nên quá trình huấn luyện cần lấy đạo hàm của $\sigma_1$.
    1. Giả sử $\mathbf S$ là ma trận đối xứng thực có trị riêng bội đơn $\lambda$ cùng vector riêng đơn vị $\mathbf q$, và làm nhiễu nó thành $\mathbf S+t\mathbf E$ với $\mathbf E$ đối xứng. Công nhận rằng $\lambda(t)$ và $\mathbf q(t)$, xác định bởi $(\mathbf S+t\mathbf E)\mathbf q=\lambda\mathbf q$ và $\mathbf q^\top\mathbf q=1$, đều khả vi quanh $t=0$ (định lý hàm ẩn đảm bảo điều này nhờ $\lambda$ là nghiệm đơn). Hãy lấy đạo hàm cả hai phương trình tại $t=0$ để chứng minh định lý Hellmann–Feynman $\lambda'(0)=\mathbf q^\top\mathbf E\,\mathbf q$, rồi suy ra $\nabla_{\mathbf S}\lambda$ đối với tích vô hướng $\operatorname{tr}(\mathbf A^\top\mathbf B)$.
    1. Hãy áp dụng ý (a) cho $\sigma_1(\mathbf W)^2=\lambda_{\max}(\mathbf W^\top\mathbf W)$ để chứng minh $\nabla_{\mathbf W}\sigma_1=\mathbf u_1\mathbf v_1^\top$ khi $\sigma_1>0$ là giá trị suy biến đơn, trong đó $\mathbf u_1$ và $\mathbf v_1$ lần lượt là vector suy biến trái và phải ứng với giá trị suy biến lớn nhất. Vì sao cần điều kiện $\sigma_1>0$? Hãy xét $\mathbf W=\mathbf w\in\mathbb R^{n\times1}$ ở lân cận $\mathbf w=\mathbf 0$. Hãy kiểm tra công thức bằng sai phân trung tâm trên một ma trận ngẫu nhiên cỡ $5\times3$ trong NumPy.
    1. Hãy tính $\sigma_1(\mathbf I+t\operatorname{diag}(1,-1))$ với $t$ nhỏ mang cả hai dấu. Đại lượng $\sigma_1$ có khả vi tại ma trận đơn vị kích thước $2\times2$ hay không, và giả thiết nào ở ý (a) bị vi phạm tại đó?

    *Phỏng theo Alan Edelman và Steven G. Johnson, [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf), MIT 18.S096, IAP 2023, Bài toán 3.*

<!--en:37006531-->
[Thảo luận](https://d2l.discourse.group/t/36857)

<!--en:e1f80a3e-->
Giải tích ma trận<br>**ma trận Jacobi · quy tắc dây chuyền và thứ tự nhân · phương pháp vi phân · quy tắc ngược của tầng (VJP) · softmax và entropy chéo**

<!--en:d0f87d05-->
::: {.slide title="Từ các nút vô hướng đến các tầng vector và ma trận"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:96efe379-->
- **Mạng ReLU 2-2-1 tại $\mathbf{x} = (1, 1)^\top$:** $g(\mathbf{x}) = \mathbf{w}_2^\top\boldsymbol{\varphi}(\mathbf{W}_1\mathbf{x} + \mathbf{b})$ cho $\mathbf{a} = (3, -2)^\top$, $\mathbf{h} = (3, 0)^\top$ và $g = 6$.

<!--en:64181478-->
- **Ba kích thước đạo hàm khác nhau:** Ma trận Jacobi theo đầu vào $\partial g/\partial\mathbf{x} \in \mathbb{R}^{1 \times 2}$, gradient trọng số $\nabla_{\mathbf{W}_1}g \in \mathbb{R}^{2 \times 2}$ và ma trận Jacobi tầng ẩn $\partial\mathbf{h}/\partial\mathbf{x} \in \mathbb{R}^{2 \times 2}$.

<!--en:48cd7aad-->
- **Hiểm họa lỗi chuyển vị:** Thiếu dấu chuyển vị trên ma trận trọng số vuông không hề gây lỗi kích thước; phương pháp vi phân giúp ngăn chặn triệt để lỗi này.

<!--en:13c16d9b-->
::: {.slide title="Ma trận Jacobi: ánh xạ tuyến tính tốt nhất cho hàm vector"}

<!--en:d4577a42-->
[Định nghĩa và phần tử]{.kicker}

<!--en:ad547e4e-->
- **Tuyến tính hóa vector bậc nhất:** $\mathbf{f}(\mathbf{x} + \boldsymbol{\delta}) = \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}(\mathbf{x})\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$, trong đó $[\mathbf{J}_{\mathbf{f}}(\mathbf{x})]_{ij} = \frac{\partial f_i}{\partial x_j}(\mathbf{x}) \in \mathbb{R}^{m \times n}$.

<!--en:132eb3c0-->
- **Góc nhìn theo hàng và theo cột:** Hàng thứ $i$ là $\nabla f_i(\mathbf{x})^\top$; cột thứ $j$ là $\partial\mathbf{f}/\partial x_j$.

<!--en:d8265172-->
- **Ánh xạ cong $(x+\sin y, y+x^2/2)^\top$ tại $(0.5, 0.5)^\top$:** $\mathbf{J}_{\mathbf{f}} = \left(\begin{smallmatrix}1 & \cos 0.5 \\ 0.5 & 1\end{smallmatrix}\right)$.

<!--en:4642dbb5-->
::: {.slide title="Hình học của ma trận Jacobi: đường tròn biến thành hình elip"}

<!--en:7dff711d-->
[Biến dạng theo giá trị suy biến]{.kicker}

<!--en:1b9d1321-->
- **Biến dạng affine cục bộ:** Ở lân cận $\mathbf{x}_0 = (0.5, 0.5)^\top$, hàm $\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta})$ hành xử như phép biến đổi tuyến tính $\mathbf{f}(\mathbf{x}_0) + \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}$.

<!--en:d5894f06-->
- **Các giá trị suy biến quyết định độ dài bán trục:** Mọi ma trận đều biến đường tròn bán kính $r$ thành hình elip có hai bán trục $r\sigma_1$ và $r\sigma_2$, trong đó $\sigma_1 \approx 1.706$ và $\sigma_2 \approx 0.329$ là các giá trị suy biến của $\mathbf{J}(\mathbf{x}_0)$.

<!--en:fb9bbdf0-->
- **Độ lệch hội tụ bậc hai:** Tại bán kính $r = 0.35$, ảnh thực (màu xanh) lệch khỏi elip Jacobi (nét đứt màu cam) tối đa $0.061$; giảm một nửa bán kính xuống $r = 0.175$ làm khoảng lệch giảm bốn lần còn $0.015$.

<!--en:03a44dab-->
::: {.slide title="Kiểm chứng tốc độ suy giảm bậc hai của phần dư Jacobi"}

<!--en:7484a6ca-->
[Kiểm tra thực nghiệm]{.kicker}

<!--en:3f8fcdd9-->
Co nhỏ bước dịch $\boldsymbol{\delta}$ mười lần mỗi bước xác nhận rằng sai số xấp xỉ tuyến tính tương đối $\|\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta}) - \mathbf{f}(\mathbf{x}_0) - \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}\| / \|\boldsymbol{\delta}\|$ tiến về không tuyến tính theo $\|\boldsymbol{\delta}\|$:

<!--en:5c404f30-->
**Điều kiện đủ để có ma trận Jacobi:** Giống như ở §{sec_mdl-multivariable_calculus}, chỉ tồn tại các đạo hàm riêng là chưa đủ ($2xy/(x^2+y^2)$ tại $\mathbf{0}$ không có ma trận Jacobi); nếu mọi đạo hàm riêng $\partial f_i / \partial x_j$ đều **liên tục** quanh $\mathbf{x}$ thì $\mathbf{f}$ khả vi tại $\mathbf{x}$, và các ánh xạ trơn lớp $C^2$ có sai số bậc $O(\|\boldsymbol{\delta}\|^2)$.

<!--en:7ef510b6-->
::: {.slide title="Bố cục tử số so với mẫu số và quy tắc kích thước"}

<!--en:f2a77ed4-->
[Quy ước kích thước]{.kicker}

<!--en:3ec2624f-->
- **Ma trận Jacobi $\mathbf{J}_{\mathbf{f}} \in \mathbb{R}^{m \times n}$ (bố cục tử số):** Hợp nối trực tiếp qua tích $\mathbf{J}_{\mathbf{g}}\mathbf{J}_{\mathbf{f}}$ mà không cần chuyển vị.

<!--en:c94acb1a-->
- **Gradient $\nabla_{\mathbf{X}} f$ (bất biến vàng về kích thước):** Luôn khớp đúng kích thước của $\mathbf{X}$ (cột $\mathbb{R}^{n \times 1}$ hoặc ma trận $\mathbb{R}^{p \times q}$) thông qua $df = \langle \nabla_{\mathbf{X}} f, d\mathbf{X}\rangle$.

<!--en:0f5e69ed-->
- **Ma trận Hesse $\mathbf{H}_f = \mathbf{J}_{\nabla f} \in \mathbb{R}^{n \times n}$:** Ma trận Jacobi của ánh xạ gradient.

<!--en:9297b85f-->
::: {.slide title="Quy tắc dây chuyền cho ma trận Jacobi: phép nhân ma trận"}

<!--en:4bd86744-->
[Hợp của các ánh xạ]{.kicker}

<!--en:992e4c41-->
- **Quy tắc dây chuyền ma trận:** Nếu $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^p$ và $\mathbf{g} : \mathbb{R}^p \to \mathbb{R}^m$ khả vi, thì $\mathbf{J}_{\mathbf{g} \circ \mathbf{f}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}(\mathbf{f}(\mathbf{x}))\,\mathbf{J}_{\mathbf{f}}(\mathbf{x})$.

<!--en:7f494752-->
- **Chứng minh gọn trong ba dòng:** $\boldsymbol{\eta} = \mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|) \implies \mathbf{g}(\mathbf{y}+\boldsymbol{\eta}) = \mathbf{g}(\mathbf{y}) + \mathbf{B}\mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$.

<!--en:b168b3d1-->
- **Liên hệ với tổng theo đường đi:** $[\mathbf{B}\mathbf{A}]_{ik} = \sum_{j=1}^p \frac{\partial g_i}{\partial y_j}\frac{\partial f_j}{\partial x_k}$.

<!--en:12f6e8d1-->
::: {.slide title="Ma trận Jacobi của perceptron đa tầng"}

<!--en:1ab75ad2-->
[Các nhân tử theo tầng]{.kicker}

<!--en:f631a960-->
- **Ba tầng hợp nối trong mạng $\mathrm{ReLU}$ 2-2-1:**
  1. Tầng affine $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$ có ma trận Jacobi $\mathbf{J}_1 = \mathbf{W}_1$.
  2. Hàm $\mathrm{ReLU}$ theo từng phần tử $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$ tách rời các tọa độ, nên ma trận Jacobi của nó là ma trận đường chéo: $\mathbf{J}_2 = \operatorname{diag}(\mathbf{m})$ với mặt nạ chỉ báo $m_i = \mathbf{1}(a_i > 0)$.
  3. Tầng đầu ra $g = \mathbf{w}_2^\top \mathbf{h}$ có ma trận Jacobi dạng hàng kích thước $1 \times 2$ là $\mathbf{J}_3 = \mathbf{w}_2^\top$.

<!--en:25c61bfd-->
- **Tại $\mathbf{x} = (1, 1)^\top$ ($\mathbf{a} = (3, -2)^\top$, $\mathbf{m} = (1, 0)^\top$):** Tích ba ma trận cho kết quả $(2, 4)$:
  $$\mathbf{J}_g(\mathbf{x}) = \mathbf{w}_2^\top \operatorname{diag}(\mathbf{m})\,\mathbf{W}_1$$

<!--en:0fbfc3f8-->
::: {.slide title="Kiểm tra ma trận Jacobi của mạng 2-2-1 bằng mã"}

<!--en:0b41a912-->
[Kiểm chứng autograd]{.kicker}

<!--en:05c5b73e-->
Với mạng $K$ tầng $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$, áp dụng lặp quy tắc dây chuyền cho $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$, đan xen các ma trận trọng số $\mathbf{W}_k$ với những mặt nạ kích hoạt đường chéo chi phí $O(n)$ là $\operatorname{diag}(\boldsymbol{\varphi}_k')$:

<!--en:f64209b0-->
::: {.slide title="Tích ma trận Jacobi sâu: chuẩn triệt tiêu và bùng nổ"}

<!--en:5695923a-->
[Co giãn phổ]{.kicker}

<!--en:f992edef-->
- **Co giãn hàm mũ theo chiều sâu ($\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$):** Khi lặp lại cùng ma trận $\mathbf{W} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, lũy thừa $\mathbf{W}^K = \mathbf{V}\boldsymbol{\Lambda}^K\mathbf{V}^{-1}$ co giãn theo $|\lambda_{\max}|^K$.

<!--en:439bb8d8-->
- **Tại chiều sâu $K = 50$:** $|\lambda_{\max}| = 0.9 \implies 0.9^{50} \approx 0.005$ (triệt tiêu); $|\lambda_{\max}| = 1.1 \implies 1.1^{50} \approx 117$ (bùng nổ).

<!--en:89772c56-->
- **Gradient theo đầu vào so với theo trọng số:** $\mathbf{J}_K \cdots \mathbf{J}_1$ mới cho $\partial g/\partial\mathbf{x}$; huấn luyện mạng cần $\nabla_{\mathbf{W}_k}\ell$.

<!--en:72f7e9ca-->
::: {.slide title="Tính kết hợp và mức chênh chi phí 670×"}

<!--en:a688e324-->
[Thứ tự nhân]{.kicker}

<!--en:db9d17e9-->
- **Cùng một tích, khác cách đặt ngoặc:** Để lấy đạo hàm hàm mất mát vô hướng $\ell$, ta nhân vector hàng cỡ $1 \times h$ là $\mathbf{u}^\top = \partial\ell/\partial\mathbf{h}_3$ vào chuỗi $\mathbf{J}_3\mathbf{J}_2\mathbf{J}_1$ (với $h = n = 1000$).

<!--en:d649d55e-->
- **Từ trái sang phải (chế độ ngược / VJP):** $(((\mathbf{u}^\top \mathbf{J}_3)\mathbf{J}_2)\mathbf{J}_1)$ giữ mọi kết quả trung gian là vector hàng cỡ $1 \times h$: ba tích ma trận–vector chỉ tốn $h^2 + h^2 + hn = 3 \times 10^6$ phép nhân.

<!--en:a6cb1ef8-->
- **Từ phải sang trái (bẫy nhân ma trận–ma trận):** Lập $\mathbf{J}_2\mathbf{J}_1$ rồi $\mathbf{J}_3(\mathbf{J}_2\mathbf{J}_1)$ trước sẽ tốn $2h^2n + hn = 2.001 \times 10^9$ phép nhân, tức **chậm hơn $667\times$ ($2h/3$)**.

<!--en:764cda10-->
::: {.slide title="Phương pháp vi phân: một quy tắc thay thế cả bảng tra"}

<!--en:13e64b06-->
[Vi phân bậc nhất]{.kicker}

<!--en:324d75e8-->
- **Bước 1: khai triển $df$:** Áp dụng tính tuyến tính, quy tắc vi phân tích hai ma trận $d(\mathbf{A}\mathbf{B}) = (d\mathbf{A})\mathbf{B} + \mathbf{A}(d\mathbf{B})$, chuyển vị $d(\mathbf{A}^\top) = (d\mathbf{A})^\top$ và hàm theo từng phần tử $d\varphi(\mathbf{X}) = \varphi'(\mathbf{X})\odot d\mathbf{X}$.

<!--en:4a59db87-->
- **Bước 2: đưa về tích vô hướng chính tắc:** Sắp xếp lại thành $df = \langle \mathbf{M}, d\mathbf{X}\rangle = \operatorname{tr}(\mathbf{M}^\top d\mathbf{X})$ rồi đọc ngay $\nabla_{\mathbf{X}} f = \mathbf{M}$.

<!--en:47121926-->
::: {.slide title="Quy tắc chuyển vế qua vết để cô lập dX"}

<!--en:9b4b7f38-->
[Đại số liên hợp]{.kicker}

<!--en:4aef26e1-->
- **Tính chất hoán vị vòng quanh của vết ($\operatorname{tr}(\mathbf{U}\mathbf{V}) = \operatorname{tr}(\mathbf{V}\mathbf{U})$):**
  - Nhân tử bên trái: $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$.
  - Nhân tử bên phải: $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$.
  - Mặt nạ Hadamard: $\langle \mathbf{A}, \mathbf{B} \odot \mathbf{C}\rangle = \langle \mathbf{A} \odot \mathbf{B}, \mathbf{C}\rangle$.

<!--en:f450828a-->
::: {.slide title="Suy dẫn gradient dạng tuyến tính, toàn phương và bình phương tối thiểu"}

<!--en:e0bca90d-->
[Biến đổi minh họa]{.kicker}

<!--en:8808a9f1-->
- **1. Dạng tuyến tính $\mathbf{a}^\top\mathbf{x}$:** $df = \langle \mathbf{a}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{a}^\top\mathbf{x}) = \mathbf{a}$.

<!--en:a20088bb-->
- **2. Dạng toàn phương $\mathbf{x}^\top\mathbf{A}\mathbf{x}$:** $df = \langle (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{x}^\top\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ ($= 2\mathbf{A}\mathbf{x}$ chỉ khi $\mathbf{A} = \mathbf{A}^\top$).

<!--en:7c4f3b2d-->
- **3. Bình phương tối thiểu $\|\mathbf{W}\mathbf{x} - \mathbf{y}\|_2^2$:** $d\ell = \langle 2\mathbf{r}\mathbf{x}^\top, d\mathbf{W}\rangle \implies \nabla_{\mathbf{W}}\ell = 2(\mathbf{W}\mathbf{x} - \mathbf{y})\mathbf{x}^\top$.

<!--en:15c5760f-->
::: {.slide title="Kiểm tra hợp lý: kích thước, vô hướng 1×1 và phép thử bất đối xứng"}

<!--en:2bbfdc94-->
[Gỡ lỗi gradient ma trận]{.kicker}

<!--en:58ec089c-->
- **1. Kiểm tra kích thước:** Bắt được lỗi thiếu chuyển vị trên ma trận chữ nhật ($p \neq q$), nhưng bỏ lọt ma trận vuông ($p = q$).

<!--en:4d887d7a-->
- **2. Kiểm tra vô hướng $1 \times 1$:** Bắt được lỗi thiếu thừa số $2$ và nhầm dấu, nhưng bỏ lọt mọi phép chuyển vị.

<!--en:c7c6cd46-->
- **3. Kiểm tra số trên ma trận bất đối xứng:** Đối chiếu với autograd trên một ma trận vuông bất đối xứng ngẫu nhiên sẽ bắt được *mọi* lỗi.

<!--en:4c25d777-->
::: {.slide title="Quy tắc lan truyền ngược tổng quát (VJP) của một tầng"}

<!--en:03a307b1-->
[Biến liên hợp của tầng]{.kicker}

<!--en:9e452ada-->
- **Không cần tensor Jacobi $10^{12}$ phần tử:** Một tầng $\mathbf{Y} = \mathbf{F}(\mathbf{X})$ ánh xạ thẳng biến liên hợp từ tầng sau $\bar{\mathbf{Y}} = \nabla_{\mathbf{Y}}\ell$ sang $\bar{\mathbf{X}} = \nabla_{\mathbf{X}}\ell$.

<!--en:7e16b360-->
- **Đồng nhất thức đối ngẫu liên hợp:** $\bar{\mathbf{X}}$ là ma trận duy nhất thỏa mãn $\langle \bar{\mathbf{X}}, d\mathbf{X}\rangle = \langle \bar{\mathbf{Y}}, d\mathbf{Y}\rangle$ với mọi $d\mathbf{X}$.

<!--en:a3d8b867-->
- **Phép nhân VJP cho vector:** Khi $d\mathbf{y} = \mathbf{J}\,d\mathbf{x}$ thì $\bar{\mathbf{x}} = \mathbf{J}^\top\bar{\mathbf{y}}$.

<!--en:61c352a7-->
::: {.slide title="Quy tắc lan truyền ngược cho phép nhân ma trận theo batch"}

<!--en:7d71c639-->
[Phép toán cốt lõi của MLP]{.kicker}

<!--en:4748213d-->
- **Nhân ma trận theo batch ($\mathbf{Y} = \mathbf{X}\mathbf{W}$):** Biểu thức $\langle \bar{\mathbf{Y}}, (d\mathbf{X})\mathbf{W} + \mathbf{X}(d\mathbf{W})\rangle$ cho ngay $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$ và $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$.

<!--en:0cd524c4-->
- **Quy tắc theo từng phần tử và hệ số điều chỉnh:** $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X}) \implies \bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$; $\mathbf{Z} = \mathbf{Y} + \mathbf{1}\mathbf{b}^\top \implies \bar{\mathbf{b}} = \bar{\mathbf{Z}}^\top\mathbf{1}$.

<!--en:4ed495b8-->
::: {.slide title="Bắt lỗi chuyển vị trên ma trận vuông bằng mã nguồn"}

<!--en:1b718c47-->
[Kiểm chứng số]{.kicker}

<!--en:53ac6452-->
Ta có thể kiểm tra trực tiếp quy tắc lan truyền ngược của tích ma trận bằng cách lấy đạo hàm hàm thăm dò vô hướng $s = \langle \bar{\mathbf{Y}}, \mathbf{X}\mathbf{W}\rangle$ trên các ma trận **vuông bất đối xứng** ngẫu nhiên cỡ $3 \times 3$ đặt cạnh các lỗi chuyển vị dễ mắc có cùng kích thước:

<!--en:16ad2ee2-->
Mọi công thức suy dẫn đúng đều in `True`, trong khi mọi phỏng đoán sai nghe hợp lý (`2 A x`, `Ybar W` và `(X^T Ybar)^T`) đều in `False`. Hãy luôn kiểm tra các quy tắc lan truyền ngược tự viết trên ma trận bất đối xứng.

<!--en:9df08b40-->
::: {.slide title="Tính tay toàn bộ gradient trọng số của mạng 2-2-1"}

<!--en:94e42837-->
[Lượt quét trọn các tầng]{.kicker}

<!--en:fab30781-->
Áp dụng ngược ba quy tắc VJP cục bộ xuất phát từ $\bar{g} = 1$ tại $\mathbf{x} = (1, 1)^\top$ (nơi $\mathbf{a} = (3, -2)^\top$, mặt nạ $\mathbf{m} = (1, 0)^\top$, $\mathbf{h} = (3, 0)^\top$) cho ra toàn bộ gradient tham số của mạng 2-2-1:

<!--en:e6d335c1-->
1. **Tầng đầu ra $g = \mathbf{w}_2^\top\mathbf{h}$:** $\bar{\mathbf{h}} = \bar{g}\mathbf{w}_2 = (2, -1)^\top$ và $\bar{\mathbf{w}}_2 = \bar{g}\mathbf{h} = (3, 0)^\top$.

<!--en:aee07695-->
2. **$\mathrm{ReLU}$ và hệ số điều chỉnh $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$, $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$:** $\bar{\mathbf{a}} = \mathbf{m} \odot \bar{\mathbf{h}} = (2, 0)^\top$ và $\bar{\mathbf{b}} = \bar{\mathbf{a}} = (2, 0)^\top$.

<!--en:4bc45c8f-->
3. **Tầng tuyến tính đầu tiên:** $\bar{\mathbf{W}}_1 = \bar{\mathbf{a}}\mathbf{x}^\top$ $= \begin{pmatrix} 2 & 2 \\ 0 & 0 \end{pmatrix}$ và $\bar{\mathbf{x}} = \mathbf{W}_1^\top\bar{\mathbf{a}} = (2, 4)^\top$.

<!--en:dfa56fb2-->
::: {.slide title="Ma trận Jacobi của softmax và tính lồi của log-sum-exp"}

<!--en:c389af16-->
[Đạo hàm bộ phân loại]{.kicker}

<!--en:235473c4-->
- **Ma trận Jacobi của softmax:** Lấy đạo hàm $p_i = e^{z_i}/\sum_k e^{z_k}$ cho $\mathbf{J}_{\operatorname{softmax}}(\mathbf{z}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$, có vector thuộc không gian hạt nhân $\mathbf{1}$ do tính bất biến tịnh tiến.

<!--en:d23277f6-->
- **Chứng minh thống kê tính lồi của LSE:** Vì $\mathbf{p} = \nabla\operatorname{LSE}(\mathbf{z})$, ta có $\mathbf{v}^\top\mathbf{H}_{\operatorname{LSE}}\mathbf{v} = \operatorname{Var}_{I \sim \mathbf{p}}(v_I) \ge 0$ ở mọi nơi.

<!--en:a74927d0-->
::: {.slide title="Softmax kết hợp entropy chéo rút gọn về p − y"}

<!--en:09e7377e-->
[Gradient theo logit]{.kicker}

<!--en:4d9220bf-->
- **Triệt tiêu gọn $1/p_i$:** Nhân $\frac{\partial\ell}{\partial p_i} = -\frac{y_i}{p_i}$ vào $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ triệt tiêu hoàn toàn $p_i$ dưới mẫu số.

<!--en:6eaf1fbd-->
- **Công thức gradient theo logit:** $\nabla_{\mathbf{z}}\ell = \bigl(\sum_{i=1}^C y_i\bigr)\mathbf{p} - \mathbf{y}$, rút gọn thành $\mathbf{p} - \mathbf{y}$ bất cứ khi nào $\sum_{i=1}^C y_i = 1$.

<!--en:80eb705c-->
::: {.slide title="Kiểm chứng phổ softmax và bẫy nhãn mục tiêu two-hot"}

<!--en:f989df99-->
[Kiểm chứng bằng mã]{.kicker}

<!--en:513c7091-->
Tại vector logit $\mathbf{z} = (1, -0.5, 2)^\top$, ma trận Jacobi của softmax có một trị riêng bằng không (dọc theo $\mathbf{1}$) và hai trị riêng dương, trong khi nhãn mục tiêu two-hot chưa chuẩn hóa $\mathbf{y} = (1, 1, 0)^\top$ ($\sum_i y_i = 2$) có gradient là $2\mathbf{p} - \mathbf{y}$ thay vì $\mathbf{p} - \mathbf{y}$:

<!--en:43215298-->
::: {.slide title="Kiểm tra khái niệm: giải tích ma trận"}

<!--en:b6d9a92f-->
[Ôn tập và thực hành]{.kicker}

<!--en:712482ed-->
Hãy vận dụng phương pháp vi phân, quy tắc chuyển vế qua vết và quy tắc dây chuyền ma trận Jacobi để trả lời ba câu hỏi sau:

<!--en:dbe7b769-->
1. **Gradient phân rã ma trận:** Với hàm mất mát $\ell(\mathbf{U}, \mathbf{V}) = \tfrac{1}{2}\|\mathbf{U}\mathbf{V} - \mathbf{X}\|_F^2$ có phần dư $\mathbf{R} = \mathbf{U}\mathbf{V} - \mathbf{X} \in \mathbb{R}^{m \times n}$, $\mathbf{U} \in \mathbb{R}^{m \times r}$ và $\mathbf{V} \in \mathbb{R}^{r \times n}$, hãy dùng $d\ell = \langle \mathbf{R}, (d\mathbf{U})\mathbf{V} + \mathbf{U}(d\mathbf{V})\rangle$ để tìm $\nabla_{\mathbf{U}}\ell$ và $\nabla_{\mathbf{V}}\ell$.

<!--en:1e08faa9-->
2. **Độ phức tạp VJP của softmax:** Trong cơ chế tự chú ý trên $C$ lớp hoặc token, dựng tường minh $\mathbf{J}_{\operatorname{softmax}} \in \mathbb{R}^{C \times C}$ rồi nhân với $\mathbf{u}$ tốn $O(C^2)$ phép toán. Ta có thể tính $\mathbf{J}_{\operatorname{softmax}}^\top\mathbf{u} = (\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ nhanh đến mức nào mà không cần dựng $\mathbf{J}$?

<!--en:043b5c49-->
3. **Tham số của nút ReLU chết:** Trong mạng $\mathrm{ReLU}$ 2-2-1 tại $\mathbf{x} = (1, 1)^\top$, nút ẩn thứ 2 có tiền kích hoạt $a_2 = -2 < 0$. Những tham số nào của nút ẩn thứ 2 nhận gradient khác không trên mẫu này?

<!--en:557b98b6-->
**Đáp án:**

<!--en:bef67de6-->
1. Áp dụng quy tắc chuyển vế qua vết cho $d\ell = \langle \mathbf{R}\mathbf{V}^\top, d\mathbf{U}\rangle + \langle \mathbf{U}^\top\mathbf{R}, d\mathbf{V}\rangle$, suy ra $\nabla_{\mathbf{U}}\ell = \mathbf{R}\mathbf{V}^\top \in \mathbb{R}^{m \times r}$ và $\nabla_{\mathbf{V}}\ell = \mathbf{U}^\top\mathbf{R} \in \mathbb{R}^{r \times n}$ (cả hai đều khớp kích thước biến tương ứng).

<!--en:16ff99d8-->
2. Viết lại $(\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ $= \mathbf{p} \odot \bigl(\mathbf{u} - (\mathbf{p}^\top\mathbf{u})\mathbf{1}\bigr)$ chỉ cần một tích vô hướng $\mathbf{p}^\top\mathbf{u}$, một phép trừ phát rộng và một phép nhân theo từng phần tử: tốn **thời gian và bộ nhớ $O(C)$** thay vì $O(C^2)$.

<!--en:208a945b-->
3. **Không có tham số nào cả:** hàng thứ 2 của $\bar{\mathbf{W}}_1$ bằng $(0, 0)$, $\bar{b}_2 = 0$ (vì $m_2 = 0$) và $\bar{w}_{2,2} = h_2 = 0$. Nếu một nút $\mathrm{ReLU}$ luôn âm trên toàn bộ tập huấn luyện, hạ gradient sẽ không bao giờ cập nhật trọng số của nó ("nút $\mathrm{ReLU}$ chết").

<!--en:1f9deb9b-->
::: {.slide title="Tóm tắt: giải tích ma trận và quy tắc ngược của tầng"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:58d4cc85-->
| Phép toán / khái niệm | Công thức chiều xuôi | Ma trận Jacobi / quy tắc VJP ngược |

<!--en:0ba85676-->
| **Tuyến tính hóa ánh xạ vector** | $\mathbf{y} = \mathbf{f}(\mathbf{x}) : \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{f}(\mathbf{x}+\boldsymbol{\delta}) \approx \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}\boldsymbol{\delta}$, $[\mathbf{J}_{\mathbf{f}}]_{ij} = \frac{\partial f_i}{\partial x_j}$ |

<!--en:f36a3421-->
| **Quy tắc dây chuyền và thứ tự VJP** | $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$ | $\mathbf{u}^\top\mathbf{J} = ((\mathbf{u}^\top\mathbf{J}_K)\cdots)\mathbf{J}_1$ ($O(Kh^2)$ so với $O(Kh^3)$ khi nhân từ phải sang) |

<!--en:9008e8e7-->
| **Vi phân và quy tắc chuyển vế** | $df = \langle \nabla_{\mathbf{X}}f, d\mathbf{X}\rangle = \operatorname{tr}((\nabla_{\mathbf{X}}f)^\top d\mathbf{X})$ | $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$ $= \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$ |

<!--en:3c8a69e8-->
| **Dạng toàn phương** | $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$ | $\nabla_{\mathbf{x}} f = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ ($= 2\mathbf{A}\mathbf{x}$ khi và chỉ khi $\mathbf{A} = \mathbf{A}^\top$) |

<!--en:3b908d6a-->
| **Tầng tuyến tính theo batch** | $\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{1}\mathbf{b}^\top$ | $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$, $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$, $\bar{\mathbf{b}} = \bar{\mathbf{Y}}^\top\mathbf{1}$ |

<!--en:a29b74ac-->
| **Kích hoạt theo từng phần tử** | $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X})$ | $\bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$ (mặt nạ đường chéo trong $O(n)$ phép toán) |

<!--en:f93de165-->
| **Softmax và entropy chéo** | $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$, $\ell = -\mathbf{y}^\top\log\mathbf{p}$ | $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$; $\nabla_{\mathbf{z}}\ell = \mathbf{p} - \mathbf{y}$ (khi $\sum_i y_i = 1$) |
