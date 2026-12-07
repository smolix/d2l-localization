<!--en:5deb788f-->
# Phương trình Fokker–Planck và dòng xác suất

<!--en:723a8449-->
Mục trước đã mô phỏng quá trình Ornstein–Uhlenbeck, tức phương trình vi phân ngẫu nhiên $dX=-X\,dt+\sqrt2\,dW$ vừa kéo hạt về phía gốc tọa độ vừa đẩy hạt bằng các xung nhiễu. Mỗi lần chạy vẽ ra những quỹ đạo khác nhau và không một quỹ đạo đơn lẻ nào dự đoán trước được. Thế nhưng có một quy luật lặp lại y hệt từ lần chạy này sang lần chạy khác. Hãy thả một trăm nghìn hạt xuất phát từ $x=2$ rồi quan sát biểu đồ tần suất của chúng tại thời điểm $t=0.5$: ở mọi lần chạy, đó đều là cùng một đường cong hình chuông đặt tâm quanh $1.21$ với độ lệch chuẩn quanh $0.80$. Tính ngẫu nhiên của từng quỹ đạo riêng lẻ tự triệt tiêu khi lấy trung bình, và mật độ của cả đám mây dịch chuyển hoàn toàn tất định. Phương trình nào điều khiển sự dịch chuyển ấy?

<!--en:1a69af30-->
Adriaan Fokker và Max Planck đã viết ra phương trình đó cho các hạt chịu tác dụng đồng thời của một lực ổn định và những va chạm ngẫu nhiên :cite:`Fokker.1914,Planck.1917`, rồi Andrey Kolmogorov chứng minh rằng nó chi phối mật độ của mọi quá trình khuếch tán :cite:`Kolmogorov.1931`. Phương trình gồm hai số hạng: thành phần trôi cuốn mật độ đi theo dòng, còn nhiễu làm trơn mật độ. Bản thân tác động làm trơn ấy cũng viết lại được dưới dạng vận chuyển – một dòng chảy đưa xác suất từ nơi có mật độ cao sang nơi có mật độ thấp. Nhìn ở cấp độ hàm mật độ, nhiễu hành xử giống hệt như một trường vận tốc tất định.

<!--en:f2ff599e-->
Nhận xét này có ý nghĩa sống còn đối với các mô hình sinh. Mô hình khuếch tán sinh dữ liệu bằng cách chạy ngược một quá trình làm nhiễu. Không có ánh xạ điểm nào đưa được điểm cuối của một quỹ đạo nhiễu quay về đúng điểm xuất phát của nó, bởi vô số điểm đầu khác nhau đều có thể dẫn tới cùng một điểm cuối. Thế nhưng ta biết rõ mật độ của toàn bộ đám mây đã biến đổi ra sao, nên ta xây dựng được những quá trình có mật độ biến đổi theo chiều ngược lại. Một trong số đó là phương trình vi phân thường thu được bằng cách thay nhiễu bằng dòng chảy hướng ra ngoài; các hạt của nó có cùng biểu đồ tần suất với quá trình ngẫu nhiên tại mọi thời điểm. Quá trình kia vẫn là một quá trình ngẫu nhiên có khả năng biến nhiễu thành dữ liệu. Trong cả hai cách, trường trôi gốc và cường độ nhiễu là do ta tự chọn. Duy chỉ có một đại lượng không thể tùy chọn: hướng tăng mạnh nhất của logarit mật độ tại mọi vị trí và thời điểm.

<!--en:3fe6f6c5-->
Chúng ta kiểm nghiệm từng bước trên quá trình Ornstein–Uhlenbeck và trên một mật độ "dữ liệu" hai đỉnh mà hướng gradient logarit mật độ có sẵn công thức dạng đóng. Với dữ liệu thực tế thì hướng này chưa biết, và đó là câu hỏi ta để ngỏ cho mục sau. Ngay cả khi chi tiết biến đổi dần phai đi trong trí nhớ, có ba công thức cốt lõi cần giữ lại: phương trình Fokker–Planck :eqref:`eq_mdl-dyn-fokker-planck`, đồng nhất thức :eqref:`eq_mdl-dyn-diffusion-as-transport` biến số hạng làm trơn thành vận chuyển, và họ các quá trình đảo ngược thời gian :eqref:`eq_mdl-dyn-reverse-family`. Bạn đọc đã quen thuộc với định lý phân kỳ có thể lướt qua :numref:`sec_mdl-dyn-vector-calculus`, còn công thức hàm hợp lý cùng phép tính độ chệch ở cuối mục có thể để dành cho lần đọc thứ hai.

<!--en:3d4de2cc-->
## Từ quỹ đạo đến mật độ

<!--en:b8bb2d34-->
### Quỹ đạo và phân phối biên theo thời gian

<!--en:6373d13a-->
Mọi SDE xét trong mục này đều có dạng

<!--en:43f40f67-->
với trường trôi $\mathbf{f} : \mathbb{R}^d \times [0, T] \to \mathbb{R}^d$, biên độ nhiễu vô hướng $g(t)$, chuyển động Brown $d$ chiều $\mathbf W$ và điểm khởi tạo ngẫu nhiên $\mathbf{X}_0 \sim p_0$. Qua một bước thời gian ngắn, hạt dịch chuyển một lượng $\mathbf f\,dt$ cộng với một xung nhiễu Gauss độc lập có phương sai $g^2\,dt$ trên từng tọa độ.

<!--en:8acbd7ce-->
Mỗi thể hiện của chuyển động Brown sinh ra một quỹ đạo $\mathbf{X}_t$ khác nhau qua từng lần chạy. Đối tượng nghiên cứu của mục này lại là hàm mật độ $p_t(\mathbf{x})$ của biến ngẫu nhiên $\mathbf{X}_t$, gọi là **mật độ biên theo thời gian**. Đại lượng này lấy trung bình trên cả hai nguồn ngẫu nhiên – lần rút mẫu ban đầu $\mathbf{X}_0$ cùng nhiễu dọc đường đi – và chính phép lấy trung bình đó làm cho nó trở nên tất định.

<!--en:3aac8262-->
Quá trình ví dụ xuyên suốt của ta là quá trình Ornstein–Uhlenbeck (OU) ở :numref:`sec_mdl-ornstein-uhlenbeck`, $dX = -\theta X\,dt + g\,dW$. Khi xuất phát từ điểm cố định $X_0 = x_0$, phân phối biên của nó là hạt nhân Gauss mà ta viết dưới dạng

<!--en:6649c4d8-->
Xuyên suốt mục này ta chọn $\theta = 1$ và $g = \sqrt{2}$, sao cho phương sai bão hòa ở mức $g^2/(2\theta)=1$ và phân phối dừng là $\mathcal{N}(0, 1)$. Thành phần trôi kéo tâm đám mây dịch chuyển còn nhiễu làm đám mây trải rộng ra; phương trình Fokker–Planck sẽ biểu diễn cả hai tác động ấy thành các toán tử tác động lên $p_t$.

<!--en:24fd990a-->
### Mô phỏng mật độ biên

<!--en:a2355ded-->
Mục về SDE trước đó đã đối chiếu các mômen của đám mây hạt với công thức hạt nhân. Tại đây ta quan sát toàn bộ biểu đồ tần suất: $100{,}000$ hạt cùng xuất phát tại $x_0 = 2$ và chuyển động qua các bước Euler–Maruyama kích thước $\Delta t = 0.002$ (:numref:`sec_mdl-euler-maruyama`), rồi tại các mốc $t=0.1$, $0.5$ và $2$ ta vẽ đám mây hạt đè lên hàm mật độ Gauss chính xác.

<!--en:41271ca0-->
Ở cả ba thời điểm, biểu đồ tần suất đều ôm khít đường cong lý thuyết. Theo :eqref:`eq_mdl-dyn-ou-marginal`, các đường cong có kỳ vọng $2e^{-t}$ và độ lệch chuẩn $\sqrt{1-e^{-2t}}$; chúng được vẽ thẳng từ công thức giải tích chứ không phải khớp từ đám mây mẫu. Tại $t = 2$, kỳ vọng vẫn còn ở mức $2e^{-2}\approx0.27$, tức cách phân phối dừng $\mathcal{N}(0, 1)$ khoảng một phần tư độ lệch chuẩn: xóa nhòa ký ức về điểm xuất phát luôn cần thời gian. Đây mới chỉ là một lần chạy mô phỏng, nhưng ba đường cong mà nó khớp lại không chứa chút ngẫu nhiên nào. Lần chạy thứ hai sẽ khác ở từng quỹ đạo riêng lẻ nhưng vẫn khớp đúng ba đường cong ấy. Đã đến lúc tìm ra phương trình chi phối sự vận động của chúng.

<!--en:44670dc0-->
## Phương trình Fokker–Planck

<!--en:04849f06-->
Một quỹ đạo ngẫu nhiên đơn lẻ không khả vi theo thời gian, nhưng giá trị trung bình của một hàm trơn theo $\mathbf X_t$ lấy trên toàn bộ các quỹ đạo thì khả vi. Để chuyển một mệnh đề về kỳ vọng thành mệnh đề trực tiếp cho hàm mật độ, ta phải chuyển các toán tử đạo hàm từ hàm thử sang hàm mật độ, và việc đó cần đến ba công cụ giải tích trường trong $\mathbb R^d$.

<!--en:f6675c26-->
### Toán tử phân kỳ, toán tử Laplace và tích phân từng phần

<!--en:da7698ce-->
Cả ba công cụ đều được xây dựng từ toán tử gradient trong :numref:`sec_mdl-multivariable_calculus`, và mỗi công cụ đều mang một ý nghĩa vật lý trực quan mà ta sẽ dùng lại nhiều lần. Xét một trường vector trơn $\mathbf{u} : \mathbb{R}^d \to \mathbb{R}^d$ được hình dung như trường vận tốc của dòng chất lỏng, cùng một trường vô hướng trơn $\psi : \mathbb{R}^d \to \mathbb{R}$.

<!--en:c20c886b-->
**Toán tử phân kỳ.** Ta muốn biết lượng chất lỏng chảy thoát khỏi một hình hộp nhỏ trong một đơn vị thời gian. **Độ phân kỳ** của trường $\mathbf u$ là trường vô hướng

<!--en:ff5cd6fa-->
Đại lượng này đo tốc độ ròng mà chất lỏng chảy ra khỏi một hộp vô cùng bé bao quanh $\mathbf{x}$, chia cho thể tích của hộp đó: nhận dấu dương tại điểm nguồn phát và dấu âm tại điểm hút. Hai trường phẳng dưới đây minh họa rõ hai thái cực. Trường giãn nở $\mathbf u=(x_1,x_2)$ có $\nabla\cdot\mathbf u=1+1=2$, nên mọi hình hộp diện tích $A$ đều mất chất lỏng với tốc độ $2A$ bất kể đặt ở đâu. Ngược lại, trường quay $\mathbf u=(-x_2,x_1)$ có $\nabla\cdot\mathbf u=0+0=0$: chất lỏng chỉ luân chuyển vòng tròn và không hộp nào nhận thêm hay mất đi khối lượng. Như vậy độ phân kỳ bằng không hoàn toàn không có nghĩa trường vận tốc triệt tiêu. :numref:`fig_mdl-dyn-divergence-boxes` kiểm tra trực quan cả hai khẳng định trên cùng một hình hộp.

<!--en:8596b229-->
![Độ phân kỳ dưới góc nhìn lưu lượng ròng chảy ra trên hình hộp cạnh $0.5$ đặt tâm tại $(0.6,0.4)$. Mỗi mũi tên xanh là thành phần pháp tuyến của trường tại trung điểm từng cạnh, hướng ra ngoài hộp nếu chảy ra và hướng vào cạnh nếu chảy vào. (a) Với $\mathbf u=(x_1,x_2)$, chất lỏng đi vào qua cạnh trái và cạnh dưới rồi thoát ra qua cạnh phải và cạnh trên; lượng chảy ra vượt lượng chảy vào một mức bằng $2\times$ diện tích. (b) Với trường quay $\mathbf u=(-x_2,x_1)$, lượng chảy vào qua cạnh phải và cạnh dưới cân bằng đúng với lượng chảy ra qua hai cạnh kia.](../img/mdl-dyn-divergence-boxes.svg)

<!--en:9ab22b6a-->
Khi cộng gộp lưu lượng thoát ra của nhiều hộp nhỏ ghép sát nhau, thông lượng qua mọi mặt ngăn nội bộ tự triệt tiêu từng đôi một, chỉ để lại thông lượng đi qua biên ngoài cùng. Đó là nội dung của **định lý phân kỳ**: với miền bị chặn $\Omega$ có vector pháp tuyến đơn vị hướng ra ngoài $\mathbf{n}$,

<!--en:dc9fdda4-->
Tổng độ phân kỳ tích phân bên trong một miền bằng đúng lưu lượng ròng chảy thoát qua biên của miền đó. Trong không gian một chiều, đây chính là định lý cơ bản của giải tích, $\int_a^b u'(x)\,dx = u(b) - u(a)$. Ta công nhận định lý này không chứng minh; phép chứng minh có trong mọi giáo trình giải tích nhiều biến.

<!--en:9d08c5cb-->
**Toán tử Laplace.** Ta cần một thước đo so sánh giá trị hàm số tại một điểm với vùng lân cận quanh nó. **Toán tử Laplace** là độ phân kỳ của trường gradient (khi đứng trước một hàm số, ký hiệu $\Delta$ chỉ toán tử này chứ không phải số gia như trong $\Delta t$):

<!--en:5ef247a9-->
Toán tử này so sánh giá trị $\psi$ tại một điểm với trung bình của nó trên mặt cầu nhỏ bán kính $r$ bao quanh điểm đó: giá trị trung bình cầu bằng $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$, như bài tập :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging` sẽ chứng minh. Trong không gian một chiều với $\psi(x)=x^2$, "mặt cầu" chỉ gồm hai điểm $x\pm r$, trung bình bằng $\frac12\big((x-r)^2+(x+r)^2\big)=x^2+r^2$, và $\frac{r^2}{2}\psi''=r^2$, nên công thức trên đúng chính xác không có phần dư (tại $x=1$, $r=0.3$ giá trị trung bình là $1.09$). Vì vậy $\Delta \psi > 0$ có nghĩa là $\psi$ tại tâm nằm thấp hơn mức trung bình của lân cận quanh nó. Toán tử Laplace triệt tiêu cũng không kéo theo hàm số là hằng số: hàm yên ngựa $\psi=x_1^2-x_2^2$ có $\Delta \psi=2-2=0$ và bằng đúng trung bình của nó trên mọi đường tròn.

<!--en:d5f8ad32-->
**Tích phân từng phần.** Đây là dạng mở rộng $d$ chiều của quy tắc một chiều trong :numref:`subsec_mdl-integration-by-parts`, đóng vai trò công cụ chuyển đạo hàm từ thừa số này sang thừa số kia trong tích phân. Nếu $\psi$ và $\mathbf{u}$ trơn đồng thời tích $\psi\,\mathbf u$ suy giảm đủ nhanh ở vô cực (trong mục này, do $\psi$ triệt tiêu bên ngoài một tập bị chặn hoặc do cả hai thừa số có đuôi Gauss), thì

<!--en:46d98936-->
Đạo hàm chuyển từ $\mathbf u$ sang $\psi$ kèm theo một lần đổi dấu.

<!--en:0929cfd6-->
**Chứng minh.** Quy tắc đạo hàm của tích cho $\nabla \cdot (\psi \mathbf{u}) = \nabla \psi \cdot \mathbf{u} + \psi\, \nabla \cdot \mathbf{u}$. Lấy tích phân hai vế trên hình cầu bán kính $R$ rồi cho $R \to \infty$. Theo định lý phân kỳ, vế trái bằng thông lượng của $\psi\mathbf{u}$ đi qua mặt cầu bán kính $R$, đại lượng này tiến về không nhờ giả thiết suy giảm ở vô cực. $\blacksquare$

<!--en:9df5453d-->
Áp dụng công thức hai lần liên tiếp – lần đầu đặt $\mathbf{u} = \nabla p$ rồi lần sau hoán đổi vai trò hai hàm – sẽ chuyển trọn toán tử Laplace qua dấu tích phân và hai lần đổi dấu tự triệt tiêu nhau: $\int \psi\, \Delta p = -\int\nabla \psi\cdot\nabla p = \int p\, \Delta \psi$.

<!--en:a6416302-->
### Từ bổ đề Itô đến phương trình đạo hàm riêng

<!--en:5d25c5a3-->
Bây giờ ta thiết lập phương trình cho $p_t$. Xuyên suốt phép suy diễn, ta giả sử $\mathbf f$ khả vi liên tục theo $\mathbf x$ và liên tục theo $t$, hệ số $g$ liên tục, mật độ $p_t$ dương và trơn, đồng thời đạo hàm theo $t$ được phép đưa vào dưới dấu tích phân.

<!--en:00f83b33-->
Ý tưởng cốt lõi là khảo sát đám mây hạt thông qua các kỳ vọng. Nếu $\phi$ là một hàm gờ trơn bằng $1$ trên một hình hộp nhỏ và bằng $0$ bên ngoài một hình hộp lớn hơn chút ít, thì $\mathbb{E}[\phi(\mathbf{X}_t)]$ xấp xỉ xác suất rơi vào hộp nhỏ đó. Biết tốc độ biến thiên theo thời gian của mọi kỳ vọng như vậy sẽ xác định hoàn toàn quy luật biến thiên của hàm mật độ. Vì thế, hãy lấy một **hàm thử** trơn bất kỳ $\phi : \mathbb{R}^d \to \mathbb{R}$ triệt tiêu bên ngoài một tập bị chặn.

<!--en:f991ded3-->
Bổ đề Itô (:numref:`sec_mdl-ito-lemma`) là quy tắc dây chuyền dành cho các quỹ đạo SDE. Đối với $d\mathbf X=\mathbf f\,dt+\mathbf G\,d\mathbf W$, bổ đề cộng thêm vào quy tắc dây chuyền thông thường số hạng bậc hai $\tfrac12\sum_{ij}(\mathbf G\mathbf G^\top)_{ij}\,\partial_i\partial_j\phi$, bởi bình phương số gia Brown $(dW)^2$ có bậc độ lớn $dt$ chứ không tiêu biến bậc cao. Khi $\mathbf{G} = g(t)\, \mathbf I$, số hạng bổ chính đó rút gọn thành $\tfrac12 g^2$ nhân với toán tử Laplace của $\phi$:

<!--en:5a8063f0-->
Hàm thử biến thiên bởi hai phần: phần trôi gồm quy tắc dây chuyền cộng số hạng hiệu chỉnh Laplace, và phần nhiễu ngẫu nhiên. Bây giờ lấy kỳ vọng hai vế. Tích phân Itô của $g\nabla\phi$ có kỳ vọng bằng không vì mỗi số gia Brown độc lập với hàm dưới dấu tích phân tính tại đầu mút trái của bước đó (:numref:`sec_mdl-ito-integral`). Phần nhiễu triệt tiêu hoàn toàn:

<!--en:c8811a6f-->
Kỳ vọng của $\phi$ biến thiên với tốc độ bằng kỳ vọng của tốc độ tức thời mà bổ đề Itô cung cấp. Cả hai vế đều viết được thành tích phân theo mật độ biên. Biểu diễn $\mathbb{E}[\,\cdot\,] = \int (\cdot)\, p_t(\mathbf{x})\, d\mathbf{x}$ và đưa $d/dt$ vào dưới dấu tích phân, ta có

<!--en:890b0a15-->
Các đạo hàm ở vế phải hiện vẫn đang tác động lên $\phi$; ta chuyển chúng sang $p_t$ nhờ công thức tích phân từng phần :eqref:`eq_mdl-dyn-integration-by-parts`. Vì $\phi$ triệt tiêu bên ngoài một tập bị chặn nên không phát sinh số hạng biên nào và cũng không cần giả thiết suy giảm nào thêm cho $p_t$. Số hạng trôi cần chuyển một lần với $\psi=\phi$ và $\mathbf u=\mathbf fp_t$; số hạng khuếch tán cần chuyển hai lần nên dấu dương giữ nguyên:

<!--en:e9bb5405-->
Thay cả hai kết quả vào sẽ gộp đẳng thức về một tích phân duy nhất nhân với $\phi$:

<!--en:bcd9e346-->
Đẳng thức trên đúng với mọi hàm thử $\phi$. Biểu thức trong ngoặc vuông liên tục, mà một hàm liên tục có tích phân nhân với mọi hàm gờ đều bằng không thì bắt buộc phải đồng nhất bằng không tại mọi điểm (nếu hàm dương tại một điểm thì đặt hàm gờ tập trung quanh lân cận dương đó sẽ cho tích phân dương). Vậy biểu thức trong ngoặc triệt tiêu tại từng điểm, chứng tỏ $p_t$ nghiệm đúng **phương trình Fokker–Planck**, còn gọi là *phương trình tiến Kolmogorov*:

<!--en:438eb6f8-->
Số hạng thứ nhất là đóng góp của trường trôi, số hạng thứ hai là đóng góp của nhiễu. Đối với nhiễu ma trận tổng quát $\mathbf G\,d\mathbf W$, số hạng thứ hai chuyển thành $\tfrac12\sum_{ij}\partial_i\partial_j(a_{ij}p_t)$ với $\mathbf a=\mathbf G\mathbf G^\top$; bài tập :exref:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise` sẽ khảo sát những thay đổi kéo theo. :citet:`Risken.1996` tập hợp đầy đủ các biến thể phong phú của phương trình này trong vật lý.

<!--en:b359bd42-->
Phép suy diễn trên mới đi theo một chiều: mật độ biên của SDE là nghiệm của phương trình. Về sau ta cần cả chiều ngược lại – rằng một nghiệm xuất phát từ $p_0$ *chính là* mật độ biên của SDE – và muốn vậy phương trình đạo hàm riêng phải có nghiệm duy nhất. Tính duy nhất nghiệm được bảo đảm dưới những điều kiện rất nhẹ mà mọi trường trôi ta dùng đều thỏa mãn: $g>0$ và trường trôi thỏa mãn Lipschitz theo $\mathbf x$ đều theo $t$, nghĩa là hệ số góc theo $\mathbf x$ bị chặn bởi cùng một hằng số tại mọi $t$. Khi đó trong lớp các hàm mật độ xác suất có cùng phân phối ban đầu, nghiệm là duy nhất (:citet:`Bogachev.Krylov.Rockner.ea.2015` phát biểu các định lý chính xác). Ta sử dụng tính duy nhất này không chứng minh và sẽ nêu rõ mỗi khi viện dẫn.

<!--en:98c1c432-->
### Phương trình truyền nhiệt và ý nghĩa hai số hạng

<!--en:4ee8c4fe-->
Hãy tắt trường trôi đi. Khi ấy phương trình Fokker–Planck rút gọn thành **phương trình truyền nhiệt**:

<!--en:d1b88882-->
Mật độ dâng lên tại mọi nơi nó nằm thấp hơn trung bình lân cận xung quanh. Trước khi nêu kết quả tổng quát, ta hãy kiểm tra ngay tại một điểm cụ thể. Chọn $g=1$, $d=1$ và $p_t=\mathcal N(0,t)$, tức phân phối của chuyển động Brown xuất phát từ điểm $0$. Với $p=e^{-x^2/(2t)}/\sqrt{2\pi t}$, tính đạo hàm trực tiếp cho $\partial_tp=p\,\big(\tfrac{x^2}{2t^2}-\tfrac1{2t}\big)$ và $\partial_{xx}p=p\,\big(\tfrac{x^2}{t^2}-\tfrac1t\big)$. Tại $x=0$, $t=1$: ta có $p=0.399$, $\partial_tp=-0.1995$ và $\tfrac12\partial_{xx}p=-0.1995$. Đỉnh chuông hạ thấp xuống với tốc độ khớp đúng dự đoán của toán tử Laplace.

<!--en:b30f59aa-->
Tổng quát hơn, phân phối Gauss $\mathcal N(\mathbf m,v_t\mathbf I)$ nghiệm đúng phương trình truyền nhiệt khi phương sai tăng theo quy luật $v_t=v_0+g^2t$ nếu $g$ là hằng số, hoặc $v_t=v_0+\int_0^tg(\tau)^2\,d\tau$ nếu $g$ thay đổi theo thời gian. Đây chính là quy luật phương sai $\textrm{Var}(W_t)=t$ của chuyển động Brown. Quá trình chỉ thuần túy có nhiễu lập thành họ *bùng nổ phương sai* trong :numref:`sec_mdl-why-randomness`, được các mô hình khuếch tán sử dụng với lịch $g(t)$ tăng dần.

<!--en:2959e017-->
Bây giờ hãy đọc ý nghĩa vật lý của từng số hạng trong :eqref:`eq_mdl-dyn-fokker-planck`. Số hạng thứ nhất, $-\nabla \cdot (\mathbf{f} p)$, là *tải vận* (đối lưu): nó làm giảm mật độ tại mọi nơi trường trôi cuốn khối lượng ra khỏi hộp nhỏ nhiều hơn lượng đưa vào. Số hạng thứ hai, $\tfrac12 g^2 \Delta p$, là *khuếch tán*: nó nâng mật độ lên ở vùng trũng thấp hơn trung bình lân cận và san thấp mật độ xuống ở vùng đỉnh cao hơn lân cận. Đó chính là số hạng hiệu chỉnh Itô $(dW)^2 = dt$ khi nhìn ở cấp độ hàm mật độ.

<!--en:8212a5d8-->
### Nghiệm Gauss của phương trình OU

<!--en:d37b718d-->
Đối với quá trình OU, ta đã biết trước đáp số dưới dạng đóng, nhờ đó có thể kiểm tra phương trình đạo hàm riêng trên cả một họ nghiệm. Với $f(x) = -\theta x$ trong một chiều, :eqref:`eq_mdl-dyn-fokker-planck` viết thành

<!--en:9f2dd602-->
Ẩn số của một phương trình đạo hàm riêng là toàn bộ hàm hai biến nên hiếm khi giải được bằng tay. Ở đây ta gặp may: đối với mật độ dạng Gauss, toàn bộ phương trình đạo hàm riêng rút gọn hoàn toàn về hai phương trình vi phân thường cho kỳ vọng và phương sai.

<!--en:cf23432a-->
**Mệnh đề (nghiệm Gauss của phương trình OU).** *Giả sử $p(x, t) = \mathcal{N}(x; m(t), v(t))$ là hàm mật độ Gauss có kỳ vọng khả vi $m(t)$ và phương sai $v(t) > 0$. Khi đó $p$ nghiệm đúng phương trình Fokker–Planck của quá trình OU khi và chỉ khi*

<!--en:4ad842c0-->
**Chứng minh.** Đối với mật độ Gauss, $\partial_x p = -\frac{x - m}{v}\, p$. Lấy đạo hàm trực tiếp biến mỗi vế của phương trình đạo hàm riêng thành tích giữa $p$ và một tam thức bậc hai theo $(x - m)$:

<!--en:5e319ad4-->
trong khi ở vế phải, tách $x = (x - m) + m$ trong số hạng trôi cho ta

<!--en:4996f511-->
Ba hàm $1, (x - m), (x - m)^2$ độc lập tuyến tính, nên hai vế bằng nhau với mọi $x$ khi và chỉ khi từng hệ số tương ứng bằng nhau: $\dot{m} = -\theta m$ từ số hạng bậc nhất và $\dot{v} = g^2 - 2\theta v$ từ số hạng bậc hai (hệ số tự do lặp lại đúng phương trình thứ hai). $\blacksquare$

<!--en:95cbf5a7-->
Kỳ vọng tắt dần theo hàm mũ còn phương sai hồi phục dần về mức cân bằng $g^2/(2\theta)$. Giải hai ODE trên từ điều kiện đầu $m(0)=m_0$, $v(0)=v_0$ thu được

<!--en:751a0016-->
Khi xuất phát từ một điểm cố định ứng với $v_0=0$, biểu thức này trùng khít với hạt nhân :eqref:`eq_mdl-dyn-ou-marginal` tại mọi $t>0$, xác nhận mật độ chuyển tiếp ở :numref:`sec_mdl-ornstein-uhlenbeck` nghiệm đúng phương trình Fokker–Planck.

<!--en:2db35c03-->
Điểm bất động $\dot m = \dot v = 0$ ứng với $m = 0$, $v = g^2/(2\theta)$: phân phối Gauss dừng chính là trạng thái dừng $\partial_t p = 0$ của phương trình đạo hàm riêng (bài tập :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density` tìm trực tiếp nghiệm dừng này mà không cần giả sử trước dạng Gauss). Đặt $\theta = 0$ khôi phục lại quy luật $\dot v = g^2$ của phương trình truyền nhiệt.

<!--en:28a8b1f4-->
Sự may mắn trên có nguyên nhân rõ ràng và cũng có giới hạn. Vì trường trôi tuyến tính nên phân phối Gauss bảo toàn dạng Gauss và hai mômen đầu tiên tự khép kín thành một hệ phương trình độc lập. Ngược lại, với trường trôi giếng đôi phi tuyến $f(x)=x-x^3$ trong cùng bài tập trên, phương trình cho $\mathbb{E}[X^2]$ kéo theo $\mathbb{E}[X^4]$, phương trình cho $\mathbb{E}[X^4]$ lại kéo theo $\mathbb{E}[X^6]$, tạo thành chuỗi vô tận không bao giờ khép kín.

<!--en:2dfe2d3a-->
### Tính tuyến tính và phân phối hỗn hợp

<!--en:c6f01e8a-->
Dữ liệu thực tế cũng không có dạng Gauss đơn lẻ, nên ta cần một họ mật độ giàu cấu trúc hơn mà vẫn theo dõi được tường minh dưới dạng đóng. Dưới trường trôi tuyến tính, hỗn hợp các phân phối Gauss đáp ứng trọn vẹn yêu cầu đó. Mật độ "dữ liệu" xuyên suốt các thí nghiệm của ta là

<!--en:c2cc3da6-->
gồm hai đỉnh tách biệt rõ có độ lệch chuẩn $0.5$. Rút một mẫu từ $p_0$ tương đương chọn ngẫu nhiên một thành phần $\mathcal N(\mu_k,v_k)$ rồi lấy mẫu một điểm từ thành phần đó. Theo hạt nhân :eqref:`eq_mdl-dyn-ou-marginal`, biến $X_t$ bằng $\alpha_tX_0$ cộng với một biến độc lập tuân theo $\mathcal N(0,\sigma_t^2)$. Khi biết trước chỉ số thành phần, biến đó là tổng của hai biến Gauss độc lập nên có kỳ vọng $\alpha_t\mu_k$ và phương sai $\alpha_t^2v_k+\sigma_t^2$; lấy trung bình theo thành phần cho ta mật độ biên chính là hỗn hợp của các thành phần đã tiến hóa theo thời gian. Với $\theta=1$ và $g=\sqrt2$, đó là hỗn hợp của hai nhánh $\mathcal N\big(\pm2e^{-t},\,1-0.75\,e^{-2t}\big)$, viết được dưới dạng đóng tại mọi thời điểm.

<!--en:ee4190d7-->
Cùng kết luận đó cũng đọc ra trực tiếp từ tính tuyến tính theo $p$ của phương trình Fokker–Planck. Tổ hợp hỗn hợp $w_1p^{(1)}_t+w_2p^{(2)}_t$ của hai nghiệm hiển nhiên cũng là một nghiệm, và nhờ tính duy nhất nêu ngay sau :eqref:`eq_mdl-dyn-fokker-planck`, nó bắt buộc phải là mật độ biên ứng với phân phối khởi đầu hỗn hợp. Dưới động lực OU, từng thành phần Gauss độc lập tuân theo hệ ODE mômen :eqref:`eq_mdl-dyn-moment-odes` của riêng mình.

<!--en:884adef6-->
Mọi thí nghiệm từ đây trở đi đều dùng mật độ biên hỗn hợp này, nên ta định nghĩa hàm một lần duy nhất kèm theo hàm phân phối tích lũy (CDF) và bộ lấy mẫu tương ứng. Các tham số được truyền tường minh để phần bài tập có thể thay đổi linh hoạt.

<!--en:37e79d75-->
Khi đã lập trình xong biểu thức dạng đóng, ta có thể thế thẳng nó vào phương trình đạo hàm riêng để kiểm chứng số. Cả hai vế được tính trên lưới không gian tại các mốc $t=0.25$, $1$ và $3$, trong đó $\partial_t$ xấp xỉ bằng sai phân trung tâm theo thời gian còn các đạo hàm theo $x$ tính qua `np.gradient`. Sai phân hữu hạn luôn để lại phần dư cắt cụt ngay cả trên nghiệm chính xác, nên ô mã chạy trên hai lưới không gian với lưới sau mịn gấp đôi lưới trước: sai số cắt cụt của các lược đồ bậc hai này bắt buộc phải giảm đi bốn lần.

<!--en:edc9233c-->
Phần dư đo được nhỏ hơn $\partial_tp$ từ ba đến năm bậc độ lớn ở mọi thời điểm ($4\times10^{-6}$ so với $0.44$ tại $t=0.25$; tại $t=3$ mật độ gần như đã dừng hẳn mà $10^{-6}$ vẫn nhỏ hơn nhiều so với $3\times10^{-3}$), đồng thời lưới mịn gấp đôi chia phần dư đi đúng bốn lần ở cả ba mốc thời gian. Phần còn lại thuần túy là sai số cắt cụt rời rạc. Phép chứng minh lý thuyết vốn không cần tới bước kiểm tra số này, nhưng đoạn mã giúp phòng ngừa mọi sơ suất lập trình trong hàm nền tảng mà tất cả thí nghiệm về sau dựa vào.

<!--en:132c8017-->
## Hàm điểm

<!--en:5e1bb060-->
Số hạng làm trơn của phương trình Fokker–Planck hóa ra chính là một phép vận chuyển ẩn mình, và trường vận tốc của phép vận chuyển đó được xây dựng từ một trường duy nhất là gradient của $\log p_t$. Đồng nhất thức $\nabla p=p\,\nabla\log p$ đưa trường này vào bên trong toán tử Laplace (:numref:`sec_mdl-continuity-equation`). Mọi cấu trúc về sau đều cần đến trường này, nên ta khảo sát nó trước tiên với phân phối hỗn hợp làm ví dụ chủ đạo.

<!--en:1479a3a8-->
### Định nghĩa và ý nghĩa hình học

<!--en:f3caede8-->
Câu hỏi đặt ra là xuất phát từ điểm $\mathbf x$, hướng nào dẫn tới những vùng có mật độ cao hơn nhanh nhất. **Hàm điểm** của mật độ $p_t$ trả lời câu hỏi đó:

<!--en:3709530f-->
Hàm điểm là một trường vector trên không gian dữ liệu luôn hướng lên dốc theo logarit mật độ. Toán tử gradient ở đây lấy theo biến đầu vào $\mathbf{x}$ chứ không phải theo tham số của mô hình; :numref:`sec_mdl-fisher-divergence` đã giới thiệu hàm điểm theo dữ liệu này và đối chiếu nó với hàm điểm theo tham số của ước lượng hợp lý cực đại.

<!--en:ca846ffe-->
Độ dài của vector $\mathbf s_t$ bằng tốc độ tăng của $\log p_t$, tức $\|\nabla p_t\|/p_t$. Vì thế nó nhận giá trị lớn tại những nơi mật độ nhỏ nhưng đang biến thiên mạnh – như ở vùng đuôi xa và trong thung lũng ngăn giữa các đỉnh – chứ không phải tại nơi mật độ đạt giá trị lớn. Hàm điểm triệt tiêu tại các điểm tới hạn của $p_t$: các đỉnh cực đại, cực tiểu và điểm yên ngựa, vốn phân biệt được nhờ đạo hàm bậc tiếp theo của nó.

<!--en:25857132-->
Trước hết xét phân phối Gauss. Với $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf I)$, logarit mật độ bằng $-\|\mathbf{x} - \boldsymbol{\mu}\|^2 / (2v) + \textrm{const}$, suy ra

<!--en:e101fcf5-->
Đây là chiếc lò xo tuyến tính trong :numref:`sec_mdl-fisher-divergence`: nó luôn kéo hạt hướng về tâm trung bình và càng cứng hơn khi phương sai càng nhỏ. Với $\mu=0$, $v=0.25$ và $x=1$, giá trị hàm điểm bằng $-4$, mạnh gấp bốn lần lực kéo ở phương sai đơn vị. Đối với ma trận hiệp phương sai tổng quát, lực lò xo có dạng $-\boldsymbol\Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu})$. :numref:`fig_mdl-dyn-score-field` minh họa trường hàm điểm của một mật độ hai đỉnh trong không gian hai chiều.

<!--en:106c121a-->
![Hàm điểm $\mathbf{s}(\mathbf{x})=\nabla\log p(\mathbf{x})$ của hỗn hợp Gauss hai thành phần vẽ đè lên các đường đồng mức mật độ. Các mũi tên chỉ hướng leo dốc và triệt tiêu tại các điểm tới hạn; hai chấm cam đánh dấu hai đỉnh, còn điểm đối xứng ở giữa là một không điểm khác mang độ cong trái dấu. Mũi tên có độ dài thực $\|\nabla p\|/p$ nhưng được cắt trần ở mức $4$ tại vùng đuôi xa nơi độ lớn tăng không bị chặn; mũi tên rất ngắn quanh hai đỉnh và điểm yên ngựa.](../img/mdl-dyn-score-field.svg)

<!--en:7e1f7b00-->
### Hàm điểm của hỗn hợp Gauss

<!--en:1b9bcac3-->
Mật độ dữ liệu thí nghiệm của ta là một phân phối hỗn hợp, nên ta cần biểu thức hàm điểm của nó ở dạng vừa dễ tính vừa dễ đọc ý nghĩa. Với $p(x) = \sum_k w_k\, N_k(x)$ có các trọng số $w_k$ và thành phần $N_k(x)=\mathcal{N}(x; \mu_k, v_k)$, lấy đạo hàm trực tiếp $\log p$ cho ta:

<!--en:21d566ba-->
Hàm điểm của hỗn hợp là trung bình có trọng số của các lò xo thành phần. Trọng số $r_k(x)$ là *xác suất thành phần hậu nghiệm* của nhánh thứ $k$ – xác suất hậu nghiệm để một điểm quan sát tại $x$ sinh ra từ nhánh đó, giống như ở :numref:`sec_mdl-fisher-divergence`. Với hai thành phần có trọng số bằng nhau, kỳ vọng $\pm\mu$ và cùng phương sai $v_0$, các xác suất hậu nghiệm rút gọn thành hàm logistic theo $x$ và hàm điểm có dạng đóng gọn gàng:

<!--en:d031ed00-->
Ở gần từng đỉnh, hàm $\tanh \to \pm 1$ nên hàm điểm tiệm cận lò xo cục bộ $-(x \mp \mu)/v_0$. Với hỗn hợp xuyên suốt chương có $\mu=2$ và $v_0=0.25$, biểu thức là $s_0(x)=8\tanh(8x)-4x$. Tại $x = 0$, hàm điểm triệt tiêu – tạo thành điểm tới hạn thứ ba – và tăng khỏi mức không với hệ số góc

<!--en:3abfdc56-->
Hệ số góc dương có nghĩa $x=0$ là điểm cực tiểu của hàm mật độ, đóng vai trò điểm đẩy của dòng leo dốc $\dot x=s_0(x)$. Phân phối hỗn hợp có đúng hai đỉnh khi và chỉ khi $\mu^2>v_0$; còn khi $\mu^2\le v_0$ hai đỉnh chập lại làm một (bài tập :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`).

<!--en:636765c7-->
Trong mã nguồn, ta lập trình công thức tổng quát :eqref:`eq_mdl-dyn-mixture-score` kèm hàm softmax ổn định số cho các xác suất hậu nghiệm, vì các thí nghiệm về sau cần hàm điểm của $p_t$ tại mọi thời điểm. Dạng công thức tanh, vị trí các không điểm và hệ số góc $60$ được dùng làm phép kiểm tra đối chiếu cho bản lập trình.

<!--en:79b9e352-->
Các phép kiểm tra đều khớp hoàn toàn: hai công thức trùng nhau tới ngưỡng chính xác máy, còn các không điểm cùng hệ số góc nằm đúng nơi đã tính giải tích. Đồ thị cho thấy rõ thêm nơi hàm điểm đạt biên độ lớn: ngay trong thung lũng giữa hai đỉnh – nơi mật độ gần bằng số không nhưng logarit mật độ leo dốc dựng đứng về phía hai đỉnh – và ở hai vùng đuôi xa.

<!--en:c59094b0-->
## Phương trình liên tục và ODE dòng xác suất

<!--en:b301868d-->
Phương trình Fokker–Planck mô tả các hạt chuyển động ngẫu nhiên. Vậy quy luật nào chi phối các hạt chuyển động tất định? Hóa ra hai quy luật ấy trùng khít làm một ngay khi biểu diễn tác động của nhiễu dưới dạng một trường vận tốc.

<!--en:5434c366-->
### Bảo toàn xác suất

<!--en:d5af3bd9-->
Hãy tạm quên nhiễu đi trong giây lát. Giả sử mọi hạt đều chuyển động theo trường vận tốc $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$. Khi đó mật độ $q_t$ của chúng tuân theo phương trình đạo hàm riêng nào? Xác suất không tự sinh ra và cũng không tự mất đi, nên khối lượng xác suất nằm trong một miền cố định $\Omega$ chỉ có thể thay đổi do chảy qua biên của miền. Các hạt đi xuyên qua một mảnh diện tích nhỏ trên biên với tốc độ bằng tích giữa mật độ và vận tốc. Ta gọi mật độ thông lượng này là **dòng mật độ xác suất**, $\mathbf j=q\,\mathbf u$: tại mỗi điểm, nó cho biết tốc độ xác suất đi qua một đơn vị diện tích mặt chắn đặt tại đó. Phương trình cân bằng khối lượng của miền là

<!--en:1d6af6d8-->
trong đó định lý phân kỳ :eqref:`eq_mdl-dyn-divergence-theorem` đã biến thông lượng qua biên thành tích phân thể tích. Khối lượng bên trong biến thiên bằng đối số của tổng lưu lượng ròng chảy ra. Vì miền $\Omega$ chọn tùy ý, các hàm dưới dấu tích phân phải bằng nhau tại từng điểm, cho ta **phương trình liên tục**:

<!--en:13d525ca-->
Mật độ tại một điểm giảm xuống với tốc độ đúng bằng độ phân kỳ của dòng xác suất tại điểm đó. Trong không gian một chiều, cân bằng khối lượng viết thành $\partial_t \int_a^b q\,dx = j(a) - j(b)$: lượng chảy vào tại $a$ trừ đi lượng chảy ra tại $b$. :numref:`fig_mdl-dyn-fokker-planck-flux` minh họa trực quan quy luật này.

<!--en:fd321551-->
![Phương trình liên tục dưới góc nhìn cân bằng thông lượng. Trường vận tốc ở đây là vận tốc trôi hằng số $f$ và mật độ được viết là $p$: mật độ $p(x)$ (màu lam) bị cuốn đi bởi $f$, tạo nên dòng mật độ xác suất $j(x)=f\,p(x)$. Trên cửa sổ từ $a$ đến $b$ nằm ở sườn phải của gờ mật độ, khối lượng bên trong (màu cam) tăng với tốc độ $j(a)-j(b)$, tức lưu lượng ròng chảy vào: dòng đi vào tại $a$ lớn hơn dòng thoát ra tại $b$ vì mật độ tại $a$ cao hơn.](../img/mdl-dyn-fokker-planck-flux.svg)

<!--en:1c5e2f77-->
Phương trình cân bằng cũng chỉ rõ điều gì diễn ra ở rìa miền xác định. Trên toàn không gian $\mathbb R^d$, ta giả sử dòng mật độ xác suất suy giảm về không ở vô cực. Đối với phương trình Fokker–Planck, điều này có nghĩa $\mathbf fp_t$ và $\nabla p_t$ suy giảm nhanh ở xa – tính chất được các đuôi phân phối Gauss bảo đảm ngay cả khi trường trôi OU tăng tuyến tính. Tích phân :eqref:`eq_mdl-dyn-continuity` trên toàn bộ $\mathbb{R}^d$ khi đó cho $\frac{d}{dt}\int q_t = 0$: tổng xác suất được bảo toàn. Trên một miền bị chặn, biên *phản xạ* áp đặt điều kiện $\mathbf j\cdot\mathbf n=0$ nên khối lượng cũng được bảo toàn, trong khi biên *hấp thụ* áp đặt $q=0$ cho phép khối lượng thoát ra ngoài.

<!--en:77fd497c-->
Hai trường hợp nhỏ cho thấy phương trình vận hành cụ thể ra sao trong một chiều. Với phép tịnh tiến đều $u=c$, phương trình có dạng $\partial_tq+c\,\partial_xq=0$, nhận nghiệm $q_t(x)=q_0(x-ct)$: hình dáng mật độ trượt ngang mà không hề biến dạng. Với phép co $u=-x$, mọi hạt đi theo quỹ đạo $x(t)=x(0)e^{-t}$, đám mây thu nhỏ theo hệ số $e^{-t}$, và do khối lượng trên từng đoạn nhỏ được bảo toàn nên mật độ đi kèm theo từng quỹ đạo tăng lên theo hệ số $e^{t}$.

<!--en:3112051c-->
Ví dụ phép co gợi mở một quy tắc tổng quát cho mật độ quan sát dọc theo hạt đang chuyển động. Khai triển độ phân kỳ bằng quy tắc đạo hàm của tích,

<!--en:858624cb-->
phương trình liên tục viết lại thành $\partial_tq+\mathbf u\cdot\nabla q=-q\,\nabla\cdot\mathbf u$. Theo quy tắc dây chuyền, vế trái chính là tốc độ biến thiên của $q$ dọc theo một quỹ đạo $\mathbf x(t)$ của phương trình $\dot{\mathbf x}=\mathbf u$. Chia hai vế cho $q$, ta được

<!--en:328ec41f-->
Dọc theo quỹ đạo hạt, logarit mật độ giảm xuống với tốc độ bằng độ giãn nở thể tích cục bộ. Trong ví dụ phép co, $\nabla\cdot u=-1$ nên logarit mật độ tăng với tốc độ hằng bằng $1$, khớp đúng với phép tính ở trên. Các quỹ đạo của $\dot{\mathbf x}=\mathbf u$ được gọi là các **đường đặc trưng** của phương trình liên tục. Quy tắc này chính là công thức đổi biến tức thời trong :numref:`sec_mdl-continuous-normalizing-flows` đã được chứng minh trực tiếp dọc theo quỹ đạo ở đó.

<!--en:e3734599-->
### Khuếch tán dưới góc nhìn vận chuyển

<!--en:c3ae7de3-->
Phương trình Fokker–Planck :eqref:`eq_mdl-dyn-fokker-planck` thoạt nhìn chưa có dạng phương trình liên tục: bên cạnh số hạng vận chuyển $-\nabla \cdot (\mathbf{f} p)$ vẫn còn toán tử Laplace bậc hai. Tuy nhiên quy tắc dây chuyền biến ngay toán tử Laplace thành một số hạng vận chuyển. Phép biến đổi chỉ dài đúng một dòng nhưng mang hệ quả quan trọng bậc nhất trong toàn mục. Tại mọi nơi có $p > 0$,

<!--en:24bf620d-->
tức công thức đạo hàm của $\log p$ viết theo chiều ngược lại, và do đó

<!--en:432932dd-->
Số hạng khuếch tán chính là độ phân kỳ của một dòng chảy bằng mật độ nhân với $+\tfrac12 g^2\nabla\log p$. Khi chuyển sang vế trái của phương trình liên tục, nó mang dấu trừ, đóng vai trò một trường vận tốc $-\tfrac12 g^2\nabla\log p$.

<!--en:4bc28830-->
**Mệnh đề (Fokker–Planck là một phương trình liên tục).** *Tại mọi nơi $p_t > 0$, phương trình Fokker–Planck :eqref:`eq_mdl-dyn-fokker-planck` tương đương với*

<!--en:f59a5933-->
**Chứng minh.** Thay :eqref:`eq_mdl-dyn-diffusion-as-transport` vào :eqref:`eq_mdl-dyn-fokker-planck` rồi gộp hai toán tử phân kỳ làm một:

<!--en:4e081798-->
Ở cấp độ hàm mật độ, phương trình SDE dịch chuyển xác suất hệt như thể mỗi hạt chuyển động tất định theo trường vận tốc $\mathbf u_t$: gồm vận tốc trôi cộng thêm một lực đẩy xuống dốc theo gradient logarit mật độ. Dòng mật độ xác suất tương ứng là

<!--en:a3744fe6-->
Phương trình truyền nhiệt cho thấy rất rõ diện mạo của trường vận tốc này. Xét $\mathbf f=0$ và $p_t=\mathcal N(0,v_t)$ trong một chiều với $v_t=v_0+g^2t$. Hàm điểm bằng $-x/v_t$, suy ra

<!--en:8dcf4565-->
Vận tốc hướng ra xa tâm, tỷ lệ thuận với khoảng cách tới tâm và yếu dần khi mật độ trải rộng ra. Phương trình ODE $\dot x=g^2x/(2v_t)$ tách biến được ngay: $\frac{d}{dt}\log x=\frac{g^2}{2v_t}=\frac12\frac{d}{dt}\log v_t$, nên

<!--en:d862a973-->
Mọi hạt đều bị kéo giãn theo cùng một hệ số, mà một biến Gauss kéo giãn bởi $\sqrt{v_t/v_0}$ sẽ có phương sai $v_t$ – trùng khít với phương sai do chuyển động Brown sinh ra. Với $v_0=g=1$ và $t=3$, mọi hạt tất định đều tăng gấp đôi khoảng cách tới tâm. Trong khi đó, một hạt Brown xuất phát tại $x=1$ lại đáp xuống vị trí $1$ cộng thêm một biến ngẫu nhiên có độ lệch chuẩn $\sqrt3\approx1.73$. Hai quá trình tạo ra cùng một biểu đồ tần suất tại mọi thời điểm nhưng đưa đẩy từng hạt riêng lẻ theo hai cách hoàn toàn khác nhau (:numref:`fig_mdl-dyn-diffusion-outward-flow`).

<!--en:b52985ed-->
![Phương trình truyền nhiệt $\partial_tp=\frac12\partial_{xx}p$ xuất phát từ $p_0=\mathcal N(0,1)$, giải dưới dạng một dòng tất định. (a) Hàm mật độ tại $t=0$ và tại $t=3$, kèm trường vận tốc $u_0(x)=x/2$ vẽ bằng các mũi tên trên trục hoành: hướng ra ngoài và tỷ lệ với khoảng cách tới gốc. Hạt ở $x=1$ đi tới $x=2$ khi $t=3$ và mật độ gắn với nó giảm đi một nửa. (b) Các quỹ đạo dòng $x(0)\sqrt{1+t}$ trơn và không bao giờ cắt nhau, đặt cạnh ba quỹ đạo Brown xuất phát từ $x=1$ cùng đường bao một độ lệch chuẩn $1\pm\sqrt t$.](../img/mdl-dyn-diffusion-outward-flow.svg)

<!--en:3f0d4629-->
Cách xây dựng này có một giới hạn tự nhiên. Khi cho $v_0\to0$, vận tốc ở những thời điểm nhỏ tiệm cận $g^2x/(2g^2t)=x/(2t)$, không bị chặn khi $t\to0$. Một dòng tất định chỉ có thể tán rộng một khối lượng điểm duy nhất thành phân phối Gauss thông qua một trường vận tốc bùng nổ ngay tại thời điểm đầu, bởi mọi dòng Lipschitz đều ánh xạ một điểm thành đúng một điểm.

<!--en:03838ec2-->
Ô mã tiếp theo chạy mô phỏng ví dụ này. Từ cùng một tập mẫu gồm $20{,}000$ điểm rút từ $\mathcal N(0,1)$, chương trình tạo một đám mây Brown tại $t=3$ (bằng cách cộng thêm số gia độc lập $\mathcal N(0,3)$) và một đám mây dòng bằng cách tích phân $\dot x=x/(2(1+t))$ qua phương pháp Heun (:numref:`sec_mdl-euler-runge-kutta`). Chương trình in ra hai độ lệch chuẩn cùng sai khác tối đa giữa đám mây dòng và tập mẫu ban đầu nhân đôi.

<!--en:2bae5f92-->
Cả hai đám mây đều có độ lệch chuẩn $2.00$ sai khác cỡ sai số lấy mẫu $0.01$, còn ánh xạ dòng trùng với phép nhân đôi $x\mapsto2x$ tới sai số Heun dưới $10^{-5}$. Những cú huých ngẫu nhiên và phép kéo giãn tất định đã tạo ra cùng một biểu đồ tần suất.

<!--en:d7a1b7fe-->
### ODE dòng xác suất

<!--en:4cdcd580-->
Phương trình truyền nhiệt chỉ là một ví dụ riêng. Mệnh đề ở trên khẳng định cùng cách xây dựng đó áp dụng được cho mọi SDE thuộc dạng đang xét: đi theo trường vận tốc $\mathbf u_t$ sẽ cho ta một phương trình vi phân thường,

<!--en:ab8dde3c-->
được gọi là **ODE dòng xác suất** :cite:`song2021score`. Mệnh đề kế tiếp là kết quả nền tảng thứ nhất trong hai kết quả mà các mô hình sinh kế thừa từ mục này.

<!--en:bcbf2838-->
**Mệnh đề (người anh em song sinh tất định).** *Gọi $p_t$ là mật độ biên của $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ với $\mathbf{X}_0 \sim p_0$, giả sử dương và trơn để nghiệm đúng phương trình Fokker–Planck. Giả sử $\mathbf u_t$ liên tục theo $t$, khả vi liên tục theo $\mathbf x$ và thỏa mãn Lipschitz theo $\mathbf x$ với hằng số không phụ thuộc vào $t$. Gọi $\mathbf{x}(t)$ là nghiệm của :eqref:`eq_mdl-dyn-pf-ode` với $\mathbf{x}(0) \sim p_0$. Khi đó $\mathbf{x}(t) \sim p_t$ tại mọi thời điểm $t$: ODE và SDE chia sẻ toàn bộ các phân phối biên theo thời gian.*

<!--en:fa7688b1-->
**Chứng minh.** Theo định lý tồn tại và duy nhất nghiệm ở :numref:`sec_mdl-ode-existence-uniqueness`, một trường Lipschitz với hằng số độc lập thời gian $t$ có đúng một quỹ đạo duy nhất đi qua mỗi điểm theo cả chiều xuôi lẫn chiều ngược, nên ánh xạ dòng tới thời điểm $t$ là một song ánh trên $\mathbb R^d$. Gọi $q_t$ là mật độ trạng thái của ODE. Ở đây không hề có lập luận vòng quanh: trường $\mathbf{u}_t$ được xây dựng từ $p$ đã biết chứ không phải từ $q$, nên nó là một trường vận tốc xác định trước và $q_t$ tuân theo phương trình liên tục $\partial_t q + \nabla \cdot (q \mathbf{u}_t)=0$. Theo mệnh đề trước, $p_t$ cũng nghiệm đúng chính phương trình đó và cả hai cùng xuất phát từ $q_0 = p_0$. Phép suy diễn quy tắc logarit mật độ :eqref:`eq_mdl-dyn-log-density-rule` chỉ dựa trên PDE này, nên dọc theo mỗi đường đặc trưng cả $\log q_t$ lẫn $\log p_t$ đều biến thiên với cùng tốc độ $-\nabla\cdot\mathbf u_t$ từ cùng giá trị đầu. Vì các đường đặc trưng phủ kín mọi điểm trong không gian nên $q_t = p_t$ tại mọi nơi. $\blacksquare$

<!--en:52f109a3-->
Giả thiết Lipschitz được thỏa mãn đối với trường trôi OU và hàm điểm của phân phối Gauss hoặc hỗn hợp Gauss có phương sai thành phần dương, bởi hệ số góc của chúng bị chặn với mọi $t$ thuộc đoạn $[0,T]$.

<!--en:1dc37f5b-->
Các mật độ biên trùng nhau nhưng quỹ đạo từng hạt thì khác hẳn. Quỹ đạo SDE gấp khúc răng cưa và cắt ngang các quỹ đạo khác. Ngược lại, quỹ đạo ODE trơn tru và hai quỹ đạo không bao giờ gặp nhau tại cùng một vị trí ở cùng một thời điểm nhờ tính duy nhất nghiệm (phần (b) của :numref:`fig_mdl-dyn-diffusion-outward-flow`).

<!--en:02bb7aee-->
ODE dòng xác suất còn cho phép tính hàm hợp lý chính xác. Lấy tích phân quy tắc logarit mật độ :eqref:`eq_mdl-dyn-log-density-rule` với $q_t=p_t$ dọc theo quỹ đạo từ $0$ đến $T$ cho ta

<!--en:ad9a3717-->
Logarit mật độ tại một điểm dữ liệu bằng logarit mật độ của ảnh điểm đó tại thời điểm $T$ – vốn rất gần phân phối Gauss nên tính được ngay – cộng với tổng độ giãn nở tích lũy dọc đường đi. Khi thay hàm điểm chính xác bằng hàm điểm học được, biểu thức này (sai khác sai số bộ giải) chính là logarit mật độ của *mô hình* do trường đó định nghĩa :cite:`song2021score`. Đây là một trong hai con số tiêu chuẩn dùng để báo cáo giá trị hợp lý của mô hình khuếch tán; con số kia là cận dưới biến phân (:numref:`sec_diffusion-design-space`).

<!--en:5c5184eb-->
### So sánh mật độ biên của SDE và ODE

<!--en:b1e8732b-->
Dòng truyền nhiệt mới chỉ kéo giãn một phân phối Gauss đơn lẻ. Trên phân phối hỗn hợp, mệnh đề trên phải đảm đương nhiệm vụ phức tạp hơn: hàm mật độ biến đổi hẳn hình dạng từ hai đỉnh chập về một đỉnh, vậy mà quá trình răng cưa và quá trình trơn vẫn phải khớp nhau tại mọi thời điểm. Từ cùng một tập mẫu ban đầu của $p_0$, ta phóng hai đám mây gồm $20{,}000$ hạt: một đám mây đi theo SDE bằng các bước Euler–Maruyama, đám mây kia đi theo ODE dòng xác suất bằng các bước Heun với hàm điểm chính xác. Để làm thước đo kiểm định, ta tính khoảng cách Kolmogorov–Smirnov một mẫu từ mỗi đám mây tới hàm phân phối tích lũy (CDF) chính xác của $p_t$, tức độ lệch lớn nhất giữa CDF thực nghiệm và CDF lý thuyết. Với một tập mẫu chính xác cỡ $n$, khoảng cách này chỉ vượt ngưỡng $1.36/\sqrt n$ trong $5\%$ số lần thử. Trước khi xem kết quả chạy, bạn hãy thử đoán xem khoảng cách của đám mây nào thay đổi nhiều hơn giữa các mốc chụp thời gian.

<!--en:ea80f902-->
Trong hầu hết các lần chạy, cả hai đám mây đều nằm gọn bên trong dải ngưỡng $0.0096$ ở cả ba thời điểm, với khoảng cách dao động quanh $0.003$ đến $0.01$. Một giá trị nhỉnh nhẹ lên trên dải ngưỡng cũng không có gì đáng lo: đó là ngưỡng mức ý nghĩa $5\%$, nên ngay cả mẫu chính xác trung bình cứ hai mươi lần cũng vượt ngưỡng một lần. Tại $t=0.25$, mật độ biên vẫn còn hai đỉnh rõ rệt và cả hai biểu đồ tần suất đều tái tạo đúng hai đỉnh ấy; đến $t=1$, mật độ đã hợp nhất thành một đỉnh duy nhất (thời điểm chập đỉnh là $0.78$, xem bài tập :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`).

<!--en:a737b9c2-->
Giờ là lời giải cho câu đố dự đoán ở trên: khoảng cách KS của đám mây ODE giữ nguyên không đổi ở cả ba thời điểm tới từng chữ số in ra. Một ánh xạ đồng biến ngặt đưa $p_0$ sang $p_t$ cũng đồng thời đẩy nguyên vẹn CDF thực nghiệm của tập mẫu đi theo, nên đám mây ODE bảo toàn đúng khoảng cách KS của tập mẫu khởi đầu và chỉ cộng thêm sai số rất nhỏ của bộ giải. Trái lại, đám mây SDE chịu nhiễu rút mới ở mỗi bước nên khoảng cách KS dao động liên tục theo thời gian.

<!--en:3a916e91-->
## Đảo ngược thời gian

<!--en:72df63eb-->
SDE chiều thuận biến dữ liệu thành nhiễu. Muốn sinh dữ liệu mới, ta cần phát ngược lại cuộn băng đó để đi từ nhiễu về dữ liệu. Thoạt nghe điều này tưởng chừng bất khả thi: không thể giải ngược phương trình truyền nhiệt từ một mật độ cuối tùy ý, bởi quá trình làm trơn đã xóa nhòa những chi tiết tinh vi mà không phép toán trần trụi nào tự khôi phục được. Thực ra ở đây ta không giải ngược phương trình truyền nhiệt trong chân không. Toàn bộ họ mật độ thuận $p_t$ đã được ấn định trước, và ta chỉ tìm một quá trình đi qua đúng họ mật độ ấy theo thứ tự ngược lại (:numref:`fig_mdl-dyn-forward-reverse`); trường trôi của nó sẽ chứa $\nabla\log p_t$, chính là nơi lưu giữ những chi tiết đã bị làm mờ. ODE dòng xác suất tích phân ngược thời gian là một quá trình như vậy. Với SDE thì câu trả lời ít hiển nhiên hơn: quá trình chạy ngược vẫn là một quá trình khuếch tán, và trường trôi của nó mang số hạng hiệu chỉnh hàm điểm lớn gấp đôi so với ODE.

<!--en:5d32bcbb-->
![Họ mật độ biên chiều thuận của hỗn hợp xuyên suốt $p_0=\frac12\mathcal N(-2,0.25)+\frac12\mathcal N(2,0.25)$ dưới quá trình OU với $\theta=1$, $g=\sqrt2$, biết chính xác tại mọi thời điểm. Các quá trình đảo ngược của mục này đi qua cùng họ mật độ biên đó theo chiều từ phải sang trái. Đỉnh bẹt quanh $t\approx0.78$ là nơi hai đỉnh chập làm một.](../img/mdl-dyn-forward-reverse.svg)

<!--en:422b0f12-->
### Quy tắc Bayes trên một bước vô cùng bé

<!--en:ce5f1f52-->
Để đảo ngược một bước thời gian ngắn, ta dùng quy tắc Bayes truy hỏi xem hạt vừa xuất phát từ đâu tới. Trên khoảng thời gian ngắn $\tau$, bước chuyển tiếp thuận là phân phối Gauss của lược đồ Euler–Maruyama (:numref:`sec_mdl-euler-maruyama`):

<!--en:d5d184dc-->
Bây giờ lấy điều kiện theo điểm đích vừa tới là $\mathbf{x}_{t+\tau} = \mathbf{y}$. Quy tắc Bayes cho biết phân phối của các điểm xuất phát khả dĩ bằng hạt nhân chuyển tiếp thuận đánh trọng số lại bởi mật độ biên tại thời điểm $t$:

<!--en:c7687878-->
Một điểm xuất phát có khả năng cao nếu từ đó hạt dễ bước tới $\mathbf y$ và bản thân điểm ấy vốn có mật độ cao ngay từ đầu. Lấy logarit rồi khai triển $\log p_t(\mathbf{x})$ quanh điểm cuối: $\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y}) \cdot \nabla \log p_t(\mathbf{y})$. Bước nhảy $\mathbf x-\mathbf y$ có cỡ độ lớn $\sqrt{\tau}$, nên số hạng bậc hai lược bỏ có bậc $\tau$ và chỉ làm thay đổi phân phối hậu nghiệm ở bậc cao hơn. Ở cùng bậc chính xác đó, ta được phép tính $\mathbf f$ tại $\mathbf y$ thay vì tại $\mathbf x$, bởi hiệu $\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)$ có cỡ $\sqrt\tau$ lại còn nhân thêm với $\tau$. Khi cộng thêm một số hạng tuyến tính vào số mũ của hàm mật độ Gauss, kỳ vọng bị dịch đi một lượng bằng phương sai nhân với hệ số góc trong khi phương sai giữ nguyên (nhờ phép phần bù bình phương). Số mũ ban đầu là $-\|\mathbf{x} - (\mathbf{y} - \mathbf{f}(\mathbf y,t)\,\tau)\|^2 / (2 g^2 \tau)$, phương sai là $g^2\tau$ và hệ số góc tuyến tính là $\nabla \log p_t(\mathbf{y})$:

<!--en:708e3d72-->
Như vậy một bước lùi vẫn là một bước nhảy Gauss có cùng phương sai $g^2\tau$, với độ dịch trung bình bằng bước trôi thuận hiệu chỉnh thêm tròn hệ số $g^2$ nhân với hàm điểm. Mật độ biên $p_t$ đóng vai trò tiên nghiệm uốn bước lùi hướng về vùng từng tập trung mật độ dữ liệu.

<!--en:b2871f17-->
### SDE ngược thời gian

<!--en:87065731-->
Phép tính một bước ở trên mới mang tính gợi mở trực giác vì chỉ khai triển bậc nhất từ hạt nhân xấp xỉ. :citet:`Anderson.1982` đã chứng minh chặt chẽ rằng biểu thức đó cho đúng kết quả trên toàn bộ quá trình liên tục. Ta phát biểu định lý của ông không chứng minh: quá trình đảo ngược thời gian của khuếch tán $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ là **SDE ngược thời gian**

<!--en:c01c2576-->
tích phân lùi từ $t = T$ về $t = 0$. Ở đây $\bar{\mathbf{W}}$ là chuyển động Brown chạy ngược thời gian; khi mô phỏng trên máy tính, nó đơn giản là một số gia Gauss độc lập mới rút ở mỗi bước lùi. Khi khởi tạo từ $\mathbf{X}_T \sim p_T$, quá trình có mật độ biên bằng đúng $p_t$ tại mọi thời điểm trung gian và trả về mật độ dữ liệu tại $t=0$. Định lý gốc đồng nhất toàn bộ luật phân phối quỹ đạo của quá trình ngược; dưới đây ta chỉ chứng minh phần khẳng định về các mật độ biên – tức đúng phần mà bài toán lấy mẫu sinh cần dùng.

<!--en:c3b9e5aa-->
Nếu đọc theo từng bước rời rạc, phương trình trên lặp lại đúng phép tính của tiểu mục trước. Đi lùi từ $t+\tau$ xuống $t$ ứng với số gia thời gian $dt=-\tau$, nên hạt dịch chuyển một lượng $-[\mathbf f-g^2\nabla\log p_t]\,\tau$ cộng với xung nhiễu phương sai $g^2\tau$, khớp chính xác với phân phối Gauss ở :eqref:`eq_mdl-dyn-reverse-step`. Trong tính toán thực hành, dùng một đồng hồ chạy tiến sẽ thuận tiện hơn nhiều. Theo **đồng hồ đảo ngược** $\bar t=T-t$, cùng quá trình đó trở thành một SDE thông thường có trường trôi $-\mathbf f+g^2\,\nabla\log p_t$ và biên độ nhiễu $g$: trường trôi đổi dấu theo chiều thời gian, còn biên độ nhiễu thì bất biến.

<!--en:8bee5a33-->
Trường hợp nhỏ nhất kiểm tra được ngay bằng tay. Xét quá trình OU ở trạng thái dừng $p_t=\mathcal N(0,1)$ tại mọi $t$, với $\theta=1$, $g=\sqrt2$ và hàm điểm $-x$. Vận tốc dòng xác suất bằng $-x-\tfrac12\cdot2\cdot(-x)=0$: các hạt ODE đứng yên tại chỗ nên đám mây giữ nguyên phân phối $\mathcal N(0,1)$. Trên đồng hồ đảo ngược, SDE ngược có trường trôi $-f+g^2s_t=x-2x=-x$ và biên độ nhiễu $\sqrt2$, tức vẫn là chính quá trình OU ban đầu. Quá trình OU dừng là quá trình đảo ngược thời gian của chính nó.

<!--en:7a1b6361-->
Nếu chỉ đặt hệ số $\tfrac12g^2$ thay cho $g^2$, trường trôi ngược sẽ bằng $x-x=0$, khiến đám mây lan rộng mãi ra như chuyển động Brown tự do thay vì giữ nguyên phân phối dừng. Vì vậy SDE ngược bắt buộc phải mang trọn hệ số $g^2$, gấp đôi lượng hiệu chỉnh của ODE. Xét chung cả một họ bộ lấy mẫu sẽ giải thích thấu đáo hệ số hai này.

<!--en:23970973-->
**Mệnh đề (một họ quá trình có chung mật độ biên).** *Gọi $p_t$ là mật độ biên của SDE chiều thuận dưới các giả thiết của mệnh đề bản song sinh tất định kèm điều kiện $\mathbf f$ thỏa mãn Lipschitz theo $\mathbf x$. Với mọi $\lambda \ge 0$, SDE ngược thời gian có biên độ nhiễu $\lambda g$ và trường trôi*

<!--en:184f6410-->
*sẽ nhận $p_t$ làm mật độ biên tại mọi thời điểm khi khởi tạo từ $p_T$. Lựa chọn $\lambda = 1$ cho SDE ngược của Anderson :eqref:`eq_mdl-dyn-reverse-sde`; lựa chọn $\lambda = 0$ cho ODE dòng xác suất :eqref:`eq_mdl-dyn-pf-ode`.*

<!--en:c90b185e-->
Bộ lấy mẫu bơm vào càng nhiều nhiễu thì số hạng hiệu chỉnh theo hàm điểm càng phải lớn.

<!--en:67a709fd-->
**Chứng minh.** Làm việc trên đồng hồ đảo ngược $\bar t = T - t$ và đặt $q_{\bar t} = p_{T-\bar t}$ là chuỗi mật độ phát theo chiều ngược lại, sao cho $\partial_{\bar t} q = -\partial_t p = \nabla \cdot (\mathbf{f} q) - \tfrac12 g^2 \Delta q$, trong đó $\mathbf f$ và $g$ tính tại thời điểm thuận $T-\bar t$. Một quá trình $d\mathbf{Y} = \mathbf{b}'\,d\bar t + \lambda g\, d\mathbf{W}$ chạy theo đồng hồ đảo ngược tuân theo phương trình Fokker–Planck của riêng nó là $\partial_{\bar t} q = -\nabla \cdot (q\, \mathbf{b}') + \tfrac{\lambda^2}{2} g^2 \Delta q$. Để hai vế tiến hóa trùng khít nhau, ta cần

<!--en:b2df838d-->
trong đó *cả hai* toán tử Laplace đều đã được chuyển sang dạng vận chuyển nhờ :eqref:`eq_mdl-dyn-diffusion-as-transport`. Đẳng thức trên nghiệm đúng khi chọn $\mathbf{b}' = -\mathbf{f} + \tfrac{1+\lambda^2}{2} g^2 \nabla \log q$. Trường trôi $\mathbf b'$ theo đồng hồ đảo ngược tương ứng với trường trôi $-\mathbf b'$ theo trục thời gian thuận, cho ta đúng :eqref:`eq_mdl-dyn-reverse-family`. Bước cuối cùng để đi từ hai phương trình tiến hóa giống nhau có cùng phân phối đầu $q_0 = p_T$ tới kết luận hai mật độ biên bằng nhau cần tới tính duy nhất nghiệm. Với $\lambda = 0$, đó là lập luận dọc theo đường đặc trưng trong chứng minh bản song sinh tất định. Với $\lambda > 0$, đó là tính duy nhất nghiệm nêu sau :eqref:`eq_mdl-dyn-fokker-planck` mà ta công nhận không chứng minh; điều kiện áp dụng được thỏa mãn vì $\mathbf b'$ giữ tính Lipschitz khi cả $\mathbf f$ và $\mathbf u_t$ đều Lipschitz. $\blacksquare$

<!--en:e2b67213-->
Phép chứng minh trên cũng làm sáng tỏ nguồn gốc của hệ số hai. Một quá trình ngược mang biên độ nhiễu $\lambda g$ tự làm trơn chính mật độ của nó, nên trường trôi của nó phải gánh việc hoàn tác hai hiệu ứng làm trơn cùng lúc. Một lượng $\tfrac12 g^2 \nabla \log p_t$ dùng để khử độ làm trơn của quá trình thuận – đó là toàn bộ lượng hiệu chỉnh cần thiết cho ODE dòng xác suất vốn không bơm thêm nhiễu nào. Phần cộng thêm $\tfrac{\lambda^2}2 g^2 \nabla \log p_t$ dùng để bù lại độ làm trơn do chính nhiễu của quá trình ngược gây ra. Trường hợp $\lambda = 1$ của Anderson gộp đủ cả hai nửa này. Tuy nhiên, riêng các mật độ biên chưa xác định duy nhất trường trôi: mọi trường trôi khác có cùng họ mật độ biên chỉ sai khác $\mathbf b'$ một trường $\mathbf w$ thỏa mãn $\nabla\cdot(q\mathbf w)=0$, và bài tập :exref:`ex_mdl-fokker-planck-probability-flow-divergence-free` sẽ xây dựng tường minh những trường không phân kỳ như vậy.

<!--en:83b394fb-->
Bậc tự do này đem lại ích lợi gì? Nhiễu giúp bộ lấy mẫu biết lãng quên sai số cũ. Một sai lệch trong phân phối trạng thái – do khởi tạo tại điểm chưa trùng khít với $p_T$ hoặc tích tụ từ bước giải trước đó – sẽ bị ODE bảo toàn và mang nguyên vẹn về tận $t=0$, bởi ánh xạ dòng ODE là song ánh không làm thất thoát thông tin. Ngược lại, nhiễu khuếch tán của SDE giúp gột rửa bớt một phần sai lệch ấy (bài tập :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch` định lượng chính xác cả hai mệnh đề). Đổi lại, hệ số nhân trước hàm điểm lớn hơn và mỗi bước nhảy dài có nhiễu lại tự sinh ra sai số rời rạc hóa lớn hơn. Các bộ lấy mẫu của mô hình khuếch tán cân nhắc sự đánh đổi này khi chọn $\lambda$ (:numref:`sec_diffusion-samplers`). Dù chọn cách nào, bộ lấy mẫu cũng chỉ cần cùng một trường $\nabla\log p_t$ duy nhất, nên một mạng ước lượng hàm điểm phục vụ được cho toàn bộ họ bộ lấy mẫu.

<!--en:18047dc2-->
:numref:`fig_mdl-dyn-lambda-family` minh họa ba giá trị $\lambda$ trên phân phối hỗn hợp xuyên suốt. Các quỹ đạo tất định tách nhánh về phía hai đỉnh quanh mốc $\bar t\approx2.2$, tức tương ứng thời điểm thuận $0.78$ – đúng nơi mật độ biên chuyển giao giữa một đỉnh và hai đỉnh.

<!--en:41ac9ef8-->
![Các quỹ đạo ngược thời gian xuất phát từ cùng bốn điểm tại $t=T$, sử dụng hàm điểm chính xác của hỗn hợp xuyên suốt với trường trôi $\mathbf{f} - \tfrac{1+\lambda^2}{2} g^2 \nabla \log p_t$ và biên độ nhiễu $\lambda g$. ODE dòng xác suất ($\lambda = 0$) hoàn toàn tất định; trường hợp $\lambda = 0.5$ và SDE ngược của Anderson ($\lambda = 1$) bơm thêm nhiễu đi kèm hệ số hiệu chỉnh hàm điểm lớn hơn. Cả ba biểu đồ tần suất tại $t=0$, mỗi biểu đồ gồm $20{,}000$ hạt (bên phải), đều khớp với mật độ dữ liệu $p_0$.](../img/mdl-dyn-lambda-family.svg)

<!--en:c519badb-->
### Lấy mẫu ngược thời gian

<!--en:94cdf334-->
Bây giờ ta hãy chạy sinh dữ liệu thực sự với hàm điểm chính xác thay chỗ cho mạng học được. Riêng trong thí nghiệm này ta làm cho dữ liệu lệch hẳn về một bên: hai đỉnh giữ nguyên vị trí và độ rộng, nhưng bốn phần năm tổng khối lượng dồn sang nhánh trái, $p_0=0.8\,\mathcal N(-2,0.25)+0.2\,\mathcal N(2,0.25)$. Một bộ lấy mẫu xuất phát từ nhiễu đối xứng khi đó vừa phải tìm đúng vị trí hai đỉnh vừa phải chia đúng tỷ lệ khối lượng – một bài kiểm tra thực sự có thể thất bại.

<!--en:1574b215-->
Ta rút $20{,}000$ điểm từ $\mathcal{N}(0, 1)$ dùng làm xấp xỉ cho $p_T$ tại $T = 3$, rồi tích phân SDE ngược của Anderson lùi về $t = 0$ bằng các bước Euler–Maruyama trên đồng hồ đảo ngược. Ô mã trước hết đo độ chênh lệch giữa $p_T$ thực và $\mathcal N(0,1)$, sau đó đối chiếu mẫu sinh ra với phân phối dữ liệu: tỷ phần khối lượng nằm bên trái gốc tọa độ, kỳ vọng và độ rộng từng đỉnh, cùng khoảng cách KS tới $p_0$ đặt cạnh khoảng cách KS của một mẫu chính xác cùng kích thước.

<!--en:37c994ca-->
Bộ lấy mẫu khôi phục chuẩn xác phân phối dữ liệu. Hai đỉnh sinh ra nằm cách $\pm2$ chỉ khoảng $0.02$, độ rộng xấp xỉ $0.5$ và bốn phần năm số hạt kết thúc ở nhánh trái với sai lệch trong vòng một phần trăm. Con số tỷ phần cuối cùng này đặc biệt đáng suy ngẫm. Lúc xuất phát có đúng một nửa số hạt nằm bên phải gốc tọa độ, và trong toàn bộ thuật toán lấy mẫu không hề có dòng nào nhắc tới cặp trọng số ngoài bản thân hàm điểm. Vậy hàm điểm cất giữ thông tin trọng số ấy ở đâu? Chắc chắn không phải ở gần $t=0$: tại đó các xác suất hậu nghiệm trong :eqref:`eq_mdl-dyn-mixture-score` đều bão hòa về $0$ hoặc $1$ ở mọi vùng có mật độ đáng kể, khiến hàm điểm chỉ còn là một trong hai lò xo cục bộ $-(x\pm2)/0.25$ bất kể cặp trọng số bằng bao nhiêu. Đây chính là hiện tượng hàm điểm "mù" trước trọng số của các đỉnh xa nhau từng gặp ở :numref:`sec_mdl-fisher-divergence`. Cũng không phải ở $t=3$: tại đó hai thành phần gần như trùng với cùng một phân phối Gauss nên xác suất hậu nghiệm của nhánh trái xấp xỉ đúng $0.8$ ở khắp nơi, nhưng hai chiếc lò xo cũng gần như chập làm một – chúng chỉ lệch nhau $2m_t/v_t$ (với tâm thành phần $\mp m_t$ và phương sai $v_t$), bằng vỏn vẹn $0.2$ tại $t=3$ so với mức $16$ tại $t=0$. Lấy trung bình hai lò xo gần giống hệt nhau với trọng số $0.8$ và $0.2$ chỉ tạo ra một lực đẩy nhẹ đều sang trái chứ chưa quyết định hạt nào thuộc về đỉnh nào.

<!--en:f53b09bb-->
Trọng số phát huy tác dụng ở quãng nhiễu trung gian, ngay trong lúc hai đỉnh đang tách dần khỏi nhau. Hai thành phần có trách nhiệm hậu nghiệm ngang nhau tại điểm phân thủy $x^*_t=v_t\ln(0.8/0.2)/(2m_t)$. Mọi hạt nằm bên trái điểm này có xác suất cao hơn là xuất phát từ nhánh trái, nên dưới quá trình ngược cũng có xu hướng đi về nhánh trái nhiều hơn. Tại $t=3$, đường phân thủy nằm tận $x^*\approx7$, tít xa bên phải toàn bộ đám mây hạt. Đến $t=1$, đường phân thủy lùi vào vị trí $0.85$, nhờ vậy một hạt đang đứng ở $x=+0.5$ vẫn nghiêng về khả năng kết thúc ở nhánh trái hơn là nhánh phải. Tới khi $t=0$, đường phân thủy lùi về $0.09$ nằm lọt dưới đáy thung lũng, nhưng lúc ấy thung lũng đã vắng bóng hạt. Ở mức nhiễu rất cao, trọng số hiện diện khắp nơi nhưng chưa phân định điều gì; ở mức nhiễu rất thấp, trọng số đủ sức phân định dứt khoát thì chẳng còn hạt nào đi qua vùng ranh giới nữa.

<!--en:612bbd4c-->
Phân phối khởi tạo lúc đầu chưa hoàn toàn chính xác, nhưng điều đó hầu như không gây ảnh hưởng đáng kể. Với cặp trọng số lệch nhau, mật độ $p_T$ vẫn chưa quên sạch dấu vết dữ liệu: kỳ vọng của nó còn ở mức $-1.2\,e^{-3}\approx-0.06$, và dòng in đầu tiên ghi nhận độ lệch tối đa tới $0.0145$ so với $\mathcal N(0,1)$ trên nền đỉnh cao $0.40$. Nhiễu của SDE ngược đã gột rửa phần lớn sai lệch tiên nghiệm ấy, chỉ làm hụt khoảng $0.002$ khối lượng của đỉnh trái – nhỏ hơn cả độ dao động nhị thức $0.003$ của tỷ phần mẫu in ra. Ngược lại, ODE dòng xác suất vốn không quên bất cứ thứ gì sẽ làm thất thoát khối lượng lớn gấp nhiều lần mức đó (bài tập :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`).

<!--en:39077580-->
Bộ lấy mẫu tất nhiên không chính xác tuyệt đối, dù dòng kết quả KS mới chỉ hé lộ thoáng qua điều này. Cả hai khoảng cách KS đều nằm quanh ngưỡng $0.0096$. Khoảng cách của bộ lấy mẫu thường nhỉnh hơn đôi chút và vượt ra ngoài dải ngưỡng ở khoảng một trên sáu lần chạy, so với tỷ lệ một trên hai mươi của mẫu chính xác. Một lần chạy đơn lẻ ở cỡ mẫu này chưa đủ tách bạch rõ bộ lấy mẫu rời rạc với mẫu lý thuyết. Ngoài sai lệch khởi tạo ban đầu, còn có nguồn sai số thứ hai là sai số rời rạc hóa thời gian. Lược đồ Euler–Maruyama có bậc hội tụ yếu bằng một (:numref:`sec_mdl-euler-maruyama`), nên phân phối đầu ra mang độ chệch tỷ lệ bậc nhất với kích thước bước. Độ chệch ấy nằm ở bề rộng các đỉnh, nhưng một lần chạy mô phỏng không đo nổi nó: sai số Monte Carlo khi ước lượng độ lệch chuẩn từ $M$ mẫu bằng độ rộng chia cho $\sqrt{2M}$, tức khoảng $0.003$ ở đỉnh trái có $16{,}000$ mẫu và $0.006$ ở đỉnh phải có $4{,}000$ mẫu.

<!--en:e4f1abe9-->
Ta có thể cô lập hoàn toàn độ chệch rời rạc hóa mà không cần lấy mẫu ngẫu nhiên. Với dữ liệu Gauss đơn lẻ $\mathcal N(2,0.25)$ ứng với riêng đỉnh bên phải, mật độ biên luôn là phân phối Gauss $\mathcal N(m_t,v_t)$ có hàm điểm $-(x-m_t)/v_t$, nên mỗi bước lùi đều là phép biến đổi affine theo $x$, nhờ đó kỳ vọng $m$ và phương sai $V$ của trạng thái bộ lấy mẫu tuân theo hệ thức truy hồi chính xác. Đặt $\kappa_t=\theta-g^2/v_t$ là hệ số góc của trường trôi ngược, hệ thức truy hồi có dạng $m\leftarrow m+\Delta t\,(\kappa_tm+g^2m_t/v_t)$ và $V\leftarrow(1+\kappa_t\Delta t)^2V+g^2\Delta t$. Khi khởi tạo từ đúng $p_T$ chính xác, hệ truy hồi không chứa bất kỳ sai số nào khác ngoài sai số rời rạc hóa. Ô mã tính hệ thức này trên các lưới đều từ $300$ đến $2{,}400$ bước, rồi thử phân bổ ngân sách $1{,}500$ bước theo hai cách: chia đều toàn trục, và dồn $1{,}000$ bước vào đoạn cuối $t\le0.5$.

<!--en:b707ca9a-->
Trên bốn lưới đều đầu tiên, phần độ rộng dôi ra so với giá trị chuẩn $0.5$ lần lượt là $0.0096$, $0.0047$, $0.0024$ và $0.0012$: giảm đi đúng một nửa mỗi khi chia đôi kích thước bước, đúng quy luật của độ chệch bậc nhất. Tại mức $600$ bước – tức lưới dùng trong thí nghiệm lấy mẫu ở trên – độ dôi bằng $0.005$. Đây chính là lượng dôi kỳ vọng trong các độ rộng in ra trước đó, ngang bằng cỡ sai số Monte Carlo nên một lần lấy mẫu đơn lẻ không phân giải được nhưng hệ truy hồi giải tích thì chỉ ra rõ ràng.

<!--en:77f9f8fc-->
Hai dòng kết quả cuối cùng trả lời câu hỏi nên đặt bước thời gian vào đâu. Rải đều $1{,}500$ bước chỉ khử được sáu phần mười độ chệch của lưới $600$ bước. Ngược lại, chỉ chia mịn bước gấp mười lần trên riêng đoạn $t\le0.5$ – tổng cộng cũng vẫn $1{,}500$ bước – lại khử được gần chín phần mười độ chệch. Chia mịn gấp mười lần làm giảm mười lần phần độ chệch sinh ra trên đoạn được làm mịn, nên cú giảm mạnh từ $0.0047$ xuống $0.0006$ chứng tỏ gần như toàn bộ độ chệch ở đầu ra đều phát sinh từ các bước nằm trên đoạn $t\le0.5$, tức một phần sáu chặng đường cuối của hành trình chạy ngược.

<!--en:b0e28ba9-->
Có hai nguyên nhân cộng hưởng với nhau tại đoạn cuối đó. Thứ nhất, trường trôi ngược dốc nhất ở gần dữ liệu, với hệ số góc $\theta-g^2/v_0=1-8=-7$ tại $t=0$ so với chỉ $-1$ gần $t=T$, khiến mỗi bước mắc sai số cắt cụt lớn hơn. Thứ hai, sai số phát sinh sớm ở đầu chặng ngược liên tục bị co nhỏ qua mọi bước kế tiếp nhờ thừa số $(1+\kappa_t\Delta t)^2<1$ trong công thức truy hồi phương sai, trong khi sai số sinh ra ở những bước cuối cùng truyền thẳng ra đầu ra gần như nguyên vẹn. Đối với dữ liệu có đỉnh hẹp hơn nữa, hệ số góc $\theta-g^2/v_0$ tăng không bị chặn và kích thước bước sẽ đụng tới giới hạn ổn định số của :numref:`sec_mdl-stiffness-implicit`; trong thí nghiệm hiện tại ta vẫn còn cách xa ngưỡng mất ổn định đó. Bài tập :exref:`ex_mdl-fokker-planck-probability-flow-step-placement` sẽ đo riêng từng hiệu ứng và tìm cách bố trí lưới tối ưu.

<!--en:069819aa-->
Toàn bộ kết quả từ đầu mục đến giờ đều tựa trên một hàm điểm viết ra được bằng công thức. Dữ liệu chỉ là hỗn hợp hai thành phần, và sai số còn lại chỉ gồm độ chệch Euler–Maruyama cùng khoảng chênh nhỏ giữa $p_T$ và $\mathcal N(0,1)$. Dữ liệu thực tế không bao giờ ban tặng công thức sẵn như vậy, còn chuyện giải trực tiếp $p_t$ từ phương trình Fokker–Planck trên lưới không gian là điều viển vông: một lưới chia $100$ ô trên mỗi trục tọa độ có tới $100^d$ ẩn số, với $d$ đếm số điểm ảnh. Vì thế hàm điểm bắt buộc phải được học từ dữ liệu (:numref:`sec_mdl-score-matching-diffusion-flow`). Đối với bài toán ảnh, tất cả những gì ta có trong tay chỉ là các mẫu rút từ $p_0$.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:a280bae1-->
Mật độ của phương trình SDE $d\mathbf X=\mathbf f\,dt+g\,d\mathbf W$ tuân theo phương trình Fokker–Planck $\partial_tp=-\nabla\cdot(\mathbf fp)+\tfrac12g^2\Delta p$: trường trôi vận chuyển mật độ còn nhiễu làm trơn mật độ. Nhờ đồng nhất thức $\nabla p=p\nabla\log p$, bản thân tác động làm trơn cũng là một phép vận chuyển với vận tốc $-\tfrac12g^2\nabla\log p$, nên cùng họ mật độ đó cũng được dịch chuyển bởi một phương trình vi phân thường là ODE dòng xác suất $\dot{\mathbf x}=\mathbf f-\tfrac12g^2\nabla\log p_t$. ODE này có cùng mật độ biên với SDE tại mọi thời điểm, có các quỹ đạo trơn không bao giờ cắt nhau và cho phép tính giá trị hàm hợp lý. Cùng chuỗi mật độ ấy có thể được đi qua theo thứ tự đảo ngược nhờ họ các quá trình có biên độ nhiễu $\lambda g$ và trường trôi $\mathbf f-\tfrac{1+\lambda^2}2g^2\nabla\log p_t$. Một nửa lượng hiệu chỉnh hàm điểm hoàn tác độ làm trơn của chiều thuận, còn phần còn lại bù trừ độ làm trơn do chính nhiễu của bộ lấy mẫu gây ra – giải thích vì sao SDE ngược của Anderson ($\lambda=1$) mang lượng hiệu chỉnh gấp đôi so với ODE ($\lambda=0$). Chúng ta đã chứng minh kết quả này cho các mật độ biên khi công nhận tính duy nhất nghiệm của phương trình Fokker–Planck, và dẫn chiếu định lý Anderson cho toàn bộ quá trình quỹ đạo. Khi dẫn động bằng hàm điểm chính xác, SDE ngược biến nhiễu đối xứng thành hỗn hợp lệch có trọng số $0.8$ và $0.2$ khớp cả vị trí đỉnh lẫn tỷ trọng khối lượng; trong đó tỷ trọng được phân định ở vùng nhiễu trung gian khi các đỉnh tách dần nhau. Trong tất cả các bộ lấy mẫu này, đại lượng chưa biết duy nhất là hàm điểm $\nabla\log p_t$.

<!--en:2294243a-->
## Bài tập

<!--en:4f5c5338-->
1. **Toán tử Laplace dưới góc nhìn trung bình mặt cầu.** Lấy trung bình một hàm trơn $\psi$ trên mặt cầu bán kính $r$ đặt tâm tại $\mathbf{x}$ cho kết quả $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$, như đã nêu trong :numref:`sec_mdl-dyn-vector-calculus`.
    1. Giả sử $\mathbf{e}$ phân phối đều trên mặt cầu đơn vị trong $\mathbb{R}^d$. Hãy dùng tính đối xứng để chỉ ra rằng $\mathbb{E}[e_i] = 0$, $\mathbb{E}[e_i e_j] = \delta_{ij}/d$ và $\mathbb{E}[e_i e_j e_k] = 0$. Hãy thay các mômen này vào khai triển Taylor của $\psi(\mathbf{x} + r\mathbf{e})$ để chứng minh công thức trung bình cầu ở trên. Vì sao số hạng bậc $r^3$ không xuất hiện?
    1. Trong không gian một chiều, mặt cầu thu gọn về cặp điểm $x \pm \delta$. Hãy chứng minh rằng một bước Euler tiến của phương trình truyền nhiệt $\partial_t p = D\,\partial_{xx} p$, khi thay $\partial_{xx} p$ bằng sai phân trung tâm $(p_{i+1} - 2p_i + p_{i-1})/\delta^2$, sẽ đặt mỗi giá trị mới $p_i$ bằng một tổ hợp tuyến tính của $p_{i-1}$, $p_i$ và $p_{i+1}$ có tổng các trọng số bằng một. Hãy tìm bước thời gian $\Delta t$ lớn nhất để cả ba trọng số đều không âm. Vì sao khi ấy phép lặp không bao giờ tự tạo ra được một giá trị cực đại mới?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`

<!--en:f1cd7307-->
1. **Suy diễn phương trình mômen từ dạng yếu.** Quy luật tiến hóa kỳ vọng :eqref:`eq_mdl-dyn-expectation-evolution` đã được thiết lập cho các hàm thử triệt tiêu bên ngoài một tập bị chặn. Giả sử quy luật đó vẫn đúng cho các hàm thử đa thức $\phi$ – điều hoàn toàn hợp lệ nhờ đuôi suy giảm Gauss của các mật độ trong mục này.
    1. Đối với quá trình OU một chiều, hãy lần lượt thay $\phi(x) = x$ và $\phi(x) = x^2$ để suy ra các ODE cho kỳ vọng $m(t)$ và phương sai $v(t)$ của $X_t$. Hãy chỉ ra rằng chúng trùng với hệ ODE mômen :eqref:`eq_mdl-dyn-moment-odes` với mọi phân phối khởi đầu $p_0$, dù có phải phân phối Gauss hay không. Hãy kiểm chứng lại điều này đối chiếu với `mixture_params` bằng cách tính kỳ vọng và phương sai của hỗn hợp hai đỉnh tại thời điểm $t$.
    1. Đối với SDE tuyến tính $d\mathbf{X} = \mathbf A\mathbf{X}\,dt + g\,d\mathbf{W}$ trong $\mathbb{R}^d$ với ma trận hằng $\mathbf A$, hãy dùng $\phi(\mathbf{x}) = x_i$ và $\phi(\mathbf{x}) = x_i x_j$ để chứng minh rằng vector kỳ vọng và ma trận hiệp phương sai thỏa mãn $\dot{\mathbf{m}} = \mathbf A\mathbf{m}$ và $\dot{\boldsymbol\Sigma} = \mathbf A\boldsymbol\Sigma + \boldsymbol\Sigma\mathbf A^\top + g^2 \mathbf I$. Ma trận hiệp phương sai dừng phải nghiệm đúng phương trình ma trận nào?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`

<!--en:aeb683b2-->
1. **Tìm mật độ dừng từ điều kiện dòng xác suất bằng không.**
    1. Đặt $\partial_t p = 0$ trong phương trình Fokker–Planck của quá trình OU, $0 = \theta\,\partial_x(x p) + \tfrac12 g^2 \partial_{xx} p$. Hãy lấy tích phân một lần theo $x$ rồi lập luận từ tính suy giảm ở vô cực rằng hằng số tích phân – tức đối số của dòng mật độ xác suất :eqref:`eq_mdl-dyn-probability-current` – bắt buộc phải bằng không. Hãy giải ODE cấp một thu được để chứng minh $p_\infty = \mathcal{N}(0, g^2/(2\theta))$ mà không cần giả sử trước dạng nghiệm Gauss.
    1. Hãy lặp lại lập luận trên cho trường trôi tổng quát $f(x)$ với hằng số $g$, và biểu diễn $p_\infty$ qua hàm thế $U$ thỏa mãn $f = -U'$. Ngược lại, khi cho trước mật độ $p \propto e^{-E(x)}$, hãy tìm trường trôi nhận $p$ làm mật độ dừng và viết trường trôi đó theo hàm điểm của $p$.
    1. Hãy áp dụng kết quả trên cho trường trôi giếng đôi $f(x) = x - x^3$ với $g = \sqrt{2}$ và tìm các đỉnh của $p_\infty$. Điều gì thất bại đối với trường trôi không ổn định $f(x) = \theta x$ khi $\theta > 0$?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-stationary-density`

<!--en:7e2ec036-->
1. **Hiện tượng chập đỉnh.** Xét phân phối hỗn hợp hai thành phần đối xứng có hàm điểm ở :eqref:`eq_mdl-dyn-tanh-score`.
    1. Hãy suy ra :eqref:`eq_mdl-dyn-tanh-score` từ công thức xác suất thành phần hậu nghiệm :eqref:`eq_mdl-dyn-mixture-score`.
    1. Hãy chứng minh rằng hàm điểm có ba không điểm khi $\mu^2 > v_0$ và chỉ có duy nhất không điểm $x = 0$ khi $\mu^2 \le v_0$. Hãy phân loại từng không điểm thành cực đại địa phương hoặc cực tiểu địa phương của mật độ. (Gợi ý: hệ số góc tại $0$ bằng $(\mu^2-v_0)/v_0^2$.)
    1. Dưới quá trình OU, phân phối hỗn hợp bảo toàn tính đối xứng với tâm hai thành phần là $\pm\mu e^{-\theta t}$ và phương sai thành phần tính bởi `mixture_params`. Hãy tìm thời điểm $t^*$ mà tại đó $p_t$ chấm dứt trạng thái hai đỉnh ứng với bộ tham số của mục này: $\mu = 2$, $v_0 = 0.25$, $\theta = 1$ và $g = \sqrt{2}$.
    1. Sự chuyển pha tại $t^*$ mang ý nghĩa gì đối với một bộ lấy mẫu ngược thời gian xuất phát từ nhiễu? (:citet:`Biroli.Bonnaire.deBortoli.ea.2024` phân tích hiện tượng phá vỡ đối xứng tương ứng trong không gian nhiều chiều và gọi đó là sự phân loài.)
   :exlabel:`ex_mdl-fokker-planck-probability-flow-mode-merging`

<!--en:710a6b8a-->
1. [code] **Nhiễu phụ thuộc trạng thái.** ● Đối với SDE $d\mathbf X=\mathbf f\,dt+\mathbf G(\mathbf X,t)\,d\mathbf W$ có hệ số nhiễu dạng ma trận, đặt $\mathbf a=\mathbf G\mathbf G^\top$. Số hạng hiệu chỉnh Itô khi đó bằng $\tfrac12\sum_{ij}a_{ij}\,\partial_i\partial_j\phi$, và lấy tích phân từng phần hai lần $\int p\,a_{ij}\,\partial_i\partial_j\phi=\int\phi\,\partial_i\partial_j(a_{ij}p)$ cho ta $\partial_tp=-\nabla\cdot\mathbf j$ với dòng mật độ xác suất

   $$
   j_i=f_i\,p-\tfrac12\sum_k\partial_k(a_{ik}\,p)
   $$

   và sau khi chia cho $p$, ta thu được vận tốc dòng xác suất

   $$
   \mathbf u=\mathbf f-\tfrac12\,\mathbf a\,\nabla\log p-\tfrac12\,\nabla\cdot\mathbf a,
   \qquad(\nabla\cdot\mathbf a)_i=\sum_k\partial_ka_{ik}.
   $$

   Khi ma trận hằng số thì ta chỉ cần thay $g^2$ bằng $\mathbf a$ trong số hạng hàm điểm; nhưng khi $\mathbf a$ phụ thuộc trạng thái thì xuất hiện thêm số hạng cuối cùng. Bây giờ xét $dX = g(X)\,dW$ không có trường trôi với hàm $g$ dương và trơn trên đường tròn $[0, 1)$ có biên tuần hoàn.
    1. Hãy chuyên biệt hóa biểu thức dòng ma trận và vận tốc tổng quát ở trên cho SDE một chiều này. Hãy chứng minh rằng mật độ dừng có dòng xác suất là hằng số, điều kiện tuần hoàn buộc hằng số đó triệt tiêu, từ đó tìm $p_\infty$.
    1. Nếu chỉ thay hằng số $g^2$ trong :eqref:`eq_mdl-dyn-fokker-planck` bằng $g(x)^2$ thì thu được PDE $\partial_t p = \tfrac12 g(x)^2\,\partial_{xx} p$. Phương trình PDE này dự đoán mật độ dừng nào?
    1. Hãy mô phỏng $50{,}000$ hạt khởi tạo từ phân phối đều bằng Euler–Maruyama với $g(x) = 1 + \tfrac12 \sin(2\pi x)$ và $\Delta t = 10^{-3}$ tới $t = 2$, cuộn tròn vị trí theo modulo $1$. Hãy so sánh biểu đồ tần suất thu được với cả hai dự đoán trên. Các hạt tập trung đông hơn ở vùng nào và vì sao?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise`

<!--en:1d1bfa73-->
1. [code] **Giải Fokker–Planck trên lưới không gian.** ● Chia đoạn $[-6, 6]$ thành $N$ ô có bề rộng $\delta = 12/N$ với tâm ô $x_i$, và gọi $p_i(t)$ là giá trị xấp xỉ mật độ tại ô thứ $i$. Phép rời rạc hóa bảo toàn của phương trình OU gán cho mỗi mặt ngăn trong $x_{i+1/2}$ dòng thông lượng

   $$j_{i+1/2} = f(x_{i+1/2})\,\frac{p_i + p_{i+1}}{2} - \frac{g^2}{2}\,\frac{p_{i+1} - p_i}{\delta},$$

   đặt dòng chảy qua hai mặt biên ngoài cùng bằng không và tiến hóa theo $\dot{p}_i = -(j_{i+1/2} - j_{i-1/2})/\delta$. Đây là một hệ tuyến tính $\dot{\mathbf{p}} = \mathbf F\mathbf{p}$.
    1. Hãy chứng minh rằng tổng $\sum_i p_i\,\delta$ được bảo toàn với mọi vector $\mathbf{p}$ – tức bản đối ứng rời rạc của định lý phân kỳ :eqref:`eq_mdl-dyn-divergence-theorem` – và cho biết việc đặt dòng qua hai biên ngoài bằng không tương ứng với điều kiện biên nào trong :numref:`sec_mdl-continuity-equation`.
    1. Hãy dựng ma trận $\mathbf F$ ứng với $\theta = 1$, $g = \sqrt{2}$ và $\delta = 0.05$. Khởi tạo từ hỗn hợp hai đỉnh `p_t(x, 0.0)` tại tâm các ô rồi tích phân tới $t = 0.5$ bằng Euler tiến với bước $\Delta t = 10^{-3}$ và bằng Euler lùi với bước $\Delta t = 10^{-2}$ (giải một lệnh `np.linalg.solve` mỗi bước). Hãy đối chiếu cả hai kết quả với `p_t(x, 0.5)`.
    1. Hãy tăng dần bước thời gian Euler tiến từ mức $10^{-3}$ để tìm bước lớn nhất còn giữ được tính ổn định khi chạy tới $t = 5$ – đủ dài để bất kỳ mode mất ổn định nào nảy mầm từ sai số làm tròn kịp bùng lên. Hãy liên hệ ngưỡng bước này với trị riêng âm nhất $-\nu$ của $\mathbf F$ thông qua điều kiện $\Delta t < 2/\nu$ ở :numref:`sec_mdl-stiffness-implicit`. Giới hạn bước thay đổi ra sao khi chia đôi $\delta$? Hãy so sánh với điều kiện tìm được ở bài tập :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`b.
    1. Một lưới gồm $100$ ô trên mỗi trục trong không gian $d$ chiều có $100^d$ ẩn số. Hãy tính con số này với $d = 2$ và với $d = 784$ – số điểm ảnh của một bức ảnh cỡ $28 \times 28$. Phép so sánh ấy nói lên điều gì về cách các mô hình khuếch tán khai thác phương trình Fokker–Planck?

   *Phỏng theo :citet:`Sarkka.Solin.2019`, Exercise 5.3.*
   :exlabel:`ex_mdl-fokker-planck-probability-flow-grid`

<!--en:f4321fd8-->
1. **Trường vận tốc không phân kỳ.** ● Giả sử $\mathbf R$ là một ma trận hằng phản đối xứng kích thước $d \times d$.
    1. Hãy chứng minh rằng $\nabla \cdot (p\,\mathbf R\nabla \log p) = 0$ với mọi mật độ dương trơn $p$. Từ đó kết luận rằng với mọi $\beta \in \mathbb{R}$, phương trình ODE $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) + \beta \mathbf R \nabla \log p_t(\mathbf{x})$ (với $\mathbf{u}_t$ lấy từ :eqref:`eq_mdl-dyn-pf-velocity`) có cùng mọi mật độ biên với ODE dòng xác suất.
    1. Xét quá trình OU hai chiều ở trạng thái dừng $p_t = \mathcal{N}(\mathbf{0}, \frac{g^2}{2\theta} \mathbf I)$ tại mọi $t$, và chọn $\mathbf R = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$. Hãy chỉ ra rằng vận tốc dòng xác suất gốc triệt tiêu, và mô tả hình dáng các quỹ đạo của ODE đã biến đổi.
    1. Bây giờ đưa trực tiếp thành phần quay vào trong bản thân SDE: $d\mathbf{X} = (-\theta \mathbf I + \beta \mathbf R)\mathbf{X}\,dt + g\,d\mathbf{W}$ trên $\mathbb{R}^2$. Hãy dùng phương trình hiệp phương sai ở bài tập :exref:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`b để chứng minh rằng $\frac{g^2}{2\theta} \mathbf I$ là ma trận hiệp phương sai dừng với mọi $\beta$, nên SDE này có cùng mật độ dừng như ở ý (b). Hãy tính dòng xác suất dừng – tức dòng :eqref:`eq_mdl-dyn-probability-current` của SDE này. Vì sao lập luận ở bài tập :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density`a vốn buộc dòng dừng phải triệt tiêu lại không còn đúng trong không gian hai chiều?
    1. Giả sử $\mathbf{f} = -\nabla U$ để $\mathbf{u}_t$ là một trường gradient. Trong tất cả các trường vận tốc $\mathbf{w}$ nhận $p_t$ làm nghiệm của phương trình liên tục :eqref:`eq_mdl-dyn-continuity`, hãy chứng minh rằng $\mathbf{u}_t$ có động năng tức thời $\mathbb{E}_{p_t}\|\mathbf{w}\|^2$ nhỏ nhất. Công thức hóa Benamou–Brenier :cite:`Benamou.Brenier.2000` cực tiểu hóa cùng đại lượng năng lượng đó trên cả đường đi mật độ $p_t$.
   :exlabel:`ex_mdl-fokker-planck-probability-flow-divergence-free`

<!--en:00cec83e-->
1. **Bước đảo ngược Gauss chính xác.** ● Giả sử $p_t = \mathcal{N}(m_t, v_t)$ là mật độ biên Gauss của quá trình OU. Qua một khoảng thời gian $\tau$, phân phối chuyển tiếp thuận chính xác là $X_{t+\tau} \mid X_t = x \sim \mathcal{N}(\alpha_\tau x, \sigma_\tau^2)$ với $\alpha_\tau = e^{-\theta\tau}$ và $\sigma_\tau^2 = \frac{g^2}{2\theta}(1 - e^{-2\theta\tau})$ theo hạt nhân :eqref:`eq_mdl-dyn-ou-marginal`.
    1. Hãy sử dụng công thức lấy điều kiện trên phân phối Gauss để chứng minh rằng

       $$X_t \mid X_{t+\tau} = y \;\sim\; \mathcal{N}\!\left(\frac{\sigma_\tau^2\, m_t + \alpha_\tau v_t\, y}{v_{t+\tau}},\; \frac{\sigma_\tau^2\, v_t}{v_{t+\tau}}\right).$$

       Ở đây $v_{t+\tau} = \alpha_\tau^2 v_t + \sigma_\tau^2$ là phương sai biên tại thời điểm $t + \tau$.
    1. Hãy khai triển kỳ vọng và phương sai trên tới bậc nhất theo $\tau$ để khôi phục lại bước lùi :eqref:`eq_mdl-dyn-reverse-step`, bao gồm trọn vẹn hệ số $g^2$ đứng trước hàm điểm.
   :exlabel:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`

<!--en:6e3a5872-->
1. [code] **Bố trí bước thời gian.** ● Hàm `em_reverse_width` trả về độ rộng đầu ra chính xác của Euler–Maruyama ngược trên dữ liệu $\mathcal N(2, 0.25)$ ứng với lưới thời gian bất kỳ. Nội dung chính văn đã đối chiếu hai lưới gồm $1{,}500$ bước.
    1. Hãy bắt đầu từ lưới đều $600$ bước rồi chia mịn bước gấp mười lần chỉ trên miền $t \le c$ với $c \in \{0.1, 0.25, 0.5, 1, 2\}$. Hãy ghi lại tổng số bước cùng phần dôi độ rộng. Phép làm mịn gấp mười lần chia phần độ chệch sinh ra trên đoạn được làm mịn đi mười lần; hãy dùng tính chất này để suy ra tỷ phần độ chệch của lưới $600$ bước xuất phát từ đoạn $t \le c$. Cần thêm bao nhiêu bước trên đoạn $t \le 0.1$ để đạt hiệu quả ngang bằng $900$ bước rải đều tăng thêm trong chính văn? Chính văn đã nêu hai nguyên nhân khiến những bước cuối này chi phối tổng sai số. Hãy đo riêng từng nguyên nhân trên lưới đều: ứng với một bước đơn lẻ rời khỏi mốc $t \in \{0.1, 0.5, 3\}$, hãy tính sai số phương sai $V$ mà bước đó gây ra khi xuất phát từ $v_t$ chính xác, cùng thừa số suy giảm mà toàn bộ các bước sau đó nhân vào sai số ấy trước khi về tới $t = 0$.
    1. Với ngân sách cố định $N = 1{,}500$ bước, hãy thử các lưới hàm lũy thừa $t_i = T\,(i/N)^\rho$ với $\rho \in \{1, 1.5, 2, 3, 4, 6\}$. Giá trị $\rho$ nào cho phần dôi độ rộng nhỏ nhất? Vì sao khi $\rho$ quá lớn kết quả lại xấu đi trở lại?
    1. Trên lưới bình phương $\rho = 2$, độ chệch có còn giữ bậc nhất theo $1/N$ hay không? Hãy kiểm tra với $N = 750$, $1{,}500$ và $3{,}000$. Đổi sang lưới bình phương làm thay đổi bậc hội tụ hay hằng số đứng trước?
    1. Hãy lặp lại ý (b) cho dữ liệu hẹp hơn nhiều với $v_0 = 0.01$, nơi hệ số góc của trường trôi ngược tại $t = 0$ lên tới $1 - 2/0.01 = -199$, và so sánh từng phần dôi với độ rộng đích $0.1$. Giá trị $\rho$ tối ưu dịch chuyển theo hướng nào? Kết quả đó gợi ý điều gì khi xử lý dữ liệu có phương sai rất nhỏ theo một số phương nhất định? (:numref:`sec_diffusion-samplers` dồn dày bước của các bộ lấy mẫu ảnh về vùng nhiễu thấp bằng lưới quy luật lũy thừa theo mức nhiễu.)
   :exlabel:`ex_mdl-fokker-planck-probability-flow-step-placement`

<!--en:fffb6fde-->
1. [extended] **Sai lệch tiên nghiệm: ODE so với SDE.** ●● Các bộ lấy mẫu thực tế khởi tạo từ phân phối tham chiếu $q_T = \mathcal{N}(0, 1)$ thay vì $p_T$ chính xác. Bài tập mở rộng này so sánh cách SDE ngược và ODE dòng xác suất ngược truyền sai lệch tiên nghiệm đó về $t = 0$. Hãy sử dụng cặp trọng số lệch $w=(0.8, 0.2)$ của thí nghiệm lấy mẫu ngược trong :numref:`sec_mdl-time-reversal` giúp $p_T$ khác biệt rõ rệt với $q_T$ khi $T$ nhỏ: truyền `**uneven` vào `p_t`, `score_t`, `mixture_cdf` và `sample_p0`, đồng thời truyền `score=lambda x, t: score_t(x, t, **uneven)` vào `pf_velocity`.
    1. Hãy chạy SDE ngược của Anderson như trong bài học cùng ODE dòng xác suất ngược thời gian dùng bước Heun, cả hai cùng xuất phát từ $q_T$, ứng với các chân trời $T \in \{0.25, 0.5, 1, 2, 3\}$ và kích thước bước $\Delta t = 0.005$. Hãy ghi lại tỷ phần mẫu có $x < 0$ so với giá trị chuẩn $0.8$. Lần chạy SDE tại $T = 3$ chính là thí nghiệm trong bài học.
    1. Định lý Anderson đúng cho toàn bộ quá trình ngẫu nhiên: khi xuất phát cố định tại $X_T = y$, SDE ngược sinh ra $X_0 \sim p(x_0 \mid x_T = y)$. Hãy dùng tính chất này để dự đoán khối lượng nhánh trái của SDE dưới dạng kỳ vọng theo $y \sim q_T$ của một xác suất thành phần hậu nghiệm tại $p_T$ (:eqref:`eq_mdl-dyn-mixture-score`). Đối với ODE, hãy dùng tính chất ánh xạ dòng từ $x_T$ về $x_0$ đồng biến và đưa $p_T$ về $p_0$ để dự đoán khối lượng nhánh trái từ hàm CDF chuẩn tắc cùng các hàm CDF của $p_T$ và $p_0$. Hãy tính cả hai dự đoán bằng cầu phương số và đối chiếu với số liệu đo từ mô phỏng.
    1. Gọi $q_0$ là phân phối đầu ra của bộ lấy mẫu. Hãy dùng bất đẳng thức xử lý dữ liệu trong :numref:`sec_mdl-tv-pinsker` để chứng minh rằng đầu ra của ODE thỏa mãn $D_{\textrm{KL}}(q_0 \| p_0) = D_{\textrm{KL}}(q_T \| p_T)$, trong khi đầu ra của SDE thỏa mãn $D_{\textrm{KL}}(q_0 \| p_0) \le D_{\textrm{KL}}(q_T \| p_T)$.
    1. Hãy tính $D_{\textrm{KL}}(q_T \| p_T)$ và giá trị $D_{\textrm{KL}}(q_0 \| p_0)$ của SDE bằng cầu phương số cho từng mốc $T$. Phân phối hậu nghiệm $p(x_0 \mid x_T = y)$ là một hỗn hợp Gauss hai thành phần mà tham số từng nhánh suy ra từ bài tập :exref:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`a, nên $q_0$ là một tích phân một chiều theo $y$. Tại $T = 1$, SDE đã thu nhỏ sai lệch phân kỳ đi bao nhiêu lần?
    1. Hãy lặp lại phép đo ở ý (a) tại $T = 1$ cho các bộ lấy mẫu thuộc họ :eqref:`eq_mdl-dyn-reverse-family` với $\lambda \in \{0, 0.5, 1, 2\}$. Bạn sẽ chọn bộ lấy mẫu nào khi chân trời thuận $T$ bắt buộc phải ngắn? Yếu tố nào giới hạn việc tăng $\lambda$ quá lớn khi giữ cố định kích thước bước?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`

<!--en:2c61b585-->
[Thảo luận](https://d2l.discourse.group/t/36839)

<!--en:1a871a8c-->
Phương trình Fokker–Planck, SDE ngược và dòng xác suất<br>**PDE mật độ biên · hàm điểm · khuếch tán dưới dạng vận chuyển · ODE dòng xác suất · đảo ngược thời gian Anderson**

<!--en:f650b20c-->
::: {.slide title="100 000 quỹ đạo ngẫu nhiên vẽ nên cùng một biểu đồ tần suất"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:bbe0f240-->
Dưới SDE Ornstein–Uhlenbeck $dX = -X\,dt + \sqrt{2}\,dW$, quỹ đạo của từng hạt đơn lẻ hoàn toàn không thể đoán trước. Thế nhưng thả $100{,}000$ hạt từ $x_0 = 2$ lại luôn vẽ nên đúng cùng một biểu đồ hình chuông $\mathcal{N}(2e^{-t}, 1 - e^{-2t})$ ở mọi lần chạy:

<!--en:6d088baf-->
**Từ quỹ đạo ngẫu nhiên đến mật độ tất định:** Phương trình đạo hàm riêng nào điều khiển mật độ biên $p_t(\mathbf{x})$ của đám mây SDE, và làm sao chạy ngược quá trình tiến hóa mật độ đó từ nhiễu quay về dữ liệu?

<!--en:574bcf43-->
::: {.slide title="Giải tích vector: độ phân kỳ, toán tử Laplace và tích phân từng phần"}

<!--en:b6b1294c-->
[Kiến thức toán học cơ sở]{.kicker}

<!--en:b9624fe0-->
Để chuyển bổ đề Itô trên trung bình hạt thành phương trình PDE cho $p_t(\mathbf{x})$, ta dựa vào ba toán tử giải tích nhiều biến:

<!--en:66198edd-->
- **Độ phân kỳ ($\nabla \cdot \mathbf{u} = \sum_{i=1}^d \partial_i u_i$):** Lưu lượng ròng chảy ra trên một đơn vị thể tích ($\nabla\cdot(x_1, x_2) = 2$; phép quay thuần túy $\nabla\cdot(-x_2, x_1) = 0$). Theo **định lý phân kỳ**, $\int_\Omega \nabla\cdot\mathbf{u}\,d\mathbf{x} = \oint_{\partial\Omega} \mathbf{u}\cdot\mathbf{n}\,dS$.

<!--en:b59cbca8-->
- **Toán tử Laplace ($\Delta \psi = \nabla \cdot \nabla \psi = \sum_{i=1}^d \partial_i^2 \psi$):** Đo mức độ giá trị $\psi(\mathbf{x})$ nằm thấp hơn trung bình mặt cầu cục bộ quanh nó ($\bar{\psi}_r(\mathbf{x}) - \psi(\mathbf{x}) \approx \frac{r^2}{2d}\Delta\psi(\mathbf{x})$).

<!--en:56eb066a-->
- **Tích phân từng phần:** Với các trường suy giảm nhanh ở vô cực, chuyển $\nabla\cdot$ làm đổi dấu một lần, còn chuyển $\Delta$ làm đổi dấu hai lần:
  $$\int \psi\,(\nabla\cdot\mathbf{u})\,d\mathbf{x} = -\int \nabla\psi \cdot \mathbf{u}\,d\mathbf{x}, \quad \int \psi\,\Delta p\,d\mathbf{x} = \int p\,\Delta\psi\,d\mathbf{x}$$

<!--en:cf59c634-->
::: {.slide title="Thiết lập Fokker–Planck, I: tiến hóa kỳ vọng hàm thử"}

<!--en:fbb3dd92-->
[Suy diễn dạng yếu]{.kicker}

<!--en:42d389d2-->
Một quỹ đạo SDE răng cưa $\mathbf{X}_t$ không có đạo hàm theo thời gian, nhưng kỳ vọng $\mathbb{E}[\phi(\mathbf{X}_t)]$ của bất kỳ hàm thử trơn giá compact ("hàm gờ") $\phi: \mathbb{R}^d \to \mathbb{R}$ nào cũng khả vi theo thời gian:

<!--en:c541b8d2-->
1. **Áp dụng bổ đề Itô nhiều biến:** Dọc theo $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$, số hạng hiệu chỉnh $(dW)^2 = dt$ cộng thêm $\frac{1}{2}g(t)^2\Delta\phi$:
   $$d\phi(\mathbf{X}_t) = \left(\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right)dt + g(t)\,\nabla\phi(\mathbf{X}_t) \cdot d\mathbf{W}_t$$

<!--en:e5d90590-->
2. **Lấy kỳ vọng trên toàn bộ các quỹ đạo:** Vì tích phân Itô có kỳ vọng bằng không ($\mathbb{E}[\int g\nabla\phi \cdot d\mathbf{W}] = 0$), số hạng ngẫu nhiên triệt tiêu hoàn toàn:
   $$\frac{d}{dt}\mathbb{E}\!\left[\phi(\mathbf{X}_t)\right] = \mathbb{E}\!\left[\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right]$$

<!--en:0e60aa0e-->
::: {.slide title="Thiết lập Fokker–Planck, II: tích phân từng phần"}

<!--en:4fd84fb0-->
[PDE cho hàm mật độ]{.kicker}

<!--en:ab315503-->
Chuyển các đạo hàm khỏi hàm thử $\phi(\mathbf{x})$ sang mật độ $p_t(\mathbf{x})$ bằng tích phân từng phần cho ta **PDE Fokker–Planck**:

<!--en:6e5180dc-->
- **Hai toán tử đối nghịch:** Toán tử bậc nhất **tải vận** $-\nabla\cdot(\mathbf{f}p_t)$ cuốn khối lượng đi theo trường trôi $\mathbf{f}$, trong khi toán tử bậc hai **khuếch tán** $\tfrac12 g^2\Delta p_t$ san phẳng các đỉnh nhọn lấp xuống vùng thung lũng.

<!--en:6d56de9e-->
::: {.slide title="Tải vận so với khuếch tán và phương trình truyền nhiệt"}

<!--en:9a713599-->
[Diễn giải vật lý]{.kicker}

<!--en:66024b42-->
Mỗi toán tử ở vế phải của $\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ đổi kích thước đám mây xác suất theo một cơ chế bổ trợ nhau:

<!--en:118e9e58-->
- **Tải vận ($-\nabla\cdot(\mathbf{f}p_t)$):** Vận chuyển trôi tất định bậc nhất, làm tăng mật độ tại mọi nơi trường vector $\mathbf{f}$ đưa khối lượng xác suất đi vào hộp nhỏ nhiều hơn đi ra.

<!--en:fa237b86-->
- **Khuếch tán ($\frac{1}{2}g(t)^2\Delta p_t$):** Làm trơn Laplace bậc hai, chính là hiệu chỉnh Itô $(dW)^2 = dt$ biểu hiện ở cấp độ mật độ, giúp hạ thấp các đỉnh ($\Delta p_t < 0$) và bồi đầy các thung lũng ($\Delta p_t > 0$).

<!--en:bee3c388-->
- **Phương trình truyền nhiệt ($\mathbf{f} = \mathbf{0}$):** Tắt trường trôi để lại $\partial_t p_t = \frac{1}{2}g(t)^2\Delta p_t$. Mọi phân phối Gauss đẳng hướng $\mathcal{N}(\mathbf{m}, v_t\mathbf{I})$ đều là nghiệm với phương sai tăng tuyến tính $v_t = v_0 + \int_0^t g(\tau)^2\,d\tau$ (tại $x=0, t=1, g=1$, cả $\partial_t p$ lẫn $\frac{1}{2}\partial_{xx}p$ đều bằng $-\frac{1}{2\sqrt{2\pi}} \approx -0.1995$).

<!--en:74e1d709-->
::: {.slide title="Hệ ODE mômen Gauss cho quá trình Ornstein–Uhlenbeck"}

<!--en:22211144-->
[Khép kín mômen chính xác]{.kicker}

<!--en:e4dbf22a-->
Thế dạng nghiệm Gauss $p(x, t) = \mathcal{N}(x; m(t), v(t))$ vào PDE Fokker–Planck của quá trình OU 1D $\partial_t p = \theta\partial_x(xp) + \tfrac12 g^2\partial_{xx}p$ giúp rút gọn PDE về hai ODE vô hướng:

<!--en:07c60fda-->
- **Cân bằng dừng ($\dot{m} = \dot{v} = 0$):** Tại $m_\infty = 0$ và $v_\infty = \frac{g^2}{2\theta}$, lực nén hướng tâm của trường trôi cân bằng chính xác với độ tỏa khuếch tán Laplace hướng ra ngoài tại mọi điểm.

<!--en:bbeed52a-->
::: {.slide title="Tính tuyến tính của Fokker–Planck và phân phối biên hỗn hợp"}

<!--en:2ce89724-->
[Bài toán chuẩn hai đỉnh]{.kicker}

<!--en:354e9947-->
Vì PDE Fokker–Planck tuyến tính theo $p_t$, mọi hỗn hợp lồi của các nghiệm Gauss $p_0(x) = \sum_k w_k \mathcal{N}(x; \mu_k, v_{0,k})$ đều tiến hóa bằng cách áp dụng độc lập hệ ODE mômen cho từng thành phần:

<!--en:2aae11fc-->
Nhân đôi lưới không gian từ $4{,}001$ lên $8{,}001$ điểm làm phần dư PDE sai phân trung tâm giảm đi đúng $4.0\times$ tại mọi thời điểm $t$, xác nhận tốc độ hội tụ bậc hai về số không của lược đồ rời rạc.

<!--en:7eb37a64-->
::: {.slide title="Hàm điểm: hướng leo dốc trên logarit mật độ"}

<!--en:80f5b137-->
[Trường hàm điểm]{.kicker}

<!--en:fb066839-->
**Hàm điểm** của mật độ xác suất $p_t(\mathbf{x})$ là gradient của logarit mật độ theo biến trạng thái $\mathbf{x}$:

<!--en:33ece05f-->
- **Hàm điểm của phân phối Gauss là lò xo tuyến tính:** Với $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf{I})$,
  $$\nabla_{\mathbf{x}}\log p(\mathbf{x}) = -\frac{\mathbf{x} - \boldsymbol{\mu}}{v}$$
  kéo các hạt hướng về tâm trung bình $\boldsymbol{\mu}$ với độ cứng $1/v$.

<!--en:7a48d211-->
- **Điểm tới hạn và vùng đuôi:** Trường $\mathbf{s}_t(\mathbf{x}) = \mathbf{0}$ tại các đỉnh, cực tiểu địa phương và điểm yên ngựa của $p_t$, trong khi $\|\mathbf{s}_t(\mathbf{x})\|$ lớn nhất ở vùng thung lũng mật độ thấp và vùng đuôi xa nơi $\log p_t$ biến thiên dốc nhất.

<!--en:1a6a452e-->
::: {.slide title="Hàm điểm dạng đóng của hỗn hợp Gauss"}

<!--en:8449628a-->
[Lò xo đánh trọng số hậu nghiệm]{.kicker}

<!--en:93d47b2a-->
Đối với mật độ hỗn hợp $p(x) = \sum_k w_k N_k(x)$ gồm các thành phần Gauss $N_k(x) = \mathcal{N}(x; \mu_k, v_k)$, lấy đạo hàm $\log p(x)$ biểu diễn hàm điểm thành trung bình có trọng số hậu nghiệm của lực kéo từng lò xo thành phần:

<!--en:30f4e3e3-->
- **Công thức hai đỉnh đối xứng ($w_1 = w_2 = \frac{1}{2}$, $\mu_k = \pm\mu$, $v_k = v_0$):** Các xác suất hậu nghiệm rút gọn về hàm sigmoid logistic, cho hàm điểm dạng tang hyperbol:
  $$s_0(x) = \frac{\mu\tanh(\mu x / v_0) - x}{v_0} = 8\tanh(8x) - 4x \qquad (\mu = 2, v_0 = 0.25)$$

<!--en:ab63569d-->
- **Tiêu chuẩn hai đỉnh:** Gốc tọa độ $x = 0$ có hệ số góc $s_0'(0) = \frac{\mu^2 - v_0}{v_0^2} = 60 > 0$ (ứng với cực tiểu mật độ ngăn cách hai đỉnh quanh $\approx \pm 2$ bất cứ khi nào $\mu^2 > v_0$; hai đỉnh chập làm một khi $\mu_t^2 \le v_t$).

<!--en:9bb70960-->
::: {.slide title="Kiểm chứng hàm điểm hỗn hợp và hình học vùng thung lũng"}

<!--en:1b718c47-->
[Kiểm chứng số]{.kicker}

<!--en:fa3b70a1-->
Đối chiếu hàm điểm tổng quát dùng xác suất hậu nghiệm softmax `score_t(x, 0)` với công thức giải tích `tanh` xác nhận hai bên trùng khít tới ngưỡng chính xác máy và làm nổi bật lực kéo phục hồi rất dốc ngang qua thung lũng trung tâm:

<!--en:5a12088d-->
::: {.slide title="Bảo toàn xác suất và phương trình liên tục"}

<!--en:2697c2dd-->
[Vận chuyển tất định]{.kicker}

<!--en:c8b69982-->
Khi các hạt chuyển động tất định dọc theo trường vận tốc ODE $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$, khối lượng xác suất được bảo toàn. Thông lượng đi qua một đơn vị diện tích mặt chắn trong một đơn vị thời gian là **dòng mật độ xác suất** $\mathbf{j}(\mathbf{x}, t) = q_t(\mathbf{x})\mathbf{u}(\mathbf{x}, t)$:

<!--en:a1d92721-->
- **Cân bằng khối lượng dạng tích phân:** Theo định lý phân kỳ, tốc độ biến thiên xác suất bên trong miền $\Omega$ bất kỳ bằng đối số của lưu lượng ròng thoát qua biên:
  $$\frac{d}{dt}\int_\Omega q_t\,d\mathbf{x} = -\oint_{\partial\Omega} \mathbf{j}\cdot\mathbf{n}\,dS = -\int_\Omega \nabla\cdot(q_t\mathbf{u})\,d\mathbf{x}$$

<!--en:cb5f3398-->
- **Phương trình liên tục:** Bảo toàn tại từng điểm đòi hỏi:
  $$\partial_t q_t + \nabla \cdot (q_t\,\mathbf{u}) = 0$$

<!--en:f70beae0-->
- **Logarit mật độ dọc theo đường đặc trưng:** Khai triển $\nabla\cdot(q_t\mathbf{u}) = \mathbf{u}\cdot\nabla q_t + q_t\nabla\cdot\mathbf{u}$ khôi phục quy tắc vết Liouville $\frac{d}{dt}\log q_t(\mathbf{x}(t)) = -\nabla\cdot\mathbf{u}(\mathbf{x}(t), t)$.

<!--en:0b4439a1-->
::: {.slide title="Đồng nhất thức then chốt: viết lại khuếch tán thành vận chuyển"}

<!--en:299904ec-->
[Bắc cầu giữa SDE và ODE]{.kicker}

<!--en:d0798315-->
Dùng hằng đẳng thức $\nabla p_t = p_t\nabla\log p_t$ giúp chuyển toán tử Laplace bậc hai $\tfrac12 g^2\Delta p_t$ thành độ phân kỳ vận chuyển bậc nhất:

<!--en:5fbb5b45-->
- **Vận tốc dòng xác suất $\mathbf{u}_t$:** Ở cấp độ mật độ biên, các va chạm Brown ngẫu nhiên tác động giống hệt một trường vận tốc tất định $-\tfrac12 g^2\nabla\log p_t$ đẩy xác suất trôi xuống dốc mật độ.

<!--en:90d206d8-->
::: {.slide title="Ví dụ minh họa: giải phương trình truyền nhiệt dưới dạng dòng"}

<!--en:a8607d2b-->
[Dòng xác suất hướng ra ngoài]{.kicker}

<!--en:07448e14-->
Xét chuyển động Brown thuần túy ($\mathbf{f} = \mathbf{0}, g = 1$) xuất phát từ $p_0 = \mathcal{N}(0, v_0)$, có nghiệm $p_t = \mathcal{N}(0, v_t)$ với $v_t = v_0 + t$ và hàm điểm $\nabla\log p_t(x) = -x/v_t$:

<!--en:2665687d-->
- **Vận tốc dòng hướng ra ngoài:**
  $$u_t(x) = -\frac{1}{2}g^2\nabla\log p_t(x) = \frac{x}{2v_t} = \frac{x}{2(v_0 + t)}$$

<!--en:00c4231c-->
- **Quỹ đạo ODE chính xác:** Tách biến phương trình $\dot{x} = \frac{x}{2(v_0 + t)}$ cho các tia trơn không cắt nhau:
  $$x(t) = x(0)\sqrt{\frac{v_0 + t}{v_0}}$$

<!--en:74eac005-->
- **Cùng biểu đồ tần suất, khác quỹ đạo hạt:** Với $v_0 = 1$ tại $t = 3$, ODE kéo giãn tất định mọi hạt theo tỷ lệ $\sqrt{4} = 2\times$, khớp đúng phân phối biên $\mathcal{N}(0, 4)$ của các quỹ đạo Brown răng cưa.

<!--en:6bdf1eea-->
::: {.slide title="Mô phỏng dòng nhiệt: xung Brown so với ODE Heun"}

<!--en:1b718c47-2-->
[Kiểm chứng số]{.kicker}

<!--en:4fcb6a25-->
Xuất phát từ $20{,}000$ mẫu rút $z \sim \mathcal{N}(0, 1)$, phép cộng số gia Brown $\mathcal{N}(0, 3)$ và phép tích phân $\dot{x} = \frac{x}{2(1+t)}$ bằng phương pháp Heun đều sinh ra đám mây $\mathcal{N}(0, 2^2)$ tại $T = 3$:

<!--en:4ba932b1-->
::: {.slide title="ODE dòng xác suất: bản song sinh tất định của SDE"}

<!--en:44f0b790-->
[ODE dòng xác suất]{.kicker}

<!--en:f9862ba6-->
Với mọi SDE $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$, lập một ODE có trường vận tốc $\mathbf{u}_t$ sẽ tạo ra một quá trình tất định chia sẻ đúng cùng mật độ biên $p_t(\mathbf{x})$ tại mọi thời điểm $t \in [0, T]$:

<!--en:0a70aa1a-->
- **Vì sao mật độ biên trùng khít:** Vì $\mathbf{u}_t$ thỏa mãn $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$, mật độ ODE $q_t$ và mật độ SDE $p_t$ tuân theo cùng một phương trình liên tục từ điều kiện đầu $q_0 = p_0$, nên $\log q_t$ và $\log p_t$ biến thiên với cùng tốc độ $-\nabla\cdot\mathbf{u}_t$ dọc theo mọi quỹ đạo đặc trưng.

<!--en:0cd4e6b1-->
- **Tính hàm hợp lý chính xác:** Tích phân quy tắc vết Liouville từ $0$ đến $T$ biến mọi mô hình khuếch tán dựa trên hàm điểm thành một dòng chuẩn hóa liên tục:
  $$\log p_0(\mathbf{x}(0)) = \log p_T(\mathbf{x}(T)) + \int_0^T \nabla \cdot \mathbf{u}_t(\mathbf{x}(t))\,dt$$

<!--en:8bfbe9b3-->
::: {.slide title="So sánh mật độ biên SDE và PF-ODE trên phân phối hỗn hợp"}

<!--en:e8c39627-->
[Tiến hóa hai đỉnh]{.kicker}

<!--en:119bdd86-->
Cho tiến hóa $20{,}000$ hạt từ hỗn hợp hai đỉnh $p_0 = \frac{1}{2}\mathcal{N}(-2, 0.25) + \frac{1}{2}\mathcal{N}(2, 0.25)$ bằng Euler–Maruyama trên SDE OU so với phương pháp Heun trên ODE dòng xác suất:

<!--en:acb3b65f-->
::: {.slide title="So sánh mật độ biên SDE và PF-ODE trên phân phối hỗn hợp (tiếp)"}

<!--en:e8c39627-2-->
[Tiến hóa hai đỉnh]{.kicker}

<!--en:9bac3446-->
Vì sao `KS(ODE)` giữ nguyên giá trị tại mọi $t$? Trong không gian 1D, ánh xạ dòng ODE $\Phi_t$ đồng biến ngặt và ánh xạ hàm CDF thực $F_0$ sang $F_t$, nên nó vận chuyển nguyên vẹn các phân vị thực nghiệm của mẫu ban đầu mà không cộng thêm nhiễu lấy mẫu lại ngẫu nhiên.

<!--en:9efce19b-->
::: {.slide title="Đảo ngược thời gian: đi ngược lại họ mật độ biên thuận"}

<!--en:d10dc090-->
[Đảo ngược sinh mẫu]{.kicker}

<!--en:438bd955-->
SDE thuận làm trơn dữ liệu $p_0$ thành nhiễu $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$ (chập hai đỉnh tại $t^* \approx 0.78$). Làm sao ta chạy quá trình từ phải sang trái ($t: T \to 0$) để sinh dữ liệu từ nhiễu?

<!--en:61e7dca1-->
- **Vì sao giải ngược dòng nhiệt khả thi tại đây:** Giải ngược phương trình truyền nhiệt thuần túy $\partial_t p = \frac{1}{2}g^2\Delta p$ từ một mật độ cuối tùy ý là bài toán đặt không chỉnh. Nhưng ở đây họ mật độ biên thuận $p_t$ **đã được cố định sẵn**, và hàm điểm $\nabla\log p_t$ của chúng cung cấp đúng lực phục hồi leo dốc để hoàn tác quá trình làm trơn.

<!--en:611653a0-->
::: {.slide title="Quy tắc Bayes vô cùng bé trên một bước lùi đơn lẻ"}

<!--en:307dbea5-->
[Thiết lập trường trôi ngược]{.kicker}

<!--en:c3c4c136-->
Theo quy tắc Bayes, $p(\mathbf{x}_t = \mathbf{x} \mid \mathbf{x}_{t+\tau} = \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{x})\,p_t(\mathbf{x})$. Khai triển $\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y})\cdot\nabla\log p_t(\mathbf{y})$ rồi phần bù bình phương trên số mũ Gauss làm dịch chuyển kỳ vọng bước lùi thêm $+g^2\tau\nabla\log p_t(\mathbf{y})$, dẫn tới **SDE ngược thời gian của Anderson** ($t : T \to 0$):

<!--en:3b6c243a-->
::: {.slide title="SDE ngược thời gian của Anderson và hệ số hai"}

<!--en:342b2927-->
[Khuếch tán ngược thời gian]{.kicker}

<!--en:b7318c67-->
Lấy giới hạn liên tục $\tau \to 0$ cho ta **SDE ngược thời gian của Anderson**, tích phân lùi từ $t = T$ về $t = 0$:

<!--en:375ab9e9-->
- **Đồng hồ đảo ngược chạy tiến ($\bar{t} = T - t \in [0, T]$):** Bước tiến theo $\bar{t}$ ($d\bar{t} = -dt > 0$) đổi dấu trường trôi tất định nhưng giữ nguyên biên độ nhiễu $g$:
  $$d\mathbf{Y}_{\bar{t}} = \Big[-\mathbf{f}(\mathbf{Y}_{\bar{t}}, T - \bar{t}) + g(T - \bar{t})^2\,\nabla\log p_{T-\bar{t}}(\mathbf{Y}_{\bar{t}})\Big]\,d\bar{t} + g(T - \bar{t})\,d\mathbf{W}_{\bar{t}}$$

<!--en:4f8a437d-->
- **Kiểm tra nhanh trên quá trình OU dừng ($p_t \equiv \mathcal{N}(0, 1)$, $f = -x$, $g = \sqrt{2}$, $s_t = -x$):**
  - **ODE dòng xác suất:** $u_t(x) = f - \frac{1}{2}g^2 s_t = -x - 1(-x) = 0$ (các hạt đứng yên).
  - **SDE ngược theo $\bar{t}$:** Trường trôi là $-f + g^2 s_t = +x + 2(-x) = -x$ đi kèm nhiễu $\sqrt{2}$ (quá trình OU dừng là đảo ngược thời gian của chính nó). Nếu chỉ dùng $\frac{1}{2}g^2$ thì trường trôi ngược bằng $0$ và đám mây sẽ tản mát vô hạn như chuyển động Brown tự do.

<!--en:20c708bf-->
::: {.slide title="Họ bộ lấy mẫu ngược tham số λ có chung mật độ biên"}

<!--en:d97b7a5b-->
[Thống nhất bộ lấy mẫu ODE và SDE]{.kicker}

<!--en:751d3f38-->
Vì sao SDE ngược lại mang hệ số hiệu chỉnh hàm điểm **gấp đôi** ($g^2\nabla\log p_t$) so với ODE dòng xác suất ($\frac{1}{2}g^2\nabla\log p_t$)? Cả hai đều thuộc cùng một họ quá trình ngược một tham số có biên độ nhiễu $\lambda g$ ($\lambda \ge 0$):

<!--en:ef5e0dcb-->
- **Trường trôi của họ quá trình ngược ($t: T \to 0$):**
  $$\mathbf{b}_\lambda(\mathbf{x}, t) = \mathbf{f}(\mathbf{x}, t) - \frac{1 + \lambda^2}{2}g(t)^2\,\nabla\log p_t(\mathbf{x})$$

<!--en:486ec2b8-->
- **Vì sao cần đủ hai nửa hiệu chỉnh:** Trên đồng hồ đảo ngược $\bar{t} = T - t$, nửa thứ nhất $+\frac{1}{2}g^2\nabla\log p_t$ hoàn tác tác động làm trơn Fokker–Planck của chiều thuận ($\lambda = 0$, tức **ODE dòng xác suất**). Khi bơm thêm nhiễu ngược $\lambda g\,d\mathbf{W}_{\bar{t}}$, quá trình ngược tự gây ra thêm độ làm trơn Laplace mới $+\frac{\lambda^2}{2}g^2\Delta p_t$, đòi hỏi thêm lực kéo leo dốc $+\frac{\lambda^2}{2}g^2\nabla\log p_t$ để bù trừ ($\lambda = 1$, tức **SDE ngược của Anderson**).

<!--en:ad0689b9-->
::: {.slide title="Sinh các đỉnh bất đối xứng từ nhiễu tiên nghiệm đối xứng"}

<!--en:4b09b2eb-->
[Lấy mẫu ngược thời gian]{.kicker}

<!--en:3d27183e-->
Khởi tạo $20{,}000$ hạt từ nhiễu tiên nghiệm đối xứng $\mathcal{N}(0, 1)$ tại $T = 3$ rồi tích phân SDE ngược của Anderson lùi về $t = 0$ trên phân phối hỗn hợp **lệch trọng số** $p_0 = 0.8\,\mathcal{N}(-2, 0.25) + 0.2\,\mathcal{N}(2, 0.25)$:

<!--en:537810b7-->
::: {.slide title="Sinh các đỉnh bất đối xứng từ nhiễu tiên nghiệm đối xứng (tiếp)"}

<!--en:4b09b2eb-2-->
[Lấy mẫu ngược thời gian]{.kicker}

<!--en:300ee2e5-->
- **Khi nào hàm điểm phân bổ tỷ trọng hai đỉnh 80% / 20%?**
  - **Không phải tại $t = 0$:** Trong từng đỉnh, $r_k(x) \in \{0, 1\}$ nên $s_0(x) \approx -(x \pm 2)/0.25$ hoàn toàn mù trước cặp trọng số trộn $(0.8, 0.2)$.
  - **Không phải tại $t = 3$:** Hai thành phần chồng khít gần $\mathcal{N}(0, 1)$ nên lực kéo hai lò xo gần như trùng nhau.
  - **Ở mức nhiễu trung gian ($t \approx 1$):** Điểm phân thủy cân bằng xác suất hậu nghiệm $x_t^* = \frac{v_t}{2m_t}\ln\frac{0.8}{0.2}$ quét ngang qua $+0.85$, lái các hạt tại $x \in (0, 0.85)$ sang đỉnh trái nặng hơn ngay khi hai đỉnh tách nhau.

<!--en:a76fd3fa-->
::: {.slide title="Độ chệch rời rạc hóa và cách đặt bước gần t = 0"}

<!--en:183c9730-->
[Nơi các bước bộ giải quyết định chất lượng]{.kicker}

<!--en:e061e2ab-->
Theo dõi hệ thức truy hồi phương sai chính xác của Euler–Maruyama ngược trên một đỉnh Gauss đơn lẻ $\mathcal{N}(2, 0.25)$ ($\text{true width} = 0.5$) giúp cô lập độ chệch rời rạc hóa mà không lẫn nhiễu Monte Carlo:

<!--en:c6a19b9b-->
- **97% độ chệch xuất phát từ miền $t \le 0.5$:** Chia mịn bước gấp $10\times$ chỉ riêng trên một phần sáu chặng cuối của lượt chạy ngược ($t \in [0, 0.5]$) cắt giảm phần dôi độ rộng từ $0.0047$ xuống chỉ còn $0.0006$.

<!--en:c6ac5a24-->
- **Hai nguyên nhân cộng hưởng:** (1) Hệ số góc trường trôi ngược $\kappa_t = \theta - g^2/v_t$ dốc nhất tại $t = 0$ ($1 - 2/0.25 = -7$ so với $-1$ gần $t = T$), và (2) sai số phát sinh sớm ở $t$ lớn bị co nhỏ qua mọi thừa số bước kế tiếp $(1 + \kappa_t\Delta t)^2 < 1$, trong khi sai số gần $t = 0$ truyền thẳng ra đầu ra không suy giảm.

<!--en:18ffc04c-->
::: {.slide title="Kiểm tra khái niệm: Fokker–Planck, hàm điểm và đảo ngược thời gian"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:46ed138e-->
Hãy kiểm tra mức độ nắm vững tiến hóa mật độ và các quá trình ngược thời gian:

<!--en:281303fa-->
1. **Hàm điểm của phân phối Gauss hẹp:** Với $p(x) = \mathcal{N}(x; 3, 0.1^2)$, giá trị hàm điểm $s(x) = \nabla_x \log p(x)$ tại $x = 3.2$ bằng bao nhiêu và chỉ theo hướng nào?

<!--en:15889d86-->
2. **Tùy biến mức nhiễu ngược ($\lambda = \sqrt{3}$):** Nếu một bộ lấy mẫu ngược thời gian cho $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ bơm nhiễu có biên độ $\sqrt{3}\,g$, nó phải dùng trường trôi $\mathbf{b}(\mathbf{x}, t)$ nào để bảo toàn chính xác các mật độ biên $p_t$?

<!--en:80c65ec3-->
3. **Sai lệch tiên nghiệm tại $t = T$:** Vì sao SDE ngược của Anderson ($\lambda = 1$) khôi phục cặp trọng số đỉnh $0.8 / 0.2$ khi khởi tạo từ $\mathcal{N}(0, 1)$ tại $T = 3$ chính xác hơn ODE dòng xác suất tất định ($\lambda = 0$)?

<!--en:557b98b6-->
**Đáp án:**

<!--en:75eb8786-->
1. Ta có $s(x) = -\frac{x - 3}{0.01} = -100(x - 3)$, nên $s(3.2) = -20$, hướng mạnh sang bên trái (kéo ngược về đỉnh $\mu = 3$).

<!--en:d7c5fb5b-->
2. Áp dụng công thức $\mathbf{b}_\lambda = \mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$ với $\lambda^2 = 3$ cho $\mathbf{b}_{\sqrt{3}} = \mathbf{f} - 2g^2\nabla\log p_t$.

<!--en:867a3d20-->
3. Tại chân trời hữu hạn $T = 3$, mật độ $p_T$ vẫn còn kỳ vọng $-1.2e^{-3} \approx -0.06 \ne 0$. Vì PF-ODE là một song ánh tất định, nó bảo toàn nguyên vẹn các mức phân vị CDF của phân phối khởi tạo lệch $\mathcal{N}(0, 1)$ về tận $t = 0$, trong khi nhiễu bơm vào của SDE ngược giúp khuấy trộn và gột rửa sai lệch tiên nghiệm ban đầu.

<!--en:96152d03-->
::: {.slide title="Tóm tắt: Fokker–Planck, dòng xác suất và đảo ngược thời gian"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:50c29906-->
| Phương trình / đối tượng | Dạng toán học | Vai trò trong mô hình sinh |

<!--en:95222129-->
| **PDE Fokker–Planck** | $\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ | Tiến hóa tất định của mật độ biên $p_t(\mathbf{x})$ của SDE |

<!--en:f6c3a5c8-->
| **Hàm điểm** | $\mathbf{s}_t(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_t(\mathbf{x}) = \frac{\nabla p_t(\mathbf{x})}{p_t(\mathbf{x})}$ | Chỉ hướng leo dốc trên logarit mật độ; ẩn số duy nhất cần cho đảo ngược thời gian |

<!--en:4f46bbc5-->
| **Khuếch tán dạng vận chuyển** | $\frac{1}{2}g^2\Delta p_t = \nabla\cdot\big(p_t \cdot \frac{1}{2}g^2\nabla\log p_t\big)$ | Chuyển toán tử làm trơn Laplace thành vận tốc phương trình liên tục $-\frac{1}{2}g^2\mathbf{s}_t$ |

<!--en:2ab80947-->
| **ODE dòng xác suất** | $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2\nabla\log p_t(\mathbf{x})$ | Bản song sinh tất định có cùng mọi mật độ biên $p_t$ với SDE; cho phép tính hợp lý chính xác |

<!--en:4fc36745-->
| **SDE ngược của Anderson** | $d\mathbf{X} = \big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\nabla\log p_t(\mathbf{X})\big]\,dt + g(t)\,d\bar{\mathbf{W}}$ | Sinh dữ liệu $p_0$ từ nhiễu $p_T$; hệ số $g^2$ đầy đủ hoàn tác cả nhiễu thuận lẫn nhiễu ngược |

<!--en:79a6903a-->
| **Họ bộ lấy mẫu tham số $\lambda$** | Trường trôi $\mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$, nhiễu $\lambda g$ | Nội suy liên tục giữa ODE tất định ($\lambda=0$) và SDE ngược ($\lambda=1$) |
