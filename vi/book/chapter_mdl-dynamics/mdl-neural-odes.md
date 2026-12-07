<!--en:3ec0ae36-->
# ODE nơ-ron, liên hợp và dòng liên tục

<!--en:61c098a0-->
Một khối phần dư cộng thêm một lượng hiệu chỉnh vào đầu vào của nó, và một bước của phương pháp Euler (:numref:`sec_mdl-euler-runge-kutta`) cũng vậy. Nếu mạng phần dư (:numref:`sec_resnet`) là nghiệm số của một phương trình vi phân, thì chúng ta đạt được gì khi lấy chính phương trình đó làm mô hình, và phải trả giá gì?

<!--en:280e6a9e-->
Mô hình hóa sinh cho ta một câu trả lời. Ước lượng hợp lý cực đại cần mật độ xác suất của đầu ra do mô hình sinh ra. Dòng chuẩn hóa là một mạng khả nghịch, nhờ đó mật độ này suy ra từ công thức đổi biến. Công thức đó đòi hỏi định thức của ma trận Jacobi của mạng tại mọi mẫu, tức một ma trận có $3072$ hàng đối với ảnh màu kích thước $32\times32$ điểm ảnh. Trong thời gian liên tục, định thức chuyển thành vết, và vết có thể được ước lượng chỉ bằng một lượt truyền ngược.

<!--en:e28a9e26-->
Một *ODE nơ-ron* :cite:`Chen.Rubanova.Bettencourt.ea.2018` lấy chính phương trình vi phân làm mô hình: phương trình vi phân $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ có trường vector là một mạng nơ-ron và có nghiệm tại thời điểm cuối là đầu ra. Cả việc huấn luyện lẫn việc tính mật độ của nó đều quy về tích phân thêm một phương trình nữa song song với trạng thái. Khi huấn luyện, đó là phương trình *liên hợp*, công cụ được lý thuyết điều khiển tối ưu phát triển vào thập niên 1950 để xét xem chi phí của một quỹ đạo thay đổi thế nào theo tín hiệu điều khiển :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`. Khi tính mật độ, đó là tích phân của vết ma trận Jacobi.

<!--en:7323cb06-->
So với chồng khối phần dư, mô hình này thu được ánh xạ khả nghịch, số bước không còn gắn cứng vào mô hình, gradient không cần lưu trữ kích hoạt trung gian và mật độ có thể tính được. Mỗi lợi ích đều đi kèm một điểm đánh đổi, và mục này đo lường cả bốn điểm đó: dòng trên đường thẳng không thể hoán đổi vị trí hai điểm, trường đã huấn luyện bị ràng buộc với bộ giải của nó, gradient tính mà không lưu trạng thái bị trôi số học, và ước lượng vết giá rẻ lại có nhiễu.

<!--en:039fa3d0-->
Chúng ta sẽ huấn luyện mô hình như vậy qua một bộ giải, suy ra phương pháp liên hợp và theo dõi mật độ dọc theo dòng. Hai kết quả cốt lõi cần nắm là hệ phương trình liên hợp và quy tắc vết :eqref:`eq_mdl-ode-instant-cov`, nền tảng cho hàm hợp lý của các mô hình khuếch tán; bạn đọc chỉ cần phần thứ hai có thể bắt đầu ngay từ :numref:`sec_mdl-continuous-normalizing-flows`. Các phần sau của sách không phụ thuộc vào tiểu mục bàn về bộ nhớ và độ trôi.

<!--en:a4c4b28f-->
Các ô mã bên dưới huấn luyện thông qua các bước Euler và RK4 của :numref:`sec_mdl-euler-runge-kutta`: vòng lặp `solve` thực hiện $N$ bước với kích thước $T/N$, và giá trị $T$ âm sẽ chạy trường vector ngược thời gian. Phép kiểm tra phương pháp liên hợp ở bên dưới sử dụng xoắn ốc $\mathbf A$, điểm xuất phát $\mathbf{x}_0$ và hàm mũ ma trận $e^{\mathbf Cs}=\mathbf Ve^{\boldsymbol\Lambda s}\mathbf V^{-1}$ từ :numref:`sec_mdl-odes-solvers`.

<!--en:004b65b2-->
## ODE nơ-ron

<!--en:94a4b39f-->
ODE nơ-ron là dạng giới hạn của mạng phần dư khi độ sâu của mạng chuyển thành thời gian.

<!--en:206b61be-->
### Từ khối phần dư đến mô hình liên tục

<!--en:fcc08f69-->
Hãy đặt một khối phần dư :cite:`He.Zhang.Ren.ea.2016` cạnh một bước Euler tiến của ODE $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$:

<!--en:dc80332b-->
Với $h=1$ và $\mathbf{f}(\cdot,t_l)=\mathbf{f}_{\boldsymbol\theta_l}$, hai quy tắc cập nhật có cùng công thức. Do đó, một mạng ResNet gồm các khối có trọng số khác nhau thực chất là một trường phụ thuộc thời gian được lấy mẫu tại thời điểm của từng tầng và tích phân bằng phương pháp Euler với bước đơn vị (:numref:`fig_mdl-dyn-resnet-as-euler` minh họa trường hợp mọi khối dùng chung một trường). Chân trời thời gian chính là độ sâu của mạng: mười khối sẽ tích phân trường đó đến thời điểm $10$.

<!--en:e3318bb5-->
![Trái: một chồng các khối phần dư dùng chung một trường, mỗi khối cộng nhánh học được vào nhánh nối tắt đồng nhất. Phải: cùng các phép cập nhật đó khi nhìn như các bước Euler tiến cỡ $h=1$, đặt cạnh dòng chính xác của cùng trường đó mà chúng dần trôi lệch khỏi.](../img/mdl-dyn-resnet-as-euler.svg)

<!--en:3fa3454f-->
Để lấy giới hạn, ta cố định chân trời thời gian $T$, giữ chung một vector tham số $\boldsymbol\theta$ cho mọi thời điểm và cho bước thời gian co nhỏ dần. Theo ngôn ngữ của các tầng mạng, mạng ngày càng sâu hơn trong khi lượng hiệu chỉnh ở mỗi tầng ngày càng nhỏ đi. (Trường vector vẫn có thể phụ thuộc vào $t$: mạng nhận $t$ làm đầu vào, và nhờ vậy một vector tham số duy nhất vẫn biểu diễn được các khối khác nhau.) Với $N$ bước có kích thước $h=T/N$ tại các thời điểm $t_n=nh$,

<!--en:8f3c7b5b-->
Sự hội tụ tuân theo cận sai số Euler từ :numref:`sec_mdl-euler-runge-kutta`: với một trường trơn và liên tục Lipschitz theo $\mathbf{x}$, nghiệm lặp Euler sau $N$ bước nằm trong khoảng $O(h)$ quanh nghiệm chính xác. **ODE nơ-ron** là đối tượng ở giới hạn đó: mô hình có đầu ra là nghiệm $\mathbf{x}(T)$ của $\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ với $\mathbf{x}(0)=\mathbf{x}_0$. Các tham số xác định trường vector. Bộ giải (Euler, RK4 hay phương pháp thích nghi) là lựa chọn được đưa ra sau đó; nó làm thay đổi ánh xạ tính được, chi phí và sai số, nhưng không làm thay đổi bản thân mô hình.

<!--en:78e1b1f8-->
Ánh xạ chính xác và ánh xạ tính bằng số có thể khác nhau về bản chất chứ không chỉ về độ chính xác. Trường $\dot{x}=-x$ có dòng chính xác $\Phi_t(x)=e^{-t}x$, là một song ánh trên $\mathbb{R}$ với mọi $t$. Thế nhưng một bước Euler với $h=1$ lại tính $x+1\cdot(-x)=0$ và ánh xạ mọi đầu vào về số không. Ngược lại, ánh xạ chính xác luôn là song ánh bất cứ khi nào trường liên tục theo $t$ và liên tục Lipschitz toàn cục theo $\mathbf{x}$: chạy ngược trường từ $\mathbf{x}(T)$ lại cho một bài toán có duy nhất một nghiệm, và nghiệm đó dẫn ngược về đúng điểm xuất phát (:numref:`sec_mdl-ode-existence-uniqueness`).

<!--en:8d4b2254-->
### Bảo toàn thứ tự trên đường thẳng

<!--en:d41344bf-->
Tính khả nghịch là một lợi thế, nhưng đồng thời cũng là một ràng buộc. Liệu một ODE nơ-ron có biểu diễn được ít nhất ngang bằng chồng khối phần dư đã sinh ra nó không? Trên đường thẳng thực thì không, và hình vẽ cho thấy ngay lý do. Trong mặt phẳng $(t,x)$, các quỹ đạo của một trường Lipschitz không bao giờ cắt nhau. Hai quỹ đạo muốn hoán đổi $-1$ và $1$ sẽ buộc phải gặp nhau dọc đường (phần (a) của :numref:`fig_mdl-dyn-flow-order`).

<!--en:1e2e2419-->
![(a) Trên đường thẳng, các quỹ đạo của trường Lipschitz không bao giờ cắt nhau (ở đây là $\dot x=-x$), nên ánh xạ tại thời điểm $T$ bảo toàn thứ tự; cặp nét đứt hoán đổi $-1$ và $1$ sẽ đòi hỏi hai nghiệm cùng đi qua một điểm. (b) Bước phần dư $x+f(x)$ với $f(x)=-2x$ hoán đổi hai điểm chỉ trong một bước: đó là bước Euler có $hL=2$, không phải một dòng. (c) Thêm một chiều không gian sẽ gỡ bỏ cản trở này: phép quay góc $\pi$ đưa $(x,0)$ tới $(-x,0)$ dọc theo các nửa đường tròn đi qua nhau mà không giao nhau (màu sắc như ở phần (b)).](../img/mdl-dyn-flow-order.svg)

<!--en:44369b70-->
**Mệnh đề (dòng trên $\mathbb{R}$ bảo toàn thứ tự).** *Giả sử $f(x,t)$ liên tục theo $t$ và liên tục Lipschitz toàn cục theo $x$, đồng thời ký hiệu $\Phi_t(x)$ là nghiệm tại thời điểm $t$ xuất phát từ $x$ tại thời điểm $0$. Khi đó với mọi $T>0$, ánh xạ $\Phi_T$ tăng nghiêm ngặt.*

<!--en:5f08ee53-->
**Chứng minh.** Giả sử $x<y$ nhưng $\Phi_T(x)\ge\Phi_T(y)$. Hàm $g(t)=\Phi_t(y)-\Phi_t(x)$ liên tục với $g(0)>0$ và $g(T)\le0$, nên theo định lý giá trị trung gian tồn tại $s\in(0,T]$ sao cho $g(s)=0$: hai quỹ đạo gặp nhau tại thời điểm $s$ ở một điểm $z$. Bây giờ ta cho thời gian chạy ngược từ $s$. Cả hai quỹ đạo đảo ngược $\tau\mapsto\Phi_{s-\tau}(x)$ và $\tau\mapsto\Phi_{s-\tau}(y)$ đều giải cùng bài toán giá trị đầu $\dot{w}=-f(w,s-\tau)$, $w(0)=z$, với trường vector vẫn liên tục Lipschitz. Theo định lý Picard–Lindelöf, bài toán đó chỉ có duy nhất một nghiệm, nên hai quỹ đạo đảo ngược trùng nhau, và tại $\tau=s$ điều này suy ra $x=y$, mâu thuẫn. $\blacksquare$

<!--en:566fb035-->
Chứng minh trên chỉ dựa vào một ý tưởng duy nhất: áp dụng tính duy nhất nghiệm theo chiều ngược từ thời điểm gặp nhau. Hệ quả là không có ODE nơ-ron nào trên $\mathbb{R}$ thực hiện được ánh xạ $x\mapsto-x$: ánh xạ đó đưa $-1$ sang $1$ và $1$ sang $-1$, tức làm đảo ngược thứ tự của chúng.

<!--en:b5c7fc25-->
Khối phần dư $x+f(x)$ với $f(x)=-2x$ lại thực hiện được phép đối xứng đó chỉ trong một bước (phần (b) của :numref:`fig_mdl-dyn-flow-order`). Khối này là bước Euler với $h=1$ của $\dot{x}=-2x$, phương trình có dòng chính xác $e^{-2t}x$ không bao giờ đảo thứ tự. Hai khẳng định hoàn toàn nhất quán vì một bước Euler $x+hf(x)$ của trường có hằng số Lipschitz $L$ chỉ được đảm bảo tăng khi $hL<1$: với $x>y$,

<!--en:9e0d45eb-->
biểu thức này dương khi $hL<1$. Ở đây $hL=2$, nên bước rời rạc có thể đảo ngược thứ tự. Một bước hữu hạn không phải là dòng, và mệnh đề trên không ràng buộc nó.

<!--en:7765bd2c-->
Chỉ cần thêm một chiều không gian là cản trở này biến mất. Trường quay $\dot{\mathbf{x}}=\mathbf K\mathbf{x}$ trong :numref:`sec_mdl-odes-solvers`, với $\mathbf K=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$, có dòng $e^{s\mathbf K}=\cos s\,\mathbf{I}+\sin s\,\mathbf K$ quay mặt phẳng đi một góc $s$. Nếu cho chạy nhanh gấp $\pi$ lần thành $\dot{\mathbf{x}}=\pi \mathbf K\mathbf{x}$, ánh xạ tại thời điểm một của nó là

<!--en:ebcc7ca2-->
Ánh xạ này đưa $(x,0)$ tới $(-x,0)$ dọc theo các nửa đường tròn, và các quỹ đạo đi vòng qua nhau trong mặt phẳng mà không hề gặp nhau (phần (c) của :numref:`fig_mdl-dyn-flow-order`). Bổ sung chiều không gian theo cách này được gọi là *mở rộng chiều* :cite:`Dupont.Doucet.Teh.2019`: đầu vào $x$ được nhúng thành $(x,0)$, dòng chạy trong mặt phẳng rồi đọc kết quả ở tọa độ thứ nhất. Dòng là phép sắp xếp lại không gian một cách liên tục, và trên một đường thẳng thì không có chỗ cho hai điểm lách qua nhau.

<!--en:e1d42208-->
### Huấn luyện qua bộ giải

<!--en:d63fc094-->
Lượt truyền xuôi của một ODE nơ-ron là vòng lặp gồm $N$ bước của bộ giải. Cách trực tiếp để huấn luyện nó là *rời rạc hóa rồi vi phân*: đưa bộ giải vào đồ thị tính toán, tính hàm mất mát trên $\mathbf{x}_N$ và lan truyền ngược qua các bước đã trải ra. Nếu chọn Euler làm bộ giải, chương trình chính là một mạng ResNet gồm $N$ khối dùng chung bộ trọng số, nên vi phân tự động thông thường có thể huấn luyện nó ngay.

<!--en:47a782d9-->
Chúng ta hãy thử cách này trên một bài toán cố tình chọn thật đơn giản: đưa $64$ điểm trên đường tròn đơn vị tới các điểm tương ứng trên hình elip có tâm tại $(1.5,0)$ với các bán trục $1.2$ và $0.4$, tức chỉ gồm một phép co giãn và một phép tịnh tiến. Dòng chính xác của trường affine $\dot{\mathbf{x}}=\mathrm{diag}(\ln1.2,\ln0.4)\,\mathbf{x}+\mathbf{c}$ thực hiện phép biến đổi này không có sai số với vector $\mathbf{c}$ thích hợp, nên bất kỳ sai số nào ta bắt gặp sẽ không phải do bài toán thiếu nghiệm. Liệu trường sau huấn luyện có còn chạm tới đích khi được tích phân thật chính xác, hay chỉ đúng với đúng mười bước lúc huấn luyện? Ở trường hợp đầu, quá trình huấn luyện đã tìm ra một dòng; ở trường hợp sau, nó chỉ tìm ra một chương trình mười bước.

<!--en:659806cd-->
Trường vector có một tầng ẩn gồm $32$ đơn vị tanh, hàm mất mát là sai số bình phương trung bình tại thời điểm cuối, và bộ tối ưu Adam (:numref:`sec_mdl-adaptive-stochastic-methods`) chạy toàn bộ batch từ vòng lặp $0$ đến $400$ với tốc độ học $0.05$, giảm xuống $0.005$ trong một trăm vòng cuối. Ta huấn luyện hai lần từ cùng trọng số khởi tạo: một lần qua $N=10$ bước Euler cỡ $h=0.1$, và một lần qua mười bước RK4 vốn tính giá trị trường bốn lần mỗi bước.

<!--en:09607c16-->
Cố định đường tròn nguồn `X0_ring`, hình elip đích `X1_ring` và hạt giống khởi tạo dùng chung `seed`, hàm `train` khớp trường vector `tanh` hai tầng `net` bằng cách lan truyền ngược qua 10 bước của `solve(step, net, X, 1.0, 10)` cho từng bộ giải trong `solvers`:

<!--en:8ad0ddf1-->
Cả hai giá trị mất mát đều giảm từ cỡ đơn vị xuống dưới $10^{-5}$. Nếu đánh giá theo chính hàm mất mát lúc huấn luyện, hai trường tốt ngang nhau.

<!--en:11fc4897-->
Ta tiến hành hai phép kiểm tra tiếp theo. Phép kiểm tra thứ nhất đặt thẳng câu hỏi vừa nêu: tích phân mỗi trường đã huấn luyện bằng chính bộ giải của nó với $N=100$ và $N=1000$ bước (luôn giữ $Nh=1$). Khi $N$ càng lớn, ánh xạ tính được càng tiến sát dòng chính xác tại thời điểm một của trường. Trước khi chạy ô mã, bạn hãy thử đoán điều gì sẽ xảy ra với hai sai số tại điểm cuối. Phép kiểm tra thứ hai hướng vào tính khả nghịch, lợi ích đầu tiên trong danh sách của ta. Hãy chạy trường huấn luyện bằng Euler tiến $N$ bước rồi lùi $N$ bước, sau đó đo khoảng cách giữa điểm quay về và điểm xuất phát. Một dòng chính xác sẽ đưa mọi điểm quay về đúng vị trí ban đầu.

<!--en:0f72bf5b-->
Hãy xét hành trình khứ hồi trước, ở cột cuối cùng. Điểm quay về lệch khỏi điểm đầu khoảng $0.055$ tại $N=10$, $0.0055$ tại $N=100$ và $0.00055$ tại $N=1000$, tức giảm mười lần mỗi khi tăng số bước lên mười lần. Mỗi cặp gồm một bước Euler tiến và một bước Euler lùi để lại phần dư bậc $h^2$, và $N$ cặp như vậy cộng dồn thành $O(h)$, đúng bậc hội tụ của Euler. Chạy ngược trường vector sẽ hoàn tác dòng chính xác, nhưng chỉ hoàn tác chương trình Euler ở giới hạn $h\to0$. Một chương trình Euler với $hL<1$ thực ra vẫn có ánh xạ ngược vì mỗi bước khi đó là một song ánh (bài tập :exref:`ex_mdl-odes-solvers-residual-logdet`). Tuy nhiên, ánh xạ ngược đó được tạo bởi các bước ẩn chứ không phải các bước Euler hiện với bước $-h$.

<!--en:6114031a-->
Bây giờ xét sai số tại điểm cuối. Ở đúng số bước dùng khi huấn luyện, cả hai trường đều đáp xuống cách đích vài phần nghìn. Đáng ngạc nhiên là chia bước mịn hơn lại làm trường huấn luyện bằng Euler tệ đi: sai số của nó *tăng* lên khoảng $0.02$ rồi giữ nguyên. Quá trình huấn luyện đã khớp chương trình mười bước. Dòng chính xác tại thời điểm một của trường đó – xấp xỉ bởi $N=1000$ – lệch khỏi đích $0.02$, dưới $2\%$ bán trục lớn của elip: trường này xác định một dòng nằm gần chương trình mười bước của nó chứ không trùng khít.

<!--en:83c02613-->
Trường huấn luyện bằng RK4 in ra cùng một mức sai số ở mười, một trăm và một nghìn bước. Mười bước RK4 đã tính đúng dòng của một trường trơn như vậy tới tận các chữ số hiển thị, nên khớp chương trình cũng chính là khớp dòng, và sau khi huấn luyện ta tự do chọn số bước. Trường huấn luyện qua bộ giải thô là một chương trình; trường huấn luyện qua bộ giải chính xác mới là một dòng.

<!--en:373f1702-->
Tuy nhiên, độ chính xác đó phải được chi trả ở từng vòng lặp huấn luyện. Huấn luyện qua RK4 phải tính trường vector bốn mươi lần mỗi vòng lặp và lan truyền ngược qua cả bốn mươi lần đó; huấn luyện qua Euler chỉ tốn mười lần. Dùng một trăm bước Euler hay một bộ giải bậc hai cũng chỉ thay đổi số lần tính trường chứ không đổi bản chất. Hướng thay thế là loại bỏ hẳn bộ giải khỏi vòng lặp huấn luyện: khớp trực tiếp trường vector bằng hồi quy lên các mục tiêu đã biết ở dạng đóng, chỉ tốn một lần tính trường cho mỗi mẫu để đối tượng được khớp ngay từ đầu đã là một dòng. Đây là cách mà :numref:`sec_mdl-score-matching-diffusion-flow` và :numref:`sec_mdl-flow-matching-transport` học trường vector của chúng.

<!--en:6a8a6f37-->
## Phương pháp liên hợp

<!--en:2d0e6275-->
Quá trình huấn luyện vừa rồi cho ta gradient của chương trình mười bước, trong khi chương trình và dòng hóa ra lại là hai ánh xạ khác nhau. Liệu gradient của chúng có khác nhau không? Và liệu ta có thể tính được gradient của dòng khi không có chương trình hữu hạn nào tính chính xác dòng đó?

<!--en:b0560b32-->
Câu trả lời là có, nhờ một ý tưởng vốn đã nằm sẵn trong vi phân tự động chế độ ngược. Chế độ ngược truyền đạo hàm của hàm mất mát theo kích hoạt của từng tầng ngược từ tầng sau về tầng trước; :numref:`subsec_mdl-backpropagation` đã gọi đại lượng này là liên hợp của một nút. Phương pháp liên hợp truyền đúng đại lượng ấy ngược theo thời gian, với một nút $\mathbf{x}(t)$ ứng với mỗi thời điểm. Đối tượng trung tâm của nó là *trạng thái liên hợp* $\mathbf{a}(t)=\partial\mathcal{L}/\partial\mathbf{x}(t)$, tức gradient của mất mát theo trạng thái tại thời điểm $t$, và đại lượng này hóa ra lại tuân theo một phương trình vi phân tuyến tính riêng.

<!--en:ca9aa749-->
### Trường hợp vô hướng

<!--en:9f081418-->
Trước khi phát biểu tổng quát, chúng ta giải trọn vẹn một ví dụ mà mọi đại lượng đều có dạng đóng. Xét $\dot{x}=\theta x$ với $x(0)=x_0$ và hàm mất mát $\mathcal{L}=\tfrac12x(T)^2$ tại thời điểm cuối. Tính trực tiếp, ta có $x(T)=e^{\theta T}x_0$, nên $\partial x(T)/\partial\theta=T\,x(T)$ và

<!--en:58badf27-->
Với $\theta=T=x_0=1$, giá trị này bằng $e^2=7.389$.

<!--en:ee57688a-->
Phương pháp liên hợp đi tới cùng con số đó theo một con đường khác. Một nhiễu nhỏ $\delta$ tác động vào trạng thái ở thời điểm $t$ sẽ phình thành $e^{\theta(T-t)}\delta$ ở thời điểm $T$ và làm hàm mất mát thay đổi một lượng $x(T)\,e^{\theta(T-t)}\delta$, do đó $a(t)=e^{\theta(T-t)}x(T)$. Biến liên hợp này thỏa mãn ODE $\dot{a}=-\theta a$ giải ngược từ giá trị cuối $a(T)=x(T)$, vốn là đạo hàm của hàm mất mát $\ell(x)=\tfrac12x^2$ tại $x(T)$. Một biến thiên $\delta\theta$ của tham số làm thay đổi vận tốc một lượng $x(t)\,\delta\theta$ tại mọi thời điểm vì $\partial f/\partial\theta=x$, và biến liên hợp chuyển từng nhiễu tức thời đó thành độ biến thiên của mất mát. Cộng gộp theo thời gian, ta được

<!--en:15085c72-->
Hàm dưới dấu tích phân là hằng số: $x$ tăng theo chiều thời gian xuôi, $a$ co lại theo đúng hệ số đó khi đọc theo chiều xuôi, nên tích của chúng luôn bằng $x(T)^2$ (:numref:`fig_mdl-dyn-adjoint-timeline`). Gradient chính là diện tích nằm dưới đường hằng đó.

<!--en:655bfd40-->
![Liên hợp vô hướng cho $\dot x=\theta x$ tại $\theta=1$, $x_0=1$, $T=1$: trạng thái tăng theo chiều xuôi, biến liên hợp được tích phân ngược từ gradient mất mát $a(1)=x(1)$ và tích của chúng không đổi; gradient theo tham số là phần diện tích tô đậm, $Tx(T)^2=e^2$.](../img/mdl-dyn-adjoint-timeline.svg)

<!--en:e26f1e92-->
### Phương trình liên hợp

<!--en:dfed7c73-->
Trường hợp tổng quát giữ nguyên cấu trúc của trường hợp vô hướng: một biến liên hợp chạy ngược từ gradient của hàm mất mát, và một gradient tham số lấy tích phân của biến liên hợp nhân với $\partial\mathbf{f}/\partial\boldsymbol\theta$.

<!--en:baa5bc0e-->
**Mệnh đề (hệ phương trình liên hợp).** *Giả sử $\mathbf{f}$ khả vi liên tục theo $\mathbf{x}$ và $\boldsymbol\theta$, $\mathbf{x}(t)$ là nghiệm của $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},\boldsymbol\theta,t)$ (trường $\mathbf{f}_{\boldsymbol\theta}$ với tham số được viết tường minh làm đối số) trên đoạn $[0,T]$ từ giá trị đầu cố định $\mathbf{x}(0)$, và $\mathcal{L}=\ell(\mathbf{x}(T))$ với $\ell$ khả vi. Khi đó trạng thái liên hợp thỏa mãn ODE tuyến tính*

<!--en:edd4527b-->
*được tích phân ngược từ $T$, và gradient theo tham số là tích phân*

<!--en:be73ad5f-->
*trong đó cả hai đạo hàm riêng đều được tính dọc theo quỹ đạo $(\mathbf{x}(t),\boldsymbol\theta,t)$* :cite:`Chen.Rubanova.Bettencourt.ea.2018`.

<!--en:a7705efa-->
**Chứng minh (biến phân).** Ta làm nhiễu tham số đi một lượng vô cùng bé $\delta\boldsymbol\theta$. Vì $\mathbf{f}$ thuộc lớp $C^1$, nghiệm khả vi theo $\boldsymbol\theta$, và nhiễu bậc nhất $\delta\mathbf{x}(t)$ của quỹ đạo tuân theo phương trình *tuyến tính hóa* của hệ động lực (lấy đạo hàm ODE theo $\boldsymbol\theta$ và áp dụng quy tắc dây chuyền):

<!--en:f85d4ed7-->
Định nghĩa $\mathbf{a}(t)$ bởi ODE ngược :eqref:`eq_mdl-ode-adjoint` và lấy đạo hàm tích vô hướng $\mathbf{a}^\top\delta\mathbf{x}$:

<!--en:e1f11d93-->
Các số hạng ghép cặp trạng thái triệt tiêu lẫn nhau – và ODE liên hợp được định nghĩa chính là để sự triệt tiêu đó xảy ra. Lấy tích phân từ $0$ đến $T$, sử dụng $\delta\mathbf{x}(0)=\mathbf{0}$ tại đầu mút trái:

<!--en:261acfaf-->
Vế trái là $\nabla\ell(\mathbf{x}(T))^\top\delta\mathbf{x}(T)=\delta\mathcal{L}$, độ biến thiên bậc nhất của hàm mất mát; vế phải tuyến tính theo $\delta\boldsymbol\theta$ với hệ số cho bởi :eqref:`eq_mdl-ode-adjoint-grad`. Bước còn lại là đồng nhất $\mathbf{a}$ với trạng thái liên hợp. Lặp lại lập luận trên với $\delta\boldsymbol\theta=\mathbf{0}$ và một nhiễu $\delta\mathbf{x}(s)$ bơm vào tại thời điểm $s$: tích vô hướng $\mathbf{a}^\top\delta\mathbf{x}$ khi đó không đổi trên $[s,T]$, nên $\delta\mathcal{L}=\mathbf{a}(T)^\top\delta\mathbf{x}(T)=\mathbf{a}(s)^\top\delta\mathbf{x}(s)$, suy ra nghiệm của :eqref:`eq_mdl-ode-adjoint` chính là $\partial\mathcal{L}/\partial\mathbf{x}(s)$. $\blacksquare$

<!--en:bae1c200-->
ODE ngược tuyến tính theo $\mathbf{a}$, với ma trận hệ số là chuyển vị của ma trận Jacobi. Mỗi bước của nó tính $\mathbf{a}^\top\partial\mathbf{f}/\partial\mathbf{x}$, tức một tích vector–Jacobi chỉ tốn một lượt truyền chế độ ngược qua $\mathbf{f}$ (:numref:`sec_mdl-matrix-calculus-autodiff`). Cùng lượt truyền đó trả về luôn $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$, hàm dưới dấu tích phân của gradient tham số, bất kể có bao nhiêu tham số. (Trường dùng ReLU chỉ thuộc lớp $C^1$ từng khúc nên mệnh đề không bao hàm trực tiếp, dù vi phân tự động vẫn vi phân bộ giải trải ra trên từng khúc. Các hàm kích hoạt trơn như tanh hay GELU thỏa mãn đầy đủ giả thiết.)

<!--en:5556e8f7-->
### Lan truyền ngược như liên hợp rời rạc

<!--en:1b4ded32-->
Giờ ta có thể đặt phép lan truyền ngược qua chương trình Euler song song từng dòng với ODE liên hợp. Để công thức gọn, xét trường tự trị và viết $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ cho ma trận Jacobi của nó. Vi phân chương trình $\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}(\mathbf{x}_n,\boldsymbol\theta)$ bằng quy tắc dây chuyền với $\mathbf{a}_n=\partial\mathcal{L}/\partial\mathbf{x}_n$. Ma trận Jacobi của một bước là $\mathbf{I}+h\mathbf J(\mathbf{x}_n)$, do đó

<!--en:1bcdbd46-->
Hãy so sánh công thức này với một bước Euler hiện của ODE liên hợp :eqref:`eq_mdl-ode-adjoint` lùi từ $t_{n+1}$ về $t_n$:

<!--en:cca13e9b-->
Hai phép cập nhật chỉ khác nhau ở điểm tính ma trận Jacobi: tại đầu bước xuôi $\mathbf{x}_n$ hay tại cuối bước xuôi $\mathbf{x}_{n+1}$. Tổng trong :eqref:`eq_mdl-ode-discrete-adjoint` chính là quy tắc hình chữ nhật xấp xỉ tích phân :eqref:`eq_mdl-ode-adjoint-grad`. Như vậy, lan truyền ngược qua bộ giải là một *liên hợp rời rạc*, còn áp dụng bộ giải cho ODE liên hợp là *liên hợp liên tục* đã rời rạc hóa. Tài liệu chuyên ngành gọi hai hướng này là rời rạc hóa rồi tối ưu – tức cách "rời rạc hóa rồi vi phân" trong thí nghiệm huấn luyện của ta – và tối ưu rồi rời rạc hóa :cite:`Kidger.2022`. Hướng thứ nhất cho gradient chính xác của chương trình, hướng thứ hai xấp xỉ gradient của dòng, và với phương pháp Euler hai gradient này lệch nhau ở bậc nhất theo $h$. Trong toàn bộ tiểu mục này, đây là khẳng định quan trọng nhất cần ghi nhớ.

<!--en:e8df48fa-->
Ví dụ vô hướng cho thấy đồng thời cả hai gradient. Với $\dot{x}=\theta x$, chương trình Euler cho $x_N=(1+h\theta)^Nx_0$, nên $\partial x_N/\partial\theta=Nh(1+h\theta)^{N-1}x_0=T\,x_N/(1+h\theta)$ và liên hợp rời rạc cho $\partial\mathcal{L}/\partial\theta=T\,x_N^2/(1+h\theta)$. Tại $\theta=T=x_0=1$, giá trị này là $6.116$ với $N=10$, $7.244$ với $N=100$ và $7.374$ với $N=1000$, so với giá trị chính xác $e^2=7.389$. Các độ lệch $1.27$, $0.145$ và $0.0148$ giảm đi mười lần mỗi khi $N$ tăng gấp mười.

<!--en:1a36c9c6-->
Trường xoắn ốc trong :numref:`sec_mdl-odes-solvers`, $\dot{\mathbf{x}}=\mathbf A\mathbf{x}$ với $\mathbf A=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$, cho phép thực hiện cùng phép kiểm tra đó trong không gian hai chiều với mọi thành phần đều có dạng đóng. Với trường tuyến tính, ma trận Jacobi bằng $\mathbf A$ tại mọi điểm, nên hai công thức truy hồi trình bày ở trên trùng làm một. Điều còn lại cần đo là sai số của cả hai so với dòng chính xác, khi trạng thái, biến liên hợp và tổng tích lũy đều tính bằng Euler.

<!--en:d975588e-->
Lấy $\boldsymbol\theta$ là các phần tử của $\mathbf A$ và $\mathcal{L}=\tfrac12\|\mathbf{x}(T)\|^2$. Quỹ đạo là $e^{\mathbf At}\mathbf{x}_0$, biến liên hợp là $\mathbf{a}(t)=e^{\mathbf A^\top(T-t)}\mathbf{x}(T)$ (nghiệm của $\dot{\mathbf{a}}=-\mathbf A^\top\mathbf{a}$), và vì $\partial\mathbf{f}/\partial A_{ij}=x_j\mathbf{e}_i$, công thức gradient :eqref:`eq_mdl-ode-adjoint-grad` trở thành $\partial\mathcal{L}/\partial \mathbf A=\int_0^T\mathbf{a}(t)\,\mathbf{x}(t)^\top dt$.

<!--en:6bc091a1-->
Ô mã bên dưới lập trình thủ công lượt quét ngược :eqref:`eq_mdl-ode-discrete-adjoint` ứng với $T=2$. Dòng kết quả đầu tiên đối chiếu lượt quét ngược này với sai phân hữu hạn trung tâm của cùng chương trình ở $N=1000$ bước; phép thử này chỉ nhằm xác nhận ta đã lập trình đúng lượt quét. Khoảng cách thực sự đáng quan tâm là khoảng cách tới gradient của dòng chính xác. Để đo khoảng cách đó, ô mã tính tích phân liên hợp liên tục bằng quy tắc hình thang trên $2000$ khoảng chia, với $\mathbf{a}$ và $\mathbf{x}$ lấy từ hàm mũ ma trận, rồi so sánh với liên hợp rời rạc tại ba mức số bước.

<!--en:5288d26e-->
Lượt quét ngược khớp với sai phân hữu hạn tới khoảng $10^{-10}$, đúng bằng ngưỡng chính xác của bản thân phép sai phân. Độ lệch của nó so với gradient của dòng giảm lần lượt từ $2.9\times10^{-2}$ xuống $2.8\times10^{-3}$ rồi $2.8\times10^{-4}$, giảm mười lần mỗi khi tăng $N$ gấp mười, giống hệt trường hợp vô hướng.

<!--en:96b45bd4-->
### Bộ nhớ và độ trôi

<!--en:1ae882e5-->
ODE liên hợp cần giá trị $\mathbf{x}(t)$ tại mỗi bước lùi vì ma trận Jacobi được tính tại đó. Có hai cách cung cấp trạng thái này. Cách thứ nhất là lưu toàn bộ trạng thái chiều xuôi như lan truyền ngược vẫn làm, tốn bộ nhớ tỷ lệ với $N$. Cách thứ hai là tích phân ngược lại $\dot{\mathbf{x}}=\mathbf{f}$ từ $\mathbf{x}(T)$ song song với $\mathbf{a}$, giúp giữ bộ nhớ không đổi theo $N$ với cái giá là tính thêm trường vector một lần ở mỗi bước. Lựa chọn thứ hai nghe có vẻ quá hời, và ví dụ nhỏ nhất sẽ cho thấy ngay lý do: nó khuếch đại sai số.

<!--en:3b047a94-->
Với $\dot{x}=-\lambda x$ và $\lambda>0$, phép tích phân ngược giải phương trình $\dot{x}=+\lambda x$. Do đó, một sai số tuyệt đối $\delta$ trong giá trị lưu trữ $x(T)$ sẽ phình thành $e^{\lambda T}\delta$ khi lùi về tới $t=0$.

<!--en:0549bb3b-->
Sai số $\delta$ lớn cỡ nào? Hãy hình dung một trạng thái gồm hai mode. Một mode tắt dần với tốc độ $\lambda=50$, tức tốc độ nhanh trong ví dụ hệ cứng của :numref:`sec_mdl-stiffness-implicit`, còn mode kia hầu như đứng yên. Giả sử mode nhanh hướng dọc theo đường chéo để tọa độ nào cũng chứa một phần của nó. Tới thời điểm $T$, mode nhanh đã tắt hẳn, các tọa độ được lưu có độ lớn cỡ đơn vị, và dấu phẩy động độ chính xác kép làm tròn mỗi tọa độ ở mức khoảng $10^{-16}$. Phép làm tròn không hề phân biệt các mode: một phần sai số nằm dọc theo phương nhanh, nên $\delta\approx10^{-16}$. Điểm xuất phát khôi phục lại khi đó bị lệch $2.7\times10^{-11}$ tại $T=0.25$, lệch $7\times10^{-6}$ tại $T=0.5$ và lệch tới $5\times10^{5}$ tại $T=1$, lớn hơn cả chính trạng thái. Số dấu phẩy động độ chính xác kép chỉ mang khoảng mười sáu chữ số có nghĩa, trong khi hệ số $e^{50}\approx5\times10^{21}$ vượt quá con số đó tới năm chữ số. Bài tập :exref:`ex_mdl-odes-solvers-backward-reconstruction` đo trực tiếp tốc độ phình sai số này.

<!--en:967a9b07-->
Đối với trường xoắn ốc có trị riêng mang phần thực $-0.5$, hệ số khuếch đại trên khoảng $T=2$ chỉ là $e$. Một dòng co mạnh theo chiều xuôi chính là một dòng giãn mạnh theo chiều ngược, nên việc tích phân lại giúp tiết kiệm bộ nhớ nhưng phải đánh đổi bằng độ trôi. Với các trường cứng, kỹ thuật *lưu điểm kiểm tra* (:numref:`subsec_mdl-checkpointing`) là lựa chọn vững vàng hơn. Kỹ thuật này chỉ lưu trạng thái tại một vài mốc kiểm tra và tính lại các trạng thái xen giữa theo chiều xuôi xuất phát từ mốc ngay trước đó, nhờ vậy không bao giờ phải tích phân ngược chiều dòng. Nếu đặt một mốc kiểm tra sau mỗi $\sqrt N$ bước, lượt quét ngược chỉ cần giữ khoảng $2\sqrt N$ trạng thái – tức $63$ thay vì $1000$ khi $N=1000$ – với chi phí chỉ thêm một lượt truyền xuôi.

<!--en:8359a983-->
Như vậy ta có ba con đường để tính gradient. Nên dùng cách nào? Hãy dùng lan truyền ngược qua bộ giải, kết hợp lưu điểm kiểm tra khi thiếu bộ nhớ: cách này trả về gradient chính xác của chương trình thực sự được chạy. Liên hợp liên tục là giới hạn mà gradient đó hội tụ tới, đồng thời là công thức dùng để lập luận giải tích. Tích phân ngược lại trạng thái chỉ là giải pháp cuối cùng, dành riêng cho những trường không cứng.

<!--en:bf80cdb3-->
## Dòng chuẩn hóa liên tục

<!--en:5216900a-->
ODE nơ-ron dịch chuyển các điểm. Một mô hình sinh được huấn luyện bằng ước lượng hợp lý cực đại còn phải cho biết mật độ xác suất của từng đầu ra, vì vậy bây giờ chúng ta sẽ theo dõi mật độ dọc theo dòng.

<!--en:aab8ecf9-->
### Mật độ dọc theo dòng

<!--en:d9b3f234-->
Đẩy các mẫu qua một dòng sẽ biến dòng đó thành bộ sinh dữ liệu: lấy mẫu $\mathbf{x}(0)$ từ một mật độ đơn giản $p_0$ rồi tích phân. Để huấn luyện bộ sinh như vậy bằng hợp lý cực đại, ta cần mật độ của đầu ra thu được. Một *dòng chuẩn hóa* là mạng khả nghịch được huấn luyện theo cách đó, và mật độ của nó suy ra từ công thức đổi biến trong :numref:`sec_mdl-joint-distributions`: với ánh xạ khả vi khả nghịch $\mathbf{g}$ có ma trận Jacobi $\mathbf J_{\mathbf{g}}$,

<!--en:781ca0e0-->
Logarit mật độ giảm đi một lượng bằng logarit của hệ số mà $\mathbf{g}$ kéo giãn thể tích quanh $\mathbf{x}$. Một dòng chuẩn hóa ghép từ nhiều tầng cần tính một log-định thức cho mỗi tầng và mỗi mẫu. Định thức tổng quát tốn $O(d^3)$ phép toán, tức khoảng $2\times10^{10}$ phép toán với $d=3072$ của một ảnh màu $32\times32$. Vì thế, các dòng rời rạc phải giới hạn các tầng ở dạng có ma trận Jacobi tam giác – với định thức chỉ là tích đường chéo – hoặc dạng ma trận đơn vị cộng hạng thấp chẳng hạn $\det(\mathbf{I}+\mathbf{u}\mathbf{v}^\top)=1+\mathbf{v}^\top\mathbf{u}$. Cả hai loại định thức này đều chỉ tốn $O(d)$.

<!--en:86f7c172-->
Trong thời gian liên tục, công thức trở nên đơn giản hơn hẳn. Hãy bắt đầu với không gian một chiều. Trường $\dot{x}=\theta x$ trên $\mathbb{R}$ có dòng $\Phi_t(x)=e^{\theta t}x$, kéo giãn mọi khoảng theo hệ số $e^{\theta t}$. Mật độ mang theo dòng bị chia cho hệ số giãn đó, nên $\log p_t(x(t))=\log p_0(x_0)-\theta t$ và $\tfrac{d}{dt}\log p_t(x(t))=-\theta$. Đại lượng $\theta$ chính là ma trận Jacobi cỡ $1\times1$ của trường, nên cũng là vết của nó.

<!--en:99fdb001-->
Xoắn ốc là ví dụ xuyên suốt cho trường hợp hai chiều. Dòng của nó $e^{\mathbf At}=e^{-t/2}e^{t\mathbf K}$ là một phép quay nối tiếp bởi phép co bán kính theo hệ số $e^{-t/2}$ (:numref:`sec_mdl-odes-solvers`). Một hình tròn được biến thành hình tròn có bán kính gấp $e^{-t/2}$ lần ban đầu, nên diện tích của nó nhân với $e^{-t}$, và mật độ dọc theo mỗi quỹ đạo tăng lên theo hệ số $e^{t}$. Ở đây $\operatorname{tr}\mathbf A=-1$, nên tốc độ biến thiên của logarit mật độ một lần nữa lại bằng trừ của vết. :numref:`fig_mdl-dyn-divergence-volume` vẽ trường hợp này bên cạnh một trường bảo toàn diện tích và một trường làm giãn diện tích: hình tròn sẫm nhất của xoắn ốc, tại $t=1.2$, có diện tích bằng $e^{-1.2}\approx0.30$ diện tích hình tròn nhạt nhất.

<!--en:d39f283b-->
![Một hình tròn gồm các mẫu được cuốn theo dòng chính xác của ba trường tuyến tính, hiển thị tại $t=0$, $0.6$ và $1.2$ (màu càng sẫm càng muộn); đường chấm chấm là quỹ đạo của tâm. Mật độ dọc theo quỹ đạo biến đổi theo hệ số $e^{-t\operatorname{tr}\mathbf A}$: tăng lên ở nơi dòng co lại (trái, xoắn ốc), giữ nguyên dưới điểm yên ngựa bảo toàn diện tích dù hình dạng thay đổi (giữa) và giảm xuống ở nơi dòng giãn ra (phải).](../img/mdl-dyn-divergence-volume.svg)

<!--en:a7f839ca-->
### Phép đổi biến tức thời

<!--en:70769ca4-->
Cả hai ví dụ trên đều tuyến tính, và ở cả hai ví dụ logarit mật độ đều biến thiên với tốc độ bằng trừ của vết. Trường hợp tổng quát chỉ cần một tính chất của định thức: trên một bước thời gian ngắn, ánh xạ dòng nằm sát ánh xạ đồng nhất, và định thức của một ma trận gần ma trận đơn vị được quyết định bởi vết của nó.

<!--en:ecf0cd39-->
**Bổ đề.** *Với mọi ma trận vuông $\mathbf J$, ta có $\det(\mathbf{I}+h\mathbf J)=1+h\operatorname{tr}\mathbf J+O(h^2)$.*

<!--en:53f0f366-->
**Chứng minh.** Công thức hoán vị (:numref:`subsec_mdl-determinant-general`) biểu diễn định thức dưới dạng tổng có dấu trên mọi hoán vị của các tích gồm đúng một phần tử từ mỗi hàng và mỗi cột. Mọi hoán vị khác hoán vị đồng nhất đều chọn ít nhất hai phần tử nằm ngoài đường chéo chính, mỗi phần tử có bậc $O(h)$, nên đóng góp bậc $O(h^2)$. Hoán vị đồng nhất đóng góp $\prod_i(1+hJ_{ii})=1+h\sum_iJ_{ii}+O(h^2)$. $\blacksquare$

<!--en:3e83488d-->
**Mệnh đề (phép đổi biến tức thời).** *Xét $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$ với $\mathbf{f}$ khả vi liên tục theo $(\mathbf{x},t)$ và liên tục Lipschitz toàn cục theo $\mathbf{x}$, sao cho mỗi ánh xạ dòng $\Phi_t$ là một song ánh lớp $C^1$ có ánh xạ ngược lớp $C^1$ (nghiệm của trường lớp $C^1$ khả vi liên tục lớp $C^1$ theo giá trị đầu :cite:`Hairer.Norsett.Wanner.1993`, và ánh xạ ngược chạy trường theo chiều ngược lại). Giả sử $\mathbf{x}(0)\sim p_0$ với mật độ dương khả vi $p_0$. Khi đó mật độ $p_t$ của $\mathbf{x}(t)$ tồn tại, nhận giá trị dương, và dọc theo mỗi quỹ đạo* :cite:`Chen.Rubanova.Bettencourt.ea.2018`

<!--en:9f2ca7b2-->
**Chứng minh.** Mật độ tồn tại nhờ áp dụng :eqref:`eq_mdl-ode-discrete-cov` cho song ánh $\Phi_t$, và nhận giá trị dương vì $p_0$ dương còn ma trận Jacobi của ánh xạ có nghịch đảo khả vi thì không suy biến. Trên một khoảng thời gian ngắn, dòng tiến thêm theo ánh xạ $\Phi_{t\to t+h}(\mathbf{x})=\mathbf{x}+\int_t^{t+h}\mathbf{f}(\mathbf{x}(s),s)\,ds$. Lấy đạo hàm theo $\mathbf{x}$ và sử dụng tính liên tục của $\mathbf J$, ma trận Jacobi của ánh xạ này là $\mathbf{I}+h\mathbf J+o(h)$, trong đó $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ được tính tại $(\mathbf{x}(t),t)$ và $o(h)$ ký hiệu các số hạng tiến về không nhanh hơn $h$. Áp dụng :eqref:`eq_mdl-ode-discrete-cov` cho ánh xạ một bước này rồi khai triển bằng bổ đề trên (vốn vẫn đúng khi có nhiễu bậc nhỏ: thay $h\mathbf J$ bằng $h\mathbf J+o(h)$ chỉ làm định thức thay đổi một lượng $o(h)$). Khi $h$ đủ nhỏ, định thức gần $1$ nên dương, do đó có thể bỏ dấu giá trị tuyệt đối:

<!--en:66f6e58c-->
sử dụng khai triển $\log(1+u)=u+O(u^2)$. Trừ hai vế cho $\log p_t(\mathbf{x}(t))$, chia cho $h$ rồi cho $h\to0$. $\blacksquare$

<!--en:533ac7dd-->
Các giả thiết trông có vẻ nặng nề hơn thực chất của chúng. Chúng chỉ yêu cầu mọi ánh xạ dòng là một song ánh trơn, điều mà một trường dùng hàm kích hoạt trơn Lipschitz như tanh tự khắc đảm bảo. Nội dung cốt lõi của mệnh đề nằm trọn ở dòng công thức chứa vết.

<!--en:2ebe0b4b-->
Vết của ma trận Jacobi chính là *độ phân kỳ* $\nabla\cdot\mathbf{f}$ của trường vector, tức tốc độ giãn thể tích cục bộ của dòng. Ở nơi trường đẩy các mẫu ra xa nhau ($\operatorname{tr}\mathbf J>0$), logarit mật độ dọc theo mỗi quỹ đạo giảm xuống; ở nơi trường nén chúng lại, logarit mật độ tăng lên. Tích phân :eqref:`eq_mdl-ode-instant-cov` dọc theo một quỹ đạo cho ta

<!--en:fb553e40-->
Tổng các log-định thức qua từng tầng của dòng rời rạc nay đã chuyển thành tích phân của vết. Một mô hình tính đại lượng này bằng cách tích phân cặp $(\mathbf{x},\log p)$ với bất kỳ bộ giải ODE nào được gọi là **dòng chuẩn hóa liên tục** (CNF) :cite:`Chen.Rubanova.Bettencourt.ea.2018`. Mô hình không áp đặt bất kỳ ràng buộc nào lên kiến trúc của $\mathbf{f}$. Để tính mật độ tại một điểm cho trước $\mathbf{x}(T)$, ta tích phân ngược trường từ điểm đó về $\mathbf{x}(0)$, tích lũy vết dọc đường rồi đọc giá trị $p_0$ tại điểm đầu. Hàm hợp lý của các mô hình khuếch tán cũng được tính theo đúng cách này (:numref:`sec_diffusion-design-space`). Công thức trên không hề ưu tiên chiều thời gian nào: các mô hình sinh trong :numref:`sec_mdl-score-matching-diffusion-flow` và :numref:`sec_mdl-flow-matching-transport` đặt nhiễu ở thời điểm cuối và dữ liệu ở $t=0$, nhưng vẫn dùng chung công thức ấy.

<!--en:f988200a-->
Với trường tuyến tính, tích phân vết bằng $t\operatorname{tr}\mathbf A$, và khi đối chiếu :eqref:`eq_mdl-ode-cnf-likelihood` với :eqref:`eq_mdl-ode-discrete-cov` cho ánh xạ $e^{\mathbf At}$ ta suy ra $\log\det e^{\mathbf At}=t\operatorname{tr}\mathbf A$. Nếu $\mathbf A=\mathbf V\boldsymbol\Lambda \mathbf V^{-1}$ chéo hóa được, đồng nhất thức này cũng suy ra ngay trong một dòng từ các trị riêng:

<!--en:8998433d-->
và phép đối chiếu hai công thức chứng tỏ đẳng thức đúng với mọi ma trận $\mathbf A$.

<!--en:df06a3de-->
Mệnh đề trên đi theo từng quỹ đạo riêng lẻ. Nếu phát biểu đồng thời cho toàn bộ trường mật độ, cùng quy luật ấy trở thành phương trình liên tục của cơ học chất lưu, sẽ được :numref:`sec_mdl-fokker-planck-probability-flow` thiết lập cùng với số hạng bổ sung do nhiễu gây ra.

<!--en:0ca8b110-->
### Kiểm tra tích phân vết

<!--en:40874600-->
Trường tuyến tính là một phép thử quá nhẹ cho mệnh đề vì vết của nó không đổi và tích phân chỉ đơn giản là $t\operatorname{tr}\mathbf A$. Trường phi tuyến mới là phép thử thực sự, bởi vết của nó biến thiên dọc theo đường đi. Xét trường phẳng $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)$ gồm $8$ đơn vị ẩn với trọng số ngẫu nhiên. Ma trận Jacobi và vết của nó có dạng tường minh:

<!--en:c12583f6-->
nhờ tính chất hoán vị vòng quanh $\operatorname{tr}\big(\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1\big)=\operatorname{tr}\big(\mathrm{diag}(\mathbf{s})\,\mathbf W_1\mathbf W_2\big)$. Ô mã tích phân cặp $(\mathbf{x},\int\operatorname{tr}\mathbf J\,dt)$ bằng RK4 tới $T=1$ và lưu lại đường đi. Nó in ra giá trị vết nhỏ nhất và lớn nhất bắt gặp dọc đường, sau đó so sánh tích phân vết với $\log|\det D\Phi_T|$, trong đó ma trận Jacobi $D\Phi_T$ của ánh xạ dòng được tính bằng sai phân hữu hạn trung tâm trực tiếp trên ánh xạ dòng.

<!--en:2b35f98d-->
Vết quả thực thay đổi dọc quỹ đạo: dòng kết quả đầu tiên cho biết khoảng giá trị mà nó quét qua trên đường đi. Độ rộng của khoảng này phụ thuộc vào lần sinh trọng số; mức chênh một phần mười hoặc lớn hơn là rất phổ biến, và ở một số lần sinh khoảng này chứa cả số không, nghĩa là dòng làm giãn diện tích trên một chặng rồi lại nén diện tích trên chặng khác. Dù vậy, tích phân vết và log-định thức vẫn khớp nhau tới tám chữ số có nghĩa hoặc hơn, đúng bằng ngưỡng chính xác của bộ giải và sai phân hữu hạn. Không có chỗ nào trong mệnh đề cần đến tính tuyến tính.

<!--en:4394988b-->
### Bộ ước lượng vết Hutchinson

<!--en:baad29a4-->
Công thức tính $\operatorname{tr}\mathbf J$ ở trên tận dụng cấu trúc riêng của trường một tầng ẩn. Đối với mạng tổng quát, việc tính chính xác vết đòi hỏi $d$ phần tử đường chéo của $\mathbf J$, tốn $d$ lượt truyền chế độ ngược, mỗi tọa độ một lượt. Quy tắc vết đã giúp thay thế định thức bậc $O(d^3)$ bằng $d$ lượt truyền. Một phép chiếu ngẫu nhiên tiếp tục giảm $d$ lượt truyền đó xuống chỉ còn một lượt duy nhất, trả về ước lượng không chệch nhưng có nhiễu :cite:`Hutchinson.1989`.

<!--en:a6b9d35a-->
**Mệnh đề (bộ ước lượng Hutchinson).** *Với mọi ma trận $\mathbf M\in\mathbb{R}^{d\times d}$ và mọi vector ngẫu nhiên $\boldsymbol\epsilon\in\mathbb{R}^d$ thỏa mãn $\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top]=\mathbf{I}$, chẳng hạn vector Gauss chuẩn tắc hoặc vector Rademacher có các phần tử độc lập nhận giá trị $\pm1$ với xác suất bằng nhau,*

<!--en:3074738e-->
**Chứng minh.** $\mathbb{E}[\boldsymbol\epsilon^\top \mathbf M\boldsymbol\epsilon]
=\mathbb{E}[\operatorname{tr}(\mathbf M\boldsymbol\epsilon\boldsymbol\epsilon^\top)]
=\operatorname{tr}(\mathbf M\,\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top])
=\operatorname{tr}(\mathbf M)$, theo tính chất hoán vị vòng quanh và tính tuyến tính của vết (cho phép đưa vết ra ngoài kỳ vọng). $\blacksquare$

<!--en:1fd7b7eb-->
Bộ ước lượng chỉ tác động vào $\mathbf J$ thông qua $\boldsymbol\epsilon^\top \mathbf J$, tức một tích vector–Jacobi tương ứng với một lượt truyền chế độ ngược qua $\mathbf{f}$ lấy $\boldsymbol\epsilon$ làm vector khởi tạo; không cần lập tường minh ma trận Jacobi. Với trường một tầng ẩn ở trên, tích này viết được tường minh là

<!--en:c53f2a8c-->
và chi phí của nó xấp xỉ một lần tính $\mathbf{f}$. Một mô hình CNF tính một tích như vậy kèm theo mỗi lần tính trường vector, nên việc tính hàm hợp lý chỉ tốn thêm một lượt truyền ngược cho mỗi lần đánh giá trường. Đây chính là phương pháp được :citet:`Grathwohl.Chen.Bettencourt.ea.2018` đặt tên là FFJORD.

<!--en:a2050259-->
Mệnh đề khẳng định trung bình trên nhiều vector thăm dò hội tụ về vết, nhưng chưa cho biết tốc độ hội tụ nhanh đến đâu – mà khi chỉ dùng một vector thăm dò thì đó lại là toàn bộ vấn đề. Đặt $\mathbf S=(\mathbf J+\mathbf J^\top)/2$, một vector thăm dò Rademacher có phương sai $2\sum_{i\ne j}S_{ij}^2$, còn một vector thăm dò Gauss có phương sai $2\sum_{i,j}S_{ij}^2$, tức cùng tổng đó nhưng cộng thêm cả đường chéo (bài tập :exref:`ex_mdl-odes-solvers-hutchinson-variance`). Vết chỉ nhìn vào đường chéo của $\mathbf J$, còn nhiễu của vector thăm dò Rademacher chỉ phụ thuộc vào phần nằm ngoài đường chéo.

<!--en:5ed4ca9a-->
Chúng ta hãy thử bộ ước lượng này trên một trường có chiều $d=50$ mà ta dự đoán trước được vết: tổ hợp một phần mạng một tầng ẩn ngẫu nhiên gồm $64$ đơn vị tanh với một lực kéo về gốc tọa độ, $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)-\mathbf{x}$. Ma trận Jacobi là $\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$, nên thành phần kéo đóng góp $-50$ vào vết còn phần ngẫu nhiên đóng góp một số cỡ đơn vị. Thành phần kéo cũng cộng thêm $-\boldsymbol\epsilon^\top\boldsymbol\epsilon$ vào mọi ước lượng. Với vector thăm dò Rademacher, số hạng này bằng đúng $-50$, nên toàn bộ nhiễu chỉ đến từ phần mạng ngẫu nhiên. Với vector thăm dò Gauss, bản thân $\boldsymbol\epsilon^\top\boldsymbol\epsilon$ cũng ngẫu nhiên, và hai công thức phương sai cho biết chính xác cái giá phải trả. Chúng chênh nhau số hạng đường chéo $2\sum_iS_{ii}^2$; ở đây mọi $S_{ii}=J_{ii}$ đều xấp xỉ $-1$, nên phương sai của vector thăm dò Gauss sẽ lớn hơn của Rademacher khoảng $2\cdot50=100$. Ô mã bên dưới sinh $m=1000$ vector thăm dò mỗi loại và tính từng tích $\boldsymbol\epsilon^\top\mathbf J$ bằng chế độ ngược.

<!--en:28dcd5a5-->
Bây giờ ta tính tích vector–Jacobi chế độ ngược $\boldsymbol\epsilon_k^\top \mathbf{J}$ tại `x` cho toàn bộ $m = 1000$ vector thăm dò Rademacher (`E`) và Gauss (`E_gauss`), sau đó so sánh các ước lượng vết $\boldsymbol\epsilon_k^\top \mathbf{J}\boldsymbol\epsilon_k$ cùng độ lệch chuẩn một mẫu thăm dò của chúng với vết chính xác `tr_tanh - d`:

<!--en:c4fc66f0-->
Cả hai giá trị trung bình đều nằm trong phạm vi vài lần sai số chuẩn quanh vết chính xác, đúng như tính chất của ước lượng không chệch. Một vector thăm dò Rademacher có độ lệch chuẩn khoảng $5$, bằng một phần mười độ lớn của vết: chỉ một lượt truyền ngược đã định vị được vết trong khoảng mười phần trăm, trong khi tính chính xác phải tốn tới $50$ lượt truyền. Một vector thăm dò Gauss có độ lệch chuẩn khoảng $11$, và $11^2-5^2=96$, rất sát mức dự đoán $100$. Vector thăm dò Rademacher không bao giờ nhiễu hơn Gauss, và trong ví dụ này nó êm hơn hẳn.

<!--en:87424c23-->
Mức sai lệch mười phần trăm đó là đặc tính của riêng trường này chứ không phải của bộ ước lượng. Nếu bỏ thành phần kéo về gốc, mọi ước lượng Rademacher sẽ dịch đi đúng $+50$: độ lệch chuẩn vẫn là $5$, nhưng bản thân vết chỉ còn cỡ đơn vị, nên một vector thăm dò đơn lẻ hầu như không cho biết gì về vết. Một mô hình trong không gian nhiều chiều giống trường hợp nào hơn trong hai trường hợp này chính là chủ đề của bài tập :exref:`ex_mdl-odes-solvers-hutchinson-variance`.

<!--en:f0b08144-->
Hàm hợp lý không chỉ cần vết tại một điểm mà cần tích phân $\int_0^T\operatorname{tr}\mathbf J\,dt$ dọc theo cả quỹ đạo, mỗi bước bộ giải một ước lượng, và ta có hai chính sách cấp vector thăm dò: giữ cố định một vector thăm dò cho toàn bộ quá trình giải, hoặc lấy mới một vector ở từng bước. Điều gì sẽ xảy ra? Vector thăm dò giữ cố định nhìn tổng $\sum_nh\,\mathbf J(\mathbf x_n)$ như một ma trận duy nhất và ước lượng vết của nó một lần, nên độ nhiễu bằng đúng độ nhiễu của một lần ước lượng đơn lẻ bất kể $N$ lớn bao nhiêu. Các vector thăm dò lấy mới tạo ra các sai số độc lập có trọng số $h=1/N$, nên nhiễu của tổng giảm theo tốc độ $1/\sqrt N$. Ô mã tiếp theo đi theo một quỹ đạo Euler của cùng trường trên tới $T=1$ với $N=10$, $100$ và $1000$ bước, lặp lại mỗi chính sách $200$ lần bằng vector thăm dò Rademacher và tính $\boldsymbol\epsilon^\top\mathbf J$ từ công thức tích tường minh ở trên.

<!--en:913446d5-->
Tích phân chính xác một lần nữa nằm gần $-50$, và trung bình mẫu của cả hai chính sách đều khớp với giá trị đó trong phạm vi sai số lấy mẫu: cách nào cũng cho ước lượng không chệch. Độ phân tán diễn biến đúng như dự đoán. Vector thăm dò giữ cố định có độ lệch chuẩn khoảng $5$ đến $6$ ở mọi giá trị $N$. Vector thăm dò lấy mới có độ lệch chuẩn từ $1.5$ đến $1.8$ tại $N=10$, khoảng $0.5$ đến $0.6$ tại $N=100$ và ngay dưới $0.2$ tại $N=1000$: ở mỗi hàng đều bằng giá trị khi giữ cố định chia cho $\sqrt N$.

<!--en:d6fa6158-->
Lấy mới vector thăm dò giảm nhiễu khoảng ba mươi lần tại $N=1000$ mà chi phí tính toán không đổi. Vậy tại sao người ta vẫn giữ cố định vector thăm dò? Bởi vì giữ cố định vector thăm dò giúp bài toán của bộ giải vẫn là một phương trình vi phân thường tất định. Khi cố định $\boldsymbol\epsilon$, ước lượng $\boldsymbol\epsilon^\top\mathbf J(\mathbf{x})\boldsymbol\epsilon$ là hàm tất định theo trạng thái, nên dùng bộ giải nào cũng được, bộ giải thích nghi kiểm soát được sai số và hệ phương trình liên hợp cho đúng gradient. Ngược lại, nếu lấy vector thăm dò mới ở mỗi lần tính trường thì vế phải trở thành nhiễu ngẫu nhiên, khiến bộ giải nào so sánh hai lần đánh giá để chọn bước thời gian sẽ chỉ đang so sánh hai lần rút thăm ngẫu nhiên. Ô mã của ta dùng được vector thăm dò mới là nhờ các bước Euler đã được ấn định trước. FFJORD giữ cố định vector thăm dò và chấp nhận sống chung với nhiễu đó.

<!--en:9e9bfc2e-->
Quá trình huấn luyện chịu được mức nhiễu ấy, bởi huấn luyện không đòi hỏi hàm hợp lý thật chính xác tại từng điểm mà chỉ cần ước lượng không chệch. Đại lượng ước lượng đi vào log hợp lý một cách tuyến tính, nên cả log hợp lý ước lượng lẫn gradient của nó đều không chệch, và phương pháp gradient ngẫu nhiên không đòi hỏi gì hơn thế (:numref:`sec_mdl-stochastic-gradient-methods`). Nhiễu của các vector thăm dò được lấy trung bình qua minibatch và qua các vòng lặp, giống hệt nhiễu của bản thân minibatch. Thứ mà một vector thăm dò giữ cố định không thể cung cấp là giá trị hợp lý chính xác của một điểm đơn lẻ. Sai số cỡ $5$ trên thang log hợp lý tương đương hệ số lệch $e^5\approx150$ lần ở mật độ, nên khi cần đánh giá mật độ tại một điểm ta phải lấy trung bình trên nhiều vector thăm dò, rút vector thăm dò mới dọc theo lưới bước cố định hoặc tính vết chính xác.

<!--en:879b4963-->
Nguồn nhiễu duy nhất trong mục này nằm ở các vector thăm dò; bản thân các quỹ đạo vẫn hoàn toàn tất định. Mô hình khuếch tán thì khác: nó bơm thêm nhiễu mới vào trạng thái ở từng bước, và các số gia tỷ lệ với $\sqrt{h}$ làm vỡ các khai triển Taylor mà mục này dựa vào. Tích phân những phương trình như vậy cần một phép tính vi tích phân riêng (:numref:`sec_mdl-sdes`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:96efdf57-->
Một khối phần dư là một bước Euler, và một trường vector duy nhất với bước thời gian co nhỏ dần tạo thành ODE nơ-ron có dòng chính xác khả nghịch và có số bước tùy thuộc vào bộ giải. Cả hai lợi ích đều có giới hạn: trên $\mathbb{R}$, dòng bảo toàn thứ tự nên ánh xạ $x\mapsto-x$ cần thêm chiều thứ hai, còn trường huấn luyện qua mười bước Euler chỉ khớp chương trình mười bước trong khi trường huấn luyện qua RK4 khớp được dòng với chi phí tính trường gấp bốn lần. Gradient của mất mát tại $\mathbf{x}(T)$ là tích phân của $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$ dọc theo quỹ đạo, trong đó biến liên hợp $\mathbf{a}$ thỏa mãn một ODE tuyến tính giải ngược từ $\nabla\ell(\mathbf{x}(T))$; lan truyền ngược qua Euler cho gradient chính xác của chương trình và nằm trong khoảng $O(h)$ quanh gradient liên tục này. Tích phân ngược lại trạng thái giúp tiết kiệm bộ nhớ nhưng khuếch đại sai số lưu trữ lên $e^{\lambda T}$ lần đối với mode tắt dần ở tốc độ $\lambda$. Dọc theo mỗi quỹ đạo, $\tfrac{d}{dt}\log p_t=-\operatorname{tr}\mathbf J$, tức chỉ cần vết ở nơi dòng rời rạc đòi hỏi định thức. Bộ ước lượng Hutchinson thu được vết từ một tích vector–Jacobi cho mỗi vector thăm dò, không chệch nhưng kèm theo nhiễu mà quá trình huấn luyện tự trung bình hóa được còn phép đánh giá hợp lý tại một điểm đơn lẻ thì không.

<!--en:2294243a-->
## Bài tập

<!--en:858e94b6-->
1. [code] **Những gì một dòng không thể biểu diễn.** ● Hai quỹ đạo bất kỳ của một trường có hằng số Lipschitz $L$ thỏa mãn
   $e^{-Lt}\|\mathbf{x}-\mathbf{y}\|\le\|\Phi_t(\mathbf{x})-\Phi_t(\mathbf{y})\|\le e^{Lt}\|\mathbf{x}-\mathbf{y}\|$
   (bài tập :exref:`ex_mdl-odes-solvers-trajectory-separation` trong :numref:`sec_mdl-odes-solvers`), và :numref:`subsec_mdl-flow-order` đã chỉ ra rằng không có dòng nào trên $\mathbb{R}$ đảo ngược được thứ tự :cite:`Dupont.Doucet.Teh.2019`.
    1. Cho $d=1$. Hãy dùng cận dưới để đưa ra cách chứng minh thứ hai rằng $\Phi_T$ tăng nghiêm ngặt, đồng thời chứng minh $\Phi_T(1)-\Phi_T(-1)\ge2e^{-LT}$. Trong hai khẳng định về thứ tự và về khoảng cách, khẳng định nào đã có từ mệnh đề trong bài và khẳng định nào cần đến bất đẳng thức cận dưới?
    1. Ví dụ huấn luyện đưa hai điểm trên đường tròn $(0,\pm1)$ cách nhau $2$ đơn vị tới $(1.5,\pm0.4)$ cách nhau $0.8$ đơn vị. Hãy chứng minh dòng chính xác tại thời điểm $T$ của một trường có hằng số Lipschitz $L$ chỉ làm được điều này khi $LT\ge\ln2.5\approx0.92$, trong khi trục lớn giãn từ $2$ lên $2.4$ chỉ đòi hỏi $LT\ge\ln1.2$. Một trường tanh một tầng ẩn thỏa mãn $L\le\|\mathbf W_2\|_2\|\mathbf W_1\|_2$ vì $\tanh$ liên tục Lipschitz với hằng số $1$. Hãy tính cận trên này cho trường đã huấn luyện bằng RK4 và kiểm tra bất đẳng thức.
    1. Nhúng $\mathbb{R}$ vào $\mathbb{R}^2$ theo $x\mapsto(x,0)$. Hãy chứng minh mọi trường tuyến tính $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ có ánh xạ tại thời điểm một đưa $(x,0)$ về $(-x,0)$ với mọi $x$ đều thỏa mãn $e^{\mathbf C}=-\mathbf{I}$. *Gợi ý: trị riêng $-1$ của $e^{\mathbf C}$ xuất phát từ trị riêng $\mu$ của $\mathbf C$ với $e^{\mu}=-1$, vốn không phải số thực.* Hãy tìm một trường như vậy có các quỹ đạo là hình elip thay vì đường tròn.
    1. Hãy sửa ô mã huấn luyện để khớp ánh xạ $x\mapsto-x$ trên $64$ điểm cách đều của đoạn $[-1,1]$ bằng trường có chiều đầu vào và đầu ra bằng $1$ với $N=10$ bước Euler. Mô hình sau huấn luyện xuất ra kết quả gì, và vì sao hàm mất mát dừng lại ở một giá trị mà bạn có thể dự đoán trước khi huấn luyện? Hãy lặp lại thí nghiệm với trường có chiều bằng $2$, đầu vào $(x,0)$ và hàm mất mát tính trên tọa độ thứ nhất.
    1. Hãy huấn luyện lại mô hình một chiều thêm một lần nữa với $N=1$ và $h=1$, sau đó đánh giá nó với $N=1$ và với $N=100$ bước cỡ $h=0.01$. Hãy liên hệ hai kết quả thu được với mệnh đề trong bài và với điều kiện $hL<1$.
   :exlabel:`ex_mdl-odes-solvers-flow-expressivity`

<!--en:673b0e48-->
1. **Liên hợp khi có hàm mất mát dọc đường.** ● Hệ phương trình liên hợp :eqref:`eq_mdl-ode-adjoint` và :eqref:`eq_mdl-ode-adjoint-grad` xét hàm mất mát chỉ phụ thuộc điểm cuối. Các số hạng điều chuẩn như động năng $\int_0^T\|\mathbf{f}(\mathbf{x}(t),\boldsymbol\theta,t)\|^2\,dt$ của :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` tích lũy chi phí dọc theo quỹ đạo. Xét

   $$
   \mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol\theta, t)\,dt .
   $$

    1. Hãy mở rộng chứng minh biến phân của :eqref:`eq_mdl-ode-adjoint` để chỉ ra rằng phương trình liên hợp có thêm một số hạng nguồn, $\dot{\mathbf{a}} = -(\partial\mathbf{f}/\partial\mathbf{x})^\top\mathbf{a} - \nabla_{\mathbf{x}}\ell$ với $\mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$, và $\partial\mathcal{L}/\partial\boldsymbol\theta = \int_0^T \big((\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a} + \nabla_{\boldsymbol\theta}\ell\big)\,dt$.
    1. :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` thay vào đó nối thêm tọa độ $E$ thỏa mãn $\dot{E} = \ell$ và $E(0) = 0$ vào vector trạng thái, rồi cộng $E(T)$ vào mất mát điểm cuối. Hãy áp dụng :eqref:`eq_mdl-ode-adjoint` cho trạng thái mở rộng $(\mathbf{x},E)$ và chứng minh cách này thu lại đúng kết quả câu (a).
    1. Với điều chuẩn động năng, $\ell = \|\mathbf{f}\|^2$. Hãy viết $\nabla_{\mathbf{x}}\ell$ dưới dạng một tích vector–Jacobi. Khi đó một bước của ODE liên hợp cần bao nhiêu lượt truyền chế độ ngược qua $\mathbf{f}$?
   :exlabel:`ex_mdl-odes-solvers-running-loss-adjoint`

<!--en:7e8e8432-->
1. [code] **Khôi phục quỹ đạo theo chiều ngược.** ● Phương pháp liên hợp liên tục có thể tránh lưu trữ các trạng thái chiều xuôi bằng cách tích phân ngược $\mathbf{x}(t)$ từ $\mathbf{x}(T)$ song song với $\mathbf{a}(t)$. :numref:`sec_mdl-adjoint-method` đã chỉ ra rằng một mode tắt dần với tốc độ $\lambda$ khi đó sẽ khuếch đại sai số $\delta$ trong giá trị lưu trữ $\mathbf{x}(T)$ lên thành $e^{\lambda T}\delta$.
    1. Gọi $\mathbf R$ là phép quay góc $0.6$ radian và $\mathbf C=\mathbf R\,\mathrm{diag}(-50,-1)\,\mathbf R^\top$. Hãy tích phân $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ từ $(1,1)$ đến thời điểm $T$ bằng $2000$ bước RK4 (`solve` với `rk4_step`), sau đó tích phân ngược từ kết quả thu được trong cùng khoảng thời gian bằng cách truyền chân trời âm. Hãy báo cáo sai số khôi phục ứng với $T=0.25$, $0.5$, $1$ và $2$, rồi so sánh tốc độ tăng của nó với $e^{50T}\delta$. Giá trị $\delta$ nào khớp dữ liệu? Vì sao giá trị đó gần $10^{-17}$ hơn là mức $10^{-16}$ nêu trong bài? *Gợi ý: độ lớn các tọa độ của $\mathbf{x}(T)$ bằng bao nhiêu?*
    1. Hãy lặp lại thí nghiệm với chính ma trận đường chéo $\mathrm{diag}(-50,-1)$. Từ $T=0.5$ trở đi, nó khôi phục điểm xuất phát chính xác hơn $\mathbf C$ rất nhiều. Vì sao?
    1. Lưu điểm kiểm tra kích hoạt (:numref:`subsec_activation_checkpointing`) lưu trạng thái ở đầu mỗi đoạn của quỹ đạo. Một lược đồ lai khôi phục các trạng thái bên trong từng đoạn bằng cách tích phân ngược từ điểm kiểm tra ở cuối đoạn đó. Với ma trận $\mathbf C$ ở câu (a), độ dài đoạn tối đa bằng bao nhiêu để độ trôi $e^{50T}\delta$ với $\delta=10^{-16}$ vẫn nhỏ hơn $10^{-8}$?
   :exlabel:`ex_mdl-odes-solvers-backward-reconstruction`

<!--en:d7fbb18e-->
1. **Log-định thức của một bước phần dư.** ●● Công thức đổi biến tức thời :eqref:`eq_mdl-ode-instant-cov` là giới hạn của các bước vô cùng bé. Một bước phần dư hữu hạn $F(\mathbf{x})=\mathbf{x}+\mathbf{g}(\mathbf{x})$ cần log-định thức chính xác của riêng nó, như trong mạng phần dư khả nghịch của :citet:`Behrmann.Grathwohl.Chen.ea.2019`.
    1. Giả sử $\mathbf{g}$ liên tục Lipschitz với hằng số $c<1$. Với $d=1$, lập luận một dòng trong :numref:`subsec_mdl-flow-order` (bước Euler là hàm tăng khi $hL<1$) cho thấy $F$ tăng nghiêm ngặt nên là đơn ánh. Với $d$ tổng quát, hãy viết $F(\mathbf{x})=\mathbf{y}$ thành phương trình điểm bất động theo $\mathbf{x}$ và áp dụng định lý điểm bất động Banach, tương tự chứng minh định lý Picard–Lindelöf, để chứng minh $F$ là song ánh trên $\mathbb{R}^d$. Phép lặp điểm bất động hội tụ nhanh như thế nào?
    1. Hãy chứng minh $\|\mathbf J_{\mathbf{g}}\|\le c$, trong đó $\mathbf J_{\mathbf{g}}$ là ma trận Jacobi của $\mathbf{g}$, và dùng các trị riêng của $\mathbf J_{\mathbf{g}}$ để chứng minh rằng

       $$
       \log\det(\mathbf{I} + \mathbf J_{\mathbf{g}})
       = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\big(\mathbf J_{\mathbf{g}}^k\big).
       $$

    1. Một bước Euler có $\mathbf{g}=h\mathbf{f}$ và $\mathbf J_{\mathbf{g}}=h\mathbf J$. Hãy so sánh $\log\det(\mathbf{I}+h\mathbf J)$ với số hạng $h\operatorname{tr}\mathbf J$ mà :eqref:`eq_mdl-ode-cnf-likelihood` tích lũy ở mỗi bước. Độ chênh lệch trên mỗi bước lớn cỡ nào, và tổng độ chênh lệch qua $T/h$ bước lớn cỡ nào?
    1. Bộ ước lượng Hutchinson :eqref:`eq_mdl-ode-hutchinson` ước lượng $\operatorname{tr}(\mathbf J_{\mathbf{g}}^k)$ bằng $\boldsymbol{\epsilon}^\top \mathbf J_{\mathbf{g}}^k\boldsymbol{\epsilon}$. Chuỗi cắt cụt sau $K$ số hạng tốn bao nhiêu phép tính tích vector–Jacobi cho mỗi vector thăm dò?
   :exlabel:`ex_mdl-odes-solvers-residual-logdet`

<!--en:ffb74c1c-->
1. [code] **Phương sai của bộ ước lượng Hutchinson.** ● Bộ ước lượng :eqref:`eq_mdl-ode-hutchinson` ước lượng $\operatorname{tr}\mathbf M$ bằng $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ với một vector thăm dò $\boldsymbol{\epsilon}$. Đặt $\mathbf S=(\mathbf M+\mathbf M^\top)/2$ để $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}=\boldsymbol{\epsilon}^\top \mathbf S\boldsymbol{\epsilon}$.
    1. Hãy chứng minh phương sai của $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ bằng $2\|\mathbf S\|_F^2$ đối với vector thăm dò Gauss và bằng $2\sum_{i\neq j}S_{ij}^2$ đối với vector thăm dò Rademacher. Với những ma trận nào thì chỉ một vector thăm dò Rademacher đã cho giá trị chính xác?
    1. Hãy lập tường minh ma trận Jacobi $\mathbf J=\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$ của trường có lực kéo về gốc từ bộ trọng số và điểm đánh giá trong thí nghiệm Hutchinson (ma trận cỡ $50\times50$). Hãy tính cả hai phương sai và so sánh căn bậc hai của chúng với hai độ lệch chuẩn một mẫu thăm dò mà thí nghiệm đã in ra. Mỗi phân phối cần bao nhiêu vector thăm dò để đạt sai số chuẩn bằng $0.01$?
    1. Trong một mô hình CNF, $\mathbf M$ là ma trận Jacobi $\partial\mathbf{f}/\partial\mathbf{x}$ ở số chiều $d$. Giả sử mọi phần tử của nó có độ lớn tương đương nhau. Sai số chuẩn tương đối $\sqrt{\textrm{Var}}/|\operatorname{tr}\mathbf M|$ của một vector thăm dò thay đổi theo $d$ như thế nào khi các phần tử đường chéo có cùng dấu, và khi dấu của chúng ngẫu nhiên?
    1. Khi huấn luyện, mỗi điểm trong $B$ điểm của một minibatch có quỹ đạo riêng và vector thăm dò giữ cố định riêng. Nhiễu của log hợp lý trung bình phụ thuộc vào $B$ như thế nào? Với giá trị $B$ nào thì mức nhiễu đó ngang bằng mức nhiễu của một điểm đơn lẻ dùng vector thăm dò lấy mới qua $N=100$ bước?
   :exlabel:`ex_mdl-odes-solvers-hutchinson-variance`

<!--en:f0af9483-->
1. [code] **Liên hợp rời rạc và liên hợp liên tục.** ●● Lan truyền ngược qua bộ giải vi phân chương trình thực sự được thực thi, trong khi áp dụng bộ giải cho ODE liên hợp :eqref:`eq_mdl-ode-adjoint` xấp xỉ gradient của dòng chính xác :cite:`Kidger.2022`. Hãy so sánh từng bước hai công thức truy hồi này đối với một trường tự trị có ma trận Jacobi $\mathbf J(\mathbf{x})=\partial\mathbf{f}/\partial\mathbf{x}$ và dãy trạng thái xuôi $\mathbf{x}_n$.
    1. Với phương pháp Euler tiến, liên hợp rời rạc :eqref:`eq_mdl-ode-discrete-adjoint` tính $\mathbf{a}_n=(\mathbf{I}+h\mathbf J(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$, trong khi một bước Euler hiện của ODE liên hợp lùi từ $t_{n+1}$ về $t_n$ tính $\mathbf{a}_n=\mathbf{a}_{n+1}+h\mathbf J(\mathbf{x}_{n+1})^\top\mathbf{a}_{n+1}$. Hãy chặn hiệu của hai quy tắc cập nhật này khi $\mathbf{f}$ trơn. Với trường tuyến tính thì hai quy tắc trùng nhau, và bài học đã nêu rằng độ lệch so với gradient của dòng khi đó chính là sai số của bản thân phương pháp Euler. Hãy làm rõ khẳng định này cho chương trình vô hướng $x_N=(1+h\theta)^Nx_0$: chứng minh công thức truy hồi tính ra đúng gradient $T\,x_N^2/(1+h\theta)$ như trong bài, và giá trị này bằng $T\,x(T)^2\big(1-h\theta(1+\theta T)\big)+O(h^2)$.
    1. Hãy vi phân một bước Heun $\mathbf{x}_{n+1}=\mathbf{x}_n+\tfrac{h}{2}\big[\mathbf{f}(\mathbf{x}_n)+\mathbf{f}(\mathbf{u}_n)\big]$ với $\mathbf{u}_n=\mathbf{x}_n+h\mathbf{f}(\mathbf{x}_n)$ để tìm công thức truy hồi liên hợp rời rạc của nó. Hãy chứng minh công thức truy hồi này chính là một bước Heun của ODE liên hợp lùi từ $t_{n+1}$ về $t_n$ nhưng thay $\mathbf J(\mathbf{x}_{n+1})$ bằng $\mathbf J(\mathbf{u}_n)$. Hai phép cập nhật này khác nhau ở bậc nào theo $h$?
    1. Với trường tuyến tính $\mathbf{f}(\mathbf{x})=\mathbf A\mathbf{x}$, một bước RK4 nhân trạng thái với $R(h\mathbf A)$, trong đó $R(z)=1+z+z^2/2+z^3/6+z^4/24$ là hàm ổn định của RK4 (:numref:`sec_mdl-euler-runge-kutta`; bài tập :exref:`ex_mdl-odes-solvers-rotating-modes` ở mục đó khảo sát hàm này trên trục ảo). Hãy chứng minh liên hợp rời rạc của RK4 cũng chính là một bước RK4 của ODE liên hợp.
    1. Hãy thay bước Euler trong `loss_and_grad_unrolled` bằng bước RK4, và tính gradient của hàm mất mát trải ra bằng sai phân hữu hạn trung tâm thay vì lượt quét ngược viết tay. Hãy đo độ lệch của nó so với gradient liên hợp liên tục `g_cont` tại $N=5$, $10$, $20$, $40$ và $80$ bước. Quy tắc hình thang dùng để tính `g_cont` sử dụng `n_quad = 2000` khoảng chia nên chỉ chính xác tới khoảng $10^{-7}$; hãy làm mịn lưới tích phân này trước. Bạn đo được hệ số góc bằng bao nhiêu? Gradient tính thông qua một bộ giải bậc $p$ thừa hưởng bậc hội tụ nào?
   :exlabel:`ex_mdl-odes-solvers-re-derive-adjoint-equations`

<!--en:cd6fda23-->
1. [code] **Công thức Liouville.** ●● Công thức đổi biến tức thời đã theo dõi mật độ dọc theo từng quỹ đạo. Bài tập này chứng minh lại kết quả đó theo cách thứ hai, thông qua chính ma trận Jacobi $\mathbf M(t)=D\Phi_t(\mathbf{x}_0)$ của ánh xạ dòng.
    1. Hãy lấy đạo hàm phương trình $\tfrac{d}{dt}\Phi_t(\mathbf{x}_0)=\mathbf{f}(\Phi_t(\mathbf{x}_0),t)$ theo $\mathbf{x}_0$ để thu được phương trình biến phân $\dot{\mathbf M}=\mathbf J(\mathbf{x}(t),t)\,\mathbf M$ với $\mathbf M(0)=\mathbf{I}$.
    1. Hãy chứng minh công thức Jacobi $\tfrac{d}{dt}\det \mathbf M=\operatorname{tr}(\mathbf M^{-1}\dot{\mathbf M})\det \mathbf M$ cho ma trận khả nghịch $\mathbf M(t)$. *Gợi ý: viết $\det \mathbf M(t+h)=\det \mathbf M(t)\,\det\big(\mathbf{I}+h\mathbf M^{-1}\dot{\mathbf M}+O(h^2)\big)$ rồi áp dụng bổ đề trong bài.*
    1. Từ đó hãy suy ra $\log|\det D\Phi_T(\mathbf{x}_0)|=\int_0^T\operatorname{tr}\mathbf J(\mathbf{x}(t),t)\,dt$, và thiết lập :eqref:`eq_mdl-ode-cnf-likelihood` từ công thức đổi biến rời rạc :eqref:`eq_mdl-ode-discrete-cov` áp dụng cho song ánh $\Phi_T$. Với trường tuyến tính, kết quả này chính là :eqref:`eq_mdl-ode-jacobi`.
    1. Hãy tích phân $\dot{\mathbf M}=\mathbf J\mathbf M$ bằng RK4 song song với trường tanh $8$ đơn vị của :numref:`sec_mdl-continuous-normalizing-flows` ngay trong ô mã kiểm tra tích phân vết (trước khi thí nghiệm Hutchinson dùng lại tên các biến trọng số), rồi so sánh $\log|\det \mathbf M(1)|$ với tích phân vết và log-định thức mà ô mã đó in ra.
   :exlabel:`ex_mdl-neural-odes-liouville`

<!--en:d7268f3f-->
[Thảo luận](https://d2l.discourse.group/t/36868)

<!--en:089815a4-->
ODE nơ-ron, độ nhạy liên hợp và dòng liên tục<br>**ResNet độ sâu liên tục · ODE liên hợp Pontryagin · quy tắc vết Liouville · FFJORD Hutchinson**

<!--en:7b8ccb28-->
::: {.slide title="Vì sao dòng chuẩn hóa rời rạc vấp phải rào cản O(d³)"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:c0c27b4b-->
Huấn luyện một tầng rời rạc khả nghịch $\mathbf{g} : \mathbb{R}^d \to \mathbb{R}^d$ bằng hợp lý cực đại đòi hỏi định thức Jacobi:

<!--en:adfa5c5d-->
- **Rào cản định thức $O(d^3)$:** Với ảnh RGB cỡ $32 \times 32$ ($d = 3072$), $\det\mathbf{J}_{\mathbf{g}}$ tốn $\approx 2 \times 10^{10}$ FLOP mỗi tầng, buộc kiến trúc phải giới hạn ở dạng tam giác hoặc ghép cặp.

<!--en:110c1108-->
- **Lối thoát thời gian liên tục:** Thay các tầng rời rạc bằng $\dot{\mathbf{x}} = \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ biến $\log|\det\mathbf{J}|$ thành tích phân **vết** $-\int_0^T \operatorname{tr}(\mathbf{J})\,dt$, ước lượng không chệch chỉ với 1 VJP.

<!--en:8aae0207-->
::: {.slide title="Mạng phần dư như rời rạc hóa Euler tiến"}

<!--en:9d2ab3cf-->
[Từ ResNet đến ODE]{.kicker}

<!--en:e1dec338-->
Đặt một khối phần dư cạnh một bước Euler tiến của ODE cho thấy ResNet là một hệ động lực rời rạc hóa với kích thước bước đơn vị $h = 1$:

<!--en:5ab5a57a-->
- **Khối phần dư rời rạc ($l = 0, \ldots, L-1$):**
  $$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}_{\boldsymbol{\theta}_l}(\mathbf{x}_l)$$

<!--en:e82272b9-->
- **Bước Euler tiến ($t_n = nh$):**
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n, t_n)$$

<!--en:d697a073-->
- **Khác biệt định tính giữa bước rời rạc và dòng:** Với $\dot{x} = -x$, dòng chính xác $\Phi_t(x) = e^{-t}x$ là song ánh trơn với mọi $t \in \mathbb{R}$, trong khi một bước Euler đơn lẻ với $h = 1$ ánh xạ $x \mapsto x - x = 0$, ép toàn bộ $\mathbb{R}$ về gốc tọa độ.

<!--en:a6b72098-->
::: {.slide title="Giới hạn ODE nơ-ron: bốn lợi ích và bốn đánh đổi"}

<!--en:e87e59a5-->
[Mô hình liên tục]{.kicker}

<!--en:14312d2d-->
Lấy giới hạn liên tục $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ đánh đổi bốn lợi ích lý thuyết lấy bốn hạn chế thực tế:

<!--en:a30a93f2-->
- **1. Dòng song ánh $\Phi_T$** $\leftrightarrow$ các quỹ đạo không cắt nhau nên bảo toàn thứ tự 1D.

<!--en:dd33f6ba-->
- **2. Bộ giải thích nghi lúc kiểm tra** $\leftrightarrow$ huấn luyện Euler thô chỉ khớp một chương trình rời rạc.

<!--en:7418d847-->
- **3. ODE liên hợp tốn bộ nhớ $O(1)$** $\leftrightarrow$ tích phân ngược trạng thái khuếch đại sai số làm tròn theo $e^{\lambda T}$.

<!--en:decef7ec-->
- **4. Hợp lý dựa trên vết $-\operatorname{tr}(\mathbf{J})$** $\leftrightarrow$ vector thăm dò Hutchinson làm phát sinh phương sai Monte Carlo.

<!--en:1109e72b-->
::: {.slide title="Đánh đổi 1: dòng liên tục trên đường thẳng bảo toàn thứ tự"}

<!--en:00351b3f-->
[Khả năng biểu diễn tô-pô]{.kicker}

<!--en:795a5d87-->
Vì quỹ đạo của một ODE Lipschitz không thể cắt nhau trong không-thời gian, ODE nơ-ron 1D kém biểu diễn hơn hẳn một khối phần dư 1 bước:

<!--en:c6a0cba0-->
- **Tính đơn điệu nghiêm ngặt trên $\mathbb{R}$:** Nếu $x < y$, quỹ đạo của chúng dưới $\dot{z} = f(z, t)$ không bao giờ gặp nhau (theo tính duy nhất Picard–Lindelöf áp dụng ngược từ giao điểm), nên $\Phi_T(x) < \Phi_T(y)$ với mọi $T > 0$.

<!--en:9ddf84aa-->
- **Vì sao phép đối xứng $x \mapsto -x$ thất bại trong 1D:** Hoán đổi $-1$ và $+1$ làm đảo ngược thứ tự. Bước phần dư rời rạc $x + f(x)$ với $f(x) = -2x$ thực hiện được $x \mapsto -x$ vì $hL = 2 > 1$ nhảy vọt qua giao điểm.

<!--en:48e010a7-->
- **Khắc phục bằng mở rộng chiều 2D:** Nhúng $x \mapsto (x, 0) \in \mathbb{R}^2$ và quay theo $\dot{\mathbf{x}} = \pi\mathbf{K}\mathbf{x}$ cho $\Phi_1 = e^{\pi\mathbf{K}} = -\mathbf{I}$, đưa $(x, 0) \to (-x, 0)$ dọc theo các nửa đường tròn không cắt nhau.

<!--en:4505c23d-->
::: {.slide title="Rời rạc hóa rồi tối ưu: huấn luyện qua bộ giải"}

<!--en:aec61804-->
[Thiết lập huấn luyện]{.kicker}

<!--en:31dc0fee-->
Để ánh xạ $64$ điểm trên đường tròn đơn vị sang hình elip tâm $(1.5, 0)$ có bán trục $(1.2, 0.4)$, ta huấn luyện mạng `tanh` gồm 32 đơn vị bằng cách lan truyền ngược trực tiếp qua $N = 10$ bước trải ra ($h = 0.1$) của **Euler** hoặc **RK4**:

<!--en:87472d31-->
Đánh giá trên mục tiêu 10 bước lúc huấn luyện, cả hai lượt chạy đều giảm MSE điểm cuối từ $O(1)$ xuống dưới $10^{-5}$.

<!--en:365e1832-->
::: {.slide title="Đánh đổi 2: ta đã học được dòng liên tục hay một chương trình?"}

<!--en:50dded7f-->
[Tinh chỉnh lúc kiểm tra]{.kicker}

<!--en:6069aa9b-->
Điều gì xảy ra nếu ta đánh giá các trường vector đã huấn luyện ở số bước mịn hơn ($N = 100$ và $N = 1000$, giữ $Nh = 1$) để tiệm cận dòng liên tục thực tại thời điểm 1, hoặc kiểm tra tính khả nghịch khứ hồi xuôi-ngược?

<!--en:8f14f44b-->
- **Euler huấn luyện một chương trình 10 bước:** Chia nhỏ kích thước bước làm mạng huấn luyện bằng Euler *tệ đi* (sai số tăng vọt từ $9 \times 10^{-4}$ lên $2 \times 10^{-2}$), vì trọng số của nó đã bù trừ cho sai số cụt thô ở $h = 0.1$.

<!--en:801b1b5b-->
- **RK4 huấn luyện một dòng thực sự:** Vì 10 bước RK4 đã chính xác tới độ chính xác làm việc, sai số điểm cuối giữ nguyên (khoảng $10^{-3}$) ở mọi số bước $N \in \{10, 100, 1000\}$.

<!--en:58243b4e-->
- **Sai số khứ hồi rời rạc:** Chạy $N$ bước Euler tiến rồi $N$ bước Euler lùi làm lệch khỏi $\mathbf{x}_0$ một lượng $O(h) = O(1/N)$ ($5.5 \times 10^{-2} \to 5.5 \times 10^{-4}$).

<!--en:0d3a0d4e-->
::: {.slide title="Ba hướng tiếp cận để huấn luyện trường vector liên tục"}

<!--en:1498b5e7-->
[Đánh đổi tính toán]{.kicker}

<!--en:b9133b2a-->
- **Euler tiến trải ra ($N = 10$):** Tốn $10$ lượt tính xuôi $+ 10$ lượt tính ngược và bộ nhớ $O(N)$, nhưng khớp phép rời rạc hóa 10 bước thô (tăng $N$ lúc kiểm tra làm tăng sai số).

<!--en:fbecd518-->
- **RK4 cổ điển trải ra ($N = 10$):** Tốn $40$ lượt tính xuôi $+ 40$ lượt tính ngược, khớp dòng liên tục thực tới bậc $O(h^4)$ trên mọi bộ giải lúc kiểm tra.

<!--en:3732bd81-->
- **Khớp hàm điểm và khớp dòng (§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}):** Hồi quy trực tiếp lên mục tiêu dạng đóng chỉ trong **1 lượt tính xuôi + 1 lượt tính ngược** và bộ nhớ $O(1)$, không cần bộ giải ODE trong vòng lặp huấn luyện.

<!--en:1240b7f9-->
::: {.slide title="Lan truyền ngược liên tục: trạng thái liên hợp a(t)"}

<!--en:7136f201-->
[Phương pháp liên hợp]{.kicker}

<!--en:5ef57e8d-->
Trong mạng rời rạc, vi phân tự động chế độ ngược lan truyền độ nhạy $\mathbf{a}_l = \frac{\partial\mathcal{L}}{\partial\mathbf{x}_l}$ ngược từ tầng $l+1$ về tầng $l$. Trong thời gian liên tục, ta theo dõi **trạng thái liên hợp** tại mọi thời điểm $t \in [0, T]$:

<!--en:4c731ce5-->
- **Ví dụ vô hướng ($\dot{x} = \theta x$, $x(0) = x_0$, $\mathcal{L} = \frac{1}{2}x(T)^2$):**
  - **Vi phân trực tiếp:** Vì $x(T) = e^{\theta T}x_0$, ta có $\frac{\partial\mathcal{L}}{\partial\theta} = x(T)\frac{\partial x(T)}{\partial\theta} = T\,x(T)^2$ ($= e^2 \approx 7.389$ tại $\theta = T = x_0 = 1$).
  - **Góc nhìn liên hợp:** Nhiễu trạng thái $\delta x(t)$ tại thời điểm $t$ được dòng còn lại khuếch đại thêm $e^{\theta(T-t)}$ tại thời điểm $T$, nên $a(t) = e^{\theta(T-t)}x(T)$, thỏa mãn ODE ngược $\dot{a}(t) = -\theta a(t)$.

<!--en:23fef549-->
::: {.slide title="Hình học liên hợp vô hướng: tích bất biến a(t)x(t)"}

<!--en:dcd3b746-->
[Hình học liên hợp]{.kicker}

<!--en:f47ab2d5-->
Một nhiễu tham số $\delta\theta$ làm dịch chuyển vận tốc tại thời điểm $t$ một lượng $\frac{\partial f}{\partial\theta}\delta\theta = x(t)\delta\theta$, và biến liên hợp $a(t)$ quy đổi dịch chuyển đó thành tác động cuối cùng lên $\mathcal{L}$:

<!--en:e18ecb4d-->
- **Trạng thái tăng theo chiều xuôi:** $x(t) = e^{\theta t}x_0$ tăng theo hàm mũ từ $t = 0$ đến $T$.

<!--en:9ae4bb02-->
- **Liên hợp giảm theo chiều xuôi:** $a(t) = e^{\theta(T-t)}x(T)$ tăng ngược từ $T$ về $0$ (co lại khi đọc từ trái sang phải).

<!--en:58c0ff51-->
- **Triệt tiêu chính xác trong tích số:**
  $$\frac{\partial\mathcal{L}}{\partial\theta} = \int_0^T a(t)\,\frac{\partial f}{\partial\theta}(x(t), \theta)\,dt = \int_0^T x(T)^2\,dt = T\,x(T)^2$$

<!--en:c5422a85-->
::: {.slide title="Phương trình liên hợp liên tục của Pontryagin"}

<!--en:d0c01ef8-->
[Định lý tổng quát]{.kicker}

<!--en:0ba99427-->
Với $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ và mất mát điểm cuối $\mathcal{L} = \ell(\mathbf{x}(T))$, biến liên hợp $\mathbf{a}(t) = \frac{\partial\mathcal{L}}{\partial\mathbf{x}(t)}$ cùng gradient tham số được giải ngược thời gian từ $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$:

<!--en:64fb8d88-->
- **Một VJP mỗi bước:** Cả hai tích đều là tích vector–Jacobi chế độ ngược thông dụng khởi tạo bằng $\mathbf{a}(t)$, không bao giờ phải lập ma trận Jacobi cỡ $d \times d$.

<!--en:120cf72e-->
::: {.slide title="Chứng minh biến phân cho phương trình liên hợp liên tục"}

<!--en:5d5ccc2a-->
[Thiết lập công thức]{.kicker}

<!--en:ae603824-->
Vì sao dấu trừ và ma trận Jacobi chuyển vị $-(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top$ xuất hiện trong ODE liên hợp ngược?

<!--en:ab6a3122-->
1. **Tuyến tính hóa nhiễu tham số ($\delta\boldsymbol{\theta}$):** Vi phân $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ cho thấy nhiễu quỹ đạo $\delta\mathbf{x}(t)$ tiến triển từ $\delta\mathbf{x}(0) = \mathbf{0}$ như sau:
   $$\delta\dot{\mathbf{x}}(t) = \frac{\partial\mathbf{f}}{\partial\mathbf{x}}\,\delta\mathbf{x}(t) + \frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,\delta\boldsymbol{\theta}$$

<!--en:001f8da6-->
2. **Vi phân tích vô hướng $\mathbf{a}(t)^\top\delta\mathbf{x}(t)$:** Theo quy tắc đạo hàm của tích, việc chọn $\dot{\mathbf{a}} = -(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top\mathbf{a}$ làm các số hạng ghép cặp trạng thái triệt tiêu hoàn toàn:
   $$\frac{d}{dt}\left(\mathbf{a}^\top\delta\mathbf{x}\right) = \dot{\mathbf{a}}^\top\delta\mathbf{x} + \mathbf{a}^\top\delta\dot{\mathbf{x}} = -\mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta} = \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta}$$

<!--en:642205c9-->
3. **Tích phân từ $0$ đến $T$:** Dùng $\delta\mathbf{x}(0) = \mathbf{0}$ và $\mathbf{a}(T)^\top\delta\mathbf{x}(T) = \delta\mathcal{L}$ thu được $\delta\mathcal{L} = \left(\int_0^T \mathbf{a}(t)^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,dt\right)\delta\boldsymbol{\theta}$.

<!--en:dd12bc7a-->
::: {.slide title="Rời rạc hóa rồi tối ưu so với tối ưu rồi rời rạc hóa"}

<!--en:e06cfaa8-->
[Liên hợp rời rạc và liên tục]{.kicker}

<!--en:d4585228-->
- **Rời rạc hóa rồi tối ưu (lan truyền ngược):** Vi phân chính xác chương trình Euler $N$ bước qua $\mathbf{a}_n = (\mathbf{I} + h\mathbf{J}(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$ (đặt điểm lưu sau mỗi $\sqrt{N}$ bước chỉ cần giữ khoảng $2\sqrt{N}$ trạng thái).

<!--en:3ab86c91-->
- **Tối ưu rồi rời rạc hóa (liên hợp liên tục):** Tích phân ngược $\dot{\mathbf{a}} = -\mathbf{J}^\top\mathbf{a}$; nếu tích phân ngược lại cả $\mathbf{x}(t)$ không có điểm lưu, một mode co $\lambda = 50$ sẽ khuếch đại sai số làm tròn `fp64` lên $e^{50T} \approx 5 \times 10^{21}$ lần.

<!--en:42592fb6-->
::: {.slide title="Đo lường liên hợp rời rạc và liên tục trong không gian 2D"}

<!--en:1b718c47-->
[Kiểm chứng số]{.kicker}

<!--en:07cedd21-->
Trên xoắn ốc phẳng $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ với hàm mất mát $\mathcal{L} = \frac{1}{2}\|\mathbf{x}(T)\|^2$ tại $T = 2$, tích phân liên hợp liên tục là $\frac{\partial\mathcal{L}}{\partial\mathbf{A}} = \int_0^T \mathbf{a}(t)\mathbf{x}(t)^\top\,dt$:

<!--en:d7204d29-->
::: {.slide title="Đánh đổi 3: tích phân ngược khuếch đại độ trôi theo e^(λT)"}

<!--en:0b618086-->
[Bộ nhớ và độ trôi số học]{.kicker}

<!--en:29a0a0e2-->
Tính ma trận Jacobi $\mathbf{J}(\mathbf{x}(t))$ trong lượt truyền liên hợp ngược đòi hỏi các trạng thái chiều xuôi $\mathbf{x}(t)$. Điều gì sẽ hỏng nếu ta xóa băng ghi chiều xuôi và tích phân ngược $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$ từ $\mathbf{x}(T)$ với bộ nhớ $O(1)$?

<!--en:cd8dfc72-->
- **Co theo chiều xuôi = bùng nổ theo chiều ngược:** Một mode xuôi ổn định $\dot{x} = -\lambda x$ ($\lambda > 0$) trở thành mode ngược mất ổn định $\dot{x} = +\lambda x$ khi tích phân lùi từ $T$ về $0$.

<!--en:91ce63f4-->
- **Khuếch đại thảm khốc sai số làm tròn float64:** Trên một mode cứng $\lambda = 50$, sai số làm tròn `float64` cỡ $\delta \approx 10^{-16}$ ở trạng thái cuối lưu trữ $\mathbf{x}(T)$ tăng vọt lên $e^{50T}\delta$:
  - Tại $T = 0.25$: độ trôi là $e^{12.5} \cdot 10^{-16} \approx 2.7 \times 10^{-11}$.
  - Tại $T = 1.00$: độ trôi là $e^{50} \cdot 10^{-16} \approx 5 \times 10^{5}$ (phá hủy hoàn toàn quỹ đạo và gradient).

<!--en:97aa55fa-->
**Thực hành hệ thống tốt nhất:** Dùng **rời rạc hóa rồi tối ưu** (lan truyền ngược qua bộ giải) kèm **lưu điểm kiểm tra kích hoạt** sau mỗi $\sqrt{N}$ bước – chỉ lưu $2\sqrt{N} \approx 63$ trạng thái khi $N = 1000$ và tính lại từng đoạn *theo chiều xuôi* thời gian để không có mode nào bị tích phân ngược chiều ổn định của nó.

<!--en:59a580f8-->
::: {.slide title="Phương trình Liouville: phép đổi biến tức thời"}

<!--en:f63dcac2-->
[Dòng chuẩn hóa liên tục]{.kicker}

<!--en:f51b625b-->
Trên một bước ngắn $h$, ma trận Jacobi của dòng $\mathbf{I} + h\mathbf{J} + o(h)$ thỏa mãn $\det(\mathbf{I} + h\mathbf{J}) = 1 + h\operatorname{tr}(\mathbf{J}) + O(h^2)$. Cho $h \to 0$ thu được **quy tắc vết Liouville**:

<!--en:a28eef25-->
- **Không cần định thức $O(d^3)$:** Tích phân logarit mật độ dọc theo quỹ đạo chỉ dùng vết bậc nhất.

<!--en:e530ae49-->
::: {.slide title="Độ phân kỳ như độ co thể tích và biến thiên mật độ"}

<!--en:9914b045-->
[Trực giác hình học]{.kicker}

<!--en:fffe81dd-->
Lấy tích phân $-\operatorname{tr}(\mathbf{J})$ từ $0$ đến $T$ thay thế tổng các log-định thức $O(d^3)$ qua từng tầng bằng một tích phân đường duy nhất:

<!--en:277c5376-->
- **Trường hợp riêng tuyến tính (công thức Jacobi):** Với $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$, $\det(e^{\mathbf{A}t}) = e^{t\operatorname{tr}\mathbf{A}}$. Trên xoắn ốc co ($\operatorname{tr}\mathbf{A} = -0.5 - 0.5 = -1$), diện tích hình tròn co lại theo hệ số $e^{-1.2} \approx 0.30$ tại $t = 1.2$ trong khi mật độ dọc theo mỗi quỹ đạo tăng lên $e^{+1.2} \approx 3.32$ lần.

<!--en:c98c53ce-->
::: {.slide title="Kiểm chứng tích phân vết dọc theo dòng phi tuyến"}

<!--en:1b718c47-2-->
[Kiểm chứng số]{.kicker}

<!--en:3915a277-->
Trên trường vector phi tuyến `tanh` gồm 8 đơn vị $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1)$, độ phân kỳ $\operatorname{tr}\mathbf{J}(\mathbf{x})$ biến thiên liên tục dọc quỹ đạo, nhưng tích phân thời gian RK4 của nó vẫn khớp với log-định thức sai phân hữu hạn $\log|\det D\Phi_1(\mathbf{x}_0)|$ tới 8 chữ số:

<!--en:178fed37-->
::: {.slide title="Bộ ước lượng vết Hutchinson và FFJORD"}

<!--en:892c09d3-->
[Ước lượng vết ngẫu nhiên]{.kicker}

<!--en:b3110c1f-->
Với mọi vector thăm dò đẳng hướng $\boldsymbol{\epsilon}$ thỏa mãn $\mathbb{E}[\boldsymbol{\epsilon}\boldsymbol{\epsilon}^\top] = \mathbf{I}$, **bộ ước lượng Hutchinson** tính $\operatorname{tr}(\mathbf{J})$ chỉ trong **một** phép VJP chế độ ngược:

<!--en:29a8ec71-->
- **Rademacher ($\epsilon_i \in \{\pm 1\}$) vượt trội Gauss:** Vì $\epsilon_i^2 \equiv 1$ một cách tất định, vector thăm dò Rademacher có **phương sai đường chéo bằng không** ($2\sum_{i \neq j} S_{ij}^2$ so với $2\sum_{i,j} S_{ij}^2$ của Gauss).

<!--en:e45d9dfc-->
::: {.slide title="So sánh vector thăm dò Rademacher và Gauss với d = 50"}

<!--en:6326b828-->
[Phương sai bộ ước lượng]{.kicker}

<!--en:65c12617-->
Trên $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) - \mathbf{x}$ trong không gian $d = 50$ chiều, số hạng kéo $-\mathbf{x}$ đóng góp $-1$ vào mọi phần tử đường chéo $J_{ii}$ ($\operatorname{tr}\mathbf{J} \approx -50$). Vì $\boldsymbol{\epsilon}^\top\boldsymbol{\epsilon} = d = 50$ một cách tất định đối với Rademacher, loại thăm dò này tránh được phần phạt phương sai đường chéo $2\sum_i J_{ii}^2 \approx 100$ của thăm dò Gauss:

<!--en:ff1dd51c-->
::: {.slide title="Đánh đổi 4: giữ cố định hay lấy mới vector thăm dò dọc quỹ đạo"}

<!--en:49ab8b88-->
[Đánh đổi thiết kế trong FFJORD]{.kicker}

<!--en:126e6c22-->
Khi tích phân $\int_0^T \boldsymbol{\epsilon}^\top\mathbf{J}(\mathbf{x}(t))\boldsymbol{\epsilon}\,dt$ qua $N$ bước của bộ giải, ta nên giữ cố định một vector thăm dò $\boldsymbol{\epsilon}$ cho cả quỹ đạo hay lấy mới $\boldsymbol{\epsilon}_n$ ở từng bước?

<!--en:94dfc910-->
- **Vector thăm dò lấy mới ($\text{SD} \propto 1/\sqrt{N}$):** Sai số độc lập giữa các bước tự trung bình hóa (độ lệch chuẩn giảm từ $1.7$ tại $N=10$ xuống $0.17$ tại $N=1000$), nhưng bơm nhiễu trắng vào vế phải ODE làm hỏng bộ điều khiển kích thước bước thích nghi.

<!--en:70f3774d-->
- **Vector thăm dò giữ cố định (chuẩn FFJORD):** Giữ cố định $\boldsymbol{\epsilon}$ giúp hệ ODE mở rộng hoàn toàn tất định và trơn cho RK45 cùng lan truyền ngược liên hợp, trong khi SGD theo minibatch tự trung bình hóa phương sai thăm dò cỡ $O(1)$ qua các mẫu và các vòng lặp huấn luyện.

<!--en:30c238e5-->
::: {.slide title="Khối phần dư khả nghịch so với dòng liên tục"}

<!--en:d2e8dcc7-->
[Chuỗi co rời rạc]{.kicker}

<!--en:c32ff1ee-->
Điều gì xảy ra nếu ta giữ nguyên các bước phần dư rời rạc $F(\mathbf{x}) = \mathbf{x} + \mathbf{g}(\mathbf{x})$ thay vì lấy giới hạn liên tục $h \to 0$?

<!--en:8a783be6-->
- **Tính khả nghịch nhờ ánh xạ co Banach ($c < 1$):** Nếu $\mathbf{g}$ có hằng số Lipschitz $c = \|\mathbf{J}_{\mathbf{g}}\|_2 < 1$ (nhờ chuẩn hóa phổ), thì $\mathbf{x} = \mathbf{y} - \mathbf{g}(\mathbf{x})$ là ánh xạ co, biến $F$ thành song ánh toàn cục có ánh xạ ngược tính được bằng lặp điểm bất động với tốc độ cấp số nhân $c^k$.

<!--en:f9e34fbb-->
- **Log-định thức dạng chuỗi lũy thừa (i-ResNet):** Khi $\|\mathbf{J}_{\mathbf{g}}\|_2 \le c < 1$, khai triển $\log(1 + \lambda_i)$ theo các trị riêng của $\mathbf{J}_{\mathbf{g}}$ biểu diễn log-định thức rời rạc thành chuỗi vết vô hạn:
  $$\log\det(\mathbf{I} + \mathbf{J}_{\mathbf{g}}) = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\!\left(\mathbf{J}_{\mathbf{g}}^k\right)$$

<!--en:87249839-->
- **Vì sao dòng liên tục chiếm ưu thế:** ResNet khả nghịch rời rạc buộc phải ép $\|\mathbf{J}_{\mathbf{g}}\|_2 < 1$ và tốn $K$ phép VJP tuần tự mỗi tầng để cắt cụt chuỗi lũy thừa, trong khi dòng chuẩn hóa liên tục **chỉ cần số hạng vết tuyến tính $k = 1$** là $h\operatorname{tr}(\mathbf{J})$ mà không bị trần Lipschitz.

<!--en:a0363035-->
::: {.slide title="Liên hợp với chi phí dọc đường và điều chuẩn động năng"}

<!--en:9ec76c86-->
[Mở rộng ODE liên hợp]{.kicker}

<!--en:54cd0d73-->
Trong thực tế, dòng chuẩn hóa liên tục thường cộng thêm vào mất mát điểm cuối $\ell_T(\mathbf{x}(T))$ một số hạng phạt tích phân dọc đường $\mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol{\theta}, t)\,dt$ nhằm khuyến khích quỹ đạo thẳng và không cứng:

<!--en:e453a38a-->
- **ODE liên hợp có số hạng nguồn dọc đường:** Mở rộng chứng minh biến phân làm xuất hiện $-\nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t)$ đóng vai trò nguồn liên tục bơm độ nhạy dọc theo lượt truyền ngược:
  $$\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^{\!\top}\mathbf{a}(t) - \nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t), \qquad \mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$$

<!--en:c16d833e-->
- **Điều chuẩn động năng và chuẩn Frobenius của Jacobi (RNODE):** Phạt $\ell(\mathbf{x}, \boldsymbol{\theta}, t) = \|\mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)\|^2 + \lambda\|\mathbf{J}(\mathbf{x}, t)\|_F^2$ ngăn quỹ đạo uốn cong hay trở nên cứng, giúp giảm số lần đánh giá hàm của bộ giải thích nghi đi nhiều bậc độ lớn.

<!--en:2bf2e644-->
::: {.slide title="Kiểm tra khái niệm: khả năng biểu diễn, liên hợp và mật độ"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:5301bcce-->
Hãy tự kiểm tra mức độ nắm vững về ODE nơ-ron và dòng chuẩn hóa liên tục:

<!--en:acdd2a93-->
1. **Cản trở của dòng 1D:** Vì sao khối phần dư 1 tầng $x \mapsto x - 3x = -2x$ đảo ngược được chiều của đường thẳng thực, trong khi không có ODE nơ-ron Lipschitz $\dot{x} = f(x, t)$ nào trên $\mathbb{R}$ có thể ánh xạ $(-1, 1) \mapsto (2, -2)$?

<!--en:179fb183-->
2. **Lưu điểm kiểm tra so với tích phân ngược:** Trên hệ có mode tắt dần nhanh $\lambda = 50$ trong khoảng $T = 1$, vì sao lưu điểm kiểm tra kích hoạt vẫn ổn định trong khi tích phân ngược khôi phục trạng thái làm mất sạch cả 16 chữ số có nghĩa của `float64`?

<!--en:dbfb637a-->
3. **Lựa chọn bộ ước lượng vết:** Với ma trận Jacobi đường chéo $\mathbf{J} = \mathrm{diag}(c_1, \ldots, c_d)$, phương sai của một vector thăm dò Hutchinson **Rademacher** $\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}$ bằng bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:45690742-->
1. Trong không gian 1D, hai quỹ đạo liên tục xuất phát từ $-1$ và $+1$ buộc phải cắt nhau tại một thời điểm trung gian $s \in (0, T)$ nếu muốn đảo thứ tự, vi phạm tính duy nhất nghiệm Picard–Lindelöf. Một bước rời rạc có $hL = 3 > 1$ nhảy vọt qua gốc tọa độ chỉ trong một bước.

<!--en:f71290ac-->
2. Lưu điểm kiểm tra giữ lại các trạng thái trên lượt truyền xuôi và chỉ tính lại các đoạn ngắn **theo chiều xuôi** thời gian ($e^{-50\Delta t}$ làm co sai số), không bao giờ tích phân ngược nơi hệ số $e^{+50T} \approx 5 \times 10^{21}$ làm bùng nổ sai số làm tròn.

<!--en:18858dd5-->
3. **Bằng không.** Với ma trận đường chéo, $S_{ij} = 0$ với mọi $i \ne j$, và $\sum_i \epsilon_i^2 c_i = \sum_i (\pm 1)^2 c_i = \sum_i c_i = \operatorname{tr}(\mathbf{J})$ cho giá trị chính xác chỉ với một vector thăm dò Rademacher duy nhất.

<!--en:e58b2a6d-->
::: {.slide title="Tóm tắt: ODE nơ-ron, liên hợp và dòng liên tục"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:043dda0e-->
| Thành phần | Phương trình liên tục | Chi phí tính toán và đánh đổi thực tế |

<!--en:21023a7a-->
| **Ánh xạ xuôi ODE nơ-ron** | $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ | Song ánh $\Phi_T$; cần bộ giải chính xác (RK4) hoặc hồi quy trực tiếp để học dòng thực sự |

<!--en:d446f1bf-->
| **ODE liên hợp liên tục** | $\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^\top\mathbf{a}(t)$, $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ | Lan truyền ngược độ nhạy với 1 VJP mỗi bước; dùng lưu điểm kiểm tra chiều xuôi để tránh độ trôi $e^{\lambda T}$ |

<!--en:d0958aa9-->
| **Gradient tham số** | $\frac{\partial\mathcal{L}}{\partial\boldsymbol{\theta}} = \int_0^T \left(\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\right)^\top\mathbf{a}(t)\,dt$ | Lan truyền ngược qua Euler chính xác cho chương trình rời rạc và lệch $O(h)$ so với gradient của dòng |

<!--en:8d2cec5d-->
| **Logarit mật độ tức thời** | $\frac{d}{dt}\log p_t(\mathbf{x}(t)) = -\operatorname{tr}\!\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right) = -\nabla\cdot\mathbf{f}$ | Thay các định thức Jacobi rời rạc bậc $O(d^3)$ bằng tích phân đường 1D của vết |

<!--en:f671b1a5-->
| **Vết Hutchinson (FFJORD)** | $\operatorname{tr}(\mathbf{J}) = \mathbb{E}\!\left[\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}\right]$ ($\epsilon_i \in \{\pm 1\}$) | Ước lượng vết không chệch với 1 VJP mỗi bước; thăm dò Rademacher triệt tiêu phương sai đường chéo |
