<!--en:7902ddfd-->
# Đọc thêm

<!--en:d2ffd1d7-->
Xuyên suốt chương này, chúng ta đã chứng minh các kết quả chính dưới những giả thiết đẹp đẽ mà thực tế học sâu thường xuyên vượt ra ngoài: mạng ReLU chứa đầy các điểm gãy sắc nhọn, băng ghi của chế độ ngược dễ dàng vượt quá bộ nhớ GPU và tích phân một nghìn chiều không thể đặt lên lưới điểm. Các ghi chú ngắn dưới đây tóm tắt điều gì xảy ra khi những giả thiết đó không còn thỏa mãn, tiếp nối bởi danh sách chọn lọc gồm sách giáo trình, khóa học và tài liệu hướng dẫn bao quát nội dung cốt lõi của chương. Hai chủ đề gắn trực tiếp với việc huấn luyện hằng ngày và đáng đọc trước tiên: trường bảo toàn, giúp giải thích theo nghĩa nào lan truyền ngược qua các điểm gãy vẫn hợp lệ, và đánh dấu trạng thái đệ quy, giúp kiểm soát bộ nhớ trên các phép tính dài. Không có nội dung nào khác trong cuốn sách phụ thuộc vào mục này.

<!--en:6b973d86-->
## Đạo hàm tại điểm gãy

<!--en:aff6a25c-->
### Trường bảo toàn

<!--en:358b97f6-->
Như :numref:`sec_mdl-single_variable_calculus` minh họa, việc áp dụng quy ước chuẩn $\mathrm{ReLU}'(0)=0$ dẫn đến một hiện tượng bất thường khá thú vị: nếu viết hàm đồng nhất dưới dạng $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)=x$, lan truyền ngược trả về hệ số góc $0$ tại $x=0$, một con số vừa không phải đạo hàm thực sự vừa không phải dưới gradient hợp lệ của $x$. Dưới vi phân cổ điển không thể giải thích hành vi này, vì quy tắc tổng và quy tắc dây chuyền của chúng chỉ nghiệm đúng dưới dạng quan hệ bao hàm tập hợp một khi các hàm thành phần không còn lồi. Để lấp khoảng trống đó, :citet:`Bolte.Pauwels.2021` đưa ra khái niệm *trường bảo toàn* (conservative field), một mở rộng đa trị của đạo hàm tuân theo quy tắc dây chuyền ngay từ cách xây dựng và trùng với gradient thông thường ở mọi nơi bên ngoài một tập có độ đo bằng không. Lan truyền ngược với bất kỳ lựa chọn hệ số góc cố định nào tại mỗi điểm gãy luôn trả về một phần tử của trường như vậy. Và vì sao tập ngoại lệ gồm các điểm gãy lại nhỏ đến mức vô hại? Theo định lý Rademacher :cite:`Rademacher.1919`, mọi hàm Lipschitz trên $\mathbb R^n$ đều khả vi hầu khắp nơi, nên các điểm gãy của hàm mất mát trong mạng ReLU chỉ chiếm một tập có độ đo bằng không.

<!--en:303b85df-->
Công trình đó cũng giải quyết câu hỏi thực tiễn rằng liệu hạ gradient ngẫu nhiên dẫn dắt bởi các giá trị lan truyền ngược này có còn hội tụ hay không. Đối với các hàm mất mát xây dựng từ những tầng mạng nơ-ron tiêu chuẩn, với giả thiết dãy điểm lặp bị chặn cùng các điều kiện thông thường về cỡ bước và nhiễu gradient, dãy điểm lặp hội tụ về tập các điểm tới hạn nơi trường bảo toàn chứa số không. Đảm bảo đó đúng trong số học chính xác, trong khi với số dấu phẩy động độ chính xác hữu hạn, các điểm lặp thực sự rơi trúng các điểm gãy. :numref:`sec_mdl-single_variable_calculus` cho biết tần suất xuất hiện hiện tượng này trên ba mức độ chính xác số, theo phép đo của :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` và bản đính chính năm 2023 của họ, đồng thời chỉ ra rằng lựa chọn $\mathrm{ReLU}'(0)$ rốt cuộc ảnh hưởng rất ít đến quá trình huấn luyện.

<!--en:6e481674-->
### Phương pháp dưới gradient

<!--en:862dfc2d-->
Tối ưu hóa trơn dựa trên bổ đề giảm, vốn đảm bảo rằng một bước nhỏ ngược chiều gradient sẽ làm giảm hàm mục tiêu. Các hàm không trơn phá vỡ đảm bảo đó: tại điểm cực tiểu của $|x|$, dưới gradient hợp lệ $\tfrac12$ thực chất lại hướng lên dốc, như đã chỉ ra trong :numref:`sec_mdl-single_variable_calculus`. Đáng chú ý là phương pháp dưới gradient vẫn hội tụ, bởi phép phân tích của nó theo dõi khoảng cách Euclid tới điểm cực tiểu thay vì bản thân giá trị hàm mục tiêu. Với cỡ bước giảm dần thỏa mãn $\sum_t\eta_t=\infty$ và $\sum_t\eta_t^2<\infty$, giá trị hàm mục tiêu tốt nhất ghi nhận được sẽ hội tụ về giá trị cực tiểu. Để đạt tốc độ hội tụ tối ưu cần một lịch cỡ bước khác: với hàm lồi có chuẩn của các dưới gradient không vượt quá $G$, xuất phát từ khoảng cách $R$ tới điểm cực tiểu, cỡ bước hằng số $R/(G\sqrt T)$ đưa điểm tốt nhất trong $T$ bước lặp vào phạm vi sai lệch không quá $RG/\sqrt T$ so với cực tiểu. Khi số chiều vượt quá $T$, không phương pháp nào chỉ dựa trên dưới gradient có thể cải thiện tốc độ này quá một thừa số hằng :cite:`Nesterov.2018`. Để xem trình bày có hệ thống về giải tích dưới vi phân, bao gồm điều kiện chính xác để quy tắc tổng đạt dấu bằng, hãy tham khảo :citet:`Rockafellar.1970`.

<!--en:44bd0467-->
## Đạo hàm của ánh xạ nhận giá trị vector và ma trận

<!--en:f29c7da0-->
### Định lý giá trị trung bình cho ánh xạ nhận giá trị vector

<!--en:4a2725c0-->
Trong không gian một chiều, định lý giá trị trung bình ở :numref:`sec_mdl-single_variable_calculus` đảm bảo tồn tại điểm trung gian $\xi$ sao cho $f(b)-f(a)=f'(\xi)(b-a)$. Người ta dễ ngỡ đẳng thức tương tự vẫn đúng cho đường cong nhận giá trị vector $\boldsymbol\gamma:\mathbb R\to\mathbb R^n$, nhưng nó thất bại hoàn toàn. Hãy xét đường tròn đơn vị $\boldsymbol\gamma(t)=(\cos t,\sin t)$: sau một vòng quay trọn vẹn tại $t=2\pi$, đường cong quay về điểm xuất phát nên $\boldsymbol\gamma(2\pi)-\boldsymbol\gamma(0)=\mathbf 0$, thế nhưng vận tốc $\boldsymbol\gamma'(\xi)$ có độ dài đơn vị và không bao giờ bằng $\mathbf 0$ với mọi $\xi$. Điều còn giữ được ở số chiều cao hơn chỉ là *bất đẳng thức giá trị trung bình*, $\|\boldsymbol\gamma(b)-\boldsymbol\gamma(a)\|\le\sup_\xi\|\boldsymbol\gamma'(\xi)\|\,|b-a|$ (Định lý 5.19 trong :citet:`Rudin.1976`). May mắn thay, các cận Taylor trong :numref:`sec_mdl-multivariable_calculus` không bao giờ cần phiên bản vector của định lý này, vì chúng thu hẹp hàm mất mát vô hướng lên một đoạn thẳng, nơi định lý một biến thông thường áp dụng trực tiếp.

<!--en:9d2f8415-->
### Ma trận Jacobi của ánh xạ nhận giá trị ma trận

<!--en:792c9e0f-->
Trong :numref:`sec_mdl-matrix-calculus`, chúng ta lấy đạo hàm của các hàm mất mát vô hướng, nên mỗi gradient đều thuận tiện có cùng kích thước với biến ma trận tương ứng. Tuy nhiên, một khi lấy đạo hàm của hàm nhận giá trị ma trận theo đầu vào ma trận, đạo hàm đầy đủ trở thành một mảng bốn chỉ số. Cách chuẩn để giữ cho đại số vẫn tuyến tính và quen thuộc là làm phẳng cả hai ma trận bằng toán tử xếp chồng theo cột $\operatorname{vec}$, biến tensor bốn chỉ số thành một ma trận Jacobi thông thường. Dưới phép làm phẳng này, vi phân ma trận $d\mathbf F=\mathbf A\,d\mathbf X\,\mathbf B$ trở thành $d\operatorname{vec}\mathbf F=(\mathbf B^\top\otimes\mathbf A)\,d\operatorname{vec}\mathbf X$ và quy tắc dây chuyền chỉ đơn giản là nhân các tích Kronecker. :citet:`Giles.2008b` cung cấp danh mục tra cứu tiện lợi gồm các quy tắc vi phân chế độ xuôi và chế độ ngược cho tích ma trận, ma trận nghịch đảo, định thức và các phép phân rã ma trận tiêu chuẩn.

<!--en:0a27cc09-->
## Vi phân tự động

<!--en:e876fc98-->
### Tích lũy ma trận Jacobi tối ưu

<!--en:e9f3b586-->
Như :numref:`sec_mdl-matrix-calculus` cho thấy, chỉ riêng việc đổi thứ tự nhân một chuỗi ma trận Jacobi đã có thể làm thay đổi chi phí tính toán xấp xỉ theo hệ số bằng độ rộng của tầng. Với một chuỗi thẳng gồm $K$ nhân tử, việc tìm cách đặt ngoặc rẻ nhất chính là bài toán nhân chuỗi ma trận cổ điển mà quy hoạch động giải được trong thời gian $O(K^3)$. Một đồ thị tính toán tổng quát có rẽ nhánh và kết nối tắt mở ra không gian thứ tự khử lớn hơn nhiều: mỗi nút trung gian có thể được khử bằng cách nhân các đạo hàm riêng trên những cạnh đi vào và đi ra khỏi nó theo bất kỳ trình tự nào. Bài toán tìm thứ tự khử có số phép nhân ít nhất hóa ra là NP-đầy đủ :cite:`Naumann.2008`. Do đó, các framework học sâu không tìm cách tối ưu hóa toàn cục thứ tự khử; thay vào đó, chúng cung cấp chế độ xuôi, chế độ ngược cùng các phép hợp của hai chế độ, để người dùng tự chọn chế độ phù hợp. :citet:`Griewank.Walther.2008` phát triển phép khử đỉnh, cạnh và mặt trong trường hợp tổng quát đầy đủ, đồng thời tổng quan các chiến lược heuristic dùng trong trình biên dịch đạo hàm.

<!--en:a06624e4-->
### Đánh dấu trạng thái đệ quy

<!--en:094675ad-->
Sơ đồ đánh dấu trạng thái một cấp trong :numref:`sec_mdl-matrix-calculus-autodiff` giảm đỉnh bộ nhớ kích hoạt xuống còn $T/s+s$ trạng thái lưu trữ, đạt mức $2\sqrt T$ tại kích thước khối tối ưu $s$ với cái giá là thêm một lượt lan truyền xuôi :cite:`Chen.Xu.Zhang.ea.2016`. Đối với các chuỗi rất dài hoặc các bộ giải lặp trải phẳng, ngay cả bộ nhớ $O(\sqrt T)$ vẫn có thể là quá lớn. Áp dụng đệ quy cùng ý tưởng đó bên trong từng phân đoạn tính lại sẽ hạ bộ nhớ xuống tận $O(\log T)$ trong khi đòi hỏi chi phí tính lại $O(T\log T)$ :cite:`Griewank.1992`. Khi mọi bước đều có chi phí như nhau, lịch đánh dấu trạng thái nhị thức của Griewank được chứng minh là tối ưu cho mọi ngân sách bộ nhớ cố định :cite:`Griewank.Walther.2008`. Trong thực tế, các tiện ích đánh dấu trạng thái lập trình một cấp đánh dấu cho mỗi khối được chỉ định.

<!--en:17f669c1-->
PyTorch cung cấp `torch.utils.checkpoint`.

<!--en:27148441-->
TensorFlow cung cấp `tf.recompute_grad`.

<!--en:9ff8db7f-->
JAX cung cấp `jax.checkpoint`; việc lồng các khối đó cho phép bạn tự xây dựng lịch đệ quy theo cách thủ công.

<!--en:ddd1af4b-->
### Chế độ Taylor

<!--en:73310c4e-->
Tính đạo hàm theo hướng cấp $k$ bằng cách lồng vi phân tự động chế độ xuôi $k$ lần rất lãng phí, vì mỗi lần lồng làm gấp đôi trạng thái và mang theo $2^k$ thành phần cho mỗi giá trị. *Chế độ Taylor* (Taylor mode) tránh sự bùng nổ hàm mũ này bằng cách thay số kép bằng chuỗi lũy thừa cắt cụt $a_0+a_1\varepsilon+\cdots+a_k\varepsilon^k$ thỏa mãn điều kiện $\varepsilon^{k+1}=0$. Mỗi phép toán sơ cấp lan truyền toàn bộ $k+1$ hệ số chỉ trong một lượt: phép nhân chập hai dãy hệ số trong $O(k^2)$ phép toán, còn các hàm siêu việt như $\exp$, $\log$ và $\sin$ thu được từ các hệ thức truy hồi có cùng chi phí $O(k^2)$ :cite:`Griewank.Walther.2008`. Bài tập tính đạo hàm bậc hai trong một lượt lan truyền xuôi ở :numref:`sec_mdl-matrix-calculus-autodiff` chính là trường hợp $k=2$.

<!--en:1ffe76e6-->
`jax.experimental.jet` lập trình chế độ Taylor cho bậc $k$ tùy ý.

<!--en:d48bdc26-->
### Gradient xuôi

<!--en:40b1e987-->
Vi phân chế độ ngược đòi hỏi lưu trữ băng ghi các giá trị trung gian, trong khi chế độ xuôi tránh được băng ghi nhưng lại cần một lượt chạy cho mỗi tham số đầu vào. :citet:`Baydin.Pearlmutter.Syme.ea.2022` né tránh cả hai chi phí này bằng cách chạy một lượt lan truyền xuôi duy nhất dọc theo vector tiếp tuyến Gauss ngẫu nhiên $\mathbf v\sim\mathcal N(\mathbf 0,\mathbf I)$ và lấy $(\nabla\ell^\top\mathbf v)\,\mathbf v$ làm ước lượng gradient ngẫu nhiên. Vì $\mathbb{E}[\mathbf v\mathbf v^\top]=\mathbf I$, ước lượng này là không chệch, và với $n$ tham số thì sai số trung bình bình phương của nó bằng $(n+1)\|\nabla\ell\|^2$. Băng ghi bộ nhớ biến mất hoàn toàn, nhưng sự đánh đổi rất rõ rệt: sai số ước lượng điển hình xấp xỉ $\sqrt n$ lần chuẩn của gradient thực, mức có thể xoay xở được với mô hình nhỏ nhưng quá đắt đỏ ở quy mô mạng nơ-ron hiện đại.

<!--en:3484711e-->
## Phép lấy tích phân

<!--en:76ccb530-->
### Tích phân Lebesgue

<!--en:3afd9d00-->
Tích phân Riemann chia miền xác định thành các khoảng con, một chiến lược sụp đổ trước các hàm gián đoạn dữ dội: như đã chỉ ra trong :numref:`sec_mdl-integral_calculus`, hàm chỉ báo của tập số hữu tỷ có các tổng gắn nhãn không bao giờ hội tụ, và ngay cả giới hạn từng điểm của một dãy hàm khả tích Riemann cũng chưa chắc còn khả tích Riemann. Ý tưởng sâu sắc của Lebesgue là cắt lát miền giá trị thay vì miền xác định: đo kích thước của tập hợp nơi $f$ vượt quá từng mức độ cao, rồi cộng các độ đo đó lại. Những tập có độ đo bằng không, chẳng hạn tập số hữu tỷ hay tia $\theta=0$ trong hệ tọa độ cực, không đóng góp gì cả, nhờ vậy hàm chỉ báo của tập số hữu tỷ có tích phân gọn gàng bằng $0$. Cả :numref:`sec_mdl-integral_calculus` lẫn :numref:`sec_mdl-expectation-gradients` đều viện dẫn ba định lý chủ lực của lý thuyết này mà không chứng minh: định lý Fubini–Tonelli, công thức đổi biến $n$ chiều và phép lấy vi phân dưới dấu tích phân trên miền vô hạn. Cả ba đều dựa trên định lý hội tụ đơn điệu và định lý hội tụ bị chặn, vốn quy định khi nào được phép hoán đổi giới hạn với tích phân: nếu $f_k\to f$ từng điểm và $|f_k|\le g$ với cùng một hàm khả tích $g$, thì $\int f_k\to\int f$ :cite:`Folland.1999`.

<!--en:aa9afb07-->
### Tựa Monte Carlo

<!--en:380436fc-->
Trong :numref:`subsec_mdl-monte-carlo`, chúng ta đã so sánh lưới bậc hai có sai số suy giảm theo $N^{-2/d}$ với tích phân Monte Carlo có sai số suy giảm theo $N^{-1/2}$ bất kể số chiều. Tuy nhiên, các mẫu thuần ngẫu nhiên không tránh khỏi việc để lại những cụm dồn ngẫu nhiên và các khoảng trống. Các tập điểm *độ lệch thấp* (chẳng hạn dãy Sobol, dãy Halton và quy tắc dàn) được xây dựng để lấp đầy hình lập phương đơn vị đều hơn nhiều, đạt sai số $O(N^{-1}(\log N)^d)$ cho các hàm dưới dấu tích phân có biến phân bị chặn (theo nghĩa Hardy và Krause). Nếu chỉ xét thuần túy như một đảm bảo cho trường hợp xấu nhất, cận này khá đáng suy ngẫm: bỏ qua hằng số, nó chỉ xuống thấp hơn $N^{-1/2}$ khi vượt qua vài nghìn điểm với $d=2$ và vượt qua $10^{15}$ điểm với $d=5$. Trong thực tế, phương pháp tựa Monte Carlo vẫn thường xuyên vượt trội Monte Carlo thông thường ngay cả ở số chiều cao, thường vì các hàm dưới dấu tích phân thực tế chủ yếu phụ thuộc vào một số nhỏ tọa độ hiệu dụng tại mỗi thời điểm. Vì một tập điểm tất định không có sẵn thanh sai số, *tựa Monte Carlo ngẫu nhiên hóa* dịch chuyển hoặc xáo trộn ngẫu nhiên các điểm để những lần lặp độc lập cho ước lượng phương sai không chệch. :citet:`Owen.2013` trình bày cả phương pháp tất định lẫn ngẫu nhiên hóa trong các chương 15–17.

<!--en:26a4906a-->
### Bộ ước lượng gradient ngoài hàm điểm và theo đường đi

<!--en:aca1b809-->
Trong :numref:`sec_mdl-expectation-gradients`, chúng ta đã suy ra bộ ước lượng hàm điểm và bộ ước lượng theo đường đi, đồng thời giảm phương sai của bộ ước lượng hàm điểm bằng một đường cơ sở hằng số. Những biến kiểm soát tinh vi hơn khai thác chính cấu trúc của mô hình: REBAR :cite:`Tucker.Mnih.Maddison.ea.2017` trừ đi gradient theo đường đi của một phép nới lỏng liên tục khỏi bộ ước lượng hàm điểm rồi cộng bù lại kỳ vọng giải tích của nó, qua đó hạ phương sai trong khi vẫn giữ ước lượng không chệch cho biến ngẫu nhiên rời rạc. Bản thân các phép nới lỏng liên tục, chẳng hạn Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` và bộ ước lượng truyền thẳng :cite:`Bengio.Leonard.Courville.2013`, đem lại phương sai thấp với cái giá là tạo ra độ chệch so với hàm mục tiêu rời rạc ban đầu. Hướng tiếp cận thứ ba, *đạo hàm nhận giá trị độ đo* (measure-valued derivative), biểu diễn đạo hàm của hàm mật độ xác suất thành hiệu có trọng số của hai hàm mật độ và ước lượng gradient bằng cách lấy mẫu từ cả hai. :citet:`Mohamed.Rosca.Figurnov.ea.2020` thống nhất cả ba họ phương pháp trong một khuôn khổ chung và nêu rõ điều kiện áp dụng của từng họ.

<!--en:5fd245f8-->
## Sách, khóa học và tài liệu hướng dẫn

<!--en:f3e47eb0-->
**Sách**

<!--en:68dc8bfa-->
- [Mathematics for Machine Learning](https://mml-book.github.io/) của Deisenroth, Faisal và Ong: Chương 5 ("Vector Calculus") trình bày gradient, ma trận Jacobi và quy tắc dây chuyền cho học máy (:numref:`sec_mdl-single_variable_calculus` và :numref:`sec_mdl-multivariable_calculus`).

<!--en:22f58cb0-->
- [Calculus](https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/) của Gilbert Strang (MIT OpenCourseWare): giáo trình miễn phí có các chương về tích phân, định lý cơ bản và tích phân bội bổ trợ cho :numref:`sec_mdl-integral_calculus`.

<!--en:04840500-->
- [The Matrix Cookbook](https://archive.org/details/imm3274) của Petersen và Pedersen: bảng tra cứu các hằng đẳng thức đạo hàm ma trận hữu ích để kiểm tra kết quả suy ra bằng phương pháp vi phân (:numref:`sec_mdl-matrix-calculus`).

<!--en:b4291163-->
- [Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation](https://epubs.siam.org/doi/book/10.1137/1.9780898717761) của Griewank và Walther, cùng [The Art of Differentiating Computer Programs](https://epubs.siam.org/doi/book/10.1137/1.9781611972078) của Naumann: hai chuyên khảo chuẩn mực về chế độ xuôi và chế độ ngược, VJP và JVP, đánh dấu trạng thái và trình biên dịch đạo hàm (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:6eeb657c-->
**Khóa học và tài liệu hướng dẫn**

<!--en:0fa7dd2a-->
- [Essence of Calculus](https://www.3blue1brown.com/topics/calculus) của 3Blue1Brown, [Single Variable Calculus (18.01SC)](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/) và [Multivariable Calculus (18.02SC)](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/) trên MIT OpenCourseWare.

<!--en:fc48b701-->
- [Matrix Calculus for Machine Learning and Beyond (18.S096)](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/) của Edelman và Johnson (MIT OCW), [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/) của Parr và Howard, cùng [matrixcalculus.org](https://www.matrixcalculus.org/) của Laue, Mitterreiter và Giesen.

<!--en:8c4697b5-->
- [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/) của Christopher Olah, [Automatic Differentiation in Machine Learning: a Survey](https://www.jmlr.org/papers/volume18/17-468/17-468.pdf) của Baydin và cộng sự, [The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) và [Autodidax](https://docs.jax.dev/en/latest/autodidax.html) trong tài liệu JAX (:numref:`sec_mdl-matrix-calculus-autodiff`), cùng [Monte Carlo Gradient Estimation in Machine Learning](https://jmlr.org/papers/v21/19-346.html) của Mohamed và cộng sự cho bộ ước lượng hàm điểm (REINFORCE), tái tham số hóa theo đường đi và giảm phương sai bằng biến kiểm soát (:numref:`sec_mdl-expectation-gradients`).

<!--en:9b6632a7-->
[Thảo luận](https://d2l.discourse.group/t/36858)
