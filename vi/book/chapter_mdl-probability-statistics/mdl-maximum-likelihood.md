<!--en:3644fdb1-->
# Hợp lý cực đại

<!--en:e92cc6a3-->
Giả sử ta tung một đồng xu mười ba lần và thấy chín lần ngửa, bốn lần sấp. Ai cũng sẽ ước lượng xác suất xuất hiện mặt ngửa là $9/13\approx 0.69$. Thế nhưng hai câu hỏi tự nhiên lập tức nối tiếp theo: vì sao lại là đúng con số ấy, và ta nên tin tưởng nó tới mức nào? Liệu đồng xu đó vẫn có thể là một đồng xu cân bằng hay không?

<!--en:c68c9c18-->
Một nguyên lý duy nhất trả lời trọn vẹn cả hai câu hỏi: hãy chọn bộ tham số mà dưới đó dữ liệu quan sát được có xác suất xảy ra cao nhất. Đó là nguyên lý *hợp lý cực đại* (maximum likelihood) – nền tảng đứng sau gần như mọi hàm mất mát huấn luyện trong cuốn sách này. Với đồng xu, nguyên lý trả về $9/13$. Với mạng nơ-ron, nguyên lý biến một giả định về nhiễu trên biến mục tiêu thành chính hàm mất mát mà ta cực tiểu hóa: cả sai số bình phương lẫn entropy chéo mà các chương trước sử dụng vì tính hiệu quả thực nghiệm đều nảy sinh theo con đường này. Đáng chú ý hơn, vẫn cùng hàm mất mát đó còn cho biết dữ liệu neo chặt các tham số tới mức nào. Hàm mất mát càng uốn cong sắc nét quanh điểm cực tiểu thì thanh sai số càng nhỏ, và đối với đồng xu của ta, độ cong ấy sẽ cho biết mười ba lần tung đã đủ để bác bỏ giả thuyết đồng xu cân bằng hay chưa.

<!--en:cc540d0a-->
Trước đó, :numref:`sec_mdl-statistics` đã đo sai số của những ước lượng viết sẵn ở dạng đóng như trung bình mẫu hay tỷ lệ mẫu. Ở đây, ước lượng được định nghĩa thông qua một bài toán tối ưu hóa và thanh sai số của nó bước thẳng ra từ bản thân hàm mất mát. Trước hết ta chỉ ra cách các hàm mất mát tiêu chuẩn ở những chương trước suy ra từ hợp lý cực đại. Tiếp đó ta đi vào trọng tâm của mục: ước lượng hợp lý cực đại chính xác tới đâu? Kết quả chính cần ghi nhớ là khi cỡ mẫu tăng lên, sai số ước lượng tiến về phân phối Gauss với phương sai được ấn định bởi độ cong của hàm mất mát. Cuối cùng, tình huống quan sát thấy ba mặt ngửa liên tiếp sẽ cho thấy điều gì trục trặc khi dữ liệu khan hiếm và cách một niềm tin tiên nghiệm có trước khi nhìn dữ liệu biến thành bộ điều chuẩn. Các mô hình mà một phần của mỗi quan sát bị ẩn đi sẽ tiếp nối trong :numref:`sec_mdl-latent-em-elbo`.

<!--en:41bbec26-->
## Nguyên lý hợp lý cực đại

<!--en:00296956-->
Một mô hình xác suất gán một xác suất cho mỗi tập dữ liệu mà nó có thể sinh ra. Khi dữ liệu thực tế đã nằm trong tay, ta xoay ngược góc nhìn đó lại: giữ cố định tập dữ liệu đã quan sát và hỏi xem chúng có xác suất cao tới đâu dưới từng cấu hình ứng viên của bộ tham số.

<!--en:08a25fd0-->
Ký hiệu $\boldsymbol{\theta}$ là bộ tham số của mô hình và $X$ là tập dữ liệu quan sát được. **Hàm hợp lý** (likelihood) là xác suất của dữ liệu quan sát được (hoặc hàm mật độ đối với dữ liệu liên tục) khi được xem như một hàm số theo bộ tham số $P(X\mid\boldsymbol{\theta})$. **Ước lượng hợp lý cực đại** (MLE) là giá trị tham số làm cực đại hóa hàm này:

<!--en:87107ceb-->
Trong mọi bộ tham số ứng viên, MLE chọn ra bộ tham số khiến những gì ta thực sự quan sát được trở nên hợp lý nhất. Lưu ý rằng quy tắc này xem $\boldsymbol{\theta}$ là một hằng số chưa biết chứ không phải một biến ngẫu nhiên: nó chỉ gán xác suất cho các tập dữ liệu, không bao giờ gán xác suất cho các giá trị tham số. Sự phân biệt đó sẽ trở nên quan trọng khi ta đưa thêm phân phối tiên nghiệm vào trong :numref:`subsec_mdl-map`.

<!--en:9de53f69-->
### Đồng xu

<!--en:72271f94-->
Một đồng xu lệch là mô hình đơn giản nhất để ta triển khai nguyên lý này thấu đáo từ đầu tới cuối. Tham số duy nhất của nó là xác suất ra mặt ngửa $\theta$. Trong :numref:`sec_mdl-distributions` ta từng gọi con số này là $p$; nay khi nó đóng vai trò ẩn số cần ước lượng, ta viết là $\theta$. Vì các lần tung độc lập nhau nên xác suất của chúng nhân với nhau, do đó một chuỗi kết quả cụ thể gồm $n_H$ lần ngửa và $n_T$ lần sấp có xác suất

<!--en:b9162c58-->
Khi được nhìn như một hàm theo $\theta$, biểu thức này chính là hàm hợp lý. Với chuỗi mười ba lần tung HHHTHTTHHHHHT của ta có $n_H=9$ lần ngửa và $n_T=4$ lần sấp, hàm hợp lý là $\theta^9(1-\theta)^4$. Một đồng xu cân bằng gán cho chuỗi này xác suất $2^{-13}\approx 1.2\times10^{-4}$, trong khi đồng xu có $\theta=9/13$ gán xác suất $3.3\times10^{-4}$ – cao gấp khoảng $2.7$ lần.

<!--en:e8a8035e-->
Để tìm điểm cực đại, trước tiên ta lấy logarit. Vì hàm logarit đồng biến ngặt nên nó giữ nguyên vị trí điểm cực đại đồng thời biến tích thành tổng rất dễ lấy đạo hàm. Cho đạo hàm bằng không ta được

<!--en:f845be7a-->
Hai đầu mút $\theta=0$ và $\theta=1$ gán xác suất bằng không cho bất kỳ chuỗi nào chứa cả mặt ngửa lẫn mặt sấp, nên điểm cực đại bắt buộc nằm trong khoảng mở $(0,1)$ và điểm dừng tìm được đúng là điểm cực đại toàn cục. Lặp lại cùng phép tính đó cho hàm hợp lý tổng quát :eqref:`eq_mdl-coin-like` cho ta

<!--en:99261961-->
MLE cho xác suất mặt ngửa của đồng xu đơn giản chính là tần suất mặt ngửa quan sát được, đúng như trực giác đòi hỏi. Tuy nhiên hãy nhìn kỹ biểu thức đạo hàm: nếu mã hóa mỗi lần tung bằng $x\in\{0,1\}$ (với $x=1$ là ngửa và $x=0$ là sấp), đạo hàm là tổng của từng số hạng ứng với mỗi lần tung $x/\theta-(1-x)/(1-\theta)$. Mỗi số hạng là gradient của log xác suất trên một quan sát đơn lẻ, và đại lượng này sẽ bước ra vị trí trung tâm khi ta đo độ chính xác của $\hat\theta$.

<!--en:cc6aa2b7-->
Bây giờ giả sử vẫn cùng tần suất đó nhưng thu được từ số lần tung gấp mười lần: $90$ lần ngửa trong $130$ lần tung. Ước lượng điểm không hề thay đổi vì chỉ phụ thuộc vào tỷ số. Thứ thay đổi là mức độ sắc bén mà dữ liệu khoanh vùng ước lượng đó. Bên dưới, ta vẽ cả hai đường cong hợp lý và chia mỗi đường cho giá trị cực đại của riêng nó để hai đường dùng chung một trục tung.

<!--en:725f24b2-->
Cả hai đường cong đều đạt đỉnh tại $9/13\approx 0.69$, nhưng đường thứ hai hẹp hơn khoảng ba lần. Ở đoạn sau của mục này, ta sẽ biến bề rộng của đỉnh này thành một thanh sai số chính xác.

<!--en:621112da-->
### Hàm âm log hợp lý

<!--en:90c51331-->
Bài toán đồng xu cho ta nghiệm dạng đóng. Một mô hình hàng triệu tham số thì không có nghiệm như thế nên ta buộc phải tối ưu hóa bằng phương pháp số, và trong số học dấu phẩy động thì hàm hợp lý thô hoàn toàn không thể dùng trực tiếp. Với $n$ điểm dữ liệu độc lập, hàm hợp lý là tích của $n$ xác suất,

<!--en:c899d086-->
mỗi thừa số nằm trong đoạn $[0,1]$. Một tỷ thừa số quanh mức $1/2$ nhân với nhau bằng khoảng $(1/2)^{10^9}$, bị tràn dưới về số không trong mọi định dạng dấu phẩy động từ rất lâu trước khi ta kịp tính gradient.

<!--en:2f3b9197-->
Phép lấy logarit biến tích đó thành một tổng nằm gọn gàng trong miền biểu diễn số:

<!--en:422baa99-->
Do đó cực đại hóa hàm hợp lý tương đương với cực đại hóa *hàm log hợp lý* $\log P(X\mid\boldsymbol{\theta})$. Vì các thư viện tối ưu hóa được viết theo quy ước cực tiểu hóa hàm mất mát thay vì cực đại hóa hàm mục tiêu, ta đổi dấu và định nghĩa **hàm âm log hợp lý** (NLL):

<!--en:bd443aad-->
NLL là tổng của từng số hạng trên mỗi quan sát, đo mức độ bất ngờ của mô hình trước từng điểm dữ liệu. Với đồng xu, hàm này có dạng $\ell(\theta) = -\big(n_H\log\theta + n_T\log(1-\theta)\big)$, và không có gì ngăn cản ta cực tiểu hóa nó bằng hạ gradient giống như khi không biết nghiệm dạng đóng. Bên dưới, ta chạy hạ gradient trên gần chín triệu lần tung và đối chiếu kết quả với $n_H/(n_H+n_T)$.

<!--en:f3aa628c-->
Hạ gradient hội tụ đúng về $0.9713$, khớp với tần suất quan sát tới toàn bộ các chữ số in ra. Tốc độ học $10^{-9}$ thoạt nhìn rất nhỏ, và chính phép lấy tổng hàm mất mát đã ép ta phải chọn như vậy: gradient của mất mát cộng gộp trên gần chín triệu lần tung mang theo nhân tử $n$, làm bước nhảy ổn định lớn nhất co nhỏ tương ứng (:numref:`subsec_mdl-quadratic-model`). Đó là lý do các hàm mất mát minibatch xuyên suốt cuốn sách này luôn lấy trung bình trên các mẫu thay vì lấy tổng.

<!--en:12d31a22-->
Phép lấy logarit còn mang lại cho gradient dạng cộng tính gọn đẹp,

<!--en:1514f5ea-->
với mỗi mẫu đóng góp một số hạng độc lập, trong khi áp dụng trực tiếp quy tắc đạo hàm tích lên hàm hợp lý sẽ sinh ra $n$ tích mà mỗi tích gồm $n-1$ nhân tử. Nhờ vậy, một minibatch lấy ngẫu nhiên các mẫu sẽ cho ước lượng không chệch của $\nabla\ell$, đặt nền tảng cho hạ gradient ngẫu nhiên vận hành.

<!--en:9dab9615-->
## Hàm mất mát dưới góc nhìn âm log hợp lý

<!--en:c6d5823b-->
Với bài toán đồng xu, ta đã dẫn xuất hàm NLL trực tiếp từ một mô hình xác suất. Ngược lại, ở những chương trước ta viết thẳng các hàm mất mát huấn luyện như sai số bình phương hay entropy chéo rồi sử dụng chúng vì chúng vận hành hiệu quả. Phần lớn các hàm mất mát quen thuộc ấy hóa ra chính là hàm âm log hợp lý ẩn mình, đồng nghĩa với việc chọn một hàm mất mát thực chất là đang chọn một mô hình xác suất cho dữ liệu.

<!--en:c902b856-->
### Entropy chéo và mức sàn entropy

<!--en:0b93d8d9-->
Hàm mất mát huấn luyện của một bộ phân loại là NLL trung bình, và đường cong huấn luyện của nó thường chững lại ở một giá trị dương thay vì chạm mức 0. Để hiểu giá trị đó biểu thị điều gì và nó có thể xuống thấp tối đa tới đâu, ta hãy viết lại NLL trung bình thành tổng trên các kết quả phân biệt thay vì tổng trên từng mẫu riêng lẻ. Gọi $\hat p_{\textrm{data}}$ là *phân phối thực nghiệm* của mẫu dữ liệu: một kết quả $x$ xuất hiện $n_x$ lần trong tổng số $n$ quan sát sẽ nhận xác suất $\hat p_{\textrm{data}}(x) = n_x/n$, tức tần suất quan sát được của nó. Với chuỗi tung đồng xu của ta, $\hat p_{\textrm{data}}(\textrm{H}) = 9/13$ và $\hat p_{\textrm{data}}(\textrm{T}) = 4/13$.

<!--en:aae716fc-->
Bây giờ ta gom nhóm tổng trên các điểm dữ liệu thành tổng trên các *kết quả phân biệt*, gộp chung mọi quan sát có $x_i = x$. Trên bài toán đồng xu, chín lần ngửa gom lại thành chín bản sao của $\log p_{\boldsymbol{\theta}}(\textrm{H})$, nên mặt ngửa đi vào phép tính trung bình với trọng số $9/13$ và mặt sấp với trọng số $4/13$. Tổng quát hơn,

<!--en:5b13c9f0-->
Vế phải chính là *entropy chéo* (entropy chéo) từ phân phối thực nghiệm tới mô hình, $\textrm{CE}(p,q)=-\sum_x p(x)\log q(x)$. Vì phép nhân với hằng số dương $1/n$ không làm dịch chuyển điểm cực tiểu, hợp lý cực đại cho các kết quả rời rạc hoàn toàn tương đương với cực tiểu hóa entropy chéo. Chỉ một dòng gom nhóm đã giải thích vì sao hàm mất mát phân loại lại mang cái tên đó.

<!--en:c1ecf05e-->
Entropy chéo này có thể giảm thấp tối đa tới mức nào? Nó tách gọn thành một phần do dữ liệu ấn định cứng và một phần do mô hình kiểm soát. Nhắc lại từ :numref:`subsec_mdl-max-entropy-derivation` rằng entropy của phân phối $p$ trên tập hữu hạn là $H(p) = -\sum_x p(x)\log p(x)$, tức mức độ bất ngờ trung bình của nó. Phân kỳ Kullback–Leibler (KL) $D_{\textrm{KL}}(p\,\|\,q) = \sum_x p(x)\log\frac{p(x)}{q(x)}$ đo lượng bất ngờ tăng thêm trung bình khi dùng $q$ trong khi phân phối thực là $p$ (:numref:`sec_mdl-information_theory` phát triển đầy đủ cả hai khái niệm). Xuyên suốt mục này ta dùng logarit tự nhiên nên cả ba đại lượng đều tính bằng đơn vị *nat*. Cộng thêm rồi trừ bớt $\sum_x p(x)\log p(x)$ cho ta

<!--en:cb90934e-->
Để ý rằng entropy chỉ phụ thuộc vào riêng $p$; duy nhất phân kỳ KL phụ thuộc vào mô hình $q$. Theo bất đẳng thức Gibbs (:numref:`subsec_mdl-max-entropy-derivation`), phân kỳ KL không bao giờ âm và chỉ bằng không khi $q=p$.

<!--en:1f720c5e-->
Đặt $p=\hat p_{\textrm{data}}$ và $q=p_{\boldsymbol{\theta}}$, ta thấy mất mát huấn luyện không bao giờ xuống thấp hơn entropy của các tần suất quan sát được, và chỉ chạm tới mức sàn đó nếu họ mô hình đủ khả năng tái tạo chính xác những tần suất ấy. Toàn bộ phần mà quá trình huấn luyện có thể cắt giảm chỉ là phân kỳ KL từ tần suất thực nghiệm tới mô hình. Với đồng xu của ta, mức sàn bằng $H(9/13) = -\tfrac{9}{13}\log\tfrac{9}{13}-\tfrac{4}{13}\log\tfrac{4}{13} =
0.617$ nat. Mô hình đồng xu cân bằng có entropy chéo bằng $\log 2 = 0.693$ nat, để lại khoảng hở KL là $0.076$ nat; mô hình với $\theta=0.9$ để lại khoảng hở $0.164$ nat. :numref:`fig_mdl-mle-kl` vẽ toàn bộ đường cong này.

<!--en:6969a66f-->
![Entropy chéo tính trên mỗi lần tung cho dữ liệu đồng xu ($9$ ngửa và $4$ sấp) theo tham số xác suất mặt ngửa $\theta$ của mô hình. Mất mát không bao giờ xuống dưới entropy của tần suất quan sát được là $0.617$ nat (đường nét đứt), chạm mức sàn đó tại MLE $9/13$ và vượt lên trên mức sàn tại mọi giá trị $\theta$ khác đúng một lượng bằng phân kỳ KL từ tần suất dữ liệu tới mô hình (màu cam): $0.076$ nat tại $\theta=1/2$ và $0.164$ nat tại $\theta=0.9$.](../img/mdl-prob-mle-kl.svg)

<!--en:1fcb2650-->
Cùng đồng nhất thức trên áp dụng trực tiếp cho bộ phân loại. Một bộ phân loại mô hình hóa $p_{\boldsymbol{\theta}}(y\mid\mathbf x)$ và NLL trung bình của nó lấy trung bình $-\log p_{\boldsymbol{\theta}}(y_i\mid\mathbf x_i)$ trên tập huấn luyện. Gom nhóm các mẫu theo đầu vào sẽ khôi phục lại phân rã entropy chéo tại từng đầu vào phân biệt, với tần suất nhãn thực nghiệm tại đầu vào đó đóng vai trò $\hat p_{\textrm{data}}$ (bài tập :exref:`ex_mdl-maximum-likelihood-cross-entropy-floor`). Với nhãn one-hot và đầu ra softmax, NLL trung bình này chính xác là mất mát entropy chéo softmax của :numref:`sec_softmax`. Trong một tập dữ liệu điển hình, mỗi đầu vào huấn luyện chỉ xuất hiện đúng một lần nên phân phối nhãn thực nghiệm tại từng đầu vào đều có dạng one-hot và mức sàn mất mát huấn luyện bằng không bất kể nhãn nhiễu tới đâu. Mức sàn bất khả quy mà người làm thực hành chạm phải xuất hiện trên tập dữ liệu giữ lại kiểm định, nơi mất mát kỳ vọng không thể xuống dưới entropy có điều kiện của nhãn khi biết đầu vào (:numref:`subsec_mdl-irreducible-loss`).

<!--en:60cc2b99-->
Mô hình ngôn ngữ cũng là cùng bộ phân loại đó nhưng với tập nhãn cực lớn: đầu vào là đoạn văn bản tính tới hiện tại, nhãn là token kế tiếp và quá trình huấn luyện cực tiểu hóa NLL trung bình trên mỗi token. Chỉ số này thường được báo cáo qua hàm mũ của nó là *perplexity* (:numref:`subsec_perplexity`), biểu thị số lượng token đồng khả năng gây ra cùng mức độ bất ngờ trung bình. Ở đây mức sàn trên dữ liệu kiểm định nằm rất xa số không. Hầu hết các câu văn đều có nhiều cách viết tiếp hợp lý, nên entropy có điều kiện của token kế tiếp rất lớn và không một mô hình nào dù khổng lồ tới đâu có thể ép mất mát kiểm định xuống dưới ngưỡng đó.

<!--en:b83d2ebc-->
### Hàm mật độ

<!--en:238fc373-->
Đối với dữ liệu liên tục, định nghĩa hàm hợp lý cần thêm một bước nhỏ. Xác suất quan sát trúng một số thực chính xác tuyệt đối luôn bằng không, nên nếu hiểu theo nghĩa đen thì hàm hợp lý sẽ bằng $0$ với mọi $\boldsymbol{\theta}$ và không thể phân biệt cấu hình tham số này với cấu hình tham số khác. Thay vào đó, ta chỉ yêu cầu mỗi quan sát khớp trong phạm vi một dung sai nhỏ $\epsilon$, rồi nhận thấy $\epsilon$ tự khắc triệt tiêu khỏi bài toán tối ưu hóa.

<!--en:d5142451-->
Với các quan sát độc lập cùng phân phối $x_1,\ldots,x_n$ có hàm mật độ $p(x\mid\boldsymbol{\theta})$, xác suất để mọi $X_i$ đều rơi vào đoạn có bề rộng $\epsilon$ quanh $x_i$ tính đến bậc nhất theo $\epsilon$ là

<!--en:674e2ec1-->
Lấy âm logarit cho ta

<!--en:7ccc9105-->
Dung sai $\epsilon$ chỉ góp mặt qua hằng số cộng $-n\log\epsilon$ vốn không phụ thuộc vào $\boldsymbol{\theta}$. Đòi hỏi độ chính xác bốn chữ số hay bốn trăm chữ số cũng chỉ làm dịch hằng số đó mà không xê dịch điểm cực tiểu, vì vậy ta bỏ nó đi và cực tiểu hóa $-\sum_i \log p(x_i\mid\boldsymbol{\theta})$ giống hệt trường hợp rời rạc. Hãy luôn nhớ rằng giá trị hàm mật độ tự thân nó không phải là một xác suất: chỉ tích $\epsilon\, p(x_i\mid\boldsymbol{\theta})$ mới xấp xỉ một xác suất, do đó $p$ mang đơn vị nghịch đảo của $x$ và hoàn toàn có thể vượt quá $1$.

<!--en:f9e9c160-->
Dạng quần thể của đồng nhất thức entropy chéo chuyển thẳng sang dữ liệu liên tục. Âm log mật độ trung bình trên mẫu vẫn là hàm mục tiêu của ta, và kỳ vọng của nó dưới mật độ sinh dữ liệu thực $p_\star$ bằng

<!--en:dd145cb3-->
nhờ cùng lập luận cộng thêm rồi trừ bớt với tích phân thay cho phép lấy tổng. Vì *entropy vi phân* $h(p_\star)$ không phụ thuộc vào $\boldsymbol{\theta}$, hợp lý cực đại ở cấp độ quần thể vẫn cực tiểu hóa phân kỳ KL. Đồng nhất thức mẫu hữu hạn của trường hợp rời rạc không có bản tương ứng liên tục vì phân phối thực nghiệm của $n$ số thực phân biệt không phải là một hàm mật độ.

<!--en:665fce96-->
### Nhiễu Gauss và sai số bình phương

<!--en:8e29cb4f-->
Hàm mất mát hồi quy tiêu chuẩn bước ra từ cùng nguyên lý trên ngay khi ta chỉ định mô hình nhiễu cho biến mục tiêu. :numref:`subsec_normal_distribution_and_squared_loss` đã thiết lập mối liên hệ này cho hồi quy tuyến tính, và không có bước nào trong phép dẫn xuất ấy phụ thuộc vào giả thiết mô hình tuyến tính. Giả sử mỗi mục tiêu bằng dự đoán của mô hình cộng nhiễu Gauss có phương sai *cố định*, $y_i \sim \mathcal{N}(\hat y_i, \sigma^2)$ với $\hat y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i)$. Cộng âm logarit của hàm mật độ Gauss $(2\pi\sigma^2)^{-1/2}\exp\!\big(-(y-\hat y)^2/(2\sigma^2)\big)$ trên $n$ mẫu độc lập cho ta

<!--en:e23d34d0-->
Vì phương sai $\sigma^2$ cố định nên số hạng thứ hai là hằng số theo $\boldsymbol{\theta}$ và thừa số đứng đầu $1/(2\sigma^2)$ là một hằng số dương. Cực tiểu hóa NLL này do đó tương đương với cực tiểu hóa $\sum_i (y_i-\hat y_i)^2$: hồi quy sai số bình phương chính là ước lượng hợp lý cực đại dưới giả thiết phần dư tuân theo phân phối Gauss. Cùng công thức ấy kết nối nhiều hàm mất mát quen thuộc – bao gồm bốn hàm liệt kê trong bảng dưới đây – với NLL của một phân phối có điều kiện $p(y\mid\mathbf x)$. Mỗi hàng thu được bằng cách lấy âm logarit của phân phối tương ứng rồi lược bỏ các hằng số không phụ thuộc vào $\boldsymbol{\theta}$.

<!--en:6c9dfe37-->
| Mô hình nhiễu $p(y\mid\mathbf x)$ | Hàm âm log hợp lý $-\log p(y\mid\mathbf x)$ | Hàm mất mát học sâu |

<!--en:e8053d92-->
| Phân phối Gauss, phương sai cố định $\sigma^2$ | $\tfrac{1}{2\sigma^2}(y-\hat y)^2 + \textrm{const}$ | sai số bình phương trung bình (MSE) |

<!--en:7165db82-->
| Bernoulli | $-\,y\log\hat p - (1-y)\log(1-\hat p)$ | entropy chéo nhị phân (BCE) |

<!--en:3b1b3acf-->
| Phân phối hạng mục (one-hot $y$) | $-\sum_k y_k \log \hat p_k$ | entropy chéo softmax |

<!--en:a5eb476b-->
| Laplace, thang đo cố định $s$ | $\tfrac{1}{s}\lvert y-\hat y\rvert + \textrm{const}$ | sai số tuyệt đối trung bình (MAE) |

<!--en:1f419ee2-->
Đối với tất cả các hàm mất mát trên, chọn một hàm mất mát chính là chọn một mô hình nhiễu. Tuy nhiên không phải mọi hàm mất mát hữu ích đều xuất hiện theo cách này: mất mát bản lề của máy vector hỗ trợ không có hằng số chuẩn hóa độc lập với đầu ra của mô hình, nên nó không phải là NLL của bất kỳ phân phối có điều kiện nào kể cả khi cho phép sai khác một hằng số cộng (bài tập :exref:`ex_mdl-maximum-likelihood-losses-not-likelihoods`).

<!--en:94c9ee22-->
Việc chọn mô hình nhiễu nào lập tức tạo ra khác biệt lớn ngay khi có một điểm ngoại lai lọt vào dữ liệu. Giả sử ta khớp một hằng số duy nhất $c$ vào năm số đo cảm biến $\{1,2,3,4,100\}$ mà số đo cuối cùng đến từ một cảm biến bị hỏng. Dưới nhiễu Gauss, ta cực tiểu hóa $\tfrac12\sum_i(y_i-c)^2$ có đạo hàm $-\sum_i(y_i-c)$ bằng không tại trung bình mẫu $c=22$. Dưới nhiễu Laplace, ta cực tiểu hóa $\sum_i\lvert y_i-c\rvert$ – tổng của những đường chữ V mà hệ số góc tại $c$ bằng số phép đo nhỏ hơn $c$ trừ đi số phép đo lớn hơn nó. Hệ số góc đó âm ở bên trái trung vị và dương ở bên phải trung vị, nên điểm cực tiểu nằm ngay tại trung vị $c=3$. Giá như số đo thứ năm là $5$ thì cả hai mô hình nhiễu đều đã trả về $3$. Như :numref:`fig_mdl-mle-gauss-laplace` minh họa, một số đo lỗi duy nhất kéo tuột nghiệm khớp Gauss tới tận $22$ nhưng không hề làm suy chuyển nghiệm khớp Laplace.

<!--en:e811a738-->
![Khớp một hằng số duy nhất $c$ với các số đo $1, 2, 3, 4, 100$. (a) Hàm âm log hợp lý từng mẫu theo phần dư: dạng parabol bậc hai với nhiễu Gauss, dạng chữ V với nhiễu Laplace. (b) Tổng mất mát bình phương tạo thành một parabol có điểm cực tiểu là trung bình mẫu $22$ bị kéo lệch hẳn về phía điểm ngoại lai. (c) Tổng mất mát tuyệt đối gấp khúc tại mỗi số đo (các vạch đen) và đạt cực tiểu tại trung vị $3$; mỗi điểm dữ liệu chỉ kéo $c$ với một đơn vị độ dốc bất kể nó nằm xa tới đâu.](../img/mdl-prob-mle-gauss-laplace.svg)

<!--en:1d135791-->
## Độ chính xác của ước lượng hợp lý cực đại

<!--en:85d0ff97-->
Bây giờ ta có thể quay lại câu hỏi mở đầu: ta nên chắc chắn tới mức nào về con số $9/13$? Với một tỷ lệ mẫu, :numref:`sec_mdl-statistics` đã cho công thức sai số chuẩn $\sqrt{\hat\theta(1-\hat\theta)/n}$ dùng để ước lượng độ lệch chuẩn của $\hat\theta$ qua các lần lấy mẫu lặp lại. Tuy nhiên trong một mô hình tổng quát, MLE không phải là một trung bình mẫu đơn giản, nên ta cần một phương pháp tổng quát để đọc thanh sai số trực tiếp từ hàm mất mát. Hai thành phần đảm nhận công việc này: gradient từng mẫu ta đã gặp ở bài toán đồng xu và độ cong của hàm NLL.

<!--en:c3704833-->
### Hàm điểm và thông tin Fisher

<!--en:17c5aa23-->
**Hàm điểm** (score) của một quan sát đơn lẻ là gradient của log xác suất theo bộ tham số,

<!--en:8a3dd1d6-->
Khái niệm này tổng quát hóa gradient từng lần tung của đồng xu sang bất kỳ mô hình xác suất nào, và phương trình $\sum_i s(x_i;\hat{\boldsymbol{\theta}}) = \mathbf 0$ chính là điều kiện tối ưu bậc nhất xác định vị trí của MLE.

<!--en:007dc6c1-->
Một tính chất đáng chú ý của hàm điểm là tại tham số thực, kỳ vọng của nó bằng không. Để thấy lý do, hãy lấy đạo hàm điều kiện chuẩn hóa $\int p(x\mid\boldsymbol{\theta})\,dx = 1$ dưới dấu tích phân:

<!--en:2943a4e2-->
trong đó đẳng thức thứ ba dùng đồng nhất thức đạo hàm logarit $\nabla_{\boldsymbol{\theta}}\, p = p\,\nabla_{\boldsymbol{\theta}} \log p = p\,s$. Nói bằng lời, khi lấy trung bình trên dữ liệu sinh ra từ chính mô hình, gradient của hàm log hợp lý triệt tiêu ngay tại bộ tham số đã sinh ra dữ liệu đó. Vì hàm điểm có kỳ vọng bằng không nên ma trận hiệp phương sai của nó bằng đúng mômen bậc hai. Hiệp phương sai đó được gọi là **thông tin Fisher** (Fisher information) :cite:`Fisher.1925`:

<!--en:9e397d6f-->
Đẳng thức ở giữa phản ánh tính chất kỳ vọng bằng không. Đẳng thức cuối cùng là *đồng nhất thức thông tin*: phương sai của hàm điểm bằng độ cong kỳ vọng của hàm NLL. Kết quả này thu được bằng cách lấy đạo hàm $\mathbb{E}_{\boldsymbol{\theta}}[s]=\mathbf 0$ thêm một lần nữa và tiếp tục đưa đạo hàm vào dưới dấu tích phân. Quy tắc đạo hàm tích tách biểu thức thành hai số hạng,

<!--en:f4f453b5-->
Thay $\nabla_{\boldsymbol{\theta}}\, p = p\,s$ vào tích phân thứ hai sẽ biến nó thành $\mathbb{E}_{\boldsymbol{\theta}}[\,s\,s^\top]$, để lại

<!--en:fe6e04fd-->
chuyển vế trực tiếp sẽ cho ra đẳng thức cuối của :eqref:`eq_mdl-fisher`. Về mặt trực giác, hàm NLL uốn cong càng sắc nét thì tham số càng được ghim chặt, ngược lại hàm NLL phẳng để tham số lỏng lẻo khó xác định. Thông tin Fisher đo độ cong NLL của một quan sát đơn lẻ lấy trung bình trên dữ liệu sinh từ mô hình.

<!--en:f0f4b148-->
Cả hai phép dẫn xuất trên đều đưa đạo hàm vào trong dấu tích phân mà chưa bàn tới điều kiện áp dụng. Các kết quả tiếp theo dựa trên một danh sách ngắn các *điều kiện chính quy* mà ta tập hợp một lần tại đây:

<!--en:8a183e75-->
- hàm mật độ khả vi liên tục cấp hai theo $\boldsymbol{\theta}$;

<!--en:83e9392f-->
- miền giá trị của nó – tức tập các $x$ có $p(x\mid\boldsymbol{\theta})>0$ – không phụ thuộc vào $\boldsymbol{\theta}$;

<!--en:969da502-->
- được phép đổi thứ tự lấy đạo hàm và lấy tích phân (công cụ của :numref:`sec_mdl-expectation-gradients`), giúp bảo chứng cho đẳng thức thứ hai trong cả hai phép biến đổi ở trên và cũng chính là bước sẽ bị phá vỡ nếu miền giá trị dịch chuyển theo tham số;

<!--en:92987ba2-->
- tham số thực nằm ở phần trong của không gian tham số;

<!--en:2aede1c9-->
- thông tin Fisher hữu hạn và không suy biến.

<!--en:a26379ff-->
Bài tập :exref:`ex_mdl-maximum-likelihood-relu-symmetries` và :exref:`ex_mdl-maximum-likelihood-moving-support` chỉ ra cụ thể điều gì sẽ hỏng khi thông tin Fisher suy biến hoặc khi miền giá trị dịch chuyển theo tham số.

<!--en:c9a42c40-->
Ta hãy tính $I(\theta)$ trên ba mô hình có độ phong phú tăng dần. Trước hết, với đồng xu, một lần tung $x\in\{0,1\}$ có hàm log hợp lý $\log p(x\mid\theta) = x\log\theta + (1-x)\log(1-\theta)$, nên hàm điểm và đạo hàm cấp hai của nó là

<!--en:f2ddbe7f-->
Lấy $-\mathbb{E}[\,\cdot\,]$ với $\mathbb{E}[x]=\theta$ cho thông tin Fisher trên mỗi lần tung cùng nghịch đảo của nó chia cho $n$:

<!--en:09263b4b-->
Để ý rằng lượng thông tin mỗi lần tung đạt cực tiểu tại $\theta = 1/2$: đồng xu cân bằng là trường hợp khó xác định chính xác nhất vì mỗi lần tung mang ít thông tin nhất về xác suất mặt ngửa.

<!--en:672e7d8f-->
Tiếp theo, một mô hình hai tham số minh họa cho dạng ma trận. Với phân phối Gauss có trung bình $\mu$ và độ lệch chuẩn $\sigma$, NLL của một quan sát sai khác một hằng số là $\log\sigma + (x-\mu)^2/(2\sigma^2)$. Đạo hàm cấp hai theo $\mu$ bằng $1/\sigma^2$, còn đạo hàm cấp hai theo $\sigma$ bằng $-1/\sigma^2+3(x-\mu)^2/\sigma^4$ có kỳ vọng bằng $2/\sigma^2$. Đạo hàm hỗn hợp $2(x-\mu)/\sigma^3$ có kỳ vọng bằng không nên các phần tử ngoài đường chéo triệt tiêu và $I(\mu,\sigma)=\operatorname{diag}(1/\sigma^2,\,2/\sigma^2)$. Hàm NLL uốn cong theo phương $\sigma$ sắc gấp đôi so với theo phương $\mu$, nghĩa là dữ liệu xác định tham số thang đo chặt hơn tham số trung bình. :numref:`fig_mdl-prob-mle-fisher` vẽ lòng chảo này cho $30$ mẫu rút.

<!--en:e968da41-->
![Hàm âm log hợp lý theo cặp tham số $(\mu,\sigma)$ của phân phối Gauss với $n=30$ mẫu rút từ $\mathcal{N}(1, 1.5^2)$, trong đó dấu chấm đánh dấu MLE. Hình elip nét đứt biểu diễn $I(\hat\mu,\hat\sigma)^{-1}/n$: bám rất sát đường đồng mức trong cùng (nơi NLL cao hơn giá trị cực tiểu một phần hai đơn vị) và trải rộng theo trục $\mu$ hơn theo trục $\sigma$.](../img/mdl-prob-mle-fisher.svg)

<!--en:0d3907fc-->
Ở cả bài toán đồng xu lẫn phân phối Gauss, MLE đều là trung bình mẫu nên ta vốn có thể tính độ phân tán của nó mà không cần thông tin Fisher. Một mô hình có MLE không phải trung bình mẫu sẽ cho thấy giá trị thực sự mà lý thuyết này đem lại. *Mô hình vị trí Cauchy* có hàm mật độ

<!--en:941293b1-->
là hình chuông đối xứng đặt tâm tại $\theta$ với hai đuôi nặng tới mức kỳ vọng không tồn tại như :numref:`sec_mdl-random_variables` đã chỉ ra. Đặt $u = x-\theta$, hàm điểm là $s = 2u/(1+u^2)$ và đạo hàm của nó là $\partial_\theta s = -2(1-u^2)/(1+u^2)^2$. Ta có thể tìm ngay thông tin Fisher nhờ phép đổi biến lượng giác $u=\tan\varphi$. Vì $d\varphi = du/(1+u^2)$ nên góc $\varphi$ của biến Cauchy chuẩn có phân phối đều trên $(-\pi/2,\pi/2)$, và

<!--en:740bd074-->
Như vậy mỗi quan sát Cauchy mang nửa đơn vị thông tin về tâm của nó – ngang bằng một quan sát Gauss có $\sigma^2=2$. Độ lớn của hàm điểm cũng không bao giờ vượt quá $1$ và tiến dần về 0 đối với các điểm ở xa, giải thích vì sao những điểm ngoại lai cực đoan hầu như không làm suy chuyển MLE.

<!--en:a4df8732-->
Ngay cả khi không có mẹo giải tích dạng đóng nào, vi phân tự động vẫn tính trực tiếp được cả hai dạng của $I$. Ô mã bên dưới rút $10{,}000$ quan sát Cauchy tại $\theta^\star=0$ và in ra hàm điểm trung bình, phương sai của hàm điểm cùng âm độ cong trung bình. Dùng biểu diễn góc đều, sai số chuẩn Monte Carlo của ba ước lượng này lần lượt xấp xỉ $0.007$, $0.004$ và $0.008$.

<!--en:7aad83b8-->
Cơ chế autograd của MXNet không lấy đạo hàm lần thứ hai trên hàm điểm này được, nên ô mã tính độ cong bằng sai phân trung tâm của hai hàm điểm đã vi phân tự động tại $\theta\pm10^{-3}$.

<!--en:e8ddb529-->
`torch.func.grad` lấy đạo hàm log mật độ của một quan sát và `vmap` ánh xạ nó lên toàn bộ $10{,}000$ quan sát; áp dụng `grad` hai lần cho ra độ cong.

<!--en:da2443cf-->
Mỗi quan sát nhận một bản sao $\theta$ riêng, nên gradient của tổng log mật độ theo vector đó chính là vector hàm điểm từng mẫu; băng ghi đạo hàm thứ hai lấy đạo hàm các hàm điểm thêm một lần nữa.

<!--en:732cb94b-->
`jax.grad` lấy đạo hàm log mật độ của một quan sát và `vmap` ánh xạ nó lên toàn bộ $10{,}000$ quan sát; áp dụng `grad` hai lần cho ra độ cong.

<!--en:c431135e-->
Ba ước lượng mẫu đều rơi trong phạm vi hai đến ba lần sai số chuẩn quanh các giá trị lý thuyết $0$, $0.5$ và $0.5$.

<!--en:e527287c-->
### Thanh sai số của đồng xu

<!--en:05279c70-->
Thông tin Fisher cung cấp đúng thanh sai số cho con số $9/13$ mà ta đặt ra ở đầu mục. Trong tiểu mục kế tiếp, ta sẽ chứng minh rằng khi $n$ lớn, MLE có phương sai xấp xỉ $1/\big(nI(\theta)\big)$. Tạm công nhận kết quả đó, ta có thể áp dụng ngay lập tức. Với đồng xu, $1/(nI)=\theta(1-\theta)/n$ theo :eqref:`eq_mdl-coin-fisher`, và thay $\hat\theta$ cho $\theta$ chưa biết sẽ cho sai số chuẩn ước lượng

<!--en:549ebac3-->
Như vậy $\hat\theta = 0.69 \pm 0.13$. Khoảng tin cậy $95\%$ xấp xỉ $\hat\theta\pm1.96\,\widehat{\textrm{se}}=[0.44,\,0.94]$ chứa rộng rãi giá trị $1/2$, nên mười ba lần tung chưa thể phân biệt đồng xu này với một đồng xu cân bằng. Muốn khoanh vùng $\theta$ trong phạm vi $\pm0.05$ ở mức tin cậy $95\%$ sẽ cần khoảng $1.96^2\,\hat\theta(1-\hat\theta)/0.05^2 = 1.96^2\cdot 0.213/0.05^2\approx 330$ lần tung.

<!--en:d1204c35-->
Quan trọng hơn cả, đúng con số ấy bước thẳng ra từ bản thân hàm mất mát. Đạo hàm cấp hai của NLL đồng xu tính tại $\hat\theta$ bằng

<!--en:b1166d15-->
và $1/\sqrt{61.0} = 0.128$. Với đồng xu, sự trùng khớp này là tuyệt đối: vì $n_H=n\hat\theta$ và $n_T=n(1-\hat\theta)$ nên độ cong quan sát được bằng $n/\big(\hat\theta(1-\hat\theta)\big) = nI(\hat\theta)$. Với bất kỳ mô hình nào thỏa mãn các điều kiện chính quy, quan hệ tương tự cũng đúng xấp xỉ khi $n$ lớn. Sau khi khớp mô hình, ta có thể tính độ cong của NLL tại điểm cực tiểu (ma trận Hesse của nó) rồi lấy nghịch đảo căn bậc hai làm thanh sai số. Với vector nhiều tham số, thanh sai số của từng tham số là căn bậc hai các phần tử trên đường chéo của ma trận Hesse nghịch đảo. Mạng nơ-ron sâu vi phạm các điều kiện chính quy này, và :numref:`subsec_mdl-mle-limits` giải thích phần nào của công thức trên còn giữ lại được ở đó. Độ cong cũng giải thích đồ thị hàm hợp lý ở đầu mục: gấp mười lần dữ liệu sẽ nhân độ cong lên mười lần và thu hẹp bề rộng đỉnh đi $\sqrt{10}\approx 3.2$ lần.

<!--en:2e0c278a-->
### Tính vững và tính chuẩn tiệm cận

<!--en:4c58fd2b-->
Vì sao phương sai của MLE lại xấp xỉ $1/(nI)$? Để trả lời câu hỏi đó, trước hết ta cần bảo chứng rằng MLE thực sự tiến về đúng giá trị đích, sau đó mới mô tả biên độ dao động của nó quanh đích đến ấy. Ba công cụ từ các mục trước đảm đương phần việc này. Từ :numref:`sec_mdl-statistics`, ta dùng khái niệm tính vững ($\hat{\boldsymbol{\theta}}\xrightarrow{P}\boldsymbol{\theta}^\star$) và luật yếu số lớn. Từ :numref:`sec_mdl-distributions`, ta dùng định lý giới hạn trung tâm phát biểu rằng tổng của $n$ số hạng độc lập cùng phân phối có kỳ vọng bằng không và phương sai $v$ khi chia cho $\sqrt n$ sẽ hội tụ theo phân phối ($\xrightarrow{d}$) về $\mathcal N(0,v)$.

<!--en:98d30528-->
Đồng nhất thức entropy chéo của :numref:`subsec_mdl-nll-crossentropy` giải thích vì sao MLE tiến về tham số thực. Giả sử dữ liệu được rút ra từ mô hình có tham số thực $\boldsymbol{\theta}^\star$. Vì NLL trung bình là trung bình cộng của các số hạng độc lập cùng phân phối, luật số lớn suy ra nó hội tụ về NLL quần thể:

<!--en:cdb956b6-->
với entropy vi phân $h$ thay cho $H$ đối với các hàm mật độ liên tục (:numref:`subsec_mdl-mle-densities`). Theo bất đẳng thức Gibbs (:numref:`subsec_mdl-max-entropy-derivation`), hàm mục tiêu này đạt cực tiểu tại nơi phân kỳ KL bằng không, tức tại $\boldsymbol{\theta}=\boldsymbol{\theta}^\star$. Điểm cực tiểu đó là duy nhất nếu mô hình **nhận dạng được** (identifiable), nghĩa là hai vector tham số khác nhau luôn xác định hai phân phối khác nhau. Mạng nơ-ron không có tính nhận dạng được: hoán vị các nút ẩn của một tầng kèm các trọng số đi vào và đi ra sẽ làm thay đổi vector tham số mà không làm thay đổi hàm số được tính. Với những mô hình như vậy, tính vững là khẳng định về phân phối khớp được hoặc về lớp tương đương các bộ tham số sinh ra phân phối đó, chứ không phải về một vector tham số đơn lẻ.

<!--en:e038f6fc-->
Ta phát biểu bảo chứng về tính vững không kèm chứng minh :cite:`Wasserman.2013`. MLE là ước lượng vững khi bốn điều kiện sau cùng thỏa mãn: dữ liệu độc lập cùng phân phối từ $p_{\boldsymbol{\theta}^\star}$; mô hình nhận dạng được; điểm tối ưu quần thể tách biệt rõ sao cho không có $\boldsymbol{\theta}$ nào ở xa $\boldsymbol{\theta}^\star$ lại tiến sát tùy ý giá trị tối ưu (trên tập tham số compact với hàm mục tiêu liên tục thì tính duy nhất là đủ); và NLL trung bình hội tụ đều theo $\boldsymbol{\theta}$ về NLL quần thể. Hội tụ đều là yêu cầu tinh tế dễ bị bỏ qua: luật số lớn chỉ đảm bảo hội tụ tại từng $\boldsymbol{\theta}$ cố định, mà hội tụ từng điểm đứng một mình không đủ ép dãy điểm cực tiểu phải hội tụ. Dĩ nhiên với đồng xu thì chẳng cần tới định lý nào: $\hat\theta = n_H/n\to\theta^\star$ trực tiếp từ luật số lớn.

<!--en:1c4a0656-->
Tính vững cho biết $\hat{\boldsymbol{\theta}}$ hội tụ về đâu. Để có thanh sai số, ta cần độ lớn và hình dạng các dao động của nó quanh $\boldsymbol{\theta}^\star$. Với tham số vô hướng $\theta$, phép dẫn xuất chỉ gói gọn trong ba bước ngắn với một ý tưởng khéo léo duy nhất: khai triển Taylor điều kiện tối ưu bậc nhất thay vì khai triển bản thân hàm NLL. Ký hiệu $S_n(\theta)=\sum_i s(x_i;\theta)$ là tổng hàm điểm.

<!--en:e173c53d-->
**I.** Theo định nghĩa, MLE thỏa mãn $S_n(\hat\theta)=0$. Khai triển $S_n(\hat\theta)$ đến bậc nhất quanh $\theta^\star$ cho ta

<!--en:02743cae-->
**II.** Giải tìm sai số ước lượng rồi nhân hai vế với $\sqrt n$ giúp viết sai số dưới dạng thương của hai trung bình mẫu:

<!--en:74f6a75c-->
**III.** Tử số là tổng của $n$ hàm điểm độc lập cùng phân phối có kỳ vọng bằng không và phương sai $I(\theta^\star)$ được chia cho $\sqrt n$; theo định lý giới hạn trung tâm, tử số hội tụ theo phân phối về $\mathcal N\big(0, I(\theta^\star)\big)$. Mẫu số là trung bình của $n$ số hạng độc lập cùng phân phối $-\partial_\theta s(x_i;\theta^\star)$ có kỳ vọng bằng $I(\theta^\star)$ theo đồng nhất thức thông tin; theo luật số lớn, mẫu số hội tụ về hằng số $I(\theta^\star)$. Chia một biến Gauss có phương sai $I$ cho hằng số $I$ tạo ra một biến Gauss có phương sai $I/I^2=1/I$.

<!--en:194d1a4d-->
Hãy để ý sự gặp gỡ ăn khớp giữa hai dạng của thông tin Fisher tại đây: tử số dùng phương sai của hàm điểm, còn mẫu số dùng độ cong kỳ vọng. Đồng nhất thức thông tin buộc cả hai cùng bằng một con số $I$, nhờ vậy công thức cuối cùng mới giản dị đến thế. Trường hợp tham số vector tuân theo đúng phép đại số tương tự trên ma trận, cho ma trận hiệp phương sai $I^{-1}II^{-1}=I^{-1}$. Một phép chứng minh chặt chẽ còn cần chặn thêm phần dư Taylor – đó chính là vai trò của cận độ cong khả tích trong mệnh đề dưới đây.

<!--en:89a847ed-->
**Mệnh đề (tính chuẩn tiệm cận).** *Dưới các điều kiện chính quy, các điều kiện đảm bảo tính vững ở trên cùng một cận $\lVert\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta})\rVert\le M(x)$ thỏa $\mathbb{E}_{\boldsymbol{\theta}^\star}[M(x)]<\infty$ với mọi $\boldsymbol{\theta}$ đủ gần $\boldsymbol{\theta}^\star$,*

<!--en:29e86e25-->
:cite:`Wasserman.2013`. Ta sẽ không chứng minh sâu hơn ba bước dẫn xuất ở trên, nhưng đây là kết quả trung tâm của toàn mục: thanh sai số, tính hiệu quả của MLE cũng như những giới hạn của lý thuyết đều đặt nền tảng trên mệnh đề này. Nói ngắn gọn, sai số ước lượng của MLE xấp xỉ phân phối Gauss, co nhỏ theo tốc độ $1/\sqrt n$ và có ma trận hiệp phương sai bằng nghịch đảo thông tin Fisher. Khi $n$ hữu hạn, ta dùng xấp xỉ $\textrm{Cov}(\hat{\boldsymbol{\theta}})\approx I(\boldsymbol{\theta}^\star)^{-1}/n$ – chính là công thức thanh sai số đã áp dụng cho đồng xu. Đặc biệt, muốn giảm một nửa thanh sai số thì cần lượng dữ liệu gấp bốn lần. Khi mô hình bị đặt sai dạng, dạng phương sai và dạng độ cong của $I$ không còn trùng nhau nữa và ma trận hiệp phương sai chuyển thành công thức "kẹp giữa" (sandwich) của :numref:`subsec_mdl-mle-limits`.

<!--en:dea29a37-->
Để kiểm tra tính chuẩn tiệm cận trong một bài toán không tầm thường, ta cần mô hình có MLE không phải trung bình mẫu và mô hình vị trí Cauchy đáp ứng hoàn hảo yêu cầu đó. Phương trình hợp lý $\sum_i 2u_i/(1+u_i^2)=0$ không có nghiệm dạng đóng nên ta giải số bằng **phương pháp điểm Fisher** (Fisher scoring) – tức phương pháp Newton nhưng thay độ cong quan sát bằng độ cong kỳ vọng $nI=n/2$:

<!--en:114265e4-->
Việc thay độ cong quan sát bằng $nI$ không chỉ để tiện tính toán: độ cong kỳ vọng luôn dương, trong khi độ cong quan sát của NLL Cauchy có thể đổi sang dấu âm khi ở xa điểm cực tiểu khiến bước Newton thuần túy đi ngược lên đồi. Ta khởi tạo mỗi lần chạy tại trung vị mẫu vốn đã nằm gần nghiệm, rồi khớp $4{,}000$ tập dữ liệu cỡ $n=100$ quan sát tại $\theta^\star=0$ với mười bước điểm Fisher cho mỗi tập. Nếu xấp xỉ tiệm cận đã chuẩn xác ngay ở $n=100$, biểu đồ tần suất của $\sqrt n\,\hat\theta$ phải bám sát $\mathcal N(0, 1/I)=\mathcal N(0,2)$.

<!--en:d9e232f8-->
Biểu đồ tần suất bám sát đường cong lý thuyết cả về tâm, bề rộng lẫn chiều cao. Qua các lần chạy, độ lệch chuẩn của $\sqrt n\,\hat\theta$ nằm trong khoảng từ $1.40$ đến $1.47$, rất gần giới hạn tiệm cận $\sqrt2\approx 1.41$; tại $n=100$, phương sai vẫn còn cao hơn giá trị giới hạn vài phần trăm.

<!--en:b312e6ed-->
### Cận Cramér–Rao

<!--en:97cd0695-->
Mức phương sai $1/(nI)$ đã tốt hay chưa, liệu một ước lượng khéo léo hơn có thể vượt qua nó không? Hóa ra thông tin Fisher cũng ấn định một mức sàn cứng mà không một ước lượng đúng trung bình nào có thể xuyên thủng. Nhắc lại từ :numref:`sec_mdl-statistics` rằng ước lượng $\tilde\theta$ được gọi là *không chệch* nếu $\mathbb{E}_\theta[\tilde\theta]=\theta$ với mọi $\theta$.

<!--en:c89ef2c6-->
**Mệnh đề (cận Cramér–Rao).** *Dưới các điều kiện chính quy, mọi ước lượng không chệch $\tilde\theta$ của tham số vô hướng từ $n$ quan sát độc lập cùng phân phối đều thỏa mãn*

<!--en:ba5ad86f-->
:cite:`Cramer.1946,Radhakrishna-Rao.1945`. Nói cách khác, không ước lượng không chệch nào có thể đạt độ chính xác vượt quá giới hạn mà độ cong của hàm hợp lý cho phép. Phép chứng minh chỉ gói gọn trong ba dòng với ý tưởng duy nhất là xét hiệp phương sai giữa ước lượng và hàm điểm.

<!--en:80c84bc8-->
**Chứng minh.** Gọi $S_n=\partial_\theta\log P(X\mid\theta)$ là hàm điểm của toàn bộ tập dữ liệu – tổng của $n$ hàm điểm từng mẫu độc lập nên có kỳ vọng bằng không và phương sai $nI(\theta)$. Tính không chệch phát biểu rằng $\int\tilde\theta(X)\,P(X\mid\theta)\,dX=\theta$. Lấy đạo hàm hai vế dưới dấu tích phân và thay $\partial_\theta P = P\,S_n$ cho ta

<!--en:ae413624-->
trong đó đẳng thức cuối dùng $\mathbb{E}[S_n]=0$. Áp dụng bất đẳng thức Cauchy–Schwarz cho hiệp phương sai thu được $1\le\textrm{Var}(\tilde\theta)\textrm{Var}(S_n)=\textrm{Var}(\tilde\theta)\,nI(\theta)$. $\blacksquare$

<!--en:ea09bd10-->
Tính không chệch góp mặt qua con số "$1$" ở vế trái, còn miền giá trị cố định được dùng khi lấy đạo hàm dưới dấu tích phân; bài tập :exref:`ex_mdl-maximum-likelihood-moving-support` chỉ ra một ước lượng không chệch đánh bại cận này khi miền giá trị dịch chuyển theo $\theta$. Với tham số vector, cận tổng quát hóa thành $\textrm{Cov}(\tilde{\boldsymbol{\theta}}) \succeq I(\boldsymbol{\theta})^{-1}/n$ theo thứ tự bán xác định dương.

<!--en:f529d604-->
Phương sai giới hạn của MLE trong :eqref:`eq_mdl-asymptotic-normality` khớp khít với mức sàn này, làm cho MLE đạt tính *hiệu quả tiệm cận* (asymptotically efficient): ở giới hạn mẫu lớn, không ước lượng không chệch nào có phương sai nhỏ hơn. Với đồng xu, mức sàn đạt được ngay ở mọi cỡ mẫu hữu hạn $n$ chứ không chỉ ở giới hạn, bởi $n_H/n$ là trung bình mẫu không chệch có phương sai $\theta(1-\theta)/n = 1/(nI)$. Tuy nhiên trong trường hợp tổng quát, MLE chỉ chạm sàn khi $n\to\infty$. Ở $n$ hữu hạn, MLE có thể bị chệch và khi đó cận Cramér–Rao không áp dụng trực tiếp cho nó, như ta sẽ thấy ngay dưới đây với phương sai phân phối Gauss.

<!--en:aaf76e30-->
Tính hiệu quả tiệm cận tạo ra khác biệt lớn tới đâu trong thực tế? Trên mô hình vị trí Cauchy, trung vị mẫu là đối thủ cạnh tranh tự nhiên còn trung bình mẫu là lựa chọn ngây thơ; nhờ tính đối xứng nên cả MLE lẫn trung vị đều không chệch. Sàn Cramér–Rao cho $n$ nhân phương sai bằng $1/I=2$, trong khi lý thuyết tiệm cận của trung vị dự đoán $\pi^2/4\approx 2.47$. Trước khi đọc kết quả bên dưới, bạn hãy thử đoán xem trung bình mẫu sẽ ra sao. Ô mã tái sử dụng $4{,}000$ tập dữ liệu ở trên.

<!--en:ae7d8aa4-->
MLE rơi vào khoảng từ $1.9$ đến $2.2$, sát ngay mức sàn bằng $2$, trong khi trung vị nằm quanh $2.5$; MLE đạt cùng thanh sai số với số lượng quan sát ít hơn khoảng $20\%$. Trong khi đó, trung bình mẫu bộc lộ phương sai khổng lồ nhảy loạn xạ qua từng lần chạy: trung bình cộng của $n$ biến Cauchy độc lập vẫn là một biến Cauchy, nên việc lấy trung bình hoàn toàn vô tác dụng.

<!--en:865e4dff-->
### Giới hạn của lý thuyết

<!--en:5fa48a4b-->
Những bảo chứng trên chỉ đúng dưới các điều kiện chính quy đã nêu và ở giới hạn $n\to\infty$. Bốn trường hợp đầu tiên dưới đây lần lượt vi phạm từng điều kiện và được khảo sát chi tiết trong phần bài tập. Trường hợp thứ năm – mô hình đặt sai dạng – chính là bối cảnh thực tế mà mọi kỹ sư học sâu đều làm việc hàng ngày, nên ta phân tích trực tiếp tại đây.

<!--en:bf3ab6c1-->
- *Độ chệch mẫu hữu hạn.* MLE cho phương sai của phân phối Gauss chia tổng bình phương phần dư cho $n$, ước lượng thấp hơn $\sigma^2$ trung bình theo tỷ lệ $(n-1)/n$ (:numref:`sec_mdl-statistics`). MLE tối ưu ở giới hạn tiệm cận chứ không đảm bảo không chệch ở mọi $n$.

<!--en:484090d7-->
- *Biên của miền tham số.* Khi tham số thực nằm sát biên, chẳng hạn đồng xu có xác suất mặt ngửa $0.95$, xấp xỉ Gauss cần lượng dữ liệu lớn hơn rất nhiều mới chính xác: yếu tố quyết định là số lần xuất hiện kỳ vọng của kết quả hiếm chứ không phải riêng $n$. Ngay trên biên, MLE thậm chí có thể không tồn tại (bài tập :exref:`ex_mdl-maximum-likelihood-small-samples-boundary`).

<!--en:5f8cb019-->
- *Miền giá trị dịch chuyển theo tham số.* Với phân phối đều trên $[0,\theta]$, MLE là $\max_i x_i$. Sai số của nó co nhỏ theo tốc độ $1/n$ thay vì $1/\sqrt n$, và một phép co giãn không chệch vượt qua cả sàn Cramér–Rao (bài tập :exref:`ex_mdl-maximum-likelihood-moving-support`).

<!--en:40f2c419-->
- *Ma trận thông tin suy biến.* Tính đối xứng co giãn của mạng ReLU tạo ra vector không cho ma trận Fisher $I$, khiến $I^{-1}$ không tồn tại (bài tập :exref:`ex_mdl-maximum-likelihood-relu-symmetries`).

<!--en:f8a74e93-->
*Đặt sai mô hình.* Khi không có thành viên $p_{\boldsymbol{\theta}}$ nào trong họ mô hình trùng với phân phối sinh dữ liệu thực, MLE hội tụ về bộ tham số cực tiểu hóa phân kỳ KL tới phân phối thực :cite:`White.1982`. Kỳ vọng của hàm điểm vẫn triệt tiêu tại điểm giới hạn đó, nhưng phương sai của hàm điểm $B$ và độ cong kỳ vọng của NLL $A$ không còn bằng nhau nữa. Bước III trong phép dẫn xuất khi đó cho phương sai $B/A^2$ thay vì $1/I$, hay dưới dạng ma trận là hiệp phương sai *kẹp giữa* $\mathbf A^{-1}\mathbf B\mathbf A^{-1}$ (bài tập :exref:`ex_mdl-maximum-likelihood-sandwich`). Chẳng hạn xét việc khớp mô hình Poisson tham số $\lambda$ vào dữ liệu đếm quá phân tán có trung bình $m$ và phương sai $m+m^2/\alpha$. Vì MLE của Poisson là trung bình mẫu nên nó vẫn khôi phục đúng $m$ với phương sai thực $(m+m^2/\alpha)/n$. Thế nhưng thông tin Fisher $I=1/\lambda$ của mô hình Poisson lại dự đoán phương sai $m/n$, thấp hơn thực tế theo thừa số $1+m/\alpha$ (tức sai lệch gấp $3$ lần khi $m=4$ và $\alpha=2$).

<!--en:c9fa697c-->
Mạng nơ-ron sâu vừa bị đặt sai mô hình vừa không nhận dạng được, do đó ta không thể gắn các thanh sai số cổ điển lên từng trọng số riêng lẻ. Điều mà lý thuyết vẫn nâng đỡ là các phát biểu về phân phối dự đoán đã khớp – đối tượng bất biến dưới mọi phép đối xứng tham số. Bản thân ma trận Fisher sẽ tái xuất hiện hai lần nữa ở các chương sau của cuốn sách: dưới vai trò độ cong cục bộ (ma trận Hesse) của phân kỳ KL giữa hai phân phối lân cận trong một họ có tham số (:numref:`sec_mdl-divergences-distances`), và dưới vai trò ma trận tiền điều kiện trong tối ưu hóa gradient tự nhiên (:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:faa31af0-->
## Ước lượng MAP và điều chuẩn

<!--en:5097e874-->
Mười ba lần tung cho ta một ước lượng hợp lý; nhưng chỉ ba lần tung có thể làm phương pháp hợp lý cực đại sụp đổ hoàn toàn. Giả sử cả ba lần tung đều ra mặt ngửa HHH. Khi đó MLE bằng $\hat\theta=3/3=1$, gán xác suất bằng không tuyệt đối cho mặt sấp, khiến ngay lần đầu tiên xuất hiện mặt sấp về sau phải gánh NLL bằng vô cùng. Mọi bộ phân loại dựa trên phép đếm khi gặp một tổ hợp đặc trưng – lớp chưa từng xuất hiện trong tập huấn luyện đều rơi vào đúng bệnh lý ấy. Không một ai từng cầm đồng xu trên tay lại tin rằng ba lần ngửa liên tiếp chứng minh mặt sấp là bất khả thi. Ta cần một cách tiếp cận có nguyên lý chặt chẽ để diễn đạt ngay từ trước khi nhìn dữ liệu rằng hiếm có đồng xu nào hoàn toàn chỉ có một mặt.

<!--en:6115d930-->
Một phân phối xác suất đặt trên bộ tham số nắm bắt tri thức có trước như vậy. Hợp lý cực đại không có chỗ cho nó vì chỉ gán xác suất cho các tập dữ liệu. Đưa vào **phân phối tiên nghiệm** (prior) $p(\boldsymbol{\theta})$, quy tắc Bayes kết hợp tiên nghiệm với hàm hợp lý để tạo ra phân phối trên các tham số sau khi biết dữ liệu quan sát:

<!--en:3699ef1e-->
Vế trái là **phân phối hậu nghiệm** (posterior), biểu diễn niềm tin đã cập nhật của ta sau khi nhìn dữ liệu. Mẫu số là **bằng chứng**, tức xác suất biên của dữ liệu lấy trung bình qua mọi giá trị tham số; điểm cốt yếu là đại lượng này không phụ thuộc vào $\boldsymbol{\theta}$. Ước lượng **hậu nghiệm cực đại** (maximum a posteriori, MAP) là yếu vị (đỉnh) của phân phối hậu nghiệm. Vì bằng chứng là hằng số theo $\boldsymbol{\theta}$, cực đại hóa phân phối hậu nghiệm rồi lấy âm logarit cho ta

<!--en:9ad20b90-->
Như vậy ước lượng MAP cực tiểu hóa hàm NLL quen thuộc cộng thêm một lượng phạt là âm log-tiên nghiệm. Một phân phối tiên nghiệm gán xác suất thấp cho những giá trị tham số cực đoan sẽ phạt nặng chúng, đóng đúng vai trò của một bộ điều chuẩn. Với chuỗi HHH, một tiên nghiệm tương đương với việc cộng thêm một mặt ngửa ảo và một mặt sấp ảo (tiên nghiệm $\mathrm{Beta}(2,2)$ bên dưới) cho $\hat\theta_{\textrm{MAP}}=(3+1)/(3+2)=4/5$. Một lần ra mặt sấp tiếp theo khi đó chỉ tốn $-\log(1/5)=1.6$ nat – một mức bất ngờ hữu hạn thay vì vô cùng.

<!--en:2f0247a8-->
### Tiên nghiệm Gauss và suy giảm trọng số

<!--en:6cc7c691-->
Suy giảm trọng số – kỹ thuật điều chuẩn tiêu chuẩn trong học sâu – chính là lượng phạt MAP của phân phối tiên nghiệm Gauss. Mối tương ứng này đúng với suy giảm trọng số ở dạng phạt $L_2$; biến thể tách rời dùng trong AdamW (:numref:`sec_adamw`) không còn hoàn toàn trùng với một lượng phạt MAP nữa. :numref:`sec_weight_decay` đã dẫn xuất mối liên hệ này cho hồi quy tuyến tính; ở đây ta phát biểu lại theo ký hiệu của mục này cho mọi mô hình có nhiễu mục tiêu tuân theo phân phối Gauss. Giả sử theo tiên nghiệm, từng tham số đều nhỏ và độc lập với nhau, $\theta_j \sim \mathcal{N}(0,\tau^2)$, trong đó $\tau$ phản ánh độ lớn điển hình ta kỳ vọng. Mật độ tiên nghiệm tỷ lệ với $\exp\!\big(-\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)\big)$ nên âm logarit của nó bằng $\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)$ sai khác một hằng số. Kết hợp với NLL Gauss :eqref:`eq_mdl-gaussian-nll`, hàm mục tiêu MAP :eqref:`eq_mdl-map` trở thành

<!--en:b9013ff1-->
Nhân toàn bộ biểu thức với hằng số dương $\sigma^2/n$ giữ nguyên điểm cực tiểu và khôi phục đúng hàm mục tiêu suy giảm trọng số của :numref:`sec_weight_decay`:

<!--en:7828932e-->
Để hệ số điều chỉnh $b$ không bị phạt như thông lệ của cuốn sách này tương ứng với việc đặt tiên nghiệm phẳng lên $b$. Để ý rằng trọng số phạt $\lambda$ trong hàm mất mát trung bình giảm theo tỷ lệ $1/n$: tiên nghiệm phát huy tác dụng mạnh nhất khi dữ liệu khan hiếm và mờ dần đi khi cỡ mẫu lớn lên. :numref:`subsec_mdl-weight-decay-duality` diễn giải tương đương cùng lượng phạt đó như một ràng buộc lên chuẩn của vector trọng số.

<!--en:08ed1622-->
Thay tiên nghiệm Gauss bằng tiên nghiệm *Laplace* $p(\boldsymbol{\theta})\propto e^{-\lVert\boldsymbol{\theta}\rVert_1/s}$ có thang đo $s$ sẽ sinh ra lượng phạt $L_1$ là $\lVert\boldsymbol{\theta}\rVert_1/s$, với điểm gấp khúc nhọn ngay tại số không khuyến khích tạo ra các giá trị bằng không chính xác và do đó thu được vector tham số thưa. :numref:`fig_mdl-prob-map-prior` minh họa cuộc kéo co này trong không gian một chiều: NLL kéo về phía MLE, âm log-tiên nghiệm kéo về phía trung bình tiên nghiệm và ước lượng MAP dừng lại ở khoảng giữa.

<!--en:0a294a35-->
![Hậu nghiệm cực đại cân bằng giữa dữ liệu và tiên nghiệm. Hàm âm log hợp lý (màu xanh dương) đạt cực tiểu tại MLE; cộng thêm âm log của tiên nghiệm Gauss đặt tâm tại trung bình tiên nghiệm (màu cam, nét đứt) tạo ra hàm mục tiêu MAP (màu xanh lá), kéo điểm cực tiểu từ MLE dịch về phía trung bình tiên nghiệm. Tiên nghiệm càng hẹp ($\tau$ nhỏ) kéo càng mạnh, ngược lại khi $\tau\to\infty$ thì tiên nghiệm trải phẳng ra và MAP suy biến về MLE.](../img/mdl-prob-map-prior.svg)

<!--en:11276f71-->
Cùng sơ đồ trên cho thấy ngay hai trường hợp giới hạn. Khi tiên nghiệm trải phẳng ra ($\tau\to\infty$ hoặc $s\to\infty$), lượng phạt biến mất; còn khi cỡ mẫu $n$ tăng lên, lòng chảo NLL sâu thêm tỷ lệ thuận với $n$ trong khi tiên nghiệm giữ nguyên cố định. Ở cả hai giới hạn, MAP đều hội tụ trở về MLE.

<!--en:4deca5c6-->
### Tiên nghiệm Beta và số đếm giả

<!--en:9dfaa1a8-->
Với đồng xu, tham số $\theta$ nằm trên đoạn $[0,1]$, khiến họ phân phối Beta trở thành lựa chọn tiên nghiệm tự nhiên nhất. Tiên nghiệm $\mathrm{Beta}(a,b)$ với $a,b>0$ có hàm mật độ tỷ lệ với $\theta^{a-1}(1-\theta)^{b-1}$. Nhân với hàm hợp lý của đồng xu :eqref:`eq_mdl-coin-like` đơn giản là cộng thêm số đếm quan sát được vào các số mũ, nên phân phối hậu nghiệm vẫn nằm trong họ Beta – đúng phép cập nhật liên hợp của :numref:`sec_mdl-exponential-family`:

<!--en:c4ec064a-->
Phân phối hậu nghiệm này có đúng dạng hàm của hàm hợp lý đồng xu với $n_H+a-1$ lần ngửa và $n_T+b-1$ lần sấp. Bất cứ khi nào cả hai số mũ đều dương, việc cực đại hóa nó giống hệt bài toán tìm MLE của đồng xu theo quy tắc "số mũ mặt ngửa chia tổng hai số mũ":

<!--en:652cccfe-->
Như vậy đối với yếu vị hậu nghiệm, tiên nghiệm đóng vai trò như $a-1$ lần ngửa ảo và $b-1$ lần sấp ảo được nối thêm vào mẫu trước khi tính tần suất thực nghiệm. Kết quả này khớp với quy ước trong :numref:`sec_mdl-exponential-family`: $a$ và $b$ là các *số đếm giả* (pseudo-counts) của trung bình hậu nghiệm, trong khi $a-1$ và $b-1$ là số đếm giả của yếu vị hậu nghiệm. Tiên nghiệm $\mathrm{Beta}(2,2)$ cộng thêm một lần tung ảo cho mỗi mặt vào yếu vị, dịch ước lượng $9/13\approx 0.692$ sang $(9+1)/(13+2) = 2/3$ và chuỗi HHH sang $4/5$. Một tiên nghiệm mạnh $\mathrm{Beta}(30,30)$ neo chặt ước lượng MAP quanh $1/2$ cho tới khi số lần tung thực tế áp đảo được $58$ lần tung ảo của nó.

<!--en:371e2b3f-->
Hai đại lượng tóm tắt này gặp nhau ở một công thức kinh điển. Dưới tiên nghiệm phẳng $\mathrm{Beta}(1,1)$, trung bình hậu nghiệm chính là quy tắc nối tiếp Laplace $(n_H+1)/(n+2)$ :cite:`Laplace.1814`, được biết đến rộng rãi trong các bộ phân loại dựa trên phép đếm dưới tên gọi làm trơn cộng một. Cùng tỷ số đó lại là ước lượng MAP dưới tiên nghiệm $\mathrm{Beta}(2,2)$, trong khi MAP dưới tiên nghiệm phẳng $\mathrm{Beta}(1,1)$ chỉ trả về nguyên vẹn MLE thô. Do đó làm trơn cộng một thực chất là trung bình hậu nghiệm dưới tiên nghiệm phẳng chứ không phải ước lượng MAP với tiên nghiệm phẳng.

<!--en:02094966-->
### Yếu vị hậu nghiệm và phân phối hậu nghiệm

<!--en:78e21cf6-->
Yếu vị hậu nghiệm có một điểm yếu tinh tế: nó phụ thuộc vào cách ta tham số hóa mô hình. Qua một phép đổi biến phi tuyến, hàm mật độ xác suất bị nhân thêm thừa số Jacobi làm dịch chuyển vị trí đỉnh mặc dù xác suất của mọi miền con không hề thay đổi. Tiên nghiệm $\mathrm{Beta}(1,1)$ phẳng theo $\theta$, thế nhưng vẫn cùng niềm tin ấy khi biểu diễn qua biến log-odds $\eta=\log\frac{\theta}{1-\theta}$ lại không còn phẳng nữa, và lấy ước lượng MAP theo $\eta$ sẽ cho $10/15$ thay vì $9/13$ (bài tập :exref:`ex_mdl-maximum-likelihood-map-log-odds`). Hàm hợp lý không chịu thừa số Jacobi vì giá trị của nó là xác suất của dữ liệu gắn trực tiếp vào từng điểm trong không gian tham số. Hệ quả là MLE có tính **đồng biến** (equivariant): nếu $\hat\theta$ là MLE của $\theta$ thì $g(\hat\theta)$ là MLE của $g(\theta)$ đối với mọi phép biến đổi song ánh $g$ :cite:`Wasserman.2013`. Chẳng hạn, MLE cho log-odds của đồng xu đơn giản là $\log\frac{9/13}{4/13}=\log\frac94$. Đó là lý do hợp lý cực đại được định nghĩa độc lập không cần tiên nghiệm, thay vì định nghĩa như "MAP với tiên nghiệm phẳng" vốn sẽ đổi kết quả mỗi khi ta viết lại tham số. Bản thân tính đồng biến cũng có sự đánh đổi riêng: như chính bài tập đó chỉ ra, không một ước lượng nào có thể vừa đồng biến vừa không chệch dưới mọi phép tái tham số hóa.

<!--en:271a8c86-->
Một hạn chế còn sâu xa hơn là giống như MLE, MAP vẫn nén toàn bộ hiểu biết của ta vào một vector tham số duy nhất. Phân phối hậu nghiệm đầy đủ $p(\boldsymbol{\theta}\mid X)$ nắm bắt trọn vẹn mức độ bất định còn lại của các tham số sau khi đã nhìn dữ liệu. Đưa ra dự đoán bằng cách lấy trung bình qua toàn bộ độ bất định đó theo tích phân $\int p(x\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}\mid X)\,d\boldsymbol{\theta}$ mới tính đến độ bất định tham số, trong khi chỉ thay điểm đỉnh vào sẽ vứt bỏ hoàn toàn thông tin ấy. Vì những tích phân như vậy hiếm khi có dạng đóng, việc xấp xỉ chúng sẽ là trọng tâm của :numref:`sec_mdl-bayesian-computation`.

<!--en:039d9c59-->
Tuy nhiên một trở ngại trực tiếp hơn xuất hiện ngay trước mắt. Mọi nội dung trong mục này đều giả định ta viết được xác suất của từng quan sát trực tiếp dưới dạng một hàm theo các tham số. Khi mỗi điểm dữ liệu đến từ một trong nhiều nguồn ẩn mà ta không quan sát được nguồn nào, xác suất ấy biến thành một tổng trên các khả năng ẩn và logarit của một tổng không còn tách gọn thành những số hạng đơn giản nữa. :numref:`sec_mdl-latent-em-elbo` sẽ chỉ ra đại lượng cần tối ưu hóa để thay thế.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:72ca6440-->
Hợp lý cực đại chọn ra bộ tham số mà dưới đó dữ liệu quan sát được có xác suất xảy ra cao nhất; trong thực hành, điều này đồng nghĩa với cực tiểu hóa hàm âm log hợp lý – tổng mức độ bất ngờ trên từng mẫu dữ liệu. Hầu hết các hàm mất mát huấn luyện tiêu chuẩn đều xuất hiện theo cách này từ việc chọn mô hình nhiễu: sai số bình phương từ nhiễu Gauss, sai số tuyệt đối từ nhiễu Laplace và entropy chéo từ các kết quả rời rạc, nơi mất mát trung bình không bao giờ xuống thấp hơn entropy của các tần suất thực nghiệm. Độ cong của chính hàm mất mát đó định lượng mức độ chính xác: dưới các điều kiện chính quy, sai số của MLE xấp xỉ phân phối Gauss với phương sai $1/(nI)$, trong đó thông tin Fisher $I$ vừa là phương sai của hàm điểm vừa là độ cong kỳ vọng của hàm NLL, chạm đúng cận dưới Cramér–Rao dành cho mọi ước lượng không chệch. Những bảo chứng cổ điển này không còn hiệu lực khi mô hình bị đặt sai dạng hoặc không nhận dạng được, mà mạng nơ-ron sâu lại mang cả hai đặc điểm ấy. Cuối cùng, đưa thêm phân phối tiên nghiệm biến ước lượng MAP thành NLL cộng một bộ điều chuẩn: tiên nghiệm Gauss sinh ra suy giảm trọng số còn tiên nghiệm Beta cộng thêm các số đếm giả, dù bản thân ước lượng MAP vẫn rút gọn cả phân phối hậu nghiệm về một điểm duy nhất.

<!--en:2294243a-->
## Bài tập

<!--en:7607c3bb-->
1. **Mức sàn của entropy chéo.** Với các kết quả rời rạc, NLL trung bình
   bằng
   $H(\hat p_{\textrm{data}})+D_{\textrm{KL}}(\hat p_{\textrm{data}}\,\|\,p_{\boldsymbol{\theta}})$
   theo :numref:`subsec_mdl-nll-crossentropy`, nên không thể xuống thấp hơn
   entropy thực nghiệm.
    1. Hãy tính mức sàn này theo đơn vị nat cho chuỗi đồng xu gồm $9$ mặt ngửa và
       $4$ mặt sấp, cùng độ hụt KL của mô hình đồng xu cân bằng $\theta=1/2$.
    1. Một bộ phân loại mô hình hóa $p(y\mid\mathbf x)$ và có thể biểu diễn bất kỳ
       phân phối nhãn nào một cách độc lập cho từng đầu vào phân biệt. Hãy chứng minh
       rằng NLL trung bình nhỏ nhất có thể đạt được trên tập huấn luyện là
       entropy có điều kiện thực nghiệm
       $\sum_{\mathbf x}\hat p_{\textrm{data}}(\mathbf x)\,H\big(\hat p_{\textrm{data}}(\cdot\mid\mathbf x)\big)$.
       Hãy tính giá trị này cho một tác vụ nhị phân có $100$ đầu vào phân biệt, mỗi đầu vào
       xuất hiện $10$ lần và bị gán sai nhãn ở đúng một lần xuất hiện.
    1. Bây giờ giả sử mỗi đầu vào huấn luyện chỉ xuất hiện đúng một lần như trong một tập dữ liệu ảnh điển hình.
       Mức sàn ở câu (b) bằng bao nhiêu? Vì sao khi đó mất mát huấn luyện gần bằng không
       chẳng nói lên điều gì về mức độ nhiễu của nhãn? Đại lượng đo đạc được nào
       nhận entropy có điều kiện quần thể $H(Y\mid X)$ làm mức sàn của nó?
   :exlabel:`ex_mdl-maximum-likelihood-cross-entropy-floor`

<!--en:d1599121-->
1. **Học cả phương sai nhiễu.** Hàm NLL Gauss :eqref:`eq_mdl-gaussian-nll`
   giữ cố định phương sai $\sigma^2$. Trong bài tập này, phương sai cũng được học từ dữ liệu.
    1. Giả sử một tham số chung $\sigma^2$ được học cùng với
       $\boldsymbol{\theta}$. Hãy cực tiểu hóa NLL theo $\sigma^2$ khi cố định
       $\boldsymbol{\theta}$ và chứng minh rằng hàm mục tiêu còn lại bằng
       $\tfrac n2\log\big(\tfrac1n\sum_i(y_i-\hat y_i)^2\big)$ cộng một
       hằng số. Điểm cực tiểu theo $\boldsymbol{\theta}$ có còn là nghiệm khớp
       bình phương tối thiểu nữa không?
    1. Một mạng dự đoán đồng thời trung bình $\hat y(\mathbf x)$ và phương sai
       $\hat\sigma^2(\mathbf x)>0$ cho từng đầu vào. Sai khác một hằng số cộng,
       NLL trên tập huấn luyện là

       $$\sum_{i=1}^n\Big[\frac{(y_i-\hat y(\mathbf x_i))^2}{2\hat\sigma^2(\mathbf x_i)}+\frac12\log\hat\sigma^2(\mathbf x_i)\Big].$$

       Hãy chứng minh rằng hàm mục tiêu này không bị chặn dưới nếu mạng khớp chính xác tuyệt đối
       một điểm huấn luyện đồng thời co phương sai dự đoán tại điểm đó về 0. Tính chất nào
       của hàm hợp lý hỗn hợp Gauss trong
       :numref:`sec_mdl-latent-em-elbo` có cùng nguyên nhân này?
    1. Hãy tính gradient số hạng của mẫu thứ $i$ theo
       $\hat y(\mathbf x_i)$. Giả sử phương sai dự đoán bám theo
       bình phương phần dư, $\hat\sigma^2(\mathbf x_i)\approx r_i^2$ với
       $r_i=y_i-\hat y(\mathbf x_i)$. Khi đó độ lớn của gradient phụ thuộc
       như thế nào vào $|r_i|$, và khác gì so với sai số bình phương thông thường? Cách đánh trọng số này
       gây tác động gì lên việc khớp hàm trung bình ở những vùng mà mô hình
       hiện đang khớp kém :cite:`Seitzer.Tavakoli.Antic.ea.2022`?
   :exlabel:`ex_mdl-maximum-likelihood-learned-noise-variance`

<!--en:d5526387-->
1. **Những hàm mất mát không phải hàm hợp lý.** Gọi $\phi(y,o)$ là hàm mất mát của nhãn
   $y$ và đầu ra mô hình $o$, đồng thời đặt $Z(o)=\sum_y e^{-\phi(y,o)}$. Nếu
   $Z(o)$ không phụ thuộc vào $o$ thì $e^{-\phi(y,o)}/Z$ là một phân phối có điều kiện
   của $y$ khi biết $o$ có NLL bằng $\phi$ cộng một hằng số, nên
   cực tiểu hóa $\phi$ chính là hợp lý cực đại.
    1. Với nhãn $y\in\{-1,+1\}$, hãy chứng minh rằng mất mát logistic
       $\phi(y,o)=\log(1+e^{-yo})$ có $Z(o)=1$, và xác định
       xác suất mà mô hình gán cho $y=+1$.
    1. Hãy tính $Z(o)$ cho mất mát bản lề $\phi(y,o)=\max(0,1-yo)$ của máy vector
       hỗ trợ, xét riêng hai trường hợp $|o|\le1$ và $|o|>1$. Hãy kết luận
       rằng mất mát bản lề không phải là NLL (kể cả khi sai khác hằng số cộng) của bất kỳ
       phân phối có điều kiện nào của $y$ khi biết $o$. Phải cộng thêm số hạng nào
       vào mất mát bản lề để thu được NLL của $e^{-\phi(y,o)}/Z(o)$, và số hạng đó
       ứng xử như thế nào khi $|o|$ tăng lớn?
    1. Với mục tiêu thực $y$ và dự đoán $\hat y$, xét hàm mất mát bất kỳ chỉ phụ thuộc
       phần dư $\phi(y,\hat y)=\rho(y-\hat y)$ thỏa mãn
       $\int e^{-\rho(r)}\,dr<\infty$, chẳng hạn mất mát Huber. Hãy chứng minh rằng
       $Z(\hat y)=\int e^{-\rho(y-\hat y)}\,dy$ không phụ thuộc vào $\hat y$.
       Vì sao điều kiện trong bài tập này tự động thỏa mãn đối với các mất mát hồi quy dạng đó
       nhưng lại là ràng buộc chặt đối với các mất mát phân loại?
   :exlabel:`ex_mdl-maximum-likelihood-losses-not-likelihoods`

<!--en:d6d0aec3-->
1. [code] **Biên của không gian tham số: dữ liệu tách được và kết quả hiếm.** Hợp lý
   cực đại bộc lộ hành vi bất thường khi tham số tốt nhất nằm ngay trên biên của miền giá trị.
    1. Hai điểm có gán nhãn gồm $x=-1$ với $y=0$ và $x=+1$ với $y=1$ được khớp bằng
       hồi quy logistic $P(y=1\mid x)=\operatorname{sigmoid}(wx)$ không có
       hệ số điều chỉnh. Hãy chứng minh rằng NLL bằng $2\log(1+e^{-w})$, giảm đơn điệu theo
       $w$ và tiến về $0$, nhưng không có giá trị hữu hạn $w$ nào đạt tới mức cực tiểu đó. Chuỗi
       tung đồng xu nào trong bài học gặp cùng hiện tượng này, và giới hạn
       $w\to\infty$ dự đoán gì cho điểm mới tại $x=0.1$?
    1. Hãy thêm tiên nghiệm $w\sim\mathcal N(0,\tau^2)$. Hãy chứng minh rằng ước lượng MAP
       là nghiệm của phương trình $2\operatorname{sigmoid}(-w)=w/\tau^2$ và giải số phương trình đó
       tại $\tau=1$. Tổng quát hóa: với mọi tập dữ liệu tách được tuyến tính,
       NLL logistic có cận dưới đúng bằng $0$ mà không có điểm cực tiểu hữu hạn, và tiên nghiệm Gauss
       khôi phục lại ước lượng MAP hữu hạn.
    1. Với đồng xu, hệ số bất đối xứng của $\hat\theta=n_H/n$ bằng
       $(1-2\theta)/\sqrt{n\theta(1-\theta)}$. Hãy tính giá trị này cho $\theta=0.7$
       và cho $\theta=0.95$ tại $n=400$, đồng thời tìm cỡ mẫu $n$ để
       $\theta=0.95$ giảm về cùng mức bất đối xứng mà $\theta=0.7$ có tại $n=400$.
       Khi $\theta$ gần $1$, hãy biểu diễn hệ số bất đối xứng qua số mặt sấp
       kỳ vọng $n(1-\theta)$. Vì sao chính số đếm kỳ vọng đó chứ không phải riêng $n$
       mới là yếu tố quyết định giới hạn Gauss đã chính xác hay chưa?
    1. Hãy mô phỏng $20{,}000$ tập dữ liệu gồm $n=400$ lần tung
       (`rng.binomial(n, theta, 20000) / n`) và vẽ biểu đồ tần suất của
       $\sqrt n(\hat\theta-\theta)$ cho $\theta=0.7$ và $\theta=0.95$
       đối chiếu với $\mathcal N\big(0,\theta(1-\theta)\big)$. Hãy mô tả sự sai khác
       giữa biểu đồ tần suất tại $\theta=0.95$ và đường cong chuẩn.
   :exlabel:`ex_mdl-maximum-likelihood-small-samples-boundary`

<!--en:01364979-->
1. **Ước lượng MAP theo biến log-odds.** Tham số hóa đồng xu bằng biến log-odds
   $\eta=\log\frac{\theta}{1-\theta}$ sao cho
   $\theta=\operatorname{sigmoid}(\eta)$ và
   $\frac{d\theta}{d\eta}=\theta(1-\theta)$. Giữ nguyên tiên nghiệm đều
   $\mathrm{Beta}(1,1)$ trên $\theta$ cùng chuỗi kết quả gồm $9$ mặt ngửa và $4$
   mặt sấp.
    1. Hãy dùng công thức đổi biến cho hàm mật độ
       $p_\eta(\eta)=p_\theta(\theta)\,\lvert d\theta/d\eta\rvert$ trong
       :numref:`sec_mdl-joint-distributions` để tìm mật độ tiên nghiệm của $\eta$
       suy ra từ niềm tin trên. Hãy chứng minh rằng đó là mật độ logistic
       $e^{-\eta}/(1+e^{-\eta})^2$ – tức phân phối của $\log\frac{U}{1-U}$ với
       $U$ phân phối đều – và giải thích kết quả này bằng phương pháp lấy mẫu biến đổi ngược
       mà không cần tính toán đạo hàm.
    1. Hãy tìm ước lượng MAP của $\eta$ rồi ánh xạ ngược về $\theta$. Hãy so sánh
       nó với ước lượng MAP trong tham số hóa theo $\theta$, với
       MLE $\log\frac94$ của :numref:`subsec_mdl-map-vs-posterior` và với
       quy tắc nối tiếp Laplace.
    1. Hãy lặp lại câu (b) cho tiên nghiệm tổng quát $\mathrm{Beta}(a,b)$ và số đếm
       $n_H,n_T$. Ước lượng MAP theo biến log-odds tái tạo lại đại lượng tóm tắt nào
       của phân phối hậu nghiệm trên $\theta$?
    1. Vì MLE có tính đồng biến nên MLE của $\theta^2$ là $\hat\theta^2$.
       Hãy chứng minh rằng độ chệch của nó bằng
       $\mathbb{E}[\hat\theta^2]-\theta^2=\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$,
       và tính giá trị cụ thể tại $\theta=9/13$, $n=13$. Hãy kết luận rằng không một ước lượng nào
       có thể vừa đồng biến dưới mọi phép tái tham số hóa song ánh trơn
       lại vừa không chệch cho tất cả các phép tham số hóa đó.
   :exlabel:`ex_mdl-maximum-likelihood-map-log-odds`

<!--en:444bc986-->
1. **Các phép đối xứng của mạng ReLU.** ● Xét mạng nơ-ron
   $f_{\boldsymbol{\theta}}(x)=\sum_{j=1}^h a_j\,\mathrm{ReLU}(w_jx)$ với
   đầu vào vô hướng $x$ cùng bộ tham số
   $\boldsymbol{\theta}=(a_1,w_1,\ldots,a_h,w_h)$, và mô hình hồi quy
   $y\sim\mathcal N(f_{\boldsymbol{\theta}}(x),\sigma^2)$ có phương sai
   $\sigma^2$ cố định. Tính nhận dạng được đã được định nghĩa
   trong :numref:`subsec_mdl-mle-estimator-theory`.
    1. Hãy chứng minh rằng việc thay $(a_j,w_j)$ bằng $(c\,a_j,\,w_j/c)$ với mọi $c>0$
       giữ nguyên hàm $f_{\boldsymbol{\theta}}$. Việc hoán vị các nút ẩn
       tạo ra bao nhiêu vector tham số phân biệt biểu diễn cùng một hàm khi không có hai đơn vị nào trùng nhau?
    1. Hãy chứng minh từ :eqref:`eq_mdl-fisher` rằng thông tin Fisher của mô hình này
       là
       $I(\boldsymbol{\theta})=\mathbb{E}_x\big[\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)\,\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)^\top\big]/\sigma^2$.
       Hãy lấy đạo hàm phép co giãn ở câu (a) theo $c$ tại $c=1$ để
       tìm một vector khác không $\mathbf v$ thỏa mãn
       $I(\boldsymbol{\theta})\mathbf v=\mathbf 0$. Giả thiết nào đứng sau
       :eqref:`eq_mdl-asymptotic-normality` đã bị vi phạm?
    1. Phần tử ma trận Hesse của sai số bình phương trung bình
       $\tfrac1n\sum_i(y_i-f_{\boldsymbol{\theta}}(x_i))^2$ theo
       $a_j$ là $\tfrac2n\sum_i\mathrm{ReLU}(w_jx_i)^2$. Phần tử này
       thay đổi ra sao qua phép co giãn ở câu (a)? Hãy tính phần tử tương ứng theo $w_j$ và
       giải thích vì sao đối với nút ReLU biểu thức đó không chứa số hạng phần dư (khi đứng tách khỏi
       các điểm gãy $w_jx_i=0$). Phần tử đó thay đổi thế nào qua phép co giãn? Điều này
       ngụ ý gì đối với các thước đo độ phẳng của điểm cực tiểu dựa trên
       trị riêng ma trận Hesse :cite:`Dinh.Pascanu.Bengio.ea.2017`?
   :exlabel:`ex_mdl-maximum-likelihood-relu-symmetries`

<!--en:4923ca9c-->
1. **Miền giá trị dịch chuyển.** ● Cho $x_1,\ldots,x_n$ độc lập và
   phân phối đều trên $[0,\theta]$ với tham số $\theta>0$ chưa biết. Mô hình này vi phạm một
   trong các điều kiện chính quy của :numref:`subsec_mdl-mle-estimator-theory`.
    1. Hãy viết hàm hợp lý theo $\theta$ và chứng minh rằng MLE
       là $\hat\theta=\max_i x_i$. Vì sao phương pháp giải đạo hàm bằng không lại không tìm ra
       nghiệm này?
    1. Hãy chứng minh rằng
       $P\big(n(\theta-\hat\theta)>t\big)=\big(1-\tfrac{t}{n\theta}\big)^n$
       với $0\le t\le n\theta$, rồi tìm giới hạn khi $n\to\infty$. Sai số co nhỏ
       theo tốc độ nào của $n$, và phân phối giới hạn có phải phân phối Gauss không?
    1. Trên miền giá trị, hàm điểm bằng $s(x;\theta)=-1/\theta$. Hãy tính
       $\mathbb{E}_\theta[s]$. Bước nào trong phép chứng minh hàm điểm có kỳ vọng bằng không
       đã bị hỏng (đối chiếu với bài tập
       :exref:`ex_mdl-integral-calculus-moving-support`
       trong :numref:`sec_mdl-expectation-gradients`)?
    1. Ước lượng không chệch $\tfrac{n+1}{n}\hat\theta$ có phương sai
       $\theta^2/(n(n+2))$. Hãy so sánh phương sai đó với giá trị
       $1/(n\,\mathbb{E}_\theta[s^2])$ mà :eqref:`eq_mdl-cramer-rao` sẽ
       đưa ra làm mức sàn. Bước nào trong chứng minh cận Cramér–Rao đã thất bại ở đây?
   :exlabel:`ex_mdl-maximum-likelihood-moving-support`

<!--en:f136f1ae-->
1. [extended] **Đặt sai mô hình và công thức kẹp giữa.** ●● Bài tập này thực hiện
   chi tiết phép dẫn xuất trực giác tính chuẩn tiệm cận khi hai dạng của
   thông tin Fisher không trùng nhau. Khi không có thành viên nào trong họ mô hình trùng với
   quy luật sinh dữ liệu thực, MLE hội tụ về tham số giả thực
   $\boldsymbol{\theta}^\dagger$ cực tiểu hóa phân kỳ KL quần thể
   (:numref:`subsec_mdl-mle-limits`), và độ phân tán của nó không còn là $I^{-1}/n$
   :cite:`White.1982`. Đặt
   $\mathbf A=-\mathbb{E}\big[\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta}^\dagger)\big]$
   và
   $\mathbf B=\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\,s(x;\boldsymbol{\theta}^\dagger)^\top\big]$,
   với các kỳ vọng lấy theo quy luật sinh dữ liệu thực.
    1. Hãy khai triển điều kiện tối ưu bậc nhất
       $\sum_i s(x_i;\hat{\boldsymbol{\theta}})=\mathbf 0$ đến bậc nhất
       quanh $\boldsymbol{\theta}^\dagger$ và áp dụng định lý giới hạn trung tâm
       cho $\tfrac{1}{\sqrt n}\sum_i s(x_i;\boldsymbol{\theta}^\dagger)$
       để lập luận rằng

       $$\sqrt n\,\big(\hat{\boldsymbol{\theta}}-\boldsymbol{\theta}^\dagger\big)\xrightarrow{d}\mathcal N\big(\mathbf 0,\ \mathbf A^{-1}\mathbf B\mathbf A^{-1}\big).$$

       Vì sao đẳng thức $\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\big]=\mathbf 0$
       vẫn đúng mặc dù mô hình bị đặt sai? Hãy chứng minh rằng ma trận hiệp phương sai trên thu gọn về
       ma trận trong :eqref:`eq_mdl-asymptotic-normality` khi mô hình được chỉ định
       đúng.
    1. Hãy khớp mô hình Poisson tham số $\lambda$ với dữ liệu đếm từ phân phối nhị thức âm
       có trung bình $m$ và tham số hình dạng $\alpha$ (phương sai
       bằng $m+m^2/\alpha$). Hãy tìm $\hat\lambda$, $\lambda^\dagger$, $\mathbf A$
       và $\mathbf B$. Nghịch đảo thông tin Fisher đánh giá thấp phương sai của $\hat\lambda$
       theo hệ số bao nhiêu lần?
    1. Hãy khớp mô hình hồi quy Poisson $\log\lambda(x)=w_0+w_1x$ có một đặc trưng
       bằng phương pháp Newton, với công thức cập nhật cho mô hình này là
       $\mathbf w\leftarrow\mathbf w+(\mathbf Z^\top\operatorname{diag}(\lambda_i)\mathbf Z)^{-1}\mathbf Z^\top(\mathbf y-\boldsymbol\lambda)$,
       trong đó $\mathbf Z$ có các hàng $(1, x_i)$ và $\lambda_i=\lambda(x_i)$. Mỗi
       quan sát lúc này là một cặp $(x_i,y_i)$, và
       $\log p(y_i\mid x_i,\mathbf w)$ thế chỗ cho
       $\log p(x\mid\boldsymbol{\theta})$ trong $\mathbf A$ và $\mathbf B$;
       hãy ước lượng cả hai bằng trung bình mẫu tại nghiệm khớp $\hat{\mathbf w}$.
       Hãy sinh $2{,}000$ tập dữ liệu gồm $n=500$ cặp với
       $x\sim\mathcal N(0,1)$, $\mathbf w=(1,0.5)$
       và số đếm nhị thức âm có $\alpha=2$: rút tham số cường độ từ
       phân phối Gamma có tham số hình dạng $\alpha$ và trung bình $\lambda(x)$, rồi rút
       số đếm Poisson với cường độ đó. Hãy so sánh ba sai số chuẩn của
       $\hat w_1$: từ nghịch đảo thông tin Fisher, từ công thức kẹp giữa
       và từ độ phân tán thực tế của $\hat w_1$ qua các tập dữ liệu. Tỷ lệ bao nhiêu phần trăm các
       khoảng tin cậy danh nghĩa $95\%$ của hai công thức đầu thực sự chứa $w_1=0.5$?
       Hãy lặp lại thí nghiệm với $\alpha=10^6$.
    1. Bài tập :exref:`ex_mdl-distributions-poisson-regression`c trong
       :numref:`sec_mdl-exponential-family` cho thấy phép khớp Poisson vẫn
       khôi phục đúng $\mathbf w$ khi dữ liệu đếm bị quá phân tán. Thành phần nào
       của mô hình phải bị chỉ định sai thì $\mathbf w^\dagger$ mới
       khác $\mathbf w$? Khi đó khoảng tin cậy kẹp giữa ở câu (c)
       sẽ bao phủ tham số nào?
   :exlabel:`ex_mdl-maximum-likelihood-sandwich`

<!--en:229f8652-->
[Thảo luận](https://d2l.discourse.group/t/416)

<!--en:2b46c1c0-->
[Thảo luận](https://d2l.discourse.group/t/1096)

<!--en:8f59a3a0-->
[Thảo luận](https://d2l.discourse.group/t/1097)

<!--en:8f59a3a0-2-->
[Thảo luận](https://d2l.discourse.group/t/1097)

<!--en:3d2f153d-->
Hợp lý cực đại, thông tin Fisher và ước lượng MAP<br>**hàm hợp lý và NLL · sàn KL · mô hình nhiễu · hàm điểm và thông tin Fisher · cận Cramér–Rao · MAP và tiên nghiệm**

<!--en:819eec5a-->
::: {.slide title="Chín mặt ngửa trong mười ba lần tung: vì sao là 9/13?"}

<!--en:25d9aa8a-->
[Động lực và bài toán cốt lõi]{.kicker}

<!--en:dd32f200-->
- **Nguyên lý nào chọn ra $\hat{\theta} = 9/13 \approx 0.692$?** Vì sao tần suất thực nghiệm là ước lượng hợp lý, và cùng nguyên lý ấy định nghĩa hàm mất mát cho mạng $10^9$ tham số ra sao?

<!--en:d46913ac-->
- **$13$ lần tung neo chặt $\theta$ tới mức nào?** Độ cong $1/\sqrt{nI(\hat{\theta})} \approx 0.128$ cho khoảng tin cậy $95\%$ là $[0.44, 0.94]$ vẫn còn chứa đồng xu cân bằng ($\theta = 0.5$).

<!--en:a4f1dd57-->
- **Điều gì xảy ra nếu $3$ lần tung đều ra $\mathrm{HHH}$?** Phân phối tiên nghiệm (MAP) điều chuẩn các mẫu nhỏ để mặt sấp không bao giờ bị kết luận là bất khả thi ($\hat{\theta} = 1$).

<!--en:76db6728-->
::: {.slide title="Nguyên lý hợp lý cực đại"}

<!--en:08cb5ebf-->
[Hàm hợp lý]{.kicker}

<!--en:6a2951d3-->
- **Xác suất so với độ hợp lý:** Cố định $\boldsymbol{\theta}$ và cho $X$ thay đổi sẽ cho phân phối chuẩn hóa trên các tập dữ liệu; cố định $X$ đã quan sát và cho $\boldsymbol{\theta}$ thay đổi sẽ cho **hàm hợp lý** (không có tích phân bằng $1$ theo $\boldsymbol{\theta}$).

<!--en:514f665e-->
- **Góc nhìn tần suất:** $\boldsymbol{\theta}$ là hằng số cố định chưa biết; MLE chọn vector tham số khiến tập dữ liệu quan sát được $X$ có xác suất xảy ra cao nhất.

<!--en:62572eb6-->
::: {.slide title="Ví dụ chi tiết: hàm hợp lý của đồng xu"}

<!--en:b7088e6c-->
[Hợp lý cực đại Bernoulli]{.kicker}

<!--en:8ba05e61-->
- **Các lần tung độc lập nhân với nhau:** Với $n_H$ lần ngửa và $n_T$ lần sấp, hàm hợp lý là $P(X \mid \theta) = \theta^{n_H}(1-\theta)^{n_T}$.

<!--en:26625088-->
- **Hàm logarit bảo toàn đỉnh:** Lấy đạo hàm $\log P(X \mid \theta) = n_H \log \theta + n_T \log(1-\theta)$ cho:
  $$\frac{n_H}{\theta} - \frac{n_T}{1-\theta} = 0 \implies \hat{\theta} = \frac{n_H}{n_H + n_T}$$

<!--en:2ea82a51-->
- **Cỡ mẫu làm sắc độ cong:** Tăng từ $9/13$ lên $90/130$ giữ nguyên đỉnh tại $\hat{\theta} = 9/13 \approx 0.69$ nhưng thu hẹp đường cong hợp lý đi $\sqrt{10} \approx 3.2\times$.

<!--en:c0ee66eb-->
::: {.slide title="Tràn dưới dấu phẩy động và hàm NLL"}

<!--en:78345ec6-->
[Ổn định số học]{.kicker}

<!--en:73d58e61-->
- **Tràn dưới của tích:** Nhân $10^9$ thừa số quanh $1/2$ cho ra $(1/2)^{10^9} = \texttt{0.0}$ trong `float32` và `float64`, xóa sạch mọi tín hiệu gradient.

<!--en:e3b71d02-->
- **NLL cộng tính và SGD:** Lấy $-\log$ biến tích thành một tổng có điều kiện số tốt với gradient tách thành trung bình minibatch không chệch.

<!--en:1593669b-->
::: {.slide title="Cực tiểu hóa NLL bằng hạ gradient"}

<!--en:7233da4b-->
[Tối ưu hóa số]{.kicker}

<!--en:adf19569-->
Ngay cả khi có nghiệm dạng đóng, ta vẫn có thể cực tiểu hóa số cho NLL của đồng xu $\ell(\theta) = -\bigl(n_H \log \theta + n_T \log(1-\theta)\bigr)$ trên $n_H = 8{,}675{,}309$ lần ngửa và $n_T = 256{,}245$ lần sấp:

<!--en:d9b90987-->
**Cạm bẫy hệ thống (mất mát tổng so với mất mát trung bình):** Vì $\ell(\theta)$ lấy *tổng* trên $n \approx 8.9 \times 10^6$ lần tung nên gradient mang nhân tử $n$, ép phải dùng tốc độ học cực nhỏ `lr = 1e-9`. Chia cho $n$ để cực tiểu hóa NLL *trung bình* $\frac{1}{n}\ell(\boldsymbol{\theta})$ giữ cho kích thước bước ổn định độc lập với kích thước batch hay tập dữ liệu.

<!--en:27157b8f-->
::: {.slide title="Entropy chéo và mức sàn entropy thực nghiệm"}

<!--en:aeb9f79b-->
[Góc nhìn lý thuyết thông tin]{.kicker}

<!--en:062b578f-->
- **Vì sao đường cong huấn luyện đi ngang trên mức 0:** Entropy thực nghiệm $H(\hat{p}_{\mathrm{data}})$ được ấn định cứng bởi dữ liệu ($0.617$ nat với $9/13$ lần ngửa).

<!--en:410a2cc3-->
- **MLE là phép chiếu KL xuôi:** Cực tiểu hóa NLL trung bình tương đương với ép $D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}}) \ge 0$ xuống sát 0 nhất trong phạm vi họ mô hình cho phép.

<!--en:07c976a5-->
::: {.slide title="MLE dưới góc nhìn cực tiểu hóa phân kỳ KL xuôi"}

<!--en:3f7996e5-->
[Hình học của entropy chéo]{.kicker}

<!--en:a63971ae-->
- **Sàn dữ liệu bất khả quy:** Với $9$ ngửa và $4$ sấp, sàn entropy thực nghiệm là $H(9/13) = 0.617$ nat, chỉ chạm tới tại $\hat{\theta} = 9/13$.

<!--en:6b2fa11d-->
- **Lượng phạt KL của tham số lệch chuẩn:** Đồng xu cân bằng ($\theta = 0.5$) chịu $\log 2 = 0.693$ nat (tức $0.076$ nat phân kỳ KL); $\theta = 0.9$ chịu $0.164$ nat độ hụt KL.

<!--en:61b705b3-->
- **Sàn huấn luyện so với sàn kiểm tra trong phân loại:** Khi mỗi đầu vào huấn luyện $\mathbf{x}_i$ chỉ xuất hiện một lần, phân phối nhãn thực nghiệm của nó là one-hot ($H = 0$), nên mạng dư tham số có thể kéo NLL huấn luyện về $0$ trong khi NLL trên tập kiểm tra giữ riêng vẫn bị chặn dưới bởi $H(Y \mid X)$.

<!--en:3992e64f-->
::: {.slide title="Dữ liệu liên tục và entropy vi phân"}

<!--en:c401684a-->
[Hàm hợp lý liên tục]{.kicker}

<!--en:6d4e4879-->
Với các quan sát liên tục $x_1, \dots, x_n$ rút từ hàm mật độ $p(x \mid \boldsymbol{\theta})$, xác suất rơi trúng một số thực chính xác tuyệt đối luôn bằng không. Thay vào đó ta yêu cầu mỗi quan sát khớp trong phạm vi dung sai nhỏ $\epsilon > 0$:

<!--en:7808da11-->
- **Dung sai độ chính xác tự triệt tiêu:** Hằng số cộng $-n\log\epsilon$ không phụ thuộc vào $\boldsymbol{\theta}$, nên việc cực tiểu hóa âm log mật độ $-\sum_i \log p(x_i \mid \boldsymbol{\theta})$ độc lập với $\epsilon$.

<!--en:7096be43-->
- **Mật độ có thể vượt quá $1$ (và NLL có thể âm):** Vì chỉ tích $\epsilon\,p(x \mid \boldsymbol{\theta})$ mới là xác suất không thứ nguyên, một hàm mật độ hẹp có phương sai nhỏ $\sigma^2 \ll 1$ sẽ có $p(x \mid \boldsymbol{\theta}) > 1$ và $\log p > 0$.

<!--en:f6a9b791-->
- **Hàm mục tiêu KL quần thể:** Ở cấp độ quần thể dưới mật độ thực $p_\star$, $\mathbb{E}_{x \sim p_\star}[-\log p(x \mid \boldsymbol{\theta})] = h(p_\star) + D_{\mathrm{KL}}(p_\star \,\|\, p_{\boldsymbol{\theta}})$, trong đó $h(p_\star) = -\int p_\star(x)\log p_\star(x)\,dx$ là entropy vi phân.

<!--en:4f0f1566-->
::: {.slide title="Mô hình nhiễu quyết định hàm mất mát huấn luyện"}

<!--en:584eb32f-->
[Hàm mất mát xác suất]{.kicker}

<!--en:7b9f58ee-->
Giả định mục tiêu tuân theo $y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i) + \varepsilon_i$ với nhiễu Gauss $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ dẫn tới $-\log \prod_i \mathcal{N}(y_i; \hat{y}_i, \sigma^2) = \frac{1}{2\sigma^2}\sum_i (y_i - \hat{y}_i)^2 + \frac{n}{2}\log(2\pi\sigma^2)$. Mỗi hàm mất mát huấn luyện tiêu chuẩn tương ứng với một phân phối nhiễu có điều kiện $p(y \mid \mathbf{x})$:

<!--en:c3c72eab-->
| Mô hình nhiễu $p(y \mid \mathbf{x})$ | NLL từng mẫu $-\log p(y \mid \mathbf{x})$ | Hàm mất mát học sâu |

<!--en:2ba27c3f-->
| **Phân phối Gauss** (cố định $\sigma^2$) | $\tfrac{1}{2\sigma^2}(y - \hat{y})^2 + \tfrac{1}{2}\log(2\pi\sigma^2)$ | Sai số bình phương trung bình (MSE) |

<!--en:c77be15a-->
| **Bernoulli** ($y \in \{0, 1\}$) | $-y\log \hat{p} - (1-y)\log(1-\hat{p})$ | Entropy chéo nhị phân (BCE) |

<!--en:530135ec-->
| **Phân phối hạng mục** (one-hot $\mathbf{y}$) | $-\sum_{k=1}^K y_k \log \hat{p}_k$ | Entropy chéo softmax |

<!--en:3c9cda8a-->
| **Laplace** (cố định thang $s$) | $\tfrac{1}{s}\lvert y - \hat{y}\rvert + \log(2s)$ | Sai số tuyệt đối trung bình (MAE / $L_1$) |

<!--en:fdd22e54-->
Không phải mọi hàm mất mát đều là hàm âm log hợp lý: mất mát bản lề của SVM $\max(0, 1 - y\hat{y})$ không có hằng số chuẩn hóa hữu hạn $Z(\hat{y}) = \sum_{y \in \{\pm 1\}} e^{-\phi(y,\hat{y})}$ độc lập với đầu ra mô hình $\hat{y}$.

<!--en:01416f6e-->
::: {.slide title="Nhiễu Gauss so với nhiễu Laplace khi có điểm ngoại lai"}

<!--en:8e715395-->
[Tính bền vững và hành vi đuôi]{.kicker}

<!--en:a63edbfa-->
- **Số đo cảm biến $\{1, 2, 3, 4, 100\}$:** Giả sử ta khớp một hằng số duy nhất $c$ khi số đo thứ năm là điểm ngoại lai do lỗi.

<!--en:fa00789e-->
- **NLL Gauss (bậc hai):** Cực tiểu hóa $\frac{1}{2}\sum_i (y_i - c)^2$ đặt $\sum_i (c - y_i) = 0$, kéo ước lượng về **trung bình mẫu** $c = 22$ vì gradient tăng tuyến tính theo phần dư.

<!--en:dbc12220-->
- **NLL Laplace (tuyến tính từng khúc):** Cực tiểu hóa $\sum_i \lvert y_i - c\rvert$ gán cho mọi điểm cùng độ dốc đơn vị $\pm 1$ bất kể khoảng cách xa gần, neo ước lượng tại **trung vị mẫu** $c = 3$.

<!--en:95f926bf-->
::: {.slide title="Hàm điểm có kỳ vọng bằng không"}

<!--en:1bcd4dc3-->
[Điều kiện tối ưu bậc nhất]{.kicker}

<!--en:95b15fd5-->
- **Điều kiện tối ưu bậc nhất:** Ước lượng MLE $\hat{\boldsymbol{\theta}}$ là nghiệm của $\sum_{i=1}^n s(x_i; \hat{\boldsymbol{\theta}}) = \mathbf{0}$.

<!--en:764abaa9-->
- **Vì sao hàm điểm trung bình triệt tiêu tại $\boldsymbol{\theta}^\star$:** Dùng $\nabla_{\boldsymbol{\theta}} p = p\,\nabla_{\boldsymbol{\theta}} \log p$ và lấy đạo hàm dưới dấu tích phân trên $\int p(x \mid \boldsymbol{\theta})\,dx = 1$ cho $\mathbb{E}_{\boldsymbol{\theta}}[s(x; \boldsymbol{\theta})] = \nabla_{\boldsymbol{\theta}} 1 = \mathbf{0}$.

<!--en:7cbc2e5d-->
::: {.slide title="Thông tin Fisher và đồng nhất thức độ cong"}

<!--en:5dac73e9-->
[Hình học bậc hai]{.kicker}

<!--en:e49f0bf3-->
- **Đồng nhất thức thông tin:** Lấy đạo hàm $\int s(x;\boldsymbol{\theta})p(x\mid\boldsymbol{\theta})\,dx = \mathbf{0}$ thêm một lần nữa theo quy tắc tích chứng minh được $\mathbb{E}[\nabla^2 \log p] + \mathbb{E}[s\,s^\top] = \mathbf{0}$.

<!--en:35dbd72d-->
- **Tính đối ngẫu:** Thông tin Fisher đồng thời bằng **phương sai của gradient trên từng mẫu** và bằng **độ cong kỳ vọng (ma trận Hesse) của hàm NLL**.

<!--en:ec050c55-->
::: {.slide title="Thông tin Fisher trên ba mô hình cụ thể"}

<!--en:2988cf19-->
[Ma trận Fisher cụ thể]{.kicker}

<!--en:493ea609-->
- **Đồng xu Bernoulli:** $s(x;\theta) = \frac{x}{\theta} - \frac{1-x}{1-\theta}$ và $-s'(x;\theta) = \frac{x}{\theta^2} + \frac{1-x}{(1-\theta)^2}$, lấy kỳ vọng với $\mathbb{E}[x] = \theta$ cho:
  $$I(\theta) = \frac{1}{\theta(1-\theta)}$$

<!--en:22f3b576-->
- **Phân phối Gauss $\mathcal{N}(\mu, \sigma^2)$:** $I(\mu, \sigma) = \operatorname{diag}\bigl(\frac{1}{\sigma^2},\, \frac{2}{\sigma^2}\bigr)$, nên NLL uốn cong theo phương $\sigma$ gấp đôi so với theo phương $\mu$.

<!--en:5bef0488-->
- **Tham số vị trí Cauchy:** Với $p(x\mid\theta) = \frac{1}{\pi(1+(x-\theta)^2)}$, đặt $x-\theta = \tan\varphi$ cho $s = \sin 2\varphi$ và $I(\theta) = \mathbb{E}[\sin^2 2\varphi] = \frac{1}{2}$.

<!--en:e7a80930-->
::: {.slide title="Kiểm chứng đồng nhất thức thông tin bằng vi phân tự động"}

<!--en:641f1d8b-->
[Vi phân tự động]{.kicker}

<!--en:fa75d2ec-->
Khi lấy tích phân dạng đóng rườm rà, vi phân tự động từng mẫu trên hàm điểm và đạo hàm của nó tính trực tiếp cả hai dạng của thông tin Fisher trên $10{,}000$ mẫu rút Cauchy tại $\theta^\star = 0$:

<!--en:baef6490-->
Mặc dù phân phối Cauchy có đuôi nặng tới mức không tồn tại kỳ vọng và phương sai, hàm điểm $s(x;\theta) = \frac{2(x-\theta)}{1+(x-\theta)^2}$ vẫn bị chặn trong $[-1, 1]$, cho thông tin Fisher hữu hạn $I = 0.5$ và tự động giảm nhẹ trọng số của các điểm ngoại lai cực đoan.

<!--en:f1768641-->
::: {.slide title="Đọc thanh sai số từ độ cong của hàm NLL"}

<!--en:1b605a05-->
[Độ bất định thực tế]{.kicker}

<!--en:7d5641f9-->
- **Quy tắc độ cong quan sát:** Tại $\hat{\theta} = 9/13$, $\ell''(\hat{\theta}) = 61.0 \implies \widehat{\mathrm{se}} = 1/\sqrt{61.0} = 0.128$.

<!--en:c9bd95c6-->
- **Chưa bác bỏ được đồng xu cân bằng:** Khoảng tin cậy $95\%$ là $[0.44, 0.94]$ vẫn chứa $\theta = 0.5$; muốn thu hẹp bán độ rộng xuống $\pm 0.05$ cần $n \approx 330$ lần tung.

<!--en:0de79a1e-->
::: {.slide title="Tính vững của ước lượng hợp lý cực đại"}

<!--en:82b1d939-->
[Hội tụ mẫu lớn]{.kicker}

<!--en:50bedfea-->
Trước khi phân tích dao động quanh $\boldsymbol{\theta}^\star$, ta phải đảm bảo $\hat{\boldsymbol{\theta}}_n \xrightarrow{P} \boldsymbol{\theta}^\star$ khi $n \to \infty$. Theo luật số lớn, NLL trung bình thực nghiệm hội tụ về entropy chéo quần thể:

<!--en:5c798d68-->
- **Bốn điều kiện đảm bảo tính vững:** (1) dữ liệu độc lập cùng phân phối từ $p_{\boldsymbol{\theta}^\star}$, (2) **tính nhận dạng được** ($p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}^\star} \implies \boldsymbol{\theta} = \boldsymbol{\theta}^\star$), (3) cực tiểu quần thể tách biệt rõ và (4) **hội tụ đều** của $\frac{1}{n}\ell(\boldsymbol{\theta})$ theo $\boldsymbol{\theta}$.

<!--en:c2688de7-->
- **Vì sao hội tụ từng điểm chưa đủ:** Luật số lớn đúng tại từng $\boldsymbol{\theta}$ cố định, nhưng để đảm bảo *điểm cực tiểu* của đường cong ngẫu nhiên hội tụ về điểm cực tiểu của đường cong giới hạn thì cần hội tụ đều.

<!--en:5d79dd2f-->
- **Tính không nhận dạng được trong mạng sâu:** Hoán vị các nút ẩn hoặc co giãn các tầng ReLU làm đổi $\boldsymbol{\theta}$ mà không đổi phân phối dự đoán $p_{\boldsymbol{\theta}}(y \mid \mathbf{x})$.

<!--en:05a3ec98-->
::: {.slide title="Tính chuẩn tiệm cận của MLE"}

<!--en:817b730c-->
[Phép dẫn xuất ba bước]{.kicker}

<!--en:70781d40-->
- **1. Tuyến tính hóa hàm điểm tại $\boldsymbol{\theta}^\star$:** $0 = S_n(\hat{\theta}) \approx S_n(\theta^\star) + S_n'(\theta^\star)(\hat{\theta} - \theta^\star)$.

<!--en:b26529b7-->
- **2. CLT chia cho LLN:** Theo CLT, $S_n(\theta^\star)/\sqrt{n} \xrightarrow{d} \mathcal{N}(0, I(\theta^\star))$; theo LLN, $-S_n'(\theta^\star)/n \xrightarrow{P} I(\theta^\star)$, cho phương sai $I / I^2 = 1/I$.

<!--en:e22043fe-->
::: {.slide title="Phương pháp điểm Fisher trên mô hình vị trí Cauchy"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:031c5195-->
- **Vì sao Newton thuần túy thất bại trên Cauchy:** Khi ở xa cực tiểu, đạo hàm cấp hai quan sát của Cauchy $\frac{2(1-u^2)}{(1+u^2)^2}$ chuyển sang âm với $\lvert u\rvert > 1$, đẩy bước Newton đi ngược lên đồi.

<!--en:ad5f0517-->
- **Phương pháp điểm Fisher:** Thay độ cong quan sát bằng độ cong kỳ vọng $nI = n/2 > 0$ cho quy tắc cập nhật ổn định $\theta \leftarrow \theta + \frac{2}{n}S_n(\theta)$.

<!--en:42dc726c-->
- **Khớp sát ngay tại $n = 100$:** Trên $4{,}000$ tập dữ liệu, biểu đồ tần suất của $\sqrt{n}(\hat{\theta} - \theta^\star)$ bám sát $\mathcal{N}(0, 1/I) = \mathcal{N}(0, 2)$ ($\mathrm{sd} \approx 1.40$–$1.47$ so với giới hạn $\sqrt{2} \approx 1.41$).

<!--en:a07ce1bd-->
::: {.slide title="Cận dưới Cramér–Rao và tính hiệu quả"}

<!--en:f9549d60-->
[Tính tối ưu của MLE]{.kicker}

<!--en:f1aa0b99-->
Liệu có ước lượng không chệch nào ($\mathbb{E}_\theta[\tilde{\theta}] = \theta$ với mọi $\theta$) đạt phương sai nhỏ hơn $\frac{1}{nI(\theta)}$ hay không? Lấy đạo hàm $\int \tilde{\theta}(X)\,P(X \mid \theta)\,dX = \theta$ dưới dấu tích phân với $\partial_\theta P = P\,S_n$ cho:

<!--en:62f80413-->
Bình phương hai vế thiết lập **cận Cramér–Rao** $\operatorname{Var}(\tilde{\theta}) \ge \frac{1}{nI(\theta)}$, chứng minh MLE **hiệu quả tiệm cận**. So sánh ba ước lượng vị trí Cauchy trên $4{,}000$ tập dữ liệu xác nhận khoảng chênh lệch này:

<!--en:6cd224c6-->
::: {.slide title="Khi lý thuyết MLE cổ điển không còn áp dụng được"}

<!--en:9424be2e-->
[Cạm bẫy thống kê và đặt sai mô hình]{.kicker}

<!--en:f9943472-->
Mỗi điều kiện chính quy đứng sau tính chuẩn tiệm cận và cận Cramér–Rao đều có thể bị vi phạm trong quy trình thực tế:

<!--en:4efaa4d9-->
- **Độ chệch mẫu hữu hạn và biên:** MLE phương sai Gauss chia cho $n$ ($\mathbb{E}[\hat{\sigma}^2] = \frac{n-1}{n}\sigma^2$); trên dữ liệu hồi quy logistic tách được tuyến tính hoặc chuỗi đồng xu $\mathrm{HHH}$, cận dưới đúng của NLL nằm ở $\pm\infty$ hoặc trên biên.

<!--en:adc36530-->
- **Miền giá trị phụ thuộc tham số:** Với $\mathrm{Uniform}(0, \theta)$, $\hat{\theta} = \max_i x_i$ hội tụ ở tốc độ $1/n$ thay vì $1/\sqrt{n}$, và $\frac{n+1}{n}\hat{\theta}$ đạt phương sai $O(1/n^2)$, vượt qua công thức Cramér–Rao hình thức vì phép đạo hàm dưới dấu tích phân bị hỏng tại biên di động $x = \theta$.

<!--en:8a4aa2f4-->
- **Ma trận Fisher suy biến trong mạng ReLU:** Co giãn $(a_j, w_j) \mapsto (c a_j, w_j/c)$ giữ nguyên $a_j \mathrm{ReLU}(w_j x)$, sinh ra các trị riêng bằng không trong $I(\boldsymbol{\theta})$ làm $I(\boldsymbol{\theta})^{-1}$ không tồn tại.

<!--en:eb28f169-->
- **Đặt sai mô hình và hiệp phương sai kẹp giữa:** Khi phân phối thực $p_\star \notin \{p_{\boldsymbol{\theta}}\}$, MLE hội tụ về hình chiếu KL $\boldsymbol{\theta}^\dagger$, nhưng phương sai hàm điểm $\mathbf{B} = \mathbb{E}[s\,s^\top]$ không còn bằng độ cong kỳ vọng $\mathbf{A} = -\mathbb{E}[\nabla^2 \log p]$, dẫn tới **hiệp phương sai kẹp giữa Huber–White** $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\dagger) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1})$.

<!--en:411ad2b6-->
::: {.slide title="Bệnh lý mẫu nhỏ và ước lượng MAP"}

<!--en:ce677c5b-->
[Phân phối tiên nghiệm đóng vai trò điều chuẩn]{.kicker}

<!--en:25920106-->
- **Sụp đổ do số đếm bằng không của MLE:** Với $3$ mặt ngửa ($\mathrm{HHH}$), $\hat{\theta}_{\mathrm{MLE}} = 3/3 = 1$, gán NLL vô cùng ($-\log 0 = \infty$) ngay khi gặp mặt sấp đầu tiên về sau.

<!--en:772c6878-->
- **Điều chuẩn bằng MAP:** Tiên nghiệm $\mathrm{Beta}(2,2)$ cộng thêm $1$ lần ngửa ảo và $1$ lần sấp ảo, kéo $\hat{\theta}_{\mathrm{MAP}}$ về $4/5 = 0.80$ (chỉ chịu $1.61$ nat ở lần sấp tương lai).

<!--en:d94b19cb-->
::: {.slide title="Tiên nghiệm Gauss và Laplace sinh ra lượng phạt L2 và L1"}

<!--en:0be53040-->
[Suy giảm trọng số và tính thưa]{.kicker}

<!--en:083e7f88-->
- **Tiên nghiệm Gauss $\to$ suy giảm trọng số $L_2$:** Tiên nghiệm đẳng hướng $\theta_j \sim \mathcal{N}(0, \tau^2)$ cộng thêm $-\log p(\boldsymbol{\theta}) = \frac{1}{2\tau^2}\|\boldsymbol{\theta}\|_2^2 + \mathrm{const}$. Kết hợp với nhiễu mục tiêu Gauss $\mathcal{N}(\hat{y}_i, \sigma^2)$ và nhân với $\sigma^2 / n$:
  $$\frac{1}{n}\sum_{i=1}^n \frac{1}{2}(y_i - \hat{y}_i)^2 + \frac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2, \quad \lambda = \frac{\sigma^2}{n\tau^2}$$

<!--en:3fd7ff2f-->
- **Tiên nghiệm Laplace $\to$ tính thưa $L_1$:** $p(\boldsymbol{\theta}) \propto e^{-\|\boldsymbol{\theta}\|_1 / s}$ cộng thêm $\frac{1}{s}\|\boldsymbol{\theta}\|_1$, với điểm gấp khúc tại $0$ ép các trọng số nhỏ về đúng bằng không.

<!--en:ed0b06e8-->
- **Mờ dần ở mẫu lớn:** Khi $n \to \infty$ hoặc $\tau \to \infty$, $\lambda \to 0$ và ước lượng MAP hội tụ trở lại MLE.

<!--en:d960c3de-->
::: {.slide title="Tiên nghiệm Beta, số đếm giả và tái tham số hóa"}

<!--en:3f4ee11a-->
[Tiên nghiệm liên hợp và tính đồng biến]{.kicker}

<!--en:d4ff8d2c-->
Nhân hàm hợp lý đồng xu $\theta^{n_H}(1-\theta)^{n_T}$ với tiên nghiệm liên hợp $\mathrm{Beta}(a,b)$ có mật độ $\propto \theta^{a-1}(1-\theta)^{b-1}$ thu được phân phối hậu nghiệm $\mathrm{Beta}(n_H + a,\, n_T + b)$ có mật độ $\propto \theta^{n_H+a-1}(1-\theta)^{n_T+b-1}$:

<!--en:4ea2cc29-->
- **Làm trơn cộng một là trung bình hậu nghiệm:** Dưới tiên nghiệm phẳng $\mathrm{Beta}(1,1)$, trung bình hậu nghiệm là quy tắc nối tiếp Laplace $\frac{n_H+1}{n+2}$, trong khi ước lượng MAP với tiên nghiệm phẳng vẫn là MLE thô $\frac{n_H}{n}$ (muốn MAP đạt $\frac{n_H+1}{n+2}$ phải dùng $\mathrm{Beta}(2,2)$).

<!--en:51a8ff31-->
- **MAP không bất biến qua phép tái tham số hóa:** Qua phép đổi biến $\eta = g(\theta)$, mật độ hậu nghiệm nhân thêm thừa số Jacobi $\lvert d\theta / d\eta\rvert$. Tiên nghiệm phẳng $\mathrm{Beta}(1,1)$ theo $\theta$ biến thành mật độ logistic $e^{-\eta}/(1+e^{-\eta})^2$ theo log-odds $\eta = \log\frac{\theta}{1-\theta}$, làm dịch ước lượng MAP của $9/13$ sang $10/15 = 2/3$.

<!--en:422904c8-->
- **MLE có tính đồng biến:** Vì hàm hợp lý không nhân thừa số Jacobi nên MLE của $g(\theta)$ luôn bằng $g(\hat{\theta}_{\mathrm{MLE}})$.

<!--en:219d94cd-->
::: {.slide title="Kiểm tra khái niệm: hợp lý cực đại, thông tin Fisher và MAP"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:a02997fc-->
1. **Tính cỡ mẫu từ độ cong Fisher:** Một đồng xu ra $9$ mặt ngửa trong $13$ lần tung ($\hat{\theta} \approx 0.69$). Cần bao nhiêu lần tung để thu hẹp khoảng tin cậy $95\%$ là $\hat{\theta} \pm 1.96/\sqrt{nI(\hat{\theta})}$ xuống bán độ rộng $\pm 0.05$?

<!--en:4bfd5378-->
2. **Ba ước lượng sau chuỗi $\mathrm{HHH}$:** Với $3$ mặt ngửa trong $3$ lần tung, MLE, ước lượng MAP dưới $\mathrm{Beta}(2,2)$ và trung bình hậu nghiệm dưới $\mathrm{Beta}(1,1)$ lần lượt bằng bao nhiêu?

<!--en:8cc4f300-->
3. **Thông tin Fisher khi đặt sai mô hình:** Giả sử ta khớp mô hình Poisson ($\operatorname{Var}(X) = \lambda$) vào dữ liệu đếm quá phân tán có trung bình thực $m = 4$ và phương sai $m + m^2/\alpha = 12$ ($\alpha = 2$). Công thức $(nI)^{-1}$ đánh giá thấp $\operatorname{Var}(\hat{\lambda}_{\mathrm{MLE}})$ đi bao nhiêu lần?

<!--en:557b98b6-->
**Đáp án:**

<!--en:a0a2d9b2-->
1. Giải $1.96\sqrt{0.69(0.31)/n} = 0.05$ cho $n = \frac{1.96^2 \cdot 0.2139}{0.05^2} \approx 329$ lần tung – cần lượng dữ liệu gấp khoảng $25\times$ để thu hẹp thanh sai số đi $5\times$.

<!--en:e6e2f15a-->
2. $\hat{\theta}_{\mathrm{MLE}} = 1$; $\hat{\theta}_{\mathrm{MAP}} = \frac{3+2-1}{3+2+2-2} = \frac{4}{5}$; và $\mathbb{E}[\theta \mid X] = \frac{3+1}{3+1+1} = \frac{4}{5}$ (quy tắc nối tiếp Laplace).

<!--en:d96ad901-->
3. MLE của Poisson là $\bar{X}$ có phương sai thực $12/n$, trong khi thông tin Fisher của Poisson $I = 1/\lambda$ dự đoán $4/n$ – đánh giá thấp phương sai thực theo hệ số $1 + m/\alpha = 3$ (được hiệu chỉnh bởi phương sai kẹp giữa $B/A^2$).

<!--en:1d771dd2-->
::: {.slide title="Tóm tắt: hợp lý cực đại, thông tin Fisher và MAP"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:f932efc8-->
| Khái niệm | Biểu thức toán học | Vai trò trong thống kê và học sâu |

<!--en:a9205731-->
| **Hàm âm log hợp lý** | $\ell(\boldsymbol{\theta}) = -\sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta})$ | Ngăn tràn dưới; biến tích xác suất thành mất mát cộng tính theo minibatch |

<!--en:9993fdb3-->
| **Phân rã entropy–KL** | $\frac{1}{n}\ell(\boldsymbol{\theta}) = H(\hat{p}_{\mathrm{data}}) + D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}})$ | MLE cực tiểu hóa phân kỳ KL xuôi phía trên mức sàn entropy dữ liệu |

<!--en:94f674c7-->
| **Nhiễu $\to$ mất mát huấn luyện** | $\mathcal{N}(\hat{y}, \sigma^2) \to \mathrm{MSE}$; $\mathrm{Laplace}(\hat{y}, s) \to \mathrm{MAE}$ | Lựa chọn hàm mất mát mã hóa giả định về độ nặng đuôi phần dư mục tiêu |

<!--en:700ebf4b-->
| **Hàm điểm và thông tin Fisher** | $I(\boldsymbol{\theta}) = \operatorname{Var}[s] = -\mathbb{E}[\nabla^2 \log p(x \mid \boldsymbol{\theta})]$ | Gắn kết dao động của gradient với độ cong kỳ vọng của lòng chảo mất mát |

<!--en:dc4aaa96-->
| **Tiệm cận chuẩn và CRLB** | $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star) \xrightarrow{d} \mathcal{N}\bigl(\mathbf{0}, I(\boldsymbol{\theta}^\star)^{-1}\bigr)$ | MLE đạt cận dưới phương sai Cramér–Rao khi $n \to \infty$ |

<!--en:21953d12-->
| **Ước lượng MAP** | $\operatorname{argmin}_{\boldsymbol{\theta}} [\ell(\boldsymbol{\theta}) - \log p(\boldsymbol{\theta})]$ | Tiên nghiệm Gauss cho suy giảm trọng số $L_2$ ($\lambda = \frac{\sigma^2}{n\tau^2}$); Beta cộng thêm số đếm giả |
