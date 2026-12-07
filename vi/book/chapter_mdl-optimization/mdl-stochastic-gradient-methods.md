<!--en:124938d3-->
# Phương pháp gradient ngẫu nhiên

<!--en:68dc6425-->
Huấn luyện mạng nơ-ron hầu như không bao giờ dùng gradient chính xác của hàm mất mát. Thay vì duyệt qua toàn bộ tập dữ liệu cho mỗi lần cập nhật, mỗi bước chỉ tính gradient trên một minibatch ngẫu nhiên gồm vài trăm mẫu. Mọi mục trước đây đều giả thiết gradient chính xác, nơi độ cong quyết định số bước lặp và tính lồi biến mọi điểm dừng thành điểm cực tiểu toàn cục. Gradient trên minibatch vẫn chỉ đúng hướng theo trung bình nhưng mang nhiễu, và nhiễu đó chuyển câu hỏi trọng tâm của tối ưu hóa từ việc cần bao nhiêu bước lặp sang việc thuật toán có thể tiến gần điểm cực tiểu đến mức nào. Mục này tìm hiểu cái giá của nhiễu gradient và cách vượt qua nó.

<!--en:106f3fd0-->
Ngay cả hàm mất mát đơn giản nhất cũng bộc lộ rõ cái giá này. Xét $f(x) = \tfrac12 x^2$ có điểm cực tiểu tại $0$, và giả sử ta cộng nhiễu độc lập có phương sai đơn vị vào mọi gradient trong khi giữ cỡ bước không đổi $\eta = 0.1$. Nếu dùng gradient chính xác, mỗi bước sẽ co $x$ đi một phần mười, kéo điểm lặp tiến sát $0$ tùy ý. Khi gradient có nhiễu, điểm lặp không bao giờ lắng xuống: trung bình bình phương của nó hội tụ về $0.1/1.9 \approx 0.053$, nghĩa là nó luôn lang thang cách điểm cực tiểu khoảng $0.23$ dù ta chạy bao nhiêu bước đi nữa. Ba đại lượng quyết định hàm mất mát có thể hạ thấp tới đâu: cường độ nhiễu, cỡ bước và số bước lặp mà ngân sách tính toán cho phép.

<!--en:aad476a7-->
Chúng ta bắt đầu bằng cách định lượng nhiễu của gradient minibatch. Trên hàm mục tiêu bậc hai, tiếp đó ta tính ngưỡng dừng của cỡ bước cố định và số bước cần thiết để chạm tới ngưỡng đó. Kế tiếp, ta chỉ ra cách các lịch giảm dần cỡ bước xóa bỏ sự đình trệ này và hằng số trong lịch $1/k$ phải thỏa mãn điều kiện gì, trước khi chặn sai số mà cỡ bước hằng được tinh chỉnh theo ngân sách cố định đạt được trên cả hàm mất mát lồi lẫn không lồi. Cuối cùng, ta trình bày cách triệt tiêu nhiễu trên tập huấn luyện hữu hạn nhờ một gradient ảnh chụp được lưu lại. Có ba ý chính đáng ghi nhớ xuyên suốt mục này: sàn nhiễu tỷ lệ thuận với cỡ bước, lịch $1/k$ cần hằng số đủ lớn mới đạt tốc độ hội tụ tối ưu, và ngân sách cố định $K$ bước đòi hỏi cỡ bước tỷ lệ với $1/\sqrt{K}$. Tiểu mục cuối về giảm phương sai có thể bỏ qua trong lần đọc đầu tiên.

<!--en:b8c3634a-->
## Gradient minibatch

<!--en:3bf0eee5-->
### Chi phí của gradient toàn phần

<!--en:3712bc78-->
Một hàm mục tiêu huấn luyện điển hình lấy trung bình mất mát trên $n$ mẫu dữ liệu,

<!--en:ee182e18-->
trong đó $f_i$ là mất mát trên mẫu thứ $i$ và $\mathbf{x} \in \mathbb{R}^d$ chứa các tham số mô hình. Vì gradient $\nabla f = \tfrac1n \sum_i \nabla f_i$ cũng là một trung bình cộng, việc tính nó phải chạm tới toàn bộ $n$ mẫu. Khi $n = 10^9$, chỉ riêng một bước hạ gradient đã đòi hỏi một lượt duyệt trọn tập dữ liệu, trong khi hạ gradient thường cần tới hàng nghìn bước. Ngay trên ví dụ xuyên suốt chương $\tfrac12(x_1^2 + 1000\,x_2^2)$ với hai độ cong chênh nhau $1000$ lần, cỡ bước cố định tối ưu cũng cần khoảng $7{,}000$ bước lặp để co sai số đi một triệu lần (:numref:`sec_mdl-gradient-based-optimization`). **Hạ gradient ngẫu nhiên** (SGD) tránh chi phí này bằng cách thay trung bình toàn phần bằng trung bình trên một **minibatch** ngẫu nhiên $\mathcal{B}$ gồm $b$ chỉ số,

<!--en:74d18f65-->
Mỗi bước giờ chỉ xét $b$ mẫu thay vì $n$: một minibatch cỡ $b = 256$ trích từ $10^9$ mẫu rẻ hơn khoảng bốn triệu lần so với một lượt duyệt toàn phần. Xuyên suốt mục này, $k$ đánh chỉ số các bước tối ưu và cỡ bước $\eta_k$ có thể thay đổi theo $k$. Để phục vụ phân tích, ở mỗi bước ta lấy mới một minibatch có $b$ chỉ số độc lập và phân phối đều trên $\{1, \ldots, n\}$ (lấy mẫu có hoàn lại). Các vòng lặp huấn luyện thực tế thường xáo trộn tập dữ liệu rồi lấy mẫu không hoàn lại; cách làm này nhân phương sai gradient suy ra dưới đây với thừa số $(n-b)/(n-1)$, một hệ số rất gần một bất cứ khi nào $b \ll n$ (:numref:`sec_sgd`).

<!--en:9a7d8915-->
### Tính không chệch và quy luật $1/b$

<!--en:479aa5c1-->
Gradient minibatch chính xác đến mức nào? Hai đại lượng nắm bắt chất lượng của nó: kỳ vọng, cho biết trung bình nó có chỉ đúng hướng hay không, và bình phương khoảng cách trung bình tới gradient thật, mà ta gọi là *công suất nhiễu* (noise power). Công suất nhiễu này phụ thuộc vào mức độ phân tán của từng gradient mẫu riêng lẻ quanh trung bình của chúng, được đo bằng ma trận hiệp phương sai.

<!--en:7cd31abb-->
**Mệnh đề (gradient minibatch không chệch và có công suất nhiễu $\operatorname{tr}\boldsymbol{\Sigma}/b$).** *Cố định $\mathbf{x}$ và đặt*

<!--en:d2f03285-->
*là ma trận hiệp phương sai của gradient trên một mẫu đơn lẻ được rút ngẫu nhiên đều. Nếu $b$ chỉ số của $\mathcal{B}$ độc lập và phân phối đều trên $\{1, \ldots, n\}$, thì*

<!--en:646b3c13-->
**Chứng minh.** Với một chỉ số ngẫu nhiên đều $i$, ta có $\mathbb{E}[\nabla f_i(\mathbf{x})] = \tfrac1n \sum_i \nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x})$. Do đó mọi số hạng trong minibatch đều có kỳ vọng $\nabla f(\mathbf{x})$, kéo theo trung bình cộng của chúng cũng vậy. Vì $b$ chỉ số độc lập và mỗi số hạng có hiệp phương sai $\boldsymbol{\Sigma}$, tổng của chúng có hiệp phương sai $b\boldsymbol{\Sigma}$, và phép chia cho $b$ nhân hiệp phương sai với $1/b^2$ để cho ra $\boldsymbol{\Sigma}/b$. Cuối cùng, kỳ vọng bình phương chuẩn của mọi vector ngẫu nhiên có trung bình bằng không đúng bằng vết của ma trận hiệp phương sai của nó. $\blacksquare$

<!--en:b8659d9e-->
Trong quá trình tối ưu hóa, $\mathbf{x}$ là điểm lặp hiện tại $\mathbf{x}_k$ và minibatch được lấy độc lập với các bước trước đó, nên cả hai đẳng thức đều nghiệm đúng có điều kiện theo $\mathbf{x}_k$. Lưu ý rằng tính không chệch phụ thuộc vào việc lấy mẫu đều: nếu bộ lấy mẫu rút mẫu thứ $i$ với xác suất $p_i$, mỗi gradient phải được đánh trọng số lại bằng $1/(np_i)$ để giữ cho ước lượng không chệch.

<!--en:c887a8a8-->
Vì công suất nhiễu giảm theo $1/b$, biên độ căn trung bình bình phương của nhiễu chỉ giảm theo $1/\sqrt{b}$: muốn giảm nhiễu gradient đi mười lần, ta phải tăng số mẫu mỗi bước lên gấp trăm lần. Trong khi đó, tín hiệu gradient thật có bình phương chuẩn $\|\nabla f\|^2$ không phụ thuộc kích thước batch. Tín hiệu và nhiễu có công suất ngang nhau tại kích thước batch $b_{\textrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f\|^2$, đại lượng được gọi là *thang nhiễu gradient* (:numref:`sec_batch_size`); Bài tập :exref:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl` xây dựng phiên bản có trọng số độ cong của đại lượng này.

<!--en:2f5eeac2-->
Để hình dung độ lớn thực tế của nhiễu này trên dữ liệu cụ thể, ta dựng một bài toán hồi quy logistic nhỏ và sẽ tái sử dụng nó trong thí nghiệm cỡ bước ở phần sau. Bài toán gồm $n = 200$ mẫu $\mathbf{a}_i \in \mathbb{R}^5$ có đặc trưng tuân theo phân phối chuẩn tắc, nhãn $y_i \in \{-1, +1\}$ sinh từ mô hình logistic với trọng số thật $(1, -2, 1.5, 0, 2)$, cùng hàm mất mát có điều chuẩn

<!--en:dc84b34d-->
Số hạng phạt bậc hai làm cho $f$ lồi mạnh với $\mu \ge 0.1$. Gradient của mẫu thứ $i$ là $\nabla f_i(\mathbf{x}) = -y_i s_i \mathbf{a}_i + 0.1\,\mathbf{x}$, trong đó $s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$ là xác suất mà mô hình gán cho nhãn sai. Ô mã dưới đây sinh tập dữ liệu và định nghĩa hàm mất mát cùng một hàm phụ trợ vector hóa trả về toàn bộ $n$ gradient theo từng mẫu dưới dạng các hàng của một ma trận $n \times d$.

<!--en:d50682b6-->
Vì mệnh đề trên là đẳng thức chính xác, mô phỏng chủ yếu đóng vai trò kiểm tra nhanh và cho thấy thang độ thực tế của $\operatorname{tr}\boldsymbol{\Sigma}$ trên bài toán này. Dưới đây, ta tính trên $10{,}000$ minibatch ngẫu nhiên cho mỗi kích thước tại $\mathbf{x} = \mathbf{0}$ rồi đối chiếu sai số thực nghiệm với $\operatorname{tr}\boldsymbol{\Sigma}/b$.

<!--en:a4f13276-->
Công suất nhiễu một mẫu $\operatorname{tr}\boldsymbol{\Sigma}$ xấp xỉ $1.1$, và trên cả bốn kích thước batch, sai số đo được khớp sát $\operatorname{tr}\boldsymbol{\Sigma}/b$ trong phạm vi vài phần trăm dao động lấy mẫu. Đã nắm được nhiễu của một bước đơn lẻ, giờ ta có thể đặt câu hỏi lượng nhiễu ấy gây ra hiệu ứng gì xuyên suốt cả quá trình tối ưu hóa.

<!--en:349f11f8-->
### Sàn nhiễu

<!--en:f875d0eb-->
Nhiễu gradient tự triệt tiêu dần qua nhiều bước lặp, hay tích tụ lại? :numref:`sec_sgd` đã đo đám mây mà SGD dừng lại bên trong một thung lũng và suy ra bán kính của nó. Ở đây ta giải toàn bộ quỹ đạo dưới dạng đóng, qua đó biết thêm cần bao nhiêu bước để chạm tới đám mây ấy. Trường hợp đơn giản nhất đã chứa trọn cơ chế cốt lõi: một tọa độ đơn lẻ của hàm bậc hai, $f(x) = \tfrac12 \lambda x^2$ với độ cong $\lambda > 0$ và điểm cực tiểu tại $0$. Ta mô hình hóa gradient ngẫu nhiên bằng gradient thật $\lambda x_k$ cộng với nhiễu ngẫu nhiên $\xi_k$ có kỳ vọng bằng không khi biết $x_k$ và phương sai $\sigma^2$. Ở đây $\sigma^2$ đóng vai trò một phần tử đường chéo của $\boldsymbol{\Sigma}/b$, nên mọi đại lượng tỷ lệ với $\sigma^2$ đều co giãn theo $1/b$. Một bước SGD có dạng

<!--en:2d999506-->
Ở mỗi bước, phần tất định kéo điểm lặp về phía điểm cực tiểu theo hệ số $\rho$ hệt như hạ gradient chính xác, trong khi phần ngẫu nhiên giáng một cú hích $-\eta\xi_k$. Để theo dõi độ lớn của điểm lặp, ta xét mômen bậc hai $e_k = \mathbb{E}[x_k^2]$. Bình phương công thức cập nhật rồi lấy kỳ vọng, số hạng chéo $-2\rho\eta\,\mathbb{E}[x_k \xi_k]$ triệt tiêu vì $\xi_k$ có kỳ vọng bằng không khi biết $x_k$, chỉ còn lại

<!--en:4ee61622-->
Mỗi bước làm co mômen bậc hai theo hệ số $\rho^2$ đồng thời bơm thêm công suất nhiễu mới $\eta^2\sigma^2$. Hầu như mọi kết quả trong mục này đều đọc ra được từ hệ thức truy hồi duy nhất ấy. Một dãy truy hồi tuyến tính có số hạng tự do hằng được giải bằng cách tìm điểm bất động $V$, nơi $V = \rho^2 V + \eta^2\sigma^2$. Trừ phương trình điểm bất động khỏi hệ thức truy hồi cho thấy phần dư $e_k - V$ co đi theo $\rho^2$ sau mỗi bước, dẫn tới

<!--en:aea47cfe-->
với **sàn nhiễu** (noise floor)

<!--en:d78d590b-->
Sàn nhiễu tăng tuyến tính theo cỡ bước và phương sai nhiễu, đồng thời giảm tỷ lệ nghịch với độ cong. Cả hai công thức đều đòi hỏi $0 < \eta < 2/\lambda$, đúng bằng trần ổn định của hạ gradient chính xác trên hàm bậc hai; vượt quá ngưỡng này, mômen bậc hai phân kỳ ngay cả khi không có nhiễu.

<!--en:96613c93-->
Quỹ đạo tách bạch rõ thành hai pha. Thành phần quá độ $\rho^{2k}(e_0 - V)$ tắt dần theo cấp số nhân giống hệt hạ gradient tất định, trong khi sàn $V$ thuần túy là hệ quả của nhiễu. Khi còn ở xa điểm cực tiểu, thành phần quá độ chiếm ưu thế và SGD hành xử rất giống hạ gradient thông thường. Khi tiến lại gần điểm cực tiểu, lực kéo hướng tâm $\eta\lambda x$ yếu dần trong khi các cú hích ngẫu nhiên vẫn giữ nguyên phương sai $\eta^2\sigma^2$, cho tới khi hai vế cân bằng tại $e = V$. Từ đó trở đi điểm lặp không bao giờ hội tụ thêm nữa; thay vào đó, phân phối của nó dừng ở trạng thái ổn định trong một **quả cầu nhiễu** (noise ball) bao quanh điểm cực tiểu, có bán kính căn trung bình bình phương xấp xỉ $\sqrt{\eta\sigma^2/(2\lambda)}$, tỷ lệ với $\sqrt{\eta}$. :numref:`fig_mdl-opt-sgd-noise-ball` minh họa cả hai pha trên một mặt bát bậc hai hai chiều.

<!--en:b7a105de-->
![Hạ gradient và SGD cỡ bước cố định trên hàm $\tfrac12\|\mathbf{x}\|^2$ với $\eta=0.15$ cùng nhiễu gradient có độ lệch chuẩn $0.6$. Quỹ đạo toàn batch hội tụ thẳng về điểm cực tiểu, trong khi SGD đi xuống giống hạ gradient ở giai đoạn đầu rồi dao động bên trong một quả cầu nhiễu. Hai vòng tròn nét đứt đánh dấu quả cầu nhiễu ở cỡ bước hiện tại và ở một nửa cỡ bước đó; bán kính của chúng được vẽ bằng ba lần khoảng cách căn trung bình bình phương trên từng tọa độ $\sqrt{\eta\sigma^2/(2\lambda)}$ để bao trọn đám điểm phân tán, và chênh nhau hệ số $\sqrt{2}$.](../img/mdl-opt-sgd-noise-ball.svg)

<!--en:8766c256-->
Trong thực tế ta quan tâm tới mất mát kỳ vọng hơn là bình phương khoảng cách tham số. Vì $\mathbb{E} f(x_k) = \tfrac12 \lambda e_k$, sàn mất mát bằng

<!--en:cbc1ce30-->
Đáng ngạc nhiên là với cỡ bước nhỏ, độ cong $\lambda$ giản ước hoàn toàn: hướng phẳng hơn cho phép điểm lặp đi chệch xa hơn theo đúng hệ số mà độ phẳng của hàm chiết khấu bớt khỏi giá trị mất mát.

<!--en:016b8601-->
Trên hàm bậc hai $d$ chiều, các tọa độ chiếu theo hệ vector riêng của ma trận Hesse tách thành $d$ bản sao độc lập của hệ thức truy hồi vô hướng này, mỗi tọa độ mang trị riêng $\lambda_i$ và phương sai nhiễu $\sigma_i^2$ riêng. Do đó tổng sàn mất mát kỳ vọng bằng $\sum_i \eta\sigma_i^2/(2(2 - \eta\lambda_i))$. Vì các $\sigma_i^2$ là những phần tử đường chéo của $\boldsymbol{\Sigma}/b$ trong cơ sở riêng nên tổng của chúng bằng $\operatorname{tr}\boldsymbol{\Sigma}/b$. Bất cứ khi nào mọi $\eta\lambda_i \ll 1$, tổng sàn mất mát rút gọn về xấp xỉ $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$, chỉ phụ thuộc vào cỡ bước và kích thước batch thông qua tỷ số $\eta/b$. Vì vậy giảm một nửa cỡ bước hay tăng gấp đôi kích thước batch đều hạ sàn nhiễu xuống cùng một hệ số – đây chính là mối liên kết đứng sau các quy tắc co giãn tốc độ học cho batch lớn trong :numref:`sec_batch_size`.

<!--en:86ad2857-->
Một lượt chạy chạm tới sàn nhiễu nhanh đến mức nào? Lấy $\lambda = \sigma = 1$ như ví dụ mở đầu, nơi $\eta = 0.1$ tạo ra $V = 0.053$. Tăng cỡ bước lên $\eta = 0.3$ đẩy sàn lên $V = 0.176$ (cao hơn ba lần một chút, ứng với sàn mất mát $0.088$). Xuất phát từ $x_0 = 3$ ($e_0 = 9$), thành phần quá độ $e_k - V$ giảm xuống dưới một phần mười của $V$ sau $36$ bước tại $\eta = 0.1$ ($\rho^2 = 0.81$), so với chỉ $9$ bước tại $\eta = 0.3$ ($\rho^2 = 0.49$). Giảm cỡ bước xuống một phần ba giúp hạ sàn nhiễu xuống xấp xỉ một phần ba, nhưng đòi hỏi số bước gấp bốn lần để chạm tới sàn đó. Mọi phương pháp trong phần còn lại của mục này đều là những cách khác nhau để điều hướng sự đánh đổi giữa tốc độ và độ chính xác ấy.

<!--en:639cb270-->
Bây giờ quay lại ví dụ xuyên suốt chương $\tfrac12(x_1^2 + 1000\,x_2^2)$, mô hình hóa nhiễu trực tiếp bằng cách cộng nhiễu độc lập có trung bình bằng không và phương sai $\sigma^2 = 1$ vào từng tọa độ của gradient $(x_1, 1000\,x_2)$ ở mỗi bước. Hai tọa độ tuân theo truy hồi vô hướng với $\lambda_1 = 1$ và $\lambda_2 = 1000$. Đặt $\eta = 1/L = 10^{-3}$, bằng một nửa trần ổn định $2/1000$. Tọa độ cứng có $\rho_2 = 0$: chỉ một bước duy nhất đã xóa sạch phần quá độ, đưa nó thẳng xuống sàn $V_2 = 10^{-3}/1000 = 10^{-6}$. Tọa độ chậm có $\rho_1 = 0.999$ cùng sàn $V_1 = 10^{-3}/1.999 = 5.0 \times 10^{-4}$, và phần quá độ của nó mất $\log 1000/(-2\log 0.999) \approx 3{,}450$ bước mới co được một nghìn lần. Tổng sàn mất mát là $7.5 \times 10^{-4}$, chia thành $2.5 \times 10^{-4}$ từ tọa độ chậm và $5 \times 10^{-4}$ từ tọa độ cứng. Hãy để ý nghịch lý thú vị ở đây: tọa độ cứng mà hạ gradient khử xong chỉ sau một bước lại chiếm tới hai phần ba tổng sàn mất mát, bởi tại $\eta\lambda_2 = 1$ sàn mất mát của nó là $\eta\sigma^2/2$, cao gấp đôi giá trị bước nhỏ $\eta\sigma^2/4$. Điều kiện xấu làm chậm hướng phẳng, trong khi nhiễu lại đẩy mất mát tăng lên dọc theo cả hai hướng.

<!--en:253c1ab5-->
Công thức sàn dạng đóng vừa suy ra chỉ chính xác tuyệt đối cho hàm bậc hai chịu nhiễu cộng tính. Tiếp theo, ta kiểm tra xem quy luật "sàn nhiễu tỷ lệ thuận với $\eta$" có còn đúng trên hàm mất mát logistic phi bậc hai hay không, đồng thời xem các lịch giảm dần cỡ bước xuyên thủng sàn nhiễu ấy như thế nào.

<!--en:86123d71-->
## Giảm dần cỡ bước

<!--en:27d5de3d-->
### Điều kiện Robbins–Monro

<!--en:f15c05a1-->
Vì sàn nhiễu tỷ lệ tuyến tính với $\eta$, muốn thực sự chạm tới điểm cực tiểu ta buộc phải thu nhỏ dần cỡ bước về bằng không. Thế nhưng nếu thu nhỏ quá nhanh, điểm lặp sẽ khựng lại trước khi tới đích: với các gradient có cỡ đơn vị, tổng quãng đường đi được không thể vượt quá $\sum_k \eta_k$. Hai điều kiện kinh điển của :citet:`Robbins.Monro.1951` thâu tóm cả hai yêu cầu cùng lúc,

<!--en:4e2d00f5-->
Điều kiện thứ nhất bảo đảm điểm lặp có thể đi xa tùy ý khỏi điểm xuất phát, trong khi điều kiện thứ hai giữ cho tổng phương sai tích lũy do nhiễu bơm vào là $\sigma^2 \sum_k \eta_k^2$ luôn hữu hạn. Lịch $\eta_k = c/k$ thỏa mãn cả hai điều kiện, trái lại $\eta_k = c/\sqrt{k}$ và cỡ bước hằng chỉ thỏa mãn điều kiện đầu. Kết hợp với các gradient không chệch có phương sai tăng tối đa bậc hai theo khoảng cách tới điểm cực tiểu, hai điều kiện này bảo đảm SGD hội tụ về điểm cực tiểu của mọi hàm mất mát lồi mạnh :cite:`Robbins.Monro.1951,Bottou.Curtis.Nocedal.2018`.

<!--en:204d3a0c-->
Trên hàm bậc hai vô hướng của ta, sự hội tụ theo trung bình bình phương thực ra đòi hỏi ít hơn thế. Khai triển hệ thức truy hồi cho thấy $e_k \to 0$ bất cứ khi nào $\eta_k \to 0$ và $\sum_k \eta_k = \infty$ (với $\eta_k < 2/\lambda$); cụ thể, $\eta_k = c/\sqrt{k}$ dẫn tới $e_k \approx c\sigma^2/(2\lambda\sqrt{k})$, tức chỉ đơn giản bám theo sàn nhiễu tức thời của cỡ bước hiện tại. Điều kiện khả tổng bình phương mạnh hơn chính là giả thiết mà định lý tổng quát cần để bảo đảm hội tụ trên hầu khắp từng quỹ đạo mẫu riêng lẻ.

<!--en:6d72e248-->
Còn lại hai câu hỏi cho hàm mục tiêu phi bậc hai: liệu sàn nhiễu có còn tỷ lệ tuyến tính với $\eta$, và liệu lịch giảm dần có đẩy mất mát xuống thấp hơn sàn đó không? Để kiểm chứng trên bài toán hồi quy logistic, trước tiên ta tính giá trị tối ưu tham chiếu $f^\star$ bằng $4{,}000$ bước gradient toàn phần, sau đó định nghĩa vòng lặp SGD minibatch ghi lại độ lệch dưới tối ưu $f(\mathbf{x}_k) - f^\star$ ở mọi bước.

<!--en:4bd8e5d1-->
Nếu mô hình bậc hai là kim chỉ nam đáng tin cậy, việc giảm một nửa cỡ bước cố định phải cắt đôi khoảng cách dừng của SGD. Ta chạy $4{,}000$ bước với $b = 8$ sử dụng hai cỡ bước hằng $\eta = 0.8$ và $\eta = 0.4$, đặt cạnh lịch suy giảm $\eta_k = 80/(k + 100) = 0.8/(1 + k/100)$ cũng khởi đầu tại $0.8$. Ô mã in ra độ lệch trung bình trên $1{,}000$ bước cuối của từng lượt chạy, báo cáo tỷ số giữa chúng và vẽ đường trung bình trượt $100$ bước trên hệ trục log–log.

<!--en:b78def87-->
Cả hai lượt chạy cỡ bước cố định đều chững lại. Tại $\eta = 0.8$, độ lệch trung bình trên $1{,}000$ bước cuối dừng quanh mức $1$ đến $2 \times 10^{-2}$, và giảm một nửa cỡ bước cũng cắt độ lệch đó xuống xấp xỉ một nửa: qua nhiều lần chạy lặp lại, tỷ số dao động trong khoảng $1.7$ đến $2.8$, xoay quanh hệ số $2$ mà mô hình bậc hai dự đoán dù hàm mất mát logistic không phải bậc hai. Trong khi đó, lịch suy giảm kết thúc thấp hơn sàn $\eta = 0.8$ khoảng $20$ đến $90$ lần, và đường biểu diễn của nó trên đồ thị log–log vẫn tiếp tục đi xuống bất chấp dao động minibatch. Những bước lớn ban đầu giúp nó nhanh chóng vượt quãng đường xa tới vùng cực tiểu, còn những bước nhỏ về cuối thu hẹp dần quả cầu nhiễu.

<!--en:ae41e77f-->
### Hằng số trong lịch $1/k$

<!--en:2063355a-->
Lịch $\eta_k = c/(k + k_0)$ thỏa mãn cả hai điều kiện Robbins–Monro với mọi $c > 0$, trong đó độ dịch $k_0$ giữ cho những bước đầu tiên nằm an toàn dưới trần ổn định. Liệu mọi cách chọn $c$ đều đạt tốc độ $O(1/k)$? Mô hình bậc hai vô hướng với độ cong $\lambda = \mu$ cho câu trả lời chính xác. Viết $t = k + k_0$, hệ thức truy hồi mômen bậc hai trở thành

<!--en:13054f88-->
Ở đây lực co yếu dần theo $1/t$, còn công suất nhiễu bơm vào giảm theo $1/t^2$. Hiệu ứng nào thắng thế phụ thuộc quyết định vào $c$: nếu $c$ quá nhỏ, cỡ bước co lại nhanh hơn tốc độ điểm lặp kịp thu hẹp khoảng cách về điểm cực tiểu, khiến chính lịch giảm bước trở thành nút thắt cổ chai chứ không còn là nhiễu nữa.

<!--en:3f79e238-->
**Mệnh đề (hằng số của lịch $1/k$).** *Trên mô hình vô hướng có độ cong $\mu$ và dãy cỡ bước $\eta_k = c/(k + k_0)$, nếu $2c\mu > 1$ thì $k\, e_k \to A$, với*

<!--en:657a49ca-->
*Nếu $2c\mu < 1$, thì $e_k$ suy giảm theo $k^{-2c\mu}$, chậm hơn ngặt so với $1/k$, và ngay tại biên $2c\mu = 1$ nó suy giảm theo $\log k / k$. Với mọi $c > 0$, ta đều có $e_k \to 0$.*

<!--en:3bf90d9d-->
Ta lược bỏ chứng minh đầy đủ tại đây, chỉ tìm hằng số $A$ bằng cách cân bằng các số hạng bậc cao nhất và phác thảo trực quan hai chế độ còn lại; Bài tập :exref:`ex_mdl-gradient-based-optimization-one-over-k-constant` cung cấp phép chứng minh trọn vẹn bằng quy nạp phía trên ngưỡng và bằng khai triển truy hồi phía dưới ngưỡng.

<!--en:9ad4b89a-->
**Thiết lập hằng số.** Thử dạng tiệm cận $e_k \approx A/t$. Vế trái của hệ thức truy hồi là $A/(t+1) \approx A/t - A/t^2$. Ở vế phải, khai triển $(1 - c\mu/t)^2 \approx 1 - 2c\mu/t$ cho ta $A/t - 2c\mu A/t^2 + c^2\sigma^2/t^2$ sai khác các số hạng cỡ $t^{-3}$. Hai số hạng cỡ $1/t$ tự động khớp nhau, còn cân bằng hệ số của $1/t^2$ dẫn tới $-A = -2c\mu A + c^2\sigma^2$, hay $A(2c\mu - 1) = c^2\sigma^2$. Hãy để ý số hạng tinh tế ở vế trái: bước tiến từ $t$ sang $t+1$ đóng góp $-A/t^2$, có cùng bậc với số hạng co và tạo ra ngưỡng $2c\mu > 1$. Nếu bỏ qua độ dịch chỉ số đó, ta sẽ dự đoán sai thành $A = c\sigma^2/(2\mu)$ cho mọi $c > 0$.

<!--en:b3e3f3b7-->
**Phía dưới ngưỡng (giải thích trực quan).** Khi $2c\mu < 1$, tích lũy của các hệ số co ấn định tốc độ suy giảm cho cả sai số ban đầu lẫn nhiễu ở giai đoạn sớm. Vì $\log(1 - u) \approx -u$ và $\sum_{j \le t} 1/j \approx \log t$, tích các hệ số co có dáng điệu $\prod_{j}(1 - c\mu/(j + k_0))^2 \approx (k_0/t)^{2c\mu}$, giảm chậm hơn $1/t$. Tại biên $2c\mu = 1$, nhiễu bơm vào ở bước $j$ còn tồn lại tới bước $t$ với trọng số xấp xỉ $c^2\sigma^2/(jt)$, và lấy tổng theo $j$ làm xuất hiện thêm thừa số $\log k$.

<!--en:945084b5-->
Để thấy rõ độ nhạy qua con số, lấy $\mu = \sigma = 1$. Đặt $c = 1$ cho $A = 1$, và lặp hệ thức truy hồi từ $e_0 = 1$ với $k_0 = 10$ thu được $k\, e_k = 1.0001$ tại $k = 10^6$. Nhân đôi lên $c = 2$ chỉ làm tăng nhẹ hằng số lên $A = 4/3$. Ngược lại, tụt xuống dưới ngưỡng gây hậu quả nặng nề hơn nhiều: $c = 0.25$ chỉ đạt độ dốc log–log bằng $-0.50$ trên đoạn từ $k = 10^5$ đến $10^6$, và $c = 0.1$ chỉ còn độ dốc $-0.20$. Cực tiểu hóa $A$ theo $c$ cho hằng số tối ưu $c = 1/\mu$, tại đó $A = \sigma^2/\mu^2$ và $e_k \approx \sigma^2/(\mu^2 k)$. Đáng chú ý thay, việc lấy trung bình các điểm lặp của một lượt chạy cỡ bước hằng cũng đạt đúng hằng số tối ưu ấy mà không cần giảm cỡ bước chút nào (Bài tập :exref:`ex_mdl-stochastic-gradient-methods-iterate-averaging`). Ngưỡng sắc nét tại $c = 1/(2\mu)$ khiến các lịch $1/k$ rất mong manh trong thực tế: độ cong nhỏ nhất $\mu$ hiếm khi biết trước, và ước lượng thấp $c$ sẽ làm hỏng chính bậc tốc độ hội tụ. Sự mong manh này là một lý do lớn khiến các lịch tốc độ học thực dụng đều suy giảm chậm hơn $1/k$.

<!--en:8887ac2d-->
Trên ví dụ xuyên suốt chương $\tfrac12(x_1^2 + 1000\,x_2^2)$, độ dịch $k_0$ còn gây ra khó khăn thứ hai. Tính ổn định ngay bước đầu tiên đòi hỏi $c/k_0 < 2/L$, hay $k_0 > cL/2$. Do đó, chọn hằng số tối ưu $c = 1/\mu = 1$ cho tọa độ chậm buộc $k_0 > 500$. Với $k_0 = 1000$ và $\mathbf{x}_0 = (1, 1)$, sau $k = 10^4$ bước thành phần quá độ của tọa độ chậm vẫn giữ lại tỷ lệ $(k_0/(k + k_0))^2 \approx 0.008$ sai số ban đầu, để lại mất mát kỳ vọng ở mức $4.2 \times 10^{-3}$, tệ hơn gấp năm lần so với sàn cỡ bước hằng $7.5 \times 10^{-4}$. Những bước khởi đầu nhỏ bé mà tọa độ cứng áp đặt đã bỏ đói tọa độ chậm, và số điều kiện lại tái xuất bên trong $k_0$.

<!--en:e50c62a9-->
### Hình dạng các lịch tốc độ học dưới truy hồi chính xác

<!--en:03db2ab2-->
Huấn luyện hiện đại hiếm khi dùng suy giảm $1/k$; thay vào đó, người làm thực hành ưa chuộng suy giảm cosin và lịch khởi động–ổn định–suy giảm mà :numref:`sec_scheduler` so sánh trên mạng nơ-ron. Dù không có định lý tổng quát nào xếp hạng các lịch ấy trên mạng sâu, mô hình bậc hai của ta cho phép tính chính xác mất mát kỳ vọng của *bất kỳ* lịch nào mà không cần lấy mẫu hay chịu nhiễu ngẫu nhiên. Vì phép thiết lập truy hồi mômen bậc hai ở trên đúng theo từng bước ngay cả khi $\eta_k$ thay đổi, ta chỉ đơn giản có

<!--en:83ba5d3f-->
Lặp công thức cập nhật này tính ra đường cong mất mát kỳ vọng chính xác trên ngân sách $K$ bước chỉ bằng $K$ phép nhân. Ta so sánh bốn hình dạng lịch trên cùng ngân sách $K$, được minh họa trong :numref:`fig_mdl-opt-schedule-zoo`: cỡ bước hằng $\eta_0$; lịch $1/k$ dạng $c/(k + k_0)$ với $c = \eta_0 k_0$ để cũng xuất phát tại $\eta_0$; **suy giảm cosin** (cosine decay) :cite:`Loshchilov.Hutter.2016`; và **khởi động–ổn định–suy giảm** (warmup–stable–decay, viết tắt là WSD) :cite:`Hu.Tu.Han.ea.2024`, giữ $\eta_0$ không đổi trong $80\%$ ngân sách đầu rồi giảm tuyến tính về không:

<!--en:f4b96de3-->
Cả lịch cosin lẫn WSD đều bắt đầu tại $\eta_0$ và kết thúc ở không, nhưng cosin giảm liên tục suốt quá trình chạy trong khi WSD trì hoãn toàn bộ pha giảm tới một phần năm cuối cùng. Ta lược bỏ đoạn dốc khởi động ngắn ban đầu (được bàn trong :numref:`subsec_mdl-schedules-warmup`) vì mô hình bậc hai vốn đã ổn định tại $\eta_0$ ngay từ bước không. WSD được ưa chuộng trong tiền huấn luyện quy mô lớn vì một lý do vận hành: bất kỳ điểm lưu nào trên đoạn phẳng cỡ bước hằng cũng có thể rẽ nhánh sang pha suy giảm tới bất kỳ chân trời bước nào tùy chọn, nên không cần chốt cứng tổng ngân sách từ đầu. Mô hình bậc hai ở đây chỉ đánh giá mất mát kỳ vọng cuối cùng chứ không đo tính linh hoạt đó.

<!--en:f6b32a42-->
![Các hình dạng lịch tốc độ học trên cùng một ngân sách $K$: bước hằng, suy giảm $1/k$ (ghi nhãn $c/k$), cosin và khởi động–ổn định–suy giảm (WSD), mỗi lịch đều có đoạn khởi động tuyến tính ngắn phía trước được lược bỏ trong phép tính bên dưới. Hình vẽ biểu diễn các dãy cỡ bước; mất mát kỳ vọng mà mỗi lịch tạo ra trên mô hình bậc hai được tính ở phần tiếp theo.](../img/mdl-opt-schedule-zoo.svg)

<!--en:0f81b771-->
Lịch nào trong bốn lịch trên đạt mất mát cuối thấp nhất? Rất đáng thử đoán trước khi chạy con số. Ô mã dưới đây lặp công thức truy hồi chính xác với $\lambda = \sigma = 1$, $K = 2000$, $\eta_0 = 0.3$, $x_0 = 3$ và $k_0 = 50$ cho lịch $1/k$, in ra mất mát kỳ vọng tại mốc $80\%$ ngân sách và tại điểm kết thúc trước khi vẽ đồ thị $\mathbb{E} f(x_k)$.

<!--en:bdf5ba8a-->
Vì công thức truy hồi là tất định nên các con số thu được giống hệt nhau ở mọi lần chạy. Cỡ bước hằng tiến vào phạm vi một phần mười quanh sàn mất mát $0.0882$ ngay từ bước $9$ rồi nằm yên ở đó. Lịch WSD *chính là* lượt chạy bước hằng cho tới khi pha suy giảm bắt đầu, nên ở mốc $80\%$ ngân sách nó nằm trên đúng cùng mặt sàn ấy; $400$ bước cuối sau đó kéo mất mát tụt xuống $14.4$ lần, còn $6.1 \times 10^{-3}$, đóng góp toàn bộ mức cải thiện của nó. Suy giảm cosin và suy giảm $1/k$ về đích sát nhau tại $1.7 \times 10^{-3}$ và $1.9 \times 10^{-3}$, thấp hơn WSD khoảng ba đến bốn lần.

<!--en:774ed9a5-->
Điểm cuối của lịch $1/k$ khớp rất sát với mệnh đề của ta: ở đây $c = 0.3 \cdot 50 = 15$, cho $A = 225/29 \approx 7.8$ và $\mathbb{E} f(x_K) \approx \tfrac12 A/(K + k_0) = 1.9 \times 10^{-3}$. Cần nhớ rằng thứ hạng này chỉ chính xác cho bộ tham số bậc hai đang xét và không nhất thiết chuyển nguyên sang mạng nơ-ron. Riêng trên hàm bậc hai, việc giữ đoạn phẳng bước hằng không cải thiện mất mát cuối: kéo dài pha suy giảm của WSD làm giảm đơn điệu mất mát cuối cùng, đạt tới $2.7 \times 10^{-3}$ khi giảm tuyến tính trên toàn bộ lượt chạy.

<!--en:70947fb4-->
## Tốc độ hội tụ với ngân sách cố định

<!--en:0b9296e6-->
Lịch giảm dần cỡ bước được thiết kế cho một lượt chạy kéo dài vô thời hạn. Tuy nhiên, trong thực tế ta thường biết trước ngân sách tính toán $K$, làm câu hỏi đổi thành: nên chọn cỡ bước hằng bằng bao nhiêu cho $K$ bước, và nó bảo đảm độ chính xác tới mức nào? Khi không có tính lồi mạnh, không còn hệ số co cấp số nhân cũng như không còn sàn nhiễu dạng đóng chính xác, nên ta chứng minh các cận trên thay vì quỹ đạo chính xác. Cả hai cận dưới đây đều có chung cấu trúc hai số hạng: một số hạng quá độ giảm theo $1/(\eta K)$ cộng với một số hạng nhiễu tăng theo $\eta$. Cân bằng hai số hạng dẫn tới việc chọn $\eta \propto 1/\sqrt{K}$, như minh họa trong :numref:`fig_mdl-opt-budget-tradeoff`.

<!--en:c3535668-->
![Cận hai số hạng $D^2/(2\eta K)+\eta G^2/2$ của :eqref:`eq_mdl-opt-convex-averaged` vẽ theo cỡ bước $\eta$ ứng với $D=G=1$ và hai mức ngân sách. Phần quá độ giảm theo $\eta$ trong khi sàn nhiễu tăng theo nó; tổng của chúng đạt cực tiểu $DG/\sqrt{K}$ tại $\eta^\star=D/(G\sqrt{K})$, nên ngân sách lớn gấp $100\times$ giúp hạ cả cỡ bước tối ưu lẫn cận sai số xuống $10\times$.](../img/mdl-opt-budget-tradeoff.svg)

<!--en:fb89b6ef-->
### Điểm lặp trung bình trên hàm mất mát lồi

<!--en:2242c28f-->
Cận đầu tiên không đòi hỏi gì ngoài tính lồi, được áp dụng thông qua bất đẳng thức dưới gradient trong :numref:`sec_mdl-convexity`: $f(\mathbf{y}) \ge f(\mathbf{x}) + \mathbf{s}^\top(\mathbf{y} - \mathbf{x})$ với mọi $\mathbf{y}$ và mọi dưới gradient $\mathbf{s} \in \partial f(\mathbf{x})$ (rút gọn về $\nabla f(\mathbf{x})$ tại mọi nơi $f$ khả vi).

<!--en:f2105440-->
**Mệnh đề (SGD trên hàm mất mát lồi, điểm lặp trung bình).** *Giả sử $f$ lồi, có điểm cực tiểu $\mathbf{x}^\star$ và giá trị tối ưu $f^\star = f(\mathbf{x}^\star)$. Chạy $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$ từ điểm đầu thỏa mãn $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$, trong đó mỗi gradient ngẫu nhiên thỏa mãn $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] \in \partial f(\mathbf{x}_k)$ và $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$. Khi đó điểm lặp trung bình $\bar{\mathbf{x}}_K = \frac1K \sum_{k=0}^{K-1} \mathbf{x}_k$ thỏa mãn*

<!--en:eb25d4cd-->
*và việc chọn $\eta = D/(G\sqrt{K})$ cho ta $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le DG/\sqrt{K}$.*

<!--en:d5458c98-->
**Chứng minh.** Ta theo dõi bình phương khoảng cách tới điểm cực tiểu. Khai triển một bước cập nhật cho ta

<!--en:9145b8b2-->
Bây giờ lấy kỳ vọng có điều kiện theo $\mathbf{x}_k$. Đặt $\mathbf{s}_k = \mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k]$, số hạng chéo trở thành $-2\eta\, \mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star)$. Theo bất đẳng thức dưới gradient tại $\mathbf{y} = \mathbf{x}^\star$, ta có $\mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star) \ge f(\mathbf{x}_k) - f^\star$. Toàn bộ lập luận xoay quanh bước này: bất cứ khi nào độ lệch mất mát còn lớn, gradient đều hướng cùng chiều với độ dời khỏi $\mathbf{x}^\star$ và kéo điểm lặp lại gần hơn. Chặn số hạng cuối bằng $\eta^2 G^2$, lấy kỳ vọng toàn phần và đặt $r_k = \mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$, ta thu được

<!--en:8ce85456-->
Lấy tổng theo $k = 0, \ldots, K-1$ giúp rút gọn dây chuyền các khoảng cách, và vì $r_0 - r_K \le r_0 \le D^2$ nên ta có $2\eta \sum_{k<K} \mathbb{E}[f(\mathbf{x}_k) - f^\star] \le D^2 + K\eta^2 G^2$. Chia hai vế cho $2\eta K$ rồi áp dụng bất đẳng thức Jensen cho hàm lồi $f$, tức $f(\bar{\mathbf{x}}_K) \le \frac1K \sum_{k<K} f(\mathbf{x}_k)$, ta suy ra :eqref:`eq_mdl-opt-convex-averaged`. Hai số hạng bằng nhau tại $\eta = D/(G\sqrt{K})$, khi mỗi số hạng đều bằng $DG/(2\sqrt{K})$. $\blacksquare$

<!--en:fb34963d-->
Ý nghĩa của hai số hạng rất minh bạch: $D^2/(2\eta K)$ là chi phí quá độ để đi hết khoảng cách $D$ trong $K$ bước cỡ $\eta$, còn $\eta G^2/2$ là sàn nhiễu bơm thêm ở mỗi bước. Đáng chú ý là phép chứng minh hoàn toàn không cần tính trơn, nên cận này vẫn đúng ngay cả với các hàm mất mát không trơn có điểm gãy góc như mất mát bản lề (hinge loss). Nhân ngân sách lên $100$ lần giúp giảm cả cỡ bước tối ưu lẫn sai số đảm bảo đi $10$ lần. Tốc độ $O(1/\sqrt{K})$ này không thể cải thiện thêm trong trường hợp xấu nhất: trên lớp bài toán của mệnh đề, không thuật toán nào chỉ quan sát các gradient ngẫu nhiên không chệch với $\mathbb{E}\|\mathbf{g}\|^2 \le G^2$ có thể bảo đảm tốt hơn một hằng số nhân với $DG/\sqrt{K}$ :cite:`Nemirovski.Yudin.1983`.

<!--en:3cdda828-->
Bổ sung thêm tính lồi mạnh sẽ làm quy luật hội tụ thay đổi hẳn. Trên hàm bậc hai vô hướng, cỡ bước hằng tối ưu cho ngân sách $K$ đạt $e_K = \Theta(\log K / K)$, bởi tính lồi mạnh ép phần quá độ co nhanh theo cấp số nhân $\rho^{2K}$ thay vì giảm đại số theo $1/(\eta K)$.

<!--en:77f44c7c-->
Có hai điểm lưu ý cần ghi nhớ. Thứ nhất, mệnh đề trên chặn *điểm lặp trung bình* $\bar{\mathbf{x}}_K$; điểm lặp cuối cùng chỉ tuân theo một cận yếu hơn, và nếu xét điểm lặp cuối cùng trên ngân sách đã biết thì lịch tối ưu trong trường hợp xấu nhất là giảm tuyến tính về không :cite:`Defazio.Cutkosky.Mehta.ea.2023`. Thứ hai, giả thiết $\mathbb{E}\|\mathbf{g}_k\|^2 \le G^2$ loại trừ các hàm mất mát có gradient không bị chặn chẳng hạn hàm bậc hai trên toàn không gian $\mathbb{R}^d$, dù nó vẫn thỏa mãn với các hàm mất mát Lipschitz có đặc trưng bị chặn (như hồi quy logistic không điều chuẩn) hoặc bất cứ khi nào các điểm lặp luôn nằm gọn trong một tập bị chặn. Vì là cận cho trường hợp xấu nhất, nó cũng có thể khá dè dặt trên những bài toán hiền hòa: trên bài toán hồi quy logistic giới hạn trong một hình cầu, cận này ước lượng cao hơn độ lệch thật khoảng một bậc độ lớn.

<!--en:08ae0cc9-->
### Điểm lặp ngẫu nhiên trên hàm mất mát không lồi

<!--en:3e6e76c0-->
Mạng nơ-ron đặt ta trước hàm mất mát không lồi *và* gradient nhiễu cùng một lúc, trong khi các kết quả từ đầu bài tới giờ mới giải quyết từng khó khăn một. Với hàm $f$ có gradient liên tục $L$-Lipschitz (tức hàm trơn $L$), mặt mất mát ở mọi nơi đều nằm bên dưới một parabol tiếp tuyến có độ cong $L$:

<!--en:509f5529-->
Khi dùng gradient chính xác và $\eta = 1/L$, cận trên bậc hai này dẫn tới $\min_{k<K}\|\nabla f(\mathbf{x}_k)\|^2 \le 2L\Delta/K$ mà không cần bất kỳ giả thiết lồi nào, trong đó $f^\star$ là một cận dưới của $f$ và $\Delta = f(\mathbf{x}_0) - f^\star$ (:numref:`sec_mdl-gradient-based-optimization`). Khi dùng gradient nhiễu trên hàm bậc hai, cỡ bước hằng lại kẹt trên sàn nhiễu. Định lý của :citet:`Ghadimi.Lan.2013` kết hợp cả hai mảnh ghép đó. Ta mô hình hóa mỗi bước SGD dưới dạng $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$, trong đó gradient ngẫu nhiên thỏa mãn

<!--en:21b82625-->
Diễn đạt bằng lời, gradient ngẫu nhiên là ước lượng không chệch và có công suất nhiễu bị chặn đều bởi $\sigma^2$. Theo :eqref:`eq_mdl-opt-variance`, gradient minibatch thỏa mãn cả hai giả thiết với $\sigma^2 = \sup_{\mathbf{x}} \operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x})/b$, miễn là supremum đó hữu hạn. Đại lượng này hữu hạn đối với mô hình $\tanh$ bị chặn bên dưới, nhưng lại vô hạn với bài toán bình phương tối thiểu trên toàn $\mathbb{R}^d$, nơi nhiễu gradient phình lên theo khoảng cách tới điểm cực tiểu.

<!--en:05131c66-->
**Mệnh đề (SGD tìm được điểm dừng xấp xỉ).** *Giả sử $f$ là hàm $L$-trơn và bị chặn dưới bởi $f^\star$, đặt $\Delta = f(\mathbf{x}_0) - f^\star$, và chạy SGD với các gradient ngẫu nhiên thỏa mãn :eqref:`eq_mdl-opt-sgd-oracle` cùng cỡ bước hằng $\eta \le 1/L$. Khi đó*

<!--en:987691d9-->
*và việc chọn $\eta = \min\bigl(1/L,\ \sqrt{2\Delta/(L\sigma^2 K)}\bigr)$ bảo đảm rằng với chỉ số $R$ được rút ngẫu nhiên đều từ $\{0, \ldots, K-1\}$ độc lập với lượt chạy,*

<!--en:1c68af5a-->
**Chứng minh.** Áp dụng cận trên của tính $L$-trơn cho bước cập nhật thực tế $\mathbf{y} - \mathbf{x} = -\eta\, \mathbf{g}_k$:

<!--en:1835e6e4-->
Lấy kỳ vọng có điều kiện theo $\mathbf{x}_k$ đạt được hai điều cùng lúc: tính không chệch biến số hạng giữa thành $-\eta\,\|\nabla f(\mathbf{x}_k)\|^2$, và khai triển phương sai tách số hạng bậc hai thành tín hiệu cộng nhiễu, $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] = \|\nabla f(\mathbf{x}_k)\|^2 + \mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$. Gom các số hạng lại cho ta

<!--en:e9dbe493-->
Đây chính là bổ đề giảm quen thuộc cộng thêm lượng phạt phương sai $\tfrac12 L\eta^2\sigma^2$ ở mỗi bước. Bất cứ khi nào $\eta \le 1/L$, ta đều có $1 - \tfrac{L\eta}{2} \ge \tfrac12$. Lấy kỳ vọng toàn phần rồi cộng theo $k = 0, \ldots, K-1$, hiệu các giá trị mất mát rút gọn dây chuyền thành $\mathbb{E}[f(\mathbf{x}_K)] - f(\mathbf{x}_0) \ge -\Delta$; chia cả hai vế cho $\eta K/2$ ta thu được :eqref:`eq_mdl-opt-ghadimi-lan`. Vế trái đúng bằng $\mathbb{E}[\|\nabla f(\mathbf{x}_R)\|^2]$ ứng với chỉ số ngẫu nhiên đều $R$. Cuối cùng, với cỡ bước cân bằng có hai trường hợp. Nếu $\sqrt{2\Delta/(L\sigma^2 K)} \le 1/L$, hai số hạng trong :eqref:`eq_mdl-opt-ghadimi-lan` bằng nhau và mỗi số hạng bằng $\sigma\sqrt{2L\Delta/K}$. Ngược lại thì $\eta = 1/L$ và $\sigma^2 < 2L\Delta/K$, nên cận trên bằng $2L\Delta/K + \sigma^2 \le 2L\Delta/K + \sigma\sqrt{2L\Delta/K}$. Cả hai trường hợp đều bị chặn bởi :eqref:`eq_mdl-opt-ghadimi-lan-balanced`. $\blacksquare$

<!--en:29cba9ab-->
Khi $\sigma = 0$, số hạng thứ hai biến mất và ta thu lại tốc độ tất định $2L\Delta/K$. Khi có nhiễu và ngân sách đủ lớn để $K > 2L\Delta/\sigma^2$ (kéo theo $\eta < 1/L$), số hạng nhiễu chiếm ưu thế và chỉ giảm theo $K^{-1/2}$. Chẳng hạn với $L = \Delta = \sigma = 1$ và $K = 10^4$, cỡ bước cân bằng là $\eta \approx 0.014$ và cận trên có giá trị $2 \times 10^{-4} + 0.028$: số hạng nhiễu lớn gấp $140$ lần số hạng tất định. Cũng lưu ý rằng cận này kiểm soát *bình phương* chuẩn gradient: nhân ngân sách lên $100$ lần chỉ giảm $\mathbb{E}\|\nabla f\|^2$ đi $10$ lần, nghĩa là muốn co bản thân chuẩn gradient đi $10$ lần thì cần số bước nhiều gấp $10^4$ lần. Nếu ước lượng gradient bị chệch, một tích vô hướng phụ còn sót lại sau phép chứng minh và cộng thêm một sàn hằng không bao giờ triệt tiêu theo $K$ (Bài tập :exref:`ex_mdl-stochastic-gradient-methods-biased-estimators`).

<!--en:a36a82af-->
Vì sao định lý lại trả về một điểm lặp *ngẫu nhiên* $\mathbf{x}_R$ thay vì điểm lặp tốt nhất? Khi có gradient chính xác, ta quan sát được $\|\nabla f(\mathbf{x}_k)\|$ ở mọi bước nên chỉ việc chọn điểm lặp có chuẩn gradient nhỏ nhất. Khi dùng gradient ngẫu nhiên, chuẩn gradient thật bị ẩn khuất khỏi thuật toán; rút ngẫu nhiên đều một chỉ số $R$ là quy tắc khả thi khi lập trình, và trung bình theo thời gian trong :eqref:`eq_mdl-opt-ghadimi-lan` chính là kỳ vọng bình phương chuẩn gradient tại điểm đó.

<!--en:0bbf68e5-->
So với trường hợp lồi, có hai điểm thay đổi: ta chặn bình phương chuẩn gradient thay vì độ lệch mất mát, và đánh giá tại một điểm lặp ngẫu nhiên thay vì điểm trung bình. Khi không có tính lồi, gradient nhỏ là điều duy nhất một phương pháp bậc nhất có thể chứng nhận, bởi điểm dừng không nhất thiết là điểm cực tiểu toàn cục. Giống như cận lồi, tốc độ $K^{-1/2}$ này là tối ưu trong trường hợp xấu nhất cho mọi phương pháp chỉ được truy cập các gradient ngẫu nhiên thỏa mãn :eqref:`eq_mdl-opt-sgd-oracle` :cite:`Arjevani.Carmon.Duchi.ea.2023`.

<!--en:54e7bbe8-->
### Tốc độ hội tụ trên một nơ-ron $\tanh$ đơn lẻ

<!--en:26448d82-->
Vì mệnh đề trên là một cận trên, thực nghiệm không thể chứng minh tốc độ ấy chặt, mà chỉ kiểm tra xem các lượt chạy thực tế ứng xử thế nào so với trần $K^{-1/2}$. Dưới đây, ta đo cả đại lượng tại điểm lặp ngẫu nhiên lẫn điểm lặp tốt nhất trên một bài toán không lồi nhỏ: khớp một nơ-ron $\tanh$ duy nhất theo bình phương tối thiểu cho $n = 64$ mẫu có nhiễu trong không gian năm chiều:

<!--en:24085b56-->
Mỗi hàm thành phần đều trơn và bị chặn, nhưng không hàm nào lồi vì $\tanh$ bão hòa thành các vùng phẳng khi đối số có độ lớn lớn. Ô mã dưới đây tạo dữ liệu và định nghĩa hàm phụ trợ vector hóa tính gradient toàn phần chính xác cho cả một batch vector tham số, mỗi hàng của `X` ứng với một vector.

<!--en:83c756c9-->
Ta chạy SGD một mẫu cho các mức ngân sách $K \in \{125, 500, 2000, 8000\}$ theo đúng quy luật co giãn của định lý $\eta = 0.5/\sqrt{K}$, thực thi song song $20$ lượt chạy độc lập trên các hàng của `X`. Với mỗi ngân sách, ô mã ghi lại cả trung bình của $\|\nabla f(\mathbf{x}_k)\|^2$ suốt lượt chạy (thước đo điểm lặp ngẫu nhiên) lẫn giá trị nhỏ nhất của nó (điểm lặp tốt nhất), in ra độ dốc log–log theo $K$ và vẽ đường cong điểm lặp ngẫu nhiên cạnh đường dốc tham chiếu $-1/2$.

<!--en:c2182db9-->
Khi ngân sách tăng gấp $64$ lần, thước đo điểm lặp ngẫu nhiên giảm khoảng $12$ lần (thường nằm giữa $9$ và $16$ qua các lần chạy), ứng với độ dốc log–log gần $-0.6$. Độ dốc này dốc hơn đôi chút so với cận trên $-1/2$ của định lý, đúng như kỳ vọng. Điểm lặp tốt nhất giảm nhanh hơn hẳn, với độ dốc quanh $-1$ hoặc dốc hơn, nhưng như đã lưu ý ở trên, một thuật toán chỉ nhìn thấy các gradient nhiễu không có cách nào nhận diện được điểm lặp ấy.

<!--en:57adbd24-->
## Giảm phương sai

<!--en:50a04b06-->
### Biến kiểm soát

<!--en:44a8c81e-->
Giảm dần cỡ bước loại bỏ sàn nhiễu bằng cách thu nhỏ $\eta$, nhưng đổi lại tốc độ tiến triển bị kéo chậm xuống bậc đại số. Khi hàm mục tiêu là một tổng *hữu hạn* trên $n$ mẫu, có lựa chọn thứ hai: trực tiếp khử chính nhiễu gradient. Tại điểm cực tiểu $\mathbf{x}^\star$, gradient toàn phần bằng không, song từng gradient mẫu $\nabla f_i(\mathbf{x}^\star)$ nói chung vẫn khác không, và chính những gradient thành phần khác không ấy là nguồn nhiễu mà cỡ bước hằng liên tục bơm vào.

<!--en:4502628c-->
Có một chế độ quan trọng hoàn toàn không cần can thiệp. Nếu mô hình nội suy tập huấn luyện (khớp chính xác từng mẫu với mất mát bằng không), thì mọi $\nabla f_i(\mathbf{x}^\star)$ đều triệt tiêu tại điểm cực tiểu, và SGD cỡ bước hằng trên hàm mục tiêu lồi mạnh hội tụ tuyến tính không hề có sàn nhiễu (Bài tập :exref:`ex_mdl-stochastic-gradient-methods-interpolation`). Các mạng nơ-ron lớn thường nội suy tập huấn luyện của chúng, góp phần lý giải vì sao SGD cỡ bước hằng hoạt động tốt hơn rất nhiều so với dự đoán của mô hình sàn nhiễu cộng tính.

<!--en:ed1bdd42-->
Khi các gradient thành phần không triệt tiêu tại $\mathbf{x}^\star$, ta phải khử trực tiếp phương sai của chúng. Một thủ thuật Monte Carlo kinh điển thực hiện điều này: từ ước lượng nhiễu $\nabla f_i(\mathbf{x})$, trừ đi một biến ngẫu nhiên có tương quan mà ta biết kỳ vọng chính xác, rồi cộng trả lại kỳ vọng đó. Lượng hiệu chỉnh như vậy được gọi là **biến kiểm soát** (control variate); ta sẽ gặp lại nó dưới dạng đường cơ sở của gradient chính sách (:numref:`sec_baselines`). Trên một tổng hữu hạn, biến kiểm soát tự nhiên chính là gradient $\nabla f_i(\tilde{\mathbf{x}})$ của cùng mẫu dữ liệu đó tính tại một điểm ảnh chụp đã lưu $\tilde{\mathbf{x}}$, có trung bình trên mọi $i$ đúng bằng gradient toàn phần $\nabla f(\tilde{\mathbf{x}})$ chỉ cần tính một lần mỗi lượt duyệt tập dữ liệu. Cách này dẫn tới ước lượng **SVRG** (gradient giảm phương sai ngẫu nhiên) :cite:`Johnson.Zhang.2013`,

<!--en:006d52a0-->
Nói bằng lời, SVRG xuất phát từ gradient toàn phần chính xác tại điểm ảnh chụp rồi điều chỉnh nó theo mức thay đổi gradient của một mẫu đơn lẻ giữa $\tilde{\mathbf{x}}$ và $\mathbf{x}$. Với chỉ số $i$ rút ngẫu nhiên đều, ước lượng này vẫn không chệch,

<!--en:f2883d79-->
trong khi phương sai của nó co dần về không khi điểm lặp và điểm ảnh chụp cùng hội tụ.

<!--en:5381b9e7-->
**Mệnh đề (phương sai SVRG bị chặn bởi khoảng cách tới điểm ảnh chụp).** *Nếu mỗi hàm thành phần $f_i$ có gradient liên tục $L_i$-Lipschitz và $L_{\max} = \max_i L_i$, thì với chỉ số $i$ rút ngẫu nhiên đều,*

<!--en:5a05afbe-->
**Chứng minh.** Vế trái là phương sai của vector ngẫu nhiên $\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}})$, vốn có kỳ vọng $\nabla f(\mathbf{x}) - \nabla f(\tilde{\mathbf{x}})$. Vì phương sai của mọi vector ngẫu nhiên không vượt quá mômen bậc hai của nó nên bất đẳng thức đầu tiên suy ra ngay lập tức. Áp dụng cận $L_i$-Lipschitz cho từng số hạng trong mômen bậc hai sẽ cho bất đẳng thức thứ hai. $\blacksquare$

<!--en:7fa77dc6-->
Vì công suất nhiễu bị chặn bởi một bội số của $\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$, nó tự động tiêu biến khi cả $\mathbf{x}$ lẫn $\tilde{\mathbf{x}}$ tiến về $\mathbf{x}^\star$, xóa bỏ sàn nhiễu ngay cả khi giữ cỡ bước không đổi. Về trực giác, việc tính gradient trên cùng một mẫu tại hai điểm gần nhau sinh ra hai vector chứa phần nhiễu gần như hệt nhau; phép lấy hiệu triệt tiêu phần nhiễu chung đó mà vẫn giữ lại lượng thay đổi thực sự nhỏ của gradient.

<!--en:3214065c-->
### SVRG và SAGA

<!--en:3c760daa-->
Để giữ cho cận :eqref:`eq_mdl-opt-svrg-variance` tiếp tục co nhỏ, điểm ảnh chụp phải định kỳ đuổi kịp điểm lặp; nhưng nếu bước nào cũng tính lại gradient toàn phần thì chẳng còn ý nghĩa gì của tối ưu hóa ngẫu nhiên nữa. SVRG hóa giải mâu thuẫn này bằng cách chạy theo từng epoch. Ở đầu mỗi epoch, thuật toán lưu điểm lặp hiện tại làm ảnh chụp $\tilde{\mathbf{x}}$ và tính gradient toàn phần $\nabla f(\tilde{\mathbf{x}})$. Sau đó nó thực hiện $m$ bước cập nhật vòng trong $\mathbf{x} \leftarrow \mathbf{x} - \eta\, \tilde{\mathbf{g}}_i(\mathbf{x})$ với các chỉ số ngẫu nhiên mới, rồi lấy điểm lặp cuối vòng trong làm ảnh chụp kế tiếp. Như vậy mỗi epoch tốn $n + 2m$ lượt tính gradient mẫu. :citet:`Johnson.Zhang.2013` (Định lý 1) chứng minh rằng nếu mọi $f_i$ đều lồi và có gradient $L_{\max}$-Lipschitz, $f$ lồi mạnh hệ số $\mu$, $\eta < 1/(4L_{\max})$, đồng thời $m$ đủ lớn để hệ số co sau mỗi epoch nhỏ hơn một, thì độ lệch dưới tối ưu kỳ vọng $\mathbb{E}[f(\tilde{\mathbf{x}})] - f^\star$ giảm theo cấp số nhân theo số epoch. (Định lý chọn ngẫu nhiên một điểm lặp vòng trong làm ảnh chụp tiếp theo; bản lập trình của ta lấy điểm lặp cuối cùng, cho hành vi tương đương trong thực tế.)

<!--en:6153c599-->
Ta thử nghiệm SVRG trên hồi quy ridge, một bài toán tổng hữu hạn lồi mạnh có $f_i(\mathbf{x}) = \tfrac12(\mathbf{a}_i^\top\mathbf{x} - y_i)^2 + \tfrac{0.1}{2}\|\mathbf{x}\|^2$, gồm $n = 300$ mẫu và $d = 12$ tham số. Điểm cực tiểu chính xác của bài toán là nghiệm phương trình chuẩn, và mỗi gradient thành phần liên tục $L_i$-Lipschitz với $L_i = \|\mathbf{a}_i\|^2 + 0.1$. Ô mã dưới đây sinh dữ liệu, định nghĩa gradient thành phần cùng gradient toàn phần, đồng thời in ra $L_{\max}$ kèm trần cỡ bước lý thuyết $1/(4L_{\max})$.

<!--en:99ec77a2-->
Qua các lần sinh dữ liệu ngẫu nhiên, $L_{\max}$ thường nằm giữa $25$ và $40$, đặt trần cỡ bước của định lý $1/(4L_{\max})$ vào khoảng $0.006$ đến $0.01$.

<!--en:d800ba14-->
Tiếp theo, ta so sánh SVRG ($m = n$) với SGD một mẫu ở cùng cỡ bước hằng $\eta = 0.02$ (lớn hơn gấp đôi cận của định lý) trong $12$ epoch, mỗi epoch tốn $3n$ lượt tính gradient mẫu. Ta cũng kiểm nghiệm luôn công thức sàn bậc hai đã thiết lập trước đó cho SGD: độ lệch mất mát ở trạng thái dừng của nó phải bằng tổng của $\eta\sigma_i^2/(2(2 - \eta\lambda_i))$ lấy trên các vector riêng của ma trận Hesse, với $\sigma_i^2$ là phương sai của các gradient mẫu tại $\mathbf{x}^\star$ chiếu dọc theo vector riêng thứ $i$.

<!--en:8c40b589-->
SGD hạ rất nhanh lúc đầu rồi đi ngang ở mức vài lần $10^{-2}$, ngay đúng vị trí công thức sàn nhiễu dự đoán. Qua nhiều lần chạy, mặt phẳng dừng đo được nằm trong khoảng thấp hơn $10\%$ đến cao hơn $40\%$ so với dự đoán, thường nhỉnh hơn một chút vì công thức chỉ tính phương sai gradient tại $\mathbf{x}^\star$ trong khi các gradient mẫu phân tán rộng hơn đôi chút khi ở xa điểm cực tiểu. SVRG khởi đầu chậm hơn nhưng về đích vượt xa. Sau epoch đầu tiên (vốn chỉ đi $n$ bước vòng trong neo quanh điểm xuất phát), độ lệch của nó vẫn lớn hơn SGD. Tuy nhiên, từ epoch $2$ trở đi, sai số co lại xấp xỉ tám lần sau mỗi epoch (dao động từ năm đến mười ba lần tùy lượt chạy), chạm mức $10^{-13}$ đến $10^{-8}$ ở epoch $12$. Đáng chú ý là thuật toán đạt tốc độ hội tụ tuyến tính này ngay tại cỡ bước cao hơn gấp đôi giới hạn của định lý, chứng tỏ điều kiện cỡ bước lý thuyết chỉ là điều kiện đủ chứ không phải điều kiện cần. Hãy ghi nhớ ba giả thiết đứng sau thắng lợi này: tổng hữu hạn, được phép duyệt nhiều lượt qua dữ liệu và tính lồi mạnh để có tốc độ tuyến tính. Trên dữ liệu luồng trực tuyến nơi mỗi mẫu chỉ xuất hiện đúng một lần, không tồn tại tổng hữu hạn nào để chụp ảnh lưu lại.

<!--en:25b7e2e5-->
**SAGA** :cite:`Defazio.Bach.Lacoste-Julien.2014` tránh hẳn các lượt duyệt toàn phần định kỳ bằng cách thay ảnh chụp bằng một bảng $\mathbf{t}_1, \ldots, \mathbf{t}_n$ lưu gradient gần nhất đã tính cho từng mẫu. Ở mỗi bước, thuật toán lập ước lượng $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n\sum_j \mathbf{t}_j$ rồi ghi đè $\mathbf{t}_i$ bằng $\nabla f_i(\mathbf{x})$. SAGA chỉ tính đúng một gradient mẫu mới mỗi bước, đổi lại phải lưu trữ $n \times d$ con số (hoặc chỉ một số vô hướng cho mỗi mẫu đối với các mô hình tuyến tính tổng quát; xem Bài tập :exref:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`).

<!--en:41a6b8c6-->
Đáng tiếc là trên các mạng nơ-ron sâu, cả SVRG lẫn SAGA đều chưa mang lại lợi ích nhất quán: biến kiểm soát nhanh chóng trở nên lỗi thời khi cảnh quan mất mát biến đổi gấp gáp hoặc khi tăng cường dữ liệu làm nhiễu từng mẫu ở mỗi lượt duyệt. Trong khi đó, một hạn chế thứ hai vẫn đi theo ta suốt từ bài toán thung lũng có điều kiện xấu: mọi phương pháp trong mục này đều áp một cỡ bước toàn cục duy nhất cho tất cả các tọa độ, buộc hướng cứng nhất của ví dụ xuyên suốt phải khóa trần $\eta$ ở mức $2/1000$. Trong mục tiếp theo, ta gỡ bỏ nút thắt ấy bằng cách để từng tọa độ tự thích nghi cỡ bước riêng dựa trên các gradient mà nó đã quan sát.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:c8f63e5d-->
Gradient minibatch kích thước $b$ là ước lượng không chệch của $\nabla f$ với công suất nhiễu $\operatorname{tr}\boldsymbol{\Sigma}/b$. Trên hàm bậc hai, cỡ bước cố định $\eta$ kéo mômen bậc hai của từng tọa độ giảm theo cấp số nhân với hệ số $(1 - \eta\lambda)^2$ xuống sàn nhiễu $\eta\sigma^2/(\lambda(2 - \eta\lambda))$, và các sàn mất mát theo từng tọa độ $\eta\sigma^2/(2(2 - \eta\lambda))$ cộng gộp qua tất cả các chiều. Vì sàn nhiễu tăng tuyến tính theo $\eta$ trong khi thành phần quá độ co nhanh hơn ở $\eta$ lớn, không cỡ bước hằng nào chạm tới điểm cực tiểu, và mọi kỹ thuật trong mục này đều xoay quanh việc điều tiết sự đánh đổi đó. Lịch Robbins–Monro xóa bỏ sàn nhiễu, trong đó $\eta_k = c/k$ chỉ đạt tốc độ $O(1/k)$ khi $c > 1/(2\mu)$. Trên ngân sách cố định $K$ bước, cỡ bước hằng $\eta \propto 1/\sqrt{K}$ bảo đảm cận $DG/\sqrt{K}$ cho điểm lặp trung bình trên hàm mất mát lồi và $O(\sigma\sqrt{L\Delta/K})$ cho kỳ vọng bình phương chuẩn gradient tại điểm lặp ngẫu nhiên trên hàm mất mát không lồi trơn. Cuối cùng, với hàm mục tiêu dạng tổng hữu hạn, biến kiểm soát SVRG giữ tính không chệch với phương sai không vượt quá $L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$, cho phép cỡ bước cố định hội tụ tuyến tính trên các bài toán lồi mạnh.

<!--en:2294243a-->
## Bài tập

<!--en:00e82327-->
1. [code] **Thang nhiễu và kích thước batch tới hạn.** ● Một bước minibatch hạ hàm mất mát được bao nhiêu, và mức cải thiện đó phụ thuộc vào $b$ thế nào? Đặt $\mathbf{g} = \nabla f(\mathbf{x})$ và $\mathbf{H} = \nabla^2 f(\mathbf{x})$, rồi xấp xỉ hàm mất mát sau bước $\mathbf{x} - \eta\,\hat{\mathbf{g}}_b$ của :eqref:`eq_mdl-opt-minibatch` bằng khai triển Taylor bậc hai quanh $\mathbf{x}$. Phép phân tích dưới đây đi theo :citet:`McCandlish.Kaplan.Amodei.ea.2018`.
    1. Hãy dùng ma trận hiệp phương sai $\boldsymbol{\Sigma}/b$ của $\hat{\mathbf{g}}_b$ đã thiết lập trong chứng minh của :eqref:`eq_mdl-opt-variance` để chỉ ra rằng kỳ vọng mất mát sau một bước đạt cực tiểu tại $\eta_{\textrm{opt}}(b) = \eta_{\max} / (1 + B_{\textrm{noise}}/b)$, với mức giảm kỳ vọng $\Delta_{\max} / (1 + B_{\textrm{noise}}/b)$, trong đó

       $$
       \eta_{\max} = \frac{\|\mathbf{g}\|^2}{\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       \Delta_{\max} = \frac{\|\mathbf{g}\|^4}{2\,\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       B_{\textrm{noise}} = \frac{\operatorname{tr}(\mathbf{H} \boldsymbol{\Sigma})}{\mathbf{g}^\top \mathbf{H} \mathbf{g}}.
       $$

    1. Quy tắc co giãn tuyến tính của :citet:`Goyal.Dollar.Girshick.ea.2017` nhân $\eta$ theo cùng hệ số với $b$. Với những kích thước batch nào quy tắc này suy ra từ $\eta_{\textrm{opt}}(b)$? Việc tăng thêm kích thước batch mang lại lợi ích gì trên mỗi bước một khi $b \gg B_{\textrm{noise}}$?
    1. Khi $\mathbf{H}$ tỷ lệ với ma trận đơn vị, $B_{\textrm{noise}}$ rút gọn về $B_{\textrm{simple}} = \operatorname{tr}\boldsymbol{\Sigma} / \|\mathbf{g}\|^2$, tức thang nhiễu gradient $b_{\textrm{noise}}$ trong bài học. Hãy tính $B_{\textrm{simple}}$ và $B_{\textrm{noise}}$ cho bài toán hồi quy logistic của mục này tại $\mathbf{x} = \mathbf{0}$ cũng như sau $5$, $10$ và $20$ bước gradient toàn phần với $\eta = 0.5$, sử dụng `example_grads` và ma trận Hesse $\mathbf{H}(\mathbf{x}) = \frac1n \sum_i s_i(1 - s_i)\,\mathbf{a}_i \mathbf{a}_i^\top + 0.1\,\mathbf{I}$ với $s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$. Thang nhiễu thay đổi thế nào khi các điểm lặp tiến gần điểm tối ưu? Xem $B_{\textrm{noise}}$ là kích thước batch tới hạn phân tách hai chế độ ở ý (b), kích thước batch nên thay đổi ra sao dọc theo một quá trình huấn luyện?
   :exlabel:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl`

<!--en:a4e9acd2-->
1. [code] **Hằng số trong lịch $1/k$.** ●● Bài học đã tìm hằng số $A$ của :eqref:`eq_mdl-opt-one-over-k-constant` theo bậc trội. Bài tập này chứng minh chặt chẽ kết quả đó và áp dụng nó vào ví dụ xuyên suốt chương.
    1. Đặt $t = k + k_0$ và giả sử $u_{k+1} \le (1 - a/t)\, u_k + q/t^2$ với mọi $k \ge 0$, trong đó $a > 1$, $q > 0$, $u_k \ge 0$ và $k_0 \ge a$. Hãy chứng minh bằng quy nạp rằng $u_k \le \nu/(k + k_0)$ với $\nu = \max\{q/(a - 1),\ k_0 u_0\}$. (Gợi ý: $1 - a/t \ge 0$ và $1/t - 1/t^2 \le 1/(t + 1)$.)
    1. Hãy áp dụng bổ đề trên cho hệ thức truy hồi $e_{k+1} = (1 - c\mu/t)^2 e_k + c^2\sigma^2/t^2$. Chứng minh rằng $(1 - c\mu/t)^2 \le 1 - (2c\mu - (c\mu)^2/k_0)/t$ với mọi $t \ge k_0$, từ đó suy ra mọi $2c\mu > 1$ đều cho $e_k = O(1/k)$ một khi $k_0$ đủ lớn. Hãy xác định $a$ và $q$, rồi chứng minh $q/(a - 1) \to A$ khi $k_0 \to \infty$.
    1. Với $2c\mu < 1$, hãy chứng minh $e_k = \Theta(k^{-2c\mu})$ dựa vào tích $\prod_{j<k}(1 - c\mu/(j + k_0))^2$ cùng tổng nhiễu sau khi khai triển truy hồi.
    1. Hãy lặp hệ thức truy hồi với $\mu = \sigma = 1$, $k_0 = 10$ và $e_0 = 1$ tới $k = 10^6$ cho $c \in \{0.1, 0.25, 0.5, 1, 2\}$. Báo cáo độ dốc log–log trên đoạn từ $k = 10^5$ đến $10^6$ và giá trị của $k\, e_k$ tại $10^6$. Lựa chọn nào gây thiệt hại nặng hơn: chọn hằng số lớn gấp đôi điểm cực tiểu của $A$, hay bằng một nửa giá trị đó?
    1. Trên ví dụ xuyên suốt $\tfrac12(x_1^2 + 1000\,x_2^2)$ với nhiễu phương sai đơn vị trên mỗi tọa độ, tính ổn định ngay bước đầu tiên buộc $c/k_0 < 2/1000$. Lấy $c = 1/\mu = 1$, $k_0 = 1000$, $\mathbf{x}_0 = (1, 1)$ và $K = 10^4$. Hãy tính mất mát kỳ vọng bằng truy hồi hai tọa độ (kết quả xấp xỉ $4.2 \times 10^{-3}$) rồi so sánh với cỡ bước hằng $\eta = 10^{-3}$ ($7.5 \times 10^{-4}$) và với suy giảm cosin xuất phát từ cùng $\eta_0$ ($1.0 \times 10^{-4}$). Tọa độ nào bị lịch suy giảm $1/k$ bỏ đói, và vì sao số điều kiện lại tái xuất trong $k_0$?
   :exlabel:`ex_mdl-gradient-based-optimization-one-over-k-constant`

<!--en:113e341b-->
1. [code] **Vòng lặp trong của SVRG và SAGA.** Hãy sử dụng dữ liệu hồi quy ridge cùng các hàm `component_grad`, `full_grad_sum` và `objective` của mục này với ngân sách $36n = 10{,}800$ lượt tính gradient mẫu, tức ngân sách tương ứng với $12$ epoch được báo cáo trong ô mã SVRG. Đo mỗi lượt chạy bằng số lần tính gradient cần thiết để kéo độ lệch xuống dưới $10^{-10}$, kiểm tra mỗi epoch một lần.
    1. Cho vòng lặp trong chạy $m$ bước để mỗi epoch tốn $n + 2m$ lượt tính, rồi thay đổi $m \in \{10, 30, 75, 300, 1200\}$ tại $\eta \in \{0.01, 0.02\}$. Giá trị $m$ nào tốt nhất ở từng cỡ bước? Hãy giải thích sự đánh đổi giữa việc khấu hao chi phí tính gradient ảnh chụp và việc để biến kiểm soát bị lỗi thời, cũng như vì sao giá trị $m$ tối ưu lại dịch chuyển theo $\eta$.
    1. Hãy lập trình SAGA: duy trì một bảng lưu gradient gần nhất của mọi mẫu, được điền ban đầu tại $\mathbf{x}_0$ với chi phí $n$ lượt tính, và dùng $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n \sum_j \mathbf{t}_j$ làm ước lượng, trong đó $\mathbf{t}_i$ là dòng bảng của mẫu thứ $i$. So sánh SAGA với lượt chạy SVRG tốt nhất ở cả hai cỡ bước. Bảng này lưu bao nhiêu con số đối với bài toán hiện tại, và chỉ cần bao nhiêu con số nếu bạn chỉ lưu giá trị vô hướng $\mathbf{a}_i^\top\mathbf{x} - y_i$ cho mỗi mẫu?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`

<!--en:2fa32718-->
1. **Ước lượng gradient chệch.** ● Giữ nguyên cận phương sai của :eqref:`eq_mdl-opt-sgd-oracle` (nay đo quanh kỳ vọng có điều kiện), nhưng thay tính không chệch bằng $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k$ với $\|\boldsymbol{\delta}_k\| \le \delta$.
    1. Hãy làm lại phép chứng minh của :eqref:`eq_mdl-opt-ghadimi-lan` với $\eta \le 1/L$ và chỉ ra rằng

       $$\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\left[\|\nabla f(\mathbf{x}_k)\|^2\right] \;\le\; \frac{2\Delta}{\eta K} + L\eta\sigma^2 + \delta^2.$$

       Hãy áp dụng $L\eta \le 1$ lên số hạng $\tfrac{L\eta^2}{2}\|\nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k\|^2$ trước khi khai triển bình phương.
    1. Hãy chứng minh rằng không thể bỏ được số hạng $\delta^2$: chỉ ra một hàm một biến $f$ cùng một độ chệch hằng sao cho SGD với $\sigma = 0$ hội tụ tới điểm có $|f'|^2 = \delta^2$.
    1. Một minibatch đơn lẻ rút ngẫu nhiên đều không hoàn lại vẫn là ước lượng không chệch của gradient toàn phần. Những ước lượng nào dưới đây bị chệch theo nghĩa đang xét: gradient mẫu tại một bước của phương pháp xáo trộn lại ngẫu nhiên (:numref:`sec_sgd`), vốn thăm mỗi mẫu đúng một lần mỗi epoch theo thứ tự ngẫu nhiên mới; một gradient ngẫu nhiên bị gọt về chuẩn tối đa cố định; gradient tính tại điểm lặp cách đó $\tau$ bước về trước như trong huấn luyện bất đồng bộ?
   :exlabel:`ex_mdl-stochastic-gradient-methods-biased-estimators`

<!--en:e19e5fb3-->
1. [code] **Lấy trung bình điểm lặp.** ● :citet:`Polyak.Juditsky.1992` chứng minh rằng lấy trung bình các điểm lặp của một lượt chạy giảm chậm hoặc giữ bước hằng đạt tới hằng số tiệm cận tốt nhất có thể. Xét mô hình vô hướng với cỡ bước hằng $\eta \in (0, 2/\lambda)$, khởi đầu ngay trong phân phối dừng của nó.
    1. Hãy chứng minh rằng $\textrm{Cov}(x_j, x_k) = V\rho^{|j - k|}$.
    1. Hãy chứng minh rằng trung bình $\bar{x}_K = \frac1K \sum_{k<K} x_k$ thỏa mãn $\mathbb{E}[\bar{x}_K^2] = \frac{V}{K}\cdot\frac{1 + \rho}{1 - \rho} - O(K^{-2})$, và $V(1 + \rho)/(1 - \rho) = \sigma^2/\lambda^2$ với mọi $\eta$ như vậy: ở bậc trội, điểm lặp trung bình không phụ thuộc vào cỡ bước.
    1. Hãy kiểm tra bằng mô phỏng với $K = 2000$ và $4{,}000$ lượt chạy tại $\eta = 0.3$ và $\eta = 0.1$, với $\lambda = \sigma = 1$. Bạn sẽ thấy $\mathbb{E}[\bar{x}_K^2] \approx 5 \times 10^{-4}$ ở cả hai trường hợp, đối lập với sàn điểm lặp cuối là $0.18$ và $0.053$.
    1. Nếu xuất phát từ $x_0 = 3$, trung bình cộng vẫn còn nhớ phần quá độ ban đầu. Hãy chỉ ra rằng đóng góp của phần quá độ vào $\mathbb{E}[\bar{x}_K^2]$ xấp xỉ $(x_0/(\eta\lambda K))^2$, từ đó xác định khi nào chỉ lấy trung bình trên nửa sau của lượt chạy sẽ tốt hơn.
    1. Hãy so sánh với lịch $1/k$ tốt nhất có hằng số $A = \sigma^2/\mu^2$. Mỗi con đường trong hai cách tiếp cận để đạt tốc độ $\sigma^2/(\mu^2 K)$ đòi hỏi điều kiện gì?
   :exlabel:`ex_mdl-stochastic-gradient-methods-iterate-averaging`

<!--en:7e4cfcab-->
1. [code] **Nội suy và hội tụ tuyến tính.** ●● Giả sử mỗi $f_i$ đều lồi và có gradient $L_i$-Lipschitz, $f$ lồi mạnh hệ số $\mu$, đồng thời mọi $f_i$ đều đạt cực tiểu tại cùng một điểm $\mathbf{x}^\star$, giống như khi mô hình khớp chính xác toàn bộ các mẫu huấn luyện. Phép phân tích dưới đây đi theo :citet:`Vaswani.Bach.Schmidt.2019`.
    1. Hãy chứng minh rằng $\mathbb{E}_i\|\nabla f_i(\mathbf{x})\|^2 \le 2L_{\max}(f(\mathbf{x}) - f^\star)$. (Gợi ý: một hàm lồi trơn $L$ ký hiệu $h$ đạt cực tiểu tại $\mathbf{x}^\star$ luôn thỏa mãn $\|\nabla h(\mathbf{x})\|^2 \le 2L(h(\mathbf{x}) - h(\mathbf{x}^\star))$.)
    1. Từ đó hãy suy ra rằng SGD một mẫu với cỡ bước hằng $\eta \le 1/L_{\max}$ thỏa mãn $\mathbb{E}\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2 \le (1 - \eta\mu)\,\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$: hội tụ tuyến tính không có sàn nhiễu. Trong trường hợp này $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ bằng bao nhiêu?
    1. Hãy kiểm chứng trên bài toán bình phương tối thiểu với $n = 50$ mẫu và $d = 100$ tham số, $\eta = 1/L_{\max}$ và $\mathbf{x}_0 = \mathbf{0}$. Các điểm lặp luôn nằm trong không gian hàng của $\mathbf{A}$, nơi $f$ lồi mạnh, nên kết quả ở ý (b) áp dụng được trên không gian đó. Hãy chỉ ra rằng độ lệch giảm tuyến tính cả khi nhãn nhất quán lẫn khi nhãn bị làm nhiễu với độ lệch chuẩn $0.5$, và giải thích vì sao nhiễu nhãn không gây ảnh hưởng ở đây.
    1. Hãy lặp lại thí nghiệm với $n = 200$ và $d = 100$. Lúc này nhãn nhiễu làm sàn nhiễu xuất hiện trở lại. Vì sao?
   :exlabel:`ex_mdl-stochastic-gradient-methods-interpolation`

<!--en:f363d5b5-->
[Thảo luận](https://d2l.discourse.group/t/36859)

<!--en:a462aad3-->
Phương pháp gradient ngẫu nhiên<br>**phương sai minibatch · sàn nhiễu dừng · suy giảm Robbins–Monro · tốc độ với ngân sách cố định · giảm phương sai**

<!--en:d371db32-->
::: {.slide title="Vì sao nhiễu minibatch làm thay đổi câu hỏi tối ưu hóa"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:ce6c5c4d-->
Huấn luyện một mô hình nền tảng trên $n = 10^9$ mẫu không bao giờ tính gradient chính xác $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$:

<!--en:0284c14c-->
- **Chi phí của gradient chính xác:** Đạt độ chính xác sáu chữ số trên $\tfrac12(x_1^2 + 1000\,x_2^2)$ cần $\approx 7{,}000$ bước toàn batch, đòi hỏi $7 \times 10^{12}$ lượt tính trên mẫu đơn lẻ.

<!--en:e6d49404-->
- **Đường tắt minibatch:** Lấy trung bình trên một minibatch ngẫu nhiên $\mathcal{B}$ cỡ $b = 256$ rẻ hơn khoảng $4 \times 10^6$ lần mỗi bước mà trung bình vẫn chỉ đúng hướng.

<!--en:e5ddccb6-->
- **Cái giá của nhiễu gradient:** Trên $f(x) = \tfrac12 x^2$ với nhiễu gradient có phương sai đơn vị và bước hằng $\eta = 0.1$, điểm lặp không bao giờ hội tụ về $x^\star = 0$.

<!--en:2312c6a9-->
- Thay vào đó, trung bình bình phương của nó dừng ở $\mathbb{E}[x_k^2] \to \frac{0.1}{1.9} \approx 0.053$, lang thang mãi ở khoảng cách $\approx 0.23$ quanh điểm cực tiểu.

<!--en:09729137-->
Nhiễu gradient chuyển câu hỏi trọng tâm từ *cần bao nhiêu bước lặp* sang *một cỡ bước và ngân sách cho trước tiến gần điểm cực tiểu đến mức nào*.

<!--en:c40a7d86-->
::: {.slide title="Gradient minibatch và quy luật phương sai 1/b"}

<!--en:6c734e16-->
[Thống kê minibatch]{.kicker}

<!--en:32a924db-->
Với $b$ gradient mẫu độc lập có hiệp phương sai từng mẫu $\boldsymbol{\Sigma}$, trung bình minibatch $\hat{\mathbf{g}}_b(\mathbf{x}) = \frac{1}{b}\sum_{i \in \mathcal{B}}\nabla f_i(\mathbf{x})$ là ước lượng không chệch với phương sai:

<!--en:73030be0-->
- **Quy luật biên độ căn bậc hai:** Biên độ nhiễu RMS giảm theo $1/\sqrt{b}$, nên muốn cắt nhiễu đi $10\times$ cần batch lớn gấp $100\times$.

<!--en:b8f12646-->
- **Thang nhiễu gradient:** Tín hiệu và nhiễu có công suất bằng nhau tại $b_{\mathrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f(\mathbf{x})\|^2$.

<!--en:742f5caa-->
::: {.slide title="Kiểm chứng thực nghiệm quy luật nhiễu 1/b"}

<!--en:6c734e16-2-->
[Thống kê minibatch]{.kicker}

<!--en:5d112051-->
Trên bài toán hồi quy logistic có điều chuẩn $\ell_2$ ($n = 200$ mẫu, $d = 5$ đặc trưng) tính tại $\mathbf{x} = \mathbf{0}$, công suất nhiễu một mẫu là $\operatorname{tr}\boldsymbol{\Sigma} \approx 1.1$, và $10{,}000$ minibatch ngẫu nhiên ở mỗi kích thước khớp chặt với $\operatorname{tr}\boldsymbol{\Sigma}/b$ trên mọi thang đo:

<!--en:59e01eb8-->
Lấy mẫu không hoàn lại (xáo trộn chuẩn theo từng epoch) nhân phương sai này với hệ số quần thể hữu hạn $(n - b)/(n - 1)$, xấp xỉ $1$ bất cứ khi nào $b \ll n$.

<!--en:7c59f2d0-->
::: {.slide title="Truy hồi mômen bậc hai chính xác dưới nhiễu gradient"}

<!--en:ee17cedc-->
[Sàn nhiễu]{.kicker}

<!--en:93bb3ed2-->
Trên một mode vô hướng $f(x) = \tfrac12\lambda x^2$ với gradient nhiễu $g_k = \lambda x_k + \xi_k$ ($\mathbb{E}[\xi_k \mid x_k] = 0, \mathbb{E}[\xi_k^2 \mid x_k] = \sigma^2$), mômen bậc hai $e_k = \mathbb{E}[x_k^2]$ tuân theo ($\rho = 1 - \eta\lambda$):

<!--en:e775cb25-->
- **Bơm nhiễu trực giao:** Số hạng chéo $\mathbb{E}[x_k\xi_k] = 0$ triệt tiêu nhờ kỳ vọng lặp.

<!--en:58698df9-->
- **Cân bằng vật lý:** Mỗi bước co phương sai hiện hữu theo hệ số $\rho^2$ đồng thời bơm thêm công suất nhiễu mới $\eta^2\sigma^2$.

<!--en:895d9304-->
::: {.slide title="Quỹ đạo dạng đóng và quả cầu nhiễu dừng"}

<!--en:ee17cedc-2-->
[Sàn nhiễu]{.kicker}

<!--en:2a555e82-->
Khi $0 < \eta < 2/\lambda$ ($|\rho| < 1$), hệ thức truy hồi tuyến tính $e_{k+1} = \rho^2 e_k + \eta^2\sigma^2$ có điểm bất động dừng duy nhất $V = \rho^2 V + \eta^2\sigma^2$:

<!--en:fc29bf0b-->
- **Sàn nhiễu dừng:**
  $$V = \frac{\eta^2\sigma^2}{1 - \rho^2} = \frac{\eta\,\sigma^2}{\lambda(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$

<!--en:d55cb483-->
- **Động lực học hai pha:** Phần quá độ tất định $\rho^{2k}(e_0 - V)$ tắt dần theo cấp số nhân vào trong một **quả cầu nhiễu** dừng có bán kính RMS $\sqrt{V} \propto \sqrt{\eta}$.

<!--en:413c96fb-->
::: {.slide title="Sàn mất mát cộng tính và quy tắc tỷ lệ tuyến tính theo batch"}

<!--en:ee17cedc-3-->
[Sàn nhiễu]{.kicker}

<!--en:dc11521d-->
Trong học sâu, điều được quan tâm là độ lệch dưới tối ưu kỳ vọng $\mathbb{E}[f(\mathbf{x}_k)] - f^\star$ thay vì khoảng cách tham số:

<!--en:eab309cc-->
- **Triệt tiêu độ cong trong sàn mất mát:** Với mode vô hướng $f(x) = \tfrac12\lambda x^2$, nhân $V$ với $\tfrac12\lambda$ làm giản ước $\lambda$ ở chế độ bước nhỏ ($\eta\lambda \ll 1$):
  $$\mathbb{E}[f(x_\infty)] = \tfrac12\lambda V = \frac{\eta\,\sigma^2}{2(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{4}$$
  Các hướng phẳng hơn để điểm lặp đi lệch xa hơn ($\propto 1/\lambda$) đúng bằng hệ số mà độ phẳng chiết khấu khỏi mất mát ($\propto \lambda$).

<!--en:e409ef6b-->
- **Cộng gộp qua $d$ mode riêng:** Trên $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ với hiệp phương sai minibatch $\boldsymbol{\Sigma}/b$, tổng phương sai các mode bằng $\sum_{i=1}^d \sigma_i^2 = \operatorname{tr}\boldsymbol{\Sigma}/b$, cho tổng sàn mất mát kỳ vọng:
  $$\mathbb{E}[f(\mathbf{x}_\infty)] = \sum_{i=1}^d \frac{\eta\,\sigma_i^2}{2(2 - \eta\lambda_i)} \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}}{4b}$$

<!--en:8d130fd2-->
- **Quy tắc co giãn tuyến tính:** Vì sàn nhiễu chỉ phụ thuộc vào $(\eta, b)$ qua tỷ số $\eta/b$, nhân đôi kích thước batch $b$ hay giảm nửa tốc độ học $\eta$ đều hạ sàn nhiễu đi đúng cùng một hệ số.

<!--en:e1e2f17c-->
::: {.slide title="Tốc độ so với độ chính xác trên thung lũng κ = 1000"}

<!--en:44c0ed7b-->
[Bài toán chuẩn xuyên suốt]{.kicker}

<!--en:e5afd9ac-->
Trên hàm $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ với $\eta = 1/L = 10^{-3}$ và nhiễu đơn vị ($\sigma_1^2 = \sigma_2^2 = 1$):

<!--en:13ffae0c-->
- **Mode phẳng ($\lambda_1 = 1$):** Co theo hệ số $\rho_1 = 0.999$, cần $\approx 3{,}450$ bước để phần quá độ suy giảm xuống sàn $\tfrac12\lambda_1 V_1 = 2.5 \times 10^{-4}$ ($33\%$).

<!--en:0a75a11d-->
- **Mode dốc ($\lambda_2 = 1000$):** Co xong chỉ sau $1$ bước ($\rho_2 = 0$), nhưng vì $2 - \eta\lambda_2 = 1$ nên đóng góp $\tfrac12\lambda_2 V_2 = 5.0 \times 10^{-4}$ ($67\%$ trong tổng sàn mất mát $7.5 \times 10^{-4}$).

<!--en:97154522-->
::: {.slide title="Phá vỡ sàn nhiễu: điều kiện Robbins–Monro"}

<!--en:b4e3c4d2-->
[Giảm dần cỡ bước]{.kicker}

<!--en:63b1de23-->
Để xuyên qua sàn nhiễu của cỡ bước hằng, một lịch suy giảm $\eta_k \to 0$ phải cân bằng hai chuỗi số:

<!--en:6dfdf5d9-->
- **Tầm với vô hạn ($\sum \eta_k = \infty$):** Bảo đảm điểm lặp có thể đi xa tùy ý khỏi $\mathbf{x}_0$ để tới được $\mathbf{x}^\star$.

<!--en:1fafee8b-->
- **Nhiễu tích lũy hữu hạn ($\sum \eta_k^2 < \infty$):** Bảo đảm tổng phương sai bơm vào $\sigma^2\sum \eta_k^2$ hữu hạn (thỏa mãn khi chọn $\eta_k = c/(k + k_0)$).

<!--en:8825d460-->
::: {.slide title="Cỡ bước cố định so với suy giảm 1/k trên hồi quy logistic"}

<!--en:b4e3c4d2-2-->
[Giảm dần cỡ bước]{.kicker}

<!--en:4fcddd80-->
Trên bài toán chuẩn hồi quy logistic có điều chuẩn $\ell_2$ ($n = 200, d = 5, b = 8$), so sánh hai cỡ bước hằng $\eta = 0.8$ và $\eta = 0.4$ với lịch suy giảm $\eta_k = 0.8 / (1 + k/100)$:

<!--en:580c606e-->
- Giảm nửa cỡ bước hằng từ $0.8$ xuống $0.4$ cắt đôi mặt phẳng mất mát tiệm cận (xác nhận $V \propto \eta$ trên hàm mục tiêu phi bậc hai), trong khi lịch $1/k$ hạ thấp hơn $20\times$–$90\times$ và vẫn tiếp tục đi xuống.

<!--en:b3c76e56-->
::: {.slide title="Vì sao hằng số c trong lịch c/k mang tính sống còn"}

<!--en:b4e3c4d2-3-->
[Giảm dần cỡ bước]{.kicker}

<!--en:a5256da1-->
Thay $\eta_k = c/t$ ($t = k + k_0$) vào hệ thức truy hồi mômen bậc hai ta được:

<!--en:042f1b7d-->
- **Ngưỡng tới hạn ($2c\mu > 1$):** Cân bằng $e_k \approx A/t$ cho $A = \frac{c^2\sigma^2}{2c\mu - 1}$, đạt cực tiểu tại $c^\star = 1/\mu$ ($e_k \approx \frac{\sigma^2}{\mu^2 k}$).

<!--en:7270ed55-->
- **Chậm lại nghiêm trọng ($2c\mu < 1$):** Cỡ bước co nhanh hơn tốc độ co của điểm lặp, làm tốc độ hội tụ suy thoái xuống $\Theta(k^{-2c\mu})$.

<!--en:2f44c245-->
::: {.slide title="Độ nhạy của lịch 1/k và số điều kiện"}

<!--en:b4e3c4d2-4-->
[Giảm dần cỡ bước]{.kicker}

<!--en:2632880f-->
Ngưỡng $2c\mu > 1$ lý giải vì sao lịch giảm $1/k$ thuần túy rất mong manh trong học sâu và vì sao các quy trình hiện đại ưa chuộng lịch giảm chậm hơn hoặc lấy trung bình điểm lặp:

<!--en:c29bfdf7-->
- **Hằng số tối ưu $c^\star = 1/\mu$:** Cực tiểu hóa $A(c) = \frac{c^2\sigma^2}{2c\mu - 1}$ trên miền $c > \frac{1}{2\mu}$ chọn $c^\star = \frac{1}{\mu}$, đạt tốc độ minimax $e_k \approx \frac{\sigma^2}{\mu^2 k}$.

<!--en:565d2ec2-->
- **Độ nhạy bất đối xứng:** Chọn $c$ lớn gấp đôi ($c = 2/\mu$) chỉ làm tăng $A$ thêm $33\%$ ($A = \frac{4}{3}\frac{\sigma^2}{\mu^2}$), trong khi chọn $c$ nhỏ đi bốn lần ($c = 1/(4\mu)$) làm hỏng số mũ từ $O(k^{-1})$ xuống $O(k^{-1/2})$.

<!--en:bb1d19ed-->
- **Điều kiện xấu quay lại qua $k_0$:** Trên $\tfrac12(x_1^2 + 1000\,x_2^2)$, đặt $c = 1/\mu = 1$ cho mode phẳng đồng thời giữ $\eta_0 = c/k_0 < 2/L = 2/1000$ cho mode cứng buộc $k_0 > 500$, bỏ đói tiến triển sớm của mode phẳng.

<!--en:1b54064e-->
::: {.slide title="Các hình dạng lịch hiện đại: cosin và WSD"}

<!--en:11d04aca-->
[Lịch tốc độ học thực tế]{.kicker}

<!--en:1020a938-->
Trên một chân trời huấn luyện cố định $K$ bước khởi đầu từ tốc độ học cơ sở $\eta_0$, tiền huấn luyện hiện đại ưa chuộng các lịch giữ bước lớn ở giai đoạn đầu rồi giảm trơn về không tại $k = K$:

<!--en:126fc50f-->
- **Suy giảm cosin:**
  $$\eta_k^{\mathrm{cos}} = \tfrac12\eta_0\left(1 + \cos\frac{\pi k}{K}\right)$$

<!--en:175ff53d-->
- **Khởi động–ổn định–suy giảm (WSD):** Giữ $\eta_0$ không đổi suốt $80\%$ ngân sách rồi giảm tuyến tính trong $20\%$ cuối, cho phép rẽ nhánh bất kỳ điểm lưu nào trên đoạn phẳng tới mọi chân trời $K$.

<!--en:2cfdde8d-->
::: {.slide title="Xếp hạng hình dạng các lịch qua truy hồi chính xác"}

<!--en:11d04aca-2-->
[Lịch tốc độ học thực tế]{.kicker}

<!--en:8e43cead-->
Vì $e_{k+1} = (1 - \eta_k\lambda)^2 e_k + \eta_k^2\sigma^2$ đúng theo từng bước với mọi dãy biến thiên $\eta_k$, đường cong mất mát kỳ vọng chính xác $\mathbb{E}[f(x_k)] = \tfrac12\lambda e_k$ trên $K = 2000$ bước tính được hoàn toàn không nhiễu lấy mẫu:

<!--en:99c47225-->
- WSD nằm trên sàn bước hằng ($0.0882$) suốt $1{,}600$ bước đầu, rồi giảm $14.4\times$ trong $400$ bước hạ nhiệt tuyến tính; lịch cosin và $c/(k+k_0)$ giảm liên tục để đạt $\approx 1.8 \times 10^{-3}$.

<!--en:8216e6dd-->
::: {.slide title="Ngân sách tính toán cố định: cân bằng quá độ và nhiễu"}

<!--en:c0824b57-->
[Tốc độ với ngân sách cố định]{.kicker}

<!--en:e25f4053-->
Khi ngân sách tính toán $K$ được ấn định trước và $\mu = 0$ (không có tính lồi mạnh), tốc độ học hằng $\eta$ nào cực tiểu hóa sai số cuối cùng?

<!--en:b3b02a38-->
- **Cấu trúc cận hai số hạng phổ quát:**
  $$\text{Error}(K, \eta) \le \underbrace{\frac{\text{Initial Gap}}{\eta K}}_{\text{transient progress}} + \underbrace{\eta \cdot (\text{Noise Scale})}_{\text{stationary noise floor}}$$

<!--en:f510a72e-->
- **Quy luật co giãn tối ưu theo ngân sách:** Cân bằng hai số hạng đối nghịch luôn chọn $\eta^\star \propto 1/\sqrt{K}$, mang lại tốc độ hội tụ tổng thể $O(1/\sqrt{K})$.

<!--en:966e63b1-->
::: {.slide title="Chứng minh tốc độ O(1/√K) cho SGD lồi"}

<!--en:071badcc-->
[Chứng minh ngân sách lồi]{.kicker}

<!--en:0cf0e045-->
Với hàm lồi $f$ thỏa mãn $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$ và $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$, rút gọn tổng vi phân của khai triển khoảng cách rồi áp dụng bất đẳng thức Jensen cho $\bar{\mathbf{x}}_K = \frac{1}{K}\sum_{k=0}^{K-1}\mathbf{x}_k$ cho ta:

<!--en:57187788-->
- **Cỡ bước minimax theo ngân sách:** Đặt $\eta^\star = \frac{D}{G\sqrt{K}}$ cân bằng hai số hạng và đạt $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$ mà không cần tính trơn.

<!--en:16621c28-->
::: {.slide title="SGD không lồi: cận dừng Ghadimi–Lan"}

<!--en:6c18aace-->
[Chứng minh ngân sách không lồi]{.kicker}

<!--en:1b191a1e-->
Với mạng nơ-ron không lồi, giả thiết $f$ là hàm $L$-trơn với $\Delta = f(\mathbf{x}_0) - f^\star$, và các gradient ngẫu nhiên thỏa mãn $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k)$ cùng $\mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \sigma^2$:

<!--en:ce00f77f-->
- **Bước 1: bổ đề giảm ngẫu nhiên:** Thay $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$ vào cận trên bậc hai của tính $L$-trơn và dùng $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$:
  $$\mathbb{E}\big[f(\mathbf{x}_{k+1}) \mid \mathbf{x}_k\big] \le f(\mathbf{x}_k) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f(\mathbf{x}_k)\|^2 + \frac{L\eta^2\sigma^2}{2}$$

<!--en:3c3d4e79-->
- **Bước 2: cộng rút gọn với $\eta \le 1/L$ (nên $1 - L\eta/2 \ge \tfrac12$):** Lấy tổng theo $k = 0, \ldots, K-1$ và chia cho $\eta K / 2$ chặn trung bình bình phương chuẩn gradient:
  $$\frac{1}{K}\sum_{k=0}^{K-1}\mathbb{E}\big[\|\nabla f(\mathbf{x}_k)\|^2\big] \le \frac{2\Delta}{\eta K} + L\eta\sigma^2$$

<!--en:58446edf-->
::: {.slide title="Cỡ bước không lồi tối ưu và độ phức tạp mẫu"}

<!--en:6c18aace-2-->
[Chứng minh ngân sách không lồi]{.kicker}

<!--en:1a805b41-->
Trả về một điểm lặp rút ngẫu nhiên đều $\mathbf{x}_R$ ($R \sim \mathrm{Uniform}\{0, \ldots, K-1\}$) với $\eta^\star = \min\!\big(\frac{1}{L}, \sqrt{\frac{2\Delta}{L\sigma^2 K}}\big)$ chứng nhận:

<!--en:f8f93e0b-->
- **Vì sao dừng ngẫu nhiên?** SGD không quan sát được chính xác $\|\nabla f(\mathbf{x}_k)\|$ để chọn điểm lặp tốt nhất, nên việc lấy mẫu $R$ biến trung bình cộng thành một kỳ vọng.

<!--en:7f8afc9f-->
- **Độ phức tạp mẫu $O(1/\epsilon^4)$:** Giảm $\mathbb{E}\|\nabla f\|^2$ đi $100\times$ (để chuẩn gradient RMS giảm $10\times$) đòi hỏi số bước nhiều gấp $10^4\times$.

<!--en:fd43fb6a-->
::: {.slide title="Đo tốc độ hội tụ không lồi trên một nơ-ron tanh"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:332a7917-->
Huấn luyện mô hình hồi quy một nơ-ron không lồi $f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \big(\tanh(\mathbf{a}_i^\top\mathbf{x}) - y_i\big)^2$ ($n = 64, d = 5$) với $\eta = 0.5/\sqrt{K}$ qua các mức ngân sách $K \in \{125, 500, 2000, 8000\}$ bám sát quy luật lý thuyết $K^{-1/2}$:

<!--en:40a5f0df-->
- Thước đo điểm lặp ngẫu nhiên $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2$ suy giảm với độ dốc log–log $\approx -0.60$, bám sát đảm bảo trường hợp xấu nhất $-0.50$.

<!--en:0094a7b9-->
::: {.slide title="Hàm mục tiêu tổng hữu hạn và nội suy so với nhiễu"}

<!--en:b789c329-->
[Giảm phương sai]{.kicker}

<!--en:4a2b9b1a-->
Vì sao SGD cỡ bước hằng lại chững trên sàn nhiễu? Tại điểm cực tiểu toàn cục $\mathbf{x}^\star$, gradient trung bình triệt tiêu ($\nabla f(\mathbf{x}^\star) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$), nhưng từng gradient mẫu riêng lẻ $\nabla f_i(\mathbf{x}^\star)$ nói chung thì không:

<!--en:4fc00667-->
- **Chế độ nội suy ($\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ với mọi $i$):** Khi một mạng quá tham số khớp mọi mẫu huấn luyện với mất mát bằng không, mọi gradient thành phần đều triệt tiêu tại $\mathbf{x}^\star$. Phương sai nhiễu $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ tự động biến mất tại điểm tối ưu, nên SGD cỡ bước hằng hội tụ tuyến tính mà không có sàn nhiễu.

<!--en:5b2143c3-->
- **Tổng hữu hạn không nội suy ($\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$):** Khi các mẫu riêng lẻ bất đồng tại $\mathbf{x}^\star$, phương sai dai dẳng của chúng có thể khử được bằng một **biến kiểm soát** Monte Carlo: trừ đi một gradient tương quan mà trung bình chính xác trên $n$ mẫu đã biết trước.

<!--en:5fa884bb-->
::: {.slide title="SVRG: biến kiểm soát ảnh chụp thu nhỏ phương sai"}

<!--en:b789c329-2-->
[Giảm phương sai]{.kicker}

<!--en:7552b150-->
**SVRG** định kỳ lưu một ảnh chụp $\tilde{\mathbf{x}}$ kèm gradient toàn phần chính xác $\nabla f(\tilde{\mathbf{x}})$ rồi lập ước lượng biến kiểm soát không chệch:

<!--en:0a22239d-->
- **Phương sai tiêu biến:** Nhờ tính trơn $L_{\max}$ của mỗi $f_i$, $\mathbb{E}_i\|\tilde{\mathbf{g}}_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2 \le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$.

<!--en:f30c382d-->
- **Hội tụ tuyến tính với $\eta$ cố định:** Khi $\mathbf{x}, \tilde{\mathbf{x}} \to \mathbf{x}^\star$, nhiễu gradient tự triệt tiêu mà không cần giảm dần $\eta$.

<!--en:e0d0bbd9-->
::: {.slide title="SVRG so với SGD trên hồi quy ridge"}

<!--en:b789c329-3-->
[Giảm phương sai]{.kicker}

<!--en:0de87909-->
So sánh SGD một mẫu và SVRG ở cùng cỡ bước hằng $\eta = 0.02$ và cùng ngân sách $3n$ lượt tính gradient mẫu mỗi epoch trên bài toán hồi quy ridge ($n = 300, d = 12$):

<!--en:c3ea56e4-->
- **SGD** kẹt vĩnh viễn tại đúng sàn nhiễu lý thuyết $\sum_i \frac{\eta\sigma_i^2}{2(2-\eta\lambda_i)} \approx 2 \times 10^{-2}$, trong khi **SVRG** co theo cấp số nhân $\sim 8\times$ mỗi epoch xuống tận giới hạn độ chính xác máy ($10^{-11}$).

<!--en:3f1f0a04-->
::: {.slide title="Kiểm tra khái niệm: sàn nhiễu, lịch giảm bước và ngân sách"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:68138b72-->
Kiểm tra mức độ hiểu về động lực học của gradient ngẫu nhiên:

<!--en:9be41fd0-->
1. Trên hàm bậc hai vô hướng với $\lambda = \sigma = 1$, sàn mất mát kỳ vọng tại $\eta = 0.3$ bằng bao nhiêu, và sàn này giảm đi bao nhiêu lần nếu đồng thời giảm một nửa $\eta$ xuống $0.15$ và nhân đôi kích thước batch $b$?

<!--en:1235f100-->
2. Giả sử một hàm mục tiêu lồi mạnh có độ cong nhỏ nhất $\mu = 0.25$. Hằng số $c$ phải thỏa mãn điều kiện gì để lịch $\eta_k = c/(k + k_0)$ đạt tốc độ $O(1/k)$, và giá trị $c$ nào cực tiểu hóa hằng số tiệm cận?

<!--en:9ea21079-->
3. Với hàm mất mát không lồi trơn có $L = \Delta = \sigma = 1$ và ngân sách $K = 10^6$, định lý Ghadimi–Lan chỉ định cỡ bước $\eta$ và cận dừng bằng bao nhiêu?

<!--en:fe1b9715-->
**Đáp án:** **(1)** Tại $\eta = 0.3$, sàn mất mát là $\frac{\eta\sigma^2}{2(2 - \eta\lambda)} = \frac{0.3}{3.4} \approx 0.0882$. Giảm nửa $\eta$ và nhân đôi $b$ làm giảm $\eta/b$ đi **$4\times$** (thực tế giảm nhỉnh hơn một chút, $\approx 4.3\times$, vì $2 - \eta\lambda$ tăng từ $1.7$ lên $1.85$). **(2)** Yêu cầu $2c\mu > 1$ với $\mu = 0.25$ buộc **$c > 2$**; dưới mức $c = 2$, hội tụ chậm lại thành $O(k^{-c/2})$. Hằng số tối ưu là $c^\star = 1/\mu = \mathbf{4}$. **(3)** $\eta = \sqrt{2\Delta/(L\sigma^2 K)} = \sqrt{2} \times 10^{-3} \approx \mathbf{0.00141}$, bảo đảm $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le 2 \times 10^{-6} + 2\sqrt{2} \times 10^{-3} \approx \mathbf{0.00283}$.

<!--en:af620c2d-->
::: {.slide title="Tóm tắt: các phương pháp gradient ngẫu nhiên và tốc độ hội tụ"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:a5f23339-->
| Chế độ / thuật toán | Cỡ bước / ước lượng | Tốc độ hội tụ / sàn nhiễu | Cơ chế chính và bài học thực tiễn |

<!--en:8cc0715e-->
| **SGD cỡ bước hằng** | Cố định $\eta \in (0, 2/L)$, minibatch $b$ | Quá độ $\rho^{2k} \to$ sàn mất mát $\approx \frac{\eta \operatorname{tr}\boldsymbol{\Sigma}}{4b}$ | Hạ nhanh lúc đầu, sau đó chững trong quả cầu nhiễu $\propto \eta/b$ |

<!--en:41e774e8-->
| **Suy giảm Robbins–Monro** | $\eta_k = \frac{c}{k + k_0}$ với $2c\mu > 1$ | $\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2 \approx \frac{c^2\sigma^2}{(2c\mu - 1)k}$ | Xuyên thủng sàn nhiễu; suy thoái thành $O(k^{-2c\mu})$ nếu $c < \frac{1}{2\mu}$ |

<!--en:3fe24b99-->
| **Ngân sách cố định lồi** | Cố định $\eta = \frac{D}{G\sqrt{K}}$, trung bình $\bar{\mathbf{x}}_K$ | $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$ | Tối ưu minimax $O(K^{-1/2})$ không cần tính trơn |

<!--en:360c82e9-->
| **Ngân sách cố định không lồi** | Cố định $\eta = \sqrt{\frac{2\Delta}{L\sigma^2 K}}$, ngẫu nhiên $\mathbf{x}_R$ | $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le \frac{2L\Delta}{K} + 2\sigma\sqrt{\frac{2L\Delta}{K}}$ | Chứng nhận điểm dừng xấp xỉ sau $O(1/\epsilon^4)$ bước |

<!--en:baf08874-->
| **SVRG / SAGA** | $\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}})$ | Phương sai $\le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2 \to 0$; tốc độ tuyến tính | Xóa bỏ sàn nhiễu tổng hữu hạn ngay với $\eta$ cố định |
