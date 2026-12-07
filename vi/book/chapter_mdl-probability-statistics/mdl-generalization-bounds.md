<!--en:aa79663f-->
# Hội tụ đều và khái quát hóa

<!--en:5367ada9-->
Mục trước đã chỉ ra cách đặt thanh sai số cho một giá trị trung bình tính từ dữ liệu. Một bộ phân loại được đánh giá trên 10 000 ảnh giữ riêng có lỗi thực sự nằm trong khoảng 1.4 điểm phần trăm quanh lỗi kiểm tra của nó với độ tin cậy 95%. Bảo đảm đó dựa trên một điều kiện rất dễ bị bỏ qua: bộ phân loại phải được cố định *trước khi* rút tập ảnh kiểm tra. Trong thực hành, ta hiếm khi làm việc theo cách đó. Ta huấn luyện nhiều cấu hình, xem xét điểm thẩm định của chúng rồi giữ lại cấu hình tốt nhất. Điểm số ta báo cáo thuộc về người chiến thắng một cuộc thi, và người chiến thắng một phần là cấu hình gặp may nhất trên mẫu dữ liệu.

<!--en:e3a4c85d-->
:numref:`chap_classification_generalization` đã giới thiệu vấn đề này cùng giải pháp của Vapnik và Chervonenkis :cite:`Vapnik.Chervonenkis.1971`: đòi hỏi một bảo đảm đúng đồng thời cho mọi hàm ứng viên, để nó tự động bao phủ bất kỳ hàm nào mà thuật toán học lựa chọn. Khi danh sách ứng viên là hữu hạn, cận chỉ nới rộng theo logarit của số lượng ứng viên. Tại đây ta nhắc lại ngắn gọn kết quả cho lớp hữu hạn đó và ghép nó với một thí nghiệm cụ thể cho thấy lượng may rủi có thể khai thác lớn đến mức nào: tung mỗi đồng xu trong 1000 đồng xu cân bằng 100 lần rồi giữ lại đồng xu có nhiều mặt ngửa nhất. Đồng xu đó cho bao nhiêu mặt ngửa?

<!--en:54d68adb-->
Tuy nhiên, trọng tâm của mục này là các lớp hàm vô hạn mà ta thực sự huấn luyện. Đối với chúng, một ý tưởng ra đời sau đo mức độ phong phú của lớp hàm qua khả năng khớp các nhãn tung đồng xu thuần túy ngẫu nhiên – tức *độ phức tạp Rademacher* (Rademacher complexity) của nó. Thước đo này giải thích vì sao dung lượng của mô hình tuyến tính phụ thuộc vào chuẩn trọng số chứ không phải số lượng tham số, đồng thời chỉ ra nơi hội tụ đều chạm tới giới hạn: ở những mô hình đủ linh hoạt để khớp nhãn ngẫu nhiên như các mạng học sâu trong phần chính cuốn sách. Ở tiểu mục cuối, ta quay lại thí nghiệm suy giảm kép của :numref:`subsec_double_descent` trên một mô hình đủ đơn giản để tính tường minh dạng đóng mọi thành phần của cơ chế này.

<!--en:0024ab22-->
## Hội tụ đều

<!--en:0d42aa0c-->
Đánh giá một mô hình cố định trên tập kiểm tra và huấn luyện một thuật toán học chỉ khác nhau ở thứ tự của hai sự kiện: chọn hàm và rút mẫu dữ liệu. Dưới đây ta đo xem việc đảo ngược thứ tự ấy làm méo lệch điểm số bao nhiêu, và ta cần thêm bao nhiêu dữ liệu một khi lựa chọn phụ thuộc vào mẫu.

<!--en:e2cfd7e7-->
### Đồng xu tốt nhất trong nhiều đồng xu

<!--en:60c5decf-->
Trước hết hãy phát biểu bảo đảm cho một hàm đơn lẻ theo hệ ký hiệu sẽ dùng xuyên suốt mục này. Một mẫu dữ liệu $S=\{(\mathbf x_1,y_1),\ldots,(\mathbf x_n,y_n)\}$ gồm $n$ mẫu rút độc lập từ một phân phối chưa biết, và hàm mất mát $\ell$ nhận giá trị trong $[0,1]$ chấm điểm từng dự đoán, chẳng hạn mất mát 0-1 nhận giá trị $1$ khi dự đoán sai và $0$ trong trường hợp ngược lại.

<!--en:43122124-->
*Rủi ro thực nghiệm* (empirical risk) của hàm $f$ là mất mát trung bình của nó trên mẫu, $\hat R(f)=\frac1n\sum_{i=1}^n\ell(f(\mathbf x_i),y_i)$, trong khi *rủi ro* (risk) của nó là mất mát kỳ vọng trên một mẫu rút mới, $R(f)=\mathbb{E}[\ell(f(\mathbf x),y)]$. (Với mất mát 0-1, đây chính là lỗi thực nghiệm $\epsilon_\mathcal{S}(f)$ và lỗi quần thể $\epsilon(f)$ trong phần chính cuốn sách.) Khi $f$ được cố định trước khi rút $S$, $\hat R(f)$ là trung bình cộng của $n$ số hạng độc lập trong $[0,1]$ có kỳ vọng $R(f)$. Do đó bất đẳng thức Hoeffding (:numref:`sec_mdl-concentration-generalization`) chặn trên $P(|\hat R(f)-R(f)|\ge t)$ bởi $2e^{-2nt^2}$. Đặt xác suất thất bại này bằng $\delta=0.05$ và giải tìm $t$ cho ta bán kính khoảng tin cậy $\sqrt{\log(2/\delta)/(2n)}$, được phần chính cuốn sách gọi là bán kính Hoeffding. Với $n=10{,}000$, giá trị này bằng $0.0136$, tức mức 1.4 điểm phần trăm nêu ở trên.

<!--en:650361e3-->
Một thuật toán học đảo ngược thứ tự các sự kiện đó. Nó tìm kiếm trên một lớp hàm $\mathcal F$ và trả về hàm dự đoán $\hat f$ có rủi ro thực nghiệm $\hat R$ nhỏ nhất trên mẫu quan sát được. Mỗi $\hat R(f)$ dao động quanh rủi ro thực $R(f)$, và thuật toán học tự nhiên chọn ra một hàm tình cờ có dao động ngẫu nhiên theo chiều có lợi. Vì $\hat R(\hat f)$ là giá trị nhỏ nhất của nhiều đại lượng dao động, một bất đẳng thức chỉ đúng riêng lẻ cho từng hàm $f$ cố định không còn bao phủ được nó nữa.

<!--en:431042e8-->
Thí nghiệm tung đồng xu của ta cho thấy hiệu ứng chọn lọc này có thể lớn đến mức nào. Giả sử ta tung mỗi đồng xu trong $k=1{,}000$ đồng xu cân bằng $m=100$ lần. Với một đồng xu đơn lẻ được chỉ định trước, bất đẳng thức Hoeffding tại $\delta=0.05$ cho phép độ lệch $\sqrt{\log 40/200}=0.136$ trên tỷ lệ mặt ngửa, nghĩa là đồng xu đó rơi vào khoảng từ 37 đến 63 mặt ngửa với xác suất ít nhất 95% (xác suất chính xác là 99.3%). Đồng xu tốt nhất trong 1000 đồng xu không hề có bảo đảm như vậy. Hãy lặp lại thí nghiệm 2000 lần để đo xem đồng xu thắng cuộc đi chệch bao xa và vượt ra khỏi dải tin cậy đơn lẻ thường xuyên tới mức nào.

<!--en:b11c94e4-->
Trong một lần chạy điển hình, đồng xu tốt nhất cho tới 66 mặt ngửa, và trong chín trên mười lần chạy nó rơi vào khoảng từ 64 đến 69. Nó thoát khỏi dải tin cậy của đồng xu đơn lẻ trong 96% đến 97% số lần chạy, nghĩa là một bảo đảm đúng cho mọi đồng xu được chọn trước lại thất bại gần như mọi lúc đối với đồng xu được chọn sau khi xem kết quả. Không hề có đồng xu nào bị lệch. Người chiến thắng chệch tới 16 điểm phần trăm đơn giản vì ta đã săm soi 1000 dao động ngẫu nhiên và giữ lại dao động lớn nhất.

<!--en:da2dd7ac-->
:numref:`fig_mdl-gen-best-of-many` làm rõ nguyên nhân một cách trực quan. Bất kỳ đồng xu riêng lẻ nào cũng chỉ vượt qua mép trên của dải tin cậy với xác suất $0.0033$, vốn là sự kiện hiếm khi đứng một mình; thế nhưng trong số 1000 đồng xu, trung bình có khoảng $3.3$ đồng xu vượt ngưỡng như vậy. Phần đuôi mà một đồng xu hầu như không bao giờ chạm tới lại trở nên đông đúc ngay khi ta tung cả nghìn đồng xu.

<!--en:f40b6f2c-->
![Biểu đồ tần suất kỳ vọng của tỷ lệ mặt ngửa đối với 1000 đồng xu cân bằng được tung 100 lần mỗi đồng, hiển thị trên thang logarit. Dù dải Hoeffding 95% cho một đồng xu bao phủ 99% số đồng xu, trung bình vẫn có khoảng 3.3 đồng xu vượt lên trên mép trên của dải, và đồng xu tốt nhất thường rơi vào gần 0.66. Dải cận hợp rộng hơn cho toàn bộ 1000 đồng xu bao phủ được cả đồng xu tốt nhất.](../img/mdl-prob-gen-best-of-many.svg)

<!--en:d5b4d039-->
Việc lựa chọn mô hình trên tập thẩm định chính là thí nghiệm đó dưới tên gọi khác: mỗi cấu hình là một đồng xu và mỗi mẫu thẩm định là một lần tung. Các cấu hình thẩm định dùng chung cùng tập mẫu và có lỗi thực khác nhau chứ không giống các đồng xu cân bằng độc lập của ta, song cận mà ta sắp thiết lập dưới đây không đòi hỏi tính độc lập giữa các ứng viên và cũng không đòi hỏi kỳ vọng phải bằng nhau.

<!--en:1b67ed81-->
Vậy làm thế nào để thu được một bảo đảm vẫn bao phủ cả hàm được chọn? Giả sử độ lệch lớn nhất trên toàn bộ lớp hàm,

<!--en:a8287891-->
không vượt quá $t$. Khi đó rủi ro thực nghiệm của mọi hàm đều nằm trong phạm vi $t$ quanh rủi ro thực của nó, và nói riêng hàm mà thuật toán học chọn ra cũng vậy. Các cận chặn supremum này được gọi là cận *hội tụ đều* (uniform convergence) :cite:`Vapnik.Chervonenkis.1971`. Việc lựa chọn sau khi nhìn dữ liệu trở nên an toàn một khi bảo đảm đã có hiệu lực đồng thời cho mọi ứng viên trước khi dữ liệu xuất hiện, bởi ứng viên nào được chọn thì cũng đã nằm sẵn trong phạm vi bảo vệ (:numref:`fig_mdl-gen-uniform-sup`).

<!--en:19bf688f-->
![Hội tụ đều. Rủi ro thực nghiệm $\hat R(f)$ (màu cam) luôn nằm trong bán kính $t$ quanh rủi ro thực $R(f)$ (màu lam) cho mọi hàm trong lớp cùng một lúc. Thuật toán học chọn điểm cực tiểu hóa rủi ro thực nghiệm $\hat f$, vốn nằm tại một hõm tụt xuống bên dưới rủi ro thực. Dải tin cậy vẫn bao phủ cả hàm đó, nên $R(\hat f)\le\hat R(\hat f)+t$.](../img/mdl-prob-gen-uniform-sup.svg)

<!--en:3af55a6f-->
### Lớp hàm hữu hạn và cận hợp

<!--en:7ff93c45-->
Bối cảnh đơn giản nhất là một danh sách hữu hạn các ứng viên được ấn định từ trước, chẳng hạn một lưới cấu hình siêu tham số cho sẵn. Với trường hợp này, phần chính cuốn sách đã nêu kết quả trong :numref:`chap_classification_generalization`, và chứng minh chỉ gói gọn trong hai dòng. Bất đẳng thức Hoeffding chặn xác suất một hàm cố định $f$ lệch từ $t$ trở lên bởi $2e^{-2nt^2}$. Áp dụng cận hợp (:numref:`sec_mdl-concentration-generalization`) qua toàn bộ $|\mathcal F|$ ứng viên sẽ chặn xác suất có *bất kỳ* hàm nào trong số đó lệch từ $t$ trở lên bởi $2|\mathcal F|e^{-2nt^2}$. Đặt tổng xác suất thất bại này bằng $\delta$ rồi giải theo $t$ cho ta định lý hội tụ đều đầu tiên: với hàm mất mát nhận giá trị trong $[0,1]$ và mẫu độc lập cùng phân phối cỡ $n$, với xác suất ít nhất $1-\delta$,

<!--en:77248975-->
So với việc đánh giá một hàm cố định duy nhất, việc lựa chọn giữa $|\mathcal F|$ ứng viên chỉ cộng thêm $\log|\mathcal F|$ vào bên trong căn bậc hai chứ không thêm gì khác.

<!--en:c8457aa8-->
Trên thí nghiệm đồng xu của ta, đặt $|\mathcal F|=1{,}000$ và $n=100$ cho bán kính $\sqrt{\log(2{,}000/0.05)/200}=0.230$, nên với xác suất ít nhất 95%, mọi đồng xu – kể cả đồng xu thắng cuộc – đều nằm trong khoảng từ 27 đến 73 mặt ngửa. Phải thừa nhận rằng cận này khá dè dặt: xác suất thực sự để có đồng xu rơi ra ngoài khoảng từ 27 đến 73 mặt ngửa chỉ khoảng 0.17%, thấp hơn nhiều so với ngân sách 5%. Hầu hết độ nới lỏng gấp hệ số 30 này đến từ bản thân bất đẳng thức Hoeffding trên một đồng xu đơn lẻ, vốn chỉ rời khỏi khoảng đó với xác suất $1.7\times10^{-6}$ trong khi Hoeffding cho phép tới $5\times10^{-5}$; riêng bước lấy cận hợp thì gần như chặt đối với các biến cố hiếm độc lập. Dù dè dặt hay không, dải tin cậy này vẫn hợp lệ, trong khi dải tin cậy cho đồng xu đơn lẻ thì không.

<!--en:f5523c2f-->
Đối với tập thẩm định gồm 10 000 mẫu, phần chính cuốn sách đã ghi nhận các bán kính: $0.014$ cho một hàm duy nhất và $0.030$ cho một triệu hàm. Giải :eqref:`eq_mdl-finite-class` theo cỡ mẫu $n$ làm nổi bật rõ chi phí của việc tìm kiếm:

<!--en:387316c5-->
Mỗi đơn vị tăng thêm của $\log|\mathcal F|$ đòi hỏi thêm $1/(2t^2)$ mẫu dữ liệu. Ở ngưỡng dung sai $t=0.01$, việc nhân đôi số lượng mô hình ứng viên tiêu tốn thêm $\log 2/(2\cdot 10^{-4})\approx3{,}500$ mẫu thẩm định.

<!--en:c5452f15-->
Sự phụ thuộc logarit này là món quà trực tiếp từ đuôi suy giảm mũ của bất đẳng thức Hoeffding. Nếu thay vào đó ta dùng bất đẳng thức Chebyshev (lưu ý rằng mất mát nhận giá trị trong $[0,1]$ có phương sai tối đa $\tfrac14$), cùng phép lấy cận hợp ấy sẽ cho $t=\sqrt{|\mathcal F|/(4n\delta)}$. Với 2000 cấu hình trên 10 000 mẫu tại $\delta=0.05$, Chebyshev cho $t=1$, trải rộng hết toàn bộ miền giá trị của mất mát và không mang lại chút thông tin nào, trong khi Hoeffding cho $t=0.024$.

<!--en:a950a4c0-->
Chứng minh trên dựa vào một giả thiết sống còn ngay từ bước đầu tiên: lớp ứng viên $\mathcal F$ phải được cố định trước khi rút mẫu. Bảng xếp hạng công khai của các bộ chuẩn đánh giá (leaderboard) vi phạm giả thiết này mỗi khi một lượt nộp mới được chọn sau khi quan sát điểm kiểm tra của các lượt nộp trước đó :cite:`Dwork.Feldman.Hardt.ea.2015`. Một khi các ứng viên thích nghi theo tập giữ riêng, bảo đảm sai số suy thoái từ cỡ $\sqrt{\log k/n}$ cho $k$ ứng viên cố định xuống cỡ $\sqrt{k/n}$ đối với phép bỏ phiếu đa số thích nghi xây dựng từ $k$ bộ đoán ngẫu nhiên (bài tập :exref:`ex_mdl-concentration-generalization-leaderboard-attack`).

<!--en:8376d04b-->
## Độ phức tạp Rademacher

<!--en:975406ed-->
Các lớp hàm mà ta thực sự huấn luyện đều là vô hạn. Mỗi vector trọng số $\mathbf w\in\mathbb{R}^d$ xác định một bộ phân loại tuyến tính riêng biệt, còn cận hợp lấy trên vô hạn biến cố thì hoàn toàn rỗng nghĩa. Lý thuyết học cổ điển vượt qua trở ngại này hoặc bằng cách xấp xỉ lớp hàm bởi hữu hạn phần tử đại diện (số phủ), hoặc bằng cách đếm số lượng cách gán nhãn phân biệt mà lớp hàm thực hiện được trên $n$ điểm (chiều VC, đã phác thảo trong :numref:`chap_classification_generalization`). Tại đây ta đi theo một hướng trực tiếp hơn :cite:`Bartlett.Mendelson.2002`, đặt ra câu hỏi mang tính vận hành mà bất kỳ người thực hành nào cũng kiểm nghiệm được: lớp hàm có thể khớp nhiễu thuần túy tốt đến mức nào?

<!--en:893148e5-->
Hai kết quả trung tâm của mục này nằm trong tiểu mục này: định lý hội tụ đều :eqref:`eq_mdl-rademacher-bound` và cận độ phức tạp $Br/\sqrt n$ cho các mô hình tuyến tính bị chặn chuẩn :eqref:`eq_mdl-linear-rademacher`. Bước tinh tế duy nhất là lập luận đối xứng hóa trong chứng minh của kết quả thứ nhất.

<!--en:eebb0e93-->
### Tương quan với các dấu ngẫu nhiên

<!--en:6db7a048-->
Nếu một lớp hàm khớp được những nhãn không mang chút tín hiệu nào, nó cũng dễ dàng khớp luôn phần nhiễu trong các nhãn thật, và khi ấy rủi ro thực nghiệm của nó chẳng cho biết bao nhiêu về rủi ro thực. Để kiểm tra dung lượng ghi nhớ nhiễu của một lớp hàm, ta đưa vào cho nó các nhãn ngẫu nhiên giả tạo. Cho $\varepsilon_1,\ldots,\varepsilon_n$ là các dấu ngẫu nhiên cân bằng độc lập, mỗi biến nhận giá trị $+1$ hoặc $-1$ với xác suất $\tfrac12$; chúng được gọi là các *biến Rademacher* (Rademacher variables). Ứng với một vector dấu $\boldsymbol\varepsilon$ cho trước, trung bình $\frac1n\sum_i\varepsilon_if(\mathbf x_i)$ đo mức độ tương quan của $f$ với các dấu đó trên mẫu, và supremum theo $f\in\mathcal F$ đo mức tương quan cao nhất mà lớp hàm đạt được.

<!--en:3d9f4acc-->
**Định nghĩa.** *Độ phức tạp Rademacher thực nghiệm* (empirical Rademacher complexity) của lớp hàm thực $\mathcal F$ trên các điểm mẫu $S=(\mathbf x_1,\ldots,\mathbf x_n)$ là kỳ vọng của mức tương quan tốt nhất mà lớp hàm đạt được với các dấu ngẫu nhiên,

<!--en:7e4707d5-->
và *độ phức tạp Rademacher* $\mathfrak R_n(\mathcal F)=\mathbb{E}_S[\widehat{\mathfrak R}_S(\mathcal F)]$ là trung bình của đại lượng này trên các mẫu ngẫu nhiên cỡ $n$.

<!--en:4ae16202-->
Một lớp hàm khớp được mọi mẫu dấu sẽ có điểm số cao, trong khi lớp hàm có ít bậc tự do sẽ đạt điểm gần bằng không. Ngưỡng trần chính xác phụ thuộc vào miền giá trị của các hàm. Nếu mọi $f\in\mathcal F$ nhận giá trị trong $[-1,1]$ thì mọi tương quan tối đa bằng $1$, và lớp gồm *tất cả* các hàm nhận giá trị trong $[-1,1]$ đạt đúng mức $1$ trên các điểm phân biệt bằng cách đặt $f(\mathbf x_i)=\varepsilon_i$ cho từng mẫu dấu. Với lớp hàm nhận giá trị trong $[0,1]$, độ phức tạp lớn nhất có thể là $\tfrac12$: lựa chọn tối ưu đặt $f(\mathbf x_i)=1$ tại mọi nơi có $\varepsilon_i=+1$ và đặt bằng $0$ ở các nơi còn lại, thu về tỷ lệ dấu cộng với trung bình bằng $\tfrac12$. Một lớp hàm không bị chặn, chẳng hạn các hàm tuyến tính mà ta sắp khảo sát, không có ngưỡng trần như vậy: nếu nó nội suy được mọi mẫu dấu trên mẫu dữ liệu thì độ phức tạp của nó ít nhất bằng $1$, thậm chí còn có thể lớn hơn nữa.

<!--en:65c2aae9-->
Để cảm nhận con số cụ thể, hãy xét lớp hàm không tầm thường đơn giản nhất: hai hàm hằng $\{+1,-1\}$. Tương quan tốt nhất của nó với một vector dấu là $\max(\bar\varepsilon,-\bar\varepsilon)=|\bar\varepsilon|$, trong đó $\bar\varepsilon$ là trung bình mẫu của các dấu. Với $n=2$, bốn mẫu đồng khả năng $(+,+),(+,-),(-,+),(-,-)$ lần lượt cho $|\bar\varepsilon|=1,0,0,1$, nên $\widehat{\mathfrak R}_S=\tfrac12$. Với $n=4$, tổng các dấu bằng $\pm4$ với xác suất $\tfrac2{16}$, bằng $\pm2$ với xác suất $\tfrac8{16}$ và bằng $0$ trong các trường hợp còn lại, cho $\widehat{\mathfrak R}_S=\tfrac38$. Khi $n$ lớn, $\bar\varepsilon$ xấp xỉ phân phối chuẩn có kỳ vọng $0$ và phương sai $1/n$, nên $\widehat{\mathfrak R}_S\approx\sqrt{2/(\pi n)}$; tại $n=100$, giá trị chính xác là $0.0796$ so với $0.0798$ từ xấp xỉ chuẩn. Ngay cả một lớp chỉ gồm hai hàm vẫn tương quan với nhiễu ở tốc độ $1/\sqrt n$, đơn giản vì trung bình của $n$ dấu ngẫu nhiên dao động ở thang đo đó. Ngược lại, lớp đơn tử $\{f\}$ có độ phức tạp bằng $0$: khi không có gì để chọn lựa, $\mathbb{E}[\frac1n\sum_i\varepsilon_if(\mathbf x_i)]=0$.

<!--en:f47f10d7-->
Đối với một lớp hàm tuyến tính, mức tương quan tốt nhất mang ý nghĩa hình học rất sáng rõ, được hé lộ trước trong :numref:`fig_mdl-gen-rademacher`: đó là độ dài của tổng có dấu các vector đầu vào chia cho $n$. Ta sẽ chứng minh kết quả này ngay sau đây trong :numref:`subsec_mdl-linear-class`.

<!--en:e954f19e-->
![Độ phức tạp Rademacher của một lớp hàm tuyến tính đối với tám vector đơn vị trên mặt phẳng và lớp các hàm tuyến tính có chuẩn đơn vị. (a) Ứng với một mẫu dấu đơn lẻ, các chấm đặc biểu thị $+1$ và các chấm rỗng biểu thị $-1$. Tương quan cao nhất đạt được bởi vector trọng số đơn vị $\mathbf w^*$ cùng hướng với tổng có dấu $\mathbf s=\sum_i\varepsilon_i\mathbf x_i$, và bằng $\|\mathbf s\|/n=0.27$. (b) Phân phối chính xác của tương quan tốt nhất trên toàn bộ 256 mẫu dấu. Kỳ vọng của nó – tức độ phức tạp Rademacher thực nghiệm – bằng 0.316, so với cận $Br/\sqrt n=0.354$ được chứng minh trong bài.](../img/mdl-prob-gen-rademacher.svg)

<!--en:f2e9129f-->
Một lớp hàm hữu hạn nhận giá trị trong $[-1,1]$ thỏa mãn *bổ đề Massart*, $\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$ (bài tập :exref:`ex_mdl-concentration-generalization-massart-l1`), nên độ phức tạp của nó chỉ tăng theo logarit của số lượng hàm. Tổng quát hơn, độ phức tạp Rademacher nắm bắt mức độ tự do biến thiên của lớp hàm ngay trên các điểm mẫu thực tế, bất kể nó có bao nhiêu tham số hay bao nhiêu phần tử.

<!--en:a2d98617-->
### Định lý hội tụ đều

<!--en:c0368e92-->
Giờ ta đã sẵn sàng chứng minh rằng độ phức tạp Rademacher kiểm soát độ chênh lệch lớn nhất giữa rủi ro thực nghiệm và rủi ro thực trên toàn bộ lớp hàm. Trước tiên cần một bước phân biệt ký hiệu nhỏ, bởi giá trị dự đoán và giá trị mất mát thuộc hai lớp hàm khác nhau. *Lớp hàm dự đoán* $\mathcal F$ chứa các mô hình mà ta khớp, trong khi những đại lượng ta đem lấy trung bình để so sánh lại là các hàm mất mát. Do đó ta định nghĩa *lớp hàm mất mát*

<!--en:d38e7f64-->
gồm các hàm nhận giá trị trong $[0,1]$. Viết $z=(\mathbf x,y)$ cho một mẫu có nhãn, đặt $R(g)=\mathbb{E}[g(z)]$ và $\hat R_S(g)=\frac1n\sum_ig(z_i)$ với $g\in\mathcal G$. Rủi ro của một bộ dự đoán đơn giản là rủi ro của hàm mất mát tương ứng với nó.

<!--en:6262cf92-->
**Mệnh đề (hội tụ đều thông qua độ phức tạp Rademacher)** :cite:`Bartlett.Mendelson.2002`. *Cho $S=(z_1,\ldots,z_n)$ là mẫu độc lập cùng phân phối và $\mathcal G$ là lớp các hàm nhận giá trị trong $[0,1]$. Khi đó với xác suất ít nhất $1-\delta$,*

<!--en:e1bcacc5-->
Hãy để ý rằng cận này có cấu trúc giải phẫu ba phần giống hệt cận cho lớp hàm hữu hạn: rủi ro thực nghiệm trên mẫu huấn luyện, số hạng độ phức tạp đo mức độ phong phú của lớp hàm và số hạng độ tin cậy vốn xuất hiện ngay cả đối với một hàm cố định đơn lẻ. Ở đây, số hạng độ phong phú bằng hai lần khả năng khớp dấu ngẫu nhiên của lớp hàm.

<!--en:dc1ff9dc-->
**Chứng minh.** Trước hết ta chặn kỳ vọng của độ chênh lệch xấu nhất, $\mathbb{E}_S\bigl[\sup_g(R(g)-\hat R_S(g))\bigr]\le2\mathfrak R_n(\mathcal G)$, qua ba bước; khẳng định với xác suất cao sẽ suy ra từ bất đẳng thức tập trung.

<!--en:50bc79b0-->
I. *Mẫu ma.* Đưa vào một bản sao độc lập $S'=(z'_1,\ldots,z'_n)$ của mẫu $S$, đóng vai trò thuần túy là một công cụ giải tích bên trong phép chứng minh. Vì $R(g)=\mathbb{E}_{S'}[\hat R_{S'}(g)]$, đồng thời supremum của kỳ vọng không bao giờ vượt quá kỳ vọng của supremum, ta thu được

<!--en:e9708118-->
Rủi ro quần thể chưa biết đã được thay thế bằng rủi ro thực nghiệm trên một mẫu mới.

<!--en:6e399da0-->
II. *Tráo dấu.* Hoán đổi $z_i$ với $z'_i$ giữ nguyên hoàn toàn phân phối đồng thời của $(S,S')$, bởi cả hai điểm đều là các mẫu rút độc lập từ cùng một phân phối. Thế nhưng phép hoán đổi đó làm đổi dấu hiệu thứ $i$ là $g(z'_i)-g(z_i)$ đối với mọi $g\in\mathcal G$ cùng một lúc. Hệ quả là với mọi bộ dấu cố định $\varepsilon_1,\ldots,\varepsilon_n\in\{-1,+1\}$, nhân hiệu thứ $i$ với $\varepsilon_i$ không làm thay đổi vế phải của :eqref:`eq_mdl-symmetrization`. Lấy trung bình trên các dấu ngẫu nhiên cũng giữ nguyên vế phải đó:

<!--en:41b59aef-->
III. *Tách tổng.* Vì supremum của một tổng không vượt quá tổng các supremum, vế phải bị chặn trên bởi

<!--en:b18ef4ec-->
bởi $-\boldsymbol\varepsilon$ có cùng phân phối với $\boldsymbol\varepsilon$, làm cho cả hai kỳ vọng đều bằng $\mathfrak R_n(\mathcal G)$. Bước tách tổng này chính là nguồn gốc của hệ số $2$.

<!--en:c06c8e6e-->
Để chuyển từ kỳ vọng sang cận với xác suất cao, đặt $\Phi(S)=\sup_g(R(g)-\hat R_S(g))$. Thay đổi một điểm mẫu duy nhất $z_i$ chỉ làm dịch chuyển mỗi rủi ro thực nghiệm $\hat R_S(g)$ tối đa $1/n$ (vì $g$ nhận giá trị trong $[0,1]$), và do đó làm thay đổi supremum $\Phi(S)$ tối đa $1/n$. *Bất đẳng thức McDiarmid* :cite:`McDiarmid.1989`, mở rộng bất đẳng thức Hoeffding từ tổng sang mọi hàm số không bị một đầu vào đơn lẻ nào làm xê dịch quá nhiều, khi đó cho $P(\Phi-\mathbb{E}\Phi\ge t)\le e^{-2nt^2}$ (bài tập :exref:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`). Đặt vế phải bằng $\delta$ và kết hợp với $\mathbb{E}\Phi\le2\mathfrak R_n(\mathcal G)$ cho ta :eqref:`eq_mdl-rademacher-bound`. $\blacksquare$

<!--en:b40be63d-->
Trực giác đằng sau lập luận *đối xứng hóa* (symmetrization) này hết sức sáng sủa. Mẫu ma đứng thế chỗ cho toàn bộ quần thể. Vì điểm thật và điểm ma có tính khả hoán, việc tráo đổi bất kỳ cặp nào cũng không làm thay đổi phân phối, và một khi ngẫu nhiên hóa các phép tráo đó thì chỉ còn lại những lần tung đồng xu: khoảng cách xấu nhất giữa rủi ro huấn luyện và rủi ro quần thể bị chi phối bởi khả năng bám đuổi dấu ngẫu nhiên của lớp hàm.

<!--en:48dc4a70-->
Còn lại một chi tiết thực tiễn. Định lý phát biểu cận theo độ phức tạp kỳ vọng $\mathfrak R_n(\mathcal G)$, trong khi trên tập dữ liệu thực tế ta chỉ tính được độ phức tạp thực nghiệm $\widehat{\mathfrak R}_S(\mathcal G)$ trên mẫu hiện có. Vì thay đổi một điểm mẫu cũng chỉ làm dịch chuyển $\widehat{\mathfrak R}_S(\mathcal G)$ tối đa $1/n$, áp dụng bất đẳng thức McDiarmid lần thứ hai cho phép thay $\mathfrak R_n(\mathcal G)$ bằng $\widehat{\mathfrak R}_S(\mathcal G)$ trong :eqref:`eq_mdl-rademacher-bound` với cái giá là nới rộng số hạng độ tin cậy thành $3\sqrt{\log(2/\delta)/(2n)}$. Các phép kiểm tra số bên dưới sử dụng dạng thực nghiệm này.

<!--en:0615e51f-->
Kiểm tra định lý tại hai đầu thái cực luôn rất bổ ích. Với lớp đơn tử, $\mathfrak R_n=0$ và :eqref:`eq_mdl-rademacher-bound` rút gọn trực tiếp về bất đẳng thức Hoeffding một phía. Với lớp hữu hạn, bổ đề Massart khôi phục lại đúng dạng của :eqref:`eq_mdl-finite-class`, dù hằng số lỏng hơn: với 2000 cấu hình trên 10 000 mẫu, riêng số hạng độ phức tạp đã bằng $2\sqrt{2\log 2000/n}=0.078$, so với toàn bộ bán kính $0.024$ của cận hợp. Độ phức tạp Rademacher chấp nhận chịu thiệt một thừa số hằng trên các lớp hữu hạn để đổi lấy khả năng xử lý nhẹ nhàng các lớp hàm vô hạn. Đối với bộ phân loại nhị phân, đếm số cách gán nhãn thực hiện được trên $n$ điểm giúp chặn trên $\mathfrak R_n$ bởi một hằng số nhân với $\sqrt{d_{\mathrm{VC}}\log n/n}$ :cite:`boucheron2005theory`, trong đó $d_{\mathrm{VC}}$ là chiều VC ở phần chính cuốn sách – tức số điểm lớn nhất mà trên đó lớp hàm thực hiện được mọi cách gán nhãn có thể.

<!--en:c8ad57b7-->
Ở thái cực đối lập, mọi lớp hàm mất mát nhận giá trị trong $[0,1]$ đều thỏa mãn $\mathfrak R_n(\mathcal G)\le\tfrac12$. Khi dấu bằng xảy ra, số hạng độ phức tạp $2\mathfrak R_n(\mathcal G)$ bằng $1$ và cận trở nên rỗng nghĩa, cho phép rủi ro lên tới tận 100%. Đối với các bộ phân loại nhị phân nhận giá trị trong $\{-1,+1\}$ dưới mất mát 0-1 là $g(\mathbf x,y)=(1-yf(\mathbf x))/2$, độ phức tạp của lớp mất mát và độ phức tạp của lớp dự đoán có tỷ số chính xác bằng hai. Khai triển tổng tương quan cho $\sum_i\varepsilon_ig(z_i)=\tfrac12\sum_i\varepsilon_i+\tfrac12\sum_i(-\varepsilon_iy_i)f(\mathbf x_i)$. Tổng thứ nhất có kỳ vọng bằng không và không phụ thuộc vào $f$, còn với các nhãn cố định $y_i\in\{-1,+1\}$, các tích $-\varepsilon_iy_i$ lại vẫn là những dấu ngẫu nhiên cân bằng độc lập. Lấy supremum rồi lấy kỳ vọng thu được

<!--en:67c564ee-->
Vì vậy, nếu một lớp bộ dự đoán nhị phân khớp được mọi mẫu dấu trên mẫu dữ liệu, ta có $\widehat{\mathfrak R}_S(\mathcal F)=1$, hai lần độ phức tạp mất mát bằng $1$, và định lý hội tụ đều không hứa hẹn được điều gì tốt hơn tỷ lệ lỗi dưới 100%.

<!--en:5946db08-->
### Lớp hàm tuyến tính

<!--en:9430ba2d-->
Một định lý khái quát hóa chỉ hữu ích chừng nào ta tính được số hạng độ phức tạp của nó trên những lớp hàm mà ta thực sự quan tâm. Đối với các bộ dự đoán tuyến tính có chuẩn trọng số bị chặn, phép tính chỉ gói gọn trong bốn dòng, và kết quả đáng ngạc nhiên là hoàn toàn độc lập với số chiều đầu vào.

<!--en:6afe7784-->
**Mệnh đề (độ phức tạp Rademacher của lớp hàm tuyến tính bị chặn chuẩn).** *Cho $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle :
\|\mathbf w\|_2\le B\}$ và giả sử mọi đầu vào trong mẫu đều thỏa mãn $\|\mathbf x_i\|_2\le r$. Khi đó*

<!--en:80a2f5f6-->
**Chứng minh.** Supremum bên trong có biểu thức dạng đóng. Nhờ tính tuyến tính của tích vô hướng và bất đẳng thức Cauchy–Schwarz, cực đại đạt được tại vector trọng số $\mathbf w$ có độ dài $B$ hướng dọc theo tổng có dấu:

<!--en:179161aa-->
Lấy kỳ vọng theo $\boldsymbol\varepsilon$ cho đẳng thức trong mệnh đề. Để thu được cận trên, áp dụng tính lõm của hàm căn bậc hai ($\mathbb{E}\|\cdot\|\le\sqrt{\mathbb{E}\|\cdot\|^2}$) rồi khai triển bình phương chuẩn:

<!--en:034cc58d-->
Mọi số hạng chéo đều triệt tiêu vì các dấu cân bằng độc lập thỏa mãn $\mathbb{E}[\varepsilon_i\varepsilon_j]=0$ khi $i\ne j$. Nhân với $B/n$ cho kết quả $Br/\sqrt n$. $\blacksquare$

<!--en:213392f6-->
Phần (a) của :numref:`fig_mdl-gen-rademacher` minh họa bước đầu tiên của phép chứng minh này: với mọi mẫu dấu, vector trọng số tối ưu đơn giản là vector thẳng hàng với tổng có dấu của các đầu vào.

<!--en:5c54286f-->
Đáng chú ý là chỉ duy nhất một bước trong chứng minh này tạo ra độ hở. Vì đồng nhất thức $\mathbb{E}\|\sum_i\varepsilon_i\mathbf x_i\|^2=\sum_i\|\mathbf x_i\|^2$ là chính xác tuyệt đối, toàn bộ độ chênh đến từ việc thay độ dài trung bình của tổng có dấu bằng căn bậc hai trung bình bình phương độ dài. Bất đẳng thức đó rất chặt chừng nào độ dài ít biến động giữa các mẫu dấu. Với tám điểm trong hình vẽ, độ hở là 11% ($0.316$ so với $0.354$). Trong không gian hai chiều, tổng có dấu của nhiều vector đơn vị phân bố đều hành xử giống một vector Gauss hai chiều có độ dài trung bình bằng $\sqrt\pi/2\approx0.89$ lần căn trung bình bình phương độ dài, nên độ hở giữ ở mức gần 11% bất kể $n$. Tuy nhiên, sang không gian hai mươi chiều, độ dài của tổng có dấu tập trung chặt quanh giá trị căn trung bình bình phương nhờ hiện tượng vỏ cầu mỏng trong :numref:`subsec_mdl-thin-shell`, khiến độ hở giảm xuống chỉ còn khoảng 1%.

<!--en:97a7a577-->
Hãy để ý xem đại lượng nào vắng mặt trong :eqref:`eq_mdl-linear-rademacher`: số chiều đầu vào $d$ hoàn toàn không xuất hiện. Nó chỉ góp mặt gián tiếp thông qua $B$ và $r$. Trong cận này, dung lượng của mô hình tuyến tính được quyết định bởi tích giữa chuẩn trọng số và bán kính đầu vào, dù mô hình vận hành trên mười đặc trưng hay một triệu đặc trưng. Điều này mang lại cơ sở lý thuyết sáng rõ cho suy giảm trọng số (:numref:`sec_weight_decay`): giữ $\|\mathbf w\|$ nhỏ sẽ thu hẹp lớp hàm chứa mô hình sau huấn luyện. Tính chất không phụ thuộc số chiều này cũng không chỉ bó hẹp ở mô hình tuyến tính: một mạng ReLU hai tầng có trọng số tầng ra bị chặn chuẩn $\ell_1$ bởi $B_1$ và các vector trọng số tầng ẩn bị chặn chuẩn $\ell_2$ bởi $B_2$ có độ phức tạp Rademacher tối đa bằng $2B_1B_2r/\sqrt n$, bất kể độ rộng tầng ẩn (bài tập :exref:`ex_mdl-generalization-bounds-two-layer-norm-bound`).

<!--en:ec80e8a3-->
Độc giả tinh ý có thể nêu một phản biện tự nhiên: mệnh đề đòi hỏi phải ấn định bán kính $B$ *trước khi* xem dữ liệu, trong khi chuẩn của vector trọng số sau huấn luyện chỉ được biết *sau khi* huấn luyện xong. Phản biện đó hoàn toàn xác đáng, và một phép lấy cận hợp trên bậc thang các bán kính sẽ hóa giải nó. Hãy áp dụng định lý cho từng bán kính $B_j=2^j$ với xác suất thất bại $\delta_j=\delta/(j(j+1))$ (có tổng bằng $\delta$), rồi tính giá trị cận tại mức $B_j$ nhỏ nhất chứa vector trọng số đã khớp. Khi $\|\mathbf w\|>1$, cách làm này chỉ tốn tối đa hệ số $2$ ở số hạng độ phức tạp và cộng thêm một lượng phạt rất nhẹ cỡ $\sqrt{\log\log\|\mathbf w\|/n}$ (bài tập :exref:`ex_mdl-concentration-generalization-margin-bound`).

<!--en:6ea4c509-->
Còn một mắt xích cuối cùng trước khi ta biến :eqref:`eq_mdl-linear-rademacher` thành cận khái quát cho bộ phân loại tuyến tính. Định lý hội tụ đều đòi hỏi độ phức tạp của lớp hàm *mất mát* $\mathcal G$, trong khi mệnh đề của ta mới chặn lớp hàm *dự đoán* $\mathcal F$. Một hàm mất mát Lipschitz sẽ bắc cầu nối giữa hai lớp này.

<!--en:35cd9970-->
**Bổ đề (co)** :cite:`Boucheron.Lugosi.Massart.2013`. *Cho $\phi_1,\ldots,\phi_n:\mathbb{R}\to\mathbb{R}$ đều là các hàm liên tục Lipschitz với hằng số $L$. Khi đó với mọi lớp hàm $\mathcal F$ và các điểm $\mathbf x_1,\ldots,\mathbf x_n$,*

<!--en:41a6b654-->
Nói một cách giản dị, hợp thành một lớp hàm với các phép biến đổi kéo giãn khoảng cách tối đa $L$ lần chỉ có thể làm độ phức tạp Rademacher tăng lên tối đa $L$ lần. Việc cho phép mỗi hàm $\phi_i$ khác nhau chính là điều bài toán học có giám sát cần tới: tại mẫu thứ $i$, $\phi_i$ là ánh xạ $u\mapsto\ell(u,y_i)$ với nhãn $y_i$ giữ cố định. Không cần thêm điều kiện quy tâm nào, bởi cộng hằng số $c$ vào $\phi_i$ chỉ làm dịch chuyển tổng đi một lượng $c\,\varepsilon_i$ có kỳ vọng bằng không. Ta công nhận bổ đề co mà không chứng minh.

<!--en:802b4f9f-->
Định lý hội tụ đều cũng đòi hỏi hàm mất mát bị chặn trong $[0,1]$. Các hàm mất mát huấn luyện phổ biến như mất mát bản lề (hinge) hay mất mát logistic đều không bị chặn: trên lớp hàm tuyến tính bị chặn chuẩn của ta chúng có thể lên tới xấp xỉ $1+Br$, nên nếu áp dụng trực tiếp định lý thì phải chia cho mức cực đại đó để chặn một hàm mất mát đã đổi thang. Lựa chọn gọn hơn cho việc phân tích là dùng một hàm mất mát vốn đã bị chặn ngay từ đầu: *mất mát dốc trượt* (ramp loss) tác động lên lề phân loại $u=yf(\mathbf x)$,

<!--en:699da616-->
Mất mát dốc trượt bằng $1$ khi phân loại sai ($u\le0$), giảm về $0$ một khi dự đoán đúng với biên độ ít nhất bằng lề $\gamma$ ($u\ge\gamma$) và nội suy tuyến tính ở khoảng giữa. Nó chặn trên mất mát 0-1 ở khắp mọi nơi và liên tục Lipschitz với hằng số $(1/\gamma)$, như thể hiện trong :numref:`fig_mdl-gen-ramp-margin`.

<!--en:3a4471fa-->
![Hàm mất mát dốc trượt $\phi_\gamma$ (màu lam) theo biến lề $u=yf(\mathbf{x})$, đặt cạnh mất mát 0-1 là $\mathbf{1}\{u\le0\}$ (nét đứt). Hai hàm trùng nhau ngoại trừ trên khoảng $0<u<\gamma$ (tô bóng), nơi dự đoán đã đúng nhưng chưa đạt đủ lề và đường dốc đi xuống với hệ số góc $-1/\gamma$.](../img/mdl-prob-gen-ramp-margin.svg)

<!--en:b17f9931-->
Viết $\hat R_\gamma(\mathbf w)=\frac1n\sum_i\phi_\gamma(y_i\langle\mathbf w,\mathbf x_i\rangle)$ cho mất mát dốc trượt thực nghiệm trên mẫu. Khi mọi đầu vào thỏa mãn $\|\mathbf x\|\le r$, kết hợp bổ đề co với mệnh đề cho lớp hàm tuyến tính sẽ chặn độ phức tạp của lớp hàm mất mát bởi $Br/(\gamma\sqrt n)$. Thay vào :eqref:`eq_mdl-rademacher-bound` cho ta *cận lề* (margin bound): với xác suất ít nhất $1-\delta$, đồng thời với mọi $\mathbf w$ thỏa mãn $\|\mathbf w\|\le B$,

<!--en:a1badb83-->
Vế trái là tỷ lệ lỗi phân loại thực sự, còn vế phải là mất mát dốc trượt trên tập huấn luyện cộng với hai số hạng tính được. Để hình dung độ lớn của các con số này, hãy xét bối cảnh minh họa với $Br/\gamma=10$, $n=50{,}000$ và $\delta=0.05$ (chọn trước tỷ số thay vì đo trên một tập dữ liệu cụ thể). Số hạng độ phức tạp bằng $0.089$ và số hạng độ tin cậy bằng $0.005$, cộng lại bằng $0.095$. Như vậy, với $B=10\gamma/r$ cố định từ trước, bất kỳ bộ phân loại tuyến tính nào trong lớp tách được tập huấn luyện với lề $\gamma$ đều được bảo đảm với độ tin cậy 95% rằng tỷ lệ lỗi thực nằm dưới $9.5\%$. Ngược lại, ép mô hình tuyến tính khớp các nhãn ngẫu nhiên với lề $\gamma$ sẽ đẩy $Br/\gamma$ tăng vọt: vượt quá $Br/\gamma\approx10.6$ thì tổng hai số hạng phạt vượt $0.1$, và tới gần $Br/\gamma\approx110$ thì riêng số hạng độ phức tạp đã chạm mức $1$, khiến cận trở nên rỗng nghĩa.

<!--en:6129f6ce-->
### Độ phức tạp Rademacher qua các con số

<!--en:4b2cb5ac-->
Vì :eqref:`eq_mdl-linear-rademacher` biểu diễn độ phức tạp Rademacher thực nghiệm của lớp hàm tuyến tính dưới dạng kỳ vọng của một chuẩn Euclid, ta có thể ước lượng trực tiếp nó bằng cách lấy trung bình qua các vector dấu ngẫu nhiên. Dưới đây ta thực hiện phép tính này cho 50 điểm có chuẩn đơn vị trong không gian $d=2$, $20$ và $1{,}000$ chiều. Phân tích độ hở ở trên dự đoán giá trị ước lượng thấp hơn khoảng 11% so với cận $Br/\sqrt n=1/\sqrt{50}$ trong không gian hai chiều, và nằm sát trong vòng 1% dưới cận ngay khi đạt tới hai mươi chiều.

<!--en:90c584b1-->
Ước lượng Monte Carlo rơi vào khoảng $0.125$ trên mặt phẳng và nằm giữa $0.139$ và $0.141$ ở 20 cùng 1000 chiều, sát ngay dưới cận $0.141$, đúng như dự đoán. Việc tăng số chiều gấp năm mươi lần từ 20 lên 1000 giữ nguyên không đổi độ phức tạp.

<!--en:6e331220-->
Ở đầu kia của phổ dung lượng là một lớp hàm đủ giàu để *nội suy* (interpolate), nghĩa là tái tạo chính xác mọi phép gán nhãn trên mẫu huấn luyện. Hãy xét bài toán bình phương tối thiểu trên $p=2n$ đặc trưng chuẩn tắc, trong đó ma trận đặc trưng $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$ chứa các vector đặc trưng của $n$ điểm làm các hàng. Sử dụng ma trận giả nghịch đảo từ :numref:`subsec_mdl-pseudoinverse`, nghiệm $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ trả về hàm nội suy có chuẩn nhỏ nhất cho mọi vector dấu $\boldsymbol\varepsilon$, đạt tương quan bằng $1$ trên mọi mẫu dấu ngay theo cách dựng. Mệnh đề của ta cho biết quả cầu trọng số cần lớn tới mức nào để chứa toàn bộ các nghiệm khớp này: bất kỳ lớp hàm nào nội suy được mọi mẫu dấu đều phải có $\widehat{\mathfrak R}_S\ge1$, trong khi :eqref:`eq_mdl-linear-rademacher` chặn trên nó bởi $Br/\sqrt n$, nên mọi quả cầu chứa tất cả các nghiệm nội suy buộc phải thỏa mãn $Br/\sqrt n\ge1$. Các nghiệm thực tế tiến sát cận dưới này tới mức nào? Tiếp theo, ta khớp 2000 vector dấu ngẫu nhiên, so sánh chuẩn trọng số của chúng với dự đoán lý thuyết $\sqrt{n/(p-n-1)}$ (suy dẫn trong bài tập :exref:`ex_mdl-concentration-generalization-fitting-random-signs`), và tính giá trị $Br/\sqrt n$ của quả cầu nhỏ nhất bao lấy chúng.

<!--en:3bee8755-->
Mỗi nghiệm khớp có chuẩn trọng số xấp xỉ $1$, và các hàng của $\boldsymbol\Phi$ có độ dài trung bình gần $\sqrt p=10$, đặt một nghiệm điển hình ở mức $\|\mathbf w\|r/\sqrt n\approx1.4$. Qua 2000 mẫu dấu, chuẩn trọng số lớn nhất rơi vào khoảng từ $1.3$ đến $1.8$ còn hàng dài nhất nằm giữa $11$ và $12.5$, nên quả cầu bao toàn bộ 2000 nghiệm khớp có $Br/\sqrt n$ nằm giữa $2$ và $3$. Như vậy việc nội suy nhiễu thuần túy chỉ đòi hỏi mức chuẩn lớn gấp 1.5 đến 3 lần ngưỡng sàn lý thuyết: cận $Br/\sqrt n$ của lớp hàm tuyến tính vẫn gần như chặt ngay cả trong chế độ mà nó không còn mang lại thông tin bảo chứng.

<!--en:7b58756d-->
Cùng phép tính số học đó áp dụng trực tiếp cho mạng nơ-ron. Hãy xét lớp gồm tất cả các bộ phân loại mà một kiến trúc cho trước biểu diễn được. Bất cứ khi nào quá trình huấn luyện trên các dấu ngẫu nhiên $\boldsymbol\varepsilon$ tìm ra một hàm khớp chúng tại hầu hết mọi điểm, supremum trong :eqref:`eq_mdl-rademacher` đều xấp xỉ $1$ ứng với $\boldsymbol\varepsilon$ đó; nếu điều này xảy ra với các vector dấu điển hình thì bản thân độ phức tạp Rademacher cũng xấp xỉ $1$. Trong :numref:`subsec_random_labels`, một mạng MLP đã khớp nhãn ngẫu nhiên trên các ảnh huấn luyện với lỗi bằng không, phản ánh đúng các thí nghiệm phân loại ảnh của :citet:`zhang2021understanding`. (Các thí nghiệm đó thử nghiệm trên một vài phép gán nhãn với mười lớp, nên chúng là bằng chứng thực nghiệm chứ chưa phải chứng minh hình thức.) Khi ấy hai lần độ phức tạp của lớp mất mát xấp xỉ $1$, và :eqref:`eq_mdl-rademacher-bound` cho phép lỗi kiểm tra nhận bất kỳ giá trị nào. Thế nhưng chính mạng đó lại khái quát hóa rất tốt khi được huấn luyện trên nhãn thật. Do đó, cơ chế chi phối lỗi kiểm tra của mạng hoàn toàn vô hình trước mọi cận trường hợp xấu nhất lấy trên toàn bộ lớp hàm: nó phụ thuộc vào dữ liệu, bộ tối ưu và nghiệm cụ thể mà quá trình huấn luyện đi tới. Để thấy rõ cơ chế đó vận hành ra sao, ta chuyển sang một mô hình nơi nghiệm học được có thể phân tích tường minh ở dạng đóng.

<!--en:205cc8f0-->
## Nội suy và suy giảm kép

<!--en:9b28a140-->
Trong :numref:`subsec_double_descent`, chúng ta đã quét độ rộng $h$ của một mạng có tầng ẩn giữ đóng băng tại giá trị khởi tạo ngẫu nhiên. Lỗi kiểm tra tăng vọt tại $h=n$ – đúng ngưỡng nơi phép nội suy lần đầu tiên khả thi và giá trị suy biến nhỏ nhất của biểu diễn ẩn sụp xuống – rồi lại đi xuống khi $h$ tiếp tục tăng. Tại đây ta tái hiện cách dựng đó trên dữ liệu tổng hợp nơi mọi mắt xích của cơ chế đều tính được tường minh, bổ sung thêm hai thành phần vào bức tranh của phần chính cuốn sách: công thức dạng đóng cho trọng số đã khớp theo các giá trị suy biến, và phép phân rã lỗi kiểm tra thành phần do hàm mục tiêu thực gây ra cùng phần do nhiễu nhãn gây ra. Các đặc trưng có dạng $\boldsymbol\phi(\mathbf x)=\mathrm{ReLU}(\mathbf V\mathbf x)$ với ma trận ngẫu nhiên cố định $\mathbf V$, được gọi là mô hình *đặc trưng ngẫu nhiên* (random-features model) :cite:`Rahimi.Recht.2007`, và ta chỉ khớp đầu ra tuyến tính $\mathbf w$. Độc giả đọc lượt đầu có thể bỏ qua tiểu mục này mà không mất mạch nội dung của chương.

<!--en:40c58eab-->
### Nghiệm nội suy có chuẩn nhỏ nhất

<!--en:311f313e-->
Để hiểu vì sao ngưỡng nội suy $p=n$ lại có hành vi kịch tính đến vậy, hãy viết nghiệm dưới dạng đóng. Với $p$ đặc trưng và $n$ điểm huấn luyện, xếp chồng các vector đặc trưng huấn luyện làm các hàng của $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$ rồi khớp $\mathbf w=\boldsymbol\Phi^+\mathbf y$. Phía dưới $p=n$, đây là nghiệm bình phương tối thiểu thông thường; phía trên $p=n$, đây là nghiệm nội suy có chuẩn Euclid nhỏ nhất.

<!--en:47cc6269-->
Nghiệm nội suy chuẩn cực tiểu không phải một lựa chọn tùy tiện giữa vô số nghiệm nội suy: nó chính là nghiệm mà quá trình huấn luyện tìm ra. Gradient của mất mát bình phương, $\boldsymbol\Phi^\top(\boldsymbol\Phi\mathbf w-\mathbf y)$, là tổ hợp tuyến tính của các vector đặc trưng huấn luyện, nên thuật toán hạ gradient khởi phát từ $\mathbf w=\mathbf 0$ không bao giờ rời khỏi không gian hàng của $\boldsymbol\Phi$. Nghiệm nội suy duy nhất nằm trong không gian hàng đó là $\boldsymbol\Phi^+\mathbf y$, và hạ gradient hội tụ thẳng về nghiệm này mà không cần bất kỳ lượng phạt nào lên chuẩn. Thiên hướng tự nhiên khiến bộ tối ưu nghiêng về một nghiệm nhất định trong số nhiều nghiệm cùng khớp dữ liệu tốt như nhau được gọi là *thiên kiến ngầm* (implicit bias) của nó.

<!--en:349521ab-->
Phân tích giá trị suy biến soi sáng cả ba chế độ: dưới ngưỡng, ngay tại ngưỡng và vượt qua ngưỡng. Giả sử $\boldsymbol\Phi$ có hạng đầy đủ $q=\min(n,p)$ và phân tích giá trị suy biến $\boldsymbol\Phi=\sum_{i=1}^q\sigma_i\mathbf u_i\mathbf v_i^\top$ với $\sigma_1\ge\cdots\ge\sigma_q>0$. Khi đó nghiệm giả nghịch đảo là

<!--en:61f45455-->
Mỗi thành phần của $\mathbf y$ dọc theo vector suy biến trái $\mathbf u_i$ đều bị chia cho giá trị suy biến $\sigma_i$, nên giá trị suy biến nhỏ nhất $\sigma_{\min}=\sigma_q$ đóng vai trò bộ khuếch đại mạnh nhất. Bất kỳ thành phần nào của $\mathbf y$ rơi dọc theo $\mathbf u_q$ cũng đi vào $\mathbf w$ với độ phóng đại $1/\sigma_{\min}$, và sự khuếch đại này tác động lên cả nhiễu nhãn lẫn phần tín hiệu của mục tiêu thực mà bộ đặc trưng xấp xỉ kém.

<!--en:31217cda-->
Khi $p<n$, các dự đoán đã khớp $\boldsymbol\Phi\mathbf w$ đơn thuần chiếu $\mathbf y$ lên không gian con $p$ chiều sinh bởi các $\mathbf u_i$, để lại phần dư huấn luyện. Thế nhưng ngay tại $p=n$, $n$ phương đó sinh toàn bộ $\mathbb{R}^n$: phép khớp trở nên khớp khít tuyệt đối và không còn phần dư nào hấp thụ hộ thành phần được biểu diễn kém nữa. Một ma trận đặc trưng ReLU ngẫu nhiên vuông hầu chắc chắn khả nghịch nhưng hiếm khi có *điều kiện tốt*: giá trị suy biến nhỏ nhất của nó thường cực nhỏ, và theo phân tích số điều kiện trong :numref:`subsec_mdl-condition-number`, nghiệm bị bắn vọt ra rất xa dọc theo phương $\mathbf v_q$. Bổ sung thêm đặc trưng vượt qua $p=n$ trao cho ma trận thêm dư địa để sinh $\mathbb{R}^n$, giúp $\sigma_{\min}$ tăng trở lại.

<!--en:3f81429f-->
Vượt qua ngưỡng nội suy, chuẩn của nghiệm chỉ có thể giảm xuống khi ta thêm đặc trưng, miễn là các tập đặc trưng lồng nhau (mô hình $(p+1)$ đặc trưng giữ nguyên toàn bộ $p$ đặc trưng trước đó và nối thêm một đặc trưng mới). Điều này suy ra từ lập luận đệm số không của :numref:`subsec_double_descent`: gán trọng số bằng không cho đặc trưng mới sẽ biến nghiệm nội suy chuẩn cực tiểu của $p$ đặc trưng thành một nghiệm nội suy hợp lệ của $(p+1)$ đặc trưng có cùng chuẩn, nên mức chuẩn cực tiểu mới không thể lớn hơn. Lưu ý rằng tính đơn điệu này dựa vào điều kiện nội suy chính xác. Phía dưới $p=n$, nghiệm bình phương tối thiểu chưa nội suy dữ liệu và chuẩn của nó thực chất *tăng* theo $p$: trong phép quét dưới đây, chuẩn tăng từ khoảng $0.5$ tại $p=2$ lên gần $2$ tại $p=15$.

<!--en:c33a0f68-->
Cận của lớp hàm tuyến tính gợi ý một đại lượng tự nhiên cần theo dõi dọc theo phép quét: *tích dung lượng* $\|\mathbf w\|\cdot\max_i\|\boldsymbol\phi(\mathbf x_i)\|/\sqrt n$, tương ứng với $Br/\sqrt n$ của quả cầu nhỏ nhất chứa trọng số đã khớp. Ta mượn đại lượng này thuần túy như một chỉ số chẩn đoán chứ không phải cận hình thức, bởi phép quét này sử dụng mất mát bình phương trên mục tiêu hồi quy không bị chặn thay vì mất mát phân loại bị chặn. Sau ngưỡng nội suy, bán kính đặc trưng tăng theo cỡ $\sqrt p$ trong khi $\|\mathbf w\|$ co lại, nên xu hướng tổng hợp của tích này không hề hiển nhiên trước khi tính.

<!--en:2e47432d-->
### Phép quét suy giảm kép

<!--en:e42d6931-->
Hãy quan sát các đại lượng này vận động cùng nhau trên một bài toán cụ thể. Ta rút $n=40$ điểm huấn luyện từ mô hình thầy tuyến tính $y=\langle\boldsymbol\beta,\mathbf x\rangle$ trong không gian $d=15$ chiều với $\|\boldsymbol\beta\|=1$ và nhiễu nhãn Gauss có độ lệch chuẩn $0.1$. Ta dựng các đặc trưng ngẫu nhiên ReLU lồng nhau và khớp đầu ra tuyến tính qua `pinv`, thu được nghiệm bình phương tối thiểu phía dưới $p=40$ và nghiệm nội suy chuẩn cực tiểu phía trên ngưỡng đó. Ta quét $p$ từ $2$ đến $400$, bao gồm cả $p=39$, $40$ và $41$ để phân giải sắc nét đỉnh tại ngưỡng. Ở mỗi giá trị $p$, ta ghi lại MSE kiểm tra, MSE huấn luyện, $\|\mathbf w\|$, $\sigma_{\min}$ và tích dung lượng, cùng hai thành phần của lỗi kiểm tra được phân tích trong :numref:`subsec_mdl-benign-overfitting`: *phần sạch* (lỗi kiểm tra khi khớp nhãn không nhiễu) và *phần nhiễu* (lỗi kiểm tra cộng thêm do nhiễu nhãn bơm vào). Lấy trung vị qua 20 lần thử độc lập giúp các đường cong rõ ràng, dễ đọc.

<!--en:0fc6fdc4-->
Hình dưới đây vẽ trung vị của MSE kiểm tra, chuẩn nghiệm và tích dung lượng trên các trục logarit.

<!--en:8540aa71-->
Bảng dưới đây in chi tiết toàn bộ các chỉ số tại bảy số lượng đặc trưng tiêu biểu. Hai cột cuối thuộc về :numref:`subsec_mdl-benign-overfitting`, và dòng cuối cùng báo cáo mốc cơ sở cổ điển khi khớp bình phương tối thiểu trực tiếp trên đầu vào thô.

<!--en:72a78b8b-->
Bảng số liệu dễ đọc nhất khi chia làm ba chế độ: dưới ngưỡng, tại ngưỡng và vượt qua ngưỡng.

<!--en:94b8a861-->
*Dưới ngưỡng*, mô hình hành xử theo lối cổ điển với ít tham số hơn số điểm huấn luyện. Lỗi kiểm tra ban đầu giảm từ khoảng $1$ ở $p=2$ xuống chừng $0.65$–$0.85$ quanh $p=15$, rồi leo lên lại khi $p$ tiến gần $40$, vạch nên đường cong chữ U cổ điển quen thuộc. Cần nhấn mạnh hai lưu ý trước khi đem bất cứ kết quả nào ra so sánh với chế độ này. Thứ nhất, ngay cả tại điểm tốt nhất, phép khớp cổ điển này vẫn rất yếu: mục tiêu có phương sai bằng $1$ (tức sai số khi luôn dự đoán bằng không), nên đáy của đường chữ U cũng chỉ gọt bớt tối đa khoảng một phần ba phương sai. Thứ hai, tồn tại một mô hình cổ điển tốt hơn hẳn. Vì hàm thầy thực sự tuyến tính theo 15 đầu vào thô, bình phương tối thiểu thông thường ngay trên các đầu vào thô đó đạt lỗi kiểm tra kỳ vọng $0.01\cdot15/(40-15-1)\approx0.006$ (phương sai nhiễu nhân với $d/(n-d-1)$ tại $d=15$), được xác nhận bởi dòng cuối cùng của kết quả in ra. Mô hình đặc trưng ngẫu nhiên chịu thiệt ngay từ thiết kế: nó buộc phải tái tạo một hàm tuyến tính từ các gờ gãy ReLU, và bốn mươi điểm là quá ít cho nhiệm vụ ấy.

<!--en:2a9de28e-->
*Tại ngưỡng*, ba cột biến động đồng bộ với nhau. Lỗi huấn luyện lao dốc từ vài lần $10^{-3}$ tại $p=38$ xuống khoảng $10^{-28}$, tức nội suy chính xác tới giới hạn dấu phẩy động. Cùng lúc đó, giá trị suy biến nhỏ nhất tụt xuống khoảng $0.01$–$0.04$, nhỏ hơn gấp nhiều lần so với tại $p=38$ hay $p=42$. Vì :eqref:`eq_mdl-svd-interpolant` chia cho $\sigma_{\min}$, nghiệm lập tức bùng nổ: $\|\mathbf w\|$ nhảy vọt lên khoảng từ $10$ đến $30$, còn MSE kiểm tra vọt lên mức từ $10$ đến $70$, cao hơn đáy đường chữ U từ một đến hai bậc độ lớn. Các khoảng dao động này rộng vì đỉnh có phân phối đuôi nặng, giống hệt ma trận Gauss vuông nơi $\mathbb{E}[1/\sigma_{\min}^2]=\infty$; ngay cả trung vị qua 20 lần thử vẫn dao động đáng kể giữa các lần chạy.

<!--en:4046b56c-->
*Vượt qua ngưỡng*, mọi đại lượng vừa vọt lên đều hạ xuống trở lại. Giá trị suy biến nhỏ nhất phục hồi lên khoảng $2.8$ tại $p=400$. Đúng như lập luận đệm số không bảo đảm, $\|\mathbf w\|$ giảm đơn điệu trong từng lần thử riêng lẻ (chứ không chỉ trên trung vị), xuống khoảng $0.4$. MSE kiểm tra đi xuống theo, còn khoảng $0.2$ tại $p=80$ và $0.04$–$0.07$ tại $p=400$. Trong khi đó, một cột hoàn toàn câm lặng: lỗi huấn luyện nằm im ở mức 0 (sai khác làm tròn dấu phẩy động) tại mọi nơi phía sau $p=40$, nên không một tiêu chí nào chỉ dựa vào mất mát huấn luyện phân biệt nổi $p=42$ với $p=400$, mặc dù lỗi kiểm tra của chúng chênh nhau hơn một bậc độ lớn. Chuẩn nghiệm, $\sigma_{\min}$ và tích dung lượng đều phân biệt rõ hai mô hình này.

<!--en:e1f9c350-->
Vậy phép quét này thực sự chứng minh điều gì? Ít hơn những gì đường cong đầy kịch tính kia dễ khiến ta lầm tưởng thoạt đầu. Bên trong họ lồng nhau của các đặc trưng ngẫu nhiên, mô hình rộng nhất đánh bại mọi mô hình hẹp hơn – kể cả mô hình dưới tham số tốt nhất – khoảng mười lần, ngay cả khi đã vượt rất xa điểm mà nó ghi nhớ toàn bộ nhiễu nhãn. Đó là một hiện tượng có thật và đáng kinh ngạc. Thế nhưng nó vẫn thua bình phương tối thiểu thông thường trên đầu vào thô thêm mười lần nữa. Liệu một mô hình nội suy có vượt qua được một mô hình nhỏ được đặc tả đúng hay không là câu hỏi hoàn toàn khác, và ở đây câu trả lời là không.

<!--en:8fd4a639-->
Tích dung lượng đạt đỉnh quanh mức từ 10 đến 35 tại $p=40$ rồi giảm về khoảng $1.2$–$1.3$ tại $p=400$. Nó phản chiếu hình dáng đường cong kiểm tra, nhưng ta không nên nhầm lẫn nó với một chứng chỉ khái quát hóa: không có định lý nào trong mục này bao phủ mất mát bình phương không bị chặn, tích này không bất biến khi co giãn mục tiêu, và $B$ được đọc ra từ nghiệm đã khớp thay vì ấn định trước khi xem dữ liệu.

<!--en:206b889c-->
Cuối cùng, nhiễu nhãn *không phải* thủ phạm gây ra đỉnh vọt. Chạy lại phép quét với `noise = 0` vẫn tạo ra một đỉnh cao gần như y hệt, và bảng số liệu chỉ rõ lý do: tại $p=40$, phần sạch của lỗi kiểm tra vốn đã lớn hơn phần nhiễu, thường gấp vài lần. Vì hàm thầy tuyến tính không thể viết thành tổ hợp hữu hạn của các đặc trưng ReLU, sai số xấp xỉ dọc theo $\mathbf u_q$ chính là đại lượng bị chia cho $\sigma_{\min}$. Nếu ta thay hàm thầy bằng một tổ hợp tuyến tính chính xác của mười đặc trưng đầu tiên và bỏ nhiễu đi, đỉnh vọt biến mất hoàn toàn (bài tập :exref:`ex_mdl-generalization-bounds-square-case`).

<!--en:fdd6b019-->
### Quá khớp lành tính

<!--en:f1bc5ab2-->
Còn lại một câu đố cuối cùng. Tại $p=400$, mô hình nội suy từng nhãn huấn luyện nhiễu với phần dư bằng không, nhưng lại đạt lỗi kiểm tra thấp nhất trên toàn dải quét. Vì sao việc khớp khít nhiễu lại gây thiệt hại ít đến vậy ở chế độ này?

<!--en:9e2591f8-->
Ta có thể trả lời bằng cách tách lỗi kiểm tra thành hai phần tính được. Viết nhãn huấn luyện có nhiễu dưới dạng $\mathbf y=\mathbf y_0+\boldsymbol\xi$, trong đó $\mathbf y_0$ là nhãn không nhiễu còn $\boldsymbol\xi$ là nhiễu độc lập có phương sai $\sigma_\xi^2=0.01$ trên mỗi mẫu. Nhờ tính tuyến tính của giả nghịch đảo, $\mathbf w=\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi^+\boldsymbol\xi$, nên dự đoán trên tập kiểm tra tách thành $\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\boldsymbol\xi$. Vì $\boldsymbol\xi$ có kỳ vọng bằng không, số hạng chéo triệt tiêu khi lấy kỳ vọng, để lại phân rã chính xác của kỳ vọng MSE kiểm tra trên $n_{\mathrm{te}}$ điểm kiểm tra:

<!--en:759513ff-->
Hai cột `clean` và `noise` trong bảng của ta in ra hai số hạng này. Tại $p=40$, phần nhiễu vào khoảng từ $1$ đến $4$ (lớn gấp một trăm lần trở lên so với phương sai nhiễu nhãn $0.01$), còn phần sạch thậm chí còn lớn hơn thế. Sang tới $p=42$ phần nhiễu rơi xuống vài phần mười, tại $p=80$ còn khoảng $0.02$, và tại $p=400$ giảm xuống ngay dưới $0.01$. Trên cùng chặng đó, phần sạch giảm từ khoảng 8–60 ở đỉnh xuống khoảng $0.05$ tại $p=400$, cho thấy phần lớn sự cải thiện sau ngưỡng nội suy đến từ việc xấp xỉ hàm mục tiêu tốt hơn.

<!--en:24508430-->
Vì sao phép chia cho các giá trị suy biến nhỏ – chính cơ chế từng gây ra đỉnh vọt ở $p=40$ – lại trở nên gần như vô hại ở $p=400$? Theo :eqref:`eq_mdl-svd-interpolant`, một thành phần nhiễu dọc theo $\mathbf u_i$ đi vào trọng số với hệ số $1/\sigma_i$ dọc theo $\mathbf v_i$, và làm lệch dự đoán kiểm tra tỷ lệ với thành phần của đặc trưng kiểm tra dọc theo $\mathbf v_i$. Sử dụng $\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\|_F^2=\sum_i\|\boldsymbol\Phi_{\mathrm{te}}\mathbf v_i\|^2/\sigma_i^2$ cùng với $\sigma_i^2=\|\boldsymbol\Phi\mathbf v_i\|^2$, phần nhiễu khi $p\ge n$ mang dạng biểu diễn rất giàu sức gợi mở:

<!--en:d7d7a973-->
tức phương sai nhiễu nhân với trung bình của tỷ số giữa năng lượng bình phương trung bình của đặc trưng kiểm tra và năng lượng bình phương trung bình của đặc trưng huấn luyện dọc theo từng phương suy biến phải $\mathbf v_i$. Một giá trị suy biến rất nhỏ $\sigma_i$ chỉ gây rắc rối khi các đầu vào kiểm tra mang năng lượng đáng kể theo đúng phương đó. Tại $p=n$, giá trị $\sigma_{\min}$ tí hon là tai nạn ngẫu nhiên của bốn mươi điểm huấn luyện: dọc theo $\mathbf v_q$, bình phương trung bình của đặc trưng kiểm tra thường lớn gấp hàng nghìn lần đặc trưng huấn luyện. Ngược lại, tại $p=400$, một giá trị $\sigma_i$ nhỏ đánh dấu phương mà bản thân các đặc trưng vốn đã nhỏ trên cả điểm huấn luyện lẫn điểm kiểm tra. Hai cột cuối của bảng xác nhận điều này: `ratio_q` (dọc theo $\mathbf v_q$) chỉ khoảng $2$, còn `ratio` (trung bình trên mọi phương) nằm ngay dưới $1$, nghĩa là mẫu số nhỏ đã được triệt tiêu bởi tử số nhỏ. Đây chính là ý nghĩa mà theo đó hiện tượng quá khớp được gọi là *lành tính* (benign). Lưu ý rằng lành tính nghĩa là *bị chặn*, chứ không phải bằng không: tại $p=400$, các dự đoán vẫn mang sai số xấp xỉ phương sai của một nhãn huấn luyện có nhiễu.

<!--en:2c3e834c-->
:citet:`Bartlett.Long.Lugosi.Tsigler.2020` phát biểu chính xác hiện tượng này cho hồi quy tuyến tính thông qua hai hạng hiệu dụng của ma trận hiệp phương sai đầu vào, được tính trực tiếp trong bài tập :exref:`ex_mdl-concentration-generalization-benign-spectra`. Trong mạng nơ-ron sâu, bản thân các đặc trưng cũng được học và phổ của chúng tiến hóa suốt quá trình huấn luyện, nên một lý thuyết từ nguyên lý đầu tiên dự đoán được lỗi kiểm tra của mạng sau huấn luyện hiện vẫn nằm ngoài tầm với. Mọi cận hình thức trong mục này đều bao phủ hàm xấu nhất trong một lớp hàm được chọn trước khi nhìn thấy dữ liệu, trong khi bộ dự đoán mà ta triển khai lại là nghiệm cụ thể do bộ tối ưu tìm ra. Thu hẹp khoảng cách đó bằng những bảo đảm phụ thuộc vào cả thuật toán lẫn dữ liệu thay vì chỉ riêng lớp hàm là câu hỏi mở trung tâm mà mục này để lại.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:ef788a32-->
Một cận tập trung cho hàm đơn lẻ được cố định trước khi có dữ liệu không bao phủ được mô hình được chọn vì đạt điểm cao nhất trên mẫu. Hội tụ đều khép lại khoảng trống đó bằng cách chặn đồng thời sai số ước lượng của mọi hàm trong lớp. Đối với lớp hữu hạn $\mathcal F$, bất đẳng thức Hoeffding và cận hợp thực hiện điều này với chi phí tăng thêm $\log|\mathcal F|/(2t^2)$ mẫu ở ngưỡng dung sai $t$. Đối với các lớp vô hạn, phép đối xứng hóa bằng mẫu ma đưa độ chênh lệch trường hợp xấu nhất về mức tương quan với các dấu ngẫu nhiên, cộng thêm hai lần độ phức tạp Rademacher của lớp mất mát vào rủi ro thực nghiệm. Với các mô hình tuyến tính bị chặn chuẩn ($\|\mathbf w\|_2\le B$, $\|\mathbf x_i\|_2\le r$), độ phức tạp này tối đa bằng $Br/\sqrt n$, không phụ thuộc vào số chiều. Hội tụ đều chạm tới ranh giới của nó trên những lớp hàm đủ linh hoạt để nội suy các mẫu dấu tùy ý, chẳng hạn các mạng sâu khớp được nhãn ngẫu nhiên, nơi cận trở nên rỗng nghĩa. Phép quét đặc trưng ngẫu nhiên của ta minh họa vì sao khái quát hóa vẫn có thể thành công trong chế độ đó: lỗi kiểm tra tăng vọt tại nơi $\sigma_{\min}$ sụp đổ và giảm xuống khi nghiệm nội suy chuẩn cực tiểu co nhỏ lại – tức những tính chất thuộc về nghiệm học được chứ không phải của toàn bộ lớp hàm.

<!--en:2294243a-->
## Bài tập

<!--en:a03642eb-->
1. **Bất đẳng thức McDiarmid.** ● Bất đẳng thức của :citet:`McDiarmid.1989` mở rộng bất đẳng thức Hoeffding từ tổng sang các hàm có *sai phân bị chặn*. Giả sử việc chỉ thay đổi đối số thứ $i$ của $g(x_1,\ldots,x_n)$ làm giá trị hàm dịch chuyển tối đa $c_i$, và $X_1,\ldots,X_n$ độc lập với nhau. Khi đó

   $$P\bigl(g(X_1,\ldots,X_n)-\mathbb{E}[g(X_1,\ldots,X_n)]\ge t\bigr)\le\exp\left(-\frac{2t^2}{\sum_{i=1}^n c_i^2}\right),$$

   và cùng cận đó cũng đúng cho đuôi dưới. Hãy công nhận mệnh đề này; chứng minh của nó sử dụng martingale.
    1. Hãy suy ra lại bất đẳng thức Hoeffding cho trung bình cộng của các biến độc lập $X_i\in[a_i,b_i]$ từ kết quả trên.
    1. Đặt $\Phi(S)=\sup_{g\in\mathcal G}\bigl(R(g)-\hat R_S(g)\bigr)$ cho lớp hàm mất mát $\mathcal G$ nhận giá trị trong $[0,1]$. Hãy chứng minh $\Phi$ có sai phân bị chặn với $c_i=1/n$. Hãy kết hợp bất đẳng thức McDiarmid với cận đối xứng hóa $\mathbb{E}_S[\Phi(S)]\le 2\mathfrak R_n(\mathcal G)$ trong bài để suy ra :eqref:`eq_mdl-rademacher-bound`.
    1. Đối với dữ liệu trong $[0,1]$, trung bình mẫu có sai phân bị chặn bằng $1/n$. Hãy dựng một mẫu có kích thước lẻ $n$ trong $[0,1]$ sao cho chỉ thay đổi một điểm cũng làm trung vị mẫu dịch chuyển tới $1$. Điều này kéo theo hệ quả gì đối với việc dùng bất đẳng thức McDiarmid để đặt thanh sai số cho ước lượng bootstrap của trung vị trong :numref:`sec_mdl-statistics`?
   :exlabel:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`

<!--en:89033090-->
1. **Bổ đề Massart và quả cầu $\ell_1$.** ● Bổ đề Massart cho lớp hữu hạn và độ phức tạp Rademacher của các lớp hàm tuyến tính bị chặn chuẩn $\ell_1$ đều dựa trên chung một cận cho kỳ vọng giá trị lớn nhất của các biến dưới Gauss.
    1. Cho $Z_1,\ldots,Z_N$ là các biến quy tâm và dưới Gauss với tham số phương sai đại diện $\sigma^2$, nghĩa là $\mathbb{E}[e^{\lambda Z_j}]\le e^{\lambda^2\sigma^2/2}$ với mọi $\lambda$, nhưng không nhất thiết độc lập. Hãy chứng minh $\mathbb{E}[\max_j Z_j]\le\sigma\sqrt{2\log N}$ bằng cách chặn trên $e^{\lambda \mathbb{E}[\max_j Z_j]}$ bởi $\sum_j \mathbb{E}[e^{\lambda Z_j}]$ rồi tối ưu hóa theo $\lambda>0$. Từ đó hãy suy ra bổ đề Massart, $\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$, cho lớp hữu hạn nhận giá trị trong $[-1,1]$.
    1. Cho $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle:
       \|\mathbf w\|_1\le B\}$ và $\|\mathbf x_i\|_\infty\le r$ với mọi $i$. Hãy làm theo chứng minh của :eqref:`eq_mdl-linear-rademacher`, dùng tính đối ngẫu $\sup_{\|\mathbf w\|_1\le B}\langle\mathbf w,\mathbf
       v\rangle=B\|\mathbf v\|_\infty$ thay cho bất đẳng thức Cauchy–Schwarz, để chứng minh $\widehat{\mathfrak R}_S(\mathcal F)\le Br\sqrt{2\log(2d)/n}$. Vì sao số chiều $d$ lúc này lại xuất hiện, và vì sao nó chỉ xuất hiện dưới hàm logarit?
    1. Giả sử các đầu vào nằm trong $\{-1,+1\}^d$ và vector trọng số mục tiêu có $k$ phần tử khác không, mỗi phần tử bằng $\pm1$. Hãy so sánh cận ở ý (b) với :eqref:`eq_mdl-linear-rademacher`, mỗi cận lấy tại bán kính $B$ nhỏ nhất chứa mục tiêu. Với những giá trị $k$ nào thì cận $\ell_1$ nhỏ hơn khi $d=10^4$?
   :exlabel:`ex_mdl-concentration-generalization-massart-l1`

<!--en:0eb0b0ad-->
1. **Cận lề.** ● Cho $\mathcal F=\{\mathbf x\mapsto\langle\mathbf
   w,\mathbf x\rangle:\|\mathbf w\|_2\le B\}$ với $\|\mathbf x\|_2\le r$, nhãn $y\in\{-1,+1\}$ và hàm mất mát dốc trượt $\phi_\gamma(u)=\min\{1,\max\{0,1-u/\gamma\}\}$ với $\gamma>0$ cố định tác động lên lề $u=yf(\mathbf x)$.
    1. Hãy chứng minh $\phi_\gamma(yf(\mathbf x))$ luôn lớn hơn hoặc bằng mất mát 0-1 là $\mathbf 1\{yf(\mathbf x)\le 0\}$ và $\phi_\gamma$ liên tục Lipschitz với hằng số $(1/\gamma)$. Hãy chứng minh việc nhân từng dự đoán $f(\mathbf x_i)$ với nhãn cố định $y_i$ không làm thay đổi $\widehat{\mathfrak R}_S(\mathcal F)$.
    1. Hãy kết hợp ý (a), bổ đề co :eqref:`eq_mdl-contraction`, :eqref:`eq_mdl-rademacher-bound` và :eqref:`eq_mdl-linear-rademacher` để thu được :eqref:`eq_mdl-margin-bound`. Với $n=50{,}000$ và $\delta=0.05$, hãy tìm tỷ số $Br/\gamma$ lớn nhất để tổng của số hạng độ phức tạp và số hạng độ tin cậy vẫn nằm dưới $0.1$.
    1. Cận trên đúng cho bán kính $B$ cố định trước khi rút dữ liệu, trong khi chuẩn của vector trọng số sau huấn luyện chỉ biết được sau đó. Hãy áp dụng cận với bán kính $B_j=2^j$ và mức tin cậy $\delta_j=\delta/(j(j+1))$ cho mọi $j\ge1$, rồi lấy cận hợp theo $j$. Hãy phát biểu cận đúng cho vector trọng số có $\|\mathbf w\|>1$ được chọn sau khi xem dữ liệu. Hãy chứng minh quyền tự do chọn bán kính chỉ làm tăng số hạng độ phức tạp tối đa hệ số $2$ và cộng thêm một số hạng cỡ $\sqrt{\log\log\|\mathbf w\|/n}$.
   :exlabel:`ex_mdl-concentration-generalization-margin-bound`

<!--en:4f5adf8b-->
1. [code] **Khớp các dấu ngẫu nhiên.** ● Ô mã thứ hai của :numref:`subsec_mdl-coin-flips-code` khớp $2{,}000$ vector dấu $\boldsymbol\varepsilon\in\{-1,+1\}^n$ bằng $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ trên $p=2n$ đặc trưng chuẩn tắc và đo chuẩn của các nghiệm khớp.
    1. Cho $p<n$ và giả sử $\boldsymbol\Phi$ có hạng cột đầy đủ. Hãy chứng minh tương quan $\frac1n\sum_i\varepsilon_i(\boldsymbol\Phi\mathbf w)_i$ có kỳ vọng bằng $p/n$ theo các dấu ngẫu nhiên. Lưu ý ma trận $\boldsymbol\Phi\boldsymbol\Phi^+$ là một phép chiếu.
    1. Cho $p>n$, gọi $r$ là chuẩn hàng lớn nhất của $\boldsymbol\Phi$, và chọn $B$ đủ lớn để lớp $\{\|\mathbf w\|\le B\}$ chứa một nghiệm nội suy cho mọi vector dấu. Hãy giải thích vì sao khi đó $Br/\sqrt n$ không thể nhỏ hơn $1$. Với ma trận chuẩn tắc $\boldsymbol\Phi$ khi $p>n+1$, ta có $\mathbb{E}[(\boldsymbol\Phi\boldsymbol\Phi^\top)^{-1}]=\mathbf I_n/(p-n-1)$. Hãy dùng đồng nhất thức này để dự đoán giá trị điển hình của $\|\mathbf w\|$, cũng như giá trị điển hình của $\|\mathbf w\|$ nhân với chuẩn hàng điển hình của $\boldsymbol\Phi$ rồi chia cho $\sqrt n$, như các hàm theo $p$ và $n$.
    1. Hãy chạy lại ô mã với $n=50$ cho $p\in\{10,25,45,55,100,400,1000\}$ (khi $p<n$, hãy in mức tương quan thay cho chuẩn) rồi đối chiếu với ý (a) và (b). Điều gì xảy ra với đại lượng dung lượng ở ý (b) khi $p\to\infty$, và vì sao phiên bản dùng chuẩn hàng lớn nhất vẫn nằm trên mức $1$?
   :exlabel:`ex_mdl-concentration-generalization-fitting-random-signs`

<!--en:dbecd714-->
1. [code] **Tấn công bảng xếp hạng.** ●● Một bảng xếp hạng báo cáo mất mát 0-1 của từng vector nhãn được nộp lên trên tập giữ riêng gồm $n=4{,}000$ mẫu có nhãn $\mathbf y\in\{0,1\}^n$. Đòn *tấn công tăng cường* của :citet:`Blum.Hardt.2015` không dùng bất kỳ tri thức nào về tác vụ: nộp $k$ vector nhãn ngẫu nhiên đều, giữ lại những vector có mất mát báo cáo tối đa $\tfrac12$, rồi nộp kết quả bỏ phiếu đa số theo từng tọa độ của chúng. Trên dữ liệu mới, phép bỏ phiếu đa số này có mất mát đúng bằng $\tfrac12$.
    1. Hãy lập trình đòn tấn công trên với $\mathbf y$ ngẫu nhiên đều và $k\in\{10,30,100,300,1000,3000\}$, rồi ghi lại mất mát báo cáo của nghiệm bỏ phiếu đa số. Hãy so sánh khoảng cách từ giá trị đó tới $\tfrac12$ với độ lệch mà :eqref:`eq_mdl-finite-class` cho phép đối với một tập đăng ký trước gồm $k+1$ mô hình tại $\delta=0.05$. Bắt đầu từ giá trị $k$ nào thì đòn tấn công vượt quá độ lệch cho phép này, và nó đã vi phạm giả thiết nào của mệnh đề?
    1. :citet:`Blum.Hardt.2015` chứng minh mất mát báo cáo có cỡ $\tfrac12-\Omega(\sqrt{k/n})$ nhưng không nêu hằng số cụ thể. Hãy suy dẫn hằng số đó một cách định lượng bằng các xấp xỉ Gauss: ước lượng độ đồng thuận vượt trội kỳ vọng với $\mathbf y$ của một vector được giữ lại, sau đó tính xác suất đa số trong khoảng $k/2$ vector như vậy dự đoán đúng trên một tọa độ. Hãy so sánh hằng số tìm được với số liệu đo ở ý (a).
    1. Cơ chế *Ladder* của :citet:`Blum.Hardt.2015` chỉ công bố điểm số mới khi lượt nộp đánh bại kỷ lục đã công bố trước đó vượt quá một bước ngưỡng $\eta$, làm tròn kết quả theo bội của $\eta$, và ngược lại chỉ lặp lại điểm cũ. Trước cơ chế Ladder, kẻ tấn công chỉ giữ lại được những vector làm giảm điểm công bố. Hãy lập trình cả hai cho $\eta\in\{0.005,0.01\}$ và $k\in\{100,1000,3000\}$. Nghiệm bỏ phiếu đa số lúc này xuống thấp dưới $\tfrac12$ được bao nhiêu, và con số đó so với độ lệch ở ý (a) như thế nào?
   :exlabel:`ex_mdl-concentration-generalization-leaderboard-attack`

<!--en:dcb17416-->
1. [code] **Trường hợp ma trận vuông.** ● Sử dụng phép quét của thí nghiệm suy giảm kép trong :numref:`subsec_mdl-double-descent-example`.
    1. Hãy chỉ ra từ các giá trị chuẩn đã lưu rằng tính đơn điệu lồng nhau không còn đúng ở phía dưới ngưỡng, và giải thích vì sao lập luận đệm số không không áp dụng được ở chế độ đó.
    1. Tại $p=n$, hãy phân rã $\mathbf w$ theo :eqref:`eq_mdl-svd-interpolant`. Hãy báo cáo giá trị trung vị qua các lần thử của hệ số $|\langle\mathbf u_n,\mathbf y\rangle|/\sigma_{\min}$ dọc theo phương suy biến nhỏ nhất đặt cạnh $\|\mathbf w\|$. Riêng một phương duy nhất này chiếm tỷ phần bao nhiêu trong chuẩn nghiệm?
    1. Hãy chạy lại phép quét với `noise = 0`. Sau đó thay hàm thầy bằng mục tiêu $y=\langle\mathbf c,\boldsymbol\phi_{1:10}(\mathbf x)\rangle$ là tổ hợp chính xác của mười đặc trưng đầu tiên với $\|\mathbf c\|=1$ và không có nhiễu. Hãy mô tả hai đường cong thu được. Trong mỗi trường hợp, $\sigma_{\min}$ chia cho đại lượng nào? Vì sao nghiệm nội suy chuẩn cực tiểu lại trở nên *tệ hơn* khi thêm đặc trưng nếu mục tiêu chỉ dùng đúng mười đặc trưng đầu?
    1. Hãy cộng thêm nhiễu nhãn có độ lệch chuẩn $0.1$ vào mục tiêu của ý (c). Lúc này lỗi kiểm tra cao nhất ở đâu, đỉnh vọt đó so với phương sai nhiễu ra sao và lỗi đạt mức thấp nhất ở đâu?
   :exlabel:`ex_mdl-generalization-bounds-square-case`

<!--en:149b7556-->
1. [extended] **Phổ lành tính.** ●● :citet:`Bartlett.Long.Lugosi.Tsigler.2020` đặc trưng hóa khi nào nghiệm nội suy chuẩn cực tiểu trong hồi quy tuyến tính có rủi ro dư nhỏ – tức cơ chế mà :numref:`subsec_mdl-benign-overfitting` đã mô tả bằng lời. Cho $\mathbf x\sim\mathcal N(\mathbf 0,\boldsymbol\Sigma)$ với $\boldsymbol\Sigma=\operatorname{diag}(\lambda_1,\ldots,\lambda_p)$ và $\lambda_1\ge\lambda_2\ge\cdots$, đặt $y=\langle\boldsymbol\theta^*,\mathbf x\rangle+\xi$ với $\xi\sim\mathcal N(0,\sigma^2)$, xếp chồng $n<p$ đầu vào huấn luyện thành $\mathbf X\in\mathbb R^{n\times p}$ và đặt $\hat{\boldsymbol\theta}=\mathbf X^+\mathbf y$. Rủi ro dư bằng $(\hat{\boldsymbol\theta}-\boldsymbol\theta^*)^\top\boldsymbol\Sigma
   (\hat{\boldsymbol\theta}-\boldsymbol\theta^*)$.
    1. Hãy chứng minh kỳ vọng theo nhiễu của rủi ro dư bằng tổng của số hạng độ chệch $\boldsymbol\theta^{*\top}(\mathbf I-\mathbf P)\boldsymbol\Sigma
       (\mathbf I-\mathbf P)\boldsymbol\theta^*$ với $\mathbf P=\mathbf X^+\mathbf X$, và số hạng phương sai $\sigma^2\operatorname{tr}\bigl((\mathbf X^+)^\top\boldsymbol\Sigma
       \mathbf X^+\bigr)$. Hãy lập trình cả hai số hạng này; không cần dùng tập kiểm tra.
    1. Hai hạng hiệu dụng trong bài báo là $\rho_k=\sum_{i>k}\lambda_i/\lambda_{k+1}$ và $\varrho_k=\bigl(\sum_{i>k}\lambda_i\bigr)^2/\sum_{i>k}\lambda_i^2$. Gọi $k^*$ là chỉ số $k$ nhỏ nhất thỏa mãn $\rho_k\ge bn$; khi đó số hạng phương sai có cỡ $\sigma^2(k^*/n+n/\varrho_{k^*})$ sai khác các hằng số; hãy lấy $b=1$. Sử dụng $n=100$, $\sigma=1$, năm phương mạnh có $\lambda_i=1$ chứa vector chuẩn đơn vị $\boldsymbol\theta^*$, cùng $q$ phương yếu mỗi phương có $\lambda_i=1/q$ với $q\in\{100,300,10^3,3\cdot10^3,10^4\}$. Hãy so sánh phương sai đo được với $\sigma^2(k^*/n+n/\varrho_{k^*})$. Điều gì xảy ra tại $q=100$, và vì sao?
    1. Hãy lặp lại thí nghiệm với phổ luật lũy thừa $\lambda_i=i^{-\alpha}$ cắt cụt tại $p=40n$, ứng với $\alpha\in\{0.5,1,2\}$, $\boldsymbol\theta^*=\mathbf e_1$ và $n\in\{50,100,200,400\}$. Với những phổ nào thì rủi ro dư giảm theo $n$? Với các phổ còn lại, thành phần độ chệch hay thành phần phương sai thất bại, và các đại lượng $\rho_0/n$, $k^*/n$ cùng $n/\varrho_{k^*}$ phản ánh điều đó như thế nào?
   :exlabel:`ex_mdl-concentration-generalization-benign-spectra`

<!--en:ff65f71d-->
1. **Chuẩn quyết định chứ không phải độ rộng: mạng hai tầng.** ●● Xét $\mathcal F_1=\{\mathbf x\mapsto\mathrm{ReLU}(\langle\mathbf v,\mathbf x\rangle):\|\mathbf v\|_2\le B_2\}$ và $\mathcal F_2=\{\mathbf x\mapsto\sum_{j=1}^hw_j\,\mathrm{ReLU}(\langle\mathbf v_j,\mathbf x\rangle):\|\mathbf w\|_1\le B_1,\ \|\mathbf v_j\|_2\le B_2\}$ trên các điểm thỏa mãn $\|\mathbf x_i\|\le r$.
    1. Hãy chứng minh $\widehat{\mathfrak R}_S(\mathcal F_1)\le B_2r/\sqrt n$.
    1. Hãy chứng minh $\mathcal F_2$ nằm trong $B_1$ lần bao lồi của $\mathcal F_1\cup(-\mathcal F_1)$, và việc lấy bao lồi của một lớp hàm không làm thay đổi độ phức tạp Rademacher thực nghiệm của nó. Gợi ý: $\sum_jw_jf_j=\|\mathbf w\|_1\sum_j\frac{|w_j|}{\|\mathbf w\|_1}(\pm f_j)$.
    1. Sử dụng $0\in\mathcal F_1$, hãy chứng minh $\mathbb{E}_{\boldsymbol\varepsilon}\sup_{f\in\mathcal F_1}|\sum_i\varepsilon_if(\mathbf x_i)|\le2n\,\widehat{\mathfrak R}_S(\mathcal F_1)$, từ đó kết luận $\widehat{\mathfrak R}_S(\mathcal F_2)\le2B_1B_2r/\sqrt n$.
    1. Độ rộng $h$ không xuất hiện trong cận. Cận này nói lên điều gì về suy giảm trọng số trên cả hai tầng? Vì sao nó không giải thích được thí nghiệm nhãn ngẫu nhiên trong :numref:`subsec_random_labels`?
   :exlabel:`ex_mdl-generalization-bounds-two-layer-norm-bound`

<!--en:05c394e3-->
[Thảo luận](https://d2l.discourse.group/t/36863)

<!--en:30f784c5-->
Cận khái quát, đối xứng hóa và độ phức tạp Rademacher<br>**hội tụ đều · cận hợp · đối xứng hóa bằng mẫu ma · độ phức tạp Rademacher · cận lề · suy giảm kép và quá khớp lành tính**

<!--en:dcb2c367-->
::: {.slide title="Đồng xu tốt nhất trong 1000 đồng xu cân bằng cho 66 mặt ngửa"}

<!--en:81f68873-->
[Động lực và độ chệch chọn mẫu]{.kicker}

<!--en:dc098f08-->
- **Một đồng xu được chỉ định trước ($m = 100$ lần tung):** Theo bất đẳng thức Hoeffding, một đồng xu cân bằng rơi vào khoảng $50 \pm 13.6$ mặt ngửa ($[37, 63]$) với xác suất ít nhất $95\%$ (chính xác là $99.3\%$).

<!--en:67fec8a6-->
- **Chọn người chiến thắng trong $k = 1{,}000$ đồng xu cân bằng:** Dù từng đồng xu riêng lẻ chỉ vượt quá $63$ mặt ngửa với xác suất $0.0033$, trong $1{,}000$ đồng xu trung bình vẫn có khoảng $3.3$ đồng xu vượt ngưỡng đó.

<!--en:464dbc26-->
- **Dao động thuần túy trông hệt như tín hiệu:** Đồng xu thắng cuộc thường đạt **$66$ mặt ngửa** ($[64, 69]$ trong $90\%$ số lượt thử) mặc dù mọi đồng xu đều hoàn toàn cân bằng.

<!--en:d3f8992d-->
::: {.slide title="Mô phỏng lời nguyền của người chiến thắng khi chọn mô hình"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:3a274c7d-->
Lặp lại thí nghiệm $1{,}000$ đồng xu $2{,}000$ lần cho thấy dải tin cậy $95\%$ của một đồng xu đơn lẻ thất bại gần như mọi lúc ($96\%\text{--}97\%$) khi đem áp cho người chiến thắng được chọn hậu kiểm:

<!--en:a07ccea9-->
- **Tập thẩm định là giải đấu tung đồng xu:** Mỗi cấu hình siêu tham số hay điểm lưu huấn luyện là một đồng xu, còn mỗi mẫu thẩm định là một lần tung.

<!--en:5a42a8cb-->
- **Đảo ngược thứ tự giữa chọn mô hình và lấy mẫu:** Khi chọn $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ *sau khi* đã nhìn thấy mẫu $S$, ta thu hoạch một cách có hệ thống dao động tụt xuống có lợi nhất.

<!--en:e6cfd0f2-->
::: {.slide title="Từ tập trung từng điểm đến hội tụ đều"}

<!--en:0c02929b-->
[Supremum trên toàn bộ lớp hàm]{.kicker}

<!--en:a10bcbcd-->
- **Vì sao các cận từng điểm thất bại:** Vì $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ phụ thuộc vào $S$, nó luôn chọn đúng chỗ hõm sâu nhất của rủi ro thực nghiệm.

<!--en:7408f311-->
- **Giải pháp hội tụ đều:** Chặn supremum đồng thời trên mọi $f \in \mathcal{F}$ giúp bảo chứng cho toàn bộ các ứng viên, bao gồm cả $\hat{f}(S)$.

<!--en:8f014ddb-->
::: {.slide title="Lớp hàm hữu hạn và cận hợp"}

<!--en:31179a44-->
[Chi phí logarit của việc tìm kiếm]{.kicker}

<!--en:ccfb2568-->
- **Lượng phạt logarit khi tìm kiếm:** Nhờ đuôi hàm mũ của Hoeffding, việc tìm kiếm trên $\lvert\mathcal{F}\rvert$ mô hình cố định với $n = 10{,}000$ mẫu chỉ làm dải tin cậy $95\%$ nới rộng nhẹ từ $\pm 1.36\%$ ($1$ mô hình) lên $\pm 2.38\%$ ($2{,}000$ mô hình) và $\pm 2.96\%$ ($10^6$ mô hình).

<!--en:fe5849fc-->
- **Đuôi đa thức sụp đổ:** Dưới đuôi $1/n$ của Chebyshev, cận hợp trên $2{,}000$ mô hình cho ra mức $\pm 100\%$ hoàn toàn vô nghĩa.

<!--en:a9fd9b2e-->
::: {.slide title="Cạm bẫy: bảng xếp hạng thích nghi phá vỡ cận hợp"}

<!--en:e7a166e0-->
[Truy vấn không thích nghi so với truy vấn thích nghi]{.kicker}

<!--en:f46833e8-->
- **Tập ứng viên không thích nghi ($\sqrt{\log k / n}$):** Cố định toàn bộ $k$ ứng viên *trước khi* xem điểm trên tập giữ riêng bảo toàn cận hợp logarit ngay cả khi $k = 10^6$.

<!--en:dab51e40-->
- **Tấn công thích nghi Blum–Hardt ($\sqrt{k / n}$):** Xem bảng xếp hạng sau mỗi lượt truy vấn cho phép kẻ tấn công nộp $k$ vector tung đồng xu ngẫu nhiên, giữ lại những vector có lỗi $\le 1/2$ rồi lấy bỏ phiếu đa số – ép lỗi trên tập giữ riêng xuống $\frac{1}{2} - \Omega(\sqrt{k/n})$ trong khi lỗi thực vẫn là $50\%$.

<!--en:b9e878a6-->
::: {.slide title="Độ phức tạp Rademacher: tương quan với nhiễu tung đồng xu"}

<!--en:5d7ff5c0-->
[Đo lường các lớp hàm vô hạn]{.kicker}

<!--en:2a1ad40f-->
- **Thước đo độ phong phú mang tính vận hành:** Đo khả năng lớp hàm $\mathcal{F}$ bắt khớp với các dấu tung đồng xu ngẫu nhiên $\varepsilon_i \in \{\pm 1\}$ trên các đầu vào quan sát được $S$.

<!--en:1bd004a0-->
- **Ba bậc dung lượng:** Tập đơn tử $\{f\}$ có $\widehat{\mathfrak{R}}_S = 0$; hai hàm hằng $\{\pm 1\}$ có $\mathbb{E}|\bar{\varepsilon}| \approx \sqrt{2/(\pi n)}$; lớp phân rã toàn phần trong $[-1, 1]$ có $\widehat{\mathfrak{R}}_S = 1.0$.

<!--en:e75129ea-->
::: {.slide title="Phổ độ phức tạp Rademacher qua các lớp hàm"}

<!--en:10de9d42-->
[Từ tập đơn tử đến các lớp phân rã toàn phần]{.kicker}

<!--en:38ba7ba4-->
Độ phức tạp Rademacher trải trơn từ 0 đối với một hàm cố định lên tới $1$ đối với lớp hàm ghi nhớ được mọi mẫu dấu tùy ý trên $S = (\mathbf{x}_1, \dots, \mathbf{x}_n)$:

<!--en:b3baa3b6-->
| Lớp hàm $\mathcal{F}$ | Độ phức tạp Rademacher thực nghiệm $\widehat{\mathfrak{R}}_S(\mathcal{F})$ | Quy luật co giảm theo cỡ mẫu $n$ |

<!--en:a10b91ed-->
| **Lớp đơn tử** $\{f\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr] = 0$ | Đồng nhất bằng $0$ (không chọn lọc) |

<!--en:c18b5387-->
| **Hai hàm hằng** $\{+1, -1\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\lvert\bar{\varepsilon}\rvert\bigr] \approx \sqrt{\frac{2}{\pi n}}$ | Co lại theo tốc độ $O(n^{-1/2})$ |

<!--en:7e9d822a-->
| **Lớp hữu hạn** trong $[-1, 1]$ | $\le \sqrt{\frac{2\log\lvert\mathcal{F}\rvert}{n}}$ (**bổ đề Massart**) | Logarit theo $\lvert\mathcal{F}\rvert$, $O(\sqrt{\log\lvert\mathcal{F}\rvert / n})$ |

<!--en:0b0a9e1e-->
| **Lớp nhị phân VC** trong $\{-1, +1\}$ | $\le C\sqrt{\frac{d_{\mathrm{VC}}\log n}{n}}$ | Kiểm soát bởi chiều VC $d_{\mathrm{VC}}$ |

<!--en:263b612a-->
| **Mọi hàm** vào $[0, 1]$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \mathbf{1}\{\varepsilon_i = +1\}\bigr] = \frac{1}{2}$ | Hằng số $\frac{1}{2}$ (không khái quát hóa) |

<!--en:98fb6b89-->
| **Mọi hàm** vào $[-1, 1]$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i^2\bigr] = 1$ (trên các $\mathbf{x}_i$ phân biệt) | Hằng số $1$ (ghi nhớ hoàn toàn) |

<!--en:e51ea401-->
::: {.slide title="Định lý: hội tụ đều thông qua độ phức tạp Rademacher"}

<!--en:c29774f2-->
[Cận khái quát cho các lớp hàm vô hạn]{.kicker}

<!--en:84db3e25-->
Để chặn rủi ro khái quát, ta áp dụng độ phức tạp Rademacher lên **lớp hàm mất mát nhận giá trị trong $[0, 1]$** là $\mathcal{G} = \{z = (\mathbf{x}, y) \mapsto \ell(f(\mathbf{x}), y) : f \in \mathcal{F}\}$. Với xác suất ít nhất $1 - \delta$ trên mẫu độc lập cùng phân phối $S$ cỡ $n$, đồng thời với mọi $g \in \mathcal{G}$:

<!--en:7940ea2f-->
- **Dạng thực nghiệm phụ thuộc dữ liệu:** Áp dụng bất đẳng thức McDiarmid lần thứ hai giúp thay trung bình quần thể $\mathfrak{R}_n(\mathcal{G})$ bằng đại lượng tính được trên mẫu $\widehat{\mathfrak{R}}_S(\mathcal{G})$ với cái giá là nới rộng số hạng tin cậy thành $3\sqrt{\frac{\log(2/\delta)}{2n}}$.

<!--en:aa8ec4b0-->
- **Quan hệ chính xác cho phân loại nhị phân $0\text{--}1$:** Với hàm dự đoán $f(\mathbf{x}) \in \{-1, +1\}$ và nhãn $y \in \{-1, +1\}$, mất mát $0\text{--}1$ là $g(\mathbf{x}, y) = \frac{1 - yf(\mathbf{x})}{2}$. Vì $-\varepsilon_i y_i$ có đúng cùng phân phối với $\varepsilon_i$, ta có $\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F})$ và $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = \widehat{\mathfrak{R}}_S(\mathcal{F})$.

<!--en:0ac40014-->
::: {.slide title="Chứng minh bằng đối xứng hóa: mẫu ma và tráo dấu"}

<!--en:6e807739-->
[Lập luận đối xứng hóa ba bước]{.kicker}

<!--en:ad28734e-->
- **1. Mẫu ma $S'$:** Đưa kỳ vọng $R(g) = \mathbb{E}_{S'}[\hat{R}_{S'}(g)]$ ra ngoài dấu supremum nhờ bất đẳng thức Jensen.

<!--en:4535b4c8-->
- **2. Tráo dấu khả hoán ($z_i \leftrightarrow z'_i$):** Nhân mỗi hiệu $g(z'_i) - g(z_i)$ với một dấu Rademacher độc lập $\varepsilon_i \in \{\pm 1\}$ rồi tách supremum thành $2\,\mathfrak{R}_n(\mathcal{G})$.

<!--en:0909e3a4-->
::: {.slide title="Hình học của độ phức tạp Rademacher đối với mô hình tuyến tính"}

<!--en:f9f2b37f-->
[Bộ dự đoán tuyến tính bị chặn chuẩn]{.kicker}

<!--en:2977f42f-->
- **Lớp hàm tuyến tính bị chặn chuẩn:** Xét $\mathcal{F} = \bigl\{\mathbf{x} \mapsto \langle\mathbf{w}, \mathbf{x}\rangle : \|\mathbf{w}\|_2 \le B\bigr\}$ trên các đầu vào mẫu thỏa mãn $\|\mathbf{x}_i\|_2 \le r$.

<!--en:e25908f2-->
- **Supremum trong chính xác qua Cauchy–Schwarz:** Nhờ tính tuyến tính của tích vô hướng, $\frac{1}{n}\sum_{i=1}^n \varepsilon_i \langle\mathbf{w}, \mathbf{x}_i\rangle = \bigl\langle\mathbf{w},\, \frac{1}{n}\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\rangle$ đạt cực đại khi $\mathbf{w}^*$ hướng dọc theo vector tổng có dấu $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$:
  $$\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{B}{n}\,\mathbb{E}_{\boldsymbol{\varepsilon}}\Biggl[\Biggl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\Biggr\|_2\Biggr]$$

<!--en:ddb902b2-->
::: {.slide title="Độ phức tạp Rademacher tuyến tính không phụ thuộc số chiều"}

<!--en:6ec931cf-->
[Chứng minh R_S(F) <= B r / sqrt(n)]{.kicker}

<!--en:8866d33b-->
Chặn trên kỳ vọng chuẩn Euclid của $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$ bằng căn bậc hai trung bình bình phương chuẩn thông qua bất đẳng thức Jensen ($\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$) cho ta một cận trên dạng đóng:

<!--en:73042baa-->
- **Tính trực giao của các dấu độc lập:** Mọi số hạng chéo $i \neq j$ đều triệt tiêu vì $\mathbb{E}[\varepsilon_i \varepsilon_j] = \mathbb{E}[\varepsilon_i]\mathbb{E}[\varepsilon_j] = 0$, trong khi $\varepsilon_i^2 = 1$.

<!--en:e1efa9d1-->
- **Số chiều không gian nhúng $d$ hoàn toàn vắng mặt:** Dù $\mathbf{x}_i$ nằm trong $\mathbb{R}^{10}$ hay $\mathbb{R}^{10^6}$, độ phức tạp chỉ bị chi phối bởi tích hai chuẩn $Br$, qua đó lý giải cơ sở của **suy giảm trọng số $L_2$**.

<!--en:0434993d-->
- **Mở rộng sang mạng ReLU hai tầng:** Với $f(\mathbf{x}) = \sum_{j=1}^h w_j \mathrm{ReLU}(\langle\mathbf{v}_j, \mathbf{x}\rangle)$ thỏa mãn $\|\mathbf{w}\|_1 \le B_1$ và $\|\mathbf{v}_j\|_2 \le B_2$, ta có $\widehat{\mathfrak{R}}_S \le \frac{2B_1 B_2 r}{\sqrt{n}}$, độc lập với độ rộng tầng ẩn $h$.

<!--en:91f775f7-->
::: {.slide title="Bổ đề co Talagrand và các cận lề"}

<!--en:fcd56210-->
[Từ điểm số thực sang rủi ro phân loại]{.kicker}

<!--en:6b666fb0-->
- **Mất mát dốc trượt $\phi_\gamma(u)$:** Chặn trên hàm mất mát bậc thang $0\text{--}1$ ở khắp mọi nơi và liên tục Lipschitz với hằng số $(1/\gamma)$ trên đoạn $[0, \gamma]$.

<!--en:d4aa5625-->
- **Phép co Talagrand:** Nhân độ phức tạp Rademacher tuyến tính $Br/\sqrt{n}$ với $1/\gamma$, chứng minh rằng lề chuẩn hóa lớn $\gamma / B$ bảo chứng cho lỗi kiểm tra thấp ở mọi số chiều $d$.

<!--en:a7b4efd2-->
::: {.slide title="Kiểm chứng Monte Carlo cho độ phức tạp không phụ thuộc số chiều"}

<!--en:fae9edc0-->
[Độ phức tạp Rademacher thực nghiệm bằng mã lệnh]{.kicker}

<!--en:53cf799e-->
Lấy trung bình supremum chính xác $\frac{B}{n}\bigl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\|_2$ qua $2{,}000$ vector dấu ngẫu nhiên cho $n = 50$ vector đơn vị ($B = r = 1$) trên các số chiều $d \in \{2, 20, 1000\}$ xác nhận lý thuyết của ta:

<!--en:6720488c-->
- **Vì sao cận sắc nét hơn ở số chiều cao:** Bất đẳng thức duy nhất trong chứng minh là bất đẳng thức Jensen $\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$. Tại $d = 2$, độ dài trung bình của vector Gauss 2D bằng $\frac{\sqrt{\pi}}{2} \approx 0.89$ lần độ dài RMS ($0.125$ so với $0.141$); khi $d \ge 20$, hiện tượng tập trung chuẩn vỏ cầu mỏng (§{sec_mdl-concentration-generalization}) khiến $\|\mathbf{s}\|_2$ gần như không đổi qua các mẫu dấu, kéo độ hở xuống $< 1\%$.

<!--en:bfa308da-->
::: {.slide title="Nơi hội tụ đều dừng bước: khớp các nhãn ngẫu nhiên"}

<!--en:f80ab8e6-->
[Ranh giới nội suy]{.kicker}

<!--en:2b3b1b3f-->
Điều gì xảy ra khi họ mô hình dư tham số ($p = 2n = 100$ đặc trưng chuẩn tắc trên $n = 50$ điểm) và nội suy được mọi vector dấu ngẫu nhiên $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$ thông qua $\mathbf{w} = \boldsymbol{\Phi}^+\boldsymbol{\varepsilon}$?

<!--en:af31ef88-->
- **Nội suy nhiễu buộc $Br/\sqrt{n} \ge 1$:** Vì $\boldsymbol{\Phi}\mathbf{w} = \boldsymbol{\varepsilon}$ đạt tương quan bằng $1$ trên mọi mẫu dấu, bất kỳ quả cầu trọng số $\|\mathbf{w}\|_2 \le B$ nào chứa các nghiệm nội suy này đều có $\widehat{\mathfrak{R}}_S(\mathcal{F}) \ge 1$ và $Br/\sqrt{n} \approx 2.4 > 1$.

<!--en:ed69113e-->
- **Nghịch lý nhãn ngẫu nhiên của Zhang và cộng sự (2017):** Vì mạng nơ-ron sâu khớp được nhãn ngẫu nhiên với lỗi huấn luyện bằng không, ta có $2\mathfrak{R}_n(\mathcal{G}) \approx 1$ trên lớp kiến trúc không ràng buộc, khiến cận hội tụ đều trên toàn lớp hàm trở nên rỗng nghĩa: khả năng khái quát hóa phụ thuộc vào nghiệm cụ thể mà bộ tối ưu chọn ra.

<!--en:1ed47356-->
::: {.slide title="Nội suy chuẩn cực tiểu và phổ SVD"}

<!--en:6ad125e8-->
[Cơ chế giải tích của hiện tượng suy giảm kép]{.kicker}

<!--en:98e51cd5-->
- **Vì sao $p = n$ bùng nổ:** Ngay tại ngưỡng nội suy $p = n$, phần dư triệt tiêu và một ma trận ngẫu nhiên vuông xuất hiện giá trị suy biến rất nhỏ $\sigma_n \ll 1$, làm bùng nổ $1/\sigma_n$ và $\|\mathbf{w}\|_2$.

<!--en:c4e6987a-->
- **Vì sao $p \gg n$ phục hồi:** Bổ sung thêm đặc trưng nâng $\sigma_n$ lên lại và làm co giảm đơn điệu nghiệm nội suy có chuẩn nhỏ nhất ($\|\mathbf{w}_{p+1}\|_2 \le \|\mathbf{w}_p\|_2$).

<!--en:68684069-->
::: {.slide title="Mô phỏng suy giảm kép trên các đặc trưng ReLU ngẫu nhiên"}

<!--en:7c26f661-->
[Ba chế độ qua mã lệnh]{.kicker}

<!--en:3010b370-->
- **Thiết lập ($n = 40, d_{\mathrm{in}} = 15, \sigma_\xi = 0.1$):** Quét $p \in [2, 400]$ đặc trưng ReLU ngẫu nhiên lồng nhau qua $20$ lần thử vạch ra trọn vẹn đường cong suy giảm kép.

<!--en:20253ebb-->
- **Dưới tham số ($p < 40$):** Đường chữ U cổ điển chạm đáy quanh $p = 15$ ($\mathrm{MSE} \approx 0.7$) trước khi dốc lên về phía ngưỡng trong lúc $\|\mathbf{w}\|_2$ tăng dần.

<!--en:5e3740f1-->
- **Đỉnh nội suy ($p = n = 40$) và pha giảm thứ hai ($p > 40$):** MSE kiểm tra vọt lên khoảng $10\text{--}70$ tại $p = 40$, cao hơn đáy đường chữ U từ một đến hai bậc độ lớn, sau đó giảm đơn điệu xuống $\approx 0.06$ tại $p = 400$ khi $\|\mathbf{w}\|_2$ co về $0.4$.

<!--en:cca2c9a5-->
::: {.slide title="Mổ xẻ bảng số liệu quét suy giảm kép"}

<!--en:0be10957-->
[Giá trị suy biến, chuẩn nghiệm và các mốc cơ sở]{.kicker}

<!--en:f047046f-->
Khảo sát đủ chín chỉ số chẩn đoán qua $p \in \{15, 38, 40, 42, 50, 80, 400\}$ làm lộ rõ ba sắc thái cốt lõi:

<!--en:554ca998-->
- **Lỗi huấn luyện mù hoàn toàn sau $p = 40$:** Với mọi $p \ge 40$, MSE huấn luyện bằng không ở độ chính xác dấu phẩy động ($\sim 10^{-28}$), nhưng MSE kiểm tra giảm hơn $100\times$ từ $p = 40$ tới $400$, được phản ánh sát qua $\sigma_{\min}$ ($0.02 \to 2.8$) và $\|\mathbf{w}\|_2$ ($10$–$30 \to 0.4$).

<!--en:d946dd92-->
- **Riêng việc đặc tả sai mục tiêu đã đủ kích hoạt đỉnh vọt:** Ngay tại $p = 40$, sai số không nhiễu `clean` đã vượt sai số `noise` vì hàm thầy tuyến tính bị xấp xỉ kém bởi $40$ gờ ReLU dọc theo $\mathbf{u}_n$.

<!--en:8d50675e-->
- **Mô hình nhỏ đặc tả đúng vẫn chiến thắng:** Dù $p = 400$ đánh bại mọi mô hình ReLU nhỏ hơn, bình phương tối thiểu thông thường trực tiếp trên $15$ đầu vào thô đạt $\mathrm{MSE} \approx 0.006$, thấp hơn thêm $10\times$ nữa.

<!--en:a2b8ee5f-->
::: {.slide title="Phân rã độ chệch – phương sai của các nghiệm nội suy"}

<!--en:ea128bdb-->
[Sai số sạch so với sai số nhiễu]{.kicker}

<!--en:3fce2bad-->
- **Tính tuyến tính của $\boldsymbol{\Phi}^+$:** Viết $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y}_0 + \boldsymbol{\Phi}^+\boldsymbol{\xi}$ giúp tách biệt sai số xấp xỉ mục tiêu không nhiễu khỏi phần khuếch đại nhiễu nhãn.

<!--en:190e17de-->
- **Tỷ số năng lượng trung bình:** Khi $p \ge n$, sai số nhiễu bằng $\sigma_\xi^2$ nhân với tỷ số năng lượng đặc trưng kiểm tra trên huấn luyện lấy trung bình qua $n$ phương suy biến.

<!--en:eafb138c-->
::: {.slide title="Vì sao quá khớp trở nên lành tính ở độ rộng lớn (p >> n)"}

<!--en:607e82dc-->
[Tỷ số năng lượng đặc trưng kiểm tra trên huấn luyện]{.kicker}

<!--en:49638831-->
- **Tại ngưỡng $p = n = 40$ (thảm họa):** $\mathbf{v}_n$ là khe thắt ngẫu nhiên trên $40$ điểm huấn luyện ($\sigma_{\min}^2/n \approx 10^{-5}$) trong khi đầu vào kiểm tra mang năng lượng cỡ $O(1)$, gây ra tỷ số năng lượng $\sim 10^4\times$.

<!--en:5532095f-->
- **Ở giới hạn rộng $p = 400$ (quá khớp lành tính):** Nhiễu nhãn được hấp thụ vào các phương có phương sai thấp nơi bản thân đầu vào kiểm tra *cũng* có hình chiếu nhỏ, giữ tỷ số năng lượng trung bình ở mức $\approx 0.9\times$.

<!--en:0b4839fe-->
::: {.slide title="Chỉ số chẩn đoán so với chứng chỉ: giới hạn của các cận đều"}

<!--en:a201c34f-->
[Những gì lý thuyết bảo chứng và những gì còn bỏ ngỏ]{.kicker}

<!--en:184dea20-->
Làm thế nào để dung hòa cận lề Rademacher $\frac{Br}{\gamma\sqrt{n}}$ với phép quét suy giảm kép thực nghiệm?

<!--en:ac3e4c9f-->
- **Vì sao không thể thay thế trực tiếp $B$ sau khi huấn luyện:** Cận Rademacher tuyến tính đòi hỏi bán kính chuẩn $B$ phải được cố định *trước khi* quan sát $S$. Để bao phủ chuẩn phụ thuộc dữ liệu $\|\hat{\mathbf{w}}\|_2$, **cực tiểu hóa rủi ro cấu trúc** lấy cận hợp trên thang hình học các bán kính $B_j = 2^j$ với ngân sách thất bại $\delta_j = \frac{\delta}{j(j+1)}$ ($\sum_{j=1}^\infty \delta_j = \delta$), chỉ trả thêm tối đa hệ số $2$ trên $\|\hat{\mathbf{w}}\|_2$ cùng số hạng tin cậy cỡ $O\bigl(\sqrt{\frac{\log\log\|\hat{\mathbf{w}}\|_2}{n}}\bigr)$.

<!--en:de987bf8-->
- **Khi nào tích dung lượng là chỉ số chẩn đoán thay vì cận hình thức:** Trong phép quét hồi quy của ta, $\|\hat{\mathbf{w}}\|_2 r/\sqrt{n}$ bám sát đỉnh vọt và pha giảm của MSE kiểm tra ($15 \to 1.2$), giải thích nghiệm nội suy chuẩn cực tiểu rơi vào *lớp con nào*, dù mất mát bình phương không bị chặn nằm ngoài phạm vi định lý cho mất mát trong $[0, 1]$.

<!--en:1f7befbc-->
- **Biên giới mở của lý thuyết học sâu:** Hội tụ đều chặn hàm *xấu nhất* trong lớp hàm ấn định trước $\mathcal{F}$, trong khi huấn luyện dư tham số hiện đại dựa vào **thiên kiến ngầm của bộ tối ưu** (ví dụ chuẩn cực tiểu hoặc lề cực đại) để chọn ra một nghiệm lành tính từ lớp hàm đủ lớn để khớp cả nhiễu.

<!--en:a6fa62f5-->
::: {.slide title="So sánh các khuôn khổ khái quát hóa"}

<!--en:c9af3aca-->
[Mô hình đơn lẻ, tập hữu hạn, lề tuyến tính, chế độ nội suy]{.kicker}

<!--en:13735e1a-->
| Bối cảnh | Thước đo độ phức tạp | Cận khoảng cách khái quát / quy luật tỷ lệ | Yêu cầu hoặc giới hạn then chốt |

<!--en:a8f3986d-->
| **Một mô hình cố định** $\{f\}$ | $\mathfrak{R}_n = 0$ | $\sqrt{\frac{\log(2/\delta)}{2n}}$ | $f$ phải cố định *trước khi* rút tập kiểm tra $S$ |

<!--en:3da97a0d-->
| **Tập ứng viên hữu hạn** $\mathcal{F}$ | $\log\lvert\mathcal{F}\rvert$ | $\sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | Tập $\mathcal{F}$ không thích nghi (không phản hồi từ bảng xếp hạng) |

<!--en:48726893-->
| **Lớp vô hạn tổng quát** $\mathcal{G}$ | $2\,\mathfrak{R}_n(\mathcal{G})$ | $2\,\mathfrak{R}_n(\mathcal{G}) + \sqrt{\frac{\log(1/\delta)}{2n}}$ | Đòi hỏi mất mát bị chặn trong $[0, 1]$ và dữ liệu i.i.d. |

<!--en:8f2cadbb-->
| **Bộ phân loại tuyến tính có lề** | $\frac{Br}{\gamma\sqrt{n}}$ | $\hat{R}_\gamma(\mathbf{w}) + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | Không phụ thuộc số chiều; rỗng nghĩa khi $Br/\gamma \gtrsim \sqrt{n}$ |

<!--en:6bbb9297-->
| **Mạng ReLU hai tầng** | $\frac{2B_1 B_2 r}{\sqrt{n}}$ | Kiểm soát bởi chuẩn đường đi $\ell_1 \times \ell_2$ | Độc lập độ rộng, nhưng chuẩn sau huấn luyện thường vượt $\sqrt{n}$ |

<!--en:da427d51-->
| **Nghiệm nội suy chuẩn cực tiểu** | $\sigma_{\min}(\boldsymbol{\Phi})$ và các hạng hiệu dụng | Sai số nhiễu $\frac{\sigma_\xi^2}{n}\sum_i \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | Phụ thuộc thuật toán; vọt đỉnh tại $p = n$, lành tính khi $p \gg n$ |

<!--en:81c25b55-->
::: {.slide title="Kiểm tra khái niệm: hội tụ đều và suy giảm kép"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:6b1fc529-->
1. **Chi phí mẫu khi nhân đôi lưới siêu tham số:** Dùng cận hợp cho lớp hữu hạn $n = \frac{\log(2/\delta) + \log\lvert\mathcal{F}\rvert}{2t^2}$, cần thêm bao nhiêu mẫu thẩm định để giữ nguyên dung sai $t = 0.01$ mỗi khi bạn nhân đôi số lượng mô hình ứng viên $\lvert\mathcal{F}\rvert$?

<!--en:68165fb2-->
2. **Độ phức tạp Rademacher của bộ phân loại nội suy:** Giả sử họ bộ phân loại nhị phân $\mathcal{F} \subseteq \{\pm 1\}^{\mathcal{X}}$ phân rã toàn phần (khớp được mọi mẫu dấu $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$ trên) tập huấn luyện $S$. Giá trị của $\widehat{\mathfrak{R}}_S(\mathcal{F})$ và cận rủi ro $0\text{--}1$ Rademacher thu được bằng bao nhiêu?

<!--en:3db094a8-->
3. **Phân biệt hai mô hình có lỗi huấn luyện bằng không:** Trong phép quét đặc trưng ngẫu nhiên, cả $p = 42$ lẫn $p = 400$ đều đạt MSE huấn luyện $\approx 10^{-28}$. Hãy nêu ba đại lượng từ phân tích SVD tách biệt hành vi khái quát hóa của chúng.

<!--en:557b98b6-->
**Đáp án:**

<!--en:58e81bc1-->
1. Nhân đôi $\lvert\mathcal{F}\rvert$ cộng thêm $\log 2 \approx 0.693$ vào $\log\lvert\mathcal{F}\rvert$, đòi hỏi thêm $\frac{\log 2}{2(0.01)^2} \approx 3{,}466$ mẫu thẩm định bất kể quy mô tập ứng viên hiện tại.

<!--en:89419820-->
2. Vì $\mathcal{F}$ khớp chính xác mọi $\boldsymbol{\varepsilon}$ nên $\widehat{\mathfrak{R}}_S(\mathcal{F}) = 1$. Với lớp mất mát $0\text{--}1$ là $\mathcal{G}$, $\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{1}{2}$, khiến lượng phạt độ phức tạp $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = 1.0$ ($100\%$) làm cận trở nên rỗng nghĩa.

<!--en:15266594-->
3. Khi đi từ $p = 42$ lên $p = 400$: (1) chuẩn nghiệm $\|\mathbf{w}\|_2$ giảm từ $\sim 5$ xuống $0.4$; (2) giá trị suy biến nhỏ nhất $\sigma_{\min}$ tăng từ $\sim 0.08$ lên $2.8$; và (3) tỷ số năng lượng đặc trưng kiểm tra trên huấn luyện dọc theo $\mathbf{v}_{\min}$ giảm từ $\sim 500$–$800$ xuống $\sim 2$.

<!--en:058097ff-->
::: {.slide title="Tóm tắt: khái quát hóa và suy giảm kép"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:f932efc8-->
| Khái niệm | Dạng toán học | Vai trò trong thống kê và học sâu |

<!--en:141689ba-->
| **Hội tụ đều** | $\sup_{f \in \mathcal{F}} \lvert\hat{R}_S(f) - R(f)\rvert \le t$ | Bảo vệ bước chọn mô hình phụ thuộc dữ liệu $\hat{f} = \operatorname{argmin}_f \hat{R}_S(f)$ |

<!--en:a9e7841d-->
| **Cận hợp cho lớp hữu hạn** | $\lvert\hat{R}_S(f) - R(f)\rvert \le \sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | Tìm kiếm $\lvert\mathcal{F}\rvert$ mô hình cố định chỉ tốn chi phí $\log\lvert\mathcal{F}\rvert$ nhờ đuôi suy giảm mũ |

<!--en:e422bab1-->
| **Độ phức tạp Rademacher** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) = \mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\sup_{f \in \mathcal{F}} \frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr]$ | Đối xứng hóa bằng mẫu ma đưa khoảng cách khái quát về bài toán khớp dấu ngẫu nhiên |

<!--en:574ed392-->
| **Cận tuyến tính và cận lề** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) \le \frac{Br}{\sqrt{n}}$; $R_{0\text{--}1} \le \hat{R}_\gamma + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | Dung lượng phụ thuộc tích chuẩn $Br/\gamma$, không phụ thuộc số chiều $d$ |

<!--en:53b2afa5-->
| **Đỉnh nội suy SVD** | $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y} = \sum_{i=1}^q \frac{\langle\mathbf{u}_i, \mathbf{y}\rangle}{\sigma_i}\mathbf{v}_i$ | Sự sụp đổ của $\sigma_{\min}$ tại $p = n$ làm bùng nổ $\|\mathbf{w}\|_2$ và lỗi kiểm tra |

<!--en:829a33b5-->
| **Quá khớp lành tính** | $\text{Noise MSE} = \frac{\sigma_\xi^2}{n}\sum_{i=1}^n \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | Khi $p \gg n$, nhiễu được hấp thụ vào các phương năng lượng thấp nơi đặc trưng kiểm tra cũng nhỏ |
