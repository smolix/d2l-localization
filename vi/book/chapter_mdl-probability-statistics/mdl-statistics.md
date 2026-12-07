<!--en:7b3eabfb-->
# Thống kê

<!--en:3e4889cc-->
Mọi mô hình trong cuốn sách này sau cùng đều được đánh giá qua một con số tính trên tập dữ liệu giữ riêng: độ chính xác kiểm tra, mất mát kiểm định hoặc điểm chuẩn thực nghiệm. Chúng ta thường có xu hướng coi con số đó là thuộc tính nội tại của riêng mô hình, thế nhưng nó đồng thời phản ánh chính những mẫu cụ thể đã tình cờ lọt vào tập kiểm tra. Giả sử một bộ phân loại trả lời đúng 912 trên 1000 câu hỏi kiểm tra, đạt độ chính xác 91.2%. Trên một tập 1000 câu hỏi khác rút ra từ cùng nguồn dữ liệu, điểm số hẳn sẽ nhỉnh hơn hoặc thấp hơn đôi chút, nghĩa là 91.2% thực chất chỉ là một giá trị thể hiện của một biến ngẫu nhiên. Bây giờ giả sử mô hình thứ hai trả lời đúng 921 câu ngay trên cùng bộ câu hỏi đó. Liệu mô hình thứ hai thực sự tốt hơn, hay chỉ do lô câu hỏi cụ thể này tình cờ ưu ái nó?

<!--en:b700e944-->
Thống kê học trả lời những câu hỏi như thế bằng cách đặt vấn đề: một ước lượng sẽ dao động ra sao qua toàn bộ các tập mẫu thay thế mà ta chưa từng rút ra? Những dao động đó tuân theo một phân phối xác suất gọi là *phân phối lấy mẫu* (sampling distribution) của ước lượng, và mọi công cụ trong mục này đều được xây dựng nhằm mô tả hoặc suy luận dựa trên phân phối ấy. Tâm và độ trải rộng của nó cho biết ước lượng có bị lệch mục tiêu một cách hệ thống hay không và phân tán rộng tới đâu. Kiểm định giả thuyết kiểm tra xem mức chênh lệch quan sát được có nằm gọn trong biên độ dao động do may rủi thuần túy tạo ra hay không. Khoảng tin cậy gom lại toàn bộ những giá trị tham số mà dữ liệu chưa đủ cơ sở bác bỏ. Và khi không có công thức dạng đóng nào mô tả được phân phối lấy mẫu, kỹ thuật bootstrap mô phỏng trực tiếp phân phối đó ngay từ tập dữ liệu đang có trong tay.

<!--en:44be3e11-->
Trong học sâu, các công cụ này đóng vai trò thiết yếu vì hầu như mọi quyết định kỹ thuật đều dựa trên việc so sánh những con số mang nhiễu: chọn mô hình nào để triển khai, siêu tham số nào thắng cuộc hay một cải tiến mới có thực sự giúp ích hay không. Ra quyết định dựa trên một khoảng chênh còn nhỏ hơn cả biên độ nhiễu của chính nó thì chẳng khác nào tung đồng xu may rủi. Trong khi những mục trước của chương mô tả hành vi của dữ liệu khi đã biết phân phối gốc, mục này đi theo chiều ngược lại: biến dữ liệu quan sát được thành các ước lượng kèm thanh sai số trung thực. Dữ liệu thậm chí không nhất thiết phải đến từ thế giới bên ngoài. Khi ta xấp xỉ một kỳ vọng bằng trung bình các mẫu sinh trên máy tính (ước lượng Monte Carlo), kết quả thu được cũng chỉ là một trung bình mẫu khác, nên cùng lý thuyết này cung cấp ngay thanh sai số cho nó (:numref:`subsec_mdl-monte-carlo`). Tương tự, độ chính xác kiểm tra vận hành giống hệt một đồng xu tung một lần cho mỗi câu hỏi, vì vậy đồng xu ở các mục trước (9 lần ngửa trong 13 lần tung) sẽ đồng hành trở lại trên đường đi như một mốc đối chiếu trực giác.

<!--en:9d7c5d8a-->
Nếu chỉ giữ lại ba ý tưởng cốt lõi từ mục này, bạn hãy nhớ: sai số bình phương trung bình tách gọn thành bình phương độ chệch cộng phương sai; trị số $p$ có phân phối đều khi giả thuyết gốc là đúng; và khoảng tin cậy đơn giản là tập hợp các giá trị tham số mà một phép kiểm định giả thuyết không bác bỏ được. Trong lần đọc đầu tiên, bạn hoàn toàn có thể lướt nhanh phần thảo luận về tính vững và phương pháp delta. Hãy luôn ghi nhớ một lưu ý xuyên suốt: mọi bảo chứng dưới đây đều giả định rằng công thức ước lượng hay quy trình kiểm định đã được ấn định *trước* khi nhìn vào dữ liệu. Ở cuối mục này, ta sẽ thấy các bảo chứng ấy sụp đổ dễ dàng tới mức nào khi nguyên tắc đó bị vi phạm.

<!--en:9627cba8-->
## Ước lượng và phân phối lấy mẫu

<!--en:43ee10e4-->
Trước khi quyết định nên tin tưởng con số độ chính xác 91.2% kia tới đâu, ta cần gọi tên thật chuẩn xác quy tắc đã tạo ra nó và xây dựng một mô hình xác suất đơn giản mô tả cách các câu hỏi kiểm tra được thu thập.

<!--en:14eb52b4-->
### Ước lượng và tỷ lệ mẫu

<!--en:c27cf192-->
Một *ước lượng* (estimator) là bất kỳ quy tắc nào biến tập mẫu $x_1,\ldots,x_n$ thành một con số $\hat\theta_n$ nhằm xấp xỉ tham số chưa biết $\theta$. Trung bình mẫu, trung vị mẫu và tỷ lệ câu trả lời đúng trên tập kiểm tra đều là các ước lượng. Vì dữ liệu mang tính ngẫu nhiên nên $\hat\theta_n$ cũng là biến ngẫu nhiên, và phân phối của nó qua các lần rút mẫu lặp lại cùng kích thước $n$ được gọi là *phân phối lấy mẫu* của ước lượng đó.

<!--en:fe018916-->
Để mô hình hóa độ chính xác kiểm tra của bộ phân loại, đặt $x_i=1$ nếu mô hình trả lời đúng câu hỏi thứ $i$ và $x_i=0$ nếu trả lời sai. Giả sử các câu hỏi kiểm tra được rút độc lập từ một nguồn câu hỏi lớn mà trên đó độ chính xác thực của bộ phân loại là $\theta$, khi ấy các biến chỉ báo $x_i$ là những biến ngẫu nhiên Bernoulli độc lập cùng phân phối có kỳ vọng $\theta$. Ước lượng của ta là tỷ lệ mẫu $\hat\theta$ các câu trả lời đúng trong tổng số $n$ câu hỏi. Theo tính tuyến tính của kỳ vọng, $\mathbb{E}[\hat\theta]=\theta$, và như trong :numref:`sec_prob`, phương sai của nó bằng $\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$. Nói cách khác, tỷ lệ mẫu đặt tâm ngay tại độ chính xác thực và sai số điển hình của nó co nhỏ theo tốc độ $1/\sqrt n$. Thay $\theta=0.912$ và $n=1{,}000$ cho độ lệch chuẩn $\sqrt{0.912\cdot0.088/1000}\approx0.0090$, tức khoảng 0.9 điểm phần trăm. Theo định lý giới hạn trung tâm, phân phối lấy mẫu được xấp xỉ rất sát bởi phân phối Gauss, do đó khoảng 95% số tập kiểm tra sẽ cho độ chính xác nằm trong phạm vi $\pm1.8$ điểm phần trăm quanh $\theta$.

<!--en:2374dd4c-->
Thay vì chỉ dựa vào công thức, ta có thể quan sát trực tiếp phân phối lấy mẫu này. Hãy mô phỏng 10 000 tập kiểm tra độc lập, mỗi tập gồm 1000 câu hỏi cho một bộ phân loại có độ chính xác thực bằng $0.912$, rồi kiểm tra trung bình và độ phân tán của các độ chính xác thu được.

<!--en:3cf80c7f-->
Đúng như công thức dự đoán, các độ chính xác mô phỏng quây quần quanh $0.912$ với độ lệch chuẩn $0.0090$. Đám mây gồm 10 000 con số ấy – biểu diễn độ chính xác trên những tập kiểm tra giả định mà thực tế ta không rút – chính là đối tượng mà mọi công cụ trong mục này suy luận.

<!--en:4793216c-->
Bây giờ hãy quay lại mô hình thứ hai trả lời đúng 921 câu hỏi. Giá như điểm số của nó được đo trên một tập kiểm tra độc lập khác gồm 1000 câu hỏi mới, khoảng chênh quan sát được bằng $0.009$ giữa hai độ chính xác sẽ có độ lệch chuẩn $\sqrt{0.0090^2+0.0085^2}\approx0.012$, trong đó $0.0085$ là giá trị cùng công thức tính tại $0.921$. Khoảng chênh $0.009$ chỉ bằng khoảng 0.7 lần sai số chuẩn của chính nó – còn lâu mới đủ để phân định cao thấp giữa hai mô hình. Thế nhưng ở đây, cả hai mô hình lại được chấm trên *cùng* 1000 câu hỏi đó. Trong :numref:`subsec_mdl-paired-comparisons`, ta sẽ thấy phép so sánh trở nên sắc bén hơn tới mức nào ngay khi khai thác lợi thế dùng chung tập kiểm tra này.

<!--en:78261cde-->
### Độ chệch và phương sai

<!--en:1ce619a2-->
Một ước lượng có thể trượt khỏi giá trị thực theo hai cách hoàn toàn khác nhau: trung bình nhắm lệch khỏi hồng tâm, hoặc phân tán quá rộng quanh chính tâm trung bình của nó. *Độ chệch* (bias) của $\hat\theta_n$ đo loại sai lệch thứ nhất – độ dịch hệ thống giữa giá trị trung bình của ước lượng và tham số thực,

<!--en:f0deca55-->
với kỳ vọng lấy theo phép rút mẫu ngẫu nhiên. Khi độ chệch bằng không tại mọi giá trị khả dĩ của $\theta$, ta gọi ước lượng đó là *không chệch* (unbiased). *Phương sai* đo loại sai lệch thứ hai – mức độ dao động rộng hẹp của $\hat\theta_n$ quanh tâm của chính nó – và căn bậc hai của phương sai được gọi là *sai số chuẩn* (standard error),

<!--en:ee3ce9a8-->
Nói ngắn gọn, độ chệch cho biết trung bình các ước lượng rơi vào đâu, còn sai số chuẩn cho biết một lần rút mẫu điển hình nằm cách điểm trung bình đó bao xa. Trong ví dụ độ chính xác ở trên, tỷ lệ mẫu có độ chệch bằng $0$ và sai số chuẩn bằng $0.009$. Hãy lưu ý rằng phương sai được đo quanh kỳ vọng của chính ước lượng chứ không đo quanh $\theta$: một quy tắc bảo thủ bỏ qua hoàn toàn dữ liệu và luôn trả về $0.5$ có phương sai bằng không tuyệt đối, nên toàn bộ sai số của nó nằm ở độ chệch.

<!--en:3a027d2c-->
### Phương sai mẫu

<!--en:93d6d93e-->
Tỷ lệ mẫu tự nhiên đã không chệch, dễ khiến ta lầm tưởng tính không chệch là điều hiển nhiên. Thế nhưng một ước lượng bị chệch lập tức xuất hiện ngay khi ta tìm cách tính sai số chuẩn từ dữ liệu thực tế. Sai số chuẩn của trung bình mẫu phụ thuộc vào phương sai quần thể $\sigma^2$ – đại lượng hầu như không bao giờ biết trước và buộc phải ước lượng từ chính mẫu dữ liệu đang có. Lựa chọn tự nhiên nhất là *phương sai thay thế trực tiếp* (plug-in variance), tức trung bình bình phương độ lệch so với trung bình mẫu $\bar x$:

<!--en:0b64bdaa-->
Đáng ngạc nhiên là $s_0^2$ luôn nhỏ hơn giá trị thực một cách có hệ thống. Vì sao lại thế? Bởi $\bar x$ chính là điểm duy nhất làm cực tiểu hóa tổng bình phương độ lệch cho *riêng* mẫu dữ liệu cụ thể đang xét. Đo độ lệch từ kỳ vọng thực $\mu$ (một điểm khác) luôn cho tổng lớn hơn, vì vậy thay $\mu$ bằng $\bar x$ đã làm co nhỏ tử số.

<!--en:082a5c5c-->
Cỡ mẫu không tầm thường nhỏ nhất là $n=2$ phơi bày ngay quy mô của sự co hụt này. Khi đó trung bình mẫu đơn giản là trung điểm của $x_1$ và $x_2$, nên cả hai độ lệch đều bằng $\pm(x_1-x_2)/2$, cho ta

<!--en:f07e6b6e-->
Vì $x_1$ và $x_2$ độc lập có cùng kỳ vọng $\mu$ và phương sai $\sigma^2$ nên hiệu $x_1-x_2$ có kỳ vọng $0$ và phương sai $2\sigma^2$. Do đó vế phải có kỳ vọng bằng $\sigma^2$. Nếu chia cho $n=2$, trung bình ta chỉ nhận được $\sigma^2/2$ – bằng đúng một nửa phương sai thực. Thay vào đó, chia cho $n-1=1$ sẽ khôi phục trung bình đúng bằng $\sigma^2$. Đáng chú ý là vẫn cùng phép hiệu chỉnh mẫu số $n-1$ ấy loại bỏ hoàn toàn độ chệch cho mọi cỡ mẫu $n$.

<!--en:64e20ec2-->
**Mệnh đề (phương sai mẫu không chệch).** *Giả sử $x_1,\ldots,x_n$ độc lập cùng phân phối với kỳ vọng $\mu$, phương sai hữu hạn $\sigma^2$ và $n\ge2$. Khi đó*

<!--en:44a6ea0b-->
**Chứng minh.** Để đối chiếu các độ lệch quanh $\bar x$ với các độ lệch quanh $\mu$, viết $x_i-\bar x=(x_i-\mu)-(\bar x-\mu)$ rồi khai triển bình phương. Dùng đẳng thức $\sum_i(x_i-\mu)=n(\bar x-\mu)$ rút gọn số hạng chéo cho ta

<!--en:7ad3f523-->
Số hạng chéo gấp đôi số hạng cuối nhưng mang dấu ngược lại, nên việc quy tâm tại $\bar x$ thay vì $\mu$ đã trừ bớt đúng một lượng $n(\bar x-\mu)^2$ khỏi tổng bình phương. Bây giờ lấy kỳ vọng cả hai vế. Mỗi số hạng $\mathbb{E}[(x_i-\mu)^2]$ bằng $\sigma^2$ nên tổng đầu tiên có kỳ vọng $n\sigma^2$. Trong khi đó trung bình mẫu có phương sai $\sigma^2/n$ nên $\mathbb{E}[n(\bar x-\mu)^2]=\sigma^2$. Suy ra tổng bình phương độ lệch quanh trung bình mẫu có kỳ vọng $(n-1)\sigma^2$, và chia cho $n-1$ cho $\mathbb{E}[s^2]=\sigma^2$. $\blacksquare$

<!--en:d4f11f51-->
Một cách trực quan rất hữu ích để nhớ thừa số này là qua khái niệm *bậc tự do* (degrees of freedom). Cả $n$ độ lệch $x_i-\bar x$ bị ràng buộc phải có tổng bằng không nên chỉ còn $n-1$ độ lệch được biến thiên tự do: việc ước lượng $\bar x$ từ dữ liệu đã tiêu tốn mất một bậc tự do. Phương sai thay thế trực tiếp $s_0^2$ có độ chệch $\frac{n-1}{n}\sigma^2-\sigma^2=-\sigma^2/n$, đáng kể khi $n$ nhỏ và tiến dần về 0 khi cỡ mẫu lớn lên.

<!--en:8eb90549-->
Cần lưu ý thêm một chi tiết: tính không chệch không được bảo toàn qua các phép biến đổi phi tuyến. Áp dụng bất đẳng thức Jensen cho hàm căn bậc hai lõm cho $\mathbb{E}[s]\le\sqrt{\mathbb{E}[s^2]}=\sigma$, với bất đẳng thức ngặt bất cứ khi nào $s$ không phải hằng số. Với dữ liệu Gauss tại $n=2$, độ lệch chuẩn mẫu là $s=|x_1-x_2|/\sqrt2$ có kỳ vọng $\mathbb{E}[s]=\sigma\sqrt{2/\pi}\approx0.80\,\sigma$. Như vậy lấy căn bậc hai của một ước lượng phương sai không chệch vẫn đánh giá thấp độ lệch chuẩn trung bình tới 20%.

<!--en:b9cc5622-->
Trong các thư viện tính toán số, bạn chọn giữa hai mẫu số này qua tham số cờ hiệu độ giảm bậc tự do: `np.var(x, ddof=0)` chia cho $n$, còn `np.var(x, ddof=1)` chia cho $n-1$.

<!--en:76077a21-->
### Phân rã độ chệch–phương sai

<!--en:3b8be72c-->
Để quan sát độ chệch và phương sai tương tác trực tiếp với nhau, ta hãy dựng một ước lượng chủ động đánh đổi đại lượng này lấy đại lượng kia. Giả sử ta quan sát $n=30$ phép đo có nhiễu $x_i\sim\mathcal N(\theta,\sigma^2)$ với $\theta=1$ và $\sigma=4$. Trung bình mẫu thông thường $\bar x$ không chệch với phương sai $\sigma^2/n=16/30\approx0.533$ (sai số chuẩn $0.73$). Bây giờ xét *trung bình co rút* $c\,\bar x$ với hệ số $0<c<1$ kéo trung bình mẫu dịch về phía $0$. Kéo về 0 làm phát sinh độ chệch $c\theta-\theta=(c-1)\theta$, nhưng đồng thời nén phương sai xuống còn $c^2\sigma^2/n$. Tại $c=0.65$, độ chệch là $-0.35$ trong khi sai số chuẩn giảm mạnh từ $0.73$ xuống chỉ còn $0.47$. :numref:`fig_mdl-sampling-distribution` đặt hai phân phối lấy mẫu cạnh nhau.

<!--en:a261a77d-->
![Phân phối lấy mẫu của hai ước lượng cho $\theta=1$ từ 30 mẫu rút của $\mathcal N(1,16)$. Trái: trung bình mẫu $\bar x$ có độ chệch 0 và sai số chuẩn 0.73. Phải: trung bình co rút $0.65\,\bar x$ có độ chệch $-0.35$ và sai số chuẩn 0.47. Độ chệch là khoảng dịch từ tâm tới $\theta$; sai số chuẩn là bề rộng phân tán.](../img/mdl-prob-sampling-distribution.svg)

<!--en:e5f6cee1-->
Ước lượng nào thực sự tốt hơn? Trung bình co rút bị lệch tâm có hệ thống, nhưng nhờ ít phân tán hơn nhiều nên một lần rút mẫu bất kỳ từ nó thường rơi gần $\theta$ hơn so với $\bar x$. Để phân xử công bằng, ta cần một thước đo duy nhất tính gộp cả hai nguồn sai số cùng lúc. *Sai số bình phương trung bình* (MSE) là bình phương khoảng cách trung bình từ ước lượng tới tham số thực:

<!--en:583bd0ff-->
Thật thuận lợi, MSE tách gọn gàng thành đúng hai đại lượng ta vừa định nghĩa.

<!--en:d7c15436-->
**Mệnh đề (phân rã độ chệch–phương sai).** *Nếu $\hat\theta_n$ có phương sai hữu hạn, thì*

<!--en:17beb657-->
**Chứng minh.** Gọi $m=\mathbb{E}[\hat\theta_n]$ là tâm của ước lượng rồi cộng thêm và trừ bớt $m$ bên trong dấu bình phương:

<!--en:53116c37-->
Lấy kỳ vọng lần lượt từng số hạng: số hạng đầu cho $\textrm{Var}(\hat\theta_n)$ và số hạng thứ ba là hằng số $\textrm{Bias}(\hat\theta_n)^2$. Số hạng chéo triệt tiêu vì $m-\theta$ là hằng số và $\mathbb{E}[\hat\theta_n-m]=0$ theo định nghĩa của $m$. $\blacksquare$

<!--en:52a64ccb-->
Có một góc nhìn hình học rất đẹp cho đồng nhất thức này: đó chính là định lý Pythagoras ẩn mình. Nếu xem các biến ngẫu nhiên như những vector trang bị tích trong $\langle U,V\rangle=\mathbb{E}[UV]$, thì phần dao động trung bình bằng không $\hat\theta_n-m$ trực giao với mọi hằng số $a$, bởi $\langle\hat\theta_n-m,\,a\rangle=a\,\mathbb{E}[\hat\theta_n-m]=0$. Do đó viết sai số toàn phần $\hat\theta_n-\theta$ thành tổng của dao động này với độ chệch hằng số $m-\theta$ sẽ tách nó thành hai cạnh góc vuông có độ dài $\textrm{se}$ và $|\textrm{Bias}|$, với tổng bình phương hai cạnh góc vuông bằng bình phương cạnh huyền $\textrm{MSE}$. Dưới góc nhìn ấy, $\mathbb{E}[X]$ chính là hình chiếu trực giao của $X$ lên không gian con các hằng số – đúng phép chiếu ta đã gặp trong :numref:`sec_mdl-geometry-linear-algebraic-ops` với phép lấy kỳ vọng đóng vai trò tích vô hướng. :numref:`fig_mdl-stat-mse-triangle` minh họa tam giác vuông này.

<!--en:9fec67e3-->
![Phân rã độ chệch–phương sai dưới góc nhìn định lý Pythagoras cho các ước lượng của $\theta=1$ từ 30 mẫu rút $\mathcal N(1,16)$. Mỗi ước lượng nằm tại hoành độ $|\textrm{bias}|$ và tung độ $\textrm{se}$ nên khoảng cách tới gốc tọa độ là $\sqrt{\textrm{MSE}}$. Co rút $\bar x$ thành $0.65\,\bar x$ làm tăng cạnh ngang lên 0.35 nhưng cắt cạnh đứng từ 0.73 xuống 0.47, rút ngắn cạnh huyền còn 0.59 và đưa điểm đó vào bên trong đường tròn nét đứt chứa các ước lượng chính xác ngang $\bar x$. Trung vị mẫu không chệch nhưng nằm ngoài đường tròn.](../img/mdl-prob-stat-mse-triangle.svg)

<!--en:4cc01fb7-->
Có phân rã này trong tay, ta xếp hạng định lượng được các ước lượng. Với bài toán 30 quan sát ở trên, công thức dự đoán MSE bằng $0.533$ cho trung bình mẫu (toàn bộ là phương sai) và $0.123+0.225=0.348$ cho trung bình co rút $0.65\,\bar x$. Còn trung vị mẫu thì sao? Nhờ tính đối xứng của phân phối Gauss nên nó không chệch, dù hiện ta chưa có công thức phương sai của nó. Hãy mô phỏng 10 000 tập dữ liệu cỡ 30 và so sánh thực nghiệm cả ba ước lượng.

<!--en:c57421f9-->
Ứng với từng ước lượng trong `estimates`, bây giờ ta tính bình phương độ chệch thực nghiệm, phương sai và tổng MSE trên 10 000 tập dữ liệu mô phỏng, đồng thời đối chiếu tổng $\textrm{Bias}^2 + \textrm{Var}$ với các dự đoán giải tích:

<!--en:e1edcad2-->
Mô phỏng xác nhận chính xác các công thức: trung bình mẫu có MSE gần $0.53$, trong khi trung bình co rút đạt $0.12+0.23=0.35$. Trung vị mẫu tụt lại phía sau ở mức khoảng $0.80$; dù không chệch nhưng phương sai của nó lớn gấp rưỡi phương sai của $\bar x$. Hãy ghi nhớ bài học cốt lõi này: một ước lượng có chệch hoàn toàn có thể vượt trội hơn hẳn một ước lượng không chệch, và tính không chệch không hề bảo đảm độ chính xác cao.

<!--en:8bbb1b7c-->
### Trung bình co rút và sự đánh đổi

<!--en:8071f20b-->
Phép so sánh trên lập tức đặt ra câu hỏi thực tế: ta nên chấp nhận bao nhiêu độ chệch để đổi lấy phương sai thấp hơn? Với trung bình co rút $c\,\bar x$, ta giải được bài toán đánh đổi này dưới dạng đóng. Thay độ chệch và phương sai của nó vào :eqref:`eq_mdl-bias-variance` cho ta

<!--en:7a17c401-->
Khi kéo $c$ co dần về 0, bình phương độ chệch tăng lên trong khi phương sai giảm xuống. Lấy đạo hàm theo $c$ và giải phương trình $-2(1-c)\theta^2+2c\,\sigma^2/n=0$ cho hệ số co rút tối ưu cùng sai số cực tiểu đạt được:

<!--en:5918f931-->
Để ý rằng hệ số co rút tối ưu luôn đánh bại trung bình mẫu không co rút, và đem lại lợi ích lớn nhất khi mức nhiễu $\sigma^2/n$ lớn so với tín hiệu $\theta^2$. Với bộ số xuyên suốt của ta ($\theta=1$, $\sigma=4$, $n=30$), công thức cho $c^\star=1/1.533\approx0.65$ – đúng hệ số ta đã chọn lúc trước – giúp cắt giảm MSE từ $0.533$ xuống $0.348$. :numref:`fig_mdl-bias-variance-u-curve` vẽ cả hai thành phần sai số và tổng của chúng theo $c$. Tại đây đường cong hình chữ U kinh điển mang dạng chính xác tuyệt đối vì chỉ là tổng của một parabol nghịch biến và một parabol đồng biến.

<!--en:7d91e984-->
![Bình phương độ chệch và phương sai của trung bình co rút $c\,\bar x$ theo $c$ ứng với $\theta=1$, $\sigma=4$ và $n=30$. Tổng của chúng là MSE đạt cực tiểu tại $c^\star\approx0.65$, giảm xuống 0.35 so với 0.53 của trung bình mẫu không co rút tại $c=1$.](../img/mdl-prob-bias-variance-u-curve.svg)

<!--en:d95323c6-->
Tất nhiên có một nút thắt: $c^\star$ phụ thuộc vào chính tham số chưa biết $\theta$ nên ta không thể tính trực tiếp nó từ dữ liệu. Tệ hơn nữa, ấn định bừa một hệ số co rút cố định khi không biết $\theta$ có thể phản tác dụng nặng nề. Giá như trung bình thực là $\theta=10$, dùng cùng hệ số $c=0.65$ sẽ gánh độ chệch tới $-3.5$ và đẩy MSE lên $12.25+0.23\approx12.5$ – tệ hơn gấp hai mươi lần mức $0.533$ của $\bar x$. Co rút về phía $0$ chỉ có ích khi giá trị thực quả thực nằm gần $0$. Bài tập :exref:`ex_mdl-statistics-shrinking-mean` khảo sát điều gì xảy ra khi thay ước lượng của $\theta$ vào công thức $c^\star$, còn bài tập :exref:`ex_mdl-statistics-stein` hé lộ một bất ngờ lừng danh: từ ba chiều trở lên, một phép co rút điều khiển từ dữ liệu tương tự đánh bại trung bình mẫu tại *mọi* giá trị của $\theta$.

<!--en:f6ac78f2-->
Đúng sự đánh đổi độ chệch–phương sai này chi phối bài toán dự đoán học có giám sát. Tại mỗi đầu vào cố định $x$, dự đoán $\hat f(x)$ của mô hình huấn luyện trên một tập dữ liệu ngẫu nhiên chính là ước lượng cho hàm hồi quy thực $f^*(x)$. Sai số bình phương kỳ vọng của nó trên một nhãn mới bằng MSE của ước lượng đó cộng với phương sai bất khả quy của nhiễu nhãn (:numref:`sec_generalization_basics`). Trên nhiều họ mô hình, tăng độ linh hoạt giúp giảm độ chệch nhưng làm tăng phương sai, và điều chuẩn vận hành rất giống hệ số co rút $c$ :cite:`Geman.Bienenstock.Doursat.1992`. Tuy nhiên, lỗi kiểm tra trên các mô hình dư tham số hiện đại không phải lúc nào cũng vẽ nên một đường chữ U đơn giản: vượt qua ngưỡng nội suy nơi mô hình khớp chính xác hoàn toàn dữ liệu huấn luyện, lỗi kiểm tra có thể đi xuống lần thứ hai (:numref:`subsec_mdl-double-descent-example`).

<!--en:5f5d149f-->
### Tính vững và tính hiệu quả

<!--en:8807af35-->
Độ chệch và phương sai đánh giá một ước lượng tại cỡ mẫu cố định $n$. Một câu hỏi độc lập khác là điều gì xảy ra khi ta thu thập ngày càng nhiều dữ liệu: liệu ước lượng rốt cuộc có khóa chặt vào chân lý hay không? Ta nói ước lượng $\hat\theta_n$ là *vững* (consistent) nếu nó *hội tụ theo xác suất* về $\theta$, nghĩa là

<!--en:26b82330-->
ký hiệu là $\hat\theta_n\xrightarrow{P}\theta$. Về mặt trực giác, với mọi dung sai $\varepsilon>0$, xác suất ước lượng lệch khỏi $\theta$ quá $\varepsilon$ co dần về 0 khi cỡ mẫu tăng lên.

<!--en:53908f02-->
Phân rã độ chệch–phương sai cung cấp cách kiểm tra nhanh tính vững. Áp dụng bất đẳng thức Markov (:numref:`sec_mdl-random_variables`) cho biến ngẫu nhiên không âm $(\hat\theta_n-\theta)^2$ tại ngưỡng $\varepsilon^2$ sẽ chặn trực tiếp xác suất mắc sai số lớn thông qua MSE:

<!--en:13ec8c50-->
Hệ quả là nếu cả độ chệch lẫn phương sai đều tiến về 0 khi $n\to\infty$ thì ước lượng chắc chắn vững. Từng điều kiện đứng riêng một mình đều không đủ. Chỉ giữ lại quan sát đầu tiên $\hat\theta_n=x_1$ là ước lượng không chệch với mọi $n$, nhưng phương sai của nó đứng im ở $\sigma^2$ nên không bao giờ hội tụ. Ngược lại, $\bar x+1$ có phương sai $\sigma^2/n\to0$ nhưng lại hội tụ về sai giá trị. Phương sai thay thế trực tiếp $s_0^2$ minh họa điểm dung hòa đẹp đẽ: dù bị chệch ở mọi $n$ hữu hạn, cả độ chệch $-\sigma^2/n$ lẫn phương sai của nó (giả sử mômen bậc bốn hữu hạn) đều tiến về 0 khi $n$ tăng, do đó nó là ước lượng vững.

<!--en:4c98a95a-->
Áp dụng cận trên cho trung bình mẫu mang lại kết quả nền tảng bảo đảm cho phép lấy trung bình hoạt động.

<!--en:2822b65a-->
**Mệnh đề (luật yếu số lớn).** *Nếu $x_1,\ldots,x_n$ độc lập cùng phân phối với kỳ vọng $\mu$ và phương sai hữu hạn $\sigma^2$, thì trung bình mẫu $\bar x_n=\frac1n\sum_{i=1}^n x_i$ thỏa mãn*

<!--en:f36d634f-->
**Chứng minh.** Theo tính tuyến tính của kỳ vọng, $\mathbb{E}[\bar x_n]=\mu$ nên độ chệch bằng không. Vì các biến độc lập nên phương sai của tổng bằng tổng các phương sai, cho $\textrm{Var}(\bar x_n)=n\sigma^2/n^2=\sigma^2/n$. Thay $\textrm{MSE}=\sigma^2/n$ vào cận Markov ở trên thu được bất đẳng thức cần chứng minh có vế phải tiến về 0 khi $n\to\infty$. $\blacksquare$

<!--en:708e6d6f-->
Thực tế định luật này vẫn đúng dưới giả thiết yếu hơn là chỉ cần kỳ vọng hữu hạn $\mathbb{E}|x_1|<\infty$, dù phép chứng minh dài hơn :cite:`Wasserman.2013`. Định lý giản dị này nâng đỡ phần lớn học máy: giải thích vì sao ước lượng Monte Carlo của một tích phân hội tụ, vì sao độ chính xác trên tập kiểm tra lớn phản ánh độ chính xác thực và vì sao mất mát huấn luyện trung bình bám theo mất mát kỳ vọng. Tuy nhiên bản thân cận Markov ở trên khá lỏng. Với bộ phân loại chính xác 91.2% trên 1000 câu hỏi của ta, cận đó chỉ đảm bảo độ chính xác kiểm tra lệch khỏi $\theta$ quá 3 điểm phần trăm với xác suất không quá $0.0803/(1000\cdot0.03^2)\approx0.09$, trong khi xấp xỉ Gauss cho xác suất đó chỉ quanh $0.001$. Sức mạnh thực sự của cận nằm ở tính tổng quát: không cần giả thiết gì ngoài phương sai hữu hạn. Trong :numref:`sec_mdl-concentration-generalization`, ta sẽ thiết lập các cận chặt hơn hẳn khi có thêm giả thiết mạnh hơn về phần đuôi phân phối.

<!--en:b667d19f-->
Tính vững mới chỉ là tiêu chuẩn tối thiểu; nó chưa phân biệt được hai ước lượng cùng vững. Trong các ước lượng không chệch, ước lượng nào có phương sai nhỏ hơn được gọi là *hiệu quả* (efficient) hơn, nghĩa là đạt cùng độ chính xác với ít mẫu hơn. Với dữ liệu Gauss, cả trung bình mẫu lẫn trung vị mẫu đều không chệch cho $\mu$, nhưng khi $n$ lớn thì phương sai của trung vị xấp xỉ $\frac{\pi}{2}\,\sigma^2/n$ (bài tập :exref:`ex_mdl-statistics-median-se`). Do đó trung vị cần lượng dữ liệu gấp khoảng $\pi/2\approx1.57$ lần để đạt cùng sai số chuẩn như trung bình mẫu, tương ứng hiệu suất tương đối $2/\pi\approx64\%$. Mô phỏng tại $n=30$ ở trên đã gợi mở tỷ lệ này: $0.80$ so với $0.53$. Ngược lại, tỷ lệ mẫu đạt mức phương sai nhỏ nhất có thể trong mọi ước lượng không chệch của tham số Bernoulli – giới hạn dưới cơ bản mang tên cận Cramér–Rao (:numref:`subsec_mdl-cramer-rao`).

<!--en:855dbc7b-->
### Ước lượng Monte Carlo

<!--en:3fc181ac-->
Từ đầu mục đến giờ các mẫu của ta đến từ dữ liệu bên ngoài: câu hỏi kiểm tra, phép đo có nhiễu hoặc các lần chạy huấn luyện. Thế nhưng luật số lớn không hề quan tâm mẫu đến từ đâu, và chính điều đó biến trung bình mẫu thành một công cụ tính toán cực mạnh. Phần lớn các kỳ vọng gặp trong học sâu (mất mát kỳ vọng, hằng số chuẩn hóa hay gradient của chúng) là những tích phân không có dạng đóng, thường trải trên hàng nghìn chiều nơi việc chia lưới tính số đắt đỏ tới mức vô vọng. Ngay cả khi không thể dựng lưới, ta thường vẫn rút được mẫu. Ý tưởng này ra đời từ thời những chiếc máy tính điện tử đầu tiên :cite:`Metropolis.Ulam.1949`: để xấp xỉ $\mathbb{E}[g(X)]$ cho biến ngẫu nhiên $X$ có hàm mật độ $p$, hãy rút các mẫu độc lập $x_1,\dots,x_n$ từ $p$ rồi lấy trung bình cộng giá trị hàm:

<!--en:791ea291-->
Bạn có thể hình dung ước lượng **Monte Carlo** như một tổng Riemann mà các điểm tính hàm được chọn ngẫu nhiên với trọng số bằng nhau $1/n$, tự động tập trung nhiều điểm hơn vào những vùng có mật độ $p$ cao. Theo luật số lớn :eqref:`eq_mdl-lln`, trung bình này không chệch và hội tụ về $\mathbb{E}[g(X)]$ khi $n\to\infty$. Tốc độ hội tụ do phương sai quyết định: nếu $X_1,\dots,X_n$ độc lập cùng phân phối với mật độ $p$ và $\sigma^2=\textrm{Var}(g(X))$ hữu hạn, thì

<!--en:9a72057b-->
Về mặt toán học không có gì mới ở đây: đó đơn giản là phương sai $\sigma^2/n$ của trung bình mẫu trong luật số lớn với $g(X_i)$ đóng vai trò $x_i$ (:numref:`sec_mdl-joint-distributions`). Điều phi thường nằm ở hệ quả của nó. Căn sai số bình phương trung bình co nhỏ theo tỷ lệ $\sigma/\sqrt n$. Nhìn qua thì tốc độ ấy khá chậm: muốn tăng thêm một chữ số thập phân chính xác phải tốn lượng mẫu gấp 100 lần. Thế nhưng số chiều của $x$ không bao giờ xuất hiện ở số mũ, và chính tính độc lập với số chiều này là toàn bộ lý do giúp phương pháp lấy mẫu vận hành hiệu quả trong không gian nhiều chiều. Yêu cầu thiết yếu duy nhất là phương sai hữu hạn; như đã thấy trong :numref:`sec_mdl-random_variables`, đuôi nặng có thể làm chệch hướng hoàn toàn phép lấy trung bình (xem bài tập :exref:`ex_mdl-random-variables-heavy-tail-averages`).

<!--en:bd13e2ba-->
Hãy đối chiếu với lưới tính số tất định. Để đạt bước lưới $\epsilon$ trong không gian $d$ chiều cần tới $N=\epsilon^{-d}$ điểm tính hàm. Quy tắc điểm mút trái của :numref:`sec_mdl-integral_calculus` có sai số tỷ lệ với $\epsilon=N^{-1/d}$, và quy tắc bậc hai như *quy tắc trung điểm* (tính hàm tại tâm mỗi ô lưới) cải thiện sai số thành $\epsilon^2=N^{-2/d}$. Trong khi đó Monte Carlo giữ nguyên tốc độ $N^{-1/2}$ ở mọi số chiều. Trong một chiều, lưới trung điểm thắng dễ dàng; tại $d=4$, hai số mũ ngang nhau; tới $d=10$, lưới chậm lại còn $N^{-1/5}$ trong khi Monte Carlo vẫn hội tụ ở tốc độ $N^{-1/2}$. Dù tử số $\sigma$ vẫn có thể tăng theo $d$, bản thân số mũ hội tụ không bao giờ suy giảm (bài tập :exref:`ex_mdl-integral-calculus-grids-monte-carlo`).

<!--en:fc6c3a9c-->
Ta hãy quan sát tốc độ $1/\sqrt n$ vận hành trên một tích phân cụ thể: $\int_0^1e^{-x^2}dx=\mathbb{E}[e^{-U^2}]$ với $U$ phân phối đều trên $[0,1]$. Giá trị chính xác của nó là $\tfrac{\sqrt\pi}2\operatorname{erf}(1)=0.746824$. Bên dưới, ta theo dõi trung bình trượt qua các lũy thừa cơ số mười, đối chiếu sai số thực tế với thang dự đoán $\sigma/\sqrt n$, trong đó $\sigma=\mathrm{sd}(e^{-U^2})\approx0.2$ được ước lượng từ mẫu.

<!--en:1e476f83-->
Các sai số quan sát được bám sát thang dự đoán $\sigma/\sqrt n$, dù mỗi hàng vẫn chỉ là một thể hiện ngẫu nhiên đơn lẻ: một sai số riêng lẻ hiếm khi vượt quá hai hoặc ba lần $\sigma/\sqrt n$, và đôi lúc tụt xuống thấp hơn hẳn mức đó. Để thấy sai số biến thiên liên tục ra sao theo cỡ mẫu, hãy vẽ một đường trung bình trượt tại 200 giá trị $n$ chia đều trên thang logarit bên cạnh căn sai số bình phương trung bình lấy trên 200 lần chạy độc lập – đúng đại lượng mà :eqref:`eq_mdl-mc-variance` dự đoán.

<!--en:1bb9ef08-->
Hãy để ý sự khác biệt giữa hai đường cong. Một đường trung bình trượt đơn lẻ uốn lượn bên trên và bên dưới đường lý thuyết vì các giá trị ở những mốc $n$ gần nhau dùng chung gần hết các mẫu, đồng thời lao vọt xuống hố nhọn mỗi khi sai số đổi dấu đi ngang qua số không. Ngược lại, căn sai số bình phương trung bình tính trên 200 lần chạy độc lập bám sát trong phạm vi 20% quanh $\sigma/\sqrt n$ tại mọi $n$, đi xuống đều đặn với hệ số góc $-\tfrac12$ xuyên suốt bốn bậc độ lớn.

<!--en:3eb1c7e2-->
## Kiểm định giả thuyết

<!--en:ae38a93e-->
Thanh sai số cho ta biết mức độ bất định của một ước lượng đơn lẻ, nhưng phần lớn các quyết định trong học máy lại so sánh hai ước lượng với nhau: liệu một kiến trúc, bộ tối ưu hóa hay thủ thuật điều chuẩn mới có thực sự vượt qua đường cơ sở hay không? Trong tiểu mục này, trước hết ta tự xây dựng một phép kiểm định so sánh từ đầu bằng mô phỏng, tiếp đó suy dẫn phiên bản dạng đóng tương ứng, và cuối cùng đặt câu hỏi một thí nghiệm cần bao nhiêu dữ liệu để phát hiện đáng tin cậy một mức cải thiện có thật.

<!--en:5b2aff34-->
### So sánh hai mô hình

<!--en:65471322-->
Huấn luyện mạng nơ-ron vốn dĩ mang tính ngẫu nhiên: khởi tạo trọng số, xáo trộn dữ liệu và mặt nạ dropout đều thay đổi theo hạt giống ngẫu nhiên, nên chạy đúng cùng một kịch bản huấn luyện hai lần sẽ tạo ra độ chính xác kiểm tra hơi khác nhau. Giả sử ta huấn luyện mô hình A và mô hình B qua 20 hạt giống ngẫu nhiên cho mỗi mô hình và ghi lại độ chính xác kiểm tra của chúng. Hãy hình dung nhiễu giữa các hạt giống làm xê dịch mỗi lần chạy khoảng một điểm phần trăm, trong khi mô hình B thực sự tốt hơn 0.8 điểm phần trăm. Chỉ dựa vào 40 con số đó, liệu ta có kết luận được rằng B tốt hơn không? Đại lượng tóm tắt tự nhiên là hiệu giữa hai độ chính xác trung bình, đóng vai trò làm *tiêu chuẩn kiểm định* (test statistic) của ta.

<!--en:920bacf2-->
Mọi phép kiểm định giả thuyết đều bắt đầu bằng việc phát biểu nhận định hoài nghi mà nó cố gắng bác bỏ. Ở đây, *giả thuyết gốc* (null hypothesis) $H_0$ khẳng định rằng cả hai danh sách độ chính xác đều xuất phát từ cùng một phân phối, nghĩa là xét trung bình hai mô hình hoạt động ngang nhau. *Giả thuyết đối* $H_A$ khẳng định rằng hai phân phối đó khác nhau. Sau đó ta đặt câu hỏi: nếu $H_0$ đúng, việc quan sát thấy một khoảng cách lớn ít nhất bằng khoảng cách hiện có sẽ đáng ngạc nhiên đến mức nào? Nếu khoảng cách ấy rất khó xảy ra chỉ do may rủi thuần túy, ta *bác bỏ* $H_0$; ngược lại, ta *không bác bỏ* nó. Cách diễn đạt bất đối xứng này hoàn toàn có chủ đích: không bác bỏ được $H_0$ không chứng minh rằng hai mô hình bằng nhau, giống như phán quyết "không đủ bằng chứng kết tội" tại tòa án không đồng nghĩa với việc chứng minh bị cáo vô tội.

<!--en:1f4c3ada-->
### Kiểm định hoán vị

<!--en:21d68828-->
Để phán xét xem độ chênh quan sát được có đáng ngạc nhiên dưới $H_0$ hay không, ta cần biết phân phối của nó khi $H_0$ đúng, được gọi là *phân phối gốc* (null distribution). Điều thú vị là ta có thể dựng phân phối này trực tiếp từ dữ liệu mà không cần giả định phân phối Gauss hay bất kỳ dạng tham số nào khác bằng *kiểm định hoán vị* :cite:`Fisher.1935`. Lập luận rất đơn giản: nếu cả hai danh sách thực sự đến từ cùng một phân phối, thì hai nhãn "A" và "B" không mang chút thông tin nào. Mọi cách chia lại 40 con số thành hai nhóm mỗi nhóm 20 số đều có khả năng xảy ra ngang với phép chia mà ta đã quan sát. Bằng cách xáo trộn các nhãn, tính lại độ chênh trung bình và lặp lại quy trình đó $R$ lần, ta phác họa được miền giá trị của những độ chênh mà sự ngẫu nhiên thuần túy tạo ra. Hàm trợ giúp dưới đây vector hóa toàn bộ $R$ lần xáo trộn cùng lúc và đếm tần suất độ chênh sau xáo trộn có độ lớn ít nhất bằng độ chênh quan sát được.

<!--en:8dc0739c-->
Tính cả cách gán nhãn quan sát thực tế như một trong $R+1$ phép xáo trộn sẽ cho ta *trị số $p$*,

<!--en:36c7221a-->
ước lượng xác suất quan sát thấy một độ chênh cực đoan ít nhất bằng độ chênh thực tế dưới giả định $H_0$. Trị số $p$ rất nhỏ có nghĩa là một khoảng cách lớn như vậy hiếm khi xảy ra nếu các nhãn hoàn toàn vô nghĩa. Hãy để ý rằng trị số $p$ này là *hai phía*: độ chênh lớn theo bất kỳ chiều nào cũng đều được tính làm bằng chứng chống lại $H_0$. (Nếu ta chỉ hỏi liệu B có vượt A hay không, kiểm định một phía sẽ chỉ đếm các độ chênh sau xáo trộn lớn hơn hoặc bằng độ chênh dương quan sát được.)

<!--en:882d0c79-->
Trước khi nhìn vào dữ liệu, ta cam kết chọn một *mức ý nghĩa* $\alpha$, theo thông lệ là $\alpha=0.05$, và thống nhất bác bỏ $H_0$ bất cứ khi nào $p\le\alpha$. Hãy chạy thử một thí nghiệm mô phỏng với bộ thông số ở trên để xem phép kiểm định vận hành ra sao.

<!--en:ee82cc90-->
Vì mỗi thí nghiệm lấy các hạt giống ngẫu nhiên mới, độ chênh quan sát được dao động quanh giá trị thực $0.008$ qua từng lần chạy. Trong đa số lần chạy, $p$ rơi xuống dưới $0.05$ và phép kiểm định bác bỏ $H_0$, nhưng ở một tỷ lệ thiểu số đáng kể các lần chạy nó lại không bác bỏ được, như có thể xảy ra ngay tại đây. Với mức nhiễu hạt giống lên tới trọn một điểm phần trăm, 20 hạt giống cho mỗi mô hình không phải lúc nào cũng đủ để bắt được mức cải thiện 0.8 điểm. Ngay sau đây, ta sẽ đo chính xác tần suất hiện tượng này xảy ra và thấy rằng nó phản ánh cỡ mẫu của thí nghiệm chứ không phải khiếm khuyết của phép kiểm định.

<!--en:e0791c8d-->
Vẽ biểu đồ tần suất của các độ chênh sau xáo trộn bên cạnh độ chênh quan sát được (cùng ảnh đối xứng âm của nó) giúp ta quan sát trực quan phân phối gốc.

<!--en:4cc8a21b-->
Dù kiểm định hoán vị không đặt giả định nào về hình dạng dữ liệu, các độ chênh sau xáo trộn vẫn tạo thành một đường cong hình chuông gọn gàng có tâm tại số không, còn độ chênh quan sát được thường rơi ra một phía đuôi. Tuyệt vời hơn cả là cùng một công thức này áp dụng được cho *bất kỳ* thống kê tóm tắt hai nhóm nào: hiệu hai trung vị, tỷ lệ lỗi hay mất mát kiểm định. (Khi so sánh hai trung bình dưới dạng đóng, phương pháp cổ điển tương ứng là kiểm định $t$ Welch.) Mọi kiểm định giả thuyết đều tuân theo cùng một kỷ luật: phát biểu $H_0$ và $H_A$, cố định $\alpha$ và chọn cỡ mẫu đủ lớn để phát hiện mức tác động có ý nghĩa, rồi sau đó mới thu thập dữ liệu, tính trị số $p$ và bác bỏ $H_0$ nếu $p\le\alpha$.

<!--en:2ade0f15-->
### Kiểm định $z$

<!--en:951e309a-->
Trong khi phép xáo trộn xây dựng phân phối gốc bằng thực nghiệm, giả định dữ liệu tuân theo phân phối Gauss với phương sai đã biết cho ta công thức dạng đóng cho cả trị số $p$ lẫn tỷ lệ phát hiện. Giả sử $x_1,\ldots,x_n$ là các biến i.i.d. tuân theo $\mathcal N(\mu,\sigma^2)$ với $\sigma$ đã biết, và ta muốn kiểm định $H_0\!:\mu=0$. Ta chuẩn hóa trung bình mẫu bằng sai số chuẩn của nó để lập tiêu chuẩn kiểm định

<!--en:cca82d0e-->
Dưới $H_0$, ta có $\bar x\sim\mathcal N(0,\sigma^2/n)$, nên $T$ tuân theo phân phối chuẩn tắc. Ký hiệu $\Phi$ là hàm phân phối tích lũy chuẩn tắc và $z_q$ là phân vị mức $q$ của nó, xác định bởi $\Phi(z_q)=q$ (chẳng hạn $z_{0.975}\approx1.96$). Trị số $p$ hai phía là $2(1-\Phi(|T|))$, nên điều kiện $p\le\alpha$ tương đương với $|T|\ge z_{1-\alpha/2}$. Tại $\alpha=0.05$, ta bác bỏ $H_0$ bất cứ khi nào trung bình mẫu rơi cách điểm $0$ quá $1.96$ lần sai số chuẩn. :numref:`fig_mdl-statistical_significance` tô đậm hai phần đuôi bác bỏ này.

<!--en:922bf473-->
![Miền bác bỏ của kiểm định $z$ hai phía tại $\alpha=0.05$. Dưới $H_0$, thống kê đã chuẩn hóa tuân theo phân phối chuẩn tắc: miền trung tâm giữ xác suất $1-\alpha=0.95$, trong khi hai vùng đuôi vượt ngoài $\pm1.96$ gộp lại giữ xác suất $\alpha$. Quan sát thấy thống kê rơi vào một trong hai đuôi là chuyện hiếm gặp dưới $H_0$, nên ta bác bỏ $H_0$.](../img/mdl-prob-significance.svg)

<!--en:4d7732eb-->
Bài toán so sánh hai mô hình của ta có phiên bản hai mẫu trực tiếp của kiểm định này. Với $k$ hạt giống độc lập cho mỗi mô hình và độ lệch chuẩn theo từng hạt giống là $\sigma$, độ chênh trung bình $\bar x_B-\bar x_A$ có phương sai $2\sigma^2/k$, nên $T=(\bar x_B-\bar x_A)/(\sigma\sqrt{2/k})$ tuân theo phân phối chuẩn tắc dưới $H_0$. Thay $\sigma=0.01$ và $k=20$ vào cho sai số chuẩn của độ chênh là $0.0032$. Do đó, mức cải thiện thực $0.008$ nằm cao hơn số không $2.5$ lần sai số chuẩn, vượt qua ngưỡng $1.96$ nhưng chưa có biên độ dư dả.

<!--en:827424d9-->
### Hai loại sai lầm và năng lực kiểm định

<!--en:becf5cb2-->
Bất kỳ kiểm định giả thuyết nào cũng có thể sai lệch theo hai hướng, và thiết kế thí nghiệm tốt phải kiểm soát cả hai. *Sai lầm loại I* (hay dương tính giả) xảy ra khi ta bác bỏ một giả thuyết $H_0$ đúng, tuyên bố một mức cải thiện không hề tồn tại. *Sai lầm loại II* (hay âm tính giả) xảy ra khi ta không bác bỏ được một giả thuyết $H_0$ sai, bỏ lỡ một mức cải thiện thực sự. Xác suất của chúng lần lượt là

<!--en:27e11e54-->
trong đó $\beta$ được tính tại một giả thuyết đối cụ thể, chẳng hạn độ chênh thực bằng 0.8 điểm phần trăm. Phần bù $1-\beta$ được gọi là *năng lực kiểm định* (power): xác suất để thí nghiệm thực sự phát hiện ra tác động có thật đó. :numref:`fig_mdl-type-i-ii-matrix` tóm tắt bốn kết cục khả dĩ.

<!--en:abc13f8b-->
![Ma trận quyết định cỡ $2\times 2$ của kiểm định giả thuyết, thể hiện các quyết định đúng trên đường chéo chính, sai lầm loại I (tỷ lệ $\alpha$) và sai lầm loại II (tỷ lệ $\beta$) nằm ngoài đường chéo, cùng năng lực thống kê ($1-\beta$) ở ô bác bỏ đúng.](../img/mdl-prob-type-i-ii-matrix.svg)

<!--en:ad311da2-->
Vì sao quy tắc đơn giản "bác bỏ khi $p\le\alpha$" lại đảm bảo tỷ lệ sai lầm loại I bằng đúng $\alpha$? Bởi vì dưới $H_0$, trị số $p$ có phân phối đều trên đoạn $[0,1]$. Tính chất này rất đáng chứng minh: nó không chỉ giải thích ý nghĩa của mức ý nghĩa mà còn là chìa khóa để hiểu bài toán kiểm định bội ở phần sau.

<!--en:1c5acfb3-->
**Mệnh đề (trị số $p$ có phân phối đều dưới giả thuyết gốc).** *Giả sử tiêu chuẩn kiểm định $T$ có hàm phân phối tích lũy liên tục $F$ dưới $H_0$, và đặt $p=1-F(T)$ (một phía) hoặc $p=2\min\{F(T),1-F(T)\}$ (hai phía). Khi đó $P_{H_0}(p\le\alpha)=\alpha$ với mọi $\alpha\in[0,1]$.*

<!--en:1e71fea8-->
**Chứng minh.** Trước hết ta chứng minh $U=F(T)$ phân phối đều trên $[0,1]$. Với mọi $u\in(0,1)$, gọi $t_u$ là giá trị lớn nhất của $t$ thỏa mãn $F(t)=u$; giá trị này tồn tại vì $F$ liên tục và chạy từ $0$ đến $1$. Do $F$ không giảm nên $F(T)\le u$ xảy ra khi và chỉ khi $T\le t_u$, suy ra $P(U\le u)=F(t_u)=u$. Đối với trị số $p$ một phía, ta suy ra ngay $P(1-U\le\alpha)=P(U\ge1-\alpha)=\alpha$. Đối với trị số $p$ hai phía, biến cố $2\min\{U,1-U\}\le\alpha$ nghĩa là $U\le\alpha/2$ hoặc $U\ge1-\alpha/2$; hai biến cố xung khắc này mỗi biến cố có xác suất $\alpha/2$, nên hợp của chúng có xác suất $\alpha$. $\blacksquare$

<!--en:adbccce2-->
Đối với trị số $p$ của kiểm định hoán vị, một lập luận đếm còn đơn giản hơn cũng mang lại đảm bảo tương tự. Dưới $H_0$, cách gán nhãn quan sát thực tế và $R$ phép xáo trộn ngẫu nhiên hoàn toàn khả hoán với nhau, nên độ chênh quan sát được có khả năng rơi vào bất kỳ thứ hạng nào trong $R+1$ hạng ngang nhau. Hệ quả là $p\le\alpha$ chỉ xảy ra khi độ chênh quan sát được xếp trong nhóm $\lfloor\alpha(R+1)\rfloor$ giá trị có độ lớn cao nhất, cho ta $P_{H_0}(p\le\alpha)\le\alpha$ (các trường hợp đồng hạng chỉ có thể làm tăng $p$). Đó là lý do số $+1$ ở cả tử số và mẫu số rất quan trọng: nó đảm bảo một kiểm định mức $\alpha$ bác bỏ một giả thuyết gốc đúng tối đa với tỷ lệ $\alpha$.

<!--en:7ac76fb0-->
Phân phối của trị số $p$ thay đổi thế nào khi $H_0$ sai? Để thấy sự tương phản, hãy mô phỏng 2000 kiểm định $z$ hai mẫu với 20 hạt giống cho mỗi mô hình, đầu tiên khi không có độ chênh thực và sau đó với độ chênh thực $0.008$, rồi chia biểu đồ tần suất các trị số $p$ thu được vào mười khoảng đều nhau.

<!--en:aa79aa03-->
Khi $H_0$ đúng (độ chênh $0.000$), biểu đồ tần suất phẳng: xấp xỉ một phần mười số trị số $p$ rơi vào mỗi khoảng và khoảng 5% nằm từ $0.05$ trở xuống. Khi có độ chênh thực bằng $0.008$, các trị số $p$ dồn mạnh về gần số không: khoảng 80% rơi xuống dưới $0.1$, và từ 70% đến 74% nằm từ $0.05$ trở xuống. Tỷ lệ bác bỏ đó chính là năng lực kiểm định, được công thức dạng đóng dưới đây dự đoán ở mức $0.72$.

<!--en:38e047ed-->
Trước khi suy dẫn công thức đó, cần cảnh giác trước hai cách hiểu sai kinh điển về trị số $p$ :cite:`Wasserstein.Lazar.2016`. Thứ nhất, trị số $p$ là xác suất quan sát thấy dữ liệu cực đoan ít nhất đến mức này *với giả định $H_0$ đúng*; nó *không phải* là xác suất để $H_0$ đúng (muốn tính xác suất đó phải có phân phối tiên nghiệm và quy tắc Bayes). Thứ hai, trị số $p$ lớn không chứng minh rằng $H_0$ đúng; nó chỉ cho biết thí nghiệm chưa phát hiện được tác động, có thể đơn giản vì thí nghiệm thiếu năng lực kiểm định để làm điều đó.

<!--en:5380804c-->
Hãy tính tường minh năng lực kiểm định cho kiểm định $z$ một mẫu. Khi kỳ vọng thực là $\mu\ne0$, thống kê $T$ tuân theo phân phối chuẩn có kỳ vọng $\sqrt n\,\mu/\sigma$ và phương sai bằng 1. Định nghĩa *mức tác động chuẩn hóa* $\delta=|\mu|/\sigma$ (độ lớn tác động đo theo đơn vị độ nhiễu), phép kiểm định bác bỏ bất cứ khi nào $|T|\ge z_{1-\alpha/2}$, xảy ra với xác suất

<!--en:35d69eea-->
sau khi lược bỏ phần đuôi phía đối diện không đáng kể $\Phi(-\delta\sqrt n-z_{1-\alpha/2})$. Như vậy năng lực kiểm định tăng theo cỡ tác động $\delta$ và theo $\sqrt n$. Với tác động lớn $\delta=1$, chỉ cần $n=8$ quan sát cũng đã đạt năng lực kiểm định $\Phi(2.83-1.96)\approx0.81$.

<!--en:9cdad69b-->
Trong bài toán so sánh hai mô hình của ta, tiêu chuẩn kiểm định có kỳ vọng $\delta\sqrt{k/2}$ với $\delta=0.008/0.010=0.8$, nên năng lực của kiểm định $z$ với $k$ hạt giống cho mỗi mô hình là $\Phi(0.8\sqrt{k/2}-1.96)$: đạt khoảng $0.72$ khi dùng 20 hạt giống và chỉ vỏn vẹn $0.24$ khi dùng 5 hạt giống. Vì công thức đó giả định ta biết trước $\sigma$, hãy kiểm tra xem kiểm định hoán vị vốn không ước lượng trước đại lượng nào hoạt động ra sao qua 400 thí nghiệm mô phỏng mới cho từng mức ngân sách hạt giống.

<!--en:93e44433-->
Qua 400 lần chạy, kiểm định hoán vị bác bỏ trong khoảng 70% số thí nghiệm với 20 hạt giống và chỉ khoảng 20% với 5 hạt giống (mỗi tỷ lệ dao động chừng hai điểm phần trăm giữa các lần chạy). Cả hai con số đều nằm thấp hơn đôi chút so với công thức kiểm định $z$ vì thực chất kiểm định hoán vị phải ước lượng mức nhiễu từ chính dữ liệu nên tiêu tốn một phần nhỏ năng lực kiểm định. Như vậy, ngay cả với 20 hạt giống, thí nghiệm của ta vẫn bỏ lỡ mức cải thiện thực 0.8 điểm khoảng ba lần trong mười lần; còn nếu chỉ dùng 5 hạt giống, nó bỏ lỡ tới bốn lần trong năm lần. Không bác bỏ được giả thuyết gốc khi năng lực kiểm định chỉ đạt $0.2$ hầu như chẳng mang lại thông tin gì. Trong thực tế, người thiết kế thí nghiệm thường nhắm tới năng lực kiểm định tối thiểu là $0.8$.

<!--en:f53d258d-->
### Cỡ mẫu

<!--en:68ce6eb1-->
Thay vì đợi làm xong mới phát hiện thí nghiệm thiếu năng lực kiểm định, ta có thể lập kế hoạch chọn cỡ mẫu ngay từ đầu. Cho công thức năng lực kiểm định bằng $1-\beta$ dẫn tới $\delta\sqrt n-z_{1-\alpha/2}=z_{1-\beta}$, và giải theo $n$ cho ta cỡ mẫu cần thiết để phát hiện mức tác động chuẩn hóa $\delta$ ở mức ý nghĩa $\alpha$ với năng lực kiểm định $1-\beta$:

<!--en:1df798ad-->
Hãy để ý quy luật tăng dốc theo $1/\delta^2$: giảm một nửa cỡ tác động mục tiêu đòi hỏi lượng dữ liệu gấp bốn lần. Với mốc tiêu chuẩn $\alpha=0.05$ và năng lực kiểm định $0.8$, ta có $z_{0.975}\approx1.960$ và $z_{0.8}\approx0.842$, rút gọn thành quy tắc ngón tay cái rất tiện dụng $n\approx7.85/\delta^2$. :numref:`fig_mdl-power` vẽ các đường cong năng lực kiểm định tương ứng qua nhiều cỡ tác động.

<!--en:3554721a-->
![Năng lực của kiểm định $z$ hai phía tại $\alpha=0.05$ theo cỡ mẫu $n$, mỗi đường cong ứng với một mức tác động chuẩn hóa $\delta$. Mỗi đường bắt đầu gần mức $\alpha$ (đường chấm chấm), nơi phép kiểm định chỉ bác bỏ do ngẫu nhiên, rồi leo dần về $1$. Đường nét đứt đánh dấu mục tiêu năng lực kiểm định $0.8$, đạt được tại $n\propto 1/\delta^2$: khoảng 8 quan sát khi $\delta=1$, tăng lên tới khoảng 78 500 khi $\delta=0.01$.](../img/mdl-prob-power.svg)

<!--en:cf257f58-->
Khi so sánh hai nhóm độc lập gồm $k$ quan sát mỗi nhóm có cùng độ lệch chuẩn $\sigma$, phương sai của hiệu tăng gấp đôi thành $\textrm{Var}(\bar x_B-\bar x_A)=2\sigma^2/k$. Theo đó, cỡ mẫu yêu cầu cho mỗi nhóm cũng tăng gấp đôi:

<!--en:07f3e8f8-->
Đối với bài toán so sánh mô hình có $\delta=0.8$, để chạm mức năng lực kiểm định 80% cần $k=2\cdot7.85/0.64\approx25$ hạt giống cho mỗi mô hình, giải thích vì sao mức 20 hạt giống vừa vặn hụt ngưỡng mục tiêu.

<!--en:1f74badb-->
### So sánh ghép cặp

<!--en:e6d5e44d-->
Bây giờ hãy quay lại câu đố mở đầu của mục: hai bộ phân loại đạt điểm 912 và 921 trên 1000 câu hỏi. Trước đó ta đã nhận xét rằng việc xem hai điểm số này độc lập với nhau khiến khoảng cách bị chôn vùi trong nhiễu. Thế nhưng điểm mấu chốt là cả hai mô hình đã trả lời *cùng một bộ* 1000 câu hỏi. Có những câu dễ đối với cả hai mô hình và có những câu khó đối với cả hai, và phép phân tích không ghép cặp đã gộp toàn bộ độ khó câu hỏi dùng chung ấy vào thành nhiễu.

<!--en:863ae1d5-->
Phép so sánh *ghép cặp* gọt bỏ phần biến thiên chung đó bằng cách làm việc trực tiếp trên hiệu theo từng câu hỏi $d_i\in\{-1,0,1\}$, được định nghĩa bằng chỉ báo trả lời đúng của mô hình B trừ đi của mô hình A tại câu hỏi $i$. Bất cứ khi nào hai mô hình trùng ý kiến thì $d_i=0$. Giả sử chúng bất đồng trên 41 câu hỏi: riêng mô hình B đúng 25 câu và riêng mô hình A đúng 16 câu, tạo ra mức dẫn trước ròng $+9$ (0.9 điểm phần trăm). Dưới giả thuyết gốc rằng hai mô hình có thể hoán đổi cho nhau, mỗi câu bất đồng giống như một lần tung đồng xu cân bằng, có xác suất nghiêng về A hoặc B ngang nhau. Do đó, phép mô phỏng phân phối gốc phù hợp sẽ lật dấu ngẫu nhiên từng giá trị $d_i$ khác 0, một quy trình được gọi là *kiểm định hoán vị đổi dấu*. Hãy chạy kiểm định này trên 41 câu bất đồng đó.

<!--en:744450f8-->
Kiểm định đổi dấu trả về $p\approx0.21$ (thay phép lật dấu ngẫu nhiên bằng xác suất nhị thức chính xác sẽ cho kiểm định McNemar). Hãy đối chiếu kết quả này với phép phân tích không ghép cặp trên đúng cùng bộ số đếm ấy, vốn chỉ cho khoảng cách bằng $0.7$ lần sai số chuẩn và $p\approx0.47$. Việc ghép cặp cắt giảm một nửa sai số chuẩn của độ chênh, từ $0.012$ xuống còn $\sqrt{41}/1000\approx0.006$, bởi 959 câu hỏi mà hai mô hình đồng thuận không còn bơm thêm nhiễu nữa. Dẫu vậy, tỷ số chia 25 so với 16 trong 41 câu bất đồng vẫn quá nhỏ để thuyết phục: khoảng cách chín câu hỏi trên bài kiểm tra 1000 câu chưa đủ xác lập rằng mô hình B vượt trội hơn.

<!--en:022490bf-->
Ghép cặp phát huy giá trị lớn nhất khi bạn thiết kế phép đánh giá ngay từ đầu. Giả sử hai mô hình có độ chính xác thực là 90% và 91% đồng thời bất đồng trên 4% số câu hỏi (riêng B đúng 2.5%, riêng A đúng 1.5%). Khi đó $d_i$ có kỳ vọng $0.01$ và phương sai $\mathbb{E}[d_i^2]-0.01^2=0.04-0.0001=0.0399$, cho mức tác động chuẩn hóa $\delta=0.01/\sqrt{0.0399}\approx0.050$. Theo :eqref:`eq_mdl-power-sample-size`, kiểm định ghép cặp đạt năng lực kiểm định 80% chỉ với khoảng $7.85\cdot0.0399/0.01^2\approx3{,}100$ câu hỏi. Ngược lại, đánh giá hai mô hình trên hai tập kiểm tra độc lập tách rời để lại phương sai không ghép cặp bằng $0.9\cdot0.1+0.91\cdot0.09=0.1719$ trên mỗi cặp câu hỏi, đòi hỏi tới khoảng $7.85\cdot0.1719/0.01^2\approx13{,}500$ câu hỏi *cho mỗi mô hình*.

<!--en:95a533fa-->
Trong ví dụ này, việc ghép cặp thu nhỏ từng tập kiểm tra hơn bốn lần và giảm tổng công sức gán nhãn gần chín lần, và mức tiết kiệm còn lớn hơn nữa khi hai mô hình đồng thuận thường xuyên hơn. Quy tắc thực hành rất rõ ràng: hãy luôn đánh giá các mô hình cạnh tranh trên cùng một tập kiểm tra và phân tích hiệu số theo từng câu hỏi. Nguyên lý tương tự cũng áp dụng cho hạt giống ngẫu nhiên: khi hai mô hình dùng chung các hạt giống huấn luyện, hãy lật dấu của các hiệu số theo từng hạt giống (bài tập :exref:`ex_mdl-statistics-paired-comparisons`).

<!--en:450378e3-->
### Kiểm định bội

<!--en:e3c7ede7-->
Mọi đảm bảo về mức ý nghĩa từ đầu tới giờ, $P(\textrm{reject}\mid H_0)=\alpha$, đều giả định ta chỉ chạy *một* phép kiểm định duy nhất được chọn trước. Thế nhưng trong học máy, các đợt quét siêu tham số thường xuyên chạy hàng chục phép so sánh cùng lúc. Giả sử bạn so sánh 20 cấu hình mới với một đường cơ sở trong khi thực chất không cấu hình nào tốt hơn, kiểm định từng cấu hình ở mức $\alpha=0.05$. Nếu các phép kiểm định độc lập nhau, xác suất để ít nhất một cấu hình trông có vẻ có ý nghĩa thống kê một cách giả tạo là $1-0.95^{20}\approx0.64$. Chỉ nhặt ra những mô hình thắng cuộc để báo cáo, hoặc liên tục chỉnh sửa cách phân tích cho tới khi $p\le\alpha$ (*trục lợi trị số $p$*), chắc chắn sẽ biến nhiễu thuần túy thành những mức cải thiện trông như đủ chuẩn công bố.

<!--en:4a4db39f-->
Biện pháp bảo vệ đơn giản nhất là *hiệu chỉnh Bonferroni* :cite:`Bonferroni.1936`: khi chạy $m$ phép kiểm định, hãy hạ ngưỡng của từng kiểm định riêng lẻ xuống $\alpha/m$. Ký hiệu $A_j$ là biến cố kiểm định thứ $j$ bác bỏ nhầm một giả thuyết gốc đúng, cận hợp cho ta

<!--en:01e5ef4b-->
Hãy để ý tính tổng quát đáng nể của cận này: nó chặn xác suất mắc *bất kỳ* phát hiện giả nào ở mức tối đa $\alpha$ mà không cần đặt giả định gì về mối tương quan giữa $m$ phép kiểm định. Với 20 phép kiểm định độc lập chạy ở ngưỡng $0.05/20$, nguy cơ xuất hiện ít nhất một dương tính giả giảm mạnh từ $0.64$ xuống $1-(1-0.0025)^{20}\approx0.049$.

<!--en:397c9b86-->
Đáng tiếc là khi $m$ lên tới hàng trăm hay hàng nghìn, phép chia cho $m$ làm ngưỡng Bonferroni khắt khe đến mức những phát hiện chân thực cũng bị chôn vùi theo. Trong sàng lọc quy mô lớn, các nhà thống kê thay vào đó kiểm soát *tỷ lệ phát hiện giả*, tức tỷ phần kỳ vọng của các dương tính giả trong tổng số những giả thuyết bị ta bác bỏ. Quy trình Benjamini–Hochberg :cite:`Benjamini.Hochberg.1995` giữ tỷ lệ này ở mức không vượt quá $\alpha$ bất cứ khi nào các trị số $p$ độc lập hoặc phụ thuộc dương; bài tập :exref:`ex_mdl-statistics-multiple-comparisons` giới thiệu quy tắc này và kiểm chứng nó qua mô phỏng.

<!--en:b5917577-->
## Khoảng tin cậy

<!--en:8d83ce42-->
Một trị số $p$ chỉ trả lời câu hỏi có–không về một giá trị tham số ứng viên đơn lẻ. Trong thực tế, ta thường muốn nhiều hơn thế: toàn bộ miền giá trị tham số tương thích với dữ liệu, được báo cáo trực tiếp dưới dạng thanh sai số bao quanh ước lượng của ta.

<!--en:6bbade3f-->
### Định nghĩa và diễn giải

<!--en:6fdf365e-->
Một *khoảng tin cậy* được tạo ra bởi một quy tắc có đảm bảo bắt trúng tham số cố định chưa biết trong một tỷ phần xác định các thí nghiệm lặp lại :cite:`Neyman.1937`. Phát biểu chặt chẽ, khoảng tin cậy mức $1-\alpha$ là một khoảng ngẫu nhiên $C_n$ được tính từ dữ liệu sao cho

<!--en:4365ef00-->
Ta chủ ý viết $C_n\ni\theta$ thay vì $\theta\in C_n$ để nhấn mạnh nơi tính ngẫu nhiên cư ngụ: $\theta$ là một con số cố định, còn khoảng $C_n$ dịch chuyển từ bộ dữ liệu này sang bộ dữ liệu kế tiếp. Xác suất $1-\alpha$ là thuộc tính của *quy trình*. Qua nhiều thí nghiệm độc lập, ít nhất 95% số khoảng tin cậy 95% thu được sẽ bao phủ $\theta$. Bất kỳ một khoảng cụ thể nào bạn tính ra cũng chỉ hoặc chứa $\theta$ hoặc bỏ lỡ nó, và bản thân khoảng đó không mang dấu hiệu nào cho biết trường hợp nào đã xảy ra. :numref:`fig_mdl-prob-coverage` minh họa điều này bằng 100 khoảng tin cậy rút ra từ 100 mẫu độc lập. Nhiều khoảng tin cậy dùng trong thực hành chỉ thỏa mãn đảm bảo này ở giới hạn mẫu lớn: một khoảng tin cậy mức $1-\alpha$ *tiệm cận* thỏa mãn $\liminf_{n\to\infty}P_\theta(C_n\ni\theta)\ge1-\alpha$ với mọi $\theta$.

<!--en:80e741db-->
![Một trăm khoảng tin cậy 95%, mỗi khoảng được dựng từ một mẫu độc lập riêng, vẽ đối chiếu với kỳ vọng thực cố định (đường nét đứt). Đa số các khoảng bao phủ giá trị thực trong khi những khoảng màu cam bỏ lỡ. Đảm bảo 95% mô tả tỷ lệ trúng dài hạn của quy trình; một khoảng đơn lẻ không cho biết liệu nó đã thành công hay chưa.](../img/mdl-prob-coverage.svg)

<!--en:b06b64ac-->
### Khoảng tin cậy Gauss

<!--en:a089bb5c-->
Hãy bắt đầu với trường hợp gọn gàng nhất mà mọi bước biến đổi đều chính xác tuyệt đối. Giả sử $x_1,\ldots,x_n$ là các biến i.i.d. tuân theo $\mathcal N(\mu,\sigma^2)$ với $\sigma$ đã biết. Vì $\bar x\sim\mathcal N(\mu,\sigma^2/n)$, việc đặt nửa bề rộng bằng $h=z_{1-\alpha/2}\,\sigma/\sqrt n$ đảm bảo $\bar x$ rơi trong phạm vi $h$ quanh $\mu$ với xác suất $1-\alpha$. Bây giờ hãy đảo chiều bất đẳng thức đó để đọc nó như một mệnh đề về $\mu$:

<!--en:b3e94417-->
Suy ra $P_\mu(\mu\in[\bar x-h,\bar x+h])=1-\alpha$ với mọi $\mu$. Phép đảo đại số giản dị ấy chính là toàn bộ ý tưởng cốt lõi đằng sau khoảng tin cậy. Tại $\alpha=0.05$, khoảng tin cậy này là $\bar x\pm1.96\,\sigma/\sqrt n$.

<!--en:fe74aa78-->
Trong các bài toán thực tế $\sigma$ hiếm khi được biết trước, nên ta thay bằng độ lệch chuẩn mẫu $s$ từ :eqref:`eq_mdl-unbiased-var`. Một khi $s$ được ước lượng từ dữ liệu, thống kê đã Student hóa $T=(\bar x-\mu)/(s/\sqrt n)$ không còn tuân theo phân phối chuẩn nữa. Đối với dữ liệu Gauss, nó tuân theo phân phối $t$ Student với $n-1$ bậc tự do :cite:`Student.1908`, có phần đuôi nặng hơn phân phối chuẩn nhằm bù đắp cho sự ngẫu nhiên tăng thêm ở $s$. (Tại đây ta tạm công nhận phân phối này; bài tập :exref:`ex_mdl-distributions-student-t` sẽ suy dẫn nó như một phân phối Gauss có độ chính xác ngẫu nhiên.) Thay $z_{1-\alpha/2}$ bằng phân vị $t$ là $t_{n-1,1-\alpha/2}$ ta được

<!--en:3c86f07e-->
đạt độ bao phủ đúng bằng $1-\alpha$ trên dữ liệu Gauss với mọi $n\ge2$. Khi cỡ mẫu nhỏ, sự phân biệt này quan trọng vô cùng: $t_{n-1,0.975}$ bằng $12.71$ khi $n=2$, bằng $2.776$ khi $n=5$ và bằng $1.984$ khi $n=100$, hội tụ dần về $1.96$ khi $n$ tăng lên. Khoảng tin cậy chủ lực được dùng rộng rãi trong công việc ứng dụng đơn giản thay trực tiếp giới hạn mẫu lớn vào,

<!--en:d304f64c-->
tạo thành khoảng tin cậy 95% tiệm cận vốn hơi hẹp hơn mức cần thiết ở mọi $n$ hữu hạn. Đối với dữ liệu Gauss, độ bao phủ thực sự của nó là $P(|t_{n-1}|\le1.96)$, rất sát mức danh định khi $n=100$ ($0.947$) nhưng tụt xuống chỉ còn $0.878$ khi $n=5$.

<!--en:d35d7447-->
Nếu dữ liệu không tuân theo phân phối Gauss thì sao? Theo định lý giới hạn trung tâm (:numref:`subsec_mdl-gaussian-clt`), đại lượng $\sqrt n(\bar x-\mu)/\sigma$ hội tụ về phân phối chuẩn tắc bất cứ khi nào phương sai hữu hạn, đồng thời $s$ hội tụ về $\sigma$ theo luật số lớn. Do đó, :eqref:`eq_mdl-gauss_confidence` vẫn là khoảng tin cậy 95% tiệm cận cho kỳ vọng của *mọi* phân phối có phương sai hữu hạn. Việc $n$ cần lớn tới đâu phụ thuộc vào hình dạng dữ liệu: các phân phối lệch cần nhiều mẫu hơn (bài tập :exref:`ex_mdl-statistics-coverage-small-n`), và những mức độ chính xác sát 100% còn cần nhiều mẫu hơn gấp bội vì rất nhiều tập kiểm tra cho điểm tuyệt đối kèm phương sai mẫu bằng không (bài tập :exref:`ex_mdl-statistics-delta-boundary`). Trong mọi trường hợp, nửa bề rộng đều co lại theo tỷ lệ $1/\sqrt n$, nên muốn thu hẹp thanh sai số đi một nửa luôn đòi hỏi lượng dữ liệu gấp bốn lần.

<!--en:70b1e2c5-->
Vì độ chính xác kiểm tra là trung bình của các chỉ báo 0/1 với $s^2\approx\hat\theta(1-\hat\theta)$, cùng công thức ấy cho ta $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/n}$, được gọi là *khoảng Wald*. Hãy tính khoảng này cho bộ phân loại 1000 câu hỏi và cho ví dụ tung đồng xu xuyên suốt của ta (9 lần ngửa trong 13 lần tung).

<!--en:54ee8e6e-->
Đối với bộ phân loại, ta thu được $91.2\%\pm1.8$ điểm phần trăm. Đối với đồng xu, khoảng $(0.44,0.94)$ chứa rộng rãi giá trị $\tfrac12$, xác nhận rằng 13 lần tung là quá ít để kết luận đồng xu bị lệch. Muốn ghim xác suất mặt ngửa của đồng xu vào phạm vi $\pm0.05$ sẽ cần khoảng $1.96^2\cdot0.69\cdot0.31/0.05^2\approx330$ lần tung.

<!--en:9626b63a-->
Sẽ rất sáng tỏ nếu đặt kết quả này bên cạnh *khoảng khả tín* Bayes cho cùng đồng xu ấy. Phân tích theo trường phái Bayes xem bản thân $\theta$ là biến ngẫu nhiên, đặt một phân phối tiên nghiệm lên nó và báo cáo một khoảng chứa xác suất hậu nghiệm $1-\alpha$ khi biết kết quả các lần tung. Với tiên nghiệm đều, phân phối hậu nghiệm là $\mathrm{Beta}(10,5)$ (:numref:`sec_mdl-exponential-family`), có khoảng khả tín trung tâm 95% (nằm giữa phân vị hậu nghiệm mức 2.5% và 97.5%) là $(0.42,0.87)$. Mặc dù hai cặp con số trông khá giống nhau ở đây, hai loại khoảng này đưa ra những khẳng định khác hẳn nhau về bản chất. Khoảng khả tín phát biểu rằng dưới tiên nghiệm đã chọn, $\theta$ nằm trong $(0.42,0.87)$ với xác suất $0.95$. Khoảng tin cậy lại phát biểu rằng quy trình dựng khoảng của nó bẫy được tham số thực cố định $\theta$ trong ít nhất 95% số thí nghiệm lặp lại, bất kể giá trị $\theta$ bằng bao nhiêu. Cũng cần ghi nhớ rằng khoảng Wald chỉ đạt đảm bảo độ bao phủ theo nghĩa tiệm cận: với 13 lần tung, độ bao phủ thực sự của nó chỉ khoảng 91% tại $\theta=\frac12$ và rơi xuống dưới 50% tại $\theta=0.05$.

<!--en:7439411d-->
Vì độ bao phủ là một tần suất qua các thí nghiệm lặp lại, ta có thể kiểm tra trực tiếp nó bằng mô phỏng. Hãy rút 1000 bộ dữ liệu độc lập mỗi bộ gồm $n=100$ quan sát chuẩn tắc, tính khoảng tiệm cận :eqref:`eq_mdl-gauss_confidence` trên từng bộ rồi đếm xem có bao nhiêu khoảng bao phủ kỳ vọng thực $0$.

<!--en:67357641-->
Khoảng đầu tiên bao phủ $0$ trong khoảng 95% số lần chạy, và tổng số lần trúng dao động quanh 947 (thường trong phạm vi $\pm14$) thay vì 950. Mức hụt ba lần trúng đó không phải nhiễu ngẫu nhiên. Tại $n=100$, phân vị $t$ chính xác là $t_{99,0.975}=1.984$ chứ không phải $1.96$, nên độ bao phủ thực sự của khoảng dùng hệ số 1.96 là $P(|t_{99}|\le1.96)=0.947$. Độ phân tán $\pm14$ quanh mức 947 đơn giản là hai lần độ lệch chuẩn nhị thức, $2\sqrt{1000\cdot0.947\cdot0.053}\approx14$. Chính công thức này cũng cho thanh sai số của độ chính xác trung bình qua $k$ hạt giống huấn luyện: lấy độ lệch chuẩn giữa các hạt giống chia cho $\sqrt k$, rồi nhân với phân vị phù hợp.

<!--en:fb282910-->
### Kiểm định và khoảng tin cậy

<!--en:8b92aac1-->
Hẳn bạn đã nhận ra con số $1.96$ vừa xuất hiện hai lần: một lần làm ngưỡng bác bỏ của kiểm định $z$, và một lần nữa làm hệ số nhân trong khoảng tin cậy Gauss. Đó không phải sự trùng hợp; kiểm định giả thuyết và khoảng tin cậy là hai mặt của cùng một đồng xu.

<!--en:398dd4a9-->
Xét dữ liệu Gauss với $\sigma$ đã biết. Kiểm định $z$ hai phía cho $H_0\!:\mu=\mu_0$ không bác bỏ $H_0$ đúng khi $|T|\le z_{1-\alpha/2}$, trong đó $T=\sqrt n(\bar x-\mu_0)/\sigma$. Biến đổi lại bất đẳng thức ấy cho ta $|\bar x-\mu_0|\le h$ với $h=z_{1-\alpha/2}\,\sigma/\sqrt n$, đơn giản phát biểu rằng $\mu_0\in[\bar x-h,\,\bar x+h]$. Nói ngắn gọn, *khoảng tin cậy 95% chính là tập hợp các giá trị giả thuyết gốc được một phép kiểm định mức 5% giữ lại*. Đảm bảo độ bao phủ của nó suy ra tức thì từ tỷ lệ sai lầm loại I của phép kiểm định: với mọi $\mu$, ta có $P_\mu(\mu\in[\bar x-h,\bar x+h])=1-P_\mu(\textrm{the test of }H_0\!:\mu\textrm{ rejects})=1-\alpha$.

<!--en:5b739877-->
Điều khiến tính đối ngẫu này hữu dụng đến vậy là nó đúng cho *bất kỳ* họ kiểm định giả thuyết nào. Nếu ứng với mọi giá trị ứng viên $\theta_0$ ta đều có một phép kiểm định mức $\alpha$ cho $H_0\!:\theta=\theta_0$, thì việc gom tất cả những giá trị $\theta_0$ không bị phép kiểm định bác bỏ sẽ tự động tạo thành một tập tin cậy mức $1-\alpha$ theo đúng lập luận một dòng nêu trên. Bất cứ khi nào một công thức tường minh thất bại hoặc cho kết quả phi lý, ta có thể nghịch đảo một phép kiểm định để thay thế. Chẳng hạn, nếu mô hình trả lời đúng 29 trên 30 câu hỏi, khoảng Wald vươn một cách vô lý vượt quá cả mức độ chính xác bằng $1$, trong khi nghịch đảo kiểm định nhị thức chính xác luôn cho một khoảng hợp lệ nằm gọn trong $[0,1]$ (bài tập :exref:`ex_mdl-statistics-delta-boundary`).

<!--en:5f7258e1-->
Tính đối ngẫu này cũng gợi ý một thói quen tốt hơn khi so sánh hai mô hình: hãy báo cáo khoảng tin cậy cho hiệu số, chẳng hạn $\bar x_B-\bar x_A\pm1.96\,\sigma\sqrt{2/k}$ qua $k$ hạt giống. Khoảng này loại trừ điểm $0$ khi và chỉ khi phép kiểm định giả thuyết bác bỏ, đồng thời cho bạn thấy ngay mức cải thiện thực sự có thể lớn đến đâu.

<!--en:f0ab668e-->
### Phương pháp delta

<!--en:ad317554-->
Nhiều khi ta không quan tâm trực tiếp đến bản thân $\hat\theta$ mà quan tâm tới một hàm trơn $g(\hat\theta)$ của nó: tỷ số cược logarit (log-odds) của độ chính xác, tỷ số giữa hai hàm mất mát hoặc mức giảm lỗi tương đối. Làm thế nào để lan truyền thanh sai số đi qua hàm $g$? Khi $g$ khả vi tại $\theta$, khai triển Taylor bậc nhất cho ta

<!--en:8daad20d-->
Xét cục bộ quanh $\theta$, hàm $g$ đơn giản co giãn các độ lệch nhỏ theo độ dốc $|g'(\theta)|$ của nó. Lấy độ lệch chuẩn và thay $\hat\theta$ cho tham số chưa biết $\theta$ trong $g'$ sẽ dẫn tới *phương pháp delta* :cite:`Wasserman.2013`:

<!--en:1e68caed-->
Hãy thử áp dụng lên một con số cụ thể. Độ chính xác $\hat\theta=0.90$ trên $n=1{,}000$ câu hỏi có sai số chuẩn $\textrm{se}(\hat\theta)=\sqrt{0.9\cdot0.1/1000}\approx0.0095$. Đại lượng log-odds của nó $g(\hat\theta)=\log\frac{\hat\theta}{1-\hat\theta}\approx2.20$ có đạo hàm $g'(\hat\theta)=1/(\hat\theta(1-\hat\theta))\approx11.1$, nên sai số chuẩn của log-odds xấp xỉ bằng $11.1\cdot0.0095\approx0.105$.

<!--en:ecf0dc88-->
Cùng phép tuyến tính hóa ấy mở rộng trực tiếp sang một vector ước lượng $\hat{\boldsymbol\theta}$ có ma trận hiệp phương sai $\boldsymbol\Sigma$, cho $\textrm{Var}(g(\hat{\boldsymbol\theta}))\approx\nabla g^\top\boldsymbol\Sigma\,\nabla g$. Để ý rằng các hiệp phương sai ngoài đường chéo trong $\boldsymbol\Sigma$ đóng vai trò rất quan trọng: nếu bạn lấy tỷ số của hai mất mát cùng đo trên một tập kiểm tra, tử số và mẫu số sẽ dao động cùng chiều với nhau.

<!--en:ef525813-->
Giống như mọi phép xấp xỉ tuyến tính khác, phương pháp delta có những giới hạn rõ rệt. Thứ nhất, nó đòi hỏi $g'(\theta)\ne0$: tại một điểm dừng chẳng hạn $g(\theta)=(\theta-\frac12)^2$ tính tại $\theta=\frac12$, số hạng tuyến tính triệt tiêu và $g(\hat\theta)$ dao động với tốc độ nhanh hơn là $1/n$ thay vì $1/\sqrt n$. Thứ hai, $\hat\theta$ phải nằm trong miền mà $g$ gần như tuyến tính, điều kiện này bị phá vỡ khi độ chính xác tiến rất sát 100% (bài tập :exref:`ex_mdl-statistics-delta-boundary`). Và khi một thống kê hoàn toàn không có đạo hàm tiện dụng nào, ta cần một hướng tiếp cận khác hẳn: lấy mẫu lại.

<!--en:43400867-->
## Phương pháp bootstrap

<!--en:9fdf1c09-->
Mọi sai số chuẩn mà ta tính từ đầu tới giờ đều xuất phát từ công thức giải tích. Thế nhưng rất nhiều đại lượng ta quan tâm trong thực hành, chẳng hạn trung vị mẫu, chỉ số AUC hay điểm BLEU, cũng dao động giữa các tập kiểm tra hệt như độ chính xác nhưng lại không có công thức gọn gàng nào cho phương sai của chúng. Phương pháp bootstrap giải quyết vấn đề này bằng cách mô phỏng phân phối lấy mẫu trực tiếp từ dữ liệu. Dưới đây, trước hết ta kiểm chứng phương pháp trên một trường hợp đã biết sẵn đáp án lý thuyết, sau đó áp dụng nó cho bài toán không có công thức đơn giản, và cuối cùng khảo sát hai tình huống thất bại rất giàu tính gợi mở của nó.

<!--en:573bedc0-->
### Nguyên lý thay thế trực tiếp

<!--en:3956cf74-->
Nếu biết phân phối sinh dữ liệu thực sự $F$, việc tìm phân phối lấy mẫu của *bất kỳ* thống kê nào cũng dễ như trở bàn tay: chỉ cần rút hàng nghìn bộ dữ liệu mới từ $F$ rồi tính lại thống kê trên từng bộ. Tất nhiên ta không biết $F$. Phương pháp *bootstrap* :cite:`Efron.1979` thực hiện một phép thế táo bạo: thay phân phối chưa biết $F$ bằng *phân phối thực nghiệm* $\hat F_n$, đặt xác suất $1/n$ lên từng điểm trong $n$ điểm dữ liệu quan sát được. Rút một mẫu mới cỡ $n$ từ $\hat F_n$ đơn giản chính là lấy mẫu $n$ điểm từ dữ liệu hiện có *có hoàn lại*. Toàn bộ thuật toán chỉ gói gọn trong ba bước:

<!--en:1baebcb1-->
1. Rút $n$ điểm từ mẫu quan sát được theo kiểu có hoàn lại để tạo ra một *mẫu rút lại bootstrap* (một số điểm gốc xuất hiện nhiều lần, một số điểm khác không xuất hiện lần nào).

<!--en:36ea29fa-->
2. Tính lại thống kê $\hat\theta^*$ trên mẫu rút lại đó.

<!--en:62fb47b1-->
3. Lặp lại $R$ lần để thu thập các bản sao $\hat\theta^*_1,\ldots,\hat\theta^*_R$.

<!--en:3f250d62-->
Độ lệch chuẩn của $R$ bản sao ấy ước lượng $\textrm{se}(\hat\theta)$, còn hai phân vị mức $\alpha/2$ và $1-\alpha/2$ của chúng tạo thành *khoảng tin cậy phân vị*. :numref:`fig_mdl-bootstrap` minh họa quy trình này. Đằng sau vẻ giản dị ấy là hai giả định then chốt: các quan sát phải độc lập cùng phân phối (i.i.d.), và thống kê cần tính phải biến thiên trơn tru dưới những nhiễu loạn nhỏ của dữ liệu.

<!--en:5f64c7ae-->
![Quy trình bootstrap thông thường. Xuất phát từ một mẫu quan sát ban đầu (trên bên trái), ta rút nhiều mẫu mới có cùng kích thước theo kiểu có hoàn lại (dưới bên trái, nơi chiều cao vạch đếm số lần mỗi quan sát được chọn) rồi tính lại thống kê, ở đây là trung vị. Biểu đồ tần suất của các bản sao (bên phải) xấp xỉ phân phối lấy mẫu quanh $\hat\theta$ (đường nét đứt): độ lệch chuẩn của nó ước lượng sai số chuẩn, còn các phân vị trung tâm tạo thành khoảng phân vị. Biểu đồ trông lởm chởm vì trung vị của bất kỳ mẫu rút lại nào cũng buộc phải trùng với một trong vài giá trị quan sát được; sự vón cục nhẹ này sẽ biến thành thất bại hoàn toàn đối với giá trị cực đại.](../img/mdl-prob-bootstrap.svg)

<!--en:22c5f655-->
### Sai số chuẩn bootstrap

<!--en:872c5b08-->
Trước khi đặt niềm tin vào bootstrap trên một thống kê khó, hãy đối chiếu nó với công thức mà ta đã biết rõ. Tập kiểm tra mở đầu của ta có 912 câu trả lời đúng và 88 câu sai, ứng với sai số chuẩn lý thuyết $0.0090$. Hãy lấy mẫu lại 1000 chỉ báo nhị phân đó 5000 lần xem liệu bootstrap có khôi phục đúng con số ấy không.

<!--en:77f544fe-->
Hai ước lượng khớp nhau trong phạm vi vài phần trăm. Bây giờ hãy chuyển sang một thống kê không có công thức sai số chuẩn dạng đóng tiện dụng trong thực tế: trung vị của 200 mẫu rút từ phân phối mũ có kỳ vọng bằng 1, một phân phối lệch phải có trung vị thực $\log2\approx0.69$ nằm thấp hơn kỳ vọng của nó. Thực ra vẫn tồn tại một công thức tiệm cận cho sai số chuẩn của trung vị là $1/(2f(m)\sqrt n)$, trong đó $f(m)$ là hàm mật độ tính tại trung vị $m$ (bài tập :exref:`ex_mdl-statistics-median-se`), nhưng ngoài đời thực ta không biết $f(m)$. Trong thí nghiệm tổng hợp này ta *biết* chính xác $f(m)=e^{-\log2}=\frac12$, cho mốc chuẩn lý thuyết $1/\sqrt{200}\approx0.071$ để đánh giá chất lượng của bootstrap.

<!--en:9d070250-->
Dù không hề được cung cấp hàm mật độ, bootstrap thường trả về kết quả quanh mức $0.07$. Qua các bộ dữ liệu khác nhau, trung vị mẫu dao động quanh $\log2$ (thường trong phạm vi $0.15$), và bản thân sai số chuẩn bootstrap cũng biến thiên trong khoảng từ $0.05$ đến $0.11$. Vì sao lại dao động mạnh như vậy? Bởi trung vị của bất kỳ mẫu rút lại nào cũng buộc phải bằng đúng một trong vài điểm dữ liệu gốc nằm gần chính giữa mẫu, khiến phân phối bootstrap bị vón cục và nhạy cảm với khoảng cách ngẫu nhiên giữa những điểm ấy. Hệ quả là khoảng tin cậy phân vị hơi thô và đôi lúc chỉ vừa vặn bao phủ $\log2$. Dẫu vậy, trung vị vẫn đủ trơn để bootstrap giữ được hiệu lực, vì mật độ nền tại trung vị dương ngặt.

<!--en:76da25c7-->
### Những trường hợp bootstrap thất bại

<!--en:f592ff93-->
Biết khi nào bootstrap gãy đổ cũng quan trọng không kém. Cả hai giả định cốt lõi của nó là tính trơn và tính độc lập đều có thể bị vi phạm trong thực tế.

<!--en:7cd7f950-->
Thứ nhất, bootstrap thất bại khi thống kê phụ thuộc quá gắt vào các điểm dữ liệu cực trị. Phản ví dụ kinh điển là giá trị lớn nhất của mẫu. Giả sử $x_1,\ldots,x_n$ là các biến i.i.d. phân phối đều trên $[0,\theta]$, với ước lượng $\hat\theta=\max_i x_i$. Bất kỳ mẫu rút lại bootstrap nào cũng đạt đúng cùng giá trị lớn nhất $\hat\theta$ trừ phi cả $n$ lượt rút đều tình cờ bỏ sót quan sát lớn nhất duy nhất đó, dẫn tới

<!--en:8a81c505-->
Như vậy, phân phối bootstrap dồn tới 63% khối lượng xác suất vào một điểm duy nhất, mặc dù phân phối lấy mẫu thực sự của $\hat\theta$ là liên tục. Tệ hơn nữa, không một mẫu rút lại nào có thể vượt quá $\hat\theta$ vốn nhỏ hơn ngặt so với $\theta$, nên khoảng tin cậy phân vị có xác suất bằng không trong việc chứa $\theta$.

<!--en:c0815b8f-->
Thứ hai, bootstrap thất bại khi bạn lấy mẫu lại trên những đơn vị không độc lập với nhau, một cái bẫy rất phổ biến trong các bộ kiểm chuẩn NLP và thị giác hiện đại. Hãy xét một bộ kiểm chuẩn đọc hiểu gồm $G$ đoạn văn với $m$ câu hỏi cho mỗi đoạn. Nếu mô hình hiểu sai một đoạn văn, nó có xu hướng trả lời sai hàng loạt câu hỏi của đoạn đó cùng lúc. Giả sử các chỉ báo trả lời đúng của hai câu hỏi thuộc cùng một đoạn văn có hệ số tương quan $\rho$, trong khi các đoạn văn khác nhau thì độc lập. Khi đó độ chính xác tổng thể có phương sai

<!--en:f54447ef-->
bị phình to theo hệ số $1+(m-1)\rho$ so với trường hợp có $Gm$ câu hỏi độc lập. Một phép bootstrap ngây thơ lấy mẫu lại từng câu hỏi riêng lẻ sẽ phớt lờ mối tương quan nội đoạn này và đánh giá thấp sai số chuẩn đi $\sqrt{1+(m-1)\rho}$ lần. Ngay cả ở mức $m=20$ và tương quan khiêm tốn $\rho=0.1$, cách làm đó đã ước lượng hụt thanh sai số tới $\sqrt{2.9}\approx1.7$ lần :cite:`Miller.2024`. Cách khắc phục rất trực tiếp: hãy lấy mẫu lại nguyên cả đoạn văn thay vì từng câu hỏi lẻ (bài tập :exref:`ex_mdl-statistics-clustered`).

<!--en:dbb196a0-->
Ta khép lại mục này với hai câu hỏi quan trọng còn bỏ ngỏ. Thứ nhất, ta đã học cách đánh giá và gắn thanh sai số cho một ước lượng cho trước, nhưng chưa đặt câu hỏi làm sao để *xây dựng* một ước lượng tốt ngay từ đầu, hay bất kỳ ước lượng nào có thể ghim chặt một tham số tối đa tới mức nào; :numref:`sec_mdl-maximum_likelihood` sẽ giải đáp cả hai câu hỏi thông qua hàm hợp lý và độ cong của nó. Thứ hai, mọi đảm bảo trong mục này đều giả định chỉ có một ước lượng hoặc một phép kiểm định cố định *trước khi* nhìn thấy dữ liệu. Một mô hình được chọn vì đạt điểm cao nhất trên tập kiểm định không thỏa mãn giả định đó: chọn người thắng cuộc từ nhiều ứng viên thực chất là kiểm định bội trá hình. Trong :numref:`sec_mdl-generalization-bounds`, ta sẽ tìm hiểu cần cỡ mẫu lớn bao nhiêu để các đảm bảo thống kê giữ hiệu lực đồng thời trên toàn bộ một họ mô hình.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:e854554b-->
Mọi con số tính từ dữ liệu ngẫu nhiên đều tự thân là một biến ngẫu nhiên, và phân phối lấy mẫu của nó qua các bộ dữ liệu thay thế giả định quyết định mức độ ta có thể tin cậy con số ấy. Vì sai số bình phương trung bình tách thành bình phương độ chệch cộng phương sai, một ước lượng có chệch như trung bình co rút có thể đạt hiệu năng tốt hơn trung bình mẫu không chệch. Nhìn nhận tích phân như một kỳ vọng biến trung bình mẫu thành ước lượng Monte Carlo có tốc độ giảm sai số $\sigma/\sqrt n$ không bao giờ suy thoái theo số chiều, trái ngược với các lưới tất định. Kiểm định giả thuyết bác bỏ giả thuyết gốc khi độ chênh quan sát được rất hiếm xảy ra do ngẫu nhiên; vì trị số $p$ phân phối đều dưới giả thuyết gốc nên quy tắc bác bỏ khi $p\le\alpha$ kiểm soát tỷ lệ dương tính giả đúng ở mức $\alpha$, trong khi năng lực thống kê tăng theo tích giữa tác động chuẩn hóa với $\sqrt n$ và tăng vọt khi các mô hình cạnh tranh được ghép cặp trên cùng bộ câu hỏi. Khoảng tin cậy đơn giản là tập hợp các giá trị tham số mà kiểm định giả thuyết không bác bỏ. Cuối cùng, khi không có công thức giải tích cho sai số chuẩn, phương pháp bootstrap mô phỏng phân phối lấy mẫu bằng cách lấy mẫu lại từ dữ liệu, hoạt động hiệu quả cho các thống kê trơn trên quan sát độc lập nhưng thất bại trước các cực trị như giá trị lớn nhất cũng như trên các tập kiểm tra phân cụm.

<!--en:2294243a-->
## Bài tập

<!--en:bdbee143-->
1. [code] **Co rút trung bình mẫu.** Bài học đã chỉ ra rằng trung bình co rút $c\,\bar x$ của các biến i.i.d. $x_1,\ldots,x_n$ tuân theo $\mathcal N(\theta,\sigma^2)$ đạt MSE nhỏ nhất tại $c^\star=\theta^2/(\theta^2+\sigma^2/n)$.
    1. Hãy mở rộng mô phỏng trong bài học cho trung bình mẫu, trung bình co rút và trung vị sang một lưới hệ số $c\in[0,1]$ tại $\theta=1$, $\sigma=4$ và $n=30$. Hãy vẽ đồ thị bình phương độ chệch, phương sai và MSE theo $c$ bằng `d2l.plot`, rồi so sánh điểm cực tiểu thực nghiệm với $c^\star$.
    1. Hãy co rút về một điểm $a$ thay vì $0$ thông qua ước lượng $a+c(\bar x-a)$. Hãy tính MSE và hệ số tối ưu của nó. Bạn sẽ chọn $a$ như thế nào, và câu trả lời đó nói lên điều gì về việc chọn $0$ trong bài học?
    1. Đại lượng $c^\star$ chưa phải một ước lượng thực thụ vì nó chứa $\theta$. Hãy thay $\bar x$ cho $\theta$ và $s^2$ cho $\sigma^2$ để được $\hat c=\bar x^2/(\bar x^2+s^2/n)$, rồi đo MSE của $\hat c\,\bar x$ bằng mô phỏng tại $\theta\in\{0,1,3,10\}$. Nó thắng $\bar x$ ở đâu và thua ở đâu? Bài tập :exref:`ex_mdl-statistics-stein` chỉ ra rằng trong không gian từ ba chiều trở lên, một phép thế tương tự lại thắng tại mọi $\theta$.

   *Gợi ý cho ý (c):* tại $\theta=0$, bản thân hệ số thay thế trực tiếp cũng chịu nhiễu mạnh; hãy khảo sát phân phối của nó.
   :exlabel:`ex_mdl-statistics-shrinking-mean`

<!--en:ecfe9faf-->
1. [code] **So sánh bội.** Một đợt quét siêu tham số đối chiếu nhiều cấu hình với cùng một đường cơ sở nên thực hiện đồng thời rất nhiều phép kiểm định.
    1. Hai mươi mô hình đều không tốt hơn đường cơ sở, mỗi mô hình được so sánh với đường cơ sở bằng một phép kiểm định độc lập tại $\alpha=0.05$. Hãy tính xác suất có ít nhất một phép so sánh đạt ý nghĩa thống kê, rồi tính lại xác suất đó tại ngưỡng Bonferroni $\alpha/20$. Hãy chứng minh rằng hiệu chỉnh Bonferroni giữ xác suất xuất hiện ít nhất một dương tính giả không vượt quá $\alpha$ ngay cả khi các kiểm định phụ thuộc lẫn nhau.
    1. Quy trình Benjamini–Hochberg :cite:`Benjamini.Hochberg.1995` sắp xếp $m$ trị số $p$ theo thứ tự $p_{(1)}\le\cdots\le p_{(m)}$, tìm chỉ số $k$ lớn nhất thỏa mãn $p_{(k)}\le k\alpha/m$, và bác bỏ $k$ giả thuyết có trị số $p$ nhỏ nhất. Hãy mô phỏng một đợt quét gồm $m=200$ cấu hình, trong đó có $m_0=180$ cấu hình không mang lại tác động nào. Hãy rút các thống kê $z$ từ $\mathcal N(0,1)$ cho nhóm này và từ $\mathcal N(3,1)$ cho $20$ cấu hình còn lại, rồi tính trị số $p$ hai phía bằng `2 * norm.sf(np.abs(z))`. Qua $1{,}000$ lần lặp lại, hãy báo cáo số lượng trung bình các phát hiện thật và phát hiện giả cùng tỷ phần phát hiện giả trung bình (tỷ lệ bác bỏ là sai, hoặc quy ước bằng $0$ nếu không bác bỏ giả thuyết nào) ứng với ngưỡng chưa hiệu chỉnh $0.05$, hiệu chỉnh Bonferroni và quy trình Benjamini–Hochberg. Với các kiểm định độc lập, Benjamini–Hochberg đảm bảo kỳ vọng tỷ phần phát hiện giả tối đa là $\alpha m_0/m$. Kết quả mô phỏng có khớp với lý thuyết không?
   :exlabel:`ex_mdl-statistics-multiple-comparisons`

<!--en:152aca4a-->
1. [code] **Độ bao phủ khi $n$ nhỏ.** Khoảng tin cậy :eqref:`eq_mdl-gauss_confidence` dùng phân vị Gauss $1.96$ thay cho phân vị $t$ và giả định trung bình mẫu xấp xỉ tuân theo phân phối Gauss.
    1. Hãy chạy mô phỏng độ bao phủ trong bài học (1000 khoảng tin cậy từ các bộ dữ liệu chuẩn tắc) với $n\in\{2,5,10,30,100\}$ và $100{,}000$ phép thử, rồi ghi lại độ bao phủ của khoảng. Sau đó hãy thay $1.96$ bằng phân vị $97.5\%$ của phân phối $t$ với $n-1$ bậc tự do, lần lượt bằng $12.71$, $2.776$, $2.262$, $2.045$ và $1.984$ ứng với các giá trị $n$ trên, rồi ghi lại độ bao phủ một lần nữa.
    1. Đặt $n=2$ và thay $1.96$ bằng $1.0$, tức phân vị $75\%$ của phân phối $t$ có một bậc tự do, để khoảng tin cậy đạt độ bao phủ $50\%$. Hãy tính riêng độ bao phủ cho nhóm các khoảng ngắn hơn và nhóm các khoảng dài hơn bề rộng trung vị. Sự chênh lệch đó có mâu thuẫn với :eqref:`eq_mdl-confidence` không? Bạn có nên xem một khoảng tin cậy ngắn là dấu hiệu của một ước lượng chính xác không?
    1. Hãy rút dữ liệu từ phân phối mũ có kỳ vọng bằng $1$ tại $n=10$, giữ nguyên phân vị $t$ là $2.262$. Hãy đo độ bao phủ, đồng thời đếm riêng số khoảng nằm hoàn toàn phía dưới và số khoảng nằm hoàn toàn phía trên kỳ vọng thực. Hãy giải thích tính bất đối xứng ấy từ hình dạng của phân phối.
   :exlabel:`ex_mdl-statistics-coverage-small-n`

<!--en:9c3b232b-->
1. [code] **Phương pháp delta gần biên.** Theo :eqref:`eq_mdl-delta-method`, độ chính xác $\hat\theta=0.90$ đo trên $n=1{,}000$ ví dụ kiểm tra có đại lượng log-odds $\log\frac{\hat\theta}{1-\hat\theta}$ với sai số chuẩn khoảng $0.105$.
    1. Hãy mô phỏng $100{,}000$ tập kiểm tra bằng cách rút số lượng dự đoán đúng từ phân phối nhị thức có $n=1{,}000$ và $\theta=0.9$. Hãy so sánh độ lệch chuẩn của log-odds với giá trị tính từ phương pháp delta.
    1. Hãy lặp lại thí nghiệm với $\theta=0.999$. Hãy ước lượng tỷ phần các tập kiểm tra đạt $\hat\theta=1$, đối chiếu với giá trị chính xác của nó và cho biết log-odds của một tập kiểm tra như vậy nhận giá trị gì.
    1. Giả định nào đằng sau khai triển bậc nhất bị vi phạm tại $\theta=0.999$? Hãy tính số câu trả lời sai kỳ vọng $n(1-\theta)$ cho cả hai giá trị $\theta$, rồi giải thích vì sao chính con số đếm này, chứ không phải riêng $n$, mới là yếu tố quyết định liệu phương pháp delta và khoảng Wald có đáng tin cậy hay không.
    1. Một bộ kiểm chuẩn gồm 30 câu hỏi và mô hình trả lời đúng 29 câu. Hãy tính khoảng Wald $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/30}$ và nhận xét đầu mút phải của nó nằm ở đâu. Tiếp đó hãy nghịch đảo một phép kiểm định: với mỗi $\theta_0$ trên một lưới mịn thuộc $[0.5,1]$, hãy tính trị số $p$ hai phía chính xác của $H_0\!:\theta=\theta_0$ theo $\min\{1,\,2\min\{P_{\theta_0}(K\le29),\,P_{\theta_0}(K\ge29)\}\}$ với $K\sim\mathrm{Binomial}(30,\theta_0)$, rồi thu thập các giá trị $\theta_0$ được giữ lại tại $\alpha=0.05$. Hãy so sánh hai khoảng tin cậy cũng như độ bao phủ của chúng tại $\theta=0.95$ qua $100{,}000$ bộ kiểm chuẩn mô phỏng.
   :exlabel:`ex_mdl-statistics-delta-boundary`

<!--en:9447cb74-->
1. [code] **So sánh ghép cặp.** ● Hai mô hình được đánh giá trên cùng các ví dụ kiểm tra hoặc cùng các hạt giống ngẫu nhiên sẽ chia sẻ một phần nhiễu chung, và kiểm định ghép cặp giúp loại bỏ phần nhiễu ấy.
    1. Trong bài học, hai mô hình bất đồng trên 41 câu hỏi theo tỷ số 25 so với 16. Dưới $H_0$, số câu hỏi chỉ riêng B trả lời đúng tuân theo $\mathrm{Binomial}(41,\tfrac12)$. Hãy tính trị số $p$ hai phía chính xác và so sánh với giá trị Monte Carlo của ô mã đổi dấu trong :numref:`subsec_mdl-paired-comparisons`. Sau đó hãy giữ cố định độ chênh ròng bằng 9 và thay đổi tổng số câu bất đồng: tính $p$ cho các trường hợp 9 so với 0, 17 so với 8, 25 so với 16 và 55 so với 46. Yếu tố nào quyết định phán quyết cuối cùng: độ chênh ròng hay tổng số câu bất đồng?
    1. Hãy mô hình hóa độ chính xác theo từng hạt giống với một hiệu ứng hạt giống dùng chung cho cả hai mô hình: tại hạt giống $s$, hai độ chính xác lần lượt là $0.850+u_s+e_{A,s}$ và $0.858+u_s+e_{B,s}$, trong đó $u_s\sim\mathcal N(0,0.01^2)$ và $e_{A,s},e_{B,s}\sim\mathcal N(0,0.003^2)$ độc lập nhau. Hãy lập trình kiểm định đổi dấu trên các hiệu số theo hạt giống dưới dạng kiểm định chính xác: với $k$ hạt giống, liệt kê toàn bộ $2^k$ tổ hợp dấu thay vì lấy mẫu ngẫu nhiên. Qua $1{,}000$ thí nghiệm dùng $10$ hạt giống, hãy so sánh năng lực kiểm định của nó với kiểm định hoán vị không ghép cặp `perm_p`.
    1. Hãy lặp lại với $5$ hạt giống. Trị số $p$ hai phía nhỏ nhất mà kiểm định đổi dấu chính xác có thể trả về là bao nhiêu, và điều đó dẫn tới hệ quả gì tại $\alpha=0.05$? Một phiên bản Monte Carlo rút ngẫu nhiên $999$ tổ hợp dấu, tương tự cách `perm_p` rút các phép xáo trộn ngẫu nhiên, lại bác bỏ trong một vài phần trăm số thí nghiệm ấy. Vì sao?
   :exlabel:`ex_mdl-statistics-paired-comparisons`

<!--en:96b6c1d2-->
1. **Sai số chuẩn của trung vị.** ● Giả sử $x_1,\ldots,x_n$ là các biến i.i.d. có hàm phân phối tích lũy $F$, trung vị $m$ và mật độ $f(m)>0$ tại trung vị. Trung vị mẫu $\hat m$ không vượt quá $m+t$ đúng khi có ít nhất một nửa số quan sát không vượt quá $m+t$.
    1. Hàm phân phối tích lũy thực nghiệm $\hat F_n(m+t)$ có kỳ vọng $F(m+t)$ và phương sai $F(m+t)\bigl(1-F(m+t)\bigr)/n$. Hãy dùng định lý giới hạn trung tâm để chứng minh $P(\hat m\le m+t)\approx\Phi\bigl(2\sqrt n\,f(m)\,t\bigr)$ khi $t$ nhỏ, từ đó kết luận rằng $\textrm{se}(\hat m)\approx 1/\bigl(2f(m)\sqrt n\bigr)$. Hãy liên hệ thừa số $1/f(m)$ với độ dốc $g'$ trong :eqref:`eq_mdl-delta-method`.
    1. Hãy tính giá trị xấp xỉ này cho phân phối mũ có kỳ vọng bằng $1$ tại $n=200$, rồi đối chiếu với sai số chuẩn bootstrap in ra từ lần chạy ô mã bootstrap trung vị trong bài học. Hãy chạy lại ô mã đó vài lần: giá trị in ra dịch chuyển trong khoảng từ $0.05$ đến $0.11$. Vì sao ước lượng bootstrap cho sai số chuẩn của trung vị lại dao động mạnh như thế giữa các bộ dữ liệu, trong khi ước lượng bootstrap cho sai số chuẩn của trung bình thì không?
    1. Hãy tính tỷ số $\textrm{Var}(\hat m)/\textrm{Var}(\bar x)$ khi $n$ lớn đối với dữ liệu Gauss và dữ liệu Laplace. Bạn sẽ chọn ước lượng tham số vị trí nào cho dữ liệu có đuôi nặng?

   *Gợi ý cho ý (b):* trung vị của mỗi mẫu rút lại là một trong vài giá trị quan sát nằm gần $\hat m$, và khoảng cách giữa những giá trị đó mang tính ngẫu nhiên.
   :exlabel:`ex_mdl-statistics-median-se`

<!--en:519fcf6b-->
1. [code] **Lưới tất định đối đầu Monte Carlo.** ● :numref:`subsec_mdl-monte-carlo` đã so sánh các số mũ hội tụ: với $N$ lần tính hàm trong không gian $d$ chiều, lưới bậc hai có sai số cỡ $N^{-2/d}$ còn Monte Carlo có sai số cỡ $N^{-1/2}$. Hãy kiểm thử phép so sánh này trên hàm $f(\mathbf x)=\exp(-\|\mathbf x\|^2)$ trên miền $[0,1]^d$, có tích phân chính xác bằng $\bigl(\tfrac{\sqrt\pi}{2}\operatorname{erf}(1)\bigr)^d$ theo quy tắc tích Fubini (:numref:`sec_mdl-integral_calculus`).
    1. Hãy lập trình quy tắc trung điểm trên lưới đầy đủ gồm $m^d$ hình lập phương con và trung bình Monte Carlo :eqref:`eq_mdl-monte-carlo` trên $N=m^d$ mẫu phân phối đều. Với $d\in\{1,2,4,5,6\}$ và $N$ lên tới khoảng $10^6$, hãy vẽ sai số tương đối theo $N$ trên hệ trục log–log, trong đó đối với Monte Carlo sử dụng căn sai số bình phương trung bình qua $20$ lần lặp. Hệ số góc thu được có khớp với các số mũ lý thuyết không?
    1. Tại $d=4$ hai số mũ bằng nhau. Phương pháp nào chính xác hơn tại đó? Yếu tố nào quyết định hằng số đứng trước mỗi tốc độ hội tụ, và từng hằng số thay đổi ra sao theo $d$?
    1. Cả hai sai số đều có thể dự đoán trước. Tổng trung điểm của $f$ phân tích thành tích các tổng trung điểm một chiều. Căn sai số bình phương trung bình của Monte Carlo bằng $\mathrm{sd}\bigl(f(\mathbf U)\bigr)/\sqrt N$ theo :eqref:`eq_mdl-mc-variance` với $\mathbf U$ phân phối đều trên $[0,1]^d$, và quy tắc tích tách $\mathbb{E}\bigl[f(\mathbf U)^2\bigr]$ thành tích các tích phân một chiều. Hãy tính cả hai sai số tương đối dự đoán cho $d\in\{4,5,6\}$ tại $N\approx 10^5$ và so sánh với số liệu đo được. Tại số chiều $d$ nào thì hai phương pháp hòa nhau? Với $20$ lần lặp lại, phép so sánh tại số chiều $d$ đó đáng tin cậy tới mức nào?
   :exlabel:`ex_mdl-integral-calculus-grids-monte-carlo`

<!--en:ab324b88-->
1. [code] **Tập kiểm tra phân cụm.** ● Các tập đánh giá thường bao gồm nhiều cụm mục có liên quan với nhau, chẳng hạn nhiều câu hỏi xoay quanh cùng một đoạn văn, khiến bootstrap i.i.d. đánh giá thấp sai số chuẩn :cite:`Miller.2024`. Giả sử một tập kiểm tra gồm $G$ cụm, mỗi cụm có $m$ mục, độ chính xác kỳ vọng bằng $\theta$, các chỉ báo trả lời đúng của hai mục trong cùng một cụm có tương quan $\rho$, còn các mục thuộc hai cụm khác nhau thì độc lập.
    1. Hãy chứng minh rằng trung bình của $m$ biến ngẫu nhiên có cùng phương sai $v$ và tương quan từng đôi $\rho$ có phương sai bằng $v\bigl(1+(m-1)\rho\bigr)/m$, từ đó suy ra độ chính xác $\hat\theta$ trên toàn tập kiểm tra có phương sai
       $$\textrm{Var}(\hat\theta)=\frac{\theta(1-\theta)}{Gm}\bigl(1+(m-1)\rho\bigr).$$
    1. Hãy mô phỏng với $G=100$ và $m=20$, rút độ chính xác cụm $\theta_g\sim\mathrm{Beta}(6.3,2.7)$ cho từng cụm rồi sinh các mục độc lập có điều kiện khi biết $\theta_g$. Cách chọn tham số này cho $\theta=0.7$ và $\rho=1/(6.3+2.7+1)=0.1$. Qua $300$ tập kiểm tra, hãy so sánh độ lệch chuẩn của $\hat\theta$ với sai số chuẩn trung bình của bootstrap i.i.d. (lấy mẫu lại từng mục lẻ như trong đoạn mã bootstrap độ chính xác của bài học) và với sai số chuẩn trung bình của bootstrap theo cụm (lấy mẫu lại nguyên từng cụm), dùng $R=1{,}000$ lần lấy mẫu lại cho mỗi phương pháp. Bootstrap i.i.d. ước lượng thấp sai số chuẩn đi bao nhiêu lần? Hãy đối chiếu hệ số đó với dự đoán lý thuyết ở ý (a).
   :exlabel:`ex_mdl-statistics-clustered`

<!--en:abd24a90-->
1. [code] **Nghịch lý Stein.** ●● Quan sát $\mathbf x\sim\mathcal
   N(\boldsymbol\theta,\mathbf I_d)$ và đánh giá một ước lượng qua rủi ro $\mathbb{E}\|\hat{\boldsymbol\theta}-\boldsymbol\theta\|^2$, tức MSE khi thay bình phương vô hướng bằng bình phương chuẩn. Ước lượng $\mathbf x$ có rủi ro bằng $d$ tại mọi $\boldsymbol\theta$. :citet:`James.Stein.1961` đã chứng minh rằng khi $d\ge3$, ước lượng
   $$\hat{\boldsymbol\theta}_{\textrm{JS}}=\left(1-\frac{d-2}{\|\mathbf x\|^2}\right)\mathbf x$$
   có rủi ro nhỏ hơn tại mọi $\boldsymbol\theta$.
    1. Hãy chứng minh bổ đề Stein :cite:`Stein.1981`: nếu $z\sim\mathcal N(\theta,1)$ và $h$ khả vi thỏa mãn $\mathbb{E}|h'(z)|<\infty$, thì $\mathbb{E}[(z-\theta)h(z)]=\mathbb{E}[h'(z)]$. Hãy tích phân từng phần.
    1. Xét một ước lượng có dạng $\mathbf x+\mathbf g(\mathbf x)$ với $\mathbf g$ khả vi yếu (ở đây hiểu là khả vi tại mọi nơi khác gốc tọa độ và thỏa mãn $\mathbb{E}\|\mathbf g(\mathbf x)\|^2<\infty$), hãy chứng minh rằng rủi ro của nó bằng
       $$d+\mathbb{E}\|\mathbf g(\mathbf x)\|^2+2\sum_{i=1}^d\mathbb{E}\left[\frac{\partial g_i}{\partial x_i}(\mathbf x)\right].$$
       Hãy dùng đồng nhất thức này để chứng minh $\hat{\boldsymbol\theta}_{\textrm{JS}}$ có rủi ro bằng $d-(d-2)^2\,\mathbb{E}\bigl[1/\|\mathbf x\|^2\bigr]$. Lập luận trên cần điều kiện $d\ge3$ ở bước nào?
    1. Hãy mô phỏng rủi ro của $\mathbf x$, của $\hat{\boldsymbol\theta}_{\textrm{JS}}$ và của ước lượng lấy phần dương $\max\bigl(0,1-(d-2)/\|\mathbf x\|^2\bigr)\mathbf x$ với $d=10$ và $\|\boldsymbol\theta\|\in\{0,1,2,5,10,20\}$, rồi vẽ chúng theo $\|\boldsymbol\theta\|$.
    1. Hãy viết hệ số tối ưu $c^\star$ cho ước lượng $c\,\mathbf x$ trong không gian $d$ chiều, tương tự với $c^\star$ trong bài học. Hàm nào của dữ liệu đã thay thế đại lượng chưa biết bên trong $\hat{\boldsymbol\theta}_{\textrm{JS}}$, và vì sao phép thế này ngày càng chính xác khi $d$ tăng lên? Hãy đối chiếu với Bài tập :exref:`ex_mdl-statistics-shrinking-mean` ý (c).
   :exlabel:`ex_mdl-statistics-stein`

<!--en:6818aac5-->
1. [extended] **Nhìn trộm một kiểm định đang chạy.** ●● Một thử nghiệm A/B hoặc phép đánh giá trong quá trình huấn luyện thường được theo dõi liên tục khi dữ liệu đổ về và bị dừng ngay khi kết quả trông có vẻ đạt ý nghĩa thống kê :cite:`Johari.Koomen.Pekelis.ea.2017`. Giả sử $x_1,x_2,\ldots$ là dãy i.i.d. tuân theo $\mathcal N(\mu,1)$, xét $H_0\!:\mu=0$ và đặt $S_n=\sum_{i\le n}x_i$. Kiểm định $z$ tại thời điểm $n$ bác bỏ khi $|S_n|/\sqrt n\ge1.96$.
    1. Hãy mô phỏng $4{,}000$ chuỗi chạy có độ dài $N=10{,}000$ dưới $H_0$. Hãy ước lượng xác suất có ít nhất một lần trong $K$ lần kiểm tra cách đều nhau dẫn tới bác bỏ, ứng với $K\in\{1,2,5,10,100,1000,10000\}$. Luật logarit lặp kéo theo rằng xác suất này tiến tới một nếu việc theo dõi kéo dài vô hạn. Trong bảng kết quả của bạn nó tăng nhanh đến mức nào?
    1. Đặt phân phối tiên nghiệm $\mathcal N(0,\tau^2)$ lên $\mu$ và định nghĩa tỷ số hợp lý hỗn hợp
       $$\Lambda_n=\int\prod_{i=1}^n\frac{p(x_i\mid\mu)}{p(x_i\mid0)}\,\mathcal N(\mu;0,\tau^2)\,d\mu.$$
       Hãy chứng minh rằng $\Lambda_n=(1+n\tau^2)^{-1/2}\exp\bigl(\tau^2S_n^2/(2(1+n\tau^2))\bigr)$, và dưới $H_0$ dãy này là một martingale: $\mathbb{E}[\Lambda_{n+1}\mid x_1,\ldots,x_n]=\Lambda_n$.
    1. Bất đẳng thức Ville, được ta công nhận tại đây, phát biểu rằng một martingale không âm có $\Lambda_0=1$ luôn thỏa mãn $P(\sup_n\Lambda_n\ge1/\alpha)\le\alpha$. Hãy suy ra rằng quy tắc bác bỏ tại thời điểm $n$ đầu tiên thỏa mãn $\Lambda_n\ge1/\alpha$ có tỷ lệ sai lầm loại I tối đa là $\alpha$, bất kể dữ liệu bị kiểm tra thường xuyên tới mức nào. Hãy suy dẫn biên bác bỏ cho $|S_n|$ và so sánh tốc độ tăng theo $n$ của nó với biên cố định $1.96\sqrt n$.
    1. Hãy kiểm chứng tỷ lệ sai lầm loại I của phép kiểm định tuần tự bằng mô phỏng cho $\tau^2\in\{0.01,0.1,1\}$. Tiếp đó đặt $\mu=0.2$ và lấy kiểm định $z$ cỡ mẫu cố định có $n$ tính từ :eqref:`eq_mdl-power-sample-size` ứng với năng lực kiểm định $0.8$ làm mốc tham chiếu. Với từng giá trị trong ba giá trị của $\tau^2$, hãy báo cáo năng lực của kiểm định tuần tự tính đến thời điểm $n$ đó, thời điểm dừng trung vị và năng lực kiểm định tính đến thời điểm $N$. Việc chọn $\tau^2$ ảnh hưởng thế nào tới các con số này? Một phép kiểm định giữ hiệu lực ở mọi lần nhìn đánh đổi điều gì và thu lại được lợi ích gì?
   :exlabel:`ex_mdl-statistics-peeking`

<!--en:512137e9-->
[Thảo luận](https://d2l.discourse.group/t/419)

<!--en:b6902b17-->
[Thảo luận](https://d2l.discourse.group/t/1102)

<!--en:faa63821-->
[Thảo luận](https://d2l.discourse.group/t/1103)

<!--en:faa63821-2-->
[Thảo luận](https://d2l.discourse.group/t/1103)

<!--en:3c3e83e3-->
Ước lượng điểm, kiểm định giả thuyết, khoảng tin cậy và bootstrap<br>**phân phối lấy mẫu · tam giác độ chệch–phương sai · Monte Carlo · kiểm định hoán vị và kiểm định $z$ · năng lực thống kê · khoảng tin cậy · bootstrap**

<!--en:4e407765-->
::: {.slide title="Liệu 921/1000 có thực sự tốt hơn 912/1000?"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:03707427-->
- **Tập kiểm tra 1000 câu hỏi:** Bộ phân loại A đạt $912/1000$ ($91.2\%$) và bộ phân loại B đạt $921/1000$ ($92.1\%$), với sai số chuẩn đơn mô hình $\mathrm{se} \approx 0.90\%$.

<!--en:bf7bada8-->
- **So sánh không ghép cặp so với ghép cặp:** Nếu xem như hai tập kiểm tra độc lập, mức chênh $+0.9\%$ bị chôn vùi trong $\mathrm{se} = 1.24\%$; ghép cặp trên *cùng* bộ câu hỏi giúp triệt tiêu độ khó chung của từng câu, và đối với cặp mô hình $90\%$ so với $91\%$ bất đồng trên $4\%$ số câu thì phép ghép cặp giảm số nhãn cần thiết đi khoảng $9\times$.

<!--en:0c5840a3-->
::: {.slide title="Ước lượng và phân phối lấy mẫu của chúng"}

<!--en:a14ea64e-->
[Dao động qua các tập dữ liệu giả định]{.kicker}

<!--en:2d463b78-->
Một **ước lượng** $\hat{\theta}_n = T(x_1, \dots, x_n)$ là quy tắc bất kỳ ánh xạ mẫu ngẫu nhiên cỡ $n$ sang giá trị ước lượng tham số. Phân phối của nó qua các lần rút lặp lại toàn bộ tập dữ liệu là **phân phối lấy mẫu**:

<!--en:8ae3f390-->
- **Độ chính xác kiểm tra dưới dạng tỷ lệ mẫu:** Đặt $x_i \in \{0, 1\}$ chỉ báo câu hỏi $i$ được trả lời đúng ($x_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bernoulli}(\theta)$). Độ chính xác mẫu $\hat{\theta}_n = \frac{1}{n}\sum_{i=1}^n x_i$ có các mômen chính xác:
  $$\mathbb{E}[\hat{\theta}_n] = \theta, \qquad \mathrm{Var}(\hat{\theta}_n) = \frac{\theta(1 - \theta)}{n}, \qquad \mathrm{se}(\hat{\theta}_n) = \sqrt{\frac{\theta(1 - \theta)}{n}}$$

<!--en:97971079-->
- Mô phỏng $10{,}000$ tập kiểm tra độc lập cỡ $n = 1{,}000$ tại độ chính xác thực $\theta = 0.912$:

<!--en:ade687ea-->
**Mô hình tư duy nền tảng của thống kê tần suất:** Thực tế ta chỉ quan sát duy nhất *một* tập kiểm tra, nhưng ta đánh giá độ tin cậy của quy tắc bằng cách phân tích mức độ phân tán của nó qua $10{,}000$ tập kiểm tra giả định mà ta không rút.

<!--en:53c9e663-->
::: {.slide title="Độ chệch và sai số chuẩn: lệch tâm so với phân tán"}

<!--en:2e47a789-->
[Hai dạng sai số ước lượng tách biệt]{.kicker}

<!--en:85e72173-->
- **Độ chệch (độ lệch hệ thống từ tâm tới $\theta$):**
  $$\mathrm{Bias}(\hat{\theta}_n) = \mathbb{E}[\hat{\theta}_n] - \theta \quad (\text{unbiased if } \mathrm{Bias} = 0\ \forall\theta)$$

<!--en:62407025-->
- **Phương sai và sai số chuẩn (bề rộng quanh $\mathbb{E}[\hat{\theta}_n]$):**
  $$\mathrm{Var}(\hat{\theta}_n) = \mathbb{E}\Bigl[\bigl(\hat{\theta}_n - \mathbb{E}[\hat{\theta}_n]\bigr)^2\Bigr], \quad \mathrm{se}(\hat{\theta}_n) = \sqrt{\mathrm{Var}(\hat{\theta}_n)}$$

<!--en:871aa989-->
- **Mốc chuẩn ($n = 30$ mẫu rút từ $\mathcal{N}(1, 16)$):**
  - Trung bình mẫu $\bar{x}$: $\mathrm{Bias} = 0$, $\mathrm{se} = 4/\sqrt{30} \approx 0.73$.
  - Trung bình co rút $0.65\,\bar{x}$: $\mathrm{Bias} = -0.35$, $\mathrm{se} = 0.65(0.73) \approx 0.47$.

<!--en:a8cde197-->
::: {.slide title="Vì sao chia cho n lại đánh giá thấp phương sai"}

<!--en:18a0dfca-->
[Hiệu chỉnh n − 1 của Bessel và bậc tự do]{.kicker}

<!--en:991fcaac-->
- **Vì sao $\bar{x}$ làm co phần dư:** Trung bình mẫu $\bar{x}$ cực tiểu hóa $\sum_i (x_i - c)^2$ trên chính mẫu đang xét, làm $\sum_i (x_i - \bar{x})^2$ nhỏ hơn $\sum_i (x_i - \mu)^2$ đúng một lượng $n(\bar{x} - \mu)^2$.

<!--en:60bef330-->
- **Hiệu chỉnh Bessel (`ddof=1`):** Chia cho $n - 1$ bậc tự do giúp $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ trở thành không chệch ($\mathbb{E}[s^2] = \sigma^2$).

<!--en:3c20f7f4-->
::: {.slide title="Phân rã độ chệch–phương sai dưới góc nhìn Pythagoras"}

<!--en:216f68fa-->
[Phân rã sai số trực giao]{.kicker}

<!--en:886b3925-->
- **Sai số bình phương trung bình (MSE)** đo tổng bình phương khoảng cách tới giá trị thực $\theta$:
  $$\mathrm{MSE}(\hat{\theta}_n) = \mathbb{E}\bigl[(\hat{\theta}_n - \theta)^2\bigr] = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$$

<!--en:41825d2d-->
- **Chứng minh và hình học:** Đặt $m = \mathbb{E}[\hat{\theta}_n]$ rồi tách $\hat{\theta}_n - \theta = (\hat{\theta}_n - m) + (m - \theta)$. Dưới tích trong $\langle U, V \rangle = \mathbb{E}[UV]$, dao động trung bình bằng không $\hat{\theta}_n - m$ trực giao với độ chệch hằng số $m - \theta$:
  $$\mathbb{E}\bigl[(\hat{\theta}_n - m)(m - \theta)\bigr] = (m - \theta)\,\underbrace{\mathbb{E}[\hat{\theta}_n - m]}_{0} = 0$$

<!--en:3ee89434-->
- **Cạnh huyền tam giác vuông:** $\sqrt{\mathrm{MSE}} = \sqrt{\mathrm{Bias}^2 + \mathrm{se}^2}$ ($0.65\bar{x}$ có cạnh huyền $0.59 < 0.73$).

<!--en:bc59e313-->
::: {.slide title="Xếp hạng thực nghiệm: co rút có chệch đánh bại không chệch"}

<!--en:ae909843-->
[Không chệch không đồng nghĩa với chính xác]{.kicker}

<!--en:d8a3761e-->
So sánh trung bình mẫu $\bar{x}$, trung bình co rút $0.65\,\bar{x}$ và trung vị mẫu trên $10{,}000$ tập dữ liệu cỡ $n = 30$ rút từ $\mathcal{N}(1, 16)$:

<!--en:49ec8272-->
**Hiệu suất tương đối của trung vị so với trung bình:** Trên dữ liệu Gauss, trung vị mẫu không chệch nhờ tính đối xứng, nhưng phương sai tiệm cận của nó bằng $\frac{\pi}{2}\frac{\sigma^2}{n} \approx 1.57\frac{\sigma^2}{n}$ ($0.80$ so với $0.53$ tại $n=30$), tương ứng hiệu suất chỉ đạt $2/\pi \approx 64\%$.

<!--en:9faca0a6-->
::: {.slide title="Hệ số co rút tối ưu và đánh đổi độ chệch–phương sai"}

<!--en:73bce54c-->
[Điều chuẩn thu nhỏ]{.kicker}

<!--en:267298d2-->
- Với ước lượng co rút $c\,\bar{x}$ ($0 < c < 1$), MSE là tổng của hai parabol theo $c$:
  $$\mathrm{MSE}(c) = (1 - c)^2\theta^2 + c^2\frac{\sigma^2}{n}$$

<!--en:8504d7fd-->
- Giải $\frac{d}{dc}\mathrm{MSE}(c) = 0$ cho hệ số co rút tối ưu:
  $$c^\star = \frac{\theta^2}{\theta^2 + \sigma^2/n} < 1, \quad \mathrm{MSE}(c^\star) = \frac{\theta^2\,\sigma^2/n}{\theta^2 + \sigma^2/n} < \frac{\sigma^2}{n}$$

<!--en:0c23623d-->
- **Nút thắt:** $c^\star$ phụ thuộc vào $\theta$ chưa biết (tại $\theta=1$, $c^\star \approx 0.65$ cho $\mathrm{MSE} = 0.35$; nếu $\theta=10$, giữ $c=0.65$ sẽ cho $\mathrm{MSE} = 12.5 \gg 0.53$). Trong không gian $d \ge 3$ chiều, **phép co rút James–Stein** điều khiển từ dữ liệu $\left(1 - \frac{d-2}{\|\mathbf{x}\|^2}\right)\mathbf{x}$ thắng $\mathbf{x}$ tại *mọi* $\boldsymbol{\theta}$.

<!--en:c315a078-->
::: {.slide title="Tính vững và luật yếu số lớn"}

<!--en:67c2f1b9-->
[Hội tụ tiệm cận khi n → ∞]{.kicker}

<!--en:b4cfcd7b-->
Ước lượng $\hat{\theta}_n$ được gọi là **vững** ($\hat{\theta}_n \xrightarrow{P} \theta$) nếu $P(|\hat{\theta}_n - \theta| > \varepsilon) \to 0$ khi $n \to \infty$ với mọi dung sai $\varepsilon > 0$. Áp dụng bất đẳng thức Markov cho $(\hat{\theta}_n - \theta)^2 > \varepsilon^2$ gắn kết trực tiếp tính vững với MSE:

<!--en:0f2f0896-->
- **Điều kiện đủ của tính vững:** Nếu $\mathrm{Bias}(\hat{\theta}_n) \to 0$ và $\mathrm{Var}(\hat{\theta}_n) \to 0$ khi $n \to \infty$, thì $\hat{\theta}_n \xrightarrow{P} \theta$.
  - *Vững dù bị chệch ở $n$ hữu hạn:* Phương sai thay thế trực tiếp $s_0^2 = \frac{n-1}{n}s^2$ có độ chệch $-\sigma^2/n \to 0$ và phương sai $O(1/n) \to 0$.
  - *Không vững dù không chệch:* Quan sát đầu tiên $\hat{\theta}_n = x_1$ có $\mathrm{Bias} = 0$ nhưng $\mathrm{Var} = \sigma^2 \not\to 0$.

<!--en:1b51fa4d-->
- **Mệnh đề (luật yếu số lớn):** Với $x_1, \dots, x_n$ độc lập cùng phân phối có kỳ vọng $\mu$ và phương sai $\sigma^2 < \infty$, $\bar{x}_n$ có $\mathrm{Bias} = 0$ và $\mathrm{Var}(\bar{x}_n) = \sigma^2/n$, suy ra
  $$P\bigl(|\bar{x}_n - \mu| > \varepsilon\bigr) \le \frac{\sigma^2}{n\,\varepsilon^2} \xrightarrow{n \to \infty} 0 \implies \bar{x}_n \xrightarrow{P} \mu$$

<!--en:172de98a-->
::: {.slide title="Ước lượng Monte Carlo so với lưới tính số tất định"}

<!--en:af920fdf-->
[Vượt qua lời nguyền số chiều]{.kicker}

<!--en:66ac4047-->
- **Lời nguyền số chiều trên lưới:** Lưới trung điểm bậc hai gồm $N = \epsilon^{-d}$ điểm có sai số $O(\epsilon^2) = O(N^{-2/d})$, sụp đổ trong không gian nhiều chiều.

<!--en:098e702a-->
- **Monte Carlo độc lập số chiều:** Trung bình $N$ mẫu độc lập cùng phân phối hội tụ theo tốc độ $\sigma N^{-1/2}$ ở *mọi* số chiều $d$, ngang bằng lưới trung điểm tại $d = 4$ và thắng tuyệt đối với mọi $d > 4$.

<!--en:1372cfdd-->
::: {.slide title="Hội tụ Monte Carlo: một lần chạy so với sai số RMS"}

<!--en:45fe54f7-->
[Kiểm chứng thực nghiệm quy luật σ / √n]{.kicker}

<!--en:4fdeeb8a-->
- Ước lượng $\int_0^1 e^{-x^2}\,dx = \mathbb{E}[e^{-U^2}] = \frac{\sqrt{\pi}}{2}\mathrm{erf}(1) \approx 0.746824$ với $U \sim \mathrm{Unif}(0, 1)$ ($\sigma = \mathrm{sd}(e^{-U^2}) \approx 0.201$):
  - $n = 10^2$: $\sigma/\sqrt{n} \approx 2.0 \times 10^{-2}$
  - $n = 10^4$: $\sigma/\sqrt{n} \approx 2.0 \times 10^{-3}$

<!--en:b61b3946-->
- **Một lần chạy so với RMS của 200 lần chạy:** Một đường trung bình trượt đơn lẻ uốn lượn và sụt nhọn mỗi khi sai số cắt ngang qua mức 0, trong khi căn sai số bình phương trung bình trên $200$ lần chạy độc lập bám chặt vào đường lý thuyết $\sigma/\sqrt{n}$ có hệ số góc $-1/2$ xuyên suốt bốn bậc độ lớn.

<!--en:9955a31a-->
::: {.slide title="Kiểm định giả thuyết: phân phối gốc và trị số p"}

<!--en:333a1bde-->
[So sánh các mô hình qua nhiều hạt giống ngẫu nhiên]{.kicker}

<!--en:94acf86c-->
Giả sử ta huấn luyện Mô hình A và Mô hình B qua $k = 20$ hạt giống ngẫu nhiên mỗi mô hình (độ lệch chuẩn theo hạt giống $\sigma = 1.0\%$, mức cải thiện thực $\mu_B - \mu_A = +0.8\%$). Từ $40$ con số thu được, liệu ta có kết luận được Mô hình B tốt hơn không?

<!--en:d44556dc-->
- **Giả thuyết gốc ($H_0$):** Cả hai tập độ chính xác cùng đến từ một phân phối ($\mu_A = \mu_B$).

<!--en:e35bf283-->
- **Giả thuyết đối ($H_A$):** Hai phân phối khác nhau ($\mu_A \ne \mu_B$).

<!--en:fc1bc442-->
- **Kiểm định hoán vị (Fisher, 1935):** Dưới $H_0$, nhãn nhóm `"A"` và `"B"` là vô nghĩa. Gộp toàn bộ $40$ điểm số, xáo trộn chúng thành hai nhóm cỡ $20$ qua $R$ phép hoán vị rồi tính **trị số $p$** hai phía:
  $$p = \frac{1 + \#\bigl\{r : |\text{gap}_r| \ge |\text{gap}_{\text{obs}}|\bigr\}}{R + 1}$$

<!--en:99939037-->
::: {.slide title="Kiểm định hoán vị vector hóa trong mã nguồn"}

<!--en:cc438e6c-->
[So sánh mô hình phi phân phối]{.kicker}

<!--en:076ccef5-->
Vector hóa $R$ phép gán lại nhãn ngẫu nhiên trên tập độ chính xác gộp chung và kiểm định với $k = 20$ hạt giống mỗi mô hình:

<!--en:e0cb3965-->
**Vì sao số $+1$ ở tử số và mẫu số lại quan trọng:** Xem cách gán nhãn quan sát thực tế là một trong $R + 1$ cách sắp xếp khả hoán dưới $H_0$ đảm bảo thứ hạng của độ chênh quan sát được phân phối đều trên $\{1, \dots, R+1\}$, qua đó bảo chứng $P_{H_0}(p \le \alpha) \le \alpha$.

<!--en:b55a8d4c-->
::: {.slide title="Kiểm định z có tham số và miền bác bỏ"}

<!--en:8abd4abf-->
[Kiểm định giả thuyết dạng đóng]{.kicker}

<!--en:94085212-->
- Với $x_1, \dots, x_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$ khi đã biết $\sigma$, phép kiểm định $H_0 : \mu = 0$ sử dụng thống kê chuẩn hóa:
  $$T = \frac{\bar{x}}{\sigma / \sqrt{n}} = \frac{\sqrt{n}\,\bar{x}}{\sigma} \;\underset{H_0}{\sim}\; \mathcal{N}(0, 1)$$

<!--en:fa9d8187-->
- **Trị số $p$ hai phía và ngưỡng tới hạn:**
  $$p = 2\bigl(1 - \Phi(|T|)\bigr) \le \alpha \iff |T| \ge z_{1 - \alpha/2}$$
  Tại $\alpha = 0.05$, ta có $z_{0.975} \approx 1.96$: bác bỏ $H_0$ bất cứ khi nào $\bar{x}$ rơi cách điểm $0$ quá $1.96$ lần sai số chuẩn.

<!--en:4d3824c5-->
- **So sánh hạt giống hai mẫu:** $T = \frac{\bar{x}_B - \bar{x}_A}{\sigma\sqrt{2/k}}$ có $\mathrm{se} = 0.01\sqrt{2/20} \approx 0.00316$ ($+0.008$ ứng với $2.53\,\mathrm{se}$).

<!--en:11339572-->
::: {.slide title="Sai lầm loại I, sai lầm loại II và năng lực thống kê"}

<!--en:9f2cee16-->
[Ma trận quyết định 2×2 của một thí nghiệm]{.kicker}

<!--en:31fea5d0-->
- **Sai lầm loại I (dương tính giả, tỷ lệ $\alpha$):** Bác bỏ $H_0$ khi $H_0$ thực chất đúng (tuyên bố một cải thiện ảo).

<!--en:4d11b122-->
- **Sai lầm loại II (âm tính giả, tỷ lệ $\beta$):** Không bác bỏ $H_0$ khi $H_A$ đúng (bỏ lỡ một mức cải thiện có thật).

<!--en:f45785af-->
- **Năng lực thống kê ($1 - \beta$):** Xác suất phát hiện được một tác động thực có cỡ $\delta$:
  $$1 - \beta = P(\text{reject } H_0 \mid H_A \text{ true})$$

<!--en:8b685596-->
- **Hai ngộ nhận kinh điển về trị số $p$ cần tránh:**
  1. $p$ là $P(\text{data this extreme} \mid H_0)$, **không phải** $P(H_0 \mid \text{data})$.
  2. $p > 0.05$ **không** chứng minh $H_0$ đúng: một phép kiểm định thiếu năng lực ($k = 5$ hạt giống) thường xuyên bỏ lỡ các cải thiện có thật.

<!--en:72953427-->
::: {.slide title="Vì sao trị số p có phân phối đều dưới giả thuyết gốc"}

<!--en:6c412572-->
[Hiệu chuẩn chính xác tỷ lệ dương tính giả]{.kicker}

<!--en:077187ae-->
**Mệnh đề:** Nếu $T$ có hàm CDF liên tục $F$ dưới $H_0$, thì cả trị số $p$ một phía $p = 1 - F(T)$ lẫn trị số $p$ hai phía $p = 2\min\{F(T), 1 - F(T)\}$ đều tuân theo $\mathrm{Unif}(0, 1)$ dưới $H_0$, nên $P_{H_0}(p \le \alpha) = \alpha$.

<!--en:aa54b46a-->
- **Chứng minh:** Theo chiều đảo của phép lấy mẫu biến đổi ngược, $U = F(T)$ thỏa mãn $P(U \le u) = P(T \le F^{-1}(u)) = F(F^{-1}(u)) = u$, nên $U \sim \mathrm{Unif}(0, 1)$. Suy ra $P(2\min\{U, 1-U\} \le \alpha) = P(U \le \alpha/2) + P(U \ge 1 - \alpha/2) = \alpha/2 + \alpha/2 = \alpha$. $\blacksquare$

<!--en:7d49a341-->
::: {.slide title="Phân tích năng lực kiểm định và lập kế hoạch cỡ mẫu"}

<!--en:36bf7723-->
[Vì sao 5 hạt giống bỏ lỡ cải thiện thực và quy luật tỷ lệ 1/δ²]{.kicker}

<!--en:c32c6ba3-->
- Dưới $H_A$ với mức tác động chuẩn hóa $\delta = |\mu|/\sigma$, thống kê $T \sim \mathcal{N}(\delta\sqrt{n}, 1)$ bác bỏ khi $T \ge z_{1-\alpha/2}$, cho năng lực kiểm định:
  $$1 - \beta \approx \Phi\bigl(\delta\sqrt{n} - z_{1-\alpha/2}\bigr)$$

<!--en:78eda780-->
- **Cỡ mẫu cho năng lực kiểm định mục tiêu $1 - \beta$ ($\alpha = 0.05$, năng lực $0.80$ $\implies$ $z_{0.975} + z_{0.80} = 1.96 + 0.842 = 2.802$):**
  $$n = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2}{\delta^2} \approx \frac{7.85}{\delta^2}$$
  (Nhân đôi thành $k \approx \frac{15.7}{\delta^2}$ cho mỗi nhóm trong kiểm định hai mẫu).

<!--en:69baef28-->
- Tại $\delta = 0.8$, mức năng lực $80\%$ đòi hỏi $k = 25$ hạt giống mỗi mô hình ($k = 20$ đạt năng lực $72\%$; $k = 5$ chỉ đạt $24\%$).

<!--en:89656cdb-->
::: {.slide title="So sánh ghép cặp: loại bỏ nhiễu dùng chung"}

<!--en:a3709aea-->
[Vì sao các mô hình cạnh tranh phải dùng chung tập kiểm tra]{.kicker}

<!--en:2a41f6e1-->
Đánh giá Bộ phân loại A ($912/1000$) và Bộ phân loại B ($921/1000$) trên *cùng* $1{,}000$ câu hỏi cho phép phân tích hiệu số từng câu $d_i = x_{B,i} - x_{A,i} \in \{-1, 0, +1\}$. Khi $959$ câu đồng thuận có $d_i = 0$ và chỉ có $41$ câu bất đồng ($25$ nghiêng về B, $16$ nghiêng về A), **kiểm định hoán vị đổi dấu** chỉ lật dấu trên $41$ câu bất đồng ấy:

<!--en:40544343-->
- **Tiết kiệm cỡ mẫu khổng lồ (ít nhãn hơn $9\times$):** Vì $\mathrm{Var}(X_B - X_A) = \mathrm{Var}(X_B) + \mathrm{Var}(X_A) - 2\,\mathrm{Cov}(X_B, X_A)$, tương quan dương trên bộ câu hỏi dùng chung cắt giảm mạnh độ nhiễu. Phát hiện mức chênh độ chính xác $91\%$ so với $90\%$ khi hai mô hình bất đồng trên $4\%$ số câu ($\mathrm{Var}(d_i) \approx 0.0399$) chỉ cần **$n \approx 3{,}100$ câu hỏi ghép cặp** so với **$13{,}500$ câu hỏi không ghép cặp cho mỗi mô hình** (tổng cộng $27{,}000$ câu).

<!--en:1b840b79-->
::: {.slide title="Kiểm định bội, trục lợi trị số p và hiệu chỉnh Bonferroni"}

<!--en:a78a65f4-->
[Kiểm soát phát hiện giả trong các đợt quét siêu tham số]{.kicker}

<!--en:1897ab91-->
- **Thổi phồng dương tính giả:** Kiểm định $m = 20$ mô hình thỏa giả thuyết gốc ở mức $\alpha = 0.05$ tạo ra ít nhất một phát hiện giả với xác suất $1 - 0.95^{20} \approx \mathbf{64.2\%}$.

<!--en:ad5d1cd0-->
- **Hiệu chỉnh Bonferroni ($\alpha/m$):** Chỉ bác bỏ khi $p_j \le \alpha/m$ đảm bảo $\mathrm{FWER} \le m(\alpha/m) = \alpha$ nhờ cận hợp, ngay cả khi các kiểm định tương quan với nhau.

<!--en:d9df1a6f-->
- **Benjamini–Hochberg (FDR $\le \alpha$):** Sắp xếp $p_{(1)} \le \dots \le p_{(m)}$ và tìm $k$ lớn nhất thỏa mãn $p_{(k)} \le \frac{k}{m}\alpha$ giúp bảo toàn năng lực kiểm định trong những đợt quét lớn ($m \gg 100$).

<!--en:33745637-->
::: {.slide title="Khoảng tin cậy: tỷ lệ trúng của quy trình so với chân lý"}

<!--en:77603ac8-->
[Đảm bảo độ bao phủ theo trường phái tần suất]{.kicker}

<!--en:3e646292-->
- Một **khoảng tin cậy mức $1 - \alpha$** là khoảng ngẫu nhiên $C_n = [L(x_{1:n}), U(x_{1:n})]$ có quy trình kiến tạo bẫy được tham số cố định $\theta$ với xác suất ít nhất $1 - \alpha$:
  $$P_\theta(C_n \ni \theta) \ge 1 - \alpha \quad \text{for every } \theta$$

<!--en:19560925-->
- **Tính ngẫu nhiên nằm ở đâu:** Tham số $\theta$ cố định; chính khoảng $C_n$ mới dịch chuyển từ mẫu này sang mẫu khác. Trong $100$ thí nghiệm độc lập, có $\sim 95$ khoảng bao phủ $\theta$ và $\sim 5$ khoảng trượt ra ngoài.

<!--en:4fd4e704-->
- **Khoảng tin cậy so với khoảng khả tín (đồng xu $9/13$):**
  - *Khoảng tin cậy Wald tần suất $95\%$ là $(0.44, 0.94)$:* Quy trình nhắm tới độ bao phủ $95\%$ đối với $\theta$ cố định qua các thí nghiệm lặp lại, nhưng chỉ đúng theo nghĩa tiệm cận: với $13$ lần tung nó chỉ bao phủ khoảng $91\%$ số lần tại $\theta = 1/2$.
  - *Khoảng khả tín Bayes $95\%$ là $(0.42, 0.87)$:* Dưới tiên nghiệm $\mathrm{Beta}(1,1)$, ta có $P(\theta \in (0.42, 0.87) \mid x=9) = 0.95$.

<!--en:77b75a6a-->
::: {.slide title="Khoảng tin cậy Gauss, Student-t và Wald"}

<!--en:8cf243c6-->
[Nghịch đảo phân phối lấy mẫu]{.kicker}

<!--en:d4036fae-->
Đảo chiều mệnh đề xác suất $|\bar{x} - \mu| \le h \iff \mu \in [\bar{x} - h, \bar{x} + h]$ cho ta khoảng tin cậy:

<!--en:23a83e45-->
- **Khi biết $\sigma$ so với khi ước lượng $s$:** Nếu biết $\sigma$, ta có $h = z_{1-\alpha/2}\frac{\sigma}{\sqrt{n}}$ ($1.96\frac{\sigma}{\sqrt{n}}$ ở mức $95\%$). Thay $\sigma$ bằng độ lệch chuẩn mẫu $s$ đưa thêm nhiễu vào mẫu số, khiến $(\bar{x} - \mu)/(s/\sqrt{n}) \sim t_{n-1}$ đòi hỏi **phân vị Student-$t$** có đuôi nặng hơn là $t_{n-1, 0.975}$ ($12.71$ tại $n=2$; $2.776$ tại $n=5$; $1.984$ tại $n=100 \to 1.96$).

<!--en:851910d2-->
- **Khoảng Wald cho độ chính xác ($\hat{\theta} \pm 1.96\sqrt{\hat{\theta}(1-\hat{\theta})/n}$)** và độ bao phủ thực nghiệm qua $1{,}000$ phép thử tại $n = 100$:

<!--en:86b8f981-->
::: {.slide title="Đối ngẫu kiểm định–khoảng tin cậy và phương pháp delta"}

<!--en:a42d5c2f-->
[Nghịch đảo kiểm định và lan truyền thanh sai số qua hàm số]{.kicker}

<!--en:ae8faeec-->
**1. Tính đối ngẫu giữa kiểm định và tập tin cậy**

<!--en:61bf988c-->
- Kiểm định hai phía mức $\alpha$ cho $H_0 : \mu = \mu_0$ không bác bỏ $H_0$ khi và chỉ khi $|\bar{x} - \mu_0| \le 1.96\frac{\sigma}{\sqrt{n}} \iff \mu_0 \in [\bar{x} - h, \bar{x} + h]$.

<!--en:be52aa5a-->
- **Định lý nghịch đảo phổ quát:** Với *bất kỳ* kiểm định mức $\alpha$ nào cho $H_0 : \theta = \theta_0$, tập hợp mọi giá trị tham số không bị bác bỏ
  $$C_n = \bigl\{\theta_0 : \text{test of } H_0:\theta=\theta_0 \text{ does not reject}\bigr\}$$
  tự động tạo thành một tập tin cậy mức $1 - \alpha$ chính xác.

<!--en:8390ec66-->
- **Khắc phục tràn biên ($29/30$ câu đúng):** Khoảng Wald $(0.90, 1.03)$ tràn quá mốc $1.0$, trong khi nghịch đảo kiểm định nhị thức chính xác giữ gọn $(0.83, 0.999) \subset [0, 1]$.

<!--en:a5cd39ba-->
**2. Phương pháp delta cho hàm trơn $g(\hat{\theta})$**

<!--en:5a846553-->
- Độ bất định ở $\hat{\theta}$ lan truyền sang $g(\hat{\theta})$ (chẳng hạn log-odds) như thế nào? Tuyến tính hóa $g(\hat{\theta}) \approx g(\theta) + g'(\theta)(\hat{\theta} - \theta)$ sẽ co giãn sai số chuẩn theo độ dốc cục bộ:
  $$\mathrm{se}\bigl(g(\hat{\theta})\bigr) \approx \bigl|g'(\hat{\theta})\bigr|\,\mathrm{se}(\hat{\theta})$$
  (hoặc $\mathrm{Var}(g(\hat{\boldsymbol{\theta}})) \approx \nabla g^\top \boldsymbol{\Sigma}\nabla g$ đối với vector).

<!--en:893def4d-->
- **Log-odds của $\hat{\theta} = 0.90$ ($n = 1{,}000$, $\mathrm{se} = 0.0095$):**
  Vì $g(\theta) = \log\frac{\theta}{1-\theta}$ có đạo hàm $g'(0.9) = \frac{1}{0.9 \times 0.1} \approx 11.11$, ta được $\mathrm{se}(\text{log-odds}) \approx 11.11 \times 0.0095 \approx \mathbf{0.105}$.

<!--en:d87e18b0-->
::: {.slide title="Bootstrap phi tham số: lấy mẫu lại thay thế trực tiếp"}

<!--en:5f86a0c6-->
[Thanh sai số nơi không tồn tại công thức dạng đóng]{.kicker}

<!--en:86640d5a-->
- **Nguyên lý thay thế trực tiếp của Efron (1979):** Thay phân phối thực chưa biết $F$ bằng phân phối thực nghiệm $\hat{F}_n$ (đặt khối lượng xác suất $1/n$ lên từng điểm quan sát $x_i$).

<!--en:df620a7e-->
- **Thuật toán ba bước:**
  1. Rút $n$ điểm từ $\{x_1, \dots, x_n\}$ **có hoàn lại**.
  2. Tính lại thống kê $\hat{\theta}^*_r$ trên mẫu rút lại thứ $r$.
  3. Lặp lại $R$ lần; dùng $\mathrm{sd}(\hat{\theta}^*_{1:R})$ làm $\mathrm{se}(\hat{\theta})$ và hai phân vị $2.5\%$ cùng $97.5\%$ làm khoảng tin cậy phân vị mức $95\%$.

<!--en:d584aebf-->
- Hoạt động tự động cho các thước đo phức tạp (trung vị, AUC, F1, BLEU) khi các quan sát là i.i.d. và phiếm hàm đủ trơn.

<!--en:80abbed3-->
::: {.slide title="Kiểm chứng bootstrap và hai trường hợp thất bại kinh điển"}

<!--en:917df73b-->
[Khi nào phép lấy mẫu lại thành công và khi nào gãy đổ]{.kicker}

<!--en:fe6fe719-->
- **Thành công trên các thống kê trơn:** Khôi phục đúng sai số chuẩn $0.0090$ của độ chính xác và ước lượng sát sai số chuẩn trung vị phân phối $\mathrm{Exp}(1)$ ($\approx 0.071$) mà không cần biết mật độ $f(m)$:

<!--en:34938505-->
- **Thất bại 1 – Cực trị không trơn ($\hat{\theta} = \max_i x_i$ trên $U(0, \theta)$):** Mọi mẫu rút lại đều có $\hat{\theta}^* \le \hat{\theta} < \theta$ (độ bao phủ CI bằng $0\%$) và dồn khối lượng xác suất ngay tại cực đại mẫu:
  $$P(\hat{\theta}^* = \hat{\theta}) = 1 - \left(1 - \frac{1}{n}\right)^n \xrightarrow{n \to \infty} 1 - \frac{1}{e} \approx 0.632$$

<!--en:e923e480-->
- **Thất bại 2 – Bộ kiểm chuẩn phân cụm ($G$ đoạn văn $\times$ số câu hỏi $m$, tương quan nội đoạn $\rho$):**
  $$\mathrm{Var}(\hat{\theta}) = \frac{\theta(1 - \theta)}{Gm}\bigl(1 + (m - 1)\rho\bigr)$$
  Tại $m = 20, \rho = 0.1$, lấy mẫu lại từng câu hỏi lẻ ước lượng thấp $\mathrm{se}$ đi $\sqrt{2.9} \approx \mathbf{1.7\times}$. **Khắc phục:** Bootstrap theo cụm trên nguyên từng đoạn văn.

<!--en:48d8fa51-->
::: {.slide title="Kiểm tra khái niệm: hiệu chỉnh Bessel, năng lực kiểm định và bootstrap"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:36bf4d3d-->
Hãy kiểm tra mức độ hiểu bài của bạn qua ba bài toán thiết kế thống kê thực tế:

<!--en:bc9846f7-->
1. **Cỡ mẫu cho mức tác động mục tiêu:** Sử dụng $n \approx 7.85/\delta^2$ ($\alpha = 0.05$, năng lực kiểm định $80\%$), cần bao nhiêu quan sát độc lập để phát hiện tác động chuẩn hóa $\delta = 0.5$? Cần bao nhiêu nếu $\delta$ co nhỏ năm lần xuống $\delta = 0.1$?

<!--en:35d602e6-->
2. **Thanh sai số trên bộ kiểm chuẩn phân cụm:** Một bộ kiểm chuẩn thị giác gồm $G = 200$ video với $m = 16$ khung hình mỗi video. Dự đoán trên các khung hình thuộc cùng một video có tương quan $\rho = 0.2$. Phép bootstrap ngây thơ ở mức khung hình đánh giá thấp sai số chuẩn thực đi bao nhiêu lần?

<!--en:502d61aa-->
3. **Vì sao giá trị cực đại mẫu lặp lại trong $63.2\%$ số mẫu rút lại:** Trong một mẫu gồm $n$ điểm phân biệt, xác suất để một quan sát cụ thể $x_i$ *không bao giờ* được chọn trong một mẫu rút lại bootstrap cỡ $n$ khi $n \to \infty$ bằng bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:c0df709d-->
1. Tại $\delta = 0.5$, cần $n \approx 7.85 / 0.25 \approx \mathbf{32}$ quan sát. Khi $\delta$ giảm đi $5\times$ xuống $0.1$, lượng dữ liệu cần tăng gấp $5^2 = 25\times$: $n \approx 7.85 / 0.01 = \mathbf{785}$ quan sát.

<!--en:8771e334-->
2. Hệ số phóng đại phương sai là $1 + (m - 1)\rho = 1 + 15(0.2) = 4.0$, nên bootstrap ngây thơ ở mức khung hình ước lượng thấp sai số chuẩn thực đi **$\sqrt{4.0} = 2.0\times$**.

<!--en:7aa09c20-->
3. Mỗi lượt trong $n$ lượt rút bỏ qua $x_i$ với xác suất $1 - 1/n$, nên cả $n$ lượt đều bỏ qua $x_i$ với xác suất **$(1 - 1/n)^n \to e^{-1} \approx 36.8\%$** (nghĩa là mỗi mẫu rút lại chứa trung bình $\approx 63.2\%$ số điểm gốc phân biệt).

<!--en:b2b06a82-->
::: {.slide title="Tóm tắt: ước lượng và kiểm định thống kê"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:f1bb0327-->
| Công cụ thống kê | Công thức / quy tắc toán học | Giá trị chuẩn trong §{sec_mdl-statistics} | Vai trò trong kỹ thuật học sâu |

<!--en:76fe15f8-->
| **Tỷ lệ mẫu $\hat{\theta}_n$** | $\mathbb{E}[\hat{\theta}_n] = \theta$, $\mathrm{se}(\hat{\theta}_n) = \sqrt{\theta(1-\theta)/n}$ | $912/1000 \implies 91.2\% \pm 0.90\%$ ($\mathrm{se}$) | Gắn thanh sai số cho độ chính xác kiểm tra |

<!--en:2abfd26e-->
| **Phương sai không chệch $s^2$** | $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ (`ddof=1`) | Chia cho $n$ bị chệch $-\sigma^2/n$ | Ước lượng phương sai giữa các hạt giống khi $k$ nhỏ |

<!--en:249b9232-->
| **Tam giác độ chệch–phương sai** | $\mathrm{MSE}(\hat{\theta}_n) = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$ | Trung bình co rút $0.65\bar{x}$ ($0.35$) thắng $\bar{x}$ ($0.53$) | Điều chuẩn, co rút ước lượng và độ phức tạp mô hình |

<!--en:ade237bc-->
| **Tích phân Monte Carlo** | $\mathrm{RMSE}(\frac{1}{N}\sum_{i=1}^N g(\mathbf{x}_i)) = \sigma / \sqrt{N}$ | Vượt lưới bậc $2$ ($N^{-2/d}$) khi $d > 4$ | Ước lượng mất mát số chiều $d$ lớn, ELBO và gradient |

<!--en:1d8dcdce-->
| **Kiểm định hoán vị và ghép cặp** | $p = \frac{1 + \#\{\|\text{gap}_r\| \ge \|\text{gap}_{\text{obs}}\|\}}{R+1}$; $P_{H_0}(p \le \alpha) \le \alpha$ | Ghép cặp giảm ngân sách $90\%\text{ vs. }91\%$ đi $9\times$ | So sánh mô hình trên tập kiểm tra/hạt giống chung |

<!--en:f5df41be-->
| **Năng lực kiểm định và cỡ mẫu** | $1 - \beta \approx \Phi(\delta\sqrt{n} - z_{1-\alpha/2})$; $n \approx 7.85/\delta^2$ | $\delta = 0.8$: $k=25$ hạt giống ($80\%$), $k=5$ ($24\%$) | Định cỡ ngân sách nghiên cứu cắt bỏ và Bonferroni ($\alpha/m$) |

<!--en:7d364e7e-->
| **Khoảng tin cậy và bootstrap** | $P_\theta(C_n \ni \theta) \ge 1-\alpha$; lấy mẫu lại $n$ điểm có hoàn lại | $\bar{x} \pm t_{n-1, 0.975}s/\sqrt{n}$; lấy mẫu lại theo cụm | Đo bất định hợp lệ cho độ chính xác, log-odds và F1/BLEU |
