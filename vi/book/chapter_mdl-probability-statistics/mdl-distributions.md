<!--en:347eb5bd-->
# Phân phối xác suất

<!--en:9c57a222-->
Trong :numref:`sec_mdl-random_variables` và :numref:`sec_mdl-joint-distributions`, chúng ta đã xây dựng một ngôn ngữ chung cho các đại lượng ngẫu nhiên: hàm khối xác suất, hàm mật độ, kỳ vọng và phương sai. Mọi mô hình dự đoán trong học sâu đều sử dụng ngôn ngữ này, dù tường minh hay ngầm định. Bộ phân loại nhị phân xuất ra một con số duy nhất là xác suất để nhãn bằng 1. Mô hình ngôn ngữ xuất ra xác suất cho từng token trong từ vựng của nó với ràng buộc tổng bằng một. Mạng hồi quy dự đoán một số thực và được huấn luyện bằng cách cực tiểu hóa sai số bình phương. Trong mỗi trường hợp, mô hình đều ngầm chọn một phân phối xác suất cho các nhãn của mình, và lựa chọn đó ấn định hàm mất mát mà nó cực tiểu hóa. Đó là những phân phối nào, chúng xuất phát từ đâu và ta tính kỳ vọng cùng phương sai của chúng ra sao?

<!--en:24211856-->
Đáng ngạc nhiên là chỉ một phép tung đồng xu đơn lẻ cũng đủ dẫn dắt chúng ta đi qua hầu hết câu trả lời. Giả sử một đồng xu ngửa 9 lần trong 13 lần tung. Nếu đồng xu là cân bằng, kết quả đó bất thường đến mức nào? Để trả lời câu hỏi này, ta cần phân phối của số lần ngửa trong các lần tung lặp lại, vốn cũng chính là phân phối chi phối số lượng mẫu kiểm tra mà một bộ phân loại dự đoán đúng. Như ta sẽ sớm thấy, xác suất xuất hiện 9 lần ngửa là khoảng 9%.

<!--en:c4e90364-->
Ý tưởng trung tâm của mục này là một nhóm nhỏ các phân phối nền tảng đều nảy sinh từ phép tung đồng xu duy nhất đó. Đếm số lần ngửa qua một số lần tung cố định cho ta phân phối nhị thức. Thực hiện nhiều lần tung mà mỗi lần hiếm khi ra mặt ngửa dẫn đến phân phối Poisson, còn thời gian chờ cho đến sự kiện hiếm tiếp theo cho ta phân phối mũ. Cộng nhiều lần tung thông thường rồi đổi tỷ lệ sẽ tạo ra phân phối Gauss. Vì mỗi phân phối được dựng lên từ những mảnh ghép đơn giản hơn, kỳ vọng và phương sai của nó suy ra trực tiếp từ cách dựng, lần nào cũng bằng một lập luận ngắn gọn và sáng rõ.

<!--en:2ce2354e-->
Chọn đúng phân phối không chỉ là chuyện ký hiệu. Chẳng hạn, một mô hình đếm có phương sai quá nhỏ sẽ khiến mọi thanh sai số tính từ nó trở nên hẹp một cách đánh lừa. Ba kết quả trong mục này có tầm quan trọng vượt xa phạm vi của mục: giới hạn Poisson cùng thời gian chờ của nó, định lý giới hạn trung tâm và công thức lấy điều kiện cho vector Gauss. Ngược lại, các phân phối đều rời rạc, Gamma và Laplace có thể đọc lướt trong lần đọc đầu tiên.

<!--en:da4f12a7-->
:numref:`fig_mdl-prob-family-tree` phác họa cách các phân phối mà ta nghiên cứu được xây dựng từ nhau.

<!--en:3f030837-->
![Mọi phân phối trong mục này đều nảy sinh từ một phép tung đồng xu đơn lẻ. Các mũi tên nét liền dựng nên phân phối mới (thông qua tổng, thời gian chờ, dấu ngẫu nhiên, vector tọa độ hoặc các xác suất bằng nhau), trong khi các mũi tên nét đứt lấy giới hạn khi số phép thử hoặc số điểm tăng lên. Phân phối Poisson và phân phối mũ mô tả cùng một dòng sự kiện, được đếm theo từng cửa sổ thời gian và đo khoảng cách thời gian giữa các lần xuất hiện.](../img/mdl-prob-family-tree.svg)

<!--en:3ff3f687-->
## Phân phối rời rạc

<!--en:c3ea68ea-->
Biến ngẫu nhiên rời rạc nhận giá trị trong một tập đếm được, chẳng hạn $\{0,1\}$ hoặc $\{0,1,2,\dots\}$. Phân phối của nó được xác định bởi hàm khối xác suất (probability mass function, PMF) $P(X=k)\ge0$ thỏa mãn $\sum_k P(X=k)=1$. Kỳ vọng của nó là $\mathbb{E}[X]=\sum_k k\,P(X=k)$ và phương sai là $\textrm{Var}(X)=\mathbb{E}[X^2]-\mathbb{E}[X]^2$. :numref:`fig_mdl-prob-discrete-pmfs` giới thiệu trước các phân phối rời rạc mà ta sẽ gặp trong tiểu mục này, được tính trên các ví dụ xuyên suốt của ta.

<!--en:9b48a888-->
![Bốn hàm khối xác suất trên các ví dụ xuyên suốt. Bernoulli$(9/13)$: một lần tung đồng xu khớp với tần suất mặt ngửa quan sát được. Binomial$(13,\frac{1}{2})$: số lần ngửa trong 13 lần tung đồng xu cân bằng, với cột màu cam làm nổi bật $P(X=9)=715/8192\approx0.087$. Poisson$(4)$: số yêu cầu tới máy chủ mỗi phút ở tốc độ trung bình bằng bốn. Phân phối hạng mục trên bốn lớp sinh bởi các logit $(2, 1, 0.1, -1)$, đặt cạnh xác suất đều $1/4$. Phân phối nhị thức và phân phối Poisson đạt đỉnh gần kỳ vọng của chúng ($6.5$ và $4$) và dùng chung một thang trục tung; hai khung hình có ít kết quả hơn dùng chung một thang khác.](../img/mdl-prob-discrete-pmfs.svg)

<!--en:0c1a3cab-->
### Phân phối Bernoulli

<!--en:ed5d7b19-->
Đại lượng ngẫu nhiên đơn giản nhất chỉ có hai kết quả: đồng xu ra mặt ngửa hoặc mặt sấp, người dùng nhấp vào quảng cáo hoặc bỏ qua, bộ phân loại dự đoán đúng hoặc sai một mẫu. Một con số duy nhất mô tả trọn vẹn phép thử này: xác suất $p$ của kết quả được gán nhãn $1$.

<!--en:c658080b-->
Biến ngẫu nhiên *Bernoulli* $X\sim\mathrm{Bernoulli}(p)$ nhận giá trị $1$ với xác suất $p$ và giá trị $0$ với xác suất $1-p$, trong đó $0\le p\le1$. Cả hai trường hợp gộp lại gọn gàng trong một công thức duy nhất:

<!--en:7ae0cbce-->
Ở đây số mũ đóng vai trò như một công tắc: khi $x=1$ công thức rút gọn thành $p$, còn khi $x=0$ nó rút gọn thành $1-p$.

<!--en:26c8eb14-->
Các mômen rất dễ tính (như trong :numref:`sec_prob`). Kỳ vọng đơn giản là $\mathbb{E}[X]=1\cdot p + 0\cdot(1-p)=p$. Vì $X$ chỉ nhận giá trị $0$ và $1$ nên $X^2=X$, kéo theo $\mathbb{E}[X^2]=p$. Do đó phương sai là $\textrm{Var}(X)=p-p^2=p(1-p)$, tức tích xác suất của hai kết quả. Phương sai triệt tiêu khi kết quả là chắc chắn ($p=0$ hoặc $p=1$) và đạt cực đại bằng $\tfrac14$ đối với đồng xu cân bằng ($p=\tfrac12$).

<!--en:ea17f015-->
Trong học sâu, bộ phân loại nhị phân xuất ra ước lượng $\hat p$ cho xác suất nhãn $y$ bằng $1$. Theo :eqref:`eq_mdl-bernoulli_pmf`, âm log xác suất mà mô hình gán cho nhãn quan sát được là $-\log P(y)=-y\log\hat p-(1-y)\log(1-\hat p)$, chính là hàm mất mát *entropy chéo nhị phân* (binary entropy chéo). Vì vậy, huấn luyện bộ phân loại bằng entropy chéo nhị phân tương đương với việc khớp một phân phối Bernoulli cho từng nhãn.

<!--en:4ae3db6c-->
Hai đồng xu khác nhau sẽ xuất hiện trong phần dưới đây, và ta nên phân biệt rõ chúng. Câu hỏi mở đầu của chúng ta xét đồng xu cân bằng với $p=\tfrac12$. Ngược lại, đồng xu có xác suất khớp với dữ liệu quan sát được có $p=9/13\approx0.69$, và một lần tung đồng xu này có phương sai $\tfrac{9}{13}\cdot\tfrac{4}{13}\approx0.21$.

<!--en:1a7a39c2-->
### Phân phối nhị thức

<!--en:203c61d6-->
Quay lại bài toán mở đầu, ta muốn biết phân phối của số lần ngửa trong 13 lần tung đồng xu cân bằng, và cụ thể là khả năng quan sát được 9 lần ngửa lớn đến đâu.

<!--en:328d2b8d-->
Hãy bắt đầu với trường hợp không tầm thường nhỏ nhất là hai lần tung. Bốn kết quả có thể xảy ra là TT, HT, TH và HH, cho ta

<!--en:deeb9016-->
Thừa số $2$ trong $P(X=1)$ đếm hai cách sắp xếp một mặt ngửa và một mặt sấp, và theo khai triển nhị thức, tổng ba xác suất bằng $(p+1-p)^2=1$.

<!--en:6f945cdb-->
Tổng quát hơn, số lần ngửa trong $n$ lần tung là tổng của $n$ biến chỉ báo, mỗi biến ứng với một lần tung. Nếu các lần tung $X_1,\dots,X_n$ độc lập và mỗi biến tuân theo $\mathrm{Bernoulli}(p)$ với cùng tham số $p$, thì tổng của chúng tuân theo phân phối *nhị thức* (binomial distribution):

<!--en:cf7207ee-->
Có $\binom nk$ cách chọn ra $k$ lần ngửa trong số $n$ lần tung, và nhờ tính độc lập, mỗi thứ tự cụ thể có xác suất $p^k(1-p)^{n-k}$. Nhân số lượng thứ tự với xác suất của một thứ tự bất kỳ cho ta hàm khối xác suất nhị thức:

<!--en:f6b93e74-->
Với $n=2$, công thức này khôi phục lại ba xác suất ở trên. Đối với đồng xu cân bằng của ta, 9 lần ngửa trong 13 lần tung có thể xảy ra theo $\binom{13}{9}=715$ thứ tự khác nhau, mỗi thứ tự có xác suất $2^{-13}=1/8192$, do đó

<!--en:4b907eb7-->
Xác suất thấy *từ* 9 lần ngửa *trở lên* là $(715+286+78+13+1)/8192$, bằng $1093/8192\approx0.133$. Liệu xác suất đuôi $13.3\%$ có đủ lý do để nghi ngờ tính cân bằng của đồng xu hay không là một câu hỏi thống kê mà ta tạm gác lại lúc này.

<!--en:c6670502-->
**Kỳ vọng và phương sai.** Tính trực tiếp $\sum_k k\,P(X=k)$ từ pmf sẽ khá cồng kềnh. Thay vào đó, biểu diễn tổng :eqref:`eq_mdl-binomial_sum` cho ngay cả hai mômen chỉ trong một dòng. Vì kỳ vọng có tính tuyến tính đối với mọi họ biến ngẫu nhiên, dù phụ thuộc hay không,

<!--en:fac42b00-->
Đối với phương sai, hãy nhớ lại từ :numref:`sec_mdl-joint-distributions` rằng các biến độc lập có hiệp phương sai bằng không, nên phương sai của tổng các biến *độc lập* bằng tổng các phương sai của chúng:

<!--en:13817f08-->
Như vậy $n$ lần tung độc lập có kỳ vọng gấp $n$ lần và phương sai gấp $n$ lần một lần tung đơn lẻ. Với 13 lần tung đồng xu cân bằng, kỳ vọng là $6.5$, phương sai là $3.25$ và độ lệch chuẩn là $\sqrt{3.25}\approx1.80$. Quan sát được 9 lần ngửa đặt ta ở mức cao hơn kỳ vọng $(9-6.5)/1.80\approx1.4$ lần độ lệch chuẩn.

<!--en:ecfa16d2-->
Lưu ý rằng hai công thức mômen dựa trên các giả định khác nhau, một điểm khác biệt rất dễ bỏ sót. Kỳ vọng $np$ vẫn đúng ngay cả khi các lần tung phụ thuộc nhau, và nếu lần tung thứ $i$ có xác suất riêng $p_i$ thì kỳ vọng đơn giản trở thành $\sum_i p_i$. Tuy nhiên, công thức phương sai đòi hỏi tính độc lập một cách thiết yếu. Nếu 13 "lần tung" của ta thực chất chỉ là một lần tung cân bằng được sao chép lại 13 lần, thì $X$ sẽ chỉ nhận giá trị $0$ hoặc $13$, và phương sai của nó sẽ là $13^2\cdot\tfrac14=42.25$, lớn gấp mười ba lần so với $np(1-p)$.

<!--en:69f88e04-->
**Tỷ số liên tiếp.** Tính trực tiếp :eqref:`eq_mdl-binomial_pmf` phải dùng giai thừa, vốn rất nhanh bị tràn số khi $n$ lớn. May mắn thay, ta có thể tính toàn bộ pmf mà không cần một phép giai thừa nào bằng cách xét tỷ số giữa hai xác suất liên tiếp, nơi mọi giai thừa đều triệt tiêu:

<!--en:c71fa8df-->
Tỷ số này mang ý nghĩa tổ hợp trực tiếp. Xuất phát từ một tập gồm $k$ mặt ngửa, ta có thể chọn bất kỳ mặt sấp nào trong $n-k$ mặt sấp còn lại rồi lật nó thành mặt ngửa; mỗi tập $k+1$ mặt ngửa thu được có thể đi tới theo $k+1$ cách, còn thừa số $p/(1-p)$ hoán đổi xác suất của một mặt sấp thành xác suất của một mặt ngửa. Bắt đầu từ $P(X=0)=(1-p)^n$ rồi nhân lặp lại với tỷ số này sẽ sinh ra toàn bộ pmf. Hơn nữa, tỷ số lớn hơn $1$ chừng nào $k+1<(n+1)p$ và giảm xuống dưới $1$ sau ngưỡng đó, chứng tỏ pmf nhị thức tăng trơn tru tới một đỉnh duy nhất gần kỳ vọng rồi giảm xuống.

<!--en:f6012660-->
Phép truy hồi này chỉ mất ba dòng mã Python. Ta đóng gói nó thành một hàm tái sử dụng được, vì bên dưới ta sẽ đem cả giới hạn Poisson lẫn đường cong hình chuông Gauss ra so sánh với nó.

<!--en:96648dab-->
Đúng như dự đoán, phép truy hồi theo tỷ số tái tạo được $715/8192\approx0.0873$ và xác suất đuôi $0.1334$.

<!--en:151ade6a-->
### Phân phối Poisson

<!--en:86ed125c-->
Nhiều phép đếm trong thực tế không có cận trên tự nhiên $n$. Giả sử một máy chủ web nhận yêu cầu với tốc độ trung bình $\lambda=4$ mỗi phút và không có giới hạn cố định nào cho số yêu cầu có thể tới. Khả năng xảy ra một phút hoàn toàn im ắng, hoặc một đợt tăng vọt đột ngột từ 10 yêu cầu trở lên là bao nhiêu?

<!--en:aea28694-->
Để kết nối bài toán này với công cụ tung đồng xu của ta, hãy tưởng tượng chia một phút thành $n$ khoảng con thật nhỏ. Mô hình của ta đưa ra hai giả định đơn giản hóa: mỗi khoảng con đủ ngắn để không bao giờ có hai yêu cầu cùng tới trong một lát cắt, và các lát cắt hoạt động như những phép thử độc lập có cùng xác suất xuất hiện yêu cầu bằng $4/n$. Dưới các giả định này, tổng số yêu cầu trong một phút tuân theo $\mathrm{Binomial}(n,4/n)$. Kỳ vọng của nó bằng $n\cdot\tfrac4n=4$ với mọi $n$, còn phương sai $4(1-\tfrac4n)$ tiến dần đều về $4$. Xác suất của một phút im ắng là $(1-\tfrac4n)^n$, bằng $0.0115$ tại $n=20$, $0.0169$ tại $n=100$ và $0.0182$ tại $n=1000$, hội tụ về $e^{-4}\approx0.0183$. Các xác suất ổn định dần khi lát cắt ngày càng mịn, gợi mở một phân phối giới hạn gọn đẹp.

<!--en:74adbe0e-->
**Thiết lập giới hạn.** Xét $\mathrm{Binomial}(n,\lambda/n)$ với số đếm cố định $k$ khi $n\to\infty$. Viết lại pmf nhị thức làm lộ ra bốn thừa số, trong đó ba thừa số có giới hạn sơ cấp:

<!--en:2231b7a7-->
Thừa số thứ nhất là tích của $k$ phân số mà mỗi phân số đều tiến về $1$; thừa số thứ ba là giới hạn kinh điển $(1-\lambda/n)^n\to e^{-\lambda}$ dùng để định nghĩa hàm mũ; còn thừa số cuối tiến về $1$ vì $k$ được giữ cố định. Cùng lập luận đó vẫn đúng cho bất kỳ dãy xác suất thành công $p_n$ nào thỏa mãn $np_n\to\lambda$, bởi $(1-p_n)^n\to e^{-\lambda}$ vẫn giữ nguyên. Kết quả này được gọi là *quy luật sự kiện hiếm* (law of rare events), và các thừa số còn lại cho ta hàm khối xác suất *Poisson* với tốc độ $\lambda>0$:

<!--en:c042841d-->
Ta viết $X\sim\mathrm{Poisson}(\lambda)$. Bất cứ khi nào một số đếm phát sinh từ nhiều cơ hội độc lập, mỗi cơ hội riêng lẻ rất khó xảy ra nhưng có tổng kỳ vọng cố định bằng $\lambda$, phân phối Poisson sẽ xuất hiện. Tổng các xác suất của nó bằng một ngay lập tức từ chuỗi Taylor $\sum_{k\ge0}\lambda^k/k!=e^{\lambda}$.

<!--en:6e361b0a-->
**Kỳ vọng và phương sai.** Ta có thể đọc trực tiếp cả hai mômen từ pmf. Trong tổng tính $\mathbb{E}[X]$, số hạng ứng với $k=0$ bằng không, thừa số $k$ giản ước với $k!$, và phép dịch chỉ số sang $j=k-1$ để lại tổng xác suất của một biến Poisson:

<!--en:41a10812-->
Áp dụng đúng thủ thuật đó cho $k(k-1)$ thu được $\mathbb{E}[X(X-1)]=\lambda^2$, từ đó suy ra phương sai:

<!--en:fb21a712-->
Dấu hiệu đặc trưng của phân phối Poisson là kỳ vọng và phương sai của nó bằng nhau. Đối với máy chủ web của ta, $P(X=0)=e^{-4}\approx0.018$, $P(X=4)=\tfrac{4^4}{4!}e^{-4}\approx0.195$ và $P(X\ge10)\approx0.008$: trung bình mỗi giờ có khoảng một phút im ắng, và cứ khoảng hai giờ lại có một đợt bùng phát từ mười yêu cầu trở lên. Đẳng thức giữa kỳ vọng và phương sai cũng là một công cụ chẩn đoán sắc bén. Nếu số lượng yêu cầu quan sát được qua nhiều phút có phương sai lớn gấp vài lần kỳ vọng, thì ít nhất một giả định mô hình hóa của ta đã bị phá vỡ (chẳng hạn lưu lượng biến động theo giờ, hoặc các yêu cầu kích hoạt chuỗi yêu cầu nối tiếp), và các thanh sai số tính từ mô hình Poisson sẽ hẹp một cách nguy hiểm. Cách khắc phục thông dụng là để chính tốc độ Poisson trở thành ngẫu nhiên, được khảo sát trong bài tập :exref:`ex_mdl-distributions-gamma-poisson-mixture`.

<!--en:4798a581-->
**Quá trình Poisson.** Mở rộng bức tranh chia lát cắt ra toàn bộ trục thời gian với tốc độ $\lambda$ trên mỗi đơn vị thời gian cho ta mô hình các sự kiện đến trong thời gian liên tục. Mọi cửa sổ có độ dài $t$ chứa $nt$ lát cắt, nên số sự kiện trong đó tuân theo $\mathrm{Binomial}(nt,\lambda/n)$, hội tụ về $\mathrm{Poisson}(\lambda t)$. Các cửa sổ không chồng lấp lấy từ những lát cắt rời nhau, khiến số đếm của chúng độc lập với nhau. Dòng sự kiện theo thời gian liên tục này là *quá trình Poisson* (Poisson process) với tốc độ $\lambda$. Trong tiểu mục tiếp theo, ta sẽ thấy thời gian chờ giữa các sự kiện của nó tuân theo phân phối mũ.

<!--en:c30b6d84-->
Giống như phân phối nhị thức, pmf Poisson tuân theo một tỷ số liên tiếp đơn giản là $P(X=k+1)/P(X=k)=\lambda/(k+1)$. Hãy dùng tỷ số này để tính các xác suất cho máy chủ của ta và kiểm tra các mômen trên $100{,}000$ phút mô phỏng.

<!--en:17082123-->
Các số đếm mô phỏng có cả kỳ vọng lẫn phương sai đều xấp xỉ $4$.

<!--en:a2115e8a-->
**Giới hạn từ nhị thức sang Poisson.** Phân phối $\mathrm{Binomial}(n,4/n)$ hội tụ về $\mathrm{Poisson}(4)$ nhanh đến mức nào? Hãy vẽ chồng hai pmf của chúng lên nhau và đo độ sai khác bằng *khoảng cách biến thiên toàn phần* (total-variation distance) $\tfrac12\sum_k|P_{\mathrm{Bin}}(k)-P_{\mathrm{Poi}}(k)|$, bằng độ chênh lệch lớn nhất giữa xác suất mà hai phân phối gán cho bất kỳ biến cố nào.

<!--en:05ec967c-->
Tại $n=5$, phân phối nhị thức không thể vượt quá năm yêu cầu và đỉnh của nó cao hơn hẳn một cách rõ rệt. Đến $n=100$, hai pmf đã không thể phân biệt bằng mắt thường. Khoảng cách biến thiên toàn phần giảm từ $0.056$ tại $n=20$ xuống $0.010$ tại $n=100$ và $0.001$ tại $n=1000$, co lại xấp xỉ tỷ lệ với $1/n$.

<!--en:eac65fb9-->
### Phân phối hạng mục và phân phối đa thức

<!--en:9d7d123a-->
Một bộ phân loại gồm $K$ lớp, hay một mô hình ngôn ngữ dự đoán token tiếp theo từ bộ từ vựng, phải lựa chọn giữa nhiều hơn hai kết quả. Phân phối hạng mục đơn giản là một đồng xu có $K$ mặt.

<!--en:b7e518eb-->
Biến ngẫu nhiên *hạng mục* (categorical) nhận giá trị trong $\{1,\dots,K\}$ với các xác suất được xác định bởi vector $\mathbf p=(p_1,\dots,p_K)$, trong đó $p_k\ge0$ và $\sum_k p_k=1$:

<!--en:d36501a7-->
Khi $K=2$, phân phối này rút gọn về phân phối Bernoulli. Trong mạng nơ-ron, ta hiếm khi dự đoán trực tiếp xác suất; thay vào đó, mạng xuất ra các điểm số thực không ràng buộc $z_1,\dots,z_K$ gọi là *logit*, rồi chuyển đổi chúng thành phân phối hạng mục thông qua hàm *softmax*:

<!--en:4eca3589-->
Phép lấy hàm mũ bảo đảm mọi phần tử đều dương, còn phép chia cho tổng bảo đảm chúng cộng lại bằng một. Chẳng hạn, các logit $\mathbf z=(2,1,0.1,-1)$ sinh ra $\mathbf p\approx(0.638,0.235,0.095,0.032)$. Khi biểu diễn lớp thực sự dưới dạng vector one-hot $\mathbf y$, âm log xác suất gán cho nhãn quan sát được là $-\log p_y=-\sum_k y_k\log p_k$, chính là hàm mất mát *entropy chéo softmax* trong :numref:`subsec_softmax-regression-loss-func`. Cũng như entropy chéo nhị phân khớp phân phối Bernoulli, entropy chéo softmax khớp một phân phối hạng mục cho mỗi nhãn.

<!--en:ce7e4082-->
**Phân phối đều rời rạc.** Phân phối hạng mục đơn giản nhất gán cùng một xác suất cho mọi kết quả. Trên tập $\{1,\dots,n\}$ với $p_k=1/n$, đây là phân phối *đều rời rạc* (discrete uniform) $\mathrm{Unif}\{1,\dots,n\}$: một con xúc xắc cân bằng, hay một chỉ số được lấy ngẫu nhiên đều. Kỳ vọng và phương sai của nó suy ra từ các tổng quen thuộc $\sum_{i=1}^n i=\tfrac{n(n+1)}2$ và $\sum_{i=1}^n i^2=\tfrac{n(n+1)(2n+1)}6$:

<!--en:bbd3a0a9-->
Kỳ vọng nằm ngay tại trung điểm, trong khi phương sai tăng theo bậc $n^2$ vì các kết quả trải rộng trên một miền có độ dài $n-1$. Đối với con xúc xắc sáu mặt cân bằng, kỳ vọng là $3.5$ và phương sai là $35/12\approx2.92$.

<!--en:cbd92dc5-->
**Phân phối đa thức.** Cũng như lặp lại $n$ lần phép thử Bernoulli cho ta phân phối nhị thức, rút $n$ mẫu độc lập từ một phân phối hạng mục rồi kiểm đếm tần suất xuất hiện của từng lớp sẽ cho ta phân phối *đa thức* (multinomial distribution). Vector số đếm $\mathbf x=(x_1,\dots,x_K)$, chịu ràng buộc $\sum_k x_k=n$, có pmf

<!--en:c66d664d-->
Tương tự phân phối nhị thức, hệ số đa thức đứng đầu đếm số thứ tự của $n$ lần rút tạo ra vector số đếm $\mathbf x$, còn tích phía sau là xác suất của một thứ tự cụ thể bất kỳ. Với $K=2$, hệ số này rút gọn về $\binom{n}{x_1}$ và ta thu lại phân phối nhị thức ($13!/(9!\,4!)=715$). Xét riêng một lớp $k$ bất kỳ, mỗi lần rút chỉ có thể rơi vào lớp $k$ hoặc không, nên $x_k\sim\mathrm{Binomial}(n,p_k)$ với $\mathbb{E}[x_k]=np_k$ và $\textrm{Var}(x_k)=np_k(1-p_k)$. Xét đồng thời trên tất cả các lớp, vector số đếm có kỳ vọng $n\mathbf p$ và ma trận hiệp phương sai $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$, được chứng minh trong bài tập :exref:`ex_mdl-distributions-multinomial-covariance`. Hãy để ý rằng mọi phần tử ngoài đường chéo đều âm: vì tổng số lần rút $n$ là cố định, số đếm tăng thêm ở một lớp buộc phải đánh đổi bằng sự sụt giảm ở các lớp khác. Khi $n=1$, vector số đếm đơn giản là biểu diễn one-hot của một lần rút hạng mục duy nhất.

<!--en:f155a755-->
Hãy tính các xác suất softmax cho vector logit ví dụ của ta và rút $10{,}000$ mẫu từ phân phối hạng mục thu được để kiểm tra tần suất thực nghiệm.

<!--en:e54bf8b7-->
Các tần suất thực nghiệm khớp với $\mathbf p$ trong phạm vi sai lệch khoảng một điểm phần trăm.

<!--en:3369f693-->
## Phân phối liên tục

<!--en:6b46beb6-->
Biến ngẫu nhiên liên tục được mô tả bởi hàm mật độ xác suất $p(x)\ge0$ thỏa mãn $\int p(x)\,dx=1$. Xác suất là diện tích dưới đường cong mật độ, còn kỳ vọng và phương sai là các tích phân, như trong :numref:`sec_mdl-random_variables`. Chúng ta bắt đầu với phân phối mũ, bởi quá trình Poisson đã trao sẵn nó cho ta.

<!--en:339bd65f-->
### Phân phối mũ

<!--en:bddaf459-->
Hãy quay lại máy chủ web của chúng ta. Phân phối Poisson cho biết có bao nhiêu yêu cầu gửi tới trong một phút. Một kỹ sư cấu hình thời gian chờ tối đa (timeout) lại đặt một câu hỏi gắn bó mật thiết về cùng dòng lưu lượng đó: ta sẽ phải đợi bao lâu cho đến khi yêu cầu tiếp theo gửi tới?

<!--en:141a480d-->
Đáng chú ý là hai câu hỏi này có chung một lời giải. Việc chờ hơn một phút để thấy yêu cầu tiếp theo chính là biến cố không quan sát thấy yêu cầu nào trong suốt phút đó, nên $P(\text{wait}>1)=P(N=0)=e^{-4}\approx0.018$, đúng bằng xác suất Poisson mà ta đã tính. :numref:`fig_mdl-prob-poisson-timeline` minh họa cách hai phân phối cùng mô tả một dòng sự kiện duy nhất.

<!--en:d04011d2-->
![Một dòng yêu cầu gửi tới với tốc độ trung bình bốn yêu cầu mỗi phút, nhìn theo hai cách. (a) Thời điểm xuất hiện sự kiện trong ba phút: các cửa sổ đơn vị chứa $N = 4$, $2$ và $5$ yêu cầu, trong khi $T_1$, $T_2$ và $T_3$ là ba khoảng thời gian chờ đầu tiên. (b) Số yêu cầu trong một phút tuân theo Poisson$(4)$, nên một phút im ắng có xác suất $e^{-4}\approx0.018$. (c) Xác suất để thời gian chờ vượt quá $t$ phút là $e^{-4t}$, tạo thành một đường thẳng trên trục logarit; chờ lâu hơn một phút và gặp một phút im ắng là cùng một biến cố.](../img/mdl-prob-poisson-timeline.svg)

<!--en:7944805a-->
Đúng lập luận ấy áp dụng cho mọi khoảng thời gian $t\ge0$. Trong quá trình Poisson có tốc độ $\lambda$, thời gian chờ $T$ tính từ thời điểm $0$ cho đến sự kiện đầu tiên vượt quá $t$ khi và chỉ khi đoạn $[0,t]$ không chứa sự kiện nào. Vì số đếm trong $[0,t]$ tuân theo $\mathrm{Poisson}(\lambda t)$ nên ta thu được

<!--en:8d6f9c1f-->
Do đó hàm phân phối tích lũy là $F(t)=1-e^{-\lambda t}$, và lấy đạo hàm của hàm này cho ta mật độ của phân phối *mũ* (exponential distribution) với tốc độ $\lambda>0$:

<!--en:38bd3834-->
Nói cách khác, hàm mật độ đo tốc độ suy giảm xác suất của một cửa sổ trống. Vì các lát cắt tương lai của quá trình Poisson sau bất kỳ lần xuất hiện nào cũng đều là những phép thử độc lập mới, thời gian chờ sau mỗi sự kiện có cùng phân phối: các khoảng cách thời gian giữa hai lần xuất hiện liên tiếp là những biến ngẫu nhiên $\mathrm{Exp}(\lambda)$ độc lập.

<!--en:7aca24db-->
**Kỳ vọng và phương sai.** Hai phép tích phân từng phần nhanh chóng cho ta các mômen. Sử dụng $\int_0^\infty u\,e^{-u}\,du=[-ue^{-u}]_0^\infty+\int_0^\infty e^{-u}\,du=1$ và $\int_0^\infty u^2e^{-u}\,du=[-u^2e^{-u}]_0^\infty+2\int_0^\infty u\,e^{-u}\,du=2$, phép đổi biến $u=\lambda t$ cho kết quả

<!--en:633c9d9a-->
Đúng như trực giác đòi hỏi, tốc độ đến càng cao thì thời gian chờ càng ngắn. Với bốn yêu cầu mỗi phút, thời gian chờ trung bình là $\tfrac14$ phút, tức 15 giây. Trung vị $m$ là nghiệm của $F(m)=\tfrac12$, cho $m=\log2/\lambda\approx10.4$ giây: một nửa số lần chờ kéo dài chưa tới khoảng 10 giây dù kỳ vọng là 15 giây. Vì hàm mật độ đạt đỉnh tại $t=0$ rồi trải dài thành đuôi phải dài, kỳ vọng bị kéo lên cao hơn hẳn so với trung vị.

<!--en:d12c6d2a-->
**Tính không nhớ.** Giả sử bạn đã đợi $s$ phút mà chưa thấy yêu cầu nào. Xác suất để bạn phải đợi thêm ít nhất $t$ phút nữa là bao nhiêu?

<!--en:aa7da7dc-->
Thời gian đã bỏ ra để chờ không cung cấp bất kỳ thông tin nào về thời gian chờ còn lại. Trong tất cả các phân phối liên tục trên $(0,\infty)$, phân phối mũ là phân phối duy nhất có tính chất *không nhớ* (memoryless) này, như được chứng minh ở bài tập :exref:`ex_mdl-distributions-memoryless-converse`. Tính không nhớ cũng vạch rõ ranh giới áp dụng của mô hình. Một bóng đèn có dây tóc mòn dần khi sử dụng sẽ càng dễ hỏng trong giờ tiếp theo khi tuổi thọ đã cao, nên thời gian sống của nó không tuân theo phân phối mũ.

<!--en:fe468cfb-->
**Phân phối Gamma.** Điều gì xảy ra nếu ta hỏi thời điểm $T_k$ cho tới khi yêu cầu thứ $k$ xuất hiện? Vì $T_k$ là tổng của $k$ thời gian chờ mũ độc lập, tính tuyến tính của kỳ vọng và tính độc lập cho ngay kỳ vọng $k/\lambda$ và phương sai $k/\lambda^2$. Hàm mật độ của nó cũng suy ra trực tiếp từ quá trình Poisson: lần đến thứ $k$ xảy ra sau thời điểm $t$ khi và chỉ khi có tối đa $k-1$ sự kiện xảy ra trong $[0,t]$, nên

<!--en:f9766818-->
Khi lấy đạo hàm số hạng thứ $j$ theo $t$, quy tắc đạo hàm của tích tạo ra $-\lambda e^{-\lambda t}\frac{(\lambda t)^j}{j!}+\lambda e^{-\lambda t}\frac{(\lambda t)^{j-1}}{(j-1)!}$. Hãy để ý rằng phần thứ hai triệt tiêu với phần thứ nhất của số hạng liền trước. Toàn bộ tổng rút gọn kiểu ống nhòm, chỉ còn lại phần thứ nhất của số hạng cuối cùng ($j=k-1$):

<!--en:0826f835-->
Với $k=1$, ta thu lại mật độ mũ. Để mở rộng họ phân phối này ra ngoài các giá trị $k$ nguyên, ta thay $(k-1)!$ bằng *hàm Gamma* $\Gamma(z)=\int_0^\infty u^{z-1}e^{-u}\,du$ với $z>0$. Phép tích phân từng phần cho thấy $\Gamma(z+1)=z\,\Gamma(z)$, và vì $\Gamma(1)=1$ nên $\Gamma(n+1)=n!$ với mọi số nguyên không âm $n$. Từ đó ta định nghĩa *phân phối Gamma* với tham số hình dạng $\alpha>0$ và tham số tốc độ $\beta>0$:

<!--en:e67e4696-->
Đổi biến $u=\beta t$ đưa tích phân của $p(t)$ về $\Gamma(\alpha)/\Gamma(\alpha)=1$, và cùng phép đổi biến đó cho $\mathbb{E}[T]=\Gamma(\alpha+1)/(\beta\,\Gamma(\alpha))=\alpha/\beta$ cùng $\textrm{Var}(T)=\alpha/\beta^2$. Khi $\alpha=k$ và $\beta=\lambda$, các kết quả này khớp với mômen của thời gian chờ lần thứ $k$. Đối với máy chủ web của ta, yêu cầu thứ 4 tới sau trung bình $1$ phút với độ lệch chuẩn $0.5$ phút, và $P(T_4>1)=P(N(1)\le3)\approx0.43$: trong 43% số phút, có ít hơn bốn yêu cầu gửi tới, mặc dù trung bình là bốn.

<!--en:03edf881-->
**Lấy mẫu.** Nhớ lại từ :numref:`sec_mdl-random_variables` rằng phương pháp biến đổi ngược chuyển một mẫu đều $U$ thành mẫu từ bất kỳ phân phối liên tục nào có hàm phân phối tích lũy khả nghịch $F$ bằng cách tính $X=F^{-1}(U)$. Với phân phối mũ, $F^{-1}(q)=-\log(1-q)/\lambda$, nên $T=-\log(1-U)/\lambda$. Mặc dù $1-U$ và $U$ có cùng phân phối, viết $1-U$ rất quan trọng trong thực hành: các bộ sinh số ngẫu nhiên trả về giá trị trong nửa khoảng $[0,1)$, nơi $U=0$ có thể xảy ra khiến $-\log U$ tràn ra vô cùng.

<!--en:e6984394-->
Nếu mối liên hệ giữa quá trình Poisson và phân phối mũ là hoàn toàn chặt chẽ, ta phải có thể chạy ngược lại quy trình dựng hình: sinh các khoảng trống mũ độc lập, cộng dồn chúng thành các thời điểm đến rồi thu lại số đếm Poisson mỗi phút. Hãy kiểm tra điều này với $60{,}000$ khoảng trống ở tốc độ $4$ và quan sát $10{,}000$ phút đầu tiên.

<!--en:996cf679-->
Các số đếm mô phỏng quả thực có kỳ vọng và phương sai xấp xỉ $4$. Cả tỷ lệ số phút im ắng lẫn tỷ lệ số lần chờ dài hơn một phút đều nằm sát $e^{-4}$, và tỷ lệ số phút có tối đa ba yêu cầu khớp với dự đoán từ phân phối Gamma là $P(T_4>1)\approx0.43$. Việc sinh các khoảng trống theo phân phối mũ tái tạo đúng số đếm Poisson.

<!--en:e561bed1-->
### Phân phối đều

<!--en:6293004f-->
Mọi bộ lấy mẫu trong mục này đều bắt đầu từ cùng một nguyên liệu thô: một con số được rút ngẫu nhiên đều từ $[0,1)$. Phân phối đó, khi tổng quát hóa lên một đoạn hữu hạn bất kỳ, chính là phân phối đều liên tục.

<!--en:33e14e21-->
Phân phối *đều* (uniform distribution) $U(a,b)$ trên đoạn $[a,b]$ với $a<b$ có mật độ hằng số, được ấn định bởi điều kiện tích phân bằng một:

<!--en:caa618a5-->
Mọi khoảng con có cùng độ dài đều nhận cùng một xác suất, bằng độ dài của nó chia cho $b-a$. Cả hai mômen suy ra từ phép tính tích phân trực tiếp. Đối với phương sai, việc quy tâm đoạn về trung điểm để nó trải từ $-c$ đến $c$ với $c=\tfrac{b-a}2$ sẽ gọn hơn:

<!--en:c84e2989-->
Cụ thể, $U(0,1)$ có kỳ vọng $\tfrac12$ và phương sai $\tfrac1{12}$, trong khi $U(-\sqrt3,\sqrt3)$ có phương sai $(2\sqrt3)^2/12=1$. Hãy để ý công thức này chính là giới hạn liên tục của phân phối đều rời rạc: $n$ điểm đồng khả năng cách đều nhau một khoảng $h$ có phương sai $h^2(n^2-1)/12$, hội tụ về $(b-a)^2/12$ khi các điểm lấp đầy $[a,b]$ với $nh=b-a$. Thông qua phép biến đổi ngược, $U(0,1)$ có thể được uốn thành bất kỳ phân phối liên tục nào, như ta vừa làm cho phân phối mũ. Về mặt trực quan, phân phối đều có mật độ phẳng, mép cắt sắc cạnh và hoàn toàn không có đuôi, nên trông chẳng giống phân phối Gauss chút nào. Chính điều đó biến nó thành ca kiểm nghiệm lý tưởng khi ta quan sát định lý giới hạn trung tâm biến tổng các biến đều thành đường cong hình chuông ở phần dưới.

<!--en:a7504b76-->
### Phân phối Gauss

<!--en:3cc7b822-->
Tỷ số liên tiếp giúp tính mọi xác suất nhị thức với độ chính xác cao, nhưng chưa cho ta thấy hình dáng tổng thể của phân phối. Liệu có một biểu thức dạng đóng đơn giản nào mô tả hình dạng của nó quanh đỉnh hay không? Thật ấn tượng là có, và chỉ kỳ vọng cùng phương sai của đồng xu mới xuất hiện trong biểu thức đó. Điều này đưa ta đến phân phối quan trọng nhất trong xác suất và học máy.

<!--en:9cbe033c-->
**Log tỷ số gần kỳ vọng.** Đặt $q=1-p$ và đo số đếm qua độ lệch $x$ của nó so với kỳ vọng, tức $k=np+x$. Thay vào tỷ số liên tiếp của phân phối nhị thức, ta được

<!--en:ccc7fa91-->
Khi $x$ có cỡ bằng độ lệch chuẩn $\sqrt{npq}$ và $n$ lớn, cả $x/(nq)$ lẫn $(x+1)/(np)$ đều nhỏ. Lấy logarit và áp dụng xấp xỉ tuyến tính $\log(1+\epsilon)\approx\epsilon$ cho ta

<!--en:573db108-->
trong đó ta đã gộp hai phân số nhờ $\frac1{nq}+\frac1{np}=\frac{p+q}{npq}=\frac{1}{npq}$. Tới bậc chính, mỗi bước nhảy từ $\log P(X=k)$ sang $\log P(X=k+1)$ biến thiên tuyến tính theo độ lệch $x$ tính từ kỳ vọng, với hệ số góc $-1/(npq)$. Loại hàm nào có bước nhảy biến thiên tuyến tính? Đó là parabol. Thật vậy, parabol $-x^2/(2npq)$ thay đổi một lượng

<!--en:1dcb8fb5-->
khi $x$ tăng thêm $1$. Giá trị này khớp với bước nhảy của $\log P$ sai khác một hằng số rất nhỏ $(p-q)/(2npq)$, vốn triệt tiêu hoàn toàn đối với đồng xu cân bằng và trong trường hợp tổng quát cũng chỉ tích lũy tới cỡ $O(1/\sqrt n)$ qua $\sqrt{npq}$ bước quanh đỉnh. Ta kết luận rằng

<!--en:5c45b19f-->
với một hằng số $C$ nào đó, tại mọi số đếm $k=np+x$ nằm trong phạm vi vài độ lệch chuẩn quanh kỳ vọng, bất kể $np$ có phải số nguyên hay không (với 13 lần tung của ta, $np=6.5$). Lấy hàm mũ hai vế, ta thấy gần đỉnh của nó, phân phối nhị thức mang hình dáng một đường cong hình chuông $e^{C}e^{-x^2/(2npq)}$, có tâm tại kỳ vọng và bề rộng được quy định bởi độ lệch chuẩn $\sqrt{npq}$. Vì ta đã lược bỏ các số dư bậc cao một cách không hình thức, đây là phác thảo cách suy dẫn chứ chưa phải chứng minh chặt chẽ; phiên bản chặt chẽ là *định lý de Moivre–Laplace*, dạng sớm nhất của định lý giới hạn trung tâm.

<!--en:9ec62950-->
**Hằng số chuẩn hóa.** Để xác định hằng số $C$, ta dùng tính chất tổng các xác suất phải bằng một. Vì các số đếm nguyên cách nhau $1$ đơn vị, tổng của đường chuông trên mọi $k$ được xấp xỉ sát bởi tích phân $e^C\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx$. Do đó mọi việc quy về tính $I=\int_{-\infty}^\infty e^{-x^2/2}\,dx$. Thoạt nhìn tích phân này có vẻ bế tắc vì $e^{-x^2/2}$ không có nguyên hàm sơ cấp. Thủ thuật kinh điển là chuyển sang tính $I^2$: dưới dạng tích phân kép trên mặt phẳng, đổi sang tọa độ cực $x=r\cos\theta$, $y=r\sin\theta$ với vi phân diện tích $dx\,dy=r\,dr\,d\theta$ giúp hàm dưới dấu tích phân trở nên sơ cấp:

<!--en:2e3a9f10-->
Suy ra $I=\sqrt{2\pi}$. Thừa số $r$ tăng thêm từ định thức Jacobi trong tọa độ cực mang lại cho $r\,e^{-r^2/2}$ nguyên hàm sơ cấp $-e^{-r^2/2}$, điều mà riêng $e^{-x^2/2}$ không có. Đổi biến qua $x=\sqrt{npq}\,u$ cho ta $\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx=\sqrt{2\pi npq}$, từ đó ấn định $e^C=1/\sqrt{2\pi npq}$ và dẫn tới

<!--en:54780370-->
Hãy thử công thức này trên 13 lần tung đồng xu cân bằng của ta, nơi $npq=3.25$ và $k=9$ ứng với $x=2.5$: đường chuông cho giá trị $e^{-2.5^2/6.5}/\sqrt{2\pi\cdot3.25}\approx0.0846$, sát đáng ngạc nhiên với giá trị chính xác $0.0873$ ngay cả khi $n$ nhỏ như vậy. Dưới đây, ta đo tốc độ sắc nét dần của xấp xỉ hình chuông khi $n$ tăng lên.

<!--en:115dce97-->
Tại $n=13$ và $k=9$, xấp xỉ hình chuông chỉ thấp hơn khoảng 3%, và sai số tương đối của nó tại đỉnh giảm từ $1.7\%$ ở $n=13$ xuống $0.25\%$ ở $n=100$ và $0.03\%$ ở $n=1000$, co lại xấp xỉ theo cỡ $1/n$.

<!--en:495b5557-->
**Phân phối chuẩn tắc.** Số mũ bậc hai gợi ý một phép đổi thang tự nhiên. Số đếm đã chuẩn hóa $Y^{(n)}=(X-np)/\sqrt{npq}$ có kỳ vọng $0$ và phương sai $1$ với mọi $n$, và các giá trị khả dĩ của nó cách nhau một khoảng $1/\sqrt{npq}$. Trong đơn vị này, xấp xỉ hình chuông viết lại thành $P(X=k)\approx\phi(y)/\sqrt{npq}$ tại $y=(k-np)/\sqrt{npq}$: một hàm mật độ trơn $\phi(y)$ nhân với bước lưới, trong đó

<!--en:bc197bfd-->
Đây là mật độ của *phân phối chuẩn tắc* (standard normal distribution) $\mathcal N(0,1)$, tức phân phối giới hạn của biến nhị thức đã chuẩn hóa. Tích phân của nó bằng một vì $I=\sqrt{2\pi}$, và kỳ vọng của nó bằng $0$ nhờ tính đối xứng quanh gốc tọa độ. Đối với phương sai, lấy tích phân từng phần với $u=x$ và $dv=x\,e^{-x^2/2}\,dx$ cho ta

<!--en:c94327ba-->
Như vậy phân phối chuẩn tắc có phương sai bằng $1$. Tịnh tiến $Y$ thêm $\mu$ và co giãn theo $\sigma>0$ tạo ra $X=\mu+\sigma Y$. Theo công thức đổi biến trong :numref:`sec_mdl-joint-distributions`, hàm mật độ của nó là $\phi((x-\mu)/\sigma)/\sigma$, định nghĩa nên phân phối *Gauss* (hay phân phối chuẩn) tổng quát:

<!--en:0b1941d5-->
Vì $X=\mu+\sigma Y$ nên kỳ vọng của nó là $\mu$ và phương sai là $\sigma^2$: hai tham số chính là hai mômen đầu tiên, với $\sigma$ điều khiển độ rộng của hình chuông.

<!--en:d5dab0ec-->
**Định lý giới hạn trung tâm.** Nhìn lại phép suy dẫn trên, ngoài kỳ vọng và phương sai thì hầu như không còn chi tiết riêng nào của phép tung đồng xu đi vào hình dạng cuối cùng. Thực tế, định lý tổng quát không cần gì hơn thế. Cho $X_1,X_2,\dots$ là các biến ngẫu nhiên độc lập và cùng phân phối có kỳ vọng $\mu$ và phương sai hữu hạn $0<\sigma^2<\infty$, đồng thời đặt $S_n=\sum_{i=1}^n X_i$. Khi đó với mọi số thực $y$,

<!--en:38d99fba-->
Diễn đạt bằng lời, tổng chuẩn hóa của nhiều bản sao độc lập từ *bất kỳ* phân phối nào có phương sai hữu hạn đều hội tụ về phân phối chuẩn tắc. Với các số hạng Bernoulli, đây là định lý de Moivre–Laplace; chứng minh tổng quát có thể xem trong :cite:`Wasserman.2013`. Chỉ kỳ vọng và phương sai của từng số hạng riêng lẻ còn lưu lại ở giới hạn, đó là lý do những đại lượng được tạo thành từ nhiều tác động nhỏ độc lập, chẳng hạn nhiễu cảm biến hay nhiễu đo đạc, lại luôn mang dáng dấp phân phối Gauss một cách ổn định đến vậy.

<!--en:f342f020-->
**Tổng các biến đều.** Định lý giới hạn trung tâm còn ấn tượng hơn nữa khi quan sát trực tiếp. Hãy xuất phát từ $U(0,1)$, một phân phối phẳng hoàn toàn với hai mép sắc và không có đuôi, lấy tổng $n$ mẫu độc lập, chuẩn hóa theo kỳ vọng $n/2$ và độ lệch chuẩn $\sqrt{n/12}$, rồi so sánh biểu đồ tần suất thu được với $\phi$.

<!--en:c7f9cecc-->
Tại $n=1$ ta thấy mặt phẳng ngang của phân phối đều, và tại $n=2$ là một hình tam giác nhọn. Chỉ mới đến $n=8$, biểu đồ tần suất đã bám rất sát hình chuông Gauss, và tới $n=32$ thì hai đường cong không còn phân biệt được ở độ phân giải của hình vẽ.

<!--en:90e00c2f-->
Tuy nhiên, không thể bỏ giả định phương sai hữu hạn. Như ta đã thấy trong :numref:`sec_mdl-random_variables`, trung bình cộng của các mẫu Cauchy không bao giờ ổn định dù lấy trung bình qua bao nhiêu mẫu đi nữa, trong khi trung bình cộng của $n$ biến chuẩn tắc tuân theo $\mathcal N(0,1/n)$ và tập trung chặt quanh điểm 0.

<!--en:1d98deb6-->
**Nhiễu Gauss và sai số bình phương.** Khi một mạng hồi quy dự đoán $\hat y$ và mô hình hóa nhãn quan sát được theo $y\sim\mathcal N(\hat y,\sigma^2)$, âm log xác suất mà mạng gán cho $y$ là $-\log p(y)=(y-\hat y)^2/(2\sigma^2)+\tfrac12\log(2\pi\sigma^2)$. Sai khác một hệ số tỷ lệ dương và một hằng số cộng, đây chính là hàm mất mát sai số bình phương (:numref:`subsec_normal_distribution_and_squared_loss`).

<!--en:6c4a1f43-->
### Phân phối Laplace

<!--en:84a4d796-->
Vì sai số bình phương tăng theo bậc hai, phần dư bằng $10$ bị phạt nặng gấp một trăm lần phần dư bằng $1$, khiến chỉ vài điểm ngoại lai cũng đủ kéo đường khớp lệch xa quỹ đạo. Hàm mất mát chỉ tăng tuyến tính là sai số tuyệt đối tương ứng với một phân phối nhiễu có đuôi nặng hơn (:numref:`subsec_linreg-loss-menu`).

<!--en:ec329098-->
Để dựng phân phối này, hãy lấy một dấu ngẫu nhiên cân bằng $S$ với $P(S=1)=P(S=-1)=\tfrac12$, kết hợp với một biến mũ độc lập $E$ có kỳ vọng $b>0$ (tốc độ $1/b$), rồi đặt $X=\mu+SE$. Mỗi khi $S=1$, $X$ nằm phía trên $\mu$ với $X-\mu=E$, nên với $x>\mu$ hàm mật độ bằng $\tfrac12\cdot\tfrac1b e^{-(x-\mu)/b}$. Nhờ tính đối xứng, cùng biểu thức đó vẫn đúng phía dưới $\mu$ khi thay $x-\mu$ bằng $|x-\mu|$. Điều này cho ta phân phối *Laplace*:

<!--en:740a4a1a-->
Mỗi nửa của phân phối mang một nửa khối lượng xác suất của một phân phối mũ. Hàm mật độ đối xứng quanh $\mu$, nhọn hoắt tại đỉnh đó và suy giảm theo hàm mũ về cả hai phía.

<!--en:ccc86d24-->
**Kỳ vọng và phương sai.** Cả hai mômen suy ra ngay lập tức từ $X=\mu+SE$. Do tính độc lập, $\mathbb{E}[SE]=\mathbb{E}[S]\,\mathbb{E}[E]=0$, nên $\mathbb{E}[X]=\mu$. Và vì luôn có $S^2=1$, phương sai đơn giản là mômen bậc hai của biến mũ, tức $2/\lambda^2$ với $\lambda=1/b$:

<!--en:80fc47d2-->
**Nhiễu Laplace và sai số tuyệt đối.** Nếu một mạng hồi quy mô hình hóa nhãn theo $y\sim\mathrm{Laplace}(\hat y,b)$, âm log mật độ của nó là $-\log p(y)=|y-\hat y|/b+\log 2b$, chính là sai số tuyệt đối khi bỏ qua hệ số tỷ lệ và hằng số cộng. Khi dùng làm tiên nghiệm trên trọng số mô hình, mật độ Laplace dẫn tới lượng phạt $\ell_1$ là $\|\mathbf w\|_1$ của LASSO :cite:`Tibshirani.1996`. Hơn nữa, khi khớp tham số vị trí $\mu$ vào dữ liệu $x_1,\dots,x_m$, cực đại hóa xác suất Laplace tương đương cực tiểu hóa $\sum_i|x_i-\mu|$, đạt được tại trung vị mẫu. Trong khi một điểm dữ liệu hỏng duy nhất có thể kéo trung bình mẫu đi xa tùy ý, nó chỉ làm dịch chuyển trung vị tối đa một bậc thứ hạng.

<!--en:7a17b1b5-->
**Độ nặng của đuôi.** :numref:`fig_mdl-prob-continuous-pdfs` so sánh mật độ của ba phân phối đều, Gauss và Laplace được co giãn để có cùng phương sai. Khi khớp phương sai $\sigma^2=2b^2$, xác suất để một biến Laplace rơi ra ngoài ba độ lệch chuẩn tính từ tâm là $P(|X-\mu|>3\sigma)=e^{-3\sigma/b}=e^{-3\sqrt2}\approx0.014$, so với $0.0027$ của phân phối Gauss: khối lượng xác suất ở phần đuôi lớn gấp khoảng năm lần.

<!--en:129b7ccf-->
![Ba hàm mật độ có phương sai đơn vị: phân phối đều trên $[-\sqrt{3},\sqrt{3}]$, phân phối chuẩn tắc và phân phối Laplace với $b=1/\sqrt{2}$. (a) Các hàm mật độ trên thang tuyến tính. (b) Cùng các hàm mật độ đó trên thang logarit, nơi phân phối Gauss là một parabol, phân phối Laplace tạo thành hai nửa đường thẳng, còn phân phối đều là một mặt phẳng ngang kết thúc tại $\pm\sqrt{3}$. Ngoài ngưỡng ba độ lệch chuẩn, phân phối Laplace mang xác suất đuôi lớn gấp khoảng năm lần so với phân phối Gauss.](../img/mdl-prob-continuous-pdfs.svg)

<!--en:708bcbc5-->
Hãy kiểm chứng trực tiếp phép so sánh phần đuôi này bằng cách lấy mẫu phân phối Laplace theo đúng cách dựng của nó (nhân một dấu ngẫu nhiên với một biến mũ) rồi đếm tần suất các mẫu vượt quá ba độ lệch chuẩn.

<!--en:09370717-->
Cả hai phương sai mẫu đều nằm sát mức $2$, trong khi tỷ lệ phần đuôi vượt ngoài ba độ lệch chuẩn xấp xỉ $0.014$ và $0.003$.

<!--en:bfa39425-->
## Phân phối Gauss đa biến

<!--en:33e12480-->
Trong học sâu, các đại lượng ngẫu nhiên hiếm khi là số vô hướng: nhiễu ảnh, biểu diễn tiềm ẩn trong mô hình sinh và dự đoán trên một batch đầu vào đều là những vector có các tọa độ tương tác với nhau. Phân phối Gauss đa biến là phân phối duy nhất trên các vector tương quan vẫn giữ được tính khả giải bằng giải tích dưới hầu hết mọi phép toán mà ta quan tâm. Làm ví dụ xuyên suốt, hãy xét một cặp tọa độ có phương sai mỗi chiều bằng $2$ và hiệp phương sai bằng $1$:

<!--en:b03c987a-->
### Đường đồng mức và vector riêng

<!--en:8bfba234-->
*Phân phối Gauss đa biến* (multivariate Gaussian) $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ trên $\mathbb R^d$ được tham số hóa bởi vector kỳ vọng $\boldsymbol\mu$ và ma trận hiệp phương sai đối xứng xác định dương $\boldsymbol\Sigma$. Hàm mật độ của nó là

<!--en:407dc20e-->
trong đó $|\boldsymbol\Sigma|$ ký hiệu định thức của $\boldsymbol\Sigma$. Khi $d=1$, biểu thức này rút gọn về :eqref:`eq_mdl-gaussian_pdf`. Vì $\mathbf x$ chỉ xuất hiện trong hàm mật độ thông qua dạng toàn phương ở số mũ, hàm mật độ nhận giá trị hằng trên các tập mức nơi dạng toàn phương đó không đổi. Các đường đồng mức này mang hình học như thế nào?

<!--en:38b5c1ec-->
**Tính tay ví dụ xuyên suốt.** Lấy $\boldsymbol\mu=\mathbf 0$ và quay hệ trục tọa độ một góc $45^\circ$ sang tọa độ tổng và hiệu $u=(x_1+x_2)/\sqrt2$ cùng $w=(x_1-x_2)/\sqrt2$. Phương sai và hiệp phương sai của chúng suy ra trực tiếp từ các phần tử của $\boldsymbol\Sigma$:

<!--en:0f5e8c9f-->
Trong hệ tọa độ đã quay này, ma trận hiệp phương sai có dạng đường chéo. Hai trục mới đơn giản là các vector riêng $\mathbf v_1=(1,1)/\sqrt2$ và $\mathbf v_2=(1,-1)/\sqrt2$ của $\boldsymbol\Sigma$, ứng với các trị riêng $\gamma_1=3$ và $\gamma_2=1$ (thật vậy, $\boldsymbol\Sigma\mathbf v_1=(3,3)/\sqrt2=3\mathbf v_1$).

<!--en:be61d7e7-->
**Trường hợp tổng quát.** Theo định lý phổ, mọi ma trận đối xứng đều có một cơ sở trực chuẩn gồm các vector riêng, $\boldsymbol\Sigma=\mathbf V\operatorname{diag}(\gamma_1,\dots,\gamma_d)\mathbf V^\top$ với $\mathbf V^\top\mathbf V=\mathbf I$, và tính xác định dương bảo đảm mọi trị riêng đều thỏa mãn $\gamma_i>0$. Chuyển sang hệ tọa độ riêng $\mathbf u=\mathbf V^\top(\mathbf x-\boldsymbol\mu)$ biến dạng toàn phương thành một tổng bình phương có trọng số đơn giản:

<!--en:1b62ed1d-->
Tập mức nơi tổng này bằng $r^2$ là một elipxôit có các trục thẳng hàng với các vector riêng $\mathbf v_i$ và độ dài các bán trục bằng $r\sqrt{\gamma_i}$. Như vậy, đường đồng mức của mọi phân phối Gauss đa biến đều là các elipxôit có các trục chính là vector riêng của $\boldsymbol\Sigma$, co giãn tỷ lệ với các độ lệch chuẩn $\sqrt{\gamma_i}$. Với ví dụ xuyên suốt của ta, chúng là các đường elip nghiêng góc $45^\circ$ với tỷ lệ bán trục $\sqrt3:1$ (phần bên trái của :numref:`fig_mdl-prob-mvn-contours`). Vì $|\boldsymbol\Sigma|=\prod_i\gamma_i$, hàm mật độ theo biến $\mathbf u$ cũng tách thành tích của $d$ hàm mật độ Gauss một chiều: dọc theo phương của các vector riêng, các tọa độ độc lập với nhau và có phương sai $\gamma_i$. Trong trường hợp đặc biệt $\boldsymbol\Sigma=\sigma^2\mathbf I$, các đường đồng mức là những mặt cầu và các tọa độ ban đầu vốn đã độc lập.

<!--en:a32775dc-->
![Phân phối Gauss hai chiều xuyên suốt với ma trận hiệp phương sai $\boldsymbol{\Sigma}$ có hai hàng $(2, 1)$ và $(1, 2)$. (a) 400 mẫu và ba đường đồng mức mật độ mà trên đó dạng toàn phương ở số mũ lần lượt bằng $1$, $4$ và $9$. Các trục elip nằm dọc theo các vector riêng của $\boldsymbol{\Sigma}$ với độ dài bán trục tỷ lệ với $\sqrt{\gamma_1} = \sqrt{3}$ và $\sqrt{\gamma_2} = 1$; hai mũi tên $\mathbf{v}_1$ và $\mathbf{v}_2$ chạm tới đường đồng mức ở giữa. (b) Việc quan sát $x_2 = 2$ cắt hàm mật độ dọc theo đường nét đứt, tạo ra mật độ có điều kiện $\mathcal{N}(1, \frac{3}{2})$ cho $x_1$. Qua mọi lát cắt, kỳ vọng có điều kiện nằm dọc theo đường thẳng $x_1 = x_2/2$, còn phương sai có điều kiện giữ nguyên ở mức $3/2$.](../img/mdl-prob-mvn-contours.svg)

<!--en:42d5e5ab-->
Có một lưu ý đáng cảnh báo sớm. Ở số chiều cao, trực giác từ số chiều thấp về một hình chuông tập trung quanh kỳ vọng rất dễ đánh lừa: một vector chuẩn tắc trong $\mathbb R^d$ hầu như luôn có chuẩn xấp xỉ $\sqrt d$, và hai mẫu độc lập gần như trực giao với nhau. Ta chứng minh cả hai tính chất này trong :numref:`sec_mdl-concentration-generalization`.

<!--en:1913697b-->
### Ánh xạ tuyến tính và lấy mẫu

<!--en:8502b00e-->
Trong thực tế, ta thường xuyên tạo các vector Gauss mới từ những vector sẵn có bằng cách trộn tọa độ hoặc chiếu lên không gian con. Cả hai đều là ánh xạ tuyến tính, và một lý do then chốt khiến phân phối Gauss tiện lợi đến vậy là ánh xạ tuyến tính bảo toàn tính Gauss. Trước hết ta chứng minh điều này cho ma trận vuông khả nghịch, vốn đã đủ dùng cho bài toán lấy mẫu; các phép chiếu chữ nhật sẽ suy ra ngay ở tiểu mục tiếp theo sau khi ta chỉ ra rằng mọi vector con của một vector Gauss cũng tuân theo phân phối Gauss.

<!--en:6e87cd8e-->
**Mệnh đề (ánh xạ tuyến tính khả nghịch).** Cho $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ trong $\mathbb R^d$, $\mathbf A$ là ma trận khả nghịch cỡ $d\times d$ và $\mathbf b\in\mathbb R^d$. Khi đó

<!--en:b647e172-->
**Chứng minh.** Nhờ tính tuyến tính của kỳ vọng, kỳ vọng và hiệp phương sai nêu trên đều đúng cho mọi phân phối có mômen bậc hai hữu hạn: $\mathbb{E}[(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)^\top]$ bằng $\mathbf A\,\mathbb{E}[(\mathbf x-\boldsymbol\mu)(\mathbf x-\boldsymbol\mu)^\top]\,\mathbf A^\top
=\mathbf A\boldsymbol\Sigma\mathbf A^\top$. Ta chỉ còn phải kiểm tra rằng hàm mật độ sau biến đổi vẫn là mật độ Gauss. Theo công thức đổi biến trong :numref:`sec_mdl-joint-distributions`, mật độ của $\mathbf y=\mathbf A\mathbf x+\mathbf b$ là $p_{\mathbf y}(\mathbf y)=p_{\mathbf x}(\mathbf A^{-1}(\mathbf y-\mathbf b))/|\det\mathbf A|$. Đặt $\mathbf c=\mathbf y-\mathbf A\boldsymbol\mu-\mathbf b$, số mũ viết lại thành $-\tfrac12\mathbf c^\top\mathbf A^{-\top}\boldsymbol\Sigma^{-1}\mathbf A^{-1}\mathbf c
=-\tfrac12\mathbf c^\top(\mathbf A\boldsymbol\Sigma\mathbf A^\top)^{-1}\mathbf c$, trong khi thừa số chuẩn hóa thỏa mãn $|\det\mathbf A|\,|\boldsymbol\Sigma|^{1/2}=|\mathbf A\boldsymbol\Sigma\mathbf A^\top|^{1/2}$. Vậy $p_{\mathbf y}$ đúng là mật độ Gauss với kỳ vọng và hiệp phương sai đã nêu. $\blacksquare$

<!--en:15c0f788-->
Tính khả nghịch ở đây là điều kiện cần thiết. Nếu $\mathbf A=\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$, hai tọa độ đầu ra luôn giống hệt nhau và $\mathbf A\boldsymbol\Sigma\mathbf A^\top=\left(\begin{smallmatrix}6&6\\6&6\end{smallmatrix}\right)$ suy biến. Vector ngẫu nhiên thu được nằm trọn trên đường thẳng $y_1=y_2$ và không có hàm mật độ hai chiều trên mặt phẳng.

<!--en:886ec9f6-->
**Lấy mẫu bằng nhân tử ma trận.** Làm thế nào để rút mẫu từ $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ khi bộ sinh số ngẫu nhiên chỉ tạo ra các biến chuẩn tắc độc lập? Hãy xếp chồng $d$ mẫu độc lập thành $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$, có mật độ đồng thời bằng tích của $d$ bản sao của $\phi$. Với mọi ma trận vuông $\mathbf L$ thỏa mãn $\mathbf L\mathbf L^\top=\boldsymbol\Sigma$, $\mathbf L$ nhất thiết khả nghịch (vì $\boldsymbol\Sigma$ xác định dương), và mệnh đề của ta bảo đảm $\mathbf x=\boldsymbol\mu+\mathbf L\mathbf z$ tuân theo phân phối Gauss với kỳ vọng $\boldsymbol\mu$ và hiệp phương sai $\mathbf L\,\mathbf I\,\mathbf L^\top=\boldsymbol\Sigma$.

<!--en:5a35df12-->
Tóm lại, nhân với một nhân tử ma trận sẽ biến nhiễu độc lập thành nhiễu tương quan. Vì $\mathbf x$ là hàm trơn khả vi theo $\boldsymbol\mu$ và $\mathbf L$ ứng với một mẫu cố định $\mathbf z$, chính cách dựng này là *thủ thuật tái tham số hóa* (reparameterization trick) cho phép bộ tự mã hóa biến phân lan truyền ngược qua các tầng ngẫu nhiên (:numref:`subsec_mdl-stochastic-gradient-estimators`). Nhân tử tính nhanh nhất là *nhân tử Cholesky*: mọi ma trận đối xứng xác định dương đều có phân tích duy nhất $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ trong đó $\mathbf L$ là ma trận tam giác dưới có các phần tử đường chéo dương. Với ví dụ xuyên suốt của ta, đồng nhất lần lượt từng phần tử của $\mathbf L\mathbf L^\top$ với $\boldsymbol\Sigma$ cho $L_{11}=\sqrt2$, tiếp đến $L_{21}=\Sigma_{21}/L_{11}=1/\sqrt2$, và cuối cùng $L_{22}=\sqrt{\Sigma_{22}-L_{21}^2}=\sqrt{3/2}$; thật vậy, $L_{21}^2+L_{22}^2=\tfrac12+\tfrac32=2$.

<!--en:dd2f97a5-->
Bất kỳ nhân tử căn bậc hai nào khác cũng dùng tốt như vậy, chẳng hạn nhân tử riêng $\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\dots,\sqrt{\gamma_d})$. Như bài tập :exref:`ex_mdl-distributions-two-factors` chỉ ra, hai nhân tử bất kỳ của cùng một $\boldsymbol\Sigma$ chỉ sai khác nhau một ma trận trực giao. Trong thực tế, các bộ lấy mẫu trong thư viện có lựa chọn khác nhau: nhiều thư viện dùng nhân tử Cholesky, trong khi hàm `multivariate_normal` của NumPy mặc định dùng nhân tử thu được từ phân tích giá trị suy biến.

<!--en:a358c28c-->
Thay vì gọi hàm lấy mẫu có sẵn của thư viện, ta hãy lập trình trực tiếp quy trình Cholesky để quan sát cơ chế vận hành, rồi kiểm chứng cả hiệp phương sai mẫu lẫn các trị riêng của nó.

<!--en:d232ac58-->
Nhân tử Cholesky khớp với kết quả tính tay của ta, ma trận hiệp phương sai thực nghiệm khớp với $\boldsymbol\Sigma$ trong sai số khoảng $0.01$, và các trị riêng của nó nằm sát $1$ và $3$.

<!--en:7ebbadcc-->
### Lấy điều kiện

<!--en:b71a714d-->
Ta thường xuyên quan sát được một số tọa độ của vector Gauss và muốn suy luận phần còn lại. Trong ví dụ xuyên suốt, nếu quan sát được $x_2=2$, ta nên kỳ vọng $x_1$ nằm ở đâu? Hãy phân hoạch vector thành hai khối $\mathbf x=(\mathbf x_1,\mathbf x_2)$ và phân hoạch kỳ vọng cùng ma trận hiệp phương sai một cách tương thích:

<!--en:3cb47ec4-->
Thủ thuật đằng sau phép lấy điều kiện trên phân phối Gauss mang tính hình học rất gọn: lấy $\mathbf x_1$ trừ đi dự đoán tuyến tính của $\mathbf x_1$ dựa trên $\mathbf x_2$. Phần còn lại là một phần dư không mang chút thông tin nào về $\mathbf x_2$.

<!--en:3d445012-->
**Mệnh đề (phần dư và phân phối biên).** Đặt $\mathbf B=\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}$. Khi đó phần dư $\mathbf r=\mathbf x_1-\mathbf B\mathbf x_2$ độc lập với $\mathbf x_2$, và phân phối biên của khối thứ hai là $\mathbf x_2\sim\mathcal N(\boldsymbol\mu_2,\boldsymbol\Sigma_{22})$.

<!--en:ff0701ca-->
**Chứng minh.** Vì $\boldsymbol\Sigma_{22}$ là khối chéo chính của một ma trận xác định dương nên nó xác định dương và do đó khả nghịch. Theo cách dựng, phần dư không tương quan với $\mathbf x_2$: $\textrm{Cov}(\mathbf r,\mathbf x_2)=\boldsymbol\Sigma_{12}-\mathbf B\boldsymbol\Sigma_{22}=\mathbf 0$. Ánh xạ tuyến tính $\mathbf x\mapsto(\mathbf r,\mathbf x_2)$ ứng với ma trận khối vuông $\left(\begin{smallmatrix}\mathbf I&-\mathbf B\\\mathbf 0&\mathbf I\end{smallmatrix}\right)$ có định thức bằng $1$, nên $(\mathbf r,\mathbf x_2)$ có phân phối đồng thời Gauss theo mệnh đề về ánh xạ tuyến tính khả nghịch. Vì các khối hiệp phương sai ngoài đường chéo triệt tiêu ($\textrm{Cov}(\mathbf r,\mathbf x_2)=\mathbf 0$), ma trận hiệp phương sai của nó có dạng chéo khối. Hệ quả là ma trận hiệp phương sai nghịch đảo cũng chéo khối, dạng toàn phương ở số mũ tách gọn thành tổng một hàm theo $\mathbf r$ với một hàm theo $\mathbf x_2$, còn định thức phân tích thành tích của hai định thức khối. Do đó mật độ đồng thời phân tích thành tích của mật độ Gauss theo $\mathbf r$ với mật độ Gauss theo $\mathbf x_2$: hai khối độc lập với nhau, và $\mathbf x_2$ có kỳ vọng $\boldsymbol\mu_2$ cùng hiệp phương sai $\boldsymbol\Sigma_{22}$. $\blacksquare$

<!--en:076fa17e-->
Toàn bộ phép chứng minh xoay quanh việc chọn $\mathbf B$ sao cho phần dư không tương quan với $\mathbf x_2$. Như một kết quả thu thêm, khẳng định thứ hai chứng tỏ mọi vector con biên của vector Gauss cũng tuân theo phân phối Gauss (với khối thứ nhất, chỉ cần đổi chỗ hai khối, vốn là một ánh xạ tuyến tính khả nghịch). Điều đó lập tức giải quyết trọn vẹn trường hợp ánh xạ tuyến tính chữ nhật mà ta gác lại ở trên.

<!--en:03dcaa03-->
**Hệ quả (ma trận rộng).** Nếu $\mathbf A$ là ma trận cỡ $m\times d$ có hạng hàng đầy đủ $m\le d$ và $\mathbf b\in\mathbb R^m$, thì $\mathbf A\mathbf x+\mathbf b\sim\mathcal N(\mathbf A\boldsymbol\mu+\mathbf b,\mathbf A\boldsymbol\Sigma\mathbf A^\top)$. Thật vậy, ta có thể ghép thêm vào $\mathbf A$ đúng $d-m$ hàng để tạo thành một ma trận khả nghịch cỡ $d\times d$; ảnh của $\mathbf x$ qua ma trận mở rộng là vector Gauss, còn $\mathbf A\mathbf x+\mathbf b$ đơn giản là khối đầu tiên của ảnh đó.

<!--en:3707674d-->
Việc lấy điều kiện theo $\mathbf x_2$ giờ đây trở nên nhẹ nhàng. Vì $\mathbf x_1=\mathbf r+\mathbf B\mathbf x_2$ và $\mathbf r$ độc lập với $\mathbf x_2$, cố định $\mathbf x_2$ chỉ đơn thuần tịnh tiến biến Gauss $\mathbf r$ đi một vector đã biết $\mathbf B\mathbf x_2$. Phần dư có kỳ vọng $\boldsymbol\mu_1-\mathbf B\boldsymbol\mu_2$ và hiệp phương sai $\boldsymbol\Sigma_{11}-\mathbf B\boldsymbol\Sigma_{21}-\boldsymbol\Sigma_{12}\mathbf B^\top+\mathbf B\boldsymbol\Sigma_{22}\mathbf B^\top$, rút gọn thành $\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$, nên $\mathbf x_1\mid\mathbf x_2$ tuân theo phân phối Gauss với các tham số

<!--en:d0445f9f-->
Hai đặc điểm của :eqref:`eq_mdl-mvn_conditional` rất nổi bật: kỳ vọng có điều kiện là hàm affine theo khối quan sát $\mathbf x_2$, còn ma trận hiệp phương sai có điều kiện hoàn toàn không phụ thuộc vào giá trị quan sát được. Trong ví dụ xuyên suốt của ta, $\mathbf B=\tfrac12$, nên khi quan sát $x_2=2$ ta được kỳ vọng có điều kiện $\tfrac12\cdot2=1$ và phương sai có điều kiện $2-1\cdot\tfrac12\cdot1=\tfrac32$. Vậy $x_1\mid x_2=2\sim\mathcal N(1,\tfrac32)$, khớp với lát cắt ngang tại $x_2=2$ thể hiện ở phần bên phải của :numref:`fig_mdl-prob-mvn-contours`.

<!--en:9e0349ad-->
Hãy để ý rằng $\mathbf B$ chính là ma trận hồi quy tuyến tính dự đoán $\mathbf x_1$ từ $\mathbf x_2$: bội số của $\mathbf x_2$ mà khi trừ đi sẽ làm triệt tiêu tương quan. Trong phân phối Gauss đa biến, kỳ vọng có điều kiện *chính là* hồi quy tuyến tính đọc trực tiếp từ ma trận hiệp phương sai. Trong khi đó, hiệp phương sai có điều kiện, được gọi trong đại số tuyến tính là *phần bù Schur* (Schur complement) của $\boldsymbol\Sigma_{22}$ (:numref:`subsec_mdl-block-matrices`), không bao giờ vượt quá $\boldsymbol\Sigma_{11}$, bởi số hạng bị trừ đi $\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$ là bán xác định dương. Quan sát $x_2$ làm giảm độ bất định về $x_1$ từ phương sai $2$ xuống còn $\tfrac32$. Khi $\mathbf x_2$ biểu diễn các giá trị quan sát được của một hàm chưa biết và $\mathbf x_1$ là giá trị của hàm tại các điểm kiểm tra mới, công thức này trở thành hồi quy quá trình Gauss (:numref:`chap_gp`).

<!--en:84a0008c-->
Một độc giả cẩn trọng có thể phản biện rằng hiệp phương sai bằng không nói chung không kéo theo tính độc lập. Điều đó đúng, và chứng minh của ta đã dựa trên một giả thiết mạnh hơn: $(\mathbf r,\mathbf x_2)$ có phân phối *đồng thời* Gauss. Nếu thiếu tính đồng thời Gauss, kết luận sẽ sụp đổ. Chẳng hạn, cho $Z\sim\mathcal N(0,1)$ và $S$ là một dấu ngẫu nhiên cân bằng độc lập. Khi đó $SZ$ cũng có phân phối biên $\mathcal N(0,1)$ và thỏa mãn $\textrm{Cov}(SZ,Z)=\mathbb{E}[S]\,\mathbb{E}[Z^2]=0$, nhưng $|SZ|=|Z|$, nên hai biến phụ thuộc chặt vào nhau.

<!--en:11eb9907-->
Ta cũng có thể kiểm tra phép lấy điều kiện Gauss trực tiếp trên các mẫu Cholesky mà không dùng bất kỳ công thức ma trận nào: chỉ cần giữ lại những mẫu có $x_2$ nằm trong khoảng $0.05$ quanh $2$, khảo sát phân phối các giá trị $x_1$ của chúng và kiểm tra phần dư $r=x_1-\tfrac12x_2$.

<!--en:a57c03c8-->
Đúng như dự đoán, phần dư có hiệp phương sai với $x_2$ xấp xỉ $0$ và phương sai xấp xỉ $\tfrac32$. Khoảng bốn nghìn mẫu rơi vào lát cắt này, và các giá trị $x_1$ của chúng có kỳ vọng gần $1$ cùng phương sai gần $\tfrac32$, khớp với $\mathcal N(1,\tfrac32)$.

<!--en:e7515d36-->
Hai câu hỏi tự nhiên vẫn còn bỏ ngỏ. Thứ nhất, hầu hết các phân phối mà ta đã gặp đều chia sẻ chung một khuôn mẫu đại số duy nhất, được :numref:`sec_mdl-exponential-family` khai thác để thống nhất hàm mất mát, gradient và quy tắc cập nhật liên hợp của chúng. Thứ hai, phép tính mở đầu $715/8192$ đã giả định rằng đồng xu là cân bằng; việc suy luận xác suất mặt ngửa chưa biết từ 13 lần tung và định lượng độ bất định của ước lượng đó là chủ đề của :numref:`sec_mdl-statistics`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:ddb20b16-->
Bảng dưới đây tập hợp các phân phối được giới thiệu trong mục này theo đúng thứ tự xuất hiện. Ở hai hàng phân phối hạng mục và phân phối đa thức, mỗi lần rút được biểu diễn bằng một vector one-hot, khớp với cách hàm mất mát entropy chéo mã hóa nhãn lớp.

<!--en:e75a183b-->
| Phân phối | Hàm khối hoặc hàm mật độ | Kỳ vọng | Phương sai | Giả định mô hình |

<!--en:6fb87587-->
| $\mathrm{Bernoulli}(p)$ | $p^x(1-p)^{1-x}$ | $p$ | $p(1-p)$ | một kết quả có/không |

<!--en:7a7423dc-->
| $\mathrm{Binomial}(n,p)$ | $\binom nk p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | $n$ phép thử độc lập cố định, chung một $p$ |

<!--en:c7062a16-->
| $\mathrm{Poisson}(\lambda)$ | $\lambda^k e^{-\lambda}/k!$ | $\lambda$ | $\lambda$ | nhiều cơ hội hiếm độc lập; kỳ vọng bằng phương sai |

<!--en:1ab0176b-->
| $\mathrm{Categorical}(\mathbf p)$ | $p_k$ | $\mathbf p$ | $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ | một trong $K$ kết quả |

<!--en:908eb515-->
| $\mathrm{Multinomial}(n,\mathbf p)$ | :eqref:`eq_mdl-multinomial_pmf` | $n\mathbf p$ | $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$ | $n$ lần rút độc lập cố định |

<!--en:32999ceb-->
| $\mathrm{Unif}\{1,\dots,n\}$ | $1/n$ | $(n+1)/2$ | $(n^2-1)/12$ | các giá trị đồng khả năng |

<!--en:75b73820-->
| $\mathrm{Exp}(\lambda)$ | $\lambda e^{-\lambda t}$, $t\ge0$ | $1/\lambda$ | $1/\lambda^2$ | tốc độ sự kiện không đổi (không lão hóa) |

<!--en:31131b41-->
| $\mathrm{Gamma}(\alpha,\beta)$ | $\beta^\alpha t^{\alpha-1}e^{-\beta t}/\Gamma(\alpha)$ | $\alpha/\beta$ | $\alpha/\beta^2$ | thời điểm sự kiện thứ $\alpha$ ($\alpha$ nguyên) |

<!--en:0f1b0873-->
| $U(a,b)$ | $1/(b-a)$ trên $[a,b]$ | $(a+b)/2$ | $(b-a)^2/12$ | các khoảng cùng độ dài có xác suất bằng nhau |

<!--en:46d836a1-->
| $\mathcal N(\mu,\sigma^2)$ | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | tổng nhiều tác động nhỏ độc lập có phương sai hữu hạn |

<!--en:bb63a554-->
| $\mathrm{Laplace}(\mu,b)$ | $\frac{1}{2b}e^{-\lvert x-\mu\rvert/b}$ | $\mu$ | $2b^2$ | đối xứng, hai đuôi suy giảm mũ |

<!--en:b3814baf-->
| $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ | :eqref:`eq_mdl-mvn_pdf` | $\boldsymbol\mu$ | $\boldsymbol\Sigma$ | các tọa độ đồng thời Gauss |

<!--en:02c88fab-->
Một số phân phối quan trọng khác xuất hiện ở các mục khác trong chương này: phân phối Cauchy trong :numref:`sec_mdl-random_variables`, phân phối log-chuẩn trong :numref:`sec_mdl-joint-distributions`, hai phân phối Beta và Dirichlet trong :numref:`sec_mdl-exponential-family`, cùng các phân phối nhị thức âm, hình học và $t$ Student trong các bài tập :exref:`ex_mdl-distributions-gamma-poisson-mixture`, :exref:`ex_mdl-distributions-memoryless-converse` và :exref:`ex_mdl-distributions-student-t`.

<!--en:a38d50f7-->
Một họ phân phối gọn nhẹ đủ sức mô hình hóa nhãn và nhiễu của hầu hết các hệ thống học máy, và âm log xác suất của mỗi phân phối mang lại một hàm mất mát huấn luyện thông dụng. Tất cả chúng đều nảy sinh từ một lần tung đồng xu duy nhất thông qua phép lấy tổng, lấy giới hạn, thời gian chờ, dấu ngẫu nhiên hoặc vector tương quan. Chính các cách dựng đó cung cấp kỳ vọng, phương sai và thuật toán lấy mẫu của từng phân phối chỉ trong vài dòng biến đổi. Định lý giới hạn trung tâm lý giải vì sao phân phối Gauss luôn xuất hiện bất cứ khi nào nhiều tác động nhỏ, độc lập và có phương sai hữu hạn cộng gộp lại với nhau. Cuối cùng, phân phối Gauss đa biến bảo toàn cấu trúc qua các phép biến đổi tuyến tính và phép lấy điều kiện, trong đó việc lấy điều kiện một khối theo khối kia quy trực tiếp về hồi quy tuyến tính.

<!--en:2294243a-->
## Bài tập

<!--en:8c32e9de-->
1. **Hỗn hợp Gamma–Poisson.** Giả sử bản thân tốc độ Poisson là ngẫu nhiên, $\lambda\sim\mathrm{Gamma}(\alpha,\beta)$ với hàm mật độ :eqref:`eq_mdl-gamma_pdf`, và $X\mid\lambda\sim\mathrm{Poisson}(\lambda)$.
    1. Hãy dùng luật kỳ vọng toàn phần $\mathbb{E}[X]=\mathbb{E}\bigl[\mathbb{E}[X\mid\lambda]\bigr]$ và luật phương sai toàn phần

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\lambda)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\lambda]\bigr)
       $$

       để tính $\mathbb{E}[X]$ và $\textrm{Var}(X)$. Hãy biểu diễn phương sai theo kỳ vọng $m=\alpha/\beta$ và tham số hình dạng $\alpha$. Trong giới hạn nào của $\alpha$ và $\beta$ thì phân phối Poisson xuất hiện trở lại?
    1. Hãy chứng minh rằng $X$ có hàm khối xác suất *nhị thức âm*

       $$P(X=k)=\frac{\Gamma(k+\alpha)}{k!\,\Gamma(\alpha)}\Bigl(\frac{\beta}{1+\beta}\Bigr)^{\alpha}\Bigl(\frac{1}{1+\beta}\Bigr)^{k},\qquad k=0,1,2,\dots,$$

       bằng cách lấy tích phân khử $\lambda$ nhờ hằng số chuẩn hóa của phân phối Gamma.
    1. Một tập dữ liệu đếm có trung bình mẫu bằng $2$ và phương sai mẫu bằng $6$. Hãy chọn $\alpha$ và $\beta$ sao cho mô hình khớp cả hai giá trị này. Phân phối có tên gọi quen thuộc nào sẽ thu được?
   :exlabel:`ex_mdl-distributions-gamma-poisson-mixture`

<!--en:d754c2e4-->
1. **Đảo lại tính không nhớ.** ● Phân phối mũ có tính không nhớ. Bài toán này chứng minh chiều ngược lại.
    1. Cho $X>0$ là biến ngẫu nhiên liên tục có hàm sống sót $G(t)=P(X>t)$ thỏa mãn $G(s+t)=G(s)\,G(t)$ với mọi $s,t\ge0$. Hãy chứng minh $G(t)=e^{-\lambda t}$ với một hằng số $\lambda>0$ nào đó. Hãy bắt đầu từ $G(1)$, mở rộng công thức sang các giá trị hữu tỷ $t$, rồi sử dụng tính không tăng của $G$. Vì sao $G(1)$ không thể bằng $0$ cũng không thể bằng $1$?
    1. Cho $X$ nhận giá trị trong $\{1,2,\dots\}$ và thỏa mãn $P(X>s+t\mid X>s)=P(X>t)$ với mọi số nguyên $s,t\ge0$. Hãy chứng minh $X$ tuân theo phân phối hình học, $P(X>t)=(1-p)^t$ với một $p\in(0,1]$ nào đó.
   :exlabel:`ex_mdl-distributions-memoryless-converse`

<!--en:df3f37e2-->
1. [extended] **Tính bùng phát theo cụm của số đếm từ.** ●● :citet:`Church.Gale.1995` phát hiện rằng tần suất xuất hiện từ trong văn bản biến thiên giữa các tài liệu mạnh hơn mức mô hình Poisson cho phép, và các hỗn hợp Poisson như phân phối nhị thức âm khớp dữ liệu tốt hơn. Hãy tái hiện kết quả này ở quy mô nhỏ trên cuốn *The Time Machine* (:numref:`sec_text-sequence`). Hãy tải văn bản bằng `d2l.download(d2l.DATA_URL + 'timemachine.txt')`, chỉ giữ lại các chữ cái giống như `d2l.TimeMachine._preprocess`, tách thành các từ và cắt chuỗi từ thành các đoạn liên tiếp có độ dài $L=500$ từ để đóng vai trò các tài liệu.
    1. Với mỗi từ trong các từ "the", "and", "of", "time", "traveller", "weena" và "morlocks", hãy đếm số lần xuất hiện của nó trong từng đoạn và tính tỷ số giữa phương sai mẫu và trung bình mẫu của các số đếm. Mô hình Poisson dự đoán tỷ số này bằng bao nhiêu? Những từ nào lệch mạnh nhất so với dự đoán đó?
    1. Hãy khớp một mô hình Poisson và một mô hình nhị thức âm (câu :exref:`ex_mdl-distributions-gamma-poisson-mixture`b) vào số đếm của từng từ bằng ước lượng hợp lý cực đại, rồi so sánh giá trị log hợp lý cực đại thu được. Hãy tham số hóa phân phối nhị thức âm theo kỳ vọng $m$ và tham số hình dạng $\alpha$. Ước lượng hợp lý cực đại của $m$ chính là trung bình mẫu, nên chỉ cần tìm kiếm một chiều cho $\alpha$, chẳng hạn trên một lưới logarit.
    1. Với mỗi từ, hãy so sánh tỷ lệ thực nghiệm các đoạn không chứa từ đó và *độ thích ứng* thực nghiệm $P(X\ge2\mid X\ge1)$ với dự đoán của cả hai mô hình đã khớp. Độ thích ứng đo lường điều gì, và vì sao mô hình Poisson lại đánh giá thấp đại lượng này đối với một danh từ riêng hay tên nhân vật như "traveller"?
    1. Hãy lặp lại ý (a) với các độ dài đoạn $L\in\{100,250,500,2000\}$. Giả sử tốc độ xuất hiện của một từ trong đoạn bằng $L$ nhân với tốc độ trên mỗi từ được rút từ phân phối Gamma có tham số hình dạng cố định. Hãy dùng câu :exref:`ex_mdl-distributions-gamma-poisson-mixture`a để dự đoán tỷ số phương sai trên kỳ vọng tăng theo $L$ như thế nào và so sánh dự đoán đó với số liệu đo được.
   :exlabel:`ex_mdl-distributions-word-burstiness`

<!--en:b7d74877-->
1. **Phân phối Student-$t$ như một hỗn hợp tỷ lệ Gamma.** ● Một phân phối Gauss có độ chính xác (nghịch đảo phương sai) ngẫu nhiên sẽ có đuôi nặng hơn mọi phân phối Gauss. Kết quả thu được là phân phối $t$ Student, được :numref:`sec_mdl-statistics` sử dụng cho trung bình của mẫu kích thước nhỏ. Cho $\tau\sim\mathrm{Gamma}(\nu/2,\nu/2)$ có hàm mật độ :eqref:`eq_mdl-gamma_pdf` (cả tham số hình dạng và tốc độ đều bằng $\nu/2$, với $\nu>0$), và cho $X\mid\tau\sim\mathcal N(\mu,1/\tau)$.
    1. Hãy lấy tích phân khử $\tau$ để chứng minh rằng $X$ có hàm mật độ

       $$p(x)=\frac{\Gamma\bigl(\frac{\nu+1}{2}\bigr)}{\sqrt{\pi\nu}\,\Gamma\bigl(\frac{\nu}{2}\bigr)}\Bigl(1+\frac{(x-\mu)^2}{\nu}\Bigr)^{-(\nu+1)/2},$$

       tức *phân phối $t$ Student* với $\nu$ bậc tự do. *Gợi ý:* $\int_0^\infty\tau^{a-1}e^{-c\tau}\,d\tau=\Gamma(a)/c^a$ với $a,c>0$.
    1. Hãy chứng minh $p(x)$ suy giảm theo cỡ $|x|^{-(\nu+1)}$, từ đó $\mathbb{E}|X-\mu|^k$ chỉ hữu hạn khi $k<\nu$. Trường hợp $\nu=1$ ứng với phân phối nào trong :numref:`sec_mdl-random_variables`?
    1. Hãy chứng minh $\textrm{Var}(X)=\nu/(\nu-2)$ với $\nu>2$ bằng luật phương sai toàn phần,

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\tau)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\tau]\bigr).
       $$

    1. [code] Hãy rút $10^5$ mẫu cho $\nu=3$ và $\mu=0$ theo quy trình hỗn hợp (rút $\tau$ trước, rồi rút $X$), sau đó so sánh tỷ lệ mẫu có $|X|>3$ với mức $0.0027$ của phân phối Gauss. Tiếp theo, hãy rút $10^4$ trung bình mẫu, mỗi trung bình tính trên 20 mẫu rút, rồi so sánh độ lệch chuẩn của chúng với $\sqrt{3/20}$.
   :exlabel:`ex_mdl-distributions-student-t`

<!--en:7be2d800-->
1. **Hai nhân tử của cùng một ma trận hiệp phương sai.** ● Cho $\boldsymbol\Sigma=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$.
    1. Hãy tính tay nhân tử Cholesky $\mathbf L$ và nhân tử riêng $\mathbf M=\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\sqrt{\gamma_2})$ từ các vector riêng và trị riêng đã tìm trong bài. Hãy kiểm tra $\mathbf L\mathbf L^\top=\mathbf M\mathbf M^\top=\boldsymbol\Sigma$.
    1. Hãy chứng minh rằng hai nhân tử khả nghịch bất kỳ thỏa mãn $\mathbf M_1\mathbf M_1^\top=\mathbf M_2\mathbf M_2^\top$ đều liên hệ qua $\mathbf M_2=\mathbf M_1\mathbf Q$ với $\mathbf Q$ là ma trận trực giao (*gợi ý:* đặt $\mathbf Q=\mathbf M_1^{-1}\mathbf M_2$). Phân phối của $\mathbf Q\mathbf z$ khi $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)$ là gì? Từ đó hãy kết luận $\boldsymbol\mu+\mathbf M_1\mathbf z$ và $\boldsymbol\mu+\mathbf M_2\mathbf z$ có cùng phân phối.
    1. *Làm trắng dữ liệu.* Hãy chứng minh $\mathbf z=\mathbf L^{-1}(\mathbf x-\boldsymbol\mu)$ có ma trận hiệp phương sai $\mathbf I$ khi $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$. Hãy giải thích vì sao việc tính $\mathbf z$ cho một vector $\mathbf x$ chỉ tốn khoảng $d^2$ phép toán khi đã biết $\mathbf L$, so với khoảng $d^3/3$ phép toán để tính $\mathbf L$.
    1. [code] Hãy lấy mẫu $10{,}000$ điểm bằng từng nhân tử, in ra hai ma trận hiệp phương sai thực nghiệm, làm trắng các mẫu Cholesky bằng phép giải hệ tam giác và in ma trận hiệp phương sai của kết quả thu được.
   :exlabel:`ex_mdl-distributions-two-factors`

<!--en:a7502904-->
1. **Chồng chập, làm thưa và thứ tự các thời điểm đến.** ● Các yêu cầu gửi tới máy chủ từ hai nguồn độc lập là các quá trình Poisson có tốc độ $\lambda_1$ và $\lambda_2$.
    1. Hãy chứng minh rằng dòng gộp chung là một quá trình Poisson có tốc độ $\lambda_1+\lambda_2$. Hãy dùng bức tranh chia lát thời gian, hoặc dùng định lý nhị thức để chứng minh tổng của hai số đếm độc lập $\mathrm{Poisson}(\lambda_1)$ và $\mathrm{Poisson}(\lambda_2)$ tuân theo $\mathrm{Poisson}(\lambda_1+\lambda_2)$.
    1. Mỗi yêu cầu của một quá trình có tốc độ $\lambda$ được ghi nhật ký độc lập với xác suất $q$. Hãy chứng minh các yêu cầu được ghi nhật ký tạo thành một quá trình Poisson có tốc độ $q\lambda$: lấy điều kiện theo tổng số yêu cầu rồi tính tổng phân phối nhị thức theo phân phối Poisson. Với $\lambda=4$ mỗi phút và $q=\tfrac14$, xác suất để trong một phút không có yêu cầu nào được ghi nhật ký là bao nhiêu?
    1. Biết rằng có đúng $n$ sự kiện rơi vào đoạn $[0,t]$, hãy chứng minh các thời điểm xuất hiện của chúng có cùng phân phối với $n$ mẫu $U(0,t)$ độc lập được sắp thứ tự tăng dần. Hãy dùng bức tranh chia lát: mọi lát cắt đều có khả năng chứa sự kiện như nhau.
    1. [code] Hãy mô phỏng một quá trình có tốc độ $4$ trong $1{,}000$ phút bằng các khoảng trống mũ, làm thưa nó với $q=\tfrac14$, rồi kiểm tra rằng số đếm sau khi làm thưa mỗi phút có kỳ vọng và phương sai xấp xỉ $1$. Hãy thu thập vị trí thời gian trong phút của các sự kiện ở những phút có đúng ba sự kiện và kiểm tra rằng biểu đồ tần suất của chúng phẳng.
   :exlabel:`ex_mdl-distributions-poisson-process`

<!--en:d9980e62-->
1. **Hiệp phương sai của phân phối đa thức.** ● Hãy viết vector số đếm đa thức dưới dạng $\mathbf x=\sum_{i=1}^n\mathbf e_{Y_i}$, tức tổng của $n$ vector one-hot độc lập với $P(Y_i=k)=p_k$.
    1. Hãy chứng minh $\mathbb{E}[\mathbf e_Y]=\mathbf p$ và $\textrm{Cov}(\mathbf e_Y)=\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$, từ đó suy ra $\mathbb{E}[\mathbf x]=n\mathbf p$ và $\textrm{Cov}(\mathbf x)=n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$. Hãy đọc trực tiếp $\textrm{Var}(x_k)=np_k(1-p_k)$ và $\textrm{Cov}(x_j,x_k)=-np_jp_k$ với $j\ne k$. Vì sao mọi hiệp phương sai chéo đều âm?
    1. Hãy chứng minh $\textrm{Cov}(\mathbf x)\mathbf 1=\mathbf 0$ và giải thích kết quả này dựa trên ràng buộc $\sum_kx_k=n$.
    1. Với 12 lần gieo một con xúc xắc cân bằng, hãy tính $\textrm{Var}(x_k)$, $\textrm{Cov}(x_j,x_k)$ và hệ số tương quan giữa hai số đếm.
    1. Hãy chứng minh riêng $x_k$ tuân theo $\mathrm{Binomial}(n,p_k)$ bằng cách gộp $K-1$ lớp còn lại thành một nhóm duy nhất.
   :exlabel:`ex_mdl-distributions-multinomial-covariance`

<!--en:8086baee-->
[Thảo luận](https://d2l.discourse.group/t/417)

<!--en:b338af67-->
[Thảo luận](https://d2l.discourse.group/t/1098)

<!--en:be82cb5b-->
[Thảo luận](https://d2l.discourse.group/t/1099)

<!--en:be82cb5b-2-->
[Thảo luận](https://d2l.discourse.group/t/1099)

<!--en:2f695721-->
Các phân phối xác suất thông dụng: từ một lần tung đồng xu đến phân phối Gauss đa biến<br>**Bernoulli và nhị thức · Poisson và mũ · hạng mục và softmax · Gauss và CLT · Laplace · Gauss đa biến và lấy điều kiện**

<!--en:9b8b90e5-->
::: {.slide title="Mọi hàm mất mát huấn luyện đều là một phân phối xác suất"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:be0e89da-->
- **Mất mát = âm log hợp lý:** Mọi mạng dự đoán đều ngầm chọn một phân phối $p(y \mid \hat{y})$ cho mục tiêu của nó và cực tiểu hóa $-\log p(y \mid \hat{y})$.

<!--en:a8f5d9d7-->
- **Bốn cặp ghép kinh điển:** Bernoulli $\to$ entropy chéo nhị phân; hạng mục $\to$ entropy chéo đa lớp; Gauss $\to$ sai số bình phương ($L_2$); Laplace $\to$ sai số tuyệt đối ($L_1$).

<!--en:a83a377c-->
- **Vượt ra ngoài dự đoán điểm:** Đặc tả sai phương sai (ví dụ dùng Poisson cho số đếm bùng phát theo cụm) khiến các khoảng tin cậy trở nên quá tự tin một cách nguy hiểm.

<!--en:9ffb2dc0-->
::: {.slide title="Một lần tung đồng xu sinh ra toàn bộ cây phả hệ"}

<!--en:fd45406e-->
[Dòng dõi sinh thành]{.kicker}

<!--en:a7d556f8-->
- Mọi phân phối trong mục này đều được dựng từ một lần tung đồng xu $\mathrm{Bernoulli}(p)$ duy nhất:
  - **Tổng hữu hạn của $n$ lần tung:** $\mathrm{Binomial}(n, p)$.
  - **Giới hạn sự kiện hiếm ($n \to \infty, np \to \lambda$):** $\mathrm{Poisson}(\lambda)$.
  - **Thời gian chờ trong dòng Poisson:** $\mathrm{Exp}(\lambda)$ (lần đến thứ $1$) và $\mathrm{Gamma}(k, \lambda)$ (lần đến thứ $k$).
  - **Dấu ngẫu nhiên $\times$ biến mũ:** $\mathrm{Laplace}(\mu, b)$.
  - **Tổng chuẩn hóa ($n \to \infty$):** $\mathcal{N}(\mu, \sigma^2)$ (CLT) và vector tương quan $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$.

<!--en:cba8f502-->
::: {.slide title="Bốn phân phối rời rạc trên các ví dụ xuyên suốt"}

<!--en:b03fd427-->
[Hàm khối xác suất rời rạc]{.kicker}

<!--en:1a809f7e-->
- Một hàm khối xác suất rời rạc gán khối lượng $P(X = k) \ge 0$ cho các kết quả đếm được với $\sum_k P(X = k) = 1$:
  1. **$\mathrm{Bernoulli}(9/13)$:** Một lần tung khớp với tần suất thực nghiệm của đồng xu ($0.692$ so với $0.308$).
  2. **$\mathrm{Binomial}(13, 1/2)$:** Số mặt ngửa trong $13$ lần tung cân bằng, đạt đỉnh tại $6$ và $7$ ($\mu = 6.5$).
  3. **$\mathrm{Poisson}(4)$:** Số yêu cầu tới máy chủ web mỗi phút ở tốc độ $\lambda = 4$, không bị chặn trên $\{0, 1, 2, \dots\}$.
  4. **$\mathrm{Categorical}(\mathbf{p})$:** Phân phối softmax bốn lớp từ các logit $\mathbf{z} = (2, 1, 0.1, -1)$.

<!--en:cae9762b-->
::: {.slide title="Phân phối Bernoulli: một phép thử nhị phân"}

<!--en:de672da8-->
[Kết quả 0/1 đơn lẻ]{.kicker}

<!--en:8c815701-->
- **Các mômen qua $X^2 = X$:** $\mathbb{E}[X] = p$ và $\mathrm{Var}(X) = \mathbb{E}[X^2] - p^2 = p(1 - p)$.

<!--en:a3f3d9ce-->
- **Parabol phương sai:** $\mathrm{Var}(X) = p(1-p)$ triệt tiêu tại $p \in \{0, 1\}$ và đạt đỉnh **$1/4 = 0.25$** với đồng xu cân bằng ($p = 1/2$), so với $0.213$ tại $p = 9/13$.

<!--en:2abed7fc-->
::: {.slide title="Phân phối nhị thức: đếm số mặt ngửa trong n lần tung"}

<!--en:bfc2813e-->
[Tổng các phép thử Bernoulli độc lập]{.kicker}

<!--en:6c7af69d-->
- **Cấu trúc tổ hợp:** Có $\binom{n}{k}$ thứ tự phân biệt gồm $k$ mặt ngửa và $n-k$ mặt sấp, mỗi thứ tự có xác suất $p^k(1-p)^{n-k}$.

<!--en:10f63352-->
- **Các mômen từ $X = \sum_{i=1}^n X_i$:** $\mathbb{E}[X] = np$ và nhờ tính độc lập, $\mathrm{Var}(X) = np(1 - p)$ (nếu cả $13$ lần tung chỉ sao chép một lần tung cân bằng thì phương sai sẽ nhảy vọt $13\times$ từ $3.25$ lên $42.25$).

<!--en:ea1cb172-->
::: {.slide title="Tính xác suất nhị thức không dùng giai thừa qua tỷ số"}

<!--en:bca767b1-->
[Ổn định số và tính đơn đỉnh]{.kicker}

<!--en:ff27ced0-->
Tính $n!$ làm tràn số thực dấu phẩy động 64-bit khi $n > 170$. Lấy tỷ số giữa hai xác suất liên tiếp giúp triệt tiêu mọi giai thừa:

<!--en:f88bc5b9-->
- **Ý nghĩa tổ hợp và đỉnh:** Từ $k$ mặt ngửa, bất kỳ mặt sấp nào trong $n - k$ mặt sấp đều có thể lật thành mặt ngửa theo $k + 1$ cách tương đương; tỷ số lớn hơn $1$ khi và chỉ khi $k + 1 < (n + 1)p$, chứng tỏ phân phối nhị thức tăng lên tới một đỉnh duy nhất gần $np$.

<!--en:5b7de97d-->
::: {.slide title="Tính xác suất nhị thức không dùng giai thừa qua tỷ số (tiếp)"}

<!--en:bca767b1-2-->
[Ổn định số và tính đơn đỉnh]{.kicker}

<!--en:11435805-->
::: {.slide title="Quy luật sự kiện hiếm: từ nhị thức đến Poisson"}

<!--en:3d389bf4-->
[Số đếm không bị chặn trong thời gian liên tục]{.kicker}

<!--en:695c476e-->
- **Chia lát thời gian liên tục:** Chia một phút thành $n$ khe nhỏ có xác suất xuất hiện $p_n = \lambda/n$; khi $n \to \infty$, ta có $(1 - \lambda/n)^n \to e^{-\lambda}$ và $\binom{n}{k}n^{-k} \to 1/k!$.

<!--en:8b94319b-->
- **Kỳ vọng bằng phương sai:** Với $X \sim \mathrm{Poisson}(\lambda)$, ta có $\mathbb{E}[X] = \mathrm{Var}(X) = \lambda$.

<!--en:cb872ee5-->
::: {.slide title="Hội tụ về giới hạn Poisson và hiện tượng quá phân tán"}

<!--en:557274fa-->
[Tốc độ xấp xỉ và chẩn đoán mô hình]{.kicker}

<!--en:c4d45977-->
- **Tốc độ hội tụ:** Khoảng cách biến thiên toàn phần $\frac{1}{2}\sum_k |P_{\mathrm{Bin}}(k) - P_{\mathrm{Poi}}(k)|$ giảm theo cỡ $O(1/n)$ ($0.056$ tại $n=20$ $\to$ $0.010$ tại $n=100$ $\to$ $0.001$ tại $n=1000$).

<!--en:781a7b13-->
- **Lưu lượng máy chủ tại $\lambda = 4\text{ req/min}$:**
  - Phút im ắng: $P(X = 0) = e^{-4} \approx 0.0183$.
  - Số đếm tại đỉnh: $P(X = 4) = \frac{4^4}{4!}e^{-4} \approx 0.195$.
  - Đợt tăng vọt ($\ge 10$): $P(X \ge 10) \approx 0.008$.

<!--en:45b7e73b-->
- **Chẩn đoán quá phân tán:** Nếu phương sai thực nghiệm của số đếm vượt xa kỳ vọng ($\mathrm{Var} \gg \mathbb{E}$), tốc độ đến đang biến động hoặc tụ cụm (hãy dùng hỗn hợp Gamma–Poisson / nhị thức âm để thay thế).

<!--en:3e8061e0-->
::: {.slide title="Phân phối hạng mục, softmax và đa thức"}

<!--en:3b9f66dc-->
[Nhãn đa lớp và số đếm token]{.kicker}

<!--en:475605e7-->
Bộ phân loại $K$ lớp hoặc mô hình ngôn ngữ tổng quát hóa đồng xu Bernoulli sang $K$ kết quả:

<!--en:a13991bc-->
- **Hạng mục và softmax ($n = 1$ lần rút):** Ánh xạ các logit không ràng buộc $\mathbf{z} \in \mathbb{R}^K$ sang các xác suất $P(X = k) = p_k$:
  $$p_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad -\log P(\mathbf{y}) = -\sum_{k=1}^K y_k \log p_k$$

<!--en:7b1f2f5f-->
- **Đều rời rạc ($\mathrm{Unif}\{1, \dots, n\}$):** $p_k = 1/n$ có kỳ vọng $\frac{n+1}{2}$ và phương sai $\frac{n^2 - 1}{12}$ ($3.5$ và $\frac{35}{12}$ đối với xúc xắc).

<!--en:9ac16832-->
- **Đa thức ($n$ lần rút độc lập):** Vector kiểm đếm $\mathbf{x} = (x_1, \dots, x_K)$ với $\sum_k x_k = n$ có hàm khối xác suất $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$, kỳ vọng $n\mathbf{p}$ và hiệp phương sai $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$ (các phần tử ngoài đường chéo $-np_j p_k < 0$).

<!--en:b6cea9aa-->
Tính softmax trên các logit $\mathbf{z} = (2, 1, 0.1, -1)$ và kiểm chứng tần suất qua $10{,}000$ lần rút:

<!--en:fa812af6-->
::: {.slide title="Quá trình Poisson và thời gian chờ theo phân phối mũ"}

<!--en:750d1371-->
[Số đếm trong cửa sổ so với khoảng trống giữa các lần đến]{.kicker}

<!--en:a9f0bcf8-->
- Trong một **quá trình Poisson** thời gian liên tục có tốc độ $\lambda$, số đếm trong bất kỳ cửa sổ độ dài $t$ nào là $N(t) \sim \mathrm{Poisson}(\lambda t)$.

<!--en:5d6b5cb8-->
- **Tính đối ngẫu cơ bản:** Thời gian chờ $T$ cho tới yêu cầu đầu tiên vượt quá $t$ *khi và chỉ khi* không có yêu cầu nào tới trong đoạn $[0, t]$:
  $$P(T > t) = P\bigl(N(t) = 0\bigr) = e^{-\lambda t}, \quad t \ge 0$$

<!--en:bfa4e218-->
- Lấy đạo hàm $F(t) = 1 - e^{-\lambda t}$ thu được **phân phối mũ** $T \sim \mathrm{Exp}(\lambda)$:
  $$p(t) = \lambda e^{-\lambda t} \quad (t \ge 0), \qquad \mathbb{E}[T] = \frac{1}{\lambda}, \qquad \mathrm{Var}(T) = \frac{1}{\lambda^2}$$

<!--en:d5e3c356-->
- Tại $\lambda = 4\text{/min}$: thời gian chờ trung bình là $15\text{ s}$, trong khi trung vị thời gian chờ $F^{-1}(0.5) = \frac{\log 2}{\lambda}$ là $10.4\text{ s}$.

<!--en:1ac8de18-->
::: {.slide title="Tính không nhớ, thời gian chờ Gamma và lấy mẫu"}

<!--en:cf2d394f-->
[Kiểm chứng dòng sự kiện thời gian liên tục]{.kicker}

<!--en:456df775-->
- **Tính không nhớ:** Thời gian đã chờ $s$ không mang lại chút thông tin nào về thời gian chờ còn lại $t$:
  $$P(T > s + t \mid T > s) = \frac{P(T > s + t)}{P(T > s)} = \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}} = e^{-\lambda t} = P(T > t)$$

<!--en:16ff41d5-->
- **Thời điểm lần đến thứ $k$ ($T_k \sim \mathrm{Gamma}(k, \lambda)$):** Vì $T_k > t \iff N(t) \le k - 1$, lấy đạo hàm $\sum_{j=0}^{k-1} e^{-\lambda t}\frac{(\lambda t)^j}{j!}$ rút gọn kiểu ống nhòm về **mật độ Gamma** $p(t) = \frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$ với kỳ vọng $\frac{\alpha}{\beta}$ và phương sai $\frac{\alpha}{\beta^2}$.

<!--en:b7421a70-->
- **Lấy mẫu biến đổi ngược ($T = -\log(1 - U)/\lambda$):** Viết $1 - U$ thay cho $U \in [0, 1)$ giúp tránh $-\log(0) = \infty$:

<!--en:19f004aa-->
::: {.slide title="Phân phối đều liên tục"}

<!--en:27d66424-->
[Mật độ hằng số và các mômen]{.kicker}

<!--en:25a1fdc5-->
- **Tính phương sai bằng quy tâm:** Dịch đoạn $[a, b]$ về $[-c, c]$ với $c = (b-a)/2$ cho ta $\mathrm{Var}(X) = \int_{-c}^c \frac{y^2}{2c}\,dy = \frac{c^2}{3} = \frac{(b-a)^2}{12}$.

<!--en:45814418-->
- **Các mốc chuẩn quan trọng:** $U(0, 1)$ có phương sai $1/12$; $U(-\sqrt{3}, \sqrt{3})$ có kỳ vọng $0$ và phương sai đơn vị bằng $1$.

<!--en:29240674-->
::: {.slide title="Từ tỷ số nhị thức đến parabol Gauss"}

<!--en:6de538bf-->
[Suy dẫn de Moivre–Laplace]{.kicker}

<!--en:74154de4-->
Phân phối $\mathrm{Binomial}(n, p)$ có hình dáng ra sao quanh kỳ vọng $np$? Đặt $q = 1 - p$, đo số đếm $k = np + x$ qua độ lệch $x$ so với kỳ vọng, rồi lấy logarit của tỷ số liên tiếp bằng xấp xỉ $\log(1 + \epsilon) \approx \epsilon$:

<!--en:35623e71-->
- **Độ dốc tuyến tính $\implies$ log xác suất dạng parabol:** Vì mỗi bước đơn vị theo $x$ làm $\log P$ thay đổi $-\frac{x}{npq}$, cộng dồn các bước sẽ tích phân thành parabol $\log P(X = np + x) \approx C - \frac{x^2}{2npq}$, hay $P(X = np + x) \approx \frac{1}{\sqrt{2\pi npq}}e^{-x^2/(2npq)}$:

<!--en:a23c295f-->
::: {.slide title="Hằng số chuẩn hóa Gauss, mômen và mất mát bình phương"}

<!--en:3f337f25-->
[Thủ thuật tích phân trong tọa độ cực]{.kicker}

<!--en:8e47c401-->
Để chuẩn hóa mật độ chuẩn tắc $\phi(y) = \frac{1}{\sqrt{2\pi}}e^{-y^2/2}$, ta tính $I = \int_{-\infty}^\infty e^{-x^2/2}\,dx$ bằng cách bình phương thành tích phân 2D rồi chuyển sang tọa độ cực $(x, y) = (r\cos\theta, r\sin\theta)$ với $dx\,dy = r\,dr\,d\theta$:

<!--en:44758ccc-->
- **Phương sai đơn vị bằng tích phân từng phần ($u = x, dv = xe^{-x^2/2}dx$):**
  $$\int_{-\infty}^{\infty} x^2 \phi(x)\,dx = \frac{1}{\sqrt{2\pi}}\left(\bigl[-xe^{-x^2/2}\bigr]_{-\infty}^{\infty} + \int_{-\infty}^{\infty} e^{-x^2/2}\,dx\right) = 0 + 1 = 1$$

<!--en:35df7c38-->
- **Phân phối Gauss tổng quát $X = \mu + \sigma Y \sim \mathcal{N}(\mu, \sigma^2)$:** Phép đổi biến cho $p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$, có âm log hợp lý $-\log p(y \mid \hat{y}) = \frac{(y - \hat{y})^2}{2\sigma^2} + \frac{1}{2}\log(2\pi\sigma^2)$ chính là **mất mát sai số bình phương**.

<!--en:2b65336f-->
::: {.slide title="Định lý giới hạn trung tâm trong thực tiễn"}

<!--en:bc50bf4c-->
[Hội tụ phổ quát của các tổng chuẩn hóa]{.kicker}

<!--en:fe29a608-->
- **Định lý giới hạn trung tâm (CLT):** Với *mọi* dãy biến độc lập cùng phân phối $X_1, X_2, \dots$ có kỳ vọng $\mu$ và phương sai hữu hạn $0 < \sigma^2 < \infty$, tổng chuẩn hóa từ $S_n = \sum_{i=1}^n X_i$ hội tụ theo phân phối về $\mathcal{N}(0, 1)$:
  $$\lim_{n \to \infty} P\!\left(\frac{S_n - n\mu}{\sigma\sqrt{n}} \le y\right) = \Phi(y) = \int_{-\infty}^y \phi(u)\,du$$

<!--en:cd32a8f3-->
- **Quan sát biến đều hóa thành Gauss:** Một biến $U(0, 1)$ đơn lẻ ($n=1$) có dạng hình hộp phẳng; $n=2$ cho hình tam giác; đến $n=8$ và $n=32$, tổng chuẩn hóa đã không thể phân biệt bằng mắt thường với $\phi(y)$.

<!--en:5fb95017-->
- **Vì sao bắt buộc phải có phương sai hữu hạn:** Các mẫu rút từ phân phối Cauchy ($\sigma^2 = \infty$) không bao giờ hội tụ khi lấy trung bình.

<!--en:8d930244-->
::: {.slide title="Phân phối Laplace, mất mát L1 và đuôi nặng"}

<!--en:c946b0c7-->
[Dấu ngẫu nhiên nhân với biến mũ]{.kicker}

<!--en:4cce817e-->
- **Cách dựng:** Nhân một dấu cân bằng độc lập $S \in \{\pm 1\}$ với biến mũ $E \sim \mathrm{Exp}(1/b)$ rồi tịnh tiến thêm $\mu$ để thu được $X = \mu + SE \sim \mathrm{Laplace}(\mu, b)$:
  $$p(x) = \frac{1}{2b}\exp\!\left(-\frac{|x - \mu|}{b}\right)$$

<!--en:ec09f75f-->
- **Các mômen từ $X = \mu + SE$:** Vì $S^2 = 1$ và $\mathbb{E}[S] = 0$, ta có $\mathbb{E}[X] = \mu$ và $\mathrm{Var}(X) = \mathbb{E}[E^2] = 2b^2$.

<!--en:f5c419c5-->
- **Vai trò trong học sâu:**
  - Âm log mật độ là **mất mát $L_1$ / MAE** $|y - \hat{y}|/b$ (đạt cực tiểu tại trung vị mẫu bền vững trước ngoại lai).
  - Khi làm tiên nghiệm cho trọng số, nó tạo ra **điều chuẩn $\ell_1$ LASSO** $\|\mathbf{w}\|_1$.

<!--en:9c7f896b-->
::: {.slide title="Mô phỏng khối lượng đuôi Laplace so với Gauss"}

<!--en:a7c77eb4-->
[Xác suất ngoài ngưỡng 3σ lớn gấp năm lần]{.kicker}

<!--en:bfbc0379-->
Khi khớp phương sai $\sigma^2 = 2b^2$, đuôi Laplace suy giảm theo $e^{-|x|/\sigma \cdot \sqrt{2}}$ thay vì $e^{-x^2/(2\sigma^2)}$, đặt $P(|X - \mu| > 3\sigma) = e^{-3\sqrt{2}} \approx 1.43\%$ ra ngoài ngưỡng $3\sigma$ so với $0.27\%$ của phân phối Gauss (nặng hơn $5.3\times$):

<!--en:9164cba8-->
**Vì sao mất mát bình phương nhạy cảm với ngoại lai:** Trên một điểm ngoại lai $10\sigma$, âm log hợp lý Gauss chịu phạt $\frac{1}{2}(10)^2 = 50$, trong khi âm log hợp lý Laplace chỉ chịu $10\sqrt{2} \approx 14.1$ với gradient hằng số bị chặn $\pm 1/b$.

<!--en:44c3b3bf-->
::: {.slide title="Phân phối Gauss đa biến và elipxôit riêng"}

<!--en:ecbd6f93-->
[Hình học của các vector ngẫu nhiên tương quan]{.kicker}

<!--en:be38eb99-->
- Một vector $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ trong $\mathbb{R}^d$ với ma trận hiệp phương sai đối xứng xác định dương $\boldsymbol{\Sigma} \succ \mathbf{0}$ có hàm mật độ:
  $$p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)$$

<!--en:b106d2f5-->
- **Chéo hóa phổ:** Viết $\boldsymbol{\Sigma} = \mathbf{V}\mathrm{diag}(\gamma_1, \dots, \gamma_d)\mathbf{V}^\top$ và quay sang hệ tọa độ $\mathbf{u} = \mathbf{V}^\top(\mathbf{x} - \boldsymbol{\mu})$ sẽ tách số mũ thành các phân phối Gauss 1D độc lập:
  $$(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu}) = \sum_{i=1}^d \frac{u_i^2}{\gamma_i}$$

<!--en:32141a56-->
- **Ví dụ xuyên suốt với $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$:** Các vector riêng $\mathbf{v}_{1,2} = \frac{1}{\sqrt{2}}(1, \pm 1)^\top$ có các trị riêng $\gamma_1 = 3, \gamma_2 = 1$ (đường elip nghiêng $45^\circ$ với tỷ lệ bán trục $\propto \sqrt{3} : 1$).

<!--en:a6967033-->
::: {.slide title="Ánh xạ tuyến tính và tái tham số hóa Cholesky"}

<!--en:35e909a0-->
[Tính đóng affine và lấy mẫu các vector tương quan]{.kicker}

<!--en:8194fac0-->
**Mệnh đề (tính đóng affine):** Nếu $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ trong $\mathbb{R}^d$ và $\mathbf{A} \in \mathbb{R}^{m \times d}$ có hạng hàng đầy đủ $m \le d$, thì

<!--en:b9c84239-->
- **Lấy mẫu qua phân tích Cholesky ($\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$):** Rút nhiễu chuẩn tắc $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ rồi đặt $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$, trong đó $\mathbf{L}$ là ma trận tam giác dưới ($\mathbf{L}\mathbf{I}\mathbf{L}^\top = \boldsymbol{\Sigma}$). Với $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$, ta có $\mathbf{L} = \begin{pmatrix}\sqrt{2} & 0 \\ 1/\sqrt{2} & \sqrt{3/2}\end{pmatrix}$.

<!--en:b91e9ff2-->
- **Thủ thuật tái tham số hóa VAE:** Vì $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$ khả vi theo $\boldsymbol{\mu}$ và $\mathbf{L}$ khi cố định $\mathbf{z}$, gradient lan truyền ngược mượt mà qua các tầng Gauss ngẫu nhiên.

<!--en:5ee5b552-->
::: {.slide title="Lấy điều kiện trên phân phối Gauss chính là hồi quy tuyến tính"}

<!--en:119817a3-->
[Thủ thuật phần dư trực giao và phần bù Schur]{.kicker}

<!--en:c90005d8-->
Phân hoạch $\mathbf{x} = (\mathbf{x}_1, \mathbf{x}_2)$ với kỳ vọng $(\boldsymbol{\mu}_1, \boldsymbol{\mu}_2)$ và ma trận hiệp phương sai khối $\boldsymbol{\Sigma} = \begin{pmatrix}\boldsymbol{\Sigma}_{11} & \boldsymbol{\Sigma}_{12} \\ \boldsymbol{\Sigma}_{21} & \boldsymbol{\Sigma}_{22}\end{pmatrix}$. Chọn ma trận hồi quy $\mathbf{B} = \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}$ để phần dư $\mathbf{r} = \mathbf{x}_1 - \mathbf{B}\mathbf{x}_2$ không tương quan với $\mathbf{x}_2$:

<!--en:c7847108-->
- Vì $\mathbf{x}_1 = \mathbf{r} + \mathbf{B}\mathbf{x}_2$ và $\mathbf{r} \perp \mathbf{x}_2$, lấy điều kiện theo $\mathbf{x}_2$ chỉ đơn thuần dịch chuyển $\mathbf{r}$ đi một lượng $\mathbf{B}\mathbf{x}_2$, cho $\mathbf{x}_1 \mid \mathbf{x}_2 \sim \mathcal{N}(\boldsymbol{\mu}_{1\mid 2}, \boldsymbol{\Sigma}_{1\mid 2})$:
  $$\boldsymbol{\mu}_{1\mid 2} = \boldsymbol{\mu}_1 + \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2), \qquad \boldsymbol{\Sigma}_{1\mid 2} = \boldsymbol{\Sigma}_{11} - \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}\boldsymbol{\Sigma}_{21}$$

<!--en:672eaee2-->
- **Ví dụ xuyên suốt ($x_2 = 2$, $B = 1/2$):** $x_1 \mid x_2 = 2 \sim \mathcal{N}\!\left(0 + \frac{1}{2}(2),\ 2 - \frac{1^2}{2}\right) = \mathcal{N}\!\left(1,\ \frac{3}{2}\right)$:

<!--en:2af70ca3-->
::: {.slide title="Kiểm tra khái niệm: thời gian chờ Poisson, CLT và lấy điều kiện"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:10d327ba-->
Hãy thử trực giác của bạn qua ba phép tính từ danh mục phân phối:

<!--en:7d8a7109-->
1. **Số đếm Poisson so với thời gian chờ mũ:** Các yêu cầu gửi tới theo tốc độ Poisson $\lambda = 4$ mỗi phút. Xác suất xảy ra một phút im ắng ($0$ yêu cầu) là bao nhiêu, và xác suất phải chờ hơn $30$ giây ($t = 0.5\text{ min}$) cho tới yêu cầu tiếp theo là bao nhiêu?

<!--en:77c42351-->
2. **Lấy điều kiện trên phân phối Gauss hai chiều:** Cho $(X_1, X_2)$ có phân phối đồng thời Gauss với kỳ vọng $\mathbf{0}$, phương sai đơn vị $\Sigma_{11} = \Sigma_{22} = 1$ và hệ số tương quan $\rho \in (-1, 1)$. Phân phối có điều kiện $X_1 \mid X_2 = x_2$ là gì?

<!--en:cb72c487-->
3. **Vì sao tính đồng thời Gauss quan trọng:** Nếu $Z \sim \mathcal{N}(0, 1)$ và $S \in \{\pm 1\}$ là dấu ngẫu nhiên cân bằng, cả $Z$ lẫn $Y = SZ$ đều có phân phối biên $\mathcal{N}(0, 1)$ với $\mathrm{Cov}(Y, Z) = 0$. Vì sao $Y \mid Z = 2$ lại không có phân phối $\mathcal{N}(0, 1)$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:276a51a7-->
1. $P(N(1) = 0) = \mathbf{e^{-4} \approx 0.0183}$. Việc chờ quá $t = 0.5\text{ min}$ chính là biến cố $N(0.5) = 0$, có xác suất $e^{-4(0.5)} = \mathbf{e^{-2} \approx 0.1353}$.

<!--en:396a46e8-->
2. Ở đây $B = \Sigma_{12}\Sigma_{22}^{-1} = \rho$, nên **$X_1 \mid X_2 = x_2 \sim \mathcal{N}(\rho x_2,\ 1 - \rho^2)$**. Lưu ý rằng phương sai có điều kiện $1 - \rho^2$ hoàn toàn không phụ thuộc vào giá trị quan sát $x_2$.

<!--en:2ab5d2ab-->
3. $(Y, Z)$ **không có phân phối đồng thời Gauss** (toàn bộ khối lượng xác suất nằm trên hai đường thẳng $y = \pm z$). Khi biết $Z = 2$, $Y$ chỉ có thể nhận giá trị $+2$ hoặc $-2$ với xác suất mỗi giá trị bằng $1/2$.

<!--en:67b33aaf-->
::: {.slide title="Tóm tắt: các phân phối xác suất rời rạc"}

<!--en:ef6e3502-->
[Các ý chính (phần I)]{.kicker}

<!--en:943ea4fc-->
| Phân phối | Hàm khối $P(X = k)$ | Kỳ vọng $\mathbb{E}[X]$ | Phương sai $\mathrm{Var}(X)$ | Vai trò trong học sâu và mô hình hóa |

<!--en:b9c61cb7-->
| **$\mathrm{Bernoulli}(p)$** | $p^x(1-p)^{1-x}$, $x \in \{0,1\}$ | $p$ | $p(1-p)$ | Phân loại nhị phân và entropy chéo nhị phân |

<!--en:48830141-->
| **$\mathrm{Binomial}(n, p)$** | $\binom{n}{k}p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | Số dự đoán đúng trên tập kiểm tra cỡ $n$ |

<!--en:336d67b6-->
| **$\mathrm{Poisson}(\lambda)$** | $\lambda^k e^{-\lambda}/k!$, $k \ge 0$ | $\lambda$ | $\lambda$ | Đếm sự kiện hiếm và hồi quy dữ liệu đếm |

<!--en:fd11187a-->
| **$\mathrm{Categorical}(\mathbf{p})$** | $p_k = e^{z_k}/\sum_j e^{z_j}$ | $\mathbf{p}$ (one-hot) | $\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ | Softmax đa lớp và dự đoán token trong LLM |

<!--en:6ef7d960-->
| **$\mathrm{Multinomial}(n, \mathbf{p})$** | $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$ | $n\mathbf{p}$ | $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$ | Biểu đồ túi từ và kiểm đếm số lượng theo lớp |

<!--en:6786601f-->
| **$\mathrm{Unif}\{1, \dots, n\}$** | $1/n$ | $\frac{n+1}{2}$ | $\frac{n^2 - 1}{12}$ | Đánh chỉ số minibatch ngẫu nhiên và xáo trộn dữ liệu |

<!--en:57f100db-->
::: {.slide title="Tóm tắt: các phân phối xác suất liên tục"}

<!--en:5327d7c2-->
[Các ý chính (phần II)]{.kicker}

<!--en:3025ad6c-->
| Phân phối | Hàm mật độ $p(x)$ | Kỳ vọng $\mathbb{E}[X]$ | Phương sai $\mathrm{Var}(X)$ | Vai trò trong học sâu và mô hình hóa |

<!--en:2e59a659-->
| **$\mathrm{Exp}(\lambda)$** | $\lambda e^{-\lambda t}$ ($t \ge 0$) | $1/\lambda$ | $1/\lambda^2$ | Thời gian chờ không nhớ giữa hai lần đến |

<!--en:812c730e-->
| **$\mathrm{Gamma}(\alpha, \beta)$** | $\frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$ ($t > 0$) | $\alpha/\beta$ | $\alpha/\beta^2$ | Tổng của $\alpha$ lần chờ; tiên nghiệm liên hợp cho tốc độ |

<!--en:3a1d254b-->
| **$\mathrm{Unif}(a, b)$** | $\frac{1}{b-a}$ trên $[a, b]$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ | Nguồn ngẫu nhiên cơ sở cho lấy mẫu biến đổi ngược |

<!--en:64f79db8-->
| **$\mathcal{N}(\mu, \sigma^2)$** | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | Giới hạn CLT, mất mát sai số bình phương và khởi tạo trọng số |

<!--en:b5df4e2b-->
| **$\mathrm{Laplace}(\mu, b)$** | $\frac{1}{2b}e^{-\|x-\mu\|/b}$ | $\mu$ | $2b^2$ | Mất mát bền vững $L_1$ / MAE và tính thưa $\ell_1$ LASSO |

<!--en:b93e8bfa-->
| **$\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$** | $(2\pi)^{-d/2}\|\boldsymbol{\Sigma}\|^{-1/2}e^{-\frac{1}{2}\|\mathbf{x}-\boldsymbol{\mu}\|_{\boldsymbol{\Sigma}^{-1}}^2}$ | $\boldsymbol{\mu}$ | $\boldsymbol{\Sigma}$ | Tái tham số hóa Cholesky trong VAE và lấy điều kiện GP |
