<!--en:55ea9050-->
# Bất đẳng thức tập trung

<!--en:007949ca-->
Mỗi khi báo cáo độ chính xác kiểm tra của một mô hình, chúng ta đang báo cáo một phép đo thực hiện trên mẫu hữu hạn. Trong :numref:`sec_mdl-statistics`, ta gắn thanh sai số $\pm1.96\,\hat\sigma/\sqrt n$ cho phép đo ấy bằng cách viện dẫn định lý giới hạn trung tâm. Xấp xỉ Gauss đó tiện lợi và thường sát thực tế, nhưng chỉ chính xác tuyệt đối ở giới hạn $n\to\infty$, đồng thời dựa vào việc thay thế trực tiếp độ lệch chuẩn ước lượng $\hat\sigma$. Trước đó nữa, trong :numref:`sec_mdl-random_variables`, ta đã gặp một cận đúng không cần xấp xỉ tại mọi $n$ hữu hạn là bất đẳng thức Chebyshev, song cận ấy lại lỏng một cách đáng thất vọng. Điều này đặt ra câu hỏi tự nhiên: lỗi trên tập kiểm tra có thể đi chệch khỏi giá trị thật bao xa nếu ta đòi hỏi một đảm bảo có hiệu lực ngay tại cỡ mẫu đang có trong tay, và vẫn giữ được tính hữu dụng ngay cả khi ta yêu cầu xác suất sai sót gần như bằng không?

<!--en:f30d535d-->
Để thấy rõ khoảng cách bằng con số cụ thể, hãy xét một bộ phân loại đoán sai 830 mẫu trên 10 000 ảnh kiểm tra, ứng với tỷ lệ lỗi quan sát được là 8.3%. Bất đẳng thức Chebyshev chặn xác suất để trung bình của $n$ lần rút độc lập lệch khỏi kỳ vọng từ $t$ trở lên bằng $\sigma^2/(nt^2)$. Vì kết quả nhị phân 0/1 có phương sai tối đa $\sigma^2\leq\tfrac14$, Chebyshev bảo đảm lỗi thật nằm trong khoảng $\pm2.2\%$ quanh 8.3% với độ tin cậy 95%. Khoảng này đã rộng hơn khoảng Gauss, và tệ hơn nữa là sụp đổ hoàn toàn khi ta đòi độ tin cậy cao: nếu yêu cầu một đảm bảo chỉ sai một phần triệu số lần, Chebyshev trả lời $\pm500\%$, một con số hoàn toàn vô nghĩa. Thế nhưng xác suất thật sự để trung bình các kết quả 0/1 đi lệch xa khỏi kỳ vọng lại suy giảm *theo hàm mũ* theo $n$ chứ không giảm theo $1/n$. Một cận nắm bắt được sự suy giảm hàm mũ này trả lời $\pm1.4\%$ ở độ tin cậy 95% và chỉ $\pm2.7\%$ ở mức sai một phần triệu.

<!--en:5d0fd0fb-->
Thủ thuật cốt lõi đứng sau những cận sắc bén này đơn giản đến bất ngờ: áp dụng bất đẳng thức Markov không phải lên bản thân trung bình cộng, mà lên hàm mũ của nó – phép biến đổi chuyển tổng các số hạng độc lập thành tích. Sergei Bernstein đã phát triển các cận dạng này vào thập niên 1920, Herman Chernoff dùng phương pháp đó năm 1952 để đo tốc độ hội tụ độ tin cậy của kiểm định thống kê, và Wassily Hoeffding vào năm 1963 đưa ra dạng gọn đẹp được dùng khắp học máy ngày nay :cite:`Hoeffding.1963`.

<!--en:032028a3-->
Vì sao người làm thực hành lại cần một đảm bảo chỉ sai một phần triệu? Trong thực tế, hiếm khi ta chỉ đánh giá một mô hình duy nhất: thuật toán học so sánh rất nhiều ứng viên rồi giữ lại ứng viên tốt nhất. Muốn bảo đảm *không một ứng viên nào* trông tốt đẹp chỉ nhờ ăn may, ta phải ép xác suất thất bại trên từng ứng viên xuống cực nhỏ, và chỉ phần đuôi co rút theo hàm mũ mới giúp chi phí cỡ mẫu nằm trong tầm thực tế – chủ đề sẽ được phát triển trọn vẹn trong :numref:`sec_mdl-generalization-bounds`. Trong mục này, trước hết ta dùng các cận đuôi hàm mũ để tính cỡ tập kiểm tra cần thiết cho độ chính xác mong muốn. Tiếp đó ta áp dụng đúng bộ công cụ ấy lên các tọa độ của một vector ngẫu nhiên trong $\mathbb{R}^d$, làm hé lộ hai sự thật hình học đáng kinh ngạc: một vector Gauss chuẩn tắc trong $\mathbb{R}^{784}$ hầu như luôn có độ dài lệch không quá vài phần trăm quanh 28, và hai hướng ngẫu nhiên độc lập gần như trực giao với nhau. Cả hai tính chất đều đặt nền móng cho khởi tạo mạng nơ-ron và không gian vector embedding nhiều chiều.

<!--en:a6ba4e13-->
Ba kết quả trong mục này rất đáng ghi nhớ thuộc lòng: phương pháp Chernoff :eqref:`eq_mdl-chernoff`, khoảng tin cậy Hoeffding :eqref:`eq_mdl-hoeffding-interval` và hiện tượng tập trung của chuẩn Euclid :eqref:`eq_mdl-norm-concentration`.

<!--en:b33a5b84-->
## Cận đuôi hàm mũ

<!--en:807af3c1-->
Khoảng tin cậy Gauss hẹp là nhờ đuôi phân phối Gauss suy giảm nhanh theo $e^{-z^2/2}$, một tốc độ kế thừa từ định lý giới hạn trung tâm và do đó chỉ được bảo đảm ở giới hạn $n$ lớn. Ta muốn có cùng tốc độ suy giảm nhanh ấy đi kèm một đảm bảo nghiệm đúng tại mọi cỡ mẫu hữu hạn. Trước khi dựng cận như thế, hãy xem bất đẳng thức Chebyshev hụt hơi so với thực tế tới mức nào.

<!--en:7e9d791b-->
### Tốc độ suy giảm của Chebyshev

<!--en:5218419a-->
Cận Chebyshev đơn giản là bất đẳng thức Markov (:numref:`sec_mdl-random_variables`) áp dụng cho bình phương độ lệch. Xét trung bình mẫu $\bar X$ của $n$ lần rút độc lập, mỗi biến có kỳ vọng $\mu$ và phương sai hữu hạn $\sigma^2$. Vì kỳ vọng bình phương độ lệch là $\mathbb{E}[(\bar X-\mu)^2]=\textrm{Var}(\bar
X)=\sigma^2/n$, bất đẳng thức Markov cho ngay

<!--en:cf6871db-->
Ở đây xác suất lệch quá ngưỡng chỉ co lại theo $1/n$. Muốn ép xác suất thất bại từ $1$ xuống $10^{-6}$ tại cùng ngưỡng lệch $t$ cố định, ta buộc phải tăng cỡ mẫu lên gấp một triệu lần.

<!--en:fa242b33-->
Xác suất lệch thật sự nhỏ tới mức nào? Bối cảnh đơn giản nhất mà ta tính chính xác được là đồng xu cân bằng. Gọi $\hat p$ là tỷ lệ mặt ngửa trong $n$ lần tung độc lập, và xét xác suất để $\hat p$ lệch khỏi $\tfrac12$ từ $t=0.1$ trở lên. Mỗi lần tung có phương sai $\tfrac14$, nên cận Chebyshev bằng $0.25/(0.01\,n)=25/n$. Xác suất chính xác là tổng các xác suất nhị thức, được tính trong miền log để ở $n=5{,}000$ không bị tràn dưới về 0.

<!--en:92f4ff83-->
Tại $n=1{,}000$, Chebyshev vẫn cho phép xảy ra sai lệch trong một trên bốn mươi thí nghiệm. Trước khi đọc bảng kết quả, hãy thử đoán xem thực tế biến cố ấy hiếm gặp đến mức nào.

<!--en:8384497e-->
Tại $n=10$, xác suất đuôi chính xác bằng $0.75$ trong khi cận trên $2.5$ hoàn toàn tầm thường. Tại $n=100$, cận giảm xuống $0.25$, lớn gấp khoảng bốn lần con số thật $0.057$. Vượt qua mốc đó, hai đường rẽ xa nhau chóng mặt. Tại $n=1{,}000$, đuôi chính xác chỉ còn $2.7\times10^{-10}$ trong khi Chebyshev vẫn cho phép $0.025$, lớn hơn tám bậc độ lớn; tới $n=5{,}000$, khoảng cách đã nới rộng thành bốn mươi hai bậc độ lớn. Mỗi khi nhân $n$ lên mười lần, cận Chebyshev chỉ chia cho mười, trong khi đuôi thật gọt bớt một số lượng cố định chữ số thập phân sau mỗi một trăm lần tung: trên thang logarit, nó lao thẳng xuống theo một đường thẳng.

<!--en:6a2cf2c9-->
Đáng tiếc là không thể làm chặt thêm cận Chebyshev nếu không giả thiết thêm về phân phối. Như đã thấy trong :numref:`sec_mdl-random_variables`, bất đẳng thức đạt dấu bằng đối với một phân phối tập trung trên ba điểm, nên không cận nào chỉ dựa vào kỳ vọng và phương sai có thể cải thiện được nó trong trường hợp tổng quát. Tuy nhiên, phép tung đồng xu mang nhiều cấu trúc hơn hẳn hai mômen hữu hạn: giá trị của nó bị chặn, kéo theo toàn bộ các mômen bậc cao cũng đều nhỏ. Để khai thác đồng thời tất cả các mômen, ta tìm đến hàm sinh mômen.

<!--en:964149b6-->
### Phương pháp Chernoff

<!--en:759d4665-->
Để thấy cách huy động các mômen bậc cao, hãy nhìn vào điểm chung giữa bất đẳng thức Markov và Chebyshev. Giả sử hàm $g$ ở khắp nơi đều nằm phía trên hàm chỉ báo $\mathbf 1\{x\geq t\}$, gọi là một *hàm trội* (majorant) của hàm chỉ báo. Lấy kỳ vọng hai vế cho ngay $P(X\geq t)=\mathbb{E}[\mathbf 1\{X\geq t\}]\leq\mathbb{E}[g(X)]$. Bất đẳng thức Markov chọn hàm trội tuyến tính $g(x)=x/t$ cho biến không âm $X$, còn Chebyshev chọn hàm trội bậc hai $g(x)=(x/t)^2$ (áp dụng lên độ lệch quy tâm $X-\mu$). Bây giờ hãy để ý rằng với mọi $\lambda>0$, hàm mũ $e^{\lambda(x-t)}$ cũng nằm phía trên hàm chỉ báo trên toàn bộ trục số thực. Phần (a) của :numref:`fig_mdl-conc-majorants` đặt cả ba hàm trội cạnh nhau đối với biến không âm $X$. Vì cận trên đơn giản là trung bình của $g(X)$, độ chặt của cận được quyết định bởi việc $g$ giữ được giá trị nhỏ đến mức nào tại vùng mà khối lượng xác suất của $X$ thực sự tập trung.

<!--en:187c8f2f-->
![Mỗi cận đuôi là kỳ vọng của một hàm nằm phía trên hàm chỉ báo. (a) Với ngưỡng $t=2$, hàm chỉ báo $\mathbf{1}\{x\geq t\}$ (màu đen) và ba hàm trội nằm trên nó: $x/t$ của Markov, $(x/t)^2$ của Chebyshev và $e^{\lambda(x-t)}$ của Chernoff với $\lambda=1.5$. Gò tô bóng đánh dấu vùng chứa khối lượng xác suất của $X$; mỗi cận là trung bình của hàm trội dưới khối lượng đó, và tăng $\lambda$ ép hàm mũ co nhỏ tại vùng này. (b) Số mũ Chernoff $-\lambda nt+n\lambda^2/8$ cho trung bình của $n=100$ đồng xu cân bằng tại $t=0.1$. Mọi $\lambda>0$ đều cho cận hợp lệ; cận chặt nhất nằm tại điểm cực tiểu $\lambda=4t$ của parabol, đạt giá trị $e^{-2}$.](../img/mdl-prob-conc-majorants.svg)

<!--en:f86ac4d1-->
Kỳ vọng của hàm mũ này có một tên gọi tiêu chuẩn. *Hàm sinh mômen* (moment generating function, MGF) của $X$ là $\mathbb{E}[e^{\lambda X}]$, xem như hàm theo biến $\lambda$ trên miền kỳ vọng hữu hạn. Với đồng xu cân bằng quy tâm quanh 0, $Z\in\{-\tfrac12,\tfrac12\}$, hàm này đơn giản là $\tfrac12(e^{\lambda/2}+e^{-\lambda/2})=\cosh(\lambda/2)$. MGF luôn hữu hạn với mọi $\lambda$ khi $X$ bị chặn, nhưng lại bằng vô cùng với mọi $\lambda>0$ khi đuôi bên phải chỉ giảm đa thức như biến Student-$t$; đối với những biến đuôi nặng như vậy, phương pháp hàm mũ dưới đây không áp dụng được.

<!--en:d407409d-->
Áp dụng bất đẳng thức Markov lên biến ngẫu nhiên không âm $e^{\lambda X}$ cho ra cận trên chỉ trong một dòng. Vì ánh xạ $x\mapsto e^{\lambda x}$ tăng ngặt khi $\lambda>0$, biến cố $\{X\geq t\}$ trùng khít với $\{e^{\lambda X}\geq e^{\lambda t}\}$, nên

<!--en:ac5d0580-->
Mỗi lựa chọn $\lambda>0$ đều mang lại một cận trên hợp lệ; lấy cận dưới đúng (infimum) đơn thuần là giữ lại cận chặt nhất. Công thức hai bước này chính là *phương pháp Chernoff*.

<!--en:e8e3cfd0-->
Còn có một lý do thứ hai mang tính quyết định không kém giải thích vì sao hàm mũ là hàm trội lý tưởng. Khi $S=X_1+\cdots+X_n$ là tổng của các biến ngẫu nhiên độc lập, $e^{\lambda S}=\prod_{i=1}^n e^{\lambda X_i}$ tách thành tích các nhân tử độc lập, mà kỳ vọng của tích các biến độc lập đúng bằng tích các kỳ vọng:

<!--en:fe91d47f-->
Như vậy hàm sinh mômen của một tổng nhân tử hóa thành tích các MGF của từng số hạng, khiến logarit của cận Chernoff tách thành tổng của $n$ mảnh và co giãn tuyến tính theo $n$. Không hàm trội đa thức nào có được đặc tính này: $\mathbb{E}[S^4]$ không hề tách thành tích các mômen bậc bốn. Phần việc duy nhất còn lại là chặn MGF của một số hạng đơn lẻ.

<!--en:f7e3524a-->
### Đồng xu cân bằng

<!--en:a275b2d1-->
Hãy giải trọn vẹn bài toán đồng xu cân bằng từ đầu tới cuối, bởi trường hợp đơn giản nhất này đã chứa đầy đủ mọi bước của phép chứng minh tổng quát. Một lần tung quy tâm $Z=X-\tfrac12$ nhận hai giá trị $\pm\tfrac12$ với xác suất bằng nhau, nên MGF của nó là $\mathbb{E}[e^{\lambda Z}]=\cosh(\lambda/2)$. So sánh từng số hạng trong chuỗi Taylor của $\cosh u$ và $e^{u^2/2}$ cho ta

<!--en:0f0b4527-->
bởi $(2k)!\geq2\cdot4\cdots(2k)=2^kk!$: chỉ riêng các thừa số chẵn của $(2k)!$ nhân nhau đã tạo thành $2^kk!$, còn mọi thừa số lẻ đều tối thiểu bằng $1$. Đặt $u=\lambda/2$, ta thấy một lần tung quy tâm đơn lẻ thỏa mãn $\mathbb{E}[e^{\lambda Z}]\leq e^{\lambda^2/8}$ với mọi $\lambda$. Để đối chiếu, biến Gauss $\mathcal N(0,\sigma^2)$ có $\mathbb{E}[e^{\lambda X}]=e^{\lambda^2\sigma^2/2}$ (tìm được bằng cách thêm bớt bình phương đủ dưới dấu tích phân), nghĩa là MGF của đồng xu quy tâm không bao giờ vượt quá MGF của biến Gauss có độ lệch chuẩn $\tfrac12$.

<!--en:45ee01a3-->
Bây giờ xét $n$ lần tung độc lập. Biến cố $\hat p-\tfrac12\geq t$ tương đương với $\sum_{i=1}^n Z_i\geq nt$, nên phương pháp Chernoff cùng quy tắc tách tích cho

<!--en:11afdb44-->
Số mũ là một parabol đơn giản theo $\lambda$. Phần (b) của :numref:`fig_mdl-conc-majorants` vẽ parabol này cho $n=100$ và $t=0.1$, khi biểu thức bằng $-10\lambda+12.5\lambda^2$. Mọi $\lambda>0$ đều cho cận hợp lệ, chẳng hạn $e^{-0.875}\approx0.42$ tại $\lambda=0.1$. Cận chặt nhất nằm ngay tại đỉnh parabol $\lambda=4t$, nơi số mũ rút gọn thành $-4nt^2+2nt^2=-2nt^2$. Nhờ tính đối xứng, nhánh đuôi dưới cũng tuân theo cùng cận đó, và cộng hai nhánh đuôi lại ta thu được

<!--en:c3a2cba4-->
Xác suất đi chệch một lượng $t$ nay suy giảm theo hàm mũ theo $nt^2$. Tại $n=100$ và $t=0.1$, cận này cho $2e^{-2}\approx0.27$, và tại $n=1{,}000$ nó rơi xuống $2e^{-20}\approx4.1\times10^{-9}$ – bước cải thiện vượt bậc so với con số $0.025$ của Chebyshev.

<!--en:85d63a19-->
Vì sao hàm trội mũ hoạt động hiệu quả đến vậy? Ngay tại ngưỡng $S=nt$, hàm $e^{\lambda(S-nt)}$ bằng $1$, trong khi tại kỳ vọng $S=0$ – nơi tập trung gần như toàn bộ khối lượng xác suất – nó co về $e^{-\lambda nt}$, nhỏ theo hàm mũ theo $n$. Điều ngăn ta đẩy $\lambda$ ra vô cùng là hàm số tăng dốc đứng ở miền $S>0$, khiến các dao động hướng lên bị đánh trọng số lớn vọt. Tích các MGF bị chặn bởi $e^{n\lambda^2/8}$ chính là thước đo lượng phạt đó, và giá trị tối ưu $\lambda=4t$ xác lập điểm cân bằng hoàn hảo giữa hai lực đối nghịch.

<!--en:e45ea395-->
Hãy để ý rằng toàn bộ phép thiết lập trên chỉ dựa vào duy nhất một tính chất của đồng xu: MGF của một lần tung quy tâm bị chặn bởi $e^{\lambda^2/8}$, tức MGF của phân phối Gauss có độ lệch chuẩn $\tfrac12$ bằng nửa biên độ giá trị của đồng xu. Bổ đề Hoeffding tổng quát hóa đúng bước đơn lẻ này, chứng minh rằng *mọi* biến ngẫu nhiên nằm gọn trong đoạn $[a,b]$ đều tuân theo cùng cận đó với $(b-a)/2$ thay thế cho $\tfrac12$.

<!--en:a77781d1-->
### Bổ đề Hoeffding và bất đẳng thức Hoeffding

<!--en:3e396575-->
Mất mát trên tập kiểm tra hiếm khi giống một đồng xu cân bằng. Tỷ lệ lỗi 8.3% hành xử như một đồng xu lệch nặng, còn hàm mất mát bị gọt nhận cả một dải giá trị liên tục chứ không chỉ $0$ và $1$. Ta muốn cận hàm mũ của đồng xu cân bằng vẫn đúng cho *mọi* biến ngẫu nhiên bị chặn. Bổ đề mang lại kết quả này là bước kỹ thuật trọng tâm của cả mục, và phép chứng minh của nó dựa trên một tính chất sơ cấp về phương sai.

<!--en:fe825fae-->
**Mệnh đề (phương sai của biến bị chặn).** *Nếu $Y$ nhận giá trị trong đoạn $[a,b]$ thì $\textrm{Var}(Y)\leq(b-a)^2/4$, dấu bằng xảy ra khi $Y$ nhận hai giá trị đầu mút $a$ và $b$ với xác suất $\tfrac12$ tại mỗi đầu.*

<!--en:63211349-->
**Chứng minh.** Kỳ vọng là điểm cực tiểu hóa trung bình bình phương độ lệch, bởi $\mathbb{E}[(Y-c)^2]=\textrm{Var}(Y)+(\mathbb{E}[Y]-c)^2$ với mọi cách chọn tâm $c$. Chọn $c=(a+b)/2$, mọi điểm thuộc $[a,b]$ đều cách trung điểm không quá $(b-a)/2$, nên

<!--en:5a17d374-->
Cả hai bất đẳng thức đồng thời đạt dấu bằng khi $Y$ đặt khối lượng xác suất bằng nhau tại hai đầu mút $a$ và $b$. $\blacksquare$

<!--en:a7424577-->
Đồng xu cân bằng trên $[0,1]$ chính là trường hợp cực trị này với phương sai $\tfrac14$. Có sẵn cận phương sai đó trong tay, ta chứng minh được ngay bổ đề Hoeffding.

<!--en:ccf753de-->
**Mệnh đề (bổ đề Hoeffding).** *Cho $X$ là biến ngẫu nhiên có $\mathbb{E}[X]=0$ và nhận giá trị trong $[a,b]$. Khi đó với mọi $\lambda\in\mathbb{R}$,*

<!--en:7fcdc6ac-->
**Chứng minh.** Ta cần chỉ ra hàm log-MGF $\psi(\lambda)=\log\mathbb{E}[e^{\lambda X}]$ tăng không nhanh hơn parabol $\lambda^2(b-a)^2/8$. Vì $X$ bị chặn nên $\psi$ hữu hạn và trơn ở khắp nơi, cho phép lấy đạo hàm dưới dấu kỳ vọng. Tại $\lambda=0$, ta có $\psi(0)=\log 1=0$ và

<!--en:acfe3fa8-->
Giống hệt hàm log phân hoạch của họ phân phối mũ (:numref:`sec_mdl-exponential-family`), đạo hàm bậc hai của $\psi$ là một phương sai. Định nghĩa phân phối *nghiêng mũ* (tilted distribution) $q_\lambda$ bằng cách đánh trọng số lại phân phối của $X$ theo $e^{\lambda x}$ rồi chuẩn hóa. Dưới $q_\lambda$, $\psi'(\lambda)$ chính là kỳ vọng của $X$, và lấy đạo hàm thêm một lần nữa cho

<!--en:9158a2ab-->
Điểm mấu chốt là phép nghiêng mũ chỉ đánh trọng số lại các điểm chứ không bao giờ đẩy khối lượng xác suất ra ngoài đoạn $[a,b]$. Do đó cận phương sai vừa chứng minh vẫn áp dụng được cho $q_\lambda$ tại mọi $\lambda$, suy ra $\psi''(\lambda)\leq(b-a)^2/4$. Định lý Taylor với phần dư Lagrange khép lại phép chứng minh: tồn tại $\xi$ nằm giữa $0$ và $\lambda$ sao cho

<!--en:469c63e6-->
và lấy hàm mũ hai vế cho ta :eqref:`eq_mdl-hoeffding-lemma`. $\blacksquare$

<!--en:f9b74ef7-->
Diễn đạt bằng lời, mọi biến ngẫu nhiên bị chặn và quy tâm đều có hàm sinh mômen không vượt quá hàm sinh mômen của biến Gauss có độ lệch chuẩn $(b-a)/2$. Với đồng xu quy tâm, $b-a=1$, nên bổ đề khôi phục ngay cận $\cosh(\lambda/2)\leq e^{\lambda^2/8}$ mà ta từng chứng minh bằng chuỗi Taylor. Chỉ cần lắp mảnh ghép duy nhất ấy vào, phép chứng minh trên đồng xu chuyển sang nguyên văn cho trung bình cộng của mọi dãy biến bị chặn độc lập.

<!--en:7be4ebfc-->
**Mệnh đề (bất đẳng thức Hoeffding).** *Cho $X_1,\ldots,X_n$ là các biến ngẫu nhiên độc lập thỏa mãn $X_i\in[a,b]$, và đặt $\bar X = \frac1n\sum_i X_i$. Khi đó với mọi $t>0$,*

<!--en:1b9f371f-->
**Chứng minh.** Đặt $Z_i = X_i - \mathbb{E}[X_i]$. Mỗi $Z_i$ đều có kỳ vọng bằng không và nằm trong một đoạn có độ dài $b-a$, nên bổ đề Hoeffding áp dụng được cho từng số hạng. Với mọi $\lambda>0$, phương pháp Chernoff :eqref:`eq_mdl-chernoff` và quy tắc tách tích cho

<!--en:e2d7d4bc-->
Đây chính là parabol ta đã cực tiểu hóa cho đồng xu, chỉ thay $1$ bằng $(b-a)^2$. Đỉnh cực tiểu đạt tại $\lambda = 4t/(b-a)^2$, ứng với số mũ $-2nt^2/(b-a)^2$. Áp dụng lập luận tương tự cho $-Z_i$ chặn nhánh đuôi dưới bởi cùng đại lượng, và cộng hai nhánh đuôi lại làm xuất hiện hệ số $2$. $\blacksquare$

<!--en:50cf3031-->
Như vậy trung bình mẫu của $n$ biến bị chặn độc lập lệch khỏi kỳ vọng một lượng $t$ với xác suất giảm mũ theo $nt^2$, khi $t$ được đo theo đơn vị biên độ $b-a$. Hãy để ý những gì cận này *không* hề đòi hỏi: không cần phân phối Gauss, không cần ước lượng phương sai và không cần giới hạn tiệm cận. Nó chỉ yêu cầu tính bị chặn cùng tính độc lập, và đúng ở mọi $n$ hữu hạn. Tuy nhiên, tính độc lập là yêu cầu thực chất không thể bỏ: cận này không áp dụng được cho các mẫu có tương quan của chuỗi Markov.

<!--en:75e82ffc-->
Nhìn lại phép chứng minh, bạn sẽ nhận thấy ta chưa bao giờ thực sự cần các đoạn giá trị phải có cùng độ dài. Nếu các biến độc lập quy tâm thỏa mãn $Y_i\in[a_i,b_i]$, tích các cận từ bổ đề Hoeffding chỉ thay $n(b-a)^2$ bằng $\sum_i(b_i-a_i)^2$, và cùng phép cực tiểu hóa bậc hai cho ta

<!--en:c2053c1e-->
Chốc nữa ta sẽ đưa phiên bản khác biên độ này vào sử dụng ngay khi phân tích các hướng ngẫu nhiên trong không gian nhiều chiều.

<!--en:4443fb29-->
Hãy quy đổi bất đẳng thức Hoeffding thành kích thước tập kiểm tra thực tế. Với mất mát nằm trong $[0,1]$, ta có $b-a=1$, nên xác suất thất bại không vượt quá $\delta$ một khi $n\geq\log(2/\delta)/(2t^2)$. Để ước lượng tỷ lệ lỗi sai khác không quá $t=0.01$ với xác suất thất bại $\delta=0.05$, ta cần $n\geq\log 40/(2\cdot10^{-4})=18{,}444.4$, tức $18{,}445$ mẫu kiểm tra. Đây chính là con số từng trích dẫn trong :numref:`chap_classification_generalization`, gấp khoảng hai lần con số 9604 mẫu mà xấp xỉ Gauss tiệm cận gợi ý.

<!--en:0ef32e6d-->
Tương đương, đặt vế phải của :eqref:`eq_mdl-hoeffding` bằng $\delta$ rồi giải theo $t$ cho ta dạng khoảng tin cậy dùng trong thực hành: với xác suất ít nhất $1-\delta$,

<!--en:4feee026-->
Giống như khoảng Gauss $\hat\mu\pm1.96\,\hat\sigma/\sqrt n$, nửa độ rộng khoảng tin cậy co lại theo tốc độ $1/\sqrt n$, nhưng đi kèm đảm bảo mẫu hữu hạn chặt chẽ.

<!--en:2398c3e5-->
Quay lại bộ phân loại có 830 lỗi trên 10 000 ảnh tại $\delta=0.05$, Hoeffding cho khoảng $\pm1.36\%$, so với khoảng Gauss $\pm1.96\sqrt{0.083\cdot0.917/10^4}=\pm0.54\%$. Hai khoảng chỉ khác nhau ở các hằng số: Hoeffding thay độ lệch chuẩn thực nghiệm $\hat\sigma=0.28$ bằng giá trị xấu nhất $(b-a)/2=0.5$, đồng thời thay phân vị Gauss $1.96$ bằng $\sqrt{2\log(2/\delta)}=2.72$, làm khoảng rộng gấp $2.5$ lần. Bất cứ khi nào độ phân tán thực tế của dữ liệu nhỏ hơn nhiều so với toàn biên độ của nó, cận Hoeffding tất yếu trở nên dè dặt – khoảng hở mà bất đẳng thức Bernstein sẽ khép lại ngay dưới đây.

<!--en:7e5e4b8f-->
Có thể ta tự hỏi liệu hằng số $\tfrac18$ trong bổ đề Hoeffding có gọt sắc thêm được không. Câu trả lời là không: biến ngẫu nhiên đặt xác suất $\tfrac12$ tại mỗi đầu mút của $[a,b]$ đạt đúng hệ số $\tfrac18$ tới bậc hai theo $\lambda$ (bài tập :exref:`ex_mdl-concentration-generalization-random-signs`).

<!--en:58aa8009-->
### Đồng xu cân bằng qua các con số

<!--en:489840b6-->
Hãy xem cận Hoeffding $2e^{-2nt^2}$ tiến sát đuôi nhị thức chính xác của đồng xu cân bằng tại $t=0.1$ đến mức nào. Ta in cả hai giá trị kèm tỷ số giữa chúng, đồng thời vẽ chúng cùng cận Chebyshev theo $n$ trên thang logarit.

<!--en:0cd3e47c-->
Tại $n=10$, cả hai cận đều vượt quá $1$ nên không cung cấp thông tin gì. Tại $n=100$, giá trị $0.25$ của Chebyshev thậm chí còn chặt hơn $0.27$ của Hoeffding một chút: ở cỡ mẫu nhỏ, các hằng số hệ số đầu giữ quyền quyết định, và Chebyshev hưởng lợi từ việc biết phương sai chính xác $\tfrac14$. Thế nhưng một khi $n$ tăng lên, tốc độ hàm mũ hoàn toàn làm chủ cuộc chơi. Cận Hoeffding bám trong phạm vi gấp 15 lần đuôi chính xác tại $n=1{,}000$ và gấp 57 lần tại $n=5{,}000$.

<!--en:43ff527d-->
Trên đồ thị logarit, đuôi chính xác và cận Hoeffding vạch ra hai đường thẳng gần như song song. Logarit của cận Hoeffding giảm $2t^2=0.02$ sau mỗi lần tung, trong khi đuôi thật giảm xấp xỉ $0.0201$ mỗi lần tung. Độ dốc nhỉnh hơn ấy chính là phân kỳ Kullback–Leibler $D_{\textrm{KL}}(0.6\|0.5)=0.6\log1.2+0.4\log0.8$ giữa đồng xu lệch có xác suất $0.6$ và đồng xu cân bằng (:numref:`sec_mdl-divergences-distances`). Áp dụng phương pháp Chernoff trực tiếp lên MGF chính xác của biến Bernoulli sẽ thu lại đúng tốc độ tối ưu này (bài tập :exref:`ex_mdl-concentration-generalization-chernoff-coins`).

<!--en:c23553ef-->
Dĩ nhiên, khi $n$ quá nhỏ, không bất đẳng thức nào bịa ra được bằng chứng vốn không tồn tại. Nhớ lại đồng xu ở phần mở đầu chương ra mặt ngửa 9 lần trong 13 lần tung, tức lệch $t=2.5/13$ khỏi $\tfrac12$. Cận Hoeffding cho độ lệch ấy là $2e^{-2\cdot13\cdot(2.5/13)^2}=2e^{-0.96}\approx0.77$, chẳng bác bỏ được điều gì. Ngay cả xác suất nhị thức hai phía chính xác cũng bằng $0.27$: mười ba lần tung đơn giản là chưa đủ để bác bỏ giả thuyết đồng xu cân bằng.

<!--en:d65dbf46-->
### Biến dưới Gauss và biến dưới mũ

<!--en:d20055f8-->
Khoảng Hoeffding cho bộ phân loại có lỗi 8.3% rộng gấp 2.5 lần khoảng Gauss vì nó chỉ biết biên độ của mất mát 0/1 mà bỏ qua phương sai nhỏ của biến đó. *Bất đẳng thức Bernstein* kết hợp cả hai thông tin.

<!--en:475564f9-->
**Mệnh đề (bất đẳng thức Bernstein).** *Cho $X_1,\ldots,X_n$ độc lập thỏa mãn $\textrm{Var}(X_i)\leq\sigma^2$ và $|X_i-\mathbb{E}[X_i]|\leq M$. Khi đó với mọi $t>0$,*

<!--en:0946fa8b-->
Một lần nữa, phép chứng minh vẫn là phương pháp Chernoff :cite:`Boucheron.Lugosi.Massart.2013`, kết hợp với một cận MGF theo dõi đồng thời cả phương sai lẫn biên độ (được triển khai chi tiết trong Bài tập :exref:`ex_mdl-concentration-generalization-bernstein`). Hãy quan sát hai chế độ ở mẫu số. Khi $t$ nhỏ, $\sigma^2$ lấn át $Mt/3$ và cận hành xử giống đuôi Gauss với phương sai *thật* $\sigma^2$. Khi $t$ lớn, số hạng bậc nhất $Mt/3$ chiếm quyền chi phối khiến phần đuôi chỉ giảm hàm mũ bậc nhất theo $t$ thay vì dạng Gauss theo $t^2$.

<!--en:c8dd9145-->
Việc tính đến phương sai giúp ích bao nhiêu trong thực tế? Xét một bộ phân loại có tỷ lệ lỗi 2% trên $n=10{,}000$ mẫu kiểm tra: mỗi mất mát 0/1 có phương sai $\sigma^2=0.02\cdot0.98$, còn độ lệch quy tâm thỏa mãn $M=1$. Đặt vế phải của :eqref:`eq_mdl-bernstein` bằng $\delta$ dẫn tới phương trình bậc hai theo $t$ là $nt^2/(2(\sigma^2+t/3))=\log(2/\delta)$. Dưới đây, ta giải phương trình bậc hai này tại $\delta=0.05$ cho cả hai mức lỗi 8.3% và 2% đặt cạnh khoảng Hoeffding và khoảng Gauss, tính cả ước lượng thay thế trực tiếp (thay tỷ lệ quan sát vào phương sai) lẫn phiên bản đảm bảo chặt hoàn toàn được giải thích ngay sau kết quả in ra.

<!--en:7e040978-->
Chạy `half_widths(p, 10000)` tại cả hai mức tỷ lệ lỗi $8.3\%$ và $2.0\%$ giúp đối chiếu nửa độ rộng khoảng tin cậy 95% trên cả bốn phương pháp:

<!--en:743b7a97-->
Ở tỷ lệ lỗi 2%, nửa độ rộng Bernstein thay thế trực tiếp co xuống chỉ còn $\pm0.39\%$, so với $\pm1.36\%$ của Hoeffding: chặt hơn khoảng ba lần rưỡi, và chỉ rộng gấp $1.4$ lần khoảng Gauss tiệm cận $\pm0.27\%$. Ở mức lỗi 8.3%, mức cải thiện khiêm tốn hơn nhưng vẫn rất đáng kể, thu hẹp từ $\pm1.36\%$ xuống $\pm0.76\%$.

<!--en:8f5269f3-->
Nói thật chặt chẽ thì hai con số thay thế trực tiếp ($\pm0.39\%$ và $\pm0.76\%$) chưa hẳn là đảm bảo mẫu hữu hạn trọn vẹn. Đoạn mã đã thay tỷ lệ quan sát $\hat p$ vào phương sai $p(1-p)$, trong khi bất đẳng thức Bernstein đòi hỏi một cận trên của phương sai *thật* – đúng cùng điểm phản biện mà ta đã nêu với khoảng Gauss. May thay, khắc phục điều này rất nhẹ nhàng. Bất cứ khi nào cận còn hiệu lực, tỷ lệ lỗi thật không vượt quá $\hat p+t$, nên ta chỉ việc giải lại cùng phương trình đó với phương sai trường hợp xấu nhất $(\hat p+t)(1-\hat p-t)$. Lặp phương trình điểm bất động này (như trong ô mã) chỉ nhích nhẹ nửa độ rộng lên mức đảm bảo tuyệt đối $\pm0.43\%$ và $\pm0.79\%$. Kết quả ấy trả lời sắc gọn câu hỏi mở đầu mục: với bộ phân loại mắc 830 lỗi trên 10 000 ảnh, tỷ lệ lỗi thật của nó nằm trong phạm vi khoảng $0.8\%$ quanh 8.3% với độ tin cậy 95%. Vì các mô hình thực tế thường vận hành ở mức lỗi vài phần trăm, những cận có xét phương sai tạo ra khác biệt thực chất.

<!--en:56216725-->
Nhìn tổng quát lại, phép chứng minh của Hoeffding chỉ dựa vào một đặc tính duy nhất của các số hạng: hàm sinh mômen của chúng bị chặn trên bởi hàm sinh mômen của phân phối Gauss. Đặt tên riêng cho đặc tính này giúp ta mở rộng nguyên phép chứng minh sang các biến ngẫu nhiên không bị chặn, đồng thời vạch rõ ranh giới nơi nó ngừng hiệu lực. Biến ngẫu nhiên $X$ được gọi là **dưới Gauss** (sub-Gaussian) với *tham số đại diện phương sai* (variance proxy) $\sigma^2$ nếu MGF quy tâm của nó không bao giờ vượt quá MGF của $\mathcal N(0,\sigma^2)$:

<!--en:6a7264a1-->
Mọi biến dưới Gauss đều có đuôi nhẹ ít nhất ngang phân phối Gauss: áp dụng phương pháp Chernoff tại $\lambda=t/\sigma^2$ cho ngay $P(|X-\mathbb{E}[X]|\geq t)\leq2e^{-t^2/(2\sigma^2)}$. Hãy nhớ rằng $\sigma^2$ ở đây chỉ là *tham số đại diện*, không nhất thiết bằng phương sai thật. So sánh hai vế của :eqref:`eq_mdl-subgaussian` tới bậc hai theo $\lambda$ cho thấy tham số đại diện không bao giờ nhỏ hơn $\textrm{Var}(X)$, nhưng có thể lớn hơn rất nhiều: kết quả 0/1 có tỷ lệ lỗi 2% chỉ mang phương sai $0.0196$, thế nhưng bổ đề Hoeffding lại gán tham số đại diện $\tfrac14$, đó chính là lý do khoảng Hoeffding bị rộng đến thế.

<!--en:7780d7b9-->
Ba họ phân phối quen thuộc đều là dưới Gauss. Phân phối Gauss $\mathcal N(\mu,\sigma^2)$ có tham số đại diện đúng bằng $\sigma^2$; mọi biến nhận giá trị trên $[a,b]$ có tham số đại diện $(b-a)^2/4$ theo bổ đề Hoeffding; và dấu ngẫu nhiên đều $\xi\in\{-1,+1\}$ có tham số đại diện bằng $1$ vì $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$ theo phép so sánh chuỗi ở trên. Tuyệt vời nhất là tính dưới Gauss được bảo toàn qua phép lấy trung bình: nếu $X_1,\ldots,X_n$ độc lập cùng tham số đại diện $\sigma^2$, quy tắc tách tích trao cho $\bar X$ tham số đại diện $\sigma^2/n$, và do đó $P(|\bar X-\mathbb{E}\bar X|\geq t)\leq2e^{-nt^2/(2\sigma^2)}$.

<!--en:32024fd7-->
Tuy nhiên, không phải biến ngẫu nhiên hiền hòa nào cũng dưới Gauss, và ngay đại lượng kế tiếp ta sắp cần tới đã không thuộc lớp này. Bình phương độ dài của một vector Gauss là tổng bình phương các biến Gauss chuẩn tắc, mà với một biến Gauss chuẩn tắc đơn lẻ $x$, phép thêm bớt bình phương đủ cho ra

<!--en:ca5e4aed-->
trong khi kỳ vọng phân kỳ ra vô cùng với mọi $\lambda\geq\tfrac12$. Vì MGF bùng nổ ngay tại $\lambda=\tfrac12$, bất đẳng thức :eqref:`eq_mdl-subgaussian` không thể nghiệm đúng cho $x^2$ với bất kỳ tham số đại diện phương sai nào: đuôi phải của nó giảm theo $e^{-t/2}$, quá chậm so với một cận kiểu Gauss.

<!--en:b49dc61b-->
Dẫu vậy, một cận MGF mang dáng parabol Gauss *vẫn* nghiệm đúng trên một cửa sổ thu hẹp quanh $\lambda=0$. Ta nói biến ngẫu nhiên $X$ là **dưới mũ** (sub-exponential) với cặp tham số $(\nu,\alpha)$ nếu

<!--en:549b8bcd-->
Ở đây $\nu^2$ đóng vai trò tham số đại diện phương sai cục bộ quanh $\lambda=0$, còn $1/\alpha$ ấn định nửa độ rộng của cửa sổ chấp nhận được, khóa trần mức $\lambda$ tối đa mà phương pháp Chernoff được phép chọn. Trong :numref:`subsec_mdl-thin-shell`, ta sẽ thấy $x^2$ là biến dưới mũ với $\nu=2$ và $\alpha=4$. Khi áp dụng phương pháp Chernoff cho trung bình các biến dưới mũ, bài toán tối ưu tự nhiên tách làm hai nhánh ngay tại biên cửa sổ này. Bạn có thể bỏ qua phần chứng minh trong lần đọc đầu; tiểu mục kế tiếp chỉ sử dụng phát biểu của mệnh đề.

<!--en:95c2ab41-->
**Mệnh đề (cận đuôi dưới mũ).** *Cho $X_1,\ldots,X_n$ độc lập và dưới mũ với tham số $(\nu,\alpha)$. Khi đó với mọi $t>0$,*

<!--en:a1ee5b0e-->
**Chứng minh.** Với mọi $0<\lambda\leq1/\alpha$, phương pháp Chernoff và quy tắc tách tích chặn $P(\bar X-\mathbb{E}[\bar X]\geq t)$ bởi $\exp(-\lambda nt+n\lambda^2\nu^2/2)$. Khi $t\leq\nu^2/\alpha$, điểm cực tiểu không ràng buộc $\lambda=t/\nu^2$ nằm lọt bên trong cửa sổ và cho giá trị $e^{-nt^2/(2\nu^2)}$. Khi $t>\nu^2/\alpha$, điểm cực tiểu tự do rơi ra ngoài cửa sổ, nên ta ghim $\lambda$ tại giá trị hợp lệ lớn nhất là $\lambda=1/\alpha$. Số mũ khi đó thành $-nt/\alpha+n\nu^2/(2\alpha^2)$, không vượt quá $-nt/\alpha+nt/(2\alpha)=-nt/(2\alpha)$ vì $\nu^2/\alpha<t$. Gộp cả hai chế độ cho số mũ không vượt quá $-\tfrac n2\min(t^2/\nu^2,t/\alpha)$. Nhánh đuôi dưới suy ra hệt như vậy khi lấy $\lambda\in[-1/\alpha,0)$. $\blacksquare$

<!--en:f699a82d-->
Sự tương phản với trung bình dưới Gauss giờ hiện lên thật rành mạch. Trung bình của các biến bị chặn hoặc dưới Gauss hưởng đuôi dạng Gauss $e^{-ct^2}$ trên mọi thang độ lệch. Ngược lại, trung bình dưới mũ chỉ giữ đuôi Gauss đó cho các độ lệch vừa phải dưới ngưỡng $\nu^2/\alpha$, rồi chuyển sang đuôi hàm mũ bậc nhất chậm hơn $e^{-nt/(2\alpha)}$ khi đi ra xa hơn.

<!--en:45577ad9-->
## Xác suất trong không gian nhiều chiều

<!--en:b22ac90a-->
Từ đầu mục đến giờ, các cận của chúng ta dùng để bảo vệ một trung bình mẫu đơn lẻ. Bây giờ hãy xét một vector ngẫu nhiên trong $\mathbb{R}^d$ gồm $d$ tọa độ độc lập: cả bình phương độ dài của nó lẫn tích vô hướng của nó với các vector khác đều là những tổng lấy trên $d$ tọa độ ấy. Do đó các bất đẳng thức tập trung chi phối trực tiếp hình học của không gian nhiều chiều. Nếu bạn đọc thẳng từ đây, bạn chỉ cần hai kết quả ở nửa đầu mục: cận đuôi dưới mũ :eqref:`eq_mdl-subexponential-tail` cho bình phương độ dài, và cận Hoeffding khác biên độ :eqref:`eq_mdl-hoeffding-unequal` cho các tích vô hướng.

<!--en:f7630263-->
### Lớp vỏ cầu mỏng

<!--en:1b2538e2-->
Hãy rút một vector Gauss chuẩn tắc $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf
I_{784})$, có số tọa độ bằng đúng số điểm ảnh của một bức ảnh $28\times28$. Hàm mật độ xác suất của nó cao nhất ngay tại gốc tọa độ. Thế nhưng điều đáng kinh ngạc là xác suất để $\mathbf x$ rơi vào phạm vi khoảng cách 14 quanh gốc tọa độ (bằng nửa độ dài điển hình của nó) chỉ xấp xỉ $10^{-110}$ – tức cơ hội để tổng của 784 bình phương biến Gauss chuẩn tắc không vượt quá 196. Không tập mẫu nào bạn có thể sinh ra trên máy tính chứa nổi dù chỉ một điểm nằm gần đỉnh mật độ đó. Thay vào đó, một mẫu rút điển hình luôn có chuẩn $28.0\pm0.7$.

<!--en:99ae31b5-->
Lời giải thích nằm ở chỗ $\|\mathbf x\|^2=\sum_{i=1}^d x_i^2$ là tổng của $d$ số hạng độc lập cùng có kỳ vọng bằng $1$, nên $\|\mathbf x\|^2/d$ đơn giản là một trung bình mẫu. Vì $x_i^2$ không bị chặn nên bất đẳng thức Hoeffding không áp dụng được, song cận dưới mũ của ta xử lý gọn gàng bài toán này.

<!--en:256dd178-->
**Mệnh đề (sự tập trung của chuẩn).** *Cho $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf I_d)$. Với mọi $0<\varepsilon\leq 1$,*

<!--en:18b98dc0-->
**Chứng minh.** Lập luận diễn ra qua ba bước ngắn. Thứ nhất, phép so sánh chuỗi lũy thừa (bài tập :exref:`ex_mdl-concentration-generalization-chi-square-tail`) cho thấy MGF của bình phương quy tâm là $e^{-\lambda}/\sqrt{1-2\lambda}$ thỏa mãn

<!--en:99c1f53d-->
Theo thuật ngữ của :eqref:`eq_mdl-subexponential`, $x_i^2$ là biến dưới mũ với $\nu=2$ và $\alpha=4$. Thứ hai, áp dụng cận đuôi dưới mũ :eqref:`eq_mdl-subexponential-tail` với $n=d$ và $t=\varepsilon$ cho ta

<!--en:96f5249c-->
Thứ ba, ta chuyển từ bình phương chuẩn sang bản thân chuẩn. Đặt $z=\|\mathbf x\|/\sqrt d\geq0$. Bất cứ khi nào $|z-1|\geq\varepsilon$, ta cũng có $|z^2-1|=|z-1|\,(z+1)\geq\varepsilon$ do $z+1\geq1$. Vậy biến cố trên chuẩn nằm trọn trong biến cố trên bình phương chuẩn và kế thừa nguyên cận trên của nó. $\blacksquare$

<!--en:cd78359b-->
Tóm lại, xác suất để độ dài của một vector Gauss chuẩn tắc lệch khỏi $\sqrt d$ một tỷ lệ cố định sẽ suy giảm theo hàm mũ theo số chiều $d$. Lưu ý rằng điều kiện hạn chế $\varepsilon\leq1$ chỉ là hệ quả kỹ thuật của việc đi qua *bình phương* chuẩn, vốn có nhánh đuôi trên vượt quá $\varepsilon=1$ chỉ giảm hàm mũ bậc nhất theo $e^{-d\varepsilon/8}$ (bài tập :exref:`ex_mdl-concentration-generalization-chi-square-tail`). Bản thân chuẩn vector vẫn giữ đuôi kiểu Gauss trên mọi thang độ lệch: muốn chuẩn vượt quá $(1+\varepsilon)\sqrt d$ thì bình phương chuẩn buộc phải vượt quá $(1+2\varepsilon+\varepsilon^2)d$, có xác suất tối đa $e^{-d\min(s,s^2)/8}$ với $s=2\varepsilon+\varepsilon^2$; vì $s\geq\varepsilon^2$ và $s^2\geq4\varepsilon^2$ nên xác suất này không vượt quá $e^{-d\varepsilon^2/8}$.

<!--en:977f9d39-->
Lớp vỏ cầu chứa các chuẩn điển hình này dày bao nhiêu? Vì $\mathbb{E}[x^4]=3$, mỗi bình phương tọa độ có $\textrm{Var}(x^2)=3-1=2$, dẫn tới $\textrm{Var}(\|\mathbf x\|^2)=2d$. Tuyến tính hóa hàm căn bậc hai quanh điểm $d$ cho $\|\mathbf x\|\approx\sqrt d+(\|\mathbf x\|^2-d)/(2\sqrt d)$, nên độ lệch chuẩn của $\|\mathbf x\|$ xấp xỉ $\sqrt{2d}/(2\sqrt d)=1/\sqrt2
\approx0.71$, hoàn toàn không phụ thuộc vào số chiều. Đáng kinh ngạc thay, phân phối Gauss chuẩn tắc trong $\mathbb{R}^d$ tập trung trên một lớp vỏ cầu mỏng bán kính $\sqrt d$ mà độ dày luôn giữ ở cỡ đơn vị bất kể $d$ tăng lớn đến đâu.

<!--en:6576a568-->
Vì sao toàn bộ khối lượng xác suất lại dồn ra xa đỉnh mật độ đến thế? Hàm mật độ đồng thời $(2\pi)^{-d/2}e^{-\|\mathbf x\|^2/2}$ chỉ phụ thuộc vào $\mathbf x$ qua bán kính $r=\|\mathbf x\|$, trong khi diện tích mặt cầu bán kính $r$ tăng nhanh theo $r^{d-1}$. Nhân mật độ với diện tích mặt cầu, phân phối của bán kính $\|\mathbf x\|$ tỷ lệ thuận với $r^{d-1}e^{-r^2/2}$. Khi $r$ tăng, nhân tử thể tích $r^{d-1}$ bùng nổ còn mật độ $e^{-r^2/2}$ lao dốc; tích của chúng đạt đỉnh tại nơi đạo hàm của $(d-1)\log r-r^2/2$ triệt tiêu, tức tại $r=\sqrt{d-1}$. Phần (a) của :numref:`fig_mdl-conc-shell` minh họa cuộc giằng co giữa thể tích và mật độ này tại $d=20$.

<!--en:9152077f-->
Tại một điểm điển hình có chuẩn $\sqrt d$, mật độ từng điểm chỉ bằng $e^{-d/2}$ lần giá trị tại gốc tọa độ (bé tới mức $10^{-170}$ khi $d=784$), thế nhưng diện tích mặt cầu ở bán kính $\sqrt d$ lớn hơn áp đảo đến mức hầu như toàn bộ khối lượng xác suất đều cư trú tại đó. Phần (b) hiển thị hàm mật độ chính xác của $\|\mathbf x\|$ từ $d=2$ tới $d=512$: các đỉnh tiến dần ra ngoài theo $\sqrt d$ trong khi bề rộng của chúng giữ ghim chặt quanh $1/\sqrt2$.

<!--en:1fa91c78-->
![Lớp vỏ cầu mỏng. (a) Tại $d=20$, hàm mật độ Gauss $e^{-r^2/2}$ giảm theo bán kính $r$, thể tích lớp vỏ $r^{d-1}$ tại bán kính $r$ tăng lên, và tích của chúng là mật độ của $\|\mathbf{x}\|$ đạt đỉnh tại $\sqrt{d-1}$, cách xa gốc tọa độ nơi mật độ điểm lớn nhất; mỗi đường cong được chuẩn hóa về cực đại bằng 1. (b) Mật độ chính xác của $\|\mathbf{x}\|$ với $\mathbf{x}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ và $d=2,8,32,128,512$. Tâm các đỉnh dịch ra xa theo $\sqrt{d}$, còn bề rộng giữ nguyên quanh $1/\sqrt{2}$.](../img/mdl-prob-conc-shell.svg)

<!--en:214c2c2a-->
Hãy để ý rằng cận lý thuyết nắm bắt đúng quy luật hàm mũ theo $d$, dù chưa sát giá trị số cụ thể. Chuẩn nhỏ hơn 14 tại $d=784$ ứng với $\varepsilon=\tfrac12$, mà tại đó :eqref:`eq_mdl-norm-concentration` cho $2e^{-784/32}=2e^{-24.5}\approx5\times10^{-11}$, so với giá trị chính xác $10^{-110}$. Hằng số $8$ dưới mẫu số còn lỏng, nhưng kết luận định tính về sự suy giảm hàm mũ theo $d$ thì hoàn toàn chuẩn xác.

<!--en:1aa17ceb-->
### Tính gần trực giao của các hướng ngẫu nhiên

<!--en:eb86ec4c-->
Trong :numref:`sec_mdl-geometry-linear-algebraic-ops`, ta đã biết cosin góc hợp bởi một vector đơn vị cố định và một hướng ngẫu nhiên trong $\mathbb{R}^d$ có phương sai $1/d$. Ghép với bất đẳng thức Chebyshev, điều đó chỉ cho một cận đuôi yếu cỡ $1/(d\varepsilon^2)$. Bất đẳng thức tập trung gọt sắc kết quả này thành đuôi hàm mũ, qua đó cho phép đếm xem có bao nhiêu hướng ngẫu nhiên có thể đồng thời gần trực giao với nhau.

<!--en:fb502286-->
Các vector dấu ngẫu nhiên mang lại phép tính gọn nhất. Cố định vector đơn vị bất kỳ $\mathbf u$ và rút các dấu đều độc lập $x_i\in\{-1,+1\}$. Mỗi số hạng $u_ix_i$ trong tích vô hướng $\langle\mathbf x,\mathbf u\rangle$ có kỳ vọng bằng không và nằm trong đoạn $[-|u_i|,|u_i|]$ có độ dài $2|u_i|$. Thay các biên độ này vào cận Hoeffding khác biên độ :eqref:`eq_mdl-hoeffding-unequal`, mẫu số trở thành $4\sum_i u_i^2=4$, chỉ còn lại

<!--en:04f2e2e3-->
Tích vô hướng giữa vector dấu ngẫu nhiên và vector đơn vị cố định bất kỳ luôn giữ ở cỡ đơn vị kèm đuôi dạng Gauss, bởi các đóng góp $\pm|u_i|$ phần lớn tự triệt tiêu lẫn nhau. Trong khi đó, chuẩn của $\mathbf x$ bằng đúng $\sqrt d$. Đặt $s=\varepsilon\sqrt d$ cho ngay $P(|\cos(\mathbf x,\mathbf u)|\geq\varepsilon)\leq2e^{-d\varepsilon^2/2}$. Với vector Gauss chuẩn tắc $\mathbf x$, hành vi hoàn toàn tương tự: bản thân tích vô hướng $\langle\mathbf x,\mathbf u\rangle$ là một biến Gauss chuẩn tắc đối với mọi vector đơn vị $\mathbf u$ nên tuân theo đúng cận đuôi $2e^{-s^2/2}$, đồng thời lớp vỏ mỏng giữ $\|\mathbf x\|$ lệch không quá vài phần trăm quanh $\sqrt d$.

<!--en:db8defef-->
Đã có đuôi hàm mũ trong tay, ta kiểm soát được *nhiều* cặp vector cùng một lúc nhờ thêm một công cụ đơn giản: *cận hợp* (union bound), phát biểu rằng xác suất để xảy ra ít nhất một trong nhiều biến cố không vượt quá tổng xác suất của từng biến cố riêng lẻ, bất kể các biến cố ấy có độc lập hay không. Lấy $m$ vector dấu ngẫu nhiên độc lập. Chúng tạo thành $m(m-1)/2<m^2/2$ cặp phân biệt, và mỗi cặp đơn lẻ có $|\cos|\geq\varepsilon$ với xác suất tối đa $2e^{-d\varepsilon^2/2}$. Theo cận hợp, xác suất để *tồn tại bất kỳ* cặp nào vượt ngưỡng $\varepsilon$ tối đa bằng $m^2e^{-d\varepsilon^2/2}$. Hệ quả là với xác suất ít nhất $1-\delta$, toàn bộ các cosin từng đôi đều nằm dưới $\varepsilon$ bất cứ khi nào $m\leq\sqrt\delta\,e^{d\varepsilon^2/4}$. Trong không gian nhiều chiều, bạn có thể nhồi một số lượng *tăng theo hàm mũ* các vector gần trực giao vào trong $\mathbb{R}^d$.

<!--en:86b3fd8e-->
Hãy thay số với $d=784$ và $\delta=0.05$. Ngay cả cận còn khá lỏng này cũng bảo đảm xếp được khoảng 570 hướng mà mọi cặp đều có $|\cos|<0.2$, và khoảng $10^7$ hướng mà mọi cặp đều có $|\cos|<0.3$. Hơn nữa đó mới là đảm bảo trường hợp xấu nhất trên toàn bộ các cặp; một cặp điển hình có $|\cos|$ nhỏ hơn nhiều, chỉ quanh $\sqrt{2/(\pi d)}\approx0.028$ – kỳ vọng trị tuyệt đối của biến Gauss có độ lệch chuẩn $1/\sqrt d$.

<!--en:bd75c022-->
Tất nhiên, các vector embedding học được của mạng nơ-ron không phải những vector ngẫu nhiên độc lập, và chính vì thế phép tính trên mới hữu dụng. Tại $d=784$, độ tương đồng cosin bằng $0.3$ nằm cao hơn tám lần độ lệch chuẩn ($1/\sqrt{784}=0.036$) so với mức mà các hướng ngẫu nhiên độc lập tạo ra. Nhờ vậy các hướng ngẫu nhiên đóng vai trò mô hình rỗng chuẩn mực để đo lường cấu trúc hình học thực chất trong các không gian embedding đã huấn luyện.

<!--en:09fdcf78-->
### Lớp vỏ cầu mỏng qua các con số

<!--en:d9c8a1a5-->
Vì các cận lý thuyết mang hằng số còn lỏng, hãy đo trực tiếp những con số thực tế. Lập luận tuyến tính hóa dự đoán độ lệch chuẩn của $\|\mathbf x\|$ giữ ổn định quanh $1/\sqrt2\approx0.71$ ở mọi số chiều $d$, trong khi xấp xỉ Gauss dự đoán trung bình $|\cos|$ bằng $\sqrt{2/(\pi d)}$. Dưới đây, ta rút 10 000 cặp vector Gauss chuẩn tắc tại $d=2,20,200,2000$ để kiểm nghiệm cả hai dự đoán; lưu ý sẽ có một hàng không khớp công thức.

<!--en:5b86333e-->
Đúng như dự đoán, độ lệch chuẩn của chuẩn nằm gần $0.65$ tại $d=2$ rồi ổn định ngay quanh $0.7$ từ đó trở đi, bất chấp bản thân độ lớn chuẩn tăng từ khoảng 1.3 lên 45. Hàng duy nhất không khớp công thức tiệm cận là $d=2$, nơi trung bình $|\cos|$ xấp xỉ $0.64$: trên mặt phẳng, góc giữa hai vector đẳng hướng phân phối đều nên $\mathbb{E}|\cos\theta|=2/\pi$, còn $\sqrt{2/(\pi d)}$ là xấp xỉ nhiều chiều. Từ $d=20$ trở lên, các giá trị đo được (khoảng $0.18$, $0.057$ và $0.018$) khớp với công thức trong phạm vi vài phần trăm.

<!--en:688000f7-->
Hai câu hỏi tiếp nối làm bức tranh hình học càng sống động hơn. Thứ nhất, bao nhiêu phần khối lượng xác suất nằm trong phạm vi 10% quanh chuẩn điển hình, tức bên trong lớp vỏ $(1\pm0.1)\sqrt d$? Thứ hai, khoảng cách Euclid có còn tách biệt được điểm gần với điểm xa hay không? Để đo độ tách biệt, ta tính *độ tương phản* của một điểm truy vấn là $(d_{\max}-d_{\min})/d_{\min}$ trên tập khoảng cách từ nó tới 200 điểm ngẫu nhiên, rồi báo cáo trung vị độ tương phản qua 100 điểm truy vấn.

<!--en:951b702a-->
Tại $d=2$, lớp vỏ 10% chỉ gom được khoảng 15% khối lượng; tới $d=20$ nó giữ khoảng 47%, và tới $d=200$ đã ôm khoảng 95%. Con số 95% này khớp đẹp với ước tính tuyến tính hóa: ở $d=200$, tỷ số $\|\mathbf x\|/\sqrt d$ có độ lệch chuẩn $1/\sqrt{2d}=0.05$, nên khoảng $\pm0.1$ trải đúng hai độ lệch chuẩn về mỗi phía quanh trung bình. Tới $d=2000$, trọn 10 000 mẫu rút đều rơi vào bên trong lớp vỏ. Cùng lúc đó, trung vị độ tương phản khoảng cách sụp từ khoảng 30 tại $d=2$ (dao động trong khoảng 25 đến 40 giữa các lần chạy) xuống còn khoảng 1.2, 0.27 và cuối cùng chỉ còn 0.08. Ở $d=2000$, đối với một điểm truy vấn điển hình, điểm xa nhất trong số 200 điểm ngẫu nhiên cũng chỉ xa hơn điểm gần nhất chưa đầy 10%.

<!--en:01e0df53-->
### Hệ quả đối với học sâu

<!--en:a56aa009-->
Ba thông lệ kỹ thuật tiêu chuẩn trong học sâu đặt nền tảng trực tiếp trên hình học nhiều chiều này.

<!--en:abe06a5f-->
**Khởi tạo trọng số.** Khởi tạo LeCun :cite:`LeCun.Bottou.Orr.ea.1998` lấy mẫu độc lập các phần tử của ma trận trọng số $d\times d$ với phương sai $1/d$, còn khởi tạo He :cite:`He.Zhang.Ren.ea.2015` dùng phương sai $2/d$ cho mạng ReLU (:numref:`sec_numerical_stability`). Cách dẫn xuất kinh điển của các thang phương sai này tính theo kỳ vọng trên mọi lần sinh ngẫu nhiên bộ trọng số: ở thang của LeCun, mỗi giá trị tiền kích hoạt $\langle\mathbf w,\mathbf x\rangle$ có phương sai $\|\mathbf x\|^2/d$, được hiện tượng tập trung chuẩn giữ sát mức $1$ khi đầu vào có các tọa độ mang phương sai đơn vị. Thế nhưng trong thực tế ta chỉ khởi tạo và huấn luyện *một* mạng duy nhất chứ không phải trung bình của vô hạn mạng. Bất đẳng thức tập trung cho biết khi nào kỳ vọng ấy thực sự mô tả đúng lần khởi tạo duy nhất của ta.

<!--en:02bebd24-->
Với một tầng ReLU chiều rộng $d$ khởi tạo theo He, tỷ số bình phương chuẩn kích hoạt $\rho=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$ có kỳ vọng $1$ và phương sai $5/d$ (bài tập :exref:`ex_mdl-concentration-generalization-depth-norms`), nghĩa là mỗi tầng làm nhiễu bình phương chuẩn một lượng cỡ $\sqrt{5/d}$, xấp xỉ 10% tại $d=512$. Qua $K$ tầng liên tiếp, những dao động nhân tính này cộng dồn trên thang logarit, làm $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ có phương sai xấp xỉ $5K/d$. Vì thế quy tắc bảo toàn phương sai kỳ vọng chỉ phản ánh đúng một mạng điển hình chừng nào $K\ll d$. Tại $K=50$ và $d=512$, phương sai thang log đã chạm khoảng $0.5$, nghĩa là bình phương chuẩn của một mạng vừa khởi tạo điển hình đã lệch đi cỡ hai lần về một trong hai phía.

<!--en:a0a3b17d-->
**Khoảng cách và láng giềng gần nhất.** Với hai mẫu Gauss chuẩn tắc độc lập, hiệu của chúng thỏa mãn $\mathbf x-\mathbf y\sim\mathcal N(\mathbf 0,2\mathbf I)$, nên mệnh đề tập trung chuẩn áp dụng trực tiếp cho $(\mathbf x-\mathbf y)/\sqrt2$: mỗi khoảng cách từng đôi đều nằm trong $(1\pm\varepsilon)\sqrt{2d}$ ngoại trừ xác suất tối đa $2e^{-d\varepsilon^2/8}$. Áp dụng đúng cận hợp vừa dùng cho các hướng ngẫu nhiên sẽ đặt *toàn bộ* khoảng cách từng đôi giữa $n$ điểm lọt đồng thời vào dải hẹp đó ngay khi $d\geq(8/\varepsilon^2)\log(n^2/\delta)$ – một ngưỡng chỉ tăng theo logarit của $n$. Khi mọi khoảng cách đều gần như bằng nhau, láng giềng gần nhất và xa nhất chỉ chênh nhau một biên tương đối rất nhỏ, đúng như thí nghiệm độ tương phản vừa chỉ ra. Các vector embedding học được trong thực tế giữ được độ tương phản khoảng cách có ý nghĩa chỉ vì dữ liệu thật nằm sát một cấu trúc có số chiều nội tại thấp hơn rất nhiều. Ở chiều ngược lại, chính phép tính ấy trao cho ta một công cụ cực mạnh: phép chiếu ngẫu nhiên xuống $k$ chiều bảo toàn mọi khoảng cách từng đôi giữa $n$ điểm một khi $k$ có cỡ $\log n$, hoàn toàn không phụ thuộc số chiều không gian gốc (bài tập :exref:`ex_mdl-concentration-generalization-johnson-lindenstrauss`).

<!--en:95b9cd1a-->
**Mã tiềm ẩn.** Một bộ giải mã sinh huấn luyện trên các mã tiềm ẩn $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ gần như chỉ nhìn thấy những đầu vào có chuẩn xấp xỉ $\sqrt d$. Cả kỳ vọng tiên nghiệm (chuẩn bằng $0$) lẫn trung điểm của dây cung thẳng nối hai mã độc lập (chuẩn xấp xỉ $\sqrt{d/2}$) đều rơi sâu vào phần ruột rỗng bên trong – vùng mà bộ giải mã chưa từng được huấn luyện. Chính vì lý do này, người làm thực hành thường nội suy giữa các mã tiềm ẩn dọc theo cung cầu thay vì đoạn thẳng, như :numref:`fig_mdl-conc-slerp-vs-lerp` minh họa (bài tập :exref:`ex_mdl-concentration-generalization-latent-interpolation`).

<!--en:1812a590-->
![Hai cách nội suy giữa hai mã tiềm ẩn $\mathbf{z}_1,\mathbf{z}_2\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$. (a) Cả hai mã đều nằm trong lớp vỏ mỏng bán kính $\sqrt d$ (vùng tô bóng) và gần như trực giao. Dây cung thẳng (lerp) cắt xuyên qua phần ruột rỗng bên trong với trung điểm chỉ có chuẩn cỡ $\sqrt{d/2}$; cung cầu (slerp) luôn đi dọc bên trong lớp vỏ. (b) Chuẩn dọc theo từng đường đi sau khi chia cho $\sqrt d$, vẽ cho một cặp ngẫu nhiên tại $d=512$.](../img/mdl-prob-conc-slerp-vs-lerp.svg)

<!--en:e1c7a56c-->
Vẫn còn một giới hạn cốt tử cuối cùng. Mọi cận trong mục này đều bảo vệ một đại lượng đơn lẻ được cố định *trước khi* rút dữ liệu. Trái lại, thuật toán học quan sát dữ liệu rồi mới chọn mô hình tốt nhất trong hàng loạt ứng viên *sau khi* đã thấy kết quả, mà đồng xu thắng cuộc trong rất nhiều đồng xu cân bằng thì lúc nào trông cũng như đồng xu lệch. Trong :numref:`sec_mdl-generalization-bounds`, ta sẽ chỉ ra cách mở rộng các bất đẳng thức tập trung để tính cả hiệu ứng tuyển chọn đó.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3b512fe2-->
Trung bình của $n$ số hạng độc lập có thể đi chệch khỏi kỳ vọng bao xa tại cỡ mẫu hữu hạn $n$? Bất đẳng thức Chebyshev chỉ cho xác suất đuôi giảm theo $1/n$, quá chậm khi ta cần một đảm bảo hầu như không bao giờ thất bại. Phương pháp Chernoff áp dụng bất đẳng thức Markov lên $e^{\lambda X}$, biến hàm sinh mômen của một tổng độc lập thành tích rồi tối ưu hóa theo $\lambda$. Kết hợp với bổ đề Hoeffding, cách này mang lại cận đuôi hàm mũ $2e^{-2nt^2}$ cho các hàm mất mát trong $[0,1]$ cùng khoảng tin cậy mẫu hữu hạn có nửa độ rộng $\sqrt{\log(2/\delta)/(2n)}$; bất đẳng thức Bernstein siết chặt đáng kể khoảng này bất cứ khi nào phương sai nhỏ hơn nhiều so với biên độ. Áp dụng lên $d$ tọa độ của vector ngẫu nhiên, cùng chuỗi ý tưởng ấy chỉ ra rằng phân phối Gauss chuẩn tắc tập trung trên lớp vỏ cầu mỏng bán kính $\sqrt d$ có độ dày xấp xỉ $1/\sqrt2$, đồng thời có số lượng tăng theo hàm mũ các hướng ngẫu nhiên từng đôi gần trực giao với nhau. Gộp lại, các kết quả này chỉ dẫn cách chọn kích thước tập kiểm tra, xác định khi nào các quy tắc khởi tạo trọng số còn hiệu lực trên một mạng huấn luyện đơn lẻ, cũng như cách đánh giá độ tương đồng cosin và khoảng cách trong không gian embedding nhiều chiều.

<!--en:2294243a-->
## Bài tập

<!--en:227e3d82-->
1. **Dấu ngẫu nhiên dưới Gauss.** Một biến dấu ngẫu nhiên $\xi$ nhận hai giá trị $-1$ và $+1$ với xác suất $\tfrac12$ mỗi giá trị, nên $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$.
    1. Hãy dùng phương pháp Chernoff :eqref:`eq_mdl-chernoff` để suy ra trung bình $\bar\xi$ của $n$ dấu ngẫu nhiên độc lập thỏa mãn $P(|\bar\xi|\geq t)\leq 2e^{-nt^2/2}$.
    1. Bổ đề Hoeffding :eqref:`eq_mdl-hoeffding-lemma` với $[a,b]=[-1,1]$ cũng cung cấp một tham số đại diện phương sai cho $\xi$. Hãy so sánh nó với cận $\cosh\lambda\leq e^{\lambda^2/2}$. Khai triển $\log\cosh\lambda=\lambda^2/2-\lambda^4/12+\cdots$ quanh $\lambda=0$, và giải thích vì sao không hằng số nào nhỏ hơn $\tfrac18$ có thể thay thế cho $\tfrac18$ trong :eqref:`eq_mdl-hoeffding-lemma` mà vẫn đúng cho mọi biến bị chặn.
   :exlabel:`ex_mdl-concentration-generalization-random-signs`

<!--en:125e54b9-->
1. **Nội suy tiềm ẩn.** Một mô hình sinh giải mã các mã tiềm ẩn $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ với $d=512$. Gọi $\mathbf z_1,\mathbf z_2$ là hai mã độc lập và $\mathbf z(\gamma)=(1-\gamma)\mathbf z_1+\gamma\mathbf z_2$ với $\gamma\in[0,1]$ là đường nội suy tuyến tính giữa chúng.
    1. Hãy tìm phân phối của $\mathbf z(\gamma)$ và giá trị xấp xỉ của $\|\mathbf z(\gamma)\|$. Tại giá trị $\gamma$ nào chuẩn này nhỏ nhất?
    1. Hãy dùng :eqref:`eq_mdl-norm-concentration` để chặn xác suất trung điểm $\mathbf z(\tfrac12)$ có chuẩn ít nhất bằng $0.9\sqrt d$, tức chạm tới lớp vỏ $(1\pm 0.1)\sqrt d$ nơi các mã điển hình cư trú. Sau đó tính xác suất chính xác bằng $P(\chi^2_{512}\geq 2\cdot0.81\cdot512)$ đối với biến chi bình phương có 512 bậc tự do (`scipy.stats.chi2.sf`). Cận lý thuyết bị lỏng bao nhiêu bậc độ lớn?
    1. Nội suy cầu :cite:`White.2016` thay dây cung bằng cung tròn lớn

       $$\tilde{\mathbf z}(\gamma)=\frac{\sin((1-\gamma)\theta)}{\sin\theta}\,\mathbf z_1+\frac{\sin(\gamma\theta)}{\sin\theta}\,\mathbf z_2,$$

       trong đó $\theta$ là góc giữa $\mathbf z_1$ và $\mathbf z_2$. Hãy chứng minh $\|\tilde{\mathbf z}(\gamma)\|=r$ với mọi $\gamma$ khi $\|\mathbf z_1\|=\|\mathbf z_2\|=r$. Ở $d=512$, góc $\theta$ nhận giá trị xấp xỉ bằng bao nhiêu, và vì sao?
   :exlabel:`ex_mdl-concentration-generalization-latent-interpolation`

<!--en:bc8f83f3-->
1. [code] **Cận Chernoff cho đồng xu.** ● Gọi $\hat p$ là tỷ lệ mặt ngửa trong $n$ lần tung độc lập một đồng xu có xác suất ngửa $p$, và xét $a>p$.
    1. Hãy áp dụng phương pháp Chernoff :eqref:`eq_mdl-chernoff` cho $n\hat p$, biến có hàm sinh mômen $(1-p+pe^\lambda)^n$. Tối ưu hóa theo $\lambda$ và chứng minh $P(\hat p\geq a)\leq e^{-n\,D_{\textrm{KL}}(a\|p)}$, trong đó $D_{\textrm{KL}}(a\|p)=a\log\frac ap+(1-a)\log\frac{1-a}{1-p}$.
    1. Hãy chứng minh $D_{\textrm{KL}}(a\|p)\geq 2(a-p)^2$ bằng cách xét đạo hàm bậc hai theo $a$, qua đó thấy cận ở ý (a) không bao giờ yếu hơn một nhánh của cận Hoeffding. Tính giá trị cả hai số mũ tại $p=\tfrac12$ và $a=0.6$.
    1. Hãy thêm cột cận hai phía $2e^{-n\,D_{\textrm{KL}}(0.6\|0.5)}$ vào bảng của :numref:`subsec_mdl-tail-bounds-numerical` ứng với $n\in\{10,100,1000,5000\}$. Tỷ số giữa đuôi chính xác và cận này vẫn giảm theo $n$. Tỷ số đó co giãn theo $n$ theo quy luật nào, và quy luật ấy nói lên điều gì về thừa số bị mất đi trong phương pháp Chernoff?
   :exlabel:`ex_mdl-concentration-generalization-chernoff-coins`

<!--en:4a53418c-->
1. **Đuôi chi bình phương.** ● Phép chứng minh của :eqref:`eq_mdl-norm-concentration` dựa vào cận :eqref:`eq_mdl-chi2-mgf` cho $x^2-1$ với $x\sim\mathcal N(0,1)$ mà bài học chỉ phát biểu chưa chứng minh.
    1. Hãy chứng minh $\mathbb{E}[e^{\lambda(x^2-1)}]=e^{-\lambda}/\sqrt{1-2\lambda}$ với $\lambda<\tfrac12$ bằng cách thêm bớt bình phương đủ trong tích phân Gauss.
    1. Hãy khai triển $\log\mathbb{E}[e^{\lambda(x^2-1)}]$ thành chuỗi lũy thừa theo $2\lambda$ và chứng minh :eqref:`eq_mdl-chi2-mgf`. Chuỗi này bắt đầu từ số hạng bậc hai.
    1. Chứng minh của :eqref:`eq_mdl-norm-concentration` chọn $\lambda=\varepsilon/4$, chỉ hợp lệ khi $\varepsilon\leq 1$. Với $\varepsilon>1$, hãy đặt $\lambda=\tfrac14$ và chặn $P(\|\mathbf x\|^2\geq(1+\varepsilon)d)$. Kết quả thu được suy giảm theo $e^{-c\varepsilon^2}$ hay theo $e^{-c\varepsilon}$ theo $\varepsilon$, và nó thuộc chế độ nào của :eqref:`eq_mdl-subexponential-tail`?
   :exlabel:`ex_mdl-concentration-generalization-chi-square-tail`

<!--en:38ab07cc-->
1. [code] **Chuẩn kích hoạt qua các tầng sâu.** ● Xét mạng ReLU độ rộng $d$ và độ sâu $K$ không có hệ số điều chỉnh, $\mathbf h_k=\mathrm{ReLU}(\mathbf W_k\mathbf h_{k-1})$, có các trọng số rút độc lập từ $\mathcal N(0,2/d)$ (khởi tạo He, :numref:`sec_numerical_stability`). Đặt $\rho_k=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$. Cách chuẩn kích hoạt như thế dao động theo độ sâu và độ rộng đã được :citet:`Hanin.Nica.2020` phân tích chi tiết.
    1. Hãy chứng minh rằng khi biết $\mathbf h_{k-1}\ne\mathbf 0$, tỷ số $\rho_k$ có cùng phân phối với $\frac2d\sum_{j=1}^d\mathrm{ReLU}(g_j)^2$ với các biến độc lập $g_j\sim\mathcal N(0,1)$, bất kể hướng của $\mathbf h_{k-1}$. Từ đó kết luận $\mathbb{E}[\rho_k]=1$ và $\textrm{Var}(\rho_k)=5/d$, sử dụng $\mathbb{E}[g^2]=1$ và $\mathbb{E}[g^4]=3$.
    1. Hãy viết $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ thành tổng của $K$ số hạng độc lập (biến cố $\rho_k=0$ có xác suất $2^{-d}$ mỗi tầng; hãy bỏ qua nó). Khai triển $\log\rho$ tới bậc hai quanh $1$ rồi dự đoán kỳ vọng và phương sai của tổng này theo tỷ số $K/d$.
    1. Hãy mô phỏng $1{,}000$ mạng cho từng cặp độ rộng $d\in\{32,128\}$ và độ sâu $K\in\{1,10,50\}$, mỗi mạng nhận một đầu vào Gauss chuẩn tắc mới. Đối chiếu kỳ vọng và phương sai của $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ với kết quả ở ý (b), đồng thời báo cáo trung bình và trung vị của bản thân tỷ số $\|\mathbf h_K\|^2/\|\mathbf h_0\|^2$. Phép tính phương sai trong :numref:`sec_numerical_stability` cho $\mathbb{E}[\|\mathbf h_K\|^2/\|\mathbf h_0\|^2]=1$ ở mọi độ sâu. Hãy chạy lặp lại thí nghiệm tại $K=50$ và $d=32$ vài lần. Vì sao trung bình mẫu trên $1{,}000$ mạng lại phân tán rất rộng quanh $1$? Vì sao kỳ vọng không còn mô tả đúng một mạng điển hình ở chế độ đó?
   :exlabel:`ex_mdl-concentration-generalization-depth-norms`

<!--en:2c6ee064-->
1. [code] **Phép chiếu ngẫu nhiên bảo toàn khoảng cách.** ● Cho ma trận $\mathbf A\in\mathbb{R}^{k\times d}$ gồm các phần tử độc lập tuân theo $\mathcal N(0,1/k)$.
    1. Hãy chứng minh rằng với vector cố định $\mathbf v\neq\mathbf 0$, tỷ số $\|\mathbf A\mathbf v\|^2/\|\mathbf v\|^2$ có cùng phân phối với $\|\mathbf g\|^2/k$ trong đó $\mathbf g\sim\mathcal N(\mathbf 0,\mathbf I_k)$, nhờ vậy theo :eqref:`eq_mdl-norm-concentration` ta có $P(|\|\mathbf A\mathbf v\|/\|\mathbf v\|-1|\geq\varepsilon)\leq
       2e^{-k\varepsilon^2/8}$. Gợi ý: quay hệ trục sao cho $\mathbf v$ nằm dọc theo trục tọa độ đầu tiên.
    1. Với $n$ điểm, hãy áp dụng ý (a) cho $n(n-1)/2$ vector hiệu cùng với cận hợp. Chứng minh rằng mọi khoảng cách từng đôi đều được bảo toàn trong phạm vi hệ số nhân $1\pm\varepsilon$ với xác suất ít nhất $1-\delta$ một khi $k\geq(8/\varepsilon^2)\log(n^2/\delta)$ – một cận hoàn toàn không phụ thuộc vào $d$. Đây chính là bổ đề Johnson–Lindenstrauss. Hãy tính giá trị cận này cho $n=1{,}000$, $\varepsilon=0.3$ và $\delta=0.05$.
    1. Hãy kiểm chứng trên $1{,}000$ điểm Gauss chuẩn tắc trong không gian $d=2{,}000$ chiều. Chiếu xuống $k\in\{50,200,800\}$ và báo cáo độ méo lớn nhất $|\|\mathbf A(\mathbf x_i-\mathbf x_j)\|/\|\mathbf x_i-\mathbf x_j\|-1|$ trên toàn bộ các cặp, đặt cạnh mức dao động điển hình $1/\sqrt{2k}$. Hãy tính các khoảng cách từng đôi từ ma trận Gram qua công thức $\|\mathbf x_i-\mathbf x_j\|^2=\|\mathbf x_i\|^2+\|\mathbf x_j\|^2-2\,
       \mathbf x_i^\top\mathbf x_j$, thay vì phát rộng một mảng kích thước $1{,}000\times1{,}000\times2{,}000$. Giải thích tỷ số giữa hai con số thông qua tổng số cặp điểm. Ngay tại $k=200$, độ méo lớn nhất đã thấp hơn $\varepsilon=0.3$, trong khi ý (b) đòi hỏi $k$ lớn hơn nhiều. Phần nào của cận lý thuyết bị lỏng: hằng số 8 hay thừa số $\log n$?
   :exlabel:`ex_mdl-concentration-generalization-johnson-lindenstrauss`

<!--en:75b62b2d-->
1. **Bất đẳng thức Bernstein.** ● Cho biến quy tâm $X$ thỏa mãn $|X|\leq M$ và $\textrm{Var}(X)=\sigma^2$.
    1. Hãy chứng minh $\mathbb{E}[X^k]\leq\sigma^2M^{k-2}$ với mọi $k\geq2$, từ đó suy ra $\mathbb{E}[e^{\lambda X}]\leq1+\sigma^2(e^{\lambda M}-1-\lambda M)/M^2$ với mọi $\lambda>0$.
    1. Hãy chứng minh $e^u-1-u\leq u^2/(2(1-u/3))$ với $0\leq u<3$ bằng cách so sánh $u^k/k!$ với $(u^2/2)(u/3)^{k-2}$, tức sử dụng $k!\geq2\cdot3^{k-2}$. Kết hợp với $1+y\leq e^y$ để suy ra $\mathbb{E}[e^{\lambda X}]\leq\exp(\lambda^2\sigma^2/(2(1-\lambda M/3)))$ trên miền $0<\lambda<3/M$.
    1. Hãy áp dụng phương pháp Chernoff cho trung bình của $n$ biến như vậy tại $\lambda=t/c$, với $c=\sigma^2+Mt/3$. Kiểm tra rằng $\lambda<3/M$ và $1-\lambda M/3=\sigma^2/c$, rồi kết luận số mũ đúng bằng $-nt^2/(2c)$, qua đó chứng minh :eqref:`eq_mdl-bernstein`.
    1. Hãy chỉ ra rằng bất đẳng thức ở ý (b) biến $X$ thành biến dưới mũ theo nghĩa của :eqref:`eq_mdl-subexponential` với $\nu^2=2\sigma^2$ và $\alpha=2M/3$.
    1. Với $n=10{,}000$ và $\delta=0.05$, hãy chỉ ra rằng cận Bernstein yếu hơn cận Hoeffding tại phương sai trường hợp xấu nhất $\sigma^2=\tfrac14$ của biến nhị phân 0/1. Dưới mức phương sai nào thì cận Bernstein thắng thế, và ngưỡng đó tương ứng với những tỷ lệ lỗi nào?
   :exlabel:`ex_mdl-concentration-generalization-bernstein`

<!--en:f64ec8df-->
[Thảo luận](https://d2l.discourse.group/t/36834)

<!--en:7d99d695-->
Bất đẳng thức tập trung và độ đo nhiều chiều<br>**phương pháp Chernoff · cận Hoeffding và Bernstein · đuôi dưới Gauss và dưới mũ · vỏ cầu Gauss mỏng · tính gần trực giao**

<!--en:06612cd9-->
::: {.slide title="830 lỗi trong 10 000 ảnh: có tin được trung bình mẫu không?"}

<!--en:25d9aa8a-->
[Động lực và bài toán cốt lõi]{.kicker}

<!--en:dab830e9-->
- **CLT tiệm cận ($\pm 0.54\%$ ở mức $95\%$):** Hẹp, nhưng chỉ chính xác khi $n \to \infty$ và phải thay thế trực tiếp $\hat{\sigma}$.

<!--en:c93660e1-->
- **Đuôi đa thức Chebyshev ($\sigma^2 / nt^2 \le \delta$):** Cho $\pm 2.24\%$ tại $\delta = 0.05$, nhưng phình lên mức vô dụng **$\pm 500\%$** tại $\delta = 10^{-6}$.

<!--en:ee74bb73-->
- **Tập trung hàm mũ (Hoeffding và Bernstein):** Chứng nhận **$\pm 1.36\%$** tại $\delta = 0.05$ và **$\pm 2.69\%$** tại $\delta = 10^{-6}$ (được Bernstein có xét phương sai siết chặt còn **$\pm 0.79\%$** và **$\pm 1.66\%$**).

<!--en:043e3df1-->
::: {.slide title="Vì sao đuôi đa thức của Chebyshev không đủ dùng"}

<!--en:ef71b7c8-->
[Suy giảm đa thức so với suy giảm hàm mũ]{.kicker}

<!--en:4d7da2fb-->
Áp dụng bất đẳng thức Markov cho bình phương độ lệch $(\bar{X} - \mu)^2$ dẫn tới bất đẳng thức Chebyshev $P(\lvert\bar{X} - \mu\rvert \ge t) \le \frac{\sigma^2}{nt^2}$, chỉ giảm theo $1/n$. Đối chiếu cận $25/n$ của Chebyshev với đuôi nhị thức chính xác $P(\lvert\hat{p} - 0.5\rvert \ge 0.1)$ cho $n$ lần tung đồng xu cân bằng phơi bày khoảng cách khổng lồ:

<!--en:c56bfa83-->
- **Lỏng tám bậc độ lớn tại $n = 1{,}000$:** Đuôi chính xác bằng $2.7 \times 10^{-10}$ trong khi Chebyshev cho phép $2.5 \times 10^{-2}$; tới $n = 5{,}000$, khoảng cách vọt lên $42$ bậc độ lớn.

<!--en:0c067d13-->
- **Vì sao hai mômen là chưa đủ:** Chebyshev chặt đối với các phân phối rời rạc ba điểm; muốn vượt tốc độ $1/n$ buộc phải khai thác đồng thời *tất cả* các mômen bậc cao qua hàm sinh mômen.

<!--en:d4f3ac01-->
::: {.slide title="Phương pháp Chernoff: các hàm trội mũ"}

<!--en:4493de6f-->
[Huy động mọi mômen cùng lúc]{.kicker}

<!--en:dc12ae90-->
- **Chặn trên hàm chỉ báo bước nhảy:** Mọi hàm không âm $g(x) \ge \mathbf{1}\{x \ge t\}$ đều thỏa mãn $P(X \ge t) \le \mathbb{E}[g(X)]$. Markov dùng $x/t$, Chebyshev dùng $(x/t)^2$, còn Chernoff dùng $e^{\lambda(x-t)}$ với $\lambda > 0$:
  $$P(X \ge t) = P\bigl(e^{\lambda X} \ge e^{\lambda t}\bigr) \le \inf_{\lambda > 0}\, e^{-\lambda t}\,\mathbb{E}\bigl[e^{\lambda X}\bigr]$$

<!--en:9de8a3fa-->
- **Tổng độc lập nhân tử hóa thành tích:** Với $X_1, \dots, X_n$ độc lập và $S = \sum_{i=1}^n X_i$, $\mathbb{E}[e^{\lambda S}] = \prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$, biến số mũ thành tổng của $n$ số hạng.

<!--en:342228b7-->
::: {.slide title="Thiết lập chi tiết: đuôi hàm mũ của đồng xu cân bằng"}

<!--en:b20cf19b-->
[Chernoff trên các lần tung đồng xu quy tâm]{.kicker}

<!--en:7d72fb04-->
- **1. Cận MGF một lần tung:** Với $Z_i \in \{-\frac{1}{2}, +\frac{1}{2}\}$, $\mathbb{E}[e^{\lambda Z_i}] = \cosh(\lambda/2) \le e^{\lambda^2/8}$ vì $(2k)! \ge 2^k k!$.

<!--en:8ec68eeb-->
- **2. Nhân tử hóa và tối ưu:** Áp dụng Chernoff lên $\sum_{i=1}^n Z_i \ge nt$ cho $\exp(-\lambda nt + n\lambda^2/8)$, đạt cực tiểu tại đỉnh $\lambda^* = 4t$ để thu được $e^{-2nt^2}$.

<!--en:6eb220c6-->
::: {.slide title="Bổ đề Hoeffding cho biến bị chặn tổng quát"}

<!--en:fa12bedd-->
[Chặn hàm sinh tích lũy]{.kicker}

<!--en:5b9d4717-->
- **Phương sai cực đại trên $[a, b]$:** Mọi phân phối trên $[a, b]$ đều thỏa mãn $\operatorname{Var}(Y) \le (b-a)^2/4$.

<!--en:0b1ddfec-->
- **Cận độ cong nghiêng mũ:** Hàm log-MGF $\psi(\lambda) = \log \mathbb{E}[e^{\lambda X}]$ có $\psi(0) = \psi'(0) = 0$ và đạo hàm bậc hai $\psi''(\lambda) = \operatorname{Var}_{q_\lambda}(X) \le (b-a)^2/4$, nên định lý Taylor cho $\psi(\lambda) \le \lambda^2(b-a)^2/8$.

<!--en:e9f994a0-->
::: {.slide title="Bất đẳng thức Hoeffding cho tổng độc lập bị chặn"}

<!--en:d72cf239-->
[Đảm bảo đuôi mẫu hữu hạn]{.kicker}

<!--en:1fa03902-->
Áp dụng phương pháp Chernoff kèm bổ đề Hoeffding cho các biến ngẫu nhiên độc lập $X_1, \dots, X_n \in [a, b]$ và cực tiểu hóa $-\lambda nt + \frac{n\lambda^2(b-a)^2}{8}$ tại $\lambda^* = \frac{4t}{(b-a)^2}$ thiết lập **bất đẳng thức Hoeffding**:

<!--en:dc57133f-->
- **Không giả thiết phân phối nào ngoài tính bị chặn và độc lập:** Đúng tại mọi cỡ mẫu hữu hạn $n$ mà không cần biết phương sai thật hay viện dẫn định lý giới hạn trung tâm.

<!--en:b67b4fff-->
- **Mở rộng khác biên độ:** Khi các biến quy tâm độc lập thỏa mãn $Y_i \in [a_i, b_i]$, tích các cận MGF riêng lẻ thay $n(b-a)^2$ bằng $\sum_{i=1}^n (b_i - a_i)^2$:
  $$P\Biggl(\Biggl\lvert\sum_{i=1}^n Y_i\Biggr\rvert \ge s\Biggr) \le 2\exp\!\left(-\frac{2s^2}{\sum_{i=1}^n (b_i - a_i)^2}\right)$$

<!--en:6a149c06-->
::: {.slide title="Tính cỡ tập kiểm tra bằng khoảng tin cậy Hoeffding"}

<!--en:a4984420-->
[Độ phức tạp mẫu của bước đánh giá]{.kicker}

<!--en:d3343867-->
Đặt xác suất thất bại $2\exp\bigl(-\frac{2nt^2}{(b-a)^2}\bigr) = \delta$ rồi giải theo nửa độ rộng $t$ hoặc cỡ mẫu $n$ mang lại đảm bảo mẫu hữu hạn chặt chẽ với xác suất ít nhất $1 - \delta$:

<!--en:e3f67938-->
- **Tính cỡ tập kiểm tra chuẩn ($[a,b] = [0,1]$):** Chứng nhận tỷ lệ lỗi sai khác trong khoảng $t = \pm 0.01$ ($1\%$) ở độ tin cậy $95\%$ ($\delta = 0.05$) đòi hỏi $n = \frac{\log 40}{2 \cdot 10^{-4}} = 18{,}445$ mẫu kiểm tra (gấp đôi con số Gauss tiệm cận $9{,}604$).

<!--en:8f711513-->
- **Chi phí logarit cho độ tin cậy cực cao:** Nâng độ tin cậy từ $\delta = 0.05$ lên $\delta = 10^{-6}$ chỉ làm tăng $\log(2/\delta)$ chưa tới $4\times$ ($n = 72{,}544$ mẫu), trong khi tỷ lệ $1/\delta$ của Chebyshev đòi tới $2.5 \times 10^9$ mẫu.

<!--en:75c18040-->
::: {.slide title="Cuộc đua xác suất đuôi bằng mã: nhị thức chính xác so với Hoeffding"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:c461ed69-->
- **Suy giảm hàm mũ song song:** Trên trục logarit, cận Hoeffding $2e^{-2nt^2}$ và đuôi nhị thức chính xác vạch thành hai đường thẳng gần như song song.

<!--en:2fc78b09-->
- **Tốc độ suy giảm mỗi lần tung:** Cận Hoeffding giảm $2t^2 = 0.0200$ nat mỗi lần tung, khớp tốc độ KL Cramér–Chernoff chính xác $D_{\mathrm{KL}}(0.6 \,\|\, 0.5) = 0.0201$ nat mỗi lần tung trong phạm vi $1\%$.

<!--en:7a92d8e3-->
- **Chế độ $n$ nhỏ ($n \le 13$):** Với $9$ mặt ngửa trong $13$ lần tung ($t = 2.5/13$), Hoeffding cho $0.77$ và đuôi chính xác là $0.27$: không bất đẳng thức nào tạo ra được bằng chứng từ $13$ lần tung.

<!--en:dae5ad76-->
::: {.slide title="Biến ngẫu nhiên dưới Gauss và tham số đại diện phương sai"}

<!--en:0478e0c1-->
[Tổng quát hóa vượt khỏi miền giá trị bị chặn]{.kicker}

<!--en:ca128365-->
Phép chứng minh của Hoeffding chỉ cần MGF quy tâm bị chặn trên bởi một MGF Gauss. Biến ngẫu nhiên $X$ là **dưới Gauss** với *tham số đại diện phương sai* $\sigma^2$ nếu:

<!--en:c631f2bb-->
- **Các họ dưới Gauss kinh điển:** (1) $\mathcal{N}(\mu, \sigma^2)$ có tham số đại diện $\sigma^2$ đạt dấu bằng; (2) mọi biến bị chặn $X \in [a,b]$ có tham số đại diện $\sigma^2 = (b-a)^2/4$ theo bổ đề Hoeffding; (3) dấu Rademacher $\xi \in \{-1, +1\}$ có tham số đại diện $\sigma^2 = 1$.

<!--en:26d0b8e1-->
- **Bảo toàn qua phép lấy trung bình:** Nếu $X_1, \dots, X_n$ độc lập và dưới Gauss tham số $\sigma^2$, thì $\bar{X}$ dưới Gauss tham số $(\sigma^2/n)$ và thỏa mãn $P(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t) \le 2e^{-nt^2/(2\sigma^2)}$.

<!--en:af786b82-->
- **Vì sao $\sigma^2$ chỉ là đại diện:** Khai triển hai vế tới $O(\lambda^2)$ cho thấy $\operatorname{Var}(X) \le \sigma^2$; với mất mát $0/1$ có $2\%$ lỗi, $\operatorname{Var}(X) = 0.0196$ nhỏ hơn $12.7\times$ so với đại diện xấu nhất $1/4$ của Hoeffding.

<!--en:0aab8484-->
::: {.slide title="Vì sao bình phương biến Gauss chỉ là dưới mũ"}

<!--en:0142611c-->
[Cận MGF hai chế độ]{.kicker}

<!--en:19a017c3-->
- **Cực điểm của MGF tại $\lambda = 1/2$:** Với $x_i \sim \mathcal{N}(0, 1)$, $\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = e^{-\lambda}/\sqrt{1 - 2\lambda}$ bùng nổ tại $\lambda \ge 1/2$, nên chỉ bị chặn bởi $e^{\lambda^2\nu^2/2}$ bên trong cửa sổ $|\lambda| \le 1/\alpha$.

<!--en:37ac7479-->
- **Hai chế độ đuôi:** Đuôi Gauss không ràng buộc $e^{-nt^2/(2\nu^2)}$ khi $t \le \nu^2/\alpha$ nhỏ; đuôi hàm mũ ghim tại biên $e^{-nt/(2\alpha)}$ khi $t > \nu^2/\alpha$ lớn.

<!--en:297be539-->
::: {.slide title="Bất đẳng thức Bernstein: khai thác phương sai nhỏ"}

<!--en:3e831985-->
[Tập trung có xét phương sai]{.kicker}

<!--en:b1253bc2-->
Khi các biến bị chặn $\lvert X_i - \mathbb{E}[X_i]\rvert \le M$ đồng thời có phương sai nhỏ $\operatorname{Var}(X_i) \le \sigma^2 \ll M^2$, **bất đẳng thức Bernstein** theo dõi cả hai mômen để nối liền chế độ dưới Gauss và chế độ dưới mũ:

<!--en:f1a42811-->
- **Thu hẹp khoảng cách tới CLT:** Tại tỷ lệ lỗi $2\%$ trên $n = 10{,}000$ ảnh, giải phương trình điểm bất động với phương sai thật trường hợp xấu nhất $(\hat{p}+t)(1-\hat{p}-t)$ cho nửa độ rộng đảm bảo chặt **$\pm 0.43\%$**, chặt hơn gấp $3\times$ so với $\pm 1.36\%$ của Hoeffding.

<!--en:41b499c0-->
::: {.slide title="Nghịch lý nhiều chiều: đỉnh rỗng của phân phối Gauss"}

<!--en:8f65deb7-->
[Tập trung độ đo trong R^d]{.kicker}

<!--en:1ecc0192-->
- **$\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{784})$ thực sự nằm ở đâu?** Dù hàm mật độ $(2\pi)^{-d/2}e^{-\|\mathbf{x}\|^2/2}$ đạt cực đại ngay tại gốc tọa độ $\mathbf{0}$, xác suất rơi vào trong khoảng cách $14$ quanh gốc chỉ là $\approx 10^{-110}$.

<!--en:28b6c3fe-->
- **Mật độ đấu với thể tích mặt cầu:** Lấy tích phân theo các lớp vỏ cầu bán kính $r = \|\mathbf{x}\|$ nhân mật độ suy giảm $e^{-r^2/2}$ với diện tích mặt cầu tăng bùng nổ $\propto r^{d-1}$:
  $$p(r) \propto r^{d-1}e^{-r^2/2}$$

<!--en:6e4a417a-->
- **Lớp vỏ cầu mỏng:** Mật độ bán kính đạt đỉnh tại $r_{\mathrm{mode}} = \sqrt{d - 1} \approx \sqrt{d}$. Ở $d = 784$, gần như toàn bộ khối lượng xác suất nằm gọn trong lớp vỏ mỏng bán kính $\sqrt{784} = 28.0 \pm 0.7$.

<!--en:a6f048e8-->
::: {.slide title="Định lý: sự tập trung của chuẩn Euclid"}

<!--en:6fd8061f-->
[Cận vỏ cầu mỏng]{.kicker}

<!--en:36ddef04-->
Xem $\frac{1}{d}\|\mathbf{x}\|^2 = \frac{1}{d}\sum_{i=1}^d x_i^2$ là trung bình mẫu của $d$ bình phương biến Gauss độc lập sẽ biến hình học nhiều chiều thành một bất đẳng thức tập trung:

<!--en:5f353713-->
1. **Các tọa độ dưới mũ:** Khai triển chuỗi lũy thừa cho thấy $\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = \frac{e^{-\lambda}}{\sqrt{1-2\lambda}} \le e^{2\lambda^2}$ với $\lvert\lambda\rvert \le \frac{1}{4}$, nên mỗi $x_i^2$ là biến dưới mũ tham số $(\nu = 2, \alpha = 4)$.

<!--en:088875f2-->
2. **Sự tập trung của bình phương chuẩn:** Áp dụng cận đuôi dưới mũ với $n = d$ và $t = \varepsilon \le 1$ cho $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|^2}{d} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2\exp\bigl(-\frac{d}{2}\min(\frac{\varepsilon^2}{4}, \frac{\varepsilon}{4})\bigr) = 2e^{-d\varepsilon^2/8}$.

<!--en:fce6c448-->
3. **Từ bình phương chuẩn sang chuẩn:** Đặt $z = \|\mathbf{x}\|/\sqrt{d} \ge 0$, bất cứ khi nào $\lvert z - 1\rvert \ge \varepsilon$ ta đều có $\lvert z^2 - 1\rvert = \lvert z - 1\rvert(z + 1) \ge \varepsilon$ do $z + 1 \ge 1$.

<!--en:1a7c2330-->
::: {.slide title="Độ dày lớp vỏ cầu không đổi qua mọi số chiều"}

<!--en:4c33ac31-->
[Độ dày O(1) tại bán kính sqrt(d)]{.kicker}

<!--en:adabf65b-->
Lớp vỏ cầu quanh bán kính $\sqrt{d}$ dày bao nhiêu? Vì $\mathbb{E}[x_i^4] = 3$, mỗi bình phương tọa độ có phương sai $\operatorname{Var}(x_i^2) = 3 - 1 = 2$, suy ra $\operatorname{Var}(\|\mathbf{x}\|^2) = 2d$. Tuyến tính hóa căn bậc hai quanh $d$ cho thấy độ dày lớp vỏ hoàn toàn độc lập với số chiều:

<!--en:2e9293c4-->
::: {.slide title="Tính gần trực giao của các vector ngẫu nhiên nhiều chiều"}

<!--en:9c71e6d5-->
[Góc trong không gian nhiều chiều]{.kicker}

<!--en:d40c5224-->
- **Hoeffding khác biên độ:** Với vector đơn vị $\mathbf{u}$ và dấu ngẫu nhiên $\mathbf{x} \in \{\pm 1\}^d$, $Y_i = u_i x_i \in [-|u_i|, |u_i|]$ có $\sum (2|u_i|)^2 = 4$, giữ $\langle\mathbf{x}, \mathbf{u}\rangle = O(1)$ trong khi $\|\mathbf{x}\| = \sqrt{d}$.

<!--en:14e713ce-->
- **Mốc chuẩn embedding ($d = 784$):** Các vector ngẫu nhiên có $\mathrm{sd}(\cos) = 1/\sqrt{784} = 0.036$ ($90^\circ \pm 2.1^\circ$), nên $\cos = 0.30$ là tín hiệu mạnh tới $>8\sigma$.

<!--en:3a081a62-->
::: {.slide title="Nhồi số lượng hàm mũ các vector tựa trực giao"}

<!--en:080ca3c6-->
[Cận hợp trong R^d]{.kicker}

<!--en:6122c253-->
- **Sức chứa trực giao ngặt so với tựa trực giao:** Trực giao ngặt ($\cos = 0$) chỉ chứa tối đa $m = d$ vector trong $\mathbb{R}^d$.

<!--en:0be357c1-->
- **Không gian hàm mũ trong $\mathbb{R}^{784}$:** Chỉ cần nới lỏng $|\cos| < \varepsilon$ đã nhồi được $m \approx 570$ vector ở $\varepsilon = 0.2$ và **$m \approx 10^7$ vector** ở $\varepsilon = 0.3$ ($\delta = 0.05$).

<!--en:0a1541d6-->
::: {.slide title="Sụp đổ độ tương phản khoảng cách Euclid từng đôi"}

<!--en:c7cd27e8-->
[Lời nguyền số chiều đối với láng giềng gần nhất]{.kicker}

<!--en:0e182179-->
Với hai vector Gauss độc lập $\mathbf{x}, \mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$, hiệu của chúng tuân theo $\mathbf{x} - \mathbf{y} \sim \mathcal{N}(\mathbf{0}, 2\mathbf{I}_d)$, nên $\|\mathbf{x} - \mathbf{y}\| / \sqrt{2d}$ tập trung quanh $1$ với đuôi $2e^{-d\varepsilon^2/8}$:

<!--en:23e97b6c-->
- **Mọi điểm ngẫu nhiên trở nên cách đều nhau:** Nhờ cận hợp trên $\binom{n}{2}$ cặp, toàn bộ khoảng cách từng đôi giữa $n$ điểm ngẫu nhiên đều nằm trong $(1 \pm \varepsilon)\sqrt{2d}$ một khi $d \ge \frac{8}{\varepsilon^2}\log(n^2/\delta)$. Tại $d = 2000$, điểm xa nhất trong $200$ láng giềng ngẫu nhiên chỉ xa hơn điểm gần nhất đúng $8\%$.

<!--en:a21608bc-->
::: {.slide title="Hệ quả 1: khởi tạo trọng số qua chiều sâu"}

<!--en:d2b593aa-->
[Dao động của khởi tạo LeCun và He]{.kicker}

<!--en:73ae2fbd-->
- **Dao động một tầng:** Dưới khởi tạo He ($W_{ij} \sim \mathcal{N}(0, 2/d)$), một tầng ReLU độ rộng $d$ dao động chuẩn ở mức $\operatorname{sd}(\rho_k) = \sqrt{5/d} \approx 10\%$ tại $d = 512$.

<!--en:94c20c94-->
- **Tỷ số sâu–rộng $K/d$:** Qua độ sâu $K$, $\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$, đòi hỏi $K \ll d$ (hoặc dùng chuẩn hóa theo tầng / kết nối tắt) để ngăn trôi chuẩn.

<!--en:3c004577-->
::: {.slide title="Bổ đề Johnson–Lindenstrauss và cung cầu tiềm ẩn"}

<!--en:3a8e1700-->
[Phép chiếu ngẫu nhiên và nội suy mô hình sinh]{.kicker}

<!--en:dabb05d0-->
- **Phép chiếu Johnson–Lindenstrauss:** Ma trận ngẫu nhiên $\mathbf{A} \in \mathbb{R}^{k \times d}$ gồm các phần tử $\mathcal{N}(0, 1/k)$ bảo toàn mọi khoảng cách từng đôi giữa $n$ điểm trong phạm vi $1 \pm \varepsilon$ ngay khi $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ (không phụ thuộc $d$).

<!--en:8d89c60e-->
- **Nội suy cầu (Slerp) so với nội suy tuyến tính:** Vì $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ có chuẩn $\approx \sqrt{d}$ và góc $\theta \approx 90^\circ$, trung điểm tuyến tính của chúng chỉ có chuẩn $\sqrt{d/2} \approx 0.71\sqrt{d}$ (lọt vào vùng ruột rỗng), trong khi Slerp giữ quỹ đạo nằm nguyên trên lớp vỏ huấn luyện $\sqrt{d}$.

<!--en:7defc6e1-->
::: {.slide title="Cạm bẫy: cận một trung bình thất bại sau bước tuyển chọn"}

<!--en:112320e6-->
[Cầu nối sang hội tụ đều]{.kicker}

<!--en:e7b1ad81-->
Mọi bất đẳng thức tập trung trong mục này (Hoeffding, Bernstein và các cận chuẩn dưới mũ) đều tựa trên một giả thiết then chốt:

<!--en:364316d4-->
**Giả thiết biến cố định:** Biến ngẫu nhiên đem lấy trung bình (bộ phân loại $f$ trên tập kiểm tra, hay vector $\mathbf{v}$ đem chiếu) bắt buộc phải được chọn và chốt cố định **trước khi** rút mẫu ngẫu nhiên $S$.

<!--en:52e80efc-->
- **Điều gì xảy ra trong huấn luyện và lựa chọn mô hình?** Thuật toán học nhìn vào tập dữ liệu $S$, chấm điểm hàng nghìn hoặc vô hạn hàm ứng viên $f \in \mathcal{F}$, rồi chọn kẻ chiến thắng thực nghiệm $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$.

<!--en:6309428f-->
- **Độ chệch tuyển chọn của phép lấy cực tiểu:** Ngay cả khi mọi ứng viên đều có rủi ro thật $R(f) = 0.5$, ứng viên thấp nhất trong $1{,}000$ trung bình thực nghiệm trên $n = 100$ mẫu vẫn rơi có hệ thống quanh mức $0.34$. Muốn chứng nhận lựa chọn phụ thuộc dữ liệu $\hat{f}$ phải dùng **hội tụ đều** trên toàn bộ lớp hàm $\mathcal{F}$ (§{sec_mdl-generalization-bounds}).

<!--en:6b26f071-->
::: {.slide title="So sánh các cận đuôi tập trung"}

<!--en:c231a18c-->
[Markov, Chebyshev, Hoeffding, Bernstein, dưới mũ]{.kicker}

<!--en:09ad8349-->
- **Đa thức so với hàm mũ:** Markov ($1/\delta$) và Chebyshev ($1/(\delta t^2)$) chỉ dùng một hoặc hai mômen nên phình to khi $\delta$ nhỏ.

<!--en:2eca162f-->
- **Đuôi hàm mũ dựa trên MGF:** Các cận dưới mũ, Hoeffding và Bernstein huy động mọi mômen qua $e^{\lambda X}$, giúp cỡ mẫu chỉ tăng theo logarit $\log(2/\delta)$.

<!--en:ad068ac1-->
- **Nhận biết phương sai:** Bernstein thay bình phương biên độ xấu nhất $(b-a)^2$ của Hoeffding bằng phương sai thật $\sigma^2$.

<!--en:650b2a69-->
::: {.slide title="Kiểm tra khái niệm: tập trung và không gian nhiều chiều"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:9fe435dd-->
1. **Tính cỡ tập kiểm tra ở độ tin cậy $99\%$:** Dùng bất đẳng thức Hoeffding cho mất mát phân loại $0/1$, cần bao nhiêu mẫu kiểm tra tách riêng để bảo đảm độ chính xác thực nghiệm nằm trong khoảng $\pm 1\%$ ($t = 0.01$) quanh độ chính xác thật với độ tin cậy $99\%$ ($\delta = 0.01$)?

<!--en:2ccf0686-->
2. **Trung điểm dây cung tiềm ẩn so với vỏ cầu:** Hai vector tiềm ẩn độc lập $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{512})$ được lấy trung bình tuyến tính tạo thành trung điểm $\mathbf{z}_{\mathrm{mid}} = \frac{1}{2}(\mathbf{z}_1 + \mathbf{z}_2)$. Chuẩn Euclid điển hình của $\mathbf{z}_1$, $\mathbf{z}_2$ và $\mathbf{z}_{\mathrm{mid}}$ bằng bao nhiêu?

<!--en:2c616021-->
3. **Vì sao Bernstein vượt xa Hoeffding khi tỷ lệ lỗi thấp:** Với bộ phân loại có tỷ lệ lỗi $1\%$ trên $n = 10{,}000$ ảnh, vì sao khoảng tin cậy Hoeffding rộng hơn gấp $3\times$ so với khoảng Bernstein?

<!--en:557b98b6-->
**Đáp án:**

<!--en:9f10097e-->
1. $n \ge \frac{\log(2/\delta)}{2t^2} = \frac{\log(200)}{2 \times 10^{-4}} \approx \frac{5.2983}{0.0002} = 26{,}492$ mẫu kiểm tra.

<!--en:32922eda-->
2. Các mẫu rút điển hình có $\|\mathbf{z}_1\| \approx \|\mathbf{z}_2\| \approx \sqrt{512} \approx 22.6 \pm 0.7$, trong khi $\mathbf{z}_{\mathrm{mid}} \sim \mathcal{N}(\mathbf{0}, \frac{1}{2}\mathbf{I}_{512})$ có chuẩn điển hình $\sqrt{256} = 16.0 \pm 0.5$, nằm thấp hơn lớp vỏ huấn luyện tới hơn $9$ độ lệch chuẩn độ dày vỏ.

<!--en:6e025eb4-->
3. Hoeffding chặn mọi biến trên $[0,1]$ bằng tham số đại diện phương sai xấu nhất $\sigma^2 = 1/4 = 0.25$ (chỉ đạt tại $p = 0.5$), trong khi Bernstein dùng phương sai Bernoulli thật $\sigma^2 = 0.01 \times 0.99 \approx 0.01$, nhỏ hơn tới $25\times$.

<!--en:9a38c6d0-->
::: {.slide title="Tóm tắt: bất đẳng thức tập trung và hình học nhiều chiều"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:f932efc8-->
| Khái niệm | Dạng toán học | Vai trò trong thống kê và học sâu |

<!--en:dd3c7004-->
| **Phương pháp Chernoff** | $P(S \ge nt) \le \inf_{\lambda > 0} e^{-\lambda nt}\prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$ | Biến tổng độc lập thành tích các MGF để đạt tốc độ suy giảm hàm mũ |

<!--en:067ca1ef-->
| **Bất đẳng thức Hoeffding** | $\lvert\bar{X} - \mu\rvert \le (b-a)\sqrt{\frac{\log(2/\delta)}{2n}}$ với xác suất $\ge 1-\delta$ | Thanh sai số mẫu hữu hạn phi phân phối; $\log(1/\delta)$ mở đường cho cận hợp |

<!--en:1858ddd2-->
| **Bất đẳng thức Bernstein** | $P(\lvert\bar{X} - \mu\rvert \ge t) \le 2\exp\!\left(-\frac{nt^2}{2(\sigma^2 + Mt/3)}\right)$ | Siết chặt khoảng tin cậy khi phương sai lỗi $\sigma^2 \ll (b-a)^2/4$ |

<!--en:c29b407a-->
| **Vỏ cầu mỏng Gauss** | $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|}{\sqrt{d}} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2e^{-d\varepsilon^2/8}$; $\operatorname{sd}(\|\mathbf{x}\|) \approx \frac{1}{\sqrt{2}}$ | $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ cư trú trên vỏ cầu bán kính $\sqrt{d}$, độ dày $O(1)$; đòi hỏi nội suy Slerp |

<!--en:ec227f4e-->
| **Tính gần trực giao** | $P(\lvert\cos(\mathbf{x}, \mathbf{u})\rvert \ge \varepsilon) \le 2e^{-d\varepsilon^2/2}$ | Nhồi được số lượng hàm mũ ($e^{d\varepsilon^2/4}$) hướng tựa trực giao vào $\mathbb{R}^d$ |

<!--en:e2b04a0d-->
| **Chiều sâu và phép chiếu ngẫu nhiên** | $\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$; JL $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ | Lý giải vì sao khởi tạo He cần $K \ll d$ và vì sao $O(\log n)$ chiều chiếu bảo toàn khoảng cách |
