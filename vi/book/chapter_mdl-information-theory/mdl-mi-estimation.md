<!--en:b9c1626a-->
# Ước lượng thông tin tương hỗ

<!--en:0ace983f-->
Mọi giá trị thông tin tương hỗ mà chúng ta tính toán cho tới nay đều xuất phát từ hàm mật độ đồng thời dạng đóng. Trong thực tế, dữ liệu không bao giờ đi kèm mật độ cho sẵn. Thay vào đó, ta chỉ được cung cấp một tập hợp các cặp dữ liệu, chẳng hạn các câu nói kèm bản phiên âm hoặc các truy vấn tìm kiếm kèm tài liệu trả lời chúng, và chỉ từ những mẫu ấy ta muốn lượng hóa xem một thành phần của cặp tiết lộ bao nhiêu thông tin về thành phần kia. Học biểu diễn còn đẩy bài toán đi xa hơn một bước: nó huấn luyện mô hình sao cho lượng thông tin chia sẻ đó càng lớn càng tốt, biến chính phép ước lượng thành hàm mục tiêu huấn luyện.

<!--en:a1a90e6b-->
Một hàm mất mát tương phản quen thuộc giúp làm rõ thách thức này. Các hệ thống như SimCLR và CLIP huấn luyện trên các cặp *góc nhìn* của cùng một mẫu dữ liệu, chẳng hạn hai mảnh cắt ngẫu nhiên từ cùng một bức ảnh hoặc một bức ảnh ghép cặp với chú thích của nó. Khi biết một góc nhìn, mô hình học cách nhận diện đúng bạn cặp thực sự của nó giữa một batch các ứng viên, ví dụ $128$ ứng viên, thông qua cực tiểu hóa mất mát entropy chéo mang tên mất mát InfoNCE. Các bài báo thường lấy $\ln 128 = 4.85$ trừ đi giá trị mất mát này rồi báo cáo hiệu số đó là thông tin tương hỗ giữa hai góc nhìn. Thế nhưng hiệu số ấy không bao giờ vượt quá $4.85$ nat, bất kể hai góc nhìn thực sự chia sẻ nhiều thông tin đến đâu: một mô hình luôn chọn đúng bạn cặp ở mọi lần thử mới chỉ chứng minh được rằng nó phân biệt được $128$ ứng viên. Vì ta vừa huấn luyện mô hình trên các đại lượng như vậy vừa diễn giải chúng như những phép đo, ta cần phân biệt rạch ròi giữa một phép đo thực thụ với một cận dưới, đồng thời tách biệt độ hụt của cận với lỗi của mô hình học được.

<!--en:6779c040-->
Có hai hướng chính để ước lượng thông tin tương hỗ từ mẫu dữ liệu. Hướng tiếp cận trực tiếp đếm số mẫu rơi vào các ô biểu đồ tần suất hoặc các miền láng giềng gần nhất; cách này hoạt động tốt khi lượng thông tin nhỏ giữa các biến ít chiều, nhưng thất bại trên các vector nhiều chiều. Hướng tiếp cận thứ hai thay các hàm mật độ chưa biết bằng một mô hình học được, sắp đặt sao cho kỳ vọng thu được là một cận dưới của $I(X; Y)$, rồi cực đại hóa cận dưới đó. Hai kết quả làm điểm tựa cho các tiểu mục còn lại của mục này: giới hạn cơ bản đối với điều mà bất kỳ bộ ước lượng nào có thể đảm bảo khi không đặt giả định về phân phối (:numref:`subsec_mdl-mi-distribution-free`), và cận biến phân đứng sau mất mát InfoNCE cùng mức trần logarit của nó (:numref:`sec_mdl-infonce`).

<!--en:c6e8ed9c-->
## Cặp biến có thông tin tương hỗ đã biết

<!--en:4c163f0c-->
Để đánh giá công bằng một bộ ước lượng, ta cần một chuẩn đối chiếu có thông tin tương hỗ chính xác đã biết trước. Xuyên suốt mục này, ta dùng cặp phân phối Gauss hai biến chuẩn từ :numref:`subsec_mdl-mi-gaussian` với hệ số tương quan $\rho$, có thông tin tương hỗ chia sẻ tính bằng

<!--en:e6dcafb0-->
nat: đạt $0.83$ nat tại $\rho = 0.9$ và $1.96$ nat tại $\rho = 0.99$. Toàn bộ logarit trong mục này đều là logarit tự nhiên.

<!--en:77ddf4be-->
Các cận biến phân mà ta sắp thiết lập dựa trên *thông tin tương hỗ điểm* (:numref:`subsec_mdl-pmi`), $\textrm{pmi}(x, y) = \log \frac{p(x, y)}{p(x)\,p(y)}$, đo mức độ một cặp cụ thể $(x, y)$ dễ xảy ra hơn bao nhiêu dưới phân phối đồng thời so với khi hai biến độc lập. Với cặp Gauss chuẩn đang xét, pmi là một hàm bậc hai đơn giản:

<!--en:8d2cdde1-->
Hai đồng nhất thức suy ra ngay lập tức từ định nghĩa này. Thứ nhất, lấy trung bình $\textrm{pmi}(x, y)$ trên các cặp rút từ phân phối đồng thời cho ta $I(X; Y)$. Thứ hai, lấy trung bình hàm mũ của nó là $e^{\textrm{pmi}(x, y)}$ trên các mẫu rút *độc lập* của $x$ và $y$ cho giá trị bằng $1$, vì $p(x)\,p(y)\,e^{\textrm{pmi}(x, y)} = p(x, y)$ có tích phân bằng $1$. Hãy kiểm chứng cả hai đồng nhất thức trên mẫu dữ liệu. Với đồng nhất thức thứ hai, ta phá vỡ sự phụ thuộc bằng cách ghép mỗi $x$ với $y$ của mẫu kế tiếp trong mảng. Ta gọi đây là các *cặp lệch*; mỗi cặp như vậy là một mẫu rút độc lập từ $P_X \otimes P_Y$, và ta sẽ dùng lại thủ thuật đơn giản này mỗi khi một cận đòi hỏi các cặp độc lập.

<!--en:c80783c2-->
Cả hai trung bình mẫu đều khớp giá trị lý thuyết trong phạm vi khoảng $0.01$. Mọi cận biến phân trong mục này đều xây dựng trên hai đồng nhất thức ấy, và chính đồng nhất thức thứ hai sẽ gây ra hầu hết rắc rối thống kê của chúng ta. Tại $\rho = 0.9$, $e^{\textrm{pmi}}$ rất hiền hòa: phương sai của nó trên các cặp độc lập bằng $e^{2I} - 1$ (Bài tập :exref:`ex_mdl-mi-estimation-heavy-tails`), ở đây chỉ bằng $4.3$. Tuy nhiên tại $I = 6$, phương sai đó bùng nổ lên tới $160{,}000$, khiến trung bình trên cùng cỡ mẫu $200{,}000$ vẫn còn bất định khoảng $0.9$.

<!--en:aa1c96a6-->
## Ước lượng phi tham số

<!--en:111673c8-->
Cách trực tiếp nhất để ước lượng một phân phối xác suất từ dữ liệu là đếm số lượng mẫu rơi vào từng miền của không gian. Lựa chọn thiết kế then chốt là cách xác định các miền đó. Chúng ta bắt đầu từ lựa chọn đơn giản nhất: một lưới cố định.

<!--en:0ffd3d7a-->
### Biểu đồ tần suất

<!--en:77f76b15-->
Bộ ước lượng biểu đồ tần suất chia miền giá trị của mỗi biến thành $b$ khoảng có bề rộng bằng nhau, đếm số mẫu rơi vào từng ô trong $b \times b$ ô, rồi thay các tần suất thực nghiệm thu được vào công thức rời rạc của thông tin tương hỗ. Dù rất đơn giản, bộ ước lượng này chịu hai độ chệch đối nghịch kéo kết quả theo hai hướng ngược nhau.

<!--en:ef3cbfa1-->
Độ chệch thứ nhất kéo ước lượng *xuống thấp*. Thay một giá trị liên tục bằng chỉ số ô chia giỏ chính là tác động một hàm tất định lên $X$, mà theo bất đẳng thức xử lý dữ liệu (:numref:`subsec_mdl-dpi`), mọi hàm của $X$ chỉ chia sẻ thông tin với $Y$ tối đa bằng bản thân $X$. Do đó phép chia giỏ chỉ có thể làm mất bớt thông tin, và tổn thất trở nên nghiêm trọng mỗi khi dải phụ thuộc hẹp hơn bề rộng một ô. Chẳng hạn tại $\rho = 0.99$, độ lệch chuẩn có điều kiện của $y$ khi biết $x$ là $\sqrt{1 - \rho^2} = 0.14$. Chia một tập mẫu trải rộng xấp xỉ $[-4.5, 4.5]$ thành $10$ giỏ sẽ tạo ra các ô rộng $0.9$, rộng gấp hơn sáu lần độ trải có điều kiện.

<!--en:f061c66c-->
Độ chệch thứ hai kéo ước lượng *lên cao*. Ước lượng thay thế trực tiếp chính là phân kỳ KL giữa bảng tần suất đồng thời thực nghiệm và tích hai phân phối biên theo hàng và cột của nó. Vì thế nó luôn không âm và chỉ bằng không nếu bảng phân tích nhân tử chính xác tuyệt đối. Ngay cả khi $X$ và $Y$ hoàn toàn độc lập, dao động lấy mẫu ngẫu nhiên vẫn ngăn cản sự phân tích nhân tử chính xác ấy, khiến nhiễu đội lốt sự phụ thuộc. Mỗi ô chứa càng ít mẫu thì độ chệch lên trên này càng trầm trọng.

<!--en:4f6eff78-->
Ngoài hai sai số trên, biểu đồ tần suất còn chịu một mức trần cứng. Ước lượng của nó không thể vượt quá entropy của biến $X$ sau khi chia giỏ, mà $b$ giỏ chỉ mang tối đa $\log b$ nat: vỏn vẹn $2.30$ nat với mười giỏ, bất kể $X$ và $Y$ gắn kết chặt chẽ đến đâu. Chúng ta sẽ gặp lại một phiên bản của mức trần này ở mọi bộ ước lượng trong mục này: không phương pháp nào có thể báo cáo lượng thông tin vượt quá logarit của số trạng thái mà nó phân biệt được.

<!--en:d168df66-->
Hãy lập trình bộ ước lượng này thành hàm `binned_mi` và kiểm nghiệm trên $200{,}000$ mẫu từ bốn phân phối với $b = 10$, $40$ và $160$: một cặp độc lập, cặp Gauss tại $\rho = 0.9$ và $\rho = 0.99$, cùng cặp parabol $Y = X^2 + 0.3\,\epsilon$ từ :numref:`sec_mdl-mi-nonlinear-correlation`, vốn có tương quan tuyến tính bằng không nhưng chia sẻ $1.141$ nat.

<!--en:f1c6851c-->
Cả hai độ chệch hiện rõ trong bảng kết quả. Với $b = 10$, mọi cặp phụ thuộc đều bị ước lượng thấp: khoảng $0.6$ thay vì $0.83$ nat tại $\rho = 0.9$, và chỉ đạt khoảng một nửa giá trị thực tại $\rho = 0.99$ cũng như trên cặp parabol. Với $b = 160$, cặp độc lập lại được ghi nhận vài phần trăm nat, còn cặp tại $\rho = 0.9$ thực sự vượt quá giá trị đúng, điều mà riêng việc chia giỏ thô không bao giờ gây ra được. Tại $\rho = 0.99$ với $b = 160$, ước lượng rơi sát giá trị thực trong khoảng $0.01$, nhưng chỉ nhờ hai sai số trái dấu tình cờ triệt tiêu nhau; ngay hàng phía trên cho thấy cùng lưới đó lại ước lượng vọt lố. Khi chưa biết giá trị thực, không có dấu hiệu nào trong bảng cho biết cột nào đáng tin cậy.

<!--en:5b2eec4f-->
Điểm yếu thứ ba là tính nhạy cảm với hệ tọa độ. Áp dụng một phép biến đổi khả nghịch lên một trong hai biến giữ nguyên thông tin tương hỗ (:numref:`sec_mdl-mi-nonlinear-correlation`), nhưng lại làm biến dạng lưới có bề rộng cố định. Giả sử ta thay $x$ bằng $x^3$ trong cặp Gauss tại $\rho = 0.9$. Giá trị lớn nhất trong $200{,}000$ mẫu rút từ phân phối chuẩn tắc nằm quanh $\pm 4.5$, nên $x^3$ trải rộng khoảng $\pm 90$. Khi đó mỗi ô trong $40$ ô đều nhau rộng khoảng $4.5$, nhồi nhét khoảng chín trên mười mẫu vào chỉ hai hoặc ba ô quanh điểm 0. Cách khắc phục gọn gàng là chia giỏ theo *hạng*, tức vị trí của từng giá trị trong mẫu đã sắp xếp. Mọi ánh xạ đồng biến ngặt đều bảo toàn hạng và mỗi giỏ hạng tự động chứa cùng số lượng mẫu.

<!--en:e15191d0-->
Mặc dù thông tin tương hỗ thực vẫn giữ nguyên ở mức $0.830$ nat, phép lập phương $x$ kéo hệ số tương quan tuyến tính từ $0.90$ tụt xuống khoảng $0.7$ và cắt giảm ước lượng biểu đồ tần suất thô xuống chỉ còn từ $0.3$ đến $0.5$ nat (giá trị cụ thể phụ thuộc vào vài mẫu cực trị ấn định bề rộng dải chia). Ngược lại, chia giỏ theo hạng cho ra cùng một ước lượng chính xác đến từng chữ số cho cả $x$ lẫn $x^3$ và nằm sát giá trị thực trong phạm vi $0.02$ nat.

<!--en:34cd3a71-->
Dùng hạng khắc phục được vấn đề hệ tọa độ, nhưng không gì cứu nổi biểu đồ tần suất trong không gian nhiều chiều. Một cặp vector năm chiều đòi hỏi một lưới mười chiều; chỉ cần đặt mười giỏ dọc theo mỗi trục đã tạo ra tới $10^{10}$ ô, hầu như toàn bộ đều trống rỗng với bất kỳ cỡ mẫu thực tế nào. Để xử lý vector, bộ ước lượng phải để chính dữ liệu tự ấn định độ phân giải, dùng miền nhỏ nơi mẫu dày đặc và miền lớn hơn nơi mẫu thưa thớt.

<!--en:c4a1534a-->
### Bộ ước lượng KSG

<!--en:8408982f-->
Bộ ước lượng của :citet:`Kraskov.Stogbauer.Grassberger.2004`, thường gọi là KSG, thay các ô biểu đồ tần suất cố định bằng các miền láng giềng gần nhất thích nghi quanh từng điểm dữ liệu. Đây là công cụ phi tham số tiêu chuẩn cho các cặp biến ít chiều. (Bạn có thể bỏ qua tiểu mục này và tiểu mục kế tiếp trong lần đọc đầu tiên.)

<!--en:1c50fbb2-->
KSG đo khoảng cách bằng độ chênh lệch tọa độ lớn nhất (khoảng cách Chebyshev, hay $\ell_\infty$), nhờ đó hình cầu bán kính $r$ là hình vuông trong không gian hai chiều và siêu lập phương trong không gian nhiều chiều hơn. Quanh mỗi điểm mẫu $i$, ta vẽ hình hộp nhỏ nhất trong không gian đồng thời $(x, y)$ chạm tới láng giềng gần nhất thứ $m$ của nó, và gọi $r_i$ là nửa bề rộng của hộp đó. Theo cách dựng, hình hộp này chứa tỷ phần $m/n$ trong tổng số $n$ mẫu, cung cấp ước lượng cục bộ cho khối lượng xác suất đồng thời gần $(x_i, y_i)$.

<!--en:2b1e5db2-->
Tiếp theo, ta đo hai xác suất biên ở đúng cùng thang đo $r_i$ ấy. Gọi $n_x^{(i)}$ là số mẫu khác nằm hẳn bên trong dải thẳng đứng $|x - x_i| < r_i$, và $n_y^{(i)}$ là số mẫu nằm hẳn bên trong dải nằm ngang $|y - y_i| < r_i$. Dùng chung nửa bề rộng $r_i$ chính là chìa khóa cho phép các số đếm thô thay thế cho mật độ xác suất: nếu các mật độ gần như không đổi trên khắp hình hộp, thì hộp chứa khối lượng xác suất khoảng $p(x_i, y_i)\,(2r_i)^2$, trong khi hai dải chứa khoảng $p(x_i)\,2r_i$ và $p(y_i)\,2r_i$. Khi chia tỷ phần của hộp cho tích tỷ phần của hai dải, các thừa số hình học $2r_i$ tự triệt tiêu. Lấy logarit sẽ cho một ước lượng cục bộ của thông tin tương hỗ điểm được tính thuần túy bằng phép đếm. :numref:`fig_mdl-ksg-box` minh họa ba số đếm này tại một điểm đơn lẻ.

<!--en:f3bf2455-->
![Phép đếm KSG tại một điểm mẫu $i$ (hình ngôi sao) với $m = 3$. Hình hộp có nửa bề rộng $r_i$ chạm tới láng giềng gần thứ ba trong mặt phẳng đồng thời (vòng tròn nằm trên cạnh trái của hộp, thuộc dải ngang nên chỉ được tính vào $n_y^{(i)}$), trong khi hai láng giềng nằm hẳn bên trong. Dải đứng có cùng nửa bề rộng chứa $n_x^{(i)}$ mẫu khác và dải ngang chứa $n_y^{(i)}$ mẫu (các chấm xanh dương và xanh lá chỉ nằm trong một dải). Mỗi số hạng của bộ ước lượng xấp xỉ $\log\frac{m/n}{(n_x/n)(n_y/n)}$, tức thông tin tương hỗ điểm tính từ số đếm.](../img/mdl-it-ksg-box.svg)

<!--en:2c7c3f99-->
Lấy trung bình các log tỷ số cục bộ này trên toàn bộ $n$ điểm sẽ ước lượng $I(X; Y)$, kèm theo một hiệu chỉnh mẫu hữu hạn. Lấy logarit của một số đếm nhỏ là ước lượng chệch của log xác suất: đối với hình hộp chạm tới láng giềng thứ $m$ trong số $n - 1$ láng giềng, kỳ vọng của log khối lượng xác suất là $\mathbb{E}[\log p] = \psi(m) - \psi(n)$ chứ không phải $\log(m/n)$, trong đó $\psi = (\log \Gamma)'$ là hàm digamma (ta lược bỏ phần thiết lập). Thay các hàm logarit bằng $\psi$ cho ta bộ ước lượng KSG:

<!--en:9cf5b418-->
Vì $\psi(j) \approx \log j$ khi $j$ lớn, mỗi số hạng trong tổng xấp xỉ $\log\frac{m\,n}{n_x^{(i)}\, n_y^{(i)}}$, khớp với log tỷ số cục bộ giữa tỷ phần hình hộp và tích tỷ phần hai dải. Số hạng $+1$ bên trong các biểu thức của dải giúp căn chỉnh chúng với hình hộp: $\psi(m)$ ứng với hình hộp có biên đi qua láng giềng thứ $m$, nên một dải chứa $n_x^{(i)}$ điểm nằm hẳn bên trong được xử lý như thể biên của nó đi qua điểm thứ $(n_x^{(i)} + 1)$. Cả hai phép đếm trên dải đều dùng bất đẳng thức ngặt và loại trừ chính điểm $i$, nên láng giềng nằm ngay trên biên của dải sẽ không được tính. Vì mọi bán kính $r_i$ tự động thích nghi theo mật độ mẫu cục bộ, ta không cần tinh chỉnh bề rộng ô chia giỏ hay băng thông hạt nhân nào cả.

<!--en:01189a36-->
Ta có thể tính đồng thời toàn bộ số đếm láng giềng từ các ma trận khoảng cách Chebyshev cỡ $n \times n$ theo $x$ và $y$ bằng hàm `cdist`, lấy giá trị lớn nhất theo từng phần tử để thu được khoảng cách đồng thời.

<!--en:8cec3862-->
Vì mọi số hạng trong :eqref:`eq_mdl-ksg` chỉ phụ thuộc vào số đếm láng giềng, riêng bản chất phép đếm đã đặt ra một mức trần cứng cho giá trị mà KSG có thể báo cáo.

<!--en:33689d70-->
**Mệnh đề (mức trần theo cỡ mẫu của KSG).** *Với mọi mẫu gồm $n$ điểm mà không có hai khoảng cách đồng thời nào tính từ cùng một điểm bằng nhau,*

<!--en:fbaff4ae-->
*dấu bằng xảy ra khi $Y = X$.*

<!--en:3d497165-->
**Chứng minh.** Khi không có các khoảng cách trùng nhau, có đúng $m - 1$ điểm mẫu nằm gần điểm $i$ hơn một cách ngặt so với láng giềng thứ $m$ của nó. Vì khoảng cách Chebyshev đồng thời là giá trị lớn hơn trong hai khoảng cách theo từng tọa độ, mỗi điểm trong $m - 1$ điểm này thỏa mãn đồng thời $|x_j - x_i| < r_i$ và $|y_j - y_i| < r_i$, nên nằm trong cả hai dải: $n_x^{(i)} \geq m - 1$ và $n_y^{(i)} \geq m - 1$. Do $\psi$ đồng biến ngặt, mỗi số hạng tối đa bằng $\psi(m) + \psi(n) - 2\psi(m) = \psi(n) - \psi(m)$. Khi $Y = X$, khoảng cách đồng thời và khoảng cách biên trùng nhau, nên cả hai dải chỉ chứa đúng $m - 1$ điểm nằm hẳn bên trong hộp và mọi số hạng đều đạt dấu bằng. $\blacksquare$

<!--en:89f60418-->
Với $n = 2{,}000$ và $m = 5$, mức trần này bằng $\psi(2000) - \psi(5) = 6.09$ nat, sát với $\log(n/m) = 5.99$. Ngay cả khi $Y = X$ với biến liên tục $X$, nơi thông tin tương hỗ thực bằng vô cùng, KSG cũng chỉ báo cáo $6.1$ nat, và nhân đôi cỡ mẫu chỉ nâng mức trần lên thêm khoảng $\log 2$. Ta lại thấy hiện diện mức trần $\log b$ của biểu đồ tần suất, với các lân cận thích nghi thay cho các giỏ: một bộ ước lượng đếm láng giềng chỉ có thể báo cáo tối đa logarit của số lân cận phân biệt mà tập mẫu cho phép, xấp xỉ $n/m$.

<!--en:d60936b0-->
### KSG trong không gian nhiều chiều

<!--en:93054143-->
Đáng tiếc là trong không gian nhiều chiều, KSG sụp đổ ở mức thấp hơn rất xa so với trần cỡ mẫu của nó, vì một lý do hình học. Xét $d$ bản sao độc lập của cặp Gauss với $\rho = 0.9$ ở mỗi bản sao, sao cho $X$ và $Y$ là các vector $d$ chiều. Vì log tỷ số mật độ tách thành tổng của $d$ số hạng độc lập, thông tin tương hỗ có tính cộng tính qua các tọa độ độc lập, nên giá trị thực bằng $d \times 0.83$ nat.

<!--en:cbeebe65-->
KSG dựa trên giả định rằng mật độ đồng thời và mật độ biên gần như không đổi trên từng hình hộp láng giềng, một giả định sụp đổ khi số chiều tăng lên. Với $n = 2{,}000$ và $m = 5$, mỗi hình hộp bao phủ tỷ phần $m/n = 0.0025$ của tập mẫu. Nếu các điểm phân bố đều trên $2d$ chiều, một hình hộp như vậy sẽ trải rộng trên tỷ phần $(m/n)^{1/(2d)}$ bề rộng dữ liệu dọc theo mỗi trục: chỉ $0.05$ tại $d = 1$, nhưng vọt lên $0.47$ tại $d = 4$ và $0.83$ tại $d = 16$. Trong khi đó mối phụ thuộc lại nằm gọn trong một dải mỏng quanh $y = \rho x$: khi biết $x$, mỗi tọa độ của $y$ có độ lệch chuẩn $\sqrt{1 - \rho^2} = 0.44$, chỉ bằng khoảng $0.07$ tổng bề rộng mẫu (khoảng từ $-3.3$ đến $3.3$). Một hình hộp rộng gấp nhiều lần dải đó sẽ làm nhòe mối phụ thuộc chẳng khác nào ô biểu đồ tần suất quá thô. Hãy chạy KSG trên $2{,}000$ mẫu cho $d = 1, 2, 4, 8, 16$, ghi lại cả giá trị ước lượng lẫn số đếm trung bình trên dải, cùng trường hợp chạm trần $Y = X$.

<!--en:ab61d4da-->
Ở không gian một và hai chiều, KSG bám sát giá trị thực trong khoảng $0.1$ nat. Đến $d = 4$, nó tụt xuống khoảng $2.5$ nat so với giá trị thực $3.3$, hụt gần trọn một nat. Sau đó nó chững lại hoàn toàn: ở cả $d = 8$ lẫn $d = 16$, KSG đều chỉ báo cáo xấp xỉ dưới $3$ nat ngay cả khi thông tin tương hỗ thực tăng gấp đôi từ $6.6$ lên $13.3$. Lưu ý rằng trần cỡ mẫu không phải là nguyên nhân kìm hãm nó ở đây, bởi $3$ nat chưa bằng một nửa mức trần $6.1$ nat in ra ở trường hợp $Y = X$.

<!--en:f70f0c6d-->
Số đếm trung bình trên dải phơi bày lý do khiến ước lượng chững lại. Mỗi số hạng xấp xỉ $\log\frac{m\,n}{n_x n_y}$, nên ước lượng chỉ có thể tăng lên nếu các dải biên vơi dần điểm. Số điểm này giảm từ khoảng $70$ điểm tại $d = 1$ xuống khoảng $31$ tại $d = 4$, rồi đi ngang quanh mức $26$. Để giữ cho các hình hộp tại $d = 16$ mang tính cục bộ như tại $d = 1$, ta sẽ cần $m/n = 0.05^{32}$, đòi hỏi cỡ mẫu xấp xỉ $10^{42}$ điểm. Cỡ mẫu cần thiết để duy trì các lân cận cục bộ tăng theo hàm mũ của số chiều.

<!--en:6409dd96-->
### Giới hạn của ước lượng phi phân phối

<!--en:847d5a74-->
Biết đâu một bộ ước lượng khéo léo hơn có thể vượt qua nút thắt cổ chai này. Để kiểm nghiệm hy vọng đó, ta hãy chỉ yêu cầu một điều yếu hơn phép đo chính xác: một *cận dưới*. Cụ thể, ta tìm một hàm $B$ của $n$ mẫu sao cho $B \leq I(X; Y)$ với xác suất ít nhất $0.95$ *đối với mọi phân phối* của cặp $(X, Y)$. (Bất kỳ mức tin cậy nào lớn hơn $1/2$ cũng cho kết quả tương tự.) Cận dưới cũng chính là thứ mà học biểu diễn mong muốn, vì ta muốn tin chắc rằng hai góc nhìn chia sẻ lượng thông tin lớn.

<!--en:abefb29f-->
Trường hợp đơn giản nhất có thể đã bộc lộ rào cản cơ bản. Đặt $Y = X$ với biến rời rạc $X$, khi đó $I(X; Y) = H(X)$. Nếu bộ ước lượng xem các ký hiệu rời rạc chỉ là những nhãn tùy ý không gắn kèm metric hay thứ tự có sẵn, nó không thể khai thác việc *ký hiệu cụ thể nào* đã xuất hiện. Tất cả những gì nó quan sát được là quy luật lặp lại: có bao nhiêu giá trị phân biệt xuất hiện một lần, bao nhiêu giá trị xuất hiện hai lần, vân vân. Bản tóm lược này được gọi là *kiểu* của mẫu, và ta giả sử $B$ chỉ phụ thuộc vào nó. Bốn bước ngắn sau thiết lập giới hạn, trong đó bước thứ ba gánh phần việc quyết định:

<!--en:c712b58c-->
1. Cho $X$ có phân phối đều trên $M$ ký hiệu và rút $n$ mẫu. Hai lượt rút bất kỳ trùng nhau với xác suất $1/M$, nên theo cận hợp, xác suất tồn tại *ít nhất một cặp* trùng nhau trong $n(n-1)/2$ cặp tối đa bằng $n(n-1)/(2M)$.

<!--en:874ebf9a-->
1. Áp dụng đảm bảo $0.95$ cho phân phối đều trên $M = n^2$ ký hiệu, vốn có entropy bằng $2 \log n$: trên mẫu rút từ *phân phối này*, $B \leq 2 \log n$ với xác suất ít nhất $0.95$.

<!--en:f6b84371-->
1. Theo bước thứ nhất, một mẫu cỡ $n$ rút từ $M = n^2$ ký hiệu gồm $n$ giá trị đôi một phân biệt với xác suất lớn hơn $\tfrac{1}{2}$. Vì hai biến cố có tổng xác suất lớn hơn $1$ bắt buộc phải giao nhau, tồn tại ít nhất một mẫu gồm toàn giá trị phân biệt mà trên đó $B \leq 2 \log n$.

<!--en:8dce8dad-->
1. Mọi mẫu gồm $n$ giá trị đôi một phân biệt đều có cùng một kiểu như nhau, nên $B$ buộc phải trả về cùng một giá trị (tối đa $2 \log n$) trên *mọi* mẫu không trùng lặp, bất kể phân phối thực sự đã sinh ra mẫu đó là gì.

<!--en:a4b70352-->
Giờ hãy thử cận này trên phân phối đều qua $M = 2^{256}$ ký hiệu, có entropy bằng $256 \ln 2 = 177$ nat. Với $n = 10^6$ mẫu, toàn bộ các lượt rút đều đôi một khác nhau với xác suất ít nhất $1 - 4.3 \times 10^{-66}$, và trên mẫu ấy $B$ chỉ có thể chứng nhận tối đa $2 \log 10^6 = 27.6$ nat. Một triệu mẫu không thể đảm bảo mức $177$ nat; thực tế, chúng thậm chí không đảm bảo nổi $30$ nat. Bài tập :exref:`ex_mdl-mutual-information-entropy-bounds-samples` làm chặt hằng số này và đặt câu hỏi cần bao nhiêu mẫu mới đủ.

<!--en:a2269804-->
:citet:`McAllester.Stratos.2020` đã chứng minh định lý tổng quát mà không cần giới hạn bộ ước lượng chỉ phụ thuộc vào kiểu của mẫu:

<!--en:ef794072-->
> **Định lý (McAllester–Stratos, phát biểu không hình thức).** Mọi cận dưới phi phân phối của $I(X; Y)$ đúng với độ tin cậy cố định từ $n$ mẫu đều có bậc $O(\log n)$.

<!--en:cf8b4c36-->
Tính bất biến của thông tin tương hỗ chính là nguyên nhân đứng sau rào cản này. Vì mọi phép đánh lại nhãn khả nghịch trên $X$ hoặc $Y$ đều giữ nguyên $I(X; Y)$ (:numref:`sec_mdl-mi-nonlinear-correlation`), một bộ ước lượng không đặt giả định nào về hệ tọa độ buộc phải cư xử nhất quán dưới mọi phép đánh lại nhãn khả dĩ, nên chỉ còn lại quy luật trùng lặp để khai thác. Muốn vượt qua ngưỡng $O(\log n)$, bộ ước lượng bắt buộc phải giả định điều gì đó về dữ liệu. KSG giả định rằng khoảng cách tọa độ mang ý nghĩa và các hàm mật độ đủ trơn, đổi lại ước lượng thu được không đi kèm đảm bảo mẫu hữu hạn nào. Các cận biến phân trong :numref:`sec_mdl-mi-variational-bounds` có thể báo cáo những con số lớn hơn $\log n$, và trong :numref:`subsec_mdl-exact-critics` chúng ta sẽ xem ta thực sự tin tưởng được chúng đến đâu khi điều đó xảy ra.

<!--en:94492634-->
### Cuộc tranh luận về pha nén

<!--en:b5fd2fab-->
Hai hạn chế vừa thấy, tức biểu đồ tần suất phụ thuộc hệ tọa độ và mức trần logarit theo cỡ mẫu, giúp làm sáng tỏ một cuộc tranh luận nổi tiếng trong học sâu. :citet:`Shwartz-Ziv.Tishby.2017` huấn luyện một bộ phân loại nhỏ trên $4{,}096$ mẫu nhị phân gồm $12$ bit, chia giỏ giá trị kích hoạt của từng tầng ẩn $Z$ xuyên suốt quá trình huấn luyện, rồi vẽ đồ thị ước lượng $I(X; Z)$ và $I(Y; Z)$ với đầu vào $X$ và nhãn $Y$. Họ quan sát thấy một pha *khớp* ngắn khi cả hai đại lượng cùng tăng, nối tiếp bởi một pha *nén* kéo dài trong đó $I(X; Z)$ giảm xuống còn $I(Y; Z)$ vẫn giữ ở mức cao, và đề xuất rằng quá trình nén ấy giải thích vì sao mạng học sâu khái quát hóa được. Về sau, :citet:`Saxe.Bansal.Dapello.ea.2018` chỉ ra rằng pha nén này xuất hiện với các hàm kích hoạt bão hòa như $\tanh$, nhưng biến mất với hàm kích hoạt ReLU, mặc dù mạng dùng ReLU vẫn khái quát hóa tốt không kém.

<!--en:4c37c980-->
Thực chất biểu đồ tần suất đã đo đại lượng gì? Trong một mạng tất định, kích hoạt sau khi chia giỏ $Z_{\textrm{bin}}$ là một hàm tất định của đầu vào $X$. Hệ quả là $H(Z_{\textrm{bin}} \mid X) = 0$, và ước lượng chia giỏ rút gọn thành $I(X; Z_{\textrm{bin}}) = H(Z_{\textrm{bin}})$, đơn giản chỉ là entropy của các kích hoạt đã chia giỏ. Đại lượng ấy không bao giờ vượt quá logarit của số lượng đầu vào là $\ln 4096 = 8.3$ nat, và nó giảm xuống bất cứ khi nào các đầu vào khác nhau co cụm vào cùng một ô biểu đồ tần suất, đúng như điều xảy ra khi quá trình huấn luyện đẩy các nút $\tanh$ bão hòa dồn vào hai giỏ ngoài cùng gần $\pm 1$. Bản thân thông tin tương hỗ thực $I(X; Z)$ không hề nhúc nhích: chừng nào các đầu vào phân biệt còn tạo ra các kích hoạt phân biệt thì $I(X; Z) = H(X)$ đối với tập đầu vào hữu hạn, và với đầu vào liên tục thì $I(X; Z)$ bằng vô cùng (:numref:`subsec_mdl-mi-gaussian`). Các đường cong đã vẽ thực ra theo dõi mức độ co cụm của kích hoạt qua các giỏ cố định, tức một tính chất của bộ ước lượng chứ không phải thông tin tương hỗ thực của mạng (Bài tập :exref:`ex_mdl-mutual-information-compression-phase`).

<!--en:428685aa-->
## Cận dưới biến phân

<!--en:a3930210-->
Vì phép đếm không thể đo được thông tin tương hỗ lớn trong không gian nhiều chiều, các phương pháp biến phân chuyển hướng mục tiêu. Thay vì ước lượng trực tiếp các mật độ chưa biết trong $\log\frac{p(x, y)}{p(x)\,p(y)}$, ta đưa vào một mô hình phụ trợ được thiết kế sao cho điểm số kỳ vọng của nó luôn đảm bảo là một *cận dưới* của $I(X; Y)$, bất kể mô hình đó chưa hoàn hảo đến đâu. Huấn luyện mô hình để cực đại hóa kỳ vọng ấy sẽ thắt chặt cận dưới mà không bao giờ vượt lố $I(X; Y)$. Bài toán ước lượng nhờ vậy trở thành bài toán tối ưu hóa. Kết quả đầu ra của nó mang hai nguồn sai số tách biệt: sai số xấp xỉ từ mô hình phụ trợ vốn có thể chưa chạm tới mô hình tối ưu, và sai số lấy mẫu do ta phải thay kỳ vọng quần thể bằng trung bình trên batch hữu hạn.

<!--en:7f574edb-->
Ta lần lượt khảo sát bốn cận biến phân đã được :citet:`Poole.Oord.Alemi.ea.2019` thống nhất trong một khuôn khổ chung. Cận đầu tiên sử dụng bộ giải mã đã chuẩn hóa (Barber–Agakov). Hai cận tiếp theo sử dụng hàm chấm điểm chưa chuẩn hóa, dẫn tới cận Donsker–Varadhan (DV) và cận của Nguyen, Wainwright và Jordan (NWJ). Cận thứ tư là InfoNCE có tầm quan trọng đủ lớn để dành riêng một mục con. Mọi chứng minh đều chỉ dựa trên một công cụ duy nhất là bất đẳng thức Gibbs (:numref:`sec_mdl-information_theory`): phân kỳ KL luôn không âm.

<!--en:add03a2d-->
### Cận Barber–Agakov

<!--en:1f196e36-->
Cận biến phân đơn giản nhất thay phân phối hậu nghiệm chưa biết $p(x \mid y)$ bằng một mô hình khả tính $q(x \mid y)$.

<!--en:b175d34a-->
**Mệnh đề (cận Barber–Agakov).** *Với mọi mật độ có điều kiện $q(x \mid y)$,*

<!--en:5e9dca84-->
*dấu bằng xảy ra khi và chỉ khi $q(x \mid y) = p(x \mid y)$. Đối với biến liên tục $X$, entropy vi phân $h(X)$ thay thế cho $H(X)$.*

<!--en:70e5b252-->
**Chứng minh.** Xuất phát từ $I(X; Y) = H(X) - H(X \mid Y)$, ta trừ đi vế phải của :eqref:`eq_mdl-ba_bound`:

<!--en:4442bf1c-->
Bất đẳng thức suy ra từ việc áp dụng bất đẳng thức Gibbs tại từng $y$ rồi lấy trung bình theo $P_Y$. Dấu bằng xảy ra khi và chỉ khi phân kỳ KL triệt tiêu tại mọi $y$, tức $q(x \mid y) = p(x \mid y)$. $\blacksquare$

<!--en:19a47021-->
Cận Barber–Agakov :cite:`Barber.Agakov.2003` mang lại cách diễn giải theo lý thuyết thông tin cho kiến trúc bộ mã hóa–giải mã: nếu bộ giải mã $q(x \mid y)$ khôi phục được $X$ từ $Y$ với entropy chéo thấp, thì $X$ và $Y$ buộc phải chia sẻ lượng thông tin lớn. Hạn chế thực tế của nó nằm ở số hạng $H(X)$ vốn thường chưa biết. May mắn là $H(X)$ không phụ thuộc vào $q$, nên việc *cực đại hóa* cận theo $q$ không bao giờ đòi hỏi phải biết đại lượng này. Viết $H(X) = -\mathbb{E}[\log p(x)]$ sẽ cho dạng tỷ số tương đương $I(X; Y) \geq \mathbb{E}\left[\log \left(q(x \mid y)/p(x)\right)\right]$, đây sẽ là bước then chốt trong chứng minh cận InfoNCE.

<!--en:97f2d977-->
Xuyên suốt mục này, ta nói rằng một mô hình *chứng nhận* giá trị cận dưới của nó. Hãy nhớ rằng sự chứng nhận này đúng ở cấp độ kỳ vọng quần thể; trung bình trên một batch hữu hạn chỉ ước lượng giá trị được chứng nhận và vẫn có thể dao động cao hơn hoặc thấp hơn nó.

<!--en:e4dd48ee-->
Bộ phân loại tiêu chuẩn là một trường hợp riêng quen thuộc. Nhờ tính đối xứng của thông tin tương hỗ, ta có thể hoán đổi $X$ với $Y$ và xem bộ phân loại $q(y \mid x)$ như bộ giải mã nhãn. Cách nhìn này khôi phục lại chứng chỉ mất mát trong :numref:`subsec_mdl-loss-certificate`: với $k$ lớp cân bằng và entropy chéo trên tập giữ lại là $L$, ta có $I(X; Y) \geq \log k - L$. Vì $L \geq 0$, một bộ phân loại $10$ lớp không bao giờ chứng nhận được nhiều hơn $\ln 10 = 2.30$ nat. InfoNCE sẽ mang đúng biểu thức có dạng giống hệt như vậy.

<!--en:d131eb52-->
Cặp Gauss của chúng ta minh họa mức mất mát lớn đến nhường nào khi bộ giải mã bị đặt lệch họ. Huấn luyện một bộ dự đoán chỉ bằng sai số bình phương tương ứng với bộ giải mã Gauss có phương sai đơn vị $q(x \mid y) = \mathcal{N}(x; a y, 1)$. Vì $h(X) = \tfrac{1}{2}\log(2\pi e)$, cận Barber–Agakov tính ra bằng $\tfrac{1}{2} - \tfrac{1}{2}\mathbb{E}[(X - aY)^2] = \tfrac{1}{2} - \tfrac{1}{2}(1 - 2a\rho + a^2)$, đạt đỉnh tại $a = \rho$ với giá trị $\rho^2/2$. Tại $\rho = 0.9$, bộ giải mã này chỉ chứng nhận được $0.41$ nat trên giá trị thực $0.83$, và dù $\rho$ tiến sát tới $1$ đến đâu, nó cũng không bao giờ chứng nhận quá $\tfrac{1}{2}$ nat. Phần thông tin bị hụt chính là cái giá phải trả cho việc cố định phương sai của bộ giải mã ở mức $1$ thay vì khớp phương sai có điều kiện thực $1 - \rho^2$ (Bài tập :exref:`ex_mdl-mutual-information-ba-gaussian-decoder`).

<!--en:fb24f022-->
### Cận Donsker–Varadhan

<!--en:7abcc768-->
Cận thứ hai gỡ bỏ cả hai yêu cầu của Barber–Agakov: không cần $H(X)$ mà cũng chẳng cần hàm mật độ chuẩn hóa $q$. Vì thông tin tương hỗ là phân kỳ KL từ phân phối đồng thời sang tích hai phân phối biên của nó (:numref:`sec_mdl-mutual-information`), mọi cận dưới của phân kỳ KL lập tức chặn dưới $I(X; Y)$. Cận Donsker–Varadhan thực hiện điều này thông qua một hàm chấm điểm tùy ý $T$, gọi là hàm *critic* (giống như trong :numref:`sec_mdl-f-gan-dual`), hoàn toàn không chịu ràng buộc chuẩn hóa nào.

<!--en:84d548f5-->
**Mệnh đề (cận Donsker–Varadhan).** *Với hai phân phối $P$ và $Q$ cùng hàm $T$ bất kỳ sao cho $\mathbb{E}_P[T]$ xác định và $\mathbb{E}_Q[e^T] < \infty$,*

<!--en:b82e0765-->
*dấu bằng xảy ra khi và chỉ khi $T = \log \frac{dP}{dQ} + c$ với hằng số $c$ nào đó. Khi $P \ll Q$ và phân kỳ hữu hạn, cận trên đúng theo $T$ đạt đúng $D_{\textrm{KL}}(P \| Q)$, cho biểu diễn Donsker–Varadhan của phân kỳ KL* :cite:`Donsker.Varadhan.1983`.

<!--en:d0bcebbb-->
**Chứng minh.** Nếu $P$ không liên tục tuyệt đối đối với $Q$, vế trái bằng vô cùng và bất đẳng thức hiển nhiên đúng. Ngược lại, dùng hàm critic để đánh lại trọng số cho $Q$: định nghĩa *phân phối làm nghiêng* $\tilde{Q}$ có mật độ $\tilde{q}(x) = q(x)\, e^{T(x)} / Z$, trong đó $Z = \mathbb{E}_Q[e^T]$ là hằng số chuẩn hóa. Khi đó

<!--en:47a0418a-->
theo bất đẳng thức Gibbs. Dấu bằng xảy ra khi và chỉ khi $P = \tilde{Q}$, nghĩa là $p/q = e^{T}/Z$, hay tương đương $T = \log(p/q) + \log Z$. $\blacksquare$

<!--en:3b8f10b6-->
Độ hụt của cận đơn giản là $D_{\textrm{KL}}(P \| \tilde{Q})$, nên một critic chính xác đúng khi phép làm nghiêng $Q$ bởi $e^T$ tái tạo lại $P$. Cũng lưu ý rằng việc cộng thêm hằng số $c$ bất kỳ vào $T$ tự triệt tiêu giữa hai số hạng. Đặt $P = P_{X,Y}$ và $Q = P_X \otimes P_Y$ sẽ cho cận dưới của thông tin tương hỗ ứng với mọi critic $T(x, y)$:

<!--en:b36b5b54-->
có critic tối ưu là $\textrm{pmi}(x, y)$ sai khác một hằng số cộng tùy ý. Trong thực tế, ta ước lượng kỳ vọng thứ nhất bằng trung bình của $T$ trên các cặp quan sát được và kỳ vọng thứ hai bằng trung bình của $e^T$ trên các cặp lệch lấy ngay từ cùng minibatch. Tham số hóa $T$ bằng mạng nơ-ron dẫn tới *MINE* (ước lượng thông tin tương hỗ bằng mạng nơ-ron) :cite:`Belghazi.Baratin.Rajeshwar.ea.2018`.

<!--en:76a55418-->
### Cận NWJ

<!--en:3434f65c-->
Mặc dù cận Donsker–Varadhan chặt ở mức kỳ vọng, hàm logarit nằm bên ngoài $\mathbb{E}_Q[e^T]$ lại tạo ra một độ chệch tinh vi trên các minibatch. Vì $\log$ là hàm lõm, bất đẳng thức Jensen suy ra logarit của trung bình batch xét trung bình nhỏ hơn logarit của kỳ vọng thực. Trừ đi một số nhỏ hơn sẽ đẩy ước lượng trên batch $\overline{T} - \log \overline{e^T}$ chệch *lên trên* xét theo trung bình, một tính chất không mong muốn đối với bộ ước lượng của một cận dưới.

<!--en:0bf96af9-->
Ta có thể loại bỏ hàm logarit ngoài cùng bằng bất đẳng thức tiếp tuyến sơ cấp $\log z \leq z/e$, đúng với mọi $z > 0$ và đạt dấu bằng tại $z = e$. Áp dụng nó cho $Z = \mathbb{E}_Q[e^T]$ trong :eqref:`eq_mdl-dv_bound` cho ta, với mọi critic $T$:

<!--en:29a65e98-->
Đây là *cận NWJ* :cite:`Nguyen.Wainwright.Jordan.2010`. Với mọi critic cố định $T$, cận NWJ không bao giờ lớn hơn cận DV và chỉ khớp với DV khi $Z = e$. Cận đạt độ chặt tại $T^* = 1 + \textrm{pmi}$: trong khi DV bất biến khi cộng hằng số vào critic thì NWJ neo chặt hằng số đó bằng $1$. Viết $e^{-1}\, \mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ cho thấy NWJ đơn giản là cận đối ngẫu tổng quát của phân kỳ f trong :numref:`sec_mdl-f-gan-dual` khi chuyên biệt hóa cho phân kỳ KL, $D_{\textrm{KL}}(P \| Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T-1}]$, được thiết lập ở đó từ liên hợp lồi của $u \log u$. Riêng với phân kỳ KL, cận Donsker–Varadhan làm chặt hơn ngặt so với cận tổng quát ấy.

<!--en:4199ee47-->
Vì không còn hàm logarit bao ngoài kỳ vọng thứ hai, việc tính :eqref:`eq_mdl-nwj_bound` trên minibatch cho một ước lượng *không chệch* của cận dưới. Tuy nhiên, không chệch không đồng nghĩa với đáng tin cậy. Tại critic tối ưu, $e^{T^*-1} = e^{\textrm{pmi}}$ chính là tỷ số mật độ $p(x,y)/(p(x)p(y))$. Kỳ vọng của nó trên các cặp độc lập bằng $1$, nhưng khi $X$ và $Y$ phụ thuộc mạnh, một tỷ phần cực nhỏ những giá trị khổng lồ nằm lẫn giữa vô số giá trị gần 0 lại chi phối toàn bộ kỳ vọng ấy. Bất kỳ batch nào tình cờ bỏ lỡ các đỉnh nhọn hiếm hoi đó đều sẽ đánh giá quá thấp số hạng thứ hai và do đó vọt lố qua cả cận. Chúng ta sẽ lượng hóa và đo lường hiện tượng này trong :numref:`subsec_mdl-exact-critics`.

<!--en:e42a6222-->
## InfoNCE

<!--en:3cf9d5d7-->
### Hàm mất mát tương phản

<!--en:99929156-->
Vì số hạng hàm mũ $e^T$ trong hai cận DV và NWJ không được chuẩn hóa, chỉ một cặp cực đoan duy nhất cũng có thể lấn át toàn bộ batch. InfoNCE tránh sự mất ổn định này bằng cách chuẩn hóa *ngay bên trong* batch, buộc các ứng viên phải cạnh tranh trực tiếp với nhau. Cụ thể, chúng ta rút một cặp *dương* $(x, y^+) \sim P_{X,Y}$, gọi $x$ là *điểm neo*, cùng với $N - 1$ *mẫu âm* $y_2, \ldots, y_N$ rút độc lập từ phân phối biên $P_Y$. Ta chấm điểm toàn bộ $N$ ứng viên bằng một hàm critic $T(x, y)$ rồi đưa các điểm số qua hàm softmax để dự đoán ứng viên nào là bạn cặp thực sự. *Hàm mất mát InfoNCE* :cite:`Oord.Li.Vinyals.2018` chính là entropy chéo thu được:

<!--en:fedf1620-->
trong đó kỳ vọng lấy trên cả cặp dương lẫn $N - 1$ mẫu âm. Ước lượng thông tin tương hỗ tương ứng lấy $\log N$ trừ đi hàm mất mát này:

<!--en:7be06814-->
Một số bài báo viết mẫu số dưới dạng trung bình cộng $\frac{1}{N}\sum_{j=1}^N e^{T(x, y_j)}$, khi đó kỳ vọng của logarit tỷ số bằng thẳng $\hat{I}_{\textrm{NCE}}$. Về mặt ý niệm, $\mathcal{L}_{\textrm{NCE}}$ đơn giản là hàm entropy chéo phân loại $N$ lớp, trong đó các lớp chính là những mẫu khác trong cùng batch chứ không phải bộ nhãn cố định cho trước. Đây là hàm mục tiêu huấn luyện đứng sau CPC, SimCLR và CLIP :cite:`Oord.Li.Vinyals.2018,Chen.Kornblith.Norouzi.ea.2020,radford2021learning`, nơi $x$ và $y$ là hai góc nhìn hoặc hai phương thức biểu diễn của cùng một mẫu dữ liệu còn các mẫu còn lại trong batch đóng vai trò mẫu âm.

<!--en:983c9e5c-->
![Bài toán InfoNCE. Trái: điểm neo $x$ được critic chấm điểm đối với bạn cặp dương $y^+$ rút đồng thời cùng nó và $N-1$ mẫu âm rút độc lập từ phân phối biên; các tia biểu diễn điểm số $T(x, y_j)$. Phải: hàm softmax trên $N$ điểm số phải nhận diện đúng mẫu dương. Entropy chéo thu được chứng nhận cận $I(X;Y) \geq \log N - \mathcal{L}_{\textrm{NCE}}$, một cận không bao giờ vượt quá $\log N$.](../img/mdl-it-infonce-pos-neg.svg)

<!--en:24110e1d-->
:numref:`fig_mdl-infonce-pos-neg` minh họa cách thiết lập này. Trong trường hợp không tầm thường nhỏ nhất là $N = 2$, mô hình chỉ đối mặt với một mẫu âm duy nhất và hàm mất mát rút gọn về entropy chéo nhị phân: phân biệt bạn cặp thực với một mẫu gây nhiễu. Ngay cả một mô hình hoàn hảo khi ấy cũng chỉ chứng minh được rằng nó đã chọn đúng một trong hai phương án, nên ước lượng bị chặn trên ở mức $\ln 2 = 0.69$ nat.

<!--en:897a201e-->
### Cận InfoNCE

<!--en:42b91ade-->
Mệnh đề dưới đây xác nhận việc cực tiểu hóa hàm mất mát InfoNCE chứng nhận một cận dưới cho thông tin tương hỗ, đồng thời chỉ rõ ngưỡng trần $\log N$ xuất phát từ đâu :cite:`Poole.Oord.Alemi.ea.2019`.

<!--en:14fcad0d-->
**Mệnh đề (cận InfoNCE).** *Với mọi hàm critic đo được $T$ và mọi số nguyên $N \geq 1$,*

<!--en:9a253bce-->
*Hơn nữa, vế phải không vượt quá $\log N$.*

<!--en:39f46a17-->
**Chứng minh.** Đánh số các ứng viên là $y_1 = y^+, y_2, \ldots, y_N$ rồi gom chúng vào một túi ngẫu nhiên duy nhất $V = (Y_1, \ldots, Y_N)$, trong đó các mẫu âm $Y_{2:N}$ độc lập với $(X, Y_1)$. Chiến lược chứng minh là thay biến lẻ $Y$ bằng túi $V$, xây dựng một phân phối có điều kiện đã chuẩn hóa trên không gian các túi khi biết $X$, rồi áp dụng cận Barber–Agakov.

<!--en:c8aa1ae5-->
*Bước 1: các mẫu âm độc lập không mang thêm thông tin.* Theo quy tắc dây chuyền cho thông tin tương hỗ (:numref:`sec_mdl-mutual-information`), ta có $I(X; Y_1, Y_{2:N}) = I(X; Y_1) + I(X; Y_{2:N} \mid Y_1)$. Vì $Y_{2:N}$ độc lập với cặp $(X, Y_1)$ nên nó vẫn độc lập với $X$ khi đã biết $Y_1$. Số hạng thứ hai do đó bằng $0$, suy ra $I(X; V) = I(X; Y)$.

<!--en:74a797fb-->
*Bước 2: tỷ số softmax xác định một mô hình đã chuẩn hóa.* Đây là phép tính mấu chốt. Định nghĩa điểm softmax đã co giãn lại

<!--en:13f02a28-->
nhận giá trị trong nửa khoảng $(0, N]$. Gọi $p(v)$ là phân phối của một túi gồm $N$ lần rút độc lập từ $P_Y$, tính cả vị trí đầu tiên. Vì cả $N$ phần tử đều độc lập và cùng phân phối nên mọi phép hoán vị vị trí của chúng đều giữ nguyên $p(v)$. Hệ quả là cả $N$ tỷ số $e^{T(x, Y_i)} / \left(\frac{1}{N}\sum_j e^{T(x, Y_j)}\right)$ đều có cùng kỳ vọng dưới phân phối $p(v)$, và với mọi điểm cố định $x$ ta có

<!--en:39e308f0-->
Do đó $q(v \mid x) = p(v)\, \gamma(x, v)$ là một phân phối xác suất có điều kiện hợp lệ trên không gian các túi.

<!--en:0463ecd4-->
*Bước 3: áp dụng cận Barber–Agakov cho túi.* Vì $Y_1$ có phân phối biên $P_Y$ và độc lập với $Y_{2:N}$, phân phối biên của túi $V$ cũng chính là $p(v)$. Áp dụng dạng tỷ số của :eqref:`eq_mdl-ba_bound` cho cặp $(X, V)$ với vai trò hai biến hoán đổi cho nhau (nhờ tính đối xứng của $I$) cho ta

<!--en:e469f5b6-->
Đẳng thức cuối cùng đúng vì $\log \gamma$ bằng $\log N$ cộng với logarit xác suất softmax gán cho mẫu dương. Kết hợp với Bước 1 sẽ hoàn tất chứng minh cận dưới. Cuối cùng, do xác suất softmax của mẫu dương không thể vượt quá $1$, ta luôn có $\mathcal{L}_{\textrm{NCE}} \geq 0$, suy ra vế phải tối đa bằng $\log N$. $\blacksquare$

<!--en:51344a5a-->
Theo trực giác, việc chọn đúng bạn cặp thực sự từ $N$ ứng viên – ngay cả khi không mắc chút lỗi nào – chỉ chứng tỏ tối đa $\log N$ nat: đúng bằng lượng thông tin chứa trong một lựa chọn duy nhất giữa $N$ phương án. Không một critic nào vắt ra được nhiều thông tin hơn từ bài toán ấy, cũng giống như một bộ phân loại $10$ lớp không bao giờ chứng nhận vượt quá $\ln 10$ nat. Tăng số lượng ứng viên $N$ giúp nâng ngưỡng trần này lên, và đó là một động lực thường được viện dẫn cho việc dùng kích thước batch lớn trong các phương pháp học tương phản như CPC, SimCLR và CLIP. Tuy nhiên đó chưa phải toàn bộ câu chuyện: như ta sẽ thấy ở cuối mục này, một cận chặt hơn không đồng nghĩa với một biểu diễn tốt hơn. Hàm mất mát đạt cực tiểu tại mọi critic có dạng $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$, trong đó $c(x)$ là hàm tùy ý chỉ phụ thuộc vào điểm neo (Bài tập :exref:`ex_mdl-mutual-information-optimal-critic`).

<!--en:094579b7-->
### Ngưỡng trần với critic chính xác

<!--en:8185c195-->
Người ta dễ kỳ vọng một cách tự nhiên rằng khi dùng critic chính xác $T = \textrm{pmi}$, ước lượng $\hat{I}_{\textrm{NCE}}$ sẽ bám sát thông tin thực $I(X; Y)$ suốt lên tới tận $\log N$ rồi mới gãy ngang tại một góc nhọn. Thế nhưng thay trực tiếp $T = \textrm{pmi}$ vào :eqref:`eq_mdl-infonce_est` lại hé lộ một hành vi mềm hơn và cũng đáng suy ngẫm hơn:

<!--en:c0c6758f-->
Ước lượng bằng thông tin tương hỗ thực trừ đi một độ hụt không âm (theo mệnh đề trên). Ta có thể ước lượng nhanh độ lớn của độ hụt này bằng một phép tính nháp gọn nhẹ. Bên trong hàm logarit là trung bình cộng của $N$ số hạng: $N - 1$ mẫu âm độc lập với $x$ nên mỗi số hạng có kỳ vọng bằng $1$ (đồng nhất thức thứ hai đã kiểm tra ở đầu mục), đóng góp xấp xỉ $1$ vào trung bình; trong khi đó, riêng mẫu dương đóng góp $e^{\textrm{pmi}(x, y^+)}/N$, cỡ khoảng $e^I / N$ đối với một cặp điển hình. Thay trung bình ngẫu nhiên bằng giá trị điển hình này cho ta

<!--en:f30197db-->
Vế phải là một hàm cực tiểu trơn giữa $I$ và $\log N$. Nó bám sát $I$ khi $e^I \ll N$, tiệm cận $\log N$ khi $e^I \gg N$, nhưng uốn thấp xuống dưới cả hai giá trị trong miền chuyển tiếp: ngay tại mốc $I = \log N$, công thức nhận giá trị $\log N - \log 2$, tức hụt mất $0.69$ nat. Phỏng đoán ban đầu của ta đã quên rằng mẫu dương cũng nằm ngay trong mẫu số của chính nó bên cạnh các mẫu âm có trung bình bằng $1$; mẫu dương chỉ thực sự áp đảo mẫu số khi $e^I$ lớn vượt hẳn $N$.

<!--en:f3caa92d-->
Vì việc thay trung bình của một biến ngẫu nhiên đuôi nặng bằng kỳ vọng chỉ là phép xấp xỉ thô, ta cần kiểm chứng :eqref:`eq_mdl-infonce-smooth-min` bằng thực nghiệm. Với $N = 128$ và $I = 4$, công thức dự đoán $3.6$ nat mặc dù ngưỡng trần $\ln 128 = 4.85$ trông vẫn còn khá xa. Trong đoạn mã dưới đây, ta chấm điểm đồng thời toàn bộ $N \times N$ cặp trong một batch: hàng thứ $i$ ghép điểm neo $x_i$ với mọi $y_j$, nên phần tử trên đường chéo là cặp dương còn $N - 1$ phần tử ngoài đường chéo là các mẫu âm của nó. Dù các hàng dùng chung tập ứng viên, bất đẳng thức cận vẫn hoàn toàn hợp lệ (Bài tập :exref:`ex_mdl-mi-estimation-in-batch-negatives`). Hãy quét giá trị thực $I(X; Y)$ ứng với $N = 16$, $128$ và $1024$ (có ngưỡng trần lần lượt là $2.77$, $4.85$ và $6.93$ nat) để đối chiếu ước lượng thực nghiệm với giá trị chuẩn.

<!--en:9c31c223-->
Không một đường cong nào có điểm gãy nhọn. Mỗi đường đều tách khỏi đường phân giác từ rất sớm rồi uốn cong mượt mà về phía ngưỡng trần tương ứng, với toàn bộ chín giá trị in ra đều nằm cách dự đoán của :eqref:`eq_mdl-infonce-smooth-min` trong phạm vi $0.1$ nat. Tại $I = 1$, mọi kích thước batch đều lệch khỏi giá trị thực không quá $0.1$ nat. Đến $I = 4$, batch cỡ $128$ chỉ còn báo cáo $3.7$ nat, và ngay cả $N = 1024$ cũng bắt đầu tụt nhẹ lại phía sau. Tại $I = 7$, vừa nhỉnh qua ngưỡng trần $6.93$ một chút, ước lượng với $N = 1024$ chỉ đạt $6.3$.

<!--en:98750ce8-->
Hai tính chất toán học chính xác giải thích hiện tượng này. Thứ nhất, trung bình bên trong hàm logarit luôn lớn hơn hoặc bằng riêng số hạng của mẫu dương $e^{\textrm{pmi}(x, y^+)}/N$, nên độ hụt tối thiểu bằng $\mathbb{E}[\textrm{pmi}(x, y^+)] - \log N = I - \log N$, khôi phục lại ngưỡng trần cứng $\log N$. Thứ hai, độ hụt chỉ hoàn toàn triệt tiêu ở giới hạn $N \to \infty$ (Bài tập :exref:`ex_mdl-mutual-information-optimal-critic`). Ngưỡng trần cứng $\log N$ chẳng qua chỉ là biểu hiện lộ liễu nhất của độ hụt do batch hữu hạn này.

<!--en:0457c836-->
Sự nén trơn ấy cũng khiến việc suy ngược giá trị thực từ giá trị ước lượng trở nên rất bấp bênh. Khi dùng $N = 128$, con số đo được $3.7$ ứng với $4$ nat thực và con số gần $4.75$ ứng với $7$ nat thực, nghĩa là toàn bộ miền giá trị thực từ $4$ nat đến vô cực bị ép chặt vào $1.2$ nat cuối cùng trên thang đo.

<!--en:057c7acd-->
Bài toán phân loại ảnh giúp đặt những con số này vào bối cảnh thực tế rõ nét hơn. Giả sử hai góc nhìn của cùng một bức ảnh đều đủ sức xác định lớp của ảnh trong số $1{,}000$ hạng mục cân bằng. Vì nhãn lớp là hàm của từng góc nhìn, bất đẳng thức xử lý dữ liệu (:numref:`subsec_mdl-dpi`) kéo theo hai góc nhìn chia sẻ với nhau ít nhất lượng entropy của nhãn, tức $\ln 1000 = 6.91$ nat. Hàm mất mát InfoNCE với $N = 128$ ứng viên không bao giờ chứng nhận được con số nào tiệm cận mức ấy, và ngay cả với $N = 1024$ ước lượng cũng chỉ báo cáo $6.3$ khi lượng thông tin chung thực sự là $7$. Câu hỏi liệu hai góc nhìn có giữ đủ thông tin phục vụ phân loại chi tiết hay không đơn giản là không thể đọc ra từ một con số như vậy.

<!--en:e2d82e61-->
### So sánh các bộ ước lượng khi biết critic chính xác

<!--en:537cb5ba-->
Bây giờ ta có thể đặt DV, NWJ và InfoNCE lên bàn cân công bằng: cùng kích thước batch $N = 128$, mỗi phương pháp đều được cung cấp đúng critic tối ưu chính xác $T^* = 1 + \textrm{pmi}$ (cộng thêm một hằng số không làm thay đổi giá trị InfoNCE). Hai bộ ước lượng DV và NWJ lấy các cặp độc lập từ $N$ cặp ghép lệch bên trong batch, và tính chất đuôi nặng đã lưu ý trước đó cho phép ta dự đoán chính xác điều gì sẽ xảy ra ngay trước khi chạy một dòng mã nào.

<!--en:dfa2561c-->
Một cặp rút từ phân phối đồng thời điển hình có giá trị pmi nằm gần $I$. Dưới phân phối tích độc lập $P_X \otimes P_Y$, một cặp như thế chỉ xuất hiện ngẫu nhiên với xác suất xấp xỉ $e^{-I}$, bởi $p(x)\,p(y) = p(x, y)\,e^{-\textrm{pmi}}$. Nói cách khác, trung bình cứ khoảng $e^I$ cặp ghép lệch thì mới có một cặp trông hợp lý tới mức giống như cặp thật. Mỗi *cặp hiếm* như vậy mang trọng số khổng lồ $e^{\textrm{pmi}} \approx e^I$, và chính chúng gánh trọn toàn bộ giá trị kỳ vọng $\mathbb{E}[e^{\textrm{pmi}}] = 1$. Một batch cỡ $N$ chứa trung bình khoảng $N e^{-I}$ cặp hiếm: xấp xỉ sáu cặp tại $I = 3$, hai cặp tại $I = 4$ và chỉ còn $0.3$ cặp tại $I = 6$.

<!--en:19a0e6c5-->
Chừng nào một batch còn chứa vài cặp hiếm, trung bình mẫu của $e^{\textrm{pmi}}$ vẫn neo quanh mức $1$ và cả ba cận đều khớp nhau. Nhưng ngay khi số lượng kỳ vọng $N e^{-I}$ rơi xuống dưới $1$, phần lớn các batch không còn chứa nổi một cặp hiếm nào. Hãy gọi những batch như vậy là batch *đói mẫu*. Trên một batch đói mẫu, trung bình của $e^{\textrm{pmi}}$ sát bằng không: khi ấy NWJ báo cáo trung bình batch của $T^*$ trừ đi một lượng gần bằng không (tức khoảng $I + 1$, vọt cao hơn thực tế một nat), trong khi DV trừ đi logarit của một số cực nhỏ nên vọt lố lên cao hàng chục nat.

<!--en:94d14f76-->
Vì NWJ là ước lượng không chệch, bắt buộc phải có một thái cực đối trọng cân bằng lại những batch đói mẫu đó. Đối trọng ấy chính là các batch *trúng độc đắc* – những batch tình cờ bắt trúng một cặp ghép lệch có $e^{\textrm{pmi}} \geq N$. Chỉ một cặp như vậy cũng cộng thêm ít nhất $1$ vào trung bình batch của $e^{\textrm{pmi}}$ và kéo tụt ước lượng NWJ xuống ít nhất một nat, đưa nó về gần $I$ hoặc đôi khi tụt sâu xuống dưới rất xa. Tại $I = 6$, một cặp hiếm có $e^{\textrm{pmi}} \approx e^6 = 403 > N$, nên mọi batch chứa cặp hiếm đều trở thành batch trúng độc đắc. Với kỳ vọng $0.3$ cặp hiếm trên mỗi batch, cứ khoảng bốn batch thì có một batch trúng độc đắc, còn đa số các batch còn lại đều rơi vào cảnh đói mẫu.

<!--en:2b5330df-->
InfoNCE lại hành xử hoàn toàn khác. Nhờ chuẩn hóa ngay bên trong từng hàng của batch, một mẫu âm quá thuyết phục cùng lắm chỉ ảnh hưởng tới một hàng softmax duy nhất. Vì thế ước lượng sẽ đứng vững ngay tại mức mà :eqref:`eq_mdl-infonce-smooth-min` dự đoán, tức khoảng $4.6$ nat khi $I = 6$. Hãy lưu ý rằng ngưỡng chuyển giao $N e^{-I} \approx 1$ diễn ra đúng tại $I \approx \ln N$. Như vậy logarit của kích thước batch giới hạn DV và NWJ ngặt nghèo không kém gì giới hạn InfoNCE; chỉ khác ở chỗ DV và NWJ che giấu giới hạn đó đằng sau phương sai bùng nổ thay vì một ngưỡng trần hiển hiện rõ ràng.

<!--en:774b2ff0-->
Chúng ta hãy kiểm nghiệm những dự đoán trên bằng cách rút $200$ batch ở mỗi mức giá trị $I$. Vì các phân phối đuôi nặng làm biến dạng mạnh trung bình mẫu và độ lệch chuẩn, ta báo cáo trung vị và khoảng tứ phân vị cho từng cận, kèm thêm trung bình mẫu riêng cho NWJ. Hai cột cuối theo dõi tỷ phần batch đói mẫu (trung bình $e^{\textrm{pmi}} < 0.1$) cùng tỷ phần batch trúng độc đắc ($\max e^{\textrm{pmi}} \geq N$), còn đồ thị đối chiếu trực tiếp ba đường trung vị.

<!--en:02bcc338-->
Cho đến mốc $I = 3$, cả ba đường trung vị đều bám sát giá trị thực trong phạm vi khoảng $0.2$ nat, hầu như chưa xuất hiện batch đói mẫu hay trúng độc đắc nào, và InfoNCE có độ phân tán hẹp nhất. Vượt qua mốc đó, các batch đói mẫu xuất hiện đúng như tính toán: tối đa khoảng một phần mười tại $I = 4$, xấp xỉ một phần ba tại $I = 5$ và chiếm quá nửa tại $I = 6$.

<!--en:a3da71dd-->
Ở hàng $I = 6$, trung vị của NWJ leo lên khoảng $7 = I + 1$ với tứ phân vị trên nằm chồng sát ngay đó, chứng tỏ một nửa số batch vọt cao hơn giá trị thực trọn một nat. Khoảng một phần tư số batch thuộc nhóm trúng độc đắc kéo trung bình mẫu lùi về nằm cách mốc chuẩn $6$ chừng nửa nat. DV còn tệ hơn nhiều: trung vị vọt cao hơn giá trị thực vài nat, còn tứ phân vị trên vọt lên hàng chục nat khiến đường biểu diễn lao thẳng ra khỏi mép trên khung đồ thị. Trái lại, InfoNCE giữ mức ổn định vững chắc tại $4.6$ nat với khoảng tứ phân vị chưa tới $0.1$.

<!--en:bac98070-->
Ta cũng tính được chính xác độ phân tán của NWJ bằng giải tích. Số hạng cặp ghép lệch của nó là trung bình batch của $e^{\textrm{pmi}}$ có phương sai bằng $(e^{2I} - 1)/N$. Tại $I = 6$ và $N = 128$, con số đó tương ứng độ lệch chuẩn lên tới $36$ nat, do những batch trúng độc đắc cực đoan chi phối, vốn hiếm đến mức $200$ lần rút mẫu họa hoằn lắm mới bắt gặp (Bài tập :exref:`ex_mdl-mi-estimation-heavy-tails`).

<!--en:a1f9bc96-->
Không có hiện tượng nào ở trên mâu thuẫn với các bất đẳng thức biến phân vốn phát biểu cho kỳ vọng quần thể. Trái lại, chúng cho thấy cách các cận biến phân dung hòa với giới hạn phi phân phối ở :numref:`subsec_mdl-mi-distribution-free`. InfoNCE không thể vượt quá $\log N$ (với $N$ tối đa bằng cỡ mẫu), nên tự thân cấu trúc của nó đã tuân thủ giới hạn logarit. DV và NWJ được tự do in ra những con số lớn hơn, nhưng bất cứ khi nào làm vậy, ước lượng trên batch của chúng không còn là những cận dưới đáng tin cậy nữa.

<!--en:4105d2a8-->
### Huấn luyện hàm critic

<!--en:30099ef7-->
Trong các ứng dụng thực tế, ta không hề biết trước hàm pmi thực nên bắt buộc phải học critic từ dữ liệu. Khi một hàm mất mát tương phản báo cáo giá trị thấp hơn thông tin tương hỗ thực, làm sao phân biệt được phần thiếu hụt ấy đến từ critic chưa hoàn hảo hay đến từ bản thân độ hụt của cận? Để giải đáp, ta hãy huấn luyện một critic bộ mã hóa kép mang đúng kiến trúc mà CLIP và SimCLR sử dụng: hai mạng nhỏ $g, h : \mathbb{R} \to \mathbb{R}^{16}$ nhúng riêng $x$ và $y$, còn giá trị critic là tích vô hướng $T(x, y) = g(x)^\top h(y)$. Khi đó toàn bộ ma trận điểm kích thước $N \times N$ của cả batch tính được chỉ bằng một phép nhân hai ma trận embedding, giảm số lần chạy mạng từ $N^2$ xuống còn $2N$. Ta sinh hai tập mẫu rời nhau gồm $4{,}096$ cặp tại hệ số tương quan $\rho = 0.99$ (thông tin thực bằng $1.96$ nat), một tập dùng để huấn luyện và một tập dùng để đánh giá.

<!--en:b4a0664f-->
Mỗi bộ mã hóa là một perceptron đa tầng gồm hai tầng ẩn với $64$ nút ReLU và khởi tạo đều Glorot. Trên ma trận điểm kích thước $N \times N$ thu được, hàm mất mát InfoNCE đơn giản là hàm entropy chéo đa lớp tiêu chuẩn, trong đó nhãn đích của hàng thứ $i$ chính là chỉ số đường chéo $i$ của cặp dương tương ứng.

<!--en:816d31e6-->
Ta huấn luyện mạng qua $1{,}000$ bước Adam với tốc độ học $10^{-3}$ trên các minibatch gồm $N = 128$ cặp lấy mẫu từ tập huấn luyện, sau đó bọc mô hình đã học thành hàm `critic_np` nhận trực tiếp mảng NumPy giống hệt hàm `exact_scores`.

<!--en:ed28a5ed-->
Để tách bạch dứt khoát sai số của critic khỏi độ hụt của cận, ta đánh giá cả critic học được lẫn critic chính xác trên *cùng* các batch kiểm định tách riêng. Dưới đây, ta chia tập đánh giá thành các batch rời nhau có kích thước $N \in \{2, 8, 32, 128\}$ rồi lấy trung bình cận InfoNCE trên chúng. Lưu ý rằng một critic huấn luyện ở cỡ batch $N = 128$ hoàn toàn đánh giá được ở mọi kích thước batch khác, bởi nghiệm critic tối ưu $\textrm{pmi}(x, y) + c(x)$ không hề phụ thuộc vào $N$.

<!--en:d2097037-->
Qua mọi kích thước batch, critic học được bám sát critic chính xác trong phạm vi vài phần trăm nat. Do đó khoảng hụt còn lại so với mức chuẩn $1.96$ nat thuộc trọn về bản thân độ hụt của cận, khép hẹp dần khi $N$ tăng cho đến khi cả hai critic cùng chạm mức khoảng $1.9$ nat tại $N = 128$. Hãy nhìn kỹ vào cột $N = 8$: ngưỡng trần $\ln 8 = 2.08$ vốn đã nằm cao hơn giá trị thực $1.96$, nên mức hụt xấp xỉ $0.55$ nat không phải do đụng trần cứng. Đó chính là độ hụt cực tiểu trơn của cận mà :eqref:`eq_mdl-infonce-smooth-min` dự đoán ở mức khoảng $0.6$ nat. Tất nhiên, cặp biến Gauss vô hướng là bài toán dễ đối với mạng critic; trong không gian nhiều chiều, sai số xấp xỉ của critic không còn nhỏ không đáng kể nữa, và khi không biết trước giá trị chuẩn thì không thể tách rời hai nguồn thiếu hụt này.

<!--en:83445408-->
Các hệ thống học tương phản như SimCLR điều chỉnh nhẹ kiến trúc critic: chúng chuẩn hóa hai vector embedding $z_x$ và $z_y$ về độ dài đơn vị rồi chia độ tương đồng cosin cho tham số *nhiệt độ* $\tau$, đặt $T(x, y) = \textrm{sim}(z_x, z_y)/\tau$ :cite:`Chen.Kornblith.Norouzi.ea.2020`. Nhiệt độ điều khiển độ sắc của phân phối softmax khi tách các ứng viên, đồng thời tự áp đặt thêm một ngưỡng trần thứ hai. Vì độ tương đồng cosin nằm trong đoạn $[-1, 1]$, hai điểm số bất kỳ chênh nhau tối đa $2/\tau$, nên một critic dùng cosin không bao giờ chứng nhận đạt tới hoặc vượt $2/\tau$ nat bất kể $N$ lớn đến đâu (Bài tập :exref:`ex_mdl-mutual-information-temperature`): giới hạn này khóa cận dưới mức $4$ nat khi $\tau = 0.5$ và dưới $20$ nat khi $\tau = 0.1$. Do vậy nhiệt độ quá lớn sẽ bóp nghẹt cận thông tin từ rất lâu trước khi kích thước batch kịp trở thành nút thắt.

<!--en:25dc3d95-->
Trong thực hành, ta nên lựa chọn bộ ước lượng nào? Với cặp biến một hoặc hai chiều chia sẻ tối đa vài nat thông tin, đếm láng giềng gần nhất là công cụ thích hợp: ước lượng KSG đạt độ chính xác trong vòng $0.1$ nat ở chế độ đó. Ngược lại, với các vector nhiều chiều, không một bộ ước lượng nào trong mục này đo chính xác được lượng thông tin tương hỗ lớn, nên câu hỏi thực tế dịch chuyển từ hai góc nhìn chia sẻ *chính xác bao nhiêu* thông tin sang *ít nhất bao nhiêu*. InfoNCE trả lời câu hỏi cận dưới đó một cách tin cậy: hãy huấn luyện với số lượng mẫu âm lớn nhất mà bộ nhớ cho phép và diễn giải $\log N - \mathcal{L}_{\textrm{NCE}}$ chặt chẽ như một cận dưới. Một kết quả nằm cách $\log N$ khoảng một nat chỉ cho biết hai góc nhìn chia sẻ tối thiểu chừng ấy thông tin, còn một kết quả thấp có thể đơn giản phản ánh mạng critic chưa đủ mạnh. Về phần DV và NWJ, chúng không có vùng hoạt động tối ưu riêng: ở miền thấp hơn $\log N$ vài nat nơi ước lượng batch của chúng còn đáng tin, InfoNCE đạt độ chính xác gần tương đương mà ổn định hơn hẳn; còn ở miền cao hơn, một minibatch điển hình của chúng sẽ vọt lố nghiêm trọng.

<!--en:f5dd1714-->
Cuối cùng, một cận dưới chặt hơn không tự động sinh ra một biểu diễn tốt hơn. :citet:`Tschannen.Djolonga.Rubenstein.ea.2020` đã chỉ ra rằng hiệu năng trên tác vụ hạ nguồn tương quan rất yếu với độ chặt của cận thông tin tương hỗ được cực đại hóa: những cận lỏng hơn nhiều khi lại tạo ra biểu diễn mạnh hơn, và các lựa chọn kiến trúc cho bộ mã hóa cùng critic đóng vai trò quan trọng ít nhất ngang bằng lượng thông tin ước lượng được. Vì vậy hai câu hỏi nền tảng vẫn còn bỏ ngỏ: làm sao ước lượng tin cậy lượng thông tin tương hỗ lớn trong không gian nhiều chiều, và vì sao cực đại hóa những cận biến phân lỏng lẻo vẫn tạo ra các biểu diễn hiệu quả đến thế.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:b126196d-->
Chỉ từ tập mẫu hữu hạn, thông tin tương hỗ chỉ đo trực tiếp được khi các biến có số chiều thấp và lượng thông tin chia sẻ ở mức vừa phải. Vượt ra ngoài chế độ đó, mọi bộ ước lượng đều chịu ràng buộc từ logarit của số lượng kết cục mà nó phân biệt nổi: $\log b$ đối với biểu đồ tần suất chia $b$ giỏ, xấp xỉ $\log(n/m)$ đối với phép đếm láng giềng gần nhất KSG (thậm chí trong không gian nhiều chiều còn bão hòa thấp hơn xa mức trần đó), và $O(\log n)$ đối với bất kỳ cận dưới phi phân phối nào. Các phương pháp biến phân né tránh việc ước lượng mật độ trực tiếp bằng cách cực đại hóa một cận dưới được tham số hóa qua bộ giải mã hoặc hàm critic. InfoNCE – hàm mục tiêu entropy chéo của học tương phản – có phương sai thấp và hành xử ổn định, đạt xấp xỉ $-\log(e^{-I} + 1/N)$ với critic chính xác và không bao giờ vượt quá $\log N$ trên $N$ ứng viên. Donsker–Varadhan và NWJ tuy không có ngưỡng trần cứng nhưng ước lượng trên minibatch của chúng chỉ giữ được độ tin cậy khi nằm thấp hơn $\log N$ vài nat. Trên bài toán chuẩn Gauss của ta, critic bộ mã hóa kép học được khớp sát critic pmi chính xác tới vài phần trăm nat, xác nhận khoảng hụt quan sát được thuộc về bản thân cận biến phân. Dù vậy, độ chặt của cận thông tin tự thân nó không quyết định chất lượng của biểu diễn học được.

<!--en:2294243a-->
## Bài tập

<!--en:11b8af35-->
1. **Đuôi nặng của hàm mũ pmi.** ● Giả sử $(X, Y)$ là cặp biến Gauss có tương quan $\rho$, thông tin tương hỗ $I = -\tfrac{1}{2}\log(1 - \rho^2)$ và đặt $Q = P_X \otimes P_Y$. Dưới phân phối $Q$, kỳ vọng của $e^{\textrm{pmi}}$ luôn bằng $1$ với mọi $\rho$, mặc dù một cặp độc lập điển hình có $e^{\textrm{pmi}}$ gần bằng $0$ khi $\rho$ tiến sát $1$.
    1. Hãy chứng minh rằng $\mathbb{E}_Q[e^{2\,\textrm{pmi}}] = \int p^2/q = 1/(1 - \rho^2) = e^{2I}$, suy ra $e^{\textrm{pmi}}$ có phương sai $e^{2I} - 1$ dưới phân phối $Q$. *Gợi ý:* hàm dưới dấu tích phân tỷ lệ với mật độ Gauss có ma trận độ chính xác $2\boldsymbol{\Sigma}^{-1} - \mathbf{I}$, trong đó $\boldsymbol{\Sigma}$ là ma trận hiệp phương sai của cặp biến và $\det(2\boldsymbol{\Sigma}^{-1} - \mathbf{I}) = 1$.
    1. Một phép hoán vị ngẫu nhiên trên batch để lại trung bình một phần tử $y$ vẫn ghép với đúng $x$ gốc của chính nó. Hãy chỉ ra rằng một điểm bất động như vậy cộng thêm lượng $e^{\textrm{pmi}}/N$ vào trung bình batch của $e^{\textrm{pmi}}$ trên các cặp hoán vị, mang kỳ vọng $e^{2I}/N$: lần lượt bằng $0.43$, $23$ và $1270$ tại $I = 2, 4, 6$ với $N = 128$. Vì sao dùng `np.roll` lại tránh được lỗi này?
    1. Đối với critic tối ưu của NWJ là $T^* = 1 + \textrm{pmi}$, hãy chứng minh ước lượng trên batch có kỳ vọng bằng $I$ khi các cặp ghép lệch được rút độc lập, và khi đó số hạng cặp ghép lệch có phương sai $(e^{2I} - 1)/N$: tương ứng độ lệch chuẩn $0.65$, $4.8$ và $36$ nat tại $I = 2, 4, 6$ với $N = 128$. Hãy chứng minh các cặp dịch vòng $(x_j, y_{j+1})$ trong ô mã cũng có đúng phương sai đó với mọi $N \geq 3$, dù hai số hạng kề nhau dùng chung một biến. *Gợi ý:* hãy lấy điều kiện theo cặp biến dùng chung.
   :exlabel:`ex_mdl-mi-estimation-heavy-tails`

<!--en:2fb71156-->
1. **Cận Barber–Agakov với bộ giải mã Gauss.** Xét cặp biến chuẩn tắc Gauss hai chiều có hệ số tương quan $\rho$, mang lượng thông tin $-\tfrac{1}{2}\log(1 - \rho^2)$, cùng họ bộ giải mã $q(x \mid y) = \mathcal{N}(x; a y, s^2)$ có tham số $a \in \mathbb{R}$ và $s^2 > 0$. Trong cận :eqref:`eq_mdl-ba_bound`, hãy sử dụng entropy vi phân $h(X) = \tfrac{1}{2}\log(2\pi e)$.
    1. Hãy tính tường minh vế phải của :eqref:`eq_mdl-ba_bound` theo $a$ và $s^2$. Hãy cực đại hóa biểu thức theo cả hai tham số và chỉ ra rằng giá trị cực đại đúng bằng thông tin tương hỗ thực.
    1. Nội dung bài học cố định $s^2 = 1$ – tương ứng với việc chỉ huấn luyện bằng sai số bình phương – và tìm được cận tốt nhất là $\rho^2/2$. Hãy chứng minh độ hụt của cận này so với thông tin thực đúng bằng $D_{\textrm{KL}}\big(\mathcal{N}(0, 1 - \rho^2) \,\|\, \mathcal{N}(0, 1)\big)$, khớp với khẳng định trong chứng minh mệnh đề. Độ hụt này biến đổi ra sao khi $\rho \to 1$?
    1. Gọi $\hat{x}(y)$ là bộ dự đoán bất kỳ của $X$ có sai số bình phương trung bình bằng $D$. Hãy dùng bộ giải mã $\mathcal{N}(x; \hat{x}(y), D)$ để chứng minh $I(X; Y) \geq -\tfrac{1}{2}\log D$. Bất đẳng thức tương ứng có dạng gì khi $X \sim \mathcal{N}(0, v)$? Hãy so sánh kết quả với hàm tốc độ–độ méo Gauss $R(D) = \tfrac{1}{2}\log(v/D)$ cho $D < v$ trong :numref:`subsec_mdl-rate-distortion` – lượng thông tin tối thiểu mà mọi mô tả của $X$ cần giữ để đạt sai số bình phương $D$.
   :exlabel:`ex_mdl-mutual-information-ba-gaussian-decoder`

<!--en:5e54e335-->
1. **Nhiệt độ của critic cosin.** Các hệ thống kiểu SimCLR chấm điểm ứng viên bằng $T(x, y) = s(x, y)/\tau$, trong đó $s(x, y) = \textrm{sim}(z_x, z_y) \in [-1, 1]$ là độ tương đồng cosin còn $\tau > 0$ là nhiệt độ. Với một điểm neo $x$, ký hiệu $s_j = s(x, y_j)$ với $y_1 = y^+$ là mẫu dương, và gọi $\ell$ là giá trị mất mát nằm bên trong kỳ vọng :eqref:`eq_mdl-infonce_def`.
    1. Hãy chứng minh $\mathcal{L}_{\textrm{NCE}} \geq \log\big(1 + (N-1)e^{-2/\tau}\big)$, từ đó suy ra $\hat{I}_{\textrm{NCE}} < 2/\tau$ với mọi $N$. Hãy tính giá trị ngưỡng trần $\log N - \log\big(1 + (N-1)e^{-2/\tau}\big)$ cho $N = 4096$ và $\tau \in \{1, 0.5, 0.1\}$ (kết quả thu được xấp xỉ $2.0$, $4.0$ và $8.3$ nat). Khi nào chính nhiệt độ chứ không phải kích thước batch là yếu tố giới hạn cận thông tin?
    1. Hãy chỉ ra rằng $\partial \ell / \partial s_j = p_j/\tau$ với mọi mẫu âm $j \geq 2$, trong đó $p_j$ là xác suất softmax của ứng viên thứ $j$. Hãy biểu diễn $\partial \ell / \partial s_1$ qua các $p_j$.
    1. Hãy chứng minh $\tau \ell \to \max\{0, \max_{j \geq 2} s_j - s_1\}$ khi $\tau \to 0$, đồng thời

       $$\ell = \log N - \frac{1}{\tau}\Big(s_1 - \frac{1}{N}\sum_{j=1}^N s_j\Big) + O(\tau^{-2}) \quad \textrm{as } \tau \to \infty.$$

       Những mẫu âm nào dẫn dắt gradient ở từng giới hạn trên :cite:`Wang.Liu.2021`?
   :exlabel:`ex_mdl-mutual-information-temperature`

<!--en:87a2d7d2-->
1. **Cận entropy từ mẫu hữu hạn.** ● :numref:`subsec_mdl-mi-distribution-free` phát biểu định lý của :citet:`McAllester.Stratos.2020` ở dạng trực quan và chứng minh một phiên bản của nó cho entropy; bài tập này làm sắc bén và vận dụng phép chứng minh đó. Rút một mẫu $S$ gồm $n$ giá trị độc lập cùng phân phối từ một phân phối rời rạc $p$. *Kiểu tần suất* của $S$ ghi lại, ứng với mỗi $i \geq 1$, có bao nhiêu giá trị phân biệt xuất hiện đúng $i$ lần trong $S$ và bỏ qua nhãn cụ thể của các giá trị đó. Gọi $B$ là một hàm của kiểu tần suất đóng vai trò cận dưới tin cậy cho mọi phân phối rời rạc: $P_{S \sim p^n}\big(B \leq H(p)\big) \geq 0.95$ với mọi $p$. Gọi $\mathcal{T}_0$ là kiểu tần suất của mẫu gồm $n$ giá trị hoàn toàn phân biệt nhau.
    1. Bài học đã áp dụng bảo đảm tin cậy trên cho phân phối đều trên $n^2$ giá trị. Hãy chỉ ra rằng bất kỳ số nguyên $M \geq n^2/1.9$ nào cũng dùng được tương tự, kéo theo $B(\mathcal{T}_0) \leq \log M$. Kết quả này cải thiện hơn cận $2 \log n$ một lượng bao nhiêu?
    1. Giả sử $p$ là phân phối đều trên $M = 2^{256}$ giá trị. Cỡ mẫu $n$ phải lớn đến mức nào thì $2 \log n$ mới chạm tới $H(p)$? Điều đó nói lên giới hạn gì về việc đo kiểm entropy của khóa mật mã chỉ từ các mẫu quan sát?
   :exlabel:`ex_mdl-mutual-information-entropy-bounds-samples`

<!--en:f351d130-->
1. **Critic tối ưu cho InfoNCE.** ● Với một điểm neo $x$ và một túi $v = (y_1, \ldots, y_N)$ có $y_1 = y^+$, viết $\ell(x, v) = -\log\big(e^{T(x, y_1)} / \sum_{j=1}^N e^{T(x, y_j)}\big)$ sao cho $\mathcal{L}_{\textrm{NCE}}$ trong :eqref:`eq_mdl-infonce_def` là kỳ vọng của nó.
    1. Hãy chứng minh việc thay $T(x, y)$ bằng $T(x, y) + c(x)$ với hàm $c$ bất kỳ luôn giữ nguyên giá trị $\mathcal{L}_{\textrm{NCE}}$.
    1. Xáo trộn ngẫu nhiên các vị trí trong túi để mẫu dương nằm tại vị trí ngẫu nhiên đều $J$ còn $N - 1$ vị trí kia chứa các mẫu âm. Hãy chứng minh rằng

       $$P(J = i \mid x, y_1, \ldots, y_N) = \frac{e^{\textrm{pmi}(x, y_i)}}{\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}}.$$

       Hãy dùng bất đẳng thức Gibbs để kết luận mọi critic dạng $T(x, y) = \textrm{pmi}(x, y) + c(x)$ đều cực tiểu hóa $\mathcal{L}_{\textrm{NCE}}$.
    1. Ứng với critic tối ưu này, hãy chỉ ra rằng

       $$\hat{I}_{\textrm{NCE}} = I(X;Y) - \mathbb{E}\left[\log \frac{1}{N}\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}\right].$$

       Hãy dùng luật số lớn để lập luận rằng số hạng hiệu chỉnh tiến về không khi $N \to \infty$ nếu $I(X;Y)$ hữu hạn. Hãy tính số hạng hiệu chỉnh này bằng mô phỏng Monte Carlo tại $\rho = 0.99$ và $N = 8$, rồi so sánh với độ hụt giữa giá trị critic chính xác (khoảng $1.4$) và giá trị thực ($1.96$) trong :numref:`subsec_mdl-infonce-learned-critic`.
    1. Công thức xấp xỉ :eqref:`eq_mdl-infonce-smooth-min` thay phần đóng góp của các mẫu âm trong trung bình bằng $1$ và thay $\textrm{pmi}(x, y^+)$ bằng $I$. Hãy dùng bất đẳng thức Jensen để chứng minh phép thay thứ nhất làm giảm ước lượng còn phép thay thứ hai làm tăng ước lượng. Hiệu ứng nào thắng thế trong bảng kết quả ở :numref:`subsec_mdl-infonce-ceiling`?
   :exlabel:`ex_mdl-mutual-information-optimal-critic`

<!--en:3a1672b5-->
1. **Mẫu âm nội bộ batch và hàm mất mát đối xứng.** Các ô mã trong :numref:`subsec_mdl-infonce-learned-critic` chấm điểm toàn bộ $N \times N$ cặp của một batch gồm $N$ cặp độc lập $(x_i, y_i)$ và lấy các phần tử ngoài đường chéo của hàng thứ $i$ làm mẫu âm cho điểm neo $x_i$.
    1. Hãy chỉ ra rằng từng hàng riêng lẻ thỏa mãn đầy đủ giả thiết của mệnh đề InfoNCE: các ứng viên $y_j$ với $j \neq i$ đều rút từ $P_Y$ và độc lập với $(x_i, y_i)$. Từ đó kết luận mất mát trung bình trên các hàng $\mathcal{L}$ chứng nhận cận $I(X; Y) \geq \log N - \mathcal{L}$ theo kỳ vọng.
    1. Các hàng dùng chung tập ứng viên nên mất mát giữa các hàng phụ thuộc nhau. Sự phụ thuộc này có làm ảnh hưởng tới tính hợp lệ của cận, giá trị kỳ vọng của mất mát hàng trung bình hay phương sai của nó không?
    1. Mô hình CLIP dùng hàm mất mát đối xứng bằng trung bình cộng của entropy chéo theo hàng và entropy chéo theo cột. Hãy chứng minh hàm mất mát đối xứng này cũng chặn dưới $I(X; Y)$ theo đúng cách tương tự với cùng ngưỡng trần $\log N$.
    1. Một critic kết hợp $T(x, y)$ đặt mạng lên cặp nối ghép cần $N^2$ lần chạy mạng để tính ma trận điểm của một batch, trong khi critic tách biến $g(x)^\top h(y)$ chỉ cần $2N$ lần. Hãy tính cả hai con số đối với kích thước batch $N = 32{,}768$ của CLIP. Critic tách biến không thể biểu diễn mọi hàm hai biến tùy ý; tuy nhiên hãy chứng minh hàm pmi của cặp biến Gauss biểu diễn tách biến được với không gian nhúng ba chiều, và riêng đối với InfoNCE thì hai chiều là đủ.
   :exlabel:`ex_mdl-mi-estimation-in-batch-negatives`

<!--en:708fe972-->
1. **Lấy mẫu âm dưới góc nhìn PMI dịch mức.** ● Mô hình skip-gram kèm lấy mẫu âm – phương pháp huấn luyện của word2vec – chấm điểm từ trung tâm $w$ và từ ngữ cảnh $o$ bằng tích vô hướng $s(w, o) = \mathbf{u}_o^\top \mathbf{v}_w$ giữa hai vector từ. Mô hình học cách phân biệt những cặp thực sự xuất hiện trong kho ngữ liệu với các cặp có từ ngữ cảnh là một trong $K$ từ nhiễu rút từ phân phối $P$. Gọi $p(w, o)$ là tần suất của cặp trong tổng số các cặp (trung tâm, ngữ cảnh) của kho ngữ liệu, với hai phân phối biên $p(w)$ và $p(o)$. Lấy trung bình trên toàn kho ngữ liệu, hàm mất mát có dạng

   $$\ell = -\sum_{w, o} p(w, o) \log \sigma\big(s(w, o)\big) - K \sum_{w} p(w) \sum_{o} P(o) \log \sigma\big(-s(w, o)\big),$$

   trong đó $\sigma(s) = 1/(1 + e^{-s})$ là hàm sigmoid. Giả sử không gian nhúng đủ số chiều để mọi điểm số $s(w, o)$ đều chọn độc lập nhau.
    1. Hãy chứng minh $\ell$ đạt cực tiểu tại $s^*(w, o) = \log \frac{p(w, o)}{p(w)\, P(o)} - \log K$, biểu thức này bằng đúng $\textrm{pmi}(w, o) - \log K$ khi $P$ là phân phối từ đơn $p(o)$ :cite:`Levy.Goldberg.2014`.
    1. Thuật toán word2vec rút từ nhiễu với xác suất tỷ lệ với số lần xuất hiện nâng lên lũy thừa $0.75$. Hãy chỉ ra rằng khi ấy $s^*$ lệch khỏi $\textrm{pmi}(w, o) - \log K$ một số hạng chỉ phụ thuộc vào riêng $o$. Với những từ ngữ cảnh nào thì số hạng phụ này mang dấu âm? Nó tác động thế nào lên các cặp từ hiếm, chẳng hạn cặp "sri lanka" trong bài tập :exref:`ex_mdl-mutual-information-rare-pairs` của :numref:`sec_mdl-mutual-information`?
    1. Hãy so sánh $s^*$ với critic InfoNCE tối ưu ở bài tập :exref:`ex_mdl-mutual-information-optimal-critic`b. Vì sao bài toán phân loại nhị phân của lấy mẫu âm lại ấn định cứng hằng số cộng mà InfoNCE để tự do?
   :exlabel:`ex_mdl-mutual-information-negative-sampling-pmi`

<!--en:472046d9-->
1. [extended] **Pha nén thông tin ở quy mô nhỏ.** ●● :citet:`Shwartz-Ziv.Tishby.2017` khảo sát các mạng tanh có các tầng kết nối đầy đủ với bề rộng 12-10-7-5-4-3-2 trên $4096$ mẫu đầu vào nhị phân độ dài $12$ bit. Với mỗi tầng ẩn $Z$, họ chia kích hoạt của từng nút thành $30$ khoảng đều nhau trên đoạn $[-1, 1]$ rồi tính $I(X;Z)$ và $I(Y;Z)$ từ các giá trị đã chia giỏ. :numref:`subsec_mdl-compression-debate` mô tả cuộc tranh luận học thuật xoay quanh pha nén thông tin mà nhóm tác giả báo cáo.
    1. Giả sử $X$ phân phối đều trên $4096$ mẫu và gọi $Z_{\textrm{bin}}$ là giá trị tầng đã chia giỏ của một mạng tất định. Hãy chứng minh ước lượng chia giỏ của $I(X;Z)$ đúng bằng $H(Z_{\textrm{bin}})$ và không bao giờ vượt quá $\ln 4096 \approx 8.32$ nat. Khi nào đại lượng này giảm xuống trong quá trình huấn luyện?
    1. Cố định một vector ngẫu nhiên $\mathbf{w} \in \mathbb{R}^{12}$ và đặt nhãn $Y = 1$ khi $\mathbf{w}^\top \mathbf{x}$ vượt trung vị của nó trên $4096$ mẫu. Hãy huấn luyện mạng tanh có tầng softmax đặt trên hai nút đầu ra bằng SGD với hàm mất mát entropy chéo trên $85\%$ số mẫu chọn ngẫu nhiên. Hãy vẽ quỹ đạo của mọi tầng ẩn trên mặt phẳng thông tin $\big(I(X;Z), I(Y;Z)\big)$ xuyên suốt quá trình huấn luyện.
    1. Hãy lặp lại ý (b) khi thay bằng các nút ẩn ReLU, chia giỏ mỗi nút thành $30$ khoảng đều nhau từ $0$ đến mức kích hoạt lớn nhất của nút đó trong toàn lượt chạy.
    1. Hãy ghi lại tỷ phần các nút tanh có $|z| > 0.99$ theo thời gian huấn luyện. Đà giảm của ước lượng chia giỏ $I(X;Z)$ ở ý (b) có bám theo tỷ phần bão hòa này không? Những kết luận nào về pha nén còn đứng vững sau khi đổi hàm kích hoạt ở ý (c) :cite:`Saxe.Bansal.Dapello.ea.2018`?
   :exlabel:`ex_mdl-mutual-information-compression-phase`

<!--en:3b56af0e-->
[Thảo luận](https://d2l.discourse.group/t/36866)

<!--en:b7ba163b-->
Ước lượng thông tin tương hỗ từ mẫu dữ liệu<br>**biểu đồ tần suất và hạng · láng giềng gần nhất KSG · mức trần McAllester–Stratos · cận DV và NWJ · InfoNCE**

<!--en:1e4be2f8-->
::: {.slide title="Vì sao InfoNCE chỉ báo cáo tối đa ln N nat"}

<!--en:d7d72c48-->
[Động lực: học tương phản so với đo lường]{.kicker}

<!--en:9b42ab25-->
Trong học tương phản tự giám sát (SimCLR, CLIP, CPC), mạng chấm điểm góc nhìn neo $x$ đối chiếu với bạn cặp dương $y^+$ và $N - 1$ mẫu nhiễu âm bằng mất mát entropy chéo $N$ nhánh $\mathcal{L}_{\textrm{NCE}} \ge 0$:

<!--en:60a85fc3-->
- **Mức trần kích thước batch $\log N$:** Với $N = 128$ ứng viên, $\hat{I}_{\textrm{NCE}}$ không bao giờ vượt quá $\ln 128 = 4.85\text{ nats}$, ngay cả khi hai góc nhìn chia sẻ $50\text{ nats}$ thông tin: việc nhận diện đúng $1$ bạn cặp trong $128$ ứng viên chỉ chứng tỏ tối đa $\ln 128\text{ nats}$.

<!--en:585bff34-->
- **Hai mô thức tách biệt để ước lượng MI từ mẫu:**
  1. **Đếm phi tham số trực tiếp (biểu đồ tần suất và KSG):** Đếm điểm trong các giỏ hoặc hình hộp láng giềng thích nghi; chính xác trong không gian $1\text{--}2$ chiều khi $I$ nhỏ, nhưng sụp đổ ở không gian nhiều chiều.
  2. **Các cận dưới biến phân (Barber–Agakov, DV, NWJ, InfoNCE):** Huấn luyện bộ giải mã phụ trợ hoặc hàm critic $T(x, y)$ để cực đại hóa một cận dưới quần thể được đảm bảo của $I(X; Y)$.

<!--en:978dc099-->
::: {.slide title="Chuẩn đối chiếu: cặp phân phối Gauss và đuôi nặng Exp-PMI"}

<!--en:b5925f69-->
[Giá trị chuẩn xác và tỷ số đuôi nặng]{.kicker}

<!--en:4f724dbc-->
Để kiểm nghiệm các bộ ước lượng đối chiếu với giá trị thực chính xác, ta dùng cặp phân phối Gauss hai biến chuẩn $(X, Y)$ có tương quan $\rho$, với $I(X; Y) = -\tfrac12\log(1 - \rho^2)$ và thông tin tương hỗ điểm có dạng bậc hai:

<!--en:2b0aa803-->
- **Hai đồng nhất thức nền tảng:** Dưới các cặp đồng thời $(x, y) \sim P_{X,Y}$, ta có $\mathbb{E}_{P_{X,Y}}[\textrm{pmi}(x, y)] = I(X; Y)$. Dưới các cặp độc lập $(x, y) \sim P_X \otimes P_Y$ (tạo bằng cách dịch vòng $y$ đi một chỉ số), ta có $\mathbb{E}_{P_X \otimes P_Y}[e^{\textrm{pmi}(x, y)}] = 1$, nhưng phương sai $\textrm{Var}_{P_X \otimes P_Y}(e^{\textrm{pmi}}) = e^{2I} - 1$ bùng nổ theo $I$.

<!--en:47280868-->
::: {.slide title="Biểu đồ tần suất thay thế trực tiếp: hai độ chệch đối nghịch"}

<!--en:0671d19d-->
[Chia giỏ thô so với nhiễu mẫu hữu hạn]{.kicker}

<!--en:437422dc-->
Chia mỗi trục thành $b$ giỏ có bề rộng bằng nhau rồi áp dụng công thức MI rời rạc lên bảng tần suất thực nghiệm $b \times b$ làm phát sinh hai sai số ngược chiều cùng mức trần cứng $\log b$:

<!--en:f5e72409-->
- **Độ chệch xuống do xử lý dữ liệu (giỏ thô):** Theo bất đẳng thức xử lý dữ liệu, $I(X_{\textrm{bin}}; Y_{\textrm{bin}}) \le I(X; Y)$. Khi bề rộng giỏ ($\approx 9/b$) vượt quá độ trải có điều kiện $\sqrt{1 - \rho^2}$ ($0.14$ tại $\rho = 0.99$), phép chia giỏ phá hủy mối phụ thuộc tinh.

<!--en:615253a7-->
- **Độ chệch lên do mẫu hữu hạn (giỏ mịn):** Tần suất thực nghiệm ở các ô dao động ngẫu nhiên quanh trạng thái độc lập, và vì $D_{\textrm{KL}} \ge 0$, nhiễu lấy mẫu luôn đội lốt thông tin tương hỗ dương.

<!--en:5f65dd5e-->
::: {.slide title="Tính nhạy hệ tọa độ và chia giỏ theo hạng"}

<!--en:4c1d16b8-->
[Khắc phục biến dạng lưới trong 1D]{.kicker}

<!--en:7b325718-->
Dù $I(X; Y)$ thực bất biến dưới mọi song ánh $X \mapsto \phi(X)$, phép lập phương $X \mapsto X^3$ kéo dải mẫu ra $\pm 90$ và nhồi $90\%$ số điểm vào 2–3 giỏ đều nhau. Chia giỏ theo **hạng** đã sắp xếp giúp khôi phục tính bất biến chính xác dưới mọi ánh xạ đơn điệu:

<!--en:99514537-->
**Vì sao biểu đồ tần suất dừng lại ở $d = 2$:** Với hai vector $d$ chiều dùng $b = 10$ giỏ mỗi trục, lưới đồng thời có $b^{2d} = 10^{2d}$ ô ($10^{10}$ ô tại $d = 5$), khiến hầu như mọi ô đều trống rỗng.

<!--en:c9b0ec59-->
::: {.slide title="Bộ ước lượng láng giềng gần nhất thích nghi KSG"}

<!--en:aed88951-->
[Hình hộp và dải Chebyshev cục bộ]{.kicker}

<!--en:3bb72e94-->
Bộ ước lượng **Kraskov–Stögbauer–Grassberger (KSG)** thay lưới cố định bằng các hình hộp cục bộ thích nghi theo mật độ mẫu:

<!--en:290afaf8-->
- **Hình hộp Chebyshev ($\ell_\infty$) đồng thời:** Quanh điểm $i$, tìm khoảng cách $r_i$ tới láng giềng gần thứ $m$ dưới chuẩn $\max(\|x - x_i\|_\infty, \|y - y_i\|_\infty)$, bao lấy tỷ phần $\approx m/n$ khối lượng đồng thời.

<!--en:3f2ed7be-->
- **Các dải biên ở đúng cùng bán kính $r_i$:** Đếm số điểm $n_x^{(i)}$ thỏa mãn $\|x_j - x_i\|_\infty < r_i$ và $n_y^{(i)}$ thỏa mãn $\|y_j - y_i\|_\infty < r_i$. Độ dài cạnh $(2r_i)$ tự triệt tiêu trong tỷ số $\frac{m/n}{(n_x/n)(n_y/n)}$.

<!--en:e1539f2e-->
- **Hiệu chỉnh độ chệch bằng hàm digamma ($\psi = \Gamma'/\Gamma$):**
  $$\hat{I}_{\textrm{KSG}} = \psi(m) + \psi(n) - \overline{\psi(n_x + 1) + \psi(n_y + 1)}$$

<!--en:ee13d3f0-->
::: {.slide title="Lập trình KSG và chứng minh mức trần theo cỡ mẫu"}

<!--en:300be232-->
[Cận trên digamma chính xác]{.kicker}

<!--en:55b636e2-->
Vì mọi điểm nằm hẳn bên trong hộp đồng thời $\ell_\infty$ có nửa bề rộng $r_i$ đều thỏa mãn cả $\|x_j - x_i\|_\infty < r_i$ lẫn $\|y_j - y_i\|_\infty < r_i$, cả hai dải biên đều chứa ít nhất $m - 1$ điểm ($n_x^{(i)}, n_y^{(i)} \ge m - 1$). Do $\psi$ là hàm đồng biến:

<!--en:fbdc1711-->
::: {.slide title="Vì sao KSG sụp đổ trong không gian nhiều chiều"}

<!--en:faecdb0d-->
[Lời nguyền số chiều]{.kicker}

<!--en:c118d7e9-->
Trên $d$ bản sao độc lập của cặp Gauss $\rho = 0.9$ (giá trị thực $I = 0.830\,d\text{ nats}$), KSG ($n = 2{,}000, m = 5$) chính xác khi $d \le 2$ nhưng chững lại dưới $3\text{ nats}$ khi $d \ge 8$, thấp hơn rất xa so với trần cỡ mẫu $6.09$ nat:

<!--en:12cab317-->
- **Sự sụp đổ hình học của tính hằng cục bộ:** Để gom được tỷ phần $m/n = 0.0025$ số mẫu trong không gian $2d$ chiều, hình hộp phải trải rộng trên $(m/n)^{1/(2d)}$ độ dài mỗi trục ($5\%$ tại $d = 1$, vọt lên $83\%$ tại $d = 16$), làm nhòe hoàn toàn dải có điều kiện chỉ rộng $7\%$.

<!--en:356ffa82-->
::: {.slide title="Giới hạn phi phân phối McAllester–Stratos"}

<!--en:14a43fd0-->
[Chứng minh va chạm bốn bước]{.kicker}

<!--en:689079ad-->
- **Định lý (McAllester và Stratos, 2020):** Mọi bộ ước lượng phi phân phối $B(S_n)$ thỏa mãn $\Pr(B(S_n) \le I(X; Y)) \ge 0.95$ trên mọi phân phối đều bị chặn ở mức $\mathcal{O}(\log n)$ ($\approx 2\log n$).

<!--en:79f1042f-->
- **Chứng minh qua bài toán va chạm ngày sinh:** Trên $M = n^2$ ký hiệu phân phối đều ($H = 2\log n$), cả $n$ lượt rút đều đôi một phân biệt với xác suất $> 1/2$, buộc mọi cận bất biến nhãn phải xuất giá trị $\le 2\log n$ trên *mọi* mẫu không có va chạm.

<!--en:5d05a658-->
::: {.slide title="Giải quyết cuộc tranh luận về pha nén của mạng học sâu"}

<!--en:020fa673-->
[Các kích hoạt chia giỏ thực sự đo đại lượng gì]{.kicker}

<!--en:937cfdc7-->
Trong một mạng tất định, các kích hoạt đã chia giỏ $Z_{\textrm{bin}} = f_{\textrm{bin}}(X)$ có $H(Z_{\textrm{bin}} \mid X) = 0$, nên:

<!--en:15f5eaac-->
- **Bão hòa so với MI thực:** Khi trọng số lớn dần, $\tanh(z)$ bão hòa gần $\pm 1$, dồn các đầu vào vào hai giỏ ngoài cùng của biểu đồ tần suất và làm giảm $H(Z_{\textrm{bin}})$, trong khi ReLU không bão hòa và giá trị $I(X; Z)$ thực chưa chia giỏ không bao giờ giảm.

<!--en:01a363c9-->
::: {.slide title="Cận dưới biến phân: ước lượng dưới góc nhìn tối ưu hóa"}

<!--en:6c9fd280-->
[Khuôn khổ thống nhất của Poole và cộng sự]{.kicker}

<!--en:71c5bb24-->
- **Barber–Agakov (BA):** Dùng bộ giải mã đã chuẩn hóa $q(x \mid y)$ để chứng nhận $I(X; Y) \ge H(X) + \mathbb{E}[\log q(x \mid y)]$.

<!--en:50c3fec2-->
- **Donsker–Varadhan (DV / MINE) và NWJ:** Dùng hàm critic vô hướng không ràng buộc $T(x, y)$ ($T^* = \textrm{pmi} + c$), nhưng chịu phương sai $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$.

<!--en:954b9516-->
- **InfoNCE (tương phản):** Chuẩn hóa $e^{T(x,y)}$ trên $N$ ứng viên trong batch, đánh đổi mức trần trơn $\log N$ để lấy phương sai thấp.

<!--en:bd6925d3-->
::: {.slide title="Cận bộ giải mã biến phân Barber–Agakov"}

<!--en:b5b5ead6-->
[Khôi phục dữ liệu chứng nhận thông tin]{.kicker}

<!--en:1285afb2-->
Thay phân phối hậu nghiệm thực chưa biết $p(x \mid y)$ trong $I(X; Y) = H(X) - H(X \mid Y) = H(X) + \mathbb{E}[\log p(x \mid y)]$ bằng bất kỳ bộ giải mã khả tính $q(x \mid y)$ nào sẽ cho **cận Barber–Agakov** (2003):

<!--en:87f96f56-->
- **Độ hụt chính xác:** Lấy $I(X; Y)$ trừ đi cận dưới còn lại $\mathbb{E}_{y \sim P_Y}\big[D_{\textrm{KL}}(p(\cdot \mid y) \,\|\, q(\cdot \mid y))\big] \ge 0$, chỉ triệt tiêu khi và chỉ khi $q(x \mid y) = p(x \mid y)$.

<!--en:8f9bf1c3-->
- **Tổn thất của bộ giải mã MSE phương sai cố định:** Trên cặp Gauss có phương sai đơn vị ($h(X) = \tfrac12\log(2\pi e)$), bộ giải mã Gauss phương sai cố định $q(x \mid y) = \mathcal{N}(x; ay, 1)$ chỉ chứng nhận $\tfrac12 - \tfrac12\mathbb{E}[(X - aY)^2] = \rho^2/2$ tại $a^* = \rho$, tức chỉ thu được $0.405$ trên $0.830\text{ nats}$ tại $\rho = 0.9$ và không bao giờ vượt quá $0.5\text{ nats}$ khi $\rho \to 1$.

<!--en:79749cb0-->
::: {.slide title="Cận critic Donsker–Varadhan (DV) và MINE"}

<!--en:d9005362-->
[Làm nghiêng hàm mũ không cần H(X)]{.kicker}

<!--en:081c4f12-->
Với mật độ làm nghiêng $\tilde{q}(x) = q(x)e^{T(x)} / Z$ ($Z = \mathbb{E}_Q[e^T]$), độ hụt DV đúng bằng $D_{\textrm{KL}}(P \| \tilde{Q}) \ge 0$:

<!--en:6d44a99d-->
- **Chuyên biệt hóa cho MINE:** Đặt $P = P_{X,Y}$ và $Q = P_X \otimes P_Y$ sẽ đạt $I(X; Y)$ tại $T^*(x, y) = \textrm{pmi}(x, y) + c$.

<!--en:a920a910-->
- **Tuyến tính hóa NWJ:** Áp dụng $\log Z \le Z/e$ cho $\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$ (không chệch trên minibatch, chặt tại $T^* = 1 + \textrm{pmi}$).

<!--en:8019bfb7-->
::: {.slide title="Cận NWJ: ước lượng không chệch trên batch"}

<!--en:c65e3e4e-->
[Tuyến tính hóa hàm logarit]{.kicker}

<!--en:32e320ee-->
Trong Donsker–Varadhan, hàm logarit bên ngoài của $-\log \mathbb{E}_Q[e^T]$ khiến ước lượng trên minibatch $\overline{T} - \log \overline{e^T}$ bị **chệch lên trên** (theo bất đẳng thức Jensen, $\mathbb{E}[\log \overline{e^T}] < \log \mathbb{E}[e^T]$). Áp dụng bất đẳng thức tiếp tuyến $\log Z \le Z/e$ (chặt tại $Z = e$) sẽ tuyến tính hóa số hạng thứ hai thành **cận NWJ** (Nguyen, Wainwright và Jordan, 2010):

<!--en:6cec4214-->
- **Liên hệ với đối ngẫu $f$-GAN ở §{sec_mdl-divergences-distances}:** Viết $e^{-1}\mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ cho thấy NWJ trùng khít với cận critic Fenchel–Young $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ ứng với $f(u) = u\log u$ ($f^*(t) = e^{t-1}$).

<!--en:94f2410a-->
- **Neo cố định hằng số cộng:** Khác với DV, việc dịch $T$ làm thay đổi $\log Z - Z/e$; NWJ đạt dấu bằng $I(X; Y)$ duy nhất tại $T^*(x, y) = 1 + \textrm{pmi}(x, y)$ (nơi $Z = \mathbb{E}_Q[e^{1+\textrm{pmi}}] = e$).

<!--en:9098c598-->
- **Không chệch nhưng đuôi nặng:** Vì không có hàm $\log$ bao ngoài kỳ vọng, trung bình minibatch của NWJ hoàn toàn không chệch, nhưng lại hứng chịu phương sai bùng nổ $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$.

<!--en:b9391a22-->
::: {.slide title="InfoNCE: truy hồi tương phản như một cận dưới của MI"}

<!--en:1f2858b1-->
[Phân loại softmax ngay trong batch]{.kicker}

<!--en:d678f137-->
Thay vì lấy trung bình hàm mũ chưa chuẩn hóa $e^{T(x, y)}$, **InfoNCE** (van den Oord và cộng sự, 2018) chuẩn hóa $e^{T}$ *ngay bên trong* một túi gồm $N$ ứng viên: một bạn cặp dương $y_1 = y^+$ rút từ $p(y \mid x)$ và $N - 1$ mẫu âm $y_{2:N}$ rút độc lập cùng phân phối từ $P_Y$:

<!--en:1a3b8aba-->
- **Mất mát entropy chéo tương phản:**
  $$\mathcal{L}_{\textrm{NCE}} = -\mathbb{E}\!\left[\log\frac{e^{T(x, y^+)}}{e^{T(x, y^+)} + \sum_{j=2}^N e^{T(x, y_j)}}\right]$$

<!--en:794ad171-->
- **Cận dưới của thông tin tương hỗ:**
  $$\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}} \le I(X; Y)$$

<!--en:af61d567-->
- Hàm softmax tự chuẩn hóa giữ cho mọi số hạng trong batch không vượt quá $\log N$ (tỷ số $\gamma$ luôn nằm trong $(0, N]$).

<!--en:db2612d9-->
::: {.slide title="Chứng minh ba bước cho cận dưới InfoNCE"}

<!--en:a7e0578e-->
[Barber–Agakov trên túi N ứng viên]{.kicker}

<!--en:9fc3e11d-->
Xét túi $V = (Y_1, \ldots, Y_N)$ với $Y_1 = Y^+$ và $Y_{2:N} \sim P_Y^{\otimes(N-1)}$:

<!--en:c209660c-->
- **Vì sao chứng minh hoạt động:** Các mẫu âm độc lập không cộng thêm thông tin tương hỗ ($I(X; V) = I(X; Y_1)$), và nhờ tính đối xứng hoán vị của $p(v) = \prod_j p_Y(y_j)$, mật độ $q(v \mid x) = p(v)\frac{N e^{T(x,y_1)}}{\sum_j e^{T(x,y_j)}}$ có tích phân bằng $1$.

<!--en:f0e73911-->
::: {.slide title="Vì sao InfoNCE uốn cong trơn bên dưới mức trần ln N"}

<!--en:d921038d-->
[Phân tích độ hụt tại critic chính xác]{.kicker}

<!--en:143db7f7-->
InfoNCE đạt cực tiểu tại mọi critic $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$. Thay $T = \textrm{pmi}$ vào $\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}}$ sẽ làm lộ rõ độ hụt quần thể chính xác của nó:

<!--en:2d9cb14c-->
- **Xấp xỉ cực tiểu trơn:** Trong trung bình ở mẫu số, mỗi mẫu trong $N - 1$ mẫu âm độc lập đều có kỳ vọng $\mathbb{E}[e^{\textrm{pmi}(x, y_j)}] = 1$, trong khi một cặp dương điển hình đóng góp $\frac{1}{N}e^{\textrm{pmi}(x, y^+)} \approx \frac{e^I}{N}$:
  $$\hat{I}_{\textrm{NCE}} \approx I - \log\!\left(1 + \frac{e^I}{N}\right) = -\log\!\left(e^{-I} + \frac{1}{N}\right)$$

<!--en:fdc89362-->
- **Vì sao InfoNCE uốn cong sớm:** Ngay tại $I = \log N$ (nơi $e^I/N = 1$), cặp dương và $N-1$ mẫu âm đóng góp ngang nhau vào mẫu số, khiến $\hat{I}_{\textrm{NCE}} \approx \log N - \ln 2$ (thấp hơn mức trần $0.69\text{ nats}$).

<!--en:aa01da40-->
::: {.slide title="Mô phỏng ngưỡng trần trơn của InfoNCE theo N"}

<!--en:4e179240-->
[Kích thước batch N = 16, 128, 1024]{.kicker}

<!--en:e3975872-->
Quét thông tin thực $I(X; Y) \in [0.25, 7]$ với critic chính xác $T^* = \textrm{pmi}$ ứng với $N \in \{16, 128, 1024\}$ xác nhận mọi đường cong đều bám sát hàm cực tiểu trơn $-\log(e^{-I} + 1/N)$ trong phạm vi $0.1\text{ nat}$:

<!--en:a2e2ab40-->
::: {.slide title="Batch đói mẫu so với batch trúng độc đắc ở cận DV và NWJ"}

<!--en:2e4ca39f-->
[Vì sao critic không chuẩn hóa bùng nổ phía trên ln N]{.kicker}

<!--en:183fb29f-->
- **Xổ số cặp hiếm dưới $P_X \otimes P_Y$:** Một cặp ghép ngẫu nhiên trông hợp lý ($\textrm{pmi} \approx I$, trọng số $e^I$) chỉ xuất hiện tình cờ với xác suất $\sim e^{-I}$, nên một batch gồm $N$ mẫu âm trung bình chỉ bắt gặp $N e^{-I}$ lần trúng.

<!--en:44682e3d-->
- **Batch đói mẫu và batch trúng độc đắc ($I > \log N \implies N e^{-I} < 1$):** Phần lớn batch rơi vào cảnh *đói mẫu* ($\overline{e^{\textrm{pmi}}} \ll 1$) khiến DV và NWJ vọt lố mạnh lên trên $I$, trong khi các batch *trúng độc đắc* hiếm hoi lại bùng nổ với độ lệch chuẩn $\sqrt{(e^{2I}-1)/N}$.

<!--en:ac57db4d-->
::: {.slide title="So sánh DV, NWJ và InfoNCE trên critic chính xác"}

<!--en:acdaadf7-->
[Thí nghiệm tứ phân vị trên 200 batch]{.kicker}

<!--en:fb8067ed-->
Đánh giá $200$ batch cỡ $N = 128$ dùng critic chính xác cho thấy DV và NWJ mất ổn định ngay khi $I > 3$, trong khi InfoNCE duy trì khoảng tứ phân vị dưới $0.1\text{ nat}$:

<!--en:eef09ce0-->
::: {.slide title="So sánh DV, NWJ và InfoNCE trên critic chính xác (tiếp)"}

<!--en:acdaadf7-2-->
[Thí nghiệm tứ phân vị trên 200 batch]{.kicker}

<!--en:d4e3693a-->
Bảng trung vị và khoảng tứ phân vị đứng sau đồ thị; hai cột cuối cho biết tỷ phần số batch có các cặp ghép lệch đạt trung bình $e^{\textrm{pmi}} < 0.1$, cùng tỷ phần chứa ít nhất một cặp ghép lệch có $e^{\textrm{pmi}} \ge N$:

<!--en:1b9f5953-->
::: {.slide title="Huấn luyện critic tương phản bộ mã hóa kép"}

<!--en:1fab1f24-->
[Kiến trúc tích vô hướng tách biến]{.kicker}

<!--en:cdae6b2b-->
Trong thực tế $\textrm{pmi}(x, y)$ chưa biết trước. Các hệ thống như SimCLR và CLIP huấn luyện **critic bộ mã hóa kép tách biến** $T(x, y) = g(x)^\top h(y)$ với hai mạng nhúng $g, h : \mathcal{X} \to \mathbb{R}^d$, tính toàn bộ $N \times N$ điểm số nội bộ batch chỉ qua một phép nhân ma trận ($2N$ lượt chạy bộ mã hóa thay vì $N^2$):

<!--en:2dee848c-->
::: {.slide title="Huấn luyện critic tương phản bộ mã hóa kép (tiếp)"}

<!--en:1fab1f24-2-->
[Kiến trúc tích vô hướng tách biến]{.kicker}

<!--en:aa1701de-->
::: {.slide title="Huấn luyện critic bộ mã hóa kép bằng InfoNCE"}

<!--en:1fab1f24-3-->
[Kiến trúc tích vô hướng tách biến]{.kicker}

<!--en:7093700e-->
::: {.slide title="Tách biệt sai số critic khỏi độ hụt của cận"}

<!--en:2fd8f035-->
[Critic học được so với critic chính xác theo cỡ batch]{.kicker}

<!--en:25e9cd56-->
Đánh giá song song critic bộ mã hóa kép đã huấn luyện và critic $\textrm{pmi}$ chính xác trên các batch kiểm định tại $\rho = 0.99$ ($I = 1.96\text{ nats}$) giúp tách bạch sai số xấp xỉ mạng khỏi độ hụt của cận:

<!--en:3be28ea1-->
- **Độ hụt của cận so với trần nhiệt độ:** Critic học được khớp với critic chính xác trong vòng $0.02\text{ nats}$ ở mọi giá trị $N$, chứng tỏ con số đo $\approx 1.4\text{ nat}$ tại $N = 8$ ($\ln 8 = 2.08 > 1.96$) thuần túy là độ hụt cực tiểu trơn. Hơn nữa, với độ tương đồng cosin $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau \in [-1/\tau, 1/\tau]$, khoảng cách điểm số tối đa là $2/\tau$, áp đặt ngưỡng trần thứ hai $\hat{I}_{\textrm{NCE}} < 2/\tau$.

<!--en:70827540-->
::: {.slide title="Hướng dẫn thực hành ước lượng thông tin tương hỗ và học biểu diễn"}

<!--en:d0ed0cf6-->
[Khi nào đếm trực tiếp và khi nào dùng cận]{.kicker}

<!--en:71d4d3a1-->
Trong nghiên cứu và kỹ thuật thực tế, bạn nên lựa chọn và diễn giải bộ ước lượng thông tin tương hỗ như thế nào?

<!--en:f3a9c78a-->
- **Số chiều thấp ($d \le 2$) và phụ thuộc vừa phải ($I \lesssim 4\text{ nats}$):** Dùng **láng giềng gần nhất KSG** (hoặc biểu đồ tần suất hạng trong 1D) để đo phi tham số trực tiếp không cần tinh chỉnh với sai số $\sim 0.1\text{ nat}$.

<!--en:cd60349d-->
- **Biểu diễn nhiều chiều ($d \gg 2$):** Không thể ước lượng trực tiếp do rào cản $\mathcal{O}(\log n)$ của McAllester–Stratos và sự bùng nổ số ô lưới theo hàm mũ. Hãy dùng **InfoNCE** với bể mẫu âm $N$ lớn và diễn giải $\log N - \mathcal{L}_{\textrm{NCE}}$ nghiêm ngặt như một cận dưới có chứng nhận.

<!--en:254624b7-->
- **Tránh các critic hàm mũ không chuẩn hóa (DV / NWJ) khi $I \gtrsim \log N - 2$:** Khả năng bề ngoài in ra giá trị vượt $\log N$ trên minibatch thực chất chỉ là hệ quả giả tạo từ độ chệch dương của batch đói mẫu đi kèm độ lệch chuẩn $\mathcal{O}(e^I/\sqrt{N})$.

<!--en:e33d50bc-->
- **Thông tin tương hỗ cao hơn không phải lúc nào cũng cho biểu diễn tốt hơn (Tschannen và cộng sự, 2020):** Độ chính xác thăm dò tuyến tính ở hạ nguồn phụ thuộc mạnh vào thiên kiến quy nạp của bộ mã hóa và nhiệt độ critic $\tau$, thường đạt đỉnh dưới những cận thông tin lỏng hơn.

<!--en:1b461429-->
::: {.slide title="Kiểm tra khái niệm: KSG, nhiệt độ và độ hụt của cận"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:75b69e39-->
Hãy kiểm tra mức độ nắm vững ước lượng thông tin tương hỗ và các cận tương phản:

<!--en:27ccffbc-->
1. **KSG trên bản sao tất định:** Bạn chạy KSG với $m = 5$ láng giềng trên $n = 2{,}000$ mẫu của cặp biến liên tục thỏa mãn $Y = X \sim \mathcal{N}(0, 1)$ (thông tin thực $I(X; Y) = \infty$). Thuật toán KSG trả về giá trị số bằng bao nhiêu và vì sao?

<!--en:cbcd1e13-->
2. **Ngưỡng trần nhiệt độ cosin:** Trong SimCLR với kích thước batch $N = 256$ và critic cosin $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau$ có $\mathrm{sim} \in [-1, 1]$, giá trị cực đại khả dĩ của $\hat{I}_{\textrm{NCE}}$ với một critic không ràng buộc so với khi đặt nhiệt độ $\tau = 0.5$ là bao nhiêu?

<!--en:929db1fa-->
3. **Chẩn đoán khoảng hụt tương phản:** Trên tập dữ liệu có thông tin thực $I(X; Y) = 1.96\text{ nats}$, mạng critic InfoNCE đã huấn luyện của bạn tại $N = 8$ ($\ln 8 = 2.08\text{ nats}$) báo cáo $\hat{I}_{\textrm{NCE}} = 1.40\text{ nats}$. Vì sao ước lượng bị hụt mất $0.56\text{ nats}$ dù $\ln 8 > 1.96$?

<!--en:bcce5d29-->
::: {.slide title="Kiểm tra khái niệm: KSG, nhiệt độ và độ hụt của cận (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:87a3618e-->
1. **Ngưỡng trần KSG:** Khi $Y = X$, khoảng cách Chebyshev đồng thời trùng với khoảng cách biên, nên mỗi dải biên chỉ chứa đúng $m - 1 = 4$ điểm nằm bên trong hình hộp, trả về $\psi(2000) - \psi(5) = 6.09\text{ nats} \approx \ln(400)$.

<!--en:b6c0abeb-->
2. **Trần nhiệt độ so với trần kích thước batch:** Critic không ràng buộc bị chặn tại $\ln 256 = 5.55\text{ nats}$. Khi $\mathrm{sim} \in [-1, 1]$ và $\tau = 0.5$, các điểm số chênh nhau tối đa $2/\tau = 4$, nên $\mathcal{L}_{\textrm{NCE}} \ge \ln(1 + 255 e^{-4}) = 1.74$ và $\hat{I}_{\textrm{NCE}} \le 5.55 - 1.74 = 3.81 < 2/\tau = 4\text{ nats}$ (nhiệt độ khóa chặt cận trước cả kích thước batch).

<!--en:0c20f6ff-->
3. **Độ hụt cực tiểu trơn:** Ngay cả khi có critic chính xác $T^* = \textrm{pmi}$, mẫu dương vẫn nằm trong mẫu số của chính nó cùng $N-1$ mẫu âm có trung bình bằng $1$, cho giá trị xấp xỉ $-\ln(e^{-1.96} + 1/8) = 1.33\text{ nats}$ – khoảng hụt này là độ hụt nội tại của cận chứ không phải lỗi của mạng critic.

<!--en:a6666aae-->
::: {.slide title="Tóm tắt: các bộ ước lượng và cận thông tin tương hỗ"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:309ab664-->
| Bộ ước lượng / cận | Công thức toán học | Quy luật trần / phương sai | Miền phù hợp và cạm bẫy chính |

<!--en:5b7ce624-->
| **Biểu đồ tần suất / hạng** | $\sum_{i,j} \hat{p}_{ij}\log\frac{\hat{p}_{ij}}{\hat{p}_i\hat{p}_j}$ trên lưới $b \times b$ | $\le \log b$; có $b^{2d}$ ô trong $\mathbb{R}^{2d}$ | Biểu đồ hạng 1D bất biến hệ tọa độ; thất bại khi $d > 2$ |

<!--en:cb0a793c-->
| **Láng giềng KSG** | $\psi(m) + \psi(n) - \overline{\psi(n_x+1) + \psi(n_y+1)}$ | $\le \psi(n) - \psi(m) \approx \log(n/m)$ | Chuẩn vàng cho $d \le 2$; cạnh hộp trải cỡ $(m/n)^{1/(2d)}$ nên hỏng ở chiều $d$ cao |

<!--en:57adffc5-->
| **McAllester–Stratos** | Mọi cận dưới mức tin cậy 95% phi phân phối $B(S_n)$ | $B(S_n) \le \mathcal{O}(\log n)$ ($\approx 2\log n$) | Chứng minh không thể chứng nhận $I$ lớn nếu không đặt giả thiết mô hình |

<!--en:b34f0b35-->
| **Barber–Agakov** | $H(X) + \mathbb{E}_{P_{X,Y}}[\log q(x \mid y)]$ | Độ hụt $\mathbb{E}_y[D_{\textrm{KL}}(p(\cdot\mid y) \| q(\cdot\mid y))]$ | Chứng nhận $I \ge \log k - L$ cho bộ phân loại; đòi hỏi biết trước $H(X)$ |

<!--en:7ca6d38b-->
| **DV (MINE) và NWJ** | $\mathbb{E}_P[T] - \log \mathbb{E}_Q[e^T]$; $\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$ | Không có trần cứng, nhưng $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I}-1$ | Các minibatch đói mẫu vọt lố dữ dội bất cứ khi nào $I \gtrsim \log N$ |

<!--en:13837ea8-->
| **InfoNCE** | $\log N + \mathbb{E}\big[\log\frac{e^{T(x,y^+)}}{\sum_{j=1}^N e^{T(x,y_j)}}\big]$ | $\le \min(\log N, 2/\tau)$; $\approx -\log(e^{-I}+1/N)$ | Công cụ chủ lực phương sai thấp của SimCLR/CLIP; bão hòa trơn về $\log N$ |
