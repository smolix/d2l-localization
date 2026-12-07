<!--en:cf1ba284-->
# Hàm kiểm thử và vận chuyển tối ưu

<!--en:ba6476bb-->
Một mô hình có các mẫu sinh ra trượt khỏi dữ liệu sẽ không học được gì từ phân kỳ f: trên các miền giá rời nhau, mọi thành viên của họ này đều suy biến thành một hằng số (:numref:`sec_mdl-f-divergences`), mà hằng số thì có gradient bằng không. Chẩn đoán đó xuất phát từ một ví dụ cực đoan là hai khối lượng điểm. Các phân phối thực tế thường có độ trải rộng: hai phân phối Gauss chồng lấp ở khắp nơi vì phần đuôi của chúng không bao giờ chạm mức 0. Liệu một chút chồng lấp đó có khôi phục lại gradient không? Các phân kỳ f còn để lại một gánh nặng thực tiễn: vì phụ thuộc vào tỷ số mật độ $p/q$ vốn không có sẵn từ các mẫu thô, ta đã phải huấn luyện riêng một mạng critic chỉ để ước lượng phân kỳ (:numref:`sec_mdl-f-gan-dual`). Liệu ta có thể so sánh hai phân phối chỉ từ các mẫu mà không cần bất kỳ mạng critic nào không?

<!--en:72dc0f38-->
Để trả lời câu hỏi đầu tiên bằng những con số cụ thể, giả sử phân phối dữ liệu là $P = \mathcal{N}(0, 1)$ và mô hình là $Q = \mathcal{N}(d, 1)$, tức cùng một đường cong hình chuông nhưng dịch đi $d$ độ lệch chuẩn, trong đó $d$ là tham số duy nhất của mô hình. Dưới đây, sau khi nhập các thư viện cần thiết, ta tính năm đại lượng so sánh từ :numref:`tab_mdl-point-mass-table` trên cặp phân phối này cùng với độ dốc của chúng theo $d$, chính là các gradient mà mô hình sẽ nhận được trong quá trình huấn luyện. Các công thức dùng trong đoạn mã đã được suy dẫn ở mục trước và sẽ tiếp tục được xây dựng trong mục này; trước mắt, hãy chỉ tập trung vào các con số in ra mà ta sẽ gọi là bảng mở đầu.

<!--en:5c8f20c6-->
Khi hai phân phối Gauss cách nhau nửa độ lệch chuẩn, cả năm độ dốc đều nằm giữa $0.1$ và $1$, nên bất kỳ hàm mục tiêu nào trong số đó cũng huấn luyện được mô hình một cách hiệu quả. Tuy nhiên, đến khi $d = 8$, phân kỳ Jensen–Shannon đã bão hòa ở mức $0.693$ và biến thiên toàn phần ở mức $1.000$ (đúng bằng hai hằng số $\log 2$ và $1$ mà ta từng thấy đối với hai khối lượng điểm rời nhau), đồng thời cả hai độ dốc đều tụt xuống xấp xỉ $10^{-4}$. Phần đuôi chồng lấp không cứu vãn được chúng. Phân kỳ KL vẫn giữ được độ dốc tốt bằng chính $d$, nhưng chỉ vì mô hình Gauss gán mật độ dương cho mọi điểm dữ liệu; một bộ sinh ẩn có các mẫu nằm trên một mặt số chiều thấp sẽ không có mật độ như vậy. Điều đó chỉ còn để lại hai khoảng cách từng giữ được thông tin trên các khối lượng điểm. Đại lượng $\textrm{MMD}^2$ tăng lúc đầu nhưng chững lại khi $d = 8$, đạt $1.155$ với độ dốc dưới $10^{-4}$. Chỉ riêng $W_1$ vẫn tuyến tính, luôn bằng $d$ với độ dốc bằng $1$ ở mọi khoảng cách tách biệt.

<!--en:2ac64249-->
Cả MMD lẫn $W_1$ đều không dựa vào tỷ số mật độ $p/q$. Thay vào đó, MMD so sánh cách hai phân phối $P$ và $Q$ *lấy trung bình* trên một lớp hàm: các giá trị trung bình có thể ước lượng trực tiếp từ mẫu, và việc chọn lớp hàm sẽ quyết định hai phân phối có thể cách nhau bao xa mà vẫn tạo ra tín hiệu hữu ích. Khoảng cách $W_1$ lại xuất phát từ một câu hỏi hình học: khối lượng xác suất phải di chuyển bao xa để biến đổi phân phối này thành phân phối kia? Đáng ngạc nhiên là bài toán đó hóa ra cũng quy về phép so sánh các giá trị trung bình. Hai kết quả định hình nội dung còn lại của mục này. Trên một tập đặc trưng cố định, phép so sánh các giá trị trung bình có dạng đóng mà không cần huấn luyện thêm mạng phụ trợ nào. Trong khi đó, chi phí cực tiểu để dịch chuyển khối lượng lại đúng bằng độ chênh lệch trung bình lớn nhất trên các hàm có độ dốc không quá một, và đây chính là tính đối ngẫu đứng sau mạng Wasserstein GAN (:numref:`sec_gan_objectives`). Xuyên suốt mục này, $P$ ký hiệu dữ liệu còn $Q$ ký hiệu mô hình, và ta sẽ làm việc với các ví dụ cụ thể trên trục số thực.

<!--en:acd77795-->
## Metric xác suất tích phân và MMD

<!--en:c14a36c7-->
### Lớp hàm kiểm thử

<!--en:58935604-->
Biến thiên toàn phần là một metric thực thụ, thế nhưng nó vẫn bị san phẳng trong bảng mở đầu. Dạng biến phân của nó giải thích cả nguyên nhân lẫn cách khắc phục hiện tượng đó: biến thiên toàn phần là mức bất đồng lớn nhất giữa $P$ và $Q$ về xác suất của bất kỳ biến cố $A$ nào (:numref:`sec_mdl-tv-pinsker`), cụ thể là $\textrm{TV}(P, Q) = \sup_A |P(A) - Q(A)|$. Vì xác suất của một biến cố đơn giản là kỳ vọng của hàm chỉ báo tương ứng, biến thiên toàn phần là cận trên đúng, lấy trên một lớp hàm, của hiệu giữa hai trung bình. Không có gì bắt buộc ta phải tự giới hạn ở các hàm chỉ báo. Cho trước một lớp $\mathcal{G}$ bất kỳ gồm các *hàm kiểm thử* $g$, **metric xác suất tích phân** (IPM) :cite:`Muller.1997` được định nghĩa là

<!--en:9e6ee49b-->
Hãy hình dung $\mathcal{G}$ như một hội đồng kiểm toán viên, mỗi người chấm điểm cho các điểm trong không gian; IPM báo cáo độ chênh lệch điểm trung bình lớn nhất mà bất kỳ kiểm toán viên nào trong hội đồng có thể phát hiện. Mọi lớp hàm ta xét đều đối xứng, nghĩa là $-g$ thuộc $\mathcal{G}$ mỗi khi $g$ thuộc lớp đó, nên độ chênh lệch luôn không âm và đối xứng theo $P$ và $Q$. Tính chất IPM chỉ triệt tiêu khi và chỉ khi $P = Q$ như tên gọi “metric” hứa hẹn có đúng hay không phụ thuộc vào việc $\mathcal{G}$ có đủ phong phú để phân biệt mọi cặp phân phối khác nhau hay không. Mạng critic ở :numref:`sec_mdl-f-gan-dual` cũng đóng vai trò kiểm toán tương tự, nhưng có một khác biệt then chốt: trong cận biến phân $D_f(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$, liên hợp lồi $f^*$ tự động kiềm chế một mạng critic không ràng buộc $T$. Trong IPM, hàm $g$ được lấy trung bình trực tiếp dưới cả $P$ lẫn $Q$, nên không có gì ràng buộc $g$ ngoài điều kiện thuộc lớp $\mathcal{G}$. Do đó, mọi thứ đều xoay quanh việc chọn đúng lớp hàm.

<!--en:7f5ae241-->
Ba lớp hàm giữ vai trò trung tâm ở đây:

<!--en:71e2bcd7-->
- Các hàm bị chặn với $|g| \leq \tfrac{1}{2}$ khôi phục lại biến thiên toàn phần. Một hàm chỉ báo trừ đi $\tfrac{1}{2}$ thỏa mãn cận này, hằng số tự triệt tiêu khi lấy hiệu hai trung bình và hàm $g = \tfrac{1}{2}\,\textrm{sign}(p - q)$ đạt cận trên đúng.

<!--en:47ad212c-->
- Các hàm tuyến tính theo một tập đặc trưng cố định dẫn đến **độ lệch trung bình cực đại** (MMD) :cite:`Gretton.Borgwardt.Rasch.ea.2012`, đại lượng mà ta sẽ xây dựng ngay tiếp theo.

<!--en:7458ca3c-->
- Các hàm có độ dốc không quá một dẫn đến khoảng cách Wasserstein, được trình bày chi tiết ở :numref:`sec_mdl-optimal-transport`.

<!--en:0a9528e8-->
Tại sao không đơn giản chọn lớp $\mathcal{G}$ lớn nhất có thể trong mọi trường hợp? Một lớp hàm hữu ích phải thỏa mãn hai yêu cầu trái ngược nhau, và việc làm cho $\mathcal{G}$ quá lớn sẽ phá vỡ yêu cầu thứ nhất. Thứ nhất, trung bình mẫu phải bám sát kỳ vọng thực. Tuy các mẫu cho phép ước lượng trực tiếp kỳ vọng mà không cần tỷ số mật độ, một hội đồng kiểm toán viên quá phong phú sẽ luôn tìm ra những độ chênh lệch giả tạo giữa các mẫu hữu hạn. Chẳng hạn, hai mẫu độc lập gồm $1{,}000$ điểm rút từ *cùng một* phân phối liên tục sẽ không có chung điểm nào. Hàm chỉ báo của mẫu thứ nhất có trung bình bằng $1$ trên mẫu thứ nhất và bằng $0$ trên mẫu thứ hai, nên biến thiên toàn phần thực nghiệm luôn bằng $1$ bất kể $P$ và $Q$ có trùng nhau hay không. Để tránh hiện tượng này, lớp $\mathcal{G}$ phải đủ nhỏ hoặc đủ trơn nhằm loại bỏ các hàm nhọn đột ngột như vậy.

<!--en:3042f47c-->
Thứ hai, độ chênh lệch cần tiếp tục tăng khi $P$ và $Q$ rời xa nhau hơn, điều đòi hỏi $\mathcal{G}$ phải chứa các hàm tăng theo khoảng cách. Biến thiên toàn phần không có hàm nào như vậy: vì các hàm kiểm thử của nó có giá trị tuyệt đối không quá $\tfrac{1}{2}$, độ chênh lệch không bao giờ vượt quá $1$. Mức bất đồng lớn nhất xảy ra trên biến cố $\{p > q\}$; với hai phân phối Gauss trong bảng mở đầu, biến cố này là nửa trục $x < d/2$. Tính xác suất của nửa trục đó dưới cả hai phân phối Gauss cho ta $\textrm{TV} = \Phi(d/2) - \Phi(-d/2) = 2\Phi(d/2) - 1$, trong đó $\Phi$ là hàm phân phối tích lũy (CDF) chuẩn tắc. Giá trị đó đạt $0.954$ tại $d = 4$ và nằm cách $1$ chưa đến $10^{-4}$ tại $d = 8$. Một khi hàm bậc thang đã tách hai đường cong hình chuông gần như hoàn toàn, việc đẩy chúng ra xa hơn nữa hầu như không làm điểm số thay đổi. Biến thiên toàn phần thất bại ở cả hai yêu cầu, và ta sẽ đánh giá hai lớp hàm tiếp theo dựa trên cả hai tiêu chí này.

<!--en:ea07253b-->
### Đặc trưng trung bình và hàm hạt nhân

<!--en:de983e31-->
Hãy xây dựng một lớp hàm tốt hơn từ đầu, xuất phát từ hội đồng kiểm toán viên nhỏ nhất có thể và thử nghiệm từng bước trên một cặp duy nhất: $P = \mathcal{N}(0, 1)$ so với $Q = \mathcal{N}(0, 4)$, hai phân phối có cùng kỳ vọng nhưng khác phương sai.

<!--en:a723c7ac-->
Bắt đầu với lựa chọn đơn giản nhất là các hàm kiểm thử tuyến tính $g(x) = w\, x$ với $|w| \leq 1$. Khi đó $\mathbb{E}_P g - \mathbb{E}_Q g = w\,(\mathbb{E}_P X - \mathbb{E}_Q X)$, nên lấy cận trên đúng theo $|w| \leq 1$ cho ta $|\mathbb{E}_P X - \mathbb{E}_Q X|$, tức khoảng cách giữa hai kỳ vọng. Hội đồng này không nhìn thấy phương sai, và trên cặp kiểm thử của ta nó trả về $0$.

<!--en:611c687f-->
Để nhận biết cả độ trải rộng lẫn vị trí, hãy thêm một đặc trưng thứ hai. Định nghĩa ánh xạ đặc trưng $\boldsymbol{\varphi}(x) = (x, x^2)$ và xét các tổ hợp tuyến tính $g(x) = \mathbf{w}^\top \boldsymbol{\varphi}(x)$ với $\|\mathbf{w}\| \leq 1$. Viết $\mathbf{m}_P = \mathbb{E}_P[\boldsymbol{\varphi}(x)]$ cho *đặc trưng trung bình* của $P$ (và tương tự $\mathbf{m}_Q$ cho $Q$), độ chênh lệch giữa hai trung bình là $\mathbb{E}_P g - \mathbb{E}_Q g = \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q)$. Theo bất đẳng thức Cauchy–Schwarz, giá trị cực đại của một hàm tuyến tính trên hình cầu đơn vị đơn giản là chuẩn Euclid của vector hệ số tương ứng:

<!--en:d370aecb-->
Như vậy, MMD chính là khoảng cách giữa hai vector đặc trưng trung bình của $P$ và $Q$, và phép lấy cận trên đúng đã biến mất hoàn toàn. Trên cặp kiểm thử của ta, hai đặc trưng trung bình là $\mathbf{m}_P = (0, 1)$ và $\mathbf{m}_Q = (0, 4)$, cho $\textrm{MMD}^2 = 0^2 + 3^2 = 9$: phép so sánh giờ đã phát hiện được sự khác biệt ở cả kỳ vọng lẫn mômen bậc hai.

<!--en:f7bcd665-->
Tiếp theo, khai triển bình phương chuẩn. Vì tích của hai kỳ vọng bằng kỳ vọng của tích trên các lần lấy mẫu độc lập, ta có thể viết $\|\mathbf{m}_P\|^2 = \mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$ với các biến độc lập $x, x' \sim P$. Làm tương tự cho các biến độc lập $y, y' \sim Q$ cùng số hạng chéo cho ta $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 =
\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle +
\mathbb{E}\langle\boldsymbol{\varphi}(y), \boldsymbol{\varphi}(y')\rangle -
2\,\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(y)\rangle$. Hãy lưu ý rằng các đặc trưng $\boldsymbol{\varphi}(x)$ không bao giờ xuất hiện riêng lẻ; chỉ tích vô hướng giữa chúng mới xuất hiện. Định nghĩa **hàm hạt nhân** $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$, ta thu được

<!--en:e9f8e003-->
Biểu thức này có cách diễn giải hình học trực tiếp: hai số hạng đầu đo độ tương đồng trung bình *nội trong* $P$ và *nội trong* $Q$, còn số hạng thứ ba đo độ tương đồng *chéo giữa* hai phân phối. Khi các mẫu rút từ $P$ và $Q$ đan xen vào nhau, độ tương đồng nội nhóm và chéo nhóm khớp nhau nên ba số hạng tự triệt tiêu; khi chúng tách thành các cụm riêng biệt, các số hạng nội nhóm sẽ chiếm ưu thế. Bước đầu tiên của ta tương ứng với *hàm hạt nhân tuyến tính* $k(x, x') = x x'$, còn bước thứ hai tương ứng với *hàm hạt nhân bậc hai* $k(x, x') = x x' + x^2 x'^2$.

<!--en:abaae335-->
Ngay cả hàm hạt nhân bậc hai vẫn còn điểm mù: hai phân phối bất kỳ có cùng kỳ vọng và phương sai đều cho khoảng cách bằng không. Lần lượt thêm $x^3$, rồi $x^4$, vân vân sẽ không bao giờ kết thúc. Vì vậy, bước ngoặt quyết định là chọn trực tiếp hàm hạt nhân như một thước đo độ tương đồng mà không cần viết ra một danh sách hữu hạn các đặc trưng. *Hàm hạt nhân RBF* $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ xem hai điểm là tương đồng khi chúng nằm cách nhau xấp xỉ trong phạm vi một *độ dài thang đo* $\ell$. Dù được chọn trực tiếp, nó vẫn là tích vô hướng của các đặc trưng: phân tích nhân tử dưới dạng $e^{-x^2/(2\ell^2)}\, e^{-x'^2/(2\ell^2)}\, e^{x x'/\ell^2}$ rồi khai triển thừa số cuối thành chuỗi lũy thừa sẽ cho thấy đây là tích vô hướng trên vô số đặc trưng $\varphi_j(x) = x^j e^{-x^2/(2\ell^2)} / (\ell^j \sqrt{j!})$ với $j = 0, 1, 2, \ldots$, tức các đơn thức tắt dần ở mọi bậc với trọng số suy giảm nhanh. Hội đồng của ta giờ chứa vô số kiểm toán viên, thế nhưng việc tính phán quyết của nó vẫn chỉ cần ba giá trị trung bình trong :eqref:`eq_mdl-mmd2`. Trong không gian $\mathbb{R}^n$, ta chỉ cần thay $(x - x')^2$ bằng $\|x - x'\|^2$ và mọi thứ khác giữ nguyên.

<!--en:fdf78b6e-->
Với hàm hạt nhân này, không còn điểm mù nào tồn tại: $\textrm{MMD}(P, Q) = 0$ khi và chỉ khi $P = Q$ :cite:`Gretton.Borgwardt.Rasch.ea.2012`, biến RBF-MMD thành một metric thực thụ. Các hàm hạt nhân có tính chất này được gọi là *đặc trưng* (characteristic); hàm hạt nhân tuyến tính và bậc hai không có tính chất đó.

<!--en:97a5dc91-->
Đối với các phân phối Gauss, ta có thể tính các kỳ vọng RBF ở dạng đóng. Nếu $Z \sim \mathcal{N}(\mu, s^2)$, một tích phân Gauss tiêu chuẩn cho ta

<!--en:c42c8d9d-->
Vì hiệu của hai biến ngẫu nhiên Gauss độc lập lại là một biến Gauss với phương sai bằng tổng hai phương sai, ta có thể đọc ngay cả ba số hạng của :eqref:`eq_mdl-mmd2`. Trên cặp kiểm thử $\mathcal{N}(0, 1)$ so với $\mathcal{N}(0, 4)$ tại $\ell = 1$, các hiệu $x - x'$, $y - y'$ và $x - y$ đều có kỳ vọng bằng không cùng phương sai lần lượt là $2$, $8$ và $5$, dẫn đến $\textrm{MMD}^2 = 3^{-1/2} + 9^{-1/2} - 2 \cdot 6^{-1/2} \approx 0.094$. Đối với hai phân phối Gauss tịnh tiến trong bảng mở đầu, cùng tích phân đó cho kết quả $\tfrac{2}{\sqrt{3}}\big(1 - e^{-d^2/6}\big)$ (Bài tập :exref:`ex_mdl-divergences-distances-q-mathcaln-delta`a). Đối với hai khối lượng điểm trong :numref:`tab_mdl-point-mass-table`, không cần lấy trung bình gì cả và :eqref:`eq_mdl-mmd2` lập tức cho $1 + 1 - 2k(0, d) = 2 - 2e^{-d^2/2}$, khớp với hàng thứ tư của bảng đó. Trong cả hai trường hợp, chỉ riêng số hạng chéo phụ thuộc vào $d$, và nó suy giảm nhanh ngay khi $d$ vượt quá vài độ dài thang đo. Độ chênh lệch do đó bị san phẳng, không đạt yêu cầu thứ hai của ta: kiểm toán viên RBF tuy trơn nhưng lại cận thị.

<!--en:0ee0f0d4-->
### Ước lượng từ mẫu

<!--en:4a747d74-->
Điểm tỏa sáng của hàm hạt nhân nằm ở yêu cầu thứ nhất: ước lượng đáng tin cậy từ mẫu. Cho trước các mẫu hữu hạn từ $P$ và $Q$, mỗi kỳ vọng trong :eqref:`eq_mdl-mmd2` trở thành trung bình trên các cặp điểm. Để thu được một ước lượng không chệch :cite:`Gretton.Borgwardt.Rasch.ea.2012`, ta bỏ đi các số hạng đường chéo ghép một điểm với chính nó, vì chúng sẽ làm các trung bình nội mẫu bị chệch lên trên. Dưới đây, ta tính ước lượng này trên $N = 1{,}000$ mẫu rút từ $\mathcal{N}(0, 1)$ và $1{,}000$ mẫu rút từ $\mathcal{N}(0, 4)$ dưới các hàm hạt nhân tuyến tính, bậc hai và RBF mà giá trị quần thể vừa được tính lần lượt là $0$, $9$ và $0.094$. Với hàm hạt nhân RBF, ta còn kiểm tra thêm hai cặp nữa: một mẫu độc lập thứ hai từ $\mathcal{N}(0, 1)$ (giá trị quần thể bằng $0$) và một mẫu dịch tâm từ $\mathcal{N}(0.5, 1)$ (giá trị quần thể bằng $0.047$ trong bảng mở đầu). Mục tiêu là quan sát xem các ước lượng mẫu bám sát những giá trị quần thể này chặt đến mức nào.

<!--en:bcfb3752-->
Hàm hạt nhân tuyến tính trả về một số gần bằng không vì hai kỳ vọng trùng nhau. Cụ thể, ước lượng không chệch của nó bằng bình phương hiệu hai trung bình mẫu trừ đi một ước lượng phương sai của hiệu đó, xấp xỉ $(1 + 4)/1{,}000 = 0.005$; hệ quả là giá trị này hiếm khi tụt xuống thấp hơn nhiều so với $-0.005$, trong khi cứ khoảng hai mươi lần chạy thì có một lần vượt quá $+0.015$. Hàm hạt nhân bậc hai rơi vào khoảng gần $9$, dao động cộng trừ cỡ $3$, vì lũy thừa bậc bốn khuếch đại nhiễu lấy mẫu. Dưới hàm hạt nhân RBF, giá trị ước lượng xấp xỉ $0.094 \pm 0.03$ cho cặp lệch phương sai và $0.047 \pm 0.02$ cho cặp lệch kỳ vọng, nên sai số lấy mẫu có thể chiếm một tỷ phần đáng kể so với tín hiệu. Tuy nhiên, giữa hai mẫu độc lập từ *cùng* phân phối $\mathcal{N}(0, 1)$, ước lượng RBF lại chặt một cách đáng kinh ngạc, chỉ dao động trong phạm vi vài phần nghìn quanh số không (và đôi khi hơi âm nhẹ) vì các sai số lấy mẫu bậc nhất trong ba trung bình tự triệt tiêu lẫn nhau. Ở nơi mà biến thiên toàn phần báo cáo độ chênh lệch giả tạo bằng $1$ giữa hai mẫu từ cùng một phân phối, hàm hạt nhân RBF không thấy bất kỳ độ chênh lệch nào.

<!--en:ba61cbad-->
Tóm lại, ước lượng RBF có sai số tương đối lớn khi đo một độ chênh lệch khác không, nhưng lại đạt độ chính xác vượt trội khi $P = Q$. Điều đó biến nó thành một *kiểm định hai mẫu* mạnh mẽ: với $1{,}000$ điểm mỗi mẫu, giá trị $\textrm{MMD}^2$ dùng RBF chỉ cỡ vài phần trăm đã là bằng chứng thuyết phục rằng hai phân phối khác nhau, thu được mà không cần huấn luyện mạng critic hay tính bất kỳ mật độ nào.

<!--en:f9a67e01-->
### Hàm nhân chứng

<!--en:df6f7e84-->
Vì IPM được định nghĩa dưới dạng cận trên đúng, một câu hỏi tự nhiên là hàm kiểm thử nào thực sự đạt được độ chênh lệch cực đại đó. Đối với MMD, cận trên đúng trong :eqref:`eq_mdl-mmd-features` đạt được tại $\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$. Hàm kiểm thử thu được, gọi là **hàm nhân chứng**, có dạng $g^\star(x) \propto \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}(x)\rangle = \mathbb{E}_P[k(x, X)] - \mathbb{E}_Q[k(x, Y)]$, một lần nữa chỉ cần tính giá trị hàm hạt nhân. Đối với hai phân phối Gauss dịch tâm $\mathcal{N}(0, 1)$ và $\mathcal{N}(0.5, 1)$, hai hàm mật độ đối xứng gương qua $x = 0.25$, nên hàm nhân chứng quần thể đổi dấu ngay tại $0.25$. Dưới đây, ta ước lượng hàm nhân chứng từ các mẫu trên một lưới điểm rồi vẽ cùng hai hàm mật độ. Ta cũng in ra $\mathbb{E}_P g - \mathbb{E}_Q g$ cho hàm nhân chứng chưa chuẩn hóa tỷ lệ $g = \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}\rangle$, vốn bằng $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 = \textrm{MMD}^2$, ở đây được ước lượng có tính cả các cặp tự ghép.

<!--en:fe350ea2-->
Đúng như dự đoán, hàm nhân chứng mang dấu dương ở vùng $P$ có mật độ cao hơn và mang dấu âm ở vùng $Q$ có mật độ cao hơn, cắt mức 0 gần $x = 0.25$ (với $1{,}000$ điểm mỗi mẫu, giao điểm dao động khoảng một đến hai phần mười giữa các lần chạy). Độ chênh lệch in ra khớp với ước lượng không chệch ở ô mã trước trong phạm vi khoảng $0.001$, với phần sai khác nhỏ đến từ các cặp tự ghép.

<!--en:02706763-->
Phần đuôi của đồ thị hàm nhân chứng còn hé lộ một điều quan trọng hơn cả giao điểm đổi dấu. Để thu hẹp độ chênh lệch $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$, một mô hình sinh phải đẩy từng mẫu của nó đi lên dốc theo hàm $g$, nên độ dốc của hàm nhân chứng tại một mẫu mô hình chính là tín hiệu gradient mà mẫu đó nhận được. Ở khoảng giữa hai đường cong hình chuông, hàm nhân chứng có độ dốc lớn và tạo lực kéo mạnh về phía dữ liệu. Thế nhưng khi ra xa vài độ dài thang đo ở phần đuôi, hàm nhân chứng lại san phẳng về không, khiến mọi mẫu mô hình nằm ở xa hầu như không còn nhận được gradient nào. Ta đang nhìn thấy cột $\textrm{MMD}^2$ của bảng mở đầu từ góc nhìn của một mẫu đơn lẻ.

<!--en:62baba5f-->
Do đó, MMD với hàm hạt nhân cố định đóng hai vai trò riêng biệt trong thực tế: làm kiểm định hai mẫu phi tham số, và làm hàm mục tiêu huấn luyện cho các mô hình sinh giúp tránh tối ưu hóa đối kháng :cite:`Li.Swersky.Zemel.2015`. Chẳng hạn, khoảng cách inception hạt nhân (kernel inception distance) dùng để đánh giá các bộ sinh ảnh (:numref:`sec_dcgan`) đơn giản là ước lượng MMD không chệch áp dụng trên các đặc trưng ảnh sâu với hàm hạt nhân bậc ba. Chọn cẩn thận độ dài thang đo $\ell$ là hết sức thiết yếu: tại $\ell = 1$, độ dốc ở $d = 8$ đã sụp xuống còn $7 \times 10^{-5}$ (Bài tập :exref:`ex_mdl-divergences-distances-q-mathcaln-delta`b khảo sát các thang đo lớn hơn). Trong thực hành, người ta thường đặt $\ell$ bằng trung vị khoảng cách từng đôi giữa các mẫu hoặc lấy tổng các hàm hạt nhân RBF trên nhiều độ dài thang đo, chiến lược được dùng khi huấn luyện *bộ sinh* GAN bằng MMD ở :numref:`sec_gan_objectives`.

<!--en:6da0e5db-->
## Vận chuyển tối ưu và khoảng cách Wasserstein

<!--en:df8d0bff-->
Có một cột trong bảng mở đầu không bao giờ bị san phẳng. Đại lượng $W_1$ giữ nguyên độ dốc hằng số bằng $1$ vì nó đưa hình học của không gian nền vào phép đo, điều mà các phân kỳ f bỏ qua còn hàm hạt nhân cố định chỉ nhìn thấy ở phạm vi cục bộ. Dưới $W_1$, khối lượng điểm $\delta_{0.01}$ nằm gần $\delta_0$ đơn giản vì khối lượng của nó chỉ cần di chuyển một quãng đường bằng $0.01$. Ý tưởng này bắt nguồn từ năm 1781, khi Gaspard Monge đặt câu hỏi làm thế nào để chuyển một đống đất vào một cái hố có cùng thể tích sao cho tổng công thực hiện là nhỏ nhất. Lượng công cực tiểu đó là thước đo tự nhiên cho mức độ cách biệt giữa hai phân phối.

<!--en:62e979c0-->
### Kế hoạch vận chuyển

<!--en:e63a891a-->
Xét hai phân phối rời rạc có miền giá trên sáu điểm $0, 1, \ldots, 5$ của trục số thực, với $P$ tập trung ở bên trái và $Q$ tập trung ở bên phải, như minh họa ở khung trên bên trái của :numref:`fig_mdl-ot-transport-plan`. Để biến đổi $P$ thành $Q$, ta phải chỉ rõ bao nhiêu khối lượng di chuyển từ mỗi điểm nguồn $x$ đến mỗi điểm đích $y$. Một *kế hoạch vận chuyển* như vậy là một phân phối đồng thời $\gamma$ trên các cặp $(x, y)$ có các phân phối biên là $P$ và $Q$: tổng khối lượng rời khỏi mỗi $x$ bằng $P(x)$ và tổng khối lượng đi tới mỗi $y$ bằng $Q(y)$. Trong lý thuyết xác suất, kế hoạch vận chuyển còn được gọi là một *phép ghép cặp* của $P$ và $Q$. **Khoảng cách Wasserstein-1** (còn gọi là khoảng cách người đào đất) là quãng đường di chuyển kỳ vọng nhỏ nhất tính trên mọi kế hoạch hợp lệ. Ký hiệu $\Pi(P, Q)$ là tập hợp tất cả các phép ghép cặp của $P$ và $Q$ trên $\mathbb{R}^n$ có mômen bậc nhất hữu hạn, ta có

<!--en:7ac359f7-->
Chỉ số dưới $1$ chỉ lũy thừa bậc nhất của khoảng cách; ta sẽ sớm gặp phiên bản bình phương khoảng cách $W_2$ ngay sau đây. Giữa hai khối lượng điểm $\delta_0$ và $\delta_d$, chỉ có duy nhất một kế hoạch khả dĩ là chuyển toàn bộ khối lượng từ $0$ đến $d$, nên $W_1(\delta_0, \delta_d) = |d|$, với gradient bằng $\pm 1$ khi $d \neq 0$. Đối với hai phân phối Gauss dịch tâm trong bảng mở đầu, việc tịnh tiến mọi điểm thêm một đoạn $d$ là một kế hoạch hợp lệ có chi phí $d$, và không kế hoạch nào có thể làm tốt hơn vì $\mathbb{E}_\gamma|x - y| \geq |\mathbb{E}_\gamma[x - y]| = d$ với mọi phép ghép cặp $\gamma$. Trong cả hai trường hợp, $W_1$ đều khôi phục lại chính độ tách biệt $d$, mang lại tín hiệu gradient rõ ràng mà các phân kỳ f còn thiếu.

<!--en:ea3eaca1-->
![Vận chuyển trên trục số thực. Trên bên trái: kế hoạch vận chuyển giữa hai phân phối trên sáu điểm; mỗi dải băng chuyển khối lượng từ một điểm của $P$ (trên) tới một điểm của $Q$ (dưới), với bề rộng tỷ lệ với khối lượng được dịch chuyển. Dưới bên trái: các hàm CDF của $P$ và $Q$; diện tích tô đậm giữa chúng bằng $1.7$. Bên phải: đối với hai khối lượng điểm cách nhau một đoạn $d$, phân kỳ Jensen–Shannon (tính bằng nat) nằm ngang ở mức $\log 2$, trong khi $W_1$ (tính theo đơn vị của $x$) tăng tuyến tính theo $d$.](../img/mdl-it-ot-transport-plan.svg)

<!--en:56cebc27-->
### Đối ngẫu Kantorovich–Rubinstein

<!--en:b28f6b41-->
Xét như một công thức tính toán, :eqref:`eq_mdl-w1-primal` trông khá đáng ngại: nó cực tiểu hóa trên các phân phối đồng thời $\gamma$, vốn rất cồng kềnh ngay cả để tham số hóa từ các mẫu. Tuy nhiên, trên các tập điểm hữu hạn, đây lại là một bài toán tối ưu hóa quen thuộc: quy hoạch tuyến tính. Các ẩn số là các phần tử của kế hoạch, và cả chi phí vận chuyển lẫn các ràng buộc phân phối biên đều tuyến tính theo những phần tử đó. Mọi bài toán quy hoạch tuyến tính đều có một bài toán *đối ngẫu* cực đại hóa trên các nhân tử cho các ràng buộc của nó (:numref:`subsec_mdl-dual-problem`). Đối với vận chuyển tối ưu, bài toán đối ngẫu thay thế việc tìm kiếm trên các phân phối đồng thời bằng phép cực đại hóa trên một hàm đơn lẻ, và chính cách phát biểu lại này giúp $W_1$ trở nên khả thi trong học sâu.

<!--en:48bd65fc-->
**Mệnh đề (đối ngẫu Kantorovich–Rubinstein).** *Đối với hai phân phối $P$ và $Q$ trên $\mathbb{R}^n$ có mômen bậc nhất hữu hạn,*

<!--en:fdaf3b32-->
*trong đó cận trên đúng lấy trên mọi hàm 1-Lipschitz $g$, nghĩa là $|g(x) - g(y)| \leq \|x - y\|$ với mọi $x, y$.*

<!--en:55b965d2-->
Phép lấy cận dưới đúng trên các phép ghép cặp đã chuyển thành phép lấy cận trên đúng trên một hàm kiểm thử duy nhất: $W_1$ chính xác là IPM :eqref:`eq_mdl-ipm-def` trên các hàm có độ dốc không quá $1$, tức lớp hàm thứ ba mà ta đã hứa ở phần trước. Một kiểm toán viên 1-Lipschitz không thể tạo ra các bước nhảy đột ngột, nên không thể ghi nhớ từng điểm mẫu riêng lẻ như hàm chỉ báo. Thế nhưng khác với các hàm bị chặn hay hàm hạt nhân RBF, nó có thể tăng không giới hạn, thỏa mãn yêu cầu thứ hai của ta. Chẳng hạn, trên hai phân phối Gauss dịch tâm trong bảng mở đầu, hàm $g(x) = -x$ là hàm 1-Lipschitz và có kỳ vọng bằng $0$ dưới $P$ và bằng $-d$ dưới $Q$, đạt độ chênh lệch bằng $d = W_1(P, Q)$. Hơn thế nữa, gradient của nó luôn hướng về phía dữ liệu với độ lớn bằng $1$ ở khắp mọi nơi, bất kể mẫu mô hình nằm cách dữ liệu bao xa.

<!--en:b4d4c1bf-->
Vì mạng nơ-ron có thể xấp xỉ một hàm kiểm thử như vậy, **WGAN** :cite:`Arjovsky.Chintala.Bottou.2017` huấn luyện trực tiếp mục tiêu đối ngẫu :eqref:`eq_mdl-kr-dual`, sử dụng một mạng critic nơ-ron được ràng buộc xấp xỉ 1-Lipschitz trong vai trò của hàm $g$. :numref:`sec_gan_objectives` so sánh mục tiêu này với các hàm mất mát đối kháng khác và huấn luyện một mạng critic như thế, với độ dốc được một số hạng phạt gradient kéo về một. :numref:`sec_gan_convergence` giải thích lý do các phương pháp về sau lại đặt tâm của số hạng phạt tại không: một số hạng phạt ưu tiên độ dốc đơn vị sẽ tiếp tục đẩy bộ sinh ngay cả khi nó đã khớp với dữ liệu, trong khi số hạng phạt đặt tâm tại không chỉ giữ cho gradient của critic nhỏ tại các mẫu mà không áp đặt ràng buộc Lipschitz nào. Hãy ghi nhớ rằng khi mạng critic chỉ xấp xỉ Lipschitz và bị giới hạn trong một kiến trúc mạng nơ-ron, điểm số mà nó báo cáo không còn là giá trị $W_1$ chính xác nữa.

<!--en:676af8d2-->
### Vận chuyển trên trục số thực

<!--en:8e8faf6f-->
Ta chứng minh đối ngẫu Kantorovich–Rubinstein trong không gian một chiều, nơi lập luận đồng thời mang lại một công thức dạng đóng không cần bất kỳ bước tối ưu hóa nào; :citet:`Peyre.Cuturi.2019` trình bày phép chứng minh cho số chiều cao hơn. Trực giác đơn giản là đếm xem có bao nhiêu khối lượng đi ngang qua mỗi điểm $t \in \mathbb{R}$. Ở phía bên trái điểm $t$ (kể cả $t$), phân phối $P$ chứa khối lượng $F_P(t)$ còn $Q$ chứa khối lượng $F_Q(t)$, nên bất kỳ kế hoạch vận chuyển hợp lệ nào cũng phải dịch chuyển ít nhất một lượng $|F_P(t) - F_Q(t)|$ đi qua $t$. Hơn nữa, một phần khối lượng dịch chuyển từ $x$ sang $y$ sẽ đi qua mọi điểm $t$ nằm giữa $x$ và $y$, nên quãng đường $|x - y|$ của nó đúng bằng độ dài khoảng các điểm mà nó đi qua. Lấy tổng trên toàn bộ các phần khối lượng, tổng chi phí vận chuyển chính là tích phân theo $t$ của tổng khối lượng đi qua $t$.

<!--en:02e24dd9-->
**Mệnh đề ($W_1$ trên trục số thực).** *Đối với hai phân phối $P$ và $Q$ trên $\mathbb{R}$ có các hàm phân phối tích lũy $F_P$, $F_Q$ và mômen bậc nhất hữu hạn,*

<!--en:fbeadf87-->
*do đó đối ngẫu Kantorovich–Rubinstein đúng trên trục số thực.*

<!--en:e6036242-->
**Chứng minh.** *Bước 1: Mọi kế hoạch đều có chi phí ít nhất bằng diện tích giữa hai hàm CDF.* Với $(X, Y) \sim \gamma$, viết $|X - Y| = \int \mathbf{1}(t \textrm{ lies between } X \textrm{ and } Y)\, dt$. Vì hàm dưới dấu tích phân không âm, ta có thể đổi thứ tự giữa kỳ vọng và tích phân:

<!--en:7addd8a0-->
Bước mấu chốt là rút gọn hiệu bên trong tích phân cuối cùng. Cộng và trừ $\gamma(X \leq t, Y \leq t)$ cho ta $\gamma(X \leq t < Y) - \gamma(Y \leq t < X) = \gamma(X \leq t) - \gamma(Y \leq t) = F_P(t) - F_Q(t)$, vì $\gamma$ có hai phân phối biên là $P$ và $Q$. Như vậy, mọi kế hoạch vận chuyển đều có chi phí ít nhất bằng $\int |F_P - F_Q|$.

<!--en:7ed0c138-->
*Bước 2: Có một kế hoạch đạt đúng cận dưới này.* Hãy ghép khớp trực tiếp các phân vị: chuyển một phần mười thấp nhất của $P$ sang một phần mười thấp nhất của $Q$, và cứ thế tiến dần dọc theo trục số. Viết một cách hình thức, gọi $U$ là biến phân phối đều trên $(0, 1)$ và đặt $X = F_P^{-1}(U)$ cùng $Y = F_Q^{-1}(U)$, trong đó hàm phân vị $F^{-1}(\lambda) = \inf\{x : F(x) \geq \lambda\}$ với $\lambda \in (0, 1)$ thỏa mãn $F^{-1}(\lambda) \leq t$ khi và chỉ khi $\lambda \leq F(t)$. Cách đặt này xác định một phép ghép cặp hợp lệ vì $\Pr(X \leq t) = \Pr(U \leq F_P(t)) = F_P(t)$ và tương tự cho $Y$. Ta gọi đây là *kế hoạch đơn điệu*, vì $X$ và $Y$ cùng tăng với nhau. Dưới phép ghép cặp này, $\gamma(X \leq t < Y) = \Pr\big(F_Q(t) < U \leq F_P(t)\big)$ và $\gamma(Y \leq t < X) = \Pr\big(F_P(t) < U \leq F_Q(t)\big)$. Tại mọi điểm $t$, ít nhất một trong hai xác suất này bằng không, nghĩa là kế hoạch đơn điệu không bao giờ chuyển khối lượng theo cả hai chiều qua cùng một điểm. Do đó bất đẳng thức ở Bước 1 xảy ra dấu bằng, nên chi phí vận chuyển cực tiểu đúng bằng diện tích giữa hai hàm CDF.

<!--en:3f1db409-->
*Bước 3: Không hàm kiểm thử 1-Lipschitz nào vượt quá bất kỳ kế hoạch nào.* Lập luận *đối ngẫu yếu* này đúng trong mọi số chiều. Với mọi hàm 1-Lipschitz $g$ và mọi phép ghép cặp $\gamma$, ta có $g(x) - g(y) \leq \|x - y\|$ tại từng điểm; lấy kỳ vọng dưới $\gamma$ lập tức cho $\mathbb{E}_P[g] - \mathbb{E}_Q[g] \leq \mathbb{E}_\gamma\|x - y\|$ (so sánh với tính đối ngẫu yếu ở :numref:`subsec_mdl-dual-problem`).

<!--en:6d8fa4e2-->
*Bước 4: Có một hàm kiểm thử 1-Lipschitz đạt đúng diện tích đó.* Chỉ cần xét các hàm có dạng $g(x) = g(0) + \int_0^x g'(t)\, dt$ với $|g'| \leq 1$: mọi hàm $g$ như vậy đều là hàm 1-Lipschitz, còn Bước 3 đã chặn tất cả các hàm còn lại. Hằng số $g(0)$ tự triệt tiêu trong hiệu $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$. Viết lại $\int_0^X g'(t)\,dt = \int_0^{\infty} g'(t)\, \mathbf{1}(X > t)\, dt - \int_{-\infty}^0 g'(t)\, \mathbf{1}(X \leq t)\, dt$ và đổi thứ tự lấy kỳ vọng với tích phân (theo định lý Fubini ở :numref:`sec_mdl-integral_calculus`, do các mômen bậc nhất hữu hạn) ta thu được

<!--en:f843a4f9-->
Chọn $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ biến vế phải thành $\int |F_P(t) - F_Q(t)|\, dt$. Kết hợp cả bốn bước, cận trên đúng trên các hàm 1-Lipschitz lớn hơn hoặc bằng diện tích (Bước 4) và nhỏ hơn hoặc bằng chi phí kế hoạch cực tiểu (Bước 3), mà chi phí này lại đúng bằng diện tích (Bước 1 và 2). $\blacksquare$

<!--en:482e27b2-->
Như vậy, trên trục số thực, $W_1$ đơn giản là diện tích giữa hai hàm CDF, và đối với hai mẫu có cùng kích thước thì nó thu gọn về trung bình độ lệch tuyệt đối giữa các giá trị đã sắp xếp (Bài tập :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`a). Thật đáng chú ý khi cả một bài toán quy hoạch tuyến tính đầy đủ lại thu gọn gọn gàng đến thế. Hãy kiểm chứng sự thu gọn này trên ví dụ sáu điểm từ :numref:`fig_mdl-ot-transport-plan`. Qua năm khoảng giữa các điểm rời rạc kề nhau, độ chênh CDF lần lượt là $0.25$, $0.35$, $0.5$, $0.35$ và $0.25$, cộng lại bằng $1.7$, chính là phần diện tích tô đậm trên hình. Đoạn mã dưới đây tính $W_1$ theo ba cách: cộng năm độ chênh CDF, giải bài toán quy hoạch tuyến tính có $36$ biến trên các ma trận vận chuyển kích thước $6 \times 6$ có tổng hàng bằng $p$ và tổng cột bằng $q$, rồi xây dựng kế hoạch đơn điệu ở Bước 2 (trong đó mỗi tuyến mang phần giao của các khoảng phân vị tương ứng) và tính chi phí của nó. Cuối cùng, đoạn mã kiểm tra xem quy hoạch tuyến tính có trả về đúng kế hoạch đơn điệu hay không.

<!--en:3c91e9d7-->
Cả ba phương pháp đều thống nhất ở kết quả $W_1 = 1.7$: cộng năm độ chênh CDF cho ra đáp số hoàn toàn trùng khớp với việc giải bài toán quy hoạch tuyến tính có $36$ biến. Tuy nhiên, dòng cuối cùng lại mang đến một bất ngờ nhỏ: bộ giải quy hoạch tuyến tính không trả về kế hoạch đơn điệu. Thay vào đó, nó tìm ra một kế hoạch khác có chi phí y hệt và cũng không chuyển chút khối lượng nào sang bên trái.

<!--en:cd005b0d-->
Vì vậy, kế hoạch tối ưu cho $W_1$ ở đây không duy nhất, và nguyên nhân rất dễ nhận ra. Do $F_P \geq F_Q$ ở khắp nơi, không có khối lượng nào cần phải di chuyển sang trái. Đối với *bất kỳ* kế hoạch nào chỉ chuyển khối lượng sang phải ($y \geq x$), ta đều có $|x - y| = y - x$, nên tổng chi phí của nó bằng đúng hiệu hai kỳ vọng là $3.35 - 1.65 = 1.7$, bất kể các tuyến đường bắt chéo nhau ra sao. Kế hoạch đơn điệu vẽ trên hình chỉ là một trong nhiều kế hoạch tốt ngang nhau.

<!--en:8efc7206-->
Hai công cụ xuất hiện ở các phần khác của cuốn sách thay thế khoảng cách tuyệt đối bằng bình phương của nó: khoảng cách Fréchet inception dùng để đánh giá các bộ sinh ảnh (:numref:`sec_dcgan`), và vận chuyển tối ưu theo minibatch trong khớp dòng (flow matching), vốn ghép nhiễu với dữ liệu bằng cách cực tiểu hóa bình phương khoảng cách (:numref:`sec_mdl-flow-matching-transport`). **Khoảng cách Wasserstein-2** lấy trung bình của bình phương khoảng cách rồi khai căn bậc hai sau đó: $W_2(P, Q) = \big(\inf_{\gamma} \mathbb{E}_\gamma \|x - y\|^2\big)^{1/2}$. Dưới hàm chi phí bình phương, việc để hai dải băng vận chuyển bắt chéo nhau luôn tốn chi phí lớn hơn hẳn so với gỡ chéo chúng, nên trên trục số thực kế hoạch đơn điệu trở thành nghiệm tối ưu *duy nhất* (Bài tập :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d). Giữa hai phân phối Gauss một chiều có kỳ vọng $\mu_1, \mu_2$ và độ lệch chuẩn $\sigma_1, \sigma_2$, khoảng cách này tính ra gọn gàng thành $W_2^2 = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$ (Bài tập :exref:`ex_mdl-test-functions-transport-w2-gaussians`a). Khoảng cách Fréchet inception chính là phiên bản nhiều chiều của công thức này áp dụng cho các phân phối Gauss khớp trên đặc trưng ảnh, với các ma trận hiệp phương sai thay thế cho phương sai.

<!--en:9b825899-->
### Điều chuẩn entropy và phép lặp Sinkhorn

<!--en:d4fd933b-->
Có thể bỏ qua tiểu mục này trong lần đọc đầu tiên. Khi vượt quá một chiều, nhìn chung không còn công thức CDF dạng đóng nào nữa, và bài toán quy hoạch tuyến tính trên $N$ điểm ở mỗi phía có tới $N^2$ biến. Cách tiêu chuẩn để làm cho vận chuyển tối ưu trở nên nhanh và khả vi là **điều chuẩn entropy** :cite:`Cuturi.2013`: cho trước ma trận chi phí $\mathbf{C}$ cùng hệ số điều chuẩn $\varepsilon > 0$, ta cộng thêm $\varepsilon \sum_{ij} \gamma_{ij} (\log \gamma_{ij} - 1)$ vào chi phí vận chuyển $\sum_{ij} \gamma_{ij} C_{ij}$. Vì mọi kế hoạch hợp lệ đều thỏa mãn $\sum_{ij}\gamma_{ij} = 1$, số hạng cộng thêm này bằng $-\varepsilon$ nhân với entropy của $\gamma$ cộng một hằng số; nó hạn chế các kế hoạch dồn toàn bộ khối lượng vào một vài tuyến sắc nhọn. Chính điều chuẩn entropy đã biến vận chuyển tối ưu thành một hàm mất mát thực dụng cho học sâu, cho phép huấn luyện trực tiếp các mô hình sinh dựa trên chi phí vận chuyển có điều chuẩn :cite:`Genevay.Peyre.Cuturi.2018`.

<!--en:f28246a0-->
Đáng chú ý là bài toán có điều chuẩn lại giải được gần như ở dạng đóng. Lập hàm Lagrange (:numref:`subsec_mdl-dual-problem`) với nhân tử $\xi_i$ cho từng ràng buộc tổng hàng $\sum_j \gamma_{ij} = p_i$ và nhân tử $\zeta_j$ cho từng ràng buộc tổng cột $\sum_i \gamma_{ij} = q_j$, rồi cho đạo hàm theo $\gamma_{ij}$ bằng không, ta thu được $C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$, hay $\gamma_{ij} = e^{-(C_{ij} - \xi_i - \zeta_j)/\varepsilon}$. Mỗi tuyến mang một lượng khối lượng suy giảm theo hàm mũ theo mức vượt của chi phí $C_{ij}$ so với $\xi_i + \zeta_j$, đo bằng đơn vị $\varepsilon$. Viết dưới dạng ma trận,

<!--en:4fe4f3a8-->
trong đó $\mathbf{a} = e^{\boldsymbol{\xi}/\varepsilon}$ và $\mathbf{b} = e^{\boldsymbol{\zeta}/\varepsilon}$ là các vector co giãn dương. Kế hoạch đã điều chuẩn đơn giản là *hạt nhân Gibbs* $\mathbf{K}$ (một ma trận gồm các trọng số dương, không liên quan đến các hàm hạt nhân của MMD), được co giãn lại theo từng hàng và từng cột. Chỉ còn $\mathbf{a}$ và $\mathbf{b}$ là chưa biết, và mỗi bộ ràng buộc phân phối biên sẽ xác định một vector trong hai vector đó: khi cố định $\mathbf{b}$, đặt $\mathbf{a} = \mathbf{p} / (\mathbf{K}\mathbf{b})$ (chia theo từng phần tử) sẽ thỏa mãn tổng hàng $\mathbf{p}$; khi cố định $\mathbf{a}$, đặt $\mathbf{b} = \mathbf{q} / (\mathbf{K}^\top \mathbf{a})$ sẽ thỏa mãn tổng cột $\mathbf{q}$.

<!--en:9149ad5e-->
**Phép lặp Sinkhorn** luân phiên thực hiện hai bước cập nhật này, cập nhật $\mathbf{b}$ rồi đến $\mathbf{a}$ cho tới khi cả hai phân phối biên đều khớp. Sau bước cập nhật $\mathbf{a}$, tổng các hàng đã khớp chính xác, nên ta dừng ngay khi tổng các cột khớp với $\mathbf{q}$ trong phạm vi sai số $10^{-9}$. Mỗi bước chỉ cần hai phép nhân ma trận với vector, giúp thuật toán chạy rất nhanh trên GPU và cực kỳ dễ lấy đạo hàm ngược qua đó. Dưới đây ta báo cáo *chi phí entropy*, tức chi phí vận chuyển $\sum_{ij} (\gamma_\varepsilon)_{ij} C_{ij}$ của kế hoạch đã điều chuẩn (không tính số hạng phạt entropy). Khi $\varepsilon \to 0$, chi phí này tiến dần về nghiệm tối ưu chính xác chưa điều chuẩn, nhưng tốc độ hội tụ chậm đi rõ rệt :cite:`Peyre.Cuturi.2019` và các phần tử của $\mathbf{K}$ có thể bị tràn dưới (underflow); do đó các bản lập trình thực tế thường tính trong không gian logarit trên $\log \mathbf{a}$ và $\log \mathbf{b}$ (Bài tập :exref:`ex_mdl-divergences-distances-sinkhorn-divergences`b).

<!--en:cbf52298-->
Để thấy $\varepsilon$ phải nhỏ đến mức nào và một giá trị $\varepsilon$ nhỏ sẽ đắt đỏ ra sao, ta áp dụng Sinkhorn cho ví dụ sáu điểm với chi phí bình phương $C_{ij} = (x_i - x_j)^2$, nơi kế hoạch đơn điệu ở :numref:`fig_mdl-ot-transport-plan` là nghiệm tối ưu duy nhất và mười tuyến hoạt động của nó có chi phí $W_2^2 = 3.5$. Ô mã dưới đây kiểm chứng nghiệm tối ưu này bằng quy hoạch tuyến tính rồi chạy Sinkhorn tại ba giá trị của $\varepsilon$, báo cáo số vòng lặp, chi phí entropy và số tuyến mang khối lượng vượt quá $10^{-3}$.

<!--en:94d64b0f-->
Quy hoạch tuyến tính xác nhận $W_2^2 = 3.5$. Tại $\varepsilon = 2$, kế hoạch có điều chuẩn trải nhòe khối lượng của mỗi điểm nguồn sang nhiều điểm đích ($25$ trong số $36$ tuyến mang khối lượng lớn hơn $10^{-3}$), đẩy chi phí lên tới $4.06$. Tại $\varepsilon = 0.5$, kế hoạch co gọn lại còn $14$ tuyến hoạt động với chi phí $3.57$. Đến khi $\varepsilon = 0.1$, chỉ còn đúng mười tuyến của kế hoạch đơn điệu tồn tại, và chi phí đạt $3.50002$, cách nghiệm tối ưu chính xác chưa tới $2 \times 10^{-5}$. Trên các bản đồ nhiệt, một dải mờ đã sắc nét dần thành hình bậc thang rõ rệt. Thang đo tự nhiên cho $\varepsilon$ là độ chênh chi phí giữa các tuyến cạnh tranh nhau, vốn có bậc độ lớn cỡ $1$ trên lưới điểm này; đặt $\varepsilon$ bằng một phần mười thang đo đó sẽ khôi phục chính xác nghiệm tối ưu.

<!--en:5fddf6d5-->
Số vòng lặp cho thấy cái giá phải trả. Sinkhorn chỉ cần khoảng $50$ vòng lặp tại $\varepsilon = 2$ và khoảng $190$ vòng lặp tại $\varepsilon = 0.5$, nhưng cần tới xấp xỉ $150{,}000$ vòng lặp tại $\varepsilon = 0.1$. Giảm $\varepsilon$ đi năm lần đã làm khối lượng tính toán tăng hơn $800$ lần. Phép lặp Sinkhorn chỉ nhanh khi bạn chấp nhận được một kế hoạch vận chuyển bị làm mờ (Bài tập :exref:`ex_mdl-test-functions-transport-sinkhorn-iterations`b theo dõi định lượng mức tăng trưởng này).

<!--en:29740e0e-->
## Hàm hạt nhân cố định và mạng critic được huấn luyện

<!--en:e1d1b7f4-->
MMD và $W_1$ chia đôi hai yêu cầu của ta một cách rạch ròi. Một hàm hạt nhân cố định xác định một lớp hàm nhỏ và trơn: MMD thu gọn về ba trung bình mẫu, và sai số ước lượng từ $N$ điểm suy giảm theo bậc $O(N^{-1/2})$ trong *mọi* số chiều :cite:`Gretton.Borgwardt.Rasch.ea.2012`. Đáng tiếc là các hàm hạt nhân không thoát khỏi lời nguyền số chiều theo cách đơn giản đó. Tốc độ hội tụ của sai số không phụ thuộc vào số chiều, nhưng độ lớn của tín hiệu thì có: với hàm hạt nhân cố định, giá trị MMD quần thể giữa hai phân phối cho trước thường co nhỏ lại khi số chiều tăng lên :cite:`Ramdas.Reddi.Poczos.ea.2015`, và đó là lý do khoảng cách inception hạt nhân cùng các hàm mất mát MMD được tính trên các đặc trưng học được thay vì trên điểm ảnh thô. Một hàm hạt nhân cố định cũng mất khả năng nhìn thấy dữ liệu khi ra xa quá vài độ dài thang đo. Ngược lại, các hàm 1-Lipschitz cung cấp gradient ổn định ở mọi độ tách biệt, đúng thứ mà một mô hình còn nằm xa dữ liệu đang cần. Tuy nhiên, dù không thể nhảy bậc đột ngột như hàm chỉ báo, lớp tất cả các hàm 1-Lipschitz vẫn khổng lồ trong không gian nhiều chiều: đối với hai mẫu ở số chiều $n > 2$, sai số thực nghiệm của $W_1$ chỉ suy giảm theo bậc $O(N^{-1/n})$ :cite:`Weed.Bach.2019`. Trong không gian $100$ chiều, muốn giảm một nửa sai số ước lượng đó sẽ cần lượng dữ liệu gấp $2^{100}$ lần. Không ai ước lượng trực tiếp $W_1$ từ các mẫu nhiều chiều theo cách đó cả. Thay vào đó, mạng critic của WGAN tìm kiếm trên một họ mạng nơ-ron nhỏ hơn nhiều, trong khi phép lặp Sinkhorn xử lý các bài toán đối sánh rời rạc quy mô nhỏ hơn.

<!--en:1ef58726-->
Cả hàm hạt nhân lẫn các mạng critic đối kháng đều bắt đầu bằng việc rút mẫu từ mô hình. Đối với một số mô hình sinh, bản thân việc lấy mẫu đã là nút thắt cổ chai, và :numref:`sec_mdl-scores` sẽ đặt câu hỏi làm thế nào để so sánh hai phân phối mà hoàn toàn không cần rút mẫu từ mô hình.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:60807c25-->
Phần đuôi chồng lấp không cứu vãn được các phân kỳ f: khi hai phân phối Gauss phương sai đơn vị nằm cách nhau tám độ lệch chuẩn, cả phân kỳ Jensen–Shannon lẫn biến thiên toàn phần đều có độ dốc xấp xỉ $10^{-4}$. Các metric xác suất tích phân né tránh tỷ số mật độ bằng cách so sánh cách $P$ và $Q$ lấy trung bình trên một lớp hàm kiểm thử, và việc chọn lớp hàm quyết định cả hiệu quả mẫu lẫn tầm nhìn xa của metric. Các hàm kiểm thử tuyến tính theo những đặc trưng cố định dẫn đến MMD, khoảng cách giữa hai vector đặc trưng trung bình: đại lượng này tính được ở dạng đóng bằng ba trung bình hàm hạt nhân mà không cần huấn luyện mạng critic, đồng thời ước lượng với tốc độ $O(N^{-1/2})$ bất kể số chiều, dù bản thân giá trị MMD có xu hướng co nhỏ khi số chiều tăng và hàm hạt nhân RBF trở nên mù khi vượt quá vài độ dài thang đo. Các hàm có độ dốc không quá một dẫn đến $W_1$, chi phí khối lượng nhân quãng đường cực tiểu để vận chuyển $P$ thành $Q$, đại lượng duy trì độ dốc bằng một ở mọi khoảng cách tách biệt và làm nền tảng cho mạng critic của Wasserstein GAN. Trong không gian một chiều, $W_1$ thu gọn về diện tích giữa hai hàm CDF; ở số chiều cao hơn, nó đòi hỏi hoặc một mạng critic được huấn luyện, hoặc phép lặp Sinkhorn với điều chuẩn entropy trên các bài toán rời rạc quy mô nhỏ.

<!--en:2294243a-->
## Bài tập

<!--en:f1169e0a-->
1. [code] **MMD ở dạng đóng.** Sử dụng tích phân Gauss :eqref:`eq_mdl-rbf-gaussian-integral` cho hàm hạt nhân RBF có độ dài thang đo $\ell$, với $P = \mathcal{N}(0, 1)$ và $Q = \mathcal{N}(d, 1)$.
    1. Hãy chứng minh rằng $\textrm{MMD}^2 = \frac{2\ell}{\sqrt{\ell^2 + 2}}
       \big(1 - e^{-d^2/(2(\ell^2 + 2))}\big)$, và kiểm tra rằng $\ell = 1$ cho đúng cột $\textrm{MMD}^2$ của bảng mở đầu. Độ dài thang đo nào cực đại hóa $\textrm{MMD}^2$ đối với các độ dịch nhỏ $d$? Điều gì xảy ra khi $\ell \to 0$ và khi $\ell \to \infty$?
    1. Hãy tính độ dốc theo $d$ tại $d = 8$ ứng với $\ell = 1$, $4$ và $16$. Ba giá trị này nói lên điều gì về việc chọn độ dài thang đo cho một mô hình khởi đầu ở xa dữ liệu?
   :exlabel:`ex_mdl-divergences-distances-q-mathcaln-delta`

<!--en:4ee24eea-->
1. [code] **Vận chuyển một chiều.** ● Trên trục số thực, $W_1$ là diện tích giữa hai hàm CDF :eqref:`eq_mdl-w1-cdf`.
    1. Đối với hai phân phối thực nghiệm trên các mẫu có cùng kích thước là $x_1, \ldots, x_N$ và $y_1, \ldots, y_N$, hãy dùng kế hoạch đơn điệu trong phép chứng minh để chỉ ra rằng $W_1 = \tfrac{1}{N} \sum_i |x_{(i)} - y_{(i)}|$, tức trung bình độ lệch tuyệt đối của các giá trị đã sắp xếp. Hãy kiểm tra công thức này bằng cách đối chiếu với quy hoạch tuyến tính của ví dụ sáu điểm trên hai mẫu ngẫu nhiên có kích thước $7$.
    1. Hãy tính $W_1$ theo mẫu đã sắp xếp giữa `x_p` và `y_shift` cũng như giữa `x_p` và `y_same` trong thí nghiệm MMD. Sau đó lấy trung bình giá trị này trên $20$ cặp mẫu độc lập kích thước $N$ rút từ $\mathcal{N}(0, 1)$, với $N \in \{10^2, 10^3, 10^4\}$, và tìm tốc độ suy giảm của nó. Ước lượng này không bao giờ âm. Vì sao điều đó loại trừ tính không chệch khi $P = Q$?
    1. Hãy đổi `q_w` thành $(0.40, 0.05, 0.05, 0.10, 0.10, 0.30)$ sao cho hai hàm CDF cắt nhau, rồi chạy lại ô mã tính $W_1$. Hãy xây dựng hàm kiểm thử $g$ với $g(0) = 0$ và độ dốc $\textrm{sign}\big(F_Q(t) - F_P(t)\big)$ giữa các điểm rời rạc kề nhau như ở Bước 4 của phép chứng minh, rồi kiểm tra rằng $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ bằng đúng giá trị quy hoạch tuyến tính. Với mọi tuyến $(i, j)$ mang khối lượng trong nghiệm quy hoạch tuyến tính `plan_lp`, hãy so sánh $g(x_i) - g(x_j)$ với $|x_i - x_j|$. Vì sao hai đại lượng này buộc phải bằng nhau trên mọi tuyến như vậy đối với bất kỳ kế hoạch tối ưu và hàm kiểm thử tối ưu nào?
    1. *Tính duy nhất dưới chi phí bình phương.* Giả sử một kế hoạch chuyển khối lượng từ $x$ sang $y'$ và từ $x'$ sang $y$, với $x < x'$ và $y < y'$, sao cho hai dải băng bắt chéo nhau. Hãy chứng minh rằng dưới hàm chi phí bình phương, việc chuyển cùng lượng khối lượng đó từ $x$ sang $y$ và từ $x'$ sang $y'$ tiết kiệm được $2(x' - x)(y' - y)$ trên mỗi đơn vị khối lượng, từ đó suy ra kế hoạch đơn điệu là kế hoạch tối ưu duy nhất. Cùng phép hoán đổi đó tiết kiệm được bao nhiêu dưới chi phí $|x - y|$ khi cả bốn dịch chuyển đều đi sang phải? Hãy tìm hai dải băng bắt chéo nhau trong `plan_lp`, kế hoạch mà bộ giải quy hoạch tuyến tính trả về cho ví dụ sáu điểm, và kiểm tra câu trả lời của bạn trên chúng.
   :exlabel:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`

<!--en:fbd0a3ed-->
1. **Các critic tối ưu trên trục số thực.** Bước 4 trong phép chứng minh :eqref:`eq_mdl-w1-cdf` cho thấy một hàm kiểm thử có độ dốc $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ sẽ đạt giá trị $W_1$.
    1. Với $P = \mathcal{N}(0, 1)$ và $Q = \mathcal{N}(d, 1)$ khi $d > 0$, hãy chứng minh rằng $F_P > F_Q$ ở khắp nơi, để từ đó Bước 4 trả về $g(x) = -x$, đúng hàm critic mà bài viết đã tìm ra bằng quan sát.
    1. Với $P = \mathcal{N}(0, 1)$ và $Q = \mathcal{N}(0, 4)$, hãy chứng minh rằng hai hàm CDF chỉ cắt nhau tại $0$, rằng $g(x) = -|x|$ là tối ưu và $W_1 = \sqrt{2/\pi} \approx 0.80$. (Với $X \sim \mathcal{N}(0, \sigma^2)$, ta có $\mathbb{E}|X| = \sigma\sqrt{2/\pi}$.) Hàm hạt nhân tuyến tính đã báo cáo $0$ trên cặp này. Hàm critic sẽ dịch chuyển các mẫu của $Q$ theo hướng nào?
    1. Cho $P = \tfrac12 \delta_0 + \tfrac12 \delta_3$ và $Q = \tfrac12 \delta_1 + \tfrac12 \delta_3$. Hãy tìm $W_1(P, Q)$ và mô tả mọi hàm critic tối ưu có dạng dùng ở Bước 4. Sau đó hãy chứng minh trong trường hợp tổng quát rằng một hàm critic như vậy là tối ưu khi và chỉ khi $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ tại hầu khắp mọi điểm $t$ thỏa $F_P(t) \neq F_Q(t)$, tức những điểm mà khối lượng buộc phải đi qua, trong khi độ dốc của nó ở những nơi khác là tự do.
    1. Một mạng critic WGAN thường được huấn luyện kèm số hạng phạt trên $(|g'(x)| - 1)^2$ tại các điểm $x$ nằm giữa dữ liệu và các mẫu sinh ra :cite:`Gulrajani.Ahmed.Arjovsky.ea.2017`. Hãy giải thích lựa chọn này dựa vào ý (c). Những hàm critic nào là tối ưu khi $P = Q$, và số hạng phạt ưu tiên hàm nào trong số đó? :numref:`sec_gan_convergence` chỉ ra hệ quả kéo theo đối với quá trình huấn luyện.
   :exlabel:`ex_mdl-test-functions-transport-optimal-critics`

<!--en:c17f05cf-->
1. [code] **Khoảng cách $W_2$ giữa các phân phối Gauss và khoảng cách Fréchet.** Trên trục số thực, kế hoạch đơn điệu $X = F_P^{-1}(U)$, $Y = F_Q^{-1}(U)$ là tối ưu đối với hàm chi phí bình phương.
    1. Hãy chứng minh rằng với $P = \mathcal{N}(\mu_1, \sigma_1^2)$ và $Q = \mathcal{N}(\mu_2, \sigma_2^2)$, kế hoạch đơn điệu có dạng $Y = \mu_2 + (\sigma_2/\sigma_1)(X - \mu_1)$, từ đó suy ra $W_2^2(P, Q) = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$. Dùng cùng kế hoạch này, hãy khôi phục kết quả $W_1 = |\mu_1 - \mu_2|$ khi hai phương sai bằng nhau, tương ứng với cột $W_1$ của bảng mở đầu.
    1. Giả sử cả hai độ lệch chuẩn đều bằng $\sigma$ và hai kỳ vọng cách nhau một đoạn $d$. Khi đó $W_2^2 = d^2$ với mọi $\sigma$, trong khi phân kỳ KL giữa hai phân phối Gauss bằng $d^2/(2\sigma^2)$. Hai đại lượng này báo cáo giá trị gì khi $\sigma \to 0$, tức khi hai phân phối Gauss tiến tới hai khối lượng điểm trong :numref:`tab_mdl-point-mass-table`?
    1. Trong không gian $\mathbb{R}^n$, bình phương khoảng cách $W_2$ giữa $\mathcal{N}(\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_1)$ và $\mathcal{N}(\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_2)$ là bình phương *khoảng cách Fréchet* $\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|^2 + \textrm{tr}\big(\boldsymbol{\Sigma}_1 + \boldsymbol{\Sigma}_2 - 2\,(\boldsymbol{\Sigma}_1^{1/2} \boldsymbol{\Sigma}_2 \boldsymbol{\Sigma}_1^{1/2})^{1/2}\big)$ :cite:`Dowson.Landau.1982`. Hãy kiểm tra rằng biểu thức này thu gọn về ý (a) khi $n = 1$ và thu gọn về tổng của ý (a) theo từng tọa độ đối với các ma trận hiệp phương sai đường chéo. Hãy chứng minh trực tiếp trường hợp đường chéo: chi phí bình phương tách thành tổng theo các tọa độ, nên không kế hoạch nào có chi phí thấp hơn tổng các giá trị tối ưu theo từng tọa độ, và việc ghép chung các kế hoạch đơn điệu trên từng tọa độ đạt được đúng cận dưới đó.
    1. Khoảng cách Fréchet inception khớp một phân phối Gauss cho từng phân phối trong hai phân phối đặc trưng rồi báo cáo bình phương khoảng cách Fréchet giữa hai phân phối đã khớp. Cho $P$ là phân phối hỗn hợp $0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$ và $Q = \mathcal{N}(-0.8, 3.72)$, có cùng kỳ vọng và phương sai. Khoảng cách Fréchet giữa hai phân phối Gauss đã khớp bằng bao nhiêu? Hãy ước lượng $W_2^2(P, Q)$ từ $10^5$ mẫu rút đã sắp xếp của mỗi phân phối (kết quả thu được vào khoảng $0.63$). Khoảng cách Fréchet bằng không chứng nhận điều gì và không chứng nhận điều gì?
   :exlabel:`ex_mdl-test-functions-transport-w2-gaussians`

<!--en:f58c2eb6-->
1. [code] **Vận chuyển có điều chuẩn entropy và phân kỳ Sinkhorn.** ●● Hãy điều chuẩn bài toán quy hoạch tuyến tính vận chuyển của ví dụ sáu điểm bằng phân kỳ so với kế hoạch độc lập,

   $$
   \textrm{OT}_\varepsilon(P, Q) = \min_{\gamma}\, \sum_{i, j} \gamma_{ij} C_{ij}
   + \varepsilon\, D_{\textrm{KL}}\big(\gamma \,\|\, p\, q^\top\big),
   $$

   trong đó $\gamma$ chạy trên các kế hoạch có tổng hàng $p$ và tổng cột $q$.
    1. Hãy chứng minh rằng $D_{\textrm{KL}}(\gamma \,\|\, p\, q^\top) = -H(\gamma) + H(P) + H(Q)$ với mọi kế hoạch như vậy, trong đó $H$ ký hiệu entropy, để từ đó hàm `sinkhorn` trả về đúng nghiệm cực tiểu hóa. Hãy chứng minh rằng $\textrm{OT}_\varepsilon(P, Q) \to \sum_{i, j} p_i q_j C_{ij}$ khi $\varepsilon \to \infty$, và $\textrm{OT}_\varepsilon(P, P) > 0$ với mọi $\varepsilon > 0$ trừ phi $P$ là một khối lượng điểm. Với $C_{ij} = |x_i - x_j|$, hãy chứng minh rằng các phân phối $P$ trên các điểm rời rạc cực tiểu hóa giới hạn $\sum_{i, j} p_i q_j C_{ij}$ sẽ đặt toàn bộ khối lượng lên các trung vị của $Q$, cụ thể với `q_w` là hai điểm $3$ và $4$. Một mô hình được huấn luyện trên $\textrm{OT}_\varepsilon$ với $\varepsilon$ lớn sẽ học ra kết quả gì?
    1. Phân kỳ Sinkhorn $S_\varepsilon(P, Q) = \textrm{OT}_\varepsilon(P, Q)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(P, P)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(Q, Q)$ loại bỏ độ chệch này :cite:`Genevay.Peyre.Cuturi.2018,Feydy.Sejourne.Vialard.ea.2019`. Hãy tính $S_\varepsilon(P, Q)$ cho `p_w` và `q_w` với chi phí tuyệt đối `C` tại $\varepsilon \in \{10^{-3}, 10^{-2}, \ldots, 10^3\}$. Tại $\varepsilon = 10^{-3}$, các phần tử của $\mathbf{K}$ bị tràn dưới, nên hãy thực hiện các bước cập nhật Sinkhorn trên $\log \mathbf{a}$ và $\log \mathbf{b}$ bằng `scipy.special.logsumexp`. Hãy kiểm tra rằng $S_\varepsilon$ tiến tới $W_1$ khi $\varepsilon \to 0$ và tiến tới $\tfrac{1}{2} \mathcal{E}(P, Q)$ khi $\varepsilon \to \infty$, trong đó $\mathcal{E}(P, Q) = 2\mathbb{E}|X - Y| - \mathbb{E}|X - X'| - \mathbb{E}|Y - Y'|$ là khoảng cách năng lượng :cite:`Szekely.Rizzo.2013`, tức biểu thức :eqref:`eq_mdl-mmd2` khi thay hàm hạt nhân bằng $-|x - y|$. Hãy suy ra giới hạn thứ hai từ ý (a).
   :exlabel:`ex_mdl-divergences-distances-sinkhorn-divergences`

<!--en:5c27582e-->
1. [code] **Phép lặp Sinkhorn khi $\varepsilon$ nhỏ.** ● Hãy sử dụng `sinkhorn`, `p_w` và `q_w` của ví dụ sáu điểm.
    1. *Dừng sớm.* Hãy gọi `sinkhorn` với chi phí bình phương `C2` tại $\varepsilon = 0.1$ và `max_iters=5000` để vòng lặp kết thúc trước khi tổng các cột kịp hội tụ. Chi phí mà hàm trả về thấp hơn cả mức tối ưu $3.5$. Hãy in hiệu giữa tổng cột của ma trận trả về và `q_w`. Những điểm đích nào nhận thiếu khối lượng, và vì sao điều đó làm giảm chi phí? Vì sao không một ma trận nào có tổng hàng `p_w` và tổng cột `q_w` lại có thể đạt chi phí nhỏ hơn $3.5$?
    1. *Số lượng vòng lặp.* Hãy đếm số vòng lặp mà `sinkhorn` cần với `C2` tại $\varepsilon \in \{2, 1, 0.5, 0.3, 0.2, 0.15, 0.1\}$, rồi vẽ đồ thị logarit của số vòng lặp theo $1/\varepsilon$. Các điểm ở vùng $\varepsilon$ nhỏ thể hiện quy luật tăng trưởng nào, và quy luật đó dự đoán bao nhiêu vòng lặp tại $\varepsilon = 0.05$?
    1. *Đồng hạng tối ưu.* Dưới chi phí tuyệt đối `C`, mọi kế hoạch chỉ chuyển khối lượng sang phải đều tối ưu cho `p_w` và `q_w`. Hãy chạy `sinkhorn` với `C` tại $\varepsilon = 0.1$ và $0.02$. Có bao nhiêu tuyến mang khối lượng? Hãy chứng minh rằng kế hoạch giới hạn có dạng $\gamma_{ij} = a_i b_j$ khi $j \geq i$ và bằng $0$ trong trường hợp ngược lại. Trên tập các kế hoạch hợp lệ, số hạng điều chuẩn bằng $-\varepsilon$ nhân với entropy cộng một hằng số. Hãy dùng nhận xét này để giải thích vì sao kế hoạch giới hạn chính là kế hoạch có entropy lớn nhất trong số các kế hoạch tối ưu.
   :exlabel:`ex_mdl-test-functions-transport-sinkhorn-iterations`

<!--en:2270e891-->
[Thảo luận](https://d2l.discourse.group/t/36895)

<!--en:be67b4bd-->
Hàm kiểm thử và vận chuyển tối ưu<br>**metric xác suất tích phân · MMD hạt nhân · hàm nhân chứng · Wasserstein-1 · Kantorovich–Rubinstein · Sinkhorn**

<!--en:fca0bbb8-->
::: {.slide title="Chồng lấp phần đuôi có cứu được mất mát tỷ số mật độ?"}

<!--en:ca82c91d-->
[Động lực: chẩn đoán bằng phân phối Gauss dịch tâm]{.kicker}

<!--en:1e24d024-->
So sánh hai phân phối Gauss dịch tâm chồng lấp nhau là $P = \mathcal{N}(0, 1)$ và $Q = \mathcal{N}(d, 1)$ cách nhau $d = 8$ độ lệch chuẩn:

<!--en:15d54190-->
- **Phần đuôi trơn không cứu được JS, TV hay MMD cục bộ:** Khi $d = 8$, $\textrm{JS} \approx \log 2$ và $\textrm{TV} \approx 1$ đều đã bão hòa, kéo $\partial\textrm{JS}/\partial d$, $\partial\textrm{TV}/\partial d$ và $\partial\textrm{MMD}^2/\partial d$ ($\ell = 1$) sụp xuống $\sim 10^{-4}$.

<!--en:f37a2010-->
- **Wasserstein-1 ($W_1$) giữ vững tín hiệu:** Duy trì độ dốc đơn vị $\partial W_1/\partial d = 1.00$ ở mọi khoảng cách $d$ mà không cần mật độ mô hình tường minh $q(x)$.

<!--en:7cc6d33f-->
::: {.slide title="Đánh giá giá trị và gradient tại khoảng cách tách biệt d"}

<!--en:decb28dc-->
[Năm phép so sánh trên phân phối Gauss dịch tâm]{.kicker}

<!--en:d095fa0e-->
Tính cả năm đại lượng so sánh cùng đạo hàm sai phân trung tâm theo $d$ cho thấy các tỷ số bị chặn và hàm hạt nhân cục bộ mất khả năng nhận biết dữ liệu ở xa nhanh đến mức nào:

<!--en:3fd810ca-->
::: {.slide title="Metric xác suất tích phân: hội đồng kiểm toán viên"}

<!--en:f49c1bcf-->
[Thống nhất các phép so sánh dùng hàm kiểm thử]{.kicker}

<!--en:54c2f5b1-->
Một **metric xác suất tích phân (IPM)** so sánh $P$ và $Q$ trên một lớp đối xứng $\mathcal{G}$ gồm các hàm kiểm thử ("kiểm toán viên") $g$:

<!--en:8aa71ed8-->
- **Ba lựa chọn cho lớp $\mathcal{G}$:** Hàm bị chặn $|g| \le \tfrac12$ cho **TV**; hình cầu đơn vị RKHS có $\|\mathbf{w}\|_2 \le 1$ cho **MMD** (dạng đóng); hàm 1-Lipschitz thuộc $\textrm{Lip}_1$ cho **Wasserstein $W_1$** (WGAN).

<!--en:fea7bb8d-->
::: {.slide title="Hai yêu cầu đối nghịch trên lớp hàm kiểm thử G"}

<!--en:2fb74b4b-->
[Hiệu quả mẫu so với gradient tầm xa]{.kicker}

<!--en:4800670c-->
- **Thất bại 1 (lớp $\mathcal{G}$ quá phong phú / nhọn):** Với $|g(x)| \le \tfrac12$, hai mẫu kích thước $N$ độc lập từ $\mathcal{N}(0, 1)$ hầu chắc chắn không có điểm chung, nên hàm $g(x) = \mathbf{1}_{x \in \{X_i\}} - \tfrac12$ cho giá trị thực nghiệm $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.00$ ngay cả khi $P = Q$.

<!--en:fc941298-->
- **Thất bại 2 (lớp $\mathcal{G}$ bị chặn biên độ):** Bất kỳ lớp nào thỏa $|g(x)| \le M$ đều chặn độ chênh lệch ở mức $2M$, gây bão hòa với gradient bằng không trên các đỉnh ở xa.

<!--en:e2ae02c7-->
- **Lời giải bằng hàm 1-Lipschitz:** Độ dốc bị chặn $|\nabla g| \le 1$ vừa ngăn ghi nhớ mẫu *vừa* tăng tuyến tính theo khoảng cách $d$.

<!--en:201f6d01-->
::: {.slide title="Từ đặc trưng tuyến tính và bậc hai đến ánh xạ trung bình"}

<!--en:311653e3-->
[Xây dựng độ lệch trung bình cực đại]{.kicker}

<!--en:688c35cf-->
Với ánh xạ đặc trưng $\boldsymbol{\varphi}(x)$ và nhúng trung bình $\mathbf{m}_P = \mathbb{E}_{x \sim P}[\boldsymbol{\varphi}(x)]$, bất đẳng thức Cauchy–Schwarz giải cận trên đúng trên miền $\|\mathbf{w}\|_2 \le 1$ bằng giải tích:

<!--en:ad70793a-->
- **Độ phong phú của đặc trưng:** Đặc trưng tuyến tính $\varphi(x) = x$ mù trước phương sai khi so $\mathcal{N}(0,1)$ với $\mathcal{N}(0,4)$, trong khi $\boldsymbol{\varphi}(x) = (x, x^2)$ tách được chúng ($\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = 3$), còn hàm hạt nhân RBF đặc trưng nhúng mọi mômen $j = 0, \ldots, \infty$.

<!--en:8764f183-->
::: {.slide title="Thủ thuật hạt nhân loại bỏ phép lấy cận trên đúng"}

<!--en:45044519-->
[Kỳ vọng từng cặp ở dạng đóng]{.kicker}

<!--en:06acf4a4-->
Khai triển $\|\mathbf{m}_P - \mathbf{m}_Q\|_2^2$ thông qua $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ dẫn đến ba kỳ vọng hàm hạt nhân từng cặp:

<!--en:51730f41-->
- **Không cần huấn luyện critic:** Độ tương đồng nội nhóm trừ hai lần độ tương đồng chéo nhóm triệt tiêu về $0$ khi và chỉ khi $P = Q$ (đối với hàm hạt nhân đặc trưng).

<!--en:f9e0cfdc-->
::: {.slide title="Hàm hạt nhân đặc trưng và RBF MMD dạng đóng"}

<!--en:f95f4d1b-->
[Không gian đặc trưng vô hạn chiều]{.kicker}

<!--en:7fe823e5-->
Mọi hàm hạt nhân đa thức bậc hữu hạn (như $k(x, x') = xx' + x^2 x'^2$) đều mù trước các mômen bậc cao hơn. Chọn **hàm hạt nhân RBF (Gauss)** $k(x, x') = \exp\!\big(-\frac{\|x - x'\|^2}{2\ell^2}\big)$ với độ dài thang đo $\ell > 0$ giúp so sánh đồng thời mọi mômen:

<!--en:4e145042-->
- **Khai triển vô hạn đặc trưng:** Phân tích $e^{-(x-x')^2/(2\ell^2)} = e^{-x^2/(2\ell^2)}e^{-x'^2/(2\ell^2)}\sum_{j=0}^\infty \frac{(xx'/\ell^2)^j}{j!}$ cho thấy tích vô hướng trên vô số đặc trưng đơn thức tắt dần $\varphi_j(x) = \frac{x^j}{\ell^j\sqrt{j!}}e^{-x^2/(2\ell^2)}$.

<!--en:8a11cc3e-->
- **Tính chất đặc trưng:** Vì các đặc trưng này tách biệt mọi phân phối, ta có $\textrm{MMD}(P, Q) = 0 \iff P = Q$, biến RBF-MMD thành một metric thực thụ trên không gian các phân phối xác suất (Gretton và cộng sự, 2012).

<!--en:a6da5bbc-->
- **Dạng đóng trên các phân phối Gauss ($\ell = 1$):** Dùng $\mathbb{E}[e^{-Z^2/(2\ell^2)}] = (1 + s^2/\ell^2)^{-1/2}e^{-\mu^2/(2(\ell^2+s^2))}$ cho $Z \sim \mathcal{N}(\mu, s^2)$:
  - Giữa $\mathcal{N}(0, 1)$ và $\mathcal{N}(0, 4)$, ta có $x - x' \sim \mathcal{N}(0, 2)$, $y - y' \sim \mathcal{N}(0, 8)$ và $x - y \sim \mathcal{N}(0, 5)$, cho $\textrm{MMD}^2 = \frac{1}{\sqrt{3}} + \frac{1}{\sqrt{9}} - \frac{2}{\sqrt{6}} \approx 0.0942$.
  - Giữa hai phân phối Gauss dịch tâm $\mathcal{N}(0, 1)$ và $\mathcal{N}(d, 1)$, ta có $\textrm{MMD}^2 = \frac{2}{\sqrt{3}}(1 - e^{-d^2/6})$, bão hòa khi $d \gg \ell$.

<!--en:82330c4f-->
::: {.slide title="Ước lượng thống kê U không chệch từ mẫu"}

<!--en:4b32e6e7-->
[Kiểm định hai mẫu không cần critic]{.kicker}

<!--en:55ce74ed-->
Cho các mẫu hữu hạn $\{x_i\}_{i=1}^n \sim P$ và $\{y_j\}_{j=1}^m \sim Q$, việc lược bỏ các cặp tự ghép trên đường chéo ($i = j$, vốn làm độ tương đồng nội mẫu bị chệch lên một lượng $k(x_i, x_i)/n = 1/n$) cho ta một ước lượng thống kê U không chệch:

<!--en:4bf38f5e-->
::: {.slide title="Hàm nhân chứng và sự triệt tiêu gradient ở phần đuôi"}

<!--en:d7eb4770-->
[Vì sao MMD băng thông cố định bị cận thị]{.kicker}

<!--en:6ce68d3e-->
Hàm kiểm thử $g^\star \in \mathcal{G}$ nào đạt được độ chênh lệch cực đại trong $\textrm{MMD}(P, Q)$?

<!--en:575e5de5-->
- **Hàm nhân chứng dạng đóng:** Theo bất đẳng thức Cauchy–Schwarz, $\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$, nên kiểm toán viên tối ưu (**hàm nhân chứng**) là:
  $$g^\star(x) \propto \mathbb{E}_{X \sim P}[k(x, X)] - \mathbb{E}_{Y \sim Q}[k(x, Y)]$$

<!--en:2d769f81-->
- **Điểm đổi dấu:** Dương ở nơi $P$ trội hơn và âm ở nơi $Q$ trội hơn (cắt mức $0$ tại $x = 0.25$ đối với $\mathcal{N}(0, 1)$ so với $\mathcal{N}(0.5, 1)$).

<!--en:8f0d9442-->
- **Gradient phần đuôi triệt tiêu:** Bộ sinh đẩy các mẫu đi lên dốc theo $\nabla g^\star(y)$, nhưng ra xa quá vài độ dài thang đo $\ell$ ở phần đuôi, $g^\star(x)$ san phẳng về $0$.

<!--en:7edcacb1-->
::: {.slide title="Vận chuyển tối ưu và khoảng cách Wasserstein-1"}

<!--en:c4c11ecd-->
[Dịch chuyển khối lượng xác suất]{.kicker}

<!--en:95ddc565-->
Để duy trì gradient ổn định ở *mọi* khoảng cách $d$, ta phải đưa khoảng cách nền $\|x - y\|$ của không gian vào phép đo. Một **kế hoạch vận chuyển** (hay *phép ghép cặp*) $\gamma \in \Pi(P, Q)$ là một phân phối đồng thời trên $(x, y)$ có các phân phối biên là $P$ và $Q$:

<!--en:87de636d-->
- **Ý nghĩa vật lý (Monge, 1781):** Giá trị $\gamma(x, y)$ chỉ định lượng đất chuyển từ nguồn $x$ tới hố $y$; $W_1(P, Q)$ là tổng công **khối lượng $\times$ quãng đường** cực tiểu cần thiết để biến đổi $P$ thành $Q$.

<!--en:ada6153d-->
- **Khôi phục chính xác khoảng cách ở mọi độ tách biệt $d$:**
  - **Hai khối lượng điểm rời nhau ($\delta_0$ so với $\delta_d$):** Phép ghép cặp duy nhất đặt toàn bộ khối lượng lên $(0, d)$, cho $W_1(\delta_0, \delta_d) = |d|$ với gradient $\pm 1$.
  - **Hai phân phối Gauss dịch tâm ($\mathcal{N}(0, 1)$ so với $\mathcal{N}(d, 1)$):** Phép tịnh tiến $y = x + d$ có chi phí $d$, và theo bất đẳng thức Jensen $\mathbb{E}_\gamma|x - y| \ge |\mathbb{E}_P[X] - \mathbb{E}_Q[Y]| = |d|$, nên $W_1 = |d|$ với độ dốc hằng số bằng $1$ với mọi $d > 0$.

<!--en:f7f276e8-->
::: {.slide title="Trực quan hóa kế hoạch vận chuyển và diện tích CDF 1D"}

<!--en:70c5b66c-->
[Hình học Monge–Kantorovich]{.kicker}

<!--en:80e7dc69-->
Trên trục số thực, việc biến đổi phân phối lệch trái $P$ thành phân phối lệch phải $Q$ trên các điểm rời rạc $\{0, 1, 2, 3, 4, 5\}$ sẽ dịch chuyển khối lượng qua các khoảng có độ chênh dọc $|F_P(t) - F_Q(t)|$ cộng lại đúng bằng $W_1 = 1.7$:

<!--en:b1d55e7c-->
::: {.slide title="Đối ngẫu Kantorovich–Rubinstein: các critic 1-Lipschitz"}

<!--en:80bb47a7-->
[Từ quy hoạch tuyến tính gốc sang IPM đối ngẫu]{.kicker}

<!--en:dec3ead4-->
Tính đối ngẫu mạnh của quy hoạch tuyến tính chuyển cận dưới đúng của bài toán vận chuyển tối ưu gốc trên các phép ghép cặp $\gamma \in \Pi(P, Q)$ thành cận trên đúng IPM đối ngẫu trên các **critic 1-Lipschitz**:

<!--en:eaabee37-->
- **Đối ngẫu yếu trong một dòng:** Vì $g(x) - g(y) \le \|x - y\|$ tại từng điểm với $\|g\|_{\textrm{Lip}} \le 1$, lấy kỳ vọng $\mathbb{E}_\gamma$ cho ta $\mathbb{E}_P[g] - \mathbb{E}_Q[g] \le \mathbb{E}_\gamma[\|x - y\|]$.

<!--en:1b677f5b-->
::: {.slide title="Vận chuyển tối ưu 1D chính xác: diện tích giữa hai CDF"}

<!--en:cf399190-->
[Chứng minh bốn bước trên trục số thực]{.kicker}

<!--en:905d3628-->
Trong không gian một chiều, cả đối ngẫu Kantorovich–Rubinstein lẫn vận chuyển tối ưu gốc đều thu gọn về diện tích giữa hai hàm phân phối tích lũy $F_P(t) = \Pr(X \le t)$ và $F_Q(t) = \Pr(Y \le t)$:

<!--en:097ceeb6-->
- **Bước 1 (cận dưới cho mọi kế hoạch):** Viết $|X - Y| = \int \mathbf{1}(t \text{ between } X \text{ and } Y)\,dt$ và lấy kỳ vọng $\mathbb{E}_\gamma$ cho thấy khối lượng ròng đi qua $t$ tối thiểu bằng $|\gamma(X \le t < Y) - \gamma(Y \le t < X)| = |F_P(t) - F_Q(t)|$.

<!--en:82c6ada4-->
- **Bước 2 (phép ghép cặp phân vị đơn điệu đạt đúng diện tích):** Lấy $U \sim \mathrm{Unif}(0, 1)$ và ghép cặp các phân vị $X = F_P^{-1}(U)$, $Y = F_Q^{-1}(U)$. Vì $X$ và $Y$ không bao giờ chuyển khối lượng ngược chiều nhau qua bất kỳ điểm $t$ nào, chi phí của nó bằng $\int |F_P(t) - F_Q(t)|\,dt$.

<!--en:472e7d9a-->
- **Bước 3 và 4 (critic đối ngẫu 1-Lipschitz tối ưu):** Theo định lý Fubini, $\mathbb{E}_P[g] - \mathbb{E}_Q[g] = \int_{-\infty}^\infty g'(t)(F_Q(t) - F_P(t))\,dt$, đạt giá trị $\int |F_P(t) - F_Q(t)|\,dt$ tại độ dốc $g'(t) = \textrm{sign}(F_Q(t) - F_P(t)) \in \{\pm 1\}$. $\blacksquare$

<!--en:fd129a4b-->
::: {.slide title="Kiểm chứng vận chuyển 1D: diện tích CDF so với quy hoạch tuyến tính 36 biến"}

<!--en:e0b5c40b-->
[Ví dụ minh họa trên sáu điểm]{.kicker}

<!--en:63f816d6-->
Trên bài toán chuẩn 6 điểm, việc cộng năm độ chênh CDF ($0.25 + 0.35 + 0.50 + 0.35 + 0.25 = 1.7$), giải bài toán quy hoạch tuyến tính 36 biến và tính chi phí phép ghép cặp phân vị đơn điệu đều trả về $W_1 = 1.7000$:

<!--en:3d182dad-->
::: {.slide title="Chi phí bình phương W₂ và khoảng cách Fréchet inception"}

<!--en:75397cce-->
[Tính lồi chặt và dạng đóng trên phân phối Gauss]{.kicker}

<!--en:3d3fb126-->
Thay $|x - y|$ bằng bình phương khoảng cách $\|x - y\|^2$ xác định **khoảng cách Wasserstein-2 ($W_2$)**:

<!--en:f60054eb-->
- **Gỡ chéo chặt trong 1D:** Với $x < x'$ và $y < y'$, việc gỡ chéo tiết kiệm được $2(x' - x)(y' - y) > 0$, khiến phép ghép cặp phân vị đơn điệu trở thành nghiệm duy nhất chặt.

<!--en:61f99f2c-->
- **Khoảng cách Fréchet inception (FID):** Đại lượng $W_2^2$ trên phân phối Gauss nhiều chiều dùng để đánh giá các bộ sinh ảnh trong không gian đặc trưng.

<!--en:d85e368b-->
::: {.slide title="Điều chuẩn entropy và hạt nhân Gibbs"}

<!--en:6a6e33c0-->
[Vận chuyển khả vi tốc độ cao]{.kicker}

<!--en:e49297bd-->
Trong số chiều $n \ge 2$, không còn công thức CDF 1D và việc giải quy hoạch tuyến tính có $N^2$ biến tốn chi phí $\mathcal{O}(N^3 \log N)$. **Vận chuyển tối ưu có điều chuẩn entropy** (Cuturi, 2013) cộng thêm số hạng phạt entropy với cường độ $\varepsilon > 0$ nhằm khuyến khích các kế hoạch trơn:

<!--en:e2711366-->
- **Nghiệm co giãn đường chéo bằng hàm Lagrange:** Đưa vào các nhân tử $\xi_i$ cho tổng hàng $\sum_j \gamma_{ij} = p_i$ và $\zeta_j$ cho tổng cột $\sum_i \gamma_{ij} = q_j$ rồi đặt $\frac{\partial \mathcal{L}}{\partial \gamma_{ij}} = C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$ cho ta:
  $$\gamma_{ij} = e^{\xi_i/\varepsilon} e^{-C_{ij}/\varepsilon} e^{\zeta_j/\varepsilon} \iff \boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\,\mathbf{K}\,\textrm{diag}(\mathbf{b}), \qquad K_{ij} = e^{-C_{ij}/\varepsilon}$$

<!--en:f571ab7c-->
- Phép ghép cặp có điều chuẩn tối ưu đơn giản là **hạt nhân Gibbs** theo từng phần tử $\mathbf{K} = e^{-\mathbf{C}/\varepsilon}$ nhân co giãn với các vector hàng và cột dương $\mathbf{a}, \mathbf{b} > \mathbf{0}$.

<!--en:6c6b1d37-->
::: {.slide title="Co giãn ma trận Sinkhorn và sự đánh đổi theo ε"}

<!--en:598903a0-->
[Phép chiếu phân phối biên luân phiên]{.kicker}

<!--en:4e8d1f1f-->
Để áp đặt $\boldsymbol{\gamma}_\varepsilon^\top\mathbf{1} = \mathbf{q}$ và $\boldsymbol{\gamma}_\varepsilon\mathbf{1} = \mathbf{p}$ lên $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\mathbf{K}\textrm{diag}(\mathbf{b})$, thuật toán **Sinkhorn–Knopp** luân phiên thực hiện hai phép chia ma trận-vector có độ phức tạp $\mathcal{O}(N^2)$:

<!--en:f6de1946-->
- **Khả vi trên GPU:** Gradient lan truyền ngược trực tiếp qua các bước lặp Sinkhorn được trải phẳng.

<!--en:069fc4fc-->
- **Sự đánh đổi theo $\varepsilon$:** Giá trị $\varepsilon$ lớn hội tụ nhanh nhưng làm mờ $\boldsymbol{\gamma}_\varepsilon$; giá trị $\varepsilon \to 0$ khôi phục đúng nghiệm quy hoạch tuyến tính, nhưng số bước lặp tăng vọt (hơn $800\times$ khi giảm từ $\varepsilon = 0.5$ xuống $0.1$).

<!--en:a74f6faa-->
::: {.slide title="Sự hội tụ của Sinkhorn theo ε trên lưới 6 điểm"}

<!--en:45dde93b-->
[Độ sắc nét so với ngân sách vòng lặp]{.kicker}

<!--en:944cae14-->
Với chi phí bình phương $C_{ij} = (x_i - x_j)^2$ ($W_2^2 = 3.50000$ trên $10$ tuyến đơn điệu), việc hạ $\varepsilon$ từ $2.0$ xuống $0.1$ làm bản đồ nhiệt sắc nét dần thành đúng hình bậc thang đồng thời đẩy số vòng lặp từ $50$ lên $\sim 150{,}000$:

<!--en:71d18e80-->
::: {.slide title="Hàm hạt nhân cố định so với critic: lời nguyền số chiều"}

<!--en:495176f8-->
[Đánh đổi thống kê và tính toán]{.kicker}

<!--en:aa94fd64-->
- **MMD hàm hạt nhân cố định:** Thống kê U dạng đóng tốn $\mathcal{O}(N^2)$ với **sai số mẫu độc lập số chiều $\mathcal{O}(N^{-1/2})$** trong mọi số chiều $n$, nhưng gradient phần đuôi triệt tiêu khi $d \gg \ell$.

<!--en:c345af60-->
- **Wasserstein-1 ($W_1$):** Gradient đơn vị ở mọi khoảng cách $d$, nhưng ước lượng $W_1$ thực nghiệm giữa hai mẫu chịu **lời nguyền số chiều $\mathcal{O}(N^{-1/n})$** khi $n > 2$ (đòi hỏi phải giới hạn bằng mạng critic nơ-ron trong WGAN).

<!--en:4d28ff36-->
::: {.slide title="Kiểm tra khái niệm: TV thực nghiệm, W₁ 1D và critic"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:143d94c2-->
Kiểm tra mức độ nắm vững về IPM và vận chuyển tối ưu:

<!--en:3c981388-->
1. **Sự thất bại của biến thiên toàn phần thực nghiệm:** Rút hai mẫu độc lập, mỗi mẫu gồm $N = 1{,}000$ điểm từ $\mathcal{N}(0, 1)$. Khoảng cách biến thiên toàn phần chính xác giữa hai phân phối thực nghiệm $\hat{P}_N$ và $\hat{Q}_N$ bằng bao nhiêu, và ước lượng RBF-$\textrm{MMD}^2$ không chệch sẽ báo cáo giá trị gì?

<!--en:e65f8acc-->
2. **Wasserstein 1D so với TV khi co giãn thang đo:** Cho $P = (0.6, 0.3, 0.1)$ và $Q = (0.2, 0.5, 0.3)$ có miền giá trên các điểm rời rạc $\{0, 1, 2\}$, hãy tính $\textrm{TV}(P, Q)$ và $W_1(P, Q)$. Điều gì xảy ra với cả hai đại lượng nếu các điểm rời rạc được kéo giãn thành $\{0, 2, 4\}$?

<!--en:e0d01c7c-->
3. **Critic tối ưu khi thay đổi phương sai:** Với $P = \mathcal{N}(0, 1)$ và $Q = \mathcal{N}(0, 4)$, phép ghép cặp đơn điệu 1D ánh xạ $X \mapsto Y = 2X$. Hãy dùng phép ghép cặp này để tính $W_1(P, Q)$ và xác định hàm critic 1-Lipschitz tối ưu $g^\star(x)$.

<!--en:7d39c680-->
::: {.slide title="Kiểm tra khái niệm: TV thực nghiệm, W₁ 1D và critic (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:a4ccc99b-->
1. **TV thực nghiệm:** Vì các mẫu rút từ phân phối liên tục hầu chắc chắn không có điểm chung nào, hàm chỉ báo của mẫu thứ nhất cho $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.0$, trong khi ước lượng RBF-$\textrm{MMD}^2$ không chệch triệt tiêu nhiễu bậc nhất và báo cáo $\approx 0.000 \pm 0.002$.

<!--en:3b021fee-->
2. **$W_1$ 1D trên 3 điểm rời rạc:** $\textrm{TV} = 0.4$. Hai hàm CDF là $F_P = (0.6, 0.9, 1.0)$ và $F_Q = (0.2, 0.7, 1.0)$, với các độ chênh $|F_P - F_Q| = (0.4, 0.2)$ trên các khoảng độ dài đơn vị, nên $W_1 = 0.4(1) + 0.2(1) = 0.6$. Kéo giãn các điểm thành $\{0, 2, 4\}$ làm bề rộng mỗi khoảng tăng gấp đôi ($\Delta x = 2$), kéo $W_1 \to 1.2$ tăng gấp đôi trong khi $\textrm{TV} = 0.4$ giữ nguyên bất biến.

<!--en:5f61d7a1-->
3. **Thay đổi phương sai Gauss:** Dưới ánh xạ $Y = 2X$, ta có $|X - Y| = |X|$, nên $W_1 = \mathbb{E}_{X \sim \mathcal{N}(0,1)}[|X|] = \sqrt{2/\pi} \approx 0.798$. Vì $F_P(t) < F_Q(t)$ khi $t < 0$ và $F_P(t) > F_Q(t)$ khi $t > 0$, hàm critic tối ưu có độ dốc $g'(t) = -\textrm{sign}(t)$, cho $g^\star(x) = -|x|$ (kéo các mẫu trải rộng vào phía trong).

<!--en:156441ab-->
::: {.slide title="Tóm tắt: metric xác suất tích phân và vận chuyển tối ưu"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:94793579-->
| Phương pháp / khoảng cách | Định nghĩa toán học | Độ phức tạp mẫu / tính toán | Tầm bao phủ hình học và vai trò trong học sâu |

<!--en:aa94c719-->
| **Khuôn mẫu IPM** | $\sup_{g \in \mathcal{G}}(\mathbb{E}_P[g] - \mathbb{E}_Q[g])$ | Quyết định bởi độ phong phú của lớp kiểm toán viên $\mathcal{G}$ | Thống nhất TV ($|g|\le 1/2$), MMD (hình cầu RKHS) và $W_1$ ($\textrm{Lip}_1$) |

<!--en:8360916c-->
| **MMD hạt nhân** | $\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = (\mathbb{E}[k_{PP} + k_{QQ} - 2k_{PQ}])^{1/2}$ | $\mathcal{O}(N^{-1/2})$ trong mọi số chiều $n$; thống kê U dạng đóng | Đặc trưng với hàm hạt nhân RBF; lý tưởng cho kiểm định hai mẫu, bị phẳng khi $d \gg \ell$ |

<!--en:2c5aefee-->
| **Wasserstein-1 ($W_1$)** | $\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\| = \sup_{\|g\|_{\textrm{Lip}}\le 1}(\mathbb{E}_P g - \mathbb{E}_Q g)$ | 1D: $\int |F_P - F_Q|\,dt$; $n$-D: tốc độ thực nghiệm $\mathcal{O}(N^{-1/n})$ | Độ dốc đơn vị không đổi ở mọi khoảng cách $d$; nền tảng của WGAN |

<!--en:1defb0bb-->
| **Wasserstein-2 ($W_2$)** | $(\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\|^2)^{1/2}$ | Kế hoạch đơn điệu duy nhất trong 1D; khoảng cách Fréchet Gauss dạng đóng | Phạt các đường vận chuyển bắt chéo; đứng sau đánh giá FID và vận chuyển tối ưu trong khớp dòng |

<!--en:f5f6e816-->
| **Vận chuyển tối ưu entropy Sinkhorn** | $\min_{\gamma \in \Pi(\mathbf{p},\mathbf{q})} \langle \boldsymbol{\gamma}, \mathbf{C} \rangle + \varepsilon \langle \boldsymbol{\gamma}, \log \boldsymbol{\gamma} - \mathbf{1} \rangle$ | $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})e^{-\mathbf{C}/\varepsilon}\textrm{diag}(\mathbf{b})$; $\mathcal{O}(N^2)$ mỗi bước | Vận chuyển nhanh, khả vi trên GPU; đánh đổi độ mờ ($\varepsilon$) lấy số vòng lặp |
