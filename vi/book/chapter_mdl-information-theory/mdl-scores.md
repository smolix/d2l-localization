<!--en:49cd66f0-->
# Phép so sánh dựa trên hàm điểm

<!--en:f73ee0d3-->
Một tầng softmax biến mười giá trị logit thành phân phối xác suất bằng cách lấy hàm mũ rồi chia cho tổng của chúng, và chẳng ai phải bận tâm tới phép cộng mười số đó. Bây giờ hãy hình dung ta để mạng nơ-ron gán điểm không chỉ cho mười lớp, mà cho mọi đầu vào khả dĩ trong không gian liên tục. Theo quy ước dấu thường được đảo ngược: mạng xuất ra mức năng lượng $E(\mathbf{x})$ thấp cho những đầu vào hợp lý (nơi logit sẽ cao) và cao cho những đầu vào vô lý, qua đó xác định hàm mật độ tỷ lệ thuận với $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$. Tổng trên mười lớp giờ đây trở thành tích phân trên toàn bộ không gian đầu vào, $Z = \int \tilde{q}(\mathbf{x})\, d\mathbf{x}$, một tích phân hoàn toàn bất khả tính trong không gian nhiều chiều. Một *mô hình dựa trên năng lượng* như vậy cho ta biết đầu vào này hợp lý hơn đầu vào kia bao nhiêu lần, nhưng không cho biết giá trị xác suất chuẩn hóa thực sự của nó.

<!--en:8b06a213-->
Không một phép so sánh phân phối nào chúng ta xây dựng từ đầu chương đến giờ xử lý nổi tình huống này. Ước lượng hợp lý cực đại đòi hỏi mật độ đã chuẩn hóa $q = \tilde{q}/Z$. Các phương pháp dựa trên mẫu – dù xây dựng từ hàm critic (:numref:`sec_mdl-f-gan-dual`), hàm hạt nhân hay kế hoạch vận chuyển (:numref:`sec_mdl-test-functions-transport`) – tuy tránh được $Z$ nhưng lại đòi hỏi rút được mẫu từ mô hình, mà bản thân hàm năng lượng không hề phát sẵn mẫu. Mỗi mẫu sinh ra đều phải chạy một bước đi ngẫu nhiên dài gồm rất nhiều bước nhiễu nhỏ dò xuống vùng năng lượng thấp hơn, với mỗi bước đều phải tính một lượt gradient xuyên qua mạng (:numref:`sec_mdl-langevin-sampling`).

<!--en:cd2e061c-->
Tuy nhiên, nếu chỉ tính một gradient đơn lẻ thì chi phí rất rẻ: chỉ mất đúng một lượt lan truyền ngược, và hóa ra chừng đó là tất cả những gì ta cần. Gradient của $\log \tilde{q}$ theo biến đầu vào $\mathbf{x}$, dùng để đo độ dốc của logarit mật độ, khử sạch hằng số $Z$ bởi đạo hàm của hằng số luôn bằng không. Gradient này được gọi là *hàm điểm*, và trong mục này ta so sánh các phân phối chỉ thông qua hàm điểm của chúng. Sai số bình phương trung bình giữa hai hàm điểm cho ta hàm mục tiêu của phương pháp khớp hàm điểm – nền tảng đứng sau các mô hình khuếch tán (:numref:`chap_diffusion`). Thế nhưng việc chỉ so sánh độ dốc đi kèm một điểm mù quan trọng mà bất kỳ ai huấn luyện mô hình dựa trên hàm điểm cũng cần thấu hiểu: vì độ dốc thuần túy mang tính cục bộ, nó không thể nhận biết khối lượng xác suất được phân chia ra sao giữa những đỉnh nằm cách xa nhau. Ta sẽ đo chính xác mức độ mù đó.

<!--en:41157235-->
Giống như ở các mục trước, $P$ ký hiệu phân phối dữ liệu mà ta chỉ quan sát được qua các mẫu, còn $Q$ ký hiệu mô hình mà giờ đây ta chỉ biết thông qua hàm điểm $s_Q$ của nó. Chúng ta đặt hai câu hỏi trung tâm: hiệu số giữa hai độ dốc cho biết điều gì về hai phân phối (và bỏ sót điều gì), đồng thời làm sao so sánh được độ dốc khi bản thân dữ liệu – vốn chỉ là tập hữu hạn các điểm rời rạc – không hề có độ dốc? :numref:`sec_mdl-score-matching` sẽ phát triển trực tiếp trên hai câu trả lời này. Ta cũng khảo sát câu hỏi thứ ba là làm thế nào kiểm định xem một tập mẫu có sinh ra từ một mô hình mà ta không thể lấy mẫu hay không (tiểu mục này có thể bỏ qua trong lần đọc đầu). Cuối cùng, ta tập hợp mọi phép so sánh trong toàn chương vào một bảng tổng hợp các hàm mục tiêu huấn luyện kèm hướng dẫn lựa chọn thực hành.

<!--en:3ff466c4-->
Các ví dụ xuyên suốt của ta là phân phối Gauss một chiều và hỗn hợp hai phân phối Gauss. Ta khởi đầu bằng ba hàm phụ trợ nhỏ: `log_components` và `log_mix` tính ổn định logarit mật độ của hỗn hợp Gauss bằng cách đặt số hạng lớn nhất làm nhân tử chung để vùng đuôi xa không bị tràn dưới số học (:numref:`subsec_mdl-stable-softmax`), còn `kl` tính phân kỳ KL giữa hai mật độ trên lưới theo đơn vị nat.

<!--en:dce25bcd-->
## Hàm điểm và phân kỳ Fisher

<!--en:c442c349-->
### Hàm điểm

<!--en:c7d0ebac-->
Tại mọi điểm trong không gian, hàm điểm trả lời một câu hỏi hình học đơn giản: hàm mật độ tăng lên theo hướng nào và dốc đến mức nào? Một cách hình thức, đối với phân phối $P$ có mật độ khả vi $p$, **hàm điểm** là gradient của logarit mật độ *lấy theo điểm dữ liệu*:

<!--en:1d394a27-->
Cần cẩn thận tránh nhầm lẫn khái niệm này với thống kê cổ điển, nơi thuật ngữ "hàm điểm" dùng để chỉ gradient của hàm logarit hợp lý lấy theo *tham số* (:numref:`sec_mdl-maximum_likelihood`); ở đây ta lấy đạo hàm theo $\mathbf{x}$. Với phân phối Gauss một chiều $\mathcal{N}(\mu, \sigma^2)$, hàm điểm đơn giản là

<!--en:1573d98d-->
đóng vai trò như một lò xo kéo $x$ quay về tâm trung bình $\mu$ với độ cứng $1/\sigma^2$. Đối với phân phối hỗn hợp $p = \sum_k w_k\, p_k$, áp dụng quy tắc dây chuyền cho $s(x) = \sum_k r_k(x)\, s_k(x)$, trong đó $r_k(x) = w_k p_k(x) / p(x)$ là xác suất hậu nghiệm – hay *trách nhiệm thành phần* – để điểm $x$ xuất phát từ nhánh thứ $k$. Như vậy mỗi điểm chịu tác dụng của tổ hợp có trọng số các lò xo thành phần. Ở gần bất kỳ đỉnh nào, xác suất hậu nghiệm của đỉnh đó xấp xỉ $1$ nên điểm dữ liệu hầu như chỉ chịu lực kéo từ riêng lò xo của đỉnh ấy; dọc theo thung lũng giữa các đỉnh, các trọng số trách nhiệm chuyển giao mượt mà quyền chi phối từ điểm hút này sang điểm hút kế tiếp như minh họa trong :numref:`fig_mdl-score-field`. Dưới đây ta lập trình trực tiếp công thức này, tính các xác suất hậu nghiệm trong miền logarit để bảo đảm ổn định số.

<!--en:9dfb0f56-->
![Trường hàm điểm của hỗn hợp Gauss hai thành phần. Các mũi tên biểu diễn gradient của logarit mật độ: gần mỗi đỉnh, trường hoạt động như lò xo kéo về tâm của đỉnh đó, còn dọc theo thung lũng giữa hai đỉnh thì các xác suất hậu nghiệm chuyển giao điểm dữ liệu từ điểm hút này sang điểm hút kia. Các đường đồng mức mật độ được vẽ lót bên dưới để tham chiếu.](../img/mdl-it-score-field.svg)

<!--en:dc3df66e-->
Đặc tính làm nên sức mạnh của hàm điểm đối với các mô hình dựa trên năng lượng là nó triệt tiêu mọi hằng số chuẩn hóa. Nếu $q(\mathbf{x}) = \tilde{q}(\mathbf{x}) / Z$, thì

<!--en:b6ee908d-->
bởi $Z$ không phụ thuộc vào $\mathbf{x}$. Ví dụ, mật độ bậc bốn chưa chuẩn hóa $\tilde{q}(x) = e^{-x^4/4}$ có hàm điểm $-x^3$, và ta tính được nó tại mọi điểm mà không bao giờ cần biết $Z \approx 2.56$.

<!--en:da560fc6-->
### Phân kỳ Fisher

<!--en:7986d107-->
Vì hàm điểm làm biến mất $Z$, mọi phép so sánh xây dựng từ hàm điểm đều áp dụng trực tiếp được cho các mô hình chưa chuẩn hóa. Lựa chọn tự nhiên nhất là trung bình bình phương độ lệch giữa hai trường hàm điểm lấy kỳ vọng dưới phân phối dữ liệu, được gọi là **phân kỳ Fisher**:

<!--en:7fd99530-->
Hiển nhiên $D_{\textrm{F}}(P\|Q) \geq 0$, và đây là một phân kỳ thực thụ – chỉ bằng không khi và chỉ khi $P = Q$ (:numref:`sec_mdl-what-is-a-divergence`) – miễn là cả hai hàm mật độ đều dương ngặt trên cùng một miền liên thông. Trên một miền liên thông, hai hàm điểm trùng nhau buộc hiệu $\log p - \log q$ phải là hằng số, và do cả hai mật độ đều có tích phân bằng $1$ nên hằng số ấy bắt buộc bằng không.

<!--en:878951da-->
So sánh hai phân phối Gauss phơi bày một khác biệt quan trọng giữa phân kỳ Fisher và phân kỳ KL. Khi cả hai phân phối có cùng phương sai $\sigma^2$ và hai tâm cách nhau khoảng $\Delta$, hai hàm điểm chênh nhau hằng số $\Delta/\sigma^2$ tại mọi $x$, suy ra

<!--en:66024ad3-->
khi đối chiếu với công thức KL Gauss ở :numref:`sec_mdl-information_theory`. Khi $\sigma = 1$, hai giá trị bằng nhau. Bây giờ hãy co giãn trục tọa độ $x$ lên gấp $2$ lần, làm nhân đôi cả $\Delta$ lẫn $\sigma$: phân kỳ KL giữ nguyên không đổi, trong khi phân kỳ Fisher sụt xuống chỉ còn một phần tư giá trị cũ. Khác với phân kỳ KL vốn không thứ nguyên (đo bằng nat), phân kỳ Fisher mang thứ nguyên $1/x^2$ đúng như bản chất của bình phương hệ số góc. Giá trị số của nó do đó phụ thuộc vào thang đo dữ liệu, nên không thể đem mất mát khớp hàm điểm trên tập dữ liệu này so sánh trực tiếp với tập dữ liệu khác, cũng như không thể diễn giải nó thành ngân sách mã hóa tính theo nat. Bài tập :exref:`ex_mdl-divergences-distances-fisher-stein`a sẽ giải tiếp trường hợp hai phương sai khác nhau.

<!--en:2ed2c400-->
### Trọng số trộn của các đỉnh nằm xa nhau

<!--en:042641f7-->
Kỳ vọng trong :eqref:`eq_mdl-fisher-div-def` lấy trung bình hiệu số hai độ dốc theo phân phối dữ liệu $P$. Khi dữ liệu có nhiều đỉnh tách biệt xa nhau, hai thành tố ấy kết hợp theo cách rất bất lợi. Hãy xét hai phân phối hỗn hợp xây dựng từ cùng hai thành phần Gauss nhưng hoán đổi cặp trọng số trộn cho nhau:

<!--en:295c480a-->
Xét với tư cách phân phối xác suất, hai hỗn hợp này cách nhau rất xa. Một khi hai đỉnh đã tách xa nhau, phân kỳ KL giữa chúng tiệm cận phân kỳ KL giữa hai vector trọng số rời rạc $(0.7, 0.3)$ và $(0.3, 0.7)$, bằng $0.7 \log\tfrac{7}{3} + 0.3 \log\tfrac{3}{7} = 0.339$ nat bất kể khoảng cách $m$ tăng lớn đến đâu.

<!--en:d273abe4-->
Thế nhưng hai hàm điểm của chúng lại hầu như không khác nhau chút nào. Ở gần mỗi đỉnh, trách nhiệm hậu nghiệm của đỉnh đó xấp xỉ $1$ trong *cả hai* hỗn hợp, nên cả hai trường hàm điểm đều co về đúng chiếc lò xo của riêng đỉnh đó. Viết tường minh (như suy ra ở bài tập :exref:`ex_mdl-divergences-distances-score-blindness`b), hàm điểm của $P_w$ có dạng

<!--en:a8f5547d-->
Biểu thức này hành xử như lò xo $-(x + m)$ ở tít bên trái, như lò xo $-(x - m)$ ở tít bên phải và chuyển tiếp giữa hai nhánh quanh điểm $x = c_w/m$. Hãy để ý rằng trọng số trộn $w$ *chỉ* xuất hiện duy nhất qua vị trí của điểm chuyển tiếp đó. Tại $m = 5$, điểm chuyển tiếp nằm ở $x = 0.085$ khi $w = 0.7$ và ở $x = -0.085$ khi $w = 0.3$ – lọt thỏm ngay giữa đáy thung lũng vắng lặng ngăn cách hai đỉnh, nơi hàm mật độ tụt xuống mức $e^{-m^2/2}/\sqrt{2\pi} \approx 1.5 \times 10^{-6}$. Các mẫu dữ liệu hầu như không bao giờ đặt chân tới nơi duy nhất mà hai hàm điểm bất đồng nhau. Ta hãy tính cả hai phân kỳ bằng cầu phương số khi tăng dần $m$; theo dự đoán, phân kỳ KL sẽ neo quanh $0.339$ nat còn phân kỳ Fisher sẽ sụp xuống cỡ $e^{-m^2/2}$.

<!--en:affe2025-->
Đúng như dự kiến, phân kỳ KL ổn định tại $0.339$ nat trong khi phân kỳ Fisher lao dốc hơn bốn bậc độ lớn, từ khoảng $0.1$ tụt xuống xấp xỉ $4 \times 10^{-6}$. Tại $m = 5$, giá trị của nó mang đúng bậc độ lớn $e^{-m^2/2} = e^{-12.5} \approx 4 \times 10^{-6}$ như thung lũng gần như trống rỗng đã báo trước. Một hàm mất mát chỉ xây dựng thuần túy từ hàm điểm không thể nhìn thấy khối lượng xác suất được chia chác thế nào giữa các đỉnh xa nhau. Đó là lý do lúc trước ta phải nhấn mạnh điều kiện miền giá *liên thông*: trên hai miền rời nhau, hai hàm điểm trùng khít vẫn cho phép hiệu $\log p - \log q$ nhận hai hằng số khác nhau trên từng miền. Hệ quả là một mô hình huấn luyện bằng cách cực tiểu hóa phân kỳ Fisher có thể học đúng hoàn hảo vị trí cùng hình dáng của mọi đỉnh mà vẫn đặt chỉ $30\%$ khối lượng vào nơi dữ liệu thực đặt tới $70\%$ :cite:`Wenliang.Kanagawa.2020`.

<!--en:49f4f657-->
May mắn thay, việc cộng thêm nhiễu sẽ lấp đầy thung lũng đó. Nếu cộng nhiễu Gauss độc lập có độ lệch chuẩn bằng $2$ vào cả hai hỗn hợp, phương sai của từng thành phần tăng từ $1$ lên $5$. Hai đỉnh vốn cách nhau mười độ lệch chuẩn nay chỉ còn cách nhau $4.5$ độ lệch chuẩn, nâng mật độ dưới đáy thung lũng từ $1.5 \times 10^{-6}$ vọt lên khoảng $0.015$. Giờ đây các mẫu dữ liệu thực sự ghé thăm vùng không gian nơi hai hàm điểm khác biệt (Bài tập :exref:`ex_mdl-divergences-distances-score-blindness`c định lượng mức cải thiện này). Đây là lý do cốt yếu khiến các mô hình khuếch tán làm nhiễu dữ liệu qua nhiều thang biên độ trước khi khớp hàm điểm; :numref:`sec_diffusion-denoising` sẽ đo trực tiếp điểm mù này trên các mạng nơ-ron đã huấn luyện.

<!--en:bff47777-->
## Đồng nhất thức Stein

<!--en:368973b1-->
Phân kỳ Fisher còn vấp phải một trở ngại thứ hai cấp bách hơn cả điểm mù trọng số đỉnh: công thức của nó chứa $s_P$ là hàm điểm của phân phối dữ liệu, trong khi ta chỉ quan sát được dữ liệu dưới dạng các mẫu rời rạc. Một tập điểm hữu hạn không hề có hệ số góc. Để thấy rõ nơi $s_P$ tham gia, hãy khai triển bình phương trong không gian một chiều:

<!--en:b9f2fff3-->
Số hạng thứ ba là kỳ vọng trên dữ liệu của một hàm do mô hình cung cấp hoàn toàn, nên ước lượng trực tiếp được từ tập mẫu. Số hạng thứ nhất không hề phụ thuộc vào $Q$, nên chỉ là hằng số vô hại khi khớp hoặc xếp hạng các mô hình. Mọi rắc rối dồn cả vào số hạng chéo ở giữa, nơi hàm điểm dữ liệu chưa biết nhân với hàm điểm mô hình. Thật kỳ diệu, một đồng nhất thức duy nhất mà mọi mật độ trơn đều thỏa mãn sẽ khử sạch số hạng chéo đó. Dưới đây ta phát biểu và chứng minh đồng nhất thức cho mật độ một chiều, rồi vận dụng nó hai lần: lần đầu áp dụng lên phân phối dữ liệu để khử số hạng chéo, và lần sau áp dụng lên phân phối mô hình để kiểm định xem tập mẫu có xuất phát từ $Q$ hay không.

<!--en:a09f87b1-->
**Mệnh đề (đồng nhất thức Stein).** *Giả sử $p > 0$ là hàm mật độ khả vi trên $\mathbb{R}$ có hàm điểm $s = (\log p)'$, và hàm $g$ khả vi thỏa mãn $g(x)\, p(x) \to 0$ khi $x \to \pm\infty$, $\mathbb{E}_p|g'| < \infty$ cùng $\mathbb{E}_p|g\, s| < \infty$. Khi đó*

<!--en:6c7530d9-->
**Chứng minh.** Theo định nghĩa $s = p'/p$ nên $p' = s\, p$. Lấy tích phân từng phần (:numref:`subsec_mdl-integration-by-parts`) cho ta

<!--en:dc2395f0-->
trong đó số hạng thế cận ở hai đầu triệt tiêu và cả hai tích phân đều hội tụ nhờ các giả thiết đặt trên $g$. $\blacksquare$

<!--en:d294f4e4-->
Đối với phân phối chuẩn tắc, $s(x) = -x$ nên đồng nhất thức Stein có dạng $\mathbb{E}[g'(X)] = \mathbb{E}[X g(X)]$. Chẳng hạn đặt $g(x) = x$ lập tức cho $\mathbb{E}[X^2] = 1$. Trường hợp riêng Gauss này là bổ đề Stein :cite:`Stein.1981`, còn dạng tổng quát thuộc về :cite:`Stein.1986`. Sức mạnh của đồng nhất thức nằm ở chỗ nó chuyển tri thức về độ dốc thành một phương trình chỉ gồm các kỳ vọng, mà kỳ vọng lại chính là thứ ước lượng được dễ dàng từ mẫu.

<!--en:22b6e53e-->
### Khớp hàm điểm

<!--en:918639eb-->
Giả sử phân phối dữ liệu $P$ có hàm mật độ trơn dù ta chỉ nhìn thấy các mẫu rút từ nó. Áp dụng đồng nhất thức Stein cho $P$ (với $s = s_P$) và chọn hàm điểm của mô hình làm hàm kiểm thử ($g = s_Q$) cho ta $\mathbb{E}_P[s_Q' + s_Q\, s_P] = 0$. Nhờ vậy số hạng chéo trong :eqref:`eq_mdl-fisher-expanded` biến thành $-\mathbb{E}_P[s_Q']$, làm biến mất hoàn toàn $s_P$:

<!--en:3aa239e1-->
Phép tích phân từng phần đã chuyển toán tử đạo hàm khỏi dữ liệu – vốn không có đạo hàm – sang phía mô hình. Vì số hạng đuôi $\tfrac{1}{2}\mathbb{E}_P[s_P^2]$ giống hệt nhau cho mọi mô hình, cực tiểu hóa phân kỳ Fisher hoàn toàn tương đương với cực tiểu hóa kỳ vọng thứ nhất: một trung bình trên các điểm dữ liệu của những đại lượng do bản thân mô hình tự tính ra, không cần tới $Z$ cũng chẳng cần $s_P$. Quy trình này được gọi là *khớp hàm điểm* (score matching); :citet:`Hyvarinen.2005` đã đề xuất phương pháp để khớp các mô hình chưa chuẩn hóa và minh họa trên các mảnh ảnh tự nhiên.

<!--en:1617dc64-->
Mật độ bậc bốn chưa chuẩn hóa ở :numref:`sec_mdl-fisher-divergence` cho thấy phương pháp vận hành gọn gàng đến mức nào trong thực tế. Đưa tham số tỷ lệ $\theta > 0$ vào $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$, ta có $s_Q(x) = -\theta x^3$ và $s_Q'(x) = -3\theta x^2$. Ký hiệu gạch ngang trên đầu cho trung bình mẫu trên tập dữ liệu, phần phụ thuộc mô hình của :eqref:`eq_mdl-score-matching-line` được ước lượng bằng một tam thức bậc hai đơn giản theo $\theta$:

<!--en:43290b1d-->
Chỉ cần hai mômen mẫu đã khớp xong tham số mà không bao giờ phải tính tích phân hàm $e^{-\theta x^4/4}$. Ước lượng hợp lý cực đại đòi hỏi biết $Z(\theta)$ và dẫn tới một công thức ước lượng khác (Bài tập :exref:`ex_mdl-scores-unnormalized-quartic`), dù riêng với mô hình Gauss thì hai bộ ước lượng trùng khít nhau (Bài tập :exref:`ex_mdl-scores-gaussian-score-matching`).

<!--en:bbe7e83e-->
Trong một chiều, $s_Q'$ chỉ là một đạo hàm bổ sung duy nhất. Thế nhưng trong $\mathbb{R}^n$, nó trở thành vết của ma trận Jacobi – tức tổng của $n$ đạo hàm bậc hai trên từng tọa độ – biến một lượt lan truyền ngược duy nhất dùng tính hàm điểm thành tới $n$ lượt lan truyền ngược, quá đắt đỏ đối với dữ liệu ảnh. :numref:`sec_mdl-score-matching` mở rộng khớp hàm điểm sang $\mathbb{R}^n$, chỉ ra cách cộng thêm nhiễu vào dữ liệu để tránh hoàn toàn việc tính các đạo hàm bậc hai này, và suy ra hàm mất mát huấn luyện của mô hình khuếch tán từ kết quả đó.

<!--en:614d41d7-->
### Phép kiểm định cho tập mẫu

<!--en:ce40aaaa-->
Đồng nhất thức Stein cũng vận hành theo chiều ngược lại: kiểm định xem một tập mẫu cho trước có được rút từ mô hình $Q$ hay không. Khi áp dụng lên chính mô hình, đồng nhất thức khẳng định rằng với mọi hàm kiểm thử hợp lệ $g$, đại lượng $g' + g\, s_Q$ luôn có kỳ vọng bằng không dưới phân phối $Q$. Toán tử tuyến tính ánh xạ $g$ sang $g' + g\, s_Q$ được gọi là *toán tử Stein* của $Q$. Nếu trung bình mẫu của $g' + g\, s_Q$ lệch xa khỏi số không ứng với một hàm $g$ nào đó, ta thu được bằng chứng cho thấy tập mẫu không sinh ra từ $Q$. Hãy lưu ý những gì phép kiểm tra này cần: chỉ duy nhất hàm điểm của mô hình tính tại các điểm mẫu, không cần hằng số chuẩn hóa $Z$ và cũng không cần rút bất kỳ mẫu nào từ mô hình.

<!--en:081a9594-->
Một hàm kiểm thử đơn lẻ bắt lỗi được đến đâu? Chọn mô hình chuẩn là $Q = \mathcal{N}(0, 1)$ có hàm điểm $-x$, nên toán tử Stein biến $g$ thành $g'(x) - x\, g(x)$. Chọn $g(x) = 1$ cho $-x$ giúp kiểm tra trung bình mẫu; chọn $g(x) = x$ cho $1 - x^2$ giúp kiểm tra mômen bậc hai so với mức $1$. Để làm lựa chọn thứ ba không gắn trực tiếp với mômen đa thức đơn giản, ta thử thêm $g(x) = \sin x$. Dưới đây ta rút $200{,}000$ điểm từ ba nguồn: đúng mô hình chuẩn $\mathcal{N}(0, 1)$, phân phối bị lệch tâm $\mathcal{N}(0.5, 1)$ và phân phối bị giãn rộng $\mathcal{N}(0, 4)$, rồi in trung bình từng hàm kiểm định kèm sai số chuẩn. Chỉ nhẩm riêng từ hai mômen đầu, ta đã kỳ vọng nhận kết quả $-0.5$ và $1 - 1.25 = -0.25$ trên mẫu lệch tâm, cùng $0$ và $1 - 4 = -3$ trên mẫu giãn rộng.

<!--en:a620ead4-->
Trên tập mẫu rút từ đúng mô hình chuẩn, mọi trung bình đều nằm cách số không không quá một hai lần sai số chuẩn. Cả ba hàm kiểm thử đều dễ dàng phát hiện mẫu lệch tâm, lần lượt báo cáo khoảng $-0.50$, $-0.25$ và $-0.15$. Thế nhưng mẫu giãn rộng lại kể một câu chuyện khác hẳn: vì kỳ vọng của nó vẫn bằng không, hàm kiểm thử $g = 1$ báo cáo giá trị sát số không (trong vòng một phần trăm), bỏ lọt hoàn toàn sai lệch phương sai gấp tới bốn lần. Chỉ có $g(x) = x$ (quanh $-3$) và $g(x) = \sin x$ (quanh $-0.4$) phất cờ báo động sự sai khác. Mỗi hàm kiểm thử đơn lẻ chỉ thăm dò đúng một khía cạnh của tập mẫu, và một phân phối sai hoàn toàn có thể trùng khớp với mô hình trên khía cạnh riêng lẻ đó.

<!--en:ac982d5e-->
Để hiểu rõ vì sao $g = 1$ bắt được lỗi dịch tâm nhưng lại bỏ lọt lỗi phương sai, hãy lưu ý rằng mọi phân phối dữ liệu trơn $P$ đều thỏa mãn đồng nhất thức Stein của riêng nó là $\mathbb{E}_P[g'] = -\mathbb{E}_P[g\, s_P]$. Thay đẳng thức này vào kỳ vọng Stein của mô hình cho ta

<!--en:191998b9-->
Như vậy trung bình kiểm định đơn giản là hiệu số giữa hai hàm điểm với trọng số là hàm kiểm thử $g$. Trên mẫu lệch tâm, hiệu hàm điểm bằng hằng số $-x + (x - 0.5) = -0.5$ nên hàm hằng $g = 1$ tóm gọn trọn vẹn. Ngược lại trên mẫu giãn rộng, hiệu hàm điểm bằng $-x + x/4 = -\tfrac{3}{4}x$ – một hàm lẻ có tích phân nhân với mọi mật độ đối xứng chẵn đều bằng không khi đặt trọng số chẵn $g = 1$. Không một hàm kiểm thử đơn lẻ nào có thể tương quan khác không với mọi hiệu hàm điểm khả dĩ.

<!--en:1e159305-->
## Độ lệch Stein hạt nhân

<!--en:c89a8cd4-->
Vì một hàm kiểm thử đơn lẻ chỉ kiểm tra được một thuộc tính, chúng ta làm giống hệt cách :numref:`sec_mdl-ipm-mmd` đã thực hiện cho độ lệch trung bình cực đại (MMD): kiểm tra đồng thời trên toàn bộ một họ hàm – cụ thể là mọi hàm nằm trong hình cầu đơn vị của không gian đặc trưng hạt nhân tái tạo – rồi lấy mức vi phạm lớn nhất. Đáng chú ý là supremum lấy trên vô số hàm kiểm thử này một lần nữa lại rút gọn về công thức dạng đóng chỉ gồm các phép tính hàm hạt nhân trên từng cặp điểm dữ liệu.

<!--en:a463be8a-->
Ký hiệu $\mathcal{A}_Q$ cho toán tử Stein của mô hình $Q$, định nghĩa bởi $(\mathcal{A}_Q g)(x) = g'(x) + s_Q(x)\, g(x)$. Đồng nhất thức Stein khẳng định $\mathbb{E}_Q[\mathcal{A}_Q g] = 0$, nên ta đo mức độ dữ liệu $P$ vi phạm đồng nhất thức của mô hình bằng đại lượng $\sup_g \mathbb{E}_P[\mathcal{A}_Q g]$.

<!--en:6511f9b5-->
Xét các hàm kiểm thử có dạng $g(x) = \langle \mathbf{w}, \boldsymbol{\varphi}(x) \rangle$ với ánh xạ đặc trưng $\boldsymbol{\varphi}$ và $\|\mathbf{w}\| \leq 1$. Nhờ tính tuyến tính, toán tử Stein tác động trực tiếp lên vector đặc trưng: $(\mathcal{A}_Q g)(x) = \langle \mathbf{w}, \boldsymbol{\psi}(x) \rangle$, trong đó $\boldsymbol{\psi} = \boldsymbol{\varphi}' + s_Q\, \boldsymbol{\varphi}$. Theo bất đẳng thức Cauchy–Schwarz, supremum của $\langle \mathbf{w}, \mathbb{E}_P[\boldsymbol{\psi}] \rangle$ trên hình cầu đơn vị đơn giản bằng chuẩn $\big\| \mathbb{E}_P[\boldsymbol{\psi}] \big\|$. Bình phương chuẩn này cho $\mathbb{E}\langle \boldsymbol{\psi}(x), \boldsymbol{\psi}(x') \rangle$ ứng với hai mẫu rút độc lập $x, x' \sim P$. Khai triển tích vô hướng sinh ra bốn số hạng, mỗi số hạng đều biểu diễn được qua hàm hạt nhân $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ cùng các đạo hàm riêng của nó:

<!--en:ce6796b7-->
Gom bốn số hạng này lại cùng các trọng số hàm điểm sẽ định nghĩa **hàm hạt nhân Stein** của $Q$:

<!--en:331c1efb-->
Bình phương **độ lệch Stein hạt nhân** (KSD) khi đó là kỳ vọng của hàm hạt nhân Stein trên hai lần rút độc lập từ phân phối dữ liệu:

<!--en:5ff25df0-->
Vì kỳ vọng này chỉ lấy theo phân phối $P$, một tập mẫu $x_1, \ldots, x_N$ rút từ $P$ cho ngay ước lượng không chệch

<!--en:188f3662-->
tức cùng dạng trung bình cặp ngoài đường chéo đã dùng cho MMD. Trong thống kê học, một trung bình lấy trên các bộ chỉ số phân biệt có dạng này được gọi là thống kê U, đó là lý do đặt tên hàm `ksd2_ustat` dưới đây.

<!--en:c96d0938-->
Để hiểu rõ bản chất đại lượng mà KSD đo lường, hãy áp dụng :eqref:`eq_mdl-stein-score-diff` cho từng tọa độ của $\boldsymbol{\varphi}$. Phép thay này cho $\mathbb{E}_P[\boldsymbol{\psi}] = \mathbb{E}_P[(s_Q - s_P)\, \boldsymbol{\varphi}]$, và lấy bình phương chuẩn thu được

<!--en:3d84ef59-->
Như vậy KSD là người anh em làm trơn bằng hàm hạt nhân của phân kỳ Fisher $D_{\textrm{F}}(P\|Q)$: thay vì bình phương độ lệch hàm điểm tại từng điểm riêng rẽ, nó nhân chéo độ lệch hàm điểm giữa các cặp điểm dữ liệu có đánh trọng số bởi $k(x, x')$. Đáng tiếc là cấu trúc đó khiến KSD thừa hưởng nguyên vẹn điểm mù trọng số đỉnh, thậm chí còn làm trầm trọng hơn. Trên hai phân phối hỗn hợp tách rời ở :numref:`sec_mdl-fisher-divergence`, giờ đây *cả hai* điểm trong cặp đều phải rơi lọt vào thung lũng trống rỗng nơi hai hàm điểm khác nhau, nên $\mathrm{KSD}^2$ suy giảm cỡ $e^{-m^2}$ – tức bình phương tốc độ tắt dần của phân kỳ Fisher (Bài tập :exref:`ex_mdl-divergences-distances-score-blindness`e).

<!--en:34dee076-->
Khi biết trước cả hai hàm điểm, :eqref:`eq_mdl-ksd-score-diff` cho phép ta tính trước giá trị quần thể chính xác. Chọn dữ liệu là $P = \mathcal{N}(0, 1)$ và kiểm định đối chiếu với ba mô hình ứng viên. Đối với mô hình đúng $\mathcal{N}(0, 1)$, hiệu hàm điểm triệt tiêu nên $\mathrm{KSD}^2 = 0$. Đối với mô hình lệch tâm $\mathcal{N}(1, 1)$, hiệu hàm điểm đồng nhất bằng $-(x - 1) - (-x) = 1$ ở khắp nơi, nên $\mathrm{KSD}^2 = \mathbb{E}[k(X, X')]$. Với hàm hạt nhân RBF $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ có thang độ dài $\ell$, đây chính là tích phân Gauss từng gặp ở :numref:`sec_mdl-ipm-mmd`: vì $X - X' \sim \mathcal{N}(0, 2)$ nên kỳ vọng bằng $(1 + 2/\ell^2)^{-1/2}$, tại $\ell = 1$ cho $\mathrm{KSD}^2 = 1/\sqrt{3} \approx 0.577$.

<!--en:f2600f95-->
Ứng viên thứ ba là mật độ bậc bốn chưa chuẩn hóa $\tilde{q}(x) = e^{-x^4/4}$ từ :numref:`sec_mdl-fisher-divergence` mà ta không bao giờ cần tính hằng số chuẩn hóa. Hàm điểm của nó bằng $-x^3$ nên độ lệch hàm điểm là $x - x^3$; tích phân bội hai tương ứng trong :eqref:`eq_mdl-ksd-score-diff` không có nghiệm sơ cấp dạng đóng, nên hàm `ksd2_population` dưới đây tính bằng cầu phương số trên lưới (ta chỉ làm được bước đối chiếu này vì biết trước mật độ dữ liệu thực của bài toán tổng hợp).

<!--en:b5a7cbf1-->
Đối với hàm hạt nhân RBF một chiều, các đạo hàm trong :eqref:`eq_mdl-stein-kernel` lần lượt là $\partial_{x'} k = \frac{x - x'}{\ell^2}\, k$, $\partial_x k = -\frac{x - x'}{\ell^2}\, k$ và $\partial_x \partial_{x'} k = \big(\frac{1}{\ell^2} - \frac{(x - x')^2}{\ell^4}\big)\, k$. Trong đoạn mã dưới đây, `dk_dy` là đạo hàm theo đối số thứ hai còn `kappa` lưu ma trận các giá trị $k_Q(x_i, x_j)$. Ta kiểm định cùng một tập mẫu duy nhất gồm $2{,}000$ điểm rút từ $\mathcal{N}(0, 1)$ đối với cả ba mô hình, chỉ truyền vào `ksd2_ustat` đúng hàm tính điểm của từng mô hình.

<!--en:a1b6bdd1-->
Khi đối chiếu với mô hình đúng, ước lượng rơi sát số không trong phạm vi vài phần nghìn (thậm chí có thể hơi âm nhẹ như mọi ước lượng không chệch của số không). Khi đối chiếu với mô hình lệch tâm, kết quả nằm sát giá trị dự đoán $1/\sqrt{3} \approx 0.58$, thường chỉ xê dịch trong khoảng $0.1$. Khi đối chiếu với mật độ bậc bốn, ước lượng đạt vài phần mười, tách biệt rõ rệt khỏi số không. Ở trường hợp cuối này giá trị quần thể là $0.32$, dù một tập mẫu đơn lẻ dễ lệch đi cỡ $0.1$ trở lên bởi hàm điểm bậc ba $-x^3$ tăng rất nhanh ở vùng đuôi, khiến vài điểm cực đoan có thể chi phối trung bình mẫu.

<!--en:2c6f510f-->
Hãy để ý rằng xuyên suốt cả ba phép kiểm định, duy chỉ có hàm tính điểm là thay đổi. Tập mẫu dữ liệu giữ cố định, ta chưa từng lấy mẫu từ bất kỳ mô hình nào, và hằng số chuẩn hóa $Z \approx 2.56$ của mật độ bậc bốn không hề xuất hiện ở bất cứ đâu trong mã nguồn.

<!--en:5ecc251f-->
Khi dùng hàm hạt nhân RBF, giá trị quần thể bằng không hoàn toàn đáng tin cậy: với các mật độ dữ liệu trơn dưới những điều kiện chính quy nhẹ trên hàm điểm, $\mathrm{KSD}^2(P, Q) = 0$ khi và chỉ khi $P = Q$ :cite:`Liu.Lee.Jordan.2016,Chwialkowski.Strathmann.Gretton.2016`. Dù vậy, ví dụ hai phân phối hỗn hợp của ta vẫn là lời nhắc nhở hữu ích: "khác không về mặt lý thuyết" không ngăn cản giá trị thực tế tụt xuống cực kỳ nhỏ trên những phân phối cách nhau rất xa.

<!--en:b6703a37-->
Mở rộng KSD sang không gian $\mathbb{R}^n$ chỉ thay đổi ký hiệu: hàm kiểm thử $g$ trở thành trường vector, toán tử Stein trở thành $s_Q^\top g + \nabla \cdot g$, các phép nhân vô hướng trong :eqref:`eq_mdl-stein-kernel` đổi thành tích vô hướng vector và số hạng cuối trở thành $\sum_i \partial_{x_i} \partial_{x'_i} k$. Trong thực hành, KSD đóng vai trò phép kiểm định mức độ khớp cho các mô hình chưa chuẩn hóa và công cụ chẩn đoán hội tụ cho các bộ lấy mẫu MCMC. Tác động toán tử Stein trực tiếp lên chính hàm hạt nhân còn sinh ra một hướng cập nhật tất định đẩy đám mây hạt tiến dần về $Q$ – thuật toán được gọi là hạ gradient biến phân Stein :cite:`Liu.Wang.2016`. Không có hàm mục tiêu huấn luyện nào trong cuốn sách này sử dụng trực tiếp KSD.

<!--en:5598e5d6-->
## Hàm mục tiêu huấn luyện và phân kỳ tương ứng

<!--en:0e658cf2-->
Qua hai mục trước, chúng ta đã xây dựng ba họ so sánh phân phối lớn, và mục này vừa bổ sung thêm hai phép so sánh dựa trên hàm điểm. :numref:`fig_mdl-divergence-taxonomy` vẽ bản đồ phân loại ba họ chính cùng các phân kỳ giao thoa giữa chúng. Sơ đồ không đưa vào phân kỳ Fisher vốn nằm ngoài cả ba họ, cũng như KSD: dù KSD mang hình thức của một metric xác suất tích phân (supremum trên lớp hàm kiểm thử), nhưng lớp hàm kiểm thử của nó phụ thuộc vào hàm điểm của mô hình nên thay đổi theo $Q$.

<!--en:4a9da3c7-->
![Ba họ tỷ số mật độ, hàm kiểm thử và vận chuyển cùng các thành viên chung giữa chúng. Họ phân kỳ f lấy trung bình một hàm lồi của tỷ số mật độ, họ metric xác suất tích phân cực đại hóa hiệu kỳ vọng trên một lớp hàm kiểm thử, còn khoảng cách vận chuyển tối ưu đo chi phí nhỏ nhất để di chuyển khối lượng. Khoảng cách biến thiên toàn phần thuộc hai họ đầu và Wasserstein-1 thuộc hai họ sau. (Biến thiên toàn phần đồng thời cũng là chi phí vận chuyển tính giá 1 cho việc dịch chuyển khối lượng đi bất kỳ khoảng cách khác không nào, được lược khỏi sơ đồ cho thoáng.) Các tên đóng khung là metric; JS và bình phương phân kỳ Hellinger $d_{\mathrm{H}}^2$ là bình phương của các metric.](../img/mdl-it-divergence-taxonomy.svg)

<!--en:e829a530-->
:numref:`tab_mdl-divergence-objectives` hệ thống hóa các hàm mục tiêu huấn luyện đặt nền tảng trên những phép so sánh này. Ứng với mỗi hàm mục tiêu, bảng liệt kê những gì phương pháp đòi hỏi từ mô hình và dữ liệu, đi kèm phân kỳ mà nó cực tiểu hóa ở giới hạn kỳ vọng chính xác lý tưởng cùng một critic tối ưu đối với các hàm mục tiêu đối kháng (mạng phụ trợ được huấn luyện để phân biệt mẫu thật với mẫu sinh trong :numref:`sec_mdl-f-gan-dual`). Cột thứ tư quay lại bài toán kiểm tra chẩn đoán đã mở đầu :numref:`sec_mdl-divergences-distances`: dữ liệu tập trung tại một điểm duy nhất $P = \delta_0$ còn mẫu mô hình tập trung tại $Q = \delta_d$ cách đó một khoảng $d$. Bất kỳ phép so sánh nào giữ giá trị không đổi khi $d$ thay đổi đều bỏ mặc mô hình không có chút gradient nào chỉ đường về phía dữ liệu.

<!--en:bd444773-->
:Các hàm mục tiêu huấn luyện sắp xếp theo yêu cầu đầu vào, cùng phân kỳ mà chúng cực tiểu hóa khi các trung bình chính xác và critic đạt tối ưu. Cột hai khối lượng điểm ghi giá trị so sánh giữa $\delta_0$ và $\delta_d$ khi $d \neq 0$; các ký hiệu $f(0)$ và $f'(\infty)$ là giới hạn của $f(u)$ tại $0$ và của $f(u)/u$ tại vô cực, còn dòng MMD sử dụng hàm hạt nhân RBF có thang độ dài $\ell$.

<!--en:c72b02d4-->
| Những gì hàm mục tiêu cần | Hàm mục tiêu | Phân kỳ | Hai khối lượng điểm cách nhau khoảng $d$ | Trình bày tại |

<!--en:3ea906a1-->
| mật độ mô hình tại các điểm dữ liệu | hợp lý cực đại (mô hình tự hồi quy, dòng chuẩn hóa) | KL thuận | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |

<!--en:fd75d82f-->
| mẫu của cả hai, thông qua critic | GAN nguyên bản | Jensen–Shannon | $\log 2$, hằng số | :numref:`sec_mdl-f-gan-dual` |

<!--en:4dfeef84-->
| mẫu của cả hai, thông qua critic | f-GAN | phân kỳ $D_f$ đã chọn | $f(0) + f'(\infty)$, hằng số | :numref:`sec_mdl-f-gan-dual` |

<!--en:80bec6d6-->
| mẫu của cả hai, không cần critic với hàm hạt nhân cố định | khớp mômen, kiểm định hai mẫu | MMD | $\textrm{MMD}^2 = 2 - 2e^{-d^2/(2\ell^2)}$, phẳng dần ngoài vài lần $\ell$ | :numref:`sec_mdl-ipm-mmd` |

<!--en:0133a7ce-->
| mẫu của cả hai, một critic 1-Lipschitz | WGAN | $W_1$ | $d$ | :numref:`sec_mdl-optimal-transport` |

<!--en:3fa382fe-->
| mẫu mô hình, mật độ mô hình tại đó, mật độ đích chưa chuẩn hóa | suy luận biến phân, hậu nghiệm VAE | KL nghịch | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |

<!--en:2f9d9a1f-->
| hàm điểm mô hình, mẫu dữ liệu | khớp hàm điểm, mô hình khuếch tán | Fisher | không xác định (khối lượng điểm không có hàm điểm) | :numref:`sec_mdl-fisher-divergence` |

<!--en:dec8c23b-->
| hàm điểm mô hình, mẫu dữ liệu | kiểm định mức độ khớp, đánh giá bộ lấy mẫu | KSD | không xác định (khối lượng điểm không có hàm điểm) | :numref:`sec_mdl-ksd` |

<!--en:d8ebabde-->
Đọc từ trên xuống dưới, bảng này đóng vai trò cẩm nang quyết định thực hành bởi các hàng được sắp xếp theo đúng những gì mô hình cung cấp được. Bất cứ khi nào bạn tính được mật độ chuẩn hóa của mô hình và mật độ đó dương tại mọi nơi dữ liệu có thể xuất hiện, hãy huấn luyện bằng hợp lý cực đại: phân kỳ KL thuận chỉ cần mẫu dữ liệu, cho ước lượng mẫu không chệch và phạt nặng việc bỏ sót bất kỳ đỉnh dữ liệu nào. Khi mô hình chỉ có khả năng sinh mẫu, bạn có ba phương án. Huấn luyện một mạng critic học được như trong GAN (:numref:`sec_basic_gan`) là lựa chọn tiêu chuẩn cho các mô hình chỉ sinh mẫu trên dữ liệu phức tạp như ảnh – nơi ta không biết trước đặc trưng nào giúp phân biệt mẫu thật với mẫu giả. Ngày nay nhóm này chủ yếu gặp ở các bộ sinh một bước chưng cất từ mô hình khuếch tán và các bộ giải mã của bộ tự mã hóa tiềm ẩn. Nhược điểm của critic học được là phân kỳ ước lượng mang độ chệch âm và bị bẹt phẳng khi mô hình nằm xa dữ liệu (:numref:`sec_mdl-f-gan-dual`). Một critic 1-Lipschitz tối ưu không gặp vùng bẹt phẳng đó vì $W_1$ giữ hệ số góc không đổi ở mọi khoảng cách. Tuy nhiên các critic thực tế sau huấn luyện không nhất thiết hành xử giống bản tối ưu lý thuyết: trong thí nghiệm ở :numref:`subsec_gan_objectives_separated_start`, một critic logistic đã huấn luyện vẫn giữ độ dốc khác không tại các mẫu sinh ở xa, trong khi một critic $W_1$ bị ép gần độ dốc đơn vị bằng số hạng phạt gradient hai phía thông dụng lại đẩy bộ sinh đi tới dữ liệu rồi vọt lố qua bên kia. Dùng một hàm hạt nhân cố định giúp tránh hoàn toàn việc huấn luyện mạng thứ hai và đạt sai số ước lượng cỡ $O(N^{-1/2})$ ở mọi số chiều (:numref:`sec_mdl-ipm-mmd`), rất lý tưởng cho kiểm định hai mẫu và chấm điểm chất lượng mẫu. Phương pháp này thường được đặt trên các đặc trưng đã học, bởi MMD của hàm hạt nhân cố định yếu dần khi số chiều dữ liệu thô tăng cao và gradient của nó tiêu biến khi vượt quá vài thang độ dài.

<!--en:e753139e-->
Ba hàng cuối cùng bao quát những bài toán không biết hằng số chuẩn hóa. Khi mật độ *mục tiêu* chưa chuẩn hóa còn *mô hình* cung cấp được cả mẫu lẫn mật độ dễ tính (như trong suy luận biến phân), phân kỳ KL nghịch áp dụng được trực tiếp, đi kèm nguy cơ suy sụp vào một đỉnh đơn lẻ. Khi bản thân mô hình chỉ được biết thông qua hàm điểm, phân kỳ Fisher (qua khớp hàm điểm) là lựa chọn tự nhiên, miễn là ta cộng nhiễu trải trên nhiều thang đo để không đánh mất tỷ trọng các đỉnh ở xa – đúng như cách các mô hình khuếch tán vận hành (:numref:`sec_diffusion-denoising`).

<!--en:1b972753-->
Bảng tổng hợp trên cho biết mỗi hàm mục tiêu nhắm tới *phép so sánh nào*, nhưng chưa nói lên mức độ tin cậy khi ước lượng phép so sánh ấy từ tập dữ liệu hữu hạn. Mọi bộ ước lượng dựa trên mẫu ở ba mục vừa qua (cận critic, $\textrm{MMD}^2$ và $\mathrm{KSD}^2$) đều chịu sai số ước lượng, chưa kể cận critic còn bị chệch thấp xuống dưới. Hai mục kế tiếp chuyển hướng từ so sánh hai phân phối sang đo mức độ phụ thuộc giữa hai biến ngẫu nhiên: :numref:`sec_mdl-mutual-information` dùng phân kỳ KL định nghĩa lượng thông tin biến này tiết lộ về biến kia, còn :numref:`sec_mdl-mi-estimation` đặt câu hỏi một tập mẫu gồm $n$ cặp thực chất chứng nhận được tối đa bao nhiêu sự phụ thuộc.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:87f9b38d-->
Ngay cả khi hằng số chuẩn hóa của mô hình bất khả tính, chúng ta vẫn so sánh được mô hình với dữ liệu thông qua hàm điểm – gradient của logarit mật độ theo biến đầu vào – bởi hằng số chuẩn hóa tự biến mất sau phép lấy đạo hàm. Phân kỳ Fisher lấy trung bình bình phương độ lệch giữa hàm điểm dữ liệu và hàm điểm mô hình, rồi đồng nhất thức Stein khử bỏ hàm điểm dữ liệu chưa biết chỉ bằng một bước tích phân từng phần để dẫn tới phương pháp khớp hàm điểm. Tuy nhiên, vì hàm điểm thuần túy mang tính cục bộ nên nó không thể nhìn thấy tỷ lệ phân chia khối lượng xác suất giữa các đỉnh nằm xa nhau: với hai hỗn hợp có đỉnh cách nhau mười độ lệch chuẩn, phân kỳ Fisher sụp xuống mức $4 \times 10^{-6}$ trong khi phân kỳ KL vẫn giữ nguyên $0.339$ nat. Áp dụng ngược đồng nhất thức Stein lên phía mô hình cho ta độ lệch Stein hạt nhân, cho phép kiểm định chất lượng tập mẫu chỉ dựa vào hàm điểm của mô hình. Sau cùng, việc chọn đúng hàm mục tiêu huấn luyện luôn do chính năng lực cung cấp của mô hình quyết định: một mật độ đã chuẩn hóa, khả năng sinh mẫu hay một trường hàm điểm.

<!--en:2294243a-->
## Bài tập

<!--en:78cbd4ce-->
1. **Phân kỳ Fisher và các mômen Stein.** Nhắc lại rằng hàm điểm của $\mathcal{N}(\mu, \sigma^2)$ bằng $-(x - \mu)/\sigma^2$.
    1. Hãy tính phân kỳ Fisher :eqref:`eq_mdl-fisher-div-def` giữa $\mathcal{N}(\mu_1, \sigma_1^2)$ và $\mathcal{N}(\mu_2, \sigma_2^2)$ dưới dạng đóng, và kiểm tra rằng biểu thức rút gọn về $(\mu_1 - \mu_2)^2 / (2\sigma^4)$ khi hai phương sai bằng nhau. Phân kỳ Fisher có tính đối xứng không?
    1. Hãy áp dụng đồng nhất thức Stein :eqref:`eq_mdl-stein-identity` của phân phối $\mathcal{N}(0, 1)$ cho hàm kiểm thử $g(x) = x^k$ để suy ra hệ thức truy hồi $\mathbb{E}[X^{k+1}] = k\, \mathbb{E}[X^{k-1}]$, rồi dùng nó tính $\mathbb{E}[X^4]$ và $\mathbb{E}[X^6]$. Lựa chọn $g(x) = 1$ cho kết quả gì trên mọi hàm mật độ thỏa mãn điều kiện của đồng nhất thức?
    1. Giả sử phân phối $P$ trên $\mathbb{R}$ có các mômen hữu hạn ở mọi bậc và thỏa mãn $\mathbb{E}_P[g'(X) - X g(X)] = 0$ với mọi đa thức $g$. Sử dụng tính chất phân phối chuẩn xác định duy nhất qua dãy mômen của nó, hãy giải thích vì sao $P = \mathcal{N}(0, 1)$. Bây giờ xét phân phối rời rạc $P(X = 1) = P(X = -1) = \tfrac{1}{2}$: hãy chỉ ra rằng nó thỏa mãn đẳng thức trên với mọi đa thức $g$ có bậc tối đa bằng $2$ nhưng vi phạm tại $g(x) = x^3$. Điều này hàm ý gì đối với một phép kiểm định mức độ khớp chỉ kiểm tra đồng nhất thức Stein trên các đa thức tới một bậc hữu hạn cố định?
   :exlabel:`ex_mdl-divergences-distances-fisher-stein`

<!--en:e45da74f-->
1. [code] **Điểm mù của hàm điểm trước trọng số trộn.** ● Đặt $P_w = w\, \mathcal{N}(-m, 1) + (1 - w)\, \mathcal{N}(m, 1)$.
    1. Bài học đã tính $D_{\textrm{F}}(P_{0.7}\|P_{0.3})$ và $D_{\textrm{KL}}(P_{0.7}\|P_{0.3})$ cho $m \in \{1, 3, 5\}$. Hãy mở rộng phép tính cho toàn bộ $m \in \{1, \ldots, 6\}$. Hãy chỉ ra rằng phân kỳ KL tiến tới $0.4 \log\tfrac{7}{3} \approx 0.339$, đồng thời xác định tốc độ suy giảm của phân kỳ Fisher bằng cách khớp tuyến tính $\log D_{\textrm{F}}$ theo $m^2$.
    1. Hãy suy ra công thức hàm điểm $s_w(x) = -x + m \tanh(m x - c_w)$ từ các xác suất thành phần hậu nghiệm. Hãy chứng minh $s_{0.7}$ và $s_{0.3}$ chênh nhau mạnh nhất tại $x = 0$ một lượng bằng $0.8\,m$, rồi đổi biến $u = m x$ trong tích phân phân kỳ Fisher để chứng minh nó tỷ lệ theo $C\, m\, e^{-m^2/2}$ khi $m$ lớn, trong đó hằng số $C$ chỉ phụ thuộc vào các trọng số. Hãy đối chiếu kết quả giải tích này với hệ số khớp được ở ý (a). Điều này dẫn tới hệ quả gì cho các trọng số trộn học được bằng khớp hàm điểm :cite:`Wenliang.Kanagawa.2020`?
    1. Cộng thêm nhiễu độc lập $\mathcal{N}(0, \sigma^2)$ vào mẫu của cả hai hỗn hợp để biến mỗi thành phần thành $\mathcal{N}(\pm m, 1 + \sigma^2)$. Hãy lặp lại ý (a) tại $m = 5$ ứng với $\sigma \in \{0, 0.5, 1, 2\}$. Cộng thêm nhiễu tác động thế nào lên từng phân kỳ? Nhiễu mạnh làm lộ rõ trọng số trộn nhưng làm nhòe hình dáng từng đỉnh, còn nhiễu nhẹ có tác dụng ngược lại. Vì sao một mô hình khớp hàm điểm đồng thời qua nhiều mức nhiễu lại khôi phục được cả hai :cite:`song2019generative`?
    1. Gọi $P_t$ và $Q_t$ là hai phân phối sau khi cộng thêm nhiễu độc lập $\mathcal{N}(0, t)$ vào cả hai. Đối với hai phân phối Gauss có cùng phương sai $\sigma^2$ (tăng lên $\sigma^2 + t$ sau khi cộng nhiễu), hãy kiểm tra từ các công thức dạng đóng trong bài học rằng $\frac{d}{dt} D_{\textrm{KL}}(P_t\|Q_t) = -D_{\textrm{F}}(P_t\|Q_t)$. Đồng nhất thức này đúng cho mọi cặp mật độ trơn. Hãy xác nhận nó bằng sai phân hữu hạn cho hai hỗn hợp tại $m = 5$ và $t \in \{1, 4, 9\}$, từ đó kết luận $D_{\textrm{KL}}(P\|Q) = \int_0^\infty D_{\textrm{F}}(P_t\|Q_t)\, dt$. Phân kỳ Fisher đạt giá trị lớn nhất ở mức nhiễu nào? Tích phân trên nói lên điều gì khi so sánh khớp hàm điểm ở một mức nhiễu đơn lẻ với khớp trên toàn dải mức nhiễu :cite:`Song.Durkan.Murray.ea.2021`?
    1. Độ lệch Stein hạt nhân cũng mắc chung điểm mù đó. Hãy tính :eqref:`eq_mdl-ksd-score-diff` cho hai hỗn hợp bằng cầu phương số trên lưới với hàm hạt nhân RBF có $\ell = 1$ và $m \in \{1, 3, 5\}$, rồi so sánh với các giá trị phân kỳ Fisher trong bài học (tại $m = 5$ bạn sẽ thu được giá trị cỡ $10^{-11}$). Hãy chỉnh sửa hàm `ksd2_population` trong bài, thay $\mathcal{N}(0, 1)$ bằng $P_{0.7}$ làm phân phối dữ liệu. Cả hai điểm trong một cặp phải cùng rơi vào vùng nào mới tạo ra đóng góp đáng kể, và bề rộng vùng ấy so với $\ell$ ra sao? Từ đó kết luận $\mathrm{KSD}^2$ tắt dần cỡ $e^{-m^2}$. Liệu chọn thang độ dài nhỏ hơn có cứu vãn được không?
   :exlabel:`ex_mdl-divergences-distances-score-blindness`

<!--en:55369b69-->
1. **Khớp hàm điểm cho mô hình Gauss.** Giả sử phân phối dữ liệu $P$ có kỳ vọng $a$ và phương sai $v$, chọn mô hình $Q = \mathcal{N}(\mu, \sigma^2)$ và viết $J = \mathbb{E}_P\big[\tfrac{1}{2} s_Q^2 + s_Q'\big]$ cho phần phụ thuộc mô hình trong :eqref:`eq_mdl-score-matching-line`.
    1. Hãy chứng minh $J = \big(v + (a - \mu)^2\big)/(2\sigma^4) - 1/\sigma^2$, và kiểm tra rằng biểu thức đạt cực tiểu tại $\mu = a$ và $\sigma^2 = v$, bất kể hình dạng chi tiết còn lại của $P$ ra sao. Hãy so sánh nghiệm này với phân phối Gauss cực tiểu hóa phân kỳ KL thuận (:numref:`sec_mdl-fwd-vs-rev-kl`).
    1. Tại điểm cực tiểu, $J = -1/(2v)$, nên phân kỳ Fisher từ $P$ tới xấp xỉ Gauss tốt nhất của nó bằng $\tfrac{1}{2}\big(\mathbb{E}_P[s_P^2] - 1/v\big)$. Hãy áp dụng đồng nhất thức Stein của $P$ cho $g(x) = x - a$, tiếp nối bằng bất đẳng thức Cauchy–Schwarz để chứng minh $\mathbb{E}_P[s_P^2] \geq 1/v$, đạt dấu bằng khi và chỉ khi $P$ là phân phối Gauss. Trong mọi mật độ có cùng phương sai cho trước, mật độ nào có bình phương trung bình hàm điểm nhỏ nhất?
    1. Tái tham số hóa mô hình dưới dạng $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp(\theta_1 x + \theta_2 x^2)$. Hãy chỉ ra rằng $J$ là hàm bậc hai theo $\boldsymbol{\theta}$, nhờ đó khớp hàm điểm rút gọn về giải hệ hai phương trình tuyến tính theo các mômen dữ liệu. Hãy chứng minh tính chất tương tự vẫn đúng cho mọi mô hình thuộc họ mũ $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp\big(\boldsymbol{\theta}^\top \boldsymbol{\phi}(x)\big)$. Ngược lại, ước lượng hợp lý cực đại sẽ phải tính thêm đại lượng khó nào?
   :exlabel:`ex_mdl-scores-gaussian-score-matching`

<!--en:cee36df1-->
1. [code] **Mật độ bậc bốn chưa chuẩn hóa.** Xét $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ với $\theta > 0$.
    1. Hãy tính hàm điểm của mô hình. Áp dụng đồng nhất thức Stein với $g(x) = x$ và $g(x) = x^3$ để chứng minh dưới phân phối mô hình ta có $\mathbb{E}[X^4] = 1/\theta$ và $\mathbb{E}[X^6] = (3/\theta)\, \mathbb{E}[X^2]$ mà không cần tính hằng số chuẩn hóa. Liệu dùng đồng nhất thức Stein với một đa thức $g$ có xác định riêng được $\mathbb{E}[X^2]$ hay không?
    1. Bài học đã suy ra ước lượng khớp hàm điểm $\hat\theta = 3\, \overline{x^2} / \overline{x^6}$, với gạch ngang trên đầu ký hiệu trung bình mẫu. Hãy chứng minh hằng số chuẩn hóa co giãn theo quy luật $Z(\theta) = \theta^{-1/4} Z(1)$ và ước lượng hợp lý cực đại cho nghiệm $\hat\theta = 1 / \overline{x^4}$. Hãy dùng kết quả ý (a) để lập luận rằng cả hai bộ ước lượng đều hội tụ về đúng tham số $\theta$ thực trên mẫu lớn rút từ mô hình, dù chúng là hai hàm thống kê khác nhau của dữ liệu.
    1. Nếu $U$ tuân theo phân phối Gamma có tham số hình dạng $\tfrac{1}{4}$ và thang đo $1$, thì biến $(4U/\theta)^{1/4}$ nhân dấu ngẫu nhiên đều sẽ có mật độ đúng bằng $\tilde{q}_\theta / Z(\theta)$. Hãy rút $1{,}000$ điểm tại $\theta = 1$, tính cả hai ước lượng và lặp lại thí nghiệm $2{,}000$ lần. Bộ ước lượng nào có độ lệch chuẩn nhỏ hơn và nhỏ hơn bao nhiêu lần? Khớp hàm điểm đã phải đánh đổi điều gì để đổi lấy việc không cần tính $Z$?
    1. Bây giờ giả sử dữ liệu thực tuân theo phân phối chuẩn tắc (như trong thí nghiệm KSD), nghĩa là không có mô hình bậc bốn nào khớp chính xác tuyệt đối. Trên mẫu lớn, hai bộ ước lượng ở ý (b) lần lượt hội tụ về $3\, \mathbb{E}[X^2]/\mathbb{E}[X^6] = \tfrac{1}{5}$ và $1/\mathbb{E}[X^4] = \tfrac{1}{3}$. Hãy tính giá trị `ksd2_population` tại hàm điểm của cả hai nghiệm khớp đó, đồng thời tìm giá trị $\theta$ trực tiếp cực tiểu hóa đại lượng đó. Ba tiêu chuẩn đã chọn ra ba mật độ bậc bốn khác nhau. Vì sao điều này không hề mâu thuẫn, và dưới điều kiện nào thì cả ba tiêu chuẩn sẽ đồng thuận?
   :exlabel:`ex_mdl-scores-unnormalized-quartic`

<!--en:d2666521-->
1. [code] **Thang độ dài của hàm hạt nhân Stein.** Chọn phân phối dữ liệu là $P = \mathcal{N}(0, 1)$ như trong thí nghiệm KSD, và dùng hàm hạt nhân RBF có thang độ dài $\ell$.
    1. Đối với mô hình $\mathcal{N}(\mu, 1)$, hãy dùng :eqref:`eq_mdl-ksd-score-diff` chứng minh $\mathrm{KSD}^2 = \mu^2\, (1 + 2/\ell^2)^{-1/2}$. Giới hạn của đại lượng này khi $\ell \to \infty$ bằng bao nhiêu? Hàm kiểm thử đơn lẻ $g$ nào tạo ra đúng giới hạn đó khi lấy bình phương của $\mathbb{E}_P[g' + g\, s_Q]$?
    1. Đối với mô hình $\mathcal{N}(0, 4)$ có hàm điểm $-x/4$, hãy chứng minh $\mathrm{KSD}^2 = \tfrac{9}{16}\, \ell\, (\ell^2 + 2)^{-3/2}$. (Gợi ý: biểu diễn $X X'$ qua hai biến độc lập $X + X'$ và $X - X'$.) Hãy chỉ ra rằng giá trị này đạt cực đại tại $\ell = 1$ – đúng bằng độ lệch chuẩn của dữ liệu – và tiến về không khi $\ell \to \infty$. Hãy giải thích giới hạn về không đó dựa vào câu trả lời ở ý (a).
    1. Hãy kiểm tra lại cả hai công thức bằng hàm `ksd2_population` tại $\ell \in \{0.25, 1, 4, 16\}$, đồng thời tính bốn giá trị tương ứng cho mô hình bậc bốn có hàm điểm $-x^3$. Vì sao không một thang độ dài cố định nào có thể tối ưu trước mọi mô hình sai?
   :exlabel:`ex_mdl-scores-ksd-length-scale`

<!--en:4932cba9-->
[Thảo luận](https://d2l.discourse.group/t/36896)

<!--en:7f904fd4-->
Phép so sánh dựa trên hàm điểm<br>**hàm điểm Stein · phân kỳ Fisher · điểm mù trọng số đỉnh · đồng nhất thức Stein · khớp hàm điểm · KSD**

<!--en:a6c5f840-->
::: {.slide title="Hằng số chuẩn hóa bất khả tính của mô hình dựa trên năng lượng"}

<!--en:3fdccfb8-->
[Động lực: các mật độ chưa chuẩn hóa]{.kicker}

<!--en:a701fe7c-->
Một **mô hình dựa trên năng lượng (EBM)** định nghĩa $q_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})} / Z(\boldsymbol{\theta})$ với tích phân chuẩn hóa $Z(\boldsymbol{\theta}) = \int_{\mathbb{R}^n} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$:

<!--en:f35d9090-->
- **Vì sao MLE và GAN gặp khó:** MLE cần $\nabla_{\boldsymbol{\theta}}\log Z(\boldsymbol{\theta})$ bất khả tính, còn GAN/MMD/$W_1$ cần rút mẫu MCMC Langevin rất đắt đỏ từ $Q_{\boldsymbol{\theta}}$.

<!--en:dbba3c92-->
- **Lối thoát nhờ hàm điểm:** Lấy đạo hàm theo đầu vào $\mathbf{x}$ triệt tiêu $\log Z(\boldsymbol{\theta})$ chỉ sau một lượt lan truyền ngược.

<!--en:23e30755-->
::: {.slide title="Hàm điểm triệt tiêu hoàn toàn hằng số chuẩn hóa Z"}

<!--en:794f76ee-->
[Gradient của logarit mật độ]{.kicker}

<!--en:e6efab76-->
Tại mọi điểm $\mathbf{x} \in \mathbb{R}^n$, **hàm điểm (Stein)** chỉ theo hướng leo dốc nhanh nhất của logarit mật độ:

<!--en:a8626570-->
- **Định nghĩa và tính bất biến theo $Z$:** Vì $\nabla_{\mathbf{x}} \log Z = \mathbf{0}$:
  $$s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$$

<!--en:7c9c5adf-->
- **Lò xo phục hồi Gauss:** Với $\mathcal{N}(\mu, \sigma^2)$, hàm điểm $s(x) = -\frac{x - \mu}{\sigma^2}$ kéo $x$ về phía $\mu$ với độ cứng $1/\sigma^2$.

<!--en:7a8125e4-->
- **Chuyển giao trên phân phối hỗn hợp:** Với $p(x) = \sum_k w_k p_k(x)$, quy tắc dây chuyền đánh trọng số hàm điểm từng thành phần bằng xác suất hậu nghiệm $r_k(x) = \frac{w_k p_k(x)}{p(x)}$:
  $$s(x) = \sum_k r_k(x)\,s_k(x)$$

<!--en:bbcc9bcd-->
::: {.slide title="Tính ổn định hàm điểm hỗn hợp bằng mã lệnh"}

<!--en:46a9f8d2-->
[Đánh trọng số trách nhiệm trong miền logarit]{.kicker}

<!--en:1a7ce87f-->
Trừ đi thành phần logarit lớn nhất $c_{\max}(x)$ giúp ngăn logarit mật độ và hàm điểm của hỗn hợp bị tràn dưới ở vùng đuôi xa:

<!--en:c996815c-->
::: {.slide title="Phân kỳ Fisher so sánh hai trường hàm điểm"}

<!--en:12d20ac4-->
[Độ lệch bình phương trung bình giữa các hàm điểm]{.kicker}

<!--en:cf26f38e-->
**Phân kỳ Fisher** đo bình phương khoảng cách Euclid kỳ vọng giữa hàm điểm dữ liệu $s_P(\mathbf{x})$ và hàm điểm mô hình $s_Q(\mathbf{x})$, lấy trung bình dưới phân phối dữ liệu $P$:

<!--en:a7ebf69b-->
- **Nhận diện đồng nhất trên miền giá liên thông:** Hiển nhiên $D_{\textrm{F}}(P \| Q) \ge 0$. Nếu $p$ và $q$ dương ngặt và trơn trên một miền **liên thông**, điều kiện $s_P = s_Q$ kéo theo ($\implies$) $\nabla(\log p - \log q) = \mathbf{0}$ và suy ra ($\implies$) $p(\mathbf{x}) = c\,q(\mathbf{x})$, rồi $\int p = \int q = 1$ buộc $c = 1$ ($P = Q$).

<!--en:bcc4d779-->
- **Phụ thuộc thang đo tọa độ (đơn vị $1/x^2$ so với nat không thứ nguyên):**
  Với hai phân phối Gauss $\mathcal{N}(\mu_1, \sigma^2)$ và $\mathcal{N}(\mu_2, \sigma^2)$ cách nhau $\Delta = |\mu_1 - \mu_2|$, hiệu hàm điểm đồng nhất bằng $\Delta/\sigma^2$, cho:
  $$D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4} \qquad \text{whereas} \qquad D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$$
  Nhân đôi thang tọa độ ($x \mapsto 2x$) giữ nguyên $D_{\textrm{KL}}$ nhưng chia $D_{\textrm{F}}$ đi $4$ lần.

<!--en:5f8a096b-->
::: {.slide title="Điểm mù trọng số đỉnh của các phép so sánh hàm điểm"}

<!--en:834a24eb-->
[Vì sao miền giá liên thông lại quan trọng]{.kicker}

<!--en:64837436-->
So sánh $P_{0.7}$ và $P_{0.3}$ trong họ $P_w = w\,\mathcal{N}(-m, 1) + (1 - w)\,\mathcal{N}(m, 1)$ tại khoảng tách $m = 5$:

<!--en:0fc406f6-->
- **Giống hệt nhau bên trong cả hai đỉnh:** Gần $x \approx \pm m$, ta có $\tanh(\pm m^2 - c_w) \approx \pm 1$ cho cả $w = 0.7$ lẫn $w = 0.3$, nên $s_{0.7}(x) \approx s_{0.3}(x) \approx -(x \mp m)$.

<!--en:b42f2d68-->
- **Sự bất đồng ẩn dưới thung lũng trống rỗng:** Tại $x \approx 0$, mật độ chỉ còn $p(0) \approx 1.5 \times 10^{-6}$, kéo sập $D_{\textrm{F}}(P_{0.7} \| P_{0.3}) \approx 4 \times 10^{-6} \approx 0$.

<!--en:d18390ab-->
::: {.slide title="Đo sự suy sụp theo hàm mũ của phân kỳ Fisher"}

<!--en:76c5b72d-->
[Minh họa bằng cầu phương số]{.kicker}

<!--en:49dbf667-->
Khi khoảng cách hai đỉnh $m$ tăng từ $1$ lên $5$, phân kỳ $D_{\textrm{KL}}(P_{0.7} \| P_{0.3})$ hội tụ về phân kỳ trọng số rời rạc $0.7\ln\frac{7}{3} + 0.3\ln\frac{3}{7} = 0.339\text{ nats}$, trong khi $D_{\textrm{F}}(P_{0.7} \| P_{0.3})$ sụp xuống bốn bậc độ lớn ($\sim e^{-m^2/2}$):

<!--en:22456f9d-->
::: {.slide title="Nhiễu đa thang đo khắc phục điểm mù trọng số đỉnh ra sao"}

<!--en:49a58abf-->
[Vì sao mô hình khuếch tán làm nhiễu dữ liệu]{.kicker}

<!--en:f3525c67-->
- **Hỗn hợp sạch ($\sigma_{\textrm{noise}} = 0$):** Hai đỉnh tại $\pm 5$ cách nhau $10\sigma$ với mật độ thung lũng $p(0) = 1.5 \times 10^{-6}$, khiến $D_{\textrm{F}}$ mù hoàn toàn trước trọng số trộn $w$.

<!--en:18bb4b1b-->
- **Hỗn hợp đã làm nhiễu ($\sigma_{\textrm{noise}} = 2$):** Tích chập với $\mathcal{N}(0, 2^2)$ mở rộng phương sai lên $\sigma_{\textrm{tot}}^2 = 5$ (khoảng cách còn $4.47\sigma$) và nâng mật độ thung lũng tăng vọt $10{,}000\times$ lên $1.5 \times 10^{-2}$.

<!--en:13b3a340-->
- **Công thức khuếch tán đa thang đo (Song và Ermon, 2019):** Nhiễu lớn bắc cầu nối qua thung lũng để học trọng số đỉnh toàn cục; nhiễu nhỏ phân giải chi tiết hình dáng cục bộ.

<!--en:d6c0ce53-->
::: {.slide title="Khai triển phân kỳ Fisher: trở ngại hàm điểm dữ liệu chưa biết"}

<!--en:0e0821cd-->
[Trở ngại khi ước lượng từ mẫu]{.kicker}

<!--en:1a5cf760-->
Ngay cả trên một đỉnh liên thông duy nhất, làm thế nào ta cực tiểu hóa $D_{\textrm{F}}(P \| Q)$ khi chỉ quan sát thấy dữ liệu $P$ dưới dạng tập mẫu hữu hạn $\{x_i\}_{i=1}^N$ và không có công thức cho hàm điểm dữ liệu $s_P(x)$?

<!--en:82924265-->
- **Khai triển bình phương hiệu hàm điểm trong 1D:**
  $$D_{\textrm{F}}(P \| Q) = \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_P(x)^2\big]}_{\text{constant independent of } Q} - \underbrace{\mathbb{E}_{x \sim P}\big[s_P(x)\,s_Q(x)\big]}_{\text{cross term containing unknown } s_P} + \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_Q(x)^2\big]}_{\text{direct data average of model score}}$$

<!--en:5ee889cd-->
- **Cô lập trở ngại:** Chỉ duy nhất số hạng chéo ở giữa $-\mathbb{E}_P[s_P(x)s_Q(x)]$ vừa chứa độ dốc dữ liệu chưa biết $s_P(x) = p'(x)/p(x)$ vừa phụ thuộc vào mô hình $Q$.

<!--en:551a115c-->
- **Nhận xét chìa khóa:** Vì $p(x) s_P(x) = p'(x)$, số hạng chéo chính là tích phân $-\int p'(x) s_Q(x)\,dx$, gợi mở ngay phép tích phân từng phần.

<!--en:f9825b70-->
::: {.slide title="Đồng nhất thức Stein: tích phân từng phần trên hàm mật độ"}

<!--en:2219e63c-->
[Khử đạo hàm mật độ chưa biết]{.kicker}

<!--en:07b9091b-->
Với mọi mật độ trơn $p(x) > 0$ và hàm kiểm thử $g(x)$ thỏa mãn $g(x)p(x) \to 0$ tại $\pm\infty$:

<!--en:7d133490-->
- **Chứng minh tích phân từng phần một dòng:** Vì $p'(x) = p(x)s_p(x)$ nên $\int g'(x)p(x)\,dx = [gp]_{-\infty}^\infty - \int g(x)p'(x)\,dx = -\mathbb{E}_p[g(x)s_p(x)]$.

<!--en:394d3a32-->
- **Bổ đề Stein cho phân phối Gauss ($s_p(x) = -x$):** $\mathbb{E}[g'(X)] = \mathbb{E}[Xg(X)]$ đối với $X \sim \mathcal{N}(0, 1)$.

<!--en:61707000-->
::: {.slide title="Khớp hàm điểm Hyvärinen qua đồng nhất thức Stein"}

<!--en:1e1a7ef0-->
[Huấn luyện các mô hình chưa chuẩn hóa]{.kicker}

<!--en:eb6f7edd-->
Đặt $g(x) = s_Q(x)$ vào đồng nhất thức Stein giúp thay số hạng chéo chưa biết $-\mathbb{E}_P[s_P s_Q]$ bằng $+\mathbb{E}_P[s_Q'(x)]$:

<!--en:c559df1f-->
- **Không cần cả $Z$ lẫn $s_P$:** Cực tiểu hóa $J(Q) = D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P\|s_P\|^2$ giúp huấn luyện trực tiếp các mô hình chưa chuẩn hóa trên mẫu dữ liệu.

<!--en:e80e6cab-->
- **Ý nghĩa hình học của hai số hạng:** Số hạng $\tfrac12\|s_Q\|^2$ kéo độ dốc về $\mathbf{0}$ tại các điểm dữ liệu, trong khi $\textrm{tr}(\nabla s_Q) < 0$ uốn cong logarit mật độ úp xuống thành đỉnh cực đại.

<!--en:9b5709f3-->
::: {.slide title="Ví dụ minh họa: khớp mật độ bậc bốn chưa chuẩn hóa"}

<!--en:95382f59-->
[Khớp hàm điểm nghiệm dạng đóng]{.kicker}

<!--en:c8c3ab2e-->
Xét việc khớp mật độ bậc bốn chưa chuẩn hóa $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ ($\theta > 0$) vào dữ liệu $x_1, \ldots, x_N$ mà không bao giờ cần tính $Z(\theta) = \int_{-\infty}^\infty e^{-\theta x^4/4}\,dx$:

<!--en:5e4bb706-->
- **Bước 1 (tính hàm điểm mô hình và đạo hàm của nó):**
  $$s_Q(x) = \frac{d}{dx}\!\left(-\frac{\theta x^4}{4}\right) = -\theta x^3, \qquad s_Q'(x) = -3\theta x^2$$

<!--en:3e5a4f59-->
- **Bước 2 (lập hàm mục tiêu khớp hàm điểm thực nghiệm):** Viết $\overline{f(x)} = \frac{1}{N}\sum_{i=1}^N f(x_i)$:
  $$\hat{J}(\theta) = \overline{\frac{1}{2}s_Q(x)^2 + s_Q'(x)} = \frac{1}{2}\theta^2\,\overline{x^6} - 3\theta\,\overline{x^2}$$

<!--en:abdc70bd-->
- **Bước 3 (giải tam thức bậc hai theo $\theta$):** Cho $\hat{J}'(\theta) = \theta\,\overline{x^6} - 3\overline{x^2} = 0$ thu được ước lượng dạng đóng $\hat{\theta}_{\textrm{SM}} = \frac{3\overline{x^2}}{\overline{x^6}}$ chỉ từ hai mômen thực nghiệm.
  *(Lưu ý: Trong $\mathbb{R}^n$, tính vết $\textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x})) = \sum_{i=1}^n \partial_{x_i} s_{Q,i}(\mathbf{x})$ đòi hỏi $n$ lượt lan truyền ngược, tạo động lực cho khớp hàm điểm qua lát cắt và khớp hàm điểm qua khử nhiễu ở chương số §{num:chap_diffusion} và §{sec_mdl-score-matching-diffusion-flow}.)*

<!--en:9ff97ebe-->
::: {.slide title="Toán tử Stein dùng làm công cụ chẩn đoán mức độ khớp"}

<!--en:8c16c026-->
[Kiểm định mẫu đối chiếu với hàm điểm]{.kicker}

<!--en:5aa9da10-->
Chuyện gì xảy ra nếu ta đảo ngược vai trò và áp dụng đồng nhất thức Stein cho *mô hình* $Q$ thay vì dữ liệu $P$? Định nghĩa **toán tử Stein** tuyến tính $\mathcal{A}_Q$ của mô hình $Q$:

<!--en:a7e7c2ac-->
- **Kiểm định mức độ khớp không cần $Z$ hay mẫu sinh từ mô hình:** Khi có tập mẫu dữ liệu $x_1, \ldots, x_N \sim P$, nếu trung bình thực nghiệm $\frac{1}{N}\sum_{i=1}^N (\mathcal{A}_Q g)(x_i)$ lệch xa khỏi $0$ một cách có ý nghĩa thống kê, ta bác bỏ được giả thuyết $P = Q$ chỉ từ các giá trị $s_Q(x_i)$.

<!--en:88cc5aac-->
- **Đại lượng $\mathbb{E}_P[\mathcal{A}_Q g]$ thực chất đo điều gì:** Vì bản thân $P$ thỏa mãn đồng nhất thức Stein $\mathbb{E}_P[g'(x)] = -\mathbb{E}_P[s_P(x)g(x)]$, thay vào $\mathbb{E}_P[g' + s_Q g]$ cho ta:
  $$\mathbb{E}_{x \sim P}\big[(\mathcal{A}_Q g)(x)\big] = \mathbb{E}_{x \sim P}\Big[\big(s_Q(x) - s_P(x)\big)\,g(x)\Big]$$
  Mỗi hàm kiểm thử $g(x)$ thăm dò hình chiếu của độ lệch hàm điểm $s_Q - s_P$ lên phương của $g$.

<!--en:19ba9dc6-->
::: {.slide title="Thăm dò mẫu lệch tâm và mẫu giãn rộng bằng mã lệnh"}

<!--en:8f8ff0e8-->
[Hàm kiểm thử đơn lẻ luôn có điểm mù]{.kicker}

<!--en:7cfa90f2-->
Kiểm định $Q = \mathcal{N}(0, 1)$ ($s_Q(x) = -x$, nên $(\mathcal{A}_Q g)(x) = g'(x) - x g(x)$) trên $200{,}000$ mẫu rút từ $\mathcal{N}(0, 1)$, $\mathcal{N}(0.5, 1)$ và $\mathcal{N}(0, 4)$ chỉ rõ vì sao không một hàm kiểm thử đơn lẻ $g$ nào là đủ:

<!--en:e13f39a5-->
- Vì $P = \mathcal{N}(0, 4)$ tạo ra độ lệch hàm điểm lẻ $s_Q(x) - s_P(x) = -x - (-x/4) = -\tfrac34 x$, hàm chẵn $g(x) = 1$ có tích phân bằng $0$ nên bỏ sót hoàn toàn sai số phương sai gấp $4\times$.

<!--en:ecb8b7ed-->
::: {.slide title="Độ lệch Stein hạt nhân (KSD) và hàm hạt nhân Stein"}

<!--en:31727af7-->
[Supremum trên hình cầu RKHS]{.kicker}

<!--en:a525b465-->
Cực đại hóa $\mathbb{E}_P[(\mathcal{A}_Q g)(x)]$ trên hình cầu đơn vị không gian RKHS $\|\mathbf{w}\|_2 \le 1$ dẫn tới **độ lệch Stein hạt nhân**:

<!--en:33c1e85d-->
- **Hàm hạt nhân Stein $k_Q(x, x')$:** Chỉ dùng hàm điểm mô hình $s_Q(x)$ và các đạo hàm của $k(x, x')$, cho phép kiểm định mức độ khớp chỉ từ tập mẫu dữ liệu mà không cần $Z$ hay lấy mẫu từ $Q$.

<!--en:db4ef684-->
::: {.slide title="Tính thống kê U không chệch của KSD bằng mã lệnh"}

<!--en:b8a28eb3-->
[Kiểm định mức độ khớp không cần lấy mẫu Q]{.kicker}

<!--en:445d24dd-->
Chỉ từ một mẫu duy nhất gồm $N = 2{,}000$ điểm dữ liệu rút từ $P = \mathcal{N}(0, 1)$, thống kê U ngoài đường chéo $\widehat{\mathrm{KSD}}^2 = \frac{1}{N(N-1)}\sum_{i \neq j} k_Q(x_i, x_j)$ tách biệt rõ ràng mô hình đúng khỏi mô hình lệch tâm và mô hình bậc bốn chỉ dựa trên hàm điểm $s_Q$:

<!--en:ecd99da2-->
::: {.slide title="Hệ thống phân loại các họ so sánh phân phối"}

<!--en:76d0f4d3-->
[Tỷ số, hàm kiểm thử, vận chuyển và hàm điểm]{.kicker}

<!--en:600f94af-->
Xuyên suốt §§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}, chúng ta đã xây dựng bốn họ so sánh phân phối xác suất:

<!--en:d02e6750-->
- **Họ phân kỳ $f$ ($\mathbb{E}_Q[f(p/q)]$):** KL thuận, KL nghịch, $\chi^2$, Hellinger, JS, TV. Bất biến thang đo, nhưng đóng băng khi hai miền giá rời nhau.

<!--en:d78fcfd3-->
- **Metric xác suất tích phân ($\sup_{g \in \mathcal{G}}(\mathbb{E}_P g - \mathbb{E}_Q g)$):** TV ($|g| \le 1/2$), MMD (hình cầu RKHS), $W_1$ ($\textrm{Lip}_1$). Ước lượng trực tiếp được từ các tập mẫu.

<!--en:fa74d0b8-->
- **Vận chuyển tối ưu ($\inf_\gamma \mathbb{E}_\gamma[c(x, y)]$):** $W_1$, $W_2$ (FID), Sinkhorn. Nhạy với cấu trúc hình học ở mọi khoảng cách.

<!--en:d214fa49-->
- **Dựa trên hàm điểm ($D_{\textrm{F}}, \mathrm{KSD}$):** So sánh $\nabla_{\mathbf{x}} \log q$ không cần hằng số chuẩn hóa $Z$, nhưng mù trước trọng số các đỉnh ở xa.

<!--en:6b738290-->
::: {.slide title="Cẩm nang quyết định tổng quát: chọn hàm mất mát huấn luyện"}

<!--en:6300d94a-->
[Khớp hàm mục tiêu với khả năng của mô hình]{.kicker}

<!--en:458d902f-->
- **Có mật độ chuẩn hóa tường minh $q_{\boldsymbol{\theta}} > 0$:** Hợp lý cực đại cực tiểu hóa **KL thuận** (bao phủ đỉnh).

<!--en:059e8369-->
- **Có $q_{\boldsymbol{\theta}}$ dễ tính kèm đích chưa chuẩn hóa $\tilde{p}$:** Suy luận biến phân (ELBO) cực tiểu hóa **KL nghịch** (tìm kiếm đỉnh).

<!--en:2c1f2751-->
- **Bộ sinh mẫu ẩn hoặc EBM:** Dùng **MMD** (kiểm định hai mẫu dạng đóng), **WGAN / Sinkhorn $W_1$** (gradient không triệt tiêu ở xa), hoặc **khớp hàm điểm / KSD** (không cần hằng số chuẩn hóa $Z$).

<!--en:01cfc43f-->
::: {.slide title="Kiểm tra khái niệm: co giãn Fisher, KSD và hằng số chuẩn hóa"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:02ff1e8c-->
Hãy kiểm tra mức độ nắm vững các phép so sánh dựa trên hàm điểm:

<!--en:5ce00f2a-->
1. **Co giãn hệ tọa độ ($D_{\textrm{F}}$ so với $D_{\textrm{KL}}$):** Hãy tính $D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4}$ và $D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$ cho cặp $P = \mathcal{N}(0, 1)$ và $Q = \mathcal{N}(1, 1)$, rồi tính lại cho cặp đã nhân đôi tọa độ $P = \mathcal{N}(0, 4)$ và $Q = \mathcal{N}(2, 4)$. Vì sao một đại lượng thay đổi còn đại lượng kia giữ nguyên?

<!--en:b2084bd1-->
2. **Dự đoán KSD dạng đóng:** Dùng công thức $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}[(s_Q - s_P)(x)k(x, x')(s_Q - s_P)(x')]$, hãy tính giá trị quần thể chính xác $\mathrm{KSD}^2$ giữa dữ liệu $P = \mathcal{N}(0, 1)$ và mô hình lệch tâm $Q = \mathcal{N}(1, 1)$ dưới hàm hạt nhân RBF $k(x, x') = e^{-(x-x')^2/2}$ ($\ell = 1$).

<!--en:3cf6ba6f-->
3. **Kiểm toán mô hình dựa trên năng lượng:** Cho mô hình EBM $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$ có $Z$ bất khả tính và không có bộ lấy mẫu MCMC, cùng tập dữ liệu $\{\mathbf{x}_i\}_{i=1}^N \sim P$. Trong số $D_{\textrm{KL}}(P \| Q)$, $\textrm{JS}$, $\textrm{MMD}$, $W_1$, $D_{\textrm{F}}$ và $\mathrm{KSD}$, bạn tính hoặc tối ưu hóa trực tiếp được những đại lượng nào?

<!--en:d36b3183-->
::: {.slide title="Kiểm tra khái niệm: co giãn Fisher, KSD và hằng số chuẩn hóa (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:b44fc459-->
1. **Co giãn tọa độ:** Trên $\mathcal{N}(0,1)\|\mathcal{N}(1,1)$ ($\Delta=1, \sigma^2=1$), cả hai đều bằng $1/2$. Trên $\mathcal{N}(0,4)\|\mathcal{N}(2,4)$ ($\Delta=2, \sigma^2=4$), phân kỳ $D_{\textrm{KL}} = \frac{4}{2(4)} = 1/2$ giữ bất biến, trong khi $D_{\textrm{F}} = \frac{4}{2(16)} = 1/8$ giảm đi $4\times$ vì hàm điểm mang đơn vị $1/x$.

<!--en:260a7b6c-->
2. **KSD trên mô hình lệch tâm:** Vì $s_P(x) = -x$ và $s_Q(x) = -(x-1)$ nên hiệu hàm điểm bằng $s_Q(x) - s_P(x) = 1$ tại mọi nơi. Suy ra $\mathrm{KSD}^2 = \mathbb{E}_{X, X' \sim \mathcal{N}(0,1)}[e^{-(X-X')^2/2}] = (1 + 2/1)^{-1/2} = 1/\sqrt{3} \approx 0.577$ (do $X - X' \sim \mathcal{N}(0, 2)$).

<!--en:bb3065ee-->
3. **Kiểm toán EBM:** Ta tính trực tiếp được $\mathrm{KSD}^2(P, Q)$, và tối ưu hóa được $D_{\textrm{F}}(P \| Q)$ sai khác hằng số dữ liệu $\tfrac12\mathbb{E}_P[s_P^2]$ nhờ khớp hàm điểm Hyvärinen. Ngược lại, KL thuận đòi hỏi biết $Z$, còn JS, MMD và $W_1$ đòi hỏi lấy được mẫu từ $Q$.

<!--en:00ef99f1-->
::: {.slide title="Tóm tắt: các phép so sánh và hàm mục tiêu dựa trên hàm điểm"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:5ced5987-->
| Khái niệm / phương pháp | Công thức toán học | Tính chất / yêu cầu cốt lõi | Vai trò và giới hạn trong học sâu |

<!--en:7e2e701f-->
| **Hàm điểm Stein** | $s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$ | Khử sạch hằng số chuẩn hóa $Z = \int e^{-E(\mathbf{x})}\,d\mathbf{x}$ | Trường vector lực kéo phục hồi hướng về các đỉnh mật độ cao |

<!--en:e7db5c7b-->
| **Phân kỳ Fisher** | $D_{\textrm{F}}(P \| Q) = \tfrac12\mathbb{E}_P[\|s_P(\mathbf{x}) - s_Q(\mathbf{x})\|_2^2]$ | Đơn vị $1/x^2$; bằng $0 \iff P = Q$ trên miền liên thông | Tắt dần cỡ $\sim e^{-m^2/2}$ trên các đỉnh cô lập bị tráo trọng số |

<!--en:7962e9c8-->
| **Đồng nhất thức Stein** | $\mathbb{E}_{x \sim p}[g'(x) + g(x)s_p(x)] = 0$ | Tích phân từng phần với điều kiện biên $g(x)p(x) \to 0$ | Biến đạo hàm mật độ chưa biết thành kỳ vọng ước lượng được từ mẫu |

<!--en:d836eaa3-->
| **Khớp hàm điểm** | $J(Q) = \mathbb{E}_P[\tfrac12\|s_Q(\mathbf{x})\|_2^2 + \textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x}))]$ | Bằng $D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P[\|s_P\|^2]$ | Huấn luyện EBM và mô hình khuếch tán (kèm nhiễu đa thang đo) không cần $Z$ |

<!--en:37f7cd04-->
| **Độ lệch Stein hạt nhân (KSD)** | $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x,x' \sim P}[k_Q(x, x')]$ | Làm trơn hiệu hàm điểm $\mathbb{E}_P[\Delta s(x) k(x,x') \Delta s(x')]$ | Kiểm định phi tham số mức độ khớp chỉ cần $s_Q$ và mẫu dữ liệu |
