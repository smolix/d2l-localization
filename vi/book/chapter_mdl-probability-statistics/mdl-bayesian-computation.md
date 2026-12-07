<!--en:c8fb8f93-->
# Tính toán Bayes

<!--en:dd8b4548-->
Xuyên suốt Phần Cơ bản của cuốn sách, chúng ta huấn luyện mỗi mô hình về một vector tham số duy nhất, hoặc bằng hợp lý cực đại, hoặc kèm bộ điều chuẩn bằng ước lượng hậu nghiệm cực đại (MAP) nằm tại đỉnh của phân phối hậu nghiệm. Trong :numref:`sec_mdl-maximum_likelihood`, ta tiến thêm một bước khi gắn thanh sai số cho ước lượng ấy. Dù vậy, các dự đoán vẫn xuất phát từ đúng một vector tham số đơn lẻ, bất chấp thực tế là nhiều vector tham số khác cũng giải thích dữ liệu huấn luyện tốt gần như tương đương. Những mô hình hợp lý ấy bất đồng với nhau đến mức nào, và ta nên dự đoán gì khi chúng bất đồng?

<!--en:a5eeb3dc-->
Hãy xét một ví dụ cụ thể: hồi quy logistic gồm hệ số chặn và hệ số góc, khớp trên hai mươi điểm có nhãn với đầu vào nằm giữa $0$ và $4$. Tại điểm kiểm tra $-3$ nằm hẳn bên dưới miền dữ liệu huấn luyện, đường thẳng MAP đã khớp gán cho nhãn $1$ xác suất khoảng bốn phần nghìn. Thế nhưng các vector tham số khác vốn khớp hai mươi điểm kia tốt gần ngang ngửa lại cho dự đoán chênh lệch nhau hàng bậc độ lớn tại đó. Nếu lấy trung bình dự đoán của chúng, đánh trọng số mỗi vector theo mức độ hợp lý của nó trước dữ liệu, xác suất thu được lớn gấp gần năm lần. Ngược lại, tại đầu vào bằng $2$ nằm ngay giữa miền dữ liệu huấn luyện, dự đoán từ một vector đơn lẻ và dự đoán lấy trung bình khớp nhau trong phạm vi $0.01$. Đối với một biến cố hiếm như cảnh báo gian lận hay chẩn đoán y khoa, chênh lệch năm lần về xác suất dự đoán có thể làm đảo chiều quyết định mà ta đưa ra.

<!--en:f8a496ba-->
Trung bình có trọng số ấy chính là dự đoán Bayes, và việc tính nó là bài toán lâu đời ngang với chính quy tắc Bayes. Phân phối hậu nghiệm chia cho bằng chứng (evidence) – một tích phân lấy trên toàn bộ không gian tham số mà hiếm khi có công thức dạng đóng. Vào năm 1774, Laplace lách qua tích phân này bằng cách thay phân phối hậu nghiệm của một tỷ lệ bằng phân phối Gauss khớp tại đỉnh của nó. Năm 1953, Metropolis cùng các cộng sự chỉ ra cách dẫn dắt một bước ngẫu nhiên ghé thăm các trạng thái theo tỷ lệ thuận với một phân phối mà hằng số chuẩn hóa chưa biết :cite:`Metropolis.Rosenbluth.Rosenbluth.ea.1953`. Tới thập niên 1990, các nhà nghiên cứu còn biến bài toán tính tích phân thành bài toán tối ưu hóa. Có một thủ thuật thống nhất chạy xuyên suốt tất cả các phương pháp ấy: ta tính được trung bình theo một phân phối chỉ biết sai khác hằng số chuẩn hóa bởi mọi phương pháp đều chỉ dựa vào tỷ số giữa các mật độ, nơi hằng số chưa biết tự giản ước.

<!--en:dc8db4dd-->
Trong mục này, chúng ta xây dựng bốn hướng tiếp cận bằng cách lần lượt đặt bốn câu hỏi. Thứ nhất, liệu có thể xấp xỉ phân phối hậu nghiệm bằng phân phối Gauss khớp tại đỉnh của nó không? Thứ hai, liệu có thể rút mẫu từ một phân phối đơn giản hơn rồi hiệu chỉnh lại từng mẫu không? Thứ ba, liệu một bước ngẫu nhiên có thể lưu lại ở mỗi vùng theo thời gian tỷ lệ thuận với khối lượng hậu nghiệm của vùng đó không? Thứ tư, liệu có thể tối ưu hóa một phân phối đơn giản sao cho gần phân phối hậu nghiệm nhất có thể không? Mỗi phương pháp trong ba phương pháp đầu khắc phục một hạn chế của phương pháp ngay trước nó, còn phương pháp thứ tư thay việc lấy mẫu bằng tối ưu hóa. Một phân phối hậu nghiệm ít chiều là bối cảnh sáng rõ nhất để khảo sát phân phối chỉ biết sai khác hằng số nhân, dù cùng những ý tưởng ấy sẽ xuất hiện trở lại khắp cuốn sách; :numref:`sec_mdl-bayes-decision-map` phác họa nơi từng phương pháp tái xuất. Cả bốn phương pháp đều hướng tới việc tính phân phối **dự đoán hậu nghiệm** (posterior predictive) của nhãn $y_\star$ tại đầu vào mới $\mathbf x_\star$,

<!--en:56d3a49b-->
lấy trung bình dự đoán của mọi vector tham số, có trọng số là mật độ hậu nghiệm tương ứng khi biết dữ liệu $\mathcal D$.

<!--en:50b3a1d0-->
## Phân phối hậu nghiệm của hồi quy logistic Bayes

<!--en:3c881b17-->
Để so sánh công bằng các phương pháp xấp xỉ, ta cần một phân phối hậu nghiệm không có dạng đóng nhưng vẫn đối chiếu được với đáp số chính xác. Nhắc lại rằng phân phối tiên nghiệm được gọi là *liên hợp* với hàm hợp lý khi phân phối hậu nghiệm vẫn nằm trong cùng họ với phân phối tiên nghiệm, giống như tiên nghiệm Beta trên đồng xu vẫn là phân phối Beta sau bất kỳ số lần tung nào (:numref:`sec_mdl-exponential-family`). Phân phối tiên nghiệm Gauss không liên hợp với hàm hợp lý logistic: ta tính được giá trị hậu nghiệm chưa chuẩn hóa tại mọi vector tham số, nhưng không thể lấy tích phân giải tích được. Tuy nhiên, vì ví dụ xuyên suốt của ta chỉ có hai tham số, một lưới mịn hai chiều vẫn cung cấp chuẩn tham chiếu chính xác để chấm điểm mọi phép xấp xỉ.

<!--en:f4e69488-->
### Mô hình và phân phối hậu nghiệm chưa chuẩn hóa

<!--en:ec26581d-->
Trong hồi quy logistic một chiều, mỗi nhãn nhị phân $y_i\in\{0,1\}$ mang xác suất được xác định bởi một hàm tuyến tính theo đầu vào $x_i$,

<!--en:782f71ac-->
trong đó $\mathbf z_i=(1,x_i)^\top$. Xác suất dự đoán cắt mức $\tfrac12$ tại nơi hàm tuyến tính cắt mức 0, tức tại $x=-\theta_0/\theta_1$, còn hệ số góc $\theta_1$ điều khiển độ dốc của đường cong tại điểm đó. Ta đặt các phân phối tiên nghiệm Gauss độc lập $\theta_j\sim\mathcal N(0,\tau^2)$ lên hệ số chặn và hệ số góc, với độ lệch chuẩn tiên nghiệm $\tau$. Theo quy tắc Bayes, phân phối hậu nghiệm tỷ lệ thuận với tích giữa hàm hợp lý của $n$ nhãn và phân phối tiên nghiệm:

<!--en:29d185d3-->
Tích trong ngoặc vuông là hàm hợp lý, còn thừa số hàm mũ là phân phối tiên nghiệm. Hằng số chuẩn hóa còn thiếu chính là **bằng chứng** $p(\mathcal D)=\int p(\mathcal D,\boldsymbol\theta)\,d\boldsymbol\theta$, một tích phân trên mọi vector tham số không có công thức dạng đóng. Ta ký hiệu vế phải là $\widetilde p(\boldsymbol\theta)=p(\mathcal D,\boldsymbol\theta)$, tức *hậu nghiệm chưa chuẩn hóa*, nhờ vậy phân phối hậu nghiệm đã chuẩn hóa đơn giản là $\widetilde p/p(\mathcal D)$.

<!--en:40dd6cec-->
Với tập dữ liệu xuyên suốt mục, ta lấy $n=20$ đầu vào rút đều từ đoạn $[0,4]$ rồi sinh nhãn từ vector tham số thật $\boldsymbol\theta^\star=(-3,1.5)$, có đường cong xác suất cắt mức $\tfrac12$ tại $x=2$ và tăng từ $\operatorname{sigmoid}(-3)\approx0.05$ tại $x=0$ lên $\operatorname{sigmoid}(3)\approx0.95$ tại $x=4$. Ta đặt phương sai tiên nghiệm bằng $\tau^2=4$. Với hai mươi điểm dữ liệu, phân phối hậu nghiệm vẫn đủ rộng để mọi hiệu ứng xấp xỉ trong mục này hiện lên rõ nét. Thay vì sinh tập dữ liệu mới ở mỗi lần chạy, ta cố định một mẫu hai mươi điểm tiêu biểu (được chọn là mẫu điển hình nhất trong số 1500 tập dữ liệu mô phỏng dựa trên các thống kê hậu nghiệm đo bên dưới) để có thể trích dẫn những con số tham chiếu cụ thể. Mọi bộ lấy mẫu khi chạy vẫn dùng luồng số ngẫu nhiên mới, nên kết quả của bộ lấy mẫu được báo cáo theo khoảng giá trị điển hình. Trong mã nguồn, hàm `log_joint` tính $\log\widetilde p$, dùng `logaddexp(0, z)` cho $\log(1+e^z)$ nhằm ngăn tràn trên khi logit lớn.

<!--en:2f12e9a6-->
### Gradient và ma trận Hesse

<!--en:6d4ca8a0-->
Nhiều phương pháp dưới đây dựa vào độ dốc và độ cong của $\log\widetilde p$, nên việc thiết lập sẵn chúng ngay từ đầu rất đáng công. Lấy đạo hàm từng số hạng log hợp lý $y_i\,\mathbf z_i^\top\boldsymbol\theta-\log(1+e^{\mathbf z_i^\top\boldsymbol\theta})$ cho ra $(y_i-p_i)\,\mathbf z_i$ với $p_i=\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)$, còn tiên nghiệm Gauss đóng góp $-\boldsymbol\theta/\tau^2$. Xếp chồng các hàng đầu vào $\mathbf z_i^\top$ thành ma trận $\mathbf Z$ kích thước $n\times2$, ta thu được gradient $\nabla\log\widetilde p(\boldsymbol\theta)=\mathbf Z^\top(\mathbf y-\mathbf p)-\boldsymbol\theta/\tau^2$. Ý nghĩa hình học của nó rất sáng tỏ: mỗi điểm huấn luyện đẩy nhẹ $\boldsymbol\theta$ dọc theo $\mathbf z_i$ tỷ lệ với phần dư dự đoán $y_i-p_i$, trong khi phân phối tiên nghiệm kéo nhẹ các tham số quay về gốc tọa độ. Lấy đạo hàm lần thứ hai cho ma trận Hesse âm

<!--en:cffc8b91-->
Ở đây số hạng dữ liệu là một ma trận Gram có trọng số của các đầu vào. Vì mỗi trọng số $p_i(1-p_i)\le\tfrac14$ đạt cực đại tại $p_i=\tfrac12$, những điểm mà mô hình phân vân nhất đóng góp nhiều độ cong nhất. Việc cộng thêm số hạng tiên nghiệm $\tau^{-2}\mathbf I$ nâng mọi trị riêng lên ít nhất $\tau^{-2}$, nên $\mathbf H(\boldsymbol\theta)$ xác định dương ngặt ở khắp nơi. Nhờ vậy hàm log-hậu nghiệm lõm ngặt và có điểm cực đại duy nhất. Ngay cả khi dữ liệu huấn luyện tách được tuyến tính, điểm cực đại đó vẫn hữu hạn bởi hàm log hợp lý không bao giờ dương trong khi số hạng phạt tiên nghiệm bậc hai giảm không giới hạn theo mọi hướng.

<!--en:8c12720e-->
Khi chỉ có hai tham số, viết tay các đạo hàm này rất nhẹ nhàng. Với những mô hình lớn hơn, ta chỉ cần lập trình $\log\widetilde p$ rồi để vi phân tự động cung cấp gradient và ma trận Hesse.

<!--en:da52d37e-->
Hãy để ý rằng mọi phương pháp trong mục này đều chỉ truy cập phân phối hậu nghiệm thông qua $\widetilde p$, dù là qua giá trị hàm, gradient hay ma trận Hesse của nó.

<!--en:7d140906-->
### Yếu vị hậu nghiệm và xấp xỉ Laplace

<!--en:26e0f3c2-->
Phép xấp xỉ đầu tiên và rẻ nhất được dựng trực tiếp trên một bài toán tối ưu mà ta đã biết cách giải. Đỉnh của phân phối hậu nghiệm chính là ước lượng MAP – phép khớp có phạt trong :numref:`sec_mdl-maximum_likelihood` – và phương pháp Newton $\boldsymbol\theta\leftarrow\boldsymbol\theta+\mathbf H(\boldsymbol\theta)^{-1}\nabla\log\widetilde p(\boldsymbol\theta)$ tìm tới đỉnh ấy chỉ sau vài bước lặp. Thêm đúng một lần tính ma trận Hesse nữa sẽ biến ước lượng điểm đó thành một phân phối Gauss.

<!--en:39b55646-->
Cụ thể, ta khớp một phân phối Gauss lấy tâm tại yếu vị (mode) $\boldsymbol\theta_{\mathrm{MAP}}$. Khai triển $\log\widetilde p$ tới bậc hai quanh $\boldsymbol\theta_{\mathrm{MAP}}$, với $\mathbf H=\mathbf H(\boldsymbol\theta_{\mathrm{MAP}})$, ta được

<!--en:7036c38f-->
Không có số hạng bậc nhất vì gradient triệt tiêu ngay tại đỉnh. Sai khác một hằng số cộng, vế phải chính là hàm log mật độ của phân phối Gauss có kỳ vọng $\boldsymbol\theta_{\mathrm{MAP}}$ và ma trận hiệp phương sai $\mathbf H^{-1}$. Do đó lấy hàm mũ hai vế cho ta **xấp xỉ Laplace** (Laplace approximation),

<!--en:3b37f64c-->
Để xấp xỉ này xác định tốt, $\log\widetilde p$ phải khả vi hai lần tại một đỉnh nằm trong miền xác định kèm ma trận Hesse âm $\mathbf H$ xác định dương; cả hai điều kiện đều thỏa mãn ở đây. Về trực giác, một đỉnh nhọn có độ cong lớn sẽ tạo ra phân phối Gauss hẹp có phương sai nhỏ. Phân phối Gauss này khớp đúng vị trí và độ cong cục bộ tại đỉnh của hậu nghiệm, ngoài ra không khớp thêm thông tin nào khác.

<!--en:faa0870f-->
Một ví dụ một chiều giúp nhìn thấy ngay hành vi này. Xét phân phối hậu nghiệm lệch $\mathrm{Gamma}(4,1)$ có mật độ chưa chuẩn hóa $\theta^3e^{-\theta}$ với $\theta>0$. Hàm log mật độ $3\log\theta-\theta$ có đạo hàm bậc nhất $3/\theta-1$ triệt tiêu tại yếu vị $\theta=3$, và âm đạo hàm bậc hai tại đó bằng $3/\theta^2=\tfrac13$. Vì thế xấp xỉ Laplace là $\mathcal N(3,3)$ với độ lệch chuẩn $\sqrt{3}\approx1.73$. Do phân phối hậu nghiệm chính xác có kỳ vọng $4$ và phương sai $4$, phân phối Gauss bị lệch quá xa sang trái, quá hẹp, thậm chí còn đặt $\Phi(-\sqrt3)\approx4.2\%$ khối lượng xác suất xuống dưới $\theta=0$ – vùng mà mật độ thật bằng không (:numref:`fig_mdl-prob-bayes-laplace`).

<!--en:a1d53f64-->
Áp dụng cùng phép tính đó cho đồng xu tung được 9 mặt ngửa và 4 mặt sấp dưới tiên nghiệm đều sẽ khôi phục lại đúng ước lượng hợp lý cực đại $9/13$ cùng sai số chuẩn $0.128$ từ :numref:`subsec_mdl-coin-error-bar`. Thật vậy, dưới tiên nghiệm phẳng, xấp xỉ Laplace đơn giản là ước lượng MLE đi kèm thanh sai số tiệm cận của nó (bài tập :exref:`ex_mdl-bayesian-computation-laplace-parameterization`).

<!--en:414bf299-->
![Xấp xỉ Laplace cho phân phối hậu nghiệm một chiều bị lệch, mật độ Gamma(4,1) có đỉnh tại 3. Bên trái: đường khớp bậc hai với hàm log mật độ khớp đúng giá trị, độ dốc và độ cong tại đỉnh nhưng không khớp gì khác. Bên phải: sau khi lấy hàm mũ, phân phối Gauss Laplace $\mathcal{N}(3,3)$ khớp đúng đỉnh nhưng bỏ lỡ độ lệch, đặt 4.2% khối lượng (vùng tô cam) tràn xuống dưới biên miền giá trị $\theta=0$ nơi mật độ hậu nghiệm bằng không, đồng thời đánh giá thấp phần đuôi phải; kỳ vọng thật bằng 4.](../img/mdl-prob-bayes-laplace.svg)

<!--en:1adf7a25-->
Lưu ý rằng bằng chứng chưa biết không hề xuất hiện trong phép tính: $\log p(\mathcal D)$ chỉ là hằng số cộng trong $\log p(\boldsymbol\theta\mid\mathcal D)$ nên biến mất ngay khi lấy đạo hàm. Tốt hơn nữa, lấy tích phân hàm mũ của vế phải trong :eqref:`eq_mdl-bayes-laplace-taylor` còn cho luôn một ước lượng của chính bằng chứng đó: $p(\mathcal D)\approx\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})(2\pi)^{d/2}\det(\mathbf H)^{-1/2}$ trong không gian $d$ chiều (bài tập :exref:`ex_mdl-bayesian-computation-evidence`).

<!--en:7f32260d-->
Vì chỉ sử dụng đạo hàm cục bộ tại một đỉnh duy nhất, xấp xỉ Laplace hoàn toàn mù trước độ lệch, đuôi nặng, biên của miền tham số cũng như các đỉnh phụ khác, đồng thời đặt tâm phân phối tại yếu vị thay vì tại kỳ vọng. Khả năng mở rộng theo số chiều cũng là vấn đề lớn: với mạng nơ-ron có $d$ tham số, $\mathbf H$ chứa tới $d^2$ phần tử, nên các ứng dụng thực tế thường chỉ giữ đường chéo của nó hoặc giới hạn xấp xỉ ở riêng tầng cuối cùng.

<!--en:a706f670-->
Trong mã nguồn, mười bước Newton xuất phát từ gốc tọa độ xác định xong vị trí đỉnh, và một phép nghịch đảo ma trận duy nhất trả về hiệp phương sai Laplace.

<!--en:0e9551ad-->
Yếu vị hậu nghiệm nằm tại $(-2.14,\,1.12)$, ứng với đường thẳng thoải hơn so với bộ tham số sinh dữ liệu $(-3,1.5)$. Độ lệch chuẩn Laplace bằng $1.00$ cho hệ số chặn và $0.46$ cho hệ số góc, đặt các giá trị thật ở cách đỉnh chưa đầy một độ lệch chuẩn trên từng tọa độ. Cũng hãy để ý hệ số tương quan âm rất mạnh $-0.86$: một đường thẳng dốc hơn buộc phải xuất phát thấp hơn để vẫn đi xuyên qua cùng đám mây điểm dữ liệu.

<!--en:7dc2464a-->
### Chuẩn tham chiếu trên lưới

<!--en:615237fb-->
Để biết xấp xỉ Laplace thực sự chính xác tới đâu, ta cần phân phối hậu nghiệm chính xác làm mốc chuẩn. Khi chỉ có hai tham số, ta có thể tính $\log\widetilde p$ trên một lưới mịn $m\times m$, trừ đi giá trị lớn nhất để giữ ổn định số, lấy hàm mũ rồi chuẩn hóa các trọng số để tổng bằng một. Trong không gian $d$ chiều, một mạng lưới như vậy cần $m^d$ lượt tính hàm, nên tích phân lưới thuần túy chỉ là chuẩn tham chiếu ở số chiều thấp. Ngay cả trong hai chiều ta cũng phải biết đặt khung lưới ở đâu: ta lấy tâm lưới tại $\boldsymbol\theta_{\mathrm{MAP}}$ và trải rộng bảy độ lệch chuẩn Laplace về mỗi phía, chỉ để sót phần đuôi không đáng kể bên ngoài.

<!--en:55ca50c1-->
Lưới mịn phơi bày độ lệch mà Laplace đã bỏ lỡ. Kỳ vọng hậu nghiệm của hệ số góc là $1.24$, nằm cao hơn ước lượng MAP ($1.12$) một phần tư độ lệch chuẩn hậu nghiệm, trong khi kỳ vọng của hệ số chặn là $-2.35$, nằm thấp hơn MAP một phần năm độ lệch chuẩn. Các độ lệch chuẩn Laplace bị hẹp hơn thực tế từ $4$ đến $5\%$, còn hệ số tương quan khớp tới hai chữ số. Sai số về độ rộng như vậy là khá nhẹ; sai khác đáng kể hơn nằm ở chỗ phân phối hậu nghiệm bị lệch về phía các đường thẳng dốc hơn, khiến kỳ vọng và yếu vị của nó không trùng nhau.

<!--en:30e37a9b-->
### Dự đoán thay thế trực tiếp và dự đoán hậu nghiệm

<!--en:b1e61987-->
Giờ ta đã có thể trả lời trực tiếp câu hỏi mở đầu. Dự đoán *thay thế trực tiếp* (plug-in) $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$ chỉ dựa vào duy nhất đỉnh MAP, trong khi dự đoán hậu nghiệm :eqref:`eq_mdl-bayes-predictive` lấy trung bình $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)$ trên toàn lưới theo các trọng số hậu nghiệm. Hãy so sánh hai dự đoán tại ba đầu vào kiểm tra $x_\star\in\{-3,2,7\}$ lần lượt nằm dưới, bên trong và phía trên miền dữ liệu huấn luyện, đặt cạnh khoảng chứa 90% dự đoán ở giữa của các vector tham số hợp lý.

<!--en:93c6f9b2-->
Bên trong miền huấn luyện tại $x_\star=2$, hai dự đoán ($0.524$ và $0.529$) khớp nhau trong phạm vi $0.01$, và các vector tham số hợp lý quét một dải vừa phải từ $0.32$ đến $0.74$. Ở xa bên ngoài dữ liệu tại $x_\star=-3$, khoảng 90% giữa của các dự đoán hợp lý trải rộng hơn ba bậc độ lớn, từ $4\times10^{-5}$ tới $0.09$, và dự đoán hậu nghiệm ($0.019$) cao gấp $4.6$ lần giá trị thay thế trực tiếp ($0.0041$). Tại $x_\star=7$, cùng hiện tượng khuếch đại ấy diễn ra đối với xác suất của nhãn $0$ ($0.017$ so với $0.003$). Vì những xác suất nằm sát $0$ hoặc $1$ như thế dễ so sánh nhất trên thang log-odds $\log\frac{P}{1-P}$, ta vẽ cả hai đường cong trên một miền rộng hơn kèm các điểm đầu vào huấn luyện đánh dấu dọc cạnh đáy.

<!--en:f40090dd-->
Trên thang log-odds, dự đoán thay thế trực tiếp đơn giản là đường thẳng $\theta_0+\theta_1x$. Bên trong đoạn $[0,4]$, đường dự đoán hậu nghiệm bám sát đường thẳng đó; ra khỏi miền dữ liệu huấn luyện, nó uốn cong ngược về phía không. Hai hiệu ứng ngược chiều nhau tạo nên khoảng cách này. Thứ nhất, kỳ vọng hậu nghiệm có hệ số góc dốc hơn ước lượng MAP, đẩy các dự đoán cực đoan ra *xa* mức $\tfrac12$ hơn. Thứ hai, phép lấy trung bình hàm sigmoid trên một dải phân tán của logit lại kéo dự đoán *về phía* $\tfrac12$: ở xa dữ liệu, những vector tham số hợp lý có độ dốc thoải hơn tạo ra xác suất lớn hơn vượt trội so với vector điển hình, và chính những xác suất lớn ấy chi phối giá trị trung bình.

<!--en:aac97208-->
Hiệu ứng nào thắng thế và thắng bao nhiêu? Một phép ước tính nhẩm nhanh cho biết quy mô của hiệu ứng lấy trung bình. Ở vùng xác suất nhỏ, $\operatorname{sigmoid}(a)\approx e^a$, nên xác suất dự đoán xấp xỉ trung bình hậu nghiệm của $e^a$ đối với logit $a=\mathbf z_\star^\top\boldsymbol\theta$. Nếu $a$ tuân theo phân phối Gauss có kỳ vọng $\mu$ và phương sai $s^2$, hàm sinh mômen của nó sẽ cho $\mathbb{E}[e^a]=e^{\mu+s^2/2}$, nâng log xác suất lên thêm $s^2/2$ so với giá trị tại kỳ vọng logit. Tại $x_\star=-3$, phép tính trên lưới cho $s^2/2=2.87$, dự đoán mức tăng gấp $e^{2.87}\approx18$ lần. Thế nhưng hệ số thực tế chỉ là $4.6$, tức tăng vỏn vẹn $1.51$ trên thang log. Vậy $1.36$ nat bị hụt đã biến đi đâu? Hai dòng cuối của đoạn mã trên lần theo từng bước chuyển từ dự đoán thay thế trực tiếp sang dự đoán hậu nghiệm:

<!--en:1d525b78-->
| bước chuyển tại $x_\star=-3$ | log xác suất | biến thiên |

<!--en:cf528004-->
| thay thế trực tiếp: logit tại yếu vị | $-5.49$ | |

<!--en:5be0ec2c-->
| kỳ vọng hậu nghiệm của logit | $-6.06$ | $-0.57$ |

<!--en:26d899a2-->
| cộng $s^2/2$ như với logit Gauss | $-3.19$ | $+2.87$ |

<!--en:333e3ef5-->
| lấy trung bình $e^a$ theo phân phối thật của logit | $-3.66$ | $-0.47$ |

<!--en:bbc246f9-->
| lấy trung bình $\operatorname{sigmoid}(a)$ thay vì $e^a$: dự đoán hậu nghiệm | $-3.98$ | $-0.32$ |

<!--en:2fcbe33e-->
Ba lượng hiệu chỉnh giảm giải thích trọn vẹn phần chênh lệch giữa $2.87$ và $1.51$. Thứ nhất, mức cộng $s^2/2$ xuất phát từ kỳ vọng của logit chứ không phải logit thay thế trực tiếp, mà kỳ vọng hậu nghiệm dốc hơn nên nằm thấp hơn $0.57$. Thứ hai, logit bị lệch chứ không thuần Gauss: nó kéo đuôi dài về phía các giá trị rất âm và có đuôi ngắn hơn về phía không – nơi trung bình của $e^a$ tập trung gần hết trọng lượng – làm gọt bớt $0.47$ nữa. Thứ ba, những vector chi phối giá trị trung bình có xác suất tại $x_\star=-3$ không còn quá nhỏ, khiến hàm sigmoid uốn thấp hơn $e^a$ và trừ nốt $0.32$ cuối cùng. Cộng lại vừa khít: $2.87-0.57-0.47-0.32=1.51$.

<!--en:cb044fdc-->
Vì vậy phép tính giả định Gauss là kim chỉ nam hữu ích hơn là quy luật chính xác tuyệt đối: nó chỉ đúng chiều biến thiên, đúng thang độ lớn sơ bộ và đúng dáng điệu tiệm cận theo $x_\star$. Cụ thể, phương sai của logit $\textrm{Var}(\theta_0)+2x_\star\textrm{Cov}(\theta_0,\theta_1)+x_\star^2\textrm{Var}(\theta_1)$ tăng bậc hai theo khoảng cách tới miền dữ liệu, trong khi độ dịch kỳ vọng chỉ tăng bậc nhất. Ở xa các đầu vào huấn luyện, số hạng phương sai tất yếu thắng thế, còn bên trong miền dữ liệu cả hai hiệu ứng đều không đáng kể (bài tập :exref:`ex_mdl-bayesian-computation-moderated-predictions`).

<!--en:1013a8a4-->
Xác suất dự đoán lớn hơn không nhất thiết nằm gần chân lý sinh dữ liệu hơn. Đường thẳng thật cho giá trị $\operatorname{sigmoid}(-3-1.5\cdot3)=\operatorname{sigmoid}(-7.5)\approx0.0006$ tại $x_\star=-3$, thấp hơn cả dự đoán thay thế trực tiếp lẫn dự đoán hậu nghiệm bởi hai mươi điểm dữ liệu chưa đủ ghim chặt hệ số góc và phân phối tiên nghiệm đã kéo nó co về 0. Xác suất thật đó vẫn nằm gọn trong khoảng hậu nghiệm 90%, đúng như dự đoán trên một tập dữ liệu điển hình. Phân phối dự đoán hậu nghiệm không tự nhận là biết tham số thật; đúng hơn, nó đưa ra xác suất chính xác của $y_\star=1$ sau khi lấy trung bình trên mọi vector tham số nhất quán với tiên nghiệm và hai mươi quan sát đã có. Phần còn lại của mục này giải quyết câu hỏi làm sao tính những trung bình như thế khi không gian tham số quá lớn không thể dựng lưới.

<!--en:92689905-->
## Lấy mẫu từ chối và lấy mẫu theo tầm quan trọng

<!--en:3279fdef-->
Xấp xỉ Laplace rất nhanh nhưng lại đặt tâm tại yếu vị và bỏ qua độ lệch. Nếu rút được các mẫu trực tiếp từ phân phối hậu nghiệm chính xác, trung bình thực nghiệm của chúng sẽ ước lượng gọn gàng mọi kỳ vọng hậu nghiệm, tự động nắm bắt cả độ lệch lẫn phần đuôi. Hai phương pháp trong mục này biến các mẫu rút từ một phân phối *đề xuất* (proposal) dễ tính $q$ thành các mẫu chính xác hoặc mẫu có trọng số từ phân phối hậu nghiệm, chỉ dựa vào tỷ số $\widetilde p/q$.

<!--en:3095c9b8-->
### Lấy mẫu từ chối

<!--en:f8945dc5-->
Bộ lấy mẫu chính xác đơn giản nhất rút các ứng viên từ $q$, giữ lại một phần và loại bỏ phần còn lại. Hãy chọn phân phối đề xuất $q$ dễ lấy mẫu và dễ tính mật độ, kèm hằng số $M$ sao cho $Mq(\boldsymbol\theta)\ge\widetilde p(\boldsymbol\theta)$ với mọi $\boldsymbol\theta$, tạo thành một đường bao nằm phía trên hậu nghiệm chưa chuẩn hóa. Với mỗi mẫu rút $\boldsymbol\theta\sim q$, ta giữ nó lại với xác suất

<!--en:df2d12f8-->
Về mặt hình học, xác suất chấp nhận chính là tỷ số giữa độ cao hàm mục tiêu và độ cao đường bao tại điểm đề xuất. Mọi mẫu được chấp nhận đều là mẫu chính xác tuân theo $p(\boldsymbol\theta\mid\mathcal D)$, và tỷ lệ chấp nhận tổng thể bằng $p(\mathcal D)/M$. Phép kiểm chứng chỉ mất hai dòng: một đề xuất rơi vào vùng vô cùng bé $d\boldsymbol\theta$ quanh $\boldsymbol\theta$ với xác suất $q(\boldsymbol\theta)\,d\boldsymbol\theta$ và được giữ lại với xác suất $a(\boldsymbol\theta)$, nên xác suất đồng thời để vừa rơi vào đó vừa được giữ lại bằng $\widetilde p(\boldsymbol\theta)\,d\boldsymbol\theta/M$. Lấy tích phân trên mọi $\boldsymbol\theta$ cho xác suất chấp nhận biên $\int\widetilde p/M=p(\mathcal D)/M$, và chia mật độ đồng thời cho xác suất biên này thu được mật độ có điều kiện của mẫu được giữ lại: $\widetilde p(\boldsymbol\theta)/p(\mathcal D)=p(\boldsymbol\theta\mid\mathcal D)$.

<!--en:267bcbee-->
Điểm mấu chốt là bằng chứng chưa biết chỉ xuất hiện trong tỷ lệ chấp nhận chứ không bao giờ nằm trong bản thân quy tắc chấp nhận hay bác bỏ. Nếu chọn chính phân phối tiên nghiệm làm đề xuất $q$, thì $\widetilde p/q$ đơn giản là hàm hợp lý và $M$ là giá trị cực đại của nó: ta rút các vector tham số từ phân phối tiên nghiệm rồi giữ lại mỗi mẫu với xác suất bằng hàm hợp lý của nó chia cho hợp lý cực đại.

<!--en:27b1ee9c-->
Để thấy lấy mẫu từ chối suy thoái nhanh thế nào khi dữ liệu dày lên, hãy xét đồng xu có 9 mặt ngửa và 4 mặt sấp dưới tiên nghiệm đều. Hàm hợp lý $\theta^9(1-\theta)^4$ đạt đỉnh tại $\theta=9/13$ với độ cao $M=(9/13)^9(4/13)^4\approx3.3\times10^{-4}$, trong khi bằng chứng là $p(\mathcal D)=\int_0^1\theta^9(1-\theta)^4\,d\theta=9!\,4!/14!\approx1.0\times10^{-4}$, cho tỷ lệ chấp nhận $0.305$. Nhân dữ liệu lên mười lần (90 mặt ngửa và 40 mặt sấp), tỷ lệ chấp nhận tụt xuống $0.10$; nhân lên một trăm lần, nó chỉ còn $0.03$. Vì bề rộng hậu nghiệm co lại theo $1/\sqrt n$ trong khi tiên nghiệm giữ cố định, tỷ lệ chấp nhận suy giảm theo $1/\sqrt n$ trong một chiều và theo $n^{-d/2}$ trong $d$ chiều. Một mô phỏng nhanh với 100 000 lần rút mẫu từ tiên nghiệm đều xác nhận ngay phép tính này.

<!--en:fe49fcb2-->
Hai rào cản nghiêm trọng hạn chế lấy mẫu từ chối trong thực tế. Thứ nhất, ta buộc phải biết một cận trên hợp lệ $M$, điều hiếm khi có sẵn ngoài các mô hình đơn giản. Thứ hai, ngay cả khi số quan sát trên mỗi tham số không đổi, tỷ lệ chấp nhận vẫn giảm ít nhất theo hàm mũ theo số chiều $d$.

<!--en:2dbf84a4-->
### Trọng số tầm quan trọng

<!--en:46c8db7a-->
Lấy mẫu từ chối vứt bỏ phần lớn số mẫu mà nó dày công sinh ra. Thay vì dùng tỷ số $w=\widetilde p/q$ để tung đồng xu loại bỏ ứng viên, ta có thể giữ lại toàn bộ các mẫu và gắn cho mỗi mẫu trọng số $w$. Để thấy vì sao cách này đúng, hãy biểu diễn kỳ vọng hậu nghiệm bất kỳ dưới dạng tỷ số hai tích phân rồi nhân và chia cho $q$ bên trong cả hai tích phân đó:

<!--en:dd7c4a0b-->
Mẫu số $\mathbb{E}_q[w]$ bằng đúng bằng chứng chưa biết $p(\mathcal D)=\int\widetilde p$, và ta không bao giờ cần tính tường minh hằng số chuẩn hóa vì cùng một hệ số nhân xuất hiện ở cả tử số lẫn mẫu số. Thay hai kỳ vọng bằng trung bình mẫu trên các lần rút $\boldsymbol\theta_1,\ldots,\boldsymbol\theta_N\sim q$ cho ta **lấy mẫu theo tầm quan trọng tự chuẩn hóa** (self-normalized importance sampling), $\sum_sw_sh(\boldsymbol\theta_s)/\sum_sw_s$. Theo luật số lớn, tỷ số này hội tụ về kỳ vọng hậu nghiệm chính xác khi $N\to\infty$, dù ở $N$ hữu hạn nó mang một độ chệch nhỏ vì là tỷ số của hai trung bình ngẫu nhiên. Do tích của nhiều thừa số hợp lý rất nhanh bị tràn dưới trong dấu phẩy động, ta luôn tính log trọng số và trừ đi log trọng số lớn nhất trước khi lấy hàm mũ, hệt như thủ thuật log-sum-exp. Khi $q$ là phân phối tiên nghiệm, trọng số tầm quan trọng rút gọn về chính hàm hợp lý: mỗi mẫu tiên nghiệm được đánh trọng số theo mức độ nó giải thích tốt dữ liệu quan sát.

<!--en:cd1210d6-->
### Cỡ mẫu hiệu dụng

<!--en:b1c35442-->
Giữ lại mọi mẫu không có nghĩa là mẫu nào cũng đóng góp ngang nhau. Một tập mẫu có trọng số mà trong đó chỉ một mẫu đơn lẻ ôm gần trọn tổng trọng số thì thực chất chỉ giá trị bằng đúng một mẫu, bất kể $N$ lớn tới đâu. Để định lượng hiện tượng này, ta định nghĩa **cỡ mẫu hiệu dụng** (effective sample size, ESS) từ các trọng số đã chuẩn hóa $\bar w_s=w_s/\sum_rw_r$:

<!--en:fb7dab73-->
Khi mọi trọng số bằng nhau ($\bar w_s=1/N$) thì $N_{\mathrm{eff}}=N$; khi một mẫu duy nhất chiếm trọn trọng số thì $N_{\mathrm{eff}}=1$. Nói một cách hình ảnh, ESS ước lượng xem tập mẫu có trọng số tương đương với bao nhiêu lần rút độc lập từ phân phối hậu nghiệm chính xác. Tuy nhiên, như ta sẽ thấy ngay sau đây, chỉ số này vẫn có thể đánh lừa ta theo hai cách rất đáng gờm.

<!--en:3e1b4251-->
**Mệnh đề.** Khi $N\to\infty$,

<!--en:ac0a96ed-->
trong đó $p$ là phân phối hậu nghiệm đã chuẩn hóa. Với cùng phân phối đề xuất $q$, hiệu suất giới hạn này luôn lớn hơn hoặc bằng tỷ lệ chấp nhận $p(\mathcal D)/M$ của lấy mẫu từ chối.

<!--en:0a0c04d1-->
**Chứng minh.** Chia cả tử và mẫu của :eqref:`eq_mdl-bayes-is-ess` cho $N^2$ cho ta $N_{\mathrm{eff}}/N=(\frac1N\sum_sw_s)^2/(\frac1N\sum_sw_s^2)$, rồi áp dụng luật số lớn cho cả hai trung bình cộng. Thay $w=p(\mathcal D)\,p/q$ dẫn tới $\mathbb{E}_q[w^2]=p(\mathcal D)^2\int p^2/q$ và $\mathbb{E}_q[w]=p(\mathcal D)$, thu được biểu thức theo phân kỳ $\chi^2$. Cuối cùng, vì $w\le M$ nên $\mathbb{E}_q[w^2]\le M\,\mathbb{E}_q[w]$, suy ra giới hạn trên tối thiểu bằng $\mathbb{E}_q[w]/M=p(\mathcal D)/M$. $\blacksquare$

<!--en:837ca066-->
Do đó ESS là thước đo thực nghiệm phản ánh mức độ khớp giữa $q$ và $p$. Ở giới hạn $N$ lớn, lấy mẫu theo tầm quan trọng giữ lại số mẫu hiệu dụng ít nhất ngang bằng số mẫu được chấp nhận trong lấy mẫu từ chối mà không bao giờ cần biết hằng số bao $M$. Quay lại bài toán đồng xu với đề xuất là tiên nghiệm đều, $\mathbb{E}_q[w^2]=\int_0^1\theta^{18}(1-\theta)^8\,d\theta$ cho tỷ lệ ESS giới hạn bằng $0.42$ so với tỷ lệ chấp nhận $0.305$ của lấy mẫu từ chối. Ta có thể tái sử dụng nguyên bộ mẫu đã rút ở ô mã bác bỏ và chỉ việc đánh trọng số lại thay vì vứt đi hai phần ba số mẫu.

<!--en:e11f396c-->
Công thức giới hạn cũng phơi bày sự sụp đổ đột ngột khi thang độ của phân phối đề xuất bị chọn sai. Với phân phối mục tiêu Gauss một chiều có độ lệch chuẩn $s_p$ và đề xuất Gauss đồng tâm có độ lệch chuẩn $s_q=rs_p$, tỷ lệ ESS giới hạn bằng $\sqrt{2r^2-1}/r^2$ (bài tập :exref:`ex_mdl-bayesian-computation-weight-ess`). Đường cong này đạt $0.83$ tại $r=0.8$, đạt đỉnh bằng $1$ khi $r=1$ rồi giảm thoai thoải xuống $0.66$ tại $r=2$ và $0.46$ tại $r=3$. Thế nhưng ngay khi $r\le1/\sqrt2$, nó sụp thẳng về 0 vì $\mathbb{E}_q[w^2]=\infty$. Một phân phối đề xuất quá hẹp thất bại thảm khốc hơn rất nhiều so với một đề xuất quá rộng.

<!--en:8647e334-->
Hai điều kiện bảo đảm đẳng thức lấy mẫu theo tầm quan trọng :eqref:`eq_mdl-bayes-importance` nghiệm đúng: $q(\boldsymbol\theta)>0$ tại mọi nơi $\widetilde p(\boldsymbol\theta)>0$, và $\mathbb{E}_q|wh|<\infty$. Để áp dụng được định lý giới hạn trung tâm và nhờ đó có thanh sai số cỡ $O(1/\sqrt N)$, ta cần thêm $\mathbb{E}_q[w^2]$ và $\mathbb{E}_q[w^2h^2]$ cùng hữu hạn. Ngay cả khi các điều kiện ấy thỏa mãn, giá trị ESS trên mẫu hữu hạn vẫn có thể lạc quan một cách nguy hiểm như :numref:`fig_mdl-prob-bayes-importance` minh họa.

<!--en:351a090f-->
![Lấy mẫu theo tầm quan trọng trên phân phối mục tiêu hai đỉnh bằng hai phân phối đề xuất khác nhau; các vạch đứng biểu diễn trọng số đã chuẩn hóa của 24 mẫu rút. Bên trái: đề xuất hẹp không bao giờ ghé tới đỉnh bên phải, nên các trọng số trông gần như đều nhau (ESS đạt 23 trên 24) dù ước lượng sai lệch nặng nề. Bên phải: đề xuất rộng hơn bao phủ cả hai đỉnh; các trọng số kém đều hơn (ESS đạt 17 trên 24) nhưng ước lượng chính xác hơn hẳn. ESS chỉ đo sự bất bình đẳng giữa các trọng số chứ không cho biết phân phối đề xuất đã tìm thấy hết khối lượng hậu nghiệm hay chưa.](../img/mdl-prob-bayes-importance.svg)

<!--en:0936512a-->
### Chọn phân phối đề xuất cho hậu nghiệm logistic

<!--en:2fec1000-->
Ta nên chọn phân phối đề xuất như thế nào cho hậu nghiệm hồi quy logistic? Hãy so sánh hai phân phối Gauss – tiên nghiệm với 20 000 mẫu rút và xấp xỉ Laplace với 5000 mẫu rút – bằng cách ghi lại tỷ lệ ESS trên tổng số mẫu, trọng số chuẩn hóa lớn nhất và sai số của kỳ vọng hậu nghiệm ước lượng được so với chuẩn lưới, đo theo đơn vị độ lệch chuẩn hậu nghiệm.

<!--en:44f1d12f-->
Dùng tiên nghiệm làm đề xuất chỉ thu được ESS khoảng 4% số mẫu rút, bởi phần lớn mẫu tiên nghiệm rơi vào vùng hàm hợp lý nhỏ không đáng kể. Hướng phân phối đề xuất thẳng vào vùng hậu nghiệm bằng phân phối Gauss Laplace nâng ESS lên vượt bậc: thông thường từ 80% đến 90% số mẫu có hiệu lực, dù thỉnh thoảng có lượt chạy tụt xuống thấp hơn nhiều. Cả hai đề xuất thường ước lượng kỳ vọng hậu nghiệm lệch không quá vài phần trăm độ lệch chuẩn hậu nghiệm so với chuẩn lưới, và hiếm khi sai quá $0.15$.

<!--en:0b19c230-->
Tuy vậy, đề xuất Laplace ẩn chứa một khiếm khuyết tinh vi mà con số ESS in ra trong một lần chạy điển hình không bao giờ tiết lộ. Ở xa gốc tọa độ, phần đuôi của hậu nghiệm bị chi phối bởi phân phối tiên nghiệm: dọc theo bất kỳ tia $\boldsymbol\theta=t\mathbf v$ nào, hàm log hợp lý giảm tối đa bậc nhất theo $t$ (bài tập :exref:`ex_mdl-bayesian-computation-posterior-tails`), trong khi log-tiên nghiệm giảm bậc hai theo $-t^2/(2\tau^2)$. Hệ quả là với đề xuất Gauss $\mathcal N(\mathbf m,\mathbf S)$, tích phân $\mathbb{E}_q[w^2]=\int\widetilde p^2/q$ phân kỳ bất cứ khi nào có một trị riêng của $\mathbf S$ nhỏ hơn $\tau^2/2=2$. Ở bài toán đang xét, cả hai trị riêng của hiệp phương sai Laplace (xấp xỉ $1.17$ và $0.05$) đều nằm sâu dưới mức $2$, nên các trọng số tầm quan trọng có phương sai vô hạn theo *mọi* hướng chứ không riêng một trục hẹp nào.

<!--en:d406ff38-->
Vì sao lượt chạy 5000 mẫu vừa rồi trông vẫn khỏe mạnh đến thế? Bởi vùng làm trọng số bùng nổ nằm cách tâm nhiều độ lệch chuẩn Laplace, nên phần lớn các lượt chạy 5000 mẫu không tình cờ bước trúng vào đó. Tuy nhiên, cứ vài lượt trong một trăm lượt chạy lại có một mẫu rơi xa hút gần trọn tổng trọng số và kéo ESS lao dốc. Một lần chạy đơn lẻ không thể phơi bày sự bất ổn này; chỉ có lặp lại nhiều lần hoặc phân tích giải tích phần đuôi mới phát hiện được. Hai biện pháp đơn giản khôi phục phương sai trọng số hữu hạn: thay phân phối Gauss bằng đề xuất Student-$t$ có đuôi nặng hơn (bài tập :exref:`ex_mdl-bayesian-computation-posterior-tails`), hoặc dùng *hỗn hợp phòng thủ* chẳng hạn $q=0.9\,\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},\mathbf H^{-1})+0.1\,\text{prior}$. Vì mật độ hỗn hợp luôn lớn hơn hoặc bằng một phần mười mật độ tiên nghiệm, mọi trọng số đều bị chặn trên bởi mười lần hàm hợp lý, vốn không bao giờ vượt quá $1$.

<!--en:5b7007f1-->
Lấy mẫu theo tầm quan trọng tự động khử bằng chứng chưa biết, nhưng vẫn đòi hỏi một phân phối đề xuất toàn cục duy nhất $q$ phủ kín toàn bộ hậu nghiệm. Trong không gian nhiều chiều, không phân phối toàn cục đơn giản nào gánh nổi việc đó.

<!--en:7b8ebcaf-->
## Monte Carlo chuỗi Markov

<!--en:c12186a0-->
Thay vì tìm kiếm một phân phối đề xuất toàn cục phủ kín toàn bộ hậu nghiệm, ta có thể thăm dò không gian tham số qua những bước dịch chuyển cục bộ, thiết kế một bước ngẫu nhiên lưu lại ở mỗi vùng theo thời gian tỷ lệ thuận với khối lượng hậu nghiệm của vùng đó. Bước ngẫu nhiên như vậy là một *chuỗi Markov*: trạng thái kế tiếp chỉ phụ thuộc vào trạng thái hiện tại thông qua một *quy tắc chuyển* $T(\boldsymbol\theta'\mid\boldsymbol\theta)$, tức xác suất đi từ $\boldsymbol\theta$ sang $\boldsymbol\theta'$. Một phân phối $\pi$ được gọi là *phân phối dừng* (stationary distribution) của chuỗi nếu khi trạng thái hiện tại tuân theo $\pi$ thì trạng thái kế tiếp cũng tuân theo $\pi$:

<!--en:dbc86a4f-->
trong đó dấu tổng chuyển thành tích phân đối với tham số liên tục. Mục tiêu của ta là xây dựng một quy tắc chuyển đơn giản nhận chính phân phối hậu nghiệm làm phân phối dừng.

<!--en:0c305597-->
### Quy tắc Metropolis

<!--en:124a16e9-->
Thuật toán Metropolis dựng một chuỗi như thế từ bất kỳ phân phối đề xuất đối xứng nào thỏa mãn $g(\boldsymbol\theta'\mid\boldsymbol\theta)=g(\boldsymbol\theta\mid\boldsymbol\theta')$, chẳng hạn một bước nhảy Gauss cục bộ $\boldsymbol\theta'=\boldsymbol\theta+\mathbf L\boldsymbol\epsilon$. Từ trạng thái hiện tại $\boldsymbol\theta$, ta đề xuất ứng viên $\boldsymbol\theta'\sim g(\cdot\mid\boldsymbol\theta)$. Nếu ứng viên có mật độ hậu nghiệm cao hơn hoặc bằng, tức $\widetilde p(\boldsymbol\theta')\ge\widetilde p(\boldsymbol\theta)$, ta luôn di chuyển sang $\boldsymbol\theta'$. Nếu bước đó đi xuống đồi, ta chấp nhận nó với xác suất $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$, còn nếu không thì đứng nguyên tại $\boldsymbol\theta$. Điều cốt yếu là mỗi đề xuất bị từ chối phải lặp lại trạng thái hiện tại, và bản sao lặp lại đó được tính làm trạng thái kế tiếp của chuỗi (:numref:`fig_mdl-prob-bayes-metropolis`).

<!--en:2429edc3-->
![Bước ngẫu nhiên Metropolis trên các đường đồng mức hậu nghiệm. Từ ô vuông xuất phát, mỗi bước đề xuất một dịch chuyển cục bộ: các bước đi lên đồi luôn được chấp nhận (đường nối liền), các bước đi xuống đồi được chấp nhận theo xác suất, còn những đề xuất bị bác bỏ (dấu chéo) giữ chuỗi đứng yên thêm một bước nữa. Về lâu dài, tỷ lệ thời gian lưu lại ở bất kỳ vùng nào khớp đúng với khối lượng hậu nghiệm của vùng đó.](../img/mdl-prob-bayes-metropolis.svg)

<!--en:13fe41c9-->
Hastings :cite:`Hastings.1970` tổng quát hóa quy tắc này cho các đề xuất bất đối xứng bằng cách nhân tỷ số mật độ với thừa số hiệu chỉnh $g(\boldsymbol\theta\mid\boldsymbol\theta')/g(\boldsymbol\theta'\mid\boldsymbol\theta)$ nhằm bù trừ thiên lệch hướng của phân phối đề xuất. Khi đó ứng viên được chấp nhận với xác suất

<!--en:667a55e3-->
Những bước hướng tới các trạng thái mà phân phối đề xuất hiếm khi ghé thăm được chấp nhận dễ dàng hơn, và khi $g$ đối xứng thì thừa số hiệu chỉnh bằng $1$. Một lần nữa, bằng chứng chưa biết tự giản ước trong tỷ số giữa hai giá trị $\widetilde p$.

<!--en:ccde05db-->
Chuỗi nhỏ nhất có thể minh họa rõ vì sao việc tính cả các lần từ chối là bắt buộc. Xét hai trạng thái có phân phối mục tiêu $\pi=(\tfrac14,\tfrac34)$ cùng đề xuất đối xứng luôn gợi ý trạng thái *còn lại*. Từ trạng thái $1$, tỷ số mục tiêu bằng $3$ nên chuỗi luôn nhảy sang trạng thái $2$. Từ trạng thái $2$, tỷ số bằng $\tfrac13$ nên chuỗi nhảy về trạng thái $1$ với xác suất $\tfrac13$ và ở lại trạng thái $2$ với xác suất $\tfrac23$. Viết ma trận chuyển với các hàng ứng với trạng thái hiện tại, ta kiểm tra trực tiếp được tính dừng:

<!--en:c4b83b45-->
Nếu vứt bỏ các lần từ chối và chỉ ghi nhận những bước di chuyển được chấp nhận, dãy trạng thái sẽ đơn thuần luân phiên $2, 1, 2, 1$, cho phân phối $(\tfrac12,\tfrac12)$ thay vì $(\tfrac14,\tfrac34)$. Chính những lần lặp lại tại trạng thái $2$ sau khi từ chối mới trao cho trạng thái $2$ đúng trọng lượng của nó (:numref:`fig_mdl-prob-bayes-two-state`).

<!--en:bf95b399-->
![Chuỗi Metropolis hai trạng thái với mục tiêu $\pi=(1/4,3/4)$. Dòng xác suất chảy từ trạng thái 1 sang trạng thái 2 là $\frac14\cdot1$, còn dòng chảy ngược về là $\frac34\cdot\frac13$; cả hai đều bằng $1/4$, nên tỷ lệ chiếm giữ $(1/4,3/4)$ được bảo toàn ở mọi bước. Khuyên tự lặp biểu diễn các bước bị bác bỏ từ trạng thái 2; nếu chỉ ghi lại các bước được chấp nhận thì kết quả sẽ sai thành $(1/2,1/2)$.](../img/mdl-prob-bayes-two-state.svg)

<!--en:73c56569-->
### Cân bằng chi tiết và tính dừng

<!--en:0b78695d-->
:numref:`fig_mdl-prob-bayes-two-state` nắm bắt trọn cơ chế cốt lõi đứng sau Metropolis–Hastings: trong một bước, khối lượng xác suất chảy từ trạng thái $1$ sang trạng thái $2$ bằng đúng khối lượng chảy ngược lại, nên không trạng thái nào thu thêm hay mất bớt xác suất. Khi trạng thái cân bằng từng đôi này nghiệm đúng cho mọi cặp trạng thái, phân phối mục tiêu chắc chắn là phân phối dừng. Nếu bạn chỉ chọn nhớ một kết quả lý thuyết duy nhất trong mục này thì hãy nhớ mệnh đề sau.

<!--en:973278d7-->
**Mệnh đề.** Nếu một quy tắc chuyển thỏa mãn *cân bằng chi tiết* (detailed balance),

<!--en:7acaadf4-->
thì $\pi$ là phân phối dừng của chuỗi. Hơn nữa, chuỗi Metropolis–Hastings thỏa mãn cân bằng chi tiết với $\pi\propto\widetilde p$.

<!--en:961c1997-->
**Chứng minh.** Lấy tổng hai vế của :eqref:`eq_mdl-bayes-detailed-balance` theo $\boldsymbol\theta$ cho ra vế trái của :eqref:`eq_mdl-bayes-stationary`, trong khi vế phải rút gọn thành $\pi(\boldsymbol\theta')\sum_{\boldsymbol\theta}T(\boldsymbol\theta\mid\boldsymbol\theta')=\pi(\boldsymbol\theta')$ vì tổng xác suất chuyển đi từ $\boldsymbol\theta'$ bằng $1$. Với khẳng định thứ hai, cân bằng chi tiết hiển nhiên đúng khi $\boldsymbol\theta'=\boldsymbol\theta$. Khi $\boldsymbol\theta'\ne\boldsymbol\theta$, chuyển dịch xảy ra khi và chỉ khi $\boldsymbol\theta'$ vừa được đề xuất vừa được chấp nhận, nên

<!--en:46fba1f1-->
biểu thức này đối xứng thấy rõ đối với $\boldsymbol\theta$ và $\boldsymbol\theta'$. Vì hằng số chuẩn hóa của $\pi$ tự giản ước bên trong $\alpha$, ta có thể thay $\pi$ bằng $\widetilde p$. $\blacksquare$

<!--en:efd6d385-->
Bước đại số then chốt nằm ở việc đưa $\pi g$ vào bên trong phép lấy cực tiểu, làm lộ rõ tính đối xứng ngay tức khắc. Trên không gian trạng thái liên tục, khối lượng điểm tại các bước bị bác bỏ cần xử lý cẩn thận hơn đôi chút (bài tập :exref:`ex_mdl-bayesian-computation-mh-acceptance`).

<!--en:17537c07-->
Riêng tính dừng chưa đủ bảo đảm chuỗi hội tụ về $\pi$ từ một điểm xuất phát tùy ý. Chuỗi còn phải có khả năng đi tới mọi vùng mang khối lượng hậu nghiệm dương và không được tuần hoàn tất định giữa các vùng. Dưới hai điều kiện nhẹ nhàng ấy, tỷ lệ thời gian dài hạn mà chuỗi lưu lại ở bất kỳ vùng nào sẽ hội tụ về xác suất hậu nghiệm của vùng đó.

<!--en:d23f8352-->
Lập trình thuật toán Metropolis chỉ tốn vài dòng mã. Dưới đây ta định hình phân phối đề xuất Gauss bằng nhân tử Cholesky của hiệp phương sai Laplace, $\mathbf L\mathbf L^\top=\mathbf H^{-1}$.

<!--en:3f21c814-->
Ta khởi chạy bốn chuỗi độc lập dài 12 000 bước từ các điểm đầu phân tán rộng gấp đôi phân phối Gauss Laplace, $\boldsymbol\theta_{\mathrm{MAP}}+2\mathbf L\boldsymbol\epsilon$, với bước đề xuất cỡ $1.1\,\mathbf L\boldsymbol\epsilon$. Vì các trạng thái đầu vẫn còn nhớ vị trí khởi phát của từng chuỗi, ta loại bỏ 2000 bước lặp đầu tiên của mỗi chuỗi – tức giai đoạn *khởi động* (warm-up) – trước khi tính các giá trị trung bình.

<!--en:6caf92ff-->
Khoảng một nửa tổng số đề xuất được chấp nhận trên mọi chuỗi. Hãy nhớ rằng chính quy tắc chấp nhận Metropolis chứ không phải phân phối đề xuất Gauss mới quyết định phân phối dừng, nên một đề xuất có hình dạng kém phù hợp chỉ làm chuỗi chạy chậm lại chứ không gây chệch kết quả.

<!--en:b096b003-->
### Chẩn đoán độ trộn của chuỗi Markov

<!--en:c308e2ac-->
Khác với các mẫu độc lập, những trạng thái liên tiếp trong chuỗi Markov có tương quan với nhau, và chuỗi nào cũng bắt đầu ngay tại điểm ta khởi tạo. Trước khi đặt niềm tin vào bất kỳ trung bình nào tính từ chuỗi, ta đặt ba câu hỏi chẩn đoán và trả lời từng câu bằng một thước đo cụ thể.

<!--en:fda0e09e-->
*Các chuỗi đã quên điểm xuất phát và hội tụ về cùng một phân phối hay chưa?* Bằng mắt thường, đồ thị vết (trace plot) của từng chuỗi giúp nhận ra hiện tượng kẹt cứng hoặc trôi dạt, còn chỉ số $\widehat R$ định lượng mức bất đồng giữa các chuỗi. Cho nhiều chuỗi mà mỗi chuỗi gồm $N$ trạng thái, gọi $W$ là trung bình các phương sai nội chuỗi và $B$ là $N$ nhân với phương sai giữa các trung bình chuỗi. Khi đó

<!--en:69baab83-->
Tử số ước lượng tổng phương sai hậu nghiệm và có xu hướng ước lượng cao hơn thực tế chừng nào các chuỗi còn tách rời nhau, trong khi $W$ lại ước lượng thấp hơn chừng nào mỗi chuỗi mới thăm dò được một mảnh nhỏ của hậu nghiệm. Do đó $\widehat R$ so sánh hai ước lượng phương sai và tiến dần về $1$ khi các chuỗi trộn lẫn vào nhau. Trong thực hành, ta tính **$\widehat R$ tách đôi** bằng cách cắt đôi mỗi chuỗi thành hai nửa trước tiên, để ngay cả một chuỗi đơn lẻ đang trôi dạt cũng hiện lên thành hai nửa chuỗi bất đồng với nhau. Việc chỉ số này nằm trong phạm vi $0.01$ quanh $1$ là điều kiện cần trước khi tin dùng kết quả, dù tự thân nó không bao giờ là điều kiện đủ: nếu tất cả các chuỗi cùng bỏ sót một đỉnh ở xa thì chúng vẫn vui vẻ đồng thuận với nhau.

<!--en:6f702770-->
*Các trạng thái có tương quan này thực sự đáng giá bằng bao nhiêu mẫu rút độc lập?* Gọi $\rho_k$ là hệ số tự tương quan giữa các trạng thái cách nhau $k$ bước. Thời gian tự tương quan tích hợp $\kappa=1+2\sum_{k\ge1}\rho_k$ đếm xem bao nhiêu bước chuỗi mang lượng thông tin ngang một mẫu độc lập. Hệ quả là $c$ chuỗi dài $N$ trạng thái mang lại cỡ mẫu hiệu dụng $N_{\mathrm{eff}}=cN/\kappa$, giữ nguyên ý nghĩa và ký hiệu như trong lấy mẫu theo tầm quan trọng.

<!--en:a3055de2-->
Mô hình tương quan chuỗi đơn giản nhất là quá trình tự hồi quy bậc nhất AR(1), cho bởi $x_t=\phi x_{t-1}+\varepsilon_t$ với nhiễu độc lập $\varepsilon_t$ và $|\phi|<1$: ở mỗi bước chuỗi giữ lại tỷ lệ $\phi$ giá trị ngay trước đó. Tự tương quan độ trễ $k$ của nó bằng $\rho_k=\phi^k$, dẫn tới

<!--en:528dfd5e-->
Tại $\phi=0.9$, ta có $\kappa=19$, nghĩa là 10 000 trạng thái chỉ tương đương khoảng 530 mẫu độc lập; tại $\phi=0.99$, $\kappa=199$, chỉ còn vỏn vẹn khoảng 50 mẫu độc lập.

<!--en:e8f26ee2-->
Vì các hệ số tự tương quan ước lượng ở độ trễ rất lớn bị nhiễu chi phối, bản lập trình của ta gom chúng thành từng cặp liên tiếp $\rho_{2k}+\rho_{2k+1}$ và cắt cụt tổng ngay tại cặp âm đầu tiên. Các thư viện suy luận chuyên dụng còn tinh chỉnh sâu hơn cả hai phép chẩn đoán, dùng $\widehat R$ chuẩn hóa theo hạng và tách riêng cỡ mẫu hiệu dụng cho phần thân cùng phần đuôi của phân phối.

<!--en:96064404-->
*Kỳ vọng hậu nghiệm ước lượng được chính xác tới mức nào?* Theo định lý giới hạn trung tâm cho chuỗi Markov, **sai số chuẩn Monte Carlo** (MCSE) của ước lượng kỳ vọng hậu nghiệm bằng độ lệch chuẩn hậu nghiệm chia cho $\sqrt{N_{\mathrm{eff}}}$.

<!--en:e6ba25a8-->
Hãy đưa các chẩn đoán này vào thử nghiệm thực tế. Nếu thanh sai số của ta được hiệu chuẩn tốt, trung bình MCMC từ bốn chuỗi phải nằm cách kỳ vọng lưới chính xác trong khoảng một MCSE. Ta đồng thời kiểm tra xem thời gian tự tương quan đo được $\kappa$ của hệ số góc khớp sát tới đâu với công thức AR(1) tính tại tự tương quan độ trễ 1 là $\rho_1$.

<!--en:caddfb1c-->
Đồ thị vết của 600 bước lặp đầu tiên sau giai đoạn khởi động đối với hệ số góc khép lại bộ kiểm tra chẩn đoán.

<!--en:f9785364-->
Các chỉ số chẩn đoán đều rất sạch: $\widehat R$ tách đôi nằm trong khoảng $0.01$ quanh $1$, và bốn đường vết đan xen khít vào nhau. ESS xấp xỉ một phần mười trong tổng số 40 000 trạng thái giữ lại, cho $\kappa\approx10$, khớp ngay với dự đoán AR(1) từ tự tương quan độ trễ 1 là $\rho_1\approx0.8$. Đáng yên tâm nhất là trung bình MCMC chỉ lệch khỏi kỳ vọng lưới chính xác khoảng một MCSE, xác nhận ước lượng bất định của ta phản ánh đúng sai số ước lượng thực tế.

<!--en:6954678e-->
### Thang đề xuất và các chế độ trộn thất bại

<!--en:9760e788-->
Tỷ lệ chấp nhận là con số dễ in ra nhất từ một lượt chạy Metropolis, song đứng một mình nó hầu như chẳng nói lên điều gì. Hãy chạy lại bốn chuỗi trên khi đặt thang đề xuất bằng $0.05$ và bằng $10$ thay vì $1.1$. Trước khi nhìn kết quả, hãy dừng lại đôi chút và thử đoán xem thái cực nào tạo ra ít mẫu hiệu dụng hơn.

<!--en:29da28e0-->
Với cỡ bước tí hon (thang $0.05$), khoảng 97% đề xuất được chấp nhận, thế nhưng $\widehat R$ vọt lên cao hơn hẳn $1.01$ và 40 000 bước lặp chỉ mang lại vài chục mẫu hiệu dụng vì mỗi bước hầu như dậm chân tại chỗ. Với cỡ bước khổng lồ (thang $10$), chỉ khoảng 2% đề xuất được chấp nhận khiến chuỗi bị kẹt lặp đi lặp lại cùng một trạng thái suốt những quãng dài, dù vậy nó vẫn thu được vài trăm mẫu hiệu dụng. Cỡ bước tối ưu nằm thoải mái ở khoảng giữa hai thái cực này (bài tập :exref:`ex_mdl-bayesian-computation-proposal-scale`). Căn bản hơn, bước ngẫu nhiên mù chỉ đi lên đồi nhờ may rủi, trái lại một đề xuất được dẫn đường bởi gradient của $\log\widetilde p$ sẽ chủ động trôi về phía đỉnh cao. Những bước dịch chuyển có thông tin gradient như vậy xuất phát từ động lực học Langevin (:numref:`sec_mdl-langevin-sampling`), và phiên bản có hiệu chỉnh Metropolis của chúng được phát triển trong Bài tập :exref:`ex_mdl-bayesian-computation-mala`.

<!--en:90c551e8-->
## Suy luận biến phân

<!--en:c92e716d-->
Các phương pháp lấy mẫu phải ước lượng lại từ đầu cho mỗi kỳ vọng hậu nghiệm mới và luôn mang theo nhiễu Monte Carlo. *Suy luận biến phân* (variational inference) đi theo một con đường khác hẳn từ gốc: biến bài toán tính tích phân thành bài toán tối ưu hóa. Ta chọn một họ phân phối dễ tính $q_\psi$ được đánh chỉ số bởi tham số biến phân $\psi$, tối ưu hóa $\psi$ sao cho $q_\psi$ xấp xỉ phân phối hậu nghiệm sát nhất có thể, rồi tính các kỳ vọng dưới $q_\psi$ bằng công thức dạng đóng hoặc bằng cách lấy mẫu độc lập cực nhanh.

<!--en:64feb52c-->
### Cận dưới bằng chứng

<!--en:daa3fcfc-->
Để tối ưu hóa $q_\psi$, ta cần một hàm mục tiêu đo độ gần với phân phối hậu nghiệm mà không đòi hỏi hằng số chuẩn hóa chưa biết $p(\mathcal D)$. May mắn thay, ta đã thiết lập sẵn một hàm mục tiêu như vậy trong :numref:`sec_mdl-latent-em-elbo`, nơi một phân phối xấp xỉ $q$ trên biến tiềm ẩn tạo ra một cận dưới cho hàm log bằng chứng với phần chênh lệch đúng bằng phân kỳ KL. Xem vector tham số $\boldsymbol\theta$ là biến tiềm ẩn và tập dữ liệu $\mathcal D$ là quan sát sẽ cho lại chính đẳng thức đó:

<!--en:b34126f5-->
Vì phân kỳ KL luôn không âm, $\mathcal L(\psi)$ chính là **cận dưới bằng chứng** (evidence lower bound, ELBO) của $q_\psi$,

<!--en:0bd810cb-->
Do hai số hạng ở vế phải của :eqref:`eq_mdl-bayes-elbo-gap` có tổng bằng hằng số cố định $\log p(\mathcal D)$, mỗi đơn vị tăng thêm ở $\mathcal L(\psi)$ làm giảm $D_{\textrm{KL}}(q_\psi\,\|\,p(\cdot\mid\mathcal D))$ đi đúng một đơn vị. Do đó cực đại hóa ELBO theo $\psi$ hoàn toàn tương đương với cực tiểu hóa phân kỳ KL, trong đó bằng chứng chưa biết tự rơi ra ngoài như một hằng số cộng. Mọi số hạng bên trong kỳ vọng đều tính được theo từng điểm, và bản thân kỳ vọng dễ dàng ước lượng được nhờ các mẫu rút từ $q_\psi$.

<!--en:ecfac8d0-->
### Chiều của phân kỳ KL

<!--en:4f863e79-->
Hãy để ý thứ tự hai đối số trong :eqref:`eq_mdl-bayes-elbo-gap`: suy luận biến phân cực tiểu hóa $D_{\textrm{KL}}(q\|p)=\int q\log(q/p)$, tức phân kỳ KL *ngược* với $q$ đứng ở vị trí đầu tiên. Vì hàm dưới dấu tích phân bùng nổ tại mọi nơi $q>0$ trong khi $p\approx0$, KL ngược phạt rất nặng nếu $q$ đặt khối lượng xác suất vào vùng mà hậu nghiệm không có. Hệ quả là $q$ co rút khỏi các vùng mật độ thấp và có xu hướng khóa chặt vào một đỉnh đơn lẻ: KL ngược mang tính *tìm đỉnh* (mode-seeking). Ngược lại, phân kỳ *thuận* $D_{\textrm{KL}}(p\|q)=\int p\log(p/q)$ phạt những vùng nơi $p>0$ nhưng $q\approx0$, buộc $q$ phải căng rộng để trùm lên toàn bộ khối lượng của hậu nghiệm: KL thuận mang tính *bao phủ khối lượng* (mass-covering). Đối với họ phân phối Gauss, cực tiểu hóa KL thuận đơn giản là khớp đúng kỳ vọng và hiệp phương sai chính xác của hậu nghiệm, nhưng muốn tính nó ta lại cần lấy kỳ vọng dưới phân phối hậu nghiệm khó tính $p$, trong khi KL ngược chỉ cần lấy kỳ vọng dưới $q$. :numref:`fig_mdl-prob-bayes-kl-modes` đối chiếu hai hành vi này trên một phân phối mục tiêu hai đỉnh.

<!--en:c14a657c-->
![Chiều của phân kỳ KL quyết định kiểu sai lệch khi họ xấp xỉ quá đơn giản. Trên phân phối mục tiêu hai đỉnh, phân phối Gauss theo KL ngược do suy luận biến phân tìm ra khóa chặt vào một đỉnh duy nhất và đánh giá thấp độ bất định, trong khi phân phối Gauss theo KL thuận phủ trùm cả hai đỉnh và đặt đỉnh của chính nó ngay giữa thung lũng mật độ thấp ngăn cách hai đỉnh.](../img/mdl-prob-bayes-kl-modes.svg)

<!--en:7c40c745-->
### Phép khớp Gauss trường trung bình

<!--en:67e31f22-->
Họ biến phân đơn giản nhất là phân phối Gauss *trường trung bình* (mean-field) $q=\mathcal N(\mathbf m,\operatorname{diag}(\mathbf s^2))$, mô hình hóa các tham số như những biến độc lập. Để tính gradient của ELBO theo $\mathbf m$ và $\log\mathbf s$, ta tái tham số hóa mỗi mẫu rút dưới dạng $\boldsymbol\theta=\mathbf m+\mathbf s\odot\boldsymbol\epsilon$ với $\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I)$. Vì phân phối nhiễu không phụ thuộc vào tham số biến phân nên ta đưa được phép lấy gradient vào bên trong dấu kỳ vọng (:numref:`subsec_mdl-stochastic-gradient-estimators`). Đại lượng entropy $-\mathbb{E}_q[\log q]$ bằng $\sum_j\log s_j$ sai khác một hằng số cộng, mang lại các công thức gradient không chệch

<!--en:382bc2fe-->
trong đó vector $\mathbf 1$ xuất hiện khi lấy đạo hàm entropy $\sum_j\log s_j$ theo $\log\mathbf s$. Gradient thứ nhất dịch chuyển kỳ vọng đi lên vùng mật độ cao theo trung bình; gradient thứ hai giãn rộng $q$ cho tới khi lực đẩy hướng ra ngoài của entropy cân bằng với độ cong hướng xuống của hậu nghiệm. Trước khi chạy bộ tối ưu trên hậu nghiệm logistic, ta có thể dự đoán chính xác kết quả bằng cách giải trọn vẹn trường hợp mục tiêu là phân phối Gauss.

<!--en:14adc6fc-->
**Mệnh đề.** Với phân phối mục tiêu Gauss $p=\mathcal N(\boldsymbol\mu,\boldsymbol\Lambda^{-1})$ có ma trận độ chính xác $\boldsymbol\Lambda$, phân phối Gauss trường trung bình cực tiểu hóa $D_{\textrm{KL}}(q\|p)$ có kỳ vọng $\boldsymbol\mu$ và các phương sai $s_j^2=1/\Lambda_{jj}$, tức chính các phương sai *có điều kiện* của mục tiêu. Trong không gian hai chiều có hệ số tương quan $\rho$, mỗi $s_j$ bằng $\sqrt{1-\rho^2}$ nhân với độ lệch chuẩn biên thật sự.

<!--en:8f33faeb-->
**Chứng minh.** Bỏ qua các hằng số không phụ thuộc vào $q$, ta có $D_{\textrm{KL}}(q\|p)=-\sum_j\log s_j+\tfrac12\mathbb{E}_q[(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Lambda(\boldsymbol\theta-\boldsymbol\mu)]$. Vì các tọa độ độc lập dưới $q$ với kỳ vọng $m_j$ và phương sai $s_j^2$, mọi số hạng chéo trong phần dao động đều triệt tiêu khi lấy kỳ vọng, chỉ còn lại $\sum_j\Lambda_{jj}s_j^2+(\mathbf m-\boldsymbol\mu)^\top\boldsymbol\Lambda(\mathbf m-\boldsymbol\mu)$. Do $\boldsymbol\Lambda$ xác định dương nên dạng toàn phương theo $\mathbf m$ đạt cực tiểu tại $\mathbf m=\boldsymbol\mu$. Cho đạo hàm theo $s_j$ bằng không, $-1/s_j+\Lambda_{jj}s_j=0$, ta thu được $s_j^2=1/\Lambda_{jj}$. Với $d=2$, nghịch đảo ma trận hiệp phương sai $2\times2$ cho $1/\Lambda_{jj}=\sigma_j^2(1-\rho^2)$, trong đó $\sigma_j$ là độ lệch chuẩn biên. $\blacksquare$

<!--en:863a0819-->
Một phân phối Gauss đường chéo không thể xoay các trục của nó để nghiêng theo một phân phối hậu nghiệm có tương quan, và dưới KL ngược nó phải chịu phạt rất nặng nếu tràn vào các góc có mật độ thấp. Vì thế nó co hẹp về bề rộng của một lát cắt có điều kiện xuyên qua hậu nghiệm thay vì giữ toàn bộ bề rộng biên (:numref:`fig_mdl-prob-bayes-mean-field`). Lưu ý rằng sự co hẹp này là hệ quả đặc thù của việc kết hợp một họ phân tích nhân tử với KL ngược: nếu khớp một phân phối Gauss đầy đủ hiệp phương sai bằng chính hàm mục tiêu ELBO đó lên mục tiêu Gauss thì nó khôi phục lại phân phối gốc hoàn toàn không sai số. Trong ví dụ hồi quy logistic của ta, $\rho=-0.86$, nên mệnh đề dự đoán các độ lệch chuẩn trường trung bình sẽ chỉ bằng khoảng $\sqrt{1-0.86^2}=0.51$ lần độ lệch chuẩn biên thật sự, tức hẹp đi gần một nửa.

<!--en:6e36d1c7-->
![Các phân phối Gauss đường chéo khớp trên một hậu nghiệm Gauss có tương quan với độ lệch chuẩn $(1,0.5)$ và hệ số tương quan $\rho=-0.85$, vẽ dưới dạng các elip 2 độ lệch chuẩn. Vì họ phân tích nhân tử không thể xoay nghiêng, KL ngược (màu cam) co lại theo bề rộng có điều kiện bằng $\sqrt{1-\rho^2}\approx0.53$ lần độ lệch chuẩn biên, trong khi KL thuận (màu xanh lá) bảo toàn bề rộng biên nhưng tràn sang các vùng mật độ thấp.](../img/mdl-prob-bayes-mean-field.svg)

<!--en:dc890e46-->
Hãy kiểm chứng dự đoán này bằng tính toán số. Ta khởi tạo tại xấp xỉ Laplace rồi chạy 3000 bước lặp tăng gradient ngẫu nhiên dùng :eqref:`eq_mdl-bayes-vi-gradients`, mỗi bước rút 256 mẫu tái tham số hóa cùng tốc độ học giảm theo $1/\sqrt t$. Lấy trung bình 1000 điểm lặp cuối giúp làm mượt nhiễu tối ưu hóa, cho phép đối chiếu trực tiếp các độ lệch chuẩn khớp được với dự đoán của mệnh đề dựa trên hệ số tương quan lưới $\rho$.

<!--en:d364ff39-->
Kỳ vọng trường trung bình rơi vào khoảng một phần mười độ lệch chuẩn hậu nghiệm quanh kỳ vọng lưới, trong khi các độ lệch chuẩn của nó co xuống còn khoảng một nửa bề rộng thật, khớp với dự đoán giải tích ($0.54$ và $0.25$) trong phạm vi $2\%$. Bộ tối ưu đã hội tụ gọn gàng, nên phần sai khác còn lại hoàn toàn đến từ họ biến phân bị bó hẹp. Những họ giàu biểu diễn hơn như Gauss hiệp phương sai đầy đủ, mô hình hỗn hợp hay dòng chuẩn hóa (normalizing flow) sẽ khép kín khoảng cách ấy với chi phí tính toán cao hơn. Hãy luôn ghi nhớ rằng giá trị ELBO đã hội tụ chỉ xác nhận quá trình tối ưu hóa đã hoàn tất *bên trong họ phân phối đã chọn*; tự thân nó không bao giờ chứng nhận rằng họ phân phối ấy thực sự khớp tốt với phân phối hậu nghiệm.

<!--en:d6c685d9-->
## So sánh các phương pháp

<!--en:b6570dc9-->
Đến đây chúng ta đã có bốn phép xấp xỉ khác hẳn nhau cho cùng một phân phối hậu nghiệm. Một đồ thị duy nhất đặt cả bốn cạnh nhau trên hàm mật độ biên của hệ số góc $\theta_1$: đường cong lưới chính xác, hai phân phối Gauss của Laplace và trường trung bình, cùng biểu đồ tần suất của các mẫu Metropolis.

<!--en:9720b015-->
Biểu đồ tần suất Metropolis bám sát phân phối hậu nghiệm chính xác, kể cả độ lệch của nó. Đường cong Laplace đặt tâm tại yếu vị nằm lệch sang trái so với kỳ vọng thật và hơi hẹp hơn đôi chút. Phân phối Gauss trường trung bình chỉ rộng bằng khoảng một nửa mật độ biên chính xác, đồng thời do cách xây dựng nên báo cáo hệ số tương quan bằng không so với giá trị thật $\rho=-0.86$.

<!--en:6d216921-->
| Phương pháp | Biểu diễn | Chẩn đoán chính | Chế độ thất bại đặc trưng |

<!--en:7df88fb5-->
| Lưới | các điểm có trọng số trên mạng lưới | khối lượng sát mép lưới | chi phí $m^d$ trong không gian $d$ chiều |

<!--en:0a3449ff-->
| Laplace | một phân phối Gauss đặt tại đỉnh | đối chiếu với mẫu rút | độ lệch, đuôi, biên miền giá trị, các đỉnh khác |

<!--en:ae394a3e-->
| Lấy mẫu từ chối | các mẫu chính xác độc lập | tỷ lệ chấp nhận | tỷ lệ tụt theo $n^{-d/2}$; cần biết cận $M$ |

<!--en:608328f8-->
| Lấy mẫu theo tầm quan trọng | các mẫu độc lập có trọng số | ESS trọng số, trọng số lớn nhất, chạy lặp | đề xuất đuôi nhẹ hoặc đặt lệch vị trí |

<!--en:4bcf8211-->
| MCMC | các mẫu hậu nghiệm có tương quan | đồ thị vết, $\widehat R$ tách đôi, ESS, MCSE | trộn chậm, bỏ sót các đỉnh chưa ghé tới |

<!--en:d64da247-->
| Suy luận biến phân | thành viên tối ưu trong một họ hàm | đối chiếu với mẫu rút | họ hàm quá hẹp; $q$ nhân tử hóa quá tự tin |

<!--en:9ca29cf6-->
Trong thực tế bạn nên chọn phương pháp nào? Khi chỉ có vài tham số, hãy dùng lưới. Với phân phối hậu nghiệm trơn và một đỉnh, xấp xỉ Laplace cho đáp số sơ bộ rất nhanh đồng thời cung cấp một phân phối đề xuất khởi đầu tốt. Khi một kỳ vọng đòi hỏi thanh sai số đáng tin cậy, hãy dùng MCMC đi kèm bộ ba chẩn đoán của nó. Suy luận biến phân tỏa sáng khi bước xấp xỉ hậu nghiệm phải nằm lồng bên trong một vòng lặp tối ưu hóa lớn hơn, miễn là bạn luôn nhớ rằng các họ nhân tử hóa đánh giá thấp độ bất định. Vì cả hai phép xấp xỉ Gauss đều không tự kèm theo cơ chế kiểm tra độ chính xác nội tại, cả hai đều nên được kiểm chứng chéo bằng một bộ lấy mẫu bất cứ khi nào khả thi.

<!--en:0793fe94-->
Cũng cần thẳng thắn về giới hạn quy mô: không phương pháp nào trong bốn phương pháp trên mở rộng trơn tru lên toàn bộ phân phối hậu nghiệm tham số của một mạng nơ-ron lớn. Các trọng số tầm quan trọng sụp đổ khi số chiều tăng, MCMC bước ngẫu nhiên cần ngày càng nhiều bước cho mỗi mẫu độc lập, ma trận Hesse đầy đủ có tới $d^2$ phần tử, còn $q$ trường trung bình đánh giá thấp độ bất định theo đúng hệ số tương quan mà ta vừa chứng minh. Tệ hơn nữa, các đối xứng kiến trúc của mạng nơ-ron nhân bản mọi yếu vị hậu nghiệm qua từng phép hoán vị và đảo dấu các nút ẩn (bài tập :exref:`ex_mdl-bayesian-computation-two-modes`).

<!--en:2a594ba3-->
Đối với các mạng lớn, câu trả lời thông dụng nhất cho bài toán mở đầu mục này lại đơn giản hơn cả bốn phương pháp trên. Ta huấn luyện cùng một kiến trúc mạng vài lần từ các khởi tạo ngẫu nhiên khác nhau rồi lấy trung bình các xác suất dự đoán. Một *tổ hợp mạng sâu* (deep ensemble) như vậy :cite:`Lakshminarayanan.Pritzel.Blundell.2017` là ước lượng Monte Carlo thô cho dự đoán hậu nghiệm :eqref:`eq_mdl-bayes-predictive`, trong đó một nắm nhỏ các mạng huấn luyện độc lập đóng thế cho các mẫu hậu nghiệm. Mỗi lần chạy hội tụ vào một đỉnh khác nhau nên trung bình tổ hợp bắc qua được nhiều đỉnh – điều mà một phép khớp Laplace hay trường trung bình đơn lẻ không làm được. Ở những vùng các thành viên bất đồng với nhau, thường là xa dữ liệu huấn luyện, dự đoán trung bình sẽ bớt tự tin thái quá. Tuy nhiên, các thành viên này không phải mẫu hậu nghiệm chuẩn xác, và cũng không có gì bảo đảm chúng đáng được gán trọng số bằng nhau. Sai số của chúng còn tương quan với nhau nên việc tăng thêm thành viên chỉ giúp ích tới một ngưỡng nhất định: với hệ số tương quan từng đôi $\rho$, phương sai của trung bình tổ hợp không bao giờ hạ xuống thấp hơn tỷ lệ $\rho$ phương sai của một thành viên đơn lẻ (bài tập :exref:`ex_mdl-random-variables-using-textrmvar-x-y` trong :numref:`sec_mdl-joint-distributions`).

<!--en:b69318d0-->
Dẫu vậy, những tư tưởng cốt lõi của mục này vẫn liên tục tái xuất khắp học sâu ở mọi nơi một phân phối chỉ biết sai khác hằng số chuẩn hóa. Cận dưới bằng chứng dùng để huấn luyện bộ tự mã hóa biến phân :cite:`Kingma.Welling.2014` (:numref:`sec_diffusion-latent`) – nơi mạng mã hóa xuất ra $q$ – cũng như các mô hình khuếch tán rời rạc (:numref:`sec_diffusion-discrete`). Trọng số tầm quan trọng và cỡ mẫu hiệu dụng cho phép các phương pháp gradient chính sách tái sử dụng quỹ đạo cũ (:numref:`sec_ppo`). Còn các phân phối đề xuất có dẫn đường bằng gradient, khi lược bỏ bước chấp nhận–bác bỏ, trở thành các bộ lấy mẫu Langevin vận hành những mô hình sinh dựa trên hàm điểm (:numref:`sec_diffusion-denoising`). Cuối cùng, mọi phương pháp lấy mẫu đều trả về một trung bình thực nghiệm trên hữu hạn lần rút mẫu; mục tiếp theo đặt câu hỏi các trung bình mẫu hữu hạn như thế tập trung chặt tới mức nào quanh kỳ vọng của chúng khi các lần rút mẫu độc lập với nhau.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:8a485d4e-->
Huấn luyện mô hình về một vector tham số duy nhất đối xử với ước lượng điểm ấy như thể ta đã biết chắc chắn nó đúng tuyệt đối. Ở xa dữ liệu huấn luyện, các vector tham số hợp lý có thể bất đồng hàng bậc độ lớn, và phép lấy trung bình trên chúng trong phân phối dự đoán hậu nghiệm có thể làm dịch chuyển xác suất biến cố hiếm đi vài lần. Muốn tính trung bình đó, ta phải lấy tích phân theo một phân phối hậu nghiệm chỉ biết sai khác hằng số chuẩn hóa. Cả bốn phương pháp trong mục này đều lách qua hằng số chưa biết bằng cách chỉ thao tác với các tỷ số hoặc hiệu số nơi hằng số ấy tự triệt tiêu: độ cong cục bộ tại đỉnh (Laplace), tỷ số mật độ $\widetilde p/q$ (lấy mẫu từ chối và lấy mẫu theo tầm quan trọng), tỷ số chấp nhận $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$ (Metropolis–Hastings) và hàm mục tiêu tối ưu chỉ lệch khỏi phân kỳ KL ngược một hằng số (suy luận biến phân). Các bộ lấy mẫu mang theo công cụ chẩn đoán tích hợp sẵn (ESS trọng số cho lấy mẫu theo tầm quan trọng, cùng $\widehat R$ tách đôi, thời gian tự tương quan $\kappa$ và MCSE cho MCMC), trong khi các phép xấp xỉ Gauss buộc phải được kiểm tra đối chiếu với mẫu rút. Dù suy luận Bayes đầy đủ vẫn bất khả thi trên các mạng nơ-ron lớn, cận dưới bằng chứng, trọng số tầm quan trọng và động lực học Langevin sẽ quay trở lại xuyên suốt cuốn sách mỗi khi ta làm việc với các phân phối chưa chuẩn hóa.

<!--en:2294243a-->
## Bài tập

<!--en:5840c830-->
1. **Quy tắc chấp nhận Metropolis–Hastings.** Xác suất chấp nhận :eqref:`eq_mdl-bayes-mh` biến bất kỳ phân phối đề xuất nào thành một chuỗi nhắm tới phân phối hậu nghiệm.
    1. Trên không gian trạng thái liên tục, hạt nhân chuyển có phần mật độ $g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')$ cùng một khối lượng điểm (nguyên tử) đặt ngay tại trạng thái hiện tại $\boldsymbol\theta$ có độ lớn $r(\boldsymbol\theta)=1-\int g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')\,d\boldsymbol\theta'$, chính là xác suất bị từ chối. Hãy chứng minh phân phối hậu nghiệm là phân phối dừng khi tính cả nguyên tử khối lượng này. *Gợi ý:* nguyên tử đóng góp $\pi(\boldsymbol\theta')r(\boldsymbol\theta')$ vào mật độ tại $\boldsymbol\theta'$ sau một bước.
    1. Một bộ lấy mẫu độc lập đề xuất $\boldsymbol\theta'\sim q$ bất kể trạng thái hiện tại là gì. Hãy chứng minh xác suất chấp nhận của nó bằng $\min(1,w(\boldsymbol\theta')/w(\boldsymbol\theta))$ với trọng số tầm quan trọng $w$ của :eqref:`eq_mdl-bayes-importance`. Chuỗi sẽ hành xử ra sao sau khi bước tới một trạng thái có trọng số lớn hơn vượt trội so với trọng số của các đề xuất điển hình?
    1. Quy tắc Barker chấp nhận một đề xuất đối xứng với xác suất $\widetilde p(\boldsymbol\theta')/(\widetilde
       p(\boldsymbol\theta)+\widetilde p(\boldsymbol\theta'))$. Hãy chứng minh quy tắc này thỏa mãn cân bằng chi tiết. Viết ma trận chuyển của nó cho chuỗi hai trạng thái trong bài học và chỉ ra rằng chuỗi Metropolis di chuyển thường xuyên hơn từ cả hai trạng thái. Với chuỗi hai trạng thái, tự tương quan của mọi hàm theo trạng thái đều có dạng $\rho_k=\lambda^k$, trong đó $\lambda$ là trị riêng thứ hai của ma trận chuyển. Hãy tính $\lambda$ và $\kappa=(1+\lambda)/(1-\lambda)$ cho cả hai quy tắc. Quy tắc nào cho sai số Monte Carlo nhỏ hơn với cùng số bước chạy? *Gợi ý:* quy tắc Barker cho hai phần tử ngoài đường chéo là $3/4$ và $1/4$, so với $1$ và $1/3$ của Metropolis.
   :exlabel:`ex_mdl-bayesian-computation-mh-acceptance`

<!--en:dbfc9132-->
1. [code] **Thang đề xuất.** Hàm `run_chains` nhân thừa số Cholesky của `laplace_cov` với một hệ số thang, bằng $1.1$ trong bài học.
    1. Hãy quét hệ số thang qua tập $\{0.05,0.2,0.5,1.1,1.7,2.4,3,10\}$, giữ nguyên 12 000 bước mỗi chuỗi cùng giai đoạn khởi động. Với mỗi giá trị, ghi lại tỷ lệ chấp nhận, chỉ số tách đôi $\widehat R$ và giá trị ESS nhỏ nhất từ `chain_ess` chia cho tổng $48{,}000$ lượt tính hàm log đồng thời của cả bốn chuỗi. Vẽ đồ thị ESS trên mỗi lượt tính hàm theo tỷ lệ chấp nhận. Trên khoảng tỷ lệ chấp nhận nào chỉ số ESS trên mỗi lượt tính hàm giữ được trong phạm vi một nửa so với mức cực đại của nó?
    1. Với mục tiêu là phân phối Gauss chuẩn tắc $d$ chiều và đề xuất $\mathcal N(\boldsymbol\theta,(\ell^2/d)\mathbf I)$, :citet:`Roberts.Gelman.Gilks.1997` chứng minh rằng khi $d\to\infty$ hiệu suất đạt cực đại tại $\ell\approx2.38$, nơi tỷ lệ chấp nhận xấp xỉ $0.234$. Hậu nghiệm logistic nằm gần xấp xỉ Laplace của nó nên nhân tử Cholesky biến nó thành xấp xỉ chuẩn tắc. Kết quả lý thuyết này gợi ý hệ số thang bằng bao nhiêu cho $d=2$? Hệ số thang tốt nhất trong phép quét của bạn cùng tỷ lệ chấp nhận tương ứng so với giá trị gợi ý đó như thế nào?
    1. Những chỉ số chẩn đoán nào trong bài học phát cảnh báo đối với lượt chạy có thang $0.05$? Tỷ lệ chấp nhận có nằm trong số đó không? Kỳ vọng hậu nghiệm của lượt chạy ấy cách kỳ vọng lưới bao xa nếu đo theo đơn vị MCSE của chính nó?
   :exlabel:`ex_mdl-bayesian-computation-proposal-scale`

<!--en:b3a197bb-->
1. **Xấp xỉ Laplace và cách tham số hóa.** Một đồng xu cho kết quả 9 mặt ngửa và 4 mặt sấp. Dưới tiên nghiệm đều, phân phối hậu nghiệm của xác suất ra mặt ngửa $\theta$ là $\mathrm{Beta}(10,5)$, có kỳ vọng $2/3$, độ lệch chuẩn $0.118$ và khoảng $95\%$ trung tâm $[0.419,0.872]$.
    1. Xấp xỉ Laplace :eqref:`eq_mdl-bayes-laplace` theo tham số $\theta$ có kỳ vọng $9/13$ và độ lệch chuẩn $0.128$ như đã tính trong bài học. Hãy tìm khoảng $95\%$ trung tâm của nó và xác suất mà nó đặt ra bên ngoài đoạn $[0,1]$.
    1. Trong tham số log-odds $\eta=\log(\theta/(1-\theta))$, mật độ hậu nghiệm tỷ lệ với $\operatorname{sigmoid}(\eta)^{10}(1-\operatorname{sigmoid}(\eta))^5$, bởi định thức Jacobi $d\theta/d\eta=\theta(1-\theta)$ cộng thêm một đơn vị đếm vào mỗi phía. Hãy chứng minh đỉnh của nó nằm tại $\eta=\log2$, tính độ cong của hàm log mật độ tại đó và ánh xạ khoảng $95\%$ trung tâm của xấp xỉ Laplace quay ngược về $\theta$.
    1. Phép xấp xỉ nào trong hai phép trên gần với phân phối hậu nghiệm chính xác hơn? Vì sao xấp xỉ Laplace lại phụ thuộc vào cách chọn tham số hóa, trong khi xác suất hậu nghiệm chính xác của một biến cố chẳng hạn $\theta>1/2$ lại không phụ thuộc?
   :exlabel:`ex_mdl-bayesian-computation-laplace-parameterization`

<!--en:66c19aae-->
1. [code] **Điều tiết dự đoán.** ● Dưới xấp xỉ Laplace :eqref:`eq_mdl-bayes-laplace`, logit $a=\mathbf z_\star^\top\boldsymbol\theta$ tại đầu vào kiểm tra với $\mathbf z_\star=(1,x_\star)^\top$ tuân theo phân phối Gauss có kỳ vọng $\mu_a=\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}}$ và phương sai $s_a^2=\mathbf z_\star^\top\mathbf H^{-1}\mathbf z_\star$. Xấp xỉ probit $\operatorname{sigmoid}(a)\approx\Phi(\lambda a)$ với $\lambda^2=\pi/8$, trong đó $\Phi$ là hàm phân phối tích lũy chuẩn tắc, biến tích phân dự đoán :eqref:`eq_mdl-bayes-predictive` thành biểu thức dạng đóng :cite:`MacKay.1992`.
    1. Hãy chứng minh rằng $\mathbb{E}[\Phi(\lambda a)]=\Phi\bigl(\lambda\mu_a/\sqrt{1+\lambda^2s_a^2}\bigr)$ với $a\sim\mathcal N(\mu_a,s_a^2)$. *Gợi ý:* viết $\Phi(\lambda a)$ thành $P(U\le\lambda a)$ với biến chuẩn tắc độc lập $U$. Từ đó kết luận dự đoán có điều tiết $\operatorname{sigmoid}\bigl(\mu_a/\sqrt{1+\pi s_a^2/8}\bigr)$ luôn nằm giữa $\operatorname{sigmoid}(\mu_a)$ và $1/2$.
    1. Hãy tính các dự đoán có điều tiết tại $x_\star\in\{-3,2,7\}$ từ `theta_map` và `laplace_cov`, rồi so sánh với giá trị thay thế trực tiếp và giá trị dự đoán hậu nghiệm mà lượt chạy in ra.
    1. Hãy tính ba đại lượng tại cùng các đầu vào đó: dự đoán thay thế trực tiếp $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$, dự đoán tại kỳ vọng hậu nghiệm $\operatorname{sigmoid}(\mathbf z_\star^\top\mathbb{E}[\boldsymbol\theta\mid\mathcal D])$ và dự đoán hậu nghiệm $\mathbb{E}[\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)\mid\mathcal D]$. Trong hai bước chuyển – từ đỉnh sang kỳ vọng tham số và từ kỳ vọng tham số sang trung bình hàm dự đoán – bước nào đẩy dự đoán ra xa $1/2$ và bước nào kéo dự đoán lại gần mức đó? Vì sao cả hai bước đều nhỏ tại $x_\star=2$ nhưng lại đáng kể tại $x_\star=-3$ hoặc $x_\star=7$? Điều này hàm ý gì đối với việc dùng xấp xỉ Laplace để làm dịu các dự đoán quá tự tin?
   :exlabel:`ex_mdl-bayesian-computation-moderated-predictions`

<!--en:c3417d5d-->
1. [code] **Dự đoán ESS trọng số.** ● Theo mệnh đề trong bài học, tỷ số $N_{\mathrm{eff}}/N$ tiến tới $(\mathbb{E}_q[w])^2/\mathbb{E}_q[w^2]$ khi số mẫu rút $N$ tăng lớn.
    1. Cho phân phối mục tiêu đã chuẩn hóa là $\mathcal N(\mu,s_p^2)$ và phân phối đề xuất là $\mathcal N(\nu,s_q^2)$ trong một chiều, đặt $r=s_q/s_p$. Hãy chứng minh rằng khi $s_q^2>s_p^2/2$,

       $$\frac{\mathbb{E}_q[w^2]}{(\mathbb{E}_q[w])^2}=\frac{r^2}{\sqrt{2r^2-1}}\exp\!\left(\frac{(\mu-\nu)^2}{2s_q^2-s_p^2}\right),$$

       và tỷ số này bằng vô cùng khi $s_q^2\le s_p^2/2$. Giá trị $r$ nào cực tiểu hóa tỷ số trên khi $\mu=\nu$?
    1. Hãy xấp xỉ phân phối hậu nghiệm bằng tích các phân phối Gauss độc lập lấy kỳ vọng và độ lệch chuẩn từ lưới, bỏ qua tương quan để tỷ số trên nhân tử hóa qua từng tọa độ. Dự đoán ESS của 20 000 mẫu rút từ đề xuất tiên nghiệm rồi đối chiếu với giá trị in ra. Lặp lại cho hai đề xuất tiên nghiệm với $\tau=0.5$ và $\tau=10$: gán biến `prior_var` nhận giá trị $=\tau^2$ trong ô mã mô hình, chạy lại tới ô mã lấy mẫu theo tầm quan trọng rồi so sánh dự đoán với kết quả đo. Nhân tử nào trong công thức khiến tiên nghiệm hẹp trở thành đề xuất tồi, và nhân tử nào khiến tiên nghiệm rộng trở thành đề xuất tồi?
    1. Dưới cùng phép xấp xỉ đó, ở những tọa độ nào trong lượt chạy của bạn phân phối đề xuất $\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},0.3\,\mathbf I)$ có phương sai trọng số vô hạn? Hãy chạy mười lần với 5000 mẫu rút mỗi lần và ghi lại ESS, trọng số chuẩn hóa lớn nhất cùng kỳ vọng hậu nghiệm ước lượng được. Vì sao một lần chạy cho ước lượng trông có vẻ hợp lý vẫn không chứng minh được phân phối đề xuất đã thỏa đáng?
    1. Lấy mẫu từ chối từ phân phối tiên nghiệm giữ lại một mẫu với xác suất $L(\boldsymbol\theta)/\max L$, trong đó $L$ là hàm hợp lý và $\max L$ là giá trị của nó tại ước lượng hợp lý cực đại (hoặc supremum bằng 1 nếu dữ liệu tách được). Hãy đo tỷ lệ chấp nhận trên tập dữ liệu hiện tại và trên tập dữ liệu có số điểm gấp mười lần. Giải thích sự suy giảm theo $n$ thông qua thể tích của hậu nghiệm, đồng thời so sánh tỷ lệ đó với tỷ lệ ESS của lấy mẫu theo tầm quan trọng dùng cùng tiên nghiệm.
   :exlabel:`ex_mdl-bayesian-computation-weight-ess`

<!--en:36facba3-->
1. [code] **Ước lượng bằng chứng.** ● Gọi $q$ là phân phối đề xuất đã chuẩn hóa, đặt $w=p(\mathcal D,\boldsymbol\theta)/q(\boldsymbol\theta)$ và $\hat Z_N=\frac1N\sum_{s=1}^Nw(\boldsymbol\theta_s)$ cho các mẫu rút độc lập $\boldsymbol\theta_s\sim q$.
    1. Hãy chứng minh $\hat Z_N$ là ước lượng không chệch của $p(\mathcal D)$ và $\mathbb{E}[\log\hat Z_N]\le\log p(\mathcal D)$. Chỉ ra rằng $\mathbb{E}[\log\hat Z_1]$ chính là ELBO :eqref:`eq_mdl-bayes-vi-elbo` của $q$ và $\mathbb{E}[\log\hat Z_N]$ là hàm không giảm theo $N$ :cite:`Burda.Grosse.Salakhutdinov.2016`.
    1. Hàm `log_joint` lược bỏ hằng số chuẩn hóa $-\log(2\pi\tau^2)$ của tiên nghiệm hai chiều. Hãy cộng hằng số này vào rồi tính $\log p(\mathcal D)$ theo ba cách: lấy tổng mật độ trên lưới nhân với diện tích một ô lưới, dùng $\hat Z_N$ với 5000 mẫu rút từ đề xuất Laplace và dùng công thức bằng chứng Laplace $\log\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})+\log2\pi-\tfrac12\log\det\mathbf H$. Ước lượng Laplace cho $p(\mathcal D)$ thường thấp hơn vài phần trăm, tương đương khoảng $0.04$ trên thang $\log p(\mathcal D)$. Đặc điểm nào của hậu nghiệm quan sát thấy ở ô mã lưới giải thích dấu sai lệch này?
    1. Hãy ước lượng ELBO của xấp xỉ Laplace và của phép khớp trường trung bình bằng $10^5$ mẫu rút từ mỗi phân phối, kèm báo cáo MCSE của từng ước lượng. Theo :eqref:`eq_mdl-bayes-elbo-gap`, khoảng cách giữa $\log p(\mathcal D)$ và ELBO của $q$ đúng bằng $D_{\textrm{KL}}(q\|p(\cdot\mid\mathcal D))$. Hãy so sánh hai phân phối Gauss thông qua phân kỳ này.
   :exlabel:`ex_mdl-bayesian-computation-evidence`

<!--en:7397c8b0-->
1. [code] **Phân phối hậu nghiệm hai đỉnh.** ● Năm mươi quan sát được sinh theo $y_i\sim\mathcal N(\theta^2,1)$ với giá trị thật $\theta=1$, và $\theta$ mang tiên nghiệm $\mathcal N(0,4)$. Hàm hợp lý chỉ phụ thuộc vào $\theta$ qua $\theta^2$, giống hệt việc hàm mất mát của mạng nơ-ron không đổi khi các trọng số đi vào, hệ số điều chỉnh và các trọng số đi ra của một nút ẩn $\tanh$ đồng loạt đổi dấu. Vì thế phân phối hậu nghiệm đối xứng qua phép biến đổi $\theta\mapsto-\theta$.
    1. Hãy tính phân phối hậu nghiệm trên một lưới một chiều. Báo cáo $\mathbb{E}[\theta\mid\mathcal D]$, $\mathbb{E}[\theta^2\mid\mathcal D]$ cùng tỷ số giữa mật độ hậu nghiệm tại $\theta=0$ và giá trị tại một đỉnh.
    1. Hãy chứng minh rằng phân phối Gauss cực tiểu hóa phân kỳ thuận $D_{\textrm{KL}}(p\|q)$ khớp đúng kỳ vọng và phương sai của $p$. Phân phối Gauss này đặt đỉnh của nó ở đâu đối với hậu nghiệm đang xét, và điểm đó hợp lý tới mức nào dưới $p$?
    1. Hãy khớp ba xấp xỉ cục bộ: xấp xỉ Laplace tại đỉnh dương, phân phối Gauss một chiều khớp bằng thuật toán tăng ELBO của ô mã biến phân khởi đầu tại $m=0.5$, và bốn chuỗi Metropolis với độ lệch chuẩn đề xuất $0.2$ khởi phát tại $\theta\in\{0.5,1,1.5,2\}$. Sau đó chạy lại bốn chuỗi từ $\theta\in\{-2,-0.5,0.5,2\}$. Những phương pháp nào chỉ báo cáo một đỉnh duy nhất? Ở từng lượt chạy, những chẩn đoán nào ($\widehat R$ tách đôi và ESS đối với các chuỗi, giá trị ELBO đối với phép khớp biến phân) phát hiện ra vấn đề?
    1. Những kỳ vọng hậu nghiệm nào vẫn được một xấp xỉ đơn đỉnh ước lượng đúng? Một mạng có $h$ nút ẩn $\tanh$ mang phép đổi dấu nói trên ở từng nút ẩn cộng thêm $h!$ phép hoán vị giữa các nút ẩn (bài tập :exref:`ex_mdl-maximum-likelihood-relu-symmetries`). Dưới tiên nghiệm Gauss đẳng hướng, phân phối hậu nghiệm của mạng có bao nhiêu bản sao tương đương của mỗi đỉnh? Điều này gợi ý gì về việc xấp xỉ hậu nghiệm của mạng nơ-ron bằng một trong các phương pháp của mục này?
   :exlabel:`ex_mdl-bayesian-computation-two-modes`

<!--en:c17f3a86-->
1. [code] **Phần đuôi của hậu nghiệm logistic.** ●● Định lý giới hạn trung tâm cho lấy mẫu theo tầm quan trọng đòi hỏi mômen bậc hai của trọng số phải hữu hạn. Đề xuất Laplace trong ô mã lấy mẫu theo tầm quan trọng thường đạt ESS khá cao. Xuyên suốt bài này, $\tau^2=$ biến `prior_var` có giá trị $=4$ là phương sai tiên nghiệm trong hậu nghiệm :eqref:`eq_mdl-bayes-logistic-posterior`.
    1. Cố định vector đơn vị $\mathbf v$ và đặt $\boldsymbol\theta=t\mathbf v$. Hãy chứng minh hàm log hợp lý trong :eqref:`eq_mdl-bayes-logistic-posterior` bằng $-c(\mathbf v)t+O(1)$ khi $t\to\infty$, trong đó $c(\mathbf v)$ là tổng của $|\mathbf z_i^\top\mathbf v|$ lấy trên các quan sát có $y_i=1$ và $\mathbf z_i^\top\mathbf v<0$ hoặc có $y_i=0$ và $\mathbf z_i^\top\mathbf v>0$. Với những tập dữ liệu nào thì $c(\mathbf v)>0$ với mọi $\mathbf v$?
    1. Từ đó hãy kết luận đề xuất Gauss $\mathcal N(\mathbf m,\mathbf S)$ có $\mathbb{E}_q[w^2]=\infty$ khi tồn tại một trị riêng của $\mathbf S$ nhỏ hơn $\tau^2/2$, và $\mathbb{E}_q[w^2]<\infty$ khi mọi trị riêng của $\mathbf S$ đều vượt quá $\tau^2/2$. Đề xuất nào trong hai đề xuất ở ô mã lấy mẫu theo tầm quan trọng có trọng số mang phương sai hữu hạn? Hãy đối chiếu kết luận này với đáp án mà công thức ở ý a của Bài tập :exref:`ex_mdl-bayesian-computation-weight-ess` đưa ra cho đề xuất Laplace khi xấp xỉ bản thân hậu nghiệm bằng phân phối Gauss.
    1. Dọc theo từng vector riêng của `laplace_cov` về cả hai chiều, hãy tìm khoảng cách Mahalanobis tính từ $\boldsymbol\theta_{\mathrm{MAP}}$ mà vượt qua đó $\widetilde p^2/q$ lớn hơn giá trị của chính nó tại $\boldsymbol\theta_{\mathrm{MAP}}$. Xác suất để một mẫu rút đơn lẻ từ đề xuất Laplace rơi ra xa tới mức ấy là bao nhiêu? Hãy dung hòa con số này với giá trị ESS mà lượt chạy của bạn in ra.
    1. :citet:`Geweke.1989` xây dựng các mật độ quan trọng từ xấp xỉ Student-$t$ đa biến đặt tại yếu vị hậu nghiệm. Hãy dùng đề xuất Student-$t$ với $3$ bậc tự do, tâm $\boldsymbol\theta_{\mathrm{MAP}}$ và ma trận thang `laplace_cov`, chứng minh các trọng số của nó có phương sai hữu hạn. So sánh nó với đề xuất Laplace qua 20 lần chạy dựa trên ESS và trên ước lượng xác suất đuôi $P(\theta_1>\bar\theta_1+3s_1\mid\mathcal D)$, trong đó $\bar\theta_1$ và $s_1$ là kỳ vọng cùng độ lệch chuẩn trên lưới của hệ số góc; để lấy giá trị tham chiếu, hãy tính hậu nghiệm trên một lưới rộng gấp đôi. Hãy thử thêm hỗn hợp phòng thủ nêu trong bài học và giải thích vì sao các trọng số của nó bị chặn trên.
   :exlabel:`ex_mdl-bayesian-computation-posterior-tails`

<!--en:fcb38077-->
1. [code] **Đề xuất Langevin.** ●● Thuật toán Langevin có hiệu chỉnh Metropolis đề xuất $\boldsymbol\theta'=\boldsymbol\theta+\tfrac{\epsilon^2}{2}\mathbf
   C\nabla\log\widetilde p(\boldsymbol\theta)+\epsilon\,\mathbf
   C^{1/2}\boldsymbol\xi$ với $\boldsymbol\xi\sim\mathcal N(\mathbf
   0,\mathbf I)$ cùng bộ tiền điều kiện $\mathbf C$; lấy $\mathbf C$ là hiệp phương sai Laplace $\mathbf H^{-1}$ và $\mathbf C^{1/2}$ là nhân tử Cholesky của nó.
    1. Hãy viết mật độ đề xuất $g(\boldsymbol\theta'\mid\boldsymbol\theta)$ và thừa số Hastings trong quy tắc chấp nhận :eqref:`eq_mdl-bayes-mh`. Vì sao phân phối đề xuất này không đối xứng?
    1. Hãy lập trình bộ lấy mẫu dùng `grad_log_joint` và chạy bốn chuỗi ứng với $\epsilon\in\{0.5,1,1.5\}$. Báo cáo tỷ lệ chấp nhận, chỉ số tách đôi $\widehat R$ và ESS trên mỗi lượt tính gradient, rồi so sánh với ESS trên mỗi lượt tính hàm log đồng thời của bước ngẫu nhiên.
    1. Nếu bỏ bước kiểm tra chấp nhận thì chuỗi trở thành thuật toán Langevin không hiệu chỉnh. Hãy chạy nó tại $\epsilon=1$ và so sánh kỳ vọng cùng các độ lệch chuẩn thu được với chuẩn lưới. Trong hai nguồn sai số – độ chệch của phép rời rạc hóa và sai số Monte Carlo – bước kiểm tra Metropolis triệt tiêu nguồn sai số nào?
   :exlabel:`ex_mdl-bayesian-computation-mala`

<!--en:948b0387-->
[Thảo luận](https://d2l.discourse.group/t/36833)

<!--en:814a7aa8-->
Tính toán Bayes: Laplace, lấy mẫu theo tầm quan trọng, MCMC và VI<br>**dự đoán hậu nghiệm · xấp xỉ Laplace · lấy mẫu theo tầm quan trọng và ESS · Metropolis–Hastings · chẩn đoán trộn · suy luận biến phân**

<!--en:97f05614-->
::: {.slide title="Vì sao ước lượng điểm thất bại khi rời xa dữ liệu huấn luyện"}

<!--en:25d9aa8a-->
[Động lực và bài toán cốt lõi]{.kicker}

<!--en:62ca0561-->
- **Hồi quy logistic 1D trên $n = 20$ điểm ($x_i \in [0, 4]$):** Bên trong miền huấn luyện tại $x_\star = 2$, dự đoán thay thế trực tiếp MAP ($0.524$) và trung bình hậu nghiệm ($0.529$) khớp nhau trong phạm vi $0.01$.

<!--en:977be4ff-->
- **Bất đồng hàng bậc độ lớn ngoài miền dữ liệu:** Tại $x_\star = -3$, các vector tham số hợp lý dự đoán trải rộng từ $4 \times 10^{-5}$ tới $0.09$.

<!--en:53f39350-->
- **Dịch chuyển gấp năm lần ở biến cố hiếm:** Trung bình dự đoán hậu nghiệm bằng $0.019$, tức **lớn gấp $4.6\times$** giá trị thay thế trực tiếp MAP ($0.0041$), uốn đường cong log-odds quay lại phía 0 khi ra ngoài dữ liệu.

<!--en:22c18a96-->
::: {.slide title="Dự đoán hậu nghiệm và hàm mục tiêu chưa chuẩn hóa"}

<!--en:e8756717-->
[Bài toán tính tích phân]{.kicker}

<!--en:251fba46-->
- **Mật độ đồng thời chưa chuẩn hóa:** Trong hồi quy logistic Bayes, $\widetilde{p}(\boldsymbol{\theta}) = p(\mathcal{D} \mid \boldsymbol{\theta})p(\boldsymbol{\theta})$ cùng các đạo hàm $\nabla \log \widetilde{p}, \mathbf{H}(\boldsymbol{\theta})$ đều tính được trong thời gian $O(n)$.

<!--en:bd975028-->
- **Cách $p(\mathcal{D})$ tự giản ước:** Vì bằng chứng $p(\mathcal{D}) = \int \widetilde{p}(\boldsymbol{\theta})\,d\boldsymbol{\theta}$ không tính trực tiếp được, cả Laplace, lấy mẫu theo tầm quan trọng, MCMC lẫn VI đều thao tác qua các tỷ số hoặc hiệu số nơi $p(\mathcal{D})$ triệt tiêu.

<!--en:cd58bbd6-->
::: {.slide title="Độ dốc và độ cong của hàm log-hậu nghiệm"}

<!--en:5d6bf713-->
[Gradient và ma trận Hesse âm]{.kicker}

<!--en:d1c04b43-->
Lấy đạo hàm $\log \widetilde{p}(\boldsymbol{\theta})$ theo $\boldsymbol{\theta}$ cho vector gradient và ma trận Hesse âm dùng cho tối ưu hóa, xấp xỉ Laplace và các bộ lấy mẫu có dẫn đường bằng gradient:

<!--en:7ef297a2-->
- **Gradient dẫn dắt bởi phần dư:** Mỗi quan sát thứ $i$ kéo $\boldsymbol{\theta}$ dọc theo $\mathbf{z}_i$ tỷ lệ với sai số dự đoán $y_i - p_i$, còn tiên nghiệm kéo $\boldsymbol{\theta}$ hướng tâm về gốc tọa độ.

<!--en:9a7d3ff3-->
- **Độ cong có trọng số bất định:** Vì $p_i(1-p_i) \le 1/4$ đạt đỉnh tại $p_i = 1/2$, các mẫu nằm gần biên quyết định đóng góp độ cong lớn nhất cho $\mathbf{H}(\boldsymbol{\theta})$.

<!--en:78511512-->
- **Tính log-lõm ngặt:** Tiên nghiệm cộng thêm $\tau^{-2}\mathbf{I}$, nâng mọi trị riêng của $\mathbf{H}(\boldsymbol{\theta})$ lên ít nhất $\tau^{-2} > 0$, bảo đảm hậu nghiệm có đỉnh toàn cục hữu hạn duy nhất $\boldsymbol{\theta}_{\mathrm{MAP}}$ ngay cả trên dữ liệu tách được tuyến tính.

<!--en:1e3faa7b-->
::: {.slide title="Xấp xỉ Laplace: đặt phân phối Gauss tại đỉnh"}

<!--en:026901f8-->
[Phương pháp 1: khớp bậc hai cục bộ]{.kicker}

<!--en:f7086e65-->
- **Khai triển Taylor bậc hai tại $\boldsymbol{\theta}_{\mathrm{MAP}}$:** Vì $\nabla \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) = \mathbf{0}$, khai triển quanh đỉnh với $\mathbf{H} = \mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})$ cho:
  $$\log \widetilde{p}(\boldsymbol{\theta}) \approx \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) - \frac{1}{2}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})^\top \mathbf{H}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})$$

<!--en:b74c2367-->
- **Lấy hàm mũ thu được phân phối Gauss:** $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx \mathcal{N}\bigl(\boldsymbol{\theta}_{\mathrm{MAP}},\, \mathbf{H}^{-1}\bigr)$.

<!--en:e2f8c750-->
- **Mù trước độ lệch và biên miền giá trị:** Trên $\mathrm{Gamma}(4,1) \propto \theta^3 e^{-\theta}$ ($\theta > 0$), Laplace khớp $\mathcal{N}(3, 3)$ tại đỉnh $\theta = 3$, bỏ lỡ kỳ vọng thật bằng $4$ và làm rò rỉ $4.2\%$ khối lượng xuống dưới $\theta = 0$.

<!--en:3aeb3658-->
::: {.slide title="Tính xấp xỉ Laplace bằng phương pháp Newton"}

<!--en:e94df919-->
[Tìm đỉnh và độ cong trong mã nguồn]{.kicker}

<!--en:7c718fac-->
Mười bước Newton $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \mathbf{H}(\boldsymbol{\theta})^{-1}\nabla \log \widetilde{p}(\boldsymbol{\theta})$ từ gốc tọa độ định vị xong $\boldsymbol{\theta}_{\mathrm{MAP}}$, và một phép nghịch đảo ma trận $\mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})^{-1}$ cung cấp hiệp phương sai:

<!--en:5b033b47-->
- **Hiệu ứng co về gốc tọa độ:** Tiên nghiệm kéo đỉnh khớp được $\boldsymbol{\theta}_{\mathrm{MAP}} = (-2.14, 1.12)$ về gần 0 so với tham số sinh dữ liệu thật $\boldsymbol{\theta}^\star = (-3.0, 1.5)$.

<!--en:cad30328-->
- **Tương quan âm mạnh ($\rho = -0.86$):** Vì mọi đầu vào huấn luyện $x_i \in [0, 4]$ đều dương, tăng hệ số góc $\theta_1$ đòi hỏi giảm hệ số chặn $\theta_0$ để biên quyết định $-\theta_0/\theta_1 \approx 2$ giữ nguyên trong đám mây dữ liệu.

<!--en:75d1c848-->
::: {.slide title="Chuẩn lưới chính xác: độ lệch kéo kỳ vọng rời khỏi đỉnh"}

<!--en:42213f8e-->
[Chuẩn chân lý ở số chiều thấp]{.kicker}

<!--en:c3981d84-->
Với $d = 2$ tham số, việc tính $\widetilde{p}(\boldsymbol{\theta})$ trên mạng lưới $241 \times 241$ quét $\boldsymbol{\theta}_{\mathrm{MAP}} \pm 7$ độ lệch chuẩn Laplace cung cấp mốc chuẩn chính xác:

<!--en:9cbe6d37-->
- **Độ lệch tách kỳ vọng khỏi yếu vị:** Vì các độ dốc lớn hơn vẫn hợp lý một khi mọi điểm xa biên đều đã được phân loại với xác suất sát $0$ hoặc $1$, phân phối hậu nghiệm lệch về phía hệ số góc lớn: kỳ vọng thật của hệ số góc ($1.24$) nằm cao hơn hệ số góc MAP ($1.12$) tới $+0.25$ độ lệch chuẩn.

<!--en:a9c6f4d2-->
- **Lời nguyền số chiều:** Mạng lưới có $m$ điểm mỗi trục cần $m^d$ lượt tính hàm ($241^2 \approx 5.8 \times 10^4$ trong $2\text{D}$, nhưng lên tới $241^{100} \approx 10^{238}$ trong $100\text{D}$), khiến tích phân lưới chỉ dùng làm chuẩn đối chiếu ở số chiều thấp.

<!--en:74ceb86c-->
::: {.slide title="Ngoại suy thay thế trực tiếp so với dự đoán hậu nghiệm"}

<!--en:e35d94ad-->
[Điều tiết dự đoán cực đoan]{.kicker}

<!--en:7a59b12a-->
So sánh dự đoán thay thế trực tiếp MAP $\operatorname{sigmoid}(\mathbf{z}_\star^\top \boldsymbol{\theta}_{\mathrm{MAP}})$ với dự đoán hậu nghiệm chính xác trên lưới tại $x_\star \in \{-3, 2, 7\}$ cho thấy cách độ bất định tham số làm dịu các dự đoán cực đoan:

<!--en:a90ce13e-->
- **Vì sao bất định kéo dự đoán về phía $1/2$:** Với các logit âm sâu $a = \mathbf{z}_\star^\top \boldsymbol{\theta} \ll 0$, hàm $\operatorname{sigmoid}(a) \approx e^a$ lồi ngặt. Theo bất đẳng thức Jensen, $\mathbb{E}[e^a] > e^{\mathbb{E}[a]}$: những mô hình có độ dốc thoải hơn sinh xác suất lớn hơn vượt trội tại $x_\star = -3$ và chi phối trung bình hậu nghiệm.

<!--en:7ce15002-->
::: {.slide title="Giải thích độ dịch dự đoán 1.51 nat tại x = -3"}

<!--en:db89576e-->
[Bóc tách log xác suất]{.kicker}

<!--en:5591c3d6-->
- **Mức tăng bậc hai do phương sai ($+2.87$ nat):** Logit Gauss $a \sim \mathcal{N}(\mu, s^2)$ có $\log \mathbb{E}[e^a] = \mu + s^2/2$, nâng log xác suất từ $-6.06$ lên $-3.19$.

<!--en:893b8e82-->
- **Ba lượng dịch ngược chiều (tổng $-1.36$ nat):** Độ lệch từ yếu vị sang kỳ vọng ($-0.57$), đuôi trên của logit ngắn ($-0.47$) và bão hòa sigmoid $\operatorname{sigmoid}(a) < e^a$ ($-0.32$) gộp lại thành mức tăng ròng $+1.51$ nat ($4.6\times$).

<!--en:3dd40e9e-->
::: {.slide title="Lấy mẫu từ chối và sự sụp đổ theo số chiều"}

<!--en:a3b4dd2b-->
[Phương pháp 2A: chấp nhận theo đường bao]{.kicker}

<!--en:8022ba7c-->
Cho phân phối đề xuất dễ tính $q(\boldsymbol{\theta})$ và hằng số bao trên $M$ thỏa mãn $M q(\boldsymbol{\theta}) \ge \widetilde{p}(\boldsymbol{\theta})$ khắp nơi, **lấy mẫu từ chối** chấp nhận mỗi mẫu $\boldsymbol{\theta} \sim q$ với xác suất $a(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{M q(\boldsymbol{\theta})}$:

<!--en:7b4b33a5-->
- **Chính xác mà không cần biết $p(\mathcal{D})$:** Các mẫu được giữ lại tuân theo đúng $\widetilde{p}(\boldsymbol{\theta})/p(\mathcal{D}) = p(\boldsymbol{\theta} \mid \mathcal{D})$, còn bằng chứng chưa biết chỉ quyết định tỷ lệ chấp nhận biên $\int \frac{\widetilde{p}(\boldsymbol{\theta})}{M}\,d\boldsymbol{\theta} = \frac{p(\mathcal{D})}{M}$.

<!--en:cdd573bd-->
- **Sụp đổ hàm mũ theo $d$:** Vì hậu nghiệm co quanh $\boldsymbol{\theta}^\star$ với tốc độ $n^{-1/2}$ dọc theo từng tọa độ trong $d$ tọa độ, thể tích tương đối của nó so với tiên nghiệm co theo $n^{-d/2}$ ($30.5\%$ với $9\text{H}, 4\text{T}$ $\to$ $10\%$ với $90\text{H}, 40\text{T}$ $\to$ $3\%$ với $900\text{H}, 400\text{T}$).

<!--en:e028ef08-->
::: {.slide title="Lấy mẫu theo tầm quan trọng tự chuẩn hóa"}

<!--en:f0912c34-->
[Phương pháp 2B: đánh trọng số lại toàn bộ mẫu]{.kicker}

<!--en:5e6ce204-->
Thay vì vứt bỏ các mẫu đề xuất, **lấy mẫu theo tầm quan trọng** giữ lại toàn bộ $\boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_N \sim q$ và gắn trọng số bằng tỷ số chưa chuẩn hóa $w(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{q(\boldsymbol{\theta})}$:

<!--en:3c3fd87d-->
trong đó $\bar{w}_s = \frac{w_s}{\sum_{r=1}^N w_r}$ là các trọng số tự chuẩn hóa (tính ổn định qua log-sum-exp) và $\mathbb{E}_q[w] = p(\mathcal{D})$ tự giản ước trong tỷ số:

<!--en:da80690f-->
::: {.slide title="Cỡ mẫu hiệu dụng và phân kỳ chi bình phương"}

<!--en:a19461e1-->
[Chẩn đoán suy biến trọng số]{.kicker}

<!--en:af76ffe2-->
- **Cỡ mẫu hiệu dụng (ESS):** Khi một mẫu ôm gần hết trọng số, $N$ mẫu có trọng số chỉ đáng giá ngang một mẫu. ESS định lượng điều này qua các trọng số chuẩn hóa $\bar{w}_s$:
  $$N_{\mathrm{eff}} = \frac{1}{\sum_{s=1}^N \bar{w}_s^2}$$

<!--en:e9f691e7-->
- **Giới hạn mẫu lớn:** Khi $N \to \infty$, $\frac{N_{\mathrm{eff}}}{N} \to \frac{(\mathbb{E}_q[w])^2}{\mathbb{E}_q[w^2]} = \frac{1}{1 + \chi^2(p \,\|\, q)} \ge \frac{p(\mathcal{D})}{M}$, luôn vượt lấy mẫu từ chối ($42.0\%$ so với $30.5\%$ trên bài toán đồng xu).

<!--en:cb2c40e0-->
- **Hiểm họa bỏ sót khối lượng:** ESS thực nghiệm chỉ đo mức chênh lệch trọng số giữa các mẫu đã quan sát, chứ không biết $q$ đã phủ hết các đỉnh của $p$ hay chưa.

<!--en:a37cafea-->
::: {.slide title="Cạm bẫy: đuôi nhẹ và phương sai trọng số vô hạn"}

<!--en:c609fb25-->
[Đuôi phân phối đề xuất trên hồi quy logistic]{.kicker}

<!--en:caac2a71-->
So sánh tiên nghiệm Gauss trải rộng ($N = 20{,}000$) với phân phối Gauss Laplace nhắm trúng đích ($N = 5{,}000$) trên hậu nghiệm logistic làm lộ ra một hiểm họa quan trọng ở phần đuôi:

<!--en:6175c610-->
- **Vì sao đề xuất Laplace có phương sai trọng số vô hạn ($\mathbb{E}_q[w^2] = \infty$):** Dọc theo mọi tia $\boldsymbol{\theta} = t\mathbf{v}$, hàm log hợp lý logistic chỉ giảm tuyến tính theo $t$, nên đuôi của hậu nghiệm mang dáng Gauss với phương sai của *tiên nghiệm* $\tau^2 = 4$. Hệ quả là $\int (\widetilde{p}^2 / q)\,d\boldsymbol{\theta} = \infty$ bất cứ khi nào hiệp phương sai đề xuất $\mathbf{S}$ có trị riêng $\lambda_{\min}(\mathbf{S}) \le \tau^2/2 = 2$.

<!--en:5e3560f9-->
- **Cách khắc phục phòng thủ:** Cả hai trị riêng Laplace ($1.17$ và $0.05$) đều nhỏ hơn $2$, gây ra những cú sập ESS thảm khốc hiếm gặp khi chạy lặp lại. Dùng **đề xuất Student-$t$** đuôi nặng hơn hoặc **hỗn hợp phòng thủ** $q = 0.9\,\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1}) + 0.1\,\text{prior}$ bảo đảm trọng số bị chặn $w \le 10$.

<!--en:0068e53c-->
::: {.slide title="Monte Carlo chuỗi Markov và quy tắc Metropolis"}

<!--en:c229cc50-->
[Phương pháp 3: bước ngẫu nhiên cục bộ]{.kicker}

<!--en:dcfb7a04-->
- **Chuỗi Markov dừng:** Thay vì tìm một đề xuất toàn cục $q$, MCMC xây dựng hạt nhân chuyển trạng thái $T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})$ giữ bất biến phân phối hậu nghiệm: $\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$.

<!--en:a5f7adb9-->
- **Xác suất chấp nhận Metropolis–Hastings:** Từ trạng thái $\boldsymbol{\theta}$, đề xuất $\boldsymbol{\theta}' \sim g(\cdot \mid \boldsymbol{\theta})$ và chấp nhận với xác suất:
  $$\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\!\left(1,\, \frac{\widetilde{p}(\boldsymbol{\theta}')\,g(\boldsymbol{\theta} \mid \boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})\,g(\boldsymbol{\theta}' \mid \boldsymbol{\theta})}\right)$$

<!--en:f10761b5-->
- **Bằng chứng tự giản ước trong tỷ số:** Với đề xuất đối xứng $g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}) = g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$, bước đi lên đồi ($\widetilde{p}' \ge \widetilde{p}$) luôn được chấp nhận, còn bước đi xuống đồi được chấp nhận với xác suất $\widetilde{p}'/\widetilde{p}$.

<!--en:a8090c4d-->
::: {.slide title="Vì sao đề xuất bị bác bỏ buộc phải lặp lại trạng thái hiện tại"}

<!--en:35279e42-->
[Ví dụ tính tay Metropolis hai trạng thái]{.kicker}

<!--en:a61d3d6e-->
- **Mục tiêu $\pi = (1/4, 3/4)$ với đề xuất hoán đổi:** Khi phân phối đề xuất luôn gợi ý trạng thái *còn lại*, bước $1 \to 2$ là đi lên đồi ($\widetilde{p}_2/\widetilde{p}_1 = 3 \implies \alpha = 1$), còn bước $2 \to 1$ là đi xuống đồi ($\alpha = 1/3$).

<!--en:b3238733-->
- **Kiểm tra tính dừng:** Ma trận chuyển $\mathbf{T} = \begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix}$ bảo toàn $\pi$:
  $$\bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)\begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix} = \bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)$$

<!--en:fc257f5c-->
- **Vì sao phép lặp lại sống còn:** Khuyên tự lặp $T_{22} = 2/3$ ghi nhận các bước bị từ chối tại trạng thái $2$. Nếu vứt bỏ các lần từ chối, chuỗi sẽ luân phiên $2, 1, 2, 1$ và hội tụ sai về $(1/2, 1/2)$.

<!--en:b95ceddc-->
::: {.slide title="Cân bằng chi tiết bảo đảm tính dừng hậu nghiệm"}

<!--en:06ec9fa2-->
[Định lý nền tảng của MCMC]{.kicker}

<!--en:07795ef0-->
- **Thông lượng đối xứng dưới Metropolis–Hastings:** Với $\boldsymbol{\theta}' \ne \boldsymbol{\theta}$, $\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\bigl\{\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}),\, \pi(\boldsymbol{\theta}')g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\bigr\}$.

<!--en:116f41e8-->
- **Cân bằng chi tiết $\implies$ tính dừng:** Lấy tích phân hai vế theo $\boldsymbol{\theta}$ cho $\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$.

<!--en:46959de6-->
::: {.slide title="Lập trình Metropolis tiền điều kiện hóa trong NumPy"}

<!--en:8c47a1bc-->
[Bước ngẫu nhiên co giãn bằng Cholesky]{.kicker}

<!--en:cf3d44b6-->
Định hình đề xuất Gauss cục bộ $\boldsymbol{\theta}' = \boldsymbol{\theta} + s\mathbf{L}\boldsymbol{\epsilon}$ bằng nhân tử Cholesky $\mathbf{L}\mathbf{L}^\top = \mathbf{H}^{-1}$ của hiệp phương sai Laplace giúp căn chỉnh bước ngẫu nhiên theo đúng hướng tương quan $-0.86$ của hậu nghiệm:

<!--en:38f91ca2-->
Khởi chạy $4$ chuỗi từ các điểm đầu phân tán rộng $\boldsymbol{\theta}_{\mathrm{MAP}} + 2\mathbf{L}\boldsymbol{\epsilon}$ với thang $s = 1.1$ và bỏ qua $2{,}000$ bước khởi động cho tỷ lệ chấp nhận xấp xỉ $50\%$:

<!--en:94435a23-->
::: {.slide title="Ba phép chẩn đoán độ trộn và độ chính xác của MCMC"}

<!--en:3df29087-->
[R-mũ tách đôi, thời gian tự tương quan và MCSE]{.kicker}

<!--en:7062ad56-->
Vì các trạng thái chuỗi Markov có tương quan chuỗi và xuất phát xa trạng thái cân bằng, mọi lượt chạy MCMC đều đòi hỏi ba bước kiểm tra định lượng:

<!--en:da5e69cc-->
- **1. $\widehat{R}$ tách đôi (hệ số thu giảm thang tiềm năng):** Cắt $c$ chuỗi độ dài $N$ thành $2c$ nửa chuỗi độ dài $N/2$, rồi so sánh phương sai giữa các chuỗi $B$ với phương sai nội chuỗi trung bình $W$:
  $$\widehat{R} = \sqrt{\frac{\frac{N-1}{N}W + \frac{1}{N}B}{W}} \qquad (\text{require } \widehat{R} < 1.01)$$

<!--en:ff766be4-->
- **2. Thời gian tự tương quan tích hợp $\kappa$ và $N_{\mathrm{eff}}$:** Với tự tương quan độ trễ $k$ là $\rho_k$, $\kappa = 1 + 2\sum_{k \ge 1} \rho_k$ đếm số bước tương quan tương đương một mẫu độc lập, cho $N_{\mathrm{eff}} = \frac{cN}{\kappa}$. Với chuỗi AR(1) $x_t = \phi x_{t-1} + \varepsilon_t$, $\rho_k = \phi^k \implies \kappa = \frac{1+\phi}{1-\phi}$ ($\phi = 0.9 \implies \kappa = 19$; $\phi = 0.99 \implies \kappa = 199$).

<!--en:4cbf736e-->
- **3. Sai số chuẩn Monte Carlo (MCSE):** Theo CLT cho chuỗi Markov, sai số chuẩn của trung bình chuỗi bằng $\mathrm{MCSE} = \frac{\hat{\sigma}_{\mathrm{post}}}{\sqrt{N_{\mathrm{eff}}}}$.

<!--en:c9233858-->
::: {.slide title="Kiểm chứng hội tụ MCMC trên hậu nghiệm logistic"}

<!--en:961ad551-->
[Thực hành chẩn đoán và đồ thị vết]{.kicker}

<!--en:8723366f-->
- **Trộn lành mạnh:** Chỉ số tách đôi $\widehat{R} \le 1.002$, và $4$ chuỗi đan xen khít nhau trên đồ thị vết.

<!--en:b8e5d5fc-->
- **Bất định được hiệu chuẩn tốt:** Với $\rho_1 \approx 0.80$, $\kappa \approx 10$ ($N_{\mathrm{eff}} \approx 4{,}000$ trên $40{,}000$ bước), trung bình MCMC rơi gọn trong khoảng $\sim 1\ \mathrm{MCSE}$ quanh kỳ vọng lưới chính xác.

<!--en:d8b5a917-->
::: {.slide title="Thang đề xuất vừa vặn và sự dẫn đường của gradient"}

<!--en:42d26c77-->
[Đánh đổi cỡ bước]{.kicker}

<!--en:e1137f85-->
Vì sao riêng tỷ lệ chấp nhận không bao giờ chứng nhận được sự hội tụ? Chạy lại $4$ chuỗi ở hai thang đề xuất cực đoan $s = 0.05$ và $s = 10$ phơi bày cả hai chế độ thất bại:

<!--en:048c27f1-->
- **Bước quá nhỏ ($s = 0.05$, chấp nhận $97\%$):** Hầu như bước nào cũng được nhận, nhưng bước ngẫu nhiên khuếch tán chậm đến mức $\widehat{R} > 1.04$ và $40{,}000$ bước chỉ tạo ra $\sim 40$ mẫu hiệu dụng.

<!--en:0070a280-->
- **Bước quá lớn ($s = 10$, chấp nhận $2\%$):** Đề xuất gần như luôn nhảy vọt ra vùng đuôi mật độ thấp và bị bác bỏ, làm chuỗi kẹt nguyên tại một trạng thái suốt hàng chục bước.

<!--en:90fa679c-->
- **Co giãn nhiều chiều và động lực học Langevin:** Metropolis bước ngẫu nhiên đòi hỏi phương sai đề xuất cỡ $O(1/d)$ (nhắm tới tỷ lệ chấp nhận $23.4\%$), trong khi **đề xuất Langevin** $\boldsymbol{\theta}' = \boldsymbol{\theta} + \frac{\epsilon^2}{2}\mathbf{C}\nabla\log\widetilde{p}(\boldsymbol{\theta}) + \epsilon\mathbf{C}^{1/2}\boldsymbol{\xi}$ tận dụng độ trôi gradient để chủ động tiến lên vùng mật độ cao.

<!--en:23b839cc-->
::: {.slide title="Suy luận biến phân: tính tích phân thông qua tối ưu hóa"}

<!--en:166a35ac-->
[Phương pháp 4: cực đại hóa ELBO có tham số]{.kicker}

<!--en:540c1792-->
Thay vì rút các mẫu có tương quan, **suy luận biến phân (VI)** đặt ra một họ mật độ dễ tính $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ và tối ưu hóa $\boldsymbol{\psi}$ để cực tiểu hóa phân kỳ KL tới hậu nghiệm. Xem $\boldsymbol{\theta}$ là biến tiềm ẩn trong đẳng thức ELBO ở §{sec_mdl-latent-em-elbo} cho ta:

<!--en:ff6de8bc-->
- **Bằng chứng chưa biết tự triệt tiêu:** Vì $\log p(\mathcal{D})$ không phụ thuộc vào $\boldsymbol{\psi}$, mỗi $1$ nat tăng thêm ở đại lượng ELBO tính được $\mathcal{L}(\boldsymbol{\psi})$ làm giảm đúng $1$ nat ở $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\cdot \mid \mathcal{D}))$.

<!--en:6652d74c-->
- **Gradient tái tham số hóa:** Viết $\boldsymbol{\theta} = \mathbf{m} + \mathbf{s} \odot \boldsymbol{\epsilon}$ với $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ đưa $\boldsymbol{\psi} = (\mathbf{m}, \log\mathbf{s})$ vào bên trong $\log \widetilde{p}$, cho các ước lượng gradient ngẫu nhiên không chệch phương sai thấp $\nabla_{\mathbf{m}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p}]$ và $\nabla_{\log\mathbf{s}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p} \odot \mathbf{s} \odot \boldsymbol{\epsilon}] + \mathbf{1}$.

<!--en:f9404cd1-->
::: {.slide title="KL ngược (tìm đỉnh) so với KL thuận"}

<!--en:5ee82e8f-->
[Tính bất đối xứng của phân kỳ KL]{.kicker}

<!--en:e3ada351-->
- **KL ngược ($D_{\mathrm{KL}}(q \,\|\, p) = \int q \log\frac{q}{p}$, dùng trong VI):** Bùng nổ tới $+\infty$ tại mọi nơi $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx 0$ mà $q(\boldsymbol{\theta}) > 0$. Áp lực phạt **ép về 0** (tìm đỉnh) này buộc $q$ bám chặt lấy một đỉnh đơn lẻ và đánh giá thấp bề rộng miền giá trị.

<!--en:3615bacf-->
- **KL thuận ($D_{\mathrm{KL}}(p \,\|\, q) = \int p \log\frac{p}{q}$):** Bùng nổ tại mọi nơi $p > 0$ mà $q \approx 0$. Áp lực phạt **bao phủ khối lượng** này buộc $q$ bắc cầu qua tất cả các đỉnh (đặt đỉnh của chính nó rơi vào thung lũng trống ở giữa), đồng thời đòi hỏi tính kỳ vọng dưới phân phối khó tính $p$.

<!--en:038c5e34-->
::: {.slide title="Vì sao VI trường trung bình đánh giá thấp độ bất định hậu nghiệm"}

<!--en:577f4f42-->
[Phương sai có điều kiện so với phương sai biên]{.kicker}

<!--en:7cecf3a6-->
- **Định lý trường trung bình trên phân phối Gauss tương quan:** Khi $p = \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Lambda}^{-1})$ có ma trận độ chính xác $\boldsymbol{\Lambda}$ và tương quan $\rho$, cực tiểu hóa $D_{\mathrm{KL}}(q \,\|\, p)$ trên họ Gauss nhân tử hóa $q = \mathcal{N}(\mathbf{m}, \operatorname{diag}(\mathbf{s}^2))$ cho $\mathbf{m} = \boldsymbol{\mu}$ và:
  $$s_j^2 = \frac{1}{\Lambda_{jj}} = \sigma_j^2(1 - \rho^2)$$

<!--en:28f54ae1-->
- **Bề rộng lát cắt so với bề rộng hình chiếu:** Vì elip song song trục tọa độ không thể xoay nghiêng, KL ngược làm co mỗi $s_j$ theo hệ số $\sqrt{1 - \rho^2}$ ($0.51\times$ khi $\rho = -0.86$) để né các góc mật độ thấp:

<!--en:69546134-->
::: {.slide title="So sánh các phép xấp xỉ trên phân phối biên của hệ số góc"}

<!--en:ffafbd96-->
[Tổng hợp đặt cạnh nhau]{.kicker}

<!--en:28a3740b-->
- **Metropolis (biểu đồ tần suất):** Khôi phục trung thực mật độ biên chính xác trên lưới, bao gồm cả độ lệch sang phải và bề rộng thật.

<!--en:2cfd0af2-->
- **Laplace (màu cam):** Đặt tâm tại đỉnh MAP ($1.12$) nằm bên trái kỳ vọng hậu nghiệm ($1.24$), đồng thời hẹp hơn $4\%$.

<!--en:6c1b5082-->
- **VI trường trung bình (màu xanh lá):** Nắm bắt chuẩn kỳ vọng hậu nghiệm ($1.22$), nhưng co lại chỉ còn một nửa bề rộng biên thật ($s_1 = 0.25$ so với $0.48$) và giả định $\rho = 0$.

<!--en:d2a43501-->
::: {.slide title="Kiểm tra khái niệm: tính toán Bayes"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:1359b166-->
1. **Tự tương quan và cỡ mẫu hiệu dụng:** Một chuỗi MCMC gồm $N = 19{,}000$ bước sau khởi động hành xử giống quá trình AR(1) có tự tương quan độ trễ 1 là $\phi = 0.90$. Thời gian tự tương quan tích hợp $\kappa$ bằng bao nhiêu, và chuỗi này tương đương bao nhiêu mẫu rút độc lập?

<!--en:d6f28c6e-->
2. **Chẩn đoán tỷ lệ chấp nhận $97\%$:** Vì sao bước ngẫu nhiên Metropolis có tỷ lệ chấp nhận $97\%$ gần như chắc chắn đang thất bại trong việc khám phá hậu nghiệm, và chỉ số chẩn đoán nào vạch trần sự thất bại đó?

<!--en:b5c9e527-->
3. **Co phương sai trường trung bình:** Một phân phối hậu nghiệm Gauss $2\text{D}$ có độ lệch chuẩn biên $(\sigma_1, \sigma_2) = (2.0, 1.0)$ và hệ số tương quan $\rho = -0.80$. Suy luận biến phân trường trung bình sẽ hội tụ về cặp độ lệch chuẩn $(s_1, s_2)$ bằng bao nhiêu?

<!--en:557b98b6-->
**Đáp án:**

<!--en:5fc2f7e8-->
1. $\kappa = \frac{1 + \phi}{1 - \phi} = \frac{1.90}{0.10} = 19$, nên $N_{\mathrm{eff}} = \frac{19{,}000}{19} = 1{,}000$ mẫu độc lập (giúp giảm sai số chuẩn Monte Carlo đi $\sqrt{1000} \approx 31.6$ lần chứ không phải $\sqrt{19000} \approx 137.8$ lần).

<!--en:c947eb0e-->
2. Tỷ lệ chấp nhận $97\%$ chứng tỏ cỡ bước đề xuất quá nhỏ ($s \ll 1$) khiến chuỗi bò chậm chạp kiểu khuếch tán; chỉ số tách đôi **$\widehat{R} \gg 1.01$** cùng **$N_{\mathrm{eff}}$** bé tí hon lập tức phơi bày tốc độ trộn chậm.

<!--en:14803730-->
3. Theo công thức $s_j = \sigma_j\sqrt{1 - \rho^2}$ với $\sqrt{1 - (-0.80)^2} = \sqrt{0.36} = 0.60$, VI trường trung bình hội tụ về $(s_1, s_2) = (1.20, 0.60)$, đánh giá thấp độ bất định biên tới $40\%$.

<!--en:9e36a305-->
::: {.slide title="Tóm tắt: các phương pháp tính toán Bayes"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:bbc2f3a5-->
| Phương pháp | Biểu diễn hậu nghiệm | Cách hằng số chuẩn hóa $p(\mathcal{D})$ triệt tiêu | Chẩn đoán chính | Chế độ thất bại đặc trưng |

<!--en:4222d812-->
| **Xấp xỉ Laplace** | $\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1})$ tại đỉnh | Hằng số cộng $\log p(\mathcal{D})$ biến mất trong $\nabla, \nabla^2$ | So sánh với các mẫu MCMC | Bỏ lỡ độ lệch, đuôi nặng, biên, đa đỉnh |

<!--en:bb29db69-->
| **Lấy mẫu từ chối** | Các mẫu chính xác độc lập | Chỉ xuất hiện ở tỷ lệ chấp nhận $p(\mathcal{D})/M$ | Tỷ lệ chấp nhận thực nghiệm | Tỷ lệ sụp đổ theo $n^{-d/2}$; cần cận toàn cục $M$ |

<!--en:ca3ca017-->
| **Lấy mẫu theo tầm quan trọng** | Mẫu có trọng số $(\boldsymbol{\theta}_s, \bar{w}_s)$ | Giản ước trong tỷ số tự chuẩn hóa $\frac{\sum w_s h_s}{\sum w_s}$ | ESS trọng số $1/\sum \bar{w}_s^2$ và trọng số cực đại | Phương sai trọng số vô hạn nếu $q$ nhẹ đuôi hơn $p$ |

<!--en:3f9cbf21-->
| **Metropolis–Hastings** | Các trạng thái chuỗi Markov tương quan | Giản ước trong tỷ số chấp nhận $\frac{\widetilde{p}(\boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})}$ | Tách đôi $\widehat{R} < 1.01$, ESS $cN/\kappa$, MCSE | Bước ngẫu nhiên trộn chậm ở chiều cao $d$; kẹt trong một đỉnh |

<!--en:11f74953-->
| **Suy luận biến phân** | Họ có tham số tối ưu $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ | Chỉ dịch ELBO $\mathcal{L}(\boldsymbol{\psi})$ đi hằng số cố định | So sánh với MCMC / NLL trên tập tách riêng | KL ngược tìm đỉnh; trường trung bình co độ lệch chuẩn theo $\sqrt{1-\rho^2}$ |
