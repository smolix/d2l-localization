<!--en:fed8961a-->
# Khái quát hóa trong phân loại

<!--en:903e50a8-->
Bộ phân loại Fashion-MNIST của ta đạt độ chính xác xấp xỉ $83\%$ trên $10{,}000$ ảnh kiểm định. Ta có thể tin tưởng con số đó đến mức nào như một bảo chứng cho hiệu năng trên các mẫu trang phục tương lai? Hai rào cản căn bản chắn ngang câu trả lời:

<!--en:1f7578d1-->
1. **Bất định mẫu hữu hạn và tái sử dụng tập kiểm tra:** Ngay cả một tập kiểm tra mới nguyên gồm $n = 10{,}000$ ảnh cũng chỉ là một mẫu ngẫu nhiên hữu hạn, và tệ hơn nữa, trong quá trình phát triển thực tế ta thường xuyên tham khảo lặp đi lặp lại cùng một tập đánh giá khi so sánh các mô hình và tinh chỉnh siêu tham số.

<!--en:7875c791-->
2. **Ghi nhớ so với học thực chất:** Trong không gian nhiều chiều nơi mọi ảnh huấn luyện đều phân biệt nhau, một bộ ghi nhớ kiểu bảng tra cứu dễ dàng đạt độ chính xác huấn luyện $100\%$ nhưng lại đoán ngẫu nhiên trên mọi bức ảnh mới. Vì sao lỗi huấn luyện thấp của một bộ phân loại *tuyến tính* lại chứng nhận được lỗi quần thể thấp, trong khi lỗi huấn luyện bằng không của bộ ghi nhớ chẳng chứng nhận được điều gì?

<!--en:81b11a8a-->
Nếu :numref:`sec_generalization_basics` đã giới thiệu hiện tượng quá khớp và cách chia tập kiểm định một cách định tính cho bài toán hồi quy, thì mục này định lượng hóa sự khái quát hóa cho bài toán phân loại: ta suy dẫn khoảng tin cậy chính xác và tiệm cận cho tập kiểm tra cỡ $n$, định lượng mức độ độ chệch chọn lọc cùng quá khớp thích nghi thổi phồng điểm số khi tái sử dụng tập kiểm tra, đồng thời giới thiệu *số chiều Vapnik–Chervonenkis (VC)* và *sự hội tụ đều* từ lý thuyết học thống kê.

<!--en:a222c2a2-->
## Tập kiểm tra

<!--en:d30250f2-->
### Lỗi thực nghiệm và lỗi quần thể

<!--en:9610918a-->
Hãy cố định một bộ phân loại duy nhất $f$ *trước khi* lấy một tập kiểm tra độc lập $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$ phân phối độc lập cùng quy luật (i.i.d.) từ phân phối quần thể $P(X, Y)$. *Lỗi thực nghiệm* trên $\mathcal{D}$ và *lỗi quần thể* thực sự của nó lần lượt là

<!--en:b4bbb134-->
Vì $f$ đã được cố định từ trước, mỗi chỉ báo lỗi $\mathbf{1}(f(\mathbf{x}^{(i)}) \neq y^{(i)})$ là một phép tung đồng xu độc lập $\mathrm{Bernoulli}(\epsilon(f))$ có kỳ vọng $\epsilon(f)$ và phương sai $\epsilon(f)(1 - \epsilon(f)) \leq 1/4$. Do đó, lỗi kiểm tra $\epsilon_{\mathcal{D}}(f)$ là ước lượng không chệch ($\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$) với sai số chuẩn

<!--en:7c00662d-->
Đối với bộ phân loại Fashion-MNIST của ta ($\epsilon(f) \approx 0.17$) trên $n = 10{,}000$ ảnh kiểm tra, sai số chuẩn là $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.0038$ ($0.38$ điểm phần trăm). Hãy để ý quy luật tỷ lệ $1/\sqrt{n}$: muốn giảm một nửa độ bất định đo lường, ta cần số lượng ví dụ kiểm tra nhiều gấp *bốn lần*.

<!--en:160e6ce3-->
### Khoảng tin cậy và bất đẳng thức Hoeffding

<!--en:1e53d7f2-->
Để chuyển đổi sai số chuẩn thành khoảng tin cậy $95\%$ có dạng $\epsilon_{\mathcal{D}}(f) \pm r$, ta có hai công cụ:

<!--en:a91d8c3b-->
1. **Khoảng chuẩn tiệm cận (Định lý giới hạn trung tâm):** Khi $n$ lớn, $\epsilon_{\mathcal{D}}(f)$ xấp xỉ tuân theo phân phối chuẩn và nằm trong phạm vi $1.96$ lần sai số chuẩn quanh $\epsilon(f)$ với xác suất $\approx 0.95$:
   $$P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \leq 1.96\sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}}\right) \approx 0.95.$$
   Tại $\epsilon \approx 0.17$ và $n = 10{,}000$, bán kính chuẩn ở mức $95\%$ là $1.96 \times 0.0038 \approx 0.007$ ($\pm 0.7$ điểm phần trăm); trong trường hợp xấu nhất ($\epsilon = 1/2$), để đảm bảo bán kính tin cậy $95\%$ thỏa mãn $\leq 0.01$ ta cần $n \geq (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ ví dụ. Đây là cách đọc hữu ích đối với quy mô tập kiểm tra $10{,}000$ ví dụ của MNIST, Fashion-MNIST và CIFAR-10: chúng ghim độ chính xác trong phạm vi khoảng một điểm phần trăm.

<!--en:2a25c91b-->
2. **Khoảng Hoeffding mẫu hữu hạn:** Vì xấp xỉ chuẩn có thể hụt độ bao phủ nghiêm trọng khi $\epsilon(f)$ rất sát $0$ (nơi một tập kiểm tra nhỏ có thể không ghi nhận lỗi nào và làm bán kính chuẩn thay thế trực tiếp sụp về $0$), *bất đẳng thức Hoeffding* :cite:`Hoeffding.1963` chỉ sử dụng tính chất mỗi lỗi nằm trong đoạn $[0, 1]$ để đưa ra một cận chính xác đúng với mọi $n$ và mọi phân phối (:numref:`sec_mdl-concentration-generalization`):
   $$
   P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \geq t\right) \leq 2\exp\left(-2nt^2\right).
   $$
   :eqlabel:`eq_generalization-classification-hoeffding`
   Đặt vế phải bằng $\delta = 0.05$ cho ta bán kính Hoeffding mức $95\%$ là $r = \sqrt{\log(2/\delta)/(2n)}$ (cần $n \geq \log(40)/(2 \times 0.01^2) \approx 18{,}445$ ví dụ để đạt $r \leq 0.01$, xấp xỉ gấp đôi mức yêu cầu của xấp xỉ chuẩn: cả hai đều giả định phương sai xấu nhất bằng $1/4$, nhưng cận đuôi hàm mũ của Hoeffding đúng cho mọi $n$ nên lỏng hơn phân vị chuẩn chính xác).

<!--en:24b3b403-->
Hãy mô phỏng $10{,}000$ tập kiểm tra độc lập qua các kích thước $n \in [100, 10{,}000]$ cho hai bộ phân loại (một có $\epsilon = 0.17$ và một có $\epsilon = 0.01$) rồi vẽ tỷ lệ bao phủ thực nghiệm của cả hai khoảng tin cậy $95\%$:

<!--en:67475f41-->
Tại $\epsilon = 0.17$, khoảng chuẩn thay thế trực tiếp luôn bám sát mức bao phủ $95\%$ ở mọi $n$; tại $\epsilon = 0.01$ và $n$ nhỏ, khoảng chuẩn tụt xuống mức bao phủ $\sim 63\%$ bất cứ khi nào xuất hiện các tập kiểm tra không có lỗi nào, trong khi khoảng bảo toàn của Hoeffding vượt mức bao phủ $95\%$ ở mọi nơi.

<!--en:1494224d-->
## Tái sử dụng tập kiểm tra

<!--en:dfe8084b-->
### Lựa chọn giữa nhiều bộ phân loại

<!--en:ac3fb4b5-->
Chuyện gì xảy ra khi ta đánh giá $k$ bộ phân loại ứng viên cố định $f_1, \ldots, f_k$ trên *cùng một* tập kiểm tra $\mathcal{D}$ rồi báo cáo mô hình thắng cuộc? Ngay cả khi cả $k$ ứng viên đã được cố định trước lúc lấy mẫu $\mathcal{D}$, việc chọn điểm số cao nhất thực chất là nhặt ra ứng viên nào gặp may nhất trên $\mathcal{D}$. Áp dụng *cận hợp* (xác suất xảy ra ít nhất một trong $k$ biến cố xấu không vượt quá tổng xác suất của từng biến cố riêng lẻ) vào :eqref:`eq_generalization-classification-hoeffding` cho ta

<!--en:16125953-->
Đặt vế phải bằng $\delta$ cho thấy muốn đảm bảo độ chính xác đồng thời với mức tin cậy $1 - \delta$ trên cả $k$ mô hình thì bán kính tin cậy phải mở rộng thành $\sqrt{\log(2k/\delta)/(2n)}$. Hãy để ý tốc độ tăng hiền hòa theo $\sqrt{\log k}$: so sánh $k = 1{,}000$ mô hình cố định chỉ làm tăng bán kính theo hệ số logarit, thế nhưng trên $n = 1{,}000$ nhãn kiểm tra tung đồng xu do $k = 10{,}000$ bộ đoán tung đồng xu ngẫu nhiên thuần túy chấm điểm (mọi bộ đoán đều có độ chính xác thực bằng $0.50$), độ chính xác kiểm tra của bộ đoán may mắn nhất vẫn leo dần theo $0.5 + \sqrt{\log(k)/(2n)}$ lên tới $\sim 0.56$:

<!--en:80071a3e-->
### Quá khớp thích nghi

<!--en:cd305990-->
Độ chệch chọn lọc trở nên nguy hiểm hơn gấp bội khi các ứng viên mới được lựa chọn *một cách thích nghi* dựa trên những điểm số kiểm tra trước đó :cite:`Dwork.Feldman.Hardt.ea.2015`. Một khi phản hồi từ tập kiểm tra dẫn dắt việc thiết kế mô hình, các bộ phân loại không còn độc lập với $\mathcal{D}$ nữa và cận hợp :eqref:`eq_generalization-classification-union` sụp đổ hoàn toàn. Theo :citet:`Blum.Hardt.2015`, hãy xem chuyện gì xảy ra nếu ta chỉ lấy $1{,}000$ bộ đoán tung đồng xu ngẫu nhiên đầu tiên ở trên, giữ lại những bộ tình cờ đạt điểm trên $0.50$ trên tập kiểm tra rồi lấy biểu quyết đa số của chúng trên từng ví dụ kiểm tra:

<!--en:b29a84a8-->
Chẳng cần nhìn thấy một nhãn kiểm tra riêng lẻ nào mà chỉ dùng $1{,}000$ lần truy vấn độ chính xác vô hướng, phép biểu quyết đa số của những bộ tung đồng xu thuần túy đã nhảy vọt lên độ chính xác kiểm tra $\sim 70\%$ dù vẫn chỉ đạt độ chính xác quần thể $50\%$ trên bất kỳ dữ liệu mới nào. (Thực tế, chỉ cần $O(n)$ lần truy vấn là đủ khôi phục lại toàn bộ nhãn kiểm tra; xem Bài tập :exref:`ex_generalization-classification-leaking-test-set`.) Đó là lý do vì sao việc tinh chỉnh siêu tham số và khảo sát kiến trúc phải được thực hiện trên tập kiểm định (Bài tập :exref:`ex_generalization-classification-validation-split`), dành riêng tập kiểm tra cho một lần đánh giá cuối cùng duy nhất.

<!--en:a894358c-->
Một thập kỷ tái sử dụng đã gây thiệt hại đến mức nào cho các bộ kiểm chuẩn quen thuộc? Khi :citet:`Recht.Roelofs.Schmidt.ea.2019` thu thập các tập kiểm tra mới nguyên cho CIFAR-10 và ImageNet, độ chính xác giảm từ $3$ đến $15$ điểm phần trăm, nhưng thứ tự xếp hạng giữa các mô hình hầu như không thay đổi. Kịch bản xấu nhất nêu trên hoàn toàn có thể xảy ra, song quy trình phát triển mô hình thông thường đã quá khớp lên các tập kiểm tra ấy ít hơn nhiều so với mức tối đa mà lý thuyết cho phép. Một thay đổi nhỏ trong phân phối dữ liệu giải thích hợp lý hơn cho mức sụt giảm điểm số này, vốn là chủ đề của :numref:`sec_environment-and-distribution-shift`.

<!--en:ac5d0d9e-->
## Lý thuyết học thống kê

<!--en:f8c39c74-->
### Hội tụ đều

<!--en:10f0f195-->
Làm thế nào để đảm bảo *tiên nghiệm* rằng một bộ phân loại $f_{\mathcal{S}}$ được chọn từ lớp giả thuyết $\mathcal{F}$ bằng cách cực tiểu hóa lỗi huấn luyện $\epsilon_{\mathcal{S}}(f)$ trên tập huấn luyện $\mathcal{S}$ cỡ $n$ sẽ khái quát hóa tốt ra toàn quần thể? Vì thuật toán học chọn $f_{\mathcal{S}} \in \mathcal{F}$ sau khi đã quan sát $\mathcal{S}$, ta cần lỗi huấn luyện bám sát lỗi quần thể *đồng thời cho mọi $f \in \mathcal{F}$* (*hội tụ đều*). Nếu $\mathcal{F}$ hữu hạn ($|\mathcal{F}| < \infty$), áp dụng cận hợp :eqref:`eq_generalization-classification-union` trên toàn bộ $k = |\mathcal{F}|$ giả thuyết đối với $\mathcal{S}$ cho kết quả đúng với xác suất ít nhất $1 - \delta$:

<!--en:6fc7ac3c-->
### Số chiều VC và cận VC

<!--en:c98e15eb-->
Đối với các họ tham số liên tục như nửa không gian tuyến tính $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ trên $\mathbb{R}^d$, ta có $|\mathcal{F}| = \infty$, khiến cận :eqref:`eq_generalization-classification-finite` trở nên rỗng. Tuy nhiên, :citet:`Vapnik.Chervonenkis.1971` nhận xét rằng trên bất kỳ tập hữu hạn gồm $n$ điểm nào, hai bộ phân loại tạo ra cùng một cách gán nhãn nhị phân $\pm 1$ là hoàn toàn không thể phân biệt trên $\mathcal{S}$. Ta nói rằng $\mathcal{F}$ *phân rã* một tập gồm $m$ điểm nếu các hàm trong $\mathcal{F}$ có thể hiện thực hóa toàn bộ $2^m$ cách gán nhãn nhị phân khả dĩ trên $m$ điểm đó. *Số chiều Vapnik–Chervonenkis (VC)* $v = \mathrm{VC}(\mathcal{F})$ là kích thước của tập điểm lớn nhất mà $\mathcal{F}$ có thể phân rã:

<!--en:05281bbc-->
- **Đường thẳng trên mặt phẳng ($\mathbb{R}^2$) có số chiều VC bằng $3$ (:numref:`fig_mdl-clf-shattering`):** Bất kỳ ba điểm không thẳng hàng nào cũng đều phân rã được theo đủ $2^3 = 8$ cách bằng một đường thẳng, trong khi không có bốn điểm nào trong $\mathbb{R}^2$ có thể bị phân rã (muốn tách hai đỉnh đối diện của một tứ giác lồi phải cắt chéo hai đường chéo, còn một nửa mặt phẳng chứa ba đỉnh của tam giác thì tự động chứa luôn mọi điểm nằm bên trong nó).

<!--en:1e20371c-->
- **Các nửa không gian tuyến tính trong $\mathbb{R}^d$ có số chiều VC bằng $d + 1$ (Bài tập :exref:`ex_generalization-classification-linear-vc`):** Chúng phân rã gốc tọa độ cùng $d$ vector cơ sở chính tắc, và theo định lý Radon không tập $d + 2$ điểm nào trong $\mathbb{R}^d$ có thể bị phân rã.

<!--en:92f4365d-->
- **Các bộ ghi nhớ bảng tra cứu không ràng buộc có $v = \infty$:** Chúng phân rã mọi tập hữu hạn các điểm phân biệt.

<!--en:0afc182b-->
![Các đường thẳng trong $\mathbb{R}^2$ phân rã ba điểm không thẳng hàng (trái, đủ $2^3 = 8$ cách gán nhãn) nhưng không thể phân rã bất kỳ bốn điểm nào (giữa và phải).](../img/mdl-clf-shattering.svg)

<!--en:28f11a0e-->
Theo *bổ đề Sauer*, một khi $n \geq v$, số cách gán nhãn phân biệt mà một lớp hàm có số chiều VC bằng $v$ tạo ra trên $n$ điểm chỉ tăng theo hàm đa thức, tối đa là $(en/v)^v$ thay vì $2^n$. Áp dụng cận hợp đối xứng hóa trên các cách gán nhãn đó (:numref:`sec_mdl-generalization-bounds`) thu được *cận VC*: với một hằng số tuyệt đối $c$, với xác suất ít nhất $1 - \delta$ theo phép lấy mẫu tập huấn luyện $\mathcal{S}$,

<!--en:f34cb051-->
Định lý này giải đáp trọn vẹn câu đố khái niệm ban đầu của ta: vì các bộ phân loại tuyến tính trong $\mathbb{R}^d$ có số chiều VC hữu hạn $v = d + 1$, việc kéo lỗi huấn luyện xuống thấp khi $n \gg d$ đảm bảo lỗi quần thể thấp dưới *bất kỳ* phân phối $P$ nào, trong khi một bộ ghi nhớ có số chiều VC vô hạn không hề được hưởng cận đảm bảo nào. Đồng thời, vì các cận hội tụ đều trong trường hợp xấu nhất buộc phải đúng cho cả những phân phối đối kháng, cận :eqref:`eq_generalization-classification-vc` khá lỏng về mặt số học trên ảnh tự nhiên (với một nửa không gian một-đối-phần-còn-lại đơn lẻ đã có $\sqrt{785 / 60{,}000} \approx 0.11$ trước cả khi nhân hằng số $c$, và dung lượng gộp của cả mười lớp còn lớn hơn nữa, so với độ chênh huấn luyện–kiểm tra thực nghiệm chỉ $0.01$ trên Fashion-MNIST) và trở nên rỗng ($v \geq n$) đối với các mạng nơ-ron sâu dư tham số có đủ khả năng học thuộc lòng nhãn ngẫu nhiên :cite:`zhang2021understanding`. Ta sẽ quay lại nghịch lý này trong :numref:`sec_generalization_deep`, còn hiện tại vẫn dựa vào các tập kiểm tra tách riêng để đo lường thực nghiệm sắc bén.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:21da077a-->
Trên một tập kiểm tra chưa từng chạm tới gồm $n$ ví dụ, lỗi thực nghiệm $\epsilon_{\mathcal{D}}(f)$ của một bộ phân loại cố định có sai số chuẩn $\sqrt{\epsilon(1-\epsilon)/n} \leq 0.5/\sqrt{n}$, do đó muốn ghim độ chính xác trong phạm vi một điểm phần trăm ở mức tin cậy $95\%$ ta cần khoảng $10{,}000$ ví dụ kiểm tra dưới xấp xỉ chuẩn hoặc $18{,}500$ ví dụ dưới cận mẫu hữu hạn của Hoeffding. Tái sử dụng cùng một tập kiểm tra để chọn giữa $k$ mô hình cố định làm độ bất định mở rộng chậm theo $\sqrt{\log(2k/\delta)/(2n)}$, trong khi thiết kế thích nghi dựa trên các điểm số kiểm tra cũ có thể làm quá khớp tập kiểm tra chỉ sau số lượt truy vấn ít hơn rất nhiều. Để chặn sai số khái quát hóa chỉ từ lỗi huấn luyện, lý thuyết học thống kê đo dung lượng lớp giả thuyết bằng số chiều VC là $v$, tức kích thước tập điểm lớn nhất mà lớp hàm có thể phân rã ($v = d + 1$ đối với các nửa không gian tuyến tính trong $\mathbb{R}^d$), mang lại cận đều $O(\sqrt{v/n})$ giải thích vì sao mô hình tuyến tính không thể học thuộc lòng các tập dữ liệu lớn dù cận này vẫn rỗng đối với các mạng sâu dư tham số.

<!--en:2294243a-->
## Bài tập

<!--en:81b67333-->
1. **Hai mô hình, một tập kiểm tra.** Một bài báo công bố mô hình A đạt 91.2% và mô hình B đạt 91.6% trên tập kiểm tra gồm 10 000 ảnh.
    1. Hãy tính sai số chuẩn của từng độ chính xác cùng bán kính tin cậy 95% theo xấp xỉ chuẩn. Chênh lệch 0.4 điểm phần trăm có ý nghĩa thống kê không nếu hai mô hình được đánh giá trên hai tập kiểm tra độc lập có cùng kích thước này?
    1. Thực tế cả hai mô hình đã được đánh giá trên cùng 10 000 bức ảnh đó. Hãy giải thích vì sao câu hỏi lúc này chỉ xoay quanh những bức ảnh mà hai mô hình dự đoán trái ngược nhau, và mô tả cách bạn đưa ra kết luận nếu bài báo cho biết trên từng ảnh kiểm tra mô hình nào đoán đúng.
    1. Tập kiểm tra cần lớn đến mức nào để mức chênh lệch 0.4 điểm phần trăm giữa hai mô hình đánh giá độc lập vượt ra ngoài bán kính tin cậy?

<!--en:92a83d64-->
1. **Không có lỗi trên tập kiểm tra.** Một bộ phân loại không mắc lỗi nào trên tập kiểm tra gồm $n$ ví dụ.
    1. Hãy nêu khoảng tin cậy mà xấp xỉ chuẩn báo cáo khi thay $\epsilon(f)$ bằng $\epsilon_\mathcal{D}(f)$, cùng khoảng tin cậy Hoeffding tương ứng.
    1. Hãy chứng minh rằng một bộ phân loại có lỗi quần thể $\epsilon$ sẽ không mắc lỗi nào trên $n$ ví dụ kiểm tra độc lập với xác suất $(1 - \epsilon)^n \leq e^{-n\epsilon}$. Từ đó suy ra rằng nếu $\epsilon \geq 3/n$ thì một tập kiểm tra không có lỗi nào xảy ra với xác suất dưới 0.05 ("quy tắc số ba").
    1. Hãy so sánh $3/n$ với bán kính Hoeffding tại $n = 100$ và $n = 10{,}000$, rồi giải thích sự khác biệt.

<!--en:004bc261-->
1. **Rò rỉ tập kiểm tra.** Một người khác nắm giữ tập kiểm tra $\mathcal{D}$ gồm $n$ ví dụ mang nhãn nhị phân và chỉ công bố phần đầu vào. Bạn được phép nộp bất kỳ mô hình $f$ nào mà không bị giới hạn lớp mô hình, và chỉ nhận lại lỗi kiểm tra $\epsilon_\mathcal{D}(f)$ của nó.
    1. Hãy đưa ra một chiến lược khôi phục lại toàn bộ nhãn kiểm tra, từ đó thu được một mô hình có lỗi kiểm tra bằng $0$ bất kể lỗi quần thể của nó bằng bao nhiêu, và đếm số lần nộp mô hình mà chiến lược ấy sử dụng.
    1. Mỗi kết quả trả về $\epsilon_\mathcal{D}(f)$ chỉ nhận một trong $n+1$ giá trị khả dĩ. Hãy dùng nhận xét này để tìm cận dưới cho số lần nộp mà bất kỳ chiến lược nào cũng cần nhằm phân biệt toàn bộ $2^n$ cách gán nhãn.
   :exlabel:`ex_generalization-classification-leaking-test-set`

<!--en:a64688b0-->
1. [code] **Tập kiểm định cho Fashion-MNIST.** Chương này đã chọn mô hình dựa trên 10 000 ảnh kiểm tra. Thay vào đó, hãy tách riêng 10 000 ảnh trong số 60 000 ảnh huấn luyện làm tập kiểm định, và chỉ huấn luyện hồi quy softmax trên 50 000 ảnh còn lại.
    1. Hãy chọn tốc độ học từ tập $\{0.01, 0.03, 0.1, 0.3, 1\}$ dựa trên độ chính xác trên tập kiểm định.
    1. Hãy đánh giá mô hình được chọn đúng một lần trên tập ảnh kiểm tra, rồi so sánh độ chính xác kiểm tra với độ chính xác kiểm định của nó. Độ chênh lệch có nằm trong bán kính của khoảng tin cậy 95% ứng với 10 000 ví dụ hay không?
    1. Hãy giải thích vì sao độ chính xác kiểm tra được đo một lần sau khi chọn mô hình là ước lượng không chệch cho mô hình đã chọn, trong khi độ chính xác kiểm định cao nhất thì không.
   :exlabel:`ex_generalization-classification-validation-split`

<!--en:e5b9e697-->
1. **Số chiều VC của bộ phân loại tuyến tính.** ● Xét họ các bộ phân loại tuyến tính $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top \mathbf{x} + b)$ trên $\mathbb{R}^d$.
    1. Hãy chứng minh rằng chúng phân rã $d+1$ điểm $\mathbf{0}, \mathbf{e}_1, \ldots, \mathbf{e}_d$. Cho các nhãn tùy ý $y_0, y_1, \ldots, y_d \in \{\pm 1\}$, hãy dựng $b$ và $\mathbf{w}$ sinh ra đúng các nhãn đó. Gợi ý: $f(\mathbf{0})$ chỉ phụ thuộc vào riêng $b$, nên hãy chọn $b$ trước.
    1. Xét $\mathbf{x}_1, \ldots, \mathbf{x}_{d+2} \in \mathbb{R}^d$. Hãy chứng minh rằng $d + 2$ vector $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$, trong đó mỗi vector $\mathbf{x}_i$ được nối thêm số 1 ở cuối, phụ thuộc tuyến tính với nhau, nghĩa là $\sum_i a_i [\mathbf{x}_i, 1] = \mathbf{0}$ với các hệ số $a_i$ không đồng thời bằng không. Gọi $I$ là tập các chỉ số có $a_i > 0$ và $J$ là tập các chỉ số có $a_i < 0$. Hãy chứng minh rằng không tập nào rỗng và không bộ phân loại tuyến tính nào gán nhãn $+1$ cho mọi điểm thuộc $I$ đồng thời gán nhãn $-1$ cho mọi điểm thuộc $J$. Gợi ý: hãy tính tổng $\sum_i a_i (\mathbf{w}^\top \mathbf{x}_i + b)$ theo hai cách.
    1. Hãy kết luận rằng số chiều VC bằng $d + 1$, đồng thời chứng minh rằng bao lồi của $\{\mathbf{x}_i : i \in I\}$ và bao lồi của $\{\mathbf{x}_j : j \in J\}$ giao nhau.
   :exlabel:`ex_generalization-classification-linear-vc`

<!--en:c95a590c-->
1. **Số chiều VC của đa thức.** Số chiều VC của lớp các bộ phân loại $f(x) = \operatorname{sign}(p(x))$ với $p$ là đa thức bậc tối đa bằng năm theo biến $x \in \mathbb{R}$ bằng bao nhiêu? Kết quả bằng bao nhiêu đối với $\mathbf{x} \in \mathbb{R}^d$? Gợi ý: bộ phân loại như vậy chính là một bộ phân loại tuyến tính trên các đơn thức của $\mathbf{x}$. Sau đó hãy cho biết cận VC dự đoán điều gì cho lỗi huấn luyện của bộ phân loại đa thức bậc năm trên Fashion-MNIST, và vì sao không ai huấn luyện mô hình như thế.

<!--en:a5698e8c-->
[Thảo luận](https://d2l.discourse.group/t/6829)

<!--en:f9b96ebe-->
Khái quát hóa trong phân loại: thanh sai số, tái sử dụng tập kiểm tra và lý thuyết VC<br>**lỗi thực nghiệm và lỗi quần thể · khoảng CLT và Hoeffding · cận hợp · quá khớp thích nghi · phân rã và số chiều VC**

<!--en:f58e5766-->
::: {.slide title="Hai rào cản giữa độ chính xác đo được và độ chính xác thực"}

<!--en:cf19954c-->
[Vì sao khái quát hóa cần lý thuyết định lượng]{.kicker}

<!--en:855e2278-->
Bộ phân loại Fashion-MNIST của ta đạt $\sim 83\%$ trên $10{,}000$ ảnh kiểm định và $\sim 84\%$ trên $60{,}000$ ảnh huấn luyện. Ta có thể tin tưởng hai con số ấy tới đâu trên những mẫu trang phục tương lai?

<!--en:526f9544-->
- **Bất định mẫu hữu hạn và tái sử dụng tập kiểm tra:** Ngay cả một tập kiểm tra chưa từng chạm tới gồm $n = 10{,}000$ ảnh vẫn mang thanh sai số thống kê, và việc truy vấn tập đó lặp đi lặp lại để chọn mô hình sẽ làm xói mòn các đảm bảo ấy.

<!--en:c9bc5577-->
- **Ghi nhớ so với học thực chất:** Một bộ ghi nhớ kiểu bảng tra cứu đạt độ chính xác huấn luyện $100\%$ (lỗi $0\%$) nhưng đoán ngẫu nhiên trên ảnh mới. Vì sao lỗi huấn luyện thấp lại chứng nhận chất lượng cho mô hình *tuyến tính* trong khi lỗi bằng không của bộ ghi nhớ chẳng chứng nhận điều gì?

<!--en:139e5e2a-->
::: {.slide title="Lỗi thực nghiệm và lỗi quần thể của một bộ phân loại cố định"}

<!--en:41523816-->
[Lỗi kiểm tra dưới dạng trung bình nhị thức]{.kicker}

<!--en:4b317773-->
Cố định một bộ phân loại duy nhất $f$ **trước khi** lấy tập kiểm tra i.i.d. $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim P(X, Y)$:

<!--en:b8b8637e-->
- **Trung bình Bernoulli không chệch:** Mỗi chỉ báo lỗi là một phép thử độc lập $\mathrm{Bernoulli}(\epsilon(f))$ có $\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$ và sai số chuẩn:
  $$\mathrm{SE}\big(\epsilon_{\mathcal{D}}(f)\big) = \sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}} \le \frac{0.5}{\sqrt{n}}$$

<!--en:f2557567-->
- **Mốc tham chiếu ($\epsilon \approx 0.17, n = 10\text{k}$):** $\mathrm{SE} \approx 0.38\%$; muốn giảm một nửa sai số này cần lượng dữ liệu kiểm tra gấp $4\times$.

<!--en:86d1d0d4-->
::: {.slide title="Khoảng tin cậy tiệm cận 95% qua định lý giới hạn trung tâm"}

<!--en:63957883-->
[Ý nghĩa của n = 10 000 ví dụ kiểm tra]{.kicker}

<!--en:d2ce999e-->
Theo định lý giới hạn trung tâm, $\epsilon_{\mathcal{D}}(f)$ nằm trong phạm vi $1.96$ lần sai số chuẩn quanh $\epsilon(f)$ với xác suất $\approx 0.95$:

<!--en:a729746a-->
- **Bán kính trên Fashion-MNIST ($\epsilon = 0.17, n = 10\text{k}$):** $r_{\text{normal}} = 1.96 \times 0.0038 \approx \pm 0.7\%$.

<!--en:952fbd7f-->
- **Ý nghĩa mốc $n = 10{,}000$:** Trong trường hợp xấu nhất ($\epsilon = 1/2$), bán kính $\le \pm 1\%$ đòi hỏi $n \ge (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ ảnh kiểm tra, nên các tập kiểm tra $10{,}000$ ảnh của MNIST, Fashion-MNIST và CIFAR-10 ghim độ chính xác trong khoảng một điểm phần trăm.

<!--en:6a035b84-->
::: {.slide title="Đảm bảo mẫu hữu hạn qua bất đẳng thức Hoeffding"}

<!--en:65acd850-->
[Tập trung xác suất không phụ thuộc phân phối]{.kicker}

<!--en:b0400748-->
Khi $\epsilon_{\mathcal{D}}(f) = 0$ trên một tập kiểm tra nhỏ, bán kính chuẩn thay thế trực tiếp sụp về $0$. **Bất đẳng thức Hoeffding** cung cấp một cận mẫu hữu hạn chính xác cho mọi $n$ và mọi $\epsilon(f) \in [0, 1]$:

<!--en:18299ba2-->
- **Bán kính tin cậy chính xác mức $(1 - \delta)$:**
  $$r_{\text{Hoeffding}} = \sqrt{\frac{\log(2/\delta)}{2n}}$$

<!--en:fe60825b-->
- **Chi phí của đảm bảo mẫu hữu hạn:** Ở độ tin cậy $95\%$ ($\delta = 0.05$) và $r \le 0.01$, Hoeffding đòi hỏi $n \ge 18{,}445$ ($\approx 2\times$ cỡ mẫu chuẩn $9{,}604$; cả hai đều giả định phương sai $1/4$, nhưng cận đuôi hàm mũ lỏng hơn phân vị chuẩn).

<!--en:0ba3bbef-->
::: {.slide title="Độ bao phủ thực nghiệm: khoảng chuẩn so với khoảng Hoeffding"}

<!--en:85cf3902-->
[Mô phỏng Monte Carlo theo kích thước tập kiểm tra]{.kicker}

<!--en:9aa86c3a-->
Mô phỏng $10{,}000$ tập kiểm tra độc lập tại mỗi kích thước $n \in [100, 10{,}000]$ cho $\epsilon = 0.17$ và $\epsilon = 0.01$ để so sánh tỷ lệ bao phủ thực tế của khoảng $95\%$:

<!--en:40aea809-->
- **Lỗi vừa phải ($\epsilon = 0.17$, màu lam):** Khoảng chuẩn thay thế trực tiếp (nét liền) bám sát mức bao phủ $95\%$ ở mọi $n$, trong khi khoảng Hoeffding (nét đứt) thiên về bảo toàn (độ bao phủ trên $99.9\%$).

<!--en:9af34a50-->
- **Lỗi sát không ($\epsilon = 0.01$, màu cam):** Với $n \le 200$, có $\sim 13\%\text{--}37\%$ số tập kiểm tra không ghi nhận lỗi nào ($\epsilon_{\mathcal{D}} = 0$), khiến khoảng chuẩn thay thế trực tiếp bị hụt độ bao phủ xuống chỉ còn $\sim 63\%$.

<!--en:52ec2579-->
- **Hoeffding luôn đảm bảo ở mọi nơi:** Luôn nằm phía trên đường chấm chấm $0.95$.

<!--en:8c575b0b-->
::: {.slide title="So sánh k bộ phân loại cố định: cận hợp"}

<!--en:0f8b499a-->
[Độ chệch chọn lọc trên tập kiểm tra dùng chung]{.kicker}

<!--en:1db6ed10-->
Đánh giá $k$ mô hình cố định $f_1, \ldots, f_k$ trên *cùng một* tập kiểm tra $\mathcal{D}$ làm xác suất thất bại nhân lên tối đa $k$ lần (**cận hợp** của Boole):

<!--en:f3ceab64-->
Đặt vế phải bằng $\delta$ thu được bán kính tin cậy đồng thời:

<!--en:5c827fce-->
- **Tốc độ tăng nhẹ theo $\sqrt{\log k}$:** Tại $n = 10{,}000, \delta = 0.05$, bán kính chỉ mở rộng từ tốn từ $1.36\%$ ($k = 1$) lên $2.30\%$ ($k = 10^3$) và $2.96\%$ ($k = 10^6$).

<!--en:22651b46-->
::: {.slide title="Độ chệch chọn lọc thổi phồng mô hình tốt nhất trong k bộ tung đồng xu ra sao"}

<!--en:ad84eaa1-->
[Chọn lọc thiên vị mô hình gặp may nhất]{.kicker}

<!--en:14cadb7c-->
Ngay cả khi cả $k$ mô hình đều được cố định trước lúc xem $\mathcal{D}$, việc báo cáo $\max_{1 \le j \le k} \text{acc}_{\mathcal{D}}(f_j)$ vẫn chọn đúng lần rút thăm may mắn nhất:

<!--en:00596e8b-->
- **Thí nghiệm ($n = 1{,}000$ nhãn, $k = 10{,}000$ bộ đoán ngẫu nhiên):** Từng bộ phân loại đều chỉ tung một đồng xu cân bằng độc lập (độ chính xác quần thể thực $= 0.50$).

<!--en:097e731a-->
- **Mức thổi phồng logarit:** Điểm kiểm tra cao nhất trong $k$ bộ đoán ngẫu nhiên đầu tiên leo đều dọc theo $0.5 + \sqrt{\frac{\log k}{2n}}$, chạm mức **$\approx 0.56$** tại $k = 10{,}000$ dù không học được chút tín hiệu thực nào.

<!--en:2cfadfe8-->
::: {.slide title="Quá khớp thích nghi phá vỡ cận hợp"}

<!--en:d3c98ad0-->
[Khi điểm số kiểm tra cũ dẫn dắt thiết kế mô hình mới]{.kicker}

<!--en:288dfc5c-->
Khi kỹ sư dùng phản hồi từ tập kiểm tra để thiết kế mô hình kế tiếp (*tái sử dụng thích nghi*), hiện tượng quá khớp phá vỡ cận $\sqrt{\log k}$:

<!--en:5c87aca6-->
- **Từ $50\%$ vọt lên $\sim 70\%$ sau $1{,}000$ truy vấn:** Lấy biểu quyết đa số của các bộ tung đồng xu có điểm $> 0.50$ trên tập kiểm tra đạt tới **độ chính xác kiểm tra $\sim 70\%$** dù vẫn chỉ đạt $50\%$ trên dữ liệu mới.

<!--en:e683c45c-->
- **Kỷ luật chia ba tập dữ liệu:** Huấn luyện trên `train`, chọn mô hình trên `val` và chỉ chạm vào `test` **đúng một lần**.

<!--en:31371f15-->
::: {.slide title="Hội tụ đều trên một lớp giả thuyết"}

<!--en:4f546895-->
[Lý thuyết học thống kê]{.kicker}

<!--en:d1b8d511-->
Vì mô hình sau huấn luyện $f_{\mathcal{S}} \in \mathcal{F}$ phụ thuộc vào tập huấn luyện $\mathcal{S}$, muốn chứng nhận $\epsilon(f_{\mathcal{S}})$ ta phải chặn độ chênh xấu nhất trên *tất cả* $f \in \mathcal{F}$ cùng một lúc (**hội tụ đều**):

<!--en:2534a8c8-->
- **Lớp giả thuyết hữu hạn ($|\mathcal{F}| < \infty$):** Áp dụng cận hợp trên $k = |\mathcal{F}|$, với xác suất $\ge 1 - \delta$ đồng thời cho mọi $f \in \mathcal{F}$:
  $$\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + \sqrt{\frac{\log(2|\mathcal{F}|/\delta)}{2n}}$$

<!--en:411af2f0-->
::: {.slide title="Từ lớp hàm vô hạn đến số cách gán nhãn hữu hạn"}

<!--en:c0868215-->
[Vì sao bộ ghi nhớ thất bại còn mô hình tuyến tính khái quát hóa được]{.kicker}

<!--en:f0fc2a88-->
Điều gì xảy ra nếu $|\mathcal{F}| = \infty$, chẳng hạn họ các nửa không gian tuyến tính liên tục $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ trên $\mathbb{R}^d$?

<!--en:e164f8eb-->
- **Số phép lưỡng phân hữu hạn trên $n$ điểm:** Trên bất kỳ $n$ điểm $\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}$ nào, chỉ có tối đa $2^n$ cách gán nhãn nhị phân $\pm 1$ (Vapnik và Chervonenkis, 1971).

<!--en:769d64d2-->
- **Phân rã và số chiều VC:** Lớp $\mathcal{F}$ **phân rã** $m$ điểm nếu nó tạo ra được đủ cả $2^m$ cách gán nhãn nhị phân trên chúng; **số chiều VC** $v = \mathrm{VC}(\mathcal{F})$ là giá trị $m$ lớn nhất mà $\mathcal{F}$ có thể phân rã ($v = \infty$ đối với các bộ ghi nhớ không ràng buộc).

<!--en:9d0a6625-->
::: {.slide title="Phân rã trên mặt phẳng: đường thẳng có số chiều VC bằng 3"}

<!--en:0899425e-->
[Trực giác hình học cho số chiều VC]{.kicker}

<!--en:efcd8496-->
Xét các nửa mặt phẳng tuyến tính có định hướng $f(\mathbf{x}) = \operatorname{sign}(w_1 x_1 + w_2 x_2 + b)$ trong $\mathbb{R}^2$:

<!--en:96638d54-->
- **$\mathrm{VC} \ge 3$ (trái):** Bất kỳ $3$ điểm không thẳng hàng nào trong $\mathbb{R}^2$ đều tách được theo đủ $2^3 = 8$ cách bằng một đường thẳng.

<!--en:96f2fe70-->
- **$\mathrm{VC} < 4$ (giữa và phải):** *Không* tập $4$ điểm nào trong $\mathbb{R}^2$ có thể bị phân rã. Nếu $4$ điểm tạo thành tứ giác lồi (giữa), một đường thẳng không thể tách hai đỉnh đối diện theo đường chéo (`+` so với `-`); nếu một điểm nằm bên trong tam giác tạo bởi ba điểm kia (phải), mọi nửa mặt phẳng chứa ba đỉnh đều tự động chứa luôn điểm bên trong. Do đó $\mathrm{VC} = 3$.

<!--en:3e944268-->
::: {.slide title="Số chiều VC của bộ phân loại tuyến tính trong không gian d chiều"}

<!--en:0e00b297-->
[Đo dung lượng mà không đếm tham số một cách mù quáng]{.kicker}

<!--en:8dab4b63-->
Trong $\mathbb{R}^d$, các nửa không gian tuyến tính $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ có số chiều VC chính xác:

<!--en:27298152-->
- **Cận dưới ($v \ge d + 1$):** Gốc tọa độ $\mathbf{0}$ cùng $d$ vector cơ sở chính tắc $\mathbf{e}_1, \ldots, \mathbf{e}_d$ được phân rã một cách độc lập.

<!--en:f6458173-->
- **Cận trên ($v \le d + 1$, định lý Radon):** Bất kỳ $d + 2$ điểm nâng $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$ nào cũng phụ thuộc tuyến tính, tách thành hai tập con có bao lồi giao nhau nên không siêu phẳng nào tách rời được chúng.

<!--en:60dfb2eb-->
- **VC $\neq$ số lượng tham số:** Họ hàm $f_\omega(x) = \operatorname{sign}(\sin(\omega x))$ chỉ có $1$ tham số nhưng lại có $v = \infty$.

<!--en:40cd4c21-->
::: {.slide title="Bổ đề Sauer và cận khái quát hóa VC"}

<!--en:5b4a6d22-->
[Tốc độ tăng đa thức của số phép lưỡng phân]{.kicker}

<!--en:88c0594a-->
Vì sao số chiều VC hữu hạn $v < \infty$ lại đảm bảo hội tụ đều?

<!--en:a0bc6be6-->
- **Bổ đề Sauer–Shelah:** Với $n \ge v$, số cách gán nhãn nhị phân phân biệt mà $\mathcal{F}$ có thể tạo ra trên *bất kỳ* $n$ điểm nào bị chặn trên ở mức $\sum_{i=0}^v \binom{n}{i} \le (en/v)^v = O(n^v)$ thay vì $2^n$.

<!--en:e05cb2f2-->
- **Cận khái quát hóa VC:** Với xác suất $\ge 1 - \delta$, đồng thời cho **mọi** $f \in \mathcal{F}$:
  $$\epsilon(f) \;\le\; \epsilon_{\mathcal{S}}(f) + c\sqrt{\frac{v + \log(1/\delta)}{n}}$$

<!--en:0123cd33-->
::: {.slide title="Điểm mạnh và giới hạn của lý thuyết VC trong học sâu"}

<!--en:0d5e7de8-->
[Cận lỏng không phụ thuộc phân phối so với đánh giá trên tập tách riêng]{.kicker}

<!--en:4466992c-->
Cận VC cho ta biết điều gì về Fashion-MNIST và về các mạng sâu?

<!--en:0b9cc0d1-->
- **Vì sao mô hình tuyến tính không thể học vẹt ($n \gg d$):** Với một nửa không gian có $d = 784, v = 785, n = 60{,}000$, đại lượng $\sqrt{v/n} \approx 0.114$ chặn độ chênh dưới *mọi* phân phối sai khác hằng số nhân $c$ (độ chênh quan sát thực tế còn chặt hơn nhiều, $\sim 0.01$).

<!--en:f1d76ac9-->
- **Trở nên rỗng đối với mạng sâu:** Các mạng dư tham số khớp được cả nhãn ngẫu nhiên trên $n$ điểm ($v \ge n, \sqrt{v/n} \ge 1$), nên những chứng nhận sắc bén trong học sâu đều đến **sau khi huấn luyện** từ một tập kiểm tra tách riêng chưa từng chạm tới ($\pm 0.7\%$ tại $n = 10{,}000$).

<!--en:9b37182e-->
::: {.slide title="Kiểm tra khái niệm: chọn cỡ mẫu, không có lỗi và lý thuyết VC"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:b86a3cbe-->
Hãy kiểm tra khả năng nắm vững thống kê tập kiểm tra và lý thuyết VC của bạn qua ba bài toán:

<!--en:f5a9eb3d-->
1. **Thu nhỏ bán kính tin cậy:** Cần bao nhiêu ví dụ kiểm tra $n$ để đảm bảo bán kính tin cậy $95\%$ tối đa là $\pm 0.5$ điểm phần trăm ($t = 0.005$) trong trường hợp xấu nhất ($\epsilon = 1/2$) dưới xấp xỉ chuẩn so với dưới bất đẳng thức Hoeffding?

<!--en:2c94a961-->
2. **"Quy tắc số ba" khi không có lỗi kiểm tra (Bài tập 2):** Nếu bộ phân loại mắc **$0$ lỗi** trên tập kiểm tra gồm $n = 100$ ví dụ, vì sao khoảng chuẩn thay thế trực tiếp $0 \pm 0$ lại gây hiểu nhầm, và với mức lỗi quần thể $\epsilon$ nào thì $(1 - \epsilon)^n \le e^{-n\epsilon} \le 0.05$ nghiệm đúng?

<!--en:26cba7c6-->
3. **Biên quyết định bậc hai:** Số chiều VC của họ các bộ phân loại bậc hai $f(\mathbf{x}) = \operatorname{sign}(w_0 + w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_1 x_2 + w_5 x_2^2)$ trên mặt phẳng $\mathbb{R}^2$ bằng bao nhiêu?

<!--en:dedf2694-->
**Đáp án:** **(1)** Giảm một nửa bán kính từ $0.01$ xuống $0.005$ làm nhân $n$ lên gấp $4$: xấp xỉ chuẩn cần $(1.96 \times 0.5 / 0.005)^2 = 38{,}416$ ví dụ; Hoeffding cần $\log(40)/(2 \times 0.005^2) \approx 73{,}778$. **(2)** Khi quan sát thấy $0$ lỗi, phương sai thay thế trực tiếp triệt tiêu; giải $e^{-n\epsilon} \le 0.05$ $\iff$ $\epsilon \ge \frac{\log 20}{n} \approx \frac{3}{n}$ cho **quy tắc số ba $[0,\; 3/n]$** ($[0, 3\%]$ tại $n = 100$, chặt hơn nhiều so với cận $O(1/\sqrt{n})$ của Hoeffding là $\approx 13.6\%$). **(3)** Đây là nửa không gian tuyến tính trong ánh xạ đặc trưng nâng $5$ chiều $\phi(x_1, x_2) = (x_1, x_2, x_1^2, x_1 x_2, x_2^2)$ cộng hệ số điều chỉnh $w_0$, nên $\mathrm{VC} = 5 + 1 = 6$.

<!--en:f546fe7a-->
::: {.slide title="Tóm tắt: các đảm bảo khái quát hóa trong phân loại"}

<!--en:27de615d-->
[Tóm tắt mục]{.kicker}

<!--en:5db3ac71-->
| Chế độ / bối cảnh | Cận lỗi / bán kính (độ tin cậy $95\%$, $\delta = 0.05$) | Quy luật mở rộng và bài học thực tế |

<!--en:6139ddee-->
| **Một mô hình cố định (chuẩn CLT)** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le 1.96\sqrt{\epsilon(1-\epsilon)/n} \le 0.98/\sqrt{n}$ | $\pm 0.7\%$ trên Fashion-MNIST ($n = 10\text{k}$); cần $n \ge 9{,}604$ cho mức xấu nhất $\pm 1\%$ |

<!--en:fdcdeefb-->
| **Một mô hình cố định (Hoeffding)** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le \sqrt{\log(2/\delta)/(2n)}$ | Chính xác với mọi $n, \epsilon \in [0, 1]$; cần $n \ge 18{,}445$ cho $\pm 1\%$ ($\approx 2\times$ cỡ mẫu chuẩn $n$) |

<!--en:0df281e3-->
| **Tốt nhất trong $k$ mô hình cố định (cận hợp)** | $\max_{1\le j\le k}\big|\epsilon_{\mathcal{D}}(f_j) - \epsilon(f_j)\big| \le \sqrt{\log(2k/\delta)/(2n)}$ | Tăng chậm theo $\sqrt{\log k}$; tốt nhất trong $10\text{k}$ bộ tung đồng xu cân bằng đạt $\approx 0.56$ |

<!--en:a82b325a-->
| **Tái sử dụng tập kiểm tra thích nghi** | Phá vỡ cận hợp (có thể quá khớp chỉ sau $O(n)$ truy vấn) | Biểu quyết đa số của $1\text{k}$ bộ đoán đã lọc chạm $\sim 0.70$; chỉ tinh chỉnh trên tập kiểm định |

<!--en:45886bd1-->
| **Lớp giả thuyết hữu hạn $\mathcal{F}$** | $\sup_{f\in\mathcal{F}}\big|\epsilon_{\mathcal{S}}(f) - \epsilon(f)\big| \le \sqrt{\log(2|\mathcal{F}|/\delta)/(2n)}$ | Hội tụ đều trên mọi $f \in \mathcal{F}$, bao gồm cả mô hình đã huấn luyện $f_{\mathcal{S}}$ |

<!--en:9308bae3-->
| **Số chiều VC $v = \mathrm{VC}(\mathcal{F})$** | $\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + c\sqrt{(v + \log(1/\delta))/n}$ | $v = d + 1$ cho bộ phân loại tuyến tính trong $\mathbb{R}^d$; $v = \infty$ cho bộ ghi nhớ; rỗng với mạng sâu |
