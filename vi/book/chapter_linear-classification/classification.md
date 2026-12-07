<!--en:7cc9ced7-->
# Đánh giá bộ phân loại

<!--en:121a3d5c-->
Mô hình hồi quy softmax trên Fashion-MNIST của ta phân loại đúng xấp xỉ $83\%$ số ảnh kiểm định. Liệu độ chính xác cao hơn có phải lúc nào cũng đồng nghĩa với một bộ phân loại tốt hơn hay không? Điều đó chỉ đúng khi mọi lớp đều quan trọng ngang nhau và mọi loại lỗi đều gây ra mức chi phí y hệt nhau. Trong các hệ thống triển khai thực tế, ba điều kiện quen thuộc thường phá vỡ tính đối xứng ấy:

<!--en:7a43f517-->
1. **Mất cân bằng lớp:** Khi lớp dương tính mà ta quan tâm rất hiếm gặp (chẳng hạn chỉ $1\%$ bệnh nhân mắc bệnh hoặc $0.1\%$ giao dịch là gian lận), một bộ phân loại vô dụng lúc nào cũng dự đoán lớp đa số vẫn đạt độ chính xác $99\%$ hay $99.9\%$ dù không bắt được một ca dương tính nào.

<!--en:d8351fee-->
2. **Chi phí lỗi bất đối xứng:** Bỏ sót một căn bệnh đe dọa tính mạng (âm tính giả) tốn kém hơn gấp bội so với việc chỉ định làm thêm một xét nghiệm kiểm tra lại (dương tính giả).

<!--en:a8597bfb-->
3. **Quyết định dựa trên xác suất:** Các quy tắc quyết định ở chặng sau tác động trực tiếp lên giá trị số của xác suất dự đoán $\hat{\mathbf{y}}$, vốn chỉ đáng tin cậy khi bộ phân loại đã được *hiệu chuẩn*.

<!--en:14a27c94-->
Trong mục này, ta xây dựng các thước đo và công cụ chẩn đoán cho cả ba khía cạnh trên: *precision* và *recall*, *ngưỡng quyết định nhạy chi phí*, *biểu đồ độ tin cậy* cùng *sai số hiệu chuẩn kỳ vọng* (ECE) và kỹ thuật hậu xử lý *co giãn theo nhiệt độ*.

<!--en:a1da9ee3-->
## Giới hạn của độ chính xác

<!--en:417aa5c5-->
### Mất cân bằng lớp

<!--en:2bd57e26-->
Giả sử ta sàng lọc $100{,}000$ người cho một căn bệnh có tỷ lệ lưu hành $1\%$ ($1{,}000$ người mắc bệnh và $99{,}000$ người khỏe mạnh). Một quy tắc tầm thường phớt lờ mọi kết quả xét nghiệm và luôn dự đoán *khỏe mạnh* đạt độ chính xác tới $99\%$ dù không phát hiện nổi một bệnh nhân nào. Bây giờ hãy đem nó so sánh với một xét nghiệm sàng lọc thực thụ phát hiện được $90\%$ số người bệnh trong khi gắn cờ nhầm $5\%$ số người khỏe mạnh:

<!--en:a1277acc-->
| | mắc bệnh (dương tính) | khỏe mạnh (âm tính) |

<!--en:604bf2a8-->
| **dự đoán mắc bệnh** | $900$ (TP) | $4{,}950$ (FP) |

<!--en:1ec73e35-->
| **dự đoán khỏe mạnh** | $100$ (FN) | $94{,}050$ (TN) |

<!--en:5177f649-->
Trong ma trận nhầm lẫn nhị phân cỡ $2 \times 2$ này, bốn ô lần lượt là *dương tính thật* ($\textrm{TP} = 900$), *dương tính giả* ($\textrm{FP} = 4{,}950$), *âm tính giả* ($\textrm{FN} = 100$) và *âm tính thật* ($\textrm{TN} = 94{,}050$). Cộng dọc theo đường chéo chính cho độ chính xác $94{,}950 / 100{,}000 = 95\%$, nghĩa là độ chính xác thô lại xếp quy tắc vô dụng "luôn dự đoán khỏe mạnh" ($99\%$) cao hơn một xét nghiệm cứu mạng người ($95\%$).

<!--en:e532ec36-->
Để đánh giá hiệu năng riêng trên lớp dương tính, ta kết hợp hai tỷ số: *recall* (hay *độ nhạy* / *tỷ lệ dương tính thật*), tức tỷ lệ các ca dương tính thực sự được phát hiện, và *precision* (hay *giá trị dự đoán dương*), tức tỷ lệ các cảnh báo dương tính thực sự là dương tính:

<!--en:7295cc2f-->
Đọc dọc xuống cột thứ nhất cho $\textrm{recall} = 900 / 1{,}000 = 0.90$ (so với $0$ của quy tắc "luôn khỏe mạnh"). Đọc ngang theo hàng thứ nhất cho $\textrm{precision} = 900 / 5{,}850 \approx 0.15$: chỉ $15\%$ số người bị gắn cờ thực sự mắc bệnh, bởi $5\%$ báo động giả từ nhóm đa số khỏe mạnh khổng lồ ($4{,}950$) đã áp đảo $900$ ca dương tính thật (hiệu ứng định lý Bayes trong :numref:`subsec_probability_hiv_app`). Trong quy trình sàng lọc lâm sàng hai giai đoạn, mức recall $90\%$ đi cùng precision $15\%$ lại rất lý tưởng: xét nghiệm bước đầu chi phí thấp bắt được gần như mọi bệnh nhân và chỉ chuyển $5{,}850$ người bị gắn cờ sang xét nghiệm khẳng định chuyên sâu.

<!--en:6e6fd21c-->
Hãy giữ cố định recall nội tại ($0.90$) và tỷ lệ báo động giả ($0.05$) của xét nghiệm trong khi quét tỷ lệ lưu hành bệnh qua các mức $\{0.1\%, 1\%, 10\%, 50\%\}$:

<!--en:d197867b-->
Hãy để ý đại lượng nào thay đổi và đại lượng nào đứng yên: recall cùng tỷ lệ báo động giả là thuộc tính nội tại của *riêng bộ phân loại*, trong khi precision phụ thuộc mạnh vào *tỷ lệ lưu hành trong quần thể*.

<!--en:95def482-->
### Chi phí bất đối xứng

<!--en:ba3b1ab3-->
Giả sử việc bỏ sót một bệnh nhân gây thiệt hại $\kappa_{\textrm{FN}} = 100$ trong khi một báo động giả chỉ tốn $\kappa_{\textrm{FP}} = 1$ (còn các phán đoán đúng có chi phí bằng $0$). Khi đánh trọng số theo các mức phạt này, quy tắc "luôn khỏe mạnh" gánh chi phí kỳ vọng $100 \times 1{,}000 / 100{,}000 = 1.00$ trên mỗi người, trong khi xét nghiệm sàng lọc của ta chỉ tốn $(100 \times 100 + 1 \times 4{,}950) / 100{,}000 \approx 0.15$ trên mỗi người, thấp hơn gần bảy lần.

<!--en:fb21cc52-->
Tổng quát hơn, nếu bộ phân loại ước lượng xác suất $p = P(\textrm{sick} \mid \mathbf{x})$ cho một cá nhân, thì dự đoán *khỏe mạnh* có chi phí kỳ vọng $p\,\kappa_{\textrm{FN}}$ còn dự đoán *mắc bệnh* có chi phí kỳ vọng $(1 - p)\,\kappa_{\textrm{FP}}$. Dự đoán *mắc bệnh* sẽ cực tiểu hóa chi phí kỳ vọng bất cứ khi nào

<!--en:4be2540d-->
Chi phí bằng nhau ($\kappa_{\textrm{FN}} = \kappa_{\textrm{FP}}$) khôi phục lại ngưỡng quen thuộc $1/2$ (phân loại theo argmax). Tuy nhiên, với $\kappa_{\textrm{FN}} = 100$ và $\kappa_{\textrm{FP}} = 1$, ngưỡng tối ưu giảm xuống còn $1/101 \approx 0.01$: chỉ cần rủi ro dự đoán ở mức $2\%$ cũng đã đủ lý do để gắn cờ cảnh báo cho bệnh nhân. Hạ thấp ngưỡng quyết định sẽ nâng recall lên với cái giá là làm giảm precision (khi chi phí chưa được chỉ định cụ thể, người làm thực hành thường tóm tắt sự đánh đổi này qua trung bình điều hòa của precision và recall là *điểm F1* $= 2\,\textrm{precision}\cdot\textrm{recall}/(\textrm{precision} + \textrm{recall})$, hoặc quét qua mọi ngưỡng bằng đường cong ROC và đường cong precision–recall; xem Bài tập :exref:`ex_classification-roc-curves` và :exref:`ex_classification-auc-ranking-probability`).

<!--en:fc7e81a1-->
## Hiệu chuẩn

<!--en:0901b61b-->
### Biểu đồ độ tin cậy

<!--en:9a6aa76c-->
Những quy tắc quyết định nhạy chi phí như :eqref:`eq_cost-threshold` tác động trực tiếp lên giá trị số của $p$, nghĩa là chúng dựa vào giả định bộ phân loại đã được *hiệu chuẩn*: trong số tất cả các ví dụ mà bộ phân loại dự đoán với độ tự tin $\hat{p} \approx 0.80$, cần có xấp xỉ $80\%$ ví dụ thực sự chính xác.

<!--en:7637c572-->
Trong bài toán phân loại $q$ lớp, ta kiểm tra mức hiệu chuẩn của lớp đứng đầu bằng cách ghi lại *độ tự tin* $\hat{p}^{(i)} = \max_j \hat{y}^{(i)}_j$ và chỉ báo dự đoán đúng $c^{(i)} = \mathbf{1}(\operatorname{argmax}_j \hat{y}^{(i)}_j = y^{(i)})$ cho từng dự đoán trên tập kiểm định, chia các ví dụ vào những khoảng độ tự tin $[0, 0.1), [0.1, 0.2), \ldots, [0.9, 1.0]$, rồi so sánh độ tự tin trung bình $\bar{p}_b$ của từng khoảng với độ chính xác thực nghiệm $a_b$ trong khoảng đó. Vẽ $a_b$ theo $\bar{p}_b$ cho ta *biểu đồ độ tin cậy* (nơi một mô hình hiệu chuẩn hoàn hảo nằm dọc theo đường chéo $a_b = \bar{p}_b$), còn độ lệch trung bình có trọng số theo cỡ mẫu định nghĩa *sai số hiệu chuẩn kỳ vọng* (ECE):

<!--en:f2496eb4-->
Hãy huấn luyện mô hình `SoftmaxRegression` súc tích của ta trên Fashion-MNIST, thu thập các logit kiểm định `O` cùng nhãn `y`, rồi tính thống kê độ tin cậy theo từng khoảng, chỉ số ECE và vẽ biểu đồ độ tin cậy:

<!--en:360c46ef-->
Để tính độ tự tin của từng dự đoán, ta áp dụng hàm softmax đã dịch chuyển ổn định số (:numref:`sec_softmax_scratch`) lên các logit trong NumPy rồi lấy xác suất lớn nhất trên mỗi hàng.

<!--en:0fa013f2-->
Tiếp theo, hàm `reliability(conf, correct, num_bins=10)` gom các dự đoán kiểm định vào mười khoảng độ tự tin có bề rộng bằng nhau thông qua `np.bincount`, trả về số lượng mẫu mỗi khoảng `n`, độ tự tin trung bình `mean_conf`, độ chính xác thực nghiệm `acc` và chỉ số `ece` có trọng số theo cỡ mẫu:

<!--en:8dd1aa37-->
Lọc giữ lại các khoảng có đủ dữ liệu với ít nhất $100$ dự đoán (`used = n >= 100`) để các tỷ số nhiễu do cỡ mẫu nhỏ không làm méo đường cong, ta vẽ `acc[used]` theo `mean_conf[used]` bên cạnh đường chéo lý tưởng $y = x$:

<!--en:568a4892-->
Trên tất cả các khoảng có đủ mẫu ($n_b \geq 100$), độ chính xác thực nghiệm bám sát độ tự tin trung bình trong phạm vi tám điểm phần trăm và nằm hơi *nhỉnh hơn* đường chéo (độ tự tin trung bình $\sim 81\%$ so với độ chính xác $\sim 83\%$, cho mức ECE dưới $0.03$). Không giống các mạng sâu dư tham số vốn thường trở nên quá tự tin nghiêm trọng, hồi quy softmax nông trên Fashion-MNIST vốn đã được hiệu chuẩn tốt (chỉ hơi thiếu tự tin nhẹ).

<!--en:3b6a1d9b-->
### Co giãn theo nhiệt độ

<!--en:5d23e99b-->
Khi biểu đồ độ tin cậy cho thấy sự lệch chuẩn, *co giãn theo nhiệt độ* :cite:`Guo.Pleiss.Sun.Weinberger.2017` mang lại một cách khắc phục hậu xử lý chỉ gồm một tham số duy nhất: giữ nguyên các trọng số đã huấn luyện, chia các logit cho một nhiệt độ vô hướng $T > 0$ (:numref:`sec_softmax`) và khớp $T$ nhằm cực tiểu hóa entropy chéo trên một phần tách riêng của tập kiểm định. Vì phép chia cho $T > 0$ bảo toàn thứ tự các logit, co giãn theo nhiệt độ không bao giờ làm thay đổi bất kỳ nhãn lớp dự đoán nào hay làm xê dịch độ chính xác; nó chỉ co giãn lại mức độ tự tin ($T > 1$ kìm bớt sự quá tự tin; $T < 1$ làm sắc nét thêm khi mô hình thiếu tự tin). Hãy khớp $T$ trên nửa đầu của tập kiểm định Fashion-MNIST và kiểm tra ECE trên nửa còn lại:

<!--en:1fafa900-->
Nhất quán với đường cong độ tin cậy hơi thiếu tự tin của ta, nhiệt độ khớp được nằm ngay dưới mức $1$ ($T \approx 0.9$), giữ cho chỉ số ECE vốn đã rất nhỏ gần như không thay đổi.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:ac2f57c3-->
Độ chính xác thô chỉ là thước đo thỏa đáng khi các lớp cân bằng và mọi lỗi đều có chi phí như nhau. Khi các ví dụ dương tính hiếm gặp, số ca âm tính thật lấn át độ chính xác tổng thể, nên ta tách việc đánh giá phát hiện dương tính thành *recall* ($\textrm{TP}/(\textrm{TP}+\textrm{FN})$, thuộc tính nội tại của bộ phân loại) và *precision* ($\textrm{TP}/(\textrm{TP}+\textrm{FP})$, đại lượng biến thiên theo tỷ lệ lưu hành trong quần thể qua định lý Bayes). Khi âm tính giả và dương tính giả mang mức chi phí khác nhau $\kappa_{\textrm{FN}}$ và $\kappa_{\textrm{FP}}$, chi phí kỳ vọng đạt cực tiểu bằng cách dự đoán dương tính bất cứ khi nào $p > \kappa_{\textrm{FP}}/(\kappa_{\textrm{FP}} + \kappa_{\textrm{FN}})$, một quy tắc đòi hỏi các xác suất dự đoán phải được hiệu chuẩn. Biểu đồ độ tin cậy và sai số hiệu chuẩn kỳ vọng giúp kiểm định sự tương thích đó, còn việc khớp hậu xử lý một nhiệt độ duy nhất $T > 0$ trên dữ liệu tách riêng giúp co giãn lại độ tự tin mà không làm thay đổi độ chính xác.

<!--en:2294243a-->
## Bài tập

<!--en:54de36c7-->
1. **Quyết định tối ưu và quyền từ chối.** Trong một bài toán đa lớp, gọi $\kappa_{ij}$ là chi phí của việc dự đoán lớp $i$ khi lớp thực sự là $j$, và gọi $p(j \mid x)$ là xác suất của lớp $j$ khi biết đầu vào $x$.
    1. Hãy viết chi phí kỳ vọng của việc dự đoán $i$ theo các chi phí thành phần cùng $p(j \mid x)$, rồi phát biểu quy tắc chọn lớp tối ưu $i$. Hãy kiểm tra rằng quy tắc đó rút gọn về :eqref:`eq_cost-threshold` trong trường hợp hai lớp.
    1. Giả sử đoán đúng có chi phí bằng $0$ còn đoán sai có chi phí $\lambda_s$, đồng thời cho phép bộ phân loại *từ chối* đưa ra phán đoán với một mức chi phí cố định $\lambda_r < \lambda_s$. Hãy suy dẫn ngưỡng trên xác suất của lớp đứng đầu mà khi vượt qua ngưỡng đó thì tự đoán tốt hơn từ chối.
    1. Trong chẩn đoán y khoa, chuyển ca bệnh sang bác sĩ chuyên khoa có chi phí thấp hơn nhiều so với chẩn đoán sai, chẳng hạn $\lambda_r/\lambda_s = 0.05$. Hãy tính ngưỡng này và nêu rõ bộ phân loại nên làm gì trước một dự đoán có độ tự tin $0.9$. Sau đó hãy mô tả một tình huống mà việc báo cáo toàn bộ phân phối $p(y \mid x)$ hỗ trợ bác sĩ tốt hơn cả việc tự đoán lẫn việc từ chối.

    *Phỏng theo Kevin Murphy, [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html), Bài tập 5.1.*

<!--en:172e14ac-->
1. **Hàm mất mát có trọng số theo lớp.** Trong ví dụ sàng lọc ở :numref:`subsec_beyond-accuracy`, bỏ sót một bệnh nhân gây thiệt hại lớn hơn nhiều so với báo động giả. Hãy gán cho mỗi lớp $j$ một trọng số $w_j > 0$ và huấn luyện $f$ trên hàm mất mát trung bình có trọng số theo lớp

   $$\frac{1}{n} \sum_{i=1}^n w_{y^{(i)}}\, l\big(f(\mathbf{x}^{(i)}), y^{(i)}\big),$$

   trong đó $l$ là mất mát entropy chéo và $y^{(i)}$ là lớp của ví dụ $i$, sao cho mỗi ví dụ thuộc lớp $j$ được tính $w_j$ lần.
    1. Giả sử các ví dụ huấn luyện được lấy theo xác suất tiên nghiệm lớp $p(y)$ và mật độ có điều kiện theo lớp $p(\mathbf{x} \mid y)$. Hãy chứng minh rằng mất mát kỳ vọng có trọng số theo lớp tỷ lệ thuận với mất mát kỳ vọng không trọng số dưới phân phối có cùng các mật độ có điều kiện theo lớp và có tiên nghiệm lớp tỷ lệ với $w_y\, p(y)$. Hãy gọi tên phép biến đổi thực hiện trên dữ liệu huấn luyện, thay vì trên hàm mất mát, mà mang lại cùng hiệu ứng như vậy.
    1. Cố định một đầu vào $\mathbf{x}$ có các xác suất lớp $p(j \mid \mathbf{x})$, và giả sử mô hình có thể xuất ra bất kỳ phân phối $\hat{\mathbf{y}}$ nào. Hãy chứng minh rằng mất mát kỳ vọng có trọng số
       $$-\sum_j w_j\, p(j \mid \mathbf{x}) \log \hat{y}_j$$
       đạt cực tiểu khi $\hat{y}_j \propto w_j\, p(j \mid \mathbf{x})$.
    1. Đối với hai lớp khỏe mạnh và mắc bệnh, hãy tìm ngưỡng trên $p(\textrm{sick} \mid \mathbf{x})$ mà vượt qua đó thì $\arg\max$ của $\hat{\mathbf{y}}$ này dự đoán là mắc bệnh, đồng thời chọn các trọng số sao cho ngưỡng ấy bằng đúng ngưỡng của :eqref:`eq_cost-threshold`. Hãy giải thích vì sao việc chọn $w_\textrm{sick} > w_\textrm{healthy}$ làm tăng recall và tác động thế nào tới số ca dương tính giả.

<!--en:eacb1094-->
1. **Hiệu chuẩn và tính hữu ích.** Một bài toán mười lớp có cùng số lượng ví dụ ở mỗi lớp.
    1. Một bộ phân loại phớt lờ đầu vào và luôn xuất ra xác suất $0.1$ cho mọi lớp, phá thế hòa một cách ngẫu nhiên. Hãy chứng minh rằng nó được hiệu chuẩn hoàn hảo và tính độ chính xác của nó.
    1. Một bộ phân loại khác dự đoán đúng trên 95% số ví dụ và lúc nào cũng báo cáo độ tự tin bằng $1$. Hãy vẽ biểu đồ độ tin cậy và tính sai số hiệu chuẩn kỳ vọng của nó.
    1. Hãy giải thích vì sao hiệu chuẩn và độ chính xác đo lường hai khía cạnh khác nhau, và vì sao không đại lượng nào thay thế được đại lượng kia khi quyết định dựa trên ngưỡng :eqref:`eq_cost-threshold`.

<!--en:c44b4167-->
1. [code] **Đường cong ROC.** Một bộ phân loại nhị phân xuất ra điểm số $s \in (0, 1)$ cho lớp dương tính có thể được phân ngưỡng tại bất kỳ $\tau \in [0, 1]$ nào chứ không riêng $\frac{1}{2}$: dự đoán dương tính bất cứ khi nào $s > \tau$. Đường cong *đặc trưng hoạt động của bộ thu* (ROC) biểu diễn tỷ lệ dương tính thật (recall) theo tỷ lệ dương tính giả $\textrm{FP}/(\textrm{FP}+\textrm{TN})$ khi $\tau$ quét từ $1$ xuống $0$. Hãy mô phỏng $1000$ ví dụ dương tính và $1000$ ví dụ âm tính có điểm số $s = \sigma(z)$, trong đó $\sigma(z) = 1/(1 + \exp(-z))$ là hàm sigmoid, $z \sim \mathcal{N}(\mu, 1)$ đối với mẫu dương và $z \sim \mathcal{N}(0, 1)$ đối với mẫu âm.
    1. Hãy tính và vẽ đường cong ROC ứng với $\mu \in \{0, 1, 2\}$, đồng thời cho biết hai đầu mút $\tau = 1$ và $\tau = 0$ tương ứng với những điểm nào trên đồ thị.
    1. Hãy chứng minh rằng một bộ phân loại có điểm số độc lập với nhãn sẽ vạch ra đường chéo xét theo kỳ vọng.
    1. Với $\mu = 2$, hãy vẽ *đường cong precision–recall* biểu diễn precision theo recall khi quét $\tau$, một lần với số lượng mẫu dương và mẫu âm bằng nhau, và một lần với mẫu dương chỉ chiếm 1% tổng số ví dụ (giữ 1000 mẫu âm và lấy 10 mẫu dương hoặc đánh lại trọng số). Hãy giải thích vì sao đường cong ROC không đổi theo tỷ lệ lưu hành trong khi đường cong precision–recall lại tụt xuống, và đường cong nào trong hai đường mô tả xét nghiệm sàng lọc của mục này sát thực hơn.
   :exlabel:`ex_classification-roc-curves`

<!--en:12f1181f-->
1. [code] **AUC dưới góc nhìn xác suất xếp hạng.** ● Bài tập này sử dụng các đường cong ROC cùng điểm số mô phỏng của Bài tập :exref:`ex_classification-roc-curves`.
    1. Hãy chứng minh rằng khi không có hai điểm số nào bằng nhau, diện tích dưới đường cong ROC bằng đúng xác suất để một ví dụ dương tính chọn ngẫu nhiên nhận điểm số cao hơn một ví dụ âm tính chọn ngẫu nhiên, khiến nó trở thành thước đo tóm tắt chất lượng xếp hạng không phụ thuộc ngưỡng.
    1. Hãy tính xác suất này dưới dạng đóng cho các điểm số mô phỏng và so sánh kết quả với diện tích hình thang dưới từng đường cong.
    1. Hãy áp dụng đường cong ROC và chỉ số AUC cho mô hình hồi quy softmax đã huấn luyện trên các ảnh kiểm định của hai lớp $a$ và $b$, lấy $a$ làm lớp dương tính với điểm số $s = \sigma(o_a - o_b)$ là hàm sigmoid của hiệu hai logit: giày thể thao so với xăng-đan, và áo sơ mi so với áo phông. Hãy đối chiếu thứ tự của hai giá trị AUC với các phần tử trong ma trận nhầm lẫn $\mathbf{C}$ ở :numref:`sec_softmax_scratch` trên cùng hai cặp lớp đó, rồi giải thích vì sao hai phép chẩn đoán này không nhất thiết phải thống nhất với nhau.
   :exlabel:`ex_classification-auc-ranking-probability`

<!--en:a409f106-->
1. [code] **Co giãn theo nhiệt độ.** Nội dung bài học khớp $T$ trên nửa đầu của tập ảnh kiểm định.
    1. Hãy vẽ biểu đồ độ tin cậy trên nửa sau của tập kiểm định trước và sau khi co giãn, đồng thời chỉ ra rằng độ chính xác không hề thay đổi.
    1. Hãy khớp $T$ trên tập ảnh huấn luyện để thay thế rồi so sánh với giá trị $T$ trong bài học. Hãy giải thích vì sao phép khớp này cần sử dụng dữ liệu mà mô hình chưa từng được huấn luyện trên đó.
    1. Hãy tính sai số hiệu chuẩn kỳ vọng của mô hình chưa co giãn khi chia thành 5 khoảng, 10 khoảng và 20 khoảng. Con số thu được phụ thuộc nhiều đến mức nào vào cách chia khoảng?

<!--en:9e600c28-->
[Thảo luận](https://d2l.discourse.group/t/6808)

<!--en:a3a9a641-->
[Thảo luận](https://d2l.discourse.group/t/6809)

<!--en:b6d8a399-->
[Thảo luận](https://d2l.discourse.group/t/6810)

<!--en:9edc49e3-->
[Thảo luận](https://d2l.discourse.group/t/17981)

<!--en:e439b3a5-->
Đánh giá bộ phân loại: precision, recall, chi phí và hiệu chuẩn<br>**mất cân bằng lớp · recall và precision · hiệu ứng tỷ lệ lưu hành Bayes · ngưỡng nhạy chi phí · biểu đồ độ tin cậy · ECE · co giãn theo nhiệt độ**

<!--en:c21a7ab4-->
::: {.slide title="Khi độ chính xác cao hơn lại là bộ phân loại tệ hơn"}

<!--en:62a3c34a-->
[Giới hạn của độ chính xác thô]{.kicker}

<!--en:2dc8e637-->
Bộ phân loại Fashion-MNIST của ta đạt độ chính xác $\sim 83\%$ trên $10$ lớp cân bằng nơi mọi sai lầm đều có chi phí như nhau. Ba điều kiện thực tế phá vỡ tính đối xứng ấy:

<!--en:7f2be955-->
- **Mất cân bằng lớp nghiêm trọng:** Khi tỷ lệ lưu hành bệnh là $1\%$, quy tắc luôn dự đoán *khỏe mạnh* đạt độ chính xác $99\%$ nhưng **không** phát hiện được ca dương tính nào.

<!--en:b5c7af0a-->
- **Chi phí lỗi bất đối xứng:** Bỏ sót bệnh ($\mathrm{FN}$) gây hậu quả đắt giá hơn rất nhiều so với việc chỉ định thêm xét nghiệm khẳng định ($\mathrm{FP}$).

<!--en:f5adff1c-->
- **Quyết định dựa trên xác suất:** Các quy tắc ngưỡng tác động trực tiếp lên $\hat{p} = P(y \mid \mathbf{x})$, đòi hỏi độ tự tin dự đoán phải khớp với độ chính xác thực nghiệm (*hiệu chuẩn*).

<!--en:66b01190-->
::: {.slide title="Ma trận nhầm lẫn nhị phân khi mất cân bằng lớp"}

<!--en:4b57af78-->
[Bài toán kiểm chuẩn tỷ lệ mắc bệnh 1%]{.kicker}

<!--en:38dd4b89-->
Sàng lọc $100{,}000$ người ở mức lưu hành $1\%$ ($1{,}000$ người bệnh, $99{,}000$ người khỏe) bằng một xét nghiệm phát hiện được $90\%$ bệnh nhân ($\mathrm{TP}=900, \mathrm{FN}=100$) và gắn cờ nhầm $5\%$ người khỏe mạnh ($\mathrm{FP}=4{,}950, \mathrm{TN}=94{,}050$):

<!--en:90f3dd51-->
- **Nghịch lý độ chính xác:** Cộng theo đường chéo cho độ chính xác $(900 + 94{,}050) / 100{,}000 = 94.95\%$, nên độ chính xác thô xếp quy tắc vô dụng *"luôn khỏe mạnh"* ($99.0\%$) cao hơn một xét nghiệm bắt được tới $90\%$ số người mắc bệnh.

<!--en:2a0dba2f-->
- **Vì sao độ chính xác thất bại:** Số ca âm tính thật ($\mathrm{TN} = 94{,}050$) làm ngập mẫu số trong khi $1{,}000$ bệnh nhân đóng góp tối đa chỉ $1\%$.

<!--en:8780283e-->
::: {.slide title="Tách riêng khả năng phát hiện dương tính: recall và precision"}

<!--en:c641e01c-->
[Tỷ số theo cột so với theo hàng]{.kicker}

<!--en:5c68dd5e-->
Để đánh giá khả năng phát hiện dương tính mà không bị $\mathrm{TN}$ lấn át, ta ghép cặp hai tỷ số bổ trợ nhau:

<!--en:7da917ce-->
- **Recall ($900/1{,}000 = 0.90$):** Tỷ lệ bệnh nhân thực sự đã được phát hiện (so với $0.00$ của quy tắc *"luôn khỏe mạnh"*).

<!--en:67d72881-->
- **Precision ($900/5{,}850 \approx 0.154$):** Tỷ lệ các cảnh báo dương tính là người bệnh thực sự, nhờ đó chỉ cần chuyển $5.85\%$ dân số đi làm xét nghiệm khẳng định.

<!--en:af5f1a62-->
::: {.slide title="Precision thay đổi ra sao theo tỷ lệ lưu hành trong quần thể"}

<!--en:333579bb-->
[Định lý Bayes trong đánh giá bộ phân loại]{.kicker}

<!--en:7f7cf0ff-->
Giữ cố định recall nội tại ($0.90$) và tỷ lệ báo động giả ($\mathrm{FPR} = 0.05$) trong khi quét tỷ lệ lưu hành bệnh $\pi = P(\text{sick})$:

<!--en:59c56994-->
::: {.slide title="Precision phụ thuộc vào tỷ lệ lưu hành theo quy tắc Bayes"}

<!--en:333579bb-2-->
[Định lý Bayes trong đánh giá bộ phân loại]{.kicker}

<!--en:0450a6a6-->
- **Thuộc tính nội tại so với phụ thuộc tỷ lệ lưu hành:** Recall và $\mathrm{FPR}$ chỉ thuộc về *riêng bộ phân loại*, trong khi precision
  $$P(\text{sick} \mid \text{flagged}) = \frac{\text{recall}\cdot\pi}{\text{recall}\cdot\pi + \mathrm{FPR}\cdot(1-\pi)}$$
  thay đổi theo tỷ lệ lưu hành quần thể $\pi$ thông qua quy tắc Bayes.

<!--en:85831bb4-->
::: {.slide title="Chi phí lỗi bất đối xứng và rủi ro kỳ vọng"}

<!--en:cb88d5b6-->
[Đánh giá nhạy chi phí]{.kicker}

<!--en:3a866b7c-->
Khi âm tính giả và dương tính giả mang mức phạt không bằng nhau $\kappa_{\mathrm{FN}}$ và $\kappa_{\mathrm{FP}}$, ta đánh giá bộ phân loại bằng **chi phí kỳ vọng trên mỗi người**:

<!--en:35b887c3-->
- **So sánh bằng số ($\kappa_{\mathrm{FN}} = 100,\; \kappa_{\mathrm{FP}} = 1$):**
  - *"Luôn khỏe mạnh"* ($\mathrm{FN} = 1{,}000,\; \mathrm{FP} = 0$): tốn $1.00$ trên mỗi người.
  - *Xét nghiệm sàng lọc* ($\mathrm{FN} = 100,\; \mathrm{FP} = 4{,}950$): tốn $0.1495$ trên mỗi người, **chi phí thấp hơn $6.7\times$** dù độ chính xác thấp hơn $4$ điểm phần trăm.

<!--en:8e1b91e4-->
::: {.slide title="Thiết lập ngưỡng quyết định tối ưu Bayes"}

<!--en:076d49bb-->
[Từ xác suất đến hành động tối ưu]{.kicker}

<!--en:bbbca929-->
Với xác suất đã hiệu chuẩn $p = P(\text{sick} \mid \mathbf{x})$, dự đoán *khỏe mạnh* tốn chi phí kỳ vọng $p\,\kappa_{\mathrm{FN}}$ trong khi dự đoán *mắc bệnh* tốn $(1 - p)\,\kappa_{\mathrm{FP}}$:

<!--en:ea54bb2a-->
- **Chi phí bằng nhau ($\kappa_{\mathrm{FN}} = \kappa_{\mathrm{FP}}$):** Khôi phục lại ngưỡng tiêu chuẩn $\tau^* = 1/2$ ($\operatorname{argmax}$).

<!--en:49482fe1-->
- **Tỷ số chi phí 100:1:** Hạ ngưỡng xuống $\tau^* = 1/101 \approx 0.01$, nên ngay cả rủi ro dự đoán $2\%$ cũng cần được gắn cờ cảnh báo.

<!--en:43f709e7-->
::: {.slide title="Đánh đổi theo ngưỡng: precision, recall, F1 và ROC"}

<!--en:c13417d3-->
[Quét ngưỡng quyết định]{.kicker}

<!--en:e9f2b293-->
Thay đổi ngưỡng quyết định $\tau \in [0, 1]$ sẽ đánh đổi trực tiếp giữa recall với precision và số lượng báo động giả:

<!--en:591bc0a4-->
- **Hạ thấp $\tau$ ($\tau \downarrow$):** Làm **tăng recall** một cách đơn điệu ($\mathrm{TP} \uparrow$) đồng thời làm **giảm precision** ($\mathrm{FP} \uparrow$).

<!--en:73bcfe64-->
- **Điểm F1:** Trung bình điều hòa $\mathrm{F1} = \frac{2\,\mathrm{precision}\cdot\mathrm{recall}}{\mathrm{precision} + \mathrm{recall}}$, nhận giá trị nhỏ bất cứ khi nào precision hoặc recall nhỏ.

<!--en:1f622393-->
- **Đường cong không phụ thuộc ngưỡng:** **ROC** ($\mathrm{TPR}$ theo $\mathrm{FPR}$, diện tích $\mathrm{AUC}$ bất biến với tỷ lệ lưu hành) và **precision–recall** (giàu thông tin hơn hẳn khi mất cân bằng ở mức $1\%$).

<!--en:2c5195d4-->
::: {.slide title="Bộ phân loại được hiệu chuẩn có nghĩa là gì?"}

<!--en:6537ad3b-->
[Ước lượng xác suất đáng tin cậy]{.kicker}

<!--en:a4dd37e4-->
Đối với bộ phân loại $q$ lớp, hãy định nghĩa **độ tự tin** và **tính chính xác** của từng dự đoán:

<!--en:a9c4539b-->
- **Hiệu chuẩn lớp đứng đầu:** Trong số các ví dụ mà mô hình báo cáo độ tự tin $\hat{p} \approx \alpha$, độ chính xác thực nghiệm thỏa mãn $P(c = 1 \mid \hat{p} = \alpha) = \alpha$.

<!--en:35cce9da-->
- **Trực giao với độ chính xác:** Dự đoán phân phối đều $(0.1, \ldots, 0.1)$ trên $10$ lớp cân bằng là hiệu chuẩn hoàn hảo (độ chính xác $10\%$ tại mức độ tự tin $0.10$) nhưng hoàn toàn vô thông tin.

<!--en:727e01a7-->
::: {.slide title="Các khoảng độ tin cậy và sai số hiệu chuẩn kỳ vọng (ECE)"}

<!--en:75da51a1-->
[Định lượng mức lệch chuẩn]{.kicker}

<!--en:562bb15b-->
Chia đoạn $[0, 1]$ thành $B = 10$ khoảng độ tự tin $I_b = [\frac{b-1}{B}, \frac{b}{B})$ rồi so sánh độ tự tin trung bình $\bar{p}_b$ của từng khoảng với độ chính xác thực nghiệm $a_b$:

<!--en:5d769cde-->
- **Các khoảng thấp luôn rỗng:** Theo nguyên lý chuồng bồ câu, $\max_j \hat{y}_j \ge 1/10$, nên khoảng $[0, 0.1)$ luôn có $n_1 = 0$.

<!--en:7c3b4d31-->
::: {.slide title="Tính các khoảng độ tin cậy và ECE"}

<!--en:75da51a1-2-->
[Định lượng mức lệch chuẩn]{.kicker}

<!--en:ab55c32d-->
::: {.slide title="Kiểm định độ hiệu chuẩn của hồi quy softmax"}

<!--en:9383ef3c-->
[Bảng độ tin cậy theo khoảng trên Fashion-MNIST]{.kicker}

<!--en:59705f61-->
Tính `reliability(conf, correct)` trên toàn bộ $10{,}000$ dự đoán kiểm định của Fashion-MNIST:

<!--en:2eea5ac8-->
::: {.slide title="Đọc bảng độ tin cậy theo từng khoảng"}

<!--en:9383ef3c-2-->
[Bảng độ tin cậy theo khoảng trên Fashion-MNIST]{.kicker}

<!--en:b33beed6-->
- **Diễn giải số đếm từng khoảng:** Trên khắp các khoảng từ $[0.4, 0.5)$ đến $[0.9, 1.0]$ (chiếm khoảng $97\%$ số dự đoán), độ chính xác thực nghiệm khớp với độ tự tin trung bình trong phạm vi khoảng $6$ điểm phần trăm, cho tổng $\mathrm{ECE} < 0.03$.

<!--en:13df292b-->
::: {.slide title="Trực quan hóa biểu đồ độ tin cậy"}

<!--en:3ba326c5-->
[Quá tự tin so với thiếu tự tin]{.kicker}

<!--en:3dfc2f94-->
- **Biểu đồ độ tin cậy:** Vẽ $a_b$ theo $\bar{p}_b$ cho mọi khoảng thỏa mãn $n_b \ge 100$.

<!--en:6b4db8e0-->
- **Đường chéo tham chiếu ($a_b = \bar{p}_b$):** Một bộ phân loại được hiệu chuẩn hoàn hảo nằm ngay trên đường chéo chấm chấm.

<!--en:2a0712af-->
- **Phía trên so với phía dưới đường chéo:** Các điểm nằm *phía trên* đường chéo cho thấy mô hình **thiếu tự tin** ($a_b > \bar{p}_b$); các điểm nằm *phía dưới* cho thấy mô hình **quá tự tin** ($a_b < \bar{p}_b$).

<!--en:817f3cb1-->
- **Mạng nông so với mạng sâu:** Mô hình tuyến tính của ta nằm hơi nhỉnh trên đường chéo (độ tự tin $\approx 81\%$ so với độ chính xác $\approx 83\%$); các mạng sâu thường võng xuống khá xa phía dưới đường chéo (cần $T > 1$).

<!--en:ed540d09-->
::: {.slide title="Tái hiệu chuẩn hậu xử lý bằng co giãn theo nhiệt độ"}

<!--en:e1319a8c-->
[Khắc phục hiệu chuẩn lồi một tham số]{.kicker}

<!--en:7caab417-->
**Co giãn theo nhiệt độ** (Guo và cộng sự, 2017) đóng băng các trọng số đã huấn luyện rồi khớp một vô hướng duy nhất $T > 0$ trên tập kiểm định tách riêng nhằm cực tiểu hóa NLL kiểm định của $\mathrm{softmax}(\mathbf{o} / T)$.

<!--en:98a62738-->
- **Vì sao cần dữ liệu tách riêng và không làm giảm độ chính xác:** Khớp $T$ trên dữ liệu kiểm định phản ánh đúng lề khái quát hóa, và vì $T > 0$ bảo toàn thứ tự xếp hạng của các logit nên mọi dự đoán lớp cùng độ chính xác tổng thể đều **giữ nguyên 100%**.

<!--en:8c3d38a9-->
::: {.slide title="Khớp nhiệt độ trên dữ liệu tách riêng"}

<!--en:e1319a8c-2-->
[Khắc phục hiệu chuẩn lồi một tham số]{.kicker}

<!--en:65f6cbbe-->
::: {.slide title="Kiểm tra khái niệm: precision sàng lọc, quyền từ chối và ECE"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:fa8481cd-->
Hãy giải ba bài toán chẩn đoán và ra quyết định dưới đây:

<!--en:d6457292-->
1. **Xét nghiệm sàng lọc sạch hơn:** Trong ví dụ bệnh có tỷ lệ lưu hành $1\%$ ($1{,}000$ người bệnh, $99{,}000$ người khỏe), giả sử một xét nghiệm nâng cấp giữ nguyên mức recall $90\%$ ($\mathrm{TP} = 900$) đồng thời cắt giảm báo động giả trên nhóm người khỏe từ $5\%$ xuống còn $1\%$. Độ chính xác và precision mới của nó bằng bao nhiêu, và liệu độ chính xác của nó có vượt qua quy tắc *"luôn khỏe mạnh"* ($99.0\%$) hay không?

<!--en:6d0eab8e-->
2. **Từ chối dự đoán / chuyển khám chuyên khoa (Bài tập 1):** Giả sử chẩn đoán đúng tốn chi phí $0$, chẩn đoán sai tốn $\lambda_s = 100$, còn chuyển một ca chưa chắc chắn sang bác sĩ chuyên khoa tốn $\lambda_r = 5$. Độ tự tin lớp đứng đầu $\hat{p}$ phải vượt trên mức nào thì bộ phân loại tự động mới nên tự đưa ra chẩn đoán thay vì từ chối?

<!--en:917f4e5b-->
3. **Dịch chuyển nhiệt độ:** Nếu ta chia toàn bộ các logit của mô hình Fashion-MNIST vốn hơi thiếu tự tin cho $T = 2$, điều gì sẽ xảy ra với độ chính xác kiểm định và với chỉ số ECE của nó?

<!--en:3ce78fc4-->
**Đáp án:** **(1)** $\mathrm{FP} = 0.01 \times 99{,}000 = 990$ và $\mathrm{TN} = 98{,}010$, cho độ chính xác $(900 + 98{,}010)/100{,}000 = 98.91\%$ (vẫn thấp hơn $99.0\%$) trong khi precision tăng vọt từ $15.4\%$ lên $900 / (900 + 990) \approx 47.6\%$. **(2)** Chi phí lỗi kỳ vọng khi tự đoán là $(1 - \hat{p})\lambda_s$; tự đoán tốt hơn từ chối khi $(1 - \hat{p})\lambda_s < \lambda_r$ $\iff$ $\hat{p} > 1 - \lambda_r/\lambda_s = 1 - 5/100 = 0.95$. **(3)** Độ chính xác không đổi (thứ tự các logit được bảo toàn), trong khi $T = 2$ đẩy các độ tự tin tụt thấp hơn nữa về phía $0.10$, làm trầm trọng thêm sự thiếu tự tin và khiến ECE tăng lên.

<!--en:7ea8b25c-->
::: {.slide title="Tóm tắt: các thước đo, quyết định và hiệu chuẩn"}

<!--en:27de615d-->
[Tóm tắt mục]{.kicker}

<!--en:ff2d443b-->
| Phép chẩn đoán / công cụ | Định nghĩa toán học | Vấn đề được giải quyết |

<!--en:542b9593-->
| **Recall (độ nhạy / TPR)** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FN}) = P(\hat{y}=1 \mid y=1)$ | Tỷ lệ dương tính thật bắt được; bất biến với tỷ lệ lưu hành của lớp |

<!--en:049239ba-->
| **Precision (PPV)** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FP}) = P(y=1 \mid \hat{y}=1)$ | Tỷ lệ cảnh báo dương tính là thật; biến thiên theo tỷ lệ lưu hành qua quy tắc Bayes |

<!--en:50b503c3-->
| **Ngưỡng chi phí Bayes** | Dự đoán dương tính khi và chỉ khi $p > \frac{\kappa_{\mathrm{FP}}}{\kappa_{\mathrm{FP}} + \kappa_{\mathrm{FN}}}$ | Cực tiểu hóa chi phí bất đối xứng kỳ vọng ($\kappa_{\mathrm{FN}}=100, \kappa_{\mathrm{FP}}=1$ $\implies$ $\tau^* = 1/101$) |

<!--en:4a4c17d5-->
| **Biểu đồ độ tin cậy và ECE** | $\mathrm{ECE} = \sum_{b=1}^B \frac{n_b}{n}\big|a_b - \bar{p}_b\big|$ | Kiểm định xem độ tự tin dự đoán $\bar{p}_b$ có khớp với độ chính xác thực nghiệm $a_b$ từng khoảng hay không |

<!--en:5abb9706-->
| **Co giãn theo nhiệt độ** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o}/T),\; T^* = \operatorname{argmin}_T \mathrm{NLL}_{\mathrm{val}}(T)$ | Tái hiệu chuẩn hậu xử lý lồi 1D trên dữ liệu tách riêng; không bao giờ làm đổi độ chính xác |
