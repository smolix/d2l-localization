<!--en:7ea9f141-->
# Khái quát hóa

<!--en:b5997d01-->
Hãy hình dung hai sinh viên đại học là Ellie và Irene cùng ôn thi cuối kỳ môn thống kê bằng cách giải các đề thi năm trước. Ellie học thuộc lòng từng câu hỏi cũ và đáp số chính xác đến từng chữ; khi chấm điểm trên chính những đề ôn luyện đó, cô đạt 100%. Ngược lại, Irene tập trung nắm vững các khái niệm và công thức nền tảng; cô đạt 92% trên bộ câu hỏi luyện tập do đôi lúc sơ suất tính toán số học, nhưng khi bước vào kỳ thi cuối kỳ thật với những bài toán hoàn toàn mới, Irene đạt 90% trong khi Ellie lúng túng thất bại.

<!--en:9313bc46-->
Các mô hình học máy cũng đứng trước chính ranh giới đó. Mục tiêu tối hậu của chúng ta không bao giờ chỉ đơn thuần là đạt điểm cao trên *tập huấn luyện* hữu hạn sẵn có, mà là đưa ra dự đoán chính xác trên những mẫu chưa từng gặp được rút từ quần thể rộng lớn hơn – một đặc tính gọi là *khái quát hóa*. Trong ví dụ hồi quy tuyến tính tổng hợp trước đó, ta khớp 3 tham số trên 1000 mẫu, nên việc học thuộc lòng là bất khả thi và mất mát huấn luyện bám rất sát mất mát kiểm định. Tuy nhiên, một khi lớp mô hình trở nên đủ linh hoạt để uốn lượn quanh từng điểm dữ liệu riêng lẻ, việc ép lỗi huấn luyện xuống bằng không lại có thể khiến dự đoán trên dữ liệu mới *tệ hơn*. Trong mục này, ta hình thức hóa sự khác biệt giữa lỗi huấn luyện và lỗi khái quát hóa, minh họa hiện tượng *dưới khớp* và *quá khớp* qua bài toán khớp đường cong đa thức, bóc tách *phân rã độ chệch–phương sai*, đồng thời giới thiệu *tập kiểm định* và *kiểm định chéo $K$ phần* phục vụ việc lựa chọn mô hình một cách bài bản.

<!--en:cd72bf41-->
## Lỗi huấn luyện và lỗi khái quát hóa

<!--en:2c48fcfa-->
Trong học có giám sát, chúng ta giả định rằng cả các mẫu huấn luyện lẫn những mẫu kiểm tra tương lai gặp phải khi triển khai đều được rút độc lập từ cùng một phân phối xác suất nền tảng $P(\mathbf{x}, y)$ – giả định *độc lập và có cùng phân phối* (i.i.d.).

<!--en:1c5db665-->
Cho một tập dữ liệu huấn luyện hữu hạn $\mathcal{D} = \{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$ gồm $n$ mẫu rút i.i.d. từ $P$, *lỗi huấn luyện* (hay *rủi ro thực nghiệm*) của bộ dự đoán $f$ dưới hàm mất mát $l$ là trung bình mẫu trên $\mathcal{D}$:

<!--en:4bb91793-->
Ngược lại, *lỗi khái quát hóa* (hay *rủi ro thực* / *rủi ro quần thể*) là mất mát kỳ vọng trên một mẫu mới $(\mathbf{x}, y)$ rút từ $P$:

<!--en:c430f55b-->
Ta muốn tìm một hàm $f$ cực tiểu hóa rủi ro thực $R[f]$, song ta không bao giờ tiếp cận trực tiếp được phân phối $P$: ta chỉ quan sát được mẫu hữu hạn $\mathcal{D}$, nên thuật toán huấn luyện buộc phải cực tiểu hóa $R_{\textrm{emp}}[f]$ thay thế (*cực tiểu hóa rủi ro thực nghiệm*).

<!--en:fc0cd05c-->
Vì sao $R_{\textrm{emp}}[\hat{f}]$ có thể đánh giá thấp $R[\hat{f}]$ nghiêm trọng đến vậy? Nếu ta chọn trước một hàm *cố định* $f$ trước khi nhìn vào $\mathcal{D}$, thì theo luật số lớn, $R_{\textrm{emp}}[f]$ sẽ là một ước lượng không chệch của $R[f]$ với biên độ dao động cỡ $1/\sqrt{n}$. Tuy nhiên, mô hình sau huấn luyện $\hat{f}$ *không* cố định độc lập với $\mathcal{D}$: nó được chọn riêng ra từ cả một lớp mô hình $\mathcal{F}$ nhằm cực tiểu hóa lỗi ngay trên $\mathcal{D}$. Bất cứ khi nào $\mathcal{F}$ đủ mềm dẻo để bám theo những nhiễu ngẫu nhiên tình cờ trong $\mathcal{D}$, lỗi huấn luyện $R_{\textrm{emp}}[\hat{f}]$ sẽ bị chệch lạc quan xuống thấp so với rủi ro thực $R[\hat{f}]$ (Bài tập :exref:`ex_generalization-optimism`). Để đo $R[\hat{f}]$ một cách trung thực, ta phải đánh giá $\hat{f}$ trên một *tập kiểm tra* (hoặc *tập kiểm định*) độc lập tách riêng $\mathcal{D}'$ hoàn toàn không tham gia vào quá trình khớp tham số.

<!--en:4a3f835e-->
## Dưới khớp và quá khớp

<!--en:a1bcfabb-->
Đối chiếu lỗi huấn luyện với lỗi kiểm định giúp chẩn đoán hai chế độ thất bại trái ngược nhau:

<!--en:cd9d45aa-->
- **Dưới khớp (độ chệch cao):** Mô hình quá cứng nhắc nên không nắm bắt được xu hướng thực sự ẩn dưới dữ liệu, khiến *cả* lỗi huấn luyện lẫn lỗi kiểm định đều cao và nằm sát nhau.

<!--en:634b0b44-->
- **Quá khớp (phương sai cao):** Mô hình quá linh hoạt so với quy mô tập dữ liệu đến mức khớp luôn cả nhiễu ngẫu nhiên trong các mẫu huấn luyện ngoài tín hiệu thực; lỗi huấn luyện trở nên rất nhỏ trong khi lỗi kiểm định vọt lên cao hơn hẳn, mở ra một *khoảng cách khái quát hóa* $R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$ lớn.

<!--en:086d9497-->
### Khớp đường cong đa thức

<!--en:b34799c2-->
Chúng ta có thể quan sát trọn vẹn ba trạng thái dưới khớp, khớp cân bằng và quá khớp nghiêm trọng mà không cần rời khỏi khuôn khổ hồi quy tuyến tính. Giả sử đầu vào vô hướng $x$ được lấy mẫu đều trên đoạn $[-1, 1]$ và nhãn thực được sinh bởi một đường cong trơn cộng với nhiễu Gauss,

<!--en:91d838d4-->
với $\sigma = 0.1$. Lưu ý rằng mức sàn nhiễu quần thể bất khả quy đối với sai số bình phương $(\hat{y} - y)^2$ là $\sigma^2 = 0.01$: ngay cả hàm thực $f^*(x)$ cũng phải chịu sai số bình phương kỳ vọng bằng $0.01$ do thành phần nhiễu không thể dự báo $\epsilon$.

<!--en:c2c23688-->
Để khớp một hàm cong bằng hồi quy tuyến tính, ta ánh xạ đầu vào vô hướng $x$ thành vector các *đặc trưng đa thức* đơn thức $(1, x, x^2, \ldots, x^k)^\top \in \mathbb{R}^{k+1}$. Một đa thức bậc $k$

<!--en:c5d98834-->
là hàm phi tuyến theo $x$, nhưng lại **tuyến tính theo các trọng số $\mathbf{w} = (w_0, \ldots, w_k)^\top$**. Do đó, ta có thể khớp bất kỳ đa thức bậc $k$ nào trên $n$ điểm huấn luyện bằng cách lập ma trận thiết kế Vandermonde $\mathbf{X} \in \mathbb{R}^{n \times (k+1)}$ có phần tử $X_{ij} = (x^{(i)})^j$ rồi gọi `lstsq` (hệt như đã làm trong :numref:`subsec_linear-regression-analytic-solution`). Ta hãy sinh $n = 20$ điểm huấn luyện và $1{,}000$ điểm kiểm tra (đủ lớn để ước lượng chính xác lỗi kiểm tra), rồi so sánh ba bậc đa thức: $k = 1$ (đường thẳng), $k = 3$ (đa thức bậc ba) và $k = 19$ (đa thức bậc 19 với $20$ tham số cho $20$ điểm):

<!--en:9b3ff767-->
Ở đoạn mã dưới đây, `features(x, d)` dựng ma trận thiết kế $[1, x, \ldots, x^d]$, `fit_degree` tìm nghiệm trọng số bình phương tối thiểu chính xác, còn `mse` tính sai số bình phương trung bình thuần túy (lược bỏ thừa số $\frac{1}{2}$ để mức sàn nhiễu nằm gọn tại $\sigma^2 = 0.01$):

<!--en:9695510b-->
Ta hãy vẽ các đường khớp bậc $1$, $3$ và $19$ đặt cạnh $20$ điểm huấn luyện có nhiễu cùng đường cong bậc ba thực sự:

<!--en:1d9b90b0-->
Ba biểu đồ con đó kể trọn câu chuyện về hai chế độ thất bại kinh điển của học có giám sát:

<!--en:d83a0a22-->
- **Bậc $k = 1$ (dưới khớp):** Một đường thẳng không thể uốn cong để bám theo đường bậc ba hình chữ S; nó bỏ lỡ cả điểm huấn luyện lẫn điểm kiểm tra.

<!--en:9091c11c-->
- **Bậc $k = 3$ (khớp vừa vặn):** Đa thức bậc ba có độ linh hoạt đúng bằng $f^*$; đường khớp thu được gần như không thể phân biệt với đường cong thực.

<!--en:7c44acf5-->
- **Bậc $k = 19$ (quá khớp):** Với $k + 1 = 20$ tham số và $n = 20$ điểm huấn luyện phân biệt, đa thức có đủ bậc tự do để nội suy đi qua từng điểm huấn luyện một (Bài tập :exref:`ex_generalization-exact-polynomial`). Thế nhưng ở khoảng giữa các điểm dữ liệu, đường cong dao động dữ dội, đẩy lỗi kiểm tra tăng vọt lên hàng nhiều bậc độ lớn.

<!--en:7dafdefa-->
Chuyện gì xảy ra với bản thân các trọng số học được $w_j$ khi đa thức bị quá khớp? Ta hãy in ra lỗi huấn luyện, lỗi kiểm tra và độ lớn trọng số cực đại $\max_j |\hat{w}_j|$ ứng với từng bậc trong ba bậc trên:

<!--en:b0f77b78-->
Dù các con số cụ thể dao động nhẹ theo từng lần lấy mẫu ngẫu nhiên, sự tương phản vẫn hết sức rõ rệt. Bậc $1$ chịu sai số lớn trên cả hai tập chia (MSE kiểm tra quanh mức $2$, gấp khoảng $200\times$ sàn nhiễu $\sigma^2 = 0.01$). Bậc $3$ kéo cả lỗi huấn luyện lẫn lỗi kiểm tra xuống sát sàn $\sigma^2 = 0.01$, với trọng số lớn nhất nằm gần hệ số bậc cao nhất thực sự là $5.6$. Bậc $19$ ép lỗi huấn luyện tụt sâu xuống dưới sàn nhiễu – thực chất về bằng không – trong khi lỗi kiểm tra bùng nổ hàng nhiều bậc độ lớn. Hãy nhìn vào các trọng số để thấy rõ cơ chế: đa thức bậc $19$ dựa vào những hệ số âm và dương khổng lồ triệt tiêu nhau cực kỳ mong manh ngay tại $20$ đầu vào huấn luyện nhưng lại phát nổ ở khắp mọi nơi khác.

<!--en:50796478-->
Quét qua toàn bộ các bậc từ $1$ đến $19$ sẽ phác họa trọn vẹn quá trình chuyển pha này trên thang logarit:

<!--en:331518a3-->
Khi $k$ tăng, lỗi huấn luyện giảm đơn điệu (bởi việc bổ sung $x^{k+1}$ chỉ mở rộng thêm không gian con các hàm dành cho bình phương tối thiểu), lao sâu xuống dưới $\sigma^2$ khi tới $k = 19$. Ngược lại, lỗi kiểm tra vạch nên một **đường cong hình chữ U** kinh điển: nó giảm dốc xuống cực tiểu tại $k = 3$ (hoặc một bậc lân cận) khi hiện tượng dưới khớp biến mất, rồi leo thang hàng nhiều bậc độ lớn khi các lũy thừa bậc cao của $x$ bắt đầu khớp vào nhiễu ngẫu nhiên trong 20 điểm huấn luyện. Vì $x^{17}$ và $x^{19}$ trông gần như y hệt nhau trên đoạn $[-1, 1]$, nghiệm khớp bậc cao phải lấy những bội số dương khổng lồ của đơn thức này triệt tiêu với những bội số âm khổng lồ của đơn thức kia để luồn qua đúng 20 điểm nhiễu – một sự bất ổn định mà ta sẽ khắc phục trực tiếp bằng suy giảm trọng số trong :numref:`sec_weight_decay`.

<!--en:78261cde-->
### Độ chệch và phương sai

<!--en:ab554fd4-->
Vì sao độ phức tạp mô hình lại tạo ra đường cong khái quát hóa hình chữ U? Ta hãy phân rã sai số bình phương kỳ vọng của mô hình $\hat{f}_{\mathcal{D}}$ được huấn luyện trên tập dữ liệu ngẫu nhiên $\mathcal{D}$ tại một điểm kiểm tra $x$ nơi $y = f^*(x) + \epsilon$ (với $\mathbb{E}[\epsilon] = 0$, $\mathrm{Var}(\epsilon) = \sigma^2$ và $\epsilon$ độc lập với $\mathcal{D}$). Ký hiệu $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]$ là bộ dự đoán trung bình trên mọi tập huấn luyện khả dĩ cỡ $n$. Cộng và trừ $f^*(x)$ cùng $\bar{f}(x)$ bên trong $\mathbb{E}_{\mathcal{D}, \epsilon}[(\hat{f}_{\mathcal{D}}(x) - y)^2]$ rồi lưu ý rằng các số hạng chéo đều triệt tiêu, ta thu được *phân rã độ chệch–phương sai* nổi tiếng:

<!--en:35f2b920-->
Lỗi kiểm tra kỳ vọng của mọi mô hình đều là tổng của ba thành phần không âm:

<!--en:79ddc690-->
1. **Độ chệch bình phương $(\bar{f}(x) - f^*(x))^2$:** Đo khoảng cách từ mô hình khớp *trung bình* (ngay cả khi lấy trung bình trên vô hạn tập dữ liệu huấn luyện) tới hàm thực $f^*(x)$. Các mô hình cứng nhắc (như đường thẳng $k = 1$ khớp trên hàm bậc ba) có độ chệch cao.

<!--en:2280d8c0-->
2. **Phương sai $\mathbb{E}_{\mathcal{D}}[(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x))^2]$:** Đo mức độ nhạy cảm khiến mô hình đã khớp dao động từ mẫu huấn luyện ngẫu nhiên $\mathcal{D}$ này sang mẫu tiếp theo. Các mô hình quá linh hoạt ($k = 12$) chao đảo mạnh qua mỗi lần rút mới 20 điểm nên chịu phương sai rất lớn.

<!--en:0310920f-->
3. **Nhiễu bất khả quy $\sigma^2$:** Phương sai nội tại của nhãn $y$ quanh $f^*(x)$, mức giới hạn mà không bộ dự đoán nào có thể vượt qua.

<!--en:37273f6a-->
Trong thí nghiệm đa thức của chúng ta, cả ba thành phần đều đo trực tiếp được. Ta hãy giữ cố định $20$ đầu vào huấn luyện và chỉ rút lại nhiễu nhãn của chúng. Vì trọng số bình phương tối thiểu phụ thuộc tuyến tính vào $\mathbf{y}$ và nhiễu có kỳ vọng bằng không, hàm khớp trung bình $\bar{f}$ đơn giản chính là hàm khớp trên các nhãn không nhiễu $f^*(x^{(i)})$, cho ta chính xác độ chệch bình phương; việc khớp lại qua $200$ lần rút độc lập của nhiễu huấn luyện sẽ ước lượng phương sai tại mọi điểm kiểm tra:

<!--en:763db1e2-->
Hãy xem các đường cong giải thích hình chữ U của lỗi kiểm tra rõ ràng đến mức nào: độ chệch bình phương rất lớn ở bậc $1$ và $2$, rồi sụp ngay về không ở bậc $3$ (họ hàm đầu tiên đủ giàu để chứa hàm bậc ba). Trong khi đó, phương sai tăng dần theo từng bậc được cộng thêm, khởi đầu quanh mức $\sigma^2(k+1)/n$ (phương sai nhiễu nhân với tỷ số tham số trên mỗi mẫu; xem Bài tập :exref:`ex_generalization-optimism`) rồi sau đó vọt cao hơn sàn nhiễu nhiều bậc độ lớn. Dưới khớp là lỗi bị chi phối bởi *độ chệch*; quá khớp là lỗi bị chi phối bởi *phương sai*. Sự đánh đổi lý tưởng hóa trên :numref:`fig_capacity_vs_error` lặp lại xuyên suốt thống kê cổ điển và học máy: lỗi huấn luyện giảm đều theo độ phức tạp, còn lỗi kiểm tra đạt cực tiểu tại một điểm cân bằng trung gian (và không bao giờ xuống thấp hơn $\sigma^2$).

<!--en:4dd70eaf-->
![Lỗi huấn luyện và lỗi kiểm tra theo độ phức tạp của mô hình. Phía bên trái mức phức tạp tối ưu, mô hình bị dưới khớp và cả hai lỗi đều cao; phía bên phải, mô hình bị quá khớp, lỗi huấn luyện tụt xuống dưới mức nhiễu và khoảng cách khái quát hóa ngày càng nới rộng.](../img/mdl-gen-capacity-error.svg)

<!--en:c3e400e7-->
### Độ phức tạp mô hình

<!--en:affdfaae-->
Như :numref:`fig_capacity_vs_error` tóm lược một cách trực quan, việc tăng độ phức tạp (dung lượng) của mô hình giúp giảm độ chệch nhưng lại làm tăng phương sai. Hiệu năng khái quát hóa tối ưu nằm tại điểm cân bằng nơi tổng độ chệch bình phương và phương sai đạt cực tiểu. Trong các mô hình tham số cổ điển, độ phức tạp được chi phối bởi số lượng tham số $p$ và độ lớn trọng số $\|\mathbf{w}\|$; sang phần học sâu (:numref:`sec_generalization_deep`), ta sẽ thấy các kỹ thuật điều chuẩn, thiết kế kiến trúc và quy mô dữ liệu làm thay đổi hình dạng đường cong này ra sao.

<!--en:26c55598-->
### Quy mô tập dữ liệu

<!--en:496a1fa8-->
Bên cạnh việc hạn chế độ phức tạp mô hình, con đường trực tiếp nhất để triệt tiêu phương sai là thu thập *thêm dữ liệu huấn luyện*. Với một bậc đa thức cố định $k$, khớp trên $n = 1{,}000$ điểm thay vì $n = 20$ điểm sẽ trung bình hóa nhiễu ngẫu nhiên và ghim chặt ngay cả các hệ số bậc cao một cách gọn gàng (với phương sai ước lượng suy giảm theo $(k + 1)\sigma^2 / n$). Ta hãy quan sát cách các bậc $1$, $3$ và $19$ phản ứng khi tăng dần một tập huấn luyện mới từ $n = 20$ lên $n = 1{,}000$ mẫu:

<!--en:1c35303b-->
Hãy nhìn vào sự đối lập này. Mở rộng tập dữ liệu giải cứu đa thức bậc 19 đang quá khớp một cách ngoạn mục: lỗi kiểm tra của nó lao dốc hàng nhiều bậc độ lớn ngay khi tới $n = 100$, và đến $n = 1{,}000$ thì bám sát hàm bậc ba thực. Ngược lại, đường thẳng đang dưới khớp hầu như không nhúc nhích (lỗi kiểm tra vẫn kẹt quanh mức $2$): thu thập thêm dữ liệu làm co nhỏ *phương sai*, nhưng không bao giờ chữa được *độ chệch*. Không có mô hình nào là "quá phức tạp" một cách cô lập; nó chỉ quá phức tạp *tương đối so với lượng tín hiệu và dữ liệu sẵn có để ràng buộc nó*. Nguyên lý mở rộng theo quy mô dữ liệu đó là một trong những lý do chính khiến học sâu bùng nổ khi các tập dữ liệu số khổng lồ trở nên phổ biến, dù các mạng học sâu sẽ bổ sung thêm những bước ngoặt quan trọng vào đường cong cổ điển trong :numref:`sec_generalization_deep`.

<!--en:74c55b18-->
## Lựa chọn mô hình

<!--en:c9b2f4f2-->
### Tập kiểm định

<!--en:1cc150eb-->
Trong thí nghiệm tổng hợp ở trên, ta biết trước $f^*(x)$ và có thể sinh tùy ý 1000 điểm kiểm tra. Trong bài toán thực tế, ta nên chọn các siêu tham số chẳng hạn như bậc đa thức $k$, tốc độ học $\eta$ hay hệ số suy giảm trọng số $\lambda$ bằng cách nào?

<!--en:07709ba8-->
Ta không bao giờ được chọn siêu tham số bằng cách cực tiểu hóa lỗi huấn luyện, bởi lỗi huấn luyện luôn ưu ái mô hình phức tạp nhất và dễ ghi nhớ nhiễu nhất ($k = 19$). Ta cũng không được tinh chỉnh siêu tham số bằng cách tham khảo lặp đi lặp lại *tập kiểm tra* cuối cùng, vì làm vậy sẽ làm rò rỉ nhiễu của tập kiểm tra vào các quyết định thiết kế (:numref:`chap_classification_generalization`). Thay vào đó, ta chia dữ liệu hiện có thành ba tập rời nhau:

<!--en:f7043caa-->
1. **Tập huấn luyện:** Dùng để khớp các tham số mô hình $(\mathbf{w}, b)$ ứng với từng cấu hình siêu tham số ứng viên.

<!--en:5236b1b2-->
2. **Tập kiểm định:** Dùng để so sánh các cấu hình siêu tham số ứng viên và chọn ra cấu hình tốt nhất (*lựa chọn mô hình*).

<!--en:e184c8d0-->
3. **Tập kiểm tra:** Được cất giữ cẩn mật và chỉ đánh giá *đúng một lần* ở bước cuối cùng nhằm báo cáo ước lượng không chệch cho lỗi khái quát hóa của mô hình đã chọn.

<!--en:aeef62b2-->
### Kiểm định chéo

<!--en:37bff4b9-->
Khi tập dữ liệu nhỏ (chẳng hạn $n = 20$ hoặc $n = 100$ hồ sơ lâm sàng), việc cắt riêng một tập kiểm định cố định chiếm 20% sẽ để lại quá ít mẫu để huấn luyện cũng như quá ít mẫu để kiểm định đáng tin cậy. *Kiểm định chéo $K$ phần* (:numref:`fig_kfold_cv`) giúp mỗi mẫu đảm nhiệm cả hai vai trò. Ta phân hoạch ngẫu nhiên tập dữ liệu thành $K$ tập con rời nhau có kích thước bằng nhau (*các phần*) $\mathcal{D}_1, \ldots, \mathcal{D}_K$ (thường chọn $K = 5$ hoặc $K = 10$). Ở lượt thứ $i \in \{1, \ldots, K\}$, ta huấn luyện mô hình lại từ đầu trên $K - 1$ phần $\mathcal{D} \setminus \mathcal{D}_i$ và đánh giá mất mát kiểm định trên phần tách riêng $\mathcal{D}_i$. Lấy trung bình $K$ giá trị mất mát tách riêng cho ta điểm kiểm định chéo $K$ phần, và sau khi chọn được siêu tham số chiến thắng, ta huấn luyện lại mô hình trên toàn bộ $n$ mẫu. (Ở trường hợp cực hạn $K = n$, gọi là *kiểm định chéo bỏ một mẫu*, mỗi phần chỉ gồm đúng một điểm dữ liệu; riêng với bình phương tối thiểu tuyến tính, một đồng nhất thức đại số thú vị cho phép tính toàn bộ $n$ phần dư bỏ một mẫu chỉ từ *một lần* khớp duy nhất mà không cần huấn luyện lại $n$ lần – xem Bài tập :exref:`ex_generalization-leave-one-out-shortcut`.)

<!--en:c6002132-->
![Trong kiểm định chéo $K$ phần (hình minh họa $K = 5$), tập dữ liệu được chia thành $K$ phần; mỗi lượt giữ lại một phần để kiểm định (màu cam) và huấn luyện trên $K - 1$ phần còn lại.](../img/mdl-mlp-kfold.svg)

<!--en:61f923f5-->
Các phần phải được tạo từ một phép hoán vị *ngẫu nhiên*, bởi dữ liệu thực tế thường được sắp xếp sẵn theo thứ tự, và khi mỗi phần chỉ có bốn điểm thì một phép chia đơn lẻ sẽ chịu nhiều nhiễu. Vì vậy, hàm `kfold_splits` dưới đây rút mười phép phân hoạch ngẫu nhiên độc lập thành $K = 5$ phần (kiểm định chéo *lặp lại*), còn `cv_error` lấy trung bình lỗi kiểm định của đa thức khớp trên tất cả các phần đó:

<!--en:81726eba-->
Ta hãy chọn bậc đa thức chỉ dựa trên đúng $20$ mẫu huấn luyện, đánh giá mọi bậc trên cùng các phần chia để so sánh công bằng, rồi kiểm tra xem lựa chọn đó bám sát mức tối ưu thực sự trên tập kiểm tra (mà kiểm định chéo chưa từng nhìn thấy) đến đâu:

<!--en:74e4b441-->
Ta hãy vẽ đường cong kiểm định chéo 5 phần song hành ngay cạnh đường cong lỗi kiểm tra trên toàn bộ 19 bậc đa thức:

<!--en:77649078-->
Mà không hề liếc qua tập kiểm tra, kiểm định chéo 5 phần lặp lại vẫn định vị đáng tin cậy đáy vùng trũng của lỗi kiểm tra, thường chọn đúng bậc $3$ hoặc đôi khi một bậc lân cận có lỗi kiểm tra gần như không phân biệt được. Quanh điểm cực tiểu, hai đường cong bám sát nhau trong phạm vi một hệ số nhỏ, trong đó đường kiểm định chéo tự nhiên dao động hơn đôi chút vì chỉ lấy trung bình trên $20$ điểm thay vì $1{,}000$ điểm. Ở các bậc cao, cả hai đường cong đều vọt lên hàng nhiều bậc độ lớn. Đường kiểm định chéo còn có lý do để tăng sớm hơn cả lỗi kiểm tra: mỗi phần chỉ huấn luyện trên $16$ điểm thay vì $20$ điểm, nên ngay từ bậc $15$ đa thức đã nội suy hết cả $16$ điểm huấn luyện, khiến bất kỳ điểm kiểm định nào nằm gần hai đầu đoạn $[-1, 1]$ đều rơi ra ngoài miền đã khớp nơi đa thức bậc cao bùng nổ. Tuy nhiên, với một lần rút ngẫu nhiên $20$ điểm đơn lẻ, bất kỳ đường nào trong hai đường cũng có thể vọt lên trước.

<!--en:6198c14f-->
Ta nên chọn $K$ như thế nào? Vì mỗi phần chỉ huấn luyện trên tỷ lệ $(K - 1) / K$ của tập dữ liệu, mô hình khớp được sẽ kém hơn đôi chút so với mô hình huấn luyện trên toàn bộ $n$ mẫu, làm kiểm định chéo $K$ phần mang một độ chệch bi quan nhẹ (Bài tập :exref:`ex_generalization-fold-cross-validation` tính chính xác độ chệch này). Đẩy tới $K = n$ (kiểm định chéo *bỏ một mẫu*) gần như xóa bỏ hoàn toàn độ chệch đó. Tuy nhiên, với một thuật toán học tổng quát, cách làm này đòi hỏi $n$ lần khớp riêng biệt cho mỗi ứng viên. Và đối với những bộ học kém ổn định như cây quyết định – nơi việc bỏ đi một mẫu duy nhất cũng có thể làm thay đổi toàn bộ mô hình – $n$ tập huấn luyện gần như trùng hệt nhau có thể khiến ước lượng thu được nhiều nhiễu hơn so với phép chia thô hơn. Đó là lý do $K = 5$ hoặc $K = 10$ thường là lựa chọn mặc định khi mỗi lần khớp tốn nhiều chi phí :cite:`Kohavi.1995`. Bình phương tối thiểu vừa không đắt đỏ vừa không bất ổn định: một lần khớp duy nhất cho ra toàn bộ $n$ phần dư bỏ một mẫu, và nghiệm khớp biến thiên trơn theo dữ liệu.

<!--en:8ae8eea5-->
Ta hãy đo trực tiếp độ chệch và độ nhiễu đối với mô hình bậc ba. Trên mỗi tập trong 500 tập huấn luyện mới gồm 20 điểm, ta khớp đa thức bậc ba trên cả 20 điểm và ghi lại lỗi kiểm tra của nó, kèm theo ba ước lượng cho lỗi đó chỉ sử dụng riêng 20 điểm huấn luyện: bỏ một mẫu ($K = 20$, mỗi phần một điểm), 5 phần trên một phép chia ngẫu nhiên đơn lẻ và 5 phần lặp lại qua mười phép chia:

<!--en:cab2d4c8-->
Tính trung bình, ước lượng bỏ một mẫu rơi rất sát lỗi kiểm tra, chỉ lệch trong khoảng một phần mười giá trị lỗi. Cả hai ước lượng 5 phần đều nằm cao hơn ước lượng bỏ một mẫu, phản ánh đúng độ chệch bi quan của việc chỉ huấn luyện trên 16 điểm thay vì 19 điểm. Giữa ba ước lượng kiểm định chéo, phương pháp bỏ một mẫu cũng có độ lệch chuẩn nhỏ nhất qua 500 lần rút, nên quan niệm truyền miệng rằng nó nhiều nhiễu hơn không đúng trong trường hợp này. Lặp lại phép chia 5 phần mười lần giúp thu hẹp độ phân tán của nó, nhưng vẫn chưa xuống tới mức của bỏ một mẫu: phần lớn độ phân tán bắt nguồn từ sự may rủi của việc 20 điểm nào được rút ra chứ không phải từ cách chia chúng. Vì vậy, với bình phương tối thiểu, kiểm định bỏ một mẫu vừa rẻ vừa chính xác nhất trong ba cách; còn với các mạng nơ-ron ở những chương sau, nơi mỗi lần huấn luyện mất hàng phút hoặc hàng giờ, phép chia ít phần vẫn là lựa chọn thực tế hơn.

<!--en:0e4d0f3f-->
Việc chọn bậc đa thức rời rạc hoạt động hiệu quả ở đây vì các đặc trưng của ta tuân theo một hệ phân cấp tự nhiên $1, x, x^2, \ldots, x^k$. Vậy ta phải làm gì khi tập dữ liệu có hàng trăm đặc trưng không có thứ tự và không có cách hiển nhiên nào để loại bỏ từng cột một? Trong :numref:`sec_weight_decay`, ta sẽ thay thế việc chọn đặc trưng rời rạc bằng một lượng phạt liên tục đánh trực tiếp lên chuẩn của trọng số.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3be107a9-->
Học có giám sát cực tiểu hóa rủi ro thực nghiệm $R_{\textrm{emp}}[f]$ trên một mẫu huấn luyện hữu hạn với mục đích đạt rủi ro quần thể $R[f] = \mathbb{E}[l(f(\mathbf{x}), y)]$ thấp trên dữ liệu chưa từng gặp. Vì quá trình tối ưu hóa chọn $\hat{f}$ sao cho khớp riêng với tập huấn luyện, $R_{\textrm{emp}}[\hat{f}]$ bị chệch lạc quan xuống thấp bất cứ khi nào lớp mô hình đủ linh hoạt để hấp thụ nhiễu nhãn. Sai số bình phương kiểm tra kỳ vọng phân rã thành độ chệch bình phương, phương sai ước lượng và nhiễu bất khả quy $\sigma^2$: các mô hình cứng nhắc bị dưới khớp với độ chệch cao, các mô hình quá linh hoạt trên cỡ mẫu nhỏ bị quá khớp với phương sai cao, còn việc thu thập thêm dữ liệu huấn luyện giúp thu nhỏ phương sai theo tỷ lệ $1/n$ nhưng không làm giảm độ chệch. Vì lỗi huấn luyện luôn thiên vị sự học thuộc lòng và việc truy vấn lặp lại sẽ làm nhiễm bẩn tập kiểm tra cuối cùng, các siêu tham số bắt buộc phải được lựa chọn trên một tập kiểm định tách riêng hoặc thông qua kiểm định chéo $K$ phần.

<!--en:2294243a-->
## Bài tập

<!--en:f38db785-->
1. **Khi giả định IID không còn đúng.** Hãy nêu ba ví dụ trong đó sự phụ thuộc giữa các quan sát khiến việc coi tập dữ liệu là IID trở nên bất hợp lý. Với mỗi ví dụ, hãy cho biết phép chia huấn luyện/kiểm định ngẫu nhiên sẽ đánh giá quá cao hay quá thấp lỗi khái quát hóa, đồng thời mô tả một cách chia dữ liệu tránh được vấn đề đó.

<!--en:84574531-->
1. **Hồi quy đa thức khớp chính xác.** Hãy chứng minh rằng khi $n$ đầu vào huấn luyện $x^{(1)}, \ldots, x^{(n)}$ đôi một phân biệt, một đa thức bậc $n-1$ sẽ khớp chính xác cả $n$ nhãn, và giải thích tính phân biệt được dùng ở bước nào. Phương pháp bình phương tối thiểu trả về nghiệm gì khi có hai đầu vào trùng nhau nhưng nhãn của chúng lại khác nhau?
   :exlabel:`ex_generalization-exact-polynomial`

<!--en:81da4550-->
1. [code] **Một hệ cơ sở tốt hơn cho bậc 19.** Các lũy thừa bậc cao $x^{17}$ và $x^{19}$ chênh nhau chưa tới 0.05 tại mọi điểm trên đoạn $[-1, 1]$, nên các cột của `features(x, 19)` gần như song song với nhau. Các đa thức Chebyshev $T_0, \ldots, T_{19}$ sinh cùng một không gian hàm nhưng luôn nằm trong đoạn từ $-1$ đến $1$ trên khoảng này.
    1. Hãy dự đoán trước: nếu ta khớp đa thức bậc 19 trên 20 điểm huấn luyện theo cơ sở Chebyshev, đại lượng nào trong ba đại lượng gồm lỗi huấn luyện, lỗi kiểm tra và trọng số lớn nhất sẽ thay đổi, và thay đổi bao nhiêu?
    1. Hãy kiểm tra dự đoán của bạn qua nhiều lần chạy: thay `features(x, 19)` bằng `np.polynomial.chebyshev.chebvander(x, 19)` cho cả đầu vào huấn luyện lẫn đầu vào kiểm tra, rồi so sánh số điều kiện (`np.linalg.cond`) của hai ma trận thiết kế, lỗi huấn luyện, lỗi kiểm tra và các trọng số lớn nhất.
    1. Hãy giải thích vì sao hai nghiệm khớp biểu diễn cùng một đa thức trong số học chính xác tuyệt đối, còn những con số nào khác nhau trong biểu diễn float64 và vì sao. Hệ cơ sở tốt hơn này có cứu được đa thức bậc 19 trên 20 điểm không? Câu trả lời của bạn nói lên điều gì về việc dùng độ lớn trọng số làm thước đo độ phức tạp?
   :exlabel:`ex_generalization-chebyshev-basis`

<!--en:dd082c3f-->
1. **Độ lạc quan của lỗi huấn luyện.** ● Xét bài toán bình phương tối thiểu với ma trận thiết kế cố định $\mathbf{X}$ kích thước $n \times p$ có đủ hạng cột và vector nhãn $\mathbf{y} = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}$, trong đó các thành phần nhiễu độc lập, có kỳ vọng bằng không và phương sai $\sigma^2$. Dự đoán sau khi khớp là $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$ với $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$.
    1. Hãy chứng minh rằng lỗi huấn luyện kỳ vọng bằng $\mathbb{E}[\|\mathbf{y} - \hat{\mathbf{y}}\|^2]/n = \sigma^2 (n - p)/n$. Gợi ý: $\mathbf{y} - \hat{\mathbf{y}} = (\mathbf{I} - \mathbf{H})\boldsymbol{\epsilon}$ và vết của $\mathbf{I} - \mathbf{H}$ bằng $n - p$.
    1. Rút một bộ nhãn mới $\mathbf{y}' = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}'$ tại chính các điểm đầu vào đó. Hãy chứng minh rằng lỗi kỳ vọng của $\hat{\mathbf{y}}$ trên bộ nhãn mới bằng $\sigma^2 (n + p)/n$, nghĩa là lỗi huấn luyện đã đánh giá thấp đại lượng này một lượng $2\sigma^2 p/n$. Hãy chỉ ra rằng $\sigma^2 p/n$ chính là phương sai của các dự đoán tính trung bình trên $n$ điểm đầu vào.
    1. Hãy tính giá trị cả hai biểu thức cho mô hình bậc ba trong :numref:`subsec_polynomial-curve-fitting` ($n = 20$, $p = 4$, $\sigma = 0.1$) rồi so sánh chúng với lỗi huấn luyện và lỗi kiểm tra của bậc 3 qua nhiều lần chạy thí nghiệm. Hãy giải thích sự khác biệt: lỗi huấn luyện của một lần chạy đơn lẻ phân tán quanh kỳ vọng ở mức nào, và vì sao công thức ở câu (b) vốn đúng tại các điểm đầu vào huấn luyện lại không áp dụng chính xác tuyệt đối cho các điểm đầu vào kiểm tra?
   :exlabel:`ex_generalization-optimism`

<!--en:ba8184ec-->
1. **Kiểm định chéo $K$ phần.**
    1. Giả sử một mô hình huấn luyện trên $m$ mẫu có lỗi khái quát hóa kỳ vọng $R(m) = R_\infty + c/m$ với $c > 0$. Mô hình ở mỗi phần được huấn luyện trên $(K-1)n/K$ mẫu. Hãy tính độ chệch của ước lượng $K$ phần so với $R(n)$, tức lỗi của mô hình được huấn luyện trên toàn bộ $n$ mẫu. Hãy biểu diễn độ chệch này dưới dạng tỷ lệ của $R(n) - R_\infty$ và tính giá trị tỷ lệ đó tại $K = 2$, $5$, $10$ và $n$.
    1. Sau khi chọn được siêu tham số bằng kiểm định chéo, mô hình cuối cùng được huấn luyện lại trên toàn bộ $n$ mẫu. Hãy giải thích vì sao một siêu tham số có giá trị tối ưu phụ thuộc vào kích thước tập huấn luyện lại làm bước này trở nên phức tạp, và cho một ví dụ minh họa.
   :exlabel:`ex_generalization-fold-cross-validation`

<!--en:47c9e25c-->
1. **Lối tắt cho kiểm định bỏ một mẫu.** ● Kiểm định chéo bỏ một mẫu đòi hỏi $n$ lần khớp mô hình đối với thuật toán học tổng quát. Xét bài toán bình phương tối thiểu với ma trận thiết kế $\mathbf{X}$ có các hàng là $\mathbf{x}^{(i)\top}$. Đặt $\mathbf{A} = \mathbf{X}^\top\mathbf{X}$ và giả sử ma trận này vẫn khả nghịch khi loại bỏ bất kỳ một hàng nào của $\mathbf{X}$. Gọi $\hat{y}^{(i)}$ là dự đoán tại $\mathbf{x}^{(i)}$ của mô hình khớp trên toàn bộ $n$ mẫu, $\hat{y}^{(-i)}$ là dự đoán tại $\mathbf{x}^{(i)}$ của mô hình khớp khi bỏ mẫu thứ $i$, và đặt $h_i = \mathbf{x}^{(i)\top}\mathbf{A}^{-1}\mathbf{x}^{(i)}$. Hãy dùng đồng nhất thức Sherman–Morrison (:numref:`sec_mdl-linear-maps`)

   $$(\mathbf{A} - \mathbf{u}\mathbf{u}^\top)^{-1} = \mathbf{A}^{-1} + \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{u}^\top\mathbf{A}^{-1}}{1 - \mathbf{u}^\top\mathbf{A}^{-1}\mathbf{u}}$$

   với $\mathbf{u} = \mathbf{x}^{(i)}$ để chứng minh rằng

   $$y^{(i)} - \hat{y}^{(-i)} = \frac{y^{(i)} - \hat{y}^{(i)}}{1 - h_i}.$$

   Từ đó hãy nêu chi phí tính toán của kiểm định chéo bỏ một mẫu cho bình phương tối thiểu khi so sánh với một lần khớp duy nhất.
   :exlabel:`ex_generalization-leave-one-out-shortcut`

<!--en:28d26529-->
[Thảo luận](https://d2l.discourse.group/t/96)

<!--en:23a46fe2-->
[Thảo luận](https://d2l.discourse.group/t/97)

<!--en:95269eaa-->
[Thảo luận](https://d2l.discourse.group/t/234)

<!--en:05accb8d-->
[Thảo luận](https://d2l.discourse.group/t/17978)

<!--en:f767027c-->
Khái quát hóa, độ chệch–phương sai và lựa chọn mô hình<br>
**rủi ro thực nghiệm so với rủi ro quần thể · dưới khớp và quá khớp · phân rã độ chệch–phương sai · kiểm định chéo**

<!--en:a80eaca0-->
::: {.slide title="Ghi nhớ mẫu so với học quy luật quần thể"}

<!--en:a3151f50-->
[Bài toán trọng tâm của học có giám sát]{.kicker}

<!--en:c5ee794c-->
Khớp 20 trọng số đa thức trên 20 điểm có nhiễu lấy từ một đường cong bậc ba sẽ kéo mất mát huấn luyện về không nhưng thất bại thảm hại trên đầu vào mới:

<!--en:56b52286-->
- **Bậc 1 (trái – dưới khớp):** Quá cứng nhắc không thể uốn cong; trượt khỏi cả các điểm dữ liệu lẫn đường cong thực.

<!--en:6e1b0671-->
- **Bậc 3 (giữa – cân bằng):** Khớp đúng họ hàm bậc ba và bám sát đường nét đứt của hàm thực.

<!--en:e4f6d8c4-->
- **Bậc 19 (phải – quá khớp):** $20$ tham số luồn qua toàn bộ $20$ điểm nhiễu, dao động dữ dội ở khoảng giữa chúng.

<!--en:08a2e3c6-->
::: {.slide title="Rủi ro thực nghiệm (lỗi huấn luyện) so với rủi ro quần thể"}

<!--en:0db3be39-->
[Nền tảng thống kê]{.kicker}

<!--en:ecd5e67a-->
- **Rủi ro thực nghiệm ($R_{\textrm{emp}}[f]$):** Mất mát trung bình trên $n$ mẫu huấn luyện $\mathcal{D}$; đại lượng được cực tiểu hóa khi huấn luyện.

<!--en:0a0d1324-->
- **Rủi ro quần thể ($R[f]$):** Mất mát kỳ vọng trên các mẫu chưa gặp rút từ $P(\mathbf{x}, y)$; quyết định độ chính xác khi triển khai.

<!--en:0bef1c71-->
- **Khoảng cách khái quát hóa ($R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$):** Đo mức suy giảm hiệu năng của $\hat{f}$ trên dữ liệu mới so với trên $\mathcal{D}$.

<!--en:2873800f-->
::: {.slide title="Vì sao lỗi huấn luyện bị chệch lạc quan xuống thấp"}

<!--en:8b8cb0a6-->
[Độ lạc quan của cực tiểu hóa rủi ro thực nghiệm]{.kicker}

<!--en:06a07257-->
- **Độ chệch chọn lọc của tối ưu hóa:** Vì $\hat{f}$ được chọn để cực tiểu hóa mất mát *ngay trên $\mathcal{D}$*, mỗi tham số được khớp hấp thụ $\sigma^2/n$ phương sai nhiễu huấn luyện.

<!--en:b05015f8-->
- **Nội suy chính xác tại $p = n = 20$:** MSE huấn luyện kỳ vọng triệt tiêu ($\sigma^2(1 - 20/20) = 0$) ngay cả khi chỉ khớp nhiễu thuần túy.

<!--en:55125c69-->
::: {.slide title="Hồi quy đa thức: khớp tuyến tính trên các đơn thức"}

<!--en:fc98be7a-->
[Bài toán chuẩn kiểm soát dung lượng]{.kicker}

<!--en:96923815-->
- **Tuyến tính theo trọng số $\mathbf{w}$:** Ánh xạ $x \in [-1, 1]$ sang $[1, x, x^2, \ldots, x^d]$ biến bài toán khớp đa thức bậc $d$ thành bình phương tối thiểu tuyến tính $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ trên $n = 20$ điểm sinh từ $f^*(x) = 5 + 1.2x - 3.4x^2 + 5.6x^3$ ($\sigma = 0.1$).

<!--en:af1359d9-->
::: {.slide title="Bậc 1, 3 và 19: lỗi và hiện tượng bùng nổ trọng số"}

<!--en:d089375c-->
[Chẩn đoán định lượng]{.kicker}

<!--en:8606e48a-->
- **Vì sao trọng số bùng nổ ở bậc 19:** Các lũy thừa bậc cao $x^{17}$ và $x^{19}$ gần như cộng tuyến trên $[-1, 1]$, nên bình phương tối thiểu phải triệt tiêu các hệ số đan dấu khổng lồ ($|\hat{w}_j| > 10^6$) để luồn qua 20 điểm.

<!--en:557b6dcf-->
::: {.slide title="Đường cong lỗi kiểm tra hình chữ U qua các bậc từ 1 đến 19"}

<!--en:9cdfe102-->
[Quỹ đạo huấn luyện so với khái quát hóa]{.kicker}

<!--en:4ea7dcf9-->
Quét bậc đa thức $d$ từ $1$ đến $19$ làm nổi bật sự đối lập giữa đà giảm đơn điệu của lỗi huấn luyện và quỹ đạo hình chữ U của lỗi kiểm tra:

<!--en:3fa20c0f-->
- **Lỗi huấn luyện giảm đơn điệu:** Vì bậc $d+1$ bao hàm chặt bậc $d$ (bằng cách đặt $w_{d+1} = 0$), việc thêm đơn thức *không bao giờ* làm tăng lỗi huấn luyện bình phương tối thiểu.

<!--en:d07b767c-->
- **Điểm tối ưu của lỗi kiểm tra ($d = 3$):** MSE kiểm tra giảm hai bậc độ lớn từ $d = 1$ đến $d = 3$, sau đó tăng không ngừng khi các tham số dư thừa khớp vào nhiễu.

<!--en:c839f5b2-->
- **Quy tắc chẩn đoán:** Lỗi huấn luyện cao báo hiệu **dưới khớp**; lỗi huấn luyện thấp đi kèm khoảng cách khái quát hóa lớn báo hiệu **quá khớp**.

<!--en:4a8bec10-->
::: {.slide title="Phân rã độ chệch–phương sai của lỗi kiểm tra kỳ vọng"}

<!--en:e0f68c0c-->
[Phân rã lý thuyết]{.kicker}

<!--en:d4eefabf-->
- **Độ chệch bình phương:** Sai số xấp xỉ có hệ thống của họ mô hình ngay cả khi có vô hạn dữ liệu (chiếm ưu thế ở các mô hình cứng nhắc $d = 1, 2$).

<!--en:1ba9fa50-->
- **Phương sai và nhiễu $\sigma^2$:** Độ nhạy của $\hat{f}_{\mathcal{D}}$ trước nhiễu lấy mẫu ngẫu nhiên của tập huấn luyện (chiếm ưu thế ở mô hình quá linh hoạt $d \gg 3$), nằm phía trên mức sàn bất khả quy $\sigma^2$.

<!--en:0a3b1f63-->
::: {.slide title="Độ chệch² và phương sai thực nghiệm qua các bậc đa thức"}

<!--en:e27703c7-->
[Đo lường các thành phần phân rã]{.kicker}

<!--en:6990fe85-->
Bằng cách rút lại nhiễu huấn luyện trên 20 điểm $200$ lần tại các đầu vào cố định, ta tính được $\textrm{bias}^2$ (từ đường khớp trung bình không nhiễu) và $\textrm{variance}$ (từ độ phân tán qua 200 lần khớp) ở từng bậc:

<!--en:33ffb342-->
- **Độ chệch bình phương triệt tiêu tại $d = 3$:** Rất lớn ở $d = 1, 2$ (nơi đường thẳng và parabol không thể khớp hàm bậc ba), sau đó sụp về không với mọi $d \geq 3$ vì mọi họ hàm $d \geq 3$ đều chứa $f^*(x)$.

<!--en:d9dd2c86-->
- **Phương sai tăng đơn điệu:** Tỷ lệ xấp xỉ $\approx \sigma^2 (d + 1) / n$ ở các bậc thấp trước khi bùng nổ khi ma trận Vandermonde tiến gần suy biến quanh $d = 19$.

<!--en:e9f91d15-->
- **Đánh đổi tối ưu:** Tổng $\textrm{bias}^2 + \textrm{variance} + \sigma^2$ đạt cực tiểu tại $d = 3$.

<!--en:6d170059-->
::: {.slide title="Độ phức tạp mô hình và đường cong dung lượng cổ điển"}

<!--en:7c95bcd5-->
[Đánh đổi độ chệch–phương sai]{.kicker}

<!--en:c22b41aa-->
Trên các họ mô hình tham số cổ điển, việc tăng dung lượng sẽ dịch chuyển nguồn lỗi từ độ chệch sang phương sai:

<!--en:4c00590a-->
- **Bên trái điểm tối ưu (dưới khớp):** Dung lượng mô hình quá thấp; độ chệch cao giữ cả rủi ro huấn luyện lẫn rủi ro quần thể ở mức cao.

<!--en:7f907292-->
- **Bên phải điểm tối ưu (quá khớp):** Dung lượng vượt quá lượng thông tin trong $n$ mẫu; lỗi huấn luyện tụt xuống dưới sàn nhiễu $\sigma^2$ trong khi phương sai đẩy rủi ro kiểm tra tăng vọt.

<!--en:624a6044-->
- **Chuẩn trọng số như thước đo dung lượng liên tục:** Ngay cả ở bậc 19, các hàm có hệ số $\|\mathbf{w}\|_2$ nhỏ không thể dao động dữ dội, tạo động lực cho phương pháp suy giảm trọng số ở mục tiếp theo.

<!--en:4096a239-->
::: {.slide title="Quy mô dữ liệu: thêm dữ liệu khắc phục phương sai chứ không giảm độ chệch"}

<!--en:9c5b6a25-->
[Độ phức tạp mẫu]{.kicker}

<!--en:12a23c24-->
- **Phương sai suy giảm theo $O(p / n)$:** Tăng $n$ từ $20$ lên $1{,}000$ kéo MSE kiểm tra của bậc 19 xuống sát sàn $\sigma^2 = 0.01$, trong khi đường thẳng bậc 1 dưới khớp vẫn kẹt quanh mức $2$.

<!--en:eb53ea68-->
::: {.slide title="Lựa chọn mô hình bài bản: chia dữ liệu thành ba tập"}

<!--en:87009fb6-->
[Ngăn rò rỉ tập kiểm tra]{.kicker}

<!--en:debdfbc8-->
- **Không bao giờ chọn mô hình theo lỗi huấn luyện:** Lỗi huấn luyện luôn thiên vị mô hình phức tạp nhất và dễ học thuộc lòng nhất ($d = 19$).

<!--en:12ce1a69-->
- **Không bao giờ tinh chỉnh trên tập kiểm tra:** Truy vấn tập kiểm tra lặp đi lặp lại sẽ khớp các siêu tham số vào nhiễu của tập kiểm tra.

<!--en:0b6b670c-->
- **Phân hoạch ba tập:** Khớp $(\mathbf{w}, b)$ trên **tập huấn luyện**, chọn siêu tham số $(d, \eta, \lambda)$ trên **tập kiểm định** và chỉ đánh giá mô hình chiến thắng **đúng một lần** trên **tập kiểm tra**.

<!--en:ff85cd75-->
::: {.slide title="Kiểm định chéo K phần khi dữ liệu khan hiếm"}

<!--en:2d8e0a6f-->
[Kiểm định tiết kiệm mẫu]{.kicker}

<!--en:ac7601b1-->
Khi tổng dữ liệu ít ỏi ($n = 20$), việc tách riêng một tập kiểm định cố định gây lãng phí các mẫu huấn luyện quý giá. **Kiểm định chéo $K$ phần** chia $n$ mẫu thành $K$ phần đều nhau:

<!--en:30ab67d3-->
- **Xoay vòng phần tách riêng:** Ở lượt $k \in \{1, \ldots, K\}$, huấn luyện lại từ đầu trên $K - 1$ phần ($\frac{K-1}{K}n$ mẫu) và kiểm định trên phần tách riêng thứ $k$; sau đó lấy trung bình $K$ điểm số kiểm định.

<!--en:2512e619-->
- **Khớp lại mô hình chiến thắng:** Sau khi chọn được siêu tham số tốt nhất $d^*$, huấn luyện lại mô hình cuối cùng trên toàn bộ $n$ mẫu.

<!--en:c6067596-->
- **Chọn $K$ ($5$ hoặc $10$ so với $K = n$):** $K$ nhỏ huấn luyện trên ít mẫu hơn ở mỗi phần (độ chệch bi quan nhẹ); kiểm định bỏ một mẫu ($K = n$) gần như không chệch nhưng tốn $n$ lần khớp với thuật toán học tổng quát (chỉ tốn một lần với bình phương tối thiểu).

<!--en:f204b35d-->
::: {.slide title="Chọn bậc đa thức bằng kiểm định chéo 5 phần"}

<!--en:9cdd0844-->
[Lập trình kiểm định chéo]{.kicker}

<!--en:9844a1b9-->
Chỉ sử dụng đúng $n = 20$ mẫu huấn luyện ($K = 5$, nên mỗi phần huấn luyện trên $16$ điểm và kiểm định trên $4$ điểm), kiểm định chéo 5 phần định vị đúng đáy đường cong lỗi kiểm tra mà không hề chạm tới tập kiểm tra:

<!--en:8eebeba5-->
- **Lựa chọn mô hình chính xác:** Kiểm định chéo nhất quán chọn bậc $3$ (hoặc một bậc kế cận có MSE kiểm tra chỉ chênh một phần rất nhỏ so với mức tối ưu).

<!--en:044aed6b-->
- **Vì sao kiểm định chéo có thể vọt lên sớm hơn ở bậc cao:** Mỗi phần chỉ huấn luyện trên $16$ điểm thay vì $20$ điểm, nên bậc $15$ đã nội suy hết phần đó và bùng nổ tại các điểm biên tách riêng.

<!--en:9c510e18-->
::: {.slide title="Kiểm tra khái niệm: khoảng cách rủi ro, cỡ mẫu và chi phí kiểm định chéo"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:68409f50-->
Hãy vận dụng các nguyên lý khái quát hóa và lựa chọn mô hình vào ba bài toán sau:

<!--en:4cf64398-->
1. **Ý nghĩa thống kê của khoảng cách lỗi:** Một mô hình đạt mất mát huấn luyện $0.020$ và mất mát kiểm định $0.030$ trên $n' = 400$ mẫu tách riêng, trong đó mất mát từng mẫu có độ lệch chuẩn $\sigma_l = 0.04$. Liệu khoảng cách $0.010$ này có thể chỉ là dao động ngẫu nhiên của tập kiểm định hay không?

<!--en:4ae045cc-->
2. **Khi nào nên thu thập thêm dữ liệu:** Mô hình A có lỗi huấn luyện $1.9$ và lỗi kiểm định $2.0$. Mô hình B có lỗi huấn luyện $10^{-14}$ và lỗi kiểm định $10^4$. Với mô hình nào thì việc thu thập gấp $10\times$ số mẫu huấn luyện sẽ cải thiện hiệu năng kiểm định?

<!--en:a221614a-->
3. **Lối tắt tính bỏ một mẫu:** Kiểm định chéo bỏ một mẫu ngây thơ trên $19$ bậc đa thức với $n = 20$ điểm cần $19 \times 20 = 380$ lần khớp. Nhờ đồng nhất thức $y^{(i)} - \hat{y}^{(-i)} = (y^{(i)} - \hat{y}^{(i)}) / (1 - H_{ii})$ với $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$, ta chỉ cần bao nhiêu lần khớp?

<!--en:557b98b6-->
**Đáp án:**

<!--en:c66f09e5-->
1. Sai số chuẩn bằng $\sigma_l / \sqrt{n'} = 0.04 / 20 = 0.002$, nên khoảng cách $0.010$ lớn gấp $5$ lần sai số chuẩn: đây là khoảng cách thực sự.

<!--en:a866d94e-->
2. **Mô hình B** (đang quá khớp, phương sai cao; thêm dữ liệu giúp đè bẹp phương sai). Mô hình A đang dưới khớp (độ chệch cao): thêm dữ liệu vẫn giữ lỗi gần $2.0$, nên nó cần một lớp mô hình giàu biểu diễn hơn.

<!--en:cef60fdd-->
3. Chỉ cần **$19$ lần khớp** (mỗi bậc một lần): phần dư của một lần khớp cùng đường chéo $H_{ii}$ cho ra chính xác toàn bộ phần dư bỏ một mẫu với chi phí số học $O(n)$.

<!--en:ba43a2dd-->
::: {.slide title="Tóm tắt và các ý chính"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:e2056880-->
| Khái niệm / hiện tượng | Biểu thức toán học | Quy luật mở rộng / hành vi | Hành động thực tiễn / cách khắc phục |

<!--en:5bb08370-->
| **Rủi ro thực nghiệm và rủi ro thực** | $R_{\textrm{emp}}[f] = \frac{1}{n}\sum_i l_i$ so với $R[f] = \mathbb{E}[l]$ | $\mathbb{E}[R_{\textrm{emp}}] = \sigma^2(1 - p/n) < \mathbb{E}[R]$ | Không bao giờ đánh giá hay chọn mô hình dựa trên lỗi huấn luyện |

<!--en:918aa186-->
| **Dưới khớp (độ chệch cao)** | $\textrm{bias}^2(x) = (\bar{f}(x) - f^*(x))^2 \gg \sigma^2$ | Cả lỗi huấn luyện và kiểm định đều cao ($d=1$) | Tăng dung lượng mô hình / thêm đặc trưng (thêm dữ liệu không giúp ích) |

<!--en:ccb0de51-->
| **Quá khớp (phương sai cao)** | $\operatorname{Var}(\hat{f}_{\mathcal{D}}(x)) \approx \sigma^2 p / n \gg \sigma^2$ | Lỗi huấn luyện $\to 0$, lỗi kiểm định bùng nổ ($d=19$) | Thêm dữ liệu huấn luyện ($n \uparrow$), giảm $p$ hoặc dùng suy giảm trọng số (§{sec_weight_decay}) |

<!--en:d7bdba68-->
| **Đồng nhất thức độ chệch–phương sai** | $\mathbb{E}[(y - \hat{f}(x))^2] = \textrm{bias}^2 + \operatorname{Var} + \sigma^2$ | Rủi ro kiểm tra hình chữ U đạt cực tiểu ở $d^*$ trung gian | Cân bằng dung lượng xấp xỉ với cỡ mẫu $n$ |

<!--en:4ad79e5a-->
| **Tập kiểm định và kiểm định chéo $K$ phần** | Mất mát trung bình trên $K$ phần tách riêng $\mathcal{D}_k$ | Huấn luyện trên $\frac{K-1}{K}n$ điểm mỗi phần ($K=5$ hoặc $10$) | Tinh chỉnh mọi siêu tham số trên tập kiểm định/kiểm định chéo; chỉ chạm tập kiểm tra đúng một lần |
