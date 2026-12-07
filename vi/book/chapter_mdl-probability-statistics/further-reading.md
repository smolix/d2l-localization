<!--en:7902ddfd-->
# Đọc thêm

<!--en:0f8c5028-->
Danh sách ở cuối mục này tập hợp các cuốn sách và khóa học đồng hành cùng những nội dung mà chương này giảng dạy. Trước hết, chúng ta điểm qua những chủ đề mà chương chưa đề cập. Bám theo đúng trình tự của chương, mỗi mục ngắn dưới đây bắt đầu từ một giới hạn của phương pháp đã học rồi giải thích cách tài liệu nghiên cứu vượt qua giới hạn đó. Hai trong số các ý tưởng này là dự đoán bảo giác (conformal prediction) và dãy tin cậy (confidence sequence) có giá trị ứng dụng thực tế ngay lập tức, giúp khắc phục các khoảng ước lượng và kiểm định trong :numref:`sec_mdl-statistics` dưới những điều kiện lộn xộn của thực nghiệm thực tế. Những chủ đề khác như chiều VC chủ yếu mang ý nghĩa lý thuyết, và một số vấn đề như việc nhiễu gradient có thực sự mang đuôi nặng hay không hiện vẫn đang được tranh luận sôi nổi. Không có phần nào về sau trong sách phụ thuộc vào mục này, vì vậy hãy xem đây là tấm bản đồ để tự khám phá xa hơn.

<!--en:4e312377-->
## Mô hình xác suất

<!--en:f70877d7-->
Ta bắt đầu bằng ba hướng mở rộng cho phần trình bày về phân phối xác suất: một lớp phân phối tinh tế lọt vào khoảng giữa rời rạc và liên tục, các định luật giới hạn cho trung bình cộng khi phương sai vô hạn, cùng một nghịch lý kinh điển của hàm softmax khi các lựa chọn trông giống hệt nhau.

<!--en:3f2eee7e-->
### Phân phối không có điểm khối lượng cũng không có hàm mật độ

<!--en:e9632933-->
Trong :numref:`sec_mdl-random_variables`, ta đã lưu ý rằng biến ngẫu nhiên có hàm mật độ thì không có khối lượng điểm (nguyên tử xác suất), và ta xem mọi phân phối đều thuộc dạng rời rạc, liên tục có mật độ hoặc hỗn hợp của hai dạng đó. Đáng ngạc nhiên là chiều ngược lại không đúng: không có nguyên tử xác suất vẫn chưa đủ để bảo đảm sự tồn tại của hàm mật độ. Để thấy vì sao, hãy tạo một số ngẫu nhiên trong $[0, 1]$ theo hệ cơ số $3$ chỉ dùng hai chữ số $0$ và $2$, mỗi chữ số được chọn độc lập bằng một đồng xu cân bằng. Hàm phân phối tích lũy của nó liên tục khắp nơi nên không điểm đơn lẻ nào mang xác suất dương, thế nhưng toàn bộ khối lượng xác suất lại nằm trên tập Cantor vốn có tổng độ dài bằng không. Không hàm mật độ nào có thể lấy tích phân bằng $1$ trên một tập hợp có độ dài bằng không.

<!--en:b67974c8-->
*Phân rã Lebesgue* hoàn thiện phép phân loại này: mọi phân phối xác suất trên trục số thực đều là hỗn hợp của một phần rời rạc, một phần có hàm mật độ và một phần *liên tục kỳ dị* như phân phối Cantor. Việc tồn tại hàm mật độ tương ứng chính xác với tính *liên tục tuyệt đối* đối với độ đo chiều dài, và khi đó định lý Radon–Nikodym cung cấp hàm mật độ ấy. :citet:`Billingsley.1995` xây dựng lý thuyết xác suất trên nền tảng độ đo này, nơi kỳ vọng trở thành một tích phân duy nhất theo phân phối, còn các tổng rời rạc và tích phân trong chương của ta chỉ xuất hiện như hai trường hợp riêng.

<!--en:b9156b2b-->
### Đuôi nặng và phân phối ổn định

<!--en:995d4630-->
Như :numref:`sec_mdl-random_variables` đã nhận xét, trung bình cộng của các mẫu rút độc lập từ phân phối Cauchy vẫn mang chính phân phối Cauchy đó, và Bài tập :exref:`ex_mdl-random-variables-heavy-tail-averages` cho thấy trung bình cộng của các biến ngẫu nhiên có đuôi hàm lũy thừa hội tụ chậm hơn rất nhiều so với tốc độ $1/\sqrt{n}$ quen thuộc. Nếu không tiến về phân phối Gauss thì chúng hội tụ về đâu? Khi phần đuôi $P(|X| > x)$ giảm theo $x^{-\alpha}$ với $0 < \alpha < 2$, phương sai bằng vô cùng, và các tổng đã quy tâm thích hợp khi chia tỷ lệ cho $n^{1/\alpha}$ thay vì $\sqrt{n}$ sẽ hội tụ về một luật *ổn định-$\alpha$*. Phân phối Cauchy chính là luật ổn định đối xứng ứng với $\alpha = 1$, trong khi phân phối Gauss nằm ngay tại biên $\alpha = 2$. :citet:`Gnedenko.Kolmogorov.1954` phát triển lý thuyết kinh điển về các định luật giới hạn này.

<!--en:4875a291-->
Trong học sâu, hiện tượng đuôi nặng thu hút sự chú ý ở cả nhiễu gradient minibatch mà :citet:`Simsekli.Sagun.Gurbuzbalaban.2019` mô hình hóa bằng phân phối ổn định-$\alpha$, lẫn phổ trị riêng của các ma trận trọng số sau huấn luyện :cite:`Martin.Mahoney.2021`. Tuy nhiên, cần giữ thái độ thận trọng khi đọc các kết quả này: mọi khẳng định thực nghiệm thuộc loại đó đều dựa vào việc ước lượng chỉ số đuôi $\alpha$, mà các ước lượng ấy có thể xê dịch rất mạnh tùy thuộc vào việc ta quan sát xa tới đâu ở phần đuôi.

<!--en:e9f6ae4a-->
### Mô hình lựa chọn và các phương án không liên quan

<!--en:2709f438-->
Trong :numref:`subsec_mdl-softmax-origins`, ta đã suy ra hàm softmax bằng cách cộng nhiễu Gumbel độc lập vào điểm số của từng phương án. Hệ quả của tính độc lập đó là tỷ số chênh (odds ratio) giữa hai lựa chọn bất kỳ, $p_i / p_j = e^{z_i - z_j}$, hoàn toàn phớt lờ mọi phương án khác trong danh sách. Tính chất này sụp đổ ngay khi có hai phương án gần như trùng lặp nhau. Hãy hình dung một người đi làm chia đều xác suất giữa việc lái ô tô và đi xe buýt màu đỏ. Nếu thành phố bổ sung thêm một tuyến xe buýt màu xanh giống hệt, đáng lẽ người đó vẫn lái ô tô trong một nửa số ngày và chia đều nửa còn lại cho hai tuyến xe buýt. Thế nhưng dưới mô hình softmax, cả ba phương án lại nhận xác suất ngang nhau là $\tfrac{1}{3}$.

<!--en:c3d6b8c6-->
Cho phép nhiễu của các phương án tương tự có tương quan với nhau (như trong mô hình logit lồng nhau, hoặc mô hình probit có nhiễu Gauss tương quan) giúp giữ xác suất đi ô tô ở gần mức $\tfrac{1}{2}$, đổi lại ta đánh mất công thức xác suất lựa chọn dạng đóng. :citet:`McFadden.1974` đã suy ra mô hình logit từ nhiễu Gumbel và chỉ rõ ràng buộc này – được biết đến với tên gọi tính *độc lập với các phương án không liên quan* của Luce – là hạn chế mô hình hóa cốt tử của nó.

<!--en:89afc9a1-->
## Ước lượng và kiểm định

<!--en:e1cc6019-->
Các khoảng tin cậy và kiểm định giả thuyết trong :numref:`sec_mdl-statistics` dựa vào ba giả thiết thuận tiện: xấp xỉ Gauss, mô hình sai số đã biết trước hoặc cỡ mẫu được ấn định trước khi nhìn vào dữ liệu. Ba chủ đề dưới đây lần lượt cho thấy điều gì xảy ra khi ta từ bỏ từng điểm tựa đó.

<!--en:5d8f1379-->
### Khoảng bootstrap tốt hơn

<!--en:0649f53c-->
Phương pháp bootstrap phân vị đơn giản trong :numref:`sec_mdl-statistics` kế thừa nguyên vẹn mọi độ chệch hay độ lệch có trong các ước lượng lấy mẫu lại, nên trên mẫu nhỏ hoặc thống kê bị lệch, độ bao phủ thực tế của nó có thể hụt đáng kể so với mức danh nghĩa. Hai cải tiến khắc phục phần lớn độ hụt này. Bootstrap *chuẩn hóa Student* lấy mẫu lại đại lượng trụ tự chuẩn hóa $(\hat\theta^* - \hat\theta)/\widehat{\textrm{se}}^*$ thay vì bản thân $\hat\theta^*$, trong khi khoảng *BCa* (hiệu chỉnh độ chệch và gia tốc) dịch chuyển các ngưỡng cắt phân vị để tính đến cả độ chệch lẫn cách sai số chuẩn biến thiên theo $\theta$. Đối với khoảng tin cậy một phía, cả hai cải tiến đều thu nhỏ sai số độ bao phủ từ bậc $1/\sqrt{n}$ xuống bậc $1/n$ :cite:`Hall.1992`. Bạn hiếm khi cần tới chúng khi báo cáo độ chính xác trên hàng nghìn mẫu kiểm tra, nhưng chúng phát huy tác dụng tức thì trên các tập đánh giá nhỏ hoặc các tỷ số giữa những tỷ lệ lỗi. :citet:`DiCiccio.Efron.1996` trình bày một bài tổng quan sáng sủa về các phương pháp này.

<!--en:21c854e6-->
### Dự đoán bảo giác

<!--en:3d46456b-->
Một mạng nơ-ron đã huấn luyện trao cho ta một dự đoán điểm, nhưng không cung cấp khoảng dự đoán nào có độ bao phủ được bảo đảm trừ phi ta chấp nhận giả thiết một mô hình sai số có tham số. *Dự đoán bảo giác tách tập* (split conformal prediction) lách hoàn toàn các giả thiết mô hình hóa. Dùng $n$ điểm hiệu chuẩn tách riêng, ta chấm điểm mức độ dự đoán sai của mô hình trên từng điểm, chẳng hạn bằng phần dư $|y - f(\mathbf{x})|$. Với một đầu vào mới, ta trả về mọi nhãn có điểm số không vượt quá điểm hiệu chuẩn nhỏ thứ $\lceil(n+1)(1-\alpha)\rceil$.

<!--en:ad73e69b-->
Chừng nào các điểm hiệu chuẩn và điểm kiểm tra còn có tính khả hoán (exchangeable), tập dự đoán thu được sẽ chứa nhãn thật với xác suất ít nhất $1 - \alpha$, đúng cho *mọi* mô hình và *mọi* phân phối dữ liệu. Phép chứng minh dựa vào đúng tính đối xứng đứng sau kiểm định hoán vị: dưới tính khả hoán, thứ hạng của điểm kiểm tra trong tổng số $n + 1$ điểm tuân theo phân phối đều. Có một lưu ý quan trọng trong thực tế: đảm bảo này đúng theo trung bình trên các đầu vào chứ không đúng có điều kiện tại từng đầu vào riêng lẻ. :citet:`Vovk.Gammerman.Shafer.2022` xây dựng trọn vẹn lý thuyết này, còn :citet:`Angelopoulos.Bates.2023` cung cấp bài hướng dẫn dễ tiếp cận kèm mã nguồn cho cả phân loại lẫn hồi quy.

<!--en:69bbbe7a-->
### Dãy tin cậy

<!--en:4a8e3d01-->
Kiểm định $z$ trong :numref:`sec_mdl-statistics` giả định rằng bạn đã chốt cỡ mẫu $n$ trước khi nhìn thấy bất kỳ kết quả nào. Ngược lại, nếu bạn hé xem một thí nghiệm đang chạy sau mỗi batch và dừng ngay khoảnh khắc $p < 0.05$, báo động giả gần như chắc chắn sẽ xảy ra nếu bạn theo dõi đủ lâu. Bài tập :exref:`ex_mdl-statistics-peeking` xây dựng một kiểm định martingale hỗn hợp Gauss giữ nguyên tính hợp lệ bất kể bạn kiểm tra thường xuyên tới mức nào. *Dãy tin cậy* đẩy ý tưởng đó thành các khoảng tin cậy hoàn chỉnh nghiệm đúng đồng thời tại mọi cỡ mẫu $n$, áp dụng cho mọi dữ liệu bị chặn hoặc dưới Gauss thay vì một mô hình tham số đơn lẻ. Cái giá phải trả cho sự tự do ấy là các khoảng rộng hơn, dù với những đường biên sắc nhất thì phần độ rộng dôi thêm chỉ phình ra cực kỳ chậm theo $\sqrt{\log\log n}$. :citet:`Howard.Ramdas.McAuliffe.ea.2021` thiết lập các dãy này từ các siêu martingale không âm, và :citet:`Johari.Koomen.Pekelis.ea.2017` mô tả cách triển khai các giá trị $p$ luôn hợp lệ trên một nền tảng thử nghiệm A/B thương mại.

<!--en:1ba803d4-->
## Tính toán với phân phối hậu nghiệm

<!--en:c000dade-->
Trong :numref:`sec_mdl-bayesian-computation`, chúng ta làm việc với một chuỗi Markov duy nhất là thuật toán Metropolis bước ngẫu nhiên trên phân phối hậu nghiệm hai tham số. Các mô hình Bayes thực tế có hàng nghìn hoặc hàng triệu tham số, đòi hỏi những bộ lấy mẫu sắc bén hơn cùng các phép xấp xỉ mở rộng được theo quy mô.

<!--en:33fc1c76-->
### Lấy mẫu Gibbs và Monte Carlo Hamilton

<!--en:4fe7ca5e-->
Thuật toán Metropolis bước ngẫu nhiên (:numref:`sec_mdl-bayes-mcmc`) đòi hỏi tinh chỉnh thang đề xuất theo mọi hướng và nhích từng bước khuếch tán nhỏ. Khi phân phối hậu nghiệm có số chiều cao hoặc tương quan chặt, chuỗi lãng phí phần lớn thời gian chỉ để đi qua đi lại tại chỗ. *Lấy mẫu Gibbs* (Gibbs sampling) tránh việc chỉnh phân phối đề xuất bằng cách cập nhật từng tọa độ một theo đúng phân phối có điều kiện chính xác của nó, nhờ vậy mọi bước di chuyển đều được chấp nhận; điểm vướng là các phân phối có điều kiện ấy phải dễ lấy mẫu, và tương quan mạnh giữa các tọa độ vẫn làm thuật toán chậm lại :cite:`Geman.Geman.1984`.

<!--en:ee0fee8d-->
*Monte Carlo Hamilton* (Hamiltonian Monte Carlo) đi theo hướng vật lý hơn: xem $-\log\tilde{p}$ như thế năng, bơm thêm động lượng ngẫu nhiên rồi dùng gradient để mô phỏng quỹ đạo thu được qua nhiều bước. Vì động lực học gần như bảo toàn năng lượng, chỉ một bước đề xuất cũng có thể lướt đi rất xa ngang qua phân phối hậu nghiệm mà vẫn được chấp nhận với xác suất cao. :citet:`Neal.2011` mang tới bài nhập môn mạch lạc về phương pháp này cùng cách tinh chỉnh, còn :citet:`Hoffman.Gelman.2014` tự động hóa độ dài quỹ đạo bằng bộ lấy mẫu không quay đầu (No-U-Turn Sampler), thuật toán đã trở thành bộ máy mặc định đứng sau phần mềm Stan.

<!--en:87c7a178-->
### Phân phối hậu nghiệm của mạng nơ-ron

<!--en:9d5b75e9-->
Mọi thuật toán trong :numref:`sec_mdl-bayesian-computation` đều tính hàm log đồng thời toàn phần trên cả tập dữ liệu ở mỗi bước, còn xấp xỉ Laplace đòi hỏi lưu trữ và nghịch đảo một ma trận Hesse kích thước $d \times d$. Không cách nào khả thi đối với mạng nơ-ron có hàng triệu tham số và hàng triệu mẫu huấn luyện. *Động lực học Langevin gradient ngẫu nhiên* cải biên công thức cập nhật Langevin không hiệu chỉnh của Bài tập :exref:`ex_mdl-bayesian-computation-mala` bằng cách thay gradient minibatch cùng cỡ bước giảm dần vào, đánh đổi bước kiểm tra chấp nhận Metropolis để lấy chi phí mỗi bước ngang bằng SGD thông thường :cite:`Welling.Teh.2011`. Các xấp xỉ Laplace lại mở rộng quy mô theo hướng khác: chỉ giữ lại lát cắt giàu thông tin nhất của độ cong, chẳng hạn một khối phân tích nhân tử Kronecker cho mỗi tầng, hoặc chỉ riêng ma trận Hesse của tầng cuối cùng. :citet:`Daxberger.Kristiadi.Immer.ea.2021` cho thấy những xấp xỉ gọn nhẹ này thường sánh ngang các phương pháp Bayes đắt đỏ hơn rất nhiều mà chỉ tốn một phần nhỏ chi phí tính toán.

<!--en:2323a87b-->
## Bất đẳng thức tập trung và lý thuyết học

<!--en:ea66818a-->
Hai chủ đề đầu tiên dưới đây tổng quát hóa các công cụ của :numref:`sec_mdl-concentration-generalization` và :numref:`sec_mdl-generalization-bounds` vượt ra ngoài trung bình cộng đơn thuần và độ phức tạp Rademacher. Hai chủ đề sau cùng quay lại bài toán bỏ ngỏ ở cuối các mục lý thuyết: làm thế nào chứng minh các đảm bảo khái quát hóa cho chính nghiệm cụ thể mà thuật toán thực sự tìm ra, thay vì cho hàm tệ nhất ẩn nấp đâu đó trong lớp giả thuyết.

<!--en:e0b68a2d-->
### Sai phân bị chặn và hàm Lipschitz

<!--en:f1d9fa26-->
Phương pháp Chernoff trong :numref:`sec_mdl-concentration-generalization` dựa vào cấu trúc tổng của các số hạng độc lập. Nhiều đại lượng ta quan tâm – chẳng hạn khoảng cách lớn nhất giữa rủi ro thật và rủi ro thực nghiệm trên toàn bộ lớp mô hình – phụ thuộc vào các đầu vào độc lập nhưng không mang dạng tổng đơn giản. *Bất đẳng thức McDiarmid* tổng quát hóa cận Hoeffding cho những hàm như vậy: chỉ cần thay điều kiện "mỗi số hạng nằm trong một đoạn có độ dài $c_i$" bằng "thay đổi riêng đầu vào thứ $i$ làm hàm dịch chuyển tối đa $c_i$", thì đúng cùng cận đuôi $e^{-2t^2/\sum_i c_i^2}$ vẫn còn hiệu lực, được chứng minh bằng cách thay tích các hàm sinh mômen bằng một martingale.

<!--en:616e9323-->
Các vector Gauss còn hưởng một tính chất gọn đẹp hơn nữa: với vector Gauss chuẩn tắc trong số chiều $d$ bất kỳ, mọi hàm liên tục $L$-Lipschitz ký hiệu $f$ đều thỏa mãn $P(|f - \mathbb{E}f| \ge t) \le 2e^{-t^2/(2L^2)}$. Vì chuẩn Euclid là hàm $1$-Lipschitz nên dao động của nó quanh lớp vỏ cầu mỏng luôn giữ ở cỡ $1$ bất kể $d$ tăng lớn đến đâu. :citet:`Boucheron.Lugosi.Massart.2013` trình bày toàn diện cả hai kết quả cùng bộ công cụ toán học đứng đằng sau.

<!--en:9780de59-->
### Chiều VC và số phủ

<!--en:30ae3ef8-->
Trong :numref:`sec_mdl-generalization-bounds`, ta kiểm soát các lớp giả thuyết vô hạn thông qua độ phức tạp Rademacher. Hướng tiếp cận cổ điển thay thế bằng cách đếm xem một lớp mô hình tạo ra được bao nhiêu cách gán nhãn phân biệt trên một tập điểm hữu hạn. Giả sử một họ bộ phân loại nhị phân không thể hiện thực hóa trọn bộ $2^{d+1}$ cách gán nhãn trên bất kỳ tập $d+1$ điểm nào (chẳng hạn các nửa không gian tuyến tính trong $\mathbb{R}^m$ có $d = m + 1$). Bổ đề Sauer khi đó bảo đảm rằng lớp này tạo ra tối đa $(en/d)^d$ cách gán nhãn trên mọi tập $n \ge d$ điểm, và áp dụng cận hợp trên các cách gán nhãn đó dẫn tới khoảng cách khái quát cỡ $\sqrt{d \log n / n}$ – lập luận trứ danh của :citet:`Vapnik.Chervonenkis.1971`. Đối với các lớp hàm nhận giá trị thực, người ta thay bằng việc phủ lớp hàm ở từng độ phân giải $\epsilon$ bởi hữu hạn phần tử đại diện; kỹ thuật mang tên *xích hóa* (chaining) cộng dồn qua các thang phân giải và gọt bỏ được thừa số phụ $\log n$ :cite:`Vershynin.2018`.

<!--en:5a925ffc-->
### Cận PAC-Bayes

<!--en:f21e276c-->
Mọi cận trong :numref:`sec_mdl-generalization-bounds` đều phòng thủ trước hàm xấu nhất trong một lớp giả thuyết cố định từ trước khi quan sát dữ liệu. Một cận *PAC-Bayes* đổi góc nhìn: nó đánh giá một phân phối hậu nghiệm $Q$ trên các hàm được chọn *sau khi* quan sát dữ liệu, đo so với một phân phối tiên nghiệm $P$ ấn định từ trước. Số hạng độ phức tạp của lớp hàm khi đó được thay bằng $D_{\textrm{KL}}(Q\|P)/n$ nằm dưới dấu căn bậc hai :cite:`McAllester.1999`. Ngay cả khi toàn bộ lớp giả thuyết khổng lồ, một phân phối hậu nghiệm nằm gần phân phối tiên nghiệm cũng chỉ phải chịu lượng phạt độ phức tạp nhỏ. Phát triển ý tưởng này, :citet:`Dziugaite.Roy.2017` tối ưu hóa một phân phối hậu nghiệm Gauss quanh bộ trọng số do SGD tìm được và thu được các cận khái quát không tầm thường trên bài toán MNIST nhị phân cho những mạng ngẫu nhiên có số tham số lớn hơn số mẫu huấn luyện rất nhiều.

<!--en:ac75992d-->
### Tính ổn định thuật toán

<!--en:418d2157-->
Thí nghiệm nhãn ngẫu nhiên (:numref:`subsec_random_labels`) cho thấy rõ rằng lớp hàm mà mạng nơ-ron *có khả năng* biểu diễn rộng lớn hơn gấp bội so với tập con mà SGD thực sự ghé qua trên dữ liệu thật. *Tính ổn định thuật toán* (algorithmic stability) chặn trực tiếp thuật toán học thay vì chặn lớp giả thuyết. Nếu việc tráo đổi một mẫu huấn luyện đơn lẻ bất kỳ chỉ làm dịch chuyển mất mát của mô hình học được trên mọi điểm kiểm tra tối đa một lượng $\beta$, thì kỳ vọng khoảng cách khái quát cũng có cỡ $\beta$, và bất đẳng thức McDiarmid nâng kỳ vọng đó lên thành cận xác suất cao :cite:`Bousquet.Elisseeff.2002`. Với các hàm mất mát lồi trơn và Lipschitz, SGD ổn định với $\beta$ tỷ lệ thuận với tổng các cỡ bước chia cho $n$, mang lại đảm bảo chặt hơn khi quá trình huấn luyện đi ít bước hơn hoặc dùng cỡ bước nhỏ hơn :cite:`Hardt.Recht.Singer.2016`.

<!--en:c6669a52-->
## Bộ phân loại xây dựng từ số đếm

<!--en:73a72916-->
Ta khép lại mục này bằng hai hướng phát triển tiếp nối :numref:`sec_mdl-naive_bayes`: hiệu chỉnh lại các xác suất lệch chuẩn khi một tham số nhiệt độ duy nhất là chưa đủ, và dùng bộ phân loại sinh để học từ dữ liệu không nhãn – điều mà lối khớp phân biệt thuần túy không làm trực tiếp được.

<!--en:2a6d198f-->
### Hiệu chuẩn vượt quá một tham số nhiệt độ

<!--en:32a74feb-->
Co giãn nhiệt độ (bài tập :exref:`ex_mdl-naive-bayes-temperature-scaling`) hoạt động tốt khi điểm số của bộ phân loại đã chuẩn xác sai khác một hệ số nhân duy nhất. Khi sự méo lệch phức tạp hơn, những ánh xạ giàu biểu diễn hơn sẽ giúp ích. *Co giãn Platt* (Platt scaling) khớp cả hệ số góc lẫn độ dịch bên trong đường cong logistic ánh xạ điểm số nhị phân sang xác suất :cite:`Platt.1999`, trong khi hồi quy đẳng điệu khớp bất kỳ hàm không giảm nào; :citet:`Zadrozny.Elkan.2002` đã áp dụng hồi quy đẳng điệu để hiệu chuẩn Bayes ngây thơ và nhiều bộ phân loại khác. Sự đánh đổi ở đây rất quen thuộc: bộ hiệu chuẩn càng linh hoạt càng đòi hỏi nhiều dữ liệu tách riêng để tránh quá khớp, và với các mạng sâu hiện đại thì một nhiệt độ duy nhất thường đã cho hiệu quả ngang ngửa :cite:`Guo.Pleiss.Sun.Weinberger.2017`.

<!--en:894a7b15-->
### Bayes ngây thơ bán giám sát

<!--en:a0547d40-->
Trong nhiều bài toán thực tế, mẫu có nhãn rất đắt đỏ trong khi đầu vào không nhãn lại dồi dào. Vì Bayes ngây thơ mô hình hóa cách mỗi lớp sinh ra các đặc trưng của nó, một mẫu không nhãn ăn khớp tự nhiên vào hàm hợp lý bằng cách xem nhãn bị khuyết của nó là biến tiềm ẩn. Thuật toán EM của :numref:`sec_mdl-latent-em-elbo` khi đó luân phiên giữa việc tính xác suất hậu nghiệm lớp cho các mẫu không nhãn và cập nhật số đếm từ vựng hoặc điểm ảnh bằng cách dùng chính các xác suất hậu nghiệm đó làm nhãn phân số. :citet:`Nigam.McCallum.Thrun.ea.2000` đã chứng minh mức tăng độ chính xác đáng kể trong phân loại văn bản khi chỉ có một nắm nhỏ tài liệu được gán nhãn, đồng thời cũng cảnh báo rằng dữ liệu không nhãn có thể phản tác dụng khi mô hình sinh khớp kém với cấu trúc dữ liệu thật.

<!--en:35e6f3e0-->
## Tài liệu chung về xác suất và thống kê

<!--en:f3e47eb0-->
**Sách**

<!--en:ea6b0504-->
- [Introduction to Probability – Blitzstein & Hwang](https://probabilitybook.net/): cuốn nhập môn cuốn hút về biến ngẫu nhiên, kỳ vọng, xác suất có điều kiện và các phân phối có tên trong :numref:`sec_mdl-random_variables` cùng :numref:`sec_mdl-distributions`; bản PDF miễn phí đi kèm học phần Stat 110 của Đại học Harvard.

<!--en:9d567148-->
- [Mathematics for Machine Learning – Deisenroth, Faisal & Ong](https://mml-book.github.io/): Chương 6 cung cấp phần ôn tập khép kín về xác suất và các phân phối, bao gồm họ phân phối mũ của :numref:`sec_mdl-exponential-family`.

<!--en:17001375-->
- [All of Statistics – Wasserman](https://www.stat.cmu.edu/~larry/all-of-statistics/): trình bày cô đọng, thân thiện với người làm khoa học máy tính về ước lượng, kiểm định, khoảng tin cậy và bootstrap, bao quát :numref:`sec_mdl-statistics` cùng :numref:`sec_mdl-maximum_likelihood`; trang web đi kèm có danh mục đính chính, mã nguồn và tập dữ liệu.

<!--en:44e50319-->
- [Computer Age Statistical Inference – Efron & Hastie](https://hastie.su.domains/CASI/): khảo sát bootstrap, kiểm định quy mô lớn và mối quan hệ giữa suy luận tần suất với suy luận Bayes, bổ trợ cho :numref:`sec_mdl-statistics`.

<!--en:88cd4628-->
- [Pattern Recognition and Machine Learning – Bishop](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/): bao quát họ phân phối mũ, mô hình hỗn hợp cùng EM (:numref:`sec_mdl-latent-em-elbo`), cũng như xấp xỉ Laplace và xấp xỉ biến phân trong :numref:`sec_mdl-bayesian-computation`; Microsoft Research cung cấp bản PDF miễn phí.

<!--en:6e73de1a-->
- [Probabilistic Machine Learning: An Introduction – Murphy](https://probml.github.io/pml-book/book1.html): phát triển học máy xuyên suốt qua lăng kính xác suất và lý thuyết quyết định, gồm ước lượng MAP (:numref:`sec_mdl-maximum_likelihood`) và các bộ phân loại sinh (:numref:`sec_mdl-naive_bayes`), kèm bản thảo miễn phí và các notebook chạy được ngay.

<!--en:e2cdd7ce-->
- [Information Theory, Inference, and Learning Algorithms – MacKay](https://www.inference.org.uk/itila/book.html): đan kết suy luận thống kê với lý thuyết thông tin; các chương về phương pháp Laplace, phương pháp Monte Carlo và suy luận biến phân đồng hành sát với :numref:`sec_mdl-bayesian-computation`.

<!--en:f053e7e6-->
- [Bayesian Data Analysis – Gelman et al.](https://sites.stat.columbia.edu/gelman/book/): trình bày sâu về phân phối tiên nghiệm, hậu nghiệm, Monte Carlo chuỗi Markov cùng các chẩn đoán hội tụ và quy trình thực hành Bayes cho :numref:`sec_mdl-bayesian-computation`; ấn bản thứ ba có bản PDF miễn phí.

<!--en:69719ecd-->
- [High-Dimensional Probability – Vershynin](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html): xây dựng các bất đẳng thức tập trung, biến ngẫu nhiên dưới Gauss và hình học nhiều chiều, mở rộng :numref:`sec_mdl-concentration-generalization`.

<!--en:62bd0c45-->
- [Understanding Machine Learning: From Theory to Algorithms – Shalev-Shwartz & Ben-David](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/): thiết lập hội tụ đều, độ phức tạp Rademacher và các cận lề như trong :numref:`sec_mdl-generalization-bounds`; các tác giả cung cấp bản PDF miễn phí.

<!--en:51311a3d-->
**Khóa học và bài giảng video**

<!--en:92bc4104-->
- [Statistics 110: Probability – Harvard (Blitzstein)](https://stat110.hsites.harvard.edu/): cung cấp video bài giảng, bộ bài tập và hơn 250 bài luyện tập kèm lời giải cho :numref:`sec_mdl-random_variables` và :numref:`sec_mdl-distributions`.

<!--en:7a737a10-->
- [Stat 110 lecture videos – YouTube](https://stat110.hsites.harvard.edu/youtube): trọn bộ chuỗi bài giảng về xác suất, phân phối và xác suất có điều kiện.

<!--en:613e8301-->
**Tài liệu hướng dẫn và ghi chú bài giảng**

<!--en:ea2da4c6-->
- [Probability Theory Review – Stanford CS229 (Maleki & Do)](https://cs229.stanford.edu/section/cs229-prob.pdf): ôn tập biến ngẫu nhiên, kỳ vọng, phương sai, phân phối Gauss và xác suất nhiều biến cho học máy, là tài liệu đồng hành ngắn gọn cho :numref:`sec_mdl-random_variables`.

<!--en:30918443-->
[Thảo luận](https://d2l.discourse.group/t/36864)
