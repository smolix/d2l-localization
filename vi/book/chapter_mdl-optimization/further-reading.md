<!--en:7902ddfd-->
# Đọc thêm

<!--en:02430e52-->
Mục này mở rộng ra ngoài phạm vi chương, và không phải mọi chủ đề trong đây đều cấp thiết như nhau. Năm chủ đề gắn trực tiếp với huấn luyện mạng nơ-ron nên được đặt lên đầu dưới từng nhóm tương ứng: ngưỡng rìa ổn định, lấy trung bình điểm lặp, nội suy dữ liệu, ma trận Fisher và các phương pháp điểm yên ngựa. Những chủ đề còn lại đến từ tối ưu hóa cổ điển và giải tích số, theo sau là giáo trình tổng quát, khóa học và các bài tổng quan; :numref:`sec_optimization-further-reading` điểm qua khía cạnh thực hành của huấn luyện. Không có nội dung nào khác trong sách phụ thuộc vào mục này, nên bạn có thể chọn đọc tùy theo nhu cầu.

<!--en:7edc1d9b-->
## Các phương pháp gradient

<!--en:192ccab0-->
### Tự ổn định tại rìa ổn định

<!--en:15ea91fa-->
Khi huấn luyện mạng nơ-ron bằng hạ gradient toàn batch, một hiện tượng đáng ngạc nhiên xảy ra: độ sắc nhọn của hàm mất mát (trị riêng lớn nhất của ma trận Hesse) leo dần lên tới giới hạn ổn định $2/\eta$ rồi dao động ngay quanh ngưỡng đó thay vì phân kỳ :cite:`Cohen.Kaur.Li.ea.2021`. Mô hình bậc hai trong :numref:`subsec_mdl-edge-of-stability` giải thích được nửa đầu hiện tượng này khi chỉ ra vì sao mode riêng hàng đầu tăng vọt ngay khi độ sắc nhọn vượt qua $2/\eta$, nhưng một mô hình bậc hai thuần túy lại dự đoán sự phân kỳ không chặn và không giải thích được lực nào kéo độ sắc nhọn hạ trở lại. :citet:`Damian.Nichani.Lee.2023` giải quyết nghịch lý này chỉ bằng cách giữ thêm đúng một bậc nữa trong khai triển Taylor: số hạng bậc ba dọc theo vector riêng hàng đầu. Một khi dao động hình thành dọc theo phương đó, tương tác bậc ba này đẩy điểm lặp đi ngược chiều với gradient của chính độ sắc nhọn. Nhờ vậy độ sắc nhọn giảm xuống dưới $2/\eta$, làm dao động tắt dần cho tới khi chu kỳ lặp lại. Nếu không có số hạng bậc ba, dao động sẽ cứ thế phình lên không kiểm soát.

<!--en:949ee687-->
### Đa thức tối ưu và gradient liên hợp

<!--en:17086891-->
Xét bài toán cực tiểu hóa hàm bậc hai $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ có các trị riêng nằm trong $[\mu, L]$ và điểm cực tiểu tại $\mathbf{0}$. Mọi phương pháp bậc nhất mà bước thứ $k$ luôn nằm trong bao tuyến tính của các gradient đã quan sát đều tạo ra điểm lặp có dạng $\mathbf{x}_k = p_k(\mathbf{A})\mathbf{x}_0$, trong đó $p_k$ là đa thức bậc tối đa $k$ thỏa mãn $p_k(0) = 1$. Nhìn theo cách này, thiết kế một phương pháp gradient nhanh trên hàm bậc hai tương đương với việc chọn một đa thức có độ lớn càng nhỏ càng tốt trên toàn đoạn $[\mu, L]$. Đa thức đạt giá trị cực đại nhỏ nhất trên cả đoạn là đa thức Chebyshev đã đổi thang, có giá trị đỉnh bằng $2\rho^k/(1 + \rho^{2k}) \approx 2\rho^k$ với đúng cùng hệ số co $\rho = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ từng xuất hiện ở phương pháp quả cầu nặng (:numref:`subsec_mdl-momentum-acceleration`). Khi số chiều $d$ lớn hơn nhiều so với $k$, các trị riêng có thể trải kín toàn đoạn, nên không phương pháp nào trong họ này vượt qua được tốc độ trường hợp xấu nhất đó. Trong thực tế, phương pháp gradient liên hợp còn làm tốt hơn nữa: ở mỗi bước, nó tự động tìm ra đa thức cực tiểu hóa $f$ cho *chính* ma trận $\mathbf{A}$ thực tế và điểm xuất phát $\mathbf{x}_0$ mà không hề cần biết $\mu$ hay $L$, đồng thời trong số học chính xác nó kết thúc sau tối đa $d$ bước. :citet:`Nocedal.Wright.2006` (chương 5) trình bày chi tiết cả phương pháp tiêu chuẩn lẫn biến thể có tiền điều kiện.

<!--en:35b51398-->
### Chứng nhận tốc độ hội tụ bằng quy hoạch nửa xác định

<!--en:085b6ec1-->
Chứng minh các tốc độ hội tụ chặt bằng tính toán tay nổi tiếng là tinh tế. Chứng minh bằng tay của chúng ta trong :numref:`subsec_mdl-convergence-rates` cho hệ số co mỗi bước là $1 - \mu/L$, trong khi mục đó đã trích dẫn hệ số chính xác $(1 - \mu/L)^2$, giúp giảm một nửa số bước lặp cần thiết. Cận chặt hơn ấy đến từ một kỹ thuật mang tên *ước lượng hiệu năng*. Thay vì mò mẫm biến đổi đại số khéo léo bằng tay, :citet:`Drori.Teboulle.2014` biểu diễn hiệu năng trường hợp xấu nhất của một thuật toán trên mọi hàm lồi $L$-trơn thành một bài toán tối ưu trên ma trận Gram (bảng toàn bộ các tích vô hướng từng đôi) của các điểm lặp và gradient. Việc chặn bài toán đó dẫn tới một bài toán quy hoạch nửa xác định cỡ nhỏ mà nghiệm đối ngẫu của nó tạo ra trực tiếp một chứng minh con người có thể kiểm tra được. :citet:`Taylor.Hendrickx.Glineur.2018` thu được hệ số bình phương theo đúng con đường này. Nhìn từ góc độ lý thuyết điều khiển, :citet:`Lessard.Recht.Packard.2016` xem gradient như một khâu phi tuyến chưa biết nằm trong hệ động lực tuyến tính chỉ bị ràng buộc bởi $\mu$ và $L$, qua đó chứng nhận tốc độ hội tụ bằng một bài toán quy hoạch nửa xác định có kích thước cố định bất kể số bước lặp. Đáng chú ý là cùng bộ công cụ ấy còn tìm ra cả phản ví dụ: chính nhờ nó mà các tác giả phát hiện ra hàm số khiến phương pháp quả cầu nặng không hội tụ (:numref:`subsec_mdl-momentum-acceleration`).

<!--en:eaaf3ff2-->
## Các phương pháp ngẫu nhiên và thích nghi

<!--en:3b625f59-->
### Lấy trung bình điểm lặp với cỡ bước hằng

<!--en:34a54772-->
Như đã thấy trong :numref:`subsec_mdl-stochastic-gradients`, SGD cỡ bước hằng dừng lại ở một sàn nhiễu tỷ lệ thuận với cỡ bước $\eta$. Giảm dần $\eta$ theo thời gian giúp xóa bỏ sàn nhiễu đó, nhưng đồng thời làm chậm tiến độ ở giai đoạn muộn và khiến lịch giảm rất nhạy với việc tinh chỉnh. Lấy trung bình các điểm lặp mở ra một lối thoát gọn gàng hơn: từng điểm lặp riêng lẻ vẫn nảy quanh điểm cực tiểu, trong khi trung bình tích lũy của chúng triệt tiêu nhiễu có kỳ vọng bằng không. :citet:`Polyak.Juditsky.1992` chứng minh rằng lấy trung bình các điểm lặp thu được với cỡ bước giảm chậm hơn $1/k$ sẽ đạt ma trận hiệp phương sai tối ưu tiệm cận. Đối với bài toán bình phương tối thiểu, :citet:`Bach.Moulines.2013` còn tiến xa hơn một bước khi chỉ ra rằng cỡ bước *hằng* đã là đủ: điểm lặp trung bình đạt sai số bậc $1/n$ sau $n$ mẫu dữ liệu, ngay cả khi không có tính lồi mạnh.

<!--en:d7549745-->
### Chế độ nội suy

<!--en:1535d3a4-->
Tối ưu hóa ngẫu nhiên cổ điển giả định rằng tại điểm tối ưu, từng mẫu huấn luyện riêng lẻ vẫn kéo bộ tham số theo những hướng xung đột nhau, tạo nên sàn nhiễu không thể tránh khỏi. Các mạng nơ-ron quá tham số hiện đại thường vận hành trong một chế độ rất khác: khi mô hình khớp chính xác mọi mẫu huấn luyện, toàn bộ gradient trên từng mẫu đều triệt tiêu tại điểm cực tiểu. Sàn nhiễu khi đó biến mất, và trên hàm mất mát lồi mạnh, SGD cỡ bước hằng hội tụ tuyến tính mà không cần bất kỳ kỹ thuật giảm phương sai nào (:numref:`sec_mdl-variance-reduction`). :citet:`Ma.Bassily.Belkin.2018` phân tích chế độ nội suy này cho bài toán bình phương tối thiểu và xác định kích thước batch tới hạn mà vượt qua đó việc tăng kích thước minibatch không còn giúp tăng tốc huấn luyện; thú vị là ngưỡng này do tỷ số giữa độ cong từng mẫu và độ cong toàn batch quyết định chứ không phụ thuộc vào nhiễu gradient. Dưới một *điều kiện tăng trưởng mạnh* có liên quan, khi phương sai gradient co lại tỷ lệ thuận với bình phương chuẩn của gradient toàn phần, SGD thậm chí còn có thể được tăng tốc để đạt tốc độ ngang với động lượng :cite:`Vaswani.Bach.Schmidt.2019`.

<!--en:dda69add-->
### Ma trận Fisher và ma trận Gauss–Newton

<!--en:a1e581a9-->
Các xấp xỉ bậc hai như K-FAC (:numref:`subsec_mdl-preconditioning-ladder`) hướng tới xấp xỉ ma trận thông tin Fisher $\mathbf{F} = \mathbb{E}[\nabla\log p\,\nabla\log p^\top]$, trong đó kỳ vọng rút nhãn từ chính phân phối dự đoán của mô hình :cite:`Amari.1998,Martens.Grosse.2015`. Với các hàm mất mát tiêu chuẩn như entropy chéo softmax và sai số bình phương, $\mathbf{F}$ trùng với ma trận Gauss–Newton $\mathbf{J}^\top\mathbf{H}_{\mathrm{out}}\mathbf{J}$, trong đó $\mathbf{H}_{\mathrm{out}}$ là ma trận Hesse của hàm mất mát theo đầu ra của mạng. Tổng quát hơn, đồng nhất thức này đúng bất cứ khi nào đầu ra của mạng tham số hóa tham số tự nhiên của một hàm hợp lý thuộc họ mũ (:numref:`sec_mdl-exponential-family`). Một sai lầm phổ biến trong thực hành là thay bằng ma trận Fisher *thực nghiệm*, vốn lấy trung bình cùng tích ngoài đó trên nhãn thực của tập dữ liệu thay vì lấy mẫu từ mô hình. Đại lượng này tính rẻ hơn và thường được gắn nhãn "Fisher" trong nhiều thư viện mã nguồn, nhưng nhìn chung nó không bằng ma trận Fisher thực mà cũng chẳng bằng ma trận Gauss–Newton :cite:`Martens.2020`.

<!--en:afea960d-->
### Hạ gương

<!--en:e4c6580f-->
Dưới góc nhìn metric của AdaGrad (:numref:`subsec_mdl-per-coordinate`), độ dài bước được đo bằng chuẩn Euclid bậc hai. Hình học ấy phù hợp với các không gian không ràng buộc như $\mathbb{R}^d$, nơi mọi phương trông giống nhau, nhưng lại bất tiện trên đơn hình xác suất, nơi các tọa độ phải luôn không âm và có tổng bằng một nên các quy tắc cập nhật nhân tự nhiên hơn nhiều. Phương pháp hạ gương điều chỉnh hình học của hạ gradient bằng cách thay khoảng cách bình phương $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ trong dạng cận kề của bước gradient bằng phân kỳ Bregman $D_\phi(\mathbf{x}, \mathbf{y}) = \phi(\mathbf{x}) - \phi(\mathbf{y}) - \nabla\phi(\mathbf{y})^\top(\mathbf{x} - \mathbf{y})$ :cite:`Nemirovski.Yudin.1983,Beck.Teboulle.2003`. Chọn $\phi$ là âm entropy sẽ biến phép cập nhật thành quy tắc gradient mũ hóa $x_i \leftarrow x_i e^{-\eta g_i} / \sum_j x_j e^{-\eta g_j}$. Khi các gradient bị chặn theo từng tọa độ, lựa chọn này cải thiện mức hối tiếc định nghĩa trong :numref:`subsec_mdl-per-coordinate` trên đơn hình $d$ chiều từ tốc độ tăng $\sqrt{d}$ của hạ gradient có chiếu xuống mức êm dịu hơn nhiều là $\sqrt{\log d}$.

<!--en:6cf784ca-->
## Ràng buộc và đối ngẫu

<!--en:ee84a291-->
### Các phương pháp điểm yên ngựa

<!--en:4952e533-->
Các điểm yên ngựa mà ta đã gặp trong đối ngẫu Lagrange (:numref:`subsec_mdl-strong-duality`) cũng xuất hiện trực tiếp như trạng thái cân bằng của các trò chơi hai người, bao gồm huấn luyện GAN (:numref:`sec_basic_gan`). Đáng tiếc là chiến lược ngây thơ thực hiện đồng thời hạ gradient cho một người chơi và leo đồi gradient cho người chơi kia hoạt động rất tệ: ngay trên trò chơi song tuyến tính đơn giản $xy$, quỹ đạo xoáy trôn ốc rời xa điểm yên ngựa với mọi cỡ bước dương (bài tập :exref:`ex_mdl-lagrangian-duality-descent-ascent`). Phương pháp ngoại gradient phá vỡ vòng xoáy này bằng cách nhìn trước một bước: nó đi một bước thử, tính gradient tại điểm nhìn trước đó, rồi áp dụng gradient ấy xuất phát từ điểm lặp gốc. Trên các bài toán lồi–lõm có gradient liên tục Lipschitz, điểm lặp trung bình của nó hội tụ với tốc độ $O(1/k)$ :cite:`Nemirovski.2004`. Các phương pháp lạc quan đạt hiệu quả ổn định hóa tương tự chỉ với một nửa chi phí tính gradient nhờ tái sử dụng gradient của bước trước làm xấp xỉ rẻ cho gradient bước thử, một ý tưởng được :citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018` áp dụng thành công để ổn định huấn luyện GAN.

<!--en:abb5d03e-->
### Các lớp bài toán và phương pháp điểm trong

<!--en:f31a59a4-->
Các bài toán đối ngẫu mà ta giải tay trong :numref:`subsec_mdl-worked-duals` là những bài toán quy hoạch toàn phương, nằm trong hệ phân cấp lồng nhau tiêu chuẩn của các lớp tối ưu lồi: quy hoạch tuyến tính, quy hoạch toàn phương, quy hoạch nón bậc hai và quy hoạch nửa xác định. Các phương pháp điểm trong hiện đại giải toàn bộ những lớp bài toán này tới độ chính xác cao trong thời gian đa thức. Thay vì xử lý trực tiếp các bất đẳng thức $g_i(\mathbf{x}) \le 0$, chúng cộng thêm hàm rào logarit trơn $-\tfrac1s\sum_i \log(-g_i(\mathbf{x}))$ vào hàm mục tiêu và lần theo các điểm cực tiểu không ràng buộc khi $s$ tăng lên, vạch ra *đường trung tâm* tiến dần tới biên. Tại mỗi điểm dọc theo đường này, các đại lượng $-1/(s\,g_i(\mathbf{x}))$ tự động tạo thành bộ nhân tử chấp nhận được đối ngẫu, chứng nhận khoảng cách đối ngẫu bằng $m/s$ cho $m$ ràng buộc. Qua đó ta thu được phiên bản tự động hóa của các chứng chỉ tối ưu từng xây dựng bằng tay trong :numref:`sec_mdl-lagrangian-duality` :cite:`Boyd.Vandenberghe.2004,Nesterov.2018`.

<!--en:26a2b22f-->
### Tách toán tử và ADMM

<!--en:e35817f6-->
Các bước gradient cận kề trong :numref:`subsec_mdl-proximal-operators` xử lý tổng của một hàm mất mát trơn với một số hạng phạt không trơn đơn giản. Tuy nhiên nhiều bài toán có cấu trúc lại mang dạng hợp thành $\min_{\mathbf{x}} f(\mathbf{x}) + h(\mathbf{A}\mathbf{x})$, trong đó cả hai số hạng đều lồi và có thể không trơn; đối ngẫu Fenchel của nó là $\max_{\mathbf{y}} -f^*(-\mathbf{A}^\top\mathbf{y}) - h^*(\mathbf{y})$ :cite:`Rockafellar.1970`. Để tách rời hai số hạng sao cho có thể xử lý riêng từng phần, ta đưa vào biến phụ $\mathbf{z} = \mathbf{A}\mathbf{x}$ và cộng thêm số hạng phạt bậc hai $\tfrac{\tau}{2}\|\mathbf{A}\mathbf{x} - \mathbf{z}\|^2$ vào hàm Lagrange. Thực hiện cực tiểu hóa luân phiên theo $\mathbf{x}$, tiếp đến theo $\mathbf{z}$ (quy về một bước cận kề trên $h$), và cuối cùng thực hiện một bước leo đồi đối ngẫu trên $\mathbf{y}$ sẽ cho phương pháp nhân tử luân phiên hướng (ADMM), hội tụ với mọi $\tau > 0$. :citet:`Boyd.Parikh.Chu.ea.2011` chỉ ra cách phép tách này phân tán tự nhiên các bài toán tối ưu quy mô lớn trên nhiều máy tính, còn :citet:`Parikh.Boyd.2014` cung cấp danh mục tiện dụng các toán tử cận kề dạng đóng cho những bộ điều chuẩn và ràng buộc thường gặp.

<!--en:a5d96aa1-->
### Phương pháp Frank–Wolfe

<!--en:023bffd4-->
Hạ gradient có chiếu đòi hỏi phải chiếu lên tập ràng buộc ở mỗi bước lặp. Phép chiếu rất nhẹ nhàng trên hình hộp hay hình cầu $\ell_2$, nhưng trên hình cầu chuẩn hạt nhân (tập các ma trận có tổng giá trị suy biến không vượt quá một cận cho trước), chỉ một phép chiếu đã tiêu tốn trọn một phân tích SVD đầy đủ. Phương pháp Frank–Wolfe :cite:`Frank.Wolfe.1956` tránh hoàn toàn phép chiếu bằng cách cực tiểu hóa xấp xỉ tuyến tính của hàm mục tiêu trên tập ràng buộc: nó tìm $\mathbf{s}_k = \operatorname{argmin}_{\mathbf{s} \in C} \nabla f(\mathbf{x}_k)^\top\mathbf{s}$ rồi lấy tổ hợp lồi $\mathbf{x}_{k+1} = (1 - \gamma_k)\mathbf{x}_k + \gamma_k\mathbf{s}_k$ với cỡ bước $\gamma_k = 2/(k + 2)$. Trên hình cầu chuẩn hạt nhân, bài toán con tuyến tính này chỉ cần cặp vector suy biến hàng đầu của gradient, còn trên đơn hình xác suất nó rút gọn về việc tìm tọa độ nhỏ nhất duy nhất. Phương pháp hội tụ với tốc độ $O(LD^2/k)$ trên tập có đường kính $D$, và kèm theo một lợi ích nữa là đại lượng $\nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{s}_k)$ cung cấp ngay cận trên cho $f(\mathbf{x}_k) - f^\star$ ở mọi bước mà không tốn thêm phép tính nào :cite:`Jaggi.2013`.

<!--en:a567f2b2-->
## Số dấu phẩy động

<!--en:ae19a077-->
### Phân tích xác suất cho sai số làm tròn

<!--en:0c9c491c-->
Các cận cộng tổng trong trường hợp xấu nhất ở :numref:`subsec_mdl-catastrophic-cancellation` tăng tuyến tính theo $nu$ khi cộng nối tiếp $n$ số hạng, thế nhưng sai số làm tròn đo được trong thực tế thường nhỏ hơn nhiều. Lý do là phân tích trường hợp xấu nhất giả định mọi sai số làm tròn đơn lẻ đều đẩy theo cùng một hướng bất lợi. Thay vào đó, :citet:`Higham.Mary.2019` mô hình hóa các sai số làm tròn cá thể như những biến ngẫu nhiên độc lập có kỳ vọng bằng không và chứng minh các cận cỡ $\sqrt{n}\,u$ đúng với xác suất cao, khớp với hiện tượng tự triệt tiêu kiểu bước đi ngẫu nhiên thường thấy trong thực nghiệm. Quan trọng không kém, phân tích của họ làm rõ khi nào hành vi lạc quan $\sqrt{n}\,u$ bị phá vỡ: bất cứ khi nào các sai số làm tròn tương quan mạnh với nhau, giống như phép cộng $10^7$ bản sao của $0.1$ trong tiểu mục đó, nơi những chuỗi dài phép cộng liên tiếp đều làm tròn về cùng một phía.

<!--en:8f03209a-->
### Hệ số tăng trưởng và tinh chỉnh lặp

<!--en:9bbef36c-->
Trong :numref:`subsec_mdl-conditioning-revisited`, chúng ta đã lưu ý rằng phân tích LU có chọn phần tử trụ từng phần ổn định ngược trong thực tế. Nói chính xác, sai số ngược của nó bị chặn bởi tích giữa một đa thức bậc thấp theo $n$ và $\rho_n u$, trong đó *hệ số tăng trưởng* $\rho_n$ đo tỷ số giữa phần tử trung gian lớn nhất sinh ra trong quá trình khử với phần tử lớn nhất của $\mathbf{A}$. Trong trường hợp xấu nhất, ma trận bệnh lý nổi tiếng của Wilkinson đẩy $\rho_n$ tăng vọt lên tới $2^{n-1}$. Tuy nhiên, với hầu như mọi ma trận gặp trong tính toán thực tế, $\rho_n$ luôn giữ ở mức vừa phải, và nếu cần một đảm bảo chắc chắn tuyệt đối, phân tích QR loại bỏ hoàn toàn hiện tượng tăng trưởng hàm mũ với chi phí số học gấp khoảng hai lần :cite:`Higham.2002,Trefethen.Bau.1997`. Để khôi phục độ chính xác cao mà không phải trả giá cho độ chính xác kép ở mọi khâu, kỹ thuật tinh chỉnh lặp độ chính xác hỗn hợp phân tích $\mathbf{A}$ thật rẻ ở fp32, tính phần dư ở fp64, rồi giải tìm lượng hiệu chỉnh bằng chính các nhân tử độ chính xác thấp đó; bài tập cuối của :numref:`sec_mdl-numerical-stability-conditioning` xác định xem $\mathbf{A}$ có thể có điều kiện xấu tới mức nào trước khi vòng lặp cơ bản này chững lại. Việc dùng các nhân tử độ chính xác thấp làm bộ tiền điều kiện bên trong GMRES, một bộ giải lặp cho hệ tuyến tính tổng quát, còn mở rộng tinh chỉnh độ chính xác hỗn hợp tới những ma trận có số điều kiện khắc nghiệt hơn rất nhiều :cite:`Carson.Higham.2018`.

<!--en:06ac78b6-->
## Tài liệu tối ưu hóa tổng quát

<!--en:f3e47eb0-->
**Sách**

<!--en:416818bc-->
- [Convex Optimization – Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/): tập lồi và hàm lồi, đối ngẫu cùng phương pháp điểm trong, có bản [PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf) miễn phí; tài liệu tham khảo chuẩn cho :numref:`sec_mdl-convexity`, :numref:`sec_mdl-constrained-optimization-duality` và :numref:`sec_mdl-lagrangian-duality`.

<!--en:3bf8eea1-->
- [Numerical Optimization – Nocedal & Wright (2nd ed., Springer)](https://doi.org/10.1007/978-0-387-40065-5): tìm kiếm theo tia, miền tin cậy, các phương pháp tựa Newton và gradient liên hợp cùng tối ưu có ràng buộc, trình bày sâu hơn :numref:`sec_mdl-gradient-based-optimization`, :numref:`sec_mdl-curvature-methods` và :numref:`sec_mdl-constrained-optimization-duality`.

<!--en:520d06d2-->
- [Lectures on Convex Optimization – Nesterov (2nd ed., Springer)](https://doi.org/10.1007/978-3-319-91578-4): các cận độ phức tạp và phương pháp bậc nhất tăng tốc, bao gồm các chứng minh tổng quát được trích dẫn trong :numref:`sec_mdl-gradient-based-optimization` và :numref:`sec_mdl-convexity`.

<!--en:27dd5000-->
- [Optimization for Data Analysis – Wright & Recht (Cambridge, 2022)](https://www.cambridge.org/core/books/optimization-for-data-analysis/C02C3708905D236AA354D1CE1739A6A2): các phương pháp gradient, tăng tốc, ngẫu nhiên và theo tọa độ cho phân tích dữ liệu, tài liệu đồng hành từ :numref:`sec_mdl-gradient-based-optimization` đến :numref:`sec_mdl-adaptive-stochastic-methods`.

<!--en:59b32a2b-->
- [Accuracy and Stability of Numerical Algorithms – Higham (2nd ed., SIAM)](https://doi.org/10.1137/1.9780898718027): phân tích sai số làm tròn, phép cộng tổng và tính điều kiện của hệ phương trình tuyến tính cùng bình phương tối thiểu (:numref:`sec_mdl-numerical-stability-conditioning`).

<!--en:83560036-->
- [Mathematics for Machine Learning – Deisenroth, Faisal & Ong](https://mml-book.github.io/): một chương miễn phí, khép kín về hạ gradient, tối ưu có ràng buộc và tính lồi.

<!--en:b3edb95b-->
**Khóa học và video bài giảng**

<!--en:f47090d9-->
- [Stanford EE364a: Convex Optimization I – Boyd](https://web.stanford.edu/class/ee364a/): slide bài giảng, bài tập về nhà và phần mềm đi kèm giáo trình Boyd và Vandenberghe, cùng [video bài giảng năm 2023](https://www.youtube.com/playlist?list=PLoROMvodv4rMJqxxviPa4AmDClvcbHi6h) (:numref:`sec_mdl-convexity`, :numref:`sec_mdl-lagrangian-duality`).

<!--en:f78d1b4d-->
- [CMU 10-725: Convex Optimization – Tibshirani](https://www.stat.cmu.edu/~ryantibs/convexopt/): slide định hướng học máy và bài ghi chi tiết về dưới gradient, phương pháp cận kề và ngẫu nhiên, đối ngẫu cùng ADMM, kèm [video bài giảng học kỳ thu 2016](https://www.youtube.com/playlist?list=PLjbUi5mgii6AVdvImLB9-Hako68p9MpIC) (:numref:`sec_mdl-stochastic-gradient-methods`, :numref:`sec_mdl-constrained-optimization-duality`, :numref:`sec_mdl-lagrangian-duality`).

<!--en:ec1d8b8a-->
**Hướng dẫn, bài ghi và tổng quan**

<!--en:acdfd421-->
- [Why Momentum Really Works – Goh (Distill)](https://distill.pub/2017/momentum/): các hình minh họa tương tác về động lượng trên hàm bậc hai lồi (:numref:`subsec_mdl-momentum-acceleration`).

<!--en:698eab79-->
- [Optimization Methods for Large-Scale Machine Learning – Bottou, Curtis & Nocedal](https://arxiv.org/abs/1606.04838): lý thuyết về các phương pháp gradient ngẫu nhiên cho học máy quy mô lớn (:numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:444c6f03-->
- [An overview of gradient descent optimization algorithms – Ruder](https://www.ruder.io/optimizing-gradient-descent/): đặt cạnh nhau động lượng, tăng tốc Nesterov, AdaGrad, RMSProp và Adam (:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:8f9c5162-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic – Goldberg](https://doi.org/10.1145/103162.103163): định dạng IEEE, làm tròn và triệt tiêu mất mát chữ số có nghĩa (:numref:`sec_mdl-numerical-stability-conditioning`).

<!--en:1370a5e9-->
- [Optimization (Chapter 5), Patterns, Predictions, and Actions – Hardt & Recht](https://mlstory.org/optimization.html): trình bày súc tích về tối ưu hóa trong học có giám sát (:numref:`sec_mdl-gradient-based-optimization`, :numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:cce82a9e-->
[Thảo luận](https://d2l.discourse.group/t/36861)
