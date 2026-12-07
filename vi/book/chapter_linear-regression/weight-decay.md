<!--en:03f9ff0c-->
# Suy giảm trọng số

<!--en:d2c240c4-->
Trong :numref:`sec_generalization_basics`, chúng ta đã kiểm soát độ phức tạp mô hình theo cách thô sơ nhất: thay đổi số lượng rời rạc các đặc trưng đa thức $k + 1$. Thế nhưng việc chọn lựa đặc trưng rời rạc sớm vấp phải bức tường giới hạn. Trong các bài toán nhiều chiều với hàng trăm hay hàng nghìn đặc trưng, có tới $2^d$ tập con đặc trưng khả dĩ; tệ hơn nữa, ta đã thấy khi một đa thức bị quá khớp, các trọng số $w_j$ của nó bùng nổ lên hàng triệu hoặc cao hơn nhằm lấy các đặc trưng gần như cộng tuyến triệt tiêu lẫn nhau.

<!--en:5617c51f-->
Để nhìn rõ bệnh lý cốt lõi này ở hình thái hai đặc trưng đơn giản nhất, hãy hình dung bài toán dự đoán nhiệt độ phòng từ hai nhiệt kế có nhiễu đặt sát cạnh nhau là $x_1$ và $x_2$, mỗi chiếc đo nhiệt độ thực cộng thêm một chút dao động nhiễu độc lập rất nhỏ. Hãy xét hai mô hình tuyến tính cùng có tổng trọng số bằng $2$:

<!--en:302b7fd5-->
- **Mô hình A** đặt $\mathbf{w} = (1, 1)^\top$, lấy trung bình hai cảm biến và cắt giảm một nửa phương sai nhiễu đo.

<!--en:64d1378c-->
- **Mô hình B** đặt $\mathbf{w} = (501, -499)^\top$. Khi hai nhiệt kế chỉ đúng bằng nhau, $501 x_1 - 499 x_2 = 2 x_1$ vẫn cho cùng giá trị trung bình, thế nhưng bất kỳ độ chênh nhỏ nào $x_1 - x_2$ giữa hai cảm biến cũng bị khuếch đại lên tới $500$ lần.

<!--en:248ab259-->
Trên một mẫu huấn luyện nhỏ nơi hiệu $x_1 - x_2$ tình cờ tương quan nhẹ với nhiễu nhãn, bình phương tối thiểu không điều chuẩn sẽ chọn $(501, -499)^\top$ chỉ để gọt bớt một mẩu rất nhỏ của lỗi huấn luyện, rồi thất bại nặng nề trên những lần đo mới. Làm sao ta giữ lại được toàn bộ $d$ đặc trưng trong mô hình mà vẫn ngăn không cho các trọng số bùng nổ dọc theo những phương xác định kém?

<!--en:62a4fbf6-->
Giải pháp kinh điển – được gọi là *hồi quy ridge* hay *điều chuẩn Tikhonov* trong thống kê :cite:`Hoerl.Kennard.1970,tikhonov1977solutions` và *suy giảm trọng số* trong học sâu – cộng trực tiếp vào hàm mất mát một lượng phạt trơn theo bình phương chuẩn Euclid $\|\mathbf{w}\|_2^2$. Trong mục này, ta xây dựng phương pháp suy giảm trọng số từ bốn góc nhìn bổ trợ nhau (tối ưu hóa có phạt, suy giảm nhân tính theo từng bước trong SGD, tiên nghiệm Gauss theo trường phái Bayes và phép co phổ dọc theo các vector riêng của $\mathbf{X}^\top\mathbf{X}$), đồng thời lập trình phương pháp này cả từ đầu lẫn súc tích trên cả bốn framework.

<!--en:25b1b282-->
## Hàm phạt theo chuẩn

<!--en:a655a4ce-->
### Hàm mất mát có phạt

<!--en:aabc9f3c-->
Thay vì giới hạn số lượng đặc trưng, ta kiểm soát dung lượng hiệu dụng của mô hình tuyến tính bằng cách phạt bình phương chuẩn $\ell_2$ của vector trọng số $\|\mathbf{w}\|_2^2 = \sum_{j=1}^d w_j^2$. Cộng số hạng phạt này vào hàm mất mát sai số bình phương trung bình $L(\mathbf{w}, b)$ kèm một *hằng số điều chuẩn* không âm $\lambda \geq 0$ cho ta hàm mục tiêu đã điều chuẩn:

<!--en:1876425b-->
Một lần nữa, thừa số $\frac{1}{2}$ giúp khử số $2$ rơi xuống khi lấy đạo hàm của $\|\mathbf{w}\|_2^2$. Hãy lưu ý ba tính chất cơ bản của :eqref:`eq_wd-objective`:

<!--en:4eb7520a-->
1. **Đánh đổi thông qua $\lambda$:** Đặt $\lambda = 0$ thu lại bài toán bình phương tối thiểu không điều chuẩn; tăng $\lambda$ sẽ đánh thuế nặng hơn lên các trọng số lớn, kéo $\mathbf{w}$ về gần $\mathbf{0}$ (và ép $\mathbf{w} \to \mathbf{0}$ khi $\lambda \to \infty$).

<!--en:ea57fc3f-->
2. **Vì sao để hệ số điều chỉnh $b$ không chịu phạt:** Hệ số điều chỉnh $b$ chỉ đơn thuần tịnh tiến mức đầu ra trung bình cho khớp với trung bình của mục tiêu $y$; việc co $b$ về không sẽ làm chệch mọi dự đoán về phía không nếu $y$ được đo theo độ Kelvin thay vì độ Celsius, mà chẳng hề làm giảm độ nhạy của mô hình trước các nhiễu loạn ở đầu vào.

<!--en:73450303-->
3. **Thang đo đặc trưng đóng vai trò quan trọng:** Vì $\sum_j w_j^2$ cộng trực tiếp bình phương các hệ số thô qua các tọa độ, chỉ cần đổi đơn vị một đặc trưng từ mét sang milimét sẽ chia trọng số $w_j$ tương ứng cho $1{,}000$ và cắt giảm đóng góp tiền phạt của nó đi $10^6$ lần. Trong thực hành, người ta luôn chuẩn hóa các đặc trưng về thang đo tương đương (kỳ vọng bằng không, phương sai đơn vị) trước khi áp dụng hàm phạt đẳng hướng $\|\mathbf{w}\|_2^2$.

<!--en:a4462d77-->
Vì sao lại phạt bình phương chuẩn $\ell_2$? Trong ví dụ hai chiếc nhiệt kế, $(1, 1)^\top$ chỉ có $\|\mathbf{w}\|_2^2 = 2$, trong khi $(501, -499)^\top$ có $\|\mathbf{w}\|_2^2 = 500{,}002$, nên chỉ một giá trị $\lambda > 0$ rất nhỏ cũng đủ ưu tiên mạnh mẽ phương án lấy trung bình hai cảm biến thay vì lấy hiệu của chúng.

<!--en:b540d608-->
### Suy giảm trọng số trong bước cập nhật gradient

<!--en:6d47223b-->
Số hạng phạt $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ làm thay đổi quy tắc cập nhật SGD theo minibatch như thế nào? Vì $\nabla_{\mathbf{w}}\left(\frac{\lambda}{2}\|\mathbf{w}\|_2^2\right) = \lambda \mathbf{w}$, bước cập nhật gradient có phạt trở thành

<!--en:64f716a8-->
Hãy nhìn vào số hạng đầu tiên ở vế phải: **trước khi thực hiện bước cập nhật gradient quen thuộc dẫn dắt bởi dữ liệu $-\eta\,\partial L / \partial \mathbf{w}$, ta nhân vector trọng số với $(1 - \eta\lambda) < 1$, co nhỏ ("làm suy giảm") nó về gần không một chút ở mỗi lần cập nhật.** Thừa số co nhân tính $(1 - \eta\lambda)$ đó chính là lý do giới thực hành học sâu gọi điều chuẩn $\ell_2$ là *suy giảm trọng số*. (Đối với SGD thuần túy, cộng $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ vào mất mát và làm suy giảm trọng số theo $(1 - \eta\lambda)$ là đồng nhất về mặt đại số; còn với các bộ tối ưu hóa thích nghi như Adam trong :numref:`chap_optimization`, việc tách riêng suy giảm trọng số nhân tính thành *AdamW* tạo ra sự khác biệt quan trọng.)

<!--en:1d00da26-->
### Hàm phạt $\ell_1$ và tính thưa

<!--en:3cd5388f-->
Chuyện gì xảy ra nếu ta thay bình phương chuẩn $\ell_2$ là $\|\mathbf{w}\|_2^2 = \sum_j w_j^2$ bằng chuẩn $\ell_1$ là $\|\mathbf{w}\|_1 = \sum_j |w_j|$, phương pháp được biết đến trong thống kê dưới tên gọi *Lasso* :cite:`Tibshirani.1996`? So sánh hình học miền ràng buộc của hai phương pháp (:numref:`fig_ridge_geometry`) hé lộ một khác biệt ấn tượng. Cực tiểu hóa mất mát dữ liệu $L(\mathbf{w})$ dưới ràng buộc $\|\mathbf{w}\|_2^2 \leq r^2$ là tìm kiếm bên trong một hình đĩa tròn trơn nhẵn (hoặc hình cầu trong $\mathbb{R}^d$), nơi các đường đồng mức elip của hàm mất mát hầu như luôn tiếp xúc với biên tại điểm mà *mọi* tọa độ $w_j$ đều nhỏ nhưng khác không. Ngược lại, cực tiểu hóa $L(\mathbf{w})$ dưới ràng buộc $\|\mathbf{w}\|_1 \leq r$ là tìm kiếm bên trong một hình thoi góc nhọn (đa diện chéo) có các đỉnh nằm ngay trên các trục tọa độ. Các đường đồng mức mất mát hình elip thường xuyên chạm vào một trong những góc nhọn đó trước tiên, ép nhiều tọa độ $w_j$ về *đúng bằng không* và thực hiện chọn lọc đặc trưng tự động (*tính thưa*).

<!--en:62e1b98b-->
![Hình học miền ràng buộc của hồi quy ridge $\ell_2$ (trái) so với hồi quy Lasso $\ell_1$ (phải). Các đường đồng mức elip của mất mát dữ liệu $L(\mathbf{w})$ nở rộng ra từ điểm cực tiểu không điều chuẩn $\hat{\mathbf{w}}$ thường tiếp xúc với đường tròn $\ell_2$ trơn ở vị trí tách khỏi các trục (giữ cả hai trọng số khác không), trong khi chúng thường chạm vào góc nhọn của hình thoi $\ell_1$ ngay trên trục tọa độ (đặt $w_2 = 0$).](../img/mdl-linreg-ridge-geometry.svg)

<!--en:90e0766f-->
### Tiên nghiệm Gauss trên các trọng số

<!--en:ff0dd985-->
Cũng giống như ước lượng hợp lý cực đại dưới nhiễu quan sát Gauss đã dẫn tới mất mát dữ liệu bình phương trong :numref:`subsec_normal_distribution_and_squared_loss`, thống kê Bayes mang lại cho suy giảm trọng số một diễn giải xác suất sáng rõ không kém. Giả sử trước khi quan sát bất kỳ dữ liệu nào, ta áp đặt một *phân phối tiên nghiệm* Gauss đẳng hướng có kỳ vọng bằng không lên các trọng số, $w_j \sim \mathcal{N}(0, \tau^2)$ độc lập nhau sao cho $p(\mathbf{w}) \propto \exp(-\|\mathbf{w}\|_2^2 / (2\tau^2))$, trong khi các nhãn tuân theo $y \mid \mathbf{x}, \mathbf{w}, b \sim \mathcal{N}(\mathbf{w}^\top\mathbf{x} + b, \sigma^2)$.

<!--en:8a07b62f-->
Theo định lý Bayes, *mật độ hậu nghiệm* $p(\mathbf{w} \mid \mathbf{X}, \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}, b)\,p(\mathbf{w})$ đạt cực đại khi ta cực tiểu hóa logarit âm của nó (ước lượng *hậu nghiệm cực đại* hay MAP):

<!--en:d0e19a01-->
Chia cả hai vế cho $n / \sigma^2$ sẽ khôi phục đúng hàm mục tiêu suy giảm trọng số :eqref:`eq_wd-objective` với $\lambda = \sigma^2 / (n\tau^2)$. Hãy để ý xem tỷ số đó hợp lý đến mức nào: niềm tin tiên nghiệm càng mạnh rằng các trọng số phải nhỏ ($\tau^2$ nhỏ hơn) hoặc quan sát càng nhiều nhiễu ($\sigma^2$ lớn hơn) thì càng đòi hỏi mức điều chuẩn $\lambda$ mạnh hơn, trong khi lúc cỡ mẫu $n \to \infty$ thì hệ số phạt $\lambda = \sigma^2 / (n\tau^2) \to 0$ bởi dữ liệu dồi dào tự khắc lên tiếng.

<!--en:d961af34-->
## Lập trình suy giảm trọng số từ đầu

<!--en:43535bbc-->
Để thấy rõ cách suy giảm trọng số giải cứu một mô hình có số lượng trọng số xấp xỉ số mẫu huấn luyện, ta hãy dựng một bài toán hồi quy tổng hợp nhiều chiều với số chiều $d = 200$ tiến gần cỡ mẫu huấn luyện $n_{\textrm{train}} = 300$. Cụ thể, ta rút đầu vào $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{200})$ và sinh nhãn từ

<!--en:57c56608-->
gồm $300$ mẫu huấn luyện (chia thành các minibatch cỡ 20) và $1{,}000$ mẫu kiểm định, sử dụng `SyntheticRegressionData` từ :numref:`sec_oo-design`. Vector trọng số thực $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top$ có thang đo từng tọa độ là $\tau = 0.1$, đi kèm mức nhiễu đáng kể: độ lệch chuẩn nhiễu $\sigma = 1$ xấp xỉ độ lớn của tín hiệu không nhiễu $\|\mathbf{w}^*\| = \sqrt{2} \approx 1.4$. Dù về mặt lý thuyết 300 mẫu đủ để xác định cả 200 trọng số, ta sẽ sớm thấy rằng rất nhiều tổ hợp tuyến tính của chúng chỉ được dữ liệu ràng buộc hết sức yếu ớt.

<!--en:72b723fe-->
Trước khi huấn luyện bất cứ thứ gì, ta hãy thiết lập hai mốc chuẩn cho mất mát kiểm định. Với các đầu vào chuẩn tắc độc lập $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ và nhiễu $\epsilon \sim \mathcal{N}(0, \sigma^2)$, mất mát kỳ vọng tại $(\mathbf{w}, b^*)$ bằng $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \frac{1}{2}\sigma^2$ (:numref:`sec_linear_scratch`). Một mô hình hằng số tầm thường phớt lờ toàn bộ 200 đầu vào và dự đoán $b^*$ ở mọi nơi do đó chịu mất mát kỳ vọng $\frac{1}{2}(\|\mathbf{w}^*\|^2 + \sigma^2) = \frac{1}{2}(2 + 1) = 1.5$, trong khi bộ tham số lý tưởng $(\mathbf{w}^*, b^*)$ đạt $\sigma^2/2 = 0.5$. Bất kỳ mô hình học được nào cũng phải nằm thấp hơn 1.5 một khoảng rõ rệt thì mới xứng đáng với 200 trọng số mà nó mang theo.

<!--en:c647d9d5-->
### Mô hình có phạt

<!--en:e4a9ef3a-->
Ta định nghĩa hàm `l2_penalty(w)` trả về $\frac{1}{2}\|\mathbf{w}\|_2^2$:

<!--en:7c914706-->
Ta kế thừa `LinearRegressionScratch` từ :numref:`sec_oo-design` (phiên bản hướng đối tượng của mô hình tự viết trong :numref:`sec_linear_scratch`). Chỉ cần sửa `training_step` sao cho nó trả về hàm mục tiêu có phạt :eqref:`eq_wd-objective` phục vụ bước lấy đạo hàm và tối ưu hóa. Điểm mấu chốt là `validation_step` vẫn tiếp tục báo cáo mất mát bình phương không phạt, đảm bảo các giá trị mất mát kiểm định ứng với những mức $\lambda$ khác nhau vẫn là thước đo độ chính xác dự báo có thể so sánh trực tiếp với nhau.

<!--en:22cdfdb8-->
### Huấn luyện khi có và không có hàm phạt

<!--en:568dc56d-->
Ta hãy viết hàm `train_scratch(lambd, data)` để huấn luyện `WeightDecayScratch` trong 50 epoch ở tốc độ học $\eta = 0.05$ (750 bước SGD) kết hợp vẽ đường cong huấn luyện và kiểm định, đồng thời trả về mô hình đã khớp, dãy mất mát kiểm định từng epoch và chuẩn trọng số học được $\|\mathbf{w}\|_2$ (để tiện đối chiếu, vector trọng số thực $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top \in \mathbb{R}^{200}$ có $\|\mathbf{w}^*\|_2 = \sqrt{200 \times 0.1^2} \approx 1.4$):

<!--en:94afbb21-->
Ta bắt đầu với `lambd = 0`, tắt hoàn toàn điều chuẩn.

<!--en:15941bf7-->
Mất mát huấn luyện lao xuống khoảng 0.2–0.3, thấp hơn nhiều so với sàn nhiễu bất khả quy 0.5 của bộ tham số thực, xác nhận rằng mô hình đang học thuộc lòng nhiễu trong 300 nhãn huấn luyện. Trong khi đó, mất mát kiểm định chạm đáy ở mức 0.8–1.0 chỉ sau hai hoặc ba epoch rồi tăng đều trở lại, thường kết thúc trong khoảng từ 1.1 đến 1.9. Sau 50 epoch, mô hình 200 trọng số này đánh mất gần hết thành quả ban đầu và thường không tốt hơn (thậm chí đôi khi tệ hơn) bộ dự đoán hằng tầm thường $b^*$ ở mức 1.5: một màn trình diễn quá khớp điển hình như trong sách giáo khoa. Vì sao mất mát kiểm định lại chạm đáy sớm đến vậy, chỉ sau 30 đến 45 bước gradient? Ta sẽ làm sáng tỏ nguyên nhân ngay khi kiểm tra xem hạ gradient học những phương nào trong không gian trọng số trước tiên.

<!--en:2098c14c-->
Tiếp theo, ta bật suy giảm trọng số lên. Thay vì mò mẫm đoán $\lambda$, ta tra công thức tiên nghiệm Gauss: với $\sigma = 1$, $n = 300$ và thang đo trọng số thực $\tau = 0.1$, ước lượng MAP chỉ định $\lambda = \sigma^2/(n\tau^2) = \frac{1}{3}$.

<!--en:3e068915-->
Giờ đây đường cong huấn luyện bám theo hàm mục tiêu có phạt và nằm an toàn phía trên 0.5: lượng phạt ngăn không cho mô hình chạy theo nhiễu trong các nhãn huấn luyện. Mất mát kiểm định ổn định quanh mức 0.75–1.05 và đi ngang phẳng lặng, thấp hơn hẳn đường cơ sở 1.5 của bộ dự đoán hằng, trong khi chuẩn trọng số co từ khoảng 2 xuống còn khoảng 1.2 – thực tế còn *ngắn hơn* cả chuẩn thực $\|\mathbf{w}^*\| \approx 1.4$. Dù các trọng số đã điều chuẩn bị co ngắn hơn độ dài thực, chúng vẫn khái quát hóa tốt hơn vượt trội so với bộ trọng số không điều chuẩn.

<!--en:346aa533-->
Ta hãy nhìn nhận thẳng thắn về thành quả thu được ở đây. So với mô hình không phạt chạy hết cả 50 epoch, suy giảm trọng số cắt giảm mất mát kiểm định đi từ một phần tư đến một nửa. Tuy nhiên, nếu so với chính mô hình không phạt đó nhưng dừng đúng tại epoch tốt nhất của nó thì mức cải thiện khá nhỏ: cả hai đều đạt khoảng 0.8–1.0. Khác biệt thực tiễn nằm ở sự ổn định. Vì suy giảm trọng số thay đổi bản thân hàm mục tiêu nên nghiệm của nó luôn duy trì chất lượng tốt dù ta có huấn luyện lâu đến đâu, trong khi lượt chạy không phạt buộc phải dừng đúng tại một điểm tối ưu chớp nhoáng mà riêng đường mất mát huấn luyện không hề hé lộ dấu hiệu nào. Để hiểu *vì sao* cả điều chuẩn lẫn dừng sớm đều hành xử như vậy, ta hãy nhìn vào bên trong vector trọng số và hỏi xem hàm phạt thực chất đã gọt bỏ những thành phần nào.

<!--en:7008eeb7-->
## Phép co dọc theo các vector riêng

<!--en:ba87bc4b-->
Vì sao việc cộng thêm $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ lại cải thiện lỗi kiểm định ngoạn mục đến thế thay vì chỉ co đều mọi trọng số xuống một cách mù quáng? Ta có thể trả lời câu hỏi này dưới dạng đóng bằng cách khảo sát nghiệm cực tiểu chính xác của hàm mục tiêu ridge trong cơ sở riêng của ma trận hiệp phương sai đặc trưng.

<!--en:89d8783c-->
### Ước lượng ridge

<!--en:b2d9375f-->
Giả sử các đặc trưng và nhãn đã được quy tâm để $b = 0$, ta viết hàm mục tiêu ridge :eqref:`eq_wd-objective` dưới dạng ma trận:

<!--en:bdbbe0c5-->
Cho gradient $\nabla_{\mathbf{w}} L_{\lambda}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) + \lambda \mathbf{w} = \mathbf{0}$ ta thu được hệ phương trình chuẩn đã điều chuẩn:

<!--en:a04b02fa-->
Hãy lưu ý hệ quả đại số tức thời: ngay cả khi $\mathbf{X}^\top\mathbf{X}$ suy biến (như luôn xảy ra bất cứ khi nào số mẫu ít hơn số đặc trưng: với $n = 20$ và $d = 200$, $\mathbf{X}^\top\mathbf{X}$ có tới 180 trị riêng bằng không, Bài tập :exref:`ex_weight-decay-more-weights`), việc cộng thêm $n\lambda\mathbf{I}$ với bất kỳ $\lambda > 0$ nào cũng dịch mọi trị riêng tăng thêm $n\lambda > 0$, biến $\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I}$ thành ma trận xác định dương ngặt và luôn khả nghịch.

<!--en:405eb427-->
### Hệ số co

<!--en:34461345-->
Để thấy cách :eqref:`eq_wd-ridge-normal` tác động dọc theo từng phương trong không gian đặc trưng, đặt $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ là ma trận mômen bậc hai mẫu (hiệp phương sai) kích thước $d \times d$ của các đặc trưng. Vì $\mathbf{S}$ đối xứng và nửa xác định dương (:numref:`sec_linear-algebra`), nó có phân rã trị riêng trực chuẩn $\mathbf{S} = \sum_{j=1}^d \mu_j \mathbf{v}_j \mathbf{v}_j^\top$ với các trị riêng $\mu_1 \geq \mu_2 \geq \cdots \geq \mu_d \geq 0$ cùng hệ vector riêng trực chuẩn $\mathbf{v}_1, \ldots, \mathbf{v}_d$. Ở đây $\mu_j = \frac{1}{n}\|\mathbf{X}\mathbf{v}_j\|_2^2$ đo phương sai thực nghiệm (độ trải rộng) của các đầu vào huấn luyện dọc theo phương $\mathbf{v}_j$.

<!--en:35373209-->
Trong cơ sở riêng này, $\mathbf{S}$ tác động lên $\mathbf{v}_j$ bằng phép nhân với $\mu_j$, còn $(\mathbf{S} + \lambda\mathbf{I})^{-1}$ tác động lên $\mathbf{v}_j$ bằng phép chia cho $\mu_j + \lambda$. Với mọi $\mu_j > 0$, đối chiếu thành phần nghiệm ridge $\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda}$ với thành phần nghiệm bình phương tối thiểu không điều chuẩn $\mathbf{v}_j^\top \hat{\mathbf{w}}_0$ cho ta

<!--en:1d54113c-->
Mỗi phương riêng $\mathbf{v}_j$ được nhân với một *hệ số co* của riêng nó (:numref:`fig_ridge_shrinkage`):

<!--en:393d6b6f-->
![Hệ số co ridge $\mu / (\mu + \lambda)$ dọc theo vector riêng ứng với trị riêng $\mu$, biểu diễn theo hằng số điều chuẩn $\lambda$ (thang log). Một phương được dữ liệu xác định tốt gần như được giữ nguyên khi $\lambda \ll \mu$ và bị co mạnh về không một khi $\lambda \gg \mu$; hệ số co bằng $\frac{1}{2}$ tại $\lambda = \mu$ (các chấm tròn). Những phương có $\mu = 0$ bị đưa hẳn về không với mọi $\lambda > 0$ (đường nét đứt).](../img/mdl-linreg-ridge-shrinkage.svg)

<!--en:e71d251e-->
Bí quyết của hồi quy ridge nằm chính tại đây: **suy giảm trọng số không phải là phép co đồng đều, mà là bộ lọc theo hướng thích nghi với phương sai.**

<!--en:a1f86f4a-->
- Dọc theo **các phương được xác định tốt** nơi dữ liệu biến thiên dồi dào ($\mu_j \gg \lambda$), hệ số góc được ghim chặt bởi các quan sát và hệ số co $\mu_j / (\mu_j + \lambda) \approx 1$ giữ ước lượng bình phương tối thiểu gần như nguyên vẹn.

<!--en:ce283d24-->
- Dọc theo **các phương xác định kém** nơi dữ liệu hầu như không biến thiên ($\mu_j \ll \lambda$), chẳng hạn hiệu số $x_1 - x_2$ giữa hai chiếc nhiệt kế gần như hệt nhau, bình phương tối thiểu không điều chuẩn đem chia nhiễu cho $\mu_j$ cực nhỏ nên phát nổ (với phương sai hệ số $\sigma^2 / (n \mu_j)$), trong khi hồi quy ridge nhân với $\mu_j / (\mu_j + \lambda) \approx \mu_j / \lambda \ll 1$ và dập tắt thành phần nhiễu đó.

<!--en:fe31a261-->
- Dọc theo **các phương thuộc không gian hạch không quan sát được** ($\mu_j = 0$), hồi quy ridge đặt thành phần trọng số bằng đúng $0$.

<!--en:b5c33d76-->
### Những phương mà dữ liệu xác định được

<!--en:867f67b7-->
Ta hãy kiểm chứng bức tranh phổ này ngay trên tập dữ liệu $d = 200$ `data`. Trước hết, ta tính các trị riêng $\mu_j$ của $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ trên 300 đầu vào huấn luyện (chưa quy tâm, điều hầu như không làm đổi phổ) cùng các hệ số co tại $\lambda = \frac{1}{3}$. Như trong :numref:`sec_linear-algebra`, hàm `eigh` trả về các trị riêng theo thứ tự tăng dần và các vector riêng là những cột của đầu ra thứ hai. Ta đồng thời đếm xem có bao nhiêu trị riêng rơi xuống thấp hơn $\lambda$, đánh dấu những phương xác định kém nơi hồi quy ridge gọt bỏ quá một nửa tọa độ bình phương tối thiểu:

<!--en:c00fdb38-->
Không có trị riêng nào bằng không: 300 mẫu đủ để sinh toàn bộ 200 chiều của không gian trọng số. Thế nhưng dữ liệu ràng buộc một số phương chặt hơn hẳn những phương khác. Các trị riêng trải rộng gần hai bậc độ lớn, từ vài phần trăm cho tới khoảng 3.2, trong đó chừng một phần tư số trị riêng (50 đến 60 phương) nằm thấp hơn $\lambda = \frac{1}{3}$. Các hệ số co tương ứng trải từ khoảng 0.1 đến 0.9. Tổng của chúng định nghĩa *số lượng tham số hiệu dụng* $\textrm{df}(\lambda) = \sum_j \mu_j/(\mu_j + \lambda)$, và ở đây $\textrm{df}(\frac{1}{3}) \approx 127$: trong tổng số 200 trọng số thô, mô hình đã điều chuẩn hành xử như thể nó chỉ có khoảng 127 tham số hiệu dụng.

<!--en:ab762a42-->
Một trị riêng nhỏ li ti gây thiệt hại lớn tới mức nào cho bình phương tối thiểu? Dọc theo vector riêng $\mathbf{v}_j$, nhiễu nhãn bơm đại lượng $\frac{1}{n}(\mathbf{X}\mathbf{v}_j)^\top\boldsymbol{\epsilon}$ vào $\frac{1}{n}\mathbf{v}_j^\top\mathbf{X}^\top\mathbf{y}$ – một nhiễu loạn ngẫu nhiên có độ lệch chuẩn $\sigma\sqrt{\mu_j/n}$ (vì $\|\mathbf{X}\mathbf{v}_j\|^2 = n\mu_j$). Bình phương tối thiểu đem chia cho $\mu_j$, làm tọa độ $\mathbf{v}_j^\top\hat{\mathbf{w}}_0$ bị xô lệch một lượng cỡ $\sigma/\sqrt{n\mu_j}$: chỉ khoảng 0.06 khi $\mu_j = 1$, nhưng vọt lên tới 0.3 khi $\mu_j = 0.04$. Vì các tọa độ thực chỉ có độ lớn quanh $\|\mathbf{w}^*\|/\sqrt{200} = 0.1$, nghiệm bình phương tối thiểu dọc theo những phương ứng với trị riêng nhỏ nhất bị nhấn chìm hoàn toàn trong nhiễu. Trong khi đó, các đầu vào kiểm định tuân theo phân phối chuẩn tắc đẳng hướng, nên tính bất biến trực giao của $\|\mathbf{w} - \mathbf{w}^*\|_2^2 = \sum_j c_j^2$ kéo theo một sai số $c_j$ dọc theo $\mathbf{v}_j$ luôn làm phình mất mát kiểm định kỳ vọng thêm đúng $c_j^2/2$, bất kể giá trị $\mu_j$. Ta hãy kiểm chứng trực tiếp điều này bằng cách chiếu vector sai số tham số $\mathbf{w} - \mathbf{w}^*$ của cả hai mô hình đã huấn luyện lên các vector riêng (`V.T @ (w - w_star)`) rồi so sánh tổng sai số bình phương tích tụ trong $k$ phương xác định kém với phần còn lại:

<!--en:97e1e654-->
Bảng phân rã này nói lên toàn bộ câu chuyện. Khi không điều chuẩn, chỉ khoảng một phần tư số vector riêng đã chiếm quá một nửa tổng sai số bình phương của tham số: thường rơi vào khoảng từ 0.8 đến 2.2, so với chỉ khoảng 0.5 gộp chung trên toàn bộ các phương còn lại. Bật suy giảm trọng số sẽ chém giảm phần sai số xác định kém đó đi từ hai đến sáu lần đồng thời gọt gọn nhẹ phần còn lại, chỉ để lại khoảng 0.3 đến 0.5 ở mỗi nhóm. Ngay cả dọc theo các phương được xác định tốt hơn, nhiễu nhãn vẫn không hề nhỏ so với độ lớn tọa độ thực, nên việc co chúng theo tỷ lệ 0.5–0.9 vẫn loại bỏ nhiều nhiễu hơn tín hiệu. Như một phép kiểm tra nhẩm nhanh, một nửa tổng bình phương sai số tham số cộng với $\sigma^2/2 = 0.5$ khớp xấp xỉ với mất mát kiểm định quan sát được ở cả hai lượt chạy. Thực chất, suy giảm trọng số đã thực hiện đồng thời trên khoảng năm mươi phương có điều kiện xấu chính thao tác giảm chấn chọn lọc mà nó làm trên phương hiệu $x_1 - x_2$ của hai chiếc nhiệt kế.

<!--en:b41b9fdf-->
Thấu kính phổ này cũng giải mã trọn vẹn bí ẩn mà ta bỏ ngỏ ở trên: vì sao lượt chạy không phạt lại đạt mất mát kiểm định thấp nhất chỉ sau hai hoặc ba epoch? Trên hàm mất mát không phạt, mỗi bước cập nhật gradient co khoảng cách giữa tọa độ hiện hành dọc theo $\mathbf{v}_j$ và nghiệm bình phương tối thiểu tương ứng theo thừa số $1 - \eta\mu_j$. Chỉ sau một epoch gồm 15 bước tại $\eta = 0.05$, một phương có trị riêng lớn ($\mu_j = 3.2$) đã khép được $1 - 0.84^{15} \approx 93\%$ khoảng cách, trong khi một phương có trị riêng nhỏ ($\mu_j = 0.04$) mới chỉ nhích được vỏn vẹn $1 - 0.998^{15} \approx 3\%$. Sau hai epoch, hạ gradient về cơ bản đã hội tụ xong dọc theo các phương xác định tốt trong khi gần như chưa nhúc nhích dọc theo các phương nhiều nhiễu – mô phỏng rất sát ước lượng ridge. Sự tương đồng này có thể định lượng tường minh. Xuất phát từ trọng số gần không, $t$ bước lặp tích lũy được tỷ lệ $1 - (1 - \eta\mu_j)^t$ của tọa độ bình phương tối thiểu dọc theo $\mathbf{v}_j$, biểu thức này rất gần với hệ số co ridge $\mu_j/(\mu_j + \lambda)$ tại $\lambda \approx 1/(\eta t)$: cả hai đều xấp xỉ $1$ khi $\mu_j \gg 1/(\eta t)$ và xấp xỉ $\eta t \mu_j$ khi $\mu_j \ll 1/(\eta t)$. Thời điểm dừng tốt nhất của ta ở 30 đến 45 bước với $\eta = 0.05$ cho $1/(\eta t)$ nằm giữa $0.45$ và $0.67$, cùng bậc độ lớn với giá trị $\lambda = \frac{1}{3}$ do tiên nghiệm chỉ định. Thế nhưng nếu cứ tiếp tục huấn luyện, các phương xác định kém đó sẽ đều đặn hút dần nhiễu nhãn, đẩy mất mát kiểm định tăng ngược trở lại. Vì vậy, *dừng sớm* tự thân đã là một hình thức điều chuẩn thực thụ, và trong thí nghiệm này nó đạt độ chính xác ngang ngửa suy giảm trọng số. Tuy nhiên, nó khó triển khai hơn vì thời điểm dừng tối ưu bị xê dịch theo tốc độ học cùng nhiễu minibatch và bắt buộc phải được giám sát liên tục trên dữ liệu kiểm định suốt mỗi lượt chạy (Bài tập :exref:`ex_weight-decay-early-stopping`).

<!--en:d52bb9d8-->
## Lập trình súc tích

<!--en:ca6763fe-->
Vì suy giảm trọng số xuất hiện ở khắp mọi nơi trong huấn luyện mạng nơ-ron, tất cả các framework học sâu lớn đều cho phép bộ tối ưu hóa trực tiếp áp dụng phép cập nhật :eqref:`eq_wd-update`, nhờ đó bạn không cần sửa đổi hàm mất mát. Không chỉ tiện lợi, cách tích hợp này còn rất gọn sạch về mặt tính toán: đằng nào bộ tối ưu hóa cũng duyệt qua từng tham số đúng một lần ở mỗi bước, nên việc nhân thêm hệ số suy giảm hầu như không phát sinh thêm chi phí. Các framework cũng hỗ trợ quy tắc cập nhật riêng cho từng nhóm tham số, cho phép ta làm suy giảm các trọng số trong khi giữ nguyên các hệ số điều chỉnh.

<!--en:46a15796-->
Ta chỉ việc kế thừa `d2l.LinearRegression` thành lớp `WeightDecay` rồi truyền siêu tham số suy giảm trọng số `wd` vào bộ tối ưu hóa SGD của framework trong `configure_optimizers` (loại trừ tham số hệ số điều chỉnh khỏi phép suy giảm để chỉ các trọng số $\mathbf{w}$ chịu phạt, khớp với :eqref:`eq_wd-objective`).

<!--en:90d19965-->
Trong Gluon, ta truyền trực tiếp siêu tham số suy giảm trọng số dưới tên `wd` khi khởi tạo `Trainer`. Vì Gluon nhân hệ số suy giảm của từng tham số với thuộc tính `wd_mult` riêng của nó, đặt `wd_mult = 0` trên hệ số điều chỉnh sẽ miễn trừ nó khỏi suy giảm trọng số.

<!--en:2d516e0f-->
Các bộ tối ưu hóa của PyTorch nhận đối số `weight_decay`. Bằng cách tách tham số thành hai nhóm tham số, ta chỉ áp dụng `weight_decay` lên `net.weight` và để `net.bias` không chịu điều chuẩn. Giống hệt trong :numref:`sec_linear_concise`, ta khởi tạo trọng số từ $\mathcal{N}(0, 0.01^2)$ và hệ số điều chỉnh bằng không bằng cách áp dụng `weight_init` ngay sau khi lượt truyền xuôi đầu tiên cấp phát thực tham số cho tầng khởi tạo trễ.

<!--en:024a5fac-->
Các bộ tối ưu hóa của Keras nhận đối số `weight_decay` và nhân mỗi biến với $1 - \eta \cdot$ `weight_decay` ngay trước mỗi lần cập nhật. Lời gọi `exclude_from_weight_decay` miễn trừ hệ số điều chỉnh khỏi phép co này.

<!--en:a2ebde8c-->
Mặc dù `optax.sgd` không tích hợp trực tiếp suy giảm trọng số, Optax lắp ghép bộ tối ưu hóa bằng cách nối chuỗi các phép biến đổi gradient. Ở đây `add_decayed_weights` cộng `wd` nhân với từng tham số vào gradient của nó, còn `masked` giới hạn phép biến đổi đó chỉ áp dụng lên những tham số thỏa mãn điều kiện lọc – cụ thể là các mảng có nhiều hơn một chiều (tức ma trận trọng số, loại trừ vector hệ số điều chỉnh).

<!--en:e2aa15a0-->
Để khớp chính xác với `train_scratch(lambd, data)`, ta phải đổi thang đo của cả hai siêu tham số. Vì hàm mất mát sai số bình phương tích hợp sẵn lược bỏ thừa số $\frac{1}{2}$, ta giảm một nửa tốc độ học xuống 0.025 hệt như trong :numref:`sec_linear_concise`. Tuy nhiên, số hạng suy giảm $\lambda\mathbf{w}$ lại được đưa vào bên trong bộ tối ưu hóa chứ không nhân qua gradient mất mát. Khi tốc độ học đã giảm một nửa, hệ số suy giảm trọng số của bộ tối ưu hóa do đó phải nhân đôi lên $2\lambda = \frac{2}{3}$ để mỗi bước lặp giữ nguyên chính xác thừa số co $1 - 0.025 \cdot \frac{2}{3} = 1 - \frac{1}{60}$.

<!--en:f3701270-->
Chuẩn trọng số thu được (khoảng 1.2) tái tạo đúng lượt chạy tự viết từ đầu tại $\lambda = \frac{1}{3}$, còn mất mát kiểm định (gấp khoảng hai lần giá trị tự viết) cũng hoàn toàn thống nhất sau khi tính đến thừa số 2 trong sai số bình phương trung bình của framework. Lưu ý rằng đường cong huấn luyện trên đồ thị lúc này theo dõi sai số bình phương trung bình thuần túy thay vì mất mát có phạt, bởi phép suy giảm nằm bên trong bộ tối ưu hóa chứ không nằm trong hàm mất mát.

<!--en:7ef42fab-->
Trong thực hành hằng ngày, việc bật suy giảm trọng số chỉ đơn giản là truyền một siêu tham số duy nhất này cho bộ tối ưu hóa. Bên ngoài các bài toán chuẩn tổng hợp, hiếm khi nào ta biết trước mức nhiễu $\sigma$ hay thang đo tiên nghiệm $\tau$, nên $\lambda$ thường được tinh chỉnh trên dữ liệu kiểm định qua nhiều lượt chạy ứng viên. Cũng cần nhớ rằng câu chuyện dựa trên chuẩn ở đây áp dụng trực tiếp cho các mô hình tuyến tính – nơi trọng số chính là hệ số góc của bản thân hàm số. Đối với các hàm phi tuyến, việc đo lường độ phức tạp một cách chặt chẽ tinh tế hơn nhiều: những khuôn khổ như không gian Hilbert hạt nhân tái tạo (RKHS) mở rộng hàm phạt chuẩn sang các hàm phi tuyến, song các phương pháp hạt nhân cổ điển khó mở rộng lên những tập dữ liệu khổng lồ. Dẫu vậy, áp dụng suy giảm trọng số lên trọng số các tầng mạng nơ-ron vẫn là một trong những kỹ thuật điều chuẩn đáng tin cậy nhất của học sâu hiện đại.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:142c3a5e-->
Cộng thêm hàm phạt bình phương chuẩn $\ell_2$ là $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ vào hàm mục tiêu huấn luyện (trong khi giữ hệ số điều chỉnh $b$ không chịu phạt) giúp ngăn các mô hình nhiều chiều khuếch đại nhiễu dọc theo những tổ hợp đặc trưng gần cộng tuyến. Trong SGD theo minibatch, số hạng phạt này nhân $\mathbf{w}$ với $(1 - \eta\lambda)$ trước mỗi bước cập nhật gradient – từ đó có tên gọi *suy giảm trọng số* – và tương đương với ước lượng hậu nghiệm cực đại dưới tiên nghiệm Gauss đẳng hướng $w_j \sim \mathcal{N}(0, \tau^2)$ với $\lambda = \sigma^2/(n\tau^2)$. Trong khi các góc nhọn của hàm phạt $\ell_1$ ép nhiều trọng số về đúng không, hàm phạt $\ell_2$ trơn đóng vai trò như một bộ lọc theo hướng trong cơ sở riêng của $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$: nhân mỗi thành phần bình phương tối thiểu với $\mu_j/(\mu_j + \lambda)$ giúp bảo toàn các phương được dữ liệu xác định tốt ($\mu_j \gg \lambda$), dập mạnh các phương nhiều nhiễu ($\mu_j \ll \lambda$) và đưa về không những phương thuộc không gian hạch không quan sát được ($\mu_j = 0$).

<!--en:2294243a-->
## Bài tập

<!--en:f004ea9f-->
1. **Quy tắc cập nhật $\ell_1$.** Hãy thay hàm phạt $\frac{\lambda}{2}\|\mathbf{w}\|^2$ bằng $\lambda \sum_j |w_j|$.
    1. Hãy thiết lập bước cập nhật SGD theo minibatch cho $\mathbf{w}$, sử dụng dưới gradient $\operatorname{sign}(w_j)$ của Bài tập :exref:`ex_linear-regression-laplace-noise` thay cho đạo hàm của $|w_j|$.
    1. Hãy so sánh lượng thay đổi mà riêng số hạng phạt gây ra cho $w_j$ trong một bước của quy tắc cập nhật này với lượng thay đổi trong quy tắc :eqref:`eq_wd-update`, xét một lần khi $|w_j|$ lớn và một lần khi giá trị này nhỏ.
    1. Bước cập nhật ở câu (a) hầu như không bao giờ đưa $w_j$ về đúng bằng không. Hãy tách nó thành một bước gradient trên $L$ nối tiếp bởi bước phạt, rồi chỉnh lại bước phạt sao cho nó gán $w_j$ bằng không bất cứ khi nào bước đó làm đổi dấu $w_j$. Hãy liên hệ kết quả thu được với cơ chế chọn lọc đặc trưng của Lasso. Bước phạt đã chỉnh sửa này chính là *phép ngưỡng mềm*, toán tử lân cận của chuẩn $\ell_1$ (:numref:`subsec_mdl-proximal-operators`).

<!--en:45bb8ce5-->
1. **Co trọng số so với cộng hàm phạt.** Suy giảm trọng số có thể thực hiện bằng cách co nhỏ trọng số trước bước gradient hoặc bằng cách cộng $\frac{\lambda}{2}\|\mathbf{w}\|^2$ vào hàm mất mát $L$.
    1. Hãy chứng minh rằng phép cập nhật $\mathbf{w} \leftarrow (1-\eta\lambda)\mathbf{w} - \eta\nabla L$ trùng khít với một bước hạ gradient trên hàm mất mát có phạt $L + \frac{\lambda}{2}\|\mathbf{w}\|^2$.
    1. Giả sử gradient được co giãn theo từng tọa độ bởi các hằng số cố định $a_j > 0$ trước khi bước đi. Thực hiện co trọng số trước rồi mới bước cho ta công thức cập nhật thứ nhất dưới đây, còn bước trực tiếp theo gradient có phạt cho ta công thức thứ hai:

       $$w_j \leftarrow (1-\eta\lambda)\, w_j - \eta a_j \,\partial_{w_j} L
       \qquad \textrm{and} \qquad
       w_j \leftarrow w_j - \eta a_j \left(\partial_{w_j} L + \lambda w_j\right).$$

       Hãy xác định với những giá trị $a_j$ nào thì hai công thức trùng nhau, cũng như hệ số mà công thức thứ hai làm co $w_j$ trong một bước có $\partial_{w_j} L = 0$. Rất nhiều bộ tối ưu hóa dùng trong học sâu co giãn gradient theo cách này. Công thức nào trong hai công thức giữ cho $\lambda$ đóng vai trò tốc độ suy giảm đồng nhất trên mọi trọng số?

    *Phỏng theo Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Bài toán 9.5.*
   :exlabel:`ex_weight-decay-shrinkage-vs-penalty`

<!--en:790c804a-->
1. [code] **Hồi quy ridge dưới dạng bình phương tối thiểu mở rộng.** Hãy quy tâm 300 đầu vào và nhãn huấn luyện để khử hệ số điều chỉnh, rồi tính ước lượng ridge tại $\lambda = \frac{1}{3}$ theo hai cách.
    1. Giải trực tiếp hệ phương trình tuyến tính :eqref:`eq_wd-ridge-normal`, chẳng hạn bằng `np.linalg.solve`.
    1. Chạy bình phương tối thiểu thông thường bằng `lstsq` trên ma trận $\mathbf{X}$ xếp chồng lên trên $\sqrt{n\lambda}\,\mathbf{I}$, đi kèm vector nhãn $\mathbf{y}$ nối tiếp bởi $d$ số không.

    Hãy xác nhận rằng hai nghiệm trùng nhau tới ngưỡng sai số làm tròn và giải thích lý do. Sau đó hãy so sánh chuẩn của nghiệm thu được với chuẩn mà `train_scratch(lambd, data)` trả về, đồng thời nêu những điểm khác biệt giữa hai quy trình có thể lý giải cho bất kỳ độ chênh nào.

    *Phỏng theo Hastie, Tibshirani và Friedman, [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), Bài tập 3.12.*
   :exlabel:`ex_weight-decay-augmented-least-squares`

<!--en:293e151d-->
1. [code] **Quét tham số $\lambda$.** Hãy huấn luyện `WeightDecayScratch` trên `data` với $\lambda \in \{0.01, 0.1, 0.3, 1, 3, 10, 30\}$.
    1. Hãy vẽ mất mát kiểm định cuối cùng và chuẩn của $\mathbf{w}$ theo $\lambda$ trên trục hoành logarit, kèm các giá trị của `train_scratch(0, data)` dưới dạng đường nằm ngang, rồi cho biết giá trị $\lambda$ nào đạt mất mát kiểm định nhỏ nhất.
    1. Hãy tính $\textrm{df}(\lambda)$ ứng với cùng các giá trị đó từ bộ trị riêng trong :numref:`subsec_wd-shrinkage`, rồi vẽ mất mát kiểm định theo $\textrm{df}(\lambda)$. Hãy đối chiếu hình dạng đường cong thu được với :numref:`fig_capacity_vs_error`.
    1. Giá trị $\lambda = \frac{1}{3}$ do tiên nghiệm gợi ý có nằm gần giá trị tốt nhất khi quét không? Hãy sinh dữ liệu mới với mức nhiễu $\sigma = 0.5$ và $\sigma = 2$, tính lại $\lambda$ theo tiên nghiệm cho từng trường hợp và kiểm tra xem nó có bám theo giá trị tối ưu khi quét hay không.

<!--en:3fb0d4b3-->
1. [code] **Dừng sớm so với suy giảm trọng số.** Lượt chạy không phạt trong mục này đạt mất mát kiểm định thấp nhất sau hai hoặc ba epoch, thấp gần tương đương mức kết thúc của lượt chạy có $\lambda = \frac{1}{3}$.
    1. Xuất phát từ trọng số gần không, hạ gradient trên mất mát không phạt nhân khoảng cách giữa tọa độ dọc theo $\mathbf{v}_j$ và giá trị bình phương tối thiểu của nó với $1 - \eta\mu_j$ sau mỗi bước, nên sau $t$ bước nó tích lũy được tỷ lệ $1 - (1 - \eta\mu_j)^t$ của tọa độ đó. Hãy vẽ hệ số này theo $\mu_j$ trên các trị riêng của :numref:`subsec_wd-shrinkage`, với $t$ lần lượt ứng với một, hai và năm mươi epoch gồm 15 bước tại $\eta = 0.05$, đặt cạnh hệ số co ridge $\mu_j/(\mu_j + \lambda)$ tại $\lambda = \frac{1}{3}$. Giá trị $t$ nào tiến gần hệ số ridge nhất?
    1. Hãy huấn luyện `WeightDecayScratch` với $\lambda = 0$ trong hai epoch rồi tách sai số dọc theo các vector riêng hệt như trong :numref:`subsec_wd-shrinkage`. Hãy so sánh sai số bình phương trong $k$ phương xác định kém và trong các phương còn lại với những giá trị đã in ở đó cho 50 epoch tại $\lambda = 0$ và tại $\lambda = \frac{1}{3}$.
    1. Hãy lặp lại lượt chạy không phạt tại $\eta = 0.01$ và $\eta = 0.1$ rồi đọc epoch tốt nhất từ `trainer.history`. Hãy giải thích cách điểm dừng đó dịch chuyển, đồng thời nêu rõ dừng sớm đòi hỏi thêm điều gì trong thực tế mà hàm phạt không cần.
   :exlabel:`ex_weight-decay-early-stopping`

<!--en:0f14076e-->
1. [code] **Nhiều trọng số hơn số mẫu.** ● Hãy sinh dữ liệu gồm 200 đặc trưng nhưng chỉ có 20 mẫu huấn luyện, trọng số thực đều bằng $0.01$, hệ số điều chỉnh $0.05$ và nhiễu $\sigma = 0.01$, chia thành các minibatch cỡ 5.
    1. Hãy tính các trị riêng của $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ trên 20 đầu vào huấn luyện. Có bao nhiêu trị riêng bằng không, và vì sao hạ gradient không bao giờ làm thay đổi trọng số dọc theo các vector riêng tương ứng với chúng?
    1. Hãy huấn luyện với $\lambda = 0$ và với $\lambda = 3$ trong 30 epoch ở tốc độ học 0.01, một lần xuất phát từ khởi tạo ngẫu nhiên mặc định của `WeightDecayScratch` và một lần xuất phát từ $\mathbf{w} = \mathbf{0}$ (truyền `sigma=0`). Trước khi chạy, hãy dự đoán bốn giá trị mất mát kiểm định dựa vào chuẩn của trọng số khởi tạo nằm trên các phương bất định; sau đó đem đối chiếu với kết quả chạy thực tế.
    1. Hãy so sánh cả bốn giá trị mất mát với mất mát của mô hình luôn dự đoán hằng số $b^*$ ở mọi nơi. Suy giảm trọng số đã đạt được điều gì trong bối cảnh này, và điều gì mà không một giá trị $\lambda$ nào có thể đạt được?
   :exlabel:`ex_weight-decay-more-weights`

<!--en:844ede37-->
[Thảo luận](https://d2l.discourse.group/t/98)

<!--en:caa16659-->
[Thảo luận](https://d2l.discourse.group/t/99)

<!--en:564dca37-->
[Thảo luận](https://d2l.discourse.group/t/236)

<!--en:6b4232f4-->
[Thảo luận](https://d2l.discourse.group/t/17979)

<!--en:c0d49fbb-->
Suy giảm trọng số và điều chuẩn phổ<br>
**hàm phạt ridge ℓ₂ · suy giảm nhân tính · tính thưa Lasso ℓ₁ · tiên nghiệm MAP Gauss · co phổ trị riêng**

<!--en:4119b181-->
::: {.slide title="Vì sao chọn lọc đặc trưng thất bại trên các đặc trưng cộng tuyến"}

<!--en:9cc4c16d-->
[Động lực: bệnh lý hai chiếc nhiệt kế]{.kicker}

<!--en:35b2b139-->
- **Mô hình A ($\mathbf{w} = (1, 1)^\top$):** Lấy trung bình hai cảm biến $x_1 \approx x_2$ với $\|\mathbf{w}\|_2^2 = 2$, giảm một nửa phương sai nhiễu cảm biến.

<!--en:3f744e10-->
- **Mô hình B ($\mathbf{w} = (501, -499)^\top$):** Có $\|\mathbf{w}\|_2^2 = 500{,}002$; khớp nhiễu nhỏ li ti trong $x_1 - x_2$ và khuếch đại độ trôi cảm biến $2^\circ$ lên $+1{,}000$.

<!--en:a66da479-->
- **Kiểm soát dung lượng liên tục:** Phạt $\|\mathbf{w}\|_2^2$ giữ lại toàn bộ $d$ đặc trưng đồng thời dập tắt liên tục các phương xác định kém.

<!--en:2cf057f6-->
::: {.slide title="Hàm mục tiêu có phạt ℓ₂ (hồi quy ridge)"}

<!--en:f724b79a-->
[Rủi ro thực nghiệm có phạt]{.kicker}

<!--en:a2293c59-->
- **Cận độ nhạy Lipschitz:** Chặn $\|\mathbf{w}\|_2$ giúp chặn độ biến thiên $|\mathbf{w}^\top(\mathbf{x} - \mathbf{x}')| \leq \|\mathbf{w}\|_2\|\mathbf{x} - \mathbf{x}'\|_2$.

<!--en:95ba93f3-->
- **Không phạt hệ số điều chỉnh và chuẩn hóa đặc trưng:** Hệ số chặn $b$ chỉ dịch mức nền của đơn vị đầu ra nên không bị phạt; các đặc trưng cần được chuẩn hóa về phương sai đơn vị.

<!--en:a5866a01-->
::: {.slide title="Vì sao điều chuẩn ℓ₂ được gọi là “suy giảm trọng số”"}

<!--en:e991f98c-->
[Phép co nhân tính theo từng bước]{.kicker}

<!--en:6503debe-->
- **Phép co nhân tính:** Trước khi cộng bước gradient dữ liệu $-\eta\nabla_{\mathbf{w}} L_{\mathcal{B}}$, mỗi lần cập nhật đều co $\mathbf{w}$ về phía $\mathbf{0}$ theo thừa số $(1 - \eta\lambda) < 1$.

<!--en:8ea25100-->
- **Suy giảm cấp số nhân ở các phương không được củng cố:** Tại nơi $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \mathbf{0}$, trọng số suy giảm theo hàm mũ $(1 - \eta\lambda)^t$.

<!--en:49101ecf-->
::: {.slide title="Hình học miền ràng buộc: ridge ℓ₂ so với tính thưa Lasso ℓ₁"}

<!--en:d00aec2a-->
[Vì sao Lasso triệt tiêu tọa độ còn ridge giữ mọi tọa độ khác không]{.kicker}

<!--en:fd70f1b9-->
Theo đối ngẫu Lagrange, cực tiểu hóa $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|_p^p$ tương đương với cực tiểu hóa $L(\mathbf{w})$ bên trong hình cầu chuẩn $\|\mathbf{w}\|_p \leq r$:

<!--en:e83f8235-->
- **Ridge $\ell_2$ (đĩa tròn trơn $\|\mathbf{w}\|_2 \leq r$):** Các đường đồng mức elip mở rộng của $L(\mathbf{w})$ đặt tâm tại $\hat{\mathbf{w}}$ tiếp xúc trơn với đường tròn ở ngoài các trục tọa độ, giữ mọi tọa độ khác không và ưu tiên $(1, 1)^\top$ hơn $(2, 0)^\top$.

<!--en:2a112d62-->
- **Lasso $\ell_1$ (hình thoi nhọn $\|\mathbf{w}\|_1 \leq r$):** Hình cầu $\ell_1$ dạng $\sum_j |w_j| \leq r$ có các đỉnh nhọn nằm ngay trên trục tọa độ; đường đồng mức mất mát thường chạm đỉnh nhọn trước, đặt $w_2 = 0$ (**tính thưa** / chọn lọc đặc trưng).

<!--en:01998736-->
::: {.slide title="Góc nhìn Bayes: ước lượng MAP với tiên nghiệm Gauss"}

<!--en:93ba63e2-->
[Thiết lập xác suất cho tham số λ]{.kicker}

<!--en:47ad64fc-->
- **Tiên nghiệm Gauss trung bình không $w_j \sim \mathcal{N}(0, \tau^2)$:** Cực đại hóa mật độ hậu nghiệm dẫn tới hồi quy ridge với $\lambda = \sigma^2 / (n\tau^2)$ (bằng $1/3$ khi $\sigma = 1, n = 300, \tau = 0.1$).

<!--en:e504a23b-->
::: {.slide title="Bệ thử nghiệm nhiều chiều: 200 đặc trưng, 300 mẫu"}

<!--en:e315e401-->
[Thiết lập thí nghiệm từ đầu]{.kicker}

<!--en:c46e546c-->
- **Các mốc chuẩn tham chiếu:** Bộ tham số lý tưởng $(\mathbf{w}^*, b^*)$ đạt $\frac{1}{2}\sigma^2 = 0.50$, trong khi bộ dự đoán hằng $\mathbf{w} = \mathbf{0}$ chịu mức $\frac{1}{2}(\|\mathbf{w}^*\|_2^2 + \sigma^2) = 1.50$.

<!--en:d7956d5f-->
::: {.slide title="Không điều chuẩn (λ = 0) so với suy giảm theo tiên nghiệm (λ = 1/3)"}

<!--en:89652da5-->
[Khắc phục quá khớp bằng suy giảm trọng số]{.kicker}

<!--en:74f6b6bb-->
Với $\sigma = 1.0, n = 300, \tau = 0.1$, công thức tiên nghiệm Gauss chỉ định $\lambda = \sigma^2 / (n\tau^2) = 1 / (300 \times 0.01) = \frac{1}{3}$:

<!--en:75036030-->
- **Khi không phạt ($\lambda = 0$):** Mất mát huấn luyện tụt xuống $\sim 0.25$ (thấp hơn nhiều so với sàn nhiễu $0.50$), trong khi mất mát kiểm định leo lên $1.1$–$1.9$, chẳng khá hơn bộ dự đoán hằng tầm thường ở mức $1.50$.

<!--en:0c756b35-->
- **Khi có phạt ($\lambda = 1/3$):** Mất mát kiểm định ổn định quanh khoảng $0.75$–$1.05$ và chuẩn $\|\hat{\mathbf{w}}\|_2 \approx 1.2$ luôn gọn nhẹ.

<!--en:993f4194-->
::: {.slide title="Góc nhìn phổ: phép co trong cơ sở riêng của XᵀX/n"}

<!--en:680c30fc-->
[Vì sao suy giảm trọng số là lọc có hướng chứ không phải co mù quáng]{.kicker}

<!--en:ec37b8fe-->
- **Lọc thích nghi theo phương sai:** Bảo toàn các phương xác định tốt ($\mu_j \gg \lambda$), dập mạnh các phương cộng tuyến nhiều nhiễu ($\mu_j \ll \lambda$) và triệt tiêu về không các phương thuộc không gian hạch ($\mu_j = 0$).

<!--en:665447b2-->
::: {.slide title="Trực quan hóa hệ số co theo hướng μ/(μ + λ)"}

<!--en:343e4f78-->
[Bộ lọc thích nghi phương sai]{.kicker}

<!--en:3c7644a3-->
- **Ngưỡng giảm một nửa ($\mu_j = \lambda$):** Một phương riêng có phương sai đặc trưng thực nghiệm bằng đúng $\lambda$ sẽ bị giảm một nửa hệ số bình phương tối thiểu ($\frac{\mu_j}{\mu_j + \lambda} = \frac{1}{2}$).

<!--en:e3497bb9-->
- **Triệt tiêu không gian hạch ($\mu_j = 0$):** Mọi phương không quan sát được ($d > n$ hoặc đặc trưng trùng khít) đều bị gán bằng đúng $0$.

<!--en:4ac8d736-->
- **Lời giải cho bài toán hai nhiệt kế:** Khi $x_1 \approx x_2$, phương tổng $\mathbf{v}_+ = (1, 1)^\top/\sqrt{2}$ có $\mu_+ \approx 2 \gg \lambda$ (được giữ nguyên), còn phương hiệu $\mathbf{v}_- = (1, -1)^\top/\sqrt{2}$ có $\mu_- \approx 10^{-6} \ll \lambda$ (bị triệt tiêu, buộc $\hat{w}_1 \approx \hat{w}_2 \approx 1$).

<!--en:510ac963-->
::: {.slide title="Phổ trị riêng và phân rã sai số trên 200 đặc trưng"}

<!--en:f29b11c5-->
[Nơi sai số trú ngụ]{.kicker}

<!--en:6a2c0ce3-->
- **Loại bỏ nhiễu có chọn lọc:** Có khoảng $k \approx 55$ trị riêng rơi xuống dưới $\lambda = 1/3$ ($\operatorname{df} \approx 127$); bật $\lambda = 1/3$ cắt giảm sai số bình phương trên các phương nhiễu đó đi $2\times$–$6\times$.

<!--en:3f1b23b9-->
::: {.slide title="Vì sao SGD không điều chuẩn đạt đỉnh sớm: dừng sớm"}

<!--en:136eff50-->
[Động lực phổ của hạ gradient]{.kicker}

<!--en:726e8dea-->
- **Tốc độ phụ thuộc trị riêng:** Dọc theo $\mathbf{v}_j$, mỗi bước co khoảng cách tới $\hat{w}_{0,j}$ theo $(1 - \eta\mu_j)$ – sau 1 epoch ($15$ bước tại $\eta = 0.05$), phương $\mu_j = 3.2$ đã hội tụ $93\%$ trong khi phương $\mu_j = 0.04$ mới hội tụ $3\%$.

<!--en:96c00333-->
- **Dừng sớm như một bộ lọc phổ:** Dừng lại sau $T$ bước áp dụng bộ lọc $1 - (1 - \eta\mu_j)^T \approx \mu_j / (\mu_j + 1/(\eta T))$, bắt chước hồi quy ridge dù không có số hạng phạt.

<!--en:d03d2765-->
::: {.slide title="Lập trình súc tích: suy giảm trọng số ở tầng bộ tối ưu hóa"}

<!--en:e9edcc83-->
[Nhóm tham số và mặt nạ trong framework]{.kicker}

<!--en:2b37fcbb-->
- **Miễn trừ hệ số điều chỉnh:** Bộ tối ưu hóa làm suy giảm các trọng số trong khi giữ hệ số điều chỉnh không chịu phạt.

<!--en:ca7208b3-->
::: {.slide title="Khớp siêu tham số khi hàm MSE của framework bỏ thừa số 1/2"}

<!--en:40f83385-->
[Kiểm chứng huấn luyện súc tích]{.kicker}

<!--en:a7b7a9a6-->
Vì hàm MSE của framework bỏ thừa số $\frac{1}{2}$ trên mất mát dữ liệu nên gradient dữ liệu tăng gấp đôi ($2\nabla L$), trong khi suy giảm trọng số ở tầng bộ tối ưu hóa cộng trực tiếp `wd` $\cdot\,\mathbf{w}$ vào gradient mà không đi qua hàm mất mát:

<!--en:357f75db-->
- **Giảm một nửa `lr`, nhân đôi `wd`:** Để bảo toàn cả bước dữ liệu $-\eta \nabla L$ lẫn thừa số suy giảm nhân tính mỗi bước $(1 - \eta\lambda) = 1 - 0.05 \times \frac{1}{3} = 1 - \frac{1}{60}$, ta đặt `lr = 0.025` ($\eta/2$) và `wd = 2 * lambd` ($2/3$).

<!--en:cc7c8950-->
- **Cùng một nghiệm:** Lượt chạy súc tích khôi phục đúng chuẩn trọng số $\|\hat{\mathbf{w}}\|_2 \approx 1.2$; MSE kiểm định của nó gấp đôi mất mát tự viết từ đầu, tương ứng chính xác với thừa số $\frac{1}{2}$ đã lược bỏ.

<!--en:7dbe50c1-->
::: {.slide title="Kiểm tra khái niệm: tiên nghiệm, phép co và suy giảm thích nghi"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:807bdf5d-->
Hãy giải ba câu hỏi sau:

<!--en:d05c6f63-->
1. **Cái giá của việc co nhỏ tham số thực:** Trong bài toán chuẩn 200 đặc trưng ($\|\mathbf{w}^*\|_2^2 = 2.0$, mất mát kiểm định kỳ vọng $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + 0.5$), việc đặt $\mathbf{w} = 0.8\,\mathbf{w}^*$ gây ra mất mát kiểm định bằng bao nhiêu?

<!--en:6849d372-->
2. **Số tham số hiệu dụng tại $\lambda = \mu_j$:** Một ma trận thiết kế $10$ đặc trưng có các trị riêng $\mu = 2.0$ ($5\times$), $0.5$ ($3\times$) và $0$ ($2\times$). Giá trị $\operatorname{df}(\lambda)$ tại $\lambda = 0.5$ bằng bao nhiêu?

<!--en:545920f3-->
3. **Suy giảm trọng số tách rời (AdamW so với hàm phạt $\ell_2$):** Nếu một bộ tối ưu hóa thích nghi tiền điều kiện hóa gradient từng tọa độ bởi $a_j > 0$, hãy so sánh phép cập nhật tách rời $w_j \leftarrow (1 - \eta\lambda)w_j - \eta a_j \partial_{w_j} L$ với phép cập nhật gộp $w_j \leftarrow w_j - \eta a_j (\partial_{w_j} L + \lambda w_j)$. Quy tắc nào làm suy giảm mọi trọng số với cùng tốc độ bất kể giá trị $a_j$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:297edb21-->
1. Co $\mathbf{w}^*$ đi $20\%$ cho mất mát $\frac{1}{2}\|(0.8 - 1)\mathbf{w}^*\|_2^2 + 0.5 = \frac{1}{2}(0.04)(2.0) + 0.5 = 0.54$: chỉ cao hơn sàn lý tưởng $0.50$ đúng $0.04$, trong khi chi phí do khớp nhiễu không điều chuẩn vượt quá $> 0.70$.

<!--en:9e6a6bf3-->
2. $\operatorname{df}(0.5) = 5 \cdot \frac{2.0}{2.0 + 0.5} + 3 \cdot \frac{0.5}{0.5 + 0.5} + 2 \cdot \frac{0}{0 + 0.5} = 5(0.8) + 3(0.5) + 0 = 5.5$ tham số hiệu dụng trên tổng số $10$.

<!--en:300dc7f0-->
3. **Phép cập nhật tách rời** (`AdamW`) co mọi trọng số theo cùng thừa số đồng nhất $(1 - \eta\lambda)$; phép cập nhật gộp co tọa độ $j$ theo $(1 - \eta a_j \lambda)$, làm suy giảm quá yếu ở những tọa độ có lịch sử gradient lớn ($a_j \ll 1$).

<!--en:ba43a2dd-->
::: {.slide title="Tóm tắt và các ý chính"}

<!--en:d018528e-->
[Tóm tắt]{.kicker}

<!--en:5a8c4df5-->
| Góc nhìn về suy giảm trọng số | Công thức toán học | Ý chính / cơ chế cốt lõi |

<!--en:9a18c861-->
| **Tối ưu hóa có phạt** | $\min_{\mathbf{w}, b} L(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ | Chặn độ dốc Lipschitz $\|\mathbf{w}\|_2$; không bao giờ phạt hệ số điều chỉnh $b$; phải chuẩn hóa đặc trưng |

<!--en:d74fc69a-->
| **Bước nhân tính trong SGD** | $\mathbf{w} \leftarrow (1 - \eta\lambda)\mathbf{w} - \eta \nabla_{\mathbf{w}} L_{\mathcal{B}}$ | Co $\mathbf{w}$ về $\mathbf{0}$ theo thừa số $1 - \eta\lambda$ ở mỗi bước trước khi cộng gradient dữ liệu |

<!--en:00b36fae-->
| **Hình học ràng buộc ($\ell_2$ so với $\ell_1$)** | Mặt cầu trơn $\|\mathbf{w}\|_2 \leq r$ so với hình thoi $\|\mathbf{w}\|_1 \leq r$ | Ridge $\ell_2$ san sẻ trọng số giữa các đặc trưng tương quan $(1,1)$; Lasso $\ell_1$ chạm đỉnh trục (tính thưa) |

<!--en:68a148ea-->
| **Tiên nghiệm MAP Bayes** | $w_j \sim \mathcal{N}(0, \tau^2),\, \epsilon \sim \mathcal{N}(0, \sigma^2) \Rightarrow \lambda = \frac{\sigma^2}{n\tau^2}$ | Hệ số phạt tối ưu tỷ lệ với tỷ số nhiễu trên tín hiệu $\sigma^2/\tau^2$ và giảm theo $1/n$ |

<!--en:158b27bf-->
| **Phép co phổ** | $\mathbf{v}_j^\top\hat{\mathbf{w}}_\lambda = \frac{\mu_j}{\mu_j + \lambda}(\mathbf{v}_j^\top\hat{\mathbf{w}}_0)$, $\operatorname{df}(\lambda) = \sum_j \frac{\mu_j}{\mu_j+\lambda}$ | Giữ nguyên phương xác định tốt ($\mu_j \gg \lambda$) và dập tắt nhiễu điều kiện xấu ($\mu_j \ll \lambda$) |
