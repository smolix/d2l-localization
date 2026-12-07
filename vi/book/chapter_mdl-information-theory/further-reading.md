<!--en:7902ddfd-->
# Đọc thêm

<!--en:cb8b64be-->
Các mục chính của chương này tập trung vào những kết quả có thể chứng minh gọn gàng và kiểm chứng trực tiếp trên các ví dụ nhỏ. Mỗi ghi chú ngắn dưới đây nối tiếp phần một mục đã khép lại, mở rộng sang các ý tưởng lân cận chưa đưa vào mạch chính. Nếu không có nhiều thời gian, bạn nên bắt đầu với ba chủ đề xuất hiện trực tiếp nhất trong thực hành hằng ngày: hiệu chỉnh mô hình, hằng số mất mát không giảm được trong các quy luật mở rộng quy mô và sự đánh đổi độ chệch – phương sai của các bộ ước lượng thông tin tương hỗ. Mã hóa hoàn trả bit (bits-back coding) cũng rất đáng đọc đơn giản vì thủ thuật này cực kỳ sắc sảo. Dung lượng kênh và hình học thông tin có thể để dành xem sau, và không có nội dung nào ở những chương sau của cuốn sách phụ thuộc vào trang này.

<!--en:198fec87-->
## Entropy và các hàm mất mát

<!--en:50387741-->
### Hiệu chỉnh sau huấn luyện

<!--en:b874e174-->
Về nguyên tắc, cực tiểu hóa mất mát log quần thể sẽ khôi phục xác suất lớp có điều kiện thực sự (:numref:`subsec_mdl-irreducible-loss`), vốn tự động được hiệu chỉnh chuẩn. Tuy nhiên, các mạng nơ-ron sau huấn luyện hiếm khi nằm đúng tại điểm tối ưu đó. Như :citet:`Guo.Pleiss.Sun.Weinberger.2017` đã chỉ ra, các mạng hiện đại thường sai lệch theo một hướng rõ rệt: quá tự tin. Nhãn huấn luyện dạng one-hot là thủ phạm chính. Vì chúng khuyến khích đẩy logit chiến thắng vượt xa vô hạn so với phần còn lại (:numref:`sec_mdl-information_theory`), nên một khi mạng đã phân loại hoàn hảo tập huấn luyện, cách duy nhất để tiếp tục giảm mất mát là đẩy các logit ngày càng xa nhau hơn. Ở giai đoạn cuối huấn luyện, nhóm tác giả này quan sát thấy mất mát log trên tập kiểm định bắt đầu tăng lên ngay cả khi lỗi phân loại trên tập đó vẫn giữ nguyên: mạng đang quá khớp các ước lượng xác suất chứ không phải quyết định phân loại. Co giãn nhiệt độ (:numref:`sec_classification`) khắc phục phần lớn hiện tượng này chỉ bằng một số vô hướng duy nhất được khớp trên tập kiểm định riêng. Đây chính là tham số nhiệt độ dùng trong chưng cất tri thức, nay được tận dụng để làm dịu các dự đoán quá tự tin.

<!--en:231481ef-->
Phép hiệu chỉnh hậu nghiệm như vậy có thể đi xa tới đâu? Ký hiệu $\bar{\mathbf{p}}(\mathbf{q})$ là tần suất lớp thực nghiệm thực tế tính trên mọi đầu vào mà mô hình xuất ra vector xác suất $\mathbf{q}$. Vì mọi entropy chéo đều tách thành tổng của một entropy và một phân kỳ KL, áp dụng đồng nhất thức đó có điều kiện tại từng vector dự đoán $\mathbf{q}$ sẽ chia mất mát log trên tập kiểm định thành hai phần:

<!--en:9284eb3f-->
Số hạng thứ nhất đo độ sai lệch hiệu chỉnh theo đơn vị nat: nó triệt tiêu khi và chỉ khi các biến cố thực tế xảy ra đúng với tần suất mà xác suất dự đoán của mô hình khẳng định. Số hạng thứ hai là độ bất định vẫn còn lại về nhãn thực ngay cả sau khi đã biết dự đoán của mô hình. Mọi phép ánh xạ lại xác suất dự đoán sau huấn luyện đều có thể kéo số hạng thứ nhất về không, nhưng không bao giờ giảm được số hạng thứ hai. Co giãn nhiệt độ chỉ đơn giản là một họ ánh xạ một tham số như thế – vô cùng gọn nhẹ, dù một số vô hướng duy nhất không thể sửa được mô hình vừa quá tự tin ở một số lớp vừa thiếu tự tin ở các lớp khác. Tổng quát hơn, mọi quy tắc chấm điểm hợp thức đều có phép phân rã tương tự thành một số hạng phân kỳ và một số hạng entropy :cite:`Gneiting.Raftery.2007`.

<!--en:e798f114-->
### Entropy tương đối so với độ đo tham chiếu

<!--en:dd615881-->
Trong :numref:`subsec_mdl-differential-entropy`, chúng ta đã gặp một đặc điểm bất tiện của entropy vi phân: đổi đơn vị từ mét sang xăng-ti-mét làm giá trị của nó dịch lên $\ln 100$. Ngược lại, phân kỳ KL hoàn toàn không đổi vì cả hai hàm mật độ trong tỷ số đều co giãn theo cùng một hệ số. Ta có thể đem lại tính bất biến hệ tọa độ tương tự cho entropy bằng cách đo nó so với một mật độ tham chiếu $m$, thông qua định nghĩa $-\int p \log(p/m)\,dx = -D_{\textrm{KL}}(p\|m)$. Entropy vi phân thông thường $h$ chỉ là trường hợp riêng $m = 1$ trong hệ đơn vị mà ta tình cờ chọn. Vì mật độ đều bằng một trên mỗi mét không phải cùng một độ đo với mật độ đều bằng một trên mỗi xăng-ti-mét, độ dịch $\ln 100$ kia thực chất là một phép đổi độ đo tham chiếu ngầm. :citet:`Jaynes.1968` suy ra dạng tương đối này như giới hạn của entropy rời rạc trên các lưới chia ngày càng mịn; nhờ đó, nguyên lý entropy cực đại mang hình thức tự nhiên là "ở gần độ đo tham chiếu nhất có thể trong phạm vi các ràng buộc cho phép". Sai khác một dấu trừ, số hạng phạt KL trong bộ tự mã hóa biến phân (:numref:`subsec_mdl-variational-bottleneck`) chính là một entropy kiểu này với phân phối tiên nghiệm đóng vai trò $m$, giải thích vì sao nó bất biến dưới các phép tái tham số hóa trơn của không gian tiềm ẩn.

<!--en:0b7a4e8f-->
## Mã hóa và nén dữ liệu

<!--en:ee8c3a56-->
### Nén không cần mô hình

<!--en:ca28237f-->
Mọi bộ nén trong :numref:`sec_mdl-coding-compression` đều dựa vào một mô hình xác suất tường minh để dự đoán ký hiệu tiếp theo. Họ thuật toán Lempel–Ziv loại bỏ hoàn toàn yêu cầu đó. LZ77 :cite:`Ziv.Lempel.1977` thay thế mỗi chuỗi con lặp lại bằng một con trỏ ngắn trỏ ngược về lần xuất hiện trước, trong khi LZ78 :cite:`Ziv.Lempel.1978` xây dựng từ điển các cụm ký hiệu ngay trong lúc quét tệp. Đáng chú ý là cả hai thuật toán đều có tính *phổ quát*: với mọi nguồn dừng và ergodic (hiểu nôm na là nguồn mà thống kê dài hạn bộc lộ qua một mẫu dài duy nhất), độ dài mã trung bình của chúng tiến dần tới tốc độ entropy thực khi tệp dài ra, dù không ai cung cấp trước thông tin gì về nguồn phát. Tuy vậy, trong thực tế tốc độ hội tụ về giới hạn đó khá chậm. Trên tác phẩm *The Time Machine*, `zlib` (kết hợp LZ77 với mã hóa Huffman) tốn $2.84$ bit mỗi ký tự, trong khi mô hình đếm đơn giản ở :numref:`subsec_mdl-lm-compressor` – dự đoán từng ký tự từ ba ký tự liền trước – đã giảm xuống còn $2.55$.

<!--en:7e225c8f-->
### Mã hóa hoàn trả bit

<!--en:1bdf9c43-->
Một mô hình biến tiềm ẩn như bộ tự mã hóa biến phân không thể điều khiển trực tiếp bộ mã hóa số học trong :numref:`subsec_mdl-arithmetic-coding`. Bộ mã hóa cần xác suất biên chính xác $p(x)$, trong khi mô hình chỉ cung cấp ELBO (:numref:`sec_mdl-latent-em-elbo`), tức một cận dưới của $\log p(x)$ dựng từ phân phối hậu nghiệm xấp xỉ $q(z \mid x)$. Đáng ngạc nhiên là cận dưới đó vẫn ứng với một độ dài tệp nén hoàn toàn đạt được, nhờ một tính đối ngẫu tinh tế: giải mã một luồng nén về mặt toán học chính là lấy mẫu. Nếu đưa các bit ngẫu nhiên vào một bộ giải mã thiết kế cho $q(z \mid x)$, nó sẽ tiêu thụ xấp xỉ $\log_2 1/q(z \mid x)$ bit và xuất ra một mẫu tiềm ẩn $z$ tuân theo phân phối $q$.

<!--en:aedd0e83-->
*Mã hóa hoàn trả bit* biến nhận xét này thành một lược đồ thực tiễn. Giả sử bên gửi đã có sẵn một tệp nén chứa các điểm dữ liệu trước đó; vì nén tốt đã loại bỏ tính dư thừa, các bit ở cuối tệp trông không khác gì chuỗi tung đồng xu ngẫu nhiên. Để mã hóa điểm dữ liệu mới $x$, bên gửi mượn $\log_2 1/q(z \mid x)$ bit từ cuối tệp và "giải mã" chúng bằng $q(z \mid x)$ để rút ra biến tiềm ẩn $z$. Tiếp đó, bên gửi mã hóa $x$ bằng $p(x \mid z)$ và mã hóa $z$ bằng tiên nghiệm $p(z)$, rồi nối cả hai vào tệp. Để khôi phục $x$, bên nhận đảo ngược quy trình: giải mã $z$ từ tiên nghiệm, giải mã $x$ từ $p(x \mid z)$, sau đó *mã hóa lại* $z$ bằng $q(z \mid x)$, trả đúng các bit đã mượn về chỗ cũ. Tổng cộng, tệp dài thêm $\log_2 1/p(x \mid z) + \log_2 1/p(z)$ bit và ngắn bớt $\log_2 1/q(z \mid x)$ bit, nên mức tăng ròng kỳ vọng theo $q$ đúng bằng âm ELBO. Vì bên nhận phải hoàn tác các bước của bên gửi theo thứ tự vào sau ra trước, bộ mã hóa nền bên dưới phải hoạt động như một ngăn xếp. Lập luận hoàn trả bit bắt nguồn từ :citet:`Wallace.1990` và :citet:`Hinton.Van-Camp.1993`, còn :citet:`Frey.Hinton.1997` đã xây dựng bộ mã hóa hoạt động thực tế đầu tiên dựa trên mã hóa số học truyền thống (vốn hoạt động như hàng đợi). Các hệ đếm bất đối xứng :cite:`Duda.2013` mang cấu trúc ngăn xếp tự nhiên, và nhờ chúng, :citet:`Townsend.Bird.Barber.2019` đã nén thành công tập MNIST bằng một bộ tự mã hóa biến phân nhỏ ở tỷ lệ sát ngay mức âm ELBO.

<!--en:71f3fe1f-->
### Độ dài mô tả vượt ra ngoài mã hai phần

<!--en:90b82ad3-->
Mã hai phần trong :numref:`subsec_mdl-mdl` mã hóa tường minh các tham số mô hình ở một độ chính xác được chọn trước, khiến tổng độ dài mô tả nhạy cảm với mức độ rời rạc hóa không gian tham số. Mã *tiền tuần tự* (prequential code) tránh hoàn toàn việc truyền tham số. Thay vào đó, nó mã hóa từng điểm dữ liệu bằng mô hình được khớp trên các điểm đã gặp tính đến thời điểm ấy, hệt như mô hình đếm thích nghi ở :numref:`subsec_mdl-lm-compressor`, nên chi phí học mô hình được hấp thụ trực tiếp vào độ dài mã dữ liệu. :citet:`Blier.Ollivier.2018` dùng mã hóa tiền tuần tự để nén nhãn huấn luyện của mạng nơ-ron sâu và thu được độ dài mã ngắn hơn hẳn so với cả mã hai phần lẫn mã biến phân (áp dụng mã hóa hoàn trả bit cho trọng số mạng). Ngay cả một mạng thừa tham số nặng nề vẫn nén tốt nhãn dữ liệu khi đo theo cách này. :citet:`Grunwald.2007` phát triển sâu cả mã tiền tuần tự lẫn phương pháp hợp lý cực đại chuẩn hóa – bộ mã cực tiểu hóa độ hối tiếc trường hợp xấu nhất so với mô hình tốt nhất trong họ được chọn sau khi biết toàn bộ dữ liệu. Đẩy quan điểm nén này tới giới hạn lý thuyết sẽ dẫn đến độ phức tạp Kolmogorov, tức độ dài chương trình máy tính ngắn nhất in ra dữ liệu đó; khái niệm này thống nhất mọi ý tưởng nêu trên dù nổi tiếng là không thể tính được bằng thuật toán :cite:`Li.Vitanyi.2019`.

<!--en:aa0d5d2d-->
### Hằng số trong quy luật mở rộng quy mô

<!--en:8c0f0f75-->
Trong :numref:`sec_scaling-laws`, mất mát trên tập kiểm định của các mô hình ngôn ngữ qua nhiều bậc quy mô được mô hình hóa bằng một hằng số $E$ cộng với hai số hạng hàm lũy thừa suy giảm theo số lượng tham số và theo số lượng token huấn luyện :cite:`hoffmann2022training`. Rất dễ muốn diễn giải $E$ là entropy thực của văn bản tự nhiên, và trong trường hợp lý tưởng, $E$ quả thực tương ứng với tốc độ entropy trên mỗi token (:numref:`subsec_mdl-entropy-rate`) – ngưỡng sàn mà không mất mát kỳ vọng nào xuống thấp hơn được. Tuy nhiên, trong thực tế, $E$ chỉ là hằng số hồi quy ngoại suy từ những mức mất mát còn nằm cao hơn nó đáng kể, chứ không phải phép đo trực tiếp tốc độ entropy. Công trình trước đó của :citet:`kaplan2020scaling` khớp các đường cong mở rộng quy mô tương tự mà không hề có hằng số cộng nào – một phép xấp xỉ chắc chắn sẽ vỡ ở quy mô đủ lớn vì mất mát không thể giảm xuống dưới sàn entropy. Cũng cần nhớ rằng $E$ được tính trên mỗi token: không thể so sánh trực tiếp các hằng số khớp dưới những bộ tách token khác nhau trước khi quy đổi cả hai về số bit trên mỗi byte (:numref:`subsec_bits-per-byte`).

<!--en:91d5bbee-->
## So sánh các phân phối

<!--en:41aa6e51-->
### Phân kỳ Rényi và quyền riêng tư

<!--en:e2855dc6-->
Một thuật toán ngẫu nhiên làm rò rỉ bao nhiêu thông tin về một bản ghi huấn luyện đơn lẻ khi ta chạy nó lặp đi lặp lại? Quyền riêng tư vi phân hình thức hóa mức rò rỉ này thành một phân kỳ giữa hai phân phối đầu ra của thuật toán trên hai tập dữ liệu chỉ khác nhau đúng một bản ghi đó. Vì SGD đảm bảo quyền riêng tư vi phân bơm nhiễu ở mọi bước gradient và chạy qua hàng nghìn vòng lặp, ta cần một phân kỳ ghép nối gọn gàng qua các bước độc lập. Phân kỳ Rényi bậc $\alpha$ :cite:`Renyi.1961`,

<!--en:09037f16-->
sở hữu đúng tính chất này. Hãy để ý rằng hàm logarit nằm *bên ngoài* tổng, trong khi phân kỳ f áp dụng hàm lồi ngay bên trong tổng. Vì tổng phân tích được thành tích trên các tọa độ độc lập, hàm logarit biến tích đó thành tổng, nên $D_\alpha$ cộng tính gọn gàng qua các bước độc lập giống như phân kỳ KL và khác với phân kỳ $\chi^2$ hay khoảng cách biến thiên toàn phần. Quyền riêng tư vi phân Rényi :cite:`Mironov.2017` chặn trên $D_\alpha$ cho một bước nhiễu đơn lẻ rồi cộng cận đó xuyên suốt toàn bộ quá trình huấn luyện. Tuy phân kỳ KL cũng có tính cộng qua các bước, nó chỉ kiểm soát tỷ số mật độ log $\log(p(x)/q(x))$ về mặt trung bình. Vì $D_\alpha$ tăng đơn điệu theo $\alpha$, nội suy từ phân kỳ KL khi $\alpha \to 1$ đến tỷ số log trường hợp xấu nhất khi $\alpha \to \infty$, việc chọn bậc $\alpha$ lớn hơn giúp bảo vệ cả trước những đầu ra hiếm gặp nhưng rò rỉ mạnh. :citet:`Van-Erven.Harremoes.2014` cung cấp danh mục đầy đủ các giới hạn và bất đẳng thức này, còn Bài tập :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d trong :numref:`sec_mdl-divergences-distances` liên hệ $D_\alpha$ với họ phân kỳ $\alpha$.

<!--en:61740827-->
### Hình học thông tin

<!--en:ca692b58-->
Trong :numref:`sec_mdl-divergences-distances`, khai triển Taylor nhanh cho thấy mọi phân kỳ f trơn giữa $q_{\boldsymbol\theta + \mathbf{h}}$ và $q_{\boldsymbol\theta}$ đều rút gọn đến bậc hai về dạng toàn phương $\tfrac12 f''(1)\, \mathbf{h}^\top \mathbf{I}(\boldsymbol\theta)\, \mathbf{h}$ theo ma trận thông tin Fisher. Thoạt nhìn điều này giống một sự trùng hợp đại số, nhưng định lý Chentsov chứng minh rằng kết quả không thể khác đi được. Một dạng toàn phương xác định dương gán độ dài cho mỗi bước vô cùng bé $\mathbf{h}$, biến không gian các phân phối thành một đa tạp Riemann (đo các bước dịch chuyển cục bộ, trong khi các metric ở :numref:`sec_mdl-what-is-a-divergence` đo khoảng cách toàn cục giữa hai phân phối). Đối với các phân phối trên tập hữu hạn, Chentsov chứng minh rằng thông tin Fisher, sai khác một hằng số nhân dương, là metric Riemann *duy nhất* bất biến khi thay dữ liệu thô bằng một thống kê đủ :cite:`Cencov.1982`. Mọi phân kỳ f đều chia sẻ tính bất biến này: vì có thể lấy mẫu lại dữ liệu từ thống kê đủ mà không cần biết $\boldsymbol\theta$, bất đẳng thức xử lý dữ liệu ở :numref:`subsec_mdl-f-div-data-processing` áp dụng theo cả hai chiều và buộc dấu bằng xảy ra. Hệ quả là xấp xỉ bậc hai cục bộ của bất kỳ phân kỳ f trơn nào cũng phải là bội của thông tin Fisher. Thực hiện các bước hạ gradient có độ dài đo trong hình học này sẽ dẫn tới gradient tự nhiên, được K-FAC xấp xỉ bằng một tích Kronecker cho mỗi tầng (:numref:`subsec_mdl-preconditioning-ladder`), còn miền tin cậy KL của :numref:`sec_ppo` xét đến bậc hai chính là một hình cầu trong metric ấy. :citet:`Amari.2016` trình bày trọn vẹn góc nhìn hình học này, chỉ ra cách hiểu ước lượng hợp lý cực đại và cả hai bước của thuật toán EM (:numref:`sec_mdl-latent-em-elbo`) như những phép chiếu trực giao.

<!--en:e66547a1-->
### Phân kỳ Sinkhorn và khoảng cách Wasserstein lát cắt

<!--en:ae9603d6-->
Biến khoảng cách vận chuyển tối ưu thành hàm mất mát thực dụng trên các minibatch nhiều chiều vấp phải hai trở ngại: chi phí tính toán và độ chệch thống kê. Điều chuẩn entropy (:numref:`subsec_mdl-sinkhorn`) giải quyết bài toán tính toán nhưng lại sinh ra một độ chệch tinh vi: chi phí vận chuyển có điều chuẩn từ một phân phối tới chính nó luôn dương ngặt, khiến mô hình huấn luyện nhằm cực tiểu hóa đại lượng này có xu hướng co lại thành phân phối hẹp hơn dữ liệu thực. Phân kỳ Sinkhorn trong Bài tập :exref:`ex_mdl-divergences-distances-sinkhorn-divergences` của :numref:`sec_mdl-test-functions-transport` khắc phục điều đó bằng cách trừ đi trung bình cộng của hai chi phí tự vận chuyển. Đằng sau bài tập ấy là định lý bảo chứng cho nó như một hàm mục tiêu huấn luyện đáng tin cậy: trên miền bị chặn, khi dùng khoảng cách Euclid hoặc bình phương của nó làm chi phí nền, phân kỳ Sinkhorn luôn không âm, bằng không khi và chỉ khi hai phân phối trùng nhau, và hội tụ về không khi và chỉ khi mô hình hội tụ theo phân phối về dữ liệu :cite:`Feydy.Sejourne.Vialard.ea.2019`.

<!--en:04881087-->
Khoảng cách Wasserstein *lát cắt* (sliced Wasserstein) đi theo hướng hoàn toàn khác. Nếu chiếu hai mẫu nhiều chiều lên một đường thẳng một chiều duy nhất, bài toán vận chuyển tối ưu rút gọn thành thao tác sắp xếp các giá trị hình chiếu (:numref:`sec_mdl-optimal-transport`). Lấy trung bình chi phí một chiều này trên nhiều hướng ngẫu nhiên sẽ cho khoảng cách Wasserstein lát cắt :cite:`Bonneel.Rabin.Peyre.ea.2015`. Điểm khó trong không gian nhiều chiều là một hướng ngẫu nhiên hiếm khi trùng với không gian con nơi hai phân phối thực sự khác biệt. Để vượt qua hạn chế đó, :citet:`Deshpande.Zhang.Schwing.2018` huấn luyện một bộ phân biệt nhằm trích xuất các đặc trưng giàu thông tin rồi tính khoảng cách Wasserstein lát cắt trong không gian đặc trưng học được thay vì trên điểm ảnh thô.

<!--en:1f2dd48b-->
### Critic Lipschitz trong Wasserstein GAN

<!--en:295af25a-->
Bài toán đối ngẫu Kantorovich–Rubinstein ở :numref:`sec_mdl-optimal-transport` tối ưu hóa trên họ hàm 1-Lipschitz, một ràng buộc mà mạng nơ-ron thông thường không tự động thỏa mãn. :numref:`sec_gan_objectives` so sánh ba cách chính để áp đặt ràng buộc này (cắt ngọn trọng số, chuẩn hóa phổ và phạt gradient), còn :numref:`sec_gan_convergence` phân tích chi tiết số hạng phạt gradient. Cụ thể, số hạng phạt của :citet:`Gulrajani.Ahmed.Arjovsky.ea.2017` kéo chuẩn gradient của critic về gần một tại các điểm nội suy ngẫu nhiên giữa mẫu thật và mẫu sinh, phản ánh sự kiện hình học rằng critic tối ưu có độ dốc bằng một dọc theo các tia vận chuyển nối những cặp điểm ghép đôi (Bài tập :exref:`ex_mdl-test-functions-transport-optimal-critics`d của :numref:`sec_mdl-test-functions-transport`).

<!--en:7f1cebf5-->
### Hạ gradient biến phân Stein

<!--en:bb75a17e-->
Lấy mẫu từ phân phối $Q$ chỉ biết thông qua hàm điểm $s_Q$ thông thường đòi hỏi phải chạy một bước ngẫu nhiên dài (:numref:`sec_mdl-scores`). Trong :numref:`sec_mdl-ksd`, ta đã thấy độ lệch Stein hạt nhân đo khoảng cách từ phân phối mẫu $P$ đến mô hình $Q$ như vậy. Hạ gradient biến phân Stein :cite:`Liu.Wang.2016` biến độ lệch đó thành một thuật toán tất định chủ động dịch chuyển một tập hạt về phía $Q$. Xuất phát từ đám mây điểm ban đầu bất kỳ có phân phối $P$, mỗi hạt $y$ dịch chuyển từng bước nhỏ dọc theo trường vận tốc

<!--en:c2cab908-->
Hai số hạng bên trong kỳ vọng đóng vai trò bổ trợ nhau. Số hạng thứ nhất là trung bình có trọng số hạt nhân của các hàm điểm quanh $y$, dẫn các hạt leo lên những vùng có mật độ xác suất cao hơn. Số hạng thứ hai là lực đẩy tách $y$ ra xa các hạt lân cận, đảm nhận vai trò của nhiễu ngẫu nhiên trong động lực học Langevin; thiếu nó, mọi hạt sẽ sụp về cùng một đỉnh phân phối duy nhất. Khi chuẩn hóa trên hình cầu đơn vị của không gian Hilbert hạt nhân tái tạo ở :numref:`sec_mdl-ksd`, trường vận tốc này chính là hướng giảm dốc nhất của $D_{\textrm{KL}}(P\|Q)$, làm giảm phân kỳ KL với tốc độ $\|v\| = \mathrm{KSD}(P, Q)$. Thật thú vị là cùng một toán tử Stein vừa dùng làm kiểm định độ phù hợp vừa làm quy tắc vận chuyển hạt. Dù các hạt vẫn cần nhiều bước nhỏ, phép cập nhật hoàn toàn tất định và các hạt tự dàn trải phối hợp với nhau, giúp phương pháp rất phù hợp để xấp xỉ phân phối hậu nghiệm chỉ với vài chục hạt, chẳng hạn tập trọng số của một mạng nơ-ron nhỏ như trong bài báo gốc.

<!--en:0e8ee723-->
## Thông tin tương hỗ

<!--en:c8b9966a-->
### Bộ mã tiệm cận dung lượng kênh

<!--en:5b7fc8fe-->
Định lý mã hóa kênh của Shannon (:numref:`subsec_mdl-channel-capacity`) bảo đảm rằng truyền thông tin cậy luôn khả thi ở mọi tốc độ thấp hơn dung lượng kênh, nhưng chứng minh của ông dựa trên các sổ mã ngẫu nhiên tốn thời gian giải mã tăng theo hàm mũ. Thu hẹp khoảng cách từ định lý tồn tại đó tới phần cứng thực tế đã mất hàng thập niên. Mã kiểm tra chẵn lẻ mật độ thấp (LDPC), giải mã hiệu quả bằng thuật toán truyền thông điệp trên đồ thị nhân tử thưa, tiến sát dung lượng kênh một cách ấn tượng trong thực tế :cite:`Richardson.Urbanke.2008`. Mã phân cực (polar codes) :cite:`Arikan.2009` còn tiến xa hơn một bước: đây là họ mã tường minh đầu tiên được chứng minh chặt chẽ đạt tới dung lượng trên các kênh đối xứng đầu vào nhị phân, với cả mã hóa lẫn giải mã chỉ tốn $O(n \log n)$ phép toán cho khối độ dài $n$. Các chuẩn vô tuyến 5G hiện đại đều đưa cả hai họ mã này vào vận hành.

<!--en:4cf7227a-->
### Nén có mất mát học được

<!--en:3a5bd207-->
Trong :numref:`subsec_mdl-rate-distortion`, chúng ta đã suy ra đường cong tốc độ–độ méo chính xác cho nguồn Gauss. Đối với ảnh chụp tự nhiên, không có hàm tốc độ–độ méo dạng đóng nào được biết, nên mọi bộ mã hóa–giải mã ảnh học từ dữ liệu đều biểu diễn một điểm vận hành thực tế nằm phía trên đường biên chưa biết đó. :citet:`Balle.Laparra.Simoncelli.2017` huấn luyện đồng thời ba thành phần: bộ mã hóa, bộ giải mã và một *mô hình entropy* xác định phân phối xác suất học được trên biểu diễn tiềm ẩn đã lượng tử hóa. Vì phép làm tròn có gradient bằng không hầu khắp nơi, họ thay bước lượng tử hóa bằng nhiễu đều cộng tính trong lúc huấn luyện. Hàm mục tiêu cực tiểu hóa $R + \lambda D$, trong đó tốc độ $R$ là độ dài mã hóa số học của biến tiềm ẩn dưới mô hình entropy (:numref:`sec_mdl-coding-compression`) và $D$ là độ méo tái tạo của ảnh giải mã; thay đổi $\lambda$ sẽ quét dọc đường cong tốc độ–độ méo của bộ nén bằng cách chọn điểm có hệ số góc $-\lambda$. Trong công trình tiếp theo, :citet:`Balle.Minnen.Singh.ea.2018` đặt điều kiện cho mô hình entropy dựa trên một biến tiềm ẩn thứ hai nhỏ hơn gọi là *siêu tiên nghiệm* (hyperprior), giúp nắm bắt biến thiên không gian về độ phức tạp của ảnh và giảm đáng kể tốc độ bit ở cùng chất lượng thị giác.

<!--en:4071a501-->
## Ước lượng thông tin tương hỗ

<!--en:9164835c-->
### Cận trên

<!--en:d22a5b6d-->
Mọi bộ ước lượng biến phân xây dựng trong :numref:`sec_mdl-mi-estimation` đều là cận *dưới* của thông tin tương hỗ. Điều đó hữu ích khi bạn muốn cực đại hóa thông tin chung, nhưng không thể chứng nhận rằng một biểu diễn học được chỉ giữ lại *ít* thông tin về thuộc tính nhạy cảm cần loại bỏ. Để có một cận trên thực sự, ta cần tiếp cận mật độ có điều kiện $p(z \mid x)$ do bộ mã hóa ngẫu nhiên cung cấp. Nút thắt thông tin biến phân (:numref:`subsec_mdl-variational-bottleneck`) là một cận trên như thế, sử dụng xấp xỉ biên cố định $r(z)$. Cận trên tỷ số log tương phản (CLUB) :cite:`Cheng.Hao.Dai.ea.2020` loại bỏ luôn nhu cầu chọn $r(z)$: phương pháp này lấy trung bình $\log p(z \mid x)$ trên các cặp ghép đúng trong minibatch rồi trừ đi trung bình trên các cặp ghép lệch. Khi $p(z \mid x)$ là mật độ thực của bộ mã hóa, CLUB là một cận trên theo kỳ vọng. Tuy nhiên, giữa một biểu diễn và một thuộc tính cần bảo vệ không có sẵn mật độ có điều kiện giải tích nào, nên người ta buộc phải khớp một mạng nơ-ron thay thế. Khi ấy, tính chất cận trên chỉ còn đúng nếu phân phối có điều kiện xấp xỉ nằm gần phân phối đồng thời thực hơn so với tích hai phân phối biên theo phân kỳ KL – một điều kiện không thể kiểm chứng nếu thiếu chính hàm mật độ mà ta chưa biết ngay từ đầu.

<!--en:5c8575b1-->
### Độ chệch và phương sai của các cận

<!--en:c8d02af2-->
Ngay cả khi được cung cấp critic tối ưu chính xác, các cận biến phân vẫn đối mặt với sự đánh đổi gay gắt: cận NWJ không chệch về mặt trung bình nhưng chịu phương sai rất lớn, còn InfoNCE có phương sai thấp nhưng bị chặn trên tại $\log N$ (:numref:`subsec_mdl-exact-critics`). :citet:`Poole.Oord.Alemi.ea.2019` đưa vào một tham số trộn duy nhất nội suy trơn giữa hai cận, cho phép điều chỉnh linh hoạt dọc theo sự đánh đổi này. Nghiêm trọng hơn, :citet:`Song.Ermon.2020b` chứng minh rằng sự bùng nổ phương sai mang tính bản chất chứ không phải hệ quả riêng của một hàm mục tiêu nào: với cả cận NWJ lẫn cận Donsker–Varadhan, phương sai của bộ ước lượng tăng theo hàm mũ theo thông tin tương hỗ thực, ngay cả khi dùng critic chính xác. Giải pháp họ đề xuất là cắt ngọn tỷ số mật độ của critic nhằm kìm hãm phương sai với cái giá phải trả là làm xuất hiện độ chệch. Tóm lại, mọi biện pháp hiện có chỉ dịch chuyển sai số qua lại giữa phương sai và độ chệch chứ không triệt tiêu được nó.

<!--en:6ab2338b-->
Vì thông tin tương hỗ thực hiếm khi được biết trên dữ liệu thực tế, chính nhóm tác giả trên gợi ý các phép kiểm tra tính tự nhất quán không cần đáp án chuẩn: một bộ ước lượng đáng tin cậy phải giữ nguyên giá trị khi ghép thêm một hàm tất định của một biến vào chính biến đó, và phải tăng gấp đôi khi thay một cặp $(X, Y)$ bằng hai bản sao độc lập của nó. Trên các tập dữ liệu ảnh, những bộ ước lượng thông dụng được họ đánh giá đều trượt các bài kiểm tra cơ bản này. Theo quy tắc kinh nghiệm thực tế, hãy luôn đối chiếu mọi ước lượng thông tin tương hỗ cỡ vài nat được báo cáo với logarit của kích thước batch, và chỉ tin dùng một bộ ước lượng trên dữ liệu của bạn sau khi kiểm chứng rằng nó vượt qua các phép kiểm tra tính nhất quán đó ngay trên tập dữ liệu ấy.

<!--en:161096d4-->
### Mạng có nhiễu và góc nhìn nút thắt cổ chai

<!--en:9cf578d6-->
Cuộc tranh luận về nén thông tin trong :numref:`subsec_mdl-compression-debate` khởi phát khi :citet:`Tishby.Zaslavsky.2015` đề xuất biểu diễn từng tầng của mạng nơ-ron lên mặt phẳng biên nút thắt thông tin (:numref:`sec_mdl-information-bottleneck`), theo dõi giá trị cực đại của $I(Y; Z)$ đạt được ứng với mỗi mức $I(X; Z)$. Tuy nhiên, như ta đã thấy ở tiểu mục đó, ý tưởng này vướng một rào cản toán học: trong mạng tất định nhận đầu vào liên tục, $I(X; Z)$ về mặt hình thức bằng vô cùng, không để lại đường cong nén hữu hạn nào để theo dõi. :citet:`Goldfeld.Berg.Greenewald.ea.2019` làm cho bài toán trở nên đặt chỉnh bằng cách bơm nhiễu Gauss nhỏ vào các kích hoạt ẩn, giúp $I(X; Z)$ hữu hạn. Dưới mô hình có nhiễu này, $I(X; Z)$ quả thực có thể giảm trong quá trình huấn luyện, và các tác giả truy nguyên sự sụt giảm đó về hiện tượng phân cụm hình học khi biểu diễn ẩn của các mẫu cùng lớp kéo lại gần nhau. Họ lập luận rằng chính sự phân cụm này mới là điều mà các ước lượng thông tin tương hỗ chia giỏ trước đây trên mạng tất định thực sự đo được.

<!--en:e8db4f80-->
## Tài liệu chung về lý thuyết thông tin

<!--en:f3e47eb0-->
**Sách**

<!--en:5d2dbe48-->
- [Elements of Information Theory – Cover & Thomas](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X): giáo trình sau đại học kinh điển xây dựng entropy, phân kỳ KL (trong sách gọi là entropy tương đối), thông tin tương hỗ và các quy tắc dây chuyền từ những nguyên lý đầu tiên, song hành cùng mã hóa nguồn, dung lượng kênh và lý thuyết tốc độ–độ méo; đồng hành với :numref:`sec_mdl-information_theory`, :numref:`sec_mdl-coding-compression` và :numref:`sec_mdl-mutual-information`.

<!--en:1c9c53df-->
- [Information Theory, Inference, and Learning Algorithms – David MacKay](https://www.inference.org.uk/mackay/itila/): đọc miễn phí trực tuyến; đan xen chặt chẽ lý thuyết thông tin với học máy xuyên suốt cuốn sách, với các chương về mã ký hiệu và mã luồng (bao gồm mã hóa số học) bổ trợ cho :numref:`sec_mdl-coding-compression`.

<!--en:1fa9ddc6-->
- [Information Theory: From Coding to Learning – Polyanskiy & Wu](https://www.cambridge.org/9781108832908): giáo trình sau đại học hiện đại hướng tới thống kê và học máy, trình bày sâu về phân kỳ f, biểu diễn biến phân và xử lý dữ liệu, đồng hành cùng :numref:`sec_mdl-divergences-distances` và :numref:`sec_mdl-mutual-information`; bộ [bài giảng ghi chép MIT 6.441](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/) làm nền tảng cho cuốn sách cũng được mở miễn phí.

<!--en:4940a6ad-->
- [Computational Optimal Transport – Peyré & Cuturi](https://optimaltransport.github.io/book/): bao quát khoảng cách Wasserstein, điều chuẩn entropy và vòng lặp Sinkhorn cho khoa học dữ liệu, bổ trợ nửa phần vận chuyển tối ưu của :numref:`sec_mdl-test-functions-transport`; toàn văn cũng có trên [arXiv](https://arxiv.org/abs/1803.00567).

<!--en:ae356d1b-->
- [The Minimum Description Length Principle – Peter Grünwald](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/): phát triển học thống kê dưới góc nhìn nén dữ liệu qua mã hai phần và mã phổ quát, mở rộng nội dung :numref:`subsec_mdl-mdl`; các ý tưởng cốt lõi cũng được trình bày trong một [bài hướng dẫn miễn phí](https://arxiv.org/abs/math/0406077).

<!--en:b4a79945-->
**Khóa học, bài hướng dẫn và phần mềm**

<!--en:912d6a39-->
- [Stanford EE376A Information Theory – Tsachy Weissman](https://web.stanford.edu/class/ee376a/): khóa học dễ tiếp cận kèm [bài giảng ghi chép](https://web.stanford.edu/class/ee376a/files/scribes/lecture_notes.pdf) công khai do sinh viên ghi chép về entropy, mã tiền tố và tập điển hình, bổ trợ cho :numref:`sec_mdl-information_theory` và :numref:`sec_mdl-coding-compression`.

<!--en:268070ac-->
- [Visual Information Theory – Christopher Olah](https://colah.github.io/posts/2015-09-Visual-Information/): bài giới thiệu trực quan giàu hình ảnh đi từ độ dài từ mã tới entropy, entropy chéo và thông tin tương hỗ; đồng hành cùng :numref:`sec_mdl-information_theory`, :numref:`sec_mdl-coding-compression` và :numref:`sec_mdl-mutual-information`.

<!--en:ce625855-->
- [From GAN to WGAN – Lilian Weng](https://lilianweng.github.io/posts/2017-08-20-gan/): bài tổng quan mạch lạc so sánh các hàm mất mát KL, Jensen–Shannon và Wasserstein cho mô hình sinh, song song với :numref:`sec_mdl-divergences-distances` và :numref:`sec_mdl-test-functions-transport`.

<!--en:bc259aa4-->
- [POT: Python Optimal Transport – Flamary et al.](https://pythonot.github.io/): thư viện Python mã nguồn mở cung cấp bộ giải cho cả vận chuyển tối ưu chính xác lẫn vòng lặp Sinkhorn có điều chuẩn entropy, hữu ích khi tính các khoảng cách của :numref:`sec_mdl-optimal-transport` trên dữ liệu riêng của bạn.

<!--en:13e6eab6-->
- [Generative Modeling by Estimating Gradients of the Data Distribution – Yang Song](https://yang-song.net/blog/2021/score/): bài hướng dẫn dễ đọc giải thích vì sao hàm điểm tránh được hằng số chuẩn hóa và cách khớp hàm điểm khớp chúng vào dữ liệu (bao quát :numref:`sec_mdl-scores`) trước khi tiến tới lấy mẫu và mô hình khuếch tán.

<!--en:d63f4e40-->
**Các bài báo nền tảng**

<!--en:ab57dafd-->
- [Language Modeling Is Compression – Delétang et al.](https://arxiv.org/abs/2309.10668): kết hợp bộ mã hóa số học với xác suất dự đoán token kế tiếp của mô hình ngôn ngữ – đúng ý tưởng được minh họa trong :numref:`subsec_mdl-lm-compressor`.

<!--en:6a1067d6-->
- [f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization – Nowozin et al.](https://arxiv.org/abs/1606.00709): chỉ ra rằng mọi phân kỳ f đều dẫn tới một hàm mục tiêu huấn luyện đối kháng thông qua cận dưới liên hợp Fenchel, như được suy ra trong :numref:`sec_mdl-f-gan-dual`.

<!--en:ebed8555-->
- [A Kernel Two-Sample Test – Gretton et al.](https://jmlr.org/papers/v13/gretton12a.html): giới thiệu độ lệch trung bình cực đại (MMD), bộ ước lượng hai mẫu không chệch và kiểm định giả thuyết tương ứng từ :numref:`sec_mdl-ipm-mmd`.

<!--en:ac6b4748-->
- [Wasserstein GAN – Arjovsky et al.](https://arxiv.org/abs/1701.07875): thay phân kỳ Jensen–Shannon bằng khoảng cách Wasserstein-1 để gradient vẫn giàu thông tin ngay cả khi hai miền giá không giao nhau; đồng hành cùng :numref:`sec_mdl-optimal-transport`.

<!--en:d6f3fa17-->
- [Estimation of Non-Normalized Statistical Models by Score Matching – Aapo Hyvärinen](https://jmlr.org/papers/v6/hyvarinen05a.html): khớp các mô hình chưa chuẩn hóa bằng cách khớp gradient của mật độ log với dữ liệu rồi khử hàm điểm dữ liệu chưa biết nhờ tích phân từng phần – hai bước then chốt của :numref:`sec_mdl-scores`.

<!--en:58989f40-->
- [A Kernelized Stein Discrepancy for Goodness-of-fit Tests – Liu, Lee & Jordan](https://proceedings.mlr.press/v48/liub16.html): kiểm định xem một mẫu có sinh ra từ mô hình chỉ biết qua hàm điểm hay không bằng các phép tính hạt nhân theo cặp, như trình bày ở :numref:`sec_mdl-ksd`.

<!--en:9c21094d-->
- [The Information Bottleneck Method – Tishby, Pereira & Bialek](https://arxiv.org/abs/physics/0004057): phát biểu bài toán nén $X$ đồng thời bảo toàn thông tin về $Y$, khuôn khổ được nghiên cứu trong :numref:`sec_mdl-information-bottleneck`.

<!--en:a3fdafab-->
- [Estimating Mutual Information – Kraskov, Stögbauer & Grassberger](https://arxiv.org/abs/cond-mat/0305641): ước lượng thông tin tương hỗ của các biến liên tục từ khoảng cách láng giềng gần nhất – bộ ước lượng ở :numref:`subsec_mdl-ksg` làm nền tảng cho hàm [`mutual_info_regression`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html) của scikit-learn.

<!--en:9fed735f-->
- [On Variational Bounds of Mutual Information – Poole et al.](https://arxiv.org/abs/1905.06922): thống nhất các cận Barber–Agakov, Donsker–Varadhan, NWJ và InfoNCE trong cùng một khuôn khổ và phân tích sự đánh đổi độ chệch – phương sai của chúng, đồng hành cùng :numref:`sec_mdl-mi-variational-bounds`.

<!--en:e06d1664-->
- [Representation Learning with Contrastive Predictive Coding – van den Oord et al.](https://arxiv.org/abs/1807.03748): giới thiệu hàm mất mát InfoNCE như một cận dưới của thông tin tương hỗ cho học biểu diễn tự giám sát, được phát triển trong :numref:`sec_mdl-infonce`.

<!--en:e67f7d89-->
[Thảo luận](https://d2l.discourse.group/t/36867)
