<!--en:a8bb76ca-->
# Khử nhiễu và hàm điểm

<!--en:75d7c82e-->
Một mạng được huấn luyện bằng sai số bình phương sẽ học kỳ vọng có điều kiện của biến mục tiêu khi biết đầu vào (:numref:`sec_gan_beyond`). Do đó, khi làm nhiễu một điểm dữ liệu sạch $\mathbf{x}_0 \sim p$ bằng nhiễu Gauss đẳng hướng $\sigma \boldsymbol\epsilon$ để tạo ra $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$, bộ khử nhiễu bình phương tối thiểu tối ưu chính là kỳ vọng hậu nghiệm $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$. Theo *công thức Tweedie* :cite:`Robbins.1956,Miyasawa.1961,Efron.2011`, kỳ vọng hậu nghiệm này được xác định trực tiếp bởi gradient của log-mật độ dữ liệu nhiễu $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$, còn gọi là *hàm điểm* (score function). Hơn nữa, :citet:`Vincent.2011` đã chứng minh rằng việc hồi quy một mạng về hàm điểm của hạt nhân nhiễu loạn Gauss sẽ khớp được $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$ mà không cần biết mật độ dữ liệu gốc $p$.

<!--en:15fee751-->
Học hàm điểm thay vì học trực tiếp mật độ giúp tránh hằng số chuẩn hóa bất khả tính trong các mô hình dựa trên năng lượng, đồng thời vẫn cung cấp trường vector cần thiết để sinh mẫu thông qua các phương pháp MCMC dựa trên gradient như động lực học Langevin. Trong mục này, trước hết ta giới thiệu một hỗn hợp Gauss hai chiều mà trên đó mật độ, hàm điểm và kỳ vọng hậu nghiệm đều có dạng chính xác ở mọi mức nhiễu. Ta dùng bài toán chuẩn này để kiểm chứng công thức Tweedie, phân tích vì sao một mô hình hàm điểm huấn luyện ở bất kỳ mức nhiễu đơn lẻ $\sigma$ nào cũng không thể đồng thời phân giải cấu trúc mode cục bộ lẫn trọng số mode toàn cục, và cuối cùng áp dụng khử nhiễu một mức cho ảnh Fashion-MNIST.

<!--en:5a419206-->
## Ví dụ xuyên suốt

<!--en:d04fb858-->
Ta cần một phân phối mà mọi đại lượng trong chương đều tính được chính xác ở mọi mức nhiễu, để mỗi trường học được và mỗi bộ lấy mẫu đều đối chiếu được với chân lý gốc. Một hỗn hợp các phân phối Gauss trên mặt phẳng đáp ứng tốt yêu cầu đó. Hỗn hợp của ta gồm ba thành phần có kỳ vọng $(-2.5, -1.5)$, $(2.5, -1.5)$ và $(0, 2.5)$, trọng số pha trộn $\pi_k = 0.5, 0.3, 0.2$ và chung độ lệch chuẩn $s = 0.5$ trên mỗi tọa độ. Các mode nằm cách xa nhau so với bề rộng của chúng nên mật độ có những thung lũng sâu ngăn cách ở giữa, còn bộ trọng số không bằng nhau tạo ra phép thử rõ ràng để phát hiện sai sót của bộ lấy mẫu.

<!--en:372928da-->
*Hàm điểm* của một mật độ $p$ là gradient của logarit mật độ đó, $\nabla \log p(\mathbf{x})$ – một trường vector chỉ theo hướng mà mật độ tăng nhanh nhất. Đối với hỗn hợp $p(\mathbf{x}) = \sum_k \pi_k\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I})$, hàm điểm có dạng

<!--en:f139bcdd-->
Mỗi thành phần kéo điểm đang xét về phía kỳ vọng riêng của nó, và các lực kéo này được lấy trung bình có trọng số theo các *độ nhận trách nhiệm* (responsibilities) $r_k(\mathbf{x})$, tức xác suất hậu nghiệm để $\mathbf{x}$ được sinh ra từ thành phần thứ $k$ (:numref:`fig_diffusion-score-field`). Các trọng số $\pi_k$ chỉ đi vào biểu thức thông qua những độ nhận trách nhiệm này. Ở gần một mode, có một độ nhận trách nhiệm xấp xỉ bằng một bất kể các trọng số bằng bao nhiêu, nên trọng số pha trộn chỉ làm thay đổi hàm điểm ở vùng thung lũng – nơi hầu như không có điểm dữ liệu nào rơi vào. Nhận xét này nghe có vẻ vô hại, nhưng nó sẽ quyết định những gì một mô hình hàm điểm có thể học được.

<!--en:5cf19119-->
![Hàm điểm là gradient của log-mật độ. Trái: một mật độ hai mode trong không gian một chiều (trên) và hàm điểm của nó (dưới), triệt tiêu tại cả hai mode lẫn đáy thung lũng ở giữa. Phải: ví dụ xuyên suốt với mật độ biểu diễn bằng các đường đồng mức tô bóng và trường hàm điểm biểu diễn bằng các mũi tên hướng về phía các mode (độ dài mũi tên đã được cắt ngưỡng).](../img/mdl-diffusion-score-field.svg)

<!--en:2642f573-->
Khi cộng nhiễu Gauss, một hỗn hợp Gauss vẫn là một hỗn hợp Gauss. Cộng nhiễu Gauss có độ lệch chuẩn $\sigma$ vào mẫu làm tăng phương sai mỗi thành phần thêm $\sigma^2$, tức $s^2$ trở thành $s^2 + \sigma^2$, nhờ đó mật độ, hàm điểm và kỳ vọng hậu nghiệm đều có công thức đóng ở mọi mức nhiễu. Lớp dưới đây tính cả ba đại lượng; đối số `alpha` là hệ số co giãn trên điểm dữ liệu sạch và được giữ bằng một cho tới mục tiếp theo.

<!--en:deb00be0-->
Xuyên suốt chương này, các bộ lấy mẫu trên hỗn hợp trên đều được đánh giá bằng cùng một bộ thước đo: trung bình âm log-hợp lý của các điểm sinh ra dưới mật độ thực, cùng ba chỉ số từ hàm `summary`. *Trọng số mode* đếm mỗi điểm cho kỳ vọng thành phần gần nhất. *Tỷ lệ lạc* (strays) là phần trăm số điểm nằm cách xa mọi kỳ vọng quá $3s = 1.5$. *Độ trải* (spread) là trung bình bình phương khoảng cách từ các điểm còn lại tới kỳ vọng gần nhất; vì đã loại các điểm lạc ra ngoài, chỉ số này không bao giờ vượt quá $(3s)^2 = 2.25$, và một bộ lấy mẫu trải quá rộng sẽ lộ diện chủ yếu qua tỷ lệ điểm lạc.

<!--en:9a67eaa1-->
Để trực quan hóa các đám mây điểm 2D song hành cùng các bản tóm tắt bằng số trên, hàm `scatter_panels` vẽ một hoặc nhiều tập mẫu đặt cạnh nhau trên cùng hệ trục tọa độ (có tùy chọn phủ thêm tập dữ liệu tham chiếu `data` màu xám nhạt ở nền):

<!--en:b01a27a7-->
Một bộ lấy mẫu hoàn hảo sẽ in ra kết quả thế nào? Các trọng số mode phải là $0.5$, $0.3$ và $0.2$ sai khác nhiễu lấy mẫu. Trong không gian hai chiều, bình phương khoảng cách từ một mẫu Gauss tới kỳ vọng của nó tuân theo phân phối mũ có kỳ vọng $2s^2 = 0.5$, do đó một tỷ lệ $e^{-(3s)^2/(2s^2)} = e^{-4.5} \approx 1\%$ số điểm sẽ rơi ra ngoài ngưỡng lạc, và độ trải của phần còn lại thấp hơn $0.5$ một chút. Ta kiểm chứng điều này trên 2000 mẫu ngẫu nhiên – cũng chính là tập huấn luyện cho các thí nghiệm hai chiều của mục này.

<!--en:866ab11a-->
Các mẫu in ra khớp đúng với dự đoán. Đây là bộ giá trị chuẩn mà mọi bộ lấy mẫu trên hỗn hợp này hướng tới. Riêng chỉ số âm log-hợp lý cần một lưu ý nhỏ: khoảng $2.5$ nat mỗi điểm chính là entropy của hỗn hợp, nên không mô hình mật độ nào chấm điểm dữ liệu mới thấp hơn mức đó tính trung bình, và các điểm từ một bộ lấy mẫu đúng cũng đạt xấp xỉ con số này dưới mật độ $p$. Đối với một bộ lấy mẫu, đây là giá trị mục tiêu cần khớp chứ không phải cận cần đánh bại: các điểm co cụm sát các mode sẽ có âm log-hợp lý thấp hơn, còn các điểm rơi xuống thung lũng sẽ có giá trị cao hơn.

<!--en:7c167b7d-->
## Bộ khử nhiễu tối ưu

<!--en:97ee1d18-->
Bài toán hồi quy nêu ở đầu mục có hai mục tiêu tự nhiên: bản thân điểm dữ liệu sạch và vector chỉ hướng về điểm đó. Đồng nhất thức liên kết hai nghiệm tối ưu của chúng là kết quả quan trọng nhất của mục này.

<!--en:c64fb05a-->
### Nhiễu và mục tiêu hồi quy

<!--en:8ceacdf9-->
Chọn một mức nhiễu $\sigma > 0$, lấy mẫu một điểm sạch $\mathbf{x}_0 \sim p$ cùng nhiễu Gauss chuẩn tắc $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, rồi tạo điểm nhiễu $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$. Mật độ $p_\sigma$ của nó là mật độ dữ liệu được làm mờ bởi phân phối Gauss có bề rộng $\sigma$, luôn dương và trơn ở mọi nơi ngay cả khi $p$ không có tính chất đó. Một bộ khử nhiễu $D$ được huấn luyện để cực tiểu hóa $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$. Sai số bình phương đạt cực tiểu tại kỳ vọng có điều kiện của mục tiêu khi biết đầu vào – kết quả đã nhắc lại ở đầu mục này (:numref:`sec_gan_beyond`) – nên bộ khử nhiễu tối ưu chính là *kỳ vọng hậu nghiệm* $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$: trung bình của mọi điểm sạch có thể đã sinh ra $\tilde{\mathbf{x}}$, được gia quyền theo mức độ hợp lý của từng điểm.

<!--en:27ec3d73-->
Cùng phép hồi quy đó có thể nhắm tới một mục tiêu khác. Khi biết điểm sạch, điểm nhiễu phân phối Gauss quanh nó, và hàm điểm của mật độ có điều kiện này bằng

<!--en:01bd9008-->
tức một vector hướng từ điểm nhiễu chỉ ngược về điểm sạch. Phương pháp *khớp hàm điểm qua khử nhiễu* (denoising score matching) hồi quy một trường vector $\mathbf{s}_{\boldsymbol\theta}$ về vector mục tiêu này :cite:`Vincent.2011`:

<!--en:d6e52403-->
Nghiệm cực tiểu một lần nữa là kỳ vọng có điều kiện, nay là của hàm điểm có điều kiện, và định lý của Vincent xác định chính xác đại lượng đó: *hàm điểm của dữ liệu nhiễu bằng kỳ vọng hậu nghiệm của hàm điểm có điều kiện*,

<!--en:55cd4860-->
Chứng minh chỉ gói gọn trong hai dòng áp dụng quy tắc Bayes. Mật độ dữ liệu nhiễu là mật độ sạch làm mờ bởi nhiễu, $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\, d\mathbf{x}_0$. Lấy đạo hàm dưới dấu tích phân, viết gradient của hạt nhân thành tích của chính hạt nhân đó với gradient logarit của nó, rồi chia hai vế cho $p_\sigma(\tilde{\mathbf{x}})$:

<!--en:88f14be5-->
Phân số thu được chính là quy tắc Bayes cho phân phối hậu nghiệm $p(\mathbf{x}_0 \mid \tilde{\mathbf{x}})$, nên vế phải là kỳ vọng hậu nghiệm của hàm điểm có điều kiện, tức :eqref:`eq_diffusion-posterior-mean-score`. Hai dòng biến đổi trên hoàn toàn không dùng tới giả thiết nhiễu có phân phối Gauss; các điều kiện cho phép đưa toán tử gradient vào trong dấu tích phân được trình bày tại :numref:`sec_mdl-denoising-score-matching`.

<!--en:f74c7fc4-->
Như vậy, phép hồi quy trên các cặp mẫu nhiễu tự động khớp được hàm điểm của $p_\sigma$ dù ta chưa từng viết tường minh biểu thức mật độ đó ra. Đây là lý do cốt lõi giúp toàn bộ chương này huấn luyện được các mô hình sinh chỉ bằng hồi quy: ta không tính được hàm điểm của dữ liệu gốc, nhưng lại tính được chính xác hàm điểm của lượng nhiễu do chính ta cộng vào.

<!--en:bc53a216-->
### Công thức Tweedie

<!--en:40d693bf-->
Hai bài toán hồi quy – nhắm tới điểm sạch và nhắm tới $-\boldsymbol\epsilon/\sigma$ – có các biến mục tiêu liên hệ với nhau qua ánh xạ $\mathbf{x}_0 \mapsto (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$. Khi cố định $\tilde{\mathbf{x}}$, đây là một ánh xạ affine, nên hai nghiệm cực tiểu (hai kỳ vọng có điều kiện) cũng liên hệ với nhau bởi chính ánh xạ đó. Giải phương trình theo kỳ vọng hậu nghiệm cho ta *công thức Tweedie* :cite:`Efron.2011`,

<!--en:701440a2-->
Bộ khử nhiễu tốt nhất thực hiện một bước có độ dài $\sigma^2$ đi lên theo chiều hàm điểm của mật độ nhiễu (:numref:`fig_mdl-dyn-tweedie`). Do đó, bộ khử nhiễu, hàm điểm và bộ dự đoán nhiễu chỉ là ba cách viết khác nhau của cùng một kỳ vọng hậu nghiệm:

<!--en:8f3284ac-->
Một mạng được huấn luyện để xuất ra bất kỳ đại lượng nào trong ba đại lượng trên sẽ suy ra ngay hai đại lượng còn lại.

<!--en:5bfb0b69-->
Trường hợp đơn giản nhất cho thấy rõ ý nghĩa hình học của bước dịch chuyển này. Giả sử dữ liệu tuân theo phân phối Gauss $\mathcal{N}(\boldsymbol\mu, v\mathbf{I})$. Khi đó $p_\sigma = \mathcal{N}(\boldsymbol\mu, (v + \sigma^2)\mathbf{I})$ có hàm điểm $-(\tilde{\mathbf{x}} - \boldsymbol\mu)/(v + \sigma^2)$, và công thức Tweedie cho ra

<!--en:b9a9329e-->
Bộ khử nhiễu co độ lệch nhiễu so với kỳ vọng lại theo hệ số $v/(v + \sigma^2)$, và phương sai hậu nghiệm trên mỗi tọa độ bằng $v\sigma^2/(v + \sigma^2)$. Với $v = s^2 = 0.25$ và $\sigma = 0.3$, hệ số co bằng $0.74$, giúp giảm sai số bình phương trên mỗi tọa độ từ $\sigma^2 = 0.09$ xuống $0.066$. Ở xa vùng thung lũng, kỳ vọng hậu nghiệm của ví dụ xuyên suốt chính là phép co về kỳ vọng thành phần gần nhất này, nên tính gộp cả hai tọa độ của một điểm, bước khử nhiễu sẽ hạ sai số bình phương từ $0.18$ xuống khoảng $0.13$.

<!--en:c2060065-->
### Hàm điểm học được

<!--en:9935cb26-->
Liệu một hàm điểm học bằng mạng nơ-ron có tiệm cận được bộ khử nhiễu tối ưu đó không? Để kiểm tra, ta cần một mạng nơ-ron, và chương này dùng chung một mạng MLP nhỏ cho toàn bộ các thí nghiệm hai chiều. Ngoài tọa độ điểm, mạng còn đọc các giá trị sin và cosin của mức nhiễu (từ mục tiếp theo trở đi là của thời gian $t \in [0, 1]$ dọc theo đường nối từ dữ liệu sang nhiễu). Ở đây mức nhiễu cố định nên các đặc trưng tần số này không đóng vai trò gì. Từ mục tiếp theo trở đi, một mạng duy nhất phục vụ mọi mức nhiễu và phải phân biệt được các mức lân cận nhau, nên tần số trải từ 1 đến 64 radian trên mỗi đơn vị $t$, và các đặc trưng nhanh nhất hoàn thành khoảng mười chu kỳ trên đoạn $[0, 1]$. Cách mã hóa vị trí của :numref:`sec_positional-information`, vốn thiết kế cho các vị trí token nguyên lên tới hàng nghìn, sẽ gần như không đổi hoặc chỉ biến thiên tuyến tính trên đoạn ngắn này. Các mô hình sinh ít bước ở :numref:`sec_diffusion-few-step` sẽ hạ dải tần số xuống trở lại vì lý do được giải thích tại đó.

<!--en:9ffdeccd-->
Một vòng lặp huấn luyện duy nhất phục vụ xuyên suốt cả chương: chạy Adam trên minibatch mới kèm nhiễu mới ở mỗi bước. Vòng lặp cũng duy trì trung bình trượt hàm mũ (EMA) của trọng số – yếu tố phát huy vai trò từ :numref:`sec_diffusion-images` trở đi; chuỗi tài liệu của hàm liệt kê các tùy chọn còn lại.

<!--en:cc58a369-->
Đối với hỗn hợp Gauss, một mạng gồm hai tầng ẩn 128 đơn vị cực tiểu hóa :eqref:`eq_diffusion-dsm` trong 2000 bước, mỗi bước lấy 256 điểm từ 2000 điểm huấn luyện kèm nhiễu mới, và ta giữ lại hàm điểm đã huấn luyện như một hàm chỉ phụ thuộc vào tọa độ điểm.

<!--en:e4b2a173-->
Tại $\sigma = 0.3$, ta làm nhiễu 20 000 điểm mới rồi so sánh ba ước lượng cho điểm sạch: bản thân điểm nhiễu, kỳ vọng hậu nghiệm chính xác và bước Tweedie dùng hàm điểm đã huấn luyện.

<!--en:42e51d7d-->
Kỳ vọng hậu nghiệm chính xác kéo sai số bình phương từ $0.18$ xuống khoảng $0.13$, khớp đúng dự đoán từ trường hợp Gauss, và bước Tweedie dùng hàm điểm học được bám sát kết quả đó trong phạm vi khoảng một phần trăm. Chỉ sau 2000 bước trên 2000 điểm, mạng đã trở thành một bộ khử nhiễu gần như tối ưu, và do đó cung cấp một hàm điểm dùng được.

<!--en:65c52458-->
Tuy nhiên, xét trên tư cách một hàm điểm thì chất lượng của nó kém hơn vẻ bề ngoài một chút. Hàm điểm đi vào bộ khử nhiễu sau khi nhân với $\sigma^2 = 0.09$, nên xét theo kỳ vọng, phần sai số dư của bước Tweedie so với kỳ vọng hậu nghiệm bằng đúng $\sigma^4$ nhân với sai số bình phương trung bình của hàm điểm; số hạng chéo triệt tiêu vì sai số của kỳ vọng hậu nghiệm có trung bình bằng không khi biết $\tilde{\mathbf{x}}$. Khoảng chênh nhỏ cỡ $0.001$ do đó tương ứng với sai số hàm điểm $\tfrac12\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$ vào khoảng $0.06$. Một bộ khử nhiễu trông gần như hoàn hảo vẫn có thể mang trường hàm điểm lệch thấy rõ, mà trường hàm điểm mới chính là thứ dẫn đường cho bộ lấy mẫu.

<!--en:24331c68-->
### Hàm điểm và hằng số chuẩn hóa

<!--en:931ccc28-->
Vì sao ta học hàm điểm thay vì học trực tiếp mật độ? Một mạng có đầu ra vô hướng $E_{\boldsymbol\theta}$, gọi là *năng lượng*, xác định mật độ thông qua *mô hình dựa trên năng lượng* (energy-based model),

<!--en:91603da5-->
Hằng số chuẩn hóa là thành phần làm cho việc học có ý nghĩa: vì tổng khối lượng xác suất cố định bằng một, việc nâng mật độ tại các điểm huấn luyện sẽ tự động hạ mật độ ở những vùng khác. Đáng tiếc là $Z_{\boldsymbol\theta}$ lại là tích phân trên toàn bộ không gian đầu vào và thay đổi sau mỗi bước cập nhật, còn gradient của log-hợp lý chứa số hạng $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$ – một kỳ vọng buộc phải ước lượng bằng cách lấy mẫu từ chính mô hình, trên thực tế thường thông qua chuỗi Markov. Hàm điểm hoàn toàn không cần biết tới $Z_{\boldsymbol\theta}$ vì $Z_{\boldsymbol\theta}$ không phụ thuộc vào $\mathbf{x}$: $\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta} = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}$.

<!--en:ea31d3ae-->
Một trường vector $\mathbf{s}$ được so sánh với dữ liệu thông qua *phân kỳ Fisher*, tức trung bình bình phương khoảng cách giữa hai trường tại những nơi có dữ liệu:

<!--en:5f365f80-->
Biểu thức này chứa hàm điểm chưa biết của dữ liệu, nhưng *đồng nhất thức của Hyvärinen* :cite:`Hyvarinen.2005` khử được nó trong phương pháp *khớp hàm điểm* (score matching) nhờ tích phân từng phần: sai khác một hằng số, $D_{\mathrm{F}}$ bằng $\mathbb{E}_{p}[\tfrac12\|\mathbf{s}\|^2 + \nabla \cdot \mathbf{s}]$, một trung bình trên dữ liệu không chứa hằng số chuẩn hóa và không cần chạy chuỗi Markov (:numref:`sec_mdl-score-matching`). Tuy nhiên, số hạng thứ hai $\nabla \cdot \mathbf{s}$ – vết của ma trận Jacobi của $\mathbf{s}$ – tiêu tốn một lượt lan truyền ngược cho mỗi chiều đầu vào, quá đắt đỏ đối với dữ liệu ảnh. Phép khử nhiễu gỡ bỏ nốt chi phí đó: theo định lý của Vincent, :eqref:`eq_diffusion-dsm` chính là phân kỳ Fisher tới $p_\sigma$ sai khác một hằng số cộng.

<!--en:1dbdba49-->
## Giới hạn của một mức nhiễu đơn lẻ

<!--en:9f81cb71-->
Một bộ khử nhiễu huấn luyện tại một mức nhiễu chỉ cung cấp hàm điểm của một phân phối đã làm mờ $p_\sigma$. Để lấy mẫu từ $p$, thứ ta cần là hàm điểm của $p$, nên câu hỏi đầu tiên là nên chọn $\sigma$ bằng bao nhiêu.

<!--en:4c99c160-->
### Chọn mức nhiễu

<!--en:883be293-->
Mức nhiễu nhỏ gặp hai trở ngại. Trở ngại thứ nhất mang tính thống kê. Đối với dữ liệu có mật độ trơn như ví dụ xuyên suốt, mục tiêu hồi quy $-\boldsymbol\epsilon/\sigma$ phình lên theo $1/\sigma$ trong khi hàm điểm trung bình mà nó nhắm tới vẫn bị chặn; do đó khi $\sigma$ nhỏ, mục tiêu hầu hết là nhiễu và mạng khớp rất kém. Ngay cả hàm điểm chính xác cũng để lại phương sai của mục tiêu quanh kỳ vọng có điều kiện trong hàm mất mát, và trong không gian $d$ chiều thì mức sàn này tăng theo $d/\sigma^2$ khi $\sigma$ co nhỏ (:numref:`sec_mdl-denoising-score-matching`). Vì vậy, hàm mất mát khử nhiễu đi ngang ở một mức cao hơn không rất nhiều không hề là dấu hiệu cho thấy mạng kém.

<!--en:2db2f752-->
Trở ngại thứ hai đặc biệt nghiêm trọng đối với ảnh – loại dữ liệu được cho là tập trung gần một tập chiều thấp bên trong không gian điểm ảnh :cite:`Bengio.Courville.Vincent.2013`. Ta hãy xét trường hợp cực đoan khi dữ liệu nằm trên một đường thẳng trong mặt phẳng. Nhiễu làm đường thẳng dày lên thành một dải mà theo phương vuông góc với nó, $p_\sigma$ là phân phối Gauss có phương sai $\sigma^2$, nên thành phần hàm điểm cắt ngang dải bằng $-\tilde{x}_2/\sigma^2$ tại khoảng cách $\tilde{x}_2$ tính từ đường thẳng (Bài tập :exref:`ex_denoising-data-on-a-line`). Hệ số góc của nó là $-1/\sigma^2$, tăng không giới hạn khi $\sigma \to 0$. Theo phương cắt ngang dải, mục tiêu $-\epsilon_2/\sigma$ trùng khít với hàm điểm này nên khó khăn ở đó không phải do nhiễu ngẫu nhiên: mạng buộc phải biểu diễn một trường dựng đứng như vách đá cắt ngang qua tập dữ liệu, trong khi dọc theo tập dữ liệu thì mục tiêu lại chủ yếu là nhiễu.

<!--en:1b0d2c5e-->
Mức nhiễu lớn gặp vấn đề ngược lại. Bài toán hồi quy có điều kiện tốt, nhưng lời giải thu được là hàm điểm của $p_\sigma$ chứ không phải của $p$. Xét một thành phần Gauss $\mathcal{N}(\boldsymbol\mu, s^2\mathbf{I})$ trong không gian $d$ chiều, hai hàm điểm lần lượt là $-(\mathbf{x} - \boldsymbol\mu)/(s^2 + \sigma^2)$ và $-(\mathbf{x} - \boldsymbol\mu)/s^2$; lấy trung bình bình phương chuẩn hiệu của chúng dưới phân phối $p$ cho ta độ chệch

<!--en:fddbf6a0-->
Ban đầu độ chệch tăng theo bậc $\sigma^4$. Với $s = 0.5$ và $d = 2$, độ chệch bằng $0.0004$ tại $\sigma = 0.05$, bằng $0.28$ tại $\sigma = 0.3$ và lên tới $2.6$ tại $\sigma = 1$; hỗn hợp ba mode tách biệt rõ cũng có giá trị gần như y hệt. Khi chia cho độ lớn của hàm điểm sạch $\tfrac12 \mathbb{E}_p\|\nabla \log p\|^2 = d/(2s^2)$, tỷ số trở thành $(\sigma^2/(s^2 + \sigma^2))^2$, chỉ phụ thuộc vào $\sigma/s$. Xét theo căn bậc hai trung bình bình phương, hàm điểm làm trơn sai lệch không quá $10\%$ so với hàm điểm sạch chừng nào $\sigma < s/3 \approx 0.17$, nên ta có thể kỳ vọng độ chệch bắt đầu gây ảnh hưởng rõ quanh ngưỡng đó.

<!--en:17233bb2-->
Nằm giữa hai thái cực trên hẳn phải có một mức nhiễu tốt nhất. Ta huấn luyện mạng tại bảy mức nhiễu trải từ $0.05$ đến $1$ với hai hạt giống mỗi mức, rồi ước lượng phân kỳ Fisher :eqref:`eq_diffusion-esm` của từng mạng so với hàm điểm sạch trên 20 000 điểm kiểm tra, đặt cạnh đường độ chệch của hàm điểm làm trơn chính xác.

<!--en:1bb1199e-->
Sai số học được vẽ nên một đường chữ U. Ở nhánh bên phải, nó bám sát đường độ chệch trong phạm vi khoảng $0.1$ từ $\sigma = 0.5$ trở đi: các mạng khớp tốt mục tiêu đã làm mờ, nhưng bản thân mục tiêu đó đã lệch khỏi phân phối sạch. Ở nhánh bên trái, sai số bật tăng trở lại dù độ chệch triệt tiêu, bởi mục tiêu lúc này chủ yếu là nhiễu khiến hạt giống thứ hai làm thay đổi một số sai số tới một nửa hoặc hơn. Mức tốt nhất nằm trong khoảng $\sigma = 0.1$ đến $0.2$ – bằng một phần năm đến hai phần năm bề rộng thành phần và xoay quanh ngưỡng $s/3$ của quy tắc độ chệch – với sai số khoảng $0.15$ đến $0.25$. Đó là quy tắc thực hành cho mô hình một mức nhiễu: đo $\sigma$ theo đơn vị thang độ trải của dữ liệu và chọn giá trị nhỏ nhất mà mạng vẫn còn khớp ổn định.

<!--en:787bf668-->
### Điểm mù đối với trọng số các mode

<!--en:da5fd3bc-->
Mức sai số $0.2$ theo phân kỳ Fisher nghe có vẻ nhỏ, nhưng nhỏ là so với cái gì? Hãy đem ví dụ xuyên suốt so sánh với một bản sao có ba trọng số mode bằng nhau. Mô hình mang bộ trọng số sai này mất $0.07$ nat độ hợp lý trên mỗi điểm – chính là phân kỳ Kullback–Leibler giữa hai hỗn hợp. Thế nhưng trường hàm điểm của nó chỉ khác trường hàm điểm thực thông qua các độ nhận trách nhiệm trong :eqref:`eq_diffusion-mixture-score`, mà những đại lượng này chỉ khác nhau ở vùng thung lũng nơi $p$ gần như bằng không; vì vậy phân kỳ Fisher – vốn lấy trung bình theo $p$ – hầu như không nhìn thấy sự khác biệt đó.

<!--en:2e897aa0-->
Ta tính cả hai phân kỳ bằng cầu phương số trên lưới $721 \times 721$ thay vì lấy mẫu, bởi hàm dưới dấu tích phân của phân kỳ Fisher tập trung ở vùng thung lũng nơi rất ít mẫu Monte Carlo rơi xuống, sau đó lặp lại phép so sánh khi cả hai hỗn hợp cùng được làm mờ bởi một mức nhiễu.

<!--en:2c45aac2-->
Giữa hai hỗn hợp sạch, phân kỳ Fisher chỉ vào khoảng $10^{-5}$ – thấp hơn bốn bậc độ lớn so với sai số của các mạng đã huấn luyện (không mạng nào xuống dưới $0.1$) – trong khi phân kỳ KL bằng $0.07$ nat. Do đó, một mô hình hàm điểm huấn luyện gần dữ liệu sạch không thể học được trọng số các mode: trường vector mang trọng số sai khớp dữ liệu tốt chẳng kém gì trường mang trọng số đúng (:numref:`sec_mdl-fisher-divergence`; Bài tập :exref:`ex_mdl-divergences-distances-score-blindness` trong :numref:`sec_mdl-scores`). Một hàm điểm có thể cực kỳ chính xác quanh vùng có dữ liệu nhưng vẫn hoàn toàn mù tịt về tần suất xuất hiện của từng mode.

<!--en:70fc4225-->
Nhiễu làm cho các trọng số trở nên hữu hình. Khi $\sigma$ tăng, các thành phần trải rộng tràn vào vùng thung lũng (:numref:`fig_diffusion-noise-ladder`), các độ nhận trách nhiệm bắt đầu khác nhau tại những nơi $p_\sigma$ có khối lượng xác suất đáng kể, kéo phân kỳ Fisher tăng lên khoảng $10^{-3}$ ở $\sigma = 0.5$ và $10^{-2}$ ở $\sigma = 1$, trong khi phân kỳ KL hầu như giữ nguyên. Tuy nhiên, ngay cả tại $\sigma = 1$ thì phân kỳ Fisher này vẫn nhỏ hơn trên mười lần so với mọi mức sai số mạng trong phép quét ở trên, nên chỉ riêng việc thêm nhiễu chưa giúp học trọng số dễ dàng ngay được. Thay đổi quan trọng đầu tiên mà nhiễu mang lại là giúp các chuỗi lấy mẫu băng qua được thung lũng.

<!--en:2e457a0d-->
![Ví dụ xuyên suốt được làm mờ bởi nhiễu Gauss có độ lệch chuẩn $\sigma$ tăng dần; các dấu cộng đánh dấu kỳ vọng của từng thành phần. Khi $\sigma$ tăng, các thung lũng ngăn cách giữa các mode đầy dần lên cho tới khi chỉ còn lại một gò rộng duy nhất tại $\sigma = 2$.](../img/mdl-diffusion-noise-ladder.svg)

<!--en:55a61c67-->
### Lấy mẫu bằng hàm điểm

<!--en:e7291aa6-->
Chỉ cần hàm điểm là đủ để lấy mẫu, và cách đơn giản nhất để làm điều đó đã có tuổi đời hơn một thế kỷ. Vào năm 1908, Paul Langevin viết ra một phương trình dạng này cho hạt lơ lửng trong chất lỏng, vừa chịu lực đẩy có hướng vừa bị các phân tử xung quanh va đập ngẫu nhiên. Ở dạng rời rạc, *động lực học Langevin* xuất phát từ một điểm bất kỳ và lặp lại phép cập nhật

<!--en:f0f7975e-->
với kích thước bước nhỏ $h$. Thành phần trôi đẩy điểm đi lên theo chiều tăng của log-mật độ, còn nhiễu ngăn không cho điểm sụp hẳn vào tâm một mode. Trong giới hạn thời gian liên tục, $p$ là phân phối dừng bất cứ khi nào $\mathbf{s} = \nabla \log p$ (:numref:`sec_mdl-langevin-sampling`), và một chuỗi chạy đủ dài sẽ quên đi vị trí khởi tạo. Phép cập nhật rời rạc có độ lệch nhỏ: đối với phân phối Gauss có phương sai $v$, phương sai dừng của chuỗi bằng $v/(1 - h/(4v))$, dư khoảng năm phần trăm cho các thành phần của ta tại $h = 0.05$. Trong công thức cập nhật không hề xuất hiện mật độ, nên bất kỳ trường vector nào cũng dẫn động được chuỗi, kể cả một mạng học được vốn không phải là gradient của hàm vô hướng nào.

<!--en:e6993ce0-->
Ta khởi tạo 2000 chuỗi từ $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ để mỗi mode nhận khoảng một phần ba số chuỗi ban đầu, rồi chạy 2000 bước với $h = 0.05$ trên năm trường vector: hàm điểm chính xác của $p$; hàm điểm chính xác của $p_\sigma$ tại $\sigma = 1$ và $\sigma = 0.3$ (in ra là `p_1` và `p_0.3`); cùng hai mạng trong phép quét được huấn luyện tại $\sigma = 0.3$ nhưng đem dùng như thể chúng là hàm điểm của $p$. Trường chính xác tại $0.3$ là mục tiêu mà hai mạng bắt chước, nên nó giúp tách bạch đâu là hệ quả của bản thân mức nhiễu và đâu là sai số riêng của mạng.

<!--en:3b3a0aa3-->
Khi dùng hàm điểm chính xác của $p$, liệu các chuỗi có kết thúc với bộ trọng số $0.5$, $0.3$ và $0.2$ không? Về lý thuyết là có, nếu 2000 bước đủ dài để chuỗi quên đi điểm xuất phát. Các chuỗi chạy ở $\sigma = 1$ sẽ lấy mẫu từ $p_\sigma$, nơi mỗi thành phần có phương sai $s^2 + \sigma^2 = 1.25$ trên từng tọa độ – gấp năm lần phương sai của $p$. Lặp lại phép tính của bộ lấy mẫu hoàn hảo với $2 \cdot 1.25$ thay cho $2s^2$ cho ra dự đoán $e^{-2.25/2.5} \approx 41\%$ điểm lạc và độ trải xấp xỉ $1$, chỉ gấp đôi dữ liệu sạch vì độ trải đã cắt bỏ các điểm lạc.

<!--en:c8a5226a-->
Hàm điểm chính xác của $p$ kéo mọi chuỗi vào đúng các mode với độ trải cục bộ chuẩn xác, nhưng trọng số giữa các mode vẫn giữ nguyên ở mức khởi tạo ($\approx 1/3$ mỗi mode). Bởi các thung lũng ngăn cách nằm cao hơn các mode từ 10 đến 12 nat trên mặt thế năng $-\log p$, thời gian thoát Kramers kỳ vọng lên tới cỡ $10^6$ bước tại $h = 0.05$ (Bài tập :exref:`ex_denoising-escaping-mode`); 2000 bước không thể nào trộn đều giữa các mode. Ngược lại, tại $\sigma = 1$, nhiễu lấp đầy thung lũng giúp các chuỗi trộn lẫn và khôi phục đúng trọng số ($0.5, 0.3, 0.2$), nhưng chúng lại lấy mẫu từ phân phối trải rộng $p_1$ (phương sai thành phần $s^2 + \sigma^2 = 1.25$, sinh ra $\approx 41\%$ điểm lạc và độ trải gần bằng $1$).

<!--en:da97d00d-->
Hai mạng huấn luyện ở $\sigma = 0.3$ xấp xỉ hàm điểm của $p_{0.3}$ (phương sai thành phần $0.34$, tỷ lệ điểm lạc $\approx 4\%$ và độ trải $\approx 0.6$). Mặc dù hàm điểm chính xác của $p_{0.3}$ hầu như chưa trộn qua nổi rào thế 7 đến 9 nat trong 2000 bước (làm dịch chuyển trọng số mode nặng nhất tối đa $0.03$), các mạng học được lại chuyển dịch nhiều khối lượng xác suất hơn giữa các mode do sai số xấp xỉ ở vùng thung lũng thưa dữ liệu vô tình tạo ra các rãnh trôi nhân tạo.

<!--en:f7f7c739-->
Tóm lại, việc dùng một mức nhiễu đơn lẻ vấp phải sự đánh đổi căn bản: $\sigma$ nhỏ giữ được các mode sắc nét nhưng giam chuỗi trong từng mode và khiến phân kỳ Fisher mù trước trọng số mode, trong khi $\sigma$ lớn trộn nhanh qua các mode nhưng chỉ lấy mẫu được mật độ đã bị làm trơn mạnh. :numref:`sec_diffusion-gaussian-paths` hóa giải nghịch lý này bằng cách tôi luyện (annealing) qua toàn bộ dải mức nhiễu từ thô đến tinh.

<!--en:8b205eab-->
## Khử nhiễu ảnh

<!--en:204e861a-->
Liệu những kết quả trên có còn đúng khi bước ra khỏi mặt phẳng hai chiều? Không có thành phần nào trong hàm mất mát khử nhiễu phụ thuộc vào số chiều dữ liệu, nên toàn bộ khuôn khổ áp dụng nguyên vẹn cho dữ liệu ảnh. Thứ ta mất đi là thước đo chân lý gốc: không thể tính chính xác kỳ vọng hậu nghiệm của ảnh thực, nên ta đối chiếu mạng nơ-ron với bộ khử nhiễu tốt nhất còn tính được tường minh là bộ khử nhiễu tuyến tính. Ta sử dụng tập Fashion-MNIST (:numref:`sec_fashion_mnist`) với giá trị điểm ảnh co giãn về đoạn $[-1, 1]$ (được nạp và hiển thị bằng hai hàm phụ trợ nhỏ) cùng nhiễu có độ lệch chuẩn $\sigma = 0.5$. Mạng gồm bốn tầng tích chập $3 \times 3$ với 32 kênh và hàm kích hoạt SiLU, được huấn luyện bằng cùng vòng lặp như mạng hàm điểm trong 600 bước với minibatch gồm 128 ảnh kèm nhiễu sinh mới ở mỗi bước. Ta huấn luyện mạng hai lần từ hai hạt giống khác nhau để mọi kết quả thu được đều có một lượt chạy độc lập kiểm chứng bên cạnh. Mạng dự đoán nhiễu $\boldsymbol\epsilon$, nên theo :eqref:`eq_diffusion-three-predictions`, đầu ra của mạng chia cho $-\sigma$ chính là hàm điểm của ảnh nhiễu trong không gian $784$ chiều – thu được mà không cần viết ra bất kỳ hàm mật độ nào – còn $\tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ là ảnh đã khử nhiễu.

<!--en:e276f188-->
Sau khi chuẩn bị xong các hàm phụ trợ, ta nạp ảnh Fashion-MNIST trên đoạn $[-1, 1]$, định nghĩa hàm mục tiêu dự đoán nhiễu `noise_loss` tại $\sigma = 0.5$ và huấn luyện hai hạt giống của mạng tích chập khử nhiễu bốn tầng trong 600 bước bằng `d2l.train_regression`:

<!--en:54cf8736-->
Hàm mất mát – tức sai số bình phương trung bình trên mỗi điểm ảnh của nhiễu dự đoán – đi ngang quanh mức $0.12$ ở cả hai hạt giống, cao hơn số không rất nhiều. Nhân con số đó với $\sigma^2 = 0.25$ ta được sai số bình phương của ảnh đã khử nhiễu, vào khoảng $0.03$ trên mỗi điểm ảnh; phép kiểm tra dưới đây xác nhận kết quả này trên những ảnh mạng chưa từng gặp.

<!--en:5d429226-->
Bây giờ ta xét mốc tham chiếu là bộ khử nhiễu *tuyến tính* tốt nhất. Nếu các ảnh tuân theo phân phối Gauss với kỳ vọng $\boldsymbol\mu$ và ma trận hiệp phương sai $\boldsymbol\Sigma$, công thức Tweedie sẽ cho ra phép co của trường hợp Gauss ở trên dọc theo từng vector riêng của $\boldsymbol\Sigma$ với hệ số riêng $\lambda/(\lambda + \sigma^2)$:

<!--en:c8bc8e0b-->
*Bộ lọc Wiener* này giữ lại những phương mà trên đó ảnh biến thiên mạnh hơn nhiễu và triệt tiêu các phương còn lại; đây là bộ khử nhiễu affine tốt nhất cho mọi phân phối có cùng kỳ vọng và hiệp phương sai đó (Bài tập :exref:`ex_denoising-linear-denoiser`). Ta ước lượng $\boldsymbol\mu$ và $\boldsymbol\Sigma$ từ 60 000 ảnh huấn luyện, rồi so sánh sai số bình phương trên mỗi điểm ảnh của đầu vào nhiễu, bộ lọc Wiener và cả hai mạng trên 1000 ảnh kiểm tra; bên cạnh mỗi giá trị trung bình, ô mã in kèm sai số chuẩn tính trên tập ảnh. Các hàng của hình minh họa lần lượt hiển thị ảnh sạch, phiên bản bị nhiễu, đầu ra của bộ lọc Wiener và đầu ra của mạng thứ nhất.

<!--en:2296cf05-->
Đầu vào nhiễu có sai số bình phương mỗi điểm ảnh bằng $\sigma^2 = 0.25$, bộ lọc tuyến tính tối ưu (Wiener) đạt $\approx 0.045$, còn cả hai mạng tích chập bốn tầng đều đạt $\approx 0.031$ (thấp hơn $30\%$, cách biệt hơn 20 lần sai số chuẩn). Trong khi bộ lọc Wiener kéo mọi bức ảnh về cùng một không gian con tuyến tính toàn cục duy nhất – để lại các biên mờ và nhiễu hạt ở nền – mạng tích chập chiếu các điểm nhiễu về đa tạp phi tuyến của ảnh trang phục (đối chiếu với Bài tập :exref:`ex_denoising-data-on-a-line`). Tuy nhiên, vì kỳ vọng hậu nghiệm lấy trung bình trên toàn bộ các ảnh sạch tương thích với $\tilde{\mathbf{x}}$, những kết cấu tần số cao tinh vi đã bị nhiễu xóa nhòa vẫn bị thay thế bằng một bản trung bình trơn nhẵn. Muốn biến một bộ khử nhiễu thành mô hình sinh giữ được độ sắc nét, ta cần tích phân xuyên qua nhiều mức nhiễu (:numref:`sec_diffusion-gaussian-paths` và :numref:`sec_diffusion-integration`).

<!--en:30ac03ff-->
## Tóm tắt

<!--en:bc779829-->
Cực tiểu hóa sai số khử nhiễu bình phương $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ cho $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ sẽ khôi phục kỳ vọng hậu nghiệm $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$. Theo định lý của Vincent và công thức Tweedie, $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$, nên việc dự đoán điểm sạch $\hat{\mathbf{x}}_0$, dự đoán nhiễu $\hat{\boldsymbol\epsilon}$ và dự đoán hàm điểm $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma$ chỉ là các phép tái tham số hóa affine của cùng một kỳ vọng có điều kiện duy nhất. Học hàm điểm giúp tránh được cả hằng số chuẩn hóa bất khả tính $Z_{\boldsymbol\theta}$ của mô hình dựa trên năng lượng lẫn vết ma trận Jacobi $\nabla \cdot \mathbf{s}$ của khớp hàm điểm tường minh. Dù vậy, việc chỉ dùng một mức nhiễu đơn lẻ $\sigma$ vấp phải sự đánh đổi gay gắt: $\sigma$ nhỏ sinh ra mục tiêu có phương sai lớn, gradient dốc đứng gần các đa tạp dữ liệu chiều thấp, sự mù của phân kỳ Fisher trước trọng số các mode và các chuỗi Langevin không thể trộn lẫn; ngược lại, $\sigma$ lớn trộn nhanh và khôi phục đúng trọng số mode nhưng chỉ lấy mẫu được mật độ $p_\sigma$ đã bị làm trơn quá mức.

<!--en:2294243a-->
## Bài tập

<!--en:1ad13b34-->
1. **Học không có chuẩn hóa.** Xét mô hình một chiều
   $\tilde{p}(x) = \exp(-E(x))$ với $E(x) = (x - \mu)^2 / (2 \tau^2)$,
   được khớp trên dữ liệu $x_1, \ldots, x_n$ nhận ít nhất hai giá trị phân biệt.
    1. Hãy cực đại hóa $\sum_i \log \tilde{p}(x_i)$ theo $\mu$ và $\tau$ mà không
       chuẩn hóa. Hình dạng của $\tilde{p}$ ở xa dữ liệu trông như thế nào khi
       hàm mục tiêu tiến tới cận trên đúng của nó?
    1. Hãy lặp lại với mô hình đã chuẩn hóa $\tilde{p} / Z$. Số hạng nào của
       hàm mục tiêu ngăn chặn sự suy biến ở ý đầu, và nghiệm cực đại lúc này
       bằng bao nhiêu?
    1. Mạng năng lượng thường kết thúc bằng một tầng tuyến tính có hệ số điều chỉnh đầu ra
       $c$. Hãy chứng minh rằng mật độ đã chuẩn hóa :eqref:`eq_diffusion-ebm` không
       phụ thuộc vào $c$. Phép tăng gradient trên riêng
       $-\sum_i E_{\boldsymbol{\theta}}(\mathbf{x}_i)$ sẽ làm gì với $c$?
   :exlabel:`ex_denoising-learning-without-normalization`

<!--en:6e8f9333-->
1. [code] **Ước lượng hằng số chuẩn hóa.** Một cách trực tiếp để tính
   hằng số chuẩn hóa $Z = \int e^{-E(\mathbf{x})}\, d\mathbf{x}$ của hàm năng lượng
   là lấy mẫu quan trọng (:numref:`sec_mdl-bayes-importance`): lấy mẫu
   $\mathbf{x}_1, \ldots, \mathbf{x}_n$ từ phân phối đề xuất $q$ rồi lấy trung bình các
   trọng số $w_i = e^{-E(\mathbf{x}_i)} / q(\mathbf{x}_i)$, vốn có kỳ vọng bằng
   $Z$. Chọn $E(\mathbf{x}) = \|\mathbf{x} - \mathbf{m}\|^2 / 2$ để phân phối
   đích sai khác hằng số chuẩn hóa là $\mathcal{N}(\mathbf{m}, \mathbf{I})$,
   và chọn phân phối đề xuất $q = \mathcal{N}(\mathbf{0}, \mathbf{I})$.
    1. Hãy suy ra
       $w / Z = \exp(\mathbf{m}^\top \mathbf{x} - \|\mathbf{m}\|^2 / 2)$ và
       dùng hàm sinh mômen của phân phối Gauss để chứng minh
       $\mathbb{E}_q[w / Z] = 1$ cùng
       $\mathbb{E}_q[(w / Z)^2] = \exp(\|\mathbf{m}\|^2)$. Từ đó hãy kết luận rằng
       sai số chuẩn tương đối của ước lượng dùng $n$ mẫu bằng
       $\sqrt{(e^{\|\mathbf{m}\|^2} - 1) / n}$. Cần bao nhiêu mẫu để đạt
       sai số tương đối bằng $0.1$ khi $\|\mathbf{m}\|^2 = 20$?
    1. Cho $\mathbf{m}$ là vector gồm toàn số một trong không gian $d$ chiều, sao cho
       phân phối đề xuất chỉ lệch đúng một độ lệch chuẩn trên mỗi tọa độ.
       Với $n = 10^5$, hãy ước lượng $Z$ cho $d \in \{2, 4, 8, 16, 32\}$, báo cáo
       tỷ số giữa ước lượng và giá trị thực $Z = (2\pi)^{d/2}$ cùng
       *kích thước mẫu hiệu dụng* $(\sum_i w_i)^2 / \sum_i w_i^2$, rồi đối chiếu
       cả hai với dự đoán ở ý đầu (kích thước mẫu hiệu dụng theo lý thuyết
       xấp xỉ $n\, e^{-\|\mathbf{m}\|^2}$). Vì sao giá trị đo được lại vượt quá mức dự đoán khi
       $d$ lớn, và điều đó hàm ý gì khi dùng chỉ số này làm công cụ chẩn đoán?
    1. Một bức ảnh có hàng trăm nghìn tọa độ. Kết quả trên cho bạn biết điều gì
       về việc ước lượng hằng số chuẩn hóa của mô hình dựa trên năng lượng
       cho ảnh, cũng như về việc huấn luyện mô hình đó bằng hợp lý cực đại?
   :exlabel:`ex_denoising-log-normal-weight`

<!--en:da1e0253-->
1. **Dữ liệu nằm trên một đường thẳng.** Giả sử dữ liệu nằm trên trục tọa độ thứ nhất của
   $\mathbb{R}^2$, tức $\mathbf{x}_0 = (u, 0)$ với $u \sim q$ theo một mật độ dương trơn
   $q$ trên $\mathbb{R}$, sao cho $p$ không có mật độ trên $\mathbb{R}^2$.
    1. Hãy chứng minh rằng
       $p_\sigma(\tilde{\mathbf{x}}) = q_\sigma(\tilde{x}_1)\, \mathcal{N}(\tilde{x}_2;\, 0, \sigma^2)$,
       trong đó $q_\sigma$ là $q$ được làm mờ bởi $\mathcal{N}(0, \sigma^2)$, và
       hãy viết biểu thức hàm điểm $\nabla \log p_\sigma$.
    1. Hãy chứng minh rằng thành phần thứ hai của hàm điểm có trung bình bình phương bằng
       $1 / \sigma^2$ dưới $p_\sigma$ và có hệ số góc theo $\tilde{x}_2$ bằng $-1 / \sigma^2$.
       Chuyện gì xảy ra với cả hai đại lượng này khi $\sigma \to 0$, và điều đó có ý nghĩa gì
       đối với một mạng phải biểu diễn hàm điểm ở mức nhiễu nhỏ?
    1. Hãy áp dụng công thức Tweedie :eqref:`eq_diffusion-tweedie`. Bộ khử nhiễu
       tối ưu tác động thế nào lên từng tọa độ của $\tilde{\mathbf{x}}$, và
       nó thực hiện phép toán hình học nào?
    1. Bây giờ giả sử dữ liệu nằm trên một không gian con tuyến tính $k$ chiều của
       $\mathbb{R}^d$. Hãy tính trung bình bình phương của thành phần hàm điểm
       vuông góc với không gian con đó.
   :exlabel:`ex_denoising-data-on-a-line`

<!--en:4a6fae78-->
1. **Dữ liệu hai điểm và sàn mất mát.** Xét phân phối một chiều
   $p = \tfrac12 \delta_{-1} + \tfrac12 \delta_{+1}$
   được làm nhiễu ở mức $\sigma$.
    1. Hãy tính kỳ vọng hậu nghiệm $\mathbb{E}[x_0 \mid \tilde{x}]$ bằng quy tắc
       Bayes, và chứng minh rằng kết quả bằng
       $\tilde{x} + \sigma^2 \frac{d}{d\tilde{x}} \log p_\sigma(\tilde{x})$
       đúng như công thức Tweedie :eqref:`eq_diffusion-tweedie` khẳng định.
    1. Bộ khử nhiễu tối ưu trả về giá trị nào tại $\tilde{x} = 0$? Vì sao
       đây là câu trả lời tốt nhất dưới sai số bình phương dù nó không phải là
       một giá trị dữ liệu sạch khả dĩ?
    1. Hãy viết giá trị cực tiểu của :eqref:`eq_diffusion-dsm` dưới dạng
       $\frac{1}{2 \sigma^4}\, \mathbb{E}\big[\operatorname{tr} \textrm{Cov}(\mathbf{x}_0 \mid \tilde{\mathbf{x}})\big]$,
       và chứng minh rằng giá trị này luôn dương với mọi phân phối dữ liệu không
       tập trung tại một điểm duy nhất.
    1. Đối với dữ liệu hai điểm trên, hãy viết giá trị cực tiểu thành tích phân một chiều
       theo $\tilde{x}$ và tính bằng cầu phương số cho
       $\sigma \in \{0.25, 0.5, 1, 2\}$. Hãy nhân mỗi giá trị với $2\sigma^2$ để
       quy đổi sang đơn vị của hàm mất mát dự đoán nhiễu. Hãy giải thích vì sao mức
       sàn đã quy đổi này triệt tiêu khi $\sigma \to 0$, và vì sao nó cũng triệt tiêu khi
       $\sigma \to \infty$.
   :exlabel:`ex_denoising-regression-identity`

<!--en:440462d9-->
1. [code] **Bộ khử nhiễu tuyến tính tốt nhất.**
    1. Hãy chứng minh rằng bộ lọc Wiener :eqref:`eq_diffusion-wiener` cực tiểu hóa
       $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ trong số mọi ánh xạ
       affine $D$ đối với bất kỳ phân phối dữ liệu nào có kỳ vọng $\boldsymbol{\mu}$ và
       hiệp phương sai $\boldsymbol{\Sigma}$, đồng thời sai số bình phương trên mỗi điểm ảnh của nó
       bằng $\frac{1}{d} \sum_i \sigma^2 \lambda_i / (\lambda_i + \sigma^2)$,
       trong đó $\lambda_1, \ldots, \lambda_d$ là các trị riêng của
       $\boldsymbol{\Sigma}$.
    1. Hãy tính giá trị dự đoán này tại $\sigma = 0.5$ từ ma trận `Sigma` và so sánh
       với sai số in ra của `x_lin`.
    1. Hãy đếm số trị riêng của `Sigma` lớn hơn $\sigma^2$ ứng với
       $\sigma \in \{0.25, 0.5, 1\}$, và vẽ một vài vector riêng tương ứng
       dưới dạng ảnh. Bộ lọc giữ lại những đặc trưng gì ở mỗi mức nhiễu?
   :exlabel:`ex_denoising-linear-denoiser`

<!--en:10b2f440-->
1. [code] **Thoát khỏi một mode.** ● Hãy mô hình hóa thung lũng giữa hai mode dưới
   của ví dụ xuyên suốt trong không gian một chiều bằng hỗn hợp trọng số bằng nhau của
   $\mathcal{N}(-2.5, 0.25)$ và $\mathcal{N}(2.5, 0.25)$, với thế năng
   $U = -\log p$, hai giếng thế tại $a = \pm 2.5$ và rào thế tại $b = 0$. Khi
   độ cao rào thế $\Delta U = U(b) - U(a)$ lớn hơn nhiều so với một,
   công thức Kramers :cite:`Kramers.1940` cho ta thời gian kỳ vọng để quá trình
   khuếch tán $dX = -\tfrac12 U'(X)\, dt + dW$ – giới hạn thời gian liên tục của
   :eqref:`eq_diffusion-langevin` – vượt từ giếng này sang giếng kia:

   $$
   \tau \approx \frac{4 \pi}{\sqrt{U''(a)\, |U''(b)|}}\, e^{\Delta U}.
   $$

    1. Hãy tính $\Delta U$, $U''(a)$ và $U''(b)$, rồi quy đổi $\tau$ sang số
       bước Langevin ở kích thước bước $h = 0.05$.
    1. Mode 3 của ví dụ xuyên suốt nằm cách mode 1 (và mode 2) khoảng $4.7$,
       gần hơn khoảng cách $5$ giữa hai mode dưới. Hãy tính $U = -\log p$ của ví dụ xuyên suốt dọc theo
       đoạn thẳng nối hai kỳ vọng đó, đọc độ cao rào thế và
       ước lượng thời gian vượt rào theo cùng cách trên. Trong số 2000 chuỗi, kỳ vọng có bao nhiêu chuỗi
       vượt từ mode 1 sang mode 3 trong 2000 bước?
    1. Hãy lặp lại ý đầu cho $p_\sigma$ tại $\sigma = 0.3$ và
       $\sigma = 1$ (xem kết quả như ước lượng bậc độ lớn khi
       $\Delta U$ nhỏ), rồi dùng đó để giải thích trọng số thu được của các
       chuỗi tại $\sigma = 1$. Tại $\sigma = 0.3$, kỳ vọng có bao nhiêu trong số 2000 chuỗi vượt rào sau 2000
       bước, và dòng kết quả in ra của `p_0.3` có khớp không?
       Các mạng huấn luyện tại $\sigma = 0.3$ dịch chuyển lượng khối lượng xác suất ít nhất gấp đôi mức đó.
       Điều này cho biết gì về trường hàm điểm học được ở vùng giữa các mode?
   :exlabel:`ex_denoising-escaping-mode`

<!--en:772a15d3-->
[Thảo luận](https://d2l.discourse.group/t/36818)

<!--en:71093565-->
Khử nhiễu và hàm điểm<br>**kỳ vọng hậu nghiệm · khớp hàm điểm qua khử nhiễu · công thức Tweedie · điểm mù của phân kỳ Fisher · động lực học Langevin**

<!--en:3ef19b18-->
::: {.slide title="Vì sao khử nhiễu là cánh cửa dẫn tới mô hình sinh"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:1120a81f-->
Loại bỏ nhiễu Gauss $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ bằng bình phương tối thiểu dạy cho mạng hình học cục bộ của dữ liệu:

<!--en:e12220ce-->
- **Phép chiếu lên đa tạp phi tuyến:** Ở mức nhiễu $\sigma = 0.5$ ($\textrm{MSE} = 0.25$ mỗi điểm ảnh), mạng tích chập 4 tầng kéo sai số kiểm tra trên Fashion-MNIST xuống **$0.031$** – vượt bộ lọc Wiener tuyến tính tối ưu cỡ $784 \times 784$ ($0.045$) tới $30\%$.

<!--en:78c0e6f9-->
- **Khử nhiễu $\iff$ ước lượng hàm điểm:** Theo công thức Tweedie, bộ khử nhiễu bình phương tối thiểu tối ưu $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ bằng $\tilde{\mathbf{x}} + \sigma^2\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$: lượng hiệu chỉnh cộng vào $\tilde{\mathbf{x}}$ bằng $\sigma^2$ nhân với hàm điểm.

<!--en:351dd1ce-->
- **Câu hỏi cho mô hình một mức nhiễu:** Nếu bộ khử nhiễu ngầm học trường vector hàm điểm $\nabla \log p_\sigma$, liệu ta có thể sinh ảnh mới bằng cách đi leo dốc theo trường đó xuất phát từ nhiễu thuần túy không?

<!--en:e6bc2db5-->
::: {.slide title="Trường vector hàm điểm hướng lên dốc theo log-mật độ"}

<!--en:6f665dee-->
[Bài toán chuẩn xuyên suốt: hỗn hợp Gauss 2D]{.kicker}

<!--en:e9f668a6-->
Để kiểm tra các bộ khử nhiễu và bộ lấy mẫu học được so với chân lý gốc chính xác, ta dùng hỗn hợp Gauss ba mode trong $\mathbb{R}^2$ với kỳ vọng $(-2.5, -1.5)$, $(2.5, -1.5)$, $(0, 2.5)$, trọng số $\pi_k = (0.5, 0.3, 0.2)$ và bề rộng $s = 0.5$:

<!--en:3dd2d4c6-->
- **Trường hàm điểm chính xác:** Hàm điểm $\nabla_{\mathbf{x}} \log p(\mathbf{x})$ gia quyền lực kéo hồi phục của từng mode theo độ nhận trách nhiệm hậu nghiệm $r_k(\mathbf{x}) = \pi_k \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I}) / p(\mathbf{x})$:
  $$\nabla_{\mathbf{x}} \log p(\mathbf{x}) = \sum_{k=1}^3 r_k(\mathbf{x})\,\frac{\boldsymbol\mu_k - \mathbf{x}}{s^2}$$

<!--en:286adea1-->
- **Tích chập Gauss dạng đóng:** Cộng nhiễu đẳng hướng $\sigma\boldsymbol\epsilon$ chỉ đơn thuần làm tăng phương sai mỗi thành phần từ $s^2$ lên $s^2 + \sigma^2$.

<!--en:ed58121c-->
- **Nơi chứa thông tin trọng số mode:** Ở gần mode $k$, $r_k(\mathbf{x}) \approx 1$ bất kể giá trị $\pi_k$; trọng số pha trộn *chỉ* làm thay đổi hàm điểm ở các thung lũng mật độ thấp ngăn cách giữa các mode.

<!--en:e9608744-->
::: {.slide title="Thước đo định lượng trên hỗn hợp ba mode" layout="tight"}

<!--en:56ead355-->
[Đánh giá bộ lấy mẫu 2D]{.kicker}

<!--en:1fa2f4e7-->
- **Trọng số mode (`weights`):** Tỷ lệ điểm được gán cho từng mode theo kỳ vọng gần nhất; một bộ lấy mẫu hiệu chuẩn tốt sẽ khôi phục $[0.500, 0.300, 0.200]$ trong phạm vi sai số nhị thức ($\pm 0.011$).

<!--en:c632a9b6-->
- **Tỷ lệ điểm lạc (`stray`):** Các điểm nằm cách tâm mọi mode quá $3s = 1.5$; với phân phối Gauss 2D, bình phương khoảng cách xuyên tâm tuân theo phân phối mũ có phần đuôi $e^{-4.5} \approx 1.1\%$.

<!--en:c42a7a46-->
- **Độ trải nội mode (`spread`):** Trung bình bình phương khoảng cách của các điểm không lạc tới kỳ vọng gần nhất ($\approx 2s^2 = 0.50$, bị chặn trên ở $2.25$).

<!--en:fac4bb31-->
- **Âm log-hợp lý (`NLL`):** Entropy thực của hỗn hợp bằng $\approx 2.47$ nat/điểm (đây là mức mục tiêu cần khớp, vì việc co cụm sụp vào tâm các mode sẽ làm NLL giảm giả tạo).

<!--en:7c8fa86d-->
Mọi thí nghiệm 2D trong chương này đều đánh giá tập điểm sinh ra dựa trên bốn mốc chuẩn gốc tính từ $2{,}000$ mẫu:

<!--en:728256bb-->
::: {.slide title="Khử nhiễu bình phương tối thiểu học kỳ vọng hậu nghiệm"}

<!--en:45f2af35-->
[Khử nhiễu tối ưu]{.kicker}

<!--en:037f21fa-->
- **Phân rã trực giao:** Khi lấy điều kiện trên $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$, số hạng chéo triệt tiêu nhờ kỳ vọng lặp.

<!--en:398c6b50-->
- **Bộ khử nhiễu tối ưu Bayes:** Xét tại từng điểm $\tilde{\mathbf{x}}$, sai số bình phương đạt cực tiểu duy nhất tại **kỳ vọng hậu nghiệm** $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$.

<!--en:44a0d5b6-->
::: {.slide title="Khớp hàm điểm qua khử nhiễu: đồng nhất thức của Vincent"}

<!--en:6424cbc4-->
[Từ hàm điểm có điều kiện sang hàm điểm biên]{.kicker}

<!--en:17998d6f-->
- **Hàm điểm có điều kiện đã biết:** Với $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_0, \sigma^2\mathbf{I})$, hàm điểm có điều kiện là $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2 = -\boldsymbol\epsilon/\sigma$.

<!--en:43f62f46-->
- **Định lý của Vincent (2011):** Lấy vi phân $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\,d\mathbf{x}_0$ cho thấy $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}[-\boldsymbol\epsilon/\sigma \mid \tilde{\mathbf{x}}]$, nên hồi quy về $-\boldsymbol\epsilon/\sigma$ sẽ khớp chính xác $\nabla\log p_\sigma$.

<!--en:ea77baab-->
::: {.slide title="Công thức Tweedie và từ điển quy đổi dự đoán"}

<!--en:1f70213d-->
[Tính tương đương giữa bộ khử nhiễu, hàm điểm và nhiễu]{.kicker}

<!--en:2bbae4ac-->
Vì hàm điểm có điều kiện $(\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$ là hàm affine của $\mathbf{x}_0$ khi cố định $\tilde{\mathbf{x}}$, lấy kỳ vọng có điều kiện hai vế cho ta **công thức Tweedie**:

<!--en:6be1e3a0-->
- **Ý nghĩa hình học:** Bộ khử nhiễu tối ưu bước một bước tất định có độ dài $\sigma^2$ lên dốc dọc theo hàm điểm của mật độ làm mờ $p_\sigma$.

<!--en:03869b06-->
- **Ba cách tham số hóa tương đương:** Huấn luyện bất kỳ bộ dự đoán nào cũng suy ra ngay hai bộ còn lại:
  $$\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + \sigma^2 \hat{\mathbf{s}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}(\tilde{\mathbf{x}})$$

<!--en:ee2459a9-->
::: {.slide title="Ví dụ minh họa: độ co giải tích trên phân phối Gauss"}

<!--en:a112197e-->
[Công thức Tweedie dạng đóng]{.kicker}

<!--en:c3812658-->
- **Độ co James–Stein / Wiener:** Với $\mathbf{x}_0 \sim \mathcal{N}(\boldsymbol\mu, v\mathbf{I})$, bước Tweedie co độ lệch nhiễu về tâm mode $\boldsymbol\mu$ theo tỷ số phương sai tín hiệu trên tổng phương sai $v/(v + \sigma^2)$.

<!--en:fc440a5e-->
- **Kiểm tra định lượng ($v = s^2 = 0.25, \sigma = 0.3$):** Hệ số co bằng $0.25/0.34 = \mathbf{0.735}$, giúp giảm MSE điểm 2D đi $27\%$ từ $2\sigma^2 = 0.180$ xuống $0.132$.

<!--en:f2561cf5-->
::: {.slide title="Kiểm chứng bước Tweedie bằng MLP hàm điểm đã huấn luyện"}

<!--en:63718f6d-->
[Kiểm chứng thực nghiệm]{.kicker}

<!--en:336b9541-->
Huấn luyện mạng MLP 2 tầng (`TimeMLP(128, 2)`) trên $J_{\mathrm{DSM}}$ tại $\sigma = 0.3$ trong $2{,}000$ bước Adam rồi đánh giá công thức Tweedie trên $20{,}000$ mẫu kiểm tra mới:

<!--en:ab343583-->
**Sự khuếch đại ẩn của sai số hàm điểm:** Phần MSE khử nhiễu dư ra so với kỳ vọng hậu nghiệm chính xác bằng $\mathbb{E}\|\sigma^2(\hat{\mathbf{s}} - \nabla \log p_\sigma)\|^2 = \sigma^4\,\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$. Vì $\sigma^4 = 0.0081$, chênh lệch khử nhiễu rất nhỏ $0.001$ che giấu **sai số hàm điểm Fisher lên tới $0.06$**.

<!--en:a5894893-->
::: {.slide title="Vì sao học hàm điểm thay vì học mật độ năng lượng?"}

<!--en:14024a29-->
[Tránh hàm phân hoạch]{.kicker}

<!--en:e8c1f945-->
Mô hình dựa trên năng lượng (EBM) xác định mật độ $p_{\boldsymbol\theta}(\mathbf{x}) = \exp(-E_{\boldsymbol\theta}(\mathbf{x})) / Z_{\boldsymbol\theta}$ thông qua mạng vô hướng $E_{\boldsymbol\theta}(\mathbf{x})$:

<!--en:9488f6b3-->
- **Hằng số chuẩn hóa bất khả tính $Z_{\boldsymbol\theta}$:** Để tổng khối lượng xác suất bằng $1$, cần tính tích phân trên toàn bộ $\mathbb{R}^d$:
  $$Z_{\boldsymbol\theta} = \int \exp(-E_{\boldsymbol\theta}(\mathbf{x}))\,d\mathbf{x}$$

<!--en:6e5b0f41-->
- **Gradient hợp lý đắt đỏ:** Cực đại hóa $\log p_{\boldsymbol\theta}(\mathbf{x})$ đòi hỏi $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$, buộc phải chạy lấy mẫu MCMC tốn kém ngay bên trong mỗi bước cập nhật gradient.

<!--en:0617697d-->
- **Tính bất biến của hàm điểm:** Lấy vi phân $\log p_{\boldsymbol\theta}(\mathbf{x})$ theo $\mathbf{x}$ làm triệt tiêu hoàn toàn $\log Z_{\boldsymbol\theta}$: $\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta}(\mathbf{x}) = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}(\mathbf{x})$.

<!--en:0eefbf5a-->
::: {.slide title="So sánh ba hàm mục tiêu khớp hàm điểm"}

<!--en:38e40ada-->
[Từ phân kỳ Fisher tới khử nhiễu]{.kicker}

<!--en:7f0c7fa7-->
- **Phân kỳ Fisher chính xác $D_{\mathrm{F}}(p, \mathbf{s}_{\boldsymbol\theta}) = \frac{1}{2}\mathbb{E}_p[\|\mathbf{s}_{\boldsymbol\theta} - \nabla\log p\|^2]$:** Hàm mục tiêu lý tưởng nhưng không tính được vì hàm điểm dữ liệu gốc $\nabla\log p(\mathbf{x})$ chưa biết.

<!--en:2cc56934-->
- **Khớp hàm điểm tường minh (Hyvärinen, 2005):** Khử được $\nabla\log p$ nhờ tích phân từng phần, nhưng toán tử phân kỳ Jacobi $\nabla \cdot \mathbf{s}_{\boldsymbol\theta}$ đòi hỏi $O(d)$ lượt lan truyền ngược.

<!--en:8c9e7cba-->
- **Khớp hàm điểm qua khử nhiễu (Vincent, 2011):** Hồi quy nhiễu nhanh với chi phí $O(1)$ ở mọi số chiều $d$, đánh đổi vết ma trận Jacobi lấy độ chệch làm trơn kiểm soát được ở thang $\sigma$.

<!--en:ce3974ee-->
::: {.slide title="Thế tiến thoái lưỡng nan của một mức nhiễu: phương sai và độ chệch"}

<!--en:2f10aa11-->
[Đánh đổi thống kê theo σ]{.kicker}

<!--en:d3c3c6ee-->
- **$\sigma$ nhỏ (phương sai mục tiêu bùng nổ):** Mục tiêu có điều kiện $-\boldsymbol\epsilon/\sigma$ có phương sai $d/\sigma^2 \to \infty$ khi $\sigma \to 0$, làm phình phương sai bộ ước lượng và giam chuỗi lấy mẫu trong các mode cục bộ.

<!--en:2adad3df-->
- **$\sigma$ lớn (độ chệch làm trơn):** Bài toán hồi quy có điều kiện tốt, nhưng $\nabla\log p_\sigma$ ước lượng thấp hơn hàm điểm sạch sắc nét $\nabla\log p$ (độ chệch tăng từ $0.0004$ ở $\sigma = 0.05$ lên $2.6$ ở $\sigma = 1.0$).

<!--en:2d197043-->
::: {.slide title="Gradient suy biến gần các đa tạp chiều thấp"}

<!--en:fa49430c-->
[Sụp đổ hình học khi σ nhỏ]{.kicker}

<!--en:d6ef6ace-->
- **Sự dày lên Gauss dị hướng:** Với dữ liệu nằm trên đường thẳng 1D $x_2 = 0$ trong $\mathbb{R}^2$, hàm điểm tiếp tuyến $\partial_{\tilde{x}_1}\log q_\sigma$ có cỡ $O(1)$ trong khi hàm điểm pháp tuyến bằng $-\tilde{x}_2/\sigma^2$.

<!--en:6b2f9ba6-->
- **Hiểm họa vách đá quanh đa tạp:** Khi $\sigma \to 0$, mạng vừa phải khớp một vách đá pháp tuyến dốc vô hạn (hệ số góc $-1/\sigma^2$) vừa phải lọc trung bình nhiễu cỡ $O(1/\sigma)$ dọc theo phương tiếp tuyến với đa tạp.

<!--en:3d178259-->
::: {.slide title="Đường cong chữ U của sai số ước lượng hàm điểm theo σ" layout="tight"}

<!--en:9c65169a-->
[Quét thực nghiệm độ chệch – phương sai]{.kicker}

<!--en:a7878d09-->
Huấn luyện các mô hình `TimeMLP` qua bảy mức nhiễu $\sigma \in [0.05, 1.0]$ và tính phân kỳ Fisher so với hàm điểm sạch $\nabla \log p$ cho thấy đường cong chữ U kinh điển:

<!--en:8d45cc92-->
- **Miền độ chệch chi phối ($\sigma \ge 0.5$):** Cả hai hạt giống huấn luyện đều nằm cách đường độ chệch làm trơn giải tích trong khoảng $0.1$ – mạng học chính xác $\nabla \log p_\sigma$, nhưng $p_\sigma \neq p$.

<!--en:c4305295-->
- **Miền phương sai chi phối ($\sigma < 0.1$):** Độ chệch làm trơn triệt tiêu, nhưng nhiễu mục tiêu cỡ $1/\sigma$ khiến sai số kiểm tra bật tăng mạnh và dao động lớn giữa các hạt giống.

<!--en:faa58119-->
- **Điểm tối ưu cho một mức nhiễu:** Sai số đạt cực tiểu quanh $\sigma \approx s/3 \in [0.1, 0.2]$ (ở mức khoảng $0.15$–$0.25$).

<!--en:060fd76a-->
::: {.slide title="Vì sao phân kỳ Fisher mù trước trọng số các mode"}

<!--en:6c3b1909-->
[Giới hạn cấu trúc của hàm điểm cục bộ]{.kicker}

<!--en:9e937740-->
So sánh hỗn hợp thực $\pi = (0.5, 0.3, 0.2)$ với hỗn hợp trọng số bằng nhau $\pi_{\textrm{eq}} = (1/3, 1/3, 1/3)$ bằng cầu phương số 2D trên lưới $721 \times 721$:

<!--en:7cee7047-->
- **Thấp hơn sai số mạng bốn bậc độ lớn:** Tại $\sigma = 0$, phân kỳ KL bằng $0.069$ nat, nhưng phân kỳ Fisher chỉ là **$1.5 \times 10^{-5}$** (so với mức $\ge 0.15$ của mạng MLP tốt nhất).

<!--en:d594db06-->
- **Nguyên nhân:** Bên trong mỗi mode $k$, $\nabla \log p(\mathbf{x}) \approx (\boldsymbol\mu_k - \mathbf{x})/s^2$ không phụ thuộc vào $\pi_k$; hai trường hàm điểm chỉ khác nhau ở vùng thung lũng trống rỗng nơi $p(\mathbf{x}) \approx 0$.

<!--en:3bd2d2ca-->
::: {.slide title="Động lực học Langevin: lấy mẫu chỉ từ trường hàm điểm"}

<!--en:bf0c0444-->
[MCMC dựa trên hàm điểm]{.kicker}

<!--en:8a10a542-->
- **Bảo đảm phân phối dừng và sự phình phương sai theo bước:** Khi $h \to 0$ với $\mathbf{s} = \nabla\log p$, thành phần trôi leo dốc cân bằng với nhiễu Brown để giữ $p(\mathbf{x})$ bất biến (trong khi bước hữu hạn $h$ làm phình phương sai lên $v/(1 - h/4v)$).

<!--en:9f75ce68-->
- **Nút thắt rào thế Kramers:** Để vượt qua thung lũng cao $\Delta U \approx 10\text{--}12$ nat ngăn cách giữa các mode, thời gian kỳ vọng cần tới là $\tau \propto e^{\Delta U} \approx 10^6$ bước.

<!--en:58752f33-->
::: {.slide title="Chuỗi Langevin trên trường hàm điểm chính xác và trường học được"}

<!--en:044dfbc9-->
[Kiểm tra trộn thực nghiệm]{.kicker}

<!--en:d876b96e-->
Khởi tạo $2{,}000$ chuỗi từ $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ ($\approx 1/3$ mỗi mode), chạy $2{,}000$ bước Langevin ($h = 0.05$) trên năm trường hàm điểm:

<!--en:1e99b2d4-->
::: {.slide title="Chẩn đoán sự thất bại khi lấy mẫu ở một mức nhiễu"}

<!--en:2767482d-->
[Khả năng trộn so với độ sắc nét]{.kicker}

<!--en:75dc3015-->
- **Hàm điểm sạch chính xác ($\nabla\log p$):** Tạo ra các mode sắc nét ($\text{spread} \approx 0.50, \text{strays} = 1\text{--}2\%$), nhưng các thung lũng sâu $10\text{--}12$ nat giam chuỗi ở nguyên tỷ lệ khởi tạo khoảng một phần ba mỗi mode.

<!--en:c5a1b13a-->
- **Hàm điểm làm mờ rộng ($\nabla\log p_{1.0}$):** Lấp đầy thung lũng để khôi phục trọng số sát giá trị thực $[0.5, 0.3, 0.2]$, nhưng làm tăng gấp đôi độ trải nội mode lên $\approx 0.97$ ($\text{strays} = 41\text{--}42\%$).

<!--en:bb254374-->
- **Hàm điểm MLP huấn luyện ($\sigma = 0.3$):** Vẫn bị chặn bởi rào thế $7\text{--}9$ nat; dòng dịch chuyển khối lượng giữa các mode có lẽ xuất phát từ sai số xấp xỉ trong vùng thung lũng trống dữ liệu.

<!--en:88f5b598-->
::: {.slide title="Khử nhiễu chiều cao: mạng tích chập so với bộ lọc Wiener"}

<!--en:3f92be53-->
[Mở rộng lên ảnh trang phục 784 chiều]{.kicker}

<!--en:ebefc0d0-->
- **Không gian con tuyến tính so với đa tạp cong ($\sigma = 0.5$ trên Fashion-MNIST):** Bộ lọc Wiener tối ưu cỡ $784 \times 784$ co từng thành phần PCA theo hệ số $\lambda_i/(\lambda_i + \sigma^2)$ ($\textrm{MSE} = 0.045$), trong khi mạng tích chập 4 tầng chiếu lên đa tạp phi tuyến của ảnh trang phục ($\textrm{MSE} \approx 0.031$, thấp hơn trên 20 lần sai số chuẩn).

<!--en:eaa50c97-->
- **Vì sao khử nhiễu một bước chưa phải là sinh mẫu:** Ở mức nhiễu cao, $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ lấy trung bình qua mọi trang phục tương thích tạo thành ảnh nhòe.

<!--en:44a7f100-->
::: {.slide title="Kiểm tra khái niệm: công thức Tweedie và thang mức nhiễu"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:8e1c2299-->
Kiểm tra trực giác qua ba phép tính nền tảng của khớp hàm điểm:

<!--en:0768e674-->
1. **Quy đổi từ nhiễu sang hàm điểm và điểm sạch:** Tại mức nhiễu $\sigma = 0.5$, mạng dự đoán nhiễu xuất $\hat{\boldsymbol\epsilon} = (0.6, -0.3)$ cho đầu vào nhiễu $\tilde{\mathbf{x}} = (1.0, 1.0)$. Hàm điểm suy ra $\hat{\mathbf{s}}(\tilde{\mathbf{x}})$ và ước lượng khử nhiễu Tweedie $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}})$ bằng bao nhiêu?

<!--en:0fa7d9f6-->
2. **Tính độ chệch làm trơn:** Đối với thành phần Gauss 2D có bề rộng $s = 0.5$ ($d = 2$), độ chệch Fisher giải tích $\frac{1}{2}\mathbb{E}_p\|\nabla \log p_\sigma - \nabla \log p\|^2$ tại $\sigma = 0.5$ bằng bao nhiêu, và nó tiến tới giới hạn nào khi $\sigma \to \infty$?

<!--en:2c1fc5a8-->
3. **Đánh đổi của một mức nhiễu:** Vì sao không một mức nhiễu đơn lẻ $\sigma$ nào có thể đồng thời mang lại cả trọng số mode toàn cục chính xác lẫn mẫu cục bộ sắc nét dưới động lực học Langevin?

<!--en:557b98b6-->
**Đáp án:**

<!--en:df93b0f2-->
1. **Hàm điểm:** $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma = \mathbf{(-1.2, 0.6)}$. **Điểm sau khử nhiễu:** $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon} = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = (1, 1) - (0.3, -0.15) = \mathbf{(0.7, 1.15)}$.

<!--en:4e961506-->
2. **Độ chệch tại $\sigma = s = 0.5$:** $\frac{d\sigma^4}{2s^2(s^2+\sigma^2)^2} = \frac{2(0.0625)}{2(0.25)(0.5)^2} = \mathbf{1.0}$. Khi $\sigma \to \infty$, $\nabla \log p_\sigma \to \mathbf{0}$, nên độ chệch bão hòa ở toàn bộ chuẩn bình phương của hàm điểm sạch $d/(2s^2) = \mathbf{4.0}$.

<!--en:2dd8e481-->
3. Khi $\sigma$ nhỏ, các thung lũng mật độ thấp cô lập các mode ($D_{\mathrm{F}}$ mù trước trọng số và thời gian thoát Kramers tốn $\sim 10^6$ bước); khi $\sigma$ lớn, thung lũng được lấp đầy giúp các chuỗi trộn đều, nhưng mẫu dừng lại tuân theo mật độ trải rộng $p_\sigma$.

<!--en:017ce887-->
::: {.slide title="Tóm tắt: khử nhiễu, hàm điểm và giới hạn của một mức nhiễu"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:09fa3c65-->
| Khái niệm / công cụ | Dạng toán học | Hành vi / độ phức tạp | Vai trò trong khuếch tán sinh |

<!--en:70b09eb8-->
| **Bộ khử nhiễu MSE tối ưu** | $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ | Trung bình hậu nghiệm trên các điểm sạch | Thay thế trò chơi đối kháng bằng hồi quy trực tiếp |

<!--en:d2f73785-->
| **Khớp hàm điểm qua khử nhiễu** | $\frac{1}{2}\mathbb{E}\big[\|\mathbf{s}_{\boldsymbol\theta}(\mathbf{x}_0 + \sigma\boldsymbol\epsilon) + \boldsymbol\epsilon/\sigma\|^2\big]$ | Lượt lan truyền ngược $O(1)$; không cần $Z_{\boldsymbol\theta}$ hay vết Jacobi | Khớp hàm điểm biên đã làm mờ $\nabla \log p_\sigma(\tilde{\mathbf{x}})$ |

<!--en:259e8aa8-->
| **Công thức Tweedie** | $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ | Ánh xạ affine liên kết $\hat{\mathbf{x}}_0$, $\hat{\mathbf{s}}$ và $\hat{\boldsymbol\epsilon}$ | Hợp nhất bộ dự đoán khử nhiễu, nhiễu và hàm điểm |

<!--en:d309a924-->
| **Miền $\sigma$ nhỏ** | Mục tiêu $-\boldsymbol\epsilon/\sigma$, độ dốc pháp tuyến $-1/\sigma^2$ | Sàn mất mát $\propto d/\sigma^2$; thời gian Kramers $\propto e^{\Delta U}$ | Các mode cục bộ sắc nét, nhưng chuỗi bị giam và sai trọng số |

<!--en:96111313-->
| **Miền $\sigma$ lớn** | Mật độ làm mờ $p_\sigma = p * \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ | Độ chệch hàm điểm $\propto \sigma^4$; phương sai mode $s^2 + \sigma^2$ | Trộn mode toàn cục nhanh, nhưng mẫu bị nhòe nặng |

<!--en:17cab15e-->
| **Tiếp theo (§{sec_diffusion-gaussian-paths} Đường đi)** | $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ ($t \in [0, 1]$) | Tôi luyện từ nhiễu thuần túy ($t=1$) về dữ liệu ($t=0$) | Kết hợp trộn mức thô với độ sắc nét mức tinh |
