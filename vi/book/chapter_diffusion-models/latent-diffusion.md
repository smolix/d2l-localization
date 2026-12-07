<!--en:15ae8a37-->
# Khuếch tán tiềm ẩn và transformer

<!--en:d62ada5c-->
Chạy mô hình khuếch tán trực tiếp trên không gian điểm ảnh đòi hỏi đánh giá mạng khử nhiễu trên toàn bộ điểm ảnh ở mỗi bước lấy mẫu. Trong khi ảnh xám cỡ $28 \times 28$ chỉ chứa $784$ giá trị thì một bức ảnh màu RGB cỡ $512 \times 512$ chứa tới $786{,}432$ giá trị, và như :numref:`subsec_diffusion-design-space-scales` đã chỉ ra, phần lớn các chiều tần số cao này chỉ mang kết cấu mịn khó nhận biết bằng mắt thường. *Khuếch tán tiềm ẩn* (latent diffusion) :cite:`Rombach.Blattmann.Lorenz.ea.2022` tách biệt nén tri giác khỏi sinh ngữ nghĩa: trước hết một bộ tự mã hóa biến phân nén từng bức ảnh thành một lưới không gian số chiều thấp hơn gồm các *biến tiềm ẩn* (latents), sau đó mô hình khuếch tán huấn luyện và lấy mẫu ngay trong không gian tiềm ẩn này chỉ với một phần nhỏ số FLOP mỗi bước và chỉ chạy bộ giải mã đúng một lần cho mỗi mẫu sinh ra.

<!--en:7c154fd2-->
Một bước chuyển kiến trúc thứ hai thay thế mạng U-Net tích chập bằng *transformer khuếch tán* (DiT) :cite:`Peebles.Xie.2023` – mô hình xử lý bức ảnh hoặc lưới tiềm ẩn như một chuỗi các token mảnh được điều biến qua chuẩn hóa theo tầng thích ứng (`adaLN-Zero`). Trong mục này, ta huấn luyện một bộ tự mã hóa tích chập có điều chuẩn KL trên Fashion-MNIST, chạy khớp dòng vận tốc trên các biến tiềm ẩn cỡ $7 \times 7 \times 4$ của nó, chẩn đoán sự đánh đổi giữa độ méo của bộ giải mã và tính dễ mô hình hóa của không gian tiềm ẩn :cite:`Dieleman.2025`, đồng thời so sánh hai mạng khung U-Net và DiT qua các mức quy mô tính toán.

<!--en:6a9d3aa9-->
## Nén tri giác

<!--en:f46e8f27-->
### Chi phí của không gian điểm ảnh

<!--en:90d14b59-->
Mỗi bước lấy mẫu đều đánh giá mạng trên toàn bộ bức ảnh. Phép tích chập đặt hạt nhân lên từng điểm ảnh nên chi phí của U-Net tăng tuyến tính theo số điểm ảnh; cơ chế chú ý so sánh mọi vị trí với mọi vị trí khác nên chi phí của nó tăng theo bình phương số điểm ảnh. Một bức ảnh màu cỡ $512 \times 512$ lưu giữ $512 \cdot 512 \cdot 3 = 786{,}432$ con số, và một bộ lấy mẫu năm mươi bước phải chạm tới từng con số ấy năm mươi lần. Hầu hết những con số này chỉ mô tả chi tiết vụn. Nếu khai triển ảnh trong cơ sở Fourier, số lượng tần số tính tới $k$ chu kỳ trên mỗi ảnh tăng theo $k^2$, nên đa số tọa độ thuộc về các tần số mịn; trong :numref:`subsec_diffusion-design-space-scales`, năng lượng phổ của ảnh Fashion-MNIST đã giảm tới ba bậc độ lớn khi đi từ một lên mười bốn chu kỳ trên ảnh. Vô số tọa độ tần số mịn ấy chỉ mang một phần năng lượng rất nhỏ của bức ảnh.

<!--en:eab3eae3-->
Lý thuyết tốc độ – độ méo cung cấp vốn từ chuẩn xác để chỉ ra phần nào nên lược bỏ: ứng với mỗi mức độ méo, hàm tốc độ – độ méo cho biết số bit ít nhất trên mỗi ảnh mà một phép mã hóa cần dùng (:numref:`subsec_mdl-rate-distortion`). Người xem bỏ qua những bit nào là câu hỏi về tri giác con người chứ không phải về sai số bình phương, và :citet:`Rombach.Blattmann.Lorenz.ea.2022` trả lời câu hỏi đó bằng quan sát thực nghiệm: một mô hình hợp lý trên ảnh tự nhiên tiêu tốn phần lớn ngân sách bit của mình ở đầu độ méo thấp của đường cong, tức cho những chi tiết không ai nhận thấy. Vì vậy, họ giao phần *nén tri giác* (perceptual compression) này cho một bộ tự mã hóa, còn phần *nén ngữ nghĩa* (semantic compression) – tức mô hình hóa nội dung bức ảnh – cho mô hình khuếch tán. Bộ tự mã hóa của Stable Diffusion ánh xạ ảnh cỡ $512 \times 512 \times 3$ sang biến tiềm ẩn cỡ $64 \times 64 \times 4$, giảm 48 lần số lượng giá trị. Mọi bước khuếch tán đều diễn ra trên biến tiềm ẩn, còn bộ giải mã chỉ chạy một lần cho mỗi mẫu.

<!--en:147e8a54-->
Điều gì làm nên một biến tiềm ẩn tốt? Nó phải giữ đủ thông tin để bộ giải mã khôi phục bức ảnh, đồng thời phải dễ học đối với mô hình khuếch tán – mà hai yêu cầu này lại kéo ngược chiều nhau: một biến tiềm ẩn lưu giữ nguyên vẹn mọi điểm ảnh sẽ tái tạo hoàn hảo nhưng khó mô hình hóa chẳng kém gì bản thân điểm ảnh. :citet:`Dieleman.2025` đặt tên cho ba đại lượng của sự đánh đổi này. *Tốc độ mã* (rate) là số lượng giá trị mà biến tiềm ẩn chứa, *độ méo* (distortion) là lượng thông tin bộ giải mã làm mất và *tính dễ mô hình hóa* (modelability) là mức chất lượng mà một mô hình sinh trên không gian tiềm ẩn đạt được. Bộ tự mã hóa của ta ánh xạ 784 con số sang một lưới cỡ $7 \times 7$ gồm bốn kênh, ứng với tốc độ mã 196 con số (:numref:`fig_diffusion-latent-pipeline`).

<!--en:77f4f66a-->
![Khuếch tán tiềm ẩn. Bộ mã hóa ánh xạ ảnh sang biến tiềm ẩn nhỏ gọn hơn, mô hình khuếch tán huấn luyện và lấy mẫu trên các biến tiềm ẩn, rồi bộ giải mã ánh xạ biến tiềm ẩn vừa lấy mẫu ngược về ảnh. Trên: bộ tự mã hóa của ta, nén từ $28 \times 28 \times 1$ (784 giá trị) xuống $7 \times 7 \times 4$ (196). Dưới: bộ tự mã hóa của Stable Diffusion, nén từ $512 \times 512 \times 3$ (786 432) xuống $64 \times 64 \times 4$ (16 384).](../img/mdl-diffusion-latent-pipeline.svg)

<!--en:add4c25c-->
### Bộ tự mã hóa

<!--en:e8fc9287-->
Trong ba đại lượng trên, tính dễ mô hình hóa là khái niệm ít hiển nhiên nhất, vì vậy ta hãy nêu rõ mô hình khuếch tán cần gì ở một biến tiềm ẩn. Nó cần một thang đo xác định để hiệu chuẩn mức nhiễu của đường đi Gauss; không có các điểm ngoại lai cô lập; và các biến tiềm ẩn lân cận phải giải mã ra những bức ảnh tương tự nhau để một biến tiềm ẩn hơi lệch một chút vẫn cho ra bức ảnh hợp lý. Một bộ tự mã hóa chỉ được huấn luyện để tái tạo ảnh không đảm bảo bất kỳ điều kiện nào trong ba điều kiện đó. Chẳng có gì ngăn nó lưu mã ở thang đo hàng nghìn, hay giải mã hai mã sát cạnh nhau thành một chiếc giày và một chiếc áo sơ mi.

<!--en:d40c20e7-->
Bộ tự mã hóa biến phân :cite:`Kingma.Welling.2014` khắc phục trọn vẹn cả ba vấn đề. Bộ mã hóa xuất ra kỳ vọng $\boldsymbol\mu$ và độ lệch chuẩn $\mathbf{s}$ cho từng giá trị trong 196 giá trị tiềm ẩn, biến tiềm ẩn được rút mẫu theo $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$ với $\boldsymbol\xi$ tuân theo phân phối chuẩn tắc, rồi bộ giải mã ánh xạ $\mathbf{z}$ thành ảnh tái tạo $\hat{\mathbf{x}}$. Hàm mất mát cộng thêm vào sai số tái tạo một số hạng kéo từng giá trị tiềm ẩn về gần phân phối chuẩn tắc:

<!--en:b35f2e80-->
Tổng trên chính là phân kỳ Kullback–Leibler $D_{\mathrm{KL}}\big(\mathcal{N}(\boldsymbol\mu, \mathrm{diag}(\mathbf{s}^2))
\,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\big)$ – số hạng quen thuộc trong cận dưới bằng chứng (:numref:`sec_mdl-latent-em-elbo`) – và $\beta$ là trọng số của nó (không phải $\beta_k$ của lịch nhiễu). Đối chiếu với ba nhu cầu nêu trên, hàm mất mát này thực hiện hai việc: kéo mỗi $\mu_j$ về số không và mỗi $s_j$ về một giúp cố định thang đo đồng thời phạt các điểm ngoại lai; còn việc rút $\mathbf{z}$ kèm nhiễu cỡ $\mathbf{s}$ trong lúc huấn luyện cho bộ giải mã làm quen với các mã xê dịch quanh tâm một khoảng cỡ $\mathbf{s}$, buộc nó học cách giải mã chúng ra những bức ảnh giống nhau – đáp ứng nhu cầu thứ ba.

<!--en:e4dd6f0c-->
Hiệu ứng này mạnh tới đâu phụ thuộc vào $\beta$. Với lựa chọn $\beta = 10^{-4}$ của ta, sai số tái tạo vẫn giữ vai trò chủ đạo. Ở mức trọng số này, số hạng KL đủ để cố định thang đo và giữ cho nhiễu của bộ mã hóa không suy sập về không, nhưng quá yếu để buộc các biến tiềm ẩn lân cận giải mã giống nhau. Việc điều đó có gây hại hay không chưa hề hiển nhiên, và ta sẽ đo trực tiếp ngay bên dưới.

<!--en:64af9974-->
Các bộ tự mã hóa trong những hệ thống lớn còn bổ sung thêm nhiều thành phần khác. Chúng thường được huấn luyện kèm một bộ phê bình chấm điểm các mảnh ảnh cùng một hàm mất mát tri giác, bởi sai số bình phương có xu hướng lấy trung bình các kết cấu hợp lý thành vùng mờ (:numref:`sec_gan_beyond`); một bộ tự mã hóa quy mô lớn gần đây là ViTok-v2 đã bỏ bộ phê bình để chỉ giữ hàm mất mát tri giác cố định khi mở rộng quy mô :cite:`Hansen-Estruch.Chen.Ramanujan.ea.2026`. Mô hình của ta không cần cả hai thành phần đó vì nó giữ lại tới một phần tư số giá trị của bức ảnh xám nhỏ trên nền đen, trong khi Stable Diffusion chỉ giữ lại một phần bốn mươi tám của bức ảnh chụp. Một số bộ tự mã hóa khác lượng tử hóa biến tiềm ẩn thành các token rời rạc :cite:`Esser.Rombach.Ommer.2021,Chang.Zhang.Jiang.ea.2022`, tạo ra mã bị chặn không cần hiệu chuẩn thang đo và đúng dạng đầu vào mà khuếch tán che token (:numref:`sec_diffusion-discrete`) xử lý.

<!--en:e00a796f-->
Bộ tự mã hóa của ta xếp chồng các khối phần dư của U-Net (không kèm embedding thời gian) ở bề rộng 64 và 128; bộ mã hóa giảm một nửa độ phân giải hai lần xuống lưới $7 \times 7$ gồm một kênh kỳ vọng và một kênh log-phương sai cho mỗi kênh tiềm ẩn, còn bộ giải mã có cấu trúc đối xứng gương lại.

<!--en:2e80b005-->
Ta huấn luyện bộ tự mã hóa trong 20 000 bước cập nhật bằng `d2l.train_regression` của :numref:`sec_diffusion-denoising` – hàm chạy Adam trên hàm mất mát và trả về mô hình đã huấn luyện, trung bình trượt của bộ trọng số cùng chuỗi giá trị mất mát. Tốc độ học suy giảm theo hàm cosin về không nên bộ trọng số cuối không cần lấy trung bình nữa. Một lưu ý nhỏ về chi phí trước khi bắt đầu: mục này huấn luyện hai bộ tự mã hóa và mười bốn mô hình khuếch tán với 20 000 bước cập nhật mỗi mô hình; trên một card RTX 4090, toàn bộ notebook chạy mất khoảng một giờ rưỡi và trên CPU sẽ lâu hơn rất nhiều.

<!--en:1cc1ca62-->
Hàng thứ nhất hiển thị tám ảnh kiểm tra, còn hàng thứ hai là đầu ra của bộ giải mã ứng với kỳ vọng tiềm ẩn của chúng.

<!--en:97f0e3e5-->
Ảnh tái tạo rất khó phân biệt với ảnh gốc bằng mắt thường. Để định lượng, ta dùng khoảng cách Fréchet (FD) của :numref:`sec_diffusion-images` – khoảng cách giữa hai phân phối Gauss khớp trên các vector đặc trưng do bộ phân loại nhỏ `d2l.FeatureCNN` trích xuất từ hai tập ảnh. Hai tập ảnh thật cũng chênh nhau do biến động ngẫu nhiên, nên ta in kèm FD giữa hai tập rời nhau gồm 5000 ảnh kiểm tra làm mức *sàn*. Mọi giá trị FD trong mục này đều tính trên 5000 ảnh; ở mức 1000 ảnh, mức sàn cao gấp khoảng năm lần (:numref:`subsec_diffusion-fd-reference`).

<!--en:1e0ba686-->
Dùng hàm `fd`, bây giờ ta mã hóa và giải mã 5000 ảnh kiểm tra còn lại `X_test[5000:]` theo từng batch để đo cả sai số tái tạo bình phương trung bình trên mỗi điểm ảnh lẫn khoảng cách Fréchet tái tạo `fd_rec`:

<!--en:03882441-->
Các ảnh tái tạo đạt FD từ 0.6 đến 0.8 so với mức sàn 0.17, kèm sai số bình phương khoảng 0.004 trên mỗi điểm ảnh. Đây là độ méo của bộ tự mã hóa, đồng thời là điểm số của một mô hình tiềm ẩn hoàn hảo: nếu mô hình khuếch tán rút ra các biến tiềm ẩn theo đúng phân phối của bộ mã hóa, bộ giải mã sẽ biến chúng thành các ảnh tái tạo (sai khác lượng nhiễu nhỏ của bộ mã hóa). Mọi mô hình tiềm ẩn bên dưới đều được đối chiếu với con số này. Tuy nhiên, đây là mốc tham chiếu chứ không phải cận dưới cứng, vì một lý do mà phép thử nhiễu loạn bên dưới sẽ chỉ rõ.

<!--en:960b0453-->
Ta mã hóa tập huấn luyện một lần và in ra độ lệch chuẩn của các biến tiềm ẩn, giá trị trung bình của $\mathbf{s}$ từ bộ mã hóa, cùng độ nhọn dư của toàn bộ giá trị tiềm ẩn – đại lượng bằng không đối với phân phối chuẩn và nhận giá trị lớn khi có một vài điểm văng ra rất xa.

<!--en:d619b862-->
Các biến tiềm ẩn có độ lệch chuẩn hơi thấp hơn một đôi chút, nên ta nhân chúng với hệ số $c$ khoảng 1.05 để đưa về đúng phương sai đơn vị của nhiễu trên đường đi; ngoài ra độ nhọn dư xấp xỉ không hoặc âm, chứng tỏ không có đuôi nặng. Như vậy hai trong ba nhu cầu đã được đáp ứng. Độ lệch chuẩn của bộ mã hóa nằm trong khoảng 0.02 đến 0.03, nghĩa là trong lúc huấn luyện bộ giải mã chỉ thấy mỗi mã bị làm nhòe đi khoảng 3 phần trăm độ trải của không gian tiềm ẩn và hầu như không bao giờ vượt quá một phần mười. Nhu cầu thứ ba – các biến tiềm ẩn hơi lệch vẫn phải giải mã ra ảnh hợp lý – chính là điều mà số hạng KL yếu này chưa cung cấp.

<!--en:8aa0cf44-->
## Khuếch tán trong không gian tiềm ẩn

<!--en:5c74e200-->
### Cùng bài toán hồi quy nhưng trên biến tiềm ẩn

<!--en:a0951d82-->
Khi bộ tự mã hóa đã được cố định, không có gì thay đổi ngoại trừ dữ liệu đầu vào – và đó chính là sức hấp dẫn của phương pháp này: mọi công cụ mà các mục trước xây dựng đều chuyển sang nguyên vẹn. Mỗi batch rút mới các biến tiềm ẩn của 128 ảnh huấn luyện, $\mathbf{z}_0 =
c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi)$, từ phân phối của bộ mã hóa giống như cách của :citet:`Rombach.Blattmann.Lorenz.ea.2022`. Ta huấn luyện trên đường đi tuyến tính của :numref:`sec_diffusion-gaussian-paths`: tạo $\mathbf{z}_t = (1 - t)\,\mathbf{z}_0 + t\,\boldsymbol\epsilon$ rồi hồi quy đầu ra của mạng lên vận tốc $\boldsymbol\epsilon - \mathbf{z}_0$.

<!--en:b9148a39-->
Hệ số co giãn đóng vai trò then chốt vì đường đi pha trộn dữ liệu với nhiễu có phương sai đơn vị. Nếu biến tiềm ẩn có độ lệch chuẩn bằng năm, log-SNR tại mọi thời điểm sẽ bị dịch đi một lượng $\log 25$ (Bài tập :exref:`ex_latent-scale-factor`), và đó là lý do Stable Diffusion nhân biến tiềm ẩn của nó với 0.18215. Mạng khử nhiễu ở đây là U-Net của :numref:`sec_diffusion-images` với bốn kênh đầu vào và đầu ra, còn cùng một hàm `loss_fn` phục vụ chung cho cả ảnh điểm ảnh lẫn biến tiềm ẩn.

<!--en:72605a81-->
Để làm mốc đối chiếu, ta huấn luyện cùng kiến trúc U-Net đó trên không gian điểm ảnh. Cả hai lượt chạy đều thực hiện 20 000 bước cập nhật – gấp đôi ngân sách của :numref:`sec_diffusion-samplers` – bởi các mạng transformer bên dưới cần thời gian huấn luyện dài hơn và mô hình điểm ảnh này cũng đóng vai trò mốc tham chiếu cho chúng.

<!--en:cda5c60c-->
Hàm `sample` rút 5000 mẫu từ nhiễu cố định bằng 50 bước Euler của `d2l.ode_sample` (:numref:`sec_diffusion-integration`), còn `decode` bỏ hệ số co giãn và giải mã các biến tiềm ẩn về ảnh. Hàng thứ nhất bên dưới là mẫu sinh của mô hình điểm ảnh, hàng thứ hai là mẫu đã giải mã của mô hình tiềm ẩn.

<!--en:ad554a23-->
Cả hai hàng đều cho ra hình dáng trang phục rõ ràng. Mô hình tiềm ẩn đạt FD khoảng 2 (2.0 đến 2.2), trong khi mô hình điểm ảnh đạt khoảng 1.5. Cả hai đều là mô hình không điều kiện – giống như toàn bộ mô hình trong mục này – nên không thể đem so trực tiếp với mức 0.8 có điều kiện theo lớp ở :numref:`sec_diffusion-images`.

<!--en:f3f6c787-->
Vậy mô hình tiềm ẩn đã tiết kiệm được bao nhiêu chi phí? Hàm `train_step_gflops` đếm số phép toán dấu phẩy động của một bước huấn luyện (cả lượt truyền xuôi lẫn lan truyền ngược trên 128 đầu vào) theo đơn vị tỷ phép tính (GFLOP).

<!--en:139c4f5e-->
Chạy `train_step_gflops` trên U-Net tiềm ẩn bốn kênh (`latent_shape`) và U-Net điểm ảnh một kênh (`image_shape`) cho phép so sánh trực tiếp chi phí số học trên mỗi bước của chúng:

<!--en:5aa239c7-->
Mạng U-Net tiềm ẩn chỉ cần khoảng một tá GFLOP mỗi bước, còn mạng U-Net điểm ảnh cần khoảng

<!--en:b90c7543-->
200. Mỗi lần đánh giá mạng tiềm ẩn, cả khi huấn luyện lẫn ở từng bước lấy mẫu, chỉ tốn chưa đầy một phần mười khối lượng số học.

<!--en:b4719f82-->
### Khả năng dung thứ lỗi của bộ giải mã và sai số mô hình

<!--en:b66ef335-->
Như vậy mô hình tiềm ẩn rẻ hơn vượt trội nhưng chất lượng hơi kém hơn: FD của nó cao gấp khoảng 1.4 lần mô hình điểm ảnh và gấp khoảng ba lần FD của ảnh tái tạo. Theo thuật ngữ của Dieleman, tốc độ mã 196 con số đi kèm độ méo từ 0.6 đến 0.8, và khoảng cách từ mức đó lên tới FD của mẫu sinh chính là thước đo tính dễ mô hình hóa. Khoảng cách ấy bắt nguồn từ đâu? Có hai nguyên nhân khả dĩ: hoặc bản thân mô hình khuếch tán tiềm ẩn sinh ra những biến tiềm ẩn khác xa phân phối của bộ mã hóa (tức lỗi của riêng mô hình khuếch tán), hoặc nó chỉ sinh các biến tiềm ẩn hơi lệch chút ít nhưng bộ giải mã – vốn chỉ quen nhìn các mã dịch chuyển khoảng 3 phần trăm độ trải – đã biến chúng thành ảnh xấu. Trọng số KL yếu khiến giả thuyết thứ hai nghe khá hợp lý.

<!--en:aa30e078-->
Để phân định hai nguyên nhân này, ta xây dựng một bộ giải mã biết dung thứ mã sai, kiểm chứng khả năng dung thứ đó rồi huấn luyện các mô hình khuếch tán tiềm ẩn trên không gian tiềm ẩn của nó. Nếu sự thiếu dung thứ là thủ phạm gây ra khoảng cách, mẫu sinh từ bộ giải mã mới phải tiến gần về mức ảnh tái tạo. Ứng viên ở đây là một bộ tự mã hóa thứ hai được huấn luyện với trọng số KL lớn gấp mười lần. Phép kiểm chứng sẽ giải mã những biến tiềm ẩn cố tình bị làm lệch: lấy kỳ vọng tiềm ẩn của 5000 ảnh kiểm tra còn lại cộng thêm nhiễu Gauss có biên độ bằng $\sigma$ lần độ lệch chuẩn của biến tiềm ẩn. Hãy dự đoán kết quả trước khi chạy: bộ mã hóa thứ hai chắc chắn làm nhòe mã mạnh hơn, nên bộ giải mã của nó sẽ chịu đựng được sai số lớn hơn nhưng lại tái tạo ảnh gốc kém hơn.

<!--en:b2f1ae2c-->
Hàm `perturbed_decodes` in ra độ lệch chuẩn của bộ mã hóa tính theo đơn vị độ lệch chuẩn của biến tiềm ẩn, sai số tái tạo và FD tái tạo, cùng mức thay đổi bình phương trung bình của ảnh giải mã và FD của nó ứng với từng giá trị $\sigma$.

<!--en:41722e85-->
Cả hai dự đoán đều nghiệm đúng. Trọng số KL gấp mười lần khiến bộ mã hóa làm nhòe mỗi mã đi khoảng một phần năm độ trải tiềm ẩn – gấp bảy lần trước đó – và ảnh tái tạo của nó có FD xấu hơn khoảng 0.3. Khi nhiễu loạn bằng một nửa độ trải, FD của bộ giải mã KL yếu vọt lên trên 3, trong khi bộ giải mã có sức dung thứ vẫn giữ quanh 1.3. Tuy nhiên, mức biến đổi điểm ảnh của ảnh giải mã ở hai bên lại xấp xỉ nhau: từ 0.053 đến 0.055 mỗi điểm ảnh so với từ 0.061 đến 0.062. Số hạng KL mạnh hơn không hề dạy bộ giải mã phớt lờ mã sai; nó dạy bộ giải mã biến một mã sai thành một trang phục khác nhưng vẫn trông hợp lý – và đó chính là điều mà khoảng cách Fréchet tưởng thưởng.

<!--en:9578d355-->
Bảng kết quả in ra còn ẩn chứa một bất ngờ thú vị. Ở cả hai bộ tự mã hóa, một chút nhiễu nhỏ lại kéo FD xuống thấp hơn cả FD của chính ảnh tái tạo (tại $\sigma = 0.1$ cho cả hai, và giảm tiếp tại $\sigma = 0.3$ đối với bộ tự mã hóa dung thứ lỗi), mặc dù các ảnh giải mã rời xa ảnh gốc hơn. Lý giải hợp lý là việc giải mã ngay tại kỳ vọng của mỗi mã tạo ra bức ảnh hơi quá trơn – trung bình trên đám mã mà bộ giải mã từng gặp khi huấn luyện – nên một chút nhiễu giúp khôi phục lại phần nào sự đa dạng sắc nét của ảnh thật; ta không viết thêm ô mã kiểm định riêng giả thuyết phụ này ở đây. Dù thế nào, các con số in ra cũng khẳng định dứt khoát điểm mấu chốt: FD tái tạo chỉ là một mốc tham chiếu chứ không phải một cận dưới mà không mô hình tiềm ẩn nào vượt qua được.

<!--en:bae8cb07-->
Vậy bộ giải mã dung thứ tốt hơn có mang lại mẫu sinh tốt hơn không? Hàm `latent_unet_fd` chạy đúng quy trình ở trên trên các biến tiềm ẩn của một bộ tự mã hóa cho trước – huấn luyện U-Net tiềm ẩn trong 20 000 bước cập nhật rồi lấy mẫu bằng 50 bước Euler – và trả về FD của các mẫu sau giải mã. Ta huấn luyện hai mạng cho mỗi bộ tự mã hóa từ hai hạt giống ngẫu nhiên khác nhau.

<!--en:54d1facf-->
Câu trả lời là không. Mọi mạng U-Net tiềm ẩn trên trọng số KL gấp mười đều có điểm số tệ hơn mọi mạng trên trọng số KL yếu khoảng nửa điểm FD (0.4 đến 0.8). Mức chênh này lớn gấp ít nhất hai rưỡi lần độ lệch giữa hai hạt giống của cùng một cấu hình, đồng thời mẫu sinh từ bộ tự mã hóa KL gấp mười cũng nằm cao hơn mốc ảnh tái tạo của chính nó một khoảng xa hơn. Nếu sự thiếu dung thứ của bộ giải mã là nguyên nhân, bộ giải mã dung thứ tốt hơn lẽ ra phải thu hẹp khoảng cách đó; nhưng không có lượt chạy nào làm được như vậy. Phép thử nhiễu loạn còn cung cấp manh mối thứ hai: nhiễu ngẫu nhiên lớn bằng một nửa độ trải tiềm ẩn chỉ làm bộ giải mã dung thứ tốn mức FD khoảng 1.3, vậy mà các mô hình khuếch tán huấn luyện trên không gian tiềm ẩn của nó lại cho FD từ 2.6 đến 2.8. Điều đó chứng tỏ lỗi mà các mô hình tiềm ẩn mắc phải không phải là nhiễu ngẫu nhiên nhỏ quanh các biến tiềm ẩn đúng: sai số của chúng lớn hơn thế, hoặc mang bản chất khác hẳn. Ở quy mô của bài toán này, khoảng cách đến từ chính sai số mô hình hóa của mạng khuếch tán tiềm ẩn.

<!--en:91ed84dd-->
Nói vậy không có nghĩa là bộ tự mã hóa vô can. Cùng một kiến trúc U-Net huấn luyện theo cùng một quy trình lại làm việc tệ hơn rõ rệt trên biến tiềm ẩn của bộ mã hóa này so với bộ mã hóa kia, nghĩa là chính bộ mã hóa quyết định bài toán của mô hình khuếch tán khó đến mức nào. Đó chính là tính dễ mô hình hóa theo cách gọi của Dieleman – một thuộc tính của bộ tự mã hóa nhưng chỉ có thể đo được bằng cách thực sự huấn luyện một mô hình khuếch tán trên nó. Do đó, trọng số KL là một lựa chọn thiết kế thực chất, và ở đây giá trị nhỏ mới là lựa chọn đúng: tăng trọng số KL làm xấu đi cả ảnh tái tạo lẫn mẫu sinh cuối cùng. Bài tập :exref:`ex_latent-bottleneck` khảo sát tiếp việc đẩy trọng số này đi xa hơn theo cả hai chiều.

<!--en:cb29a3e1-->
Vậy rốt cuộc điều gì giúp một không gian tiềm ẩn dễ mô hình hóa? Các nghiên cứu từ năm 2024 trở lại đây chỉ ra rằng câu trả lời nằm ít ở trọng số KL mà nằm nhiều hơn ở ý nghĩa biểu diễn của biến tiềm ẩn. REPA :cite:`Yu.Kwak.Jang.ea.2025` bổ sung một hàm mất mát gióng hàng các trạng thái ẩn của mô hình khuếch tán với đặc trưng của một bộ mã hóa ảnh tiền huấn luyện như DINOv2, giúp quá trình huấn luyện đạt cùng chất lượng mẫu nhanh hơn gấp nhiều lần. Các bộ tự mã hóa biểu diễn :cite:`Zheng.Ma.Tong.ea.2026` còn tiến xa hơn khi loại bỏ hẳn bộ mã hóa điều chuẩn KL: một bộ mã hóa tiền huấn luyện đóng băng cung cấp trực tiếp biến tiềm ẩn và chỉ cần huấn luyện bộ giải mã để nghịch đảo nó. Không gian tiềm ẩn như vậy có số kênh lớn hơn nhiều so với bộ tự mã hóa nén – điều mà lập luận đếm số chiều ở đầu mục hẳn sẽ xem là bất lợi – nhưng mô hình khuếch tán lại học nó dễ dàng hơn. Trong các không gian tiềm ẩn đó, hai điểm gần nhau biểu diễn hai vật thể tương đồng về ngữ nghĩa chứ không chỉ tương đồng về điểm ảnh. Xem ra một không gian tiềm ẩn được tổ chức theo ý nghĩa quan trọng hơn nhiều so với một không gian tiềm ẩn chỉ đơn thuần nhỏ gọn và trơn tru.

<!--en:04c835a6-->
Ở độ phân giải $28 \times 28$, sự đánh đổi này chưa hấp dẫn: mô hình điểm ảnh vốn đã rất rẻ, bộ tự mã hóa lại tốn thêm một lượt huấn luyện riêng, trong khi mẫu sinh tiềm ẩn có FD kém hơn.

<!--en:cde99bc9-->
## Mạng khung transformer

<!--en:db77d44f-->
Kiến trúc U-Net cài sẵn các giả định của mạng tích chập: các điểm ảnh lân cận quan trọng nhất, và cùng một đặc trưng có thể xuất hiện ở bất cứ vị trí nào. Vision transformer trong :numref:`sec_vision-transformer` đặt ít giả định hơn thế; trên bài toán phân loại ảnh, nó thua mạng tích chập khi huấn luyện trên ít dữ liệu nhưng lại vượt lên khi được tiền huấn luyện trên dữ liệu quy mô lớn. :citet:`Peebles.Xie.2023` đặt câu hỏi liệu quy luật tương tự có đúng cho mô hình khuếch tán hay không.

<!--en:6a7dc2cc-->
### Mảnh ảnh và token

<!--en:932a4099-->
DiT đọc đầu vào theo đúng cách của vision transformer. Nó cắt bức ảnh thành các mảnh cỡ $p \times p$, ánh xạ từng mảnh sang một vector bề rộng $d$ bằng phép chiếu tuyến tính (tương đương phép tích chập có kích thước hạt nhân và sải bước cùng bằng $p$), cộng thêm embedding vị trí học được, rồi đưa chuỗi token đi qua các khối transformer chuẩn hóa trước (:numref:`sec_transformer-block`). Với $p = 4$, bức ảnh cỡ $28 \times 28$ trở thành 49 token gồm 16 điểm ảnh mỗi token; còn trên lưới tiềm ẩn của ta với $p = 1$, mỗi vị trí trong 49 vị trí lưới là một token gồm bốn giá trị.

<!--en:7e320bf6-->
Đầu ra của mạng khác với đầu ra của một bộ phân loại. Mạng khử nhiễu phải trả về dự đoán có cùng kích thước với đầu vào, nên DiT dùng một tầng tuyến tính cuối để ánh xạ từng token về lại các giá trị của mảnh tương ứng rồi ghép các mảnh lại với nhau. Như vậy mỗi token dự đoán vận tốc cho chính mảnh của mình dựa trên thông tin thu thập từ tất cả các mảnh khác qua cơ chế chú ý. Nếu dùng một token cho mỗi điểm ảnh, bức ảnh sẽ có số token gấp 16 lần và chi phí tự chú ý sẽ đắt gấp 256 lần.

<!--en:e09b131b-->
### Chuẩn hóa theo tầng thích ứng

<!--en:750ea5db-->
Mạng transformer cũng cần nhận thời điểm $t$ và có thể cả nhãn lớp. Mạng U-Net ở :numref:`sec_diffusion-images` giải quyết việc này bằng cách cộng một phép chiếu học được của embedding thời gian và nhãn vào các bản đồ đặc trưng ở mọi khối – mỗi kênh một độ dịch. Chuẩn hóa theo tầng thích ứng giữ lại độ dịch đó và bổ sung thêm hệ số co giãn cùng một cổng điều tiết.

<!--en:fa367693-->
Tầng chuẩn hóa thông thường chuẩn hóa từng token rồi áp dụng một hệ số co giãn và độ dịch học được. Trong *chuẩn hóa theo tầng thích ứng* (adaptive layer norm), hệ số co giãn $\mathbf{a}$ và độ dịch $\mathbf{b}$ được tính từ vector điều kiện $\mathbf{c}$ – tổng của embedding thời gian và embedding nhãn – đồng thời điều kiện này cũng ấn định một *cổng* (gate) $\mathbf{g}$ đặt lên đầu ra của mỗi tầng con. Một khối thực hiện phép tính

<!--en:44a699ba-->
trong đó $\mathrm{LN}$ không có tham số co giãn hay độ dịch riêng, còn sáu vector điều biến xuất phát từ một tầng tuyến tính duy nhất đặt lên $\mathrm{SiLU}(\mathbf{c})$ và được dùng chung cho mọi token của cùng một bức ảnh. Nhờ vậy, chỉ một phép nhân ma trận nhỏ trên mỗi ảnh đã có thể vặn tăng hoặc giảm từng đặc trưng của từng tầng con theo cách khác nhau ở mỗi mức nhiễu.

<!--en:74ae89a3-->
Tầng tuyến tính này được khởi tạo bằng không, từ đó có tên gọi *adaLN-Zero*. Khi ấy mọi cổng đều bằng không, mỗi khối tính đúng ánh xạ đồng nhất, và tầng đầu ra cuối cùng – cũng được khởi tạo bằng không – xuất ra giá trị không. Quá trình huấn luyện bắt đầu từ một mạng dự đoán vận tốc bằng không ở khắp mọi nơi, rồi từng khối dần tham gia vào phép tính khi các cổng của nó lớn lên (:numref:`fig_diffusion-dit-block`). Trong toàn bộ cấu trúc của khối, việc khởi tạo các cổng bằng không chính là chi tiết đáng nhớ nhất. :citet:`Peebles.Xie.2023` đã so sánh thiết kế này với việc nối thêm điều kiện như các token phụ, với cơ chế chú ý chéo tới vector điều kiện và với chuẩn hóa theo tầng thích ứng không có cổng; kết quả là adaLN-Zero cho mẫu sinh tốt nhất trong bốn phương án. Bài tập :exref:`ex_latent-zero-gate` khảo sát tác động của cách khởi tạo bằng không này lên hai nghìn bước cập nhật đầu tiên.

<!--en:8fce95cf-->
Một thời điểm hay một nhãn lớp chỉ là một vector duy nhất cho mỗi bức ảnh nên rất hợp với chuẩn hóa tầng thích ứng. Ngược lại, một câu mô tả ảnh là một chuỗi các vector – mỗi token một vector xuất ra từ bộ mã hóa văn bản đóng băng – nên chú ý chéo mới là con đường tự nhiên. Trong *chú ý chéo* (cross-attention), $m$ token ảnh đóng vai trò truy vấn còn $n$ token văn bản cung cấp khóa và giá trị, nhờ đó đầu ra có đúng một hàng cho mỗi token ảnh, khớp kích thước của ảnh :cite:`Rombach.Blattmann.Lorenz.ea.2022`; trong khi đó, kiến trúc DiT đa phương thức của :citet:`Esser.Kulal.Blattmann.ea.2024` ghép chung các token ảnh và token văn bản vào một chuỗi duy nhất. Việc bỏ ngẫu nhiên câu mô tả trong lúc huấn luyện biến chuỗi mô tả rỗng thành nhãn rỗng của kỹ thuật dẫn hướng không cần bộ phân loại (:numref:`subsec_diffusion-images-guided`).

<!--en:b5a2fb8a-->
![Transformer khuếch tán. Trái: các mảnh $4 \times 4$ trở thành 49 token kèm embedding vị trí học được. Giữa: một khối DiT; vector điều kiện $\mathbf{c}$ (tổng của embedding thời gian và nhãn) thiết lập độ dịch, hệ số co giãn và cổng cho từng tầng con, trong đó các cổng khởi tạo bằng không. Phải: tầng chuẩn hóa thích ứng cuối cùng và tầng tuyến tính khởi tạo bằng không ánh xạ từng token về lại mảnh ảnh của nó.](../img/mdl-diffusion-dit-block.svg)

<!--en:1a2041f2-->
Lớp `DiTBlock` xây dựng khối này dựa trên `ViTBlock` của :numref:`sec_vision-transformer`, với `ada` là tầng chiếu tuyến tính sinh tham số điều biến.

<!--en:acf5df53-->
Lớp `DiT` bổ sung tầng nhúng mảnh, embedding vị trí học được, embedding thời gian và nhãn, cùng tầng chuẩn hóa thích ứng và tầng tuyến tính cuối cùng.

<!--en:d3e06193-->
Ta khởi tạo một mạng DiT có bề rộng 256, độ sâu 6 với bốn đầu chú ý, rồi truyền thử tám bức ảnh và thời điểm đi qua mạng.

<!--en:f84afe55-->
Đầu ra khi chưa huấn luyện bằng không tuyệt đối đúng như thiết kế. Mạng DiT này có 7.39 triệu tham số – gấp sáu lần U-Net – thế nhưng thí nghiệm mở rộng quy mô bên dưới cho thấy hai mạng tốn khối lượng tính toán số học mỗi bước gần ngang nhau. Sự khác biệt nằm ở cách mỗi kiến trúc sử dụng bộ trọng số: phép tích chập áp dụng một ít trọng số lặp đi lặp lại tại rất nhiều vị trí không gian, trong khi DiT áp dụng nhiều trọng số lên vỏn vẹn 49 token.

<!--en:aedce44e-->
### Mở rộng theo quy mô tính toán

<!--en:d952acb2-->
Transformer có tốt hơn U-Net hay không? Ở một kích thước đơn lẻ, câu hỏi này không có câu trả lời tổng quát vì mạng lớn hơn thuộc bất kỳ họ nào cũng thắng mạng nhỏ hơn. Điều cốt lõi là mỗi kiến trúc cải thiện ra sao khi quy mô tăng lên. :citet:`Peebles.Xie.2023` đã huấn luyện bốn kích cỡ DiT kết hợp với ba kích thước mảnh khác nhau. Khi cố định số bước huấn luyện, FID giảm đều đặn theo đà tăng khối lượng số học của mỗi lượt truyền xuôi – bất kể mức tăng đó đến từ việc mở rộng mạng hay thu nhỏ kích thước mảnh. Mô hình lớn nhất của họ, sau bảy triệu bước huấn luyện, đã lập kỷ lục FID mới trên bài toán ImageNet có điều kiện theo lớp ở độ phân giải $256 \times 256$.

<!--en:d503c5f7-->
Ta lặp lại phép đo ấy ở quy mô của mình cho cả hai mạng khung. Hai mạng DiT cùng tăng đồng thời bề rộng và độ sâu, giữ 64 chiều cho mỗi đầu chú ý giống đa số cấu hình trong bài báo gốc: DiT-S (bề rộng 128, độ sâu 4, hai đầu) và DiT-M (chính là mô hình vừa dựng ở trên). Hai mạng U-Net nhân đôi số kênh từ `ch=32` lên `ch=64` của mô hình điểm ảnh trước đó. Mỗi mạng được huấn luyện trên không gian điểm ảnh với cùng hàm mất mát và công thức trong 20 000 bước cập nhật, lặp lại hai lần từ hai hạt giống khác nhau, và quy mô của mạng được đo bằng số FLOP của một bước huấn luyện.

<!--en:c191b609-->
Ta vẽ đồ thị FD trung bình qua hai lượt chạy của từng mô hình theo số FLOP mỗi bước trên hai trục logarit.

<!--en:d99ede63-->
Mọi mức chênh lệch nêu dưới đây đều lớn gấp ít nhất hai lần biên độ chênh giữa hai lượt chạy của từng mô hình liên quan, nên có ba nhận xét rất vững chắc. Nhận xét đầu tiên gây khá nhiều bất ngờ: DiT-S có số tham số ngang ngửa U-Net `ch=64` (1.26 so với 1.20 triệu) nhưng FD lại cao gấp ba lần; ngay cả DiT-M với số tham số gấp sáu lần vẫn xếp sau mạng đó. Trên ảnh trang phục cỡ $28 \times 28$, các giả định không gian cài sẵn trong phép tích chập đáng giá hơn cả việc tăng gấp sáu lần số tham số.

<!--en:c6692f6d-->
Nếu đo theo chi phí tính toán, U-Net vẫn dẫn trước ở cả hai mức quy mô tuy khoảng cách có thu hẹp lại. Ở đầu nhỏ, U-Net `ch=32` tốn khoảng 50 GFLOP mỗi bước đạt FD khoảng 2.5, còn DiT-S tốn ít hơn một phần ba số học đạt từ 4.5 đến 4.9. Ở quanh mốc 200 GFLOP, U-Net đạt khoảng 1.5 còn DiT-M đạt từ 1.7 đến 1.9. Tuy vậy, transformer tiến bộ nhanh hơn khi phình to: tăng 5.8 lần tính toán giúp DiT giảm FD đi từ 2.5 đến 2.8 lần, trong khi tăng bốn lần tính toán chỉ giúp U-Net giảm FD đi khoảng 1.65 lần. Đường biểu diễn của DiT trên đồ thị có độ dốc lớn hơn hẳn.

<!--en:3ceb1ea8-->
Các hàng ảnh bên dưới hiển thị tám mẫu đầu tiên của DiT-S, DiT-M và hai mạng U-Net khi cùng xuất phát từ một nhiễu khởi tạo.

<!--en:4bc12576-->
Ở hầu hết các cột, cả bốn mô hình đều vẽ ra cùng một món trang phục bởi tất cả đều đang tích phân một phương trình ODE ánh xạ bức ảnh nhiễu sang một bức ảnh đích duy nhất; chỉ ở một hai cột món trang phục mới đổi sang loại khác. Nhìn vào tám cột ảnh này bằng mắt thường, khó có dấu hiệu nào cho thấy hàng trên cùng lại có FD tệ gấp ba lần hàng dưới cùng. Khoảng cách Fréchet đối chiếu hàng nghìn mẫu thông qua đặc trưng của bộ phân loại, còn mắt ta chỉ nhìn có tám bức ảnh.

<!--en:ab886351-->
Bốn điểm thực nghiệm của ta tất nhiên chưa thể chứng minh trọn vẹn luận điểm đã đưa transformer trở thành mạng khung thống trị ở quy mô lớn: rằng nó tiếp tục cải thiện xuyên qua nhiều bậc độ lớn tính toán chỉ bằng công thức đơn giản là tăng bề rộng và độ sâu. Xu hướng quy mô lớn ấy là kết quả của Peebles và Xie chứ không phải của phép thử nhỏ này; đồ thị của ta cho thấy độ dốc lớn hơn nhưng hai đường chưa kịp cắt nhau. Ngoài xu hướng mở rộng đó, điều khiến transformer đặc biệt hấp dẫn là toàn bộ khối lượng số học của nó chạy dưới dạng các phép nhân ma trận lớn, cho phép kế thừa nguyên vẹn những kỹ thuật huấn luyện mô hình ngôn ngữ ở quy mô lớn.

<!--en:84e1dd3c-->
## Lựa chọn biểu diễn và mạng khung

<!--en:b4a2cb96-->
Hai nửa nội dung của mục này gặp nhau ở thí nghiệm cuối cùng: liệu transformer có phát huy lợi thế trong không gian tiềm ẩn hay không? Ta huấn luyện DiT-M trên biến tiềm ẩn với kích thước mảnh bằng 1 để mạng nhìn thấy đúng 49 token như trên ảnh điểm ảnh và tiêu tốn cùng khối lượng số học mỗi bước – gấp mười hai đến mười bảy lần U-Net tiềm ẩn.

<!--en:9f37d6f5-->
Mạng DiT-M tiềm ẩn đạt FD khoảng 2 (từ 1.8 đến 2.2), ngang với các mạng U-Net tiềm ẩn (từ 1.9 đến 2.2) và cũng cao gấp khoảng ba lần FD tái tạo. Không gian tiềm ẩn cũng không giúp ích gì thêm cho transformer ở đây: tại cùng chi phí tính toán, DiT-M tiềm ẩn không vượt qua DiT-M điểm ảnh, và mô hình điểm ảnh tốt nhất đánh bại mọi mô hình tiềm ẩn trong mục này.

<!--en:ce7fc6ea-->
Vậy khi nào không gian tiềm ẩn mới xứng đáng với chi phí của bộ tự mã hóa? Mức tiết kiệm mà nó mang lại tăng lên theo số điểm ảnh, trong khi cái giá phải trả – độ méo của bộ tự mã hóa và bài toán mô hình hóa khó hơn – thì không tăng theo. Ở độ phân giải $512 \times 512$, một mạng U-Net đặt trên không gian tiềm ẩn của Stable Diffusion làm việc trên số vị trí ít hơn 64 lần và khối lượng số học giảm đi xấp xỉ bấy nhiêu lần (trong thí nghiệm của ta, U-Net điểm ảnh tốn gấp 13 đến 18 lần số học so với U-Net tiềm ẩn khi số vị trí gấp mười sáu lần). Khoản tiết kiệm ấy lặp lại ở mọi bước cập nhật huấn luyện và ở từng bước trong năm mươi bước lấy mẫu; ở kích thước ảnh lớn như vậy, lợi ích vượt xa chi phí của bộ tự mã hóa.

<!--en:8626af46-->
Đối với mạng transformer, bài toán số học lại diễn biến khác. Dùng mảnh kích thước 2 trên lưới tiềm ẩn cỡ $64 \times 64 \times 4$, DiT nhìn thấy 1024 token; còn nếu dùng mảnh kích thước 16 trực tiếp trên điểm ảnh, mạng cũng nhìn thấy đúng 1024 token đó với chi phí gần như tương đương (Bài tập :exref:`ex_latent-compression-arithmetic`). Bộ tự mã hóa không hề tiết kiệm cho transformer một token nào. Điều nó thực sự làm là thay phép nhúng tuyến tính trên $16 \cdot 16 \cdot 3 =
768$ giá trị điểm ảnh thô bằng một phép nhúng phi tuyến học được. Phép nhúng tuyến tính trên ngần ấy giá trị xoay xở rất kém trước nhiễu, bởi nhiễu lấp đầy cả 768 chiều trong khi dữ liệu ảnh thực chất nằm gần một tập con có số chiều thấp hơn nhiều. Hai thiết kế gần đây xây dựng transformer trực tiếp trên điểm ảnh nhằm giải quyết đúng nút thắt này: :citet:`Li.He.2026` giữ nguyên kích thước mảnh lớn nhưng cho mạng dự đoán ảnh sạch thay vì dự đoán nhiễu hay vận tốc (Bài tập :exref:`ex_latent-large-patches`), còn các mạng transformer đồng hồ cát :cite:`Crowson.Baumann.Birch.ea.2024` mượn hình dáng đa độ phân giải của U-Net và chỉ thực hiện chú ý cục bộ ở các tầng mịn để chi phí tính toán chỉ tăng tuyến tính theo số điểm ảnh.

<!--en:00e49096-->
Tóm lại: với ảnh độ phân giải thấp khi khuếch tán trên điểm ảnh nằm gọn trong ngân sách tính toán, hãy khuếch tán trực tiếp trên điểm ảnh bằng mạng U-Net. Với ảnh độ phân giải cao, hãy khuếch tán trên biến tiềm ẩn trích từ bộ tự mã hóa có điều chuẩn KL nhẹ – xem bộ tự mã hóa là một mắt xích cốt lõi của dây chuyền sinh ảnh quyết định cả độ méo tái tạo lẫn tính dễ mô hình hóa tiềm ẩn – đồng thời sử dụng mạng khung DiT khi mở rộng lên ngân sách tính toán lớn.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:df3b398f-->
Khuếch tán tiềm ẩn nén ảnh qua một bộ tự mã hóa có điều chuẩn KL thành lưới không gian ít chiều hơn, co giãn các biến tiềm ẩn về độ lệch chuẩn đơn vị rồi chạy hồi quy khuếch tán hoặc khớp dòng tiêu chuẩn trong không gian tiềm ẩn. Bộ tự mã hóa cân bằng giữa tốc độ mã (số chiều tiềm ẩn), độ méo (FD tái tạo) và tính dễ mô hình hóa (mức độ dễ học của phân phối tiềm ẩn đối với mô hình khuếch tán): tăng trọng số KL $\beta$ giúp bộ giải mã chịu đựng tốt hơn nhiễu loạn ngẫu nhiên trên biến tiềm ẩn, nhưng lại làm giảm cả chất lượng tái tạo lẫn FD của mẫu sinh. Về phía mạng khung khử nhiễu, transformer khuếch tán (DiT) chia bức ảnh hoặc lưới tiềm ẩn thành chuỗi các token mảnh và đưa điều kiện vào qua `adaLN-Zero` – phép chuẩn hóa theo tầng thích ứng với các cổng phần dư khởi tạo bằng không. Ở ngân sách tính toán nhỏ trên ảnh $28 \times 28$, mạng U-Net tích chập vượt trội hơn DiT tại cùng mức FLOP, trong khi DiT thể hiện độ dốc cải thiện lớn hơn khi chi phí tính toán mỗi bước tăng lên.

<!--en:2294243a-->
## Bài tập

<!--en:59096950-->
1. **Thang đo của biến tiềm ẩn.** Đường đi tuyến tính pha trộn dữ liệu với nhiễu có phương sai đơn vị.
    1. Giả sử mỗi giá trị tiềm ẩn có độ lệch chuẩn $\varsigma$ thay vì bằng một. Hãy chứng minh rằng tỷ số tín hiệu trên nhiễu tại thời điểm $t$ bằng $\varsigma^2 (1 - t)^2 / t^2$, kéo theo log-SNR bị dịch đi một lượng $\log \varsigma^2$ tại mọi thời điểm.
    1. Tại thời điểm nào một biến tiềm ẩn có $\varsigma = 5$ đạt cùng tỷ số tín hiệu trên nhiễu như biến tiềm ẩn có $\varsigma = 1$ tại $t = \tfrac12$? Khi rút thời gian huấn luyện theo phân phối đều, bao nhiêu phần rơi vào miền mà tín hiệu vẫn còn áp đảo nhiễu?
    1. [code] Hãy huấn luyện mạng U-Net tiềm ẩn trên các biến tiềm ẩn được nhân với $5c$ thay vì $c$, rồi so sánh FD sau giải mã. Hãy liên hệ kết quả thu được với quy luật dịch chuyển lịch nhiễu theo độ phân giải (:numref:`subsec_diffusion-design-space-scales`).
   :exlabel:`ex_latent-scale-factor`

<!--en:cf232065-->
1. **Số lượng token ở độ phân giải cao.** Bộ tự mã hóa của Stable Diffusion ánh xạ ảnh cỡ $512 \times 512 \times 3$ sang lưới cỡ $64 \times 64 \times 4$.
    1. Mạng DiT nhìn thấy bao nhiêu token nếu dùng mảnh kích thước 2 trên không gian tiềm ẩn, và bao nhiêu token nếu dùng mảnh kích thước 16 trực tiếp trên điểm ảnh? Mỗi token mang bao nhiêu giá trị số trong từng trường hợp?
    1. Một khối DiT bề rộng $d$ có khoảng $12 d^2$ trọng số, và mỗi bước huấn luyện tốn khoảng sáu FLOP cho mỗi trọng số trên mỗi token, cộng thêm chi phí tự chú ý. Hãy ước lượng số FLOP của một bước huấn luyện trên batch kích thước 256 cho mạng DiT có bề rộng 1152 và độ sâu 28 đặt trên không gian tiềm ẩn với mảnh cỡ 2. Riêng phần tự chú ý chiếm bao nhiêu?
    1. Hãy lặp lại phép ước lượng trên cho mảnh cỡ 16 trên điểm ảnh. Bộ tự mã hóa tiết kiệm được bao nhiêu phần chi phí mỗi bước cho mạng transformer, và tiết kiệm được bao nhiêu cho mạng U-Net vốn có chi phí tăng theo số lượng vị trí không gian?
   :exlabel:`ex_latent-compression-arithmetic`

<!--en:2883ca35-->
1. [code] **Số kênh và trọng số KL của bộ tự mã hóa.** Tốc độ mã và trọng số KL là hai thiết lập cốt lõi của bộ tự mã hóa.
    1. Hãy huấn luyện các bộ tự mã hóa với 2, 4 và 8 kênh tiềm ẩn, rồi báo cáo FD tái tạo của từng bộ cùng FD sau giải mã của mạng U-Net tiềm ẩn huấn luyện tương ứng. Trong hai con số đó, con số nào thay đổi nhiều hơn, và khoảng cách giữa chúng có khép lại khi không gian tiềm ẩn mở rộng không? Kết quả này gợi ý điều gì về thiết kế bốn kênh trong bộ tự mã hóa của Stable Diffusion so với thiết kế từ 16 kênh trở lên ở các thế hệ sau?
    1. Hãy mở rộng phép thử nhiễu loạn biến tiềm ẩn trong mục này sang $\beta \in \{0, 10^{-2}\}$, đồng thời in thêm độ lệch chuẩn của biến tiềm ẩn, độ lệch chuẩn của bộ mã hóa và độ nhọn dư. Khi $\beta = 0$, không có số hạng nào neo thang đo của biến tiềm ẩn về một. Vì sao hệ số co giãn $c$ vẫn giúp chúng sử dụng được?
    1. Hãy huấn luyện mạng U-Net tiềm ẩn trên cả hai bộ tự mã hóa mới. Liệu thứ tự nhận xét trong bài – trọng số KL nhỏ hơn cho mẫu sinh tốt hơn – có còn tiếp tục đúng khi giảm xuống tới $\beta = 0$ hay không?
   :exlabel:`ex_latent-bottleneck`

<!--en:4a9dd609-->
1. [code] **Vì sao khởi tạo bằng không.** Hãy thay phép khởi tạo bằng không của các tầng `ada` trong `d2l.DiTBlock` và `d2l.DiT` bằng cách khởi tạo mặc định của framework.
    1. Hãy in độ lớn đầu ra của mạng khi chưa huấn luyện ứng với cả hai cách khởi tạo.
    1. Hãy huấn luyện cả hai mô hình DiT-M trong 2000 bước cập nhật và vẽ đường cong mất mát của chúng. Hãy giải thích sự khác biệt thông qua tính chất ánh xạ đồng nhất lúc khởi tạo.
   :exlabel:`ex_latent-zero-gate`

<!--en:8b81a146-->
1. **Chú ý chéo dưới góc nhìn phép tra cứu.** Các token ảnh $\mathbf{Y} \in \mathbb{R}^{m \times d}$ truy vấn các token câu mô tả $\mathbf{X} \in \mathbb{R}^{n \times d}$: ma trận truy vấn là $\mathbf{Q} = \mathbf{Y}\mathbf{W}_q$, khóa là $\mathbf{K} = \mathbf{X}\mathbf{W}_k$ và giá trị là $\mathbf{V} = \mathbf{X}\mathbf{W}_v$, còn đầu ra của tầng là $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$.
    1. Hãy chứng minh rằng mỗi vị trí ảnh nhận về một tổ hợp lồi của các vector giá trị từ câu mô tả. Khi câu mô tả rỗng chỉ gồm đúng một token, hãy chỉ ra rằng mọi vị trí ảnh đều nhận cùng một vector, nghĩa là dự đoán không điều kiện trong kỹ thuật dẫn hướng chỉ coi chú ý chéo như một độ dịch hằng số học được.
    1. Giả sử ma trận giá trị lại được tính từ ảnh, $\mathbf{V} = \mathbf{Y}\mathbf{W}_v$. Chuyện gì xảy ra với kích thước tensor khi $m \neq n$, và tầng như vậy sẽ tính ra phép toán gì khi $m = n$?
    1. Trong chú ý chéo, khóa và giá trị của câu mô tả không phụ thuộc vào $\mathbf{x}_t$; ngược lại, trong DiT đa phương thức, các token câu mô tả được cập nhật bởi các token ảnh ở mọi khối. Với câu mô tả dài 77 token, 1024 token ảnh và 50 bước lấy mẫu có dẫn hướng, mô hình chú ý chéo có thể tính sẵn một lần duy nhất cho mỗi mẫu những phép tính nào ở nhánh văn bản, và nhánh văn bản chiếm bao nhiêu phần tổng khối lượng tính toán theo token của một mạng DiT đa phương thức?

    *Câu (b) phỏng theo CMU 10-423/623, [Generative AI](https://www.cs.cmu.edu/~mgormley/courses/10423/), Homework 4, Question 2.3 (Spring 2026).*
   :exlabel:`ex_latent-cross-attention`

<!--en:52bc1f44-->
1. [code] **Mảnh kích thước lớn và mục tiêu dự đoán ảnh sạch.** ● Hãy huấn luyện `DiT` trên điểm ảnh với `patch_size=7` – sao cho mỗi token trong 16 token mang 49 giá trị điểm ảnh – ở hai cấu hình bề rộng 32 (một đầu chú ý) và bề rộng 256, mỗi cấu hình chạy 10 000 bước cập nhật. Với mỗi bề rộng, hãy thử hai cách tham số hóa đầu ra dưới cùng hàm mất mát vận tốc: mạng xuất trực tiếp vận tốc, hoặc mạng xuất $\hat{\mathbf{x}}_0$ rồi suy ra vận tốc theo $(\mathbf{x}_t - \hat{\mathbf{x}}_0)/t$ với $t$ được kẹp cận dưới tại $0.05$.
    1. Hãy báo cáo FD của bốn mô hình trong một bảng cỡ $2 \times 2$.
    1. Đầu ra ảnh sạch có giúp ích ở bề rộng 32 – nơi mỗi token mang nhiều giá trị hơn số kênh của mạng – hay không, và khoảng cách giữa hai cách tham số hóa có khép lại ở bề rộng 256 không?
    1. Hãy giải thích kết quả bằng lập luận của :numref:`sec_diffusion-design-space`: ảnh thật nằm gần một tập con có số chiều thấp hơn nhiều so với tổng số điểm ảnh, trong khi nhiễu lấp đầy mọi chiều. Hãy đối chiếu với phát hiện của :citet:`Li.He.2026`.
   :exlabel:`ex_latent-large-patches`

<!--en:babfd9db-->
[Thảo luận](https://d2l.discourse.group/t/36892)

<!--en:74e0d6a5-->
Khuếch tán tiềm ẩn và transformer khuếch tán (DiT)<br>**nén tri giác (VAE) · tốc độ–độ méo–tính dễ mô hình hóa · co giãn biến tiềm ẩn · token mảnh và adaLN-Zero · quy mô tính toán U-Net so với DiT**

<!--en:06d6c5fe-->
::: {.slide title="Vì sao khuếch tán trên không gian điểm ảnh đụng tường tính toán"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:71e64ad8-->
- **Chi phí không gian tăng bậc hai và bậc bốn:** Ảnh cỡ $512 \times 512 \times 3$ có $786{,}432$ giá trị (nhiều gấp $1{,}000\times$ so với $28 \times 28$); tự chú ý tăng theo $(HW)^2$ qua cả $50$ bước lấy mẫu.

<!--en:69aae63c-->
- **Các bit tần số cao không nhìn thấy được:** Phần lớn số chiều điểm ảnh chỉ mang hạt nhiễu mịn mà mắt người hầu như không nhận ra.

<!--en:b407520e-->
- **Hai bước đột phá:** Nén qua bộ tự mã hóa tri giác sang không gian tiềm ẩn (Rombach và cộng sự, 2022) và thay U-Net bằng transformer khuếch tán xử lý token mảnh (Peebles và Xie, 2023).

<!--en:ed6a8906-->
::: {.slide title="Nén tri giác so với nén ngữ nghĩa"}

<!--en:fc943e9d-->
[Quy trình khuếch tán tiềm ẩn]{.kicker}

<!--en:1d75dc3c-->
Khuếch tán tiềm ẩn tách quá trình sinh ảnh thành một **bộ tự mã hóa tri giác** đóng băng $(\mathcal{E}, \mathcal{D})$ và một **mô hình khuếch tán tiềm ẩn** huấn luyện trên $\mathbf{z}_0 = \mathcal{E}(\mathbf{x}_0)$:

<!--en:69a89b46-->
- **Tỷ số nén không gian:**
  - *Bài toán chuẩn Fashion-MNIST của sách:* $28 \times 28 \times 1$ ($784$ điểm ảnh) $\to$ $7 \times 7 \times 4$ ($196$ giá trị tiềm ẩn, nén $4\times$, giảm $16\times$ số vị trí không gian).
  - *Stable Diffusion:* $512 \times 512 \times 3$ ($786{,}432$ giá trị) $\to$ $64 \times 64 \times 4$ ($16{,}384$ giá trị tiềm ẩn, **nén $48\times$**, giảm $64\times$ số vị trí không gian).

<!--en:1291462e-->
- **Đánh đổi ba chiều (Dieleman, 2025):**
  - **Tốc độ mã:** Số chiều tiềm ẩn ($196$).
  - **Độ méo:** Mất mát tái tạo của bộ giải mã $\mathcal{D}(\mathcal{E}(\mathbf{x}_0))$ so với $\mathbf{x}_0$.
  - **Tính dễ mô hình hóa:** Mức độ dễ dàng khi mô hình khuếch tán học phân phối tiềm ẩn.

<!--en:d14041c3-->
::: {.slide title="Điều chuẩn không gian tiềm ẩn của bộ tự mã hóa"}

<!--en:52b08bb2-->
[Vì sao bộ tự mã hóa thuần túy thất bại khi ghép với khuếch tán]{.kicker}

<!--en:9621ce66-->
- **Ba yêu cầu cho biến tiềm ẩn dùng trong khuếch tán:** (1) thang đo đơn vị khớp với $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, (2) không có điểm ngoại lai đuôi nặng và (3) đa tạp giải mã trơn thông qua $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$.

<!--en:30d38158-->
- **Trọng số KL nhẹ ($\beta = 10^{-4}$):** Neo thang đo quanh mức $1$ và giữ cho nhiễu của bộ mã hóa không suy sập về không ($s_j \to 0$) trong khi vẫn bảo toàn độ sắc nét của ảnh tái tạo.

<!--en:9638303a-->
::: {.slide title="Lập trình bộ tự mã hóa có điều chuẩn KL" only="pytorch"}

<!--en:b6fd9d82-->
[Bộ mã hóa và bộ giải mã tích chập phần dư]{.kicker}

<!--en:80aa98bc-->
Lớp `Autoencoder` của ta giảm mẫu $28 \times 28 \times 1 \to 14 \times 14 \to 7 \times 7 \times 8$ (tách thành $4$ kênh kỳ vọng và $4$ kênh log-phương sai bị kẹp) rồi đối xứng gương lại cấu trúc phân cấp đó ở bộ giải mã:

<!--en:35f34d55-->
::: {.slide title="Lập trình bộ tự mã hóa có điều chuẩn KL" only="jax"}

<!--en:b6fd9d82-2-->
[Bộ mã hóa và bộ giải mã tích chập phần dư]{.kicker}

<!--en:80aa98bc-2-->
Lớp `Autoencoder` của ta giảm mẫu $28 \times 28 \times 1 \to 14 \times 14 \to 7 \times 7 \times 8$ (tách thành $4$ kênh kỳ vọng và $4$ kênh log-phương sai bị kẹp) rồi đối xứng gương lại cấu trúc phân cấp đó ở bộ giải mã:

<!--en:83ebf44d-->
::: {.slide title="Ảnh tái tạo của bộ tự mã hóa và mốc tham chiếu độ méo"}

<!--en:b8fc1ea1-->
[Đo chất lượng tái tạo trên Fashion-MNIST]{.kicker}

<!--en:0147e25e-->
Ta huấn luyện `Autoencoder` tích chập phần dư ($2.4\text{M}$ tham số) trong $20{,}000$ bước cập nhật Adam suy giảm theo cosin tại $\beta = 10^{-4}$, rồi chấm điểm $5{,}000$ ảnh kiểm tra tái tạo đối chiếu với sàn FD ảnh thật so với ảnh thật trên $5{,}000$ ảnh ($0.17$):

<!--en:0a8301ac-->
**Mốc tham chiếu tái tạo ($\mathrm{FD} \approx 0.65$–$0.80$):** Nếu mô hình khuếch tán tiềm ẩn sinh ra đúng phân phối tiềm ẩn của bộ mã hóa, việc giải mã các mẫu của nó sẽ đạt mức FD tái tạo này.

<!--en:21be4406-->
::: {.slide title="Hiệu chuẩn thang đo tiềm ẩn và độ nhọn đuôi"}

<!--en:b0a9ba84-->
[Khớp lịch nhiễu phương sai đơn vị]{.kicker}

<!--en:cabf546c-->
- **Hệ số co giãn bắt buộc $c = 1/\mathrm{std}(\mathbf{z})$:** Biến tiềm ẩn chưa co giãn có độ lệch chuẩn $\varsigma$ làm dịch log-SNR đi $+\log \varsigma^2$ (Stable Diffusion có $\varsigma \approx 5.5$ nên nhân $c = 0.18215$ để tránh độ dịch $+3.4\text{ nat}$).

<!--en:44b2f62c-->
- **Đuôi dưới Gauss:** Độ nhọn dư $\le 0$ xác nhận thành phần phạt KL đã triệt tiêu các điểm ngoại lai đuôi nặng.

<!--en:8554a7bc-->
::: {.slide title="U-Net điểm ảnh so với U-Net tiềm ẩn: chất lượng và FLOP"}

<!--en:2c554576-->
[Chạy cùng thuật toán khớp dòng trong không gian tiềm ẩn]{.kicker}

<!--en:d005019c-->
Với các biến tiềm ẩn đã co giãn $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi) \in \mathbb{R}^{4 \times 7 \times 7}$, hàm mất mát hồi quy vận tốc $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{z}_t, t) - (\boldsymbol\epsilon - \mathbf{z}_0)\|^2$ và bộ lấy mẫu ODE Euler 50 bước đều chạy nguyên vẹn không đổi:

<!--en:ba370568-->
- **Giảm $>13\times$ khối lượng tính toán mỗi bước:** U-Net tiềm ẩn (đầu vào $7 \times 7$) chỉ tốn **$\approx 12$–$15\text{ GFLOP}$** mỗi bước huấn luyện so với **$\approx 200\text{ GFLOP}$** của U-Net điểm ảnh (đầu vào $28 \times 28$).

<!--en:8df8678b-->
- **Khoảng cách tính dễ mô hình hóa ở cỡ $28 \times 28$:** Mẫu tiềm ẩn sau giải mã đạt $\mathrm{FD} \approx 2.0$–$2.2$, so với $\approx 1.5$ của U-Net điểm ảnh và $\approx 0.7$ của ảnh tái tạo từ bộ tự mã hóa.

<!--en:bbed38e7-->
::: {.slide title="Chẩn đoán khoảng cách tiềm ẩn: lỗi bộ giải mã hay lỗi khuếch tán"}

<!--en:61ec7853-->
[Thử nghiệm trọng số KL mạnh gấp 10× (β = 10⁻³)]{.kicker}

<!--en:e1b3f5d6-->
Vì sao mẫu khuếch tán tiềm ẩn sau giải mã có $\mathrm{FD} \approx 2.0$ trong khi ảnh tái tạo đạt $\approx 0.7$? Ta kiểm định hai giả thuyết cạnh tranh bằng cách huấn luyện bộ tự mã hóa thứ hai `ae_10` với trọng số KL cao gấp $10\times$ ($\beta = 10^{-3}$):

<!--en:654a0d37-->
- **Giả thuyết A: Bộ giải mã kém dung thứ:** Tại $\beta = 10^{-4}$, bộ mã hóa chỉ làm nhòe mã khoảng $\mathbf{s}/\mathrm{std}(\boldsymbol\mu) \approx 3\%$, nên bộ giải mã có thể làm vỡ vụn các biến tiềm ẩn hơi chệch khỏi đa tạp do mô hình khuếch tán sinh ra.

<!--en:376d8efb-->
- **Giả thuyết B: Sai số mô hình hóa của khuếch tán tiềm ẩn:** Bản thân mạng U-Net khuếch tán mắc sai số phân phối lớn trên mã tiềm ẩn nén cỡ $7 \times 7 \times 4$.

<!--en:f248b576-->
::: {.slide title="Sức dung thứ nhiễu loạn so với chất lượng mẫu đầu cuối"}

<!--en:822f9bb4-->
[Đánh đổi tính dễ mô hình hóa của Dieleman trong thực nghiệm]{.kicker}

<!--en:7bb97652-->
Huấn luyện hai mạng U-Net tiềm ẩn (hạt giống 10, 11) trên không gian tiềm ẩn của từng bộ tự mã hóa sẽ phân định rõ giả thuyết nào gây ra khoảng cách:

<!--en:2bf3e612-->
- **$\beta = 10^{-3}$ giúp bộ giải mã dung thứ tốt với nhiễu ngẫu nhiên:** Cộng nhiễu Gauss $\sigma = 0.5$ vào biến tiềm ẩn kiểm tra thật chỉ làm `ae_10` suy giảm tới $\mathrm{FD} \approx 1.3$ (trong khi bộ giải mã $\beta = 10^{-4}$ vọt lên $\mathrm{FD} > 3.0$).

<!--en:b866529e-->
- **Thế nhưng $\beta = 10^{-3}$ lại cho mẫu khuếch tán đầu cuối *tệ hơn* ($\mathrm{FD} \approx 2.7$ so với $2.1$):** Vì nhiễu loạn tiềm ẩn ngẫu nhiên $50\%$ trên `ae_10` chỉ tốn $1.3$ FD trong khi các mạng U-Net tiềm ẩn đã huấn luyện lại có FD khoảng $2.7$, khoảng cách này chính là **sai số mô hình hóa của khuếch tán tiềm ẩn** chứ không phải độ mong manh của bộ giải mã.

<!--en:aac03969-->
- **Bài học rút ra:** Hãy giữ trọng số KL của bộ tự mã hóa ở mức nhẹ ($\beta = 10^{-4}$) để ảnh tái tạo sắc nét và các kênh tiềm ẩn dễ mô hình hóa.

<!--en:57c617a3-->
::: {.slide title="Transformer khuếch tán (DiT): chia ảnh thành các mảnh"}

<!--en:8a135cce-->
[Thay thế tích chập bằng cơ chế chú ý trên chuỗi]{.kicker}

<!--en:7d317e6c-->
- **Token hóa theo mảnh (`PatchEmbedding`):** Phép tích chập kích thước $p \times p$ với sải bước $p$ chia tensor cỡ $H \times W \times C$ thành $L = (H/p)(W/p)$ token có số chiều $d$ ($L = 49$ cho ảnh điểm ảnh $28 \times 28$ tại $p = 4$, hoặc lưới tiềm ẩn $7 \times 7$ tại $p = 1$).

<!--en:5729466a-->
- **Chi phí chú ý bậc hai do $p$ chi phối:** Tự chú ý tăng theo $L^2 = (HW/p^2)^2$ ($p = 1$ trên ảnh $28 \times 28$ tốn số FLOP chú ý gấp $256\times$ so với $p = 4$).

<!--en:41441b5d-->
- **Đầu ghép mảnh tuyến tính:** Chiếu từng token từ $\mathbb{R}^d \to \mathbb{R}^{p^2 C}$ rồi đổi kích thước ngược về $(H, W, C)$.

<!--en:0fbf0bc5-->
::: {.slide title="Điều kiện hóa transformer qua adaLN-Zero"}

<!--en:e48edd75-->
[Chuẩn hóa theo tầng thích ứng với cổng khởi tạo bằng không]{.kicker}

<!--en:3532f00a-->
Thời gian $t$ và nhãn lớp $y$ nên điều khiển từng khối Transformer bằng cách nào? Peebles và Xie (2023) phát hiện rằng **chuẩn hóa theo tầng thích ứng kèm cổng khởi tạo bằng không (`adaLN-Zero`)** vượt trội hơn cả chú ý chéo lẫn ghép nối token:

<!--en:423d4fee-->
- **Sáu vector điều biến cho mỗi khối:** Một tầng tuyến tính đặt trên $\mathrm{SiLU}(\mathbf{c})$ xuất ra $(\mathbf{b}_1, \mathbf{a}_1, \mathbf{g}_1, \mathbf{b}_2, \mathbf{a}_2, \mathbf{g}_2) \in \mathbb{R}^{6d}$ dùng chung trên cả $L$ token.

<!--en:c1659b5b-->
- **Khởi tạo đồng nhất (`Zero`):** Khởi tạo các tầng tuyến tính `ada` và phép chiếu đầu ra cuối cùng bằng **số không** giúp đặt $\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$, nhờ đó mọi khối bắt đầu như một ánh xạ đồng nhất chính xác và mạng chưa huấn luyện xuất ra $\mathbf{0}$ ở khắp nơi.

<!--en:8d50322e-->
::: {.slide title="Lập trình DiTBlock với adaLN-Zero"}

<!--en:4ec82074-->
[Mở rộng ViTBlock bằng điều biến khởi tạo bằng không]{.kicker}

<!--en:92d2889c-->
`DiTBlock` tắt các tham số affine tích hợp sẵn của `LayerNorm` và dự đoán sáu vector điều biến `(shift1, scale1, gate1, shift2, scale2, gate2)` từ vector điều kiện `c`:

<!--en:79db20af-->
::: {.slide title="Điều kiện hóa văn bản: chú ý chéo so với DiT đa phương thức"}

<!--en:398b9960-->
[Điều kiện hóa trên chuỗi token có độ dài thay đổi]{.kicker}

<!--en:396204d2-->
- **Tra cứu bằng chú ý chéo (Rombach và cộng sự, 2022):** Các token ảnh cung cấp truy vấn $\mathbf{Q}$; các embedding văn bản đóng băng cung cấp khóa/giá trị $\mathbf{K}, \mathbf{V}$ (được tính sẵn một lần cho mỗi prompt bên ngoài vòng lặp lấy mẫu 50 bước).

<!--en:559a431e-->
- **DiT đa phương thức kết hợp (MM-DiT; Esser và cộng sự, 2024):** Ghép nối $m$ token ảnh và $n$ token văn bản thành một chuỗi duy nhất dài $m + n$ để thực hiện tự chú ý hai chiều ở mọi khối.

<!--en:a8b2540f-->
::: {.slide title="Kiểm tra kích thước, số tham số và khởi tạo bằng không của DiT"}

<!--en:53a01b93-->
[Tái sử dụng trọng số trong tích chập so với transformer]{.kicker}

<!--en:9c1ed749-->
Truyền một batch gồm $8$ ảnh qua mạng `DiT` 6 khối, bề rộng 256 (`patch_size = 4`, $4$ đầu chú ý) giúp xác nhận kích thước token và tính chất khởi tạo bằng không chính xác:

<!--en:b3a95bd7-->
- **Vì sao DiT-M có số tham số gấp $6\times$ ($7.39\text{M}$) so với U-Net ($1.20\text{M}$) ở cùng mức FLOP:** Các phép tích chập độ phân giải gốc trong U-Net tái sử dụng hạt nhân nhỏ cỡ $3 \times 3$ trên khắp $28 \times 28 = 784$ vị trí không gian, trong khi DiT áp dụng các ma trận đặc lớn cỡ $d \times 4d$ lên chỉ $L = 49$ token mảnh.

<!--en:770691a6-->
::: {.slide title="So sánh mở rộng quy mô: U-Net so với DiT trên khuếch tán điểm ảnh"}

<!--en:9edbf7d9-->
[Số tham số so với GFLOP mỗi bước trên Fashion-MNIST]{.kicker}

<!--en:670991ae-->
Ta huấn luyện hai kích cỡ Transformer (`DiT-S`: bề rộng 128, độ sâu 4; `DiT-M`: bề rộng 256, độ sâu 6) và hai bề rộng U-Net (`ch = 32` và `ch = 64`) trên điểm ảnh trong $20{,}000$ bước cập nhật qua hai hạt giống cho mỗi mô hình:

<!--en:604d1fe0-->
- **Ở quy mô nhỏ, thiên kiến quy nạp tích chập chiến thắng:** `DiT-S` ($1.26\text{M}$ tham số) có số tham số ngang `U-Net 64` ($1.20\text{M}$ tham số) nhưng chịu **FD cao gấp $3\times$** ($\approx 4.7$ so với $1.5$).

<!--en:245fa1af-->
- **Độ dốc cải thiện theo tính toán của DiT lớn hơn:** Tăng $5.8\times$ chi phí tính toán của DiT giúp giảm FD đi **$2.7\times$** ($4.7 \to 1.8$), trong khi tăng $4\times$ chi phí tính toán của U-Net chỉ giảm FD đi **$1.65\times$** ($2.5 \to 1.5$).

<!--en:9c1b06dd-->
::: {.slide title="Trực quan hóa mẫu sinh qua các mạng khung và quy mô"}

<!--en:9f804295-->
[So sánh DiT-S, DiT-M, U-Net 32 và U-Net 64]{.kicker}

<!--en:60d6d44f-->
Tám mẫu sinh từ cùng nhiễu khởi tạo trên cả bốn mô hình điểm ảnh cho thấy các quỹ đạo ODE của chúng gióng hàng chặt chẽ:

<!--en:728a8c96-->
- **Chung ánh xạ ODE:** Ở hầu hết các cột, cả hai mạng DiT và cả hai mạng U-Net đều ánh xạ cùng nhiễu khởi tạo thành cùng loại trang phục và tư thế: cả bốn mô hình cùng xấp xỉ một ODE dòng xác suất duy nhất.

<!--en:440f6e4f-->
- **Vì sao mắt thường cần tới thước đo FD:** Dù 8 ảnh thu nhỏ trông khá tương đồng giữa hàng 1 (`DiT-S`, $\mathrm{FD} \approx 4.7$) và hàng 4 (`U-Net 64`, $\mathrm{FD} \approx 1.5$), FD tính trên $5{,}000$ mẫu phát hiện nhạy bén độ méo biên tinh vi và sự trôi dạt ma trận hiệp phương sai.

<!--en:6845be1f-->
::: {.slide title="Kết hợp không gian tiềm ẩn và transformer: khi nào mỗi lựa chọn thắng thế" layout="tight"}

<!--en:f15aef4a-->
[Ma trận quyết định kiến trúc]{.kicker}

<!--en:b69861f9-->
- **Độ phân giải thấp ($\le 64^2$):** Dùng **U-Net điểm ảnh**; số FLOP trên điểm ảnh còn rẻ và tránh được khoảng cách dễ mô hình hóa của bộ tự mã hóa ($\mathrm{FD} \approx 1.5$ so với $2.0$).

<!--en:8e1e9424-->
- **Độ phân giải cao ($512^2+$) ở quy mô lớn:** Dùng **DiT tiềm ẩn ($p=2$)**; cắt giảm $64\times$ số vị trí không gian trong khi chuỗi token Transformer mở rộng mượt theo GFLOP.

<!--en:70b94762-->
- **DiT điểm ảnh mảnh lớn (Li và He, 2026):** Dự đoán ảnh sạch $\hat{\mathbf{x}}_0$ để chiếu loại bỏ nhiễu trực giao trong không gian nhiều chiều.

<!--en:8c44d4c2-->
::: {.slide title="Kết hợp không gian tiềm ẩn và transformer: khi nào mỗi lựa chọn thắng thế (mã)" layout="tight"}

<!--en:f15aef4a-2-->
[Ma trận quyết định kiến trúc]{.kicker}

<!--en:0d017295-->
::: {.slide title="Kiểm tra khái niệm: co giãn tiềm ẩn, adaLN-Zero và token"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:560552b6-->
Hãy kiểm tra mức độ hiểu bài về bộ tự mã hóa trong khuếch tán tiềm ẩn và transformer khuếch tán:

<!--en:14ca7d79-->
1. **Hệ số co giãn $0.18215$ của Stable Diffusion:** Stable Diffusion nhân biến tiềm ẩn từ bộ tự mã hóa với $c = 0.18215$ trước khi cộng nhiễu Gauss phương sai đơn vị. Độ lệch chuẩn thô $\varsigma$ của biến tiềm ẩn ban đầu bằng bao nhiêu, và nếu bỏ qua $c$ thì log-SNR $\lambda_t$ sẽ bị dịch đi bao nhiêu nat?

<!--en:3ef0e43b-->
2. **Khởi tạo bằng không một phần trong DiT:** Giả sử cổng `ada` của mọi `DiTBlock` đều khởi tạo bằng không và tầng điều biến chuẩn hóa cuối cũng khởi tạo bằng không, *ngoại trừ* tầng tuyến tính đầu ra cuối cùng `self.out` dùng khởi tạo ngẫu nhiên tiêu chuẩn. Khi chưa huấn luyện, mạng DiT xuất ra gì tại thời điểm $t$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:80cf7ccb-->
1. Độ lệch chuẩn thô của biến tiềm ẩn là $\varsigma = 1 / 0.18215 \approx \mathbf{5.49}$ (phương sai $\varsigma^2 \approx 30.1$). Bỏ qua $c$ làm phương sai tín hiệu phình gấp $30\times$ tại mọi $t$, dịch $\lambda_t$ lên trên một lượng $+\log(30.1) \approx \mathbf{+3.4\text{ nats}}$.

<!--en:d5a47a12-->
2. Mọi khối `DiTBlock` đều tính đúng ánh xạ đồng nhất ($\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$), nên mạng xuất ra `self.out(self.ln(patch(x) + pos))` – một phép chiếu tuyến tính **khác không** của các mảnh đầu vào đã chuẩn hóa và hoàn toàn **không phụ thuộc vào thời gian $t$**.

<!--en:a993a288-->
::: {.slide title="Kiểm tra khái niệm: co giãn tiềm ẩn, adaLN-Zero và token (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:e5b470e9-->
3. **Số lượng token và chi phí tự chú ý ở độ phân giải $1024 \times 1024$:** Với bộ tự mã hóa giảm mẫu $8\times$ và các mảnh tiềm ẩn cỡ $2 \times 2$ ($p = 2$), mạng DiT xử lý bao nhiêu token $L$ trên ảnh $1024 \times 1024$ so với ảnh $512 \times 512$, và chi phí tự chú ý tăng gấp bao nhiêu lần?

<!--en:23db34b8-->
**Đáp án:**

<!--en:cf736bda-->
3. Lưới tiềm ẩn có kích thước $128 \times 128 \times 4$, nên $p = 2$ tạo ra $L = 64^2 = \mathbf{4{,}096\text{ tokens}}$ (gấp $4\times$ so với $1{,}024$ token ở ảnh $512^2$), làm chi phí tự chú ý bậc hai $O(L^2)$ tăng gấp **$16\times$**.

<!--en:aa6b5dac-->
::: {.slide title="Tóm tắt: khuếch tán tiềm ẩn và mạng khung transformer"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:32bcc062-->
| Thành phần / khái niệm | Dạng toán học / kiến trúc | Kết quả thực nghiệm tại §{sec_diffusion-latent} | Khuyến nghị thiết kế |

<!--en:5d245b9b-->
| **Bộ tự mã hóa tri giác** | $\frac{1}{d}\|\mathbf{x} - \hat{\mathbf{x}}\|^2 + \frac{\beta}{d_z}D_{\mathrm{KL}}(\mathcal{N}(\boldsymbol\mu, \mathbf{s}^2) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I}))$ | $\beta = 10^{-4}$ cho $\mathrm{FD}_{\textrm{rec}} \approx 0.7$, độ nhọn dư $\le 0$ | Giữ trọng số KL nhẹ ($\beta \approx 10^{-4}$) để bảo toàn tính dễ mô hình hóa |

<!--en:1df2d269-->
| **Co giãn biến tiềm ẩn** | $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi), \quad c = 1 / \mathrm{std}(\mathbf{z})$ | $c \approx 1.05$ ở bài này ($c = 0.18215$ trong Stable Diffusion) | Bắt buộc để phương sai tín hiệu tiềm ẩn khớp với nhiễu đơn vị $\boldsymbol\epsilon$ |

<!--en:8ff1bbb8-->
| **U-Net tiềm ẩn ($7 \times 7 \times 4$)** | Khớp dòng vận tốc tiêu chuẩn trên $\mathbf{z}_t$ | Giảm chi phí mỗi bước **$13\text{--}17\times$** ($200 \to 12\text{ GFLOP}$) | Thiết yếu cho các mô hình tích chập độ phân giải cao ($512^2+$) |

<!--en:760381f0-->
| **Chia mảnh trong DiT** | Tích chập sải bước $p$ sinh $\to L = (H/p)(W/p)$ token | $p = 4$ ánh xạ ảnh $28 \times 28$ thành $L = 49$ token ($16$ điểm ảnh mỗi mảnh) | Chọn $p$ cân bằng giữa tự chú ý bậc hai $O(L^2)$ và số chiều mỗi mảnh |

<!--en:c0a32bca-->
| **Điều biến `adaLN-Zero`** | $\mathbf{X} + \mathbf{g} \odot f\big(\mathrm{LN}(\mathbf{X}) \odot (\mathbf{1} + \mathbf{a}) + \mathbf{b}\big)$ | Đầu ra chưa huấn luyện bằng đúng $\mathbf{0}$; ổn định mạng DiT sâu | Khởi tạo bằng không cho mọi cổng điều kiện và tầng đầu ra cuối |

<!--en:0fbe1911-->
| **Quy mô tính toán U-Net so với DiT** | Phân cấp tích chập so với chuỗi token đẳng hướng | U-Net thắng ở $\le 200\text{ GFLOP}$; DiT có độ dốc cải thiện lớn hơn | Dùng U-Net khi ngân sách tính toán nhỏ; dùng DiT khi mở rộng quy mô |
